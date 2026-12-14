"""Policy ingestion: Markdown + YAML front matter -> LangChain ``Document`` chunks.

Each chunk is one numbered section (``## n. Title``) of a policy, so that a
citation can point to a precise article, e.g. ``[POL-SHP-002 §5]``.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from olist_assistant.config import settings

_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_SECTION_NUM = re.compile(r"^\s*(\d+)\.\s*(.*)$")
MAX_CHUNK_CHARS = 1200


def parse_policy(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    m = _FRONT_MATTER.match(text)
    if not m:
        raise ValueError(f"{path} has no YAML front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    for key in ("doc_id", "title", "category"):
        if key not in meta:
            raise ValueError(f"{path}: missing metadata '{key}'")
    meta["effective_date"] = str(meta.get("effective_date", ""))
    meta["tags"] = ", ".join(meta.get("tags", []))
    meta["source"] = path.name
    return meta, text[m.end():]


def chunk_policy(meta: dict, body: str) -> list[Document]:
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")], strip_headers=True
    )
    sub = RecursiveCharacterTextSplitter(chunk_size=MAX_CHUNK_CHARS, chunk_overlap=100)
    chunks: list[Document] = []
    for part in splitter.split_text(body):
        h2 = part.metadata.get("h2")
        if not h2:  # skip the document title block
            continue
        m = _SECTION_NUM.match(h2)
        section = m.group(1) if m else str(len(chunks) + 1)
        section_title = m.group(2) if m else h2
        pieces = sub.split_text(part.page_content) if len(part.page_content) > MAX_CHUNK_CHARS else [part.page_content]
        for i, piece in enumerate(pieces):
            chunk_id = f"{meta['doc_id']}#{section}" + (f".{i + 1}" if len(pieces) > 1 else "")
            md = {
                **meta,
                "chunk_id": chunk_id,
                "section": section,
                "section_title": section_title,
                "citation": f"{meta['doc_id']} §{section}",
            }
            # Prepend titles so lexical/dense retrieval sees the context.
            content = f"{meta['title']} - {section}. {section_title}\n{piece.strip()}"
            chunks.append(Document(page_content=content, metadata=md, id=chunk_id))
    return chunks


@lru_cache(maxsize=4)
def load_policy_chunks(policies_dir: str | None = None) -> tuple[Document, ...]:
    root = Path(policies_dir or settings.policies_dir)
    docs: list[Document] = []
    for path in sorted(root.glob("*.md")):
        meta, body = parse_policy(path)
        docs.extend(chunk_policy(meta, body))
    if not docs:
        raise FileNotFoundError(f"No policy found in {root}")
    return tuple(docs)


def list_policies(policies_dir: str | None = None) -> list[dict]:
    seen: dict[str, dict] = {}
    for d in load_policy_chunks(policies_dir):
        m = d.metadata
        seen.setdefault(m["doc_id"], {k: m[k] for k in ("doc_id", "title", "category", "version", "effective_date", "owner", "source")})
    return list(seen.values())
