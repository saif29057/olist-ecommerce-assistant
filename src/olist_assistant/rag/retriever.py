"""Policy retrievers: BM25, TF-IDF, dense (sentence-transformers), hybrid (RRF) and
cross-encoder re-ranking.

All retrievers share the same interface ``search(query, k, filters) -> list[Hit]``
so they can be benchmarked against each other (see ``eval/run_retrieval_eval.py``).
"""
from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np
from langchain_core.documents import Document

from olist_assistant.config import ROOT_DIR, settings
from olist_assistant.rag.ingest import load_policy_chunks

log = logging.getLogger(__name__)  # never print(): stdout is the MCP stdio channel

# --------------------------------------------------------------------------- text utils
_STOPWORDS = set(
    """a au aux avec ce ces dans de des du elle en et eux il je la le les leur lui ma mais me même mes
    moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une
    vos votre vous c d j l m n s t y est sont été être ai as avons avez ont avait quel quelle quels quelles
    combien comment quoi quand est-ce cette cet si plus moins tout tous toute toutes the of to and is in
    for what how are do does can be on with""".split()
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def _stemmer():
    import snowballstemmer

    return snowballstemmer.stemmer("french")


@lru_cache(maxsize=20_000)
def _stem(tok: str) -> str:
    # Snowball French stemmer: "rétracter" / "rétractation" -> "retract"
    return _stemmer().stemWord(tok)


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_]+", normalize(text))
    return [_stem(t) for t in toks if t not in _STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------- data classes
@dataclass
class Hit:
    doc: Document
    score: float
    rank: int

    @property
    def chunk_id(self) -> str:
        return self.doc.metadata["chunk_id"]

    @property
    def doc_id(self) -> str:
        return self.doc.metadata["doc_id"]

    @property
    def citation(self) -> str:
        return self.doc.metadata["citation"]

    def to_dict(self) -> dict:
        m = self.doc.metadata
        return {
            "rank": self.rank,
            "score": round(float(self.score), 4),
            "citation": m["citation"],
            "chunk_id": m["chunk_id"],
            "doc_id": m["doc_id"],
            "title": m["title"],
            "section_title": m["section_title"],
            "category": m["category"],
            "version": m["version"],
            "effective_date": m["effective_date"],
            "source": m["source"],
            "text": self.doc.page_content,
        }


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5, filters: dict | None = None) -> list[Hit]: ...


def _match(doc: Document, filters: dict | None) -> bool:
    if not filters:
        return True
    for key, val in filters.items():
        if val in (None, "", []):
            continue
        have = str(doc.metadata.get(key, "")).lower()
        vals = val if isinstance(val, (list, tuple, set)) else [val]
        if have not in {str(v).lower() for v in vals}:
            return False
    return True


class _ScoredRetriever:
    name = "base"

    def __init__(self, docs: tuple[Document, ...]):
        self.docs = list(docs)

    def _scores(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, k: int = 5, filters: dict | None = None) -> list[Hit]:
        scores = self._scores(query)
        order = np.argsort(-scores)
        hits: list[Hit] = []
        for i in order:
            if not _match(self.docs[i], filters):
                continue
            hits.append(Hit(self.docs[i], float(scores[i]), len(hits) + 1))
            if len(hits) == k:
                break
        return hits


# --------------------------------------------------------------------------- lexical
class BM25Retriever(_ScoredRetriever):
    name = "bm25"

    def __init__(self, docs):
        super().__init__(docs)
        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi([tokenize(d.page_content + " " + d.metadata.get("tags", "")) for d in self.docs])

    def _scores(self, query):
        return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=float)


class TfidfRetriever(_ScoredRetriever):
    name = "tfidf"

    def __init__(self, docs):
        super().__init__(docs)
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, preprocessor=normalize)
        self._mat = self._vec.fit_transform([d.page_content + " " + d.metadata.get("tags", "") for d in self.docs])

    def _scores(self, query):
        q = self._vec.transform([query])
        return (self._mat @ q.T).toarray().ravel()


# --------------------------------------------------------------------------- dense
class DenseRetriever(_ScoredRetriever):
    name = "dense"

    def __init__(self, docs, model_name: str | None = None):
        super().__init__(docs)
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self._model = SentenceTransformer(self.model_name)
        self._emb = self._load_or_embed()

    def _load_or_embed(self) -> np.ndarray:
        key = hashlib.sha1(
            (self.model_name + "".join(d.page_content for d in self.docs)).encode()
        ).hexdigest()[:16]
        cache = ROOT_DIR / "data" / "index" / f"policies_{key}.npy"
        if cache.exists():
            return np.load(cache)
        emb = self._model.encode([d.page_content for d in self.docs], normalize_embeddings=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
        return emb

    def _scores(self, query):
        q = self._model.encode([query], normalize_embeddings=True)[0]
        return self._emb @ q


# --------------------------------------------------------------------------- hybrid
class HybridRetriever:
    """Reciprocal Rank Fusion of several retrievers (Cormack et al., 2009)."""

    def __init__(self, retrievers: list, k_rrf: int = 60):
        self.retrievers = retrievers
        self.k_rrf = k_rrf
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query: str, k: int = 5, filters: dict | None = None) -> list[Hit]:
        fused: dict[str, float] = {}
        docs: dict[str, Document] = {}
        for r in self.retrievers:
            for h in r.search(query, k=max(20, k), filters=filters):
                fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (self.k_rrf + h.rank)
                docs[h.chunk_id] = h.doc
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(docs[cid], s, i + 1) for i, (cid, s) in enumerate(best)]


# --------------------------------------------------------------------------- re-ranking
class RerankRetriever:
    """Two-stage retrieval: a fast first stage (top-``n_candidates``) re-scored by a
    multilingual cross-encoder that reads the question and the passage together."""

    def __init__(self, base, model_name: str | None = None, n_candidates: int = 15):
        from sentence_transformers import CrossEncoder

        self.base = base
        self.model_name = model_name or settings.reranker_model
        self.n_candidates = n_candidates
        self._model = CrossEncoder(self.model_name, max_length=384)
        self.name = f"rerank({base.name})"

    def search(self, query: str, k: int = 5, filters: dict | None = None) -> list[Hit]:
        cands = self.base.search(query, k=self.n_candidates, filters=filters)
        if not cands:
            return []
        scores = self._model.predict([(query, h.doc.page_content) for h in cands])
        order = np.argsort(-np.asarray(scores))[:k]
        return [Hit(cands[i].doc, float(scores[i]), r + 1) for r, i in enumerate(order)]


# --------------------------------------------------------------------------- factory
def _dense_or_none(docs):
    try:
        return DenseRetriever(docs)
    except Exception as exc:  # noqa: BLE001 - model download may fail offline
        log.warning("dense model unavailable (%s); falling back to lexical only", type(exc).__name__)
        return None


@lru_cache(maxsize=8)
def get_retriever(kind: str | None = None, policies_dir: str | None = None):
    kind = (kind or settings.retriever).lower()
    docs = load_policy_chunks(policies_dir)
    if kind == "bm25":
        return BM25Retriever(docs)
    if kind == "tfidf":
        return TfidfRetriever(docs)
    if kind == "dense":
        return DenseRetriever(docs)
    if kind == "hybrid":
        dense = _dense_or_none(docs)
        parts = [BM25Retriever(docs), dense] if dense else [BM25Retriever(docs), TfidfRetriever(docs)]
        return HybridRetriever(parts)
    if kind == "hybrid_lexical":
        return HybridRetriever([BM25Retriever(docs), TfidfRetriever(docs)])
    if kind.startswith("rerank"):  # rerank = hybrid + cross-encoder; rerank_bm25 = bm25 + cross-encoder
        base_kind = kind.split("_", 1)[1] if "_" in kind else "hybrid"
        base = get_retriever(base_kind, policies_dir)
        try:
            return RerankRetriever(base)
        except Exception as exc:  # noqa: BLE001 - model download may fail offline
            log.warning("cross-encoder unavailable (%s); using %s without re-ranking", type(exc).__name__, base.name)
            return base
    raise ValueError(f"Unknown retriever '{kind}'")


def search_policies(query: str, k: int = 4, category: str | None = None, doc_id: str | None = None,
                    retriever: str | None = None) -> list[Hit]:
    filters = {"category": category, "doc_id": doc_id}
    return get_retriever(retriever).search(query, k=k, filters=filters)


def format_hits(hits: list[Hit]) -> str:
    """Context block given to the LLM: each passage carries its citation key."""
    if not hits:
        return "(aucun passage trouvé)"
    return "\n\n".join(
        f"[{h.citation}] ({h.doc.metadata['title']}, v{h.doc.metadata['version']}, "
        f"en vigueur depuis {h.doc.metadata['effective_date']})\n{h.doc.page_content}"
        for h in hits
    )
