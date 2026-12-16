"""Dynamic few-shot examples for Text-to-SQL.

A small bank of verified question -> SQL pairs (``sql_examples.jsonl``, written
independently of the evaluation set) is searched with TF-IDF; the most similar
examples are shown to the LLM before it writes its query. This teaches the
house conventions of the Olist schema (dates stored as TEXT, joins through
``category_translation``, per-order aggregation of payments, ...).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

EXAMPLES_PATH = Path(__file__).with_name("sql_examples.jsonl")


@lru_cache(maxsize=1)
def _index():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    from olist_assistant.rag.retriever import normalize

    examples = [json.loads(line) for line in EXAMPLES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    vec = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    mat = vec.fit_transform([e["question"] for e in examples])
    return examples, vec, mat


def similar_examples(question: str, k: int = 3) -> list[dict]:
    if k <= 0:
        return []
    examples, vec, mat = _index()
    scores = (mat @ vec.transform([question]).T).toarray().ravel()
    return [examples[i] for i in scores.argsort()[::-1][:k]]


def format_examples(examples: list[dict]) -> str:
    if not examples:
        return ""
    blocks = [f"Q: {e['question']}\n```sql\n{e['sql']}\n```" for e in examples]
    return "\nExamples of similar questions with correct SQLite queries (follow their conventions):\n\n" + "\n\n".join(blocks) + "\n"
