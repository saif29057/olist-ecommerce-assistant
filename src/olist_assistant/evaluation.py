"""Metrics used by the benchmark scripts in ``eval/``."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- retrieval
def recall_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    return len(rel & set(retrieved[:k])) / len(rel) if rel else 0.0


def precision_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    return len(rel & set(retrieved[:k])) / k


def hit_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    return float(bool(set(relevant) & set(retrieved[:k])))


def reciprocal_rank(retrieved: list[str], relevant: Iterable[str]) -> float:
    rel = set(relevant)
    for i, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(retrieved[:k], start=1) if r in rel)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / idcg if idcg else 0.0


# --------------------------------------------------------------------------- text-to-SQL
def _norm_value(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, str):
        try:
            return round(float(v), 2)
        except ValueError:
            return v.strip().lower()
    return v


def _norm_rows(rows: list, project: list[int] | None = None) -> list[tuple]:
    out = []
    for r in rows:
        vals = [_norm_value(v) for v in r]
        if project is not None:
            vals = [vals[i] for i in project]
        out.append(tuple(vals))
    return out


def execution_match(pred_rows: list, gold_rows: list, ordered: bool = False) -> bool:
    """Execution accuracy (Spider-style, relaxed).

    The prediction matches if, for some choice of its columns (in any order) with the
    same arity as the gold result, the multiset (or list if ``ordered``) of rows is equal.
    Extra columns in the prediction (e.g. a label next to a count) are tolerated.
    """
    if not gold_rows:
        return not pred_rows
    if not pred_rows or len(pred_rows) != len(gold_rows):
        return False
    gold = _norm_rows(gold_rows)
    n_gold, n_pred = len(gold[0]), len(pred_rows[0])
    from itertools import permutations

    if n_pred < n_gold:
        # The prediction may omit a helper column of the gold query (e.g. the COUNT used
        # to pick a top-1 label): compare against projections of the gold result.
        pred = _norm_rows(pred_rows)
        for cols in permutations(range(n_gold), n_pred):
            g = _norm_rows(gold_rows, list(cols))
            if (pred == g) if ordered else (Counter(pred) == Counter(g)):
                return True
        return False

    for cols in permutations(range(n_pred), n_gold):
        pred = _norm_rows(pred_rows, list(cols))
        if (pred == gold) if ordered else (Counter(pred) == Counter(gold)):
            return True
        if n_pred > 6:  # avoid combinatorial blow-up
            break
    return False


# --------------------------------------------------------------------------- answers
def keyword_hit(answer: str, patterns: list[str]) -> bool:
    """Every pattern (regex, alternatives with |) must appear in the answer."""
    norm = answer.lower().replace(" ", " ").replace("\xa0", " ")
    return all(re.search(p.lower(), norm) for p in patterns)


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred, strict=False))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred, strict=False))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred, strict=False))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def write_results(name: str, payload: dict, markdown: str) -> None:
    out = Path(__file__).resolve().parents[2] / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / f"{name}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
