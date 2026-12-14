"""Benchmark policy retrieval: Recall@k, Precision@k, Hit@k, MRR, nDCG@k per retriever.

    python eval/run_retrieval_eval.py [--retrievers bm25 tfidf dense hybrid_lexical hybrid]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olist_assistant.evaluation import (hit_at_k, load_jsonl, ndcg_at_k, precision_at_k,  # noqa: E402
                                        recall_at_k, reciprocal_rank, write_results)
from olist_assistant.rag.retriever import get_retriever  # noqa: E402

KS = (1, 3, 5)


def evaluate(kind: str, data: list[dict]) -> dict:
    r = get_retriever(kind)
    agg = {f"{m}@{k}": 0.0 for m in ("recall", "precision", "hit", "ndcg") for k in KS}
    agg["mrr"] = 0.0
    failures = []
    t0 = time.perf_counter()
    for ex in data:
        ids = [h.chunk_id for h in r.search(ex["question"], k=10)]
        for k in KS:
            agg[f"recall@{k}"] += recall_at_k(ids, ex["relevant"], k)
            agg[f"precision@{k}"] += precision_at_k(ids, ex["relevant"], k)
            agg[f"hit@{k}"] += hit_at_k(ids, ex["relevant"], k)
            agg[f"ndcg@{k}"] += ndcg_at_k(ids, ex["relevant"], k)
        rr = reciprocal_rank(ids, ex["relevant"])
        agg["mrr"] += rr
        if rr < 1:
            failures.append({"question": ex["question"], "relevant": ex["relevant"], "top3": ids[:3]})
    n = len(data)
    res = {k: round(v / n, 4) for k, v in agg.items()}
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000 / n, 2)
    res["name"] = r.name
    return {"metrics": res, "failures": failures}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--retrievers", nargs="+", default=["bm25", "tfidf", "dense", "hybrid_lexical", "hybrid"])
    p.add_argument("--data", default=str(ROOT / "eval/datasets/retrieval_qa.jsonl"))
    a = p.parse_args()
    data = load_jsonl(a.data)
    results = {}
    for kind in a.retrievers:
        try:
            res = evaluate(kind, data)
            if any(r["metrics"]["name"] == res["metrics"]["name"] for r in results.values()):
                print(f"[skip] {kind}: same as {res['metrics']['name']} (dense model unavailable)")
                continue
            results[kind] = res
        except Exception as exc:  # noqa: BLE001 (e.g. dense model not downloadable)
            print(f"[skip] {kind}: {type(exc).__name__}: {exc}"[:200])
    cols = ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5", "hit@3", "latency_ms"]
    md = [f"## Retrieval benchmark ({len(data)} questions, {sum(len(d['relevant']) for d in data)} relevant passages)\n",
          "| retriever | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for kind, r in results.items():
        m = r["metrics"]
        md.append(f"| {m['name']} | " + " | ".join(f"{m[c]:.3f}" if c != "latency_ms" else f"{m[c]:.1f}" for c in cols) + " |")
    write_results("retrieval", results, "\n".join(md) + "\n")


if __name__ == "__main__":
    main()
