"""Benchmark the question routers: accuracy, macro-F1, confusion matrix, latency.

    python eval/run_router_eval.py --routers keyword classifier [llm]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from olist_assistant.agent.router import ROUTES, route_question  # noqa: E402
from olist_assistant.evaluation import load_jsonl, macro_f1, write_results  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--routers", nargs="+", default=["keyword", "classifier"])
    a = p.parse_args()
    data = load_jsonl(ROOT / "eval/datasets/router_test.jsonl")
    llm = None
    if "llm" in a.routers:
        from olist_assistant.config import get_llm
        llm = get_llm(fast=True)
    results, md = {}, [f"## Router benchmark ({len(data)} questions: {dict(Counter(d['route'] for d in data))})\n",
                       "| router | accuracy | macro-F1 | latency (ms) |", "|---|---|---|---|"]
    for kind in a.routers:
        preds, fallbacks, t0 = [], 0, time.perf_counter()
        for d in data:
            dec = route_question(d["question"], kind=kind, llm=llm)
            preds.append(dec.route)
            fallbacks += dec.router != kind  # e.g. LLM error -> classifier fallback
        if fallbacks:
            print(f"[warn] {kind}: {fallbacks}/{len(data)} decisions came from a fallback router")
        lat = (time.perf_counter() - t0) * 1000 / len(data)
        gold = [d["route"] for d in data]
        acc = sum(p == g for p, g in zip(preds, gold, strict=False)) / len(gold)
        f1 = macro_f1(gold, preds)
        conf = {g: {p: sum(1 for x, y in zip(gold, preds, strict=False) if x == g and y == p) for p in ROUTES} for g in ROUTES}
        errors = [{"q": d["question"], "gold": g, "pred": p} for d, g, p in zip(data, gold, preds, strict=False) if g != p]
        results[kind] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "latency_ms": round(lat, 2),
                         "confusion": conf, "errors": errors, "fallbacks": fallbacks}
        md.append(f"| {kind} | {acc:.3f} | {f1:.3f} | {lat:.1f} |")
    for kind, r in results.items():
        md += [f"\n**Confusion matrix — {kind}** (rows = gold, cols = predicted)\n",
               "| gold \\ pred | " + " | ".join(ROUTES) + " |", "|---" * (len(ROUTES) + 1) + "|"]
        md += [f"| {g} | " + " | ".join(str(r['confusion'][g][p]) for p in ROUTES) + " |" for g in ROUTES]
    write_results("router", results, "\n".join(md) + "\n")


if __name__ == "__main__":
    main()
