"""End-to-end benchmark of answer generation.

Metrics per question (eval/datasets/e2e.jsonl):
- route accuracy           : router decision == expected route
- answer correctness       : expected facts (regex) found in the answer
- citation precision/recall: cited passages vs gold passages (docs/both questions)
- invalid citation rate    : citation keys not present in the retrieved context (hallucinated)
- faithfulness (LLM judge) : 1-5 score, are all claims supported by the context?
- latency

    python eval/run_answer_eval.py [--router llm|classifier|keyword] [--no-judge]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if "--cache" not in sys.argv:  # measure real LLM calls (and latency) unless asked otherwise
    os.environ["LLM_CACHE"] = "0"

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from olist_assistant.agent.graph import OlistAgent, build_context  # noqa: E402
from olist_assistant.config import get_llm  # noqa: E402
from olist_assistant.evaluation import keyword_hit, load_jsonl, write_results  # noqa: E402
from olist_assistant.tools import DirectBackend  # noqa: E402

JUDGE_PROMPT = """You are a strict evaluator of a RAG/SQL assistant. Given the CONTEXT the assistant
received and its ANSWER, rate FAITHFULNESS from 1 to 5:
5 = every factual claim is supported by the context; 3 = minor unsupported details;
1 = major claims contradict or are absent from the context.
Reply ONLY with JSON: {"score": <1-5>, "unsupported_claims": ["..."]}"""


def judge(llm, context: str, answer: str) -> dict:
    out = llm.invoke([SystemMessage(JUDGE_PROMPT),
                      HumanMessage(f"CONTEXT:\n{context[:6000]}\n\nANSWER:\n{answer}")]).content
    m = re.search(r"\{.*\}", str(out), re.DOTALL)
    try:
        obj = json.loads(m.group(0)) if m else {}
        return {"score": int(obj.get("score", 0)), "unsupported": obj.get("unsupported_claims", [])}
    except (ValueError, json.JSONDecodeError):
        return {"score": 0, "unsupported": ["unparseable judge output"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--router", default="llm")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--judge-model", help="model used as judge (default: LLM_FAST_MODEL)")
    p.add_argument("--resume", action="store_true",
                   help="only re-run questions that failed with an API error in eval/results/answers.json")
    p.add_argument("--sleep", type=float, default=0.0, help="pause between questions (rate limits)")
    p.add_argument("--cache", action="store_true", help="reuse cached LLM answers (no quota, latency not meaningful)")
    a = p.parse_args()
    data = load_jsonl(ROOT / "eval/datasets/e2e.jsonl")
    agent = OlistAgent(backend=DirectBackend(), router=a.router)
    if a.no_judge:
        judge_llm = None
    elif a.judge_model:
        from langchain.chat_models import init_chat_model

        from olist_assistant.config import settings
        judge_llm = init_chat_model(a.judge_model, model_provider=settings.llm_provider, temperature=0)
    else:
        judge_llm = get_llm(fast=True)

    previous = {}
    prev_path = ROOT / "eval/results/answers.json"
    if a.resume and prev_path.exists():
        previous = {r["question"]: r for r in json.loads(prev_path.read_text())["rows"] if r["route_pred"] != "error"}
    rows = []
    for d in data:
        if d["question"] in previous:
            rows.append(previous[d["question"]])
            continue
        t0 = time.perf_counter()
        try:
            out = agent.ask(d["question"])
        except Exception as exc:  # noqa: BLE001
            out = {"route": "error", "answer": f"ERROR {exc}", "citations": [], "invalid_citations": []}
        lat = time.perf_counter() - t0
        cited = {c["citation"].replace(" §", "#") for c in out.get("citations", [])}
        gold = set(d.get("relevant", []))
        r = {"question": d["question"], "route_gold": d["route"], "route_pred": out.get("route"),
             "route_ok": out.get("route") == d["route"], "correct": keyword_hit(out["answer"], d["keywords"]),
             "citations": sorted(cited), "invalid_citations": out.get("invalid_citations", []),
             "latency_s": round(lat, 2), "answer": out["answer"], "sql": out.get("sql")}
        if gold:
            r["cit_recall"] = len(cited & gold) / len(gold)
            r["cit_precision"] = len(cited & gold) / len(cited) if cited else 0.0
        if judge_llm and d["route"] != "general" and out.get("route") != "error":
            r["faithfulness"] = judge(judge_llm, build_context(out), out["answer"])
        rows.append(r)
        print(f"{'OK ' if r['correct'] else 'KO '}[{r['route_pred']}] {d['question'][:70]}", flush=True)
        time.sleep(a.sleep)

    def mean(key, subset=None):
        vals = [r[key] for r in (subset or rows) if key in r]
        return sum(vals) / len(vals) if vals else float("nan")

    faith = [r["faithfulness"]["score"] for r in rows if "faithfulness" in r]
    n_cit = sum(len(r["citations"]) + len(r["invalid_citations"]) for r in rows)
    summary = {
        "route_accuracy": mean("route_ok"), "answer_correctness": mean("correct"),
        "citation_recall": mean("cit_recall"), "citation_precision": mean("cit_precision"),
        "invalid_citation_rate": (sum(len(r["invalid_citations"]) for r in rows) / n_cit) if n_cit else 0.0,
        "faithfulness_mean_1to5": (sum(faith) / len(faith)) if faith else None,
        "latency_mean_s": mean("latency_s"),
    }
    md = [f"## End-to-end answer benchmark ({len(rows)} questions, router={a.router})\n",
          "| metric | value |", "|---|---|"]
    md += [f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in summary.items()]
    md += ["", "| route | correctness |", "|---|---|"]
    for route in ("docs", "sql", "both", "general"):
        sub = [r for r in rows if r["route_gold"] == route]
        if sub:
            md.append(f"| {route} | {sum(r['correct'] for r in sub)}/{len(sub)} |")
    write_results("answers", {"summary": summary, "rows": rows}, "\n".join(md) + "\n")


if __name__ == "__main__":
    main()
