"""Benchmark Text-to-SQL generation: execution accuracy, valid-SQL rate, self-correction.

The agent's own SQL nodes are used (same prompt, schema and retry loop as in production).

    python eval/run_sql_eval.py                 # uses the configured LLM (needs an API key)
    python eval/run_sql_eval.py --model llama-3.1-8b-instant
    python eval/run_sql_eval.py --mock          # oracle LLM returning the gold SQL (pipeline check)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if "--cache" not in sys.argv:  # measure real LLM calls (and latency) unless asked otherwise
    os.environ["LLM_CACHE"] = "0"

from olist_assistant.agent.graph import OlistAgent  # noqa: E402
from olist_assistant.db.sql_tools import run_sql  # noqa: E402
from olist_assistant.evaluation import execution_match, load_jsonl, write_results  # noqa: E402
from olist_assistant.tools import DirectBackend  # noqa: E402


def oracle_llm(data):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    return GenericFakeChatModel(messages=iter([AIMessage(f"```sql\n{d['gold_sql']}\n```") for d in data]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="override LLM_MODEL")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--few-shot", type=int, default=0,
                   help="number of dynamic few-shot examples (default 0 = zero-shot baseline)")
    p.add_argument("--rescore", action="store_true",
                   help="re-execute the saved predicted SQL and recompute the metrics (no LLM call)")
    p.add_argument("--resume", action="store_true", help="only re-run questions that hit an API error")
    p.add_argument("--sleep", type=float, default=0.0, help="pause between questions (rate limits)")
    p.add_argument("--cache", action="store_true", help="reuse cached LLM answers (no quota, latency not meaningful)")
    a = p.parse_args()
    data = load_jsonl(ROOT / "eval/datasets/text2sql.jsonl")[: a.limit]

    if a.mock:
        llm, label = oracle_llm(data), "oracle (gold SQL)"
    else:
        from langchain.chat_models import init_chat_model

        from olist_assistant.config import settings
        model = a.model or settings.llm_model
        llm, label = init_chat_model(model, model_provider=settings.llm_provider, temperature=0), model

    agent = OlistAgent(llm=llm, backend=DirectBackend(), few_shot=a.few_shot)
    name = "text2sql_mock" if a.mock else "text2sql_" + label.split("/")[-1] + (f"_fewshot{a.few_shot}" if a.few_shot else "")
    label += f" + {a.few_shot}-shot" if a.few_shot else " (zero-shot)"
    previous = {}
    prev_path = ROOT / "eval" / "results" / f"{name}.json"
    if a.rescore:
        import json
        for r in json.loads(prev_path.read_text())["rows"]:
            if r.get("pred_sql") and not (r.get("error") or "").startswith("RateLimitError"):
                gold_ex = next(x for x in data if x["id"] == r["id"])
                res = run_sql(r["pred_sql"], row_limit=1000)
                r["match"] = res.ok and execution_match(res.rows, run_sql(gold_ex["gold_sql"], row_limit=1000).rows,
                                                        ordered=gold_ex["ordered"])
            previous[r["id"]] = r
    elif a.resume and prev_path.exists():
        import json
        previous = {r["id"]: r for r in json.loads(prev_path.read_text())["rows"]
                    if not (r.get("error") or "").startswith(("RateLimitError", "APIError", "APIConnectionError"))}
    rows, by_diff = [], defaultdict(lambda: [0, 0])
    for d in data:
        if d["id"] in previous:
            r = previous[d["id"]]
            rows.append(r)
            by_diff[d["difficulty"]][0] += r["match"]
            by_diff[d["difficulty"]][1] += 1
            continue
        gold = run_sql(d["gold_sql"], row_limit=1000)
        t0 = time.perf_counter()
        state: dict = {"question": d["question"], "history": [], "trace": [], "route": "sql"}
        try:
            while True:
                state.update(agent.node_generate_sql(state))
                state.update(agent.node_execute_sql(state))
                if agent.after_execute(state) == "synthesize":
                    break
        except Exception as exc:  # noqa: BLE001 (rate limit, network...)
            state["sql_result"] = {"error": f"{type(exc).__name__}: {exc}", "rows": []}
        res = state.get("sql_result", {})
        ok = not res.get("error") and execution_match(res.get("rows", []), gold.rows, ordered=d["ordered"])
        by_diff[d["difficulty"]][0] += ok
        by_diff[d["difficulty"]][1] += 1
        rows.append({"id": d["id"], "question": d["question"], "difficulty": d["difficulty"], "match": ok,
                     "valid": not res.get("error"), "attempts": len(state.get("sql_attempts", [])) + (0 if res.get("error") else 1),
                     "pred_sql": state.get("sql"), "gold_sql": d["gold_sql"], "error": res.get("error"),
                     "latency_s": round(time.perf_counter() - t0, 2)})
        print(f"{'OK ' if ok else 'KO '} {d['id']} {d['question'][:70]}", flush=True)
        time.sleep(a.sleep)

    n = len(rows)
    ex_acc = sum(r["match"] for r in rows) / n
    valid = sum(r["valid"] for r in rows) / n
    first_try = sum(r["match"] and r["attempts"] == 1 for r in rows) / n
    corrected = sum(r["match"] and r["attempts"] > 1 for r in rows)
    lat = sum(r["latency_s"] for r in rows) / n
    md = [f"## Text-to-SQL benchmark — {label} ({n} questions)\n",
          "| metric | value |", "|---|---|",
          f"| Execution accuracy | {ex_acc:.3f} |",
          f"| Execution accuracy (1st attempt) | {first_try:.3f} |",
          f"| Valid SQL rate | {valid:.3f} |",
          f"| Questions fixed by self-correction | {corrected} |",
          f"| Mean latency (s) | {lat:.2f} |", "",
          "| difficulty | accuracy |", "|---|---|"]
    md += [f"| {k} | {v[0]}/{v[1]} ({v[0]/v[1]:.2f}) |" for k, v in sorted(by_diff.items())]
    write_results(name, {"model": label, "execution_accuracy": ex_acc, "valid_sql_rate": valid,
                         "first_try_accuracy": first_try, "by_difficulty": dict(by_diff), "rows": rows},
                  "\n".join(md) + "\n")


if __name__ == "__main__":
    main()
