"""Command line chat: ``python -m olist_assistant.cli "Combien de commandes en 2017 ?"``."""
from __future__ import annotations

import argparse
import json

from olist_assistant.agent.graph import OlistAgent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question", nargs="?", help="question (interactive mode if omitted)")
    p.add_argument("--router", choices=["llm", "classifier", "keyword"])
    p.add_argument("--trace", action="store_true", help="print the graph trace")
    a = p.parse_args()
    agent = OlistAgent(router=a.router)
    thread = "cli"  # the LangGraph checkpointer keeps the conversation memory
    questions = [a.question] if a.question else iter(lambda: input("\nVous> "), "exit")
    for q in questions:
        out = agent.ask(q, thread_id=thread)
        if out.get("standalone") and out["standalone"] != q:
            print(f"[question reformulée] {out['standalone']}")
        print(f"\n[route: {out['route']}]")
        if out.get("sql"):
            print(f"[SQL] {out['sql']}")
        print(out["answer"])
        if a.trace:
            print(json.dumps(out["trace"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
