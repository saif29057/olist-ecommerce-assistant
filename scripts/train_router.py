"""Train the lightweight question router (TF-IDF word+char n-grams + logistic regression).

This is the "small model" part of the project: a ~100 KB classifier trained in
under a second that replaces an LLM call for routing. Evaluate it with
``python eval/run_router_eval.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402

from olist_assistant.agent.router import CLASSIFIER_PATH, train_classifier  # noqa: E402
from olist_assistant.evaluation import load_jsonl  # noqa: E402


def main():
    data = load_jsonl(ROOT / "eval/datasets/router_train.jsonl")
    clf = train_classifier([d["question"] for d in data], [d["route"] for d in data])
    CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, CLASSIFIER_PATH)  # overwrite any previous model
    print(f"Trained on {len(data)} questions -> {CLASSIFIER_PATH}")


if __name__ == "__main__":
    main()
