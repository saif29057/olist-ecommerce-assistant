"""Question routers: LLM (zero-shot), classifier (TF-IDF + logistic regression
trained on labelled questions) and keyword heuristics (baseline / fallback)."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from olist_assistant.agent.prompts import ROUTER_SYSTEM
from olist_assistant.config import ROOT_DIR, settings
from olist_assistant.rag.retriever import normalize

log = logging.getLogger(__name__)
ROUTES = ("sql", "docs", "both", "general")
CLASSIFIER_PATH = ROOT_DIR / "data" / "models" / "router.joblib"


@dataclass
class RouteDecision:
    route: str
    reason: str
    router: str


# --------------------------------------------------------------------------- keyword
_DATA_HINTS = r"\b(combien|nombre|total|moyenne|moyen|top|classement|chiffre|revenu|ventes?|evolution|pourcentage|taux|proportion|quel(le)?s? (sont|est) les? (plus|meilleur)|how many|average|count|revenue|sum|per (month|state)|par (mois|etat|categorie|annee)|en 20(16|17|18))\b"
_POLICY_HINTS = r"\b(politique|regle|delai|droit|puis-je|peut-on|peux-je|est-ce que je peux|autorise|rembourse\w*|retour\w*|retracta\w*|penalit\w*|commission|compensation|dedommag\w*|garantie|lgpd|confidentialit\w*|interet|annuler|sanction|suspen\w*|bon d.achat|coupon|policy|refund|allowed|rule)\b"
_GREET = r"^(bonjour|salut|hello|hi|merci|qui es[- ]tu|que sais[- ]tu faire|aide)\b"


def keyword_route(question: str) -> RouteDecision:
    q = normalize(question)
    if re.search(_GREET, q) and len(q.split()) < 8:
        return RouteDecision("general", "greeting / meta question", "keyword")
    data = bool(re.search(_DATA_HINTS, q))
    pol = bool(re.search(_POLICY_HINTS, q))
    if data and pol:
        return RouteDecision("both", "data and policy keywords", "keyword")
    if pol:
        return RouteDecision("docs", "policy keywords", "keyword")
    return RouteDecision("sql", "default to data question", "keyword")


# --------------------------------------------------------------------------- classifier
def train_classifier(questions: list[str], labels: list[str]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline

    features = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])
    import warnings

    with warnings.catch_warnings():  # `C` is deprecated in scikit-learn >= 1.10 but kept for older versions
        warnings.simplefilter("ignore", FutureWarning)
        clf = make_pipeline(features, LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
        clf.fit(questions, labels)
    return clf


def ensure_classifier(path: Path = CLASSIFIER_PATH) -> Path:
    """Train the classifier from eval/datasets/router_train.jsonl if it is not on disk."""
    if path.exists():
        return path
    import joblib

    from olist_assistant.evaluation import load_jsonl

    data = load_jsonl(ROOT_DIR / "eval" / "datasets" / "router_train.jsonl")
    clf = train_classifier([d["question"] for d in data], [d["route"] for d in data])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, path)
    log.info("router classifier trained on %d questions -> %s", len(data), path)
    return path


@lru_cache(maxsize=1)
def _load_classifier(path: str = str(CLASSIFIER_PATH)):
    import joblib

    return joblib.load(path)


def classifier_route(question: str, path: Path = CLASSIFIER_PATH) -> RouteDecision:
    if not path.exists():
        try:
            ensure_classifier(path)
        except Exception as exc:  # noqa: BLE001
            log.warning("router classifier unavailable (%s); using keywords", exc)
            return keyword_route(question)
    clf = _load_classifier(str(path))
    proba = clf.predict_proba([question])[0]
    best = int(proba.argmax())
    return RouteDecision(str(clf.classes_[best]), f"p={proba[best]:.2f}", "classifier")


# --------------------------------------------------------------------------- llm
def parse_route(text: str) -> tuple[str, str] | None:
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            route = str(obj.get("route", "")).lower().strip()
            if route in ROUTES:
                return route, str(obj.get("reason", ""))
        except json.JSONDecodeError:
            pass
    m = re.search(r"\b(sql|docs|both|general)\b", text.lower())
    return (m.group(1), "parsed from text") if m else None


def llm_route(question: str, llm=None, history: str = "") -> RouteDecision:
    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        llm = llm or settings_llm()
        content = f"{history}Question: {question}" if history else question
        out = llm.invoke([SystemMessage(ROUTER_SYSTEM), HumanMessage(content)]).content
        parsed = parse_route(out if isinstance(out, str) else str(out))
        if parsed:
            return RouteDecision(parsed[0], parsed[1], "llm")
        log.warning("router: unparseable LLM output %r", out)
    except Exception as exc:  # noqa: BLE001
        log.warning("router LLM failed (%s); falling back", exc)
    return classifier_route(question)  # itself falls back to keywords if not trained


def settings_llm():
    from olist_assistant.config import get_llm

    return get_llm(fast=True)


def route_question(question: str, kind: str | None = None, llm=None, history: str = "") -> RouteDecision:
    kind = (kind or settings.router).lower()
    if kind == "keyword":
        return keyword_route(question)
    if kind == "classifier":
        return classifier_route(question)
    return llm_route(question, llm=llm, history=history)
