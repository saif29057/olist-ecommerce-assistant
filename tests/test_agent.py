"""Agent tests with a scripted fake LLM (no API key needed)."""
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from olist_assistant.agent.graph import OlistAgent, check_citations, extract_sql
from olist_assistant.agent.router import keyword_route, parse_route
from olist_assistant.config import settings
from olist_assistant.tools import DirectBackend

needs_db = pytest.mark.skipif(not settings.db_path.exists(), reason="Olist DB not built")


def fake(*replies):
    return GenericFakeChatModel(messages=iter([AIMessage(r) for r in replies]))


def test_extract_sql():
    assert extract_sql("Voici:\n```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("SELECT 2") == "SELECT 2"


def test_parse_route():
    assert parse_route('{"route": "both", "reason": "x"}') == ("both", "x")
    assert parse_route("route: docs")[0] == "docs"
    assert parse_route("???") is None


@pytest.mark.parametrize("q,route", [
    ("Bonjour", "general"),
    ("Combien de commandes ont été livrées en 2017 ?", "sql"),
    ("Quel est le délai de rétractation ?", "docs"),
    ("Combien de commandes auraient droit à une compensation pour retard selon la politique ?", "both"),
])
def test_keyword_router(q, route):
    assert keyword_route(q).route == route


def test_check_citations():
    hits = [{"citation": "POL-SHP-002 §5", "title": "t", "section_title": "s", "version": "1",
             "effective_date": "d", "source": "x", "text": "..."}]
    ok, bad = check_citations("Oui [POL-SHP-002 §5] mais [POL-RET-001 §9].", hits)
    assert [c["citation"] for c in ok] == ["POL-SHP-002 §5"] and bad == ["POL-RET-001 §9"]
    ok, _ = check_citations("Oui [POL\u2011SHP\u2011002 §5].", hits)  # non-breaking hyphens
    assert ok and ok[0]["citation"] == "POL-SHP-002 §5"


def test_docs_route_end_to_end():
    llm = fake('{"route": "docs", "reason": "policy"}',
               "Vous avez 7 jours pour vous rétracter [POL-RET-001 §2].")
    out = OlistAgent(llm=llm, backend=DirectBackend()).ask("Combien de jours pour me rétracter ?")
    assert out["route"] == "docs"
    assert any(h["doc_id"] == "POL-RET-001" for h in out["policy_hits"])
    assert out["citations"][0]["citation"] == "POL-RET-001 §2"


@needs_db
def test_sql_route_retries_after_error():
    llm = fake('{"route": "sql", "reason": "data"}',
               "```sql\nSELECT COUNT(*) FROM orderz\n```",
               "```sql\nSELECT COUNT(*) AS n FROM orders\n```",
               "Il y a 99 441 commandes.")
    out = OlistAgent(llm=llm, backend=DirectBackend()).ask("Combien de commandes ?")
    assert len(out["sql_attempts"]) == 1 and "no such table" in out["sql_attempts"][0]["error"]
    assert out["sql_result"]["rows"][0][0] == 99441
    assert [t["step"] for t in out["trace"]] == [
        "router", "generate_sql", "execute_sql", "generate_sql", "execute_sql", "synthesize"]


@needs_db
def test_both_route_and_forced_route():
    llm = fake("```sql\nSELECT COUNT(*) FROM orders WHERE julianday(order_delivered_customer_date) - julianday(order_estimated_delivery_date) > 7\n```",
               "Réponse [POL-SHP-002 §5].")
    out = OlistAgent(llm=llm, backend=DirectBackend()).ask(
        "Combien de commandes ont droit au remboursement des frais de port pour retard ?", route="both")
    assert out["policy_hits"] and out["sql_result"]["rows"][0][0] > 0


def test_classifier_router_trains_on_demand():
    from olist_assistant.agent.router import classifier_route
    d = classifier_route("Combien de commandes ont été passées en 2016 ?")
    assert d.router == "classifier" and d.route == "sql"
