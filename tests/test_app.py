"""Smoke test of the Streamlit UI (no LLM call)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_renders_without_error():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Olist" in t.value for t in at.title)
    assert len(at.tabs) == 4


def test_chat_turn_with_fake_llm(monkeypatch):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    import olist_assistant.agent.graph as graph

    fake = FakeListChatModel(responses=[
        '{"route": "both", "reason": "test"}',
        "```sql\nSELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY n DESC\n```",
        "Voici la répartition [POL-CAN-004 §4].",
    ])
    monkeypatch.setattr(graph, "get_llm", lambda *a, **k: fake)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("Répartition des statuts de commande selon la politique ?").run()
    assert not at.exception
    texts = " ".join(m.value for m in at.markdown)
    assert "Voici la répartition" in texts
