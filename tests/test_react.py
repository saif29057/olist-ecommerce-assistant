"""ReAct agent wiring test: a fake tool-calling model calls run_sql then answers."""
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from olist_assistant.agent.react import ask_react, build_react_agent
from olist_assistant.config import settings
from olist_assistant.tools import DirectBackend


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.skipif(not settings.db_path.exists(), reason="Olist DB not built")
def test_react_agent_calls_tools():
    llm = ToolFake(messages=iter([
        AIMessage("", tool_calls=[{"name": "run_sql", "args": {"query": "SELECT COUNT(*) FROM sellers"}, "id": "c1"}]),
        AIMessage("Il y a 3095 vendeurs."),
    ]))
    out = ask_react("Combien de vendeurs ?", agent=build_react_agent(llm=llm, backend=DirectBackend()))
    assert out["tool_calls"][0]["tool"] == "run_sql"
    assert "3095" in out["answer"]
    tool_msgs = [m for m in out["messages"] if m.type == "tool"]
    assert "3095" in tool_msgs[0].content
