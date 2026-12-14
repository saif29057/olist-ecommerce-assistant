"""Alternative mode: a tool-calling ReAct agent (LangChain ``create_agent``).

Instead of the fixed LangGraph workflow, the LLM decides itself which tools to
call (explain_schema, run_sql, search_policies), possibly several times. Useful
to compare the two designs in the report and in the demo.
"""
from __future__ import annotations

from olist_assistant.config import get_llm
from olist_assistant.tools import get_backend, langchain_tools

REACT_SYSTEM = """You are the Olist "E-commerce Data & Policy Assistant".
Tools: explain_schema (database documentation), run_sql (read-only SQLite), search_policies (business rules).
- For data questions: call explain_schema once if needed, then run_sql. Fix the query if it errors.
- For rules: call search_policies and cite passages as [POL-XXX-000 §n] exactly as returned.
- Answer in the user's language, concisely, using only tool outputs."""


def build_react_agent(llm=None, backend=None):
    from langchain.agents import create_agent

    return create_agent(llm or get_llm(), tools=langchain_tools(backend or get_backend()),
                        system_prompt=REACT_SYSTEM)


def ask_react(question: str, agent=None) -> dict:
    agent = agent or build_react_agent()
    out = agent.invoke({"messages": [{"role": "user", "content": question}]})
    msgs = out["messages"]
    tool_calls = [
        {"tool": tc["name"], "args": tc["args"]}
        for m in msgs for tc in (getattr(m, "tool_calls", None) or [])
    ]
    return {"answer": msgs[-1].content, "tool_calls": tool_calls, "messages": msgs}
