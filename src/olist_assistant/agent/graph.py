"""LangGraph workflow: route -> (retrieve policies) -> (generate SQL -> execute, retry) -> answer.

                    ┌──────────┐
            ┌──────►│ general  │───────────────────────────┐
            │       └──────────┘                           ▼
 ┌────────┐ │ docs  ┌──────────────┐  docs   ┌───────────────────┐
 │ router │─┼──────►│ retrieve_docs│────────►│  synthesize       │──► END
 └────────┘ │ both  └──────────────┘  both   │ (answer+citations)│
            │              │                 └───────────────────┘
            │              ▼                           ▲
            │ sql   ┌──────────────┐   ┌───────────┐   │ ok / max retries
            └──────►│ generate_sql │──►│execute_sql│───┘
                    └──────────────┘   └───────────┘
                           ▲ error (retry ≤ 2)  │
                           └────────────────────┘
"""
from __future__ import annotations

import operator
import re
import time
import uuid
from collections.abc import Iterator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from olist_assistant.agent import prompts
from olist_assistant.agent.router import route_question
from olist_assistant.config import get_llm, settings
from olist_assistant.db.sql_examples import format_examples, similar_examples
from olist_assistant.tools import get_backend

MAX_SQL_ATTEMPTS = 3
CITATION_RE = re.compile(r"\[(POL-[A-Z]{3}-\d{3})\s*§\s*(\d+(?:\.\d+)?)\]")


class AgentState(TypedDict, total=False):
    question: str
    # conversation memory: appended by `synthesize`, persisted per thread by the checkpointer
    history: Annotated[list[tuple[str, str]], operator.add]
    standalone: str  # follow-up question rewritten as a standalone question
    route: str
    route_reason: str
    policy_hits: list[dict]
    sql: str
    sql_result: dict
    sql_attempts: list[dict]
    answer: str
    citations: list[dict]
    invalid_citations: list[str]
    trace: list[dict]


def _text(msg: Any) -> str:
    c = getattr(msg, "content", msg)
    if isinstance(c, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c)


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"\b(WITH|SELECT)\b.*", text, re.DOTALL | re.IGNORECASE)
    return m.group(0).strip() if m else text.strip()


def _q(state: AgentState) -> str:
    """Question used for routing / retrieval / SQL: the standalone rewrite if any."""
    return state.get("standalone") or state["question"]


# Per-turn fields reset at the start of every question (the checkpointer keeps the rest).
_TURN_RESET = {"standalone": "", "route": "", "route_reason": "", "policy_hits": [], "sql": "",
               "sql_result": {}, "sql_attempts": [], "answer": "", "citations": [],
               "invalid_citations": [], "trace": []}


def _history_block(state: AgentState) -> str:
    hist = state.get("history") or []
    if not hist:
        return ""
    lines = [f"User: {q}\nAssistant: {a[:400]}" for q, a in hist[-3:]]
    return "Conversation so far:\n" + "\n".join(lines) + "\n\n"


def _log(state: AgentState, step: str, t0: float, **info) -> list[dict]:
    return [*state.get("trace", []), {"step": step, "ms": round((time.perf_counter() - t0) * 1000), **info}]


class OlistAgent:
    """Builds and runs the LangGraph. ``llm`` / ``fast_llm`` can be injected (tests, eval)."""

    def __init__(self, llm=None, fast_llm=None, backend=None, router: str | None = None, k_docs: int = 4,
                 few_shot: int | None = None):
        self._llm = llm
        self.few_shot = settings.sql_few_shot if few_shot is None else few_shot
        self._fast_llm = fast_llm
        self.backend = backend or get_backend()
        self.router = router or settings.router
        self.k_docs = k_docs
        self._schema_cache: str | None = None
        self.graph = self._build()

    # lazily create LLMs so the app can start without an API key
    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    @property
    def fast_llm(self):
        if self._fast_llm is None:
            # an injected main LLM is reused for routing (tests / evaluation)
            self._fast_llm = self._llm if self._llm is not None else get_llm(fast=True)
        return self._fast_llm

    @property
    def schema(self) -> str:
        if self._schema_cache is None:
            self._schema_cache = self.backend.explain_schema()
        return self._schema_cache

    # ------------------------------------------------------------------ nodes
    def node_contextualize(self, state: AgentState) -> AgentState:
        """Rewrite a follow-up ("et en 2018 ?") as a standalone question. No LLM call without history."""
        if not state.get("history"):
            return {"standalone": state["question"]}
        t0 = time.perf_counter()
        msgs = [SystemMessage(prompts.CONTEXTUALIZE_SYSTEM),
                HumanMessage(_history_block(state) + "Last message: " + state["question"])]
        try:
            standalone = _text(self.fast_llm.invoke(msgs)).strip().strip('"') or state["question"]
        except Exception:  # noqa: BLE001 - never block the answer on the rewrite
            standalone = state["question"]
        return {"standalone": standalone,
                "trace": _log(state, "contextualize", t0, standalone=standalone)}

    def node_router(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        llm = self.fast_llm if self.router == "llm" else None
        d = route_question(_q(state), kind=self.router, llm=llm)
        return {"route": d.route, "route_reason": d.reason,
                "trace": _log(state, "router", t0, route=d.route, router=d.router, reason=d.reason)}

    def node_retrieve_docs(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        hits = self.backend.search_policies(_q(state), k=self.k_docs)
        return {"policy_hits": hits,
                "trace": _log(state, "retrieve_docs", t0, citations=[h["citation"] for h in hits])}

    def node_generate_sql(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        attempts = state.get("sql_attempts", [])
        prev = ""
        if attempts:
            last = attempts[-1]
            prev = (f"\nYour previous query failed:\n```sql\n{last['sql']}\n```\n"
                    f"Error: {last['error']}\nFix the query.")
        policy_ctx = ""
        if state.get("policy_hits"):
            policy_ctx = "\nRelevant business rules:\n" + "\n".join(
                f"- [{h['citation']}] {h['text']}" for h in state["policy_hits"][:3])
        examples = similar_examples(_q(state), k=self.few_shot)
        msgs = [
            SystemMessage(prompts.SQL_SYSTEM.format(schema=self.schema)),
            HumanMessage(prompts.SQL_USER.format(
                examples=format_examples(examples), history=_history_block(state), question=_q(state),
                policy_context=policy_ctx, previous_error=prev)),
        ]
        sql = extract_sql(_text(self.llm.invoke(msgs)))
        return {"sql": sql, "trace": _log(state, "generate_sql", t0, attempt=len(attempts) + 1, sql=sql,
                                          few_shot=[e["question"] for e in examples])}

    def node_execute_sql(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        res = self.backend.run_sql(state["sql"], limit=settings.sql_row_limit)
        attempts = [*state.get("sql_attempts", [])]
        if res.get("error"):
            attempts.append({"sql": state["sql"], "error": res["error"]})
        return {"sql_result": res, "sql_attempts": attempts,
                "trace": _log(state, "execute_sql", t0, rows=len(res.get("rows", [])), error=res.get("error"))}

    def node_synthesize(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        if state.get("route") == "general":
            msgs = [SystemMessage(prompts.GENERAL_SYSTEM),
                    HumanMessage(_history_block(state) + state["question"])]
            answer = _text(self.llm.invoke(msgs))
            return {"answer": answer, "citations": [], "invalid_citations": [],
                    "history": [(state["question"], answer)],
                    "trace": _log(state, "synthesize", t0)}

        context = build_context(state)
        msgs = [SystemMessage(prompts.ANSWER_SYSTEM.format(context=context)),
                HumanMessage(_history_block(state) + state["question"])]
        answer = _text(self.llm.invoke(msgs))
        citations, invalid = check_citations(answer, state.get("policy_hits", []))
        return {"answer": answer, "citations": citations, "invalid_citations": invalid,
                "history": [(state["question"], answer)],
                "trace": _log(state, "synthesize", t0, citations=[c["citation"] for c in citations],
                              invalid=invalid)}

    # ------------------------------------------------------------------ edges
    @staticmethod
    def after_router(state: AgentState) -> Literal["retrieve_docs", "generate_sql", "synthesize"]:
        return {"docs": "retrieve_docs", "both": "retrieve_docs", "sql": "generate_sql"}.get(
            state["route"], "synthesize")

    @staticmethod
    def after_docs(state: AgentState) -> Literal["generate_sql", "synthesize"]:
        return "generate_sql" if state["route"] == "both" else "synthesize"

    @staticmethod
    def after_execute(state: AgentState) -> Literal["generate_sql", "synthesize"]:
        failed = bool(state["sql_result"].get("error"))
        return "generate_sql" if failed and len(state["sql_attempts"]) < MAX_SQL_ATTEMPTS else "synthesize"

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("contextualize", self.node_contextualize)
        g.add_node("router", self.node_router)
        g.add_node("retrieve_docs", self.node_retrieve_docs)
        g.add_node("generate_sql", self.node_generate_sql)
        g.add_node("execute_sql", self.node_execute_sql)
        g.add_node("synthesize", self.node_synthesize)
        g.add_edge(START, "contextualize")
        g.add_edge("contextualize", "router")
        g.add_conditional_edges("router", self.after_router)
        g.add_conditional_edges("retrieve_docs", self.after_docs)
        g.add_edge("generate_sql", "execute_sql")
        g.add_conditional_edges("execute_sql", self.after_execute)
        g.add_edge("synthesize", END)
        # The checkpointer keeps each conversation's state (memory) under its thread_id.
        return g.compile(checkpointer=InMemorySaver())

    # ------------------------------------------------------------------ api
    def _start(self, question: str, history, thread_id: str | None) -> tuple[dict, dict]:
        config = {"configurable": {"thread_id": thread_id or f"tmp-{uuid.uuid4()}"}}
        state: dict = {"question": question, **_TURN_RESET}
        if history:  # explicit history (CLI / evaluation) is appended to the thread's memory
            state["history"] = list(history)
        return state, config

    def ask(self, question: str, history: list[tuple[str, str]] | None = None,
            route: str | None = None, thread_id: str | None = None) -> AgentState:
        """Run the graph for one question.

        - ``thread_id``: conversation id; the LangGraph checkpointer remembers previous turns.
        - ``history``: optional explicit history (when no thread is used).
        - ``route``: force a route (skips contextualisation and routing), useful for evaluation.
        """
        if route:
            state: AgentState = {"question": question, "history": list(history or []), "trace": [],
                                 "route": route, "route_reason": "forced"}
            return self._run_from(self.after_router(state), state)
        state, config = self._start(question, history, thread_id)
        return self.graph.invoke(state, config)

    def stream(self, question: str, thread_id: str | None = None,
               history: list[tuple[str, str]] | None = None) -> Iterator[tuple[str, dict]]:
        """Yield ``(node_name, update)`` as each node finishes, then ``("__end__", final_state)``."""
        state, config = self._start(question, history, thread_id)
        for chunk in self.graph.stream(state, config, stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update or {}
        yield "__end__", self.graph.get_state(config).values

    def history(self, thread_id: str) -> list[tuple[str, str]]:
        values = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        return [tuple(t) for t in values.get("history", [])]

    def _run_from(self, node: str, state: AgentState) -> AgentState:
        nodes = {"retrieve_docs": (self.node_retrieve_docs, self.after_docs),
                 "generate_sql": (self.node_generate_sql, lambda s: "execute_sql"),
                 "execute_sql": (self.node_execute_sql, self.after_execute),
                 "synthesize": (self.node_synthesize, lambda s: END)}
        while node != END:
            fn, nxt = nodes[node]
            state = {**state, **fn(state)}
            node = nxt(state)
        return state


def build_context(state: AgentState) -> str:
    parts: list[str] = []
    for h in state.get("policy_hits") or []:
        parts.append(f"[{h['citation']}] {h['title']} (v{h['version']}, en vigueur depuis "
                     f"{h['effective_date']})\n{h['text']}")
    res = state.get("sql_result")
    if res:
        if res.get("error"):
            parts.append(f"SQL QUERY FAILED after {len(state.get('sql_attempts', []))} attempts: {res['error']}")
        else:
            cols, rows = res["columns"], res["rows"][:30]
            table = "\n".join([" | ".join(cols)] + [" | ".join(map(str, r)) for r in rows])
            more = f"\n({len(res['rows'])} rows, truncated)" if res.get("truncated") or len(res["rows"]) > 30 else ""
            parts.append(f"SQL RESULT (database)\nQuery: {res['sql']}\n{table or '(no rows)'}{more}")
    return "\n\n---\n\n".join(parts) or "(empty context)"


def check_citations(answer: str, hits: list[dict]) -> tuple[list[dict], list[str]]:
    """Return the citations used in the answer that match retrieved passages, plus invalid ones."""
    # LLMs sometimes emit typographic hyphens (U+2010-U+2014) or non-breaking spaces
    answer = re.sub("[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", answer).replace("\u00a0", " ").replace("\u202f", " ")
    by_key = {h["citation"].replace(" ", ""): h for h in hits}
    valid: dict[str, dict] = {}
    invalid: list[str] = []
    for doc_id, sec in CITATION_RE.findall(answer):
        key = f"{doc_id}§{sec}"
        hit = by_key.get(key) or by_key.get(f"{doc_id}§{sec.split('.')[0]}")
        if hit:
            valid.setdefault(hit["citation"], {k: hit[k] for k in ("citation", "title", "section_title", "version", "effective_date", "source", "text")})
        else:
            invalid.append(f"{doc_id} §{sec}")
    return list(valid.values()), sorted(set(invalid))


_AGENT: OlistAgent | None = None


def get_agent() -> OlistAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = OlistAgent()
    return _AGENT
