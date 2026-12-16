"""Streamlit web UI — ``streamlit run app/streamlit_app.py``."""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from olist_assistant.config import settings  # noqa: E402

st.set_page_config(page_title="Olist Data & Policy Assistant", page_icon="🛒", layout="wide")

EXAMPLES = [
    "Combien de jours ai-je pour retourner un produit ?",
    "Quelles sont les 5 catégories qui génèrent le plus de chiffre d'affaires ?",
    "Combien de commandes livrées avec plus de 7 jours de retard donnent droit au remboursement des frais de port ?",
    "Quel est le taux de commission et combien la marketplace a-t-elle gagné en 2017 ?",
    "Quelle est la note moyenne des commandes livrées en retard comparée à celles à l'heure ?",
]
STEP_LABEL = {
    "contextualize": "🔁 Reformulation de la question de suivi",
    "router": "🧭 Routage",
    "retrieve_docs": "📄 Recherche dans les politiques",
    "generate_sql": "✍️ Génération de la requête SQL",
    "execute_sql": "🗄️ Exécution SQL (lecture seule)",
    "synthesize": "💬 Rédaction de la réponse citée",
}
ROUTE_BADGE = {"sql": "🗄️ SQL", "docs": "📄 Politiques", "both": "🔀 SQL + Politiques", "general": "💬 Général"}
KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "google_genai": "GOOGLE_API_KEY",
           "anthropic": "ANTHROPIC_API_KEY", "mistralai": "MISTRAL_API_KEY"}


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🛒 Olist Assistant")
    st.caption("RAG + Text-to-SQL + MCP + LangGraph")
    st.markdown(f"**LLM** : `{settings.llm_provider}` / `{settings.llm_model}`")
    key_env = KEY_ENV.get(settings.llm_provider)
    if key_env and not os.getenv(key_env):
        k = st.text_input(f"{key_env}", type="password", help="Ou définissez-la dans le fichier .env")
        if k:
            os.environ[key_env] = k
    mode = st.radio("Mode", ["Workflow LangGraph (routeur)", "Agent ReAct (tool calling)"])
    router = st.selectbox("Routeur", ["llm", "classifier", "keyword"],
                          index=["llm", "classifier", "keyword"].index(settings.router),
                          disabled=mode.startswith("Agent"))
    backend_kind = st.selectbox("Accès aux outils", ["direct", "mcp"],
                                index=0 if settings.tool_backend != "mcp" else 1,
                                help="mcp = les outils sont appelés via le serveur MCP (stdio)")
    if st.button("🗑️ Nouvelle conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
    if not settings.db_path.exists():
        st.error("Base SQLite absente : lancez `python scripts/download_data.py` puis "
                 "`python -m olist_assistant.db.loader`.")


@st.cache_resource(show_spinner="Initialisation de l'agent…")
def get_agent(router: str, backend_kind: str):
    from olist_assistant.agent.graph import OlistAgent
    from olist_assistant.tools import get_backend
    return OlistAgent(router=router, backend=get_backend(backend_kind))


@st.cache_resource(show_spinner="Initialisation de l'agent ReAct…")
def get_react(backend_kind: str):
    from olist_assistant.agent.react import build_react_agent
    from olist_assistant.tools import get_backend
    return build_react_agent(backend=get_backend(backend_kind))


def render_details(msg: dict) -> None:
    if msg.get("route"):
        st.caption(f"Route : **{ROUTE_BADGE.get(msg['route'], msg['route'])}** — {msg.get('route_reason', '')}")
    res = msg.get("sql_result")
    if msg.get("sql"):
        with st.expander("🗄️ Requête SQL et résultat", expanded=False):
            st.code(msg["sql"], language="sql")
            if res and not res.get("error") and res.get("rows"):
                df = pd.DataFrame(res["rows"], columns=res["columns"])
                st.dataframe(df, use_container_width=True, hide_index=True)
                num = df.select_dtypes("number").columns
                if len(df) > 1 and len(df.columns) == 2 and len(num) == 1 and df.columns[0] not in num:
                    st.bar_chart(df.set_index(df.columns[0]))
            elif res and res.get("error"):
                st.error(res["error"])
            if msg.get("sql_attempts"):
                st.caption(f"{len(msg['sql_attempts'])} tentative(s) corrigée(s) automatiquement")
    if msg.get("citations"):
        with st.expander(f"📄 Sources ({len(msg['citations'])})", expanded=True):
            for c in msg["citations"]:
                st.markdown(f"**[{c['citation']}]** {c['title']} — *{c['section_title']}*  \n"
                            f"<small>version {c['version']} · en vigueur depuis {c['effective_date']} · "
                            f"`policies/{c['source']}`</small>", unsafe_allow_html=True)
                st.caption(c["text"])
    if msg.get("invalid_citations"):
        st.warning("Citations non vérifiées : " + ", ".join(msg["invalid_citations"]))
    if msg.get("tool_calls"):
        with st.expander("🔧 Appels d'outils"):
            st.json(msg["tool_calls"])
    if msg.get("trace"):
        with st.expander("🧭 Trace du graphe"):
            st.dataframe(pd.DataFrame(msg["trace"]), use_container_width=True, hide_index=True)


# Root-level chat input: Streamlit pins it to the bottom of the page.
typed = st.chat_input("Posez votre question (données Olist ou politiques)…")

tab_chat, tab_docs, tab_schema, tab_bench = st.tabs(["💬 Assistant", "📄 Politiques", "🗄️ Schéma", "📊 Benchmarks"])

# --------------------------------------------------------------------------- chat
with tab_chat:
    st.session_state.setdefault("messages", [])
    if not st.session_state.messages:
        st.markdown("#### Posez une question sur les données Olist ou sur les politiques de la marketplace")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Commandes (2016-2018)", "99 441")
        k2.metric("Politiques indexées", "9")
        k3.metric("Sections citables", "50")
        k4.metric("Outils MCP", "3")
        st.caption("Exemples :")
        cols = st.columns(len(EXAMPLES))
        for c, ex in zip(cols, EXAMPLES, strict=False):
            if c.button(ex, use_container_width=True):
                st.session_state.pending = ex
                st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_details(m)

    question = typed or st.session_state.pop("pending", None)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Réflexion…"):
                try:
                    if mode.startswith("Agent"):
                        from olist_assistant.agent.react import ask_react
                        out = ask_react(question, agent=get_react(backend_kind))
                        msg = {"role": "assistant", "content": out["answer"], "tool_calls": out["tool_calls"]}
                    else:
                        st.session_state.setdefault("thread_id", str(uuid.uuid4()))
                        out = None
                        with st.status("L'agent travaille…", expanded=True) as status:
                            for node, upd in get_agent(router, backend_kind).stream(
                                    question, thread_id=st.session_state.thread_id):
                                if node == "__end__":
                                    out = upd
                                    break
                                detail = ""
                                if node == "contextualize" and upd.get("standalone") not in (None, question):
                                    detail = f" → *{upd['standalone']}*"
                                elif node == "router":
                                    detail = f" → **{ROUTE_BADGE.get(upd.get('route'), upd.get('route'))}**"
                                elif node == "retrieve_docs":
                                    detail = " → " + ", ".join(h["citation"] for h in upd.get("policy_hits", []))
                                elif node == "execute_sql":
                                    res = upd.get("sql_result", {})
                                    detail = f" → ⚠️ {res['error']}" if res.get("error") else f" → {len(res.get('rows', []))} ligne(s)"
                                if node != "contextualize" or detail:
                                    st.write(STEP_LABEL.get(node, node) + detail)
                            status.update(label="Terminé", state="complete", expanded=False)
                        msg = {"role": "assistant", "content": out["answer"],
                               **{k: out.get(k) for k in ("route", "route_reason", "standalone", "sql", "sql_result",
                                                          "sql_attempts", "citations", "invalid_citations", "trace")}}
                except Exception as exc:  # noqa: BLE001
                    msg = {"role": "assistant", "content": f"⚠️ Erreur : `{type(exc).__name__}: {exc}`\n\n"
                           "Vérifiez la clé API et le modèle dans le fichier `.env`."}
            st.markdown(msg["content"])
            render_details(msg)
        st.session_state.messages.append(msg)

# --------------------------------------------------------------------------- policies explorer
with tab_docs:
    from olist_assistant.rag.ingest import list_policies
    from olist_assistant.rag.retriever import search_policies

    pols = pd.DataFrame(list_policies())
    st.dataframe(pols, use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns([3, 1, 1])
    q = c1.text_input("Recherche dans les politiques", "remboursement boleto")
    cat = c2.selectbox("Catégorie", [""] + sorted(pols["category"].unique()))
    kind = c3.selectbox("Retriever", ["hybrid", "bm25", "tfidf", "hybrid_lexical", "dense"])
    if q:
        try:
            for h in search_policies(q, k=5, category=cat or None, retriever=kind):
                st.markdown(f"**{h.rank}. [{h.citation}]** {h.doc.metadata['title']} — "
                            f"*{h.doc.metadata['section_title']}* (score {h.score:.3f})")
                st.caption(h.doc.page_content)
        except Exception as exc:  # noqa: BLE001
            st.error(f"{type(exc).__name__}: {exc}")

# --------------------------------------------------------------------------- schema
with tab_schema:
    from olist_assistant.db.sql_tools import explain_schema, run_sql

    st.markdown(explain_schema())
    st.markdown("#### Console SQL (lecture seule)")
    sql = st.text_area("SQL", "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1 ORDER BY n DESC")
    if st.button("Exécuter"):
        r = run_sql(sql)
        if r.ok:
            st.dataframe(pd.DataFrame(r.rows, columns=r.columns), use_container_width=True, hide_index=True)
            st.caption(f"{len(r.rows)} lignes · {r.elapsed_ms:.0f} ms")
        else:
            st.error(r.error)

# --------------------------------------------------------------------------- benchmarks
with tab_bench:
    res_dir = ROOT / "eval" / "results"
    files = sorted(res_dir.glob("*.md")) if res_dir.exists() else []
    if not files:
        st.info("Aucun résultat. Lancez les scripts de `eval/` (voir README).")
    for f in files:
        st.markdown(f.read_text(encoding="utf-8"))
