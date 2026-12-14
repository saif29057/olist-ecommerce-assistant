"""MCP server exposing the assistant's tools.

Tools
-----
- ``run_sql``         : execute a read-only SQL SELECT on the Olist SQLite DB
- ``search_policies`` : semantic/lexical search over business policies, with citations
- ``explain_schema``  : documentation of tables, columns and joins

Run it over stdio (used by the agent and by Claude Desktop / MCP Inspector)::

    python -m olist_assistant.mcp_server

or over HTTP: ``python -m olist_assistant.mcp_server --transport streamable-http``
"""
from __future__ import annotations

import argparse
import json

from mcp.server.fastmcp import FastMCP

from olist_assistant.db import sql_tools
from olist_assistant.rag import ingest, retriever

mcp = FastMCP(
    "olist-assistant",
    instructions=(
        "Tools to answer questions about the Olist Brazilian e-commerce marketplace: "
        "call explain_schema before writing SQL, run_sql for figures (read-only SQLite), "
        "search_policies for business rules (always cite the returned [doc_id §section])."
    ),
)


@mcp.tool()
def run_sql(query: str, limit: int = 200) -> str:
    """Execute ONE read-only SQL SELECT on the Olist SQLite database.

    Args:
        query: a single SELECT (or WITH ... SELECT) statement in SQLite dialect.
        limit: maximum number of rows returned (default 200, max 1000).

    Returns a JSON object: {sql, columns, rows, truncated, error, elapsed_ms}.
    Any write statement (INSERT, UPDATE, DROP, PRAGMA, ...) is rejected.
    """
    res = sql_tools.run_sql(query, row_limit=max(1, min(int(limit), 1000)))
    return json.dumps(res.to_dict(), ensure_ascii=False, default=str)


@mcp.tool()
def search_policies(query: str, k: int = 4, category: str | None = None, doc_id: str | None = None) -> str:
    """Search the business policy documents (returns, shipping, payment, sellers, ...).

    Args:
        query: natural-language question or keywords (French or English).
        k: number of passages to return (default 4).
        category: optional metadata filter, one of: retours, livraison, paiement, annulation,
            vendeurs, avis, confidentialité, promotions, service client.
        doc_id: optional filter on a single policy id, e.g. POL-SHP-002.

    Returns a JSON list of passages with citation, title, version, effective_date and text.
    """
    hits = retriever.search_policies(query, k=max(1, min(int(k), 20)), category=category, doc_id=doc_id)
    return json.dumps([h.to_dict() for h in hits], ensure_ascii=False)


@mcp.tool()
def explain_schema(table: str | None = None, with_samples: bool = False) -> str:
    """Describe the Olist database schema (all tables, or one table), its joins and SQLite tips.

    Args:
        table: optional table name (customers, orders, order_items, order_payments,
            order_reviews, products, sellers, category_translation, geolocation).
        with_samples: include 3 sample rows per table.
    """
    return sql_tools.explain_schema(table, with_samples=with_samples)


@mcp.resource("policies://index")
def policies_index() -> str:
    """List of available policy documents with their metadata."""
    return json.dumps(ingest.list_policies(), ensure_ascii=False, indent=2)


def main() -> None:
    p = argparse.ArgumentParser(description="Olist assistant MCP server")
    p.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    args = p.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
