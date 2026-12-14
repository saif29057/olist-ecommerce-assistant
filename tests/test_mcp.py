import json

import pytest

from olist_assistant import mcp_server
from olist_assistant.config import settings
from olist_assistant.tools import DirectBackend, MCPBackend, langchain_tools


def test_mcp_tool_functions_return_json():
    hits = json.loads(mcp_server.search_policies("frais de port offerts", k=2))
    assert hits[0]["doc_id"] == "POL-SHP-002"
    res = json.loads(mcp_server.run_sql("DELETE FROM orders"))
    assert res["error"]


def test_langchain_tools_have_schemas():
    names = {t.name for t in langchain_tools(DirectBackend())}
    assert names == {"run_sql", "search_policies", "explain_schema"}


@pytest.mark.skipif(not settings.db_path.exists(), reason="Olist DB not built")
def test_mcp_backend_over_stdio():
    b = MCPBackend()
    try:
        assert b.run_sql("SELECT COUNT(*) FROM sellers")["rows"][0][0] == 3095
        assert b.search_policies("commission", k=1)[0]["doc_id"] == "POL-SEL-005"
        assert "order_items" in b.explain_schema()
    finally:
        b.close()
