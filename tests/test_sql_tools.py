import pytest

from olist_assistant.config import settings
from olist_assistant.db.sql_tools import SQLSafetyError, explain_schema, run_sql, validate_sql

needs_db = pytest.mark.skipif(not settings.db_path.exists(), reason="Olist DB not built")


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders",
        "SELECT 1; DROP TABLE orders",
        "UPDATE orders SET order_status='x'",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE 'x.db' AS x",
        "WITH x AS (SELECT 1) DELETE FROM orders",
    ],
)
def test_rejects_writes(sql):
    with pytest.raises(SQLSafetyError):
        validate_sql(sql)
    assert run_sql(sql).error


def test_accepts_select_with_fences_and_semicolon():
    assert validate_sql("```sql\nSELECT 1;\n```") == "SELECT 1"


def test_keyword_inside_string_is_allowed():
    assert validate_sql("SELECT 'please delete me' AS t")


@needs_db
def test_run_sql_counts_orders():
    res = run_sql("SELECT COUNT(*) AS n FROM orders")
    assert res.ok and res.rows[0][0] == 99441


@needs_db
def test_row_limit_truncates():
    res = run_sql("SELECT order_id FROM orders", row_limit=5)
    assert len(res.rows) == 5 and res.truncated


@needs_db
def test_sql_error_is_returned_not_raised():
    res = run_sql("SELECT nope FROM orders")
    assert not res.ok and "no such column" in res.error


def test_explain_schema_lists_tables():
    txt = explain_schema()
    assert "order_items" in txt and "Relationships" in txt
    assert "Unknown table" in explain_schema("foo")


def test_few_shot_examples_are_valid_sql_and_retrieved():
    from olist_assistant.db.sql_examples import _index, format_examples, similar_examples

    examples = _index()[0]
    assert len(examples) >= 15
    for e in examples:
        assert validate_sql(e["sql"])
    top = similar_examples("Combien de commandes ont été passées chaque année ?", k=2)
    assert top[0]["question"].startswith("Combien de commandes ont été passées chaque année")
    assert "```sql" in format_examples(top) and similar_examples("x", k=0) == []
