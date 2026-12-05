"""Integration checks for the current Midstone 9 read-only SQLite database."""
from __future__ import annotations

import hashlib
import sqlite3

import pytest
from sqlalchemy import inspect

from src.config import DATABASE_URL, ROOT
from src.security import UnsafeSQL, execute_readonly, readonly_sqlite_engine


def test_configured_database_tables_foreign_keys_and_readonly_select():
    assert DATABASE_URL == "sqlite:///data/midstone2.db"
    database = ROOT / "data" / "midstone2.db"
    assert database.is_file()
    engine = readonly_sqlite_engine(DATABASE_URL)
    try:
        assert set(inspect(engine).get_table_names()) >= {
            "regions", "customers", "products", "orders", "order_items"
        }
        with engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA query_only=ON")
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall() == []
            assert connection.exec_driver_sql("SELECT COUNT(*) FROM customers").scalar_one() == 128
    finally:
        engine.dispose()


def test_midstone_sql_execution_is_read_only_and_database_unchanged():
    database = ROOT / "data" / "midstone2.db"
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    columns, rows = execute_readonly(
        "SELECT SUM(o.total_amount) AS revenue FROM orders o "
        "JOIN customers c USING(customer_id) WHERE c.country='Germany' "
        "AND o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'"
    )
    assert columns == ["revenue"]
    assert len(rows) == 1 and rows[0][0] is not None
    with pytest.raises(UnsafeSQL):
        execute_readonly("UPDATE customers SET country='blocked'")
    with pytest.raises(UnsafeSQL):
        execute_readonly("SELECT 1; DELETE FROM customers")
    after = hashlib.sha256(database.read_bytes()).hexdigest()
    assert before == after


def test_database_opens_with_sqlite_readonly_uri():
    # Open using the same mode=ro URI policy as the runtime protection; only
    # read schema/data and never issue any write statement.
    from src.security import sqlite_readonly_uri
    connection = sqlite3.connect(sqlite_readonly_uri(), uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 128
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute("DELETE FROM customers")
    finally:
        connection.close()
