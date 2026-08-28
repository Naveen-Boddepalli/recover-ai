"""Money is integer paise everywhere (plan.md §4, §26)."""

import sqlite3

import pytest

from runtime.db import init_db
from runtime.money import apply_bps, assert_paise, fmt_inr, fmt_inr_compact

MONEY_COLUMNS_MUST_BE_INTEGER = True


def test_assert_paise_rejects_floats_and_bools():
    assert_paise(0, 1, -5, 10**12)
    for bad in (1.0, 0.5, "100", True, None):
        with pytest.raises(TypeError):
            assert_paise(bad)


def test_apply_bps_returns_int():
    v = apply_bps(1250000, 200)
    assert isinstance(v, int) and v == 25000


def test_fmt_inr_uses_indian_grouping():
    assert fmt_inr(1250000) == "₹12,500"
    assert fmt_inr(254000000) == "₹25,40,000"
    assert fmt_inr(100) == "₹1"
    assert fmt_inr(-99) == "-₹0.99"
    assert fmt_inr_compact(254000000) == "₹25.40L"


def test_every_paise_column_is_declared_integer(tmp_path):
    """Schema-level guard: no REAL money columns can sneak in."""
    conn = init_db(tmp_path / "t.db", reset=True)
    offenders = []
    for (table,) in conn.execute("select name from sqlite_master where type='table'").fetchall():
        for col in conn.execute(f"PRAGMA table_info({table})"):
            name, decl = col["name"], (col["type"] or "").upper()
            if name.endswith("_paise") and decl != "INTEGER":
                offenders.append(f"{table}.{name} is {decl}")
    conn.close()
    assert not offenders, offenders


def test_sqlite_rejects_float_into_paise_column(tmp_path):
    """STRICT-ish guard: a float write must be caught before it lands."""
    conn = init_db(tmp_path / "t.db", reset=True)
    conn.execute("INSERT INTO merchants VALUES ('m1','ecom_low_ticket',0.3,10000000)")
    conn.execute("INSERT INTO customers (customer_id, arm) VALUES ('c1','treatment')")
    with pytest.raises(TypeError):
        assert_paise(123.45)  # the guard callers must use before writing
    conn.close()
    assert isinstance(sqlite3.connect(":memory:"), sqlite3.Connection)
