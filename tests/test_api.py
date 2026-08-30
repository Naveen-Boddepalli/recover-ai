"""The HTTP surface the Next.js frontend consumes (api/).

Two things are worth asserting and nothing else is:

  1. The panels report the same arithmetic the Streamlit dashboard reports.
     `dashboard/app.py` is the reference implementation; if these drift, the
     two frontends disagree about how much money was recovered, which is the
     worst possible bug in this repo.
  2. The service is read-only. That is a property of the connection, so it is
     testable rather than a promise in a docstring.
"""

from __future__ import annotations

import sqlite3

import pytest

fastapi = pytest.importorskip("fastapi", reason="install with: uv sync --extra api")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from api.store import DEMO_DB, conn  # noqa: E402

client = TestClient(app)

needs_demo_db = pytest.mark.skipif(
    not DEMO_DB.exists(),
    reason="no data/demo.db — run: uv run python -m eval.run_experiment --seeds 1",
)


def test_health_never_500s_even_without_data():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert set(r.json()) == {"ok", "has_db", "has_metrics", "detail"}


@needs_demo_db
def test_connection_is_read_only():
    with pytest.raises(sqlite3.OperationalError):
        conn().execute("DELETE FROM recovery_decisions")


@needs_demo_db
def test_headline_matches_the_streamlit_arithmetic():
    """Same numbers as dashboard/app.py panel 1, computed the same way."""
    c = conn()
    rows = c.execute("SELECT arm, recovered, amount_paise, recovered_paise FROM chain_outcomes")
    treat, hold = [], []
    stranded = recovered = 0
    for arm, rec, amount, rec_paise in rows:
        (treat if arm == "treatment" else hold).append(rec)
        if arm == "treatment":
            stranded += amount
            recovered += rec_paise
    rate_t = sum(treat) / len(treat)
    rate_h = sum(hold) / len(hold)

    h = client.get("/api/headline").json()
    assert h["stranded"]["paise"] == stranded
    assert h["recovered"]["paise"] == recovered
    assert h["incremental"]["paise"] == int((rate_t - rate_h) * stranded)
    assert h["rate_treatment"] == pytest.approx(rate_t)
    assert h["rate_holdout"] == pytest.approx(rate_h)


@needs_demo_db
def test_money_crosses_the_wire_as_paise_and_display():
    """The frontend must never have to format ₹ itself (runtime/money.py)."""
    row = client.get("/api/queue?limit=1").json()[0]
    for field in ("amount", "ev"):
        assert isinstance(row[field]["paise"], int)
        assert row[field]["display"].lstrip("-").startswith("₹")


@needs_demo_db
def test_queue_filters_are_applied_in_sql():
    unfiltered = client.get("/api/queue?limit=200").json()
    cls = unfiltered[0]["canonical_class"]
    filtered = client.get(f"/api/queue?limit=200&canonical_class={cls}").json()
    assert filtered
    assert {r["canonical_class"] for r in filtered} == {cls}

    overrides = client.get("/api/queue?limit=200&overrides_only=true").json()
    # An override is policy vetoing the model — exploration is not an override.
    assert all(r["overridden"] and not r["exploration"] for r in overrides)


@needs_demo_db
def test_trace_carries_the_full_candidate_table_and_the_runner_up():
    root = client.get("/api/queue?limit=1").json()[0]["root_attempt_id"]
    t = client.get(f"/api/trace/{root}").json()
    assert t["steps"]
    for step in t["steps"]:
        actions = [c["action"] for c in step["candidates"]]
        # STOP is a first-class candidate; without it this is a retry bot.
        assert "STOP" in actions
        assert sum(c["chosen"] for c in step["candidates"]) == 1
        if step["runner_up"]:
            assert (
                step["runner_up"]["worth"]["paise"]
                == step["ev"]["paise"] - step["runner_up"]["ev"]["paise"]
            )


def test_unknown_attempt_is_404_not_500():
    r = client.get("/api/trace/A-does-not-exist")
    assert r.status_code in (404, 503)


@needs_demo_db
def test_no_route_mutates_anything():
    """Every route is a GET; the app exposes no write verbs at all."""
    methods = {m for route in app.routes for m in getattr(route, "methods", set())}
    assert methods <= {"GET", "HEAD"}
