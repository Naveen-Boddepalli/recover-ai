"""Audit trail, harm receipts, equity cut (scripts/audit_export.py).

The tests that matter are the ones protecting a customer-facing artefact:
every gate rule must have a plain-language gloss, every action must have one
too, and the receipt must never leave an override unexplained. A receipt that
says "we did X" without saying why we did not do what we preferred is the
thing this module exists to prevent.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from agent.policy_gate import RULES, _rule_id
from scripts.audit_export import (
    ACTION_INFINITIVE,
    ACTION_PLAIN,
    CSV_COLUMNS,
    RULE_PLAIN,
    decision_rows,
    equity,
    receipt,
    write_csv,
)
from taxonomy.canonical import Action

REPO = Path(__file__).resolve().parent.parent
DEMO_DB = REPO / "data" / "demo.db"

needs_demo_db = pytest.mark.skipif(
    not DEMO_DB.exists(),
    reason="no data/demo.db — run: uv run python -m eval.run_experiment --seeds 1",
)


@pytest.fixture
def conn():
    c = sqlite3.connect(f"file:{DEMO_DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    yield c
    c.close()


# ------------------------------------------------- the glosses must be total


def test_every_gate_rule_has_a_plain_language_gloss():
    """`receipt` indexes RULE_PLAIN directly, so a gap is a KeyError on a
    customer-facing artefact. Derived from RULES rather than ALL_RULE_IDS,
    because ALL_RULE_IDS is itself missing G-CAPACITY and G-APPLICABLE.
    """
    missing = [_rule_id(r) for r in RULES if _rule_id(r) not in RULE_PLAIN]
    assert not missing, f"no plain-language gloss for: {missing}"


def test_idempotency_rule_has_a_gloss():
    """G-IDEM is checked outside the RULES tuple, so it is easy to miss."""
    assert "G-IDEM" in RULE_PLAIN


def test_every_action_has_both_a_past_and_a_base_form():
    for a in Action:
        assert a.value in ACTION_PLAIN, a.value
        assert a.value in ACTION_INFINITIVE, a.value


def test_glosses_do_not_leak_rule_ids_to_customers():
    for rule_id, text in RULE_PLAIN.items():
        assert rule_id not in text
        assert not text[0].isupper(), f"{rule_id} gloss must continue a sentence"


# ----------------------------------------------------------- the audit trail


@needs_demo_db
def test_one_row_per_decision(conn):
    rows = decision_rows(conn)
    n = conn.execute("SELECT COUNT(*) FROM recovery_decisions").fetchone()[0]
    assert len(rows) == n
    assert len({r["decision_id"] for r in rows}) == n


@needs_demo_db
def test_override_flag_matches_the_actions(conn):
    for r in decision_rows(conn):
        assert r["policy_overridden"] == int(r["intended_action"] != r["chosen_action"])


@needs_demo_db
def test_overrides_almost_always_carry_a_reason(conn):
    """The rule that vetoed the INTENDED action lives in the EV table, not on
    the row. Reading it off the row alone explained 64 of 1456 overrides.
    """
    ov = [r for r in decision_rows(conn) if r["policy_overridden"]]
    assert ov
    explained = [r for r in ov if r["intended_veto_rule"] or r["gate_rule_fired"]]
    assert len(explained) / len(ov) > 0.9


@needs_demo_db
def test_recorded_veto_rules_are_all_glossed(conn):
    """A rule firing in real data with no gloss would crash a receipt."""
    seen = {r["intended_veto_rule"] for r in decision_rows(conn) if r["intended_veto_rule"]}
    assert seen
    assert seen <= set(RULE_PLAIN), seen - set(RULE_PLAIN)


@needs_demo_db
def test_csv_round_trips(conn, tmp_path):
    rows = decision_rows(conn)
    out = tmp_path / "decisions.csv"
    write_csv(rows, out)
    with out.open() as fh:
        got = list(csv.DictReader(fh))
    assert len(got) == len(rows)
    assert list(got[0]) == CSV_COLUMNS


@needs_demo_db
def test_csv_carries_no_raw_json_blobs(conn, tmp_path):
    """The audit trail is for a human reviewer, not a rehydrator."""
    out = tmp_path / "decisions.csv"
    write_csv(decision_rows(conn), out)
    assert "candidate_evs" not in CSV_COLUMNS
    assert "context_json" not in CSV_COLUMNS


# --------------------------------------------------------------- receipts


@needs_demo_db
def test_receipt_for_an_unknown_customer_is_not_an_exception(conn):
    assert "No such customer" in receipt(conn, "C-nope")


@needs_demo_db
def test_receipt_explains_every_override_it_shows(conn):
    rows = decision_rows(conn)
    cid = next(r["customer_id"] for r in rows if r["policy_overridden"] and r["intended_veto_rule"])
    text = receipt(conn, cid, rows)
    assert "We would have preferred to" in text


@needs_demo_db
def test_receipt_uses_decision_time_distress_not_the_dead_column(conn):
    """`customers.distress_score` is a static seed column left at 0.0."""
    static = conn.execute("SELECT MAX(distress_score) FROM customers").fetchone()[0]
    assert static == 0.0, "if this column is populated, revisit the receipt"
    rows = decision_rows(conn)
    cid = rows[0]["customer_id"]
    assert "highest distress score while we were deciding" in receipt(conn, cid, rows)


@needs_demo_db
def test_receipt_never_prints_a_bare_rule_id(conn):
    rows = decision_rows(conn)
    cids = {r["customer_id"] for r in rows if r["policy_overridden"]}
    for cid in list(cids)[:25]:
        text = receipt(conn, cid, rows)
        for rule_id in RULE_PLAIN:
            assert rule_id not in text, f"{cid} leaked {rule_id}"


# ------------------------------------------------------------- equity cut


@needs_demo_db
def test_equity_bands_partition_the_treatment_decisions(conn):
    total = conn.execute(
        "SELECT COUNT(*) FROM recovery_decisions "
        "WHERE context_json IS NOT NULL AND arm_id='treatment'"
    ).fetchone()[0]
    assert sum(b["n_decisions"] for b in equity(conn)) == total


@needs_demo_db
def test_equity_shares_are_proportions(conn):
    for b in equity(conn):
        for key in ("retry_share", "nsf_retry_share", "contact_share", "stop_share"):
            assert 0.0 <= b[key] <= 1.0, (b["band"], key, b[key])


@needs_demo_db
def test_lowest_distress_band_has_no_nsf_redebits(conn):
    """Structural, not a policy win — and the report must say so.

    `distress` is 0.28*nsf + 0.45*fail_rate, so one shortfall already scores
    0.28. Below 0.2 there is no shortfall in the window to re-debit.
    """
    assert equity(conn)[0]["nsf_retry_share"] == 0.0


@needs_demo_db
def test_redebiting_falls_as_distress_rises(conn):
    """The claim `G-DISTRESS` exists to support, over the bands where
    re-debiting is possible at all."""
    live = [b for b in equity(conn) if b["n_decisions"] >= 50 and b["nsf_retry_share"] > 0]
    assert len(live) >= 2
    assert live[-1]["nsf_retry_share"] < live[0]["nsf_retry_share"]
