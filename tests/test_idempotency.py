"""No double charges. Ever. (plan.md §9 G-IDEM, §12.3 safety, §25.)

A retry that charges twice is the bug that turns this project from a demo into
a liability, so the guard is a database UNIQUE constraint and this test
includes the concurrent case, not just the sequential one.
"""

from __future__ import annotations

import sqlite3
import threading

import numpy as np
import pytest

from runtime.config import load_config
from runtime.db import init_db
from sim.executor import ExecResult, RecoveryChain, SimulatedPSP, idempotency_key
from sim.oracle import HiddenCustomer, OutageSchedule
from taxonomy.canonical import Action, Arm, FailureClass, Rail


def _chain() -> RecoveryChain:
    return RecoveryChain(
        root_attempt_id="A-000001",
        order_id="O-C-00001-000",
        customer_id="C-00001",
        merchant_id="M-ecom_low_ticket",
        instrument_token="tok_C-00001_upi",
        rail=Rail.UPI,
        psp="razorpay",
        amount_paise=1_250_000,
        true_class=FailureClass.TRANSIENT_TIMEOUT,
        arm=Arm.TREATMENT,
        failed_at=1_000_000,
    )


def _seed_rows(conn) -> None:
    """Minimal valid parent rows — foreign keys are ON, as they are in prod."""
    conn.execute(
        "INSERT INTO merchants VALUES ('M-ecom_low_ticket','ecom_low_ticket',0.30,10000000)"
    )
    conn.execute("INSERT INTO customers (customer_id, arm) VALUES ('C-00001','treatment')")
    conn.execute(
        "INSERT INTO instruments VALUES ('tok_C-00001_upi','C-00001','upi',0,NULL,NULL,'npci')"
    )
    conn.execute(
        "INSERT INTO payment_attempts (attempt_id, merchant_id, customer_id, order_id, "
        "amount_paise, rail, instrument_token, is_recurring, attempted_at, status, psp, "
        "psp_code, psp_message) VALUES ('A-000001','M-ecom_low_ticket','C-00001',"
        "'O-C-00001-000',1250000,'upi','tok_C-00001_upi',0,1000000,'failed','razorpay',"
        "'U69','Transaction timed out at NPCI switch')"
    )
    conn.execute(
        "INSERT INTO recovery_decisions (decision_id, attempt_id, root_attempt_id, "
        "decided_at, chosen_action, intended_action, ev_paise, p_success, propensity, "
        "policy_version, gate_verdict, candidate_evs, arm_id) "
        "VALUES ('D-1','A-000001','A-000001',1000000,'RETRY_NOW','RETRY_NOW',0,0.5,1.0,"
        "'v0','approved','[]','treatment')"
    )


def _psp(conn) -> SimulatedPSP:
    cfg = load_config()
    hidden = {"C-00001": HiddenCustomer("C-00001", 1, 0.5, 0.6, 0.8, 0.1, 0.05)}
    return SimulatedPSP(
        conn,
        hidden,
        OutageSchedule(),
        np.random.default_rng(7),
        cfg["action_cost_paise"],
        7,
    )


@pytest.fixture
def conn(tmp_path):
    c = init_db(tmp_path / "idem.db", reset=True)
    _seed_rows(c)
    yield c
    c.close()


def test_key_is_deterministic_and_intent_scoped():
    k1 = idempotency_key("O-1", Action.RETRY_NOW, 500)
    assert k1 == idempotency_key("O-1", Action.RETRY_NOW, 500)
    assert k1 != idempotency_key("O-1", Action.RETRY_NOW, 501)  # different slot
    assert k1 != idempotency_key("O-1", Action.RETRY_SCHEDULED, 500)  # different action
    assert k1 != idempotency_key("O-2", Action.RETRY_NOW, 500)  # different order


def test_replaying_the_same_intent_is_suppressed_not_charged(conn):
    psp, chain = _psp(conn), _chain()
    first = psp.execute("D-1", chain, Action.RETRY_NOW, at=1_000_600, slot=1_000_600)
    second = psp.execute("D-1", chain, Action.RETRY_NOW, at=1_000_900, slot=1_000_600)

    assert not first.replayed
    assert second.replayed and second.result is ExecResult.SUPPRESSED
    assert second.recovered_paise == 0 and second.cost_paise == 0
    rows = conn.execute("SELECT COUNT(*) FROM recovery_executions").fetchone()[0]
    assert rows == 1, "a replayed intent must not create a second execution"


def test_settlement_creates_exactly_one_recovering_attempt(conn):
    psp, chain = _psp(conn), _chain()
    r = psp.execute("D-1", chain, Action.RETRY_NOW, at=1_000_600, slot=1_000_600)
    if r.result is ExecResult.SUCCESS:
        psp.settle(chain, r.execution_id, Action.RETRY_NOW, r.settles_at)
        n = conn.execute(
            "SELECT COUNT(*) FROM payment_attempts WHERE parent_attempt_id='A-000001'"
        ).fetchone()[0]
        assert n == 1
        assert chain.recovered_paise == chain.amount_paise


def test_concurrent_double_execute_charges_once(tmp_path):
    """Two workers racing on the same intent: exactly one may charge."""
    db = tmp_path / "race.db"
    init_db(db, reset=True).close()
    setup = sqlite3.connect(db, isolation_level=None)
    setup.execute("PRAGMA foreign_keys = ON")
    _seed_rows(setup)
    setup.close()

    results, barrier = [], threading.Barrier(8)

    def worker() -> None:
        c = sqlite3.connect(db, timeout=10, isolation_level=None)
        c.row_factory = sqlite3.Row
        psp, chain = _psp(c), _chain()
        barrier.wait()
        try:
            results.append(psp.execute("D-1", chain, Action.RETRY_NOW, 1_000_600, 1_000_600))
        finally:
            c.close()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    charged = [r for r in results if not r.replayed]
    assert len(charged) == 1, f"{len(charged)} concurrent executions charged the customer"
    assert len(results) == 8

    c = sqlite3.connect(db)
    assert c.execute("SELECT COUNT(*) FROM recovery_executions").fetchone()[0] == 1
    assert (
        c.execute("SELECT COUNT(*) FROM recovery_executions WHERE result='pending'").fetchone()[0]
        == 0
    ), "a reserved key must be resolved, not left dangling"
    c.close()


def test_a_repeatedly_failing_job_is_killed_not_redelivered_forever():
    """Poison pill. `Job.is_poisoned` stated this rule; nothing enforced it.

    A handler that raises every time leaves the lease to expire, the job goes
    back to 'pending', and it is claimed again — forever. MAX_ATTEMPTS has to
    be checked at claim time or the durable queue becomes a hot loop.
    """
    from runtime.scheduler import LEASE_SECONDS, MAX_ATTEMPTS, Scheduler

    conn = init_db(":memory:")
    s = Scheduler(conn)
    job_id = s.enqueue("retry", "A-1", run_at=0)

    now = 0
    for _ in range(MAX_ATTEMPTS):
        claimed = s.claim_due(now)
        assert [j.job_id for j in claimed] == [job_id]
        now += LEASE_SECONDS + 1
        assert s.release_expired_leases(now) == 1

    # The next claim must retire it rather than hand it out again.
    assert s.claim_due(now) == []
    state = conn.execute("SELECT state FROM scheduler_jobs WHERE job_id=?", (job_id,)).fetchone()[
        "state"
    ]
    assert state == "dead"
