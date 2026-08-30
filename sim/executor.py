"""Simulated PSP behind a gateway-shaped interface (plan.md §1, §11).

No real money moves and there is no PSP account, no KYC, no merchant
onboarding. The interface is shaped like a real gateway adapter so a live
adapter could be dropped in without touching the decision layer.

The important property here is **exactly-once execution**. The key ordering is:

    reserve the idempotency key  ->  perform the effect  ->  record the result

Reserving first means a crash mid-flight leaves a reserved key and NO charge,
rather than a charge with no record. Retrying a reserved key is suppressed.
A double charge is the one bug that turns this project from a demo into a
liability, so it is a UNIQUE constraint in the database, not a code convention.
"""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from dataclasses import dataclass, field

import numpy as np

from sim.backpressure import IssuerBackpressure
from sim.clock import DAY, HOUR, local_day_of_month
from sim.oracle import (
    HiddenCustomer,
    OutageSchedule,
    WorldContext,
    draw_organic_recovery,
    p_success,
)
from taxonomy.canonical import Action, Arm, ExecResult, FailureClass, Rail

A = Action

#: How long after an action the money actually lands. Retries settle at auth
#: latency; a payment link settles whenever the human gets round to it, which
#: is why slow actions get systematically under-credited by naive learners
#: (plan.md §8.3 — censoring).
SETTLE_MEAN_S: dict[Action, float] = {
    A.RETRY_NOW: 2.0,
    A.RETRY_SCHEDULED: 2.0,
    A.RETRY_ON_INFLOW: 2.0,
    A.REFRESH_INSTRUMENT: 300.0,
    A.SEND_PAYMENT_LINK: 8 * HOUR,
    A.SEND_REMINDER: 14 * HOUR,
    A.SWITCH_METHOD_PROMPT: 10 * HOUR,
    A.ESCALATE_HUMAN: 1 * DAY,
}
SETTLE_CAP_S: dict[Action, float] = {
    A.SEND_PAYMENT_LINK: 2 * DAY,
    A.SEND_REMINDER: 3 * DAY,
    A.SWITCH_METHOD_PROMPT: 3 * DAY,
    A.ESCALATE_HUMAN: 4 * DAY,
}


def idempotency_key(order_id: str, action: Action, scheduled_slot: int) -> str:
    """G-IDEM: deterministic, so a replay of the same intent collides."""
    raw = f"{order_id}|{action.value}|{int(scheduled_slot)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


@dataclass(slots=True)
class RecoveryChain:
    """One failed payment and everything we subsequently did about it."""

    root_attempt_id: str
    order_id: str
    customer_id: str
    merchant_id: str
    instrument_token: str
    rail: Rail
    psp: str
    amount_paise: int
    true_class: FailureClass
    arm: Arm
    failed_at: int
    #: Ground truth: when this chain would self-recover with NO intervention.
    organic_recovery_at: int | None = None

    retry_index: int = 0
    nsf_retries_done: int = 0  # drives G-DISTRESS
    n_contacts: int = 0
    n_actions: int = 0
    mandate_ok: bool = True
    instrument_refreshed: bool = False
    resolved: bool = False
    recovered_at: int | None = None
    recovered_paise: int = 0
    resolution: str | None = None  # agent | organic | None
    total_cost_paise: int = 0
    in_flight_until: int = 0  # G-INFLIGHT: unresolved attempt window
    history: list[tuple[int, Action, str]] = field(default_factory=list)


@dataclass(slots=True)
class ExecutionResult:
    execution_id: str
    idempotency_key: str
    action: Action
    result: ExecResult
    replayed: bool
    settles_at: int | None
    recovered_paise: int
    cost_paise: int
    latency_ms: int
    new_attempt_id: str | None
    p_true: float  # oracle probability — eval only


class SimulatedPSP:
    """Resolves actions against the hidden ground-truth model."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        hidden: dict[str, HiddenCustomer],
        outages: OutageSchedule,
        rng: np.random.Generator,
        action_cost_paise: dict[str, int],
        attribution_window_days: int,
        backpressure: IssuerBackpressure | None = None,
    ) -> None:
        self._conn = conn
        self._hidden = hidden
        self._outages = outages
        self._rng = rng
        self._cost = action_cost_paise
        self._window_days = attribution_window_days
        self._new_attempt_seq = 0
        # Inert unless world.issuer_backpressure.enabled (sim/backpressure.py).
        self.backpressure = backpressure or IssuerBackpressure()

    # -- chain lifecycle ---------------------------------------------------

    def open_chain(self, **kwargs) -> RecoveryChain:
        chain = RecoveryChain(**kwargs)
        hid = self._hidden[chain.customer_id]
        chain.organic_recovery_at = draw_organic_recovery(
            self._rng,
            hid,
            chain.true_class,
            chain.failed_at,
            self._window_days,
            self._days_to_inflow(hid, chain.failed_at),
        )
        if chain.true_class is FailureClass.MANDATE_ISSUE:
            chain.mandate_ok = False
        return chain

    def _days_to_inflow(self, hid: HiddenCustomer, t: int) -> int:
        """Whole days forward to the customer's TRUE inflow day."""
        dom = local_day_of_month(t)
        return (hid.true_inflow_day - dom) % 30

    def world_context(self, chain: RecoveryChain, t: int) -> WorldContext:
        hid = self._hidden[chain.customer_id]
        return WorldContext(
            true_class=chain.true_class,
            rail=chain.rail,
            amount_paise=chain.amount_paise,
            attempt_index=chain.retry_index,
            n_prior_contacts=chain.n_contacts,
            outage_active=self._outages.is_outage(chain.psp, chain.rail.value, t),
            days_to_inflow=self._days_to_inflow(hid, t),
            mandate_ok=chain.mandate_ok,
            seconds_since_failure=max(0, t - chain.failed_at),
        )

    def true_p(self, chain: RecoveryChain, action: Action, t: int) -> float:
        """The oracle's probability. eval/ only — never reachable from agent/.

        The frozen oracle is not touched here. When issuer backpressure is
        enabled its multiplier is applied ON TOP, so `sha256(sim/oracle.py)`
        is identical in both worlds and the second world is provable by its
        own separate hash. Read-only: scoring a counterfactual must never
        move the world, so only `execute` calls `observe_retry`.
        """
        if action is Action.STOP:
            return 0.0
        p = p_success(action, self._hidden[chain.customer_id], self.world_context(chain, t))
        if action in (A.RETRY_NOW, A.RETRY_SCHEDULED, A.RETRY_ON_INFLOW):
            p *= self.backpressure.multiplier(chain.instrument_token, t)
        return p

    # -- execution ---------------------------------------------------------

    def execute(
        self, decision_id: str, chain: RecoveryChain, action: Action, at: int, slot: int
    ) -> ExecutionResult:
        key = idempotency_key(chain.order_id, action, slot)
        exec_id = f"X-{uuid.uuid4().hex[:12]}"

        # 1. RESERVE. A UNIQUE violation here means someone already ran this
        #    exact intent — suppress rather than charge a second time.
        try:
            self._conn.execute(
                "INSERT INTO recovery_executions "
                "(execution_id, decision_id, idempotency_key, executed_at, action, result) "
                "VALUES (?,?,?,?,?,'pending')",
                (exec_id, decision_id, key, at, action.value),
            )
        except sqlite3.IntegrityError:
            return ExecutionResult(
                execution_id="",
                idempotency_key=key,
                action=action,
                result=ExecResult.SUPPRESSED,
                replayed=True,
                settles_at=None,
                recovered_paise=0,
                cost_paise=0,
                latency_ms=0,
                new_attempt_id=None,
                p_true=0.0,
            )

        # 2. PERFORM.
        cost = int(self._cost.get(action.value, 0))
        if action is Action.STOP:
            res, settles_at, p = ExecResult.FAILED, None, 0.0
        else:
            p = self.true_p(chain, action, at)
            hit = bool(self._rng.random() < p)
            res = ExecResult.SUCCESS if hit else ExecResult.FAILED
            settles_at = self._settlement_time(action, at) if hit else None

        latency_ms = int(self._rng.integers(180, 2600))

        # 3. RECORD.
        self._conn.execute(
            "UPDATE recovery_executions SET result=?, cost_paise=?, latency_ms=? "
            "WHERE execution_id=?",
            (res.value, cost, latency_ms, exec_id),
        )

        chain.n_actions += 1
        chain.total_cost_paise += cost
        chain.history.append((at, action, res.value))
        if action in (A.RETRY_NOW, A.RETRY_SCHEDULED, A.RETRY_ON_INFLOW):
            chain.retry_index += 1
            chain.in_flight_until = at + 120  # G-INFLIGHT window
            # Raise issuer pressure AFTER the draw: an attempt must not
            # degrade itself, only the ones that follow it.
            self.backpressure.record_applied(
                self.backpressure.multiplier(chain.instrument_token, at)
            )
            self.backpressure.observe_retry(chain.instrument_token, at)
        if action in (A.SWITCH_METHOD_PROMPT, A.SEND_PAYMENT_LINK, A.SEND_REMINDER):
            chain.n_contacts += 1
        if action is Action.REFRESH_INSTRUMENT and res is ExecResult.SUCCESS:
            chain.instrument_refreshed = True
            chain.mandate_ok = True

        return ExecutionResult(
            execution_id=exec_id,
            idempotency_key=key,
            action=action,
            result=res,
            replayed=False,
            settles_at=settles_at,
            recovered_paise=0,
            cost_paise=cost,
            latency_ms=latency_ms,
            new_attempt_id=None,
            p_true=p,
        )

    def _settlement_time(self, action: Action, at: int) -> int:
        mean = SETTLE_MEAN_S.get(action, 2.0)
        delay = float(self._rng.exponential(mean))
        cap = SETTLE_CAP_S.get(action)
        if cap is not None:
            delay = min(delay, cap)
        return int(at + max(1.0, delay))

    def settle(self, chain: RecoveryChain, execution_id: str, action: Action, at: int) -> str:
        """Money lands: write the recovering attempt and close the chain."""
        self._new_attempt_seq += 1
        new_id = f"R-{self._new_attempt_seq:06d}"
        self._conn.execute(
            "INSERT INTO payment_attempts (attempt_id, merchant_id, customer_id, order_id, "
            "amount_paise, currency, rail, instrument_token, is_recurring, attempted_at, "
            "status, psp, psp_code, psp_message, parent_attempt_id) "
            "VALUES (?,?,?,?,?, 'INR', ?,?,0,?, 'success', ?, '00', 'Recovered', ?)",
            (
                new_id,
                chain.merchant_id,
                chain.customer_id,
                chain.order_id,
                chain.amount_paise,
                chain.rail.value,
                chain.instrument_token,
                at,
                chain.psp,
                chain.root_attempt_id,
            ),
        )
        self._conn.execute(
            "UPDATE recovery_executions SET new_attempt_id=?, recovered_paise=? "
            "WHERE execution_id=?",
            (new_id, chain.amount_paise, execution_id),
        )
        chain.resolved = True
        chain.recovered_at = at
        chain.recovered_paise = chain.amount_paise
        chain.resolution = "agent"
        chain.in_flight_until = 0
        return new_id

    def settle_organic(self, chain: RecoveryChain, at: int) -> str:
        """The customer paid on their own. This is what the holdout measures."""
        self._new_attempt_seq += 1
        new_id = f"G-{self._new_attempt_seq:06d}"
        self._conn.execute(
            "INSERT INTO payment_attempts (attempt_id, merchant_id, customer_id, order_id, "
            "amount_paise, currency, rail, instrument_token, is_recurring, attempted_at, "
            "status, psp, psp_code, psp_message, parent_attempt_id) "
            "VALUES (?,?,?,?,?, 'INR', ?,?,0,?, 'success', ?, '00', 'Organic recovery', ?)",
            (
                new_id,
                chain.merchant_id,
                chain.customer_id,
                chain.order_id,
                chain.amount_paise,
                chain.rail.value,
                chain.instrument_token,
                at,
                chain.psp,
                chain.root_attempt_id,
            ),
        )
        chain.resolved = True
        chain.recovered_at = at
        chain.recovered_paise = chain.amount_paise
        chain.resolution = "organic"
        return new_id
