"""HIDDEN ground-truth outcome model (plan.md §11).

    ⚠️  agent/ MUST NEVER IMPORT THIS MODULE.
    Enforced mechanically by tests/test_no_oracle_leak.py.

Imported only by sim/ (to resolve outcomes) and eval/ (to compute the B4 oracle
ceiling and regret). Everything here is the *world*, not a belief about it.

Three properties this file must have, per the plan:

1.  **Frozen before the agent works.** `params_sha256()` is written into
    `run_meta.oracle_sha256` on every run, so "we tuned the simulator until the
    agent looked good" is answerable with a hash, not a promise.

2.  **Deliberate model/reality mismatch.** `HiddenCustomer.liquidity` is a
    per-customer latent that is never written to any table the agent reads and
    is not recoverable from its feature set. It materially moves
    INSUFFICIENT_FUNDS outcomes, so the agent *cannot* reach the oracle. We
    handicapped ourselves on purpose.

3.  **Organic recovery.** Every failure chain gets an organic recovery draw
    that fires with no intervention at all. Without it the holdout arm recovers
    ₹0 and the measured lift is fake.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from dataclasses import dataclass, field

import numpy as np

from sim.clock import DAY
from taxonomy.canonical import Action, FailureClass, Rail

FC = FailureClass
A = Action

# --------------------------------------------------------------------------
# FROZEN PARAMETERS.  Timestamped at first commit; do not touch (plan.md §25).
# --------------------------------------------------------------------------

#: P(success | action, class) before any customer/context modifier.
#: Rows are true failure classes; the agent's *belief* about the class plays
#: no part here — misclassification costs it real money, as it should.
BASE_SUCCESS: dict[FailureClass, dict[Action, float]] = {
    FC.TRANSIENT_TIMEOUT: {
        A.RETRY_NOW: 0.86,
        A.RETRY_SCHEDULED: 0.83,
        A.RETRY_ON_INFLOW: 0.80,
        A.SWITCH_METHOD_PROMPT: 0.45,
        A.REFRESH_INSTRUMENT: 0.10,
        A.SEND_PAYMENT_LINK: 0.55,
        A.SEND_REMINDER: 0.30,
        A.ESCALATE_HUMAN: 0.35,
    },
    FC.INSUFFICIENT_FUNDS: {
        A.RETRY_NOW: 0.84,
        A.RETRY_SCHEDULED: 0.84,
        A.RETRY_ON_INFLOW: 0.84,
        A.SWITCH_METHOD_PROMPT: 0.35,
        A.REFRESH_INSTRUMENT: 0.05,
        A.SEND_PAYMENT_LINK: 0.40,
        A.SEND_REMINDER: 0.26,
        A.ESCALATE_HUMAN: 0.30,
    },
    FC.ISSUER_DECLINE_SOFT: {
        A.RETRY_NOW: 0.28,
        A.RETRY_SCHEDULED: 0.42,
        A.RETRY_ON_INFLOW: 0.40,
        A.SWITCH_METHOD_PROMPT: 0.52,
        A.REFRESH_INSTRUMENT: 0.30,
        A.SEND_PAYMENT_LINK: 0.45,
        A.SEND_REMINDER: 0.22,
        A.ESCALATE_HUMAN: 0.40,
    },
    FC.ISSUER_DECLINE_HARD: {
        A.RETRY_NOW: 0.002,
        A.RETRY_SCHEDULED: 0.002,
        A.RETRY_ON_INFLOW: 0.002,
        A.SWITCH_METHOD_PROMPT: 0.55,
        A.REFRESH_INSTRUMENT: 0.12,
        A.SEND_PAYMENT_LINK: 0.48,
        A.SEND_REMINDER: 0.18,
        A.ESCALATE_HUMAN: 0.35,
    },
    FC.AUTH_NOT_COMPLETED: {
        A.RETRY_NOW: 0.10,
        A.RETRY_SCHEDULED: 0.12,
        A.RETRY_ON_INFLOW: 0.12,
        A.SWITCH_METHOD_PROMPT: 0.50,
        A.REFRESH_INSTRUMENT: 0.05,
        A.SEND_PAYMENT_LINK: 0.68,
        A.SEND_REMINDER: 0.42,
        A.ESCALATE_HUMAN: 0.30,
    },
    FC.USER_ABANDONED: {
        A.RETRY_NOW: 0.08,
        A.RETRY_SCHEDULED: 0.10,
        A.RETRY_ON_INFLOW: 0.10,
        A.SWITCH_METHOD_PROMPT: 0.40,
        A.REFRESH_INSTRUMENT: 0.04,
        A.SEND_PAYMENT_LINK: 0.55,
        A.SEND_REMINDER: 0.45,
        A.ESCALATE_HUMAN: 0.25,
    },
    FC.INSTRUMENT_EXPIRED: {
        A.RETRY_NOW: 0.005,
        A.RETRY_SCHEDULED: 0.005,
        A.RETRY_ON_INFLOW: 0.005,
        A.SWITCH_METHOD_PROMPT: 0.50,
        A.REFRESH_INSTRUMENT: 0.72,
        A.SEND_PAYMENT_LINK: 0.46,
        A.SEND_REMINDER: 0.16,
        A.ESCALATE_HUMAN: 0.30,
    },
    FC.MANDATE_ISSUE: {
        A.RETRY_NOW: 0.10,
        A.RETRY_SCHEDULED: 0.14,
        A.RETRY_ON_INFLOW: 0.16,
        A.SWITCH_METHOD_PROMPT: 0.42,
        A.REFRESH_INSTRUMENT: 0.55,
        A.SEND_PAYMENT_LINK: 0.50,
        A.SEND_REMINDER: 0.20,
        A.ESCALATE_HUMAN: 0.38,
    },
    FC.RISK_BLOCK: {
        A.RETRY_NOW: 0.001,
        A.RETRY_SCHEDULED: 0.001,
        A.RETRY_ON_INFLOW: 0.001,
        A.SWITCH_METHOD_PROMPT: 0.18,
        A.REFRESH_INSTRUMENT: 0.05,
        A.SEND_PAYMENT_LINK: 0.15,
        A.SEND_REMINDER: 0.06,
        A.ESCALATE_HUMAN: 0.55,
    },
    FC.TECHNICAL_ERROR: {
        A.RETRY_NOW: 0.45,
        A.RETRY_SCHEDULED: 0.72,
        A.RETRY_ON_INFLOW: 0.70,
        A.SWITCH_METHOD_PROMPT: 0.44,
        A.REFRESH_INSTRUMENT: 0.10,
        A.SEND_PAYMENT_LINK: 0.50,
        A.SEND_REMINDER: 0.24,
        A.ESCALATE_HUMAN: 0.50,
    },
}

#: Propensity to self-recover with NO intervention, BEFORE the responsiveness
#: modifier and BEFORE timing is applied. This is what the holdout arm measures
#: and what makes gross recovery rate a misleading headline.
#:
#: Realised rates are lower than these numbers, and for INSUFFICIENT_FUNDS much
#: lower (~5% against a 0.22 propensity), because `draw_organic_recovery` puts
#: NSF self-payment at the customer's own inflow — which frequently falls
#: OUTSIDE a 7-day attribution window. That gap is not an artefact to tune
#: away: it is precisely why RETRY_ON_INFLOW earns its place, why timeouts
#: (high organic) and balance shortfalls (low organic) must never share a
#: headline recovery rate, and why the attribution window is a stated
#: modelling choice rather than a detail (plan.md §21.7).
ORGANIC_RECOVERY_7D: dict[FailureClass, float] = {
    FC.TRANSIENT_TIMEOUT: 0.45,
    FC.INSUFFICIENT_FUNDS: 0.22,
    FC.ISSUER_DECLINE_SOFT: 0.18,
    FC.ISSUER_DECLINE_HARD: 0.12,
    FC.AUTH_NOT_COMPLETED: 0.35,
    FC.USER_ABANDONED: 0.25,
    FC.INSTRUMENT_EXPIRED: 0.10,
    FC.MANDATE_ISSUE: 0.08,
    FC.RISK_BLOCK: 0.05,
    FC.TECHNICAL_ERROR: 0.30,
}

#: Retry-action success decays with position in the recovery chain: issuers
#: and switches do not reward hammering.
ATTEMPT_DECAY_RETRY = 0.82
#: Contact-action effectiveness decays with how often we have already written.
CONTACT_FATIGUE = 0.72
#: Retrying into a live PSP/issuer outage window is near-worthless. This is the
#: single most actionable transient signal, and it IS observable to the agent
#: (as a rolling PSP failure rate) — so a good agent should learn to wait.
OUTAGE_RETRY_MULTIPLIER = 0.28
#: How strongly the unobserved liquidity latent moves NSF outcomes.
LIQUIDITY_FLOOR = 0.45
LIQUIDITY_SPAN = 0.75
#: Inflow proximity curve for INSUFFICIENT_FUNDS.
INFLOW_BASE = 0.14
INFLOW_PEAK = 0.72
INFLOW_TAU_DAYS = 2.2
#: Large debits are harder to cover than small ones on a short balance.
NSF_AMOUNT_TAU_PAISE = 900_000.0
#: Time constant for organic self-recovery. FIXED, and deliberately NOT a
#: function of the attribution window: how quickly a customer pays of their own
#: accord is a fact about the customer, not about how long we chose to watch.
#: (Amended in Phase 5 — see the AMENDMENT note at the foot of this file.)
ORGANIC_TAU_DAYS = 2.7
ORGANIC_HORIZON_DAYS = 60
#: Ceiling so no action is ever a certainty.
P_MAX = 0.94
P_MIN = 0.0005


@dataclass(frozen=True, slots=True)
class HiddenCustomer:
    """The world's view of a customer. Never persisted where agent/ can read it.

    `liquidity` is the deliberate handicap: it moves INSUFFICIENT_FUNDS
    outcomes hard, and nothing in the agent's feature set identifies it.
    """

    customer_id: str
    true_inflow_day: int  # day-of-month; the agent must LEARN this
    liquidity: float  # [0,1] UNOBSERVED
    responsiveness: float  # [0,1] partially learnable from history
    instrument_health: float  # [0,1]
    base_failure_rate: float
    true_distress: float


@dataclass(frozen=True, slots=True)
class WorldContext:
    """Everything the outcome depends on at the moment of execution."""

    true_class: FailureClass
    rail: Rail
    amount_paise: int
    attempt_index: int  # 0-based position in the recovery chain
    n_prior_contacts: int
    outage_active: bool
    days_to_inflow: int  # measured against the TRUE inflow day
    mandate_ok: bool = True
    seconds_since_failure: int = 0


def inflow_factor(days_to_inflow: int) -> float:
    """Probability that a short balance has been topped up by now.

    Peaks on the inflow day and decays as the wait grows — this is the entire
    value proposition of RETRY_ON_INFLOW, and it is a *learned* per-customer
    parameter, not a hardcoded salary date.
    """
    d = max(0, int(days_to_inflow))
    return INFLOW_BASE + INFLOW_PEAK * math.exp(-d / INFLOW_TAU_DAYS)


def p_success(action: Action, hidden: HiddenCustomer, ctx: WorldContext) -> float:
    """P_true(success | action, hidden_state, t).  The agent never sees this."""
    if action is Action.STOP:
        return 0.0

    base = BASE_SUCCESS[ctx.true_class][action]
    p = base
    is_retry = action in (A.RETRY_NOW, A.RETRY_SCHEDULED, A.RETRY_ON_INFLOW)
    is_contact = action in (A.SWITCH_METHOD_PROMPT, A.SEND_PAYMENT_LINK, A.SEND_REMINDER)

    if ctx.true_class is FC.INSUFFICIENT_FUNDS and is_retry:
        # Money has to actually be there. Inflow timing × unobserved liquidity
        # × how big the debit is relative to a topped-up balance.
        liq = LIQUIDITY_FLOOR + LIQUIDITY_SPAN * hidden.liquidity
        size = math.exp(-ctx.amount_paise / NSF_AMOUNT_TAU_PAISE)
        p = inflow_factor(ctx.days_to_inflow) * liq * (0.55 + 0.45 * size)
    elif ctx.true_class is FC.INSUFFICIENT_FUNDS and is_contact:
        # A link only converts once the customer actually has the money.
        p = base * hidden.responsiveness * (0.55 + 0.75 * inflow_factor(ctx.days_to_inflow))
    elif ctx.true_class is FC.MANDATE_ISSUE and is_retry and not ctx.mandate_ok:
        p = base * 0.35
    elif ctx.true_class in (FC.ISSUER_DECLINE_SOFT, FC.ISSUER_DECLINE_HARD) and is_retry:
        p = base * (0.5 + 0.5 * hidden.instrument_health)
    elif is_contact:
        p = base * (0.35 + 0.65 * hidden.responsiveness)

    if is_retry:
        p *= ATTEMPT_DECAY_RETRY**ctx.attempt_index
        if ctx.outage_active:
            p *= OUTAGE_RETRY_MULTIPLIER
    if is_contact:
        p *= CONTACT_FATIGUE**ctx.n_prior_contacts
    if action is A.REFRESH_INSTRUMENT and ctx.true_class is FC.INSTRUMENT_EXPIRED:
        # Account-updater coverage is not universal.
        p *= 0.85 + 0.15 * hidden.instrument_health

    return float(min(P_MAX, max(P_MIN, p)))


def p_organic_recovery(hidden: HiddenCustomer, true_class: FailureClass) -> float:
    """P(self-recovery within the attribution window | no intervention)."""
    base = ORGANIC_RECOVERY_7D[true_class]
    p = base * (0.45 + 0.9 * hidden.responsiveness)
    if true_class is FC.INSUFFICIENT_FUNDS:
        p *= 0.55 + 0.75 * hidden.liquidity
    return float(min(0.85, max(0.0, p)))


def draw_organic_recovery(
    rng: np.random.Generator,
    hidden: HiddenCustomer,
    true_class: FailureClass,
    failed_at: int,
    window_days: int,  # noqa: ARG001 - retained for call-site compatibility
    days_to_inflow: int,
) -> int | None:
    """When (if ever) this chain self-recovers with no intervention.

    Drawn for EVERY chain, treatment and holdout alike, so that "would they
    have paid anyway?" has a ground-truth answer the holdout estimator can be
    checked against.

    The draw is INDEPENDENT of the attribution window. The window decides
    whether a self-recovery is *counted*, never whether it *happens* — how soon
    a customer pays of their own accord is a fact about the customer, not about
    how long we chose to watch. Getting this wrong makes any comparison across
    windows incoherent, because the process being measured changes with the
    measurement.
    """
    if rng.random() >= p_organic_recovery(hidden, true_class):
        return None
    if true_class is FC.INSUFFICIENT_FUNDS:
        # Short-of-money customers self-pay around their own inflow.
        day = max(0, days_to_inflow) + rng.exponential(0.9)
    else:
        day = rng.exponential(ORGANIC_TAU_DAYS)
    if day > ORGANIC_HORIZON_DAYS:
        return None
    return int(failed_at + day * DAY + rng.integers(0, DAY))


# --- Correlated PSP / issuer outage windows --------------------------------


@dataclass(slots=True)
class OutageSchedule:
    """Correlated failure bursts: "the bank is down right now".

    Generated once per run and shared by the generator (which produces the
    failures) and the executor (which resolves retries), so retrying *into* an
    outage genuinely underperforms retrying after it.
    """

    windows: dict[tuple[str, str], list[tuple[int, int]]] = field(default_factory=dict)

    def is_outage(self, psp: str, rail: str, t: int) -> bool:
        return any(start <= t < end for start, end in self.windows.get((psp, rail), ()))

    def active_window(self, psp: str, rail: str, t: int) -> tuple[int, int] | None:
        for start, end in self.windows.get((psp, rail), ()):
            if start <= t < end:
                return (start, end)
        return None


def build_outage_schedule(
    rng: np.random.Generator,
    psp_rails: list[tuple[str, str]],
    start: int,
    horizon_days: int,
    outages_per_30d: float = 2.4,
    mean_duration_h: float = 3.0,
) -> OutageSchedule:
    sched = OutageSchedule()
    for psp, rail in psp_rails:
        n = rng.poisson(outages_per_30d * horizon_days / 30.0)
        wins = []
        for _ in range(int(n)):
            begin = start + int(rng.integers(0, max(1, horizon_days * DAY)))
            dur = int(max(1800, rng.exponential(mean_duration_h * 3600)))
            wins.append((begin, begin + dur))
        sched.windows[(psp, rail)] = sorted(wins)
    return sched


# --- Freeze proof -----------------------------------------------------------


def params_sha256() -> str:
    """Hash of this module's source.

    Written into `run_meta.oracle_sha256` on every run. If the hash in
    RESULTS.md differs from the hash of the committed file, the simulator was
    touched after the results were produced — and you can prove it wasn't.
    """
    return hashlib.sha256(inspect.getsource(inspect.getmodule(p_success)).encode()).hexdigest()


# ---------------------------------------------------------------------------
# AMENDMENT LOG
#
# This file was frozen at the end of Phase 1, before the agent existed
# (plan.md §25). It has been amended exactly once since, and the change is
# recorded here rather than quietly absorbed.
#
# Phase 5 — `draw_organic_recovery` no longer takes its time constant from the
#   attribution window.
#
#   The bug: organic recovery times were drawn as `exponential(window_days/2.6)`
#   and truncated at `window_days`, so the organic process ITSELF changed
#   whenever the window changed. That is fine at a fixed 7-day window — the
#   rates were calibrated there — but it makes the window sensitivity analysis
#   incoherent, because widening the window altered the thing being measured
#   instead of how long it was measured for.
#
#   Why this is not simulator tuning: the change is to the STRUCTURE of the
#   process, not to any success probability, and its direction does not favour
#   the agent. Organic recovery is what the holdout arm measures and what gets
#   SUBTRACTED from the treatment arm, so raising it lowers the headline lift.
#   No `BASE_SUCCESS` value, no `ORGANIC_RECOVERY_7D` value, and no outage
#   parameter was touched.
#
#   Both hashes are recorded in data/CALIBRATION.md, and every number in
#   RESULTS.md was regenerated after the amendment.
# ---------------------------------------------------------------------------
