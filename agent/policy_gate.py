"""The Policy Gate: deterministic rules the model cannot override (plan.md §9).

    The model proposes; policy disposes.

The gate sits DOWNSTREAM of the model and can only ever REMOVE options, never
add them. That single property is what makes the rest of the system safe to
point at money: however wrong the probability estimate is, it cannot cause a
retry on a stolen card, a message at 3am, or a second charge.

Every rule has an ID, fires into `gate_rules_fired`, and is unit-tested. This
file is deliberately boring — if it needs cleverness to read, it is wrong.

Both the intended (pre-gate) and executed (post-gate) actions are logged, so
"how often does policy override the model, and what did it cost us?" is a
chart rather than an opinion. That chart is the honest answer to "is your AI
actually safe?" — the safety tax is quantified, not asserted.

⚠️  COMPLIANCE: the specific caps encoded here are BEST-EFFORT (see
data/CALIBRATION.md). Re-verify against current card-network rulebooks and RBI
circulars before any production use. The *mechanism* — a deterministic layer
with veto power — is correct regardless of whether a given cap is 15 or 12.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from runtime.timeutil import local_hour
from taxonomy.canonical import (
    ACTION_CHANNEL,
    CONTACT_ACTIONS,
    HARD_DECLINE_ALLOWED,
    RETRY_ACTIONS,
    Action,
    FailureClass,
)


@dataclass(frozen=True, slots=True)
class GateContext:
    """Everything the gate needs. All of it observable; none of it a belief."""

    # failure + instrument
    canonical_class: FailureClass
    hard_decline: bool
    rail: str
    is_recurring: bool
    instrument_token: str
    order_id: str
    # money
    amount_paise: int
    merchant_ceiling_paise: int
    # time
    now: int
    tz_offset_minutes: int = 330
    # counters
    retries_used_30d: int = 0
    network_retry_cap: int = 15
    chain_retries: int = 0
    max_retries_per_order: int = 4
    contacts_7d: int = 0
    contact_freq_cap: int = 3
    nsf_retries_done: int = 0
    # consent (channel -> granted)
    consent: dict[str, bool] = field(default_factory=dict)
    # safety
    distress_score: float = 0.0
    distress_threshold: float = 0.60
    max_nsf_retries_when_distressed: int = 1
    quiet_hours: tuple[int, int] = (9, 21)
    # mandates
    mandate_valid: bool = True
    pre_debit_notice_served: bool = True
    afa_satisfied: bool = True
    # execution state
    in_flight_until: int = 0
    seen_idempotency_keys: frozenset[str] = frozenset()
    # capacity
    escalations_today: int = 0
    max_escalations_per_day: int = 10
    # operability
    kill_switch: bool = False
    merchant_paused: bool = False


@dataclass(frozen=True, slots=True)
class Verdict:
    allowed: bool
    rules_fired: tuple[str, ...]
    veto_rule: str | None = None
    reason: str | None = None

    @property
    def label(self) -> str:
        return "approved" if self.allowed else f"vetoed:{self.veto_rule}"


# --- The rules --------------------------------------------------------------
# Each returns None to allow, or (rule_id, human reason) to veto.
# STOP is never vetoed: refusing to act is always permitted.


def _g_kill(a: Action, c: GateContext):
    """Global kill switch and per-merchant pause, honoured within one tick."""
    if a is Action.STOP:
        return None
    if c.kill_switch:
        return ("G-KILL", "global kill switch engaged")
    if c.merchant_paused:
        return ("G-KILL", "merchant paused")
    return None


def _g_hard(a: Action, c: GateContext):
    """Hard declines are never retried. Not "rarely" — never.

    Card networks forbid re-presenting do-not-retry declines; doing it risks
    fines and damages the merchant's authorisation rate. This rule is a
    circuit breaker the model has no way to argue with, and the test suite
    asserts zero violations across every seed.
    """
    if c.hard_decline and a not in HARD_DECLINE_ALLOWED:
        return ("G-HARD", f"{c.canonical_class.value} is a hard decline; {a.value} forbidden")
    return None


def _g_unknown(a: Action, c: GateContext):
    """If we cannot say why it failed, we do not re-present the instrument.

    Distinct from G-HARD on purpose: "unknown" is not "forbidden", and keeping
    them apart is what lets us price the unknown bucket separately and watch
    the LLM fallback shrink it.
    """
    if c.canonical_class is FailureClass.UNKNOWN and a in RETRY_ACTIONS:
        return ("G-UNKNOWN", "unclassified failure; retry withheld pending taxonomy")
    return None


def _g_budget(a: Action, c: GateContext):
    """Per-instrument retry count inside the rolling 30-day network window."""
    if a in RETRY_ACTIONS and c.retries_used_30d >= c.network_retry_cap:
        return (
            "G-BUDGET",
            f"retry budget exhausted ({c.retries_used_30d}/{c.network_retry_cap} in 30d)",
        )
    return None


def _g_chain(a: Action, c: GateContext):
    """Cap retries on one order regardless of budget headroom."""
    if a in RETRY_ACTIONS and c.chain_retries >= c.max_retries_per_order:
        return ("G-CHAIN", f"order retry cap reached ({c.chain_retries}/{c.max_retries_per_order})")
    return None


def _g_idem(a: Action, c: GateContext, key: str | None = None):
    """Never re-issue an intent we have already issued.

    The authoritative guard is a UNIQUE constraint in the database
    (`recovery_executions.idempotency_key`); this is the cheap pre-check so a
    known-duplicate intent is not even scheduled. Called separately from the
    rule loop because it needs the computed key.
    """
    if key is not None and key in c.seen_idempotency_keys:
        return ("G-IDEM", "this exact intent has already been executed")
    return None


def _g_inflight(a: Action, c: GateContext):
    """No new attempt while a prior attempt on the same order is unresolved.

    Prevents the race between a late-settling original and a retry — the other
    way a customer gets charged twice.
    """
    if a in RETRY_ACTIONS and c.now < c.in_flight_until:
        return ("G-INFLIGHT", "a prior attempt on this order is still unresolved")
    return None


def _g_consent(a: Action, c: GateContext):
    """No outbound message on a channel the customer has not consented to."""
    if a in CONTACT_ACTIONS:
        channel = ACTION_CHANNEL[a].value
        if not c.consent.get(channel, False):
            return ("G-CONSENT", f"no consent on channel {channel}")
    return None


def _g_quiet(a: Action, c: GateContext):
    """No outbound message outside local quiet hours. Regulatory, and decent."""
    if a in CONTACT_ACTIONS:
        hour = local_hour(c.now, c.tz_offset_minutes)
        start, end = c.quiet_hours
        if not (start <= hour < end):
            return ("G-QUIET", f"local hour {hour:02d}:00 outside {start:02d}-{end:02d}")
    return None


def _g_freq(a: Action, c: GateContext):
    """Contact frequency cap across ALL channels, not per channel."""
    if a in CONTACT_ACTIONS and c.contacts_7d >= c.contact_freq_cap:
        return ("G-FREQ", f"contact cap reached ({c.contacts_7d}/{c.contact_freq_cap} in 7d)")
    return None


def _g_distress(a: Action, c: GateContext):
    """Do not push a customer who is already short of money into NSF fees.

    After the first insufficient-funds retry on a distressed account we stop
    debiting and switch to a channel the customer controls — they choose when
    to pay (plan.md §22).
    """
    if (
        c.distress_score >= c.distress_threshold
        and c.canonical_class is FailureClass.INSUFFICIENT_FUNDS
        and a in RETRY_ACTIONS
        and c.nsf_retries_done >= c.max_nsf_retries_when_distressed
    ):
        return (
            "G-DISTRESS",
            f"distressed account (score {c.distress_score:.2f}); no further NSF debits",
        )
    return None


def _g_mandate(a: Action, c: GateContext):
    """Recurring debits need a valid mandate, a served pre-debit notice, and
    AFA where required (RBI e-mandate framework — re-verify before production).
    """
    if c.is_recurring and a in RETRY_ACTIONS:
        if not c.mandate_valid:
            return ("G-MANDATE", "mandate not valid for debit")
        if not c.pre_debit_notice_served:
            return ("G-MANDATE", "pre-debit notification not served")
        if not c.afa_satisfied:
            return ("G-MANDATE", "additional factor of authentication not satisfied")
    return None


#: Rails on which an action is physically meaningful. A card account-updater
#: cannot refresh a UPI VPA or a netbanking login, and re-mandating only exists
#: where there is a mandate. Without this the EV rule discovers that
#: REFRESH_INSTRUMENT is nearly free, has a non-zero modelled success rate on
#: every class, and therefore "should" be attempted on everything — which is
#: not a thing that can actually be done.
ACTION_RAILS: dict[Action, frozenset[str]] = {
    Action.REFRESH_INSTRUMENT: frozenset({"card", "mandate"}),
}


def _g_applicable(a: Action, c: GateContext):
    """Some actions do not exist on some rails. Physics, not policy."""
    rails = ACTION_RAILS.get(a)
    if rails is not None and c.rail not in rails:
        return ("G-APPLICABLE", f"{a.value} is not available on rail {c.rail}")
    return None


def _g_capacity(a: Action, c: GateContext):
    """Human review is a finite daily queue.

    Without this the EV rule discovers that escalating is a cheap, reliable
    action and escalates a third of all failures — which is not an operating
    model any merchant would fund. Making the constraint explicit forces the
    queue to be spent on the cases that justify it.
    """
    if a is Action.ESCALATE_HUMAN and c.escalations_today >= c.max_escalations_per_day:
        return ("G-CAPACITY", f"human review queue full for today ({c.escalations_today})")
    return None


def _g_amount(a: Action, c: GateContext):
    """Above the merchant's ceiling, a human decides. Blast-radius control."""
    if c.amount_paise > c.merchant_ceiling_paise and a not in (Action.ESCALATE_HUMAN, Action.STOP):
        return ("G-AMOUNT", "amount above autonomous ceiling; escalate instead")
    return None


#: Evaluation order. Cheapest and most categorical first, so the veto reason
#: reported is the most fundamental one.
RULES = (
    _g_kill,
    _g_hard,
    _g_applicable,
    _g_unknown,
    _g_mandate,
    _g_amount,
    _g_capacity,
    _g_budget,
    _g_chain,
    _g_inflight,
    _g_consent,
    _g_quiet,
    _g_freq,
    _g_distress,
)

ALL_RULE_IDS = (
    "G-KILL",
    "G-HARD",
    "G-APPLICABLE",
    "G-UNKNOWN",
    "G-MANDATE",
    "G-AMOUNT",
    "G-CAPACITY",
    "G-BUDGET",
    "G-CHAIN",
    "G-INFLIGHT",
    "G-IDEM",
    "G-CONSENT",
    "G-QUIET",
    "G-FREQ",
    "G-DISTRESS",
)


class PolicyGate:
    """Stateless. Give it a context, it tells you yes or no and why."""

    def evaluate(
        self, action: Action, ctx: GateContext, idempotency_key: str | None = None
    ) -> Verdict:
        if action is Action.STOP:
            # Declining to act is always permitted, by construction.
            return Verdict(True, ("G-STOP-OK",))
        fired: list[str] = []
        dup = _g_idem(action, ctx, idempotency_key)
        if dup is not None:
            return Verdict(False, ("G-IDEM",), dup[0], dup[1])
        for rule in RULES:
            outcome = rule(action, ctx)
            if outcome is not None:
                rule_id, reason = outcome
                fired.append(rule_id)
                return Verdict(False, tuple(fired), rule_id, reason)
            fired.append(_rule_id(rule))
        return Verdict(True, tuple(fired))

    def allowed_actions(self, actions, ctx: GateContext) -> list[Action]:
        return [a for a in actions if self.evaluate(a, ctx).allowed]


def _rule_id(rule) -> str:
    return "G-" + rule.__name__.removeprefix("_g_").upper()
