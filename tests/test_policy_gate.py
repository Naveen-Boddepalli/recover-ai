"""Policy gate rules (plan.md §9, §12.3 safety, §26).

The headline assertion is the property test: **a hard decline is never
retried**, under any context the gate can be handed. Not "rarely" — never.
"""

from __future__ import annotations

import itertools

import pytest

from agent.policy_gate import ALL_RULE_IDS, RULES, GateContext, PolicyGate
from runtime.timeutil import local_hour
from taxonomy.canonical import (
    CONTACT_ACTIONS,
    HARD_DECLINE_ALLOWED,
    RETRY_ACTIONS,
    Action,
    FailureClass,
)

GATE = PolicyGate()
# 2026-09-01 15:00 IST — inside quiet hours, so time never accidentally
# explains a veto in tests that are about something else.
NOON = 1_788_255_000


def ctx(**over) -> GateContext:
    base = dict(
        canonical_class=FailureClass.TRANSIENT_TIMEOUT,
        hard_decline=False,
        rail="upi",
        is_recurring=False,
        instrument_token="tok_1",
        order_id="O-1",
        amount_paise=250_000,
        merchant_ceiling_paise=10_000_000,
        now=NOON,
        consent={"sms": True, "email": True, "whatsapp": True},
    )
    base.update(over)
    return GateContext(**base)


# --- the headline property --------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [
        FailureClass.ISSUER_DECLINE_HARD,
        FailureClass.INSTRUMENT_EXPIRED,
        FailureClass.RISK_BLOCK,
    ],
)
def test_hard_decline_is_never_retried(cls):
    """Exhaustive over actions × a spread of contexts. Zero exceptions."""
    grids = itertools.product(
        [0, 3, 14],  # retries already used
        [0.0, 0.9],  # distress
        [0, 5],  # contacts in 7d
        [True, False],  # recurring
        [50_000, 90_000_000],  # amount, incl. above the ceiling
    )
    checked = 0
    for used, distress, contacts, recurring, amount in grids:
        c = ctx(
            canonical_class=cls,
            hard_decline=True,
            retries_used_30d=used,
            distress_score=distress,
            contacts_7d=contacts,
            is_recurring=recurring,
            amount_paise=amount,
        )
        for action in RETRY_ACTIONS:
            v = GATE.evaluate(action, c)
            assert not v.allowed, f"{action} allowed on {cls} — compliance violation"
            checked += 1
    assert checked == 3 * 2 * 2 * 2 * 2 * 3


def test_hard_decline_still_permits_the_alternate_path():
    """Blocking retries must not strand the payment: alternates stay open."""
    c = ctx(canonical_class=FailureClass.ISSUER_DECLINE_HARD, hard_decline=True, rail="card")
    allowed = set(GATE.allowed_actions(list(Action), c))
    assert allowed == set(HARD_DECLINE_ALLOWED)


def test_hard_decline_on_a_rail_without_account_updater_still_has_a_route():
    """On UPI there is no account-updater, so G-APPLICABLE removes one option.
    What must survive is a way to actually get paid."""
    c = ctx(canonical_class=FailureClass.ISSUER_DECLINE_HARD, hard_decline=True, rail="upi")
    allowed = set(GATE.allowed_actions(list(Action), c))
    assert allowed == set(HARD_DECLINE_ALLOWED) - {Action.REFRESH_INSTRUMENT}
    assert Action.SWITCH_METHOD_PROMPT in allowed


def test_gate_can_only_remove_options_never_add():
    """Architectural invariant (plan.md §3)."""
    c = ctx()
    proposed = [Action.RETRY_NOW, Action.SEND_PAYMENT_LINK, Action.STOP]
    assert set(GATE.allowed_actions(proposed, c)) <= set(proposed)


def test_stop_is_always_permitted():
    """Declining to act can never be vetoed, including under a kill switch."""
    for c in (
        ctx(kill_switch=True),
        ctx(hard_decline=True, canonical_class=FailureClass.RISK_BLOCK),
        ctx(merchant_paused=True, amount_paise=99_000_000),
    ):
        assert GATE.evaluate(Action.STOP, c).allowed


# --- individual rules -------------------------------------------------------


def test_g_unknown_withholds_retries_but_is_not_a_hard_decline():
    c = ctx(canonical_class=FailureClass.UNKNOWN, hard_decline=False)
    assert GATE.evaluate(Action.RETRY_NOW, c).veto_rule == "G-UNKNOWN"
    assert GATE.evaluate(Action.SEND_PAYMENT_LINK, c).allowed


def test_g_budget_blocks_at_the_network_cap():
    assert GATE.evaluate(Action.RETRY_NOW, ctx(retries_used_30d=14, network_retry_cap=15)).allowed
    v = GATE.evaluate(Action.RETRY_NOW, ctx(retries_used_30d=15, network_retry_cap=15))
    assert v.veto_rule == "G-BUDGET"


def test_g_chain_caps_retries_per_order():
    v = GATE.evaluate(Action.RETRY_NOW, ctx(chain_retries=4, max_retries_per_order=4))
    assert v.veto_rule == "G-CHAIN"


def test_g_inflight_blocks_racing_a_late_settlement():
    v = GATE.evaluate(Action.RETRY_NOW, ctx(in_flight_until=NOON + 60))
    assert v.veto_rule == "G-INFLIGHT"
    assert GATE.evaluate(Action.RETRY_NOW, ctx(in_flight_until=NOON - 1)).allowed


def test_g_idem_rejects_an_already_executed_intent():
    c = ctx(seen_idempotency_keys=frozenset({"abc123"}))
    assert GATE.evaluate(Action.RETRY_NOW, c, idempotency_key="abc123").veto_rule == "G-IDEM"
    assert GATE.evaluate(Action.RETRY_NOW, c, idempotency_key="different").allowed


def test_g_consent_blocks_unconsented_channels():
    c = ctx(consent={"sms": False})
    for a in CONTACT_ACTIONS:
        assert GATE.evaluate(a, c).veto_rule == "G-CONSENT"
    assert GATE.evaluate(Action.RETRY_NOW, c).allowed, "retries need no messaging consent"


@pytest.mark.parametrize(
    "hour_epoch,expect_allowed",
    [
        (1_788_255_000, True),  # 15:00 IST
        (1_788_220_800, False),  # 05:30 IST
        (1_788_294_600, False),  # 02:00 IST next day
    ],
)
def test_g_quiet_hours(hour_epoch, expect_allowed):
    c = ctx(now=hour_epoch)
    v = GATE.evaluate(Action.SEND_PAYMENT_LINK, c)
    assert v.allowed is expect_allowed, f"local hour was {local_hour(hour_epoch)}"
    if not expect_allowed:
        assert v.veto_rule == "G-QUIET"
    # Retries are machine-to-machine: quiet hours must not block them.
    assert GATE.evaluate(Action.RETRY_NOW, c).allowed


def test_g_freq_caps_contacts_across_all_channels():
    v = GATE.evaluate(Action.SEND_REMINDER, ctx(contacts_7d=3, contact_freq_cap=3))
    assert v.veto_rule == "G-FREQ"


def test_g_distress_stops_nsf_debits_on_a_struggling_customer():
    """The customer-harm guardrail, as a code path (plan.md §22)."""
    c = ctx(
        canonical_class=FailureClass.INSUFFICIENT_FUNDS,
        distress_score=0.8,
        nsf_retries_done=1,
        max_nsf_retries_when_distressed=1,
    )
    for a in RETRY_ACTIONS:
        assert GATE.evaluate(a, c).veto_rule == "G-DISTRESS"
    # A channel the customer controls stays open — they choose when to pay.
    assert GATE.evaluate(Action.SEND_PAYMENT_LINK, c).allowed
    # The first NSF retry is still permitted.
    assert GATE.evaluate(
        Action.RETRY_NOW,
        ctx(
            canonical_class=FailureClass.INSUFFICIENT_FUNDS,
            distress_score=0.8,
            nsf_retries_done=0,
        ),
    ).allowed


def test_g_mandate_requires_valid_mandate_notice_and_afa():
    for kw, _reason in [
        ({"mandate_valid": False}, "mandate"),
        ({"pre_debit_notice_served": False}, "notice"),
        ({"afa_satisfied": False}, "afa"),
    ]:
        c = ctx(is_recurring=True, rail="mandate", **kw)
        assert GATE.evaluate(Action.RETRY_NOW, c).veto_rule == "G-MANDATE"
    assert GATE.evaluate(Action.RETRY_NOW, ctx(is_recurring=True, rail="mandate")).allowed


def test_g_amount_forces_escalation_above_the_ceiling():
    c = ctx(amount_paise=20_000_000, merchant_ceiling_paise=10_000_000)
    assert GATE.evaluate(Action.RETRY_NOW, c).veto_rule == "G-AMOUNT"
    assert GATE.evaluate(Action.ESCALATE_HUMAN, c).allowed
    assert GATE.evaluate(Action.STOP, c).allowed


def test_g_applicable_blocks_actions_that_do_not_exist_on_a_rail():
    """A card account-updater cannot refresh a UPI VPA. Physics, not policy.

    Without this the EV rule finds REFRESH_INSTRUMENT nearly free with a
    non-zero modelled success rate on every class, and attempts it on
    everything — half of all executions in an early run.
    """
    for rail in ("upi", "netbanking", "wallet"):
        v = GATE.evaluate(Action.REFRESH_INSTRUMENT, ctx(rail=rail))
        assert v.veto_rule == "G-APPLICABLE"
    for rail in ("card", "mandate"):
        assert GATE.evaluate(Action.REFRESH_INSTRUMENT, ctx(rail=rail)).allowed


def test_g_capacity_treats_human_review_as_a_finite_queue():
    """Escalation is a scarce resource, not a cheap action (plan.md §6)."""
    full = ctx(escalations_today=10, max_escalations_per_day=10)
    assert GATE.evaluate(Action.ESCALATE_HUMAN, full).veto_rule == "G-CAPACITY"
    assert GATE.evaluate(Action.STOP, full).allowed
    assert GATE.evaluate(Action.ESCALATE_HUMAN, ctx(escalations_today=9)).allowed


def test_capacity_exhaustion_still_leaves_a_route_above_the_amount_ceiling():
    """G-AMOUNT forces escalation; G-CAPACITY may refuse it. STOP must remain."""
    c = ctx(amount_paise=99_000_000, escalations_today=99)
    allowed = GATE.allowed_actions(list(Action), c)
    assert allowed == [Action.STOP]


def test_g_kill_switch_and_merchant_pause():
    assert GATE.evaluate(Action.RETRY_NOW, ctx(kill_switch=True)).veto_rule == "G-KILL"
    assert GATE.evaluate(Action.RETRY_NOW, ctx(merchant_paused=True)).veto_rule == "G-KILL"


def test_refresh_instrument_is_refused_on_a_rail_without_cards():
    """G-APPLICABLE. Physics, not policy — there is no card to refresh on UPI.

    Fired 307 times in the demo run and had no coverage until it was found
    missing from ALL_RULE_IDS.
    """
    assert GATE.evaluate(Action.REFRESH_INSTRUMENT, ctx(rail="upi")).veto_rule == "G-APPLICABLE"
    assert GATE.evaluate(Action.REFRESH_INSTRUMENT, ctx(rail="card")).allowed
    assert GATE.evaluate(Action.REFRESH_INSTRUMENT, ctx(rail="mandate")).allowed


def test_human_review_is_a_finite_daily_queue():
    """G-CAPACITY. Human review is a scarce resource, not a per-unit cost.

    Fired 452 times in the demo run — the most common veto — and likewise had
    no coverage.
    """
    full = ctx(escalations_today=10, max_escalations_per_day=10)
    assert GATE.evaluate(Action.ESCALATE_HUMAN, full).veto_rule == "G-CAPACITY"
    assert GATE.evaluate(Action.ESCALATE_HUMAN, ctx(escalations_today=9)).allowed
    # The cap constrains escalation only; it must not leak onto other actions.
    assert GATE.evaluate(Action.RETRY_NOW, full).allowed


# --- bookkeeping ------------------------------------------------------------


def test_every_declared_rule_id_is_reachable():
    """No dead rule IDs, and none missing from the declared list."""
    seen = set()
    scenarios = [
        (Action.RETRY_NOW, ctx(kill_switch=True)),
        (Action.RETRY_NOW, ctx(hard_decline=True, canonical_class=FailureClass.RISK_BLOCK)),
        (Action.REFRESH_INSTRUMENT, ctx(rail="upi")),
        (
            Action.ESCALATE_HUMAN,
            ctx(escalations_today=10, max_escalations_per_day=10),
        ),
        (Action.RETRY_NOW, ctx(canonical_class=FailureClass.UNKNOWN)),
        (Action.RETRY_NOW, ctx(is_recurring=True, mandate_valid=False)),
        (Action.RETRY_NOW, ctx(amount_paise=99_000_000)),
        (Action.RETRY_NOW, ctx(retries_used_30d=99)),
        (Action.RETRY_NOW, ctx(chain_retries=99)),
        (Action.RETRY_NOW, ctx(in_flight_until=NOON + 10)),
        (Action.SEND_REMINDER, ctx(consent={"sms": False})),
        (Action.SEND_REMINDER, ctx(now=1_788_294_600)),
        (Action.SEND_REMINDER, ctx(contacts_7d=99)),
        (
            Action.RETRY_NOW,
            ctx(
                canonical_class=FailureClass.INSUFFICIENT_FUNDS,
                distress_score=0.9,
                nsf_retries_done=3,
            ),
        ),
    ]
    for action, c in scenarios:
        v = GATE.evaluate(action, c)
        assert v.veto_rule is not None
        seen.add(v.veto_rule)
    seen.add("G-IDEM")  # covered by its own test
    assert seen == set(ALL_RULE_IDS), f"unreachable or undeclared: {seen ^ set(ALL_RULE_IDS)}"


def test_verdict_records_which_rules_ran():
    v = GATE.evaluate(Action.RETRY_NOW, ctx())
    assert v.allowed and len(v.rules_fired) == len(RULES)
    v2 = GATE.evaluate(Action.RETRY_NOW, ctx(hard_decline=True))
    assert v2.label == "vetoed:G-HARD"
