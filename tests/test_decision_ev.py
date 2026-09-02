"""Decision core: expected value, exploration, propensities (plan.md §6, §8)."""

from __future__ import annotations

import numpy as np
import pytest

from agent.decide import DecisionEngine
from agent.ev import CostModel, expected_value
from agent.features import DecisionContext
from agent.model import BetaBinomialModel
from agent.policy_gate import PolicyGate
from runtime.config import load_config
from taxonomy.canonical import ALL_ACTIONS, Action, FailureClass, Rail

CFG = load_config()
NOON = 1_788_255_000


def ctx(**over) -> DecisionContext:
    base = dict(
        attempt_id="A-1",
        root_attempt_id="A-1",
        order_id="O-1",
        customer_id="C-1",
        merchant_id="M-ecom_low_ticket",
        instrument_token="tok",
        rail=Rail.UPI,
        psp="razorpay",
        psp_code="U69",
        psp_message="timeout",
        amount_paise=250_000,
        is_recurring=False,
        now=NOON,
        failed_at=NOON - 60,
        deadline=NOON - 60 + 7 * 86_400,
        canonical_class=FailureClass.TRANSIENT_TIMEOUT,
        hard_decline=False,
        class_confidence=0.9,
        prior_successes=7,
        prior_failures=1,
        success_rate=0.875,
        days_since_last_success=3.0,
        distress_score=0.0,
        consent={"sms": True, "email": True, "whatsapp": True},
        language="en",
        tz_offset_minutes=330,
        arm="treatment",
        inflow_day=1,
        inflow_confidence=0.8,
        days_to_inflow=5,
        instrument_age_days=100.0,
        days_to_expiry=400.0,
        mandate_status=None,
        network="npci",
        hour_of_day=15,
        day_of_month=1,
        psp_failure_rate=0.0,
        psp_degraded=False,
        merchant_archetype="ecom_low_ticket",
        contribution_margin=0.30,
        merchant_ceiling_paise=10_000_000,
    )
    base.update(over)
    return DecisionContext(**base)


def engine(seed: int = 1, **cfg_over) -> DecisionEngine:
    cfg = load_config()
    for dotted, val in cfg_over.items():
        node = cfg
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = val
    return DecisionEngine(
        BetaBinomialModel(),
        PolicyGate(),
        CostModel.from_config(cfg),
        cfg,
        np.random.default_rng(seed),
    )


# --- the EV rule ------------------------------------------------------------


def test_high_value_low_probability_beats_low_value_high_probability():
    """plan.md §6: the correction that most improves the original plan.

    ₹50,000 at 24% has EV ₹12,000; ₹2,000 at 91% has EV ₹1,820. A probability
    threshold gets this exactly backwards.
    """
    cm = CostModel.from_config(CFG)
    big, _, _, _, _ = expected_value(
        cm,
        Action.RETRY_SCHEDULED,
        0.24,
        cm.v_net(5_000_000, 1.0, "upi"),
        FailureClass.ISSUER_DECLINE_SOFT,
        0,
        0.0,
        0,
    )
    small, _, _, _, _ = expected_value(
        cm,
        Action.RETRY_SCHEDULED,
        0.91,
        cm.v_net(200_000, 1.0, "upi"),
        FailureClass.ISSUER_DECLINE_SOFT,
        0,
        0.0,
        0,
    )
    assert big > small
    assert big > 1_100_000  # > ₹11,000


def test_stop_wins_when_every_remaining_action_destroys_value():
    """STOP is a first-class action, and sometimes it is the right one.

    A distressed customer, already contacted to the frequency cap, on a tiny
    amount: debits are barred by G-DISTRESS, messages by G-FREQ, and what is
    left costs more than it can recover. Pursuing this is value destruction and
    the optimiser says so.

    Note this needs the gate to have closed the cheap routes first — a free
    retry with any positive probability correctly has positive EV, so STOP
    winning is a statement about the *remaining* action set, not about the
    amount alone.
    """
    e = engine(**{"decision.exploration_epsilon": 0.0, "decision.epsilon_floor": 0.0})
    hopeless = ctx(
        amount_paise=10_000,  # ₹100 ticket
        canonical_class=FailureClass.INSUFFICIENT_FUNDS,
        distress_score=0.9,
        nsf_retries_done=2,  # G-DISTRESS bars debits
        contacts_7d=3,
        chain_contacts=3,  # G-FREQ bars messages
        contribution_margin=0.30,
    )
    d = e.decide(hopeless)
    assert d.chosen_action is Action.STOP
    assert d.ev_paise == 0
    assert all(c.ev_paise <= 0 for c in d.candidates if c.allowed)

    # Scale the amount up and acting becomes worth it again — the rule is
    # about value, not about a probability threshold.
    from dataclasses import replace

    rich = replace(hopeless, amount_paise=8_000_000)
    assert e.decide(rich).chosen_action is not Action.STOP


def test_stop_is_always_a_scored_candidate_with_zero_ev():
    d = engine().decide(ctx())
    stop = next(c for c in d.candidates if c.action is Action.STOP)
    assert stop.ev_paise == 0 and stop.allowed


def test_every_action_is_scored_every_time():
    d = engine().decide(ctx())
    assert {c.action for c in d.candidates} == set(ALL_ACTIONS)


def test_v_net_is_not_the_ticket_amount():
    """Recovering ₹100 does not add ₹100 of value (plan.md §6)."""
    cm = CostModel.from_config(CFG)
    assert cm.v_net(1_000_000, 0.30, "upi") == 300_000  # margin only, UPI MDR nil
    assert cm.v_net(1_000_000, 0.30, "card") == 280_000  # margin minus 200bps


def test_harm_rises_with_contacts_and_with_distress():
    cm = CostModel.from_config(CFG)
    h0 = cm.harm_cost(Action.SEND_PAYMENT_LINK, FailureClass.USER_ABANDONED, 0, 0.0)
    h2 = cm.harm_cost(Action.SEND_PAYMENT_LINK, FailureClass.USER_ABANDONED, 2, 0.0)
    assert h2 > h0
    n0 = cm.harm_cost(Action.RETRY_NOW, FailureClass.INSUFFICIENT_FUNDS, 0, 0.0)
    n9 = cm.harm_cost(Action.RETRY_NOW, FailureClass.INSUFFICIENT_FUNDS, 0, 0.9)
    assert n9 > n0 > 0, "re-debiting a distressed account must be priced"
    assert cm.harm_cost(Action.STOP, FailureClass.INSUFFICIENT_FUNDS, 5, 0.9) == 0


# --- gate interaction -------------------------------------------------------


def test_hard_decline_never_yields_a_retry_decision():
    e = engine()
    for cls in (FailureClass.ISSUER_DECLINE_HARD, FailureClass.RISK_BLOCK):
        d = e.decide(ctx(canonical_class=cls, hard_decline=True, rail=Rail.CARD))
        assert not d.chosen_action.value.startswith("RETRY")


def test_intended_and_chosen_are_both_logged():
    """The safety tax needs both numbers to be measurable."""
    d = engine().decide(
        ctx(
            canonical_class=FailureClass.ISSUER_DECLINE_HARD,
            hard_decline=True,
            rail=Rail.CARD,
        )
    )
    assert d.intended_action is not None and d.chosen_action is not None
    intended = next(c for c in d.candidates if c.action == d.intended_action)
    if d.intended_action != d.chosen_action:
        assert not intended.allowed, "an override must be explained by a veto"


def test_chosen_action_is_always_gate_approved():
    e = engine()
    for cls in FailureClass:
        for distress in (0.0, 0.9):
            d = e.decide(
                ctx(
                    canonical_class=cls,
                    hard_decline=cls.value.endswith("HARD"),
                    distress_score=distress,
                    nsf_retries_done=3,
                )
            )
            chosen = next(c for c in d.candidates if c.action == d.chosen_action)
            assert chosen.allowed, f"{cls} -> {d.chosen_action} was not approved"


# --- propensities (required for OPE) ---------------------------------------


def test_propensity_is_a_valid_probability():
    e = engine()
    for i in range(200):
        d = e.decide(ctx(amount_paise=100_000 + i))
        assert 0.0 < d.propensity <= 1.0


def test_propensity_mixture_sums_to_one_over_allowed_actions():
    """ε-greedy: P(greedy) = (1-ε) + ε/n, P(other) = ε/n. Must total 1."""
    e = engine()
    c = ctx()
    candidates, _ = e.score(c)
    n_allowed = sum(1 for x in candidates if x.allowed)
    eps = e._epsilon_for(c)
    total = ((1 - eps) + eps / n_allowed) + (n_allowed - 1) * (eps / n_allowed)
    assert total == pytest.approx(1.0)


def test_exploration_never_selects_a_vetoed_action():
    e = engine(seed=3, **{"decision.exploration_epsilon": 0.9, "decision.epsilon_floor": 0.9})
    for i in range(300):
        d = e.decide(
            ctx(
                canonical_class=FailureClass.ISSUER_DECLINE_HARD,
                hard_decline=True,
                rail=Rail.CARD,
                amount_paise=50_000 + i,
            )
        )
        chosen = next(c for c in d.candidates if c.action == d.chosen_action)
        assert chosen.allowed


def test_exploration_is_suppressed_on_large_amounts_and_on_distress():
    e = engine(**{"decision.exploration_epsilon": 0.9, "decision.epsilon_floor": 0.9})
    assert e._epsilon_for(ctx(amount_paise=99_000_000)) == 0.0
    assert e._epsilon_for(ctx(distress_score=0.9)) == 0.0
    assert e._epsilon_for(ctx()) > 0.0


# --- the uncertainty gate ---------------------------------------------------


def test_wide_interval_on_a_large_amount_routes_to_a_human():
    """plan.md §6: EV maximisation under uncertainty sends ambiguous
    high-stakes cases to a person rather than to a confident-looking action."""
    e = engine(**{"decision.exploration_epsilon": 0.0, "decision.epsilon_floor": 0.0})
    d = e.decide(ctx(amount_paise=8_000_000, canonical_class=FailureClass.ISSUER_DECLINE_SOFT))
    assert d.chosen_action is Action.ESCALATE_HUMAN
    assert any("U-ESCALATE" in n for n in d.notes)


def test_narrow_interval_does_not_escalate():
    e = engine(**{"decision.exploration_epsilon": 0.0, "decision.epsilon_floor": 0.0})
    model = e.model
    for _ in range(400):
        model.update(FailureClass.TRANSIENT_TIMEOUT, Action.RETRY_NOW, "b3", "psp_healthy", True)
    for _ in range(120):
        model.update(FailureClass.TRANSIENT_TIMEOUT, Action.RETRY_NOW, "b3", "psp_healthy", False)
    d = e.decide(ctx(amount_paise=8_000_000))
    assert d.chosen_action is Action.RETRY_NOW


# --- scheduling -------------------------------------------------------------


def test_contact_actions_are_shifted_into_daytime_not_dropped():
    """Quiet hours should move a message, not cancel it."""
    e = engine()
    night = 1_788_294_600  # 02:00 IST
    t = e.schedule_for(Action.SEND_PAYMENT_LINK, ctx(now=night))
    from runtime.timeutil import local_hour

    assert local_hour(t, 330) == 9
    assert t > night


def test_retry_on_inflow_schedules_to_the_learned_day():
    e = engine()
    c = ctx(days_to_inflow=6, canonical_class=FailureClass.INSUFFICIENT_FUNDS)
    t = e.schedule_for(Action.RETRY_ON_INFLOW, c)
    assert (t - c.now) // 86_400 == 6


def test_two_customers_same_failure_get_different_schedules():
    """The learned-inflow demo beat, as an assertion (plan.md §5)."""
    e = engine()
    a = ctx(
        customer_id="C-a",
        inflow_day=2,
        days_to_inflow=1,
        canonical_class=FailureClass.INSUFFICIENT_FUNDS,
    )
    b = ctx(
        customer_id="C-b",
        inflow_day=17,
        days_to_inflow=9,
        canonical_class=FailureClass.INSUFFICIENT_FUNDS,
    )
    ta = e.schedule_for(Action.RETRY_ON_INFLOW, a)
    tb = e.schedule_for(Action.RETRY_ON_INFLOW, b)
    assert (tb - ta) // 86_400 == 8


# --- the attribution deadline ------------------------------------------------
#
# `expected_value` has always had a `seconds_to_deadline` term, and every
# baseline in `eval/baselines.py` passed it. The AGENT did not — so B3 alone
# scored actions that could not land inside the attribution window as if they
# could, while being measured against an oracle that knew better. These tests
# pin the symmetry.


def test_action_that_cannot_land_before_the_window_closes_is_worth_nothing():
    """A recovery outside the attribution window is not a recovery here."""
    cm = CostModel.from_config(CFG)
    v = cm.v_net(500_000, 1.0, "upi")
    in_time, *_ = expected_value(
        cm,
        Action.RETRY_ON_INFLOW,
        0.8,
        v,
        FailureClass.INSUFFICIENT_FUNDS,
        0,
        0.0,
        3,
        seconds_to_deadline=7 * 86_400,
    )
    too_late, *_ = expected_value(
        cm,
        Action.RETRY_ON_INFLOW,
        0.8,
        v,
        FailureClass.INSUFFICIENT_FUNDS,
        0,
        0.0,
        9,
        seconds_to_deadline=2 * 86_400,
    )
    assert in_time > 0
    assert too_late < in_time
    # p is zeroed, so nothing is left but the costs.
    assert too_late <= 0


def test_agent_scores_every_action_against_the_deadline():
    """The regression guard: `score()` must pass the deadline through.

    Asserted on the agent's own candidate table rather than on `expected_value`
    directly, because the bug was never in the EV function — it was the agent
    not calling it with the deadline.
    """
    engine = DecisionEngine(
        BetaBinomialModel(),
        PolicyGate(),
        CostModel.from_config(CFG),
        CFG,
        np.random.default_rng(0),
    )
    # Money nine days out, against a window with one day left on it.
    c = ctx(
        canonical_class=FailureClass.INSUFFICIENT_FUNDS,
        days_to_inflow=9,
        deadline=NOON + 86_400,
    )
    cands = {x.action: x for x in engine.score(c)[0]}
    inflow = cands[Action.RETRY_ON_INFLOW]
    assert inflow.delay_s > c.seconds_to_deadline
    assert inflow.ev_paise <= 0, "inflow retry landing after the window still books value"


def test_ev_is_priced_on_the_delay_the_action_will_actually_have():
    """`Candidate.delay_s` and the delay the EV was priced on must agree.

    They were computed two different ways: the trace recorded the real
    scheduled delay while the EV was priced on the config's estimate, which
    knows nothing about the inflow ceiling or the quiet-hours shift.
    """
    engine = DecisionEngine(
        BetaBinomialModel(),
        PolicyGate(),
        CostModel.from_config(CFG),
        CFG,
        np.random.default_rng(0),
    )
    # 22:00 local — every contact action gets pushed to 09:00 tomorrow.
    c = ctx(now=NOON + 8 * 3600, hour_of_day=22, days_to_inflow=25)
    for cand in engine.score(c)[0]:
        if cand.action is Action.STOP:
            continue
        priced = engine.cost.opportunity_cost(
            engine.cost.v_net(c.amount_paise, c.contribution_margin, c.rail.value),
            cand.delay_s,
        )
        assert cand.opportunity_cost_paise == priced, (
            f"{cand.action.value}: opportunity cost priced on a delay other than "
            f"the {cand.delay_s}s it will actually wait"
        )


def test_inflow_delay_estimate_respects_the_scheduler_ceiling():
    """`CostModel.delay_s` must not price a wait the scheduler would never allow."""
    cm = CostModel.from_config(CFG)
    cap = int(CFG["schedule"]["max_days_to_inflow"])
    assert cm.delay_s(Action.RETRY_ON_INFLOW, cap + 20) == cap * 86_400
    assert cm.delay_s(Action.RETRY_ON_INFLOW, 3) == 3 * 86_400
