"""Expected value, not probability (plan.md §6).

This is the correction that most improves the original plan. "91% recovery ->
retry, 24% -> don't" is backwards on value:

    ₹50,000 at 24%  ->  EV ₹12,000     <- worth pursuing
    ₹2,000  at 91%  ->  EV  ₹1,820

    EV(a) = p(a) · V_net  −  c_exec(a)  −  c_harm(a)  −  c_opportunity(a)

with `STOP` fixed at EV = 0 by construction. If nothing beats zero we stop, and
that is a feature: it is what makes this an optimiser rather than a retry bot.

Two things this gets right that probability-thresholding gets wrong:
  1. the ₹50,000-at-24% case is correctly a RETRY,
  2. a ₹200 payment at 88% is correctly a STOP when the only viable action is
     a contact whose cost and annoyance exceed the value it can recover.

`V_net` is deliberately *not* the ticket amount: recovering ₹100 does not add
₹100 of value once contribution margin and the gateway fee on success are
taken out.
"""

from __future__ import annotations

from dataclasses import dataclass

from runtime.money import apply_bps, apply_rate, assert_paise
from taxonomy.canonical import CONTACT_ACTIONS, RETRY_ACTIONS, Action, FailureClass

DAY_S = 86_400


@dataclass(frozen=True, slots=True)
class CostModel:
    """Every coefficient here comes from config/params.yaml (plan.md §18)."""

    action_cost_paise: dict[str, int]
    harm_base_paise: dict[str, int]
    contact_escalation: float
    nsf_retry_paise: int
    nsf_distress_multiplier: float
    gateway_fee_bps: dict[str, int]
    opportunity_bps_per_day: float
    expected_settle_s: dict[str, int]

    @classmethod
    def from_config(cls, cfg: dict) -> CostModel:
        return cls(
            action_cost_paise=dict(cfg["action_cost_paise"]),
            harm_base_paise=dict(cfg["harm"]["base_paise"]),
            contact_escalation=float(cfg["harm"]["contact_escalation"]),
            nsf_retry_paise=int(cfg["harm"]["nsf_retry_paise"]),
            nsf_distress_multiplier=float(cfg["harm"]["nsf_distress_multiplier"]),
            gateway_fee_bps=dict(cfg["gateway_fee_bps"]),
            opportunity_bps_per_day=float(cfg["opportunity_cost_bps_per_day"]),
            expected_settle_s=dict(cfg["schedule"]["expected_settle_s"]),
        )

    def v_net(self, amount_paise: int, contribution_margin: float, rail: str) -> int:
        """Value of recovering this payment — NOT the ticket amount."""
        assert_paise(amount_paise)
        gross = apply_rate(amount_paise, contribution_margin)
        fee = apply_bps(amount_paise, self.gateway_fee_bps.get(rail, 0))
        return max(0, gross - fee)

    def exec_cost(self, action: Action) -> int:
        return int(self.action_cost_paise.get(action.value, 0))

    def harm_cost(
        self,
        action: Action,
        cls: FailureClass,
        n_prior_contacts: int,
        distress_score: float,
    ) -> int:
        """Customer annoyance, churn risk, and NSF-fee exposure — priced.

        Without this term the objective is "maximise merchant revenue with no
        constraint", which in the real world means repeatedly debiting people
        who are already short of money and triggering bank penalty fees they
        cannot afford (plan.md §22).
        """
        if action is Action.STOP:
            return 0
        base = float(self.harm_base_paise.get(action.value, 0))
        if action in CONTACT_ACTIONS:
            base *= 1.0 + self.contact_escalation * max(0, n_prior_contacts)
        if action in RETRY_ACTIONS and cls is FailureClass.INSUFFICIENT_FUNDS:
            base += self.nsf_retry_paise * (
                1.0 + self.nsf_distress_multiplier * max(0.0, distress_score)
            )
        return int(round(base))

    def delay_s(self, action: Action, days_to_inflow: int) -> int:
        if action is Action.RETRY_ON_INFLOW:
            return int(max(0, days_to_inflow) * DAY_S)
        return int(self.expected_settle_s.get(action.value, 0))

    def opportunity_cost(self, v_net_paise: int, delay_seconds: int) -> int:
        """Cost of tying up an order while we wait (plan.md §6)."""
        days = max(0.0, delay_seconds / DAY_S)
        return apply_bps(v_net_paise, self.opportunity_bps_per_day * days)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One row of the decision trace — the artefact that proves the machinery."""

    action: Action
    p: float
    p_lo: float
    p_hi: float
    value_paise: int
    exec_cost_paise: int
    harm_cost_paise: int
    opportunity_cost_paise: int
    ev_paise: int
    delay_s: int
    trials: int
    evidence_level: str
    allowed: bool = True
    veto_rule: str | None = None

    @property
    def ci_width(self) -> float:
        return self.p_hi - self.p_lo

    def to_dict(self) -> dict:
        return {
            "action": self.action.value,
            "p": round(self.p, 4),
            "p_lo": round(self.p_lo, 4),
            "p_hi": round(self.p_hi, 4),
            "value_paise": self.value_paise,
            "exec_cost_paise": self.exec_cost_paise,
            "harm_cost_paise": self.harm_cost_paise,
            "opportunity_cost_paise": self.opportunity_cost_paise,
            "ev_paise": self.ev_paise,
            "delay_s": self.delay_s,
            "trials": self.trials,
            "evidence_level": self.evidence_level,
            "allowed": self.allowed,
            "veto_rule": self.veto_rule,
        }


def expected_value(
    cost_model: CostModel,
    action: Action,
    p: float,
    v_net_paise: int,
    cls: FailureClass,
    n_prior_contacts: int,
    distress_score: float,
    days_to_inflow: int,
    seconds_to_deadline: int | None = None,
) -> tuple[int, int, int, int, int]:
    """Returns (ev, value_component, exec_cost, harm_cost, opportunity_cost).

    `seconds_to_deadline` is the time left in the attribution window. An action
    that cannot complete before the window closes earns NOTHING, however likely
    it is to succeed eventually — a recovery outside the window is not a
    recovery as far as this experiment is concerned. Without this the agent
    happily schedules a retry for the customer's payday nine days out against a
    seven-day window and books expected value it can never be paid.
    """
    if action is Action.STOP:
        return 0, 0, 0, 0, 0
    delay = cost_model.delay_s(action, days_to_inflow)
    if seconds_to_deadline is not None and delay > seconds_to_deadline:
        p = 0.0
    value = apply_rate(v_net_paise, p)
    c_exec = cost_model.exec_cost(action)
    c_harm = cost_model.harm_cost(action, cls, n_prior_contacts, distress_score)
    c_opp = cost_model.opportunity_cost(v_net_paise, delay)
    return value - c_exec - c_harm - c_opp, value, c_exec, c_harm, c_opp
