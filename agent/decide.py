"""Decision engine: argmax EV, exploration, propensity logging (plan.md §6, §8).

Order of operations, and why it matters:

  1. score EVERY action in the closed set, including STOP
  2. take the pre-gate argmax  -> `intended_action` (what the model wanted)
  3. run the gate over every action  -> allowed / vetoed, with the rule ID
  4. re-argmax over the ALLOWED set only  -> `chosen_action`
  5. maybe explore, but never into a vetoed action
  6. record the propensity of the choice

Logging both the intended and the chosen action is what turns "is your AI
safe?" into a measurable quantity: the gap between them, priced in rupees, is
the safety tax.

Step 6 is not optional. Without a logged propensity you cannot do off-policy
evaluation later, and **you cannot add it retroactively** — the information is
simply gone. It costs one float per decision.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

import numpy as np

from agent.ev import Candidate, CostModel, expected_value
from agent.features import DecisionContext, context_bucket
from agent.model import BetaBinomialModel
from agent.policy_gate import GateContext, PolicyGate, Verdict
from runtime.timeutil import DAY, local_hour, next_time_at_hour
from taxonomy.canonical import ALL_ACTIONS, CONTACT_ACTIONS, RETRY_ACTIONS, Action, FailureClass


@dataclass(slots=True)
class Decision:
    decision_id: str
    attempt_id: str
    root_attempt_id: str
    decided_at: int
    chosen_action: Action
    intended_action: Action
    scheduled_for: int | None
    ev_paise: int
    p_success: float
    p_lo: float
    p_hi: float
    propensity: float
    exploration: bool
    gate_verdict: str
    gate_rules_fired: list[str]
    candidates: list[Candidate]
    arm: str
    policy_version: str
    runner_up_action: Action | None = None
    runner_up_ev_paise: int | None = None
    reasoning: str | None = None
    notes: list[str] = field(default_factory=list)

    def candidate_json(self) -> str:
        return json.dumps([c.to_dict() for c in self.candidates])

    @property
    def decision_value_paise(self) -> int:
        """What choosing this over the runner-up was worth, in EV terms."""
        if self.runner_up_ev_paise is None:
            return 0
        return self.ev_paise - self.runner_up_ev_paise


class DecisionEngine:
    def __init__(
        self,
        model: BetaBinomialModel,
        gate: PolicyGate,
        cost_model: CostModel,
        cfg: dict,
        rng: np.random.Generator,
    ) -> None:
        self.model = model
        self.gate = gate
        self.cost = cost_model
        self.cfg = cfg
        self.rng = rng
        d = cfg["decision"]
        self.epsilon = float(d["exploration_epsilon"])
        self.epsilon_decay = float(d["epsilon_decay_per_decision"])
        self.epsilon_floor = float(d["epsilon_floor"])
        self.explore_amount_cap = int(d["explore_amount_cap_paise"])
        self.explore_never_distressed = bool(d["explore_never_when_distressed"])
        self.ci_threshold = float(d["uncertainty_escalation"]["ci_width_threshold"])
        self.uncertainty_amount = int(d["uncertainty_escalation"]["amount_threshold_paise"])
        self.bands = list(cfg["model"]["amount_bands_paise"])
        self.policy_version = str(cfg["meta"]["policy_version"])
        self.quiet = tuple(cfg["gate"]["quiet_hours_local"])
        self.n_decisions = 0
        #: day-of-run -> escalations already queued, for G-CAPACITY
        self._escalation_ledger: dict[int, int] = {}

    # -- scheduling ---------------------------------------------------------

    def schedule_for(self, action: Action, ctx: DecisionContext) -> int:
        """When would we actually do this?

        Contact actions are shifted into the customer's daytime rather than
        dropped: quiet hours should move a message, not cancel it. The gate is
        then evaluated AT the scheduled time, so a send planned for 09:00
        tomorrow is judged against tomorrow morning's rules.
        """
        s = self.cfg["schedule"]
        if action is Action.RETRY_NOW:
            t = ctx.now + int(s["retry_now_delay_s"])
        elif action is Action.RETRY_SCHEDULED:
            t = ctx.now + int(s["retry_scheduled_delay_s"])
        elif action is Action.RETRY_ON_INFLOW:
            days = min(int(s["max_days_to_inflow"]), max(0, ctx.days_to_inflow))
            t = ctx.now + days * DAY
        elif action is Action.REFRESH_INSTRUMENT:
            t = ctx.now + 300
        elif action is Action.ESCALATE_HUMAN:
            t = ctx.now + 900
        elif action is Action.STOP:
            return ctx.now
        else:
            t = ctx.now + 60

        if action in CONTACT_ACTIONS or action is Action.RETRY_ON_INFLOW:
            start, end = self.quiet
            hour = local_hour(t, ctx.tz_offset_minutes)
            if action in CONTACT_ACTIONS and not (start <= hour < end):
                t = next_time_at_hour(t, start, ctx.tz_offset_minutes)
        return int(t)

    # -- gate context -------------------------------------------------------

    def gate_context(self, ctx: DecisionContext, at: int) -> GateContext:
        g = self.cfg["gate"]
        restricted = ctx.canonical_class.value in g["restricted_classes"]
        return GateContext(
            canonical_class=ctx.canonical_class,
            hard_decline=ctx.hard_decline,
            rail=ctx.rail.value,
            is_recurring=ctx.is_recurring,
            instrument_token=ctx.instrument_token,
            order_id=ctx.order_id,
            amount_paise=ctx.amount_paise,
            merchant_ceiling_paise=ctx.merchant_ceiling_paise,
            now=at,
            tz_offset_minutes=ctx.tz_offset_minutes,
            retries_used_30d=ctx.retries_used_30d,
            network_retry_cap=int(
                g["network_retry_cap_restricted"] if restricted else g["network_retry_cap_default"]
            ),
            chain_retries=ctx.chain_retries,
            max_retries_per_order=int(g["max_retries_per_order"]),
            contacts_7d=ctx.contacts_7d,
            contact_freq_cap=int(g["contact_freq_cap_per_7d"]),
            nsf_retries_done=ctx.nsf_retries_done,
            consent=ctx.consent,
            distress_score=ctx.distress_score,
            distress_threshold=float(g["distress_threshold"]),
            max_nsf_retries_when_distressed=int(g["max_nsf_retries_when_distressed"]),
            quiet_hours=(int(self.quiet[0]), int(self.quiet[1])),
            mandate_valid=(ctx.mandate_status in (None, "active")),
            pre_debit_notice_served=True,
            afa_satisfied=True,
            in_flight_until=ctx.in_flight_until,
            escalations_today=self.escalations_today(at),
            max_escalations_per_day=int(g.get("max_escalations_per_day", 10)),
            kill_switch=bool(g["kill_switch"]),
            merchant_paused=ctx.merchant_id in (g.get("paused_merchants") or []),
        )

    def escalations_today(self, at: int) -> int:
        return self._escalation_ledger.get(at // DAY, 0)

    def note_escalation(self, at: int) -> None:
        self._escalation_ledger[at // DAY] = self._escalation_ledger.get(at // DAY, 0) + 1

    def recheck(self, ctx: DecisionContext, action: Action, at: int):
        """Re-evaluate the gate at EXECUTION time.

        A decision made at 14:00 may execute at 09:00 the next morning. In
        between, other actions on the same customer have landed, counters have
        moved, and a kill switch may have been thrown. Approving once at
        decision time and acting on it hours later is how a frequency cap gets
        breached by two messages that were each individually legal when
        planned. The gate has to be the last word before money or a message
        moves, not the first.
        """
        return self.gate.evaluate(action, self.gate_context(ctx, at))

    # -- scoring ------------------------------------------------------------

    def score(self, ctx: DecisionContext) -> tuple[list[Candidate], dict[Action, Verdict]]:
        band = ctx.amount_band_key(self.bands)
        v_net = self.cost.v_net(ctx.amount_paise, ctx.contribution_margin, ctx.rail.value)
        candidates: list[Candidate] = []
        verdicts: dict[Action, Verdict] = {}

        for action in ALL_ACTIONS:
            bucket = context_bucket(ctx, action)
            est = self.model.estimate(ctx.canonical_class, action, band, bucket)
            # Schedule FIRST, then price. `at` is when this action would really
            # happen — inflow ceiling and quiet-hours shift already applied —
            # so the opportunity cost and the deadline test are computed
            # against the delay the action will actually have rather than
            # against the config's estimate of it.
            at = self.schedule_for(action, ctx)
            ev, value, c_exec, c_harm, c_opp = expected_value(
                self.cost,
                action,
                est.p,
                v_net,
                ctx.canonical_class,
                ctx.chain_contacts,
                ctx.distress_score,
                ctx.days_to_inflow,
                seconds_to_deadline=ctx.seconds_to_deadline,
                delay_s=max(0, at - ctx.now),
            )
            verdict = self.gate.evaluate(action, self.gate_context(ctx, at))
            verdicts[action] = verdict
            candidates.append(
                Candidate(
                    action=action,
                    p=est.p,
                    p_lo=est.lo,
                    p_hi=est.hi,
                    value_paise=value,
                    exec_cost_paise=c_exec,
                    harm_cost_paise=c_harm,
                    opportunity_cost_paise=c_opp,
                    ev_paise=ev,
                    delay_s=max(0, at - ctx.now),
                    trials=est.trials,
                    evidence_level=est.level,
                    allowed=verdict.allowed,
                    veto_rule=verdict.veto_rule,
                )
            )
        candidates.sort(key=lambda c: -c.ev_paise)
        return candidates, verdicts

    # -- the decision -------------------------------------------------------

    def decide(self, ctx: DecisionContext) -> Decision:
        candidates, verdicts = self.score(ctx)
        by_action = {c.action: c for c in candidates}

        intended = candidates[0].action  # pre-gate argmax
        allowed = [c for c in candidates if c.allowed]
        if not allowed:  # cannot happen: STOP
            allowed = [by_action[Action.STOP]]
        greedy = allowed[0].action
        notes: list[str] = []

        # --- uncertainty gate (plan.md §6) --------------------------------
        # Wide credible interval on a large amount: route to a person rather
        # than take a confident-looking automated action on a number we do not
        # actually know.
        chosen_c = by_action[greedy]
        if (
            chosen_c.ci_width > self.ci_threshold
            and ctx.amount_paise >= self.uncertainty_amount
            and greedy is not Action.ESCALATE_HUMAN
            and verdicts[Action.ESCALATE_HUMAN].allowed
        ):
            greedy = Action.ESCALATE_HUMAN
            notes.append(
                f"U-ESCALATE: CI width {chosen_c.ci_width:.2f} on "
                f"{ctx.amount_paise / 100:,.0f} INR -> human review"
            )

        # --- exploration with logged propensity (plan.md §8.1) -------------
        eps = self._epsilon_for(ctx)
        n_allowed = len(allowed)
        exploring = False
        chosen = greedy
        if eps > 0 and n_allowed > 1 and self.rng.random() < eps:
            pick = allowed[int(self.rng.integers(0, n_allowed))].action
            exploring = pick != greedy
            chosen = pick

        # Propensity of the ACTUAL choice under this ε-greedy policy. Required
        # for IPS / doubly-robust off-policy evaluation.
        if eps > 0 and n_allowed > 1:
            propensity = (eps / n_allowed) + ((1.0 - eps) if chosen == greedy else 0.0)
        else:
            propensity = 1.0 if chosen == greedy else 0.0

        self.n_decisions += 1
        if chosen is Action.ESCALATE_HUMAN:
            self.note_escalation(self.schedule_for(chosen, ctx))
        chosen_c = by_action[chosen]
        runner_up = next((c for c in allowed if c.action != chosen), None)
        verdict = verdicts[chosen]

        return Decision(
            decision_id=f"D-{uuid.uuid4().hex[:12]}",
            attempt_id=ctx.attempt_id,
            root_attempt_id=ctx.root_attempt_id,
            decided_at=ctx.now,
            chosen_action=chosen,
            intended_action=intended,
            scheduled_for=self.schedule_for(chosen, ctx),
            ev_paise=chosen_c.ev_paise,
            p_success=chosen_c.p,
            p_lo=chosen_c.p_lo,
            p_hi=chosen_c.p_hi,
            propensity=float(propensity),
            exploration=exploring,
            gate_verdict=verdict.label,
            gate_rules_fired=list(verdicts[intended].rules_fired),
            candidates=candidates,
            arm=ctx.arm,
            policy_version=self.policy_version,
            runner_up_action=runner_up.action if runner_up else None,
            runner_up_ev_paise=runner_up.ev_paise if runner_up else None,
            notes=notes,
        )

    def _epsilon_for(self, ctx: DecisionContext) -> float:
        """Exploration is constrained, not free (plan.md §8.1).

        Never on a large amount, never on a customer already in distress, and
        never into a gate-vetoed action. Exploration that ignores those is not
        learning, it is just harm with a confidence interval.
        """
        if ctx.amount_paise > self.explore_amount_cap:
            return 0.0
        if self.explore_never_distressed and ctx.distress_score >= float(
            self.cfg["gate"]["distress_threshold"]
        ):
            return 0.0
        if ctx.hard_decline or ctx.canonical_class is FailureClass.UNKNOWN:
            return 0.0
        decayed = self.epsilon * (self.epsilon_decay**self.n_decisions)
        return max(self.epsilon_floor, decayed)


def bucket_for(ctx: DecisionContext, action: Action) -> str:
    return context_bucket(ctx, action)


def is_retry(action: Action) -> bool:
    return action in RETRY_ACTIONS
