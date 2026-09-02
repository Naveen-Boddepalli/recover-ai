"""The baseline ladder, B0..B4 (plan.md §12.2).

    B0  no intervention (= holdout; measures organic recovery)
    B1  blind retry ×3 at fixed intervals, all failures
    B2  industry rules-per-code: hard/soft split, standard backoff per class
    B3  RecoverAI: calibrated model + EV + gate
    B4  oracle: EV-optimal using the simulator's TRUE probabilities

"Blind retry" is a strawman and beating it proves nothing. **B2 is the honest
bar** — it is what a competent payments team actually ships. The number that
matters is where B3 lands between B2 and B4:

    headroom captured = (B3 − B2) / (B4 − B2)

Capturing, say, 55% of the achievable gap over a competent rules baseline is a
far more credible claim than "+₹4.3L vs. blind retry".

Every rung returns a real `Decision` with a full candidate table and a logged
propensity, so the traces, the gate and the ledger behave identically across
the ladder — only the choice rule differs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np

from agent.decide import Decision, DecisionEngine
from agent.ev import Candidate, CostModel, expected_value
from agent.features import DecisionContext
from agent.model import BetaBinomialModel
from agent.policy_gate import PolicyGate
from taxonomy.canonical import ALL_ACTIONS, Action, FailureClass

FC = FailureClass


class _Base:
    """Shared machinery: score every action, apply the gate, build a Decision.

    Subclasses only supply `preference(ctx)` — an ordering over actions — so
    that every rung is gated identically and the safety comparison stays fair.
    """

    name = "base"

    def __init__(self, cfg: dict, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.gate = PolicyGate()
        self.cost_model = CostModel.from_config(cfg)
        self.model = BetaBinomialModel(
            prior_strength=cfg["model"]["prior_strength"],
            class_prior_strength=cfg["model"]["class_prior_strength"],
            credible_mass=cfg["model"]["credible_mass"],
        )
        self.bands = list(cfg["model"]["amount_bands_paise"])
        self.policy_version = f"{cfg['meta']['policy_version']}-{self.name}"
        self._engine = DecisionEngine(self.model, self.gate, self.cost_model, cfg, rng)

    def p_for(self, ctx: DecisionContext, action: Action) -> float:
        raise NotImplementedError

    def preference(self, ctx: DecisionContext) -> list[Action]:
        raise NotImplementedError

    def decide(self, ctx: DecisionContext) -> Decision:
        v_net = self.cost_model.v_net(ctx.amount_paise, ctx.contribution_margin, ctx.rail.value)
        candidates: list[Candidate] = []
        allowed_set: set[Action] = set()
        for action in ALL_ACTIONS:
            at = self._engine.schedule_for(action, ctx)
            verdict = self.gate.evaluate(action, self._engine.gate_context(ctx, at))
            p = self.p_for(ctx, action)
            ev, value, c_exec, c_harm, c_opp = expected_value(
                self.cost_model,
                action,
                p,
                v_net,
                ctx.canonical_class,
                ctx.chain_contacts,
                ctx.distress_score,
                ctx.days_to_inflow,
                seconds_to_deadline=ctx.seconds_to_deadline,
                delay_s=max(0, at - ctx.now),
            )
            if verdict.allowed:
                allowed_set.add(action)
            candidates.append(
                Candidate(
                    action=action,
                    p=p,
                    p_lo=p,
                    p_hi=p,
                    value_paise=value,
                    exec_cost_paise=c_exec,
                    harm_cost_paise=c_harm,
                    opportunity_cost_paise=c_opp,
                    ev_paise=ev,
                    delay_s=max(0, at - ctx.now),
                    trials=0,
                    evidence_level=self.name,
                    allowed=verdict.allowed,
                    veto_rule=verdict.veto_rule,
                )
            )

        order = self.preference(ctx)
        chosen = next((a for a in order if a in allowed_set), Action.STOP)
        if chosen is Action.ESCALATE_HUMAN:
            self._engine.note_escalation(self._engine.schedule_for(chosen, ctx))
        intended = order[0] if order else Action.STOP
        by_action = {c.action: c for c in candidates}
        candidates.sort(key=lambda c: -c.ev_paise)
        allowed_sorted = [c for c in candidates if c.allowed]
        runner_up = next((c for c in allowed_sorted if c.action != chosen), None)
        chosen_c = by_action[chosen]
        verdict_label = "approved" if chosen_c.allowed else f"vetoed:{chosen_c.veto_rule}"

        return Decision(
            decision_id=f"D-{uuid.uuid4().hex[:12]}",
            attempt_id=ctx.attempt_id,
            root_attempt_id=ctx.root_attempt_id,
            decided_at=ctx.now,
            chosen_action=chosen,
            intended_action=intended,
            scheduled_for=self._engine.schedule_for(chosen, ctx),
            ev_paise=chosen_c.ev_paise,
            p_success=chosen_c.p,
            p_lo=chosen_c.p_lo,
            p_hi=chosen_c.p_hi,
            propensity=1.0,  # deterministic policies
            exploration=False,
            gate_verdict=verdict_label,
            gate_rules_fired=[],
            candidates=candidates,
            arm=ctx.arm,
            policy_version=self.policy_version,
            runner_up_action=runner_up.action if runner_up else None,
            runner_up_ev_paise=runner_up.ev_paise if runner_up else None,
        )

    def recheck(self, ctx: DecisionContext, action: Action, at: int):
        """Every rung is re-gated at execution time, not just at decision time."""
        return self._engine.recheck(ctx, action, at)

    def observe(self, pending, success: bool) -> None:
        return None


# --------------------------------------------------------------------- B0
class B0NoIntervention(_Base):
    """Do nothing. Measures organic recovery — what the holdout arm sees."""

    name = "B0_no_intervention"

    def p_for(self, ctx, action):
        return 0.0

    def preference(self, ctx):
        return [Action.STOP]


# --------------------------------------------------------------------- B1
class B1BlindRetry(_Base):
    """Retry everything, three times, at fixed intervals. The strawman.

    Note it still goes through the gate: even the naive baseline is not allowed
    to retry a stolen card, because letting it would inflate our safety
    numbers by comparison rather than earning them.
    """

    name = "B1_blind_retry"

    def p_for(self, ctx, action):
        return 0.5 if action in (Action.RETRY_NOW, Action.RETRY_SCHEDULED) else 0.0

    def preference(self, ctx):
        if ctx.chain_retries >= 3:
            return [Action.STOP]
        return [Action.RETRY_NOW if ctx.chain_retries == 0 else Action.RETRY_SCHEDULED, Action.STOP]


# --------------------------------------------------------------------- B2
#: What a competent payments team ships: the right action per failure class,
#: with a standard backoff. No probabilities, no value arithmetic — the
#: decision is the same whether the payment is ₹200 or ₹2,00,000.
RULES_PER_CLASS: dict[FailureClass, list[Action]] = {
    FC.TRANSIENT_TIMEOUT: [Action.RETRY_NOW, Action.RETRY_SCHEDULED, Action.SEND_PAYMENT_LINK],
    FC.INSUFFICIENT_FUNDS: [
        Action.RETRY_SCHEDULED,
        Action.RETRY_ON_INFLOW,
        Action.SEND_PAYMENT_LINK,
    ],
    FC.ISSUER_DECLINE_SOFT: [Action.RETRY_SCHEDULED, Action.SWITCH_METHOD_PROMPT],
    FC.ISSUER_DECLINE_HARD: [Action.SWITCH_METHOD_PROMPT, Action.ESCALATE_HUMAN],
    FC.AUTH_NOT_COMPLETED: [Action.SEND_PAYMENT_LINK, Action.SEND_REMINDER],
    FC.USER_ABANDONED: [Action.SEND_PAYMENT_LINK, Action.SEND_REMINDER],
    FC.INSTRUMENT_EXPIRED: [Action.REFRESH_INSTRUMENT, Action.SWITCH_METHOD_PROMPT],
    FC.MANDATE_ISSUE: [Action.REFRESH_INSTRUMENT, Action.SEND_PAYMENT_LINK],
    FC.RISK_BLOCK: [Action.ESCALATE_HUMAN],
    FC.TECHNICAL_ERROR: [Action.RETRY_SCHEDULED, Action.RETRY_NOW],
    FC.UNKNOWN: [Action.ESCALATE_HUMAN],
}
B2_MAX_ACTIONS = 3


class B2IndustryRules(_Base):
    """The honest bar. Correct action per class, fixed backoff, no EV."""

    name = "B2_industry_rules"

    def p_for(self, ctx, action):
        from agent.model import PRIOR_BOOK

        return PRIOR_BOOK.get((ctx.canonical_class, action), 0.3)

    def preference(self, ctx):
        ladder = RULES_PER_CLASS.get(ctx.canonical_class, [Action.ESCALATE_HUMAN])
        step = ctx.chain_retries + ctx.chain_contacts
        if step >= min(B2_MAX_ACTIONS, len(ladder)):
            return [Action.STOP]
        return list(ladder[step:]) + [Action.STOP]


# --------------------------------------------------------------------- B3
class B3RecoverAI(_Base):
    """Calibrated model + expected value + gate + constrained exploration."""

    name = "B3_recoverai"

    def decide(self, ctx: DecisionContext) -> Decision:
        d = self._engine.decide(ctx)
        d.policy_version = self.policy_version
        return d

    def p_for(self, ctx, action):
        est = self.model.estimate(ctx.canonical_class, action, ctx.amount_band_key(self.bands), "-")
        return est.p

    def preference(self, ctx):
        return [Action.STOP]


# --------------------------------------------------------------------- B4
class B4Oracle(_Base):
    """EV-optimal using the simulator's TRUE probabilities.

    Unreachable by construction: it reads `sim/oracle.py`, which `agent/`
    cannot import. It lives in `eval/` for exactly that reason, and it bounds
    performance *in this simulated world only* — not in the real one.
    """

    name = "B4_oracle"

    def __init__(self, cfg, rng, psp, chains) -> None:
        super().__init__(cfg, rng)
        self.psp = psp
        self.chains = chains

    def p_for(self, ctx, action):
        chain = self.chains.get(ctx.root_attempt_id)
        if chain is None:
            return 0.0
        at = self._engine.schedule_for(action, ctx)
        return self.psp.true_p(chain, action, at)

    def preference(self, ctx: DecisionContext) -> list[Action]:
        v_net = self.cost_model.v_net(ctx.amount_paise, ctx.contribution_margin, ctx.rail.value)
        scored = []
        for action in ALL_ACTIONS:
            ev, *_ = expected_value(
                self.cost_model,
                action,
                self.p_for(ctx, action),
                v_net,
                ctx.canonical_class,
                ctx.chain_contacts,
                ctx.distress_score,
                ctx.days_to_inflow,
                seconds_to_deadline=ctx.seconds_to_deadline,
                delay_s=max(0, self._engine.schedule_for(action, ctx) - ctx.now),
            )
            scored.append((ev, action))
        scored.sort(key=lambda x: -x[0])
        return [a for _ev, a in scored]


@dataclass(frozen=True)
class LadderEntry:
    key: str
    label: str
    factory: object


def build_factory(kind: str):
    """Returns a factory matching `runtime.run.run_policy`'s expected signature."""

    def factory(cfg, rng, psp, store, conn, chains):
        if kind == "B0":
            return B0NoIntervention(cfg, rng)
        if kind == "B1":
            return B1BlindRetry(cfg, rng)
        if kind == "B2":
            return B2IndustryRules(cfg, rng)
        if kind == "B3":
            return B3RecoverAI(cfg, rng)
        if kind == "B4":
            return B4Oracle(cfg, rng, psp, chains)
        raise ValueError(kind)

    return factory


LADDER = ("B0", "B1", "B2", "B3", "B4")
