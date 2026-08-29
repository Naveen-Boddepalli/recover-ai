"""Decision trace rendering (plan.md §13, Panel 4).

Showing the full ranked candidate table — the runner-up included, and the value
of having chosen the winner over it — is what proves there is real machinery
behind the answer rather than a rule with a nice UI. Same renderer feeds the
terminal and the dashboard, so what a judge sees on screen is what the ledger
holds.
"""

from __future__ import annotations

from runtime.money import fmt_inr
from runtime.timeutil import local_iso
from taxonomy.canonical import Action

TICK, CROSS = "✅", "🚫"


def render_trace(decision, ctx, classification, execution=None, width: int = 96) -> str:
    lines: list[str] = []
    add = lines.append

    add("─" * width)
    add(
        f"{ctx.attempt_id}  ·  {fmt_inr(ctx.amount_paise)}  ·  {ctx.rail.value.upper()}  ·  "
        f"psp_code {classification_code(ctx, classification)} → "
        f"{classification.canonical_class.value} "
        f"({classification.source.value}, conf {classification.confidence:.2f})"
        + ("  [HARD DECLINE]" if classification.hard_decline else "")
    )
    add(
        f"Customer: {ctx.prior_successes} prior successes, {ctx.prior_failures} "
        f"{'failure' if ctx.prior_failures == 1 else 'failures'} · "
        f"inflow day {ctx.inflow_day} (conf {ctx.inflow_confidence:.2f}, "
        f"{ctx.days_to_inflow}d away) · "
        + (
            f"DISTRESSED {ctx.distress_score:.2f}"
            if ctx.distress_score >= 0.6
            else f"not distressed ({ctx.distress_score:.2f})"
        )
    )
    ctx_line = f"Context: PSP {ctx.psp} failure rate {ctx.psp_failure_rate:.0%} in the last 15 min"
    if ctx.psp_degraded:
        ctx_line += "  → likely issuer-side outage window"
    add(ctx_line)
    add(
        f"Merchant: {ctx.merchant_archetype} · margin {ctx.contribution_margin:.0%} · "
        f"arm: {ctx.arm}"
    )
    add("")
    add(f"  {'ACTION':<22}{'p(success)':<20}{'value':>10}{'cost':>8}{'harm':>8}{'EV':>12}   gate")
    for c in decision.candidates:
        p_txt = "—" if c.action is Action.STOP else f"{c.p:.2f} [{c.p_lo:.2f},{c.p_hi:.2f}]"
        mark = TICK if c.allowed else f"{CROSS} {c.veto_rule}"
        star = " ←" if c.action == decision.chosen_action else ""
        add(
            f"  {c.action.value:<22}{p_txt:<20}"
            f"{(fmt_inr(c.value_paise) if c.action is not Action.STOP else '—'):>10}"
            f"{(fmt_inr(c.exec_cost_paise) if c.action is not Action.STOP else '—'):>8}"
            f"{(fmt_inr(c.harm_cost_paise) if c.action is not Action.STOP else '—'):>8}"
            f"{fmt_inr(c.ev_paise):>12}   {mark}{star}"
        )
    add("")

    mode = "explore" if decision.exploration else "exploit"
    add(
        f"→ DECISION: {decision.chosen_action.value} ({mode}; "
        f"propensity {decision.propensity:.2f}) · policy {decision.policy_version} · "
        f"arm: {decision.arm}"
    )
    if decision.intended_action != decision.chosen_action and not decision.exploration:
        forgone = _ev_of(decision, decision.intended_action) - decision.ev_paise
        add(
            f"→ OVERRIDDEN: model wanted {decision.intended_action.value}; "
            f"policy chose otherwise. Safety tax on this decision: "
            f"{fmt_inr(max(0, forgone))}"
        )
    add(f"→ GATE: {decision.gate_verdict} ({' · '.join(decision.gate_rules_fired) or 'n/a'})")
    for note in decision.notes:
        add(f"→ NOTE: {note}")
    if decision.scheduled_for and decision.chosen_action is not Action.STOP:
        add(
            f"→ SCHEDULED: {local_iso(decision.scheduled_for, ctx.tz_offset_minutes)} "
            f"(+{(decision.scheduled_for - ctx.now) / 3600:.1f}h)"
        )
    if execution is not None:
        add(
            f"→ EXECUTED {local_iso(execution.executed_at, ctx.tz_offset_minutes)} → "
            f"{execution.result.upper()}"
            + (
                f" → {fmt_inr(execution.recovered_paise)} recovered"
                if execution.recovered_paise
                else ""
            )
            + f" · cost {fmt_inr(execution.cost_paise)} · {execution.latency_ms / 1000:.1f}s"
        )
    if decision.runner_up_action is not None:
        add(
            f"→ COUNTERFACTUAL: second-best ({decision.runner_up_action.value}) EV was "
            f"{fmt_inr(decision.runner_up_ev_paise)} → decision worth "
            f"{'+' if decision.decision_value_paise >= 0 else ''}"
            f"{fmt_inr(decision.decision_value_paise)}"
        )
    return "\n".join(lines)


def _ev_of(decision, action: Action) -> int:
    for c in decision.candidates:
        if c.action == action:
            return c.ev_paise
    return 0


def classification_code(ctx, classification) -> str:
    return getattr(ctx, "psp_code", None) or "(no code)"
