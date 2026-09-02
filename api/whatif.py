"""Re-decide the logged run under different cost coefficients.

    GET /api/whatif?nsf_retry_paise=12000&contact_cost_paise=8000

**What this does.** Every decision in the run stored the scalars its expected
value is a function of (`recovery_decisions.context_json`) and the model's
probability for each of the nine actions (`candidate_evs`). Given a different
`CostModel`, `agent.ev.expected_value` can therefore be re-evaluated over every
logged decision exactly as the agent would have evaluated it — in closed form,
in milliseconds, with no simulation.

**What this does NOT do, and the label the UI must carry.** It re-decides on
*logged contexts*. It does not re-run the world. The contexts themselves were
produced by the policy that actually ran: change the cost model enough and a
real re-run would take different actions, reach different states, and generate
a different set of contexts to decide over. So this answers

    "on the situations we actually faced, what would a differently-priced
     agent have chosen?"

and NOT

    "what would incremental recovery have been?"

Which is why this endpoint returns an action mix, a STOP share and a safety
tax — decision-composition quantities that are meaningful on a fixed context
set — and deliberately returns **no** recovery or lift figure, which would not
be.

**Gate verdicts are held at their logged values.** Re-running the Policy Gate
would need the full counter state at each decision point (retry budgets,
contact windows, escalation capacity), which is a re-run by another name. So
the gate's `allowed` flags are taken as logged, and the sliders move only the
cost model. That makes the safety tax reported here the tax *under the logged
constraint set*, which is the honest reading of it.
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from agent.ev import CostModel, expected_value
from api.store import money, rows
from runtime.config import load_config
from taxonomy.canonical import Action, FailureClass

#: Sliders the UI exposes: dotted config path -> (label, min, max, step).
#: Every one of these is a coefficient of `CostModel`; nothing here can change
#: a probability, a gate rule, or the world.
KNOBS: dict[str, dict[str, Any]] = {
    "harm.nsf_retry_paise": {
        "label": "NSF re-debit harm",
        "help": "Priced cost of debiting an account that is already short.",
        "min": 0,
        "max": 20000,
        "step": 500,
        "unit": "paise",
    },
    "harm.nsf_distress_multiplier": {
        "label": "Distress multiplier",
        "help": "How much harder harm bites on an already-distressed customer.",
        "min": 0.0,
        "max": 12.0,
        "step": 0.5,
        "unit": "x",
    },
    "harm.contact_escalation": {
        "label": "Contact fatigue",
        "help": "Each prior contact multiplies the harm of the next.",
        "min": 0.0,
        "max": 3.0,
        "step": 0.1,
        "unit": "x",
    },
    "action_cost_paise.SEND_REMINDER": {
        "label": "Cost per contact",
        "help": "The loaded ₹8 placeholder RESULTS.md flags. Moves all three "
        "contact actions together.",
        "min": 0,
        "max": 20000,
        "step": 250,
        "unit": "paise",
        "mirrors": [
            "action_cost_paise.SEND_PAYMENT_LINK",
            "action_cost_paise.SWITCH_METHOD_PROMPT",
        ],
    },
    "action_cost_paise.ESCALATE_HUMAN": {
        "label": "Cost per human review",
        "help": "A fully loaded support touch.",
        "min": 0,
        "max": 80000,
        "step": 1000,
        "unit": "paise",
    },
    "opportunity_cost_bps_per_day": {
        "label": "Opportunity cost",
        "help": "Basis points of value lost per day an order is tied up.",
        "min": 0.0,
        "max": 120.0,
        "step": 5.0,
        "unit": "bps/day",
    },
}


class KnobError(ValueError):
    """A knob value the panel must refuse rather than silently re-price on."""


def parse_override(key: str, raw: str) -> float:
    """Parse and bounds-check one query-string knob value.

    Two failure modes this closes, both reachable from a hand-typed URL:

    - `nan`, `inf` and anything that rounds past the float/int boundary are
      accepted by `float()` but blow up in the EV arithmetic downstream, so
      the panel answered a crafted URL with a 500 and a traceback in the log.
    - Values outside the declared `min`/`max` were applied anyway. The knobs
      route publishes those bounds and the UI honours them, so a value beyond
      them is a number no slider can produce — and it came back looking like a
      real answer (a negative harm price turns harm into a reward, and reports
      a ₹88-crore safety tax). Refusing is the honest response; silently
      clamping would answer a question the caller did not ask.
    """
    if key not in KNOBS:
        raise KnobError(f"unknown knob: {key}")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise KnobError(f"{key} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise KnobError(f"{key} must be a finite number, got {raw!r}")
    lo, hi = float(KNOBS[key]["min"]), float(KNOBS[key]["max"])
    if not lo <= value <= hi:
        raise KnobError(f"{key} must be between {lo:g} and {hi:g}, got {value:g}")
    return value


def defaults() -> dict[str, float]:
    cfg = load_config()
    out: dict[str, float] = {}
    for dotted in KNOBS:
        node: Any = cfg
        for part in dotted.split("."):
            node = node[part]
        out[dotted] = node
    return out


def knobs() -> list[dict[str, Any]]:
    base = defaults()
    return [{"key": k, "default": base[k], **v} for k, v in KNOBS.items()]


def _apply(cfg: dict, dotted: str, value: float) -> None:
    node: Any = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    current = node[parts[-1]]
    node[parts[-1]] = int(round(value)) if isinstance(current, int) else float(value)


def build_cost_model(overrides: dict[str, float]) -> CostModel:
    cfg = copy.deepcopy(load_config())
    for dotted, value in overrides.items():
        if dotted not in KNOBS:
            continue
        _apply(cfg, dotted, value)
        for mirror in KNOBS[dotted].get("mirrors", ()):
            _apply(cfg, mirror, value)
    return CostModel.from_config(cfg)


def _decisions() -> list[dict[str, Any]]:
    """Logged decisions that carry enough context to be re-derived."""
    return rows(
        "SELECT decision_id, chosen_action, intended_action, candidate_evs, "
        "context_json, exploration FROM recovery_decisions "
        "WHERE context_json IS NOT NULL AND arm_id='treatment'"
    )


def redecide(overrides: dict[str, float]) -> dict[str, Any]:
    cost = build_cost_model(overrides)
    decisions = _decisions()
    cfg = load_config()
    unc = cfg["decision"]["uncertainty_escalation"]
    ci_threshold = float(unc["ci_width_threshold"])
    unc_amount = int(unc["amount_threshold_paise"])

    mix: dict[str, int] = {a.value: 0 for a in Action}
    baseline_mix: dict[str, int] = {a.value: 0 for a in Action}
    changed = 0
    comparable = 0
    total_ev = 0
    baseline_ev = 0
    forgone = 0  # EV the gate refuses, under the re-priced model

    for d in decisions:
        ctx = json.loads(d["context_json"])
        cands = json.loads(d["candidate_evs"])
        cls = FailureClass(ctx["canonical_class"])
        v_net = cost.v_net(int(ctx["amount_paise"]), float(ctx["contribution_margin"]), ctx["rail"])

        scored: list[tuple[int, dict]] = []
        for c in cands:
            # `seconds_to_deadline` and the per-candidate `delay_s` are both
            # passed, because `agent.decide.DecisionEngine.score` passes both.
            # This has to reproduce what the agent actually computes — a
            # re-derivation that silently improves on the agent, or lags
            # behind it, is not a re-derivation. `test_whatif.py`'s
            # `test_shipped_values_reproduce_the_run_exactly` is the guard.
            #
            # `delay_s` is the delay the action really had, logged per
            # candidate at decision time by `schedule_for`; it already carries
            # the inflow ceiling and the quiet-hours shift, neither of which is
            # recoverable from `context_json` alone.
            ev, *_ = expected_value(
                cost,
                Action(c["action"]),
                float(c["p"]),
                v_net,
                cls,
                int(ctx["n_prior_contacts"]),
                float(ctx["distress_score"]),
                int(ctx["days_to_inflow"]),
                seconds_to_deadline=int(ctx["seconds_to_deadline"]),
                delay_s=c.get("delay_s"),
            )
            scored.append((ev, c))
        scored.sort(key=lambda t: -t[0])

        intended_ev = scored[0][0] if scored else 0
        allowed = [t for t in scored if t[1].get("allowed", True)]
        if not allowed:  # cannot happen: STOP is never vetoed
            allowed = [(0, {"action": Action.STOP.value})]
        chosen_ev, chosen_c = allowed[0]
        chosen = chosen_c["action"]

        # The uncertainty gate, reproduced from `agent.decide.Policy.decide`:
        # a wide credible interval on a large amount routes to a person rather
        # than taking a confident-looking automated action on a number we do
        # not actually know. Omitting it would misattribute those decisions to
        # the cost model.
        ci_width = float(chosen_c.get("p_hi", 0.0)) - float(chosen_c.get("p_lo", 0.0))
        esc = next((t for t in allowed if t[1]["action"] == Action.ESCALATE_HUMAN.value), None)
        if (
            ci_width > ci_threshold
            and int(ctx["amount_paise"]) >= unc_amount
            and chosen != Action.ESCALATE_HUMAN.value
            and esc is not None
        ):
            chosen_ev, chosen = esc[0], Action.ESCALATE_HUMAN.value

        mix[chosen] += 1
        baseline_mix[d["chosen_action"]] += 1
        total_ev += chosen_ev
        baseline_ev += int(
            next((c["ev_paise"] for c in cands if c["action"] == d["chosen_action"]), 0)
        )
        forgone += max(0, intended_ev - chosen_ev)
        # Exploration decisions were a coin flip, not an argmax, so they are
        # not evidence that the cost model changed anything. They are excluded
        # from the denominator rather than counted as spurious changes.
        if not d["exploration"]:
            comparable += 1
            if chosen != d["chosen_action"]:
                changed += 1

    n = max(1, len(decisions))
    contacts = (Action.SEND_REMINDER, Action.SEND_PAYMENT_LINK, Action.SWITCH_METHOD_PROMPT)
    retries = (Action.RETRY_NOW, Action.RETRY_SCHEDULED, Action.RETRY_ON_INFLOW)

    def share(counts: dict[str, int], group) -> float:
        return sum(counts[a.value] for a in group) / n

    return {
        "n_decisions": len(decisions),
        "changed": changed,
        "changed_share": changed / max(1, comparable),
        "n_comparable": comparable,
        "stop_share": mix[Action.STOP.value] / n,
        "baseline_stop_share": baseline_mix[Action.STOP.value] / n,
        "contact_share": share(mix, contacts),
        "baseline_contact_share": share(baseline_mix, contacts),
        "retry_share": share(mix, retries),
        "baseline_retry_share": share(baseline_mix, retries),
        "total_ev": money(total_ev),
        "baseline_total_ev": money(baseline_ev),
        "safety_tax": money(forgone),
        "mix": [
            {
                "action": a.value,
                "n": mix[a.value],
                "share": mix[a.value] / n,
                "baseline_n": baseline_mix[a.value],
                "baseline_share": baseline_mix[a.value] / n,
            }
            for a in Action
        ],
        "caveat": (
            "Re-decides on logged contexts; does not re-run the world. Gate verdicts "
            "are held at their logged values. No recovery or lift figure is reported, "
            "because neither is meaningful on a fixed context set."
        ),
    }
