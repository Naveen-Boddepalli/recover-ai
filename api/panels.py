"""The five panels of plan.md §13, as data.

Panel order is the demo order: headline first, per-class second, queue third,
decision trace fourth (the money shot), proof last. The arithmetic mirrors
`dashboard/app.py` exactly — that file stays the reference implementation, and
any divergence between the two is a bug here, not a feature.
"""

from __future__ import annotations

import json
from typing import Any

from api.store import llm, metrics, money, one, rows
from runtime.timeutil import local_iso
from taxonomy.canonical import CONTACT_ACTIONS

CONTACT_ACTION_NAMES = {a.value for a in CONTACT_ACTIONS}

LADDER = {
    "B0": "B0 no intervention",
    "B1": "B1 blind retry",
    "B2": "B2 industry rules",
    "B3": "B3 RecoverAI",
    "B4": "B4 oracle ceiling",
}


def meta() -> dict[str, Any]:
    """Provenance. `oracle_sha256` is the frozen-simulator proof (plan.md §25)."""
    run = one("SELECT * FROM run_meta ORDER BY created_at DESC LIMIT 1") or {}
    m = metrics() or {}
    return {
        "run_id": run.get("run_id"),
        "seed": run.get("seed"),
        "policy_name": run.get("policy_name"),
        "policy_version": run.get("policy_version"),
        "config_sha256": run.get("config_sha256"),
        "oracle_sha256": run.get("oracle_sha256"),
        "n_seeds": (m.get("summary", {}).get("B3", {}) or {}).get("n_seeds"),
        "has_metrics": bool(m),
    }


def headline() -> dict[str, Any]:
    """Panel 1. Incremental ₹ is the headline; gross recovery is the small number."""
    arms = {
        r["arm"]: r
        for r in rows(
            "SELECT arm, COUNT(*) n, AVG(recovered) rate, "
            "       COALESCE(SUM(amount_paise),0) stranded, "
            "       COALESCE(SUM(recovered_paise),0) recovered "
            "FROM chain_outcomes GROUP BY arm"
        )
    }
    treat = arms.get("treatment", {})
    hold = arms.get("holdout", {})

    rate_t = float(treat.get("rate") or 0.0)
    rate_h = float(hold.get("rate") or 0.0)
    stranded = int(treat.get("stranded") or 0)
    recovered = int(treat.get("recovered") or 0)
    # The claim is the difference against a no-intervention arm, not the rate.
    incremental = int((rate_t - rate_h) * stranded)

    spent = int(
        (
            one(
                "SELECT COALESCE(SUM(cost_paise),0) c FROM recovery_executions "
                "WHERE result!='suppressed'"
            )
            or {}
        ).get("c")
        or 0
    )

    return {
        "stranded": money(stranded),
        "incremental": money(incremental),
        "recovered": money(recovered),
        "spent": money(spent),
        "rate_treatment": rate_t,
        "rate_holdout": rate_h,
        "lift": rate_t - rate_h,
        "roi": (recovered / spent) if spent else None,
        "n_treatment": int(treat.get("n") or 0),
        "n_holdout": int(hold.get("n") or 0),
    }


def lift_by_class() -> list[dict[str, Any]]:
    """Panel 2. Classes whose CI crosses zero are published as no-detectable-lift."""
    per_class = (metrics() or {}).get("summary", {}).get("_per_class", {})
    out = []
    for cls, d in per_class.items():
        mean, lo, hi = d["lift"]
        out.append(
            {
                "canonical_class": cls,
                "lift": mean,
                "lift_lo": lo,
                "lift_hi": hi,
                "n": d["n"],
                "incremental": money(d["incremental_paise"][0]),
                "detectable": not (lo <= 0 <= hi),
            }
        )
    return sorted(out, key=lambda r: r["incremental"]["paise"], reverse=True)


def queue_filters() -> dict[str, list[str]]:
    return {
        "classes": [
            r["canonical_class"]
            for r in rows(
                "SELECT DISTINCT f.canonical_class FROM recovery_decisions d "
                "JOIN failure_classifications f ON f.attempt_id = d.attempt_id "
                "WHERE f.canonical_class IS NOT NULL ORDER BY 1"
            )
        ],
        "actions": [
            r["chosen_action"]
            for r in rows("SELECT DISTINCT chosen_action FROM recovery_decisions ORDER BY 1")
        ],
    }


def queue(
    canonical_class: str | None = None,
    action: str | None = None,
    overrides_only: bool = False,
    limit: int = 400,
) -> list[dict[str, Any]]:
    """Panel 3. Ranked by EV, because that is the order the agent cares about."""
    where = ["1=1"]
    params: list[Any] = []
    if canonical_class:
        where.append("f.canonical_class = ?")
        params.append(canonical_class)
    if action:
        where.append("d.chosen_action = ?")
        params.append(action)
    if overrides_only:
        # An override is policy vetoing the model — exploration is not an override.
        where.append("d.chosen_action != d.intended_action AND d.exploration = 0")
    params.append(int(limit))

    got = rows(
        "SELECT d.decision_id, d.root_attempt_id, a.amount_paise, a.rail, a.psp_code, "
        "       f.canonical_class, f.hard_decline, d.chosen_action, d.intended_action, "
        "       d.ev_paise, d.p_success, d.scheduled_for, d.gate_verdict, d.exploration, "
        "       d.arm_id "
        "FROM recovery_decisions d "
        "JOIN payment_attempts a ON a.attempt_id = d.attempt_id "
        "LEFT JOIN failure_classifications f ON f.attempt_id = d.attempt_id "
        f"WHERE {' AND '.join(where)} "
        "ORDER BY d.ev_paise DESC LIMIT ?",
        tuple(params),
    )
    return [
        {
            "decision_id": r["decision_id"],
            "root_attempt_id": r["root_attempt_id"],
            "amount": money(r["amount_paise"]),
            "rail": r["rail"],
            "psp_code": r["psp_code"],
            "canonical_class": r["canonical_class"],
            "hard_decline": bool(r["hard_decline"]),
            "chosen_action": r["chosen_action"],
            "intended_action": r["intended_action"],
            "overridden": r["chosen_action"] != r["intended_action"] and not r["exploration"],
            "exploration": bool(r["exploration"]),
            "ev": money(r["ev_paise"]),
            "p_success": r["p_success"],
            "scheduled_for": local_iso(int(r["scheduled_for"])) if r["scheduled_for"] else None,
            "gate_verdict": r["gate_verdict"],
            "arm_id": r["arm_id"],
        }
        for r in got
    ]


def _candidates(raw: str, chosen: str) -> list[dict[str, Any]]:
    out = []
    for c in json.loads(raw):
        out.append(
            {
                "action": c["action"],
                "p": None if c["action"] == "STOP" else c["p"],
                "p_lo": c.get("p_lo"),
                "p_hi": c.get("p_hi"),
                "value": money(c["value_paise"]),
                "exec_cost": money(c["exec_cost_paise"]),
                "harm_cost": money(c["harm_cost_paise"]),
                "opportunity_cost": money(c.get("opportunity_cost_paise", 0)),
                "ev": money(c["ev_paise"]),
                "allowed": bool(c["allowed"]),
                "veto_rule": c.get("veto_rule"),
                "evidence_level": c.get("evidence_level"),
                "trials": c.get("trials", 0),
                "chosen": c["action"] == chosen,
            }
        )
    return out


def trace(root_attempt_id: str) -> dict[str, Any] | None:
    """Panel 4 — the full ranked candidate table, the runner-up, and what the
    decision was worth. The narration and the customer message are display-time
    LLM surfaces served from the disk cache; neither touches the decision."""
    head = one(
        "SELECT a.attempt_id, a.amount_paise, a.rail, a.psp, a.psp_code, a.psp_message, "
        "       f.canonical_class, f.hard_decline, f.source, f.confidence, "
        "       c.preferred_language, c.prior_success_count, c.prior_failure_count, "
        "       c.inflow_day_of_month, c.inflow_confidence, c.distress_score, c.arm "
        "FROM payment_attempts a "
        "LEFT JOIN failure_classifications f ON f.attempt_id = a.attempt_id "
        "JOIN customers c ON c.customer_id = a.customer_id "
        "WHERE a.attempt_id = ?",
        (root_attempt_id,),
    )
    if head is None:
        return None

    provider = llm()
    steps = []
    for d in rows(
        "SELECT * FROM recovery_decisions WHERE root_attempt_id=? ORDER BY decided_at",
        (root_attempt_id,),
    ):
        runner_up = None
        if d["runner_up_action"] is not None and d["runner_up_ev_paise"] is not None:
            runner_ev = int(d["runner_up_ev_paise"])
            runner_up = {
                "action": d["runner_up_action"],
                "ev": money(runner_ev),
                "worth": money(int(d["ev_paise"]) - runner_ev),
            }

        message = None
        if d["chosen_action"] in CONTACT_ACTION_NAMES:
            # Queued, not sent — sending is gated on consent, quiet hours and
            # the frequency cap, and on explicit merchant approval.
            message = {
                "language": head["preferred_language"],
                "channel": "sms",
                "text": provider.generate_message(
                    {
                        "canonical_class": head["canonical_class"],
                        "language": head["preferred_language"],
                        "channel": "sms",
                    }
                ),
            }

        ex = one("SELECT * FROM recovery_executions WHERE decision_id=?", (d["decision_id"],))
        steps.append(
            {
                "decision_id": d["decision_id"],
                "decided_at": local_iso(int(d["decided_at"])),
                "chosen_action": d["chosen_action"],
                "intended_action": d["intended_action"],
                "overridden": d["chosen_action"] != d["intended_action"] and not d["exploration"],
                "exploration": bool(d["exploration"]),
                "propensity": d["propensity"],
                "policy_version": d["policy_version"],
                "gate_verdict": d["gate_verdict"],
                "gate_rules_fired": json.loads(d["gate_rules_fired"] or "[]"),
                "ev": money(d["ev_paise"]),
                "p_success": d["p_success"],
                "scheduled_for": local_iso(int(d["scheduled_for"])) if d["scheduled_for"] else None,
                "candidates": _candidates(d["candidate_evs"], d["chosen_action"]),
                "runner_up": runner_up,
                "narration": provider.narrate(
                    {
                        "canonical_class": head["canonical_class"],
                        "action": d["chosen_action"],
                    }
                ),
                "message": message,
                "execution": (
                    {
                        "executed_at": local_iso(int(ex["executed_at"])),
                        "result": ex["result"],
                        "success": ex["result"] == "success",
                        "recovered": money(ex["recovered_paise"]),
                        "cost": money(ex["cost_paise"]),
                        "idempotency_key": ex["idempotency_key"],
                        "latency_ms": ex["latency_ms"],
                    }
                    if ex
                    else None
                ),
            }
        )

    return {
        "root_attempt_id": root_attempt_id,
        "amount": money(head["amount_paise"]),
        "rail": head["rail"],
        "psp": head["psp"],
        "psp_code": head["psp_code"],
        "psp_message": head["psp_message"],
        "canonical_class": head["canonical_class"],
        "hard_decline": bool(head["hard_decline"]),
        "classified_by": head["source"],
        "classification_confidence": head["confidence"],
        "customer": {
            "arm": head["arm"],
            "language": head["preferred_language"],
            "prior_successes": head["prior_success_count"],
            "prior_failures": head["prior_failure_count"],
            "inflow_day": head["inflow_day_of_month"],
            "inflow_confidence": head["inflow_confidence"],
            "distress_score": head["distress_score"],
        },
        "steps": steps,
    }


def proof() -> dict[str, Any] | None:
    """Panel 5 — baseline ladder, calibration, and the safety counters."""
    m = metrics()
    if not m:
        return None
    s = m["summary"]

    ladder = [
        {
            "key": k,
            "label": LADDER[k],
            "incremental": money(s[k]["incremental_paise"][0]),
            "lo": money(s[k]["incremental_paise"][1]),
            "hi": money(s[k]["incremental_paise"][2]),
            "lift": s[k]["lift"][0],
        }
        for k in ("B0", "B1", "B2", "B3", "B4")
        if k in s
    ]

    reliability = next(
        (r["reliability"] for r in m["runs"] if r["policy"] == "B3" and r["reliability"]),
        [],
    )
    b3 = s.get("B3", {})
    return {
        "ladder": ladder,
        "headroom": s.get("_headroom"),
        "reliability": [
            {"bin": b, "predicted": p, "observed": o, "n": n} for b, p, o, n in reliability
        ],
        "calibration": {
            "ece": b3.get("ece", [None])[0],
            "brier": b3.get("brier", [None])[0],
            "auc": b3.get("auc", [None])[0],
        },
        "safety": b3.get("safety", {}),
        "n_seeds": b3.get("n_seeds"),
    }
