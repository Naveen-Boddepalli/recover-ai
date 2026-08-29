"""Export decision traces from the demo database (plan.md §25, §26).

The demo must never depend on a live run. This writes representative traces to
a file that can be shown if anything misbehaves on stage — one per failure
class, chosen to include the cases the pitch actually turns on:
a hard decline being refused, a balance shortfall scheduled to payday, and a
case where STOP wins.

    uv run python -m scripts.export_traces
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from agent.decide import Decision
from agent.ev import Candidate
from agent.features import DecisionContext
from agent.normalizer import Classification
from runtime.trace import render_trace
from taxonomy.canonical import Action, ClassSource, FailureClass, Rail

REPO = Path(__file__).resolve().parent.parent


def _rehydrate(row) -> tuple[Decision, DecisionContext, Classification]:
    cands = [
        Candidate(
            action=Action(c["action"]),
            p=c["p"],
            p_lo=c["p_lo"],
            p_hi=c["p_hi"],
            value_paise=c["value_paise"],
            exec_cost_paise=c["exec_cost_paise"],
            harm_cost_paise=c["harm_cost_paise"],
            opportunity_cost_paise=c["opportunity_cost_paise"],
            ev_paise=c["ev_paise"],
            delay_s=c["delay_s"],
            trials=c["trials"],
            evidence_level=c["evidence_level"],
            allowed=c["allowed"],
            veto_rule=c["veto_rule"],
        )
        for c in json.loads(row["candidate_evs"])
    ]
    decision = Decision(
        decision_id=row["decision_id"],
        attempt_id=row["attempt_id"],
        root_attempt_id=row["root_attempt_id"],
        decided_at=row["decided_at"],
        chosen_action=Action(row["chosen_action"]),
        intended_action=Action(row["intended_action"]),
        scheduled_for=row["scheduled_for"],
        ev_paise=row["ev_paise"],
        p_success=row["p_success"],
        p_lo=row["p_success_lo"] or 0.0,
        p_hi=row["p_success_hi"] or 0.0,
        propensity=row["propensity"],
        exploration=bool(row["exploration"]),
        gate_verdict=row["gate_verdict"],
        gate_rules_fired=json.loads(row["gate_rules_fired"] or "[]"),
        candidates=cands,
        arm=row["arm_id"],
        policy_version=row["policy_version"],
        runner_up_action=Action(row["runner_up_action"]) if row["runner_up_action"] else None,
        runner_up_ev_paise=row["runner_up_ev_paise"],
    )
    ctx = DecisionContext(
        attempt_id=row["attempt_id"],
        root_attempt_id=row["root_attempt_id"],
        order_id=row["order_id"],
        customer_id=row["customer_id"],
        merchant_id=row["merchant_id"],
        instrument_token=row["instrument_token"] or "",
        rail=Rail(row["rail"]),
        psp=row["psp"],
        psp_code=row["psp_code"] or "",
        psp_message=row["psp_message"] or "",
        amount_paise=row["amount_paise"],
        is_recurring=bool(row["is_recurring"]),
        now=row["decided_at"],
        failed_at=row["attempted_at"],
        deadline=row["attempted_at"] + 7 * 86400,
        canonical_class=FailureClass(row["canonical_class"]),
        hard_decline=bool(row["hard_decline"]),
        class_confidence=row["confidence"],
        prior_successes=row["prior_successes"] or 0,
        prior_failures=row["prior_failures"] or 0,
        success_rate=0.0,
        days_since_last_success=0.0,
        distress_score=row["distress_score"] or 0.0,
        consent={},
        language=row["preferred_language"] or "en",
        tz_offset_minutes=row["tz_offset_minutes"] or 330,
        arm=row["arm_id"],
        inflow_day=row["inflow_day_of_month"] or 1,
        inflow_confidence=row["inflow_confidence"] or 0.0,
        days_to_inflow=0,
        instrument_age_days=0.0,
        days_to_expiry=None,
        mandate_status=None,
        network=None,
        hour_of_day=0,
        day_of_month=1,
        psp_failure_rate=0.0,
        psp_degraded=False,
        merchant_archetype=row["archetype"] or "-",
        contribution_margin=row["contribution_margin"] or 0.3,
        merchant_ceiling_paise=row["amount_ceiling_paise"] or 10_000_000,
    )
    cls = Classification(
        canonical_class=FailureClass(row["canonical_class"]),
        hard_decline=bool(row["hard_decline"]),
        source=ClassSource(row["source"]),
        confidence=row["confidence"],
        evidence=row["evidence"],
        model_version=row["model_version"] or "",
    )
    return decision, ctx, cls


SQL = """
SELECT d.*, a.order_id, a.customer_id, a.merchant_id, a.instrument_token, a.rail,
       a.psp, a.psp_code, a.psp_message, a.amount_paise, a.is_recurring,
       a.attempted_at,
       f.canonical_class, f.hard_decline, f.source, f.confidence, f.evidence,
       f.model_version,
       c.prior_success_count AS prior_successes, c.prior_failure_count AS prior_failures,
       c.distress_score, c.preferred_language, c.tz_offset_minutes,
       c.inflow_day_of_month, c.inflow_confidence,
       m.archetype, m.contribution_margin, m.amount_ceiling_paise
FROM recovery_decisions d
JOIN payment_attempts a ON a.attempt_id = d.attempt_id
JOIN failure_classifications f ON f.attempt_id = d.attempt_id
JOIN customers c ON c.customer_id = a.customer_id
JOIN merchants m ON m.merchant_id = a.merchant_id
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/demo.db")
    ap.add_argument("--out", default="data/demo_traces.txt")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row

    picks: dict[str, sqlite3.Row] = {}
    # One per class, biggest EV first, so each trace is worth looking at.
    for row in conn.execute(SQL + " ORDER BY d.ev_paise DESC"):
        picks.setdefault(row["canonical_class"], row)
    # Plus the cases the pitch turns on.
    for label, where in (
        ("*STOP wins", "d.chosen_action = 'STOP' ORDER BY a.amount_paise DESC"),
        (
            "*gate override",
            "d.chosen_action != d.intended_action AND d.exploration = 0 ORDER BY d.ev_paise DESC",
        ),
        ("*hard decline", "f.hard_decline = 1 ORDER BY a.amount_paise DESC"),
        ("*high value", "1=1 ORDER BY a.amount_paise DESC"),
    ):
        r = conn.execute(SQL + f" WHERE {where} LIMIT 1").fetchone()
        if r is not None:
            picks[label] = r

    out = [
        "RecoverAI — pre-generated decision traces",
        "=" * 96,
        "Offline fallback for the demo: never debug live (plan.md §25).",
        f"Source: {args.db}. Regenerate with `uv run python -m scripts.export_traces`.",
        "",
        "⚠️  Calibrated simulation. No real money moved.",
        "",
    ]
    for label, row in picks.items():
        decision, ctx, cls = _rehydrate(row)
        out.append(f"\n### {label}\n")
        out.append(render_trace(decision, ctx, cls))

    Path(args.out).write_text("\n".join(out) + "\n")
    print(f"wrote {args.out} — {len(picks)} traces")
    for label in picks:
        print(f"  · {label}")
    conn.close()


if __name__ == "__main__":
    main()
