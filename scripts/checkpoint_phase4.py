"""Phase 4 checkpoint (plan.md §19).

Two things must be true:
  1. a multi-day recovery campaign replays in seconds on virtual time, and
  2. the posteriors visibly MOVE — the agent is learning, not just deciding.
"""

from __future__ import annotations

import collections

from agent.model import PRIOR_BOOK, brier, ece, log_loss
from eval.baselines import build_factory
from runtime.config import load_config
from runtime.money import fmt_inr_compact
from runtime.run import run_policy
from taxonomy.canonical import Action, Arm, FailureClass


def main(seed: int = 20260828) -> None:
    cfg = load_config()
    result, conn = run_policy(build_factory("B3"), seed, "data/phase4.db", cfg)

    print("=" * 92)
    print(f"PHASE 4 CHECKPOINT — campaign replay   seed={seed}   policy={result.policy_name}")
    print("=" * 92)
    horizon = cfg["simulation"]["horizon_days"]
    print(f"  {horizon}-day campaign, {result.n_failures:,} failure chains")
    print(f"  decisions {result.n_decisions:,} · executions {result.n_executions:,}")
    print(f"  REPLAYED IN {result.wall_seconds:.2f} s of wall clock")
    jobs = conn.execute(
        "SELECT kind, state, COUNT(*) n FROM scheduler_jobs GROUP BY kind, state"
    ).fetchall()
    print("\n  scheduler jobs:")
    for r in jobs:
        print(f"    {r['kind']:<10}{r['state']:<10}{r['n']:>8,}")
    stuck = conn.execute("SELECT COUNT(*) n FROM scheduler_jobs WHERE state='leased'").fetchone()[
        "n"
    ]
    print(f"    leases left dangling: {stuck}  (must be 0)")

    lr = result.learner
    print("\n  LEARNING (censoring handled — pending is not failure):")
    for k, v in lr.counts.items():
        print(f"    {k:<20}{v:>8,}")
    print(f"    censoring rate       {lr.censoring_rate:>8.1%}")

    probs = [p for p, _ in lr.calibration]
    outs = [o for _, o in lr.calibration]
    print(f"\n  calibration on {len(probs):,} determined decisions:")
    print(f"    ECE      {ece(probs, outs):.4f}")
    print(f"    Brier    {brier(probs, outs):.4f}")
    print(f"    log-loss {log_loss(probs, outs):.4f}")

    print("\n  POSTERIORS MOVED (prior -> learned, class x action):")
    print(f"    {'class':<22}{'action':<22}{'prior':>8}{'learned':>9}{'n':>7}{'CI width':>10}")
    model = lr.model
    shown = 0
    interesting = [
        (FailureClass.TRANSIENT_TIMEOUT, Action.RETRY_NOW),
        (FailureClass.INSUFFICIENT_FUNDS, Action.RETRY_ON_INFLOW),
        (FailureClass.INSUFFICIENT_FUNDS, Action.RETRY_NOW),
        (FailureClass.AUTH_NOT_COMPLETED, Action.SEND_PAYMENT_LINK),
        (FailureClass.USER_ABANDONED, Action.SEND_PAYMENT_LINK),
        (FailureClass.TECHNICAL_ERROR, Action.RETRY_SCHEDULED),
        (FailureClass.INSTRUMENT_EXPIRED, Action.REFRESH_INSTRUMENT),
        (FailureClass.MANDATE_ISSUE, Action.REFRESH_INSTRUMENT),
        (FailureClass.ISSUER_DECLINE_SOFT, Action.SWITCH_METHOD_PROMPT),
        (FailureClass.RISK_BLOCK, Action.ESCALATE_HUMAN),
    ]
    for cls, act in interesting:
        s, f = model.counts.get(model._k_class_action(cls, act), (0.0, 0.0))
        if s + f == 0:
            continue
        est = model.estimate(cls, act, "b1", "-")
        prior = PRIOR_BOOK.get((cls, act), 0.30)
        print(
            f"    {cls.value:<22}{act.value:<22}{prior:>8.2f}{est.p:>9.3f}"
            f"{int(s + f):>7}{est.ci_width:>10.3f}"
        )
        shown += 1
    print(f"    ({shown} buckets with observations)")

    rec = conn.execute(
        "SELECT arm, COUNT(*) n, SUM(recovered) r, SUM(amount_paise) amt, "
        "SUM(recovered_paise) rec FROM chain_outcomes GROUP BY arm"
    ).fetchall()
    print("\n  RECOVERY BY ARM (the reason a holdout exists):")
    print(
        f"    {'arm':<12}{'chains':>8}{'recovered':>11}{'rate':>8}{'stranded':>11}{'recovered ₹':>13}"
    )
    rates = {}
    for r in rec:
        rate = r["r"] / r["n"]
        rates[r["arm"]] = rate
        print(
            f"    {r['arm']:<12}{r['n']:>8,}{r['r']:>11,}{rate:>8.1%}"
            f"{fmt_inr_compact(r['amt']):>11}{fmt_inr_compact(r['rec']):>13}"
        )
    if len(rates) == 2:
        lift = rates[Arm.TREATMENT.value] - rates[Arm.HOLDOUT.value]
        print(f"\n    gross recovery rate (treatment)  {rates[Arm.TREATMENT.value]:.1%}")
        print(f"    organic recovery rate (holdout)  {rates[Arm.HOLDOUT.value]:.1%}")
        print(f"    ➜  INCREMENTAL lift              {lift:+.1%}  ← the only honest headline")

    acts = collections.Counter(
        r["action"] for r in conn.execute("SELECT action FROM recovery_executions")
    )
    print("\n  executed actions:")
    for a, n in acts.most_common():
        print(f"    {a:<24}{n:>7,}")

    viol = conn.execute(
        "SELECT COUNT(*) n FROM recovery_executions e "
        "JOIN recovery_decisions d ON d.decision_id = e.decision_id "
        "JOIN failure_classifications f ON f.attempt_id = d.attempt_id "
        "WHERE f.hard_decline = 1 AND e.action LIKE 'RETRY%'"
    ).fetchone()["n"]
    print(f"\n  ⚠️  hard-decline retry violations: {viol}   (must be 0)")
    conn.close()


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20260828)
