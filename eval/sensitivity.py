"""Attribution-window sensitivity (plan.md §21.7, §23 Q3).

The 7-day attribution window is a MODELLING CHOICE, not a fact, and it is load
bearing in a specific and interesting way: `RETRY_ON_INFLOW` waits for the
customer's own payday, and for roughly half of customers payday falls outside
seven days. The window therefore does not merely change the measured number —
it changes which action is *available* to a value-maximising policy.

That is worth measuring rather than asserting, and it answers the obvious
question ("why is your best NSF action barely used?") with a chart instead of
an excuse.

    uv run python -m eval.sensitivity --seeds 5
"""

from __future__ import annotations

import argparse
import collections
import multiprocessing as mp
import shutil
import tempfile
from pathlib import Path

import numpy as np

from eval.baselines import build_factory
from eval.metrics import compute_lift, mean_ci
from runtime.config import load_config
from runtime.money import fmt_inr_compact
from runtime.run import run_policy
from sim.generator import generate_world

WINDOWS = (3, 7, 14, 21)


def _one(args) -> dict:
    seed, window = args
    cfg = load_config()
    cfg["experiment"]["attribution_window_days"] = window
    world = generate_world(cfg, seed)
    tmp = tempfile.mkdtemp(prefix=f"sens_{seed}_{window}_")
    try:
        db = str(Path(tmp) / "s.db")
        result, conn = run_policy(build_factory("B3"), seed, db, cfg, world=world)
        rows = [dict(r) for r in conn.execute("SELECT * FROM chain_outcomes")]
        lift = compute_lift(rows, "ALL", 500, rng=np.random.default_rng(seed))
        nsf = compute_lift(
            [r for r in rows if r["canonical_class"] == "INSUFFICIENT_FUNDS"],
            "NSF",
            500,
            rng=np.random.default_rng(seed),
        )
        acts = collections.Counter(
            r["action"]
            for r in conn.execute(
                "SELECT action FROM recovery_executions WHERE result!='suppressed'"
            )
        )
        total_acts = max(1, sum(acts.values()))
        out = {
            "seed": seed,
            "window": window,
            "lift": lift.lift,
            "incremental_paise": lift.incremental_paise,
            "nsf_lift": nsf.lift,
            "rate_treatment": lift.rate_treatment,
            "rate_holdout": lift.rate_holdout,
            "inflow_share": acts.get("RETRY_ON_INFLOW", 0) / total_acts,
            "n_inflow": acts.get("RETRY_ON_INFLOW", 0),
        }
        conn.close()
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="data/sensitivity.md")
    args = ap.parse_args()

    cfg = load_config()
    base = int(cfg["experiment"]["default_seed"])
    tasks = [(base + i, w) for w in WINDOWS for i in range(args.seeds)]
    with mp.Pool(max(1, (mp.cpu_count() or 2) - 2)) as pool:
        rows = pool.map(_one, tasks)

    by_w: dict[int, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_w[r["window"]].append(r)

    lines = [
        "# Attribution-window sensitivity",
        "",
        "The attribution window is a modelling choice (plan.md §21.7). It is load",
        "bearing here because `RETRY_ON_INFLOW` waits for the customer's own",
        "payday: shorten the window and that action stops being *available* to a",
        "value-maximising policy, because value it cannot be credited for is not",
        "value. Lengthening the window raises measured recovery but muddies",
        "attribution — more of what it counts would have happened anyway.",
        "",
        f"Seeds per window: {args.seeds}. Headline results use **7 days**.",
        "",
        "| window | incremental lift | NSF lift | organic (holdout) | RETRY_ON_INFLOW share | incremental ₹ |",
        "|---|---|---|---|---|---|",
    ]
    for w in WINDOWS:
        rs = by_w[w]
        lift = mean_ci([r["lift"] for r in rs])
        nsf = mean_ci([r["nsf_lift"] for r in rs])
        org = mean_ci([r["rate_holdout"] for r in rs])
        share = mean_ci([r["inflow_share"] for r in rs])
        incr = mean_ci([float(r["incremental_paise"]) for r in rs])
        mark = "  ← headline" if w == 7 else ""
        lines.append(
            f"| **{w}d**{mark} | {lift[0]:+.1%} [{lift[1]:+.1%}, {lift[2]:+.1%}] | "
            f"{nsf[0]:+.1%} | {org[0]:.1%} | {share[0]:.1%} | "
            f"{fmt_inr_compact(int(incr[0]))} |"
        )
    lines += [
        "",
        "## Reading this",
        "",
        "- **Organic recovery rises with the window**, which is the attribution",
        "  problem in one line: a longer window credits the policy with more",
        "  customers who were always going to pay. The holdout column is the",
        "  measure of exactly that, and it is why the headline is a difference.",
        "- **`RETRY_ON_INFLOW` usage tracks the window**, because a payday",
        "  outside the window is worth nothing to a policy that maximises",
        "  credited value. Its low share at 7 days is a property of the",
        "  measurement choice, not a defect in the policy.",
        "- We report **7 days** as the headline because it is the more",
        "  conservative attribution claim, and publish this table so the choice",
        "  is visible rather than buried.",
        "",
    ]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
