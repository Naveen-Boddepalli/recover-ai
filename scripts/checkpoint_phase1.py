"""Phase 1 checkpoint (plan.md §19).

Proves the world is real before any agent exists: ~10k attempts with a
defensible failure mix, and a NON-ZERO organic recovery rate. That second
number is the one that matters — without organic recovery the holdout arm
recovers ₹0 and every lift figure downstream is fake.
"""

from __future__ import annotations

import collections

import numpy as np

from runtime.config import load_config
from runtime.db import init_db
from runtime.money import fmt_inr_compact
from runtime.rng import STREAM_WORLD, substream
from sim.clock import DAY
from sim.executor import SimulatedPSP
from sim.generator import generate_world, write_world
from sim.oracle import OutageSchedule
from taxonomy.canonical import Arm, Rail


def main(seed: int = 20260828, db_path: str = "data/phase1.db") -> None:
    cfg = load_config()
    window = int(cfg["experiment"]["attribution_window_days"])
    world = generate_world(cfg, seed)

    conn = init_db(db_path, reset=True)
    write_world(conn, world)

    psp = SimulatedPSP(
        conn,
        world.hidden,
        world.outages or OutageSchedule(),
        substream(seed, STREAM_WORLD + 11),
        cfg["action_cost_paise"],
        window,
    )

    failures = world.failures()
    chains = []
    for a in failures:
        chains.append(
            psp.open_chain(
                root_attempt_id=a.attempt_id,
                order_id=a.order_id,
                customer_id=a.customer_id,
                merchant_id=a.merchant_id,
                instrument_token=a.instrument_token,
                rail=Rail(a.rail),
                psp=a.psp,
                amount_paise=a.amount_paise,
                true_class=a.true_class,
                arm=world.customers[a.customer_id].arm,
                failed_at=a.attempted_at,
            )
        )

    failed_paise = sum(c.amount_paise for c in chains)
    # Only self-recoveries that land INSIDE the attribution window count. The
    # draw itself is window-independent (see sim/oracle.py AMENDMENT LOG); the
    # window decides what is credited, not what happens.
    horizon = window * DAY
    organic = [
        c
        for c in chains
        if c.organic_recovery_at is not None and c.organic_recovery_at <= c.failed_at + horizon
    ]
    organic_paise = sum(c.amount_paise for c in organic)

    print("=" * 74)
    print(f"PHASE 1 CHECKPOINT   seed={seed}   attribution window={window}d")
    print("=" * 74)
    print(f"attempts             {len(world.attempts):>8,}")
    print(f"failures             {len(failures):>8,}   ({len(failures) / len(world.attempts):.1%})")
    print(f"stranded value       {fmt_inr_compact(failed_paise):>8}")
    print(f"customers            {len(world.customers):>8,}")
    n_hold = sum(1 for c in world.customers.values() if c.arm is Arm.HOLDOUT)
    print(f"holdout customers    {n_hold:>8,}   ({n_hold / len(world.customers):.1%})")
    outage_windows = sum(len(v) for v in (world.outages.windows if world.outages else {}).values())
    print(f"PSP outage windows   {outage_windows:>8,}")

    print("\nB0 — NO INTERVENTION (organic recovery). This is what a naive")
    print("     'recovery rate' silently takes credit for.")
    print(
        f"  chains self-recovering  {len(organic):>6,} / {len(chains):,}"
        f"   = {len(organic) / len(chains):.1%}"
    )
    print(
        f"  value self-recovering   {fmt_inr_compact(organic_paise):>6}"
        f"   = {organic_paise / failed_paise:.1%} of stranded value"
    )

    print("\n  by failure class:")
    by_cls: dict[str, list] = collections.defaultdict(list)
    for c in chains:
        by_cls[c.true_class.value].append(c)
    print(f"    {'class':<22}{'chains':>8}{'stranded':>12}{'organic':>10}{'organic ₹':>12}")
    for cls, rows in sorted(by_cls.items(), key=lambda kv: -len(kv[1])):
        rec = [
            r
            for r in rows
            if r.organic_recovery_at is not None and r.organic_recovery_at <= r.failed_at + horizon
        ]
        val = sum(r.amount_paise for r in rows)
        rval = sum(r.amount_paise for r in rec)
        print(
            f"    {cls:<22}{len(rows):>8,}{fmt_inr_compact(val):>12}"
            f"{len(rec) / len(rows):>9.1%}{fmt_inr_compact(rval):>12}"
        )

    lat = np.array([(c.organic_recovery_at - c.failed_at) / DAY for c in organic])
    print(
        f"\n  organic time-to-recovery: median {np.median(lat):.1f}d  "
        f"p90 {np.percentile(lat, 90):.1f}d  max {lat.max():.1f}d"
    )
    print("\n  ✅ B0 > 0 — the holdout arm has something to measure.")
    conn.close()


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20260828)
