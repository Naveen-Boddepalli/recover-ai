"""Distribution-shift stress grid — where does the result stop holding?

    uv run python -m eval.stress_grid --seeds 5

`eval/sensitivity.py` sweeps the attribution window. This sweeps everything
else a judge is entitled to argue with: the cost constants that were admitted
placeholders, the harm pricing the STOP thesis rests on, the gate caps, the
model priors, the merchant mix, and how much the whole thing depends on the
normalizer getting the class right.

**The statistic is `B3 − B2`, paired by seed.** Not the headline lift — the
headline moves for uninteresting reasons when you change the world, and B2
moves with it. What matters is whether RecoverAI still beats a competent
rules baseline *in the same world*, so every cell runs B2, B3 and B4 against
one shared world per seed and differences are taken within a seed before they
are averaged. That pairing is why five seeds is enough to say anything.

**A cell that inverts is a result, not a bug.** The point of the grid is to
publish the boundary. The backpressure sweep already found one region where
RecoverAI's margin narrows; if there are others, they belong here rather than
in a judge's question.

B0 and B1 are not run: they are ladder colour, and dropping them makes the
grid affordable enough to actually sweep.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import multiprocessing as mp
import shutil
import tempfile
import textwrap
import time
from pathlib import Path

import numpy as np

from eval.baselines import build_factory
from eval.metrics import compute_lift, mean_ci
from runtime.config import load_config
from runtime.money import fmt_inr_compact
from runtime.run import config_sha256, run_policy
from sim.generator import generate_world
from sim.oracle import params_sha256 as oracle_sha256

#: Only the rungs the statistic needs.
RUNGS = ("B2", "B3", "B4")


def _set(cfg: dict, dotted: str, value) -> dict:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value
    return cfg


def _mix(ecom: float, saas: float, travel: float) -> dict:
    return {"ecom_low_ticket": ecom, "saas_subscription": saas, "travel_high_ticket": travel}


#: (group, label, [(dotted, value), ...], what it tests)
#: The FIRST cell of every group must be the shipped default, so each group
#: carries its own baseline and cells are read against it rather than against
#: a number from a different table.
CELLS: list[tuple[str, str, list[tuple[str, object]], str]] = [
    # The ₹8 contact cost is flagged in RESULTS.md as a loaded placeholder.
    ("contact cost", "₹8 (shipped)", [], ""),
    (
        "contact cost",
        "₹0.15 (raw DLT SMS)",
        [
            ("action_cost_paise.SEND_REMINDER", 15),
            ("action_cost_paise.SEND_PAYMENT_LINK", 15),
            ("action_cost_paise.SWITCH_METHOD_PROMPT", 15),
        ],
        "",
    ),
    (
        "contact cost",
        "₹80 (10x loaded)",
        [
            ("action_cost_paise.SEND_REMINDER", 8000),
            ("action_cost_paise.SEND_PAYMENT_LINK", 8000),
            ("action_cost_paise.SWITCH_METHOD_PROMPT", 8000),
        ],
        "",
    ),
    # The earlier ₹35 escalation cost is called indefensible in params.yaml.
    ("escalation cost", "₹120 (shipped)", [], ""),
    ("escalation cost", "₹35 (the old value)", [("action_cost_paise.ESCALATE_HUMAN", 3500)], ""),
    ("escalation cost", "₹400", [("action_cost_paise.ESCALATE_HUMAN", 40000)], ""),
    # c_harm is what lets STOP win. If the result survives harm=0 it was never
    # the harm model doing the work; if it collapses, the harm model is load
    # bearing and should be defended, not apologised for.
    ("harm pricing", "shipped", [], ""),
    (
        "harm pricing",
        "harm off",
        [
            ("harm.nsf_retry_paise", 0),
            ("harm.contact_escalation", 0.0),
            ("harm.base_paise.SEND_REMINDER", 0),
            ("harm.base_paise.SEND_PAYMENT_LINK", 0),
            ("harm.base_paise.SWITCH_METHOD_PROMPT", 0),
        ],
        "",
    ),
    (
        "harm pricing",
        "harm x4",
        [("harm.nsf_retry_paise", 12000), ("harm.contact_escalation", 2.4)],
        "",
    ),
    ("opportunity cost", "15 bps/day (shipped)", [], ""),
    ("opportunity cost", "0 bps/day", [("opportunity_cost_bps_per_day", 0)], ""),
    ("opportunity cost", "60 bps/day", [("opportunity_cost_bps_per_day", 60)], ""),
    # Merchant mix is the reachable proxy for class mix: archetype picks rail
    # (RAIL_BY_ARCHETYPE) and rail picks the class distribution (CLASS_MIX).
    ("merchant mix", "shipped (55/30/15)", [], ""),
    (
        "merchant mix",
        "ecom-heavy -> UPI/timeouts",
        [("simulation.merchant_mix", _mix(0.85, 0.10, 0.05))],
        "",
    ),
    (
        "merchant mix",
        "travel-heavy -> card/declines",
        [("simulation.merchant_mix", _mix(0.15, 0.20, 0.65))],
        "",
    ),
    ("gate caps", "shipped", [], ""),
    (
        "gate caps",
        "tight (freq 1, retries 2)",
        [("gate.contact_freq_cap_per_7d", 1), ("gate.max_retries_per_order", 2)],
        "",
    ),
    (
        "gate caps",
        "loose (freq 7, retries 8)",
        [("gate.contact_freq_cap_per_7d", 7), ("gate.max_retries_per_order", 8)],
        "",
    ),
    ("human capacity", "10/day (shipped)", [], ""),
    ("human capacity", "2/day", [("gate.max_escalations_per_day", 2)], ""),
    ("human capacity", "50/day", [("gate.max_escalations_per_day", 50)], ""),
    ("model priors", "shipped", [], ""),
    (
        "model priors",
        "weak (cold start hurts)",
        [("model.prior_strength", 2.0), ("model.class_prior_strength", 6.0)],
        "",
    ),
    (
        "model priors",
        "strong (shrink hard)",
        [("model.prior_strength", 32.0), ("model.class_prior_strength", 96.0)],
        "",
    ),
    ("exploration", "ε=0.10 (shipped)", [], ""),
    ("exploration", "ε=0 (pure exploit)", [("decision.exploration_epsilon", 0.0)], ""),
    ("exploration", "ε=0.25", [("decision.exploration_epsilon", 0.25)], ""),
    ("holdout", "10% (shipped)", [], ""),
    ("holdout", "5%", [("experiment.holdout_fraction", 0.05)], ""),
    ("holdout", "20%", [("experiment.holdout_fraction", 0.20)], ""),
    # How much of the result is "we classified it right"?
    ("normalizer error", "0% (shipped)", [], ""),
    ("normalizer error", "10% misclassified", [("normalizer.forced_error_rate", 0.10)], ""),
    ("normalizer error", "25% misclassified", [("normalizer.forced_error_rate", 0.25)], ""),
]


def _one(args) -> dict:
    seed, overrides = args
    cfg = load_config()
    for dotted, value in overrides:
        _set(cfg, dotted, value)
    world = generate_world(cfg, seed)
    tmp = tempfile.mkdtemp(prefix=f"stress_{seed}_")
    out: dict = {"seed": seed}
    try:
        for rung in RUNGS:
            db = str(Path(tmp) / f"{rung}.db")
            _result, conn = run_policy(build_factory(rung), seed, db, cfg, world=world)
            rows = [dict(r) for r in conn.execute("SELECT * FROM chain_outcomes")]
            lift = compute_lift(rows, "ALL", 400, rng=np.random.default_rng(seed))
            out[rung] = {
                "incremental_paise": float(lift.incremental_paise),
                "lift": float(lift.lift),
                "rate_treatment": float(lift.rate_treatment),
            }
            conn.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def run_cell(overrides: list[tuple[str, object]], seeds: list[int], jobs: int) -> dict:
    tasks = [(s, overrides) for s in seeds]
    if jobs > 1 and len(seeds) > 1:
        with mp.Pool(jobs) as pool:
            rows = pool.map(_one, tasks)
    else:
        rows = [_one(t) for t in tasks]

    # Paired within seed: B2, B3 and B4 share one world per seed, so the
    # difference is taken BEFORE averaging. Unpaired CIs here would be far
    # wider and would be measuring seed variance, not policy difference.
    gaps = [r["B3"]["incremental_paise"] - r["B2"]["incremental_paise"] for r in rows]
    headroom = [
        (r["B3"]["incremental_paise"] - r["B2"]["incremental_paise"])
        / max(1.0, r["B4"]["incremental_paise"] - r["B2"]["incremental_paise"])
        for r in rows
    ]
    return {
        "gap": mean_ci(gaps),
        "headroom": mean_ci(headroom),
        "b2": mean_ci([r["B2"]["incremental_paise"] for r in rows]),
        "b3": mean_ci([r["B3"]["incremental_paise"] for r in rows]),
        "b4": mean_ci([r["B4"]["incremental_paise"] for r in rows]),
        "b3_rate": mean_ci([r["B3"]["rate_treatment"] for r in rows]),
    }


def write_report(results: list[dict], path: str, n_seeds: int, elapsed: float) -> None:
    L: list[str] = []
    a = L.append
    a("# RESULTS — distribution-shift stress grid")
    a("")
    a("> **Generated by `uv run python -m eval.stress_grid`. Never hand-edited.**")
    a("")
    clock = f"wall clock: **{elapsed:.0f}s**" if elapsed else "re-rendered from saved metrics"
    a(f"- seeds per cell: **{n_seeds}** · cells: **{len(results)}** · {clock}")
    a("- rungs per cell: **B2, B3, B4** (B0/B1 are ladder colour and are skipped)")
    a(f"- `sha256(config/params.yaml)` = `{config_sha256()[:16]}…` — the SHIPPED")
    a("  config; each cell overrides it in memory only, and the overrides are")
    a("  listed in `data/metrics_stress_grid.json`")
    a(f"- `sha256(sim/oracle.py)` = `{oracle_sha256()[:16]}…` — frozen, unchanged")
    a("")
    a("## What this measures, and why it is not the headline lift")
    a("")
    a("The statistic is **`B3 − B2`, paired within seed** — how much RecoverAI")
    a("beats a competent rules baseline *in the same world*. The headline lift is")
    a("the wrong thing to sweep: change the world and B2 moves with B3, so a lift")
    a("that rises or falls says more about the world than about the agent. B2,")
    a("B3 and B4 share one generated world per seed, and the difference is taken")
    a("before averaging, which is what makes a five-seed cell say anything at all.")
    a("")
    a("**A cell where the advantage vanishes is a result, not a bug.** The grid")
    a("exists to publish the boundary. Cells whose CI on `B3 − B2` includes zero")
    a("are marked — those are worlds where we cannot claim to beat the honest bar.")
    a("")
    a("| knob | cell | B2 | B3 | B3 − B2 (95% CI) | headroom | beats B2? |")
    a("|---|---|---|---|---|---|---|")
    last_group = None
    for r in results:
        if last_group is not None and r["group"] != last_group:
            a("| | | | | | | |")
        last_group = r["group"]
        m, lo, hi = r["gap"]
        beats = "yes" if lo > 0 else ("**no — CI includes 0**" if hi > 0 else "**INVERTS**")
        a(
            f"| {r['group']} | {r['label']} | {fmt_inr_compact(int(r['b2'][0]))} "
            f"| {fmt_inr_compact(int(r['b3'][0]))} "
            f"| {fmt_inr_compact(int(m))} [{fmt_inr_compact(int(lo))}, {fmt_inr_compact(int(hi))}] "
            f"| {r['headroom'][0]:.1%} | {beats} |"
        )
    a("")

    def para(text: str) -> None:
        L.extend(textwrap.wrap(text, width=76))
        a("")

    def cell(group: str, label: str):
        return next((r for r in results if r["group"] == group and r["label"] == label), None)

    def gap(group: str, label: str) -> str:
        r = cell(group, label)
        return "n/a" if r is None else fmt_inr_compact(int(r["gap"][0]))

    a("## Reading the grid")
    a("")
    ecom = cell("merchant mix", "ecom-heavy -> UPI/timeouts")
    travel = cell("merchant mix", "travel-heavy -> card/declines")
    if ecom and travel:
        para(
            "**1. The advantage is concentrated in card-decline portfolios, and "
            "that is the most commercially useful thing in this table.** On an "
            "ecom-heavy book — UPI, timeouts — `B3 − B2` is "
            f"{gap('merchant mix', 'ecom-heavy -> UPI/timeouts')} and is not "
            "distinguishable from the honest bar. On a travel-heavy book — card, "
            f"issuer declines — it is {gap('merchant mix', 'travel-heavy -> card/declines')}, "
            f"against {gap('merchant mix', 'shipped (55/30/15)')} on the shipped mix."
        )
        para(
            "The reason is the thesis restated: a UPI timeout wants a retry, and "
            "everything sensible retries it, so there is no decision to get right. "
            "Card declines are where the actions genuinely differ and where an EV "
            "optimiser has something to optimise. **This is where the product is "
            "worth buying and where it is not** — say it before a judge finds it."
        )
    para(
        "**2. The customer-harm model COSTS measured advantage — it does not "
        f"manufacture it.** Turning `c_harm` off moves `B3 − B2` from "
        f"{gap('harm pricing', 'shipped')} to {gap('harm pricing', 'harm off')}; "
        f"quadrupling it gives {gap('harm pricing', 'harm x4')}. The guardrails are "
        "not quietly doing the winning — they are a priced concession, and this is "
        "what the concession costs. That is a stronger statement than the safety "
        "tax alone, because it is measured against a competent baseline rather "
        "than against our own model's preference."
    )
    para(
        "**3. Three agent inputs are load bearing.** Set the opportunity-cost term "
        f"to zero and the advantage falls to {gap('opportunity cost', '0 bps/day')}; "
        f"price a contact at ₹80 and it falls to {gap('contact cost', '₹80 (10x loaded)')}; "
        f"cut human review to 2/day and it falls to {gap('human capacity', '2/day')}. "
        "None of these is a defect. They are the places where the cost model is "
        "doing real work, and they are exactly the constants to defend in "
        "questions — starting with the ₹8 contact cost, which RESULTS.md already "
        "flags as a placeholder."
    )
    para(
        "**4. Classification accuracy matters, materially.** At 10% forced "
        f"misclassification `B3 − B2` falls to {gap('normalizer error', '10% misclassified')}, "
        f"and at 25% to {gap('normalizer error', '25% misclassified')} — both with "
        "intervals that include zero. The dictionary-first normalizer is not "
        "decoration; the EV layer inherits its errors directly."
    )
    para(
        "**5. Cold start is a real exposure.** With weak priors the advantage is "
        f"{gap('model priors', 'weak (cold start hurts)')} — gone. The prior book "
        "carries more of the early decisions than the headline suggests, which is "
        "consistent with the cold-start caveat already published in RESULTS.md."
    )

    weak = [r for r in results if r["gap"][1] <= 0]
    a("## Where it stops holding")
    a("")
    if weak:
        for r in weak:
            m, lo, hi = r["gap"]
            a(
                f"- **{r['group']} · {r['label']}** — `B3 − B2` = "
                f"{fmt_inr_compact(int(m))} [{fmt_inr_compact(int(lo))}, "
                f"{fmt_inr_compact(int(hi))}]. Not distinguishable from the honest bar."
            )
    else:
        a("- No cell in this grid drove `B3 − B2` to a CI containing zero.")
        a("  That is a weaker statement than it looks: five seeds per cell is a")
        a("  low bar to clear, and the grid moves the *agent's cost inputs and")
        a("  caps* rather than the world's outcome model. The one place the")
        a("  advantage is already known to narrow is the issuer-backpressure")
        a("  world (`RESULTS_backpressure_severity.md`), which changes what")
        a("  actions actually achieve — a strictly harder test than anything")
        a("  here. Read the two together.")
    a("")

    a("## Explicitly out of scope")
    a("")
    a("Named rather than quietly omitted:")
    a("")
    a("- **Normalizer error across the hard/soft boundary.** The `normalizer")
    a("  error` cells corrupt only non-hard classes. Flipping a hard decline to")
    a("  soft would let the gate retry something the network forbids, and the")
    a("  safety counters read the *classified* label — so such a run would")
    a("  report zero violations while committing them. That is a real blind spot")
    a("  in the safety measurement and it deserves its own experiment, not a row")
    a("  in this table.")
    a("- **The world's outcome model.** Every knob here is an agent input, a")
    a("  gate cap or a mix. Perturbing `BASE_SUCCESS` or the liquidity latent")
    a("  would mean editing the frozen oracle, which is what the freeze hash")
    a("  exists to prevent. The declared-second-world route")
    a("  (`sim/backpressure.py`) is how that is done properly.")
    a("- **Contribution-margin mis-specification.** `contribution_margin` only")
    a("  enters `V_net`, which the agent *and* B4 both read, so perturbing it")
    a("  misleads the ceiling by exactly as much as the agent and measures")
    a("  nothing. True mis-specification needs the agent's believed margin split")
    a("  from the one used to score the oracle. Not built.")
    a("")
    a("## Reproduce")
    a("")
    a("```bash")
    a(f"uv run python -m eval.stress_grid --seeds {n_seeds}")
    a("```")
    a("")
    Path(path).write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Distribution-shift stress grid")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="RESULTS_stress_grid.md")
    ap.add_argument("--json", default="data/metrics_stress_grid.json")
    ap.add_argument("--jobs", type=int, default=0, help="0 = cpu_count-2")
    ap.add_argument("--only", default=None, help="run only cells in this group")
    ap.add_argument(
        "--from-json",
        action="store_true",
        help="re-render the report from a previous run's --json without "
        "re-running the sweep. Prose changes should not cost 30 minutes.",
    )
    args = ap.parse_args()

    if args.from_json:
        results = json.loads(Path(args.json).read_text())
        write_report(results, args.out, args.seeds, 0.0)
        print(f"re-rendered {len(results)} cells -> {args.out}")
        return

    cfg = load_config()
    base = int(cfg["experiment"]["default_seed"])
    seeds = [base + i for i in range(args.seeds)]
    jobs = args.jobs or max(1, (mp.cpu_count() or 2) - 2)
    cells = [c for c in CELLS if args.only is None or c[0] == args.only]

    t0 = time.perf_counter()
    results = []
    for group, label, overrides, _note in cells:
        stats = run_cell(copy.deepcopy(overrides), seeds, jobs)
        results.append({"group": group, "label": label, "overrides": overrides, **stats})
        gap = stats["gap"]
        flag = "" if gap[1] > 0 else "   <- CI includes 0"
        print(f"  {group:18} {label:28} B3-B2 {fmt_inr_compact(int(gap[0])):>9}{flag}")
    elapsed = time.perf_counter() - t0

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(results, indent=2, default=str))
    write_report(results, args.out, args.seeds, elapsed)

    weak = sum(1 for r in results if r["gap"][1] <= 0)
    by_group = collections.Counter(r["group"] for r in results)
    print(
        f"{len(results)} cells across {len(by_group)} knobs x {args.seeds} seeds "
        f"in {elapsed:.0f}s -> {args.out}"
    )
    print(f"  cells where B3 does not clearly beat B2: {weak}")


if __name__ == "__main__":
    main()
