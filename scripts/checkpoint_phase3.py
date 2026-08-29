"""Phase 3 checkpoint (plan.md §19): end-to-end decisions with full EV traces.

No execution yet — this proves the decision core alone: normalise, build
features, score all nine actions, apply the gate, pick by expected value, and
log the propensity of the choice.
"""

from __future__ import annotations

import collections

from agent.decide import DecisionEngine
from agent.ev import CostModel
from agent.features import FeatureStore
from agent.model import BetaBinomialModel
from agent.normalizer import Normalizer, persist_classification
from agent.policy_gate import PolicyGate
from runtime.config import load_config
from runtime.db import init_db
from runtime.money import fmt_inr, fmt_inr_compact
from runtime.rng import STREAM_AGENT, substream
from runtime.trace import render_trace
from sim.generator import generate_world, write_world
from taxonomy.canonical import Action, Arm, FailureClass


def main(seed: int = 20260828) -> None:
    cfg = load_config()
    world = generate_world(cfg, seed)
    conn = init_db("data/phase3.db", reset=True)
    write_world(conn, world)

    norm = Normalizer(confidence_threshold=cfg["llm"]["confidence_threshold"])
    store = FeatureStore(conn).load()
    store.fit_segment_priors()
    engine = DecisionEngine(
        BetaBinomialModel(
            prior_strength=cfg["model"]["prior_strength"],
            class_prior_strength=cfg["model"]["class_prior_strength"],
            credible_mass=cfg["model"]["credible_mass"],
        ),
        PolicyGate(),
        CostModel.from_config(cfg),
        cfg,
        substream(seed, STREAM_AGENT),
    )

    rows = {
        r["attempt_id"]: dict(r)
        for r in conn.execute("SELECT * FROM payment_attempts WHERE status='failed'")
    }
    chosen = collections.Counter()
    intended_vs_chosen = collections.Counter()
    by_class = collections.defaultdict(collections.Counter)
    overrides, explores, traces = 0, 0, {}
    forgone_paise = 0

    for a in world.failures():
        row = rows[a.attempt_id]
        cls = norm.classify(row["psp"], row["rail"], row["psp_code"], row["psp_message"])
        persist_classification(conn, a.attempt_id, cls)
        if cls.canonical_class is FailureClass.INSUFFICIENT_FUNDS:
            store.note_nsf(row["customer_id"], row["attempted_at"])
        ctx = store.build(row, cls, now=row["attempted_at"] + 60)
        if world.customers[a.customer_id].arm is Arm.HOLDOUT:
            continue  # holdout gets no intervention
        d = engine.decide(ctx)
        chosen[d.chosen_action.value] += 1
        by_class[cls.canonical_class.value][d.chosen_action.value] += 1
        if d.intended_action != d.chosen_action and not d.exploration:
            overrides += 1
            intended_vs_chosen[(d.intended_action.value, d.chosen_action.value)] += 1
            ev_intended = next(c.ev_paise for c in d.candidates if c.action == d.intended_action)
            forgone_paise += max(0, ev_intended - d.ev_paise)
        explores += int(d.exploration)
        key = (cls.canonical_class.value, d.chosen_action.value)
        if key not in traces:
            traces[key] = (d, ctx, cls)

    total = sum(chosen.values())
    print("=" * 96)
    print(f"PHASE 3 CHECKPOINT — decision core   seed={seed}   decisions={total:,}")
    print("=" * 96)
    print("\nchosen action distribution:")
    for act, n in chosen.most_common():
        print(f"  {act:<24}{n:>6,}  {n / total:>6.1%}")
    print(f"\npolicy overrode the model on {overrides:,} decisions ({overrides / total:.1%})")
    print(f"  EV forgone to safety (the 'safety tax'): {fmt_inr_compact(forgone_paise)}")
    print(f"  exploration fired on {explores:,} decisions ({explores / total:.1%})")
    print("\n  most common overrides (model wanted → policy allowed):")
    for (want, got), n in intended_vs_chosen.most_common(5):
        print(f"    {want:<22} → {got:<22} {n:>5,}")

    print("\naction chosen by failure class:")
    for cls_name in sorted(by_class, key=lambda k: -sum(by_class[k].values())):
        top = by_class[cls_name].most_common(3)
        n = sum(by_class[cls_name].values())
        print(f"  {cls_name:<22}{n:>6,}  " + "  ".join(f"{a} {c / n:.0%}" for a, c in top))

    print("\n" + "=" * 96)
    print("DECISION TRACES")
    print("=" * 96)
    wanted = [
        (FailureClass.TRANSIENT_TIMEOUT.value, Action.RETRY_NOW.value),
        (FailureClass.ISSUER_DECLINE_HARD.value, Action.SWITCH_METHOD_PROMPT.value),
        (FailureClass.INSUFFICIENT_FUNDS.value, Action.RETRY_ON_INFLOW.value),
    ]
    shown = 0
    for key in wanted:
        if key in traces and shown < 3:
            d, ctx, cls = traces[key]
            print("\n" + render_trace(d, ctx, cls))
            shown += 1
    for key, (d, ctx, cls) in traces.items():
        if shown >= 3:
            break
        if key not in wanted:
            print("\n" + render_trace(d, ctx, cls))
            shown += 1
    conn.close()


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20260828)
