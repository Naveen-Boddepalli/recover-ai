"""Assemble and run one policy against one seeded world (plan.md §11, §12).

Every policy on the baseline ladder goes through this function, so B0..B4 share
the same world, the same arm assignment, the same clock and the same
attribution window. Anything else would be comparing harnesses.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from agent.features import FeatureStore
from agent.learner import Learner
from agent.llm import make_provider, persist_llm_call
from agent.normalizer import Normalizer
from runtime.config import DEFAULT_CONFIG_PATH, load_config
from runtime.db import init_db
from runtime.engine import RecoveryEngine, RunResult
from runtime.rng import STREAM_AGENT, STREAM_WORLD, substream
from sim.backpressure import IssuerBackpressure
from sim.backpressure import params_sha256 as backpressure_sha256
from sim.clock import SimClock
from sim.executor import SimulatedPSP
from sim.generator import generate_world, write_world
from sim.oracle import OutageSchedule, params_sha256


def config_sha256(path=DEFAULT_CONFIG_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_policy(
    policy_factory,
    seed: int,
    db_path: str,
    cfg: dict | None = None,
    world=None,
    learn: bool = True,
    shadow: dict | None = None,
) -> tuple[RunResult, object]:
    """`policy_factory(cfg, model, cost_model, gate, rng, psp)` -> policy."""
    cfg = cfg or load_config()
    world = world or generate_world(cfg, seed)

    conn = init_db(db_path, reset=True)
    write_world(conn, world)

    clock = SimClock(world.clock.start)
    # Inert unless world.issuer_backpressure.enabled. When on, this is a
    # SECOND declared world, not an amendment to the frozen one — the oracle
    # hash below is identical either way (sim/backpressure.py).
    backpressure = IssuerBackpressure.from_config(cfg)
    psp = SimulatedPSP(
        conn,
        world.hidden,
        world.outages or OutageSchedule(),
        substream(seed, STREAM_WORLD + 11),
        cfg["action_cost_paise"],
        int(cfg["experiment"]["attribution_window_days"]),
        backpressure=backpressure,
    )
    store = FeatureStore(
        conn, attribution_window_s=int(cfg["experiment"]["attribution_window_days"]) * 86_400
    ).load()
    store.fit_segment_priors()
    # LLM_PROVIDER=mock|ollama|anthropic swaps the backend without touching any
    # business logic. The demo runs on `mock`: offline, deterministic, ₹0 — and
    # a live API call on stage is a live failure mode.
    provider = make_provider(cfg)
    norm = Normalizer(
        llm=provider,
        confidence_threshold=cfg["llm"]["confidence_threshold"],
        forced_error_rate=float(cfg.get("normalizer", {}).get("forced_error_rate", 0.0)),
        seed=seed,
    )
    rng = substream(seed, STREAM_AGENT)

    chains: dict = {}
    policy = policy_factory(cfg=cfg, rng=rng, psp=psp, store=store, conn=conn, chains=chains)
    learner = Learner(policy.model) if (learn and hasattr(policy, "model")) else None

    engine = RecoveryEngine(
        conn=conn,
        world=world,
        cfg=cfg,
        policy=policy,
        psp=psp,
        store=store,
        normalizer=norm,
        learner=learner,
        clock=clock,
        rng=rng,
        chains=chains,
        shadow_policies=shadow,
    )
    run_id = f"R-{policy.name}-{seed}"
    engine.run_id = run_id
    conn.execute(
        "INSERT OR REPLACE INTO run_meta VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            seed,
            policy.name,
            str(cfg["meta"]["policy_version"]),
            str(cfg["meta"]["config_version"]),
            config_sha256(),
            params_sha256(),
            "backpressure" if backpressure.enabled else "baseline",
            backpressure_sha256() if backpressure.enabled else "",
            int(time.time()),
        ),
    )
    result = engine.run()
    result.run_id = run_id
    # Notional LLM cost is logged even at ₹0 actual spend, so the unit-economics
    # tile stays meaningful and "what would this cost at 100k failures/month?"
    # has a real answer rather than a shrug (plan.md §17.5).
    for usage in provider.calls:
        persist_llm_call(conn, "classify", provider.name, provider.model, usage)
    result.normalizer_coverage = norm.coverage()
    result.backpressure = backpressure.operating_point() if backpressure.enabled else None
    conn.commit()
    return result, conn


def normalizer_coverage_json(norm: Normalizer) -> str:
    return json.dumps(norm.coverage())
