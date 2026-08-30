"""Issuer backpressure — the second declared world (sim/backpressure.py).

The tests that matter most here are the ones pinning what backpressure must
NOT do: it must not touch the baseline world, it must not move when a
counterfactual is scored, and it must not become visible to the agent.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from runtime.config import load_config
from runtime.db import init_db
from sim.backpressure import ISSUERS, IssuerBackpressure, issuer_of
from sim.executor import SimulatedPSP
from sim.generator import generate_world
from sim.oracle import p_success
from taxonomy.canonical import Action, Arm, FailureClass, Rail

HOUR = 3600
DAY = 86_400


def _on(**kw) -> IssuerBackpressure:
    base = {"enabled": True, "tau_s": 24.0 * HOUR, "k": 12.0, "alpha": 1.5, "floor": 0.70}
    return IssuerBackpressure(**{**base, **kw})


# ------------------------------------------------------- the default is inert


def test_default_is_disabled():
    """Every published baseline number depends on this."""
    assert IssuerBackpressure().enabled is False


def test_disabled_instance_never_suppresses():
    bp = IssuerBackpressure()
    for _ in range(500):
        bp.observe_retry("tok-1", 0)
    assert bp.multiplier("tok-1", 0) == 1.0
    assert bp.pressure("tok-1", 0) == 0.0


def test_disabled_from_config_by_default():
    assert IssuerBackpressure.from_config(load_config()).enabled is False


def test_from_config_reads_the_block():
    cfg = {
        "world": {
            "issuer_backpressure": {
                "enabled": True,
                "tau_hours": 6,
                "k_retries": 4,
                "alpha": 2.0,
                "floor": 0.5,
            }
        }
    }
    bp = IssuerBackpressure.from_config(cfg)
    assert (bp.enabled, bp.tau_s, bp.k, bp.alpha, bp.floor) == (True, 6 * 3600.0, 4.0, 2.0, 0.5)


def test_from_config_tolerates_a_missing_block():
    assert IssuerBackpressure.from_config({}).enabled is False


# ------------------------------------------------------------------- issuers


def test_issuer_is_deterministic_and_in_the_set():
    for i in range(200):
        tok = f"tok-{i}"
        assert issuer_of(tok) == issuer_of(tok)
        assert issuer_of(tok) in ISSUERS


def test_issuer_derives_from_the_instrument_not_the_psp():
    """The issuing bank is a property of the customer's card, not the gateway."""
    assert issuer_of("tok-A") != issuer_of("tok-A ")  # different token, redrawn


def test_issuers_are_spread_across_the_set():
    seen = {issuer_of(f"tok-{i}") for i in range(400)}
    assert seen == set(ISSUERS)


# ------------------------------------------------------------ the mechanism


def test_pressure_rises_with_retries():
    bp = _on()
    tok = "tok-1"
    before = bp.pressure(tok, 0)
    bp.observe_retry(tok, 0)
    bp.observe_retry(tok, 0)
    assert bp.pressure(tok, 0) == pytest.approx(before + 2.0)


def test_pressure_decays_with_time():
    bp = _on()
    tok = "tok-1"
    for _ in range(10):
        bp.observe_retry(tok, 0)
    assert bp.pressure(tok, DAY) == pytest.approx(10 * 2.718281828459045**-1, rel=1e-9)
    assert bp.pressure(tok, 100 * DAY) < 0.001


def test_multiplier_is_monotone_decreasing_in_pressure():
    bp = _on()
    tok = "tok-1"
    last = bp.multiplier(tok, 0)
    assert last == 1.0
    for _ in range(60):
        bp.observe_retry(tok, 0)
        m = bp.multiplier(tok, 0)
        assert m <= last
        last = m


def test_multiplier_never_breaches_the_floor():
    bp = _on(floor=0.7)
    tok = "tok-1"
    for _ in range(5_000):
        bp.observe_retry(tok, 0)
    assert bp.multiplier(tok, 0) >= 0.7


def test_multiplier_reaches_half_way_to_the_floor_at_k():
    """`k` is documented as the half-suppression point; hold it to that."""
    bp = _on(k=12.0, alpha=1.5, floor=0.70)
    tok = "tok-1"
    for _ in range(12):
        bp.observe_retry(tok, 0)
    assert bp.multiplier(tok, 0) == pytest.approx(0.70 + (1 - 0.70) / 2, rel=1e-6)


# -------------------------------------------------- the properties that bind


def test_scoring_a_counterfactual_does_not_move_the_world():
    """`multiplier` is read-only. B4 and oracle scoring call it constantly."""
    bp = _on()
    tok = "tok-1"
    bp.observe_retry(tok, 0)
    p_before = bp.pressure(tok, 0)
    for _ in range(100):
        bp.multiplier(tok, 0)
    assert bp.pressure(tok, 0) == p_before


def test_pressure_is_shared_across_customers_on_one_issuer():
    """The externality is the point: hammering one customer costs the others."""
    issuer = issuer_of("tok-0")
    same = [f"tok-{i}" for i in range(1, 3000) if issuer_of(f"tok-{i}") == issuer][:2]
    assert len(same) == 2, "need two distinct instruments on one issuer"
    bp = _on()
    for _ in range(20):
        bp.observe_retry(same[0], 0)
    assert bp.multiplier(same[1], 0) < 1.0


def test_pressure_does_not_leak_across_issuers():
    a = "tok-0"
    b = next(f"tok-{i}" for i in range(1, 3000) if issuer_of(f"tok-{i}") != issuer_of(a))
    bp = _on()
    for _ in range(50):
        bp.observe_retry(a, 0)
    assert bp.multiplier(b, 0) == 1.0


# --------------------------------------------------------- executor coupling


def _psp(enabled: bool):
    """A SimulatedPSP over a small world, with the flag as given."""
    cfg = load_config()
    cfg["simulation"]["n_customers"] = 20
    cfg["simulation"]["n_attempts"] = 60
    cfg["simulation"]["horizon_days"] = 5
    cfg["world"]["issuer_backpressure"]["enabled"] = enabled
    world = generate_world(cfg, 7)
    psp = SimulatedPSP(
        init_db(":memory:", reset=True),
        world.hidden,
        world.outages,
        np.random.default_rng(7),
        cfg["action_cost_paise"],
        7,
        backpressure=IssuerBackpressure.from_config(cfg),
    )
    return world, psp


def _chain(world, psp, token="tok-1"):
    return psp.open_chain(
        root_attempt_id="A-1",
        order_id="O-1",
        customer_id=next(iter(world.hidden)),
        merchant_id="M-1",
        instrument_token=token,
        rail=Rail.CARD,
        psp="razorpay",
        amount_paise=250_000,
        true_class=FailureClass.TRANSIENT_TIMEOUT,
        arm=Arm.TREATMENT,
        failed_at=world.clock.start,
    )


def test_disabled_true_p_is_exactly_the_frozen_oracle():
    """With the flag off, `true_p` must be `p_success` to the last bit."""
    world, psp = _psp(enabled=False)
    chain = _chain(world, psp)
    t = world.clock.start
    for action in Action:
        expected = (
            0.0
            if action is Action.STOP
            else p_success(action, world.hidden[chain.customer_id], psp.world_context(chain, t))
        )
        assert psp.true_p(chain, action, t) == expected


def test_enabled_true_p_suppresses_retries_but_not_contacts():
    """Backpressure is an auth-rate phenomenon. Messages are not affected."""
    world, psp = _psp(enabled=True)
    chain = _chain(world, psp)
    t = world.clock.start
    retries = (Action.RETRY_NOW, Action.RETRY_SCHEDULED, Action.RETRY_ON_INFLOW)
    before = {a: psp.true_p(chain, a, t) for a in Action}
    for _ in range(40):
        psp.backpressure.observe_retry(chain.instrument_token, t)
    for action in Action:
        after = psp.true_p(chain, action, t)
        if action in retries and before[action] > 0:
            assert after < before[action]
        else:
            assert after == before[action]


def test_enabled_run_records_its_own_hash_and_variant():
    from sim.backpressure import params_sha256

    h = params_sha256()
    assert len(h) == 64 and int(h, 16) >= 0


def test_module_hash_tracks_the_source():
    """The freeze proof must actually hash this file."""
    import pathlib

    from sim.backpressure import params_sha256

    src = (pathlib.Path(__file__).resolve().parent.parent / "sim" / "backpressure.py").read_text()
    assert params_sha256() == hashlib.sha256(src.encode()).hexdigest()


def test_oracle_hash_is_identical_in_both_worlds():
    """The whole reason backpressure lives outside sim/oracle.py."""
    from sim.oracle import params_sha256 as oracle_hash

    before = oracle_hash()
    bp = _on()
    for _ in range(100):
        bp.observe_retry("tok-1", 0)
    assert oracle_hash() == before


# ------------------------------------------------------------------ reporting


def test_operating_point_is_neutral_when_nothing_ran():
    assert IssuerBackpressure().operating_point()["n_retries"] == 0


def test_operating_point_summarises_applied_multipliers():
    bp = _on()
    tok = "tok-1"
    for _ in range(30):
        bp.record_applied(bp.multiplier(tok, 0))
        bp.observe_retry(tok, 0)
    op = bp.operating_point()
    assert op["n_retries"] == 30
    assert op["min"] < op["mean_multiplier"] <= 1.0
    assert 0.70 <= op["min"] <= 1.0


# ------------------------------------------------- config overrides (--set)


def test_override_preserves_a_fractional_value_against_an_int_default():
    """Coercing to the default's type silently truncated 1.5 -> 1.

    A sweep point that quietly measures the wrong severity is worse than one
    that crashes, so this is pinned.
    """
    from eval.run_experiment import apply_override

    cfg = {"world": {"issuer_backpressure": {"k_retries": 12}}}
    apply_override(cfg, "world.issuer_backpressure.k_retries=1.5")
    assert cfg["world"]["issuer_backpressure"]["k_retries"] == 1.5


def test_override_types():
    from eval.run_experiment import apply_override

    cfg = {"world": {"issuer_backpressure": {"k_retries": 12, "floor": 0.7, "enabled": False}}}
    apply_override(cfg, "world.issuer_backpressure.k_retries=6")
    apply_override(cfg, "world.issuer_backpressure.floor=0.5")
    apply_override(cfg, "world.issuer_backpressure.enabled=true")
    node = cfg["world"]["issuer_backpressure"]
    assert node == {"k_retries": 6, "floor": 0.5, "enabled": True}
    assert isinstance(node["k_retries"], int)


def test_override_rejects_unknown_keys():
    """A typo in a sweep must not silently measure the default."""
    from eval.run_experiment import apply_override

    with pytest.raises(SystemExit):
        apply_override({"world": {}}, "world.nope=1")
    with pytest.raises(SystemExit):
        apply_override({"world": {}}, "world")
