"""Evaluation correctness (plan.md §12).

The evaluation is the deliverable, so it needs its own tests: a measurement
apparatus that flatters the agent is worse than no measurement at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from agent.model import brier, ece, log_loss
from eval.metrics import (
    bootstrap_diff_ci,
    compute_lift,
    headroom_captured,
    mean_ci,
    reliability_curve,
)
from eval.ope import LogRecord, evaluate


def chains(n_t, rec_t, n_h, rec_h, amount=100_000, cls="TRANSIENT_TIMEOUT"):
    rows = []
    for i in range(n_t):
        got = i < rec_t
        rows.append(
            {
                "arm": "treatment",
                "recovered": int(got),
                "amount_paise": amount,
                "recovered_paise": amount if got else 0,
                "canonical_class": cls,
            }
        )
    for i in range(n_h):
        got = i < rec_h
        rows.append(
            {
                "arm": "holdout",
                "recovered": int(got),
                "amount_paise": amount,
                "recovered_paise": amount if got else 0,
                "canonical_class": cls,
            }
        )
    return rows


# --- lift -------------------------------------------------------------------


def test_lift_is_a_difference_not_a_rate():
    """The whole point: gross recovery counts people who would have paid anyway."""
    r = compute_lift(chains(1000, 700, 200, 200), n_resamples=400)
    assert r.rate_treatment == pytest.approx(0.70)
    assert r.rate_holdout == pytest.approx(1.00)
    assert r.lift == pytest.approx(-0.30, abs=0.01), "must go NEGATIVE when holdout wins"


def test_identical_arms_produce_no_detectable_lift():
    """A do-nothing policy must measure as zero, or the apparatus is broken."""
    rng = np.random.default_rng(0)
    r = compute_lift(chains(1000, 300, 1000, 300), n_resamples=1000, rng=rng)
    assert r.lift == pytest.approx(0.0, abs=1e-9)
    assert not r.detectable
    assert r.lift_lo <= 0 <= r.lift_hi


def test_large_true_difference_is_detectable():
    rng = np.random.default_rng(0)
    r = compute_lift(chains(1000, 700, 500, 150), n_resamples=1000, rng=rng)
    assert r.detectable
    assert r.lift == pytest.approx(0.40, abs=1e-9)  # 700/1000 - 150/500


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    t = np.array([1.0] * 60 + [0.0] * 40)
    h = np.array([1.0] * 20 + [0.0] * 80)
    point, lo, hi = bootstrap_diff_ci(t, h, 2000, rng=rng)
    assert lo < point < hi
    assert point == pytest.approx(0.40, abs=1e-9)


def test_headroom_is_the_fraction_of_the_achievable_gap():
    assert headroom_captured(10.0, 15.0, 20.0) == pytest.approx(0.5)
    assert headroom_captured(10.0, 10.0, 10.0) is None  # no gap to capture
    assert headroom_captured(10.0, 25.0, 20.0) > 1.0  # beat the ceiling: report it


def test_mean_ci_needs_more_than_one_seed_to_have_width():
    m, lo, hi = mean_ci([0.5])
    assert m == lo == hi, "a single seed must not pretend to have a CI"
    m, lo, hi = mean_ci([0.4, 0.5, 0.6, 0.55, 0.45])
    assert lo < m < hi


# --- calibration ------------------------------------------------------------


def test_ece_is_zero_for_a_perfectly_calibrated_model():
    assert ece([0.7] * 1000, [1] * 700 + [0] * 300) == pytest.approx(0.0, abs=1e-9)


def test_ece_catches_overconfidence():
    """A model claiming 0.9 while achieving 0.5 must be penalised."""
    assert ece([0.9] * 100, [1] * 50 + [0] * 50) == pytest.approx(0.4, abs=1e-6)


def test_brier_and_logloss_reward_the_better_model():
    outs = [1] * 70 + [0] * 30
    good, bad = [0.7] * 100, [0.3] * 100
    assert brier(good, outs) < brier(bad, outs)
    assert log_loss(good, outs) < log_loss(bad, outs)


def test_reliability_curve_bins_and_counts():
    curve = reliability_curve([0.05] * 10 + [0.95] * 10, [0] * 10 + [1] * 10)
    assert sum(n for *_x, n in curve) == 20
    assert curve[0][2] == 0.0 and curve[-1][2] == 1.0


# --- off-policy evaluation --------------------------------------------------


def _logs(n: int, propensity: float, reward: float, q: float) -> list[LogRecord]:
    return [
        LogRecord(f"D-{i}", "RETRY_NOW", propensity, reward, {"RETRY_NOW": q, "STOP": 0.0})
        for i in range(n)
    ]


def test_ips_recovers_the_logging_policys_own_value():
    """Evaluating the logging policy against itself must return its own mean."""
    logs = _logs(500, propensity=1.0, reward=1000.0, q=900.0)
    target = {r.decision_id: "RETRY_NOW" for r in logs}
    res = evaluate(logs, target, "self")
    assert res.overlap_rate == 1.0
    assert res.ips_paise == pytest.approx(1000.0)
    assert res.snips_paise == pytest.approx(1000.0)
    assert res.reliable


def test_zero_overlap_is_reported_as_unreliable_not_as_zero_value():
    """The failure mode that matters: an estimate nobody should quote."""
    logs = _logs(500, propensity=0.9, reward=1000.0, q=900.0)
    target = {r.decision_id: "STOP" for r in logs}
    res = evaluate(logs, target, "never_matches")
    assert res.overlap_rate == 0.0
    assert not res.reliable
    assert "UNRELIABLE" in res.verdict


def test_ess_falls_when_a_few_weights_dominate():
    mixed = _logs(300, 1.0, 1000.0, 900.0) + [
        LogRecord("D-rare", "RETRY_NOW", 0.001, 50_000.0, {"RETRY_NOW": 900.0})
    ]
    target = {r.decision_id: "RETRY_NOW" for r in mixed}
    res = evaluate(mixed, target, "skewed")
    assert res.ess < len(mixed)
    assert res.clipped_fraction > 0, "an extreme weight must be clipped"


def test_dr_falls_back_to_the_reward_model_on_unmatched_arms():
    logs = _logs(100, 0.9, 1000.0, q=777.0)
    target = {r.decision_id: "STOP" for r in logs}
    res = evaluate(logs, target, "stop")
    # No matches, so DR is entirely q̂(x, π(x)) — here STOP's q̂, which is 0.
    assert res.dr_paise == pytest.approx(0.0)


def test_empty_logs_do_not_crash():
    res = evaluate([], {}, "nothing")
    assert res.n == 0 and not res.reliable
