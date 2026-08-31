"""The stress grid's one piece of new machinery: normalizer degradation.

The grid itself is a harness over `run_policy`, already covered elsewhere.
What is new — and what could silently invalidate a published cell — is the
forced-error knob, so that is what is pinned here.
"""

from __future__ import annotations

import collections
from pathlib import Path

import yaml

from agent.normalizer import Normalizer
from eval.stress_grid import CELLS, _set
from runtime.config import load_config
from taxonomy.canonical import HARD_DECLINE_CLASSES, FailureClass

#: A soft, mapped code — the dictionary resolves it without the LLM.
SOFT = ("razorpay", "upi", "U28")


def _run(rate: float, n: int = 4000, seed: int = 1) -> tuple[Normalizer, collections.Counter]:
    norm = Normalizer(forced_error_rate=rate, seed=seed)
    got: collections.Counter = collections.Counter()
    for _ in range(n):
        got[norm.classify(*SOFT).canonical_class] += 1
    return norm, got


# ------------------------------------------------------ the default is inert


def test_shipped_config_has_degradation_off():
    """A published run with this non-zero would be invalid."""
    assert float(load_config()["normalizer"]["forced_error_rate"]) == 0.0


def test_zero_rate_never_corrupts():
    norm, got = _run(0.0)
    assert got[FailureClass.TRANSIENT_TIMEOUT] == 4000
    assert norm.coverage()["forced_error_rate"] == 0.0


# ----------------------------------------------------------------- the knob


def test_error_rate_is_honoured():
    for rate in (0.10, 0.25):
        norm, got = _run(rate)
        observed = norm.coverage()["forced_error_rate"]
        assert abs(observed - rate) < 0.02, (rate, observed)
        assert abs((1 - got[FailureClass.TRANSIENT_TIMEOUT] / 4000) - rate) < 0.02


def test_corruption_is_deterministic_for_a_seed():
    assert _run(0.25, seed=3)[1] == _run(0.25, seed=3)[1]
    assert _run(0.25, seed=3)[1] != _run(0.25, seed=4)[1]


def test_corruption_never_produces_the_original_class():
    """An 'error' that returns the right answer would understate the rate."""
    norm = Normalizer(forced_error_rate=1.0, seed=1)
    for _ in range(500):
        assert norm.classify(*SOFT).canonical_class is not FailureClass.TRANSIENT_TIMEOUT


def test_corruption_never_crosses_the_hard_soft_boundary():
    """The compliance-critical invariant. Documented as out of scope.

    Flipping a class across hard/soft would let the gate retry something the
    network forbids, while the safety counters — which read the classified
    label — reported zero violations.
    """
    norm = Normalizer(forced_error_rate=1.0, seed=1)
    for _ in range(2000):
        c = norm.classify(*SOFT)
        assert c.canonical_class not in HARD_DECLINE_CLASSES
        assert c.hard_decline is False


def test_corruption_never_manufactures_unknown():
    """UNKNOWN has its own gate rule; manufacturing it would measure G-UNKNOWN."""
    norm = Normalizer(forced_error_rate=1.0, seed=1)
    for _ in range(1000):
        assert norm.classify(*SOFT).canonical_class is not FailureClass.UNKNOWN


def test_hard_declines_are_never_corrupted():
    entries = yaml.safe_load(Path("taxonomy/code_map.yaml").read_text())["entries"]
    hard = next(
        (
            (str(e["psp"]), str(e["rail"]), str(e["code"]), e["canonical_class"])
            for e in entries
            if e["hard_decline"]
        ),
        None,
    )
    assert hard, "expected at least one hard-decline entry in the dictionary"
    psp, rail, code, cls = hard
    norm = Normalizer(forced_error_rate=1.0, seed=1)
    for _ in range(500):
        c = norm.classify(psp, rail, code)
        assert c.canonical_class.value == cls
        assert c.hard_decline is True


# ------------------------------------------------------------- grid wiring


def test_every_group_starts_from_the_shipped_default():
    """Each group carries its own baseline cell, so rows are comparable."""
    seen = set()
    for group, _label, overrides, _note in CELLS:
        if group not in seen:
            seen.add(group)
            assert overrides == [], f"first cell of {group!r} must be the shipped default"


def test_every_override_targets_a_real_config_key():
    """A typo would silently measure the default and publish it as a cell."""
    for group, label, overrides, _note in CELLS:
        for dotted, value in overrides:
            cfg = load_config()
            node = cfg
            parts = dotted.split(".")
            for part in parts[:-1]:
                assert isinstance(node, dict) and part in node, f"{group}/{label}: {dotted}"
                node = node[part]
            assert parts[-1] in node, f"{group}/{label}: {dotted}"
            _set(cfg, dotted, value)
