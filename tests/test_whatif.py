"""The what-if panel (api/whatif.py).

The load-bearing test here is `test_shipped_values_reproduce_the_run_exactly`.
Everything the panel claims rests on it: if re-deriving a decision from its
logged context does not reproduce the decision that was actually made, then
every slider position is showing a number the agent would never have produced,
and the panel is a lie with a nice interface.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi", reason="install with: uv sync --extra api")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from api.store import DEMO_DB  # noqa: E402
from api.whatif import (  # noqa: E402
    KNOBS,
    KnobError,
    build_cost_model,
    defaults,
    knobs,
    parse_override,
    redecide,
)

client = TestClient(app)

needs_demo_db = pytest.mark.skipif(
    not DEMO_DB.exists(),
    reason="no data/demo.db — run: uv run python -m eval.run_experiment --seeds 1",
)

#: The "price harm dearly" demo position. Every value is the knob's own
#: declared maximum, so this is a slider position a user can actually reach.
#: An earlier revision used 40x the shipped defaults, which is far outside the
#: range `/api/whatif/knobs` publishes — the effect was being asserted at
#: coefficients the UI cannot produce, and the route now (correctly) refuses
#: them with a 400.
HARM_KNOBS = {
    "harm.nsf_retry_paise": KNOBS["harm.nsf_retry_paise"]["max"],
    "harm.contact_escalation": KNOBS["harm.contact_escalation"]["max"],
    "action_cost_paise.SEND_REMINDER": KNOBS["action_cost_paise.SEND_REMINDER"]["max"],
}


# ------------------------------------------------------------- the knobs


def test_knobs_expose_shipped_defaults():
    got = {k["key"]: k["default"] for k in knobs()}
    assert got == defaults()
    assert set(got) == set(KNOBS)


def test_every_knob_is_a_real_config_path():
    """A knob pointing at nothing would silently do nothing."""
    assert defaults()  # raises KeyError on a bad path
    for k in knobs():
        assert k["min"] <= k["default"] <= k["max"], k["key"]


def test_overrides_do_not_mutate_the_loaded_config():
    """The endpoint is a GET. It must not poison the process-wide config."""
    before = defaults()
    build_cost_model({"harm.nsf_retry_paise": 999_999})
    assert defaults() == before


def test_mirrored_knob_moves_all_three_contact_actions():
    cost = build_cost_model({"action_cost_paise.SEND_REMINDER": 4242})
    assert cost.action_cost_paise["SEND_REMINDER"] == 4242
    assert cost.action_cost_paise["SEND_PAYMENT_LINK"] == 4242
    assert cost.action_cost_paise["SWITCH_METHOD_PROMPT"] == 4242


def test_unknown_overrides_are_ignored_not_applied():
    build_cost_model({"harm.nope": 1})  # must not raise


# ------------------------------------------------------- the fidelity claim


@needs_demo_db
def test_shipped_values_reproduce_the_run_exactly():
    """Re-deriving at shipped prices must reproduce the logged decisions.

    Exploration decisions are excluded — those were a coin flip, not an
    argmax, and replaying the RNG is not what this panel is for. Every other
    decision must come back identical, or the re-derivation has drifted from
    `agent.decide.Policy` and every slider position is fiction.
    """
    r = redecide({})
    assert r["n_comparable"] > 0
    assert r["changed"] == 0, (
        f"{r['changed']}/{r['n_comparable']} logged decisions did not reproduce — "
        "api/whatif.py has drifted from agent/decide.py"
    )


@needs_demo_db
def test_pricing_harm_higher_shifts_the_mix_toward_stop():
    """The panel's whole demo moment, asserted rather than hoped for."""
    base = redecide({})
    dear = redecide(HARM_KNOBS)
    assert dear["stop_share"] > base["stop_share"]
    assert dear["contact_share"] < base["contact_share"]
    assert dear["changed"] > 0


@needs_demo_db
def test_free_actions_shift_the_mix_away_from_stop():
    free = redecide(
        {
            "harm.nsf_retry_paise": 0,
            "harm.contact_escalation": 0.0,
            "action_cost_paise.SEND_REMINDER": 0,
            "opportunity_cost_bps_per_day": 0.0,
        }
    )
    assert free["stop_share"] < redecide({})["stop_share"]


@needs_demo_db
def test_shares_are_a_partition_of_the_decisions():
    r = redecide({})
    assert sum(m["n"] for m in r["mix"]) == r["n_decisions"]
    assert sum(m["baseline_n"] for m in r["mix"]) == r["n_decisions"]


@needs_demo_db
def test_no_recovery_or_lift_figure_is_reported():
    """Neither is meaningful on a fixed context set, so neither is offered.

    This is a guard against a well-meaning future edit adding one.
    """
    r = redecide({})
    for key in r:
        assert "recover" not in key and "lift" not in key, key


@needs_demo_db
def test_caveat_is_always_present():
    assert "does not re-run the world" in redecide({})["caveat"]


def test_demo_knobs_stay_inside_the_published_range():
    """A demo position no slider can reach is a demo of nothing."""
    for key, value in HARM_KNOBS.items():
        assert KNOBS[key]["min"] <= value <= KNOBS[key]["max"], key


# --------------------------------------------------------- knob validation


@pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "-inf", "infinity", "1e400"])
def test_non_finite_values_are_refused(raw):
    """`float()` accepts these; the EV arithmetic downstream does not.

    Before this check they reached `int(round(value))` and came back as a 500
    with a traceback in the log, from nothing more than a hand-typed URL.
    """
    with pytest.raises(KnobError, match="finite"):
        parse_override("harm.nsf_retry_paise", raw)


@pytest.mark.parametrize(
    ("key", "raw"),
    [
        ("harm.nsf_retry_paise", "-1"),
        ("harm.nsf_retry_paise", "20001"),
        ("harm.contact_escalation", "-0.1"),
        ("harm.nsf_distress_multiplier", "12.5"),
        ("opportunity_cost_bps_per_day", "121"),
    ],
)
def test_out_of_range_values_are_refused_not_clamped(key, raw):
    """The bounds `/api/whatif/knobs` publishes are enforced, not decorative.

    A negative harm price turns harm into a reward and the panel answered with
    a straight-faced nine-figure safety tax. Refusing is honest; clamping would
    answer a question the caller did not ask.
    """
    with pytest.raises(KnobError, match="between"):
        parse_override(key, raw)


def test_endpoints_of_the_range_are_accepted():
    for key, meta in KNOBS.items():
        assert parse_override(key, str(meta["min"])) == float(meta["min"])
        assert parse_override(key, str(meta["max"])) == float(meta["max"])


# ------------------------------------------------------------- the routes


@needs_demo_db
def test_route_matches_the_function():
    assert client.get("/api/whatif").json()["changed"] == redecide({})["changed"]


@needs_demo_db
def test_route_applies_query_parameters():
    qs = "&".join(f"{k}={v}" for k, v in HARM_KNOBS.items())
    hot = client.get(f"/api/whatif?{qs}").json()
    assert hot["stop_share"] > client.get("/api/whatif").json()["stop_share"]


@needs_demo_db
def test_route_rejects_an_unknown_knob():
    r = client.get("/api/whatif?harm.not_a_knob=1")
    assert r.status_code == 400
    assert "unknown knob" in r.json()["detail"]


@needs_demo_db
def test_route_rejects_a_non_numeric_value():
    r = client.get("/api/whatif?harm.nsf_retry_paise=lots")
    assert r.status_code == 400


@needs_demo_db
@pytest.mark.parametrize(
    "qs",
    [
        "harm.nsf_retry_paise=nan",
        "harm.nsf_retry_paise=inf",
        "harm.nsf_retry_paise=1e308",
        "harm.nsf_retry_paise=-99999999",
        "harm.nsf_distress_multiplier=nan",
    ],
)
def test_route_returns_400_not_500_on_a_hostile_value(qs):
    """Every one of these was an unhandled 500 before the bounds check."""
    r = client.get(f"/api/whatif?{qs}")
    assert r.status_code == 400, r.text
    assert r.json()["detail"]


def test_knobs_route_needs_no_database():
    """The slider definitions are config, not data."""
    assert client.get("/api/whatif/knobs").status_code == 200


@needs_demo_db
def test_whatif_writes_nothing():
    """Still read-only after a request that changes every coefficient."""
    from api.store import conn

    qs = "&".join(f"{k}={v}" for k, v in HARM_KNOBS.items())
    client.get(f"/api/whatif?{qs}")
    with pytest.raises(Exception, match="readonly|read-only"):
        conn().execute("DELETE FROM recovery_decisions")
