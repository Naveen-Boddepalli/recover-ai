"""Issuer backpressure — the world pushes back when you hammer it.

**OFF BY DEFAULT.** `world.issuer_backpressure.enabled: false` in
`config/params.yaml`. With the flag off this module is inert and every number
in `RESULTS.md` is produced by exactly the world it always was.

plan.md §21.5 lists *"no adversarial dynamics — real issuers respond to retry
pressure; auth rates degrade under hammering"* as the largest stated threat to
this project's validity. This module turns that concession into a measurement.

    ⚠️  agent/ MUST NEVER IMPORT THIS MODULE.
    Enforced mechanically by tests/test_no_oracle_leak.py.

Why it lives here and not in `sim/oracle.py`
--------------------------------------------
`sim/oracle.py` is hash-committed. `sha256(sim/oracle.py)` is written into
`run_meta` on every run and reprinted in RESULTS.md so that *"we didn't tune
the simulator until the agent looked good"* is checkable rather than promised.
Editing it to add backpressure would break that hash and, with it, the whole
freeze argument.

So the frozen oracle is not touched. Backpressure is a **separately hashed
multiplier applied on top of it**, in `SimulatedPSP.true_p`, and its own hash
is recorded alongside the oracle's. The baseline world and the backpressure
world are therefore two declared worlds, each provable, rather than one world
that quietly changed.

The mechanism
-------------
Every retry executed against an issuer raises that issuer's pressure by one
and decays exponentially with time constant `tau_s`. Pressure suppresses the
success probability of *subsequent retries on the same issuer*:

    multiplier(pressure) = floor + (1 - floor) / (1 + (pressure / k) ** alpha)

Three properties this has to have, and why:

1.  **It is a shared resource.** Pressure is keyed by issuer, not by chain or
    customer, so hammering one customer's bank degrades outcomes for every
    other customer on that bank. That externality is the whole point: a policy
    that retries indiscriminately is not merely wasting its own money, it is
    spending a common pool. `STOP` acquires a value the single-chain EV model
    cannot see.

2.  **The agent cannot observe it.** No feature is added, nothing is persisted
    where `agent/` can read it, and the issuer itself is derived inside `sim/`
    from the instrument token. This preserves the handicap that makes B4
    unreachable. B4 *does* see it, because B4 is defined as reading the world.

3.  **It does not touch organic recovery.** The holdout arm generates no
    retries and is therefore unaffected, so the organic baseline is identical
    in both worlds and the two are directly comparable. Backpressure moves the
    treatment arm only — which is precisely the claim being tested.

On the parameters
-----------------
These encode a hypothesis, not a measurement: no public dataset gives the
issuer-side auth-rate response curve to retry pressure, because it is the
issuers' own risk telemetry. They are stated here, exposed in
`config/params.yaml`, and swept in the stress grid rather than presented as
known. The realised pressure distribution is reported in RESULTS.md so the
operating point is visible instead of buried in a constant.
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass, field

#: A small closed set of issuing banks. The instrument token determines which,
#: so an instrument keeps its issuer for the whole run.
ISSUERS: tuple[str, ...] = (
    "HDFC",
    "ICICI",
    "SBI",
    "AXIS",
    "KOTAK",
    "PNB",
    "BOB",
    "IDFC",
)


def issuer_of(instrument_token: str) -> str:
    """Deterministic issuer for an instrument. Never persisted for `agent/`.

    The issuer is a property of the customer's card/account, not of the PSP —
    which is why this keys off the instrument token and not `chain.psp`.
    """
    digest = hashlib.sha256(instrument_token.encode()).digest()
    return ISSUERS[digest[0] % len(ISSUERS)]


@dataclass(slots=True)
class IssuerBackpressure:
    """Decayed per-issuer retry pressure and the multiplier it induces.

    Disabled instances are inert: `multiplier()` returns 1.0 and
    `observe_retry()` does nothing, so the caller needs no branch.
    """

    enabled: bool = False
    #: Decay time constant. 24h — issuer risk counters are daily objects.
    tau_s: float = 86_400.0
    #: Pressure at which the multiplier sits halfway to the floor.
    k: float = 12.0
    #: Curve sharpness. >1 gives a knee rather than a slow slide.
    alpha: float = 1.5
    #: Hardest degradation the world will ever apply.
    floor: float = 0.70

    _pressure: dict[str, float] = field(default_factory=dict)
    _last_t: dict[str, int] = field(default_factory=dict)
    #: Every multiplier actually applied, for the operating-point report.
    _applied: list[float] = field(default_factory=list)

    # -- state -------------------------------------------------------------

    def _decayed(self, issuer: str, t: int) -> float:
        """Pressure on `issuer` as of `t`, decayed from its last update."""
        p = self._pressure.get(issuer, 0.0)
        if p <= 0.0:
            return 0.0
        dt = max(0, t - self._last_t.get(issuer, t))
        if dt == 0:
            return p
        # exp(-dt/tau) without importing math into the hot path
        return p * (2.718281828459045 ** (-dt / self.tau_s))

    def pressure(self, instrument_token: str, t: int) -> float:
        if not self.enabled:
            return 0.0
        return self._decayed(issuer_of(instrument_token), t)

    # -- the two calls the executor makes ----------------------------------

    def multiplier(self, instrument_token: str, t: int) -> float:
        """Suppression factor for a retry on this instrument's issuer at `t`.

        Read-only: scoring a counterfactual action must never move the world.
        Only `observe_retry` mutates state.
        """
        if not self.enabled:
            return 1.0
        p = self._decayed(issuer_of(instrument_token), t)
        if p <= 0.0:
            return 1.0
        return self.floor + (1.0 - self.floor) / (1.0 + (p / self.k) ** self.alpha)

    def observe_retry(self, instrument_token: str, t: int) -> None:
        """Record that a retry was actually executed. Called only on execute."""
        if not self.enabled:
            return
        issuer = issuer_of(instrument_token)
        self._pressure[issuer] = self._decayed(issuer, t) + 1.0
        self._last_t[issuer] = t

    def record_applied(self, m: float) -> None:
        """Log a multiplier that was actually applied to an execution."""
        if self.enabled:
            self._applied.append(float(m))

    # -- reporting ---------------------------------------------------------

    def operating_point(self) -> dict[str, float]:
        """Where this run actually sat on the curve.

        Published so the parameters above are visible as an operating point
        rather than hidden as constants.
        """
        applied = sorted(self._applied)
        n = len(applied)
        if not n:
            return {"n_retries": 0, "mean_multiplier": 1.0, "p50": 1.0, "p95": 1.0, "min": 1.0}
        return {
            "n_retries": n,
            "mean_multiplier": sum(applied) / n,
            "p50": applied[n // 2],
            # p95 of the *suppression*, i.e. the worst tail, is the low end.
            "p95": applied[max(0, int(n * 0.05))],
            "min": applied[0],
        }

    @classmethod
    def from_config(cls, cfg: dict) -> IssuerBackpressure:
        node = ((cfg or {}).get("world") or {}).get("issuer_backpressure") or {}
        return cls(
            enabled=bool(node.get("enabled", False)),
            tau_s=float(node.get("tau_hours", 24.0)) * 3600.0,
            k=float(node.get("k_retries", 12.0)),
            alpha=float(node.get("alpha", 1.5)),
            floor=float(node.get("floor", 0.70)),
        )


# --- Freeze proof -----------------------------------------------------------


def params_sha256() -> str:
    """Hash of this module's source, recorded next to the oracle's.

    The baseline world records this as the empty string, because with the flag
    off this module contributes nothing to any outcome.
    """
    return hashlib.sha256(inspect.getsource(inspect.getmodule(issuer_of)).encode()).hexdigest()
