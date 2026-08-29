"""Recovery-probability model: hierarchical Beta-Binomial (plan.md §7).

Deliberately boring and defensible. This is the SHIPPING model, not a
placeholder for a gradient-boosted tree (plan.md §25 — that scope creep is the
single most likely way this project ends up with a model and no proof).

Why Beta-Binomial:
  * calibrated probabilities AND credible intervals from the first observation,
  * closed form — two counters and some arithmetic, no training pipeline,
  * fully interpretable, so a decision trace can be read aloud on stage.

The EV rule consumes probabilities as *quantities*, not as rankings. A model
with excellent AUC and poor calibration produces systematically wrong EVs and
therefore wrong STOP decisions, which is why the headline model metric here is
the reliability diagram and ECE, not AUC.

Hierarchy, most specific first, each level shrinking toward its parent:

    (class, action, amount_band, context)   <- e.g. NSF retry, 0-1 days to inflow
    (class, action, amount_band)
    (class, action)
    (action)
    global prior

Shrinkage means a bucket with 3 observations behaves like its parent, and a
bucket with 300 speaks for itself, with no thresholds to tune.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from scipy import stats

from taxonomy.canonical import Action, FailureClass

A = Action
FC = FailureClass

GLOBAL_PRIOR = 0.30

# ---------------------------------------------------------------------------
# DOMAIN PRIOR BOOK.  Coarse levels only.
#
# These come from the "right intervention" column of the failure taxonomy
# (plan.md §2.1) — public domain knowledge about how payment failures behave,
# the same knowledge the B2 rules baseline encodes. They are NOT the
# simulator's numbers: `sim/oracle.py` is unreachable from this package and
# tests/test_no_oracle_leak.py enforces it. They are deliberately coarse
# (five levels) and deliberately weak (a handful of pseudo-counts), so
# observed data overtakes them quickly and any error they carry is visible in
# the cold-start section of RESULTS.md rather than hidden.
# ---------------------------------------------------------------------------
NIL, LOW, MED, GOOD, HIGH = 0.02, 0.15, 0.35, 0.55, 0.75

PRIOR_BOOK: dict[tuple[FailureClass, Action], float] = {}


def _set(cls: FailureClass, mapping: dict[Action, float]) -> None:
    for action, p in mapping.items():
        PRIOR_BOOK[(cls, action)] = p


# Retry-safe, resolves on its own: retry works, messaging is wasted effort.
_set(
    FC.TRANSIENT_TIMEOUT,
    {
        A.RETRY_NOW: HIGH,
        A.RETRY_SCHEDULED: HIGH,
        A.RETRY_ON_INFLOW: GOOD,
        A.SWITCH_METHOD_PROMPT: MED,
        A.REFRESH_INSTRUMENT: LOW,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)
# Retry-safe but TIME-TARGETED: the money has to arrive first.
_set(
    FC.INSUFFICIENT_FUNDS,
    {
        A.RETRY_NOW: LOW,
        A.RETRY_SCHEDULED: MED,
        A.RETRY_ON_INFLOW: GOOD,
        A.SWITCH_METHOD_PROMPT: MED,
        A.REFRESH_INSTRUMENT: NIL,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)
# One retry after a cooldown, then an alternate method.
_set(
    FC.ISSUER_DECLINE_SOFT,
    {
        A.RETRY_NOW: LOW,
        A.RETRY_SCHEDULED: MED,
        A.RETRY_ON_INFLOW: MED,
        A.SWITCH_METHOD_PROMPT: GOOD,
        A.REFRESH_INSTRUMENT: MED,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)
# NEVER retry. Alternate method only.
_set(
    FC.ISSUER_DECLINE_HARD,
    {
        A.RETRY_NOW: NIL,
        A.RETRY_SCHEDULED: NIL,
        A.RETRY_ON_INFLOW: NIL,
        A.SWITCH_METHOD_PROMPT: GOOD,
        A.REFRESH_INSTRUMENT: LOW,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)
# The user never approved: re-send with a FRESH session, don't re-present.
_set(
    FC.AUTH_NOT_COMPLETED,
    {
        A.RETRY_NOW: LOW,
        A.RETRY_SCHEDULED: LOW,
        A.RETRY_ON_INFLOW: LOW,
        A.SWITCH_METHOD_PROMPT: MED,
        A.REFRESH_INSTRUMENT: NIL,
        A.SEND_PAYMENT_LINK: GOOD,
        A.SEND_REMINDER: MED,
        A.ESCALATE_HUMAN: MED,
    },
)
_set(
    FC.USER_ABANDONED,
    {
        A.RETRY_NOW: LOW,
        A.RETRY_SCHEDULED: LOW,
        A.RETRY_ON_INFLOW: LOW,
        A.SWITCH_METHOD_PROMPT: MED,
        A.REFRESH_INSTRUMENT: NIL,
        A.SEND_PAYMENT_LINK: GOOD,
        A.SEND_REMINDER: MED,
        A.ESCALATE_HUMAN: LOW,
    },
)
# Token/mandate is dead: refresh it, don't re-present it.
_set(
    FC.INSTRUMENT_EXPIRED,
    {
        A.RETRY_NOW: NIL,
        A.RETRY_SCHEDULED: NIL,
        A.RETRY_ON_INFLOW: NIL,
        A.SWITCH_METHOD_PROMPT: GOOD,
        A.REFRESH_INSTRUMENT: GOOD,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)
_set(
    FC.MANDATE_ISSUE,
    {
        A.RETRY_NOW: LOW,
        A.RETRY_SCHEDULED: LOW,
        A.RETRY_ON_INFLOW: LOW,
        A.SWITCH_METHOD_PROMPT: MED,
        A.REFRESH_INSTRUMENT: GOOD,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)
# Risk engine said no. A human can clear it; nothing automated will.
_set(
    FC.RISK_BLOCK,
    {
        A.RETRY_NOW: NIL,
        A.RETRY_SCHEDULED: NIL,
        A.RETRY_ON_INFLOW: NIL,
        A.SWITCH_METHOD_PROMPT: LOW,
        A.REFRESH_INSTRUMENT: NIL,
        A.SEND_PAYMENT_LINK: LOW,
        A.SEND_REMINDER: NIL,
        A.ESCALATE_HUMAN: GOOD,
    },
)
# Our side or the PSP's: fix and retry after a cooldown.
_set(
    FC.TECHNICAL_ERROR,
    {
        A.RETRY_NOW: MED,
        A.RETRY_SCHEDULED: GOOD,
        A.RETRY_ON_INFLOW: MED,
        A.SWITCH_METHOD_PROMPT: MED,
        A.REFRESH_INSTRUMENT: LOW,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)
# We do not know why it failed. Assume little, and let the gate refuse to
# re-present the instrument (G-UNKNOWN).
_set(
    FC.UNKNOWN,
    {
        A.RETRY_NOW: LOW,
        A.RETRY_SCHEDULED: LOW,
        A.RETRY_ON_INFLOW: LOW,
        A.SWITCH_METHOD_PROMPT: MED,
        A.REFRESH_INSTRUMENT: LOW,
        A.SEND_PAYMENT_LINK: MED,
        A.SEND_REMINDER: LOW,
        A.ESCALATE_HUMAN: MED,
    },
)


@dataclass(frozen=True, slots=True)
class Estimate:
    """A calibrated probability with the uncertainty attached to it."""

    p: float
    lo: float
    hi: float
    trials: int  # observations at the most specific level that fired
    level: str  # which hierarchy level supplied the evidence

    @property
    def ci_width(self) -> float:
        return self.hi - self.lo


def amount_band(amount_paise: int, edges: list[int]) -> str:
    for i, edge in enumerate(edges):
        if amount_paise < edge:
            return f"b{i}"
    return f"b{len(edges)}"


@dataclass
class BetaBinomialModel:
    """Counter pairs at every hierarchy level, plus shrinkage between them."""

    prior_strength: float = 8.0
    class_prior_strength: float = 24.0
    credible_mass: float = 0.90
    counts: dict[str, list[float]] = field(default_factory=dict)

    # -- keys --------------------------------------------------------------

    @staticmethod
    def _k_action(a: Action) -> str:
        return f"a|{a.value}"

    @staticmethod
    def _k_class_action(c: FailureClass, a: Action) -> str:
        return f"ca|{c.value}|{a.value}"

    @staticmethod
    def _k_band(c: FailureClass, a: Action, band: str) -> str:
        return f"cab|{c.value}|{a.value}|{band}"

    @staticmethod
    def _k_ctx(c: FailureClass, a: Action, band: str, ctx: str) -> str:
        return f"cabx|{c.value}|{a.value}|{band}|{ctx}"

    def _get(self, key: str) -> tuple[float, float]:
        s, f = self.counts.get(key, (0.0, 0.0))
        return s, f

    # -- inference ---------------------------------------------------------

    def estimate(
        self,
        cls: FailureClass,
        action: Action,
        band: str,
        ctx: str = "-",
    ) -> Estimate:
        if action is Action.STOP:
            return Estimate(0.0, 0.0, 0.0, 0, "stop")

        # Level 0: the domain prior book, weakly held.
        p = PRIOR_BOOK.get((cls, action), GLOBAL_PRIOR)
        level, trials = "prior", 0
        strength = self.class_prior_strength

        for key, name in (
            (self._k_action(action), "action"),
            (self._k_class_action(cls, action), "class_action"),
            (self._k_band(cls, action, band), "band"),
            (self._k_ctx(cls, action, band, ctx), "context"),
        ):
            s, f = self._get(key)
            n = s + f
            if n > 0:
                # Shrink this level's observations toward the parent estimate.
                p = (s + strength * p) / (n + strength)
                level, trials = name, int(n)
            strength = self.prior_strength

        # Credible interval at the level that actually fired.
        a_post = p * (trials + self.prior_strength) + 1e-9
        b_post = (1.0 - p) * (trials + self.prior_strength) + 1e-9
        tail = (1.0 - self.credible_mass) / 2.0
        lo = float(stats.beta.ppf(tail, a_post, b_post))
        hi = float(stats.beta.ppf(1.0 - tail, a_post, b_post))
        return Estimate(float(min(0.999, max(0.001, p))), lo, hi, trials, level)

    def sample(self, cls: FailureClass, action: Action, band: str, ctx: str, rng) -> float:
        """Thompson draw from the posterior — used for exploration (plan.md §8)."""
        if action is Action.STOP:
            return 0.0
        est = self.estimate(cls, action, band, ctx)
        n = est.trials + self.prior_strength
        return float(rng.beta(max(1e-6, est.p * n), max(1e-6, (1 - est.p) * n)))

    # -- learning ----------------------------------------------------------

    def update(
        self,
        cls: FailureClass,
        action: Action,
        band: str,
        ctx: str,
        success: bool,
        weight: float = 1.0,
    ) -> None:
        """Record one resolved outcome at every level of the hierarchy.

        `weight` exists for censoring (plan.md §8.3): a decision still inside
        the attribution window must NOT be counted as a failure, or slow
        actions like RETRY_ON_INFLOW get systematically under-learned — which
        is precisely the action the whole thesis rests on.
        """
        if action is Action.STOP or weight <= 0:
            return
        for key in (
            self._k_action(action),
            self._k_class_action(cls, action),
            self._k_band(cls, action, band),
            self._k_ctx(cls, action, band, ctx),
        ):
            s, f = self.counts.get(key, (0.0, 0.0))
            self.counts[key] = [s + weight, f] if success else [s, f + weight]

    # -- persistence -------------------------------------------------------

    def to_json(self) -> str:
        return json.dumps({"prior_strength": self.prior_strength, "counts": self.counts})

    @classmethod
    def from_json(cls, blob: str) -> BetaBinomialModel:
        d = json.loads(blob)
        m = cls(prior_strength=d.get("prior_strength", 8.0))
        m.counts = {k: list(v) for k, v in d["counts"].items()}
        return m

    def total_observations(self) -> int:
        return int(sum(s + f for k, (s, f) in self.counts.items() if k.startswith("a|")))


def ece(probs: list[float], outcomes: list[int], n_bins: int = 10) -> float:
    """Expected calibration error — the model metric that actually matters."""
    if not probs:
        return 0.0
    total, err = len(probs), 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi or (b == n_bins - 1 and p == 1.0))]
        if not idx:
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(outcomes[i] for i in idx) / len(idx)
        err += (len(idx) / total) * abs(acc - conf)
    return err


def brier(probs: list[float], outcomes: list[int]) -> float:
    if not probs:
        return 0.0
    return sum((p - o) ** 2 for p, o in zip(probs, outcomes, strict=True)) / len(probs)


def log_loss(probs: list[float], outcomes: list[int], eps: float = 1e-9) -> float:
    if not probs:
        return 0.0
    tot = 0.0
    for p, o in zip(probs, outcomes, strict=True):
        p = min(1 - eps, max(eps, p))
        tot -= math.log(p) if o else math.log(1 - p)
    return tot / len(probs)
