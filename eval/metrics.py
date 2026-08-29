"""Evaluation metrics (plan.md §12.3).

Kept deliberately separate from `agent/` so nothing here can leak into a
decision. Classification metrics live here too — the ONE place precision /
recall / F1 legitimately apply is normalising messy error strings, not
"predicting" a failure class the gateway already handed us.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    label: str
    support: int
    precision: float
    recall: float
    f1: float


def prf1(y_true: list[str], y_pred: list[str]) -> dict[str, ClassMetrics]:
    """Per-class precision / recall / F1."""
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()
    for t, p in zip(y_true, y_pred, strict=True):
        support[t] += 1
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    out: dict[str, ClassMetrics] = {}
    for label in sorted(set(y_true) | set(y_pred)):
        p_den = tp[label] + fp[label]
        r_den = tp[label] + fn[label]
        precision = tp[label] / p_den if p_den else 0.0
        recall = tp[label] / r_den if r_den else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out[label] = ClassMetrics(label, support[label], precision, recall, f1)
    return out


def macro_f1(per_class: dict[str, ClassMetrics]) -> float:
    """Unweighted mean over classes that actually occur in the truth."""
    present = [m for m in per_class.values() if m.support > 0]
    return sum(m.f1 for m in present) / len(present) if present else 0.0


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def format_prf1_table(per_class: dict[str, ClassMetrics]) -> str:
    lines = [f"{'class':<22}{'support':>9}{'prec':>8}{'recall':>8}{'F1':>8}"]
    for m in sorted(per_class.values(), key=lambda m: -m.support):
        lines.append(f"{m.label:<22}{m.support:>9}{m.precision:>8.3f}{m.recall:>8.3f}{m.f1:>8.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Experiment metrics: lift, calibration, regret (plan.md §12.3)
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402


@dataclass(frozen=True, slots=True)
class LiftResult:
    """Incremental recovery vs. the holdout — the ONLY honest headline.

    Gross recovery rate counts customers who would have paid anyway. Everything
    reported here is a difference against an arm that received no intervention
    at all.
    """

    label: str
    n_treatment: int
    n_holdout: int
    rate_treatment: float
    rate_holdout: float
    lift: float
    lift_lo: float
    lift_hi: float
    incremental_paise: int
    incremental_lo_paise: int
    incremental_hi_paise: int
    value_treatment_paise: int = 0
    value_holdout_paise: int = 0
    stranded_treatment_paise: int = 0

    @property
    def detectable(self) -> bool:
        """False when the CI crosses zero.

        Publishing these as "no detectable lift" is a credibility win, not a
        loss (plan.md §12.1).
        """
        return not (self.lift_lo <= 0.0 <= self.lift_hi)


def bootstrap_diff_ci(
    treat: np.ndarray,
    hold: np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """(point estimate, lo, hi) for mean(treat) − mean(hold).

    Resamples each arm independently with replacement — the arms are separate
    populations of customers, not paired observations.
    """
    rng = rng or np.random.default_rng(0)
    if len(treat) == 0 or len(hold) == 0:
        return 0.0, 0.0, 0.0
    point = float(treat.mean() - hold.mean())
    idx_t = rng.integers(0, len(treat), size=(n_resamples, len(treat)))
    idx_h = rng.integers(0, len(hold), size=(n_resamples, len(hold)))
    diffs = treat[idx_t].mean(axis=1) - hold[idx_h].mean(axis=1)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def compute_lift(
    rows: list[dict],
    label: str = "ALL",
    n_resamples: int = 2000,
    rng: np.random.Generator | None = None,
) -> LiftResult:
    """`rows` are chain_outcomes dicts: arm, recovered, amount_paise, recovered_paise."""
    t = [r for r in rows if r["arm"] == "treatment"]
    h = [r for r in rows if r["arm"] == "holdout"]
    if not t or not h:
        return LiftResult(label, len(t), len(h), 0, 0, 0, 0, 0, 0, 0, 0)

    t_rec = np.array([float(r["recovered"]) for r in t])
    h_rec = np.array([float(r["recovered"]) for r in h])
    lift, lo, hi = bootstrap_diff_ci(t_rec, h_rec, n_resamples, rng=rng)

    # Value-weighted: recovered rupees per rupee stranded, differenced across
    # arms then scaled back onto the treatment arm's stranded value. This is
    # the "incremental ₹" headline.
    t_val = np.array([r["recovered_paise"] / max(1, r["amount_paise"]) for r in t])
    h_val = np.array([r["recovered_paise"] / max(1, r["amount_paise"]) for r in h])
    vdiff, vlo, vhi = bootstrap_diff_ci(t_val, h_val, n_resamples, rng=rng)
    stranded_t = sum(r["amount_paise"] for r in t)

    return LiftResult(
        label=label,
        n_treatment=len(t),
        n_holdout=len(h),
        rate_treatment=float(t_rec.mean()),
        rate_holdout=float(h_rec.mean()),
        lift=lift,
        lift_lo=lo,
        lift_hi=hi,
        incremental_paise=int(vdiff * stranded_t),
        incremental_lo_paise=int(vlo * stranded_t),
        incremental_hi_paise=int(vhi * stranded_t),
        value_treatment_paise=sum(r["recovered_paise"] for r in t),
        value_holdout_paise=sum(r["recovered_paise"] for r in h),
        stranded_treatment_paise=stranded_t,
    )


def reliability_curve(
    probs: list[float], outcomes: list[int], n_bins: int = 10
) -> list[tuple[float, float, float, int]]:
    """(bin_centre, mean_predicted, observed_frequency, n) per bin.

    The reliability diagram is the headline model metric, not AUC. An EV rule
    consumes probabilities as quantities: a model with excellent ranking and
    poor calibration produces systematically wrong EVs and therefore wrong
    STOP decisions.
    """
    out = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        out.append(
            (
                (lo + hi) / 2,
                sum(probs[i] for i in idx) / len(idx),
                sum(outcomes[i] for i in idx) / len(idx),
                len(idx),
            )
        )
    return out


def auc(probs: list[float], outcomes: list[int]) -> float:
    """Ranking quality. Reported as SECONDARY — see reliability_curve."""
    pos = [p for p, o in zip(probs, outcomes, strict=True) if o == 1]
    neg = [p for p, o in zip(probs, outcomes, strict=True) if o == 0]
    if not pos or not neg:
        return 0.5
    order = np.argsort(np.array(probs))
    ranks = np.empty(len(probs), dtype=float)
    ranks[order] = np.arange(1, len(probs) + 1)
    # Average ranks for ties, so a constant predictor scores 0.5 not 1.0.
    p_arr = np.array(probs)
    for val in np.unique(p_arr):
        mask = p_arr == val
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    s = ranks[np.array(outcomes) == 1].sum()
    n1, n0 = len(pos), len(neg)
    return float((s - n1 * (n1 + 1) / 2) / (n1 * n0))


def mean_ci(values: list[float], alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean ± CI across SEEDS. Never report a single lucky run (plan.md §11)."""
    if not values:
        return 0.0, 0.0, 0.0
    a = np.array(values, dtype=float)
    m = float(a.mean())
    if len(a) < 2:
        return m, m, m
    se = float(a.std(ddof=1) / np.sqrt(len(a)))
    z = 1.96
    return m, m - z * se, m + z * se


def headroom_captured(b2: float, b3: float, b4: float) -> float | None:
    """Where B3 lands between a competent rules baseline and the oracle ceiling.

    `(B3 − B2) / (B4 − B2)`. Capturing 55% of the achievable headroom over a
    real baseline is a far more credible claim than a large number against a
    strawman (plan.md §12.2).
    """
    denom = b4 - b2
    if abs(denom) < 1e-9:
        return None
    return (b3 - b2) / denom
