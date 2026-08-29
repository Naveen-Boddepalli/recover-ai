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
