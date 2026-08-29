"""Learning from outcomes, with censoring handled (plan.md §8.3).

The trap this module exists to avoid:

    A recovery can land on day 6. If a decision that has not yet resolved is
    counted as a FAILURE, every slow action is systematically under-learned —
    and the slowest action here is RETRY_ON_INFLOW, which is precisely the one
    the entire thesis depends on. The agent would teach itself that waiting for
    payday does not work.

So an outcome is only ever fed to the model once it is *determined*:

    resolved success   -> update(success=True)
    resolved failure   -> update(success=False)   (window elapsed, no recovery)
    still in window    -> CENSORED, not learned   (weight 0)

`censored` is tracked and reported, because a learner that silently drops 20%
of its data is a different animal from one that drops 2%.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.model import BetaBinomialModel
from taxonomy.canonical import Action, FailureClass


@dataclass(slots=True)
class PendingOutcome:
    """A decision awaiting a determined outcome."""

    decision_id: str
    root_attempt_id: str
    canonical_class: FailureClass
    action: Action
    amount_band: str
    context_bucket: str
    decided_at: int
    resolve_at: int
    p_predicted: float
    propensity: float
    exploration: bool
    arm: str
    amount_paise: int
    v_net_paise: int
    ev_paise: int
    cost_paise: int = 0
    resolved: bool = False
    success: bool = False
    censored: bool = False


@dataclass
class Learner:
    model: BetaBinomialModel
    counts: dict[str, int] = field(
        default_factory=lambda: {"resolved_success": 0, "resolved_failure": 0, "censored": 0}
    )
    #: (predicted p, realised outcome) for every DETERMINED decision — the
    #: input to the reliability diagram, ECE, Brier and log-loss.
    calibration: list[tuple[float, int]] = field(default_factory=list)

    def resolve(self, pending: PendingOutcome, success: bool) -> None:
        if pending.resolved:
            return
        pending.resolved = True
        pending.success = success
        self.model.update(
            pending.canonical_class,
            pending.action,
            pending.amount_band,
            pending.context_bucket,
            success,
        )
        self.counts["resolved_success" if success else "resolved_failure"] += 1
        self.calibration.append((pending.p_predicted, int(success)))

    def censor(self, pending: PendingOutcome) -> None:
        """Still inside the attribution window when the run ended.

        NOT a failure. Weight zero. Counted so the censoring rate is visible.
        """
        if pending.resolved:
            return
        pending.resolved = True
        pending.censored = True
        self.counts["censored"] += 1

    @property
    def censoring_rate(self) -> float:
        total = sum(self.counts.values())
        return self.counts["censored"] / total if total else 0.0
