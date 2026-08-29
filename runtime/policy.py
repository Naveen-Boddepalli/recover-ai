"""Policy interface — the seam the baseline ladder plugs into (plan.md §12.2).

Every rung of the ladder (B0 no-intervention, B1 blind retry, B2 industry
rules, B3 RecoverAI, B4 oracle) implements this one method, so all five run
through the *same* engine, the same executor, the same clock and the same
attribution window. If the baselines ran through a different code path, the
comparison would be measuring the code path.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent.decide import Decision
from agent.features import DecisionContext


@runtime_checkable
class Policy(Protocol):
    name: str

    def decide(self, ctx: DecisionContext) -> Decision:
        """Return a decision. May be STOP. Must never return None."""
        ...

    def observe(self, pending, success: bool) -> None:
        """Optional hook: a determined outcome. Learning policies use it."""
        ...
