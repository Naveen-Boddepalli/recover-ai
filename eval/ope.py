"""Off-policy evaluation: IPS, SNIPS, doubly-robust (plan.md §8.2).

The problem this solves is the one that quietly ruins most "our agent learns
from outcomes" claims: **you only ever observe outcomes for actions you took.**
If the policy never retries a balance shortfall immediately, it never learns
that action's true rate, and its learned table is self-confirming.

Logged propensities fix it. With `P(chosen action | policy, context)` recorded
on every decision, the value of a *different* policy can be estimated from the
same logs without ever running it:

    IPS    V̂(π) = (1/n) Σ  1{aᵢ = π(xᵢ)} / pᵢ · rᵢ
    SNIPS  same, normalised by Σ of the weights — biased but far lower variance
    DR     V̂(π) = (1/n) Σ [ q̂(xᵢ, π(xᵢ)) + 1{aᵢ=π(xᵢ)}/pᵢ · (rᵢ − q̂(xᵢ, aᵢ)) ]

`q̂` comes free: the logged candidate-EV table already holds a model estimate
of every action's value in that exact context.

**This cannot be added retroactively.** If the propensity was not written at
decision time, the information is gone.

**Scope: first decisions only.** Importance weighting assumes the context
distribution does not depend on the policy. That does not hold across a whole
recovery campaign — a policy whose first action fails generates a second
decision, so a more persistent policy produces *more* contexts, and later
contexts are its own doing. Restricting the estimator to the FIRST decision on
each chain restores the assumption exactly: that context is the failure itself,
produced by the world before any policy acted, so it is identical no matter
which policy is running. Everything below is therefore an estimate of
per-first-decision value, and the actual figures it is cross-checked against
are computed the same way.

Honesty requirement: importance weighting is only valid where the logging
policy had a real chance of taking the target's action. Every estimate here
therefore reports an **effective sample size** and an **overlap rate**, and is
marked unreliable when they are poor. An OPE number without an ESS beside it
is not evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

#: Importance weights above this are clipped. Unclipped IPS on a near-greedy
#: logging policy is dominated by a handful of enormous weights.
DEFAULT_CLIP = 50.0
MIN_ESS = 30.0
MIN_OVERLAP = 0.02


@dataclass(frozen=True, slots=True)
class OPEResult:
    policy: str
    n: int
    n_matched: int
    overlap_rate: float
    ips_paise: float
    snips_paise: float
    dr_paise: float
    ess: float
    clipped_fraction: float

    @property
    def reliable(self) -> bool:
        """Whether these numbers should be quoted at all."""
        return self.ess >= MIN_ESS and self.overlap_rate >= MIN_OVERLAP

    @property
    def verdict(self) -> str:
        if self.reliable:
            return "reliable"
        if self.overlap_rate < MIN_OVERLAP:
            return (
                f"UNRELIABLE (overlap {self.overlap_rate:.1%} — logging policy rarely tried this)"
            )
        return f"UNRELIABLE (ESS {self.ess:.0f} — a few weights dominate)"


@dataclass(frozen=True, slots=True)
class LogRecord:
    decision_id: str
    chosen_action: str
    propensity: float
    reward_paise: float
    q_hat: dict[str, float]  # action -> logged EV estimate in this context


#: The first decision on each chain — the only contexts whose distribution is
#: policy-independent. See the module docstring.
FIRST_DECISIONS_SQL = """
  SELECT d.decision_id, d.chosen_action, d.propensity, d.candidate_evs,
         r.reward_paise
  FROM recovery_decisions d
  JOIN decision_rewards r ON r.decision_id = d.decision_id
  JOIN (SELECT root_attempt_id, MIN(decided_at) t
        FROM recovery_decisions GROUP BY root_attempt_id) f
    ON f.root_attempt_id = d.root_attempt_id AND f.t = d.decided_at
  WHERE r.censored = 0
"""


def load_logs(conn) -> list[LogRecord]:
    rows = conn.execute(FIRST_DECISIONS_SQL).fetchall()
    out = []
    for r in rows:
        # q̂ must estimate the SAME quantity as the logged reward. The reward is
        # (v_net if recovered else 0) − execution cost, so q̂ is the model's
        # expected value component minus execution cost — NOT the full EV,
        # which also nets off harm and opportunity cost. Mixing the two makes
        # the doubly-robust estimate systematically low.
        q = {
            c["action"]: float(c["value_paise"]) - float(c["exec_cost_paise"])
            for c in json.loads(r["candidate_evs"])
        }
        out.append(
            LogRecord(
                decision_id=r["decision_id"],
                chosen_action=r["chosen_action"],
                propensity=max(1e-6, float(r["propensity"])),
                reward_paise=float(r["reward_paise"]),
                q_hat=q,
            )
        )
    return out


def load_shadow(conn, policy: str) -> dict[str, str]:
    return {
        r["decision_id"]: r["action"]
        for r in conn.execute(
            "SELECT decision_id, action FROM shadow_choices WHERE policy=?", (policy,)
        )
    }


def evaluate(
    logs: list[LogRecord],
    target: dict[str, str],
    policy_name: str,
    clip: float = DEFAULT_CLIP,
) -> OPEResult:
    """Estimate the per-decision value of `target` from logs of another policy."""
    if not logs:
        return OPEResult(policy_name, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    weights, rewards, dr_terms, matched, clipped = [], [], [], 0, 0
    for rec in logs:
        want = target.get(rec.decision_id)
        if want is None:
            continue
        q_target = rec.q_hat.get(want, 0.0)
        if want == rec.chosen_action:
            matched += 1
            w = 1.0 / rec.propensity
            if w > clip:
                w, clipped = clip, clipped + 1
            weights.append(w)
            rewards.append(rec.reward_paise)
            dr_terms.append(
                q_target + w * (rec.reward_paise - rec.q_hat.get(rec.chosen_action, 0.0))
            )
        else:
            weights.append(0.0)
            rewards.append(0.0)
            # DR still contributes the model's estimate for the unmatched arm —
            # that is exactly what makes it doubly robust.
            dr_terms.append(q_target)

    n = len(weights)
    if n == 0:
        return OPEResult(policy_name, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    w = np.array(weights)
    r = np.array(rewards)
    ips = float((w * r).sum() / n)
    snips = float((w * r).sum() / w.sum()) if w.sum() > 0 else 0.0
    dr = float(np.mean(dr_terms))
    ess = float((w.sum() ** 2) / (w**2).sum()) if (w**2).sum() > 0 else 0.0
    return OPEResult(
        policy=policy_name,
        n=n,
        n_matched=matched,
        overlap_rate=matched / n,
        ips_paise=ips,
        snips_paise=snips,
        dr_paise=dr,
        ess=ess,
        clipped_fraction=clipped / max(1, matched),
    )


def actual_value_per_decision(conn) -> float:
    """Ground truth from a real run, for cross-checking the OPE estimates.

    If OPE recovers the number an actual run produced, the OPE is validated —
    and a validated OPE is a stronger result than either number alone.
    """
    row = conn.execute(
        "SELECT AVG(r.reward_paise) v "
        "FROM recovery_decisions d "
        "JOIN decision_rewards r ON r.decision_id = d.decision_id "
        "JOIN (SELECT root_attempt_id, MIN(decided_at) t "
        "      FROM recovery_decisions GROUP BY root_attempt_id) f "
        "  ON f.root_attempt_id = d.root_attempt_id AND f.t = d.decided_at "
        "WHERE r.censored = 0"
    ).fetchone()
    return float(row["v"] or 0.0)


def format_ope_table(results: list[OPEResult], actuals: dict[str, float]) -> str:
    lines = [
        f"{'policy':<22}{'IPS':>12}{'SNIPS':>12}{'DR':>12}{'actual':>12}"
        f"{'ESS':>8}{'overlap':>9}  verdict"
    ]
    for res in results:
        act = actuals.get(res.policy)
        lines.append(
            f"{res.policy:<22}{res.ips_paise / 100:>12,.0f}{res.snips_paise / 100:>12,.0f}"
            f"{res.dr_paise / 100:>12,.0f}"
            f"{(f'{act / 100:,.0f}' if act is not None else '—'):>12}"
            f"{res.ess:>8.0f}{res.overlap_rate:>9.1%}  {res.verdict}"
        )
    return "\n".join(lines)
