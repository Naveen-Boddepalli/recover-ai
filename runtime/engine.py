"""Campaign engine: the loop that turns decisions into measured outcomes.

This is the harness, not the agent. It is allowed to see the world (it has to
resolve outcomes); the agent is not, and never receives anything from `sim/`
except the observable rows it would get from a real gateway.

One failure's life, as a job graph on virtual time:

    failure at t0
      ├─ organic job      at t0 + (hidden draw)   -- fires only if unresolved
      ├─ close  job       at t0 + attribution_window
      └─ decide job       at t0 + 60              -- treatment arm only
            └─ execute job at decision.scheduled_for
                  └─ resolve job at settles_at (success) or
                                  at now + resolution delay (failure)
                        ├─ success -> settle, learn(True), cancel the rest
                        └─ failure -> learn(False), decide again if time remains

Holdout chains get only the organic and close jobs. That is the whole point:
they measure what would have happened anyway.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from agent.decide import Decision
from agent.features import FeatureStore, context_bucket
from agent.learner import Learner, PendingOutcome
from agent.normalizer import Normalizer, persist_classification
from runtime.money import assert_paise
from runtime.scheduler import Scheduler
from runtime.timeutil import DAY
from sim.clock import SimClock
from sim.executor import ExecResult, RecoveryChain, SimulatedPSP
from taxonomy.canonical import CONTACT_ACTIONS, RETRY_ACTIONS, Action, Arm, FailureClass

MAX_DECISIONS_PER_CHAIN = 8
DECIDE_AFTER_FAILURE_S = 60
RE_DECIDE_DELAY_S = 900


@dataclass
class RunResult:
    run_id: str
    policy_name: str
    seed: int
    n_failures: int
    n_decisions: int
    n_executions: int
    n_suppressed: int
    learner: Learner | None
    chains: dict[str, RecoveryChain] = field(default_factory=dict)
    censored: int = 0
    wall_seconds: float = 0.0
    normalizer_coverage: dict | None = None
    #: Where this run sat on the issuer-backpressure curve; None in the
    #: baseline world, where the mechanism is inert.
    backpressure: dict | None = None


def _ev_context(ctx) -> dict:
    """The scalars `expected_value` is a function of, for later re-derivation.

    Deliberately the MINIMUM set: everything else about a decision is either
    already on the row or irrelevant to EV. Kept in sync with the signature of
    `agent.ev.expected_value` and `CostModel.v_net`.
    """
    return {
        "amount_paise": int(ctx.amount_paise),
        "contribution_margin": float(ctx.contribution_margin),
        "rail": ctx.rail.value,
        "canonical_class": ctx.canonical_class.value,
        "n_prior_contacts": int(ctx.chain_contacts),
        "distress_score": float(ctx.distress_score),
        "days_to_inflow": int(ctx.days_to_inflow),
        "seconds_to_deadline": int(ctx.seconds_to_deadline),
    }


class RecoveryEngine:
    def __init__(
        self,
        conn,
        world,
        cfg: dict,
        policy,
        psp: SimulatedPSP,
        store: FeatureStore,
        normalizer: Normalizer,
        learner: Learner | None,
        clock: SimClock,
        rng: np.random.Generator,
        chains: dict[str, RecoveryChain] | None = None,
        shadow_policies: dict[str, object] | None = None,
    ) -> None:
        self.conn = conn
        self.world = world
        self.cfg = cfg
        self.policy = policy
        self.psp = psp
        self.store = store
        self.norm = normalizer
        self.learner = learner
        self.clock = clock
        self.rng = rng
        self.sched = Scheduler(conn)
        self.window_s = int(cfg["experiment"]["attribution_window_days"]) * DAY
        self.bands = list(cfg["model"]["amount_bands_paise"])
        self.link_window_s = int(cfg["schedule"]["link_response_window_s"])

        # Shared by reference so the B4 oracle baseline resolves the same
        # chain objects the engine is driving.
        self.chains: dict[str, RecoveryChain] = {} if chains is None else chains
        self.decisions: dict[str, Decision] = {}
        self.pendings: dict[str, PendingOutcome] = {}
        self.decision_ctx: dict[str, object] = {}
        self.chain_decisions: dict[str, int] = {}
        #: decision_id -> root, so resolving a chain can cancel the
        #: decision-scoped execute/resolve jobs too, not just the chain-scoped
        #: ones. Without this the job ledger under-reports cancellations.
        self.decision_root: dict[str, str] = {}
        self.attempt_rows: dict[str, dict] = {}
        self.n_decisions = 0
        self.n_executions = 0
        #: actions vetoed by the gate at execution time, after being approved
        #: at decision time — the TOCTOU counter
        self.n_suppressed = 0
        #: Target policies queried on each logged context WITHOUT side effects,
        #: so off-policy evaluation has something to score (plan.md §8.2).
        self.shadow_policies = shadow_policies or {}

    # -- setup -------------------------------------------------------------

    def _resolution_delay(self, action: Action) -> int:
        """How long until a FAILED action is known to have failed.

        A declined retry is definitive immediately. A message that will never
        convert is only known not to have converted once its response window
        has passed — which is exactly the delay that makes naive learners
        under-value slow actions.
        """
        if action in RETRY_ACTIONS or action is Action.REFRESH_INSTRUMENT:
            return 5
        if action is Action.ESCALATE_HUMAN:
            return 2 * DAY
        return self.link_window_s

    def seed_chains(self) -> None:
        rows = {
            r["attempt_id"]: dict(r)
            for r in self.conn.execute("SELECT * FROM payment_attempts WHERE status='failed'")
        }
        self.attempt_rows = rows
        for a in self.world.failures():
            row = rows[a.attempt_id]
            cls = self.norm.classify(row["psp"], row["rail"], row["psp_code"], row["psp_message"])
            persist_classification(self.conn, a.attempt_id, cls)
            if cls.canonical_class is FailureClass.INSUFFICIENT_FUNDS:
                self.store.note_nsf(row["customer_id"], row["attempted_at"])
            chain = self.psp.open_chain(
                root_attempt_id=a.attempt_id,
                order_id=a.order_id,
                customer_id=a.customer_id,
                merchant_id=a.merchant_id,
                instrument_token=a.instrument_token,
                rail=a.rail,
                psp=a.psp,
                amount_paise=a.amount_paise,
                true_class=a.true_class,
                arm=self.world.customers[a.customer_id].arm,
                failed_at=a.attempted_at,
            )
            self.chains[a.attempt_id] = chain
            self._classification = getattr(self, "_classification", {})
            self._classification[a.attempt_id] = cls

            if chain.organic_recovery_at is not None:
                self.sched.enqueue("organic", chain.root_attempt_id, chain.organic_recovery_at)
            self.sched.enqueue("close", chain.root_attempt_id, a.attempted_at + self.window_s)
            if chain.arm is Arm.TREATMENT:
                self.sched.enqueue(
                    "decide", chain.root_attempt_id, a.attempted_at + DECIDE_AFTER_FAILURE_S
                )

    # -- the loop ----------------------------------------------------------

    def run(self) -> RunResult:
        import time as _time

        t0 = _time.perf_counter()
        self.seed_chains()
        while True:
            nxt = self.sched.next_due_time()
            if nxt is None:
                break
            self.clock.advance_to(nxt)
            now = self.clock.now()
            jobs = self.sched.claim_due(now)
            if not jobs:
                break
            for job in jobs:
                try:
                    self._handle(job, now)
                finally:
                    self.sched.complete(job.job_id)

        # Anything still undetermined when the run ends is CENSORED, never a
        # failure (plan.md §8.3).
        censored = 0
        if self.learner is not None:
            for p in self.pendings.values():
                if not p.resolved:
                    self.learner.censor(p)
                    self._record_reward(p, False, censored=True)
                    censored += 1
        self._write_chain_outcomes()
        return RunResult(
            run_id=getattr(self, "run_id", "R-0"),
            policy_name=getattr(self.policy, "name", "unknown"),
            seed=self.world.seed,
            n_failures=len(self.chains),
            n_decisions=self.n_decisions,
            n_executions=self.n_executions,
            n_suppressed=self.n_suppressed,
            learner=self.learner,
            chains=self.chains,
            censored=censored,
            wall_seconds=_time.perf_counter() - t0,
        )

    def _handle(self, job, now: int) -> None:
        if job.kind == "decide":
            self._do_decide(job.ref_id, now)
        elif job.kind == "execute":
            self._do_execute(job.ref_id, now)
        elif job.kind == "resolve":
            self._do_resolve(job.ref_id, now, bool(job.payload.get("success")))
        elif job.kind == "organic":
            self._do_organic(job.ref_id, now)
        elif job.kind == "close":
            self._do_close(job.ref_id, now)

    # -- handlers ----------------------------------------------------------

    def _do_decide(self, root_id: str, now: int) -> None:
        chain = self.chains[root_id]
        if chain.resolved or now > chain.failed_at + self.window_s:
            return
        if self.chain_decisions.get(root_id, 0) >= MAX_DECISIONS_PER_CHAIN:
            return

        row = self.attempt_rows[root_id]
        cls = self._classification[root_id]
        ctx = self.store.build(
            row,
            cls,
            now=now,
            chain_retries=chain.retry_index,
            chain_contacts=chain.n_contacts,
            nsf_retries_done=chain.nsf_retries_done,
            in_flight_until=chain.in_flight_until,
            root_attempt_id=root_id,
        )
        decision = self.policy.decide(ctx)
        self.chain_decisions[root_id] = self.chain_decisions.get(root_id, 0) + 1
        self.n_decisions += 1
        self.decisions[decision.decision_id] = decision
        self.decision_root[decision.decision_id] = root_id
        self.decision_ctx[decision.decision_id] = ctx
        self._persist_decision(decision, ctx)
        self._record_oracle_view(decision, ctx, chain, now)
        self._record_shadow_choices(decision, ctx)

        if decision.chosen_action is Action.STOP:
            return
        self.sched.enqueue(
            "execute",
            decision.decision_id,
            decision.scheduled_for or now,
            {"root": root_id},
        )

    def _do_execute(self, decision_id: str, now: int) -> None:
        decision = self.decisions[decision_id]
        chain = self.chains[decision.root_attempt_id]
        if chain.resolved:
            return
        action = decision.chosen_action

        # Re-gate at EXECUTION time against FRESH counters. Hours have passed
        # since the decision; other actions on this customer have landed and a
        # kill switch must be honoured within one tick. Without this, two
        # messages that were each legal when planned can breach the frequency
        # cap when they actually send.
        row = self.attempt_rows[decision.root_attempt_id]
        cls = self._classification[decision.root_attempt_id]
        ctx = self.store.build(
            row,
            cls,
            now=now,
            chain_retries=chain.retry_index,
            chain_contacts=chain.n_contacts,
            nsf_retries_done=chain.nsf_retries_done,
            in_flight_until=chain.in_flight_until,
            root_attempt_id=decision.root_attempt_id,
        )
        self.decision_ctx[decision_id] = ctx
        verdict = self.policy.recheck(ctx, action, now)
        if not verdict.allowed:
            self.n_suppressed += 1
            self.conn.execute(
                "UPDATE recovery_decisions SET gate_verdict=? WHERE decision_id=?",
                (f"vetoed_at_execution:{verdict.veto_rule}", decision_id),
            )
            # The chain is not abandoned: decide again with the fresh counters.
            if (
                now <= chain.failed_at + self.window_s
                and self.chain_decisions.get(chain.root_attempt_id, 0) < MAX_DECISIONS_PER_CHAIN
            ):
                self.sched.enqueue("decide", chain.root_attempt_id, now + RE_DECIDE_DELAY_S)
            return

        result = self.psp.execute(
            decision_id, chain, action, at=now, slot=decision.scheduled_for or now
        )
        self.n_executions += 1
        if action in RETRY_ACTIONS:
            self.store.note_retry(chain.instrument_token, now)
            if ctx.canonical_class is FailureClass.INSUFFICIENT_FUNDS:
                chain.nsf_retries_done += 1
        if action in CONTACT_ACTIONS:
            self.store.note_contact(chain.customer_id, now)
            self.conn.execute(
                "INSERT INTO contact_log (customer_id, channel, sent_at, template_id) "
                "VALUES (?,?,?,?)",
                (chain.customer_id, "sms", now, f"tpl_{ctx.canonical_class.value.lower()}"),
            )
        self._bump_retry_budget(chain, action, now)

        if self.learner is not None:
            self.pendings[decision_id] = PendingOutcome(
                decision_id=decision_id,
                root_attempt_id=chain.root_attempt_id,
                canonical_class=ctx.canonical_class,
                action=action,
                amount_band=ctx.amount_band_key(self.bands),
                context_bucket=context_bucket(ctx, action),
                decided_at=decision.decided_at,
                resolve_at=result.settles_at or (now + self._resolution_delay(action)),
                p_predicted=decision.p_success,
                propensity=decision.propensity,
                exploration=decision.exploration,
                arm=ctx.arm,
                amount_paise=ctx.amount_paise,
                v_net_paise=chain.amount_paise,
                ev_paise=decision.ev_paise,
                cost_paise=result.cost_paise,
            )

        if result.result is ExecResult.SUCCESS and result.settles_at is not None:
            self.sched.enqueue(
                "resolve",
                decision_id,
                result.settles_at,
                {"success": True, "execution_id": result.execution_id},
            )
        elif result.result is ExecResult.SUPPRESSED:
            return
        else:
            self.sched.enqueue(
                "resolve",
                decision_id,
                now + self._resolution_delay(action),
                {"success": False},
            )

    def _do_resolve(self, decision_id: str, now: int, success: bool) -> None:
        decision = self.decisions[decision_id]
        chain = self.chains[decision.root_attempt_id]
        pending = self.pendings.get(decision_id)

        within_window = now <= chain.failed_at + self.window_s
        if success and not chain.resolved and within_window:
            exec_row = self.conn.execute(
                "SELECT execution_id FROM recovery_executions WHERE decision_id=? "
                "ORDER BY executed_at DESC LIMIT 1",
                (decision_id,),
            ).fetchone()
            if exec_row is not None:
                self.psp.settle(chain, exec_row["execution_id"], decision.chosen_action, now)
                self._cancel_chain_jobs(chain.root_attempt_id)
            if pending is not None:
                if self.learner is not None:
                    self.learner.resolve(pending, True)
                self._record_reward(pending, True)
            return

        # A success that lands OUTSIDE the attribution window does not count as
        # a recovery — that is what the window means (plan.md §21.7).
        if pending is not None:
            determined = bool(success and within_window)
            if self.learner is not None:
                self.learner.resolve(pending, determined)
            self._record_reward(pending, determined)

        still_open = not chain.resolved and within_window
        if (
            still_open
            and self.chain_decisions.get(chain.root_attempt_id, 0) < MAX_DECISIONS_PER_CHAIN
        ):
            # The campaign continues: one failed action is not the end of the
            # chain, it is new information for the next decision.
            self.sched.enqueue("decide", chain.root_attempt_id, now + RE_DECIDE_DELAY_S)

    def _do_organic(self, root_id: str, now: int) -> None:
        chain = self.chains[root_id]
        if chain.resolved:
            return
        self.psp.settle_organic(chain, now)
        self._cancel_chain_jobs(root_id)

    def _cancel_chain_jobs(self, root_id: str) -> None:
        """Cancel everything queued against a chain, including the jobs keyed
        by decision_id rather than by chain root."""
        self.sched.cancel_for_ref(root_id)
        for did, root in self.decision_root.items():
            if root == root_id:
                self.sched.cancel_for_ref(did)

    def _do_close(self, root_id: str, now: int) -> None:
        self._cancel_chain_jobs(root_id)

    # -- persistence -------------------------------------------------------

    def _bump_retry_budget(self, chain: RecoveryChain, action: Action, now: int) -> None:
        if action not in RETRY_ACTIONS:
            return
        window_start = (now // (30 * DAY)) * (30 * DAY)
        self.conn.execute(
            "INSERT INTO retry_budget (instrument_token, window_start, attempts_used, network) "
            "VALUES (?,?,1,?) ON CONFLICT(instrument_token, window_start) "
            "DO UPDATE SET attempts_used = attempts_used + 1",
            (chain.instrument_token, window_start, chain.rail.value),
        )

    def _persist_decision(self, d: Decision, ctx) -> None:
        assert_paise(d.ev_paise)
        self.conn.execute(
            "INSERT INTO recovery_decisions (decision_id, run_id, attempt_id, root_attempt_id, "
            "decided_at, chosen_action, intended_action, scheduled_for, ev_paise, "
            "runner_up_action, runner_up_ev_paise, p_success, p_success_lo, p_success_hi, "
            "propensity, policy_version, exploration, gate_verdict, gate_rules_fired, "
            "candidate_evs, context_json, arm_id, reasoning) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                d.decision_id,
                getattr(self, "run_id", None),
                d.attempt_id,
                d.root_attempt_id,
                d.decided_at,
                d.chosen_action.value,
                d.intended_action.value,
                d.scheduled_for,
                d.ev_paise,
                d.runner_up_action.value if d.runner_up_action else None,
                d.runner_up_ev_paise,
                d.p_success,
                d.p_lo,
                d.p_hi,
                d.propensity,
                d.policy_version,
                int(d.exploration),
                d.gate_verdict,
                json.dumps(d.gate_rules_fired),
                d.candidate_json(),
                json.dumps(_ev_context(ctx)),
                d.arm,
                d.reasoning,
            ),
        )

    def _record_shadow_choices(self, d: Decision, ctx) -> None:
        if not self.shadow_policies:
            return
        rows = []
        for name, policy in self.shadow_policies.items():
            # Deliberately NOT wrapped in try/except. A silent handler here hid
            # a plumbing bug that emptied the entire OPE table while the report
            # still rendered — with zeros that looked like a finding.
            rows.append((d.decision_id, name, policy.decide(ctx).chosen_action.value))
        if rows:
            self.conn.executemany("INSERT OR REPLACE INTO shadow_choices VALUES (?,?,?)", rows)

    def _record_reward(self, pending, success: bool, censored: bool = False) -> None:
        reward = (pending.v_net_paise if success else 0) - pending.cost_paise
        self.conn.execute(
            "INSERT OR REPLACE INTO decision_rewards VALUES (?,?,?,?,?,?)",
            (
                pending.decision_id,
                int(success),
                int(reward),
                pending.v_net_paise,
                pending.cost_paise,
                int(censored),
            ),
        )

    def _record_oracle_view(self, d: Decision, ctx, chain: RecoveryChain, now: int) -> None:
        """The oracle's opinion of this decision — for regret only.

        Written by the harness, read by eval/. It never travels back into the
        agent; `agent/` cannot even import the module that produces it.
        """
        from agent.ev import expected_value

        cost = self.policy.cost_model if hasattr(self.policy, "cost_model") else None
        if cost is None:
            return
        # The oracle has to face the same scheduling reality the policies do,
        # or it is scored on a delay nobody could have had. `schedule_for`
        # lives on the DecisionEngine every policy wraps, not on the policy
        # itself — reaching for it on the policy silently yields None and
        # falls back to the config estimate.
        engine = getattr(self.policy, "_engine", None)
        v_net = cost.v_net(ctx.amount_paise, ctx.contribution_margin, ctx.rail.value)
        best_action, best_ev, best_p = Action.STOP, 0, 0.0
        chosen_ev, chosen_p = 0, 0.0
        for action in Action:
            p_true = self.psp.true_p(chain, action, d.scheduled_for or now)
            ev, *_ = expected_value(
                cost,
                action,
                p_true,
                v_net,
                ctx.canonical_class,
                ctx.chain_contacts,
                ctx.distress_score,
                ctx.days_to_inflow,
                seconds_to_deadline=ctx.seconds_to_deadline,
                delay_s=max(0, engine.schedule_for(action, ctx) - ctx.now)
                if engine is not None
                else None,
            )
            if action == d.chosen_action:
                chosen_ev, chosen_p = ev, p_true
            if ev > best_ev:
                best_action, best_ev, best_p = action, ev, p_true
        self.conn.execute(
            "INSERT OR REPLACE INTO oracle_eval VALUES (?,?,?,?,?,?,?,?,?)",
            (
                d.decision_id,
                d.root_attempt_id,
                d.chosen_action.value,
                chosen_p,
                int(chosen_ev),
                best_action.value,
                best_p,
                int(best_ev),
                int(max(0, best_ev - chosen_ev)),
            ),
        )

    def _write_chain_outcomes(self) -> None:
        rows = []
        for chain in self.chains.values():
            within = (
                chain.recovered_at is not None
                and chain.recovered_at <= chain.failed_at + self.window_s
            )
            rows.append(
                (
                    chain.root_attempt_id,
                    chain.customer_id,
                    chain.merchant_id,
                    chain.arm.value,
                    chain.true_class.value,
                    chain.amount_paise,
                    int(bool(within)),
                    chain.recovered_paise if within else 0,
                    chain.recovered_at if within else None,
                    int(not chain.resolved),
                    chain.n_actions,
                    chain.n_contacts,
                    chain.total_cost_paise,
                )
            )
        self.conn.executemany(
            "INSERT OR REPLACE INTO chain_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows
        )
