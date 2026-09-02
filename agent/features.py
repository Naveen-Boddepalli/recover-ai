"""Feature builder (plan.md §5).

Small enough to be honest, rich enough to be non-trivial. Everything here is
computed from observable history — the database, and nothing else. `agent/`
cannot import `sim/` at all, so there is no path by which a feature could be
quietly seeded from ground truth.

The piece worth pointing at on stage is `learned_inflow_day`: "retry after
typical salary dates" is a hardcoded guess, and every customer would get the
same schedule. Here each customer's inflow day is *estimated from their own
observed payment history*, with a confidence, and falls back to a
merchant-segment prior when the evidence is thin. Two customers with the same
failure and the same amount get different retry schedules, and you can show
why.
"""

from __future__ import annotations

import bisect
import collections
from dataclasses import dataclass, field

from runtime.timeutil import DAY, days_until_day_of_month, local_day_of_month, local_hour
from taxonomy.canonical import Action, FailureClass, Rail

PSP_HEALTH_WINDOW_S = 15 * 60
PSP_HEALTH_MIN_SAMPLES = 8
INFLOW_MIN_OBSERVATIONS = 4
KERNEL_HALF_WIDTH = 3
DISTRESS_WINDOW_DAYS = 30


@dataclass(frozen=True, slots=True)
class DecisionContext:
    """Everything one decision needs, assembled once."""

    attempt_id: str
    root_attempt_id: str
    order_id: str
    customer_id: str
    merchant_id: str
    instrument_token: str
    rail: Rail
    psp: str
    psp_code: str
    psp_message: str
    amount_paise: int
    is_recurring: bool
    now: int
    failed_at: int
    deadline: int  # failed_at + attribution window

    canonical_class: FailureClass
    hard_decline: bool
    class_confidence: float

    # customer
    prior_successes: int
    prior_failures: int
    success_rate: float
    days_since_last_success: float
    distress_score: float
    consent: dict[str, bool]
    language: str
    tz_offset_minutes: int
    arm: str

    # learned, not assumed
    inflow_day: int
    inflow_confidence: float
    days_to_inflow: int

    # instrument
    instrument_age_days: float
    days_to_expiry: float | None
    mandate_status: str | None
    network: str | None

    # temporal / environment
    hour_of_day: int
    day_of_month: int
    psp_failure_rate: float
    psp_degraded: bool

    # merchant
    merchant_archetype: str
    contribution_margin: float
    merchant_ceiling_paise: int

    # chain state
    chain_retries: int = 0
    chain_contacts: int = 0
    nsf_retries_done: int = 0
    retries_used_30d: int = 0
    contacts_7d: int = 0
    in_flight_until: int = 0

    @property
    def seconds_to_deadline(self) -> int:
        return max(0, self.deadline - self.now)

    def amount_band_key(self, edges: list[int]) -> str:
        for i, edge in enumerate(edges):
            if self.amount_paise < edge:
                return f"b{i}"
        return f"b{len(edges)}"


def context_bucket(ctx: DecisionContext, action: Action) -> str:
    """The model's most-specific hierarchy level.

    Only a few contextual signals earn a bucket, because only these genuinely
    move outcomes and all of them are observable:

      * for balance shortfalls, how close we are to the customer's LEARNED
        inflow day — this is what makes RETRY_ON_INFLOW more than a guess;
      * for every retry, whether the PSP is currently degraded — retrying into
        a live outage is close to worthless, and the rolling failure rate says
        so before the attempt is made.

    **`inflow_confidence` deliberately does NOT earn a bucket, and this was
    measured rather than assumed.** It is genuinely predictive: balance-shortfall
    retries on a confident inflow estimate succeed 21.2% against 10.7% on an
    unconfident one (+10.5pp, z=2.17), and the control holds — across ALL
    retries the same split is flat (+0.6pp, z=0.19), so the signal really is
    specific to the class whose timing depends on the estimate.

    Splitting these cells on it was tried, over 20 seeds. It improved
    calibration (ECE 0.0521 -> 0.0499) and changed nothing that matters:
    incremental recovery was a wash (Rs 55.38L -> Rs 55.29L, CIs almost
    entirely overlapping) and EV forgone per decision got WORSE (Rs 137.90 ->
    Rs 141.73). Halving the evidence per cell costs more in estimate variance
    than the signal returns. The split was therefore reverted and the negative
    result recorded here, because "we built it so we shipped it" is how a
    model ends up with cells nobody can justify.

    Keeping the bucket set tiny is deliberate: a Beta-Binomial with too many
    cells learns nothing per cell, and the shrinkage hierarchy exists precisely
    so that a thin cell defers to its parent.
    """
    if action in (Action.RETRY_NOW, Action.RETRY_SCHEDULED, Action.RETRY_ON_INFLOW):
        if ctx.canonical_class is FailureClass.INSUFFICIENT_FUNDS:
            d = ctx.days_to_inflow
            band = "0_1" if d <= 1 else "2_4" if d <= 4 else "5_9" if d <= 9 else "10p"
            return f"inflow_{band}"
        return "psp_degraded" if ctx.psp_degraded else "psp_healthy"
    return "-"


@dataclass
class FeatureStore:
    """Loads observable history once, then answers feature queries cheaply.

    Mutating methods (`note_contact`, `note_retry`) keep the counters current
    as a run proceeds, so the gate sees the same numbers the ledger will.
    """

    conn: object
    attribution_window_s: int = 7 * DAY
    segment_inflow_prior: dict[str, int] = field(default_factory=dict)
    _customers: dict[str, dict] = field(default_factory=dict)
    _merchants: dict[str, dict] = field(default_factory=dict)
    _instruments: dict[str, dict] = field(default_factory=dict)
    _success_doms: dict[str, list[int]] = field(default_factory=dict)
    _success_times: dict[str, list[int]] = field(default_factory=dict)
    _nsf_times: dict[str, list[int]] = field(default_factory=dict)
    _fail_times: dict[str, list[int]] = field(default_factory=dict)
    _psp_events: dict[tuple[str, str], tuple[list[int], list[int]]] = field(default_factory=dict)
    _contacts: dict[str, list[int]] = field(default_factory=dict)
    _retries: dict[str, list[int]] = field(default_factory=dict)
    _inflow_cache: dict[str, tuple[int, float]] = field(default_factory=dict)

    # -- loading -----------------------------------------------------------

    def load(self) -> FeatureStore:
        c = self.conn
        for r in c.execute("SELECT * FROM customers"):
            self._customers[r["customer_id"]] = dict(r)
        for r in c.execute("SELECT * FROM merchants"):
            self._merchants[r["merchant_id"]] = dict(r)
        for r in c.execute("SELECT * FROM instruments"):
            self._instruments[r["instrument_token"]] = dict(r)

        psp_rows: dict[tuple[str, str], list[tuple[int, int]]] = collections.defaultdict(list)
        for r in c.execute(
            "SELECT customer_id, psp, rail, status, attempted_at, psp_code "
            "FROM payment_attempts ORDER BY attempted_at"
        ):
            cid, t, ok = r["customer_id"], r["attempted_at"], r["status"] == "success"
            psp_rows[(r["psp"], r["rail"])].append((t, 0 if ok else 1))
            if ok:
                self._success_doms.setdefault(cid, []).append(local_day_of_month(t))
                self._success_times.setdefault(cid, []).append(t)
            else:
                self._fail_times.setdefault(cid, []).append(t)

        for key, rows in psp_rows.items():
            times = [t for t, _ in rows]
            fails = []
            run = 0
            for _t, f in rows:
                run += f
                fails.append(run)
            self._psp_events[key] = (times, fails)
        return self

    def note_nsf(self, customer_id: str, at: int) -> None:
        self._nsf_times.setdefault(customer_id, []).append(at)

    def note_contact(self, customer_id: str, at: int) -> None:
        self._contacts.setdefault(customer_id, []).append(at)

    def note_retry(self, instrument_token: str, at: int) -> None:
        self._retries.setdefault(instrument_token, []).append(at)

    # -- learned inflow day -------------------------------------------------

    def learned_inflow(self, customer_id: str, segment: str) -> tuple[int, float]:
        """Estimate the customer's own money-arrival day, with a confidence.

        Mode of the day-of-month histogram of their successful payments, with
        confidence from how concentrated that histogram is and how much of it
        there is. Thin evidence falls back to the merchant-segment prior and
        says so via a low confidence — which the EV layer then uses to prefer
        actions that do not depend on the estimate being right.
        """
        cached = self._inflow_cache.get(customer_id)
        if cached is not None:
            return cached

        doms = list(self._success_doms.get(customer_id, ()))
        for t in self._nsf_times.get(customer_id, ()):
            doms.append(local_day_of_month(t))

        if len(doms) < INFLOW_MIN_OBSERVATIONS:
            out = (self.segment_inflow_prior.get(segment, 1), 0.0)
            self._inflow_cache[customer_id] = out
            return out

        # Smooth the day-of-month histogram with a triangular kernel before
        # taking the mode. With ~10 observations a raw mode is dominated by
        # sampling noise; the customer's inflow is a *window*, not a spike, so
        # smoothing recovers the peak far more reliably. The kernel wraps,
        # because the month does.
        hist = collections.Counter(doms)
        smoothed = [0.0] * 31
        for d, n in hist.items():
            for off in range(-KERNEL_HALF_WIDTH, KERNEL_HALF_WIDTH + 1):
                weight = 1.0 - abs(off) / (KERNEL_HALF_WIDTH + 1)
                smoothed[((d - 1 + off) % 30) + 1] += n * weight
        mode = max(range(1, 31), key=lambda d: (smoothed[d], -d))
        # Mass within ±2 days of the mode, on a circular month.
        near = sum(v for d, v in hist.items() if min((d - mode) % 30, (mode - d) % 30) <= 2)
        concentration = near / len(doms)
        # Confidence needs both a peaked histogram and enough observations.
        n_factor = min(1.0, len(doms) / 12.0)
        conf = round(min(0.99, concentration * n_factor), 3)
        out = (int(mode), float(conf))
        self._inflow_cache[customer_id] = out
        return out

    def fit_segment_priors(self) -> None:
        """Merchant-segment fallback for customers with thin history."""
        by_seg: dict[str, list[int]] = collections.defaultdict(list)
        for cid, cust in self._customers.items():
            doms = self._success_doms.get(cid, ())
            if len(doms) >= INFLOW_MIN_OBSERVATIONS:
                by_seg[cust.get("segment") or "-"].append(
                    collections.Counter(doms).most_common(1)[0][0]
                )
        for seg, modes in by_seg.items():
            self.segment_inflow_prior[seg] = collections.Counter(modes).most_common(1)[0][0]

    # -- environment --------------------------------------------------------

    def psp_failure_rate(self, psp: str, rail: str, now: int) -> float:
        """Rolling failure rate — "the bank is down right now", observable.

        This is the single most actionable transient signal in the system: it
        is what lets the agent decline to retry into a live outage window and
        wait instead.
        """
        entry = self._psp_events.get((psp, rail))
        if entry is None:
            return 0.0
        times, cum_fail = entry
        hi = bisect.bisect_right(times, now)
        lo = bisect.bisect_left(times, now - PSP_HEALTH_WINDOW_S)
        n = hi - lo
        if n < PSP_HEALTH_MIN_SAMPLES:
            return 0.0
        fails = cum_fail[hi - 1] - (cum_fail[lo - 1] if lo > 0 else 0)
        return fails / n

    def distress(self, customer_id: str, now: int) -> float:
        """Observable distress: repeated balance shortfalls and a rising
        failure rate. Drives `G-DISTRESS` and the `c_harm` term (plan.md §22).
        """
        cutoff = now - DISTRESS_WINDOW_DAYS * DAY
        nsf = sum(1 for t in self._nsf_times.get(customer_id, ()) if t >= cutoff)
        fails = sum(1 for t in self._fail_times.get(customer_id, ()) if t >= cutoff)
        succ = sum(1 for t in self._success_times.get(customer_id, ()) if t >= cutoff)
        total = fails + succ
        fail_rate = fails / total if total else 0.0
        score = min(1.0, 0.28 * nsf + 0.45 * fail_rate)
        return round(score, 3)

    def contacts_7d(self, customer_id: str, now: int) -> int:
        cutoff = now - 7 * DAY
        return sum(1 for t in self._contacts.get(customer_id, ()) if t >= cutoff)

    def retries_30d(self, instrument_token: str, now: int) -> int:
        cutoff = now - 30 * DAY
        return sum(1 for t in self._retries.get(instrument_token, ()) if t >= cutoff)

    # -- assembly -----------------------------------------------------------

    def build(
        self,
        attempt: dict,
        classification,
        now: int,
        chain_retries: int = 0,
        chain_contacts: int = 0,
        nsf_retries_done: int = 0,
        in_flight_until: int = 0,
        root_attempt_id: str | None = None,
    ) -> DecisionContext:
        cid = attempt["customer_id"]
        cust = self._customers.get(cid, {})
        merch = self._merchants.get(attempt["merchant_id"], {})
        instr = self._instruments.get(attempt["instrument_token"] or "", {})
        segment = cust.get("segment") or "-"

        succ_times = self._success_times.get(cid, ())
        prior_successes = sum(1 for t in succ_times if t <= now)
        prior_failures = sum(1 for t in self._fail_times.get(cid, ()) if t <= now)
        total = prior_successes + prior_failures
        last_success = max((t for t in succ_times if t <= now), default=None)

        inflow_day, inflow_conf = self.learned_inflow(cid, segment)
        psp_rate = self.psp_failure_rate(attempt["psp"], attempt["rail"], now)

        return DecisionContext(
            attempt_id=attempt["attempt_id"],
            root_attempt_id=root_attempt_id or attempt["attempt_id"],
            order_id=attempt["order_id"],
            customer_id=cid,
            merchant_id=attempt["merchant_id"],
            instrument_token=attempt["instrument_token"] or "",
            rail=Rail(attempt["rail"]),
            psp=attempt["psp"],
            psp_code=attempt["psp_code"] or "",
            psp_message=attempt["psp_message"] or "",
            amount_paise=int(attempt["amount_paise"]),
            is_recurring=bool(attempt["is_recurring"]),
            now=now,
            failed_at=int(attempt["attempted_at"]),
            deadline=int(attempt["attempted_at"]) + self.attribution_window_s,
            canonical_class=classification.canonical_class,
            hard_decline=bool(classification.hard_decline),
            class_confidence=float(classification.confidence),
            prior_successes=prior_successes,
            prior_failures=prior_failures,
            success_rate=(prior_successes / total) if total else 0.0,
            days_since_last_success=((now - last_success) / DAY) if last_success else 999.0,
            distress_score=self.distress(cid, now),
            consent={
                "sms": bool(cust.get("contact_consent_sms", 0)),
                "email": bool(cust.get("contact_consent_email", 0)),
                "whatsapp": bool(cust.get("contact_consent_wa", 0)),
            },
            language=cust.get("preferred_language") or "en",
            tz_offset_minutes=int(cust.get("tz_offset_minutes", 330)),
            arm=cust.get("arm") or "treatment",
            inflow_day=inflow_day,
            inflow_confidence=inflow_conf,
            days_to_inflow=days_until_day_of_month(
                now, inflow_day, int(cust.get("tz_offset_minutes", 330))
            ),
            instrument_age_days=((now - instr["created_at"]) / DAY)
            if instr.get("created_at")
            else 0.0,
            days_to_expiry=((instr["expires_at"] - now) / DAY) if instr.get("expires_at") else None,
            mandate_status=instr.get("mandate_status"),
            network=instr.get("network"),
            hour_of_day=local_hour(now, int(cust.get("tz_offset_minutes", 330))),
            day_of_month=local_day_of_month(now, int(cust.get("tz_offset_minutes", 330))),
            psp_failure_rate=psp_rate,
            psp_degraded=psp_rate >= 0.45,
            merchant_archetype=merch.get("archetype") or "-",
            contribution_margin=float(merch.get("contribution_margin", 0.3)),
            merchant_ceiling_paise=int(merch.get("amount_ceiling_paise", 10_000_000)),
            chain_retries=chain_retries,
            chain_contacts=chain_contacts,
            nsf_retries_done=nsf_retries_done,
            retries_used_30d=self.retries_30d(attempt["instrument_token"] or "", now),
            contacts_7d=self.contacts_7d(cid, now),
            in_flight_until=in_flight_until,
        )
