"""Synthetic world: merchants, customers, instruments, and the attempt stream.

Calibrated simulation (plan.md §11). Distribution sources and their caveats are
in data/CALIBRATION.md — every number here is an approximation of published
industry mixes, not a measurement, and the pitch says so out loud.

The generator writes ONLY observable facts to the database. Hidden per-customer
state (`sim.oracle.HiddenCustomer`) stays in memory, held by the simulator.
Notably `customers.inflow_day_of_month` is written NULL: the agent has to
*learn* it from observed payment history (plan.md §5), it is never handed over.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from runtime.config import get
from runtime.money import assert_paise
from runtime.rng import STREAM_ASSIGN, STREAM_ORACLE, STREAM_WORLD, substream
from sim.clock import DAY, SimClock, local_day_of_month
from sim.dialects import emissions_for
from sim.oracle import HiddenCustomer, OutageSchedule, build_outage_schedule
from taxonomy.canonical import Arm, FailureClass, Rail

FC = FailureClass

# --- Calibration tables (see data/CALIBRATION.md) --------------------------

#: P(failure class | rail) for failed attempts. India-first: UPI's profile is
#: dominated by timeouts, balance shortfalls, and un-approved collect requests,
#: not by issuer declines — which is exactly why card-centric retry playbooks
#: transfer badly.
CLASS_MIX: dict[Rail, dict[FailureClass, float]] = {
    Rail.UPI: {
        FC.TRANSIENT_TIMEOUT: 0.28,
        FC.INSUFFICIENT_FUNDS: 0.26,
        FC.AUTH_NOT_COMPLETED: 0.20,
        FC.USER_ABANDONED: 0.10,
        FC.TECHNICAL_ERROR: 0.09,
        FC.ISSUER_DECLINE_SOFT: 0.04,
        FC.RISK_BLOCK: 0.02,
        FC.ISSUER_DECLINE_HARD: 0.01,
    },
    Rail.CARD: {
        FC.ISSUER_DECLINE_SOFT: 0.26,
        FC.INSUFFICIENT_FUNDS: 0.24,
        FC.AUTH_NOT_COMPLETED: 0.16,
        FC.ISSUER_DECLINE_HARD: 0.09,
        FC.TRANSIENT_TIMEOUT: 0.09,
        FC.INSTRUMENT_EXPIRED: 0.08,
        FC.RISK_BLOCK: 0.04,
        FC.TECHNICAL_ERROR: 0.04,
    },
    Rail.MANDATE: {
        FC.INSUFFICIENT_FUNDS: 0.42,
        FC.MANDATE_ISSUE: 0.24,
        FC.TECHNICAL_ERROR: 0.10,
        FC.TRANSIENT_TIMEOUT: 0.10,
        FC.INSTRUMENT_EXPIRED: 0.08,
        FC.ISSUER_DECLINE_SOFT: 0.04,
        FC.RISK_BLOCK: 0.02,
    },
    Rail.NETBANKING: {
        FC.USER_ABANDONED: 0.30,
        FC.TRANSIENT_TIMEOUT: 0.28,
        FC.INSUFFICIENT_FUNDS: 0.16,
        FC.AUTH_NOT_COMPLETED: 0.14,
        FC.TECHNICAL_ERROR: 0.12,
    },
    Rail.WALLET: {
        FC.INSUFFICIENT_FUNDS: 0.45,
        FC.TRANSIENT_TIMEOUT: 0.20,
        FC.USER_ABANDONED: 0.15,
        FC.RISK_BLOCK: 0.12,
        FC.TECHNICAL_ERROR: 0.08,
    },
}

#: Rail preference by merchant archetype. Subscriptions live on mandates;
#: high-ticket travel skews to cards; low-ticket e-commerce is UPI-first.
RAIL_BY_ARCHETYPE: dict[str, dict[Rail, float]] = {
    "ecom_low_ticket": {Rail.UPI: 0.72, Rail.CARD: 0.11, Rail.WALLET: 0.09, Rail.NETBANKING: 0.08},
    "saas_subscription": {Rail.MANDATE: 0.62, Rail.CARD: 0.24, Rail.UPI: 0.14},
    "travel_high_ticket": {Rail.CARD: 0.48, Rail.UPI: 0.30, Rail.NETBANKING: 0.22},
}

RAIL_FAILURE_MULTIPLIER: dict[Rail, float] = {
    Rail.UPI: 1.00,
    Rail.CARD: 1.25,
    Rail.MANDATE: 1.35,
    Rail.NETBANKING: 1.15,
    Rail.WALLET: 1.00,
}

LANGUAGES = ("en", "hi", "hi", "ta", "te", "bn", "mr")
P_OUTAGE_FAILURE = 0.85


@dataclass(slots=True)
class MerchantSpec:
    merchant_id: str
    archetype: str
    contribution_margin: float
    mean_ticket_paise: int
    ticket_sigma_log: float
    amount_ceiling_paise: int


@dataclass(slots=True)
class CustomerRecord:
    """Observable customer facts. Written to the DB; readable by the agent."""

    customer_id: str
    merchant_id: str
    segment: str
    consent_sms: int
    consent_email: int
    consent_wa: int
    language: str
    tz_offset_minutes: int
    arm: Arm


@dataclass(slots=True)
class InstrumentRecord:
    instrument_token: str
    customer_id: str
    rail: Rail
    created_at: int
    expires_at: int | None
    mandate_status: str | None
    network: str | None


@dataclass(slots=True)
class AttemptRecord:
    attempt_id: str
    merchant_id: str
    customer_id: str
    order_id: str
    amount_paise: int
    rail: Rail
    instrument_token: str
    is_recurring: int
    attempted_at: int
    status: str
    psp: str
    psp_code: str
    psp_message: str
    parent_attempt_id: str | None = None
    #: World-only truth. Never written to any table agent/ reads.
    true_class: FailureClass | None = None


@dataclass(slots=True)
class World:
    seed: int
    clock: SimClock
    merchants: dict[str, MerchantSpec]
    customers: dict[str, CustomerRecord]
    hidden: dict[str, HiddenCustomer] = field(default_factory=dict)
    instruments: dict[str, InstrumentRecord] = field(default_factory=dict)
    attempts: list[AttemptRecord] = field(default_factory=list)
    outages: OutageSchedule | None = None
    horizon_days: int = 60

    def failures(self) -> list[AttemptRecord]:
        return [a for a in self.attempts if a.status == "failed"]


def _weighted_choice(rng: np.random.Generator, mapping: dict) -> object:
    keys = list(mapping)
    w = np.array([mapping[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]


def _emit_code(rng: np.random.Generator, rail: Rail, cls: FailureClass) -> tuple[str, str, str]:
    rows = emissions_for(rail, cls)
    w = np.array([r[3] for r in rows], dtype=float)
    psp, code, msg, _w, _mapped = rows[int(rng.choice(len(rows), p=w / w.sum()))]
    return psp, code, msg


def generate_world(cfg: dict, seed: int) -> World:
    """Build a complete, reproducible world. No DB involved."""
    rw = substream(seed, STREAM_WORLD)
    ro = substream(seed, STREAM_ORACLE)
    ra = substream(seed, STREAM_ASSIGN)  # arm assignment: fixed across policies

    horizon = int(get(cfg, "simulation.horizon_days"))
    n_customers = int(get(cfg, "simulation.n_customers"))
    n_attempts = int(get(cfg, "simulation.n_attempts"))
    holdout_frac = float(get(cfg, "experiment.holdout_fraction"))
    clock = SimClock.from_date(2026, 7, 1)

    merchants: dict[str, MerchantSpec] = {}
    for arch, mcfg in get(cfg, "merchants").items():
        merchants[f"M-{arch}"] = MerchantSpec(
            merchant_id=f"M-{arch}",
            archetype=arch,
            contribution_margin=float(mcfg["contribution_margin"]),
            mean_ticket_paise=int(mcfg["mean_ticket_paise"]),
            ticket_sigma_log=float(mcfg["ticket_sigma_log"]),
            amount_ceiling_paise=int(mcfg["autonomous_amount_ceiling_paise"]),
        )

    merchant_mix = {f"M-{k}": v for k, v in get(cfg, "simulation.merchant_mix").items()}

    customers: dict[str, CustomerRecord] = {}
    hidden: dict[str, HiddenCustomer] = {}
    instruments: dict[str, InstrumentRecord] = {}

    for i in range(n_customers):
        cid = f"C-{i:05d}"
        mid = str(_weighted_choice(rw, merchant_mix))
        arch = merchants[mid].archetype

        # ---- hidden state (the world's truth; never persisted) ----
        # Inflow days cluster at month start (salary) with a secondary bump
        # mid-month — but every customer has their own, and the agent must
        # learn it rather than assume "the 1st".
        if ro.random() < 0.62:
            inflow_day = int(np.clip(ro.normal(2.0, 1.6), 1, 28))
        elif ro.random() < 0.6:
            inflow_day = int(np.clip(ro.normal(15.0, 2.2), 1, 28))
        else:
            inflow_day = int(ro.integers(1, 29))
        hidden[cid] = HiddenCustomer(
            customer_id=cid,
            true_inflow_day=inflow_day,
            liquidity=float(ro.beta(2.4, 2.4)),  # UNOBSERVED handicap
            responsiveness=float(ro.beta(3.2, 2.2)),
            instrument_health=float(ro.beta(6.0, 2.0)),
            base_failure_rate=float(ro.beta(2.2, 12.0)),
            true_distress=float(ro.beta(1.4, 8.0)),
        )

        # ---- observable state ----
        customers[cid] = CustomerRecord(
            customer_id=cid,
            merchant_id=mid,
            segment=arch,
            consent_sms=int(rw.random() < 0.88),
            consent_email=int(rw.random() < 0.72),
            consent_wa=int(rw.random() < 0.55),
            language=str(rw.choice(LANGUAGES)),
            tz_offset_minutes=330,
            # Randomised at the CUSTOMER level, on its own stream, so the same
            # seed yields the same split under every policy (plan.md §12.1).
            arm=Arm.HOLDOUT if ra.random() < holdout_frac else Arm.TREATMENT,
        )

        rail = Rail(_weighted_choice(rw, RAIL_BY_ARCHETYPE[arch]))
        tok = f"tok_{cid}_{rail.value}"
        instruments[tok] = InstrumentRecord(
            instrument_token=tok,
            customer_id=cid,
            rail=rail,
            created_at=clock.start - int(rw.integers(30, 900)) * DAY,
            expires_at=(clock.start + int(rw.integers(-60, 900)) * DAY)
            if rail in (Rail.CARD, Rail.MANDATE)
            else None,
            mandate_status="active" if rail is Rail.MANDATE else None,
            network=str(rw.choice(["visa", "mastercard", "rupay"]))
            if rail is Rail.CARD
            else ("npci" if rail in (Rail.UPI, Rail.MANDATE) else None),
        )

    psp_rails = [(p, r.value) for r in Rail for p in ("razorpay", "payu", "cashfree", "stripe")]
    outages = build_outage_schedule(ro, psp_rails, clock.start, horizon)

    # ---- attempt stream --------------------------------------------------
    attempts: list[AttemptRecord] = []
    cust_ids = list(customers)
    per_customer = np.maximum(1, rw.poisson(n_attempts / n_customers, size=len(cust_ids)))

    for cid, n_att in zip(cust_ids, per_customer, strict=True):
        cust = customers[cid]
        hid = hidden[cid]
        spec = merchants[cust.merchant_id]
        tok = next(t for t, ins in instruments.items() if ins.customer_id == cid)
        rail = instruments[tok].rail
        recurring = int(rail is Rail.MANDATE)

        for k in range(int(n_att)):
            if recurring:
                # Subscriptions debit on a fixed day each month.
                month = k % max(1, horizon // 30)
                t = clock.start + month * 30 * DAY + (hid.true_inflow_day % 28) * DAY
                t += int(rw.integers(0, DAY))
            else:
                # Spending clusters just after money arrives — this is the
                # signal the agent mines to LEARN the inflow day.
                day = int(rw.integers(0, horizon))
                dom = local_day_of_month(clock.start + day * DAY)
                lag = (dom - hid.true_inflow_day) % 30
                if rw.random() > (0.35 + 0.65 * float(np.exp(-lag / 4.0))):
                    day = int(rw.integers(0, horizon))
                t = clock.start + day * DAY + int(rw.integers(0, DAY))
            if t >= clock.start + horizon * DAY:
                continue

            amount = int(
                max(1000, rw.lognormal(np.log(spec.mean_ticket_paise), spec.ticket_sigma_log))
            )
            assert_paise(amount)

            psp_guess = "razorpay"
            outage = outages.is_outage(psp_guess, rail.value, t)
            p_fail = min(
                0.97,
                hid.base_failure_rate * RAIL_FAILURE_MULTIPLIER[rail] * (1.4 - 0.6 * hid.liquidity),
            )
            if outage:
                p_fail = P_OUTAGE_FAILURE

            aid = f"A-{len(attempts):06d}"
            oid = f"O-{cid}-{k:03d}"
            if rw.random() >= p_fail:
                attempts.append(
                    AttemptRecord(
                        aid,
                        cust.merchant_id,
                        cid,
                        oid,
                        amount,
                        rail,
                        tok,
                        recurring,
                        t,
                        "success",
                        psp_guess,
                        "00",
                        "Payment successful",
                    )
                )
                continue

            cls = _draw_class(rw, rail, hid, t, outage)
            psp, code, msg = _emit_code(rw, rail, cls)
            attempts.append(
                AttemptRecord(
                    aid,
                    cust.merchant_id,
                    cid,
                    oid,
                    amount,
                    rail,
                    tok,
                    recurring,
                    t,
                    "failed",
                    psp,
                    code,
                    msg,
                    None,
                    cls,
                )
            )

    attempts.sort(key=lambda a: a.attempted_at)
    for idx, a in enumerate(attempts):
        a.attempt_id = f"A-{idx:06d}"

    return World(
        seed=seed,
        clock=clock,
        merchants=merchants,
        customers=customers,
        hidden=hidden,
        instruments=instruments,
        attempts=attempts,
        outages=outages,
        horizon_days=horizon,
    )


def _draw_class(
    rng: np.random.Generator, rail: Rail, hid: HiddenCustomer, t: int, outage: bool
) -> FailureClass:
    """Failure class given the rail, tilted by hidden liquidity and inflow phase.

    A live outage is overwhelmingly a timeout — correlated bursts, not
    independent draws, which is what makes PSP health worth a feature.
    """
    if outage and rng.random() < 0.9:
        return FC.TRANSIENT_TIMEOUT
    mix = dict(CLASS_MIX[rail])
    if FC.INSUFFICIENT_FUNDS in mix:
        dom = local_day_of_month(t)
        lag = (dom - hid.true_inflow_day) % 30
        # Balance shortfalls concentrate late in the customer's own cycle.
        tilt = (1.0 + 0.8 * (lag / 30.0)) * (1.25 - 0.5 * hid.liquidity)
        mix[FC.INSUFFICIENT_FUNDS] *= tilt
    return FailureClass(_weighted_choice(rng, mix))


def write_world(conn, world: World) -> None:
    """Persist ONLY observable facts.

    `customers.inflow_day_of_month` is deliberately left NULL: the agent has to
    learn each customer's inflow day from their observed payment history
    (plan.md §5). Handing it over would be a quieter version of the same
    circularity that `tests/test_no_oracle_leak.py` exists to prevent.
    """
    conn.executemany(
        "INSERT OR REPLACE INTO merchants VALUES (?,?,?,?)",
        [
            (m.merchant_id, m.archetype, m.contribution_margin, m.amount_ceiling_paise)
            for m in world.merchants.values()
        ],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO customers (customer_id, segment, prior_success_count, "
        "prior_failure_count, inflow_day_of_month, inflow_confidence, contact_consent_sms, "
        "contact_consent_email, contact_consent_wa, preferred_language, tz_offset_minutes, "
        "distress_score, arm) VALUES (?,?,0,0,NULL,0.0,?,?,?,?,?,0.0,?)",
        [
            (
                c.customer_id,
                c.segment,
                c.consent_sms,
                c.consent_email,
                c.consent_wa,
                c.language,
                c.tz_offset_minutes,
                c.arm.value,
            )
            for c in world.customers.values()
        ],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO instruments VALUES (?,?,?,?,?,?,?)",
        [
            (
                i.instrument_token,
                i.customer_id,
                i.rail.value,
                i.created_at,
                i.expires_at,
                i.mandate_status,
                i.network,
            )
            for i in world.instruments.values()
        ],
    )
    conn.executemany(
        "INSERT OR REPLACE INTO payment_attempts (attempt_id, merchant_id, customer_id, "
        "order_id, amount_paise, currency, rail, instrument_token, is_recurring, "
        "attempted_at, status, psp, psp_code, psp_message, parent_attempt_id) "
        "VALUES (?,?,?,?,?, 'INR', ?,?,?,?,?,?,?,?,?)",
        [
            (
                a.attempt_id,
                a.merchant_id,
                a.customer_id,
                a.order_id,
                a.amount_paise,
                a.rail.value,
                a.instrument_token,
                a.is_recurring,
                a.attempted_at,
                a.status,
                a.psp,
                a.psp_code,
                a.psp_message,
                a.parent_attempt_id,
            )
            for a in world.attempts
        ],
    )
