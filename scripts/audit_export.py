"""Audit trail, harm receipts, and the equity cut (plan.md §22).

    uv run python -m scripts.audit_export
    uv run python -m scripts.audit_export --customer C-000123

Three artefacts, all rendering data the run already logged. Nothing here
computes a new number; this module exists because a decision log that only a
dashboard can read is not an audit trail.

  audit/decisions.csv   one row per decision — context, what the model wanted,
                        what the gate allowed, which rule fired, what was
                        executed, what happened. The reviewable artefact.

  audit/receipts.md     per customer, in plain language: why we contacted you,
                        what we decided, when we stopped, and which rule
                        stopped us. A recovery system that cannot explain
                        itself to the person on the other end of the debit is
                        not finished, however good its confidence intervals.

  audit/equity.md       contact and debit burden by distress band. `G-DISTRESS`
                        is pitched as a customer-harm guardrail; this is the
                        measurement that says whether it actually works, and
                        it publishes the answer either way.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sqlite3
from pathlib import Path

from runtime.money import fmt_inr
from runtime.timeutil import local_iso

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DB = REPO / "data" / "demo.db"
DEFAULT_OUT = REPO / "audit"

#: Plain-language gloss per gate rule, for the receipt. The rule ids are
#: precise and meaningless to a customer; these are what a person is owed.
RULE_PLAIN: dict[str, str] = {
    "G-HARD": "your bank declined this permanently, so we did not try the card again",
    "G-UNKNOWN": "we could not tell why the payment failed, so we did not re-present it",
    "G-MANDATE": "the standing instruction was not valid, so we could not debit it",
    "G-AMOUNT": "the amount was above the limit we may act on without a person",
    "G-CAPACITY": "the review queue for the day was full",
    "G-BUDGET": "the card network's retry limit for this instrument was reached",
    "G-CHAIN": "we had already retried this order as many times as we allow",
    "G-INFLIGHT": "an earlier attempt had not finished yet",
    "G-IDEM": "this exact attempt had already been made, so it was suppressed",
    "G-CONSENT": "you had not agreed to be contacted on that channel",
    "G-QUIET": "it was outside the hours we are allowed to message you",
    "G-FREQ": "you had already been contacted as often as we permit in a week",
    "G-DISTRESS": "your account had come up short repeatedly, so we stopped debiting it",
    "G-KILL": "recovery was paused for this merchant",
    "G-APPLICABLE": "that action did not apply to this kind of failure",
}

ACTION_PLAIN: dict[str, str] = {
    "RETRY_NOW": "retried the payment",
    "RETRY_SCHEDULED": "retried the payment a few hours later",
    "RETRY_ON_INFLOW": "waited for your usual pay date and retried then",
    "REFRESH_INSTRUMENT": "asked your bank for updated card details",
    "SEND_REMINDER": "sent you a reminder",
    "SEND_PAYMENT_LINK": "sent you a link so you could pay when it suited you",
    "SWITCH_METHOD_PROMPT": "asked whether you wanted to pay another way",
    "ESCALATE_HUMAN": "passed the case to a person to look at",
    "STOP": "stopped, and did nothing further",
}

#: Base forms of the same actions, for "the model wanted to X, we did not".
ACTION_INFINITIVE: dict[str, str] = {
    "RETRY_NOW": "retry the payment straight away",
    "RETRY_SCHEDULED": "retry the payment a few hours later",
    "RETRY_ON_INFLOW": "wait for your usual pay date and retry then",
    "REFRESH_INSTRUMENT": "ask your bank for updated card details",
    "SEND_REMINDER": "send you a reminder",
    "SEND_PAYMENT_LINK": "send you a link to pay",
    "SWITCH_METHOD_PROMPT": "ask whether you wanted to pay another way",
    "ESCALATE_HUMAN": "pass the case to a person",
    "STOP": "do nothing further",
}

DISTRESS_BANDS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01))


def _conn(db: Path) -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


# ------------------------------------------------------------- audit trail

CSV_COLUMNS = [
    "decision_id",
    "decided_at",
    "customer_id",
    "merchant_id",
    "root_attempt_id",
    "amount_paise",
    "rail",
    "psp",
    "psp_code",
    "canonical_class",
    "hard_decline",
    "class_source",
    "class_confidence",
    "arm",
    "distress_score",
    "intended_action",
    "chosen_action",
    "policy_overridden",
    "gate_verdict",
    "gate_rule_fired",
    "intended_veto_rule",
    "gate_rules_evaluated",
    "exploration",
    "p_success",
    "p_success_lo",
    "p_success_hi",
    "ev_paise",
    "runner_up_action",
    "runner_up_ev_paise",
    "scheduled_for",
    "executed_action",
    "execution_result",
    "recovered_paise",
    "cost_paise",
]


def decision_rows(conn: sqlite3.Connection) -> list[dict]:
    """Every decision, joined to what actually happened to it."""
    sql = """
        SELECT d.decision_id, d.decided_at, d.root_attempt_id, d.arm_id AS arm,
               d.intended_action, d.chosen_action, d.gate_verdict, d.gate_rules_fired,
               d.exploration, d.p_success, d.p_success_lo, d.p_success_hi, d.ev_paise,
               d.runner_up_action, d.runner_up_ev_paise, d.scheduled_for, d.context_json,
               d.candidate_evs,
               a.customer_id, a.merchant_id, a.amount_paise, a.rail, a.psp, a.psp_code,
               f.canonical_class, f.hard_decline, f.source AS class_source,
               f.confidence AS class_confidence,
               c.distress_score,
               e.action AS executed_action, e.result AS execution_result,
               e.recovered_paise, e.cost_paise
        FROM recovery_decisions d
        JOIN payment_attempts a ON a.attempt_id = d.attempt_id
        LEFT JOIN failure_classifications f ON f.attempt_id = d.attempt_id
        LEFT JOIN customers c ON c.customer_id = a.customer_id
        LEFT JOIN recovery_executions e ON e.decision_id = d.decision_id
        ORDER BY d.decided_at
    """
    out = []
    for r in conn.execute(sql):
        d = dict(r)
        rules = json.loads(d.pop("gate_rules_fired") or "[]")
        verdict = d["gate_verdict"] or ""
        d["gate_rule_fired"] = verdict.split(":", 1)[1] if ":" in verdict else ""
        # When the gate overrides the model, the row's verdict describes the
        # action we DID take (usually 'approved'). The rule that refused the
        # action we wanted is recorded against that candidate in the EV table,
        # which is the only place it exists — and it is what a customer is
        # actually owed an explanation for.
        d["intended_veto_rule"] = ""
        if d["intended_action"] != d["chosen_action"]:
            for c in json.loads(d.get("candidate_evs") or "[]"):
                if c["action"] == d["intended_action"] and c.get("veto_rule"):
                    d["intended_veto_rule"] = c["veto_rule"]
                    break
        d["gate_rules_evaluated"] = " ".join(rules)
        d["policy_overridden"] = int(d["intended_action"] != d["chosen_action"])
        d.pop("candidate_evs", None)
        d["decided_at"] = local_iso(int(d["decided_at"]))
        d["scheduled_for"] = local_iso(int(d["scheduled_for"])) if d["scheduled_for"] else ""
        out.append(d)
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------- harm receipts


def receipt(conn: sqlite3.Connection, customer_id: str, all_rows: list[dict] | None = None) -> str:
    """What this customer is owed if they ask why we contacted them.

    `all_rows` lets a caller rendering many receipts pay for the join once.
    """
    cust = conn.execute("SELECT * FROM customers WHERE customer_id=?", (customer_id,)).fetchone()
    if cust is None:
        return f"No such customer: {customer_id}"

    rows = [
        r
        for r in (all_rows if all_rows is not None else decision_rows(conn))
        if r["customer_id"] == customer_id
    ]
    chains = conn.execute(
        "SELECT * FROM chain_outcomes WHERE customer_id=? ORDER BY root_attempt_id",
        (customer_id,),
    ).fetchall()
    contacts = conn.execute(
        "SELECT channel, sent_at FROM contact_log WHERE customer_id=? ORDER BY sent_at",
        (customer_id,),
    ).fetchall()

    L: list[str] = []
    a = L.append
    a(f"### {customer_id}")
    a("")
    # `customers.distress_score` is a static seed column this run leaves at
    # 0.0 for everyone; the score that drove the decisions is the one
    # computed at decision time and logged in `context_json`.
    peak = max(
        (
            float(json.loads(r["context_json"])["distress_score"])
            for r in rows
            if r.get("context_json")
        ),
        default=0.0,
    )
    a(
        f"- highest distress score while we were deciding: **{peak:.2f}**"
        f"{' — treated as distressed' if peak >= 0.6 else ''}"
    )
    a(
        f"- arm: **{cust['arm']}**"
        + ("  (received no intervention)" if cust["arm"] == "holdout" else "")
    )
    a(f"- failed payments in this run: **{len(chains)}**")
    a(f"- times we messaged you: **{len(contacts)}**")
    a("")

    if not rows:
        a("We took no recovery action on your account during this run.")
        a("")
        return "\n".join(L)

    for chain in chains:
        crows = [r for r in rows if r["root_attempt_id"] == chain["root_attempt_id"]]
        if not crows:
            continue
        a(
            f"**{fmt_inr(chain['amount_paise'])}** failed "
            f"({(chain['canonical_class'] or 'unknown').replace('_', ' ').lower()})"
        )
        a("")
        for r in crows:
            when = r["decided_at"]
            did = ACTION_PLAIN.get(r["chosen_action"], r["chosen_action"])
            line = f"- {when} — we {did}."
            if r["execution_result"] == "success":
                line += " It went through."
            elif r["execution_result"] == "suppressed":
                line += " It was suppressed as a duplicate."
            # Why we did not do the thing the model preferred.
            veto = r["intended_veto_rule"] or r["gate_rule_fired"]
            wanted = ACTION_INFINITIVE.get(r["intended_action"], r["intended_action"])
            if r["policy_overridden"] and veto:
                line += f" We would have preferred to {wanted}, but {RULE_PLAIN[veto]}."
            elif r["policy_overridden"] and r["exploration"]:
                # Constrained exploration (plan.md §8.1). Saying so is better
                # than leaving an unexplained action on a customer's record.
                line += (
                    f" We would normally have chosen to {wanted}; this case was one of a"
                    " small share we vary deliberately so the system keeps learning."
                )
            elif r["policy_overridden"] and r["chosen_action"] == "ESCALATE_HUMAN":
                line += (
                    f" We would have preferred to {wanted}, but we were not confident"
                    " enough to act automatically on an amount this size, so we asked a"
                    " person to look instead."
                )
            elif r["chosen_action"] == "STOP":
                line += " Nothing we could do was worth doing."
            a(line)
        if chain["recovered"]:
            a(f"- Resolved: paid {local_iso(int(chain['recovered_at']))}.")
        else:
            a("- Not resolved during the period we were watching.")
        a("")
    return "\n".join(L)


def write_receipts(conn: sqlite3.Connection, path: Path, top: int) -> int:
    """Receipts for the most-contacted customers — the ones who would ask."""
    counts = collections.Counter(
        r["customer_id"] for r in conn.execute("SELECT customer_id FROM contact_log")
    )
    chosen = [cid for cid, _n in counts.most_common(top)]
    all_rows = decision_rows(conn)  # one join for every receipt

    L: list[str] = []
    a = L.append
    a("# Harm receipts")
    a("")
    a("> **Generated by `uv run python -m scripts.audit_export`. Never hand-edited.**")
    a("")
    a("A recovery system that cannot explain itself to the person on the other")
    a("end of the debit is not finished, however good its confidence intervals")
    a("are. This is what each of these customers is owed if they ask why we")
    a("contacted them: what we did, when, and — where the model wanted to do")
    a("something else — which rule stopped us and why, in words they did not")
    a("need a rulebook to read.")
    a("")
    a(f"Shown: the **{len(chosen)} most-contacted customers** in this run, because")
    a("they are the ones who would ask. Any customer can be rendered with")
    a("`--customer <id>`.")
    a("")
    a("⚠️ Simulated customers. No real person was contacted and no real money moved.")
    a("")
    for cid in chosen:
        a(receipt(conn, cid, all_rows))
        a("---")
        a("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    return len(chosen)


# -------------------------------------------------------------- equity cut


def equity(conn: sqlite3.Connection) -> list[dict]:
    """Debit and contact burden by distress, banded at DECISION time.

    The question `G-DISTRESS` exists to answer: does the system lean harder on
    the people least able to absorb it?

    Banded on `context_json.distress_score` — the score as it stood when the
    decision was taken — and not on `customers.distress_score`, which is a
    static seed column that this run leaves at 0.0 for every customer. Using
    the decision-time score is also the only correct choice: a customer who
    becomes distressed late should not retroactively colour the debits taken
    before they did.

    Because distress moves within a chain, the unit here is the DECISION, not
    the customer. Shares, not per-chain rates.
    """
    rows = conn.execute(
        "SELECT d.chosen_action, d.context_json, d.arm_id, a.customer_id "
        "FROM recovery_decisions d JOIN payment_attempts a ON a.attempt_id = d.attempt_id "
        "WHERE d.context_json IS NOT NULL AND d.arm_id = 'treatment'"
    ).fetchall()

    banded: dict[str, list[tuple[str, str, str]]] = collections.defaultdict(list)
    for r in rows:
        ctx = json.loads(r["context_json"])
        d = float(ctx["distress_score"])
        for lo, hi in DISTRESS_BANDS:
            if lo <= d < hi:
                banded[f"{lo:.1f}–{min(1.0, hi):.1f}"].append(
                    (r["chosen_action"], ctx["canonical_class"], r["customer_id"])
                )
                break

    contacts = ("SEND_REMINDER", "SEND_PAYMENT_LINK", "SWITCH_METHOD_PROMPT")
    out = []
    for lo, hi in DISTRESS_BANDS:
        key = f"{lo:.1f}–{min(1.0, hi):.1f}"
        got = banded.get(key, [])
        n = max(1, len(got))
        actions = collections.Counter(a for a, _c, _cu in got)
        nsf_retries = sum(
            1 for a, c, _cu in got if a.startswith("RETRY") and c == "INSUFFICIENT_FUNDS"
        )
        out.append(
            {
                "band": key,
                "n_decisions": len(got),
                "n_customers": len({cu for _a, _c, cu in got}),
                "retry_share": sum(v for a, v in actions.items() if a.startswith("RETRY")) / n,
                "nsf_retry_share": nsf_retries / n,
                "contact_share": sum(actions.get(a, 0) for a in contacts) / n,
                "stop_share": actions.get("STOP", 0) / n,
                "link_share": actions.get("SEND_PAYMENT_LINK", 0) / n,
                "escalate_share": actions.get("ESCALATE_HUMAN", 0) / n,
            }
        )
    return out


def write_equity(bands: list[dict], path: Path) -> None:
    L: list[str] = []
    a = L.append
    a("# Equity cut — who bears the burden")
    a("")
    a("> **Generated by `uv run python -m scripts.audit_export`. Never hand-edited.**")
    a("")
    a("`G-DISTRESS` is pitched as a customer-harm guardrail: stop debiting an")
    a("account that keeps coming up short. That is a claim, and a claim about")
    a("who bears the cost of a recovery system deserves a measurement rather")
    a("than a bullet point. This is the measurement, published whichever way it")
    a("comes out.")
    a("")
    a("Treatment arm only — the holdout receives no intervention by construction.")
    a("Banded on the distress score **as it stood when each decision was taken**,")
    a("so a customer who becomes distressed late does not retroactively colour")
    a("the debits taken before they did. The unit is the decision, not the")
    a("customer: distress moves within a chain.")
    a("")
    a(
        "| distress at decision | decisions | customers | retry | **re-debit on a short balance** | contact | payment link | STOP | escalate |"
    )
    a("|---|---|---|---|---|---|---|---|---|")
    for b in bands:
        a(
            f"| {b['band']} | {b['n_decisions']:,} | {b['n_customers']:,} | "
            f"{b['retry_share']:.1%} | **{b['nsf_retry_share']:.1%}** | "
            f"{b['contact_share']:.1%} | {b['link_share']:.1%} | "
            f"{b['stop_share']:.1%} | {b['escalate_share']:.1%} |"
        )
    a("")

    # The lowest band is STRUCTURALLY free of NSF re-debits and comparing
    # against it would be a measurement artefact, not a result. `distress` is
    # 0.28*nsf_count + 0.45*fail_rate (agent/features.py), so a single balance
    # shortfall already scores 0.28 — a customer below 0.2 has no NSF history
    # in the window, and therefore no short balance to re-debit. The trend that
    # means anything runs across the bands where the behaviour is possible.
    live = [b for b in bands if b["n_decisions"] >= 50 and b["nsf_retry_share"] > 0]
    a("## Reading it")
    a("")
    a("**Ignore the first row when reading the re-debit column.** `distress` is")
    a("`0.28 × NSF count + 0.45 × failure rate`, so one balance shortfall alone")
    a("already scores 0.28. A customer below 0.2 has had no shortfall in the")
    a("window and therefore has no short balance to re-debit: that row is 0.0%")
    a("by construction, not by policy. Comparing against it would manufacture a")
    a("result. The trend below runs across the bands where re-debiting is")
    a("actually possible.")
    a("")
    if len(live) >= 2:
        lo, hi = live[0], live[-1]
        series = [b["nsf_retry_share"] for b in live]
        monotone = all(x >= y for x, y in zip(series, series[1:], strict=False))
        nsf_falls = hi["nsf_retry_share"] < lo["nsf_retry_share"]
        link_rises = hi["link_share"] > lo["link_share"]
        stop_rises = hi["stop_share"] > lo["stop_share"]
        a(f"From {lo['band']} to {hi['band']}:")
        a("")
        a(
            "- re-debits on a short balance: **"
            + " → ".join(f"{x:.1%}" for x in series)
            + "** "
            + (
                "✅ falls, monotonically"
                if nsf_falls and monotone
                else ("✅ falls" if nsf_falls else "⚠️ **RISES**")
            )
        )
        a(
            f"- payment link — the customer-controlled channel: "
            f"**{lo['link_share']:.1%} → {hi['link_share']:.1%}** "
            + ("✅ rises" if link_rises else "⚠️ **falls**")
        )
        a(
            f"- STOP: **{lo['stop_share']:.1%} → {hi['stop_share']:.1%}** "
            + ("✅ rises" if stop_rises else "⚠️ **falls**")
        )
        a(f"- escalate to a person: **{lo['escalate_share']:.1%} → {hi['escalate_share']:.1%}**")
        a("")
        if nsf_falls and link_rises:
            a("**The guardrail does what it claims.** As a customer becomes more")
            a("distressed the system debits them less and hands them more control")
            a("over when to pay. That is the shape `G-DISTRESS` and the `c_harm`")
            a("term were built to produce, and it is measured here rather than")
            a("inferred from the safety-tax number.")
        elif nsf_falls and stop_rises:
            # Re-debiting falls and STOP takes over, but the customer-controlled
            # channel does NOT. Saying "hands them more control over when to pay"
            # here — as this branch used to, because it was merged with the
            # link_rises case — directly contradicts the bullet three lines
            # above that flags the payment link falling. A generated report that
            # argues with itself is worse than one that reports a mixed result.
            a("**Re-debiting falls and the system more often stops entirely**,")
            a("which is the harm claim and it holds. But the substitution is")
            a("into STOP, not into the customer-controlled payment link, whose")
            a("share falls across the same bands. So the system leans off a")
            a("distressed account rather than handing them a better way to pay,")
            a("and only the first half of that is what `G-DISTRESS` was for.")
        elif nsf_falls:
            a("**Re-debiting falls, which is the main claim, but the substitution")
            a("is not clean** — the customer-controlled channel does not clearly")
            a("take over. Worth saying plainly rather than rounding up.")
        else:
            a("**This is the wrong direction and it is published as such.** The")
            a("guardrail is meant to make re-debiting a distressed account")
            a("expensive by construction, and on this cut it is not doing enough.")
            a("Do not claim the harm model works on the strength of the")
            a("safety-tax number alone.")
        a("")
    a("**What this is not.** It is a measurement of *our* behaviour, not of")
    a("outcomes for the customer: it says how often we re-debit a short balance,")
    a("not what that cost them in bank fees. The NSF-fee exposure is priced in")
    a("`c_harm` as a modelled cost, and no part of this repository observes a")
    a("real penalty fee. See the stress grid for what happens to the headline")
    a("when that pricing is removed altogether.")
    a("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


# -------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit trail, harm receipts, equity cut")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--customer", default=None, help="print one receipt and exit")
    ap.add_argument("--top", type=int, default=15, help="receipts to render")
    args = ap.parse_args()

    db = Path(args.db)
    if not db.exists():
        raise SystemExit(
            f"No database at {db}. Generate one: uv run python -m eval.run_experiment --seeds 1"
        )
    conn = _conn(db)

    if args.customer:
        print(receipt(conn, args.customer))
        return

    out = Path(args.out)
    rows = decision_rows(conn)
    write_csv(rows, out / "decisions.csv")
    n_receipts = write_receipts(conn, out / "receipts.md", args.top)
    bands = equity(conn)
    write_equity(bands, out / "equity.md")

    overridden = sum(r["policy_overridden"] for r in rows)
    print(f"{len(rows)} decisions -> {out / 'decisions.csv'}")
    print(f"  policy overrode the model on {overridden} ({overridden / max(1, len(rows)):.1%})")
    print(f"{n_receipts} harm receipts -> {out / 'receipts.md'}")
    print(f"{len(bands)} distress bands -> {out / 'equity.md'}")


if __name__ == "__main__":
    main()
