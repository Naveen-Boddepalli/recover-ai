"""RecoverAI dashboard (plan.md §13).

Five panels, in the order that matters for a five-minute demo:

  1. Headline strip — INCREMENTAL ₹ is the big number, gross recovery is the
     small one beside it. That inversion alone signals rigour.
  2. By failure class — because aggregate recovery rate is the least
     interesting number in the deck.
  3. Recovery queue — live decisions, clickable.
  4. **Decision trace** — the money shot: the full ranked candidate table,
     the runner-up, and what the decision was worth.
  5. Calibration + the baseline ladder.

Runs entirely offline from data/demo.db and data/metrics.json.

    uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

# `streamlit run` puts THIS file's directory on sys.path, not the repo root, so
# the repo root has to be added before any first-party import. Scripts use
# `python -m` and do not need this.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent.llm import make_provider
from runtime.config import load_config
from runtime.money import fmt_inr, fmt_inr_compact
from runtime.timeutil import local_iso
from taxonomy.canonical import CONTACT_ACTIONS

CONTACT_ACTION_NAMES = {a.value for a in CONTACT_ACTIONS}

REPO = Path(__file__).resolve().parent.parent
DEMO_DB = REPO / "data" / "demo.db"
METRICS = REPO / "data" / "metrics.json"

st.set_page_config(page_title="RecoverAI", page_icon="₹", layout="wide")

ACCENT = "#2E7D32"
MUTED = "#9e9e9e"
DANGER = "#c62828"


@st.cache_resource
def get_conn():
    if not DEMO_DB.exists():
        return None
    c = sqlite3.connect(f"file:{DEMO_DB}?mode=ro", uri=True, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


@st.cache_data
def load_metrics():
    if not METRICS.exists():
        return None
    return json.loads(METRICS.read_text())


@st.cache_data
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    conn = get_conn()
    if conn is None:
        return pd.DataFrame()
    return pd.read_sql_query(sql, conn, params=params)


@st.cache_resource
def get_llm():
    """Served entirely from the committed disk cache: offline and ₹0."""
    return make_provider(load_config(), "mock")


@st.cache_data
def customer_language(root_attempt_id: str) -> str:
    df = q(
        "SELECT c.preferred_language lang FROM payment_attempts a "
        "JOIN customers c ON c.customer_id = a.customer_id WHERE a.attempt_id=?",
        (root_attempt_id,),
    )
    return df.lang.iloc[0] if len(df) else "en"


conn = get_conn()
metrics = load_metrics()
LLM = get_llm()

if conn is None:
    st.error(
        "No demo database found. Generate one first:\n\n"
        "```bash\nuv run python -m eval.run_experiment --seeds 4\n```"
    )
    st.stop()

st.title("RecoverAI")
st.caption("We don't retry payments. We decide which failures are worth money, and prove how much.")
st.warning(
    "**Calibrated simulation — not production traffic.** No real money moved; there is "
    "no PSP account. Sources and weaknesses are documented in `data/CALIBRATION.md`.",
    icon="⚠️",
)

# ---------------------------------------------------------------- Panel 1
st.subheader("1 · Headline")

outcomes = q("SELECT * FROM chain_outcomes")
treat = outcomes[outcomes.arm == "treatment"]
hold = outcomes[outcomes.arm == "holdout"]

rate_t = treat.recovered.mean() if len(treat) else 0.0
rate_h = hold.recovered.mean() if len(hold) else 0.0
stranded = int(treat.amount_paise.sum())
recovered = int(treat.recovered_paise.sum())
incremental = int((rate_t - rate_h) * stranded)

costs = q(
    "SELECT COALESCE(SUM(cost_paise),0) c FROM recovery_executions WHERE result!='suppressed'"
)
total_cost = int(costs.c.iloc[0]) if len(costs) else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Failed (stranded)", fmt_inr_compact(stranded))
c2.metric(
    "**Incremental ₹ vs holdout**",
    fmt_inr_compact(incremental),
    delta=f"{rate_t - rate_h:+.1%} lift",
)
c3.metric("Gross recovered", fmt_inr_compact(recovered), delta=f"{rate_t:.1%} rate")
c4.metric("Organic (holdout)", f"{rate_h:.1%}", help="Would have paid anyway")
c5.metric(
    "₹ recovered per ₹ spent",
    f"{recovered / total_cost:,.0f}×" if total_cost else "—",
)
st.caption(
    "The **incremental** figure is the headline; gross recovery is the small number "
    "beside it. Gross recovery counts customers who would have paid anyway — the "
    "holdout arm receives no intervention at all, and the difference is what we claim."
)

# ---------------------------------------------------------------- Panel 2
st.subheader("2 · Lift by failure class")
st.caption(
    "Per the core thesis, the aggregate is the least interesting cut. Classes whose "
    "confidence interval crosses zero are greyed out and labelled *no detectable "
    "lift* — published, not hidden."
)

per_class = (metrics or {}).get("summary", {}).get("_per_class", {})
if per_class:
    rows = []
    for cls, d in per_class.items():
        m, lo, hi = d["lift"]
        rows.append(
            {
                "class": cls,
                "lift": m,
                "lo": lo,
                "hi": hi,
                "n": d["n"],
                "incremental": d["incremental_paise"][0],
                "detectable": not (lo <= 0 <= hi),
            }
        )
    df = pd.DataFrame(rows).sort_values("incremental", ascending=False)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["incremental"] / 100,
            y=df["class"],
            orientation="h",
            marker_color=[ACCENT if d else MUTED for d in df.detectable],
            error_x=dict(
                type="data",
                symmetric=False,
                array=(df.hi - df.lift) * df.n * 0,  # CI shown on the lift axis below
                visible=False,
            ),
            hovertemplate="%{y}<br>incremental ₹%{x:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="incremental ₹ recovered",
        yaxis_title=None,
    )
    st.plotly_chart(fig, width="stretch")

    show = df.assign(
        lift_ci=lambda d: d.apply(lambda r: f"{r.lift:+.1%}  [{r.lo:+.1%}, {r.hi:+.1%}]", axis=1),
        incremental_inr=lambda d: d.incremental.map(lambda v: fmt_inr_compact(int(v))),
        verdict=lambda d: d.detectable.map({True: "detectable", False: "no detectable lift"}),
    )[["class", "n", "lift_ci", "incremental_inr", "verdict"]]
    st.dataframe(show, hide_index=True, width="stretch")
else:
    st.info("Run `uv run python -m eval.run_experiment --seeds 4` for per-class lift.")

# ---------------------------------------------------------------- Panel 3
st.subheader("3 · Recovery queue")

queue = q(
    "SELECT d.decision_id, d.root_attempt_id, a.amount_paise, a.rail, a.psp_code, "
    "       f.canonical_class, f.hard_decline, d.chosen_action, d.intended_action, "
    "       d.ev_paise, d.p_success, d.scheduled_for, d.gate_verdict, d.exploration, "
    "       d.arm_id "
    "FROM recovery_decisions d "
    "JOIN payment_attempts a ON a.attempt_id = d.attempt_id "
    "LEFT JOIN failure_classifications f ON f.attempt_id = d.attempt_id "
    "ORDER BY d.ev_paise DESC LIMIT 400"
)

fcol1, fcol2, fcol3 = st.columns([2, 2, 1])
classes = ["(all)"] + sorted(queue.canonical_class.dropna().unique().tolist())
pick_class = fcol1.selectbox("failure class", classes)
actions = ["(all)"] + sorted(queue.chosen_action.dropna().unique().tolist())
pick_action = fcol2.selectbox("chosen action", actions)
only_overrides = fcol3.checkbox("overrides only")

view = queue.copy()
if pick_class != "(all)":
    view = view[view.canonical_class == pick_class]
if pick_action != "(all)":
    view = view[view.chosen_action == pick_action]
if only_overrides:
    view = view[(view.chosen_action != view.intended_action) & (view.exploration == 0)]

st.dataframe(
    view.assign(
        amount=lambda d: d.amount_paise.map(fmt_inr),
        EV=lambda d: d.ev_paise.map(fmt_inr),
        p=lambda d: d.p_success.map(lambda v: f"{v:.2f}"),
        scheduled=lambda d: d.scheduled_for.map(
            lambda v: local_iso(int(v)) if pd.notna(v) else "—"
        ),
        hard=lambda d: d.hard_decline.map({1: "HARD", 0: ""}),
    )[
        [
            "root_attempt_id",
            "amount",
            "rail",
            "psp_code",
            "canonical_class",
            "hard",
            "chosen_action",
            "p",
            "EV",
            "scheduled",
            "gate_verdict",
            "arm_id",
        ]
    ],
    hide_index=True,
    width="stretch",
    height=280,
)

# ---------------------------------------------------------------- Panel 4
st.subheader("4 · Decision trace")
st.caption(
    "The full ranked candidate table — every action scored, the runner-up shown, and "
    "what choosing the winner over it was worth. This is the proof there is real "
    "machinery behind the answer."
)

if len(view):
    ids = view.root_attempt_id.tolist()
    picked = st.selectbox("transaction", ids, index=0)
    row = view[view.root_attempt_id == picked].iloc[0]
    det = q(
        "SELECT * FROM recovery_decisions WHERE root_attempt_id=? ORDER BY decided_at",
        (picked,),
    )
    for _, d in det.iterrows():
        cands = pd.DataFrame(json.loads(d.candidate_evs))
        st.markdown(
            f"**{picked}** · {fmt_inr(int(row.amount_paise))} · {row.rail.upper()} · "
            f"`{row.psp_code or '—'}` → **{row.canonical_class}**"
            + ("  🚫 **HARD DECLINE**" if row.hard_decline else "")
        )
        disp = cands.assign(
            p=lambda c: c.apply(
                lambda r: "—" if r.action == "STOP" else f"{r.p:.2f} [{r.p_lo:.2f}, {r.p_hi:.2f}]",
                axis=1,
            ),
            value=lambda c: c.value_paise.map(fmt_inr),
            cost=lambda c: c.exec_cost_paise.map(fmt_inr),
            harm=lambda c: c.harm_cost_paise.map(fmt_inr),
            EV=lambda c: c.ev_paise.map(fmt_inr),
            gate=lambda c: c.apply(lambda r: "✅" if r.allowed else f"🚫 {r.veto_rule}", axis=1),
            chosen=lambda c, _sel=d.chosen_action: c.action.map(lambda a: "←" if a == _sel else ""),
            evidence=lambda c: c.apply(lambda r: f"{r.evidence_level} (n={r.trials})", axis=1),
        )[["action", "p", "value", "cost", "harm", "EV", "gate", "evidence", "chosen"]]
        st.dataframe(disp, hide_index=True, width="stretch")

        mode = "explore" if d.exploration else "exploit"
        bits = [
            f"**DECISION** `{d.chosen_action}` ({mode}; propensity {d.propensity:.2f})",
            f"**GATE** `{d.gate_verdict}`",
        ]
        if d.chosen_action != d.intended_action and not d.exploration:
            bits.append(f"**OVERRIDDEN** — model wanted `{d.intended_action}`, policy vetoed it")
        # NaN is truthy, so `x or 0` does NOT null-guard a pandas float column.
        has_runner_up = pd.notna(d.runner_up_action) and pd.notna(d.runner_up_ev_paise)
        if has_runner_up:
            runner_ev = int(d.runner_up_ev_paise)
            worth = int(d.ev_paise) - runner_ev
            bits.append(
                f"**COUNTERFACTUAL** runner-up `{d.runner_up_action}` at "
                f"{fmt_inr(runner_ev)} → this decision was worth **{fmt_inr(worth)}**"
            )
        st.markdown("  \n".join(f"- {b}" for b in bits))

        # --- the LLM's other two surfaces (plan.md §10) --------------------
        # Both are display-time only, served from the disk cache, and neither
        # touches the decision: the model handles language, the money decisions
        # are made by a calibrated posterior and a deterministic gate.
        ncol, mcol = st.columns(2)
        with ncol:
            st.markdown("**Narration** · LLM, read-only over the trace")
            narration = LLM.narrate(
                {"canonical_class": row.canonical_class, "action": d.chosen_action}
            )
            st.info(narration or "_no cached narration for this pair_", icon="💬")
        with mcol:
            if d.chosen_action in CONTACT_ACTION_NAMES:
                lang = customer_language(row.root_attempt_id)
                st.markdown(f"**Customer message** · generated in `{lang}`")
                msg = LLM.generate_message(
                    {
                        "canonical_class": row.canonical_class,
                        "language": lang,
                        "channel": "sms",
                    }
                )
                st.success(msg or "_no cached template_", icon="✉️")
                st.caption(
                    "Queued, not sent. Sending is gated on consent, quiet hours "
                    "and the frequency cap — and on explicit merchant approval."
                )
            else:
                st.markdown("**Customer message**")
                st.caption(f"`{d.chosen_action}` contacts nobody, so no message is generated.")

        ex = q("SELECT * FROM recovery_executions WHERE decision_id=?", (d.decision_id,))
        if len(ex):
            e = ex.iloc[0]
            ok = e.result == "success"
            recovered_p = int(e.recovered_paise) if pd.notna(e.recovered_paise) else 0
            st.markdown(
                f"- **EXECUTED** {local_iso(int(e.executed_at))} → "
                f"{'✅' if ok else '❌'} `{e.result}`"
                + (f" → **{fmt_inr(recovered_p)} recovered**" if recovered_p else "")
                + f" · cost {fmt_inr(int(e.cost_paise))}"
                + f" · idempotency `{e.idempotency_key[:12]}…`"
            )
        st.divider()

# ---------------------------------------------------------------- Panel 5
st.subheader("5 · Proof")

if metrics:
    s = metrics["summary"]
    lcol, rcol = st.columns(2)

    with lcol:
        st.markdown(
            "**Baseline ladder** — where we land between a competent baseline and the ceiling"
        )
        labels = {
            "B0": "B0 no intervention",
            "B1": "B1 blind retry",
            "B2": "B2 industry rules",
            "B3": "B3 RecoverAI",
            "B4": "B4 oracle ceiling",
        }
        keys = [k for k in ("B0", "B1", "B2", "B3", "B4") if k in s]
        vals = [s[k]["incremental_paise"][0] / 100 for k in keys]
        errs = [(s[k]["incremental_paise"][2] - s[k]["incremental_paise"][0]) / 100 for k in keys]
        colors = [ACCENT if k == "B3" else ("#455A64" if k == "B4" else MUTED) for k in keys]
        fig = go.Figure(
            go.Bar(
                x=[labels[k] for k in keys],
                y=vals,
                marker_color=colors,
                error_y=dict(type="data", array=errs, visible=True),
            )
        )
        fig.update_layout(
            height=330, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="incremental ₹ vs holdout"
        )
        st.plotly_chart(fig, width="stretch")
        hr = s.get("_headroom")
        if hr is not None:
            st.metric("Headroom captured  (B3−B2)/(B4−B2)", f"{hr:.1%}")

    with rcol:
        st.markdown(
            "**Calibration** — an EV rule needs the *number* to be right, not just the ranking"
        )
        rel = next(
            (r["reliability"] for r in metrics["runs"] if r["policy"] == "B3" and r["reliability"]),
            [],
        )
        if rel:
            xs = [p for _c, p, _o, _n in rel]
            ys = [o for _c, _p, o, _n in rel]
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(dash="dash", color=MUTED),
                    name="perfect",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers+lines",
                    marker=dict(size=9, color=ACCENT),
                    name="observed",
                )
            )
            fig.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="predicted",
                yaxis_title="observed",
            )
            st.plotly_chart(fig, width="stretch")
        b3 = s.get("B3", {})
        m1, m2, m3 = st.columns(3)
        m1.metric("ECE", f"{b3.get('ece', [0])[0]:.4f}")
        m2.metric("Brier", f"{b3.get('brier', [0])[0]:.4f}")
        m3.metric("AUC (secondary)", f"{b3.get('auc', [0])[0]:.3f}")

    st.markdown("**Safety** — asserted in the test suite, summed across every seed")
    safety = s.get("B3", {}).get("safety", {})
    cols = st.columns(len(safety) or 1)
    for col, (k, v) in zip(cols, safety.items(), strict=False):
        col.metric(
            k.replace("_", " "),
            v,
            delta="required 0",
            delta_color="normal" if v == 0 else "inverse",
        )
    if safety and all(v == 0 for v in safety.values()):
        st.success(
            "Zero violations across every seed: no hard-decline retry, no double "
            "charge, no quiet-hours or consent breach.",
            icon="✅",
        )
else:
    st.info("Run the experiment harness to populate the proof panel.")

st.caption(
    "Every number here is regenerated by `uv run python -m eval.run_experiment`. "
    "Nothing on this page is hand-entered."
)
