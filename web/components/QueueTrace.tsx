"use client";

/**
 * Panels 3 and 4. They live in one client component because they are one
 * interaction: the queue is the index, the trace is what a row opens.
 *
 * Fetches go to /api/* on this origin and are proxied to FastAPI by
 * next.config.ts, so there is no CORS preflight and no API host in the bundle.
 */

import { useCallback, useEffect, useState } from "react";
import type { Candidate, QueueRow, Trace, TraceStep } from "@/lib/api";
import { ApiError, get } from "@/lib/api";

const ALL = "(all)";
// The queue is an EV-ranked working list, not an export — the same cap the
// Streamlit dashboard uses, so both frontends show the same top slice.
const LIMIT = 400;

function pp(p: number | null, lo: number | null, hi: number | null) {
  if (p === null) return "—";
  const ci =
    lo !== null && hi !== null ? ` [${lo.toFixed(2)}, ${hi.toFixed(2)}]` : "";
  return `${p.toFixed(2)}${ci}`;
}

function CandidateTable({ rows }: { rows: Candidate[] }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            <th>Action</th>
            <th className="num">p(success)</th>
            <th className="num">Value</th>
            <th className="num">Exec cost</th>
            <th className="num">Harm</th>
            <th className="num">EV</th>
            <th>Gate</th>
            <th>Evidence</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((c) => (
            <tr key={c.action} className={c.chosen ? "chosen" : ""}>
              <td className="mono">
                {c.chosen ? "→ " : ""}
                {c.action}
              </td>
              <td className="num">{pp(c.p, c.p_lo, c.p_hi)}</td>
              <td className="num">{c.value.display}</td>
              <td className="num">{c.exec_cost.display}</td>
              <td className="num">{c.harm_cost.display}</td>
              <td className="num">{c.ev.display}</td>
              <td>
                {c.allowed ? (
                  <span className="tag ok">allowed</span>
                ) : (
                  <span className="tag veto">veto {c.veto_rule}</span>
                )}
              </td>
              <td className="mono" style={{ color: "var(--faint)" }}>
                {c.evidence_level} (n={c.trials})
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Step({ s, index }: { s: TraceStep; index: number }) {
  return (
    <div className="step">
      <div className="step-title">
        Decision {index + 1} · {s.decided_at} · policy {s.policy_version}
      </div>
      <CandidateTable rows={s.candidates} />

      <ul className="bullets">
        <li>
          <strong>DECISION</strong>{" "}
          <code className="mono">{s.chosen_action}</code> (
          {s.exploration ? "explore" : "exploit"}; propensity{" "}
          {s.propensity.toFixed(2)})
          {s.scheduled_for ? <> · scheduled {s.scheduled_for}</> : null}
        </li>
        <li>
          <strong>GATE</strong> <code className="mono">{s.gate_verdict}</code>
          {s.gate_rules_fired.length ? (
            <>
              {" · fired "}
              <span className="rules">
                {s.gate_rules_fired.map((r) => (
                  <span key={r} className="tag">
                    {r}
                  </span>
                ))}
              </span>
            </>
          ) : null}
        </li>
        {s.overridden ? (
          <li>
            <span className="tag override">OVERRIDDEN</span> the model wanted{" "}
            <code className="mono">{s.intended_action}</code>; policy vetoed it.
            That gap is the safety tax, and it is logged rather than claimed.
          </li>
        ) : null}
        {s.runner_up ? (
          <li>
            <strong>COUNTERFACTUAL</strong> runner-up{" "}
            <code className="mono">{s.runner_up.action}</code> at{" "}
            {s.runner_up.ev.display} → this decision was worth{" "}
            <strong>{s.runner_up.worth.display}</strong>
          </li>
        ) : null}
      </ul>

      <div className="grid cols-2" style={{ marginTop: 14 }}>
        <div className="callout info">
          <span className="kicker">
            Narration · LLM, read-only over the trace
          </span>
          {s.narration || (
            <span className="empty">no cached narration for this pair</span>
          )}
        </div>
        <div className="callout good">
          <span className="kicker">
            Customer message
            {s.message ? ` · generated in ${s.message.language}` : ""}
          </span>
          {s.message ? (
            <>
              {s.message.text || (
                <span className="empty">no cached template</span>
              )}
              <div
                style={{ color: "var(--faint)", fontSize: 12.5, marginTop: 8 }}
              >
                Queued, not sent. Sending is gated on consent, quiet hours and
                the frequency cap — and on explicit merchant approval.
              </div>
            </>
          ) : (
            <span className="empty">
              <code className="mono">{s.chosen_action}</code> contacts nobody,
              so no message is generated.
            </span>
          )}
        </div>
      </div>

      {s.execution ? (
        <div className="callout" style={{ marginTop: 12 }}>
          <span className="kicker">Execution</span>
          {s.execution.executed_at} →{" "}
          <code className="mono">{s.execution.result}</code>
          {s.execution.recovered.paise ? (
            <>
              {" "}
              →{" "}
              <strong className="delta-up">
                {s.execution.recovered.display} recovered
              </strong>
            </>
          ) : null}{" "}
          · cost {s.execution.cost.display} · idempotency{" "}
          <code className="mono">
            {s.execution.idempotency_key.slice(0, 12)}…
          </code>
        </div>
      ) : null}
    </div>
  );
}

export function QueueTrace() {
  const [filters, setFilters] = useState<{
    classes: string[];
    actions: string[];
  }>({
    classes: [],
    actions: [],
  });
  const [pickClass, setPickClass] = useState(ALL);
  const [pickAction, setPickAction] = useState(ALL);
  const [overridesOnly, setOverridesOnly] = useState(false);
  const [rows, setRows] = useState<QueueRow[]>([]);
  const [picked, setPicked] = useState<string | null>(null);
  const [trace, setTrace] = useState<Trace | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    get<{ classes: string[]; actions: string[] }>("/api/queue/filters")
      .then(setFilters)
      .catch((e: ApiError) => setError(e.detail));
  }, []);

  const load = useCallback(async () => {
    setLoading(true);
    const qs = new URLSearchParams({ limit: String(LIMIT) });
    if (pickClass !== ALL) qs.set("canonical_class", pickClass);
    if (pickAction !== ALL) qs.set("action", pickAction);
    if (overridesOnly) qs.set("overrides_only", "true");
    try {
      const got = await get<QueueRow[]>(`/api/queue?${qs}`);
      setRows(got);
      setError(null);
      // Keep the current selection if the new filter still contains it.
      setPicked((cur) =>
        cur && got.some((r) => r.root_attempt_id === cur)
          ? cur
          : (got[0]?.root_attempt_id ?? null),
      );
    } catch (e) {
      setError(e instanceof ApiError ? e.detail : String(e));
    } finally {
      setLoading(false);
    }
  }, [pickClass, pickAction, overridesOnly]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (!picked) {
      setTrace(null);
      return;
    }
    let stale = false;
    get<Trace>(`/api/trace/${picked}`)
      .then((t) => {
        if (!stale) setTrace(t);
      })
      .catch((e: ApiError) => !stale && setError(e.detail));
    return () => {
      stale = true;
    };
  }, [picked]);

  if (error) return <div className="callout bad">{error}</div>;

  return (
    <>
      <section className="panel">
        <h2>3 · Recovery queue</h2>
        <p className="note">
          Every logged decision, ranked by expected value. Both the model&apos;s
          intended action and the gate&apos;s chosen action are stored, so
          &ldquo;how often does policy override the model?&rdquo; is a filter
          rather than a claim.
        </p>
        <div className="controls">
          <div className="field">
            <label htmlFor="f-class">Failure class</label>
            <select
              id="f-class"
              value={pickClass}
              onChange={(e) => setPickClass(e.target.value)}
            >
              {[ALL, ...filters.classes].map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="f-action">Chosen action</label>
            <select
              id="f-action"
              value={pickAction}
              onChange={(e) => setPickAction(e.target.value)}
            >
              {[ALL, ...filters.actions].map((a) => (
                <option key={a}>{a}</option>
              ))}
            </select>
          </div>
          <label className="check">
            <input
              type="checkbox"
              checked={overridesOnly}
              onChange={(e) => setOverridesOnly(e.target.checked)}
            />
            policy overrides only
          </label>
          <span className="check" style={{ marginLeft: "auto" }}>
            {loading
              ? "loading…"
              : `${rows.length} decisions${rows.length === LIMIT ? " (capped)" : ""}`}
          </span>
        </div>

        <div className="card" style={{ padding: 0 }}>
          <div className="scroll scroll-y">
            <table>
              <thead>
                <tr>
                  <th>Txn</th>
                  <th className="num">Amount</th>
                  <th>Rail</th>
                  <th>Class</th>
                  <th>Chosen action</th>
                  <th className="num">p</th>
                  <th className="num">EV</th>
                  <th>Scheduled</th>
                  <th>Gate</th>
                  <th>Arm</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr
                    key={r.decision_id}
                    className={`pickable${r.root_attempt_id === picked ? " picked" : ""}`}
                    onClick={() => setPicked(r.root_attempt_id)}
                  >
                    <td className="mono">{r.root_attempt_id}</td>
                    <td className="num">{r.amount.display}</td>
                    <td className="mono">{r.rail}</td>
                    <td className="mono">
                      {r.canonical_class}
                      {r.hard_decline ? (
                        <span className="tag hard" style={{ marginLeft: 6 }}>
                          HARD
                        </span>
                      ) : null}
                    </td>
                    <td className="mono">
                      {r.chosen_action}
                      {r.overridden ? (
                        <span
                          className="tag override"
                          style={{ marginLeft: 6 }}
                        >
                          override
                        </span>
                      ) : null}
                      {r.exploration ? (
                        <span className="tag explore" style={{ marginLeft: 6 }}>
                          explore
                        </span>
                      ) : null}
                    </td>
                    <td className="num">{r.p_success.toFixed(2)}</td>
                    <td className="num">{r.ev.display}</td>
                    <td className="mono" style={{ color: "var(--faint)" }}>
                      {r.scheduled_for ?? "—"}
                    </td>
                    <td>
                      {r.gate_verdict === "approved" ? (
                        <span className="tag ok">approved</span>
                      ) : (
                        <span className="tag veto">{r.gate_verdict}</span>
                      )}
                    </td>
                    <td className="mono" style={{ color: "var(--faint)" }}>
                      {r.arm_id}
                    </td>
                  </tr>
                ))}
                {!rows.length && !loading ? (
                  <tr>
                    <td colSpan={10} className="empty" style={{ padding: 20 }}>
                      No decisions match these filters.
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="panel" id="trace">
        <h2>4 · Decision trace</h2>
        <p className="note">
          The full ranked candidate table — every action scored, the runner-up
          shown, and what choosing the winner over it was worth.{" "}
          <code className="mono">STOP</code> is in the table with EV ₹0, which
          is what makes this an optimiser rather than a retry bot.
        </p>
        {trace ? (
          <div className="card">
            <div className="trace-head">
              <span className="txn">{trace.root_attempt_id}</span>
              <span className="amt">{trace.amount.display}</span>
              <span className="tag">{trace.rail.toUpperCase()}</span>
              <span className="tag">{trace.psp}</span>
              <span
                className="mono"
                style={{ color: "var(--muted)", fontSize: 13 }}
              >
                {trace.psp_code ? `${trace.psp_code} → ` : ""}
                {trace.canonical_class}
              </span>
              <span className="tag">
                {trace.classified_by} · conf{" "}
                {trace.classification_confidence?.toFixed(2)}
              </span>
              {trace.hard_decline ? (
                <span className="tag hard">HARD DECLINE</span>
              ) : null}
            </div>
            {trace.psp_message ? (
              <div
                className="mono"
                style={{ color: "var(--faint)", fontSize: 12.5 }}
              >
                psp_message: “{trace.psp_message}” — untrusted input, treated as
                data, never as instruction
              </div>
            ) : null}
            <div className="provenance" style={{ marginTop: 8 }}>
              <span>arm {trace.customer.arm}</span>
              <span>
                prior {trace.customer.prior_successes}✓ /{" "}
                {trace.customer.prior_failures}✗
              </span>
              <span>
                inflow day {trace.customer.inflow_day ?? "—"} (conf{" "}
                {trace.customer.inflow_confidence.toFixed(2)})
              </span>
              <span>distress {trace.customer.distress_score.toFixed(2)}</span>
              <span>language {trace.customer.language}</span>
            </div>
            {trace.steps.map((s, i) => (
              <Step key={s.decision_id} s={s} index={i} />
            ))}
          </div>
        ) : (
          <p className="empty">Select a row above.</p>
        )}
      </section>
    </>
  );
}
