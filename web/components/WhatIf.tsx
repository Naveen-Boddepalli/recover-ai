"use client";

/**
 * Panel 6 — re-decide the logged run at a different price of harm.
 *
 * The sliders move cost coefficients only. Each change re-evaluates
 * `expected_value` over every logged decision using the model's logged
 * probabilities, in closed form, server-side. Nothing is re-simulated and
 * nothing is written.
 *
 * The caveat under the sliders is not decoration. This re-decides on the
 * contexts the run actually produced; a real re-run at these prices would take
 * different actions and reach different states. That is why the panel reports
 * an action MIX and never a recovery or lift figure.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Knob, WhatIf } from "@/lib/api";
import { ApiError, get, pct } from "@/lib/api";

/** paise -> a short rupee label for slider readouts. */
function unitLabel(v: number, unit: string) {
  if (unit === "paise") return `₹${(v / 100).toFixed(2).replace(/\.00$/, "")}`;
  if (unit === "x") return `${v.toFixed(1)}×`;
  return `${v} ${unit}`;
}

function Bar({
  now,
  before,
  label,
}: {
  now: number;
  before: number;
  label: string;
}) {
  const delta = now - before;
  return (
    <div className="wi-bar">
      <div className="wi-bar-head">
        <span>{label}</span>
        <span className="mono">
          {pct(now)}
          {Math.abs(delta) >= 0.005 ? (
            <em className={delta > 0 ? "up" : "down"}>
              {" "}
              {delta > 0 ? "+" : ""}
              {pct(delta)}
            </em>
          ) : null}
        </span>
      </div>
      <div className="wi-track">
        <div className="wi-fill" style={{ width: `${Math.min(100, now * 100)}%` }} />
        <div className="wi-ghost" style={{ left: `${Math.min(100, before * 100)}%` }} />
      </div>
    </div>
  );
}

export function WhatIfPanel() {
  const [knobs, setKnobs] = useState<Knob[] | null>(null);
  const [values, setValues] = useState<Record<string, number>>({});
  const [data, setData] = useState<WhatIf | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    get<Knob[]>("/api/whatif/knobs")
      .then((ks) => {
        setKnobs(ks);
        setValues(Object.fromEntries(ks.map((k) => [k.key, k.default])));
      })
      .catch((e) =>
        setError(e instanceof ApiError ? e.detail : String(e)),
      );
  }, []);

  const query = useMemo(
    () =>
      Object.entries(values)
        .map(([k, v]) => `${encodeURIComponent(k)}=${v}`)
        .join("&"),
    [values],
  );

  const load = useCallback((qs: string) => {
    setPending(true);
    get<WhatIf>(`/api/whatif${qs ? `?${qs}` : ""}`)
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch((e) => setError(e instanceof ApiError ? e.detail : String(e)))
      .finally(() => setPending(false));
  }, []);

  // Debounced: dragging a slider must not fire a request per pixel.
  useEffect(() => {
    if (!knobs) return;
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => load(query), 120);
    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [query, knobs, load]);

  const reset = () => {
    if (knobs) setValues(Object.fromEntries(knobs.map((k) => [k.key, k.default])));
  };
  const dirty =
    knobs?.some((k) => values[k.key] !== k.default) ?? false;

  return (
    <section className="panel">
      <h2>6 · What if harm cost more?</h2>
      <p className="note">
        Move the price of harm and watch <code className="mono">STOP</code> take
        over the action mix. Every slider re-evaluates the EV rule over all{" "}
        {data ? data.n_decisions.toLocaleString("en-IN") : "—"} logged decisions
        server-side, in closed form.
      </p>

      {error ? <div className="callout bad">{error}</div> : null}
      {!knobs && !error ? <p className="note">Loading…</p> : null}

      {knobs ? (
        <div className="wi-grid">
          <div className="wi-knobs">
            {knobs.map((k) => (
              <label key={k.key} className="wi-knob">
                <span className="wi-knob-head">
                  <span>{k.label}</span>
                  <span className="mono">
                    {unitLabel(values[k.key] ?? k.default, k.unit)}
                    {values[k.key] !== k.default ? (
                      <em className="up">
                        {" "}
                        (was {unitLabel(k.default, k.unit)})
                      </em>
                    ) : null}
                  </span>
                </span>
                <input
                  type="range"
                  min={k.min}
                  max={k.max}
                  step={k.step}
                  value={values[k.key] ?? k.default}
                  onChange={(e) =>
                    setValues((v) => ({ ...v, [k.key]: Number(e.target.value) }))
                  }
                />
                <span className="wi-help">{k.help}</span>
              </label>
            ))}
            <button className="wi-reset" onClick={reset} disabled={!dirty}>
              Reset to shipped values
            </button>
          </div>

          <div className={`wi-out${pending ? " pending" : ""}`}>
            {data ? (
              <>
                <Bar label="STOP" now={data.stop_share} before={data.baseline_stop_share} />
                <Bar
                  label="Retry"
                  now={data.retry_share}
                  before={data.baseline_retry_share}
                />
                <Bar
                  label="Contact"
                  now={data.contact_share}
                  before={data.baseline_contact_share}
                />

                <dl className="wi-stats">
                  <div>
                    <dt>Decisions that change</dt>
                    <dd className="mono">
                      {data.changed.toLocaleString("en-IN")} ({pct(data.changed_share)})
                    </dd>
                  </div>
                  <div>
                    <dt>Total EV on these contexts</dt>
                    <dd className="mono">{data.total_ev.compact}</dd>
                  </div>
                  <div>
                    <dt>EV forgone to the gate</dt>
                    <dd className="mono">{data.safety_tax.compact}</dd>
                  </div>
                </dl>

                <div className="callout">
                  <strong>Read this as a decision mix, not a forecast.</strong>{" "}
                  {data.caveat}
                </div>
              </>
            ) : (
              <p className="note">Loading…</p>
            )}
          </div>
        </div>
      ) : null}
    </section>
  );
}
