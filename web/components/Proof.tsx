/** Panel 5 — where we land between a competent baseline and an unreachable
 *  ceiling, whether the probabilities are numerically right, and the safety
 *  counters that the test suite asserts to zero. */
import { Ladder, Reliability } from "@/components/Charts";
import type { Proof } from "@/lib/api";
import { pct } from "@/lib/api";

export function ProofPanel({ p }: { p: Proof }) {
  const clean = Object.values(p.safety).every((v) => v === 0);
  const fmt = (v: number | null, digits: number) =>
    v === null ? "—" : v.toFixed(digits);

  return (
    <>
      <div className="grid cols-2">
        <div className="card">
          <div className="step-title">
            Baseline ladder · incremental ₹ vs holdout
          </div>
          <Ladder ladder={p.ladder} />
          <ul className="bullets">
            <li>
              <strong>Headroom captured</strong> (B3−B2)/(B4−B2):{" "}
              <strong>{p.headroom === null ? "—" : pct(p.headroom)}</strong> —
              B2 is the honest bar, not B0.
            </li>
            <li>
              B4 is unreachable by construction: the simulator holds a hidden
              per-customer liquidity latent the agent&apos;s features cannot
              recover.
            </li>
            <li>
              Whiskers are bootstrap 95% CIs over {p.n_seeds ?? "?"} seeds.
            </li>
          </ul>
        </div>

        <div className="card">
          <div className="step-title">
            Calibration · an EV rule needs the number, not the ranking
          </div>
          <div style={{ maxWidth: 340, margin: "0 auto" }}>
            <Reliability points={p.reliability} />
          </div>
          <div className="grid cols-3" style={{ marginTop: 12 }}>
            <div className="tile">
              <div className="label">ECE</div>
              <div className="value" style={{ fontSize: 20 }}>
                {fmt(p.calibration.ece, 4)}
              </div>
            </div>
            <div className="tile">
              <div className="label">Brier</div>
              <div className="value" style={{ fontSize: 20 }}>
                {fmt(p.calibration.brier, 4)}
              </div>
            </div>
            <div className="tile">
              <div className="label">
                AUC <span style={{ textTransform: "none" }}>(secondary)</span>
              </div>
              <div className="value" style={{ fontSize: 20 }}>
                {fmt(p.calibration.auc, 3)}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <div className="step-title">
          Safety · asserted in the test suite, summed across every seed
        </div>
        <div className="grid cols-5">
          {Object.entries(p.safety).map(([k, v]) => (
            <div className="tile" key={k}>
              <div className="label">{k.replaceAll("_", " ")}</div>
              <div
                className="value"
                style={{ color: v === 0 ? "var(--accent)" : "var(--danger)" }}
              >
                {v}
              </div>
              <div className="sub">required 0</div>
            </div>
          ))}
        </div>
        {clean ? (
          <div className="callout good" style={{ marginTop: 14 }}>
            Zero violations across every seed: no hard-decline retry, no double
            charge, no quiet-hours or consent breach.
          </div>
        ) : (
          <div className="callout bad" style={{ marginTop: 14 }}>
            A safety counter is non-zero. The build should be failing — see{" "}
            <code className="mono">tests/test_policy_gate.py</code>.
          </div>
        )}
      </div>
    </>
  );
}
