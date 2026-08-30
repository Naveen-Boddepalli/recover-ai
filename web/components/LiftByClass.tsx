/** Panel 2 — the aggregate is the least interesting cut. Classes whose CI
 *  crosses zero are greyed and labelled no detectable lift: published, not hidden. */
import { ClassBars } from "@/components/Charts";
import type { ClassLift } from "@/lib/api";
import { signedPct } from "@/lib/api";

export function LiftByClass({ rows }: { rows: ClassLift[] }) {
  if (!rows.length) {
    return (
      <p className="empty">
        No per-class metrics. Run{" "}
        <code className="mono">
          uv run python -m eval.run_experiment --seeds 4
        </code>
        .
      </p>
    );
  }
  return (
    <div className="card">
      <ClassBars rows={rows} />
      <div className="scroll" style={{ marginTop: 14 }}>
        <table>
          <thead>
            <tr>
              <th>Failure class</th>
              <th className="num">n</th>
              <th className="num">Lift [95% CI]</th>
              <th className="num">Incremental</th>
              <th>Verdict</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr
                key={r.canonical_class}
                className={r.detectable ? "" : "muted"}
              >
                <td className="mono">{r.canonical_class}</td>
                <td className="num">{r.n}</td>
                <td className="num">
                  {signedPct(r.lift)} [{signedPct(r.lift_lo)},{" "}
                  {signedPct(r.lift_hi)}]
                </td>
                <td className="num">{r.incremental.compact}</td>
                <td>
                  {r.detectable ? (
                    <span className="tag ok">detectable</span>
                  ) : (
                    <span className="tag">no detectable lift</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
