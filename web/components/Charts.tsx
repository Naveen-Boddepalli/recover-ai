/**
 * Hand-drawn SVG charts.
 *
 * Deliberately no charting library: three static charts do not justify pulling
 * a plotting runtime into the bundle, and inline SVG inherits the page's theme
 * tokens for free — the same figures render correctly in light and dark without
 * a second palette to keep in sync.
 */
import type { ClassLift, Proof } from "@/lib/api";

/** ₹ compact, sign OUTSIDE the symbol: -₹66K, never ₹-66K. */
const inr = (rupees: number) => {
  const a = Math.abs(rupees);
  const sign = rupees < 0 ? "-" : "";
  if (a >= 1e7) return `${sign}\u20b9${(a / 1e7).toFixed(1)}Cr`;
  if (a >= 1e5) return `${sign}\u20b9${(a / 1e5).toFixed(1)}L`;
  if (a >= 1e3) return `${sign}\u20b9${(a / 1e3).toFixed(0)}K`;
  return `${sign}\u20b9${a.toFixed(0)}`;
};

/** Panel 2 — incremental ₹ per failure class, greyed where the CI crosses zero. */
export function ClassBars({ rows }: { rows: ClassLift[] }) {
  const H_ROW = 30;
  const PAD_L = 172;
  const PAD_R = 64;
  const W = 900;
  const h = rows.length * H_ROW + 24;
  const max = Math.max(...rows.map((r) => r.incremental.paise / 100), 1);
  const scale = (v: number) => (v / max) * (W - PAD_L - PAD_R);

  return (
    <svg
      viewBox={`0 0 ${W} ${h}`}
      width="100%"
      height={h}
      role="img"
      aria-label="Incremental rupees recovered per failure class"
    >
      {rows.map((r, i) => {
        const y = i * H_ROW + 8;
        const w = Math.max(scale(r.incremental.paise / 100), 1);
        return (
          <g key={r.canonical_class}>
            <text
              x={PAD_L - 10}
              y={y + 13}
              textAnchor="end"
              className="axis-label"
              style={{
                fill: r.detectable ? "var(--text)" : "var(--faint)",
                fontSize: 12,
              }}
            >
              {r.canonical_class}
            </text>
            <rect
              x={PAD_L}
              y={y}
              width={w}
              height={17}
              rx={3}
              fill={r.detectable ? "var(--accent)" : "var(--faint)"}
              opacity={r.detectable ? 0.9 : 0.45}
            />
            <text
              x={PAD_L + w + 8}
              y={y + 13}
              className="axis-label"
              style={{ fontFamily: "var(--mono)" }}
            >
              {inr(r.incremental.paise / 100)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Panel 5 — the baseline ladder, with bootstrap CIs and the ceiling in blue. */
export function Ladder({ ladder }: { ladder: Proof["ladder"] }) {
  const W = 560;
  const H = 300;
  const PAD_B = 46;
  const PAD_T = 16;
  const PAD_L = 52;
  const lo = Math.min(0, ...ladder.map((d) => d.lo.paise / 100));
  const hi = Math.max(0, ...ladder.map((d) => d.hi.paise / 100));
  const y = (v: number) =>
    PAD_T + ((hi - v) / (hi - lo || 1)) * (H - PAD_T - PAD_B);
  const slot = (W - PAD_L) / ladder.length;
  const bw = slot * 0.5;
  const color = (k: string) =>
    k === "B3"
      ? "var(--accent)"
      : k === "B4"
        ? "var(--ceiling)"
        : "var(--faint)";

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      width="100%"
      height={H}
      role="img"
      aria-label="Baseline ladder B0 to B4, incremental rupees versus holdout"
    >
      <line x1={PAD_L - 8} x2={W} y1={y(0)} y2={y(0)} stroke="var(--line)" />
      <text x={4} y={y(hi) + 4} className="axis-label">
        {inr(hi)}
      </text>
      <text x={4} y={y(0) + 4} className="axis-label">
        0
      </text>
      {ladder.map((d, i) => {
        const cx = PAD_L + i * slot + slot / 2;
        const v = d.incremental.paise / 100;
        const top = Math.min(y(v), y(0));
        const height = Math.abs(y(v) - y(0));
        return (
          <g key={d.key}>
            <rect
              x={cx - bw / 2}
              y={top}
              width={bw}
              height={Math.max(height, 1)}
              rx={3}
              fill={color(d.key)}
              opacity={d.key === "B3" ? 0.95 : 0.6}
            />
            <line
              x1={cx}
              x2={cx}
              y1={y(d.lo.paise / 100)}
              y2={y(d.hi.paise / 100)}
              stroke="var(--text)"
              strokeWidth={1.2}
              opacity={0.75}
            />
            <line
              x1={cx - 5}
              x2={cx + 5}
              y1={y(d.hi.paise / 100)}
              y2={y(d.hi.paise / 100)}
              stroke="var(--text)"
              strokeWidth={1.2}
              opacity={0.75}
            />
            <line
              x1={cx - 5}
              x2={cx + 5}
              y1={y(d.lo.paise / 100)}
              y2={y(d.lo.paise / 100)}
              stroke="var(--text)"
              strokeWidth={1.2}
              opacity={0.75}
            />
            <text
              x={cx}
              y={H - 26}
              textAnchor="middle"
              className="axis-label"
              style={{
                fill: d.key === "B3" ? "var(--accent)" : "var(--muted)",
                fontWeight: 600,
              }}
            >
              {d.key}
            </text>
            <text
              x={cx}
              y={H - 11}
              textAnchor="middle"
              className="axis-label"
              style={{ fontFamily: "var(--mono)" }}
            >
              {inr(v)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Panel 5 — reliability diagram. The headline model metric, not AUC. */
export function Reliability({ points }: { points: Proof["reliability"] }) {
  const S = 300;
  const P = 34;
  const x = (v: number) => P + v * (S - P * 1.2);
  const y = (v: number) => S - P - v * (S - P * 1.2);
  const path = points
    .map((p, i) => `${i ? "L" : "M"}${x(p.predicted)},${y(p.observed)}`)
    .join(" ");

  return (
    <svg
      viewBox={`0 0 ${S} ${S}`}
      width="100%"
      height={S}
      role="img"
      aria-label="Reliability diagram: predicted versus observed success probability"
    >
      <line
        x1={x(0)}
        y1={y(0)}
        x2={x(1)}
        y2={y(1)}
        stroke="var(--faint)"
        strokeDasharray="4 4"
      />
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(0)} stroke="var(--line)" />
      <line x1={x(0)} y1={y(0)} x2={x(0)} y2={y(1)} stroke="var(--line)" />
      <path d={path} fill="none" stroke="var(--accent)" strokeWidth={1.6} />
      {points.map((p) => (
        <circle
          key={p.bin}
          cx={x(p.predicted)}
          cy={y(p.observed)}
          r={4}
          fill="var(--accent)"
        />
      ))}
      <text x={S / 2} y={S - 6} textAnchor="middle" className="axis-label">
        predicted
      </text>
      <text
        x={10}
        y={S / 2}
        textAnchor="middle"
        className="axis-label"
        transform={`rotate(-90 10 ${S / 2})`}
      >
        observed
      </text>
    </svg>
  );
}
