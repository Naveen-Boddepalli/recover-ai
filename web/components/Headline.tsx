/** Panel 1 — incremental ₹ is the headline; gross recovery is the small number
 *  beside it. Gross recovery counts customers who would have paid anyway. */
import type { Headline } from "@/lib/api";
import { pct, signedPct } from "@/lib/api";

function Tile({
  label,
  value,
  sub,
  hero = false,
}: {
  label: string;
  value: string;
  sub?: React.ReactNode;
  hero?: boolean;
}) {
  return (
    <div className={`card tile${hero ? " hero" : ""}`}>
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub ? <div className="sub">{sub}</div> : null}
    </div>
  );
}

export function HeadlineStrip({ h }: { h: Headline }) {
  return (
    <>
      <div className="grid cols-5">
        <Tile
          label="Failed (stranded)"
          value={h.stranded.compact}
          sub={`${h.n_treatment} chains`}
        />
        <Tile
          hero
          label="Incremental ₹ vs holdout"
          value={h.incremental.compact}
          sub={<span className="delta-up">{signedPct(h.lift)} lift</span>}
        />
        <Tile
          label="Gross recovered"
          value={h.recovered.compact}
          sub={`${pct(h.rate_treatment)} rate`}
        />
        <Tile
          label="Organic (holdout)"
          value={pct(h.rate_holdout)}
          sub={`${h.n_holdout} chains · would have paid anyway`}
        />
        <Tile
          label="₹ recovered per ₹ spent"
          value={
            h.roi === null
              ? "—"
              : `${Math.round(h.roi).toLocaleString("en-IN")}×`
          }
          sub={`${h.spent.compact} spent`}
        />
      </div>
      <p className="note" style={{ marginTop: 14 }}>
        The <strong>incremental</strong> figure is the headline. The holdout arm
        receives no intervention at all, and the difference between the arms is
        what we claim — gross recovery counts customers who would have paid
        anyway.
      </p>
    </>
  );
}
