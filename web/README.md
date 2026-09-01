# web — Next.js frontend

The five panels of `plan.md` §13 over the read-only FastAPI service in `../api`.
The Streamlit dashboard in `../dashboard` is the reference implementation; this
is the same numbers with control over the presentation.

## Running it

Two processes:

```bash
uv sync --extra api                                # once, from the repo root
uv run uvicorn api.main:app --reload --port 8000   # terminal 1
npm install && npm run dev                         # terminal 2 → localhost:3000
```

The browser only ever talks to `localhost:3000`. `next.config.ts` rewrites
`/api/*` to the FastAPI origin server-side, so there is no CORS preflight and no
API host baked into the bundle. Point it somewhere else with `RECOVERAI_API`.

If the API has no run to serve, every panel says so instead of the page falling
over — generate one with:

```bash
uv run python -m eval.run_experiment --seeds 4
```

## Choices worth knowing about

**Money is never formatted here.** The API sends `{paise, display, compact}`
and this app prints `display`. Indian digit grouping (`₹12,500` · `₹25,40,000`)
has one implementation in the repo, in `runtime/money.py`, and the frontend does
no arithmetic on money at all.

**No charting library.** Three static figures — the per-class bars, the baseline
ladder, the reliability diagram — are hand-drawn SVG in `components/Charts.tsx`.
They inherit the page's CSS custom properties, so light and dark themes need no
second palette, and the first load stays ~106 kB.

**No CSS framework.** One stylesheet of design tokens in `app/globals.css`.

**`postcss` is pinned forward with an `overrides` entry.** Next 15 depends on
`postcss@8.4.31`, which carries four advisories (the `sourceMappingURL`
arbitrary-`.map`-read family, plus an XSS in CSS stringify). None is reachable
here — postcss only ever parses `app/globals.css`, which is authored in this
repo — but `npm audit` reporting a high is not a thing to hand a reviewer, and
npm's own fix is a breaking bump to Next 16. The override takes `8.5.23+`
instead: `npm audit` is clean, `tsc --noEmit` passes, and the production build
is unchanged.

**Panels 1, 2 and 5 are server components** — the run is frozen, so their data
is fetched on the server and shipped as HTML. Panels 3 and 4 are a single client
component (`components/QueueTrace.tsx`) because filtering the queue and opening
a decision trace is one interaction, not two.

## Layout

```
app/          layout · page (the five panels, in demo order) · globals.css
components/   Headline · LiftByClass · QueueTrace (panels 3+4) · Proof · Charts
lib/api.ts    typed client — every API response shape lives here
```

## Scripts

```bash
npm run dev     # dev server on :3000
npm run lint    # tsc --noEmit
npm run build   # production build
```
