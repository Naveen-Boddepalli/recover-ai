# RecoverAI — AI payment recovery agent

[![CI](https://github.com/Naveen-Boddepalli/recover-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Naveen-Boddepalli/recover-ai/actions/workflows/ci.yml)

<!-- CI runs lint, the full suite, the named safety assertions, and an
     end-to-end run that fails the build on any safety violation. -->

**We don't retry payments. We decide which failures are worth money, and prove how much.**

Given a failed payment, RecoverAI infers *why* it failed, estimates *what each
recovery action is worth*, executes the highest-expected-value action inside a
hard compliance gate, and measures the incremental rupees recovered against a
holdout control.

```bash
uv run python -m eval.run_experiment --seeds 20
```

That one command regenerates every number in [`RESULTS.md`](RESULTS.md). If a
figure isn't in there, it doesn't go on a slide.

---

## What this is, and is not

> ⚠️ **Every number in this repository comes from a calibrated simulation.**
> No real money moves. There is no PSP account, no KYC, no merchant onboarding
> — the executor is a simulator behind a gateway-shaped interface. Sources and
> weaknesses for the generator's distributions are in
> [`data/CALIBRATION.md`](data/CALIBRATION.md).

**Not** a live PSP integration · **not** a fraud/chargeback system · **not** an
autonomous message sender (messages are generated and queued; sending is gated
on consent). **No card data ever** — the system operates on gateway tokens and
mandate IDs only. No PAN, no CVV, no PCI scope.

## Why it's built this way

Three decisions carry the project:

**1. Failures are not fungible.** A UPI timeout and a stolen-card decline can
be the same amount and have opposite correct actions. Eleven canonical classes,
resolved from messy multi-gateway error strings by a dictionary first
(91% of volume, instant and auditable) and an LLM only for what the dictionary
has never seen.

**2. Decide by expected value, not probability.** `₹50,000 at 24%` is worth
₹12,000; `₹2,000 at 91%` is worth ₹1,820. A probability threshold gets that
backwards. Every action is scored:

```
EV(a) = p(a)·V_net − c_exec(a) − c_harm(a) − c_opportunity(a)
```

`STOP` is a first-class action with `EV = 0`, so when nothing beats zero the
system stops — that's what makes it an optimiser rather than a retry bot.
`V_net` is net of contribution margin and MDR, because recovering ₹100 does not
add ₹100 of value. `c_harm` prices customer annoyance and NSF-fee risk, so
hammering someone who is already short of money is expensive by construction.

**3. Report incremental recovery, not recovery rate.** Recovery rate counts
customers who would have paid anyway. 10% of customers are held out, receive no
intervention at all, and the headline is the difference — with bootstrap
confidence intervals, broken out per failure class, and classes whose interval
crosses zero published as *no detectable lift*.

## The safety argument

The **Policy Gate** sits downstream of the model and can only remove options,
never add them. Fifteen deterministic, unit-tested rules with veto power:

| | |
|---|---|
| `G-HARD` | hard declines are **never** retried — a circuit breaker the model cannot argue with |
| `G-IDEM` | deterministic idempotency key, `UNIQUE` in the database — the double-charge guard |
| `G-DISTRESS` | stop debiting an account that keeps coming up short |
| `G-QUIET` `G-CONSENT` `G-FREQ` | no message without consent, outside 09:00–21:00 local, or past the frequency cap |
| `G-MANDATE` | recurring debits need a valid mandate, a served pre-debit notice, and AFA |
| `G-CAPACITY` | human review is a finite daily queue, not a cheap action |

Both the model's intended action and the gate's chosen action are logged, so
*"how often does policy override the model, and what does it cost?"* is a
number — the safety tax — rather than a claim. **The gate is re-evaluated at
execution time, not just at decision time**, because hours pass in between and
counters move.

⚠️ The specific caps encode network and RBI rules **best-effort only** and must
be re-verified against current rulebooks before any production use. The
*mechanism* is right regardless of whether a cap is 15 or 12.

## The evaluation is the deliverable

- **Baseline ladder** B0 no-intervention → B1 blind retry → **B2 industry rules
  (the honest bar)** → B3 RecoverAI → **B4 oracle ceiling**. The headline metric
  is `(B3 − B2) / (B4 − B2)`: how much of the *achievable* gap we close.
- **The ceiling is unreachable by construction.** The simulator holds a hidden
  per-customer liquidity latent that the agent's feature set cannot recover. We
  handicapped ourselves on purpose.
- **The simulator is frozen and hash-committed.** `sha256(sim/oracle.py)` is
  written into `run_meta` on every run and reprinted in `RESULTS.md`, so *"we
  didn't tune the simulator until the agent looked good"* is checkable. It has
  been amended once; both hashes and the reason are in `CALIBRATION.md`.
- **`tests/test_no_oracle_leak.py`** is mechanical proof the evaluation isn't
  circular: `agent/` cannot import `sim/` at all.
- **Off-policy evaluation** (SNIPS + doubly-robust, from logged propensities)
  scores policies we never ran, cross-checked against their real runs and marked
  *unreliable* when overlap or effective sample size is poor.

## Two declared worlds

The largest stated threat to this project's validity (plan.md §21.5) was that
**real issuers push back**: auth rates degrade under retry pressure, and
nothing modelled that. It is now a measurement instead of a concession.

In the second world every executed retry raises a decayed pressure counter on
the customer's *issuing bank*, and pressure suppresses subsequent retries on
that same bank. Retry capacity becomes a shared, congestible resource —
hammering one customer degrades outcomes for everyone else who banks there.

```bash
uv run python -m eval.run_experiment --seeds 20 --backpressure   # -> RESULTS_backpressure.md
uv run python -m eval.backpressure_sweep --seeds 20              # severity curve
```

**The frozen oracle was not amended.** `sha256(sim/oracle.py)` is identical in
both worlds; backpressure is a separately hashed multiplier applied on top of
it (`sim/backpressure.py`), off by default, and both hashes are recorded in
`CALIBRATION.md`. Two declared worlds, each provable — not one world that
quietly changed. It is invisible to the agent, so the handicap that makes B4
unreachable survives; and it does not touch organic recovery, so the holdout
baseline is identical in both worlds and the two are comparable.

**The result is not the one we expected, and it is the more interesting one.**
Blind retry is punished hardest and monotonically, as predicted. But
RecoverAI's margin over the honest bar is *U-shaped* in severity: at moderate
backpressure B3 **loses** ground to B2, because it retries more and eats more
of the shared resource while having no way to see that it is doing so. `EV(a)`
is computed per chain and prices no congestion externality, so per-chain EV
maximisation is not socially optimal under congestion. B4 barely moves across
the sweep, which confirms the diagnosis — the information is in the world, the
agent just cannot reach it. The fix that points at is a congestion term in
`c_opportunity` or a `G-PRESSURE` rule; neither is built, and both are named in
the results rather than left out.

## Cost: ₹0

No GPU anywhere — the model is a closed-form Beta-Binomial posterior. No
database server (SQLite), no cloud scheduler (virtual clock), no PSP account.
The LLM sits behind a dictionary and a disk cache, and the demo runs on
`LLM_PROVIDER=mock`: offline, deterministic, and free.

Four backends swap via `LLM_PROVIDER` without business logic noticing:
`mock` (demo default), `groq` (free tier, OpenAI-compatible, no extra
dependency), `ollama` (local, offline), `anthropic`. The intended workflow is
to populate `data/llm_cache.json` **once** with a real provider, commit it, and
then demo on `mock` — the whole project is ~150 unique calls, so any free tier
covers it, and a live API call on stage is a live failure mode. Notional LLM cost is
still logged at published API rates so *"what would this cost at 100,000
failures a month?"* has a real answer.

All dependencies are MIT/BSD/Apache-2.0 or public domain. No copyleft, no paid
tiers, no proprietary services required.

## Layout

```
taxonomy/    canonical enums + (psp, rail, code) dictionary   [frozen contract]
agent/       normalizer · features · model · ev · policy_gate · decide · learner
sim/         generator · oracle (HIDDEN) · backpressure · clock · executor · dialects
runtime/     db · scheduler · engine · trace · money · config
eval/        baselines B0–B4 · metrics · ope · run_experiment · sensitivity
             · backpressure_sweep
dashboard/   Streamlit dashboard                                [reference UI]
api/         read-only FastAPI over the frozen run              [serves web/]
web/         Next.js frontend — the same five panels
tests/       policy gate · idempotency · oracle-leak lint · money integers · evaluation
```

## Running things

```bash
uv sync                                            # reproduce the environment
uv run pytest                                      # 140 tests, incl. the safety assertions
uv run python -m eval.run_experiment --seeds 20    # regenerate RESULTS.md
uv run python -m eval.sensitivity --seeds 5        # attribution-window sweep
uv run python -m scripts.eval_normalizer           # dictionary vs fallback, P/R/F1
uv run streamlit run dashboard/app.py              # the dashboard
uv run python -m scripts.checkpoint_phase4         # watch a 60-day campaign replay
```

### Two frontends, one set of numbers

```bash
uv sync --extra api                                    # once
uv run uvicorn api.main:app --reload --port 8000       # terminal 1
cd web && npm install && npm run dev                   # terminal 2 → localhost:3000
```

`dashboard/` (Streamlit) is the **reference implementation** and stays that way:
it reads `data/demo.db` directly, in-process, with nothing between it and the
ledger. `web/` (Next.js) is the same five panels over `api/`, a read-only
FastAPI layer — every route is a `GET`, the SQLite handle is opened `mode=ro`,
and `tests/test_api.py` asserts that the API's headline arithmetic matches the
dashboard's. If the two ever disagree about how much money was recovered, that
test fails.

Money is formatted **server-side** and crosses the wire as
`{paise, display, compact}`, so Indian digit grouping has exactly one
implementation in the repo (`runtime/money.py`) and the frontend does no money
arithmetic. The charts are hand-drawn inline SVG — three static figures don't
justify a plotting runtime in the bundle, and inline SVG inherits the page's
theme tokens, so light and dark need no second palette.

The API extra is deliberately **not** in the default install: `uv sync`, the
test suite and the whole eval path are exactly as heavy as they were before the
frontend existed.

**Measured on the machine this was built on** (Apple M4, 10 cores, 16 GB, no
GPU): a 60-day campaign over ~2,000 failure chains replays in **~4 seconds**;
the full sweep of 20 seeds × 5 policies = 100 runs takes **~2 minutes** on 8
workers. Per-run databases are deleted as they are consumed, so the sweep's
disk footprint stays flat.

### Demoing it

Demo on `LLM_PROVIDER=mock` — offline, deterministic, ₹0, and immune to venue
wifi. `data/demo_traces.txt` holds pre-rendered decision traces (regenerate
with `uv run python -m scripts.export_traces`) so the trace panel can be shown
without a live run. Never debug on stage.

Reproducibility: `uv.lock` and `.python-version` are committed, every run takes
a `--seed`, the world/oracle/agent RNG streams are separate, and LLM calls are
temperature-0 and cached.
