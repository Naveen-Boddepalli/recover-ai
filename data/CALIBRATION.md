# Calibration sources and their limits

> **Every number produced by this repository comes from a calibrated
> simulation, not from production traffic.** That is stated in the README, on
> the results slide, and in the first thirty seconds of the demo (plan.md §21.1).

This file records where the generator's distributions came from so a reader can
judge them, and — more importantly — where they are weak.

## What is calibrated, and how

| Distribution | Location | Basis | Confidence |
|---|---|---|---|
| Rail mix (UPI 55% / card 20% / mandate 13% / netbanking 8% / wallet 4%) | `config/params.yaml → simulation.rail_mix` | UPI's dominance of Indian P2M volume is well established in NPCI's published monthly statistics; the split among the remaining rails is an informed estimate | Medium on UPI share, **low** on the tail |
| Failure class mix per rail | `sim/generator.py → CLASS_MIX` | Shaped from the qualitative pattern reported across PSP decline-reason documentation: UPI failures dominated by timeouts / balance / un-approved collect requests; card failures dominated by issuer declines and balance | **Low–medium.** Directional, not measured |
| Overall failure rate (~19%) | emergent from `base_failure_rate ~ Beta(2.2, 12)` × rail multipliers | Chosen to land in the range commonly quoted for Indian digital payment failure across rails | **Low.** A tuned target, not an observation |
| Organic recovery propensity | `sim/oracle.py → ORGANIC_RECOVERY_7D` | Informed estimate. Self-recovery is rarely published because merchants cannot observe it without a holdout | **Low — and it is the most consequential number in the repo** |
| PSP outage frequency (~2.4 per 30d per psp×rail, mean 3h) | `sim/oracle.py → build_outage_schedule` | Shaped to produce visible correlated bursts | **Low.** Illustrative |
| Contribution margins (ecom 0.30 / SaaS 0.80 / travel 0.12) | `config/params.yaml → merchants` | Standard order-of-magnitude for the three archetypes | Medium |
| MDR / gateway fees (UPI 0 bps, card 200 bps) | `config/params.yaml → gateway_fee_bps` | UPI P2M MDR is nil in India for most categories; card MDR ~2% | Medium — **re-verify current schedules** |
| Card-network retry caps (15 / 30d; 4 for restricted codes) | `config/params.yaml → gate` | Order-of-magnitude from network retry rules | **NOT VERIFIED.** See below |
| PSP response codes | `taxonomy/code_map.yaml` | NPCI UPI codes, ISO-8583 card codes, Stripe `decline_code`, Razorpay reason strings | **NOT VERIFIED.** See below |

## Not verified — do not quote these on stage

Two files carry an explicit `NOT YET VERIFIED` marker:

1. **`taxonomy/code_map.yaml`** — exact NPCI and card response-code semantics
   change, and issuer behaviour varies by bank. Pull the current code lists from
   your PSP's live documentation, record the doc version in the file header, and
   only then quote a specific code's meaning.
2. **`config/params.yaml → gate`** — retry caps and the RBI e-mandate
   requirements encoded in the policy gate are best-effort. Re-verify against
   current card-network rulebooks and RBI circulars before any production use.

The gate is correct *as a mechanism* — a deterministic layer with veto power
over the model — regardless of whether a specific cap is 15 or 12. That
distinction is worth making explicitly if a judge presses on it.

## The one number that would change the headline

`ORGANIC_RECOVERY_7D` sets how much of the treatment arm's recovery would have
happened anyway. Set it too low and RecoverAI looks far better than it is; set
it too high and nothing looks like it works. It is an estimate, and it is the
single assumption most deserving of scrutiny.

Two things make this defensible rather than convenient:

- The **holdout arm measures it empirically** within the experiment. The
  headline metric is `treatment − holdout`, so the estimate cancels out of the
  comparison; it only affects how large the *opportunity* looks.
- The simulator draws an organic-recovery time for **every** chain, treatment
  and holdout alike, so ground-truth incrementality is known per chain and the
  holdout estimator can be checked against it. If the holdout estimate does not
  recover the true incremental figure, that is a bug in the evaluation and it
  shows up as a failed check, not as a good-looking number.

## Deliberate handicap

`HiddenCustomer.liquidity` materially moves `INSUFFICIENT_FUNDS` outcomes and is
**not recoverable from the agent's feature set**. This is intentional (plan.md
§11): without a hidden latent the agent could trivially reach the oracle ceiling
and the reported headroom would be meaningless. We handicapped ourselves on
purpose, and the B4 oracle row in the baseline ladder is therefore genuinely
unreachable.

## Freeze proof, and the one amendment

`sim/oracle.py` was frozen at the end of Phase 1, **before the agent existed**.
Every run writes `sha256(sim/oracle.py)` into `run_meta.oracle_sha256`, and
`RESULTS.md` reprints it. If that hash does not match the committed file, the
simulator was edited after the results were produced — so "we did not tune the
simulator until the agent looked good" is checkable rather than asserted
(plan.md §25).

It has been amended **once**, and rather than quietly absorbing the change we
record both hashes:

| | sha256 (first 16) | |
|---|---|---|
| Frozen, end of Phase 1 | `96b1faf246ac0b63` | original |
| Amended, Phase 5 | `3d80dcef96333407` | current — used for every number in RESULTS.md |

**What changed.** `draw_organic_recovery` took its time constant from the
attribution window (`exponential(window_days / 2.6)`, truncated at
`window_days`). That meant the organic-recovery *process itself* changed
whenever the window changed, which is harmless at a fixed 7-day window — the
rates were calibrated there — but makes the window sensitivity analysis
incoherent, because widening the window altered the thing being measured rather
than how long it was measured for. Organic recovery is now drawn from a fixed
per-customer, per-class distribution; the window decides only what gets
*credited*.

**Why this is not simulator tuning.** The change is structural, not numeric: no
`BASE_SUCCESS` entry, no `ORGANIC_RECOVERY_7D` entry, and no outage parameter
was touched. Its direction does not favour the agent either — organic recovery
is precisely what the holdout arm measures and what is SUBTRACTED from the
treatment arm, so any increase in it *lowers* the headline lift. The full
reasoning is in the AMENDMENT LOG at the foot of `sim/oracle.py`, and every
number in `RESULTS.md` was regenerated afterwards.

---

## The second world: issuer backpressure

`sim/oracle.py` has **not** been amended again. The hash above is still the one
every number in `RESULTS.md` was produced under, and it is unchanged by
anything below.

plan.md §21.5 lists *"no adversarial dynamics — real issuers respond to retry
pressure; auth rates degrade under hammering"* as the largest stated threat to
this project's validity. Rather than edit the frozen oracle to model it, the
mechanism lives in a **separate, separately hashed module**, applied as a
multiplier on top of the frozen oracle in `SimulatedPSP.true_p`:

| | sha256 (first 16) | |
|---|---|---|
| `sim/oracle.py` | `3d80dcef96333407` | frozen; identical in both worlds |
| `sim/backpressure.py` | `04ab46490a5b2924` | the second world's multiplier |

So there are two **declared worlds**, each provable by hash, rather than one
world that quietly changed:

| world | flag | published as |
|---|---|---|
| baseline | `world.issuer_backpressure.enabled: false` (default) | `RESULTS.md` |
| backpressure | `enabled: true` | `RESULTS_backpressure.md` |
| backpressure, swept by severity | `--grid` | `RESULTS_backpressure_severity.md` |

**What the mechanism is.** Every executed retry raises a decayed pressure
counter on the customer's *issuing bank* (derived inside `sim/` from the
instrument token, never persisted where `agent/` can read it). Pressure
suppresses the success probability of subsequent retries on that same bank:

    multiplier(p) = floor + (1 - floor) / (1 + (p / k) ** alpha)

Retry capacity is therefore a shared, congestible resource — hammering one
customer degrades outcomes for every other customer at the same bank.

**Where the parameters come from — and this is the weak point.** They do not
come from anywhere. `τ=24h, k=12, α=1.5, floor=0.70` encode a *hypothesis*
about the shape of the issuer response, not a measurement of it: the real curve
is the issuers' own risk telemetry and is not published. This is a materially
weaker sourcing basis than anything else in this file, and it is why the
severity is **swept rather than asserted** — the whole curve is published in
`RESULTS_backpressure_severity.md`, including the region where the result is
unfavourable to RecoverAI. Treat the *direction* as the finding and the
absolute magnitudes as arbitrary.

**Two things the mechanism deliberately does not do.**

1. *It is invisible to the agent.* No feature is added and nothing is persisted
   where `agent/` can read it, so the handicap that makes B4 unreachable
   survives intact. B4 does see it, because B4 is defined as reading the world.
2. *It does not touch organic recovery.* The holdout arm issues no retries and
   so generates no pressure, which means the organic baseline is identical in
   both worlds and the two are directly comparable. Backpressure moves the
   treatment arm only — which is exactly the claim being tested.
