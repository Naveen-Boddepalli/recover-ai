# RecoverAI — AI Payment Recovery Agent
### Detailed build plan (buildathon scope, India-first)

**Date:** 2026-08-28
**One line:** Given a failed payment, infer *why* it failed, estimate *what each recovery action is worth*, execute the highest-expected-value action inside a hard compliance gate, and prove the incremental rupees recovered against a holdout control.

---

## 0. What changed from the original plan, and why

The original outline is directionally right — failure-aware recovery beats blind retry, and measuring recovered ₹ beats measuring "agent completed task." But nine things would get torn apart by a technical judge. Every one of them is fixed below.

| # | Problem in the original plan | Fix |
|---|---|---|
| 1 | **Circular evaluation.** You generate the failures *and* the recovery outcomes, then report that your agent beats baseline. That measures your simulator, not your agent. | Hard separation: the simulator holds a **hidden ground-truth outcome model** the agent never reads. Calibrate the generator from published/industry decline distributions and cite them. Label every result "calibrated simulation." |
| 2 | **Wrong decision rule.** "91% recovery → retry; 24% → don't" is backwards on value. ₹50,000 at 24% has EV ₹12,000; ₹2,000 at 91% has EV ₹1,820. | Decide by **expected value net of cost**, not probability. Section 6. |
| 3 | **Wrong ML metrics.** Precision/Recall/F1 on failure classification is near-meaningless — the gateway *tells you* the code; it's a lookup, not a prediction. | The real model is **recovery-probability estimation**. Score it with Brier, log-loss, ECE + calibration curve, AUC — plus **regret vs. oracle**. Keep F1 only for the genuine classification task: normalizing messy multi-gateway error strings. Section 12. |
| 4 | **Learning loop has selection bias.** You only observe outcomes for actions you took. If you never retry insufficient-funds instantly, you never learn its true rate — and your "learned" table is self-confirming. | **Logged-propensity exploration** (ε-greedy / Thompson) + **off-policy evaluation** (IPS + doubly-robust) so you can score counterfactual policies from logs. Section 8. This is the most impressive part of the build and it's ~120 lines of code. |
| 5 | **No attribution control.** Some customers pay anyway. Counting every post-failure success as "recovered" massively overstates results. | **5–10% holdout** that gets no intervention. Headline metric becomes **incremental lift with confidence intervals**, not gross recovery rate. Section 12. |
| 6 | **Strawman baseline.** "Blind retry" is trivially beatable. | Five-rung ladder: no-retry → blind retry ×3 → **industry rules-per-code** (the real bar) → RecoverAI → **oracle upper bound**. Report where you land between the rules baseline and the oracle. Section 12.2. |
| 7 | **No compliance layer, which is the actual hard constraint.** Card networks cap retries and *forbid* retrying hard declines; India adds RBI e-mandate rules, TRAI/DLT messaging rules, and quiet hours. Retrying a "stolen card" decline isn't suboptimal, it's a violation. | A deterministic **Policy Gate with veto power over the model**. Hard/soft decline split, per-network retry budgets, idempotency, consent + quiet hours, distress caps. Section 9. |
| 8 | **Card-centric for an India pitch.** In India the dominant rail is UPI. | Taxonomy leads with **UPI + UPI Autopay**, then cards, then netbanking/wallet. Section 3. |
| 9 | **No virtual clock.** "Retry after 6 hours" cannot be demonstrated in a 5-minute pitch on wall-clock time. | **Simulated clock** driving a durable scheduler; a 14-day recovery campaign replays in ~10 seconds on stage. Section 11. |

Additions the original didn't have: an explicit **cost model and unit economics** (₹ recovered per ₹ spent), **double-charge / idempotency safety** (the one bug that turns this from a demo into a liability), and a **customer-harm guardrail** (don't hammer a distressed account into NSF fees).

---

## 1. Scope and non-goals

**In scope (must ship):** failure normalization → recovery-probability model → EV decision engine → policy gate → simulated execution → outcome logging → learning loop → dashboard with decision traces → evaluation vs. baselines with holdout.

**Explicit non-goals — say these out loud in the pitch:**
- Not a live PSP integration. No real money moves. Adapters are stubbed against a simulator with a real-gateway-shaped interface.
- No card data ever. We operate on gateway tokens/mandate IDs only; no PAN, no CVV, no PCI scope.
- Not a fraud/chargeback system. Adjacent, different problem.
- Not an autonomous dunning-message sender. Messages are generated and queued; sending is gated on consent + explicit merchant approval in the demo.

**Positioning line:** *"We don't retry payments. We decide which failures are worth money, and prove how much."*

---

## 2. Domain grounding: the failure taxonomy

The system's whole edge is that it treats failure reasons as different objects. Get this table right and everything downstream follows.

### 2.1 Canonical failure classes

| Canonical class | Typical rails | Nature | Right intervention | Retry-safe? |
|---|---|---|---|---|
| `TRANSIENT_TIMEOUT` | UPI, cards, netbanking | Gateway/issuer/NPCI timeout, no auth decision | Immediate retry (short backoff), same method | ✅ soft |
| `INSUFFICIENT_FUNDS` | UPI, cards, mandates | Balance short at that instant | **Time-targeted** retry aligned to inflow; cap attempts | ✅ soft, rate-limited |
| `ISSUER_DECLINE_SOFT` | cards | Issuer said no, generic/do-not-honour | One retry after cooldown, then alternate method | ✅ soft, limited |
| `ISSUER_DECLINE_HARD` | cards | Stolen / lost / invalid / revoked / closed account | **Never retry.** Alternate method only | ❌ hard |
| `AUTH_NOT_COMPLETED` | UPI, cards | User never approved: OTP/3DS not entered, UPI collect request ignored/expired | Re-send payment link with fresh session; nudge | ✅ (new session, not a retry of the old auth) |
| `USER_ABANDONED` | all | Session dropped pre-auth | Re-engage with a saved cart / link | ✅ |
| `INSTRUMENT_EXPIRED` | cards, mandates | Expired card / expired or revoked mandate | Account-updater/token refresh; else re-mandate | ❌ retry as-is |
| `MANDATE_ISSUE` | UPI Autopay, e-NACH | Mandate paused, limit exceeded, pre-debit notice missing | Fix mandate; re-notify; re-present per policy | conditional |
| `RISK_BLOCK` | all | PSP/issuer risk engine blocked | **Never auto-retry.** Escalate | ❌ hard |
| `TECHNICAL_ERROR` | all | Malformed request, PSP 5xx, config error | Fix + retry after cooldown; alert merchant | ✅ soft |
| `UNKNOWN` | all | Unmapped code | Route to conservative default + flag for taxonomy expansion | conservative |

### 2.2 Mapping layer (this is where the real engineering is)

Every PSP speaks a different dialect: Razorpay reason strings, UPI NPCI codes (`U30`, `U69`, `ZM`, `Z9`…), card ISO-8583 response codes (`05`, `51`, `41`, `43`, `54`, `91`), Stripe `decline_code`, plus free-text `error_description` that varies by bank. The mapper is:

1. **Deterministic dictionary first** — a YAML file `taxonomy/code_map.yaml`, `(psp, rail, code) → (canonical_class, hard_or_soft, confidence)`. This handles ~85–90% of volume and is instant and auditable.
2. **LLM fallback second** — only for codes/strings not in the dictionary. Constrained decoding to the canonical enum, with `confidence` and `evidence_span`. Anything below a confidence threshold → `UNKNOWN` + conservative policy.
3. **Promotion loop** — LLM mappings that recur and are confirmed by outcomes get promoted into the YAML with a human review flag. Dictionary coverage % over time is a metric you can show climbing.

> ⚠️ **Verify before pitching:** exact NPCI and card response-code semantics change. Pull the current code lists from your PSP's live docs and cite the version in the repo. Do not quote a specific number on stage that you haven't checked that week.

### 2.3 Hard vs. soft — the compliance-critical split

Card networks penalize retrying declines that are flagged do-not-retry, and cap retry counts on those that are retryable (order of ~15 attempts per 30 days on one network, ~4 on another for certain codes — **confirm current values from the network rulebooks before you quote them**). RBI e-mandate rules add pre-debit notification and AFA requirements for recurring debits above a threshold.

Implication for the build: `hard_decline == true` is a **circuit breaker in the policy gate that the model cannot override**, and every retry decrements a per-(instrument, 30-day-window) budget. Show this in the demo — a judge asking "what stops your AI from hammering a stolen card 40 times?" should get a one-second answer with a code pointer.

---

## 3. Architecture

```
              PAYMENT FAILURE EVENT  (webhook / batch)
                          │
                          ▼
        ┌────────────────────────────────────┐
        │ 1. NORMALIZER                      │
        │    dict map → LLM fallback         │
        │    → canonical_class, hard/soft    │
        └────────────────┬───────────────────┘
                         ▼
        ┌────────────────────────────────────┐
        │ 2. FEATURE BUILDER                 │
        │    txn + customer + instrument     │
        │    + merchant + temporal features  │
        └────────────────┬───────────────────┘
                         ▼
        ┌────────────────────────────────────┐
        │ 3. RECOVERY MODEL                  │
        │    P(success | action, context)    │
        │    for EVERY allowed action        │
        │    + calibrated + uncertainty      │
        └────────────────┬───────────────────┘
                         ▼
        ┌────────────────────────────────────┐
        │ 4. EV DECISION ENGINE              │
        │    EV(a) = p(a)·V − cost(a)        │
        │           − harm(a)                │
        │    argmax over actions ∪ {STOP}    │
        │    ε-exploration w/ logged         │
        │    propensities                    │
        └────────────────┬───────────────────┘
                         ▼
        ┌────────────────────────────────────┐
        │ 5. POLICY GATE  ← HARD VETO        │
        │  hard-decline block · retry budget │
        │  · idempotency · consent · quiet   │
        │  hours · distress cap · amount cap │
        │  · merchant overrides              │
        └────────┬───────────────────┬───────┘
                 │ APPROVED          │ VETOED → next-best action, or STOP
                 ▼                   ▼
        ┌────────────────────────────────────┐
        │ 6. SCHEDULER (durable, virtual clk)│
        │    leased jobs, exactly-once       │
        └────────────────┬───────────────────┘
                         ▼
        ┌────────────────────────────────────┐
        │ 7. EXECUTOR / ADAPTERS             │
        │    retry · link · alt-method       │
        │    · nudge · escalate              │
        │    (all idempotency-keyed)         │
        └────────────────┬───────────────────┘
                         ▼
        ┌────────────────────────────────────┐
        │ 8. OUTCOME LOGGER (append-only)    │
        │    action, propensity, result,     │
        │    ₹, latency, cost, arm_id        │
        └────────┬───────────────────┬───────┘
                 │                   │
                 ▼                   ▼
        ┌─────────────────┐  ┌────────────────────┐
        │ 9. LEARNER      │  │ 10. ANALYTICS      │
        │  posterior upd. │  │  holdout lift,     │
        │  + OPE (IPS/DR) │  │  calibration,      │
        └─────────────────┘  │  unit economics    │
                             └────────────────────┘
```

Two properties that matter more than the boxes:

- **The Policy Gate is downstream of the model and can only remove options, never add them.** The model proposes; policy disposes. This is the sentence that makes a fintech judge relax.
- **Every arrow is logged with the propensity of the choice.** Without logged propensities you cannot do off-policy evaluation later, and you will not be able to add it retroactively.

---

## 4. Data model

SQLite for the build (single file, zero setup, trivially resettable for demos); the schema is Postgres-portable.

```sql
-- Original attempt that failed
CREATE TABLE payment_attempts (
  attempt_id        TEXT PRIMARY KEY,
  merchant_id       TEXT NOT NULL,
  customer_id       TEXT NOT NULL,
  order_id          TEXT NOT NULL,
  amount_paise      INTEGER NOT NULL,      -- integer paise, never floats
  currency          TEXT NOT NULL DEFAULT 'INR',
  rail              TEXT NOT NULL,          -- upi | card | netbanking | wallet | mandate
  instrument_token  TEXT,                   -- gateway token / mandate id. NEVER a PAN
  is_recurring      INTEGER NOT NULL DEFAULT 0,
  attempted_at      INTEGER NOT NULL,       -- virtual epoch seconds
  status            TEXT NOT NULL,          -- success | failed
  psp               TEXT NOT NULL,
  psp_code          TEXT,
  psp_message       TEXT,
  parent_attempt_id TEXT                    -- set when this attempt IS a recovery
);

-- Normalizer output
CREATE TABLE failure_classifications (
  attempt_id       TEXT PRIMARY KEY REFERENCES payment_attempts,
  canonical_class  TEXT NOT NULL,
  hard_decline     INTEGER NOT NULL,
  source           TEXT NOT NULL,          -- dictionary | llm | default
  confidence       REAL NOT NULL,
  evidence         TEXT,
  model_version    TEXT
);

-- One row per decision, whether or not it executed
CREATE TABLE recovery_decisions (
  decision_id      TEXT PRIMARY KEY,
  attempt_id       TEXT NOT NULL REFERENCES payment_attempts,
  decided_at       INTEGER NOT NULL,
  chosen_action    TEXT NOT NULL,          -- see action enum
  scheduled_for    INTEGER,
  ev_paise         INTEGER NOT NULL,
  p_success        REAL NOT NULL,
  p_success_lo     REAL, p_success_hi REAL,
  propensity       REAL NOT NULL,          -- P(this action | policy) — required for OPE
  policy_version   TEXT NOT NULL,
  exploration      INTEGER NOT NULL DEFAULT 0,
  gate_verdict     TEXT NOT NULL,          -- approved | vetoed:<rule_id>
  gate_rules_fired TEXT,                   -- JSON array
  candidate_evs    TEXT NOT NULL,          -- JSON: full EV table = the decision trace
  arm_id           TEXT NOT NULL,          -- treatment | holdout
  reasoning        TEXT                    -- LLM-written human explanation
);

CREATE TABLE recovery_executions (
  execution_id     TEXT PRIMARY KEY,
  decision_id      TEXT NOT NULL REFERENCES recovery_decisions,
  idempotency_key  TEXT NOT NULL UNIQUE,   -- the double-charge guard
  executed_at      INTEGER NOT NULL,
  action           TEXT NOT NULL,
  result           TEXT NOT NULL,          -- success | failed | no_response | suppressed
  new_attempt_id   TEXT,
  recovered_paise  INTEGER NOT NULL DEFAULT 0,
  cost_paise       INTEGER NOT NULL DEFAULT 0,
  llm_cost_paise   INTEGER NOT NULL DEFAULT 0,
  latency_ms       INTEGER
);

CREATE TABLE customers (
  customer_id            TEXT PRIMARY KEY,
  segment                TEXT,
  prior_success_count    INTEGER,
  prior_failure_count    INTEGER,
  inflow_day_of_month    INTEGER,          -- LEARNED, not assumed
  inflow_confidence      REAL,
  contact_consent_sms    INTEGER,
  contact_consent_email  INTEGER,
  contact_consent_wa     INTEGER,
  preferred_language     TEXT,
  distress_score         REAL              -- drives the harm guardrail
);

CREATE TABLE retry_budget (                -- network/compliance counters
  instrument_token TEXT, window_start INTEGER,
  attempts_used INTEGER, network TEXT,
  PRIMARY KEY (instrument_token, window_start)
);

CREATE TABLE contact_log (                 -- frequency caps + quiet hours
  customer_id TEXT, channel TEXT, sent_at INTEGER, template_id TEXT
);
```

**Money is integer paise everywhere.** Floats in a revenue-recovery ledger is the kind of detail a judge will notice.

### 4.1 Action enum (closed set — the agent cannot invent actions)

```
RETRY_NOW              # ≤ ~15 min, same instrument
RETRY_SCHEDULED        # at a model-chosen timestamp
RETRY_ON_INFLOW        # at the customer's learned inflow window
SWITCH_METHOD_PROMPT   # ask customer to use another instrument
REFRESH_INSTRUMENT     # account-updater / token refresh / re-mandate
SEND_PAYMENT_LINK      # fresh auth session
SEND_REMINDER          # nudge only, no new session
ESCALATE_HUMAN         # merchant support queue
STOP                   # explicitly decide not to pursue — a first-class action
```

`STOP` being a scored action rather than a fallthrough is what makes this an optimizer instead of a retry bot.

---

## 5. Feature set

Keep it small enough to be honest, rich enough to be non-trivial:

**Failure:** canonical class, hard/soft, PSP, rail, raw code, attempt index in this recovery chain, time since original failure.
**Amount:** paise, log-amount, percentile within merchant, above/below AFA threshold.
**Customer:** lifetime success/failure counts, success rate, days since last success, prior recovery successes by class, distress score, consent flags, language.
**Instrument:** rail, age of token, prior decline history on this instrument, expiry proximity, mandate status.
**Temporal:** hour-of-day, day-of-week, **day-of-month relative to learned inflow date**, month-end proximity, holiday flag, PSP health at attempt time (rolling failure rate — captures "the bank is down right now," which is the single most actionable transient signal).
**Merchant:** category, average ticket, historical class-level recovery rates.

**Learned inflow date, not hardcoded salary dates.** For each customer, take the timestamps of past *successful* payments and past `INSUFFICIENT_FUNDS`→success transitions, build a day-of-month histogram, take the mode plus a dispersion estimate, and store confidence. If confidence is low, fall back to a merchant-segment prior. This turns "retry after typical salary dates" from a hardcoded guess into a per-customer learned parameter — and it's a great 20-second demo beat (show two customers with different learned inflow days getting different schedules for the identical failure).

---

## 6. The decision core: expected value, not probability

This is the correction that most improves the original plan.

For each allowed action `a`:

```
EV(a) =  p(a) · V_net
       − c_exec(a)
       − c_harm(a)
       − c_opportunity(a)
```

Where:
- `p(a)` = calibrated P(payment succeeds within the attribution window | action a, context)
- `V_net` = amount × merchant contribution margin − gateway fee on success (recovering ₹100 does not add ₹100 of value)
- `c_exec(a)` = SMS/WhatsApp cost, gateway attempt fee where charged, LLM tokens, human-review minutes for `ESCALATE_HUMAN`
- `c_harm(a)` = **modeled customer-annoyance/churn cost** — rises with contact count, rises steeply for `INSUFFICIENT_FUNDS` retries on a distressed account (NSF-fee risk), zero for `STOP`
- `c_opportunity(a)` = cost of delay (a `RETRY_ON_INFLOW` 9 days out ties up an order; discount future EV)

Decision: `argmax_a EV(a)`, where `STOP` has `EV = 0` by construction. **If nothing beats zero, we stop** — and that's a feature, not a failure.

Two things this gets right that probability-thresholding gets wrong:
1. The ₹50,000 / 24% case is now correctly a **retry** (EV ≈ ₹12,000 gross), not a stop.
2. A ₹200 payment at 88% may correctly be a **stop** if the only viable action is an ₹8 SMS with an annoyance cost — a low-ticket, high-probability case where intervention destroys value.

Include the **discounted, multi-step** version if time allows: the value of `RETRY_NOW` includes the option value of a later `RETRY_ON_INFLOW` if it fails. A 2-step lookahead over the action tree is cheap (the tree is tiny) and is a real differentiator. Ship the myopic version first; the lookahead is a stretch goal.

**Uncertainty gate:** when the credible interval on `p(a)` is wide and the amount is large, prefer `ESCALATE_HUMAN` over a confident-looking automated action. Expected-value maximization under uncertainty should route the ambiguous high-stakes cases to a person.

---

## 7. The recovery-probability model

Deliberately boring and defensible:

- **v0 (hour 2):** hierarchical Beta-Binomial per `(canonical_class × action × coarse_amount_band)`. Posterior mean with shrinkage to a class-level prior. Gives calibrated probabilities *and* credible intervals out of the box, works from the first 20 observations, is fully interpretable, and needs no training pipeline.
- **v1 (stretch):** gradient-boosted trees (LightGBM) on the full feature set, one model per action or action-as-feature, with **isotonic calibration on a held-out split**. Only ship this if v0 is complete and evaluated — an uncalibrated GBM is strictly worse than a calibrated Beta-Binomial for an EV rule.

**Non-negotiable:** whatever the model, report a **calibration curve and ECE**, not just AUC. An EV rule consumes probabilities as *quantities*. A model with great AUC and bad calibration will produce systematically wrong EVs and wrong stop decisions. This is a strong, easy point to make on stage: *"AUC tells you ranking; we need the number itself to be right, so here's our reliability diagram."*

---

## 8. Learning: bandits + off-policy evaluation

The original plan's "learn from outcomes" was a historical success-rate lookup. That's a fine *start* and it's exactly what the Beta-Binomial posterior is — but it has a fatal bias: **you only ever observe actions you chose.**

Fix, in three parts:

1. **Exploration with logged propensities.** Each decision samples from the action distribution (Thompson sampling over the posteriors, or ε-greedy with ε≈0.10 shrinking over time). Record `propensity = P(chosen action | policy, context)` in the decision row. Constrain exploration: **never explore into a policy-gate-vetoed action**, never explore on amounts above a cap, never explore on a customer flagged distressed. Exploration is capped at a fixed budget of expected ₹ at risk, stated up front.

2. **Off-policy evaluation.** With logged propensities you can score *any* candidate policy π against the logged data without running it:
   - IPS: `V̂(π) = (1/n) Σ [ 1{a_i = π(x_i)} / p_i ] · r_i`
   - Doubly-robust: combine IPS with the model's reward estimate to cut variance.

   This lets you answer, credibly: *"we can show, from logs alone, that the rules baseline would have recovered ₹X and our policy recovered ₹Y, on the same failure pool"* — without needing an A/B test for every variant. Very few buildathon projects do this. It is roughly a hundred lines.

3. **Delayed and censored rewards.** A recovery may land on day 6. Define an **attribution window** (7 days, stated) and mark decisions still inside the window as *censored*, not as failures. Learning that treats "not yet succeeded" as "failed" will systematically under-estimate slow actions like `RETRY_ON_INFLOW` — precisely the action the whole thesis depends on. Handle it explicitly.

---

## 9. Policy Gate (deterministic, model cannot override)

Every rule has an ID, fires into `gate_rules_fired`, and is unit-tested. This is the part that should be *boring, readable code* — a judge should be able to read it in 30 seconds.

| Rule ID | Rule | Rationale |
|---|---|---|
| `G-HARD` | `hard_decline == true` → block all retry actions; permit only `SWITCH_METHOD_PROMPT`, `REFRESH_INSTRUMENT`, `ESCALATE_HUMAN`, `STOP` | Network rules forbid retrying do-not-retry declines; fines and auth-rate damage |
| `G-BUDGET` | Per-instrument retry count within the rolling 30-day window must stay under the network cap | Network retry limits (**confirm current values in the rulebooks**) |
| `G-IDEM` | Every execution carries a deterministic idempotency key = `hash(order_id, action, scheduled_slot)`; unique-constrained | **Prevents double charge** — the single worst failure mode |
| `G-INFLIGHT` | No new attempt while a prior attempt on the same order is unresolved | Race between a late-settling original and a retry |
| `G-CONSENT` | No `SEND_*` action without the channel's consent flag | Consent / DLT registration for commercial SMS |
| `G-QUIET` | No outbound message outside 09:00–21:00 in the customer's timezone | Regulatory + basic decency |
| `G-FREQ` | ≤ N contacts per customer per rolling 7 days across all channels | Anti-spam, churn protection |
| `G-DISTRESS` | If `distress_score` high (repeated NSF, rising failure rate) → block `INSUFFICIENT_FUNDS` retries beyond 1, force `SEND_PAYMENT_LINK` or `STOP` | Do not push someone into bank NSF fees to book revenue |
| `G-MANDATE` | Recurring debits require valid mandate + pre-debit notification satisfied + AFA where required | RBI e-mandate framework |
| `G-AMOUNT` | Above merchant-configured ceiling → require `ESCALATE_HUMAN` rather than autonomous action | Blast radius |
| `G-KILL` | Global kill switch + per-merchant pause, honored within one scheduler tick | Operability |

**Veto behavior:** vetoed action → re-run argmax over the remaining allowed set → if empty, `STOP` with reason. Both the intended and the executed action are logged, so "how often does policy override the model, and what did it cost us in EV?" becomes a chart. That chart is a great answer to *"is your AI actually safe?"* — you can quantify the safety tax.

---

## 10. Where the LLM belongs (and where it does not)

**Yes — LLM:**
1. **Failure normalization fallback** (§2.2) — messy free-text bank messages across PSPs into a canonical enum. Genuine, hard, few-shot-friendly. Constrained to the enum + JSON schema; low confidence → `UNKNOWN`.
2. **Customer-facing message generation** — the right channel, language (Hindi/English/regional), and tone for the failure class. "Your card was declined by your bank" vs. "Your payment didn't go through — here's a fresh link." Real value, and India-specific multilingual handling is a strong demo beat.
3. **Merchant-facing decision narration** — turn the numeric decision trace into two readable sentences. Read-only over the trace; it explains, it never decides.
4. **Taxonomy expansion suggestions** — propose new `code_map.yaml` entries for human review.

**No — not the LLM:**
- Not the probability estimate. Not the EV arithmetic. Not the policy gate. Not the retry-budget accounting.
- Rationale for the pitch: *"the LLM handles language; the money decisions are made by a calibrated model and a deterministic gate we can unit-test. If the LLM is wrong, the worst case is a mislabeled failure or an awkward SMS — not a wrong charge."*

**Guardrails:** JSON-schema-validated output, enum-constrained, temperature 0 for classification, retry-once-then-fallback-to-`UNKNOWN`, full prompt+response logged, and **token cost recorded per decision** so unit economics include LLM spend. Treat any text arriving from the PSP or the customer as data, never instruction — a `psp_message` field is an untrusted input, and prompt injection through a bank error string is a real (and demo-able) threat.

---

## 11. Simulation environment

The demo lives or dies here. Requirements:

- **Generator:** ~10,000 attempts across ~800 customers and 3 merchant archetypes (e-commerce low ticket / SaaS subscription / high-ticket travel). Class mix and rail mix calibrated from published industry decline distributions — **cite the sources in `data/CALIBRATION.md`**, and state plainly that they are approximations.
- **Hidden ground-truth outcome model.** A function `P_true(success | action, hidden_state, t)` that the agent **never** reads. Lives in `sim/oracle.py`, imported only by the simulator and the evaluator, never by `agent/`. Enforce with an import-lint test in CI. Include realistic structure: insufficient-funds probability rising near the customer's true inflow date; transient timeouts clustering into correlated PSP outage windows; hard declines with true probability ≈ 0 for retries.
- **Deliberate model/reality mismatch.** Give the ground truth structure the agent's feature set *cannot* fully capture (e.g. an unobserved per-customer liquidity latent). Without this, the agent can trivially reach the oracle and your result is meaningless. Say so on stage: *"we handicapped ourselves on purpose."*
- **Virtual clock.** `SimClock` advances on demand; the scheduler leases jobs against virtual time. A 14-day recovery campaign replays in seconds. Same code path in "real" mode with a wall clock — the executor is the only thing that swaps.
- **Seeded and reproducible.** `--seed`, and every reported number regenerable by one command in the README. Report results across ≥ 20 seeds with mean ± CI, never a single lucky run.
- **Organic recovery baseline.** Crucially, the simulator lets some customers self-recover with no intervention. Without this the holdout arm recovers ₹0 and your lift is fake.

---

## 12. Evaluation protocol

### 12.1 Arms
Failures are randomly assigned at the **customer** level (not the transaction level — avoids contamination):
- **Treatment (90%):** RecoverAI policy
- **Holdout (10%):** no intervention at all

Headline: **incremental recovery = treatment recovery rate − holdout recovery rate**, with a bootstrap 95% CI, reported both overall and **per failure class**. Classes where the CI crosses zero are reported as *"no detectable lift"* — publishing those is a credibility win, not a loss.

### 12.2 Baseline ladder
| Rung | Policy |
|---|---|
| B0 | No intervention (= holdout; measures organic recovery) |
| B1 | Blind retry ×3 at fixed intervals, all failures |
| B2 | **Industry rules-per-code**: hard/soft split, standard backoff schedule per class. *This is the honest bar.* |
| B3 | **RecoverAI** (calibrated model + EV + gate) |
| B4 | **Oracle**: EV-optimal using the simulator's true probabilities — the unreachable ceiling |

Report B3 as a fraction of the achievable gap: `(B3 − B2) / (B4 − B2)`. If RecoverAI captures, say, 55% of the headroom over a competent rules baseline, that is a far more credible and more impressive claim than "+₹4.3L vs. blind retry."

### 12.3 Metrics

**Business (headline)**
- Failed ₹ | Recovered ₹ | **Incremental ₹ vs. holdout** | recovery rate | **incremental lift % ± CI**
- All of the above **broken out by failure class** — per the core thesis, aggregate recovery rate is the least interesting number in the deck.

**Decision quality**
- Calibration: reliability diagram, ECE, Brier, log-loss
- Ranking: AUC (secondary)
- **Regret vs. oracle**, in ₹ — the cleanest single measure of policy quality
- OPE estimates (IPS + DR) of each baseline policy, cross-checked against its actual simulated run — *if your OPE estimate matches the true run, that validates the OPE, which is itself a great slide*

**Efficiency / unit economics**
- Unnecessary retries (retries on cases the holdout shows would have self-recovered, plus retries on ~0-probability cases)
- Attempts per recovered payment | mean time-to-recovery
- Total cost (gateway + messaging + LLM) | **₹ recovered per ₹ spent** | LLM cost per decision

**Safety**
- Hard-decline retry violations (**must be exactly 0** — assert it in a test)
- Retry-budget breaches (must be 0) | double-charge incidents (must be 0)
- Quiet-hours / consent / frequency violations (must be 0)
- Policy-override rate and **EV forgone to safety** (the "safety tax")
- Distress-guardrail activations

**Normalizer**
- Dictionary coverage %, LLM-fallback rate, accuracy on a hand-labeled set of ~200 messy strings (**this is where precision/recall/F1 legitimately belong**), and unknown rate

### 12.4 Published failure cases
Keep the original plan's best instinct and formalize it into `RESULTS.md` → *Known Failure Modes*, e.g.:
- classes where lift CI crosses zero
- over/under-confidence regions from the calibration curve
- the worst-regret decisions with traces
- cold-start behavior in the first N decisions per class
- degradation when the hidden latent dominates

---

## 13. Dashboard and decision trace

Single-page app, four panels. Streamlit if you want speed; a small FastAPI + static frontend if you want control.

**Panel 1 — Headline strip:** Failed ₹ · Recovered ₹ · **Incremental ₹ (vs. holdout)** · Lift % ± CI · ₹ recovered per ₹ spent. Incremental is the big number; gross recovery is the small one beside it. That inversion alone signals rigor.

**Panel 2 — By failure class:** failed ₹ / recovered ₹ / **incremental lift ± CI** per canonical class, sorted by incremental ₹. Bars, with CI whiskers, and no-detectable-lift classes greyed rather than hidden.

**Panel 3 — Recovery queue:** live decisions with amount, class, chosen action, EV, scheduled time, gate verdict. Clickable.

**Panel 4 — Decision trace (the money shot).** Clicking a transaction shows the **full candidate table**, not just the winner:

```
TXN-1092  ·  ₹12,500  ·  UPI  ·  psp_code U69 → TRANSIENT_TIMEOUT (dictionary, conf 1.00)
Customer: 7 prior successes, 1 failure · inflow day 1 (conf 0.81) · not distressed
Context: PSP failure rate 14% in the last 15 min → likely issuer-side outage window

  ACTION                p(success)   value    cost   harm     EV        gate
  RETRY_NOW             0.84 [.78,.89]  ₹12,125   ₹0    ₹0    +₹10,185   ✅
  RETRY_SCHEDULED +2h   0.71 [.64,.78]  ₹12,125   ₹0    ₹0     +₹8,609   ✅
  SEND_PAYMENT_LINK     0.62 [.51,.72]  ₹12,125   ₹8   ₹40     +₹7,470   ✅
  SWITCH_METHOD_PROMPT  0.55 [.44,.66]  ₹12,125   ₹8   ₹95     +₹6,566   ✅
  STOP                   —               —        —     —          ₹0    ✅

→ DECISION: RETRY_NOW (exploit; propensity 0.90) · policy v1.3 · arm: treatment
→ GATE: approved (G-HARD ok · G-BUDGET 2/15 · G-IDEM key a3f9… · G-INFLIGHT ok)
→ EXECUTED 14:32:07 → SUCCESS → ₹12,500 recovered · cost ₹0.04 (LLM) · 1.8s
→ COUNTERFACTUAL: second-best (RETRY_SCHEDULED) EV was ₹8,609 → decision worth +₹1,576
```

Showing the full ranked table with the runner-up and the *value of the decision* is the single most persuasive artifact in the project. It proves there is real machinery behind the answer.

**Panel 5 (stretch) — Calibration:** reliability diagram + ECE, and the baseline-ladder bar chart with the oracle ceiling.

---

## 14. Tech stack and repo layout

Python 3.12 · SQLite · pandas/numpy · scipy (Beta posteriors, bootstrap) · LightGBM (stretch) · Anthropic SDK (Claude) for the LLM surfaces · Streamlit or FastAPI for the dashboard · pytest.

Use the latest Claude model available (Opus 5 / Sonnet 5 — pick Sonnet for the high-volume normalization path on cost, Opus for message generation if quality matters more than spend). Batch normalization calls; cache aggressively by `(psp, code, message_hash)` — most failures repeat and the cache should carry the majority of traffic.

```
recoverai/
  README.md              # one command reproduces every number in the deck
  plan.md                # this file
  RESULTS.md             # metrics + published failure modes
  data/CALIBRATION.md    # sources for the generator's distributions
  taxonomy/
    code_map.yaml        # (psp, rail, code) → canonical class + hard/soft
    canonical.py         # enums
  agent/
    normalizer.py        # dictionary → LLM fallback
    features.py
    model.py             # Beta-Binomial posterior; GBM behind same interface
    ev.py                # cost model + EV computation
    policy_gate.py       # deterministic rules, heavily unit-tested
    decide.py            # argmax + exploration + propensity logging
    learner.py           # posterior updates
    ope.py               # IPS + doubly-robust
    llm.py               # schema-constrained Claude calls, cached, cost-tracked
  sim/
    generator.py         # synthetic merchants/customers/attempts
    oracle.py            # HIDDEN ground truth — never imported by agent/
    clock.py             # virtual time
    executor.py          # simulated PSP with idempotency semantics
  runtime/
    scheduler.py         # durable leased jobs
    ledger.py            # append-only logging
  eval/
    baselines.py         # B0–B4
    metrics.py           # calibration, lift, bootstrap CIs, regret
    run_experiment.py    # multi-seed harness
  dashboard/app.py
  tests/
    test_policy_gate.py      # incl. "hard decline is never retried" property test
    test_idempotency.py      # incl. concurrent double-execute
    test_no_oracle_leak.py   # import-lint: agent/ must not touch sim/oracle
    test_money_integers.py
```

`test_no_oracle_leak.py` is small and does a lot of work: it's mechanical proof that the evaluation isn't circular. Put it on a slide.

---

## 15. Hardware requirements

Measured against the machine this plan was written on:

```
Apple M4 · 10 cores · 16 GB unified memory · arm64
macOS 26.6.2 · 18 GiB free on /
```

| Component | What this project needs | Your machine | Verdict |
|---|---|---|---|
| CPU | Vectorized numpy + a 100-run experiment sweep, parallelizable | M4, 10 cores | **Far more than enough** |
| RAM | ~1–2 GB peak for the Python workload; +5–6 GB if running a local LLM | 16 GB unified | **Enough**, including a local 7–8B model |
| GPU | **None.** No CUDA, no MPS, no accelerator | — | **Not required at all** |
| Disk | ~1.5 GB lean, ~6.5 GB with a local LLM | **18 GiB free** | **The binding constraint — budget it** |
| Network | Only for `pip`/`uv` installs and (optional) LLM API calls | — | Demo can run fully offline |

**There is no GPU anywhere in this project, and that is a design property, not a limitation.** The recovery model is a closed-form Beta-Binomial posterior (arithmetic on two counters). Even the stretch LightGBM trains on ~5,000 rows × ~30 features — CPU-seconds. The only thing that could ever want a GPU is the LLM, and the LLM is on the cold path behind a dictionary and a cache (§17.2).

### 15.1 Disk budget — plan this, you have 18 GiB

| Item | Size | Notes |
|---|---|---|
| `uv` virtualenv (numpy, scipy, pandas, streamlit, anthropic, pyyaml, pytest) | ~0.7–1.0 GB | LightGBM adds ~100 MB |
| Repo + code + taxonomy YAML | < 5 MB | |
| One full simulation DB (10k attempts + decisions + executions) | ~15–40 MB | |
| 20-seed × 5-policy sweep, **if you keep every DB** | up to ~0.8 GB | **Don't.** See below |
| Ollama runtime (optional) | ~300 MB | |
| One local 7–8B model, Q4 (optional) | ~4.5–5 GB | A 3B model is ~2 GB and is likely enough |
| **Total, lean (API or free-tier LLM)** | **~1.5 GB** | |
| **Total, with local LLM** | **~6.5 GB** | ~36% of your free space |

**Rule:** the sweep writes to a temp DB per run, extracts the metrics row, and deletes the DB. Persist only (a) the aggregated metrics parquet/CSV and (b) **one** full demo DB you keep for the decision-trace panel. Put this in the sweep harness from the start — retrofitting it after you've filled the disk mid-buildathon is a bad hour.

### 15.2 Compute sizing (so you know nothing here is slow)

- **One decision:** 9 candidate actions × (posterior mean + EV arithmetic) ≈ microseconds.
- **One full run:** 10,000 attempts → ~1,800 failures → ~3,000–5,000 decisions. Dominated by simulation bookkeeping, not math. Expect low single-digit seconds in pure Python.
- **Full evaluation sweep:** 20 seeds × 5 policies = 100 runs. Serial ≈ 3–8 min; with `multiprocessing.Pool(8)` on your 10 cores, **under a minute.** Measure it in Phase 5 and put the real number in the README.
- **Bootstrap CIs:** 1,000 resamples over ~1,800 rows, vectorized in numpy — milliseconds.
- **LightGBM (stretch):** < 1 second.

*Treat these as estimates to confirm on your machine, not measurements — record the actual timings once Phase 5 runs.*

### 15.3 Minimum viable machine (if you demo from something else)

8 GB RAM, 2 cores, ~2 GB disk, no GPU — a free-tier cloud CPU box or an old laptop runs the whole thing. Only the optional local LLM raises the floor (then: 16 GB RAM, ~7 GB disk). This portability is worth one sentence in the pitch: *"the whole system runs on a laptop with no accelerator."*

---

## 16. Software requirements

### 16.1 Already on your machine

| Tool | Version present | Role |
|---|---|---|
| Python | 3.12.9 | Runtime (plan targets 3.12) |
| `uv` | 0.11.14 | Env + dependency management — **use this, not pip/venv** |
| git | 2.54.0 | Version control |
| Docker | 29.6.1 | Not needed; available if you want a reproducible image |
| Node | 24.16.0 | Only if you build a custom frontend instead of Streamlit |
| Homebrew | 6.0.17 | For installing Ollama, if you go local-LLM |

Nothing else is required. **SQLite ships with Python** — no database server, no `brew install postgresql`, no Docker Compose.

### 16.2 To install

```bash
uv init && uv add numpy scipy pandas pyyaml streamlit plotly anthropic && uv add --dev pytest pytest-cov ruff
```

Optional, only when you reach the stretch goals:

```bash
uv add lightgbm scikit-learn
```

Optional local-LLM path (§17.3):

```bash
brew install ollama && ollama pull qwen2.5:3b
```

### 16.3 License audit (some buildathons ask)

Every dependency is permissively licensed — no copyleft, no commercial restriction:

| Package | License |
|---|---|
| Python | PSF |
| numpy, scipy, pandas | BSD |
| PyYAML, pytest, plotly, `anthropic` SDK, LightGBM, Ollama | MIT |
| scikit-learn | BSD-3 |
| Streamlit | Apache-2.0 |
| SQLite | Public domain |

One line for the README: *"All dependencies are MIT/BSD/Apache-2.0 or public domain. No copyleft, no paid tiers, no proprietary services required."*

### 16.4 Pinning and reproducibility

`uv` writes `uv.lock` — commit it. Add `.python-version` pinning 3.12. Anyone (a judge, a teammate) reproduces the environment with `uv sync`, one command, no explanation.

---

## 17. Cost — and how to make it ₹0

### 17.1 The five places money could leak, and why none of them has to

| Line item | Naive cost | Cost here | How |
|---|---|---|---|
| Compute | Cloud GPU/VM | **₹0** | Runs on your laptop. No GPU. §15 |
| Database | Managed Postgres | **₹0** | SQLite file. No server |
| Scheduler / cron | Cloud scheduler | **₹0** | Virtual clock, in-process. §11 |
| Hosting | Paid PaaS | **₹0** | Local for the demo; free tier for a judge-facing link. §17.6 |
| **LLM calls** | The only real cost | **₹0** | §17.2–17.4 |
| Payment gateway | Test/live account, KYC | **₹0** | Simulated executor. No PSP account, no real money |

That last row matters: **you do not need a Razorpay/Stripe account, KYC, or any merchant onboarding.** The executor is a simulator behind a gateway-shaped interface. Say so in the non-goals.

### 17.2 Why LLM spend is structurally tiny (this is an architecture argument, not a discount)

The design in §2.2 and §10 puts the LLM behind two filters:

1. **Dictionary first.** `code_map.yaml` resolves ~85–90% of failures with zero LLM calls.
2. **Disk cache keyed on `(psp, code, message_hash)`.** Payment failures are *massively* repetitive — 1,800 failures collapse to a few dozen distinct error strings.

Realistic call volume for an entire build **and** demo:

| Surface | Unique calls | ~Tokens each |
|---|---|---|
| Normalizer fallback (unmapped strings only) | ~30–50 | 600 in / 150 out |
| Customer message generation (class × language × channel, cached) | ~40–60 | 500 in / 250 out |
| Decision narration (only for traces you display) | ~30–50 | 900 in / 200 out |
| **Total, cold** | **~150** | **≈120k in / 30k out** |
| **Total, warm (cache hit)** | **0** | **0** |

That's the whole thing. Not per day — total.

### 17.3 The free paths, ranked

**Option A — Local model via Ollama (recommended for "free and offline").**
Your M4 with 16 GB runs a 3B–8B Q4 model comfortably. The normalizer's job is *"map this error string to one of 11 enum values, given 8 few-shot examples"* — an easy task where a small model is genuinely sufficient. Start at `qwen2.5:3b` (~2 GB, fast); step up to `qwen2.5:7b-instruct` (~4.7 GB) only if enum accuracy on your 200-string labeled set is unsatisfying. Cost: **₹0, forever, no key, no rate limit, and it works with the venue wifi down** — which on buildathon day is a real risk, not a hypothetical.

**Option B — A provider free tier.** Several vendors offer free API tiers adequate for ~150 calls. Free-tier quotas and rate limits change constantly, so **check the current terms yourself before depending on one**, and don't put a specific quota number on a slide.

**Option C — Cached replay (`MockLLM`).** After one warm-up run, `llm_cache.json` holds every response. A `MockLLM` provider replays from it. The demo then runs at **₹0, offline, deterministic, and instantly** — which is also the right way to demo regardless of budget, because a live API call is a live failure mode in front of judges.

**Do all three.** Ship the provider interface so `LLM_PROVIDER=mock|ollama|anthropic` swaps the backend without touching business logic, and **demo on `mock`.**

```
agent/llm.py
  class LLMProvider(Protocol):
      def classify(self, psp, code, message) -> Classification: ...
      def generate_message(self, ctx) -> str: ...
      def narrate(self, trace) -> str: ...

  AnthropicProvider   # official `anthropic` SDK
  OllamaProvider      # Ollama's local HTTP API
  MockProvider        # replays llm_cache.json — offline, deterministic, ₹0
```

Every provider writes into the same cache and records `llm_cost_paise` (0 for local/mock — see §17.5).

### 17.4 If you do use the Anthropic API

Current first-party pricing (verify at call time; these are USD per million tokens):

| Model | Input | Output |
|---|---|---|
| Claude Opus 5 (`claude-opus-5`) | $5.00 | $25.00 |
| Claude Sonnet 5 (`claude-sonnet-5`) | $2.00 | $10.00 |
| Claude Haiku 4.5 (`claude-haiku-4-5`) | $1.00 | $5.00 |

Applying the §17.2 volume (120k in / 30k out per cold run):

| Model | One cold run | Whole build (~10 cold runs before the cache settles) |
|---|---|---|
| Opus 5 | **≈ $1.35** | ≈ $13.50 |
| Sonnet 5 | ≈ $0.54 | ≈ $5.40 |
| Haiku 4.5 | ≈ $0.27 | ≈ $2.70 |
| Warm run (cache hit) | **$0.00** | — |

At roughly ₹85–90 to the dollar, the worst case is on the order of ₹1,200 for the entire project, and the realistic case with the levers below is a few hundred rupees. The default model in code should be `claude-opus-5`; dropping to Sonnet or Haiku is a quality tradeoff that's your call, not an automatic one — and given the numbers above you are not choosing between models for budget reasons.

**Four levers that cut even that:**
1. **Dictionary-first + disk cache** (§17.2) — the big one, already in the design.
2. **Prompt caching.** The normalizer's system prompt + canonical taxonomy + few-shot block is a stable prefix well over the ~1024-token minimum. Put a `cache_control` breakpoint at the end of it and keep the volatile error string *after* it. Verify it's working by asserting `usage.cache_read_input_tokens > 0` on repeat calls — if it's zero, something in your prefix is varying.
3. **Batch API for the normalization backfill — 50% off.** Normalizing a historical failure file is the textbook batch workload: not latency-sensitive, thousands of independent items. Key results by `custom_id`, never by position; they come back in arbitrary order.
4. **Structured outputs** (`output_config: {format: ...}` with the canonical class as an enum) — constrains the response to valid values, so you don't pay for retries on malformed JSON.

**Before assuming you need to buy a key:** run `ant auth status`. An unset `ANTHROPIC_API_KEY` does not mean you have no credentials — the SDK also resolves an OAuth profile from `ant auth login`, and a zero-arg `Anthropic()` client picks it up. Confirm how that path bills for your account before relying on it.

### 17.5 Notional cost accounting (do this even in free mode)

When running on `ollama` or `mock`, actual spend is ₹0 — but **still log what the call *would* have cost** at published API rates into `llm_cost_notional_paise`. Reasons:

- The unit-economics tile (§12.3, *₹ recovered per ₹ spent*) stays meaningful and honest.
- You can answer *"what would this cost at 100,000 failures a month?"* with a real number instead of a shrug. That question **will** get asked, and it's the difference between a demo and a business.
- It costs about ten lines: token counts × a rate table in `config/params.yaml`.

Label the dashboard tile explicitly: *"LLM spend: ₹0 actual (local model) · ₹X notional at Opus 5 rates."* Volunteering the distinction reads as rigor; blurring it reads as spin.

### 17.6 Free hosting, if judges want a link

Local is fine and is the primary demo. If you want a URL as backup:

- **Hugging Face Spaces** — free CPU tier, native Streamlit support, and you already have an authenticated HF account. Free Spaces sleep when idle (cold start on first hit) and secrets belong in Space settings, never in the repo.
- **Streamlit Community Cloud** — free, deploys straight from a GitHub repo.
- **GitHub** — free repo; GitHub Actions minutes are free on public repos, so CI runs the test suite (including the "zero hard-decline retries" property test) at no cost. A green CI badge on a fintech safety test is a cheap, strong signal.

**Total project cost: ₹0.** Say it plainly in the README.

---

## 18. Config, secrets, and reproducibility

**One config file, not scattered constants.** `config/params.yaml` holds every number a judge might question: merchant contribution margins, action costs, harm-cost coefficients, attribution window, holdout fraction, exploration ε, retry-budget caps, quiet hours, distress thresholds, LLM rate table, seeds. Nothing tunable lives in code. When someone asks *"where does the ₹8 SMS cost come from?"* you open one file.

**Secrets.** `.env` for `ANTHROPIC_API_KEY` / `LLM_PROVIDER`, loaded at startup; `.env` in `.gitignore` from the first commit. Never commit a key, never paste one into a slide or a screen-share, and if one is ever exposed, rotate it rather than deleting the commit. On the free path there is no key at all — one more reason to demo on `mock` or `ollama`.

**Determinism.** Every run takes `--seed`. Seed numpy, Python `random`, and the simulator's own generator separately. LLM calls are temperature-0 and cached, so the whole pipeline is reproducible end to end.

**One command reproduces everything:**

```bash
uv run python -m eval.run_experiment --seeds 20 --out RESULTS.md
```

The README's first section should be exactly that command and nothing else. Every number in your deck must come out of it — if a figure on a slide isn't in `RESULTS.md`, it doesn't go on the slide.

## 19. Build order (ruthless MVP first)

Assumes roughly a two-day build. Adjust hours to your actual window; the **order** is the important part — every phase ends with something demo-able.

**Phase 0 — Skeleton (1.5h).** Repo, schema, action enum, canonical taxonomy, seeds. Integer paise from line one.

**Phase 1 — Simulator + hidden oracle (3h).** Generator, `oracle.py`, virtual clock, simulated executor with idempotency. **Checkpoint: 10k attempts with a realistic failure mix and a working `B0` organic-recovery rate.**

**Phase 2 — Normalizer, dictionary only (1.5h).** YAML map, hard/soft flags, `UNKNOWN` path. LLM fallback deferred.

**Phase 3 — Model + EV + gate (4h).** Beta-Binomial posteriors, cost model, EV table, policy gate with G-HARD/G-BUDGET/G-IDEM/G-INFLIGHT, decision logging with propensities. **Checkpoint: end-to-end decisions with full candidate-EV traces.**

**Phase 4 — Scheduler + learning loop (2.5h).** Durable leased jobs on virtual time, outcome ingestion, posterior updates, censoring handled. **Checkpoint: a 14-day campaign replays in seconds and posteriors visibly move.**

**Phase 5 — Evaluation (3h).** Baselines B0–B4, holdout arm, bootstrap CIs, calibration, regret, multi-seed harness. **Checkpoint: `RESULTS.md` generated by one command. This is the deliverable that wins.**

**Phase 6 — Dashboard (3h).** Headline strip, per-class lift, queue, decision trace. Trace panel first — it's the demo centerpiece.

**Phase 7 — LLM surfaces (2h).** Normalizer fallback, multilingual message generation, decision narration. Cached and cost-tracked.

**Stretch, in priority order:** OPE (highest value per hour — do this before the GBM), 2-step EV lookahead, GBM + isotonic calibration, PSP-outage detection, distress modeling, learned inflow-date estimator (promote this earlier if you want a memorable demo beat).

**Cut list if time runs out, in this order:** GBM → dashboard polish → LLM message generation → 2-step lookahead. **Never cut:** holdout arm, policy gate, idempotency, per-class breakdown. Those four *are* the project.

---

## 20. Five-minute demo script

| Time | Beat |
|---|---|
| 0:00–0:30 | **The waste.** 10,000 attempts, 1,800 failures, ₹25.4L stranded. "Most systems retry all 1,800 the same way. Most of those retries are worthless, and some are illegal." |
| 0:30–1:15 | **Failures aren't fungible.** Two ₹12,500 failures side by side: a UPI timeout and a stolen-card hard decline. Same amount, opposite correct actions. Show the class distribution. |
| 1:15–2:30 | **The decision trace.** One transaction, full candidate-EV table, runner-up, gate verdict, execution, result. Then the ₹50,000-at-24% case to make the EV-vs-probability point explicit: *"a naive threshold stops here; we retry, because ₹12,000 of expected value beats ₹1,820."* |
| 2:30–3:15 | **The gate.** Live: feed a hard decline, watch `G-HARD` veto and the system fall back to alternate method. "Zero hard-decline retries across 20 seeds. Here's the test." |
| 3:15–4:15 | **The proof.** Baseline ladder chart: no-retry → blind → rules → RecoverAI → oracle. Lead with **incremental ₹ vs. holdout, with CI**, not gross recovery. Then the per-class lift chart. Then the calibration curve. |
| 4:15–4:45 | **Honesty slide.** Two classes where lift is not statistically detectable; the region where the model is overconfident; the 7.3%-style error you already planned to publish. Judges remember this. |
| 4:45–5:00 | **Unit economics + close.** ₹ recovered per ₹ spent; what's real vs. simulated; what ships next. |

**Rehearse the failure mode:** if the live run misbehaves, have a pre-generated `RESULTS.md` and a recorded trace ready. Never debug on stage.

---

## 21. Threats to validity — state these before a judge does

1. **Simulated, not real.** Every number is from a calibrated simulator. Say it in the first 30 seconds and again on the results slide. Volunteering it converts your biggest weakness into a credibility signal; being caught hiding it is fatal.
2. **Calibration sources are approximations.** Cited in `data/CALIBRATION.md`, with the caveat that real distributions are merchant- and rail-specific.
3. **The oracle ceiling is the *simulator's* ceiling.** It bounds performance in this world, not the real one.
4. **Small-sample classes.** Rare classes have wide CIs; do not headline them.
5. **No adversarial dynamics.** Real issuers respond to retry pressure (auth rates degrade under hammering); not modeled.
6. **Compliance encoding is best-effort** and must be re-verified against current network rulebooks and RBI circulars before any production use. Do not present the specific caps as authoritative.
7. **Attribution window is a modeling choice** (7 days). Longer windows raise measured recovery and muddy attribution.

---

## 22. Customer-harm guardrails (a differentiator, not a footnote)

A recovery system that maximizes merchant revenue without constraint is a system that repeatedly debits people who are already short of money — and in the real world that triggers bank penalty fees for someone who can't afford them.

Encode this as product, and pitch it as product:
- `G-DISTRESS`: after N insufficient-funds failures in a window, stop retrying and switch to a customer-controlled channel (payment link the customer chooses when to pay).
- Contact frequency caps and quiet hours enforced in the gate, not left to the model.
- `c_harm` as a real term in the EV so annoyance and churn cost is *priced*, and STOP wins when it should.
- A "customer wellbeing" tile on the dashboard: distress activations, mean contacts per recovered payment, max contacts to any one customer.

*"We optimize the merchant's expected revenue subject to not harming the customer, and both are in the objective function"* is a strong closing line, and unlike most such lines it is backed by a code path you can point at.

---

## 23. Open questions to resolve early

1. Are you demoing **UPI-first** (correct for India, more interesting, less written about) or **card-first** (more available reference material)? Recommend UPI-first with cards as the secondary rail. Decide before Phase 1 — it changes the generator.
2. Merchant contribution margin for `V_net` — one global assumption, or per-merchant-archetype? Recommend per-archetype; it's three numbers and it makes the EV story richer.
3. Attribution window: 7 days confirmed?
4. Holdout size: 10% gives tighter CIs at the cost of some recovered revenue — fine in simulation, worth naming as a real-world tradeoff.
5. Is a human-in-the-loop approval queue in scope for the demo, or is `ESCALATE_HUMAN` a terminal state that just logs? Recommend terminal-and-logged for the build; mention the queue as roadmap.

---

## 24. Parallel work split (if you're a team of 2–4)

The phases in §19 are written as a dependency order, not a schedule. Three tracks can run concurrently once Phase 0 lands, because the interfaces between them are narrow and can be stubbed on day one:

| Track | Owns | Depends on | Stub it needs |
|---|---|---|---|
| **A — World** | `sim/` (generator, hidden oracle, clock, executor), `taxonomy/` | Phase 0 schema | none |
| **B — Brain** | `agent/` (features, model, EV, gate, decide, learner, OPE) | Phase 0 schema | a fixture DB of ~200 failures from A |
| **C — Proof & face** | `eval/`, `dashboard/`, README, deck | Phase 0 schema | a fixture decisions table from B |

**Freeze the SQLite schema and the action enum in Phase 0 and treat them as a contract.** That single decision is what makes the three tracks independent. Each track ships fixture data for the next within the first two hours so nobody blocks.

If you're solo, follow §19 straight through and cut per the cut list — the ordering already front-loads everything demo-critical.

---

## 25. Build risk register

Distinct from §21 (which is about whether your *results* are valid); this is about whether you *finish*.

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Scope creep into the GBM / fancy modeling before evaluation exists | **High** | Fatal — you end up with a model and no proof | Phase 5 (evaluation) is **before** Phase 6 and 7. Beta-Binomial is not a placeholder, it is the shipping model |
| Simulator tuned until the agent looks good | **High** | Fatal to credibility | Freeze `sim/oracle.py` parameters *before* the agent works. Commit them, timestamp them, never touch them again. Say this on stage |
| Disk fills mid-sweep (18 GiB free) | Medium | Loses an hour | Delete per-run DBs in the sweep harness from the first version (§15.1) |
| Venue wifi dies during the demo | Medium | Fatal to the demo | Demo on `LLM_PROVIDER=mock`. Everything runs offline. Pre-generate `RESULTS.md` and record a screen capture of the trace panel as a fallback |
| Live run misbehaves on stage | Medium | Bad | Never debug live. Committed `RESULTS.md` + recorded trace as backup, and rehearse the switch |
| Aggregate recovery rate ends up unimpressive | Medium | Manageable | This is fine and expected — the story is **incremental lift per failure class** and the fraction of oracle headroom captured. A modest, well-measured lift beats a huge unmeasured one. Do not chase a bigger number by weakening the baseline |
| Bug: a retry double-charges in the simulator | Low | Fatal if a judge finds it | `test_idempotency.py` including a concurrent double-execute case, written in Phase 3, not later |
| Taxonomy rabbit hole (chasing exhaustive PSP code coverage) | Medium | Loses hours | Timebox `code_map.yaml` to the ~40 codes that cover your generated volume. `UNKNOWN` + conservative default handles the rest — and the unknown rate is itself a metric you report |

---

## 26. Deliverables checklist

Tick these before you stop building:

- [ ] `README.md` opening with the single reproduce command, plus the ₹0-cost and no-GPU statements
- [ ] `uv.lock` + `.python-version` committed; `uv sync` works from a clean clone
- [ ] `RESULTS.md` generated by the harness — never hand-edited — including the **Known Failure Modes** section (§12.4)
- [ ] `data/CALIBRATION.md` citing where the generator's distributions came from
- [ ] Test suite green, including `test_policy_gate.py`, `test_idempotency.py`, `test_no_oracle_leak.py`, `test_money_integers.py`
- [ ] Dashboard runs offline on `LLM_PROVIDER=mock` from a clean checkout
- [ ] A recorded fallback video of the decision-trace panel
- [ ] Deck: every number traceable to `RESULTS.md`; the "simulated, not real" disclaimer on the results slide, not buried in a footnote
- [ ] Demo rehearsed end to end at least twice, once with the wifi off

---

## 27. The two sentences that carry the pitch

> Most payment recovery systems ask *"should we retry?"* — we ask *"which of nine actions has the highest expected value net of cost and customer harm, and is it even allowed?"*
>
> And we don't report recovery rate, because recovery rate counts customers who would have paid anyway. We hold out 10% of failures, intervene on none of them, and report only the difference.
