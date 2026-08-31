"""SQLite schema — the Phase 0 contract (plan.md §4, §24).

Single file, zero setup, trivially resettable for demos; Postgres-portable.
Money columns are INTEGER PAISE without exception.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- Run provenance: every number must be traceable to a seed + config.
CREATE TABLE IF NOT EXISTS run_meta (
  run_id          TEXT PRIMARY KEY,
  seed            INTEGER NOT NULL,
  policy_name     TEXT NOT NULL,
  policy_version  TEXT NOT NULL,
  config_version  TEXT NOT NULL,
  config_sha256   TEXT NOT NULL,
  oracle_sha256   TEXT NOT NULL,      -- frozen-simulator proof (plan.md §25)
  -- Which declared world this run happened in. 'baseline' is the frozen world
  -- every published number came from; 'backpressure' adds the separately
  -- hashed issuer-response multiplier (sim/backpressure.py). The oracle hash
  -- above is IDENTICAL in both, because the oracle itself is never amended.
  world_variant   TEXT NOT NULL DEFAULT 'baseline',
  world_ext_sha256 TEXT NOT NULL DEFAULT '',
  created_at      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS merchants (
  merchant_id         TEXT PRIMARY KEY,
  archetype           TEXT NOT NULL,
  contribution_margin REAL NOT NULL,
  amount_ceiling_paise INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS customers (
  customer_id            TEXT PRIMARY KEY,
  segment                TEXT,
  prior_success_count    INTEGER NOT NULL DEFAULT 0,
  prior_failure_count    INTEGER NOT NULL DEFAULT 0,
  inflow_day_of_month    INTEGER,          -- LEARNED, not assumed (plan.md §5)
  inflow_confidence      REAL NOT NULL DEFAULT 0.0,
  contact_consent_sms    INTEGER NOT NULL DEFAULT 0,
  contact_consent_email  INTEGER NOT NULL DEFAULT 0,
  contact_consent_wa     INTEGER NOT NULL DEFAULT 0,
  preferred_language     TEXT NOT NULL DEFAULT 'en',
  tz_offset_minutes      INTEGER NOT NULL DEFAULT 330,   -- IST
  distress_score         REAL NOT NULL DEFAULT 0.0,
  arm                    TEXT NOT NULL                    -- treatment | holdout
);

CREATE TABLE IF NOT EXISTS instruments (
  instrument_token   TEXT PRIMARY KEY,     -- gateway token / mandate id. NEVER a PAN
  customer_id        TEXT NOT NULL REFERENCES customers,
  rail               TEXT NOT NULL,
  created_at         INTEGER NOT NULL,
  expires_at         INTEGER,
  mandate_status     TEXT,                 -- active | paused | revoked | expired
  network            TEXT
);

CREATE TABLE IF NOT EXISTS payment_attempts (
  attempt_id        TEXT PRIMARY KEY,
  merchant_id       TEXT NOT NULL REFERENCES merchants,
  customer_id       TEXT NOT NULL REFERENCES customers,
  order_id          TEXT NOT NULL,
  amount_paise      INTEGER NOT NULL,
  currency          TEXT NOT NULL DEFAULT 'INR',
  rail              TEXT NOT NULL,
  instrument_token  TEXT,
  is_recurring      INTEGER NOT NULL DEFAULT 0,
  attempted_at      INTEGER NOT NULL,      -- virtual epoch seconds
  status            TEXT NOT NULL,         -- success | failed
  psp               TEXT NOT NULL,
  psp_code          TEXT,
  psp_message       TEXT,
  parent_attempt_id TEXT                   -- set when this attempt IS a recovery
);

CREATE TABLE IF NOT EXISTS failure_classifications (
  attempt_id       TEXT PRIMARY KEY REFERENCES payment_attempts,
  canonical_class  TEXT NOT NULL,
  hard_decline     INTEGER NOT NULL,
  source           TEXT NOT NULL,          -- dictionary | llm | default
  confidence       REAL NOT NULL,
  evidence         TEXT,
  model_version    TEXT
);

CREATE TABLE IF NOT EXISTS recovery_decisions (
  decision_id      TEXT PRIMARY KEY,
  run_id           TEXT,
  attempt_id       TEXT NOT NULL REFERENCES payment_attempts,
  root_attempt_id  TEXT NOT NULL,          -- head of this recovery chain
  decided_at       INTEGER NOT NULL,
  chosen_action    TEXT NOT NULL,
  intended_action  TEXT NOT NULL,          -- pre-gate argmax (the "safety tax")
  scheduled_for    INTEGER,
  ev_paise         INTEGER NOT NULL,
  runner_up_action TEXT,
  runner_up_ev_paise INTEGER,
  p_success        REAL NOT NULL,
  p_success_lo     REAL,
  p_success_hi     REAL,
  propensity       REAL NOT NULL,          -- REQUIRED for off-policy evaluation
  policy_version   TEXT NOT NULL,
  exploration      INTEGER NOT NULL DEFAULT 0,
  gate_verdict     TEXT NOT NULL,          -- approved | vetoed:<rule_id>
  gate_rules_fired TEXT,                   -- JSON array
  candidate_evs    TEXT NOT NULL,          -- JSON: full EV table = decision trace
  -- The handful of context scalars EV is a function of, so a decision can be
  -- RE-DERIVED under different cost coefficients without re-running the world
  -- (api/whatif.py). Storing them explicitly beats inverting them back out of
  -- the cost components, which is possible but brittle and unexplainable.
  context_json     TEXT,
  arm_id           TEXT NOT NULL,          -- treatment | holdout
  reasoning        TEXT
);

CREATE TABLE IF NOT EXISTS recovery_executions (
  execution_id     TEXT PRIMARY KEY,
  decision_id      TEXT NOT NULL REFERENCES recovery_decisions,
  idempotency_key  TEXT NOT NULL UNIQUE,   -- THE double-charge guard (G-IDEM)
  executed_at      INTEGER NOT NULL,
  action           TEXT NOT NULL,
  result           TEXT NOT NULL,
  new_attempt_id   TEXT,
  recovered_paise  INTEGER NOT NULL DEFAULT 0,
  cost_paise       INTEGER NOT NULL DEFAULT 0,
  llm_cost_paise   INTEGER NOT NULL DEFAULT 0,
  llm_cost_notional_paise INTEGER NOT NULL DEFAULT 0,
  latency_ms       INTEGER
);

CREATE TABLE IF NOT EXISTS retry_budget (
  instrument_token TEXT NOT NULL,
  window_start     INTEGER NOT NULL,
  attempts_used    INTEGER NOT NULL DEFAULT 0,
  network          TEXT,
  PRIMARY KEY (instrument_token, window_start)
);

CREATE TABLE IF NOT EXISTS contact_log (
  customer_id TEXT NOT NULL,
  channel     TEXT NOT NULL,
  sent_at     INTEGER NOT NULL,
  template_id TEXT
);

-- Durable leased jobs on virtual time (plan.md §11, Phase 4).
-- `ref_id` is polymorphic (decision_id or chain root) so the same table drives
-- execution, settlement, outcome resolution, organic recovery, and chain close.
CREATE TABLE IF NOT EXISTS scheduler_jobs (
  job_id         TEXT PRIMARY KEY,
  kind           TEXT NOT NULL,      -- execute|resolve|organic|close
  ref_id         TEXT NOT NULL,
  run_at         INTEGER NOT NULL,
  lease_until    INTEGER NOT NULL DEFAULT 0,
  state          TEXT NOT NULL DEFAULT 'pending',  -- pending|leased|done|dead
  attempts       INTEGER NOT NULL DEFAULT 0,
  payload        TEXT
);

-- Every LLM call, with real and notional cost (plan.md §17.5).
CREATE TABLE IF NOT EXISTS llm_calls (
  call_id        TEXT PRIMARY KEY,
  surface        TEXT NOT NULL,       -- classify | message | narrate
  provider       TEXT NOT NULL,
  model          TEXT NOT NULL,
  cache_hit      INTEGER NOT NULL DEFAULT 0,
  input_tokens   INTEGER NOT NULL DEFAULT 0,
  output_tokens  INTEGER NOT NULL DEFAULT 0,
  cost_paise     INTEGER NOT NULL DEFAULT 0,
  notional_paise INTEGER NOT NULL DEFAULT 0,
  called_at      INTEGER NOT NULL
);

-- Ground-truth resolution of each recovery chain, written by the simulator
-- only. Used by eval/, never read by agent/.
CREATE TABLE IF NOT EXISTS chain_outcomes (
  root_attempt_id  TEXT PRIMARY KEY,
  customer_id      TEXT NOT NULL,
  merchant_id      TEXT NOT NULL,
  arm              TEXT NOT NULL,
  canonical_class  TEXT NOT NULL,
  amount_paise     INTEGER NOT NULL,
  recovered        INTEGER NOT NULL DEFAULT 0,
  recovered_paise  INTEGER NOT NULL DEFAULT 0,
  recovered_at     INTEGER,
  censored         INTEGER NOT NULL DEFAULT 0,   -- still inside attribution window
  n_actions        INTEGER NOT NULL DEFAULT 0,
  n_contacts       INTEGER NOT NULL DEFAULT 0,
  total_cost_paise INTEGER NOT NULL DEFAULT 0
);

-- Per-decision reward, written when the outcome is DETERMINED. This is the
-- contextual-bandit reward that off-policy evaluation consumes.
CREATE TABLE IF NOT EXISTS decision_rewards (
  decision_id   TEXT PRIMARY KEY,
  success       INTEGER NOT NULL,
  reward_paise  INTEGER NOT NULL,
  v_net_paise   INTEGER NOT NULL,
  cost_paise    INTEGER NOT NULL,
  censored      INTEGER NOT NULL DEFAULT 0
);

-- What each TARGET policy would have chosen on the same logged context.
-- Recorded without side effects: no execution, no charge, no message.
-- Off-policy evaluation scores those counterfactual choices against the logs.
CREATE TABLE IF NOT EXISTS shadow_choices (
  decision_id TEXT NOT NULL,
  policy      TEXT NOT NULL,
  action      TEXT NOT NULL,
  PRIMARY KEY (decision_id, policy)
);

-- Written by the harness (runtime/), read by eval/. Holds the oracle's view of
-- each decision so regret vs. the unreachable ceiling can be computed. NEVER
-- read by agent/ — tests/test_no_oracle_leak.py enforces that.
CREATE TABLE IF NOT EXISTS oracle_eval (
  decision_id       TEXT PRIMARY KEY,
  root_attempt_id   TEXT NOT NULL,
  chosen_action     TEXT NOT NULL,
  chosen_true_p     REAL NOT NULL,
  chosen_true_ev    INTEGER NOT NULL,
  best_action       TEXT NOT NULL,
  best_true_p       REAL NOT NULL,
  best_true_ev      INTEGER NOT NULL,
  regret_paise      INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_attempts_order   ON payment_attempts(order_id);
CREATE INDEX IF NOT EXISTS ix_attempts_cust    ON payment_attempts(customer_id, attempted_at);
CREATE INDEX IF NOT EXISTS ix_attempts_parent  ON payment_attempts(parent_attempt_id);
CREATE INDEX IF NOT EXISTS ix_decisions_root   ON recovery_decisions(root_attempt_id);
CREATE INDEX IF NOT EXISTS ix_decisions_attempt ON recovery_decisions(attempt_id);
CREATE INDEX IF NOT EXISTS ix_exec_decision    ON recovery_executions(decision_id);
CREATE INDEX IF NOT EXISTS ix_jobs_due         ON scheduler_jobs(state, run_at);
CREATE INDEX IF NOT EXISTS ix_jobs_ref         ON scheduler_jobs(ref_id);
CREATE INDEX IF NOT EXISTS ix_contact_cust     ON contact_log(customer_id, sent_at);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db(path: str | Path, *, reset: bool = False) -> sqlite3.Connection:
    path = Path(path)
    if reset:
        for suffix in ("", "-wal", "-shm", "-journal"):
            p = Path(str(path) + suffix)
            if p.exists():
                p.unlink()
    conn = connect(path)
    conn.executescript(SCHEMA)
    return conn
