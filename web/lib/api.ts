/**
 * Typed client for the FastAPI service in `api/`.
 *
 * Money never arrives as a number to be formatted here: the server sends
 * `{ paise, display, compact }` so that Indian digit grouping has exactly one
 * implementation in the repo (`runtime/money.py`). This file does no arithmetic
 * on money and no rounding of rupees.
 */

export type Money = { paise: number; display: string; compact: string };

export type Meta = {
  run_id: string | null;
  seed: number | null;
  policy_name: string | null;
  policy_version: string | null;
  config_sha256: string | null;
  oracle_sha256: string | null;
  n_seeds: number | null;
  has_metrics: boolean;
  disclaimer: string;
};

export type Headline = {
  stranded: Money;
  incremental: Money;
  recovered: Money;
  spent: Money;
  rate_treatment: number;
  rate_holdout: number;
  lift: number;
  roi: number | null;
  n_treatment: number;
  n_holdout: number;
};

export type ClassLift = {
  canonical_class: string;
  lift: number;
  lift_lo: number;
  lift_hi: number;
  n: number;
  incremental: Money;
  detectable: boolean;
};

export type QueueRow = {
  decision_id: string;
  root_attempt_id: string;
  amount: Money;
  rail: string;
  psp_code: string | null;
  canonical_class: string | null;
  hard_decline: boolean;
  chosen_action: string;
  intended_action: string;
  overridden: boolean;
  exploration: boolean;
  ev: Money;
  p_success: number;
  scheduled_for: string | null;
  gate_verdict: string;
  arm_id: string;
};

export type Candidate = {
  action: string;
  p: number | null;
  p_lo: number | null;
  p_hi: number | null;
  value: Money;
  exec_cost: Money;
  harm_cost: Money;
  opportunity_cost: Money;
  ev: Money;
  allowed: boolean;
  veto_rule: string | null;
  evidence_level: string | null;
  trials: number;
  chosen: boolean;
};

export type TraceStep = {
  decision_id: string;
  decided_at: string;
  chosen_action: string;
  intended_action: string;
  overridden: boolean;
  exploration: boolean;
  propensity: number;
  policy_version: string;
  gate_verdict: string;
  gate_rules_fired: string[];
  ev: Money;
  p_success: number;
  scheduled_for: string | null;
  candidates: Candidate[];
  runner_up: { action: string; ev: Money; worth: Money } | null;
  narration: string;
  message: { language: string; channel: string; text: string } | null;
  execution: {
    executed_at: string;
    result: string;
    success: boolean;
    recovered: Money;
    cost: Money;
    idempotency_key: string;
    latency_ms: number | null;
  } | null;
};

export type Trace = {
  root_attempt_id: string;
  amount: Money;
  rail: string;
  psp: string;
  psp_code: string | null;
  psp_message: string | null;
  canonical_class: string | null;
  hard_decline: boolean;
  classified_by: string | null;
  classification_confidence: number | null;
  customer: {
    arm: string;
    language: string;
    prior_successes: number;
    prior_failures: number;
    inflow_day: number | null;
    inflow_confidence: number;
    distress_score: number;
  };
  steps: TraceStep[];
};

export type Proof = {
  ladder: {
    key: string;
    label: string;
    incremental: Money;
    lo: Money;
    hi: Money;
    lift: number;
  }[];
  headroom: number | null;
  reliability: {
    bin: number;
    predicted: number;
    observed: number;
    n: number;
  }[];
  calibration: { ece: number | null; brier: number | null; auc: number | null };
  safety: Record<string, number>;
  n_seeds: number | null;
};

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: string,
  ) {
    super(detail);
  }
}

/** Absolute on the server (no origin to be relative to), proxied in the browser. */
const BASE =
  typeof window === "undefined"
    ? (process.env.RECOVERAI_API ?? "http://127.0.0.1:8000")
    : "";

export async function get<T>(path: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, { cache: "no-store" });
  } catch {
    throw new ApiError(
      0,
      "Cannot reach the API. Start it with: uv run uvicorn api.main:app --port 8000",
    );
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(res.status, body?.detail ?? res.statusText);
  }
  return res.json() as Promise<T>;
}

/** For panels that should degrade to a hint rather than take the page down. */
export async function tryGet<T>(
  path: string,
): Promise<{ data: T } | { error: ApiError }> {
  try {
    return { data: await get<T>(path) };
  } catch (e) {
    return { error: e instanceof ApiError ? e : new ApiError(0, String(e)) };
  }
}

export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
export const signedPct = (v: number, digits = 1) =>
  `${v >= 0 ? "+" : ""}${(v * 100).toFixed(digits)}%`;

/** What-if panel: cost coefficients the panel may move. */
export type Knob = {
  key: string;
  label: string;
  help: string;
  default: number;
  min: number;
  max: number;
  step: number;
  unit: string;
};

export type WhatIfMix = {
  action: string;
  n: number;
  share: number;
  baseline_n: number;
  baseline_share: number;
};

export type WhatIf = {
  n_decisions: number;
  changed: number;
  changed_share: number;
  stop_share: number;
  baseline_stop_share: number;
  contact_share: number;
  baseline_contact_share: number;
  retry_share: number;
  baseline_retry_share: number;
  total_ev: Money;
  baseline_total_ev: Money;
  safety_tax: Money;
  mix: WhatIfMix[];
  caveat: string;
};
