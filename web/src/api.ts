// Typed client for the STELLIUM API. In development Vite proxies /api; in production
// VITE_API_BASE points at the backend host.
import type { Snapshot, ViewId } from "./graph/graph";

export const API_BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/$/, "");

export type PipelineId = "rag" | "graphrag" | "agentic";

export interface TraceEvent {
  event: "plan" | "observation";
  thought?: string;
  action?: string;
  action_input?: Record<string, unknown>;
  final_answer?: string | null;
  step?: number;
  tool?: string;
  latency_ms?: number;
  observation?: Record<string, unknown>;
}

export interface AgentTrace {
  step_count: number;
  agents_invoked: string[];
  llm_calls: { prompt_tokens: number; completion_tokens: number; latency_ms: number }[];
  tools_called: { step: number; tool_name: string; latency_ms: number }[];
  citations: string[];
  strategy_changed: boolean;
  strategy_change_rationale: string | null;
  stopping_reason: string;
  confidence_score: number;
  conversation_trace: TraceEvent[];
}

export interface PipelineResult {
  qid: string;
  pipeline: PipelineId;
  question: string;
  answer: string;
  llm_input_tokens: number;
  llm_output_tokens: number;
  total_llm_tokens: number;
  latency_ms: number;
  retrieved_doc_ids: string[];
  retrieval_metadata: Record<string, unknown>;
  agentic_trace: AgentTrace | null;
}

// Small talk stops at the intent check: intent "chat" and no pipeline results.
export interface CompareResult {
  qid: string;
  question: string;
  intent: "ask" | "chat";
  intent_tokens: number;
  rag: PipelineResult | null;
  graphrag: PipelineResult | null;
  agentic: PipelineResult | null;
}

export interface Preset {
  qid: string;
  qtype: string;
  question: string;
}

export interface Overall {
  questions: number;
  scored: number;
  exact_match: number;
  exact_match_strict: number;
  token_f1: number;
  tokens_mean: number;
  latency_mean_s: number;
  latency_p50_s: number;
  latency_p95_s: number;
  cost_per_100_usd: number;
  citations_mean: number;
}

export interface Evidence {
  gold_among_answers: number;
  grounded: number;
  grounding_checked: number;
  abstained: number;
}

export interface Retrieval {
  hit_at_1: number;
  hit_at_5: number;
  mrr: number;
  ndcg_at_5: number;
  recall_at_5: number;
  precision_at_5: number;
  context_precision_at_5: number;
  context_recall: number;
  context_recall_questions: number;
}

export interface PipelineMetrics {
  label: string;
  overall: Overall;
  by_type: Record<string, { questions: number; exact_match: number; tokens_mean: number }>;
  evidence?: Evidence;
  retrieval?: Retrieval;
}

export interface Provenance {
  pipelines: string | string[];
  commit: string;
  model?: string;
  rows: number;
}

export interface Metrics {
  pipelines: Record<PipelineId, PipelineMetrics>;
  agent: {
    questions: number;
    steps_mean: number;
    llm_calls_mean: number;
    single_call_answers: number;
    strategy_changes: number;
    tools: Record<string, number>;
    specialists: Record<string, number>;
    stopping_reasons?: Record<string, number>;
  };
  graph_pipeline_misses?: { qid: string; qtype: string; pipeline: string; answer: string }[];
  provenance?: Provenance[];
}

export interface OracleSummary {
  public: { questions: number; contain_gold: number; ambiguous: number };
  hidden: { unscored: string[]; pipelines: Record<PipelineId, { agree: number; scored: number }> };
}

export interface GraphStats {
  // "saved" while TigerGraph is offline and the counts come from the saved catalog.
  source?: "graph" | "saved";
  events: number;
  games: number;
  sports: number;
  venues: number;
  previous_edition_links: number;
  chunks: number;
  documents: number;
  bm25_terms: number;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON error bodies keep the status text.
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

// A host waking from sleep answers 502/503/504, or drops the request, until it is up. Startup
// reads wait that out instead of leaving a section empty; a real error still fails at once.
const WAKE_BUDGET_MS = 120_000;

export async function untilAwake<T>(load: () => Promise<T>): Promise<T> {
  const started = Date.now();
  for (let attempt = 1; ; attempt++) {
    try {
      return await load();
    } catch (exc) {
      const waking = !(exc instanceof ApiError) || [502, 503, 504].includes(exc.status);
      if (!waking || Date.now() - started > WAKE_BUDGET_MS) throw exc;
      await new Promise((resolve) => setTimeout(resolve, Math.min(2000 * attempt, 8000)));
    }
  }
}

export function fetchSnapshot(view: ViewId, focus: string[] = []): Promise<Snapshot> {
  const params = new URLSearchParams({ view });
  if (focus.length) params.set("focus", focus.join(","));
  return request<Snapshot>(`/api/v1/graph/snapshot?${params}`);
}

export function compare(query: string): Promise<CompareResult> {
  return request<CompareResult>("/api/v1/query/compare", {
    method: "POST",
    body: JSON.stringify({ query, qid: "live" }),
  });
}

// The benchmark documents are also published with the site (scripts/publish-metrics.mjs), so the
// Benchmark page and the metrics strip render even when the API is down; the API stays the fallback.
async function published<T>(name: string, fromApi: () => Promise<T>): Promise<T> {
  try {
    const response = await fetch(`/metrics/${name}.json`);
    // A missing file comes back as the app's HTML page, not JSON.
    if (response.ok && response.headers.get("content-type")?.includes("json")) {
      return (await response.json()) as T;
    }
  } catch {
    // Fall through to the API.
  }
  return fromApi();
}

export const fetchPresets = () => request<Preset[]>("/api/v1/presets");
export const fetchMetrics = () => published("public", () => request<Metrics>("/api/v1/metrics"));
export type MetricSet = "paraphrase" | "compositional" | "unanswerable" | "offtemplate";
export const fetchPublishedSets = () =>
  published("index", () => request<string[]>("/api/v1/metrics/index"));
export const fetchMetricSet = (name: MetricSet) =>
  published(name, () => request<Metrics>(`/api/v1/metrics/${name}`));
export const fetchOracle = () =>
  published("hidden_oracle", () => request<OracleSummary>("/api/v1/metrics/hidden_oracle"));
export const fetchStats = () => request<GraphStats>("/api/v1/graph/stats");
export const fetchHealth = (deep = false) =>
  request<{ status: string; graph?: { ok?: boolean } }>(`/health${deep ? "?deep=true" : ""}`);

export interface KeyRow {
  tier: number;
  alias: string;
  state: "live" | "resting" | "parked";
  chat?: number;
  embed?: number;
  rerank?: number;
  errors?: number;
  last_status?: number;
  last_at?: number;
  minute_remaining?: number;
  minute_limit?: number;
  monthly_limit?: number;
}

export interface RecentQuestion {
  at: number;
  question: string;
  intent: "ask" | "chat";
  total_ms: number;
  llm_tokens: number;
  pipelines: Record<string, { answer: string; latency_ms: number }>;
}

export interface OpsStatus {
  service: {
    started_at: number;
    uptime_s: number;
    commit: string | null;
    memory_mb: number | null;
    provider: string;
    max_concurrent_questions: number;
  };
  graph: { ok: boolean; venues?: number; latency_ms?: number; error?: string };
  keepalive: { interval_s: number; last_ok_at: number | null; last_error: string | null; last_error_at: number | null };
  questions: {
    day_utc: string;
    spent_today: number;
    daily_cap: number;
    hourly_cap_per_visitor: number;
    visitors_last_hour: number;
  };
  keys: KeyRow[];
  recent: RecentQuestion[];
}

export const fetchOpsStatus = (token: string) =>
  request<OpsStatus>("/api/v1/ops/status", { headers: { Authorization: `Bearer ${token}` } });
