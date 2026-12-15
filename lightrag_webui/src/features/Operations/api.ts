import { axiosInstance, toApiError } from '@/api/lightrag'
import {
  normalizeActive,
  normalizeAuditPage,
  normalizeDocument,
  normalizeDocuments,
  normalizeEmailQueue,
  normalizeEvents,
  normalizeFailureDocs,
  normalizeFailures,
  normalizeFeed,
  normalizeOverview,
  normalizePage,
  normalizeRunDetail,
  normalizeRuns,
  normalizeStuck,
  normalizeSummary,
  normalizeWorkspace
} from './normalize'
import { normalizeConfig, normalizeDepDetail, normalizeHealth, normalizeProbeResult, normalizeSmtpTest, normalizeWorkerHistory, normalizeWorkers } from './health/model'
import { normalizePerfGpu } from './health/gpu'
import { normalizeAlertDetail, normalizeAlertRules, normalizeAlertsPage, normalizeLogCapture } from './activity/alerts'
import { filenameFromDisposition } from './logs'
import { normalizeCorrelate, normalizeLogDetail, normalizeLogGroups, normalizeLogPage } from './logsNormalize'
import { normalizeLogTail } from './logview/tail'
import {
  LlmGroup,
  PerfWindow,
  TopMetric,
  normalizePerfConcurrency,
  normalizePerfDeps,
  normalizePerfHttp,
  normalizePerfLlm,
  normalizePerfThroughput,
  normalizeSignin,
  normalizeTopWorkspaces
} from './performance/model'
import { normalizeProviders } from './processing/providers'

/**
 * Operations API client. Every route lives under /admin/ops behind the
 * server's router-wide admin check; responses carry `generated_at` and errors
 * are `{detail, request_id}` (spec §3.7). Requests go through the shared
 * axios instance so auth headers, token renewal and the error mapping apply.
 *
 * The response types below follow the §3.7 catalogue. Fields that arrive in
 * later releases (logs, alerts, actions) are optional, and fields a server
 * may leave out (run tracking turned off with OPS_RUN_TRACKING=false, a
 * server one release behind) render as "–" or an honest note rather than
 * failing.
 */

export const OPS_PREFIX = '/admin/ops'

export type Params = Record<string, string | number | boolean | undefined | null>

export const clean = (params: Params = {}) =>
  Object.fromEntries(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ''))

export const get = async <T>(path: string, params?: Params, signal?: AbortSignal): Promise<T> =>
  (await axiosInstance.get(`${OPS_PREFIX}${path}`, { params: clean(params), signal })).data

export const post = async <T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> =>
  (await axiosInstance.post(`${OPS_PREFIX}${path}`, body ?? {}, { signal })).data

export const put = async <T>(path: string, body: unknown): Promise<T> => (await axiosInstance.put(`${OPS_PREFIX}${path}`, body)).data

/** Feature switches reported by /status; each view shows "not available" instead of failing. */
export type OpsFeatures = {
  durable: boolean
  runs: boolean
  /** Stored log lines can be read (the ops store is reachable). */
  logs: boolean
  /** This server stores new WARNING+ lines (OPS_LOG_SINK); false means nothing new is written. */
  log_sink: boolean
  probes: boolean
  alerts: boolean
  insights: boolean
  release_busy: boolean
  gpu: boolean
  /** HTTP, embed/rerank and sign-in counters are recorded (OPS_METRICS_ENABLED). */
  metrics: boolean
  /** Admin actions (cancel, run now, drain, release, reveal) are turned on (OPS_ACTIONS_ENABLED). */
  actions: boolean
  /** OPS_ALERT_EMAIL: alert email is sent; false is record-only. */
  alert_email: boolean
  /** This process has a log sink, so an INFO capture can be started here. */
  log_capture: boolean
  /**
   * A valid pg_trgm index on the log messages (V7): text search may span the
   * whole 7-day window; without it a search is capped at 24 h (FR-20).
   */
  log_trgm: boolean
  /** Per-process redacted JSONL files are written (OPS_JSONL_LOGS), so the Live tail can read INFO. */
  log_tail: boolean
  /** Release of a dead worker's reservations (scanning, pending enqueues) is available (OQ-12). */
  release_reservations: boolean
  /** GET /admin/ops/metrics serves Prometheus text (OPS_PROMETHEUS). */
  prometheus: boolean
}

export type OpsStatus = {
  /** Ops data needs PostgreSQL KV storage; false means views stay unavailable. */
  available: boolean
  features: Partial<OpsFeatures>
  process: {
    mode: 'uvicorn' | 'gunicorn' | string
    expected_workers: number | null
    /** Live workers from heartbeats; null until worker heartbeats exist. */
    workers_live: number | null
  }
  /** May use forceful actions (release busy, reveal, export); all admins when OPS_OPERATOR_ACCOUNTS is unset. */
  operator: boolean
  version: string | null
  generated_at: string
}

type Num = number | null | undefined

/** Common to every host-wide read model. */
type Generated = {
  generated_at?: string
  /** false when the server has no PostgreSQL KV storage (NFR-8). */
  available?: boolean
}

// ---------- overview ----------

/** Every KPI may carry its own severity and scope ("host" or "worker <pid>", FR-4). */
type KpiMeta = { state?: string | null; scope?: string | null }

export type OverviewKpis = {
  active?: KpiMeta & { count: Num; longest_s?: Num; approximate?: boolean }
  backlog?: KpiMeta & { inflight: Num; delta_1h?: Num; oldest_s?: Num }
  failed_24h?: KpiMeta & { real: Num; cancelled?: Num; dup?: Num }
  stuck?: KpiMeta & { runs?: Num; docs?: Num; reservations?: Num }
  email_queue?: KpiMeta & { records: Num; workspaces?: Num; longest_pending_s?: Num; bad?: Num }
  llm_15m?: KpiMeta & { calls?: Num; error_rate?: Num; p95_ms?: Num }
  deps?: KpiMeta & { ok?: Num; total?: Num }
  workers?: KpiMeta & { live?: Num; expected?: Num }
}

/** Where an attention item or tile drills down to (rendered as a real #… link). */
export type OpsTarget = {
  tab?: string | null
  sub?: string | null
  workspace?: string | null
  doc_id?: string | null
  run_id?: string | null
  dep?: string | null
  worker_id?: string | null
}

export type AttentionItem = {
  /** Stable across polls: a new id is a new item (motion keys on the id set). */
  id: string
  rule: string
  severity: 'warning' | 'serious' | 'critical' | string
  /** Server text (counts, workspace); the rule's i18n title is the fallback. */
  title?: string | null
  detail?: string | null
  runbook?: string | null
  since?: string | null
  count?: Num
  workspace?: string | null
  /** The run the item is about (hung and orphaned runs). */
  run_id?: string | null
  /** The dependency or worker the item is about (rules on probes and heartbeats). */
  dep?: string | null
  worker_id?: string | null
  target?: OpsTarget | null
  /** The open OPS_ALERTS row behind the item (PR-8): the item links to its Alert drawer. */
  alert_id?: string | null
  /** Who acked that alert (an ack does not clear the item: the rule still holds). */
  acked_by?: string | null
  /** The item's rule is muted: no email, still shown. */
  muted?: boolean | null
}

export type OpsEvent = {
  ts: string
  kind: string
  workspace?: string | null
  detail?: Record<string, unknown> | null
  /** Where the marker came from: usage_events, audit or runs. */
  source?: string | null
}

export type TimelineBucket = { t: string; processed?: Num; failed?: Num }

export type OpsOverview = Generated & {
  /** ok | warning | serious | critical | down | unknown | maintenance */
  state: string
  worst?: string | null
  /** Maintenance mode while it is on (FR-64); the header then reads Maintenance. */
  maintenance?: Maintenance | null
  kpis: OverviewKpis
  attention: AttentionItem[]
  /** What the attention check covered, for the "No issues. Checked …" sentence. */
  checked?: { workspaces?: Num; active?: Num; email_queue?: boolean; at?: string | null } | null
  /** Worker rows from heartbeats (same shape as /workers items). */
  workers?: OpsWorker[]
  timeline?: { buckets?: TimelineBucket[]; events?: OpsEvent[] } | null
  active_top?: ActiveRun[]
  /** Dependency summary from the latest probe cycle (same shape as /health deps, strip optional). */
  deps?: DepHealth[]
  alert_channel?: AlertChannel | null
  /** Open and recently resolved alerts, for the attention panel's footer (PR-8). */
  alerts?: { open?: Num; resolved_24h?: Num } | null
  approximate?: boolean
}

// ---------- processing ----------

export type LiveFlags = {
  busy?: boolean | null
  destructive_busy?: boolean | null
  scanning?: boolean | null
  pending_enqueues?: Num
  request_pending?: boolean | null
  cancellation_requested?: boolean | null
  paused?: boolean | null
}

export type ActiveRun = {
  /** null for interim (approximate) rows: run tracking off, or a server one release behind. */
  run_id?: string | null
  workspace: string
  kind?: string | null
  trigger?: string | null
  /** Redacted, path-masked job name. */
  label?: string | null
  worker_id?: string | null
  pid?: Num
  /** false once the OS confirmed the owner process is gone; null when not known. */
  worker_alive?: boolean | null
  started_at?: string | null
  heartbeat_age_s?: Num
  /** Age of the owner worker's last heartbeat (what "unresponsive" is about). */
  worker_heartbeat_age_s?: Num
  progress_age_s?: Num
  docs_done?: Num
  docs_total?: Num
  docs_failed?: Num
  /** The pipeline stage the run is in (parsing, analyzing, extract, merge, …). */
  stage?: string | null
  /** running | cancelling | paused | hung | unresponsive | orphaned | … (severity.ts RUN_STATES) */
  state: string
  /** The durable row's status (running, paused, orphaned, …); `state` is what to show. */
  status?: string | null
  live?: LiveFlags | null
  pause?: { status_code?: Num; slot?: string | null; role?: string | null; kind?: string | null; active?: boolean } | null
  /** Redacted last pipeline message (interim rows). */
  latest_message?: string | null
}

/**
 * One row of LIGHTRAG_OPS_RUNS (FR-17): a pipeline run, email batch, delete,
 * clear, scan, startup resume or admin action, with its outcome. `state` is
 * what the console shows: the outcome once finished, else the live
 * classification (running, paused, hung, unresponsive, orphaned).
 */
export type OpsRun = {
  run_id: string
  workspace: string
  kind?: string | null
  trigger?: string | null
  /** running | succeeded | failed | cancelled | paused | orphaned */
  status: string
  state: string
  /** The run was marked orphaned and its owner later finished it (FR-17). */
  was_orphaned?: boolean
  worker_id?: string | null
  pid?: Num
  worker_alive?: boolean | null
  started_at?: string | null
  heartbeat_at?: string | null
  progress_at?: string | null
  finished_at?: string | null
  heartbeat_age_s?: Num
  progress_age_s?: Num
  /** Seconds from start to finish (or to now while running). */
  duration_s?: Num
  docs_total?: Num
  docs_done?: Num
  docs_failed?: Num
  stage?: string | null
  /** Redacted, path-masked job name. */
  label?: string | null
  error_kind?: string | null
  /** Redacted. */
  error_summary?: string | null
  request_id?: string | null
  /** Live pipeline flags for a running run, when the server read them. */
  live?: LiveFlags | null
  pause?: ActiveRun['pause']
}

/** Run history, newest first, keyset-paged by `next_before` (null on the last page). */
export type OpsRuns = Generated & { items: OpsRun[]; next_before: string | null; enabled?: boolean }

/**
 * One classified document failure (LIGHTRAG_OPS_DOC_FAILURES, §3.5): which
 * stage failed, why (`error_kind`), on which model and attempt. The message
 * is redacted and path-masked on the server.
 */
export type DocFailure = {
  ts: string
  workspace?: string | null
  doc_id?: string | null
  track_id?: string | null
  run_id?: string | null
  stage?: string | null
  error_kind?: string | null
  http_status?: Num
  exc_type?: string | null
  message?: string | null
  attempt?: Num
  model?: string | null
  file_path_masked?: string | null
}

/** The doc's current failure (doc-status `metadata.failure`), carried over until it is processed. */
export type DocFailureState = {
  stage?: string | null
  error_kind?: string | null
  http_status?: Num
  attempt?: Num
  first_failed_at?: string | null
  last_failed_at?: string | null
  last_run_id?: string | null
  model?: string | null
}

export type RunDetail = Generated & {
  /** null only when the server answered without a run (treated as not found). */
  run: OpsRun | null
  /** Documents that failed in this run (at most 200), newest first. */
  failures: DocFailure[]
  /** WARNING+ log lines carrying this run_id; null when the server cannot count them. */
  log_count: Num
}

export type BacklogCounts = {
  pending?: Num
  parsing?: Num
  analyzing?: Num
  processing?: Num
  failed?: Num
  cancelled?: Num
  dup?: Num
}

export type ProcessingSummary = Generated & {
  backlog: BacklogCounts
  active: ActiveRun[]
  stuck: { runs?: Num; docs?: Num; reservations?: Num }
  /** Runs currently running or paused (`active` holds only the first few). */
  active_count?: Num
  email_queue?: { total?: Num; workspaces?: Num; longest_pending_s?: Num; bad?: Num; scanned_at?: string | null } | null
  pauses?: { count?: Num; by_slot_kind?: SlotKindCounts } | null
  approximate?: boolean
}

export type ActiveRuns = Generated & { runs: ActiveRun[]; approximate?: boolean; truncated?: boolean }

export type StaleDoc = {
  workspace: string
  doc_id: string
  status: string
  file_path_masked?: string | null
  updated_at?: string | null
  age_s?: Num
}

export type StuckRun = {
  workspace: string
  run_id?: string | null
  pid?: Num
  worker_id?: string | null
  age_s?: Num
  /**
   * Why the row is stuck, as a code the view translates (operations.stuck.why.*):
   * busy without a run: no_run | run_unknown | run_finished; reservations:
   * owner_dead | owner_unknown | no_owner | held. Never shown as-is.
   */
  reason_code?: string | null
  since?: string | null
  kind?: string | null
  label?: string | null
  /** A run's live classification; `unresponsive` for a hung-class run whose owner stopped beating. */
  state?: string | null
  /** The run's owner worker stopped sending heartbeats (its process still exists). */
  owner_unresponsive?: boolean | null
  heartbeat_age_s?: Num
  progress_age_s?: Num
  worker_heartbeat_age_s?: Num
  /** Reservations: which flag is held without an owner. */
  scanning?: boolean | null
  pending_enqueues?: Num
  /** Reservations: the scan's owner worker (scan_owner_worker_id), when the slot names one. */
  owner_worker_id?: string | null
  /** Reservations: the scan's start as held in shared state (compared on release). */
  scan_started_at?: string | null
  /** Pending-enqueue reservations: the confirmed-dead workers' shares of the counter (OQ-12). */
  dead_owners?: { worker_id: string; count: number }[] | null
  /** Orphaned: how the owner's death was confirmed (pid_gone, create_time, exit_marker, exited, superseded, host_gone). */
  confirmed_by?: string | null
}

export type StuckThresholds = { orphan_s?: Num; hung_min?: Num; doc_min?: Num }

/** What the stuck check covered, for the "Nothing stuck. Checked …" sentence. */
export type StuckChecked = { workspaces?: Num; runs?: Num; candidates?: Num; at?: string | null }

export type Stuck = Generated & {
  orphaned: StuckRun[]
  hung: StuckRun[]
  busy_without_run: StuckRun[]
  reservations: StuckRun[]
  stale_docs: { items: StaleDoc[]; total: number; page?: number; page_size?: number }
  thresholds: StuckThresholds
  /** Which classes the server actually checked (only stale docs while run tracking is off). */
  checked_classes?: string[]
  checked?: StuckChecked | null
  /** When the reconcile pass behind the run classes last ran. */
  reconciled_at?: string | null
}

export type WorkspaceRow = {
  workspace: string
  owner?: string | null
  pending?: Num
  parsing?: Num
  analyzing?: Num
  processing?: Num
  failed?: Num
  cancelled?: Num
  oldest_inflight_at?: string | null
  queue_pending?: Num
  paused?: boolean | null
  last_run?: { state?: string | null; started_at?: string | null; finished_at?: string | null } | null
  state?: string | null
}

export type Page<T> = Generated & { items: T[]; page: number; page_size: number; total: number }

export type FailureGroup = {
  key: string
  count: number
  workspaces?: Num
  first_seen?: string | null
  last_seen?: string | null
  /** Redacted, path-masked sample message. */
  example?: string | null
  /** Legacy rows: what `key` is (signature, workspace or cancelled); the docs query uses it as the group. */
  kind?: string | null
  /** Durable error_kind groups: the provider HTTP status most rows carried (402, 429, …). */
  http_status?: Num
}

export type Failures = Generated & {
  groups: FailureGroup[]
  excluded: { dup?: Num; cancelled?: Num }
  /** Older rows without an error kind, grouped by a normalised-message signature. */
  legacy: FailureGroup[]
  /** How legacy rows are grouped for the chosen group (signature or workspace). */
  legacy_group?: string | null
  /** False when failure kinds are not recorded (run tracking off, or a server one release behind). */
  durable?: boolean
}

export type FailureDoc = {
  workspace: string
  doc_id: string
  status?: string | null
  file_path_masked?: string | null
  updated_at?: string | null
  error_redacted?: string | null
  /** Durable groups: the classified failure. */
  ts?: string | null
  run_id?: string | null
  stage?: string | null
  error_kind?: string | null
  http_status?: Num
  attempt?: Num
  model?: string | null
}

export type EmailQueueItem = {
  workspace: string
  pending: number
  pending_since?: string | null
  bad?: Num
  attempts?: Num
  last_result_class?: string | null
  reason?: string | null
  last_ok_at?: string | null
  /** When the drainer last tried (KV resync:<ws>), and the backoff deadline before its next try (FR-32). */
  last_attempt_at?: string | null
  backoff_until?: string | null
  /** Drain outcomes of the last hour (FR-15); null when the server does not know. */
  drains_1h?: { ok: number; failed: number; slot_busy: number } | null
  /** The live drainer for this workspace, from worker heartbeats. */
  drainer?: { worker_id?: string | null; pid?: Num; state?: string | null; backoff_until?: string | null } | null
}

export type EmailQueue = Generated & {
  total: number
  workspaces: number
  longest_pending_s?: Num
  bad?: Num
  scanned_at?: string | null
  items: EmailQueueItem[]
  page?: number
  page_size?: number
  /** Workspaces with records: what the pager counts. */
  total_items?: number
}

/** `{ "extract:budget": 3 }` or `{ extract: { budget: 3 } }`; normalised by slotKindRows(). */
export type SlotKindCounts = Record<string, number | Record<string, number>>

export type PauseItem = {
  workspace: string
  slot?: string | null
  kind?: string | null
  status_code?: Num
  byo?: boolean | null
  since?: string | null
  retry_at?: string | null
}

export type Pauses = Generated & {
  by_slot_kind: SlotKindCounts
  items: PauseItem[]
  approximate?: boolean
  page?: number
  page_size?: number
  total?: number
}

// ---------- drawers ----------

export type WorkspaceLive = LiveFlags & {
  /** Owner keys written by run tracking: which run and process hold `busy`. */
  run_id?: string | null
  owner_worker_id?: string | null
  owner_pid?: Num
  heartbeat_at?: string | null
  job_name?: string | null
  job_start?: string | null
  docs?: Num
  batchs?: Num
  cur_batch?: Num
  latest_message?: string | null
  provider_rejection?: { status_code?: Num; slot?: string | null; message?: string | null; since?: string | null } | null
}

export type WorkspaceDetail = Generated & {
  workspace: string
  owner?: string | null
  loaded_in?: string[] | null
  /** null when the workspace has no live state (idle) or the Manager did not answer. */
  live?: WorkspaceLive | null
  /** "unresponsive" when the Manager timed out: SQL sections still render. */
  live_status?: 'ok' | 'idle' | 'unresponsive' | string | null
  action_in_progress?: { actor?: string | null; action?: string | null; since?: string | null } | null
  counts?: BacklogCounts & { processed?: Num }
  email_queue?: Omit<EmailQueueItem, 'workspace'> | null
  pause?: PauseItem[] | null
  /** The latest five runs, newest first. */
  recent_runs?: OpsRun[]
  /** Classified failures in the last 7 days, most frequent first. */
  failures_by_kind?: { key: string; count: number; http_status?: Num }[]
  errors_1h?: Num
}

export type Feed = Generated & {
  lines: string[]
  total: number
  reset: boolean
  /** Offset to ask for next; derived from the request when the server leaves it out. */
  next_offset?: number | null
}

export type DocRow = {
  doc_id: string
  status: string
  /** A FAILED row whose error is a user cancellation (retried by the next run). */
  cancelled?: boolean
  file_path_masked?: string | null
  updated_at?: string | null
  created_at?: string | null
  chunks_count?: Num
  error_redacted?: string | null
}

export type DocStage = {
  stage: string
  started_at?: string | null
  ended_at?: string | null
  duration_ms?: Num
  /** ok | failed | running | skipped */
  state?: string | null
}

export type LlmCall = {
  ts: string
  purpose?: string | null
  operation?: string | null
  model?: string | null
  prompt_tokens?: Num
  completion_tokens?: Num
  latency_ms?: Num
  status?: string | null
  cache_hit?: boolean | null
  billing?: string | null
  /** A failed call's error kind (classify.py), recorded since PR-9; null for successes and older rows. */
  error_kind?: string | null
  /** The HTTP request that made the call, when it came from one. */
  request_id?: string | null
}

export type DocumentDetail = Generated & {
  doc: {
    doc_id?: string
    status: string
    cancelled?: boolean
    stages: DocStage[]
    file_path_masked?: string | null
    track_id?: string | null
    chunks_count?: Num
    created_at?: string | null
    updated_at?: string | null
    error_redacted?: string | null
    /** The current classified failure; null when the doc is not failed or failed before run tracking. */
    failure?: DocFailureState | null
  }
  /** Failure history for this doc (attempts), newest first. */
  failures: DocFailure[]
  calls: LlmCall[]
  /** False when Token Insights is not recording, so calls cannot be listed. */
  calls_available?: boolean
  /** WARNING+ log lines carrying this doc_id (PR-5): a capped count and the newest rows. */
  logs?: { available?: boolean; count: number | null; first: unknown[] } | null
}

// ---------- health and workers ----------

/** A probe outcome (§3.5 LIGHTRAG_OPS_PROBES.status); `unprobed` is a dependency nothing checks (etcd, MinIO). */
export type ProbeStatus = 'ok' | 'warn' | 'down' | 'unknown' | 'unprobed'

/** One half-hour cell of the 48-cell (24 h) availability strip. */
export type StripCell = {
  /** Slot start (epoch ms): from the server, or counted back from the latest cycle. */
  start: number | null
  status: Exclude<ProbeStatus, 'unprobed'>
  /** Probe results in the slot, when the server counts them. */
  total: number | null
  failed: number | null
  slow: number | null
}

export type DepHealth = {
  id: string
  /** Display name from the server ("Neo4j"); the i18n name of the id otherwise. */
  name?: string | null
  /** What it is (graph, vector, embed, …): picks the topology node for store-agnostic ids. */
  kind?: string | null
  /** Where it is checked ("neo4j:7687"), without credentials. */
  target?: string | null
  status: ProbeStatus
  /** The server has no result for it yet. */
  stale?: boolean
  latency_ms?: Num
  /** When it was last checked (the cycle that produced `status`). */
  checked_at?: string | null
  last_ok_at?: string | null
  consecutive_failures?: Num
  error_class?: string | null
  /** Dependency-specific safe detail (whitelisted on the server; URLs carry no userinfo). */
  detail: Record<string, unknown>
  /** 48 half-hour cells, oldest first; empty when the server sent none (the Overview summary). */
  strip: StripCell[]
  /** Seconds between checks: 30 for most, 900 for SMTP and TLS, 300 for the IdP (§2.13). */
  interval_s?: Num
  /** Health is read from real traffic (the LLM provider), so there is nothing to re-check. */
  passive?: boolean
}

export type OpsHealth = Generated & {
  /** The latest probe cycle: when, how long, and which worker (lease holder) ran it. */
  cycle: { at: string | null; duration_ms: Num; holder: string | null; holder_pid: Num; interval_s: Num } | null
  deps: DepHealth[]
  /** False when OPS_PROBES_ENABLED is off on the server. */
  enabled?: boolean
}

export type ProbeResult = {
  ts: string
  status: ProbeStatus
  latency_ms?: Num
  error_class?: string | null
  detail?: Record<string, unknown> | null
}

/**
 * One blocked or blocking Postgres backend: durations, statement type and a
 * query fingerprint and length. Never query text or parameters (§2.6).
 */
export type PgBlocking = {
  pid: Num
  blocked_by: number[]
  duration_s: Num
  state?: string | null
  statement_type?: string | null
  fingerprint?: string | null
  query_length?: Num
  wait_event?: string | null
}

export type DepDetail = Generated & {
  id: string
  /** The dependency's current card, when the server includes it. */
  dep?: DepHealth | null
  latency_series: { t: number; latency_ms: number | null; status: ProbeStatus }[]
  recent: ProbeResult[]
  detail: Record<string, unknown>
  /** Postgres only: blocked and blocking backends. */
  blocking: PgBlocking[]
  error_classes: { key: string; count: number }[]
}

export type QueueCounts = { running: Num; queued: Num; in_flight?: Num }

/** Whitelisted per-worker numbers from the heartbeat (§3.6). Missing ones read "–". */
export type WorkerSnapshot = {
  rss: Num
  cpu_pct: Num
  fds: Num
  threads: Num
  instances: Num
  loop_lag_ms: Num
  manager_rtt_ms: Num
  /** local | ok | unresponsive (multi-worker: the shared-state Manager). */
  manager_state?: string | null
  pool: { size: Num; idle: Num; max: Num; wait_ms: Num } | null
  queues: { llm?: QueueCounts | null; embed?: QueueCounts | null; rerank?: QueueCounts | null }
  recorder: { buffer: Num; last_flush_ok_at: string | null; flush_failures: Num; lost_rows: Num; dropped_events: Num } | null
  log_sink: { buffer: Num; dropped: Num; rate_limited: Num } | null
  drainers: { workspace: string; state?: string | null; backoff_until?: string | null }[]
  /** Per-role queues in the StatusCard shape, when the heartbeat carries them. */
  llm_queue_status?: Record<string, unknown> | null
  embedding_queue_status?: Record<string, unknown> | null
  rerank_queue_status?: Record<string, unknown> | null
}

export type OpsWorker = {
  worker_id: string
  pid: Num
  host?: string | null
  mode?: string | null
  version?: string | null
  started_at: string | null
  heartbeat_age_s: Num
  alive: boolean | null
  superseded: boolean
  exited_at: string | null
  leases_held: string[]
  /** The worker that answered this request. */
  self?: boolean
  snapshot: WorkerSnapshot
}

/** Container and host numbers (§3.6): cgroup v2 memory and CPU, load average (host-wide), disk use. */
export type HostInfo = {
  mem_used: Num
  mem_limit: Num
  cpu_pct: Num
  load: number[] | null
  disks: { path: string; used: Num; total: Num }[]
  sampled_at?: string | null
}

export type OpsWorkers = Generated & {
  items: OpsWorker[]
  host: HostInfo | null
  mode?: string | null
  expected?: Num
  live?: Num
}

export type WorkerSample = { t: number; rss: number | null; cpu: number | null; loop_lag: number | null; pool_wait: number | null }

/** `LightragStatus.configuration` with URLs stripped of userinfo and secrets redacted on the server. */
export type OpsConfig = Generated & {
  configuration: Record<string, unknown>
  working_directory?: string | null
  input_directory?: string | null
  core_version?: string | null
  api_version?: string | null
}

export type SmtpTestResult = { ok: boolean; error_class?: string | null; latency_ms?: Num; detail?: Record<string, unknown> | null }

// ---------- logs and correlate (PR-5) ----------

/** The (ts, id) keyset position of a row (FR-21). */
export type LogCursor = { ts: string; id: number }

/**
 * One row of LIGHTRAG_OPS_LOGS (§3.5), redacted when it was written. `exc`
 * (the redacted traceback) comes only from /logs/{id}; list rows say
 * `has_exc`. `repeat_count` > 1 is identical lines coalesced by the sink.
 */
export type LogEntry = {
  id: number
  ts: string
  /** Python level number (30 WARNING, 40 ERROR, 50 CRITICAL). */
  level: number
  logger: string
  module: string | null
  lineno: number | null
  pid: number | null
  worker_id: string | null
  workspace: string | null
  request_id: string | null
  client_request_id: string | null
  run_id: string | null
  track_id: string | null
  doc_id: string | null
  operation: string | null
  source: string | null
  msg: string
  exc_type: string | null
  has_exc: boolean
  exc: string | null
  fingerprint: string | null
  repeat_count: number
}

export type LogPage = Generated & {
  items: LogEntry[]
  /** The cursor for the next older page; null on the last one. */
  next_before: LogCursor | null
  newest_ts: string | null
  /** False when the server's log sink is off (OPS_LOG_SINK=false). */
  enabled?: boolean
}

export type LogDetail = Generated & { entry: LogEntry | null; exc_withheld: boolean }

/** A call site (fingerprint) in the grouped view (FR-23). */
export type LogGroup = {
  fingerprint: string
  logger: string
  module: string | null
  lineno: number | null
  level: number
  exc_type: string | null
  /** A redacted sample message. */
  sample: string
  count: number
  first_seen: string | null
  last_seen: string | null
  workspaces: number | null
}

export type LogGroups = Generated & { groups: LogGroup[] }

/** One line of the Live tail: read from a process's redacted JSONL file, so it has no stored id. */
export type TailLine = {
  /** Stable across polls: the server's key, else time, pid, call site and a message hash. */
  key: string
  ts: string
  level: number
  logger: string
  module: string | null
  lineno: number | null
  pid: number | null
  workspace: string | null
  request_id: string | null
  run_id: string | null
  msg: string
  exc_type: string | null
}

/** GET /logs/tail: the newest lines across live processes, merged by time on the server (§3.8.6). */
export type LogTail = Generated & {
  /** false when OPS_JSONL_LOGS is off on the server; null when it does not say. */
  enabled: boolean | null
  items: TailLine[]
  /** Live process files read. */
  files: number | null
  /** The server stopped before reading every file (its own byte budget). */
  truncated: boolean
}

export type CorrelateType = 'request' | 'log' | 'run' | 'track' | 'doc' | 'workspace' | 'owner'

/** One thing an ID resolved to (FR-50); owner emails come back masked with their workspace. */
export type CorrelateMatch = {
  type: CorrelateType
  id: string
  workspace: string | null
  ts: string | null
  /** A safe display text (a masked email, a masked file name). */
  label: string | null
  /** Rows behind the match (log lines for a request id). */
  count: number | null
}

export type Correlate = Generated & { query: string | null; matches: CorrelateMatch[] }

export type LogExportFormat = 'ndjson' | 'csv'

export type LogExportRequest = {
  filters: Record<string, string>
  reason: string
  include_exc: boolean
  format: LogExportFormat
}

/** What an export answered: the file is already saved; `auditId` when the server named it. */
export type LogExportResult = { filename: string; rows: number | null; auditId: string | null }

const headerOf = (headers: unknown, name: string): string | null => {
  if (!headers || typeof headers !== 'object') return null
  const h = headers as { get?: (key: string) => unknown } & Record<string, unknown>
  const value = typeof h.get === 'function' ? h.get(name) : (h[name] ?? h[name.toLowerCase()])
  return typeof value === 'string' && value ? value : null
}

/**
 * POST a redacted export and save the answer as a file (§2.5 Export…). The
 * response is a blob, so an error body is read back as JSON here: the
 * refusal code (not_operator, rate_limited) and the request ID reach the
 * dialog like any other error.
 */
async function postDownload(path: string, body: unknown, fallbackName: string): Promise<LogExportResult> {
  const response = await axiosInstance.post(`${OPS_PREFIX}${path}`, body, { responseType: 'blob', validateStatus: () => true })
  if (response.status >= 400) {
    let data: unknown
    try {
      const text = await (response.data as Blob).text()
      data = text ? JSON.parse(text) : null
    } catch {
      data = null
    }
    throw toApiError({ status: response.status, statusText: response.statusText, data, headers: response.headers }, path)
  }
  const filename = filenameFromDisposition(headerOf(response.headers, 'content-disposition'), fallbackName)
  const url = URL.createObjectURL(response.data as Blob)
  try {
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    link.click()
  } finally {
    // Revoke after the click has been handled, so the download can start.
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  const rows = Number(headerOf(response.headers, 'x-ops-export-rows'))
  return { filename, rows: Number.isFinite(rows) && rows >= 0 ? rows : null, auditId: headerOf(response.headers, 'x-ops-audit-id') }
}

// ---------- actions and audit (PR-7) ----------

/** Who holds the workspace's action lease (`action:<ws>`, 60 s). */
export type InProgressBy = { actor: string | null; action: string | null; since: string | null }

/**
 * What an action answered (§3.7). `result` is the outcome code
 * (cancellation_requested, started, kicked, …); release-busy answers
 * `released` with a `reason` when it refused. A dry run of "run" answers
 * `would_process` without a result.
 */
export type ActionResponse = {
  result?: string | null
  released?: boolean | null
  reason?: string | null
  audit_id?: string | number | null
  would_process?: WouldProcess | null
  in_progress_by?: InProgressBy | string | null
  /** release-busy: a "process again" request was queued before the release and is kept; offer Run now. */
  run_now_offered?: boolean | null
  /** Release reservations: whether the dead worker's scanning flag was cleared, and how many of its pending enqueues were released. */
  released_scanning?: boolean | null
  released_pending?: Num
  /** The dry run's live flags: what a run now would meet. */
  live?: { busy?: boolean | null; destructive_busy?: boolean | null; paused?: boolean | null; pause_retry_at?: string | null } | null
  generated_at?: string
}

/**
 * Q2 for one workspace: what a run would pick up. `failed` includes the user
 * cancellations (a run retries both) and `cancelled` says how many those are;
 * `in_flight` are docs an interrupted run left mid-pipeline.
 */
export type WouldProcess = { pending?: Num; failed?: Num; cancelled?: Num; in_flight?: Num }

export type RevealKind = 'doc_file_path' | 'doc_error' | 'job_name'
export type RevealResponse = { value: string | null; audit_id?: string | number | null }

/** One LIGHTRAG_OPS_AUDIT row: an intent row before an action, a result row after it. */
export type AuditRow = {
  id: string
  ts: string | null
  actor: string | null
  auth_kind?: string | null
  impersonated_by?: string | null
  action: string
  workspace?: string | null
  target?: string | null
  reason?: string | null
  /** intent | result */
  phase?: string | null
  outcome?: string | null
  request_id?: string | null
}

/** A page of audit rows, newest first; offset pages (page/total) or keyset (`next_before`). */
export type AuditPage = Generated & {
  items: AuditRow[]
  page: number | null
  page_size: number | null
  total: number | null
  next_before: string | null
}

export type AuditFilters = { actor?: string; action?: string; from?: string; to?: string }

// ---------- alerts (PR-8) ----------

/**
 * Whether alert email reaches anyone (FR-63): `ok: false` shows the "alert
 * email is not being delivered" banner. `reason` is a code
 * (smtp_probe_failing, smtp_not_configured, send_failing, no_recipients);
 * `failures` counts failed sends since the last success.
 */
export type AlertChannel = {
  ok: boolean | null
  reason?: string | null
  since?: string | null
  failures?: Num
  /** OPS_ALERT_EMAIL: false means record-only (the first week after rollout). */
  email_enabled?: boolean | null
  last_sent_at?: string | null
}

/** The alert email state as the Alerts view shows it; never the recipient addresses. */
export type AlertEmailState = {
  /** OPS_ALERT_EMAIL; false is record-only. */
  enabled: boolean | null
  /** How many recipients are configured (OPS_ALERT_EMAIL_TO, else ALERT_EMAIL_TO). */
  recipients: number | null
  ok: boolean | null
  reason: string | null
  since: string | null
  failures: number | null
  last_sent_at: string | null
}

/** What an alert is about. Workspace IDs are shown to admins in the app (D9), never in email. */
export type AlertScope = {
  workspace?: string | null
  dep?: string | null
  worker_id?: string | null
  run_id?: string | null
  count?: Num
} & Record<string, unknown>

/**
 * One LIGHTRAG_OPS_ALERTS row (§3.5): `firing` until the rule clears, then
 * `resolved`. An ack is kept in `acked_by`/`acked_at` and never changes the
 * state (FR-61); a re-fire after resolving is a new row.
 */
export type OpsAlert = {
  id: string
  rule: string
  fingerprint: string | null
  severity: string
  /** firing | resolved */
  state: string
  title: string | null
  /** The rule's name in words, from the server's catalogue. */
  label: string | null
  scope: AlertScope
  /** The view the alert drills into (from its `link`). */
  target: OpsTarget | null
  runbook: string | null
  /** OPS_RUNBOOK_BASE_URL + the rule's page, when configured. */
  runbook_url: string | null
  first_seen: string | null
  last_seen: string | null
  resolved_at: string | null
  acked_by: string | null
  acked_at: string | null
  ack_note: string | null
  last_emailed_at: string | null
  /**
   * How the alert reached people: sent, pending, in_app_only (warnings,
   * provider pauses), record_only (OPS_ALERT_EMAIL=false), muted,
   * maintenance, suppressed (after a deploy) or failed. Null when the server
   * does not say; the view then infers it.
   */
  email: string | null
  muted_until: string | null
}

/** Alerts, newest first, keyset-paged by `next_before` (null on the last page). */
export type AlertsPage = Generated & {
  items: OpsAlert[]
  next_before: string | null
  /** False when the evaluator is turned off on this server (OPS_ALERTS_ENABLED). */
  enabled?: boolean
  email: AlertEmailState | null
}

/** One editable threshold of a rule (the `thresholds` KV value, §1.7). */
export type RuleThreshold = {
  key: string
  value: number
  default: number | null
  min: number | null
  max: number | null
  unit: string | null
  /** Whole numbers only (counts, minutes). */
  integer: boolean
}

/** One rule of the catalogue (§1.7) with its runbook and current thresholds. */
export type AlertRule = {
  rule: string
  /** The rule's name in words, from the server's catalogue. */
  label: string | null
  /** The severities the rule can raise, mildest first. */
  severities: string[]
  /** Critical and serious alerts of this rule are emailed; provider pauses and warnings stay in the app. */
  email: boolean
  /** The condition and guard in words ("≥ 20 calls", "2 consecutive"). */
  condition: string | null
  runbook: string | null
  runbook_url: string | null
  thresholds: RuleThreshold[]
  /** Higher values are worse ('above': rates, ages) or lower ('below': disk free, days to expiry). */
  direction: 'above' | 'below' | null
  muted_until: string | null
  mute_reason: string | null
  muted_by: string | null
}

/** A rule mute (KV `alert_mutes`): email and attention for the rule are held until `until`. */
export type AlertMute = { rule: string; until: string | null; reason: string | null; by: string | null; at: string | null }

/** Maintenance mode (KV `maintenance`): alerts are still recorded, email is held. */
export type Maintenance = { until: string | null; reason: string | null; by: string | null; at?: string | null }

export type AlertRules = Generated & {
  rules: AlertRule[]
  /** The viewer may edit thresholds (D8), as the server sees it. */
  operator?: boolean
  mutes: AlertMute[]
  maintenance: Maintenance | null
  email: AlertEmailState | null
  enabled?: boolean
}

/** The Alert drawer: the row, its rule, and earlier occurrences of the same fingerprint. */
export type AlertDetail = Generated & { alert: OpsAlert | null; rule: AlertRule | null; history: OpsAlert[]; email: AlertEmailState | null }

/** An INFO capture for one module (KV `log_capture`), read by the log sink on every worker. */
export type LogCapture = { module: string; expires_at: string; by: string | null; reason: string | null; started_at: string | null }

export type LogCaptureState = Generated & {
  active: LogCapture | null
  /** The modules that may be captured (the server's allowlist); empty when the server does not list them. */
  modules: string[]
  max_minutes: number
  /** False when this server's log sink is off (OPS_LOG_SINK), so nothing would be captured. */
  sink_enabled: boolean | null
}

/** What an alert action answered: `{ok, audit_id}` plus what changed. */
export type AlertActionResponse = {
  ok?: boolean | null
  result?: string | null
  audit_id?: string | number | null
  until?: string | null
  expires_at?: string | null
  generated_at?: string
}

/** The thresholds to change, per rule; only changed values are sent. */
export type RulesChange = Record<string, Record<string, number>>

// ---------- the client ----------

const enc = encodeURIComponent

/** Every read goes through a normaliser (normalize.ts), so views see one shape. */
export const opsApi = {
  status: (signal?: AbortSignal) => get<OpsStatus>('/status', undefined, signal),
  overview: async (signal?: AbortSignal) => normalizeOverview(await get('/overview', undefined, signal)),
  summary: async (signal?: AbortSignal) => normalizeSummary(await get('/processing/summary', undefined, signal)),
  active: async (signal?: AbortSignal): Promise<ActiveRuns> => normalizeActive(await get('/processing/active', undefined, signal)),
  stuck: async (params: Params, signal?: AbortSignal) => normalizeStuck(await get('/processing/stuck', params, signal)),
  workspaces: async (params: Params, signal?: AbortSignal) => normalizePage<WorkspaceRow>(await get('/processing/workspaces', params, signal)),
  failures: async (params: Params, signal?: AbortSignal) => normalizeFailures(await get('/processing/failures', params, signal)),
  failureDocs: async (params: Params, signal?: AbortSignal) => normalizeFailureDocs(await get('/processing/failures/docs', params, signal)),
  emailQueue: async (params: Params, signal?: AbortSignal) => normalizeEmailQueue(await get('/email-queue', params, signal)),
  pauses: async (params: Params, signal?: AbortSignal): Promise<Pauses> => {
    const data = (await get<Partial<Pauses>>('/pauses', params, signal)) ?? {}
    return { ...data, by_slot_kind: data.by_slot_kind ?? {}, items: Array.isArray(data.items) ? data.items : [] }
  },
  /** Provider places: in use, held by which workspaces, and calls waiting. */
  providers: async (signal?: AbortSignal) => normalizeProviders(await get('/processing/providers', undefined, signal)),
  workspace: async (ws: string, signal?: AbortSignal) => normalizeWorkspace(await get(`/workspaces/${enc(ws)}`, undefined, signal)),
  feed: async (ws: string, params: Params, signal?: AbortSignal) => normalizeFeed(await get(`/workspaces/${enc(ws)}/feed`, params, signal)),
  documents: async (ws: string, params: Params, signal?: AbortSignal) =>
    normalizeDocuments(await get(`/workspaces/${enc(ws)}/documents`, params, signal)),
  document: async (ws: string, docId: string, signal?: AbortSignal) =>
    normalizeDocument(await get(`/workspaces/${enc(ws)}/documents/${enc(docId)}`, undefined, signal)),
  events: async (params: Params, signal?: AbortSignal) => normalizeEvents(await get('/events', params, signal)),
  /** Run history (FR-17), newest first; pass the previous answer's `next_before` for the next page. */
  runs: async (params: Params, signal?: AbortSignal) => normalizeRuns(await get('/runs', params, signal)),
  run: async (runId: string, signal?: AbortSignal) => normalizeRunDetail(await get(`/runs/${enc(runId)}`, undefined, signal)),
  health: async (signal?: AbortSignal) => normalizeHealth(await get('/health', undefined, signal)),
  dependency: async (dep: string, hours: number, signal?: AbortSignal) =>
    normalizeDepDetail(dep, await get(`/health/${enc(dep)}`, { hours }, signal)),
  workers: async (signal?: AbortSignal) => normalizeWorkers(await get('/workers', undefined, signal)),
  workerHistory: async (workerId: string, hours: number, signal?: AbortSignal) =>
    normalizeWorkerHistory(await get(`/workers/${enc(workerId)}/history`, { hours }, signal)),
  config: async (signal?: AbortSignal) => normalizeConfig(await get('/config', undefined, signal)),
  /** Re-check one dependency now (rate-limited on the server: one per 10 s per dependency, host-wide). */
  recheck: async (dep: string) => normalizeProbeResult(dep, await post(`/health/${enc(dep)}/probe`)),
  /** EHLO, STARTTLS and NOOP against the configured SMTP server; never sends mail (1 per minute). */
  smtpTest: async () => normalizeSmtpTest(await post('/smtp/test')),
  /** Log rows, newest first (FR-20, FR-21). `before` pages older; `after_ts` follows newer rows (FR-22). */
  logs: async (params: Params, signal?: AbortSignal) => normalizeLogPage(await get('/logs', params, signal)),
  logEntry: async (id: string | number, signal?: AbortSignal) => normalizeLogDetail(await get(`/logs/${enc(String(id))}`, undefined, signal)),
  /** Rows grouped by call site (FR-23). */
  logGroups: async (params: Params, signal?: AbortSignal) => normalizeLogGroups(await get('/logs/groups', params, signal)),
  /**
   * The newest lines of every live process's JSONL file, INFO included,
   * merged by time on the server (§3.8.6). Read from the ends of the files
   * only, and redacted again on read.
   */
  logTail: async (params: Params, signal?: AbortSignal) => normalizeLogTail(await get('/logs/tail', params, signal)),
  /** Redacted export of the current filters, at most 10k rows, audited and operator-only (FR-25). */
  exportLogs: (body: LogExportRequest) =>
    postDownload('/logs/export', body, `ops-logs-${new Date().toISOString().slice(0, 10)}.${body.format === 'csv' ? 'csv' : 'ndjson'}`),
  /** Resolves a pasted ID or owner email to what it names (FR-50). */
  correlate: async (id: string, signal?: AbortSignal) => normalizeCorrelate(await get('/correlate', { id }, signal)),
  /** LLM latency percentiles and rates from the usage table (≤24 h; 7 d is hourly average and max, FR-40). */
  perfLlm: async (window: PerfWindow, group: LlmGroup, signal?: AbortSignal) =>
    normalizePerfLlm(await get('/performance/llm', { window, group }, signal), window, group),
  /** Embed and rerank latency and errors plus vLLM running/waiting/KV cache (FR-41). */
  perfDeps: async (window: PerfWindow, signal?: AbortSignal) => normalizePerfDeps(await get('/performance/deps', { window }, signal), window),
  /** Per-GPU utilisation, memory, temperature and power from the GPU exporter (D5): the latest probe and the window's history. */
  perfGpu: async (window: PerfWindow, signal?: AbortSignal) => normalizePerfGpu(await get('/performance/gpu', { window }, signal)),
  /** HTTP latency and 5xx by route template (FR-42). */
  perfHttp: async (window: PerfWindow, signal?: AbortSignal) => normalizePerfHttp(await get('/performance/http', { window }, signal), window),
  /** Summed queues across loaded instances and the top 10 by queued (FR-44). */
  perfConcurrency: async (signal?: AbortSignal) => normalizePerfConcurrency(await get('/performance/concurrency', undefined, signal)),
  /** Docs per hour, LLM calls per minute, email batches per hour (FR-43). */
  perfThroughput: async (days: number, signal?: AbortSignal) => normalizePerfThroughput(await get('/performance/throughput', { days }, signal), days),
  /** The 20 busiest workspaces by a metric in the window (FR-45). */
  perfTopWorkspaces: async (metric: TopMetric, window: PerfWindow, signal?: AbortSignal) =>
    normalizeTopWorkspaces(await get('/performance/top-workspaces', { metric, window }, signal), metric),
  /** Sign-in health: SSO callback errors, 401s and lockouts, outcomes only (FR-35). */
  signin: async (window: '15m' | '24h', signal?: AbortSignal) => normalizeSignin(await get('/signin', { window }, signal), window),
  /**
   * Admin actions (§3.9): each needs a reason, writes an intent audit row
   * before acting and a result row after, and answers a result code. A
   * refusal the server raises as an HTTP error (rate limit, not operator,
   * audit unavailable) is thrown like any other error.
   */
  cancel: (ws: string, reason: string) => post<ActionResponse>(`/workspaces/${enc(ws)}/actions/cancel`, { reason }),
  /** Starts a run in the background (it retries every pending and failed document). */
  runNow: (ws: string, body: { reason: string; override_pause: boolean }) =>
    post<ActionResponse>(`/workspaces/${enc(ws)}/actions/run`, { ...body, dry_run: false }),
  /** The dry run: counts what a run would process (Q2 for this workspace) and the live flags; nothing starts, no reason needed. */
  runPreview: (ws: string, signal?: AbortSignal) => post<ActionResponse>(`/workspaces/${enc(ws)}/actions/run`, { dry_run: true, override_pause: false }, signal),
  drainEmail: (ws: string, reason: string) => post<ActionResponse>(`/workspaces/${enc(ws)}/actions/drain-email`, { reason }),
  /** Gunicorn only, operator only; `confirm` is the workspace name as typed, the expected values are compared under the lock. */
  releaseBusy: (ws: string, body: { reason: string; expected_run_id: string | null; expected_job_start: string | null; confirm: string }) =>
    post<ActionResponse>(`/workspaces/${enc(ws)}/actions/release-busy`, body),
  /**
   * Gunicorn only, operator only (OQ-12): releases one dead worker's
   * scanning flag (when it owns it) and its share of pending enqueues,
   * nothing else. The expected values are what the page showed; the server
   * compares them under the lock and refuses with cas_mismatch if they changed.
   */
  releaseReservations: (
    ws: string,
    body: { reason: string; confirm: string; worker_id: string; expected_scan_started_at: string | null; expected_pending: number }
  ) => post<ActionResponse>(`/workspaces/${enc(ws)}/actions/release-reservations`, body),
  /**
   * One field in clear (still secret- and email-redacted), audited, operator
   * only. `id` is the document for doc fields; for the job name it is the run
   * the page showed (the server refuses if the job changed since), or omitted.
   */
  reveal: async (body: { kind: RevealKind; workspace: string; id?: string | null; reason: string }): Promise<RevealResponse> => {
    const data = (await post<Partial<RevealResponse>>('/reveal', body)) ?? {}
    return { value: typeof data.value === 'string' ? data.value : null, audit_id: data.audit_id ?? null }
  },
  audit: async (params: Params, signal?: AbortSignal) => normalizeAuditPage(await get('/audit', params, signal)),
  /** The audit rows for the filters as CSV (cells that start a formula are escaped on the server); audited itself. */
  exportAudit: (body: { filters: AuditFilters; reason: string }) =>
    postDownload('/audit/export', body, `ops-audit-${new Date().toISOString().slice(0, 10)}.csv`),
  /** Alerts, newest first (FR-60, FR-61): `state` open | resolved | all, keyset-paged by `before`. */
  alerts: async (params: Params, signal?: AbortSignal) => normalizeAlertsPage(await get('/alerts', params, signal)),
  /** The rule catalogue with runbooks and current thresholds, plus mutes, maintenance and the email state. */
  alertRules: async (signal?: AbortSignal) => normalizeAlertRules(await get('/alerts/rules', undefined, signal)),
  /** One alert for its drawer (`oal=<id>`, the only link an alert email carries). */
  alert: async (id: string, signal?: AbortSignal) => normalizeAlertDetail(await get(`/alerts/${enc(id)}`, undefined, signal)),
  /** Ack (audited): records who and why in acked_by/acked_at/ack_note; the alert stays firing until it clears. */
  ackAlert: (id: string, reason: string) => post<AlertActionResponse>(`/alerts/${enc(id)}/ack`, { reason }),
  /** Mute a rule for `minutes` (at most 7 days); 0 ends the mute. Audited. */
  muteRule: (rule: string, minutes: number, reason: string) => post<AlertActionResponse>(`/alerts/rules/${enc(rule)}/mute`, { minutes, reason }),
  /** Change thresholds (operator, audited, bounds checked on the server). */
  saveRules: (rules: RulesChange, reason: string) => put<AlertActionResponse>('/alerts/rules', { rules, reason }),
  /** Maintenance mode for `minutes`; 0 ends it. Alerts are still recorded, email is held. Audited. */
  setMaintenance: (minutes: number, reason: string) => post<AlertActionResponse>('/maintenance', { minutes, reason }),
  /** The incident timeline over a window as NDJSON: alerts, audit, runs and markers, no log text (FR-65). Audited. */
  exportActivity: (body: { from: string; to: string; reason: string }) =>
    postDownload('/activity/export', body, `ops-incident-${new Date().toISOString().slice(0, 10)}.ndjson`),
  /** The INFO capture in force, if any, and the modules that may be captured (FR-26). */
  logCapture: async (signal?: AbortSignal) => normalizeLogCapture(await get('/logs/capture', undefined, signal)),
  /** Store INFO lines from one module for at most 60 min on every worker (operator, audited); 0 minutes stops it. */
  startCapture: (body: { module: string; minutes: number; reason: string }) => post<AlertActionResponse>('/logs/capture', body)
}

/** Pause counts as flat rows, whichever of the two server shapes arrives. */
export function slotKindRows(counts: SlotKindCounts | null | undefined): { slot: string; kind: string; count: number }[] {
  if (!counts || typeof counts !== 'object') return []
  const rows: { slot: string; kind: string; count: number }[] = []
  for (const [key, value] of Object.entries(counts)) {
    if (typeof value === 'number') {
      const at = key.indexOf(':')
      rows.push({ slot: at > 0 ? key.slice(0, at) : key, kind: at > 0 ? key.slice(at + 1) : '', count: value })
    } else if (value && typeof value === 'object') {
      for (const [kind, n] of Object.entries(value)) if (typeof n === 'number') rows.push({ slot: key, kind, count: n })
    }
  }
  return rows.sort((a, b) => b.count - a.count || a.slot.localeCompare(b.slot) || a.kind.localeCompare(b.kind))
}
