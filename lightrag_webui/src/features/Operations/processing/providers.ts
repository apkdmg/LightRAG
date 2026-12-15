/** Provider places (Processing > Providers): the answer's shape and what to show for it. */

export type PlaceHolder = { workspace: string; places: number }

export type PlaceMember = {
  name: string
  billing: string
  model: string
  host: string
  limit: number
  enabled: boolean
  bulk_only: boolean
  in_flight: number
  resting_seconds: number
  resting_for: string
  answered: number
  rejected: number
  failed: number
  holders: PlaceHolder[]
  holder_count: number
}

export type PlaceWorkspace = { workspace: string; running: number; waiting: number }

export type PlaceJob = {
  slot: string
  /** The job shares its calls between providers right now. */
  shared: boolean
  configured: boolean
  paused: boolean
  members: PlaceMember[]
  waiting: number
  waiting_interactive: number
  workspace_limit: number | null
  workspaces: PlaceWorkspace[]
  workspace_count: number
  /** The one provider of a job that does not share. */
  single: { model: string; host: string } | null
}

export type ProviderPlaces = {
  available?: boolean
  sharing_available: boolean
  sharing_reason: string
  jobs: PlaceJob[]
}

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0)
const str = (v: unknown): string => (typeof v === 'string' ? v : '')
const list = (v: unknown): Record<string, unknown>[] =>
  Array.isArray(v) ? v.filter((x): x is Record<string, unknown> => !!x && typeof x === 'object') : []

/** Read the server's answer defensively: a missing or odd field never breaks the view. */
export function normalizeProviders(raw: unknown): ProviderPlaces {
  const data = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  return {
    ...(typeof data.available === 'boolean' ? { available: data.available } : {}),
    sharing_available: data.sharing_available !== false,
    sharing_reason: str(data.sharing_reason),
    jobs: list(data.jobs).map((job) => {
      const single = job.single && typeof job.single === 'object' ? (job.single as Record<string, unknown>) : null
      return {
        slot: str(job.slot),
        shared: job.shared === true,
        configured: job.configured === true,
        paused: job.paused === true,
        members: list(job.members).map((m) => ({
          name: str(m.name),
          billing: str(m.billing),
          model: str(m.model),
          host: str(m.host),
          limit: num(m.limit),
          enabled: m.enabled !== false,
          bulk_only: m.bulk_only === true,
          in_flight: num(m.in_flight),
          resting_seconds: num(m.resting_seconds),
          resting_for: str(m.resting_for),
          answered: num(m.answered),
          rejected: num(m.rejected),
          failed: num(m.failed),
          holders: list(m.holders).map((h) => ({ workspace: str(h.workspace), places: num(h.places) })),
          holder_count: num(m.holder_count)
        })),
        waiting: num(job.waiting),
        waiting_interactive: num(job.waiting_interactive),
        workspace_limit: typeof job.workspace_limit === 'number' ? job.workspace_limit : null,
        workspaces: list(job.workspaces).map((w) => ({
          workspace: str(w.workspace),
          running: num(w.running),
          waiting: num(w.waiting)
        })),
        workspace_count: num(job.workspace_count),
        single: single && (str(single.model) || str(single.host)) ? { model: str(single.model), host: str(single.host) } : null
      }
    })
  }
}

export type PlaceState = 'off' | 'resting' | 'full' | 'busy' | 'idle'

/** One word for what a provider is doing: off, resting, full, taking calls, or idle. */
export function placeState(member: PlaceMember): PlaceState {
  if (!member.enabled) return 'off'
  if (member.resting_seconds > 0) return 'resting'
  if (member.limit > 0 && member.in_flight >= member.limit) return 'full'
  return member.in_flight > 0 ? 'busy' : 'idle'
}

/** Places in use and available across a job's providers that are switched on. */
export function jobPlaces(job: PlaceJob): { inUse: number; limit: number } {
  const on = job.members.filter((m) => m.enabled)
  return {
    inUse: job.members.reduce((sum, m) => sum + m.in_flight, 0),
    limit: on.reduce((sum, m) => sum + m.limit, 0)
  }
}
