import type {
  PoolBilling,
  PoolMemberInput,
  PoolMemberView,
  ProviderSlotKey,
  ServerPoolsView,
  ServerProviderSlot,
  ServerProviderView,
  SlotPoolView
} from '@/api/lightrag'
import { knownKeyPreview, sameBaseUrl } from '@/features/serverProviderKeys'

export const SLOT_KEYS: ProviderSlotKey[] = ['extraction', 'query', 'vision']

/** The member form. Numbers are kept as text so a field can be empty while typing. */
export interface MemberDraft {
  name: string
  billing: PoolBilling
  presetId: string
  baseUrl: string
  model: string
  apiKey: string
  limit: string
  waitBudget: string
  timeout: string
  bulkOnly: boolean
  stream: boolean
  reasoning: string
}

export const NEW_MEMBER: MemberDraft = {
  name: '',
  billing: 'subscription',
  presetId: 'custom',
  baseUrl: '',
  model: '',
  apiKey: '',
  limit: '1',
  waitBudget: '0',
  timeout: '',
  bulkOnly: false,
  stream: false,
  reasoning: ''
}

export const draftFromMember = (member: PoolMemberView, presetId: string): MemberDraft => ({
  name: member.name,
  billing: member.billing,
  presetId,
  baseUrl: member.base_url,
  model: member.model,
  apiKey: '',
  limit: String(member.limit),
  waitBudget: String(member.wait_budget),
  timeout: member.timeout == null ? '' : String(member.timeout),
  bulkOnly: member.bulk_only,
  stream: member.stream,
  reasoning: member.reasoning_effort ?? ''
})

/** A stored member as the server takes it back: everything but its key. */
export const inputFromMember = (member: PoolMemberView): PoolMemberInput => ({
  name: member.name,
  billing: member.billing,
  base_url: member.base_url,
  model: member.model,
  limit: member.limit,
  enabled: member.enabled,
  bulk_only: member.bulk_only,
  stream: member.stream,
  wait_budget: member.wait_budget,
  timeout: member.timeout,
  reasoning_effort: member.reasoning_effort
})

export type DraftError =
  | 'nameRequired'
  | 'nameInvalid'
  | 'nameTaken'
  | 'baseUrlRequired'
  | 'modelRequired'
  | 'limitInvalid'
  | 'waitInvalid'
  | 'timeoutInvalid'
  | 'keyRequired'

const NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$/

/**
 * Turn the form into a member, or say what is wrong with it. `otherNames` are
 * the pool's other members; `keyKnown` is whether the server already has a key
 * for this base URL.
 */
export function memberFromDraft(
  draft: MemberDraft,
  enabled: boolean,
  otherNames: string[],
  keyKnown: boolean
): { member: PoolMemberInput } | { error: DraftError } {
  const name = draft.name.trim()
  if (!name) return { error: 'nameRequired' }
  if (!NAME_PATTERN.test(name)) return { error: 'nameInvalid' }
  if (otherNames.includes(name)) return { error: 'nameTaken' }
  const baseUrl = draft.baseUrl.trim()
  if (!baseUrl) return { error: 'baseUrlRequired' }
  const model = draft.model.trim()
  if (!model) return { error: 'modelRequired' }
  const limit = Number(draft.limit)
  if (!Number.isInteger(limit) || limit < 1 || limit > 1000) return { error: 'limitInvalid' }
  const wait = Number(draft.waitBudget || '0')
  if (!Number.isFinite(wait) || wait < 0 || wait > 86400) return { error: 'waitInvalid' }
  const timeout = draft.timeout.trim() === '' ? null : Number(draft.timeout)
  if (timeout !== null && (!Number.isFinite(timeout) || timeout <= 0 || timeout > 7200)) {
    return { error: 'timeoutInvalid' }
  }
  if (!draft.apiKey && !keyKnown) return { error: 'keyRequired' }
  return {
    member: {
      name,
      billing: draft.billing,
      base_url: baseUrl,
      model,
      limit,
      enabled,
      bulk_only: draft.bulkOnly,
      stream: draft.stream,
      wait_budget: wait,
      timeout,
      reasoning_effort: draft.reasoning || null,
      ...(draft.apiKey ? { api_key: draft.apiKey } : {})
    }
  }
}

/**
 * The preview of the key the server would use if the key field stays blank, or
 * null if this base URL needs its own key. Same order as the server: the stored
 * member of this name, any pool member on the base URL, then the server default
 * and `.env` keys.
 */
export function poolKeyPreview(
  pools: ServerPoolsView,
  server: ServerProviderView | null,
  slot: ProviderSlotKey,
  name: string,
  baseUrl: string
): string | null {
  const all = SLOT_KEYS.flatMap((key) => pools.pools[key]?.members ?? [])
  const named = (pools.pools[slot]?.members ?? []).filter((m) => m.name === name)
  for (const member of [...named, ...all]) {
    if (member.api_key_set && sameBaseUrl(member.base_url, baseUrl)) return member.api_key_preview
  }
  return server ? knownKeyPreview(server, slot, baseUrl) : null
}

/** Move a member one step earlier or later among the members of its own kind. */
export function moveMember(
  members: PoolMemberView[],
  name: string,
  direction: -1 | 1
): PoolMemberView[] {
  const index = members.findIndex((m) => m.name === name)
  if (index < 0) return members
  const kind = members[index].billing
  let other = index + direction
  while (other >= 0 && other < members.length && members[other].billing !== kind) {
    other += direction
  }
  if (other < 0 || other >= members.length) return members
  const next = [...members]
  ;[next[index], next[other]] = [next[other], next[index]]
  return next
}

/** Members in the order the pool tries them: subscriptions first. */
export const orderedMembers = (pool: SlotPoolView): PoolMemberView[] => [
  ...pool.members.filter((m) => m.billing === 'subscription'),
  ...pool.members.filter((m) => m.billing === 'payg')
]

export type MemberState = 'off' | 'noKey' | 'resting' | 'busy' | 'ready' | 'idle'

/** What to show for a member, from its settings and the running pool. */
export function memberState(pool: SlotPoolView, member: PoolMemberView): MemberState {
  if (!member.enabled) return 'off'
  if (!member.api_key_set) return 'noKey'
  const live = pool.live?.members.find((m) => m.name === member.name)
  if (!pool.running || !live) return 'idle'
  if (live.resting_seconds > 0) return 'resting'
  return live.in_flight >= live.limit ? 'busy' : 'ready'
}

/** Waits offered as one-click choices, in seconds. Anything else is "custom". */
export const WAIT_CHOICES = [0, 60, 300, 600]

/** How many calls a pay-as-you-go member takes at a time unless told otherwise. */
export const DEFAULT_PAYG_LIMIT = 32

export const hostOf = (url: string | null | undefined): string => {
  if (!url) return ''
  try {
    return new URL(url).host
  } catch {
    return url
  }
}

/** A valid member name close to `label` that no other member has. */
export function suggestName(label: string, taken: string[]): string {
  const base =
    label
      .replace(/[^A-Za-z0-9 _.-]+/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .replace(/^[^A-Za-z0-9]+/, '')
      .slice(0, 56) || 'provider'
  if (!taken.includes(base)) return base
  for (let n = 2; ; n += 1) {
    const name = `${base} ${n}`
    if (!taken.includes(name)) return name
  }
}

/**
 * The provider a job uses today, as a pay-as-you-go member behind a new
 * subscription. Null when it is not OpenAI-compatible or is the same provider
 * as `besides`. The server fills in its key: it already has one for this URL.
 */
export function overflowFromDefault(
  slot: ServerProviderSlot,
  besides: PoolMemberInput,
  label: string
): PoolMemberInput | null {
  const { binding, host, model } = slot.effective
  if (binding !== 'openai' || !host || !model) return null
  if (sameBaseUrl(host, besides.base_url) && model === besides.model) return null
  return {
    name: suggestName(label || hostOf(host), [besides.name]),
    billing: 'payg',
    base_url: host,
    model,
    limit: DEFAULT_PAYG_LIMIT,
    enabled: true,
    bulk_only: false,
    stream: false,
    wait_budget: 0,
    timeout: null,
    reasoning_effort: slot.effective.reasoning_effort || null
  }
}
