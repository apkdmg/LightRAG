import { describe, expect, test } from 'bun:test'
import type {
  PoolMemberView,
  ServerPoolsView,
  ServerProviderSlot,
  SlotPoolView
} from '@/api/lightrag'
import {
  NEW_MEMBER,
  hostOf,
  overflowFromDefault,
  suggestName,
  type DraftError,
  draftFromMember,
  inputFromMember,
  memberFromDraft,
  memberState,
  moveMember,
  orderedMembers,
  poolKeyPreview
} from './serverPools'

const member = (name: string, over: Partial<PoolMemberView> = {}): PoolMemberView => ({
  name,
  billing: 'subscription',
  base_url: 'https://flat.example/v1',
  model: `${name}-model`,
  limit: 1,
  enabled: true,
  bulk_only: false,
  stream: false,
  wait_budget: 0,
  timeout: null,
  reasoning_effort: null,
  api_key_set: true,
  api_key_preview: '...9999',
  ...over
})

const pool = (members: PoolMemberView[], over: Partial<SlotPoolView> = {}): SlotPoolView => ({
  enabled: true,
  members,
  running: true,
  live: null,
  ...over
})

const empty = pool([], { enabled: false, running: false })
const view = (extraction: SlotPoolView): ServerPoolsView => ({
  available: true,
  reason: '',
  pools: { extraction, query: empty, vision: empty }
})

describe('memberFromDraft', () => {
  const good = { ...NEW_MEMBER, name: 'flat', baseUrl: 'https://flat.example/v1', model: 'm' }

  test('builds a member and leaves the key out when blank', () => {
    const result = memberFromDraft({ ...good, limit: '2', waitBudget: '300' }, true, [], true)
    expect(result).toEqual({
      member: {
        name: 'flat',
        billing: 'subscription',
        base_url: 'https://flat.example/v1',
        model: 'm',
        limit: 2,
        enabled: true,
        bulk_only: false,
        stream: false,
        wait_budget: 300,
        timeout: null,
        reasoning_effort: null
      }
    })
  })

  test('sends a typed key', () => {
    const result = memberFromDraft({ ...good, apiKey: 'sk-new' }, false, [], false)
    expect('member' in result && result.member.api_key).toBe('sk-new')
    expect('member' in result && result.member.enabled).toBe(false)
  })

  test.each([
    [{ name: ' ' }, 'nameRequired'],
    [{ name: '-bad' }, 'nameInvalid'],
    [{ name: 'taken' }, 'nameTaken'],
    [{ baseUrl: '' }, 'baseUrlRequired'],
    [{ model: ' ' }, 'modelRequired'],
    [{ limit: '0' }, 'limitInvalid'],
    [{ limit: '1.5' }, 'limitInvalid'],
    [{ waitBudget: '-1' }, 'waitInvalid'],
    [{ timeout: '0' }, 'timeoutInvalid']
  ])('refuses %j', (change, error) => {
    expect(memberFromDraft({ ...good, ...change }, true, ['taken'], true)).toEqual({
      error: error as DraftError
    })
  })

  test('a new base URL needs its own key', () => {
    expect(memberFromDraft(good, true, [], false)).toEqual({ error: 'keyRequired' })
  })
})

describe('poolKeyPreview', () => {
  const pools = view(pool([member('flat'), member('paid', { base_url: 'https://paid.example/v1', api_key_preview: '...8888' })]))

  test('keeps the key of the member being edited', () => {
    expect(poolKeyPreview(pools, null, 'extraction', 'flat', 'https://flat.example/v1/')).toBe('...9999')
  })

  test('reuses another member key on the same base URL only', () => {
    expect(poolKeyPreview(pools, null, 'extraction', 'new', 'https://paid.example/v1')).toBe('...8888')
    expect(poolKeyPreview(pools, null, 'extraction', 'new', 'https://elsewhere.example/v1')).toBeNull()
  })

  test('a member moved to a new base URL does not keep its old key', () => {
    expect(poolKeyPreview(pools, null, 'extraction', 'flat', 'https://elsewhere.example/v1')).toBeNull()
  })
})

describe('order', () => {
  const members = [
    member('paid-a', { billing: 'payg' }),
    member('flat-a'),
    member('paid-b', { billing: 'payg' }),
    member('flat-b')
  ]

  test('subscriptions are tried first whatever the stored order', () => {
    expect(orderedMembers(pool(members)).map((m) => m.name)).toEqual(['flat-a', 'flat-b', 'paid-a', 'paid-b'])
  })

  test('a member moves among its own kind', () => {
    expect(moveMember(members, 'flat-b', -1).map((m) => m.name)).toEqual(['paid-a', 'flat-b', 'paid-b', 'flat-a'])
    expect(moveMember(members, 'paid-a', 1).map((m) => m.name)).toEqual(['paid-b', 'flat-a', 'paid-a', 'flat-b'])
  })

  test('the first of a kind cannot move earlier', () => {
    expect(moveMember(members, 'flat-a', -1)).toBe(members)
    expect(moveMember(members, 'ghost', 1)).toBe(members)
  })
})

describe('memberState', () => {
  const live = (over: object) => ({
    waiting: 0,
    workspace_limit: 8,
    members: [{ name: 'flat', limit: 2, enabled: true, in_flight: 0, resting_seconds: 0, resting_for: '', call_seconds: 4, answered: 0, rejected: 0, failed: 0, ...over }]
  })

  test('reads the running pool', () => {
    expect(memberState(pool([member('flat')], { live: live({}) }), member('flat'))).toBe('ready')
    expect(memberState(pool([member('flat')], { live: live({ in_flight: 2 }) }), member('flat'))).toBe('busy')
    expect(memberState(pool([member('flat')], { live: live({ resting_seconds: 4.5, resting_for: 'rejected' }) }), member('flat'))).toBe('resting')
  })

  test('settings come before live state', () => {
    expect(memberState(pool([]), member('flat', { enabled: false }))).toBe('off')
    expect(memberState(pool([]), member('flat', { api_key_set: false }))).toBe('noKey')
    expect(memberState(pool([], { running: false }), member('flat'))).toBe('idle')
  })
})

test('a stored member round-trips without its key', () => {
  const stored = member('flat', { limit: 3, wait_budget: 120, timeout: 900, stream: true, bulk_only: true })
  const input = inputFromMember(stored)
  expect('api_key' in input).toBe(false)
  expect('api_key_preview' in input).toBe(false)
  const draft = draftFromMember(stored, 'custom')
  expect(memberFromDraft(draft, true, [], true)).toEqual({ member: input })
})

describe('names', () => {
  test('a name is made valid and unique', () => {
    expect(suggestName('Synthetic', [])).toBe('Synthetic')
    expect(suggestName('Synthetic', ['Synthetic'])).toBe('Synthetic 2')
    expect(suggestName('Synthetic', ['Synthetic', 'Synthetic 2'])).toBe('Synthetic 3')
    expect(suggestName('127.0.0.1:8801', [])).toBe('127.0.0.1 8801')
    expect(suggestName('  (beta) plan!', [])).toBe('beta plan')
    expect(suggestName('', [])).toBe('provider')
  })

  test('the host is read from a base URL', () => {
    expect(hostOf('https://router.example.ai/v1')).toBe('router.example.ai')
    expect(hostOf('not a url')).toBe('not a url')
    expect(hostOf(null)).toBe('')
  })
})

describe('overflowFromDefault', () => {
  const slot = (over: object = {}): ServerProviderSlot =>
    ({
      effective: {
        binding: 'openai',
        host: 'https://paid.example/v1',
        model: 'paid-model',
        reasoning_effort: null,
        source: 'env',
        api_key_preview: '...8888',
        ...over
      }
    }) as ServerProviderSlot
  const added = inputFromMember(member('Synthetic'))

  test('keeps the job provider behind a new subscription, without a key', () => {
    const behind = overflowFromDefault(slot(), added, 'Paid')
    expect(behind?.billing).toBe('payg')
    expect(behind?.base_url).toBe('https://paid.example/v1')
    expect(behind?.model).toBe('paid-model')
    expect(behind?.name).toBe('Paid')
    expect(behind && 'api_key' in behind).toBe(false)
  })

  test('never gives two providers the same name', () => {
    expect(overflowFromDefault(slot(), added, 'Synthetic')?.name).toBe('Synthetic 2')
  })

  test('offers nothing when the provider cannot be pooled or is the same one', () => {
    expect(overflowFromDefault(slot({ binding: 'bedrock' }), added, 'x')).toBeNull()
    expect(overflowFromDefault(slot({ model: null }), added, 'x')).toBeNull()
    const same = slot({ host: 'https://flat.example/v1/', model: 'Synthetic-model' })
    expect(overflowFromDefault(same, added, 'x')).toBeNull()
  })
})
