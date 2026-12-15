import { describe, expect, test } from 'bun:test'
import { jobPlaces, normalizeProviders, placeState, type PlaceMember } from './providers'

const member = (over: Partial<PlaceMember> = {}): PlaceMember => ({
  name: 'paid',
  billing: 'payg',
  model: 'm',
  host: 'paid.example',
  limit: 8,
  enabled: true,
  bulk_only: false,
  in_flight: 0,
  resting_seconds: 0,
  resting_for: '',
  answered: 0,
  rejected: 0,
  failed: 0,
  holders: [],
  holder_count: 0,
  ...over
})

describe('normalizeProviders', () => {
  test('reads a full answer', () => {
    const data = normalizeProviders({
      available: true,
      sharing_available: true,
      sharing_reason: '',
      jobs: [
        {
          slot: 'extraction',
          shared: true,
          configured: true,
          paused: false,
          members: [{ name: 'paid', billing: 'payg', model: 'm', host: 'h', limit: 8, enabled: true, in_flight: 6, holders: [{ workspace: 'a', places: 4 }], holder_count: 2 }],
          waiting: 3,
          workspace_limit: 8,
          workspaces: [{ workspace: 'a', running: 4, waiting: 3 }],
          workspace_count: 2
        },
        { slot: 'query', shared: false, single: { model: 'q', host: 'h' } }
      ]
    })
    expect(data.jobs.length).toBe(2)
    expect(data.jobs[0].members[0].in_flight).toBe(6)
    expect(data.jobs[0].members[0].holders).toEqual([{ workspace: 'a', places: 4 }])
    expect(data.jobs[0].waiting).toBe(3)
    expect(data.jobs[1].single).toEqual({ model: 'q', host: 'h' })
    expect(data.jobs[1].members).toEqual([])
  })

  test('an empty or odd answer gives an empty view', () => {
    expect(normalizeProviders(null).jobs).toEqual([])
    expect(normalizeProviders({ jobs: 'x' }).jobs).toEqual([])
    const job = normalizeProviders({ jobs: [{ slot: 'vision', members: [null, { name: 'x' }], single: {} }] }).jobs[0]
    expect(job.members.length).toBe(1)
    expect(job.members[0].limit).toBe(0)
    expect(job.single).toBeNull()
    expect(normalizeProviders({ sharing_available: false, sharing_reason: '2 workers' }).sharing_reason).toBe('2 workers')
  })
})

describe('placeState', () => {
  test('settings and rests come before the counts', () => {
    expect(placeState(member({ enabled: false, in_flight: 3 }))).toBe('off')
    expect(placeState(member({ resting_seconds: 4, in_flight: 1 }))).toBe('resting')
    expect(placeState(member({ in_flight: 8 }))).toBe('full')
    expect(placeState(member({ in_flight: 2 }))).toBe('busy')
    expect(placeState(member())).toBe('idle')
  })
})

test('a job counts the places of providers that are switched on', () => {
  const job = normalizeProviders({
    jobs: [{ slot: 'extraction', shared: true, members: [member({ in_flight: 6 }), member({ name: 'flat', limit: 2, in_flight: 1 }), member({ name: 'off', limit: 5, enabled: false })] }]
  }).jobs[0]
  expect(jobPlaces(job)).toEqual({ inUse: 7, limit: 10 })
})
