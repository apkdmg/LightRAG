import { useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { CheckIcon, PencilIcon, PlusIcon } from 'lucide-react'

import Button from '@/components/ui/Button'
import Switch from '@/components/ui/Switch'
import {
  deleteServerPool,
  setServerPool,
  switchServerPool,
  updateServerPoolMember,
  type PoolLiveMember,
  type PoolMemberInput,
  type PoolMemberView,
  type ProviderSlotKey,
  type ServerPoolsView,
  type ServerProviderView,
  type SlotPoolView
} from '@/api/lightrag'
import { cn } from '@/lib/utils'
import DefaultProviderDialog from '@/features/DefaultProviderDialog'
import PoolMemberDialog from '@/features/PoolMemberDialog'
import {
  hostOf,
  inputFromMember,
  memberState,
  moveMember,
  orderedMembers,
  type MemberState
} from '@/features/serverPools'

type Translate = (key: string, options?: Record<string, unknown>) => string

/** The round stop on the route line. Filled for a subscription, hollow for pay as you go. */
function Stop({
  tone,
  children
}: {
  tone: 'subscription' | 'payg' | 'inUse' | 'idle' | 'add'
  children?: ReactNode
}) {
  return (
    <span
      aria-hidden="true"
      className={cn(
        'absolute top-[-3px] -left-[42px] flex size-7 items-center justify-center rounded-full text-xs font-semibold tabular-nums',
        tone === 'subscription' && 'bg-emerald-500 text-white',
        tone === 'payg' && 'bg-card border-foreground/70 text-foreground border-2',
        tone === 'inUse' && 'bg-foreground text-background',
        tone === 'idle' && 'bg-card border-muted-foreground/50 text-muted-foreground border border-dashed',
        tone === 'add' && 'bg-card border-muted-foreground/50 text-muted-foreground border border-dashed'
      )}
    >
      {children}
    </span>
  )
}

/** Places in use out of the limit: dots while they can be counted, a bar past that. */
function Meter({ inFlight, limit }: { inFlight: number; limit: number }) {
  if (limit <= 10) {
    return (
      <span className="inline-flex gap-1" aria-hidden="true">
        {Array.from({ length: limit }, (_, i) => (
          <span
            key={i}
            className={cn(
              'size-2 rounded-full',
              i < inFlight ? 'bg-emerald-500' : 'bg-muted-foreground/25'
            )}
          />
        ))}
      </span>
    )
  }
  return (
    <span className="bg-muted-foreground/25 inline-block h-2 w-16 overflow-hidden rounded-full" aria-hidden="true">
      <span
        className="block h-full rounded-full bg-emerald-500"
        style={{ width: `${Math.min(100, (inFlight / limit) * 100)}%` }}
      />
    </span>
  )
}

function waitLine(member: PoolMemberView, t: Translate): string | null {
  if (member.billing !== 'subscription') return null
  const seconds = member.wait_budget
  if (seconds <= 0) return t('providerSettings.jobs.wait.none')
  return seconds % 60 === 0
    ? t('providerSettings.jobs.wait.minutes', { count: seconds / 60 })
    : t('providerSettings.jobs.wait.seconds', { count: seconds })
}

function MemberStatus({
  state,
  member,
  live,
  t
}: {
  state: MemberState
  member: PoolMemberView
  live: PoolLiveMember | undefined
  t: Translate
}) {
  const counts =
    live && (live.answered || live.rejected || live.failed)
      ? t('providerSettings.jobs.counts', {
        answered: live.answered,
        rejected: live.rejected + live.failed
      })
      : undefined
  if (state === 'ready' || state === 'busy') {
    const inFlight = live?.in_flight ?? 0
    const limit = live?.limit ?? member.limit
    return (
      <div className="text-sm" title={counts}>
        <Meter inFlight={inFlight} limit={limit} />
        <p className={cn('mt-1 text-xs', state === 'busy' ? 'text-foreground' : 'text-muted-foreground')}>
          {t(`providerSettings.jobs.state.${state}`, { inFlight, limit })}
        </p>
      </div>
    )
  }
  if (state === 'resting') {
    return (
      <div className="text-xs" title={counts}>
        <p className="font-medium text-amber-600 dark:text-amber-400">
          {t('providerSettings.jobs.state.resting', {
            seconds: Math.ceil(live?.resting_seconds ?? 0)
          })}
        </p>
        {live?.resting_for && (
          <p className="text-muted-foreground mt-0.5">
            {t(`providerSettings.jobs.rest.${live.resting_for}`)}
          </p>
        )}
      </div>
    )
  }
  return (
    <p
      className={cn(
        'text-xs',
        state === 'noKey' ? 'font-medium text-red-600 dark:text-red-400' : 'text-muted-foreground'
      )}
      title={counts}
    >
      {t(`providerSettings.jobs.state.${state}`)}
    </p>
  )
}

interface ServerJobSectionProps {
  slotKey: ProviderSlotKey
  view: ServerProviderView
  pools: ServerPoolsView
  /** Nothing can be changed right now: read-only settings, or a change on its way. */
  locked: boolean
  busy: boolean
  apply: (change: () => Promise<ServerPoolsView>, done: string) => Promise<boolean>
  onDefaultChanged: (next: ServerProviderView) => void
  /** Say what adding a provider is for. Once on the page is enough. */
  showInvite: boolean
}

/** One job and the route its calls take: providers in order, then the default. */
export default function ServerJobSection({
  slotKey,
  view,
  pools,
  locked,
  busy,
  apply,
  onDefaultChanged,
  showInvite
}: ServerJobSectionProps) {
  const { t } = useTranslation()
  const [memberDialog, setMemberDialog] = useState<{ editing: PoolMemberView | null } | null>(null)
  const [changingDefault, setChangingDefault] = useState(false)

  const slot = view[slotKey]
  const pool: SlotPoolView = pools.pools[slotKey]
  const members = orderedMembers(pool)
  const subscriptions = members.filter((m) => m.billing === 'subscription')
  const payg = members.filter((m) => m.billing === 'payg')
  const hasMembers = members.length > 0
  const paused = hasMembers && !pool.enabled
  const defaultInUse = !pool.running
  const cannotShare = locked || !pools.available
  const title = t(`providerSettings.jobs.title.${slotKey}`)
  const total = view.impact.total_workspaces

  const replace = (next: PoolMemberInput[], done: string) =>
    apply(
      () =>
        next.length
          ? setServerPool(slotKey, { enabled: hasMembers ? pool.enabled : true, members: next })
          : deleteServerPool(slotKey),
      done
    )

  const handleSave = async (member: PoolMemberInput, behind: PoolMemberInput | null) => {
    const editing = memberDialog?.editing ?? null
    const stored = pool.members.map(inputFromMember)
    const next = editing
      ? stored.map((m) => (m.name === editing.name ? member : m))
      : [...stored, member, ...(behind ? [behind] : [])]
    const done = editing
      ? t('providerSettings.jobs.toast.saved', { name: member.name })
      : behind
        ? t('providerSettings.jobs.toast.addedWith', { name: member.name, other: behind.name })
        : t('providerSettings.jobs.toast.added', { name: member.name })
    if (await replace(next, done)) setMemberDialog(null)
  }

  const handleMove = (name: string, direction: -1 | 1) =>
    replace(
      moveMember(pool.members, name, direction).map(inputFromMember),
      t('providerSettings.jobs.toast.order')
    )

  const handleRemove = async (name: string) => {
    const next = pool.members.filter((m) => m.name !== name).map(inputFromMember)
    if (await replace(next, t('providerSettings.jobs.toast.removed', { name }))) {
      setMemberDialog(null)
    }
  }

  const renderMember = (member: PoolMemberView, index: number) => {
    const state = memberState(pool, member)
    const live = pool.live?.members.find((m) => m.name === member.name)
    const active = member.enabled && pool.running
    const wait = waitLine(member, t)
    return (
      <li key={member.name} className="relative">
        <Stop tone={active ? member.billing : 'idle'}>{index + 1}</Stop>
        <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
          <div className={cn('min-w-0 flex-1 basis-72', !member.enabled && 'opacity-60')}>
            <p className="flex flex-wrap items-baseline gap-x-2">
              <span className="text-sm font-medium">{member.name}</span>
              <span className="text-muted-foreground text-xs">
                {t(`providerSettings.jobs.kind.${member.billing}`)}
                {member.bulk_only && `, ${t('providerSettings.jobs.tag.bulkOnly')}`}
                {member.stream && `, ${t('providerSettings.jobs.tag.stream')}`}
              </span>
            </p>
            <p className="text-muted-foreground mt-0.5 text-xs break-all">
              {t('providerSettings.jobs.modelOn', {
                model: member.model,
                host: hostOf(member.base_url)
              })}
            </p>
            {wait && <p className="text-muted-foreground mt-0.5 text-xs">{wait}</p>}
          </div>
          <div className="flex items-center gap-3">
            <div className="min-w-36">
              <MemberStatus state={state} member={member} live={live} t={t} />
            </div>
            <Switch
              checked={member.enabled}
              disabled={cannotShare}
              // While the job is paused the switch still holds, but nothing is on.
              className={paused ? 'opacity-50' : undefined}
              aria-label={t('providerSettings.jobs.useLabel', { name: member.name })}
              onCheckedChange={(on) =>
                apply(
                  () => updateServerPoolMember(slotKey, member.name, { enabled: on }),
                  on
                    ? t('providerSettings.jobs.toast.on', { name: member.name })
                    : t('providerSettings.jobs.toast.off', { name: member.name })
                )
              }
            />
            <Button
              size="icon"
              variant="ghost"
              disabled={cannotShare}
              tooltip={t('providerSettings.jobs.edit')}
              aria-label={t('providerSettings.jobs.editLabel', { name: member.name })}
              onClick={() => setMemberDialog({ editing: member })}
            >
              <PencilIcon className="size-4" />
            </Button>
          </div>
        </div>
      </li>
    )
  }

  const note = (key: string, text: string) => (
    <li key={key} className="text-muted-foreground relative text-xs">
      <span
        aria-hidden="true"
        className="bg-border absolute top-1.5 -left-[31px] size-1.5 rounded-full"
      />
      {text}
    </li>
  )

  const defaultStop = (
    <li key="default" className="relative">
      <Stop tone={defaultInUse ? 'inUse' : 'idle'}>
        {defaultInUse && <CheckIcon className="size-4" strokeWidth={3} />}
      </Stop>
      <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
        <div className={cn('min-w-0 flex-1 basis-72', !defaultInUse && 'opacity-70')}>
          <p className="flex flex-wrap items-baseline gap-x-2">
            <span className="text-sm font-medium">
              {hasMembers ? t('providerSettings.jobs.default.title') : slot.effective.model || '—'}
            </span>
            <span className="text-muted-foreground text-xs">
              {slot.effective.source === 'webui'
                ? t('providerSettings.jobs.default.setHere')
                : t('providerSettings.jobs.default.fromEnv')}
            </span>
          </p>
          <p className="text-muted-foreground mt-0.5 text-xs break-all">
            {hasMembers
              ? t('providerSettings.jobs.modelOn', {
                model: slot.effective.model || '—',
                host: hostOf(slot.effective.host) || '—'
              })
              : t('providerSettings.jobs.default.on', { host: hostOf(slot.effective.host) || '—' })}
          </p>
          {hasMembers && (
            <p className="text-muted-foreground mt-0.5 text-xs">
              {defaultInUse
                ? t('providerSettings.jobs.default.inUseInstead')
                : t('providerSettings.jobs.default.standby')}
            </p>
          )}
        </div>
        <div className="flex items-center gap-3">
          {defaultInUse && (
            <p className="text-xs font-medium text-emerald-600 dark:text-emerald-400">
              {t('providerSettings.jobs.default.inUse')}
            </p>
          )}
          <Button
            size="sm"
            variant="outline"
            disabled={locked}
            onClick={() => setChangingDefault(true)}
          >
            {t('providerSettings.jobs.default.change')}
          </Button>
        </div>
      </div>
    </li>
  )

  const addStop = (
    <li key="add" className="relative">
      <Stop tone="add">
        <PlusIcon className="size-3.5" />
      </Stop>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <Button
          size="sm"
          variant="outline"
          className="border-dashed"
          disabled={cannotShare}
          onClick={() => setMemberDialog({ editing: null })}
        >
          {t('providerSettings.jobs.add')}
        </Button>
        {!hasMembers && showInvite && (
          <p className="text-muted-foreground max-w-md text-xs">
            {t('providerSettings.jobs.invite')}
          </p>
        )}
      </div>
    </li>
  )

  return (
    <section className="bg-card text-card-foreground rounded-xl border p-5 sm:p-6">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 basis-64">
          <h2 className="text-base leading-tight font-semibold">{title}</h2>
          <p className="text-muted-foreground mt-1 max-w-prose text-sm">
            {t(`providerSettings.jobs.description.${slotKey}`)}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            {t('providerSettings.server.appliesTo', {
              affected: Math.max(total - view.impact.own_provider_by_slot[slotKey], 0),
              total
            })}
          </p>
          {pool.running && !!pool.live?.waiting && (
            <p className="mt-1 text-xs font-medium">
              {t('providerSettings.jobs.waiting', { count: pool.live.waiting })}
            </p>
          )}
        </div>
        {hasMembers && (
          <Button
            size="sm"
            variant={paused ? 'default' : 'outline'}
            disabled={cannotShare}
            onClick={() =>
              apply(
                () => switchServerPool(slotKey, paused),
                paused
                  ? t('providerSettings.jobs.toast.resumed')
                  : t('providerSettings.jobs.toast.paused')
              )
            }
          >
            {paused ? t('providerSettings.jobs.resume') : t('providerSettings.jobs.pause')}
          </Button>
        )}
      </header>

      <ol className="relative mt-6 ml-3.5 flex flex-col gap-5 border-l pb-1 pl-7">
        {!hasMembers && defaultStop}
        {paused && note('paused', t('providerSettings.jobs.pausedNote'))}
        {subscriptions.map((m, i) => renderMember(m, i))}
        {subscriptions.length > 0 &&
          note(
            'then',
            payg.length
              ? t('providerSettings.jobs.thenPayg')
              : t('providerSettings.jobs.thenWait')
          )}
        {payg.map((m, i) => renderMember(m, subscriptions.length + i))}
        {addStop}
        {hasMembers && defaultStop}
      </ol>

      {memberDialog && (
        <PoolMemberDialog
          slot={slotKey}
          jobTitle={title}
          pools={pools}
          server={view}
          pool={pool}
          editing={memberDialog.editing}
          saving={busy}
          onClose={() => setMemberDialog(null)}
          onSave={handleSave}
          onRemove={handleRemove}
          onMove={handleMove}
        />
      )}
      {changingDefault && (
        <DefaultProviderDialog
          slotKey={slotKey}
          jobTitle={title}
          view={view}
          onClose={() => setChangingDefault(false)}
          onChanged={onDefaultChanged}
        />
      )}
    </section>
  )
}
