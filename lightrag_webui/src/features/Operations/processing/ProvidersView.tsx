import { useTranslation } from 'react-i18next'
import { cn } from '@/lib/utils'
import { useSettingsStore } from '@/stores/settings'
import { opsApi } from '../api'
import OpsLink from '../components/OpsLink'
import { Panel } from '../components/Panel'
import { ToneChip } from '../components/StatusChip'
import { useOpsNav } from '../context'
import { fmtCount } from '../format'
import { useOpsPoll } from '../poll'
import { IconId, Tone } from '../severity'
import { PlaceJob, PlaceMember, PlaceState, jobPlaces, placeState } from './providers'

/** Places change with every call, so this view reads the server's memory every 5 s. */
const PROVIDERS_SECONDS = 5

const LOOK: Record<PlaceState, { tone: Tone; icon: IconId }> = {
  off: { tone: 'unknown', icon: 'dashed-circle' },
  resting: { tone: 'warn', icon: 'pause' },
  full: { tone: 'info', icon: 'dot' },
  busy: { tone: 'ok', icon: 'check' },
  idle: { tone: 'unknown', icon: 'dot' }
}

/** Places in use out of the limit, as a bar with its numbers beside it. */
function Places({ member }: { member: PlaceMember }) {
  const { t } = useTranslation()
  const ratio = member.limit > 0 ? Math.min(1, member.in_flight / member.limit) : 0
  const values = { inUse: fmtCount(member.in_flight), limit: fmtCount(member.limit) }
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap">
      <span
        className="ops-bar ops-dim"
        role="meter"
        aria-label={t('operations.providers.placesLabel', { name: member.name, ...values })}
        aria-valuemin={0}
        aria-valuemax={member.limit}
        aria-valuenow={Math.min(member.in_flight, member.limit)}
        data-tone={member.resting_seconds > 0 ? 'serious' : undefined}
      >
        <i style={{ transform: `scaleX(${ratio.toFixed(3)})` }} />
      </span>
      <span className="font-mono text-xs tabular-nums">{t('operations.providers.places', values)}</span>
    </span>
  )
}

function JobBlock({ job }: { job: PlaceJob }) {
  const { t } = useTranslation()
  const nav = useOpsNav()
  const title = t(`providerSettings.jobs.title.${job.slot}`, { defaultValue: job.slot })
  const col = (key: string) => t(`operations.providers.col.${key}`)
  const wcol = (key: string) => t(`operations.providers.wcol.${key}`)
  const workspaceLink = (workspace: string, label: string) => (
    <OpsLink
      to={{ ...nav.view, drawer: { kind: 'workspace', id: workspace } }}
      onNavigate={() => nav.openDrawer({ kind: 'workspace', id: workspace })}
      className="break-all underline-offset-2 hover:underline"
    >
      {label}
    </OpsLink>
  )

  if (!job.shared) {
    return (
      <div className="flex flex-col gap-1">
        <h3 className="m-0 text-sm font-semibold">{title}</h3>
        <p className="text-muted-foreground m-0 text-[13px]">
          {job.single
            ? t('operations.providers.single', { model: job.single.model || '–', host: job.single.host || '–' })
            : t('operations.providers.singleUnknown')}
          {job.paused ? ` ${t('operations.providers.paused')}` : ''}
        </p>
      </div>
    )
  }

  const { inUse, limit } = jobPlaces(job)
  const unlisted = job.workspace_count - job.workspaces.length
  return (
    <div className="flex flex-col gap-2.5">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h3 className="m-0 text-sm font-semibold">{title}</h3>
        <span className="text-[13px]">
          {t('operations.providers.summary', { inUse: fmtCount(inUse), limit: fmtCount(limit) })}
        </span>
        <span className={cn('text-[13px]', job.waiting > 0 ? 'font-medium' : 'text-muted-foreground')}>
          {job.waiting > 0
            ? t('operations.providers.waiting', { count: job.waiting, countText: fmtCount(job.waiting) })
            : t('operations.providers.waitingNone')}
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="ops-stack w-full min-w-[720px] text-[13px]">
          <thead>
            <tr className="text-muted-foreground border-b text-xs">
              <th className="p-2 text-left font-medium">{col('provider')}</th>
              <th className="p-2 text-left font-medium">{col('places')}</th>
              <th className="p-2 text-left font-medium">{col('state')}</th>
              <th className="p-2 text-left font-medium">{col('heldBy')}</th>
              <th className="p-2 text-left font-medium">{col('calls')}</th>
            </tr>
          </thead>
          <tbody>
            {job.members.map((member) => {
              const state = placeState(member)
              const hidden = member.holder_count - member.holders.length
              return (
                <tr key={member.name} className={cn('border-b align-top last:border-0', !member.enabled && 'text-muted-foreground')}>
                  <td className="p-2" data-label={col('provider')}>
                    <span className="font-medium">{member.name}</span>{' '}
                    <span className="text-muted-foreground text-xs">
                      {t(`operations.providers.kind.${member.billing}`, { defaultValue: member.billing })}
                      {member.bulk_only ? `, ${t('operations.providers.bulkOnly')}` : ''}
                    </span>
                    <span className="text-muted-foreground block text-xs break-all">
                      {t('providerSettings.jobs.modelOn', { model: member.model || '–', host: member.host || '–' })}
                    </span>
                  </td>
                  <td className="p-2" data-label={col('places')}>
                    <Places member={member} />
                  </td>
                  <td className="p-2" data-label={col('state')}>
                    <ToneChip tone={LOOK[state].tone} icon={LOOK[state].icon}>
                      {t(`operations.providers.state.${state}`, { seconds: fmtCount(Math.ceil(member.resting_seconds)) })}
                    </ToneChip>
                    {state === 'resting' && member.resting_for ? (
                      <span className="text-muted-foreground mt-1 block text-xs">
                        {t(`operations.providers.rest.${member.resting_for}`, { defaultValue: member.resting_for })}
                      </span>
                    ) : null}
                  </td>
                  <td className="p-2" data-label={col('heldBy')}>
                    {member.holders.length ? (
                      <ul className="m-0 flex list-none flex-wrap gap-x-3 gap-y-1 p-0">
                        {member.holders.map((holder) => (
                          <li key={holder.workspace}>
                            {workspaceLink(
                              holder.workspace,
                              t('operations.providers.holder', { workspace: holder.workspace, places: fmtCount(holder.places) })
                            )}
                          </li>
                        ))}
                        {hidden > 0 ? (
                          <li className="text-muted-foreground">
                            {t('operations.providers.moreHolders', { count: hidden, countText: fmtCount(hidden) })}
                          </li>
                        ) : null}
                      </ul>
                    ) : (
                      <span className="text-muted-foreground">{t('operations.providers.nobody')}</span>
                    )}
                  </td>
                  <td className="text-muted-foreground p-2 text-xs" data-label={col('calls')}>
                    {t('operations.providers.calls', {
                      answered: fmtCount(member.answered),
                      refused: fmtCount(member.rejected + member.failed)
                    })}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {job.workspaces.length ? (
        <div className="flex flex-col gap-1.5">
          <p className="m-0 text-[13px] font-medium">{t('operations.providers.workspacesTitle', { job: title })}</p>
          <div className="overflow-x-auto">
            <table className="ops-stack w-full max-w-xl text-[13px]">
              <thead>
                <tr className="text-muted-foreground border-b text-xs">
                  <th className="p-2 text-left font-medium">{wcol('workspace')}</th>
                  <th className="p-2 text-right font-medium">{wcol('places')}</th>
                  <th className="p-2 text-right font-medium">{wcol('waiting')}</th>
                </tr>
              </thead>
              <tbody>
                {job.workspaces.map((w) => (
                  <tr key={w.workspace} className="border-b last:border-0">
                    <td className="p-2" data-label={wcol('workspace')}>
                      {workspaceLink(w.workspace, w.workspace)}
                    </td>
                    <td className="p-2 text-right font-mono tabular-nums" data-label={wcol('places')}>
                      {fmtCount(w.running)}
                    </td>
                    <td className="p-2 text-right font-mono tabular-nums" data-label={wcol('waiting')}>
                      {fmtCount(w.waiting)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-muted-foreground m-0 text-xs">
            {unlisted > 0 ? `${t('operations.providers.moreWorkspaces', { count: unlisted, countText: fmtCount(unlisted) })} ` : ''}
            {job.workspace_limit ? t('operations.providers.perWorkspace', { limit: fmtCount(job.workspace_limit) }) : ''}
          </p>
        </div>
      ) : null}
    </div>
  )
}

/**
 * Provider places (Processing > Providers): for each job, the providers that
 * take its calls, how many places on each are in use, which workspaces hold
 * them, and how many calls are waiting. Read-only; providers are managed on
 * the Providers page.
 */
export default function ProvidersView() {
  const { t } = useTranslation()
  const poll = useOpsPoll((signal) => opsApi.providers(signal), [], PROVIDERS_SECONDS)
  return (
    <Panel
      poll={poll}
      freshness={PROVIDERS_SECONDS}
      title={t('operations.providers.title')}
      sub={t('operations.providers.note')}
      actions={
        <button
          type="button"
          className="hover:bg-muted min-h-8 rounded-lg border px-2.5 text-[13px]"
          onClick={() => useSettingsStore.getState().setCurrentTab('providers')}
        >
          {t('operations.providers.openProviders')}
        </button>
      }
    >
      {(data) => (
        <div className="flex flex-col gap-5">
          {!data.sharing_available && data.jobs.some((job) => job.configured) ? (
            <p className="m-0 text-[13px] text-[color:var(--ops-warn)]">
              {t('operations.providers.unavailable', { reason: data.sharing_reason })}
            </p>
          ) : null}
          {data.jobs.length ? (
            data.jobs.map((job) => <JobBlock key={job.slot} job={job} />)
          ) : (
            <p className="text-muted-foreground m-0 text-[13px]">{t('operations.providers.none')}</p>
          )}
        </div>
      )}
    </Panel>
  )
}
