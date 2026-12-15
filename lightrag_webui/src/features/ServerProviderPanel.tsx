import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'
import { AlertTriangleIcon } from 'lucide-react'

import { Alert, AlertDescription } from '@/components/ui/Alert'
import {
  getServerPools,
  getServerProvider,
  type ServerPoolsView,
  type ServerProviderView
} from '@/api/lightrag'
import { errorMessage } from '@/lib/utils'
import { PROVIDER_SLOT_META } from '@/features/providerPresets'
import OwnProviderWorkspacesDialog from '@/features/OwnProviderWorkspacesDialog'
import ServerJobSection from '@/features/ServerJobSection'

// The destructive color alone is too dark to read on the dark theme.
const DANGER_ALERT = 'border-red-500/50 text-red-600 dark:border-red-500/50 dark:text-red-400 [&>svg]:text-red-500'

const REFRESH_MS = 5000

function pauseReason(kind: string | null, statusCode: number | null, t: (k: string, o?: any) => string) {
  return kind === 'budget_exhausted'
    ? t('providerSettings.server.pauseSpendLimit', { status: statusCode })
    : t('providerSettings.server.pauseInvalidKey', { status: statusCode })
}

interface ServerProviderPanelProps {
  onManageWorkspace: (workspace: string) => void
}

/**
 * Admin-only: where each job sends its calls, for every workspace without its
 * own provider. One section per job; each shows the route its calls take.
 */
export default function ServerProviderPanel({ onManageWorkspace }: ServerProviderPanelProps) {
  const { t } = useTranslation()
  const [showingOwn, setShowingOwn] = useState(false)
  const [view, setView] = useState<ServerProviderView | null>(null)
  const [pools, setPools] = useState<ServerPoolsView | null>(null)
  const [busy, setBusy] = useState(false)
  // A refresh must not overwrite the answer to a change that is on its way.
  const busyRef = useRef(false)
  useEffect(() => {
    busyRef.current = busy
  }, [busy])

  useEffect(() => {
    let cancelled = false
    Promise.all([getServerProvider(), getServerPools()])
      .then(([nextView, nextPools]) => {
        if (cancelled) return
        setView(nextView)
        setPools(nextPools)
      })
      .catch((err) => {
        toast.error(errorMessage(err) || t('providerSettings.errors.loadFailed'))
      })
    return () => {
      cancelled = true
    }
  }, [t])

  // Live figures only move while some job is sharing its calls.
  const anyRunning = !!pools && Object.values(pools.pools).some((p) => p.running)
  useEffect(() => {
    if (!anyRunning) return
    const timer = setInterval(() => {
      if (busyRef.current || document.hidden) return
      getServerPools()
        .then((next) => {
          if (!busyRef.current) setPools(next)
        })
        .catch(() => {
          // A missed refresh only leaves the live figures a few seconds old.
        })
    }, REFRESH_MS)
    return () => clearInterval(timer)
  }, [anyRunning])

  /** Send one change to a job's providers; show its result or its error. */
  const apply = useCallback(
    async (change: () => Promise<ServerPoolsView>, done: string): Promise<boolean> => {
      setBusy(true)
      try {
        const next = await change()
        setPools(next)
        toast.success(
          next.resumed
            ? `${done} ${t('providerSettings.jobs.toast.ingestionResumed', { count: next.resumed })}`
            : done
        )
        return true
      } catch (err) {
        toast.error(errorMessage(err))
        return false
      } finally {
        setBusy(false)
      }
    },
    [t]
  )

  if (!view || !pools) {
    return <p className="text-sm text-muted-foreground">{t('providerSettings.loading')}</p>
  }

  const pauseReasons = view.paused.reasons
    .map((r) => pauseReason(r.kind, r.status_code, t))
    .join('; ')
  const readOnly = view.status === 'no_secret'
  const sharingConfigured = Object.values(pools.pools).some((p) => p.members.length > 0)

  return (
    <>
      {view.status === 'unreadable' && (
        <Alert variant="destructive" className={DANGER_ALERT}>
          <AlertTriangleIcon className="size-4" />
          <AlertDescription>{t('providerSettings.server.unreadable')}</AlertDescription>
        </Alert>
      )}

      {readOnly && (
        <Alert variant="destructive" className={DANGER_ALERT}>
          <AlertTriangleIcon className="size-4" />
          <AlertDescription>{t('providerSettings.server.noSecret')}</AlertDescription>
        </Alert>
      )}

      {view.paused.total > 0 && (
        <Alert variant="destructive" className={DANGER_ALERT}>
          <AlertTriangleIcon className="size-4" />
          <AlertDescription>
            {t('providerSettings.server.paused', {
              count: view.paused.total,
              reason: pauseReasons,
              since: view.paused.since
                ? new Date(view.paused.since * 1000).toLocaleString()
                : '—'
            })}
          </AlertDescription>
        </Alert>
      )}

      {!pools.available && sharingConfigured && (
        <Alert>
          <AlertTriangleIcon className="size-4" />
          <AlertDescription>
            {t('providerSettings.jobs.unavailable', { reason: pools.reason })}
          </AlertDescription>
        </Alert>
      )}

      <div className="max-w-prose text-sm">
        <p>{t('providerSettings.jobs.intro')}</p>
        <p className="mt-1 text-muted-foreground">
          {t('providerSettings.jobs.scope', { count: view.impact.total_workspaces })}{' '}
          {t('providerSettings.server.notCovered')}{' '}
          {view.impact.own_provider_total > 0 && (
            <button
              type="button"
              className="cursor-pointer underline underline-offset-2 hover:text-foreground"
              onClick={() => setShowingOwn(true)}
            >
              {t('providerSettings.server.viewOwn', { count: view.impact.own_provider_total })}
            </button>
          )}
        </p>
      </div>

      {showingOwn && (
        <OwnProviderWorkspacesDialog
          onClose={() => setShowingOwn(false)}
          onManage={onManageWorkspace}
        />
      )}

      <div className="flex flex-col gap-4">
        {PROVIDER_SLOT_META.map(({ key }, index) => (
          <ServerJobSection
            key={key}
            slotKey={key}
            view={view}
            pools={pools}
            locked={readOnly || busy}
            busy={busy}
            apply={apply}
            onDefaultChanged={setView}
            showInvite={
              index === PROVIDER_SLOT_META.findIndex((m) => !pools.pools[m.key].members.length)
            }
          />
        ))}
      </div>

      {view.updated_at && (
        <p className="text-xs text-muted-foreground">
          {t('providerSettings.lastUpdated', {
            at: new Date(view.updated_at).toLocaleString(),
            by: view.updated_by || '—'
          })}
        </p>
      )}
    </>
  )
}
