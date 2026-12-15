import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'
import {
  ArrowDownIcon,
  ArrowUpIcon,
  CheckCircle2Icon,
  ChevronDownIcon,
  Loader2Icon,
  XCircleIcon
} from 'lucide-react'

import Button from '@/components/ui/Button'
import Checkbox from '@/components/ui/Checkbox'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/Dialog'
import Input from '@/components/ui/Input'
import {
  testServerProvider,
  type PoolBilling,
  type PoolMemberInput,
  type PoolMemberView,
  type ProviderSlotKey,
  type ServerPoolsView,
  type ServerProviderTestResult,
  type ServerProviderView,
  type SlotPoolView
} from '@/api/lightrag'
import { cn, errorMessage } from '@/lib/utils'
import { getPreset, presetForBaseUrl } from '@/features/providerPresets'
import ProviderSlotFields from '@/features/ProviderSlotFields'
import { knownKeyPreview } from '@/features/serverProviderKeys'
import {
  DEFAULT_PAYG_LIMIT,
  NEW_MEMBER,
  WAIT_CHOICES,
  draftFromMember,
  hostOf,
  memberFromDraft,
  overflowFromDefault,
  poolKeyPreview,
  suggestName,
  type MemberDraft
} from '@/features/serverPools'

const KINDS: PoolBilling[] = ['subscription', 'payg']

interface PoolMemberDialogProps {
  slot: ProviderSlotKey
  jobTitle: string
  pools: ServerPoolsView
  server: ServerProviderView
  pool: SlotPoolView
  /** The provider being edited, or null to add one. */
  editing: PoolMemberView | null
  saving: boolean
  onClose: () => void
  /** `behind` is the job's current provider, kept as pay as you go, or null. */
  onSave: (member: PoolMemberInput, behind: PoolMemberInput | null) => void
  onRemove: (name: string) => void
  /** Try a provider earlier (-1) or later (1) among those of its kind. */
  onMove: (name: string, direction: -1 | 1) => void
}

/** Add a provider to a job, or change one. Nothing is sent until the last button. */
export default function PoolMemberDialog({
  slot,
  jobTitle,
  pools,
  server,
  pool,
  editing,
  saving,
  onClose,
  onSave,
  onRemove,
  onMove
}: PoolMemberDialogProps) {
  const { t } = useTranslation()
  const [draft, setDraft] = useState<MemberDraft>(() =>
    editing
      ? draftFromMember(editing, presetForBaseUrl(editing.base_url).id)
      : { ...NEW_MEMBER, waitBudget: '300' }
  )
  const [customWait, setCustomWait] = useState(
    () => !!editing && !WAIT_CHOICES.includes(editing.wait_budget)
  )
  const [showMore, setShowMore] = useState(false)
  const [keepDefault, setKeepDefault] = useState(true)
  const [confirmingRemove, setConfirmingRemove] = useState(false)
  const [testing, setTesting] = useState(false)
  const [test, setTest] = useState<ServerProviderTestResult | null>(null)

  const baseUrl = draft.baseUrl.trim()
  const others = pool.members.filter((m) => m.name !== editing?.name).map((m) => m.name)
  const preset = getPreset(draft.presetId)
  const suggested = suggestName(preset.baseUrl ? preset.label : hostOf(baseUrl), others)
  const name = editing ? editing.name : draft.name.trim() || suggested
  const preview = poolKeyPreview(pools, server, slot, name, baseUrl)
  // The test endpoint knows the keys of the server default and .env only.
  const canTest = !!baseUrl && !!draft.model.trim() && (!!draft.apiKey || !!knownKeyPreview(server, slot, baseUrl))

  const defaultSlot = server[slot]
  const offerDefault =
    !editing && pool.members.length === 0 && draft.billing === 'subscription'
  const behind = offerDefault
    ? overflowFromDefault(
      defaultSlot,
      { ...memberShape(draft, name), name },
      presetForBaseUrl(defaultSlot.effective.host).baseUrl
        ? presetForBaseUrl(defaultSlot.effective.host).label
        : hostOf(defaultSlot.effective.host)
    )
    : null

  const setKind = (billing: PoolBilling) =>
    setDraft((d) => {
      // Move the limit with the kind only while it still holds a starting value.
      const untouched = d.limit === '1' || d.limit === String(DEFAULT_PAYG_LIMIT)
      const limit = !editing && untouched ? (billing === 'payg' ? String(DEFAULT_PAYG_LIMIT) : '1') : d.limit
      return { ...d, billing, limit }
    })

  const handleSave = () => {
    const result = memberFromDraft(
      { ...draft, name, waitBudget: draft.billing === 'subscription' ? draft.waitBudget : '0' },
      editing ? editing.enabled : true,
      others,
      !!preview
    )
    if ('error' in result) {
      toast.error(t(`providerSettings.jobs.errors.${result.error}`))
      if (['nameRequired', 'nameInvalid', 'nameTaken', 'timeoutInvalid'].includes(result.error)) {
        setShowMore(true)
      }
      return
    }
    onSave(result.member, keepDefault ? behind : null)
  }

  const handleTest = async () => {
    setTesting(true)
    setTest(null)
    try {
      setTest(
        await testServerProvider(slot, {
          base_url: baseUrl,
          model: draft.model.trim(),
          reasoning_effort: draft.reasoning,
          ...(draft.apiKey ? { api_key: draft.apiKey } : {})
        })
      )
    } catch (err) {
      toast.error(errorMessage(err))
    } finally {
      setTesting(false)
    }
  }

  // Where this provider stands among those of its kind, as stored now.
  const sameKind = editing
    ? pool.members.filter((m) => m.billing === editing.billing).map((m) => m.name)
    : []
  const place = editing ? sameKind.indexOf(editing.name) : -1

  const label = 'text-sm font-medium'

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        className="max-h-[92vh] overflow-y-auto sm:max-w-xl"
        onCloseAutoFocus={(e) => e.preventDefault()}
      >
        <DialogHeader>
          <DialogTitle>
            {editing
              ? t('providerSettings.jobs.dialog.editTitle', { name: editing.name })
              : t('providerSettings.jobs.dialog.addTitle', { job: jobTitle })}
          </DialogTitle>
          <DialogDescription>
            {editing
              ? t('providerSettings.jobs.dialog.editLede')
              : t('providerSettings.jobs.dialog.addLede')}
          </DialogDescription>
        </DialogHeader>

        <div className="flex flex-col gap-3">
          <p className={label} id="member-kind">
            {t('providerSettings.jobs.dialog.paidHow')}
          </p>
          <div role="radiogroup" aria-labelledby="member-kind" className="grid gap-2 sm:grid-cols-2">
            {KINDS.map((kind) => {
              const chosen = draft.billing === kind
              return (
                <button
                  key={kind}
                  type="button"
                  role="radio"
                  aria-checked={chosen}
                  onClick={() => setKind(kind)}
                  className={cn(
                    'focus-visible:ring-ring cursor-pointer rounded-lg border p-3 text-left transition-colors focus-visible:ring-2 focus-visible:outline-none',
                    chosen
                      ? 'border-emerald-500 bg-emerald-500/10'
                      : 'hover:bg-accent/50 border-input'
                  )}
                >
                  <span className="flex items-center gap-2 text-sm font-medium">
                    <span
                      className={cn(
                        'size-3 rounded-full',
                        kind === 'subscription'
                          ? 'bg-emerald-500'
                          : 'border-foreground/60 border-2 bg-transparent'
                      )}
                    />
                    {t(`providerSettings.jobs.kind.${kind}`)}
                  </span>
                  <span className="text-muted-foreground mt-1 block text-xs">
                    {t(`providerSettings.jobs.kindHelp.${kind}`)}
                  </span>
                </button>
              )
            })}
          </div>

          <ProviderSlotFields
            slot={slot}
            draft={draft}
            setDraft={setDraft}
            apiKeyPlaceholder={
              preview
                ? t('providerSettings.apiKeyKeepPlaceholder', { preview })
                : t('providerSettings.server.keyRequiredPlaceholder')
            }
          />

          <label className={label} htmlFor="member-limit">
            {t('providerSettings.jobs.dialog.limit')}
          </label>
          <Input
            id="member-limit"
            type="number"
            min={1}
            max={1000}
            className="w-28"
            value={draft.limit}
            onChange={(e) => setDraft((d) => ({ ...d, limit: e.target.value }))}
          />
          <p className="text-muted-foreground text-xs">
            {t('providerSettings.jobs.dialog.limitHelp')}
          </p>

          {draft.billing === 'subscription' && (
            <>
              <p className={label} id="member-wait">
                {t('providerSettings.jobs.dialog.waitQuestion')}
              </p>
              <div role="radiogroup" aria-labelledby="member-wait" className="flex flex-wrap gap-2">
                {WAIT_CHOICES.map((seconds) => {
                  const chosen = !customWait && Number(draft.waitBudget || '0') === seconds
                  return (
                    <WaitChip
                      key={seconds}
                      chosen={chosen}
                      onClick={() => {
                        setCustomWait(false)
                        setDraft((d) => ({ ...d, waitBudget: String(seconds) }))
                      }}
                    >
                      {seconds === 0
                        ? t('providerSettings.jobs.dialog.waitNone')
                        : t('providerSettings.jobs.dialog.waitMinutes', { count: seconds / 60 })}
                    </WaitChip>
                  )
                })}
                <WaitChip chosen={customWait} onClick={() => setCustomWait(true)}>
                  {t('providerSettings.jobs.dialog.waitOther')}
                </WaitChip>
                {customWait && (
                  <span className="inline-flex items-center gap-2 text-sm">
                    <Input
                      type="number"
                      min={0}
                      max={86400}
                      className="h-8 w-24"
                      aria-label={t('providerSettings.jobs.dialog.waitSeconds')}
                      value={draft.waitBudget}
                      onChange={(e) => setDraft((d) => ({ ...d, waitBudget: e.target.value }))}
                    />
                    {t('providerSettings.jobs.dialog.waitSeconds')}
                  </span>
                )}
              </div>
              <p className="text-muted-foreground text-xs">
                {t('providerSettings.jobs.dialog.waitHelp')}
              </p>
            </>
          )}

          {behind && (
            <label className="bg-muted/40 flex items-start gap-2 rounded-lg border p-3 text-sm">
              <Checkbox
                className="mt-0.5"
                checked={keepDefault}
                onCheckedChange={(v) => setKeepDefault(v === true)}
              />
              <span>
                {t('providerSettings.jobs.dialog.keepDefault', {
                  model: behind.model,
                  host: hostOf(behind.base_url)
                })}
                <span className="text-muted-foreground block text-xs">
                  {t('providerSettings.jobs.dialog.keepDefaultHelp', { limit: behind.limit })}
                </span>
              </span>
            </label>
          )}

          {sameKind.length > 1 && editing && (
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <span className="text-muted-foreground">
                {t('providerSettings.jobs.dialog.place', {
                  place: place + 1,
                  total: sameKind.length,
                  kind: t(`providerSettings.jobs.kindPlural.${editing.billing}`)
                })}
              </span>
              <Button
                size="sm"
                variant="outline"
                disabled={saving || place === 0}
                onClick={() => onMove(editing.name, -1)}
              >
                <ArrowUpIcon className="size-4" />
                {t('providerSettings.jobs.moveEarlier')}
              </Button>
              <Button
                size="sm"
                variant="outline"
                disabled={saving || place === sameKind.length - 1}
                onClick={() => onMove(editing.name, 1)}
              >
                <ArrowDownIcon className="size-4" />
                {t('providerSettings.jobs.moveLater')}
              </Button>
            </div>
          )}

          <button
            type="button"
            aria-expanded={showMore}
            onClick={() => setShowMore((v) => !v)}
            className="text-muted-foreground hover:text-foreground flex cursor-pointer items-center gap-1 self-start text-sm"
          >
            <ChevronDownIcon
              className={cn('size-4 transition-transform', showMore && 'rotate-180')}
            />
            {t('providerSettings.jobs.dialog.more')}
          </button>
          {showMore && (
            <div className="flex flex-col gap-3 border-l pl-4">
              <label className={label} htmlFor="member-name">
                {t('providerSettings.jobs.dialog.name')}
              </label>
              <Input
                id="member-name"
                value={editing ? editing.name : draft.name}
                onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
                placeholder={suggested}
                readOnly={!!editing}
                className={editing ? 'opacity-70' : ''}
                autoComplete="off"
              />
              <label className={label} htmlFor="member-timeout">
                {t('providerSettings.jobs.dialog.timeout')}
              </label>
              <Input
                id="member-timeout"
                type="number"
                min={1}
                max={7200}
                className="w-40"
                value={draft.timeout}
                placeholder={t('providerSettings.jobs.dialog.timeoutPlaceholder')}
                onChange={(e) => setDraft((d) => ({ ...d, timeout: e.target.value }))}
              />
              <label className="flex items-start gap-2 text-sm">
                <Checkbox
                  className="mt-0.5"
                  checked={draft.bulkOnly}
                  onCheckedChange={(v) => setDraft((d) => ({ ...d, bulkOnly: v === true }))}
                />
                <span>
                  {t('providerSettings.jobs.dialog.bulkOnly')}
                  <span className="text-muted-foreground block text-xs">
                    {t('providerSettings.jobs.dialog.bulkOnlyHelp')}
                  </span>
                </span>
              </label>
              <label className="flex items-start gap-2 text-sm">
                <Checkbox
                  className="mt-0.5"
                  checked={draft.stream}
                  onCheckedChange={(v) => setDraft((d) => ({ ...d, stream: v === true }))}
                />
                <span>
                  {t('providerSettings.jobs.dialog.stream')}
                  <span className="text-muted-foreground block text-xs">
                    {t('providerSettings.jobs.dialog.streamHelp')}
                  </span>
                </span>
              </label>
            </div>
          )}

          {(testing || test) && (
            <p className="flex items-start gap-2 text-sm" role="status">
              {testing ? (
                <>
                  <Loader2Icon className="mt-0.5 size-4 shrink-0 animate-spin" />
                  {t('providerSettings.server.testing')}
                </>
              ) : test?.ok ? (
                <>
                  <CheckCircle2Icon className="mt-0.5 size-4 shrink-0 text-emerald-500" />
                  {t('providerSettings.server.testPassed', {
                    seconds: ((test.latency_ms ?? 0) / 1000).toFixed(1)
                  })}
                </>
              ) : (
                <>
                  <XCircleIcon className="mt-0.5 size-4 shrink-0 text-red-500" />
                  <span>
                    {t(`providerSettings.server.testOutcome.${test!.outcome}`, {
                      status: test!.status_code
                    })}
                    {test!.message && (
                      <span className="text-muted-foreground block text-xs break-all">
                        {test!.message}
                      </span>
                    )}
                  </span>
                </>
              )}
            </p>
          )}
        </div>

        <DialogFooter className="gap-2 sm:justify-between">
          <div className="flex gap-2">
            {editing &&
              (confirmingRemove ? (
                <Button
                  variant="destructive"
                  disabled={saving}
                  onClick={() => onRemove(editing.name)}
                >
                  {t('providerSettings.jobs.dialog.removeConfirm')}
                </Button>
              ) : (
                <Button variant="ghost" disabled={saving} onClick={() => setConfirmingRemove(true)}>
                  {t('providerSettings.jobs.dialog.remove')}
                </Button>
              ))}
            {canTest && (
              <Button variant="outline" disabled={saving || testing} onClick={handleTest}>
                {t('providerSettings.jobs.dialog.test')}
              </Button>
            )}
          </div>
          <div className="flex gap-2">
            <Button variant="outline" onClick={onClose} disabled={saving}>
              {t('common.cancel')}
            </Button>
            <Button onClick={handleSave} disabled={saving}>
              {editing
                ? t('providerSettings.jobs.dialog.save')
                : t('providerSettings.jobs.dialog.add')}
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

/** Enough of a member to tell whether the job's current provider is the same one. */
function memberShape(draft: MemberDraft, name: string): PoolMemberInput {
  return {
    name,
    billing: draft.billing,
    base_url: draft.baseUrl.trim(),
    model: draft.model.trim(),
    limit: 1,
    enabled: true,
    bulk_only: false,
    stream: false,
    wait_budget: 0,
    timeout: null,
    reasoning_effort: null
  }
}

function WaitChip({
  chosen,
  onClick,
  children
}: {
  chosen: boolean
  onClick: () => void
  children: React.ReactNode
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={chosen}
      onClick={onClick}
      className={cn(
        'focus-visible:ring-ring h-8 cursor-pointer rounded-full border px-3 text-sm transition-colors focus-visible:ring-2 focus-visible:outline-none',
        chosen ? 'border-emerald-500 bg-emerald-500/10' : 'border-input hover:bg-accent/50'
      )}
    >
      {children}
    </button>
  )
}
