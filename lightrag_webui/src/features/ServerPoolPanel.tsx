import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'
import {
  AlertTriangleIcon,
  ArrowDownIcon,
  ArrowUpIcon,
  PencilIcon,
  PlusIcon,
  Trash2Icon
} from 'lucide-react'

import { Alert, AlertDescription } from '@/components/ui/Alert'
import Badge from '@/components/ui/Badge'
import Button from '@/components/ui/Button'
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent
} from '@/components/ui/Card'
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
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue
} from '@/components/ui/Select'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow
} from '@/components/ui/Table'
import {
  deleteServerPool,
  getServerPools,
  setServerPool,
  switchServerPool,
  updateServerPoolMember,
  type PoolBilling,
  type PoolMemberView,
  type ProviderSlotKey,
  type ServerPoolsView,
  type ServerProviderView,
  type SlotPoolView
} from '@/api/lightrag'
import { errorMessage } from '@/lib/utils'
import { PROVIDER_SLOT_META, presetForBaseUrl } from '@/features/providerPresets'
import ProviderSlotFields from '@/features/ProviderSlotFields'
import {
  NEW_MEMBER,
  draftFromMember,
  inputFromMember,
  memberFromDraft,
  memberState,
  moveMember,
  orderedMembers,
  poolKeyPreview,
  type MemberDraft,
  type MemberState
} from '@/features/serverPools'

const REFRESH_MS = 5000

const STATE_DOT: Record<MemberState, string> = {
  ready: 'bg-emerald-500',
  busy: 'bg-sky-500',
  resting: 'bg-amber-500',
  noKey: 'bg-red-500',
  off: 'bg-zinc-400',
  idle: 'bg-zinc-400'
}

const waitLabel = (seconds: number, t: (k: string, o?: any) => string): string => {
  if (seconds <= 0) return t('providerSettings.pool.waitNever')
  return seconds % 60 === 0
    ? t('providerSettings.pool.waitMinutes', { count: seconds / 60 })
    : t('providerSettings.pool.waitSeconds', { count: seconds })
}

interface MemberDialogProps {
  slot: ProviderSlotKey
  pools: ServerPoolsView
  server: ServerProviderView | null
  /** The member being edited, or null to add one. */
  editing: PoolMemberView | null
  saving: boolean
  onClose: () => void
  onSave: (draft: MemberDraft) => void
}

function MemberDialog({ slot, pools, server, editing, saving, onClose, onSave }: MemberDialogProps) {
  const { t } = useTranslation()
  const [draft, setDraft] = useState<MemberDraft>(() =>
    editing ? draftFromMember(editing, presetForBaseUrl(editing.base_url).id) : NEW_MEMBER
  )
  const preview = poolKeyPreview(pools, server, slot, draft.name.trim(), draft.baseUrl.trim())
  const field = 'flex flex-col gap-1.5'

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        className="max-h-[90vh] overflow-y-auto sm:max-w-xl"
        onCloseAutoFocus={(e) => e.preventDefault()}
      >
        <DialogHeader>
          <DialogTitle>
            {editing
              ? t('providerSettings.pool.editTitle', { name: editing.name })
              : t('providerSettings.pool.addTitle')}
          </DialogTitle>
          <DialogDescription>{t('providerSettings.pool.memberDescription')}</DialogDescription>
        </DialogHeader>

        <div className="flex flex-col gap-3">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className={field}>
              <label className="text-sm font-medium">{t('providerSettings.pool.name')}</label>
              <Input
                value={draft.name}
                onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
                placeholder={t('providerSettings.pool.namePlaceholder')}
                readOnly={!!editing}
                className={editing ? 'opacity-70' : ''}
                autoComplete="off"
              />
            </div>
            <div className={field}>
              <label className="text-sm font-medium">{t('providerSettings.pool.billing')}</label>
              <Select
                value={draft.billing}
                onValueChange={(v) => setDraft((d) => ({ ...d, billing: v as PoolBilling }))}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="subscription">
                    {t('providerSettings.pool.kind.subscription')}
                  </SelectItem>
                  <SelectItem value="payg">{t('providerSettings.pool.kind.payg')}</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>
          <p className="text-xs text-muted-foreground">
            {t(`providerSettings.pool.kindHelp.${draft.billing}`)}
          </p>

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

          <div className="grid items-end gap-3 sm:grid-cols-3">
            <div className={field}>
              <label className="text-sm font-medium">{t('providerSettings.pool.limit')}</label>
              <Input
                type="number"
                min={1}
                max={1000}
                value={draft.limit}
                onChange={(e) => setDraft((d) => ({ ...d, limit: e.target.value }))}
              />
            </div>
            <div className={field}>
              <label className="text-sm font-medium">{t('providerSettings.pool.wait')}</label>
              <Input
                type="number"
                min={0}
                max={86400}
                value={draft.waitBudget}
                onChange={(e) => setDraft((d) => ({ ...d, waitBudget: e.target.value }))}
              />
            </div>
            <div className={field}>
              <label className="text-sm font-medium">{t('providerSettings.pool.timeout')}</label>
              <Input
                type="number"
                min={1}
                max={7200}
                value={draft.timeout}
                placeholder={t('providerSettings.pool.timeoutPlaceholder')}
                onChange={(e) => setDraft((d) => ({ ...d, timeout: e.target.value }))}
              />
            </div>
          </div>
          <p className="text-xs text-muted-foreground">{t('providerSettings.pool.limitsHelp')}</p>

          <label className="flex items-start gap-2 text-sm">
            <Checkbox
              className="mt-0.5"
              checked={draft.bulkOnly}
              onCheckedChange={(v) => setDraft((d) => ({ ...d, bulkOnly: v === true }))}
            />
            <span>
              {t('providerSettings.pool.bulkOnly')}
              <span className="block text-xs text-muted-foreground">
                {t('providerSettings.pool.bulkOnlyHelp')}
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
              {t('providerSettings.pool.stream')}
              <span className="block text-xs text-muted-foreground">
                {t('providerSettings.pool.streamHelp')}
              </span>
            </span>
          </label>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={saving}>
            {t('common.cancel')}
          </Button>
          <Button onClick={() => onSave(draft)} disabled={saving}>
            {editing ? t('providerSettings.pool.saveMember') : t('providerSettings.pool.addMember')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

interface ServerPoolPanelProps {
  /** The server default view, used to know which keys the server already has. */
  server: ServerProviderView | null
  readOnly: boolean
}

type Confirming = { kind: 'removeMember'; name: string } | { kind: 'removePool' } | null

/** Admin-only: several providers shared by every workspace without its own. */
export default function ServerPoolPanel({ server, readOnly }: ServerPoolPanelProps) {
  const { t } = useTranslation()
  const [pools, setPools] = useState<ServerPoolsView | null>(null)
  const [slot, setSlot] = useState<ProviderSlotKey>('extraction')
  const [busy, setBusy] = useState(false)
  const [dialog, setDialog] = useState<{ editing: PoolMemberView | null } | null>(null)
  const [confirming, setConfirming] = useState<Confirming>(null)
  // A refresh must not overwrite the answer to a change that is on its way.
  const busyRef = useRef(false)
  useEffect(() => {
    busyRef.current = busy
  }, [busy])

  useEffect(() => {
    let cancelled = false
    getServerPools()
      .then((next) => {
        if (!cancelled) setPools(next)
      })
      .catch((err) => {
        toast.error(errorMessage(err) || t('providerSettings.errors.loadFailed'))
      })
    return () => {
      cancelled = true
    }
  }, [t])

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

  /** Send one change; show its result or its error. */
  const apply = useCallback(
    async (change: () => Promise<ServerPoolsView>, done: string): Promise<boolean> => {
      setBusy(true)
      try {
        const next = await change()
        setPools(next)
        toast.success(
          next.resumed ? `${done} ${t('providerSettings.pool.resumed', { count: next.resumed })}` : done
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

  if (!pools) {
    return <p className="text-sm text-muted-foreground">{t('providerSettings.loading')}</p>
  }

  const pool: SlotPoolView = pools.pools[slot]
  const members = orderedMembers(pool)
  const locked = readOnly || !pools.available || busy
  const slotTitle = t(
    `providerSettings.${PROVIDER_SLOT_META.find((m) => m.key === slot)!.titleKey}`
  )

  const replaceMembers = (next: PoolMemberView[], done: string) =>
    apply(
      () => setServerPool(slot, { enabled: pool.enabled, members: next.map(inputFromMember) }),
      done
    )

  const handleSaveMember = async (draft: MemberDraft) => {
    const editing = dialog?.editing ?? null
    const others = pool.members.filter((m) => m.name !== editing?.name)
    const preview = poolKeyPreview(pools, server, slot, draft.name.trim(), draft.baseUrl.trim())
    const result = memberFromDraft(
      draft,
      editing ? editing.enabled : true,
      others.map((m) => m.name),
      !!preview
    )
    if ('error' in result) {
      toast.error(t(`providerSettings.pool.errors.${result.error}`))
      return
    }
    const next = editing
      ? pool.members.map((m) => (m.name === editing.name ? result.member : inputFromMember(m)))
      : [...pool.members.map(inputFromMember), result.member]
    const saved = await apply(
      () => setServerPool(slot, { enabled: pool.enabled, members: next }),
      editing
        ? t('providerSettings.pool.memberSaved', { name: result.member.name })
        : t('providerSettings.pool.memberAdded', { name: result.member.name })
    )
    if (saved) setDialog(null)
  }

  const handleConfirmed = async () => {
    if (!confirming) return
    const done =
      confirming.kind === 'removePool'
        ? await apply(() => deleteServerPool(slot), t('providerSettings.pool.poolRemoved'))
        : await replaceMembers(
          pool.members.filter((m) => m.name !== confirming.name),
          t('providerSettings.pool.memberRemoved', { name: confirming.name })
        )
    if (done) setConfirming(null)
  }

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex min-w-0 flex-1 flex-col gap-1.5">
            <CardTitle>{t('providerSettings.pool.title')}</CardTitle>
            <CardDescription>{t('providerSettings.pool.description')}</CardDescription>
          </div>
          <div className="w-44 shrink-0">
            <Select value={slot} onValueChange={(v) => setSlot(v as ProviderSlotKey)}>
              <SelectTrigger aria-label={t('providerSettings.pool.job')}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {PROVIDER_SLOT_META.map((meta) => (
                  <SelectItem key={meta.key} value={meta.key}>
                    {t(`providerSettings.${meta.titleKey}`)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {!pools.available && (
          <Alert>
            <AlertTriangleIcon className="size-4" />
            <AlertDescription>
              {t('providerSettings.pool.unavailable', { reason: pools.reason })}
            </AlertDescription>
          </Alert>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="inline-flex items-center gap-2 text-sm font-medium">
            <span
              className={'size-2 rounded-full ' + (pool.running ? 'bg-emerald-500' : 'bg-zinc-400')}
            />
            {pool.running
              ? t('providerSettings.pool.running', { slot: slotTitle })
              : pool.members.length
                ? t('providerSettings.pool.off', { slot: slotTitle })
                : t('providerSettings.pool.none', { slot: slotTitle })}
            {pool.running && !!pool.live?.waiting && (
              <span className="font-normal text-muted-foreground">
                {t('providerSettings.pool.waiting', { count: pool.live.waiting })}
              </span>
            )}
          </span>
          <div className="flex flex-wrap gap-2">
            {pool.members.length > 0 && (
              <Button
                size="sm"
                variant={pool.enabled ? 'outline' : 'default'}
                disabled={locked}
                onClick={() =>
                  apply(
                    () => switchServerPool(slot, !pool.enabled),
                    pool.enabled
                      ? t('providerSettings.pool.switchedOff')
                      : t('providerSettings.pool.switchedOn')
                  )
                }
              >
                {pool.enabled
                  ? t('providerSettings.pool.switchOff')
                  : t('providerSettings.pool.switchOn')}
              </Button>
            )}
            <Button
              size="sm"
              variant="outline"
              disabled={locked}
              onClick={() => setDialog({ editing: null })}
            >
              <PlusIcon className="size-4" />
              {t('providerSettings.pool.add')}
            </Button>
          </div>
        </div>

        {members.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t('providerSettings.pool.empty')}</p>
        ) : (
          <div className="overflow-x-auto rounded-md border">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="w-24">{t('providerSettings.pool.columns.order')}</TableHead>
                  <TableHead className="min-w-56">
                    {t('providerSettings.pool.columns.provider')}
                  </TableHead>
                  <TableHead className="text-right whitespace-nowrap">
                    {t('providerSettings.pool.columns.limit')}
                  </TableHead>
                  <TableHead className="whitespace-nowrap">
                    {t('providerSettings.pool.columns.wait')}
                  </TableHead>
                  <TableHead>{t('providerSettings.pool.columns.state')}</TableHead>
                  <TableHead className="text-center">
                    {t('providerSettings.pool.columns.active')}
                  </TableHead>
                  <TableHead className="w-24" />
                </TableRow>
              </TableHeader>
              <TableBody>
                {members.map((member, index) => {
                  const state = memberState(pool, member)
                  const live = pool.live?.members.find((m) => m.name === member.name)
                  const sameKind = members.filter((m) => m.billing === member.billing)
                  const place = sameKind.indexOf(member)
                  return (
                    <TableRow key={member.name} className={member.enabled ? '' : 'opacity-60'}>
                      <TableCell>
                        <div className="flex items-center gap-1">
                          <span className="w-4 text-sm tabular-nums text-muted-foreground">
                            {index + 1}
                          </span>
                          <Button
                            size="icon"
                            variant="ghost"
                            disabled={locked || place === 0}
                            tooltip={t('providerSettings.pool.moveEarlier')}
                            aria-label={t('providerSettings.pool.moveEarlier')}
                            onClick={() =>
                              replaceMembers(
                                moveMember(pool.members, member.name, -1),
                                t('providerSettings.pool.orderSaved')
                              )
                            }
                          >
                            <ArrowUpIcon className="size-4" />
                          </Button>
                          <Button
                            size="icon"
                            variant="ghost"
                            disabled={locked || place === sameKind.length - 1}
                            tooltip={t('providerSettings.pool.moveLater')}
                            aria-label={t('providerSettings.pool.moveLater')}
                            onClick={() =>
                              replaceMembers(
                                moveMember(pool.members, member.name, 1),
                                t('providerSettings.pool.orderSaved')
                              )
                            }
                          >
                            <ArrowDownIcon className="size-4" />
                          </Button>
                        </div>
                      </TableCell>
                      <TableCell>
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-medium">{member.name}</span>
                          <Badge variant={member.billing === 'subscription' ? 'default' : 'secondary'}>
                            {t(`providerSettings.pool.kind.${member.billing}`)}
                          </Badge>
                          {member.bulk_only && (
                            <Badge variant="outline">{t('providerSettings.pool.bulkOnlyBadge')}</Badge>
                          )}
                          {member.stream && (
                            <Badge variant="outline">{t('providerSettings.pool.streamBadge')}</Badge>
                          )}
                        </div>
                        <p className="mt-1 text-xs break-all text-muted-foreground">
                          {member.model} · {member.base_url}
                        </p>
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{member.limit}</TableCell>
                      <TableCell className="whitespace-nowrap">
                        {member.billing === 'subscription'
                          ? waitLabel(member.wait_budget, t)
                          : '—'}
                      </TableCell>
                      <TableCell>
                        <span className="inline-flex items-center gap-2 whitespace-nowrap">
                          <span className={'size-2 rounded-full ' + STATE_DOT[state]} />
                          {t(`providerSettings.pool.state.${state}`, {
                            inFlight: live?.in_flight ?? 0,
                            limit: live?.limit ?? member.limit,
                            seconds: Math.ceil(live?.resting_seconds ?? 0)
                          })}
                        </span>
                        {state === 'resting' && live?.resting_for && (
                          <p className="mt-1 text-xs text-muted-foreground">
                            {t(`providerSettings.pool.rest.${live.resting_for}`)}
                          </p>
                        )}
                        {live && pool.running && (
                          <p className="mt-1 text-xs whitespace-nowrap text-muted-foreground">
                            {t('providerSettings.pool.counts', {
                              answered: live.answered,
                              rejected: live.rejected + live.failed
                            })}
                          </p>
                        )}
                      </TableCell>
                      <TableCell className="text-center">
                        <Checkbox
                          checked={member.enabled}
                          disabled={locked}
                          aria-label={t('providerSettings.pool.activeLabel', { name: member.name })}
                          onCheckedChange={(v) =>
                            apply(
                              () => updateServerPoolMember(slot, member.name, { enabled: v === true }),
                              v === true
                                ? t('providerSettings.pool.memberOn', { name: member.name })
                                : t('providerSettings.pool.memberOff', { name: member.name })
                            )
                          }
                        />
                      </TableCell>
                      <TableCell>
                        <div className="flex justify-end gap-1">
                          <Button
                            size="icon"
                            variant="ghost"
                            disabled={locked}
                            tooltip={t('providerSettings.pool.edit')}
                            aria-label={t('providerSettings.pool.edit')}
                            onClick={() => setDialog({ editing: member })}
                          >
                            <PencilIcon className="size-4" />
                          </Button>
                          <Button
                            size="icon"
                            variant="ghost"
                            disabled={locked}
                            tooltip={t('providerSettings.pool.remove')}
                            aria-label={t('providerSettings.pool.remove')}
                            onClick={() => setConfirming({ kind: 'removeMember', name: member.name })}
                          >
                            <Trash2Icon className="size-4" />
                          </Button>
                        </div>
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </div>
        )}

        {pool.members.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-muted-foreground">{t('providerSettings.pool.orderHelp')}</p>
            <button
              type="button"
              className="cursor-pointer text-xs text-muted-foreground underline underline-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
              disabled={locked}
              onClick={() => setConfirming({ kind: 'removePool' })}
            >
              {t('providerSettings.pool.removePool')}
            </button>
          </div>
        )}

        {dialog && (
          <MemberDialog
            slot={slot}
            pools={pools}
            server={server}
            editing={dialog.editing}
            saving={busy}
            onClose={() => setDialog(null)}
            onSave={handleSaveMember}
          />
        )}

        <Dialog open={!!confirming} onOpenChange={(open) => !open && setConfirming(null)}>
          <DialogContent onCloseAutoFocus={(e) => e.preventDefault()}>
            <DialogHeader>
              <DialogTitle>
                {confirming?.kind === 'removePool'
                  ? t('providerSettings.pool.removePoolTitle', { slot: slotTitle })
                  : t('providerSettings.pool.removeMemberTitle', {
                    name: confirming?.kind === 'removeMember' ? confirming.name : ''
                  })}
              </DialogTitle>
              <DialogDescription>
                {confirming?.kind === 'removePool'
                  ? t('providerSettings.pool.removePoolDescription')
                  : t('providerSettings.pool.removeMemberDescription')}
              </DialogDescription>
            </DialogHeader>
            <DialogFooter>
              <Button variant="outline" onClick={() => setConfirming(null)} disabled={busy}>
                {t('common.cancel')}
              </Button>
              <Button variant="destructive" onClick={handleConfirmed} disabled={busy}>
                {t('providerSettings.pool.remove')}
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </CardContent>
    </Card>
  )
}
