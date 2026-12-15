import { useCallback, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'

import Button from '@/components/ui/Button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/Dialog'
import {
  clearServerProvider,
  type ProviderSlotInput,
  type ProviderSlotKey,
  type ServerProviderSlot,
  type ServerProviderView
} from '@/api/lightrag'
import { errorMessage } from '@/lib/utils'
import { getPreset, presetForBaseUrl } from '@/features/providerPresets'
import ProviderSlotFields, { type SlotDraft } from '@/features/ProviderSlotFields'
import ServerProviderReviewDialog from '@/features/ServerProviderReviewDialog'
import { knownKeyPreview, sameBaseUrl } from '@/features/serverProviderKeys'

/** Fields start on what's in use, so changing a model is one edit. */
function draftFromServerSlot(slot: ServerProviderSlot): SlotDraft {
  const preset = slot.preset_id ? getPreset(slot.preset_id) : presetForBaseUrl(slot.effective.host)
  return {
    presetId: preset.id,
    baseUrl: slot.effective.host ?? preset.baseUrl,
    model: slot.effective.model ?? '',
    apiKey: '',
    reasoning: slot.effective.reasoning_effort ?? ''
  }
}

interface DefaultProviderDialogProps {
  slotKey: ProviderSlotKey
  jobTitle: string
  view: ServerProviderView
  onClose: () => void
  onChanged: (next: ServerProviderView) => void
}

/** Change a job's default provider, or hand it back to the server's .env. */
export default function DefaultProviderDialog({
  slotKey,
  jobTitle,
  view,
  onClose,
  onChanged
}: DefaultProviderDialogProps) {
  const { t } = useTranslation()
  const slot = view[slotKey]
  const [draft, setDraft] = useState<SlotDraft>(() => draftFromServerSlot(slot))
  const [pending, setPending] = useState<ProviderSlotInput | null>(null)
  const [confirmingReturn, setConfirmingReturn] = useState(false)
  const [returning, setReturning] = useState(false)

  const baseUrl = draft.baseUrl.trim()
  const preview = knownKeyPreview(view, slotKey, baseUrl)
  const fromWebui = slot.effective.source === 'webui'
  const unchanged =
    !draft.apiKey &&
    sameBaseUrl(baseUrl, slot.effective.host) &&
    draft.model.trim() === (slot.effective.model ?? '') &&
    draft.reasoning === (slot.effective.reasoning_effort ?? '')

  const handleReview = useCallback(() => {
    if (!baseUrl) {
      toast.error(t('providerSettings.errors.baseUrlRequired'))
      return
    }
    if (!draft.model.trim()) {
      toast.error(t('providerSettings.errors.modelRequired'))
      return
    }
    if (!draft.apiKey && !preview) {
      toast.error(t('providerSettings.server.keyRequiredForNewProvider'))
      return
    }
    setPending({
      base_url: baseUrl,
      model: draft.model.trim(),
      preset_id: draft.presetId,
      reasoning_effort: draft.reasoning, // '' => provider default
      ...(draft.apiKey ? { api_key: draft.apiKey } : {})
    })
  }, [baseUrl, draft, preview, t])

  const handleReturnToEnv = useCallback(async () => {
    setReturning(true)
    try {
      const next = await clearServerProvider(slotKey)
      toast.success(
        next.resumed
          ? t('providerSettings.server.returnedResumed', { count: next.resumed })
          : t('providerSettings.server.returned')
      )
      onChanged(next)
      onClose()
    } catch (err) {
      toast.error(errorMessage(err))
    } finally {
      setReturning(false)
    }
  }, [slotKey, onChanged, onClose, t])

  // The form steps aside for the review; what was typed is kept.
  if (pending) {
    return (
      <ServerProviderReviewDialog
        slotKey={slotKey}
        input={pending}
        view={view}
        onClose={() => setPending(null)}
        onApplied={(next) => {
          onChanged(next)
          onClose()
        }}
      />
    )
  }

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        className="max-h-[92vh] overflow-y-auto sm:max-w-xl"
        onCloseAutoFocus={(e) => e.preventDefault()}
      >
        <DialogHeader>
          <DialogTitle>
            {t('providerSettings.jobs.defaultDialog.title', { job: jobTitle })}
          </DialogTitle>
          <DialogDescription>
            {t('providerSettings.jobs.defaultDialog.lede')}{' '}
            {fromWebui
              ? t('providerSettings.server.envLine', {
                host: slot.env.host || '—',
                model: slot.env.model || '—'
              })
              : t('providerSettings.jobs.defaultDialog.fromEnv')}
          </DialogDescription>
        </DialogHeader>

        <div className="flex flex-col gap-3">
          <ProviderSlotFields
            slot={slotKey}
            draft={draft}
            setDraft={setDraft}
            apiKeyPlaceholder={
              preview
                ? t('providerSettings.apiKeyKeepPlaceholder', { preview })
                : t('providerSettings.server.keyRequiredPlaceholder')
            }
          />
        </div>

        <DialogFooter className="gap-2 sm:justify-between">
          <div>
            {fromWebui &&
              (confirmingReturn ? (
                <Button variant="destructive" disabled={returning} onClick={handleReturnToEnv}>
                  {t('providerSettings.jobs.defaultDialog.returnConfirm')}
                </Button>
              ) : (
                <Button variant="ghost" onClick={() => setConfirmingReturn(true)}>
                  {t('providerSettings.server.returnToEnv')}
                </Button>
              ))}
          </div>
          <div className="flex gap-2">
            <Button variant="outline" onClick={onClose} disabled={returning}>
              {t('common.cancel')}
            </Button>
            <Button onClick={handleReview} disabled={unchanged || returning}>
              {t('providerSettings.server.review')}
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
