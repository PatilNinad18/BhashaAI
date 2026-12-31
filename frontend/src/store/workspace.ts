import { createStore } from 'zustand/vanilla'
import { ApiError, errorDetail, type ApiClient } from '../api/client'
import { isActive, type ApiErrorDetail, type Capabilities, type Health, type JobView, type Mode, type Models } from '../api/types'

export type Theme = 'light' | 'dark' | 'system'
export type Connection = 'checking' | 'online' | 'offline'

export interface WorkspaceState {
  source: string
  mode: Mode
  optIn: boolean
  theme: Theme
  connection: Connection
  connectionError: ApiErrorDetail | null
  capabilities: Capabilities | null
  health: Health | null
  models: Models | null
  job: JobView | null
  submitting: boolean
  submissionUncertain: boolean
  cancelling: boolean
  lostJob: boolean
  jobError: ApiErrorDetail | null
  pollError: ApiErrorDetail | null
  baseUrl: string
  docsUrl: string | null
  mount: () => () => void
  refreshConnection: () => Promise<void>
  setSource: (source: string) => void
  setMode: (mode: Mode) => void
  setOptIn: (value: boolean) => void
  setTheme: (theme: Theme) => void
  submit: () => Promise<void>
  cancel: () => Promise<void>
  retryStatus: () => void
}

export const charCount = (source: string) => Array.from(source).length
export const isBusy = (state: WorkspaceState) => state.submitting || state.cancelling || (isActive(state.job) && !state.lostJob)
export function inputError(source: string, limit: number): string | null {
  if (charCount(source) > limit) return `The source exceeds the ${limit.toLocaleString('en-US')}-character limit.`
  if (source && !source.trim()) return 'Enter English text before generating.'
  if (Array.from(source).some(ch => (ch.charCodeAt(0) < 32 && !['\t', '\n', '\r'].includes(ch)) || /\p{Surrogate}/u.test(ch))) {
    return 'The source contains unsupported characters.'
  }
  return null
}

export function canSubmit(state: WorkspaceState): boolean {
  return state.connection === 'online' && !!state.capabilities?.modes[state.mode]?.available && !isBusy(state) && !state.submissionUncertain &&
    !!state.source.trim() && !inputError(state.source, state.capabilities.max_source_chars) && (state.mode === 'translate' || state.optIn)
}

export function createWorkspaceStore(api: ApiClient, pollMs = 2000) {
  return createStore<WorkspaceState>((set, get) => {
    let mounted = false
    let generation = 0
    let pollTimer: ReturnType<typeof setTimeout> | undefined
    let pollController: AbortController | undefined
    let refreshController: AbortController | undefined
    let submitController: AbortController | undefined
    let cancelController: AbortController | undefined

    function stopPolling() {
      clearTimeout(pollTimer)
      pollTimer = undefined
      pollController?.abort()
      pollController = undefined
    }

    function accepts(id: string, revision: number) {
      const state = get()
      return mounted && revision === generation && state.job?.job_id === id && !state.lostJob
    }

    function mergeJob(next: JobView) {
      const previous = get().job
      if (previous && (next.job_id !== previous.job_id || next.source_en !== previous.source_en || next.mode !== previous.mode)) throw new ApiError('invalid_response')
      if (previous?.state === 'running' && next.state === 'queued') throw new ApiError('invalid_response')
      const job = { ...next, translation: next.translation ?? previous?.translation ?? null, transformation: next.transformation ?? previous?.transformation ?? null }
      set({ job, pollError: null, lostJob: false, jobError: job.error ? errorDetail(new ApiError(job.error.code)) : null })
    }

    function schedule(id: string, revision: number) {
      if (!accepts(id, revision) || !isActive(get().job) || get().cancelling) return
      clearTimeout(pollTimer)
      pollTimer = setTimeout(() => { void poll(id, revision) }, pollMs)
    }

    function trackingError(error: unknown, id: string, revision: number) {
      if (!accepts(id, revision)) return
      const detail = errorDetail(error)
      if (detail.code === 'aborted') return
      if (detail.code === 'job_not_found' || (error instanceof ApiError && error.status === 404)) {
        set({ lostJob: true, pollError: null, jobError: errorDetail(new ApiError('job_not_found')) })
        stopPolling()
      } else {
        set({ pollError: detail })
        if (detail.code === 'offline') set({ connection: 'offline', connectionError: detail })
      }
    }

    async function poll(id: string, revision: number) {
      if (!accepts(id, revision) || !isActive(get().job) || get().cancelling) return
      const controller = new AbortController()
      pollController = controller
      try {
        const job = await api.job(id, controller.signal)
        if (pollController !== controller || !accepts(id, revision) || get().cancelling) return
        mergeJob(job)
        if (get().connection === 'offline') void get().refreshConnection()
      } catch (error) {
        if (pollController !== controller || !accepts(id, revision) || get().cancelling) return
        trackingError(error, id, revision)
      } finally {
        if (pollController === controller) { pollController = undefined; schedule(id, revision) }
      }
    }

    async function refreshConnection() {
      if (!mounted) return
      refreshController?.abort()
      const controller = new AbortController()
      refreshController = controller
      set({ connection: 'checking', connectionError: null })
      try {
        const [health, capabilities, models] = await Promise.all([
          api.health(controller.signal), api.capabilities(controller.signal), api.models(controller.signal),
        ])
        if (!mounted || refreshController !== controller) return
        const enabled = capabilities.modes[get().mode]?.available
        const reconciled = get().submissionUncertain && health.status === 'ok' && health.queued === 0 && health.running === 0
        set({ health, capabilities, models, connection: health.status === 'ok' ? 'online' : 'offline',
          connectionError: health.status === 'ok' ? null : errorDetail(new ApiError('unavailable')),
          ...(reconciled ? { submissionUncertain: false, jobError: null } : {}),
          optIn: enabled ? get().optIn : false })
      } catch (error) {
        if (!mounted || refreshController !== controller) return
        set({ connection: 'offline', connectionError: errorDetail(error) })
        controller.abort()
      } finally {
        if (refreshController === controller) refreshController = undefined
      }
    }

    function resetOutput() {
      stopPolling()
      generation += 1
      set({ job: null, lostJob: false, jobError: get().submissionUncertain ? get().jobError : null, pollError: null })
    }

    return {
      source: '', mode: 'translate', optIn: false, theme: 'system', connection: 'checking', connectionError: null,
      capabilities: null, health: null, models: null, job: null, submitting: false, submissionUncertain: false, cancelling: false,
      lostJob: false, jobError: null, pollError: null, baseUrl: api.baseUrl, docsUrl: api.docsUrl,
      mount: () => {
        mounted = true
        void refreshConnection()
        const job = get().job
        if (job && isActive(job) && !get().lostJob) schedule(job.job_id, generation)
        return () => {
          mounted = false
          generation += 1
          stopPolling()
          refreshController?.abort(); refreshController = undefined
          if (submitController) {
            submitController.abort()
            set({ submissionUncertain: true, jobError: { code: 'submission_uncertain', message: 'Submission was interrupted. Check that the backend queue is idle before retrying.' } })
          }
          submitController = undefined
          cancelController?.abort(); cancelController = undefined
          set({ submitting: false, cancelling: false })
        }
      },
      refreshConnection,
      setSource: source => {
        if (isBusy(get()) || source === get().source) return
        resetOutput()
        set({ source, optIn: false })
      },
      setMode: mode => {
        if (isBusy(get()) || mode === get().mode || mode !== 'translate' && (get().connection !== 'online' || !get().capabilities?.modes[mode].available)) return
        resetOutput()
        set({ mode, optIn: false })
      },
      setOptIn: value => { if (!isBusy(get()) && get().mode !== 'translate') set({ optIn: value }) },
      setTheme: theme => set({ theme }),
      submit: async () => {
        const state = get()
        if (!mounted || !canSubmit(state)) return
        const revision = ++generation
        stopPolling()
        const controller = new AbortController()
        submitController = controller
        set({ submitting: true, optIn: false, job: null, lostJob: false, jobError: null, pollError: null })
        try {
          const job = await api.submit(state.mode, { source_en: state.source, source_language: 'en', target_language: 'hi',
            experimental_opt_in: state.mode !== 'translate' && state.optIn }, controller.signal)
          if (!mounted || revision !== generation || submitController !== controller) return
          if (job.mode !== state.mode || job.source_en !== state.source) throw new ApiError('invalid_response')
          mergeJob(job)
          schedule(job.job_id, revision)
        } catch (error) {
          if (!mounted || revision !== generation || submitController !== controller) return
          const detail = errorDetail(error)
          if (['offline', 'request_timeout', 'invalid_response'].includes(detail.code)) {
            set({ submissionUncertain: true, jobError: { ...detail, message: `${detail.message} Submission status is uncertain; check that the backend queue is idle before retrying.` } })
            if (detail.code === 'offline') set({ connection: 'offline', connectionError: detail })
          } else {
            set({ jobError: detail })
          }
          if (detail.code === 'experimental_disabled') void refreshConnection()
        } finally {
          if (submitController === controller) { submitController = undefined; set({ submitting: false }) }
        }
      },
      cancel: async () => {
        const state = get()
        if (!mounted || !state.job || !isActive(state.job) || state.lostJob || state.cancelling || state.submitting) return
        const id = state.job.job_id
        const revision = generation
        stopPolling()
        const controller = new AbortController()
        cancelController = controller
        set({ cancelling: true, pollError: null })
        try {
          const job = await api.cancel(id, controller.signal)
          if (!accepts(id, revision) || cancelController !== controller) return
          mergeJob(job)
        } catch (error) {
          if (!accepts(id, revision) || cancelController !== controller) return
          trackingError(error, id, revision)
        } finally {
          if (cancelController === controller) {
            cancelController = undefined
            set({ cancelling: false })
            schedule(id, revision)
          }
        }
      },
      retryStatus: () => {
        const state = get()
        if (!state.job || !isActive(state.job) || state.lostJob || state.cancelling) return
        stopPolling()
        void poll(state.job.job_id, generation)
      },
    }
  })
}

export type WorkspaceStore = ReturnType<typeof createWorkspaceStore>
