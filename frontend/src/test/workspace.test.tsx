import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import App from '../App'
import { createApiClient } from '../api/client'
import { canSubmit, createWorkspaceStore } from '../store/workspace'
import type { JobView, Mode, TextRequest } from '../api/types'
import { fixtureCapabilities, fixtureJob, fixtureModels, fixtureStage, transformationText, translationText } from './fixtures'

const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { 'Content-Type': 'application/json' } })
const error = (code: string, status: number) => json({ error: { code, message: 'Private fixture message' } }, status)

function mockApi(experimental = true) {
  const context = {
    offline: false, experimental, job: fixtureJob(), queued: 0, running: 0, postError: 0, expire: false,
    posts: [] as { mode: Mode; body: TextRequest }[], polls: 0, cancels: 0,
    nextPoll: null as (() => Promise<Response>) | null,
  }
  const fetchMock = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
    if (context.offline) throw new TypeError('fixture network failure')
    const path = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url).pathname.replace('/api/v1', '')
    if (path === '/health') return json({ status: 'ok', queued: context.queued, running: context.running, gpu_probe_performed: false, research_only: true })
    if (path === '/capabilities') return json(fixtureCapabilities(context.experimental))
    if (path === '/models') return json(fixtureModels)
    if (['/translate', '/simplify', '/explain'].includes(path) && init?.method === 'POST') {
      const body = JSON.parse(String(init.body)) as TextRequest
      const mode = path.slice(1) as Mode
      context.posts.push({ mode, body })
      if (context.postError) return error('queue_full', context.postError)
      context.job = fixtureJob(mode, body.source_en)
      return json(context.job, 202)
    }
    if (path === '/jobs/fixture-job/cancel') {
      context.cancels++
      context.job = { ...context.job, state: 'cancelled', finished_at: new Date().toISOString(), error: { code: 'cancelled', message: 'Cancelled.' } }
      return json(context.job)
    }
    if (path === '/jobs/fixture-job') {
      context.polls++
      if (context.expire) return error('job_not_found', 404)
      if (context.nextPoll) return context.nextPoll()
      return json(context.job)
    }
    return error('not_found', 404)
  })
  vi.stubGlobal('fetch', fetchMock)
  return context
}

function launch(experimental = true, poll = 20) {
  const backend = mockApi(experimental)
  const store = createWorkspaceStore(createApiClient('http://127.0.0.1:8000/api/v1'), poll)
  const view = render(<App workspaceStore={store} />)
  return { backend, store, view, user: userEvent.setup() }
}

async function connected() { await screen.findByRole('button', { name: 'Backend connected' }) }
const sourceInput = () => screen.getByRole('textbox', { name: 'English' })

describe('workspace mode and job flows', () => {
  it('supports keyboard navigation, main-content focus and named score headers', async () => {
    const { user } = launch(false)
    await connected()
    await user.tab()
    expect(screen.getByRole('link', { name: 'Skip to main content' })).toHaveFocus()
    await user.keyboard('{Enter}')
    expect(screen.getByRole('main')).toHaveFocus()
    expect(sourceInput()).toHaveAttribute('aria-keyshortcuts', 'Control+Enter Meta+Enter')
    screen.getByRole('link', { name: 'Research' }).focus()
    await user.keyboard('{Enter}')
    await screen.findByRole('heading', { name: 'Research & evaluation' })
    expect(screen.getByRole('main')).toHaveFocus()
    expect(screen.getByRole('link', { name: 'Research' })).toHaveAttribute('aria-current', 'page')
    await user.tab()
    const scores = screen.getByRole('region', { name: 'Evaluation scores' })
    expect(scores).toHaveFocus()
    expect(within(scores).getAllByRole('columnheader')).toHaveLength(4)
    expect(within(scores).getAllByRole('rowheader')).toHaveLength(5)
  })

  it('defaults to Translate, disables unavailable experiments and validates the source limit', async () => {
    launch(false)
    await connected()
    expect(screen.getByRole('button', { name: 'Translate' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: /Simplify Experimental/ })).toBeDisabled()
    expect(screen.getByRole('button', { name: /Explain Experimental/ })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Generate translation' })).toBeDisabled()
    fireEvent.change(sourceInput(), { target: { value: '   ' } })
    expect(sourceInput()).toHaveAccessibleDescription(/Enter English text before generating/)
    expect(screen.getByRole('button', { name: 'Generate translation' })).toBeDisabled()
    fireEvent.change(sourceInput(), { target: { value: 'x'.repeat(6001) } })
    expect(screen.getByRole('alert')).toHaveTextContent('6,000-character limit')
    expect(screen.getByRole('button', { name: 'Generate translation' })).toBeDisabled()
    expect(sourceInput()).toHaveValue('x'.repeat(6001))
  })

  it('requires fresh experimental consent after editing the input or a rejected submission', async () => {
    const { backend, user } = launch()
    await connected()
    await user.click(screen.getByRole('button', { name: /Simplify Experimental/ }))
    fireEvent.change(sourceInput(), { target: { value: 'Please keep the receipt.' } })
    const consent = screen.getByRole('checkbox')
    await user.click(consent)
    fireEvent.change(sourceInput(), { target: { value: 'Please keep the original receipt.' } })
    expect(consent).not.toBeChecked()
    fireEvent.keyDown(sourceInput(), { key: 'Enter', ctrlKey: true })
    expect(backend.posts).toHaveLength(0)
    await user.click(consent)
    backend.postError = 429
    fireEvent.keyDown(sourceInput(), { key: 'Enter', ctrlKey: true })
    await screen.findByText(/local inference queue is full/)
    expect(backend.posts).toHaveLength(1)
    expect(backend.posts[0].body.experimental_opt_in).toBe(true)
    expect(consent).not.toBeChecked()
    expect(screen.getByRole('button', { name: 'Generate simplification' })).toBeDisabled()
  })

  it('keeps the timer out of live announcements and shows token-limit warnings from stage metrics', async () => {
    const { backend } = launch()
    await connected()
    fireEvent.change(sourceInput(), { target: { value: 'Please keep the receipt.' } })
    fireEvent.keyDown(sourceInput(), { key: 'Enter', ctrlKey: true })
    const timer = await screen.findByRole('timer')
    expect(timer).toHaveAttribute('aria-live', 'off')
    expect(timer.closest('[role="status"]')).toBeNull()
    const translation = fixtureStage(false, ['token_limit'])
    translation.warnings = []
    backend.job = { ...backend.job, state: 'completed', finished_at: new Date().toISOString(), translation }
    await screen.findByText('Output token limit reached')
    expect(screen.getByText(translationText)).toBeInTheDocument()
  })

  it('displays actual loading and generation stages and retains the completed timing breakdown', async () => {
    const { backend, user } = launch()
    await connected()
    fireEvent.change(sourceInput(), { target: { value: 'Please keep the receipt.' } })
    await user.click(screen.getByRole('button', { name: 'Generate translation' }))
    backend.job = {
      ...backend.job, state: 'running', started_at: new Date().toISOString(),
      stages: [
        { name: 'queue_wait', engine: null, elapsed_seconds: 0.12 },
        { name: 'model_loading', engine: 'indic', elapsed_seconds: null },
      ],
    }
    await screen.findAllByText('IndicTrans2 · Loading model and tokenizer')
    await user.click(screen.getByText('Execution timings'))
    expect(screen.getByText('0.120 s')).toBeInTheDocument()
    expect(screen.getByText('In progress')).toBeInTheDocument()
    backend.job = {
      ...backend.job,
      stages: [
        { name: 'queue_wait', engine: null, elapsed_seconds: 0.12 },
        { name: 'model_loading', engine: 'indic', elapsed_seconds: 12.345 },
        { name: 'generation', engine: 'indic', elapsed_seconds: null },
      ],
    }
    await screen.findByText('12.345 s')
    expect(screen.getAllByText('IndicTrans2 · Generating Hindi output').length).toBeGreaterThan(1)
    backend.job = {
      ...backend.job, state: 'completed', finished_at: new Date().toISOString(), translation: fixtureStage(),
      stages: backend.job.stages?.map(stage => ({ ...stage, elapsed_seconds: stage.elapsed_seconds ?? 1.542 })),
    }
    await screen.findByText('Generation complete')
    expect(screen.getByText('1.542 s')).toBeInTheDocument()
    expect(screen.queryByText('In progress')).not.toBeInTheDocument()
  })

  it('submits a translation, polls the asynchronous job, prevents duplicate requests and copies Hindi output', async () => {
    const { backend, user } = launch()
    await connected()
    await user.type(sourceInput(), 'Please keep the receipt.')
    await user.click(screen.getByRole('button', { name: 'Generate translation' }))
    expect(backend.posts).toEqual([{ mode: 'translate', body: { source_en: 'Please keep the receipt.', source_language: 'en', target_language: 'hi', experimental_opt_in: false } }])
    expect(screen.getByRole('button', { name: 'Generating…' })).toBeDisabled()
    expect(sourceInput()).toBeDisabled()
    backend.job = { ...backend.job, state: 'running', started_at: new Date().toISOString() }
    await screen.findAllByText('Generating Hindi translation')
    backend.job = { ...backend.job, state: 'completed', finished_at: new Date().toISOString(), translation: fixtureStage() }
    await screen.findByText(translationText)
    expect(screen.getByText('Generation complete')).toBeInTheDocument()
    const count = backend.polls
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 70)) })
    expect(backend.polls).toBe(count)
    const clipboard = vi.spyOn(navigator.clipboard, 'writeText').mockResolvedValue()
    await user.click(screen.getByRole('button', { name: 'Copy Hindi output' }))
    expect(clipboard).toHaveBeenCalledWith(translationText)
    expect(screen.getByText('Hindi output copied to clipboard.')).toBeInTheDocument()
  })

  it('requires experimental opt-in and preserves intermediate translation when Simplify fails', async () => {
    const { backend, user } = launch()
    await connected()
    await user.type(sourceInput(), 'Please keep the receipt.')
    await user.click(screen.getByRole('button', { name: /Simplify Experimental/ }))
    expect(screen.getByText('Simplify is experimental')).toBeInTheDocument()
    const generate = screen.getByRole('button', { name: 'Generate simplification' })
    expect(generate).toBeDisabled()
    await user.click(screen.getByRole('checkbox', { name: /opt in to this request/i }))
    await user.click(generate)
    expect(backend.posts[0].mode).toBe('simplify')
    expect(backend.posts[0].body.experimental_opt_in).toBe(true)
    backend.job = { ...backend.job, state: 'running', started_at: new Date().toISOString(), translation: fixtureStage() }
    const original = await screen.findByRole('region', { name: 'Original Hindi translation' })
    expect(within(original).getByText(translationText)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Copy Hindi output' })).toBeDisabled()
    expect(screen.queryByText('Generation complete')).not.toBeInTheDocument()
    backend.job = { ...backend.job, state: 'failed', finished_at: new Date().toISOString(), error: { code: 'worker_failure', message: 'Private message' } }
    await screen.findByText('Generation failed')
    expect(within(original).getByText(translationText)).toBeInTheDocument()
    expect(screen.getByText('No completed output')).toBeInTheDocument()
    expect(screen.queryByText('Private message')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Generate simplification' })).toBeDisabled()
  })

  it('renders Explain as its own completed transformation and displays real stage warnings', async () => {
    const { backend, user } = launch()
    await connected()
    await user.type(sourceInput(), 'Please keep the receipt.')
    await user.click(screen.getByRole('button', { name: /Explain Experimental/ }))
    await user.click(screen.getByRole('checkbox'))
    await user.click(screen.getByRole('button', { name: 'Generate explanation' }))
    expect(backend.posts[0].mode).toBe('explain')
    backend.job = { ...backend.job, state: 'completed', finished_at: new Date().toISOString(), translation: fixtureStage(), transformation: fixtureStage(true, ['repetition']) }
    await screen.findByText(transformationText)
    expect(screen.getByText(translationText)).toBeInTheDocument()
    expect(screen.getByText('Repetition detected')).toBeInTheDocument()
    const clipboard = vi.spyOn(navigator.clipboard, 'writeText').mockResolvedValue()
    await user.click(screen.getByRole('button', { name: 'Copy Hindi output' }))
    expect(clipboard).toHaveBeenLastCalledWith(transformationText)
    await user.click(screen.getByRole('button', { name: 'Copy original translation' }))
    expect(clipboard).toHaveBeenLastCalledWith(translationText)
  })

  it('cancels an active job through the endpoint and stops polling on cancellation completion', async () => {
    const { backend, user } = launch()
    await connected()
    await user.type(sourceInput(), 'Please keep the receipt.')
    await user.click(screen.getByRole('button', { name: 'Generate translation' }))
    backend.job = { ...backend.job, state: 'running', started_at: new Date().toISOString() }
    await screen.findAllByText('Generating Hindi translation')
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await screen.findByText('Generation cancelled')
    expect(backend.cancels).toBe(1)
    const polls = backend.polls
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 70)) })
    expect(backend.polls).toBe(polls)
  })

  it('handles a queue error and an expired job without fake output', async () => {
    const { backend, user } = launch()
    await connected()
    await user.type(sourceInput(), 'Please keep the receipt.')
    backend.postError = 429
    await user.click(screen.getByRole('button', { name: 'Generate translation' }))
    await screen.findByText(/local inference queue is full/)
    backend.postError = 0
    backend.expire = true
    await user.click(screen.getByRole('button', { name: 'Generate translation' }))
    await screen.findByText('Job no longer available')
    expect(screen.getByText(/job has expired or the backend restarted/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Copy Hindi output' })).toBeDisabled()
  })

  it('downloads the exact generated Hindi text as a UTF-8 text file', async () => {
    const { backend, user } = launch()
    await connected()
    fireEvent.change(sourceInput(), { target: { value: 'Please keep the receipt.' } })
    await user.click(screen.getByRole('button', { name: 'Generate translation' }))
    backend.job = { ...backend.job, state: 'completed', finished_at: new Date().toISOString(), translation: fixtureStage() }
    await screen.findByText(translationText)
    const create = vi.fn<(blob: Blob) => string>(() => 'blob:fixture-download')
    const revoke = vi.fn()
    class DownloadURL extends URL { static createObjectURL = create; static revokeObjectURL = revoke }
    vi.stubGlobal('URL', DownloadURL)
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)
    await user.click(screen.getByRole('button', { name: 'Download Hindi output' }))
    expect(create).toHaveBeenCalledOnce()
    const blob = create.mock.calls[0][0]
    expect(blob.type).toBe('text/plain;charset=utf-8')
    expect(blob.size).toBe(new TextEncoder().encode(translationText).length)
    expect(click).toHaveBeenCalledOnce()
  })

  it('shows offline state and recovers after retrying the backend connection', async () => {
    const backend = mockApi()
    backend.offline = true
    const store = createWorkspaceStore(createApiClient())
    render(<App workspaceStore={store} />)
    await screen.findByText('Backend offline', { selector: 'strong' })
    fireEvent.change(sourceInput(), { target: { value: 'Please keep the receipt.' } })
    expect(screen.getByRole('button', { name: 'Generate translation' })).toBeDisabled()
    backend.offline = false
    await userEvent.setup().click(screen.getByRole('button', { name: 'Retry connection' }))
    await connected()
    expect(screen.getByRole('button', { name: 'Generate translation' })).toBeEnabled()
  })

  it('shows actual research metrics and settings, including theme and API documentation', async () => {
    const { user } = launch()
    await connected()
    await user.click(screen.getByRole('link', { name: 'Research' }))
    expect(await screen.findByRole('heading', { name: 'Research & evaluation' })).toBeInTheDocument()
    expect(screen.getByText('51.2181')).toBeInTheDocument()
    expect(screen.getByText('55.4952')).toBeInTheDocument()
    expect(screen.getByText('17,432,576')).toBeInTheDocument()
    await user.click(screen.getByRole('link', { name: 'Settings' }))
    expect(await screen.findByRole('heading', { name: 'Settings' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /API documentation/ })).toHaveAttribute('href', 'http://127.0.0.1:8000/docs')
    await user.click(screen.getByRole('button', { name: 'Dark' }))
    expect(document.documentElement).toHaveClass('dark')
    expect(screen.getByText('Qwen/Qwen3-1.7B')).toBeInTheDocument()
  })
})

describe('polling and stale response safeguards', () => {
  it('rejects unknown progress names and unfinished terminal timing records', async () => {
    const api = createApiClient()
    const job = { ...fixtureJob(), state: 'completed', translation: fixtureStage() }
    const stages = [{ name: 'generation', engine: 'indic', elapsed_seconds: null }]
    const fetchMock = vi.fn().mockResolvedValueOnce(json({ ...job, stages }))
      .mockResolvedValueOnce(json({ ...job, stages: [{ ...stages[0], name: 'private text', elapsed_seconds: 1 }] }))
    vi.stubGlobal('fetch', fetchMock)
    await expect(api.job(job.job_id)).rejects.toMatchObject({ code: 'invalid_response' })
    await expect(api.job(job.job_id)).rejects.toMatchObject({ code: 'invalid_response' })
  })

  it('rejects incomplete experimental results and translations masquerading as transformations', async () => {
    const api = createApiClient()
    const job = { ...fixtureJob('explain'), state: 'completed', translation: fixtureStage() }
    const fetchMock = vi.fn().mockResolvedValueOnce(json(job)).mockResolvedValueOnce(json({ ...job, transformation: fixtureStage() }))
    vi.stubGlobal('fetch', fetchMock)
    await expect(api.job(job.job_id)).rejects.toMatchObject({ code: 'invalid_response' })
    await expect(api.job(job.job_id)).rejects.toMatchObject({ code: 'invalid_response' })
  })

  it('keeps a running job and its translation through a regressed poll, then recovers', async () => {
    vi.useFakeTimers()
    const backend = mockApi()
    const store = createWorkspaceStore(createApiClient())
    const cleanup = store.getState().mount()
    await store.getState().refreshConnection()
    store.getState().setSource('Please keep the receipt.')
    store.getState().setMode('simplify')
    store.getState().setOptIn(true)
    await store.getState().submit()
    const queued = backend.job
    const running: JobView = { ...queued, state: 'running', translation: fixtureStage() }
    backend.job = running
    await vi.advanceTimersByTimeAsync(2000)
    backend.job = queued
    await vi.advanceTimersByTimeAsync(2000)
    expect(store.getState().job).toEqual(running)
    expect(store.getState().pollError?.code).toBe('invalid_response')
    backend.job = { ...running, state: 'completed', transformation: fixtureStage(true) }
    await vi.advanceTimersByTimeAsync(2000)
    expect(store.getState().job?.state).toBe('completed')
    expect(store.getState().pollError).toBeNull()
    cleanup()
  })

  it('distinguishes a timed-out request from an intentional abort', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('fetch', vi.fn((_url: string, options: RequestInit) => new Promise<Response>((_, reject) => {
      options.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')))
    })))
    const api = createApiClient()
    const timedOut = expect(api.job('fixture-job')).rejects.toMatchObject({ code: 'request_timeout' })
    await vi.advanceTimersByTimeAsync(15000)
    await timedOut
    const controller = new AbortController()
    const cancelled = expect(api.job('fixture-job', controller.signal)).rejects.toMatchObject({ code: 'aborted' })
    controller.abort()
    await cancelled
  })

  it('uses two-second polling, rejects duplicate submissions, and stops when unmounted', async () => {
    vi.useFakeTimers()
    const backend = mockApi()
    const store = createWorkspaceStore(createApiClient())
    const cleanup = store.getState().mount()
    await store.getState().refreshConnection()
    store.getState().setSource('Please keep the receipt.')
    await Promise.all([store.getState().submit(), store.getState().submit()])
    expect(backend.posts).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(1999)
    expect(backend.polls).toBe(0)
    await vi.advanceTimersByTimeAsync(1)
    expect(backend.polls).toBe(1)
    cleanup()
    await vi.advanceTimersByTimeAsync(10000)
    expect(backend.polls).toBe(1)
  })

  it('ignores a stale poll result that returns after cancellation', async () => {
    vi.useFakeTimers()
    const backend = mockApi()
    const store = createWorkspaceStore(createApiClient())
    const cleanup = store.getState().mount()
    await store.getState().refreshConnection()
    store.getState().setSource('Please keep the receipt.')
    await store.getState().submit()
    let resolvePoll: (r: Response) => void = () => { throw new Error('poll not started') }
    backend.nextPoll = () => new Promise<Response>(resolve => { resolvePoll = resolve })
    await vi.advanceTimersByTimeAsync(2000)
    expect(backend.polls).toBe(1)
    const stale: JobView = { ...backend.job, state: 'completed', translation: fixtureStage() }
    await store.getState().cancel()
    resolvePoll(json(stale))
    await vi.advanceTimersByTimeAsync(4000)
    expect(store.getState().job?.state).toBe('cancelled')
    expect(store.getState().job?.translation).toBeNull()
    expect(backend.polls).toBe(1)
    cleanup()
  })

  it('blocks retry after uncertain submission until backend health is idle', async () => {
    const backend = mockApi()
    const store = createWorkspaceStore(createApiClient())
    const cleanup = store.getState().mount()
    await store.getState().refreshConnection()
    store.getState().setSource('Please keep the receipt.')
    backend.offline = true
    await store.getState().submit()
    expect(store.getState().submissionUncertain).toBe(true)
    backend.offline = false
    backend.running = 1
    await store.getState().refreshConnection()
    expect(canSubmit(store.getState())).toBe(false)
    backend.running = 0
    await store.getState().refreshConnection()
    expect(canSubmit(store.getState())).toBe(true)
    cleanup()
  })
})
