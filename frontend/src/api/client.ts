import { EXECUTION_STAGES, MODES, type ApiErrorDetail, type Capabilities, type Health, type JobView, type Mode, type Models, type StageResult, type TextRequest } from './types'

const ERROR_MESSAGES: Record<string, string> = {
  offline: 'The local backend is unreachable. Start BhashaAI and check the connection.',
  request_timeout: 'The backend did not respond in time.',
  aborted: 'The request was interrupted.',
  invalid_configuration: 'Set VITE_API_BASE_URL to a valid localhost API address and restart the frontend.',
  invalid_request: 'Enter nonempty English text within the supported limits.',
  input_limit: 'The model input limit was exceeded. Shorten the English source and try again.',
  experimental_disabled: 'This experimental mode is disabled or needs explicit opt-in. Refresh capabilities and check the backend settings.',
  queue_full: 'The local inference queue is full. Wait for a job to finish and try again.',
  job_not_found: 'This job has expired or the backend restarted. Its last received output remains available here.',
  unavailable: 'The backend is shutting down. Reconnect after it starts again.',
  timeout: 'The inference job timed out.',
  cancelled: 'The inference job was cancelled.',
  gpu_busy: 'Another BhashaAI session is using the GPU. Close that session and try again.',
  configuration_invalid: 'The local model configuration or environment could not be verified.',
  worker_failure: 'The local inference worker failed. Check the model environment and GPU availability.',
  invalid_output: 'The worker returned an invalid or empty response.',
  translation_incomplete: 'The original translation was incomplete, so the experimental transformation was skipped.',
  transformation_incomplete: 'The experimental transformation ended abnormally. Inspect any partial output separately.',
  forbidden_origin: 'The backend does not allow this frontend origin. Check its localhost CORS configuration.',
  invalid_response: 'The backend returned an unexpected response. Check that the API version is compatible.',
  internal_error: 'The local service encountered an error. Try again when it is ready.',
}

export function errorMessage(code: string): string {
  return ERROR_MESSAGES[code] ?? 'The local request failed. Check the backend and try again.'
}

export class ApiError extends Error {
  constructor(public readonly code: string, public readonly status?: number) {
    super(errorMessage(code))
    this.name = 'ApiError'
  }
}

export function errorDetail(error: unknown): ApiErrorDetail {
  const code = error instanceof ApiError ? error.code : 'internal_error'
  return { code, message: errorMessage(code) }
}

const record = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const text = (v: unknown): v is string => typeof v === 'string'
const number = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v >= 0
const bool = (v: unknown): v is boolean => typeof v === 'boolean'
const nullableText = (v: unknown) => v === null || text(v)
const nullableNumber = (v: unknown) => v === null || number(v)
const hasStrings = (v: Record<string, unknown>, keys: string[]) => keys.every(key => text(v[key]))
const date = (v: unknown) => text(v) && Number.isFinite(Date.parse(v))

function stage(v: unknown): v is StageResult {
  if (!record(v) || !text(v.text) || !v.text.trim() || !record(v.model) || !record(v.metrics)) return false
  const m = v.metrics
  const model = v.model
  return hasStrings(model, ['model_id', 'revision', 'precision', 'compute_dtype', 'backend', 'device']) &&
    nullableText(model.adapter_sha256) && nullableNumber(model.adapter_step) && (model.adapter_enabled === null || bool(model.adapter_enabled)) &&
    ['input_tokens', 'output_tokens', 'latency_seconds', 'tokens_per_second', 'peak_vram_gib'].every(key => number(m[key])) &&
    nullableNumber(m.peak_reserved_vram_gib) && ['eos', 'token_limit', 'other'].includes(String(m.finish_reason)) && bool(m.reached_token_limit) &&
    text(v.prompt_version) && nullableNumber(v.seed) && record(v.decoding) && Array.isArray(v.warnings) && v.warnings.every(text)
}

function validStages(value: unknown, state: unknown) {
  if (value === undefined) return true
  return Array.isArray(value) && value.every((item, index) =>
    record(item) && EXECUTION_STAGES.some(name => name === item.name) &&
    (item.name === 'queue_wait' ? item.engine === null : item.engine === 'indic' || item.engine === 'qwen') &&
    (number(item.elapsed_seconds) || (item.elapsed_seconds === null && index === value.length - 1 &&
      (state === 'queued' || state === 'running'))))
}

function jobView(v: unknown): v is JobView {
  if (!record(v) || !text(v.job_id) || !v.job_id || !text(v.source_en) || !MODES.includes(v.mode as Mode) ||
      !['queued', 'running', 'completed', 'failed', 'cancelled'].includes(String(v.state)) || v.research_only !== true ||
      v.semantic_acceptance_gate !== 'failed' || v.experimental !== (v.mode !== 'translate') || !nullableText(v.experimental_notice) ||
      !date(v.created_at) || !(v.started_at === null || date(v.started_at)) || !(v.finished_at === null || date(v.finished_at)) ||
      !(v.translation === null || stage(v.translation)) || !(v.transformation === null || stage(v.transformation)) ||
      !(v.error === null || (record(v.error) && hasStrings(v.error, ['code', 'message'])))) return false
  if (!validStages(v.stages, v.state)) return false
  if (v.mode === 'translate' && v.transformation !== null) return false
  if (v.translation !== null && v.translation.model.adapter_enabled !== null) return false
  if (v.transformation !== null && (v.translation === null || v.transformation.model.adapter_enabled !== true)) return false
  return v.state !== 'completed' || (v.translation !== null && (v.mode === 'translate' || v.transformation !== null))
}

function health(v: unknown): v is Health {
  return record(v) && ['ok', 'stopping'].includes(String(v.status)) && number(v.queued) && number(v.running) &&
    bool(v.gpu_probe_performed) && v.research_only === true
}

function capabilities(v: unknown): v is Capabilities {
  if (!record(v) || !record(v.modes) || v.source_language !== 'en' || v.target_language !== 'hi' ||
      v.semantic_acceptance_gate !== 'failed' || v.deferred_statistical_audit_records !== 535 ||
      !hasStrings(v, ['research_notice', 'experimental_notice']) ||
      !['max_source_chars', 'indic_input_tokens', 'qwen_prompt_tokens', 'max_new_tokens', 'queue_capacity', 'job_timeout_seconds'].every(key => number(v[key]))) return false
  const modes = v.modes
  return MODES.every(mode => {
    const entry = modes[mode]
    return record(entry) && bool(entry.available) && entry.experimental === (mode !== 'translate') && entry.requires_opt_in === (mode !== 'translate')
  })
}

function models(v: unknown): v is Models {
  return record(v) && text(v.frozen_selection_sha256) && v.research_only === true && v.semantic_acceptance_gate === 'failed' &&
    Array.isArray(v.models) && v.models.every(m => record(m) && hasStrings(m, ['id', 'role', 'model_id', 'revision', 'precision', 'prompt_version']) &&
      nullableText(m.adapter_sha256) && nullableNumber(m.adapter_step) && record(m.decoding))
}

export interface ApiClient {
  baseUrl: string
  docsUrl: string | null
  health(signal?: AbortSignal): Promise<Health>
  capabilities(signal?: AbortSignal): Promise<Capabilities>
  models(signal?: AbortSignal): Promise<Models>
  submit(mode: Mode, body: TextRequest, signal?: AbortSignal): Promise<JobView>
  job(id: string, signal?: AbortSignal): Promise<JobView>
  cancel(id: string, signal?: AbortSignal): Promise<JobView>
}

export function createApiClient(base = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api/v1'): ApiClient {
  const baseUrl = base.replace(/\/+$/, '')
  let docsUrl: string | null = null
  try {
    const parsed = new URL(baseUrl)
    if (['http:', 'https:'].includes(parsed.protocol) && ['localhost', '127.0.0.1'].includes(parsed.hostname) &&
        !parsed.username && !parsed.password && !parsed.search && !parsed.hash) docsUrl = `${parsed.origin}/docs`
  } catch { /* Report invalid configuration on request. */ }

  async function request<T>(path: string, guard: (value: unknown) => value is T, signal?: AbortSignal,
    body?: TextRequest, method = 'GET', expected = 200, timeout = 15000): Promise<T> {
    if (!docsUrl) throw new ApiError('invalid_configuration')
    if (signal?.aborted) throw new ApiError('aborted')
    const controller = new AbortController()
    let timedOut = false
    const timer = setTimeout(() => { timedOut = true; controller.abort() }, timeout)
    const abort = () => controller.abort()
    signal?.addEventListener('abort', abort, { once: true })
    try {
      const response = await fetch(`${baseUrl}${path}`, {
        method, signal: controller.signal, cache: 'no-store', credentials: 'omit', redirect: 'error',
        headers: body ? { Accept: 'application/json', 'Content-Type': 'application/json' } : { Accept: 'application/json' },
        body: body ? JSON.stringify(body) : undefined,
      })
      let value: unknown
      try { value = await response.json() } catch { throw new ApiError('invalid_response', response.status) }
      if (!response.ok) {
        const code = record(value) && record(value.error) && text(value.error.code) ? value.error.code : 'internal_error'
        throw new ApiError(code, response.status)
      }
      if (response.status !== expected || !guard(value)) throw new ApiError('invalid_response', response.status)
      return value
    } catch (error) {
      if (timedOut) throw new ApiError('request_timeout')
      if (signal?.aborted) throw new ApiError('aborted')
      if (error instanceof ApiError) throw error
      throw new ApiError('offline')
    } finally {
      clearTimeout(timer)
      signal?.removeEventListener('abort', abort)
    }
  }

  return {
    baseUrl, docsUrl,
    health: signal => request('/health', health, signal),
    capabilities: signal => request('/capabilities', capabilities, signal),
    models: signal => request('/models', models, signal),
    submit: (mode, body, signal) => request(`/${mode}`, jobView, signal, body, 'POST', 202),
    job: (id, signal) => request(`/jobs/${encodeURIComponent(id)}`, jobView, signal),
    cancel: (id, signal) => request(`/jobs/${encodeURIComponent(id)}/cancel`, jobView, signal, undefined, 'POST', 200, 45000),
  }
}
