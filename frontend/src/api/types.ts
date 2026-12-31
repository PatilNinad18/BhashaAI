export const MODES = ['translate', 'simplify', 'explain'] as const
export type Mode = (typeof MODES)[number]
export type JobState = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'

export interface ApiErrorDetail { code: string; message: string }

export interface TextRequest {
  source_en: string
  source_language: 'en'
  target_language: 'hi'
  experimental_opt_in: boolean
}

export interface ModelIdentity {
  model_id: string
  revision: string
  precision: string
  compute_dtype: string
  backend: string
  device: string
  adapter_sha256: string | null
  adapter_step: number | null
  adapter_enabled: boolean | null
}

export interface StageMetrics {
  input_tokens: number
  output_tokens: number
  latency_seconds: number
  tokens_per_second: number
  peak_vram_gib: number
  peak_reserved_vram_gib: number | null
  finish_reason: 'eos' | 'token_limit' | 'other'
  reached_token_limit: boolean
}

export interface StageResult {
  text: string
  model: ModelIdentity
  metrics: StageMetrics
  prompt_version: string
  seed: number | null
  decoding: Record<string, unknown>
  warnings: string[]
}

export const EXECUTION_STAGES = [
  'queue_wait', 'worker_startup', 'snapshot_verification', 'session_check',
  'model_loading', 'tokenization', 'generation', 'cleanup', 'worker_unloading',
] as const

export interface ExecutionStage {
  name: (typeof EXECUTION_STAGES)[number]
  engine: 'indic' | 'qwen' | null
  elapsed_seconds: number | null
}

export interface JobView {
  job_id: string
  state: JobState
  mode: Mode
  source_en: string
  experimental: boolean
  research_only: true
  semantic_acceptance_gate: 'failed'
  experimental_notice: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  stages?: ExecutionStage[]
  translation: StageResult | null
  transformation: StageResult | null
  error: ApiErrorDetail | null
}

export interface Health {
  status: 'ok' | 'stopping'
  queued: number
  running: number
  gpu_probe_performed: boolean
  research_only: true
}

export interface ModeCapability { available: boolean; experimental: boolean; requires_opt_in: boolean }

export interface Capabilities {
  modes: Record<Mode, ModeCapability>
  source_language: 'en'
  target_language: 'hi'
  max_source_chars: number
  indic_input_tokens: number
  qwen_prompt_tokens: number
  max_new_tokens: number
  queue_capacity: number
  job_timeout_seconds: number
  research_notice: string
  experimental_notice: string
  semantic_acceptance_gate: 'failed'
  deferred_statistical_audit_records: 535
}

export interface ModelDescription {
  id: string
  role: string
  model_id: string
  revision: string
  precision: string
  prompt_version: string
  adapter_sha256: string | null
  adapter_step: number | null
  decoding: Record<string, unknown>
}

export interface Models {
  frozen_selection_sha256: string
  research_only: true
  semantic_acceptance_gate: 'failed'
  models: ModelDescription[]
}

export const isActive = (job: JobView | null): boolean => job?.state === 'queued' || job?.state === 'running'
