import { type Capabilities, type JobView, type Mode, type Models, type StageResult } from '../api/types'

export function fixtureCapabilities(enabled = true): Capabilities {
  return {
    modes: {
      translate: { available: true, experimental: false, requires_opt_in: false },
      simplify: { available: enabled, experimental: true, requires_opt_in: true },
      explain: { available: enabled, experimental: true, requires_opt_in: true },
    }, source_language: 'en', target_language: 'hi', max_source_chars: 6000, indic_input_tokens: 256, qwen_prompt_tokens: 1024,
    max_new_tokens: 256, queue_capacity: 8, job_timeout_seconds: 1800, research_notice: 'Local research only. Semantic acceptance failed; 535 decisions deferred.',
    experimental_notice: 'Experimental output may change facts, amounts, conditions or deadlines.', semantic_acceptance_gate: 'failed', deferred_statistical_audit_records: 535,
  }
}

export const fixtureModels: Models = {
  frozen_selection_sha256: 'fixture-selection', research_only: true, semantic_acceptance_gate: 'failed', models: [
    { id: 'indictrans2', role: 'primary_translate', model_id: 'ai4bharat/indictrans2-en-indic-dist-200M', revision: 'fixture-indic', precision: 'fp16',
      adapter_sha256: null, adapter_step: null, prompt_version: 'indicprocessor-1.1.1', decoding: { max_new_tokens: 256 } },
    { id: 'B', role: 'experimental_simplify_explain', model_id: 'Qwen/Qwen3-1.7B', revision: 'fixture-qwen', precision: 'nf4',
      adapter_sha256: 'fixture-adapter', adapter_step: 300, prompt_version: 'phase5a1-translation-context-v1', decoding: { max_new_tokens: 256 } },
  ],
}

export const translationText = 'यह मूल अनुवाद है।'
export const transformationText = 'यह आसान हिन्दी है।'

export function fixtureStage(experimental = false, warnings: string[] = []): StageResult {
  const model = fixtureModels.models[experimental ? 1 : 0]
  return {
    text: experimental ? transformationText : translationText,
    model: { model_id: model.model_id, revision: model.revision, precision: model.precision, compute_dtype: experimental ? 'bfloat16' : 'float16',
      backend: experimental ? 'qwen3-peft-transformers' : 'indictrans2-transformers', device: 'Fixture GPU',
      adapter_sha256: model.adapter_sha256, adapter_step: model.adapter_step, adapter_enabled: experimental ? true : null },
    metrics: { input_tokens: 20, output_tokens: 12, latency_seconds: 1.5, tokens_per_second: 8, peak_vram_gib: 0.45,
      peak_reserved_vram_gib: 0.48, finish_reason: warnings.includes('token_limit') ? 'token_limit' : 'eos', reached_token_limit: warnings.includes('token_limit') },
    prompt_version: model.prompt_version, seed: experimental ? 42 : null, decoding: model.decoding, warnings,
  }
}

export function fixtureJob(mode: Mode = 'translate', source = 'Please keep the receipt.'): JobView {
  return { job_id: 'fixture-job', state: 'queued', mode, source_en: source, experimental: mode !== 'translate', research_only: true,
    semantic_acceptance_gate: 'failed', experimental_notice: mode === 'translate' ? null : fixtureCapabilities().experimental_notice,
    created_at: new Date().toISOString(), started_at: null, finished_at: null, translation: null, transformation: null, error: null }
}
