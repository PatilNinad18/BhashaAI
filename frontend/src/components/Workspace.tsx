import { useEffect, useState } from 'react'
import { ArrowDownToLine, ArrowRight, BookOpenText, ClipboardPaste, CircleAlert, Check, ChevronDown, Copy, Languages, LoaderCircle, RefreshCw, ShieldCheck, Sparkles, Square, WandSparkles, X } from 'lucide-react'
import { charCount, canSubmit, inputError, isBusy, type WorkspaceState } from '../store/workspace'
import { isActive, type ExecutionStage, type JobView, type Mode, type StageResult } from '../api/types'
import { errorMessage } from '../api/client'

const MODE_ITEMS = [
  { id: 'translate', label: 'Translate', noun: 'translation', icon: Languages },
  { id: 'simplify', label: 'Simplify', noun: 'simplification', icon: WandSparkles },
  { id: 'explain', label: 'Explain', noun: 'explanation', icon: BookOpenText },
] as const

const WARNING_LABELS: Record<string, string> = {
  token_limit: 'Output token limit reached', incomplete_generation: 'Generation ended abnormally',
  repetition: 'Repetition detected', hindi_script_check: 'Hindi script needs review',
}

function formatSeconds(value: number) {
  const total = Math.max(0, Math.floor(value))
  const minutes = Math.floor(total / 60)
  const seconds = String(total % 60).padStart(2, '0')
  return `${String(minutes).padStart(2, '0')}:${seconds}`
}

function ElapsedTime({ job, lostJob }: { job: JobView; lostJob: boolean }) {
  const [now, setNow] = useState(Date.now)
  const active = isActive(job) && !lostJob
  useEffect(() => {
    if (!active) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [active, job.job_id])
  const end = job.finished_at ? Date.parse(job.finished_at) : now
  const elapsed = formatSeconds((end - Date.parse(job.started_at ?? job.created_at)) / 1000)
  return <span role="timer" aria-live="off">Elapsed {elapsed}{job.started_at ? ' · execution' : ' · since queued'}</span>
}

function StageDetails({ stage }: { stage: StageResult }) {
  const m = stage.metrics
  return <details className="stage-details">
    <summary><span>Inference details</span><ChevronDown size={16} /></summary>
    <dl className="metadata-grid">
      <div><dt>Model</dt><dd>{stage.model.model_id}</dd></div>
      <div><dt>Precision</dt><dd>{stage.model.precision.toUpperCase()} / {stage.model.compute_dtype}</dd></div>
      <div><dt>Generation time</dt><dd>{m.latency_seconds.toFixed(2)} s</dd></div>
      <div><dt>Throughput</dt><dd>{m.tokens_per_second.toFixed(2)} tokens/s</dd></div>
      <div><dt>Input / output tokens</dt><dd>{m.input_tokens} / {m.output_tokens}</dd></div>
      <div><dt>Finish reason</dt><dd>{m.finish_reason}</dd></div>
      <div><dt>Peak allocated / reserved</dt><dd>{m.peak_vram_gib.toFixed(2)} / {m.peak_reserved_vram_gib?.toFixed(2) ?? '—'} GiB</dd></div>
      <div><dt>Device</dt><dd>{stage.model.device}</dd></div>
      {stage.model.adapter_step !== null && <div><dt>Adapter checkpoint</dt><dd>Step {stage.model.adapter_step}</dd></div>}
      <div><dt>Prompt version</dt><dd>{stage.prompt_version}</dd></div>
      <div><dt>Seed</dt><dd>{stage.seed ?? '—'}</dd></div>
      <div className="metadata-wide"><dt>Model revision</dt><dd className="break-all font-mono">{stage.model.revision}</dd></div>
      {stage.model.adapter_sha256 && <div className="metadata-wide"><dt>Adapter SHA-256</dt><dd className="break-all font-mono">{stage.model.adapter_sha256}</dd></div>}
      <div className="metadata-wide"><dt>Decoding</dt><dd className="break-all font-mono">{JSON.stringify(stage.decoding)}</dd></div>
    </dl>
  </details>
}

function StageWarnings({ stage }: { stage: StageResult }) {
  const warnings = new Set(stage.warnings)
  if (stage.metrics.reached_token_limit || stage.metrics.finish_reason === 'token_limit') warnings.add('token_limit')
  if (!warnings.size) return null
  return <div className="output-warnings" role="status"><CircleAlert size={16} /><div>
    {Array.from(warnings, code => <p key={code}>{WARNING_LABELS[code] ?? 'Output needs review'}</p>)}
    <small>Review the source and output. Automated warnings are heuristic.</small>
  </div></div>
}

const STAGE_LABELS: Record<ExecutionStage['name'], string> = {
  queue_wait: 'Waiting for the local worker',
  worker_startup: 'Starting worker',
  snapshot_verification: 'Verifying local files',
  session_check: 'Checking resident model',
  model_loading: 'Loading model and tokenizer',
  tokenization: 'Preparing input tokens',
  generation: 'Generating Hindi output',
  cleanup: 'Checking results',
  worker_unloading: 'Releasing GPU resources',
}

function stageLabel(stage: ExecutionStage) {
  const engine = stage.engine === 'indic' ? 'IndicTrans2' : stage.engine === 'qwen' ? 'Qwen' : null
  return engine ? `${engine} · ${STAGE_LABELS[stage.name]}` : STAGE_LABELS[stage.name]
}

function ExecutionTimings({ job }: { job: JobView }) {
  if (!job.stages?.length) return null
  return <details className="stage-details execution-timings">
    <summary>Execution timings <ChevronDown size={16} /></summary>
    <dl>
      {job.stages.map((stage, index) => <div key={index}>
        <dt>{stageLabel(stage)}</dt>
        <dd>{stage.elapsed_seconds === null ? 'In progress' : `${stage.elapsed_seconds.toFixed(3)} s`}</dd>
      </div>)}
    </dl>
  </details>
}

function jobStatus(state: WorkspaceState): string {
  if (state.submitting) return 'Submitting request'
  if (state.submissionUncertain) return 'Submission status unknown'
  if (state.cancelling) return 'Cancelling job'
  if (state.lostJob) return 'Job no longer available'
  const job = state.job
  if (!job) return 'Ready for your text'
  switch (job.state) {
    case 'queued': return 'Queued · waiting for the local worker'
    case 'running': {
      const current = job.stages?.at(-1)
      if (current && current.elapsed_seconds === null) return stageLabel(current)
      return job.experimental && job.translation ? 'Experimental transformation running' : 'Generating Hindi translation'
    }
    case 'completed': return 'Generation complete'
    case 'failed': return 'Generation failed'
    case 'cancelled': return 'Generation cancelled'
  }
}

function Action({ label, children, onClick, disabled }: { label: string; children: React.ReactNode; onClick: () => void; disabled?: boolean }) {
  return <button className="icon-action" type="button" title={label} aria-label={label} onClick={onClick} disabled={disabled}>{children}</button>
}

export function Workspace({ state }: { state: WorkspaceState }) {
  const [feedback, setFeedback] = useState('')
  const busy = isBusy(state)
  const count = charCount(state.source)
  const limit = state.capabilities?.max_source_chars ?? 6000
  const problem = inputError(state.source, limit)
  const selected = MODE_ITEMS.find(item => item.id === state.mode)!
  const job = state.job
  const primary = job ? job.mode === 'translate' ? job.translation : job.transformation : null
  const intermediate = job?.experimental ? job.translation : null
  const status = jobStatus(state)
  const experimental = state.mode !== 'translate'
  const experimentalAvailable = state.connection === 'online' && !!state.capabilities?.modes[state.mode].available

  async function copyOutput(value: string, label: string) {
    try { await navigator.clipboard.writeText(value); setFeedback(`${label} copied to clipboard.`) }
    catch { setFeedback('Clipboard access was denied. Select the Hindi text and copy it manually.') }
  }

  async function pasteSource() {
    try { const value = await navigator.clipboard.readText(); state.setSource(value); setFeedback('Text pasted.') }
    catch { setFeedback('Clipboard access was denied. Use Ctrl+V in the English input.') }
  }

  function downloadOutput(value: string, filename: string) {
    const href = URL.createObjectURL(new Blob([value], { type: 'text/plain;charset=utf-8' }))
    const a = document.createElement('a')
    a.href = href; a.download = filename; a.click()
    setTimeout(() => URL.revokeObjectURL(href), 0)
    setFeedback('Hindi output downloaded.')
  }

  return <div className="workspace page-shell">
    <div className="page-heading">
      <div><p className="eyebrow">English <ArrowRight size={12} /> Hindi</p><h1>Language workspace</h1>
        <p className="page-description">Translate English into Hindi, or explore simpler language and explanations.</p></div>
      <div className="heading-script" aria-hidden="true" lang="hi">भाषा<span>।</span></div>
    </div>

    {state.connection === 'offline' && <div className="notice connection-notice" role="status">
      <CircleAlert size={20} /><div><strong>Backend offline</strong><p>{state.connectionError?.message ?? 'Start the local API to begin.'}</p></div>
      <button type="button" className="secondary-button" onClick={() => void state.refreshConnection()}><RefreshCw size={15} /> Retry connection</button>
    </div>}

    <div className="mode-row">
      <div className="mode-select" role="group" aria-label="Inference mode">
        {MODE_ITEMS.map(({ id, label, icon: Icon }) => {
          const unavailable = id !== 'translate' && (state.connection !== 'online' || !state.capabilities?.modes[id].available)
          return <button type="button" key={id} className={`mode-button ${state.mode === id ? 'mode-selected' : ''}`} aria-pressed={state.mode === id}
            disabled={busy || unavailable} onClick={() => { state.setMode(id as Mode); setFeedback('') }} title={unavailable ? 'Experimental mode unavailable on the backend' : undefined}>
            <Icon size={17} strokeWidth={1.8} /><span>{label}</span>{id !== 'translate' && <span className="mode-exp">Experimental</span>}
          </button>
        })}
      </div>
      <span className="mode-context">{state.connection === 'offline' ? 'Availability unverified' : state.capabilities ? state.capabilities.modes.simplify.available && state.capabilities.modes.explain.available ? 'Experimental modes available' : 'Experimental modes restricted' : 'Checking availability'}</span>
    </div>

    {experimental && <div className="notice experimental-notice"><CircleAlert size={20} /><div>
      <strong>{selected.label} is experimental</strong><p>{state.capabilities?.experimental_notice ?? 'Experimental outputs may change the source meaning. Check the original translation.'}</p>
      {!experimentalAvailable && <p>This mode is currently unavailable. Refresh the backend connection after enabling it.</p>}
      <label className="opt-in"><input type="checkbox" checked={state.optIn} onChange={event => state.setOptIn(event.target.checked)} disabled={busy || !experimentalAvailable} /> <span>I understand the risks and opt in to this request.</span></label>
    </div></div>}

    <div className="workspace-grid">
      <section className="text-panel source-panel" aria-labelledby="source-heading">
        <div className="panel-header"><div className="language-heading"><span className="language-indicator source-indicator">EN</span><div><h2 id="source-heading">English</h2><span>Source text</span></div></div>
          <div className="panel-actions"><Action label="Paste English text" onClick={() => void pasteSource()} disabled={busy}><ClipboardPaste size={17} /></Action>
            <Action label="Clear English text" onClick={() => { state.setSource(''); setFeedback('') }} disabled={busy || !state.source}><X size={18} /></Action></div></div>
        <textarea lang="en" aria-keyshortcuts="Control+Enter Meta+Enter" aria-labelledby="source-heading" aria-describedby={problem ? 'source-count source-error' : 'source-count'} aria-invalid={!!problem} placeholder="Type or paste English text here…" value={state.source} disabled={busy}
          onChange={event => { state.setSource(event.target.value); setFeedback('') }} onKeyDown={event => { if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') { event.preventDefault(); void state.submit() } }} />
        <div className="panel-footer"><span id="source-count" className={problem ? 'field-error' : ''}>{count.toLocaleString('en-US')} / {limit.toLocaleString('en-US')} characters</span><span className="muted-caption">English (EN)</span></div>
        {problem && <p id="source-error" className="input-error" role="alert">{problem}</p>}
      </section>

      <div className="generation-bar">
        <div className="job-status">
          <span className={`job-status-icon ${job?.state === 'completed' ? 'success-icon' : job?.state === 'failed' || state.lostJob ? 'failure-icon' : ''}`}>
            {busy ? <LoaderCircle size={18} className="spinner" /> : job?.state === 'completed' ? <Check size={18} /> : job?.state === 'failed' || state.lostJob ? <CircleAlert size={18} /> : <span className="idle-dot" />}
          </span>
          <div>
            <strong role="status">{status}</strong>
            {job ? <ElapsedTime key={job.job_id} job={job} lostJob={state.lostJob} /> : <span>Ctrl + Enter to generate</span>}
          </div>
        </div>
        <div className="generation-actions">
          {busy && <button className="secondary-button cancel-button" type="button" onClick={() => void state.cancel()} disabled={state.submitting || state.cancelling || !isActive(job)}><Square size={14} /> {state.cancelling ? 'Cancelling…' : 'Cancel'}</button>}
          <button className="primary-button generate-button" type="button" disabled={!canSubmit(state)} onClick={() => { setFeedback(''); void state.submit() }}>
            <Sparkles size={18} />{state.submitting ? 'Submitting…' : busy ? 'Generating…' : `Generate ${selected.noun}`}<ArrowRight size={17} />
          </button>
        </div>
      </div>

      <section className="text-panel output-panel" aria-labelledby="output-heading" aria-busy={busy}>
        <div className="panel-header"><div className="language-heading"><span className="language-indicator target-indicator" lang="hi">अ</span><div><h2 id="output-heading">Hindi <span lang="hi" className="hindi-label">हिन्दी</span></h2><span>{experimental ? `Experimental ${selected.noun}` : 'Translation'}</span></div></div>
          <div className="panel-actions"><Action label="Copy Hindi output" onClick={() => primary && void copyOutput(primary.text, 'Hindi output')} disabled={!primary}><Copy size={17} /></Action>
            <Action label="Download Hindi output" onClick={() => primary && downloadOutput(primary.text, `bhashaai-${job?.mode ?? state.mode}.txt`)} disabled={!primary}><ArrowDownToLine size={18} /></Action></div></div>
        <div className={`output-body ${!primary && !intermediate ? 'output-empty' : ''}`}>
          {primary ? <div className="result-stage">
            {job?.state === 'failed' || job?.state === 'cancelled' ? <span className="partial-label">{job.experimental ? 'Partial experimental output' : 'Available translation'}</span> : null}
            <p className="hindi-output" lang="hi">{primary.text}</p><StageWarnings stage={primary} /><StageDetails stage={primary} />
          </div> : <div className="empty-state">
            {busy ? <LoaderCircle className="spinner" size={34} strokeWidth={1.5} /> : <span className="empty-glyph" lang="hi">अ<span>।</span></span>}
            <strong>{busy ? status : job && (job.state === 'failed' || job.state === 'cancelled' || state.lostJob) ? 'No completed output' : 'Your Hindi output will appear here'}</strong>
            <p>{busy ? 'Local model execution may take a few minutes.' : job?.experimental ? 'The original translation remains separate.' : 'Enter English text and generate when ready.'}</p>
          </div>}
          {intermediate && <section className="intermediate" aria-label="Original Hindi translation"><div className="intermediate-heading"><div><span className="eyebrow">Original translation</span><h3>IndicTrans2 output</h3></div><div className="panel-actions"><Action label="Copy original translation" onClick={() => void copyOutput(intermediate.text, 'Original translation')}><Copy size={16} /></Action><Action label="Download original translation" onClick={() => downloadOutput(intermediate.text, 'bhashaai-original-translation.txt')}><ArrowDownToLine size={16} /></Action></div></div>
            <p className="hindi-output" lang="hi">{intermediate.text}</p><StageWarnings stage={intermediate} /><StageDetails stage={intermediate} /></section>}
        </div>
        <div className="panel-footer"><span className="muted-caption"><span className={`status-dot ${job?.state === 'completed' ? 'dot-online' : busy ? 'dot-active' : ''}`} />{job?.state === 'completed' ? 'Output available' : busy ? 'Processing locally' : 'Hindi (HI)'}</span><span className="muted-caption">{primary ? `${primary.metrics.output_tokens} tokens` : 'Devanagari'}</span></div>
      </section>
    </div>

    {job && <ExecutionTimings key={job.job_id} job={job} />}
    {state.jobError && <div className="notice job-notice" role="alert"><CircleAlert size={18} /><div><strong>{state.jobError.code === 'cancelled' ? 'Job cancelled' : 'Generation issue'}</strong><p>{state.jobError.message || errorMessage(state.jobError.code)}</p></div>{(state.connection === 'offline' || state.submissionUncertain) && <button className="secondary-button" onClick={() => void state.refreshConnection()}>{state.submissionUncertain ? 'Check backend' : 'Reconnect'}</button>}</div>}
    {state.pollError && <div className="notice job-notice" role="status"><CircleAlert size={18} /><div><strong>Status check interrupted</strong><p>{state.pollError.message} Status will be checked again while the job is active.</p></div><button className="secondary-button" onClick={state.retryStatus} disabled={state.cancelling}>Retry status</button></div>}
    {feedback && <div className="feedback" role="status"><span>{feedback}</span><Action label="Dismiss notification" onClick={() => setFeedback('')}><X size={15} /></Action></div>}
    <div className="research-footnote"><ShieldCheck size={17} /><p>{state.capabilities?.research_notice ?? 'Local research only. Semantic acceptance failed; 535 statistical audit decisions remain deferred.'}</p></div>
  </div>
}
