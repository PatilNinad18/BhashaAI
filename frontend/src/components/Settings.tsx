import { ArrowUpRight, CircleAlert, Cpu, Monitor, Moon, RefreshCw, ShieldCheck, Sun } from 'lucide-react'
import type { Theme, WorkspaceState } from '../store/workspace'

const THEMES = [{ key: 'light', label: 'Light', icon: Sun }, { key: 'dark', label: 'Dark', icon: Moon }, { key: 'system', label: 'System', icon: Monitor }] as const

export function Settings({ state }: { state: WorkspaceState }) {
  return <div className="settings-page page-shell">
    <header className="page-heading"><div><p className="eyebrow">Local configuration</p><h1>Settings</h1><p className="page-description">Manage this workspace and view the frozen backend capabilities.</p></div></header>
    <section className="settings-section"><div className="settings-section-title"><h2>Appearance</h2><p>Choose the theme for this session.</p></div><div className="theme-options" role="group" aria-label="Theme selection">
      {THEMES.map(({ key, label, icon: Icon }) => <button key={key} type="button" aria-pressed={state.theme === key} onClick={() => state.setTheme(key as Theme)} className={`theme-option ${state.theme === key ? 'theme-selected' : ''}`}><Icon size={21} /><span>{label}</span>{state.theme === key && <span className="theme-check" aria-hidden="true" />}</button>)}
    </div></section>
    <section className="settings-section"><div className="settings-section-title"><h2>Backend connection</h2><p>Requests use your local FastAPI service.</p></div><div className="settings-row"><div><span className="setting-label">API address</span><code className="api-address">{state.baseUrl}</code></div><span className={`connection-pill ${state.connection}`}><span className="status-dot" />{state.connection === 'online' ? 'Connected' : state.connection === 'checking' ? 'Checking' : 'Offline'}</span></div>
      {state.connectionError && <p className="settings-error" role="status"><CircleAlert size={16} />{state.connectionError.message}</p>}
      <div className="settings-actions"><button className="secondary-button" onClick={() => void state.refreshConnection()} disabled={state.connection === 'checking'}><RefreshCw size={16} /> Refresh connection</button>{state.docsUrl && <a className="secondary-button" href={state.docsUrl} target="_blank" rel="noreferrer"><ArrowUpRight size={16} /> API documentation</a>}</div>
    </section>
    <section className="settings-section"><div className="settings-section-title"><h2>Experimental availability</h2><p>Controlled by the backend, with explicit opt-in for each request.</p></div>
      {(['translate', 'simplify', 'explain'] as const).map(mode => <div className="settings-row" key={mode}><div><strong className="capitalize">{mode}</strong><p className="subtle-text">{mode === 'translate' ? 'Primary translation route' : 'Experimental Configuration B'}</p></div><span className={state.capabilities?.modes[mode].available ? 'availability available' : 'availability'}>{state.connection !== 'online' ? 'Unavailable to verify' : state.capabilities?.modes[mode].available ? 'Available' : 'Disabled'}</span></div>)}
      <p className="section-note">{state.capabilities?.experimental_notice ?? 'Experimental transformations may alter factual meaning. Review the original source and translation.'}</p>
    </section>
    <section className="settings-section"><div className="settings-section-title"><h2><Cpu size={19} /> Frozen model information</h2><p>Verified model settings are reported by the local API.</p></div>
      {state.models ? state.models.models.map(model => <details className="settings-model" key={model.id}><summary><div><strong>{model.model_id}</strong><span>{model.role === 'primary_translate' ? 'Primary Translate' : model.role === 'experimental_simplify_explain' ? 'Experimental B' : `Archived · ${model.id}`}</span></div><span className="subtle-tag">{model.precision.toUpperCase()}</span></summary><dl className="metadata-grid"><div className="metadata-wide"><dt>Revision</dt><dd className="break-all font-mono">{model.revision}</dd></div><div><dt>Prompt version</dt><dd>{model.prompt_version}</dd></div><div><dt>Adapter checkpoint</dt><dd>{model.adapter_step === null ? 'None' : `Step ${model.adapter_step}`}</dd></div>{model.adapter_sha256 && <div className="metadata-wide"><dt>Adapter SHA-256</dt><dd className="break-all font-mono">{model.adapter_sha256}</dd></div>}</dl></details>) : <p className="section-note">Connect to the backend to inspect exact model revisions and adapter information.</p>}
    </section>
    <section className="settings-section privacy-section"><div className="settings-section-title"><h2><ShieldCheck size={19} /> Privacy &amp; research</h2></div><p>Text and generated output are kept in memory for this session. No automatic persistent history, external analytics or telemetry is used.</p><p>{state.capabilities?.research_notice ?? 'Local research only. Semantic acceptance failed; 535 statistical audit decisions remain deferred.'}</p></section>
  </div>
}
