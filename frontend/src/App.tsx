import { useEffect, useState } from 'react'
import { FlaskConical, Languages, Moon, Settings2, ShieldAlert, Sun } from 'lucide-react'
import { motion, useReducedMotion } from 'framer-motion'
import { useStore } from 'zustand'
import { createApiClient } from './api/client'
import { createWorkspaceStore, type Theme, type WorkspaceStore } from './store/workspace'
import { Workspace } from './components/Workspace'
import { Research } from './components/Research'
import { Settings } from './components/Settings'

const store = createWorkspaceStore(createApiClient())
const NAV = [
  { id: 'workspace', label: 'Workspace', icon: Languages },
  { id: 'research', label: 'Research', icon: FlaskConical },
  { id: 'settings', label: 'Settings', icon: Settings2 },
] as const
type Page = (typeof NAV)[number]['id']

function currentPage(): Page {
  const hash = window.location.hash.replace(/^#\/?/, '')
  return hash === 'research' || hash === 'settings' ? hash : 'workspace'
}

function useTheme(theme: Theme) {
  const [systemDark, setSystemDark] = useState(() => window.matchMedia('(prefers-color-scheme: dark)').matches)
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const change = () => setSystemDark(media.matches)
    media.addEventListener('change', change)
    return () => media.removeEventListener('change', change)
  }, [])
  const dark = theme === 'dark' || (theme === 'system' && systemDark)
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    document.documentElement.style.colorScheme = dark ? 'dark' : 'light'
  }, [dark])
  return dark
}

export default function App({ workspaceStore = store }: { workspaceStore?: WorkspaceStore }) {
  const state = useStore(workspaceStore)
  const [page, setPage] = useState<Page>(currentPage)
  const dark = useTheme(state.theme)
  const reducedMotion = useReducedMotion()
  useEffect(() => workspaceStore.getState().mount(), [workspaceStore])
  useEffect(() => {
    const change = () => setPage(currentPage())
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    document.title = `BhashaAI — ${NAV.find(item => item.id === page)?.label}`
    if (document.activeElement?.closest('.main-nav, .brand')) {
      document.getElementById('main-content')?.focus()
    }
  }, [page])

  return <div className="app-layout">
    <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>Skip to main content</a>
    <aside className="sidebar">
      <a className="brand" href="#/workspace" aria-label="BhashaAI workspace"><span className="brand-mark" lang="hi">भ<span>.</span></span><span><strong>BhashaAI</strong><small>English → Hindi</small></span></a>
      <nav aria-label="Main navigation" className="main-nav">
        {NAV.map(({ id, label, icon: Icon }) => <a className={`nav-link ${page === id ? 'nav-active' : ''}`} key={id} href={`#/${id}`} aria-current={page === id ? 'page' : undefined}><Icon size={20} strokeWidth={1.8} /><span>{label}</span></a>)}
      </nav>
      <div className="sidebar-bottom"><div className="sidebar-note"><ShieldAlert size={19} strokeWidth={1.7} /><div><strong>Research workspace</strong><p>Semantic gate failed</p></div></div><span className="sidebar-version">BhashaAI · V1</span></div>
    </aside>
    <div className="main-layout">
      <header className="topbar"><span className="topbar-location">{NAV.find(item => item.id === page)?.label}</span><div className="topbar-actions"><button className={`connection-pill ${state.connection}`} onClick={() => void state.refreshConnection()} disabled={state.connection === 'checking'} title="Refresh local backend connection"><span className="status-dot" />{state.connection === 'checking' ? 'Checking backend' : state.connection === 'online' ? 'Backend connected' : 'Backend offline'}</button><button className="theme-toggle" type="button" aria-label={`Switch to ${dark ? 'light' : 'dark'} theme`} title={`Switch to ${dark ? 'light' : 'dark'} theme`} onClick={() => state.setTheme(dark ? 'light' : 'dark')}>{dark ? <Sun size={20} /> : <Moon size={20} />}</button></div></header>
      <main id="main-content" tabIndex={-1} className="main-content"><motion.div key={page} initial={reducedMotion ? false : { opacity: 0, y: 5 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: reducedMotion ? 0 : 0.18 }}>
        {page === 'workspace' ? <Workspace state={state} /> : page === 'research' ? <Research /> : <Settings state={state} />}
      </motion.div></main>
    </div>
  </div>
}
