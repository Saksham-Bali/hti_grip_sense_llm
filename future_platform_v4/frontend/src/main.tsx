import React from 'react'
import ReactDOM from 'react-dom/client'
import './index.css'

// SPEC-GAP: @monaco-editor/react loads the Monaco editor from the jsDelivr CDN (like Pyodide), so the lab PC needs internet.
// One bundle: the monitor dashboard at /dashboard, the participant app everywhere else.
// v4: the backend says which protocol it runs (/api/health -> protocol). main_v4.py answers "v4"; the unchanged v3
// backend (main.py, started with scripts\start.ps1 -Protocol v3) has no protocol field, so the v3 pages load.
const isDashboard = location.pathname.replace(/\/+$/, '').endsWith('/dashboard')

async function backendProtocol(): Promise<string> {
  for (let i = 0; i < 20; i++) {
    try {
      const r = await fetch('/api/health', { cache: 'no-store' })
      if (r.ok) return (await r.json()).protocol || 'v3'
    } catch {
      /* backend still starting */
    }
    await new Promise((res) => setTimeout(res, 500))
  }
  return 'v4'
}

async function boot() {
  const root = ReactDOM.createRoot(document.getElementById('root')!)
  const protocol = await backendProtocol()
  if (isDashboard) {
    document.title = 'GripSense monitor'
    document.body.classList.add('dashboard-body')
    if (protocol === 'v4') {
      const { default: DashboardV4 } = await import('./v4/DashboardV4')
      root.render(<DashboardV4 />)
    } else {
      const { default: Dashboard } = await import('./Dashboard')
      root.render(<Dashboard />)
    }
  } else if (protocol === 'v4') {
    const { default: AppV4 } = await import('./v4/AppV4')
    root.render(<AppV4 />)
  } else {
    const { default: App } = await import('./App')
    root.render(<App />)
  }
}

boot()
