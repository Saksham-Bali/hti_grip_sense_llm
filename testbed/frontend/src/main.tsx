import React from 'react'
import ReactDOM from 'react-dom/client'
import './index.css'

// SPEC-GAP: @monaco-editor/react loads the Monaco editor from the jsDelivr CDN (like Pyodide), so the lab PC needs internet.
// SPEC-GAP: no webcam checkbox on the start screen; the researcher runs backend/webcam_recorder.py by hand when consented.
// One bundle: the monitor dashboard at /dashboard, the participant app everywhere else.
const isDashboard = location.pathname.replace(/\/+$/, '').endsWith('/dashboard')

async function boot() {
  const root = ReactDOM.createRoot(document.getElementById('root')!)
  if (isDashboard) {
    document.title = 'GripSense monitor'
    document.body.classList.add('dashboard-body')
    const { default: Dashboard } = await import('./Dashboard')
    root.render(<Dashboard />)
  } else {
    const { default: App } = await import('./App')
    root.render(<App />)
  }
}

boot()
