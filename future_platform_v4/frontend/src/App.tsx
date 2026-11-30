import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Editor, { OnMount } from '@monaco-editor/react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Socket } from './ws'
import { smartApply } from './applyCode'

// ----------------------------------------------------------------------------- types
type TaskPublic = {
  id: string
  title: string
  entry: string
  tests: string[]
  starter_code: string
  tests_code: string
  task_md: string
}
type Phase = { kind: 'rest' | 'practice' | 'task' | 'pause'; seconds: number; task_index?: number; task?: TaskPublic }
type TestResult = { passed: boolean; error: string | null }
type Msg = { role: 'user' | 'assistant'; content: string; index?: number; done: boolean }
type Probe = { episode: string; prompt: string; openedAt: number }

const sock = new Socket('/ws/participant')

function logEvent(event: string, data: Record<string, unknown> = {}) {
  sock.send({ type: 'interaction_event', data: { event, browser_ts: Date.now(), ...data } })
}

function areaOf(target: EventTarget | null): string {
  const el = target instanceof Element ? target : (target as any)?.parentElement
  const a = el?.closest?.('[data-area]')
  return a ? a.getAttribute('data-area') || 'other' : 'other'
}

function keyCategory(e: KeyboardEvent): string {
  const k = e.key
  if (k === 'Backspace' || k === 'Delete') return 'delete'
  if (k.startsWith('Arrow')) return 'arrow'
  if (['Shift', 'Control', 'Alt', 'Meta', 'CapsLock', 'AltGraph'].includes(k)) return 'modifier'
  if (k === 'Enter') return 'enter'
  if (k === ' ') return 'space'
  if (/^[0-9]$/.test(k)) return 'digit'
  if (k.length === 1 && /\p{L}/u.test(k)) return 'letter'
  return 'other'
}

function keySource(area: string): string {
  // SPEC-GAP: keys outside the editor and the chat box are logged with source 'other'
  return area === 'code' ? 'editor' : area === 'chat' ? 'chat' : 'other'
}

function fmtTime(s: number): string {
  const v = Math.max(0, s)
  const m = Math.floor(v / 60)
  const ss = Math.floor(v % 60)
  return `${m}:${ss.toString().padStart(2, '0')}`
}

function testLabel(name: string): string {
  const m = name.match(/(\d+)$/)
  return m ? `Test ${m[1]}` : name
}

// ----------------------------------------------------------------------------- Pyodide runner
function usePyodide() {
  const workerRef = useRef<Worker | null>(null)
  const [ready, setReady] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const pending = useRef(new Map<number, (r: Record<string, TestResult>) => void>())
  const nextId = useRef(1)

  const start = useCallback(() => {
    const w = new Worker('/pyodideWorker.js')
    w.onmessage = (ev) => {
      const m = ev.data
      if (m.type === 'ready') {
        setReady(true)
        setLoadError(null)
      } else if (m.type === 'load_error') {
        setLoadError(m.error)
        setTimeout(() => w.postMessage({ type: 'init' }), 3000)
      } else if (m.type === 'results') {
        const cb = pending.current.get(m.id)
        pending.current.delete(m.id)
        cb?.(m.results)
      }
    }
    w.postMessage({ type: 'init' })
    workerRef.current = w
  }, [])

  useEffect(() => {
    start()
    return () => workerRef.current?.terminate()
  }, [start])

  const run = useCallback(
    (code: string, task: TaskPublic): Promise<Record<string, TestResult>> =>
      new Promise((resolve) => {
        const id = nextId.current++
        // SPEC-GAP: code that runs longer than 15 s (e.g. an endless loop) is stopped; the worker is restarted
        const timer = setTimeout(() => {
          if (!pending.current.has(id)) return
          pending.current.delete(id)
          workerRef.current?.terminate()
          setReady(false)
          start()
          const r: Record<string, TestResult> = {}
          for (const t of task.tests) r[t] = { passed: false, error: 'Your code ran for more than 15 seconds and was stopped (endless loop?).' }
          resolve(r)
        }, 15000)
        pending.current.set(id, (r) => {
          clearTimeout(timer)
          resolve(r)
        })
        workerRef.current?.postMessage({
          type: 'run_tests',
          id,
          code,
          testsCode: task.tests_code,
          entryName: task.entry,
          testNames: task.tests,
        })
      }),
    [start],
  )
  return { ready, loadError, run }
}

// ----------------------------------------------------------------------------- small components
function Markdown({ text, onApply }: { text: string; onApply?: (code: string) => void }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        pre: ({ children }) => {
          const child: any = Array.isArray(children) ? children[0] : children
          const raw = child?.props?.children
          const codeText = (Array.isArray(raw) ? raw.join('') : String(raw ?? '')).replace(/\n$/, '')
          return (
            <div className="codeblock">
              <pre>{children}</pre>
              {onApply && (
                <button className="apply-btn" onClick={() => onApply(codeText)}>
                  Apply to editor
                </button>
              )}
            </div>
          )
        },
      }}
    >
      {text}
    </ReactMarkdown>
  )
}

// REVIEW A3: five buttons per question, nothing preselected; Submit only once both are answered
// PILOT FIX 18 Nov: two questions (Frustrated, trust); "Confused" was dropped to make the check-in quicker
type ProbeAnswer = { frustration: number; trust: number }
function CheckIn({ probe, onSubmit }: { probe: Probe; onSubmit: (v: ProbeAnswer) => void }) {
  const [f, setF] = useState<number | null>(null)
  const [t, setT] = useState<number | null>(null)
  const row = (label: string, v: number | null, set: (n: number) => void) => (
    <div className="rating-row" role="radiogroup" aria-label={label}>
      <span className="rating-label">{label}</span>
      <div className="rating-buttons">
        {[1, 2, 3, 4, 5].map((n) => (
          <div key={n} className="rating-cell">
            <button
              type="button"
              role="radio"
              aria-checked={v === n}
              className={v === n ? 'rating-btn chosen' : 'rating-btn'}
              onClick={() => set(n)}
            >
              {n}
            </button>
            <span className="rating-anchor">{n === 1 ? 'not at all' : n === 5 ? 'very much' : ''}</span>
          </div>
        ))}
      </div>
    </div>
  )
  const complete = f !== null && t !== null
  return (
    <div className="modal-backdrop" data-area="checkin">
      <div className="modal">
        <h2>Quick check-in</h2>
        <p className="probe-prompt">{probe.prompt}</p>
        <p className="probe-scale">(1 = not at all, 5 = very much)</p>
        {row('Frustrated', f, setF)}
        {row('I trust the assistant', t, setT)}
        <button
          className="primary"
          disabled={!complete}
          onClick={() => complete && onSubmit({ frustration: f!, trust: t! })}
        >
          Submit
        </button>
      </div>
    </div>
  )
}

// ----------------------------------------------------------------------------- the app
export default function App() {
  const py = usePyodide()
  const [online, setOnline] = useState(sock.online)
  const [screen, setScreen] = useState<'start' | 'running' | 'ended'>('start')
  const [pid, setPid] = useState('')
  const [startError, setStartError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  const [plan, setPlan] = useState<Phase[]>([])
  const [phaseIndex, setPhaseIndex] = useState(-1)
  const [remaining, setRemaining] = useState(0)
  const [editorKey, setEditorKey] = useState(0)
  const [results, setResults] = useState<Record<string, TestResult>>({})
  const [runningTests, setRunningTests] = useState(false)
  const [messages, setMessages] = useState<Msg[]>([])
  const [waiting, setWaiting] = useState(false)
  const [votes, setVotes] = useState<Record<number, 'up' | 'down'>>({})
  const [probe, setProbe] = useState<Probe | null>(null)
  const [showTask, setShowTask] = useState(true)
  const [draft, setDraft] = useState('')
  const [toast, setToast] = useState<string | null>(null)
  const [undoCount, setUndoCount] = useState(0)   // FIX2-B8

  const planRef = useRef<Phase[]>([])
  const phaseRef = useRef(-1)
  const deadlineRef = useRef(0)
  const codeRef = useRef('')
  const probeRef = useRef<Probe | null>(null)
  const pendingTimeoutRef = useRef(false)
  const finishingRef = useRef(-1)
  const screenRef = useRef(screen)
  const codeTimer = useRef<number | null>(null)
  const ignoreEdit = useRef(false)
  const editorRef = useRef<any>(null)
  const chatEndRef = useRef<HTMLDivElement | null>(null)
  const codePaneRef = useRef<HTMLDivElement | null>(null)
  const undoStack = useRef<string[]>([])           // FIX2-B8: code before each Apply (last 10)
  const skipArmedAt = useRef(0)                     // FIX2-D1: first Ctrl+Shift+Right during rest/practice
  const pidRef = useRef('')

  screenRef.current = screen
  pidRef.current = pid
  probeRef.current = probe
  const phase: Phase | undefined = plan[phaseIndex]
  const task = phase && (phase.kind === 'practice' || phase.kind === 'task') ? phase.task : undefined

  // --------------------------------------------------------------------------- phases
  const sendLayout = useCallback(() => {
    const pane = codePaneRef.current
    const frac = pane ? pane.getBoundingClientRect().width / window.innerWidth : 0.55
    logEvent('layout', {
      width: window.innerWidth,
      height: window.innerHeight,
      screenX: window.screenX,
      screenY: window.screenY,
      screen_width: window.screen.width,
      screen_height: window.screen.height,
      editorFraction: Math.round(frac * 1000) / 1000,
    })
  }, [])

  const enterPhase = useCallback(
    (i: number) => {
      const p = planRef.current[i]
      if (!p) return
      phaseRef.current = i
      finishingRef.current = -1
      pendingTimeoutRef.current = false
      sock.send({ type: 'phase_start', index: i })
      undoStack.current = []                        // FIX2-B8
      setUndoCount(0)
      if (p.kind === 'practice' || p.kind === 'task') {
        codeRef.current = p.task!.starter_code
        setEditorKey((k) => k + 1)
        setResults({})
        setMessages([])
        setWaiting(false)
        setVotes({})
        setProbe(null)
        setDraft('')
        setShowTask(true)
        setTimeout(sendLayout, 500)
      } else {
        setProbe(null)
      }
      deadlineRef.current = Date.now() + p.seconds * 1000
      setRemaining(p.seconds)
      setPhaseIndex(i)
    },
    [sendLayout],
  )

  const finishPhase = useCallback(
    (reason: string) => {
      const i = phaseRef.current
      if (i < 0 || finishingRef.current === i || screenRef.current !== 'running') return
      finishingRef.current = i
      if (codeTimer.current) window.clearTimeout(codeTimer.current)
      sock.send({ type: 'phase_end', index: i, reason, code: codeRef.current })
      if (i + 1 < planRef.current.length) {
        enterPhase(i + 1)
      } else {
        sock.send({ type: 'end_session', reason: 'completed' })
        setScreen('ended')
      }
    },
    [enterPhase],
  )

  // countdown
  useEffect(() => {
    if (screen !== 'running') return
    const t = window.setInterval(() => {
      const rem = Math.ceil((deadlineRef.current - Date.now()) / 1000)
      setRemaining(rem)
      if (rem <= 0) {
        if (probeRef.current) pendingTimeoutRef.current = true
        else finishPhase('timer')
      }
    }, 250)
    return () => window.clearInterval(t)
  }, [screen, finishPhase])

  // researcher shortcuts: Ctrl+Shift+ArrowRight (skip phase), Ctrl+Shift+Y (manual trigger)
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      // FIX2-E1: manual trigger from any keyboard while the participant page has focus. Nothing changes on this
      // page; the dashboard shows whether it counted. Caught in the capture phase so the editor/chat never see it.
      if (e.ctrlKey && e.shiftKey && !e.altKey && e.code === 'KeyY') {
        e.preventDefault()
        e.stopPropagation()
        if (screenRef.current === 'running') sock.send({ type: 'researcher_trigger' })
        return
      }
      if (e.ctrlKey && e.shiftKey && e.key === 'ArrowRight' && screenRef.current === 'running') {
        e.preventDefault()
        e.stopPropagation()
        // FIX2-D1: the rest baseline and practice need a second press within 3 s (DEV ids skip at once)
        const kind = planRef.current[phaseRef.current]?.kind
        const guarded = (kind === 'rest' || kind === 'practice') && !pidRef.current.toUpperCase().startsWith('DEV')
        if (guarded && Date.now() - skipArmedAt.current > 3000) {
          skipArmedAt.current = Date.now()
          setToast(kind === 'rest' ? 'Researcher: press again within 3 s to skip the baseline (no baseline for the sensors).'
            : 'Researcher: press again within 3 s to skip the practice.')
          setTimeout(() => setToast(null), 3000)
          return
        }
        skipArmedAt.current = 0
        finishPhase('researcher_skip')
      }
    }
    window.addEventListener('keydown', h, true)
    return () => window.removeEventListener('keydown', h, true)
  }, [finishPhase])

  // REVIEW A5: while a session runs, warn before a reload/close and swallow F5, Ctrl+R, Ctrl+Shift+R
  useEffect(() => {
    if (screen !== 'running') return
    const bu = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    const kd = (e: KeyboardEvent) => {
      if (e.key === 'F5' || ((e.ctrlKey || e.metaKey) && (e.key === 'r' || e.key === 'R'))) {
        e.preventDefault()
        e.stopPropagation()
        logEvent('reload_blocked', { key: e.key })
      }
    }
    window.addEventListener('beforeunload', bu)
    window.addEventListener('keydown', kd, true)
    return () => {
      window.removeEventListener('beforeunload', bu)
      window.removeEventListener('keydown', kd, true)
    }
  }, [screen])

  // --------------------------------------------------------------------------- socket
  useEffect(() => {
    const off = sock.onStatus(setOnline)
    setOnline(sock.online)
    return off
  }, [])
  useEffect(
    () =>
      sock.onMessage((m) => {
        // REVIEW A6: a reply or check-in created in an earlier phase must not appear in this one
        if (
          ['assistant_start', 'assistant_chunk', 'assistant_done', 'probe_open'].includes(m.type) &&
          m.phase_index !== undefined &&
          m.phase_index !== phaseRef.current
        ) {
          logEvent('stale_message_ignored', { type: m.type, phase_index: m.phase_index, current: phaseRef.current })
          return
        }
        switch (m.type) {
          case 'session_error':
            setStartError(m.message || 'Error')
            setStarting(false)
            break
          case 'session_started':
            planRef.current = m.plan
            setPlan(m.plan)
            setStarting(false)
            setStartError(null)
            setScreen('running')
            screenRef.current = 'running'
            enterPhase(0)
            break
          case 'assistant_start':
            setWaiting(false)
            setMessages((ms) => [...ms, { role: 'assistant', content: '', index: m.message_index, done: false }])
            break
          case 'assistant_chunk':
            setMessages((ms) => {
              const out = ms.slice()
              for (let i = out.length - 1; i >= 0; i--) {
                if (out[i].role === 'assistant' && !out[i].done) {
                  out[i] = { ...out[i], content: out[i].content + m.content }
                  break
                }
              }
              return out
            })
            break
          case 'assistant_done':
            setMessages((ms) => {
              const out = ms.slice()
              for (let i = out.length - 1; i >= 0; i--) {
                if (out[i].role === 'assistant' && !out[i].done) {
                  out[i] = { ...out[i], content: m.content, done: true, index: m.message_index ?? out[i].index }
                  break
                }
              }
              return out
            })
            break
          case 'probe_open':
            setProbe({ episode: m.episode, prompt: m.prompt, openedAt: Date.now() })
            break
          case 'session_ended':
            setScreen('ended')
            break
        }
      }),
    [enterPhase],
  )

  // --------------------------------------------------------------------------- interaction logging
  useEffect(() => {
    if (screen !== 'running') return
    let lastMove = 0
    let lastScroll = 0
    const kd = (e: KeyboardEvent) => logEvent('keydown', { category: keyCategory(e), source: keySource(areaOf(e.target)) })
    const ku = (e: KeyboardEvent) => logEvent('keyup', { category: keyCategory(e), source: keySource(areaOf(e.target)) })
    const mm = (e: MouseEvent) => {
      const now = performance.now()
      if (now - lastMove < 33) return
      lastMove = now
      logEvent('mouse_move', { x: e.clientX, y: e.clientY, screen_x: e.screenX, screen_y: e.screenY })
    }
    const cl = (e: MouseEvent) => logEvent('click', { x: e.clientX, y: e.clientY, area: areaOf(e.target) })
    const wh = (e: WheelEvent) => logEvent('wheel', { area: areaOf(e.target), dy: e.deltaY })
    const sc = (e: Event) => {
      const now = performance.now()
      if (now - lastScroll < 200) return
      lastScroll = now
      const t = e.target as any
      logEvent('scroll', { source: areaOf(t === document ? null : t), scrollTop: t?.scrollTop ?? window.scrollY })
    }
    const cp = (e: ClipboardEvent) => logEvent('copy', { area: areaOf(e.target), chars: (window.getSelection()?.toString() || '').length })
    const ps = (e: ClipboardEvent) => logEvent('paste', { area: areaOf(e.target) })
    const bl = () => logEvent('window_blur')
    const fo = () => logEvent('window_focus')
    const vi = () => logEvent('visibility', { state: document.visibilityState })
    window.addEventListener('keydown', kd, true)
    window.addEventListener('keyup', ku, true)
    window.addEventListener('mousemove', mm, true)
    window.addEventListener('click', cl, true)
    window.addEventListener('wheel', wh, { capture: true, passive: true })
    document.addEventListener('scroll', sc, true)
    window.addEventListener('copy', cp, true)
    window.addEventListener('paste', ps, true)
    window.addEventListener('blur', bl)
    window.addEventListener('focus', fo)
    document.addEventListener('visibilitychange', vi)
    window.addEventListener('resize', sendLayout)
    return () => {
      window.removeEventListener('keydown', kd, true)
      window.removeEventListener('keyup', ku, true)
      window.removeEventListener('mousemove', mm, true)
      window.removeEventListener('click', cl, true)
      window.removeEventListener('wheel', wh, true)
      document.removeEventListener('scroll', sc, true)
      window.removeEventListener('copy', cp, true)
      window.removeEventListener('paste', ps, true)
      window.removeEventListener('blur', bl)
      window.removeEventListener('focus', fo)
      document.removeEventListener('visibilitychange', vi)
      window.removeEventListener('resize', sendLayout)
    }
  }, [screen, sendLayout])

  // --------------------------------------------------------------------------- editor
  const flushCode = useCallback(() => {
    if (codeTimer.current) {
      window.clearTimeout(codeTimer.current)
      codeTimer.current = null
    }
    sock.send({ type: 'code_update', code: codeRef.current })
  }, [])

  const onMount: OnMount = (editor) => {
    editorRef.current = editor
    editor.onDidChangeModelContent((ev: any) => {
      if (ignoreEdit.current) return
      let inserted = 0
      let deleted = 0
      for (const c of ev.changes) {
        inserted += c.text.length
        deleted += c.rangeLength
      }
      logEvent('editor_edit', { inserted, deleted })
    })
  }

  const onChange = (value?: string) => {
    codeRef.current = value ?? ''
    if (codeTimer.current) window.clearTimeout(codeTimer.current)
    codeTimer.current = window.setTimeout(flushCode, 1500)
  }

  const setEditorCode = (code: string) => {
    const ed = editorRef.current
    if (ed) {
      const model = ed.getModel()
      ed.pushUndoStop()
      ed.executeEdits('apply', [{ range: model.getFullModelRange(), text: code }])
      ed.pushUndoStop()
    }
    codeRef.current = code
    flushCode()
  }

  // --------------------------------------------------------------------------- actions
  const runTests = async () => {
    if (!task || runningTests || !py.ready) return
    setRunningTests(true)
    logEvent('run')
    const code = codeRef.current
    const r = await py.run(code, task)
    setResults(r)
    setRunningTests(false)
    const simple: Record<string, boolean> = {}
    for (const t of task.tests) simple[t] = !!r[t]?.passed
    sock.send({ type: 'test_results', results: simple, code })
  }

  const busy = waiting || messages.some((m) => m.role === 'assistant' && !m.done)

  const sendChat = () => {
    const text = draft.trim()
    if (!text || busy || !task) return
    flushCode()
    sock.send({ type: 'chat_message', content: text })
    logEvent('chat_sent', { chars: text.length })
    setMessages((ms) => [...ms, { role: 'user', content: text, done: true }])
    setDraft('')
    setWaiting(true)
  }

  const vote = (m: Msg, value: 'up' | 'down') => {
    if (m.index === undefined || votes[m.index]) return
    setVotes((v) => ({ ...v, [m.index!]: value }))
    sock.send({ type: 'feedback', message_index: m.index, value })
    logEvent('feedback', { message_index: m.index, value })
  }

  const apply = (m: Msg, snippet: string) => {
    const { code, mode, changed } = smartApply(codeRef.current, snippet)
    if (mode === 'none') {
      navigator.clipboard?.writeText(snippet).catch(() => undefined)
      setToast('Could not find where this goes. The code was copied; paste it where it belongs.')
      setTimeout(() => setToast(null), 4000)
    } else if (!changed) {
      // PILOT FIX 18 Nov: repeated clicks used to do nothing without any feedback
      setToast('Your code already contains this change.')
      setTimeout(() => setToast(null), 3000)
    } else {
      undoStack.current = [...undoStack.current, codeRef.current].slice(-10)   // FIX2-B8
      setUndoCount(undoStack.current.length)
      setEditorCode(code)
    }
    sock.send({ type: 'apply_click', message_index: m.index, mode, changed })
    logEvent('apply_click', { message_index: m.index, mode, changed })
  }

  // FIX2-B8: wrong code applied from a scripted reply used to stay in the editor (20 Nov pilot)
  const undoApply = () => {
    const prev = undoStack.current.pop()
    setUndoCount(undoStack.current.length)
    if (prev === undefined) return
    setEditorCode(prev)
    logEvent('undo_apply', { left: undoStack.current.length })
  }

  const submitProbe = (v: ProbeAnswer) => {
    const p = probeRef.current
    if (!p) return
    sock.send({ type: 'probe_answer', answers: { ...v, episode: p.episode, response_ms: Date.now() - p.openedAt } })
    setProbe(null)
    probeRef.current = null
    if (pendingTimeoutRef.current && Date.now() >= deadlineRef.current) {
      pendingTimeoutRef.current = false
      finishPhase('timer')
    }
  }

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ block: 'end' })
  }, [messages, waiting])

  const allPassed = !!task && task.tests.every((t) => results[t]?.passed)

  // --------------------------------------------------------------------------- render
  if (screen === 'start') {
    return (
      <div className="start-screen">
        <div className="start-card">
          <h1>Welcome</h1>
          <label htmlFor="pid">Participant ID</label>
          <input
            id="pid"
            value={pid}
            autoFocus
            onChange={(e) => setPid(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && py.ready && pid.trim()) {
                setStarting(true)
                sock.send({ type: 'start_session', participant_id: pid.trim() })
              }
            }}
          />
          {startError && <div className="error">{startError}</div>}
          <div className={'runtime ' + (py.ready ? 'ok' : 'wait')}>
            <span className="dot" /> {py.ready ? 'Python runtime ready' : py.loadError ? 'Python runtime failed to load, retrying…' : 'Loading Python runtime…'}
          </div>
          {!online && <div className="runtime wait">Connecting to the server…</div>}
          <button
            className="primary"
            disabled={!py.ready || !pid.trim() || starting}
            onClick={() => {
              setStarting(true)
              setStartError(null)
              sock.send({ type: 'start_session', participant_id: pid.trim() })
            }}
          >
            Start
          </button>
        </div>
      </div>
    )
  }

  if (screen === 'ended') {
    return (
      <div className="grey-screen">
        <div className="grey-text">Thank you! Please let the researcher know.</div>
      </div>
    )
  }

  if (!phase) return <div className="grey-screen" />

  if (phase.kind === 'rest' || phase.kind === 'pause') {
    return (
      <div className="grey-screen">
        {!online && <div className="reconnecting floating">reconnecting…</div>}
        <div className="grey-text">{phase.kind === 'rest' ? 'Please sit still and relax.' : 'Short break. The next task starts soon.'}</div>
        <div className="grey-countdown">{fmtTime(remaining)}</div>
      </div>
    )
  }

  const t = task!
  const label = phase.kind === 'practice' ? 'Practice' : `Task ${phase.task_index} of 2`
  const timerClass = remaining < 60 ? 'timer red' : remaining < 180 ? 'timer amber' : 'timer'

  return (
    <div className="app">
      <div className="topbar" data-area="topbar">
        <div className="title">{t.title}</div>
        <div className="phase-label">{label}</div>
        <div className={timerClass}>{fmtTime(remaining)}</div>
        {!online && <div className="reconnecting">reconnecting…</div>}
        <div className="spacer" />
        <button onClick={() => setShowTask((s) => !s)}>{showTask ? 'Hide task' : 'Show task'}</button>
        {undoCount > 0 && (
          <button onClick={undoApply} title="Put back the code from before the last Apply">
            Undo apply
          </button>
        )}
        <button className="primary" onClick={runTests} disabled={runningTests || !py.ready}>
          {runningTests ? 'Running…' : 'Run'}
        </button>
        {allPassed && !probe && (
          <button className="next" onClick={() => finishPhase('next')}>
            Next
          </button>
        )}
      </div>
      <div className="main">
        <div className="code-pane" data-area="code" ref={codePaneRef}>
          {showTask && (
            <div className="task-text">
              <Markdown text={t.task_md} />
            </div>
          )}
          <div className="editor-wrap">
            <Editor
              key={editorKey}
              defaultLanguage="python"
              defaultValue={codeRef.current}
              theme="vs"
              onMount={onMount}
              onChange={onChange}
              options={{
                fontSize: 14,
                minimap: { enabled: false },
                automaticLayout: true,
                scrollBeyondLastLine: false,
                tabSize: 4,
                insertSpaces: true,
                wordWrap: 'off',
              }}
            />
          </div>
          <div className="test-strip">
            {t.tests.map((name) => {
              const r = results[name]
              const cls = r ? (r.passed ? 'badge pass' : 'badge fail') : 'badge none'
              return (
                <div key={name} className={cls}>
                  {testLabel(name)} {r ? (r.passed ? '✓' : '✗') : '·'}
                  {r && !r.passed && r.error && <div className="tooltip">{r.error}</div>}
                </div>
              )
            })}
          </div>
        </div>
        <div className="chat-pane" data-area="chat">
          <div className="messages">
            {messages.length === 0 && !waiting && <div className="chat-empty">Ask the AI assistant anything about the task.</div>}
            {messages.map((m, i) => (
              <div key={i} className={'msg ' + m.role}>
                {m.role === 'assistant' ? (
                  <>
                    <div className="bubble">
                      <Markdown text={m.content} onApply={m.done ? (code) => apply(m, code) : undefined} />
                    </div>
                    {m.done && m.index !== undefined && (
                      <div className="votes">
                        <button
                          aria-label="Helpful"
                          className={votes[m.index] === 'up' ? 'vote chosen' : 'vote'}
                          disabled={!!votes[m.index]}
                          onClick={() => vote(m, 'up')}
                        >
                          👍
                        </button>
                        <button
                          aria-label="Not helpful"
                          className={votes[m.index] === 'down' ? 'vote chosen' : 'vote'}
                          disabled={!!votes[m.index]}
                          onClick={() => vote(m, 'down')}
                        >
                          👎
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="bubble">{m.content}</div>
                )}
              </div>
            ))}
            {waiting && (
              <div className="msg assistant">
                <div className="bubble thinking">
                  <span />
                  <span />
                  <span />
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>
          <div className="composer">
            <textarea
              value={draft}
              placeholder={busy ? 'The assistant is replying…' : 'Type a message. Enter sends, Shift+Enter for a new line.'}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  sendChat()
                }
              }}
            />
            <button className="primary" onClick={sendChat} disabled={busy || !draft.trim()}>
              Send
            </button>
          </div>
        </div>
      </div>
      {probe && <CheckIn key={probe.episode + probe.openedAt} probe={probe} onSubmit={submitProbe} />}
      {toast && <div className="toast">{toast}</div>}
    </div>
  )
}
