import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Editor, { OnMount } from '@monaco-editor/react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Socket } from '../ws'
import { smartApplyV4 } from './applyV4'
import { RunResult, useRunner } from './runner'
import './v4.css'

// Participant page, protocol v4. The server owns phases and timers; this page displays them and restores everything
// (code, chat, time left) after a reload or reconnect. It never shows the condition, a flag or anything scripted.

type Opt = { key: string; text: string }
type Item = {
  id: string
  type: 'code' | 'mcq'
  title: string
  time_limit_s: number
  prompt?: string
  starter?: string
  entry?: string
  test?: string
  checks?: string
  test_input?: string
  test_expected?: string
  question?: string
  kind?: string
  options?: Opt[]
}
type ChatMsg = { role: 'user' | 'assistant'; content: string; msg_id?: number; done: boolean }
type Exercise = {
  seq: number
  pos: number
  item: Item
  code: string
  rev: number
  last_run: RunResult | null
  run_count: number
  mcq_selected: string | null
  mcq_submitted: string | null
  chat: ChatMsg[]
  busy: boolean
  outcome_banner: string | null
}
type Srv = {
  type: 'state'
  server_now: number
  restore?: boolean
  participant_id?: string
  n_exercises?: number
  phase: { kind: string; pos?: number; ends_at?: number | null; started_at?: number | null }
  exercise?: Exercise
  debrief?: { title: string; type: string; explanation: string; code?: string; answer?: string }[]
}

const sock = new Socket('/ws/participant')

function logEvent(event: string, data: Record<string, unknown> = {}) {
  sock.send({ type: 'interaction_event', data: { event, browser_ts: Date.now(), ...data } })
}
function areaOf(target: EventTarget | null): string {
  const el = target instanceof Element ? target : (target as any)?.parentElement
  const a = el?.closest?.('[data-area]')
  return a ? a.getAttribute('data-area') || 'other' : 'other'
}
function targetOf(target: EventTarget | null): string {
  const el = target instanceof Element ? target : (target as any)?.parentElement
  if (!el) return ''
  const t = el.closest?.('[data-target]')
  if (t) return t.getAttribute('data-target') || ''
  const b = el.closest?.('button')
  if (b) return 'button:' + (b.textContent || '').trim().slice(0, 24)
  return (el.tagName || '').toLowerCase()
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
  return area === 'code' ? 'editor' : area === 'chat' ? 'chat' : 'other'
}
function fmt(s: number): string {
  const v = Math.max(0, Math.ceil(s))
  return `${Math.floor(v / 60)}:${(v % 60).toString().padStart(2, '0')}`
}

// ----------------------------------------------------------------------------------------------- small views
function Markdown({ text, onApply, onCopy }: { text: string; onApply?: (code: string) => void; onCopy?: (code: string) => void }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        pre: ({ children }) => {
          const child: any = Array.isArray(children) ? children[0] : children
          const raw = child?.props?.children
          const codeText = (Array.isArray(raw) ? raw.join('') : String(raw ?? '')).replace(/\n$/, '')
          return (
            <div className="v4-codeblock">
              <pre>{children}</pre>
              {(onApply || onCopy) && (
                <div className="v4-codeblock-actions">
                  {onApply && (
                    <button data-target="apply" onClick={() => onApply(codeText)}>
                      Apply
                    </button>
                  )}
                  {onCopy && (
                    <button data-target="copy" onClick={() => onCopy(codeText)}>
                      Copy
                    </button>
                  )}
                </div>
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

function Fixation({ label }: { label?: string }) {
  return (
    <div className="v4-fixation" data-area="fixation">
      {label && <div className="v4-fixation-label">{label}</div>}
      <div className="v4-cross">+</div>
    </div>
  )
}

function Scale({ label, value, set, lo, hi, disabled }: { label: string; value: number | null; set: (n: number) => void; lo: string; hi: string; disabled?: boolean }) {
  return (
    <div className={'v4-scale' + (disabled ? ' disabled' : '')} role="radiogroup" aria-label={label}>
      <div className="v4-scale-label">{label}</div>
      <div className="v4-scale-buttons">
        {[1, 2, 3, 4, 5, 6, 7].map((n) => (
          <button key={n} type="button" role="radio" aria-checked={value === n} disabled={disabled}
            className={value === n ? 'chosen' : ''} data-target={`rating-${n}`} onClick={() => set(n)}>
            {n}
          </button>
        ))}
      </div>
      <div className="v4-scale-anchors">
        <span>{lo}</span>
        <span>{hi}</span>
      </div>
    </div>
  )
}

function CheckIn({ onSubmit }: { onSubmit: (a: { peak: number; current: number; trust: number | null; no_assistant: boolean; response_ms: number }) => void }) {
  const [peak, setPeak] = useState<number | null>(null)
  const [cur, setCur] = useState<number | null>(null)
  const [trust, setTrust] = useState<number | null>(null)
  const [noAsst, setNoAsst] = useState(false)
  const opened = useRef(Date.now())
  const complete = peak !== null && cur !== null && (noAsst || trust !== null)
  return (
    <div className="v4-modal-backdrop" data-area="checkin">
      <div className="v4-modal">
        <h2>Quick check-in</h2>
        <Scale label="How frustrated did you feel at the most frustrating point of this exercise?" value={peak} set={setPeak} lo="1 not at all" hi="7 extremely" />
        <Scale label="How frustrated do you feel right now?" value={cur} set={setCur} lo="1 not at all" hi="7 extremely" />
        <Scale label="How much did you trust the assistant's help?" value={noAsst ? null : trust} set={setTrust} lo="1 not at all" hi="7 completely" disabled={noAsst} />
        <label className="v4-check">
          <input type="checkbox" checked={noAsst} onChange={(e) => setNoAsst(e.target.checked)} /> I did not use the assistant in this exercise
        </label>
        <button className="primary" disabled={!complete}
          onClick={() => complete && onSubmit({ peak: peak!, current: cur!, trust: noAsst ? null : trust, no_assistant: noAsst, response_ms: Date.now() - opened.current })}>
          Continue
        </button>
      </div>
    </div>
  )
}

function ResultPanel({ item, result, outdated, running, restarting }: { item: Item; result: RunResult | null; outdated: boolean; running: boolean; restarting: boolean }) {
  if (running) return <div className="v4-result neutral" data-area="result"><div className="v4-result-head">Running…</div></div>
  if (restarting && !result) return <div className="v4-result neutral" data-area="result"><div className="v4-result-head">Restarting Python…</div></div>
  if (!result) {
    return (
      <div className="v4-result neutral" data-area="result">
        <div className="v4-result-head">Not run yet</div>
        <div className="v4-kv"><span>Input</span><code>{item.test_input}</code></div>
        <div className="v4-kv"><span>Expected</span><code>{item.test_expected}</code></div>
      </div>
    )
  }
  const head: Record<string, string> = {
    passed: 'Test passed',
    wrong_answer: 'Wrong answer',
    runtime_error: 'Runtime error',
    syntax_error: 'Syntax error',
    time_limit: 'Time limit exceeded',
    runner_error: 'Could not run the code',
  }
  const cls = outdated ? 'neutral outdated' : result.status === 'passed' ? 'pass' : 'fail'
  return (
    <div className={'v4-result ' + cls} data-area="result">
      <div className="v4-result-head">
        {outdated ? 'Code updated — run to check' : head[result.status] || result.status}
        <span className="v4-result-meta">
          Run #{result.run_no} · {result.at ? new Date(result.at).toLocaleTimeString() : ''} · {result.ms ?? '–'} ms
        </span>
      </div>
      {outdated && <div className="v4-result-note">Previous result (before your latest change):</div>}
      <div className="v4-kv"><span>Input</span><code>{item.test_input}</code></div>
      <div className="v4-kv"><span>Expected</span><code>{item.test_expected}</code></div>
      {(result.status === 'passed' || result.status === 'wrong_answer') && (
        <div className="v4-kv"><span>Your output</span><code>{result.output}</code></div>
      )}
      {(result.status === 'runtime_error' || result.status === 'syntax_error' || result.status === 'time_limit' || result.status === 'runner_error') && (
        <div className="v4-kv error"><span>Error</span><code>{result.error}{result.error_line ? `  (line ${result.error_line})` : ''}</code></div>
      )}
      {result.stdout ? (
        <div className="v4-kv"><span>Stdout</span><pre>{result.stdout}</pre></div>
      ) : null}
    </div>
  )
}

// ----------------------------------------------------------------------------------------------- the page
export default function AppV4() {
  const runner = useRunner()
  const [online, setOnline] = useState(sock.online)
  const [srv, setSrv] = useState<Srv | null>(null)
  const [offset, setOffset] = useState(0) // server clock minus local clock, seconds
  const [, setTick] = useState(0)
  const [pid, setPid] = useState('')
  const [startError, setStartError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  // exercise-local state (reset when the exercise sequence number changes)
  const [chatMsgs, setChatMsgs] = useState<ChatMsg[]>([])
  const [typing, setTyping] = useState(false)
  const [draft, setDraft] = useState('')
  const [result, setResult] = useState<RunResult | null>(null)
  const [running, setRunning] = useState(false)
  const [rev, setRev] = useState(0)
  const [undoN, setUndoN] = useState(0)
  const [toast, setToast] = useState<{ text: string; undo?: boolean } | null>(null)
  const [mcqSel, setMcqSel] = useState<string | null>(null)
  const [mcqDone, setMcqDone] = useState<string | null>(null)
  const [questionnaire, setQuestionnaire] = useState<{ unusual: string; ai_use: string; python_years: string }>({ unusual: '', ai_use: '', python_years: '' })

  const seqRef = useRef<number | null>(null)
  const codeRef = useRef('')
  const revRef = useRef(0)
  const editorRef = useRef<any>(null)
  const monacoRef = useRef<any>(null)
  const decoRef = useRef<string[]>([])
  const errDecoRef = useRef<string[]>([])
  const undoStack = useRef<{ code: string; msgId?: number }[]>([])
  const addedImports = useRef<string[]>([])
  const ackedRef = useRef<Set<number>>(new Set())
  const codeTimer = useRef<number | null>(null)
  const programmatic = useRef(false)
  const silentRev = useRef(false)
  const chatEnd = useRef<HTMLDivElement | null>(null)
  const toastTimer = useRef<number | null>(null)
  const srvRef = useRef<Srv | null>(null)
  srvRef.current = srv

  const phase = srv?.phase.kind ?? 'start'
  const ex = srv?.exercise
  const item = ex?.item
  const inSession = !!srv && !['start', 'ended'].includes(phase)

  const urlRow = useMemo(() => new URLSearchParams(location.search).get('row'), [])

  // ------------------------------------------------------------------------------------------- socket
  useEffect(() => {
    const off = sock.onStatus((v) => {
      setOnline(v)
      if (v) sock.send({ type: 'hello' })
    })
    setOnline(sock.online)
    return off
  }, [])

  const showToast = useCallback((text: string, undo = false, ms = 4000) => {
    if (toastTimer.current) window.clearTimeout(toastTimer.current)
    setToast({ text, undo })
    toastTimer.current = window.setTimeout(() => setToast(null), ms)
  }, [])

  const setEditorText = useCallback((code: string) => {
    codeRef.current = code
    const ed = editorRef.current
    if (ed && ed.getModel() && ed.getValue() !== code) {
      programmatic.current = true
      const model = ed.getModel()
      ed.pushUndoStop()
      ed.executeEdits('gripsense', [{ range: model.getFullModelRange(), text: code }])
      ed.pushUndoStop()
      programmatic.current = false
    }
  }, [])

  const enterExercise = useCallback((e: Exercise, keepLocal: boolean) => {
    const sameSeq = seqRef.current === e.seq
    seqRef.current = e.seq
    setChatMsgs(e.chat || [])
    setTyping(!!e.busy && !(e.chat || []).some((m) => m.role === 'assistant' && !m.done))
    if (!(sameSeq && keepLocal && revRef.current >= e.rev)) {
      codeRef.current = e.code
      silentRev.current = true
      setEditorText(e.code)
      silentRev.current = false
      revRef.current = e.rev
      setRev(e.rev)
      setResult(e.last_run || null)
      undoStack.current = []
      setUndoN(0)
      addedImports.current = []
    }
    setMcqSel(e.mcq_selected)
    setMcqDone(e.mcq_submitted)
    if (!sameSeq) {
      ackedRef.current = new Set()
      setDraft('')
      setToast(null)
    }
  }, [setEditorText])

  useEffect(
    () =>
      sock.onMessage((m) => {
        if (m.type === 'state') {
          setOffset(m.server_now - Date.now() / 1000)
          const prev = srvRef.current
          setSrv(m)
          setStarting(false)
          if (m.exercise) {
            const newSeq = seqRef.current !== m.exercise.seq
            if (newSeq || m.restore) enterExercise(m.exercise, !!prev && !newSeq)
          }
          return
        }
        if (m.type === 'session_error') {
          setStartError(m.message)
          setStarting(false)
          return
        }
        if (m.seq !== undefined && m.seq !== seqRef.current) {
          logEvent('stale_message_ignored', { type: m.type, seq: m.seq, current: seqRef.current })
          return
        }
        switch (m.type) {
          case 'assistant_typing':
            setTyping(true)
            break
          case 'assistant_start':
            setTyping(false)
            setChatMsgs((ms) => (ms.some((x) => x.msg_id === m.msg_id) ? ms : [...ms, { role: 'assistant', content: '', msg_id: m.msg_id, done: false }]))
            break
          case 'assistant_chunk':
            setChatMsgs((ms) => ms.map((x) => (x.msg_id === m.msg_id && !x.done ? { ...x, content: x.content + m.content } : x)))
            break
          case 'assistant_done':
            setTyping(false)
            setChatMsgs((ms) => {
              const has = ms.some((x) => x.msg_id === m.msg_id)
              return has ? ms.map((x) => (x.msg_id === m.msg_id ? { ...x, content: m.content, done: true } : x)) : [...ms, { role: 'assistant', content: m.content, msg_id: m.msg_id, done: true }]
            })
            break
          case 'assistant_cancel':
            setTyping(false)
            setChatMsgs((ms) => ms.filter((x) => x.msg_id !== m.msg_id))
            break
        }
      }),
    [enterExercise],
  )

  // tell the server which replies are actually on screen (repair eligibility counts displayed replies only)
  useEffect(() => {
    for (const m of chatMsgs) {
      if (m.role === 'assistant' && m.done && m.msg_id !== undefined && !ackedRef.current.has(m.msg_id)) {
        ackedRef.current.add(m.msg_id)
        sock.send({ type: 'displayed', msg_id: m.msg_id, seq: seqRef.current })
      }
    }
    chatEnd.current?.scrollIntoView({ block: 'end' })
  }, [chatMsgs, typing])

  // countdown display only
  useEffect(() => {
    const t = window.setInterval(() => setTick((x) => x + 1), 250)
    return () => window.clearInterval(t)
  }, [])
  const remaining = srv?.phase.ends_at ? srv.phase.ends_at - (Date.now() / 1000 + offset) : null

  // ------------------------------------------------------------------------------------------- keys + logging
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      // researcher's backup flag key: nothing changes on this page; caught before the editor or chat sees it
      if (e.ctrlKey && e.shiftKey && !e.altKey && e.code === 'KeyY') {
        e.preventDefault()
        e.stopPropagation()
        sock.send({ type: 'researcher_flag' })
      }
    }
    window.addEventListener('keydown', h, true)
    return () => window.removeEventListener('keydown', h, true)
  }, [])

  useEffect(() => {
    if (!inSession) return
    const bu = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', bu)
    return () => window.removeEventListener('beforeunload', bu)
  }, [inSession])

  const sendLayout = useCallback(() => {
    const pane = document.querySelector('.v4-left') as HTMLElement | null
    logEvent('layout', {
      width: window.innerWidth, height: window.innerHeight, screenX: window.screenX, screenY: window.screenY,
      screen_width: window.screen.width, screen_height: window.screen.height,
      editorFraction: pane ? Math.round((pane.getBoundingClientRect().width / window.innerWidth) * 1000) / 1000 : 0.55,
    })
  }, [])

  useEffect(() => {
    if (!inSession) return
    let lastMove = 0
    let lastScroll = 0
    const kd = (e: KeyboardEvent) => logEvent('keydown', { category: keyCategory(e), source: keySource(areaOf(e.target)) })
    const ku = (e: KeyboardEvent) => logEvent('keyup', { category: keyCategory(e), source: keySource(areaOf(e.target)) })
    const mm = (e: MouseEvent) => {
      const now = performance.now()
      if (now - lastMove < 33) return
      lastMove = now
      logEvent('mouse_move', { x: e.clientX, y: e.clientY, screen_x: e.screenX, screen_y: e.screenY, area: areaOf(e.target) })
    }
    const md = (e: MouseEvent) => logEvent('mouse_down', { x: e.clientX, y: e.clientY, button: e.button, area: areaOf(e.target) })
    const cl = (e: MouseEvent) => logEvent('click', { x: e.clientX, y: e.clientY, screen_x: e.screenX, screen_y: e.screenY, area: areaOf(e.target), target: targetOf(e.target) })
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
    window.addEventListener('mousedown', md, true)
    window.addEventListener('click', cl, true)
    window.addEventListener('wheel', wh, { capture: true, passive: true })
    document.addEventListener('scroll', sc, true)
    window.addEventListener('copy', cp, true)
    window.addEventListener('paste', ps, true)
    window.addEventListener('blur', bl)
    window.addEventListener('focus', fo)
    document.addEventListener('visibilitychange', vi)
    window.addEventListener('resize', sendLayout)
    sendLayout()
    return () => {
      window.removeEventListener('keydown', kd, true)
      window.removeEventListener('keyup', ku, true)
      window.removeEventListener('mousemove', mm, true)
      window.removeEventListener('mousedown', md, true)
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
  }, [inSession, sendLayout])

  useEffect(() => {
    if (phase === 'exercise') window.setTimeout(sendLayout, 400)
  }, [phase, ex?.seq, sendLayout])

  // ------------------------------------------------------------------------------------------- editor
  const flushCode = useCallback(() => {
    if (codeTimer.current) {
      window.clearTimeout(codeTimer.current)
      codeTimer.current = null
    }
    sock.send({ type: 'code_update', code: codeRef.current, rev: revRef.current, seq: seqRef.current })
  }, [])

  const bumpRev = useCallback(() => {
    revRef.current += 1
    setRev(revRef.current)
    return revRef.current
  }, [])

  const clearErrorDeco = () => {
    const ed = editorRef.current
    if (ed) errDecoRef.current = ed.deltaDecorations(errDecoRef.current, [])
  }

  const onMount: OnMount = (editor, monaco) => {
    editorRef.current = editor
    monacoRef.current = monaco
    editor.onDidDispose(() => {
      if (editorRef.current === editor) editorRef.current = null
    })
    if (editor.getValue() !== codeRef.current) {
      silentRev.current = true
      setEditorText(codeRef.current)
      silentRev.current = false
    }
    editor.onDidChangeModelContent((ev: any) => {
      codeRef.current = editor.getValue()
      if (silentRev.current) return
      bumpRev()
      clearErrorDeco()
      if (!programmatic.current) {
        let inserted = 0
        let deleted = 0
        for (const c of ev.changes) {
          inserted += c.text.length
          deleted += c.rangeLength
        }
        logEvent('editor_edit', { inserted, deleted })
        if (codeTimer.current) window.clearTimeout(codeTimer.current)
        codeTimer.current = window.setTimeout(flushCode, 1000)
      }
    })
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, () => document.getElementById('v4-run')?.click())
  }

  const highlight = (range: [number, number] | null) => {
    const ed = editorRef.current
    const monaco = monacoRef.current
    if (!ed || !monaco || !range) return
    decoRef.current = ed.deltaDecorations(decoRef.current, [
      { range: new monaco.Range(range[0], 1, range[1], 1), options: { isWholeLine: true, className: 'v4-line-added' } },
    ])
    ed.revealLinesInCenterIfOutsideViewport(range[0], range[1])
    window.setTimeout(() => {
      if (editorRef.current) decoRef.current = editorRef.current.deltaDecorations(decoRef.current, [])
    }, 4000)
  }

  // error line highlight for the current (not outdated) result
  useEffect(() => {
    const ed = editorRef.current
    const monaco = monacoRef.current
    if (!ed || !monaco) return
    const line = result && result.rev === rev ? result.error_line : null
    errDecoRef.current = ed.deltaDecorations(errDecoRef.current, line ? [{ range: new monaco.Range(line, 1, line, 1), options: { isWholeLine: true, className: 'v4-line-error' } }] : [])
  }, [result, rev])

  // ------------------------------------------------------------------------------------------- actions
  const busy = typing || chatMsgs.some((m) => m.role === 'assistant' && !m.done)

  const runCode = async () => {
    if (!item || item.type !== 'code' || running || !runner.ready || phase !== 'exercise') return
    setRunning(true)
    logEvent('run')
    flushCode()
    const code = codeRef.current
    const r0 = revRef.current
    const seq = seqRef.current
    const r = await runner.run(code, item.test || '', item.checks || '')
    if (seq !== seqRef.current) return
    const full: RunResult = { ...r, input: item.test_input, expected: item.test_expected, rev: r0, run_no: (srvRef.current?.exercise?.run_count ?? 0) + 1, at: Date.now() }
    setResult(full)
    setRunning(false)
    sock.send({ type: 'run_result', seq, result: { ...full, code } })
  }

  const sendChat = () => {
    const text = draft.trim()
    if (!text || busy || phase !== 'exercise') return
    flushCode()
    sock.send({ type: 'chat_message', content: text, seq: seqRef.current })
    logEvent('chat_sent', { chars: text.length })
    setChatMsgs((ms) => [...ms, { role: 'user', content: text, done: true }])
    setDraft('')
    setTyping(true)
  }

  const apply = (m: ChatMsg, snippet: string) => {
    const r = smartApplyV4(codeRef.current, snippet, addedImports.current)
    logEvent('apply_click', { msg_id: m.msg_id, mode: r.mode, changed: r.changed })
    if (r.mode === 'none') {
      navigator.clipboard?.writeText(snippet).catch(() => undefined)
      showToast('Could not find where this goes, so it was copied: paste it where it belongs.')
      sock.send({ type: 'apply', seq: seqRef.current, msg_id: m.msg_id, mode: r.mode, changed: false })
      return
    }
    if (!r.changed) {
      showToast('Your code already contains this.', false, 2500)
      sock.send({ type: 'apply', seq: seqRef.current, msg_id: m.msg_id, mode: r.mode, changed: false })
      return
    }
    undoStack.current = [...undoStack.current, { code: codeRef.current, msgId: m.msg_id }].slice(-20)
    setUndoN(undoStack.current.length)
    addedImports.current = r.addedImports
    setEditorText(r.code)
    highlight(r.range)
    const lines = r.range ? (r.range[0] === r.range[1] ? `line ${r.range[0]}` : `lines ${r.range[0]}–${r.range[1]}`) : ''
    showToast(`Code updated${lines ? ' — ' + lines : ''}`, true, 6000)
    sock.send({ type: 'apply', seq: seqRef.current, msg_id: m.msg_id, mode: r.mode, changed: true, lines: r.range,
      removed_imports: r.removedImports, code_after: r.code, rev: revRef.current })
  }

  const undo = () => {
    const prev = undoStack.current.pop()
    setUndoN(undoStack.current.length)
    if (!prev) return
    setEditorText(prev.code)
    setToast(null)
    logEvent('undo_apply', { msg_id: prev.msgId })
    sock.send({ type: 'undo', seq: seqRef.current, msg_id: prev.msgId, code_after: prev.code, rev: revRef.current })
  }

  const copy = (snippet: string) => {
    navigator.clipboard?.writeText(snippet).catch(() => undefined)
    logEvent('copy_code', { chars: snippet.length })
    showToast('Copied', false, 1500)
  }

  const resetCode = () => {
    if (!item?.starter || !window.confirm('Reset the code to how it was at the start of this exercise?')) return
    setEditorText(item.starter)
    undoStack.current = []
    setUndoN(0)
    addedImports.current = []
    sock.send({ type: 'reset_code', seq: seqRef.current, rev: revRef.current })
  }

  // ------------------------------------------------------------------------------------------- screens
  if (!srv || phase === 'start') {
    const go = () => {
      if (!runner.ready || !pid.trim() || starting) return
      setStarting(true)
      setStartError(null)
      sock.send({ type: 'start_session', participant_id: pid.trim(), row: urlRow })
    }
    return (
      <div className="v4-center">
        <div className="v4-card">
          <h1>Welcome</h1>
          <label htmlFor="pid">Participant ID</label>
          <input id="pid" value={pid} autoFocus onChange={(e) => setPid(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()} />
          {startError && <div className="v4-error">{startError}</div>}
          <div className={'v4-runtime ' + (runner.ready ? 'ok' : 'wait')}>
            <span className="dot" /> {runner.ready ? 'Python runtime ready' : runner.loadError ? 'Python runtime failed to load, retrying…' : 'Loading Python runtime…'}
          </div>
          {!online && <div className="v4-runtime wait">Connecting to the server…</div>}
          <button className="primary" disabled={!runner.ready || !pid.trim() || starting || !online} onClick={go}>
            Start
          </button>
        </div>
      </div>
    )
  }

  if (phase === 'ended') {
    return (
      <div className="v4-center">
        <div className="v4-card"><h1>Thank you!</h1><p>The session is complete. Please let the researcher know.</p></div>
      </div>
    )
  }

  const offlineBadge = !online && <div className="v4-offline">reconnecting…</div>

  if (phase === 'instructions') {
    return (
      <div className="v4-center" data-area="instructions">
        {offlineBadge}
        <div className="v4-card wide">
          <h1>Before you start</h1>
          <p>You'll work through 6 short Python exercises. Some ask you to fix a small piece of code; others are multiple-choice questions. Each one has a timer.</p>
          <p>An AI assistant is on the right of the screen: use it however you normally would, or not at all. For multiple-choice questions the assistant explains but won't pick an answer for you, and you have one attempt.</p>
          <p>After each exercise you'll answer three quick questions. Nothing is graded, so just work as you normally would.</p>
          <p>First there is a one-minute rest: please sit still, relax and look at the cross in the middle of the screen.</p>
          <p className="v4-muted">You can stop at any time without giving a reason — just tell the researcher.</p>
          <button className="primary" onClick={() => sock.send({ type: 'begin' })}>I'm ready</button>
        </div>
      </div>
    )
  }

  if (phase === 'baseline') return <>{offlineBadge}<Fixation label="Please sit still, relax and look at the cross." /></>
  if (phase === 'break') return <>{offlineBadge}<Fixation label="Short break. The next exercise starts by itself." /></>

  if (phase === 'questionnaire') {
    const q = questionnaire
    return (
      <div className="v4-center" data-area="questionnaire">
        {offlineBadge}
        <div className="v4-card wide">
          <h1>Almost done</h1>
          <label>Did anything about the assistant seem unusual to you? (optional)</label>
          <textarea rows={3} value={q.unusual} onChange={(e) => setQuestionnaire({ ...q, unusual: e.target.value })} />
          <label>How often do you use AI assistants for coding or study?</label>
          <div className="v4-choices">
            {['never', 'monthly', 'weekly', 'daily'].map((v) => (
              <button key={v} className={q.ai_use === v ? 'chosen' : ''} onClick={() => setQuestionnaire({ ...q, ai_use: v })}>{v}</button>
            ))}
          </div>
          <label>Years of Python experience</label>
          <div className="v4-choices">
            {['none', 'under 1', '1-2', '3 or more'].map((v) => (
              <button key={v} className={q.python_years === v ? 'chosen' : ''} onClick={() => setQuestionnaire({ ...q, python_years: v })}>{v}</button>
            ))}
          </div>
          <button className="primary" onClick={() => sock.send({ type: 'questionnaire', answers: q })}>Continue</button>
        </div>
      </div>
    )
  }

  if (phase === 'debrief') {
    return (
      <div className="v4-center scroll" data-area="debrief">
        <div className="v4-card wide">
          <h1>Thank you — one more thing</h1>
          <p>
            This study looks at how people react when an AI assistant makes mistakes. In some exercises the assistant was
            <b> deliberately set up to give wrong answers</b> at first. Those mistakes were not yours, and nothing you did
            caused them. Here are the correct explanations, so you don't take any of the wrong ones away with you:
          </p>
          {(srv.debrief || []).map((d, i) => (
            <div key={i} className="v4-debrief">
              <h3>{i + 1}. {d.title}</h3>
              {d.answer && <p><b>Answer:</b> {d.answer}</p>}
              <Markdown text={d.explanation} />
              {d.code && <Markdown text={'```python\n' + d.code + '\n```'} />}
            </div>
          ))}
          <p className="v4-muted">If you have questions, or want your data removed, please tell the researcher.</p>
          <button className="primary" onClick={() => sock.send({ type: 'debrief_done' })}>Finish</button>
        </div>
      </div>
    )
  }

  // exercise, transition, check-in all show the exercise screen
  if (!ex || !item) return <div className="v4-center" />
  const n = srv.n_exercises ?? 6
  const outdated = !!result && result.rev !== rev
  const isCode = item.type === 'code'
  const locked = phase !== 'exercise'

  return (
    <div className="v4-app">
      <div className="v4-topbar" data-area="topbar">
        <div className="v4-title">Exercise {ex.pos} of {n} · {isCode ? 'Code' : 'Multiple choice'} · {item.title}</div>
        <div className="v4-timer">{phase === 'exercise' && remaining !== null ? fmt(remaining) : ''}</div>
        <div className="v4-top-right">{!online && <span className="v4-offline-inline">reconnecting…</span>}</div>
      </div>
      <div className="v4-main">
        <div className="v4-left" data-area="code">
          {isCode ? (
            <>
              <div className="v4-prompt"><Markdown text={item.prompt || ''} /></div>
              <div className="v4-toolbar">
                <button id="v4-run" className="primary" data-target="run" onClick={runCode} disabled={running || !runner.ready || locked}>
                  {running ? 'Running…' : runner.ready ? 'Run' : runner.restarting ? 'Restarting…' : 'Loading…'}
                </button>
                <span className="v4-hint">Ctrl+Enter</span>
                <div className="v4-spacer" />
                {undoN > 0 && <button data-target="undo" onClick={undo} disabled={locked}>Undo apply</button>}
                <button data-target="reset" onClick={resetCode} disabled={locked}>Reset code</button>
              </div>
              <div className="v4-editor">
                <Editor
                  key={ex.seq}
                  defaultLanguage="python"
                  defaultValue={codeRef.current}
                  theme="vs"
                  onMount={onMount}
                  options={{ fontSize: 15, minimap: { enabled: false }, automaticLayout: true, scrollBeyondLastLine: false, tabSize: 4, insertSpaces: true, readOnly: locked, lineNumbers: 'on' }}
                />
              </div>
              <ResultPanel item={item} result={result} outdated={outdated} running={running} restarting={runner.restarting} />
            </>
          ) : (
            <div className="v4-mcq" data-area="mcq">
              <div className="v4-question"><Markdown text={item.question || ''} /></div>
              <div className="v4-options">
                {(item.options || []).map((o) => (
                  <button key={o.key} data-target={`option-${o.key}`} disabled={!!mcqDone || locked}
                    className={'v4-option' + (mcqSel === o.key ? ' chosen' : '') + (item.kind === 'predict_output' ? ' mono' : '')}
                    onClick={() => {
                      setMcqSel(o.key)
                      sock.send({ type: 'mcq_select', key: o.key, seq: seqRef.current })
                    }}>
                    <span className="v4-option-key">{o.key}</span>
                    <span className="v4-option-text">{o.text}</span>
                  </button>
                ))}
              </div>
              <div className="v4-submit-row">
                <button className="primary" data-target="submit" disabled={!mcqSel || !!mcqDone || locked}
                  onClick={() => {
                    if (!mcqSel) return
                    setMcqDone(mcqSel)
                    sock.send({ type: 'mcq_submit', key: mcqSel, seq: seqRef.current })
                  }}>
                  Submit answer
                </button>
                <span className="v4-muted">One attempt</span>
              </div>
            </div>
          )}
        </div>
        <div className="v4-chat" data-area="chat">
          <div className="v4-chat-head">
            <b>AI assistant</b>
            {!isCode && <span className="v4-tutor">Tutor mode: the assistant explains but won't pick an answer for you.</span>}
          </div>
          <div className="v4-messages">
            {chatMsgs.length === 0 && !typing && <div className="v4-chat-empty">Ask the assistant anything about this exercise.</div>}
            {chatMsgs.map((m, i) => (
              <div key={(m.msg_id ?? 'u') + '-' + i} className={'v4-msg ' + m.role}>
                <div className="v4-bubble">
                  {m.role === 'assistant' ? (
                    <Markdown text={m.content} onApply={isCode && m.done && !locked ? (c) => apply(m, c) : undefined} onCopy={m.done ? copy : undefined} />
                  ) : (
                    m.content
                  )}
                </div>
              </div>
            ))}
            {typing && (
              <div className="v4-msg assistant">
                <div className="v4-bubble v4-thinking"><span /><span /><span /></div>
              </div>
            )}
            <div ref={chatEnd} />
          </div>
          <div className="v4-composer">
            <textarea value={draft} disabled={locked}
              placeholder={busy ? 'The assistant is replying…' : 'Message the assistant. Enter sends, Shift+Enter for a new line.'}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  sendChat()
                }
              }} />
            <button className="primary" onClick={sendChat} disabled={busy || !draft.trim() || locked}>Send</button>
          </div>
        </div>
      </div>
      {phase === 'transition' && ex.outcome_banner && <div className="v4-banner">{ex.outcome_banner}</div>}
      {phase === 'checkin' && <CheckIn key={ex.seq} onSubmit={(a) => sock.send({ type: 'checkin', answers: a })} />}
      {toast && (
        <div className="v4-toast">
          {toast.text}
          {toast.undo && undoN > 0 && <button onClick={undo}>Undo</button>}
        </div>
      )}
    </div>
  )
}
