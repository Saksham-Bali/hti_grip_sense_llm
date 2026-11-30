import { useEffect, useRef, useState } from 'react'
import { Socket } from '../ws'
import './v4.css'

// Researcher dashboard, protocol v4 (change #20, #21, #17G). Made for a phone (360 px and up).
// - FLAG is confirmed only after the server has recorded it (with its id); unconfirmed presses say so.
// - The condition of an exercise is never shown in real sessions (only DEV sessions have a debug toggle).
// - Backup key on any keyboard with this page or the participant page focused: Ctrl+Shift+Y.

const sock = new Socket('/ws/dashboard')

type Dash = {
  type: 'dash'
  server_now: number
  participant_online: boolean
  llm_keys: number
  revision: string
  fast_mode: boolean
  session: null | { pid: string; dev: boolean; ended: boolean; end_reason: string | null; data_dir: string | null; row: number | null; baseline: string; precheck: any }
  phase?: { kind: string; pos?: number; ends_at?: number | null; started_at?: number | null }
  exercise?: null | { pos: number; n: number; type: string; title: string; label: string; flags: number; help_requested: boolean; condition?: string; wrong_displayed?: number }
  plan?: { pos: number; item: string; condition: string }[]
}
type Api = {
  keys: { label: string; scope: string; status: string; cooldown_s: number; errors: number; latency_s: number | null }[]
  scopes: { scope: string; requests_today: number; tokens_today: number; rpd_left: number; tpd_left_est: number; tpm_left: number; rpd_left_header: number | null; cooldown_s: number; rate_limit_errors: number }[]
  limits: { rpm: number; rpd: number; tpm: number; tpd: number }
  session: { requests: number; tokens: number; rate_limits: number; errors: number }
  fallbacks: number
}
type Feat = { gaze_valid_pct: number | null; gaze_onscreen_pct: number | null; gaze_rate_hz: number | null; streams?: any[] }

const REASONS: [string, string][] = [
  ['complaint_aloud', 'Complaint about the assistant'],
  ['repeated_dissatisfaction', 'Repeated dissatisfaction'],
  ['other', 'Other clear sign'],
]

function fmt(s: number) {
  const v = Math.max(0, Math.round(s))
  return `${Math.floor(v / 60)}:${(v % 60).toString().padStart(2, '0')}`
}
const PHASE_NAMES: Record<string, string> = {
  instructions: 'Instructions', baseline: 'Baseline (60 s rest)', exercise: 'Exercise', transition: 'Exercise ending',
  checkin: 'Check-in', break: 'Break (not a baseline)', questionnaire: 'Questionnaire', debrief: 'Debrief', done: 'Done',
}

export default function DashboardV4() {
  const [online, setOnline] = useState(sock.online)
  const [d, setD] = useState<Dash | null>(null)
  const [api, setApi] = useState<Api | null>(null)
  const [feat, setFeat] = useState<Feat | null>(null)
  const [notices, setNotices] = useState<{ level: string; text: string; t: number }[]>([])
  const [reason, setReason] = useState<string | null>(null)
  const [flagMsg, setFlagMsg] = useState<{ ok: boolean | null; text: string } | null>(null)
  const [offset, setOffset] = useState(0)
  const [, setTick] = useState(0)
  const pending = useRef<{ id: string; timer: number } | null>(null)
  const [showApi, setShowApi] = useState(false)

  useEffect(() => {
    const off = sock.onStatus((v) => {
      setOnline(v)
      if (v) sock.send({ type: 'hello' })
    })
    setOnline(sock.online)
    return off
  }, [])
  useEffect(() => {
    const t = window.setInterval(() => setTick((x) => x + 1), 500)
    return () => window.clearInterval(t)
  }, [])

  useEffect(
    () =>
      sock.onMessage((m) => {
        if (m.type === 'dash') {
          setD(m)
          setOffset(m.server_now - Date.now() / 1000)
        } else if (m.type === 'api') setApi(m)
        else if (m.type === 'features') setFeat(m)
        else if (m.type === 'notice') setNotices((n) => [{ level: m.level, text: m.text, t: Date.now() }, ...n].slice(0, 5))
        else if (m.type === 'flag_ack') {
          if (pending.current && pending.current.id === m.client_id) {
            window.clearTimeout(pending.current.timer)
            pending.current = null
          }
          const at = new Date((m.at || Date.now() / 1000) * 1000).toLocaleTimeString()
          if (!m.ok) setFlagMsg({ ok: false, text: 'No session running: nothing recorded.' })
          else if (m.pos && m.count) setFlagMsg({ ok: true, text: `✓ Flag recorded · exercise ${m.pos} · ${at} · #${m.count} in this exercise` })
          else setFlagMsg({ ok: true, text: `✓ Flag recorded · ${at} · outside an exercise (${m.phase})` })
        }
      }),
    [],
  )

  const sendFlag = () => {
    if (!sock.online) {
      setFlagMsg({ ok: false, text: 'Not connected: flag NOT sent. Use Ctrl+Shift+Y on the laptop.' })
      return
    }
    const id = Math.random().toString(36).slice(2) + Date.now().toString(36)
    const timer = window.setTimeout(() => {
      if (pending.current?.id === id) {
        pending.current = null
        setFlagMsg({ ok: false, text: 'Not confirmed: check the connection and press again (repeats are recognised).' })
      }
    }, 3000)
    pending.current = { id, timer }
    setFlagMsg({ ok: null, text: 'Sending…' })
    sock.send({ type: 'flag', client_id: id, reason_code: reason })
    setReason(null)
  }

  // backup key on this page
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && !e.altKey && e.code === 'KeyY') {
        e.preventDefault()
        sendFlag()
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  })

  const s = d?.session
  const running = !!s && !s.ended
  const left = d?.phase?.ends_at ? d.phase.ends_at - (Date.now() / 1000 + offset) : null
  const gazeLow = feat && feat.gaze_rate_hz != null && (feat.gaze_rate_hz < 55 || (feat.gaze_valid_pct ?? 100) < 50)
  const gazeNone = !feat || feat.gaze_rate_hz == null
  const sc = api?.scopes || []
  const ex = d?.exercise

  return (
    <div className="v4d">
      <div className="v4d-top">
        <span className={'v4d-dot ' + (online ? 'ok' : 'bad')} /> {online ? 'Connected' : 'OFFLINE'}
        <span className="v4d-sep" />
        Participant page: <b className={d?.participant_online ? 'ok' : 'bad'}>{d?.participant_online ? 'connected' : 'not connected'}</b>
      </div>

      <div className="v4d-status">
        <div className="v4d-pid">{s ? s.pid : 'No session'} {s?.dev && <span className="v4d-pill">DEV</span>} {d?.fast_mode && <span className="v4d-pill warn">FAST TIMERS</span>}</div>
        {running ? (
          <div className="v4d-phase">
            {ex ? `Exercise ${ex.pos} of ${ex.n} · ${ex.type === 'code' ? 'Code' : 'MCQ'} · ${ex.label}` : PHASE_NAMES[d?.phase?.kind || ''] || d?.phase?.kind}
            {left !== null && <b className="v4d-time"> {fmt(left)}</b>}
          </div>
        ) : s?.ended ? (
          <div className="v4d-phase">Session ended ({s.end_reason}). Saved to {s.data_dir}</div>
        ) : (
          <div className="v4d-phase">Waiting for the participant to enter an ID and start.</div>
        )}
        {s && <div className="v4d-small">Baseline: {s.baseline === 'done' ? 'recorded ✓' : s.baseline}</div>}
      </div>

      <button className="v4d-flag" disabled={!online || !running} onClick={sendFlag}>
        FLAG FRUSTRATION
      </button>
      <div className="v4d-reasons">
        {REASONS.map(([k, label]) => (
          <button key={k} className={reason === k ? 'chosen' : ''} onClick={() => setReason(reason === k ? null : k)}>{label}</button>
        ))}
      </div>
      {flagMsg && <div className={'v4d-flagmsg ' + (flagMsg.ok === null ? '' : flagMsg.ok ? 'ok' : 'bad')}>{flagMsg.text}</div>}
      {ex && running && <div className="v4d-small">Flags in this exercise: {ex.flags}{ex.help_requested ? '' : ' · has not asked the assistant yet'}</div>}
      <details className="v4d-rubric">
        <summary>When to flag</summary>
        <p>Flag when you see clear frustration with the assistant: an explicit complaint about it (said aloud or typed), or repeated dissatisfaction after a wrong reply. Sighing, leaning back, looking away, fast typing or repeated Run clicks <b>on their own</b> are not enough. Pick a reason first if you can. Flags are notes: the system decides what happens.</p>
      </details>

      {notices.map((n) => (
        <div key={n.t} className={'v4d-notice ' + n.level}>{n.text}</div>
      ))}

      <section className="v4d-card">
        <h3>Before you start</h3>
        <div className={'v4d-row ' + (gazeNone ? 'bad' : gazeLow ? 'warn' : 'ok')}>
          Eye tracker: {gazeNone ? 'no gaze stream' : `${feat!.gaze_rate_hz} Hz · valid ${feat!.gaze_valid_pct ?? '–'}% · on screen ${feat!.gaze_onscreen_pct ?? '–'}%`}
        </div>
        <label className="v4d-row">
          <input type="checkbox" checked={!!s?.precheck?.ppg_started} disabled={!s}
            onChange={(e) => sock.send({ type: 'precheck', values: { ppg_started: e.target.checked } })} /> PPG app is recording (wrist band on, signal looks clean)
        </label>
        <div className={'v4d-row ' + (s?.precheck?.api_capacity ? (s.precheck.api_capacity.ok ? 'ok' : 'warn') : '')}>
          API: {d?.llm_keys ?? 0} key(s){s?.precheck?.api_capacity ? ` · about ${s.precheck.api_capacity.sessions_possible} full session(s) left today with a 30 % reserve` : ''}
        </div>
      </section>

      <section className="v4d-card">
        <h3 onClick={() => setShowApi((x) => !x)} className="v4d-click">API {showApi ? '▾' : '▸'} <span className="v4d-small">requests {api?.session.requests ?? 0} · fallbacks {api?.fallbacks ?? 0} · 429s {api?.session.rate_limits ?? 0}</span></h3>
        {showApi && api && (
          <>
            {api.keys.map((k) => (
              <div key={k.label} className={'v4d-row ' + (k.status === 'ok' || k.status === 'unused' ? 'ok' : 'warn')}>
                {k.label} ({k.scope}): {k.status}{k.cooldown_s ? ` · back in ${Math.round(k.cooldown_s)} s` : ''}{k.latency_s != null ? ` · ${k.latency_s} s` : ''}
              </div>
            ))}
            {sc.map((x) => (
              <div key={x.scope} className="v4d-row">
                Scope “{x.scope}”: today {x.requests_today} req / {Math.round(x.tokens_today / 1000)}k tok · left ≈ {x.rpd_left} req, {Math.round(x.tpd_left_est / 1000)}k tok (minute: {x.tpm_left} tok)
                {x.cooldown_s ? ` · rate-limited, ${Math.round(x.cooldown_s)} s` : ''}
              </div>
            ))}
            <div className="v4d-small">This session: {api.session.requests} requests, {api.session.tokens} tokens, {api.session.errors} errors. Keys sharing one Groq organization share one limit.</div>
          </>
        )}
      </section>

      <section className="v4d-card">
        <h3>Controls</h3>
        <div className="v4d-controls">
          <button disabled={!running || d?.phase?.kind !== 'exercise'} onClick={() => window.confirm('Skip the current exercise?') && sock.send({ type: 'skip_exercise' })}>Skip exercise</button>
          <button className="danger" disabled={!running} onClick={() => window.confirm('End the session now? (participant withdrew / emergency)') && sock.send({ type: 'end_session', reason: 'researcher' })}>End session</button>
        </div>
        {s?.dev && (
          <label className="v4d-row">
            <input type="checkbox" onChange={(e) => sock.send({ type: 'reveal', on: e.target.checked })} /> Show conditions (DEV sessions only, for testing)
          </label>
        )}
        {s?.dev && d?.plan && (
          <div className="v4d-small">{d.plan.map((p) => `${p.pos}:${p.item}=${p.condition}`).join(' · ')}{ex?.condition ? ` | now: ${ex.condition}, wrong shown ${ex.wrong_displayed}` : ''}</div>
        )}
      </section>
      <div className="v4d-small v4d-foot">v4 · {d?.revision}</div>
    </div>
  )
}
