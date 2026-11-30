import { useEffect, useRef, useState } from 'react'
import { Socket } from './ws'

// Monitor dashboard for the researcher (spec 8). It never shows which episodes are repair episodes.

type Signal = { value: number | null; z: number | null; baseline_n?: number }
type Stream = {
  key: string
  name: string | null
  type: string | null
  source: string | null
  live: boolean
  rate_hz: number | null
  nominal_hz: number | null
  samples_total: number | null
  samples_recorded?: number | null
  seconds_since_last: number | null
}
function streamsByKeyOf(f: { streams?: Stream[] } | null | undefined): Record<string, Stream> {
  const out: Record<string, Stream> = {}
  for (const st of f?.streams || []) out[st.key] = st
  return out
}

type Features = {
  t: number
  calibrating: boolean
  collecting: boolean
  signals: Record<string, Signal>
  high_signals: number
  rule: boolean
  z_threshold: number
  min_signals: number
  streams: Stream[]
  counters: Record<string, number>
  ecg_wave: (number | null)[]
  gaze_side: 'code' | 'chat' | null
  gaze_valid_pct: number | null
  gaze_onscreen_pct?: number | null   // FIX2-C1
  gaze_rate_hz?: number | null
  session_running?: boolean
  phase?: string | null
}

const SIGNALS: { key: string; title: string; unit: string; stream?: string }[] = [
  { key: 'hr', title: 'Heart rate (ECG)', unit: 'bpm', stream: 'ecg' },
  { key: 'gaze', title: 'Gaze switches code ↔ chat', unit: 'per 20 s', stream: 'gaze' },
  { key: 'typing', title: 'Typing: deletions, bursts, rewrites', unit: 'score' },
  { key: 'mouse', title: 'Mouse speed', unit: 'px/s' },
]
const SPARK_POINTS = 45 // 90 s at one update per 2 s
const HIDDEN_KEYS = new Set(['type', 'event', 'lsl_timestamp', 'unix_time', 'phase', 'task', 'repair', 'snapshot', 'injected_text', 'full_text'])

const sock = new Socket('/ws/dashboard')

function fmtTime(s: number): string {
  const v = Math.max(0, Math.round(s))
  return `${Math.floor(v / 60)}:${(v % 60).toString().padStart(2, '0')}`
}

function Sparkline({ values, threshold }: { values: (number | null)[]; threshold: number }) {
  const W = 260
  const H = 56
  const nums = values.filter((v): v is number => v !== null)
  const lo = Math.min(-1, ...nums, threshold) - 0.5
  const hi = Math.max(threshold + 1, ...nums) + 0.5
  const y = (v: number) => H - ((v - lo) / (hi - lo)) * H
  const x = (i: number) => (i / (SPARK_POINTS - 1)) * W
  const offset = SPARK_POINTS - values.length
  let d = ''
  values.forEach((v, i) => {
    if (v === null) return
    const px = x(i + offset)
    d += (d && values[i - 1] !== null ? 'L' : 'M') + px.toFixed(1) + ',' + y(v).toFixed(1)
  })
  return (
    <svg className="spark" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
      <line x1={0} x2={W} y1={y(0)} y2={y(0)} className="spark-zero" />
      <line x1={0} x2={W} y1={y(threshold)} y2={y(threshold)} className="spark-thr" />
      <path d={d} className="spark-line" />
    </svg>
  )
}

function EcgTrace({ wave }: { wave: (number | null)[] }) {
  const W = 600
  const H = 110
  const nums = wave.filter((v): v is number => v !== null)
  if (nums.length < 2) return <div className="ecg-empty">No ECG stream</div>
  const lo = Math.min(...nums)
  const hi = Math.max(...nums)
  const span = hi - lo || 1
  let d = ''
  wave.forEach((v, i) => {
    if (v === null) return
    const px = (i / (wave.length - 1)) * W
    const py = H - 6 - ((v - lo) / span) * (H - 12)
    d += (d ? 'L' : 'M') + px.toFixed(1) + ',' + py.toFixed(1)
  })
  return (
    <svg className="ecg" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
      <path d={d} />
    </svg>
  )
}

// SPEC-GAP: typing and mouse come from the participant's browser, so their cards show a BROWSER badge.
function sourceBadge(st: Stream | undefined, key: string) {
  if (!st) {
    if (key === 'typing' || key === 'mouse') return <span className="src-badge browser">BROWSER</span>
    return <span className="src-badge none">NO STREAM</span>
  }
  if (!st.live) return <span className="src-badge none">NO STREAM</span>
  if (st.source === 'simulated') return <span className="src-badge sim">SIMULATED</span>
  return <span className="src-badge dev">LIVE DEVICE</span>
}

function markerSummary(m: any): string {
  const parts: string[] = []
  for (const [k, v] of Object.entries(m)) {
    if (HIDDEN_KEYS.has(k) || v === null || v === undefined) continue
    if (typeof v === 'object') parts.push(`${k}=${JSON.stringify(v)}`)
    else parts.push(`${k}=${v}`)
  }
  return parts.join(' ')
}

export default function Dashboard() {
  const [online, setOnline] = useState(sock.online)
  const [participant, setParticipant] = useState<string | null>(null)
  const [running, setRunning] = useState(false)
  const [dataDir, setDataDir] = useState<string | null>(null)
  const [phase, setPhase] = useState<{ kind: string; task_title?: string; seconds: number; started: number; task_index?: number } | null>(null)
  const [episode, setEpisode] = useState<{ episode: string; turn: number; state: string; triggered: boolean } | null>(null)
  const [forceMsg, setForceMsg] = useState<{ ok: boolean; text: string } | null>(null)   // FIX2-E1
  const [adapt, setAdapt] = useState<{ active: boolean; failure_type?: string; trigger_source?: string; injected_text?: string } | null>(null)
  const [feat, setFeat] = useState<Features | null>(null)
  const [hist, setHist] = useState<Record<string, (number | null)[]>>({})
  const [chat, setChat] = useState<{ role: string; kind: string; content: string; t: number }[]>([])
  const [events, setEvents] = useState<{ t: number; event: string; text: string }[]>([])
  const [, setTick] = useState(0)
  const wasLive = useRef<Set<string>>(new Set())
  const sessionStartUnix = useRef<number | null>(null)
  const chatEnd = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const off = sock.onStatus(setOnline)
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
        switch (m.type) {
          case 'session_started':
            setParticipant(m.participant_id)
            setRunning(true)
            setDataDir(m.data_dir || null)
            setPhase(null)
            setEpisode(null)
            setAdapt(null)
            setChat([])
            setEvents([])
            setHist({})
            wasLive.current = new Set()
            sessionStartUnix.current = null
            break
          case 'session_ended':
            setRunning(false)
            setDataDir(m.data_dir || null)
            break
          case 'phase_update':
            setPhase({ kind: m.kind, task_title: m.task_title, seconds: m.seconds, task_index: m.task_index,
              started: (m.unix_time ? m.unix_time * 1000 : Date.now()) })
            if (m.kind === 'practice' || m.kind === 'task') setEpisode(null)
            break
          case 'episode_update':
            setEpisode({ episode: m.episode, turn: m.turn, state: m.state, triggered: m.triggered })
            break
          case 'force_trigger_result': {   // FIX2-E1
            const why: Record<string, string> = {
              before_2nd_wrong_reply: 'too early: wait for the 2nd wrong answer, then press again',
              already_triggered: 'already triggered',
              no_open_failure: 'no failure open right now',
            }
            const how = m.via === 'key_participant_page' ? 'Ctrl+Shift+Y' : m.via === 'key_dashboard' ? 'Ctrl+Shift+Y (dashboard)' : 'button'
            setForceMsg({ ok: !!m.ok, text: m.ok ? `Trigger counted (${how}, ${m.episode}, after wrong answer ${m.turn})` : `Trigger ignored (${how}): ${why[m.reason] || m.reason}` })
            window.setTimeout(() => setForceMsg(null), 6000)
            break
          }
          case 'adaptation_update':
            setAdapt({ active: m.active, failure_type: m.failure_type, trigger_source: m.trigger_source, injected_text: m.injected_text })
            break
          case 'features': {
            const f = m as Features
            setFeat(f)
            if (f.session_running) setRunning(true)
            setHist((h) => {
              const out: Record<string, (number | null)[]> = {}
              for (const s of SIGNALS) {
                const prev = h[s.key] || []
                out[s.key] = [...prev, f.signals?.[s.key]?.z ?? null].slice(-SPARK_POINTS)
              }
              return out
            })
            for (const st of f.streams || []) if (st.live && (st.nominal_hz || 0) > 0) wasLive.current.add(st.key)
            break
          }
          case 'chat':
            setChat((c) => [...c, { role: m.role, kind: m.kind, content: m.content, t: Date.now() }].slice(-300))
            break
          case 'marker': {
            if (m.event === 'session_start' && m.unix_time) sessionStartUnix.current = m.unix_time
            if (m.event === 'session_start' && m.participant_id) setParticipant(m.participant_id)
            setEvents((ev) => [{ t: m.unix_time || Date.now() / 1000, event: m.event, text: markerSummary(m) }, ...ev].slice(0, 400))
            break
          }
        }
      }),
    [],
  )

  useEffect(() => {
    chatEnd.current?.scrollIntoView({ block: 'end' })
  }, [chat])

  // FIX2-C2: gaze health. On 20 Nov the tracker fell to 23-35 Hz and gaze was often below the screen, unnoticed.
  const slowSince = useRef<number | null>(null)
  const offSince = useRef<number | null>(null)
  const [gazeWarn, setGazeWarn] = useState<string | null>(null)
  useEffect(() => {
    const now = Date.now()
    const live = streamsByKeyOf(feat)['gaze']?.live
    const rate = feat?.gaze_rate_hz
    const on = feat?.gaze_onscreen_pct
    slowSince.current = live && rate != null && rate < 50 ? slowSince.current ?? now : null
    offSince.current = live && on != null && on < 50 ? offSince.current ?? now : null
    if (slowSince.current !== null && now - slowSince.current >= 10000)
      setGazeWarn(`Tracker slow (${rate} Hz): stop the Gazepoint screen recording, close other apps, plug in the charger.`)
    else if (offSince.current !== null && now - offSince.current >= 30000)
      setGazeWarn(`Gaze on screen only ${on}%: check the participant's distance / position, or recalibrate.`)
    else setGazeWarn(null)
  }, [feat])

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if (e.key === 'F9') {
        e.preventDefault()
        sock.send({ type: 'sync_key' })
      }
      if (e.ctrlKey && e.shiftKey && !e.altKey && e.code === 'KeyY') {   // FIX2-E1
        e.preventDefault()
        sock.send({ type: 'force_trigger', via: 'key' })
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])

  const left = phase ? phase.seconds - (Date.now() - phase.started) / 1000 : 0
  const epOpen = !!episode && (episode.state === 'open' || episode.state === 'triggered')
  // FIX2-E1: like the sensors, the manual trigger counts only from the 2nd wrong reply
  const canForce = running && epOpen && !episode!.triggered && (episode!.turn ?? 0) >= 2
  const thr = feat?.z_threshold ?? 1.5
  const streamsByKey: Record<string, Stream> = {}
  for (const st of feat?.streams || []) streamsByKey[st.key] = st
  const stale = running
    ? (feat?.streams || []).filter((st) => wasLive.current.has(st.key) && (st.nominal_hz || 0) > 0 && (st.seconds_since_last === null || st.seconds_since_last > 5))
    : []
  const c = feat?.counters || {}
  const relT = (unix: number) => (sessionStartUnix.current ? fmtTime(unix - sessionStartUnix.current) : new Date(unix * 1000).toLocaleTimeString())

  return (
    <div className="dash">
      <header className="dash-header">
        <div className="dh-item">
          <span className="dh-label">Participant</span>
          <b>{participant || '—'}</b> {running ? <span className="pill on">recording</span> : <span className="pill">idle</span>}
        </div>
        <div className="dh-item">
          <span className="dh-label">Phase</span>
          <b>
            {phase ? `${phase.kind}${phase.task_index ? ' ' + phase.task_index : ''}${phase.task_title ? ' · ' + phase.task_title : ''}` : '—'}
          </b>{' '}
          {phase && running && <span className="mono">{fmtTime(left)} left</span>}
        </div>
        <div className="dh-item">
          <span className="dh-label">Episode</span>
          <b>{epOpen ? `Episode ${episode!.episode} · turn ${episode!.turn}${episode!.triggered ? ' · triggered' : ''}` : episode ? `${episode.episode} ${episode.state}` : 'none'}</b>
        </div>
        <div className={'dh-item rule ' + (feat?.rule ? 'on' : '')}>
          <span className="light" /> Sensor rule {feat?.rule ? 'ON' : 'off'}, {feat?.high_signals ?? 0} high
          {feat?.calibrating && <span className="pill">calibrating</span>}
        </div>
        <div className="spacer" />
        <button className="force" disabled={!canForce} onClick={() => sock.send({ type: 'force_trigger' })}
          title="Also Ctrl+Shift+Y on the participant page. Counts from the 2nd wrong answer of a failure.">
          Force trigger
        </button>
        {forceMsg && <span className={'force-msg ' + (forceMsg.ok ? 'ok' : 'no')}>{forceMsg.text}</span>}
        <button
          className="end"
          disabled={!running}
          onClick={() => {
            if (window.confirm('End the session now?')) sock.send({ type: 'end_session' })
          }}
        >
          End
        </button>
        {!online && <span className="reconnecting">reconnecting…</span>}
      </header>

      {stale.length > 0 && (
        <div className="banner">
          No samples for more than 5 s from: {stale.map((s) => `${s.name || s.key} (${s.seconds_since_last ?? '?'} s)`).join(', ')}
        </div>
      )}
      {!running && dataDir && <div className="banner ok">Session saved to {dataDir}</div>}

      <div className="dash-grid">
        <section className="cards">
          {SIGNALS.map((s) => {
            const sig = feat?.signals?.[s.key]
            const high = sig?.z !== null && sig?.z !== undefined && sig.z > thr
            return (
              <div key={s.key} className={'card signal ' + (high ? 'high' : '')}>
                <div className="card-head">
                  <span>{s.title}</span>
                  {sourceBadge(s.stream ? streamsByKey[s.stream] : undefined, s.key)}
                </div>
                <div className="sig-values">
                  <span className="sig-value">{sig?.value === null || sig?.value === undefined ? '—' : sig.value.toFixed(s.key === 'hr' ? 1 : 0)}</span>
                  <span className="sig-unit">{s.unit}</span>
                  <span className="sig-z">z {sig?.z === null || sig?.z === undefined ? `— (${sig?.baseline_n ?? 0}/15)` : sig.z.toFixed(2)}</span>
                </div>
                <Sparkline values={hist[s.key] || []} threshold={thr} />
              </div>
            )
          })}
        </section>

        <section className="card ecg-card">
          <div className="card-head">
            <span>ECG, last 5 s</span>
            {sourceBadge(streamsByKey['ecg'], 'hr')}
          </div>
          <EcgTrace wave={feat?.ecg_wave || []} />
        </section>

        <section className="card gaze-card">
          <div className="card-head">
            <span>Gaze</span>
            {sourceBadge(streamsByKey['gaze'], 'gaze')}
          </div>
          <div className="gaze-split">
            <div className={'gz code ' + (feat?.gaze_side === 'code' ? 'active' : '')}>code</div>
            <div className={'gz chat ' + (feat?.gaze_side === 'chat' ? 'active' : '')}>chat</div>
          </div>
          <div>
            looking at: <b>{feat?.gaze_side || '-'}</b> · valid samples (10 s):{' '}
            <b>{feat?.gaze_valid_pct === null || feat?.gaze_valid_pct === undefined ? '-' : feat.gaze_valid_pct + '%'}</b>
          </div>
          <div>
            rate: <b>{feat?.gaze_rate_hz == null ? '-' : feat.gaze_rate_hz + ' Hz'}</b> · on screen (10 s):{' '}
            <b>{feat?.gaze_onscreen_pct == null ? '-' : feat.gaze_onscreen_pct + '%'}</b>
          </div>
          {gazeWarn && <div className="gaze-warn">{gazeWarn}</div>}
        </section>

        <section className="card counters">
          <div className="card-head">
            <span>This task</span>
          </div>
          <table>
            <tbody>
              <tr><td>Keys per minute</td><td>{c.keys_per_min ?? 0}</td></tr>
              <tr><td>Deletions</td><td>{c.deletions ?? 0}</td></tr>
              <tr><td>Runs</td><td>{c.runs ?? 0}</td></tr>
              <tr><td>Pastes</td><td>{c.pastes ?? 0}</td></tr>
              <tr><td>Apply clicks</td><td>{c.apply_clicks ?? 0}</td></tr>
              <tr><td>Messages sent</td><td>{c.messages_sent ?? 0}</td></tr>
              <tr><td>Thumbs up / down</td><td>{c.thumbs_up ?? 0} / {c.thumbs_down ?? 0}</td></tr>
            </tbody>
          </table>
        </section>

        <section className="card streams">
          <div className="card-head">
            <span>Stream health</span>
          </div>
          <table>
            <thead>
              <tr><th></th><th>Stream</th><th>Source</th><th>Rate</th><th>Samples</th><th>Last</th></tr>
            </thead>
            <tbody>
              {(feat?.streams || []).map((st) => {
                const regular = (st.nominal_hz || 0) > 0
                const ok = regular ? st.live : true
                return (
                  <tr key={st.key}>
                    <td><span className={'dot ' + (ok ? 'ok' : 'bad')} /></td>
                    <td>{st.name || st.type || st.key}</td>
                    <td>{st.source || '—'}</td>
                    <td>{st.rate_hz ? `${st.rate_hz} Hz` : regular ? '—' : 'irregular'}</td>
                    <td>{st.samples_recorded ?? st.samples_total ?? '—'}</td>
                    <td>{st.seconds_since_last === null ? '—' : `${st.seconds_since_last} s`}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </section>

        <section className={'card adapt ' + (adapt?.active ? 'on' : '')}>
          <div className="card-head">
            <span>Adaptation</span>
          </div>
          {adapt?.active ? (
            <>
              <b>Adapted mode ON ({adapt.failure_type} strategy, trigger: {adapt.trigger_source})</b>
              <pre className="injected">{adapt.injected_text}</pre>
            </>
          ) : (
            <span>Adapted mode OFF</span>
          )}
        </section>

        <section className="card chat-mirror">
          <div className="card-head">
            <span>Participant chat</span>
          </div>
          <div className="mirror">
            {chat.map((m, i) => (
              <div key={i} className={'mm ' + m.role}>
                <span className="mm-kind">{m.kind}</span>
                <div className="mm-text">{m.content}</div>
              </div>
            ))}
            <div ref={chatEnd} />
          </div>
        </section>

        <section className="card feed">
          <div className="card-head">
            <span>Events</span>
            <span className="hint">F9 = sync key</span>
          </div>
          <div className="feed-list">
            {events.map((e, i) => (
              <div key={i} className="ev">
                <span className="ev-t">{relT(e.t)}</span> <b>{e.event}</b> <span className="ev-x">{e.text}</span>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  )
}
