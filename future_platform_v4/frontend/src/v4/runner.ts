import { useCallback, useEffect, useRef, useState } from 'react'

export type RunStatus = 'passed' | 'wrong_answer' | 'runtime_error' | 'syntax_error' | 'time_limit' | 'runner_error'
export type RunResult = {
  status: RunStatus
  output?: string | null
  stdout?: string
  error?: string | null
  error_line?: number | null
  ms?: number
  hidden?: [string, boolean][]
  hidden_ok?: boolean
  // added by the page
  input?: string
  expected?: string
  rev?: number
  run_no?: number
  at?: number
}

export const RUN_TIMEOUT_MS = 5000

/** Pyodide in a Web Worker with an enforced time limit: on timeout the worker is terminated and replaced. */
export function useRunner() {
  const workerRef = useRef<Worker | null>(null)
  const [ready, setReady] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [restarting, setRestarting] = useState(false)
  const pending = useRef(new Map<number, (r: RunResult) => void>())
  const nextId = useRef(1)

  const start = useCallback(() => {
    const w = new Worker('/pyodideWorkerV4.js')
    w.onmessage = (ev) => {
      const m = ev.data
      if (m.type === 'ready') {
        setReady(true)
        setRestarting(false)
        setLoadError(null)
      } else if (m.type === 'load_error') {
        setLoadError(m.error)
        setTimeout(() => w.postMessage({ type: 'init' }), 3000)
      } else if (m.type === 'result') {
        const cb = pending.current.get(m.id)
        pending.current.delete(m.id)
        cb?.(m.result)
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
    (code: string, test: string, checks: string): Promise<RunResult> =>
      new Promise((resolve) => {
        const id = nextId.current++
        const timer = window.setTimeout(() => {
          if (!pending.current.has(id)) return
          pending.current.delete(id)
          workerRef.current?.terminate()
          setReady(false)
          setRestarting(true)
          start()
          resolve({ status: 'time_limit', error: `Your code ran for more than ${RUN_TIMEOUT_MS / 1000} seconds and was stopped.`, ms: RUN_TIMEOUT_MS, hidden: [], hidden_ok: false })
        }, RUN_TIMEOUT_MS)
        pending.current.set(id, (r) => {
          window.clearTimeout(timer)
          resolve(r)
        })
        workerRef.current?.postMessage({ type: 'run', id, code, test, checks })
      }),
    [start],
  )
  return { ready, loadError, restarting, run }
}
