// v4 code runner (change #22, #24): runs the participant's code in Pyodide inside this Web Worker. The page stops
// the worker after 5 s (endless loop) and starts a new one, so the editor, chat, timer and logging never freeze.
// in:  {type:'init'} | {type:'run', id, code, test, checks}
// out: {type:'ready'} | {type:'load_error', error} | {type:'result', id, result}
//      result = {status: passed|wrong_answer|runtime_error|syntax_error, output, stdout, error, error_line, ms,
//                hidden: [[name, ok]], hidden_ok}
const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/'

let pyodide = null
let loading = null

const DRIVER = `
import io, json, sys, time, traceback

class _GsDone(Exception):
    pass

def _gs4_line(tb):
    line = None
    for fr in traceback.extract_tb(tb):
        if fr.filename == "solution.py":
            line = fr.lineno
    return line

def _gs4_run(code, test, checks):
    out = io.StringIO()
    res = {"status": None, "error": None, "error_line": None, "output": None, "stdout": "", "hidden": []}
    ns = {"__name__": "__main__"}
    old = sys.stdout
    sys.stdout = out
    t0 = time.perf_counter()
    try:
        try:
            compiled = compile(code, "solution.py", "exec")
        except SyntaxError as e:
            res.update(status="syntax_error", error="SyntaxError: " + str(e.msg), error_line=e.lineno)
            raise _GsDone()
        exec(compiled, ns)
        exec(compile(test, "<test>", "exec"), ns)
        r = ns["case"]()
        res.update(status="passed" if r.get("ok") else "wrong_answer", output=str(r.get("output")))
    except _GsDone:
        pass
    except BaseException as e:
        res.update(status="runtime_error", error=type(e).__name__ + ": " + str(e), error_line=_gs4_line(e.__traceback__))
    finally:
        sys.stdout = old
    res["ms"] = round((time.perf_counter() - t0) * 1000)
    res["stdout"] = out.getvalue()[-4000:]
    if res["status"] in ("passed", "wrong_answer") and checks:
        o2 = io.StringIO()
        sys.stdout = o2
        try:
            ns2 = {"__name__": "__main__"}
            exec(compile(code, "solution.py", "exec"), ns2)
            exec(compile(checks, "<checks>", "exec"), ns2)
            res["hidden"] = [[str(n), bool(v)] for n, v in ns2["checks"]()]
        except BaseException as e:
            res["hidden"] = [["checks: " + type(e).__name__, False]]
        finally:
            sys.stdout = old
    res["hidden_ok"] = bool(res["hidden"]) and all(v for _, v in res["hidden"])
    return json.dumps(res)
`

async function init() {
  if (pyodide) return pyodide
  if (!loading) {
    loading = (async () => {
      importScripts(PYODIDE_URL + 'pyodide.js')
      // eslint-disable-next-line no-undef
      const py = await loadPyodide({ indexURL: PYODIDE_URL })
      py.runPython(DRIVER)
      pyodide = py
      return py
    })()
  }
  return loading
}

self.onmessage = async (ev) => {
  const msg = ev.data || {}
  if (msg.type === 'init') {
    try {
      await init()
      self.postMessage({ type: 'ready' })
    } catch (e) {
      loading = null
      self.postMessage({ type: 'load_error', error: String(e) })
    }
    return
  }
  if (msg.type === 'run') {
    try {
      const py = await init()
      const run = py.globals.get('_gs4_run')
      const json = run(msg.code || '', msg.test || '', msg.checks || '')
      run.destroy()
      self.postMessage({ type: 'result', id: msg.id, result: JSON.parse(json) })
    } catch (e) {
      self.postMessage({ type: 'result', id: msg.id, result: { status: 'runner_error', error: String(e), hidden: [], hidden_ok: false } })
    }
  }
}
