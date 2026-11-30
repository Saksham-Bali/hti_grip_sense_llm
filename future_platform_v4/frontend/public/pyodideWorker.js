// Runs participant code in Pyodide, off the main thread. Participant code never runs on the server.
// Messages in:  {type:'init'} | {type:'run_tests', id, code, testsCode, entryName, testNames}
// Messages out: {type:'ready'} | {type:'load_error', error} | {type:'results', id, results:{name:{passed,error}}}
const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/'

let pyodide = null
let loading = null

const DRIVER = `
import json

def _gs_run(code, tests_code, entry, names):
    names = list(names)
    ns = {"__name__": "starter"}
    try:
        exec(compile(code, "starter.py", "exec"), ns)
        if entry not in ns:
            raise NameError(f"name '{entry}' is not defined")
        target = ns[entry]
    except BaseException as e:
        msg = f"Your code raised {type(e).__name__}: {e}"
        return json.dumps({n: {"passed": False, "error": msg} for n in names})
    tns = {"__name__": "tests"}
    exec(compile(tests_code, "tests.py", "exec"), tns)
    out = {}
    for n in names:
        try:
            tns[n](target)
            out[n] = {"passed": True, "error": None}
        except AssertionError as e:
            out[n] = {"passed": False, "error": str(e) or "Assertion failed"}
        except BaseException as e:
            out[n] = {"passed": False, "error": f"{type(e).__name__}: {e}"}
    return json.dumps(out)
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
  if (msg.type === 'run_tests') {
    try {
      const py = await init()
      const run = py.globals.get('_gs_run')
      const names = py.toPy(msg.testNames || [])
      const json = run(msg.code || '', msg.testsCode || '', msg.entryName || '', names)
      names.destroy()
      run.destroy()
      self.postMessage({ type: 'results', id: msg.id, results: JSON.parse(json) })
    } catch (e) {
      const results = {}
      for (const n of msg.testNames || []) results[n] = { passed: false, error: 'Runner error: ' + String(e) }
      self.postMessage({ type: 'results', id: msg.id, results })
    }
  }
}
