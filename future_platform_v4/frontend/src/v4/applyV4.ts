// v4 "Apply" (change #23). Same rules as backend/v4/applycode.py, which the content checker uses:
// - every function/method in the assistant's block that exists in the code is replaced as a whole (re-indented);
// - top-level imports the block needs are added; imports an EARLIER Apply added that nothing uses any more are
//   removed again (so a wrong suggestion's import never lingers);
// - nothing else changes, so the participant's own unrelated edits survive;
// - returns the changed line range (1-based, in the new code) for highlighting.
export type ApplyMode = 'replace_function' | 'add_import' | 'none'
export type ApplyResult = {
  code: string
  mode: ApplyMode
  changed: boolean
  range: [number, number] | null
  addedImports: string[]
  removedImports: string[]
}

const DEF_RE = /^([ \t]*)(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/
const IMPORT_RE = /^(?:import\s+[\w., ]+|from\s+[\w.]+\s+import\s+.+)$/

const indentOf = (l: string) => (l.match(/^[ \t]*/) || [''])[0]
const isBlank = (l: string) => l.trim() === ''

export function blockEnd(lines: string[], start: number): number {
  const base = indentOf(lines[start]).length
  let end = start + 1
  let last = start
  while (end < lines.length) {
    const l = lines[end]
    if (!isBlank(l)) {
      if (indentOf(l).length <= base) break
      last = end
    }
    end++
  }
  return last + 1
}

function isPlaceholder(body: string[]): boolean {
  const real = body.map((l) => l.trim()).filter((t) => t && !t.startsWith('#') && !/^("""|''')/.test(t))
  return real.length === 0 || real.every((t) => t === '...' || t === 'pass')
}

export function importedNames(line: string): string[] {
  const t = line.trim()
  let parts: string[] = []
  const m1 = t.match(/^from\s+[\w.]+\s+import\s+(.+)$/)
  if (m1) parts = m1[1].replace(/[()]/g, '').split(',')
  else {
    const m2 = t.match(/^import\s+(.+)$/)
    if (m2) parts = m2[1].split(',')
  }
  return parts
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => (p.includes(' as ') ? p.split(' as ')[1].trim() : p.split('.')[0].trim()))
}

function escapeRe(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function uses(lines: string[], skip: number, name: string): boolean {
  const re = new RegExp('(?<![\\w.])' + escapeRe(name) + '(?!\\w)')
  return lines.some((l, i) => i !== skip && re.test(l))
}

export function changedRange(oldCode: string, newCode: string): [number, number] | null {
  const a = oldCode.split('\n')
  const b = newCode.split('\n')
  if (oldCode === newCode) return null
  let i = 0
  while (i < a.length && i < b.length && a[i] === b[i]) i++
  let j = 0
  while (j < a.length - i && j < b.length - i && a[a.length - 1 - j] === b[b.length - 1 - j]) j++
  const start = i + 1
  return [start, Math.max(start, b.length - j)]
}

export function smartApplyV4(editorCode: string, snippet: string, addedImports: string[] = []): ApplyResult {
  let added = [...addedImports]
  let e = editorCode.split('\n')
  const s = snippet.replace(/\s+$/, '').split('\n')
  let replaced = 0
  let si = 0
  while (si < s.length) {
    const m = s[si].match(DEF_RE)
    if (!m) {
      si++
      continue
    }
    const name = m[2]
    const sEnd = blockEnd(s, si)
    const ei = e.findIndex((l) => {
      const em = l.match(DEF_RE)
      return !!em && em[2] === name
    })
    if (ei < 0 || isPlaceholder(s.slice(si + 1, sEnd))) {
      si = sEnd
      continue
    }
    const eEnd = blockEnd(e, ei)
    const sInd = indentOf(s[si])
    const eInd = indentOf(e[ei])
    const body = s.slice(si, sEnd).map((l) => (isBlank(l) ? '' : eInd + (l.startsWith(sInd) ? l.slice(sInd.length) : l.replace(/^[ \t]+/, ''))))
    e = [...e.slice(0, ei), ...body, ...e.slice(eEnd)]
    replaced++
    si = sEnd
  }

  const have = new Set(e.map((l) => l.trim()))
  const newImports: string[] = []
  for (const l of s) {
    const t = l.trim()
    if (indentOf(l) === '' && IMPORT_RE.test(t) && !have.has(t) && !newImports.includes(t)) newImports.push(t)
  }
  if (newImports.length) {
    let at = -1
    e.forEach((l, i) => {
      if (indentOf(l) === '' && IMPORT_RE.test(l.trim())) at = i
    })
    e = [...e.slice(0, at + 1), ...newImports, ...e.slice(at + 1)]
    added = [...added, ...newImports]
  }

  const removed: string[] = []
  if (replaced || newImports.length) {
    for (const imp of [...added]) {
      const idx = e.findIndex((l) => l.trim() === imp && indentOf(l) === '')
      if (idx < 0) {
        added = added.filter((x) => x !== imp)
        continue
      }
      if (!importedNames(imp).some((n) => uses(e, idx, n))) {
        e.splice(idx, 1)
        added = added.filter((x) => x !== imp)
        removed.push(imp)
      }
    }
  }

  if (!replaced && !newImports.length) {
    return { code: editorCode, mode: 'none', changed: false, range: null, addedImports: added, removedImports: [] }
  }
  const code = e.join('\n')
  return {
    code,
    mode: replaced ? 'replace_function' : 'add_import',
    changed: code !== editorCode,
    range: changedRange(editorCode, code),
    addedImports: added,
    removedImports: removed,
  }
}
