// "Apply to editor": put an assistant code snippet into the participant's code.
// PILOT FIX 18 Nov: a snippet with imports and several methods (e.g. "import math / class X: / def a / def b")
// used to apply only its FIRST function; imports and the other methods were dropped and repeated clicks did nothing.
// Now every function in the snippet that exists in the editor is replaced, missing imports are added, placeholder
// bodies ("..." / "# unchanged") are skipped, and `changed` tells the page whether the code actually changed.
export type ApplyMode = 'replace_function' | 'replace_lines' | 'add_import' | 'none'

const DEF_RE = /^([ \t]*)(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/
const ASSIGN_RE = /^([A-Za-z_][\w.]*(?:\[[^\]]*\])?)\s*=(?!=)/   // FIX3-A4
const IMPORT_RE = /^(?:import\s+[\w., ]+|from\s+[\w.]+\s+import\s+.+)$/

function indentOf(line: string): string {
  const m = line.match(/^[ \t]*/)
  return m ? m[0] : ''
}

function isBlank(line: string): boolean {
  return line.trim() === ''
}

/** End (exclusive) of the block that starts at `start` (a def line) in `lines`. */
function blockEnd(lines: string[], start: number): number {
  const base = indentOf(lines[start]).length
  let end = start + 1
  let lastNonBlank = start
  while (end < lines.length) {
    const l = lines[end]
    if (!isBlank(l)) {
      if (indentOf(l).length <= base) break
      lastNonBlank = end
    }
    end++
  }
  return lastNonBlank + 1
}

/** A function body that is only a placeholder ("...", "pass", "# ... unchanged"), so nothing to apply. */
function isPlaceholder(body: string[]): boolean {
  const real = body
    .map((l) => l.trim())
    .filter((t) => t && !t.startsWith('#') && !/^("""|''')/.test(t))
  return real.length === 0 || real.every((t) => t === '...' || t === 'pass')
}

/** difflib.SequenceMatcher-style ratio: 2*M/T with M from a longest common subsequence.
 *  SPEC-GAP: LCS is used instead of difflib's matching-blocks heuristic; results are very close for code lines. */
export function similarity(a: string, b: string): number {
  if (!a.length && !b.length) return 1
  if (!a.length || !b.length) return 0
  const n = b.length
  let prev = new Array(n + 1).fill(0)
  let cur = new Array(n + 1).fill(0)
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= n; j++) {
      cur[j] = a[i - 1] === b[j - 1] ? prev[j - 1] + 1 : Math.max(prev[j], cur[j - 1])
    }
    ;[prev, cur] = [cur, prev]
  }
  return (2 * prev[n]) / (a.length + b.length)
}

/** Add top-level import lines from the snippet that the editor does not have yet (after its last import). */
function addImports(eLines: string[], sLines: string[]): { lines: string[]; added: number } {
  const have = new Set(eLines.map((l) => l.trim()))
  const missing = sLines.map((l) => l.trim()).filter((t) => IMPORT_RE.test(t) && !have.has(t))
  const unique = [...new Set(missing)]
  if (!unique.length) return { lines: eLines, added: 0 }
  let at = -1
  eLines.forEach((l, i) => {
    if (indentOf(l) === '' && IMPORT_RE.test(l.trim())) at = i
  })
  if (at < 0) {
    // no import yet: after the module docstring if there is one, else at the top
    at = -1
    if (/^("""|''')/.test((eLines[0] || '').trim())) {
      const q = eLines[0].trim().slice(0, 3)
      const closesOnFirst = eLines[0].trim().length > 3 && eLines[0].trim().endsWith(q)
      at = closesOnFirst ? 0 : eLines.findIndex((l, i) => i > 0 && l.includes(q))
    }
  }
  const out = [...eLines.slice(0, at + 1), ...unique, ...eLines.slice(at + 1)]
  return { lines: out, added: unique.length }
}

export function smartApply(editorCode: string, snippet: string): { code: string; mode: ApplyMode; changed: boolean } {
  let eLines = editorCode.split('\n')
  const sLines = snippet.replace(/\s+$/, '').split('\n')

  // 1. every function of the snippet that exists in the editor
  let replaced = 0
  let matchedDef = false
  for (let si = 0; si < sLines.length; si++) {
    const m = sLines[si].match(DEF_RE)
    if (!m) continue
    const name = m[2]
    const sEnd = blockEnd(sLines, si)
    const ei = eLines.findIndex((l) => {
      const em = l.match(DEF_RE)
      return !!em && em[2] === name
    })
    if (ei < 0 || isPlaceholder(sLines.slice(si + 1, sEnd))) {
      si = sEnd - 1
      continue
    }
    matchedDef = true
    const eEnd = blockEnd(eLines, ei)
    const sIndent = indentOf(sLines[si])
    const eIndent = indentOf(eLines[ei])
    const body = sLines.slice(si, sEnd).map((l) => {
      if (isBlank(l)) return ''
      const stripped = l.startsWith(sIndent) ? l.slice(sIndent.length) : l.replace(/^[ \t]+/, '')
      return eIndent + stripped
    })
    eLines = [...eLines.slice(0, ei), ...body, ...eLines.slice(eEnd)]
    replaced++
    si = sEnd - 1
  }

  // 2. imports the snippet needs
  const imp = addImports(eLines, sLines)
  eLines = imp.lines

  if (matchedDef || imp.added) {
    const code = eLines.join('\n')
    return { code, mode: replaced ? 'replace_function' : 'add_import', changed: code !== editorCode }
  }

  // 3. line by line: each snippet line replaces its most similar editor line
  const out = [...eLines]
  const used = new Set<number>()
  let changedLines = 0
  for (const sl of sLines) {
    const st = sl.trim()
    if (!st || st.startsWith('#') || IMPORT_RE.test(st)) continue
    let best = -1
    let bestRatio = 0
    for (let i = 0; i < eLines.length; i++) {
      if (used.has(i)) continue
      const et = eLines[i].trim()
      if (!et) continue
      const r = similarity(st, et)
      if (r > bestRatio) {
        bestRatio = r
        best = i
      }
    }
    if (best >= 0 && bestRatio >= 0.55) {
      used.add(best)
      out[best] = indentOf(eLines[best]) + st
      changedLines++
    } else {
      // FIX3-A4: an assignment whose right side changed a lot (`result = copy.deepcopy(self)` vs
      // `result = BloomFilter(...)`) replaces the one editor line that assigns the same variable (P01 clicked 4 times)
      const lhs = st.match(ASSIGN_RE)?.[1]
      if (lhs) {
        const same = eLines.map((l, i) => [l.trim().match(ASSIGN_RE)?.[1], i] as const).filter(([x, i]) => x === lhs && !used.has(i))
        if (same.length === 1) {
          const i = same[0][1]
          used.add(i)
          out[i] = indentOf(eLines[i]) + st
          changedLines++
        }
      }
    }
  }
  if (changedLines > 0) {
    const code = out.join('\n')
    return { code, mode: 'replace_lines', changed: code !== editorCode }
  }
  return { code: editorCode, mode: 'none', changed: false }
}
