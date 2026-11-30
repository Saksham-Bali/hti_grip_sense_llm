"""Python port of frontend/src/v4/applyV4.ts (same rules), used by the content checker and the tests.

Apply puts an assistant code block into the participant's code (change #23):
- every function/method in the block that exists in the code is replaced as a whole (re-indented to fit);
- top-level imports in the block that the code lacks are added after the last import;
- imports that an EARLIER Apply added and that nothing uses any more are removed again;
- returns the changed line range (1-based, in the new code) so the page can highlight it.
Nothing else in the participant's code is touched, so unrelated edits survive.
"""
from __future__ import annotations

import re

DEF_RE = re.compile(r"^([ \t]*)(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
IMPORT_RE = re.compile(r"^(?:import\s+[\w., ]+|from\s+[\w.]+\s+import\s+.+)$")


def _indent(line: str) -> str:
    m = re.match(r"^[ \t]*", line)
    return m.group(0) if m else ""


def _blank(line: str) -> bool:
    return line.strip() == ""


def block_end(lines: list[str], start: int) -> int:
    base = len(_indent(lines[start]))
    end = start + 1
    last = start
    while end < len(lines):
        l = lines[end]
        if not _blank(l):
            if len(_indent(l)) <= base:
                break
            last = end
        end += 1
    return last + 1


def _placeholder(body: list[str]) -> bool:
    real = [t.strip() for t in body if t.strip() and not t.strip().startswith("#") and not re.match(r'^("""|\'\'\')', t.strip())]
    return len(real) == 0 or all(t in ("...", "pass") for t in real)


def imported_names(line: str) -> list[str]:
    t = line.strip()
    m = re.match(r"^from\s+[\w.]+\s+import\s+(.+)$", t)
    if m:
        parts = m.group(1).replace("(", "").replace(")", "").split(",")
    else:
        m = re.match(r"^import\s+(.+)$", t)
        parts = m.group(1).split(",") if m else []
    names = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if " as " in p:
            names.append(p.split(" as ")[1].strip())
        else:
            names.append(p.split(".")[0].strip())
    return names


def _uses(lines: list[str], skip: int, name: str) -> bool:
    pat = re.compile(r"(?<![\w.])" + re.escape(name) + r"(?!\w)")
    return any(i != skip and pat.search(l) for i, l in enumerate(lines))


def smart_apply(editor_code: str, snippet: str, added_imports: list[str] | None = None) -> dict:
    added_imports = list(added_imports or [])
    e = editor_code.split("\n")
    s = snippet.rstrip().split("\n")
    replaced = 0
    si = 0
    while si < len(s):
        m = DEF_RE.match(s[si])
        if not m:
            si += 1
            continue
        name = m.group(2)
        s_end = block_end(s, si)
        ei = next((i for i, l in enumerate(e) if (em := DEF_RE.match(l)) and em.group(2) == name), -1)
        if ei < 0 or _placeholder(s[si + 1:s_end]):
            si = s_end
            continue
        e_end = block_end(e, ei)
        s_ind, e_ind = _indent(s[si]), _indent(e[ei])
        body = []
        for l in s[si:s_end]:
            if _blank(l):
                body.append("")
            else:
                body.append(e_ind + (l[len(s_ind):] if l.startswith(s_ind) else l.lstrip(" \t")))
        e = e[:ei] + body + e[e_end:]
        replaced += 1
        si = s_end

    # imports the block needs
    have = {l.strip() for l in e}
    new_imports = []
    for l in s:
        t = l.strip()
        if _indent(l) == "" and IMPORT_RE.match(t) and t not in have and t not in new_imports:
            new_imports.append(t)
    if new_imports:
        at = -1
        for i, l in enumerate(e):
            if _indent(l) == "" and IMPORT_RE.match(l.strip()):
                at = i
        e = e[:at + 1] + new_imports + e[at + 1:]
        added_imports += new_imports

    # drop imports an earlier Apply added that nothing uses any more (e.g. a hallucinated module)
    removed = []
    if replaced or new_imports:
        for imp in list(added_imports):
            idx = next((i for i, l in enumerate(e) if l.strip() == imp and _indent(l) == ""), -1)
            if idx < 0:
                added_imports.remove(imp)
                continue
            if not any(_uses(e, idx, n) for n in imported_names(imp)):
                del e[idx]
                added_imports.remove(imp)
                removed.append(imp)

    code = "\n".join(e)
    if not replaced and not new_imports:
        return {"code": editor_code, "mode": "none", "changed": False, "range": None,
                "added_imports": added_imports, "removed_imports": []}
    return {"code": code, "mode": "replace_function" if replaced else "add_import", "changed": code != editor_code,
            "range": changed_range(editor_code, code), "added_imports": added_imports, "removed_imports": removed}


def changed_range(old: str, new: str) -> list[int] | None:
    a, b = old.split("\n"), new.split("\n")
    if a == b:
        return None
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    j = 0
    while j < len(a) - i and j < len(b) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    start = i + 1
    end = max(start, len(b) - j)
    return [start, end]
