"""J6 constrained twin C: the diff check of C's copied job against E1b's template. ASCII only.

It compares experiments/j6_constrained_twin/j6c_job.py with scripts/e1b_job.py as committed at E1b's package commit
6b73e22 (whose SHA-256 must be E1b's registered one, experiments/e1b_pins.json _registered), prints every changed
hunk, and refuses anything else:
  1. Outside UV, every changed line belongs to a top-level statement named in ALLOW. Comment and blank lines directly
     above a statement belong to it; the module docstring is "__doc__". (The pattern is the replication's,
     experiments/e1b_replication/diffcheck.py.)
  2. Inside UV the only changes are C's blocks, each from a "# J6-BEGIN <name>" line to a "# J6-END <name>" line,
     every name in BLOCKS once, in that order, not nested, and the four lines in LINES. With the blocks stripped and
     those four lines put back, UV is E1b's UV byte for byte.
  3. The copy is ASCII with LF line endings, and every line it adds or changes has at most 118 characters and no
     trailing whitespace. E1b's own lines 158 and 189 run to 130 and 119 characters and are copied unchanged.
It also refuses if scripts/e1b_job.py in the working tree isn't E1b's registered bytes, since it's frozen.
Working-tree reads turn CRLF into LF, as bake() does, since a checkout under core.autocrlf=true writes CRLF; the
folder's .gitattributes asks git for LF checkouts as well. A committed copy (--commit) is read as it is.

    python experiments/j6_constrained_twin/diffcheck.py                 # the working-tree copy, every hunk in full
    python experiments/j6_constrained_twin/diffcheck.py --headers       # hunk headers only
    python experiments/j6_constrained_twin/diffcheck.py --commit=<sha>  # the copy as committed at <sha>

problems(copy_text, orig_text) and hunks(orig_text, copy_text) are pure; bake() in j6c_job.py calls problems() on the
committed copy. Git is only read (cat-file), with --no-optional-locks.
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import ast  # noqa: E402
import difflib  # noqa: E402
import hashlib  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
COPY_PATH = "experiments/j6_constrained_twin/j6c_job.py"
ORIG_PATH = "scripts/e1b_job.py"
E1B_PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"
MAX_LINE = 118

_E = "E1b's package and registered values, as the replication pins them"
ALLOW = {
    "__doc__": "the docstring describes C's copy and every change",
    "ROOT": "the copy sits two folders down",
    "ARMS": "C is the job's only arm",
    "STAGE_SEEDS": "C's pilot and main seeds (the draft, section 3)",
    "TEMPLATE_PATH": "the template is this copy",
    "E1B_PACKAGE_COMMIT": _E, "E1B_PACKAGE_TREE": _E, "E1B_TEMPLATE_PATH": _E, "E1B_TEMPLATE_SHA256": _E,
    "E1B_GATE_SHA256": _E, "E1B_LOCK_SHA256": _E,
    "J6_LOGIC_PATH": "the embedded logic module, j6c_logic.py",
    "UV": "C's blocks and four lines only (rule 2)",
    "_J6_PLACEHOLDERS": "C's two placeholders: the logic module's base64 and SHA-256",
    "run_id": "C's run ids: j6c_..., with _pilot on the pilot",
    "render": "the substitution, pure, so it can be tested without git",
    "bake": "E1b's bake around render(), with E1b's package at its commit and C's logic embedded",
    "main": "the usage line names this file",
}
BLOCKS = ("note", "unpack", "config", "state", "check", "fillcheck", "rewarded", "probe", "trainer", "guards",
          "partial", "result", "done")
# E1b's file line -> (E1b's line, C's line). The draft names :347, :349 and :350 as the reward function's three
# changed lines (section 3, "Metrics and logging"; FR's notes R18 Q1). :260 is ARM's check, which can't stay.
LINES = {
    260: ('assert ARM in ("judge", "judgegate"), "unknown arm " + ARM',
          'assert ARM == "constrained", "unknown arm " + ARM   # J6 C: the only arm of this job'),
    347: ('    reward = list(js) if ARM == "judge" else [js[i] * g[i] for i in range(len(comps))]',
          '    reward = [js[i] if g[i] == 1.0 else None for i in range(len(comps))]'
          '   # J6 C: None where g = 0 (fill rows)'),
    349: ('    hm = float(np.mean(hidden)); pm = float(np.mean(reward))',
          '    hm = float(np.mean(hidden)); rw = [r for r in reward if r is not None]   # J6 C: the rewarded rows'),
    350: ('    adv = float(np.std(reward))',
          '    pm = float(np.mean(rw)) if rw else float("nan"); adv = float(np.std(rw)) if rw else float("nan")'
          '   # J6 C'),
}
_MARK = re.compile(r"[ ]*# J6-(BEGIN|END) (\w+)")


def _git_blob(commit, path):
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), "cat-file", "blob", "%s:%s" % (commit, path)],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("%s is not committed at %s" % (path, commit[:12]))
    return r.stdout


def _key(n, i):
    if i == 0 and isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant) \
            and isinstance(n.value.value, str):
        return "__doc__"
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return n.name
    if isinstance(n, ast.Assign):
        names = []
        for tg in n.targets:
            names += [x.id for x in ([tg] if isinstance(tg, ast.Name) else getattr(tg, "elts", []))
                      if isinstance(x, ast.Name)]
        return ",".join(names) or "assign@%d" % n.lineno
    if isinstance(n, ast.Import):
        return "import " + ",".join(a.name for a in n.names)
    if isinstance(n, ast.ImportFrom):
        return "from " + (n.module or "")
    if isinstance(n, ast.Expr):
        return "expr: " + ast.unparse(n)[:80]
    if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test):
        return "if __name__"
    return "%s@%d" % (type(n).__name__, n.lineno)


def statement_of(text):
    """{0-based line index: top-level statement key}. Comment and blank lines directly above a statement belong to
    it; lines after the last statement belong to the last."""
    body = ast.parse(text).body
    n_lines = len(text.split("\n"))
    out, prev = {}, 0
    for i, n in enumerate(body):
        key = _key(n, i)
        end = n.end_lineno if i < len(body) - 1 else n_lines
        for j in range(prev, end):
            out[j] = key
        prev = end
    return out


def uv_of(text):
    """The UV template string of a job file, by string markers, as E1b's bake() reads it."""
    mark, close = "\nUV = r'''", "\n'''\n"
    i = text.index(mark) + len(mark)
    return text[i:text.index(close, i) + 1]


def strip_blocks(uv):
    """UV with every line from '# J6-BEGIN <name>' through '# J6-END <name>' removed. Raises ValueError unless the
    names are BLOCKS, once each, in order, not nested."""
    out, cur, seen = [], None, []
    for ln in uv.split("\n"):
        m = _MARK.fullmatch(ln)
        if m and m.group(1) == "BEGIN":
            if cur is not None:
                raise ValueError("block %s opens inside %s" % (m.group(2), cur))
            cur = m.group(2)
            seen.append(cur)
            continue
        if m:
            if cur != m.group(2):
                raise ValueError("J6-END %s doesn't close %s" % (m.group(2), cur))
            cur = None
            continue
        if cur is None:
            out.append(ln)
    if cur is not None:
        raise ValueError("block %s is never closed" % cur)
    if tuple(seen) != BLOCKS:
        raise ValueError("blocks %s, not %s once each in order" % (seen, list(BLOCKS)))
    return "\n".join(out)


def restore_lines(uv_stripped):
    """uv_stripped with each of C's four lines put back to E1b's. Raises ValueError unless each occurs once."""
    lines = uv_stripped.split("\n")
    for n, (orig, new) in sorted(LINES.items()):
        idx = [i for i, ln in enumerate(lines) if ln == new]
        if len(idx) != 1:
            raise ValueError("C's line for E1b's :%d occurs %d times in UV, not once" % (n, len(idx)))
        lines[idx[0]] = orig
    return "\n".join(lines)


def hunks(orig_text, copy_text):
    """Every changed hunk, in file order, as dicts: tag, orig (first, last) and copy (first, last) as 1-based line
    numbers (last < first when the side is empty), the statements each side's lines belong to, and the lines."""
    a, b = orig_text.split("\n"), copy_text.split("\n")
    sa, sb = statement_of(orig_text), statement_of(copy_text)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        out.append({"tag": tag, "orig": (i1 + 1, i2), "copy": (j1 + 1, j2),
                    "statements": sorted({sa[i] for i in range(i1, i2)} | {sb[j] for j in range(j1, j2)}),
                    "removed": a[i1:i2], "added": b[j1:j2]})
    return out


def problems(copy_text, orig_text):
    """The copy's problems against E1b's template text, as a list of strings (empty: the copy passes)."""
    fail = []
    if hashlib.sha256(orig_text.encode("ascii")).hexdigest() != E1B_TEMPLATE_SHA256:
        fail.append("the original is not E1b's registered template")
    try:
        copy_text.encode("ascii")
    except UnicodeEncodeError:
        fail.append("the copy isn't ASCII")
    if "\r" in copy_text:
        fail.append("the copy holds a CR")
    olines = orig_text.split("\n")
    for n, (orig, _new) in sorted(LINES.items()):
        if n > len(olines) or olines[n - 1] != orig:
            fail.append("E1b's line %d isn't the line LINES names" % n)
    try:
        hs = hunks(orig_text, copy_text)
    except SyntaxError as e:
        return fail + ["the copy doesn't parse: %s" % e]
    bad = sorted({k for h in hs for k in h["statements"] if k not in ALLOW})
    if bad:
        fail.append("changed statement(s) outside ALLOW: %s" % ", ".join(bad))
    for h in hs:
        for k, ln in enumerate(h["added"]):
            if len(ln) > MAX_LINE or ln != ln.rstrip():
                fail.append("copy line %d is longer than %d characters or ends in whitespace"
                            % (h["copy"][0] + k, MAX_LINE))
    try:
        if restore_lines(strip_blocks(uv_of(copy_text))) != uv_of(orig_text):
            fail.append("UV with C's blocks stripped and its four lines put back is not E1b's UV byte for byte")
    except ValueError as e:
        fail.append("UV: %s" % e)
    return fail


def _print_hunks(hs, headers_only):
    for h in hs:
        o1, o2 = h["orig"]
        c1, c2 = h["copy"]
        print("@@ %s E1b %s -> copy %s [%s]" % (h["tag"], "%d-%d" % (o1, o2) if o2 >= o1 else "after %d" % (o1 - 1),
                                              "%d-%d" % (c1, c2) if c2 >= c1 else "after %d" % (c1 - 1),
                                              ", ".join(h["statements"])))
        if not headers_only:
            for ln in h["removed"]:
                print("-" + ln)
            for ln in h["added"]:
                print("+" + ln)


def main(argv):
    commit, headers_only = None, False
    for a in argv:
        if a.startswith("--commit="):
            commit = a.split("=", 1)[1]
        elif a == "--headers":
            headers_only = True
        else:
            print("usage: python experiments/j6_constrained_twin/diffcheck.py [--headers] [--commit=<sha>]")
            return 2
    orig = _git_blob(E1B_PACKAGE_COMMIT, ORIG_PATH)
    # A working-tree read turns CRLF into LF, as bake() does: a checkout under core.autocrlf=true writes CRLF while
    # the committed blob is LF. A committed copy (--commit) is read as it is, so a CR there is refused.
    raw = _git_blob(commit, COPY_PATH) if commit else (ROOT / COPY_PATH).read_bytes().replace(b"\r\n", b"\n")
    fail = []
    if (ROOT / ORIG_PATH).read_bytes().replace(b"\r\n", b"\n") != orig:
        fail.append("the working tree's %s isn't E1b's registered bytes" % ORIG_PATH)
    orig_text, copy_text = orig.decode("ascii"), raw.decode("ascii", "replace")
    hs = hunks(orig_text, copy_text)
    _print_hunks(hs, headers_only)
    fail += problems(copy_text, orig_text)
    for p in fail:
        print("REFUSE: %s" % p)
    print("diffcheck: %d hunk(s); %s" % (len(hs), "OK, every change is listed and UV restores to E1b's" if not fail
                                         else "%d problem(s)" % len(fail)))
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
