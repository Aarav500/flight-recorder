import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19: the C19_TARGETS hook (experiments/DETECTOR_CONTRACT_1212.md, version 2, section 5) and the freeze checks that
FIXROUND rule 4 asks for (experiments/FIXROUND_1213_CONTRACT.md).

    find_hooks()        every .py file directly inside a scanned lane folder (LANE_GLOBS) whose top level assigns
                        C19_TARGETS, found by parsing the text with ast. Nothing is imported. A file that only names
                        the hook in a comment or a string isn't a hook module (contract 5.1).
    module_frozen(h)    on a real cache, before any import (contract 5.4, in its order): the owning lane's PRESPEC.md
                        at its fixed path passes FIXROUND rule 4 (a) and (b); its code hash table has a row for the
                        module, lists no file twice and has no odd line (the shared hash-row rule of fix round 4);
                        the module's LF SHA-256 equals that row. C19 also requires every other row of that table to
                        equal its file, since importing the module imports its lane siblings.
    import_hook(h)      imports one module and returns its C19_TARGETS object (a frozen module, or any module on a
                        fixture cache, labelled SYNTHETIC by the runner).
    check_entries(obj)  each entry against 5.2 and 5.3: the five required keys and the two optional ones, nothing
                        else, each of the right type; no oracle channel unless oracle_ceiling is True (sections 1, 1.4
                        and 1.5); never a schedule channel (1.3); no wrapped (+reset) detector, since C19 never feeds
                        sched.segment and so can build no S5 placebo (1.3, S5). Anything else reads "hook failed",
                        with the reason, and nothing runs for it.
    build_target(e, ds) a c19_battery.HookTarget for one checked entry: calib built once from the design's true
                        negatives in the unaltered data, in content-hash order, held fixed through every check (5.3,
                        5.4). The factory's detector must declare exactly the entry's channels.
    git_committed, prespec_ab, code_table: the pieces C19's own run-time gate (c19_run.py) shares.

Nothing here reads a run file, the cache or a results file, and nothing computes an outcome.
"""
import ast  # noqa: E402
import html  # noqa: E402
import importlib.util  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c19_battery as C  # noqa: E402

np, L, REPO = C.np, C.L, C.REPO
HOOK = "C19_TARGETS"
# The lane folders C19 scans (contract 5.1: "C19's pre-spec lists the lane folders it scans"). C21 to C23 are listed
# before they exist, so a lane that adds a hook later needs no edit to C19's frozen code. A pattern that matches no
# folder scans nothing. A file in tests/ or named test_* is never a hook module.
LANE_GLOBS = ("c13_resolution_digest/*.py", "c14_*/*.py", "c15_*/*.py", "c16_*/*.py", "c17_*/*.py", "c18_*/*.py",
              "c20_*/*.py", "c21_*/*.py", "c22_*/*.py", "c23_*/*.py")
REQUIRED = ("name", "channels", "factory", "threshold", "calibration")
OPTIONAL = ("reference", "oracle_ceiling")
CALIBRATIONS = ("none", "negatives")
DIRECTIONS = ("up", "two")
FAILED = "hook failed"
NOT_FROZEN = "not run: hook module not frozen"
_ROW = r"^\|\s*`?(%s/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64})`?\s*\|"     # c14_run.py's _TABLE_ROW, any lane
# The shared hash-row rule (fix round 4 of 2026-12-18, as C14, C15 and C17 read their own tables: c14_run.py
# reader_forms and hash_rows, c15_common.py hash_rows, c17_common.py is_hash_row). A hash row for a lane code file is
# any line, in any markup, that names the file's base name and holds a run of exactly 64 hex digits bounded by non-hex
# characters. A name is the base name in any letter case, with no letter, digit or underscore beside it except
# emphasis underscores around it, so "my_c18_run.py" and "c18_run.pyc" don't name c18_run.py. A line read in a
# reader's forms: HTML references decoded, NFKC folding, format characters such as a zero-width space dropped,
# Markdown's backslash escapes dropped, HTML tags read as spaces, and in a last form inline tags and the *, ` and ~
# marks dropped. A hash line that names no code file counts for the nearest line above it in its block (lines with no
# blank line between them) that names one, else the nearest below, so a nameless row added to the table counts.
# Only the line the row pattern parses may be a file's hash row, with one hash in it. A line that names a code file
# without a hash is prose (C16's frozen pre-spec has three such table lines), and a hash line naming none of the
# lane's files is another record (C22's draft records C18's hash). A table line (one that starts with "|" once
# blockquote marks are dropped) also counts as a hash line when, in any form, it holds a hex run of 32 or more once
# whitespace, hyphens, backticks, asterisks, underscores and tildes are dropped: a 65-hex value, or a hash split by a
# space, read as no hash before (fix round of round 2b part 4, G3). C16's three table lines hold at most a 5-hex run.
_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_LONG_HEX = re.compile(r"[0-9A-Fa-f]{32,}")      # a long hex run, in a table line squashed by _SQUASH
_SQUASH = re.compile(r"[\s\-`*_~]")               # dropped before _LONG_HEX looks
_QUOTE = re.compile(r"^[\s>]*")                   # leading blockquote marks
_ESCAPE = re.compile(r"\\+(?=[!-/:-@\[-`{-~])")   # Markdown escapes: c18\_run\.py renders as c18_run.py
_TAGS = re.compile(r"<[^<>]*>")                   # an HTML tag
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.I)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                    # emphasis, code and strike marks


HookError = C.HookError      # an entry that can't be built; its message follows "hook failed" in the output


# ------------------------------------------------------------------------------------------ finding hooks
def _binds_hook(t):
    if isinstance(t, ast.Name):
        return t.id == HOOK
    if isinstance(t, (ast.Tuple, ast.List)):
        return any(_binds_hook(e) for e in t.elts)
    if isinstance(t, ast.Starred):
        return _binds_hook(t.value)
    return False


def hook_binding(text):
    """How the module's top level binds C19_TARGETS, by its last binding statement: "assign" (an assignment, an
    annotated assignment with a value, or an augmented one), "function" (a def or class of that name, which is the
    dropped callable form) or None. Statements nested in an if, try or def don't count. Raises SyntaxError when the
    text doesn't parse."""
    kind = None
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == HOOK:
            kind = "function"
        elif isinstance(node, ast.Assign) and any(_binds_hook(t) for t in node.targets):
            kind = "assign"
        elif isinstance(node, ast.AnnAssign) and node.value is not None and _binds_hook(node.target):
            kind = "assign"
        elif isinstance(node, ast.AugAssign) and _binds_hook(node.target):
            kind = "assign"
    return kind


def lane_files(root=REPO, globs=LANE_GLOBS):
    """[(lane folder relative to root, file Path)] for every .py file the scan covers, sorted, each once."""
    out, seen = [], set()
    for pat in globs:
        for f in sorted((Path(root) / "experiments").glob(pat)):
            rel = f.relative_to(root).as_posix()
            if not f.is_file() or f.name.startswith("test_") or "tests" in rel.split("/") or rel in seen:
                continue
            seen.add(rel)
            out.append((f.parent.relative_to(root).as_posix(), f))
    return out


def find_hooks(root=REPO, globs=LANE_GLOBS):
    """(hooks, notes). hooks: [{"rel", "path", "lane", "binding"}] for each hook module. notes: [{"rel", "note"}]
    for a file that names the hook but doesn't parse, so C19 can't tell whether it is one (it is listed, never
    imported)."""
    hooks, notes = [], []
    for lane, f in lane_files(root, globs):
        rel = f.relative_to(root).as_posix()
        try:
            text = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            notes.append({"rel": rel, "note": "%s: unreadable (%s)" % (FAILED, type(e).__name__)})
            continue
        try:
            b = hook_binding(text)
        except SyntaxError as e:
            if HOOK in text:
                notes.append({"rel": rel, "note": "%s: the file doesn't parse (SyntaxError, line %s)" % (FAILED,
                                                                                                      e.lineno)})
            continue
        if b is not None:
            hooks.append({"rel": rel, "path": f, "lane": lane, "binding": b})
    return hooks, notes


def lanes_without_hook(root=REPO, globs=LANE_GLOBS):
    """The scanned lane folders that hold no hook module (found by parsing, never by a text match)."""
    lanes = sorted({lane for lane, _ in lane_files(root, globs)})
    have = {h["lane"] for h in find_hooks(root, globs)[0]}
    return [ln for ln in lanes if ln not in have]


# ------------------------------------------------------------------------------------------ freeze checks
def git_committed(root, rel):
    """The last commit touching `rel` and the LF SHA-256 of the file as committed there, by read-only git log and
    git show on that one path (c14_run.py's prespec_committed); None when the path was never committed or git isn't
    usable."""
    try:
        r = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H %cI", "--", rel],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        commit, when = r.stdout.split()[:2]
        s = subprocess.run(["git", "-C", str(root), "show", "%s:%s" % (commit, rel)], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if s.returncode != 0:
        return None
    return {"commit": commit, "committed": when, "sha256_lf": L.sha256_lf(s.stdout)}


def _forms(line):
    """A pre-spec line as written, and in the forms a reader might see with its markup undone (the shared rule)."""
    s = unicodedata.normalize("NFKC", html.unescape(line))
    s = _ESCAPE.sub("", "".join(c for c in s if unicodedata.category(c) != "Cf"))
    return line, s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def _line_info(line, named):
    """(the base names in `named` the line names in any of its forms, sorted; how many 64-hex runs it holds in the
    form that shows the most)."""
    forms = _forms(line)
    return (sorted(b for b, pat in named.items() if any(pat.search(f) for f in forms)),
            max(len(_HEX64.findall(f)) for f in forms))


def _table_long_hex(text):
    """Whether `text` is a table line (it starts with "|" in some form once blockquote marks are dropped) that holds
    a hex run of 32 or more in some form once _SQUASH's characters are dropped."""
    forms = _forms(text)
    return (any(_QUOTE.sub("", f).startswith("|") for f in forms) and
            any(_LONG_HEX.search(_SQUASH.sub("", f)) for f in forms))


def lane_code_names(root, lane_rel):
    """The base names of the .py files directly inside the lane folder, which the hash-row rule looks for."""
    return sorted(p.name for p in (Path(root) / lane_rel).glob("*.py") if p.is_file())


def _at(base, ks):
    """"<base> (line N)" or "<base> (lines N, M)": a line named by number, never by its text or a hash."""
    return "%s (line%s %s)" % (base, "s" if len(ks) > 1 else "", ", ".join(str(k) for k in ks))


def code_table(text, lane_rel, names=()):
    """({path: LF SHA-256}, [files listed more than once], [odd lines]) from a pre-spec's code hash table rows for
    files directly inside lane_rel. A row is one line "| <path> | <hash> |", the path in backticks or not (contract
    5.4). The last two lists name lines as "<base> (line N)" and never print a line's text or a hash. An odd line
    is any hash row for a lane code file (the shared hash-row rule above) that the row pattern doesn't read, and any
    parsed row holding a second hash. A table line's long hex run (_table_long_hex) counts as a hash, and in a parsed
    row it is looked for with the parsed hash taken out. The code files are `names` (base names, the folder's .py
    files when module_frozen calls it) and every file a parsed row lists. A table with a repeat or an odd line is
    refused, not read: a reader could see one hash while the check reads another."""
    pat = re.compile(_ROW % re.escape(lane_rel))
    lines = text.splitlines()
    table, rows, rest = {}, {}, {}
    for k, ln in enumerate(lines, 1):
        s = ln.strip()
        m = pat.match(s)
        if m:
            rows.setdefault(m.group(1), []).append(k)
            table[m.group(1)] = m.group(2).lower()
            rest[k] = s[:m.start(2)] + s[m.end(2):]              # the row with its parsed hash taken out
    bases = sorted(set(names) | {p.rsplit("/", 1)[1] for p in rows})
    named = {b: re.compile(r"(?<![A-Za-z0-9_])_*%s_*(?![A-Za-z0-9_])" % re.escape(b), re.I) for b in bases}
    parsed = {k: p.rsplit("/", 1)[1] for p, ks in rows.items() for k in ks}
    info = [(k,) + _line_info(ln, named) + (not ln.strip(), _table_long_hex(rest.get(k, ln)))
            for k, ln in enumerate(lines, 1)]
    odd = {}
    for k, nm, hx, _, lx in info:
        if k in parsed and (hx > 1 or lx):
            odd[k] = parsed[k]                                   # a parsed row with a second hash
        for b in (nm if hx or lx else ()):
            if parsed.get(k) != b:                               # a hash row the row pattern doesn't read for b
                odd.setdefault(k, b)
    block = []
    for k, nm, hx, blank, lx in info + [(0, [], 0, True, False)]:
        if not blank:
            block.append((k, nm, hx or lx))
            continue
        for i, (kh, nh, hh) in enumerate(block):
            if hh and not nh:                                    # a nameless hash line counts for its nearest name
                near = [x for x in reversed(block[:i]) if x[1]] or [x for x in block[i + 1:] if x[1]]
                if near:
                    odd.setdefault(kh, near[0][1][0])
        block = []
    twice = sorted(_at(p.rsplit("/", 1)[1], ks) for p, ks in rows.items() if len(ks) > 1)
    return table, twice, [_at(odd[k], [k]) for k in sorted(odd)]


def prespec_ab(lane_rel, root=REPO, committed=None):
    """FIXROUND rule 4 (a) and (b) for a lane's PRESPEC.md at its fixed path experiments/<lane>/PRESPEC.md.
    (ok, misses, text of PRESPEC.md or None). (a): the first token of PRESPEC.sha256's first line is PRESPEC.md's LF
    SHA-256. (b): PRESPEC.md and PRESPEC.sha256 are committed as they stand (c14_run.py's G0b checks both)."""
    committed = git_committed if committed is None else committed
    md, sha = Path(root) / lane_rel / "PRESPEC.md", Path(root) / lane_rel / "PRESPEC.sha256"
    if not (md.is_file() and sha.is_file()):
        return False, ["%s/PRESPEC.md or its PRESPEC.sha256 doesn't exist" % lane_rel], None
    now = L.file_sha256_lf(md)
    first = sha.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    misses = []
    if tok != now:
        misses.append("(a) %s/PRESPEC.sha256's first line doesn't hold PRESPEC.md's LF SHA-256" % lane_rel)
    for name, p in (("PRESPEC.md", md), ("PRESPEC.sha256", sha)):
        c = committed(root, "%s/%s" % (lane_rel, name))
        if c is None or c.get("sha256_lf") != L.file_sha256_lf(p):
            misses.append("(b) %s/%s isn't committed as it stands" % (lane_rel, name))
    return not misses, misses, md.read_text(encoding="utf-8")


def module_frozen(hook, root=REPO, committed=None):
    """Contract 5.4's checks for one hook module, in its order, stopping at the first stage that misses:
    (1) the owner's PRESPEC.md passes FIXROUND rule 4 (a) and (b); (2) its code hash table has one row for the
    module, and the table lists no file twice and has no odd line (the shared hash-row rule, code_table); (3) the
    module's LF SHA-256 equals that row; (4, C19's addition) every other row of the table equals its file. (ok, [the
    misses of the stage that stopped it]). A miss names files and line numbers, never a hash or a line's text."""
    ok, misses, text = prespec_ab(hook["lane"], root, committed)
    if not ok:
        return False, misses
    table, twice, odd = code_table(text, hook["lane"], lane_code_names(root, hook["lane"]))
    if twice:
        return False, ["%s/PRESPEC.md's code hash table lists %s more than once" % (hook["lane"], "; ".join(twice))]
    if odd:
        return False, ["%s/PRESPEC.md has a hash row for a code file that isn't a table row the row pattern reads, "
                       "or a row with a second hash: %s" % (hook["lane"], "; ".join(odd))]
    row = table.get(hook["rel"])
    if row is None:
        return False, ["%s/PRESPEC.md's code hash table has no row for %s" % (hook["lane"], hook["rel"])]
    if L.file_sha256_lf(Path(root) / hook["rel"]) != row:
        return False, ["%s's LF SHA-256 differs from its row in the frozen table" % hook["rel"]]
    moved = [p for p, h in sorted(table.items()) if p != hook["rel"] and
             (not (Path(root) / p).is_file() or L.file_sha256_lf(Path(root) / p) != h)]
    if moved:
        return False, ["other files of the frozen table differ from their rows: %s" % moved]
    return True, []


# ------------------------------------------------------------------------------------------ loading and checking
def import_hook(hook):
    """Import one hook module under a C19-private name and return its C19_TARGETS object. The module's own folder
    goes first on sys.path, so its sibling imports resolve to its own lane."""
    path = Path(hook["path"])
    name = "c19_hook__%s__%s" % (path.parent.name, path.stem)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, HOOK)


def _is_float(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def entry_problems(e):
    """Why one entry breaks contract 5.2 or 5.3 (an empty list when it doesn't, as far as can be told without
    calling its factory)."""
    if isinstance(e, tuple):
        return ["a (name, target) tuple: the tuple form was dropped (contract 5.2, ask 6)"]
    if not isinstance(e, dict):
        return ["not a dict but %s (contract 5.2)" % type(e).__name__]
    out = []
    miss = [k for k in REQUIRED if k not in e]
    extra = sorted(str(k) for k in e if k not in REQUIRED + OPTIONAL)
    if miss:
        out.append("missing key(s): %s" % ", ".join(miss))
    if extra:
        out.append("unknown key(s): %s" % ", ".join(extra))
    if "name" in e:
        nm = e["name"]
        if not (isinstance(nm, str) and nm.strip()):
            out.append("name must be a non-empty str")
        elif nm.endswith("+reset"):
            out.append("a wrapped (+reset) detector: C19 never feeds sched.segment and can build no S5 placebo, so "
                       "its rows are dropped (contract 1.3, S5, ask 12); list the inner detector instead")
    oc = e.get("oracle_ceiling", False)
    if "oracle_ceiling" in e and not isinstance(oc, bool):
        out.append("oracle_ceiling must be a bool")
    if "channels" in e:
        ch = e["channels"]
        if not (isinstance(ch, tuple) and all(isinstance(c, str) and c for c in ch)):
            out.append("channels must be a tuple of non-empty str")
        else:
            dup = sorted({c for c in ch if ch.count(c) > 1})
            if dup:
                out.append("channels repeat: %s" % dup)
            sched = [c for c in ch if C.is_schedule_channel(c)]
            if sched:
                out.append("declares schedule channel(s) %s, barred from every detector (contract 1.3, ask 10)"
                           % sched)
            orc = [c for c in ch if C.is_oracle_channel(c)]
            if orc and oc is not True:
                out.append("declares oracle channel(s) %s without oracle_ceiling True (contract 1, 1.4, 1.5)" % orc)
    if "factory" in e and not callable(e["factory"]):
        out.append("factory must be callable")
    if "threshold" in e and not (e["threshold"] == "registered" or _is_float(e["threshold"])):
        out.append('threshold must be a finite float or "registered"')
    if "calibration" in e and e["calibration"] not in CALIBRATIONS:
        out.append('calibration must be "none" or "negatives"')
    if "reference" in e:
        r = e["reference"]
        if not (r is None or (isinstance(r, tuple) and len(r) == 2 and all(isinstance(x, str) for x in r)
                              and r[1] in DIRECTIONS)):
            out.append('reference must be None or a (str, "up" or "two") tuple (contract 2.1)')
    return out


def check_entries(obj):
    """(entries, failures). entries: the entries that pass entry_problems, with the optional keys' defaults filled
    in. failures: [(label, reason)], label "the module" when C19_TARGETS itself has the wrong shape, so nothing in it
    runs. Names must be unique in the module, so every entry whose name repeats fails."""
    if not isinstance(obj, list):
        if callable(obj):
            return [], [("the module", "C19_TARGETS is callable: the callable form was dropped (contract 5.2, "
                                       "ask 6)")]
        return [], [("the module", "C19_TARGETS must be a list of dicts (contract 5.2), not %s" %
                     type(obj).__name__)]
    names = [e.get("name") for e in obj if isinstance(e, dict) and isinstance(e.get("name"), str)]
    good, bad = [], []
    for k, e in enumerate(obj):
        nm = e.get("name") if isinstance(e, dict) else None
        label = nm if isinstance(nm, str) and nm.strip() else "entry %d" % k
        why = entry_problems(e)
        if isinstance(nm, str) and names.count(nm) > 1:
            why.append("its name isn't unique in the module")
        if why:
            bad.append((label, "; ".join(why)))
        else:
            good.append(dict({"reference": None, "oracle_ceiling": False}, **e))
    return good, bad


def build_target(entry, ds):
    """A c19_battery.HookTarget for one checked entry on a Dataset, or HookError with the reason: a declared channel
    the cache doesn't hold, a factory that raises, or a detector whose channels differ from the entry's."""
    have = set(C.channel_names(ds.cache))
    miss = [c for c in entry["channels"] if c not in have]
    if miss:
        raise HookError("declares channel(s) the cache doesn't hold: %s" % miss)
    try:
        return C.HookTarget(entry, ds)
    except HookError:
        raise
    except Exception as e:  # noqa: BLE001  any failure is the entry's, reported with its type
        raise HookError("building it raised %s" % C.err_text(e))


def module_sha(path):
    """The module file's LF SHA-256, or None when it can't be read."""
    try:
        return L.file_sha256_lf(path)
    except OSError:
        return None


def hook_rows(ds, real, root=REPO, committed=None, globs=LANE_GLOBS):
    """[(name, target or None, note, module LF SHA-256 or None)] for every hook module the scan finds, in path order.
    The module's LF SHA-256 is read before any import, written on every row the module gives (the C18 handshake:
    c19_real.json carries it as module_sha256_lf on each T5 row), and checked again after the import, so a module
    that changed while C19 imported it fails. A real cache runs a module only after module_frozen passes; a fixture
    cache runs it as it stands. A module or entry that fails gives (name, None, "hook failed: ..." or "not run: hook
    module not frozen (...)", hash), and nothing runs for it."""
    hooks, notes = find_hooks(root, globs)
    out = [(n["rel"], None, n["note"], module_sha(Path(root) / n["rel"])) for n in notes]
    for h in hooks:
        sha = module_sha(h["path"])
        if sha is None:
            out.append((h["rel"], None, "%s: the module can't be read" % FAILED, None))
            continue
        if real:
            ok, misses = module_frozen(h, root, committed)
            if not ok:
                out.append((h["rel"], None, "%s (%s)" % (NOT_FROZEN, "; ".join(misses)), sha))
                continue
        if h["binding"] == "function":
            out.append((h["rel"], None, "%s: C19_TARGETS is a def or class: the callable form was dropped "
                                        "(contract 5.2, ask 6)" % FAILED, sha))
            continue
        try:
            obj = import_hook(h)
        except Exception as e:  # noqa: BLE001
            out.append((h["rel"], None, "%s: importing the module raised %s" % (FAILED, C.err_text(e, root)), sha))
            continue
        if module_sha(h["path"]) != sha:
            out.append((h["rel"], None, "%s: the module changed while C19 imported it" % FAILED, sha))
            continue
        entries, bad = check_entries(obj)
        for label, why in bad:
            out.append(("%s: %s" % (h["rel"], label), None, "%s: %s" % (FAILED, why), sha))
        for e in entries:
            name = "%s: %s" % (h["rel"], e["name"])
            try:
                t = build_target(e, ds)
            except HookError as err:
                out.append((name, None, "%s: %s" % (FAILED, err), sha))
                continue
            t.child_spec = {"kind": "hook", "rel": h["rel"], "path": str(h["path"]), "sha256_lf": sha,
                            "name": e["name"]}
            out.append((name, t, None, sha))
    return out
