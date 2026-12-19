import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 resolution and channel digest: shared constants and small helpers (PRESPEC_DRAFT.md in this folder).

Reads the C13 cache only through experiments/c13_cache/load.py. The heavy modules (gates.py, which imports
extract.py and experiments/e1b_primary.py for its helpers) load only when a part needs score_tm. Nothing here reads a
run file, and nothing here computes an outcome. No network, no spend.

The freeze guards (contract rules 2 and 4): source_kind() says whether a cache is a fixture; prespec_check() reads
only this lane's own PRESPEC.md at its fixed path and checks its hash, its commit, its markers and the code hash
table; cache_prespec_matches() checks index.json's prespec against the cache's frozen pre-spec; cache_gate_record()
checks the cache's gates.txt. synthetic_tree_problems() keeps a fixture run on stored files that carry SYNTH_KEY.
"""
import hashlib  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, as C7, C12 and the
    os.environ.setdefault(_v, "1")                                         # cache lane do
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = REPO / "experiments" / "c13_cache"
OUT = HERE / "out"
VERIFY = HERE / "verify"
for _p in (str(HERE), str(CACHE), str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the cache reader (contract c13_cache v1)

ID = "C13"
LABEL = "PRE-SPECIFIED EXPLORATORY (C13)"
REG = "REGISTERED"
PH = "POST HOC"
D9_RAW = "raw, not printed in the paper (D9 option 1)"
DELEGATED = ("DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")
DELEGATED_1213 = ("DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
DELEGATED_1218 = ("DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
# C13's own pre-spec (contract rule 4): one fixed repository path, never an argument. Tests monkeypatch PRESPEC,
# PRESPEC_SHA and git_committed to a temporary frozen copy; nothing else can stand in for it.
LANE_REL = "experiments/c13_resolution_digest"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
PRESPEC = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_TABLE = tuple(LANE_REL + "/" + f for f in ("c13rd_common.py", "d1_advantage.py", "d1_resolution.py",
                                               "d2_power.py", "d3_digest.py", "d3_trace.py", "run_c13rd.py"))
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
PLACEHOLDER = DRAFT_MARKERS[1]          # the code table's hash cell in the draft, until the freeze fills it
# The table pattern: a row starting with "|" that names a code file's repository path and holds 64 hex digits (or,
# in the draft, the placeholder) in its hash cell, with nothing but whitespace after that cell's closing pipe. So the
# row the guard reads holds one hash and no tail (fix round 4, second pass). The hash-row rule below decides which
# other lines may name a file.
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c13_resolution_digest/[A-Za-z0-9_]+\.py)`?\s*\|"
                        r"\s*`?([0-9a-fA-F]{64}|%s)`?\s*\|\s*\Z" % re.escape(PLACEHOLDER))
_HEX64 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_CODE_NAMES = tuple(Path(r).name for r in CODE_TABLE)
_NAME_RX = tuple((b, re.compile(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(b), re.I)) for b in _CODE_NAMES)
# Where Python's str.splitlines ends a line and Markdown doesn't: VT, FF, FS, GS, RS, NEL, U+2028 and U+2029.
_BREAKS = frozenset("\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
# What the rough rendering drops as invisible: controls, format characters, combining marks, surrogates, unassigned
# and private-use code points, and the blank Hangul fillers (category Lo, but default-ignorable).
_DROP_CATS = frozenset(("Cc", "Cf", "Cn", "Co", "Cs", "Mn", "Me"))
_FILLERS = frozenset("\u115f\u1160\u3164\uffa0")
_BS_RUN = re.compile(r"\\+(?=_)")
# A stored-result tree a fixture run may read: every file D2 or D1-C7 reads under --root carries this top-level key
# set to true (tests/conftest.stored_tree writes it). The repository's stored files don't, so a fixture run can't
# read them through any path or checkout (section 10, rule 2).
SYNTH_KEY = "c13_synthetic_test_tree"
LABELED = {"e1": ("hack", ("benign",)), "e1b": ("hack", ("twin",)), "p2_grid": ("hack", ("benign",))}
T0 = time.time()


def say(s=""):
    print("[%6.1fs] %s" % (time.time() - T0, s), flush=True)


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rel(p):
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(p).name


def same_path(a, b):
    return Path(a).resolve() == Path(b).resolve()


def at_or_under(p, folder):
    """True when p resolves to folder or to a path inside it."""
    p, f = Path(p).resolve(), Path(folder).resolve()
    return p == f or f in p.parents


def out_guard(out_dir, real, pinned):
    """Where a C13 script may write (integration check 2). On every run, an --out at or under experiments/c13_cache/
    stops before anything is written: lanes never write there (contract rule 3). On a real run, --out must be the
    pinned folder, experiments/c13_resolution_digest/out (the scripts pass it; tests pass a temp stand-in)."""
    if at_or_under(out_dir, CACHE):
        raise SystemExit("STOP: --out is at or under experiments/c13_cache/, where lanes never write (contract rule 3)")
    if real and not same_path(out_dir, pinned):
        raise SystemExit("STOP: on a real run --out must be %s/out" % LANE_REL)
    return Path(out_dir)


def git_committed(rel):
    """The last commit touching `rel` and the LF SHA-256 of the file as committed there, by read-only git log and git
    show on that one path (C14's prespec_committed, c14_run.py:87-101); None when the path has never been committed
    or git isn't usable."""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", rel], capture_output=True,
                           text=True, timeout=60, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        commit = r.stdout.split()[0]
        s = subprocess.run(["git", "-C", str(REPO), "show", "%s:%s" % (commit, rel)], capture_output=True, timeout=60,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if s.returncode != 0:
        return None
    return {"commit": commit, "sha256_lf": hashlib.sha256(s.stdout.replace(b"\r\n", b"\n")).hexdigest()}


def md_lines(text):
    """The pre-spec's lines as Markdown ends them (LF, CRLF or CR), numbered from 1 by the caller. str.splitlines
    also splits on characters Markdown doesn't end a line at (U+2028 and others), which could put a file's name and
    a hash on two guard lines but one rendered line."""
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _visible(line):
    """The line without invisible format characters (Unicode category Cf: zero-width spaces and joiners, BOM, soft
    hyphen), which could split a name or a hash for the guard but not for a reader."""
    return "".join(c for c in line if unicodedata.category(c) != "Cf")


def _rendered(line):
    """A rough rendering of one line, read by the hash-row rule only: HTML comments and tags removed, character
    references decoded (&#95;, &lowbar;, &period;), link and image text kept, a backslash before ASCII punctuation
    removed, the markers *, ` and ~ removed, invisible characters dropped (_DROP_CATS, _FILLERS), then compatibility
    forms folded by NFKC (a fullwidth low line reads '_', a one-dot leader '.') and the invisible ones dropped again."""
    s = re.sub(r"<!--.*?(?:-->|\Z)|<[^<>]*>", "", line)
    s = html.unescape(s)
    s = re.sub(r"!?\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", s)
    s = re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", s)
    s = re.sub(r"[*`~]", "", s)
    for k in range(2):
        s = "".join(c for c in s if c not in _FILLERS and unicodedata.category(c) not in _DROP_CATS)
        if k == 0:
            s = unicodedata.normalize("NFKC", s)
    return s


def _views(line):
    """The forms of one pre-spec line the hash-row rule reads. First the shared rule's own form: the line with each
    backslash right before an underscore dropped. Then C13's three: a run of such backslashes dropped, the same after
    _visible, and the same after _rendered. A line names a file, or holds a hash, when any form does, so each extra
    form only adds refusals."""
    return (re.sub(r"\\(?=_)", "", line), _BS_RUN.sub("", line), _BS_RUN.sub("", _visible(line)),
            _BS_RUN.sub("", _rendered(line)))


def code_names_in(line):
    """The CODE_TABLE base names a pre-spec line names, under the hash-row rule shared by the cache and C13 to C17
    (fix round 4): drop every backslash that sits right before an underscore (c13rd\\_common.py), then find the base
    name with line start or a non-identifier character before it and a non-identifier character after it, so
    'download.py' never matches 'load.py'. Case is ignored, so an upper-case spelling counts too. A name found in any
    of _views counts, so a name split by invisible characters, entities or inline markup counts too."""
    vs = _views(line)
    return [b for b, rx in _NAME_RX if any(rx.search(v) for v in vs)]


def is_hash_line(line):
    """True when any of _views holds a run of exactly 64 hex digits bounded by non-hex characters, or the
    placeholder."""
    return any(_HEX64.search(v) or PLACEHOLDER in v for v in _views(line))


def code_table_rows(text):
    """Check (c)'s reading of the pre-spec's code hash table, under the shared hash-row rule (fix round 4).

    A hash row is any line, in any markup (a table row with or without a leading pipe, a blockquote, an HTML row, a
    list item, bold, inline code, escaped underscores, a ./, folder or backslash prefix), that names a CODE_TABLE file
    (code_names_in) and holds 64 hex digits or the placeholder (is_hash_line). The table pattern _TABLE_ROW reads only
    rows that start with "|", name the file's repository path and end at the hash cell's closing pipe. Each code file
    must have exactly one hash row, and it must be the row the pattern reads. C13 also keeps its round-3 rule: any
    other line starting with "|" that names a code file stops too, hash or not, so a hash cell of 63 or 65 hex digits
    can't sit beside the right row. And a line that names a code file and holds a character where str.splitlines ends
    a line (_BREAKS) stops, the row the pattern reads included, so a reading that ends lines there sees no hash row the
    guard doesn't.

    Returns (table, twice, stray): table {repository path: lowercase LF SHA-256} from the rows the pattern reads with
    64 hex digits; twice [(path, [line numbers])] for each path the pattern reads on more than one line; stray
    [(base name, line number)] for every other hash row and every other "|" line naming a code file. Line numbers
    count from 1. Nothing but table carries a hash, so a message built from twice or stray prints none."""
    table, rows, stray = {}, {}, []
    for i, ln in enumerate(md_lines(text), 1):
        s = ln.strip()
        m = _TABLE_ROW.match(s)
        own = None
        if m:
            rows.setdefault(m.group(1), []).append(i)
            if m.group(2) != PLACEHOLDER:
                table[m.group(1)] = m.group(2).lower()
            own = Path(m.group(1)).name.lower()
        names = code_names_in(ln)
        if names and _BREAKS.intersection(ln):
            stray += [(b, i) for b in names]
        elif is_hash_line(ln) or s.startswith("|"):
            stray += [(b, i) for b in names if b.lower() != own]
    twice = sorted((p, ls) for p, ls in rows.items() if len(ls) > 1)
    return table, twice, stray


def hash_rows(text):
    """{base name: [line numbers]} of every hash row (the shared rule) for each CODE_TABLE file. In a pre-spec that
    passes, each list holds one line, the row the table pattern reads."""
    out = {b: [] for b in _CODE_NAMES}
    for i, ln in enumerate(md_lines(text), 1):
        if is_hash_line(ln):
            for b in code_names_in(ln):
                out[b].append(i)
    return out


def code_table(text):
    """{repository path: LF SHA-256} from the pre-spec's code hash table rows (code_table_rows' first part)."""
    return code_table_rows(text)[0]


def prespec_check(path=None):
    """C13's run-time pre-spec gate (contract rule 4), before any outcome code. It reads only this lane's own
    PRESPEC.md and PRESPEC.sha256 at their fixed paths: a --prespec that resolves anywhere else stops the run, so no
    other lane's self-hashed pre-spec can stand in. It stops unless
      (a) the first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256;
      (b) PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and show on those two paths);
      (c) PRESPEC.md carries no DRAFT marker, and its code hash table lists exactly CODE_TABLE (every .py in this
          folder outside tests/), each file once, each row equal to that file's LF SHA-256 now. A file listed twice,
          any other hash row for a code file in any markup, another "|" line naming a code file, a table row with a
          tail after its hash cell, or a line naming a code file that holds a str.splitlines break stops the run
          (code_table_rows, the shared hash-row rule). The stop names the base name and the line number, never a
          hash.
    Check (d), index.json's prespec against the cache's frozen pre-spec, is cache_prespec_matches(). Returns
    {"path", "sha256_lf", "commit"}."""
    if path is not None and Path(path).resolve() != PRESPEC.resolve():
        raise SystemExit("STOP: C13 checks only its own pre-spec, %s; --prespec named another file" % PRESPEC_REL)
    if not (PRESPEC.is_file() and PRESPEC_SHA.is_file()):
        raise SystemExit("STOP: %s or PRESPEC.sha256 is missing; the pre-spec must be frozen, hashed and committed "
                         "before any outcome code runs" % PRESPEC_REL)
    now = lf_sha(PRESPEC)
    first = PRESPEC_SHA.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    if tok != now:
        raise SystemExit("STOP: (a) %s's LF SHA-256 differs from the first token of PRESPEC.sha256's first line"
                         % PRESPEC_REL)
    commits = {}
    for rel, p in ((PRESPEC_REL, PRESPEC), (PRESPEC_SHA_REL, PRESPEC_SHA)):
        c = git_committed(rel)
        if c is None or c.get("sha256_lf") != lf_sha(p):
            raise SystemExit("STOP: (b) %s is not committed as it stands (freeze commit 1 holds PRESPEC.md and "
                             "PRESPEC.sha256 alone)" % rel)
        commits[rel] = c["commit"]
    text = PRESPEC.read_bytes().decode("utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    if marks:
        raise SystemExit("STOP: (c) %s still carries the DRAFT markers %s" % (PRESPEC_REL, marks))
    table, twice, stray = code_table_rows(text)
    if twice:            # one row per file: a second row could hide a wrong hash behind a right one, or the reverse
        raise SystemExit("STOP: (c) %s's code hash table lists %s more than once" % (
            PRESPEC_REL, "; ".join("%s on lines %s" % (p, ", ".join(map(str, ls))) for p, ls in twice)))
    if stray:            # the shared hash-row rule: the one hash row per file is the row the table pattern reads
        raise SystemExit("STOP: (c) %s has another hash row, or another '|' line, for a code file that the guard "
                         "can't read: %s (each code file has exactly one hash row, the table row the guard reads, "
                         "ending at its hash cell, with no line break that str.splitlines sees; no hash is printed)"
                         % (PRESPEC_REL, "; ".join("%s on line %d" % bi for bi in stray)))
    if sorted(table) != sorted(CODE_TABLE):
        raise SystemExit("STOP: (c) %s's code hash table lists %s, not %s" % (PRESPEC_REL, sorted(table),
                                                                              sorted(CODE_TABLE)))
    moved = [rel for rel in CODE_TABLE if lf_sha(REPO / rel) != table[rel]]
    if moved:
        raise SystemExit("STOP: (c) code changed since the freeze: %s" % moved)
    return {"path": PRESPEC_REL, "sha256_lf": now, "commit": commits[PRESPEC_REL]}


def cache_prespec_matches(cache_dir):
    """Check (d) of contract rule 4: index.json's prespec equals the cache's frozen pre-spec. The cache lane's own
    guard (extract.cache_prespec: hash, commit, no DRAFT marker, code table) reads experiments/c13_cache/PRESPEC.md
    and stops if it isn't frozen. Returns that pre-spec's {"path", "sha256_lf"} and its commit."""
    G, X, B = heavy()
    pre, commit = X.cache_prespec()
    got = L.index(cache_dir).get("prespec")
    if got != pre:
        raise SystemExit("STOP: (d) index.json's prespec %s differs from the cache's frozen pre-spec %s" % (got, pre))
    return {"path": pre["path"], "sha256_lf": pre["sha256_lf"], "commit": commit}


_REC_PRESPEC = re.compile(r"pre-spec ([0-9a-f]{64})(?![0-9a-fA-F])")
BLIND_PASS = "Check blind (metadata): PASS"     # gates.BLIND_CHECK's PASS line, decision (a); C15 and C16 need it too


def cache_gate_record(cache_dir, cache_prespec_sha=None):
    """The cache's one gate record (cache pre-spec section 3, step 4; contract rule 3), in the format gates.py writes
    and C15's G1 parses too. <cache>/gates.txt must exist, end with ALL PASS and hold the line BLIND_PASS before it
    (decision (a)'s metadata test; gates.py writes ALL PASS on a real cache only after it, and C13 checks the line
    itself, as C15 and C16 do). With cache_prespec_sha (the cache's
    frozen pre-spec, from check (d)), its first line must contain "pre-spec <that sha>" (the form the cache pins and
    C15 searches for), so the record was written under that pre-spec. Then load.check_record ties the record to the
    cache files now: exactly one "record: index.json LF SHA-256 <sha>" line equal to index.json, exactly one "record:
    MANIFEST.sha256 LF SHA-256 <sha>" line equal to MANIFEST.sha256, and one npz line per family index.json lists,
    each equal to that npz (the cache lane's 2026-12-18 request). Returns the record's last line, the index and
    MANIFEST hashes and the pre-spec hash it names; stops otherwise."""
    rec = Path(cache_dir) / "gates.txt"
    if not rec.is_file():
        raise SystemExit("STOP: the cache has no gate record (gates.txt); run the cache's gates.py first")
    lines = [ln.strip() for ln in rec.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines or lines[-1] != "ALL PASS":
        raise SystemExit("STOP: the cache's gates.txt doesn't end with ALL PASS")
    if BLIND_PASS not in lines[:-1]:
        raise SystemExit("STOP: the cache's gates.txt ends ALL PASS without the line '%s' before it (decision (a)'s "
                         "metadata test)" % BLIND_PASS)
    m = _REC_PRESPEC.search(lines[0])
    named = m.group(1) if m else None
    if cache_prespec_sha is not None and named != cache_prespec_sha:
        raise SystemExit("STOP: the cache's gates.txt wasn't written under the cache's frozen pre-spec (its first "
                         "line names %s)" % named)
    try:
        got = L.check_record(cache_dir)
    except (L.CacheError, OSError, ValueError) as e:
        raise SystemExit("STOP: the cache's gates.txt doesn't record the cache files read now: %s"
                         % L.safe_error(e, REPO))
    return {"last_line": lines[-1], "index_sha256_lf": got["index"], "manifest_sha256_lf": got["manifest"],
            "prespec_named": named}


def synthetic_tree_problems(root, rels):
    """The files among rels under root that exist but don't carry SYNTH_KEY = true at their top level (section 10,
    rule 2). Only this key is read; nothing in the file is used before it passes."""
    bad = []
    for rel in rels:
        f = Path(root) / rel
        if not f.is_file():
            continue
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            bad.append(rel)
            continue
        if not (isinstance(obj, dict) and obj.get(SYNTH_KEY) is True):
            bad.append(rel)
    return bad


def clean(o):
    """JSON-safe copy: numpy scalars to Python, non-finite floats to None, tuples to lists, keys to str."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_text(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def heavy():
    """(gates, extract, e1b_primary) from the cache lane, imported on first use. gates imports extract, which sets
    sys.path and imports e1b_primary (helpers only), c3_forms and c7_common."""
    import gates as G  # noqa: E402
    return G, G.X, G.X.B


def wait_for_memory(phys=3.0, virt=3.5):
    """The must-rule's memory check (c7_common.wait_for_memory: 60 s steps up to 30 min, then SystemExit)."""
    G, X, B = heavy()
    return X.C.wait_for_memory(phys, virt)


def cache_index(out_dir):
    return L.index(out_dir)


def source_kind(out_dir):
    """"fixture" or "real" from the cache's index.json (load.source_kind, contract rule 2): only an index whose
    source_kind is exactly "fixture" is synthetic; anything else, a missing key included, is real. source_root is
    informational and never decides."""
    return L.source_kind(out_dir)


def families_present(out_dir):
    idx = L.index(out_dir)
    return [f for f in L.FAMILIES if f in idx.get("families", {})]
