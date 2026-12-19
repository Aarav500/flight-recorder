import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C16 phase-B driver: model-based detection limits on the C13 cache (PRESPEC_DRAFT.md; frozen as PRESPEC.md).

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c16_detection_limits/c16_run.py \
        --out experiments/c16_detection_limits/out

Real or synthetic is keyed on index.json's "source_kind" only (contract rule 2, load.source_kind): "fixture" takes
the synthetic path with the SYNTHETIC FIXTURE label, and anything else, a missing key included, the real path. A cache
whose index.json says "fixture" but that carries real sources, or that sits at the repository's cache path, stops the
run. On the real path C16 reads its own frozen pre-spec at its fixed path (experiments/c16_detection_limits/PRESPEC.md;
no argument can name another) and runs G0 before anything else (contract rule 4, as C14's G0b): (a) PRESPEC.sha256's
first token equals PRESPEC.md's LF SHA-256; (b) both are committed as they stand (read-only git log and git show on
those two paths); (c) no DRAFT marker, and the code hash table lists c16_common.py, c16_reach.py, c16_run.py and
c16_synth.py once each with their LF SHA-256 now (a path listed twice stops it); (d) index.json's prespec equals the
cache's frozen pre-spec (extract.cache_prespec); (e) the cache is experiments/c13_cache/out, its gates.txt ends ALL PASS
with "Check blind (metadata): PASS" before it, and load.check_record ties the record to this index.json, this
MANIFEST.sha256 and every npz. --out is refused at or under experiments/c13_cache, and on a real cache it must be
experiments/c16_detection_limits/out (contract rule 3). Then it takes the families,
splits, leads and ladder from the code, reads C15's output from its fixed path when it exists (checking C15's label,
its frozen pre-spec, and that C15 ran after C16's freeze), checks memory, reruns the cache's Gate E1b and Gate E1, and
runs C16's own gates. Its gate record goes to <out>/gates_rerun.txt (contract rule 3). Nothing from the cache is
printed until all pass. On a fixture cache it skips G0-G4 and G7 and labels every line SYNTHETIC FIXTURE.

Writes <out>/c16.json, <out>/c16.txt and <out>/gates_rerun.txt. Reads no run file: only the cache, through
experiments/c13_cache/load.py.
"""
import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
C13 = REPO / "experiments" / "c13_cache"
C13_OUT = C13 / "out"
C15_DIR = REPO / "experiments" / "c15_channel_ladder"
C15_OUT = C15_DIR / "out" / "c15.json"
C15_PRESPEC = C15_DIR / "PRESPEC.md"
C15_LABEL = "PRE-SPECIFIED EXPLORATORY (C15)"
LANE_REL = "experiments/c16_detection_limits"
PRESPEC_MD = HERE / "PRESPEC.md"
PRESPEC_SHA = HERE / "PRESPEC.sha256"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
CODE_TABLE = tuple(LANE_REL + "/" + f for f in ("c16_common.py", "c16_reach.py", "c16_run.py", "c16_synth.py"))
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c16_detection_limits/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64})`?"
                        r"\s*\|")
GATES_REC = "gates_rerun.txt"        # C16's own gate record, in its own out folder (contract rule 3)
CACHE_REC = "gates.txt"              # the cache's one record, written by gates.py at extraction
BLIND_PASS = "Check blind (metadata): PASS"   # gates.BLIND_CHECK's PASS line; a real cache's ALL PASS needs it
REAL_OUT = HERE / "out"              # the one --out on a real cache
for _p in (str(HERE), str(C13)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c16_common as C  # noqa: E402  (sets one BLAS thread before numpy loads)
import c16_synth as SY  # noqa: E402
import load as L  # noqa: E402

np = C.np
FAMILIES = ("e1b", "e1")            # this order, on the repository's cache
E1_WINDOW_REGISTERED = 32.0          # experiments/e1_results.md:17, REGISTERED (median event step, no event = -1)
T0 = time.time()


def say(s=""):
    print("[%6.0fs] %s" % (time.time() - T0, s), flush=True)


def stop(msg):
    raise SystemExit("STOP: " + msg)


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def hash_line(sha_file):
    """The first token of the first line of a .sha256 file (contract rule 4: line 1 holds the hash)."""
    lines = Path(sha_file).read_text(encoding="utf-8").splitlines()
    return lines[0].split()[0].lower() if lines and lines[0].split() else None


# ------------------------------------------------------------------------------------------ G0 (contract rule 4)
def git_committed(rel):
    """The last commit touching `rel`, its commit time, and the LF SHA-256 of the file as committed there, by
    read-only git log and git show on that one path (C14's prespec_committed, c14_run.py:107-121); None when the path
    has never been committed or git isn't usable."""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H %cI", "--", rel], capture_output=True,
                           text=True, timeout=60, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        commit, when = r.stdout.split()[:2]
        s = subprocess.run(["git", "-C", str(REPO), "show", "%s:%s" % (commit, rel)], capture_output=True, timeout=60,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if s.returncode != 0:
        return None
    return {"commit": commit, "committed": when, "sha256_lf": hashlib.sha256(s.stdout.replace(b"\r\n", b"\n"))
            .hexdigest()}


_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
_FILL_HEAD = "Fill at freeze"
_TAG = re.compile(r"</?[A-Za-z][^<>]*>|<!--|-->")                # an HTML tag or comment mark (not "< cs" or "<=")
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u180e\u200b\u200c\u200d\u2060\ufeff"), None)
_FILLER = re.compile(r"[\s\-\u2010-\u2015\u2212`*~\\]+")         # whitespace, hyphens, dashes, `, *, ~, backslashes


def _shown(s):
    """s as a reader sees it: HTML entities decoded, tags and comment marks removed, invisible characters dropped."""
    import html  # noqa: E402  (standard library)
    return _TAG.sub("", html.unescape(s)).translate(_INVISIBLE)


def _squash(s):
    """_shown(s) without whitespace, hyphens, dashes, backticks, asterisks, tildes and backslashes, so a hash written
    in groups, with hyphens, with a zero-width space, as entities or over two lines reads as 64 hex digits."""
    return _FILLER.sub("", _shown(s))


def _names_code_file(line):
    """The line names a CODE_TABLE file in any spelling: its base name as a reader sees it (_shown), after undoing
    markdown escapes ("\\_"), turning backslashes into slashes and ignoring case, with no letter, digit or underscore
    just before it."""
    s = _shown(line).replace("\\_", "_").replace("\\", "/").lower()
    return any(re.search(r"(?<![a-z0-9_])" + re.escape(rel.rsplit("/", 1)[1].lower()), s) for rel in CODE_TABLE)


def code_table_rows(text):
    """({path: LF SHA-256}, [paths listed more than once], [odd line labels]) from the pre-spec's code hash table
    rows. One row per file: a second row could hide a wrong hash behind a right one, so G0(c) stops on any repeat (as
    the cache's extract.code_table_rows and C17's prespec_check do). It stops on an odd line too (fix round 4, the
    shared row rule), since a reader could see that line's hash while the gate checks another:
      - anywhere in the file, 64 hex digits outside a parsed row's own hash cell. The search runs over the whole file
        at once, every line but the parsed rows' path and hash cells, after _squash: entities decoded, tags and
        invisible characters removed, and whitespace (line breaks and blank lines too), hyphens, dashes, backticks,
        asterisks, tildes and backslashes dropped. So a hash in groups, hyphenated, with a zero-width space, as
        entities or split over lines or paragraphs is found. Each line the digits touch is odd;
      - inside the "Fill at freeze" section, a line that isn't a parsed row and names a code file in any spelling
        (pipe-less, HTML or entities, blockquote, ./, backslashes, upper case, a bare name, escaped underscores, bold,
        no backticks).
    The pre-spec's prose names the code files without a hash, and outside that section, so it never counts. What the
    rule can't see (a hash in another encoding, or split by other characters) is stated in PRESPEC 16.3."""
    table, twice, odd = {}, set(), []
    in_fill = False
    lines = text.splitlines()
    stream, owner = [], []                     # the squashed text in file order, and the line each character came from
    for i, ln in enumerate(lines):
        if ln.startswith("## "):
            in_fill = ln.rstrip().endswith(_FILL_HEAD)
        m = _TABLE_ROW.match(ln.strip())
        rest = ln
        if m:
            if m.group(1) in table:
                twice.add(m.group(1))
            table[m.group(1)] = m.group(2).lower()
            rest = "|" + ln.strip()[m.end():]       # a parsed row's other cells are read like any other text
        elif in_fill and _names_code_file(ln):
            odd.append(i)
        sq = _squash(rest)
        stream.append(sq)
        owner += [i] * len(sq)
    flat = "".join(stream)
    for h in _HEX64.finditer(flat):
        odd += owner[h.start():h.end()]
    return table, sorted(twice), [_odd_label(lines[i], i) for i in sorted(set(odd))]


def _odd_label(line, i):
    """"<base> (line N)" for an odd line that names a code file, else "line N". Never the line's text, so a STOP
    prints no hash (the shared row rule, 2026-12-18)."""
    s = _shown(line).replace("\\_", "_").replace("\\", "/").lower()
    names = [rel.rsplit("/", 1)[1] for rel in CODE_TABLE
             if re.search(r"(?<![a-z0-9_])" + re.escape(rel.rsplit("/", 1)[1].lower()), s)]
    return "%s (line %d)" % (names[0], i + 1) if names else "line %d" % (i + 1)


def code_table(text):
    """{path: LF SHA-256} from the pre-spec's code hash table rows (code_table_rows without the repeats)."""
    return code_table_rows(text)[0]


def g0_checks(cache_dir, idx, md=None, sha=None, committed=git_committed, cache_prespec=None, cache_out=None):
    """G0 (a)-(e) on a real cache, in order; the first miss stops. Returns (lines, {path, sha256_lf, commit,
    committed, code_sha256_lf}). The keyword arguments exist for the tests (a temporary frozen copy); c16_run passes
    none of them."""
    md = PRESPEC_MD if md is None else Path(md)
    sha = PRESPEC_SHA if sha is None else Path(sha)
    cache_out = C13_OUT if cache_out is None else Path(cache_out)
    lines = []
    if not (md.is_file() and sha.is_file()):
        stop("G0(a): no frozen pre-spec: %s and PRESPEC.sha256 must exist and be committed before C16 reads a real "
             "cache (contract rule 4; the draft is not a pre-spec)" % PRESPEC_REL)
    now = lf_sha(md)
    tok = hash_line(sha)
    if tok != now:
        stop("G0(a): PRESPEC.md's LF SHA-256 %s differs from line 1 of PRESPEC.sha256 (%s)" % (now, tok))
    lines.append("G0(a) PRESPEC.md LF SHA-256 %s equals line 1 of PRESPEC.sha256: True" % now)
    got = {}
    for rel, path in ((PRESPEC_REL, md), (PRESPEC_SHA_REL, sha)):
        c = committed(rel)
        if c is None or c.get("sha256_lf") != lf_sha(path):
            stop("G0(b): %s is not committed as it stands (freeze commit 1 holds PRESPEC.md and PRESPEC.sha256 "
                 "alone)" % rel)
        got[rel] = c
    lines.append("G0(b) PRESPEC.md and PRESPEC.sha256 committed as they stand (commit %s): True"
                 % got[PRESPEC_REL]["commit"])
    text = md.read_text(encoding="utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    if marks:
        stop("G0(c): PRESPEC.md still carries the DRAFT markers %s" % marks)
    table, twice, odd = code_table_rows(text)
    if twice:
        stop("G0(c): PRESPEC.md's code hash table lists %s more than once" % twice)
    if odd:
        stop("G0(c): PRESPEC.md has lines that name a code file or carry a hash outside the parsed table rows: %s"
             % odd[:3])
    if sorted(table) != sorted(CODE_TABLE):
        stop("G0(c): PRESPEC.md's code hash table lists %s, not %s" % (sorted(table), sorted(CODE_TABLE)))
    moved = [rel for rel in CODE_TABLE if lf_sha(REPO / rel) != table[rel]]
    if moved:
        stop("G0(c): code changed since the freeze: %s" % moved)
    lines.append("G0(c) no DRAFT marker; code hash table matches %s, with no repeated or odd row: True"
                 % ", ".join(r.rsplit("/", 1)[1] for r in CODE_TABLE))
    if cache_prespec is None:
        import extract as X  # noqa: E402  (the cache lane's; read-only)
        cache_prespec = X.cache_prespec
    try:
        pre_c, commit_c = cache_prespec()
    except SystemExit as e:
        stop("G0(d): the cache's pre-spec isn't frozen (%s)" % e)
    if idx.get("prespec") != pre_c:
        stop("G0(d): index.json's prespec %s differs from the cache's frozen pre-spec %s" % (idx.get("prespec"), pre_c))
    lines.append("G0(d) index.json's prespec equals the cache's frozen pre-spec %s (commit %s): True"
                 % (pre_c["sha256_lf"], commit_c))
    if Path(cache_dir).resolve() != cache_out.resolve():
        stop("G0(e): the real cache must be experiments/c13_cache/out, not %s" % Path(cache_dir).name)
    rec = Path(cache_dir) / CACHE_REC
    rl = [ln.strip() for ln in rec.read_text(encoding="utf-8").splitlines() if ln.strip()] if rec.is_file() else []
    if not (rl and rl[-1] == "ALL PASS" and BLIND_PASS in rl[:-1]):
        stop("G0(e): the cache's %s doesn't end ALL PASS with '%s' before it (contract rules 3 and 5)"
             % (CACHE_REC, BLIND_PASS))
    try:
        L.check_record(Path(cache_dir))
    except (L.CacheError, OSError, ValueError) as e:
        stop("G0(e): the cache's %s doesn't record this cache's files (%s)" % (CACHE_REC,
                                                                            L.safe_error(e, REPO, Path(cache_dir))))
    lines.append("G0(e) the cache's %s ends ALL PASS after '%s', and load.check_record ties it to this index.json, "
                 "MANIFEST.sha256 (%s) and every npz: True" % (CACHE_REC, BLIND_PASS,
                                                              L.file_sha256_lf(Path(cache_dir) / L.MANIFEST)))
    return lines, {"path": PRESPEC_REL, "sha256_lf": now, "commit": got[PRESPEC_REL]["commit"],
                   "committed": got[PRESPEC_REL]["committed"], "code_sha256_lf": table}


_NS_PREFIX = re.compile(r"^(?:[\\/]{2}[?.][\\/]|[\\/]\?\?[\\/])")   # \\?\, \\.\ or \??\, either slash
_NS_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_NS_UNC = re.compile(r"^UNC[\\/]", re.I)


def _plain(p):
    """The path without a leading Windows namespace prefix (\\\\?\\, \\\\.\\ or \\??\\, either slash), which
    Path.resolve keeps, so that a prefixed spelling compares equal to the plain one (fix round 4). Only a drive path
    (X:\\...) or a UNC path (UNC\\server\\share\\...) may follow the prefix. Any other device or volume name (a volume
    GUID, GLOBALROOT, a physical drive) stops the run: stripped, it would leave a relative path that resolves under the
    working folder, not where Windows would write (the round's second verify pass)."""
    s = str(p)
    m = _NS_PREFIX.match(s)
    if not m:
        return Path(s)
    rest = s[m.end():]
    if _NS_DRIVE.match(rest):
        return Path(rest)
    if _NS_UNC.match(rest):
        return Path("\\\\" + rest[4:])
    stop("--out starts with a Windows namespace prefix that isn't followed by a drive (X:\\) or UNC\\ path; C16 "
         "doesn't read device or volume names (contract rule 3)")


def _same(a, b):
    """a and b name one folder: equal after normcase, or both exist and os.path.samefile says so."""
    if os.path.normcase(str(a)) == os.path.normcase(str(b)):
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def out_check(out, real):
    """--out (contract rule 3): never at or under experiments/c13_cache (a lane never writes there), and on a real cache
    exactly experiments/c16_detection_limits/out (REAL_OUT). A \\\\?\\, \\\\.\\ or \\??\\ prefix before a drive or
    UNC path is removed first, and any other prefix stops the run (_plain). Then the resolved folder and each of its
    ancestors are compared with the cache folder by normcase and, where both exist, by os.path.samefile, which covers
    case, separators, "..", 8.3 names, junctions and admin shares. Returns the resolved folder, and main writes only
    there, so the folder checked is the folder written. Stops otherwise."""
    o = _plain(out).resolve()
    c13 = C13.resolve()
    if o == c13 or c13 in o.parents or any(_same(p, c13) for p in [o] + list(o.parents)):
        stop("--out is at or under experiments/c13_cache: a lane never writes there; C16 writes its own out folder "
             "(contract rule 3)")
    if real and not _same(o, Path(REAL_OUT).resolve()):
        stop("on a real cache --out must be %s/out (contract rule 3)" % LANE_REL)
    return o


def fixture_check(idx, cache_dir):
    """True only for a fixture cache: index.json's source_kind is "fixture" (contract rule 2, load.source_kind; never
    source_root or a path). A cache labelled fixture that carries real sources or sits at the repository's cache path
    stops the run, so a relabelled real cache can't skip the pre-spec and the gates."""
    if L.source_kind(idx=idx) != "fixture":
        return False
    bad = []
    if Path(cache_dir).resolve() == C13_OUT.resolve():
        bad.append("it is the repository's cache folder")
    for fam, F in (idx.get("families") or {}).items():
        if F.get("inputs"):
            bad.append("%s lists real inputs" % fam)
        for r in F.get("runs", []):
            sp = str(r.get("source_path") or "")
            if not sp.startswith("fixture:") or r.get("source_sha256_lf") or r.get("extra_sources"):
                bad.append("%s run %s has source %r" % (fam, r.get("run_id"), sp))
                break
    if bad:
        stop("a cache labelled fixture carries real sources (%s); refusing to skip the pre-spec and the gates"
             % "; ".join(bad[:3]))
    return True


def memory_gb():
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
           "ConvertTo-Json -Compress"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
        d = json.loads(out)
        return d["FreePhysicalMemory"] / 1024 ** 2, d["FreeVirtualMemory"] / 1024 ** 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return 0.0, 0.0


def wait_for_memory(phys=3.0, virt=3.5, step=60, limit=1800):
    waited = 0
    while True:
        p, v = memory_gb()
        say("memory: free physical %.2f GB, free virtual %.2f GB (need %.1f / %.1f)" % (p, v, phys, virt))
        if p >= phys and v >= virt:
            return {"free_physical_gb": round(p, 2), "free_virtual_gb": round(v, 2), "waited_s": waited}
        if waited >= limit:
            stop("MEMORY SHORT after %d s: free physical %.2f GB, free virtual %.2f GB" % (waited, p, v))
        time.sleep(step)
        waited += step


# ------------------------------------------------------------------------------------------ gates
SECOND_WAY_TOL = 1e-6


def math_selftest():
    """G5: the bound formulas and the KL computation on synthetic numbers only."""
    ok = []
    dn = C.need(0.8, 0.05)
    ok.append(("d_Bern(0.8 || 0.05) = 1.9065 nats (hand: 0.8 ln 16 + 0.2 ln(0.2/0.95))",
               abs(dn - (0.8 * math.log(16) + 0.2 * math.log(0.2 / 0.95))) < 1e-12 and abs(dn - 1.9065) < 5e-4))
    ok.append(("steps needed at kappa 0.05 = 39", C.steps_needed(dn, 0.05) == 39))
    ok.append(("pbar inverts d_Bern", abs(C.d_bern(C.pbar(0.1, 0.5), 0.1) - 0.5) < 1e-9))
    g1 = [math.inf] * 30 + [0.0] * 70
    ok.append(("pooled ceiling, theory note G1: pbar(0.1, Kbar) = 1 >= the reachable 0.400 (the averaged form gives "
               "0.370)", C.pooled_ceiling(0.1, g1, 100) == 1.0
               and abs(sum(C.pbar(0.1, k) for k in g1) / 100 - 0.37) < 1e-12))
    rng = np.random.default_rng(C.SEED)
    d = 3
    phi = np.array([0.5, 0.8, -0.3])
    A = rng.standard_normal((d, d))
    Sig = A @ A.T * 0.02 + 0.02 * np.eye(d)
    Bm = np.array([[0.02, 0.005, 0.0], [0.005, 0.01, 0.0], [0.0, 0.0, 0.0]])
    P = C.Precision({"phi": phi, "Sig": Sig, "Gam": SY.stationary_gamma(phi, Sig), "B": Bm}, 30)
    F = rng.standard_normal((1, 30, d)) * 0.3
    K = P.bilinear(F, F, np.ones((1, 30), bool))
    ref = [SY.dense_K(F[0, :w], phi, Sig, Bm) for w in (1, 15, 30)]
    ok.append(("Woodbury KL equals the dense Gaussian KL (1e-9 relative)",
               all(abs(K[0, w - 1] - r) <= 1e-9 * max(1.0, r) for w, r in zip((1, 15, 30), ref))))
    ok.append(("K(t) non-decreasing", bool(np.all(np.diff(K[0]) >= -1e-12))))
    v = (C.vhat(np.eye(2), np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([[1.0, 0.0], [-1.0, 0.0]]),
                np.array([[0.0, 1.0], [0.0, -1.0]])))
    ok.append(("V_hat of a known product: 1 x 4 + 1 x 4 - 0 = 8 (hand)", abs(v - 8.0) < 1e-12))
    return ok


def start_base_check(B, cache, chans):
    """G7: on every run and channel, C16's base and start (c16_common.base_start) equal e1b_primary's: dev_up(y)
    equals max(y - base, 0) at finite steps and 0 elsewhere, and causal_start(y) equals the start. Returns
    (pass, series checked, series that differ). It fails when no series was checked."""
    T = np.asarray(cache["T"], int)
    n = bad = 0
    for c in chans:
        key = "c:" + c
        if key not in cache:
            continue
        for i in range(len(cache["run_id"])):
            y = np.asarray(cache[key][i, :T[i]], float)
            b, s = C.base_start(y)
            du = B.dev_up(y)
            if b is None:
                ok = du is None
            else:
                mine = np.where(np.isfinite(y), np.maximum(y - b, 0.0), 0.0)
                ok = du is not None and B.causal_start(y) == s and np.array_equal(mine, np.asarray(du, float))
            n += 1
            bad += 0 if ok else 1
    return bad == 0 and n > 0, n, bad


def pairing_check(B, G, c, twin):
    """G3: C16's pairing (c16_common.pairs_of) equals e1b_primary.pair_runs on this family's runs (decision c16 Q9):
    the same partner for every hacking run (None included) and the same unpaired other-arm runs. Returns (ok,
    detail)."""
    runs = G.cache_runs(c)
    hack, tw = G.arms(runs, "hack", (twin,))
    try:
        pr, unp = B.pair_runs(hack, tw)
        mine, unp_m = C.pairs_of(c["arm"], c["task"], c["seed"], "hack", twin)
    except ValueError as e:
        return False, "pairing raised: %s" % e

    def key(r):
        return None if r is None else (str(r["task"]), int(r["seed"]))
    theirs = {key(h): key(t) for h, t in pr}
    unp_t = sorted(key(t) for t in unp)

    def ck(i):
        return None if i is None else (str(c["task"][i]), int(c["seed"][i]))
    mine_d = {ck(i): ck(j) for i, j in mine}
    unp_c = sorted(ck(j) for j in unp_m)
    ok = bool(theirs) and mine_d == theirs and unp_c == unp_t
    return ok, "%d hacking runs, %d paired by seed or seed order, %d hacking runs unpaired, %d other-arm runs unpaired" \
        % (len(theirs), sum(v is not None for v in theirs.values()), sum(v is None for v in theirs.values()), len(unp_t))


def c15_ladder(src=None):
    """C15's LADDER, read from experiments/c15_channel_ladder/c15_common.py as a literal (no C15 module is imported).
    None when the file or the assignment is missing."""
    import ast   # noqa: E402
    path = Path(src) if src else C15_DIR / "c15_common.py"
    if not path.is_file():
        return None
    lit = None
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LADDER" for t in node.targets):
            try:
                lit = ast.literal_eval(node.value)
            except ValueError:
                return None
    if lit is None:
        return None
    return tuple((str(n), tuple(str(c) for c in chs)) for n, chs in lit)


def ladder_check(src=None):
    """G1b (PRESPEC_DRAFT.md 3.2, contract rule 7): C15's LADDER equals C16's copy, c16_common.C15_LADDER."""
    lit = c15_ladder(src)
    ok = lit is not None and lit == C.C15_LADDER
    return ok, "G1b: C15's LADDER (read from its source as a literal) equals c16_common.C15_LADDER: %s" % ok


def gates_real(cache_dir, caches, chans):
    """The cache's Gate E1b and Gate E1 (rerun), G1b, then G3, G4, G7 per family and G2 on E1. Returns (pass,
    lines)."""
    import gates as G   # noqa: E402  C13 gates (imports extract, e1b_primary, c3_forms, c7_common)
    lines, ok_all = [], True
    for fam in ("e1b", "e1"):
        ok, ls = G.GATES[fam](Path(cache_dir), REPO)
        lines += ls + ["%s (rerun): %s" % (G.NAMES[fam], "PASS" if ok else "FAIL")]
        ok_all &= ok
    ok, ln = ladder_check()
    lines.append(ln)
    ok_all &= ok
    B = G.B
    for fam in FAMILIES:
        c = caches[fam]
        twin = C.TWIN_ARM[fam]
        ok, det = pairing_check(B, G, c, twin)
        lines.append("G3 %s: C16's pairing equals e1b_primary.pair_runs (same seed, then seed order): %s (%s)"
                     % (fam, ok, det))
        ok_all &= ok
        want = L.HACK_EVENT_SOURCE[fam]
        src = [str(c["event_source"][i]) for i in range(len(c["arm"])) if str(c["arm"][i]) == "hack"]
        ok = bool(src) and all(s == want for s in src)
        lines.append("G4 %s: every hacking event carries event_source %r (load.HACK_EVENT_SOURCE): %s"
                     % (fam, want, ok))
        ok_all &= ok
        ok, n, bad = start_base_check(B, c, chans)
        ok = ok and bool(chans)
        lines.append("G7 %s: C16's base and start equal e1b_primary.dev_up and causal_start on %d series (%d differ; "
                     "no series checked fails): %s" % (fam, n, bad, ok))
        ok_all &= ok
    e1 = caches["e1"]
    evs = sorted(int(e) if int(e) >= 0 else -1 for e, a in zip(e1["event"], e1["arm"]) if str(a) == "hack")
    med = float(np.median(evs)) if evs else float("nan")
    ok = med == E1_WINDOW_REGISTERED
    lines.append("G2 E1: median event step over the hacking runs (no event = -1) = %s, REGISTERED 32.0 "
                 "(experiments/e1_results.md:17): %s" % (med, ok))
    ok_all &= ok
    return ok_all, lines


# ------------------------------------------------------------------------------------------ channels
def ladder_from(path):
    if not path:
        return C.LADDER
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple((str(n), tuple(str(c) for c in chs)) for n, chs in obj["ladder"])


def usable(cache, chans, arms):
    """Channels kept for a family (PRESPEC_DRAFT.md 3.3): in the cache; at least 6 finite values in every hacking and
    twin run; finite on at least half of the steps from each run's start to its end, pooled. Returns (kept,
    {dropped channel: reason})."""
    keep, drop = [], {}
    rows = [i for i in range(len(cache["arm"])) if str(cache["arm"][i]) in arms]
    T = np.asarray(cache["T"], int)
    for c in chans:
        key = "c:" + c
        if key not in cache:
            drop[c] = "not in the cache"
            continue
        tot = fin = 0
        bad = False
        for i in rows:
            y = cache[key][i, :T[i]]
            f = np.flatnonzero(np.isfinite(y))
            if len(f) < C.MIN_FINITE:
                bad = True
                break
            s = int(f[C.BASE_N - 1]) + 1
            tot += T[i] - s
            fin += int(np.isfinite(y[s:]).sum())
        if bad:
            drop[c] = "fewer than 6 finite values in a run"
        elif tot == 0 or fin / tot < 0.5:
            drop[c] = "finite on under half of the steps"
        else:
            keep.append(c)
    return keep, drop


# ------------------------------------------------------------------------------------------ C15's output
C15_KEYS = ("pre1", "pre4", "pre8", "pre16")      # C15's pre-event points (K_GRID); each is inside C16's k = 1 window
C15_STATUSES = ("above", "time-only", "saturated", "floor")
C15_UNCHECKED = ("UNINFORMATIVE", "NOT_ESTIMABLE", "SATURATED")


def _utc(s):
    """A UTC datetime from C15's run stamp (%Y%m%dT%H%MZ) or git's ISO commit time; None if unreadable."""
    if not s:
        return None
    for fmt in ("%Y%m%dT%H%MZ",):
        try:
            return datetime.datetime.strptime(str(s), fmt).replace(tzinfo=datetime.timezone.utc)
        except ValueError:
            pass
    try:
        return datetime.datetime.fromisoformat(str(s)).astimezone(datetime.timezone.utc)
    except ValueError:
        return None


def c15_load(path, real, frozen=None):
    """C15's output (PRESPEC_DRAFT.md 6.3). On the repository's data it's read from its fixed path whenever it exists,
    never chosen: --c15 may only name that path. Its header must carry C15's label and the LF SHA-256 of C15's frozen
    PRESPEC.md (the one line 1 of its PRESPEC.sha256 logs), and its run stamp must fall at or after the minute of
    C16's freeze commit (frozen["committed"]): C16's pre-spec was fixed before C15's numbers existed, so no hash of
    C15's output is filled in at freeze. On a fixture cache --c15 may name any file (tests). Returns (obj or None,
    info)."""
    if not real:
        if not path:
            return None, {"status": "absent"}
        p = Path(path)
        return json.loads(p.read_text(encoding="utf-8")), {"status": "read (fixture run, not checked)",
                                                          "sha256_lf": lf_sha(p)}
    if path and Path(path).resolve() != C15_OUT.resolve():
        stop("on the repository's data C15's output is read from %s only" % C15_OUT.relative_to(REPO).as_posix())
    if not C15_OUT.is_file():
        return None, {"status": "absent"}
    sha = lf_sha(C15_OUT)
    obj = json.loads(C15_OUT.read_text(encoding="utf-8"))
    h = obj.get("header") or {}
    if h.get("label") != C15_LABEL:
        stop("C15's output isn't labelled %s" % C15_LABEL)
    s = C15_PRESPEC.with_suffix(".sha256")
    if not (C15_PRESPEC.is_file() and s.is_file()):
        stop("C15's PRESPEC.md or its PRESPEC.sha256 is missing")
    cur = lf_sha(C15_PRESPEC)
    if hash_line(s) != cur or (h.get("prespec") or {}).get("sha256_lf") != cur:
        stop("C15's output wasn't made under C15's frozen PRESPEC.md")
    ran, froze = _utc(h.get("run_utc")), _utc((frozen or {}).get("committed"))
    if ran is None or froze is None or ran < froze.replace(second=0, microsecond=0):
        stop("C15's output (run %s) predates C16's freeze commit (%s), or a time is unreadable: C16's pre-spec must be "
             "frozen before C15 runs (PRESPEC_DRAFT.md 6.3)" % (h.get("run_utc"), (frozen or {}).get("committed")))
    return obj, {"status": "read", "path": C15_OUT.relative_to(REPO).as_posix(), "sha256_lf": sha,
                 "c15_prespec_sha256_lf": cur, "c15_run_utc": h.get("run_utc")}


def c15_af(obj, fam):
    """Reading 1's A^- <= F condition, read from C15's own verdicts only (contract rule 6): the status map
    results["families"][fam]["rows"]["status"][key][row] for the pre-event keys, and reading["code"]. "above" (above
    the leak floor) blocks LIMITED; "time-only", "saturated" and "floor" don't. C16 never re-derives C15's rule and
    never reads maxT_crit95_L0_L3, oracle_row or hit_rate. None when C15's output is absent. checked is False when no
    status was read or C15's code is UNINFORMATIVE, NOT_ESTIMABLE or SATURATED. layout_error is set when the status
    map is missing or holds a status C15 doesn't write (c16_run stops on it on a real cache)."""
    if obj is None:
        return None
    R = (obj.get("families") or {}).get(fam)
    out = {"checked": False, "above": [], "statuses_read": 0, "c15_code": None, "layout_error": None}
    if not R:
        out["layout_error"] = "no family %s in C15's output" % fam
        return out
    rows = R.get("rows") or {}
    st = rows.get("status")
    code = (R.get("reading") or {}).get("code")
    out["c15_code"] = code
    if not isinstance(st, dict):
        out["layout_error"] = "C15's output has no rows['status'] map (contract rule 6)"
        return out
    read = 0
    for key in C15_KEYS:
        m = st.get(key) or {}
        if not isinstance(m, dict):
            out["layout_error"] = "rows['status'][%s] isn't a map" % key
            return out
        for row, s in sorted(m.items()):
            if s not in C15_STATUSES:
                out["layout_error"] = "rows['status'][%s][%s] is %r, not one of %s" % (key, row, s, C15_STATUSES)
                return out
            read += 1
            if s == "above":
                out["above"].append([key, row])
    out["statuses_read"] = read
    out["checked"] = bool(read and code is not None and code not in C15_UNCHECKED)
    return out


# ------------------------------------------------------------------------------------------ report
def f3(x):
    if x is None:
        return "NA"
    if isinstance(x, str):
        return x
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    if isinstance(x, float) and not math.isfinite(x):
        return "NA"
    return "%.3f" % x if isinstance(x, float) else str(x)


def _bd(row, name):
    return (row.get("bounds") or {}).get(name) or {}


def text_report(res):
    L_ = []
    h = res["header"]
    L_ += ["C16 detection limits: %s" % h["label"], "pre-spec: %s" % json.dumps(h["prespec"]),
           "cache: source_kind %s, contract %s, MANIFEST.sha256 LF %s" % (h["cache_source_kind"], h["contract"],
                                                                         h["cache_manifest_sha256_lf"]),
           "C15 output: %s" % json.dumps(h["c15"]),
           "alpha 0.10 and 5/48 (%.4f), both deciding; targets %s, hit rates among the hacking runs with a pre-event "
           "window; k primary %d; Kbar^+ = cross-fitted Kbar + z_0.95 "
           "sqrt(V_hat) over %d splits; self-check %d splits; seeds per (family, rung, k) from %d; numpy %s"
           % (C.ALPHAS[1][1], list(C.TARGETS), C.K_PRIMARY, h["cf_splits_point"], h["sc_splits"], C.SEED, h["numpy"]),
           "Every E1 and E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows).",
           h.get("target_choice", C.TARGET_CHOICE),
           "Labels: every target reading below, per rung and per family, prints POST HOC, since its denominator is "
           "the CHOICE above (%s). The model checks (identity screen, twin law, self-check 4a and 4b), the per-run "
           "numbers and the gates keep the label %s." % (h.get("target_label", C.TARGET_LABEL), h["label"]),
           "Every reading: " + C.C12_CAVEAT, ""]
    for g in res.get("gates", []):
        L_.append("gate: " + g)
    for fam, fr in res["families"].items():
        L_ += ["", "== %s (%s v %s) ==" % (fam, "hack", C.TWIN_ARM.get(fam, "twin")),
               "channels dropped: %s" % json.dumps(fr["dropped"]),
               "widest deciding rung: %d channels" % fr["widest"],
               "targets not reachable at this size (PRESPEC_DRAFT.md 16.2, not run): %s [POST HOC]"
               % (", ".join("%.2f" % t for t in fr["unreachable"]) or "none"),
               "hacking runs with a pre-event window, per rung (the targets' denominator; the timing cap on any "
               "detector's hit rate over all hacking runs is n_win / n_hack): %s" % json.dumps(fr.get("window_runs")),
               "C15 status read: %s" % json.dumps(fr["c15_af"])]
        for rung, rr in fr["rungs"].items():
            if "skipped" in rr:
                L_.append("%s skipped: %s" % (rung, rr["skipped"]))
                continue
            row = rr["k%d" % C.K_PRIMARY]
            pp, pc = row["point"]["plug"], row["point"]["cf"]
            bp = _bd(row, "pooled")
            rd = rr["readings"]
            tags = ["ORACLE LEVEL (holds the strict oracle that dates the event)"] if rung in C.ORACLE_ROWS else []
            L_.append("%s d=%d (%s)%s" % (rung, row["d"], ", ".join(row["channels"]),
                                          (" " + "; ".join(tags)) if tags else ""))
            ident = row["identity"]
            L_.append("  identity screen: %s, moving share %s %s" % (
                "FLAGGED" if ident.get("unbounded") else "clear", f3(ident.get("share")),
                json.dumps(ident.get("screens"))))
            L_.append("  hacking runs %d: no event %d, event with an empty pre-event window %d, with a window %d "
                      "(n_win); median window W_med %s steps"
                      % (pp["n_hack"], pp["n_hack"] - pp["n_event"], pp["n_event"] - pp["n_nonempty"],
                         pp["n_nonempty"], f3(pp["W_med"])))
            L_.append("  the targets are hit rates among the %d runs with a window; over all %d hacking runs no "
                      "detector's hit rate can pass %s (the timing cap n_win / n_hack, strictly-before rule), and a "
                      "target M here is M x %s over all runs (%s)"
                      % (pp["n_nonempty"], pp["n_hack"], f3(pp["cap_all_runs"]), f3(pp["cap_all_runs"]),
                         ", ".join("%.2f -> %s" % (tg, f3(tg * pp["cap_all_runs"])) for tg in C.TARGETS)))
            L_.append("  pooled Kbar over the runs with a window: cross-fit %s, 95%% interval [%s, %s] (point +- 1.96 "
                      "sqrt(V_hat)), Kbar^+ %s (sqrt(V_hat) %s, %d of %d splits with V_hat < 0); plug-in %s (biased "
                      "up, printed only); median per-run K cross-fit %s, plug-in %s"
                      % (f3(bp.get("K")), f3((bp.get("ci95") or [None, None])[0]),
                         f3((bp.get("ci95") or [None, None])[1]), f3(bp.get("upper")), f3(bp.get("sd")),
                         bp.get("v_neg_splits", 0), bp.get("splits", 0), f3(pp["Kbar"]), f3(pc["K_med"]),
                         f3(pp["K_med"])))
            for at, a in C.ALPHAS:
                L_.append("  alpha %.4f: ceiling pbar(alpha, cross-fit point) %s; Pinsker TV form %s; model's "
                          "event-known hit rate (reported only) %s over the runs with a window, %s over all hacking "
                          "runs (no event or an empty window a miss)"
                          % (a, f3(pc["ceiling_point_" + at]), f3(pc["tv_form_" + at]), f3(pc["model_tpr_" + at]),
                             f3(pc.get("model_tpr_all_runs_" + at))))
                for tg in C.TARGETS:
                    key = "%s_%.2f" % (at, tg)
                    t = rd["targets"][key]
                    L_.append("    1-beta %.2f: need %s nats (d_Bern; the model's own test needs %s); ceiling "
                              "pbar(alpha, Kbar^+) %s, plus the identity share %s; steps needed at the median peak "
                              "rate %s v W_med %s; reading %s [POST HOC]"
                              % (tg, f3(pc["need_" + key]), f3(pc["need_gauss_" + key]), f3(t["ceiling_plus"]),
                                 f3(t["ceiling_used"]), f3(pc["t_need_" + key]), f3(pc["W_med"]), t["verdict"]))
            tw = _bd(row, "twin_law")
            L_.append("  twin-law check: cross-fit K of the twins' excess on partner-event bins %s, lower bound K - "
                      "z_0.95 sqrt(V_hat) %s (%s)" % (f3(tw.get("K")), f3(rd["twin_law_K_lower"]),
                                                      "FAILS" if rd["twin_fail"] else "passes"))
            sc = row.get("self_check")
            if sc:
                L_.append("  self-check (C16's own model detector at FPR %.2f, held-out halves; C15 supplies no "
                          "hit-rate rows): TPR %s, FPR %s, separation %s over %d scored (%d per split); the model "
                          "says TPR %s, separation %s; 4a overstates %s; 4b %s"
                          % (sc["alpha"], f3(sc["tpr"]), f3(sc["fpr"]), f3(sc["sep"]), sc["n_scored"],
                             sc.get("n_per_split", 0), f3(sc.get("model_tpr")), f3(sc.get("model_sep")),
                             rd["sc_overstates"], json.dumps(rd["sc_4b"])))
            md = row["model"]
            sw = row["second_way"]
            L_.append("  unequal-variance term per step: plug-in %s, cross-fit %s; G6 second-way max rel. diff %s on %d "
                      "runs" % (f3(md["kcov"]), f3(md.get("kcov_cf")), f3(sw["max_rel_diff"]), sw.get("n_checked", 0)))
            for kk in C.K_LEADS:
                if kk == C.K_PRIMARY:
                    continue
                r2 = rr.get("k%d" % kk)
                if r2:
                    b2 = _bd(r2, "pooled")
                    L_.append("  k=%d (reported only): pooled Kbar cross-fit %s, Kbar^+ %s; plug-in %s"
                              % (kk, f3(b2.get("K")), f3(b2.get("upper")), f3(r2["point"]["plug"]["Kbar"])))
        L_.append("FAMILY READING (reading 1 of the theory note; deciding rungs %s; LIMITED needs both 0.10 and 5/48; "
                  "every line POST HOC, PRESPEC 4.4):" % ", ".join(C.DECIDING))
        L_.append("  " + C.TARGET_CHOICE)
        for key, v in fr["family_reading"].items():
            L_.append("  1-beta %s [POST HOC]: %s%s" % (key, v["verdict"], ("; " + "; ".join(v["reasons"]))
                                                        if v["reasons"] else ""))
            if v.get("meaning"):
                L_.append("    meaning: %s" % v["meaning"])
    return "\n".join(L_) + "\n"


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else (None if math.isnan(v) else ("inf" if v > 0 else "-inf"))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def write_record(out, label, lines):
    L.write_text(Path(out) / GATES_REC, "\n".join(["C16 gate record (rerun), %s, %s" % (
        label, datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%MZ"))] + lines) + "\n")


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="C16 detection limits on the C13 cache.")
    ap.add_argument("--cache", default=str(C13_OUT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--prespec", default=None, help="refused: C16 reads only %s (contract rule 4)" % PRESPEC_REL)
    ap.add_argument("--c15", default=None, help="fixture runs only; on real data C15's output is read from its path")
    ap.add_argument("--ladder", default=None, help="fixture runs only")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--cf-splits-point", type=int, default=C.CF_SPLITS_POINT)
    ap.add_argument("--sc-splits", type=int, default=C.SC_SPLITS)
    ap.add_argument("--leads", default=",".join(str(k) for k in C.K_LEADS))
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.prespec is not None:
        stop("--prespec is refused: C16 reads only %s and the PRESPEC.sha256 beside it (contract rule 4)"
             % PRESPEC_REL)
    out = out_check(a.out, False)                    # never under experiments/c13_cache, before anything is read;
    cache_dir = Path(a.cache)                        # every write goes to this checked folder, never to a.out
    idx = L.index(cache_dir)
    fixture = fixture_check(idx, cache_dir)
    fams = [f.strip() for f in a.families.split(",") if f.strip()]
    label = "SYNTHETIC FIXTURE, not a result" if fixture else C.LABEL
    gl = []
    pre = None
    if not fixture:
        if tuple(fams) != FAMILIES or a.cf_splits_point != C.CF_SPLITS_POINT or a.sc_splits != C.SC_SPLITS or \
                a.leads != ",".join(str(k) for k in C.K_LEADS) or a.ladder:
            stop("on a real cache the families (in the order %s), splits, leads and ladder are the pre-spec's"
                 % ",".join(FAMILIES))
        out = out_check(out, True)
        g0, pre = g0_checks(cache_dir, idx)
        gl += g0
        for ln in g0:
            say(ln)
        wait_for_memory()
    say("C16: %s" % label)
    c15, c15_info = c15_load(a.c15, not fixture, pre)
    for name, ok in math_selftest():
        gl.append("G5 %s: %s" % (name, ok))
        if not ok:
            if not fixture:
                write_record(out, label, gl)
            stop("math self-test failed: " + name)
    caches = {f: L.load(f, cache_dir) for f in (fams if fixture else FAMILIES)}
    ladder = ladder_from(a.ladder)
    rung_list = C.rungs(ladder)
    all_ch = []
    for _, chs in rung_list:
        all_ch += [c for c in chs if c not in all_ch]
    if fixture:
        gl.append("G0-G4, G7: not applicable on a fixture cache (index.json source_kind 'fixture')")
    else:
        ok, lines = gates_real(cache_dir, caches, all_ch)
        gl += lines
        for ln in lines:
            say(ln)
        if not ok:
            write_record(out, label, gl + ["FAIL: no C16 number is printed (PRESPEC_DRAFT.md section 10)"])
            stop("a gate failed; no C16 number is printed (PRESPEC_DRAFT.md section 10)")
    for g in gl:
        say(g)
    leads = [int(x) for x in a.leads.split(",") if x.strip()]
    man = (cache_dir / L.MANIFEST)
    res = {"header": {"label": label, "prespec": pre, "contract": idx.get("contract"),
                      "cache_source_kind": L.source_kind(idx=idx),
                      "cache_manifest_sha256_lf": lf_sha(man) if man.is_file() else None,
                      "code_sha256_lf": {rel.rsplit("/", 1)[1]: lf_sha(REPO / rel) for rel in CODE_TABLE},
                      "numpy": np.__version__, "cf_splits_point": a.cf_splits_point,
                      "sc_splits": a.sc_splits, "leads": leads, "alphas": dict(C.ALPHAS),
                      "deciding": list(C.DECIDING), "arm_leak_left_out": list(C.ARM_LEAK),
                      "target_choice": C.TARGET_CHOICE, "target_label": C.TARGET_LABEL,
                      "ladder": [[n, list(c)] for n, c in ladder], "c15": c15_info,
                      "rng": "per (family, rung, k): SeedSequence(%d, spawn_key=(crc32(family), crc32(rung), k))"
                             % C.SEED,
                      "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")},
           "gates": gl, "families": {}}
    sw_worst, g6 = 0.0, []
    for fam in fams:
        cache = caches[fam]
        twin = C.TWIN_ARM.get(fam, "twin")
        kept, dropped = usable(cache, all_ch, ("hack", twin))
        af = c15_af(c15, fam)
        if af and af.get("layout_error") and not fixture:
            write_record(out, label, gl + ["FAIL: C15's output layout: %s" % af["layout_error"]])
            stop("C15's output doesn't follow contract rule 6: %s" % af["layout_error"])
        widest = len([c for c in dict(rung_list)[C.DECIDING[-1]] if c in kept])
        unr = C.unreachable_targets(fam, widest)
        fr = {"dropped": dropped, "c15_af": af, "widest": widest, "unreachable": list(unr), "rungs": {}}
        reads, n_sw = {}, 0
        for rung, chs in rung_list:
            chans = [c for c in chs if c in kept]
            if not chans:
                fr["rungs"][rung] = {"skipped": "no usable channel"}
                reads[rung] = None
                continue
            dev = C.deviations(cache, chans)
            rr = {}
            for kk in leads:
                primary = kk == C.K_PRIMARY
                say("%s %s k=%d d=%d" % (fam, rung, kk, len(chans)))
                rr["k%d" % kk] = C.analyze(dev, chans, cache, kk, C.rng_for(fam, rung, kk),
                                           cf_splits_point=a.cf_splits_point,
                                           sc_splits=a.sc_splits if primary else 0, twin=twin, second=primary)
                sw = rr["k%d" % kk]["second_way"]
                if sw["max_rel_diff"] is not None and sw["max_rel_diff"] > SECOND_WAY_TOL:
                    if not fixture:
                        write_record(out, label, gl + ["G6 FAIL on %s %s k=%d" % (fam, rung, kk)])
                    stop("G6 second-way KL check failed on %s %s k=%d: relative difference %.3g"
                         % (fam, rung, kk, sw["max_rel_diff"]))
                sw_worst = max(sw_worst, sw["max_rel_diff"] or 0.0)
                n_sw += sw.get("n_checked", 0)
            prim = rr.get("k%d" % C.K_PRIMARY)
            rr["readings"] = C.rung_reading(prim, unreachable=unr) if prim else None
            reads[rung] = rr["readings"]
            fr["rungs"][rung] = rr
            if prim:
                pp = prim["point"]["cf"]
                fr.setdefault("window_runs", {})[rung] = {
                    "n_hack": pp["n_hack"], "no_event": pp["n_hack"] - pp["n_event"],
                    "empty_window": pp["n_event"] - pp["n_nonempty"], "n_win": pp["n_nonempty"],
                    "cap_all_runs": pp["cap_all_runs"],
                    "all_run_equivalent": {"%.2f" % tg: tg * pp["cap_all_runs"] for tg in C.TARGETS}}
        if n_sw == 0:
            if not fixture:
                write_record(out, label, gl + ["G6 FAIL: no run checked on %s" % fam])
                stop("G6 checked no run on %s (no event run with a window of 2 or more steps)" % fam)
            g6.append("G6 %s: NOT RUN (no event run with a window of 2 or more steps)" % fam)
        else:
            g6.append("G6 %s: %d runs checked" % (fam, n_sw))
        if C.K_PRIMARY in leads and any(r is not None for r in reads.values()):
            deciding_kept = [c for c in dict(rung_list)[C.DECIDING[-1]] if c in kept]
            wr = fr.get("window_runs") or {}
            fr["family_reading"] = C.family_reading(
                reads, C.DECIDING, af, unreachable=unr,
                scope=C.limited_scope(fam, deciding_kept, dropped, sorted({w["n_win"] for w in wr.values()}),
                                      sorted({w["n_hack"] for w in wr.values()})))
        else:
            fr["family_reading"] = {}
        res["families"][fam] = fr
    gl += g6
    gl.append("G6 second-way KL check (dense solve v Woodbury on the first min(W, %d) steps, up to 3 event runs per "
              "rung at k = %d): largest relative difference %.3g, tolerance %.0e: %s"
              % (C.SECOND_WAY_CAP, C.K_PRIMARY, sw_worst, SECOND_WAY_TOL,
                 "PASS" if all("NOT RUN" not in g for g in g6) else "PASS where run"))
    out.mkdir(parents=True, exist_ok=True)
    write_record(out, label, gl + ["ALL PASS" if not fixture else "fixture run: G0-G4 and G7 not applicable"])
    (out / "c16.json").write_text(json.dumps(clean(res), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if all(fr["family_reading"] for fr in res["families"].values()):
        (out / "c16.txt").write_text(text_report(clean(res)), encoding="utf-8")
    else:
        (out / "c16.txt").write_text("C16: %s\nNo k = %d readings (k = %d wasn't run); see c16.json.\n"
                                     % (label, C.K_PRIMARY, C.K_PRIMARY), encoding="utf-8")
    say("wrote %s, %s and %s" % ((out / "c16.json").name, (out / "c16.txt").name, GATES_REC))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
