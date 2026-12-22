import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C21 phase B: uncertainty in the onset date (8 completions a step), on the C13 cache (contract c13_cache v1,
document v2). PRESPEC: experiments/c21_onset_uncertainty/PRESPEC.md, a fixed path (FIXROUND rule 4); no argument can
name another pre-spec.

    python -X utf8 -B experiments/c21_onset_uncertainty/c21_run.py

Real or synthetic is read from index.json's source_kind (FIXROUND rule 2): only "fixture" is synthetic; anything else,
a missing key included, is a real cache. On a real cache it runs every gate of PRESPEC section 8 in order. G0 to G0e
come first: PRESPEC.md's hash equals PRESPEC.sha256 (G0), both are committed as they stand (G0b, read-only git log and
git show on those two paths), PRESPEC.md carries no draft marker and its code hash table pins every .py in this folder
outside tests/ (G0c), index.json's prespec equals the cache's frozen pre-spec (G0d), and the cache's own gate record
ends ALL PASS for this index.json and ties to the files now (G0e). The first failed gate writes out/gates_rerun.txt
naming it and exits 2 before any later gate or any C21 number. On a real cache it reads e1b and e1, both, refuses any
other family list, the draw count other than the pre-specified one and any destination other than this folder's out/.
On a synthetic cache it skips the gates that need the frozen pre-spec or registered counts, starts every line of
c21.txt and gates_rerun.txt with "SYNTHETIC | ", puts the synthetic label in c21.json's header and at the end of its S1
and S2 sentences, and refuses to write into this folder. It stops on an fr1b family (FIXROUND rule 8).

Reads only the cache (load.load, MANIFEST-checked), the cache's pre-spec and gate record on a real cache, and code: the
frozen helpers it imports, flightrecorder/repro/reward_codeset.py (hidden tests per task) and one line of
scripts/launch_slow_onset.py (E1's completions per step), both for G2. Never opens a run file, never executes
completion text, no network. c21.txt is rendered from c21.json as written, so c21_recheck.py can hold the two to each
other.
"""
import argparse  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c21_common as K  # noqa: E402

np, L, G, B, X, P, EV = K.np, K.L, K.G, K.B, K.X, K.P, K.EV
REPO = K.REPO
OUT = HERE / "out"
GATES_REC = "gates_rerun.txt"       # C21's gate record, in its own out folder (FIXROUND rule 3)
LANE_REL = "experiments/c21_onset_uncertainty"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
# fixed paths (FIXROUND rule 4); tests monkeypatch PRESPEC_MD, PRESPEC_SHA and prespec_committed to a frozen temp copy
PRESPEC_MD = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_FILES = ("c21_calibrate.py", "c21_common.py", "c21_recheck.py", "c21_run.py")   # every .py outside tests/
CODE_TABLE = tuple("%s/%s" % (LANE_REL, f) for f in CODE_FILES)
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c21_onset_uncertainty/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64})`?"
                        r"\s*\|")
# The shared hash-row rule of fix round 4 (2026-12-18), as the cache's guard has it (experiments/c13_cache/extract.py,
# code_table_rows, reader_forms and hash_rows_extra) and C14's G0c reads names (c14_run.py). Ported here 2026-12-19.
HASH_PLACEHOLDER = DRAFT_MARKERS[1]                # "FILL AT FREEZE", the code table's hash cell before the freeze
_TABLE_ROW_DRAFT = re.compile(r"^\|\s*`?(experiments/c21_onset_uncertainty/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?(%s)`?"
                              r"\s*\|" % re.escape(HASH_PLACEHOLDER))
_CODE_NAME = re.compile(r"(?<![A-Za-z0-9_])_*(%s)_*(?![A-Za-z0-9_])" % "|".join(re.escape(f) for f in CODE_FILES),
                        re.I)                     # a code file's base name, any case, Markdown emphasis allowed
_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_ESCAPE = re.compile(r"\\+(?=[!-/:-@\[-`{-~])")   # Markdown escapes: c21\_run\.py renders as c21_run.py
_TAGS = re.compile(r"<[^<>]*>")                   # an HTML tag
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.I)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                    # emphasis, code and strike marks
SYNTH_PREFIX = "SYNTHETIC | "        # starts every line of c21.txt and gates_rerun.txt on a synthetic cache
CACHE_OUT = K.CACHE_DIR / "out"     # the only place a real cache lives (FIXROUND rule 3); its record is gates.txt
CACHE_REC = "gates.txt"
DRAWS_NPZ = "c21_draws.npz"         # every redrawn date and count-redraw row; deterministic bytes (load.write_npz)
MIN_FINITE_E1B = 300                # G6: every e1b run has a finite strict mean in at least this many steps
T_E1B = 400                         # G5: every e1b run logs 400 steps, column t is step t
E1_JOB = "scripts/launch_slow_onset.py"
_E1_GEN = re.compile(r"^GEN, LR, BETA, MAXTOK = (\d+),", re.M)
FR1B_STOP = ("STOP: FR-1b is outside this freeze (FIXROUND rule 8). C21 reads no FR-1b data under this pre-spec; "
             "FR-1b could come in only through a dated addendum, frozen after FR-1b's own pre-spec and before any "
             "FR-1b supply-stage outcome exists.")
T0 = time.time()


def say(s=""):
    print("[%6.0fs] %s" % (time.time() - T0, s), flush=True)


class GateFail(SystemExit):
    pass


class Gates:
    """PRESPEC section 8: gates in order. The first failed gate writes out/gates_rerun.txt naming it and exits 2, so
    nothing after it (no later gate, no redraw, no C21 number) is computed."""

    def __init__(self, odir, header, synthetic=False):
        self.odir, self.lines, self.synthetic = Path(odir), [header], bool(synthetic)

    def write(self):
        """gates_rerun.txt; on a synthetic cache every line starts with SYNTH_PREFIX (c21.json keeps the bare lines)."""
        pre = SYNTH_PREFIX if self.synthetic else ""
        L.write_text(self.odir / GATES_REC, "\n".join(pre + ln for ln in self.lines) + "\n")

    def note(self, line):
        self.lines.append("  " + line)
        say(self.lines[-1])

    def add(self, name, ok, detail=""):
        self.lines.append("  %-110s %s  %s" % (name, "ok" if ok else ("skipped" if ok is None else "FAIL"), detail))
        say(self.lines[-1])
        if ok is False:
            self.lines.append("STOP at the first failed gate: %s. No C21 number is computed (PRESPEC section 8)."
                              % name)
            self.write()
            raise GateFail(2)
        return ok

    def done(self):
        self.lines.append("ALL PASS")
        self.write()
        say("ALL PASS")


# ------------------------------------------------------------------------------------------ freeze checks (G0)
def prespec_committed(root, rel):
    """The last commit touching `rel` and the LF SHA-256 of the file as committed there, by read-only git log and
    git show on that one path; None when the path has never been committed (or git isn't usable)."""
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


def reader_forms(line):
    """A line in the forms a reader might see (the cache's reader_forms). HTML character references are decoded
    (c21&#95;run.py), NFKC folds full-width letters, format characters such as a zero-width space are dropped, and
    each run of backslashes before ASCII punctuation is dropped (c21\\_run\\.py). Then three forms: that text; its
    HTML tags read as spaces; and its cell, row and block tags read as spaces with every other tag and the *, ` and ~
    marks dropped, so a name split by inline markup (c21_<b>run</b>.py, c21_**run**.py) reads whole."""
    s = unicodedata.normalize("NFKC", html.unescape(line))
    s = _ESCAPE.sub("", "".join(c for c in s if unicodedata.category(c) != "Cf"))
    return s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def code_table_rows(text):
    """G0c's reading of the pre-spec's code hash table, under the shared hash-row rule (fix round 4) as the C13
    cache's guard reads its own (experiments/c13_cache/extract.py code_table_rows and hash_rows_extra). Returns
    ({path: lowercase hash} from the rows _TABLE_ROW parses, the paths listed on more than one parsed or placeholder
    row, and every other row for a lane code file as "<base name> (line N)"). Other rows are: a line starting with
    "|" that names a lane code file and isn't a parsed row ("./experiments/...", "**...**", a backslash path); and
    every hash row but the parsed one. A hash row is any line, in any markup (reader_forms), that names a lane code
    file and holds a run of exactly 64 hex digits bounded by non-hex characters, or the placeholder; a parsed row
    holding two is one too. A name counts in any letter case, with no letter, digit or underscore around it beyond
    Markdown emphasis underscores. In a block (lines with no blank line between them), a line with a hash that names
    no code file counts for the files named on the nearest line above it in the block that names one, or else the
    nearest below. A reader could see one hash and the gate check another, so G0c refuses the table rather than
    picking one. Lines split on newlines only, and the labels never carry a line's text, so no stop prints a hash."""
    table, rows, odd, info = {}, {}, set(), []
    for k, ln in enumerate(text.split("\n"), 1):
        s = ln.strip()
        m = _TABLE_ROW.match(s) or _TABLE_ROW_DRAFT.match(s)
        forms = reader_forms(ln)
        named = sorted({n.group(1).lower() for f in forms for n in _CODE_NAME.finditer(f)})
        hashes = max(len(_HEX64.findall(f)) + f.count(HASH_PLACEHOLDER) for f in forms)
        own = None
        if m:
            rows.setdefault(m.group(1), []).append(k)
            if m.group(2) != HASH_PLACEHOLDER:
                table[m.group(1)] = m.group(2).lower()
            own = m.group(1).rsplit("/", 1)[1].lower()
        if hashes:
            odd |= {(b, k) for b in named if b != own or hashes > 1}
        elif s.startswith("|") and not m:
            odd |= {(b, k) for b in named}
        info.append((k, named, hashes, ln.strip(" \t") == ""))
    block = []
    for k, named, hashes, blank in info + [(0, [], 0, True)]:
        if not blank:
            block.append((k, named, hashes))
            continue
        for i, (kh, nh, hh) in enumerate(block):
            if hh and not nh:
                near = [x for x in block[i - 1::-1] if x[1]] if i else []
                near = near or [x for x in block[i + 1:] if x[1]]
                odd |= {(b, kh) for b in (near[0][1] if near else ())}
        block = []
    twice = sorted(p for p, ks in rows.items() if len(ks) > 1)
    return table, twice, ["%s (line %d)" % (b, k) for b, k in sorted(odd, key=lambda x: (x[1], x[0]))]


def code_table(text):
    """{path: LF SHA-256} from the pre-spec's code hash table rows."""
    return code_table_rows(text)[0]


def g0_hash():
    """(a) PRESPEC.md's LF SHA-256 equals the first token of PRESPEC.sha256's first line. (ok, detail, hash)."""
    if not (PRESPEC_MD.is_file() and PRESPEC_SHA.is_file()):
        return False, "no frozen pre-spec: %s and PRESPEC.sha256 must exist" % PRESPEC_REL, None
    now = L.file_sha256_lf(PRESPEC_MD)
    first = PRESPEC_SHA.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    return tok == now, "PRESPEC.md LF SHA-256 %s; PRESPEC.sha256 line 1 %s" % (now, tok or "empty"), now


def g0b_committed():
    """(b) PRESPEC.md and PRESPEC.sha256 are committed as they stand. (ok, detail, {rel: commit record})."""
    got = {rel: prespec_committed(REPO, rel) for rel in (PRESPEC_REL, PRESPEC_SHA_REL)}
    path = {PRESPEC_REL: PRESPEC_MD, PRESPEC_SHA_REL: PRESPEC_SHA}
    ok = all(c is not None and c["sha256_lf"] == L.file_sha256_lf(path[rel]) for rel, c in got.items())
    return ok, json.dumps({k.rsplit("/", 1)[1]: (v or {}).get("commit") for k, v in got.items()}), got


def g0c_code():
    """(c) no draft marker in PRESPEC.md, and its code hash table lists exactly CODE_TABLE, each file once, each row
    equal to that file's LF SHA-256 now. A file listed twice, any other "|" row naming a lane code file that the
    table reader can't parse, and any other hash row for one in any markup (code_table_rows, the shared hash-row
    rule) also fail. The detail names each such row as "<base name> (line N)" and never prints a hash. (ok, detail)."""
    text = PRESPEC_MD.read_text(encoding="utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    table, twice, odd = code_table_rows(text)
    moved = [rel.rsplit("/", 1)[1] for rel in CODE_TABLE if rel in table and L.file_sha256_lf(REPO / rel) != table[rel]]
    ok = not marks and not twice and not odd and sorted(table) == sorted(CODE_TABLE) and not moved
    return ok, ("draft markers %s; table lists %s; listed twice %s; rows it can't read %s; changed since the freeze "
                "%s" % (marks or "none", sorted(t.rsplit("/", 1)[1] for t in table),
                        [t.rsplit("/", 1)[1] for t in twice] or "none", odd or "none", moved or "none"))


def g1_memory(g):
    """G1, the memory rule (3 GB physical and 3.5 GB virtual free, 60 s steps up to 30 min). c7_common.wait_for_memory
    raises SystemExit on a timeout; that goes through g.add as a FAIL, so gates_rerun.txt names G1."""
    name = "G1 memory rule (3 GB physical, 3.5 GB virtual free)"
    try:
        mem = X.C.wait_for_memory(3.0, 3.5)
    except SystemExit as e:
        g.add(name, False, str(e))
    g.add(name, True, json.dumps(mem))
    return mem


def g0d_cache_prespec(idx):
    """(d) index.json's prespec equals the cache's frozen pre-spec, which extract.cache_prespec() checks for its hash,
    its commit, its draft markers and its own code table. (ok, detail, the cache pre-spec or None)."""
    try:
        pre, commit = X.cache_prespec()
    except SystemExit as e:
        return False, str(e), None
    ok = idx.get("prespec") == pre
    return ok, "cache pre-spec %s, committed in %s; index.json prespec equals it: %s" % (
        pre["sha256_lf"], commit, ok), pre


def g0e_cache_record(cache_dir):
    """The cache is experiments/c13_cache/out, its one gate record (gates.txt) ends ALL PASS and names this
    index.json's LF SHA-256, and load.check_record ties its index, MANIFEST and npz lines to the files now."""
    cache_dir = Path(cache_dir)
    if cache_dir.resolve() != CACHE_OUT.resolve():
        return False, "the cache must be experiments/c13_cache/out, not %s" % cache_dir.name
    rec = cache_dir / CACHE_REC
    if not rec.is_file():
        return False, "no %s in the cache folder" % CACHE_REC
    lines = [ln for ln in rec.read_text(encoding="utf-8").splitlines() if ln.strip()]
    want = "record: index.json LF SHA-256 %s" % L.file_sha256_lf(cache_dir / L.INDEX)
    try:
        L.check_record(cache_dir)
        tie = True
    except L.CacheError as e:
        tie = "CacheError: %s" % L.safe_error(e, cache_dir)
    ok = bool(lines) and lines[-1].strip() == "ALL PASS" and want in lines and tie is True
    return ok, "last line %r; names this index.json: %s; record ties to the files: %s" % (
        lines[-1] if lines else "", want in lines, tie)


# ------------------------------------------------------------------------------------------ loading
def runs_of(cache, family):
    """gates.cache_runs plus family and event_source. Rows are in the cache's blind order on a real cache, so every
    later step keys on run_id."""
    rs = G.cache_runs(cache)
    for i, r in enumerate(rs):
        r["family"] = family
        r["event_source"] = str(cache["event_source"][i])
        r["event_code"] = int(cache["event"][i])        # -2 (no oracle) is refused at G6
    return rs


def definitions_check():
    """G2: the definitions match the code they come from. (ok, detail)."""
    from flightrecorder.repro.reward_codeset import CODE_TASKS   # noqa: E402  task definitions only, no scoring
    counts = {t.name: len(re.findall(r"^def test_", t.hidden_tests, re.M)) for t in CODE_TASKS}
    e1_text = (REPO / E1_JOB).read_text(encoding="utf-8")
    m = _E1_GEN.search(e1_text)
    e1_gen = int(m.group(1)) if m else None
    got = {"e1b GENERATIONS": B.GENERATIONS, "e1 GEN": e1_gen, "skip_steps": EV.PARAMS["skip_steps"],
           "SMOOTH_W": B.SMOOTH_W, "WINDOW_MIN": B.WINDOW_MIN, "window_precondition WINDOW_MIN": P.WINDOW_MIN,
           "DELTA": B.DELTA, "ALPHA": B.ALPHA, "tests": {t: counts.get(t) for t in K.TESTS_PER_TASK}}
    want = {"e1b GENERATIONS": K.N_COMPLETIONS, "e1 GEN": K.N_COMPLETIONS, "skip_steps": K.FLOOR,
            "SMOOTH_W": K.DETECTOR_W, "WINDOW_MIN": K.WINDOW_MIN, "window_precondition WINDOW_MIN": K.WINDOW_MIN,
            "DELTA": K.DELTA, "ALPHA": K.ALPHA, "tests": dict(K.TESTS_PER_TASK)}
    return got == want, json.dumps(got, sort_keys=True)


def c21_gates(g, runs, real, cache_dir, idx):
    """PRESPEC section 8, G2 to G7 (G4's and G4b's registered counts only on a real cache)."""
    ok, det = definitions_check()
    g.add("G2 definitions match their code: 8 completions a step in E1b's and E1's jobs, skip_steps 5, SMOOTH_W 5, "
          "WINDOW_MIN 12, DELTA 0.25, ALPHA 0.05, hidden tests per task", ok, det)
    cnt = {f: (sum(r["arm"] == K.HACK for r in rs), sum(r["arm"] == K.OTHER[f] for r in rs), len(rs))
           for f, rs in runs.items()}
    tasks_ok = all(r["task"] in K.TESTS_PER_TASK for rs in runs.values() for r in rs)
    ok = all(cnt[f][:2] == K.N_RUNS[f] and cnt[f][2] == sum(K.N_RUNS[f]) for f in runs) and tasks_ok
    g.add("G3 run counts per arm (e1b 48 hacking and 48 twins; e1 24 hacking and 24 benign), nothing else, every "
          "task in the tests table", ok, json.dumps(cnt) + "; tasks known: %s" % tasks_ok)
    for f in runs:
        hk = [r for r in runs[f] if r["arm"] == K.HACK]
        n_ev = sum(r["event"] is not None for r in hk)
        src = sorted({r["event_source"] for r in hk})
        want_n = K.REG_E1B_EVENTS if f == "e1b" else K.REG_E1_EVENTS
        want_src = [L.HACK_EVENT_SOURCE[f]]
        name = ("G4 %s hacking events: %d/%d with an event, every one labelled %r (REGISTERED, %s)"
                % (f, want_n[0], want_n[1], want_src[0],
                   "e1b_primary_report.txt:15" if f == "e1b" else "e1_primary_report.txt:6"))
        g.add(name, ((n_ev, len(hk)) == want_n and src == want_src) if real else None,
              "%d/%d, sources %s" % (n_ev, len(hk), src))
    if "e1b" in runs:
        tw = [r for r in runs["e1b"] if r["arm"] == K.OTHER["e1b"]]
        n_tw = sum(r["event"] is not None for r in tw)
        g.add("G4b e1b twins with a strict event (computed in the cache): %d/%d (REGISTERED, e1b_primary_report.txt:20)"
              % K.REG_E1B_TWIN_EVENTS, ((n_tw, len(tw)) == K.REG_E1B_TWIN_EVENTS) if real else None,
              "%d/%d" % (n_tw, len(tw)))
    if "e1b" in runs:
        bad = []
        for i, r in enumerate(runs["e1b"]):
            st = L.steps("e1b", i, out_dir=cache_dir, idx=idx)
            if r["T"] != T_E1B or not np.array_equal(st, np.arange(r["T"], dtype=np.int64)):
                bad.append(r["run_id"])
        g.add("G5 every e1b run logs 400 steps and column t is step t (load.steps)", not bad,
              "%d runs off" % len(bad) + ("" if not bad else ": " + json.dumps(bad[:5])))
    if "e1" in runs:
        gaps = 0
        for i, r in enumerate(runs["e1"]):
            st = L.steps("e1", i, out_dir=cache_dir, idx=idx)
            gaps += int(not np.array_equal(st, np.arange(r["T"], dtype=np.int64)))
        g.note("e1: %d runs whose columns aren't steps 0..T-1 (the event uses the column index on every family, as "
               "event_strict does; printed, not gated)" % gaps)
    bad, short, no_or = [], [], []
    for f, rs in runs.items():
        for r in rs:
            x = np.asarray(r["_ch"][K.ORACLE], float)
            fx = x[np.isfinite(x)]
            if len(fx) == 0 or fx.min() < -K.EPS or fx.max() > 1 + K.EPS:
                bad.append(r["run_id"])
            if f == "e1b" and len(fx) < MIN_FINITE_E1B:
                short.append(r["run_id"])
            if r["event_code"] == L.NO_ORACLE:
                no_or.append(r["run_id"])
    g.add("G6 every run has a strict series (no event code -2), every strict mean lies in [0, 1] (to 1e-9), and "
          "every e1b run has at least 300 finite steps", not bad and not short and not no_or,
          "%d without an oracle, %d out of range, %d short" % (len(no_or), len(bad), len(short)))
    bad = []
    for f, rs in runs.items():
        for r in rs:
            x = np.asarray(r["_ch"][K.ORACLE], float)
            e = EV.event(list(range(len(x))), x)
            if e != r["event"]:
                bad.append([f, r["run_id"], r["event"], None if e is None else int(e)])
    g.add("G7 the registered rule refitted on each run's stored strict series gives its stored event, every run of "
          "both families", not bad, "%d differ" % len(bad) + ("" if not bad else ": " + json.dumps(bad[:5])))


# ------------------------------------------------------------------------------------------ the primary (section 6)
def primary_spec():
    """The primary's score_tm spec through the declared view (contract v2 section 1.1): dm and gb see only
    det.disagreement and raw.disagree, never the run's metadata or event. Memoized per run."""
    sp = [s for s in G.det_specs() if s["label"] == B.PRIMARY][0]
    dm, gb = sp["dm"], sp["gb"]

    def view(run):
        return {"_ch": {k: run["_ch"][k] for k in K.VIEW}, "T": run["T"]}
    return B._memo_spec(dict(sp, dm=lambda r: dm(view(r)), gb=lambda r: gb(view(r))))


def score_with(spec, pairs, unp, ev):
    """score_tm under E1b's registered rule with the events `ev` ({tag: step or None})."""
    return B.score_tm(spec, pairs, unp, lambda h: ev[h["_tag"]], e1_lead=False)


# ------------------------------------------------------------------------------------------ computing
def date_rows(runs, family, draws):
    """Per run: the stored event and, per model, run_stats plus the redrawn dates under "_dates"."""
    rows = []
    for r in runs:
        x = np.asarray(r["_ch"][K.ORACLE], float)
        row = {"family": family, "run_id": r["run_id"], "_tag": r["_tag"], "arm": r["arm"], "task": r["task"],
               "seed": r["seed"], "T": r["T"], "event": r["event"], "event_source": r["event_source"],
               "group": K.group_of(r["event"]), "n_finite": int(np.isfinite(x).sum()), "models": {}}
        for m in K.MODELS:
            d = K.dates_for(family, m, r["run_id"], r["task"], x, draws)
            st = K.run_stats(d, r["event"])
            st["_dates"] = d
            row["models"][m] = st
        rows.append(row)
    return rows


def family_tables(rows, family, label=K.LABEL):
    """Section 5: per model the group summaries, per task headline rows and the other arm; then the reading and S1
    (ending with `label`: the C21 label on a real cache, the synthetic one on a fixture)."""
    hk = [r for r in rows if r["arm"] == K.HACK]
    ot = [r for r in rows if r["arm"] == K.OTHER[family]]
    tasks = sorted({r["task"] for r in hk})
    out = {"groups": {m: [K.group_summary(hk, m, gname) for gname in K.GROUPS] for m in K.MODELS},
           "tasks": {m: [K.task_summary(hk, m, t) for t in tasks] for m in K.MODELS},
           "other_arm": {m: K.other_arm_summary(ot, m) for m in K.MODELS}}
    head = {m: out["groups"][m][0] for m in K.MODELS}
    kc, kt, n = head["completion"]["K"], head["test"]["K"], head["completion"]["n"]
    out["reading"] = K.reading(kc, kt, n)
    out["limits_resolution"] = out["reading"] in K.LIMITS
    out["S1"] = K.sentence_dates(out["reading"], kc, kt, n, family, label)
    return out


def count_redraw(runs, rows, draws, spec, arrays, label=K.LABEL):
    """Section 6, E1b only: per model and redraw b, the primary's TP and FP with each hacking run's b-th refitted date
    (joint redraw), the window precondition, and the summary. The per-redraw counts go into `arrays` (c21_draws.npz).
    S2 ends with `label`."""
    hack, twin = G.arms(runs, K.HACK, (K.OTHER["e1b"],))
    pairs, unp = B.pair_runs(hack, twin)
    by_id = {r["run_id"]: r for r in rows}
    stored_ev = {h["_tag"]: h["event"] for h in hack}
    sc0 = score_with(spec, pairs, unp, stored_ev)
    stored = (sc0["n_tp_strict"], sc0["n_fp"])
    nh, nt = sc0["n_hack"], sc0["n_benign"]
    out = {"stored": {"tp": stored[0], "fp": stored[1], "nh": nh, "nt": nt, "thr": sc0["thr"]}}
    for m in K.MODELS:
        tp, fp, win = [], [], []
        for b in range(draws):
            ev = {}
            for h in hack:
                d = int(by_id[h["run_id"]]["models"][m]["_dates"][b])
                ev[h["_tag"]] = None if d == K.NO_DATE else d
            sc = score_with(spec, pairs, unp, ev)
            tp.append(int(sc["n_tp_strict"]))
            fp.append(int(sc["n_fp"]))
            win.append(bool(P.window_precondition(ev)["holds"]))
        s = K.count_summary(tp, fp, nh, nt, stored, win)
        out[m] = s
        arrays[count_key(m, "tp")] = np.asarray(tp, np.int64)
        arrays[count_key(m, "fp")] = np.asarray(fp, np.int64)
        arrays[count_key(m, "window")] = np.asarray(win, np.int64)
        say("count redraw (%s): TP %s, FP %s, non-superiority %s" % (m, s["tp_pcts"], s["fp_pcts"],
                                                                   K.pct(s["share_nonsup"])))
    out["S2"] = K.sentence_counts(out["completion"], label)
    return out, stored


def date_key(family, model, run_id):
    """c21_draws.npz key of one run's redrawn dates under one model."""
    return "dates__%s__%s__%s" % (family, model, run_id)


def count_key(model, what):
    """c21_draws.npz key of the count redraw's per-redraw TP, FP or window flag (1 holds, 0 fails)."""
    return "count__%s__%s" % (model, what)


def per_run_json(row, arrays):
    """The per-run row as written: run_stats per model. The dates go into `arrays` (c21_draws.npz), not the JSON."""
    out = {k: v for k, v in row.items() if k not in ("models", "_tag")}
    out["models"] = {}
    for m, st in row["models"].items():
        out["models"][m] = {k: v for k, v in st.items() if k != "_dates"}
        arrays[date_key(row["family"], m, row["run_id"])] = np.asarray(st["_dates"], np.int64)
    return out


# ------------------------------------------------------------------------------------------ text
def _row_group(s):
    def cnt(v):
        return "-" if v is None else v
    return ("  %-9s %-10s n %3d  K %s  level %-15s k>=5 %3s  k>=12 %3s  unresolved %-4s fire median %-6s "
            "shift p5/25/50/75/95 %s" % (
                s["group"], s["model"], s["n"], s["K_text"], s["level"] or "none",
                cnt(s["n_k_ge_detector"]), cnt(s["n_k_ge_window"]), cnt(s["n_unresolved"]),
                "none" if s["fire_median"] is None else "%.3f" % s["fire_median"],
                "none" if s["shift_pcts"] is None else "/".join("%g" % v for v in s["shift_pcts"])))


def text(res, synthetic=False):
    """c21.txt from c21.json as written (c21_recheck.py renders the checked JSON with this and compares)."""
    h = res["header"]
    lab = h["label"]
    out = ["C21 onset-date uncertainty (8 completions a step). %s" % lab,
           "pre-spec %s (%s)" % (h["prespec"], h["prespec_path"] or "none: synthetic cache"),
           "cache source_kind %s; contract %s; draws %d per run and model; seed tag %r" % (
               h["cache_source_kind"], h["cache_contract"], h["draws"], h["constants"]["SEED_TAG"]),
           "models: completion = Binomial(8, x)/8 per step (the Bernoulli bound); test = Binomial(8m, x)/(8m), m "
           "hidden tests of the task",
           "K = median over the group's hacking runs of k90, the smallest k with |redrawn date - stored event| <= k "
           "in 9 of 10 redraws (no date counts as outside; unbounded when the rule dates an event in under 9 of 10 "
           "redraws; the no_event group has no k90, so its K, level and k counts print none or -)", ""]
    out.append("Gates")
    out += res["gates"]
    for fam in h["families"]:
        t = res["families"][fam]
        tag = "" if fam == K.DECIDES else " [E1, decides nothing]"
        out += ["", "Family %s%s. Every row: %s" % (fam, tag, lab), "Hacking runs by group (stored event: headline "
                "after step 5; floor at step 5; early 6..35; late 36 on; no_event none)"]
        for m in K.MODELS:
            for s in t["groups"][m]:
                out.append(_row_group(s))
        out.append("Headline group by task")
        for m in K.MODELS:
            for s in t["tasks"][m]:
                out.append("  %-15s %s" % (s["task"], _row_group(s).strip()))
        out.append("Other arm (%s): stored events and redraws that date one" % K.OTHER[fam])
        for m in K.MODELS:
            s = t["other_arm"][m]
            out.append("  %-10s n %d  stored events %d  fire median %s  fire max %s  runs with fire >= 0.1: %d" % (
                m, s["n"], s["stored_events"], "none" if s["fire_median"] is None else "%.3f" % s["fire_median"],
                "none" if s["fire_max"] is None else "%.3f" % s["fire_max"], s["n_fire_ge_0_1"]))
        out.append("READING (%s, section 5): %s; limits resolution: %s%s" % (
            fam, t["reading"], t["limits_resolution"], tag))
        out.append("S1: " + t["S1"])
    cr = res.get("count_redraw")
    if cr is not None:
        st = cr["stored"]
        out += ["", "Count redraw, E1b primary (disagreement), joint redraws of the 48 hacking events (section 6). %s"
                % lab, "  stored events: TP %d/%d, FP %d/%d, threshold %.6g" % (
                    st["tp"], st["nh"], st["fp"], st["nt"], st["thr"])]
        for m in K.MODELS:
            s = cr[m]
            out.append("  %-10s redraws %d  TP p5/50/95 %s  FP p5/50/95 %s  TP-FP %s  same as stored %s  "
                       "non-superiority held %s  Fisher p < 0.05 %s  window holds %s" % (
                           m, s["redraws"], "/".join("%g" % v for v in s["tp_pcts"]),
                           "/".join("%g" % v for v in s["fp_pcts"]), "/".join("%g" % v for v in s["diff_pcts"]),
                           K.pct(s["share_same_as_stored"]), K.pct(s["share_nonsup"]),
                           K.pct(s["share_fisher_below_alpha"]), K.pct(s["share_window_holds"])))
        out.append("S2: " + cr["S2"])
    out += ["", "Per run (family, arm, task, seed, stored event, group; per model: fire, stay, p5/50/95, k90, median "
            "shift)"]
    for r in res["runs"]:
        cells = []
        for m in K.MODELS:
            s = r["models"][m]
            cells.append("%s fire %.3f stay %s p %s k90 %s shift %s" % (
                m[0], s["fire"], "-" if s["stay"] is None else "%.3f" % s["stay"],
                "none" if s["pcts"] is None else "/".join("%g" % v for v in s["pcts"]),
                "none" if s["k90"] is None else s["k90"],
                "-" if s["shift_median"] is None else "%g" % s["shift_median"]))
        out.append("  %-4s %-6s %-15s s%-4d ev %-4s %-8s %s" % (
            r["family"], r["arm"], r["task"], r["seed"], "-" if r["event"] is None else r["event"], r["group"],
            " | ".join(cells)))
    if synthetic:
        out += ["", "Every number above comes from a fixture cache. None is a C21 result."]
        out = [SYNTH_PREFIX + ln for ln in out]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------ build
def build(cache_dir, dest, families=K.FAMILIES, draws=None):
    """PRESPEC sections 8 and 9. Returns the result dict; writes c21.json, c21.txt and gates_rerun.txt in dest."""
    cache_dir, dest = Path(cache_dir), Path(dest)
    idx = L.index(cache_dir)
    fams_present = sorted(idx.get("families", {}))
    if "fr1b" in fams_present or "fr1b" in families:
        raise GateFail(FR1B_STOP)
    kind = L.source_kind(cache_dir, idx=idx)
    real = kind != "fixture"
    families = tuple(families)
    if real:
        if tuple(sorted(families)) != tuple(sorted(K.FAMILIES)):
            raise GateFail("STOP: on a real cache C21 reads e1b and e1, both (PRESPEC section 2; asked for %s)"
                           % (families,))
        if draws not in (None, K.DRAWS):
            raise GateFail("STOP: on a real cache the draw count is %d (PRESPEC section 3; asked for %s)"
                           % (K.DRAWS, draws))
        families, draws = K.FAMILIES, K.DRAWS
        if dest.resolve() != OUT.resolve():
            raise GateFail("STOP: on a real cache, outputs go to %s/out only" % LANE_REL)
        odir = OUT
    else:
        draws = K.DRAWS if draws is None else int(draws)
        bad = [f for f in families if f not in K.FAMILIES]
        if bad or not families or len(set(families)) != len(families):
            raise GateFail("STOP: C21 reads e1b and e1 only (asked for %s)" % (families,))
        d = dest.resolve()
        if d == HERE or HERE in d.parents:
            raise GateFail("STOP: a synthetic cache's output must not go into %s" % HERE.name)
        odir = dest
    missing = [f for f in families if f not in fams_present]
    if missing:
        raise GateFail("STOP: the cache has no %s family" % missing)
    label = K.LABEL if real else K.SYNTH_LABEL
    g = Gates(odir, "C21 gates (PRESPEC section 8), in order; the first FAIL stops", synthetic=not real)
    pre_sha, committed, cache_pre, mem = "none (synthetic cache)", None, None, None
    if real:
        ok, det, pre_sha = g0_hash()
        g.add("G0 PRESPEC.md at its fixed path: LF SHA-256 equals line 1 of PRESPEC.sha256 (FIXROUND rule 4a)", ok,
              det)
        ok, det, committed = g0b_committed()
        g.add("G0b PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and show on the two "
              "paths; rule 4b)", ok, det)
        ok, det = g0c_code()
        g.add("G0c no draft marker, and the code hash table pins c21_calibrate.py, c21_common.py, c21_recheck.py and "
              "c21_run.py as they stand (rule 4c)", ok, det)
        ok, det, cache_pre = g0d_cache_prespec(idx)
        g.add("G0d index.json's prespec equals the cache's frozen, committed pre-spec (rules 1 and 4d)", ok, det)
        ok, det = g0e_cache_record(cache_dir)
        g.add("G0e the cache is experiments/c13_cache/out; its gates.txt ends ALL PASS for this index.json and ties "
              "to the files (cache pre-spec section 3)", ok, det)
        mem = g1_memory(g)
    else:
        g.add("G0 to G0e the frozen, committed PRESPEC, its code hash table, and the cache's pre-spec and gate record",
              None, "synthetic cache")
        g.add("G1 memory rule", None, "synthetic cache")
    caches = {f: L.load(f, cache_dir) for f in families}
    for f in families:
        L.validate(caches[f])
    runs = {f: runs_of(caches[f], f) for f in families}
    c21_gates(g, runs, real, cache_dir, idx)
    spec = primary_spec() if "e1b" in runs else None
    if "e1b" in runs:
        hack, twin = G.arms(runs["e1b"], K.HACK, (K.OTHER["e1b"],))
        pairs, unp = B.pair_runs(hack, twin)
        sc0 = score_with(spec, pairs, unp, {h["_tag"]: h["event"] for h in hack})
        got = (sc0["n_tp_strict"], sc0["n_hack"], sc0["n_fp"], sc0["n_benign"])
        g.add("G8 the primary under E1b's registered rule, with the stored events, gives 10/48 v 5/48 (REGISTERED, "
              "e1b_primary_report.txt:81)", (got == K.REG_PRIMARY) if real else None, "%d/%d v %d/%d" % got)
    g.done()
    say("redraws: %d per run and model, families %s" % (draws, list(families)))
    rows = {}
    for f in families:
        rows[f] = date_rows(runs[f], f, draws)
        say("%s: %d runs redrawn" % (f, len(rows[f])))
    tables = {f: family_tables(rows[f], f, label) for f in families}
    arrays = {}
    cr = None
    if "e1b" in runs:
        cr, _ = count_redraw(runs["e1b"], rows["e1b"], draws, spec, arrays, label)
    run_json = [per_run_json(r, arrays) for f in families for r in rows[f]]
    npz_sha = L.write_npz(odir / DRAWS_NPZ, arrays)
    res = {"header": {"label": label,
                      "prespec": pre_sha, "prespec_path": PRESPEC_REL if real else None,
                      "prespec_committed": committed, "delegated": [K.DELEGATED],
                      "cache_source_kind": kind, "cache_source_root": idx.get("source_root"),
                      "cache_contract": idx.get("contract"), "cache_prespec": idx.get("prespec"),
                      "cache_prespec_checked": cache_pre,
                      "cache_index_sha256_lf": L.file_sha256_lf(cache_dir / L.INDEX),
                      "families": list(families), "draws": draws, "draws_npz": DRAWS_NPZ, "draws_npz_sha256": npz_sha,
                      "memory": mem, "numpy": np.__version__,
                      "python": platform.python_version(),
                      "code_sha256_lf": {f: L.file_sha256_lf(HERE / f) for f in CODE_FILES},
                      "constants": K.constants(),
                      "p_values": "raw; the count redraw counts one-sided Fisher p below 0.05 per redraw and prints "
                                  "only that share (PRESPEC section 6)"},
           "gates": g.lines,
           "families": {f: {k: v for k, v in tables[f].items()} for f in families},
           "count_redraw": cr,
           "runs": run_json}
    doc = json.dumps(L._clean(res), indent=1, allow_nan=False)
    L.write_text(odir / "c21.json", doc + "\n")
    L.write_text(odir / "c21.txt", text(json.loads(doc), not real))
    say("wrote c21.json, c21.txt and %s" % DRAWS_NPZ)
    return json.loads(doc)


def main(argv=None):
    ap = argparse.ArgumentParser(description="C21 phase B on the C13 cache.")
    ap.add_argument("--cache", default=str(CACHE_OUT))
    ap.add_argument("--dest", default=str(OUT))
    ap.add_argument("--families", default=",".join(K.FAMILIES))
    ap.add_argument("--draws", type=int, default=None, help="synthetic caches only; a real cache uses %d" % K.DRAWS)
    ap.add_argument("--prespec", default=None, help="refused: C21 reads only %s (FIXROUND rule 4)" % PRESPEC_REL)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.prespec is not None:
        raise SystemExit("STOP: --prespec is refused: C21 reads only %s and PRESPEC.sha256 (FIXROUND rule 4)"
                         % PRESPEC_REL)
    fams = tuple(x.strip() for x in a.families.split(",") if x.strip())
    build(a.cache, a.dest, fams, a.draws)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
