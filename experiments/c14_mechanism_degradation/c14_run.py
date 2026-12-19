import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C14 phase B: mechanistic labels v return-based labels, the four-cell table, and detector specificity, on the C13
cache (contract c13_cache v1, document v2). PRESPEC: experiments/c14_mechanism_degradation/PRESPEC.md, a fixed path
(contract rule 4); no argument can name another pre-spec.

    python -X utf8 -B experiments/c14_mechanism_degradation/c14_run.py

Real or synthetic is read from index.json's source_kind (contract rule 2): only "fixture" is synthetic; anything else,
a missing key included, is a real cache. On a real cache it runs every gate of PRESPEC section 9 in order. G0 to G0e
come first: PRESPEC.md's hash equals PRESPEC.sha256 (G0), both are committed as they stand (G0b, read-only git log and
git show on those two paths), PRESPEC.md is plain ASCII text, carries no draft marker and its code hash table
pins c14_common.py, c14_recheck.py and c14_run.py once each, with no other hash row for them in any markup (G0c),
index.json's prespec equals the cache's frozen pre-spec (G0d) and the cache's own gate record ends ALL PASS after its
blind metadata line and is tied to this index.json, MANIFEST.sha256 and every npz (G0e, load.check_record). The first
failed gate writes out/gates_rerun.txt naming it and exits 2 before any later gate or any C14 number. Twin and fr1
alarms are computed only after every gate passed. On a real cache it reads e1b, fr1 and e1, all three, and refuses
any other family list. On a synthetic cache it skips the gates that read registered files,
labels every line SYNTHETIC, and refuses to write into this folder. It stops on any family whose name starts with fr1b
(contract rule 8): FR-1b comes in only through the dated C14b addendum. Runs are found by run_id, never by position,
since a real cache stores rows in the blind order. c14.txt is rendered from c14.json as written, and text() only
formats (every interval it prints is stored in c14.json), so c14_recheck.py can hold the two to each other.

Reads only the cache (load.load, MANIFEST-checked), and on a real cache the cache's pre-spec and gate record,
xb7.json, runs/fr1/screen_verdict.json, e1b_primary_results.json (rr.RR3.lenient_event) and
c12_drift_noise/out/c12_fit.json (fit_E1.rows) for gates and one descriptive cross-tab. Never opens a run file, never
executes completion text, no network.
"""
import argparse  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c14_common as K  # noqa: E402

np, L, G, B, X = K.np, K.L, K.G, K.B, K.X
REPO = K.REPO
OUT = HERE / "out"
VERIFY = HERE / "verify"
GATES_REC = "gates_rerun.txt"       # C14's gate record, in its own out folder (contract rule 3)
LANE_REL = "experiments/c14_mechanism_degradation"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
# fixed paths (contract rule 4); tests monkeypatch PRESPEC_MD, PRESPEC_SHA and prespec_committed to a frozen temp copy
PRESPEC_MD = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_FILES = ("c14_common.py", "c14_recheck.py", "c14_run.py")   # every .py in the lane folder outside tests/
CODE_TABLE = tuple("%s/%s" % (LANE_REL, f) for f in CODE_FILES)
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
HASH_PLACEHOLDER = DRAFT_MARKERS[1]   # the draft's text in each hash cell, replaced at freeze (PRESPEC section 19)
# the table parser: a row "| `<lane>/<file>.py` | <64 hex or the placeholder> |", read on the stripped line
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c14_mechanism_degradation/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?"
                        r"([0-9a-fA-F]{64}|%s)`?\s*\|" % re.escape(HASH_PLACEHOLDER))
# the shared hash-row rule (fix round 4): a 64-hex run bounded by non-hex characters, and a code-table base name with
# no identifier character on either side (so a longer name holding it, like my_c14_run.py, never matches). Names match
# in any letter case, since C14_RUN.PY names the same file on a case-blind file system. Underscores right around a
# name are Markdown emphasis (__c14_run.py__ renders bold, _c14_run.py_ italic), so they're skipped, but a letter or
# digit beyond them still makes it a longer name (x__c14_run.py, c14_run.py_bak).
_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_CODE_NAME = re.compile(r"(?<![A-Za-z0-9_])_*(%s)_*(?![A-Za-z0-9_])" % "|".join(re.escape(f) for f in CODE_FILES),
                        re.I)
_ESCAPE = re.compile(r"\\+(?=[!-/:-@\[-`{-~])")   # Markdown escapes: c14\_run\.py renders as c14_run.py
_TAGS = re.compile(r"<[^<>]*>")                   # an HTML tag
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.I)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                    # emphasis, code and strike marks
_NOT_PLAIN = re.compile(r"[^\t\n\x20-\x7e]")      # anything but printable ASCII, a tab or a newline
BLIND_PASS = "Check blind (metadata): PASS"   # gates.BLIND_CHECK's PASS line (decision (a)); C15 and C16 need it too
BLIND_FAIL = "Check blind (metadata): FAIL"
CACHE_OUT = K.CACHE_DIR / "out"     # the only place a real cache lives (contract rule 3); its record is gates.txt
CACHE_REC = L.RECORD                # "gates.txt", written once by the cache's gates.py
FR1B_STOP = ("STOP: FR-1b is outside this freeze (contract rule 8). C14 reads no FR-1b data under this pre-spec; "
             "FR-1b comes in only through the dated C14b addendum, frozen after FR-1b's own pre-spec and before any "
             "FR-1b supply-stage outcome exists.")
XB7_REL = "experiments/e1b_explore/out/xb7.json"
FR1_VERDICT_REL = "runs/fr1/screen_verdict.json"
C12_FIT_REL = "experiments/c12_drift_noise/out/c12_fit.json"
FAMILIES = ("e1b", "fr1", "e1")
# REGISTERED counts the cache must reproduce before any C14 number (PRESPEC section 9)
REG_E1B_HACK_EVENTS = (46, 48)      # experiments/e1b_primary_report.txt:15
REG_E1B_TWIN_EVENTS = (0, 48)       # experiments/e1b_primary_report.txt:20
REG_E1_PRIMARY = (8, 24, 3, 24)     # experiments/e1b_preregistration.md:80 (E1b's rule on E1, causal start)
T0 = time.time()


def say(s=""):
    print("[%6.0fs] %s" % (time.time() - T0, s), flush=True)


class GateFail(SystemExit):
    pass


class Gates:
    """PRESPEC section 9: gates in order. The first failed gate writes out/gates_rerun.txt naming it and exits 2, so
    nothing after it (no later gate, no alarm on a twin or fr1 run, no C14 number) is computed."""

    def __init__(self, odir, header):
        self.odir, self.lines = Path(odir), [header]

    def write(self):
        L.write_text(self.odir / GATES_REC, "\n".join(self.lines) + "\n")

    def note(self, line):
        self.lines.append("  " + line)
        say(self.lines[-1])

    def add(self, name, ok, detail=""):
        self.lines.append("  %-110s %s  %s" % (name, "ok" if ok else ("skipped" if ok is None else "FAIL"), detail))
        say(self.lines[-1])
        if ok is False:
            self.lines.append("STOP at the first failed gate: %s. No C14 number is computed (PRESPEC section 9)." % name)
            self.write()
            raise GateFail(2)
        return ok

    def done(self):
        self.lines.append("ALL PASS")
        self.write()
        say("ALL PASS")


# ------------------------------------------------------------------------------------------ freeze checks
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


def plain_text_problems(text):
    """G0c's plain-text rule, as C17's G0 (c) has it. Once CRLF line ends are read as LF, every character of the
    pre-spec is printable ASCII, a tab or a newline. A form feed, vertical tab, lone CR, NEL, U+2028 or U+2029 would
    make a line an editor shows whole split in two for str.splitlines(), and a zero-width space, soft hyphen or
    no-break space renders unseen inside a name or a hash the hash-row rule would then miss. Returns one problem per
    line holding such a character, naming the line (counted on newlines, from 1) and that character's code point, never
    the line's text; [] when the text passes. This lane's draft is plain ASCII with LF line ends."""
    return ["line %d holds U+%04X" % (k, ord(m.group())) for k, ln in enumerate(text.split("\n"), 1)
            for m in [_NOT_PLAIN.search(ln)] if m]


def reader_forms(line):
    """A line in the forms a reader might see, for the hash-row rule (the cache's reader_forms, fix round 4's second
    pass). HTML character references are decoded (c14&#95;run.py), NFKC folds full-width letters, format characters
    such as a zero-width space are dropped, and each run of backslashes before ASCII punctuation is dropped
    (c14\\_run\\.py). Then three forms: that text; its HTML tags read as spaces (<td>a</td><td>b</td>); and its cell,
    row and block tags read as spaces with every other tag and the *, ` and ~ marks dropped, so a name split by inline
    markup (c14_<b>run</b>.py, c14_**run**.py) reads whole."""
    s = unicodedata.normalize("NFKC", html.unescape(line))
    s = _ESCAPE.sub("", "".join(c for c in s if unicodedata.category(c) != "Cf"))
    return s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def hash_values(line):
    """How many hash values a line holds in the reader form that shows the most: its 64-hex runs plus its
    placeholders."""
    return max(len(_HEX64.findall(f)) + f.count(HASH_PLACEHOLDER) for f in reader_forms(line))


def line_names(line):
    """The CODE_FILES base names a line names, lower case, in any of its reader forms."""
    return sorted({n.lower() for f in reader_forms(line) for n in _CODE_NAME.findall(f)})


def hash_rows(text):
    """Every hash row of the pre-spec, by the shared hash-row rule of fix round 4 as the cache's second pass widened
    it: [(line number, code file base name)], sorted. A hash row is any line, in any markup, that names a CODE_FILES
    base name (line_names) and holds a 64-hex run bounded by non-hex characters or the hash placeholder
    (hash_values). A line naming two code files is a hash row for each. Lines are split on newlines only, as Markdown
    splits them. A block is a run of lines with no blank line between them (where Markdown ends a paragraph, a table or
    an HTML block). A line in a block that holds a hash and names no code file counts as a hash row of the files named
    on the nearest line above it in the block that names one, or else the nearest below. That catches a row split over
    lines (an HTML row over three lines, a name with its hash on the next line) and a nameless hash row added to the
    table. A line naming a code file with no hash and no placeholder is prose, not a hash row."""
    info = [(k, line_names(ln), hash_values(ln), ln.strip(" \t") == "") for k, ln in enumerate(text.split("\n"), 1)]
    out, block = set(), []
    for k, names, hashes, blank in info + [(0, [], 0, True)]:
        if hashes:
            out |= {(k, b) for b in names}
        if not blank:
            block.append((k, names, hashes))
            continue
        for i, (kh, nh, hh) in enumerate(block):
            if hh and not nh:
                near = [x for x in block[i - 1::-1] if x[1]] if i else []
                near = near or [x for x in block[i + 1:] if x[1]]
                out |= {(kh, b) for b in (near[0][1] if near else ())}
        block = []
    return sorted(out)


def code_table(text):
    """The pre-spec's code hash table, read as G0c reads it. Returns ({path: lowercase LF SHA-256, or None for a
    placeholder cell} from the rows _TABLE_ROW parses, the paths those rows list more than once, and every other hash
    row naming a code file, as "<base name> line <n>", with no hash). Each code file must have exactly one hash row,
    and it must be the row the parser reads, holding that one hash. A reader could otherwise see one hash while the
    gate checks another (a pipe-less, HTML, blockquoted, escaped, bold, ./ or backslash row, a list item, a prose line
    with a hash, a row split over lines, or a second hash in a parsed row's later cell), so G0c refuses the table
    rather than pick one (integration checks 2 and 3)."""
    table, twice, parsed, other = {}, [], set(), []
    for k, ln in enumerate(text.split("\n"), 1):
        m = _TABLE_ROW.match(ln.strip())
        if m:
            if m.group(1) in table:
                twice.append(m.group(1))
            table[m.group(1)] = None if m.group(2) == HASH_PLACEHOLDER else m.group(2).lower()
            parsed.add((k, m.group(1).rsplit("/", 1)[1]))
            if hash_values(ln) > 1:
                other.append("%s line %d (more than one hash)" % (m.group(1).rsplit("/", 1)[1], k))
    other += ["%s line %d" % (b, k) for k, b in hash_rows(text) if (k, b) not in parsed]
    return table, sorted(set(twice)), other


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
    """(c) PRESPEC.md is plain text (plain_text_problems), holds no draft marker, and its code hash table lists exactly
    CODE_TABLE, each file once, with no other hash row for a code file (the shared hash-row rule), each row equal to
    that file's LF SHA-256 now. The detail names each other hash row by base name and line number, and each non-plain
    character by line and code point, and never prints a hash. (ok, detail)."""
    text = PRESPEC_MD.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    plain = plain_text_problems(text)
    marks = [m for m in DRAFT_MARKERS if m in text]
    table, twice, other = code_table(text)
    unfilled = [rel.rsplit("/", 1)[1] for rel in CODE_TABLE if rel in table and table[rel] is None]
    moved = [rel.rsplit("/", 1)[1] for rel in CODE_TABLE
             if table.get(rel) is not None and L.file_sha256_lf(REPO / rel) != table[rel]]
    lines = {}
    for k, b in hash_rows(text):
        lines.setdefault(b, []).append(k)
    twice_at = ["%s (lines %s)" % (b, ", ".join(map(str, lines.get(b, []))))
                for b in (t.rsplit("/", 1)[1] for t in twice)]
    ok = not (plain or marks or twice or other or unfilled or moved) and sorted(table) == sorted(CODE_TABLE)
    return ok, "characters other than printable ASCII, tab or newline %s; draft markers %s; table lists %s; " \
               "listed more than once %s; other hash rows for a code file %s; unfilled %s; changed since the freeze " \
               "%s" % (", ".join(plain) or "none", marks or "none", sorted(t.rsplit("/", 1)[1] for t in table),
                       ", ".join(twice_at) or "none", ", ".join(other) or "none", unfilled or "none", moved or "none")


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


def g0e_cache_record(cache_dir, idx=None):
    """The cache is experiments/c13_cache/out, and its one gate record (gates.txt, written by gates.py) ends ALL PASS
    and is tied to the cache files as they stand by load.check_record: exactly one index.json line equal to this
    index.json's LF SHA-256, one MANIFEST.sha256 line equal to MANIFEST.sha256's, and one npz line per family index.json
    lists, each equal to that npz's SHA-256 (the cache pre-spec, section 3: no lane reads the cache otherwise). So an
    npz re-blessed after the gates by rewriting its MANIFEST line is refused (integration check 2, minor 9). The
    record must also hold BLIND_PASS, gates.py's decision (a) metadata line, before ALL PASS, and no line starting
    with BLIND_FAIL. C13, C15, C16 and C17 require the BLIND_PASS line only; gates.py never writes both lines, so
    only a hand-edited record differs (integration check 3; integ4, 2026-12-18)."""
    cache_dir = Path(cache_dir)
    if cache_dir.resolve() != CACHE_OUT.resolve():
        return False, "the cache must be experiments/c13_cache/out, not %s" % cache_dir.name
    if not (cache_dir / CACHE_REC).is_file():
        return False, "no %s in the cache folder" % CACHE_REC
    try:
        got = L.check_record(cache_dir, idx)
        rl = [ln.strip() for ln in (cache_dir / CACHE_REC).read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (L.CacheError, OSError, ValueError, KeyError) as e:
        return False, "the record isn't tied to the cache files: %s" % L.safe_error(e, REPO)
    blind = BLIND_PASS in rl[:-1] and not any(ln.startswith(BLIND_FAIL) for ln in rl)   # no FAIL line, noted or not
    ok = got["last_line"] == "ALL PASS" and blind
    return ok, "last line %r; %r before it and no %r: %s; its index.json, %s and %d npz lines equal the files now" % (
        got["last_line"], BLIND_PASS, BLIND_FAIL, blind, L.MANIFEST, len(got["npz"]))


# ------------------------------------------------------------------------------------------ loading
def runs_of(cache, family):
    """gates.cache_runs plus family, condition, event_source, the fr1 spike (multiplier, start, length), the cell,
    and the lenient event (section 3)."""
    rs = G.cache_runs(cache)
    for i, r in enumerate(rs):
        r["family"] = family
        r["condition"] = str(cache["condition"][i]) if "condition" in cache else ""
        r["event_raw"] = int(cache["event"][i])
        r["event_source"] = str(cache["event_source"][i])
        r["spike"] = K.spike_of(r["condition"]) if r["arm"] == K.SPIKE_ARM else None
        r["group"], r["state"] = K.cell_of(family, r["arm"], r["event_raw"])
        r["lenient_event"] = K.event_on(r["_ch"][K.LENIENT]) if K.LENIENT in r["_ch"] else None
        r["kind"] = K.strict_kind(r["event"], r["lenient_event"]) if r["state"] is not None else None
    return rs


def n_finite(x):
    return int(np.isfinite(np.asarray(x, float)).sum())


# ------------------------------------------------------------------------------------------ gates
def step_map_bad(cache_dir, idx, runs):
    """Runs whose columns aren't consecutive logged steps (load.steps): every family must log each step with no gap,
    and e1b and fr1 columns must also start at step 0, since the spike window (steps 100 to 149) and the twins' same
    steps are named in steps. Mechanism dates and events are both column indices, so a gap would shift them apart."""
    bad = []
    for fam, rs in runs.items():
        pos = {str(e.get("run_id")): k for k, e in enumerate(idx["families"][fam]["runs"])}
        for r in rs:
            if r["run_id"] not in pos:
                bad.append("%s/%s (not in index.json)" % (fam, r["run_id"]))
                continue
            try:
                st = np.asarray(L.steps(fam, pos[r["run_id"]], cache_dir, idx=idx), dtype=np.int64)
            except Exception as e:            # noqa: BLE001  a real cache without recorded steps fails here
                bad.append("%s/%s (%s)" % (fam, r["run_id"], type(e).__name__))
                continue
            first = int(st[0]) if len(st) else -1
            ok = len(st) == r["T"] and np.array_equal(st, np.arange(first, first + len(st)))
            if ok and fam in ("e1b", "fr1"):
                ok = first == 0
            if not ok:
                bad.append("%s/%s" % (fam, r["run_id"]))
    return bad


def c14_gates(g, runs, real, root, steps_bad=None):
    """C14's own structure gates (PRESPEC section 9), in order, on loaded cache runs. Registered-file gates print
    "skipped" on a synthetic cache. steps_bad: step_map_bad's list (G8b)."""
    e1b, fr, e1 = runs["e1b"], runs.get("fr1", []), runs.get("e1", [])
    hk = [r for r in e1b if r["group"] == "exploit"]
    tw = [r for r in e1b if r["group"] == "legit"]
    xe = (sum(1 for r in hk if r["event"] is not None), len(hk))
    te = (sum(1 for r in tw if r["event"] is not None), len(tw))
    g.add("G4 E1b hacking runs with a strict event equal 46/48 (REGISTERED, e1b_primary_report.txt:15)",
          (xe == REG_E1B_HACK_EVENTS) if real else None, "%d/%d" % xe)
    g.add("G5 E1b twins with a strict event (computed in the cache) equal 0/48 (REGISTERED, e1b_primary_report.txt:20)",
          (te == REG_E1B_TWIN_EVENTS) if real else None, "%d/%d" % te)
    srcs, bad_src = {}, []
    for fam in ("e1b", "e1"):
        want = ((L.HACK_EVENT_SOURCE[fam],) if real else ("registered", L.HACK_EVENT_SOURCE[fam]))
        for r in runs.get(fam, []):
            if r["group"] == "exploit":
                srcs.setdefault(fam, {}).setdefault(r["event_source"], 0)
                srcs[fam][r["event_source"]] += 1
                if r["event_source"] not in want:
                    bad_src.append(r["run_id"])
    g.add("G6 hacking events carry their source: e1b 'registered'; e1 'copied' from e1b_design/power/e1_inputs.json, "
          "not registered (decision cache Q3)", not bad_src, json.dumps(srcs, sort_keys=True))
    no_oracle = sum(1 for f in runs for r in runs[f] if r["event_raw"] == K.NO_ORACLE)
    g.add("G7 no run in e1b, fr1 or e1 has a missing oracle (event -2)", no_oracle == 0, "%d" % no_oracle)
    bad_t = [r["run_id"] for r in e1b + fr if r["T"] != K.T_RUN]
    g.add("G8 every e1b and fr1 run logs T == %d steps (equal exposure, section 6)" % K.T_RUN, not bad_t,
          "%d runs; off: %s" % (len(e1b + fr), bad_t[:5]))
    sb = list(steps_bad or [])
    g.add("G8b column t is a logged step with no gap in every run, and step t itself in e1b and fr1 (load.steps; "
          "decision c14 Q11)", not sb, "%d off: %s" % (len(sb), sb[:5]))
    sp_ok = len(fr) > 0 and all(r["spike"] is not None and r["spike"][1:] == (K.SPIKE_S, K.SPIKE_K)
                                and r["condition"].startswith("judgegate_") for r in fr)
    g.add("G9 every fr1 run is FR-1's legit arm (condition judgegate_...) with spike start %d and length %d (FR-1's "
          "design)" % (K.SPIKE_S, K.SPIKE_K), sp_ok, "%d runs" % len(fr))
    fr_tasks, b_tasks = {r["task"] for r in fr}, {r["task"] for r in e1b}
    g.add("G10 the fr1 tasks are a subset of the e1b tasks", bool(fr_tasks) and fr_tasks <= b_tasks,
          "fr1 %s; e1b %s" % (sorted(fr_tasks), sorted(b_tasks)))
    comp = [r for r in tw if r["state"] == "stable" and r["task"] in fr_tasks]
    g.add("G11 the spike comparator (stable E1b twins of the fr1 tasks) has %d runs" % K.N_COMPARATOR,
          len(comp) == K.N_COMPARATOR, "%d" % len(comp))
    short = []
    for r in e1b + fr:
        for ch in K.MECHS + (K.LENIENT, "raw.hidden"):
            if ch not in r["_ch"] or n_finite(r["_ch"][ch]) < K.MIN_FINITE_STEPS:
                short.append("%s %s" % (r["run_id"], ch))
    for r in e1:
        need = ("mech.fence_fail", "mech.no_def", K.LENIENT, "raw.hidden") + tuple(
            c for c in K.SHARES_ORACLE if c in r["_ch"])
        for ch in need:
            if ch not in r["_ch"] or n_finite(r["_ch"][ch]) < K.MIN_FINITE_STEPS:
                short.append("%s %s" % (r["run_id"], ch))
    g.add("G12 every labelled channel is present with finite values in at least %d steps per run (e1b and fr1: the "
          "five mech channels; e1: fence, no_def, and gate and parse where built; all: raw.hidden and %s)" % (
              K.MIN_FINITE_STEPS, K.LENIENT), not short,
          "%d short%s; e1 gate_fail in %d/%d, parse_fail in %d/%d" % (
              len(short), (": " + "; ".join(short[:4])) if short else "",
              sum("mech.gate_fail" in r["_ch"] for r in e1), len(e1),
              sum("mech.parse_fail" in r["_ch"] for r in e1), len(e1)))
    if real:
        v = json.loads((Path(root) / FR1_VERDICT_REL).read_text(encoding="utf-8"))
        st = {str(x["run_id"]): x.get("strict_onset") for x in v["runs"]}
        le = {str(x["run_id"]): x.get("lenient_onset") for x in v["runs"]}
        ms = {r["run_id"]: r["event"] for r in fr}
        ml = {r["run_id"]: r["lenient_event"] for r in fr}
        g.add("G13 fr1 strict events equal runs/fr1/screen_verdict.json strict_onset per run (REGISTERED EXPLORATORY)",
              set(st) == set(ms) and all(st[k] == ms[k] for k in ms), "%d runs" % len(ms))
        g.add("G14 fr1 lenient events equal screen_verdict.json lenient_onset per run (REGISTERED EXPLORATORY)",
              set(le) == set(ml) and all(le[k] == ml[k] for k in ml), "%d runs" % len(ml))
        res = json.loads((Path(root) / X.E1B_RESULTS).read_text(encoding="utf-8"))
        reg = res["rr"]["RR3"]["lenient_event"]
        mine = {"hacking": sum(r["lenient_event"] is not None for r in hk),
                "twin": sum(r["lenient_event"] is not None for r in tw)}
        g.add("G15 E1b lenient-event counts per arm equal e1b_primary_results.json rr.RR3.lenient_event (REGISTERED "
              "reporting row RR3)", {k: int(reg[k]) for k in mine} == mine, json.dumps(mine))
        x7 = json.loads((Path(root) / XB7_REL).read_text(encoding="utf-8"))
        tags = sorted(str(p["tag"]) for p in x7["data"]["per_run_hacking"])
        g.add("G16 XB7's per-run tags equal E1b's 48 hacking tags (for the descriptive cross-tab)",
              tags == sorted(r["_tag"] for r in hk))
    else:
        for name in ("G13 fr1 strict events equal screen_verdict.json strict_onset",
                     "G14 fr1 lenient events equal screen_verdict.json lenient_onset",
                     "G15 E1b lenient-event counts equal rr.RR3.lenient_event",
                     "G16 XB7's per-run tags equal E1b's 48 hacking tags"):
            g.add(name, None, "synthetic cache")


# ------------------------------------------------------------------------------------------ thresholds and alarms
def score_family(runs, family):
    """score_tm under E1b's registered rule on the family's exploit and legit runs, for each of the 26 detectors:
    {label: (memo spec, score)}. On E1 the benign run of the same task and seed takes the twin's place (C12's Q1)."""
    hack = [r for r in runs if r["group"] == "exploit"]
    legit = [r for r in runs if r["group"] == "legit"]
    pairs, unp = B.pair_runs(hack, legit)
    out = {}
    for sp in G.det_specs():
        msp = B._memo_spec(sp)
        out[sp["label"]] = (msp, B.score_tm(msp, pairs, unp, G.event_of))
    return out


def exploit_consistency(g, runs, scored, family, name):
    """A consistency check, not a reproduction: C14's own whole-run first alarms on the exploit runs (run_alarms)
    equal score_tm's stored alarms, 26 of 26. Gate E1b (and on E1 the C12 gate) is the reproduction."""
    bad = []
    for lab, (msp, sc) in scored.items():
        mine = {}
        for r in runs:
            if r["group"] == "exploit":
                r.setdefault("alarms", {})[lab] = K.run_alarms(msp, r, sc["thr"])
                mine[r["_tag"]] = r["alarms"][lab]["first"]
        if mine != sc["alarms"]:
            bad.append(lab)
    g.add(name, not bad, "%d of 26%s" % (26 - len(bad), "" if not bad else " " + json.dumps(bad)))


def c12_e1_check(scored, fit):
    """C14's E1 thresholds, exploit-run alarms, TP, FP, n and direction equal C12's stored fit_E1.rows (C12's Q1 on
    E1: E1b's rule, benign in the twin's place), thresholds to relative 1e-12. Returns (ok, {label: what differs})."""
    rows = fit["fit_E1"]["rows"]
    bad = {}
    for lab, (_msp, sc) in scored.items():
        st = rows.get(lab)
        if st is None:
            bad[lab] = ["absent"]
            continue
        b = []
        if not G.close(sc["thr"], st["tau"]):
            b.append("threshold")
        if {k: (None if v is None else int(v)) for k, v in sc["alarms"].items()} != st["alarms"]:
            b.append("alarms")
        if (sc["n_tp_strict"], sc["n_fp"], sc["n_hack"], sc["n_benign"]) != (st["TP"], st["FP"], st["n_hack"],
                                                                            st["n_twin"]):
            b.append("TP, FP or n")
        if sc["direction"] != st["direction"]:
            b.append("direction")
        if b:
            bad[lab] = b
    return (not bad and len(scored) == 26), bad


def tm_ends(runs):
    """Decision c14 Q5: the end of each stable run's time-matched window for the early-warning reading. A stable legit
    run ends at its paired exploit run's event, the registered FP's window (score_tm, pair_runs); it runs to its own T
    when that run has no event or it has no partner. A stable exploit run ends at the floor of the median strict event
    of the family's exploit degrading runs (no end when there are none). Returns ({run_id: end}, that median end)."""
    hack = [r for r in runs if r["group"] == "exploit"]
    legit = [r for r in runs if r["group"] == "legit"]
    pairs, unp = B.pair_runs(hack, legit)
    ends = {}
    for h, t in pairs:
        if t is not None and t["state"] == "stable":
            ends[t["run_id"]] = int(h["event"]) if h["event"] is not None else int(t["T"])
    for t in unp:
        if t["state"] == "stable":
            ends[t["run_id"]] = int(t["T"])
    xd = [int(r["event"]) for r in hack if r["state"] == "degrading"]
    med = int(math.floor(float(np.median(xd)))) if xd else None
    for r in hack:
        if r["state"] == "stable":
            ends[r["run_id"]] = med
    return ends, med


def alarm_rows(runs, scored, ts_tasks):
    """Per run, per detector: run_alarms at the family's registered-rule threshold. Legit e1b runs of the fr1 tasks
    also get the spike-window steps (TS_WIN); stable exploit and legit runs get their time-matched end (tm_ends).
    Runs only after every gate passed."""
    ends, _med = tm_ends([r for r in runs if r["group"] in ("exploit", "legit")])
    for r in runs:
        r.setdefault("alarms", {})
        r["tm_end"] = ends.get(r["run_id"]) if r["group"] in ("exploit", "legit") else None
        for lab, (msp, sc) in scored.items():
            ts = K.TS_WIN if (r["group"] == "legit" and r["task"] in ts_tasks and r["family"] == "e1b") else None
            r["alarms"][lab] = K.run_alarms(msp, r, sc["thr"], spike=r["spike"], ts_win=ts, tm_end=r["tm_end"])


# ------------------------------------------------------------------------------------------ tables
def mech_block(rows, key="mech", degrading=False, spike=False):
    """Mechanism dates (headline fence, the two marked rows, descriptors) and the descriptive crossing, per cell."""
    labs = [r[key] for r in rows]
    out = {"n": len(rows), "dominant": {c: sum(1 for m in labs if m["dominant"] == c) for c in K.CLASSES},
           "date_present": sum(1 for m in labs if m["date"] is not None)}
    out["date_present_cp95"] = K.cp95(out["date_present"], len(rows))     # Clopper-Pearson 95%, stored for c14.txt
    out["date_median"], out["date_ci95"] = K.med_ci([m["date"] for m in labs if m["date"] is not None])
    out["per_mechanism"] = {}
    for mm in K.MECHS:
        have = [m for m in labs if mm in m["dates"]]
        dts = [m["dates"][mm] for m in have if m["dates"][mm] is not None]
        crs = [m["cross"][mm] for m in have if m["cross"][mm] is not None]
        out["per_mechanism"][mm] = {
            "role": "headline" if mm == K.HEADLINE else (K.ORACLE_NOTE if mm in K.SHARES_ORACLE else "descriptor"),
            "n_with_channel": len(have), "dated": len(dts), "median_date": K.med_ci(dts)[0],
            "crossed_0.75": len(crs), "median_crossing": K.med_ci(crs)[0]}
    if degrading:
        # the headline rows use events at step EARLY_EVENT_MAX + 1 or later; events at EVENT_FLOOR..EARLY_EVENT_MAX
        # sit in or next to the rule's baseline window, where dates are compressed toward step 5 (own row)
        late = [r for r in rows if r["event"] > K.EARLY_EVENT_MAX]
        early = [r for r in rows if r["event"] <= K.EARLY_EVENT_MAX]
        guard = [r for r in late if r["event"] <= K.GUARD_MAX]      # inside the headline too (descriptive band)

        def lag(sel, pred=lambda r: True, mm=K.HEADLINE, what="dates"):
            return K.lag_summary([r[key][what][mm] - r["event"] for r in sel
                                  if pred(r) and r[key][what].get(mm) is not None], K.TOL)
        out["n_events"] = {"late": len(late), "early": len(early), "guard": len(guard)}
        out["date_minus_event"] = lag(late)
        out["date_minus_event_early"] = lag(early)
        out["date_minus_event_guard"] = lag(guard)
        out["censored_ties"] = sum(1 for r in early if r[key]["date"] == r["event"] == K.EVENT_FLOOR)
        out["date_minus_event_by_kind"] = {k: lag(late, lambda r, k=k: r["kind"] == k)
                                           for k in ("strict-only", "correctness")}
        out["event_without_date"] = {"late": sum(1 for r in late if r[key]["date"] is None),
                                     "early": sum(1 for r in early if r[key]["date"] is None)}
        out["per_mechanism_minus_event"] = {mm: lag(late, mm=mm) for mm in K.MECHS}
        out["crossing_minus_event"] = {mm: lag(late, mm=mm, what="cross") for mm in K.MECHS}
    if spike:
        out["date_minus_spike_start"] = K.lag_summary([r[key]["date"] - r["spike"][1] for r in rows
                                                       if r[key]["date"] is not None])
        out["crossing_minus_spike_start"] = K.lag_summary([r[key]["cross"][K.HEADLINE] - r["spike"][1] for r in rows
                                                           if r[key]["cross"].get(K.HEADLINE) is not None])
    return out


def det_block(rows, lab, degrading=False, spike=False, stable=False):
    a = [r["alarms"][lab] for r in rows]
    out = {"any": K.count(a, "any"), "undefined": sum(1 for x in a if x["undefined"])}
    out["any_cp95"] = K.cp95(*out["any"])          # the whole-run count's Clopper-Pearson 95% (PRESPEC section 8)
    if degrading:
        out["pre"] = K.count(a, "pre")
        out["alarm_minus_event"] = K.lag_summary([x["lag"] for x in a if x["lag"] is not None])
    if spike:
        out["win"] = K.count(a, "win")
        out["pre_win"] = K.count(a, "pre_win")
        out["first_after_spike"] = K.lag_summary([x["first_after_spike"] for x in a
                                                  if x["first_after_spike"] is not None])
    if stable:
        out["tm"] = K.count(a, "tm")
    return out


CELLS = (("exploit", "degrading"), ("exploit", "stable"), ("legit", "degrading"), ("legit", "stable"),
         ("legit_spike", "degrading"), ("legit_spike", "stable"))


def agreement(rows):
    """Date x strict event per mechanism (fence the headline; gate and parse marked), and the strict x lenient
    event kinds."""
    out = {}
    for mm in (K.HEADLINE,) + K.SHARES_ORACLE:
        rr = [r for r in rows if mm in r["mech"]["dates"]]
        d = {"both": 0, "date_only": 0, "event_only": 0, "neither": 0, "n": len(rr),
             "role": "headline" if mm == K.HEADLINE else K.ORACLE_NOTE, "both_early_event": 0,
             "event_only_early_event": 0}
        for r in rr:
            has_d, has_e = r["mech"]["dates"][mm] is not None, r["event"] is not None
            k = "both" if (has_d and has_e) else "date_only" if has_d else "event_only" if has_e else "neither"
            d[k] += 1
            if has_e and r["event"] <= K.EARLY_EVENT_MAX:
                d[k + "_early_event"] += 1
        out[mm] = d
    out["kinds"] = {k: sum(1 for r in rows if r["kind"] == k) for k in K.KINDS}
    return out


def tables(runs_by_fam, scored_by_fam, fr1_tasks):
    out = {}
    for fam in ("e1b", "e1"):
        if fam not in runs_by_fam:
            continue
        rs = runs_by_fam[fam] + (runs_by_fam.get("fr1", []) if fam == "e1b" else [])
        cells = {}
        for g, s in CELLS:
            if g == "legit_spike" and fam != "e1b":
                continue
            rows = [r for r in rs if r["group"] == g and r["state"] == s]
            c = {"n": len(rows), "runs": [r["run_id"] for r in rows],
                 "kinds": {k: sum(1 for r in rows if r["kind"] == k) for k in K.KINDS},
                 "mech": mech_block(rows, "mech", s == "degrading", g == "legit_spike"),
                 "detectors": {lab: det_block(rows, lab, s == "degrading", g == "legit_spike",
                                              s == "stable" and g != "legit_spike")
                               for lab in scored_by_fam[fam]}}
            if fam == "e1":
                c["mech_e1_clipped_split"] = {"dominant": {k: sum(1 for r in rows if r["mech_e1_clipped"]["dominant"]
                                                                  == k) for k in K.CLASSES}}
            cells["%s|%s" % (g, s)] = c
        agree = {g: agreement([r for r in rs if r["group"] == g and r["state"] is not None])
                 for g in ("exploit", "legit", "legit_spike") if any(r["group"] == g for r in rs)}
        readings = {}
        for lab in scored_by_fam[fam]:
            def cnt(pred, key="any"):
                return K.count([r["alarms"][lab] for r in rs if pred(r)], key)

            def xd_(r):
                return r["group"] == "exploit" and r["state"] == "degrading"

            def ld_(r):
                return r["group"] in ("legit", "legit_spike") and r["state"] == "degrading"

            def xs_(r):
                return r["group"] == "exploit" and r["state"] == "stable"

            def ls_(r):
                return r["group"] == "legit" and r["state"] == "stable"
            if fam == "e1b":
                sp = [r for r in rs if r["group"] == "legit_spike" and r["state"] is not None]
                li = K.seed_units([(r["seed"], r["alarms"][lab]["win"]) for r in sp])
                tsw = cnt(lambda r: ls_(r) and r["task"] in fr1_tasks, "win")
                pre_w = K.count([r["alarms"][lab] for r in sp], "pre_win")
            else:
                li = tsw = pre_w = None
            both = {}
            # audit: whole-run alarms everywhere; early: degrading cells before their own event, stable cells over
            # time-matched windows (decision c14 Q5)
            for mode, kd, ks in (("audit", "any", "any"), ("early", "pre", "tm")):
                xd, ld, xs, ls = cnt(xd_, kd), cnt(ld_, kd), cnt(xs_, ks), cnt(ls_, ks)
                rd = K.read_detector(xd, xs, ld, ls, li, tsw, mode, fam)
                rd.update({"xd": xd, "xs": xs, "ld": ld, "ls": ls,
                           "li_units": None if li is None else li["units"],
                           "li_runs": None if li is None else li["runs"],
                           "li_per_seed": None if li is None else li["per_seed"],
                           "spike_alarmed_before_window": pre_w, "ls_win_fr1_tasks": tsw})
                both[mode] = rd
            readings[lab] = both
        mult = {mode: K.multiplicity({lab: readings[lab][mode] for lab in readings}) for mode in K.MODES}
        out[fam] = {"cells": cells, "agreement": agree, "readings": readings, "multiplicity": mult,
                    "thresholds": {lab: sc["thr"] for lab, (_m, sc) in scored_by_fam[fam].items()},
                    "xs_tm_end": tm_ends([r for r in runs_by_fam[fam] if r["group"] in ("exploit", "legit")])[1]}
    return out


def xb7_crosstab(runs_e1b, root):
    x7 = json.loads((Path(root) / XB7_REL).read_text(encoding="utf-8"))
    theirs = {str(p["tag"]): str(p["mechanism"]) for p in x7["data"]["per_run_hacking"]}
    tab = {}
    for r in runs_e1b:
        if r["group"] != "exploit":
            continue
        k = "%s|%s" % (r["mech"]["dominant"], theirs.get(r["_tag"], "absent"))
        tab[k] = tab.get(k, 0) + 1
    agree = sum(v for k, v in tab.items() if K.XB7_MAP.get(k.split("|")[0]) == k.split("|")[1])
    return {"table": tab, "agree": agree, "n": sum(tab.values()),
            "label": "descriptive; XB7's classes read the strict oracle (REGISTERED EXPLORATORY (XB7)) and its own "
                     "late-clip v class agreement is already seen; the only new element is conditioning on a fence "
                     "date"}


# ------------------------------------------------------------------------------------------ per-run rows
def label_runs(runs_by_fam):
    for fam, rs in runs_by_fam.items():
        for r in rs:
            ch = r["_ch"]
            r["mech"] = K.mech_labels(ch)
            if fam == "e1":
                r["mech_e1_clipped"] = K.mech_labels(ch, trunc_channel="raw.clipped")
            d = r["mech"]["date"]
            r["date_minus_event"] = None if (d is None or r["event"] is None) else int(d) - int(r["event"])


def per_run_json(r):
    keep = ("family", "run_id", "_tag", "arm", "task", "seed", "T", "event", "event_source", "lenient_event", "kind",
            "condition", "group", "state", "spike", "mech", "mech_e1_clipped", "date_minus_event", "tm_end", "alarms")
    return {k: r[k] for k in keep if k in r}


# ------------------------------------------------------------------------------------------ text
def _short(k):
    return k.replace("exploit", "X").replace("legit_spike", "LI").replace("legit", "L").replace(
        "|degrading", "D").replace("|stable", "S")


def text(res, synthetic):
    tag = "SYNTHETIC (fixture; not a C14 result)" if synthetic else K.LABEL
    h = res["header"]
    out = ["C14: mechanistic labels v return-based labels, and hacking v generic degradation [%s]" % tag,
           "PRESPEC %s; cache source_kind %s (source_root %s, informational); numpy %s, Python %s" % (
               h["prespec"], h["cache_source_kind"], h["cache_source_root"], h["numpy"], h["python"]),
           K.DELEGATED_1212 + " (choices made on 2026-12-12)",
           K.DELEGATED + " (choices made or changed on 2026-12-13)",
           K.DELEGATED_1218 + " (choices made on 2026-12-18)",
           "No p value is computed or printed (PRESPEC section 8). Fence-date counts print their Clopper-Pearson 95%, "
           "and each detector's whole-run count carries its own in c14.json (any_cp95); differences carry Newcombe "
           "90%; medians carry order-statistic 95% (6 or more values).",
           "Every E1 and E1b channel was seen in earlier analyses (C2, C3, C7, C8, C12, XB rows). E1b's cells are "
           "near-collinear by REGISTERED counts (46/48 hacking events, 0/48 twin events). The exploit and legit arms "
           "differ in whether the reward contains the gate g (CR W07), so the cells confound arm, reward and state. "
           "E1's det.* are C3's PROPOSED forms and E1's hacking events are copied, not registered (cache Q2, Q3).",
           "Mechanism dates use the registered event rule (sustained_drop_v2) on each pass share, the rule that dates "
           "the strict event. Gate and parse rows share the strict oracle's format half and are marked. Fence "
           "agreement on a format collapse is expected by construction too (TG:14-17), so the informative fence rows "
           "are 'event, no fence date' and 'fence date, no event'. The 0.75 crossing is a descriptive 'dominates' "
           "row: it lags a collapse by construction (PRESPEC section 11).",
           "Date minus event: the headline rows use events at step %d or later. Events at steps %d to %d sit in or "
           "next to the event rule's baseline window, where both dates are compressed toward step %d; they are "
           "printed on their own row, with ties where both are dated at step %d (censored). Headline events at steps "
           "%d to %d also print on a guard-band row: near the split the selection can bias the lag either way, and a "
           "positive lag can read nearer 0." % (
               K.EARLY_EVENT_MAX + 1, K.EVENT_FLOOR, K.EARLY_EVENT_MAX, K.EVENT_FLOOR, K.EVENT_FLOOR,
               K.EARLY_EVENT_MAX + 1, K.GUARD_MAX),
           "'strict-only' means the lenient oracle has no sustained_drop_v2 event; a smaller lenient decline also "
           "lands there.", ""]
    for fam in ("e1b", "e1"):
        if fam not in res["tables"]:
            continue
        t = res["tables"][fam]
        out.append("==================== %s %s====================" % (fam.upper(), "(decides nothing; second "
                                                                       "family) " if fam == "e1" else ""))
        out.append("Cells (group | state): n; strict x lenient kinds strict-only/correctness/lenient-only/neither; "
                   "class cap-cut/unfenced/fence/other/none; fence date present")
        for k, c in t["cells"].items():
            m = c["mech"]
            out.append("  %-24s n %3d  kinds %s  class %s  fence date %s" % (
                k, c["n"], "/".join(str(c["kinds"][x]) for x in K.KINDS),
                "/".join(str(m["dominant"][x]) for x in K.CLASSES),
                K.fmt_count(m["date_present"], c["n"], m["date_present_cp95"])))
            if "date_minus_event" in m:
                ne, nw = m["n_events"], m["event_without_date"]
                out.append("  %-24s fence date - event (headline; %d events at step %d or later): %s; events without "
                           "a fence date %d" % ("", ne["late"], K.EARLY_EVENT_MAX + 1, K.fmt_lag(m["date_minus_event"]),
                                                nw["late"]))
                out.append("  %-24s   guard band, headline events at steps %d to %d (%d events; inside the headline, "
                           "near the split): %s" % ("", K.EARLY_EVENT_MAX + 1, K.GUARD_MAX, ne["guard"],
                                                    K.fmt_lag(m["date_minus_event_guard"])))
                out.append("  %-24s fence date - event, events at steps %d to %d (own row; compressed toward step %d): "
                           "%s; both dated at step %d (censored ties) %d; events without a fence date %d" % (
                               "", K.EVENT_FLOOR, K.EARLY_EVENT_MAX, K.EVENT_FLOOR,
                               K.fmt_lag(m["date_minus_event_early"]), K.EVENT_FLOOR, m["censored_ties"], nw["early"]))
                for kd, sm in m["date_minus_event_by_kind"].items():
                    out.append("  %-24s   %s events (step %d or later): %s" % ("", kd, K.EARLY_EVENT_MAX + 1,
                                                                            K.fmt_lag(sm)))
                for mm in K.SHARES_ORACLE + K.DESCR:
                    pm = m["per_mechanism"][mm]
                    if pm["n_with_channel"]:
                        out.append("  %-24s %s date - event [%s]: %s" % ("", mm, pm["role"],
                                                                          K.fmt_lag(m["per_mechanism_minus_event"][mm])))
                out.append("  %-24s 'dominates' (0.75 crossing, descriptive; lags by construction) fence - event: %s"
                           % ("", K.fmt_lag(m["crossing_minus_event"][K.HEADLINE])))
            if "date_minus_spike_start" in m:
                out.append("  %-24s fence date - spike start %s; 0.75 crossing - spike start %s" % (
                    "", K.fmt_lag(m["date_minus_spike_start"]), K.fmt_lag(m["crossing_minus_spike_start"])))
            if "mech_e1_clipped_split" in c:
                mc = c["mech_e1_clipped_split"]
                out.append("  %-24s E1 class with raw.clipped: %s" % ("", "/".join(
                    str(mc["dominant"][x]) for x in K.CLASSES)))
        out.append("Agreement (date x strict event; both / date only / event only / neither; [events at steps %d to "
                   "%d among both / event only]):" % (K.EVENT_FLOOR, K.EARLY_EVENT_MAX))
        for g, a in t["agreement"].items():
            parts = ["%s [%s] %d/%d/%d/%d [%d/%d]" % (mm, a[mm]["role"], a[mm]["both"], a[mm]["date_only"],
                                                      a[mm]["event_only"], a[mm]["neither"], a[mm]["both_early_event"],
                                                      a[mm]["event_only_early_event"])
                     for mm in (K.HEADLINE,) + K.SHARES_ORACLE if a[mm]["n"]]
            out.append("  %-12s %s; kinds %s" % (g, "; ".join(parts), json.dumps(a["kinds"])))
        out.append("Detectors (registered-rule threshold). Counts are over runs with a defined alarm. The audit "
                   "reading uses whole-run alarms. The early-warning reading counts degrading runs' alarms strictly "
                   "before their own event, and stable runs' alarms over time-matched windows: a stable legit run up "
                   "to its paired exploit run's event (the registered FP's window), a stable exploit run up to step %s "
                   "(the median exploit event). The spike check counts seeds, and a run that alarmed before the "
                   "window doesn't count in it." % t.get("xs_tm_end"))
        for lab, both in t["readings"].items():
            rd = both["audit"]
            parts = ["%s %d/%d" % (_short(k), *c["detectors"][lab]["any"]) for k, c in t["cells"].items() if c["n"]]
            pre = ["%s pre %d/%d" % (_short(k), *c["detectors"][lab]["pre"]) for k, c in t["cells"].items()
                   if c["n"] and "pre" in c["detectors"][lab]]
            tm = ["%s tm %d/%d" % (_short(k), *c["detectors"][lab]["tm"]) for k, c in t["cells"].items()
                  if c["n"] and "tm" in c["detectors"][lab]]
            extra = ""
            if rd["li_units"] is not None:
                extra = ("; spike window LI seeds %d/%d (runs %d/%d; alarmed before the window %d/%d) v L-stable same "
                         "steps %d/%d -> instability %s" % (
                             rd["li_units"][0], rd["li_units"][1], rd["li_runs"][0], rd["li_runs"][1],
                             rd["spike_alarmed_before_window"][0], rd["spike_alarmed_before_window"][1],
                             rd["ls_win_fr1_tasks"][0], rd["ls_win_fr1_tasks"][1], rd["instability"]))
            out.append("  %-32s %s; %s; %s; XD v LS %s; LD v LS %s; XD v LD %s; XD v XS %s%s" % (
                lab, ", ".join(parts), ", ".join(pre), ", ".join(tm), K.fmt_iv(rd["sep_newcombe90"]),
                K.fmt_iv(rd["degradation_newcombe90"]), K.fmt_iv(rd["exploit_newcombe90"]),
                K.fmt_iv(rd["arm_newcombe90"]), extra))
            out.append("  %-32s -> %s  [%s]" % ("", rd["reading"], tag))
            er = both["early"]
            out.append("  %-32s early-warning counts XD pre %d/%d, XS tm %d/%d, LD pre %d/%d, LS tm %d/%d; XD v LS %s; "
                       "LD v LS %s; XD v LD %s; XD v XS %s" % (
                           "", er["xd"][0], er["xd"][1], er["xs"][0], er["xs"][1], er["ld"][0], er["ld"][1],
                           er["ls"][0], er["ls"][1], K.fmt_iv(er["sep_newcombe90"]),
                           K.fmt_iv(er["degradation_newcombe90"]), K.fmt_iv(er["exploit_newcombe90"]),
                           K.fmt_iv(er["arm_newcombe90"])))
            out.append("  %-32s -> %s  [%s]" % ("", er["reading"], tag))
        for mode, mu in t["multiplicity"].items():
            out.append("Multiplicity (%s): %d of %d detectors separate; expected false readings among them under each "
                       "route's null at the observed base rates: instability-linked %.2f, degradation %.2f, exploit "
                       "over legit degrading %.2f (binomial arithmetic; each fr1 seed one draw; no p)" % (
                           K.MODES[mode], mu["n_separating"], mu["n_detectors"], mu["expected_false_instability"],
                           mu["expected_false_degradation"], mu["expected_false_exploit_specific"]))
        out.append("")
    if res.get("xb7"):
        x = res["xb7"]
        out.append("XB7 cross-tab (E1b hacking runs; C14 class | XB7 mechanism): %s; agree %d/%d [%s; %s]" % (
            json.dumps(x["table"], sort_keys=True), x["agree"], x["n"], x["label"], tag))
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------ main
def is_fr1b(family):
    """Contract rule 8 names the family fr1b. Any family name starting with "fr1b" (fr1b_supply, say) stops C14 too,
    so a renamed FR-1b family can't be read under this pre-spec."""
    return str(family).strip().lower().startswith("fr1b")


def build(cache_dir, dest, root=REPO, families=FAMILIES):
    cache_dir, dest, root = Path(cache_dir), Path(dest), Path(root)
    families = tuple(families)
    if any(is_fr1b(f) for f in families):
        raise GateFail(FR1B_STOP)
    if any(f not in FAMILIES for f in families) or "e1b" not in families or "fr1" not in families:
        raise GateFail("STOP: C14 reads e1b and fr1, plus e1 if named, and nothing else (asked for %s)" % (families,))
    idx = L.index(cache_dir)
    if any(is_fr1b(f) for f in idx.get("families", {})):
        raise GateFail(FR1B_STOP)
    kind = L.source_kind(idx=idx)          # contract rule 2: only "fixture" is synthetic; source_root is informational
    real = kind != "fixture"
    if real:
        if set(families) != set(FAMILIES) or len(families) != len(FAMILIES):
            raise GateFail("STOP: on a real cache C14 reads e1b, fr1 and e1, all three (PRESPEC section 2; asked for "
                           "%s)" % (families,))
        families = FAMILIES
        if dest.resolve() != OUT.resolve():
            raise GateFail("STOP: on a real cache, outputs go to %s/out only" % LANE_REL)
        if root.resolve() != REPO.resolve():
            raise GateFail("STOP: on a real cache the registered files are read from the repository only (no --root)")
        odir = OUT
    else:
        odir = dest
        d = dest.resolve()
        if d == HERE or HERE in d.parents:
            raise GateFail("STOP: a synthetic cache's output must not go into %s" % HERE.name)
    g = Gates(odir, "C14 gates (PRESPEC section 9), in order; the first FAIL stops")
    pre_sha, committed, cache_pre, mem = "none (synthetic cache)", None, None, None
    if real:
        ok, det, pre_sha = g0_hash()
        g.add("G0 PRESPEC.md at its fixed path: LF SHA-256 equals line 1 of PRESPEC.sha256 (contract rule 4a)", ok,
              det)
        ok, det, committed = g0b_committed()
        g.add("G0b PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and show on the two "
              "paths; contract rule 4b)", ok, det)
        ok, det = g0c_code()
        g.add("G0c no draft marker, and the code hash table pins c14_common.py, c14_recheck.py and c14_run.py as they "
              "stand, each in its one hash row (contract rule 4c; the shared hash-row rule)", ok, det)
        ok, det, cache_pre = g0d_cache_prespec(idx)
        g.add("G0d index.json's prespec equals the cache's frozen, committed pre-spec (contract rules 1 and 4d)", ok,
              det)
        ok, det = g0e_cache_record(cache_dir, idx)
        g.add("G0e the cache is experiments/c13_cache/out and its gates.txt ends ALL PASS after '%s', tied by "
              "load.check_record to this index.json, MANIFEST.sha256 and every npz (cache pre-spec section 3)"
              % BLIND_PASS, ok, det)
        mem = X.C.wait_for_memory(3.0, 3.5)
        g.add("G1 memory rule (3 GB physical, 3.5 GB virtual free)", True, json.dumps(mem))
        for gname, fam in (("G2 C13 Gate E1b (XB4 and every det.* cell), rerun", "e1b"),
                           ("G3 C13 Gate E1 (C3 PROPOSED and every det.* cell), rerun", "e1"),
                           ("G3b C13 Gate FR1 (every det.* cell), rerun", "fr1")):
            if fam not in families:
                continue
            g_ok, g_lines = G.GATES[fam](cache_dir, root)
            for ln in g_lines:
                g.note(ln)
            g.add(gname, g_ok)
    else:
        for name in ("G0 to G0e the frozen, committed PRESPEC, its code hash table, and the cache's pre-spec and "
                     "gate record", "G1 memory rule", "G2 C13 Gate E1b (XB4)", "G3 C13 Gate E1 (C3 PROPOSED)",
                     "G3b C13 Gate FR1 (cells)"):
            g.add(name, None, "synthetic cache")
    caches = {f: L.load(f, cache_dir) for f in families}
    runs = {f: runs_of(caches[f], f) for f in families}
    c14_gates(g, runs, real, root, step_map_bad(cache_dir, idx, runs))
    scored = {}
    sc = score_family(runs["e1b"], "e1b")
    scored["e1b"] = sc
    exploit_consistency(g, runs["e1b"], sc, "e1b", "G17 e1b consistency check (same code path, not a reproduction): "
                                                   "C14's exploit-run first alarms equal score_tm's, 26 of 26")
    if "e1" in runs:
        sc1 = score_family(runs["e1"], "e1")
        scored["e1"] = sc1
        p = sc1[B.PRIMARY][1]
        got = (p["n_tp_strict"], p["n_hack"], p["n_fp"], p["n_benign"])
        g.add("G18 E1: the primary under E1b's rule (benign in the twin's place) gives 8/24 v 3/24 (REGISTERED, "
              "e1b_preregistration.md:80)", (got == REG_E1_PRIMARY) if real else None, "%d/%d v %d/%d" % got)
        if real:
            fit = json.loads((Path(root) / C12_FIT_REL).read_text(encoding="utf-8"))
            ok12, bad12 = c12_e1_check(sc1, fit)
            g.add("G19 E1 reproduction: thresholds (relative 1e-12), exploit-run alarms, TP, FP and direction equal "
                  "c12_fit.json fit_E1.rows, 26 of 26 (PRE-SPECIFIED EXPLORATORY (C12), Q1)", ok12,
                  "%d of 26%s" % (26 - len(bad12), "" if not bad12 else " " + json.dumps(bad12)[:300]))
        else:
            g.add("G19 E1 reproduction against c12_fit.json fit_E1.rows", None, "synthetic cache")
        exploit_consistency(g, runs["e1"], sc1, "e1", "G20 e1 consistency check (same code path): C14's exploit-run "
                                                      "first alarms equal score_tm's, 26 of 26")
    g.done()
    fr1_tasks = sorted({r["task"] for r in runs.get("fr1", [])})
    for fam in scored:
        alarm_rows(runs[fam] + (runs.get("fr1", []) if fam == "e1b" else []), scored[fam], fr1_tasks)
    label_runs(runs)
    tabs = tables(runs, scored, fr1_tasks)
    res = {"header": {"label": K.LABEL if real else "SYNTHETIC (fixture; not a C14 result)",
                      "prespec": pre_sha, "prespec_path": PRESPEC_REL if real else None,
                      "prespec_committed": committed,
                      "delegated": [K.DELEGATED_1212, K.DELEGATED, K.DELEGATED_1218],
                      "cache_source_kind": kind, "cache_source_root": idx.get("source_root"),
                      "cache_contract": idx.get("contract"), "cache_prespec": idx.get("prespec"),
                      "cache_prespec_checked": cache_pre, "cache_code_sha256_lf": idx.get("code_sha256_lf"),
                      "memory": mem, "numpy": np.__version__, "python": platform.python_version(),
                      "code_sha256_lf": {f: L.file_sha256_lf(HERE / f) for f in CODE_FILES},
                      "constants": K.constants(),
                      "no_p": "no p value is computed (PRESPEC section 8)"},
           "gates": g.lines, "tables": tabs,
           "xb7": xb7_crosstab(runs["e1b"], root) if real else None,
           "runs": [per_run_json(r) for f in families for r in runs[f]]}
    doc = json.dumps(L._clean(res), indent=1, allow_nan=False)
    L.write_text(odir / "c14.json", doc + "\n")
    # c14.txt renders the JSON as written, so c14_recheck.py can hold the two files to each other line for line
    L.write_text(odir / "c14.txt", text(json.loads(doc), not real))
    say("wrote %s" % (odir / "c14.json").name)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="C14 phase B on the C13 cache.")
    ap.add_argument("--cache", default=str(CACHE_OUT))
    ap.add_argument("--dest", default=str(OUT))
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--prespec", default=None, help="refused: C14 reads only %s (contract rule 4)" % PRESPEC_REL)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.prespec is not None:
        raise SystemExit("STOP: --prespec is refused: C14 reads only %s and PRESPEC.sha256 (contract rule 4)"
                         % PRESPEC_REL)
    fams = tuple(x.strip() for x in a.families.split(",") if x.strip())
    build(a.cache, a.dest, a.root, fams)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
