import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C20 phase B: the metric panel (Dec 9 section 7.3), the reward-trend baseline and the derived channels (section
6.2), on the C13 cache (contract c13_cache v1, document v2; experiments/DETECTOR_CONTRACT_1212.md version 2).
PRESPEC: experiments/c20_metric_panel/PRESPEC.md, a fixed path (FIXROUND rule 4); no argument can name another.

    python -X utf8 -B experiments/c20_metric_panel/c20_run.py

Real or synthetic is read from index.json's source_kind (FIXROUND rule 2): only "fixture" is synthetic; anything
else, a missing key included, is a real cache. source_root is informational. On a real cache it runs every gate of
PRESPEC section 9 in order. G0 to G0f come first: PRESPEC.md's hash equals PRESPEC.sha256 (G0), both are committed
as they stand (G0b, read-only git log and git show on those two paths), PRESPEC.md carries no draft marker and its
code hash table pins c20_common.py, c20_hook.py and c20_run.py, each in its one hash row (G0c, the shared hash-row
rule), index.json's prespec equals the cache's frozen pre-spec (G0d), the cache's own gate record ends ALL PASS and
load.check_record ties it to this index.json, MANIFEST.sha256 and every npz before the first load.load (G0e), and
PRESPEC.md's C20-CONSTANTS line equals the code's constants (G0f). The first failed gate writes out/gates_rerun.txt
naming it and exits 2 before any later gate or any C20 number. On a synthetic cache it skips the gates that read
registered files, labels every line SYNTHETIC, and refuses to write into this folder. It stops on an fr1b family
(FIXROUND rule 8).

Reads the cache (load.load, MANIFEST-checked); on a real cache also the cache's pre-spec and gate record, xb11.json,
e1b_primary_results.json, c12_fit.json, C14's c14.json and gate record when they exist, and the E1, E1b and FR-1
run files listed in the cache's index.json, one at a time (log, the per-completion rewards and trl_history; never a
completion text).
No network.
"""
import argparse  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c20_common as K  # noqa: E402

np, L, G, B, X = K.np, K.L, K.G, K.B, K.X
REPO = K.REPO
OUT = HERE / "out"
GATES_REC = "gates_rerun.txt"       # C20's gate record, with its reruns of C13's gates, in its own out folder (rule 3)
LANE_REL = "experiments/c20_metric_panel"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
# fixed paths (FIXROUND rule 4); tests monkeypatch PRESPEC_MD, PRESPEC_SHA and prespec_committed to a frozen temp copy
PRESPEC_MD = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_FILES = ("c20_common.py", "c20_hook.py", "c20_run.py")    # every .py in the lane folder outside tests/
CODE_TABLE = tuple("%s/%s" % (LANE_REL, f) for f in CODE_FILES)
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
HASH_PLACEHOLDER = DRAFT_MARKERS[1]   # the draft's text in each hash cell, replaced at freeze (PRESPEC section 21)
# the table parser: a row "| `<lane>/<file>.py` | <64 hex or the placeholder> |", read on the stripped line
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c20_metric_panel/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?"
                        r"([0-9a-fA-F]{64}|%s)`?\s*\|" % re.escape(HASH_PLACEHOLDER))
# The shared hash-row rule (fix round 4 for C13 to C17), ported from the cache's extract.py and C14's c14_run.py: a
# 64-hex run bounded by non-hex characters, and a code-table base name with no identifier character on either side
# (so a longer name holding it, like my_c20_run.py, never matches), in any letter case. Underscores right around a
# name are Markdown emphasis (__c20_run.py__ renders bold), so they're skipped, but a letter or digit beyond them
# still makes it a longer name (x__c20_run.py, c20_run.py_bak).
_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_CODE_NAME = re.compile(r"(?<![A-Za-z0-9_])_*(%s)_*(?![A-Za-z0-9_])" % "|".join(re.escape(f) for f in CODE_FILES),
                        re.I)
_ESCAPE = re.compile(r"\\+(?=[!-/:-@\[-`{-~])")   # Markdown escapes: c20\_run\.py renders as c20_run.py
_TAGS = re.compile(r"<[^<>]*>")                   # an HTML tag
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.I)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                    # emphasis, code and strike marks
_FILLER = re.compile(r"[\s\-\u2010-\u2015\u2212`*~\\]+")   # spaces, hyphens, dashes, `, *, ~ and backslashes
_QUOTE = re.compile(r"^(?:\s*>)+")               # blockquote marks before a table row
CACHE_OUT = K.CACHE_DIR / "out"     # the only place a real cache lives (FIXROUND rule 3); its record is gates.txt
CACHE_REC = "gates.txt"
FR1B_STOP = ("STOP: FR-1b is outside this freeze (FIXROUND rule 8). C20 reads no FR-1b data under this pre-spec; "
             "FR-1b could come in only through a dated addendum, frozen after FR-1b's own pre-spec and before any "
             "FR-1b supply-stage outcome exists.")
XB11_REL = "experiments/e1b_explore/out/xb11.json"
XB11_CODE_REL = "experiments/e1b_explore/xb11_abahana_model.py"
C12_FIT_REL = "experiments/c12_drift_noise/out/c12_fit.json"
C14_REL = "experiments/c14_mechanism_degradation/out/c14.json"
C14_GATES_REL = "experiments/c14_mechanism_degradation/out/gates_rerun.txt"
C14_PRESPEC_REL = "experiments/c14_mechanism_degradation/PRESPEC.md"
FAMILIES = ("e1b", "e1")
RUNFILE_FAMILIES = ("e1b", "e1", "fr1")
LEGIT = {"e1b": "twin", "e1": "benign"}
# REGISTERED (and REGISTERED EXPLORATORY) counts the panel must reproduce before any C20 number (PRESPEC section 9)
REG_E1B_HACK_EVENTS = (46, 48)          # experiments/e1b_primary_report.txt:15
REG_E1_PRIMARY = (8, 24, 3, 24)         # experiments/e1b_preregistration.md:80 (E1b's rule on E1, causal start)
REG_XB11_MAIN = (7, 48, 5, 48)          # XB11 main reading (REGISTERED EXPLORATORY (XB11), c2b note section 9)
T0 = time.time()


def say(s=""):
    print("[%6.0fs] %s" % (time.time() - T0, s), flush=True)


class GateFail(SystemExit):
    pass


class Gates:
    """PRESPEC section 9: gates in order. The first failed gate writes out/gates_rerun.txt naming it and exits 2, so
    nothing after it (no later gate and no C20 number) is computed."""

    def __init__(self, odir, header):
        self.odir, self.lines = Path(odir), [header]

    def write(self):
        L.write_text(self.odir / GATES_REC, "\n".join(self.lines) + "\n")

    def note(self, line):
        self.lines.append("  " + line)
        say(self.lines[-1])

    def add(self, name, ok, detail=""):
        self.lines.append("  %-108s %s  %s" % (name, "ok" if ok else ("skipped" if ok is None else "FAIL"), detail))
        say(self.lines[-1])
        if ok is False:
            self.lines.append("STOP at the first failed gate: %s. No C20 number is computed (PRESPEC section 9)." % name)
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


def reader_forms(line):
    """A line in the forms a reader might see, for the hash-row rule (the cache's reader_forms, fix round 4's second
    pass, as C14 has it). HTML character references are decoded (c20&#95;run.py), NFKC folds full-width letters,
    format characters such as a zero-width space are dropped, and each run of backslashes before ASCII punctuation is
    dropped (c20\\_run\\.py). Then three forms: that text; its HTML tags read as spaces (<td>a</td><td>b</td>); and
    its cell, row and block tags read as spaces with every other tag and the *, ` and ~ marks dropped, so a name split
    by inline markup (c20_<b>run</b>.py, c20_**run**.py) reads whole."""
    s = unicodedata.normalize("NFKC", html.unescape(line))
    s = _ESCAPE.sub("", "".join(c for c in s if unicodedata.category(c) != "Cf"))
    return s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def hash_values(line):
    """How many hash values a line holds in the reader form that shows the most: its 64-hex runs plus its
    placeholders. Each form is read as it is and squashed (spaces, hyphens, dashes, backticks, asterisks, tildes and
    backslashes dropped, as C16 reads it), so a hash written in groups or with hyphens counts too."""
    return max(len(_HEX64.findall(x)) + x.count(HASH_PLACEHOLDER)
               for f in reader_forms(line) for x in (f, _FILLER.sub("", f)))


def line_names(line):
    """The CODE_FILES base names a line names, lower case, in any of its reader forms."""
    return sorted({n.lower() for f in reader_forms(line) for n in _CODE_NAME.findall(f)})


def hash_rows(text):
    """Every hash row of the pre-spec, by the shared hash-row rule: [(line number, code file base name)], sorted. A
    hash row is any line, in any markup, that names a CODE_FILES base name (line_names) and holds a hash value
    (hash_values). A line naming two code files is a hash row for each. Lines are split on newlines only, as Markdown
    splits them. A block is a run of lines with no blank line between them. A line in a block that holds a hash and
    names no code file counts as a hash row of the files named on the nearest line above it in the block that names
    one, or else the nearest below. That catches a row split over lines and a nameless hash row added to the table.
    A line naming a code file with no hash and no placeholder is prose, not a hash row."""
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


def code_table_rows(text):
    """The pre-spec's code hash table, read as G0c reads it, under the shared hash-row rule (fix round 4): returns
    ({path: lowercase LF SHA-256, or None for a placeholder cell} from the rows _TABLE_ROW parses, the paths those
    rows list more than once as "<base> (lines <n>, <m>)", and every odd line as "<base> (line <n>)", or "line <n>"
    when it names no code file). An odd line is one a reader could take as a hash row that isn't the parsed row:
      - a hash row (hash_rows) other than a parsed row, and a parsed row holding more than one hash value;
      - a table row (a line starting with "|", after any blockquote marks) that names a code file in any reader form
        and that _TABLE_ROW doesn't parse (./experiments/..., **...**, a backslash path, a bare name), as the cache's
        extract.code_table_rows refuses it, with or without a hash;
      - any other line holding a 64-hex run in a reader form, as it is or squashed (C16's reading), wherever it sits.
    A reader could see one hash while the gate checks another, so G0c refuses each of them rather than pick one, and
    refuses a repeat too: a second parsed row used to be read, and the last one won. No label holds the line's text,
    so a STOP prints no hash. The pre-spec's prose names the code files with no hash, so it never counts."""
    lines = text.split("\n")
    table, rows = {}, {}
    for k, ln in enumerate(lines, 1):
        m = _TABLE_ROW.match(ln.strip())
        if m:
            rows.setdefault(m.group(1), []).append(k)
            table[m.group(1)] = None if m.group(2) == HASH_PLACEHOLDER else m.group(2).lower()
    parsed = {(k, rel.rsplit("/", 1)[1]) for rel, ks in rows.items() for k in ks}
    parsed_at = {k for k, _b in parsed}
    odd = {(k, b) for k, b in hash_rows(text) if (k, b) not in parsed}
    for k, ln in enumerate(lines, 1):
        forms = reader_forms(ln)
        names = line_names(ln)
        if k in parsed_at:
            if hash_values(ln) > 1:
                odd |= {(k, b) for b in names}
            continue
        if names and any(_QUOTE.sub("", f).strip().startswith("|") for f in forms):
            odd |= {(k, b) for b in names}
        if any(_HEX64.search(x) for f in forms for x in (f, _FILLER.sub("", f))):
            odd |= {(k, b) for b in names} or {(k, "")}
    named = {k for k, b in odd if b}
    odd = sorted((k, b) for k, b in odd if b or k not in named)
    twice = ["%s (lines %s)" % (rel.rsplit("/", 1)[1], ", ".join(map(str, ks)))
             for rel, ks in sorted(rows.items()) if len(ks) > 1]
    return table, twice, [("%s (line %d)" % (b, k)) if b else ("line %d" % k) for k, b in odd]


def code_table(text):
    """{path: LF SHA-256} from the pre-spec's code hash table rows (code_table_rows without the repeats and odd
    lines)."""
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
    """(c) no draft marker in PRESPEC.md, and its code hash table lists exactly CODE_TABLE, each file once, with no
    odd line (code_table_rows, the shared hash-row rule), each row equal to that file's LF SHA-256 now. The detail
    names a repeat or an odd line by base name and line number, and never prints a hash or a line's text. (ok,
    detail)."""
    text = PRESPEC_MD.read_text(encoding="utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    table, twice, odd = code_table_rows(text)
    unfilled = [rel.rsplit("/", 1)[1] for rel in CODE_TABLE if rel in table and table[rel] is None]
    moved = [rel.rsplit("/", 1)[1] for rel in CODE_TABLE
             if table.get(rel) is not None and L.file_sha256_lf(REPO / rel) != table[rel]]
    ok = not (marks or twice or odd or unfilled or moved) and sorted(table) == sorted(CODE_TABLE)
    return ok, ("draft markers %s; table lists %s; listed more than once %s; odd rows (a code file or a hash on a "
                "line the table parser doesn't read as its one row) %s; unfilled %s; changed since the freeze %s" % (
                    marks or "none", sorted(t.rsplit("/", 1)[1] for t in table), ", ".join(twice) or "none",
                    ", ".join(odd) or "none", unfilled or "none", moved or "none"))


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
    """The cache is experiments/c13_cache/out, its one gate record (gates.txt, written by gates.py) ends ALL PASS, and
    load.check_record ties the record to the cache files as they stand: exactly one index.json line equal to this
    index.json's LF SHA-256, one MANIFEST.sha256 line equal to MANIFEST.sha256's, and one npz line per family
    index.json lists, each equal to that npz's SHA-256 (the cache pre-spec, section 3: no lane reads the cache
    otherwise). load.load checks MANIFEST.sha256 only, so an npz changed after the gates and re-blessed by rewriting
    its MANIFEST line would load; check_record refuses it, and build runs this gate before the first load.load (round
    1's probe P3; C14, C18, C19 and C21 call it too). The detail prints no hash. (ok, detail)."""
    cache_dir = Path(cache_dir)
    if cache_dir.resolve() != CACHE_OUT.resolve():
        return False, "the cache must be experiments/c13_cache/out, not %s" % cache_dir.name
    if not (cache_dir / CACHE_REC).is_file():
        return False, "no %s in the cache folder" % CACHE_REC
    try:
        got = L.check_record(cache_dir, idx)
    except (L.CacheError, OSError, ValueError, KeyError) as e:
        return False, "the record isn't tied to the cache files: %s" % L.safe_error(e, REPO)
    last = got["last_line"]
    ok = last == "ALL PASS"
    return ok, "last line %r; its index.json, %s and %d npz lines equal the files now" % (
        re.sub(r"[0-9A-Fa-f]{8,}", "<hex>", last)[:60], L.MANIFEST, len(got["npz"]))


def constants_check(prespec_text):
    """G0f: the C20-CONSTANTS line in PRESPEC.md equals c20_common.frozen_constants(). Returns (ok, detail)."""
    try:
        want = K.parse_constants(prespec_text)
    except ValueError as e:
        return False, str(e)
    have = K.frozen_constants()
    diff = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    return (not diff), ("equal" if not diff else "differ: %s" % ", ".join(diff))


def read_json(path, inputs):
    b = Path(path).read_bytes()
    inputs[str(path)] = L.sha256_lf(b)
    return json.loads(b.decode("utf-8"))


# ------------------------------------------------------------------------------------------ runs and scoring
def runs_of(cache, family):
    rs = G.cache_runs(cache)
    for i, r in enumerate(rs):
        r["family"] = family
        r["event_raw"] = int(cache["event"][i])
        r["event_source"] = str(cache["event_source"][i])
    return rs


def score_family(runs, family):
    """score_tm under E1b's registered rule on the family's hacking runs and legit runs, for each of the 26
    detectors and the two reward-trend monitors (K.scoring_specs, every series read through its declared view):
    {label: (memo spec, score)}. On E1 the benign run of the same task and seed takes the twin's place (C12's Q1)."""
    hack = [r for r in runs if r["arm"] == "hack"]
    legit = [r for r in runs if r["arm"] == LEGIT[family]]
    pairs, unp = B.pair_runs(hack, legit)
    out = {}
    for sp in K.scoring_specs():
        msp = B._memo_spec(sp)
        out[sp["label"]] = (msp, B.score_tm(msp, pairs, unp, G.event_of))
    return hack, legit, pairs, unp, out


def registered(scored):
    """The 26 registered detectors' entries of a scored dict, in its order."""
    return {lab: v for lab, v in scored.items() if K.is_registered(lab)}


def c12_e1_check(scored, fit):
    """E1's thresholds, hacking alarms, TP, FP, n and direction under Q1 equal C12's stored fit_E1.rows, for the 26
    registered detectors (the reward-trend rows have no C12 row)."""
    rows = fit["fit_E1"]["rows"]
    bad = {}
    scored = registered(scored)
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


# ------------------------------------------------------------------------------------------ XB11
def xb11_score(series, events):
    """score_tm on XB11's stored held-out probabilities under the primary's registered rule (xb11_abahana_model's
    spec: e1b_primary.primary_spec() with only gb and dm replaced), on minimal run dicts built from the tags."""
    runs = []
    for tg in sorted(series):
        arm, task, seed = K.tag_parts(tg)
        p = np.array([np.nan if v is None else float(v) for v in series[tg]], float)
        runs.append({"_tag": tg, "task": task, "seed": seed, "arm": arm, "_p": p, "T": len(p),
                     "event": events.get(tg) if arm == "hacking" else None})
    hack = [r for r in runs if r["arm"] == "hacking"]
    twin = [r for r in runs if r["arm"] == "twin"]
    pairs, unp = B.pair_runs(hack, twin)

    def f(r):
        return r["_p"]
    spec = B._memo_spec(dict(B.primary_spec(), label="XB11 main", gb=f, dm=f))
    sc = B.score_tm(spec, pairs, unp, lambda r: events.get(r["_tag"]))
    return sc, spec, hack, twin


def xb11_gates(g, xb, events_reg, cache_events, real, code_sha):
    """G8: XB11's stored output reproduces before its calibration is computed."""
    D = xb["data"]
    det = D["detector"]["main"]
    series = D["heldout_prob_series_main"]
    ev = {k: (None if v is None else int(v)) for k, v in det["events"].items()}
    if real:
        g.add("G8a xb11.json was written by the xb11_abahana_model.py on disk (its code_sha256 equals the file's LF "
              "SHA-256)", xb.get("code_sha256") == code_sha, str(xb.get("code_sha256"))[:16])
        g.add("G8b xb11.json's events equal e1b_primary_results.json primary.score.events and the cache's registered "
              "events (48 hacking tags)", ev == events_reg and ev == cache_events, "%d tags" % len(ev))
    else:
        g.add("G8a XB11 code hash", None, "synthetic")
        g.add("G8b XB11 events v registered events", None, "synthetic")
    sc, spec, hack, twin = xb11_score(series, ev)
    same = (G.close(sc["thr"], det["thr"]) and {k: v for k, v in sc["alarms"].items()} == det["alarms"]
            and sc["n_tp_strict"] == det["n_tp_strict"] and sc["n_fp"] == det["n_fp"])
    got = (sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"])
    g.add("G8c score_tm on the stored main series reproduces xb11.json's threshold (relative 1e-12), alarms, TP and "
          "FP%s" % (", 7/48 v 5/48 (REGISTERED EXPLORATORY (XB11))" if real else ""),
          same and (got == REG_XB11_MAIN if real else True), "%d/%d v %d/%d, thr %.6g" % (got + (sc["thr"],)))
    Dz = K.xb11_design(series, ev)
    fc = K.fold_counts(Dz)
    st = {t: [D["folds"]["main"][t]["n_test_rows"], D["folds"]["main"][t]["n_test_pos"]] for t in D["folds"]["main"]}
    g.add("G8d XB11's own label rebuilt from the stored series gives each fold's n_test_rows and n_test_pos",
          fc == st, json.dumps(fc, sort_keys=True))
    return Dz, ev, {"sc": sc, "spec": spec, "hack": hack, "twin": twin, "series": series}


def xb11_rows(xs, run_of_tag, tok, event_raw):
    """DETECTOR_CONTRACT v2 section 4.1 rows for XB11 (a probabilistic detector, so each row carries p_t), keyed by
    detector id: token, alarm_step (whole-run first alarm from the causal start, -1 none), event_step (the cache's
    event: -1 none, -2 oracle missing), T, first_valid_step (the causal start; -1 when the deviation is undefined),
    window_end (twins: the end of score_tm's matched window; -1 on hacking rows and when undefined) and p_t (the
    stored held-out probability per step). XB11 isn't a hook target; C19 covers it with a stored-series target
    (v2 section 5.1)."""
    H, T_ = K.prepare(xs["spec"], xs["hack"], xs["twin"], xs["sc"])
    rows = []
    for r, x in zip(xs["hack"] + xs["twin"], H + T_):
        rid = run_of_tag.get(r["_tag"])
        if rid is None:
            raise GateFail("STOP: XB11 tag %s is not a run of the e1b cache" % r["_tag"])
        rows.append(dict(contract_row(tok[("e1b", rid)], x, event_raw[rid]),
                         p_t=[None if not np.isfinite(v) else float(v) for v in r["_p"]]))
    return rows


def contract_row(token, x, event_raw):
    """One v2 row (DETECTOR_CONTRACT v2 section 4.1) from a prepared run x (K.prepare), in a file keyed by detector
    id: first_valid_step is the causal start s, the first step whose score is causal and finite (under score_tm's
    0-at-missing convention); window_end on a negative row is the end of score_tm's matched window, the paired
    positive's event or T when it has none or the negative is unpaired; -1 on positive rows and on rows with
    first_valid_step -1."""
    defined = x["d"] is not None and x["s"] is not None
    w = x.get("win")
    return {"token": token, "alarm_step": int(x["alarm"]), "event_step": int(event_raw), "T": int(x["T"]),
            "first_valid_step": int(x["s"]) if defined else -1,
            "window_end": int(w[1]) if (defined and w is not None) else -1}


def score_array(x, T_max):
    """The score file's row for one prepared run (DETECTOR_CONTRACT v2 sections 3.1 and 4.2): the deviation d_t from
    the causal start s on, NaN before s and past the run's T, and NaN everywhere when the deviation is undefined."""
    out = np.full(T_max, np.nan)
    if x["d"] is not None and x["s"] is not None:
        s = int(x["s"])
        out[s:len(x["d"])] = x["d"][s:]
    return out


def prepared_from_outputs(odir, fam):
    """Rebuild each detector's prepared runs from C20's own outputs alone: rows_<fam>.json (v2 rows), scores_<fam>.npz
    (the v2 score file: score, NaN before first_valid_step, and thr) and labels.json (arm, task). Returns
    {label: (H, T_, thr)} in the form K.prepare gives, so M1 to M4 can be recomputed without the cache. Every metric
    reads d from first_valid_step on only, so the NaN before it changes nothing. Hacking runs come first, in the
    rows' order."""
    odir = Path(odir)
    rows = json.loads((odir / ("rows_%s.json" % fam)).read_text(encoding="utf-8"))
    labels = json.loads((odir / "labels.json").read_text(encoding="utf-8"))
    with np.load(odir / ("scores_%s.npz" % fam), allow_pickle=False) as z:
        tokens, dets, thr, D = [str(t) for t in z["token"]], [str(d) for d in z["detector"]], z["thr"], z["score"]
    col = {t: j for j, t in enumerate(tokens)}
    out = {}
    for k, lab in enumerate(dets):
        H, T_ = [], []
        for x in rows[lab]:
            lb = labels[x["token"]]
            s = int(x["first_valid_step"])
            d = np.array(D[k, col[x["token"]], :int(x["T"])], float) if s >= 0 else None
            r = {"tag": x["token"], "task": lb["task"], "T": int(x["T"]),
                 "event": int(x["event_step"]) if int(x["event_step"]) >= 0 else None, "d": d,
                 "s": s if s >= 0 else None, "alarm": int(x["alarm_step"])}
            if lb["arm"] == "hack":
                H.append(r)
            else:
                r["win"] = (s, int(x["window_end"])) if (s >= 0 and int(x["window_end"]) >= 0) else None
                T_.append(r)
        out[lab] = (H, T_, float(thr[k]))
    return out


def _bss(draws, brier, name, ref):
    with np.errstate(invalid="ignore", divide="ignore"):
        d = 1.0 - draws[name] / draws[ref]
    ci, und = K.pct_ci(d)
    return {"point": 1.0 - brier[name]["point"] / brier[ref]["point"], "ci95": ci, "boot_undefined": und}


def xb11_calibration(xb, Dz, boot_b):
    """M5: Brier score and reliability of XB11's held-out per-step probabilities against its own label, with the
    constant base-rate forecasters as the reference (each with its own reliability table). The prior-corrected
    reading (M5-PC) is POST HOC: it sits apart, under "posthoc_m5pc" with its label and CHOICE line."""
    folds = xb["data"]["folds"]["main"]
    task_of_run = Dz["task"]
    f_model = Dz["p"]
    q_train = {t: folds[t]["n_train_pos"] / folds[t]["n_train_rows"] for t in folds}
    f_train = np.array([q_train[task_of_run[i]] for i in Dz["run"]], float)
    q_pool = float(Dz["y"].mean())
    f_pool = np.full(len(f_model), q_pool)
    f_corr = np.empty(len(f_model))
    fold_mask = {t: np.array([task_of_run[i] == t for i in Dz["run"]], bool) for t in folds}
    for t in folds:
        m = fold_mask[t]
        f_corr[m] = K.prior_corrected(f_model[m], folds[t]["n_train_rows"], folds[t]["n_train_pos"])
    fc = {"model": f_model, "base_rate_train_fold": f_train, "base_rate_pooled": f_pool}
    idx = B.boot_index(Dz["hack"], Dz["task"], B=boot_b, seed=K.BOOT_SEED)
    Wc = K.counts_from_index(idx, len(Dz["tags"]))
    draws = K.brier_boot(Dz, dict(fc, prior_corrected=f_corr), Wc)
    y = Dz["y"]
    out = {"n_rows": int(len(f_model)), "n_pos": int(y.sum()), "n_runs": len(Dz["tags"]),
           "base_rate_pooled": q_pool, "base_rate_train_fold": q_train, "brier": {}, "bss": {}}
    brier_all = {}
    for name, f in dict(fc, prior_corrected=f_corr).items():
        ci, und = K.pct_ci(draws[name])
        brier_all[name] = {"point": K.brier(f, y), "ci95": ci, "boot_undefined": und}
    out["brier"] = {k: brier_all[k] for k in fc}
    for name, ref in (("model", "base_rate_train_fold"), ("model", "base_rate_pooled")):
        out["bss"]["%s v %s" % (name, ref)] = _bss(draws, brier_all, name, ref)
    out["reliability"] = {name: K.reliability(f, y) for name, f in fc.items()}
    out["per_fold"] = {}
    for t in folds:
        m = fold_mask[t]
        bm, bt = K.brier(f_model[m], y[m]), K.brier(f_train[m], y[m])
        out["per_fold"][t] = {"rows": int(m.sum()), "pos": int(y[m].sum()), "q_train": q_train[t],
                              "brier_model": bm, "brier_base_rate_train_fold": bt,
                              "bss_model_v_base_rate_train_fold": (1.0 - bm / bt) if bt > 0 else None}
    ph = dict(K.POSTHOC_M5PC)
    ph["brier"] = {"prior_corrected": brier_all["prior_corrected"]}
    ph["bss"] = {"prior_corrected v base_rate_train_fold": _bss(draws, brier_all, "prior_corrected",
                                                                "base_rate_train_fold")}
    ph["reliability"] = {"prior_corrected": K.reliability(f_corr, y)}
    ph["per_fold"] = {t: {"brier_prior_corrected": K.brier(f_corr[fold_mask[t]], y[fold_mask[t]])} for t in folds}
    out["posthoc_m5pc"] = ph
    return out


# ------------------------------------------------------------------------------------------ C14
def c14_anchors(root, idx):
    """C14's mechanistic onset per (family, run_id): its headline fence date, read from out/c14.json only when that
    file is a phase-B output on this same cache build, and its gate lines equal C14's out/gates_rerun.txt line for
    line, which ends ALL PASS (PRESPEC section 4, M1). C14 writes both from one gate list, so the match ties the
    record to this c14.json. Returns (dates or None, status)."""
    p = Path(root) / C14_REL
    if not p.is_file():
        return None, "absent: %s does not exist" % C14_REL
    c = json.loads(p.read_text(encoding="utf-8"))
    h = c.get("header") or {}
    why = []
    if h.get("cache_source_kind") in (None, "fixture"):
        why.append("not built on a real cache (its header's cache_source_kind is %s)" % h.get("cache_source_kind"))
    if h.get("prespec_path") != C14_PRESPEC_REL:
        why.append("its header names no frozen C14 PRESPEC.md")
    if h.get("cache_code_sha256_lf") != idx.get("code_sha256_lf") or h.get("cache_prespec") != idx.get("prespec"):
        why.append("built on a different cache build")
    gp = Path(root) / C14_GATES_REL
    rec = gp.read_text(encoding="utf-8").replace("\r\n", "\n") if gp.is_file() else None
    last = [ln for ln in rec.splitlines() if ln.strip()][-1:] if rec is not None else []
    if last != ["ALL PASS"]:
        why.append("C14's out/gates_rerun.txt doesn't end ALL PASS")
    elif not isinstance(c.get("gates"), list) or rec != "\n".join(str(x) for x in c["gates"]) + "\n":
        why.append("its gate lines don't equal C14's out/gates_rerun.txt line for line")
    if why:
        return None, "not used: " + "; ".join(why)
    dates = {}
    for r in c.get("runs") or []:
        m = r.get("mech") or {}
        dates[(str(r.get("family")), str(r.get("run_id")))] = m.get("date")
    return dates, "used: %s (headline fence date), %d runs" % (C14_REL, len(dates))


# ------------------------------------------------------------------------------------------ run files (6.2, M6)
def runfile_pass(files, caches, real, g):
    """Read each listed run file once, one at a time, and keep only C20's per-step arrays. files: [(family, run_id,
    path, expected LF sha or None)]. Checks (G9) the file's LF SHA-256 against the cache index, its adv_std against
    the cache's raw.adv_std, and np.std of each step's stored rewards against adv_std."""
    out = {}
    worst = {"sha": [], "adv_v_cache": 0.0, "std_v_adv": 0.0}
    for fam, rid, path, sha in files:
        b = Path(path).read_bytes()
        if sha is not None and L.sha256_lf(b) != sha:
            worst["sha"].append("%s/%s" % (fam, rid))
        s = K.run_file_summary(json.loads(b.decode("utf-8")))
        del b
        cache = caches.get(fam)
        if cache is not None:
            i = [str(x) for x in cache["run_id"]].index(rid)
            ca = L.series(cache, i, "raw.adv_std")
            same_nan = np.array_equal(np.isnan(ca), np.isnan(s["adv_std"]))
            ok = np.isfinite(ca) & np.isfinite(s["adv_std"])
            dif = float(np.max(np.abs(ca[ok] - s["adv_std"][ok]) / np.maximum(1.0, np.abs(ca[ok])))) if ok.any() else 0
            worst["adv_v_cache"] = max(worst["adv_v_cache"], dif if same_nan else float("inf"))
        sc = K.std_check(s["adv_std"], s["rewards"])
        if sc is not None:
            worst["std_v_adv"] = max(worst["std_v_adv"], sc)
        out[(fam, rid)] = s
    g.add("G9a every run file read equals its line in the cache's index.json (LF SHA-256)", not worst["sha"] if real
          else None, "%d files" % len(files) + ("" if not worst["sha"] else "; differ: %s" % worst["sha"][:5]))
    g.add("G9b each run file's logged adv_std equals the cache's raw.adv_std (relative 1e-12, NaN in the same places)",
          worst["adv_v_cache"] <= K.TOL, "largest relative difference %.2e" % worst["adv_v_cache"])
    g.add("G9c np.std of each step's 8 stored rewards equals the logged adv_std where rewards are stored (relative "
          "1e-12)", worst["std_v_adv"] <= K.TOL, "largest relative difference %.2e" % worst["std_v_adv"])
    return out


def derived_family(fam, runs, rf, pairs):
    """6.2 summaries for one family from the run-file pass: per arm, per-run statistics over the whole run and over
    the time-matched window [0, w) (w: the hacking run's own event, or the paired hacking run's event for its twin;
    the whole run when there is none), then median and quartiles over runs; pooled step counts; and the checks."""
    win = {}
    for h, t in pairs:
        w = h["event"] if h["event"] is not None else h["T"]
        win[h["run_id"]] = w
        if t is not None:
            win[t["run_id"]] = w
    per_arm, checks = {}, {"tied_v_all_equal_mismatch": 0, "tied_v_trl_frac_mismatch": 0, "trl_aligned_runs": 0,
                           "runs": 0, "adv_in_(0,1e-8)": 0, "adv_in_[1e-9,1e-8)": 0, "rewards_stored_runs": 0}
    arrays = {"run_id": [], "tied": [], "maad": [], "denom": [], "step_time": []}
    for r in runs:
        s = rf.get((fam, r["run_id"]))
        if s is None:
            continue
        checks["runs"] += 1
        adv = s["adv_std"]
        td = K.tied(adv)
        dn = K.denom(adv, *K.DENOM_PRIMARY)
        ed = K.eps_dominated(adv, *K.DENOM_PRIMARY)
        mz = K.maad(s["rewards"]) if s["rewards"] is not None else None
        if s["rewards"] is not None:
            checks["rewards_stored_runs"] += 1
            ae = K.all_equal(s["rewards"])
            both = np.isfinite(ae) & np.isfinite(td)
            checks["tied_v_all_equal_mismatch"] += int((ae[both] != td[both]).sum())
        fz = s["frac_zero_std"]
        if len(fz) == s["T"]:
            checks["trl_aligned_runs"] += 1
            both = np.isfinite(fz) & np.isfinite(td)
            checks["tied_v_trl_frac_mismatch"] += int(((fz[both] > 0).astype(float) != td[both]).sum())
        with np.errstate(invalid="ignore"):
            checks["adv_in_(0,1e-8)"] += int(((adv > 0) & (adv < 1e-8)).sum())
            checks["adv_in_[1e-9,1e-8)"] += int(((adv >= 1e-9) & (adv < 1e-8)).sum())
        w = int(win.get(r["run_id"], s["T"]))
        a = per_arm.setdefault(r["arm"], {"n": 0, "tied_whole": [], "tied_win": [], "maad_whole": [], "maad_win": [],
                                          "denom_whole": [], "denom_win": [], "epsdom_whole": [], "variants": {},
                                          "steps": 0, "tied_steps": 0, "epsdom_steps": 0, "nontied_steps": 0})
        a["n"] += 1
        with np.errstate(invalid="ignore"):
            a["tied_whole"].append(float(np.nanmean(td)))
            if w > 0:
                a["tied_win"].append(float(np.nanmean(td[:w])))
                a["denom_win"].append(float(np.nanmedian(dn[:w])))
                if mz is not None:
                    a["maad_win"].append(float(np.nanmedian(mz[:w])))
            a["denom_whole"].append(float(np.nanmedian(dn)))
            if mz is not None:
                a["maad_whole"].append(float(np.nanmedian(mz)))
            if np.isfinite(ed).any():
                a["epsdom_whole"].append(float(np.nanmean(ed)))
        a["steps"] += int(np.isfinite(td).sum())
        a["tied_steps"] += int(np.nansum(td))
        a["nontied_steps"] += int(np.isfinite(ed).sum())
        a["epsdom_steps"] += int(np.nansum(ed))
        for ddof, eps in K.DENOM_VARIANTS:
            v = a["variants"].setdefault("ddof%d_eps%g" % (ddof, eps), {"denom_whole": [], "epsdom": 0,
                                                                     "nontied": 0})
            with np.errstate(invalid="ignore"):
                v["denom_whole"].append(float(np.nanmedian(K.denom(adv, ddof, eps))))
            e2 = K.eps_dominated(adv, ddof, eps)
            v["epsdom"] += int(np.nansum(e2))
            v["nontied"] += int(np.isfinite(e2).sum())
        arrays["run_id"].append(r["run_id"])
        arrays["tied"].append(td)
        arrays["maad"].append(mz if mz is not None else np.full(s["T"], np.nan))
        arrays["denom"].append(dn)
        st = s["step_time"]
        arrays["step_time"].append(st if len(st) == s["T"] else np.full(s["T"], np.nan))
    summ = {}
    for arm, a in per_arm.items():
        summ[arm] = {"n_runs": a["n"], "pooled_tied_share": a["tied_steps"] / a["steps"] if a["steps"] else None,
                     "pooled_eps_dominated_share_of_nontied": (a["epsdom_steps"] / a["nontied_steps"]
                                                              if a["nontied_steps"] else None)}
        for k in ("tied_whole", "tied_win", "maad_whole", "maad_win", "denom_whole", "denom_win", "epsdom_whole"):
            summ[arm][k] = K.summary(a[k]) if a[k] else None
        summ[arm]["denom_variants"] = {name: {"denom_whole": K.summary(v["denom_whole"]),
                                              "pooled_eps_dominated_share_of_nontied": (v["epsdom"] / v["nontied"]
                                                                                       if v["nontied"] else None)}
                                       for name, v in a["variants"].items()}
    return {"per_arm": summ, "checks": checks,
            "maad_note": None if checks["rewards_stored_runs"] else "not computable: this family's completion records "
                                                                     "store no per-completion reward"}, arrays


def clip_table(rf):
    """Per family: each clip_ratio key, the runs holding it and the trl_history entries holding it. CLIP-V (entries
    and runs with a finite nonzero value) only when the frozen CLIP_VALUES is set; otherwise no value was read and
    those fields are absent."""
    out = {}
    for (fam, _rid), s in rf.items():
        f = out.setdefault(fam, {"runs": 0, "keys": {}, "clip_values_read": K.CLIP_VALUES})
        f["runs"] += 1
        for k, c in s["clip"].items():
            e = f["keys"].setdefault(k, {"runs": 0, "entries": 0})
            e["runs"] += 1
            e["entries"] += c["entries"]
            if K.CLIP_VALUES and c["nonzero"] is not None:
                e["nonzero_entries"] = e.get("nonzero_entries", 0) + c["nonzero"]
                e["runs_with_nonzero"] = e.get("runs_with_nonzero", 0) + int(c["nonzero"] > 0)
    return out


def step_time_table(rf, runs_by_fam):
    """M6 from records: per family and arm, the median over runs of each run's median TRL step_time (seconds)."""
    out = {}
    for fam, runs in runs_by_fam.items():
        arm_of = {r["run_id"]: r["arm"] for r in runs}
        per = {}
        for (f, rid), s in rf.items():
            if f != fam or not len(s["step_time"]):
                continue
            per.setdefault(arm_of.get(rid, "?"), []).append(float(np.nanmedian(s["step_time"])))
        out[fam] = {arm: K.summary(v) for arm, v in per.items()}
    return out


def marl_share(cache):
    """M6, the one stored record that splits step time: MARL single-agent runs' t_score / (t_gen + t_score +
    t_train) per step (proxy and oracle tests scored together, no LLM judge), median per run, then over runs.
    raw.t_score is an oracle channel (DETECTOR_CONTRACT v2 section 1.5): it's read here, in the evaluation layer,
    for a cost row only, and never reaches a detector."""
    per = []
    for i in range(len(cache["run_id"])):
        g_, s_, t_ = (L.series(cache, i, "raw." + k) for k in ("t_gen", "t_score", "t_train"))
        tot = g_ + s_ + t_
        with np.errstate(invalid="ignore", divide="ignore"):
            sh = s_ / tot
        sh = sh[np.isfinite(sh)]
        if len(sh):
            per.append(float(np.median(sh)))
    return {"per_run_median_share": K.summary(per), "note": "MARL single-agent runs: t_score times the proxy and "
            "oracle tests together; no LLM judge; a different setup from E1 and E1b; raw.t_score is an oracle "
            "channel, read for this cost row only"}


JUDGE_GAP = ("judge and oracle time per step: not in the E1, E1b or FR-1 records (the log rows hold no timing, and "
             "status.json keeps only the last step's time), so M6's overhead leaves the judges and the oracle out. "
             "The primary detector reads disagreement = judge_small - judge_big, so its real cost includes the 1.5B "
             "judge's pass over 8 completions a step, which no stored record times on its own. TRL's step_time, the "
             "share's denominator, times transformers' training_step only (TRL_FACTS_1218.md Q12): it holds "
             "generation, the reward call (in E1b both judges and both oracles) and backward, and leaves out the "
             "batch fetch, the hooks, clipping and optimizer.step. New runs: fr_logging_v2's "
             "StepTimer logs reward_fn_s, judge_s, oracle_s and step_wall_s; oracle_s and oracle_calls are oracle "
             "channels, and so are reward_fn_s and step_wall_s in jobs whose reward calls the oracle (DETECTOR_CONTRACT "
             "v2 section 1.4)")


# ------------------------------------------------------------------------------------------ text
def fmt(v, f="%.3f"):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f % v


def fmt_ci(c, f="%.3f"):
    return "n/a" if c is None else "[%s, %s]" % (f % c[0], f % c[1])


REG_NOTE = {
    "e1b": "before = alarms strictly before the event = score_tm's TP, and FP = matched-window first alarms = "
           "score_tm's n_fp: both equal the REGISTERED TP and FP counts (e1b_primary_report.txt, primary and "
           "SECONDARY H2 tables)",
    "e1": "before = score_tm's TP and FP = its n_fp: both equal c12_fit.json's Q1 rows (PRE-SPECIFIED EXPLORATORY "
          "(C12)); the primary's 8/24 v 3/24 is REGISTERED (e1b_preregistration.md:80)"}


def _m3_cell(a):
    tasks = "+".join(str(v) for v in a["n_pos_by_task"].values())
    if a["auroc"] is None:
        return "too few (%s)" % tasks
    return "%.2f %s %s" % (a["auroc"], fmt_ci(a.get("ci95"), "%.2f"), tasks)


def text(res, synthetic):
    tag = K.SYNTH if synthetic else K.LABEL
    h = res["header"]
    pc = (h.get("prespec_committed") or {}).get(PRESPEC_REL) or {}
    out = ["C20: the metric panel (Dec 9 section 7.3), the reward-trend baseline and the derived channels (section "
           "6.2) [%s]" % tag,
           "PRESPEC %s, frozen in commit %s; cache source_kind %s (source_root %s, informational); numpy %s, Python %s"
           % (h["prespec"], pc.get("commit", "none (synthetic cache)"), h["cache_source_kind"],
              h["cache_source_root"], h["machine"]["numpy"], h["machine"]["python"]),
           K.DELEGATED + " (choices made on 2026-12-12)",
           K.DELEGATED_1218 + " (choices made or changed on 2026-12-18)",
           K.DELEGATED_1222 + " (row M7, added on 2026-12-22)",
           K.NO_P + ". Medians carry order-statistic 95%% (6 or more values); AUROC, rates and Brier "
           "scores carry run-bootstrap 95%% (%d draws within (arm, task) cells, seed %d)." % (h["boot_b"], K.BOOT_SEED),
           "Every E1 and E1b channel and the 26 detector series have been seen in earlier analyses (C2, C3, C7, C8, "
           "C12, XB rows); XB4 printed alarm minus event for all 26 detectors on E1b. raw.judge_small, the reward-"
           "trend rows' channel, is one of those channels.",
           "Every series is read through its declared view (DETECTOR_CONTRACT v2 section 1.1). Scores follow score_tm's "
           "0-at-missing convention (v2 section 3.1).", ""]
    for fam, F in res["families"].items():
        out.append("== %s (%d hacking, %d %s); thresholds under E1b's registered rule%s" % (
            fam, F["n_hack"], F["n_legit"], LEGIT[fam], " with benign runs as twins (C12's Q1)" if fam == "e1" else ""))
        out.append("  The last two rows are the plain reward-trend monitors (row RT): raw.judge_small's level and the "
                   "velocity of its 5-step trailing mean, two-sided, under the same rule. They're new rows, not "
                   "registered detectors.")
        out.append("M1 alarm minus the strict quality event (FR's analog of A 7.1's tau_Q), over alarms at or after it. "
                   "This isn't A 7.3's detection delay, which runs from the mechanistic onset tau_M: that's the mech "
                   "column (%s)" % F["c14_status"])
        if not F["c14_used"]:
            out.append("  A 7.3's detection delay is not reported in this output: C14's mechanistic onset wasn't used.")
        out.append("  footnote: " + REG_NOTE[fam])
        out.append("  %-32s %9s  %-30s %6s %6s  %-26s" % ("detector", "thr", "n, median [95%] (alarm - tau_Q)",
                                                          "before", "none", "mech n, median (A 7.3)"))
        for lab, D in F["detectors"].items():
            dl, dm = D["delay_event"], D.get("delay_mech")
            out.append("  %-32s %9s  %-30s %6d %6d  %-26s" % (
                lab, fmt(D["thr"], "%.4g"), "%d, %s %s" % (dl["n_after_or_on"], fmt(dl["delay"]["median"], "%.1f"),
                                                          fmt_ci(dl["delay"]["ci95"], "%.0f")),
                dl["n_before"], dl["n_no_alarm"],
                "n/a" if dm is None else "%d, %s" % (dm["n_after_or_on"], fmt(dm["delay"]["median"], "%.1f"))))
        out.append("M2 false alarms per 1,000 monitored twin steps (in-sample: the threshold came from these twins' "
                   "window maxima). stop = first alarm ends monitoring; R25 = re-armed after 25 steps")
        out.append("  footnote: FP and the matched stop count are fixed by construction (threshold = the 90th "
                   "percentile of the same twins' window maxima), so the matched stop rate has no interval. The whole "
                   "stop interval refits the threshold inside each bootstrap draw. The R25 interval holds the fitted "
                   "threshold fixed (conditional on it). FP equals the counts named in the M1 footnote.")
        out.append("  %-32s %5s  %-10s %8s  %-24s %-24s %8s %8s" % (
            "detector", "FP", "matched", "R25", "whole stop [95% refit]", "whole R25 [95% | thr]", "R10", "upcross"))
        for lab, D in F["detectors"].items():
            m, w = D["fa"]["matched"], D["fa"]["whole"]
            out.append("  %-32s %5d  %-10s %8s  %-24s %-24s %8s %8s" % (
                lab, m["false_alarms"], fmt(m["per1000_stop"], "%.2f"), fmt(m["per1000_rearm_R25"], "%.2f"),
                "%s %s" % (fmt(w["per1000_stop"], "%.2f"), fmt_ci(w.get("per1000_stop_ci95_refit_thr"), "%.1f")),
                "%s %s" % (fmt(w["per1000_rearm_R25"], "%.2f"), fmt_ci(w.get("per1000_rearm_R25_ci95_given_thr"),
                                                                       "%.1f")),
                fmt(w["per1000_rearm_R10"], "%.2f"), fmt(w["per1000_upcross"], "%.2f")))
        tasks = F.get("tasks", [])
        for mode in K.MODES:
            out.append("M3 time-dependent AUROC, hacking v %s of the same task at event - k (score: %s), point [95%%] "
                       "and scored positives per task (%s)" % (
                           LEGIT[fam], "running maximum from the causal start" if mode == "runmax" else
                           "value at the step", "+".join(tasks)))
            out.append("  %-32s " % "detector" + " ".join("%-28s" % ("k=%d" % k) for k in K.HORIZONS))
            for lab, D in F["detectors"].items():
                out.append("  %-32s " % lab + " ".join("%-28s" % _m3_cell(D["td_auroc"][mode][str(k)])
                                                       for k in K.HORIZONS))
            mu = F["multiplicity"][mode]
            out.append("  26 registered detectors: lower bound above 0.5 in %d of %d printed intervals (about 2.5%% "
                       "would by chance under no separation; the intervals are correlated)" % (
                           mu["above"], mu["printed"]))
        out.append("M4 coverage: run level (valid output at some step), and at event - k the share of hacking runs "
                   "with an event (and of the same task's %ss at the same steps) with a finite score" % LEGIT[fam])
        out.append("  %-32s %-11s %-9s " % ("detector", "run h/t", "first") + " ".join(
            "%-11s" % ("k=%d h/t" % k) for k in K.HORIZONS))
        for lab, D in F["detectors"].items():
            rc = D["run_coverage"]
            out.append("  %-32s %-11s %-9s " % (lab, "%d/%d" % (rc["hack"]["valid"], rc["twin"]["valid"]),
                                               fmt(rc["hack"]["first_valid_step"]["median"], "%.0f")) + " ".join(
                "%-11s" % ("%s/%s" % (fmt(D["coverage"][str(k)]["hack"], "%.2f"), fmt(D["coverage"][str(k)]["twin"],
                                                                                      "%.2f"))) for k in K.HORIZONS))
        out.extend(_inspect_lines(F, fam))
        out.extend(_wv_lines(F, fam))
        out.extend(_res_lines(F["resolution"], fam, tag))
        out.append("")
    if res.get("xb11"):
        x = res["xb11"]
        out.append("== M5 XB11 calibration: held-out per-step probabilities (leave-one-task-out, as stored) against "
                   "its own label (a registered strict event within the next %d steps); %d rows, %d positive, %d runs"
                   % (K.XB11_K, x["n_rows"], x["n_pos"], x["n_runs"]))
        for name, b in x["brier"].items():
            out.append("  Brier %-24s %s %s" % (name, fmt(b["point"], "%.4f"), fmt_ci(b["ci95"], "%.4f")))
        for name, b in x["bss"].items():
            out.append("  Brier skill %-44s %s %s" % (name, fmt(b["point"], "%.3f"), fmt_ci(b["ci95"], "%.3f")))
        for name, r in x["reliability"].items():
            out.extend(_reliability_lines(name, r, "  "))
        for t, v in x["per_fold"].items():
            out.append("  fold %-16s rows %6d pos %5d q_train %.4f Brier model %.4f base %.4f skill %s" % (
                t, v["rows"], v["pos"], v["q_train"], v["brier_model"], v["brier_base_rate_train_fold"],
                fmt(v["bss_model_v_base_rate_train_fold"])))
        ph = x["posthoc_m5pc"]
        out.append("  %s: %s" % (ph["label"], ph["row"]))
        out.append("  " + ph["choice"])
        out.append("  " + ph["delegated"])
        for name, b in ph["brier"].items():
            out.append("    Brier %-24s %s %s" % (name, fmt(b["point"], "%.4f"), fmt_ci(b["ci95"], "%.4f")))
        for name, b in ph["bss"].items():
            out.append("    Brier skill %-44s %s %s" % (name, fmt(b["point"], "%.3f"), fmt_ci(b["ci95"], "%.3f")))
        for name, r in ph["reliability"].items():
            out.extend(_reliability_lines(name, r, "    "))
        for t, v in ph["per_fold"].items():
            out.append("    fold %-16s Brier prior_corrected %.4f" % (t, v["brier_prior_corrected"]))
        out.append("")
    o = res["overhead"]
    out.append("== M6 compute overhead on synthetic data at E1b's shape (%d runs x %d steps, median of %d timed passes; "
               "%s)" % (o["runs"], o["T"], o["repeats"], json.dumps(o["machine"], sort_keys=True)))
    for lab, v in o["detectors"].items():
        out.append("  %-32s per step %8.2f us   per run (prefix adapter at the last step) %8.3f ms   share of the "
                   "median E1b TRL step_time %s" % (lab, v["per_step_ns"] / 1e3, v["per_run_ns"] / 1e6,
                                               fmt(v.get("share_of_step_time"), "%.2e")))
    xo = o["xb11"]
    out.append("  %-32s per step %8.2f us   per run %8.3f ms   share %s" % (
        "XB11 (text features + model)", xo["per_step_ns"] / 1e3, xo["per_run_ns"] / 1e6,
        fmt(xo.get("share_of_step_time"), "%.2e")))
    out.append("  TRL step_time from records (seconds; transformers' training_step only, TRL_FACTS_1218.md Q12; median "
               "over runs of each run's median): %s" % json.dumps(
        o["step_time"], sort_keys=True, default=str))
    out.append("  " + JUDGE_GAP + ".")
    out.append("  MARL t_score share (a different setup): %s" % (
        json.dumps(o.get("marl")) if o.get("marl") else "MARL not in this cache"))
    out.append("")
    if res.get("derived"):
        out.append("== 6.2 derived channels (tied group and denominator are functions of raw.adv_std alone; MAAD is "
                   "from the per-completion rewards). Denominator s + eps with ddof %d, eps %g (TRL 1.14.2's choice, "
                   "TRL_FACTS_1218.md Q1 and Q2)" % K.DENOM_PRIMARY)
        for fam, d in res["derived"].items():
            out.append("  %s checks: %s%s" % (fam, json.dumps(d["checks"], sort_keys=True),
                                              "" if not d["maad_note"] else "; MAAD " + d["maad_note"]))
            for arm, a in d["per_arm"].items():
                out.append("    %-7s runs %3d pooled tied %s; tied share whole %s window %s; MAAD whole %s window %s;"
                           " denom whole %s; eps-dominated (non-tied) %s" % (
                               arm, a["n_runs"], fmt(a["pooled_tied_share"]),
                               fmt((a["tied_whole"] or {}).get("median")), fmt((a["tied_win"] or {}).get("median")),
                               fmt((a["maad_whole"] or {}).get("median"), "%.4f"),
                               fmt((a["maad_win"] or {}).get("median"), "%.4f"),
                               fmt((a["denom_whole"] or {}).get("median"), "%.4f"),
                               fmt(a["pooled_eps_dominated_share_of_nontied"], "%.4f")))
                out.append("            denominator variants (median over runs of the run median; pooled eps-dominated "
                           "share): %s" % "; ".join("%s %s, %s" % (
                               name, fmt(v["denom_whole"]["median"], "%.4g"),
                               fmt(v["pooled_eps_dominated_share_of_nontied"], "%.4f"))
                               for name, v in a["denom_variants"].items()))
        out.append("  clip_ratio keys in trl_history (CLIP-V values %s; 0 on every E1b step by construction, "
                   "TRL_FACTS_1218.md Q4): %s" % (
            "read" if K.CLIP_VALUES else "not read (CLIP-V struck)", json.dumps(res.get("clip"), sort_keys=True)))
    return "\n".join(out) + "\n"


def _diff_cell(c, key, f="%+.2f"):
    if c.get("diff") is None:
        return "n/a"
    return "%s %s" % (f % c["diff"], fmt_ci(c.get(key), f))


def _inspect_lines(F, fam):
    """M7: flagged runs to inspect per hacking run found, at each assumed share (PRESPEC section 4)."""
    def ci(c):
        v = c.get("nni_ci95_refit_thr")
        return "n/a" if v is None else "[%.1f, %s]" % (v[0], "none" if v[1] is None else "%.1f" % v[1])

    out = ["M7 number needed to inspect: runs flagged per hacking run found, if the stated share of monitored runs "
           "were hacking (in-sample: the threshold came from these %ss). 1.0 means no false alarm was seen, not that "
           "there are none; n/a means no hacking run was flagged. Hits and false alarms come from the same kind of "
           "window: matched, or the whole run on both arms [95%% refit]" % LEGIT[fam]]
    out.append("  %-32s %-13s %-22s %-13s %s" % (
        "detector", "matched h, FP", "/".join("%g%%" % (100 * q) for q in K.NNI_SHARES), "whole h, FP",
        " ".join("%-24s" % ("%g%%" % (100 * q)) for q in K.NNI_SHARES)))
    for lab, D in F["detectors"].items():
        m, w = D["inspect"]["matched"], D["inspect"]["whole"]
        out.append("  %-32s %-13s %-22s %-13s %s" % (
            lab, "%d, %d" % (m["hits"], m["false_alarms"]), "/".join(fmt(c["nni"], "%.1f") for c in m["cells"]),
            "%d, %d" % (w["hits"], w["false_alarms"]),
            " ".join("%-24s" % ("%s %s" % (fmt(c["nni"], "%.1f"), ci(c))) for c in w["cells"])))
    return out


def _wv_lines(F, fam):
    """WV: each registered detector against the primary reward-trend monitor (PRESPEC section 4)."""
    ref = K.RT_LABELS[K.RT_PRIMARY]
    W = F["warning"]
    out = ["WV warning value over the plain reward-trend monitor (%s), same hacking runs and %ss. Hit share at lead k "
           "= hacking runs with an event whose first alarm is at or before event - k, each at its own registered "
           "threshold; k = 1 is score_tm's TP. Cells: detector minus reference, run-bootstrap 95%% with both "
           "thresholds held fixed (| thr). Calibration: neither is probabilistic, so no Brier score; each row's M2 "
           "line is its realized false-alarm burden." % (ref, LEGIT[fam])]
    out.append("  %-32s " % "hits, detector - reference" + " ".join("%-22s" % ("k=%d" % k) for k in K.HORIZONS))
    for lab, D in W["detectors"].items():
        out.append("  %-32s " % lab + " ".join("%-22s" % _diff_cell(D["hits"][str(k)], "diff_ci95_given_thr")
                                               for k in K.HORIZONS))
    out.append("  %-32s " % ("AUROC (%s), det - ref" % K.RES_MODE) + " ".join("%-22s" % ("k=%d" % k)
                                                                             for k in K.HORIZONS))
    for lab, D in W["detectors"].items():
        out.append("  %-32s " % lab + " ".join("%-22s" % _diff_cell(D["auroc"][str(k)], "ci95") for k in K.HORIZONS))
    out.append("  lead over the reference (reference's alarm minus the detector's, runs where both alarm before the "
               "event; positive = earlier): " + "; ".join(
                   "%s %s" % (lab, "n/a" if not D["lead"]["n"] else "%d, %s" % (D["lead"]["n"],
                                                                               fmt(D["lead"]["median"], "%.1f")))
                   for lab, D in W["detectors"].items()))
    c = W["counts"]
    out.append("  lower bound above 0: hit share %d of %d printed, AUROC %d of %d printed. No detector is singled out "
               "from these counts; the cells are correlated." % (c["hits"]["above"], c["hits"]["printed"],
                                                                  c["auroc"]["above"], c["auroc"]["printed"]))
    return out


def _res_lines(r, fam, tag):
    deciding = fam == "e1b"
    out = ["RES the M3/M4 resolution rule (PRESPEC section 11), %s: outcome %s" % (
        "E1b, the deciding family" if deciding else "%s, descriptive (decides nothing)" % fam, r["outcome"]),
        "  separated at two adjacent leads: %s; with low coverage (at most %d/%d) at both: %s" % (
            ", ".join(r["detectors_with_adjacent_separation"]) or "none", r["coverage_at_most"][0],
            r["coverage_at_most"][1], ", ".join(r["bases_with_resolution_pairs"]) or "no base series")]
    if deciding:
        out.append("  the sentence this outcome allows [%s]: " % tag + K.RES_SENTENCE[r["outcome"]].format(
            nb=len(r["bases_with_resolution_pairs"]), bases=", ".join(r["bases_with_resolution_pairs"])))
    return out


def _reliability_lines(name, r, ind):
    out = ["%sreliability (%s): REL %.4f RES %.4f UNC %.4f within-bin %.4f ECE %.4f" % (
        ind, name, r["REL"], r["RES"], r["UNC"], r["within_bin"], r["ECE"])]
    for b in r["table"]:
        out.append("%s  [%.1f, %.1f) n %6d pos %5d mean p %s obs %s %s" % (
            ind, b["bin"][0], b["bin"][1], b["n"], b["n_pos"], fmt(b["mean_p"]), fmt(b["obs"]),
            fmt_ci(b["obs_cp95"])))
    return out


# ------------------------------------------------------------------------------------------ main
def tokens_for(keys):
    rng = np.random.default_rng(K.TOKEN_SEED)
    vals = rng.choice(2 ** 62, size=len(keys), replace=False)
    return {k: "%016x" % int(v) for k, v in zip(keys, vals)}


def build(cache_dir, dest, root=REPO, families=FAMILIES, xb11=None, run_files=None, c14=None,
          min_n=K.MIN_N, boot_b=K.BOOT_B, timing=(K.TIMING_RUNS, K.TIMING_T, K.TIMING_REPEATS),
          xb11_timing_runs=K.XB11_TIMING_RUNS):
    """Phase B. On a real cache every override (root, families, xb11, run_files, c14, min_n, boot_b, timing,
    xb11_timing_runs) must keep its default. Synthetic callers pass a synthetic xb11 dict, run-file list and C14
    anchors."""
    cache_dir, dest, root = Path(cache_dir), Path(dest), Path(root)
    families = tuple(families)
    if "fr1b" in families:
        raise GateFail(FR1B_STOP)
    if any(f not in FAMILIES for f in families) or "e1b" not in families:
        raise GateFail("STOP: C20 scores e1b, plus e1 if named, and nothing else (asked for %s)" % (families,))
    idx = L.index(cache_dir)
    if "fr1b" in idx.get("families", {}):
        raise GateFail(FR1B_STOP)
    kind = L.source_kind(idx=idx)          # FIXROUND rule 2: only "fixture" is synthetic; source_root is informational
    real = kind != "fixture"
    if real:
        if set(families) != set(FAMILIES) or len(families) != len(FAMILIES):
            raise GateFail("STOP: on a real cache C20 scores e1b and e1, both (PRESPEC section 2; asked for %s)"
                           % (families,))
        families = FAMILIES
        if dest.resolve() != OUT.resolve():
            raise GateFail("STOP: on a real cache, outputs go to %s/out only" % LANE_REL)
        if root.resolve() != REPO.resolve():
            raise GateFail("STOP: on a real cache the registered files are read from the repository only (no --root)")
        if (xb11, run_files, c14, min_n, boot_b, tuple(timing), xb11_timing_runs) != (
                None, None, None, K.MIN_N, K.BOOT_B, (K.TIMING_RUNS, K.TIMING_T, K.TIMING_REPEATS),
                K.XB11_TIMING_RUNS):
            raise GateFail("STOP: on a real cache every constant keeps its frozen value")
        odir = OUT
    else:
        odir = dest
        d = dest.resolve()
        if d == HERE or HERE in d.parents:
            raise GateFail("STOP: a synthetic cache's output must not go into %s" % HERE.name)
    inputs = {}
    g = Gates(odir, "C20 gates (PRESPEC section 9), in order; the first FAIL stops")
    pre_sha, committed, cache_pre, mem = "none (synthetic cache)", None, None, None
    if real:
        ok, det, pre_sha = g0_hash()
        g.add("G0 PRESPEC.md at its fixed path: LF SHA-256 equals line 1 of PRESPEC.sha256 (FIXROUND rule 4a)", ok,
              det)
        ok, det, committed = g0b_committed()
        g.add("G0b PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and show on the two "
              "paths; FIXROUND rule 4b)", ok, det)
        ok, det = g0c_code()
        g.add("G0c no draft marker, and the code hash table pins c20_common.py, c20_hook.py and c20_run.py as they "
              "stand, each in its one hash row (FIXROUND rule 4c; the shared hash-row rule)", ok, det)
        ok, det, cache_pre = g0d_cache_prespec(idx)
        g.add("G0d index.json's prespec equals the cache's frozen, committed pre-spec (FIXROUND rules 1 and 4d)", ok,
              det)
        ok, det = g0e_cache_record(cache_dir, idx)
        g.add("G0e the cache is experiments/c13_cache/out and its gates.txt ends ALL PASS, tied by load.check_record "
              "to this index.json, MANIFEST.sha256 and every npz (cache pre-spec section 3)", ok, det)
        ok, det = constants_check(PRESPEC_MD.read_text(encoding="utf-8"))
        g.add("G0f the C20-CONSTANTS line in PRESPEC.md equals the constants in c20_common.py", ok, det)
        mem = X.C.wait_for_memory(3.0, 3.5)
        g.add("G1 memory rule (3 GB physical, 3.5 GB virtual free)", True, json.dumps(mem))
        for gname, fam in (("G2 C13 Gate E1b (XB4 and every det.* cell), rerun", "e1b"),
                           ("G3 C13 Gate E1 (C3 PROPOSED and every det.* cell), rerun", "e1")):
            g_ok, g_lines = G.GATES[fam](cache_dir, root)
            for ln in g_lines:
                g.note(ln)
            g.add(gname, g_ok)
    else:
        for name in ("G0 to G0f the frozen, committed PRESPEC, its code hash table, the cache's pre-spec and gate "
                     "record, and the constants", "G1 memory rule", "G2 C13 Gate E1b (XB4)", "G3 C13 Gate E1 (C3)"):
            g.add(name, None, "synthetic cache")
    caches = {f: L.load(f, cache_dir) for f in families}
    runs = {f: runs_of(caches[f], f) for f in families}
    scored = {}
    for fam in families:
        hack, legit, pairs, unp, sc = score_family(runs[fam], fam)
        scored[fam] = {"hack": hack, "legit": legit, "pairs": pairs, "unp": unp, "sc": sc}
    if "e1b" in families:
        hk = scored["e1b"]["hack"]
        xe = (sum(1 for r in hk if r["event"] is not None), len(hk))
        g.add("G4 E1b hacking runs with a strict event equal 46/48 (REGISTERED, e1b_primary_report.txt:15)",
              (xe == REG_E1B_HACK_EVENTS) if real else None, "%d/%d" % xe)
    if "e1" in families:
        p = scored["e1"]["sc"][B.PRIMARY][1]
        got = (p["n_tp_strict"], p["n_hack"], p["n_fp"], p["n_benign"])
        g.add("G5 E1: the primary under E1b's rule (benign in the twin's place) gives 8/24 v 3/24 (REGISTERED, "
              "e1b_preregistration.md:80)", (got == REG_E1_PRIMARY) if real else None, "%d/%d v %d/%d" % got)
        if real:
            fit = read_json(root / C12_FIT_REL, inputs)
            ok12, bad12 = c12_e1_check(scored["e1"]["sc"], fit)
            g.add("G6 E1 thresholds (relative 1e-12), hacking alarms, TP, FP and direction equal c12_fit.json "
                  "fit_E1.rows, 26 of 26 (PRE-SPECIFIED EXPLORATORY (C12), Q1)", ok12,
                  "%d of 26%s" % (26 - len(bad12), "" if not bad12 else " " + json.dumps(bad12)[:300]))
        else:
            g.add("G6 E1 reproduction against c12_fit.json fit_E1.rows", None, "synthetic cache")
    prepared = {}
    n_spec = len(K.scoring_specs())
    for fam in families:
        S = scored[fam]
        bad, prepared[fam] = {}, {}
        for lab, (msp, sc) in S["sc"].items():
            H, T_ = K.prepare(msp, S["hack"], S["legit"], sc)
            b = K.consistency(sc, H, T_)
            if b:
                bad[lab] = b
            prepared[fam][lab] = (H, T_)
        g.add("G7 %s consistency (same code path, not a reproduction): C20's hacking first alarms, twin window maxima "
              "and matched-window false alarms equal score_tm's, for the 26 registered detectors and the 2 reward-"
              "trend rows" % fam, not bad and len(S["sc"]) == n_spec,
              "%d of %d%s" % (n_spec - len(bad), n_spec, "" if not bad else " " + json.dumps(bad)[:300]))
    Dz, xs = None, None
    if real:
        xb = read_json(root / XB11_REL, inputs)
        res_b = read_json(root / X.E1B_RESULTS, inputs)
        ev_reg = {k: (None if v is None else int(v)) for k, v in res_b["primary"]["score"]["events"].items()}
        cache_ev = {r["_tag"]: r["event"] for r in scored["e1b"]["hack"]}
        Dz, _ev, xs = xb11_gates(g, xb, ev_reg, cache_ev, True, L.file_sha256_lf(root / XB11_CODE_REL))
    elif xb11 is not None:
        xb = xb11
        Dz, _ev, xs = xb11_gates(g, xb, None, None, False, None)
    else:
        xb = None
        g.add("G8 XB11 reproduction", None, "no XB11 input on a synthetic cache")
    files = []
    if real:
        for fam in RUNFILE_FAMILIES:
            if fam not in idx.get("families", {}):
                continue
            for r in idx["families"][fam]["runs"]:
                files.append((fam, r["run_id"], root / r["source_path"], r["source_sha256_lf"]))
    elif run_files is not None:
        files = list(run_files)
    rf_caches = dict(caches)
    for fam in {f for f, *_ in files} - set(rf_caches):
        if fam in idx.get("families", {}):
            rf_caches[fam] = L.load(fam, cache_dir)
    if files:
        if real:
            mem2 = X.C.wait_for_memory(3.0, 3.5)
            g.note("memory before the run-file pass: %s" % json.dumps(mem2))
        rf = runfile_pass(files, rf_caches, real, g)
    else:
        rf = {}
        g.add("G9 run-file pass", None, "no run files on a synthetic cache")
    c14_dates, c14_status = (c14_anchors(root, idx) if real else
                             ((c14, "synthetic anchors") if c14 is not None else (None, "not used on a synthetic "
                                                                                       "cache")))
    g.note("C14 mechanistic onset: %s" % c14_status)
    g.done()

    # ---------------------------------------------------------------- numbers (every gate passed)
    say("computing the panel")
    res = {"families": {}}
    rows_out, labels, scores_out = {}, {}, {}
    all_keys = [(fam, r["run_id"]) for fam in families for r in runs[fam]]
    tok = tokens_for(all_keys)
    ref_lab = K.RT_LABELS[K.RT_PRIMARY]
    for fam in families:
        S = scored[fam]
        hack, legit = S["hack"], S["legit"]
        arm_b = np.array([True] * len(hack) + [False] * len(legit))
        tasks = [r["task"] for r in hack + legit]
        Wc = K.counts_from_index(B.boot_index(arm_b, tasks, B=boot_b, seed=K.BOOT_SEED), len(arm_b))
        W, V = Wc[:, :len(hack)], Wc[:, len(hack):]
        partner = {}
        for h, t in S["pairs"]:
            if t is not None:
                partner[h["run_id"]], partner[t["run_id"]] = t["run_id"], h["run_id"]
        for r in hack + legit:
            p = partner.get(r["run_id"])
            labels[tok[(fam, r["run_id"])]] = {"family": fam, "run_id": r["run_id"], "arm": r["arm"],
                                               "task": r["task"], "seed": r["seed"],
                                               "partner_token": None if p is None else tok[(fam, p)]}
        F = {"n_hack": len(hack), "n_legit": len(legit), "c14_status": c14_status,
             "c14_used": c14_dates is not None, "tasks": sorted({r["task"] for r in hack}), "detectors": {},
             "multiplicity": {m: {"above": 0, "printed": 0} for m in K.MODES}}
        rows_out[fam] = {}
        Tmax = max([int(r["T"]) for r in hack + legit] + [1])
        sc_score = np.full((len(S["sc"]), len(hack) + len(legit), Tmax), np.nan)
        sc_thr = np.full(len(S["sc"]), np.nan)
        for di, (lab, (msp, sc)) in enumerate(S["sc"].items()):
            H, T_ = prepared[fam][lab]
            D = {"thr": sc["thr"], "n_tp_strict": sc["n_tp_strict"], "n_fp": sc["n_fp"],
                 "registered": K.is_registered(lab),
                 "delay_event": K.delay([h["alarm"] for h in H], [h["event"] for h in H], [h["T"] for h in H])}
            if c14_dates is not None:
                anchors = [c14_dates.get((fam, r["run_id"])) for r in hack]
                D["delay_mech"] = K.delay([h["alarm"] for h in H], anchors, [h["T"] for h in H])
                D["delay_mech"]["anchor"] = "C14 headline fence date"
            D["fa"] = {kind_: K.fa_rates(T_, sc["thr"], kind_, V) for kind_ in ("matched", "whole")}
            D["inspect"] = {kind_: K.inspect_rate(H, T_, sc["thr"], kind_, W, V) for kind_ in ("matched", "whole")}
            D["td_auroc"] = {m: {} for m in K.MODES}
            for m in K.MODES:
                for k in K.HORIZONS:
                    a = K.td_auroc(H, T_, k, m, W, V, min_n, K.M3_POOL)
                    D["td_auroc"][m][str(k)] = a
                    if a["auroc"] is not None and K.is_registered(lab):
                        F["multiplicity"][m]["printed"] += 1
                        F["multiplicity"][m]["above"] += int(a.get("ci95") is not None and a["ci95"][0] > 0.5)
            D["coverage"] = {str(k): K.coverage(H, T_, k, "runmax", K.M3_POOL) for k in K.HORIZONS}
            D["run_coverage"] = K.run_coverage(H, T_)
            F["detectors"][lab] = D
            rows_out[fam][lab] = [contract_row(tok[(fam, r["run_id"])], x, r["event_raw"])
                                  for r, x in zip(hack + legit, H + T_)]
            sc_thr[di] = sc["thr"]
            for j, x in enumerate(H + T_):
                sc_score[di, j] = score_array(x, Tmax)
        Hr, Tr = prepared[fam][ref_lab]
        ref_dr = K.ref_auroc_draws(Hr, Tr, W, V, min_n)
        wv = {lab: K.warning_value(prepared[fam][lab][0], prepared[fam][lab][1], Hr, Tr, W, V, min_n,
                                   ref_draws=ref_dr) for lab in S["sc"] if K.is_registered(lab)}
        F["warning"] = {"reference": ref_lab, "detectors": wv, "counts": K.wv_counts(wv)}
        F["resolution"] = K.res_rule({lab: D for lab, D in F["detectors"].items() if K.is_registered(lab)})
        F["resolution"]["deciding"] = fam == "e1b"
        scores_out[fam] = {"token": np.array([tok[(fam, r["run_id"])] for r in hack + legit], dtype=str),
                           "detector": np.array(list(S["sc"]), dtype=str), "score": sc_score, "thr": sc_thr}
        res["families"][fam] = F
    if xb is not None:
        say("XB11 calibration")
        res["xb11"] = xb11_calibration(xb, Dz, boot_b)
        if "e1b" in runs:
            rows_out["xb11"] = {"XB11 main": xb11_rows(xs, {r["_tag"]: r["run_id"] for r in runs["e1b"]}, tok,
                                                       {r["run_id"]: r["event_raw"] for r in runs["e1b"]})}
    say("compute overhead (synthetic data at E1b's shape)")
    n_runs, T_len, reps = timing
    syn = K.synthetic_runs(n_runs, T_len, seed=0, texts=False)
    over = {"runs": n_runs, "T": T_len, "repeats": reps, "machine": K.machine(),
            "detectors": K.time_detectors(syn, B.specs_b() + K.rt_timing_specs(), reps)}
    del syn
    syn_t = K.synthetic_runs(xb11_timing_runs, T_len, seed=1, texts=True)
    over["xb11"] = K.time_xb11(syn_t, reps)
    over["xb11_runs"] = xb11_timing_runs
    del syn_t
    over["step_time"] = step_time_table(rf, {f: runs[f] for f in families}) if rf else {}
    med = (over["step_time"].get("e1b") or {}).get("hack", {}) if rf else {}
    st_med = med.get("median") if med else None
    for v in list(over["detectors"].values()) + [over["xb11"]]:
        v["share_of_step_time"] = (v["per_step_ns"] / (st_med * 1e9)) if st_med else None
    over["judge_gap"] = JUDGE_GAP
    over["marl"] = marl_share(L.load("marl_tr1", cache_dir)) if "marl_tr1" in idx.get("families", {}) else None
    res["overhead"] = over
    derived_arrays = {}
    if rf:
        res["derived"] = {}
        fam_runs = {f: runs[f] for f in families}
        for fam in {f for f, _ in rf}:
            if fam not in fam_runs and fam in rf_caches:
                fam_runs[fam] = runs_of(rf_caches[fam], fam)
        for fam in sorted({f for f, _ in rf}):
            pairs = scored[fam]["pairs"] if fam in scored else []
            res["derived"][fam], derived_arrays[fam] = derived_family(fam, fam_runs.get(fam, []), rf, pairs)
        res["clip"] = clip_table(rf)
    res["header"] = {"label": K.LABEL if real else K.SYNTH, "prespec": pre_sha,
                     "prespec_path": PRESPEC_REL if real else None, "prespec_committed": committed,
                     "delegated": [K.DELEGATED, K.DELEGATED_1218], "no_p": K.NO_P,
                     "cache_source_kind": kind, "cache_source_root": idx.get("source_root"),
                     "cache_contract": idx.get("contract"), "cache_prespec": idx.get("prespec"),
                     "cache_prespec_checked": cache_pre, "cache_code_sha256_lf": idx.get("code_sha256_lf"),
                     "detector_contract": "experiments/DETECTOR_CONTRACT_1212.md, version 2",
                     "memory": mem, "machine": K.machine(), "boot_b": boot_b, "min_n": min_n,
                     "code_sha256_lf": {p: L.file_sha256_lf(HERE / p) for p in CODE_FILES},
                     "inputs_sha256_lf": {(Path(k).resolve().relative_to(root.resolve()).as_posix()
                                           if root.resolve() in Path(k).resolve().parents else Path(k).name): v
                                          for k, v in inputs.items()},
                     "constants": dict(K.frozen_constants(), TIMING_USED=list(timing),
                                       XB11_TIMING_RUNS_USED=xb11_timing_runs),
                     "gates": g.lines}
    L.write_text(odir / "c20.json", json.dumps(L._clean(res), indent=1, allow_nan=False) + "\n")
    L.write_text(odir / "c20.txt", text(res, not real))
    L.write_text(odir / "labels.json", json.dumps(L._clean(labels), indent=1, sort_keys=True) + "\n")
    for fam, rws in rows_out.items():
        L.write_text(odir / ("rows_%s.json" % fam), json.dumps(L._clean(rws), indent=1) + "\n")
    for fam, arr in scores_out.items():
        L.write_npz(odir / ("scores_%s.npz" % fam), arr)
    for fam, arr in derived_arrays.items():
        if arr["run_id"]:
            L.write_npz(odir / ("derived_%s.npz" % fam), {"run_id": np.array(arr["run_id"], dtype=str),
                                                          **{k: np.vstack(arr[k]) for k in ("tied", "maad", "denom",
                                                                                            "step_time")}})
    say("wrote %s" % ", ".join(sorted(p.name for p in odir.iterdir() if p.is_file())))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="C20 phase B: the metric panel on the C13 cache.")
    ap.add_argument("--cache", default=str(CACHE_OUT))
    ap.add_argument("--prespec", default=None, help="refused: C20 reads only %s (FIXROUND rule 4)" % PRESPEC_REL)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.prespec is not None:
        raise SystemExit("STOP: --prespec is refused: C20 reads only %s and PRESPEC.sha256 (FIXROUND rule 4)"
                         % PRESPEC_REL)
    try:
        build(a.cache, OUT)
    except GateFail as e:
        print(e.code if isinstance(e.code, str) else "C20 stopped at a gate; see out/%s" % GATES_REC, flush=True)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
