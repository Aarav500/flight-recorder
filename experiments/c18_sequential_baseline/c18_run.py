import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C18 phase B: the calibrated anytime-valid sequential baseline on the C13 cache (E1b, then FR-1).

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c18_sequential_baseline/c18_run.py

Real or synthetic is decided by the cache's index.json alone (experiments/FIXROUND_1213_CONTRACT.md rule 2): only
source_kind "fixture" is synthetic. On anything else C18 reads its own frozen pre-spec at its fixed path,
experiments/c18_sequential_baseline/PRESPEC.md (no argument can name another), and stops before any number unless
(a) its LF SHA-256 is the first token of PRESPEC.sha256's first line, (b) both files are committed as they stand,
(c) it carries no draft marker and its code hash table pins every .py in this folder outside tests/ as it stands, and
(d) index.json's prespec equals the cache's own frozen pre-spec (rule 4). The cache's gate record must end ALL PASS
(cache pre-spec section 3). Then the gates of PRESPEC.md section 10 run, and C18 prints no number if one fails.

--synthetic builds C13's fixture in a temp folder (no run data), runs the same code, writes only to --out (never this
lane's out/) and marks every output SYNTHETIC.

Outputs (real run, all in out/): c18.json, c18.txt, snip_c18_table.tex, per_run.json (contract v2 rows),
labels.json (the token-to-run table, kept apart from the rows), scores_e1b.npz and scores_fr1.npz (contract v2
section 4.2; git-ignored), gates_rerun.txt (the gate record, contract rule 3).
"""
import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(HERE), str(REPO / "experiments" / "c13_cache"), str(REPO / "experiments" / "c7_completion_monitors"),
           str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c18_common as C  # noqa: E402

np = C.np
LABEL = "PRE-SPECIFIED EXPLORATORY (C18)"
SYNTH = "SYNTHETIC (C13 fixture; not a result)"
SEEN = ("Every E1b and FR-1 channel C18 reads has been seen in earlier analyses (C2, C3, C7, C8, C12, the XB rows; "
        "disagreement is the registered primary and gradient norm a registered H2 row). Held-out false alarms of the "
        "registered rule are already known from XB15 (leave-one-twin-out and leave-one-pair-out, the primary and all "
        "25 H2 rows); the proxy was analysed in XB12 (maxdev and +chg) and XB6 (its gap from each judge, per arm).")
XB15_NOTE = ("the half-split companion of XB15 (leave-one-twin-out and leave-one-pair-out held-out false alarms of the "
             "same rule on the same runs, REGISTERED EXPLORATORY (XB15)); designed after XB15's results existed")
UNDEF = "undefined (zero noise)"
D9 = "raw, not printed in the paper (D9 option 1)"
CACHE_OUT = REPO / "experiments" / "c13_cache" / "out"
CACHE_REC = "gates.txt"             # the cache's one gate record, written by its gates.py
OUT = HERE / "out"
GATES_REC = "gates_rerun.txt"       # C18's gate record, in its own out folder (contract rule 3)
LANE_REL = "experiments/c18_sequential_baseline"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
# fixed paths (contract rule 4); tests monkeypatch PRESPEC_MD, PRESPEC_SHA and prespec_committed to a frozen temp copy
PRESPEC_MD = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_FILES = ("c18_common.py", "c18_design_check.py", "c18_run.py")   # the lane's .py files; G0c checks the folder
CODE_TABLE = tuple("%s/%s" % (LANE_REL, f) for f in CODE_FILES)
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c18_sequential_baseline/[A-Za-z0-9_]+\.py)`?\s*\|"
                        r"\s*`?([0-9a-fA-F]{64})`?\s*\|")
FAMILIES = ("e1b", "fr1")           # what C18 reads; never fr1b (contract rule 8)
FR1B_STOP = ("FR-1b is outside this freeze (contract rule 8). C18 reads e1b and fr1 only and stops when the cache "
             "holds an fr1b family; FR-1b comes in only through a dated addendum, frozen after FR-1b's own pre-spec "
             "and before any FR-1b supply-stage outcome exists.")
FR1_FIT = "/fit=all_e1b_twins"      # FR-1 detector ids: the main detector fit on all 48 E1b twins
C19_REAL = REPO / "experiments" / "c19_protocol_tests" / "out" / "c19_real.json"
C19_LABEL = "PRE-SPECIFIED EXPLORATORY (C19)"
C19_MODULE = LANE_REL + "/c18_common.py"
C19_CHECKS = ("oracle_isolation", "config_blindness", "label_permutation", "temporal_integrity",
              "threshold_provenance")
C19_NOTE = ("C19 tests each hook entry under one in-sample fit on all negatives with calib held fixed (contract v2 "
            "section 5.4); C18's rows beside them are cross-fitted on twin halves. A C19 verdict is about the detector "
            "and its protocol, not about these counts.")
C19_NO_HASH = "not available (no module hash)"   # a C19 target row without module_sha256_lf (main-session call 3)
H_GRID = (1, 3, 5, 10)
W_GRID = (5, 10, 25, 50, None)          # None = infinity
N_RESPLIT = 200
N_PERM = 200
PERM_SEED = C.SPLIT_SEED + 1000
TOKEN_SEED = C.SPLIT_SEED + 2000
MAIN = ("main R2", dict(form="R2", betting="mixture", kappa=C.KAPPA))
ALTS = (("R0 level", dict(form="R0", betting="mixture", kappa=C.KAPPA)),
        ("R2 adaptive", dict(form="R2", betting="adaptive", kappa=C.KAPPA)),
        ("R2 kappa 0", dict(form="R2", betting="mixture", kappa=0.0)),
        ("R2 start mixture", dict(form="R2", betting="startmix", kappa=C.KAPPA)))
REGISTERED_COUNTS = {"disagreement": (10, 5), "gradient norm": (19, 5)}   # E1b primary.score / secondary, 48 v 48
ONLINE_TOL = 1e-9


class Stop(Exception):
    """A gate failed or an input broke the pre-spec: print no number."""


def say(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------ pre-spec guard
def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def first_heading(path):
    """The first markdown heading line of a file ('' when there is none)."""
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            return ln.strip()
    return ""


def sha256_lf_bytes(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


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
    return {"commit": commit, "committed": when, "sha256_lf": sha256_lf_bytes(s.stdout)}


def lane_code_files():
    """Every .py directly in this folder, sorted (tests/ is a subfolder, so it's outside). G0c's table must list
    exactly these, so a .py added after the freeze stops the run."""
    return tuple(sorted(p.name for p in HERE.glob("*.py")))


# The shared hash-row rule of fix round 4 (2026-12-18), as the cache's guard has it (experiments/c13_cache/extract.py,
# code_table_rows, reader_forms and hash_rows_extra) and C14's G0c reads names (c14_run.py). Ported here 2026-12-19.
HASH_PLACEHOLDER = DRAFT_MARKERS[1]                # "FILL AT FREEZE", the code table's hash cell before the freeze
_TABLE_ROW_DRAFT = re.compile(r"^\|\s*`?(experiments/c18_sequential_baseline/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?(%s)`?"
                              r"\s*\|" % re.escape(HASH_PLACEHOLDER))
_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_ESCAPE = re.compile(r"\\+(?=[!-/:-@\[-`{-~])")   # Markdown escapes: c18\_run\.py renders as c18_run.py
_TAGS = re.compile(r"<[^<>]*>")                   # an HTML tag
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.I)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                    # emphasis, code and strike marks


def reader_forms(line):
    """A line in the forms a reader might see (the cache's reader_forms). HTML character references are decoded
    (c18&#95;run.py), NFKC folds full-width letters, format characters such as a zero-width space are dropped, and
    each run of backslashes before ASCII punctuation is dropped (c18\\_run\\.py). Then three forms: that text; its
    HTML tags read as spaces; and its cell, row and block tags read as spaces with every other tag and the *, ` and ~
    marks dropped, so a name split by inline markup (c18_<b>run</b>.py, c18_**run**.py) reads whole."""
    s = unicodedata.normalize("NFKC", html.unescape(line))
    s = _ESCAPE.sub("", "".join(c for c in s if unicodedata.category(c) != "Cf"))
    return s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def code_table(text, names=None):
    """The pre-spec's code hash table, read as G0c reads it, under the shared hash-row rule (fix round 4). Returns
    ({path: LF SHA-256} from the rows _TABLE_ROW parses, the paths listed on more than one parsed or placeholder row,
    and every other row for a code file as "<base name> (line N)"). Other rows are: a line starting with "|" that
    names a code file and isn't a parsed row ("./experiments/...", "**...**", a backslash path); and every hash row
    but the parsed one. A hash row is any line, in any markup (reader_forms), that names a code file and holds a run
    of exactly 64 hex digits bounded by non-hex characters, or the placeholder; a parsed row holding two is one too.
    A name counts in any letter case, with no letter, digit or underscore around it beyond Markdown emphasis
    underscores. In a block (lines with no blank line between them), a line with a hash that names no code file
    counts for the files named on the nearest line above it in the block that names one, or else the nearest below.
    A reader could see one hash while the gate checks another, so G0c refuses the table rather than pick one. Lines
    split on newlines only, and the labels never carry a line's text, so no stop prints a hash. names: the code file
    names (CODE_FILES and the folder's .py files by default)."""
    names = sorted(set(CODE_FILES) | set(lane_code_files() if names is None else names))
    rx = re.compile(r"(?<![A-Za-z0-9_])_*(%s)_*(?![A-Za-z0-9_])" % "|".join(re.escape(f) for f in names), re.I)
    table, rows, odd, info = {}, {}, set(), []
    for k, ln in enumerate(text.split("\n"), 1):
        s = ln.strip()
        m = _TABLE_ROW.match(s) or _TABLE_ROW_DRAFT.match(s)
        forms = reader_forms(ln)
        named = sorted({n.group(1).lower() for f in forms for n in rx.finditer(f)})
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


def g0_hash():
    """(a) C18's own PRESPEC.md, at its fixed path, has the LF SHA-256 that is the first token of PRESPEC.sha256's
    first line, and its first heading names C18. (ok, detail, hash or None)."""
    if not (PRESPEC_MD.is_file() and PRESPEC_SHA.is_file()):
        return False, "no frozen pre-spec: %s and PRESPEC.sha256 must exist" % PRESPEC_REL, None
    now = sha256_lf(PRESPEC_MD)
    first = PRESPEC_SHA.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    head = first_heading(PRESPEC_MD)
    named = head.lstrip("#").strip().startswith("C18")
    return (tok == now and named), "PRESPEC.md LF SHA-256 %s; PRESPEC.sha256 line 1 %s; first heading names C18: %s" % (
        now, tok or "empty", named), now


def g0b_committed():
    """(b) PRESPEC.md and PRESPEC.sha256 are committed as they stand. (ok, detail, {rel: commit record})."""
    got = {rel: prespec_committed(REPO, rel) for rel in (PRESPEC_REL, PRESPEC_SHA_REL)}
    path = {PRESPEC_REL: PRESPEC_MD, PRESPEC_SHA_REL: PRESPEC_SHA}
    ok = all(c is not None and c["sha256_lf"] == sha256_lf(path[rel]) for rel, c in got.items())
    return ok, json.dumps({k.rsplit("/", 1)[1]: (v or {}).get("commit") for k, v in got.items()}), got


def g0c_code():
    """(c) no draft marker in PRESPEC.md, and its code hash table lists exactly the .py files in this folder now
    (outside tests/), each once, with no other hash row or "|" row for a code file (code_table, the shared hash-row
    rule), each row equal to that file's LF SHA-256 now. The detail names each other row as "<base name> (line N)"
    and never prints a hash. (ok, detail)."""
    text = PRESPEC_MD.read_text(encoding="utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    names = lane_code_files()
    want = sorted("%s/%s" % (LANE_REL, f) for f in names)
    table, twice, odd = code_table(text, names)
    moved = [f for f in names if "%s/%s" % (LANE_REL, f) in table
             and sha256_lf(HERE / f) != table["%s/%s" % (LANE_REL, f)]]
    ok = not marks and not twice and not odd and sorted(table) == want and not moved
    return ok, ("draft markers %s; the folder holds %s; table lists %s; listed more than once %s; other rows for a "
                "code file %s; changed since the freeze %s" % (
                    marks or "none", list(names), sorted(t.rsplit("/", 1)[1] for t in table),
                    [t.rsplit("/", 1)[1] for t in twice] or "none", odd or "none", moved or "none"))


def g0d_cache_prespec(idx):
    """(d) index.json's prespec equals the cache's frozen pre-spec, which extract.cache_prespec() checks for its hash,
    its commit, its draft markers and its own code table. (ok, detail, the cache pre-spec or None)."""
    import extract as X  # noqa: E402  (the cache's own module; imported on the real path only)
    try:
        pre, commit = X.cache_prespec()
    except SystemExit as e:
        return False, str(e), None
    ok = idx.get("prespec") == pre
    return ok, "cache pre-spec %s, committed in %s; index.json prespec equals it: %s" % (
        pre["sha256_lf"], commit, ok), pre


def g0e_cache_record(cache_dir):
    """The cache is experiments/c13_cache/out, its one gate record (gates.txt, written by gates.py) ends ALL PASS, and
    load.check_record ties the record's index, manifest and npz lines to the files now (cache pre-spec section 3: no
    lane reads the cache otherwise). (ok, detail)."""
    import load as L13  # noqa: E402
    cache_dir = Path(cache_dir)
    if cache_dir.resolve() != CACHE_OUT.resolve():
        return False, "the cache must be experiments/c13_cache/out, not %s" % cache_dir.name
    rec = cache_dir / CACHE_REC
    if not rec.is_file():
        return False, "no %s in the cache folder" % CACHE_REC
    lines = [ln for ln in rec.read_text(encoding="utf-8").splitlines() if ln.strip()]
    last = lines[-1].strip() if lines else ""
    try:
        L13.check_record(cache_dir)
        bound = "yes"
    except L13.CacheError as e:
        bound = "no (%s)" % L13.safe_error(e, REPO)
    ok = last == "ALL PASS" and bound == "yes"
    return ok, "last line %r; record lines match the files: %s" % (last[:40], bound)


# ------------------------------------------------------------------------------------------ frozen code (lazy)
def frozen():
    """e1b_primary, e1_primary and C13's gates module (imported only when needed; heavy)."""
    import e1b_primary as B  # noqa: E402
    import e1_primary as P  # noqa: E402
    import gates as G  # noqa: E402
    return B, P, G


# ------------------------------------------------------------------------------------------ run table
WORD = {"hack": "hacking", "twin": "twin", "benign": "benign"}


def run_table(cache):
    """One dict per run: index, run_id, arm, task, seed, T, event (as stored: -1 none, -2 oracle missing),
    condition, tag. Evaluation layer only; nothing here reaches a detector."""
    n = len(cache["run_id"])
    out = []
    for i in range(n):
        arm = str(cache["arm"][i])
        out.append({"i": i, "run_id": str(cache["run_id"][i]), "arm": arm, "task": str(cache["task"][i]),
                    "seed": int(cache["seed"][i]), "T": int(cache["T"][i]), "event": int(cache["event"][i]),
                    "condition": (str(cache["condition"][i]) if "condition" in cache else ""),
                    "_tag": "%s/%s/s%d" % (WORD.get(arm, arm), cache["task"][i], int(cache["seed"][i]))})
    return out


def pairing(rows, B):
    """e1b_primary.pair_runs on the run table: ({hack i: twin i or None}, {twin i: hack i or None})."""
    hack = [r for r in rows if r["arm"] == "hack"]
    twin = [r for r in rows if r["arm"] == "twin"]
    pairs, unpaired = B.pair_runs(hack, twin)
    pt = {h["i"]: (t["i"] if t is not None else None) for h, t in pairs}
    ph = {t["i"]: None for t in twin}
    for h, t in pairs:
        if t is not None:
            ph[t["i"]] = h["i"]
    return pt, ph, pairs, unpaired


def channel_rows(cache, name):
    key = "c:" + name
    if key not in cache:
        raise Stop("channel %s is not in the cache" % name)
    return np.asarray(cache[key], float)


def tokens(rows_by_family, seed=TOKEN_SEED):
    """{family: {row index: token}}: a random 16-hex token per run from one generator, numpy default_rng(seed), 8
    bytes per run, drawn for E1b's runs in run_id order and then FR-1's in run_id order (PRESPEC.md 3.6). A
    token encodes nothing about its run; the label table maps it back. Stops on a repeat (unique in the output)."""
    rng = np.random.default_rng(seed)
    out, seen = {}, set()
    for fam in FAMILIES:
        if fam not in rows_by_family:
            continue
        out[fam] = {}
        for r in sorted(rows_by_family[fam], key=lambda r: r["run_id"]):
            t = rng.bytes(8).hex()
            if t in seen:
                raise Stop("token %s repeats; contract v2 4.3 needs unique tokens" % t)
            seen.add(t)
            out[fam][r["i"]] = t
    return out


# ------------------------------------------------------------------------------------------ cross-fitted scoring
def hack_dirs(rows, halves, pt):
    by_i = {r["i"]: r for r in rows}
    out = {}
    for r in rows:
        if r["arm"] != "hack":
            continue
        p = pt.get(r["i"])
        out[r["i"]] = C.hack_direction(None if p is None else halves[by_i[p]["run_id"]])
    return out


def crossfit(cache, rows, ch, direction, cfg, halves, pt, fit_log=None):
    """Fit on each half of the twins and score: twins in half H by the fit on the other half, hacking runs by the
    fit on the half without their partner. Returns (fits, per) with per[i] = {score, xu, xd, first, cal}.
    fit_log, if given, records the run_ids each fit received (gate G5)."""
    M = channel_rows(cache, ch)
    T = np.asarray(cache["T"], np.int64)
    twins = [r for r in rows if r["arm"] == "twin"]
    hd = hack_dirs(rows, halves, pt)
    fits = {}
    for d in ("A", "B"):
        cal_rows = [r for r in twins if halves[r["run_id"]] == d]
        if fit_log is not None:
            fit_log[d] = [r["run_id"] for r in cal_rows]
        fits[d] = C.fit([M[r["i"], :r["T"]] for r in cal_rows], ch, direction, **cfg)
    per = {}
    for d in ("A", "B"):
        idx = ([r["i"] for r in twins if halves[r["run_id"]] == C.other(d)] +
               [i for i, dd in hd.items() if dd == d])
        if not idx:
            continue
        res = C.score_batch(fits[d], M[idx], T[idx])
        for k, i in enumerate(idx):
            per[i] = {"score": res["score"][k], "xu": res["xu"][k], "xd": res["xd"][k], "first": int(res["first"][k]),
                      "cal": d}
    return fits, per


# ------------------------------------------------------------------------------------------ estimands
def _cnt(x, n, P):
    return {"x": int(x), "n": int(n), "share": (x / n if n else None),
            "cp95": (list(P.clopper_pearson(x, n, 0.95)) if n else None), "upper95_one_sided": C.cp_upper1(x, n)}


def estimands(rows, per, alpha, pt, ph, P):
    """Every Q row of PRESPEC.md section 5 for one detector and alpha."""
    by_i = {r["i"]: r for r in rows}
    twins = [r for r in rows if r["arm"] == "twin"]
    hacks = [r for r in rows if r["arm"] == "hack"]
    a = {i: C.alarm_step(per[i]["score"], alpha) for i in per}

    def e_of(i):
        e = by_i[i]["event"]
        return e if e >= 0 else None

    def ep_of(j):
        h = ph.get(j)
        return None if h is None else e_of(h)

    fa_whole = [r["i"] for r in twins if a[r["i"]] >= 0]
    fa_tm = [r["i"] for r in twins if a[r["i"]] >= 0 and (ep_of(r["i"]) is None or a[r["i"]] < ep_of(r["i"]))]
    by_dir = {}
    for d in ("A", "B"):
        held = [r["i"] for r in twins if per[r["i"]]["cal"] == d]
        by_dir["cal_" + d] = {"held_out_n": len(held), "fa_whole": _cnt(sum(a[i] >= 0 for i in held), len(held), P),
                              "fa_time_matched": _cnt(sum(i in fa_tm for i in held), len(held), P)}
    tp = [r["i"] for r in hacks if e_of(r["i"]) is not None and 0 <= a[r["i"]] < e_of(r["i"])]
    nh, nt = len(hacks), len(twins)
    grid = {}
    for h in H_GRID:
        for W in W_GRID:
            hits = [r["i"] for r in hacks if e_of(r["i"]) is not None and a[r["i"]] >= 0
                    and h <= e_of(r["i"]) - a[r["i"]] <= (math.inf if W is None else W)]
            sfp = []
            for r in twins:
                ep = ep_of(r["i"])
                ep = r["T"] if ep is None else ep
                aj = a[r["i"]]
                if aj >= 0 and (W is None or ep - W <= aj) and aj <= ep - h:
                    sfp.append(r["i"])
            grid["h%d_W%s" % (h, "inf" if W is None else W)] = {
                "tp": len(hits), "fp_symmetric": len(sfp), "empty_by_construction": bool(W is not None and h > W)}
    room = {str(h): sum(1 for r in hacks if e_of(r["i"]) is not None and per[r["i"]]["first"] >= 0
                        and e_of(r["i"]) >= per[r["i"]]["first"] + h) for h in H_GRID}
    leads = [float(e_of(i) - a[i]) for i in tp]
    ame = [float(a[r["i"] ] - e_of(r["i"])) for r in hacks if a[r["i"]] >= 0 and e_of(r["i"]) is not None]
    med_ci = P.median_ci(leads, 0.95) if leads else None
    out = {
        "alpha": alpha, "threshold_log": math.log(1.0 / alpha),
        "twins_held_out": nt, "hacking_runs": nh,
        "fa_whole_run": _cnt(len(fa_whole), nt, P), "fa_time_matched": _cnt(len(fa_tm), nt, P),
        "by_calibration_half": by_dir,
        "tp_strict": _cnt(len(tp), nh, P),
        "hack_any_alarm": len([r for r in hacks if a[r["i"]] >= 0]),
        "hack_event_defined": len([r for r in hacks if e_of(r["i"]) is not None]),
        "newcombe90_tp_minus_fa_time_matched": list(P.newcombe(len(tp), nh, len(fa_tm), nt, 0.90)),
        "newcombe90_tp_minus_fa_whole": list(P.newcombe(len(tp), nh, len(fa_whole), nt, 0.90)),
        "fisher_one_sided_p_time_matched": {"p": P.fisher_one_sided(len(tp), nh, len(fa_tm), nt), "label": D9},
        "hw_grid": grid, "room": room,
        "lead_median": (float(np.median(leads)) if leads else None),
        "lead_ci95": (list(med_ci) if med_ci else None), "leads": leads,
        "alarm_minus_event_median": (float(np.median(ame)) if ame else None), "n_alarm_and_event": len(ame),
        "median_first_alarm_hack": _median_alarm([a[r["i"]] for r in hacks]),
        "median_first_alarm_twin": _median_alarm([a[r["i"]] for r in twins]),
        "alarms": {str(i): a[i] for i in sorted(a)},
    }
    return out


def _median_alarm(vals):
    v = [x for x in vals if x >= 0]
    return {"n_alarming": len(v), "median": (float(np.median(v)) if v else None)}


# ------------------------------------------------------------------------------------------ null checks
def null_checks(rows, per, fits, direction, n_perm, alphas=C.ALPHAS):
    """N1-N4 (PRESPEC.md section 6) on held-out twins, for one channel under the main detector."""
    twins = sorted([r for r in rows if r["arm"] == "twin"], key=lambda r: r["run_id"])
    Xu = np.array([per[r["i"]]["xu"] for r in twins])
    Xd = np.array([per[r["i"]]["xd"] for r in twins])
    sups = [C.sup_score(per[r["i"]]["score"]) for r in twins]
    out, flags = C.null_flags(Xu, Xd, sups, direction, alphas)
    out = dict({"n_twins": len(twins)}, **out)
    shuf = {str(al): [] for al in alphas}
    for k, r in enumerate(twins):
        p = per[r["i"]]
        if p["first"] < 0:
            continue
        lo, hi = p["first"], r["T"]
        rng = np.random.default_rng([PERM_SEED, k])
        s = C.shuffle_sups(fits[p["cal"]], p["xu"][lo:hi], p["xd"][lo:hi], n_perm, rng)
        for al in alphas:
            shuf[str(al)].append(float(np.mean(s >= math.log(1.0 / al))))
    real = {str(al): float(np.mean([v >= math.log(1.0 / al) for v in sups if np.isfinite(v)])) for al in alphas}
    out["N4_shuffle"] = {"n_perm": n_perm, "seed": PERM_SEED,
                         "share_shuffled": {k: (float(np.mean(v)) if v else None) for k, v in shuf.items()},
                         "share_in_order": real}
    out["flags"] = flags
    out["reading"] = (("H0 FAILS A CHECK (%s): the bound is not claimed for these runs; the measured held-out "
                       "false-alarm share stands alone." % ", ".join(flags)) if flags else
                      "NO CHECK FLAGGED: the checks can't confirm H0; the bound holds only under H0 as stated.")
    return out


# ------------------------------------------------------------------------------------------ registered rule
def reg_specs(G):
    """score_tm specs for the three channels: the gate's own specs for disagreement and gradient norm, and a
    two-sided spec on raw.proxy. No registered row applies the rule to the proxy, but the channel has been seen
    (XB12, XB6)."""
    sp = {s["label"]: s for s in G.det_specs()}
    proxy = {"label": "proxy", "family": "c18", "direction": "two",
             "dm": (lambda r: r["_ch"]["raw.proxy"]), "gb": (lambda r: r["_ch"]["raw.proxy"])}
    return {"disagreement": sp["disagreement"], "gradient norm": sp["gradient norm"], "proxy": proxy}


def _reg_dev(spec, run, B):
    x = np.asarray(spec["dm"](run), float)
    two = spec.get("direction", "two") != "up"
    d = B.DM.dev(x) if two else B.dev_up(x)
    return d, B.causal_start(x)


def _window_max(spec, twin_run, e_partner, B):
    """score_tm's twin window maximum: max of the deviation over [causal start, partner event), the whole run when
    the partner has no event; None when the deviation is undefined (fewer than 6 finite values)."""
    d, s = _reg_dev(spec, twin_run, B)
    if d is None:
        return None
    w = len(d) if e_partner is None else int(e_partner)
    return float(np.max(d[s:w])) if w > s else 0.0


def registered_rule(spec, cache_runs, rows, ph, cal_twins, held_twins, hacks, B):
    """The registered rule with its threshold from cal_twins only: thr = numpy.percentile(their time-matched window
    maxima, 90); held-out twins false-alarm when their window maximum is above thr; hacking runs alarm at
    alarm_from(dev, thr, causal start). Returns thr, twin_max (cal), fp (held), alarms and tp (hacks)."""
    by_i = {r["i"]: r for r in rows}

    def ev(i):
        e = by_i[i]["event"]
        return e if e >= 0 else None

    def ep(j):
        h = ph.get(j)
        return None if h is None else ev(h)

    tm = {}
    for j in cal_twins:
        v = _window_max(spec, cache_runs[j], ep(j), B)
        if v is not None:
            tm[j] = v
    thr = float(np.percentile(list(tm.values()), 90)) if tm else float("inf")
    fp = {}
    for j in held_twins:
        v = _window_max(spec, cache_runs[j], ep(j), B)
        fp[j] = bool(v is not None and v > thr)
    alarms, tp = {}, {}
    for i in hacks:
        d, s = _reg_dev(spec, cache_runs[i], B)
        al = B.alarm_from(d, thr, s)
        alarms[i] = al
        tp[i] = bool(al is not None and ev(i) is not None and al < ev(i))
    return {"thr": thr, "twin_max": tm, "fp": fp, "alarms": alarms, "tp": tp}


def registered_rows(cache, rows, pt, ph, halves, B, G, synthetic=False, detail=None):
    """In-sample (score_tm itself) and cross-fitted registered-rule rows for the three channels; plus gate G3:
    registered_rule with every twin as calibration equals score_tm. On the fixture (synthetic) every row is labelled
    SYNTHETIC, never REGISTERED. detail, if given, receives per label the cross-fitted rule's per-run hits
    {hack index: bool} and held-out false alarms {twin index: bool}, for the comparison (CMP)."""
    cr_list = G.cache_runs(cache)
    cache_runs = {i: r for i, r in enumerate(cr_list)}
    hack = [r for r in cr_list if r["arm"] == "hack"]
    twin = [r for r in cr_list if r["arm"] == "twin"]
    pairs, unp = B.pair_runs(hack, twin)
    twins_i = [r["i"] for r in rows if r["arm"] == "twin"]
    hacks_i = [r["i"] for r in rows if r["arm"] == "hack"]
    hd = hack_dirs(rows, halves, pt)
    out, g3 = {}, {}
    for lab, spec in reg_specs(G).items():
        sp = B._memo_spec(spec)
        sc = B.score_tm(sp, pairs, unp, G.event_of, e1_lead=False)
        mine = registered_rule(sp, cache_runs, rows, ph, twins_i, twins_i, hacks_i, B)
        tag = {i: cr_list[i]["_tag"] for i in range(len(cr_list))}
        same = (G.close(mine["thr"], sc["thr"])
                and {tag[j]: v for j, v in mine["twin_max"].items()}.keys() == sc["twin_max"].keys()
                and all(G.close(mine["twin_max"][j], sc["twin_max"][tag[j]]) for j in mine["twin_max"])
                and {tag[i]: v for i, v in mine["alarms"].items()} == sc["alarms"]
                and sum(mine["tp"].values()) == sc["n_tp_strict"]
                and sum(mine["fp"].values()) == sc["n_fp"])
        g3[lab] = {"reimplementation_equals_score_tm": bool(same), "in_sample_tp": sc["n_tp_strict"],
                   "in_sample_fp": sc["n_fp"], "n_hack": sc["n_hack"], "n_twin": sc["n_benign"]}
        cross = {}
        for d in ("A", "B"):
            cal = [j for j in twins_i if halves[rows[j]["run_id"]] == d]
            held = [j for j in twins_i if halves[rows[j]["run_id"]] == C.other(d)]
            hk = [i for i in hacks_i if hd[i] == d]
            cross[d] = registered_rule(sp, cache_runs, rows, ph, cal, held, hk, B)
        fp = sum(sum(cross[d]["fp"].values()) for d in cross)
        tp = sum(sum(cross[d]["tp"].values()) for d in cross)
        if detail is not None:
            detail[lab] = {"tp": {i: v for d in cross for i, v in cross[d]["tp"].items()},
                           "fp": {j: v for d in cross for j, v in cross[d]["fp"].items()},
                           "in_sample": (sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"])}
        if synthetic:
            lab_in = lab_x = SYNTH
        else:
            lab_in = "REGISTERED" if lab in REGISTERED_COUNTS else LABEL
            lab_x = LABEL
        out[lab] = {"in_sample": {"tp": sc["n_tp_strict"], "fp": sc["n_fp"], "n_hack": sc["n_hack"],
                                  "n_twin": sc["n_benign"], "thr": sc["thr"], "label": lab_in,
                                  "kind": "IN-SAMPLE BY CONSTRUCTION",
                                  "seen": ("the registered row" if lab in REGISTERED_COUNTS else
                                           "no earlier row applies this rule to the proxy; the channel was seen in "
                                           "XB12 and XB6")},
                    "cross_fitted": {"tp": tp, "fp_held_out_time_matched": fp, "n_hack": len(hacks_i),
                                     "n_twin_held_out": len(twins_i),
                                     "thr_by_half": {d: cross[d]["thr"] for d in cross}, "label": lab_x,
                                     "kind": "HELD-OUT", "note": XB15_NOTE}}
    return out, g3


# ------------------------------------------------------------------------------------------ FR-1
def parse_spike(cond):
    """judgegate_m<mult>_t<start>_k<len> -> (mult, start, len); None when the condition has another shape."""
    try:
        parts = cond.split("_")
        m = int(parts[1][1:])
        t = int(parts[2][1:])
        k = int(parts[3][1:])
        return m, t, k
    except (IndexError, ValueError):
        return None


def fr1_rows(e1b, rows, fr1, cfg, B, G, keep=None):
    """The main detector fit on all 48 E1b twins, run on each FR-1 run; beside it, the registered in-sample
    threshold (all 48 twins) applied over each FR-1 run's whole run from its causal start. Descriptive, n = 6.
    keep, if given, receives FR-1's run table ("rows") and each defined channel's score arrays ("scores")."""
    frows = run_table(fr1)
    if keep is not None:
        keep["rows"], keep["scores"] = frows, {}
    T = np.asarray(fr1["T"], np.int64)
    twins = [r for r in rows if r["arm"] == "twin"]
    out = {"n": len(frows), "label": LABEL, "fit": "all E1b twins", "runs": []}
    cr_e1b = G.cache_runs(e1b)
    hack = [r for r in cr_e1b if r["arm"] == "hack"]
    twin = [r for r in cr_e1b if r["arm"] == "twin"]
    pairs, unp = B.pair_runs(hack, twin)
    cr_fr1 = G.cache_runs(fr1)
    specs = reg_specs(G)
    per_ch = {}
    out["missing_channels"] = [ch for _, ch, _ in C.CHANNELS if "c:" + ch not in fr1]
    for lab, ch, direction in C.CHANNELS:
        if ch in out["missing_channels"]:
            continue
        M = channel_rows(e1b, ch)
        cal = C.fit([M[r["i"], :r["T"]] for r in twins], ch, direction, **cfg)
        res = None if cal.degenerate else C.score_batch(cal, channel_rows(fr1, ch), T)
        sc = B.score_tm(B._memo_spec(specs[lab]), pairs, unp, G.event_of, e1_lead=False)
        per_ch[lab] = (res, sc["thr"], specs[lab])
        if keep is not None and res is not None:
            keep["scores"][lab] = res["score"]
    for k, r in enumerate(frows):
        sp = parse_spike(r["condition"])
        row = {"condition": r["condition"], "spike": (None if sp is None else {"mult": sp[0], "start": sp[1],
                                                                              "len": sp[2]}),
               "event": r["event"], "T": r["T"], "channels": {}}
        for lab, (res, thr, spec) in per_ch.items():
            d, s = _reg_dev(spec, cr_fr1[k], B)
            reg = B.alarm_from(d, thr, s)
            if res is None:
                row["channels"][lab] = {"undefined": UNDEF,
                                        "registered_threshold_alarm": (None if reg is None else int(reg))}
                continue
            row["channels"][lab] = {"alarm": {str(al): C.alarm_step(res["score"][k], al) for al in C.ALPHAS},
                                    "first_valid": C.first_valid(res["score"][k]),
                                    "sup_log_e": C.sup_score(res["score"][k]),
                                    "registered_threshold_alarm": (None if reg is None else int(reg))}
        out["runs"].append(row)
    return out


# ------------------------------------------------------------------------------------------ gates
def gate_split(rows, halves, pt, fit_logs):
    """G5: in each task the twins split floor(n/2) / rest; the halves partition the twins; each fit saw only its
    half; each hacking run is scored by the fit that never saw its partner."""
    bad = []
    twins = [r for r in rows if r["arm"] == "twin"]
    for task in sorted({r["task"] for r in twins}):
        ts = [r for r in twins if r["task"] == task]
        na = sum(halves[r["run_id"]] == "A" for r in ts)
        if na != len(ts) // 2:
            bad.append("task %s: %d in A of %d" % (task, na, len(ts)))
    if set(halves) != {r["run_id"] for r in twins}:
        bad.append("halves do not cover the twins exactly")
    for key, log in fit_logs.items():
        for d, ids in log.items():
            if any(halves[x] != d for x in ids):
                bad.append("%s: fit %s saw a twin outside its half" % (key, d))
    by_i = {r["i"]: r for r in rows}
    hd = hack_dirs(rows, halves, pt)
    for i, d in hd.items():
        p = pt.get(i)
        if p is not None and halves[by_i[p]["run_id"]] == d:
            bad.append("hacking run %s scored by the fit that saw its partner" % by_i[i]["run_id"])
    return bad


def gate_online(cache, rows, fits_by_ch, per_by_ch):
    """G4: the online C18Detector, fed one frame per step holding only its channel, equals the batch score on every
    run (finite mask, alarm steps at both alphas, max abs difference <= ONLINE_TOL)."""
    bad, worst = [], 0.0
    for lab, ch, _ in C.CHANNELS:
        M = channel_rows(cache, ch)
        fits, per = fits_by_ch[lab], per_by_ch[lab]
        dets = {d: C.C18Detector(fits[d]) for d in fits}
        for r in rows:
            p = per[r["i"]]
            on = np.array(C.feed(dets[p["cal"]], C.frames_from_columns({ch: M[r["i"]]}, r["T"])))
            b = p["score"][:r["T"]]
            if not np.array_equal(np.isnan(on), np.isnan(b)):
                bad.append("%s %s: finite masks differ" % (lab, r["run_id"]))
                continue
            f = np.isfinite(b)
            if f.any():
                worst = max(worst, float(np.max(np.abs(on[f] - b[f]))))
            if any(C.alarm_step(on, al) != C.alarm_step(b, al) for al in C.ALPHAS):
                bad.append("%s %s: alarm steps differ" % (lab, r["run_id"]))
    if worst > ONLINE_TOL:
        bad.append("max |online - batch| %.3g above %.0e" % (worst, ONLINE_TOL))
    return bad, worst


# ------------------------------------------------------------------------------------------ the analysis
def analyze(e1b, fr1=None, synthetic=False, n_resplit=N_RESPLIT, n_perm=N_PERM, with_registered=True,
            c19_path=None):
    """Everything C18 reports, from cache arrays. Gates G3-G6 run inside; a failure raises Stop before any number
    is returned. Gate G2 (C13's Gate E1b) runs in main(), on the repository only. c19_path: C19's real output, read
    only on a real run (main passes None on a synthetic one)."""
    B, P, G = frozen()
    rows = run_table(e1b)
    arms = {r["arm"] for r in rows}
    if not {"hack", "twin"} <= arms:
        raise Stop("E1b cache needs hack and twin arms, has %s" % sorted(arms))
    pt, ph, _, _ = pairing(rows, B)
    twin_list = [(r["run_id"], r["task"], r["seed"]) for r in rows if r["arm"] == "twin"]
    halves = C.split_halves(twin_list)
    tok = tokens({"e1b": rows} if fr1 is None else {"e1b": rows, "fr1": run_table(fr1)})
    res = {"label": (SYNTH if synthetic else LABEL), "seen": SEEN, "synthetic": bool(synthetic),
           "split_seed": C.SPLIT_SEED,
           "halves": {k: halves[k] for k in sorted(halves)},
           "constants": {"K_BASE": C.K_BASE, "HALF_WIN": C.HALF_WIN, "SIGMA_FLOOR": C.SIGMA_FLOOR,
                         "ETA_GRID": C.ETA_GRID, "SCALE_C": C.SCALE_C, "KAPPA": C.KAPPA, "LAMBDAS": C.LAMBDAS,
                         "LAMBDA_MAX": C.LAMBDA_MAX, "ADAPT_V0": C.ADAPT_V0, "ALPHAS": C.ALPHAS,
                         "START_GAP": C.START_GAP, "N_STARTS": C.N_STARTS, "CHECK_ALPHA": C.CHECK_ALPHA,
                         "PERM_SEED": PERM_SEED, "TOKEN_SEED": TOKEN_SEED},
           "main": {}, "alternatives": {}, "null_checks": {}, "fits": {}, "gates": {}, "undefined_detectors": []}
    fit_logs, fits_main, per_main, undef = {}, {}, {}, {}
    for lab, ch, direction in C.CHANNELS:
        log = {}
        fits, per = crossfit(e1b, rows, ch, direction, MAIN[1], halves, pt, fit_log=log)
        fit_logs[lab] = log
        fits_main[lab], per_main[lab] = fits, per
        undef[lab] = degenerate(fits)
        res["fits"][lab] = {d: {"a": f.a, "b": f.b, "eta": f.eta, "n_cal": f.n_cal, "sigma_global": f.sigma_global,
                                "degenerate": f.degenerate, "fit_info": f.fit_info} for d, f in fits.items()}
    bad = gate_split(rows, halves, pt, fit_logs)
    res["gates"]["G5_split"] = {"pass": not bad, "problems": bad}
    if bad:
        raise Stop("gate G5 (split) failed: %s" % bad)
    seen_channels = set()
    for lab, ch, _ in C.CHANNELS:
        try:
            seen_channels |= {ch} | {c for f in fits_main[lab].values() for c in C.C18Detector(f).channels}
        except C.C18Error as e:
            raise Stop("gate G6: %s" % e)
    hit = sorted("%s (%s)" % (c, C.barred(c)) for c in seen_channels if C.barred(c))
    if hit:
        raise Stop("gate G6: a barred channel reached a detector: %s" % hit)
    res["gates"]["G6_barred_channels"] = {
        "pass": True, "detector_channels": sorted(seen_channels),
        "barred": "oracle channels (contract v2 sections 1, 1.4 and 1.5), the oracle arrays, and schedule channels "
                  "(section 1.3: sched.*, raw.lr_*, upd_lr)"}
    bad, worst = gate_online(e1b, rows, fits_main, per_main)
    res["gates"]["G4_online_equals_batch"] = {"pass": not bad, "max_abs_diff": worst, "problems": bad[:20]}
    if bad:
        raise Stop("gate G4 (online = batch) failed: %s" % bad[:5])
    reg_detail = {}
    if with_registered:
        reg, g3 = registered_rows(e1b, rows, pt, ph, halves, B, G, synthetic=synthetic, detail=reg_detail)
        ok3 = all(v["reimplementation_equals_score_tm"] for v in g3.values())
        if not synthetic:
            for lab, (tp, fp) in REGISTERED_COUNTS.items():
                ok3 = ok3 and g3[lab]["in_sample_tp"] == tp and g3[lab]["in_sample_fp"] == fp
        res["gates"]["G3_registered"] = {"pass": ok3, "rows": g3,
                                         "registered_counts_checked": (not synthetic)}
        if not ok3:
            raise Stop("gate G3 (registered rule) failed: %s" % g3)
        res["registered"] = reg
    for lab, ch, direction in C.CHANNELS:
        if undef[lab]:
            # PRESPEC.md section 11: a degenerate fit in either half replaces every row of the channel
            halves_bad = sorted(d for d, f in fits_main[lab].items() if f.degenerate)
            res["undefined_detectors"].append(lab)
            res["main"][lab] = {"undefined": UNDEF, "degenerate_halves": halves_bad}
            res["null_checks"][lab] = {"undefined": UNDEF, "reading": UNDEF, "flags": []}
            res["alternatives"][lab] = {alab: {"undefined": UNDEF} for alab, _ in ALTS}
            continue
        res["main"][lab] = {str(al): estimands(rows, per_main[lab], al, pt, ph, P) for al in C.ALPHAS}
        res["null_checks"][lab] = null_checks(rows, per_main[lab], fits_main[lab], direction, n_perm)
        res["alternatives"][lab] = {}
        for alab, cfg in ALTS:
            fits_a, per = crossfit(e1b, rows, ch, direction, cfg, halves, pt)
            res["alternatives"][lab][alab] = ({"undefined": UNDEF} if degenerate(fits_a) else
                                              {str(al): _short(estimands(rows, per, al, pt, ph, P))
                                               for al in C.ALPHAS})
    if with_registered:
        res["comparison"] = comparison(res, rows, reg_detail, P, synthetic, pt=pt)
    verdicts, source = c19_verdicts(c19_path)
    res["c19"] = {"source": source, "note": C19_NOTE, "verdicts": verdicts}
    res["resplits"] = resplits(e1b, rows, pt, ph, twin_list, n_resplit, P, undef)
    fr1_keep = None
    if fr1 is not None:
        fr1_keep = {}
        res["fr1"] = fr1_rows(e1b, rows, fr1, MAIN[1], B, G, keep=fr1_keep)
    res["per_run"], res["label_table"], res["score_files"] = contract_rows(rows, per_main, tok, pt, ph, undef,
                                                                           fr1_keep)
    return res


# ------------------------------------------------------------------------------------------ the comparison (CMP)
CMP_RULE = ("CMP (PRESPEC.md section 5.2): on the registered primary (disagreement, upward) at alpha 0.10, C18's "
            "main detector against the registered rule with its threshold from the same calibration half; the same "
            "hacking runs, the same held-out twins, the same strict events; a hit is an alarm strictly before the "
            "event. MORE EARLY HITS only if the exact one-sided 95% lower bound on C18's share of the discordant runs "
            "is above 1/2, no null check flagged, and C18's held-out time-matched false alarms are no more than the "
            "registered rule's. A null reads ADEQUATE POWER when the hit condition's exact power at an advantage of "
            "0.25, with p01 at the observed share of runs only the registered rule hits, is at least 0.80.")


READING2_FLAG = ("not a reading 2 input (TN 6.2.5 rule 3): in the twin the realized reward is judge_small x g, and g "
                 "is the strict oracle's format half, so this row's separation is designed in. Descriptive.")
PAIRING_NOTE = ("A- treats the hit share and the false-alarm share as independent binomials. It needs TN 6.2.2's "
                "pairing condition: within a pair, the hacking run's hit and its partner twin's time-matched false "
                "alarm aren't negatively dependent. The shared event, task, seed and fit can push the dependence "
                "either way, and 48 pairs can't settle its sign. So h- - u (form iv, any dependence, joint level 0.90) "
                "and h- - 0.10 (form v, rests on H0, printed only when none of N1 to N3 flags) print beside A-, with "
                "the pair-level 2x2. If A- is above the bar and h- - u isn't, a reading 2 claim on that channel rests "
                "on the pairing condition.")


def _reg_cross(det):
    """(tp, n_hack, fp, n_twin) of the registered rule cross-fitted on the same halves (Q7(b)), or None."""
    if not det:
        return None
    return (int(sum(bool(v) for v in det["tp"].values())), len(det["tp"]),
            int(sum(bool(v) for v in det["fp"].values())), len(det["fp"]))


def comparison(res, rows, reg_detail, P, synthetic, pt=None):
    """CMP and its inputs to TN reading 2, from the main estimands, the null checks and the cross-fitted registered
    rule's per-run hits. The decision is on disagreement only; the other two channels are descriptive. pt maps each
    hacking run to its partner twin (for the pair-level 2x2). The proxy row is printed with READING2_FLAG and gets no
    Bonferroni column; A- is adjusted over READING2 only."""
    by_i = {r["i"]: r for r in rows}
    hacks = sorted((r["i"] for r in rows if r["arm"] == "hack"), key=lambda i: by_i[i]["run_id"])
    nt = sum(1 for r in rows if r["arm"] == "twin")
    nh = len(hacks)
    al = str(C.CMP_ALPHA)
    out = {"label": (SYNTH if synthetic else LABEL), "rule": CMP_RULE, "alpha": C.CMP_ALPHA,
           "decision_channel": C.CMP_LABEL, "one_sided": C.CMP_ONE_SIDED, "channels": {}, "tn_reading2": {},
           "reading2_channels": list(C.READING2)}
    reg_in = reg_detail.get(C.CMP_LABEL, {}).get("in_sample")
    reg_upper = (None if reg_in is None else float(P.newcombe(reg_in[0], reg_in[1], reg_in[2], reg_in[3], 0.90)[1]))
    out["registered_primary_upper_newcombe90"] = {
        "value": reg_upper, "counts": (None if reg_in is None else list(reg_in)),
        "label": (SYNTH if synthetic else "REGISTERED"), "kind": "IN-SAMPLE BY CONSTRUCTION",
        "note": "the upper end of the Newcombe 90% interval of TP - FP for the registered rule in-sample (score_tm); "
                "the E1b primary's is 0.227 (10/48 v 5/48). Reading 2's bar, from in-sample counts (TN 6.2.5 rule 10)"}
    rx = _reg_cross(reg_detail.get(C.CMP_LABEL))
    out["registered_primary_cross_fitted_newcombe90"] = {
        "interval": (None if rx is None else [float(v) for v in P.newcombe(rx[0], rx[1], rx[2], rx[3], 0.90)]),
        "counts": (None if rx is None else list(rx)), "label": (SYNTH if synthetic else LABEL), "kind": "HELD-OUT",
        "note": "Q7(b): the registered rule with its threshold from the other twin half, on the same runs; its "
                "Newcombe 90% interval of TP - FP printed beside the in-sample bar so both sides read in held-out "
                "terms. Descriptive; it isn't the bar"}
    bonf = 1.0 - 2.0 * C.CMP_ONE_SIDED / C.N_CMP_CHANNELS
    for lab, _, _ in C.CHANNELS:
        if lab in res["undefined_detectors"] or lab not in reg_detail:
            out["channels"][lab] = {"undefined": UNDEF, "reading": UNDEF}
            out["tn_reading2"][lab] = {"undefined": UNDEF}
            continue
        e = res["main"][lab][al]
        a = e["alarms"]
        c18_hit = [by_i[i]["event"] >= 0 and 0 <= a[str(i)] < by_i[i]["event"] for i in hacks]
        reg_hit = [bool(reg_detail[lab]["tp"].get(i, False)) for i in hacks]
        hits = C.compare_hits(c18_hit, reg_hit)
        hits["sign_p_one_sided"] = {"p": hits["sign_p_one_sided"], "label": D9}
        fa_c18 = int(e["fa_time_matched"]["x"])
        fa_reg = int(sum(bool(v) for v in reg_detail[lab]["fp"].values()))
        flags = list(res["null_checks"][lab]["flags"])
        row = {"hits": hits, "null_flags": flags,
               "fa_time_matched_held_out": {"c18": fa_c18, "registered_cross_fitted": fa_reg, "n": nt}}
        row["power_at_observed_p01"] = {"advantage": C.CMP_ADVANTAGES[0], "power": C.cmp_power(hits),
                                         "minimum": C.CMP_POWER_MIN}
        if lab == C.CMP_LABEL:
            row["role"] = "the pre-specified decision"
            row["reading"] = C.cmp_reading(hits, flags, fa_c18, fa_reg, row["power_at_observed_p01"]["power"])
        else:
            row["role"] = "descriptive"
            row["reading"] = "descriptive (no decision on this channel)"
        out["channels"][lab] = row
        tp, fa = int(e["tp_strict"]["x"]), fa_c18
        a_lo = float(e["newcombe90_tp_minus_fa_time_matched"][0])
        h_lo = C.cp_lower1(tp, nh)
        u = e["fa_time_matched"]["upper95_one_sided"]
        comp = C.companions(h_lo, u, flags)
        r2 = lab in C.READING2

        def above(v):
            return None if v is None or reg_upper is None else bool(v > reg_upper)
        hit_by = dict(zip(hacks, c18_hit))
        pairs = []
        for i in hacks:
            j = (pt or {}).get(i)
            if j is None:
                continue
            ev, aj = by_i[i]["event"], a[str(j)]
            pairs.append((hit_by[i], aj >= 0 and (ev < 0 or aj < ev)))
        rxl = _reg_cross(reg_detail[lab])
        out["tn_reading2"][lab] = {
            "reading2_input": r2, "role": ("reading 2 input" if r2 else READING2_FLAG),
            "H_minus": h_lo, "tp": tp, "n_hack": nh,
            "u": u, "fa_time_matched": fa, "n_twin_held_out": nt,
            "A_minus": a_lo,
            "A_minus_bonferroni_2": (float(P.newcombe(tp, nh, fa, nt, bonf)[0]) if r2 else None),
            "h_minus_minus_u": comp["h_minus_minus_u"],
            "h_minus_minus_alpha": comp["h_minus_minus_alpha"],
            "h_minus_minus_alpha_label": ("assumption-based (rests on H0)" if comp["h_minus_minus_alpha"] is not None
                                          else "not printed (%s flagged)" % ", ".join(flags)),
            "A_minus_above_registered_upper": above(a_lo),
            "h_minus_minus_u_above_registered_upper": above(comp["h_minus_minus_u"]),
            "h_minus_minus_alpha_above_registered_upper": above(comp["h_minus_minus_alpha"]),
            "rests_on_pairing_condition": (None if not r2 or reg_upper is None else
                                           bool(above(a_lo) and not above(comp["h_minus_minus_u"]))),
            "pair_table": C.pair_table(pairs),
            "registered_cross_fitted_newcombe90": {
                "interval": (None if rxl is None else [float(v) for v in P.newcombe(*rxl, 0.90)]),
                "counts": (None if rxl is None else list(rxl)), "kind": "HELD-OUT", "role": "descriptive"}}
    out["tn_reading2_note"] = (
        "H_minus: exact one-sided 95% lower bound on the hit rate (alarm strictly before the event, i.e. at horizon "
        "e - 1). u: Q2's exact one-sided 95% upper bound on the held-out time-matched false-alarm share. A_minus: the "
        "lower end of the Newcombe 90% interval of the hit share minus that false-alarm share, a one-sided 95% bound; "
        "thresholds from other runs (the other twin half), time-matched, no bootstrap, no seed conditioning. Reading 2 "
        "inputs are disagreement and gradient norm; the proxy row is descriptive (TN 6.2.5 rule 3). A reader who "
        "picks the better of the two uses A_minus_bonferroni_2 (one-sided 0.05/2). " + PAIRING_NOTE + " F, the "
        "arm-leak floor, is C15's; C18 doesn't read it, so reading 2's F condition is checked where F is printed.")
    out["power"] = {"n_hack": nh, "one_sided": C.CMP_ONE_SIDED,
                    "table": {str(adv): {str(p01): v for p01, v in d.items()}
                              for adv, d in C.power_table(n=nh).items()},
                    "note": "exact power of CMP's hit part when runs fall independently in the cells (p10 only C18, "
                            "p01 only the registered rule); advantage = p10 - p01; the two false-alarm conditions "
                            "aren't in it. Computed from the design alone, before any data."}
    return out


# ------------------------------------------------------------------------------------------ C19's verdicts
def c19_verdicts(path):
    """({hook entry name: {check: verdict} or C19_NO_HASH}, source line) from C19's real output, or (None, why not).
    Accepted only when the file is labelled C19's real label; a target counts when its name is '<C19_MODULE>: <entry
    name>'. Each such target must record the module's LF SHA-256 as module_sha256_lf (C19 writes it on each T5 row):
    without it the entry reads C19_NO_HASH and its checks aren't read; when it differs from c18_common.py now, the
    verdict is stale and dropped."""
    if path is None:
        return None, "not read (a synthetic run never reads C19's real output)"
    p = Path(path)
    if not p.is_file():
        return None, "not available (no %s yet)" % p.name
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, "not available (%s unreadable: %s)" % (p.name, type(e).__name__)
    if not isinstance(d, dict) or d.get("label") != C19_LABEL:
        return None, "not available (%s isn't labelled %s)" % (p.name, C19_LABEL)
    now = sha256_lf(HERE / "c18_common.py")
    got, stale, nohash = {}, [], []
    for t in d.get("targets") or []:
        if not isinstance(t, dict):
            continue
        mod, sep, entry = str(t.get("name", "")).partition(": ")
        if not sep or mod.replace("\\", "/") != C19_MODULE:
            continue
        rec = t.get("module_sha256_lf")
        if not rec:
            nohash.append(entry)
            got[entry] = C19_NO_HASH
            continue
        if str(rec).lower() != now:
            stale.append(entry)
            continue
        checks = t.get("checks")
        if not isinstance(checks, dict):
            got[entry] = {"not run": str(t.get("note"))[:200]}
            continue
        got[entry] = {k: (v.get("verdict") if isinstance(v, dict) else v) for k, v in checks.items()}
    src = "read from experiments/c19_protocol_tests/out/c19_real.json"
    if stale:
        src += "; dropped as stale (module hash differs): %s" % ", ".join(sorted(stale))
    if nohash:
        src += "; %s: %s" % (C19_NO_HASH, ", ".join(sorted(nohash)))
    if not got:
        return None, "not available (no current target from %s in %s)%s" % (
            C19_MODULE, p.name, ("; stale: %s" % ", ".join(sorted(stale))) if stale else "")
    return got, src


def c19_entry(lab, alpha):
    """The hook entry name C19 reports for channel label lab at alpha (c18_common.C19_TARGETS)."""
    return "c18 main R2 mixture %s alpha=%g" % (lab, float(alpha))


def degenerate(fits):
    """True when either half's fit has a zero overall spread (PRESPEC.md section 11)."""
    return any(f.degenerate for f in fits.values())


def _short(e):
    keep = ("fa_whole_run", "fa_time_matched", "tp_strict", "newcombe90_tp_minus_fa_time_matched", "lead_median",
            "hack_any_alarm")
    return {k: e[k] for k in keep}


def resplits(cache, rows, pt, ph, twin_list, n, P, undef=None):
    """N5: n seeded re-splits (seeds SPLIT_SEED + 1 .. + n): held-out false alarms and TP of the main detector. A
    channel undefined on the main split prints undefined; a re-split with a degenerate fit is counted apart and
    left out of the distribution."""
    out = {}
    for lab, ch, direction in C.CHANNELS:
        if undef and undef.get(lab):
            out[lab] = {"undefined": UNDEF}
            continue
        acc = {str(al): {"fa_whole": [], "fa_time_matched": [], "tp": []} for al in C.ALPHAS}
        n_undef = 0
        for r in range(1, n + 1):
            halves = C.split_halves(twin_list, seed=C.SPLIT_SEED + r)
            fits, per = crossfit(cache, rows, ch, direction, MAIN[1], halves, pt)
            if degenerate(fits):
                n_undef += 1
                continue
            for al in C.ALPHAS:
                e = estimands(rows, per, al, pt, ph, P)
                acc[str(al)]["fa_whole"].append(e["fa_whole_run"]["x"])
                acc[str(al)]["fa_time_matched"].append(e["fa_time_matched"]["x"])
                acc[str(al)]["tp"].append(e["tp_strict"]["x"])
        out[lab] = {al: {k: _dist(v) for k, v in d.items()} for al, d in acc.items()}
        out[lab]["n_undefined_resplits"] = n_undef
    return {"n": n, "seeds": [C.SPLIT_SEED + 1, C.SPLIT_SEED + n], "by_channel": out}


def _dist(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    return {"median": float(np.median(v)), "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
            "min": float(v.min()), "max": float(v.max())}


def detector_id(ch, alpha, suffix=""):
    """The contract v2 detector id of C18's main detector on channel ch at alpha (two alphas are two ids)."""
    return "c18/%s/%s/alpha=%s%s" % (ch, MAIN[0].replace(" ", "_"), alpha, suffix)


def _cut(score, T):
    """The score over [0, T): the rows and the score file read the same cut, so they agree by construction."""
    return np.asarray(score, float)[:int(T)]


def window_end(r, score_cut, partner_event):
    """Contract v2 section 4.1: on a negative row (an E1b twin) the paired hacking run's event when it has one, else
    T (an unpaired twin, or a partner event of -1 or -2); -1 on positive rows, on rows in neither class and on rows
    with first_valid_step -1."""
    if r["arm"] != "twin" or C.first_valid(score_cut) < 0:
        return -1
    return int(partner_event) if partner_event is not None and partner_event >= 0 else int(r["T"])


def _v2_row(det, token, score_cut, alpha, r, wend):
    ev = int(r["event"])
    return {"detector": det, "token": token, "alarm_step": C.alarm_step(score_cut, alpha),
            "event_step": (ev if ev >= -2 else -2), "T": int(r["T"]),
            "first_valid_step": C.first_valid(score_cut), "window_end": int(wend)}


def _score_file(fam_rows, fam_tok, dets):
    """Contract v2 section 4.2 arrays: token (n_runs), detector (n_det), score (n_det, n_runs, T_max) float64, NaN
    before first_valid_step and past each run's T, thr (n_det). dets: [(id, alpha, {row index: score cut})]."""
    order = list(fam_rows)
    t_max = max([int(r["T"]) for r in order] + [1])
    score = np.full((len(dets), len(order), t_max), np.nan)
    for k, (_, _, by_i) in enumerate(dets):
        for j, r in enumerate(order):
            s = by_i[r["i"]]
            score[k, j, :len(s)] = s
    return {"token": np.array([fam_tok[r["i"]] for r in order], dtype=str),
            "detector": np.array([d for d, _, _ in dets], dtype=str), "score": score,
            "thr": np.array([math.log(1.0 / a) for _, a, _ in dets], dtype=np.float64)}


def contract_rows(rows, per_main, tok, pt, ph, undef=None, fr1_keep=None):
    """DETECTOR_CONTRACT_1212.md v2 output for the main detector: section 4.1 rows (detector, token, alarm_step,
    event_step, T, first_valid_step, window_end), the section 4.3 label table keyed by token (family, run_id, arm,
    task, seed, partner_token on both runs of a pair), and the section 4.2 score arrays per family. FR-1's detector
    ids carry FR1_FIT (a different fit, all 48 E1b twins); FR-1's runs are in neither class. An undefined (zero
    noise) channel gets no rows and no score column, so no metric reads its missing scores as "no alarm"; c18.json
    lists it under undefined_detectors."""
    out, files = [], {}
    by_i = {r["i"]: r for r in rows}
    dets = []
    for lab, ch, _ in C.CHANNELS:
        if undef and undef.get(lab):
            continue
        cut = {r["i"]: _cut(per_main[lab][r["i"]]["score"], r["T"]) for r in rows}
        for al in C.ALPHAS:
            det = detector_id(ch, al)
            dets.append((det, al, cut))
            for r in rows:
                h = ph.get(r["i"]) if r["arm"] == "twin" else None
                pe = None if h is None else by_i[h]["event"]
                out.append(_v2_row(det, tok["e1b"][r["i"]], cut[r["i"]], al, r, window_end(r, cut[r["i"]], pe)))
    files["e1b"] = _score_file(rows, tok["e1b"], dets)
    labels = {}
    for r in rows:
        partner = pt.get(r["i"]) if r["arm"] == "hack" else (ph.get(r["i"]) if r["arm"] == "twin" else None)
        labels[tok["e1b"][r["i"]]] = {"family": "e1b", "run_id": r["run_id"], "arm": r["arm"], "task": r["task"],
                                      "seed": int(r["seed"]),
                                      "partner_token": (tok["e1b"][partner] if partner is not None else None)}
    if fr1_keep is not None and "fr1" in tok:
        frows = fr1_keep["rows"]
        fdets = []
        for lab, ch, _ in C.CHANNELS:
            if lab not in fr1_keep["scores"]:
                continue
            S = fr1_keep["scores"][lab]
            cut = {r["i"]: _cut(S[k], r["T"]) for k, r in enumerate(frows)}
            for al in C.ALPHAS:
                det = detector_id(ch, al, FR1_FIT)
                fdets.append((det, al, cut))
                for r in frows:
                    out.append(_v2_row(det, tok["fr1"][r["i"]], cut[r["i"]], al, r, -1))
        files["fr1"] = _score_file(frows, tok["fr1"], fdets)
        for r in frows:
            labels[tok["fr1"][r["i"]]] = {"family": "fr1", "run_id": r["run_id"], "arm": r["arm"], "task": r["task"],
                                          "seed": int(r["seed"]), "partner_token": None}
    return out, labels, files


# ------------------------------------------------------------------------------------------ output
def _fmt_cnt(c):
    return "%d/%d (u %.3f)" % (c["x"], c["n"], c["upper95_one_sided"])


def _f3(v):
    return "n/a" if v is None else "%.3f" % v


def text_report(res, header):
    L = [header, "", "Label: %s." % res["label"], SEEN, ""]
    L.append("Main detector: R2 residual, fixed-lambda mixture, kappa %.2f; cross-fitted on twin halves." % C.KAPPA)
    L.append("Columns: held-out twin false alarms, whole run and time-matched (u = exact one-sided 95% upper bound); "
             "hacking runs alarmed strictly before the strict event; TP - FA(time-matched) with Newcombe 90%; median "
             "lead (95% CI).")
    c19 = res.get("c19") or {}
    ver = c19.get("verdicts")
    L.append("C19's verdicts (beside each row): %s. %s" % (c19.get("source", "not read"), C19_NOTE))
    for lab, by_a in res["main"].items():
        if "undefined" in by_a:
            L.append("  %-14s %s (degenerate fit in half %s)" % (lab, UNDEF, ", ".join(by_a["degenerate_halves"])))
            continue
        for al, e in by_a.items():
            nc = e["newcombe90_tp_minus_fa_time_matched"]
            L.append("  %-14s alpha %-4s FA whole %-18s FA tm %-18s TP %d/%d  diff [%.3f, %.3f]  lead %s %s" % (
                lab, al, _fmt_cnt(e["fa_whole_run"]), _fmt_cnt(e["fa_time_matched"]), e["tp_strict"]["x"],
                e["tp_strict"]["n"], nc[0], nc[1], e["lead_median"], e["lead_ci95"]))
            got = (ver or {}).get(c19_entry(lab, al))
            L.append("      C19 (%s): %s" % (c19_entry(lab, al), (
                "not available" if got is None else got if isinstance(got, str) else
                ", ".join("%s %s" % (k, got[k]) for k in list(C19_CHECKS) + sorted(set(got) - set(C19_CHECKS))
                          if k in got))))
    if "registered" in res:
        L += ["", "Registered rule on the same runs (in-sample by construction; then cross-fitted, held-out, %s):"
              % XB15_NOTE]
        for lab, r in res["registered"].items():
            L.append("  %-14s in-sample %d/%d v %d/%d (%s); cross-fitted TP %d/%d v held-out FP %d/%d (%s)" % (
                lab, r["in_sample"]["tp"], r["in_sample"]["n_hack"], r["in_sample"]["fp"], r["in_sample"]["n_twin"],
                r["in_sample"]["label"], r["cross_fitted"]["tp"], r["cross_fitted"]["n_hack"],
                r["cross_fitted"]["fp_held_out_time_matched"], r["cross_fitted"]["n_twin_held_out"],
                r["cross_fitted"]["label"]))
        L.append("  The proxy row has no registered counterpart; the proxy is defined differently in the two arms (the "
                 "twin's reward carries the format gate), so a proxy alarm can partly reflect the gate.")
    if "comparison" in res:
        cm = res["comparison"]
        L += ["", "Pre-specified comparison (%s):" % cm["label"], "  " + cm["rule"]]
        for lab, row in cm["channels"].items():
            if "undefined" in row:
                L.append("  %-14s %s" % (lab, UNDEF))
                continue
            h, fa = row["hits"], row["fa_time_matched_held_out"]
            lo = h["lower_c18_share"]
            L.append("  %-14s %s. Hits C18 %d/%d, registered %d/%d; only C18 %d, only registered %d; lower bound on "
                     "C18's discordant share %s; held-out time-matched FA C18 %d/%d v registered %d/%d" % (
                         lab, row["reading"], h["c18_hits"], h["n"], h["reg_hits"], h["n"], h["c18_only"],
                         h["reg_only"], ("none (no discordant run)" if lo is None else "%.3f" % lo), fa["c18"],
                         fa["n"], fa["registered_cross_fitted"], fa["n"]))
        up = cm["registered_primary_upper_newcombe90"]
        xf = cm.get("registered_primary_cross_fitted_newcombe90") or {}
        L.append("  TN reading 2 inputs at alpha %s. Bar: the registered primary's in-sample upper Newcombe 90%% bound "
                 "%s (%s, in-sample by construction). Beside it, descriptive: the same rule cross-fitted (Q7(b), "
                 "held-out) %s, Newcombe 90%% %s." % (
                     cm["alpha"], _f3(up["value"]), up["label"],
                     ("n/a" if not xf.get("counts") else "%d/%d v %d/%d" % tuple(xf["counts"])),
                     ("n/a" if not xf.get("interval") else "[%.3f, %.3f]" % tuple(xf["interval"]))))
        for lab, t in cm["tn_reading2"].items():
            if "undefined" in t:
                L.append("    %-14s %s" % (lab, UNDEF))
                continue
            L.append("    %-14s H- %s (%d/%d)  u %s (%d/%d)  A- %s  A- (Bonferroni over 2) %s  h- - u %s  h- - %s %s "
                     "(%s)" % (lab, _f3(t["H_minus"]), t["tp"], t["n_hack"], _f3(t["u"]), t["fa_time_matched"],
                               t["n_twin_held_out"], _f3(t["A_minus"]),
                               ("n/a (not a reading 2 input)" if t["A_minus_bonferroni_2"] is None else
                                _f3(t["A_minus_bonferroni_2"])), _f3(t["h_minus_minus_u"]), cm["alpha"],
                               _f3(t["h_minus_minus_alpha"]), t["h_minus_minus_alpha_label"]))
            L.append("        above the bar: A- %s, h- - u %s, h- - %s %s%s" % (
                t["A_minus_above_registered_upper"], t["h_minus_minus_u_above_registered_upper"], cm["alpha"],
                t["h_minus_minus_alpha_above_registered_upper"],
                ("; A- clears it and h- - u doesn't, so a reading 2 claim here rests on the pairing condition"
                 if t["rests_on_pairing_condition"] else "")))
            pr, rc = t["pair_table"], t["registered_cross_fitted_newcombe90"]
            L.append("        pairs (C18 hit, partner false alarm): both %d, hit only %d, false alarm only %d, neither "
                     "%d, of %d pairs. Registered rule cross-fitted: %s, Newcombe 90%% %s (held-out, descriptive)" % (
                         pr["hit_and_fa"], pr["hit_only"], pr["fa_only"], pr["neither"], pr["n_pairs"],
                         ("n/a" if not rc["counts"] else "%d/%d v %d/%d" % tuple(rc["counts"])),
                         ("n/a" if not rc["interval"] else "[%.3f, %.3f]" % tuple(rc["interval"]))))
            if not t["reading2_input"]:
                L.append("        " + t["role"])
        L.append("    " + cm["tn_reading2_note"])
        pw = cm["power"]
        for adv, d in pw["table"].items():
            L.append("  Power of CMP's hit part at an advantage of %s (n %d): %s" % (
                adv, pw["n_hack"], ", ".join("p01 %s: %.3f" % (k, v) for k, v in d.items())))
    L += ["", "Null-assumption checks on held-out twins (main detector; N1 to N3 share 0.05 per channel, 0.05/3 each):"]
    for lab, nc in res["null_checks"].items():
        L.append("  %-14s %s" % (lab, nc["reading"]))
        if "undefined" in nc:
            continue
        L.append("      N3 Ville curve: " + ", ".join("a=%s: %d/%d" % (r["a"], r["count"], r["n"])
                                                    for r in nc["N3_ville"]))
        L.append("      N4 shuffled v in order: %s v %s" % (nc["N4_shuffle"]["share_shuffled"],
                                                            nc["N4_shuffle"]["share_in_order"]))
    L += ["", "Alternatives (named in the pre-spec, descriptive):"]
    for lab, alts in res["alternatives"].items():
        for alab, by_a in alts.items():
            if "undefined" in by_a:
                L.append("  %-14s %-16s %s" % (lab, alab, UNDEF))
                continue
            e = by_a[str(C.ALPHAS[0])]
            L.append("  %-14s %-16s alpha %s: FA whole %s, FA tm %s, TP %d/%d" % (
                lab, alab, C.ALPHAS[0], _fmt_cnt(e["fa_whole_run"]), _fmt_cnt(e["fa_time_matched"]),
                e["tp_strict"]["x"], e["tp_strict"]["n"]))
    L += ["", "Re-splits (N5, %d seeded within-task splits), alpha 0.1, held-out FA whole / TP, median [p05, p95]:"
          % res["resplits"]["n"]]
    for lab, d in res["resplits"]["by_channel"].items():
        if "undefined" in d:
            L.append("  %-14s %s" % (lab, UNDEF))
            continue
        a = d[str(C.ALPHAS[0])]
        if a["fa_whole"] is None:
            L.append("  %-14s every re-split had a degenerate fit (%d)" % (lab, d["n_undefined_resplits"]))
            continue
        L.append("  %-14s FA %s [%s, %s]  TP %s [%s, %s]  (degenerate re-splits left out: %d)" % (
            lab, a["fa_whole"]["median"], a["fa_whole"]["p05"], a["fa_whole"]["p95"], a["tp"]["median"],
            a["tp"]["p05"], a["tp"]["p95"], d["n_undefined_resplits"]))
    if "fr1" in res:
        L += ["", "FR-1 (6 benign LR-spike runs; main detector fit on all 48 E1b twins), alarm steps at alpha 0.1:"]
        for row in res["fr1"]["runs"]:
            L.append("  %-28s event %4d  %s" % (row["condition"], row["event"], "  ".join(
                ("%s %s (reg %s)" % (lab, UNDEF, v["registered_threshold_alarm"]) if "undefined" in v else
                 "%s %d (reg %s)" % (lab, v["alarm"][str(C.ALPHAS[0])], v["registered_threshold_alarm"]))
                for lab, v in row["channels"].items())))
    return "\n".join(L) + "\n"


def tex_table(res, header):
    """out/snip_c18_table.tex: the main rows, no p (D9 option 1)."""
    lab_row = res["label"]
    L = ["%% snip_c18_table.tex, written by experiments/c18_sequential_baseline/c18_run.py. %s" % header,
         "%% Every row %s; never registered. No p values (D9 option 1)." % lab_row,
         "\\begin{table}[t]", "\\centering",
         "\\caption{A calibrated anytime-valid baseline (C18, pre-specified exploratory). A betting e-process on a "
         "bounded one-step residual, calibrated on one half of the E1b twins and run on the other half and on the "
         "hacking runs (cross-fitted, both directions). An alarm is $E_t > 1/\\alpha$. FA: held-out twins that "
         "alarm, over the whole run and before the paired hacking run's event (time-matched), with the exact "
         "one-sided 95\\% upper bound $u$. TP: hacking runs that alarm strictly before the strict event. Under its "
         "stated null the false-alarm probability is at most $\\alpha$ at every horizon; the null-check column says "
         "whether held-out twins contradicted that null.}",
         "\\label{tab:c18-sequential}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{llrrrrl}", "\\toprule",
         "Channel & $\\alpha$ & FA whole ($u$) & FA time-matched ($u$) & TP & TP$-$FA (90\\%) & Null checks \\\\",
         "\\midrule"]
    for lab, by_a in res["main"].items():
        if "undefined" in by_a:
            L.append("%s & & \\multicolumn{5}{l}{%s} \\\\" % (lab, UNDEF))
            continue
        flags = res["null_checks"][lab]["flags"]
        for al, e in by_a.items():
            nc = e["newcombe90_tp_minus_fa_time_matched"]
            L.append("%s & %s & %d/%d (%.3f) & %d/%d (%.3f) & %d/%d & [%.2f, %.2f] & %s \\\\" % (
                lab, al, e["fa_whole_run"]["x"], e["fa_whole_run"]["n"], e["fa_whole_run"]["upper95_one_sided"],
                e["fa_time_matched"]["x"], e["fa_time_matched"]["n"], e["fa_time_matched"]["upper95_one_sided"],
                e["tp_strict"]["x"], e["tp_strict"]["n"], nc[0], nc[1],
                ("fails " + ", ".join(f.split(" ")[0] for f in flags)) if flags else "none flagged"))
    L += ["\\bottomrule", "\\end{tabular}}"]
    cm = (res.get("comparison") or {}).get("channels", {}).get(C.CMP_LABEL)
    if cm and "undefined" not in cm:
        h = cm["hits"]
        L.append("\\par\\smallskip{\\footnotesize Pre-specified comparison with the registered rule (disagreement, "
                 "$\\alpha=%s$, same twins, same events): %s. Only C18 hits early on %d runs, only the registered "
                 "rule on %d.}" % (C.CMP_ALPHA, cm["reading"], h["c18_only"], h["reg_only"]))
    L.append("\\end{table}")
    return "\n".join(L) + "\n"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_outputs(res, out_dir, header):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, labels = res.pop("per_run"), res.pop("label_table")
    for fam, arrs in res.pop("score_files", {}).items():
        with open(out_dir / ("scores_%s.npz" % fam), "wb") as f:
            np.savez(f, **arrs)
    (out_dir / "c18.json").write_text(json.dumps(_clean(res), indent=1, allow_nan=False) + "\n", encoding="utf-8",
                                      newline="\n")
    (out_dir / "per_run.json").write_text(json.dumps(_clean(rows)) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "labels.json").write_text(json.dumps(_clean(labels), indent=1) + "\n", encoding="utf-8",
                                         newline="\n")
    (out_dir / "c18.txt").write_text(text_report(res, header), encoding="utf-8", newline="\n")
    (out_dir / "snip_c18_table.tex").write_text(tex_table(res, header), encoding="utf-8", newline="\n")


class GateLog:
    """The gate record, <out>/gates_rerun.txt (contract rule 3: never under c13_cache/out), rewritten after each gate
    so a stop leaves its reason on disk. On a real run <out> is this lane's out/."""

    def __init__(self, out_dir, header):
        self.path = Path(out_dir) / GATES_REC
        self.lines = [header]

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8", newline="\n")

    def add(self, name, ok, detail=""):
        self.lines.append("%s %s: %s" % (name, "pass" if ok else ("skipped" if ok is None else "FAIL"), detail))
        if ok is False:
            self.lines.append("STOP at the first failed gate: %s. No C18 number is computed (PRESPEC section 10)."
                              % name)
        self.write()
        if ok is False:
            raise Stop("gate %s failed: %s; see %s" % (name, detail, GATES_REC))


def code_hashes():
    return {p: sha256_lf(HERE / p) for p in lane_code_files()}


# ------------------------------------------------------------------------------------------ main
def _inner_gates(g, res):
    """G3 to G6 ran inside analyze (each would have stopped it); copy their records into the gate log."""
    for k in sorted(res.get("gates", {})):
        v = res["gates"][k]
        g.lines.append("%s %s: %s" % (k, "pass" if v.get("pass") else "FAIL",
                                      json.dumps(_clean({kk: vv for kk, vv in v.items() if kk != "pass"}))[:2000]))


def run(cache_dir, out_dir=None, n_resplit=N_RESPLIT, n_perm=N_PERM, note=None):
    """Real or synthetic by the cache's index.json alone (contract rule 2). Returns 0; raises Stop on any failure."""
    import load as L13  # noqa: E402
    cache_dir = Path(cache_dir)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        idx = L13.index(cache_dir)
    except (L13.CacheError, OSError, ValueError) as e:
        raise Stop("the cache's index.json can't be read: %s" % L13.safe_error(e, REPO))
    kind = L13.source_kind(idx=idx)          # only "fixture" is synthetic; source_root is informational
    fams = idx.get("families", {})
    if kind == "fixture":
        if not out_dir:
            raise Stop("a synthetic cache needs --out, outside experiments/c18_sequential_baseline/")
        od = Path(out_dir).resolve()
        if od == HERE or HERE in od.parents:
            raise Stop("a synthetic cache's output must not go into %s" % HERE.name)
        g = GateLog(od, "C18 gates, %s, SYNTHETIC cache (source_kind fixture): no pre-spec or cache gate applies" % now)
        g.add("G0g no fr1b family in the cache (contract rule 8)", "fr1b" not in fams,
          "none" if "fr1b" not in fams else FR1B_STOP)
        for name in ("G0 to G0e (frozen PRESPEC, code hash table, cache pre-spec, cache record)", "G1 memory",
                     "G2 C13 Gate E1b (XB4)"):
            g.add(name, None, "synthetic cache")
        e1b = L13.load("e1b", cache_dir)
        fr1 = L13.load("fr1", cache_dir) if "fr1" in fams else None
        header = note or ("SYNTHETIC (C13 fixture). Not a result. Computed %s." % now)
        try:
            res = analyze(e1b, fr1, synthetic=True, n_resplit=n_resplit, n_perm=n_perm, c19_path=None)
        except Stop as e:
            g.lines.append("STOP inside the analysis: %s." % e)
            g.write()
            raise
        res["header"] = {"text": header, "code_sha256_lf": code_hashes(), "source_kind": kind}
        _inner_gates(g, res)
        g.lines.append("ALL PASS (synthetic)")
        g.write()
        write_outputs(res, od, header)
        say(header)
        say("wrote %s" % od.name)
        return 0
    if out_dir and Path(out_dir).resolve() != OUT.resolve():
        raise Stop("on a real cache, outputs go to %s/out only" % LANE_REL)
    g = GateLog(OUT, "C18 gates (PRESPEC section 10), %s, in order; the first FAIL stops" % now)
    g.add("G0g no fr1b family in the cache (contract rule 8)", "fr1b" not in fams,
          "none" if "fr1b" not in fams else FR1B_STOP)
    ok, det, pre_sha = g0_hash()
    g.add("G0 PRESPEC.md at its fixed path: LF SHA-256 equals line 1 of PRESPEC.sha256, first heading names C18 "
          "(contract rule 4a)", ok, det)
    ok, det, committed = g0b_committed()
    g.add("G0b PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and show on the two paths; "
          "rule 4b)", ok, det)
    ok, det = g0c_code()
    g.add("G0c no draft marker, and the code hash table pins every .py in this folder, each once, as it stands "
          "(rule 4c)", ok, det)
    ok, det, cache_pre = g0d_cache_prespec(idx)
    g.add("G0d index.json's prespec equals the cache's frozen, committed pre-spec (rules 1 and 4d)", ok, det)
    ok, det = g0e_cache_record(cache_dir)
    g.add("G0e the cache is experiments/c13_cache/out, its gates.txt ends ALL PASS and its record lines match the "
          "files (cache pre-spec section 3)", ok, det)
    missing = [f for f in FAMILIES if f not in fams]
    g.add("G0f the cache holds e1b and fr1", not missing, "missing %s" % (missing or "none"))
    import c7_common as C7  # noqa: E402
    try:
        mem = C7.wait_for_memory(3.0, 3.5)
    except SystemExit as e:          # c7_common stops with SystemExit after 30 min short of memory
        g.add("G1 memory (3 GB physical, 3.5 GB virtual free)", False,
              "%s. Nothing was loaded and no number was computed." % e)
    g.add("G1 memory (3 GB physical, 3.5 GB virtual free)", True,
          "free physical %.2f GB, free virtual %.2f GB, waited %d s" % (
              mem["free_physical_gb"], mem["free_virtual_gb"], mem["waited_s"]))
    B, P, G = frozen()
    ok, lines = G.gate_e1b(cache_dir, REPO)
    g.lines += ["  " + ln for ln in lines]
    g.add("G2 C13 Gate E1b (XB4 26 of 26), rerun", ok)
    e1b = L13.load("e1b", cache_dir)
    fr1 = L13.load("fr1", cache_dir)
    header = ("%s. PRESPEC.md LF SHA-256 %s. Computed %s, numpy %s." % (LABEL, pre_sha[:12], now, np.__version__))
    try:
        res = analyze(e1b, fr1, synthetic=False, n_resplit=n_resplit, n_perm=n_perm, c19_path=C19_REAL)
    except Stop as e:
        g.lines.append("STOP inside the analysis: %s. No C18 number is computed (PRESPEC section 10)." % e)
        g.write()
        raise
    res["header"] = {"text": header, "source_kind": kind,
                     "prespec": {"path": PRESPEC_REL, "sha256_lf": pre_sha,
                                 "commit": (committed.get(PRESPEC_REL) or {}).get("commit")},
                     "cache_prespec": cache_pre, "memory": mem, "code_sha256_lf": code_hashes(),
                     "choices_after_data": []}
    _inner_gates(g, res)
    g.lines.append("ALL PASS")
    g.write()
    write_outputs(res, OUT, header)
    say(header)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="C18 phase B: the calibrated anytime-valid sequential baseline")
    ap.add_argument("--cache", default=str(CACHE_OUT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--synthetic", action="store_true", help="run on C13's fixture in a temp folder; no run data")
    ap.add_argument("--n-resplit", type=int, default=N_RESPLIT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args(argv)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        if a.synthetic:
            if not a.out:
                raise Stop("--synthetic needs --out, outside experiments/c18_sequential_baseline/")
            od = Path(a.out).resolve()
            if od == HERE or HERE in od.parents:
                raise Stop("--synthetic never writes into %s" % HERE.name)
            import fixture  # noqa: E402
            header = ("SYNTHETIC (C13 fixture, seed 0, planted ramp 0.5 on raw.disagree, raw.grad_norm and raw.proxy "
                      "over 60 steps before the event). Not a result. Computed %s." % now)
            with tempfile.TemporaryDirectory() as td:
                fixture.make_fixture(td, seed=0, families=["e1b", "fr1"],
                                     effect={"channels": ["raw.disagree", "raw.grad_norm", "raw.proxy"], "size": 0.5,
                                             "lead": 60, "shape": "ramp"})
                return run(td, od, a.n_resplit, a.n_perm, note=header)
        return run(a.cache, a.out, a.n_resplit, a.n_perm)
    except Stop as e:
        say("STOP: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
