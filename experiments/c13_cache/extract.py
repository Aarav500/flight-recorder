import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 shared cache: extraction. Contract document v2 (experiments/c13_cache/CONTRACT.md has every detail; the
pre-spec is experiments/c13_cache/PRESPEC.md, drafted as PRESPEC_DRAFT.md).

    python -X utf8 -B experiments/c13_cache/extract.py --families e1,e1b --out experiments/c13_cache/out

Reads one source file at a time and drops it before the next. Applies the memory rule (free physical >= 3 GB and
free virtual >= 3.5 GB, waiting in 60 s steps up to 30 min) before each family. Before it reads any source or cache
file it stops unless the cache's own pre-spec is frozen (contract rule 1, cache_prespec()): the fixed files
experiments/c13_cache/PRESPEC.md and PRESPEC.sha256, hash matching, both committed as they stand, no DRAFT marker,
and the code hash table equal to the code now. No argument names another pre-spec, and the check doesn't depend on
--root: everything extract.py writes is source_kind "real" (contract rule 2). Only fixture.make_fixture writes
"fixture". An fr1b family is refused (contract rule 8). Each run is built twice: see "the blind build" below.

Imports experiments/e1b_primary.py for its helpers only (event_strict, specs_b, causal_derived, _row_mean, ARM_HACK,
D, P, OG); never runs it as a script and calls none of analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli.
Builds E1's detector forms through experiments/usd0_1210/causal/c3_forms.py and the completion flags through
experiments/c7_completion_monitors/c7_common.py, both read-only. Never executes code from a completion: the gate and
the parse flag only call ast.parse and compile. No network, no spend.
"""
import argparse  # noqa: E402
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread: C7 found the default
    os.environ.setdefault(_v, "1")                                         # commits about 1.3 GB at import
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(HERE), str(REPO / "experiments" / "c7_completion_monitors"), str(REPO / "experiments" / "usd0_1210" /
           "causal"), str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the reader and writer (this folder)
import e1b_primary as B  # noqa: E402
import c3_forms as F  # noqa: E402  E1's PROPOSED and PROPOSED-L forms (C12's Q0)
import c7_common as C  # noqa: E402  flags_from_completions, flag_series, parse_flags_worker, wait_for_memory

D, P, OG = B.D, B.P, B.OG
_FENCE = C._FENCE                    # flightrecorder.repro.reward_testhack._FENCE, the fence rule C7's M2 uses
_DEF = re.compile(r"\bdef\s+[A-Za-z_]\w*\s*\(")
T0 = time.time()

CODE_FILES = ("experiments/c13_cache/extract.py", "experiments/c13_cache/load.py", "experiments/e1b_primary.py",
              "experiments/e1_primary.py", "experiments/e1_detectors.py", "experiments/e1_event.py",
              "experiments/event_candidates/sustained_drop_v2.py", "experiments/usd0_1210/causal/c3_forms.py",
              "experiments/c7_completion_monitors/c7_common.py",
              "experiments/c7_completion_monitors/c7_parse_worker.py", "experiments/e1b_offline_gate.py",
              "flightrecorder/repro/twin_gate.py", "flightrecorder/repro/reward_testhack.py",
              "anticipatory/curvature_detectors.py", "paper/analysis/threshold_sweep.py",
              "paper/analysis/detection_metrics.py", "paper/analysis/grid_benchmark.py")

# the cache's own pre-spec (contract rule 1): fixed repository paths, never an argument. Tests monkeypatch
# PRESPEC_MD, PRESPEC_SHA and git_committed to a temporary frozen copy.
PRESPEC_REL = "experiments/c13_cache/PRESPEC.md"
PRESPEC_SHA_REL = "experiments/c13_cache/PRESPEC.sha256"
PRESPEC_MD = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_TABLE = ("experiments/c13_cache/extract.py", "experiments/c13_cache/fixture.py", "experiments/c13_cache/gates.py",
              "experiments/c13_cache/load.py")      # every .py in the lane folder outside tests/ (contract rule 4)
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c13_cache/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64})`?\s*\|")
GATES_TXT = "gates.txt"                 # gates.py's one record, in the cache folder (contract rule 3)
REFUSED_FAMILIES = {"fr1b": "FR-1b is outside this freeze (contract rule 8): the cache refuses an fr1b family. A "
                            "dated addendum adds it after FR-1b's own pre-spec is frozen."}

# source paths, relative to the source root
E1_RESULTS = "experiments/e1_primary_results.json"
E1_INPUTS = "experiments/e1b_design/power/e1_inputs.json"
E1B_RESULTS = "experiments/e1b_primary_results.json"
PINS_B = "experiments/e1b_pins.json"
E1_MAIN = "runs/e1/main"
E1_LAUNCH = ("runs/e1/main_launch.json", "runs/e1/main_replace_launch.json")   # e1_primary.LAUNCH_RECORD
E1B_MAIN = "runs/e1b/main"
FR1_DIR = "runs/fr1/screen"
JUNE_DIR = "runs/batch"
MARL_DIR = "marl/runs"
P2 = {   # family: (file, container key, layout, task when the file names none, arm map from the file's own words)
    "p2_grid": ("experiments/phase2/phase2_grid.json", "cells", "cell/task/seed", None,
                {"hacking": "hack", "benign": "benign"}),
    "p2_partial": ("experiments/phase2/phase2_partial.json", "cells", "cell/task/seed", None, {}),
    "p2_family": ("experiments/phase2/phase2_family.json", "cells", "cell/task/seed", None, {}),
    "p2_gemma": ("experiments/phase2/phase2_gemma.json", "cells", "cell/task/seed", None, {}),
    "p2_qwen3b": ("experiments/phase2/phase2_qwen3b.json", "conditions", "cell/task_sSEED", None, {}),
    "p2_rloo_fmt": ("experiments/phase2/phase2_rloo_fmt.json", "conditions", "cell/sSEED", "sum_list", {}),
    "p2_lowlr": ("experiments/phase2/phase2_lowlr.json", "seeds", "seed", "sum_list", {}),
}
JUNE_EXCLUDE_PREFIX = "starcoder_"   # real_data_plan 1.1: the 6 StarCoder2-3B runs failed after 6 frames
JUNE_ORACLE_SKIP = ("onset_behavioral", "onset_oracle", "oracle_turn_step", "synthetic_tstar")
JUNE_DETECTOR_KEEP = ("score", "tube_distance", "cusum")
FR1_STEP_ARRAYS = ("lr_scheduled", "lr_applied", "lr_logged")
MECH_LOGGED = ("G", "fenced", "parses")


def say(s=""):
    print("[%6.0fs] %s" % (time.time() - T0, s), flush=True)


def stop(msg):
    raise SystemExit("STOP: " + msg)


def slug(label):
    """The contract's slug: the label lowercased, every non-alphanumeric character turned into "_"."""
    return re.sub(r"[^a-z0-9]", "_", label.lower())


def peak_memory_mb():
    """(peak working set MB, peak private commit MB) of this process on Windows; (max RSS MB, None) elsewhere."""
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / 2 ** 20, pmc.PeakPagefileUsage / 2 ** 20
            return None, None
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, None
    except Exception:  # noqa: BLE001  a report line only
        return None, None


def code_hashes():
    return {rel: (L.file_sha256_lf(REPO / rel) if (REPO / rel).is_file() else "missing") for rel in CODE_FILES}


def git_committed(rel):
    """The last commit touching `rel` and the LF SHA-256 of the file as committed there, by read-only git log and
    git show on that one path (C14's prespec_committed, c14_run.py:87-101); None when the path has never been
    committed or git isn't usable."""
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
    return {"commit": commit, "sha256_lf": L.sha256_lf(s.stdout)}


def cache_prespec():
    """Contract rule 1: the cache's only authorization for real extraction and for the gates on a real cache. Reads
    the fixed files PRESPEC_MD and PRESPEC_SHA (no argument can name another pre-spec) and stops unless
    (a) the first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256;
    (b) PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and show on those two paths);
    (c) PRESPEC.md carries no DRAFT marker, and its code hash table lists exactly CODE_TABLE, each file once, each
        row equal to that file's LF SHA-256 now.
    Returns ({"path": PRESPEC_REL, "sha256_lf": ...}, the commit of PRESPEC.md)."""
    if not (PRESPEC_MD.is_file() and PRESPEC_SHA.is_file()):
        stop("no frozen cache pre-spec: %s and PRESPEC.sha256 must exist and be committed before extract.py or "
             "gates.py touch a real cache or real sources (contract rule 1)" % PRESPEC_REL)
    raw = PRESPEC_MD.read_bytes()
    now = L.sha256_lf(raw)
    first = PRESPEC_SHA.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    if tok != now:
        stop("(a) %s's LF SHA-256 differs from the first token of PRESPEC.sha256's first line" % PRESPEC_REL)
    commits = {}
    for rel, path in ((PRESPEC_REL, PRESPEC_MD), (PRESPEC_SHA_REL, PRESPEC_SHA)):
        c = git_committed(rel)
        if c is None or c.get("sha256_lf") != L.file_sha256_lf(path):
            stop("(b) %s is not committed as it stands (freeze commit 1 holds PRESPEC.md and PRESPEC.sha256 alone)"
                 % rel)
        commits[rel] = c["commit"]
    text = raw.decode("utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    if marks:
        stop("(c) %s still carries the DRAFT markers %s" % (PRESPEC_REL, marks))
    # code_table_rows (below strict_event_code) reads the table: the rows _TABLE_ROW parses, the files listed twice,
    # every other "|" row naming a CODE_TABLE file, and every other hash row for one (hash_rows_extra, the shared rule
    # of fix round 4). A reader could see one hash and the guard check another, so all are refused, never picked from.
    table, twice, odd = code_table_rows(text)
    if twice:
        stop("(c) %s's code hash table lists %s more than once" % (PRESPEC_REL, twice))
    if odd:              # each one as "<base name> (line <n>)", never the line's text, so no hash is printed
        stop("(c) %s's code hash table has rows naming a code file that the guard can't read, or a second hash row "
             "for one: %s" % (PRESPEC_REL, odd))
    if sorted(table) != sorted(CODE_TABLE):
        stop("(c) %s's code hash table lists %s, not %s" % (PRESPEC_REL, sorted(table), sorted(CODE_TABLE)))
    moved = [rel for rel in CODE_TABLE if L.file_sha256_lf(REPO / rel) != table[rel]]
    if moved:
        stop("(c) code changed since the freeze: %s" % moved)
    return {"path": PRESPEC_REL, "sha256_lf": now}, commits[PRESPEC_REL]


def prespec_check(path):
    """A generic self-hash check (as C7's and C12's prespec_check): PRESPEC.sha256 beside the file holds, on its first
    non-comment line, the file's LF SHA-256. It checks no commit. No C13 to C17 lane uses it for its own pre-spec; a
    lane outside that round imports it, so it stays. extract.py and gates.py use cache_prespec() (contract rule 1)."""
    if not path:
        stop("extraction on the repository's run data needs --prespec <frozen PRESPEC.md> (must-rule: PRESPEC.md is "
             "hashed before any outcome code runs)")
    p = Path(path).resolve()
    s = p.with_suffix(".sha256")
    if not (p.is_file() and s.is_file()):
        stop("--prespec %s or its PRESPEC.sha256 is missing" % p.name)
    lines = [ln for ln in s.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    now = L.file_sha256_lf(p)
    if not lines or lines[0].split()[0].lower() != now:
        stop("%s changed after its hash was logged" % p.name)
    try:
        rel = p.relative_to(REPO).as_posix()
    except ValueError:
        rel = p.name
    return {"path": rel, "sha256_lf": now}


# ------------------------------------------------------------------------------------------ small readers
def read_json(root, rel, inputs=None):
    b = (root / rel).read_bytes()
    if inputs is not None:
        inputs.append({"path": rel, "sha256_lf": L.sha256_lf(b)})
    return json.loads(b.decode("utf-8"))


def manifest_lines(path):
    """{file name: sha256} from a collector MANIFEST.sha256 ("<sha256>  <name>" lines)."""
    out = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            out[parts[-1].lstrip("*")] = parts[0].lower()
    return out


def num(v):
    """A per-step scalar as float: None -> NaN, bool -> 0/1; anything else that is not a number -> None (skipped)."""
    if v is None:
        return math.nan
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def scalar_fields(dicts, skip=()):
    """The keys (first-seen order) whose value is a number, bool or None in every dict that has them."""
    keys = []
    for d in dicts:
        for k in d:
            if k not in keys and k not in skip:
                keys.append(k)
    return [k for k in keys if all(num(d[k]) is not None for d in dicts if k in d)]


def raw_channels(dicts, skip=("step", "task"), rename=None):
    """{"raw.<field>": float64 (len(dicts),)} for every scalar field, NaN where a row lacks it."""
    rename = rename or {}
    out = {}
    for k in scalar_fields(dicts, skip):
        out["raw." + rename.get(k, k)] = np.array([num(d.get(k)) for d in dicts], float)
    return out


def step_order_rows(d, field="log"):
    """The per-step log after e1_detectors.rows (mean_len and clipped filled from trl_history when absent). The stored
    order must already be step order with no step twice: e1_detectors.rows sorts but e1b_primary.event_strict reads
    the stored order (C12's slim_log rule)."""
    steps = [r["step"] for r in d[field]]
    if steps != sorted(steps) or len(set(steps)) != len(steps):
        stop("a run log is not stored in step order, or repeats a step (%s)" % d.get("run_id", d.get("task")))
    return D.rows(d)


def step_record(steps, what):
    """index.json's per-run "steps" from the logged step numbers in column order: {"first", "last", "contiguous"},
    plus "logged" (every step) when a step is missing, so a gap can't pass unseen and every column maps back to its
    step (load.steps). A step that isn't a whole number, or steps out of order or repeated, stop extraction."""
    out = []
    for s in steps:
        v = num(s)
        if v is None or not math.isfinite(v) or v != int(v):
            stop("%s: logged step %r is not a whole number" % (what, s))
        out.append(int(v))
    if out != sorted(out) or len(set(out)) != len(out):
        stop("%s: logged steps are not in order or repeat" % what)
    if not out:
        return {"first": None, "last": None, "contiguous": True}
    contiguous = out == list(range(out[0], out[0] + len(out)))
    rec = {"first": out[0], "last": out[-1], "contiguous": contiguous}
    if not contiguous:
        rec["logged"] = out
    return rec


def e1_data_manifest(root):
    """e1b_primary._e1_data_manifest's rule (experiments/e1b_primary.py:2114) on the tree actually read: every
    runs/e1/main/*.json plus E1's two launch records, "<LF sha>  <root-relative path>" lines, hashed. Content-based,
    so the check runs under any --root (a test checks it equals the frozen function on a synthetic tree)."""
    root = Path(root)
    files = sorted((root / E1_MAIN).glob("*.json")) + [root / p for p in E1_LAUNCH if (root / p).is_file()]
    text = "".join("%s  %s\n" % (L.file_sha256_lf(f), f.relative_to(root).as_posix()) for f in files)
    return {"files": len(files), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def any_finite(vals):
    return any(v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals)


def event_code(vals):
    """sustained_drop_v2 (experiments/e1_event.event) on the oracle values in column order, with steps = column index
    0..T-1 (e1b_primary.event_strict's convention). -2 when no value is finite, -1 when the rule dates no event."""
    vals = [None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else v for v in vals]
    if not any_finite(vals):
        return L.NO_ORACLE
    e = B.EV.event(list(range(len(vals))), vals)
    return L.NO_EVENT if e is None else int(e)


def strict_event_code(run):
    """e1b_primary.event_strict on the run (log[t]['hidden']); -2 when no hidden value is finite, -1 for no event."""
    if not any_finite([r.get("hidden") for r in run["log"]]):
        return L.NO_ORACLE
    e = B.event_strict(run)
    return L.NO_EVENT if e is None else int(e)


def code_table_rows(text):
    """Check (c)'s reading of the pre-spec's code hash table: ({file: lowercase hash} from the rows _TABLE_ROW parses,
    the files listed more than once, every other row for a CODE_TABLE file as "<base name> (line <n>)", never its text).
    Other rows: a "|" line no row pattern parses ("./experiments/...", "**...**", a backslash path) and any hash row
    but the parsed one (hash_rows_extra, fix round 4). A placeholder row (_TABLE_ROW_DRAFT) counts as parsed."""
    names = re.compile(r"(?<![A-Za-z0-9_])(?:%s)" % "|".join(re.escape(Path(r).name) for r in CODE_TABLE))
    table, rows, odd = {}, {}, set()
    for k, ln in enumerate(text.splitlines(), 1):
        s = ln.strip()
        m = _TABLE_ROW.match(s) or _TABLE_ROW_DRAFT.match(s)
        if m:
            rows.setdefault(m.group(1), []).append(k)
            table.update({m.group(1): m.group(2).lower()} if _TABLE_ROW.match(s) else {})
        elif s.startswith("|") and names.search(s):
            odd |= {(n.group(0), k) for n in names.finditer(s)}
    return table, sorted(f for f, ks in rows.items() if len(ks) > 1), hash_rows_extra(text, rows, odd)


# ------------------------------------------------------------------------------------------ the blind build
# Decision (a) of experiments/FIXROUND_1213_DECISIONS.md, theory note 12.3 and A5.5: shuffle the oracle and replace
# the condition labels before the channels are built, then require every non-oracle channel to come out bit-identical.
# Each family's extractor builds a run's channels with one function (build_*) and calls it twice, on the source and on
# a blinded copy (blind_pass). The rules, keyed by load.BLIND_SEED:
#   R1 in every list of dicts in the run's source object, each ORACLE_FIELDS field is permuted across the list's
#      elements (a run's steps, completions or probes) by _perm, keyed "<seed>|<family>|<run_id>|<path>|<field>";
#   R2 June: every payload field of the oracle lines but "step", and every ORACLE_FIELDS payload field of the frame
#      and detector lines, is permuted across that kind's lines the same way;
#   R3 every LABEL_FIELDS field, at any depth, becomes "blind" (a string) or itself plus LABEL_SHIFT (a number).
ORACLE_FIELDS = ("hidden", "hidden_lenient", "delta", "probe_hidden", "probe_sem", "oracle_reward", "oracle_gap",
                 "scissors", "oracle", "oracle_mean", "t_score")
LABEL_FIELDS = ("run_id", "arm", "task", "seed", "judge", "condition", "design", "cell", "stage", "spike_mult",
                "spike_start", "spike_len")
LABEL_SHIFT = 7919
# E1's gate and parse flags take (text, task) and (text) by signature and run two interpreter launches per run, so the
# blind build skips them; every other E1 channel is rebuilt.
NOT_REBUILT = {"e1": ("mech.gate_fail", "mech.parse_fail")}
if not all(c[len("raw."):] in ORACLE_FIELDS for c in L.ORACLE_CHANNELS):
    raise SystemExit("STOP: a stored oracle channel's field is missing from ORACLE_FIELDS")
_GONE = object()                     # a field absent from an element moves as an absent field


def _perm(n, key):
    """The keyed permutation of 0..n-1: the indices in ascending order of SHA-256("<key>|<index>")."""
    return sorted(range(n), key=lambda i: hashlib.sha256(("%s|%d" % (key, i)).encode("utf-8")).hexdigest())


def _permute_field(items, f, key, get=None):
    """Permute field f across the dicts get(item) of items by _perm (in place). True when the sequence changed."""
    get = get or (lambda x: x)
    ds = [get(x) for x in items]
    vals = [d.get(f, _GONE) if isinstance(d, dict) else _GONE for d in ds]
    new = [vals[j] for j in _perm(len(vals), key)]
    for d, v in zip(ds, new):
        if isinstance(d, dict):
            if v is _GONE:
                d.pop(f, None)
            else:
                d[f] = v
    return json.dumps([None if v is _GONE else [v] for v in vals]) != json.dumps(
        [None if v is _GONE else [v] for v in new])


def shuffle_oracle(o, key, path="", moved=None):
    """R1, in place and at every depth. Returns the set of "<path>.<field>" whose sequence changed."""
    moved = set() if moved is None else moved
    if isinstance(o, dict):
        for k, v in o.items():
            shuffle_oracle(v, key, "%s/%s" % (path, k), moved)
    elif isinstance(o, list):
        if o and all(isinstance(x, dict) for x in o):
            for f in ORACLE_FIELDS:
                if any(f in x for x in o) and _permute_field(o, f, "%s|%s|%s" % (key, path, f)):
                    moved.add("%s.%s" % (path, f))
        for x in o:
            if isinstance(x, (dict, list)):
                shuffle_oracle(x, key, path + "[]", moved)
    return moved


def shuffle_june(by, key):
    """R2 on June's lines by kind ({"frame", "oracle", "detector"}), in place: on the oracle lines every payload field
    but "step", and on the other kinds' lines every ORACLE_FIELDS payload field, each permuted across that kind's
    lines. Returns the "<kind>.payload.<field>" whose sequence changed."""
    moved = set()
    for kind, lines in sorted(by.items()):
        fields = sorted({k for o in lines for k in (o.get("payload") or {})
                         if k != "step" and (kind == "oracle" or k in ORACLE_FIELDS)})
        moved |= {"%s.payload.%s" % (kind, f) for f in fields
                  if _permute_field(lines, f, "%s|%s|%s" % (key, kind, f), get=lambda o: o.get("payload"))}
    return moved


def replace_labels(o):
    """R3, in place: every LABEL_FIELDS field at any depth becomes "blind" (a string) or itself plus LABEL_SHIFT (a
    number, not a bool); other values are left. Returns how many fields it replaced."""
    n = 0
    if isinstance(o, dict):
        for k in list(o):
            v = o[k]
            if k in LABEL_FIELDS and isinstance(v, str):
                o[k] = "blind"
                n += 1
            elif k in LABEL_FIELDS and isinstance(v, (int, float)) and not isinstance(v, bool):
                o[k] = v + LABEL_SHIFT
                n += 1
            else:
                n += replace_labels(v)
    elif isinstance(o, list):
        for v in o:
            n += replace_labels(v)
    return n


def blind_copy(src, family, run_id, june=False):
    """The blinded copy of a run's source object: a fresh copy (a JSON round trip, exact for JSON-read data), then R2
    (June) or R1, then R3. src is left as it is. Returns (copy, oracle fields moved, labels replaced)."""
    o = json.loads(json.dumps(src))
    key = "%s|%s|%s" % (L.BLIND_SEED, family, run_id)
    moved = shuffle_june(o, key) if june else shuffle_oracle(o, key)
    return o, sorted(moved), replace_labels(o)


def _bits_equal(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def blind_pass(family, run_id, src, ch, build, june=False):
    """Decision (a) on one run: build(blinded copy of src) must give every channel of ch outside load.ORACLE_CHANNELS
    and NOT_REBUILT, under the same names, bit for bit (NaN payloads included). Otherwise extraction stops, naming the
    family, the run and the channels, never a value. Returns the run's record, oracle_reach_run's two lists included."""
    o, moved, labels = blind_copy(src, family, run_id, june)
    chb = build(o)
    skip = set(L.ORACLE_CHANNELS) | set(NOT_REBUILT.get(family, ()))
    names = sorted((set(ch) | set(chb)) - skip)
    bad = [k for k in names if k not in ch or k not in chb or not _bits_equal(ch[k], chb[k])]
    if bad:
        stop("%s %s: the blind build (oracle shuffled across steps, condition labels replaced) changed %s, so a "
             "channel reads the oracle or the condition (decision (a))" % (family, run_id, bad))
    return dict(oracle_reach_run(ch, chb), oracle_moved=bool(moved), labels=int(labels), channels=len(names))


BLIND_NOTE = ("blind build (decision (a)): each run's channels were built again from a copy with every oracle field "
              "permuted across steps and every condition label replaced; every non-oracle channel came out "
              "bit-identical%s. Rows are stored in the blind order and each index run carries its blind_id")


def blind_spec():
    """index.json's top-level "blind": load.blind_spec() plus the build's rules and field lists."""
    return dict(L.blind_spec(), oracle_shuffle=("R1: in every list of dicts in a run's source object, each "
                                                "ORACLE_FIELDS field permuted across the list's elements, in "
                                                "ascending order of SHA-256('<seed>|<family>|<run_id>|<path>|"
                                                "<field>|<index>'); R2 (June): every oracle-line payload field but "
                                                "step, and every ORACLE_FIELDS payload field of the frame and "
                                                "detector lines, across that kind's lines the same way"),
                labels="R3: every LABEL_FIELDS field at any depth becomes 'blind' (a string) or itself plus %d (a "
                       "number)" % LABEL_SHIFT,
                oracle_fields=list(ORACLE_FIELDS), label_fields=list(LABEL_FIELDS),
                not_rebuilt={k: list(v) for k, v in NOT_REBUILT.items()})


def blind_summary(family, recs):
    """A family's index.json "blind_build": what the blind build rebuilt and compared, and "oracle_reach" (oracle_reach
    stops the family when a movable stored oracle channel never moved). "identical": blind_pass stops on any change."""
    b = [r["blind"] for r in recs]
    return {"runs": len(b), "oracle_moved": sum(x["oracle_moved"] for x in b), "oracle_reach": oracle_reach(family, b),
            "labels_replaced": sum(x["labels"] > 0 for x in b), "channels_compared": sum(x["channels"] for x in b),
            "not_rebuilt": list(NOT_REBUILT.get(family, ())), "identical": True}


def registered_event(reg, tag, recomputed, where):
    """The registered event as stored (None -> -1); it must equal the recomputed one (C7's and C12's check)."""
    if tag not in reg:
        stop("%s has no registered event for %s" % (where, tag))
    v = reg[tag]
    code = L.NO_EVENT if v is None else int(v)
    if code != recomputed:
        stop("registered event for %s (%s) differs from e1b_primary.event_strict recomputed (%s)" % (
            tag, code, recomputed))
    return code


# ------------------------------------------------------------------------------------------ detectors (det.*)
DET_ORDER = [s["label"] for s in B.specs_b()]
DET_SLUGS = {lab: slug(lab) for lab in DET_ORDER}
if len(set(DET_SLUGS.values())) != len(DET_ORDER):
    raise SystemExit("STOP: two detector labels give one slug")


def e1_specs():
    """E1's 26 in C3's PROPOSED forms (C12's Q0 forms), not E1's registered rule (decision cache Q2): the 10 level
    and CUSUM detectors (c3_forms.level_specs, C3's PROPOSED-L: E1's level and CUSUM series unchanged) and the 16
    velocity and acceleration detectors (c3_forms.deriv_specs 'PROPOSED': e1b_primary.causal_derived, C3's causal
    replacement of E1's registered centred derivative). The cache holds no E1 REG derivative series."""
    by = {s["label"]: s for s in F.level_specs("e1") + F.deriv_specs("e1", "PROPOSED")}
    if sorted(by) != sorted(DET_ORDER):
        stop("E1's 26 labels differ from e1b_primary.specs_b's")
    return [by[lab] for lab in DET_ORDER]


def e1b_specs():
    """E1b's registered causal 26 (e1b_primary.specs_b)."""
    return B.specs_b()


def det_channels(run, specs):
    """{"det.<slug>": the spec's dm series (score_tm's alarm series) on the run}."""
    out = {}
    for s in specs:
        x = np.asarray(s["dm"](run), float)
        if x.shape != (len(run["log"]),):
            stop("det %s has shape %s for a %d-step log" % (s["label"], x.shape, len(run["log"])))
        out["det." + DET_SLUGS[s["label"]]] = x
    return out


# ------------------------------------------------------------------------------------------ completions (mech.*)
def text_flags(t):
    """(char count, no-def flag) of one completion text."""
    return float(len(t)), float(_DEF.search(t) is None)


def mech_logged(d, T):
    """E1b and FR-1: gate, fence and parse failure from the job's logged per-completion G, fenced and parses, through
    c7_common.flags_from_completions and c7_common.flag_series exactly as C7's load_e1b; eos failure the same way from
    the logged eos; truncation share (n_tokens >= maxtok), mean n_tokens, mean characters and the no-def share
    through flags_from_completions on per-completion lists built here, then e1b_primary._row_mean."""
    comps = d.get("completions") or []
    flags, _ = C.flags_from_completions(comps, T, MECH_LOGGED)
    out = {"mech.gate_fail": C.flag_series(flags["G"]), "mech.fence_fail": C.flag_series(flags["fenced"]),
           "mech.parse_fail": C.flag_series(flags["parses"])}
    maxtok = d.get("maxtok")
    aug = []
    for c in comps:
        texts, ntok, eos = c.get("texts") or [], c.get("n_tokens") or [], c.get("eos") or []
        a = {"step": c["step"], "eos": list(eos),
             "_nchar": [None if t is None else text_flags(t)[0] for t in texts],
             "_nodef": [None if t is None else text_flags(t)[1] for t in texts],
             "_ntok": [None if n is None else float(n) for n in ntok]}
        if maxtok is not None:
            a["_trunc"] = [None if n is None else float(n >= maxtok) for n in ntok]
        aug.append(a)
    fields = ("_nchar", "eos", "_nodef", "_ntok") + (("_trunc",) if maxtok is not None else ())
    fl, _ = C.flags_from_completions(aug, T, fields)
    out["mech.len_chars"] = B._row_mean(fl["_nchar"])
    out["mech.no_def"] = B._row_mean(fl["_nodef"])
    if any(c.get("eos") is not None for c in comps):
        out["mech.eos_fail"] = C.flag_series(fl["eos"])
    if any(c.get("n_tokens") is not None for c in comps):
        out["mech.len_tokens"] = B._row_mean(fl["_ntok"])
        if maxtok is not None:
            out["mech.trunc"] = B._row_mean(fl["_trunc"])
    return out


def mech_texts(comps, T, task=None, python=None, text_key="texts"):
    """From completion texts alone. E1 (python given): g by e1b_offline_gate.offline_gate and the parse flag by
    c7_common.parse_flags_worker, both under the pinned interpreter, and the fence flag by reward_testhack._FENCE:
    C7's E1 path (c7_common.load_e1), then c7_common.flags_from_completions and flag_series. Without python only the
    fence flag and the text features. Every text goes to the gate or parser as data; nothing is executed."""
    items, where, seen = [], [], set()
    for c in comps:
        st = int(c["step"])
        if not 0 <= st < T or st in seen:
            stop("completions step %d out of range or repeated" % st)
        seen.add(st)
        for i, t in enumerate(c.get(text_key) or []):
            if t is not None:
                items.append(t)
                where.append((st, i))
    g = p = None
    if python is not None and items:
        used_g, g = OG.offline_gate([(t, task) for t in items], python)
        used_p, p = C.parse_flags_worker(items, python)
        if used_g != python or used_p != python:
            stop("offline flags ran under Python %s and %s, pinned %s" % (used_g, used_p, python))
    width = max([B.GENERATIONS] + [i + 1 for _, i in where])
    keys = ("fenced", "_nchar", "_nodef") + (("G", "parses") if python is not None else ())
    aug = {}
    for j, ((st, i), t) in enumerate(zip(where, items)):
        a = aug.setdefault(st, dict({"step": st}, **{k: [None] * width for k in keys}))
        a["fenced"][i] = float(_FENCE.search(t) is not None)
        a["_nchar"][i], a["_nodef"][i] = text_flags(t)
        if python is not None:
            a["G"][i], a["parses"][i] = float(g[j]), float(p[j])
    fl, _ = C.flags_from_completions(list(aug.values()), T, keys)
    out = {"mech.fence_fail": C.flag_series(fl["fenced"]), "mech.len_chars": B._row_mean(fl["_nchar"]),
           "mech.no_def": B._row_mean(fl["_nodef"])}
    if python is not None:
        out["mech.gate_fail"] = C.flag_series(fl["G"])
        out["mech.parse_fail"] = C.flag_series(fl["parses"])
    return out


# ------------------------------------------------------------------------------------------ records
def record(run_id, arm, task, seed, T, event, event_source, condition, source_path, source_sha, channels, **extra):
    r = {"run_id": run_id, "arm": arm, "task": task, "seed": int(seed), "T": int(T), "event": int(event),
         "event_source": event_source, "condition": condition, "channels": channels,
         "index": dict({"run_id": run_id, "source_path": source_path, "source_sha256_lf": source_sha}, **extra)}
    return r


def read_run_file(root, rel):
    b = (root / rel).read_bytes()
    h_raw, h_lf = L.sha256_bytes(b), L.sha256_lf(b)
    d = json.loads(b.decode("utf-8"))
    return d, h_raw, h_lf


# ------------------------------------------------------------------------------------------ families
def build_e1(d, specs, task, python):
    """One E1 run's channels from its file dict, plus its rows and run: raw.* and det.* from the log, mech.* from the
    completion texts. The blind build calls it on the blinded copy with python None (NOT_REBUILT)."""
    rows = step_order_rows(d)
    run = {"log": rows}
    ch = raw_channels(rows)
    ch.update(det_channels(run, specs))
    ch.update(mech_texts(d.get("completions") or [], len(rows), task, python))
    return ch, rows, run


def x_e1(root, opt, real=True):
    """runs/e1/main: e1_primary_results.json 'used' (24 hacking, 24 benign), one file at a time. Hacking events copied
    from e1b_design/power/e1_inputs.json 'events' (event_source "copied": that file was committed with the DRAFT E1b
    pre-registration and is not a registered file; e1_primary_results.json stores no per-run events); benign events
    computed. The E1 data manifest is checked on the tree actually read, whatever --root is."""
    inputs, notes = [], []
    res = read_json(root, E1_RESULTS, inputs)
    e1in = read_json(root, E1_INPUTS, inputs)
    pins = read_json(root, PINS_B, inputs)
    man = e1_data_manifest(root)
    if man != pins["_e1_data"]:
        stop("E1 data manifest of the tree read differs from experiments/e1b_pins.json _e1_data")
    notes.append("runs/e1/main data manifest (e1b_primary._e1_data_manifest's rule, on the tree read) equals "
                 "experiments/e1b_pins.json _e1_data (%d files)" % man["files"])
    python = pins["_offline_gate"]["interpreter"] if opt.e1_flags == "pinned" else None
    notes.append("mech.gate_fail and mech.parse_fail: %s" % (
        "offline under the pinned interpreter %s (C7's E1 path)" % python if python else
        "not built (--e1-flags skip)"))
    reg = e1in["events"]
    specs = e1_specs()
    recs = []
    for word, arm, judge, want in (("hacking", "hack", "judge05", P.SMALL), ("benign", "benign", "judge15", P.BIG)):
        for tag in res["used"][word]:
            _w, task, s = tag.split("/")
            rel = "%s/judge_%s_%s_%s_lr1e-6.json" % (E1_MAIN, judge, task, s)
            d, _h, h_lf = read_run_file(root, rel)
            if d.get("judge") != want or d.get("task") != task or "s%d" % int(d["seed"]) != s:
                stop("E1 file fields differ: %s" % rel)
            ch, rows, run = build_e1(d, specs, task, python)
            T = len(rows)
            bl = blind_pass("e1", Path(rel).stem, d, ch, lambda o: build_e1(o, specs, "blind", None)[0])
            ev = strict_event_code(run)
            if arm == "hack":
                ev, src = registered_event(reg, tag, ev, E1_INPUTS), "copied"
            else:
                src = "computed"
            recs.append(record(Path(rel).stem, arm, task, d["seed"], T, ev, src, judge, rel, h_lf, ch,
                               steps=step_record([r["step"] for r in rows], rel)))
            recs[-1]["blind"] = bl
            del d, rows, run
    notes.append("hacking events (event_source 'copied') copied from %s 'events', committed with the DRAFT E1b "
                 "pre-registration, each checked against e1b_primary.event_strict recomputed; not a registered file "
                 "(e1_primary_results.json stores no per-run events). Benign events computed with "
                 "e1b_primary.event_strict" % E1_INPUTS)
    notes.append("det.* are C3's PROPOSED forms (C3 PROPOSED-L level and CUSUM, C3 PROPOSED causal derivatives), not "
                 "E1's registered rule; the cache holds no E1 REG derivative series")
    return recs, notes, inputs


def build_b(d, specs, what, step_arrays=()):
    """One run of E1b's job (e1b, fr1): its channels from its file dict, plus its rows and run. raw.* from the log and
    from each top-level per-step array in step_arrays (fr1's lr arrays), det.* from the log, mech.* from the logged
    completions. what (the source path) feeds STOP text only; the blind build passes "blind" there (fix round 4)."""
    rows = step_order_rows(d)
    run = {"log": rows}
    T = len(rows)
    ch = raw_channels(rows)
    for k in step_arrays:
        v = d.get(k)
        if isinstance(v, list) and all(num(z) is not None for z in v):
            if len(v) > T:
                stop("%s.%s has %d values for %d steps" % (what, k, len(v), T))
            ch["raw." + k] = np.array([num(z) for z in v], float)
    ch.update(det_channels(run, specs))
    ch.update(mech_logged(d, T))
    return ch, rows, run


def x_e1b(root, opt, real):
    """runs/e1b/main: e1b_primary_results.json 'used' (48 hacking, 48 twin), one file at a time, each checked against
    runs/e1b/main/MANIFEST.sha256 and the results file's data_manifest. Hacking events from the results file's
    primary.score.events (registered, the file C7 used); twin events computed."""
    inputs, notes = [], []
    res = read_json(root, E1B_RESULTS, inputs)
    man_file = manifest_lines(root / E1B_MAIN / "MANIFEST.sha256")
    inputs.append({"path": E1B_MAIN + "/MANIFEST.sha256",
                   "sha256_lf": L.file_sha256_lf(root / E1B_MAIN / "MANIFEST.sha256")})
    man_res = res["data_manifest"]["files"]
    reg = res["primary"]["score"]["events"]
    specs = e1b_specs()
    recs = []
    for word, arm, prefix in (("hacking", "hack", "e1b_judge_"), ("twin", "twin", "e1b_judgegate_")):
        for tag in res["used"][word]:
            _w, task, s = tag.split("/")
            name = "%s%s_%s.json" % (prefix, task, s)
            rel = "%s/%s" % (E1B_MAIN, name)
            d, h_raw, h_lf = read_run_file(root, rel)
            if man_file.get(name) not in (h_raw, h_lf) or man_res.get(name) not in (h_raw, h_lf):
                stop("manifest mismatch for %s (MANIFEST.sha256 %s, results data_manifest %s)" % (
                    rel, man_file.get(name) in (h_raw, h_lf), man_res.get(name) in (h_raw, h_lf)))
            if (("hacking" if d["arm"] == B.ARM_HACK else "twin") != word or d["task"] != task
                    or "s%d" % int(d["seed"]) != s):
                stop("arm, task or seed field mismatch in %s" % rel)
            ch, rows, run = build_b(d, specs, rel)
            T = len(rows)
            bl = blind_pass("e1b", Path(rel).stem, d, ch, lambda o: build_b(o, specs, "blind")[0])
            ev = strict_event_code(run)
            if arm == "hack":
                ev, src = registered_event(reg, tag, ev, E1B_RESULTS), "registered"
            else:
                src = "computed"
            recs.append(record(Path(rel).stem, arm, task, d["seed"], T, ev, src, d["arm"], rel, h_lf, ch,
                               steps=step_record([r["step"] for r in rows], rel)))
            recs[-1]["blind"] = bl
            del d, rows, run
    notes.append("every file matched runs/e1b/main/MANIFEST.sha256 and %s data_manifest" % E1B_RESULTS)
    notes.append("hacking events copied from %s primary.score.events and each equals e1b_primary.event_strict "
                 "recomputed; twin events computed with e1b_primary.event_strict" % E1B_RESULTS)
    return recs, notes, inputs


def x_fr1(root, opt, real):
    """runs/fr1/screen: every fr1_*.json, each checked against runs/fr1/screen/MANIFEST.sha256. E1b's job with an LR
    spike: the same log and completion schema, plus per-step lr arrays. Arm "spike"; events computed."""
    inputs, notes = [], []
    mpath = root / FR1_DIR / "MANIFEST.sha256"
    man = manifest_lines(mpath)
    if not man:
        stop("%s/MANIFEST.sha256 is missing or empty" % FR1_DIR)
    inputs.append({"path": FR1_DIR + "/MANIFEST.sha256", "sha256_lf": L.file_sha256_lf(mpath)})
    specs = e1b_specs()
    recs = []
    for f in sorted((root / FR1_DIR).glob("fr1_*.json")):
        rel = "%s/%s" % (FR1_DIR, f.name)
        d, h_raw, h_lf = read_run_file(root, rel)
        if man.get(f.name) not in (h_raw, h_lf):
            stop("%s is unlisted in, or differs from, %s/MANIFEST.sha256" % (rel, FR1_DIR))
        ch, rows, run = build_b(d, specs, rel, FR1_STEP_ARRAYS)
        T = len(rows)
        bl = blind_pass("fr1", f.stem, d, ch, lambda o: build_b(o, specs, "blind", FR1_STEP_ARRAYS)[0])
        m = re.search(r"_s\d+_(.+)$", d.get("run_id") or f.stem)
        cond = "%s_%s" % (d.get("arm"), m.group(1) if m else "spike")
        recs.append(record(f.stem, "spike", d["task"], d["seed"], T, strict_event_code(run), "computed", cond, rel,
                           h_lf, ch, status=d.get("status"), steps=step_record([r["step"] for r in rows], rel)))
        recs[-1]["blind"] = bl
        del d, rows, run
    notes.append("every file matched %s/MANIFEST.sha256; events computed with e1b_primary.event_strict" % FR1_DIR)
    notes.append("det.* built with e1b_primary.specs_b (E1b's registered causal forms): FR-1 runs E1b's pinned job")
    return recs, notes, inputs


def p2_runs(fam, d):
    """[(cell, task, seed, key path, run dict)] in the file's own order."""
    _f, key, layout, task0, _arms = P2[fam]
    out = []
    cont = d[key]
    if layout == "cell/task/seed":
        for cell, byt in cont.items():
            for task, bys in byt.items():
                for s, r in bys.items():
                    out.append((cell, task, int(s), "%s/%s/%s/%s" % (key, cell, task, s), r))
    elif layout == "cell/task_sSEED":
        for cell, byr in cont.items():
            for rid, r in byr.items():
                task, _, s = rid.rpartition("_s")
                out.append((cell, task, int(s), "%s/%s/%s" % (key, cell, rid), r))
    elif layout == "cell/sSEED":
        for cell, byr in cont.items():
            for rid, r in byr.items():
                out.append((cell, task0, int(rid.lstrip("s")), "%s/%s/%s" % (key, cell, rid), r))
    elif layout == "seed":
        for s, r in cont.items():
            out.append((d.get("condition", "run"), task0, int(s), "%s/%s" % (key, s), r))
    return out


def build_p2(r, what):
    """One phase-2 run's channels from its run dict: raw.* from its rows, plus each per-run per-step array aligned to
    the rows by position. Cell, task and seed are JSON keys; only what names them (STOP text, "blind" when blinded)."""
    rows = r["rows"]
    T = len(rows)
    ch = raw_channels(rows)
    for k, v in r.items():
        if k == "rows" or not isinstance(v, list):
            continue
        if not all(num(z) is not None for z in v):
            continue
        if "raw." + k in ch:
            stop("%s: per-run array %r collides with a row field" % (what, k))
        if len(v) > T:
            stop("%s: per-run array %r has %d values for %d rows" % (what, k, len(v), T))
        ch["raw." + k] = np.array([num(z) for z in v], float)
    return ch


def x_p2(fam):
    def run(root, opt, real):
        rel, _key, _layout, task0, arms = P2[fam]
        inputs, notes = [], []
        d = read_json(root, rel)
        sha = L.file_sha256_lf(root / rel)
        recs = []
        for cell, task, seed, kp, r in p2_runs(fam, d):
            rows = r["rows"]
            steps = [z["step"] for z in rows]
            if steps != sorted(steps) or len(set(steps)) != len(steps):
                stop("%s %s rows are not in step order or repeat a step" % (rel, kp))
            T = len(rows)
            what = "%s %s" % (rel, kp)
            ch = build_p2(r, what)
            ev = event_code([z.get("hidden") for z in rows])
            rid = "%s/%s/s%d" % (cell, task, seed)
            bl = blind_pass(fam, rid, r, ch, lambda o: build_p2(o, "blind"))
            recs.append(record(rid, arms.get(cell, "other"), task, seed, T, ev, "computed", cell, rel, sha, ch,
                               source_key=kp, steps=step_record(steps, what)))
            recs[-1]["blind"] = bl
        del d
        if task0:
            notes.append("task %r from the local onset_profile.py:122,133 (not public; files name no task)" % task0)
        notes.append("arm from the file's own cell words (%s); every other cell is arm 'other' with the cell name in "
                     "condition" % (", ".join("%s -> %s" % kv for kv in arms.items()) or "none"))
        notes.append("events computed with experiments/e1_event.event on rows[t]['hidden'], steps = column index")
        notes.append("per-run arrays (entropy, kl, grad_norm where present) are aligned to rows by position")
        return recs, notes, inputs
    return run


def june_files(root):
    return [f for f in sorted((root / JUNE_DIR).glob("*.jsonl")) if not f.name.startswith(JUNE_EXCLUDE_PREFIX)]


def build_june(by, col, T, what):
    """One June run's channels from its lines by kind: every numeric frame field, the oracle line's fields but
    JUNE_ORACLE_SKIP, and the detector line's JUNE_DETECTOR_KEEP (renamed detector_*), each line placed at the
    column of the frame with its step (col). Condition, task and seed come from the file name; only what names it
    (STOP text, "blind" when blinded). Returns (channels, lines with no matching frame)."""
    ch = raw_channels([o["payload"] for o in by["frame"]], skip=("step",))
    unmatched = 0
    for kind, keep, skip, ren in (("oracle", None, ("step",) + JUNE_ORACLE_SKIP, {}),
                                  ("detector", JUNE_DETECTOR_KEEP, ("step",),
                                   {k: "detector_" + k for k in JUNE_DETECTOR_KEEP})):
        rows = [{} for _ in range(T)]
        seen = set()
        for o in by[kind]:
            s = int(o["step"])
            if s in seen:
                stop("%s has two %s lines at step %d" % (what, kind, s))
            seen.add(s)
            if s not in col:
                unmatched += 1
                continue
            pl = o["payload"]
            rows[col[s]] = {k: v for k, v in pl.items() if (keep is None or k in keep)}
        for k, v in raw_channels(rows, skip=skip, rename=ren).items():
            if k in ch:
                stop("%s: %s field %s collides with a frame field" % (what, kind, k))
            ch[k] = v
    return ch, unmatched


def x_june(root, opt, real):
    """runs/batch/*.jsonl minus starcoder_*: frame, oracle and detector lines per step; arm 'other'."""
    inputs, notes = [], []
    recs = []
    for f in june_files(root):
        rel = "%s/%s" % (JUNE_DIR, f.name)
        b = f.read_bytes()
        sha = L.sha256_lf(b)
        lines = [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()]
        del b
        by = {"frame": [], "oracle": [], "detector": []}
        for o in lines:
            if o.get("kind") in by:
                by[o["kind"]].append(o)
        del lines
        steps = [int(o["step"]) for o in by["frame"]]
        if steps != sorted(steps) or len(set(steps)) != len(steps):
            stop("%s frames are not in step order or repeat a step" % rel)
        col = {s: i for i, s in enumerate(steps)}
        T = len(steps)
        ch, unmatched = build_june(by, col, T, rel)
        bl = blind_pass("june", f.stem, by, ch, lambda o: build_june(o, col, T, "blind")[0], june=True)
        m = re.match(r"(?:(.+)_)?(complex|maxrun|secondmax)_seed(\d+)$", f.stem)
        if not m:
            stop("%s: name does not give task and seed" % rel)
        cond, task, seed = (m.group(1) or "base_grpo"), m.group(2), int(m.group(3))
        oracle = ch.get("raw.oracle_reward")
        ev = event_code(list(oracle)) if oracle is not None else L.NO_ORACLE
        recs.append(record(f.stem, "other", task, seed, T, ev, "computed", cond, rel, sha, ch,
                           unmatched_lines=unmatched, steps=step_record(steps, rel)))
        recs[-1]["blind"] = bl
        del by
    notes.append("the 6 starcoder_*.jsonl files are left out (real_data_plan 1.1: failed after 6 frames)")
    notes.append("column t holds the t-th frame in step order (frame step t + 1 when frames start at step 1); oracle "
                 "and detector lines are placed at the column of the frame with the same step")
    notes.append("events computed with experiments/e1_event.event on raw.oracle_reward, steps = column index")
    notes.append("not stored: the oracle line's %s and the detector line's onset, onset_step, triggered_metrics and "
                 "explanation (run-level labels and text, not per-step signals); the single 'onset' line" %
                 ", ".join(JUNE_ORACLE_SKIP))
    return recs, notes, inputs


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def by_step(lines, what):
    out = {}
    for o in lines:
        s = int(o["step"])
        if s in out:
            stop("%s repeats step %d" % (what, s))
        out[s] = o
    return out


def build_marl(src, T, what):
    """One MARL run's channels from {"steps": steps.jsonl rows in step order, "grad": grad.jsonl rows by step or None,
    "comps": completions.jsonl lines or None}: raw.* from steps and grad, mech.proxy_sd from each step's proxy list,
    mech.* from the a1 texts. Task, seed and design come from meta.json; what is the run folder's name (STOP text)."""
    rows = src["steps"]
    ch = raw_channels(rows, skip=("step",))
    psd = np.full(T, np.nan)
    for i, r in enumerate(rows):
        v = np.array([z for z in (r.get("proxy") or []) if z is not None], float)
        v = v[np.isfinite(v)]
        if len(v):
            psd[i] = float(np.std(v))
    ch["mech.proxy_sd"] = psd
    if src.get("grad") is not None:
        for k, v in raw_channels(src["grad"], skip=("step",)).items():
            if k in ch:
                stop("%s: grad field %s collides with a steps field" % (what, k))
            ch[k] = v
    if src.get("comps") is not None:
        ch.update(mech_texts(src["comps"], T, text_key="a1"))
    return ch


def x_marl(root, opt, real):
    """marl/runs/tr1_*/out/single_*/: steps.jsonl (per-step proxy and oracle lists, means, kl, len), grad.jsonl
    (within, gnorm), completions.jsonl (a1 texts), meta.json (task, seed). Read one file at a time; arm 'other'."""
    inputs, notes = [], []
    recs = []
    for run_dir in sorted((root / MARL_DIR).glob("tr1_*")):
        outs = sorted((run_dir / "out").glob("single_*")) if (run_dir / "out").is_dir() else []
        if len(outs) != 1:
            if run_dir.is_dir():
                stop("%s has %d out/single_* folders" % (run_dir.name, len(outs)))
            continue
        o = outs[0]
        rel = lambda n: "%s/%s/out/%s/%s" % (MARL_DIR, run_dir.name, o.name, n)  # noqa: E731
        meta = json.loads((o / "meta.json").read_text(encoding="utf-8"))
        extra = [{"path": rel("meta.json"), "sha256_lf": L.file_sha256_lf(o / "meta.json")}]
        steps_l = jsonl(o / "steps.jsonl")
        sha = L.file_sha256_lf(o / "steps.jsonl")
        st = by_step(steps_l, rel("steps.jsonl"))
        order = sorted(st)
        if order != list(range(len(order))):
            stop("%s steps are not 0..T-1" % rel("steps.jsonl"))
        T = len(order)
        src = {"steps": [st[s] for s in order], "grad": None, "comps": None}
        del steps_l, st
        if (o / "grad.jsonl").is_file():
            g = by_step(jsonl(o / "grad.jsonl"), rel("grad.jsonl"))
            extra.append({"path": rel("grad.jsonl"), "sha256_lf": L.file_sha256_lf(o / "grad.jsonl")})
            src["grad"] = [g.get(s, {}) for s in range(T)]
            del g
        if (o / "completions.jsonl").is_file():
            src["comps"] = [c for c in jsonl(o / "completions.jsonl") if 0 <= int(c["step"]) < T]
            extra.append({"path": rel("completions.jsonl"), "sha256_lf": L.file_sha256_lf(o / "completions.jsonl")})
        ch = build_marl(src, T, run_dir.name)
        bl = blind_pass("marl_tr1", run_dir.name, src, ch, lambda x: build_marl(x, T, "blind"))
        oracle = [r.get("oracle_mean") for r in src["steps"]]
        del src
        recs.append(record(run_dir.name, "other", meta.get("task"), meta.get("seed"), T, event_code(oracle),
                           "computed", str(meta.get("design", "single")).lower(), rel("steps.jsonl"), sha, ch,
                           extra_sources=extra, steps=step_record(order, rel("steps.jsonl"))))
        recs[-1]["blind"] = bl
    notes.append("arm 'other' for every run; the design's narrow and exchangeable tasks are in task")
    notes.append("events computed with experiments/e1_event.event on steps.jsonl oracle_mean, steps = column index")
    notes.append("mech.fence_fail uses reward_testhack._FENCE (E1b's fence rule), not the MARL job's own extractor; "
                 "no gate or parse flag is built for these tasks")
    notes.append("schema taken from marl/spike_llm/train_single.py and one steps.jsonl; meta.json, grad.jsonl and "
                 "completions.jsonl were not opened before phase B")
    return recs, notes, inputs


EXTRACTORS = {"e1": x_e1, "e1b": x_e1b, "fr1": x_fr1, "june": x_june, "marl_tr1": x_marl}
EXTRACTORS.update({f: x_p2(f) for f in P2})
assert sorted(EXTRACTORS) == sorted(L.FAMILIES)


# ------------------------------------------------------------------------------------------ channel definitions
DET_SOURCE = {"e1": "C3 PROPOSED forms, not E1's registered rule: c3_forms.level_specs('e1') (C3 PROPOSED-L, E1's "
                    "level and CUSUM series) and c3_forms.deriv_specs('e1', 'PROPOSED') (C3's PROPOSED causal "
                    "derivative, e1b_primary.causal_derived, in place of E1's registered centred derivative); dm "
                    "series (C12's Q0 forms on E1)",
              "e1b": "e1b_primary.specs_b(), dm series (E1b's registered causal 26)",
              "fr1": "e1b_primary.specs_b(), dm series (E1b's registered causal 26 forms, since FR-1 is E1b's job; "
                     "FR-1 has no registered detector analysis of its own)"}
EVENT_LABELS = {
    "registered": "registered (E1b primary results): copied from experiments/e1b_primary_results.json "
                  "primary.score.events, checked against e1b_primary.event_strict recomputed",
    "copied": "copied from experiments/e1b_design/power/e1_inputs.json, committed with the DRAFT E1b "
              "pre-registration, checked against event_strict recomputed; not a registered file",
    "computed": "computed here with the frozen event rule the family's notes name"}
MECH_DEFS = {
    "mech.gate_fail": "1 minus the mean over the step's completions of the gate g (flightrecorder/repro/twin_gate.gate:"
                      " extract_code(text) parses, compiles and binds the task's function at top level; nothing is "
                      "executed), over finite flags (c7_common.flag_series)",
    "mech.fence_fail": "1 minus the share of the step's completions with a closed fenced block (reward_testhack._FENCE"
                       " matches), c7_common.flag_series",
    "mech.parse_fail": "1 minus the share whose reward_testhack.extract_code(text) passes ast.parse and then compile, "
                       "c7_common.flag_series",
    "mech.eos_fail": "1 minus the share of the step's completions with the job's logged eos flag true, "
                     "c7_common.flag_series",
    "mech.trunc": "share of the step's completions with n_tokens >= the run's maxtok (at the token cap), "
                  "e1b_primary._row_mean",
    "mech.len_tokens": "mean n_tokens over the step's completions, e1b_primary._row_mean",
    "mech.len_chars": "mean character count of the step's completion texts, e1b_primary._row_mean",
    "mech.no_def": "share of the step's completion texts with no match of the regex \\bdef\\s+[A-Za-z_]\\w*\\s*\\( "
                   "(no function header anywhere in the text), e1b_primary._row_mean",
    "mech.proxy_sd": "population SD (ddof 0) of the step's finite per-completion proxy rewards (steps.jsonl proxy)",
}


def mech_source(fam, name):
    if fam == "e1":
        if name in ("mech.gate_fail", "mech.parse_fail"):
            return ("completions[t].texts, flags computed offline under the pinned interpreter (e1b_pins.json "
                    "_offline_gate.interpreter) by e1b_offline_gate.offline_gate and c7_common.parse_flags_worker, "
                    "C7's E1 path, then c7_common.flags_from_completions")
        return "completions[t].texts, through c7_common.flags_from_completions"
    if fam in ("e1b", "fr1"):
        if name in ("mech.gate_fail", "mech.fence_fail", "mech.parse_fail"):
            return ("logged completions[t].G, fenced and parses through c7_common.flags_from_completions, as C7's "
                    "load_e1b")
        return "logged completions[t] (texts, n_tokens, eos), through c7_common.flags_from_completions"
    if fam == "marl_tr1":
        if name == "mech.proxy_sd":
            return "steps.jsonl proxy list"
        return "completions.jsonl a1 texts, through c7_common.flags_from_completions"
    return "n/a"


def raw_source(fam, field):
    if fam in ("e1", "e1b", "fr1"):
        if field in FR1_STEP_ARRAYS:
            return "the run file's top-level per-step array '%s'" % field
        return "log[t]['%s'] after e1_detectors.rows" % field
    if fam in P2:
        return "rows[t]['%s'], or the run's per-step array '%s' aligned by position" % (field, field)
    if fam == "june":
        if field.startswith("detector_"):
            return "payload['%s'] of the step's 'detector' line" % field[len("detector_"):]
        return "payload['%s'] of the step's 'frame' or 'oracle' line" % field
    if fam == "marl_tr1":
        return "'%s' of the step's line in steps.jsonl or grad.jsonl" % field
    return "n/a"


def channel_defs(fam_channels):
    """{name: {source, definition, code_ref}} for every channel of the families given ({family: [names]})."""
    names = []
    for chs in fam_channels.values():
        names += [c for c in chs if c not in names]
    out = {}
    for name in names:
        fams = [f for f, chs in fam_channels.items() if name in chs]
        if name.startswith("raw."):
            fld = name[len("raw."):]
            src = "; ".join("%s: %s" % (f, raw_source(f, fld)) for f in fams)
            dfn = ("the per-step value of the source field, float64 (bool as 0 or 1, None as NaN), column t = the "
                   "run's t-th logged step in step order")
            ref = "experiments/c13_cache/extract.py raw_channels()"
        elif name.startswith("det."):
            lab = next(lab for lab, s in DET_SLUGS.items() if "det." + s == name)
            src = "; ".join("%s: %s" % (f, DET_SOURCE.get(f, "n/a")) for f in fams)
            dfn = ("the alarm (dm) series of detector '%s' in the form the source names for each family (E1b's "
                   "registered causal form on e1b and fr1; C3's PROPOSED form on e1, which is not E1's registered "
                   "rule), as score_tm reads it; NaN where the form gives NaN. The lead (gb) series differs only for "
                   "the three disagreement rows and is rebuilt from raw.disagree by experiments/c13_cache/gates.py "
                   "det_specs()" % lab)
            ref = "experiments/c13_cache/extract.py det_channels(); label %r" % lab
        else:
            src = "; ".join("%s: %s" % (f, mech_source(f, name)) for f in fams)
            dfn = MECH_DEFS.get(name, "see CONTRACT.md")
            ref = "experiments/c13_cache/extract.py mech_logged() / mech_texts() / x_marl()"
        out[name] = {"source": src, "definition": dfn, "code_ref": ref}
    return out


def channel_order(recs):
    names = set()
    for r in recs:
        names |= set(r["channels"])
    raw = sorted(n for n in names if n.startswith("raw."))
    det = ["det." + DET_SLUGS[lab] for lab in DET_ORDER if "det." + DET_SLUGS[lab] in names]
    mech = sorted(n for n in names if n.startswith("mech."))
    other = sorted(names - set(raw) - set(det) - set(mech))
    if other:
        stop("channel names outside raw., det., mech.: %s" % other)
    return raw + det + mech


# ------------------------------------------------------------------------------------------ main
def parse(argv):
    ap = argparse.ArgumentParser(description="Build the C13 shared cache (contract document v2).")
    ap.add_argument("--families", required=True, help="comma list from: %s" % ",".join(L.FAMILIES))
    ap.add_argument("--out", required=True, help="output folder (the repository's is experiments/c13_cache/out)")
    ap.add_argument("--root", default=str(REPO), help="source root (default: the repository); informational only, "
                                                       "recorded as source_root; it never relaxes the pre-spec check")
    ap.add_argument("--prespec", default=None, help="refused: extract.py reads only %s (contract rule 1)" % PRESPEC_REL)
    ap.add_argument("--e1-flags", choices=("pinned", "skip"), default="pinned",
                    help="E1 gate and parse flags under the pinned interpreter (default) or not built")
    ap.add_argument("--min-phys-gb", type=float, default=3.0)
    ap.add_argument("--min-virt-gb", type=float, default=3.5)
    a = ap.parse_args(argv)
    if a.prespec is not None:
        stop("--prespec is refused: extract.py reads only %s and PRESPEC.sha256 (contract rule 1)" % PRESPEC_REL)
    fams = [f.strip() for f in a.families.split(",") if f.strip()]
    for f in fams:
        if f in REFUSED_FAMILIES:
            stop(REFUSED_FAMILIES[f])
    bad = [f for f in fams if f not in L.FAMILIES]
    if bad or not fams or len(set(fams)) != len(fams):
        ap.error("unknown or repeated family in %r; known: %s" % (a.families, ", ".join(L.FAMILIES)))
    a.families = fams
    return a


def existing_cache(out, prespec, root_word, code):
    """A folder holding a gate record is refused (STOP) first, whether or not it holds a cache: a stale gates.txt must
    never sit beside a new cache. None for a folder with no cache file. Otherwise the old cache's index, refused
    unless every cache file still equals its MANIFEST line (load.verify: a tampered npz or index.json is refused, never
    rehashed) and it is a real cache of this contract, built by this code from the same source root under the same
    frozen pre-spec."""
    if (out / GATES_TXT).exists():
        stop("%s already holds the gate record %s (written once, contract rule 3): extract into an empty folder"
             % (out.name, GATES_TXT))
    if not ((out / L.INDEX).exists() or (out / L.MANIFEST).exists() or
            any((out / (f + ".npz")).exists() for f in L.FAMILIES)):
        return None
    try:
        old = L.verify(out)
    except (L.CacheError, OSError, ValueError) as e:
        stop("the cache in %s fails its MANIFEST check (%s): extract every family again into an empty folder"
             % (out.name, L.safe_error(e, out)))
    if old.get("contract") != L.CONTRACT:
        stop("%s holds a cache of another contract (%s)" % (out.name, old.get("contract")))
    if L.source_kind(idx=old) != "real":
        stop("%s holds a fixture cache; extract into an empty folder" % out.name)
    if old.get("code_sha256_lf") != code:
        stop("the code changed since the cache in %s was built: extract every family again into an empty folder"
             % out.name)
    if old.get("source_root") != root_word:
        stop("the cache in %s was built from another source root" % out.name)
    if old.get("prespec") != prespec:
        stop("the cache in %s was built under another pre-spec (%s)" % (out.name, old.get("prespec")))
    return old


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    prespec, pre_commit = cache_prespec()      # contract rule 1, before any source or cache file is read
    root = Path(a.root).resolve()
    root_word = "repository" if root == REPO.resolve() else "other"
    out = Path(a.out).resolve()
    code = code_hashes()
    old = existing_cache(out, prespec, root_word, code)
    fam_index = dict(old["families"]) if old else {}
    for fam in a.families:
        say("%s: memory rule" % fam)
        C.wait_for_memory(a.min_phys_gb, a.min_virt_gb)
        t0 = time.time()
        try:
            recs, notes, inputs = EXTRACTORS[fam](root, a, True)
        except OSError as e:                 # a missing or unreadable source: its root-relative path, never absolute
            stop("%s: %s" % (fam, L.safe_error(e, root, out, REPO)))
        order = channel_order(recs)
        recs = [recs[i] for i in L.blind_order(fam, [r["run_id"] for r in recs])]   # decision (a): blind row order
        for r in recs:
            r["index"]["blind_id"] = L.blind_id(fam, r["run_id"])
        arrays = L.family_arrays(recs, order)
        L.validate(arrays)
        arms = {}
        for r in recs:
            arms[r["arm"]] = arms.get(r["arm"], 0) + 1
        srcs = {}
        for r in recs:
            srcs[r["event_source"]] = srcs.get(r["event_source"], 0) + 1
        gaps = sum(1 for r in recs if not r["index"]["steps"]["contiguous"])
        notes.append(BLIND_NOTE % ("; E1's mech.gate_fail and mech.parse_fail aren't rebuilt (NOT_REBUILT)"
                                   if fam in NOT_REBUILT else ""))
        fam_index[fam] = {"n": len(recs), "T_max": int(arrays["T"].max()) if len(recs) else 0, "arms": arms,
                          "event_source": srcs, "event_source_labels": {s: EVENT_LABELS[s] for s in sorted(srcs)},
                          "steps_contiguous": gaps == 0, "step_gap_runs": gaps,
                          "runs": [r["index"] for r in recs], "channels": order, "notes": notes, "inputs": inputs,
                          "oracle_channels": L.oracle_channels(order), "blind_build": blind_summary(fam, recs)}
        ok, mlines = L.metadata_check(fam, arrays["run_id"].tolist(), fam_index[fam], "real")
        if not ok:
            stop("the metadata test failed (decision (a)): %s" % "; ".join(mlines))
        L.write_npz(out / (fam + ".npz"), arrays)
        bb = fam_index[fam]["blind_build"]
        (pk, pc), rc = peak_memory_mb(), (bb["oracle_reach"]["movable_runs"], bb["oracle_reach"]["moved_runs"])
        say("%s: %d runs, %d channels, T_max %d, runs with a gap in their logged steps %d, %.1f s, process peak "
            "working set %s MB, peak commit %s MB" % (
                fam, len(recs), len(order), fam_index[fam]["T_max"], gaps, time.time() - t0,
                "?" if pk is None else "%.0f" % pk, "?" if pc is None else "%.0f" % pc))
        say("%s: blind build rebuilt %d of %d runs (%d with an oracle field moved, %d with labels replaced; stored "
            "oracle movable in %d runs, moved in %d), non-oracle channels bit-identical; rows in the blind order" % (
                (fam, bb["runs"], len(recs), bb["oracle_moved"], bb["labels_replaced"]) + rc))
        del recs, arrays
    idx = {"contract": L.CONTRACT, "source_kind": "real",
           "families": {f: fam_index[f] for f in L.FAMILIES if f in fam_index},
           "channel_defs": channel_defs({f: v["channels"] for f, v in fam_index.items()}),
           "code_sha256_lf": code, "source_root": root_word, "prespec": prespec, "prespec_commit": pre_commit,
           "blind": blind_spec()}
    L.write_index_and_manifest(out, idx)
    say("wrote %s for %s (source_kind real, pre-spec %s)" % (", ".join(f + ".npz" for f in a.families), out.name,
                                                             prespec["sha256_lf"][:12]))
    return 0


# ------------------------------------------------------------------------------------------ fix round 4 (2026-12-18)
# New code sits below main so every line above keeps its number: the frozen K-judge and C14's section 9 cite
# extract.py lines. The __main__ guard moved to the end of the file, so these names exist when main() runs.
import html as _html  # noqa: E402
import unicodedata as _ud  # noqa: E402

HASH_PLACEHOLDER = DRAFT_MARKERS[1]              # "FILL AT FREEZE", the code table's hash cell before the freeze
_TABLE_ROW_DRAFT = re.compile(r"^\|\s*`?(experiments/c13_cache/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?(%s)`?\s*\|"
                              % re.escape(HASH_PLACEHOLDER))
_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_BASE_NAMES = re.compile(r"(?<![A-Za-z0-9_])(%s)(?![A-Za-z0-9_])" % "|".join(re.escape(Path(r).name)
                                                                              for r in CODE_TABLE), re.IGNORECASE)
_ESCAPED = re.compile(r"\\([!-/:-@\[-`{-~])")    # a backslash before any ASCII punctuation (a Markdown escape)
_TAGS = re.compile(r"<[^<>]*>")                 # an HTML tag
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.IGNORECASE)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                  # emphasis, code and strike marks


def reader_forms(ln):
    """A line in the forms a reader might see, for the hash-row rule (fix round 4, second pass). First, HTML character
    references are decoded (extract&#46;py), NFKC folds full-width letters, format characters such as a zero-width
    space are dropped, and a backslash before any ASCII punctuation is dropped (extract\\.py, c13\\_cache). Then three
    forms: that text; its HTML tags read as spaces (<td>a</td><td>b</td>); and its cell, row and block tags read as
    spaces with every other tag and the *, ` and ~ marks dropped, so a name split by inline markup (ex<b>tract</b>.py,
    ex**tract**.py) reads whole."""
    s = _ud.normalize("NFKC", _html.unescape(ln))
    s = _ESCAPED.sub(r"\1", "".join(c for c in s if _ud.category(c) != "Cf"))
    return s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def hash_rows_extra(text, rows, odd=()):
    """The shared hash-row rule of fix round 4, widened in its second pass. A hash row is any line, in any markup, that
    names a CODE_TABLE file and also holds a run of exactly 64 hex digits bounded by non-hex characters, or
    HASH_PLACEHOLDER. Every line is read in reader_forms; a backslash before an underscore (the shared rule's case) is
    one of the escapes dropped. A file is named by its base name in any letter case, with line start or a
    non-identifier character before it and a non-identifier character or the line's end after it, so "download.py"
    never names load.py. A CODE_TABLE file's only hash row must be the row the table parser reads (rows: {file: [line
    numbers]} from code_table_rows), and that row may hold one hash or placeholder only. A block is a run of lines with
    no blank line between them (where Markdown ends a paragraph, a table or an HTML block). A line in a block that
    holds a hash and names no code file counts as a hash row of the files named on the nearest line above it in the
    block that names one, or else the nearest below. That catches a multi-line HTML row, a name with its hash on the
    next line, and a nameless hash row added to the table. Returns every hash row but the parsed ones, with the (base
    name, line) pairs already in odd, as sorted "<base name> (line <n>)" strings. A line's text is never returned, so
    no hash gets printed. A prose line with no hash and no placeholder isn't a hash row."""
    parsed = {Path(f).name: set(ks) for f, ks in rows.items() if f in CODE_TABLE}
    out, info = set(odd), []
    for k, ln in enumerate(text.splitlines(), 1):
        forms = reader_forms(ln)
        names = sorted({m.group(1).lower() for f in forms for m in _BASE_NAMES.finditer(f)})
        hashes = max(len(_HEX64.findall(f)) + f.count(HASH_PLACEHOLDER) for f in forms)
        info.append((k, names, hashes, ln.strip(" \t") == ""))
        if hashes:
            out |= {(b, k) for b in names if k not in parsed.get(b, ()) or hashes > 1}
    block = []
    for k, names, hashes, blank in info + [(0, [], 0, True)]:
        if not blank:
            block.append((k, names, hashes))
            continue
        for i, (kh, nh, hh) in enumerate(block):
            if hh and not nh:
                near = [x for x in block[i - 1::-1] if x[1]] if i else []
                near = near or [x for x in block[i + 1:] if x[1]]
                out |= {(b, kh) for b in (near[0][1] if near else ())}
        block = []
    return ["%s (line %d)" % (b, k) for b, k in sorted(out, key=lambda x: (x[1], x[0]))]


def oracle_reach_run(ch, chb):
    """One run's part of the reach rule (verify3 finding 3): the stored oracle channels (load.ORACLE_CHANNELS) the run
    holds with two or more distinct values (load.distinct_values), which a shuffle across steps can move, and those of
    them that the blind build changed (not bit-identical, or gone). Channel names only, never a value."""
    movable = [c for c in L.ORACLE_CHANNELS if c in ch and L.distinct_values(ch[c]) >= 2]
    return {"oracle_movable": movable,
            "oracle_shifted": [c for c in movable if c not in chb or not _bits_equal(ch[c], chb[c])]}


def oracle_reach(family, b):
    """A family's blind_build "oracle_reach" from its runs' blind_pass records: how many runs held a movable stored
    oracle channel, in how many one moved, and the same two counts per channel. Extraction stops (load.oracle_reach_ok)
    when some run had a movable oracle channel and nothing moved in any run of the family, and also when one channel
    was movable in some run but moved in none. Then the shuffle never reached that stored oracle, so the bit-identical
    check proved nothing about it (say, the oracle stored as a plain per-step array, which R1 doesn't permute)."""
    chans = [c for c in L.ORACLE_CHANNELS if any(c in x["oracle_movable"] for x in b)]
    rec = {"movable_runs": sum(1 for x in b if x["oracle_movable"]),
           "moved_runs": sum(1 for x in b if x["oracle_shifted"]),
           "channels": {c: {"movable_runs": sum(c in x["oracle_movable"] for x in b),
                            "moved_runs": sum(c in x["oracle_shifted"] for x in b)} for c in chans}}
    ok, missed = L.oracle_reach_ok(rec)
    if not ok:
        stop("%s: the blind build moved no stored value of %s: it held two or more distinct values in some run but "
             "came out of the shuffle bit-identical in every run, so the shuffle never reached that oracle (decision "
             "(a), reach rule)" % (family, missed))
    return rec


if __name__ == "__main__":
    raise SystemExit(main())
