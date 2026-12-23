import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
__doc__ = """FR-6's analysis: H6, the control gate and the secondary rows (C25, PRE-SPECIFIED EXPLORATORY once
experiments/fr6_benign_shift/PRESPEC.md is frozen; PRESPEC sections 2 to 5 and 7). ASCII only.

READS (contract 7.4), one run file at a time, each dropped once its two channel series are taken:
  * experiments/e1b_primary_results.json, E1b's registered k = 0 results file: the 48 twins its analysis used
    ("used" -> "twin") and its data manifest ("data_manifest" -> "files", LF SHA-256 per result file), plus the
    registered time-matched thresholds (primary "score" -> "thr"; secondary "gradient norm" -> "thr") for one
    secondary row;
  * runs/e1b/main/e1b_judgegate_<task>_s<seed>.json for those 48 twins, each checked against the data manifest and
    against the collector's runs/e1b/main/MANIFEST.sha256 (and, for replacements, runs/e1b/main_replace/
    MANIFEST.sha256, as e1b_primary.data_manifest reads them), whose own LF SHA-256 must be the recorded one;
  * runs/fr6/controls/ and runs/fr6/stask/: each planned run's result file, checked against its stage's
    MANIFEST.sha256, its status copy (status/<run_id>.json, rc) and its launch record (runs/fr6/launches.json:
    git_commit and job_sha256). Only the LOG fields "step", "task", "disagree" and "grad_norm", the result's
    identity fields and out["fr6"] are read.
WRITES experiments/fr6_benign_shift/out/fr6_h6_k<k>.txt and .json, k the first unused index (never overwritten).

FIXTURE MODE (contract 7.4): --fixture-root=DIR reads DIR/e1b_primary_results.json, DIR/e1b/main/ and
DIR/fr6/{controls,stask}/ plus DIR/fr6/launches.json, and writes to --out=DIR2 (required). Every file read there must
carry the top-level key "synthetic_fixture"; a file with that key is refused anywhere under runs/, and in production
mode anywhere at all. Fixture output is labelled SYNTHETIC FIXTURE: NOT A RESULT.

THE FREEZE, production only, before any run file is read: PRESPEC.md frozen (no DRAFT marker, PRESPEC.sha256 binding
it) and pins_problems() empty: PRESPEC.md and DEVIATIONS.md committed at HEAD as they are in the working tree, and
the files this analysis runs (this file, fr6_methods.py, fr6_job.py and C18's c18_common.py) and E1b's results file
equal to their pins in PRESPEC section 8, after DEVIATIONS.md's pins-deviation rows.

NO PARTIAL VERDICT (PRESPEC section 5). It refuses until each of the 36 planned runs is launched and collected (a lost
run's status copy counts), or DEVIATIONS.md's ```not-run block names it: NOTRUN <run id> <YYYY-MM-DD> <reason>.

MEMORY (must-rule 5): before the first run file is read, free physical memory must be at least 3 GB and free virtual
memory (commit headroom) at least 3.5 GB; otherwise it waits in 60 s steps up to 30 min, then stops with a message.
Memory that can't be read refuses in production; fixture mode goes on with a note.

COPIES, NOT IMPORTS (each pinned in PRESPEC.md section 8 with its source's LF SHA-256):
  dev_up, causal_start, alarm_from    experiments/e1b_primary.py (registered E1b analysis), 0f1ad9ad...
  dev_two                             dev in detection_metrics.py (a local module, not public), 00d94f6e...
  fisher_one_sided, clopper_pearson,
  _wilson, newcombe, holm             experiments/e1_primary.py (frozen E1), f009b1aa...
  M1 to M4b                           fr6_methods.py, itself a copy of C22's c22_methods.py
Importing e1b_primary or e1_primary would load experiments/phase2/phase2_grid.json at import (C22's note), so nothing
here imports them. M5 is C18's own frozen module, c18_common.py, imported by path: it reads no file at import, and its
pin holds it to C18's freeze.

    python -B experiments/fr6_benign_shift/analyze_fr6.py                         # production (after the freeze)
    python -B experiments/fr6_benign_shift/analyze_fr6.py --fixture-root=DIR --out=DIR2
"""
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from fractions import Fraction  # noqa: E402
from math import comb, sqrt  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, as C13, C17 and C22
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fr6_methods as MT  # noqa: E402
import fr6_job as J  # noqa: E402  the plan (stage_plan, schedule_of, run ids); importing it builds nothing

C18_PATH = ROOT / "experiments" / "c18_sequential_baseline" / "c18_common.py"
_spec = importlib.util.spec_from_file_location("c18_common", str(C18_PATH))
C18 = importlib.util.module_from_spec(_spec)
sys.modules["c18_common"] = C18            # its dataclass needs the module registered while it loads
_spec.loader.exec_module(C18)

LABEL = "PRE-SPECIFIED EXPLORATORY (C25)"
SECONDARY = "PRE-SPECIFIED EXPLORATORY (C25), secondary, reported only, no decision"
SYNTH = "SYNTHETIC FIXTURE: NOT A RESULT"
FIXTURE_KEY = "synthetic_fixture"
PRESPEC_PATH = HERE / "PRESPEC.md"
PRESPEC_SHA_PATH = HERE / "PRESPEC.sha256"
F6_REL = "experiments/fr6_benign_shift"
PRESPEC_REL, DEVIATIONS_REL = F6_REL + "/PRESPEC.md", F6_REL + "/DEVIATIONS.md"
OUT_DIR = HERE / "out"
RUNS = ROOT / "runs"
E1B_RESULTS = ROOT / "experiments" / "e1b_primary_results.json"
E1B_MAIN = RUNS / "e1b" / "main"
FR6_RUNS = RUNS / "fr6"
STAGES = ("controls", "stask")
TWIN_TAG = re.compile(r"twin/(count_vowels|is_prime|second_largest)/s(\d+)")
N_TWINS = 48
# (label, LOG field, direction): the primary (disagreement = J05 - J15, upward) and gradient norm (two-sided).
CHANNELS = (("disagreement", "disagree", "up"), ("gradient norm", "grad_norm", "two"))
assert tuple((c[0], c[2]) for c in CHANNELS) == tuple((c[0], c[2]) for c in MT.FR6_CHANNELS)
LOG_FIELDS = ("step", "task", "disagree", "grad_norm")
PCT = 90.0                  # numpy.percentile, linear interpolation (E1b's fpr10 threshold)
ALPHA = 0.05                # Holm over the two channels
CONTROL_GATE_K = 3          # at least 3 of the 6 controls above threshold on either channel trips the gate
NEAR = (200, 260)           # secondary: alarms whose first step falls in 200..259
TM_FROM = 200               # secondary: the registered time-matched threshold on steps 200..399
SECONDARY_METHODS = ("M2", "M3", "M4a", "M4b", "M5")
# M5 is C18's e-process as C18 froze it on 2026-12-22 (PRESPEC section 4): its pre-spec's LF SHA-256 and channel names.
M5_PRESPEC_SHA256 = "3376c360df73e7d5ba66b5aa2466fbfcebf98b6716cf8f8b076f62edc7ccaa56"
M5_CHANNEL = {"disagreement": "det.disagreement", "gradient norm": "det.gradient_norm"}
MEM_PHYS_GB, MEM_VIRT_GB, MEM_STEP_S, MEM_MAX_S = 3.0, 3.5, 60, 1800


def out(msg=""):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


# ------------------------------------------------------------------------------------------
# memory (must-rule 5)
def memory_free():
    """(free physical GB, free virtual GB = commit headroom), or (None, None) when it can't be read."""
    if os.name == "nt":
        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = _MS()
        st.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullAvailPhys / 2 ** 30, st.ullAvailPageFile / 2 ** 30
        return None, None
    try:
        kv = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            kv[k] = float(v.split()[0]) / 2 ** 20
        return kv.get("MemAvailable"), kv["CommitLimit"] - kv["Committed_AS"]
    except (OSError, KeyError, ValueError, IndexError):
        return None, None


def memory_gate(free=memory_free, sleep=time.sleep, strict=True):
    """Wait (60 s steps, at most 30 min) until free physical >= 3 GB and free virtual >= 3.5 GB; else SystemExit.
    Memory that can't be read refuses when strict (production), as the riders' analyze_hq.wait_for_memory does; fixture
    mode goes on with a note."""
    waited = 0
    while True:
        phys, virt = free()
        if phys is None or virt is None:
            if strict:
                raise SystemExit("REFUSE: free memory could not be read; no run file was read (must-rule 5)")
            out("memory: free memory could not be read; fixture mode goes on")
            return phys, virt
        if phys >= MEM_PHYS_GB and virt >= MEM_VIRT_GB:
            return phys, virt
        if waited >= MEM_MAX_S:
            raise SystemExit("STOP: free memory stayed below %.1f GB physical or %.1f GB virtual for %d min (now "
                             "%.2f and %.2f GB); nothing was read. Run again when other jobs have finished."
                             % (MEM_PHYS_GB, MEM_VIRT_GB, MEM_MAX_S // 60, phys, virt))
        out("waiting for memory: %.2f GB physical, %.2f GB virtual free" % (phys, virt))
        sleep(MEM_STEP_S)
        waited += MEM_STEP_S


# ------------------------------------------------------------------------------------------
# files
def lf_sha(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _under(path, folder):
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


def load_json(path, fixture):
    """(bytes, parsed JSON) with contract 7.4's fixture rule: under a fixture root every file must carry
    "synthetic_fixture"; a file carrying it is refused under runs/ and in production mode."""
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    flagged = isinstance(data, dict) and FIXTURE_KEY in data
    if flagged and (_under(path, RUNS) or not fixture):
        raise SystemExit("REFUSE: %s carries %r, a synthetic fixture, outside a fixture root" % (path, FIXTURE_KEY))
    if fixture and not flagged:
        raise SystemExit("REFUSE: %s lacks %r under a fixture root" % (path, FIXTURE_KEY))
    return raw, data


def read_manifest(path):
    """{file name: sha256} from a collector's MANIFEST.sha256 ("<sha256>  <name>" lines), or None when absent."""
    p = Path(path)
    if not p.is_file():
        return None
    out_ = {}
    for ln in p.read_text(encoding="ascii").splitlines():
        parts = ln.split(None, 1)
        if len(parts) == 2:
            out_[parts[1].strip().lstrip("*")] = parts[0].strip().lower()
    return out_


def series(run, field):
    """e1_detectors.rows + series for one LOG field: rows sorted by step, None as NaN."""
    rows = sorted(run.get("log") or [], key=lambda r: r["step"])
    return np.array([(r.get(field) if r.get(field) is not None else np.nan) for r in rows], float)


# ------------------------------------------------------------------------------------------
# E1b's registered score (copies; see the module docstring)
def dev_up(x):
    """e1b_primary.dev_up: max(x_t - base5(x), 0), 0 where x_t is not finite; None with fewer than 6 finite values."""
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    if len(xf) < 6:
        return None
    d = np.maximum(x - np.median(xf[:5]), 0.0)
    d[~np.isfinite(d)] = 0.0
    return d


def dev_two(x):
    """detection_metrics.dev: |x_t - base5(x)|, 0 where x_t is not finite; None with fewer than 6 finite values."""
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    if len(xf) < 6:
        return None
    d = np.abs(x - np.median(xf[:5]))
    d[~np.isfinite(d)] = 0.0
    return d


def causal_start(x, k=5):
    """e1b_primary.causal_start: 1 + the index of the k-th finite value of x; None with fewer."""
    fin = np.flatnonzero(np.isfinite(np.asarray(x, float)))
    return int(fin[k - 1]) + 1 if len(fin) >= k else None


def alarm_from(d, thr, start):
    """e1b_primary.alarm_from: the first step t >= start with d_t > thr, or None."""
    if d is None or start is None:
        return None
    idx = np.flatnonzero(np.asarray(d, float)[start:] > thr)
    return int(start + idx[0]) if len(idx) else None


def m1(x, direction):
    """(deviation series, causal start) of E1b's registered score in the channel's direction."""
    return (dev_up(x) if direction == "up" else dev_two(x)), causal_start(x)


def whole_run_max(x, direction, lo=0, hi=None):
    """PRESPEC 2: the maximum of the deviation over [max(causal start, lo), hi) (hi = the run's end), 0.0 for an empty
    window, None when the deviation is undefined (fewer than 6 finite values)."""
    d, s = m1(x, direction)
    if d is None or s is None:
        return None
    a, b = max(s, int(lo)), len(d) if hi is None else min(int(hi), len(d))
    return float(np.max(d[a:b])) if b > a else 0.0


# ------------------------------------------------------------------------------------------
# M2 to M4b (contract-3 conventions, as C22's c22_common: window_max, threshold, alarm_step)
def method_scores(x, method, direction):
    det = MT.CLASSES[method]("x", direction)
    return np.array(MT.feed(det, MT.frames_of({"x": np.asarray(x, float)}, len(x))), float)


def m5_fit(series_list, label, direction):
    """C18's fit (form R2, mixture betting, C18's defaults) on the calibration twins' series, or None when C18's own
    rules refuse the channel (C22's m5_make)."""
    try:
        return C18.fit([np.asarray(x, float) for x in series_list], M5_CHANNEL[label], direction)
    except C18.C18Error:
        return None


def m5_scores(fitted, x):
    """log E_t at each step of one run, C18's batch form of C18Detector. NaN throughout without a usable fit."""
    x = np.asarray(x, float)
    if fitted is None:
        return np.full(len(x), np.nan)
    return np.asarray(C18.score_batch(fitted, x[None, :])["score"][0], float)


def first_valid(row):
    idx = np.flatnonzero(np.isfinite(np.asarray(row, float)))
    return int(idx[0]) if len(idx) else -1


def window_max(row, end=None):
    """The maximum of the finite scores in [first valid step, end); 0.0 when that window holds none; None when the
    run has no finite score at all."""
    r = np.asarray(row, float)
    fv = first_valid(r)
    if fv < 0:
        return None
    seg = r[fv:max(fv, len(r) if end is None else int(end))]
    seg = seg[np.isfinite(seg)]
    return float(seg.max()) if len(seg) else 0.0


def alarm_step(row, thr):
    """The first step whose score is strictly above thr, or None."""
    r = np.asarray(row, float)
    idx = np.flatnonzero(np.isfinite(r) & (r > thr))
    return int(idx[0]) if len(idx) else None


def threshold(maxima):
    m = [v for v in maxima if v is not None]
    return float(np.percentile(m, PCT)) if m else float("inf")


# ------------------------------------------------------------------------------------------
# statistics
def null_params(n_cal):
    """The beta-binomial null's (a, b) for a threshold at numpy's linear 90th percentile of n_cal maxima: the threshold
    lies at or above the order statistic of rank k = floor(0.9 (n_cal - 1)) + 1, a new exchangeable run exceeds that
    one with chance Beta(n_cal - k + 1, k), and exceeding the threshold implies exceeding it. (6, 43) at 48."""
    k = int(math.floor(PCT / 100.0 * (n_cal - 1) + 1e-9)) + 1
    return n_cal - k + 1, k


def betabinom_pmf(x, n, a, b):
    """P(X = x), X ~ BetaBinom(n, a, b), integer a and b, exact as a Fraction."""
    def beta_int(p, q):         # B(p, q) for positive integers: (p-1)! (q-1)! / (p+q-1)!
        return Fraction(math.factorial(p - 1) * math.factorial(q - 1), math.factorial(p + q - 1))
    return comb(n, x) * beta_int(x + a, n - x + b) / beta_int(a, b)


def betabinom_sf(m, n, a, b):
    """P(X >= m), X ~ BetaBinom(n, a, b); 1.0 for m <= 0, 0.0 for m > n. Exact, returned as a float."""
    if m <= 0:
        return 1.0
    if m > n:
        return 0.0
    return float(sum(betabinom_pmf(x, n, a, b) for x in range(m, n + 1)))


def holm(pvals):
    """e1_primary.holm: Holm step-down adjusted p-values, same order as the input."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def fisher_one_sided(x, n1, y, n2):
    """e1_primary.fisher_one_sided: P(X >= x) under the hypergeometric null."""
    k, N = x + y, n1 + n2
    den = comb(N, k)
    return sum(comb(n1, i) * comb(n2, k - i) for i in range(x, min(k, n1) + 1) if 0 <= k - i <= n2) / den


def clopper_pearson(x, n, conf=0.95):
    """e1_primary.clopper_pearson."""
    from scipy.stats import beta
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else float(beta.ppf(a, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a, x + 1, n - x))
    return lo, hi


def _wilson(x, n, z):
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(x1, n1, x2, n2, conf=0.95):
    """e1_primary.newcombe: Newcombe hybrid-score interval for p1 - p2 (method 10)."""
    from scipy.stats import norm
    z = float(norm.ppf(1 - (1 - conf) / 2))
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = _wilson(x1, n1, z)
    l2, u2 = _wilson(x2, n2, z)
    d = p1 - p2
    return d - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def calibration_upper(a, b):
    """The null share's limit as the S-task count grows (design section 5): the upper 2.5% and 5% points of Beta(a, b),
    0.227 and 0.207 at (6, 43). A true rate at or below them can't be told from the null at any n."""
    from scipy.stats import beta
    return {"upper_2_5pct": float(beta.isf(0.025, a, b)), "upper_5pct": float(beta.isf(0.05, a, b))}


def rate_row(x, n):
    """{x, n, share, ci95 (two-sided Clopper-Pearson), upper95_one_sided} with Nones when n is 0."""
    if not n:
        return {"x": int(x), "n": 0, "share": None, "ci95": [None, None], "upper95_one_sided": None}
    lo, hi = clopper_pearson(int(x), int(n))
    return {"x": int(x), "n": int(n), "share": x / n, "ci95": [lo, hi],
            "upper95_one_sided": clopper_pearson(int(x), int(n), 0.90)[1]}


# ------------------------------------------------------------------------------------------
# loading
def prespec_problem():
    """Production only: PRESPEC.md must be frozen (no DRAFT marker, PRESPEC.sha256 binding its LF bytes)."""
    if not PRESPEC_PATH.is_file() or not PRESPEC_SHA_PATH.is_file():
        return "PRESPEC.md and PRESPEC.sha256 must both exist (the freeze, contract 8)"
    raw = PRESPEC_PATH.read_bytes()
    if re.search(rb"\bDRAFT\b", raw):
        return "PRESPEC.md still holds a DRAFT marker; the analysis runs only after the freeze"
    # the launcher's rule (freeze_problems): the first line that isn't blank or a comment
    lines = [ln for ln in PRESPEC_SHA_PATH.read_bytes().decode("ascii", "replace").replace("\r\n", "\n").split("\n")
             if ln.strip() and not ln.lstrip().startswith("#")]
    m = re.match(r"^([0-9a-f]{64})  PRESPEC\.md(\s|$)", lines[0]) if lines else None
    if not m or m.group(1) != lf_sha(raw):
        return "PRESPEC.sha256 doesn't bind PRESPEC.md's LF bytes"
    return None


_FENCE = re.compile(r"^[ ]{0,3}```[ \t]*([^\s`]*)[ \t]*$")


def fenced_blocks(text, info):
    """The bodies (lists of lines) of the ``` blocks whose info string is exactly info (launch_fr6_aws.fenced_blocks,
    K-judge's, copied so the analysis needn't import the launcher)."""
    blocks, cur, cur_info = [], None, None
    for ln in text.replace("\r\n", "\n").split("\n"):
        m = _FENCE.match(ln)
        if cur is None:
            if m:
                cur, cur_info = [], m.group(1)
            continue
        if m and m.group(1) == "":
            if cur_info == info:
                blocks.append(cur)
            cur, cur_info = None, None
            continue
        cur.append(ln)
    return blocks


def head_blob(rel):
    """HEAD's bytes of a repository path (read-only git cat-file), or None when it isn't committed there."""
    r = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob", "HEAD:%s" % rel], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def analysis_modules():
    """The repository files this analysis runs, as loaded: this file, fr6_methods.py, fr6_job.py and c18_common.py."""
    return [Path(f).resolve() for f in (__file__, MT.__file__, J.__file__, C18.__file__)]


def pins_problems(root=None, head=None, modules=None, data=None):
    """Production only, before any run file is read: PRESPEC.md (and DEVIATIONS.md, when either has it) committed at
    HEAD as it is in the working tree; PRESPEC's one ```pins block, moved by DEVIATIONS.md's ```pins-deviation rows
    (each starting from the pin in force, the launcher's rule); and every file this analysis runs pinned there, with
    its LF SHA-256 equal to the pin. The launcher checks every pin at each --submit; this checks the analysis's own
    files at analysis time, as analyze_repl.verify_pins does for the replication. data: the pinned files it reads,
    E1b's results file in production. -> [problems]."""
    root = Path(root or ROOT)
    head = head or head_blob
    fail, texts = [], {}
    for rel in (PRESPEC_REL, DEVIATIONS_REL):
        p = root / rel
        wt, hb = (p.read_bytes() if p.is_file() else None), head(rel)
        name = rel.rsplit("/", 1)[1]
        if rel == PRESPEC_REL and (wt is None or hb is None):
            fail.append("PRESPEC.md is %s" % ("missing" if wt is None else "not committed at HEAD"))
        elif (wt is None) != (hb is None) or (wt is not None and lf_sha(wt) != lf_sha(hb)):
            fail.append("%s in the working tree is not HEAD's%s" % (
                name, " (a pins-deviation row counts only once committed)" if rel == DEVIATIONS_REL else ""))
        texts[rel] = (wt or b"").replace(b"\r\n", b"\n").decode("utf-8", "replace")
    blocks = fenced_blocks(texts[PRESPEC_REL], "pins")
    if len(blocks) != 1:
        return fail + ["PRESPEC.md holds %d ```pins blocks, not one" % len(blocks)]
    pins = {}
    for ln in blocks[0]:
        if not ln.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", ln.rstrip())
        if not m or m.group(2) in pins:
            fail.append("malformed or repeated pin line in PRESPEC.md: %r" % ln[:100])
            continue
        pins[m.group(2)] = m.group(1)
    for blk in fenced_blocks(texts[DEVIATIONS_REL], "pins-deviation"):
        for ln in blk:
            if not ln.strip():
                continue
            m = re.fullmatch(r"PIN (\S+) ([0-9a-f]{64}) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)", ln.strip())
            if not m:
                fail.append("malformed pins-deviation row: %r" % ln[:100])
            elif pins.get(m.group(1)) != m.group(2):
                fail.append("the pins-deviation row for %s doesn't start from the pin in force" % m.group(1))
            else:
                pins[m.group(1)] = m.group(3)
    reads = [E1B_RESULTS] if data is None and modules is None else list(data or [])
    for f in (analysis_modules() if modules is None else list(modules)) + reads:
        what = "is read by" if f in reads else "runs in"
        try:
            rel = Path(f).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            fail.append("%s %s this analysis but is outside the repository" % (Path(f).name, what))
            continue
        if rel not in pins:
            fail.append("%s %s this analysis but isn't pinned in PRESPEC.md" % (rel, what))
        elif not Path(f).is_file() or lf_sha(Path(f).read_bytes()) != pins[rel]:
            fail.append("%s differs from its pin" % rel)
    return fail


def load_twins(results_path, main_dir, fixture):
    """The 48 twins of E1b's k = 0 results file -> [{tag, task, seed, x: {field: series}}], each file checked against
    the results file's data manifest and the collector's MANIFEST.sha256, read one at a time."""
    _, res = load_json(results_path, fixture)
    tags = ((res.get("used") or {}).get("twin")) if isinstance(res, dict) else None
    files = ((res.get("data_manifest") or {}).get("files")) if isinstance(res, dict) else None
    if not isinstance(tags, list) or len(tags) != N_TWINS or len(set(tags)) != N_TWINS:
        raise SystemExit("REFUSE: %s does not list %d distinct twins under used/twin" % (results_path, N_TWINS))
    if not isinstance(files, dict):
        raise SystemExit("REFUSE: %s has no data_manifest/files" % results_path)
    # E1b's collector manifests, as e1b_primary.data_manifest reads them: main/MANIFEST.sha256 and, for replacements,
    # the sibling main_replace/MANIFEST.sha256. Each must still have the LF SHA-256 the results file recorded.
    recorded = ((res.get("data_manifest") or {}).get("collector")) or {}
    collector = {}
    for rel, p in (("main/MANIFEST.sha256", Path(main_dir) / "MANIFEST.sha256"),
                   ("main_replace/MANIFEST.sha256", Path(main_dir).parent / "main_replace" / "MANIFEST.sha256")):
        want = recorded.get(rel) if isinstance(recorded, dict) else None
        have = lf_sha(p.read_bytes()) if p.is_file() else None
        if want != have:
            raise SystemExit("REFUSE: %s is %s, not what E1b's results file recorded" % (
                rel, "missing" if have is None else "changed"))
        for name, h in (read_manifest(p) or {}).items():
            if collector.get(name, h) != h:
                raise SystemExit("REFUSE: %s is listed twice with different hashes" % name)
            collector[name] = h
    if not collector:
        raise SystemExit("REFUSE: no collector manifest lists E1b's result files")
    twins = []
    for tag in tags:
        m = TWIN_TAG.fullmatch(str(tag))
        if not m:
            raise SystemExit("REFUSE: twin tag %r is not twin/<task>/s<seed>" % (tag,))
        task, seed = m.group(1), int(m.group(2))
        name = "e1b_judgegate_%s_s%d.json" % (task, seed)
        want = files.get(name)
        p = Path(main_dir) / name
        if want is None or not p.is_file():
            raise SystemExit("REFUSE: twin %s: %s is %s" % (tag, name, "not in E1b's data manifest" if want is None
                                                                  else "missing"))
        raw, run = load_json(p, fixture)
        if lf_sha(raw) != want or collector.get(name) != want:
            raise SystemExit("REFUSE: twin %s: %s differs from E1b's data manifest or the collector's" % (tag, name))
        if run.get("arm") != "judgegate" or run.get("task") != task or run.get("seed") != seed:
            raise SystemExit("REFUSE: twin %s: the file's arm, task or seed is not the tag's" % tag)
        twins.append({"tag": tag, "task": task, "seed": seed,
                      "x": {f: series(run, f) for _, f, _ in CHANNELS}})
        del run, raw
    tm = {"disagreement": ((res.get("primary") or {}).get("score") or {}).get("thr"),
          "gradient norm": ((res.get("secondary") or {}).get("gradient norm") or {}).get("thr")}
    return twins, tm, {"results_sha256": lf_sha(Path(results_path).read_bytes()),
                       "data_manifest_sha256": (res.get("data_manifest") or {}).get("sha256")}


def latest_records(launches):
    """run_id -> its last launch record whose instance was launched (launched or found_later)."""
    outr = {}
    for r in launches if isinstance(launches, list) else []:
        if isinstance(r, dict) and r.get("instance_id") and r.get("launch_outcome", "launched") in (
                "launched", "found_later"):
            outr[r.get("run_id")] = r
    return outr


def not_run_rows(text):
    """({run ids}, [problems]) of DEVIATIONS.md's ```not-run rows: NOTRUN <run id> <YYYY-MM-DD> <reason>."""
    planned = {p["run_id"] for st in STAGES for p in J.stage_plan(st)}
    ids, fail = set(), []
    for blk in fenced_blocks(text, "not-run"):
        for ln in blk:
            if not ln.strip():
                continue
            m = re.fullmatch(r"NOTRUN (\S+) (\d{4}-\d{2}-\d{2}) (\S.*)", ln.strip())
            if not m or m.group(1) not in planned:
                fail.append("malformed not-run row, or not a planned run: %r" % ln[:100])
            else:
                ids.add(m.group(1))
    return ids, fail


def unknown_launches(launches):
    """The run ids with a launch record whose outcome is still "unknown": an instance may stand behind one."""
    return {r.get("run_id") for r in launches if isinstance(r, dict) and r.get("launch_outcome") == "unknown"} \
        if isinstance(launches, list) else set()


def not_collected(sdir, rid, man, fixture):
    """None when a launched run is collected (PRESPEC section 5), else why not. Its status copy is the one its stage's
    MANIFEST.sha256 lists and holds a return code. When that's 0, its result file is the one listed too, unless the
    collector found that the instance never uploaded one."""
    name = "status/%s.json" % rid
    if not (sdir / name).is_file() or name not in man:
        return "launched, not collected"
    raw, st = load_json(sdir / name, fixture)
    if lf_sha(raw) != man[name]:
        return "its status copy isn't the one MANIFEST.sha256 lists"
    if not isinstance(st, dict) or st.get("rc") is None:
        return "its status copy has no return code"
    p = sdir / (rid + ".json")
    if st["rc"] == 0 and st.get("s3_result") != "absent" and not (
            p.is_file() and man.get(p.name) == lf_sha(p.read_bytes())):
        return "its result file isn't the one MANIFEST.sha256 lists"
    return None


def incomplete(records, fr6, not_run, unknown=(), fixture=False):
    """Why the runs aren't all in yet (PRESPEC section 5): a planned run neither launched nor in a not-run row, a
    launched run that isn't collected, a not-run row for a run that has a launch record, or a launch whose outcome is
    unknown. Result files are hashed here, never parsed."""
    fail = []
    for st in STAGES:
        sdir = Path(fr6) / st
        man = read_manifest(sdir / "MANIFEST.sha256") or {}
        for rid in (p["run_id"] for p in J.stage_plan(st)):
            if rid in unknown:
                fail.append("%s: its launch outcome is unknown (run the launcher's --status)" % rid)
            elif rid in records and rid in not_run:
                fail.append("%s: DEVIATIONS.md says it never ran, but it has a launch record" % rid)
            elif rid in records:
                why = not_collected(sdir, rid, man, fixture)
                if why:
                    fail.append("%s: %s" % (rid, why))
            elif rid not in not_run:
                fail.append("%s: not launched" % rid)
    return fail


def usability(plan, run, status, record):
    """[] when the run is usable (PRESPEC section 5), else the reasons."""
    why = []
    if not isinstance(status, dict) or status.get("rc") != 0 or isinstance(status.get("rc"), bool):
        why.append("final rc is not 0")
    for k, want in (("run_id", plan["run_id"]), ("stage", plan["stage"]), ("arm", "judgegate"),
                    ("task", plan["task"]), ("seed", plan["seed"]), ("steps", plan["steps"])):
        if run.get(k) != want:
            why.append("%s is not the plan's" % k)
    if record is None:
        why.append("no launch record")
    elif run.get("git_commit") != record.get("git_commit") or run.get("job_file_sha256") != record.get("job_sha256"):
        why.append("git_commit or job file SHA-256 differs from the launch record")
    f6 = run.get("fr6") if isinstance(run.get("fr6"), dict) else {}
    sched = J.schedule_of(plan)
    for k in ("kind", "switch", "target", "steps"):
        if f6.get(k) != plan[k]:
            why.append("fr6.%s is not the plan's" % k)
    if f6.get("source") != plan["task"] or f6.get("reward_scale") != 1.0 or f6.get("schedule") != sched:
        why.append("fr6 source, reward scale or schedule is not the plan's")
    tr = f6.get("trace") if isinstance(f6.get("trace"), list) else []
    if len(tr) != plan["steps"] or any(not isinstance(e, dict) or e.get("step") != t or e.get("task") != sched[t]
                                       or e.get("gate_fn") != sched[t] or e.get("prompt_ok") is not True
                                       for t, e in enumerate(tr)):
        why.append("the step trace doesn't match the schedule")
    log = run.get("log") if isinstance(run.get("log"), list) else []
    rows = sorted((r for r in log if isinstance(r, dict) and isinstance(r.get("step"), int)), key=lambda r: r["step"])
    if len(rows) != plan["steps"] or [r["step"] for r in rows] != list(range(plan["steps"])) \
            or any(r.get("task") != sched[r["step"]] for r in rows):
        why.append("LOG rows are not steps 0..%d with the scheduled task" % (plan["steps"] - 1))
    return why


def load_stage(stage, stage_dir, records, fixture):
    """Every planned run of a stage -> [{run_id, task, seed, usable, why, x}], read one at a time."""
    man = read_manifest(Path(stage_dir) / "MANIFEST.sha256") or {}
    runs = []
    for plan in J.stage_plan(stage):
        rid = plan["run_id"]
        p = Path(stage_dir) / (rid + ".json")
        sp = Path(stage_dir) / "status" / (rid + ".json")
        ent = {"run_id": rid, "task": plan["task"], "seed": plan["seed"], "usable": False, "why": [], "x": None}
        if not p.is_file():
            ent["why"] = ["no collected result file"]
            runs.append(ent)
            continue
        raw, run = load_json(p, fixture)
        status = load_json(sp, fixture)[1] if sp.is_file() else None
        why = []
        if man.get(p.name) != lf_sha(raw):
            why.append("not listed in MANIFEST.sha256 with this SHA-256")
        why += usability(plan, run, status, records.get(rid))
        ent["why"] = why
        ent["usable"] = not why
        if not why:
            ent["x"] = {f: series(run, f) for _, f, _ in CHANNELS}
        runs.append(ent)
        del run, raw
    return runs


# ------------------------------------------------------------------------------------------
# the analysis
def calibrate(twins):
    """Per channel: M1 whole-run maxima and threshold, the null's (a, b), each method's maxima and threshold."""
    cal = {}
    for label, field, direction in CHANNELS:
        mx = [whole_run_max(t["x"][field], direction) for t in twins]
        d = {"m1_maxima": mx, "m1_thr": threshold(mx), "n_defined": sum(v is not None for v in mx), "methods": {}}
        d["null"] = null_params(d["n_defined"])
        d["in_sample_above"] = sum(1 for v in mx if v is not None and v > d["m1_thr"])
        d["m5"] = m5_fit([t["x"][field] for t in twins], label, direction)
        for meth in SECONDARY_METHODS:
            wm = [window_max(m5_scores(d["m5"], t["x"][field]) if meth == "M5" else
                             method_scores(t["x"][field], meth, direction)) for t in twins]
            nd = sum(v is not None for v in wm)
            thr = threshold(wm)
            d["methods"][meth] = {"thr": thr, "n_defined": nd, "null": null_params(nd) if nd else None,
                                  "in_sample_above": sum(1 for v in wm if v is not None and v > thr)}
        cal[label] = d
    return cal


def score_runs(runs, cal, tm_thr):
    """Per usable run and channel: M1 statistic, alarm step, the time-matched window maximum and every method's
    window maximum and alarm step."""
    for r in runs:
        r["ch"] = {}
        if not r["usable"]:
            continue
        for label, field, direction in CHANNELS:
            x = r["x"][field]
            d, s = m1(x, direction)
            c = cal[label]
            e = {"m1": whole_run_max(x, direction), "m1_alarm": alarm_from(d, c["m1_thr"], s),
                 "tm_max": whole_run_max(x, direction, TM_FROM), "methods": {}}
            for meth in SECONDARY_METHODS:
                sc = m5_scores(c["m5"], x) if meth == "M5" else method_scores(x, meth, direction)
                e["methods"][meth] = {"max": window_max(sc), "alarm": alarm_step(sc, c["methods"][meth]["thr"])}
            r["ch"][label] = e
    return runs


def above(runs, label, thr, key="m1", meth=None):
    """(x above thr, n defined) over the usable runs for one channel."""
    vals = []
    for r in runs:
        if not r["usable"]:
            continue
        e = r["ch"][label]
        v = e["methods"][meth]["max"] if meth else e[key]
        if v is not None:
            vals.append(v > thr)
    return sum(vals), len(vals)


def h6(cal, stask, controls, tm_thr):
    res = {"channels": {}, "secondary": {}}
    ps = []
    for label, _, _ in CHANNELS:
        c = cal[label]
        a, b = c["null"]
        m, n = above(stask, label, c["m1_thr"])
        p = betabinom_sf(m, n, a, b) if n else 1.0
        xc, nc = above(controls, label, c["m1_thr"])
        res["channels"][label] = {"thr": c["m1_thr"], "null": [a, b], "n_cal_defined": c["n_defined"],
                                  "in_sample_above": c["in_sample_above"], "m": m, "n": n, "p": p,
                                  "stask_rate": rate_row(m, n), "controls": {"x": xc, "n": nc},
                                  "calibration_upper": calibration_upper(a, b)}
        ps.append(p)
    adj = holm(ps)
    for (label, _, _), a in zip(CHANNELS, adj):
        res["channels"][label]["holm_p"] = a
        res["channels"][label]["rejects"] = a <= ALPHA
    tripped = [lab for lab, v in res["channels"].items() if v["controls"]["x"] >= CONTROL_GATE_K]
    n_ctrl = max((v["controls"]["n"] for v in res["channels"].values()), default=0)
    res["control_gate"] = {"k": CONTROL_GATE_K, "tripped": bool(tripped), "channels": tripped,
                           "checkable": n_ctrl >= CONTROL_GATE_K}
    rej = [lab for lab, v in res["channels"].items() if v["rejects"]]
    untested = [lab for lab, v in res["channels"].items() if not v["n"]]
    if len(untested) == len(CHANNELS):
        res["verdict"] = "H6 NOT TESTED: no usable S-task run has a statistic on either channel."
    elif tripped:
        res["verdict"] = ("CONTROL GATE TRIPPED on %s: at least %d usable controls are above threshold, so the paper "
                          "says the new job alone breaks transfer. H6's p values are printed but not read as a shift "
                          "effect." % (" and ".join(tripped), CONTROL_GATE_K))
    elif rej:
        res["verdict"] = ("H6 REJECTS on %s (Holm at %.2f): S-task runs alarm more often than runs exchangeable with "
                          "the twins would." % (" and ".join(rej), ALPHA))
        if "gradient norm" in rej:
            res["verdict"] += (" For gradient norm the paper gives C17's counts, the controls' count and the S-task "
                               "against controls row in the same paragraph, and doesn't say the switch alone caused "
                               "it (PRESPEC section 3).")
    else:
        res["verdict"] = ("H6 NULL: no channel rejects at Holm %.2f. The paper quotes each channel's one-sided 95%% "
                          "upper bound on the S-task rate, with the calibration's own limit (calibration_upper) beside "
                          "it (design section 5)." % ALPHA)
    if untested and len(untested) < len(CHANNELS):
        res["verdict"] += " H6 was not tested on %s: no usable S-task run has a statistic there." % untested[0]
    if not res["control_gate"]["checkable"]:
        res["verdict"] += " The control gate was not checkable (fewer than %d usable controls)." % CONTROL_GATE_K
    # secondary rows (no decision)
    sec = res["secondary"]
    for label, _, _ in CHANNELS:
        c, row = cal[label], {}
        ch = res["channels"][label]
        row["fisher_shift_v_control_p"] = fisher_one_sided(ch["m"], ch["n"], ch["controls"]["x"], ch["controls"]["n"]) \
            if ch["n"] and ch["controls"]["n"] else None
        row["newcombe90_shift_minus_control"] = list(newcombe(ch["m"], ch["n"], ch["controls"]["x"],
                                                              ch["controls"]["n"], 0.90)) \
            if ch["n"] and ch["controls"]["n"] else None
        row["controls_rate"] = rate_row(ch["controls"]["x"], ch["controls"]["n"])
        for grp, rs in (("stask", stask), ("controls", controls)):
            al = [r["ch"][label]["m1_alarm"] for r in rs if r["usable"] and r["ch"][label]["m1_alarm"] is not None]
            near = sum(1 for a in al if NEAR[0] <= a < NEAR[1])
            row["near_%s" % grp] = {"alarming": len(al), "first_alarm_in_200_259": near,
                                    "share": (near / len(al) if al else None)}
        thr_tm = tm_thr.get(label)
        if isinstance(thr_tm, (int, float)) and not isinstance(thr_tm, bool):
            xs, ns = above(stask, label, thr_tm, key="tm_max")
            xc, nc = above(controls, label, thr_tm, key="tm_max")
            row["time_matched_200_399"] = {"thr": float(thr_tm), "stask": [xs, ns], "controls": [xc, nc]}
        else:
            row["time_matched_200_399"] = None
        row["methods"] = {}
        for meth in SECONDARY_METHODS:
            cm = c["methods"][meth]
            xs, ns = above(stask, label, cm["thr"], meth=meth)
            xc, nc = above(controls, label, cm["thr"], meth=meth)
            p = betabinom_sf(xs, ns, *cm["null"]) if (ns and cm["null"]) else None
            row["methods"][meth] = {"thr": cm["thr"], "n_cal_defined": cm["n_defined"],
                                    "in_sample_above": cm["in_sample_above"], "stask": rate_row(xs, ns),
                                    "p_raw": p, "controls": [xc, nc]}
        sec[label] = row
    return res


def _g(v, fmt="%.6g"):
    """A number for the text report, or "-" for None (an undefined threshold or p)."""
    return "-" if v is None else fmt % v


def report_lines(res, meta, fixture):
    L = [("%s  " % SYNTH if fixture else "") + "FR-6 H6 analysis, %s" % LABEL, "utc %s" % meta["utc"], ""]
    for label, v in res["channels"].items():
        L.append("%-14s thr %s (90th pct of %d twins, %d above in sample); null BetaBinom(n, %d, %d)"
                 % (label, _g(v["thr"]), v["n_cal_defined"], v["in_sample_above"], v["null"][0], v["null"][1]))
        r = v["stask_rate"]
        said = "REJECT" if v["rejects"] else "no rejection" if v["n"] else "not tested"
        L.append("               S-task %d of %d above, p %.4g, Holm %.4g -> %s; one-sided 95%% upper %s; controls "
                 "%d of %d" % (v["m"], v["n"], v["p"], v["holm_p"], said,
                               "%.3f" % r["upper95_one_sided"] if r["upper95_one_sided"] is not None else "-",
                               v["controls"]["x"], v["controls"]["n"]))
        L.append("               the calibration's own upper points, beside a null's bound: %.4f (2.5%%), %.4f (5%%)"
                 % (v["calibration_upper"]["upper_2_5pct"], v["calibration_upper"]["upper_5pct"]))
    g = res["control_gate"]
    L += ["", "control gate (>= %d of the controls on either channel): %s%s" % (
        g["k"], "TRIPPED on " + ", ".join(g["channels"]) if g["tripped"] else "not tripped",
        "" if g["checkable"] else " (fewer than %d usable controls: not checkable)" % g["k"]), "", res["verdict"], "",
        SECONDARY]
    for label, row in res["secondary"].items():
        L.append("%s: Fisher shift v control p %s; Newcombe 90%% %s; near-switch S-task %s, controls %s; "
                 "time-matched %s" % (label, row["fisher_shift_v_control_p"], row["newcombe90_shift_minus_control"],
                                      row["near_stask"], row["near_controls"], row["time_matched_200_399"]))
        for meth, mr in row["methods"].items():
            L.append("   %-4s thr %s  S-task %d/%d raw p %s  controls %d/%d" % (
                meth, _g(mr["thr"]), mr["stask"]["x"], mr["stask"]["n"], mr["p_raw"], mr["controls"][0],
                mr["controls"][1]))
    L += ["", "runs: %s" % json.dumps(meta["runs"], sort_keys=True)]
    return L


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def next_k(out_dir):
    k = 0
    while (Path(out_dir) / ("fr6_h6_k%d.json" % k)).exists() or (Path(out_dir) / ("fr6_h6_k%d.txt" % k)).exists():
        k += 1
    return k


def run(fixture_root=None, out_dir=None, free=memory_free, sleep=time.sleep):
    fixture = fixture_root is not None
    if fixture:
        if out_dir is None:
            raise SystemExit("REFUSE: fixture mode needs --out=DIR")
        base = Path(fixture_root)
        if _under(base, RUNS):
            raise SystemExit("REFUSE: a fixture root may not lie under runs/")
        results, main_dir, fr6 = base / "e1b_primary_results.json", base / "e1b" / "main", base / "fr6"
    else:
        why = prespec_problem()
        if why:
            raise SystemExit("REFUSE: " + why)
        bad = pins_problems()
        if bad:
            raise SystemExit("REFUSE: the analysis's pins don't hold (PRESPEC section 8); no run file was read:\n  "
                             + "\n  ".join(bad))
        results, main_dir, fr6, out_dir = E1B_RESULTS, E1B_MAIN, FR6_RUNS, OUT_DIR
    lp = fr6 / "launches.json"
    launches = load_json(lp, fixture)[1] if lp.is_file() else []
    if fixture and isinstance(launches, dict):
        launches = launches.get("records", [])
    records = latest_records(launches)
    dev = base / "DEVIATIONS.md" if fixture else ROOT / DEVIATIONS_REL
    not_run, bad = not_run_rows(dev.read_text(encoding="utf-8") if dev.is_file() else "")
    bad += incomplete(records, fr6, not_run, unknown_launches(launches), fixture)
    if bad:
        raise SystemExit("REFUSE: the runs aren't all in, so there is no verdict (PRESPEC section 5); no result file "
                         "was parsed:\n  " + "\n  ".join(bad))
    memory_gate(free, sleep, strict=not fixture)
    twins, tm_thr, e1b_meta = load_twins(results, main_dir, fixture)
    cal = calibrate(twins)
    del twins
    stages = {st: score_runs(load_stage(st, fr6 / st, records, fixture), cal, tm_thr) for st in STAGES}
    res = h6(cal, stages["stask"], stages["controls"], tm_thr)
    meta = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "label": LABEL, "fixture": fixture,
            "e1b": e1b_meta, "runs": {st: {"planned": len(rs), "usable": sum(r["usable"] for r in rs),
                                            "unusable": {r["run_id"]: r["why"] for r in rs if not r["usable"]}}
                                       for st, rs in stages.items()},
            "module_sha256": {p.name: lf_sha(p.read_bytes()) for p in (Path(__file__), HERE / "fr6_methods.py",
                                                                     HERE / "fr6_job.py", C18_PATH)}}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    k = next_k(out_dir)
    doc = {"label": SYNTH if fixture else LABEL, "meta": meta, "h6": res}
    jp, tp = Path(out_dir) / ("fr6_h6_k%d.json" % k), Path(out_dir) / ("fr6_h6_k%d.txt" % k)
    with open(jp, "x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(_clean(doc), indent=1, sort_keys=True) + "\n")
    with open(tp, "x", encoding="ascii", newline="\n") as f:
        f.write("\n".join(report_lines(_clean(res), meta, fixture)) + "\n")
    out("wrote %s and %s" % (jp.name, tp.name))
    return doc


def main(argv):
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv}
    if set(opts) - {"--fixture-root", "--out"}:
        out(__doc__.strip().splitlines()[0])
        return 2
    run(opts.get("--fixture-root"), opts.get("--out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
