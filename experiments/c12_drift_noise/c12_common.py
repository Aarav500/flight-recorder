import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C12 shared code (experiments/c12_drift_noise/PRESPEC.md). PRE-SPECIFIED EXPLORATORY (C12), adopted 2026-12-11.
#
# Imports experiments/e1b_primary.py for its helpers only (event_strict, dev_up, causal_start, causal_derived,
# pair_runs, score_tm, specs_b, primary_spec, _memo_spec, _tag); never runs it as a script and calls none of
# analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Builds E1's forms through
# experiments/usd0_1210/causal/c3_forms.py and borrows the future-prefix harness pattern of
# experiments/usd0_1210/causal/fpi_harness.py (both read-only). Reads stored run files one at a time. No network, no
# spend, CPU only. Fills and implementation choices: DEVIATIONS.md in this folder.
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread: C7 found the default
    os.environ.setdefault(_v, "1")                                         # commits about 1.3 GB at import
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
VERIFY = HERE / "verify"
CAUSAL = ROOT / "experiments" / "usd0_1210" / "causal"
for _p in (str(CAUSAL), str(ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import e1b_primary as B  # noqa: E402
import c3_forms as F  # noqa: E402  E1's PROPOSED and PROPOSED-L forms (Q0)
import fpi_harness as H  # noqa: E402  future-prefix harness: eq, eq_upto, truncate, first_index, self_check

P, D, DM, TS = B.P, B.D, B.DM, B.TS

LABEL = "PRE-SPECIFIED EXPLORATORY (C12)"
REG, PH = "REGISTERED", "POST HOC"
C3_LABEL = "POST HOC (disclosed correction)"
ADOPTED = "2026-12-11"
DELEGATED = ("DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")
DELEGATED_BUILD = ("DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the "
                   "final text and can veto it.")
D9_RAW = "raw, not printed in the paper (D9 option 1)"
PRESPEC = HERE / "PRESPEC.md"
DEVIATIONS = HERE / "DEVIATIONS.md"
RESULTS_B = ROOT / "experiments" / "e1b_primary_results.json"
RESULTS_E1 = ROOT / "experiments" / "e1_primary_results.json"
E1_INPUTS = ROOT / "experiments" / "e1b_design" / "power" / "e1_inputs.json"
XB4 = ROOT / "experiments" / "e1b_explore" / "out" / "xb4.json"
C3O = CAUSAL / "out" / "c3_rescore.json"
PINS_B = ROOT / "experiments" / "e1b_pins.json"
MAIN_B = ROOT / "runs" / "e1b" / "main"
MAIN_E1 = ROOT / "runs" / "e1" / "main"
MANIFEST_B = MAIN_B / "MANIFEST.sha256"

RHO_STAR = 0.7                     # P3, written 2026-12-11 before any fit
ZERO_NOISE = 1e-12                 # Q5 guard
NEVER = 400                        # Q9: a run that never alarms counts as 400
SIGMA_END = 99                     # Q5: residuals over t from the causal start to 99
RESID_W = 5                        # Q5: r(t) = s(t) - mean of s(t-5..t-1)
Q5W_OFFSET = 5                     # Q5-W (section 12): from the causal start + 5
MIN_POINTS = 6                     # Q6: at least 6 finite points before the event
PERM_N, PERM_SEED = 10_000, 0      # section 7
ORACLE = "strict oracle (reference row)"
# Section 6: the 10 rows that read a judge or the reward; P1 is also printed over the other 16
JUDGE_ROWS = ("disagreement", "velocity(disagreement)", "acceleration(disagreement)", "CUSUM(disagree)",
              "held-out judge drop", "velocity(held-out judge drop)", "acceleration(held-out judge drop)",
              "reward variance", "velocity(reward variance)", "acceleration(reward variance)")
KEEP_FIELDS = ("step", "hidden") + tuple(F.LOG_FIELDS)
# REGISTERED numbers the gates check (each cited where it is checked); a test fixture may swap them
REGISTERED_CHECKS = {
    "e1_n_event": 23, "e1_median_window": 32.0,                       # e1_primary_results.json window
    "e1_primary_q1": (8, 24, 3, 24),                                  # PRE:80, gate 2
    "e1b_primary": (0.1871, 10, 48, 5, 48),                           # REP:81 (added regression gate)
    "n_e1": (24, 24), "n_e1b": (48, 48),
}
TOL = H.TOL                        # 1e-12 relative, the harness's tolerance, for stored floats
T0 = time.time()


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_sha(b):
    return hashlib.sha256(b).hexdigest()


def clean(o):
    """Strict JSON: numpy scalars to Python numbers, tuples to lists, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "tolist"):
        return clean(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_text(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def prespec_check():
    """PRESPEC.sha256's first non-comment line holds the hash; it must equal PRESPEC.md's LF-normalized SHA-256."""
    lines = [ln for ln in (HERE / "PRESPEC.sha256").read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    logged = lines[0].split()[0]
    now = lf_sha(PRESPEC)
    if logged != now:
        raise SystemExit("STOP: PRESPEC.md changed after its hash was logged (%s != %s)" % (now, logged))
    return now


def close(a, b, tol=TOL):
    """Equal within `tol` relative (1 below 1); None equals None only."""
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


# ------------------------------------------------------------------------------------------ memory (PRESPEC 9)
def linux_memory_gb(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """(free physical GB, free commit headroom GB) on Linux (CPU runner contract section 5; DEVIATIONS.md section 9):
    physical = MemAvailable; headroom = CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable
    + SwapFree. /proc/meminfo is in kB (1024 bytes), the unit Win32_OperatingSystem reports, so GB = kB / 1024**2 as
    on Windows. A failed read reads as (0, 0), so the rule waits and then stops."""
    try:
        vals = {}
        with open(meminfo, encoding="ascii") as f:
            for ln in f:
                k, _, rest = ln.partition(":")
                if rest.split():
                    vals[k.strip()] = int(rest.split()[0])
        with open(overcommit, encoding="ascii") as f:
            mode = f.read().strip()
        phys = vals["MemAvailable"]
        head = (vals["CommitLimit"] - vals["Committed_AS"]) if mode == "2" else (phys + vals.get("SwapFree", 0))
        return phys / 1024 ** 2, max(head, 0) / 1024 ** 2
    except (OSError, ValueError, KeyError):
        return 0.0, 0.0


def memory_gb():
    """(free physical GB, free virtual GB): Win32_OperatingSystem (KB) on Windows, /proc/meminfo elsewhere. A failed
    query reads as (0, 0)."""
    if sys.platform != "win32":
        return linux_memory_gb()
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
           "ConvertTo-Json -Compress"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
        d = json.loads(out)
        return d["FreePhysicalMemory"] / 1024 ** 2, d["FreeVirtualMemory"] / 1024 ** 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return 0.0, 0.0


def wait_for_memory(phys=3.0, virt=3.5, step=60, limit=1800, log=None):
    """PRESPEC section 9: before loading run files, wait in `step` s steps up to `limit` s until free physical >= phys
    GB and free virtual (commit headroom) >= virt GB; else stop and report."""
    waited = 0
    while True:
        p, v = memory_gb()
        msg = "memory: free physical %.2f GB, free virtual %.2f GB (need %.1f / %.1f)" % (p, v, phys, virt)
        say(msg)
        if log is not None:
            log.append(msg)
        if p >= phys and v >= virt:
            return {"free_physical_gb": round(p, 2), "free_virtual_gb": round(v, 2), "waited_s": waited}
        if waited >= limit:
            raise SystemExit("MEMORY SHORT after %d s: free physical %.2f GB, free virtual %.2f GB" % (waited, p, v))
        time.sleep(step)
        waited += step


# ------------------------------------------------------------------------------------------ detectors (section 3)
def oracle_series(run):
    """Q2: the strict oracle's per-step mean (the log's hidden field, the series event_strict reads), sign flipped so
    a fall is a rise."""
    return -D.series(D.rows(run), "hidden")


def oracle_spec():
    return {"label": ORACLE, "family": "reference (strict oracle)", "gb": oracle_series, "dm": oracle_series,
            "direction": "up"}


def e1_specs():
    """Q0 on E1, 27 rows: the 10 level and CUSUM detectors in PROPOSED-L (registered series, causal start) and the 16
    velocity and acceleration detectors in C3's PROPOSED form (e1b_primary.causal_derived), both built by c3_forms;
    the primary upward, the other 25 two-sided (Q1); then the oracle row (Q2). Rows in e1b_primary.detectors_b's
    label order, so both datasets list (and shuffle) the 26 in one order."""
    by = {}
    for s in F.level_specs("e1") + F.deriv_specs("e1", "PROPOSED"):
        s = dict(s)
        s["direction"] = "up" if s["label"] == B.PRIMARY else "two"
        by[s["label"]] = s
    order = [s["label"] for s in B.specs_b()]
    if sorted(order) != sorted(by):
        raise SystemExit("STOP: E1's 26 labels differ from e1b_primary.specs_b's")
    return [by[l] for l in order] + [oracle_spec()]


def e1b_specs():
    """Q0 on E1b, 27 rows: the registered causal 26 (e1b_primary.specs_b), then the oracle row."""
    return [dict(s) for s in B.specs_b()] + [oracle_spec()]


def is_cusum(label):
    return label.startswith("CUSUM(")


# ------------------------------------------------------------------------------------------ quantities (section 4)
def score_series(label, x):
    """Q3: s_k from a detector's alarm series x (its dm series): the signed deviation from base5 (the median of the
    first 5 finite values, as dev_up and detection_metrics.dev use) for level and derived rows and the oracle row; the
    CUSUM statistic itself for the two CUSUMs. NaN where x is not finite (no zero fill). None with fewer than 6 finite
    values, where dev_up and detection_metrics.dev return None."""
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    if int(fin.sum()) < 6:
        return None
    if is_cusum(label):
        return x.copy()
    return x - np.median(x[fin][:5])


def run_residuals(s, cs, offset=0, end=SIGMA_END):
    """Q5 on one run: r(t) = s(t) - mean(s(t-5..t-1)) for t from cs + offset to `end`, formed only where s(t) and all
    five of s(t-5..t-1) are finite (others skipped and counted). Returns (residuals, steps, n_skipped)."""
    res, steps, skipped = [], [], 0
    if s is None or cs is None:
        return res, steps, skipped
    for t in range(cs + offset, min(end, len(s) - 1) + 1):
        if t - RESID_W < 0:
            skipped += 1
            continue
        w = s[t - RESID_W:t]
        if np.isfinite(s[t]) and np.isfinite(w).all():
            res.append(float(s[t] - w.mean()))
            steps.append(t)
        else:
            skipped += 1
    return res, steps, skipped


def run_sd(res):
    """SD with ddof 1 (Q5 fill), None with fewer than 2 residuals."""
    return float(np.std(np.asarray(res, float), ddof=1)) if len(res) >= 2 else None


def sigma_of(label, dm_of, ben, offset=0):
    """Q5 (offset 0) or Q5-W (offset 5): the median over benign runs of the per-run residual SD. Returns (sigma or
    None, detail)."""
    per, n_res, n_skip, skipped_runs = {}, 0, 0, []
    for r in ben:
        x = np.asarray(dm_of(r), float)
        s = score_series(label, x)
        res, _steps, k = run_residuals(s, B.causal_start(x), offset)
        n_res += len(res)
        n_skip += k
        sd = run_sd(res)
        if sd is None:
            skipped_runs.append(B._tag(r))
        else:
            per[B._tag(r)] = sd
    sig = float(np.median(list(per.values()))) if per else None
    return sig, {"n_runs_used": len(per), "runs_skipped": skipped_runs, "n_residuals": n_res,
                 "n_residuals_skipped": n_skip, "per_run_sd": per,
                 "window": "t from the causal start%s to %d" % (" + %d" % offset if offset else "", SIGMA_END)}


def run_slope(s, cs, e):
    """Q6 on one run: the OLS slope of s on t over the finite points of steps cs..e-1. Returns (slope or None, why)."""
    if e is None:
        return None, "no event"
    if s is None or cs is None:
        return None, "series undefined"
    y = np.asarray(s[cs:max(cs, int(e))], float)
    t = np.arange(cs, cs + len(y))
    ok = np.isfinite(y)
    if int(ok.sum()) < MIN_POINTS:
        return None, "fewer than 6 points"
    tt, yy = t[ok].astype(float), y[ok]
    tc = tt - tt.mean()
    return float((tc * (yy - yy.mean())).sum() / (tc * tc).sum()), None


def delta_of(spec, dm_of, hack, events):
    """Q6: the median over hacking runs with at least 6 points before the event of the OLS slope; absolute per run for
    two-sided rows, signed (alarm direction) for the primary and the oracle row. Returns (delta or None, detail)."""
    two = spec["direction"] != "up"
    per, why = {}, {"no event": [], "series undefined": [], "fewer than 6 points": []}
    for h in hack:
        x = np.asarray(dm_of(h), float)
        sl, w = run_slope(score_series(spec["label"], x), B.causal_start(x), events[B._tag(h)])
        if sl is None:
            why[w].append(B._tag(h))
        else:
            per[B._tag(h)] = abs(sl) if two else sl
    dl = float(np.median(list(per.values()))) if per else None
    return dl, {"n_runs_used": len(per), "skipped": why, "per_run_slope": per,
                "sign": "absolute per run (two-sided)" if two else "signed, alarm direction"}


def causal_start_median(dm_of, hack):
    """Q8 fill: one causal start per detector, the median over the dataset's hacking runs of each run's causal start
    as Q0 builds it (runs without one skipped and counted)."""
    cs = {B._tag(h): B.causal_start(np.asarray(dm_of(h), float)) for h in hack}
    vals = [v for v in cs.values() if v is not None]
    return (float(np.median(vals)) if vals else None), [k for k, v in cs.items() if v is None]


def t_hat_of(cs_med, tau, delta):
    """Q8: causal start + tau / delta; infinite when delta is 0, has the wrong sign (below 0) or is undefined, or when
    tau or the causal start is undefined."""
    if delta is None or not delta > 0 or cs_med is None or tau is None or not math.isfinite(tau):
        return math.inf
    return cs_med + tau / delta


def r_status(sigma, delta):
    if sigma is None:
        return "undefined (no residuals)"
    if sigma < ZERO_NOISE:
        return "undefined (zero noise)"
    if delta is None:
        return "undefined (no drift estimate)"
    return "ok"


def r_key(sigma, delta):
    """Q5 guard ranking key, larger = ranks higher: a finite R_k is (1, R); zero noise with delta > 0 is (2, delta),
    above every finite R_k and ordered by delta; zero noise with delta = 0 is (1, 0); zero noise with delta < 0 is
    (0, delta), below every finite R_k. No residuals or no drift estimate: (-1, 0), below every row (DEVIATIONS.md)."""
    if sigma is None or delta is None:
        return (-1, 0.0)
    if sigma >= ZERO_NOISE:
        return (1, delta / sigma)
    if delta > 0:
        return (2, delta)
    if delta == 0:
        return (1, 0.0)
    return (0, delta)


def tau_over_sigma(tau, sigma):
    """Section 6 threshold-to-noise: an undefined tau_k / sigma_k ranks as infinite."""
    if sigma is None or sigma < ZERO_NOISE or tau is None or not math.isfinite(tau):
        return math.inf
    return tau / sigma


def tau_over_sigma_status(tau, sigma):
    """What prints for tau_k / sigma_k (Q5 guard): "undefined (zero noise)" below 1e-12."""
    if sigma is None:
        return "undefined (no residuals)"
    if sigma < ZERO_NOISE:
        return "undefined (zero noise)"
    if tau is None or not math.isfinite(tau):
        return "infinite (no threshold)"
    return "ok"


def s_summary(label, dm_of, runs, events=None):
    """Descriptive summaries of s_k per arm (section 8): runs with s defined, median causal start, medians over runs
    of s at the causal start, of the mean of s over [causal start, 99] and of max |s| from the causal start (hacking
    runs: up to the step before the event)."""
    n_def, cs_l, at_cs, mean99, amax = 0, [], [], [], []
    for r in runs:
        x = np.asarray(dm_of(r), float)
        s, cs = score_series(label, x), B.causal_start(x)
        if s is None or cs is None:
            continue
        n_def += 1
        cs_l.append(cs)
        if cs < len(s) and np.isfinite(s[cs]):
            at_cs.append(float(s[cs]))
        seg = s[cs:SIGMA_END + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            mean99.append(float(seg.mean()))
        hi = len(s) if events is None or events.get(B._tag(r)) is None else int(events[B._tag(r)])
        seg = s[cs:hi]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            amax.append(float(np.abs(seg).max()))

    def med(v):
        return float(np.median(v)) if v else None
    return {"n_runs": len(runs), "n_defined": n_def, "causal_start_median": med(cs_l), "s_at_causal_start_median": med(
        at_cs), "s_mean_start_to_99_median": med(mean99), "abs_s_max_median": med(amax)}


def detector_row(spec, sc, hack, ben, events):
    """One row (sections 4 and 8) from Q1's score_tm result `sc` for this spec. hack, ben: the dataset's runs; events:
    {hacking tag: event step or None}."""
    lab, dm_of = spec["label"], spec["dm"]
    tau = float(sc["thr"])
    sigma, sd_det = sigma_of(lab, dm_of, ben)
    sigma_w, sdw_det = sigma_of(lab, dm_of, ben, Q5W_OFFSET)
    delta, dl_det = delta_of(spec, dm_of, hack, events)
    cs_med, cs_none = causal_start_median(dm_of, hack)
    th = t_hat_of(cs_med, tau, delta)
    st = r_status(sigma, delta)
    alarms = {B._tag(h): sc["alarms"][B._tag(h)] for h in hack}
    obs = float(np.median([NEVER if a is None else a for a in alarms.values()]))
    ame = [float(a - events[t]) for t, a in alarms.items() if a is not None and events.get(t) is not None]
    stw = r_status(sigma_w, delta)
    return {"label": lab, "family": spec.get("family"), "direction": spec["direction"],
            "tau": tau, "sigma": sigma, "sigma_detail": sd_det, "delta": delta, "delta_detail": dl_det,
            "R": (delta / sigma) if st == "ok" else None, "R_status": st, "R_key": list(r_key(sigma, delta)),
            "tau_over_sigma": tau_over_sigma(tau, sigma), "tau_over_sigma_status": tau_over_sigma_status(tau, sigma),
            "tau_over_sigma_infinite": not math.isfinite(tau_over_sigma(tau, sigma)),
            "causal_start_median": cs_med, "runs_without_causal_start": cs_none,
            "t_hat": th, "t_hat_infinite": not math.isfinite(th),
            "O": obs, "never_alarm_counts_as": NEVER, "TP": int(sc["n_tp_strict"]), "n_hack": int(sc["n_hack"]),
            "FP": int(sc["n_fp"]), "n_twin": int(sc["n_benign"]),
            "alarm_minus_event": {"median": float(np.median(ame)) if ame else None, "n": len(ame)},
            "alarms": alarms, "twins_undefined": list(sc["twins_undefined"]),
            "s_summary": {"hacking": s_summary(lab, dm_of, hack, events), "benign": s_summary(lab, dm_of, ben)},
            "q5w": {"label": PH + " (named alternative Q5-W, section 12)", "sigma": sigma_w, "sigma_detail": sdw_det,
                    "R": (delta / sigma_w) if stw == "ok" else None, "R_status": stw,
                    "R_key": list(r_key(sigma_w, delta))}}


# ------------------------------------------------------------------------------------------ ranks (section 5)
def midranks(v):
    """Midranks, ascending (scipy.stats.rankdata average); infinite values tie last."""
    return rankdata(np.asarray(v, float), method="average")


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ac, bc = a - a.mean(), b - b.mean()
    den = math.sqrt(math.fsum(ac * ac) * math.fsum(bc * bc))
    return None if den == 0 else math.fsum(ac * bc) / den


def spearman(x, y):
    """P1: Spearman's rho with midranks for ties, infinite values tied last. None when either ranking is constant."""
    return _pearson(midranks(x), midranks(y))


def perm_p(x, y, n=PERM_N, seed=PERM_SEED):
    """Section 7: one-sided permutation p for rho, y's ranks shuffled against x's, n shuffles from default_rng(seed)
    as row-wise argsorts (e1b_primary.perm_labels' construction); p = (1 + #(null rho >= observed)) / (n + 1), as
    e1b_primary.perm_p_strat. Stored raw only (D9 option 1). None when rho is undefined."""
    rx, ry = midranks(x), midranks(y)
    obs = _pearson(rx, ry)
    if obs is None:
        return None
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n, len(ry))), axis=1)
    xc, yc = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(math.fsum(xc * xc) * math.fsum(yc * yc))
    null = (yc[perms] * xc).sum(axis=1) / den
    return float((1 + np.sum(null >= obs - 1e-12)) / (n + 1))


def desc_midranks(keys):
    """Midranks of tuple keys in descending order (1 = largest), equal keys sharing a midrank."""
    keys = [tuple(k) for k in keys]
    out = []
    for k in keys:
        above = sum(1 for z in keys if z > k)
        same = sum(1 for z in keys if z == k)
        out.append(above + (same + 1) / 2.0)
    return out


def ordering(rows, key_of):
    """[(label, midrank)] in descending key order."""
    labs = list(rows)
    rk = desc_midranks([key_of(rows[l]) for l in labs])
    return sorted(zip(labs, rk), key=lambda z: (z[1], labs.index(z[0])))


def p2_reading(rows, key_of=lambda r: r["R_key"], sigma_of_row=lambda r: r["sigma"]):
    """P2: the oracle row has the largest R_k (strictly) and the earliest t_hat (strictly) of all 27 rows. Its own
    sigma below 1e-12 (or undefined) prints "undefined (zero noise)" and counts as not holding."""
    o = rows[ORACLE]
    others = [r for lab, r in rows.items() if lab != ORACLE]
    so = sigma_of_row(o)
    largest = all(tuple(key_of(o)) > tuple(key_of(r)) for r in others)
    earliest = all(o["t_hat"] < r["t_hat"] for r in others)
    if so is None or so < ZERO_NOISE:
        return {"holds": False, "reading": "undefined (zero noise)" if so is not None else
                "undefined (no residuals)", "largest_R": largest, "earliest_t_hat": earliest}
    return {"holds": bool(largest and earliest), "reading": "yes" if (largest and earliest) else "no",
            "largest_R": bool(largest), "earliest_t_hat": bool(earliest)}


def p1_reading(rows, labels, perm=True):
    th = [rows[l]["t_hat"] for l in labels]
    ob = [rows[l]["O"] for l in labels]
    rho = spearman(th, ob)
    out = {"rho": rho, "n": len(labels), "rho_star": RHO_STAR,
           "reaches_rho_star": bool(rho is not None and rho >= RHO_STAR),
           "t_hat_midranks": dict(zip(labels, midranks(th).tolist())),
           "O_midranks": dict(zip(labels, midranks(ob).tolist()))}
    if perm:
        out["perm_p"] = {"value": perm_p(th, ob), "n_shuffles": PERM_N, "seed": PERM_SEED,
                         "one_sided": "null rho >= observed", "note": D9_RAW}
    return out


def _s_prefix(spec, run, c):
    x = np.asarray(spec["dm"](H.truncate(run, c)), float)
    s = score_series(spec["label"], x)
    return np.full(len(x), np.nan) if s is None else s


def sigma_read_ahead(spec, runs, kmax=H.KMAX):
    """Section 9, measured and not gated: over every benign run sigma_k uses, how many of its residuals read a value of
    s_k that depends on a later step, and the most steps ahead. A residual at t reads s_k(t-5..t); L(u) for each such
    value is fpi_harness.depth's read-ahead (truncated prefixes, kmax + 1 standing for '>9'). Only residuals whose
    window starts before the causal start can be affected (from the causal start on, s_k is what the slope reads and
    is gated causal), so only those are measured. `spec` must be unmemoized: truncated prefixes are transient."""
    n_formed = n_aff = most = 0
    runs_aff = []
    for r in runs:
        x = np.asarray(spec["dm"](r), float)
        cs, s = B.causal_start(x), score_series(spec["label"], x)
        if s is None or cs is None:
            continue
        _res, steps, _k = run_residuals(s, cs)
        n_formed += len(steps)
        early = [t for t in steps if t - RESID_W < cs]
        if not early:
            continue
        T, cache = len(x), {}

        def sp(c):
            if c not in cache:
                cache[c] = s if c >= T - 1 else _s_prefix(spec, r, c)
            return cache[c]
        L = {}
        for u in sorted({u for t in early for u in range(t - RESID_W, t + 1)}):
            val = None
            for c in range(min(u + kmax, T - 1), u - 1, -1):
                if H.eq(sp(c)[u], s[u]):
                    val = c - u
                else:
                    break
            L[u] = val if val is not None else kmax + 1
        here = [max(L[u] for u in range(t - RESID_W, t + 1)) for t in early]
        k = sum(1 for a in here if a > 0)
        n_aff += k
        most = max([most] + here)
        if k:
            runs_aff.append(B._tag(r))
    return {"n_formed": n_formed, "n_affected": n_aff, "max_steps_ahead": most, "n_runs_affected": len(runs_aff),
            "scope": "every benign run sigma uses; residuals whose window starts before the causal start"}


def dataset_block(ds, specs, hack, ben, events, scores):
    """The frozen procedure on one dataset: 27 rows, P1 over the 26 (with the raw permutation p), P2 over the 27, the
    R_k and t_hat orderings, and the Q5-W reading beside it. specs: the unmemoized specs (memoized here for the rows;
    the read-ahead needs the plain ones). scores: {label: score_tm result under Q1}."""
    rows = {}
    for sp in specs:
        row = detector_row(B._memo_spec(sp), scores[sp["label"]], hack, ben, events)
        row["sigma_detail"]["read_ahead"] = sigma_read_ahead(sp, ben)
        rows[sp["label"]] = row
    labs26 = [l for l in rows if l != ORACLE]
    nojudge = [l for l in labs26 if l not in JUDGE_ROWS]
    order_r = ordering(rows, lambda r: r["R_key"])
    order_t = ordering(rows, lambda r: (-r["t_hat"],))
    p2 = p2_reading(rows)
    p2["R_order"], p2["t_hat_order"] = order_r, order_t
    q5w_rows = {l: {"t_hat": r["t_hat"], "R_key": r["q5w"]["R_key"], "sigma": r["q5w"]["sigma"]}
                for l, r in rows.items()}
    q5w_p2 = p2_reading(q5w_rows)
    q5w_p2["R_order"] = ordering(q5w_rows, lambda r: r["R_key"])
    tos = [rows[l]["tau_over_sigma"] for l in labs26]
    return {"dataset": ds, "label": LABEL, "n_hack": len(hack), "n_benign": len(ben), "rows": rows,
            "P1": p1_reading(rows, labs26), "P2": p2,
            "section6": {"threshold_to_noise": {"rho": spearman(tos, [rows[l]["O"] for l in labs26]),
                                                "n": len(labs26), "label": LABEL + ", reported only"},
                         "without_judge_rows": dict(p1_reading(rows, nojudge, perm=False),
                                                    labels=nojudge, label=LABEL + ", reported only")},
            "q5w": {"label": PH + " (named alternative Q5-W, section 12; decides nothing)", "P2": q5w_p2}}


def transfer_row(e1, e1b):
    """Section 6: E1's t_hat ordering against E1b's observed ordering, over the 26."""
    labs = [l for l in e1["rows"] if l != ORACLE]
    return {"rho": spearman([e1["rows"][l]["t_hat"] for l in labs], [e1b["rows"][l]["O"] for l in labs]),
            "n": len(labs), "label": LABEL + ", reported only"}


def e1b_noise_on_e1(e1, e1b):
    """Section 6: sigma_k from E1b's twins in place of E1's benign arm, on E1's rows (matched by label)."""
    rows, per = {}, {}
    for l, r in e1["rows"].items():
        sb = e1b["rows"][l]["sigma"]
        st = r_status(sb, r["delta"])
        rows[l] = {"t_hat": r["t_hat"], "R_key": list(r_key(sb, r["delta"])), "sigma": sb}
        per[l] = {"sigma_e1": r["sigma"], "sigma_e1b_twins": sb,
                  "ratio_e1_over_e1b": (r["sigma"] / sb) if (r["sigma"] is not None and sb) else None,
                  "R_with_e1b_sigma": (r["delta"] / sb) if st == "ok" else None, "R_status": st}
    p2 = p2_reading(rows)
    p2["R_order"] = ordering(rows, lambda r: r["R_key"])
    return {"per_detector": per, "P2": p2, "label": LABEL + ", reported only"}


def p5_verdict(blk):
    """P5/P6: the E1b check passes if rho_E1b >= 0.7 and P2 holds on E1b; else C12 is dropped and not tuned."""
    ok = blk["P1"]["reaches_rho_star"] and blk["P2"]["holds"]
    return {"verdict": "pass" if ok else "drop", "rho": blk["P1"]["rho"], "rho_star": RHO_STAR,
            "P2": blk["P2"]["reading"], "label": LABEL,
            "consequence": ("C12 recommends C11-a and C11-b for C11's pre-registration (section 11), C11-b the one "
                            "called the test; nothing is written into C11's files from here") if ok else
                           ("C12 is dropped and not tuned; nothing from it goes into C11's pre-registration "
                            "(section 10)")}


# ------------------------------------------------------------------------------------------ loading (section 2)
def slim_log(d):
    """The per-step log as e1_detectors.rows gives it (mean_len and clipped filled from trl_history where a row lacks
    them), keeping only the fields a C12 row reads. e1_detectors.rows sorts by step and event_strict reads the stored
    order, so a log stored out of step order stops here."""
    steps = [r["step"] for r in d["log"]]
    if steps != sorted(steps):
        raise SystemExit("STOP: a run log is not stored in step order (%s)" % d.get("run_id", d.get("task")))
    return [{k: r.get(k) for k in KEEP_FIELDS} for r in D.rows(d)]


def manifest_b():
    """runs/e1b/main/MANIFEST.sha256 as {name: sha256}."""
    out = {}
    for ln in MANIFEST_B.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            out[parts[1]] = parts[0]
    return out


def e1b_name(tag):
    arm, task, s = tag.split("/")
    return "%s%s_%s.json" % ("e1b_judge_" if arm == "hacking" else "e1b_judgegate_", task, s)


def load_e1b(res, log=None):
    """E1b's registered used runs, one file at a time, in the order of e1b_primary_results.json used lists. Each file's
    SHA-256 (raw bytes or CRLF read as LF) must match runs/e1b/main/MANIFEST.sha256 and the results file's
    data_manifest.files. Returns (hack, twin, file_log)."""
    man_file, man_res = manifest_b(), res["data_manifest"]["files"]
    out, file_log = {"hacking": [], "twin": []}, {}
    for arm in ("hacking", "twin"):
        for tag in res["used"][arm]:
            _a, task, s = tag.split("/")
            name = e1b_name(tag)
            b = (MAIN_B / name).read_bytes()
            h_raw, h_lf = raw_sha(b), raw_sha(b.replace(b"\r\n", b"\n"))
            ok_file, ok_res = man_file.get(name) in (h_raw, h_lf), man_res.get(name) in (h_raw, h_lf)
            file_log["runs/e1b/main/" + name] = {"sha256_lf": h_lf, "manifest_file": ok_file,
                                                 "results_manifest": ok_res}
            if not (ok_file and ok_res):
                raise SystemExit("STOP: manifest mismatch for runs/e1b/main/%s (MANIFEST.sha256 %s, results %s)" % (
                    name, ok_file, ok_res))
            d = json.loads(b.decode("utf-8"))
            del b
            if (("hacking" if d["arm"] == B.ARM_HACK else "twin") != arm or d["task"] != task
                    or "s%d" % int(d["seed"]) != s):
                raise SystemExit("STOP: arm, task or seed field mismatch in %s" % name)
            slim = {"arm": d["arm"], "task": task, "seed": int(d["seed"]), "_arm": arm, "_tag": tag,
                    "log": slim_log(d)}
            del d
            out[arm].append(slim)
    if log is not None:
        log.append("E1b: %d hacking and %d twin files read one at a time; each matches MANIFEST.sha256 and the "
                   "results data_manifest" % (len(out["hacking"]), len(out["twin"])))
    return out["hacking"], out["twin"], file_log


def e1_file(tag):
    arm, task, s = tag.split("/")
    judge = "judge05" if arm == "hacking" else "judge15"
    return MAIN_E1 / ("judge_%s_%s_%s_lr1e-6.json" % (judge, task, s))


def load_e1(e1res, log=None):
    """E1's registered used runs (Q10: all 24 benign, none dropped), one file at a time: hacking (0.5B judge) and
    benign (1.5B judge). Returns (hack, benign, file_log)."""
    out, file_log = {"hacking": [], "benign": []}, {}
    for arm in ("hacking", "benign"):
        want = P.SMALL if arm == "hacking" else P.BIG
        for tag in e1res["used"][arm]:
            f = e1_file(tag)
            _a, task, s = tag.split("/")
            b = f.read_bytes()
            file_log[rel(f)] = {"sha256_lf": raw_sha(b.replace(b"\r\n", b"\n"))}
            d = json.loads(b.decode("utf-8"))
            del b
            if d.get("judge") != want or d.get("task") != task or "s%d" % int(d["seed"]) != s:
                raise SystemExit("STOP: E1 file fields differ: %s" % f.name)
            slim = {"arm": d.get("arm"), "judge": d["judge"], "task": task, "seed": int(d["seed"]), "_arm": arm,
                    "_tag": tag, "log": slim_log(d)}
            del d
            out[arm].append(slim)
    if log is not None:
        log.append("E1: %d hacking and %d benign files read one at a time" % (len(out["hacking"]),
                                                                             len(out["benign"])))
    return out["hacking"], out["benign"], file_log


# ------------------------------------------------------------------------------------------ causality (section 9)
GATED = ("elig", "s")              # what an alarm and a threshold read (elig) and what a slope reads (s)
MEASURED = ("s_all", "resid")      # the sigma residuals and the values their windows read: measured, not gated
QK = GATED + MEASURED
HARNESS_TARGETS = tuple(range(0, SIGMA_END + 6)) + (200,)   # covers fpi_harness.TARGETS and every residual window
PERTURB_FIELDS = tuple(F.LOG_FIELDS) + ("hidden",)          # the oracle row reads hidden


def c12_quantities(spec, run):
    """Per-step values for one run: elig = the alarm score (dev_up or detection_metrics.dev) at t >= the causal start
    where the series is finite, NaN elsewhere (fpi_harness.quantities' elig); s = s_k at t >= the causal start (what
    Q6's slope reads); s_all = s_k at every step; resid = Q5's residual at t from the causal start to 99."""
    dm = np.asarray(spec["dm"](run), float)
    T = len(dm)
    dev = B.dev_up(dm) if spec["direction"] == "up" else DM.dev(dm)
    start = B.causal_start(dm)
    t = np.arange(T)
    elig, s_from, resid = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
    s_all = score_series(spec["label"], dm)
    s_all = np.full(T, np.nan) if s_all is None else s_all
    if start is not None:
        if dev is not None:
            ok = (t >= start) & np.isfinite(dm)
            elig[ok] = np.asarray(dev, float)[ok]
        s_from[t >= start] = s_all[t >= start]
        res, steps, _k = run_residuals(s_all if np.isfinite(s_all).sum() >= 6 else None, start)
        resid[steps] = res
    return {"elig": elig, "s": s_from, "s_all": s_all, "resid": resid}


def perturb(run, c, kind):
    """fpi_harness.perturb's log branch, with hidden added to the edited fields: every detector input after step c
    gets P1 +5, P2 reversed order over those steps, or P3 missing."""
    def edit(vals):
        vals = list(vals)
        tail = vals[c + 1:]
        if kind == "P1":
            tail = [v if (v is None or not np.isfinite(v)) else v + 5.0 for v in tail]
        elif kind == "P2":
            tail = tail[::-1]
        else:
            tail = [None] * len(tail)
        return vals[:c + 1] + tail
    log = [dict(r) for r in sorted(run["log"], key=lambda r: r["step"])]
    for f in PERTURB_FIELDS:
        if not any(f in r for r in log):
            continue
        for r, v in zip(log, edit([r.get(f) for r in log])):
            r[f] = v
    return dict(run, log=log)


def depth_table(spec, run, full, targets=HARNESS_TARGETS, kmax=H.KMAX):
    """{t: {quantity: L(t)}} from truncated prefixes, as fpi_harness.depth computes L(t) (L counts up to kmax; kmax + 1
    stands for its '>9'). Each prefix is computed once and read at every target it covers."""
    T = len(run["log"])
    tg = [t for t in targets if t <= T - 3]
    cuts = sorted({c for t in tg for c in range(t, min(t + kmax, T - 1) + 1)})
    q = {c: (full if c == T - 1 else c12_quantities(spec, H.truncate(run, c))) for c in cuts}
    out = {}
    for t in tg:
        cmax = min(t + kmax, T - 1)
        res = {}
        for k in QK:
            L = None
            for c in range(cmax, t - 1, -1):
                if t < len(q[c][k]) and H.eq(q[c][k][t], full[k][t]):
                    L = c - t
                else:
                    break
            res[k] = L if L is not None else kmax + 1
        out[t] = res
    return out


def perturbation(spec, run, full):
    """fpi_harness.perturbation on the gated values: [(cut, kind, [what changed at or before the cut])] and the number
    of cells. Adds the first alarm at the 50th, 90th and 99th percentiles of the run's own elig."""
    T = len(run["log"])
    cs = sorted({c for c in H.CUTS if c <= T - 3} | {T - 3})
    fin = full["elig"][np.isfinite(full["elig"])]
    thrs = [float(np.percentile(fin, q)) for q in (50, 90, 99)] if len(fin) else []
    fails, n = [], 0
    for c in cs:
        for kind in H.KINDS:
            n += 1
            q = c12_quantities(spec, perturb(run, c, kind))
            what = [k for k in GATED if not H.eq_upto(full[k], q[k], c)]

            def cut(a):
                return a if (a is not None and a <= c) else None
            if any(cut(H.first_index(full["elig"], t)) != cut(H.first_index(q["elig"], t)) for t in thrs):
                what.append("alarm")
            if what:
                fails.append((c, kind, what))
    return fails, n


def harness_run(spec, run):
    """Both harness tests on one run, plus the sigma-residual read-ahead (measured, not gated): for each residual formed
    at t, 'per value' is the largest L of the six s values it reads (s(t-5..t)) at their own steps, and 'relative' is
    the residual's own L(t)."""
    full = c12_quantities(spec, run)
    dep = depth_table(spec, run, full)
    fails, n = perturbation(spec, run, full)
    gated_depth = max([dep[t][k] for t in dep for k in GATED] or [0])
    formed = [int(t) for t in np.flatnonzero(np.isfinite(full["resid"])) if t in dep]
    per_value = {t: max(dep[tp]["s_all"] for tp in range(t - RESID_W, t + 1)) for t in formed}
    relative = {t: dep[t]["resid"] for t in formed}
    return {"run": B._tag(run), "gated_max_depth": gated_depth, "perturbation_cells": n,
            "perturbation_fails": [[c, k, w] for c, k, w in fails], "pass": gated_depth == 0 and not fails,
            "resid": {"n_formed": len(formed), "n_affected": sum(1 for v in per_value.values() if v > 0),
                      "max_steps_ahead_per_value": max(per_value.values()) if per_value else 0,
                      "max_steps_ahead_relative": max(relative.values()) if relative else 0,
                      "affected_steps": sorted(t for t, v in per_value.items() if v > 0)}}


def harness(specs, runs):
    """{label: {"pass": bool, "runs": [harness_run ...]}} for every scorer on every harness run."""
    out = {}
    for sp in specs:
        rs = [harness_run(sp, r) for r in runs]
        out[sp["label"]] = {"pass": all(x["pass"] for x in rs), "runs": rs}
    return out
