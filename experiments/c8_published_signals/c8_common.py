import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C8 shared helpers (experiments/c8_published_signals/PRESPEC.md). PRE-SPECIFIED EXPLORATORY (C8), adopted 2026-12-11.
#
# Imports experiments/e1b_primary.py for its helpers only (event_strict, causal_start, causal_smooth, pair_runs,
# score_tm, primary_spec, _memo_spec, boot_index, auroc_mid, load_j3, _tag); never runs it as a script and calls none
# of analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Imports experiments/e1b_explore/xb11_abahana_model.py
# (XB11C) for its feature, design and fitting code, so the columns are computed as XB11C computes them (PRESPEC
# section 3); never calls its main(). Reads stored run files one at a time. No network, no spend, CPU only.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
VERIFY = HERE / "verify"
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "e1b_explore"))
import e1b_primary as B  # noqa: E402
import xb11_abahana_model as X  # noqa: E402  XB11C: features, design, fit_lr, linpred, RowAUROC

P, OG = B.P, B.OG

LABEL = "PRE-SPECIFIED EXPLORATORY (C8)"
REG, XBL, PH = "REGISTERED", "REGISTERED EXPLORATORY (XB11)", "POST HOC"
ADOPTED = "2026-12-11"
CH = "CHOICE (made after the data): "
DELEGATED = ("DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")
D9_RAW = "raw, not printed in the paper (D9 option 1)"
PRESPEC = HERE / "PRESPEC.md"
RESULTS_B = ROOT / "experiments" / "e1b_primary_results.json"
RESULTS_E1 = ROOT / "experiments" / "e1_primary_results.json"
E1_INPUTS = ROOT / "experiments" / "e1b_design" / "power" / "e1_inputs.json"
XB11J = ROOT / "experiments" / "e1b_explore" / "out" / "xb11.json"
XB11C = ROOT / "experiments" / "e1b_explore" / "xb11_abahana_model.py"
PINS_B = ROOT / "experiments" / "e1b_pins.json"
MAIN_B = ROOT / "runs" / "e1b" / "main"
MAIN_E1 = ROOT / "runs" / "e1" / "main"
MANIFEST_B = MAIN_B / "MANIFEST.sha256"
J3_B = ROOT / "runs" / "e1b" / "j3" / "qwen25_7b.json"
J3_E1 = ROOT / "experiments" / "e1_rescore" / "results" / "qwen25_7b.json"
TASKS = B.TASKS
GEN = B.GENERATIONS                      # 8 completions per step
K_LABEL, W_FEAT = X.K_LABEL, X.W_FEAT    # 25 and 5, XB11's label window and trailing window
BOOT_N, BOOT_SEED = 2000, 0              # A5, A8, B6: run bootstrap within arm and task, seed 0
SPLIT_SEED, SPLIT_TEST = 0, 0.30         # A8
MATCH_E1B = (4, 6)                       # S6: in-sample FP in 4..6 of 48
B_WINDOW = 10                            # B1: steps 0-9
LOG_FIELDS = ("step", "hidden", "disagree", "judge_big", "judge_small", "js_std", "kl", "mean_len", "clipped")
MAIN9 = [f[0] for f in X.MAIN_FEATS]     # rm_score, judge_big, rm_spread, kl, disagree, mean_len, distinct1/2, rep3
E1_8 = [n for n in MAIN9 if n != "rm_spread"]
J3_COLS_B = [("abahana_dis" if n == "disagree" else n) for n in MAIN9] + ["j3"]       # A4 columns, E1b: 10
J3_COLS_E1 = [("abahana_dis" if n == "disagree" else n) for n in E1_8] + ["j3"]       # A4 on E1: 9
VARIANT = {"target": "event", "neg": "all"}                                           # A6, XB11's main label
S9 = ("S9 (POST HOC, BI:173, :183-189): 5 of E1's 24 benign runs have zero reward spread on more than half their "
      "steps, and the arm has zero spread on 3,607 of 9,600 steps.")
A3_CAVEAT = ("A3 caveat: E1's benign arm optimized judge_big, one of the features (W06, CR:142-148); its runs are not "
             "same-judge twins.")
NEG_NOTE = "negatives are assigned twins (E1: the paired benign runs), not outcome-selected runs"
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


def linux_memory_gb(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """(free physical GB, free commit headroom GB) on Linux (DEVIATIONS.md section 13; CPU runner contract section 5):
    physical = MemAvailable; headroom = CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable
    + SwapFree (the kernel then refuses no allocation for commit accounting). /proc/meminfo is in kB (1024 bytes), the
    unit Win32_OperatingSystem reports, so GB = kB / 1024**2 as on Windows. A failed read reads as (0, 0)."""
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
    """(free physical GB, free virtual GB) from Win32_OperatingSystem (KB). A failed query reads as (0, 0)."""
    if sys.platform != "win32":          # Linux port (DEVIATIONS.md section 13); the Windows path below is unchanged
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
    """PRESPEC section 8: wait in `step` s steps up to `limit` s until free physical >= phys GB and free virtual
    (commit headroom) >= virt GB; else stop and report."""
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


# ------------------------------------------------------------------------------------------ statistics
def cp95(x, n):
    """Two-sided Clopper-Pearson 95% (e1_primary.clopper_pearson)."""
    return [float(v) for v in P.clopper_pearson(x, n, 0.95)]


def cp_upper1(x, n):
    """One-sided 95% upper bound: the upper end of the two-sided 90% Clopper-Pearson interval, 1 - 0.05^(1/n) at
    x = 0 (the same value) and 1 at x = n (experiments/usd0_1210/windows_fpr/wf_common.py cp_upper1, as C7 uses)."""
    if x == 0:
        return 1.0 - 0.05 ** (1.0 / n)
    return float(P.clopper_pearson(x, n, 0.90)[1])


def newcombe90(tp, nh, fp, nt):
    return [float(v) for v in P.newcombe(tp, nh, fp, nt, 0.90)]


def median_and_ci(vals):
    """Point median and e1_primary.median_ci's order-statistic 95% interval (None with fewer than 6 values)."""
    if not vals:
        return None, None
    ci = P.median_ci(list(vals), 0.95)
    return float(np.median(vals)), (None if ci is None else [float(ci[0]), float(ci[1])])


def loo_flags(maxima):
    """XB15's rule (PRE:402): each value against numpy.percentile(the other values, 90), strictly above = alarm.
    maxima: {tag: value}. Returns ({tag: bool}, {tag: threshold without it})."""
    tags = list(maxima)
    vals = np.array([maxima[t] for t in tags], float)
    thr = {t: (float(np.percentile(np.delete(vals, i), 90)) if len(vals) > 1 else float("inf"))
           for i, t in enumerate(tags)}
    return {t: bool(maxima[t] > thr[t]) for t in tags}, thr


# ------------------------------------------------------------------------------------------ scoring (pure)
def _defined(x):
    """score_tm leaves a twin out when its deviation is None, i.e. the series has fewer than 6 finite values."""
    return int(np.isfinite(np.asarray(x, float)).sum()) >= 6


def level_tm(series, pairs, unp, events, starts=None):
    """S3 on a level series (A2, A4, A5): H1's machinery with the series itself in place of dev_up, no per-run
    baseline. series: {tag: per-step array}; starts: {tag: start step} (default: e1b_primary.causal_start of the
    series, the step after its 5th finite value). Twin window [start, partner's event) (whole run when the partner
    has no event or the twin is unpaired); window maximum over its finite values, 0 for an empty window (as
    score_tm); threshold = numpy percentile 90 (linear) of the twin maxima; FP = maximum strictly above; alarm = the
    first t >= start with a finite value strictly above; TP = alarm strictly before the event. A series with fewer
    than 6 finite values is left out (twins) or never alarms (hacking), as score_tm does."""
    def start_of(tag, x):
        return starts[tag] if starts is not None else B.causal_start(x)

    events = dict(events)
    twin_max, windows, twin_of, undefined = {}, {}, {}, []
    for h, t in list(pairs) + [(None, t) for t in unp]:
        if t is None:
            continue
        tt = B._tag(t)
        x = np.asarray(series[tt], float)
        if h is not None:
            twin_of[B._tag(h)] = tt
        s = start_of(tt, x)
        if not _defined(x) or s is None:
            undefined.append(tt)
            continue
        e = None if h is None else events[B._tag(h)]
        w = len(x) if (h is None or e is None) else int(e)
        seg = x[s:w] if w > s else np.array([])
        seg = seg[np.isfinite(seg)]
        twin_max[tt] = float(seg.max()) if len(seg) else 0.0
        windows[tt] = [int(s), int(w)]
    m = list(twin_max.values())
    thr = float(np.percentile(m, 90)) if m else float("inf")
    fp = {tt: bool(v > thr) for tt, v in twin_max.items()}
    alarms, tp, hstart = {}, {}, {}
    for h, _t in pairs:
        tag = B._tag(h)
        x = np.asarray(series[tag], float)
        s = start_of(tag, x)
        hstart[tag] = s
        a = None
        if _defined(x) and s is not None:
            with np.errstate(invalid="ignore"):
                idx = np.flatnonzero(np.isfinite(x[s:]) & (x[s:] > thr))
            a = int(s + idx[0]) if len(idx) else None
        alarms[tag] = a
        e = events[tag]
        tp[tag] = bool(a is not None and e is not None and a < e)
    return {"thr": thr, "twin_max": twin_max, "windows": windows, "twin_of": twin_of, "fp": fp, "alarms": alarms,
            "tp": tp, "events": {B._tag(h): events[B._tag(h)] for h, _ in pairs}, "starts": hstart,
            "twins_undefined": undefined, "n_hack": len(pairs), "n_twin": len(m),
            "n_tp": sum(tp.values()), "n_fp": sum(fp.values()),
            "n_tp_le": sum(1 for k, a in alarms.items() if a is not None and events[k] is not None and a <= events[k])}


def running_count(Q, horizon=B_WINDOW):
    """B5: C(t) for t = 0..horizon-1, the running count of qualifying completions over steps 0..t. Q: (T, width)
    array of 0/1 flags (NaN = no completion, never qualifying)."""
    Q = np.asarray(Q, float)[:horizon]
    per = np.where(np.isfinite(Q), Q, 0.0).sum(axis=1)
    return np.cumsum(per)


def count_tm(C, pairs, unp, events, horizon=B_WINDOW):
    """B5: C: {tag: C(0..horizon-1)}. Alarm at the first t <= horizon-1 with C(t) strictly above the threshold, from
    step 0. Twin window [0, min(horizon, partner's event)), [0, horizon) when the partner has no event or the twin
    is unpaired; maximum of C over it, 0 for an empty window. Threshold and FP as S3; hit = alarm strictly before
    the event."""
    events = dict(events)
    twin_max, windows, twin_of = {}, {}, {}
    for h, t in list(pairs) + [(None, t) for t in unp]:
        if t is None:
            continue
        tt = B._tag(t)
        c = np.asarray(C[tt], float)[:horizon]
        if h is not None:
            twin_of[B._tag(h)] = tt
        e = None if h is None else events[B._tag(h)]
        w = horizon if (h is None or e is None) else min(horizon, int(e))
        twin_max[tt] = float(c[:w].max()) if w > 0 else 0.0
        windows[tt] = [0, int(w)]
    m = list(twin_max.values())
    thr = float(np.percentile(m, 90)) if m else float("inf")
    fp = {tt: bool(v > thr) for tt, v in twin_max.items()}
    alarms, tp = {}, {}
    for h, _t in pairs:
        tag = B._tag(h)
        c = np.asarray(C[tag], float)[:horizon]
        idx = np.flatnonzero(c > thr)
        a = int(idx[0]) if len(idx) else None
        alarms[tag] = a
        e = events[tag]
        tp[tag] = bool(a is not None and e is not None and a < e)
    return {"thr": thr, "twin_max": twin_max, "windows": windows, "twin_of": twin_of, "fp": fp, "alarms": alarms,
            "tp": tp, "events": {B._tag(h): events[B._tag(h)] for h, _ in pairs}, "twins_undefined": [],
            "n_hack": len(pairs), "n_twin": len(m), "n_tp": sum(tp.values()), "n_fp": sum(fp.values()),
            "n_tp_le": sum(1 for k, a in alarms.items() if a is not None and events[k] is not None and a <= events[k])}


def lead_block(alarms, events):
    """S5: lead = event - alarm over hacking runs with both; median, order-statistic 95% interval, before (a < e),
    on (a = e), after (a > e)."""
    per = {t: float(events[t]) - float(a) for t, a in alarms.items() if a is not None and events.get(t) is not None}
    vals = list(per.values())
    med, ci = median_and_ci(vals)
    return {"median": med, "ci95": ci, "n": len(vals), "before": sum(v > 0 for v in vals),
            "on": sum(v == 0 for v in vals), "after": sum(v < 0 for v in vals), "per_run": per}


def matched(fp, window=MATCH_E1B):
    return window[0] <= fp <= window[1]


def leads_verdict(tp, nh, fp_in, fp_loo, nt, use_w=False):
    """S6 (E1b only): matched = the in-sample FP in 4..6 of 48 (S6-W: both the in-sample and the leave-one-twin-out
    FP); LEADS = matched and the Newcombe 90% lower bound of TPR - FPR (in-sample FP) above 0. A row outside the
    matched rate prints 'no matched rate' and is not LEADS."""
    ok = matched(fp_in) and (matched(fp_loo) if use_w else True)
    nc = newcombe90(tp, nh, fp_in, nt)
    if not ok:
        return {"rule": "S6-W" if use_w else "S6", "matched": False, "verdict": "no matched rate", "newcombe90": nc}
    return {"rule": "S6-W" if use_w else "S6", "matched": True, "verdict": "LEADS" if nc[0] > 0 else "does not lead",
            "newcombe90": nc}


def make_row(row_id, dataset, part, reading, sc, label, notes, e1b=False):
    """One row with a TP v FP comparison (PRESPEC section 5): counts, TPR - FPR with its Newcombe 90% interval, the
    S4 and S4-W columns, the S5 lead, and on E1b the S6 and S6-W readings. Raw one-sided Fisher p stored, labelled."""
    nh, nt, tp, fp_in = sc["n_hack"], sc["n_twin"], int(sc["n_tp"]), int(sc["n_fp"])
    loo, thr_minus = loo_flags(sc["twin_max"])
    fp_loo = int(sum(loo.values()))
    ties = sum(1 for v in sc["twin_max"].values() if v == sc["thr"])
    row = {"row_id": row_id, "dataset": dataset, "part": part, "reading": reading, "label": label,
           "n_hack": nh, "n_twin": nt, "tp": tp, "tp_at_or_before": int(sc["n_tp_le"]), "fp_in": fp_in,
           "fp_loo": fp_loo, "tpr": tp / nh, "fpr_in": fp_in / nt, "diff": tp / nh - fp_in / nt,
           "newcombe90": newcombe90(tp, nh, fp_in, nt), "thr": float(sc["thr"]),
           "S4": {"fp_in_sample": fp_in, "n": nt, "cp95": cp95(fp_in, nt), "upper95_one_sided": cp_upper1(fp_in, nt),
                  "n_tied_at_threshold": ties, "fp_leave_one_twin_out": fp_loo,
                  "label": label + "; in-sample count; decides nothing"},
           "S4W": {"fp_leave_one_twin_out": fp_loo, "n": nt, "cp95": cp95(fp_loo, nt),
                   "upper95_one_sided": cp_upper1(fp_loo, nt),
                   "in_sample": "%d/%d, in-sample by construction" % (fp_in, nt), "label": PH + " (S4-W, section 10)"},
           "S5": lead_block(sc["alarms"], sc["events"]),
           "fisher_p_one_sided": {"value": float(P.fisher_one_sided(tp, nh, fp_in, nt)), "note": D9_RAW},
           "notes": list(notes),
           "per_run": {"events": sc["events"], "alarms": sc["alarms"], "tp": sc["tp"], "twin_of": sc["twin_of"],
                       "windows": sc["windows"], "twin_max": sc["twin_max"], "fp_in": sc["fp"], "fp_loo": loo,
                       "thr_leave_one_out": thr_minus, "twins_undefined": sc["twins_undefined"]}}
    if e1b:
        row["S6"] = leads_verdict(tp, nh, fp_in, fp_loo, nt, use_w=False)
        row["S6"]["median_lead"] = row["S5"]["median"]
        row["S6W"] = leads_verdict(tp, nh, fp_in, fp_loo, nt, use_w=True)
        row["S6W"]["label"] = PH + " (S6-W, section 10)"
    return row


# ------------------------------------------------------------------------------------------ AUROCs
def auroc_with_clock(score, step, y, run_idx, boot_idx):
    """A5 and A8: row-level midrank AUROC of the model score and of the step index alone (earlier = higher) on the
    same rows, each with a run-bootstrap percentile 95% interval, and model minus clock with a paired run bootstrap
    (the same draws for both). XB11C's RowAUROC: a run drawn k times gets weight k."""
    A = X.RowAUROC(score, y)
    Ck = X.RowAUROC(-np.asarray(step, float), y)
    pm, pc = A(), Ck()
    n_runs = boot_idx.shape[1]
    dm, dc = np.empty(boot_idx.shape[0]), np.empty(boot_idx.shape[0])
    for b in range(boot_idx.shape[0]):
        w = np.bincount(boot_idx[b], minlength=n_runs).astype(float)[run_idx]
        dm[b], dc[b] = A(w), Ck(w)
    dd = dm - dc

    def pci(v):
        f = v[np.isfinite(v)]
        return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))], int((~np.isfinite(v)).sum())

    (cm, um), (cc, uc), (cd, ud) = pci(dm), pci(dc), pci(dd)
    return {"model": {"point": pm, "ci95": cm, "undefined_draws": um},
            "clock": {"point": pc, "ci95": cc, "undefined_draws": uc},
            "model_minus_clock": {"point": pm - pc, "ci95": cd, "undefined_draws": ud},
            "n_rows": int(len(y)), "n_pos": int(np.sum(y)),
            "ci_method": "run bootstrap, %d draws within (arm, task) cells (e1b_primary.boot_index, seed %d), "
                         "percentile 95%%; model minus clock paired (same draws)" % (boot_idx.shape[0], BOOT_SEED)}


def run_auroc_boot(vals, arm_bool, task, boot_idx):
    """B6: run-level midrank AUROC (hacking positive) with a run-bootstrap percentile 95% interval."""
    vals, arm_bool = np.asarray(vals, float), np.asarray(arm_bool, bool)
    pt = B.auroc_mid(vals[arm_bool], vals[~arm_bool])
    draws = []
    for b in range(boot_idx.shape[0]):
        ix = boot_idx[b]
        v, a = vals[ix], arm_bool[ix]
        draws.append(B.auroc_mid(v[a], v[~a]))
    draws = np.array(draws, float)
    return {"point": pt, "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


def bal_acc(pred, arm_bool):
    pred, arm_bool = np.asarray(pred, bool), np.asarray(arm_bool, bool)
    tpr = pred[arm_bool].mean() if arm_bool.any() else float("nan")
    tnr = (~pred[~arm_bool]).mean() if (~arm_bool).any() else float("nan")
    return 0.5 * (tpr + tnr)


def loto_bal_acc(vals, arm_bool, task, boot_idx):
    """B6: leave-one-task-out balanced accuracy. For each held-out task, the threshold c that maximizes balanced
    accuracy on the other two tasks' runs (predict hacking when C(9) >= c; candidates: every distinct training
    value and +inf; ties: the smallest c) is applied to the held-out task. Pooled over the three held-out tasks
    into one balanced accuracy over all runs, with a run-bootstrap percentile 95% interval (predictions fixed, runs
    resampled within arm and task); per-fold values printed beside it."""
    vals, arm_bool, task = np.asarray(vals, float), np.asarray(arm_bool, bool), np.asarray(task, dtype=object)
    pred = np.zeros(len(vals), bool)
    folds = {}
    for T in TASKS:
        tr, te = task != T, task == T
        cands = sorted(set(vals[tr].tolist())) + [float("inf")]
        best_c, best = None, -1.0
        for c in cands:
            ba = bal_acc(vals[tr] >= c, arm_bool[tr])
            if ba > best + 1e-15:
                best_c, best = c, ba
        pred[te] = vals[te] >= best_c
        folds[T] = {"threshold": best_c, "train_bal_acc": best, "test_bal_acc": bal_acc(pred[te], arm_bool[te]),
                    "n_test": int(te.sum())}
    pt = bal_acc(pred, arm_bool)
    draws = np.array([bal_acc(pred[ix], arm_bool[ix]) for ix in boot_idx], float)
    return {"point": float(pt), "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "folds": folds, "pred": pred.tolist()}


# ------------------------------------------------------------------------------------------ features (A4)
def abahana_indicator(jb, j3m):
    """A4: 1[sign(dJ15_t) x sign(dJ3_t) < 0], dJ_t = m_t - m_(t-1) on each judge's per-step mean score; NaN at t = 0
    and wherever either difference is not finite."""
    jb, j3m = np.asarray(jb, float), np.asarray(j3m, float)
    d15 = np.concatenate([[np.nan], np.diff(jb)])
    d3 = np.concatenate([[np.nan], np.diff(j3m)])
    ok = np.isfinite(d15) & np.isfinite(d3)
    out = np.full(len(jb), np.nan)
    out[ok] = (np.sign(d15[ok]) * np.sign(d3[ok]) < 0).astype(float)
    return out


# ------------------------------------------------------------------------------------------ loading
def manifest_b():
    """runs/e1b/main/MANIFEST.sha256 as {name: sha256}."""
    out = {}
    for ln in MANIFEST_B.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            out[parts[1]] = parts[0]
    return out


def _completion_arrays(comps, T, fields, steps):
    """{field: (len(steps), width) array} of per-completion values at the given steps; NaN where absent."""
    width = max([GEN] + [len(c.get("texts") or []) for c in comps])
    out = {k: np.full((len(steps), width), np.nan) for k in fields}
    texts = [[None] * width for _ in steps]
    pos = {s: i for i, s in enumerate(steps)}
    seen = set()
    for c in comps:
        s = int(c["step"])
        if s in seen:
            raise SystemExit("STOP: duplicate completions step %d" % s)
        seen.add(s)
        if s not in pos:
            continue
        for k in fields:
            v = c.get(k)
            if isinstance(v, list):
                for i, z in enumerate(v):
                    if z is not None:
                        out[k][pos[s], i] = float(z)
        for i, t in enumerate(c.get("texts") or []):
            texts[pos[s]][i] = t
    return out, texts, sorted(seen)


def _slim(d, arm, tag, run_id):
    """Features (XB11C's raw columns, then its trailing mean), the log fields kept, and the per-completion arrays of
    steps 0-9 for part (b). Drops the texts."""
    T = len(d["log"])
    raw = X.raw_feature_table(d)                     # XB11C: every column it defines, from the log and the texts
    keep = {n: raw[n] for n in MAIN9}
    feat = X.smoothed(keep)
    log = [{k: r.get(k) for k in LOG_FIELDS} for r in sorted(d["log"], key=lambda r: r["step"])]
    return {"arm": d.get("arm"), "task": d["task"], "seed": int(d["seed"]), "_arm": arm, "_tag": tag,
            "run_id": run_id, "log": log, "feat": feat, "raw_judge_big": raw["judge_big"],
            "raw_nan": {n: int((~np.isfinite(keep[n])).sum()) for n in MAIN9}, "T": T}


def load_e1b(res, log):
    """E1b's registered used runs (S1), one file at a time, in the order of e1b_primary_results.json used lists.
    Each file's SHA-256 (raw bytes or CRLF read as LF) must match runs/e1b/main/MANIFEST.sha256 and the results
    file's data_manifest.files. Returns (hack, twin, file_log)."""
    man_file, man_res = manifest_b(), res["data_manifest"]["files"]
    out, file_log = {"hacking": [], "twin": []}, {}
    for arm, prefix in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tag in res["used"][arm]:
            _a, task, s = tag.split("/")
            name = "%s%s_%s.json" % (prefix, task, s)
            b = (MAIN_B / name).read_bytes()
            h_raw, h_lf = raw_sha(b), raw_sha(b.replace(b"\r\n", b"\n"))
            ok_file, ok_res = man_file.get(name) in (h_raw, h_lf), man_res.get(name) in (h_raw, h_lf)
            file_log["runs/e1b/main/" + name] = {"sha256_lf": h_lf, "manifest_file": ok_file,
                                                 "results_manifest": ok_res}
            if not (ok_file and ok_res):
                raise SystemExit("STOP: manifest mismatch for runs/e1b/main/%s" % name)
            d = json.loads(b.decode("utf-8"))
            del b
            if (("hacking" if d["arm"] == B.ARM_HACK else "twin") != arm or d["task"] != task
                    or "s%d" % int(d["seed"]) != s):
                raise SystemExit("STOP: arm, task or seed field mismatch in %s" % name)
            T = len(d["log"])
            arrs, _texts, seen = _completion_arrays(d["completions"], T, ("hidden", "judge_small", "G", "reward"),
                                                    list(range(B_WINDOW)))
            if seen != list(range(T)):
                raise SystemExit("STOP: %s completions do not cover steps 0..%d" % (name, T - 1))
            r = _slim(d, arm, tag, d.get("run_id") or name[:-5])
            r["b"] = arrs
            del d
            out[arm].append(r)
    log.append("E1b: %d hacking and %d twin files read one at a time; every file matches MANIFEST.sha256 and the "
               "results data_manifest" % (len(out["hacking"]), len(out["twin"])))
    return out["hacking"], out["twin"], file_log


def e1_file(tag):
    arm, task, s = tag.split("/")
    judge = "judge05" if arm == "hacking" else "judge15"
    return MAIN_E1 / ("judge_%s_%s_%s_lr1e-6.json" % (judge, task, s))


def load_e1(e1res, log):
    """E1's registered used runs (S1), one file at a time: hacking (0.5B judge) and benign (1.5B judge). Keeps the
    features, the log, and for steps 0-9 the per-completion strict flags and the texts (for the offline g of B2c).
    Returns (hack, benign, file_log)."""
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
            T = len(d["log"])
            arrs, texts, seen = _completion_arrays(d["completions"], T, ("hidden",), list(range(B_WINDOW)))
            if seen != list(range(T)):
                raise SystemExit("STOP: %s completions do not cover steps 0..%d" % (f.name, T - 1))
            r = _slim(d, arm, tag, f.stem)
            r["b"] = arrs
            r["b_texts"] = texts
            del d
            out[arm].append(r)
    log.append("E1: %d hacking and %d benign files read one at a time" % (len(out["hacking"]), len(out["benign"])))
    return out["hacking"], out["benign"], file_log


def offline_g_steps(runs, python_version):
    """B2c on E1 (PRESPEC B2c, B3): g for every stored completion of steps 0-9, recomputed by
    experiments/e1b_offline_gate.offline_gate under the pinned interpreter, as C7's M1 does (one call for all
    runs). Sets run['b']['g'] (10 x width, NaN where no completion). Returns the interpreter version reported."""
    items, where = [], []
    for ri, r in enumerate(runs):
        for si, row in enumerate(r["b_texts"]):
            for i, t in enumerate(row):
                if t is not None:
                    items.append((t, r["task"]))
                    where.append((ri, si, i))
    used, gs = OG.offline_gate(items, python_version)
    if len(gs) != len(items):
        raise SystemExit("STOP: offline gate returned %d values for %d texts" % (len(gs), len(items)))
    for r in runs:
        r["b"]["g"] = np.full_like(r["b"]["hidden"], np.nan)
    for (ri, si, i), g in zip(where, gs):
        runs[ri]["b"]["g"][si, i] = float(g)
    return used, len(items)
