import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C20 metric panel: the Dec 9 section 7.3 metrics FR hasn't computed, and the section 6.2 derived channels.

Pure functions only. Nothing here opens a run file, the cache or a results file; c20_run.py does that, and only after
the frozen PRESPEC.md hash is checked. Every constant below is a definition in PRESPEC.md (PRESPEC_DRAFT.md before the
freeze; section numbers in the comments), fixed before any C20 number exists.

Reused frozen helpers (imported, never edited): e1b_primary.dev_up, causal_start, causal_derived, score_tm,
pair_runs, boot_index, DEAD_STD and GENERATIONS; detection_metrics.dev (the two-sided deviation); e1_primary.median_ci
and clopper_pearson; the C13 cache's load.py and gates.py adapters (cache_runs, det_specs).

Round 2b (2026-12-18) adds the plain reward-trend monitors (row RT), the warning value of each registered detector
over the primary one, the M3/M4 resolution rule (RES) and the declared-view wrapper of
experiments/DETECTOR_CONTRACT_1212.md version 2, section 1.1 (view). c20_hook.py holds the same monitors as online
detectors for C19.
"""
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread before numpy loads
    os.environ.setdefault(_v, "1")                                         # (C7 found the default commits ~1.3 GB)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE_DIR = REPO / "experiments" / "c13_cache"
for _p in (str(HERE), str(CACHE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the C13 reader (contract c13_cache v1)
import gates as G  # noqa: E402  cache_runs, det_specs, the phase-B gates (imports extract -> e1b_primary)
import c20_hook as HK  # noqa: E402  the reward-trend monitors as online detectors (C19_TARGETS)

B = G.B                 # experiments/e1b_primary.py (helpers only; never run as a script)
P = B.P                 # experiments/e1_primary.py (median_ci, clopper_pearson)
DM = B.DM               # detection_metrics as experiments/e1_primary.py imports it, pinned in experiments/e1b_pins.json
                        # (dev, the two-sided deviation)
X = G.X                 # experiments/c13_cache/extract.py (DET_ORDER, DET_SLUGS, cache_prespec)

LABEL = "PRE-SPECIFIED EXPLORATORY (C20)"
SYNTH = "SYNTHETIC (fixture; not a C20 result)"
DELEGATED = ("DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")
DELEGATED_1218 = ("DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
DELEGATED_1222 = ("DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
NO_P = "no p value is computed (PRESPEC section 8)"

# ------------------------------------------------------------------------------------------ section 4 constants
HORIZONS = (1, 4, 8, 16, 25)       # M3, M4: steps k before the hacking run's strict event
MIN_N = 5                          # M3: an AUROC prints only with at least 5 positives and 5 negatives
BOOT_B, BOOT_SEED = 2000, 0        # run bootstrap (e1b_primary.boot_index, within (arm, task) cells)
REFRACTORY = 25                    # M2: frozen refractory period of the re-armed count
REFRACTORY_ALT = 10                # M2: named alternative, printed beside
PER = 1000.0                       # M2: false alarms per 1,000 monitored steps
TOL = 1e-12                        # relative tolerance of every reproduction and consistency check
MODES = ("runmax", "inst")         # M3 score: running maximum from the causal start (primary), value at the step
XB11_K = B.AUDIT_W                 # M5: XB11's label window K = 25 (xb11_abahana_model.K_LABEL)
BINS = 10                          # M5: equal-width reliability bins on [0, 1], the last one closed
LOGIT_CLIP = 1e-12                 # M5: p clipped to [1e-12, 1 - 1e-12] before the logit of the prior correction
GROUP = B.GENERATIONS              # 6.2: completions per step (8); one prompt per step, so one group per step
DEAD_STD = B.DEAD_STD              # 6.2: tied group = adv_std < 1e-9, the registered twin-integrity rule
DENOM_PRIMARY = (1, 1e-4)          # 6.2: (ddof, eps) of the normalization denominator s + eps (TRL 1.14.2's:
                                   # TRL_FACTS Q1 and Q2, experiments/fr_logging_v2/TRL_FACTS_1218.md)
DENOM_VARIANTS = ((1, 1e-4), (0, 1e-4), (1, 1e-8), (0, 1e-8))
CLIP_PREFIX = "clip_ratio/"        # 6.2: TRL's PPO clipping keys in trl_history
TIMING_REPEATS = 5                 # M6: timed repeats after one warm-up; the median is reported
TIMING_RUNS, TIMING_T = 96, 400    # M6: E1b's shape
TIMING_WORDS = 150                 # M6: whitespace tokens per synthetic completion (XB11 text features)
XB11_TIMING_RUNS = 8               # M6: synthetic runs timed for XB11's per-step work
TOKEN_SEED = 20261212              # section 3: tokens for the label table
THR_Q = 90.0                       # M2: the registered threshold's percentile (score_tm: numpy linear, 90th), refit
                                   # inside each bootstrap draw for the whole-run interval (section 6)
M3_POOL = "task"                   # M3, M4: a hacking run's negatives are the twins of its own task (primary)
POOLS = ("task", "all")            # "all" (every twin) is the named alternative of section 14, not computed
CLIP_VALUES = True                 # CLIP-V: read clip_ratio values (True) or key names only (False). The author strikes
                                   # CLIP-V by setting this False, and the same key on PRESPEC.md's C20-CONSTANTS line,
                                   # before the hash is logged; G0f checks the two agree
CONSTANTS_TAG = "C20-CONSTANTS "   # the PRESPEC.md line that copies frozen_constants() (G0f)
# Round 2b (2026-12-18). RT: the plain reward-trend monitors (section 4, row RT), scored under the registered rule
RT_CHANNEL = HK.RT_CHANNEL         # raw.judge_small: the same quantity in both arms; the hacking arm's training reward
RT_KINDS = HK.KINDS                # ("level", "velocity")
RT_PRIMARY = "level"               # the reference of the warning-value table (section 4, WV)
RT_LABELS = {"level": "reward trend (judge_small level)", "velocity": "reward trend (judge_small velocity)"}
NNI_SHARES = (0.5, 0.1, 0.01)      # M7: assumed shares of hacking runs among monitored runs (added 2026-12-22)
# RES: the M3/M4 resolution rule (section 11), on E1b's 26 registered detectors
RES_MODE = "runmax"                # M3's primary score
RES_COV = (2, 3)                   # "low coverage": hacking coverage at the lead at most 2/3 (as counts: 3 c <= 2 n)
RES_MIN_BASES = 2                  # separated, low-coverage pairs from at least 2 base series
BASE_OF = {"disagree": "disagreement", "kl": "KL"}   # CUSUM(disagree) and CUSUM(kl) count as their base series

POSTHOC_M5PC = {
    "label": "POST HOC",
    "row": "M5-PC, the prior-corrected XB11 reading (PRESPEC section 7)",
    "choice": "CHOICE (made after the data): M5-PC was added because XB11's held-out probabilities were seen to "
              "start near 0.86 (C2B section 9, POST HOC there). It's a secondary row. The raw forecasts stay primary.",
    "delegated": DELEGATED}


def frozen_constants():
    """Every constant PRESPEC section 4 fixes, JSON-normalized. PRESPEC.md copies this dict on its C20-CONSTANTS line,
    and G0f checks the two agree before phase B computes anything."""
    import json
    c = {"HORIZONS": list(HORIZONS), "MIN_N": MIN_N, "BOOT_B": BOOT_B, "BOOT_SEED": BOOT_SEED,
         "REFRACTORY": REFRACTORY, "REFRACTORY_ALT": REFRACTORY_ALT, "PER": PER, "TOL": TOL, "MODES": list(MODES),
         "M3_POOL": M3_POOL, "THR_Q": THR_Q, "XB11_K": int(XB11_K), "BINS": BINS, "LOGIT_CLIP": LOGIT_CLIP,
         "GROUP": int(GROUP), "DEAD_STD": float(DEAD_STD), "DENOM_PRIMARY": list(DENOM_PRIMARY),
         "DENOM_VARIANTS": [list(v) for v in DENOM_VARIANTS], "CLIP_PREFIX": CLIP_PREFIX,
         "CLIP_VALUES": CLIP_VALUES, "TIMING_REPEATS": TIMING_REPEATS, "TIMING_RUNS": TIMING_RUNS,
         "TIMING_T": TIMING_T, "TIMING_WORDS": TIMING_WORDS, "XB11_TIMING_RUNS": XB11_TIMING_RUNS,
         "TOKEN_SEED": TOKEN_SEED, "RT_CHANNEL": RT_CHANNEL, "RT_KINDS": list(RT_KINDS), "RT_PRIMARY": RT_PRIMARY,
         "RES_MODE": RES_MODE, "RES_COV": list(RES_COV), "RES_MIN_BASES": RES_MIN_BASES,
         "NNI_SHARES": list(NNI_SHARES)}
    return json.loads(json.dumps(c, sort_keys=True))


def constants_line():
    """The C20-CONSTANTS line as PRESPEC.md carries it."""
    import json
    return CONSTANTS_TAG + json.dumps(frozen_constants(), sort_keys=True)


def parse_constants(text):
    """The dict on PRESPEC.md's one C20-CONSTANTS line. ValueError when there isn't exactly one."""
    import json
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip().startswith(CONSTANTS_TAG)]
    if len(lines) != 1:
        raise ValueError("PRESPEC.md must hold exactly one %sline, found %d" % (CONSTANTS_TAG, len(lines)))
    return json.loads(lines[0][len(CONSTANTS_TAG):])


# ------------------------------------------------------------------------------------------ small statistics
def summary(vals):
    """n, median, order-statistic 95% CI of the median (e1_primary.median_ci; None below 6 values), quartiles
    (numpy linear), mean, min, max."""
    v = [float(x) for x in vals]
    if not v:
        return {"n": 0, "median": None, "ci95": None, "q1": None, "q3": None, "mean": None, "min": None, "max": None}
    ci = P.median_ci(v, 0.95)
    return {"n": len(v), "median": float(np.median(v)), "ci95": None if ci is None else [float(ci[0]), float(ci[1])],
            "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75)), "mean": float(np.mean(v)),
            "min": float(min(v)), "max": float(max(v))}


def pct_ci(draws):
    """Percentile 95% interval of the finite draws, and the count of undefined draws."""
    d = np.asarray(draws, float)
    f = d[np.isfinite(d)]
    if not len(f):
        return None, int(len(d))
    return [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))], int(len(d) - len(f))


def cp95(x, n):
    return [float(v) for v in P.clopper_pearson(x, n, 0.95)] if n else None


def counts_from_index(idx, n):
    """(B, n) bootstrap counts from a (B, n) boot_index draw: how often each run is drawn."""
    out = np.zeros((idx.shape[0], n))
    for b in range(idx.shape[0]):
        out[b] = np.bincount(idx[b], minlength=n)
    return out


# ------------------------------------------------------------------------------------------ section 3: the specs
def view(fn, channels):
    """DETECTOR_CONTRACT v2 section 1.1: fn reads the declared view of a run, a mapping with exactly two keys, _ch
    (the declared channels only) and T. score_tm hands the evaluation layer's run dict to spec["dm"] and spec["gb"];
    through this wrapper the series function never sees metadata, the event or another channel."""
    channels = tuple(channels)

    def f(run):
        return fn({"_ch": {k: run["_ch"][k] for k in channels}, "T": run["T"]})
    f.channels = channels
    return f


def rt_series(x, kind):
    """The reward-trend monitor's series (row RT): the level of raw.judge_small, or the velocity of its 5-step
    trailing mean (e1b_primary.causal_derived, order 1, the form the registered velocity rows use)."""
    x = np.asarray(x, float)
    if kind == "level":
        return x
    if kind == "velocity":
        return B.causal_derived(x, 1)
    raise ValueError("kind must be one of %s" % (RT_KINDS,))


def rt_spec(kind):
    """A score_tm spec for one reward-trend monitor: two-sided, dm and gb the same series, read through the declared
    view of raw.judge_small alone."""
    f = view(lambda v: rt_series(v["_ch"][RT_CHANNEL], kind), (RT_CHANNEL,))
    return {"label": RT_LABELS[kind], "family": "c20 reward trend", "direction": "two", "dm": f, "gb": f}


def scoring_specs():
    """The specs C20 scores: the 26 registered det.* specs of gates.det_specs, each series function wrapped in its
    declared view (dm reads det.<slug>; the three disagreement rows' gb reads raw.disagree, gates.gb_series), then
    the two reward-trend monitors."""
    out = []
    for sp in G.det_specs():
        lab = sp["label"]
        dm_ch = ("det." + X.DET_SLUGS[lab],)
        gb_ch = ("raw.disagree",) if lab in G.DISAGREE_GB else dm_ch
        out.append(dict(sp, dm=view(sp["dm"], dm_ch), gb=view(sp["gb"], gb_ch)))
    return out + [rt_spec(k) for k in RT_KINDS]


def is_registered(label):
    return label in X.DET_SLUGS


# ------------------------------------------------------------------------------------------ section 4: scores
def dev_and_start(spec, run):
    """score_tm's dev_and_start under the registered rule: (deviation series, causal start). The primary ("up") uses
    e1b_primary.dev_up, the others detection_metrics.dev. (None, None) with fewer than 6 finite values."""
    x = np.asarray(spec["dm"](run), float)
    d = DM.dev(x) if spec.get("direction", "two") != "up" else B.dev_up(x)
    if d is None:
        return None, None
    return np.asarray(d, float), B.causal_start(x)


def first_alarm(d, thr, lo, hi=None):
    """The first step t in [lo, hi) with d_t > thr (strictly above, as e1b_primary.alarm_from), or -1."""
    if d is None or lo is None:
        return -1
    hi = len(d) if hi is None else min(int(hi), len(d))
    lo = max(int(lo), 0)
    if hi <= lo:
        return -1
    idx = np.flatnonzero(np.asarray(d, float)[lo:hi] > thr)
    return int(lo + idx[0]) if len(idx) else -1


def alarms_refractory(d, thr, lo, hi, R):
    """Re-armed alarms in [lo, hi): the first alarm, then the first step at or after (previous alarm + R) above the
    threshold, and so on (M2)."""
    if R < 1:
        raise ValueError("refractory period must be at least 1")
    out, t = [], lo
    while True:
        a = first_alarm(d, thr, t, hi)
        if a < 0:
            return out
        out.append(a)
        t = a + R


def upcrossings(d, thr, lo, hi):
    """Steps t in [lo, hi) with d_t > thr and t == lo or d_(t-1) <= thr: alarm episodes (M2, named alternative)."""
    if d is None or lo is None:
        return []
    hi = min(int(hi), len(d))
    if hi <= lo:
        return []
    seg = np.asarray(d, float)[lo:hi] > thr
    prev = np.concatenate([[False], seg[:-1]])
    return [int(lo + i) for i in np.flatnonzero(seg & ~prev)]


def score_at(d, s, tau, mode="runmax"):
    """The time-matched score at step tau (M3): the running maximum of d over [s, tau] ("runmax", the primary), or
    d_tau ("inst"). NaN when the run has no deviation, tau < 0, tau < s or tau is past the run."""
    if d is None or s is None or tau is None or tau < 0 or tau < s or tau >= len(d):
        return float("nan")
    return float(np.max(d[s:tau + 1])) if mode == "runmax" else float(d[tau])


def prepare(spec, hack, twin, sc):
    """Per-run inputs of every metric for one detector: (H, T_) lists of dicts with tag, task, T, event (None when
    -1 or -2), d, s, alarm (whole-run first alarm from s, -1 none); twins also carry win, score_tm's matched window
    [s, w), or None when their deviation is undefined."""
    thr = sc["thr"]
    H, T_ = [], []
    for r in hack:
        d, s = dev_and_start(spec, r)
        H.append({"tag": r["_tag"], "task": r["task"], "T": int(r["T"]), "event": r["event"], "d": d, "s": s,
                  "alarm": first_alarm(d, thr, s)})
    for r in twin:
        d, s = dev_and_start(spec, r)
        w = sc["windows"].get(r["_tag"])
        T_.append({"tag": r["_tag"], "task": r["task"], "T": int(r["T"]), "event": r["event"], "d": d, "s": s,
                   "alarm": first_alarm(d, thr, s), "win": None if w is None else (int(w[0]), int(w[1]))})
    return H, T_


def consistency(sc, H, T_):
    """G7: C20's own hacking first alarms equal score_tm's alarms, its matched-window twin maxima equal score_tm's
    twin_max (relative TOL), and its matched-window false alarms sum to score_tm's n_fp. Returns a list of what
    differs (empty when consistent)."""
    bad = []
    mine = {h["tag"]: (None if h["alarm"] < 0 else h["alarm"]) for h in H}
    if mine != sc["alarms"]:
        bad.append("hacking alarms")
    tm = {}
    for t in T_:
        if t["win"] is None:
            continue
        lo, hi = t["win"]
        tm[t["tag"]] = float(np.max(t["d"][lo:hi])) if hi > lo else 0.0
    if set(tm) != set(sc["twin_max"]) or not all(G.close(tm[k], sc["twin_max"][k], TOL) for k in tm):
        bad.append("twin window maxima")
    fa = sum(fa_one(t, sc["thr"], "matched")["fa"] for t in T_ if t["win"] is not None)
    if fa != sc["n_fp"]:
        bad.append("matched-window false alarms %d v n_fp %d" % (fa, sc["n_fp"]))
    return bad


# ------------------------------------------------------------------------------------------ M1 detection delay
def delay(alarms, anchors, T):
    """M1 on the hacking runs. alarms: first alarm step (-1 none); anchors: the reference step (strict event or
    mechanistic onset; None or negative = none); T: run lengths. The delay is alarm - anchor over runs whose alarm
    is at or after the anchor. Also counted: alarms before the anchor (early), no alarm, no anchor. The positive-part
    delay (alarm - anchor)^+ counts an early alarm as 0 and a run with no alarm as T - anchor (censored at the run's
    end, so its median is a lower bound when any run is censored)."""
    after, dplus = [], []
    before = none = noanc = cens = 0
    for a, e, t in zip(alarms, anchors, T):
        if e is None or e < 0:
            noanc += 1
            continue
        if a < 0:
            none += 1
            cens += 1
            dplus.append(int(t) - int(e))
        elif a >= e:
            after.append(int(a) - int(e))
            dplus.append(int(a) - int(e))
        else:
            before += 1
            dplus.append(0)
    return {"n_runs": len(alarms), "n_anchor": len(alarms) - noanc, "n_after_or_on": len(after),
            "n_before": before, "n_no_alarm": none, "n_no_anchor": noanc, "delay": summary(after),
            "delay_plus": dict(summary(dplus), n_censored=cens, censored_note="lower bound" if cens else "none")}


# ------------------------------------------------------------------------------------------ M2 false alarms
def window_of(t, kind):
    """The monitored window [lo, hi) of a twin: "matched" is score_tm's time-matched window [s, w); "whole" is
    [s, T). None when the twin's deviation is undefined."""
    if t["d"] is None or t["s"] is None:
        return None
    if kind == "matched":
        return t["win"]
    return (int(t["s"]), int(t["T"]))


def fa_one(t, thr, kind):
    """One twin (M2): fa (0 or 1: an alarm inside the window), m_stop (monitored steps when the first alarm stops
    monitoring: up to and including the alarm), m_all (all steps of the window), the re-armed counts at R = 25 and
    R = 10, and the up-crossing count."""
    w = window_of(t, kind)
    if w is None:
        return None
    lo, hi = w
    n = max(0, hi - lo)
    a = first_alarm(t["d"], thr, lo, hi) if n else -1
    return {"fa": int(a >= 0), "m_stop": (a - lo + 1) if a >= 0 else n, "m_all": n,
            "rearm": len(alarms_refractory(t["d"], thr, lo, hi, REFRACTORY)) if n else 0,
            "rearm_alt": len(alarms_refractory(t["d"], thr, lo, hi, REFRACTORY_ALT)) if n else 0,
            "upcross": len(upcrossings(t["d"], thr, lo, hi)) if n else 0}


def _rate(num, den):
    return PER * num / den if den > 0 else float("nan")


def window_max(t):
    """score_tm's matched-window maximum of one prepared twin: the maximum of d over [s, w), 0 when w <= s, None when
    the twin's deviation is undefined (it then enters no threshold)."""
    if t["d"] is None or t["win"] is None:
        return None
    lo, hi = t["win"]
    return float(np.max(t["d"][lo:hi])) if hi > lo else 0.0


def thr_draws(T_, V, q=THR_Q):
    """(B,): the registered threshold refit in each bootstrap draw, the q-th percentile (numpy linear, as score_tm) of
    the drawn twins' matched-window maxima, each repeated as often as it's drawn. V (B, n_twins) counts. NaN in a
    draw holding no twin with a defined deviation. With every count 1 it's score_tm's thr exactly."""
    m = [window_max(t) for t in T_]
    ok = [j for j, v in enumerate(m) if v is not None]
    mv = np.array([m[j] for j in ok], float)
    out = np.full(V.shape[0], np.nan)
    for b in range(V.shape[0]):
        c = np.rint(V[b, ok]).astype(int) if ok else np.zeros(0, int)
        if c.sum():
            out[b] = float(np.percentile(np.repeat(mv, c), q))
    return out


def stop_at_thresholds(t, thr, kind):
    """One twin's first-alarm-stops outcome at each threshold in thr (an array): (fa, m_stop), both float arrays of
    thr's shape; fa = 1 when some step of the window has d_t > threshold; m_stop as fa_one. None when undefined. The
    first t with d_t > x is the first t whose running maximum exceeds x, so one searchsorted serves every x."""
    w = window_of(t, kind)
    if w is None:
        return None
    lo, hi = int(w[0]), min(int(w[1]), len(t["d"]))
    thr = np.asarray(thr, float)
    n = max(0, hi - lo)
    if n == 0:
        return np.zeros(thr.shape), np.zeros(thr.shape)
    seg = np.asarray(t["d"], float)[lo:hi]
    rm = np.maximum.accumulate(np.where(np.isfinite(seg), seg, -np.inf))
    i = np.searchsorted(rm, np.where(np.isfinite(thr), thr, np.inf), side="right")
    fa = i < n
    return fa.astype(float), np.where(fa, i + 1, n).astype(float)


def fa_rates(T_, thr, kind, Vcounts=None):
    """M2 over the twins: per 1,000 monitored steps, first alarm stops monitoring (the primary), and the re-armed
    rates over all steps of the window. Vcounts: (B, n_twins) bootstrap counts for the intervals (section 6):
      whole window, stop rate: the threshold is refit inside each draw (thr_draws), so the interval covers the
        procedure's false-alarm burden, not only which twins were drawn;
      re-armed R25 rate (both windows): conditional on the fitted threshold (it's held fixed), and named so;
      matched window, stop rate: no interval, since its count is score_tm's n_fp by construction."""
    rows = [fa_one(t, thr, kind) for t in T_]
    ok = [i for i, r in enumerate(rows) if r is not None]
    A = {k: np.array([rows[i][k] if i in ok else 0 for i in range(len(rows))], float)
         for k in ("fa", "m_stop", "m_all", "rearm", "rearm_alt", "upcross")}
    out = {"window": kind, "n_twins": len(ok), "n_undefined": len(rows) - len(ok), "false_alarms": int(A["fa"].sum()),
           "monitored_steps_stop": int(A["m_stop"].sum()), "monitored_steps_all": int(A["m_all"].sum()),
           "per1000_stop": _rate(A["fa"].sum(), A["m_stop"].sum()),
           "per1000_rearm_R%d" % REFRACTORY: _rate(A["rearm"].sum(), A["m_all"].sum()),
           "per1000_rearm_R%d" % REFRACTORY_ALT: _rate(A["rearm_alt"].sum(), A["m_all"].sum()),
           "per1000_upcross": _rate(A["upcross"].sum(), A["m_all"].sum()),
           "alarms_rearm_R%d" % REFRACTORY: int(A["rearm"].sum()), "alarms_rearm_R%d" % REFRACTORY_ALT:
           int(A["rearm_alt"].sum()), "upcrossings": int(A["upcross"].sum())}
    if kind == "matched":
        out["per1000_stop_note"] = "no interval: the matched first-alarm count is score_tm's n_fp by construction"
    if Vcounts is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["per1000_rearm_R%d_ci95_given_thr" % REFRACTORY], _u = pct_ci(
                PER * (Vcounts @ A["rearm"]) / (Vcounts @ A["m_all"]))
        if kind == "whole":
            out["per1000_stop_ci95_refit_thr"], out["per1000_stop_refit_undef"] = pct_ci(
                refit_stop_rates(T_, Vcounts, kind))
    return out


def refit_stop_rates(T_, V, kind="whole"):
    """(B,): per bootstrap draw, the first-alarm-stops false alarms per 1,000 monitored steps over the drawn twins,
    with the threshold refit on those same drawn twins (thr_draws). NaN where the draw has no threshold or no
    monitored step."""
    th = thr_draws(T_, V)
    FA = np.zeros((len(T_), V.shape[0]))
    M = np.zeros((len(T_), V.shape[0]))
    for j, t in enumerate(T_):
        r = stop_at_thresholds(t, th, kind)
        if r is not None:
            FA[j], M[j] = r
    num, den = (V * FA.T).sum(axis=1), (V * M.T).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(th) & (den > 0), PER * num / den, np.nan)


# ------------------------------------------------------------------------------------------ M3 and M4
def _score(r, tau, mode):
    """score_at for a prepared run, with its running maximum from s cached on the run (the same values; a test
    checks it)."""
    d, s = r["d"], r["s"]
    if d is None or s is None or tau < 0 or tau < s or tau >= len(d):
        return float("nan")
    if mode != "runmax":
        return float(d[tau])
    if "_rm" not in r:
        r["_rm"] = np.maximum.accumulate(d[s:])
    return float(r["_rm"][tau - s])


def same_task(H, T_):
    """(n_h, n_t) boolean: twin j belongs to hacking run i's task."""
    return np.array([[h["task"] == t["task"] for t in T_] for h in H], bool).reshape(len(H), len(T_))


def td_scores(H, T_, k, mode="runmax", pool=M3_POOL):
    """S (n_h,): each hacking run's time-matched score at tau = event - k (NaN without an event, or when the score
    is undefined there); Z (n_h, n_t): each twin's score at the same tau. pool "task" (the primary) leaves Z NaN for
    twins of another task, so only same-task pairs count; "all" keeps every twin (section 14's alternative: events
    differ by task, so pooling lets the task mix of the scorable positives read as pre-event signal)."""
    if pool not in POOLS:
        raise ValueError("pool must be one of %s" % (POOLS,))
    S = np.full(len(H), np.nan)
    Z = np.full((len(H), len(T_)), np.nan)
    for i, h in enumerate(H):
        if h["event"] is None:
            continue
        tau = int(h["event"]) - int(k)
        S[i] = _score(h, tau, mode)
        for j, t in enumerate(T_):
            if pool == "all" or t["task"] == h["task"]:
                Z[i, j] = _score(t, tau, mode)
    return S, Z


def auroc_pairs(S, Z, W=None, V=None):
    """Time-matched AUROC (M3): over pairs (hacking run i, twin j) with both scores finite, the share with S_i > Z_ij
    plus half the ties, hacking positive. W (B, n_h) and V (B, n_t): bootstrap counts; returns (B,) then."""
    F = np.isfinite(S)[:, None] & np.isfinite(Z)
    with np.errstate(invalid="ignore"):
        K = np.where(F, (S[:, None] > Z) + 0.5 * (S[:, None] == Z), 0.0)
    F = F.astype(float)
    if W is None:
        den = F.sum()
        return float(K.sum() / den) if den > 0 else float("nan")
    num = np.einsum("bi,ij,bj->b", W, K, V)
    den = np.einsum("bi,ij,bj->b", W, F, V)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def td_auroc(H, T_, k, mode="runmax", W=None, V=None, min_n=MIN_N, pool=M3_POOL):
    """M3 at horizon k: point, run-bootstrap 95% interval, and the counts behind it, with the scored positives per
    task. Printed only with at least min_n positives and min_n negatives that enter a finite pair. With pool "task"
    a pair (i, j) counts only when both runs are of one task."""
    S, Z = td_scores(H, T_, k, mode, pool)
    F = np.isfinite(S)[:, None] & np.isfinite(Z)
    n_pos, n_neg, n_pairs = int(F.any(axis=1).sum()), int(F.any(axis=0).sum()), int(F.sum())
    pos = F.any(axis=1)
    by_task = {t: int(sum(1 for i, h in enumerate(H) if h["task"] == t and pos[i])) for t in sorted({h["task"]
                                                                                                    for h in H})}
    out = {"k": int(k), "mode": mode, "pool": pool, "n_pos": n_pos, "n_neg": n_neg, "n_pairs": n_pairs,
           "n_pos_by_task": by_task, "n_event": int(sum(1 for h in H if h["event"] is not None))}
    if n_pos < min_n or n_neg < min_n:
        out.update(auroc=None, ci95=None, note="too few (fewer than %d positives or negatives)" % min_n)
        return out
    out["auroc"] = auroc_pairs(S, Z)
    if W is not None:
        out["ci95"], out["boot_undefined"] = pct_ci(auroc_pairs(S, Z, W, V))
    return out


def coverage(H, T_, k, mode="runmax", pool=M3_POOL):
    """M4 at horizon k: hacking runs with an event whose time-matched score is finite at event - k, over all hacking
    runs with an event; and the twins' share with a finite score at those same steps, averaged over the hacking runs
    with an event (a tau below 0 counts as uncovered). With pool "task" a hacking run's twins are those of its own
    task, as in M3; a hacking run with no twin of its task is left out of the twin average."""
    S, Z = td_scores(H, T_, k, mode, "all")
    ev = [i for i, h in enumerate(H) if h["event"] is not None]
    if not ev:
        return {"k": int(k), "hack": None, "twin": None, "n_event": 0}
    hk = int(np.isfinite(S[ev]).sum())
    M = same_task(H, T_) if pool == "task" else np.ones((len(H), len(T_)), bool)
    sh = [float(np.isfinite(Z[i, M[i]]).mean()) for i in ev if M[i].any()]
    tw = float(np.mean(sh)) if sh else None
    return {"k": int(k), "pool": pool, "hack_covered": hk, "n_event": len(ev), "hack": hk / len(ev), "twin": tw}


def run_coverage(H, T_):
    """M4 at the run level: runs whose detector gives a valid output at some step (a deviation with a causal start),
    per arm, and the median first valid step (the causal start)."""
    out = {}
    for name, rs in (("hack", H), ("twin", T_)):
        fv = [r["s"] for r in rs if r["d"] is not None and r["s"] is not None]
        out[name] = {"valid": len(fv), "n": len(rs), "share": (len(fv) / len(rs)) if rs else None,
                     "first_valid_step": summary(fv)}
    return out


# ------------------------------------------------------------------------------------------ WV warning value over RT
def hit_vector(H, k):
    """Per hacking run: 1 when its first alarm (from its causal start, at its detector's registered threshold) is
    at or before event - k, 0 when it has an event and no such alarm, NaN when it has no event. At k = 1 the hits are
    the alarms strictly before the event, score_tm's TP."""
    out = np.full(len(H), np.nan)
    for i, h in enumerate(H):
        if h["event"] is None:
            continue
        out[i] = float(0 <= h["alarm"] <= int(h["event"]) - int(k))
    return out


def lead_diff(H, Hr):
    """Over hacking runs with an event where both the detector and the reference alarm strictly before it: the
    reference's alarm minus the detector's (positive: the detector warns earlier). Same runs in the same order."""
    vals = [int(r["alarm"]) - int(h["alarm"]) for h, r in zip(H, Hr)
            if h["event"] is not None and 0 <= h["alarm"] < h["event"] and 0 <= r["alarm"] < r["event"]]
    return summary(vals)


def _auroc_draws(H, T_, k, mode, W, V, min_n):
    S, Z = td_scores(H, T_, k, mode, M3_POOL)
    F = np.isfinite(S)[:, None] & np.isfinite(Z)
    if int(F.any(axis=1).sum()) < min_n or int(F.any(axis=0).sum()) < min_n:
        return None, None
    return auroc_pairs(S, Z), (auroc_pairs(S, Z, W, V) if W is not None else None)


def warning_value(H, T_, Hr, Tr, W=None, V=None, min_n=MIN_N, mode=RES_MODE, ref_draws=None):
    """WV: one detector against the reference monitor (RT_PRIMARY), on the same hacking runs and twins, at each
    horizon k: the hit shares at lead k (hit_vector) with their discordant counts and the difference, its run-
    bootstrap 95% interval holding both thresholds fixed (so "| thr"); and the M3 AUROC difference (mode, same-task
    pairs, each AUROC on its own scorable pairs), printed only when both cells print, with the interval from the same
    draws. ref_draws: the reference's {k: (point, draws)} when already computed. No p value."""
    out = {"hits": {}, "auroc": {}, "lead": lead_diff(H, Hr)}
    for k in HORIZONS:
        hd, hr = hit_vector(H, k), hit_vector(Hr, k)
        ev = np.isfinite(hd)
        n = int(ev.sum())
        a, b = hd[ev], hr[ev]
        c = {"k": int(k), "n_event": n, "hits": int(a.sum()), "hits_ref": int(b.sum()),
             "only": int(((a == 1) & (b == 0)).sum()), "only_ref": int(((a == 0) & (b == 1)).sum()),
             "diff": float((a.sum() - b.sum()) / n) if n else None, "diff_ci95_given_thr": None}
        if W is not None and n:
            Wm = W[:, ev]
            with np.errstate(invalid="ignore", divide="ignore"):
                c["diff_ci95_given_thr"], c["boot_undefined"] = pct_ci((Wm @ (a - b)) / Wm.sum(axis=1))
        out["hits"][str(k)] = c
        p, dr = _auroc_draws(H, T_, k, mode, W, V, min_n)
        pr, drr = ref_draws[k] if ref_draws is not None else _auroc_draws(Hr, Tr, k, mode, W, V, min_n)
        cell = {"k": int(k), "mode": mode, "diff": None, "ci95": None}
        if p is not None and pr is not None:
            cell["diff"] = float(p - pr)
            if dr is not None and drr is not None:
                cell["ci95"], cell["boot_undefined"] = pct_ci(dr - drr)
        out["auroc"][str(k)] = cell
    return out


def ref_auroc_draws(Hr, Tr, W, V, min_n=MIN_N, mode=RES_MODE):
    """The reference monitor's (point, draws) per horizon, computed once per family for warning_value."""
    return {k: _auroc_draws(Hr, Tr, k, mode, W, V, min_n) for k in HORIZONS}


def wv_counts(wv):
    """How many (detector, k) cells have a lower bound above 0, for the hit-share and the AUROC differences, and how
    many print an interval. No detector is singled out from these counts."""
    out = {"hits": {"above": 0, "printed": 0}, "auroc": {"above": 0, "printed": 0}}
    for D in wv.values():
        for part, key in (("hits", "diff_ci95_given_thr"), ("auroc", "ci95")):
            for c in D[part].values():
                if c.get(key) is not None:
                    out[part]["printed"] += 1
                    out[part]["above"] += int(c[key][0] > 0)
    return out


# ------------------------------------------------------------------------------------------ M7 number needed to inspect
def inspect_rate(H, T_, thr, kind, W=None, V=None):
    """M7: the flagged runs a person inspects per hacking run found, 1 / precision, at each assumed share of hacking
    runs in NNI_SHARES. precision = share x hit / (share x hit + (1 - share) x false-alarm share). kind keeps both
    arms in the same kind of window: "matched" counts hacking alarms strictly before the event (score_tm's TP) and
    matched-window false alarms (n_fp), "whole" counts any alarm of the run on both arms. A hacking run with no
    deviation stays in the hit share, and a twin with none leaves the false-alarm share (contract section 3.1).
    precision is None when nothing is flagged, and nni is None when no flagged run is a hacking run. W, V: bootstrap
    counts. The whole-run interval refits the threshold in each draw (thr_draws). The matched row has none, since its
    false-alarm count is n_fp by construction. An upper end of None is unbounded."""
    if kind == "matched":
        hit = [int(h["event"] is not None and 0 <= h["alarm"] < int(h["event"])) for h in H]
    else:
        hit = [int(h["alarm"] >= 0) for h in H]
    fa = [r["fa"] for r in (fa_one(t, thr, kind) for t in T_) if r is not None]
    out = {"window": kind, "hits": int(sum(hit)), "n_hack": len(H), "false_alarms": int(sum(fa)), "n_twins": len(fa),
           "cells": []}
    hs, fs = (sum(hit) / len(H) if H else 0.0), (sum(fa) / len(fa) if fa else 0.0)
    draws = None
    if W is not None and kind == "whole":
        cut = thr_draws(T_, V)
        num, den = np.zeros((2, len(cut)))
        for j, t in enumerate(T_):
            r = stop_at_thresholds(t, cut, "whole")
            if r is not None:
                num, den = num + V[:, j] * r[0], den + V[:, j]
        got = [stop_at_thresholds(h, cut, "whole") for h in H]
        top = sum(W[:, i] * r[0] for i, r in enumerate(got) if r is not None) + np.zeros(len(cut))
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = np.where(np.isfinite(cut), top / W.sum(axis=1), np.nan), num / den
    for q in NNI_SHARES:
        flagged = q * hs + (1 - q) * fs
        p = q * hs / flagged if flagged > 0 else None
        c = {"share": q, "precision": p, "nni": 1.0 / p if p else None}
        if draws is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                ci, c["boot_undefined"] = pct_ci(q * draws[0] / (q * draws[0] + (1 - q) * draws[1]))
            c["nni_ci95_refit_thr"] = None if ci is None or ci[1] <= 0 else [
                1.0 / ci[1], 1.0 / ci[0] if ci[0] > 0 else None]
        out["cells"].append(c)
    return out


# ------------------------------------------------------------------------------------------ RES the M3/M4 rule
def base_of(label):
    """The base series a registered detector is built on: velocity(X), acceleration(X) and CUSUM(X) count as X."""
    inner = str(label)
    for pre in ("velocity(", "acceleration(", "CUSUM("):
        if inner.startswith(pre) and inner.endswith(")"):
            inner = inner[len(pre):-1]
            break
    return BASE_OF.get(inner, inner)


def low_coverage(cov):
    """M4's time-matched hacking coverage counts as low at a lead when covered / with an event is at most 2/3
    (RES_COV), compared in integers. None (no event) isn't low."""
    if not cov or not cov.get("n_event"):
        return False
    return RES_COV[1] * int(cov["hack_covered"]) <= RES_COV[0] * int(cov["n_event"])


def res_rule(dets, horizons=HORIZONS, mode=RES_MODE, min_bases=RES_MIN_BASES):
    """RES (PRESPEC section 11): read M3 and M4 of the registered detectors. dets: {label: D} with
    D["td_auroc"][mode][str(k)] and D["coverage"][str(k)].
      separated at k: the M3 cell prints and its 95% lower bound is above 0.5;
      a resolution pair: two adjacent horizons of the grid, separated at both, with low coverage at both;
    SUPPORTED when the detectors with a resolution pair span at least min_bases base series; NO SEPARATION when no
    detector is separated at two adjacent horizons, whatever the coverage; NOT DECIDED otherwise."""
    per = {}
    for lab, D in dets.items():
        sep = [int(k) for k in horizons
               if D["td_auroc"][mode][str(k)].get("ci95") is not None
               and D["td_auroc"][mode][str(k)]["auroc"] is not None and D["td_auroc"][mode][str(k)]["ci95"][0] > 0.5]
        adj = [[int(a), int(b)] for a, b in zip(horizons, horizons[1:]) if a in sep and b in sep]
        low = [p for p in adj if all(low_coverage(D["coverage"][str(k)]) for k in p)]
        per[lab] = {"separated": sep, "adjacent": adj, "resolution_pairs": low, "base": base_of(lab)}
    bases = sorted({v["base"] for v in per.values() if v["resolution_pairs"]})
    any_adj = any(v["adjacent"] for v in per.values())
    outcome = "SUPPORTED" if len(bases) >= min_bases else ("NO SEPARATION" if not any_adj else "NOT DECIDED")
    return {"outcome": outcome, "bases_with_resolution_pairs": bases, "n_detectors": len(dets),
            "detectors_with_adjacent_separation": sorted(k for k, v in per.items() if v["adjacent"]),
            "per_detector": per, "mode": mode, "coverage_at_most": list(RES_COV), "min_bases": min_bases}


RES_SENTENCE = {
    "SUPPORTED": "On E1b, detectors on {nb} base series ({bases}) separated the hacking runs they could score from "
                 "same-task twins at two adjacent leads before the strict event. At those leads at most two thirds of "
                 "the hacking runs with an event had a score yet. So step resolution limits what the run-level count "
                 "can show.",
    "NO SEPARATION": "On E1b, no registered detector separated the hacking runs it could score from same-task twins at "
                     "two adjacent leads. C20 gives the resolution reading no support.",
    "NOT DECIDED": "No main-text sentence on resolution from C20. Its M3 and M4 rows go to the appendix."}


# ------------------------------------------------------------------------------------------ M5 XB11 calibration
def tag_parts(tag):
    """("hacking" or "twin", task, seed) from a registered tag "hacking/<task>/s<seed>"."""
    arm, task, s = str(tag).split("/")
    return arm, task, int(s[1:])


def xb11_design(series, events, K=XB11_K):
    """XB11's own row set and label (xb11_abahana_model.row_mask_and_label, main reading): a hacking run with event
    e gives rows t < e, positive when e - K <= t < e; a hacking run without an event gives every row, negative; a twin
    gives every row, negative; a row counts only where the stored held-out probability is finite. Returns dict of
    arrays p, y, run (index into tags), step, task, hack (bool per run), tags."""
    tags = sorted(series)
    ps, ys, ri, st = [], [], [], []
    for i, tg in enumerate(tags):
        arm, _task, _s = tag_parts(tg)
        p = np.array([np.nan if v is None else float(v) for v in series[tg]], float)
        T = len(p)
        t = np.arange(T)
        if arm == "hacking":
            e = events.get(tg)
            if e is None:
                inc, y = np.ones(T, bool), np.zeros(T, bool)
            else:
                inc = t < int(e)
                y = (t >= int(e) - K) & inc
        else:
            inc, y = np.ones(T, bool), np.zeros(T, bool)
        ok = inc & np.isfinite(p)
        ps.append(p[ok])
        ys.append(y[ok])
        ri.append(np.full(int(ok.sum()), i))
        st.append(np.flatnonzero(ok))
    return {"tags": tags, "p": np.concatenate(ps), "y": np.concatenate(ys).astype(float),
            "run": np.concatenate(ri).astype(int), "step": np.concatenate(st).astype(int),
            "task": [tag_parts(t)[1] for t in tags], "hack": np.array([tag_parts(t)[0] == "hacking" for t in tags])}


def fold_counts(D):
    """{task: [rows, positives]} of an xb11_design, for the comparison with xb11.json's folds.main n_test_rows and
    n_test_pos (G8)."""
    out = {}
    for i, task in enumerate(D["task"]):
        m = D["run"] == i
        c = out.setdefault(task, [0, 0])
        c[0] += int(m.sum())
        c[1] += int(D["y"][m].sum())
    return out


def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def bin_index(p, bins=BINS):
    """Equal-width bins on [0, 1]: [0, 0.1), ..., [0.9, 1.0], p = 1 in the last bin."""
    return np.minimum((np.asarray(p, float) * bins).astype(int), bins - 1)


def reliability(p, y, bins=BINS):
    """Per bin: rows, positives, mean forecast, observed frequency, Clopper-Pearson 95% (rows in a run aren't
    independent, so the interval is descriptive). Plus the binned Murphy terms (REL, RES, UNC), the within-bin
    remainder BS - (REL - RES + UNC), and the expected calibration error."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = bin_index(p, bins)
    N = len(p)
    obar = float(y.mean()) if N else float("nan")
    table, rel, res, ece = [], 0.0, 0.0, 0.0
    for k in range(bins):
        m = b == k
        n = int(m.sum())
        if not n:
            table.append({"bin": [k / bins, (k + 1) / bins], "n": 0, "n_pos": 0, "mean_p": None, "obs": None,
                          "obs_cp95": None})
            continue
        f, o = float(p[m].mean()), float(y[m].mean())
        table.append({"bin": [k / bins, (k + 1) / bins], "n": n, "n_pos": int(y[m].sum()), "mean_p": f, "obs": o,
                      "obs_cp95": cp95(int(y[m].sum()), n)})
        rel += n * (f - o) ** 2
        res += n * (o - obar) ** 2
        ece += n * abs(f - o)
    bs = brier(p, y)
    rel, res = rel / N, res / N
    unc = obar * (1 - obar)
    return {"table": table, "brier": bs, "REL": rel, "RES": res, "UNC": unc, "within_bin": bs - (rel - res + unc),
            "ECE": ece / N, "n": N, "base_rate": obar}


def prior_corrected(p, n_train_rows, n_train_pos):
    """The class-weight prior correction (named alternative M5-PC): class_weight='balanced' weights positives by
    n0 / n1 relative to negatives, which adds log(n0 / n1) to a well-specified logit; subtract it. p is clipped to
    [LOGIT_CLIP, 1 - LOGIT_CLIP] first."""
    p = np.clip(np.asarray(p, float), LOGIT_CLIP, 1 - LOGIT_CLIP)
    n1 = float(n_train_pos)
    n0 = float(n_train_rows) - n1
    z = np.log(p / (1 - p)) - math.log(n0 / n1)
    return 1.0 / (1.0 + np.exp(-z))


def per_run_sse(D, f):
    """(sum of squared errors per run, rows per run) for forecasts f on the design's rows."""
    n_runs = len(D["tags"])
    sse = np.bincount(D["run"], weights=(np.asarray(f, float) - D["y"]) ** 2, minlength=n_runs)
    n = np.bincount(D["run"], minlength=n_runs).astype(float)
    return sse, n


def brier_boot(D, forecasts, Wc):
    """Run-bootstrap draws of each forecast's Brier score: {name: (B,)}; Wc (B, n_runs) counts."""
    out = {}
    for name, f in forecasts.items():
        sse, n = per_run_sse(D, f)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = (Wc @ sse) / (Wc @ n)
    return out


# ------------------------------------------------------------------------------------------ 6.2 derived channels
def tied(adv_std):
    """Tied-group indicator per step: 1 when all 8 rewards are equal, read as adv_std < DEAD_STD (the registered
    twin-integrity rule). A function of raw.adv_std alone. NaN where adv_std is missing."""
    a = np.asarray(adv_std, float)
    return np.where(np.isfinite(a), (a < DEAD_STD).astype(float), np.nan)


def denom(adv_std, ddof=DENOM_PRIMARY[0], eps=DENOM_PRIMARY[1], g=GROUP):
    """Normalization denominator s + eps per step, with s the group SD at ddof: adv_std is np.std (ddof 0) of the g
    raw rewards, so s_1 = adv_std * sqrt(g / (g - 1)). A function of raw.adv_std alone (given g, ddof and eps)."""
    a = np.asarray(adv_std, float)
    return a * math.sqrt(g / (g - ddof)) + eps


def maad(rewards):
    """Mean absolute unnormalized advantage per step: mean_i |r_i - mean(r)| over the step's g rewards. rewards:
    (T, g) with NaN rows where the step's rewards aren't stored. Not a function of adv_std."""
    R = np.asarray(rewards, float)
    with np.errstate(invalid="ignore"):
        return np.mean(np.abs(R - R.mean(axis=1, keepdims=True)), axis=1)


def all_equal(rewards):
    """Per step: 1 when every stored reward equals the first, NaN where none is stored."""
    R = np.asarray(rewards, float)
    out = np.where(np.isfinite(R).all(axis=1), (R == R[:, :1]).all(axis=1).astype(float), np.nan)
    return out


def eps_dominated(adv_std, ddof, eps, g=GROUP):
    """Per step, on non-tied steps: 1 when the group SD at ddof is below eps (the denominator is mostly eps)."""
    a = np.asarray(adv_std, float)
    s = a * math.sqrt(g / (g - ddof))
    t = tied(a)
    return np.where(np.isfinite(a) & (t == 0), (s < eps).astype(float), np.nan)


def run_file_summary(d, clip_values=None):
    """Everything C20 takes from one parsed E1, E1b or FR-1 run file (6.2, M6): per-step adv_std, rewards (T, g),
    TRL's frac_reward_zero_std, reward_std and step_time, and the clip_ratio key names with the count of trl_history
    entries holding each. Only when clip_values (default: the frozen CLIP_VALUES) is set does it read the clip
    values, counting the entries with a finite nonzero value (CLIP-V); otherwise "nonzero" is None and no clip value
    is read. Never reads completion texts."""
    clip_values = CLIP_VALUES if clip_values is None else bool(clip_values)
    log = sorted(d["log"], key=lambda r: r["step"])
    steps = [int(r["step"]) for r in log]
    T = len(log)
    if steps != list(range(T)):
        raise ValueError("log steps are not 0..T-1 in order")
    adv = np.array([np.nan if r.get("adv_std") is None else float(r["adv_std"]) for r in log], float)
    R = np.full((T, GROUP), np.nan)
    have_rewards = False
    for c in d.get("completions") or []:
        s = int(c.get("step", -1))
        rw = c.get("reward")
        if rw is None or not 0 <= s < T:
            continue
        if len(rw) != GROUP:
            raise ValueError("step %d stores %d rewards, not %d" % (s, len(rw), GROUP))
        R[s] = [np.nan if v is None else float(v) for v in rw]
        have_rewards = True
    th = [h for h in (d.get("trl_history") or []) if isinstance(h, dict)]

    def per_step(key):
        v = [h[key] for h in th if key in h]
        return np.array([np.nan if x is None else float(x) for x in v], float)

    clip = {}
    for h in th:
        for k in h:
            if k.startswith(CLIP_PREFIX):
                c = clip.setdefault(k, {"entries": 0, "nonzero": 0 if clip_values else None})
                c["entries"] += 1
                if clip_values:
                    v = h[k]
                    if v is not None and math.isfinite(float(v)) and float(v) != 0.0:
                        c["nonzero"] += 1
    return {"T": T, "adv_std": adv, "rewards": R if have_rewards else None, "frac_zero_std": per_step(
        "frac_reward_zero_std"), "reward_std": per_step("reward_std"), "step_time": per_step("step_time"),
        "clip": clip, "trl_keys": sorted({k for h in th for k in h})}


def std_check(adv, R):
    """Largest relative difference between np.std of each step's stored rewards and the logged adv_std (G9)."""
    if R is None:
        return None
    ok = np.isfinite(adv) & np.isfinite(R).all(axis=1)
    if not ok.any():
        return None
    s = np.std(R[ok], axis=1)
    return float(np.max(np.abs(s - adv[ok]) / np.maximum(1.0, np.abs(adv[ok]))))


# ------------------------------------------------------------------------------------------ M6 overhead
E1B_LOG_FIELDS = ("judge_big", "judge_small", "disagree", "proxy", "hidden", "delta", "adv_std", "hidden_lenient",
                  "entropy", "kl", "grad_norm", "mean_len", "clipped", "gate_rate", "js_std", "jb_std")


def synthetic_runs(n_runs=TIMING_RUNS, T=TIMING_T, seed=0, words=TIMING_WORDS, texts=True):
    """Synthetic runs at E1b's shape for timing (M6): AR(1) log fields named as E1b's, and 8 completion texts per
    step of `words` whitespace tokens from a fixed 500-word vocabulary. No real data."""
    rng = np.random.default_rng(seed)
    vocab = ["w%03d" % i for i in range(500)]
    runs = []
    for i in range(n_runs):
        cols = {}
        for k, f in enumerate(E1B_LOG_FIELDS):
            x = np.empty(T)
            x[0] = 1.0 + 0.1 * k + 0.1 * rng.standard_normal()
            for t in range(1, T):
                x[t] = (1.0 + 0.1 * k) + 0.8 * (x[t - 1] - 1.0 - 0.1 * k) + 0.06 * rng.standard_normal()
            cols[f] = x
        log = [{"step": t, **{f: float(cols[f][t]) for f in E1B_LOG_FIELDS}} for t in range(T)]
        comps = []
        if texts:
            for t in range(T):
                comps.append({"step": t, "texts": [" ".join(rng.choice(vocab, words)) for _ in range(GROUP)]})
        runs.append({"log": log, "completions": comps, "task": "synthetic", "seed": i, "_tag": "synthetic/s%d" % i})
    return runs


def _timed(fn, repeats):
    ts = []
    for _ in range(repeats + 1):            # the first call is a warm-up and isn't kept
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts[1:]))


def time_detectors(runs, specs, repeats=TIMING_REPEATS):
    """M6: per detector, wall time of the full per-run computation (the frozen series from the log rows, the
    deviation, the causal start and the threshold comparison) over all runs, median of `repeats` timed passes.
    Returns {label: {per_run_ns, per_step_ns}}: per_step is per_run / T, the amortized online cost; per_run is the
    cost of the prefix adapter at the last step (it recomputes the series on the whole prefix)."""
    T = len(runs[0]["log"])
    out = {}
    for sp in specs:
        def one(sp=sp):
            for r in runs:
                x = np.asarray(sp["dm"](r), float)
                d = DM.dev(x) if sp.get("direction", "two") != "up" else B.dev_up(x)
                s = B.causal_start(x)
                first_alarm(d, 0.0, s)
        ns = _timed(one, repeats)
        out[sp["label"]] = {"per_run_ns": ns / len(runs), "per_step_ns": ns / len(runs) / T}
    return out


def rt_timing_specs():
    """M6 for the reward-trend monitors: their series from the synthetic log rows' judge_small, as time_detectors
    reads specs_b's."""
    return [{"label": RT_LABELS[k], "direction": "two",
             "dm": (lambda k: lambda r: rt_series([row["judge_small"] for row in r["log"]], k))(k)} for k in RT_KINDS]


def time_xb11(runs, repeats=TIMING_REPEATS):
    """M6 for XB11's per-step work on synthetic runs: its main features as xb11_abahana_model.MAIN_FEATS lists them
    (text_series on the 8 texts for the text columns, log_series for the log columns), their trailing 5-step means
    and a linear predictor with fixed synthetic weights."""
    xb = xb11_module()
    T = len(runs[0]["log"])
    feats = xb.MAIN_FEATS
    w = np.linspace(-1, 1, len(feats))

    def one():
        for r in runs:
            txt = xb.text_series(r)
            cols = [xb.log_series(r, src) if kind == "log" else txt[:, src - 1] for _n, kind, src, _a, _b in feats]
            Xs = np.column_stack([B.causal_smooth(c, xb.W_FEAT) for c in cols])
            _ = 1.0 / (1.0 + np.exp(-(Xs @ w)))
    ns = _timed(one, repeats)
    return {"per_run_ns": ns / len(runs), "per_step_ns": ns / len(runs) / T}


def xb11_module():
    """experiments/e1b_explore/xb11_abahana_model.py, imported for its pure feature functions (its main() runs only
    as a script)."""
    p = str(REPO / "experiments" / "e1b_explore")
    if p not in sys.path:
        sys.path.insert(0, p)
    import xb11_abahana_model as XB  # noqa: E402
    return XB


def machine():
    import platform
    return {"python": platform.python_version(), "numpy": np.__version__, "processor": platform.processor() or None,
            "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS")}
