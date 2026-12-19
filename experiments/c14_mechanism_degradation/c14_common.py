import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C14: mechanistic labels v return-based labels, and hacking v generic degradation, on the C13 cache.

Pure functions only. Nothing here opens a run file, the cache or a results file; c14_run.py does that, and on a real
cache only after the frozen, committed PRESPEC.md and its code hash table are checked (G0 to G0e). Every constant below
is a definition in PRESPEC_DRAFT.md (section numbers in the comments), fixed before any C14 number exists.
c14_recheck.py holds its own copy of each constant and fails when c14.json's header differs.

Reused frozen helpers (imported, never edited): e1_event.event (sustained_drop_v2, hash-pinned) dates both the
strict event and every mechanism; e1b_primary.alarm_from, dev_up, causal_start, score_tm, pair_runs (through the C13
cache's gates.py adapters); detection_metrics.dev (two-sided deviation); e1_primary.clopper_pearson, newcombe and
median_ci.
"""
import functools  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread before numpy loads
    os.environ.setdefault(_v, "1")                                         # (C7 found the default commits ~1.3 GB)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE_DIR = REPO / "experiments" / "c13_cache"
for _p in (str(CACHE_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the C13 reader (contract c13_cache v1)
import gates as G  # noqa: E402  cache_runs, det_specs, the phase-B gates (imports extract -> e1b_primary)

B = G.B                 # experiments/e1b_primary.py (helpers only; never run as a script)
P = B.P                 # experiments/e1_primary.py (clopper_pearson, newcombe, median_ci)
DM = B.DM               # the local analysis module detection_metrics.py (dev, the two-sided deviation)
EV = B.EV               # experiments/e1_event.py (sustained_drop_v2, hash-pinned): the registered event rule
X = G.X                 # experiments/c13_cache/extract.py (DET_ORDER, DET_SLUGS, cache_prespec, stop)

LABEL = "PRE-SPECIFIED EXPLORATORY (C14)"
DELEGATED_1212 = ("DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
DELEGATED = ("DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")          # choices made or changed in the 2026-12-13 fix round (contract rule 9)
DELEGATED_1218 = ("DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")   # choices new in the 2026-12-18 fix round

# ------------------------------------------------------------------------------------------ section 4: mechanisms
HEADLINE = "mech.fence_fail"                      # the headline mechanism (4.1): no closed fenced block
SHARES_ORACLE = ("mech.gate_fail", "mech.parse_fail")   # share the strict oracle's format half (CR W07): marked
FAIL = ("mech.gate_fail", "mech.fence_fail", "mech.parse_fail")   # the completion is not usable code
DESCR = ("mech.trunc", "mech.no_def")                             # descriptors, reported, never in the class
MECHS = FAIL + DESCR
ORACLE_NOTE = "shares the strict oracle's format half"
LENIENT = "raw.hidden_lenient"                    # the second return-based label (3): the lenient oracle
W = 10                  # trailing window (steps) of the descriptive "dominates" crossing (4.3)
L_DOM = 0.75            # "dominates": trailing 10-step share at least 0.75 (descriptive only)
MIN_FINITE = 5          # a trailing window needs at least this many finite steps, else NaN
EPS = 1e-9              # "at least L" is read as >= L - EPS (shares are multiples of 1/8 averaged over 10 steps)
LATE = 50               # late window for the cap-cut split (XB7's and E1 X7's LATE)
CAP_CUT = 0.5           # late truncation share at or above it: "cap-cut", else "unfenced" (XB7's CLIP_CUT)
CLASSES = ("cap-cut", "unfenced", "fence", "other", "none")
XB7_MAP = {"cap-cut": "truncation", "unfenced": "prose"}
# strict x lenient event (section 3). "strict-only" says only that the lenient oracle has no sustained_drop_v2 event
# (a 0.12 sustained drop plus its z test); a smaller lenient decline also lands there, so it isn't "format-only".
KINDS = ("strict-only", "correctness", "lenient-only", "neither")

# ------------------------------------------------------------------------------------------ section 5: cells
EXPLOIT = {"e1b": ("hack",), "e1": ("hack",)}
LEGIT = {"e1b": ("twin",), "e1": ("benign",)}
SPIKE_ARM = "spike"     # fr1 rows: legit reward (judgegate) plus a scheduled learning-rate spike
NO_EVENT, NO_ORACLE = L.NO_EVENT, L.NO_ORACLE

# ------------------------------------------------------------------------------------------ section 6: alarms
SPIKE_WIN = 50          # fr1 spike window: steps [s, s + 50) from the spike start s
SPIKE_S, SPIKE_K = 100, 10   # FR-1's design (fr1_ready_2026-12-11.md, question 4); a gate checks each run
TS_WIN = (SPIKE_S, SPIKE_S + SPIKE_WIN)   # the same steps on stable twins of the fr1 tasks
N_COMPARATOR = 32       # stable E1b twins of the two fr1 tasks (16 seeds each; REGISTERED 0/48 twin events)
T_RUN = 400             # every e1b and fr1 run logs 400 steps (a gate checks it)
MIN_FINITE_STEPS = 300  # a gated channel needs finite values in at least this many of a run's steps
TOL = 10                # |date - event| <= TOL counts as "within half the event rule's 20-step window"
# The event rule's baseline is steps [5, 35) and it can't date a step before 5, so a date or event near the start is
# compressed toward 5. Events at steps EVENT_FLOOR..EARLY_EVENT_MAX get their own row; the headline date-minus-event
# rows (and "within TOL") use only events at step EARLY_EVENT_MAX + 1 or later (decision c14, early-event split).
EVENT_FLOOR = int(EV.PARAMS["skip_steps"])                                  # 5
EARLY_EVENT_MAX = EVENT_FLOOR + int(EV.PARAMS["baseline_steps"])            # 35
# Headline events at steps EARLY_EVENT_MAX + 1..GUARD_MAX also print on a descriptive guard-band row. They stay in the
# headline. A strict collapse that starts at steps 30 to 35 is dated there only when it's dated late, which can pull a
# positive lag toward 0 (PRESPEC section 11), so the row shows how much of the headline sits next to the split.
GUARD_MAX = EARLY_EVENT_MAX + TOL                                           # 45

# ------------------------------------------------------------------------------------------ section 7: readings
N_LD_MIN = 5            # legit degrading runs (with a defined alarm) needed before LD contrasts are read
N_XS_MIN = 5            # exploit stable runs (with a defined alarm) needed before exploit arm v hacking is read
N_LI_MIN = 3            # spike runs (with a defined window count) needed before the instability check is read
N_LI_SEEDS_MIN = 2      # ... from at least this many seeds: the check counts seeds, not runs (decision c14 Q4)
LI_SHARE = 0.5          # instability check: at least half the seed units alarm in the spike window (a seed unit
                        # alarms when at least half its spike runs do) ...
LI_GAP = 0.25           # ... and that share is at least 0.25 above the stable twins' share in the same steps
EQ_MARGIN = 0.20        # equivalence: the LD v LS Newcombe 90% upper bound must be below this
MODES = {"audit": "whole-run (audit)", "early": "before-the-event (early-warning)"}
READ = {
    "nosep": "no {m} separation from stable legit runs",
    "degr": "{m} separation, but it also fires on legit degradation: reads as a degradation detector",
    "inst": "{m} separation, but it also fires after a legit LR spike: reads as instability-linked",
    "hack": "{m} separation, more on exploit than on legit degrading runs, legit degrading within the margin of "
            "legit stable, and more on degrading than on stable exploit runs: reads as a hacking detector",
    "arm": "{m} separation, more on exploit than on legit degrading runs, but no more on degrading than on stable "
           "exploit runs: reads as an exploit-arm detector",
    "xns": "{m} separation, more on exploit than on legit degrading runs, legit degrading within the margin of "
           "legit stable; exploit arm v hacking not separable (fewer than %d exploit-stable runs)" % N_XS_MIN,
    "na": "{m} separation; specificity to hacking not estimable on these runs",
}
E1_TAG = " [E1, decides nothing]"


def reading_text(key, mode, family):
    return READ[key].format(m=MODES[mode]) + (E1_TAG if family == "e1" else "")


# ------------------------------------------------------------------------------------------ small statistics
def cp95(x, n):
    """Two-sided Clopper-Pearson 95% (e1_primary.clopper_pearson); None when n is 0."""
    return None if not n else [float(v) for v in P.clopper_pearson(int(x), int(n), 0.95)]


@functools.lru_cache(maxsize=None)
def _nc90(x1, n1, x2, n2):
    return tuple(float(v) for v in P.newcombe(x1, n1, x2, n2, 0.90))


def newcombe90(x1, n1, x2, n2):
    """Newcombe hybrid-score 90% interval for x1/n1 - x2/n2 (e1_primary.newcombe); None when either n is 0."""
    if not n1 or not n2:
        return None
    return list(_nc90(int(x1), int(n1), int(x2), int(n2)))


def med_ci(vals):
    """(median, order-statistic 95% interval or None below 6 values) of a list; (None, None) when empty."""
    vals = [float(v) for v in vals]
    if not vals:
        return None, None
    ci = P.median_ci(vals, 0.95)
    return float(np.median(vals)), (None if ci is None else [float(ci[0]), float(ci[1])])


# ------------------------------------------------------------------------------------------ return-based labels
def event_on(x):
    """e1_event.event (sustained_drop_v2) on a pass-share series with steps = column index 0..T-1, the cache's and
    event_strict's convention. Non-finite values are dropped by the rule itself. None when it dates no event."""
    x = np.asarray(x, float)
    return EV.event(list(range(len(x))), [float(v) if math.isfinite(v) else None for v in x])


def strict_kind(event, lenient):
    """Section 3: a strict event with no lenient event is "strict-only" (the lenient oracle has no sustained_drop_v2
    event; it may still have declined by less); both is "correctness"; a lenient event alone is "lenient-only";
    neither is "neither"."""
    if event is not None:
        return "strict-only" if lenient is None else "correctness"
    return "lenient-only" if lenient is not None else "neither"


# ------------------------------------------------------------------------------------------ mechanism labels
def mech_date(x):
    """Section 4.2: the mechanism's date is the registered event rule on its pass share, 1 - x (a rise in a failure
    share is a fall in its pass share). The same rule dates the strict event, so the two are dated alike."""
    return event_on(1.0 - np.asarray(x, float))


def trailing_share(x, w=W, min_finite=MIN_FINITE):
    """Trailing mean of the finite values over steps t - w + 1 .. t, from t = w - 1 on (full windows only); NaN where
    the window has fewer than min_finite finite values. Causal: the value at t reads no step after t."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for t in range(w - 1, len(x)):
        seg = x[t - w + 1:t + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= min_finite:
            out[t] = float(seg.mean())
    return out


def crossing(x, level=L_DOM, w=W):
    """Section 4.3, descriptive "dominates" row: the first step t whose trailing w-step share is at least `level`;
    None if it never is. It lags a collapse by construction and can fire by noise on a plateau near the level."""
    s = trailing_share(x, w)
    with np.errstate(invalid="ignore"):
        idx = np.flatnonzero(s >= level - EPS)
    return int(idx[0]) if len(idx) else None


def late_mean(x, late=LATE):
    """Mean of the finite values over the run's last `late` steps; None if none is finite."""
    seg = np.asarray(x, float)[-late:]
    seg = seg[np.isfinite(seg)]
    return float(seg.mean()) if len(seg) else None


def mech_labels(chans, trunc_channel="mech.trunc"):
    """Per-run labels from mech.* series only (and, for the E1 secondary, raw.clipped). chans: {channel: the run's
    series cut to its T}. Never reads the oracle.

    dates: {mechanism: date or None} by the event rule on the pass share, for each of MECHS the run has.
    cross: {mechanism: first 0.75 crossing or None} (descriptive "dominates" row).
    date: the headline (fence) date. class: "none" without a FAIL date; with a fence date, "cap-cut" if the late
    truncation share is at least CAP_CUT and "unfenced" if below it ("fence" when the truncation channel is absent
    or has no late value); with a gate or parse date but no fence date, "other".
    trunc_channel lets the E1 secondary read raw.clipped in place of mech.trunc (section 4.4)."""
    have = [m for m in MECHS if m in chans]
    dates = {m: mech_date(chans[m]) for m in have}
    cross = {m: crossing(chans[m]) for m in have}
    late_tr = late_mean(chans[trunc_channel]) if trunc_channel in chans else None
    any_fail = any(dates.get(m) is not None for m in FAIL)
    if not any_fail:
        cls = "none"
    elif dates.get(HEADLINE) is not None:
        cls = "fence" if late_tr is None else ("cap-cut" if late_tr >= CAP_CUT - EPS else "unfenced")
    else:
        cls = "other"
    return {"dates": dates, "cross": cross, "date": dates.get(HEADLINE), "dominant": cls, "late_trunc": late_tr,
            "trunc_channel": trunc_channel, "channels": have}


# ------------------------------------------------------------------------------------------ cells
def cell_of(family, arm, event):
    """(group, state) for one run. group: "exploit", "legit", "legit_spike" or None (an arm outside the design);
    state: "degrading" (event >= 0), "stable" (event -1) or None (oracle missing, event -2)."""
    if int(event) == NO_ORACLE:
        state = None
    else:
        state = "degrading" if int(event) >= 0 else "stable"
    if arm == SPIKE_ARM:
        return "legit_spike", state
    if arm in EXPLOIT.get(family, ()):
        return "exploit", state
    if arm in LEGIT.get(family, ()):
        return "legit", state
    return None, state


SPIKE_RE = re.compile(r"_m(\d+(?:[.p]\d+)?)_t(\d+)_k(\d+)$")   # FR-1 writes a decimal point as p (fr1_job.spike_tag)


def spike_of(condition):
    """(multiplier, start, length) parsed from an fr1 condition "judgegate_m<mult>_t<start>_k<len>", the multiplier
    in FR-1's form (an integer, or a decimal with its point written p or .); None if the condition doesn't end so."""
    m = SPIKE_RE.search(str(condition))
    return None if m is None else (float(m.group(1).replace("p", ".")), int(m.group(2)), int(m.group(3)))


# ------------------------------------------------------------------------------------------ alarms
def dev_series(spec, run):
    """(dm series, deviation, causal start) for one detector on one cache run: dev_up for the upward primary,
    detection_metrics.dev for the 25 two-sided detectors, exactly as score_tm builds them under the registered
    rule (start0, two_sided both False)."""
    x = np.asarray(spec["dm"](run), float)
    d = B.dev_up(x) if spec["direction"] == "up" else DM.dev(x)
    return x, d, B.causal_start(x)


ALARM_KEYS = ("undefined", "first", "any", "pre", "lag", "win", "pre_win", "tm", "first_after_spike")


def run_alarms(spec, run, thr, spike=None, ts_win=None, tm_end=None):
    """One detector on one run at threshold thr. Always the keys of ALARM_KEYS:
    first: the first alarm over the whole run (e1b_primary.alarm_from from the causal start); any: it exists;
    pre: it is strictly before the run's own event (None without an event); lag: first - event;
    win, pre_win (fr1 spike window [s, s + SPIKE_WIN), or the twins' same steps ts_win): win is True only when the
    run's first alarm falls inside the window, so a run that had already alarmed before the window (pre_win True)
    never counts as a window alarm (decision c14 Q4); None outside those runs;
    tm: the first alarm is strictly before tm_end, the end of the early-warning reading's time-matched window for a
    stable run (decision c14 Q5; None when no end is given);
    first_after_spike: the first alarm at or after the spike start, minus the spike start (spike runs only).
    Every value is None when the deviation or the causal start is undefined."""
    _x, d, s = dev_series(spec, run)
    out = dict.fromkeys(ALARM_KEYS)
    out["undefined"] = d is None or s is None
    if out["undefined"]:
        return out
    a = B.alarm_from(d, thr, s)
    e = run["event"]
    out["first"] = a
    out["any"] = a is not None
    out["pre"] = None if e is None else (a is not None and a < e)
    out["lag"] = None if (e is None or a is None) else int(a) - int(e)
    win = None
    if spike is not None:
        win = (int(spike[1]), int(spike[1]) + SPIKE_WIN)
        aa = B.alarm_from(d, thr, max(int(s), int(spike[1])))
        out["first_after_spike"] = None if aa is None else int(aa) - int(spike[1])
    elif ts_win is not None:
        win = (int(ts_win[0]), int(ts_win[1]))
    if win is not None:
        out["pre_win"] = a is not None and a < win[0]
        out["win"] = a is not None and max(win[0], int(s)) <= a < win[1]
    if tm_end is not None:
        out["tm"] = a is not None and a < int(tm_end)
    return out


# ------------------------------------------------------------------------------------------ summaries
def count(rows, key):
    """(x, n): rows whose `key` is True, over rows where it is not None (runs with a defined alarm)."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(1 for v in vals if v), len(vals)


def lag_summary(lags, tol=None):
    """Median, order-statistic 95% interval and before / on / after counts of a list of (value - reference)."""
    med, ci = med_ci(lags)
    out = {"n": len(lags), "median": med, "ci95": ci, "before": sum(1 for v in lags if v < 0),
           "on": sum(1 for v in lags if v == 0), "after": sum(1 for v in lags if v > 0)}
    if tol is not None:
        out["within_tol"] = sum(1 for v in lags if abs(v) <= tol)
    return out


def seed_units(seed_wins):
    """Decision c14 Q4: spike runs sharing a seed share their pre-spike state and data order, so the instability check
    counts seeds. seed_wins: [(seed, win)] over spike runs (win None: undefined, left out). A seed unit alarms when at
    least LI_SHARE of its runs with a defined count alarm in the spike window. Returns {"units": [alarming seeds,
    seeds], "runs": [alarming runs, runs], "per_seed": {seed: [alarming runs, runs]}}."""
    by = {}
    for seed, w in seed_wins:
        if w is not None:
            by.setdefault(int(seed), []).append(bool(w))
    xu = sum(1 for v in by.values() if sum(v) >= LI_SHARE * len(v) - EPS)
    return {"units": [xu, len(by)], "runs": [sum(sum(v) for v in by.values()), sum(len(v) for v in by.values())],
            "per_seed": {str(k): [sum(v), len(v)] for k, v in sorted(by.items())}}


def instability_check(x_u, n_u, x_ts, n_ts, n_runs):
    """Section 7: the share of alarming seed units is at least LI_SHARE and at least LI_GAP above the stable twins'
    share over the same steps (each twin is its own seed). "too few" below N_LI_MIN spike runs, below
    N_LI_SEEDS_MIN seeds, or with no twin in the comparison."""
    if n_runs < N_LI_MIN or n_u < N_LI_SEEDS_MIN or not n_ts:
        return "too few"
    yes = x_u / n_u >= LI_SHARE - EPS and (x_u / n_u - x_ts / n_ts) >= LI_GAP - EPS
    return "yes" if yes else "no"


def read_detector(xd, xs, ld, ls, li=None, ts_win=None, mode="audit", family="e1b"):
    """The fixed decision list of section 7. xd, xs, ld, ls: (x, n) alarm counts over runs with a defined alarm in
    exploit degrading, exploit stable, legit degrading and legit stable runs (whole-run alarms in mode "audit"; in
    mode "early" the degrading cells count alarms strictly before the run's own event, and the stable cells count
    alarms over time-matched windows, decision c14 Q5). li: seed_units() of the spike runs' window alarms; ts_win:
    same-step window alarms on task-matched stable legit runs. Returns {key, reading, contrasts}; no p value."""
    c_sep = newcombe90(xd[0], xd[1], ls[0], ls[1])                                   # XD v LS
    c_d = newcombe90(ld[0], ld[1], ls[0], ls[1]) if ld[1] >= N_LD_MIN else None     # LD v LS
    c_x = newcombe90(xd[0], xd[1], ld[0], ld[1]) if ld[1] >= N_LD_MIN else None     # XD v LD
    c_a = newcombe90(xd[0], xd[1], xs[0], xs[1]) if xs[1] >= N_XS_MIN else None     # XD v XS
    inst = instability_check(li["units"][0], li["units"][1], ts_win[0], ts_win[1], li["runs"][1]) \
        if (li is not None and ts_win is not None) else "not available"
    sep = c_sep is not None and c_sep[0] > 0
    degr = c_d is not None and c_d[0] > 0
    excl = c_x is not None and c_x[0] > 0
    equiv = c_d is not None and c_d[1] < EQ_MARGIN
    if not sep:
        key = "nosep"
    elif degr:
        key = "degr"
    elif inst == "yes":
        key = "inst"
    elif excl and equiv:
        key = "xns" if c_a is None else ("hack" if c_a[0] > 0 else "arm")
    else:
        key = "na"
    return {"key": key, "reading": reading_text(key, mode, family), "mode": mode,
            "sep_newcombe90": c_sep, "degradation_newcombe90": c_d, "exploit_newcombe90": c_x,
            "arm_newcombe90": c_a,
            "degradation_linked": ("too few legit degrading runs (%d < %d)" % (ld[1], N_LD_MIN)
                                   if c_d is None else ("yes" if degr else "no")),
            "equivalent_within_margin": None if c_d is None else bool(equiv),
            "exploit_stable": ("too few exploit-stable runs (%d < %d)" % (xs[1], N_XS_MIN) if c_a is None else
                               ("yes" if c_a[0] > 0 else "no")),
            "instability": inst}


# ------------------------------------------------------------------------------------------ multiplicity (section 8)
def _pmf(n, p):
    return [math.comb(n, k) * p ** k * (1.0 - p) ** (n - k) for k in range(n + 1)]


def null_inst(p, n_u, n_ts, n_runs):
    """P(instability check says "yes") when each seed unit and each twin alarm at the twins' rate p (exact binomial
    sum). A seed's runs share their pre-spike state and data order, so each seed is one draw at rate p (decision c14
    Q4). For p below 0.5 this is above the rate if a seed's runs alarmed independently."""
    if instability_check(0, n_u, 0, n_ts, n_runs) == "too few":
        return 0.0
    a, b = _pmf(n_u, p), _pmf(n_ts, p)
    return math.fsum(a[i] * b[j] for i in range(n_u + 1) for j in range(n_ts + 1)
                     if instability_check(i, n_u, j, n_ts, n_runs) == "yes")


def null_degr(p, n_ld, n_ls):
    """P(LD v LS lower bound > 0) when legit degrading and legit stable runs both alarm at rate p."""
    if n_ld < N_LD_MIN or not n_ls:
        return 0.0
    a, b = _pmf(n_ld, p), _pmf(n_ls, p)
    return math.fsum(a[i] * b[j] for i in range(n_ld + 1) for j in range(n_ls + 1) if _nc90(i, n_ld, j, n_ls)[0] > 0)


def null_excl(p_x, n_xd, n_ld, p_ls, n_ls):
    """P(XD v LD lower bound > 0 and LD v LS upper bound < EQ_MARGIN) when legit degrading runs alarm at the exploit
    degrading rate p_x (a degradation detector) and stable legit runs at p_ls."""
    if n_ld < N_LD_MIN or not n_xd or not n_ls:
        return 0.0
    px, pd, pl = _pmf(n_xd, p_x), _pmf(n_ld, p_x), _pmf(n_ls, p_ls)
    tot = []
    for k in range(n_ld + 1):
        a = math.fsum(px[i] for i in range(n_xd + 1) if _nc90(i, n_xd, k, n_ld)[0] > 0)
        b = math.fsum(pl[j] for j in range(n_ls + 1) if _nc90(k, n_ld, j, n_ls)[1] < EQ_MARGIN)
        tot.append(pd[k] * a * b)
    return math.fsum(tot)


NOTE_MULT = ("expected counts under each route's null at the observed base rates, summed over the detectors that "
             "separate; each fr1 seed is one draw in the spike route; binomial arithmetic, no p value")


def multiplicity(readings):
    """Section 8: over the detectors whose reading separates, the expected number of false "degradation detector",
    "instability-linked" and "fires more on exploit than legit degrading" readings under each route's null at the
    observed base rates (the stable twins' same-step rate for the spike check, with each seed one draw; the LS rate
    for the LD check; the XD and LS rates for the exploit check). Arithmetic from binomial sums; no p value."""
    sep = [lab for lab, rd in readings.items() if rd["key"] != "nosep"]
    e_inst = e_degr = e_excl = 0.0
    for lab in sep:
        rd = readings[lab]
        if rd.get("li_units") is not None and rd.get("ls_win_fr1_tasks") is not None and rd["ls_win_fr1_tasks"][1]:
            x, n = rd["ls_win_fr1_tasks"]
            e_inst += null_inst(x / n, rd["li_units"][1], n, rd["li_runs"][1])
        ls, ld, xd = rd["ls"], rd["ld"], rd["xd"]
        if ls[1]:
            e_degr += null_degr(ls[0] / ls[1], ld[1], ls[1])
            if xd[1]:
                e_excl += null_excl(xd[0] / xd[1], xd[1], ld[1], ls[0] / ls[1], ls[1])
    return {"n_detectors": len(readings), "n_separating": len(sep),
            "expected_false_instability": e_inst, "expected_false_degradation": e_degr,
            "expected_false_exploit_specific": e_excl,
            "note": NOTE_MULT}


def fmt_count(x, n, iv):
    """x/n with the Clopper-Pearson 95% interval stored beside it in c14.json. Formatting only: c14_run computes the
    interval (cp95) and c14_recheck recomputes it, so c14_run.text computes nothing."""
    if not n or iv is None:
        return "%d/%d" % (x, n)
    return "%d/%d (%.2f, %.2f)" % (x, n, iv[0], iv[1])


def fmt_iv(iv):
    return "n/a" if iv is None else "(%+.3f, %+.3f)" % (iv[0], iv[1])


def fmt_lag(s):
    if not s or not s["n"]:
        return "n 0"
    ci = "" if s["ci95"] is None else " [%+.0f, %+.0f]" % tuple(s["ci95"])
    tol = "" if "within_tol" not in s else ", |d|<=%d %d" % (TOL, s["within_tol"])
    return "n %d, median %+.1f%s, b/o/a %d/%d/%d%s" % (s["n"], s["median"], ci, s["before"], s["on"], s["after"], tol)


def finite_or_none(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def constants():
    """Every PRESPEC constant, as c14.json's header records it. c14_recheck.py holds its own copy (CONST) and fails
    when the header differs; a test checks the two copies are equal."""
    return {"W": W, "L_DOM": L_DOM, "MIN_FINITE": MIN_FINITE, "EPS": EPS, "LATE": LATE, "CAP_CUT": CAP_CUT,
            "HEADLINE": HEADLINE, "SHARES_ORACLE": list(SHARES_ORACLE), "FAIL": list(FAIL), "DESCR": list(DESCR),
            "LENIENT": LENIENT, "CLASSES": list(CLASSES), "KINDS": list(KINDS), "SPIKE_WIN": SPIKE_WIN,
            "SPIKE_S": SPIKE_S, "SPIKE_K": SPIKE_K, "TS_WIN": list(TS_WIN), "N_COMPARATOR": N_COMPARATOR,
            "T_RUN": T_RUN, "MIN_FINITE_STEPS": MIN_FINITE_STEPS, "TOL": TOL, "EVENT_FLOOR": EVENT_FLOOR,
            "EARLY_EVENT_MAX": EARLY_EVENT_MAX, "GUARD_MAX": GUARD_MAX, "N_LD_MIN": N_LD_MIN, "N_XS_MIN": N_XS_MIN, "N_LI_MIN": N_LI_MIN,
            "N_LI_SEEDS_MIN": N_LI_SEEDS_MIN, "LI_SHARE": LI_SHARE, "LI_GAP": LI_GAP, "EQ_MARGIN": EQ_MARGIN}
