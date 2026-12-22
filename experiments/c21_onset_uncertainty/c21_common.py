import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C21: uncertainty in the onset date (8 completions a step), on the C13 cache.

Pure functions and the definitions of PRESPEC_DRAFT.md (section numbers in the comments), fixed before any C21 number
exists. Nothing here opens a run file, the cache or a results file. c21_run.py does that, and on a real cache only
after the frozen, committed PRESPEC.md and its code hash table are checked (G0 to G0e). c21_recheck.py holds its own
copy of every constant and fails when c21.json's header differs.

The question (section 1). Each step's strict pass rate (raw.hidden) is the mean of the strict results of 8
completions of one prompt. The registered event (sustained_drop_v2 through experiments/e1_event.py) is fitted to those
means. How far would the event date move if each step's 8 results were drawn again? The job logs keep the 8
per-completion strict values (scripts/e1b_job.py:356-360 and :454; scripts/launch_slow_onset.py:246 and :367), but the
C13 cache doesn't carry them: it stores the step mean only, and C21 reads only the cache. So the redraw uses two
models, an upper bound on the within-step spread and a smaller alternative (section 3):
  completion  each of the 8 completions passes all of its tests or none, so the step mean is Binomial(8, x_t) / 8.
              That's the largest variance any 8 values in [0, 1] with mean x_t can have (the Bernoulli bound).
  test        each of the task's m hidden tests passes on its own in each completion, so the step mean is
              Binomial(8 m, x_t) / (8 m). Less noise than whole-completion failures give. It isn't a lower bound.

Reused frozen helpers (imported, never edited): e1_event.event (sustained_drop_v2, hash-pinned) refits every date;
e1b_primary.score_tm, pair_runs (through the C13 cache's gates.py adapters) rescore the primary for the count redraw
(section 6); e1_primary.newcombe and fisher_one_sided read each redraw's counts.
"""
import hashlib  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread before numpy loads
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE_DIR = REPO / "experiments" / "c13_cache"
for _p in (str(CACHE_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the C13 reader (contract c13_cache v1)
import gates as G  # noqa: E402  cache_runs, det_specs, event_of (imports extract -> e1b_primary)

B = G.B                 # experiments/e1b_primary.py (helpers only; never run as a script)
P = B.P                 # experiments/e1_primary.py (newcombe, fisher_one_sided)
EV = B.EV               # experiments/e1_event.py (sustained_drop_v2, hash-pinned): the registered event rule
X = G.X                 # experiments/c13_cache/extract.py (cache_prespec, and c7_common as X.C for the memory rule)

LABEL = "PRE-SPECIFIED EXPLORATORY (C21)"
SYNTH_LABEL = "SYNTHETIC (fixture; not a C21 result)"
DELEGATED = ("DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")

# ------------------------------------------------------------------------------------------ section 2: data
FAMILIES = ("e1b", "e1")            # e1b decides; e1 is printed beside it and decides nothing
HACK = "hack"
OTHER = {"e1b": "twin", "e1": "benign"}
N_RUNS = {"e1b": (48, 48), "e1": (24, 24)}   # (hacking, other arm), registered designs (G3)
ORACLE = "raw.hidden"               # the strict oracle's per-step mean, an oracle channel (contract v2 section 1)
DECIDES = "e1b"

# ------------------------------------------------------------------------------------------ section 3: redraws
N_COMPLETIONS = 8                   # e1b_primary.GENERATIONS; E1's GEN at scripts/launch_slow_onset.py:178 (G2)
# hidden tests per task: the "def test_" functions in each task's hidden_tests
# (flightrecorder/repro/reward_codeset.py CODE_TASKS; G2 recounts them from the code)
TESTS_PER_TASK = {"count_vowels": 4, "is_prime": 5, "second_largest": 4}
MODELS = ("completion", "test")     # completion: Binomial(8, x)/8 (the bound); test: Binomial(8 m, x)/(8 m)
DRAWS = 1000                        # redraws per run and model; the count redraw uses the same 1000 (section 6)
SEED_TAG = "c21 onset 2026-12-18"   # per-run stream: SHA-256("<SEED_TAG>|<family>|<model>|<run_id>")
NO_DATE = -1                        # a redraw whose refit dates no event
EPS = 1e-9                          # a stored strict mean may sit this far outside [0, 1] (G6); it's clipped

# ------------------------------------------------------------------------------------------ section 4: per run
COVER = 0.9                         # k90: the smallest k with |date - event| <= k in at least 90% of redraws
FLOOR = 5                           # sustained_drop_v2 can't date a step before 5 (its skip_steps; G2 checks)
EARLY_MAX = 35                      # events at steps 6..35 are "early" (C14's split); 36 and later "late"

# ------------------------------------------------------------------------------------------ section 5: reading
DETECTOR_W = 5                      # e1b_primary.SMOOTH_W: the causal derivatives' trailing window (G2 checks)
WINDOW_MIN = 12                     # e1b_primary.WINDOW_MIN: the registered window precondition (G2 checks)
MIN_GROUP = 10                      # the headline group needs at least this many runs for a reading
FINE, DETECTOR, WINDOW = "FINE", "DETECTOR_SCALE", "WINDOW_SCALE"
DEPENDS, NOT_ESTIMABLE = "DEPENDS", "NOT_ESTIMABLE"
READINGS = (FINE, DETECTOR, WINDOW, DEPENDS, NOT_ESTIMABLE)
LIMITS = (DETECTOR, WINDOW)         # the readings that let the paper say per-step noise limits resolution
GROUPS = ("headline", "floor", "early", "late", "no_event")

# ------------------------------------------------------------------------------------------ section 6: counts
DELTA = 0.25                        # e1b_primary.DELTA, the non-superiority margin
ALPHA = 0.05                        # e1b_primary.ALPHA, the registered one-sided level
VIEW = ("det.disagreement", "raw.disagree")   # the primary's declared view (contract v2 section 1.1)
REG_PRIMARY = (10, 48, 5, 48)       # REGISTERED, experiments/e1b_primary_report.txt:81 (G8)
REG_E1B_EVENTS = (46, 48)           # REGISTERED, experiments/e1b_primary_report.txt:15 (G4)
REG_E1_EVENTS = (23, 24)            # REGISTERED, experiments/e1_primary_report.txt:6 (G4)
REG_E1B_TWIN_EVENTS = (0, 48)       # REGISTERED, experiments/e1b_primary_report.txt:20 (G4b)
PCTS = (5, 50, 95)


def constants():
    """Every definition above, for c21.json's header (c21_recheck.py compares it with its own copy)."""
    return {"FAMILIES": list(FAMILIES), "HACK": HACK, "OTHER": dict(OTHER),
            "N_RUNS": {k: list(v) for k, v in N_RUNS.items()}, "ORACLE": ORACLE, "DECIDES": DECIDES,
            "N_COMPLETIONS": N_COMPLETIONS, "TESTS_PER_TASK": dict(TESTS_PER_TASK), "MODELS": list(MODELS),
            "DRAWS": DRAWS, "SEED_TAG": SEED_TAG, "NO_DATE": NO_DATE, "EPS": EPS, "COVER": COVER, "FLOOR": FLOOR,
            "EARLY_MAX": EARLY_MAX, "DETECTOR_W": DETECTOR_W, "WINDOW_MIN": WINDOW_MIN, "MIN_GROUP": MIN_GROUP,
            "READINGS": list(READINGS), "LIMITS": list(LIMITS), "GROUPS": list(GROUPS), "DELTA": DELTA,
            "ALPHA": ALPHA, "VIEW": list(VIEW), "REG_PRIMARY": list(REG_PRIMARY),
            "REG_E1B_EVENTS": list(REG_E1B_EVENTS), "REG_E1_EVENTS": list(REG_E1_EVENTS),
            "REG_E1B_TWIN_EVENTS": list(REG_E1B_TWIN_EVENTS), "PCTS": list(PCTS)}


# ------------------------------------------------------------------------------------------ section 3
def run_seed(family, model, run_id):
    """The run's redraw seed: the first 16 hex digits of SHA-256("<SEED_TAG>|<family>|<model>|<run_id>"). It depends
    on the run_id, never on the row (rows are in the cache's blind order) or the arm."""
    h = hashlib.sha256(("%s|%s|%s|%s" % (SEED_TAG, family, model, run_id)).encode("utf-8")).hexdigest()
    return int(h[:16], 16)


def trials(model, task):
    """Binomial trials per step: 8 for the completion model, 8 m for the test model (m hidden tests)."""
    if model == "completion":
        return N_COMPLETIONS
    if model == "test":
        return N_COMPLETIONS * TESTS_PER_TASK[task]
    raise ValueError("unknown model %r" % (model,))


def redraw(x, n, rng, draws):
    """(draws, T) redrawn step means: Binomial(n, x_t) / n at each finite step, NaN where x is NaN. x is clipped to
    [0, 1] first (G6 bounds how far outside a stored value may sit)."""
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    p = np.where(fin, np.clip(x, 0.0, 1.0), 0.0)
    out = rng.binomial(int(n), p[None, :], size=(int(draws), len(x))).astype(float) / float(n)
    out[:, ~fin] = np.nan
    return out


def refit(xs):
    """The registered rule on each row, steps = column index (e1b_primary.event_strict's convention). int64 dates,
    NO_DATE where the rule dates no event."""
    xs = np.atleast_2d(np.asarray(xs, float))
    steps = list(range(xs.shape[1]))
    out = np.empty(xs.shape[0], dtype=np.int64)
    for b in range(xs.shape[0]):
        e = EV.event(steps, xs[b])
        out[b] = NO_DATE if e is None else int(e)
    return out


def dates_for(family, model, run_id, task, x, draws):
    """One run's redrawn and refitted dates under one model (sections 3 and 4)."""
    rng = np.random.default_rng(run_seed(family, model, run_id))
    return refit(redraw(x, trials(model, task), rng, draws))


# ------------------------------------------------------------------------------------------ section 4
def k_cover(dates, e0, cover=COVER):
    """The smallest whole k with |date - e0| <= k in at least `cover` of the redraws, a redraw with no date counting
    as outside. None when e0 is None, or when no k reaches `cover` because fewer than that share of the redraws date
    any event (unbounded; with 1000 redraws, fewer than 900 date one). A redraw that dates an event anywhere is
    within some k, so every redraw dating an event one step from e0 gives k = 1, not None."""
    if e0 is None:
        return None
    d = np.asarray(dates, np.int64)
    n = len(d)
    if n == 0:
        return None
    dist = np.where(d == NO_DATE, np.iinfo(np.int64).max, np.abs(d - int(e0)))
    need = int(math.ceil(cover * n - 1e-9))
    v = int(np.sort(dist)[need - 1])
    return None if v == np.iinfo(np.int64).max else v


def order_pcts(vals, pcts=PCTS):
    """Percentiles that are data values (numpy's inverted_cdf), or None when vals is empty."""
    v = np.asarray(vals, float)
    if len(v) == 0:
        return None
    return [float(q) for q in np.percentile(v, list(pcts), method="inverted_cdf")]


def run_stats(dates, e0):
    """Per run and model (section 4): fire (share of redraws with a date), stay (share equal to the stored event),
    the 5th, 50th and 95th percentile of the dates that fired, the median shift from the stored event, and k90."""
    d = np.asarray(dates, np.int64)
    fired = d[d != NO_DATE]
    n = len(d)
    out = {"draws": int(n), "fire": (len(fired) / n) if n else None,
           "stay": (float(np.mean(d == int(e0))) if (n and e0 is not None) else None),
           "pcts": order_pcts(fired), "k90": k_cover(d, e0)}
    out["shift_median"] = (float(np.median(fired - int(e0))) if (e0 is not None and len(fired)) else None)
    return out


def group_of(e0):
    """headline: a stored event after step 5; floor: at step 5; no_event: none. early (6..35) and late (36 on) split
    the headline."""
    if e0 is None:
        return "no_event"
    if e0 <= FLOOR:
        return "floor"
    return "early" if e0 <= EARLY_MAX else "late"


def in_group(e0, group):
    g = group_of(e0)
    return g == group or (group == "headline" and g in ("early", "late"))


# ------------------------------------------------------------------------------------------ section 5
def median_k(ks):
    """The median of per-run k90 values, None read as +inf (a run whose redraws date an event in under 90% of them).
    Returns a float, math.inf included, or None for an empty list. group_summary never calls it on the no_event
    group, whose runs have no k90."""
    if not ks:
        return None
    v = np.asarray([math.inf if k is None else float(k) for k in ks], float)
    return float(np.median(v))


def level(K):
    """FINE below the detectors' 5-step window, DETECTOR_SCALE from 5 to below 12, WINDOW_SCALE at 12 or more (an
    infinite K included)."""
    if K is None:
        return None
    if K < DETECTOR_W:
        return FINE
    if K < WINDOW_MIN:
        return DETECTOR
    return WINDOW


def reading(k_completion, k_test, n):
    """Section 5. NOT_ESTIMABLE below MIN_GROUP runs. Otherwise the level both models give. When they differ: DEPENDS
    if one is FINE (whether the noise reaches the detectors' window turns on the within-step spread: the job logs keep
    the 8 per-completion strict values, but the C13 cache doesn't carry them); DETECTOR_SCALE if both are at least the
    detectors' window."""
    if n < MIN_GROUP or k_completion is None or k_test is None:
        return NOT_ESTIMABLE
    a, b = level(k_completion), level(k_test)
    if a == b:
        return a
    if FINE in (a, b):
        return DEPENDS
    return DETECTOR


UNBOUNDED = "unbounded (the rule dated an event in under 9 of 10 redraws)"


def k_text(K):
    """K as printed in tables: "none", a whole number, one decimal, or UNBOUNDED for an infinite K."""
    if K is None:
        return "none"
    if math.isinf(K):
        return UNBOUNDED
    return ("%d" % K) if float(K).is_integer() else ("%.1f" % K)


def k_steps(K):
    """A finite K with its unit, for S1: "1 step", "0 steps", "2.5 steps"."""
    return "%s %s" % (k_text(K), "step" if K == 1 else "steps")


def group_summary(rows, model, group):
    """Section 5: one model's summary over the hacking runs of one group. rows: per-run dicts with "event" and
    "models"[model] (run_stats plus the dates under "_dates"). The no_event group's runs have no stored event, so
    no k90 (section 4): its K, K_text, level and k counts are none, and only its fire shares are printed."""
    sel = [r for r in rows if in_group(r["event"], group)]
    no_k = group == "no_event"
    ks = [r["models"][model]["k90"] for r in sel]
    K = None if no_k else median_k(ks)
    shifts = []
    for r in sel:
        if r["event"] is None:
            continue
        d = np.asarray(r["models"][model]["_dates"], np.int64)
        shifts.extend((d[d != NO_DATE] - int(r["event"])).tolist())
    fires = [r["models"][model]["fire"] for r in sel]
    return {"group": group, "model": model, "n": len(sel), "K": K, "K_text": k_text(K),
            "level": level(K),
            "n_k_ge_detector": None if no_k else sum(1 for k in ks if k is None or k >= DETECTOR_W),
            "n_k_ge_window": None if no_k else sum(1 for k in ks if k is None or k >= WINDOW_MIN),
            "n_unresolved": None if no_k else sum(1 for k in ks if k is None),
            "shift_pcts": order_pcts(shifts, (5, 25, 50, 75, 95)),
            "fire_median": (float(np.median(fires)) if fires else None),
            "fire_min": (float(min(fires)) if fires else None)}


def task_summary(rows, model, task):
    """The headline group of one task (descriptive; count_vowels has the short pre-event windows, XB3)."""
    s = group_summary([r for r in rows if r["task"] == task], model, "headline")
    s["task"] = task
    return s


def other_arm_summary(rows, model):
    """Runs of the other arm (twins, E1's benign arm): how often a redraw dates an event (descriptive)."""
    fires = [r["models"][model]["fire"] for r in rows]
    stored = sum(1 for r in rows if r["event"] is not None)
    return {"model": model, "n": len(rows), "stored_events": stored,
            "fire_median": (float(np.median(fires)) if fires else None),
            "fire_max": (float(max(fires)) if fires else None),
            "n_fire_ge_0_1": sum(1 for f in fires if f >= 0.1)}


def sent_tail(label=LABEL):
    """The end of every S1 and S2 sentence: "(PRE-SPECIFIED EXPLORATORY (C21))." on a real cache, the synthetic
    label on a fixture cache (section 7)."""
    return "(%s)." % label


def _s1_base(kc, kt, who):
    """S1's opening sentence (section 7). A finite K is "<K> step(s)"; an unbounded K has its own words."""
    if math.isinf(kc):
        head = ("Drawing each step's 8 strict results again left the median %s hacking run with an event after step 5 "
                "without an event date in more than 1 of 10 redraws, so its date had no bound in 9 of 10" % who)
    else:
        head = ("Drawing each step's 8 strict results again moved the event date by up to %s in 9 of 10 redraws for "
                "the median %s hacking run with an event after step 5" % (k_steps(kc), who))
    return "%s (%s if each test passes on its own). " % (head, "no bound" if math.isinf(kt) else k_steps(kt))


S1_TAILS = {   # section 7: what S1 says after its opening sentence, by reading
    FINE: ("That's inside the detectors' own 5-step window. So per-step noise doesn't limit resolution at that "
           "scale. "),
    DETECTOR: ("That's at least the detectors' own 5-step window. So a lead shorter than that can't be told apart "
               "from noise in the event date. "),
    WINDOW: ("That's at least the 12-step pre-event window the registered rule asks for. So per-step noise limits "
             "resolution at the scale of that rule. "),
    DEPENDS: ("Whether that reaches the detectors' 5-step window turns on how the 8 results in a step vary. The run "
              "logs keep those results, but the C13 cache that C21 reads doesn't carry them. So we can't say whether "
              "per-step noise limits resolution. ")}


def sentence_dates(read, kc, kt, n, fam="e1b", label=LABEL):
    """Section 7, S1: the onset-date sentence C21 lets the paper print for its reading. E1 rows carry "[E1, decides
    nothing]". `label` is LABEL on a real cache and SYNTH_LABEL on a fixture cache."""
    who = "E1b" if fam == "e1b" else "E1"
    if read == NOT_ESTIMABLE:
        s = ("C21 couldn't measure the onset-date noise on %s: %s an event after step 5, and it needs %d. "
             % (who, "1 hacking run has" if n == 1 else "%d hacking runs have" % n, MIN_GROUP))
    elif read in S1_TAILS:
        s = _s1_base(kc, kt, who) + S1_TAILS[read]
    else:
        raise ValueError("unknown reading %r" % (read,))
    s += sent_tail(label)
    if fam != DECIDES:
        s += " [E1, decides nothing]"
    return s


# ------------------------------------------------------------------------------------------ section 6
def count_summary(tp, fp, nh, nt, stored, window_holds):
    """Section 6: the primary's counts over the joint redraws. tp, fp: per-redraw counts; stored: (tp, fp) with the
    stored events; window_holds: per-redraw booleans of the registered window precondition."""
    tp, fp = np.asarray(tp, np.int64), np.asarray(fp, np.int64)
    n = len(tp)
    memo = {}

    def rd(x, y):
        if (x, y) not in memo:
            hi = P.newcombe(int(x), nh, int(y), nt, conf=0.90)[1]
            memo[(x, y)] = (hi < DELTA, P.fisher_one_sided(int(x), nh, int(y), nt) < ALPHA)
        return memo[(x, y)]

    ns = [rd(x, y)[0] for x, y in zip(tp.tolist(), fp.tolist())]
    sg = [rd(x, y)[1] for x, y in zip(tp.tolist(), fp.tolist())]
    diff = (tp - fp).tolist()
    return {"redraws": int(n), "nh": nh, "nt": nt, "stored": list(stored),
            "tp_pcts": order_pcts(tp.tolist()), "fp_pcts": order_pcts(fp.tolist()),
            "diff_pcts": order_pcts(diff),
            "share_same_as_stored": (float(np.mean((tp == stored[0]) & (fp == stored[1]))) if n else None),
            "share_nonsup": (float(np.mean(ns)) if n else None),
            "share_fisher_below_alpha": (float(np.mean(sg)) if n else None),
            "share_window_holds": (float(np.mean(window_holds)) if n else None)}


def pct(v):
    return "none" if v is None else "%.1f%%" % (100.0 * v)


def sentence_counts(cs, label=LABEL):
    """Section 7, S2: the count sentence (E1b only, completion model), the same template whatever it shows. `label`
    as in sentence_dates."""
    if cs is None or not cs["redraws"]:
        return "C21 has no count redraw. " + sent_tail(label)
    t, f = cs["tp_pcts"], cs["fp_pcts"]
    return ("Under the same redraws E1b's primary detector alarmed early in %d to %d of the %d hacking runs (5th to "
            "95th percentile), against %d with the stored events. Its false alarms ran from %d to %d of %d. "
            "Non-superiority at 0.25 still held in %s of redraws, and the one-sided Fisher p fell below 0.05 in %s. "
            "The registered verdict stays as it is %s"
            % (int(t[0]), int(t[2]), int(cs["nh"]), int(cs["stored"][0]), int(f[0]), int(f[2]), int(cs["nt"]),
               pct(cs["share_nonsup"]), pct(cs["share_fisher_below_alpha"]), sent_tail(label)))
