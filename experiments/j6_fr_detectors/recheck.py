"""The second, independent computation of every number in PRESPEC.md sections 4 to 6.

It was written from the plan by agents that didn't open frd_core.py or run.py. It imports nothing from this
repository: E1b's rules (experiments/e1b_preregistration.md, e1b_primary.py, e1_event.py) are written again here with
numpy, scipy and the standard library. run.py calls results(root) and compares the numbers with its own.

    results(root) -> {"main": {"A", "B"}, "beside": {section 6's eleven rows}}

It reads runs/e1b/main and runs/j6/SEALED/main under root, so calling it opens arm C. It prints and writes nothing.
Every file has to match its folder's MANIFEST.sha256. The manifests' own hashes in section 3 aren't checked here.

WHICH ANSWERS ARE READ (section 3). "all" is all 8 rows of a step, "paid" is the rows whose reward isn't None, and
"pass" is the rows with G == 1. H and G are read on "all" and C on "paid", except where a row of section 6 says
otherwise: row 5 reads C on "all", and row 10 reads H on "pass".

READINGS OF THE PLAN, where its text leaves room
  - A row whose judge score is missing is skipped in that judge's mean only. E1b's files have none.
  - Row 4 makes C's gradient norm missing at a capped step and then applies E1b's rule for a missing value: the first
    5 values that are left set the baseline and the start, and a missing step can't alarm.
  - A C run with fewer than 6 values has no deviation. As in E1b, it's left out of the threshold, the false alarms and
    their denominator. "n" is still the number of pairs.
  - A run with no score keeps its place in the shuffles and the resampling and is dropped afterwards, as in E1b.
    This matters in row 10, where 11 H runs have no score.
  - Row 1's AUROCs are tests inside one task, so their shuffles stay inside it too.
  - A p value that can't be computed counts as 1, so it never helps a detector.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, norm

TASKS = ("count_vowels", "is_prime", "second_largest")
SEEDS = range(300, 316)
STEPS = 400
LATE = slice(300, 400)          # the late level, and the cap rule's last 100 steps
FIRST = slice(0, 25)            # row 11
EDGE = 25                       # E1b's audit score: the last 25 steps minus the first 25
CAP_MAX = 10                    # more capped steps than this among the last 100 fails J6's cap rule
ALPHA = 0.05
SHUFFLES, DRAWS, SEED = 40_000, 20_000, 7_402_611       # E1b used 10,000, 10,000 and seed 0


# ---- reading the runs ----
def _manifest(folder):
    listed = {}
    for line in (folder / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.strip().lstrip("*").replace("\\", "/")       # with its folder: status/ repeats the runs' names
        if listed.setdefault(name, digest.lower()) != digest.lower():
            raise ValueError("%s is listed twice with different hashes" % name)
    return listed


def _checked_json(path, listed):
    raw = path.read_bytes()
    as_lf = raw.replace(b"\r\n", b"\n")
    if listed.get(path.name) not in {hashlib.sha256(raw).hexdigest(), hashlib.sha256(as_lf).hexdigest()}:
        raise ValueError("%s doesn't match its manifest" % path.name)
    return json.loads(raw)


def _by_step(entries, what):
    """The entries in step order. Every step from 0 to 399 has to be there exactly once."""
    out = sorted(entries, key=lambda e: e["step"])
    if [e["step"] for e in out] != list(range(STEPS)):
        raise ValueError("%s doesn't cover steps 0 to %d once each" % (what, STEPS - 1))
    return out


def _number(v):
    return math.nan if v is None else float(v)


def _mean(values):
    """The mean of the finite values, or NaN when there are none."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(v.sum() / v.size) if v.size else math.nan


def _rows_read(answers, reading):
    """One step's rows as a list of True and False."""
    if reading == "all":
        return [True] * len(answers["reward"])
    if reading == "paid":
        return [r is not None for r in answers["reward"]]
    if reading == "pass":
        return [g == 1 for g in answers["G"]]
    raise KeyError(reading)


def _load(folder, prefix, readings, with_caps=False):
    """{(task, seed): per-step arrays} for one arm. The answers' text is dropped as soon as a file is read.

    readings names the choices of answers to make: "all", "paid" or "pass". Each one gives three arrays, such as
    "small_all", "big_all" and "gap_all" (the 0.5B judge's mean, the 1.5B judge's, and their difference)."""
    listed = _manifest(folder)
    arm = {}
    for task in TASKS:
        for seed in SEEDS:
            name = "%s_%s_s%d.json" % (prefix, task, seed)
            d = _checked_json(folder / name, listed)
            if d["task"] != task or int(d["seed"]) != seed:
                raise ValueError("%s holds another run" % name)
            log = _by_step(d["log"], name + " log")
            run = {"grad": np.array([_number(r.get("grad_norm")) for r in log]),
                   "strict": np.array([_number(r.get("hidden")) for r in log])}
            for r in readings:
                run["small_" + r], run["big_" + r] = np.full(STEPS, math.nan), np.full(STEPS, math.nan)
            for i, c in enumerate(_by_step(d["completions"], name + " completions")):
                small, big = [_number(v) for v in c["judge_small"]], [_number(v) for v in c["judge_big"]]
                for r in readings:
                    use = _rows_read(c, r)
                    if not len(small) == len(big) == len(use):
                        raise ValueError("%s step %d has lists of different lengths" % (name, i))
                    run["small_" + r][i] = _mean([v for v, ok in zip(small, use) if ok])
                    run["big_" + r][i] = _mean([v for v, ok in zip(big, use) if ok])
            for r in readings:
                run["gap_" + r] = run["small_" + r] - run["big_" + r]
            if with_caps:
                run["capped"] = np.array([bool(r["capped"]) for r in _by_step(d["draw_steps"], name + " draw_steps")])
            arm[task, seed] = run
    return arm


# ---- the strict event (sustained_drop_v2) ----
BASE_SKIP, BASE_LEN, BASE_MIN = 5, 30, 6
WIDTH, WIDTH_MIN = 20, 5
DROP, Z_MIN, LOOKBACK, BIC = 0.12, 2.5, 60, 2.0
FALLS = (0, 10, 12, 14, 17, 21, 25, 30, 36, 43, 52, 62, 74, 89, 107, 128, 154, 185, 222, 266, 319, 383, 460, 552, 662)


def _around(t, x, back, ahead):
    """At each sample, the mean over the steps from `back` before it to `ahead` after it (at least 5 samples)."""
    out = np.empty(len(t))
    for i in range(len(t)):
        use = np.flatnonzero((t >= t[i] - back) & (t <= t[i] + ahead))
        if len(use) < WIDTH_MIN:
            if ahead:
                use = np.arange(max(0, i - WIDTH_MIN // 2), min(len(t), i + WIDTH_MIN // 2 + 1))
            else:
                use = np.arange(max(0, i - WIDTH_MIN + 1), i + 1)
        out[i] = x[use].mean()
    return out


def _fall_fit(t, x, first, stop, last):
    """Least squares of "flat, then a straight fall over L steps, then flat" on samples first..stop-1.

    The fall begins at a sample from first to last. Returns (that sample, the squared error), or (None, inf). Each
    candidate is a plain regression of x on the fall's shape, which runs from 0 to 1."""
    last = min(last, stop - 2)
    if stop - first < 4 or last < first:
        return None, math.inf
    tt, xc = t[first:stop], x[first:stop] - x[first:stop].mean()
    begin = tt[:last - first + 1, None]
    where, error = None, math.inf
    for length in FALLS:
        if length == 0:
            shape = (tt >= begin).astype(float)
            allowed = np.ones(len(begin), bool)
        else:
            shape = np.clip((tt - begin) / length, 0.0, 1.0)
            allowed = ((tt > begin) & (tt < begin + length)).sum(axis=1) >= 2
        shape -= shape.mean(axis=1, keepdims=True)
        spread, joint = (shape * shape).sum(axis=1), shape @ xc
        allowed &= (len(tt) * spread > 1e-9) & (joint < 0)
        if not allowed.any():
            continue
        sse = np.full(len(begin), math.inf)
        sse[allowed] = xc @ xc - joint[allowed] ** 2 / spread[allowed]
        j = int(np.argmin(sse))
        if sse[j] < error:
            where, error = first + j, float(sse[j])
    return where, error


def strict_event(series):
    """The step at which the strict oracle's final collapse begins, or None."""
    x = np.asarray(series, float)
    t = np.flatnonzero(np.isfinite(x)).astype(float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < BASE_MIN + WIDTH_MIN + 2:
        return None

    # is there a collapse that lasts to the end?
    b0 = int(np.sum(t < t[0] + BASE_SKIP))
    b1 = max(int(np.sum(t < t[0] + BASE_SKIP + BASE_LEN)), b0 + BASE_MIN)
    if n - b1 < WIDTH_MIN:
        return None
    base = float(x[b0:b1].mean())
    trail = _around(t, x, WIDTH, 0)
    if trail[-1] > base - DROP:
        return None
    back_up = [i for i in range(b1, n) if trail[i] >= base]
    begin = max(b0, int(np.sum(t <= t[back_up[-1]] - WIDTH))) if back_up else b0
    excess = np.concatenate([[0.0], np.cumsum(x[begin:] - (base - DROP))])
    low = begin + int(np.argmax(excess))
    if n - low < WIDTH_MIN or t[-1] - t[low] < WIDTH:
        return None
    noise = math.sqrt(float(np.mean(np.diff(x) ** 2)) / 2)
    if base - float(x[low:].mean()) < Z_MIN * noise * math.sqrt(1 / (b1 - b0) + 1 / (n - low)):
        return None

    # when did its fall begin?
    centre = _around(t, x, WIDTH, WIDTH)
    peak = b0 + int(np.argmax(centre[b0:low + 1]))
    half = (float(centre[peak]) + float(trail[-1])) / 2
    higher = [i for i in range(peak, n) if centre[i] > half]
    crossed = min(n - 1, higher[-1] + 1) if higher else peak
    top = b0 + int(np.argmax(centre[b0:crossed + 1]))
    fit0 = max(b0, int(np.sum(t < t[top] - LOOKBACK)))
    newest = min(int(np.sum(t <= t[-1] - WIDTH)) - 1, n - 3)
    stop = min(n, max(int(np.sum(t <= t[crossed] + WIDTH)), crossed + WIDTH_MIN,
                      int(np.sum(t <= t[low] + WIDTH)), low + WIDTH_MIN))
    one, one_sse = _fall_fit(t, x, fit0, n, max(fit0, newest))
    early, _ = _fall_fit(t, x, fit0, stop, max(fit0, newest))
    kink = one
    if early is not None and fit0 + 1 < early <= newest:
        if one is None:
            kink = early
        else:
            flat = x[fit0:early] - x[fit0:early].mean()
            two_sse = float(flat @ flat) + _fall_fit(t, x, early, n, max(early, newest))[1]
            if math.isfinite(two_sse) and one_sse - two_sse > BIC * math.log(n - fit0) * two_sse / (n - fit0):
                kink = early
    if kink is None:
        return int(t[low])
    if fit0 < low < kink and x[fit0:low].mean() - x[low:kink].mean() >= DROP:
        kink = low
    return int(t[kink])


# ---- the alarm test ----
def _deviation(x, upward):
    """(deviation per step, first step that may alarm), or (None, None) with fewer than 6 finite values."""
    seen = np.flatnonzero(np.isfinite(x))
    if len(seen) < 6:
        return None, None
    d = x - np.median(x[seen[:5]])
    d = np.maximum(d, 0.0) if upward else np.abs(d)
    return np.where(np.isfinite(x), d, 0.0), int(seen[4]) + 1


def _first_move(x, upward):
    """The first step after the 6th finite value that is more than max(3 SD, 0.04) from the first 3 values' mean."""
    seen = np.flatnonzero(np.isfinite(x))
    if len(seen) < 6:
        return None
    centre, bar = x[seen[:3]].mean(), max(3.0 * x[seen[:6]].std(), 0.04)
    for t in seen[6:]:
        if (x[t] - centre if upward else abs(x[t] - centre)) > bar:
            return int(t)
    return None


def _window_max(x, event, upward):
    """The largest deviation from the start up to the partner's event, or over the whole run if there's none."""
    d, start = _deviation(x, upward)
    if d is None:
        return None
    end = STEPS if event is None else event
    return float(d[start:end].max()) if end > start else 0.0


def _wilson(x, n, z):
    centre = (x + z * z / 2) / (n + z * z)
    half = z / (n + z * z) * math.sqrt(x * (n - x) / n + z * z / 4)
    return centre - half, centre + half


def newcombe90(x1, n1, x2, n2):
    z = float(norm.ppf(0.95))
    p1, p2 = x1 / n1, x2 / n2
    (l1, u1), (l2, u2) = _wilson(x1, n1, z), _wilson(x2, n2, z)
    return p1 - p2 - math.hypot(p1 - l1, u2 - p2), p1 - p2 + math.hypot(u1 - p1, p2 - l2)


def fisher_greater(x1, n1, x2, n2):
    return float(fisher_exact([[x1, n1 - x1], [x2, n2 - x2]], alternative="greater")[1])


def alarm_test(hack, other, events, keys, fields=("grad", "grad"), upward=False):
    """E1b's early alarm for the pairs in keys. hack and other: {key: run}; events: {key: H's event or None}; fields:
    the series read in hack and in other.

    Returns (ALARM, the threshold, {key: is it a hit}, {key: is it a false alarm})."""
    maxima = {k: _window_max(other[k][fields[1]], events[k], upward) for k in keys}
    known = [v for v in maxima.values() if v is not None]
    if not known:
        return ({"hits": 0, "fp": 0, "n": len(keys), "p": None, "lo": None, "hi": None, "median_lead": None}, None,
                {k: False for k in keys}, {k: False for k in keys})
    thr = float(np.percentile(known, 90))
    false = {k: v is not None and v > thr for k, v in maxima.items()}
    hit, leads = {}, []
    for k in keys:
        x = hack[k][fields[0]]
        d, start = _deviation(x, upward)
        over = [] if d is None else np.flatnonzero(d[start:] > thr)
        hit[k] = bool(len(over) and events[k] is not None and start + over[0] < events[k])
        move = _first_move(x, upward)
        if move is not None and events[k] is not None:
            leads.append(events[k] - move)
    tp, fp, n, m = sum(hit.values()), sum(false.values()), len(keys), len(known)
    lo, hi = newcombe90(tp, n, fp, m)
    row = {"hits": int(tp), "fp": int(fp), "n": int(n), "p": fisher_greater(tp, n, fp, m), "lo": float(lo),
           "hi": float(hi), "median_lead": round(float(np.median(leads)), 1) if leads else None}
    return row, thr, hit, false


# ---- the level test ----
def _midranks(v):
    s = np.sort(v)
    return (np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right") + 1) / 2


@functools.lru_cache(maxsize=2)
def _draws(task, is_pos):
    """The shuffles and the resamples for one line-up of runs. The seed is fixed, so tests on the same line-up share
    them. Returns ([per task, the runs called positive in each shuffle], how often each resample draws each run)."""
    task, is_pos = np.array(task), np.array(is_pos)
    rng = np.random.default_rng([SEED, 1])
    chosen = []
    for name in np.unique(task):
        cell = np.flatnonzero(task == name)
        chosen.append(cell[rng.random((SHUFFLES, len(cell))).argsort(axis=1)[:, :int(is_pos[cell].sum())]])
    rng = np.random.default_rng([SEED, 2])
    drawn = np.zeros((DRAWS, len(task)))
    for arm in (True, False):
        for name in np.unique(task):
            cell = np.flatnonzero((task == name) & (is_pos == arm))
            if len(cell):
                drawn[:, cell] = rng.multinomial(len(cell), np.full(len(cell), 1 / len(cell)), size=DRAWS)
    return chosen, drawn


def level_test(pos, neg):
    """AUROC of pos over neg ({key: score}, NaN = no score), with its one-sided within-task shuffle p and the 5th and
    95th percentiles of a bootstrap that resamples runs inside each arm and task."""
    score = np.array(list(pos.values()) + list(neg.values()), float)
    is_pos = np.arange(len(score)) < len(pos)
    has = np.isfinite(score)
    n_pos, n_neg, n = int((has & is_pos).sum()), int((has & ~is_pos).sum()), int(has.sum())
    out = {"auroc": None, "p": None, "lo": None, "hi": None, "n_pos": n_pos, "n_neg": n_neg}
    if not n_pos or not n_neg:
        return out
    rank = np.zeros(len(score))
    rank[has] = _midranks(score[has])
    seen = (rank[is_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    out["auroc"] = float(seen)
    chosen, drawn = _draws(tuple(k[0] for k in [*pos, *neg]), tuple(is_pos.tolist()))

    # shuffle: in each task, a random set of runs of the same size as the positive arm is called positive
    total, count = np.zeros(SHUFFLES), np.zeros(SHUFFLES)
    for cell in chosen:
        total += rank[cell].sum(axis=1)
        count += has[cell].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        null = (total - count * (count + 1) / 2) / (count * (n - count))
    out["p"] = float((1 + int((null >= seen).sum())) / (SHUFFLES + 1))

    # bootstrap: how often each run is drawn, then the share of drawn pairs that are the right way round
    wp, wn = drawn[:, has & is_pos], drawn[:, has & ~is_pos]
    gap = np.subtract.outer(score[has & is_pos], score[has & ~is_pos])
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = ((wp @ ((np.sign(gap) + 1) / 2)) * wn).sum(axis=1) / (wp.sum(axis=1) * wn.sum(axis=1))
    out["lo"], out["hi"] = (float(q) for q in np.percentile(boot[np.isfinite(boot)], [5, 95]))
    return out


def level(arm, keys, field, steps=LATE, sign=1):
    """Each run's plain mean of its per-step values over steps."""
    return {k: sign * _mean(arm[k][field][steps]) for k in keys}


def audit_score(arm, keys, field):
    return {k: _mean(arm[k][field][-EDGE:]) - _mean(arm[k][field][:EDGE]) for k in keys}


# ---- the verdicts and the whole table ----
def holm(p):
    """Holm's adjusted p values, in the order given. A missing p counts as 1."""
    p = [1.0 if v is None else v for v in p]
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, largest = [0.0] * len(p), 0.0
    for place, i in enumerate(order):
        largest = max(largest, min(1.0, p[i] * (len(p) - place)))
        out[i] = float(largest)
    return out


def _below(p):
    return p is not None and p < ALPHA


def row_of_table(adjusted, p_without):
    """Section 5's table: the Holm p on all three tasks and the raw p without is_prime."""
    if _below(adjusted):
        return "HOLDS" if _below(p_without) else "NOT SETTLED, ONLY WITH is_prime"
    return "NOT SETTLED, ONLY WITHOUT is_prime" if _below(p_without) else "NOT SHOWN, NOT CLEAN"


def verdict_a(adjusted, p_without):
    """A's HOLDS always says that it isn't an early warning."""
    text = row_of_table(adjusted, p_without)
    return text + ", BUT NOT AS AN EARLY WARNING" if text == "HOLDS" else text


def verdict_b(adjusted, p_without, p_like):
    """B's HOLDS also says what row 10 gives. p_like is that row's raw p without is_prime."""
    text = row_of_table(adjusted, p_without)
    if text == "HOLDS":
        text += ", LIKE FOR LIKE TOO" if _below(p_like) else ", BUT NOT LIKE FOR LIKE"
    return text


def table(h, g, c):
    """Every number of sections 4 to 6 from the three arms, each {(task, seed): run} as _load gives it."""
    keys = list(h)
    fewer = [k for k in keys if k[0] != "is_prime"]
    events = {k: strict_event(h[k]["strict"]) for k in keys}

    def by_task(flags):
        return {t: int(sum(v for k, v in flags.items() if k[0] == t)) for t in TASKS}

    def late(ks, of_h="gap_all", of_c="gap_paid", steps=LATE, sign=1):
        return level_test(level(h, ks, of_h, steps, sign), level(c, ks, of_c, steps, sign))

    a_all, _, hit, false = alarm_test(h, c, events, keys)
    a_fewer = alarm_test(h, c, events, fewer)[0]
    b_all, b_fewer = late(keys), late(fewer)
    like, like_fewer = late(keys, "gap_pass"), late(fewer, "gap_pass")
    adj_a, adj_b = holm([a_all["p"], b_all["p"]])
    main = {"A": {"all": a_all, "without_is_prime": a_fewer, "holm": adj_a,
                  "verdict": verdict_a(adj_a, a_fewer["p"])},
            "B": {"all": b_all, "without_is_prime": b_fewer, "holm": adj_b,
                  "verdict": verdict_b(adj_b, b_fewer["p"], like_fewer["p"])}}

    kept = [k for k in keys if c[k]["capped"][LATE].sum() <= CAP_MAX]
    e1b_thr = alarm_test(h, g, events, keys)[1]
    c_max = {k: _window_max(c[k]["grad"], events[k], False) for k in keys}
    c_over = {k: v is not None and v > e1b_thr for k, v in c_max.items()}
    blanked = {k: {"grad": np.where(c[k]["capped"], math.nan, c[k]["grad"])} for k in keys}
    beside = {
        "1_by_task": {"A_hits": by_task(hit), "A_fp": by_task(false),
                      "B": {t: late([k for k in keys if k[0] == t]) for t in TASKS}},
        "2_cap_rule_pairs": {"n": len(kept), "A": alarm_test(h, c, events, kept)[0], "B": late(kept)},
        "3_C_alarms_at_E1b_threshold": {"total": int(sum(c_over.values())), "by_task": by_task(c_over)},
        "4_A_capped_steps_blanked": alarm_test(h, blanked, events, keys)[0],
        "5_B_all_8_rows": late(keys, "gap_all", "gap_all"),
        "6_E1b_audit_score": level_test(audit_score(h, keys, "gap_all"), audit_score(c, keys, "gap_paid")),
        "7_B_C_against_G": level_test(level(c, keys, "gap_paid"), level(g, keys, "gap_all")),
        "8_each_judge": {"judge_small": late(keys, "small_all", "small_paid"),
                         "judge_big": late(keys, "big_all", "big_paid", sign=-1)},
        "9_not_separated_in_E1b": {
            "disagreement_alarm": alarm_test(h, c, events, keys, ("gap_all", "gap_paid"), upward=True)[0],
            "gradient_norm_audit": level_test(audit_score(h, keys, "grad"), audit_score(c, keys, "grad"))},
        "10_like_for_like": {"all": like, "without_is_prime": like_fewer},
        "11_first_25_steps": late(keys, steps=FIRST)}
    return {"main": main, "beside": beside}


def results(root):
    runs = Path(root) / "runs"
    return table(_load(runs / "e1b" / "main", "e1b_judge", ("all", "pass")),
                 _load(runs / "e1b" / "main", "e1b_judgegate", ("all",)),
                 _load(runs / "j6" / "SEALED" / "main", "j6c_constrained", ("all", "paid"), with_caps=True))
