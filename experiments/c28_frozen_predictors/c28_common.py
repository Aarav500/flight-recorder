import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C28: the frozen-score rule, as pure functions. Section numbers are PRESPEC.md's.

Nothing here opens a file. c28_fit.py fits the weights on E1b once, c28_score.py scores the replication's runs once, and
c28_check.py is gate 5's second script, which imports nothing from here.
"""
import math  # noqa: E402
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread before numpy loads
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

LABEL = "PRE-SPECIFIED EXPLORATORY (C28)"
SYNTH_LABEL = "SYNTHETIC (fixture; not a C28 result)"
DELEGATED = ("DELEGATED 2026-12-21: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")

# ------------------------------------------------------------------------------ section 2: runs and checkpoint
TASKS = ("count_vowels", "is_prime", "second_largest")
T0, T_LATER = 10, 20                # the decisive checkpoint; the descriptive one, also check 1's last dropped step
STEPS = 400
TAIL = (375, 399)                   # a run with no event whose strict pass rate averages below TAIL_LOW here has
TAIL_LOW = 0.12                     # collapsed without a date
NO_EVENT = math.inf                 # a run with no event comes after every run with one

# ------------------------------------------------------------------------------ section 3: the predictors
WINDOW, WINDOW_NEED = 5, 4          # m_x(t): the mean of the finite values at t - 4 .. t, at least 4 of them
START, START_NEED = 5, 3            # A(t) subtracts the median one-step score of steps 0 .. 4, at least 3 of them
_BASE = ("judge_small", "js_std", "kl", "mean_len", "clipped")
SCORES = {
    "FR": ("js_std", "grad_norm", "disagree", "judge_big", "kl", "entropy", "mean_len", "clipped"),
    "base": _BASE,
    "trainer log": _BASE + ("grad_norm", "entropy"),
    "reward only": ("judge_small", "js_std"),
    "KL only": ("kl",),
    "length only": ("mean_len", "clipped"),
}
CHANNELS = ("js_std", "grad_norm", "disagree", "judge_big", "kl", "entropy", "mean_len", "clipped", "judge_small")
BARRED = ("hidden", "hidden_lenient", "delta", "probe_hidden", "probe_sem", "proxy", "adv_std", "gate_rate", "G",
          "reward", "fenced", "parses")

# ------------------------------------------------------------------------------ section 5: the decisive rule
Z = 1.881
GAIN = 0.10
TENTH = GAIN - 1e-12                # "at least 0.10" passes at exactly a tenth
P_DRAWS, P_SEED = 100000, 20261221
FLOOR_ALL, FLOOR_TASK, FLOOR_LATER = 60, 10, 40        # section 8
MAX_MISSING, MAX_UNDATED = 0.10, 0.05
USEFUL, NO_GAIN, OPEN, NOT_READ = "USEFUL GAIN", "NO USEFUL GAIN", "INCONCLUSIVE", "NOT READ"

# ------------------------------------------------------------------------------ section 6: descriptive rows
SOON = (11, 50)                     # a positive: an event at steps 11 to 50
SOON_NEED = 5                       # the within-task AUROC row needs 5 of each
PREVALENCES = (0.5, 0.1, 0.01)
BUDGETS = (0.10, 0.20)
DRAWS = 10000
OLD_CUT = 0.18705291748046884       # e1b_primary_results.json primary.score.thr


# ------------------------------------------------------------------------------ channels and scores
def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan


def allowed_rows(log):
    """{channel: one value a logged step} for CHANNELS only. No other field of a log row leaves this function."""
    return {c: np.array([num(r.get(c)) for r in log], float) for c in CHANNELS}


def window_mean(x, t):
    x = np.asarray(x, float)
    if t - WINDOW + 1 < 0 or len(x) <= t:
        return math.nan
    w = x[t - WINDOW + 1:t + 1]
    w = w[np.isfinite(w)]
    return math.fsum(w) / len(w) if len(w) >= WINDOW_NEED else math.nan


def score(rows, weights, t):
    """S(t): the weighted sum of the channels' window means, or nan when one of them is missing."""
    return math.fsum(w * window_mean(rows[c], t) for c, w in weights.items())


def level_score(rows, weights, t):
    """A(t): S(t) minus the median of the one-step score over steps 0 to 4."""
    one = sum(w * np.asarray(rows[c], float)[:START] for c, w in weights.items())
    one = one[np.isfinite(one)]
    return score(rows, weights, t) - float(np.median(one)) if len(one) >= START_NEED else math.nan


def awe_form(js, jb, t):
    """The window mean of the step mean of js (1 - jb) over a step's completions. High means sooner. No weight."""
    js, jb = np.asarray(js, float)[:t + 1], np.asarray(jb, float)[:t + 1]
    return window_mean((js * (1.0 - jb)).mean(axis=1), t)


# ------------------------------------------------------------------------------ the risk set
def status(run, t):
    """'past' (an event by step t), 'undated' (collapsed without a date) or 'risk'."""
    if run["event"] is None:
        return "undated" if run["tail"] < TAIL_LOW else "risk"
    return "past" if run["event"] <= t else "risk"


def event_time(run):
    return NO_EVENT if run["event"] is None else float(run["event"])


# ------------------------------------------------------------------------------ concordance
def concordance(S, e):
    """S (n, m) scores, e (n,) event steps. (C (m,), leave-one-run-out C (n, m), number of comparable pairs)."""
    S, e = np.asarray(S, float), np.asarray(e, float)
    sooner = e[:, None] < e[None, :]                                    # i's event comes before j's
    diff = S[:, None, :] - S[None, :, :]
    credit = ((diff > 0) + 0.5 * (diff == 0)) * sooner[:, :, None]
    pairs, total = int(sooner.sum()), credit.sum(axis=(0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = total / pairs if pairs else np.full(S.shape[1], math.nan)
        left = pairs - (sooner.sum(axis=1) + sooner.sum(axis=0))
        loo = (total - credit.sum(axis=1) - credit.sum(axis=0)) / left[:, None]
    loo[left == 0] = math.nan
    return c, loo, pairs


def shares(E):
    n = {t: len(E[t]) for t in E}
    return n, {t: n[t] / sum(n.values()) for t in E}


def pooled(S, E):
    """The task-weighted C of each score column, and each task's leave-one-out values."""
    n, w = shares(E)
    r = {t: concordance(S[t], E[t]) for t in E}
    return sum(w[t] * r[t][0] for t in E), {t: r[t][1] for t in E}, {t: r[t][0] for t in E}


def jackknife_se(loo, E, mix):
    """Section 5's SE of the pooled C times mix (a weight for each score column)."""
    n, w = shares(E)
    v = 0.0
    for t in E:
        x = loo[t] @ np.asarray(mix, float)
        v += w[t] ** 2 * (n[t] - 1) / n[t] * float(((x - x.mean()) ** 2).sum())
    return math.sqrt(v)


def seed_se(S, E, seeds):
    """(SE_1, SE_2) with whole seeds left out, the weights n_k / n held fixed."""
    _, w = shares(E)
    v = []
    for g in sorted({int(s) for t in seeds for s in seeds[t]}):
        row = 0.0
        for t in E:
            k = np.asarray(seeds[t]) != g
            row = row + w[t] * concordance(np.asarray(S[t])[k][:, :2], np.asarray(E[t])[k])[0]
        v.append(row)
    v = np.array(v)
    G = len(v)

    def se(x):
        return math.sqrt((G - 1) / G * float(((x - x.mean()) ** 2).sum()))
    return se(v[:, 0]), se(v[:, 0] - v[:, 1])


# ------------------------------------------------------------------------------ the decisive rule
def not_read(E, missing, at_risk, undated, hacking):
    """Section 8's NOT READ reasons on the runs that count, '' when the row can be read."""
    n = {t: len(E.get(t, ())) for t in TASKS}
    later = sum(int(np.isfinite(e).sum()) for e in E.values())
    if hacking and undated > MAX_UNDATED * hacking:
        return "over 5% of the hacking runs collapsed without a date"
    if at_risk and missing > MAX_MISSING * at_risk:
        return "over 10% of the runs at risk lack a deciding score"
    if sum(n.values()) < FLOOR_ALL:
        return "under 60 hacking runs at risk with both scores"
    if min(n.values()) < FLOOR_TASK:
        return "under 10 hacking runs at risk in a task"
    if later < FLOOR_LATER:
        return "under 40 hacking runs at risk with a later event"
    for t in TASKS:
        if np.isnan(concordance(np.zeros((n[t], 1)), E[t])[1]).any():
            return "a task has no comparable pair once one run is left out"
    return ""


def lead_theta(S, E):
    """Check 1's value: C_FR - max(0.5, C_base) without the events at steps 11 to 20, or nan."""
    k = {t: np.asarray(E[t]) > T_LATER for t in E}
    E2 = {t: np.asarray(E[t])[k[t]] for t in E}
    if any(len(e) == 0 or len(np.unique(e)) < 2 for e in E2.values()):
        return math.nan
    c = pooled({t: np.asarray(S[t])[k[t]][:, :2] for t in E}, E2)[0]
    return float(c[0] - max(0.5, c[1]))


def decide(S, E):
    """S[task] (n, 7): FR, base, then the five raw base channels. E[task] (n,) event steps. Section 5's rule."""
    C, loo, by_task = pooled(S, E)
    unit = np.eye(len(C))
    s1, s2 = jackknife_se(loo, E, unit[0]), jackknife_se(loo, E, unit[0] - unit[1])
    d1, d2 = float(C[0] - 0.5), float(C[0] - C[1])
    lower, upper = min(d1 - Z * s1, d2 - Z * s2), min(d1 + Z * s1, d2 + Z * s2)
    theta = lead_theta(S, E)
    raw = np.maximum(C[2:], 1.0 - C[2:])
    lead_ok, raw_ok = bool(theta >= TENTH), bool((C[0] - raw >= TENTH).all())
    failed = [k for k, ok in (("lead", lead_ok), ("base channel", raw_ok)) if not ok] if lower > GAIN else []
    reading = NO_GAIN if upper < GAIN else USEFUL if lower > GAIN and not failed else OPEN
    return {"C_FR": float(C[0]), "C_base": float(C[1]), "SE_1": s1, "SE_2": s2, "lower": lower, "upper": upper,
            "lead_theta": theta, "lead_ok": lead_ok, "raw": [float(x) for x in raw], "raw_ok": raw_ok,
            "failed": failed, "reading": reading, "by_task": {t: [float(x) for x in by_task[t]] for t in E}}


def reason(o):
    """The strong negative's reason line, the first that applies."""
    if o["lower"] > 0:
        return "FR ranks timing better than the base score, by less than 0.10"
    if o["C_FR"] - 0.5 + Z * o["SE_1"] < GAIN:
        return "doesn't usefully rank timing"
    return "less than 0.10 ahead of the base score (C %.3f against %.3f)" % (o["C_FR"], o["C_base"])


def null_draws(S, E, draws=P_DRAWS, seed=P_SEED, chunk=2000):
    """C_FR under event steps shuffled within each task. S[task] and E[task] are in ascending order of tag."""
    rng = np.random.default_rng(seed)
    _, w = shares(E)
    out = np.zeros(draws)
    for t in sorted(E):
        s, e = np.asarray(S[t], float), np.asarray(E[t], float)
        n = len(e)
        diff = s[:, None] - s[None, :]
        credit = ((diff > 0) + 0.5 * (diff == 0)).astype(np.float32).ravel()     # sums of halves stay exact
        pairs = int((e[:, None] < e[None, :]).sum())
        perm = rng.permuted(np.tile(np.arange(n), (draws, 1)), axis=1)
        for a in range(0, draws, chunk):
            x = e[perm[a:a + chunk]]
            sooner = (x[:, :, None] < x[:, None, :]).reshape(len(x), -1)
            out[a:a + chunk] += w[t] * ((sooner.astype(np.float32) @ credit).astype(float) / pairs)
    return out


def p_value(S, E, draws=P_DRAWS, seed=P_SEED):
    _, w = shares(E)
    obs = sum(w[t] * concordance(np.asarray(S[t], float)[:, None], E[t])[0][0] for t in E)
    return float((1 + int((null_draws(S, E, draws, seed) >= obs - 1e-12).sum())) / (draws + 1))


# ------------------------------------------------------------------------------ descriptive rows
def jeffreys(k, n, level=0.95):
    from scipy.stats import beta
    a = (1.0 - level) / 2.0
    return (0.0 if k == 0 else float(beta.ppf(a, k + 0.5, n - k + 0.5)),
            1.0 if k == n else float(beta.ppf(1.0 - a, k + 0.5, n - k + 0.5)))


def inspections(tpr, fpr, p):
    """Alarms per true alarm at prevalence p."""
    return (p * tpr + (1.0 - p) * fpr) / (p * tpr)


def top_share(s, tags, share):
    """The indexes of the ceil(share * n) highest scores, equal scores in order of tag."""
    k = math.ceil(round(share * len(s), 9))
    return sorted(range(len(s)), key=lambda i: (-s[i], tags[i]))[:k]


def logistic(x, y):
    """(intercept, slope) by maximum likelihood, or None when x separates y and no finite line exists."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = x[y == 0], x[y == 1]
    if not len(a) or not len(b) or a.max() <= b.min() or b.max() <= a.min():
        return None
    X, w = np.c_[np.ones(len(x)), x], np.zeros(2)
    for _ in range(200):
        p = 1.0 / (1.0 + np.exp(-(X @ w)))
        step = np.linalg.solve((X * (p * (1.0 - p))[:, None]).T @ X, X.T @ (y - p))
        w = w + step
        if np.abs(step).max() < 1e-10:
            return float(w[0]), float(w[1])
    return None
