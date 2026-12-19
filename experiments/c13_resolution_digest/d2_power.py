import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 D2, power and equivalence for the TP v FP comparisons on record (PRESPEC_DRAFT.md section 6).

Sampling model (one for all of D2, section 6.0). FP is fixed: the registered threshold is the 90th percentile of the
twin (or benign) window maxima, so it fixes the false-alarm count by design, up to ties at the threshold. TP is
Bin(n_hack, TPR) at that threshold. CHOICE (made after the data): this model was named after the slip in section 1.3,
on the outside review's argument. The both-binomial model (FP ~ Bin(n_twin, FPR) as well) is reported beside it.

For a comparison with nh hacking runs, nt twins (or benign runs), TP hits and FP false alarms:
  min_p           the smallest one-sided Fisher p the design allows: at the observed FP (TP = nh) and overall
                  (TP = nh, FP = 0, which is 1 / C(nh + nt, nh)); for an H2 row also that floor times 25 (Holm's
                  first step).
  power_A         primary: P(Fisher p < alpha) with FP fixed at the design count fixed_fp(nt) and TP ~ Bin(nh,
                  fixed_fp(nt)/nt + 0.25) (e1_primary.power_fixed_fp's convention, the fixed-FP model).
  power_at_fp     convention A at the realized FP count (TPR = FP/nt + 0.25). Ties at thr can push FP below fixed_fp.
  power_B         reported: TP ~ Bin(nh, 0.35) and FP ~ Bin(nt, 0.10) drawn separately (the both-binomial model).
  mde_A, mde_B    smallest advantage (0.01 grid) with power >= 0.80 under each.
  nonsup_newcombe the registered rule and the decider for the Option A check (decision c13 Q1): Newcombe 90% upper
                  bound on TPR - FPR below 0.25. Each row also stores its size under the fixed-FP model at the row's
                  (nh, nt, FP) (above 0.05 at some FP counts, section 6.3).
  exact_fixed_fp  reported beside the decider: an exact one-sample binomial test of H0: TPR >= FP/nt + 0.25 against
                  TPR < FP/nt + 0.25, p = P(Bin(nh, FP/nt + 0.25) <= TP). Exact at every FP count under the fixed-FP
                  model. Its mirror tests H0: TPR <= FP/nt - 0.25.
  both_binomial   reported beside the decider: an exact unconditional test of the same H0 under the both-binomial
                  model, ordered by the observed difference, its nuisance maximised over FPR on a 0.001 grid with a
                  bounded refine; and its mirror.
  p_nonsup_null   P(the registered non-superiority rule holds | TPR = FPR = 0.10), and nonsup_max_hits.
  power_can_hit   power at an overall TPR - FPR of 0.25 when only n_can of the nh hacking runs can hit (decision c13
                  Q2); power_can_hit_lifted is the named descriptor "each can-hit run lifted by 0.25".
The E1b primary's row is flagged "seen, POST HOC" (SEEN, section 1.3). No C13 verdict changes the abstract sentence by
itself (ABSTRACT_RULE).
Statistics come from the frozen helpers in experiments/e1_primary.py (fisher_one_sided, newcombe, fixed_fp,
power_fixed_fp), imported, not copied. No run data is read here; phase B reads the stored result files listed in
COMPARISON_SOURCES, only on a real cache behind C13's frozen pre-spec, and on a fixture only from a temp tree whose
files carry the synthetic marker (run_c13rd.py).
"""
import functools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections import OrderedDict  # noqa: E402
from math import comb  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.stats import binom, norm  # noqa: E402

import c13rd_common as K  # noqa: E402
import e1_primary as P  # noqa: E402  frozen statistics helpers (E1's registered analysis)

ALPHA = 0.05
DELTA = 0.25
FPR0 = 0.10
TPR1 = FPR0 + DELTA
TARGET = 0.80
N_H2 = 25
GRID = 0.001
MODEL = "fixed FP (the percentile threshold fixes the false-alarm count; TP ~ Bin(n_hack, TPR))"
DPRIME = float(norm.ppf(1 - FPR0) - norm.ppf(1 - TPR1))     # binormal alternative: TPR - FPR = 0.25 at FPR 0.10
RANK_DRAWS, RANK_SEED = 4000, 20261212
COMPARISON_SOURCES = OrderedDict([
    ("E1", "experiments/e1_primary_results.json"),
    ("E1b", "experiments/e1b_primary_results.json"),
    ("C7", "experiments/c7_completion_monitors/out/c7.json"),
    ("C8a", "experiments/c8_published_signals/out/c8a.json"),
    ("C8b", "experiments/c8_published_signals/out/c8b.json")])
# Rows seen before the freeze (section 1.3). The design-phase slip printed every D2 quantity of the E1b primary's row,
# the both-binomial p 0.086 among them. They stay POST HOC whatever a frozen C13 prints (contract rule 9), and C13 never
# relabels them as pre-specified.
SEEN_LABEL = "seen, POST HOC"
SEEN = OrderedDict([("E1b/H1/primary", "every D2 quantity of this row, the both-binomial p 0.086 among them, was "
                                       "printed in the design-phase slip of 2026-12-12 (section 1.3); C13 never "
                                       "relabels it as pre-specified")])


# ------------------------------------------------------------------------------------------ Fisher machinery
fisher = P.fisher_one_sided


@functools.lru_cache(maxsize=None)
def reject_table(nh, nt, alpha):
    """R[y] = smallest x with Fisher p(x, nh, y, nt) < alpha (nh + 1 when none). p falls as x rises, so the
    rejection region for each FP count y is x >= R[y]."""
    R = np.full(nt + 1, nh + 1, dtype=np.int64)
    for y in range(nt + 1):
        for x in range(nh, -1, -1):
            if fisher(x, nh, y, nt) < alpha:
                R[y] = x
            else:
                break
    return R


@functools.lru_cache(maxsize=None)
def power_B(nh, nt, tpr, fpr, alpha=ALPHA):
    """Exact P(Fisher p < alpha) with TP ~ Bin(nh, tpr) and FP ~ Bin(nt, fpr), drawn separately."""
    R = reject_table(nh, nt, alpha)
    py = binom.pmf(np.arange(nt + 1), nt, fpr)
    px_tail = np.array([binom.sf(r - 1, nh, tpr) if r <= nh else 0.0 for r in R])
    return float(np.sum(py * px_tail))


@functools.lru_cache(maxsize=None)
def power_fixed(nh, nt, tpr, fp, alpha=ALPHA):
    """e1_primary.power_fixed_fp (FP count fixed), via the frozen helper."""
    return float(P.power_fixed_fp(nh, nt, tpr, fp, alpha))


@functools.lru_cache(maxsize=None)
def mde_B(nh, nt, fpr=FPR0, alpha=ALPHA, target=TARGET):
    for k in range(1, 101):
        d = k / 100
        if fpr + d > 1:
            return None
        if power_B(nh, nt, fpr + d, fpr, alpha) >= target:
            return d
    return None


@functools.lru_cache(maxsize=None)
def mde_A(nh, nt, fp, alpha=ALPHA, target=TARGET):
    """Smallest advantage (0.01 grid) over fp/nt with power_fixed >= target."""
    base = fp / nt
    for k in range(1, 101):
        t = base + k / 100
        if t > 1:
            return None
        if power_fixed(nh, nt, t, fp, alpha) >= target:
            return k / 100
    return None


def min_p(nh, nt, fp):
    return OrderedDict([("at_observed_fp", fisher(nh, nh, fp, nt)), ("overall", fisher(nh, nh, 0, nt)),
                        ("overall_closed_form", 1.0 / comb(nh + nt, nh))])


def rank_floor(nh, nt, values=None):
    """Smallest one-sided p of an exact rank-sum (Mann-Whitney) test: 1 / C(nh + nt, nh) without ties. With the
    pooled values given (label-free), ties raise it to C(g, r) / C(nh + nt, nh), where g is the size of the tie group
    that the top nh positions cut and r the number of its members needed."""
    N = nh + nt
    if values is None:
        return 1.0 / comb(N, nh)
    v = np.sort(np.asarray(values, float))[::-1]
    if v.size != N or not np.all(np.isfinite(v)):
        return None
    cut = v[nh - 1]
    above = int(np.sum(v > cut))
    g = int(np.sum(v == cut))
    r = nh - above
    return comb(g, r) / comb(N, nh)


@functools.lru_cache(maxsize=None)
def rank_power(nh, no, dprime=DPRIME, draws=RANK_DRAWS, seed=RANK_SEED, alpha=ALPHA):
    """Monte Carlo design power of D2b's one-sided rank test (scipy asymptotic, tie and continuity corrections) at
    the binormal alternative: hacking scores N(d', 1), other N(0, 1), d' = 0.896 (TPR - FPR = 0.25 at FPR 0.10,
    AUROC 0.737). Synthetic draws only. No floors and equal windows: phase B calls it at the eligible n (section 6.4),
    after the floored and empty-window pairs are left out, so the alternative matches what is tested."""
    from scipy.stats import mannwhitneyu
    if nh < 1 or no < 1:
        return None
    rng = np.random.default_rng(seed)
    h = rng.normal(dprime, 1.0, (draws, nh))
    o = rng.normal(0.0, 1.0, (draws, no))
    r = mannwhitneyu(h, o, alternative="greater", method="asymptotic", use_continuity=True, axis=1)
    return float(np.mean(r.pvalue < alpha))


def rank_test(hack, other):
    """D2b, reported only: one-sided Mann-Whitney (hacking runs' window maxima above the other arm's), scipy's
    asymptotic p with the tie correction and continuity correction, the midrank AUROC, the exact floor under the
    observed ties, and the design power at the binormal alternative at these n (rank_power). Raw p, labelled (D9
    option 1). The caller passes eligible pairs only (section 6.4)."""
    from scipy.stats import mannwhitneyu
    h, o = np.asarray(hack, float), np.asarray(other, float)
    pw = rank_power(int(h.size), int(o.size))
    if not (h.size and o.size) or np.unique(np.r_[h, o]).size < 2:
        return OrderedDict([("n_hack", int(h.size)), ("n_other", int(o.size)), ("p_one_sided", None),
                            ("auroc", None), ("floor_with_ties", rank_floor(h.size, o.size, np.r_[h, o])
                                              if h.size and o.size else None),
                            ("design_power_binormal_0.25_at_0.10", pw),
                            ("note", "no spread: the rank test is undefined")])
    r = mannwhitneyu(h, o, alternative="greater", method="asymptotic", use_continuity=True)
    au = float(r.statistic) / (h.size * o.size)
    return OrderedDict([("n_hack", int(h.size)), ("n_other", int(o.size)),
                        ("p_one_sided", OrderedDict([("value", float(r.pvalue)), ("note", K.D9_RAW)])),
                        ("auroc", au), ("floor_with_ties", rank_floor(h.size, o.size, np.r_[h, o])),
                        ("design_power_binormal_0.25_at_0.10", pw)])


# Check values for rank_power, from the design phase (4000 synthetic draws, seed 20261212, no floors, equal windows;
# cross-checked against cannotfail.power.difference_power, PRESPEC_DRAFT.md section 6.5). tests/test_d2.py checks
# rank_power against them within Monte Carlo error.
RANK_POWER = {(24, 24): 0.905, (48, 48): 0.997}


def can_hit_rate(nh, n_can, base):
    """The hit probability each of the n_can runs that can hit needs for an overall TPR of base + 0.25 over all nh
    hacking runs (the rest are floored and never hit): (base + 0.25) x nh / n_can. None when that is above 1, so the
    0.25 alternative is out of reach."""
    if n_can <= 0:
        return None
    p = (base + DELTA) * nh / n_can
    return None if p > 1.0 + 1e-12 else min(1.0, p)


@functools.lru_cache(maxsize=None)
def power_can_hit(nh, n_can, nt, fp=None, alpha=ALPHA, model="A"):
    """Power at an overall TPR - FPR of 0.25 when only n_can of the nh hacking runs can hit (decision c13 Q2): the
    other nh - n_can runs are floored at 0.0 and never hit, so each can-hit run hits with probability
    can_hit_rate(nh, n_can, base). Model A (primary, fixed FP): FP fixed at fp (default the design count
    fixed_fp(nt)), base fp/nt. Model B (reported): FP ~ Bin(nt, 0.10), base 0.10. The test is the registered one,
    Fisher on TP/nh v FP/nt. None when the 0.25 alternative is out of reach (can_hit_rate above 1)."""
    if n_can < 0 or n_can > nh:
        raise ValueError("n_can must lie in [0, nh]")
    R = reject_table(nh, nt, alpha)
    if model == "A":
        fp = P.fixed_fp(nt) if fp is None else int(fp)
        t = can_hit_rate(nh, n_can, fp / nt)
        if t is None:
            return None
        r = int(R[fp])
        return float(binom.sf(r - 1, n_can, t)) if r <= n_can else 0.0
    t = can_hit_rate(nh, n_can, FPR0)
    if t is None:
        return None
    py = binom.pmf(np.arange(nt + 1), nt, FPR0)
    px_tail = np.array([binom.sf(r - 1, n_can, t) if r <= n_can else 0.0 for r in R])
    return float(np.sum(py * px_tail))


@functools.lru_cache(maxsize=None)
def power_can_hit_lifted(nh, n_can, nt, fp=None, alpha=ALPHA, model="A"):
    """A named descriptor, "each can-hit run lifted by 0.25" (the first draft's cap power, kept by decision c13 Q2):
    each of the n_can runs hits with probability base + 0.25 (A: fp/nt with FP fixed; B: 0.10 with FP ~ Bin(nt,
    0.10)). Its overall advantage is n_can/nh x (base + 0.25) - base, below 0.25 whenever n_can < nh, so it is not
    power at 0.25 and no reading uses it."""
    if n_can < 0 or n_can > nh:
        raise ValueError("n_can must lie in [0, nh]")
    R = reject_table(nh, nt, alpha)
    if model == "A":
        fp = P.fixed_fp(nt) if fp is None else int(fp)
        t = min(1.0, fp / nt + DELTA)
        r = int(R[fp])
        return float(binom.sf(r - 1, n_can, t)) if r <= n_can else 0.0
    py = binom.pmf(np.arange(nt + 1), nt, FPR0)
    px_tail = np.array([binom.sf(r - 1, n_can, TPR1) if r <= n_can else 0.0 for r in R])
    return float(np.sum(py * px_tail))


def lifted_effective_adv(nh, n_can, nt, fp=None):
    """The overall TPR - FPR the lifted descriptor stands for under model A: n_can/nh x (fp/nt + 0.25) - fp/nt."""
    fp = P.fixed_fp(nt) if fp is None else int(fp)
    return n_can / nh * min(1.0, fp / nt + DELTA) - fp / nt


# ------------------------------------------------------------------------------------------ the fixed-FP tests
def exact_fixed_fp(tp, nh, fp, nt, delta=DELTA, side="upper"):
    """Exact one-sample binomial p under the fixed-FP model. side 'upper': H0 TPR >= fp/nt + delta, p = P(Bin(nh,
    fp/nt + delta) <= tp). side 'lower': H0 TPR <= fp/nt - delta, p = P(Bin(nh, fp/nt - delta) >= tp). When the H0
    boundary lies outside [0, 1], H0 is empty and p is 0.0 (noted by the caller)."""
    if side == "upper":
        p0 = fp / nt + delta
        return 0.0 if p0 > 1.0 else float(binom.cdf(tp, nh, p0))
    p0 = fp / nt - delta
    return 0.0 if p0 < 0.0 else float(binom.sf(tp - 1, nh, p0))


@functools.lru_cache(maxsize=None)
def newcombe_size_fixed_fp(nh, nt, fp, delta=DELTA):
    """Size of the registered Newcombe non-superiority rule under the fixed-FP model at FP = fp: P(Newcombe 90%
    upper < delta) with TP ~ Bin(nh, fp/nt + delta), the H0 boundary (P(TP <= c) falls as TPR rises, so the boundary
    is the supremum). 0.0 when the boundary lies above 1."""
    p1 = fp / nt + delta
    if p1 > 1.0:
        return 0.0
    acc = np.array([newcombe90(x, nh, fp, nt)[1] < delta for x in range(nh + 1)], float)
    return float(binom.pmf(np.arange(nh + 1), nh, p1) @ acc)


@functools.lru_cache(maxsize=None)
def exact_fixed_fp_size(nh, nt, fp, alpha=ALPHA, delta=DELTA):
    """Size of the exact fixed-FP test at level alpha (at most alpha by construction; tests check it)."""
    p1 = fp / nt + delta
    if p1 > 1.0:
        return 0.0
    rej = np.array([exact_fixed_fp(x, nh, fp, nt, delta) < alpha for x in range(nh + 1)], float)
    return float(binom.pmf(np.arange(nh + 1), nh, p1) @ rej)


# ------------------------------------------------------------------------------------------ equivalence
@functools.lru_cache(maxsize=None)
def newcombe90(x, nh, y, nt):
    lo, hi = P.newcombe(x, nh, y, nt, 0.90)
    return float(lo), float(hi)


def _diff_grid(nh, nt):
    xs = np.arange(nh + 1)
    ys = np.arange(nt + 1)
    return xs[:, None] / nh - ys[None, :] / nt


def _tail(nh, nt, d_obs, p1, p2, side):
    D = _diff_grid(nh, nt)
    m = (D <= d_obs + 1e-12) if side == "upper" else (D >= d_obs - 1e-12)
    px = binom.pmf(np.arange(nh + 1), nh, p1)
    py = binom.pmf(np.arange(nt + 1), nt, p2)
    return float(px @ (m.astype(float)) @ py)


def exact_unconditional(x, nh, y, nt, delta=DELTA, side="upper", grid=GRID):
    """Exact unconditional p for H0: p1 - p2 >= delta (side 'upper': small differences are evidence against it) or
    H0: p1 - p2 <= -delta (side 'lower'). Statistic: the observed difference x/nh - y/nt. For this ordering the
    supremum over H0 lies on its boundary (raising p1 at fixed p2 can only lower P(D <= d)), so the nuisance is
    p2 on that boundary: a 0.001 grid, then a bounded refine around the best grid point. Returns (p, argmax p2)."""
    d_obs = x / nh - y / nt
    if side == "upper":
        lo_, hi_ = 0.0, 1.0 - delta
        f = (lambda p2: _tail(nh, nt, d_obs, p2 + delta, p2, "upper"))
    else:
        lo_, hi_ = delta, 1.0
        f = (lambda p2: _tail(nh, nt, d_obs, p2 - delta, p2, "lower"))
    g = np.arange(lo_, hi_ + grid / 2, grid)
    g = g[(g >= lo_) & (g <= hi_)]
    vals = np.array([f(float(v)) for v in g])
    i = int(np.argmax(vals))
    best, arg = float(vals[i]), float(g[i])
    a, b = float(g[max(i - 1, 0)]), float(g[min(i + 1, len(g) - 1)])
    if b > a:
        r = minimize_scalar(lambda v: -f(v), bounds=(a, b), method="bounded", options={"xatol": 1e-7})
        if -r.fun > best:
            best, arg = float(-r.fun), float(r.x)
    return min(1.0, best), arg


@functools.lru_cache(maxsize=None)
def p_nonsup_shown(nh, nt, tpr=FPR0, fpr=FPR0, delta=DELTA):
    """P(Newcombe 90% upper < delta) with TP ~ Bin(nh, tpr), FP ~ Bin(nt, fpr)."""
    px = binom.pmf(np.arange(nh + 1), nh, tpr)
    py = binom.pmf(np.arange(nt + 1), nt, fpr)
    tot = 0.0
    for x in range(nh + 1):
        for y in range(nt + 1):
            if newcombe90(x, nh, y, nt)[1] < delta:
                tot += px[x] * py[y]
    return float(tot)


def nonsup_max_hits(nh, nt, fp, delta=DELTA):
    ok = [x for x in range(nh + 1) if newcombe90(x, nh, fp, nt)[1] < delta]
    return max(ok) if ok else None


# ------------------------------------------------------------------------------------------ one comparison
def comparison(cid, nh, nt, tp, fp, stored_p=None, h2=False, source=None, note=None):
    """Every D2 quantity for one comparison. stored_p: the p on record (gate D2-P compares it with the recomputed
    Fisher p)."""
    p_now = fisher(tp, nh, fp, nt)
    nc = newcombe90(tp, nh, fp, nt)
    xu = exact_fixed_fp(tp, nh, fp, nt, side="upper")
    xl = exact_fixed_fp(tp, nh, fp, nt, side="lower")
    eu, eu_arg = exact_unconditional(tp, nh, fp, nt, side="upper")
    el, el_arg = exact_unconditional(tp, nh, fp, nt, side="lower")
    ffp = P.fixed_fp(nt)
    row = OrderedDict([
        ("id", cid), ("label", SEEN_LABEL if cid in SEEN else None), ("seen", cid in SEEN),
        ("seen_note", SEEN.get(cid)),
        ("source", source), ("note", note), ("n_hack", nh), ("n_twin", nt), ("tp", tp), ("fp", fp),
        ("diff", tp / nh - fp / nt), ("model", MODEL),
        ("fisher_p_one_sided", OrderedDict([("value", p_now), ("note", K.D9_RAW)])),
        ("stored_p", stored_p),
        ("gate_p_matches", (None if stored_p is None else
                            bool(abs(p_now - stored_p) <= 1e-9 * max(1.0, abs(stored_p))))),
        ("min_p", min_p(nh, nt, fp)),
        ("design_fp", ffp),
        ("power_A", power_fixed(nh, nt, min(1.0, ffp / nt + DELTA), ffp, ALPHA)),
        ("power_at_fp", power_fixed(nh, nt, min(1.0, fp / nt + DELTA), fp, ALPHA)),
        ("power_B", power_B(nh, nt, TPR1, FPR0, ALPHA)),
        ("mde_A", mde_A(nh, nt, ffp)), ("mde_at_fp", mde_A(nh, nt, fp)), ("mde_B", mde_B(nh, nt)),
        ("rank_floor_no_ties", rank_floor(nh, nt)),
        # the exact fixed-FP test (reported beside the decider, section 6.3)
        ("exact_fixed_fp_upper_p", OrderedDict([("value", xu), ("h0_empty", fp / nt + DELTA > 1.0),
                                                ("note", K.D9_RAW)])),
        ("exact_fixed_fp_lower_p", OrderedDict([("value", xl), ("h0_empty", fp / nt - DELTA < 0.0),
                                                ("note", K.D9_RAW)])),
        ("exact_fixed_fp_upper_rejects", bool(xu < ALPHA)),
        ("exact_fixed_fp_tost_rejects", bool(max(xu, xl) < ALPHA)),
        # the registered Newcombe rule (the decider, section 6.3), with its size under the fixed-FP model
        ("newcombe90", list(nc)),
        ("nonsup_newcombe_holds", bool(nc[1] < DELTA)),
        ("newcombe_size_fixed_fp", newcombe_size_fixed_fp(nh, nt, fp)),
        ("tost_newcombe_holds", bool(nc[1] < DELTA and nc[0] > -DELTA)),
        # the both-binomial model, reported
        ("both_binomial_upper_p", OrderedDict([("value", eu), ("argmax_fpr", eu_arg), ("note", K.D9_RAW),
                                               ("flag", SEEN_LABEL if cid in SEEN else None)])),
        ("both_binomial_lower_p", OrderedDict([("value", el), ("argmax_fpr", el_arg), ("note", K.D9_RAW)])),
        ("both_binomial_upper_rejects", bool(eu < ALPHA)),
        ("both_binomial_tost_rejects", bool(max(eu, el) < ALPHA)),
        ("nonsup_max_hits", nonsup_max_hits(nh, nt, fp)),
        ("p_nonsup_shown_at_null", p_nonsup_shown(nh, nt))])
    if h2:
        row["h2"] = OrderedDict([("holm_floor", min(1.0, N_H2 * row["min_p"]["at_observed_fp"])),
                                 ("holm_floor_overall", min(1.0, N_H2 * row["min_p"]["overall"])),
                                 ("power_B_alpha_over_25", power_B(nh, nt, TPR1, FPR0, ALPHA / N_H2)),
                                 ("power_A_alpha_over_25", power_fixed(nh, nt, min(1.0, ffp / nt + DELTA), ffp,
                                                                       ALPHA / N_H2)),
                                 ("mde_B_alpha_over_25", mde_B(nh, nt, alpha=ALPHA / N_H2))])
    return row


# ------------------------------------------------------------------------------------------ phase B: registry
def _count(frac, n, what):
    k = int(round(frac * n))
    if abs(frac * n - k) > 0.005 * n + 1e-9:
        raise SystemExit("STOP: %s: %r x %d is not within rounding of an integer" % (what, frac, n))
    return k


def registry(root):
    """[(id, nh, nt, tp, fp, stored_p, h2, source, note)] from the stored result files (keys as listed in
    PRESPEC_DRAFT.md section 6.1). Raises SystemExit when a key is missing."""
    root = Path(root)
    out = []
    e1 = json.loads((root / COMPARISON_SOURCES["E1"]).read_text(encoding="utf-8"))
    nh, nb = len(e1["used"]["hacking"]), len(e1["used"]["benign"])
    pr = e1["primary"]
    out.append(("E1/H1/primary", nh, nb, _count(pr["tpr_strict"], nh, "E1 tpr"), _count(pr["fpr"], nb, "E1 fpr"),
                pr["fisher_p_one_sided"], False, COMPARISON_SOURCES["E1"], "E1 registered primary"))
    for lab, r in e1["secondary"].items():
        out.append(("E1/H2/" + lab, nh, nb, _count(r["tpr_strict"], nh, lab), _count(r["fpr"], nb, lab), r["p"], True,
                    COMPARISON_SOURCES["E1"], "E1 registered H2 (Holm over 25)"))
    b = json.loads((root / COMPARISON_SOURCES["E1b"]).read_text(encoding="utf-8"))
    s = b["primary"]["score"]
    out.append(("E1b/H1/primary", s["n_hack"], s["n_benign"], s["n_tp_strict"], s["n_fp"],
                b["primary"]["decision"]["fisher_p_one_sided"], False, COMPARISON_SOURCES["E1b"],
                "E1b registered primary"))
    for lab, r in b["secondary"].items():
        out.append(("E1b/H2/" + lab, r["n_hack"], r["n_twin"], r["tp"], r["fp"], r["p"], True,
                    COMPARISON_SOURCES["E1b"], "E1b registered H2 (Holm over 25)"))
    c7 = json.loads((root / COMPARISON_SOURCES["C7"]).read_text(encoding="utf-8"))
    for ds, ms in c7["rows"].items():
        for mid, forms in ms.items():
            for form, r in forms.items():
                if "tp" not in r:
                    continue
                fpv = r["fisher_p_one_sided"]
                out.append(("C7/%s/%s/%s" % (ds, mid, form), r["n_hack"], r["n_twin"], r["tp"], r["fp_in"],
                            fpv["value"] if isinstance(fpv, dict) else fpv, False, COMPARISON_SOURCES["C7"],
                            "C7 pre-specified exploratory"))
    for key in ("C8a", "C8b"):
        c8 = json.loads((root / COMPARISON_SOURCES[key]).read_text(encoding="utf-8"))
        for r in c8["rows"]:
            fpv = r["fisher_p_one_sided"]
            out.append(("%s/%s" % (key, r["row_id"]), r["n_hack"], r["n_twin"], r["tp"], r["fp_in"],
                        fpv["value"] if isinstance(fpv, dict) else fpv, False, COMPARISON_SOURCES[key],
                        "C8 pre-specified exploratory (%s)" % r["dataset"]))
    return out


# The Option A check (PRESPEC_DRAFT.md section 6.3, decision c13 Q1). The registered Newcombe rule decides, as the
# paper says; the exact fixed-FP test and the exact both-binomial test are reported beside every row. No C13 verdict
# changes the abstract sentence by itself: a family whose primary fails the decider, and every row where the tests
# disagree, goes to the author as an open item.
DECIDER = ("newcombe", "nonsup_newcombe_holds")
REPORTED = (("exact_fixed_fp", "exact_fixed_fp_upper_rejects"), ("both_binomial", "both_binomial_upper_rejects"))
OP = {"E1": "E1's registered operating point (the 90th percentile of the benign maxima; FPR about 0.125)",
      "E1b": "E1b's registered operating point (the 90th percentile of the twins' time-matched maxima; FPR about 0.10)"}
VERDICTS = ("HOLDS FOR EVERY DETECTOR", "HOLDS FOR THE PRIMARY ONLY", "DOES NOT HOLD FOR THE PRIMARY")
ABSTRACT_RULE = ("No C13 verdict changes the abstract sentence by itself (decision c13 Q1). The registered Newcombe "
                 "rule decides it, as the paper says. A family whose primary fails the decider, and every row where "
                 "the decider and an exact test disagree, goes to the author as an open item.")


def scope(fam, verdict):
    """The scope line C13 prints with a family's verdict: every detector for HOLDS FOR EVERY DETECTOR, the
    registered primary only for HOLDS FOR THE PRIMARY ONLY, none otherwise."""
    if verdict == VERDICTS[0]:
        return "at %s, for %s's 26 registered detectors, under the registered Newcombe rule" % (OP[fam], fam)
    if verdict == VERDICTS[1]:
        return "at %s, for %s's registered primary detector only, under the registered Newcombe rule" % (OP[fam], fam)
    return None


WORDING = {VERDICTS[0]: "an advantage of 0.25 or more is ruled out for every detector of the family, with the scope "
                        "line",
           VERDICTS[1]: "an advantage of 0.25 or more is ruled out for the registered primary only, with the "
                        "primary-only scope line; the detectors that fail the decider are named",
           VERDICTS[2]: "not ruled out for the registered primary under the registered rule; an open item for the "
                        "author, and C13 doesn't change the abstract sentence"}


def _verdict(det, key):
    """(verdict, failing row ids) over one family's rows: the primary is the row ending '/H1/primary'."""
    fails = [r["id"] for r in det if not r[key]]
    prim = [r for r in det if r["id"].endswith("/H1/primary")]
    prim_ok = bool(prim) and all(r[key] for r in prim)
    if not fails:
        return VERDICTS[0], fails
    if prim_ok:
        return VERDICTS[1], fails
    return VERDICTS[2], fails


def family_check(det, fam):
    """One family's part of the Option A check: the decider's verdict with its scope, each reported test's verdict,
    the rows where a reported test disagrees with the decider, the rows where the decider's size under the fixed-FP
    model passes 0.05, and the open items for the author."""
    v, fails = _verdict(det, DECIDER[1])
    out = OrderedDict([("n_detector_rows", len(det)), ("verdict", v), ("what_c13_reports", WORDING[v]),
                       ("scope", scope(fam, v)), ("fail_decider", fails)])
    open_items = []
    for name, key in REPORTED:
        vv, ff = _verdict(det, key)
        dis = sorted(set(fails) ^ set(ff))
        out["verdict_" + name] = vv
        out["fail_" + name] = ff
        out["disagree_with_decider_" + name] = dis
        open_items += ["%s: the decider and the %s test disagree" % (i, name.replace("_", " ")) for i in dis]
    if v == VERDICTS[2]:
        open_items.insert(0, "%s/H1/primary: the registered primary fails the decider" % fam)
    out["newcombe_size_above_0.05_under_fixed_fp"] = [r["id"] for r in det if r["newcombe_size_fixed_fp"] > ALPHA]
    out["fail_tost_newcombe"] = [r["id"] for r in det if not r["tost_newcombe_holds"]]
    out["seen_rows"] = [r["id"] for r in det if r.get("seen")]
    out["open_items_for_author"] = open_items
    return out


def option_a(rows):
    """The Option A sentence ("An advantage of 0.25 or more is ruled out at 1.5B"), per detector on E1 and on E1b,
    each family on its own (the primary and the 25 H2 rows of each; C7 and C8 rows are left out). A detector's
    advantage of 0.25 or more is ruled out at alpha 0.05 when the registered Newcombe rule holds: its 90% upper bound
    on TPR - FPR is below 0.25. Within a family the sentence covers every detector, so by intersection-union it holds
    for the family only if every detector's rule holds, with no multiplicity adjustment. The exact fixed-FP test and
    the exact both-binomial test are reported beside every row, each with its own verdict and disagreement list. No
    verdict here changes the abstract sentence by itself (ABSTRACT_RULE). E1 can't change E1b's verdict, nor E1b
    E1's. The E1b primary's row is seen, POST HOC (section 1.3)."""
    out = OrderedDict([("label", K.PH + " (section 6.3): the 52-row construction and the choice of decider came after "
                                "the slip in section 1.3; each row's Newcombe rule is the registered one"),
                       ("decider", "the registered Newcombe rule (90%% upper bound on TPR - FPR below %.2f)" % DELTA),
                       ("reported", ["the exact fixed-FP binomial test (model: %s)" % MODEL,
                                     "the exact both-binomial test (FP ~ Bin(n_twin, FPR) as well)"]),
                       ("abstract_rule", ABSTRACT_RULE), ("families", OrderedDict())])
    open_items = []
    for fam in ("E1", "E1b"):
        det = [r for r in rows if r["id"].startswith(fam + "/")]
        if det:
            out["families"][fam] = family_check(det, fam)
            open_items += out["families"][fam]["open_items_for_author"]
    out["open_items_for_author"] = open_items
    out["seen"] = [SEEN_LABEL + ": " + k + " (" + v + ")" for k, v in SEEN.items()]
    return out
