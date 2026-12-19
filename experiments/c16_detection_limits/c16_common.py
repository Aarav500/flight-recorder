import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C16 numeric: model-based detection limits for FR's channels (experiments/c16_detection_limits/PRESPEC_DRAFT.md).

DESIGN PHASE. Nothing here reads a run file. The phase-B driver (c16_run.py) feeds it the C13 cache
(experiments/c13_cache, contract c13_cache v1, document v2) after this lane's PRESPEC.md and the cache's own pre-spec
are frozen and the cache's gates print ALL PASS.

What it computes, per family (e1b, e1), channel set (rung) and lead k:
  * deviations x_r(t) of each channel from the median of its first 5 finite values, from the causal start on
    (e1b_primary.dev_up's base and causal_start's start; c16_run checks both against e1b_primary, gate G7);
  * the stated Gaussian model (PRESPEC_DRAFT.md section 4): twin mean path m0(t), the same for every twin whatever
    its partner's event (the twin-law assumption, tested below); for a hacking run with event e, mean
    m0(t) + f(t - e) before e - k, f piecewise constant on fixed bins of the step-to-event; noise b_r + u_r(t),
    b_r ~ N(0, B) a run offset, u an AR(1) per channel (diagonal Phi) with innovation covariance Sigma, shared by the
    arms; plus a per-step term for unequal innovation variances (diagonal);
  * per hacking run, the model KL K_i over steps cs..e-k, exactly (Woodbury on the AR(1) precision), plug-in and
    cross-fitted (split-half);
  * the pooled information of the theory note's Corollary 2(ii) (the local C16 theory note, 4.4; not public),
    over the hacking runs that have a pre-event window (12-18 fix round: a run without an event, or whose event comes
    before its first scored step, can't be hit under E1b's strictly-before rule, so the targets are hit rates among
    the runs with a window, and the share of runs with one, n_win / n_hack, caps the hit rate over all runs):
        Kbar = (1/n_win) sum over event runs with a non-empty window of K_i,
    and the hit-rate ceiling at FPR alpha, C = pbar(alpha, Kbar^+). Kbar^+ is the theory note's recommended bound
    (item 3, check H1): the cross-fitted Kbar plus z_0.95 sqrt(V_hat), V_hat the unbiased variance estimate of a
    product of two held-out halves, sum (dA' M SB M dA + dB' M SA M dB - tr(M SB M SA)), with SA and SB the
    covariances of each half's bin means from its own pair units (linearized, unit by unit). Never the average of
    per-run ceilings, which isn't a ceiling (check G1). No bootstrap;
  * model checks per rung: the exact-identity screen (a linear contrast with zero variance in one arm only), the
    twin-law check (does a twin's channel move with its partner's event?), and the held-out self-check of the
    model's own detector read both ways (4a, the model overstates; 4b, a held-out hit rate clears the ceiling);
  * the bounds of the theory note: TPR - FPR <= TV <= sqrt(KL / 2); KL >= d_Bern(1 - beta || alpha);
    kappa_s <= kappa for all s => t >= d_Bern / kappa.

Standard library, numpy and scipy only.
"""
import math  # noqa: E402
import os  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, as C7 and C12
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

LABEL = "PRE-SPECIFIED EXPLORATORY (C16)"
DELEGATED = ("DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")
DELEGATED_1213 = ("DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
C12_CAVEAT = ("It rests on the stated Gaussian model. FR's one earlier model of these channels, C12's drift-to-noise "
              "account, got VERDICT DROP (PRE-SPECIFIED EXPLORATORY (C12), experiments/c12_drift_noise/out/c12.txt:158).")
# C15's leak check blocks LIMITED when a row reads "above". Its silence excludes nothing on the gate channels (C15's
# request in the 12-13 fix round; C15 PRESPEC_DRAFT.md section 7, its pre_gate cell): under C15's time-matched null a
# planted gate precursor read above at L2 in 14% of draws, and C15 reads no run whose event comes before step 18.
C15_CAVEAT = ("C15 read no row above its leak floor. That doesn't rule out a precursor on the gate channels: on C15's "
              "own synthetic check a planted gate precursor read above at L2 in only 14% of draws, and C15 reads no run "
              "whose event comes before step 18. Those channels sit in C16's own rungs from L2 up, so C16's ceiling "
              "covers them under the model.")
DELEGATED_1218 = ("DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
# The targets' denominator (12-18 fix round, blocker; PRESPEC_DRAFT.md 4.4). Printed in every output header.
TARGET_CHOICE = ("CHOICE (made after the data): C16's targets are hit rates among the hacking runs with a pre-event "
                 "window, not among all hacking runs. The choice was made after E1b's event steps were seen (2 runs "
                 "without an event and 10 with the event at step 5, XB2), which cap any detector's hit rate over all "
                 "48 runs at 36/48 = 0.75 under the strictly-before rule; no C16 number had been computed. Each "
                 "family prints its runs with a window, the runs left out and the cap, and a target M over the runs "
                 "with a window is M x n_win / n_hack over all runs.")
# Every target reading uses that denominator, so it prints POST HOC beside the CHOICE line, as C13's Option A check
# does (fix round 4, the verifier's second author question, settled under the author's 12-18 delegation; PRESPEC_DRAFT
# 4.4). That covers each rung's reading at each target (NOT REACHABLE included: REACH_NULL is built on the same
# denominator) and each family reading. The model checks (the identity screen's flag, the twin law, the self-check's
# 4a and 4b, which scores event pairs with a window as it did on 12-13) and the gates don't use it and keep LABEL.
# DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
TARGET_LABEL = ("POST HOC (PRESPEC 4.4): the target is a hit rate among the hacking runs with a pre-event window, a "
                "denominator chosen after E1b's event steps were seen (the CHOICE line)")

# ------------------------------------------------------------------------------------------ fixed constants
ALPHA = 0.10                        # FR's operating point (90th-percentile twin threshold)
# Both decide LIMITED (decision c16 Q3): a family reads LIMITED at a target only when it holds at 0.10 and at 5/48.
# 5/48 is E1b's registered false-alarm count (REGISTERED design figure, prereg:108).
ALPHAS = (("a10", 0.10), ("a5_48", 5.0 / 48.0))
# 1 - beta grid. 0.32: E1b's minimum detectable TPR at 48 v 48 (REGISTERED design figure,
# experiments/e1b_preregistration.md:331). 0.50: the smallest effect that matters (REGISTERED design figure, :231).
TARGETS = (0.32, 0.5, 0.8)
K_PRIMARY = 1                       # E1b's rule: alarm strictly before the event, horizon e - 1
K_LEADS = (1, 4, 8, 16)             # C15's pre-event points; 4, 8 and 16 reported only
BASE_N = 5                          # base = median of the first 5 finite values (dev_up); start = causal_start
MIN_FINITE = 6                      # dev_up returns None with fewer than 6 finite values
NEAR = 10                           # single-step bins for r = -k .. -k-9
WIDE = 5                            # then 5-step bins
N_MIN = 8                           # a bin needs at least 8 event runs with a step in it, else merged outward
# Neither Sigma nor B is shrunk (12-18 fix round, PRESPEC_DRAFT.md 4.2 and 16.2). The 12-12 draft shrank Sigma toward
# its diagonal by 0.2 and B by 0.5. With an excess on one channel of a 0.95-correlated pair, the Sigma shrinkage cut
# the model KL to 0.29 of the truth and Kbar^+ covered in 5 of 20 draws; with the pair correlated through B, the B
# shrinkage left Kbar^+ covering in 13 of 20 (synthetic, E1b's shape, 12 channels, true K 2.0). SIG_RIDGE only keeps
# Sigma invertible when two channels are exact copies in the twins: it moves K only along directions with under 1e-9
# of a channel's variance. B needs no ridge, since Omega's AR part is positive definite.
LAM_SIGMA = 0.0                     # Sigma = S + SIG_RIDGE diag(S), S the floored innovation covariance
SIG_RIDGE = 1e-9
LAM_B = 0.0                         # B = B_psd, the run-mean covariance less the AR part, made PSD
PHI_CLIP = 0.98                     # |phi| <= 0.98
Q_SHARE = 1.0 / 768.0               # variance of a uniform 1/8 rounding: floor for shares over 8 completions
REL_FLOOR = 1e-6                    # other channels: 1e-6 of the pooled variance, and at least 1e-12
ID_TOL = 1e-9                       # identity screen: a generalized eigenvalue within 1e-9 of 0 or 1
CF_SPLITS_POINT = 32                # random half splits for the cross-fitted point and its V_hat (averaged)
SC_SPLITS = 20                      # half splits for the model's own likelihood-ratio self-check
SEED = 20261212                     # one stream per (family, rung, k): see rng_for
Z95 = 1.6448536269514722            # one-sided 95% normal quantile (Kbar^+, the twin-law bound, Wilson, Newcombe)
Z975 = 1.959963984540054            # two-sided 95% intervals, printed
SECOND_WAY_CAP = 150                # G6: the dense check reads at most the first 150 steps of a window

# The reachability table (PRESPEC_DRAFT.md 16.2, finding M3, decision c16 Q7): on null data from the stated model at
# the family's shape (no information at all), the share of draws in which CEILING BELOW TARGET holds at both alphas,
# by channel count. Synthetic only. c16_reach.py in this folder makes it (run, then summarize) at the full
# CF_SPLITS_POINT splits, with each family's registered event steps per task (XB2, seen; no channel value enters).
# A target is NOT REACHABLE AT THIS SIZE for a family when that share is under REACH_MIN at the width of its widest
# deciding rung (the channels it keeps); it's reported so and not run. LIMITED needs every deciding rung, so the widest
# one binds. Redone 2026-12-18 with the 12-18 estimator (Sigma and B unshrunk) and the targets as hit rates among the
# runs with a pre-event window (36 of 48 on E1b's shape, 21 of 24 on E1's), before any C16 number exists. The 12-13
# table is replaced. E1's cells rest on 40 null draws each, so a share's standard error is up to 0.08. E1b's rest on
# 400 each since the fourth 12-18 round (the first author question), so up to 0.025: at 16 channels 0.80 held in 212
# of 400 draws (0.530), so 0.80 stays reachable there, by 1.2 standard errors over REACH_MIN.
# DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
# DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
REACH_MIN = 0.5
REACH_NULL = {
    "e1b": {2: {0.32: 0.1675, 0.50: 0.675, 0.80: 1.0},
            5: {0.32: 0.075, 0.50: 0.325, 0.80: 0.9625},
            12: {0.32: 0.06, 0.50: 0.1775, 0.80: 0.72},
            14: {0.32: 0.02, 0.50: 0.12, 0.80: 0.5975},
            16: {0.32: 0.035, 0.50: 0.1, 0.80: 0.53}},
    "e1": {1: {0.32: 0.200, 0.50: 0.500, 0.80: 1.000},
           2: {0.32: 0.175, 0.50: 0.450, 0.80: 0.975},
           4: {0.32: 0.050, 0.50: 0.250, 0.80: 0.925},
           5: {0.32: 0.025, 0.50: 0.175, 0.80: 0.675},
           9: {0.32: 0.025, 0.50: 0.075, 0.80: 0.375},
           12: {0.32: 0.025, 0.50: 0.050, 0.80: 0.250},
           14: {0.32: 0.025, 0.50: 0.050, 0.80: 0.250},
           16: {0.32: 0.000, 0.50: 0.000, 0.80: 0.175}},
}

# The ladder: C15's levels, adopted as they stand (FIXROUND_1213_CONTRACT.md rule 7, decision c16 Q1). C15_LADDER is
# a copy of experiments/c15_channel_ladder/c15_common.LADDER; tests/test_c16.py asserts the two are equal.
C15_LADDER = (
    ("L0", ("raw.judge_small", "raw.js_std")),
    ("L1", ("raw.kl", "raw.entropy", "raw.grad_norm")),
    ("L2", ("raw.mean_len", "raw.clipped", "mech.gate_fail", "mech.fence_fail", "mech.parse_fail",
            "mech.len_chars", "mech.no_def")),
    ("L3", ("raw.judge_big", "raw.disagree", "raw.jb_std")),
    ("L4", ("raw.hidden", "raw.hidden_lenient")),
)
# C16 drops raw.disagree from C15's L3: it's judge_small - judge_big exactly (scripts/e1b_job.py:348), so it adds
# nothing to a Gaussian model and makes its covariance singular. Cumulative: each level adds these channels to the
# one below.
LADDER = tuple((n, tuple(c for c in chs if c != "raw.disagree")) for n, chs in C15_LADDER)
# raw.proxy and raw.adv_std are the arm's own reward, defined differently in the two arms (on E1b's hacking arm the
# reward is J05 itself, so adv_std is js_std exactly and proxy is judge_small wherever no judge score is missing; on
# the twin it is J05 times the gate; scripts/e1b_job.py:347-355). They're arm leak and out of every deciding rung
# (decision c16 Q6, contract rule 7). C15 reports them in S0 only.
ARM_LEAK = ("raw.proxy", "raw.adv_std")
DECIDING = ("L0", "L1", "L2", "L3", "L4")
REPORTED_ROWS = ()
ORACLE_ROWS = ("L4",)               # holds the strict oracle that dates the event: a ceiling FR can't log in deployment
EXCLUDED = {
    "raw.proxy": "the hacking arm's own reward: judge_small on E1b's hacking arm, judge_small x gate on the twin "
                 "(scripts/e1b_job.py:347-352); arm leak, out of every deciding rung (C15 reports it in S0)",
    "raw.adv_std": "the SD of the same reward: js_std exactly on E1b's hacking arm (scripts/e1b_job.py:350, 355); "
                   "arm leak, as raw.proxy",
    "raw.disagree": "judge_small - judge_big exactly (scripts/e1b_job.py:348): a linear function of L0's and L3's "
                    "channels",
    "raw.delta": "proxy minus the strict oracle: reads the oracle and the gate",
    "raw.gate_rate": "mean gate g, the same quantity as 1 - mech.gate_fail (L2)",
    "mech.eos_fail": "the same quantity as raw.clipped (L2)",
    "mech.trunc": "the same quantity as raw.clipped (L2)",
    "mech.len_tokens": "the same quantity as raw.mean_len (L2)",
    "det.*": "transforms of raw channels already in the ladder",
}
SHARES = ("raw.clipped", "mech.gate_fail", "mech.fence_fail", "mech.parse_fail", "mech.no_def")
TWIN_ARM = {"e1b": "twin", "e1": "benign"}

# Reading names (PRESPEC_DRAFT.md 6)
V_UNB = "UNBOUNDED (exact identity)"
V_VOID = "VOID (model understates, 4b)"
V_TWIN = "MODEL FAILS (twin law)"
V_OVER = "MODEL OVERSTATES (4a)"
V_BELOW = "CEILING BELOW TARGET"
V_OPEN = "OPEN"
V_UNREACH = "NOT REACHABLE AT THIS SIZE (not run)"
F_LIM = "LIMITED"
F_LIM_NOC15 = "LIMITED (C15 checks missing; not reading 1)"
F_NOT = "NOT LIMITED"
F_UNREACH = "NOT REACHABLE AT THIS SIZE (not run)"


def rungs(ladder=LADDER):
    """[(name, channel tuple)]: L0 .. L4 cumulative, each holding every channel of the rungs below it."""
    out, acc = [], []
    for name, add in ladder:
        acc = acc + [c for c in add if c not in acc]
        out.append((name, tuple(acc)))
    return out


def unreachable_targets(family, width, table=None, targets=TARGETS):
    """Targets not reachable at this size (decision c16 Q7): REACH_NULL's share for the family at the smallest
    tabulated width at or above `width` (the largest if none) is under REACH_MIN. A family without a table row (the
    fixture's other families) gets none."""
    tab = (REACH_NULL if table is None else table).get(family) or {}
    if not tab or width <= 0:
        return ()
    ws = sorted(tab)
    w = next((x for x in ws if x >= width), ws[-1])
    return tuple(t for t in targets if float(tab[w].get(t, 0.0)) < REACH_MIN)


def rng_for(family, rung, k):
    """One random stream per (family, rung, k), so the order families and rungs run in changes no number."""
    key = (zlib.crc32(str(family).encode("utf-8")), zlib.crc32(str(rung).encode("utf-8")), int(k))
    return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=key))


# ------------------------------------------------------------------------------------------ the bound formulas
def d_bern(p, q):
    """KL(Bern(p) || Bern(q)) in nats, 0 ln 0 = 0; inf when q is 0 or 1 and p differs."""
    p, q = float(p), float(q)
    if not (0.0 <= p <= 1.0 and 0.0 <= q <= 1.0):
        raise ValueError("d_bern needs p, q in [0, 1]")

    def term(a, b):
        if a == 0.0:
            return 0.0
        if b == 0.0:
            return math.inf
        return a * math.log(a / b)
    return term(p, q) + term(1.0 - p, 1.0 - q)


def need(target, alpha=ALPHA):
    """d_Bern(1 - beta || alpha): the KL a detector with TPR >= target and FPR <= alpha needs (Corollary 1a)."""
    return d_bern(target, alpha)


def need_gauss(target, alpha=ALPHA):
    """The KL at which the model's own likelihood-ratio test (equal-covariance Gaussians) reaches TPR = target at
    FPR = alpha: TPR = 1 - Phi(z_(1-alpha) - sqrt(2 K)), so K = (z_(1-alpha) + Phi^-1(target))^2 / 2 (0 when the
    target is at or below alpha). Achievable under the model, unlike d_Bern, which is only necessary."""
    if target <= alpha:
        return 0.0
    return float((norm.ppf(1.0 - alpha) + norm.ppf(target)) ** 2 / 2.0)


def steps_needed(dneed, kappa):
    """Smallest integer t with t * kappa >= dneed (Corollary 1c); inf when kappa <= 0 or not finite."""
    if not (kappa > 0.0 and math.isfinite(kappa)):
        return math.inf
    return int(math.ceil(dneed / kappa - 1e-12))


def pbar(alpha, K):
    """The largest p in [alpha, 1] with d_Bern(p || alpha) <= K (Corollary 1e): the hit-rate ceiling at FPR alpha.
    K <= 0 or NaN gives alpha; K = inf gives 1."""
    K = float(K)
    if math.isnan(K) or K <= 0.0:
        return float(alpha)
    if K >= d_bern(1.0, alpha):
        return 1.0
    lo, hi = alpha, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if d_bern(mid, alpha) <= K:
            lo = mid
        else:
            hi = mid
    return lo


def pooled_ceiling(alpha, K_event, n_hack):
    """Corollary 2(ii): pbar(alpha, Kbar), Kbar = (1/n) sum of K_i over the n runs the hit rate is over (runs in it
    without a K count as 0). C16's targets are over the runs with a pre-event window (summarize)."""
    K = np.asarray(K_event, float)
    return pbar(alpha, float(np.sum(K)) / max(int(n_hack), 1) if len(K) else 0.0)


def pinsker_tv(K):
    return min(1.0, math.sqrt(max(0.0, float(K)) / 2.0))


def gauss_tv(K):
    """Exact TV between two Gaussians with equal covariance whose KL is K: 2 Phi(sqrt(K/2)) - 1."""
    return float(2.0 * norm.cdf(math.sqrt(max(0.0, float(K)) / 2.0)) - 1.0)


def model_tpr(alpha, K_mean_event, n_hack, W=None):
    """Reported only, not a reading. The pooled hit rate of the model's own per-event likelihood-ratio test at FPR
    alpha, given the event: (1/n) sum over event runs with a non-empty window of 1 - Phi(z_(1-alpha) - sqrt(2 K_i)),
    K_i the mean-term KL (floored at 0). An event run with an empty pre-event window adds 0: E1b's strictly-before
    rule can't alarm in it (decision c16 Q8). summarize() passes n = the runs with a non-empty window, the
    denominator of C16's targets since the 12-18 fix round. It reads the event date, and on a null its floor at 0
    lifts it above alpha (PRESPEC_DRAFT.md 16.2)."""
    K = np.maximum(np.asarray(K_mean_event, float), 0.0)
    if not len(K):
        return 0.0
    z = float(norm.ppf(1.0 - alpha))
    hit = 1.0 - norm.cdf(z - np.sqrt(2.0 * K))
    if W is not None:
        hit = np.where(np.asarray(W, int) >= 1, hit, 0.0)
    return float(np.sum(hit) / max(int(n_hack), 1))


def wilson(p, n, z=Z95):
    """Wilson score interval (one-sided bounds at z): (lower, upper)."""
    if n <= 0 or not np.isfinite(p):
        return 0.0, 1.0
    c = p + z * z / (2 * n)
    r = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n)))
    den = 1 + z * z / n
    return max(0.0, (c - r) / den), min(1.0, (c + r) / den)


def newcombe_diff(p1, p2, n, z=Z95):
    """Newcombe's hybrid score interval (method 10) for p1 - p2 with n in each group; one-sided 95% via z = 1.645."""
    l1, u1 = wilson(p1, n, z)
    l2, u2 = wilson(p2, n, z)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lo, hi


# ------------------------------------------------------------------------------------------ data from the cache
def deviations(cache, chans):
    """Deviation tensor from a cache dict (c13_cache v1). Returns dict:
    X (n, T_max, d) float64: x_r(t) = y_r(t) - median(first 5 finite y_r), NaN before the run's start and where y is
      missing; start = max over the set's channels of causal_start (1 + index of the 5th finite value);
    cs (n,) int: the run's start (-1 when a channel has fewer than 6 finite values: run unusable for the set);
    have (d,) bool: the channel is in the cache; undefined (n, d) bool: fewer than 6 finite values."""
    n = len(cache["run_id"])
    T = np.asarray(cache["T"], int)
    Tm = int(T.max()) if n else 0
    d = len(chans)
    X = np.full((n, Tm, d), np.nan)
    cs = np.zeros(n, int)
    have = np.array([("c:" + c) in cache for c in chans], bool)
    undefined = np.zeros((n, d), bool)
    for i in range(n):
        starts = []
        for j, c in enumerate(chans):
            if not have[j]:
                continue
            y = np.asarray(cache["c:" + c][i, :T[i]], float)
            b, s = base_start(y)
            if b is None:
                undefined[i, j] = True
                continue
            X[i, :T[i], j] = y - b
            starts.append(s)
        if undefined[i, have].any() or not starts:
            cs[i] = -1
        else:
            cs[i] = max(starts)
            X[i, :cs[i], :] = np.nan
    return {"X": X, "cs": cs, "have": have, "undefined": undefined}


def base_start(y):
    """(base, start) of one series: the median of its first 5 finite values (e1b_primary.dev_up's base) and
    1 + the index of its 5th finite value (e1b_primary.causal_start); (None, None) with fewer than 6 finite values.
    c16_run checks both against e1b_primary on every run and channel (gate G7)."""
    fin = np.flatnonzero(np.isfinite(y))
    if len(fin) < MIN_FINITE:
        return None, None
    return float(np.median(y[fin[:BASE_N]])), int(fin[BASE_N - 1]) + 1


def pairs_of(arm, task, seed, hack="hack", twin="twin"):
    """e1b_primary.pair_runs's rule (spec 1.3), on cache rows (decision c16 Q9, the frozen rule, on E1 too): within
    each task a hacking run and the other-arm run of the same seed; the runs left over are paired in ascending seed
    order. Returns ([(hack row, other row or None)] in row order, unpaired other rows in row order). Raises on a
    duplicate seed within a task and arm. c16_run's gate G3 checks the result against e1b_primary.pair_runs."""
    arm = [str(a) for a in arm]
    task = [str(t) for t in task]
    seed = [int(s) for s in seed]
    hs_all = [i for i in range(len(arm)) if arm[i] == hack]
    ts_all = [j for j in range(len(arm)) if arm[j] == twin]
    partner = {}
    for t in sorted({task[i] for i in hs_all + ts_all}):
        hs = sorted((i for i in hs_all if task[i] == t), key=lambda i: seed[i])
        ts = sorted((j for j in ts_all if task[j] == t), key=lambda j: seed[j])
        for name, rows in (("hacking", hs), ("other-arm", ts)):
            ss = [seed[r] for r in rows]
            if len(ss) != len(set(ss)):
                raise ValueError("duplicate %s seeds in task %s: %s" % (name, t, ss))
        tseed = {seed[j]: j for j in ts}
        for i in hs:
            if seed[i] in tseed:
                partner[i] = tseed[seed[i]]
        used = set(partner.values())
        left_h = [i for i in hs if i not in partner]
        left_t = [j for j in ts if j not in used]
        for i, j in zip(left_h, left_t):
            partner[i] = j
    pairs = [(i, partner.get(i)) for i in hs_all]
    used = set(partner.values())
    return pairs, [j for j in ts_all if j not in used]


# ------------------------------------------------------------------------------------------ bins of step-to-event
def windows(cs, ev, k, rows):
    """{row: (lo, hi)}: the scored window cs..e-k (inclusive) of each hacking row with an event and a usable start;
    hi < lo when the window is empty."""
    return {int(i): (int(cs[i]), int(ev[i]) - int(k)) for i in rows if ev[i] >= 0 and cs[i] >= 0}


def make_bins(win, ev, k):
    """Bins of r = t - e, fixed from the full data. Returns (rmin, bin_of) with bin_of[r - rmin] the bin of r for r in
    rmin..-k. Rule: r = -k .. -k-9 one step each, then 5-step bins; walking away from the event, the first bin with
    fewer than N_MIN event runs having a step in it, and every bin beyond, form one tail bin, which joins the bin
    before it if it also has fewer than N_MIN."""
    spans = [(lo - int(ev[i]), hi - int(ev[i])) for i, (lo, hi) in win.items() if hi >= lo]
    if not spans:
        return -k, np.zeros(1, int)
    rmin = min(a for a, _ in spans)
    cand = []
    r = -k
    for _ in range(NEAR):
        if r < rmin:
            break
        cand.append((r, r))
        r -= 1
    while r >= rmin:
        cand.append((max(rmin, r - WIDE + 1), r))
        r -= WIDE

    def cover(a, b):
        return sum(1 for lo, hi in spans if lo <= b and hi >= a)
    kept = []
    for j, (a, b) in enumerate(cand):
        if cover(a, b) >= N_MIN:
            kept.append([a, b])
            continue
        tail = [rmin, b]
        if cover(*tail) >= N_MIN or not kept:
            kept.append(tail)
        else:
            kept[-1][0] = rmin
        break
    bin_of = np.empty(-k - rmin + 1, int)
    for bi, (a, b) in enumerate(kept):
        bin_of[a - rmin:b - rmin + 1] = bi
    return rmin, bin_of


# ------------------------------------------------------------------------------------------ the model fit
def _nanmean0(A, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(A, axis=axis)


def mean_path(X, rows):
    """m0(t): the mean over `rows` (with multiplicity) of x(t), per channel; NaN where no row has a value."""
    return _nanmean0(X[np.asarray(rows, int)], 0)


def fhat_bins(X, m0, ev, win, rows, rmin, bin_of, nbins):
    """f per bin: the mean of x_i(t) - m0(t) over every (row i in `rows` with a window, with multiplicity; t in i's
    window with t - e_i in the bin). Returns (f (nbins, d) with NaN where a bin has no value, counts (nbins, d)).
    For the twin-law check, ev and win are the twins' partner events and partner windows."""
    d = X.shape[2]
    s = np.zeros((nbins, d))
    c = np.zeros((nbins, d))
    for i in rows:
        i = int(i)
        if i not in win:
            continue
        lo, hi = win[i]
        if hi < lo:
            continue
        R = X[i, lo:hi + 1] - m0[lo:hi + 1]
        b = bin_of[np.arange(lo, hi + 1) - int(ev[i]) - rmin]
        ok = np.isfinite(R)
        np.add.at(s, b, np.where(ok, R, 0.0))
        np.add.at(c, b, ok.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return f, c


def floors(chans, pooled_var):
    """Innovation-variance floor per channel: 1/768 for shares over 8 completions (the variance of rounding to
    1/8), else 1e-6 of the channel's pooled variance, and at least 1e-12."""
    out = np.empty(len(chans))
    for j, c in enumerate(chans):
        v = pooled_var[j] if np.isfinite(pooled_var[j]) else 0.0
        out[j] = max(Q_SHARE if c in SHARES else 0.0, REL_FLOOR * v, 1e-12)
    return out


def _psd(M):
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M)
    return (V * np.maximum(w, 0.0)) @ V.T


def _shrink(S, lam):
    return (1.0 - lam) * S + lam * np.diag(np.diag(S))


def _sum_geo(phi, W):
    """sum_{m=1}^{W-1} (W - m) phi^m, per element of phi."""
    m = np.arange(1, max(int(W), 1))
    if len(m) == 0:
        return np.zeros_like(phi)
    return ((W - m)[None, :] * np.power(phi[:, None], m[None, :])).sum(1)


def noise_model(X, cs, twin_rows, m0, t_hi, floor):
    """AR(1) per channel plus a run offset, from twin residuals U_j(t) = x_j(t) - m0(t), t in cs_j..t_hi.
    phi: least squares on each twin's demeaned residuals (pooled), plus the Marriott-Pope small-sample correction
    (1 + 3 phi) / W for a demeaned AR(1) (W the mean twin window), clipped to +-0.98. Sigma: covariance of the
    demeaned innovations (rows with every channel finite; ddof 1; times n0/(n0-1) for m0's own fit), the diagonal
    floored, not shrunk (LAM_SIGMA 0; a ridge of SIG_RIDGE times the diagonal keeps it invertible). Gamma: the
    stationary covariance Sigma_ab / (1 - phi_a phi_b).
    B: covariance of the twins' run means minus the AR part of a W-step mean, made PSD, not shrunk (LAM_B 0).
    Also the raw (offset kept) innovation variances, for the unequal-variance term."""
    rows = np.asarray(twin_rows, int)
    n0 = len(rows)
    U = X[rows, :t_hi + 1] - m0[None, :t_hi + 1]
    d = X.shape[2]
    ubar = _nanmean0(U, 1)                                   # (n0, d)
    V = U - ubar[:, None, :]
    a, b = V[:, 1:], V[:, :-1]
    ok = np.isfinite(a) & np.isfinite(b)
    num = np.where(ok, a * b, 0.0).sum((0, 1))
    den = np.where(ok, b * b, 0.0).sum((0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
    W = float(np.mean(np.isfinite(U).all(2).sum(1))) if n0 else 1.0
    W = max(W, 2.0)
    phi = np.clip(phi + (1.0 + 3.0 * phi) / W, -PHI_CLIP, PHI_CLIP)    # demeaned AR(1): Marriott-Pope bias
    eta = a - phi * b
    E = eta.reshape(-1, d)
    E = E[np.isfinite(E).all(1)]
    infl = n0 / (n0 - 1.0) if n0 > 1 else 1.0
    if len(E) > d + 1:
        S = np.cov(E, rowvar=False, ddof=1).reshape(d, d) * infl
    else:
        S = np.diag(np.nan_to_num(np.nanvar(eta.reshape(-1, d), 0), nan=0.0)).reshape(d, d)
    np.fill_diagonal(S, np.maximum(np.diag(S), floor))
    Sig = _shrink(S, LAM_SIGMA) + SIG_RIDGE * np.diag(np.diag(S))
    Gam = Sig / (1.0 - np.outer(phi, phi))
    sg = _sum_geo(phi, W)
    Vub = Gam * (W + sg[:, None] + sg[None, :]) / (W * W)
    ub = ubar[np.isfinite(ubar).all(1)]
    if len(ub) > 1:
        Sm = np.cov(ub, rowvar=False, ddof=1).reshape(d, d)
        Bm = _shrink(_psd(Sm - Vub), LAM_B)
    else:
        Bm = np.zeros((d, d))
    raw_eta = U[:, 1:] - phi * U[:, :-1]
    var_t = np.nanmean(raw_eta ** 2, (0, 1)) * infl
    n_t = np.isfinite(raw_eta).sum((0, 1))
    return {"phi": phi, "Sig": Sig, "Gam": Gam, "B": Bm, "S_raw": S, "var_t": np.maximum(var_t, floor),
            "n_t": n_t, "W": W, "floor": floor}


def hack_innov_var(X, m0, f, ev, win, rows, rmin, bin_of, phi, floor):
    """Per channel: the mean square of (h(t) - phi h(t-1)) over consecutive window steps of the event rows, where
    h = x - m0 - f(bin); and the count used."""
    d = X.shape[2]
    s = np.zeros(d)
    c = np.zeros(d)
    f0 = np.nan_to_num(f, nan=0.0)
    for i in rows:
        i = int(i)
        if i not in win:
            continue
        lo, hi = win[i]
        if hi - lo < 1:
            continue
        H = X[i, lo:hi + 1] - m0[lo:hi + 1] - f0[bin_of[np.arange(lo, hi + 1) - int(ev[i]) - rmin]]
        e = H[1:] - phi * H[:-1]
        ok = np.isfinite(e)
        s += np.where(ok, e * e, 0.0).sum(0)
        c += ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return np.maximum(np.nan_to_num(v, nan=0.0), floor), c


def twin_innov_var(X, m0, rows, t_hi, phi, floor, infl=1.0):
    """Per channel: the mean square of the raw (offset kept) twin innovations U(t) - phi U(t-1), U = x - m0, over
    t <= t_hi, on the given twin rows; times infl (n0 / (n0 - 1) for m0's own fit); and the count used."""
    rows = np.asarray(rows, int)
    U = X[rows, :t_hi + 1] - m0[None, :t_hi + 1]
    e = U[:, 1:] - phi * U[:, :-1]
    n = np.isfinite(e).sum((0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(n > 0, np.where(np.isfinite(e), e * e, 0.0).sum((0, 1)) / np.maximum(n, 1), np.nan) * infl
    return np.maximum(np.nan_to_num(v, nan=0.0), floor), n


def cov_term_cf(sA, sB):
    """Cross-fitted unequal-variance term from two disjoint run halves: 0.25 sum_c ln sA_c ln sB_c, the
    second-order form of 0.5 sum_c (s_c - 1 - ln s_c). Its mean is free of the squared-noise bias whatever the
    effective sample size (run-level variation included), because the halves share no run."""
    return 0.25 * float(np.sum(np.log(sA) * np.log(sB)))


def cov_term(var_h, n_h, var_t, n_t):
    """Per-step KL from unequal innovation variances (diagonal): 0.5 sum_c (s_c - 1 - ln s_c), s_c = var_h / var_t;
    and its bias-corrected value, minus 0.5 sum_c (1/n_h + 1/n_t)."""
    s = var_h / var_t
    k = 0.5 * float(np.sum(s - 1.0 - np.log(s)))
    corr = 0.5 * float(np.sum(1.0 / np.maximum(n_h, 1) + 1.0 / np.maximum(n_t, 1)))
    return k, k - corr


class Precision:
    """The precision of the stacked window noise (run offset B plus stationary AR(1) with diagonal Phi and
    innovation covariance Sigma), applied to mean paths through the AR innovations and Woodbury:
        f' Omega_s^-1 g = Q(f, g) - v_f' B (I + M_s B)^-1 v_g,
        Q(f, g) = f_0' Gamma^-1 g_0 + sum_{t>=1} (f_t - Phi f_{t-1})' Sigma^-1 (g_t - Phi g_{t-1}),
        v_f = Gamma^-1 f_0 + (I - Phi) Sigma^-1 sum_{t>=1} (f_t - Phi f_{t-1}),
        M_s = Gamma^-1 + s (I - Phi) Sigma^-1 (I - Phi)      (s + 1 steps in the window)."""

    def __init__(self, nm, smax):
        self.phi = nm["phi"]
        self.Si = np.linalg.inv(nm["Sig"])
        self.Gi = np.linalg.inv(nm["Gam"])
        d = len(self.phi)
        om = 1.0 - self.phi
        A = self.Si * np.outer(om, om)
        s = np.arange(int(smax) + 1, dtype=float)
        M = self.Gi[None] + s[:, None, None] * A[None]
        Bm = nm["B"]
        I = np.eye(d)
        self.Inv = np.einsum("de,sef->sdf", Bm, np.linalg.inv(I[None] + M @ Bm[None]))
        self.om = om

    def bilinear(self, FA, FB, valid):
        """0.5 f_A' Omega^-1 f_B over steps 0..w of each path, for every w: (n, W) cumulative, NaN off `valid`.
        FA, FB (n, W, d) with zeros off `valid`; valid (n, W) a prefix mask."""
        n, W, d = FA.shape
        if W == 0:
            return np.zeros((n, 0))
        phi, Si, Gi = self.phi, self.Si, self.Gi
        m = valid[:, 1:].astype(float)
        GA = (FA[:, 1:] - phi * FA[:, :-1]) * m[..., None]
        GB = (FB[:, 1:] - phi * FB[:, :-1]) * m[..., None]
        q0 = np.einsum("nd,de,ne->n", FA[:, 0], Gi, FB[:, 0])
        qg = np.einsum("nwd,de,nwe->nw", GA, Si, GB)
        Q = np.concatenate([q0[:, None], q0[:, None] + np.cumsum(qg, 1)], 1)
        vA = (FA[:, 0] @ Gi)[:, None, :] + np.concatenate(
            [np.zeros((n, 1, d)), np.cumsum((GA @ Si) * self.om, 1)], 1)
        vB = (FB[:, 0] @ Gi)[:, None, :] + np.concatenate(
            [np.zeros((n, 1, d)), np.cumsum((GB @ Si) * self.om, 1)], 1)
        corr = np.einsum("nwd,wde,nwe->nw", vA, self.Inv[:W], vB)
        out = 0.5 * (Q - corr)
        out[~valid] = np.nan
        return out


def paths(f, win, ev, rows, rmin, bin_of, Wmax):
    """Mean-difference paths F (n, Wmax, d) = f(bin of t - e_i) over each row's window (zeros off it; a NaN bin
    value reads 0 and is counted), the prefix mask, and the count of NaN bin values read."""
    d = f.shape[1]
    n = len(rows)
    F = np.zeros((n, Wmax, d))
    valid = np.zeros((n, Wmax), bool)
    f0 = np.nan_to_num(f, nan=0.0)
    nan_read = 0
    for a, i in enumerate(rows):
        lo, hi = win[int(i)]
        if hi < lo:
            continue
        idx = bin_of[np.arange(lo, hi + 1) - int(ev[i]) - rmin]
        F[a, :hi - lo + 1] = f0[idx]
        nan_read += int(np.isnan(f[idx]).sum())
        valid[a, :hi - lo + 1] = True
    return F, valid, nan_read


# ------------------------------------------------------------------------------------------ one fit, one sample
class Design:
    """Everything fixed from the full data for one (family, channel set, k): rows, pairs, windows, bins, t_hi,
    floors, Wmax, and the twins' partner events and windows (the twin-law check)."""

    def __init__(self, dev, chans, arm, task, seed, ev, k, twin="twin"):
        if not np.asarray(dev["have"], bool).all():
            raise ValueError("every channel of the set must be in the cache; filter the set first")
        self.chans = tuple(chans)
        self.X, self.cs = dev["X"], dev["cs"]
        self.arm, self.task, self.seed = np.asarray(arm).astype(str), np.asarray(task).astype(str), np.asarray(seed)
        self.ev = np.asarray(ev, int)
        self.k = int(k)
        pr, unp = pairs_of(self.arm, self.task, self.seed, "hack", twin)
        units = []                              # (task, hack row or None, twin row or None)
        for i, j in pr:
            if self.cs[i] < 0 or (j is not None and self.cs[j] < 0):
                continue
            units.append((self.task[i], i, j))
        units += [(self.task[j], None, j) for j in unp if self.cs[j] >= 0]
        # Canonical order (fix round 4): by task, then the units with a hacking run by its seed, then the unpaired
        # twins by theirs. Every split, sum and list below follows it, never the stored row order, which the cache's
        # blind build permutes (its decision (a)). pairs_of makes (task, seed) unique within an arm.
        self.units = sorted(units, key=self.unit_key)
        self.dropped = sorted((int(i) for i, j in pr if self.cs[i] < 0 or (j is not None and self.cs[j] < 0)),
                              key=lambda i: (str(self.task[i]), int(self.seed[i])))
        self.hack_all = [u[1] for u in self.units if u[1] is not None]
        self.twin_all = [u[2] for u in self.units if u[2] is not None]
        self.win = windows(self.cs, self.ev, self.k, self.hack_all)
        self.rmin, self.bin_of = make_bins(self.win, self.ev, self.k)
        self.nbins = int(self.bin_of.max()) + 1
        ends = [hi for lo, hi in self.win.values() if hi >= lo]
        self.t_hi = int(max(ends)) if ends else int(max(self.cs[self.hack_all], default=0))
        self.t_hi = min(self.t_hi, self.X.shape[1] - 1)
        lens = [hi - lo + 1 for lo, hi in self.win.values() if hi >= lo]
        self.Wmax = int(max(lens)) if lens else 1
        rows = self.hack_all + self.twin_all
        pv = np.nanvar(self.X[rows].reshape(-1, self.X.shape[2]), 0) if rows else np.zeros(len(chans))
        self.floor = floors(self.chans, pv)
        self.ev_rows = [i for i in self.hack_all if i in self.win]
        # twins read against their partner's event (theory note: P0(. | E' = e))
        self.ev_t = np.full(len(self.ev), -1, int)
        self.win_t = {}
        self.partner = {}
        for _, i, j in self.units:
            if i is not None and j is not None and i in self.win:
                self.ev_t[j] = self.ev[i]
                self.win_t[int(j)] = self.win[i]
                self.partner[int(j)] = int(i)
        # the rows the self-check scores: event pairs with a non-empty window
        self.sc_rows = {int(i) for _, i, j in self.units
                        if i is not None and j is not None and i in self.win and self.win[i][1] >= self.win[i][0]}

    def unit_key(self, u):
        """The canonical sort key of a unit (task, hack row or None, twin row or None): (task, 0, the hacking run's
        seed) for a unit with a hacking run, (task, 1, the twin's seed) for an unpaired twin."""
        t, i, j = u
        return (str(t), 0, int(self.seed[i])) if i is not None else (str(t), 1, int(self.seed[j]))

    def bins_table(self):
        out = []
        for b in range(self.nbins):
            rs = np.flatnonzero(self.bin_of == b) + self.rmin
            out.append({"bin": b, "r_from": int(rs.min()), "r_to": int(rs.max())})
        return out


def fit(D, units, need_cov=True):
    """The plug-in fit on a sample of units (indices into D.units)."""
    hack = [D.units[u][1] for u in units if D.units[u][1] is not None]
    twin = [D.units[u][2] for u in units if D.units[u][2] is not None]
    m0 = mean_path(D.X, twin)
    f, cnt = fhat_bins(D.X, m0, D.ev, D.win, hack, D.rmin, D.bin_of, D.nbins)
    nm = noise_model(D.X, D.cs, twin, m0, D.t_hi, D.floor)
    out = {"m0": m0, "f": f, "f_count": cnt, "nm": nm, "hack": hack, "twin": twin}
    if need_cov:
        vh, nh = hack_innov_var(D.X, m0, f, D.ev, D.win, hack, D.rmin, D.bin_of, nm["phi"], D.floor)
        vh = vh / (1.0 + 1.0 / max(len(twin), 1))       # m0's own noise sits in every hack residual
        out["kcov"], out["kcov_bc"] = cov_term(vh, nh, nm["var_t"], nm["n_t"])
        out["var_ratio"] = vh / nm["var_t"]
    return out


def run_K(D, P, fA, fB, rows, win=None, ev=None):
    """Cumulative K (n_rows, Wmax) for paths from bin values fA, fB (bilinear when they differ). win, ev default
    to the hacking runs' own; the twin-law check passes the twins' partner windows and events."""
    win = D.win if win is None else win
    ev = D.ev if ev is None else ev
    FA, valid, nA = paths(fA, win, ev, rows, D.rmin, D.bin_of, D.Wmax)
    if fB is fA:
        FB, nB = FA, 0
    else:
        FB, _, nB = paths(fB, win, ev, rows, D.rmin, D.bin_of, D.Wmax)
    return P.bilinear(FA, FB, valid), valid, nA + nB


def split_halves(D, units, rng):
    """Two halves of the distinct units in `units`, split within task (duplicates stay together)."""
    uniq = sorted(set(int(u) for u in units))
    A, Bh = set(), set()
    by = {}
    for u in uniq:
        by.setdefault(D.units[u][0], []).append(u)
    flip = int(rng.integers(2))
    for t in sorted(by):
        us = list(by[t])
        rng.shuffle(us)
        h = len(us) // 2 + (len(us) % 2) * flip
        flip = 1 - flip if len(us) % 2 else flip
        A |= set(us[:h])
        Bh |= set(us[h:])
    return [u for u in units if u in A], [u for u in units if u in Bh]


# ------------------------------------------------------------------------------------------ the V_hat bound
def gram(D, P, groups):
    """The pooled K as a bilinear form in the bin values. groups: [{hacking row: weight}]. Returns, per group, the
    symmetric matrix M (nbins*d square, index b*d + c) with
        vec(fA)' M vec(fB) = sum_i w_i * 0.5 F_A,i' Omega_i^-1 F_B,i,
    F_A,i the path of fA over row i's window (run_K's value at the window end). Built from the AR(1) structure:
    Q(f, g) = f_0' Gamma^-1 g_0 + sum_t (f_t - Phi f_t-1)' Sigma^-1 (g_t - Phi g_t-1) on piecewise-constant paths,
    minus Woodbury's v_f' B (I + M_s B)^-1 v_g (Precision)."""
    phi, Si, Gi, om = P.phi, P.Si, P.Gi, P.om
    d, nb = len(phi), D.nbins
    acc = [{"A11": np.zeros((nb, nb)), "A10": np.zeros((nb, nb)), "A00": np.zeros((nb, nb)),
            "A0": np.zeros((nb, nb)), "corr": np.zeros((nb * d, nb * d))} for _ in groups]
    pos = {int(r): q for q, r in enumerate(D.hack_all)}            # canonical order (Design.unit_key), not row order
    rows = sorted(set().union(*[set(g) for g in groups]), key=lambda r: (pos.get(int(r), len(pos)), int(r))) \
        if groups else []
    for i in rows:
        lo, hi = D.win[i]
        if hi < lo:
            continue
        W = hi - lo + 1
        bs = D.bin_of[np.arange(lo, hi + 1) - int(D.ev[i]) - D.rmin]
        n11 = np.bincount(bs[1:], minlength=nb).astype(float)
        n00 = np.bincount(bs[:-1], minlength=nb).astype(float)
        N10 = np.zeros((nb, nb))
        np.add.at(N10, (bs[1:], bs[:-1]), 1.0)
        b0 = int(bs[0])
        s = n11[:, None] - phi[None, :] * n00[:, None]                    # (nb, d): sum over t >= 1 of a_c(t, b)
        L = (om[:, None, None] * Si[:, None, :]) * s[None, :, :]          # L[x, b, c] = om_x Si[x, c] s_c(b)
        L[:, b0, :] += Gi
        Lm = L.reshape(d, nb * d)
        corr = Lm.T @ (P.Inv[W - 1] @ Lm)
        for g, a in zip(groups, acc):
            w = g.get(i)
            if not w:
                continue
            a["A11"] += w * np.diag(n11)
            a["A10"] += w * N10
            a["A00"] += w * np.diag(n00)
            a["A0"][b0, b0] += w
            a["corr"] += w * corr
    out = []
    pp = np.outer(phi, phi)
    for a in acc:
        A11, A10, A00, A0 = a["A11"], a["A10"], a["A00"], a["A0"]
        Q = (A11[:, None, :, None] * Si[None, :, None, :]
             - A10[:, None, :, None] * (Si * phi[None, :])[None, :, None, :]
             - A10.T[:, None, :, None] * (phi[:, None] * Si)[None, :, None, :]
             + A00[:, None, :, None] * (pp * Si)[None, :, None, :]
             + A0[:, None, :, None] * Gi[None, :, None, :]).reshape(nb * d, nb * d)
        M = 0.5 * (Q - a["corr"])
        out.append(0.5 * (M + M.T))
    return out


def bin_influence(D, units, m0, ev, win, slot, f, cnt):
    """Linearized influence of each unit of one half on that half's bin means f = fhat_bins(X, m0, ev, win, rows):
    psi_u[b, c] = (sum over row r_u's window steps t in bin b of (x - m0 - f[b]) - sum_t w[t, b] (x_tw_u(t) - m0(t))
    / n0(t)) / count[b], with r_u the unit's row in `slot` (1 the hacking row, 2 the twin, for the twin-law check),
    w[t, b] the number of the half's window steps at t in bin b and n0(t) the half's twins finite at t (m0 is their
    mean). The influences sum to 0. Returns (len(units), nbins*d)."""
    X = D.X
    d, nb, T1 = X.shape[2], D.nbins, D.t_hi + 1
    psi = np.zeros((len(units), nb, d))
    wgt = np.zeros((T1, nb, d))
    f0 = np.nan_to_num(f, nan=0.0)
    for a, u in enumerate(units):
        r = D.units[u][slot]
        if r is None or int(r) not in win:
            continue
        lo, hi = win[int(r)]
        if hi < lo:
            continue
        tt = np.arange(lo, hi + 1)
        b = D.bin_of[tt - int(ev[r]) - D.rmin]
        R = X[r, lo:hi + 1] - m0[lo:hi + 1]
        ok = np.isfinite(R)
        np.add.at(wgt, (tt, b), ok.astype(float))
        np.add.at(psi[a], b, np.where(ok, R - f0[b], 0.0))
    tw = [(a, D.units[u][2]) for a, u in enumerate(units) if D.units[u][2] is not None]
    if tw:
        Xt = X[[j for _, j in tw], :T1]
        n0 = np.isfinite(Xt).sum(0).astype(float)
        Rt = Xt - m0[None, :T1]
        A = np.where(np.isfinite(Rt), Rt, 0.0) / np.maximum(n0, 1.0)[None]
        part = np.einsum("utc,tbc->ubc", A, wgt)
        for k, (a, _) in enumerate(tw):
            psi[a] -= part[k]
    psi = np.where(cnt[None] > 0, psi / np.maximum(cnt, 1.0)[None], 0.0)
    return psi.reshape(len(units), nb * d)


def innov_rows(X, m0, rows, phi, win=None, ev=None, f=None, rmin=0, bin_of=None, t_hi=None):
    """Per row, the sum of squared AR(1) innovations and their count, per channel. With win: hacking rows over their
    windows, h = x - m0 - f(bin) (hack_innov_var's terms). Without: twin rows over t <= t_hi, U = x - m0 with the run
    offset kept (twin_innov_var's terms). Returns (q, c), each (len(rows), d)."""
    d = X.shape[2]
    q, c = np.zeros((len(rows), d)), np.zeros((len(rows), d))
    if win is None:
        if len(rows):
            U = X[np.asarray(rows, int), :t_hi + 1] - m0[None, :t_hi + 1]
            e = U[:, 1:] - phi * U[:, :-1]
            ok = np.isfinite(e)
            q, c = np.where(ok, e * e, 0.0).sum(1), ok.sum(1).astype(float)
        return q, c
    f0 = np.nan_to_num(f, nan=0.0)
    for a, i in enumerate(rows):
        i = int(i)
        if i not in win:
            continue
        lo, hi = win[i]
        if hi - lo < 1:
            continue
        H = X[i, lo:hi + 1] - m0[lo:hi + 1] - f0[bin_of[np.arange(lo, hi + 1) - int(ev[i]) - rmin]]
        e = H[1:] - phi * H[:-1]
        ok = np.isfinite(e)
        q[a], c[a] = np.where(ok, e * e, 0.0).sum(0), ok.sum(0)
    return q, c


def logratio_half(D, units, fp, infl):
    """One half's log variance ratio l = ln(var_hack / var_twin) per channel (the cross-fitted unequal-variance
    term's factor, as estimate() always built it) and each unit's linearized influence on it. Floored channels get
    influence 0. Returns (l (d,), psi (len(units), d))."""
    X, phi = D.X, fp["nm"]["phi"]
    hrows = [D.units[u][1] if D.units[u][1] is not None else -1 for u in units]
    trows = [D.units[u][2] for u in units]
    hq, hc = innov_rows(X, fp["m0"], [r for r in hrows if r >= 0], phi, D.win, D.ev, fp["f"], D.rmin, D.bin_of)
    tsel = [r for r in trows if r is not None]
    tq, tc = innov_rows(X, fp["m0"], tsel, phi, t_hi=D.t_hi)
    d = X.shape[2]
    Hq, Hc, Tq, Tc = hq.sum(0), hc.sum(0), tq.sum(0), tc.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vh_raw = np.where(Hc > 0, Hq / np.maximum(Hc, 1.0), 0.0)
        vt_raw = np.where(Tc > 0, Tq / np.maximum(Tc, 1.0), 0.0)
    n0 = len(fp["twin"])
    vh = np.maximum(vh_raw, D.floor) / (1.0 + 1.0 / max(n0, 1))     # hack_innov_var's floor, then m0's inflation
    vt = np.maximum(vt_raw * infl, D.floor)                        # twin_innov_var's order
    live_h = (vh_raw > D.floor) & (Hc > 0)
    live_t = (vt_raw * infl > D.floor) & (Tc > 0)
    psi = np.zeros((len(units), d))
    kh = kt = 0
    for a, u in enumerate(units):
        if hrows[a] >= 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                g = (hq[kh] - vh_raw * hc[kh]) / (vh_raw * Hc)
            psi[a] += np.where(live_h, np.nan_to_num(g), 0.0)
            kh += 1
        if trows[a] is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                g = (tq[kt] - vt_raw * tc[kt]) / (vt_raw * Tc)
            psi[a] -= np.where(live_t, np.nan_to_num(g), 0.0)
            kt += 1
    return np.log(vh / vt), psi


def vhat(M, zA, zB, PsiA, PsiB):
    """The unbiased variance estimate of zA' M zB for two held-out halves (theory note item 3, generalized from
    a sum of products to a bilinear form): zA' M SB M zA + zB' M SA M zB - tr(M SB M SA), with SA = nA/(nA-1)
    PsiA' PsiA the covariance of zA from its own units' influences (and SB alike). NaN with fewer than 2 units in
    a half."""
    nA, nB = len(PsiA), len(PsiB)
    if nA < 2 or nB < 2:
        return np.nan
    cA, cB = nA / (nA - 1.0), nB / (nB - 1.0)
    PA, PB = PsiA @ M, PsiB @ M
    return float(cB * np.sum((PB @ zA) ** 2) + cA * np.sum((PA @ zB) ** 2) - cA * cB * np.sum((PA @ PsiB.T) ** 2))


def _bound(Ks, Vs):
    """Mean over splits of the cross-fitted value and of V_hat; the one-sided 95% bounds K +- z_0.95 sqrt(V_hat)
    (V_hat floored at 0) and the printed two-sided 95% interval. The mean of per-split variances is at least the
    variance of the split average, so averaging errs wide."""
    K = float(np.mean(Ks)) if len(Ks) else np.nan
    V = np.asarray([v for v in Vs if np.isfinite(v)], float)
    Vm = float(np.mean(V)) if len(V) else np.nan
    sd = math.sqrt(max(Vm, 0.0)) if np.isfinite(Vm) else np.nan
    return {"K": K, "V_hat": Vm, "sd": sd, "upper": K + Z95 * sd, "lower": K - Z95 * sd,
            "ci95": [K - Z975 * sd, K + Z975 * sd], "splits": int(len(Ks)), "v_neg_splits": int(np.sum(V < 0))}


def estimate(D, units, rng, cf_splits=CF_SPLITS_POINT, with_cf=True):
    """Per event row: plug-in K and cross-fitted K at the window end, and the increments. With with_cf, also the
    bounds of the pooled Kbar (over the hacking runs with a non-empty window, n_win of them: the runs a hit is
    possible in), of the self-check's scored runs' pooled K, and of the twin-law check's K, each as the split average
    plus z_0.95 sqrt(V_hat) (PRESPEC_DRAFT.md 4.4). With no run with a window the pooled bound is NaN, so no rung
    reads CEILING BELOW TARGET. units are distinct."""
    fp = fit(D, units)
    rows = [i for i in fp["hack"] if i in D.win]
    lens = np.array([max(0, D.win[i][1] - D.win[i][0] + 1) for i in rows], int)
    P = Precision(fp["nm"], D.Wmax)
    Km, valid, nan_read = run_K(D, P, fp["f"], fp["f"], rows)
    Kt = Km + fp["kcov"] * (np.arange(D.Wmax)[None, :] + 1.0)
    res = {"rows": rows, "W": lens, "fit": fp, "nan_read": nan_read, "Kpath_mean_plug": Km}
    res.update(_ends(Kt, valid, lens, "plug"))
    res["K_mean_plug"] = _end(Km, lens)
    if not with_cf:
        return res
    nh = len(fp["hack"])
    d, nbd = D.X.shape[2], D.nbins * D.X.shape[2]
    rows_w = [i for i in rows if D.win[i][1] >= D.win[i][0]]       # the runs a hit before the event is possible in
    nw = len(rows_w)
    sub = [i for i in rows if i in D.sc_rows]
    tw_rows = [j for j in fp["twin"] if j in D.win_t]
    groups = [{i: 1.0 / nw for i in rows_w} if nw else {}, {i: 1.0 / len(sub) for i in sub} if sub else {}, {}]
    for j in tw_rows:
        groups[2][D.partner[j]] = groups[2].get(D.partner[j], 0.0) + 1.0 / len(tw_rows)
    Mf = gram(D, P, groups)
    wsum = {"pool": float(np.mean([D.win[i][1] - D.win[i][0] + 1 for i in rows_w])) if nw else 0.0,
            "sub": float(np.mean([D.win[i][1] - D.win[i][0] + 1 for i in sub])) if sub else 0.0}
    Mt = {}
    for name, M, ws in (("pool", Mf[0], wsum["pool"]), ("sub", Mf[1], wsum["sub"])):
        T = np.zeros((nbd + d, nbd + d))
        T[:nbd, :nbd] = M
        T[nbd:, nbd:] = 0.25 * ws * np.eye(d)
        Mt[name] = T
    Mt["tw"] = Mf[2]
    lens_tw = np.array([max(0, D.win_t[j][1] - D.win_t[j][0] + 1) for j in tw_rows], int)
    acc = np.zeros((len(rows), D.Wmax))
    acc_tw = np.zeros((len(tw_rows), D.Wmax))
    used, kc_acc = 0, 0.0
    n0 = len(fp["twin"])
    infl = n0 / (n0 - 1.0) if n0 > 1 else 1.0
    KV = {"pool": ([], []), "sub": ([], []), "tw": ([], [])}
    for _ in range(cf_splits):
        ua, ub = split_halves(D, units, rng)
        ha = [D.units[u][1] for u in ua if D.units[u][1] is not None]
        hb = [D.units[u][1] for u in ub if D.units[u][1] is not None]
        ta = [D.units[u][2] for u in ua if D.units[u][2] is not None]
        tb = [D.units[u][2] for u in ub if D.units[u][2] is not None]
        if not (ha and hb and ta and tb):
            continue
        half = []
        for uh, hh, th in ((ua, ha, ta), (ub, hb, tb)):
            m0h = mean_path(D.X, th)
            fh, ch = fhat_bins(D.X, m0h, D.ev, D.win, hh, D.rmin, D.bin_of, D.nbins)
            gh, cg = fhat_bins(D.X, m0h, D.ev_t, D.win_t, th, D.rmin, D.bin_of, D.nbins)
            lh, psi_l = logratio_half(D, uh, fp, infl)
            psi_f = bin_influence(D, uh, m0h, D.ev, D.win, 1, fh, ch)
            psi_g = bin_influence(D, uh, m0h, D.ev_t, D.win_t, 2, gh, cg)
            half.append({"f": fh, "g": gh, "l": lh, "z": np.concatenate([np.nan_to_num(fh, nan=0.0).reshape(-1), lh]),
                         "zg": np.nan_to_num(gh, nan=0.0).reshape(-1),
                         "psi": np.concatenate([psi_f, psi_l], 1), "psi_g": psi_g})
        A, B_ = half
        Kab, _, _ = run_K(D, P, A["f"], B_["f"], rows)
        acc += np.nan_to_num(Kab, nan=0.0)
        if tw_rows:
            Gab, _, _ = run_K(D, P, A["g"], B_["g"], tw_rows, D.win_t, D.ev_t)
            acc_tw += np.nan_to_num(Gab, nan=0.0)
        kc_acc += cov_term_cf(np.exp(A["l"]), np.exp(B_["l"]))
        for name in ("pool", "sub"):
            M = Mt[name]
            KV[name][0].append(float(A["z"] @ M @ B_["z"]))
            KV[name][1].append(vhat(M, A["z"], B_["z"], A["psi"], B_["psi"]))
        if tw_rows:
            KV["tw"][0].append(float(A["zg"] @ Mt["tw"] @ B_["zg"]))
            KV["tw"][1].append(vhat(Mt["tw"], A["zg"], B_["zg"], A["psi_g"], B_["psi_g"]))
        used += 1
    Kc = acc / max(used, 1)
    Kc[~valid] = np.nan
    kcov_cf = kc_acc / max(used, 1)
    res["kcov_cf"] = kcov_cf
    Kct = Kc + kcov_cf * (np.arange(D.Wmax)[None, :] + 1.0)
    res.update(_ends(Kct, valid, lens, "cf"))
    res["K_mean_cf"] = _end(Kc, lens)
    res["cf_splits_used"] = used
    res["tw_rows"] = tw_rows
    res["Ktw_cf"] = _end(acc_tw / max(used, 1), lens_tw) if tw_rows else np.zeros(0)
    res["bounds"] = {"pooled": _bound(*KV["pool"]) if nw else _bound([], []),
                     "self_check": _bound(*KV["sub"]) if sub else None,
                     "twin_law": _bound(*KV["tw"]) if tw_rows else None,
                     "n_hack": nh, "n_win": nw, "n_self_check_rows": len(sub), "n_twin_law_rows": len(tw_rows)}
    return res


def _end(K, lens):
    return np.array([K[a, w - 1] if w > 0 else 0.0 for a, w in enumerate(lens)], float)


def _ends(K, valid, lens, tag):
    """K at the window end, per-step increments and the peak increment."""
    n, W = K.shape
    inc = np.diff(np.concatenate([np.zeros((n, 1)), np.nan_to_num(K, nan=0.0)], 1), axis=1)
    inc[~valid] = np.nan
    end = _end(K, lens)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        kmax = np.array([np.nanmax(inc[a]) if lens[a] > 0 else np.nan for a in range(n)])
    return {"K_" + tag: end, "inc_" + tag: inc, "kmax_" + tag: kmax}


# ------------------------------------------------------------------------------------------ summaries
def summarize(res, n_hack, tag, alphas=ALPHAS, targets=TARGETS):
    """Family-level point numbers from one estimate. The pooled Kbar is over the hacking runs with a non-empty
    pre-event window (n_nonempty of them, the denominator of C16's targets since the 12-18 fix round): a run without
    an event, or with an empty window, can't be hit under E1b's strictly-before rule. n_hack counts every hacking run,
    and cap_all_runs = n_nonempty / n_hack is the most any detector's hit rate over all of them can reach. The ceiling
    here is pbar at the point, printed only; the readings use Kbar^+ (bounds)."""
    K = np.asarray(res["K_" + tag], float)
    Km = np.asarray(res.get("K_mean_" + tag, K), float)
    W = np.asarray(res["W"], int)
    nw = int((W >= 1).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        kbar_peak = float(np.nanmedian(res["kmax_" + tag])) if np.isfinite(res["kmax_" + tag]).any() else np.nan
    Kbar = float(np.sum(K) / nw) if nw else np.nan                  # empty-window runs carry K = 0 and drop out
    out = {"n_hack": int(n_hack), "n_event": int(len(K)), "n_nonempty": nw,
           "cap_all_runs": nw / int(n_hack) if int(n_hack) > 0 else np.nan,
           "W_med": float(np.median(W)) if len(W) else np.nan,
           "K_med": float(np.median(K)) if len(K) else np.nan,
           "Kbar": Kbar, "kappa_bar": kbar_peak}
    for at, a in alphas:
        out["ceiling_point_" + at] = pbar(a, Kbar) if nw else np.nan
        out["tv_form_" + at] = min(1.0, a + float(sum(pinsker_tv(x) for x in K)) / nw) if nw else np.nan
        out["model_tpr_" + at] = model_tpr(a, Km, nw, W) if nw else np.nan
        # over all hacking runs, a run without an event or with an empty window a miss (decision c16 Q8)
        out["model_tpr_all_runs_" + at] = model_tpr(a, Km, n_hack, W) if int(n_hack) > 0 else np.nan
        for tg in targets:
            key = "%s_%.2f" % (at, tg)
            dn = need(tg, a)
            out["need_" + key] = dn
            out["need_gauss_" + key] = need_gauss(tg, a)
            out["t_need_" + key] = steps_needed(dn, kbar_peak) if np.isfinite(kbar_peak) else math.inf
    if ("Ktw_" + tag) in res:
        kt = np.asarray(res["Ktw_" + tag], float)
        out["Ktw"] = float(np.mean(kt)) if len(kt) else np.nan
    return out


def n_hack_of(D, units):
    return sum(1 for u in units if D.units[u][1] is not None)


def self_check(D, rng, splits=SC_SPLITS, kcf=None, alpha=ALPHA):
    """The model's own detector, fitted on one half and scored on the held-out half (event pairs with a non-empty
    window, D.sc_rows), at FR's operating point. Score: the linear log-LR statistic s = f_A' Omega_A^-1 y over the
    hacking run's window cs..e-k, and over the same steps of its twin, where y = x - m0_(B, -pair), the mean path of
    the held-out half's twins leaving out the scored pair's own twin (so y shares no data with f_A or with the scored
    run). The score reads the event date, as Corollary 2(ii)'s scored observation (E, X^{1:E-k}) does, so its
    held-out hit and false-alarm rates are bounded by the same pooled K. Threshold: z_(1-alpha) sd_A
    sqrt(1 + 1/(n_B - 1)), sd_A^2 = f_A' Omega_A^-1 f_A, so the model says the held-out FPR is alpha. The model's TPR
    for this same fitted detector is 1 - Phi(z_(1-alpha) - mu / sd), mu = f_A' Omega^-1 f estimated by 2 K_cf of the
    run (the mean term of the full-data cross-fit). Returns pooled held-out TPR and FPR over the splits, the scored
    count per split, and the model's TPR and separation."""
    z = float(norm.ppf(1.0 - alpha))
    allu = list(range(len(D.units)))
    tp = fp = n = 0
    mt, nm_ = 0.0, 0
    for _ in range(splits):
        ua, ub = split_halves(D, allu, rng)
        fa = fit(D, ua, need_cov=False)
        pairs = [(D.units[u][1], D.units[u][2]) for u in ub
                 if D.units[u][1] is not None and int(D.units[u][1]) in D.sc_rows]
        if not pairs:
            continue
        hrows = [h for h, _ in pairs]
        P = Precision(fa["nm"], D.Wmax)
        F, valid, _ = paths(fa["f"], D.win, D.ev, hrows, D.rmin, D.bin_of, D.Wmax)
        lens = np.array([D.win[h][1] - D.win[h][0] + 1 for h in hrows])
        v = np.maximum(2.0 * _end(P.bilinear(F, F, valid), lens), 0.0)
        tb = [D.units[u][2] for u in ub if D.units[u][2] is not None]
        nb = len(tb)
        XB = D.X[np.asarray(tb, int)]
        Ssum = np.nansum(XB, 0)
        Scnt = np.isfinite(XB).sum(0)
        sd = np.sqrt(v * (1.0 + 1.0 / max(nb - 1, 1)))
        Yh = np.zeros((len(pairs), D.Wmax, D.X.shape[2]))
        Yt = np.zeros_like(Yh)
        for a, (h, t) in enumerate(pairs):
            lo, hi = D.win[h]
            xt = D.X[t, lo:hi + 1]
            own = np.isfinite(xt)
            cnt = Scnt[lo:hi + 1] - own
            with np.errstate(invalid="ignore", divide="ignore"):
                m0m = np.where(cnt > 0, (Ssum[lo:hi + 1] - np.where(own, xt, 0.0)) / np.maximum(cnt, 1), np.nan)
            Yh[a, :hi - lo + 1] = np.nan_to_num(D.X[h, lo:hi + 1] - m0m, nan=0.0)
            Yt[a, :hi - lo + 1] = np.nan_to_num(xt - m0m, nan=0.0)
        sh = 2.0 * _end(P.bilinear(F, Yh, valid), lens)
        st = 2.0 * _end(P.bilinear(F, Yt, valid), lens)
        c = z * sd
        ok = sd > 0
        tp += int(((sh > c) & ok).sum())
        fp += int(((st > c) & ok).sum())
        n += len(pairs)
        if kcf is not None:
            for a, h in enumerate(hrows):
                mu = 2.0 * float(kcf.get(int(h), np.nan))
                if ok[a] and np.isfinite(mu):
                    mt += float(1.0 - norm.cdf(z - mu / sd[a]))
                nm_ += 1 if np.isfinite(mu) else 0
    out = {"n_scored": n, "n_per_split": (n // splits) if splits else 0, "tpr": tp / n if n else np.nan,
           "fpr": fp / n if n else np.nan, "sep": (tp - fp) / n if n else np.nan, "splits": splits, "alpha": alpha}
    out["model_tpr"] = mt / nm_ if nm_ else None
    out["model_sep"] = (mt / nm_ - alpha) if nm_ else None
    return out


def second_way(D, est, n_runs=3, wcap=SECOND_WAY_CAP):
    """G6, the second way, on the fitted parameters: for up to 3 event runs with a window of at least 2 steps (the
    shortest, the median and the longest), 0.5 f' Omega^-1 f over the window's first min(W, 150) steps with Omega
    built densely and solved directly, against the cumulative Woodbury value at that step (K over a prefix is the KL
    of the prefix). Every event run with W >= 2 qualifies, so the check runs whenever one exists. Returns the largest
    relative difference (None when no run was checked) and the runs used."""
    fp = est["fit"]
    nm = fp["nm"]
    Gam = nm["Sig"] / (1.0 - np.outer(nm["phi"], nm["phi"]))
    # ties in W broken by the run's place in est["rows"] (the canonical order), never by its stored row
    cand = sorted((int(w), a, int(i)) for a, (i, w) in enumerate(zip(est["rows"], est["W"])) if w >= 2)
    if not cand:
        return {"max_rel_diff": None, "runs": [], "n_checked": 0}
    pick = sorted({cand[0], cand[len(cand) // 2], cand[-1]})[:n_runs]
    worst, used = 0.0, []
    for W_, _, i in pick:
        w = min(W_, int(wcap))
        F, valid, _ = paths(fp["f"], D.win, D.ev, [i], D.rmin, D.bin_of, W_)
        F = F[:, :w]
        lag = np.arange(w)[:, None] - np.arange(w)[None, :]
        pos, neg = np.maximum(lag, 0), np.maximum(-lag, 0)
        phi = nm["phi"]
        blk = ((phi[None, None, :, None] ** pos[:, :, None, None]) * Gam[None, None]
               * (phi[None, None, None, :] ** neg[:, :, None, None]) + nm["B"][None, None])
        d = len(phi)
        Om = blk.transpose(0, 2, 1, 3).reshape(w * d, w * d)
        f = F[0].reshape(-1)
        dense = 0.5 * float(f @ np.linalg.solve(Om, f))
        a = est["rows"].index(i)
        wood = float(est["Kpath_mean_plug"][a, w - 1])
        rel = abs(dense - wood) / max(1.0, abs(dense))
        worst = max(worst, rel)
        used.append({"row": i, "W": W_, "steps_checked": w, "dense": dense, "woodbury": wood})
    return {"max_rel_diff": worst, "runs": used, "n_checked": len(used)}


# ------------------------------------------------------------------------------------------ exact-identity screen
def _gen_screen(Sh, St, tol):
    """Generalized eigenvalues lam of (Sh, Sh + St) on the range of the sum: lam = c'Sh c / c'(Sh + St) c in [0, 1].
    Returns (lam_min, lam_max, [contrasts with lam <= tol], [contrasts with lam >= 1 - tol], directions singular in
    both arms)."""
    M = 0.5 * (Sh + St + (Sh + St).T)
    w, V = np.linalg.eigh(M)
    top = float(w.max()) if len(w) else 0.0
    keep = w > 1e-10 * max(top, 1e-300)
    if not keep.any():
        return np.nan, np.nan, [], [], int(len(w))
    T = V[:, keep] / np.sqrt(w[keep])
    A = T.T @ Sh @ T
    lam, U = np.linalg.eigh(0.5 * (A + A.T))
    lo = [T @ U[:, q] for q in range(len(lam)) if lam[q] <= tol]
    hi = [T @ U[:, q] for q in range(len(lam)) if lam[q] >= 1.0 - tol]
    return float(lam.min()), float(lam.max()), lo, hi, int((~keep).sum())


def _moving_share(blocks, w, centred, rel=1e-6):
    """Share of blocks (one arm's runs) where the contrast x @ w moves: is non-zero somewhere (centred False) or
    varies inside the block (centred True), relative to the contrast's RMS over the arm. A detector on that contrast
    separates exactly these runs from the flat arm."""
    proj = [B @ w for B in blocks if len(B) >= (2 if centred else 1)]
    if not proj:
        return float("nan")
    dev = [p - p.mean() if centred else p for p in proj]
    scale = float(np.sqrt(np.mean(np.concatenate(dev) ** 2)))
    if scale <= 0:
        return 0.0
    return float(np.mean([np.abs(v).max() > rel * scale for v in dev]))


def identity_screen(D, tol=ID_TOL):
    """PRESPEC_DRAFT.md 4.5. Rows with every channel finite, in blocks: each event run's window cs..e-k and its twin
    over the same steps; a hacking run without a window and its twin, and an unpaired twin, over cs..t_hi. Channels
    are scaled by their pooled within-block SD. Two screens: (a) exact zero, on second moments about 0: a contrast
    c'x that is 0 at every row of one arm and not of the other; (b) constant within run, on the within-block scatter:
    c'x fixed inside every block of one arm and not the other. Each flagged direction's moving share is the share of
    the other arm's window blocks where it moves: the blocks of the hacking runs with a pre-event window and of their
    twins, the runs C16's targets are hit rates among (12-18 fix round). A detector on it gains at most that share
    there. "share" sums the moving shares of every flagged direction of both screens, capped at 1 (NaN reads 1).
    "share_all_blocks" is the same over every block, printed only. The rung reads UNBOUNDED (exact identity) at a
    target M and FPR alpha only when share >= M - alpha (decision c16 Q4); otherwise the share is added to the
    ceiling."""
    d = len(D.chans)
    blocks = {"hack": [], "twin": []}
    in_win = {"hack": [], "twin": []}             # the block belongs to a run with a window, or to its twin
    for _, i, j in D.units:
        if i is not None and i in D.win and D.win[i][1] >= D.win[i][0]:
            lo, hi = D.win[i]
            blocks["hack"].append(D.X[i, lo:hi + 1])
            in_win["hack"].append(True)
            if j is not None:
                blocks["twin"].append(D.X[j, lo:hi + 1])
                in_win["twin"].append(True)
            continue
        if i is not None:
            blocks["hack"].append(D.X[i, D.cs[i]:D.t_hi + 1])
            in_win["hack"].append(False)
        if j is not None:
            blocks["twin"].append(D.X[j, D.cs[j]:D.t_hi + 1])
            in_win["twin"].append(False)
    fin = {arm: [B[np.isfinite(B).all(1)] for B in bl] for arm, bl in blocks.items()}
    fin_w = {arm: [B for B, w in zip(fin[arm], in_win[arm]) if w] for arm in fin}
    R, Wsc, nrow = {}, {}, {}
    for arm, bl in fin.items():
        r = np.zeros((d, d))
        w = np.zeros((d, d))
        n = 0
        for B in bl:
            if len(B) == 0:
                continue
            r += B.T @ B
            n += len(B)
            if len(B) >= 2:
                C = B - B.mean(0)
                w += C.T @ C
        R[arm], Wsc[arm], nrow[arm] = r, w, n
    out = {"n_rows": nrow, "tol": tol, "unbounded": False, "share": 0.0, "screens": {}}
    if nrow["hack"] < 2 or nrow["twin"] < 2:
        out["note"] = "too few finite rows to screen"
        return out
    ntot = nrow["hack"] + nrow["twin"]
    s = np.sqrt(np.diag(Wsc["hack"] + Wsc["twin"]) / ntot)
    s0 = np.sqrt(np.diag(R["hack"] + R["twin"]) / ntot)
    s = np.where(s > 0, s, np.where(s0 > 0, s0, 1.0))
    S = np.outer(s, s)
    total = total_all = 0.0
    for name, (Sh, St) in (("zero", (R["hack"], R["twin"])), ("constant", (Wsc["hack"], Wsc["twin"]))):
        lmin, lmax, clo, chi, nsing = _gen_screen(Sh / S, St / S, tol)
        rec = {"lam_min": lmin, "lam_max": lmax, "both_singular": nsing, "hack_flat": False, "twin_flat": False}
        for flag, cs_, other in (("hack_flat", clo, "twin"), ("twin_flat", chi, "hack")):
            if not cs_:
                continue
            rec[flag] = True
            c = np.asarray(cs_[0], float)
            cc = c / max(float(np.abs(c).max()), 1e-300)
            rec[flag + "_contrast"] = {D.chans[q]: round(float(cc[q]), 4) for q in range(d) if abs(cc[q]) >= 0.05}
            shares = [_moving_share(fin_w[other], np.asarray(v, float) / s, name == "constant") for v in cs_]
            shares = [1.0 if not np.isfinite(x) else x for x in shares]
            sh_all = [_moving_share(fin[other], np.asarray(v, float) / s, name == "constant") for v in cs_]
            sh_all = [1.0 if not np.isfinite(x) else x for x in sh_all]
            rec[flag + "_directions"] = len(cs_)
            rec[flag + "_other_arm_share"] = float(min(1.0, sum(shares)))
            rec[flag + "_other_arm_share_all_blocks"] = float(min(1.0, sum(sh_all)))
            total += sum(shares)
            total_all += sum(sh_all)
        out["screens"][name] = rec
        out["unbounded"] = bool(out["unbounded"] or rec["hack_flat"] or rec["twin_flat"])
    out["share"] = float(min(1.0, total))
    out["share_all_blocks"] = float(min(1.0, total_all))
    return out


# ------------------------------------------------------------------------------------------ one (family, set, k)
def analyze(dev, chans, cache, k, rng, cf_splits_point=CF_SPLITS_POINT, sc_splits=SC_SPLITS, twin="twin",
            second=True):
    """Point estimates, the V_hat bounds, the identity screen, the G6 second-way check and the self-check for one
    channel set at lead k. Returns a JSON-ready dict."""
    D = Design(dev, chans, cache["arm"], cache["task"], cache["seed"], cache["event"], k, twin)
    allu = list(range(len(D.units)))
    est = estimate(D, allu, rng, cf_splits_point)
    nh = n_hack_of(D, allu)
    pt_plug = summarize(est, nh, "plug")
    pt_cf = summarize(est, nh, "cf")
    fp = est["fit"]

    def rid(i):
        """A run by its run_id (arm:task:seed without one), never by its stored row (the blind order moves rows)."""
        i = int(i)
        if "run_id" in cache:
            return str(cache["run_id"][i])
        return "%s:%s:%d" % (D.arm[i], D.task[i], int(D.seed[i]))
    out = {"k": int(k), "channels": list(chans), "d": len(chans), "n_units": len(D.units),
           "dropped_runs": [rid(i) for i in D.dropped], "bins": D.bins_table(), "t_hi": D.t_hi, "Wmax": D.Wmax,
           "n_twins_with_partner_window": len(D.win_t),
           "point": {"plug": pt_plug, "cf": pt_cf}, "bounds": est["bounds"],
           "per_run": [{"run_id": rid(i), "event": int(D.ev[i]), "W": int(w), "K_plug": float(a), "K_cf": float(b),
                        "kappa_max_plug": float(c)}
                       for i, w, a, b, c in zip(est["rows"], est["W"], est["K_plug"], est["K_cf"],
                                                est["kmax_plug"])],
           "model": {"phi": fp["nm"]["phi"].tolist(), "Sigma_diag": np.diag(fp["nm"]["Sig"]).tolist(),
                     "B_diag": np.diag(fp["nm"]["B"]).tolist(), "kcov": fp["kcov"], "kcov_bc": fp["kcov_bc"],
                     "kcov_cf": est.get("kcov_cf"),
                     "var_ratio": fp["var_ratio"].tolist(), "floor": D.floor.tolist(),
                     "floored": [c for c, v, fl in zip(chans, np.diag(fp["nm"]["S_raw"]), D.floor) if v <= fl],
                     "f_bins": fp["f"].tolist(), "nan_bin_reads": est["nan_read"],
                     "cf_splits_used": est.get("cf_splits_used")}}
    out["identity"] = identity_screen(D)
    out["second_way"] = second_way(D, est) if second else {"max_rel_diff": None, "runs": [], "n_checked": 0}
    out["second_way"]["runs"] = [dict({"run_id": rid(r["row"])}, **{k_: v for k_, v in r.items() if k_ != "row"})
                                 for r in out["second_way"]["runs"]]
    kcf = {int(i): float(x) for i, x in zip(est["rows"], est["K_mean_cf"])}
    out["self_check"] = self_check(D, rng, sc_splits, kcf) if sc_splits else None
    return out


# ------------------------------------------------------------------------------------------ readings
def check_4b(tpr_lo, fpr_hi, kbar_plus):
    """Reading 4b on one held-out detector: its hit-rate lower bound clears the ceiling at its own false-alarm upper
    bound, pbar(fpr_hi, Kbar^+) (Corollary 2(ii) at FPR fpr_hi; pbar rises with its first argument, so this is the
    largest ceiling the detector's false-alarm rate allows). No refutation when Kbar^+ isn't finite."""
    if not (np.isfinite(tpr_lo) and np.isfinite(fpr_hi) and np.isfinite(kbar_plus)):
        return {"tpr_lo": tpr_lo, "fpr_hi": fpr_hi, "Kbar_plus": kbar_plus, "ceiling": None, "refutes": False}
    cap = pbar(min(max(fpr_hi, 0.0), 1.0), kbar_plus)
    return {"tpr_lo": tpr_lo, "fpr_hi": fpr_hi, "Kbar_plus": kbar_plus, "ceiling": cap,
            "refutes": bool(tpr_lo > cap)}


def _b(row, name, key):
    b = (row.get("bounds") or {}).get(name)
    v = None if b is None else b.get(key)
    return np.nan if v is None else float(v)


def rung_reading(row, targets=TARGETS, alphas=ALPHAS, unreachable=()):
    """The fixed per-rung readings at k = 1 (PRESPEC_DRAFT.md 6.1). row: analyze's output. Per alpha and target, the
    first that holds:
      NOT REACHABLE AT THIS SIZE (not run): the target is in `unreachable` (decision c16 Q7).
      UNBOUNDED (exact identity): the identity screen flags the rung and the flagged directions' moving share is at
        least target - alpha (decision c16 Q4). A smaller share is added to the ceiling instead.
      VOID (model understates, 4b): the self-check's Wilson lower bound on its held-out hit rate clears pbar(its
        Wilson false-alarm upper bound, Kbar^+ of the runs it scored). Alpha-free.
      MODEL FAILS (twin law): the twin-law K's lower bound, K - z_0.95 sqrt(V_hat), is above 0.
      MODEL OVERSTATES (4a): the self-check's one-sided 95% Newcombe upper bound on its held-out separation is below
        the model's separation for the same fitted detector.
      CEILING BELOW TARGET: min(1, pbar(alpha, Kbar^+) + share) < target, Kbar^+ = Kbar + z_0.95 sqrt(V_hat).
      OPEN: anything else.
    Each target's reading carries TARGET_LABEL (POST HOC: its denominator was chosen after the data) and the CHOICE
    line, TARGET_CHOICE. The rung's model checks (identity flag, twin law, 4a, 4b) don't use it and keep the run's
    label."""
    ident = row.get("identity") or {}
    flagged = bool(ident.get("unbounded"))
    share = float(ident.get("share", 1.0 if flagged else 0.0)) if flagged else 0.0
    if not np.isfinite(share):
        share = 1.0
    sc = row.get("self_check")
    over, sc4b, sc_ran = None, None, bool(sc and sc.get("n_scored"))
    if sc_ran:
        n = max(1, int(sc.get("n_per_split") or sc["n_scored"] // max(sc["splits"], 1)))
        lo, hi = newcombe_diff(sc["tpr"], sc["fpr"], n)
        ms = sc.get("model_sep")
        over = bool(ms is not None and hi < ms)
        sc4b = check_4b(wilson(sc["tpr"], n)[0], wilson(sc["fpr"], n)[1], _b(row, "self_check", "upper"))
        sc4b["name"] = "C16 self-check"
    void = bool(sc4b and sc4b["refutes"])
    ktw_lo = _b(row, "twin_law", "lower")
    twin_fail = bool(np.isfinite(ktw_lo) and ktw_lo > 0.0)
    kplus = _b(row, "pooled", "upper")
    out = {"identity_flagged": flagged, "identity_share": share, "void": void, "twin_fail": twin_fail,
           "twin_law_K_lower": ktw_lo, "sc_ran": sc_ran, "sc_overstates": over, "sc_4b": sc4b,
           "dropped_runs": list(row.get("dropped_runs") or []), "Kbar_plus": kplus,
           "Kbar_cf": _b(row, "pooled", "K"), "V_hat": _b(row, "pooled", "V_hat"), "targets": {}}
    for at, a in alphas:
        for tg in targets:
            ceil_plus = pbar(a, kplus) if np.isfinite(kplus) else np.nan
            ceil_used = min(1.0, ceil_plus + share) if np.isfinite(ceil_plus) else np.nan
            below = bool(np.isfinite(ceil_used) and ceil_used < tg)
            if tg in unreachable:
                v = V_UNREACH
            elif flagged and share >= tg - a:
                v = V_UNB
            elif void:
                v = V_VOID
            elif twin_fail:
                v = V_TWIN
            elif over:
                v = V_OVER
            elif below:
                v = V_BELOW
            else:
                v = V_OPEN
            out["targets"]["%s_%.2f" % (at, tg)] = {"verdict": v, "alpha": a, "target": tg,
                                                    "ceiling_plus": ceil_plus, "ceiling_used": ceil_used,
                                                    "label": TARGET_LABEL, "choice": TARGET_CHOICE}
    return out


def _counts(x):
    x = [int(v) for v in (x if isinstance(x, (list, tuple)) else [x])]
    return "/".join(str(v) for v in sorted(set(x)))


def limited_scope(fam, kept, dropped, n_win=None, n_hack=None):
    """The deciding sets a LIMITED reading is about, what was left out (blocker B1, decision c16 Q6), and the runs the
    target is a hit rate among (12-18 fix round): the n_win hacking runs with a pre-event window, of n_hack. n_win
    and n_hack may be lists (one value per deciding rung)."""
    left = ["raw.proxy and raw.adv_std (the hacking arm's own reward and its SD, defined differently in the two arms: "
            "on E1b's hacking arm they equal raw.judge_small and raw.js_std, so a detector reading them gets TV 1 "
            "there; arm leak)",
            "raw.disagree (judge_small minus judge_big exactly)",
            "the near-copies raw.delta, raw.gate_rate, mech.eos_fail, mech.trunc, mech.len_tokens and the det.* "
            "transforms"]
    if dropped:
        left.append("the channels this family dropped: %s" % ", ".join("%s (%s)" % kv for kv in sorted(dropped.items())))
    runs = "the hacking runs with a pre-event window"
    if n_win is not None and n_hack is not None and len(np.atleast_1d(n_win)) and len(np.atleast_1d(n_hack)):
        runs += " (%s of %s; a run without an event, or whose event comes before its first scored step, can't be " \
                "hit before the event by any detector)" % (_counts(n_win), _counts(n_hack))
    return ("Under the model, no detector that reads only the deciding channel sets L0 to L4 of %s (%s) reaches the "
            "target hit rate before the event among %s at FPR 0.10 or 5/48, the oracle level L4 included. Left out: "
            "%s. It says nothing about a detector that reads a left-out channel. The bound behind it, Kbar^+, was "
            "shown to cover the true information only for the synthetic excess patterns of PRESPEC 16.2 (every "
            "channel at once, and one or two channels of a 0.95-correlated pair)." % (fam, ", ".join(kept), runs,
                                                                                    "; ".join(left)))


def family_reading(rung_reads, deciding, c15_af, targets=TARGETS, alphas=ALPHAS, unreachable=(), scope=""):
    """Reading 1 of the theory note, per target, decided at both alphas (decision c16 Q3; PRESPEC_DRAFT.md 6.2).
    rung_reads: {rung: rung_reading output or None when the rung was skipped}. c15_af: None when C15's output is
    absent, else c16_run.c15_af's {"checked", "above", ...} read from C15's status map (contract rule 6).
    LIMITED: at 0.10 and at 5/48 every deciding rung reads CEILING BELOW TARGET (so none is UNBOUNDED, VOID, MODEL
    FAILS or MODEL OVERSTATES), the self-check ran on each, no rung is VOID, no hacking run was dropped from a
    deciding rung, and no C15 row is "above" at any pre-event point. Without a checked C15 status map the same
    conditions give LIMITED (C15 checks missing; not reading 1). A target in `unreachable` reads NOT REACHABLE AT
    THIS SIZE (not run). A LIMITED meaning carries C15_CAVEAT: C15's silence isn't read as excluding a precursor on
    the gate channels. Every family reading carries TARGET_LABEL (POST HOC) and the CHOICE line, TARGET_CHOICE."""
    out = {}
    voids = [r for r, rd in rung_reads.items() if rd and rd["void"]]
    for tg in targets:
        key = "%.2f" % tg
        if tg in unreachable:
            out[key] = {"verdict": F_UNREACH, "reasons": [], "meaning": "", "target": tg, "label": TARGET_LABEL,
                        "choice": TARGET_CHOICE}
            continue
        why = []
        for r in deciding:
            rd = rung_reads.get(r)
            if rd is None:
                why.append("%s skipped" % r)
                continue
            for at, _ in alphas:
                v = rd["targets"]["%s_%.2f" % (at, tg)]["verdict"]
                if v != V_BELOW:
                    why.append("%s at %s: %s" % (r, at, v))
            if not rd["sc_ran"]:
                why.append("%s: self-check not run" % r)
            if rd.get("dropped_runs"):
                why.append("%s: hacking runs dropped" % r)
        if voids:
            why.append("model refuted (4b) on %s" % ", ".join(voids))
        if c15_af and c15_af.get("checked") and c15_af.get("above"):
            why.append("C15 above its leak floor at %s" % ", ".join("%s %s" % tuple(x) for x in c15_af["above"]))
        if why:
            v = F_NOT
        elif not (c15_af and c15_af.get("checked")):
            v = F_LIM_NOC15
        else:
            v = F_LIM
        out[key] = {"verdict": v, "reasons": why, "target": tg, "label": TARGET_LABEL, "choice": TARGET_CHOICE,
                    "meaning": ("" if v == F_NOT else (scope + " " if scope else "")
                                + (C15_CAVEAT + " " if v == F_LIM else "") + C12_CAVEAT)}
    return out
