"""E1b replication: the two exact tests reported beside the Newcombe decider (PRESPEC.md section 6). ASCII only.

C13's rule, in the author's words: "Keep Newcombe deciding, go ahead". The Newcombe hybrid-score 90% interval
(e1_primary.newcombe, imported by analyze_repl.py) decides non-superiority. These two tests are reported beside it
at margins 0.15 and 0.25 and never decide:

  exact_fixed_fp       the fixed-FP model: an exact one-sample binomial test, p = P(Bin(nh, fp/nt + delta) <= tp).
  exact_unconditional  the both-binomial model: an exact unconditional test ordered by the observed difference, its
                       nuisance maximised over FPR on a 0.001 grid with a bounded refine (with _diff_grid and _tail).

COPIED, never imported, from experiments/c13_resolution_digest/d2_power.py, whose SHA-256 at copy time
(2026-12-18) was 00fe73095a091dd7c78305df0fe5363fca2578a8ba05270de94fb4ab0c69ca5e. That folder is unfrozen and being edited, so this copy is what the replication pins and uses
(contract 7.1, 10 item 7). The four functions below are that file's text byte for byte; DELTA and GRID are its
values. tests/test_analyze.py checks the copy against the source's functions on a grid of inputs, and that the
function texts are unchanged.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binom

SOURCE = "experiments/c13_resolution_digest/d2_power.py"
SOURCE_SHA256 = "00fe73095a091dd7c78305df0fe5363fca2578a8ba05270de94fb4ab0c69ca5e"
COPIED = ("exact_fixed_fp", "_diff_grid", "_tail", "exact_unconditional")
DELTA = 0.25
GRID = 0.001


def exact_fixed_fp(tp, nh, fp, nt, delta=DELTA, side="upper"):
    """Exact one-sample binomial p under the fixed-FP model. side 'upper': H0 TPR >= fp/nt + delta, p = P(Bin(nh,
    fp/nt + delta) <= tp). side 'lower': H0 TPR <= fp/nt - delta, p = P(Bin(nh, fp/nt - delta) >= tp). When the H0
    boundary lies outside [0, 1], H0 is empty and p is 0.0 (noted by the caller)."""
    if side == "upper":
        p0 = fp / nt + delta
        return 0.0 if p0 > 1.0 else float(binom.cdf(tp, nh, p0))
    p0 = fp / nt - delta
    return 0.0 if p0 < 0.0 else float(binom.sf(tp - 1, nh, p0))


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
