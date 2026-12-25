"""How often each outcome comes up, on made-up counts. Prints the table in PRESPEC.md. About 15 seconds.

A task's own false-alarm rate is drawn from a beta distribution. `spread` is the share of the variance that lies
between tasks: 0.02 is nearly none, and 0.15 is a lot.
"""
import numpy as np
from scipy import stats

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("tnt_rules", Path(__file__).resolve().parent / "score.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def limits(k, n):
    """score.limits for many studies at once: k has a row for each study and a column for each task."""
    t = k.shape[1]
    share, total = k / n, k.sum(1)
    half = stats.t.ppf(R.LEVEL, t - 1) * share.std(1, ddof=1) / t ** 0.5
    grid = np.arange(t * n + 1)
    low = np.where(grid > 0, stats.beta.ppf(1 - R.LEVEL, np.maximum(grid, 1), t * n - grid + 1), 0.0)
    high = np.where(grid < t * n, stats.beta.ppf(R.LEVEL, grid + 1, np.maximum(t * n - grid, 1)), 1.0)
    m = share.mean(1)
    return m, np.maximum(0, np.minimum(m - half, low[total])), np.minimum(1, np.maximum(m + half, high[total]))


def odds(tasks, n, rate, spread, rng, studies=20000):
    s = 1 / spread - 1
    p = rng.beta(rate * s, (1 - rate) * s, (studies, tasks))
    _, low, high = limits(rng.binomial(n, p), n)
    return (high < R.CEILING).mean(), ((high >= R.CEILING) & (low > R.TARGET)).mean()


if __name__ == "__main__":
    rng = np.random.default_rng(20261225)
    print("chance that the false-alarm part ends 'below 0.20' / 'above 0.10', 16 tasks")
    rates = (0.05, 0.077, 0.10, 0.15, 0.20, 0.224, 0.30)
    print("%-22s" % "twins a task, spread" + "".join("%12s" % ("rate %.3g" % r) for r in rates))
    for n in (2, 4, 6, 8):
        for spread in (0.02, 0.15):
            cells = [odds(16, n, r, spread, rng) for r in rates]
            name = "%d (%d runs), %.2f" % (n, 16 * n, spread)
            print("%-22s" % name + "".join("%12s" % ("%.2f/%.2f" % c) for c in cells))
