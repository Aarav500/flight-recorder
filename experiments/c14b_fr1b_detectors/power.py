"""PRESPEC.md section 8's design figures: the power of section 5's exact within-task test, from the cell sizes and
E1b's whole-run shares in C14. It reads no run.

    python -B experiments/c14b_fr1b_detectors/power.py
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import numpy as np  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

T1 = ([10, 10, 10], [12, 12, 18])       # EPD, broad LD, by task
T2 = ([12, 12, 18], [4, 8, 0])          # broad LD, PS, by task
E1B = {"gradient norm": (0.957, 0.375), "disagreement": (0.913, 0.229)}   # C14's whole-run XD and LS shares
DRAWS = 4000


def strat_p(x1, n1, x0, n0):
    """P(the first group's summed count is at least the observed sum | each task's two sizes and its total)."""
    dist, obs = np.array([1.0]), 0
    for a, n, b, m in zip(x1, n1, x0, n0):
        k = a + b
        lo, hi = max(0, k - m), min(k, n)
        pmf = np.zeros(hi + 1)
        pmf[lo:] = hypergeom.pmf(np.arange(lo, hi + 1), n + m, n, k)
        dist = np.convolve(dist, pmf)
        obs += a
    return float(dist[obs:].sum())


def power(n1, n0, p1, p0, alphas, seed=0):
    """Share of DRAWS simulated tables with p at most each alpha."""
    rng = np.random.default_rng(seed)
    ps = []
    for _ in range(DRAWS):
        x1 = [rng.binomial(n, p1) for n in n1]
        x0 = [rng.binomial(m, p0) for m in n0]
        ps.append(strat_p(x1, n1, x0, n0))
    ps = np.array(ps)
    return [float(np.mean(ps <= a)) for a in alphas]


def row(label, values):
    return "    %-15s%-14s" % ("", label) + "".join("%6.2f" % v for v in values)


def main():
    print("Main (EPD v broad LD), by broad LD's true share:")
    for name, (xd, ls) in E1B.items():
        shares = (ls, 0.5, 0.6, 0.7, 0.8, xd)
        got = [power(*T1, xd, s, (0.025, 0.05)) for s in shares]
        print("    %-15s%-14s" % (name, "LD share") + "".join("%6.2f" % s for s in shares))
        print(row("alpha 0.025", [g[0] for g in got]))
        print(row("alpha 0.05", [g[1] for g in got]))
    print("Secondary (broad LD v 12 PS), by broad LD's true share, alpha 0.05:")
    for name, (xd, ls) in E1B.items():
        shares = (ls, 0.5, 0.6, 0.7, 0.8, 0.9, xd)
        print("    %-15s%-14s" % (name, "LD share") + "".join("%6.2f" % s for s in shares))
        print(row("power", [power(*T2, s, ls, (0.05,))[0] for s in shares]))
    print("Secondary if the spike makes PS fire more (either detector), alpha 0.05:")
    for ps in (0.375, 0.5, 0.6, 0.7):
        print("    PS share %.3f   LD 0.80: %.2f   LD 0.90: %.2f" % (ps, power(*T2, 0.8, ps, (0.05,))[0],
                                                                   power(*T2, 0.9, ps, (0.05,))[0]))
    print("Size of the main test when EPD and broad LD share one true rate (nominal 0.025 and 0.05):")
    for s in (0.4, 0.6, 0.8, 0.957):
        print("    rate %.3f   %.3f   %.3f" % ((s,) + tuple(power(*T1, s, s, (0.025, 0.05)))))


if __name__ == "__main__":
    main()
