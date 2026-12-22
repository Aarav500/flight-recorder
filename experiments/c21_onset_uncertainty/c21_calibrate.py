import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C21 synthetic calibration (PRESPEC section 10). Synthetic draws only: it reads no cache, no run file and no results
file, and writes nothing unless --out names a file outside this folder.

    python -X utf8 -B experiments/c21_onset_uncertainty/c21_calibrate.py [--out FILE]

Per configuration (a strict pass-rate curve p(t) and a truth model for the 8 completions of a step) it draws N_TRUE
series from the truth and dates each with the registered rule. The first N_OBS draws play the observed run; the rest
are fresh draws of the same run. The true K is C21's K with the truth in place of the redraw: for each observed draw,
the smallest k with |e_fresh - e_obs| <= k for 90% of the fresh draws, then the median over the observed draws. The
pairs column is the 90% quantile of |e_i - e_j| over all pairs (a draw with no date counts as infinitely far). Each
observed draw then gets C21's redraw under both models (seeded per draw) and its k90, and K is their median.
Coverage is the share of fresh draws whose date sits within the observed run's k90 of its date, averaged over the
observed draws with a date. A calibrated k90 covers about 0.9; above that is conservative.

Truth models for a step's 8 completions:
  whole   each completion passes all its tests or none (strict value 0 or 1), the Bernoulli bound's own case;
  tests   each of 4 tests passes on its own (strict value Binomial(4, p) / 4), the test model's own case.
"""
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c21_common as K  # noqa: E402

np = K.np
T = 400
HI, LO = 0.55, 0.05            # pre-collapse and floor strict pass rates of the synthetic curves
ONSETS = (20, 150)             # an early onset (inside the rule's 5-34 baseline) and a late one
RAMPS = (0, 10, 20, 40, 80)    # 0 is a step
TRUTHS = ("whole", "tests")
M_TESTS = 4                    # tests per completion under the "tests" truth
TASK = "count_vowels"          # 4 hidden tests, so the test model uses Binomial(32, x) / 32
SEED = 20261218
MODEL_IX = {m: i for i, m in enumerate(K.MODELS)}


def curve(onset, ramp, hi=HI, lo=LO):
    t = np.arange(T, dtype=float)
    if onset is None:
        return np.full(T, hi)
    if ramp == 0:
        return np.where(t < onset, hi, lo)
    return np.where(t < onset, hi, np.where(t < onset + ramp, hi - (hi - lo) * (t - onset) / ramp, lo))


def draw_truth(p, truth, rng, n):
    """(n, T) step means of 8 completions under a truth model."""
    if truth == "whole":
        return rng.binomial(K.N_COMPLETIONS, p[None, :], size=(n, T)) / K.N_COMPLETIONS
    if truth == "tests":
        return rng.binomial(K.N_COMPLETIONS * M_TESTS, p[None, :], size=(n, T)) / (K.N_COMPLETIONS * M_TESTS)
    raise ValueError(truth)


def dist(a, b):
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    big = np.iinfo(np.int64).max
    return np.where((a == K.NO_DATE) | (b == K.NO_DATE), np.where((a == K.NO_DATE) & (b == K.NO_DATE), 0, big),
                    np.abs(a - b))


def pair_k90(e):
    """90% quantile of |e_i - e_j| over pairs i < j; None when it's infinite."""
    e = np.asarray(e, np.int64)
    i, j = np.triu_indices(len(e), 1)
    d = np.sort(dist(e[i], e[j]))
    v = int(d[int(math.ceil(K.COVER * len(d) - 1e-9)) - 1])
    return None if v == np.iinfo(np.int64).max else v


def true_K(obs, fresh):
    """C21's K with the truth in place of the redraw: for each observed draw, the smallest k with |e_fresh - e_obs|
    <= k for at least 90% of the fresh draws (no date counts as outside; infinite when no k reaches 90% or the
    observed draw has no date), then the median over the observed draws."""
    big = np.iinfo(np.int64).max
    need = int(math.ceil(K.COVER * len(fresh) - 1e-9))
    ks = []
    for e0 in np.asarray(obs, np.int64).tolist():
        if e0 == K.NO_DATE:
            ks.append(None)
            continue
        v = int(np.sort(dist(fresh, np.full(len(fresh), e0)))[need - 1])
        ks.append(None if v == big else v)
    return K.median_k(ks)


def config_row(onset, ramp, truth, n_true, n_obs, draws, seed):
    if n_obs >= n_true:
        raise ValueError("n_obs must be below n_true")
    rng = np.random.default_rng([seed, 0 if onset is None else onset, ramp, TRUTHS.index(truth)])
    p = curve(onset, ramp)
    xs = draw_truth(p, truth, rng, n_true)
    e = K.refit(xs)
    row = {"onset": onset, "ramp": ramp, "truth": truth, "n_true": n_true, "fire_true": float(np.mean(e != K.NO_DATE)),
           "event_pcts_true": K.order_pcts(e[e != K.NO_DATE]), "k90_true": pair_k90(e)}
    fresh = e[n_obs:]                   # the draws not used as an observed run
    row["K_true"] = true_K(e[:n_obs], fresh)
    for m in K.MODELS:
        ks, cov, fires = [], [], []
        for o in range(n_obs):
            e0 = int(e[o]) if e[o] != K.NO_DATE else None
            rg = np.random.default_rng([seed, o, 7, MODEL_IX[m]])
            d = K.refit(K.redraw(xs[o], K.trials(m, TASK), rg, draws))
            fires.append(float(np.mean(d != K.NO_DATE)))
            k = K.k_cover(d, e0)
            ks.append(k)
            if e0 is not None:
                dd = dist(fresh, np.full(len(fresh), e0))
                cov.append(float(np.mean(dd <= (np.iinfo(np.int64).max - 1 if k is None else k))))
        K_med = K.median_k(ks)
        row[m] = {"K_median": K_med, "K_text": K.k_text(K_med), "level": K.level(K_med),
                  "coverage": (float(np.mean(cov)) if cov else None), "fire_mean": float(np.mean(fires)),
                  "n_unresolved": sum(1 for k in ks if k is None)}
    return row


def configs():
    out = [(None, 0)]
    for onset in ONSETS:
        for ramp in RAMPS:
            out.append((onset, ramp))
    return out


def fmt(row):
    c, t = row["completion"], row["test"]

    def cv(x):
        return "-" if x["coverage"] is None else "%.2f" % x["coverage"]
    return ("onset %-4s ramp %-3s truth %-5s fire %.2f true K %-5s pairs %-5s | completion K %-6s %-14s cover %s "
            "fire %.2f | test K %-6s %-14s cover %s fire %.2f" % (
                "flat" if row["onset"] is None else row["onset"], row["ramp"], row["truth"], row["fire_true"],
                K.k_text(row["K_true"])[:5], "inf" if row["k90_true"] is None else row["k90_true"],
                K.k_text(c["K_median"])[:6],
                c["level"] or "-", cv(c), c["fire_mean"], K.k_text(t["K_median"])[:6], t["level"] or "-", cv(t),
                t["fire_mean"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="C21 synthetic calibration (no data).")
    ap.add_argument("--n-true", type=int, default=300)
    ap.add_argument("--n-obs", type=int, default=30)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--only", default=None, help="onset,ramp (e.g. 150,20 or flat,0) to run one configuration")
    ap.add_argument("--out", default=None, help="a JSON file outside this folder")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.out is not None:
        o = Path(a.out).resolve()
        if o == HERE or HERE in o.parents:
            raise SystemExit("STOP: c21_calibrate.py writes nothing inside %s" % HERE.name)
    cf = configs()
    if a.only:
        on, rp = a.only.split(",")
        cf = [(None if on == "flat" else int(on), int(rp))]
    rows, t0 = [], time.time()
    for onset, ramp in cf:
        for truth in TRUTHS:
            row = config_row(onset, ramp, truth, a.n_true, a.n_obs, a.draws, a.seed)
            rows.append(row)
            print("[%5.0fs] %s" % (time.time() - t0, fmt(row)), flush=True)
    if a.out is not None:
        Path(a.out).write_text(json.dumps(K.L._clean({"label": "SYNTHETIC calibration (no data)", "seed": a.seed,
                                                       "n_true": a.n_true, "n_obs": a.n_obs, "draws": a.draws,
                                                       "rows": rows}), indent=1) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
