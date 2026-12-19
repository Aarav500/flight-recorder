import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C15 power (PRESPEC_DRAFT.md section 7). Reads no run file and no cache.

Synthetic pairs: for each pair, four feature vectors (hacking and other run, at the start and at the point), every
feature N(0, 1) and independent, laid out as the nested levels are (L0's columns first, then L1's new columns, and so
on). The C15 row code itself (c15_common.between_pair: two LOTO fits, AUROC at the point minus AUROC at the start)
gives each row's delta. Rows: the nested levels L0..L4, the new-columns-only rows N1..N3 and the oracle row O.

  1. Null draws (no shift) give the decision values: the 95th percentile of the largest delta over the decision rows
     (L0 to L3, N1 to N3 and O: the maxT value), the logged rows' minP values (c15_common.minp_crit), each row's own
     95th percentile, and L4's own.
  2. Power draws plant a shift of d SD on the first new feature of one row, in the hacking run at the point only.
     Power for that row is the share of draws whose delta is above its decision value. For a logged row that value is
     the larger of the maxT value and the row's minP value, which stands in for the pseudo-event value: it treats
     each pseudo unit as a fresh null pair. The time-matched null repeats late pairs (PRESPEC 4), so its value is
     wider and this stand-in is optimistic for the logged rows; features_power uses the realized value instead.
     MDE80 is the smallest d whose power reaches 0.8, linear between grid points.

The real rule takes its decision values from permutations of the data at hand; for the time-swap value they agree
with these null draws in expectation (the calibration in PRESPEC 7). The classifier is c15_common.fit_newton, the
same objective as the sklearn fit (gate G5).

features_power is the planted control on the realized features (phase B, PRESPEC 7, after E1b's construction M):
the same calculation with each draw built from the real pairs at k = 4 (start and point swapped at random, as the
time-swap null does) in place of independent N(0, 1) features. It plants on the row's first new column, as the table
does (plant_column), and compares with the realized decision values the reading uses (c15_run passes them).

    python -X utf8 -B experiments/c15_channel_ladder/c15_power.py --design      # the pre-spec's table
    (c15_run.py calls realized() and features_power() at phase B.)
"""
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, set before numpy loads
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import c15_common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
TASKS = ("count_vowels", "is_prime", "second_largest")
D_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
S_NULL = 1000
S_POWER = 200
POWER_SEED = 20261212
FEAT_SEED = 20261213
P_E1B = {"L0": 4, "L1": 10, "L2": 24, "L3": 30, "L4": 34}      # features per E1b level (2 per channel)
N_DESIGN = (18, 24, 30, 36, 45)                               # pairs in all, split evenly over the 3 tasks


def draw(n_per_task, p, rng):
    task = np.array([t for t, n in zip(TASKS, n_per_task) for _ in range(n)], dtype=object)
    H0, O0, Hk, Ok = (rng.standard_normal((len(task), p)) for _ in range(4))
    return {"task": task, "H0": H0, "O0": O0, "Hk": Hk, "Ok": Ok, "e": np.zeros(len(task))}


def sub(A, cols):
    lo, hi = cols
    return {k: (v[:, lo:hi] if k in ("H0", "O0", "Hk", "Ok") else v) for k, v in A.items()}


def columns(p_levels):
    """{row: (first column, end)}. Nested levels take their first p columns. N1..N3 take the columns L1, L2 and L3
    add. O, the oracle row alone, takes L4's new columns. Rows whose levels are missing are left out; keys other
    than L0..L4 passed in are ignored."""
    lv = {n: p_levels[n] for n in C.LEVELS if n in p_levels}
    out = {n: (0, p) for n, p in lv.items()}
    for k in (1, 2, 3):
        lo, hi = C.LEVELS[k - 1], C.LEVELS[k]
        if lo in lv and hi in lv and lv[hi] > lv[lo]:
            out["N%d" % k] = (lv[lo], lv[hi])
    if "L3" in lv and "L4" in lv and lv["L4"] > lv["L3"]:
        out["O"] = (lv["L3"], lv["L4"])
    return {n: out[n] for n in C.ROWS if n in out}


def level_delta(A, cols, Cval=C.C_FIXED):
    ak, a0 = C.between_pair(sub(A, cols), Cval, "newton")
    return ak - a0, ak, a0


def decision_values(nv):
    """{row: the value a row's delta must clear}: logged rows the larger of maxT and their minP value over the logged
    rows (the pseudo-event stand-in), O the maxT value, L4 its own."""
    out = {}
    for n, c in nv["crit95"].items():
        if n in C.LOGGED:
            out[n] = max(nv["maxT_crit95"], nv["pseudo_fw"][n])
        elif n in C.DECIDE:
            out[n] = nv["maxT_crit95"]
        else:
            out[n] = c
    return out


def pseudo_standin(dl, names):
    """The pseudo-event stand-in: minP (c15_common.minp_crit) over the logged rows' null draws (dl: draws x names).
    It treats each pseudo unit as a fresh null pair, so it's narrower than the time-matched null's value (which
    repeats late pairs): an optimistic stand-in, used for the synthetic tables only."""
    lg = [j for j, n in enumerate(names) if n in C.LOGGED]
    if not lg:
        return {"pseudo_fw": {}, "pseudo_alpha_star": None}
    fw, a = C.minp_crit(dl[:, lg])
    return {"pseudo_fw": {names[j]: v for j, v in zip(lg, fw)}, "pseudo_alpha_star": a}


def null_values(n_per_task, p_levels, S=S_NULL, Cval=C.C_FIXED, seed=POWER_SEED):
    """Decision values from S null draws: maxT over the decision rows present, the logged rows' minP values and every
    row's own 95th percentile; plus the mean held-out AUROC at the point and at the start (leave-one-task-out sits a
    little below 0.5 with no signal)."""
    cols = columns(p_levels)
    names = list(cols)
    pmax = max(hi for _, hi in cols.values())
    dl, au = np.empty((S, len(names))), np.empty((S, len(names), 2))
    for s in range(S):
        A = draw(n_per_task, pmax, np.random.default_rng([seed, 0, sum(n_per_task), s]))
        for j, n in enumerate(names):
            dl[s, j], au[s, j, 0], au[s, j, 1] = level_delta(A, cols[n], Cval)
    fam = [j for j, n in enumerate(names) if n in C.DECIDE]
    return {"maxT_crit95": C.crit95(dl[:, fam].max(1)), "rows_in_max": [names[j] for j in fam],
            "crit95": {n: C.crit95(dl[:, j]) for j, n in enumerate(names)}, **pseudo_standin(dl, names),
            "null_mean_auroc_point": {n: float(au[:, j, 0].mean()) for j, n in enumerate(names)},
            "null_mean_auroc_start": {n: float(au[:, j, 1].mean()) for j, n in enumerate(names)},
            "null_sd_delta": {n: float(dl[:, j].std(ddof=1)) for j, n in enumerate(names)}}


def first_new_column(p_levels, row):
    return columns(p_levels)[row][0] if row in C.NEW + ("O",) else (
        0 if row == "L0" else p_levels[C.LEVELS[C.LEVELS.index(row) - 1]])


def power_curve(n_per_task, p_levels, row, crit, d_grid=D_GRID, S=S_POWER, Cval=C.C_FIXED, seed=POWER_SEED):
    """{d: share of draws with the row's delta above crit}, the shift planted on the row's first new feature."""
    cols = columns(p_levels)
    pmax, col = max(hi for _, hi in cols.values()), first_new_column(p_levels, row)
    curve = {}
    for d in d_grid:
        hits = 0
        for s in range(S):
            A = draw(n_per_task, pmax, np.random.default_rng([seed, 1, sum(n_per_task), int(round(d * 1000)), s]))
            A["Hk"][:, col] += d
            hits += int(level_delta(A, cols[row], Cval)[0] > crit)
        curve[d] = hits / S
    return curve


def mde80(curve):
    """Smallest d with power >= 0.8, linear between grid points; None if no grid point reaches it."""
    ds = sorted(curve)
    if curve[ds[0]] >= 0.8:
        return float(ds[0])
    for a, b in zip(ds, ds[1:]):
        if curve[b] >= 0.8:
            pa, pb = curve[a], curve[b]
            return float(a + (0.8 - pa) * (b - a) / (pb - pa))
    return None


def table(n_per_task, p_levels, S_null=S_NULL, S_power=S_POWER, Cval=C.C_FIXED, rows=None):
    nv = null_values(n_per_task, p_levels, S_null, Cval)
    dv = decision_values(nv)
    out = {"null": nv, "levels": {}}
    for row, (lo, hi) in columns(p_levels).items():
        if rows is not None and row not in rows:
            continue
        curve = power_curve(n_per_task, p_levels, row, dv[row], S=S_power, Cval=Cval)
        out["levels"][row] = {"p": hi - lo, "decision_value": dv[row], "power": {str(d): v for d, v in curve.items()},
                              "mde80": mde80(curve)}
    return out


def realized(per_task, p_levels, S_null=S_NULL, S_power=S_POWER):
    """Phase B: the same table at the realized pairs per task (task -> count). Synthetic data only."""
    n = [int(per_task.get(t, 0)) for t in TASKS]
    res = table(n, p_levels, S_null, S_power)
    res["n_per_task"] = dict(zip(TASKS, n))
    return res


# ------------------------------------------------------------------------------------------ realized features
def resample(A, sel, swap):
    """A's arrays with the start and the point swapped where swap is True (both runs), then rows sel."""
    m = swap[:, None]
    Hk, H0 = np.where(m, A["H0"], A["Hk"]), np.where(m, A["Hk"], A["H0"])
    Ok, O0 = np.where(m, A["O0"], A["Ok"]), np.where(m, A["Ok"], A["O0"])
    return {"task": A["task"][sel], "Hk": Hk[sel], "Ok": Ok[sel], "H0": H0[sel], "O0": O0[sel]}


def plant_column(rowcols, row):
    """The column a power draw shifts for `row` (PRESPEC 7): the row's first new column. For a nested level Lk with
    k >= 1 that's the first column Lk adds to L(k - 1) (N_k's first column; for L4, O's first); for L0, an N row and O
    it's the row's own first column. It matches the synthetic table's first_new_column."""
    cols = list(rowcols[row])
    if row in C.LEVELS and C.LEVELS.index(row) > 0:
        prev = C.LEVELS[C.LEVELS.index(row) - 1]
        if prev in rowcols:
            lower = set(rowcols[prev])
            new = [c for c in cols if c not in lower]
            if new:
                return new[0]
    return cols[0]


def features_power(A, rowcols, S_null=S_NULL, S_power=S_POWER, d_grid=D_GRID, Cval=C.C_FIXED, seed=FEAT_SEED,
                   bars=None):
    """The planted control on the realized features at k = 4 (PRESPEC 7). A: c15_common.arrays_for over L4's support
    columns (task, Hk, Ok, H0, O0); rowcols: {row: column list inside those columns} for the decision rows (and L4).

    Each draw swaps the start and the point of a random half of the real pairs, both runs at once: a draw of the
    time-swap null itself. That keeps the features' scale, tails, leaks and correlation, and makes the start and the
    point exchangeable, so a real precursor in the data can't help. (Resampling pairs as well was tried on
    synthetic data and dropped: its duplicates widen the null well past the permutation null the rule uses, so its
    MDE80 ran pessimistic.) A power draw adds d x sd to the row's first new column (plant_column) in the hacking run
    at the point, where sd is that column's within-arm SD at the start (the root of the mean of the two arms'
    variances, ddof 1). Power is the share of draws above the row's decision value.

    The decision value. bars ({row: value or None}): the realized values the reading uses, so the control can't call a
    row powered that its realized values make hard or impossible to clear. c15_run passes, for a logged row, the
    larger of the realized time-swap maxT value and its realized pseudo-event value (minP), and for O the maxT
    value. A row whose bar is None (no pseudo-event value) gets no power curve and MDE80 None. Without bars the
    control's own null draws decide (decision_values: maxT, and minP over the logged rows' time-swap draws as the
    pseudo-event stand-in). The null draws run either way and are reported. Power is conditional on the real pairs.
    Returns the table's shape: {null, levels: {row: {p, decision_value, decision_source, plant_column, power, mde80,
    sd}}}."""
    task = np.asarray(A["task"], dtype=object)
    n = len(task)
    names = [r for r in C.ROWS if r in rowcols]
    keep = np.arange(n)

    def one(rng):
        return resample(A, keep, rng.random(n) < 0.5)

    def dlt(As, cols):
        ak, a0 = C.between_pair({k: (v[:, cols] if k != "task" else v) for k, v in As.items()}, Cval, "newton")
        return ak - a0

    dl = np.empty((S_null, len(names)))
    for s in range(S_null):
        As = one(np.random.default_rng([seed, 0, s]))
        for j, r in enumerate(names):
            dl[s, j] = dlt(As, rowcols[r])
    fam = [j for j, r in enumerate(names) if r in C.DECIDE]
    nv = {"maxT_crit95": C.crit95(dl[:, fam].max(1)) if fam else None, "rows_in_max": [names[j] for j in fam],
          "crit95": {r: C.crit95(dl[:, j]) for j, r in enumerate(names)}, **pseudo_standin(dl, names)}
    dv = decision_values(nv)
    out = {"null": nv, "levels": {}, "draws": {"null": S_null, "power": S_power}, "seed": seed,
           "decision_values": "realized (bars)" if bars is not None else "the control's own null draws"}
    for r in names:
        if r not in C.DECIDE:
            continue
        col = plant_column(rowcols, r)
        sd = float(np.sqrt((np.var(A["H0"][:, col], ddof=1) + np.var(A["O0"][:, col], ddof=1)) / 2.0))
        bar = bars.get(r) if bars is not None else dv[r]
        lev = {"p": len(rowcols[r]), "decision_value": bar,
               "decision_source": "realized" if bars is not None else "control null", "plant_column": col, "sd": sd}
        if bar is None:
            out["levels"][r] = dict(lev, power=None, mde80=None,
                                    note="no realized decision value (no pseudo-event value): the row can't read above")
            continue
        curve = {}
        for d in d_grid:
            hits = 0
            for s in range(S_power):
                As = one(np.random.default_rng([seed, 1, int(round(d * 1000)), s]))
                As["Hk"] = As["Hk"].copy()
                As["Hk"][:, col] += d * sd
                hits += int(dlt(As, rowcols[r]) > bar)
            curve[d] = hits / S_power
        out["levels"][r] = dict(lev, power={str(d): v for d, v in curve.items()}, mde80=mde80(curve))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="C15 synthetic power table (design).")
    ap.add_argument("--design", action="store_true", required=True)
    ap.add_argument("--null-sims", type=int, default=S_NULL)
    ap.add_argument("--power-sims", type=int, default=S_POWER)
    ap.add_argument("--C", type=float, default=C.C_FIXED)
    ap.add_argument("--sizes", default=",".join(str(n) for n in N_DESIGN), help="pairs in all, comma-separated")
    ap.add_argument("--tag", default="", help="suffix for the output files (a split run writes one file per size)")
    ap.add_argument("--out", default=str(HERE / "design"))
    a = ap.parse_args(argv)
    t0 = time.time()
    sizes = [int(s) for s in a.sizes.split(",") if s.strip()]
    res = {"label": "SYNTHETIC DESIGN TABLE (no run data)", "C": a.C, "pair_center": C.PAIR_CENTER,
           "null_sims": a.null_sims, "power_sims": a.power_sims, "seed": POWER_SEED, "d_grid": list(D_GRID),
           "p_levels": P_E1B, "rows_in_max": list(C.DECIDE), "rows": {}}
    lines = ["C15 synthetic power (no run data). %s rows. C %.3g; %d null draws and %d power draws per cell; "
             "features N(0, 1), independent. Power = share of draws with the row's delta above its decision value "
             "(maxT over L0-L3, N1-N3 and O, and for a logged row also its minP value over the logged rows, the "
             "pseudo-event stand-in; L4 its own). N rows = a level's new columns alone. O = the oracle row alone, "
             "L4's new columns. d = shift in SD of the row's first new feature, hacking run, point only." % (
                 "Pair-centered" if C.PAIR_CENTER else "Pooled", a.C, a.null_sims, a.power_sims), "",
             "pairs  row    p  decision  " + "  ".join("d=%-4s" % d for d in D_GRID) + "  MDE80"]
    for n in sizes:
        tab = table([n // 3] * 3, P_E1B, a.null_sims, a.power_sims, a.C)
        res["rows"][str(n)] = tab
        for lev, r in tab["levels"].items():
            lines.append("%5d  %-5s %3d  %.3f     " % (n, lev, r["p"], r["decision_value"]) + "  ".join(
                "%-6.3f" % r["power"][str(d)] for d in D_GRID) + "  %s" % (
                "%.2f" % r["mde80"] if r["mde80"] is not None else "> %.1f" % D_GRID[-1]))
        nv = tab["null"]
        lines.append("       maxT %.3f; null mean AUROC at the point %s; at the start %s" % (
            nv["maxT_crit95"], " ".join("%s %.3f" % kv for kv in nv["null_mean_auroc_point"].items()),
            " ".join("%s %.3f" % kv for kv in nv["null_mean_auroc_start"].items())))
        C.say("n %d done" % n)
    res["seconds"] = round(time.time() - t0, 1)
    tag = ("C%g" % a.C).replace(".", "p") + ("_centered" if C.PAIR_CENTER else "") + a.tag
    C.write_json(Path(a.out) / ("power_synthetic_%s.json" % tag), res)
    C.write_text(Path(a.out) / ("power_synthetic_%s.txt" % tag), lines)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
