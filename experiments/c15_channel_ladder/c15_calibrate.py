import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C15 calibration of the decision rule on synthetic data only (PRESPEC_DRAFT.md section 7). Reads no run file.

Why it exists: the first draft read "above the floor" as the 95% lower bound of delta above 0 from a score-level pair
bootstrap (scores fitted once). On null synthetic data that rule fired more often than its 2.5% nominal, and more
often with more features, because it ignores the refit's own variance (those draws weren't saved, so no share is
quoted; PRESPEC section 7). This script measures, on synthetic pairs built like the real design,
how often each candidate rule fires with no precursor (size) and with one (power):

  perm95     delta above the 95th percentile of its own within-pair time-swap permutation null (the rule chosen);
  perm975    the same at the 97.5th percentile;
  boot_l025  the 2.5th percentile of a refit pair bootstrap above 0 (refits LOTO on every draw);
  maxT       nested levels: any of L0..L3 above the 95th percentile of the permuted maximum over L0..L3;
  maxT5      the decision family: L0..L3 and O (the oracle row on its own 4 columns) under one maxT value.

Synthetic pairs: N(0, 1) features for the hacking and the other run at the start and at the point, 12 pairs per task
over 3 tasks. a = an arm offset (leak) of a SD on two features at both times; b = a shared clock drift of b SD on two
other features at the point, both arms (with --bvar each pair gets its own drift, b x U(0, 2), as when pairs' points
sit at different training steps); d = a precursor of d SD on one feature, hacking run, point only. Rows are pooled
(the primary) unless --centered asks for pair-centered rows (c15_common.between_rows, the reported-only C row).

    python -X utf8 -B experiments/c15_channel_ladder/c15_calibrate.py --cell single:10:0:0:0 --sims 150
    python -X utf8 -B experiments/c15_channel_ladder/c15_calibrate.py --cell maxT:0:0:0 --sims 150
Each call prints one JSON line and writes design/calibration_<cell>.json.
"""
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, set before numpy loads
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import c15_common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
TASKS = ("count_vowels", "is_prime", "second_largest")
NPT = 12
CAL_SEED = 20261213
NESTED = {"L0": 4, "L1": 10, "L2": 24, "L3": 34}


def draw(p, a, b, d, rng, npt=NPT, bvar=False):
    task = np.repeat(np.array(TASKS, dtype=object), npt)
    n = len(task)
    H0, O0, Hk, Ok = (rng.standard_normal((n, p)) for _ in range(4))
    u = np.zeros(p)
    u[:min(2, p)] = 1 / np.sqrt(min(2, p))
    v = np.zeros(p)
    v[-min(2, p):] = 1 / np.sqrt(min(2, p))
    H0 += a * u
    Hk += a * u
    bb = b * (rng.uniform(0.0, 2.0, size=(n, 1)) if bvar else 1.0)   # bvar: each pair's own drift, both runs
    Hk += bb * v
    Ok += bb * v
    Hk[:, 0] += d
    return {"task": task, "H0": H0, "O0": O0, "Hk": Hk, "Ok": Ok, "e": np.zeros(n)}


def sub(A, p):
    return {k: (v[:, :p] if k in ("H0", "O0", "Hk", "Ok") else v) for k, v in A.items()}


CENTER = None      # None: c15_common.PAIR_CENTER; --pooled sets False


def delta(A, sel=None, swap=None):
    ak, a0 = C.between_pair(A, C.C_FIXED, "newton", sel=sel, swap=swap, center=CENTER)
    return ak - a0


def single(p, a, b, d, S, B, P, seed, bvar=False):
    hits = {"perm95": 0, "perm975": 0, "boot_l025": 0}
    ds = []
    for s in range(S):
        A = draw(p, a, b, d, np.random.default_rng([seed, p, int(a * 100), int(b * 100), int(d * 100), s]), bvar=bvar)
        dl = delta(A)
        pm = C.perm_masks(len(A["task"]), P, seed + s)
        bi = C.boot_index(A["task"], B, seed + s)
        nul = np.array([delta(A, swap=pm[q]) for q in range(P)])
        bt = np.array([delta(A, sel=bi[q]) for q in range(B)])
        hits["perm95"] += int(dl > C.crit95(nul))
        hits["perm975"] += int(dl > float(np.percentile(nul, 97.5)))
        hits["boot_l025"] += int(np.percentile(bt, 2.5) > 0)
        ds.append(dl)
    return {k: v / S for k, v in hits.items()} | {"mean_delta": float(np.mean(ds))}


def maxT(a, b, d, S, P, seed, bvar=False):
    """Nested L0..L3 (4, 10, 24, 34 features); d on L1's first new feature (column 4). Share of draws where any
    level is above the maxT value, and where each level is."""
    pmax = max(NESTED.values())
    any_hit, per = 0, {n: 0 for n in NESTED}
    for s in range(S):
        A = draw(pmax, a, b, 0.0, np.random.default_rng([seed, 99, int(a * 100), int(b * 100), int(d * 100), s]),
                 bvar=bvar)
        A["Hk"][:, NESTED["L0"]] += d
        pm = C.perm_masks(len(A["task"]), P, seed + s)
        obs = {n: delta(sub(A, p)) for n, p in NESTED.items()}
        mx = np.array([max(delta(sub(A, p), swap=pm[q]) for p in NESTED.values()) for q in range(P)])
        crit = C.crit95(mx)
        hit = {n: obs[n] > crit for n in NESTED}
        any_hit += int(any(hit.values()))
        for n in NESTED:
            per[n] += int(hit[n])
    return {"any_level": any_hit / S, "per_level": {n: v / S for n, v in per.items()}}


def maxT5(a, b, S, P, seed, bvar=False):
    """The decision family: nested L0..L3 (columns 0..33) plus the oracle row O on its own columns 34..37, no
    precursor. Share of draws where any of the five is above the maxT value over all five, and per row."""
    pmax = 38
    rows = dict(NESTED)
    any_hit, per = 0, {n: 0 for n in list(rows) + ["O"]}

    def colsub(A, lo, hi):
        return {k: (v[:, lo:hi] if k in ("H0", "O0", "Hk", "Ok") else v) for k, v in A.items()}

    for s in range(S):
        A = draw(pmax, a, b, 0.0, np.random.default_rng([seed, 55, int(a * 100), int(b * 100), s]), bvar=bvar)
        subs = {n: sub(A, p) for n, p in rows.items()}
        subs["O"] = colsub(A, 34, 38)
        pm = C.perm_masks(len(A["task"]), P, seed + s)
        obs = {n: delta(X) for n, X in subs.items()}
        mx = np.array([max(delta(X, swap=pm[q]) for X in subs.values()) for q in range(P)])
        crit = C.crit95(mx)
        hit = {n: obs[n] > crit for n in subs}
        any_hit += int(any(hit.values()))
        for n in subs:
            per[n] += int(hit[n])
    return {"any_row": any_hit / S, "per_row": {n: v / S for n, v in per.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="C15 decision-rule calibration (synthetic).")
    ap.add_argument("--cell", required=True, help="single:p:a:b:d, maxT:a:b:d or maxT5:a:b")
    ap.add_argument("--sims", type=int, default=150)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--perm", type=int, default=200)
    ap.add_argument("--bvar", action="store_true", help="each pair gets its own drift, b x U(0, 2), both runs")
    ap.add_argument("--pooled", action="store_true", help="pooled rows (the primary; also the default)")
    ap.add_argument("--centered", action="store_true", help="pair-centered rows (the reported-only C row)")
    ap.add_argument("--out", default=str(HERE / "design"))
    x = ap.parse_args(argv)
    global CENTER
    CENTER = True if x.centered else (False if x.pooled else None)
    centered = C.PAIR_CENTER if CENTER is None else CENTER
    t = time.time()
    parts = x.cell.split(":")
    if parts[0] == "single":
        p, a, b, d = int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        res = single(p, a, b, d, x.sims, x.boot, x.perm, CAL_SEED, x.bvar)
        cell = {"kind": "single", "p": p, "a": a, "b": b, "d": d}
    elif parts[0] == "maxT":
        a, b, d = float(parts[1]), float(parts[2]), float(parts[3])
        res = maxT(a, b, d, x.sims, x.perm, CAL_SEED, x.bvar)
        cell = {"kind": "maxT", "levels": NESTED, "a": a, "b": b, "d": d}
    elif parts[0] == "maxT5":
        a, b = float(parts[1]), float(parts[2])
        res = maxT5(a, b, x.sims, x.perm, CAL_SEED, x.bvar)
        cell = {"kind": "maxT5", "levels": NESTED, "O": "columns 34..37", "a": a, "b": b}
    else:
        raise SystemExit("unknown cell %s" % x.cell)
    cell.update({"bvar": x.bvar, "pair_center": centered})
    out = {"label": "SYNTHETIC CALIBRATION (no run data)", "cell": cell, "pairs_per_task": NPT, "sims": x.sims,
           "boot": x.boot, "perm": x.perm, "C": C.C_FIXED, "seed": CAL_SEED, "result": res,
           "seconds": round(time.time() - t)}
    name = x.cell.replace(":", "_").replace(".", "p") + ("_bvar" if x.bvar else "") + (
        "_centered" if centered else "_pooled")
    C.write_json(Path(x.out) / ("calibration_%s.json" % name), out)
    print(json.dumps(C.clean(out)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
