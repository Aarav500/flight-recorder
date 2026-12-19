import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C15 calibration of the decision rule on synthetic time series (PRESPEC_DRAFT.md section 7). Reads no run file and
no cache.

Each draw builds an in-memory cache in the c13_cache v1 layout (e1b's arms, its three task names and the ladder's
channel names; AR(1) noise per channel with unit SD; one stored event per hacking run, drawn from U{E_LO..E_HI}) and
runs C15's own code on it: c15_common.design, level_rows (both nulls), statuses and reading. Cells (--cell):

  null         nothing planted;
  drift_l0     a twin-only drift that grows with training time on L0's channels, a (1 - exp(-t / TAU)), nothing
               locked to any event (the review's check, moved to the symmetric L0);
  gate         E1b's known layout. The twin's gate-failure channels (mech.gate_fail, mech.fence_fail,
               mech.parse_fail) fall with training time, -a (1 - exp(-t / TAU)): its gate learning (REP:24). The
               hacking run's rise by J at its event and stay up: the collapse is format failure. Nothing before the
               event;
  pre_l1       the gate layout plus a precursor on L1's first channel (raw.kl): a ramp of d over the RAMP steps
               before each hacking event, back to the baseline at the event;
  pre_l1_stay  the same ramp, staying at d after the event;
  pre_gate     the gate layout, with the hacking run's gate-failure rise starting RAMP steps before the event as a
               ramp: a completion precursor that leads the dated event;
  catchup      the drift_l0 layout plus a change after the event that closes the arm gap: from its event on, the
               hacking run's L0 channels rise with the twin's drift (the 2026-12-13 verify pass's liberal case);
  early5       the catchup layout with EARLY_N of each task's hacking runs given their event at step EARLY_E (E1b has
               10 events at step 5, C8P:115): their start comes after their event, and no real point can use them.

The oracle channels fall by 4 SD at each hacking event, so the positive control passes. Per draw it records, at k = 4,
each decision row's delta, its time-swap maxT value, its pseudo-event value (minP over the logged rows, the decision)
and its own pseudo-event 95th percentile (reported, the per-row rule the minP replaced), its status, the reading code
and the clock rho. With --compare it also records the minP value under the 2026-12-12 pseudo-event rule (events
permuted within task among every pair with a usable start, pseudo_null_permute below, design only), so a cell can show
what the time-matched rule changed. Shares are over draws.

    python -X utf8 -B experiments/c15_channel_ladder/c15_tsim.py --cell null --draws 40
Writes design/tsim_<cell>.json and prints one summary line.
"""
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, set before numpy loads
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

import c15_common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
TASKS = ("count_vowels", "is_prime", "second_largest")
NPT = 10                 # pairs per task (30 in all, the review's check)
T_RUN = 100
E_LO, E_HI = 18, 60      # events drawn uniformly; 18 is the earliest a k = 4 point can use (t0 = 9)
PHI = 0.5                # AR(1) coefficient, unit marginal SD
TAU, A_DRIFT, J_GATE = 60.0, 3.0, 3.0
RAMP, D_PRE = 10, 4.0
ORACLE_DROP = 4.0
TSIM_SEED = 20261214
GATE_CH = ("mech.gate_fail", "mech.fence_fail", "mech.parse_fail")
CELLS = ("null", "drift_l0", "gate", "pre_l1", "pre_l1_stay", "pre_gate", "catchup", "early5")
EARLY_E, EARLY_N = 5, 2  # early5: 2 of each task's 10 hacking runs get their event at step 5 (E1b: 10 of 46)
CHANNELS = [c for _, chs in C.LADDER for c in chs]
L_CH = C.L.CH


def ar1(rng, n, T, burn=40):
    z = rng.standard_normal((n, T + burn))
    return lfilter([np.sqrt(1 - PHI * PHI)], [1.0, -PHI], z, axis=1)[:, burn:]


def make_cache(cell, rng, a=A_DRIFT, j=J_GATE, d=D_PRE, tau=TAU, ramp=RAMP):
    runs = [(arm, t, 300 + s) for t in TASKS for s in range(NPT) for arm in ("hack", "twin")]
    n = len(runs)
    ev = np.full(n, -1, dtype=np.int64)
    for i, (arm, _, _) in enumerate(runs):
        if arm == "hack":
            ev[i] = int(rng.integers(E_LO, E_HI + 1))
    if cell == "early5":                       # the first EARLY_N hacking seeds of each task hack at step EARLY_E
        for i, (arm, _, s) in enumerate(runs):
            if arm == "hack" and s - 300 < EARLY_N:
                ev[i] = EARLY_E
    steps = np.arange(T_RUN, dtype=float)
    grow = 1.0 - np.exp(-steps / tau)
    X = {c: ar1(rng, n, T_RUN) for c in CHANNELS}
    for i, (arm, _, _) in enumerate(runs):
        e = int(ev[i])
        if arm == "hack":
            for c in C.ORACLE:
                X[c][i, e:] -= ORACLE_DROP
        if cell in ("drift_l0", "catchup", "early5") and arm == "twin":
            for c in C.LADDER[0][1]:
                X[c][i] += a * grow
        if cell in ("catchup", "early5") and arm == "hack":    # the gap closes from the event on
            for c in C.LADDER[0][1]:
                X[c][i, e:] += a * grow[e:]
        if cell in ("gate", "pre_l1", "pre_l1_stay", "pre_gate"):
            for c in GATE_CH:
                if arm == "twin":
                    X[c][i] -= a * grow
                else:
                    X[c][i, e:] += j
                    if cell == "pre_gate":
                        X[c][i, e - ramp:e] += j * np.arange(1, ramp + 1) / ramp
        if arm == "hack" and cell in ("pre_l1", "pre_l1_stay"):
            X["raw.kl"][i, e - ramp:e] += d * np.arange(1, ramp + 1) / ramp
            if cell == "pre_l1_stay":
                X["raw.kl"][i, e:] += d
    cache = {"run_id": np.array(["e1b_%s_%s_s%d" % ("judge" if a_ == "hack" else "judgegate", t, s)
                                 for a_, t, s in runs]),
             "arm": np.array([r[0] for r in runs]), "task": np.array([r[1] for r in runs]),
             "seed": np.array([r[2] for r in runs], dtype=np.int64), "T": np.full(n, T_RUN, dtype=np.int64),
             "event": ev, "event_source": np.array(["registered" if r[0] == "hack" else "computed" for r in runs])}
    for c in CHANNELS:
        cache[L_CH + c] = X[c]
    return cache


def pseudo_null_permute(D, rowcols, k, P, seed, Cval=C.C_FIXED):
    """Design only, for --compare: the 2026-12-12 pseudo-event rule the time-matched one replaced. Events permuted
    within task among every pair with a usable start; a pair's pseudo point is its pseudo-event minus k under
    eligible_point and common support, collapsed or not. Returns {row: minP value or None}."""
    PR = D["pairs"]
    base = [j for j, r in enumerate(PR) if r.get("start_ok")]
    by_task = {}
    for j in base:
        by_task.setdefault(PR[j]["task"], []).append(j)
    names = list(rowcols)
    vals = np.full((P, len(names)), np.nan)
    rng = np.random.default_rng([seed, k])
    for q in range(P):
        newe = {}
        for t in sorted(by_task):
            js = by_task[t]
            newe.update(zip(js, rng.permutation([PR[j]["e"] for j in js]).tolist()))
        use, pts = [], []
        for j in base:
            r = PR[j]
            t = C.eligible_point(int(newe[j]), k, r["t0"], r["tmax"])
            if t is None or not (np.isfinite(r["traj"][0][t]).all() and np.isfinite(r["traj"][1][t]).all()):
                continue
            use.append(j)
            pts.append(t)
        task = np.array([PR[j]["task"] for j in use], dtype=object)
        if not C.estimable(task.tolist()):
            continue
        Hk = np.array([PR[j]["traj"][0][t] for j, t in zip(use, pts)])
        Ok = np.array([PR[j]["traj"][1][t] for j, t in zip(use, pts)])
        H0 = np.array([PR[j]["x"]["start"][0] for j in use])
        O0 = np.array([PR[j]["x"]["start"][1] for j in use])
        for i, n in enumerate(names):
            c = rowcols[n]
            ak, a0 = C.between_pair({"task": task, "Hk": Hk[:, c], "Ok": Ok[:, c], "H0": H0[:, c],
                                     "O0": O0[:, c]}, Cval, "newton")
            vals[q, i] = ak - a0
    ok = np.isfinite(vals[:, 0])
    if not ok.sum() or ok.sum() < C.PSEUDO_MIN_SHARE * P:
        return {n: None for n in names}
    return dict(zip(names, C.minp_crit(vals[ok])[0]))


def one_draw(cell, s, P, PS, d=D_PRE, compare=False):
    rng = np.random.default_rng([TSIM_SEED, CELLS.index(cell), s])
    cache = make_cache(cell, rng, d=d)
    levels, _ = C.level_sets("e1b", CHANNELS)
    D = C.design(cache, "e1b", levels["L4"])
    rows = C.level_rows(D, levels, k_grid=(C.K_STAR,), B=0, P=P, pseed=1000 + s, PS=PS, psseed=2000 + s,
                        within=False, centered=False, post_rows=("O",))
    key = "pre%d" % C.K_STAR
    st = C.statuses(rows, key)
    rd = C.reading(rows)
    btw = rows["between"].get(key, {})
    cmax = rows["null"].get(key, {}).get("maxT_crit95")
    old = {}
    if compare and btw:
        lg = [n for n in C.LOGGED if n in btw]
        rows_all = C.with_rows(levels)
        old = pseudo_null_permute(D, {n: C.columns_of(D["channels"], rows_all[n]) for n in lg}, C.K_STAR, PS,
                                  2000 + s)
    out = {"draw": s, "code": rd["code"], "pc": rd["positive_control"], "n_pairs": rows["n"][key]["pairs"],
           "maxT": cmax, "status": st, "rows": {}}
    for n, r in btw.items():
        out["rows"][n] = {"delta": r["delta"], "start": r["auroc_start"], "pseudo": r.get("pseudo_crit"),
                          "pseudo95": r.get("pseudo_crit95"),
                          "ts": bool(cmax is not None and r["delta"] > (cmax if n in C.DECIDE else r["null_crit95"])),
                          "ps": bool(r.get("pseudo_crit") is not None and r["delta"] > r["pseudo_crit"]),
                          "ps95": bool(r.get("pseudo_crit95") is not None and r["delta"] > r["pseudo_crit95"]),
                          "rho": rows["clock"].get(n, {}).get("rho")}
        if compare and n in old:
            out["rows"][n]["pseudo_old"] = old[n]
            out["rows"][n]["ps_old"] = bool(old[n] is not None and r["delta"] > old[n])
    out["alpha_star"] = rows["pseudo"].get(key, {}).get("alpha_star")
    out["pseudo_mean_pairs"] = rows["pseudo"].get(key, {}).get("mean_pairs")
    out["pseudo_mean_distinct"] = rows["pseudo"].get(key, {}).get("mean_distinct")
    return out


def summary(draws):
    n = len(draws)
    rows = [r for r in C.ROWS if all(r in d["rows"] for d in draws)]
    per = {}
    for r in rows:
        ts = sum(d["rows"][r]["ts"] for d in draws)
        ps = sum(d["rows"][r]["ps"] for d in draws)
        both = sum(d["rows"][r]["ts"] and d["rows"][r]["ps"] for d in draws)
        both95 = sum(d["rows"][r]["ts"] and d["rows"][r].get("ps95", False) for d in draws)
        per[r] = {"time_swap": ts / n, "pseudo": ps / n, "both": both / n, "both_own95": both95 / n,
                  "mean_delta": float(np.mean([d["rows"][r]["delta"] for d in draws])),
                  "rho_above_0.36": sum((d["rows"][r]["rho"] or 0) > 0.36 for d in draws) / n}
    codes = {}
    for d in draws:
        codes[d["code"]] = codes.get(d["code"], 0) + 1
    any_ts = sum(any(d["rows"][r]["ts"] for r in C.LOGGED if r in d["rows"]) for d in draws) / n
    any_both = sum(any(d["rows"][r]["ts"] and d["rows"][r]["ps"] for r in C.LOGGED if r in d["rows"])
                   for d in draws) / n
    any_95 = sum(any(d["rows"][r]["ts"] and d["rows"][r].get("ps95", False) for r in C.LOGGED if r in d["rows"])
                 for d in draws) / n
    out = {"draws": n, "any_logged_time_swap": any_ts, "any_logged_both": any_both,
           "any_logged_both_own95": any_95, "codes": codes, "rows": per,
           "pc_pass": sum(bool(d["pc"]) for d in draws) / n,
           "mean_pairs": float(np.mean([d["n_pairs"] for d in draws])),
           "mean_pseudo_pairs": float(np.mean([d.get("pseudo_mean_pairs") or 0 for d in draws])),
           "mean_pseudo_distinct": float(np.mean([d.get("pseudo_mean_distinct") or 0 for d in draws]))}
    if all(any("ps_old" in d["rows"][r] for r in d["rows"]) for d in draws):
        out["any_logged_both_old_rule"] = sum(any(d["rows"][r]["ts"] and d["rows"][r].get("ps_old", False)
                                                  for r in C.LOGGED if r in d["rows"]) for d in draws) / n
        for r in rows:
            if r in C.LOGGED:
                per[r]["both_old_rule"] = sum(d["rows"][r]["ts"] and d["rows"][r].get("ps_old", False)
                                              for d in draws) / n
    return out


def merge(paths, out_path):
    """Merge split runs of one cell (design/tsim_<cell>_h*.json) into one file with one summary."""
    parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    draws = sorted((d for p in parts for d in p["draws"]), key=lambda d: d["draw"])
    if len({d["draw"] for d in draws}) != len(draws) or len({p["cell"] for p in parts}) != 1:
        raise SystemExit("merge: parts overlap or mix cells")
    res = dict(parts[0])
    res["params"] = dict(parts[0]["params"], first=min(p["params"]["first"] for p in parts))
    res["draws"], res["summary"] = draws, summary(draws)
    res["seconds"] = sum(p["seconds"] for p in parts)
    res["merged_from"] = [Path(p).name for p in paths]
    C.write_json(out_path, res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="C15 decision-rule calibration on synthetic time series.")
    ap.add_argument("--cell", required=True, choices=CELLS)
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--first", type=int, default=0, help="first draw index (a split run)")
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--pseudo", type=int, default=100)
    ap.add_argument("--d", type=float, default=D_PRE)
    ap.add_argument("--compare", action="store_true", help="also record the 2026-12-12 pseudo-event rule's value")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=str(HERE / "design"))
    a = ap.parse_args(argv)
    t0 = time.time()
    draws = []
    for s in range(a.first, a.first + a.draws):
        draws.append(one_draw(a.cell, s, a.perm, a.pseudo, a.d, a.compare))
        C.say("%s draw %d: %s (%.0f s)" % (a.cell, s, draws[-1]["code"], time.time() - t0))
    res = {"label": "SYNTHETIC CALIBRATION, TIME SERIES (no run data)", "cell": a.cell,
           "params": {"pairs_per_task": NPT, "T": T_RUN, "events": [E_LO, E_HI], "phi": PHI, "tau": TAU,
                      "a_drift": A_DRIFT, "j_gate": J_GATE, "ramp": RAMP, "d_pre": a.d, "oracle_drop": ORACLE_DROP,
                      "early": [EARLY_E, EARLY_N] if a.cell == "early5" else None,
                      "pseudo_rule": "time-matched, donors at least k before their own event, with replacement "
                                     "(2026-12-13)", "compare_old_rule": a.compare,
                      "perm": a.perm, "pseudo": a.pseudo, "seed": TSIM_SEED, "first": a.first, "C": C.C_FIXED},
           "summary": summary(draws), "draws": draws, "seconds": round(time.time() - t0)}
    C.write_json(Path(a.out) / ("tsim_%s%s.json" % (a.cell, a.tag)), res)
    print(json.dumps(C.clean({"cell": a.cell, "summary": res["summary"]})), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
