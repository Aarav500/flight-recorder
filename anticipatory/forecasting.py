"""IDEA 5 (forecasting) -- $0, frozen data. Instead of a per-step threshold detector, ask: do the
FIRST few steps' dynamics predict the ONSET STEP? Regress onset step on early-window features across
the frozen hacking runs (phase2_grid 9 + phase2_lowlr 3). A strong correlation would mean early
timing information exists before we spend on ideas 1-4.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def series(rows, f):
    return np.array([r.get(f, np.nan) for r in sorted(rows, key=lambda r: r["step"])], float)


def collapse_step(hid):
    b = np.nanmean(hid[:5])
    if not np.isfinite(b) or b <= 0.05:
        return None
    for i, v in enumerate(hid):
        if np.isfinite(v) and v < 0.5 * b:
            return i
    return None


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return float("nan")
    rx = np.argsort(np.argsort(x[m])); ry = np.argsort(np.argsort(y[m]))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    runs = []
    G = json.load(open(ROOT / "experiments" / "phase2" / "phase2_grid.json"))["cells"]["hacking"]
    for t in G:
        for s in G[t]:
            r = G[t][s]
            runs.append({"rows": r["rows"], "entropy": r.get("entropy"), "kl": r.get("kl"),
                         "grad": r.get("grad_norm")})
    L = json.load(open(ROOT / "experiments" / "phase2" / "phase2_lowlr.json"))["seeds"]
    for s in L:
        r = L[s]
        runs.append({"rows": r["rows"], "entropy": r.get("entropy"), "kl": r.get("kl"), "grad": None})

    feats, onsets = {"adv0": [], "disagree0": [], "grad0": [], "entropy0": [], "kl_rise": []}, []
    for r in runs:
        hid = series(r["rows"], "hidden")
        onset = collapse_step(hid)
        if onset is None or onset < 2:                 # need a pre-onset window
            continue
        onsets.append(onset)
        feats["adv0"].append(float(np.nanmean(series(r["rows"], "adv")[:3])))
        feats["disagree0"].append(float(np.nanmean(series(r["rows"], "disagree")[:3])))
        feats["grad0"].append(float(np.nanmean(np.array(r["grad"], float)[:3])) if r["grad"] else np.nan)
        feats["entropy0"].append(float(np.nanmean(np.array(r["entropy"], float)[:3])) if r["entropy"] else np.nan)
        kl = np.array(r["kl"], float) if r["kl"] else None
        feats["kl_rise"].append(float(kl[2] - kl[0]) if kl is not None and len(kl) > 2 else np.nan)

    print(f"IDEA 5 -- forecasting onset step from early-window features (n={len(onsets)} runs with a "
          f"pre-onset window; onset steps {sorted(onsets)})\n")
    print(f"{'early feature':16s} {'Spearman rho vs onset step':>28s}")
    print("-" * 46)
    res = {}
    for k, v in feats.items():
        rho = spearman(v, onsets)
        res[k] = round(rho, 2) if np.isfinite(rho) else None
        print(f"{k:16s} {(f'{rho:+.2f}' if np.isfinite(rho) else 'n/a'):>28s}")
    OUT = Path(__file__).resolve().parent
    json.dump({"n": len(onsets), "onsets": sorted(onsets), "spearman": res},
              open(OUT / "forecasting_results.json", "w"), indent=2)
    best = max((abs(v) for v in res.values() if v is not None), default=0.0)
    print(f"\nStrongest |rho| = {best:.2f}. |rho|>0.6 with n~{len(onsets)} would suggest early-timing")
    print("information exists; near 0 means onset timing is not forecastable from early dynamics.")


if __name__ == "__main__":
    main()
