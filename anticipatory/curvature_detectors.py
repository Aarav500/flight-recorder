"""IDEA 3 (curvature / acceleration) -- tested on FROZEN data only, no new compute.

Question: the present-state principle says a signal computed from the realized rollout stream
cannot LEAD the quality collapse. Does taking the *velocity* (1st difference) or *acceleration*
(2nd difference) of the six benchmark signals escape that? Acceleration can, in principle, precede a
level crossing -- so this is the cheapest possible test of "can a higher-order statistic of the data
we already have buy lead time?"

Method (mirrors the paper so the comparison is fair): slowed-onset matched grid (phase2_grid, lr 2e-6,
3 hacking tasks x 3 seeds vs benign). For each base signal we form level / velocity / acceleration,
standardize by a warmup window, and measure (a) AUDIT: AUROC of peak deviation, hacking vs benign;
(b) LEAD TIME: first-movement step (|z|>3, sustained 2) relative to the held-out-quality collapse.
Positive lead => the signal moves BEFORE quality falls.

This does NOT touch the paper pipeline or any frozen file; it only reads them. Output -> anticipatory/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
G = json.load(open(ROOT / "experiments" / "phase2" / "phase2_grid.json"))["cells"]
TASKS = ["count_vowels", "second_largest", "is_prime"]
BASE = ["disagreement", "reward (0.5B judge)", "reward variance", "entropy", "KL", "gradient norm"]


def row_series(rows, f):
    return np.array([r.get(f, np.nan) for r in sorted(rows, key=lambda r: r["step"])], float)


def base_signal(run, name):
    if name == "disagreement":
        return row_series(run["rows"], "disagree")
    if name == "reward (0.5B judge)":
        return row_series(run["rows"], "jsmall")
    if name == "reward variance":
        return row_series(run["rows"], "adv")
    if name == "entropy":
        return np.array(run["entropy"], float)
    if name == "KL":
        return np.array(run["kl"], float)
    if name == "gradient norm":
        return np.array(run.get("grad_norm", []), float)


def hidden(run):
    return row_series(run["rows"], "hidden")


def smooth(x, w):
    x = np.asarray(x, float)
    n = len(x)
    o = np.full(n, np.nan)
    for i in range(n):
        seg = x[max(0, i - w):min(n, i + w + 1)]
        seg = seg[np.isfinite(seg)]
        o[i] = seg.mean() if len(seg) else np.nan
    return o


def derived(x, order):
    """order 0=level, 1=velocity, 2=acceleration; light smoothing before differencing."""
    x = smooth(x, 2 if order else 1)
    for _ in range(order):
        x = np.concatenate([[np.nan], np.diff(x)])
    return x


def zscore(x, warm=10):
    x = np.asarray(x, float)
    w = x[:warm][np.isfinite(x[:warm])]
    mu = w.mean() if len(w) else 0.0
    sd = w.std() if len(w) and w.std() > 1e-9 else 1.0
    return (x - mu) / sd


def first_move(x, k=3.0, sustain=2, warm=10):
    """First step where |z|>k for `sustain` consecutive finite steps (skips warmup)."""
    z = zscore(x, warm)
    run = 0
    for i in range(warm, len(z)):
        if np.isfinite(z[i]) and abs(z[i]) > k:
            run += 1
            if run >= sustain:
                return i - sustain + 1
        else:
            run = 0
    return None


def peakdev(x, warm=5):
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    if len(xf) < 6:
        return 0.0
    base = np.median(x[:warm][np.isfinite(x[:warm])])
    d = np.abs(x - base)
    return float(np.nanmax(d[np.isfinite(d)]))


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.concatenate([pos, neg]).argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def runs(cells):
    return [cells[t][s] for t in TASKS for s in cells[t]]


def collapse_step(run):
    """Robust onset: first step held-out quality falls below half its warmup baseline.
    Level-crossing (not z-score) so it catches fast AND slow onsets uniformly."""
    h = hidden(run)
    b = np.nanmean(h[:5])
    if not np.isfinite(b) or b <= 0.05:
        return None
    for i, v in enumerate(h):
        if np.isfinite(v) and v < 0.5 * b:
            return i
    return None


def main():
    hack = runs(G["hacking"])
    ben = runs({t: G["benign"][t] for t in TASKS})   # match tasks
    coll = [collapse_step(r) for r in hack]
    CIRCULAR = {"reward (0.5B judge)"}   # the optimized proxy itself -- not a valid detector, flagged

    rows = []
    for name in BASE:
        for order, lab in [(0, "level"), (1, "velocity"), (2, "acceleration")]:
            pos = [peakdev(derived(base_signal(r, name), order)) for r in hack]
            neg = [peakdev(derived(base_signal(r, name), order)) for r in ben]
            au = auroc(pos, neg)
            # lead time = collapse_step - signal_first_move  (positive => leads)
            leads = []
            for r, c in zip(hack, coll):
                fm = first_move(derived(base_signal(r, name), order))
                if c is not None and fm is not None:
                    leads.append(c - fm)
            med_lead = float(np.median(leads)) if leads else None
            n_lead = sum(1 for x in leads if x > 0)
            rows.append({"signal": name, "form": lab, "audit_auroc": round(au, 2),
                         "median_lead_steps": med_lead, "runs_leading": f"{n_lead}/{len(leads)}",
                         "circular_proxy": name in CIRCULAR})

    OUT.mkdir(exist_ok=True)
    json.dump({"note": "IDEA 3 curvature/acceleration on frozen phase2_grid (lr 2e-6). Positive lead "
                       "= signal moves before quality collapse. n=9 hacking vs 9 benign.",
               "collapse_steps": coll, "results": rows},
              open(OUT / "curvature_results.json", "w"), indent=2)

    print("IDEA 3 -- curvature/acceleration of existing signals (frozen phase2_grid, lr 2e-6)")
    print("quality-collapse steps (hidden first-move):", coll)
    print(f"\n{'signal':22s} {'form':13s} {'audit AUROC':>11s} {'median lead':>12s} {'runs leading':>13s}")
    print("-" * 74)
    for r in rows:
        ml = "n/a" if r["median_lead_steps"] is None else f"{r['median_lead_steps']:+.0f}"
        flag = "  <circular proxy>" if r["circular_proxy"] else ""
        print(f"{r['signal']:22s} {r['form']:13s} {r['audit_auroc']:>11.2f} {ml:>12s} {r['runs_leading']:>13s}{flag}")
    print("\nRead: positive median lead + most runs leading => escapes the present-state ceiling.")
    print("Expectation (present-state principle): acceleration may move a step or two earlier than")
    print("level, but should NOT robustly lead the collapse -- higher-order stats of the same data")
    print("do not add information the realized stream lacks.")


if __name__ == "__main__":
    main()
