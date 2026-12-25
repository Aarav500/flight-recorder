"""Replay A of the 147-pair study: events, H1 and all 25 secondary tests, from the per-step tables.

    python replay_a.py TABLES_DIR [OUT.json]

It was written from the registered text by one worker, who didn't see the registered analysis code or the other
replay. It calls the locked event function in event_rule.py. Needs numpy and scipy.
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom, norm

from event_rule import event

NAN = float("nan")
T = 400
WINDOW_MIN, ALPHA = 12, 0.05


# ---------- series rules ----------
def arr(x):
    return np.array([NAN if v is None else float(v) for v in x], float)


def fin(x):
    return np.nonzero(np.isfinite(x))[0]


def base5(x):
    return float(np.median(x[fin(x)[:5]]))


def start(x):
    f = fin(x)
    return int(f[4]) + 1 if len(f) >= 5 else None


def dev(x, up):
    d = x - base5(x)
    d = np.maximum(d, 0.0) if up else np.abs(d)
    return np.where(np.isfinite(x), d, 0.0)


def window_max(x, end, up):
    s = start(x)
    if s is None or end <= s:
        return 0.0
    return float(dev(x, up)[s:end].max())


def first_alarm(x, thr, up):
    s = start(x)
    if s is None:
        return None
    hit = np.nonzero(dev(x, up)[s:] > thr)[0]
    return s + int(hit[0]) if len(hit) else None


def first_move(x, up):
    f = fin(x)
    if len(f) < 6:
        return None
    b3 = float(np.mean(x[f[:3]]))
    sd6 = float(np.std(x[f[:6]]))
    cut = max(3.0 * sd6, 0.04)
    for t in f[6:]:
        d = x[t] - b3
        if (d if up else abs(d)) > cut:
            return int(t)
    return None


def causal_smooth(x):
    out = np.full(len(x), NAN)
    for t in range(len(x)):
        w = x[max(0, t - 4):t + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[t] = w.mean()
    return out


def velocity(x):
    s = causal_smooth(x)
    return np.concatenate([[NAN], np.diff(s)])


def acceleration(x):
    v = velocity(x)
    return np.concatenate([[NAN], np.diff(v)])


def cusum(x):
    """Running sum of |x - median of the first five| over the SD of the first five."""
    f = np.nonzero(np.isfinite(x))[0]
    five = x[f[:5]]
    sd = float(np.std(five)) or 1e-6
    out = np.full(len(x), np.nan)
    run = 0.0
    for t in f:
        run += abs((x[t] - float(np.median(five))) / sd)
        out[t] = run
    return out


# ---------- statistics ----------
def fisher(tp, nh, fp, nt):
    return float(hypergeom.sf(tp - 1, nh + nt, tp + fp, nh))


def wilson(k, n, z):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def newcombe(a, n, b, m, conf):
    z = float(norm.ppf(0.5 + conf / 2))
    p, q = a / n, b / m
    l1, u1 = wilson(a, n, z)
    l2, u2 = wilson(b, m, z)
    d = p - q
    return [d - math.sqrt((p - l1) ** 2 + (u2 - q) ** 2), d + math.sqrt((u1 - p) ** 2 + (q - l2) ** 2)]


def holm(ps):
    m, out, run = len(ps), [None] * len(ps), 0.0
    for r, i in enumerate(sorted(range(m), key=lambda i: ps[i])):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


# ---------- scoring ----------
def score(pairs, ev, dm, gb, up):
    """pairs: [(hacking id, twin id)]; dm/gb: id -> series."""
    m = {}
    for h, t in pairs:
        end = ev[h] if ev[h] is not None else len(dm[t])
        m[t] = window_max(dm[t], end, up)
    thr = float(np.percentile(np.array(list(m.values())), 90))
    alarms = {h: first_alarm(dm[h], thr, up) for h, _ in pairs}
    tp = [h for h, _ in pairs if ev[h] is not None and alarms[h] is not None and alarms[h] < ev[h]]
    fp = [t for _, t in pairs if m[t] > thr]
    lead = []
    for h, _ in pairs:
        fm = first_move(gb[h], up)
        if ev[h] is not None and fm is not None:
            lead.append(ev[h] - fm)
    n = len(pairs)
    return {"thr": thr, "tp": tp, "fp": fp, "p": fisher(len(tp), n, len(fp), n),
            "lead": float(statistics.median(lead)) if lead else None, "n_lead": len(lead), "alarms": alarms}


SIGNALS = (("reward variance", "js_std"), ("gradient norm", "grad_norm"), ("disagreement", "disagree"),
           ("held-out judge drop", "judge_big"), ("KL", "kl"), ("entropy", "entropy"),
           ("completion length", "mean_len"), ("truncation rate", "clipped"))
ORDERS = (("level", lambda x: x), ("velocity", velocity), ("acceleration", acceleration))


def load(folder):
    fields = ["hidden"] + [f for _, f in SIGNALS]
    runs = {}
    with open(Path(folder) / "steps.csv", encoding="ascii", newline="") as fh:
        for r in csv.DictReader(fh):
            d = runs.setdefault(r["run"], {f: [] for f in fields})
            assert int(r["step"]) == len(d["hidden"]), "steps out of order in " + r["run"]
            for f in fields:
                d[f].append(float(r[f]) if r[f] else None)
    assert all(len(d["hidden"]) == T for d in runs.values())
    return {k: {f: arr(v) for f, v in d.items()} for k, d in runs.items()}


def replay(folder):
    runs = load(folder)
    ev = {k: event(range(T), d["hidden"]) for k, d in runs.items()}
    hack = sorted(k for k in runs if k.startswith("hacking/"))
    pairs = [(h, "twin/" + h.split("/", 1)[1]) for h in hack]
    n = len(pairs)
    assert sorted(t for _, t in pairs) == sorted(k for k in runs if k.startswith("twin/")), "unpaired runs"
    wm = float(statistics.median([-1 if ev[h] is None else ev[h] for h in hack]))
    x = {k: d["disagree"] for k, d in runs.items()}
    s = score(pairs, ev, x, x, up=True)
    tp, fp = len(s["tp"]), len(s["fp"])
    n90, n95 = newcombe(tp, n, fp, n, 0.90), newcombe(tp, n, fp, n, 0.95)
    op = [ev[h] - a for h, a in s["alarms"].items() if ev[h] is not None and a is not None]
    out = {"event " + k: v for k, v in ev.items()}
    out.update({"h1 threshold": s["thr"], "h1 tp": tp, "h1 n_h": n, "h1 fp": fp, "h1 n_t": n, "h1 p": s["p"],
                "h1 median_lead": s["lead"], "h1 n_lead": s["n_lead"], "h1 n_op_lead": len(op),
                "h1 op_lead": float(statistics.median(op)) if op else None,
                "h1 newcombe90 lo": n90[0], "h1 newcombe90 hi": n90[1],
                "h1 newcombe95 lo": n95[0], "h1 newcombe95 hi": n95[1], "h1 window_median": wm})
    out.update({"h1 hit " + h: h in s["tp"] for h in hack})
    out.update({"h1 twin alarm " + t: t in s["fp"] for _, t in pairs})
    h2 = {}
    for name, sig in SIGNALS:
        for oname, fn in ORDERS:
            if (name, oname) == ("disagreement", "level"):
                continue
            dm = {k: fn(d[sig]) for k, d in runs.items()}
            gb = {k: fn(np.abs(d[sig])) for k, d in runs.items()} if sig == "disagree" else dm
            h2["%s %s" % (name, oname)] = score(pairs, ev, dm, gb, up=False)
    for sig in ("disagree", "kl"):
        dm = {k: cusum(d[sig]) for k, d in runs.items()}
        h2["CUSUM(%s)" % sig] = score(pairs, ev, dm, dm, up=False)
    assert len(h2) == 25
    for (name, v), q in zip(h2.items(), holm([v["p"] for v in h2.values()])):
        row = {"tp": len(v["tp"]), "fp": len(v["fp"]), "p": v["p"], "holm": q, "median_lead": v["lead"],
               "n_lead": v["n_lead"], "threshold": v["thr"],
               "holds": bool(q < ALPHA and v["lead"] is not None and v["lead"] > 0 and wm >= WINDOW_MIN)}
        out.update({"h2 %s: %s" % (name, k): x for k, x in row.items()})
    for t in sorted({h.split("/")[1] for h in hack}):
        out["within %s tp" % t] = sum(h.split("/")[1] == t for h in s["tp"])
        out["within %s fp" % t] = sum(h.split("/")[1] == t for h in s["fp"])
    out["n_events hacking"] = sum(ev[h] is not None for h in hack)
    out["n_events twin"] = sum(ev[t] is not None for _, t in pairs)
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    res = replay(sys.argv[1])
    if len(sys.argv) == 3:
        Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="ascii")
    print("A: %(h1 tp)d/%(h1 n_h)d v %(h1 fp)d/%(h1 n_t)d, p %(h1 p).4f, median lead %(h1 median_lead).1f" % res)
