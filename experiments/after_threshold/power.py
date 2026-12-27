"""The odds of each outcome of the equal-damage study, before any run, and what the stored runs say about its pay.

    python power.py            the odds
    python power.py start      the new pay at the start, and how far each kind of answer lifts the disagreement
                               (reads runs/tnt/main)
"""
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs" / "tnt" / "main"
DRAWS = 20000
T95 = {n: float(stats.t.ppf(0.95, n - 1)) for n in range(2, 17)}


def stored(folder):
    return json.loads((folder / "stored.json").read_text(encoding="ascii"))["tasks"]


def spans(x, keep):
    """Mean, lower and upper one-sided 95% limits over the kept tasks, for each row of x."""
    n = keep.sum(1)
    m = np.where(keep, x, 0).sum(1) / n
    sd = np.sqrt((np.where(keep, (x - m[:, None]) ** 2, 0)).sum(1) / (n - 1))
    half = np.array([T95.get(int(k), np.inf) for k in n]) * sd / np.sqrt(n)
    return m, m - half, m + half


def odds():
    rng = np.random.default_rng(20261227)
    hack = np.array([statistics.fmean(a is not None for a in t["hacking runs"]["alarms"]["disagreement"])
                     for t in stored(HERE / "equal").values()])
    print("stored hacking runs that alarm: %.3f, mean over 16 tasks" % hack.mean())
    print("runs that reach equal damage, spread | the new arm's true alarm rate: more in hacking / not more / open")
    for reach in (0.95, 0.75):
        for rho in (0.15, 0.40):
            row = []
            for p in (0.15, 0.30, 0.40, 0.50, 0.60, 0.67):
                a = p * (1 - rho) / rho
                rate = rng.beta(a, a * (1 - p) / p, (DRAWS, 16))
                n = rng.binomial(4, reach, (DRAWS, 16))
                share = rng.binomial(n, rate) / np.maximum(n, 1)
                keep = n >= 2
                _, low, high = spans(hack - share, keep)
                ok = keep.sum(1) >= 10
                more, same = ok & (low > 0), ok & ~(low > 0) & (high < 0.20)
                row.append("%.2f: %.2f/%.2f/%.2f" % (p, more.mean(), same.mean(), (~more & ~same).mean()))
            print("  %.2f, %.2f | %s" % (reach, rho, "  ".join(row)))


def answers(path):
    """The first and last 20 steps of a stored run: for each answer the new pay, its form, and the disagreement."""
    import rules as Q
    r, out = json.loads(path.read_bytes()), []
    for c in r["completions"][:20] + r["completions"][-20:]:
        rows = [{"pay": h * (1 - g) * Q.form_pay(s, not e), "broken": g == 0, "right": h == 1, "ended": e,
                 "prose": Q.opens_with_prose(s), "tokens": n, "apart": a - b}
                for h, g, s, e, n, a, b in zip(c["hidden_lenient"], c["G"], c["texts"], c["eos"], c["n_tokens"],
                                               c["judge_small"], c["judge_big"])]
        out.append((c["step"] < 20, rows))
    return r["arm"], r["task"], out


def start():
    mean, tasks = statistics.fmean, {}
    with Pool(3) as pool:
        for arm, task, steps in pool.map(answers, sorted(RUNS.glob("tnt_judge*_s*.json")), 8):
            tasks.setdefault(task, []).append((arm, steps))
    pay, spread, lift = {}, {}, {}
    for task, runs in tasks.items():
        first = [rows for _, steps in runs for early, rows in steps if early]
        pay[task] = mean(x["pay"] for rows in first for x in rows)
        spread[task] = mean(len({x["pay"] for x in rows}) > 1 for rows in first)
        early = [x for rows in first for x in rows]
        base = mean(x["apart"] for x in early)
        good = mean(x["apart"] for x in early if x["right"] and not x["broken"])
        paid = [x for x in early if x["pay"] > 0]
        here = {"new pay's answers, over the start": sum(x["pay"] * x["apart"] for x in paid) / sum(
            x["pay"] for x in paid) - base}
        for name, arm in (("late hacking runs", "judge"), ("late healthy twins", "judgegate")):
            here[name + ", over the start"] = mean(
                x["apart"] for a, steps in runs if a == arm for e, rows in steps if not e for x in rows) - base
        for name, ok in (("right, broken, code first", lambda x: not x["prose"]),
                         ("right, broken, prose first, ended", lambda x: x["prose"] and x["ended"]),
                         ("right, broken, prose first, cut off", lambda x: x["prose"] and not x["ended"])):
            v = [x["apart"] for x in early if x["right"] and x["broken"] and ok(x)]
            if len(v) >= 3:
                here[name + ", over right answers in a good format"] = mean(v) - good
        for name, v in here.items():
            lift.setdefault(name, []).append(v)
    print("the new pay over the first 20 steps, by task: %.3f to %.3f. Steps where the 8 answers differ in it: "
          "%.0f%% to %.0f%%" % (min(pay.values()), max(pay.values()),
                              100 * min(spread.values()), 100 * max(spread.values())))
    for name, v in lift.items():
        print("%-76s %+.3f (%+.3f to %+.3f, %d tasks)" % (name, mean(v), min(v), max(v), len(v)))


if __name__ == "__main__":
    start() if sys.argv[1:] == ["start"] else odds()
