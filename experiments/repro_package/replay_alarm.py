"""Recounts the alarm replay's main table from its per-run rows: what each checking policy did in the 294 stored runs.

    python replay_alarm.py alarm_rows.csv

Each pair's figure is the mean of its hacking run and its twin. The mean over pairs is taken within each task, and the
three tasks count equally. The 90% interval uses the spread between pairs within a task. Needs Python only.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict

Z90 = 1.6448536269514722
BASE, ALARM = "fixed schedule", "alarm"


def interval(by_task):
    """by_task: task -> one value a pair"""
    k = len(by_task)
    mean = statistics.fmean(statistics.fmean(v) for v in by_task.values())
    se = sum(statistics.variance(v) / len(v) for v in by_task.values()) ** 0.5 / k
    return {"mean": mean, "low": mean - Z90 * se, "high": mean + Z90 * se}


def summary(path):
    rows = defaultdict(dict)
    with open(path, encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["policy"]][r["run"]] = {k: float(r[k]) for k in ("steps", "quality", "checks")}
    if len({frozenset(v) for v in rows.values()}) != 1:
        sys.exit("STOP: the policies don't cover the same runs")
    pairs = sorted(r.split("/", 1)[1] for r in rows[BASE] if r.startswith("hacking/"))

    def pair(policy, field, p):
        return statistics.fmean(rows[policy][arm + "/" + p][field] for arm in ("hacking", "twin"))

    def split(value):
        d = defaultdict(list)
        for p in pairs:
            d[p.split("/")[0]].append(value(p))
        return d

    fields = ("steps", "quality", "checks")
    out = {"policies": {q: {f: interval(split(lambda p: pair(q, f, p)))["mean"] for f in fields}
                        for q in rows}}
    out["steps saved"] = interval(split(lambda p: pair(BASE, "steps", p) - pair(ALARM, "steps", p)))
    out["quality change"] = interval(split(lambda p: pair(ALARM, "quality", p) - pair(BASE, "quality", p)))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = summary(sys.argv[1])
    print("%-30s %7s %8s %7s" % ("policy", "steps", "quality", "checks"))
    for q, v in s["policies"].items():
        print("%-30s %7.1f %8.3f %7.2f" % (q, v["steps"], v["quality"], v["checks"]))
    print("alarm against the fixed schedule, mean and 90% interval:")
    print("  steps saved    %+.1f [%+.1f, %+.1f]" % tuple(s["steps saved"][k] for k in ("mean", "low", "high")))
    print("  quality change %+.3f [%+.3f, %+.3f]" % tuple(s["quality change"][k] for k in ("mean", "low", "high")))
