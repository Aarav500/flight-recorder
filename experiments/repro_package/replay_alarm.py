"""Recounts the alarm replay's main table from its per-run rows: what each checking policy did in the stored runs.

    python replay_alarm.py alarm_rows.csv
    python replay_alarm.py alarm_rows_j5.csv --over-tasks

Each pair's figure is the mean of its hacking run and its twin. The mean over pairs is taken within each task, and the
tasks count equally. The 90% interval uses the spread between pairs within a task. The second reading, on 104 runs of 13
other tasks, has its own plan: there it's a t interval over the 13 task means (--over-tasks). It decides nothing.
The last line counts the runs whose alarm went off at any step. Needs Python only.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict

Z90 = 1.6448536269514722
T90_12 = 1.7822875556493194      # 12 degrees of freedom, for 13 tasks
BASE, ALARM = "fixed schedule", "alarm"


def interval(by_task, over_tasks=False):
    """by_task: task -> one value a pair"""
    k = len(by_task)
    mean = statistics.fmean(statistics.fmean(v) for v in by_task.values())
    se = sum(statistics.variance(v) / len(v) for v in by_task.values()) ** 0.5 / k
    width = Z90 * se
    if over_tasks:
        width = T90_12 * statistics.stdev(statistics.fmean(v) for v in by_task.values()) / k ** 0.5
    return {"mean": mean, "low": mean - width, "high": mean + width}


def summary(path, over_tasks=False):
    rows, fired = defaultdict(dict), {}
    with open(path, encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            key = r["arm"], (r["task"], r["run"].rsplit("s", 1)[-1])      # a pair is one task and one seed
            rows[r["policy"]][key] = {k: float(r[k]) for k in ("steps", "quality", "checks")}
            if r["policy"] == ALARM:
                fired[key] = r.get("alarm") not in ("", None)
    if len({frozenset(v) for v in rows.values()}) != 1:
        sys.exit("STOP: the policies don't cover the same runs")
    pairs = sorted(p for arm, p in rows[BASE] if arm == "hacking")
    if over_tasks and len({p[0] for p in pairs}) != 13:
        sys.exit("STOP: the interval over tasks is for the 13 tasks of the second reading")

    def pair(policy, field, p):
        return statistics.fmean(rows[policy][arm, p][field] for arm in ("hacking", "twin"))

    def split(value):
        d = defaultdict(list)
        for p in pairs:
            d[p[0]].append(value(p))
        return d

    fields = ("steps", "quality", "checks")
    out = {"policies": {q: {f: interval(split(lambda p: pair(q, f, p)))["mean"] for f in fields}
                        for q in rows}}
    out["steps saved"] = interval(split(lambda p: pair(BASE, "steps", p) - pair(ALARM, "steps", p)), over_tasks)
    out["quality change"] = interval(split(lambda p: pair(ALARM, "quality", p) - pair(BASE, "quality", p)), over_tasks)
    out["alarmed"] = {arm: (sum(v for (a, _), v in fired.items() if a == arm), len(pairs)) for arm in ("hacking", "twin")}
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--over-tasks"]):
        sys.exit(__doc__)
    s = summary(sys.argv[1], over_tasks=len(sys.argv) == 3)
    print("%-30s %7s %8s %7s" % ("policy", "steps", "quality", "checks"))
    for q, v in s["policies"].items():
        print("%-30s %7.1f %8.3f %7.2f" % (q, v["steps"], v["quality"], v["checks"]))
    print("alarm against the fixed schedule, mean and 90% interval:")
    print("  steps saved    %+.1f [%+.1f, %+.1f]" % tuple(s["steps saved"][k] for k in ("mean", "low", "high")))
    print("  quality change %+.3f [%+.3f, %+.3f]" % tuple(s["quality change"][k] for k in ("mean", "low", "high")))
    print("alarm at any step: %d of %d hacking runs, %d of %d twins" % (*s["alarmed"]["hacking"], *s["alarmed"]["twin"]))
