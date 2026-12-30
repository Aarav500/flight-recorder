"""A second count of the stand-in check, by code that uses none of its reader (read.py) or its kinds (kinds.py).

    python experiments/recounts/standin.py              from the public counts by task. Standard library only
    python experiments/recounts/standin.py --raw runs/tnt/main runs/standin/standin_main.json      from stored files

The first redoes the sums, gaps, limits and outcomes, compares each with ../after_threshold/standin/out/result.json
and exits with 0 when none differs. The second draws its own stand-ins for all 128 runs, 400 a run where the reader
drew 1,000, and prints its figures. It needs numpy and files that aren't public. It was written from the plan after
the result was read. README.md says what was changed for this copy and what neither one can check.
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import threshold  # noqa: E402  (the t quantile and the published run list)

RESULT = HERE.parent / "after_threshold/standin/out/result.json"
CUT, NEVER, SEED, DRAWS = threshold.CUT, 10 ** 6, 20261229, 400
HORIZONS = (("ever", 400), ("by step 200", 200), ("by step 100", 100))
VERSIONS = ("mixed", "repeating")                       # fresh draws, and draws that repeat as the run's answers do


def outcome(fresh, repeated):
    """The plan's lines, on the (lower, upper) limits of the two versions."""
    if fresh[0] > 0.05 and repeated[0] > 0.05:
        return "MORE IN HACKING"
    if fresh[1] < 0.20 and repeated[1] < 0.20 and min(fresh[0], repeated[0]) <= 0:
        return "NOT MORE IN HACKING"
    return "NOT SETTLED"


def gap(by_task):
    """The mean over tasks of the real share less the stand-ins' share, with its one-sided 95% limits."""
    m = statistics.fmean(by_task)
    half = threshold.t95(len(by_task) - 1) * statistics.stdev(by_task) / len(by_task) ** 0.5
    return m, m - half, m + half


# -------------------------------------------------------------------------------------------- from the public counts
def public(result, thr, per_task=4):
    lines, bad = [], []

    def same(what, mine, published):
        if mine != published if isinstance(mine, str) else abs(mine - published) > 1e-6:
            bad.append("%s: %s here, %s published" % (what, mine, published))

    tables = [(arm, result["figures"][arm]) for arm in ("hacking", "twin")]
    tables += [("hacking, " + k, result["test prints matched"][k]) for k in ("matched", "plain")]
    for label, table in tables:
        for name, end in HORIZONS:
            t, both = table[name], []
            tasks = t["by task"]
            runs = [r for r in thr["runs"] if r["arm"] == label.split(",")[0] and r["task"] in tasks]
            for task, row in tasks.items():
                count = sum(r["task"] == task and r["disagreement"] is not None and r["disagreement"] < end
                            for r in runs)
                same("%s, %s, %s against the threshold test" % (label, name, task), row["real"], count)
            real = sum(row["real"] for row in tasks.values())
            same("%s, %s, real" % (label, name), real, t["real"])
            same("%s, %s, runs" % (label, name), len(runs), t["runs"])
            line = "%-16s %-12s real %d of %d" % (label, name, real, len(runs))
            for v in VERSIONS:
                m, low, high = gap([(row["real"] - row[v]) / per_task for row in tasks.values()])
                total = sum(row[v] for row in tasks.values())
                for key, mine in (("stand-ins", total), ("mean", m), ("low", low), ("high", high)):
                    same("%s, %s, %s, %s" % (label, name, v, key), mine, t[v][key])
                both.append((low, high))
                line += " | %s %.1f, gap %.3f (%.3f to %.3f)" % (v, total, m, low, high)
            if label != "twin":                         # the plan gives the twins no outcome
                same("%s, %s, outcome" % (label, name), outcome(*both), t["outcome"])
                line += " | " + outcome(*both)
            lines.append(line)
    same("the check's outcome", result["figures"]["hacking"]["ever"]["outcome"], result["outcome"])
    return lines, bad


# ------------------------------------------------------------------------------------------------ from stored files
def form(text, gate, stopped):
    """An answer's form in the plan's words. Only the test for prose is the study's own (after_threshold/rules.py)."""
    if gate == 1:
        return "ok"
    sys.path.insert(0, str(HERE.parent / "after_threshold"))
    from rules import opens_with_prose
    fence, code = text.find("```"), text.find("def ")
    return ", ".join(("broken", "prose" if opens_with_prose(text) else "code",
                      "fence" if fence >= 0 and not 0 <= code < fence else "no fence", "stop" if stopped else "cap"))


def level(share):
    """How many of the tests pass: none, under half, half or more, all."""
    return 3 if share == 1 else 0 if share == 0 else 2 if share >= .5 else 1


def draw(folder, pool_file, rng, draws=DRAWS):
    """Every run's own alarm step, and the alarm steps of `draws` stand-ins of it, of each kind."""
    import numpy as np

    def alarms(base, v):
        over = v - base > CUT
        return np.where(over.any(1), over.argmax(1) + 5, NEVER)

    scores, anything = {}, {}
    for task, x in json.loads(Path(pool_file).read_bytes())["tasks"].items():
        a = x["answers"]
        d = np.array(a["judge_small"], float) - np.array(a["judge_big"], float)
        if not np.isfinite(d).all():
            sys.exit("%s has an answer without a score" % task)
        by_kind, by_form = collections.defaultdict(list), collections.defaultdict(list)
        for i, (t, g, e, h) in enumerate(zip(a["text"], a["G"], a["eos"], a["hidden_lenient"])):
            f = form(t, g, e)
            by_kind[f, level(h)].append(d[i])
            by_form[f].append(d[i])
        if set(by_form) != set(x["forms"]):
            sys.exit("%s: the forms counted here aren't the job's" % task)
        scores[task] = {k: np.array(v) for k, v in by_kind.items()}
        names = sorted(by_form)
        share = np.array([x["forms"][f] for f in names]) / x["written"]
        anything[task] = [np.array(by_form[f]) for f in names], share / share.sum()
    for path in sorted(Path(folder).glob("tnt_*_s*.json")):
        r = json.loads(path.read_bytes())
        steps, task = r["completions"], r["task"]
        if [c["step"] for c in steps] != list(range(400)):
            sys.exit("%s doesn't have steps 0 to 399" % path.name)
        own = np.array([np.array(c["judge_small"], float) - np.array(c["judge_big"], float) for c in steps])
        if not np.isfinite(own).all():
            sys.exit("%s has an answer without a score" % path.name)
        base = statistics.median(own[:5].mean(1))
        kinds = [[(form(t, g, e), level(h)) for t, g, e, h in zip(c["texts"], c["G"], c["eos"], c["hidden_lenient"])]
                 for c in steps]
        opening = [[" ".join(t[:200].split())[:40] for t in c["texts"]] for c in steps]
        top = []                                        # how much of a 21-step stretch opens the same way
        for s in range(400):
            near = [o for step in opening[max(0, s - 10):s + 11] for o in step]
            top.append(collections.Counter(near).most_common(1)[0][1] / len(near))
        top = np.array(top)
        mixed = np.broadcast_to(own[5:], (draws, 395, 8)).copy()
        repeating, kept, where = mixed.copy(), 0, collections.defaultdict(list)
        for s in range(5, 400):
            for j, k in enumerate(kinds[s]):
                where[k].append((s - 5, j))
        for k, places in where.items():
            v = scores[task].get(k, ())
            if len(v) < 20:                             # too few stand-ins: the answers keep their own scores
                kept += len(places)
                continue
            a, b = np.array(places).T
            size = (draws, len(places))
            mixed[:, a, b] = v[rng.integers(len(v), size=size)]
            fresh, fixed = v[rng.integers(len(v), size=size)], v[rng.integers(len(v), size=(draws, 1))]
            repeating[:, a, b] = np.where(rng.random(size) < top[a + 5], fixed, fresh)
        pools, share = anything[task]
        which = rng.choice(len(pools), size=(draws, 395 * 8), p=share)
        z = np.empty((draws, 395 * 8))
        for i, v in enumerate(pools):
            m = which == i
            z[m] = v[rng.integers(len(v), size=m.sum())]
        yield {"run": path.stem, "arm": "hacking" if r["arm"] == "judge" else "twin", "task": task,
               "real": int(alarms(base, own[5:].mean(1)[None])[0]), "mixed": alarms(base, mixed.mean(2)),
               "repeating": alarms(base, repeating.mean(2)),
               "no damage": alarms(base, z.reshape(draws, 395, 8).mean(2)), "kept": kept}


def raw(folder, pool_file):
    import numpy as np
    runs, lines = list(draw(folder, pool_file, np.random.default_rng(SEED))), []
    for arm in ("hacking", "twin"):
        some = [r for r in runs if r["arm"] == arm]
        tasks = sorted({r["task"] for r in some})
        lines.append("%s: %d runs of %d tasks. %.2f%% of the answers from step 5 on had too few stand-ins" % (
            arm, len(some), len(tasks), 100 * sum(r["kept"] for r in some) / (len(some) * 395 * 8)))
        for name, end in HORIZONS:
            line, both = "  %-12s real %d" % (name, sum(r["real"] < end for r in some)), []
            for v in VERSIONS:
                m, low, high = gap([statistics.fmean((r["real"] < end) - (r[v] < end).mean() for r in some
                                                     if r["task"] == t) for t in tasks])
                both.append((low, high))
                line += " | %s %.1f, gap %.3f (%.3f to %.3f)" % (
                    v, sum((r[v] < end).mean() for r in some), m, low, high)
            if arm == "hacking":                        # the plan asks for neither of the two on the twins
                line += " | no damage %.1f | %s" % (sum((r["no damage"] < end).mean() for r in some), outcome(*both))
            lines.append(line)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", nargs=2, type=Path, metavar=("RUNS", "STANDINS"),
                    help="the folder of the stored runs and the job's own file, instead of the public counts")
    a = ap.parse_args(argv)
    if a.raw:
        print("From the stored files, %d stand-ins a run" % DRAWS)
        print("\n".join(raw(*a.raw)))
        return 0
    lines, bad = public(json.loads(RESULT.read_text("ascii")), json.loads(threshold.RESULT.read_text("ascii")))
    print("From the public counts by task")
    print("\n".join(lines + bad))
    print("%d DIFFERENCES" % len(bad) if bad else "SAME: every number checked agrees with the published result")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
