"""How often the stand-in check would give each outcome, worked out before the run. No stored judge score is used.

    python odds.py             the odds, by how often the stand-ins alarm
    python odds.py false       read.py itself on made-up scores: how often it's wrong when there's no difference
                               (reads the texts of the stored hacking runs from runs/tnt/main, never their scores)
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parent, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
DRAWS, T95 = 20000, float(stats.t.ppf(0.95, 15))


def table():
    stored = json.loads((HERE.parent / "equal/stored.json").read_text(encoding="ascii"))["tasks"]
    real = np.array([np.mean([a is not None for a in t["hacking runs"]["alarms"]["disagreement"]])
                     for t in stored.values()])
    rng = np.random.default_rng(1)
    print("hacking runs that alarm: %.3f. By the stand-ins' chance: more / not more / not settled" % real.mean())
    for spread in (0.15, 0.40):
        row = []
        for p in (0.30, 0.40, 0.50, 0.60, 0.67):
            a = p * (1 - spread) / spread
            x = real - rng.beta(a, a * (1 - p) / p, (DRAWS, 16))
            half = T95 * x.std(1, ddof=1) / 4
            low, high = x.mean(1) - half, x.mean(1) + half
            more, same = low > 0.05, (low <= 0) & (high < 0.20)
            row.append("%.2f: %.2f/%.2f/%.2f" % (p, more.mean(), same.mean(), (~more & ~same).mean()))
        print("  spread over tasks %.2f | %s" % (spread, "  ".join(row)))


# Where the made-up "real" scores come from; how far answers of one kind differ; the part of that spread that answers
# with the same opening line of code share; how far cut-off answers are up; and a true difference.
CASES = [("one more stand-in", 0.10, 0.0, 0.12, 0.0), ("fresh answers", 0.18, 0.5, 0.03, 0.0),
         ("fresh answers", 0.20, 0.5, 0.0, 0.0), ("fresh answers", 0.20, 1.0, 0.0, 0.0),
         ("own answers", 0.10, 0.5, 0.12, 0.0),
         ("own answers", 0.15, 1.0, 0.06, 0.0), ("own answers", 0.18, 0.5, 0.03, 0.0),
         ("own answers", 0.20, 0.5, 0.0, 0.0), ("own answers", 0.20, 1.0, 0.0, 0.0),
         ("own answers", 0.10, 0.5, 0.08, 0.05), ("own answers", 0.15, 0.5, 0.0, 0.05)]
STUDIES = 200
RUNS = []


def study(job):
    """One made-up study, read by read.compare(). Every score is random. "One more stand-in": the real run is drawn
    like its stand-ins. In the other two a score hangs on the code alone, so the runs repeat themselves just as they
    did. "Fresh answers": the stand-ins are other answers whose scores follow the same law. "Own answers": they're
    the hacking runs' own answers of the same task and kind."""
    import kinds as K
    import read as A
    case, seed = job
    source, width, shared, up, extra = CASES[case]
    one_more = source == "one more stand-in"
    rng = np.random.default_rng([20261228, case, seed])
    pool, runs = {}, []
    for t in K.ANSWERS:
        lift, mine = rng.normal(up, 0.05), [r for r in RUNS if r["task"] == t]
        mean = np.array([rng.normal(lift if f == K.CUT_OFF else 0.0, 0.02) for f in A.FORMS for _ in A.LEVELS])
        cells = {k: np.column_stack([m + rng.normal(0, width, 80), np.zeros(80)]) for k, m in enumerate(mean)}
        by_code = rng.normal(0, width * (1 - shared) ** 0.5, 1 + max(r["codes"].max() for r in mine))
        by_opening = rng.normal(0, width * shared ** 0.5, 1 + max(r["openings"].max() for r in mine))
        scores = [mean[r["code"]] + by_code[r["codes"]] + by_opening[r["openings"]] for r in mine]
        if source == "own answers":
            kinds = np.concatenate([r["code"][A.FIRST:].ravel() for r in mine])
            all_ = np.concatenate([x[A.FIRST:].ravel() for x in scores])
            cells = {int(k): np.column_stack([all_[kinds == k], 0 * all_[kinds == k]]) for k in np.unique(kinds)}
        pool[t] = {"cells": cells}
        for r, own in zip(mine, scores):
            r = dict(r, small=np.zeros((400, 8)) if one_more else own, big=np.zeros((400, 8)))
            d = A.drawn(r, cells, True, rng, 1)[0] if one_more else own[A.FIRST:].mean(1)
            d = d + extra * (r["code"][A.FIRST:] // 4 == A.FORMS.index(K.CUT_OFF)).mean(1)
            runs.append(dict(r, disagree=[0.0] * A.FIRST + d.tolist()))
    x = A.compare(runs, pool, 40)
    return case, x["ever"]["outcome"], min(x["ever"][v]["low"] for v in A.VERSIONS) > 0, x["ever"]["real"], x["ever"][
        "mixed"]["stand-ins"], x["ever"]["repeating"]["stand-ins"]


def the_runs():
    """The hacking runs' kinds and openings, and a number for each different code and each opening line of code. The
    stored scores are thrown away on loading."""
    import launch as P
    import read as A
    from flightrecorder.repro.reward_testhack import extract_code
    out, pair, numbers = [], Counter(), {}
    for path in sorted(P.RUNS.glob("tnt_judge_*.json")):
        run = json.loads(path.read_bytes())
        for c in run["completions"]:
            c["judge_small"] = c["judge_big"] = [0.0] * 8
        run["log"] = [{"disagree": 0.0}] * len(run["completions"])
        r = A.measured(run, pair[run["task"]])
        pair[run["task"]] += 1
        codes = [[extract_code(x) for x in c["texts"]] for c in run["completions"]]
        for name, cut in (("codes", None), ("openings", 80)):
            seen = numbers.setdefault((name, run["task"]), {})
            r[name] = np.array([[seen.setdefault(x[:cut], len(seen)) for x in step] for step in codes])
        out.append(r)
    total = sum(r["codes"].size for r in out)
    print("%d hacking runs, %d answers: %d different codes, %d different starts of the code" % (
        len(out), total, *(sum(len(v) for (n, _), v in numbers.items() if n == name) for name in ("codes",
                                                                                                "openings"))))
    return out


def _start(runs):
    RUNS.extend(runs)


def false_results():
    with Pool(6, _start, (the_runs(),)) as pool:
        got = pool.map(study, [(c, s) for c in range(len(CASES)) for s in range(STUDIES)], 5)
    print("%d studies a case. source, spread, shared, up, true difference | MORE, NOT MORE, NOT SETTLED | lower "
          "limits above 0 | mean alarms of 64: real, mixed, repeating" % STUDIES)
    for case, what in enumerate(CASES):
        mine = [g for g in got if g[0] == case]
        n = Counter(g[1] for g in mine)
        print("%s, %.2f, %.1f, %.2f, %.2f | %d, %d, %d | %d | %.0f, %.0f, %.0f" % (what + (
            n["MORE IN HACKING"], n["NOT MORE IN HACKING"], n["NOT SETTLED"], sum(g[2] for g in mine)) + tuple(
                np.mean([g[i] for g in mine]) for i in (3, 4, 5))))


if __name__ == "__main__":
    false_results() if sys.argv[1:] == ["false"] else table()
