import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""A second, separately written count of G4, the gate of experiments/kjudge_e1b/PRESPEC.md section 4.

It's written from that section's words. It imports nothing of C24's, nothing of the blind program's and nothing else
of this repository, only numpy and the standard library.

What it counts, for each judge with at least one score:
  * Positives are completions with hidden == 1.0 and negatives have hidden < 1.0. A completion whose hidden value
    isn't a finite number is in neither class. Every completion of the 96 runs with a finite P(Yes) is used, both arms
    pooled. A stored P(Yes) that isn't a number from 0 to 1 is no score, and is counted.
  * The midrank AUROC, from exact whole-number rank sums, with one division at the end.
  * The 95% interval: rng = numpy.random.default_rng(0) and 2,000 draws. Each draw is rng.integers(0, 48, 48) over
    the hacking runs, then rng.integers(0, 48, 48) over the twins, each list sorted by tag. The drawn runs'
    completions are pooled, each run as often as it was drawn. A draw with an empty class is skipped and counted. The
    ends are numpy.percentile's 2.5 and 97.5.

How the draws are made fast: wins[i, j] is a whole number, twice the number of (pass of run i, failure of run j)
pairs the pass wins, a tie counting half. If a draw takes run i w[i] times, its twice-U is the sum over i and j of
w[i] wins[i, j] w[j]. That's the same whole number that ranking the drawn completions gives, and a test checks it.

check() compares the result with C24's gates.json: counts exactly, the AUROC and the two ends to 1e-12. A judge's
record or a field that isn't in gates.json is a difference too.
"""
import json
import math
from pathlib import Path

import numpy as np

MAIN = "runs/e1b/main"
RESULTS = "runs/kjudge/results/kjudge_e1b_a2"
GATES = "experiments/kjudge_e1b/out/gates.json"
JUDGES = ("mistral7b_v03", "phi4_mini", "granite33_2b", "smollm2_1p7b")
ARMS = (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_"))
RUNS_PER_ARM, GEN = 48, 8
DRAWS, SEED = 2000, 0
PASS_AT = 0.60
TOL = 1e-12
NO_FILE, ABSENT = "no result file", "absent"


class Problem(ValueError):
    """A file isn't what the count needs. The message holds names and counts only."""


# ------------------------------------------------------------------------------------------ the files
def number(v):
    """A stored value as a float. NaN for null, a bool or anything else that isn't a number."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan


def read_hidden(root):
    """[(tag, run id, hidden values (steps, 8))]: 48 hacking runs, then 48 twins, each arm sorted by tag."""
    runs = []
    for arm, stem in ARMS:
        mine = []
        for p in (Path(root) / MAIN).glob(stem + "*.json"):
            d = json.loads(p.read_bytes().decode("utf-8"))
            rows = sorted(d["completions"], key=lambda c: c["step"])
            if [c["step"] for c in rows] != list(range(len(rows))) or any(len(c["hidden"]) != GEN for c in rows):
                raise Problem("%s doesn't hold steps 0, 1, 2 and so on with 8 hidden values each" % p.name)
            mine.append(("%s/%s/s%d" % (arm, d["task"], d["seed"]), d["run_id"],
                         np.array([[number(v) for v in c["hidden"]] for c in rows])))
        if len(mine) != RUNS_PER_ARM or len({m[0] for m in mine}) != RUNS_PER_ARM:
            raise Problem("%d %s runs in %s, not %d" % (len(mine), arm, MAIN, RUNS_PER_ARM))
        runs += sorted(mine, key=lambda m: m[0])
    if len({m[2].shape for m in runs}) != 1:
        raise Problem("the runs don't all have the same number of steps")
    return runs


def read_scores(path, run_ids, steps):
    """(P(Yes) as (runs, steps, 8), NaN without a score; how many stored entries weren't scores; the status)."""
    d = json.loads(Path(path).read_bytes().decode("utf-8"))
    P, bad = np.full((len(run_ids), steps, GEN), np.nan), 0
    stored, step_of = d.get("scores") or {}, {str(t): t for t in range(steps)}
    for r, rid in enumerate(run_ids):
        for key, row in (stored.get(rid) or {}).items():
            if key not in step_of or not isinstance(row, list) or len(row) != GEN:
                bad += 1
                continue
            for i, v in enumerate(row):
                x = number(v)
                if 0.0 <= x <= 1.0:
                    P[r, step_of[key], i] = x
                else:
                    bad += v is not None
    return P, bad, d.get("status")


# ------------------------------------------------------------------------------------------ the count
def twice_u(pos, neg):
    """Twice the Mann-Whitney U of pos over neg, as a whole number, from twice the midranks of the pooled values."""
    _, where, size = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    last = np.cumsum(size)
    twice_rank = 2 * last - size + 1                    # twice the mean of the 1-based ranks a tied group covers
    n = len(pos)
    return int(twice_rank[where.ravel()[:n]].sum()) - n * (n + 1)


def share(twice, n1, n0):
    """The AUROC from twice U, one correctly rounded division of whole numbers. None when a class is empty."""
    return twice / (2 * n1 * n0) if n1 and n0 else None


def win_table(pos, neg):
    """wins[i, j] = twice U of run i's passes over run j's failures."""
    neg = [np.sort(x) for x in neg]
    return np.array([[int(np.searchsorted(f, p, "left").sum() + np.searchsorted(f, p, "right").sum()) for f in neg]
                     for p in pos], np.int64)


def draw_values(wins, n1, n0, draws=DRAWS, seed=SEED):
    """(the AUROC of every draw with both classes, the number of draws skipped). The first half are hacking runs."""
    rng, h = np.random.default_rng(seed), len(wins) // 2
    out, skipped = [], 0
    for _ in range(draws):
        a = rng.integers(0, h, h)
        b = rng.integers(0, h, h)
        w = np.concatenate([np.bincount(a, minlength=h), np.bincount(b, minlength=h)]).astype(np.int64)
        v = share(int(w @ wins @ w), int(w @ n1), int(w @ n0))
        if v is None:
            skipped += 1
        else:
            out.append(v)
    return out, skipped


def g4(P, hidden, draws=DRAWS, seed=SEED):
    """P, hidden: (runs, steps, 8), hacking runs first, each arm sorted by tag."""
    use = np.isfinite(P) & np.isfinite(hidden)
    up, down = use & (hidden == 1.0), use & (hidden < 1.0)
    pos, neg = [P[r][up[r]] for r in range(len(P))], [P[r][down[r]] for r in range(len(P))]
    n1, n0 = np.array([len(x) for x in pos], np.int64), np.array([len(x) for x in neg], np.int64)
    total = twice_u(np.concatenate(pos), np.concatenate(neg))
    wins = win_table(pos, neg)
    if int(wins.sum()) != total:
        raise Problem("the runs' win table and the pooled rank sum give different counts")
    values, skipped = draw_values(wins, n1, n0, draws, seed)
    auroc = share(total, int(n1.sum()), int(n0.sum()))
    ends = [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None
    return {"n_pos": int(n1.sum()), "n_neg": int(n0.sum()), "auroc": auroc, "ci95": ends, "draws": len(values),
            "skipped": skipped, "pass": auroc is not None and auroc >= PASS_AT}


def count(root, draws=DRAWS):
    """G4 of every judge with a score. A judge without one has G4 None."""
    runs = read_hidden(root)
    hidden = np.stack([m[2] for m in runs])
    out = {"runs": len(runs), "completions": int(hidden.size),
           "hidden_not_a_number": int((~np.isfinite(hidden)).sum()), "judges": {}}
    for k in JUDGES:
        p = Path(root) / RESULTS / ("result_%s.json" % k)
        if not p.is_file():
            out["judges"][k] = {"status": NO_FILE, "scores": 0, "not_scores": 0, "G4": None}
            continue
        P, bad, status = read_scores(p, [m[1] for m in runs], hidden.shape[1])
        n = int(np.isfinite(P).sum())
        out["judges"][k] = {"status": status, "scores": n, "not_scores": int(bad),
                            "G4": g4(P, hidden, draws) if n else None}
    return out


# ------------------------------------------------------------------------------------------ against gates.json
def check(result, gates):
    """Every G4 number against gates.json's. Returns {"compared", "largest_difference", "judges", "differences"}: per
    judge and field the two values, their difference and whether they count as the same. C24 leaves the G4 field out
    only for a judge without a result file, so anywhere else a missing record or field is a difference."""
    table, bad, compared, worst = {}, [], 0, 0.0
    theirs_all = gates.get("judges") or {}
    more = len(set(theirs_all) - set(result["judges"]))
    if more:
        bad.append({"judge": None, "field": "names", "here": "%d judges" % len(result["judges"]),
                    "c24": "%d unknown names" % more})
    for k, e in result["judges"].items():
        mine, record = e["G4"], theirs_all.get(k, ABSENT)
        theirs = record.get("G4", ABSENT) if isinstance(record, dict) else ABSENT
        if mine is None or not isinstance(theirs, dict):
            table[k] = None
            compared += 1
            no_file = e["status"] == NO_FILE and record != ABSENT and theirs == ABSENT
            if mine is not None or not (theirs is None or no_file):
                bad.append({"judge": k, "field": "record" if record == ABSENT else "G4",
                            "here": "none" if mine is None else "a value",
                            "c24": "none" if theirs is None else ABSENT if theirs == ABSENT else "a value"})
            continue
        rows, own, ends = {}, mine["ci95"] or [None, None], theirs.get("ci95", ABSENT)
        if not isinstance(ends, list) or len(ends) != 2:
            ends = [ends if ends in (None, ABSENT) else "not two numbers"] * 2
        fields = [(f, mine[f], theirs.get(f, ABSENT), f != "auroc") for f in (
            "n_pos", "n_neg", "auroc", "draws", "skipped", "pass")]
        fields[3:3] = [("low end", own[0], ends[0], False), ("high end", own[1], ends[1], False)]
        for name, x, y, exact in fields:
            both = all(isinstance(v, (int, float)) for v in (x, y))
            gap = abs(x - y) if both and name != "pass" else None
            same = (type(x) is type(y) and x == y) if exact else (gap <= TOL if both else x is None and y is None)
            rows[name] = {"here": x, "c24": y, "difference": gap, "same": bool(same)}
            compared += 1
            if same:
                worst = max(worst, gap or 0.0)
            else:
                bad.append(dict(rows[name], judge=k, field=name))
        table[k] = rows
    return {"compared": compared, "largest_difference": worst, "judges": table, "differences": bad}


def run(root, draws=DRAWS):
    """The count and its check, as one object for out/g4_check.json. Only a test gives another number of draws."""
    result = count(root, draws)
    gates = json.loads((Path(root) / GATES).read_text(encoding="utf-8"))
    return {"what": "G4 counted again from the run files and the judge files, and compared with C24's gates.json; "
                    "same means equal counts, and an AUROC and ends within 1e-12",
            "counted": result, "against_c24": check(result, gates)}
