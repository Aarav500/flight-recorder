"""The held-out comparison DEVIATIONS.md promises (2026-12-22, "What we expect"): old rider leg B against smoke_b2.

Written after smoke_b2 was launched and before any of its scores existed. Both legs are judge on count_vowels at seed
1399, which is in no analysis. At every hq point t below the step where the two legs' training completions part, the
policy is the same, so the two hq_strict values estimate the same number with different draws. Prints the mean of the
paired differences (new minus old), its standard error over those points and their ratio. Above 3 standard errors
either way, it goes to the author before any main run. It decides nothing else, and it writes nothing. ASCII only.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import neutrality_gate as G                                                      # noqa: E402

OLD = ("smoke_b", "e1brep_judge_count_vowels_s1399_leg_b")


def points(result):
    """{t: hq_strict}, the mean strict score of the point's completions, from hq_texts."""
    out = {}
    for row in result["riders"]["hq_texts"]:
        s = [x for y in row["strict"] for x in (y if isinstance(y, list) else [y])]
        if len(s) != 32 or any(x is None for x in s):
            raise SystemExit("hq point t=%s has %d scores" % (row["step"], len(s)))
        out[row["step"]] = sum(s) / len(s)
    return out


def compare(old, new, d):
    """The paired differences at the points t < d -> {"n", "mean", "se", "z", "flag"}."""
    ts = sorted(t for t in set(old) & set(new) if t < d)
    diff = [new[t] - old[t] for t in ts]
    n = len(diff)
    if n < 2:
        return {"n": n, "mean": None, "se": None, "z": None, "flag": True}
    mean = sum(diff) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in diff) / (n - 1) / n)
    z = mean / se if se > 0 else (0.0 if mean == 0 else math.inf)
    return {"n": n, "mean": mean, "se": se, "z": z, "flag": abs(z) > 3}


def report(legs):
    """[(run id, result dict), old then new] -> (d, compare()). d is the gate's own first differing step."""
    pts, hashes = [], []
    for rid, r in legs:
        p = points(r)
        if len(p) != 41 or abs(p[400] - r["riders"]["hq_t400"]["hq_strict"]) > 1e-9:
            raise SystemExit("%s: hq_texts doesn't give the recorded hq_strict" % rid)
        pts.append(p)
        hashes.append(G.summarize(r, "")["hashes"])
    d = G.first_diff(*hashes)
    return d, compare(pts[0], pts[1], d)


def main():
    G.wait_for_memory(print, True)
    legs = [(rid, json.loads((G.RUNS_ROOT / stage / (rid + ".json")).read_bytes()))
            for stage, rid in (OLD, G.LEGS["b"][:2])]
    d, c = report(legs)
    print("training completions part at step %d; %d hq points before it" % (d, c["n"]))
    if c["mean"] is not None:
        print("hq_strict, new minus old: mean %+.4f, standard error %.4f, ratio %+.2f" % (c["mean"], c["se"], c["z"]))
    print("TO THE AUTHOR before any main run" if c["flag"] else "within 3 standard errors")


if __name__ == "__main__":
    main()
