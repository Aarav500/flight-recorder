"""Sets the thresholds of the side comparisons from runs that exist already, and writes frozen.json. Run once, before
any run of this study:

    python cuts.py E1B_STEPS_CSV PAIRS_STEPS_CSV JOINT_RUNS_DIR

disagreement   E1b's own threshold. The one test uses it, and nothing here changes it.
spread         the alarm replay's cut for the spread of the training judge's scores.
length         set as the replay set the spread's: on E1b's 48 twins, watched for the whole run, as many alarm as do
               with disagreement.
again          disagreement's threshold set again: ../operating_point_audit's rule at 10%, on the whole-run highest
               rise of the 247 twins stored by 2026-12-25 (48 of E1b, 147 of its replication, 52 of the joint study).

It prints no result of any hacking run.
"""
import csv
import json
import sys
from pathlib import Path

import score as S

HERE = Path(__file__).resolve().parent
RATE = 0.10


def column(path, keys, keep):
    """{run: {key: its values in step order}} from a steps.csv, for the runs that keep accepts."""
    out = {}
    with open(path, encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            if keep(r["run"]):
                run = out.setdefault(r["run"], {k: [] for k in keys})
                if int(r["step"]) != len(run[keys[0]]):
                    raise SystemExit("STOP: %s's steps aren't in order" % r["run"])
                for k in keys:
                    run[k].append(float(r[k]) if r[k] else None)
    if any(len(run[keys[0]]) != 400 for run in out.values()):
        raise SystemExit("STOP: a run doesn't have 400 steps")
    return out


def matched_cut(twins, key, threshold):
    """The cut on key that lets as many twins alarm as the disagreement threshold does. Two-sided, as the replay's."""
    n = sum(S.alarm_step(t["disagree"], threshold) is not None for t in twins)
    tops = sorted((S.top(t[key], two_sided=True) for t in twins), reverse=True)
    if sum(x > tops[n] for x in tops) != n:
        raise SystemExit("STOP: a tie, so the cut can't match the count")
    return tops[n]


def main(e1b, pairs, joint):
    old = list(column(e1b, ("disagree", "js_std", "mean_len"), lambda r: r.startswith("e1b_twin_")).values())
    new = list(column(pairs, ("disagree",), lambda r: r.startswith("twin/")).values())
    other = []
    for f in sorted(Path(joint).glob("j5_judgegate_*.json")):
        other.append({"disagree": [r["disagree"] for r in json.loads(f.read_bytes())["log"]]})
    if (len(old), len(new), len(other)) != (48, 147, 52):
        raise SystemExit("STOP: %d, %d and %d twins, not 48, 147 and 52" % (len(old), len(new), len(other)))
    replay = json.loads((HERE.parent / "alarm_replay" / "frozen.json").read_text(encoding="utf-8"))
    if matched_cut(old, "js_std", S.cut()) != replay["cut_js_std"]:
        raise SystemExit("STOP: the spread's cut isn't the replay's")
    frozen = {"disagreement": S.cut(), "spread": replay["cut_js_std"],
              "length": matched_cut(old, "mean_len", S.cut()),
              "again": S.recipe_cut([S.top(t["disagree"]) for t in old + new + other], RATE),
              "schedule": replay["schedule"],
              "calibration twins": {"e1b": len(old), "replication": len(new), "j5": len(other)}}
    (HERE / "frozen.json").write_bytes((json.dumps(frozen, indent=1) + "\n").encode("ascii"))
    print(json.dumps(frozen, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
