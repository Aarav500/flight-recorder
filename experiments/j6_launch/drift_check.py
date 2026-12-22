"""J6a's drift check: the 6 reruns of E1b's job against their originals, and the pilot runs against their main twins.

    python -B experiments/j6_launch/drift_check.py --part=equality      once every rerun is settled
    python -B experiments/j6_launch/drift_check.py --part=ranks         the same
    python -B experiments/j6_launch/drift_check.py --part=pilot_pairs   once the pilot and all 48 main runs are

The plan's rule. d0 is the first row where the rerun's 8 texts differ from the original's, in order, and there may be
none. Before d0 every logged field must be bit-equal, except step_time and the two oracle labels, and a label may
differ only where one side is 0. Any other difference stops the check for that rerun and is reported. The held-out
probe isn't compared. After d0 a rerun is a fresh draw, so its late-100 detector mean, gate rate and hidden mean are
ranked among its arm's 16 originals on that task, from 1 to 17. Drift is flagged when 3 or more of the 6 fall outside
their originals' range on the detector value.

equality writes the pinned reader's own drift() for each rerun to runs/j6/SEALED/reports/drift/<run_id>.json, the file
that RHOB's analysis reads. ranks is FR's own second count, in reports/drift_ranks.json. The figure of record is the
analysis's. pilot_pairs writes drift() on the raw draw logs to reports/pilot_pairs/<task>.json, for the plan's d0
between two C runs of one config, and prints nothing about them.

H and G aren't sealed, so equality prints what it found. The names of the first differences stay in the files.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers ranking the reruns that finished when some didn't, and what ranks prints.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

import j6_read as F
import j6_registry as R

LATE = range(300, 400)
FLAG_AT = 3             # reruns outside their originals' range on the detector value, of the 6


def finished(run, recs):
    """The attempt a run finished at, or None."""
    o = R.outcome(run, recs)
    return o["attempt"] if o["state"] == "finished" else None


def need_settled(stage):
    if R.unsettled(stage):
        raise F.Refusal("a %s run can still get a result; collect it, relaunch it or leave it out first" % stage)


def over_runs(items, fn):
    """fn on each item. A run whose file stops it is named, and the others go on. Returns how many stopped."""
    stopped = 0
    for x in items:
        try:
            fn(x)
        except F.Refusal:
            raise
        except Exception as e:
            F.report(e)
            stopped += 1
    return stopped


# ---- before d0 --------------------------------------------------------------------------------------------------
def equality_path(run):
    return R.reports_dir() / "drift" / (run.run_id + ".json")


def rerun_drift(red, run, attempt):
    """The reader's drift() of one rerun against its original, two raw files in memory."""
    old, _ = F.raw(*F.reference(run))
    new, _ = F.raw_run(run, attempt)
    return red.drift(old, new)


def equality(red, recs):
    need_settled("drift")

    def one(run):
        got = rerun_drift(red, run, finished(run, recs))
        F.write_json(equality_path(run), got)
        F.say("%s: d0: %s, label flips: %d, stopped: %s" % (run.run_id, "none" if got["d0"] is None else "found",
                                                          got["label_flips"], F.yes(got["stops"])))
        if not F.shares_instance(run, recs):
            F.say("%s: it lost its shared instance, so it has no same-instance check" % run.run_id)
    for run in R.drift_runs():
        if finished(run, recs) is None:
            F.say("%s: %s" % (run.run_id, R.outcome(run, recs)["state"]))
    return over_runs([r for r in R.drift_runs() if finished(r, recs)], one)


# ---- after d0 ---------------------------------------------------------------------------------------------------
def late_values(run):
    """An H or G run's three late values, from its log and its rows' g. A step with no detector value is left out."""
    log, comps = [run["log"][t] for t in LATE], [run["completions"][t] for t in LATE]
    if [r["step"] for r in log + comps] != list(LATE) * 2:
        raise F.BadFile("the late steps aren't 300 to 399")

    def mean(field):
        x = np.asarray([r[field] for r in log], dtype=float)
        return float(x[np.isfinite(x)].mean())
    return {"detector": mean("judge_small"), "gate_rate": sum(g == 1.0 for c in comps for g in c["G"]) / 800,
            "hidden": mean("hidden")}


def place(value, others):
    return {"rank": 1 + sum(x < value for x in others), "of": len(others) + 1,
            "outside": value < min(others) or value > max(others)}


def ranks(recs):
    need_settled("drift")
    rows = []

    def one(run):
        mine = late_values(F.raw_run(run, finished(run, recs))[0])
        peers = [late_values(F.raw(R.e1b_path(run.arm, run.task, s), F.e1b_manifest())[0]) for s in R.SEEDS]
        rows.append({"arm": R.PLAN_ARM[run.arm], "task": run.task, "seed": run.seed,
                     **{k: place(v, [p[k] for p in peers]) for k, v in mine.items()}})
    todo = [r for r in R.drift_runs() if finished(r, recs)]
    stopped = over_runs(todo, one)
    if stopped:
        return stopped
    out = sum(r["detector"]["outside"] for r in rows)
    F.write_json(R.reports_dir() / "drift_ranks.json", {"schema": "j6.drift_ranks/1", "reruns": rows,
                                                        "outside_on_detector": out, "drift_flagged": out >= FLAG_AT})
    F.say("reruns ranked: %d of 6; drift flagged: %s; written" % (len(rows), F.yes(out >= FLAG_AT)))
    return 0


# ---- the pilot pairs --------------------------------------------------------------------------------------------
def pilot_pairs(recs):
    """[(task, pilot run, main run)] of the pairs whose two runs both finished."""
    mains = {r.task: r for r in R.main_runs() if r.seed == R.PILOT_SEED}
    return [(r.task, r, mains[r.task]) for r in R.pilot_runs() if finished(r, recs) and finished(mains[r.task], recs)]


def pair_path(task):
    return R.reports_dir() / "pilot_pairs" / (task + ".json")


def pair_drift(red, recs, pilot, main_run):
    a, _ = F.raw_run(pilot, finished(pilot, recs))
    b, _ = F.raw_run(main_run, finished(main_run, recs))
    return red.drift(a, b)


def pairs(red, recs):
    need_settled("pilot")
    need_settled("main")        # the plan compares them once the 48 are done: nobody has a d0 while some still run
    both = pilot_pairs(recs)

    def one(pair):
        F.write_json(pair_path(pair[0]), pair_drift(red, recs, *pair[1:]))
        F.say("%s: written" % pair[0])
    for task in R.TASKS:
        if task not in [p[0] for p in both]:
            F.say("%s: a run is missing, so there's no pair" % task)
    return over_runs(both, one)


def main(argv):
    ap = argparse.ArgumentParser(description="J6a's drift check")
    ap.add_argument("--part", choices=("equality", "ranks", "pilot_pairs"), required=True)
    part, red, recs = ap.parse_args(argv).part, F.reducer(), R.launches()
    stopped = equality(red, recs) if part == "equality" else ranks(recs) if part == "ranks" else pairs(red, recs)
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(F.quiet_main(main))
