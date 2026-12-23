"""J6a's pilot rules, counted twice.

    python -B experiments/j6_launch/pilot_report.py                  yes or no a rule, and the launcher's verdict
    python -B experiments/j6_launch/pilot_report.py --mode=full      the figures, once a decision allows it

The plan's rules, for each of the 3 pilot runs: its environment matches E1b's; the failed-run rule doesn't fire (it
fires when the cap binds on more than 10 of steps 300 to 399); and its pooled acceptance over those steps is at least
0.25. The step-0 link is reported, and a run whose link fails with the environment matching stays in.

Two counts are made, and the 48 may start only if both pass and agree. RHOB's is the pinned reader's pilot(). FR's own
is count() and what follows it here. It uses nothing of the reader, and for the two acceptance rules it reads only the
raw draw list.

The seal: --mode=sealed prints no number and writes runs/j6/SEALED/reports/pilot_verdict.json. --mode=full needs a
seal_ended row in decisions.json, or an open_pilot row on a verdict that didn't pass. An open_pilot row comes before
the seal ends, so its words also say how the forecast of C's pass rate (J8) stays blind: they hold the SHA-256 that
J8's files are frozen at, or J8_WORDS. The mode shows acceptance, capped steps, hours and the link, and never a
detector value, an oracle value or a judge score.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers printing the worse answer when the counts differ, and leaving the verdict file's bytes alone when
nothing in it but the time would change (the author's decision is tied to the file's hash).
"""
from __future__ import annotations

import argparse
import re
import sys

import j6_read as F
import j6_registry as R

SCHEMA = "j6.pilot_verdict/1"
GOOD = ("environment_matches", "step0_link_holds")
BAD = ("failed_run_rule_fired", "late_acceptance_below_0.25")
RULES = GOOD + BAD
LATE = range(300, 400)
MAX_LATE_CAPPED = 10
MOST_ROUNDS = {"pilot": 8, "main": 16}       # a C step's cap, by stage. FR's own copy, not the reader's
BLOCKS = ((0, 5), (5, 25), (25, 100), (100, 200), (200, 400))      # the plan's step blocks
WORDS = {"environment_matches": "environment matches", "step0_link_holds": "step-0 link holds",
         "failed_run_rule_fired": "failed-run rule fired", "late_acceptance_below_0.25": "late acceptance below 0.25"}

J8_WORDS = "J8 has no hash: whoever sees this runs only J8 files written and hashed by someone who hasn't"


class Miscount(Exception):
    """The draw list can't be a whole run's."""


def path():
    return R.reports_dir() / "pilot_verdict.json"


# ---- FR's own count ---------------------------------------------------------------------------------------------
def count(draws, stage):
    """[(draws, passes, capped)] for steps 0 to 399, from a C run's raw draw list and nothing else. A pass is a draw
    with G equal to 1.0. A step is capped when fewer than 8 of its draws pass. stage only sets the most rounds."""
    n, passes = [0] * R.STEPS, [0] * R.STEPS
    for d in draws:
        t = d["step"]
        if type(t) is not int or not 0 <= t < R.STEPS:
            raise Miscount("a draw of step %r" % (t,))
        n[t] += 1
        passes[t] += d["G"] == 1.0
    for t, x in enumerate(n):
        if x == 0 or x % R.GROUP or x > R.GROUP * MOST_ROUNDS[stage]:
            raise Miscount("step %d has %d draws" % (t, x))
    return [(a, b, b < R.GROUP) for a, b in zip(n, passes)]


def link(c, h):
    """Round 1 of the C run's step 0 against the H run's step 0, on the raw values: the 8 texts in row order, both
    judges' scores bit for bit, and g."""
    first = sorted((d for d in c["draws"] if d["step"] == 0 and d["round"] == 1), key=lambda d: d["row"])
    if [d["row"] for d in first] != list(range(R.GROUP)):
        raise Miscount("step 0's round 1 isn't rows 0 to 7")
    batch, row0 = c["step0_judge_batch"], h["completions"][0]
    if row0["step"] != 0 or batch["texts"] != [d["text"] for d in first]:
        raise Miscount("step 0's judge batch isn't round 1, or the H run's first row isn't step 0")
    return (batch["texts"] == row0["texts"] and F.same_bits(batch["judge_small"], row0["judge_small"])
            and F.same_bits(batch["judge_big"], row0["judge_big"])
            and F.same_bits([d["G"] for d in first], row0["G"]))


def fr_answers(c, h):
    late = count(c["draws"], c["stage"])[LATE.start:LATE.stop]
    return {"environment_matches": F.versions_differ(c["versions"], h["versions"]) == [],
            "step0_link_holds": link(c, h),
            "failed_run_rule_fired": sum(x[2] for x in late) > MAX_LATE_CAPPED,
            "late_acceptance_below_0.25": 4 * sum(x[1] for x in late) < sum(x[0] for x in late)}


# ---- the verdict ------------------------------------------------------------------------------------------------
def rhob_answers(red, c, c_sha, h, h_sha):
    got = red.pilot(red.reduce_run(c, c_sha), red.reduce_run(h, h_sha))
    return {k: got[k] for k in RULES}


def attempted(who, fn, *args):
    """fn's four answers, or None with the reason sealed."""
    try:
        return fn(*args)
    except Exception as e:
        F.note("%s count stopped: %s: %s" % (who, type(e).__name__, e))
        return None


def judge_run(red, run, o):
    row = {"run_id": run.run_id, "task": run.task, "seed": run.seed, "attempt": None, "finished": False,
           "result_sha256": None, "h_run_id": None, "h_sha256": None, "fr": None, "rhob": None}
    if o["state"] != "finished":
        return row
    c_sha = F.present_sha(run, o["attempt"])
    h, h_sha = F.raw(*F.reference(run))
    row.update(attempt=o["attempt"], finished=True, result_sha256=c_sha, h_run_id=h["run_id"], h_sha256=h_sha)
    try:
        c, _ = F.raw_run(run, o["attempt"])
    except F.BadFile as e:
        F.note(str(e))
        return row
    row["fr"] = attempted("FR's", fr_answers, c, h)
    row["rhob"] = attempted("RHOB's", rhob_answers, red, c, c_sha, h, h_sha)
    return row


def counts_agree(row):
    return row["fr"] is not None and row["fr"] == row["rhob"]


def passes(row):
    return row["finished"] and counts_agree(row) and row["fr"]["environment_matches"] is True \
        and all(row["fr"][k] is False for k in BAD)


def verdict(red, recs):
    rows = [judge_run(red, run, R.outcome(run, recs)) for run in R.pilot_runs()]
    return {"schema": SCHEMA, "written_utc": F.utc(), "reducer_sha256": red.SHA256,
            "agree": all(counts_agree(r) for r in rows if r["finished"]), "passes": all(map(passes, rows)),
            "runs": rows}


def shown(row, rule):
    """One rule's answer to print: the worse of the two counts, or "not known" when neither could be made."""
    got = [x[rule] for x in (row["fr"], row["rhob"]) if x is not None]
    return "not known" if not got else F.yes(all(got) if rule in GOOD else any(got))


def settled():
    if R.unsettled("pilot"):
        raise F.Refusal("a pilot run can still get a result; collect it, relaunch it or leave it out first")


def sealed():
    settled()
    recs = R.launches()
    new, old = verdict(F.reducer(), recs), F.read_json(path())
    if old is None or {**old, "written_utc": None} != {**new, "written_utc": None}:
        F.write_json(path(), new)
    for run, row in zip(R.pilot_runs(), new["runs"]):
        if row["finished"]:
            F.say("%s: %s, the two counts agree %s" % (run.run_id, ", ".join(
                "%s %s" % (WORDS[k], shown(row, k)) for k in RULES), F.yes(counts_agree(row))))
        else:
            F.say("%s: %s" % (run.run_id, R.outcome(run, recs)["state"]))
    F.say("the 48 may start: %s" % F.yes(new["passes"]))
    if any(r["finished"] and shown(r, "step0_link_holds") != "yes" for r in new["runs"]):
        F.say("a step-0 link didn't hold, so the launcher also wants a link_seen row in decisions.json")
    return 0


# ---- the full figures -------------------------------------------------------------------------------------------
def permission():
    """The decisions row that opens the figures."""
    rows = F.dated(R.decisions("seal_ended"))
    if not rows and path().is_file() and F.read_json(path())["passes"] is False:
        rows = [r for r in F.dated(R.decisions("open_pilot", F.sha256(path().read_bytes())))
                if J8_WORDS in r["words"] or re.search(r"\b[0-9a-f]{64}\b", r["words"])]
    if not rows:
        raise F.Refusal("the figures stay sealed: decisions.json has no dated seal_ended row, and no dated "
                        "open_pilot row on a verdict that didn't pass (a row's words need a real date, and none of "
                        "not, tbd, awaiting, pending or none yet; an open_pilot row's also need the hash that the "
                        "forecast's files are frozen at, or the sentence README.md gives)")
    return rows[-1]


def pooled(steps):
    n, ok = sum(s[0] for s in steps), sum(s[1] for s in steps)
    return {"draws": n, "passes": ok, "acceptance": ok / n, "capped_steps": sum(s[2] for s in steps)}


def instance_hours(run, attempt, recs, name="instance_hours"):
    rec = F.record(run, attempt, recs) or {}
    return (F.read_json(R.SEALED / (name + ".json")) or {}).get(rec.get("instance_id"))


def figures(run, attempt, recs):
    """One finished pilot run's figures. No judge score, reward or oracle value is read."""
    h, _ = F.raw(*F.reference(run))
    c, sha = F.raw_run(run, attempt)            # read last, so an error from here on names this run
    steps = count(c["draws"], c["stage"])
    return {"run_id": run.run_id, "task": run.task, "attempt": attempt, "result_sha256": sha,
            "acceptance_by_step": [b / a for a, b, _ in steps], "draws_by_step": [s[0] for s in steps],
            "blocks": {"%d-%d" % (a, b - 1): pooled(steps[a:b]) for a, b in BLOCKS + ((300, 400),)},
            "own_hours": F.own_hours(run, attempt), "instance_hours": instance_hours(run, attempt, recs),
            "instance_hours_from": (instance_hours(run, attempt, recs, "instance_hours_source") or {}).get("source"),
            "environment_differs": F.versions_differ(c["versions"], h["versions"]), "step0_link_holds": link(c, h)}


def show(fig):
    F.say("")
    F.say("%s (attempt %d)" % (fig["run_id"], fig["attempt"]))
    F.say("  steps      draws  passes  acceptance  capped steps")
    for name, b in fig["blocks"].items():
        F.say("  %-8s %7d %7d  %10.4f  %12d" % (name, b["draws"], b["passes"], b["acceptance"], b["capped_steps"]))
    hours = fig["instance_hours"] or {}
    F.say("  own hours %s, instance hours %s%s" % (*("unknown" if x is None else "%.3f" % x for x in (
        fig["own_hours"], hours.get("hours"))), " (an upper bound)" if fig["instance_hours_from"] == "bound" else ""))
    F.say("  environment fields that differ: %s" % (", ".join(fig["environment_differs"]) or "none"))
    F.say("  step-0 link holds: %s" % F.yes(fig["step0_link_holds"]))
    F.say("  acceptance at each step")
    for t in range(0, R.STEPS, 20):
        F.say("  %3d  %s" % (t, " ".join("%.2f" % x for x in fig["acceptance_by_step"][t:t + 20])))


def full():
    row = permission()
    settled()
    F.say("opened by %s: %s" % (row["kind"], row["words"]))
    recs, out, stopped = R.launches(), [], 0
    for run in R.pilot_runs():
        o = R.outcome(run, recs)
        if o["state"] != "finished":
            F.say("%s: %s" % (run.run_id, o["state"]))
            continue
        try:
            fig = figures(run, o["attempt"], recs)
        except Exception as e:              # the other runs' figures are still worth having
            F.report(e)
            stopped += 1
            continue
        out.append(fig)
        show(fig)
    F.write_json(R.reports_dir() / "pilot_full.json",
                 {"schema": "j6.pilot_full/1", "written_utc": F.utc(), "opened_by": row, "runs": out})
    return 1 if stopped else 0


def main(argv):
    ap = argparse.ArgumentParser(description="J6a's pilot rules, sealed by default")
    ap.add_argument("--mode", choices=("sealed", "full"), default="sealed")
    return full() if ap.parse_args(argv).mode == "full" else sealed()


if __name__ == "__main__":
    sys.exit(F.quiet_main(main))
