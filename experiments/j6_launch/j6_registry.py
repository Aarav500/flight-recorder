"""J6a's run registry: the 57 runs, their launch order and packing, the timers, the money line, and where every file
goes. Standard library only. It starts no process and makes no AWS call. launch_j6_aws.py, j6_read.py, link_check.py,
pilot_report.py, drift_check.py and export_j6.py all read their ids, paths and limits from here.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers one C run per instance, the rerun going first, the timers, the money line's rule and the folder
names. The seeds, the order, the reruns' places, the cap rules and the USD 926 are the plan's or the author's.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs" / "j6"                 # never committed
SEALED = RUNS_DIR / "SEALED"                    # everything a run or a launch leaves behind
PLAN_DIR = RUNS_DIR / "pinned"                  # the frozen plan, its hash file and its receipt
E1B_MAIN = ROOT / "runs" / "e1b" / "main"       # E1b's 96 main result files, their boot logs and their manifest
E1B_LAUNCHES = ROOT / "runs" / "e1b" / "launches.json"

TASKS = ("count_vowels", "is_prime", "second_largest")
SEEDS = tuple(range(300, 316))
PILOT_SEED = 300
STEPS, GROUP, K_ROUNDS = 400, 8, 8
STAGES = ("pilot", "main", "drift")
E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"     # the commit E1b's 96 main runs were baked from

# numpy.random.default_rng(20261221).permutation(48): MAIN_ORDER[i] is the unit that launches at place i, from 0.
ORDER_SEED = 20261221
MAIN_ORDER = (39, 16, 44, 43, 34, 2, 41, 31, 15, 23, 13, 19, 22, 27, 5, 25, 17, 30, 29, 46, 4, 21, 38, 18,
              45, 36, 33, 40, 6, 11, 28, 0, 9, 47, 12, 20, 35, 7, 24, 37, 42, 14, 3, 8, 26, 32, 10, 1)
ORDER_SHA256 = "266f6d06a9c2200195e126d7dc1401af50b004d568cef5e2f9cb59bfa88687c1"      # launch_order.jsonl's bytes
RERUNS = {("count_vowels", 301): "judge", ("count_vowels", 308): "judgegate",
          ("is_prime", 314): "judge", ("is_prime", 309): "judgegate",
          ("second_largest", 306): "judge", ("second_largest", 313): "judgegate"}
PLAN_ARM = {"judge": "H", "judgegate": "G", "constrained": "C"}

# Hard stops, in minutes, and the money line.
TIMER_MIN = {"constrained": 600, "judge": 180, "judgegate": 180}
STALL_MIN, BACKSTOP_PAD_MIN, BOOT_SLACK_MIN = 45, 30, 15
IN_FLIGHT_MAX = 18              # J6 instances alive at once
RATE_USD_H = 1.877111           # g6e.xlarge list price 1.861 plus the 100 GB disk and the public IPv4 address
LIMIT_USD = 926.0               # the author's ceiling: every launch together, relaunches included
S3_RESERVE_USD = 1.0            # held back from the ceiling for S3 storage and requests
MODEL_BYTES = 7197497526        # the three pinned model snapshots, per instance

S3_ROOT = "e1/j6"               # under e1/, the only prefix the instance role may use

# Final rc values an instance or --collect writes when a run ended for a reason outside the job.
MACHINE_RC = ("interrupted", "not-run", "boot-failed", "no-job", "bad-job", "lost")


class Run(NamedTuple):
    stage: str                  # pilot, main or drift
    run_id: str
    arm: str                    # constrained, judge or judgegate
    task: str
    seed: int
    launch: int                 # place in its stage's order, from 0; a drift run carries its host's place
    host: Optional[str]         # drift only: the main C run whose instance it shares


def c_run_id(task, seed, stage):
    return "j6c_constrained_%s_s%d%s" % (task, seed, "_pilot" if stage == "pilot" else "")


def e1b_run_id(arm, task, seed):
    return "e1b_%s_%s_s%d" % (arm, task, seed)


def units():
    """The 48 (task, seed) units, sorted by task name and then seed."""
    return [(t, s) for t in sorted(TASKS) for s in SEEDS]


def pilot_runs():
    return [Run("pilot", c_run_id(t, PILOT_SEED, "pilot"), "constrained", t, PILOT_SEED, i, None)
            for i, t in enumerate(sorted(TASKS))]


def main_runs():
    """The 48 C runs in launch order."""
    u = units()
    return [Run("main", c_run_id(*u[j], "main"), "constrained", u[j][0], u[j][1], i, None)
            for i, j in enumerate(MAIN_ORDER)]


def drift_runs():
    """The 6 reruns, in their hosts' launch order."""
    return [Run("drift", e1b_run_id(RERUNS[r.task, r.seed], r.task, r.seed), RERUNS[r.task, r.seed], r.task, r.seed,
                r.launch, r.run_id) for r in main_runs() if (r.task, r.seed) in RERUNS]


def all_runs():
    return pilot_runs() + main_runs() + drift_runs()


def find(stage, run_id):
    hit = [r for r in all_runs() if r.stage == stage and r.run_id == run_id]
    if len(hit) != 1:
        raise KeyError("%s/%s isn't one of J6a's runs" % (stage, run_id))
    return hit[0]


def order_problems(raw):
    """Why raw isn't the pinned launch_order.jsonl, or isn't the order and the reruns above. [] when both hold."""
    out = []
    if hashlib.sha256(raw).hexdigest() != ORDER_SHA256:
        out.append("launch_order.jsonl isn't the pinned file")
    try:
        rows = [json.loads(x) for x in raw.decode("ascii").splitlines()]
    except ValueError:
        return out + ["launch_order.jsonl doesn't parse"]
    want = [{"launch": r.launch, "task": r.task, "seed": r.seed, "arm": "C",
             "rerun_on_same_instance": PLAN_ARM.get(RERUNS.get((r.task, r.seed)))} for r in main_runs()]
    if rows != want:
        out.append("launch_order.jsonl isn't the registry's order")
    return out


def instances(stage):
    """First attempts as instance batches, in launch order. "main" carries the 6 drift reruns: on a host instance the
    rerun goes first and the C run second."""
    if stage == "pilot":
        return [(r,) for r in pilot_runs()]
    if stage != "main":
        raise ValueError("stage %r has no batches of its own" % (stage,))
    guest = {d.host: d for d in drift_runs()}
    return [(guest[r.run_id], r) if r.run_id in guest else (r,) for r in main_runs()]


def backstop_min(arms):
    """Minutes after boot at which an instance powers itself off, whatever happened."""
    return sum(TIMER_MIN[a] for a in arms) + BACKSTOP_PAD_MIN


def bound_h(arms):
    """The most hours an instance running these arms one after another can be billed."""
    return (backstop_min(arms) + BOOT_SLACK_MIN) / 60.0


def bound_usd(arms):
    return bound_h(arms) * RATE_USD_H


# ---- where files go -------------------------------------------------------------------------------------------
def folder(stage, attempt=1):
    if stage not in STAGES or attempt not in (1, 2):
        raise ValueError("no folder for stage %r, attempt %r" % (stage, attempt))
    return stage if attempt == 1 else stage + "_r2"


def s3_key(stage, run_id, attempt=1):
    """The run's S3 folder, relative to the bucket. Never print or store the bucket's name with it."""
    return "%s/%s/%s" % (S3_ROOT, folder(stage, attempt), run_id)


def run_ref(stage, run_id, attempt=1):
    """How SEALED/decisions.json names one attempt of one run."""
    return "%s/%s" % (folder(stage, attempt), run_id)


def result_path(stage, run_id, attempt=1):
    return SEALED / folder(stage, attempt) / (run_id + ".json")


def partial_path(stage, run_id, attempt=1):
    """What a run that broke off left behind. No reader opens it as a run."""
    return SEALED / folder(stage, attempt) / "partial" / (run_id + "_partial.json")


def log_path(stage, run_id, attempt=1):
    return SEALED / folder(stage, attempt) / "logs" / (run_id + ".log")


def boot_log_path(stage, run_id, attempt=1):
    return SEALED / folder(stage, attempt) / "logs" / (run_id + ".boot.log")


def status_path(stage, run_id, attempt=1):
    return SEALED / folder(stage, attempt) / "status" / (run_id + ".json")


def manifest_path(stage, attempt=1):
    return SEALED / folder(stage, attempt) / "MANIFEST.sha256"


def reports_dir():
    return SEALED / "reports"


def export_dir():
    return SEALED / "export"


def e1b_path(arm, task, seed):
    return E1B_MAIN / (e1b_run_id(arm, task, seed) + ".json")


def e1b_boot_log_path(arm, task, seed):
    return E1B_MAIN / "logs" / (e1b_run_id(arm, task, seed) + ".boot.log")


# ---- how a run ended ------------------------------------------------------------------------------------------
def _read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def launches():
    return _read_json(SEALED / "launches.json", [])


def decisions(kind, ref=None):
    """Rows of SEALED/decisions.json of one kind, for one run_ref() or file hash, that carry words."""
    rows = _read_json(SEALED / "decisions.json", [])
    return [r for r in rows if r.get("kind") == kind and (ref is None or r.get("ref") == ref)
            and str(r.get("words") or "").strip()]


def outcome(run, recs=None):
    """{"state", "attempt", "rc", "timer_stop"} of one run, from launch records, status copies and whether a result
    file is there. Never opens a result file. state: "queued" (never launched); "running" (launched, no collected
    final status); "finished" (final rc 0 and a result file); "failed" (any other final rc, or no result file).
    Only the state may be printed: rc and timer_stop are sealed."""
    recs = launches() if recs is None else recs
    tries = sorted(r["attempt"] for r in recs if r.get("stage") == run.stage and r.get("run_id") == run.run_id)
    if not tries:
        return {"state": "queued", "attempt": None, "rc": None, "timer_stop": False}
    a = tries[-1]
    st = _read_json(status_path(run.stage, run.run_id, a), None)
    if not isinstance(st, dict) or st.get("rc") is None:
        return {"state": "running", "attempt": a, "rc": None, "timer_stop": False}
    ok = type(st["rc"]) is int and st["rc"] == 0 and result_path(run.stage, run.run_id, a).is_file()
    return {"state": "finished" if ok else "failed", "attempt": a, "rc": st["rc"],
            "timer_stop": bool(st.get("timer_stop"))}


def relaunch_needs(o):
    """The kind of decisions row that a relaunch of this failed first attempt needs, or None. Sealed: print only that
    a row is needed, never which kind."""
    if o["state"] != "failed" or o["attempt"] != 1:
        raise ValueError("only a failed first attempt can be relaunched")
    if o["timer_stop"]:
        return "timer_stop"                     # the author's words
    return None if o["rc"] in MACHINE_RC else "failure_seen"


def unseen_failures(recs=None):
    """run_ref()s of failed attempts that stopped inside the job, a timer stop included, that no decisions row names
    yet. While there's one, nothing new launches: 48 runs of a broken job would spend the money for nothing."""
    recs, out = launches() if recs is None else recs, []
    for r in all_runs():
        o = outcome(r, recs)
        if o["state"] == "failed" and o["rc"] not in MACHINE_RC:
            ref = run_ref(r.stage, r.run_id, o["attempt"])
            if not any(decisions(k, ref) for k in ("failure_seen", "timer_stop", "leave_out")):
                out.append(ref)
    return out


def unsettled(stage):
    """Run ids of a stage that can still get a result: queued, running, or failed once with the relaunch unused. A
    run the author said to leave out (a "leave_out" row) counts as settled unless it's running. [] means the stage is
    over, whatever its runs ended with."""
    recs, out = launches(), []
    for r in all_runs():
        if r.stage != stage:
            continue
        o = outcome(r, recs)
        open_ended = o["state"] == "queued" or (o["state"] == "failed" and o["attempt"] == 1)
        if o["state"] == "running" or (open_ended and not decisions("leave_out", run_ref(r.stage, r.run_id))):
            out.append(r.run_id)
    return out
