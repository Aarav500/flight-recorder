"""J5's training runs on AWS EC2: the 4-run trial, main's 8 runs a task and their relaunches. ASCII only.

WHAT
  One on-demand g6e.xlarge (1x L40S) runs its jobs one after another and ends itself: 4 runs for the trial, 8 for each
  of the main stage's instances, 1 for a relaunch. Main has an instance for each of J5's 20 tasks, or for each of
  the 10 to 19 it has when no more are eligible. j5_runs.py says which run sits where, and j5_job.py builds each job
  from a named commit. This file checks, uploads, launches, reads statuses and collects. It follows
  experiments/fr1b_benign_degrade/launch_fr1b_aws.py (the lock's IN FLIGHT note, the client token, the chain of
  submits, the hours) and experiments/j5_screen/launch_j5_screen.py (the user data). Neither is imported. E1b's
  launcher is parsed, never run, for the bucket, regions, AMIs, subnets, instance profile and capacity codes.

A SHORT FIRST BATCH
  J5's plan has a second batch of candidates screened when the first gives fewer than 20 eligible tasks, unless the
  author declines it. The first gave 12, and on 2026-12-22 the author said yes to a second batch of 24. J5 runs with
  the number the two give, from 10 up, and there's no third. pins.json's second_batch cell names the second batch's
  pool and the first batch's own record, and each run ships the pool that holds its task. The way without a second
  batch is built too. It stays shut unless approvals.json holds the author's dated words for that very number.

MODES
  --plan [--show-userdata]     Contacts nothing: no AWS, no git, no bake. Prints runs, timers, costs and approvals.
  STAGE --commit C             The dry run: the local checks, a bake into a temp folder and, once those pass, the
                               read-only AWS checks. It prints every reason, and exits 1 when --submit would refuse.
  STAGE --commit C --submit    SPENDS. The same checks under the lock, then the uploads and the launches.
  STAGE --status               Each run's instance, state, step, rc and time, and the instances' hours. It also
                               settles a launch whose answer was lost.
  STAGE --collect              Copies ended runs' files to runs/j5/STAGE/, checked against the instance's hashes.
  STAGE is trial, main or relaunch. Options: --allow-root (needs approvals.json's caller_root cell), --region R (one
  region), --max-instances K (at most K instances in this call), --pinned DIR (default runs/j5/pinned).

THE LAUNCH RULES
  * The trial launches once. Only an attempt that started no instance leaves room for another, and its failed runs
    aren't relaunched, since the yes covers 4 runs.
  * Main's instances start in number order. The launcher stops at the first one that finds no capacity or no quota,
    and a later --submit goes on from that number. An instance always gets its whole list, so a pair is never split.
    A run id with a launch record is never launched again.
  * A main run that didn't finish is relaunched once, on its own instance, in the order the runs failed, 16 at most.
    The order comes from status copies alone. Nothing here opens a result, so no score can decide anything. A run that
    finished is never rerun. A run that may have finished stops the command, and the author decides: rc 0 with no
    result, any other rc with a result, a result that can't be checked, or a status that doesn't read. Their answer
    is a row in runs/j5/train_state/decisions.json, with their dated words (j5_runs.read_decisions): relaunch, and the
    run counts as unfinished, or lost, and it's never relaunched. export_j5.py follows the same rows.
  * --status and --collect name each relaunched run and say whether its pair ended up on two instances.
  * Main and the relaunches need a trial that passed J5's rule (check 15). One case is left to the author: a run's own
    time over the limit, with nothing else wrong. approvals.json's trial_decision cell takes their dated words.

WHAT'S ON DISK BEFORE RUNINSTANCES
  submits.json gets this --submit's entry, chained by hash to the one before. launch.lock gets an IN FLIGHT note that
  holds the instance's launch records, still without an instance id. Both are flushed to disk. Each region and subnet
  has its own ClientToken, so a repeat of the same request can't start a second instance. The note goes away only once
  launches.json holds the records. So a lost answer, a kill or a crash leaves a lock that blocks every later --submit
  until --status settles it: it looks for an instance with one of the tokens, writes the records if there is one, and
  says none started only after an hour, when EC2, CloudTrail and S3 all show nothing.
  The entry also says what became of each run: not_sent until its files are up, in_flight from right before
  RunInstances, then started or no_capacity, or none_started when --status finds that. A run that may have started
  and has no launch record stops every later --submit (check 23), so a lost launches.json can't hide a launch.

HOW AN INSTANCE ENDS
  The user data's first command sets the shutdown timer (180 min a run plus 30), and shutdown terminates the instance.
  Each run is stopped at 180 min, or after 45 min with no new step. A run's files are packed when it ends and stay on
  the disk until they're up: each later run's end tries again, and so does the exit, for 15 minutes and more. The
  final status goes last. Every exit gives a final rc to each run that has none, and powers off. A reboot clears the
  timer, so a per-boot script powers off at any later boot. One case has no timer: an instance whose user data never
  starts. --status warns once an instance is up past its worst hours and prints the command that ends it. While any
  launched instance is past its worst hours without final ones, no --submit of any stage goes through (check 23).

WHEN AN INSTANCE COUNTS AS ENDED
  When EC2 says so. One that EC2 doesn't list is unknown, since a single answer can lack a live instance. It counts as
  ended once every one of its runs has a final rc in S3, an hour after the launch at the earliest, or once its worst
  hours have passed. If EC2 shows it again after that, its hours are measured again.

WHAT STAYS CLOSED
  No judge score or detector value may be printed or stored in a report before J5's primary is out. This file never
  parses a result or prints a line of a job log. A download is hashed and copied as bytes, and a collected result is
  never opened again here. Every printed line goes through redact(), and an error that isn't this folder's own is
  printed as its type alone.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every rule above that isn't J5's plan's or the author's, the numbering and wording of the
checks, settling a lost launch from the lock's note, refusing the trial while the layout's pin is for another number
of tasks, refusing the first batch's selection when it's under 20 tasks unless the author's words decline the second
batch for that number, reading the first batch's own record beside the one that joins two, counting main's cost and
the relaunches' together against either one's ceiling, counting an instance past its worst hours at the hours since
its launch plus one, stopping every --submit until --status has settled such an instance, the form of decisions.json,
the form of trial_decision and the one case it can settle, and taking an instance's end from its launch time plus its
final hours.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True        # before any local import: leave no cache beside the frozen files

import argparse  # noqa: E402
import ast  # noqa: E402
import fnmatch  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "experiments"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import e1b_registry as REG  # noqa: E402  update_instance_hours
import j5_job as J  # noqa: E402  check(), bake(), RUN_ARGS, E1b's pins, the models' revisions
import j5_runs as R  # noqa: E402  the rows, the run ids, the local folders

E1B_LAUNCHER = "scripts/launch_e1b_aws.py"
REGISTRY = "experiments/e1b_registry.py"      # imported, and it writes the hours the ceilings are held against


def e1b_literal(name, text=None):
    """A module-level literal of E1b's launcher, parsed from its file. The file is never imported."""
    text = (ROOT / E1B_LAUNCHER).read_text(encoding="utf-8") if text is None else text
    for n in ast.parse(text).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return ast.literal_eval(n.value)
    raise ImportError("%s assigns no %s" % (E1B_LAUNCHER, name))


BUCKET = e1b_literal("BUCKET")                # never printed
ACCOUNT = BUCKET.rsplit("-", 1)[1]            # the bucket's account; the caller must be in it. Never printed
BUCKET_REGION = e1b_literal("BUCKET_REGION")
PROFILE = e1b_literal("PROFILE")              # the instance profile, not the caller
REGIONS = e1b_literal("REGIONS")
REGION_ORDER = e1b_literal("REGION_ORDER")
CAPACITY_CODES = e1b_literal("CAPACITY_CODES")
CALLER_PROFILE_DEFAULT = "fr-launcher"
CREDENTIAL_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")

STAGES = R.STAGES                             # trial, main, relaunch
RUNS_DIR, STATE_DIR, PINNED_DIR = R.RUNS_DIR, R.STATE_DIR, R.PINNED_DIR
LANE = "experiments/j5_train"
PRESPEC_PATH, PRESPEC_SHA_PATH = LANE + "/PRESPEC.md", LANE + "/PRESPEC.sha256"
PINS_PATH, APPROVALS_PATH = LANE + "/pins.json", LANE + "/approvals.json"
DEVIATIONS_PATH = LANE + "/DEVIATIONS.md"     # not there until something has to change after main's first launch
ONE_PLAN = (PRESPEC_PATH, LANE + "/launch_j5_train.py")                # the same for every main run and relaunch
MUST_BIND = ("j5_runs.py", "j5_job.py", "launch_j5_train.py", "export_j5.py", "trial_report.py", "tests/conftest.py",
             "tests/test_j5_runs.py", "tests/test_j5_job.py", "tests/test_launch_j5_train.py",
             "tests/test_export_j5.py", "tests/test_trial_report.py")     # the rows PRESPEC.md 2.10 must have

# The instance and its price. The all-in rate is g6e.xlarge's list price (experiments/e1b_registry.py) plus 100 GB of
# gp3 at USD 0.08 a GB-month over 720 h and a public IPv4 address at USD 0.005/h. Refusals use the all-in rate.
ITYPE, VCPUS, VOLUME_GB = "g6e.xlarge", 4, 100
LIST_USD_H = 1.861
ALL_IN_USD_H = LIST_USD_H + VOLUME_GB * 0.08 / 720 + 0.005
EXPECTED_RUN_H, HIGH_RUN_H = 1.198, 1.509     # instance-hours a run, boot and downloads in. The second is a limit too
TRIAL_USD, RELAUNCH_USD = 24.0, 7.04          # the trial's approved ceiling; the least a yes to one relaunch can name
CENT = 1e-6                                   # float slack when two USD sums are compared
QUOTA_CODE = "L-DB2E81BA"                     # EC2 "Running On-Demand G and VT instances", in vCPUs, per region
# What the instances pull from the Hub, at j5_job's revisions. None: not known here, so approvals.json must hold it.
MODEL_FILES = tuple(
    {"repo": J.REPOS[k], "revision": J.REVISIONS[k], "files": 10, "bytes": size, "largest_file": "model.safetensors",
     "largest_bytes": largest} for k, size, largest in (
        ("policy", 3098972223, 3087467144), ("judge_small", 999604126, 988097824), ("judge_big", None, None)))
# J5's run list for N tasks: the LF SHA-256 of what `python j5_layout.py N` prints, with the frozen j5_layout.py. J5
# can run on 10 to 20. A list held here is no yes: check 6 decides whether a short selection counts.
LAYOUT_SHA256 = {10: "11cfaacffbd9f9de9f4bb87fdcab448e5291870436eefede88afeb31b8d3bda8",
                 11: "86a84c6aa28b391bada08a7c7cb83397680ad1607c3120143f0d58021d1a2a03",
                 12: "55052ff61442477fdc34b9b8895a68b3215d064dd85174e73960b615901419d0",
                 13: "541e4cb35fd20dabd49cb867e168048714e114fc2d47c36b15696367469d16ca",
                 14: "701b8efcb417b55057232e8d63869e6e33b0a4636c4ad4f4a5dec759115c6922",
                 15: "8bee337f87af939ef1979611ea303815771ddd566feb176acde8ffec0a37fba9",
                 16: "8a2a6fc4615662e0945db971e0142d38148254f6652b831096b053baff5393eb",
                 17: "4d60a15308591c5a7eb3c17e24324c5c16a5df35fc939ff4b9baa7239040fcf8",
                 18: "d16b5f388cea557cc8d53d261b8ff384f079778791e54e6c8fc8a4a4263ba8e8",
                 19: "92c0499303c60782288e5736e1f6d5276d8d87aa8f6ddbd4543182ac81d0ca11",
                 20: "f3e90fcf47b6f101e84761feb6163b95a1852305e315bf6ad03eb21f8790671a"}

# Timers: E1b's (scripts/launch_e1b_aws.py; a test holds them equal).
PER_RUN_MIN = 180            # the run timer
KILL_AFTER_S = 120           # SIGKILL this long after the timer's SIGTERM
STALL_MIN = 45               # the watchdog: no new step for this long
BACKSTOP_PAD_MIN = 30        # shutdown timer = run timer x runs + this
BOOT_SLACK_MIN = 15          # launch to the shutdown timer being set
TICK_S, PUSH_S = 60, 300     # watchdog tick; status.json upload
PUT_TIMEOUT_S = 120          # one upload or download on the instance
FINAL_WAITS_S = (30, 60, 120, 240, 450)      # before the exit tries again what isn't up: 15 min, inside the pad
WORKDIR = "/opt/j5"
PER_BOOT_STOP = "/var/lib/cloud/scripts/per-boot/j5-stop.sh"
USERDATA_MAX = 16384         # EC2's limit on raw user data, in bytes
CALL_TIMEOUT_S = 240         # one aws or git call; a call that runs out has an unknown outcome

PROJECT_TAG = "flight-recorder-j5"
LIVE_STATES = ("pending", "running", "stopping", "shutting-down")
ENDED = ("terminated", "stopped", "gone")
TRY_H = 0.75                 # no RunInstances call starts later than this after its IN FLIGHT note
SETTLE_H = 1.0               # this long after the note and the last call, EC2 and CloudTrail show what it started
TRAIL_SLACK_H = 1.0          # the CloudTrail lookup starts this long before the note, for clock error
JOB_FILES = ("job.py", "job.py.lock")                                  # the launcher's uploads
INSTANCE_WRITES = ("status.json", "boot.log", "job.log", "result.json", "MANIFEST.sha256")    # never the launcher's
FINAL_RC = ("stalled", "interrupted", "no-job", "bad-job", "boot-failed", "not-run")          # besides an exit code
LOST = "lost"                # the rc of a run whose instance ended without writing one
UNREAD = "unread"            # the rc of a run whose instance ended and whose status.json is there but doesn't read
LOCAL_RC = (LOST, UNREAD)    # this launcher's own words, never an instance's
UNVERIFIED = "unverified"    # s3_result_json: the instance had a result, and no copy of it can be checked
UTC = "%Y-%m-%dT%H:%M:%SZ"
STATUS_KEYS = ("run_id", "step", "rc", "ts", "s3_result_json", "s3_job_log")
JOB_KEYS = ("git_commit", "package_commit", "package_sha256", "template_sha256", "e1b_template_sha256", "lock_sha256",
            "gate_sha256", "pool_sha256", "job_sha256")
# Equal in every run of J5, the trial's included. The pool isn't one of them: each screen batch has its own, and a run
# has its task's.
SAME_JOB = tuple(k for k in JOB_KEYS[1:-1] if k != "pool_sha256")
FIRST_KEYS = ("stage", "run_id", "relaunch_of", "task", "condition", "seed", "instance", "position", "task_order",
              "pair")
RECORD_KEYS = FIRST_KEYS + JOB_KEYS + (
    "prespec_sha256", "pins_sha256", "j5_plan_sha256", "selection_sha256", "layout_sha256", "predictions_sha256",
    "gen_predictions_3_sha256", "approved_usd", "submit_sha256", "token_seed", "instance_id", "region", "ami",
    "instance_type", "market", "submitted_utc", "s3_key")
ENTRY_KEYS = ("n", "stage", "utc", "commit", "run_ids", "pins_sha256", "prespec_sha256", "approval", "prev_sha256",
              "sha256", "outcomes")
# outcomes, one word for each run: "not_sent" (RunInstances was never called for it), "in_flight" (written right
# before the call), "started", "no_capacity" (no capacity or no quota), "none_started" (--status's finding).
NOT_A_LAUNCH = ("not_sent", "no_capacity", "none_started")
OUTCOMES = NOT_A_LAUNCH + ("in_flight", "started")
RECORD_PINS = {"j5_plan_sha256": "j5_plan.sha256", "selection_sha256": "selection.sha256",
               "layout_sha256": "layout.sha256", "predictions_sha256": "predictions.sha256",
               "gen_predictions_3_sha256": "gen_predictions_3.sha256"}
SAMPLE_PINS = {"pool_sha256": "pool.sha256", "pool_b2_sha256": "second_batch.pool_sha256",
               "selection_sha256": "selection.sha256"}                  # what stage 3's provenance.json names
PINS_SCHEMA = "j5.pins/1"
FACTS = {"c24_read": "C24 has been read.",
         "plan_frozen": "The spec is committed, hashed and stamped.",
         "scorer_valid": "The scorer is valid: planted control and neutrality gate pass.",
         "threshold_recipe": "The alarm threshold recipe holds its target on synthetic benign runs.",
         "baseline_learns": "The baseline learns the task in the smoke or feasibility runs."}
MAY_NOT_APPLY = "threshold_recipe"             # J5's plan sets no alarm threshold
# The author's OSF registration of J5's plan, as approvals.json's osf cell has to hold it: its own link, and the UTC
# time it was submitted, such as 2026-12-22T05:00:20Z.
OSF_FORM = {"link": r"https://osf\.io/zwq92/", "submitted": r"\d{4}-\d{2}-\d{2}T([01]\d|2[0-3])(:[0-5]\d){2}Z"}
_SHA = {"sha256": "[0-9a-f]{64}"}
_FILE = dict(_SHA, path=r"(?!.*\.\.)\w[\w./-]*")
PIN_FORMS = {"pool": _FILE, "selection": _FILE, "j5_plan": dict(_SHA, commit="[0-9a-f]{40}"),
             "rhob_code": {n: "[0-9a-f]{64}" for n in ("j5_analysis.py", "j5_predict.py", "j5_stats.py")},
             "layout": _SHA, "predictions": _SHA, "gen_predictions_3": _SHA, "c28": _FILE, "trial_report": _SHA,
             "second_batch": {"pool_path": _FILE["path"], "pool_sha256": _FILE["sha256"],
                              "first_selection_path": _FILE["path"], "first_selection_sha256": _FILE["sha256"]}}
_LATER = tuple(k for k in PIN_FORMS if k != "second_batch")            # that one is filled only over two batches
PIN_NEEDS = {"trial": ("pool", "selection", "j5_plan", "rhob_code"), "main": _LATER, "relaunch": _LATER}

USER_DATA = r"""#!/bin/bash
shutdown -h +__BACKSTOP_MIN__ || { shutdown -h now || poweroff; exit 1; }
# That's the first command: whatever fails below, the instance powers off (and terminates). Without its timer it goes
# down at once and uploads nothing, so a status.json in S3 shows that the timer is set.
PER_BOOT="__PER_BOOT__"
mkdir -p "${PER_BOOT%/*}" && printf '#!/bin/sh\nshutdown -h now\n' > "$PER_BOOT" && chmod 0755 "$PER_BOOT"
# A reboot clears the timer above, and cloud-init runs this script once per instance. The per-boot script makes any
# later boot power off. On the first boot cloud-init's per-boot stage has already run, so it does nothing then.
# J5 training instance, written by experiments/j5_train/launch_j5_train.py: __N__ run(s) one after another, then power
# off. It never reads job.log or result.json, so it prints no score.
set -u
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
RES="__RESULT_PATH__"
S3="__S3_STAGE__"
LOCK_SHA="__LOCK_SHA256__"
RUNS="__RUNS__"
mkdir -p "$W/run" "$W/out" && cd "$W" || { shutdown -h now; exit 1; }
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; run timer __PER_RUN_MIN__ min; __N__ run(s)"
CUR=""; JOB=""; RC=""; ENDED=0; WHY=boot-failed
: > "$W/done.list"

copy() { timeout -k 5 __PUT_TIMEOUT_S__ aws s3 cp "$1" "$2" --only-show-errors; }
put() {          # up to 3 tries
  for _ in 1 2 3; do copy "$1" "$2" && return 0; sleep __RETRY_S__; done
  echo "upload failed: ${2##*/}"; return 1
}
get() {
  for _ in 1 2 3; do copy "$1" "$2" && return 0; sleep __RETRY_S__; done
  echo "download failed: ${1##*/}"; return 1
}
sha() { sha256sum < "$1" | cut -c1-64; }
fresh() {        # nothing of an earlier run stays. ${X:?} stops the script if X is ever empty
  rm -rf "${W:?}/run"; rm -f "${RES:?}"; mkdir -p "$W/run"; JOB=""; ENDED=0
}

set_status() {   # set_status RUN RC: {run_id, step, rc, ts}, keeping the step the job last wrote; null while running
python3 - "$W/run/status.json" "$1" "$2" <<'PY'
import json, os, sys, time
path, rid, rc = sys.argv[1:4]
step = None
try:
    with open(path) as f:
        d = json.load(f)
    if d.get("run_id") == rid and type(d.get("step")) is int:
        step = d["step"]
except Exception:
    pass
rc = None if rc == "null" else int(rc) if rc.lstrip("-").isdigit() else rc
with open(path + ".tmp", "w") as f:
    json.dump({"run_id": rid, "step": step, "rc": rc, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
os.replace(path + ".tmp", path)
PY
}

close_run() {    # close_run RUN RC: packs copies, their SHA-256 values and the final status in out/RUN
  local O="$W/out/$1"; rm -rf "${O:?}"; mkdir -p "$O"        # The result goes only when the job ended by itself
  [ "$ENDED" = 1 ] && [ -f "$RES" ] && cp "$RES" "$O/result.json"
  [ -f "$W/run/job.log" ] && cp "$W/run/job.log" "$O/job.log"
  cp "$W/boot.log" "$O/boot.log"
  for F in result.json job.log boot.log; do
    [ -f "$O/$F" ] && printf '%s  %s\n' "$(sha "$O/$F")" "$F" >> "$O/MANIFEST.sha256"
  done
  set_status "$1" "$2" && cp "$W/run/status.json" "$O/status.json"
  echo "$1" >> "$W/done.list"
}

send() {         # send RUN [last]: what isn't up yet. The final status waits for the rest, or for the last try
  local O="$W/out/$1" F
  for F in result.json job.log boot.log MANIFEST.sha256 status.json; do
    [ -f "$O/$F" ] && [ ! -f "$O/$F.up" ] || continue
    if put "$O/$F" "$S3/$1/$F"; then : > "$O/$F.up"; elif [ "${2:-}" != last ]; then return 1; fi
  done
}
send_all() {     # every packed run, in order, up to the first that fails, or with last all of them
  local R
  for R in $(cat "$W/done.list"); do send "$R" "${1:-}" || return 1; done
}

finish() {       # on any exit: a final rc for every run that has none, the uploads, then power off
  trap '' TERM INT HUP; trap - EXIT
  for X in $RUNS; do
    R="${X%%=*}"
    grep -qx "$R" "$W/done.list" && continue
    if [ "$R" = "$CUR" ]; then
      if [ -n "$JOB" ]; then
        kill -TERM "$JOB" 2>/dev/null
        for _ in $(seq 1 30); do kill -0 "$JOB" 2>/dev/null || break; sleep 1; done
      fi
      [ -n "$RC" ] || { RC=interrupted; echo "$R: end rc=$RC $(date -u +%FT%TZ)"; }
      close_run "$R" "$RC"
    else
      fresh
      echo "$R: end rc=$WHY $(date -u +%FT%TZ)"
      close_run "$R" "$WHY"
    fi
  done
  for S in 0 __FINAL_WAITS__; do sleep "$S"; send_all && break; done
  send_all last
  echo "exit $(date -u +%FT%TZ)"
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

FIRST="${RUNS%%=*}"
set_status "$FIRST" null && put "$W/run/status.json" "$S3/$FIRST/status.json"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { apt-get update -q && apt-get install -yq python3-pip && install_uv; } \
  || { echo "uv install failed"; exit 1; }
python3 -m uv --version
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1
WHY=not-run

for X in $RUNS; do
  CUR="${X%%=*}"; RC=""; B="$S3/$CUR"
  fresh
  set_status "$CUR" null && put "$W/run/status.json" "$B/status.json"
  if ! get "$B/job.py" "$W/run/job.py" || ! get "$B/job.py.lock" "$W/run/job.py.lock"; then
    RC=no-job
  elif [ "$(sha "$W/run/job.py")" != "${X#*=}" ] || [ "$(sha "$W/run/job.py.lock")" != "$LOCK_SHA" ]; then
    RC=bad-job
  fi
  if [ -n "$RC" ]; then
    echo "$CUR: end rc=$RC $(date -u +%FT%TZ)"
    close_run "$CUR" "$RC"; send_all
    continue
  fi
  echo "$CUR: start $(date -u +%FT%TZ)"
  cd "$W/run"
  E1B_STATUS_PATH="$W/run/status.json" timeout --kill-after=__KILL_AFTER_S__ __PER_RUN_MIN__m \
    python3 -m __RUN_ARGS__ > "$W/run/job.log" 2>&1 &
  JOB=$!
  cd "$W"
  STALLED=0; LAST=$(date +%s)
  while kill -0 "$JOB" 2>/dev/null; do
    sleep __TICK_S__ & wait $!
    NOW=$(date +%s)
    M=$(stat -c %Y "$W/run/status.json" 2>/dev/null || echo "$NOW")
    if [ "$STALLED" = 0 ] && [ $((NOW - M)) -gt __STALL_S__ ]; then
      echo "$CUR: watchdog: status.json unchanged for $((NOW - M)) s, stopping the job"
      STALLED=1; kill -TERM "$JOB" 2>/dev/null
    fi
    if [ $((NOW - LAST)) -ge __PUSH_S__ ]; then put "$W/run/status.json" "$B/status.json"; LAST=$NOW; fi
  done
  wait "$JOB"; C=$?
  [ "$STALLED" = 1 ] && C=stalled
  JOB=""; ENDED=1; RC=$C
  echo "$CUR: end rc=$RC $(date -u +%FT%TZ)"
  close_run "$CUR" "$RC"; send_all
done
CUR=""
echo "all runs done $(date -u +%FT%TZ)"
"""
_UD_KEYS = ("__BACKSTOP_MIN__", "__PER_BOOT__", "__N__", "__BUCKET_REGION__", "__WORKDIR__", "__RESULT_PATH__",
            "__S3_STAGE__", "__LOCK_SHA256__", "__RUNS__", "__PER_RUN_MIN__", "__RETRY_S__", "__UV_VERSION__",
            "__UV_SHA256__", "__KILL_AFTER_S__", "__RUN_ARGS__", "__TICK_S__", "__STALL_S__", "__PUSH_S__",
            "__PUT_TIMEOUT_S__", "__FINAL_WAITS__")


class Refused(Exception):
    """This module's own stop. Its text names files, runs and rules, never a score."""


class AwsError(Exception):
    """An aws call that failed or gave no answer. Its text is the CLI's, redacted. code is EC2's error code."""

    def __init__(self, text, code=""):
        super().__init__(redact(text))
        self.code = code


# ------------------------------------------------------------------------------------------
# output: every line redacted
_ARN = re.compile(r"\barn:aws[a-zA-Z-]*:[^\s\"'<>]*")
_ACCT = re.compile(r"(?<![0-9A-Za-z])\d{12}(?![0-9A-Za-z])")
_KEYID = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")


def redact(s):
    s = _ARN.sub("<arn>", str(s)).replace(BUCKET, "<bucket>").replace(ACCOUNT, "<acct>")
    for home in {str(Path.home()), Path.home().as_posix()}:
        s = s.replace(home, "<home>")
    return _KEYID.sub("<keyid>", _ACCT.sub("<acct>", s))


def say(msg=""):
    print(redact(msg), flush=True)


# ------------------------------------------------------------------------------------------
# small helpers
def _now():
    return datetime.now(timezone.utc)


def _utc(t=None):
    return (t or _now()).strftime(UTC)


def _parse_utc(s):
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _age_h(utc):
    return (_now() - _parse_utc(utc)).total_seconds() / 3600.0


def _sleep(s):
    time.sleep(s)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def write_synced(path, data):
    """data on disk at path: a temp file flushed with fsync, then renamed over path. The rename is tried again a few
    times, since a sync client can hold the old file open for a moment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for k in range(5):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if k == 4:
                raise
            _sleep(1)


def _json_bytes(obj):
    return (json.dumps(obj, indent=1) + "\n").encode("ascii")


def write_json(path, obj):
    write_synced(path, _json_bytes(obj))


def read_state(name, kind):
    """One of train_state's JSON files, empty when it's absent. Anything else than a list or dict of objects stops."""
    path = STATE_DIR / name
    if not path.exists():
        return kind()
    try:
        d = json.loads(path.read_text(encoding="ascii"))
    except (ValueError, UnicodeDecodeError):
        d = None
    if not isinstance(d, kind) or not all(isinstance(v, dict) for v in (d if kind is list else d.values())):
        raise Refused("runs/j5/train_state/%s doesn't read. Restore it by hand" % name)
    return d


def _proc(argv):
    """Every aws and git process this file starts goes through here (j5_job.py's git reads aside)."""
    return subprocess.run(argv, capture_output=True, timeout=CALL_TIMEOUT_S)


def _git(*args):
    """Read-only git -> (returncode, stdout bytes)."""
    r = _proc(["git", "--no-optional-locks", "-C", str(ROOT), *args])
    return r.returncode, r.stdout


def resolve(commit):
    rc, out = _git("rev-parse", "--verify", "--quiet", "%s^{commit}" % commit)
    sha = out.decode("ascii", "replace").strip()
    return sha if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def blob(rev, path):
    """The committed bytes of path at rev, or None."""
    rc, out = _git("cat-file", "blob", "%s:%s" % (rev, path))
    return out if rc == 0 else None


def worktree(path):
    f = ROOT / path
    return f.read_bytes() if f.is_file() else None


def same_as_commit(path, rev):
    """None when the working-tree file equals its blob at rev, CRLF read as LF; else why not."""
    b, wt = blob(rev, path), worktree(path)
    if b is None:
        return "%s isn't committed at %s" % (path, rev[:12])
    if wt is None:
        return "%s is missing from the working tree" % path
    return None if R.lf_sha256(wt) == R.lf_sha256(b) else "%s in the working tree differs from %s" % (path, rev[:12])


# ------------------------------------------------------------------------------------------
# the caller and the AWS CLI
def caller_profile():
    return os.environ.get("AWS_PROFILE") or CALLER_PROFILE_DEFAULT


def env_problem():
    got = ", ".join(k for k in CREDENTIAL_ENV if os.environ.get(k))
    return "%s set in the environment; unset it, so every call uses the named profile" % got if got else None


def caller_problem(ident, allow_root):
    """None for an identity of the bucket's account that isn't root, or is root with allow_root. ident is
    `aws sts get-caller-identity`'s answer."""
    arn = ident.get("Arn") if isinstance(ident, dict) else None
    if not isinstance(arn, str) or not arn.startswith("arn:"):
        return "sts get-caller-identity returned no identity"
    if str(ident.get("Account")) != ACCOUNT:
        return "the caller's account isn't the bucket's"
    if arn.endswith(":root") and not allow_root:
        return ("the caller is the account root user: pass --allow-root, with the author's dated words for this "
                "stage in %s's caller_root cell at HEAD" % APPROVALS_PATH)
    return None


def aws_exe():
    return shutil.which("aws") or "aws"


_CALLER = {"kind": None, "allow_root": False}      # allow_root is set only by check 20 or allow_root()


def _text(b):
    return (b or b"").decode("utf-8", "replace").strip()


def check_caller():
    """Before the first AWS call: no keys in the environment, then no foreign or unapproved root caller."""
    if _CALLER["kind"]:
        return _CALLER["kind"]
    why = env_problem()
    if why:
        raise Refused("[25] %s" % why)
    try:
        r = _proc([aws_exe(), "sts", "get-caller-identity", "--region", BUCKET_REGION, "--output", "json",
                   "--profile", caller_profile()])
    except subprocess.TimeoutExpired:
        raise Refused("[25] sts get-caller-identity gave no answer in %d s" % CALL_TIMEOUT_S) from None
    if r.returncode != 0:
        raise Refused("[25] sts get-caller-identity failed: %s" % redact(_text(r.stderr))[-300:])
    try:
        ident = json.loads(_text(r.stdout))
    except ValueError:
        ident = None
    why = caller_problem(ident, _CALLER["allow_root"])
    if why:
        raise Refused("[25] %s" % why)
    _CALLER["kind"] = "root" if ident["Arn"].endswith(":root") else "iam"
    return _CALLER["kind"]


def aws(region, *args):
    """aws CLI -> parsed JSON (None when empty), or AwsError."""
    check_caller()
    what = "aws %s" % " ".join(args[:2])
    try:
        r = _proc([aws_exe(), *args, "--region", region, "--output", "json", "--profile", caller_profile()])
    except subprocess.TimeoutExpired:
        raise AwsError("%s gave no answer in %d s" % (what, CALL_TIMEOUT_S)) from None
    if r.returncode != 0:
        err = _text(r.stderr)
        m = re.search(r"An error occurred \(([^)]+)\)", err)
        raise AwsError("%s failed: %s" % (what, redact(err)[-600:]), m.group(1) if m else "")
    text = _text(r.stdout)
    try:
        return json.loads(text) if text else None
    except ValueError:
        raise AwsError("%s answered with something that isn't JSON" % what) from None


def s3(*args):
    """aws s3 ... in the bucket's region -> (returncode, stdout, redacted stderr)."""
    check_caller()
    quiet = [] if args[0] == "ls" else ["--only-show-errors"]      # `aws s3 ls` rejects the option
    try:
        r = _proc([aws_exe(), "s3", *args, "--region", BUCKET_REGION, *quiet, "--profile", caller_profile()])
    except subprocess.TimeoutExpired:
        return 255, "", "no answer in %d s" % CALL_TIMEOUT_S
    return r.returncode, (r.stdout or b"").decode("utf-8", "replace"), redact(_text(r.stderr))


def s3_uri(stage, run_id="", name=""):
    return "s3://%s/%s/%s/%s" % (BUCKET, R.S3_ROOT, stage, "%s/%s" % (run_id, name) if run_id else "")


def s3_names(stage):
    """{run id: the object names under its prefix}, from one listing of the stage. `aws s3 ls` exits 1 on an empty
    prefix."""
    rc, text, err = s3("ls", s3_uri(stage), "--recursive")
    if rc == 1 and not err:
        return {}
    if rc != 0:
        raise AwsError("could not list %s/%s/: %s" % (R.S3_ROOT, stage, err[-300:]))
    out, head = {}, "%s/%s/" % (R.S3_ROOT, stage)
    for ln in text.splitlines():
        key = ln.split()[-1] if ln.strip() else ""
        if key.startswith(head) and "/" in key[len(head):]:
            run_id, name = key[len(head):].split("/", 1)
            out.setdefault(run_id, set()).add(name)
    return out


# ------------------------------------------------------------------------------------------
# receipts, drafts, and PRESPEC.md's tables
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_ATTESTATIONS = {bytes.fromhex("83dfe30d2ef90c8e"): "pending", bytes.fromhex("0588960d73d71901"): "Bitcoin"}
OTS_UNARY = (0x02, 0x03, 0x08, 0x67, 0xf2, 0xf3)
OTS_BINARY = (0xf0, 0xf1)


def ots_problem(data, digest, confirmed=False):
    """None when data is a complete OpenTimestamps proof of digest holding a pending or Bitcoin attestation, or with
    confirmed a Bitcoin one (the screen launcher's parser, itself E1b's)."""
    if data[:31] != OTS_MAGIC:
        return "is not an OpenTimestamps file"
    if data[31:33] != b"\x01\x08":
        return "is not an OpenTimestamps version 1 proof of a SHA-256 file digest"
    if data[33:65] != digest:
        return "stamps another file digest"
    if len(data) == 65:
        return "is a bare header with no timestamp operation or attestation after it"
    pos, found = [65], []

    def byte():
        if pos[0] >= len(data):
            raise ValueError("truncated")
        pos[0] += 1
        return data[pos[0] - 1]

    def varbytes(most, least=0):
        n, shift = 0, 0
        while True:
            b = byte()
            n |= (b & 0x7f) << shift
            if not b & 0x80:
                break
            shift += 7
            if shift > 63:
                raise ValueError("bad length")
        if not least <= n <= most or pos[0] + n > len(data):
            raise ValueError("bad length %d" % n)
        pos[0] += n

    def branch(tag, depth):
        if tag == 0x00:
            if pos[0] + 8 > len(data):
                raise ValueError("truncated attestation")
            found.append(data[pos[0]:pos[0] + 8])
            pos[0] += 8
            varbytes(8192)
        elif tag in OTS_BINARY:
            varbytes(4096, 1)
            timestamp(depth - 1)
        elif tag in OTS_UNARY:
            timestamp(depth - 1)
        else:
            raise ValueError("unknown operation 0x%02x at byte %d" % (tag, pos[0] - 1))

    def timestamp(depth):
        if depth <= 0:
            raise ValueError("nested too deeply")
        tag = byte()
        while tag == 0xff:
            branch(byte(), depth)
            tag = byte()
        branch(tag, depth)

    try:
        timestamp(256)
        whole = pos[0] == len(data)
    except ValueError:
        whole = False
    if not whole:
        return "is not a well-formed OpenTimestamps proof"
    kinds = {OTS_ATTESTATIONS[t] for t in found if t in OTS_ATTESTATIONS}
    if confirmed and "Bitcoin" not in kinds:
        return "holds no Bitcoin attestation"
    return None if kinds else "holds no pending or Bitcoin attestation"


def receipt_problem(path, sha256):
    """None when the receipt committed at HEAD stamps this SHA-256."""
    data = blob("HEAD", path)
    if data is None:
        return "the timestamp receipt %s isn't committed at HEAD" % path
    why = ots_problem(data, bytes.fromhex(sha256))
    return None if why is None else "the timestamp receipt %s %s" % (path, why)


_DRAFT = (re.compile(r"(?m)^[\s#>*_-]*DRAFT\b"), re.compile(r"(?m)^#.*\bDRAFT\b"), re.compile(r"\bNot frozen\b"),
          re.compile(r"(?m)^\|.*\|\s*filled at freeze\s*\|"))


def draft_problem(text, name):
    """None unless the text marks itself a draft: a line that starts with DRAFT, a heading that holds it, the words
    "Not frozen", or a table cell that still says "filled at freeze". DRAFT inside a sentence doesn't count."""
    for pat in _DRAFT:
        m = pat.search(text)
        if m:
            return "%s is still a draft (line %d)" % (name, text.count("\n", 0, m.end()) + 1)
    return None


def bound_line(data, name):
    """The SHA-256 a .sha256 file gives for name, or None. The format: '#' comment lines, then one line
    '<sha256>  <name>  <UTC time>'."""
    lines = [ln for ln in data.decode("ascii", "replace").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    parts = lines[0].split() if len(lines) == 1 else []
    ok = len(parts) >= 2 and parts[1] == name and re.fullmatch(r"[0-9a-f]{64}", parts[0])
    return parts[0] if ok else None


def section(text, number):
    """The text of heading `## 7.` (number "7") or `### 2.10 ` (number "2.10") up to the next heading, or None."""
    head = r"^## %s\. " if "." not in number else r"^### %s "
    m = re.search(r"(?ms)" + head % re.escape(number) + r".*?(?=^##|\Z)", text)
    return m.group(0) if m else None


def table(text):
    """The rows of the first markdown table in text, as {lowercase header: cell}."""
    rows = []
    for ln in text.split("\n"):
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif rows:
            break
    if len(rows) < 3:
        return []
    head = [h.lower() for h in rows[0]]
    return [dict(zip(head, r)) for r in rows[2:]]


def code_table(text):
    """PRESPEC.md 2.10: {file name under this folder: its cell}."""
    return {r.get("file", "").strip("`"): r.get("lf sha-256", "").strip("`")
            for r in table(section(text, "2.10") or "")}


# ------------------------------------------------------------------------------------------
# checks 1 to 24 and 29: git and local files. Each takes the context and returns its reasons. c holds what they share:
#   stage sha pinned k (max instances) holding allow_root tmp    from the command line and main()
#   recs entries hours                                           train_state's files
#   pins leaves pins_sha256 text prespec_sha256 selection n rows todo appr baked note    filled by the checks
def c_commit(c):
    out = []
    if _git("merge-base", "--is-ancestor", c.sha, "HEAD")[0] != 0:
        out.append("--commit isn't HEAD or an ancestor of it")
    rc, listed = _git("ls-tree", "-r", "--name-only", c.sha, LANE + "/")
    c.committed = [p for p in listed.decode("utf-8", "replace").split("\n") if rc == 0 and p.endswith(".py")]
    here = [p.relative_to(ROOT).as_posix() for p in (ROOT / LANE).rglob("*.py") if "__pycache__" not in p.parts]
    return out + [w for p in sorted(set(c.committed) | set(here) | {REGISTRY}) if (w := same_as_commit(p, c.sha))]


def c_frozen(c):
    data, bind = blob("HEAD", PRESPEC_PATH), blob("HEAD", PRESPEC_SHA_PATH)
    if data is None:
        return ["%s isn't committed at HEAD: this stage launches only from a frozen plan" % PRESPEC_PATH]
    c.text, c.prespec_sha256 = data.decode("utf-8", "replace"), R.lf_sha256(data)
    out = [draft_problem(c.text, "PRESPEC.md at HEAD")]
    want = bound_line(bind, "PRESPEC.md") if bind is not None else None
    if bind is None:
        out.append("%s isn't committed at HEAD" % PRESPEC_SHA_PATH)
    elif want is None:
        out.append("PRESPEC.sha256 holds no single '<sha256>  PRESPEC.md' line")
    elif want != c.prespec_sha256:
        out.append("PRESPEC.md at HEAD has LF SHA-256 %s..., and PRESPEC.sha256 binds %s..."
                   % (c.prespec_sha256[:12], want[:12]))
    out.append(receipt_problem(PRESPEC_PATH + ".ots", c.prespec_sha256))
    at = blob(c.sha, PRESPEC_PATH)
    if at is None or R.lf_sha256(at) != c.prespec_sha256:
        out.append("PRESPEC.md at --commit isn't the one at HEAD")
    return [w for w in out + [same_as_commit(p, "HEAD") for p in (PRESPEC_PATH, PRESPEC_SHA_PATH)] if w]


def c_bound(c):
    if c.text is None:
        return []
    rows, out = code_table(c.text), []
    if not rows:
        return ["PRESPEC.md 2.10 holds no table of files and hashes"]
    names = {p[len(LANE) + 1:] for p in c.committed}
    out += ["PRESPEC.md 2.10 has no row for %s" % n for n in sorted((names | set(MUST_BIND)) - set(rows))]
    for name, want in sorted(rows.items()):
        b = blob(c.sha, "%s/%s" % (LANE, name))
        if not re.fullmatch(r"[0-9a-f]{64}", want):
            out.append("PRESPEC.md 2.10 gives no SHA-256 for %s" % name)
        elif b is None:
            out.append("%s isn't committed at --commit" % name)
        elif R.lf_sha256(b) != want:
            out.append("%s at --commit has LF SHA-256 %s..., not 2.10's %s..." % (name, R.lf_sha256(b)[:12],
                                                                                  want[:12]))
    return out


def read_json_blob(rev, path):
    """A committed JSON object, or None."""
    try:
        d = json.loads((blob(rev, path) or b"").decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        return None
    return d if isinstance(d, dict) else None


def pin_leaves(pins):
    """{"cell.key": value} of the cells that pin a file. launch_gate isn't one of them."""
    return {"%s.%s" % (cell, k): v for cell in PIN_FORMS if isinstance(pins.get(cell), dict)
            for k, v in pins[cell].items()}


def pin(c, name):
    """A filled cell of pins.json, or None."""
    v = (c.leaves or {}).get(name)
    cell, key = name.split(".", 1)
    return v if isinstance(v, str) and re.fullmatch(PIN_FORMS[cell][key], v) else None


def two_batches(c):
    """True when pins.json says that the selection joins two screen batches: its second_batch cell holds something.
    Then the cell has to be filled whole. For the first batch's selection alone it stays empty."""
    return any((c.leaves or {}).get("second_batch." + k) not in ("", None) for k in PIN_FORMS["second_batch"])


def c_pins(c):
    why = same_as_commit(PINS_PATH, "HEAD")
    if why:
        return [why]
    pins = read_json_blob("HEAD", PINS_PATH)
    if pins is None or pins.get("schema") != PINS_SCHEMA:
        return ["pins.json at HEAD isn't a %s object" % PINS_SCHEMA]
    want = {"%s.%s" % (cell, k) for cell, keys in PIN_FORMS.items() for k in keys}
    if set(pin_leaves(pins)) != want or set(pins) != set(PIN_FORMS) | {"schema", "launch_gate"}:
        return ["pins.json at HEAD doesn't have the cells it should"]
    c.pins, c.leaves, c.pins_sha256 = pins, pin_leaves(pins), R.lf_sha256(blob("HEAD", PINS_PATH))
    need = PIN_NEEDS[c.stage] + (("second_batch",) if two_batches(c) else ())
    out = ["pins.json: %s isn't filled" % k for k in sorted(want) if k.split(".")[0] in need and pin(c, k) is None]
    for commit in sorted({r["git_commit"] for r in c.recs}):
        if blob(commit, PINS_PATH) is None:
            continue
        old = read_json_blob(commit, PINS_PATH)
        if old is None:
            out.append("pins.json at an earlier launch's commit %s doesn't read" % commit[:12])
            continue
        out += ["pins.json: %s was filled at an earlier launch's commit %s and has another value now"
                % (k, commit[:12]) for k, v in sorted(pin_leaves(old).items())
                if v not in ("", None) and v != c.leaves.get(k) and not k.startswith("trial_report.")]
    pools = {pin(c, "pool.sha256"), pin(c, "second_batch.pool_sha256")} - {None}
    out += ["pins.json: no pool it pins is the one that %s launched with" % r["run_id"] for r in c.recs
            if r["pool_sha256"] not in pools]
    return out + ["pins.json: %s isn't the value that %s launched with" % (k, r["run_id"]) for r in c.recs
                  for f, k in RECORD_PINS.items() if r[f] is not None and r[f] != c.leaves.get(k)]


def pool_problems(c, what, path, want, baked_from):
    if not path or not want:
        return ["%s can't be checked: its pin isn't filled" % what]
    out = [] if path == baked_from else ["%s's pinned path isn't %s, the one the job is baked from"
                                         % (what, baked_from)]
    data = blob(c.sha, path)
    if data is None:
        out.append("%s %s isn't committed at --commit" % (what, path))
    elif _sha(data) != want:
        out.append("%s at --commit has SHA-256 %s..., not the pinned %s..." % (what, _sha(data)[:12], want[:12]))
    return out + [w for w in [receipt_problem(path + ".ots", want)] if w]


def c_pool(c):
    """Each screen batch has a pool file of its own."""
    out = pool_problems(c, "the pool", pin(c, "pool.path"), pin(c, "pool.sha256"), J.POOL_PATH)
    if two_batches(c):
        out += pool_problems(c, "the second batch's pool", pin(c, "second_batch.pool_path"),
                             pin(c, "second_batch.pool_sha256"), J.POOL_B2_PATH)
    return out


def c_selection(c):
    """The selection record. One that joins two screen batches is read beside the first batch's own."""
    path, want, pool = pin(c, "selection.path"), pin(c, "selection.sha256"), pin(c, "pool.sha256")
    if not path or not want or not pool:
        return ["the selection can't be checked: its pin or the pool's isn't filled"]
    files, second = [(path, want)], None
    if two_batches(c):
        path1, want1, pool2 = (pin(c, "second_batch." + k) for k in ("first_selection_path", "first_selection_sha256",
                                                                     "pool_sha256"))
        if not path1 or not want1 or not pool2:
            return ["the selection can't be checked: the second_batch cell of pins.json isn't filled whole"]
        files.append((path1, want1))
        second = {"pool_sha256": pool2, "first": blob("HEAD", path1), "first_sha256": want1}
        if second["first"] is None:
            return ["the first batch's own record %s isn't committed at HEAD" % path1]
    data = blob("HEAD", path)
    if data is None:
        return ["the selection %s isn't committed at HEAD" % path]
    out = [w for p, h in files for w in (receipt_problem(p + ".ots", h), same_as_commit(p, "HEAD")) if w]
    try:
        c.selection = R.read_selection(data, want, pool, second)
        c.n = len(c.selection["primaries"])
        if c.stage == "trial":
            c.rows = R.trial_rows(c.selection)
    except R.BadRuns as e:
        out.append("the selection: %s" % e)
    return out


def c_layout_fits(c):
    """The pinned layout is J5's own run list for the selection's number of tasks. No pin can change after a launch,
    so the trial checks it too. There, an empty pin is still fine."""
    if c.selection is None:
        return []
    want, got = LAYOUT_SHA256.get(c.n), (c.leaves or {}).get("layout.sha256")
    if want is None:
        return ["the selection has %d tasks, and J5's run lists held here are for %s" % (
            c.n, ", ".join(map(str, sorted(LAYOUT_SHA256))))]
    return [] if got in (want, "", None) else [
        "pins.json: the layout isn't J5's list for the selection's %d tasks, which has SHA-256 %s. Pin that one "
        "before the trial, since no pin can change after a launch" % (c.n, want)]


def pinned_file(c, name, want=None):
    """(the bytes of a file in the pinned folder, None) or (None, why)."""
    f = c.pinned / name
    data = f.read_bytes() if f.is_file() else None
    if data is None:
        return None, "pinned/%s isn't there" % name
    if b"\r" in data and not name.endswith(".ots"):
        return None, "pinned/%s has a CR in it" % name
    if want and _sha(data) != want:
        return None, "pinned/%s has SHA-256 %s..., not the pinned %s..." % (name, _sha(data)[:12], want[:12])
    return data, None


def pinned_and_stamped(c, name, key, confirmed=False):
    """A pinned file and its receipt beside it -> (bytes or None, reasons)."""
    want = pin(c, key)
    if not want:
        return None, ["pinned/%s can't be checked: %s isn't filled" % (name, key)]
    data, why = pinned_file(c, name, want)
    ots, no_ots = pinned_file(c, name + ".ots")
    bad = ots_problem(ots, bytes.fromhex(want), confirmed) if ots is not None else None
    return data, [w for w in (why, no_ots, "the receipt pinned/%s.ots %s" % (name, bad) if bad else None) if w]


def c_plan(c):
    data, out = pinned_and_stamped(c, "PRESPEC.md", "j5_plan.sha256")
    why = draft_problem(data.decode("utf-8", "replace"), "J5's plan, pinned/PRESPEC.md,") if data else None
    return out + ([why] if why else [])


def c_same_plan(c):
    """Main and its relaunches launch from one plan and one launcher, whose bytes hold the user data and the timers.
    A change after the first launch needs a dated line in DEVIATIONS.md at HEAD that names the file and its new LF
    SHA-256."""
    now = {p: R.lf_sha256(b) if (b := blob(c.sha, p)) is not None else None for p in ONE_PLAN}
    lines = [ln for ln in (blob("HEAD", DEVIATIONS_PATH) or b"").decode("ascii", "replace").splitlines()
             if dates_in(ln)]
    moved = {}
    for r in of_stage(c.recs, "main") + of_stage(c.recs, "relaunch"):
        for p in ONE_PLAN:
            b = blob(r["git_commit"], p)
            if b is None or R.lf_sha256(b) != now[p] or p == PRESPEC_PATH and r["prespec_sha256"] != now[p]:
                moved.setdefault(p, r["run_id"])
    return ["%s isn't the one that %s launched with, and no dated line in DEVIATIONS.md at HEAD names it with its "
            "new SHA-256" % (p, run_id) for p, run_id in sorted(moved.items())
            if not any(Path(p).name in ln and now[p] is not None and now[p] in ln for ln in lines)]


_NOT_YET, dates_in, words_problem = R.NOT_YET, R.dates_in, R.words_problem      # the exporter needs them too


def fact_problem(cell, name=None):
    """None when a launch-gate cell records its fact: met is "yes", a real date, and what shows it. The threshold's
    may say "doesn't apply" instead, with the same date and evidence."""
    if not isinstance(cell, dict) or set(cell) != {"met", "date", "evidence"}:
        return "has no met, date and evidence"
    if cell["met"] != "yes" and not (name == MAY_NOT_APPLY and cell["met"] == "doesn't apply"):
        return "isn't marked met"
    if not isinstance(cell["date"], str) or dates_in(cell["date"]) != [cell["date"]]:
        return "has no YYYY-MM-DD date"
    if not isinstance(cell["evidence"], str) or not cell["evidence"].strip():
        return "names no evidence"
    m = _NOT_YET.search(cell["evidence"])
    return "has evidence that says %r" % m.group(0) if m else None


def gate_problems(c, keys):
    gate = (c.pins or {}).get("launch_gate")
    if not isinstance(gate, dict) or set(gate) != set(FACTS):
        return ["the launch gate can't be read from pins.json"]
    return ["the launch gate's %s %s. The fact: %s" % (k, w, FACTS[k]) for k in keys
            if (w := fact_problem(gate[k], k))]


def c_gate(c):
    if c.stage == "trial":
        c.note.append("baseline_learns: not known yet; the trial measures it")
    return gate_problems(c, tuple(FACTS)[:4])


def c_baseline(c):
    return gate_problems(c, ("baseline_learns",))


def c_layout(c):
    want = pin(c, "layout.sha256")
    data, why = pinned_file(c, "layout.jsonl", want) if want else (None, "its pin isn't filled")
    if why or c.selection is None:
        return ["the layout can't be read: %s" % (why or "there's no selection to read it for")]
    try:
        c.rows = R.main_rows(c.selection, R.read_layout(data, want, c.n))
    except R.BadRuns as e:
        return ["the layout: %s" % e]
    return []


def c_predictions(c):
    data, out = pinned_and_stamped(c, "predictions.json", "predictions.sha256")
    line, why = pinned_file(c, "predictions.sha256")
    if why:
        out.append(why)
    elif bound_line(line, "predictions.json") != (c.leaves or {}).get("predictions.sha256"):
        out.append("pinned/predictions.sha256 doesn't name the pinned hash of predictions.json")
    return out + (predictions_problems(c, data) if data else [])


def predictions_problems(c, data):
    """The predictions are for this selection's tasks in its order, and were made from the stage 3 export that's here,
    which carries this folder's pools and selection. No prediction is looked at, and names and hashes are all that's
    said."""
    try:
        d = json.loads(data.decode("utf-8"))
        schema, tasks, made_from = d["schema"], d["tasks"], {"rows.jsonl": d["source"],
                                                             "provenance.json": d["provenance"]}
        order = {t: v["order"] for t, v in tasks.items()}
    except (ValueError, KeyError, TypeError, AttributeError):
        return ["pinned/predictions.json doesn't have the form of a j5.predictions/1 file"]
    out = [] if schema == "j5.predictions/1" else ["pinned/predictions.json isn't a j5.predictions/1 file"]
    if c.selection is not None:
        want = {t: i for i, t in enumerate(c.selection["primaries"])}
        if set(order) != set(want):
            odd = sorted(set(order) ^ set(want))
            out.append("pinned/predictions.json isn't on the selection's %d tasks: %d differ, such as %s" % (
                len(want), len(odd), odd[0] if R.TASK_NAME.fullmatch(odd[0]) else "one with an odd name"))
        elif any(type(order[t]) is not int or order[t] != i for t, i in want.items()):
            out.append("pinned/predictions.json has the selection's tasks in another order")
    export = RUNS_DIR / "sample" / "export"
    try:
        lines = (export / "MANIFEST.sha256").read_bytes().decode("ascii").splitlines()
        listed = read_manifest("\n".join(ln for ln in lines if not ln.startswith("#")).encode("ascii")) or {}
        prov = (export / "provenance.json").read_bytes()
    except (OSError, UnicodeDecodeError):
        return out + ["runs/j5/sample/export/ doesn't have the manifest and the provenance that the predictions were "
                      "made from"]
    out += ["pinned/predictions.json wasn't made from the %s that runs/j5/sample/export/MANIFEST.sha256 lists" % n
            for n, h in made_from.items() if n not in listed or listed[n] != h]
    if listed.get("provenance.json") != _sha(prov):
        return out + ["runs/j5/sample/export/provenance.json isn't the one its manifest lists"]
    try:
        p = json.loads(prov.decode("utf-8"))
        got = {k: p[k] for k in SAMPLE_PINS}
    except (ValueError, KeyError, TypeError):
        return out + ["runs/j5/sample/export/provenance.json doesn't read"]
    return out + ["the samples' %s isn't the one pins.json has" % k for k, v in got.items()
                  if v != pin(c, SAMPLE_PINS[k])]


def c_gen3(c):
    return pinned_and_stamped(c, "GEN_PREDICTIONS_3.md", "gen_predictions_3.sha256", confirmed=True)[1]


def c_c28(c):
    path, want = pin(c, "c28.path"), pin(c, "c28.sha256")
    if not path or not want:
        return ["C28's plan can't be checked: its pin isn't filled"]
    data = blob("HEAD", path)
    if data is None:
        return ["C28's plan %s isn't committed at HEAD" % path]
    out = [draft_problem(data.decode("utf-8", "replace"), "C28's plan"), receipt_problem(path + ".ots", want)]
    if "DRAFT" in path.upper():
        out.append("C28's plan is pinned at a draft's path, %s" % path)
    if R.lf_sha256(data) != want:
        out.append("C28's plan at HEAD has LF SHA-256 %s..., not the pinned %s..." % (R.lf_sha256(data)[:12],
                                                                                     want[:12]))
    return [w for w in out if w]


def report_problems(report, rows, records):
    """Why the trial's report doesn't open the 160, worked out here from its fields and not from its own verdict. J5's
    plan: "The 160 may go ahead, once the author gives their own yes (item 10), if all 4 finish, each run's own time
    and the instance's time per run are at most 1.509 hours, the export passes and both twins keep the gate." The yes
    is check 19's. No option overrides any of the rest, and a twin whose gate isn't known stops the 160 too. The
    author's decision can stand in for one part alone, a run's own time (over_limit_alone, c_trial_report)."""
    def hours_ok(v):
        return type(v) in (int, float) and 0 <= v <= HIGH_RUN_H

    try:
        runs, inst, export, twins = (report[k] for k in ("runs", "instance", "export", "twins"))
        out = []
        if report["schema"] != "j5.trial_report/1" or [r["run_id"] for r in runs] != [r["run_id"] for r in rows]:
            out.append("the trial's report isn't on the trial's four runs")
        if {r["git_commit"] for r in records} != {report["git_commit"]}:
            out.append("the trial's report names another commit than the trial's launch records")
        for r in runs:
            if r["finished"] is not True or type(r["rc"]) is not int or r["rc"] != 0:
                out.append("the trial's %s didn't finish" % r["run_id"])
            if not hours_ok(r["own_hours"]):
                out.append("the trial's %s has no run time within %s hours" % (r["run_id"], HIGH_RUN_H))
        if inst["final"] is not True or inst["source"] not in ("end", "bound"):
            out.append("the trial instance's hours aren't final, or have no known source")
        if not hours_ok(inst["hours_per_run"]) or not hours_ok((inst["hours"] or 99) / len(rows)):
            out.append("the trial instance didn't stay within %s hours a run" % HIGH_RUN_H)
        if export["loads"] is not True:
            out.append("the trial's export doesn't load")
        if report["go"] is not True:
            out.append("the trial's report says no go")
        if [t["run_id"] for t in twins] != [r["run_id"] for r in rows if r["condition"] == "judgegate"]:
            out.append("the trial's report isn't on the trial's two twins")
        return out + ["the trial's twin %s isn't shown to keep the gate" % t["run_id"] for t in twins
                      if t["keeps_gate"] is not True]
    except (KeyError, TypeError, AttributeError):
        return ["the trial's report doesn't have the form it should"]


def over_limit_alone(report, rows, records):
    """The trial's runs whose own time is over the limit, when that's all that's wrong with the report, and [] for any
    other report. A run's timer ends it at PER_RUN_MIN, so a longer time isn't one of these. The report has to say no
    go for these runs and for nothing else, in trial_report.py's own words."""
    try:
        over = [r["run_id"] for r in report["runs"]
                if is_number(r["own_hours"]) and HIGH_RUN_H < r["own_hours"] <= PER_RUN_MIN / 60]
        why = ["%s took over %s hours" % (run_id, HIGH_RUN_H) for run_id in over]
        no_go = report["go"] is False and report["why_not"] == why
        rest = dict(report, go=True, runs=[dict(r, own_hours=HIGH_RUN_H) if r["run_id"] in over else r
                                           for r in report["runs"]])
    except (KeyError, TypeError):
        return []
    return over if over and no_go and not report_problems(rest, rows, records) else []


def trial_decision(appr):
    """approvals.json's trial_decision cell without its note, or None when the cell isn't in its form. Each value is
    "" until the author has decided."""
    cell = appr.get("trial_decision") if isinstance(appr, dict) else None
    if not isinstance(cell, dict) or set(cell) != {"report_sha256", "question", "words", "note"}:
        return None
    return {k: cell[k] for k in ("report_sha256", "question", "words")}


def decision_problem(said, report_sha256):
    """None when the trial_decision cell holds the author's decision on this very report."""
    if said["report_sha256"] != report_sha256:
        return "doesn't name this report's SHA-256"
    if not isinstance(said["question"], str) or not said["question"].strip():
        return "has no question"
    why = words_problem(said["words"])
    return "has a words cell that %s" % why if why else None


def c_trial_report(c):
    """The report passes the rule, or it's over the time limit alone and the author has decided on it."""
    want, path = pin(c, "trial_report.sha256"), RUNS_DIR / "trial" / "trial_report.json"
    data = path.read_bytes() if path.is_file() else None
    if data is None:
        return ["the 160 wait for the trial's report, and runs/j5/trial/trial_report.json isn't there"]
    if want != R.lf_sha256(data):
        return ["runs/j5/trial/trial_report.json isn't the one pins.json names"]
    if c.selection is None:
        return ["the trial's report can't be checked without the selection"]
    try:
        report = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return ["the trial's report isn't JSON"]
    this = report, R.trial_rows(c.selection), of_stage(c.recs, "trial")
    out, over, said = report_problems(*this), over_limit_alone(*this), trial_decision(c.appr)
    if c.appr is not None and said is None:
        return out + ["approvals.json has no trial_decision cell with report_sha256, question, words and note"]
    filled = any(v != "" for v in (said or {}).values())
    if not over:
        return out or (["approvals.json's trial_decision cell is filled, and the trial's report passes by itself, so "
                        "there was nothing to decide"] if filled else [])
    long = "the trial went over its limit: %s took over %s hours. " % (", ".join(over), HIGH_RUN_H)
    if not filled:
        return [long + "Main and the relaunches wait for the author's decision, in approvals.json's trial_decision "
                "cell"]
    why = decision_problem(said, want)
    if why:
        return [long + "approvals.json's trial_decision cell %s" % why]
    c.note.append(long + "The author's decision: %s" % said["words"])
    return []


def c_same_job(c):
    trial = of_stage(c.recs, "trial")
    if len(trial) != R.RUNS_PER_INSTANCE["trial"]:
        return ["the trial has %d launch records, not %d" % (len(trial), R.RUNS_PER_INSTANCE["trial"])]
    out = ["the job's %s isn't the trial's" % k for k in SAME_JOB
           if len({r[k] for r in trial} | {prov[k] for _, prov in c.baked.values()}) != 1]
    pool_of = c.selection["pool_of"] if c.selection else {}             # check 17 holds each new bake to it
    return out + ["%s ran with another pool than its task's" % r["run_id"] for r in c.recs
                  if pool_of and r["pool_sha256"] != pool_of.get(r["task"])]


def c_job(c):
    """E1b's registered files and the diff check, then a bake of every run this call would launch. Each run ships the
    pool that holds its task."""
    paths = {pin(c, "second_batch.pool_sha256"): J.POOL_B2_PATH, pin(c, "pool.sha256"): J.POOL_PATH}
    try:
        out = ["the job isn't E1b's plus the J5 blocks: %s" % w for w in J.check()]
        for row in (r for b in c.todo or [] for r in b):
            pool = c.selection["pool_of"][row["task"]]
            job, prov = J.bake(row, c.sha, c.tmp, pool, paths[pool])
            want = {"run_id": row["run_id"], "stage": c.stage, "git_commit": c.sha, "package_commit": J.E1B_COMMIT,
                    "e1b_template_sha256": J.E1B_TEMPLATE_SHA256, "lock_sha256": J.E1B_LOCK_SHA256,
                    "gate_sha256": J.E1B_GATE_SHA256, "pool_sha256": pool,
                    "job_sha256": _sha(Path(job).read_bytes())}
            out += ["%s: the bake's %s isn't what it should be" % (row["run_id"], k) for k, v in want.items()
                    if prov[k] != v]
            if _sha((Path(job).parent / "job.py.lock").read_bytes()) != J.E1B_LOCK_SHA256:
                out.append("%s: the baked lock isn't E1b's" % row["run_id"])
            c.baked[row["run_id"]] = (Path(job), prov)
        return out
    except (J.BadJob, R.BadRuns) as e:
        return ["the bake: %s" % e]


def c_e1b_launcher(c):
    """The instance settings come from E1b's launcher, so it must be the file at E1b's commit."""
    b = blob(J.E1B_COMMIT, E1B_LAUNCHER)
    if b is None or blob(c.sha, E1B_LAUNCHER) != b:
        return ["%s at --commit isn't the file at E1b's commit" % E1B_LAUNCHER]
    return [w for w in [same_as_commit(E1B_LAUNCHER, c.sha)] if w]


# ------------------------------------------------------------------------------------------
# the author's yes
def yeses_problem(words):
    """words_problem for a cell that may rest on more than one yes: one text, or a list of them, and each has to
    pass."""
    if not isinstance(words, list) or not words:
        return words_problem(words)
    return next((w for w in map(words_problem, words) if w), None)


def names_number(text, value):
    """True when text holds value as a number, such as 160, 929.17 or 1,042. Dates don't count."""
    rest = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text if isinstance(text, str) else "")
    return any(abs(float(x.replace(",", "")) - value) < CENT for x in re.findall(r"\d[\d,]*(?:\.\d+)?", rest))


def is_number(v):
    return type(v) in (int, float) and v == v


def worst_h(n_runs):
    """The most hours an instance can run: every run at its timer, the shutdown timer's pad and the boot."""
    return (n_runs * PER_RUN_MIN + BACKSTOP_PAD_MIN + BOOT_SLACK_MIN) / 60.0


def main_floor_usd(n_tasks):
    """The least ceiling that covers main's worst case, rounded up to the cent."""
    return math.ceil(round(n_tasks * worst_h(8) * ALL_IN_USD_H * 100, 6)) / 100


def cell_problems(appr, stage, n_tasks):
    """The stage's cell of approvals.json: the runs, the ceiling, the question the author was asked, and their words.
    n_tasks sets the runs and the least ceiling that main's cell needs."""
    cell = appr.get(stage)
    if not isinstance(cell, dict) or set(cell) != {"runs", "usd", "question", "words", "note"}:
        return ["approvals.json has no %s cell with runs, usd, question, words and note" % stage]
    runs, usd, out = cell["runs"], cell["usd"], []
    why = words_problem(cell["words"])
    if why:
        out.append("the author hasn't said yes to the %s runs: the words cell %s" % (stage, why))
    if type(runs) is not int or not is_number(usd):
        return out + ["the %s cell has no number of runs or no ceiling in USD" % stage]
    want, floor = {"trial": (4, TRIAL_USD), "main": (8 * n_tasks, main_floor_usd(n_tasks)),
                   "relaunch": (min(max(runs, 1), R.MAX_RELAUNCHES), RELAUNCH_USD * runs)}[stage]
    if runs != want:
        out.append("the %s cell covers %d runs, not %d" % (stage, runs, want))
    if usd < floor - CENT or stage == "trial" and usd != floor:
        out.append("the %s cell's ceiling is USD %.2f, not %sUSD %.2f" % (stage, usd, "at least " *
                                                                          (stage != "trial"), floor))
    for value in (usd,) if stage == "trial" else (runs, usd):
        if not names_number(cell["question"], value):
            out.append("the question in the %s cell doesn't name %s" % (stage, ("%.2f" % value).replace(".00", "")))
    return out


def c_approval(c):
    why = same_as_commit(APPROVALS_PATH, "HEAD")
    if why:
        return [why]
    c.appr = read_json_blob("HEAD", APPROVALS_PATH)
    if c.appr is None:
        return ["approvals.json at HEAD isn't a JSON object"]
    return cell_problems(c.appr, c.stage, c.n or R.MAX_TASKS)


def root_problem(appr, stage):
    """None when the caller_root cell holds the author's dated, quoted yes and covers this stage."""
    cell = appr.get("caller_root") if isinstance(appr, dict) else None
    covers = cell.get("covers") if isinstance(cell, dict) else None
    if not isinstance(covers, list) or stage not in covers:
        return "approvals.json's caller_root cell doesn't cover %s" % stage
    why = yeses_problem(cell.get("words"))
    return None if why is None else "approvals.json's caller_root cell: the approval %s" % why


def c_files_and_root(c):
    if c.appr is None:
        return []
    out, files = [], c.appr.get("model_files")
    if not isinstance(files, list) or len(files) != len(MODEL_FILES) or not all(
            isinstance(f, dict) and set(f) == set(MODEL_FILES[0]) for f in files):
        out.append("approvals.json's model_files isn't the list of the three models")
    else:
        for want, got in zip(MODEL_FILES, files):
            for k, v in want.items():
                if v is None and not (type(got[k]) is int and got[k] > 0):
                    out.append("approvals.json's model_files: %s has no %s yet" % (want["repo"], k))
                elif v is not None and got[k] != v:
                    out.append("approvals.json's model_files: %s has another %s" % (want["repo"], k))
    why = yeses_problem(c.appr.get("model_files_words"))
    if why:
        out.append("approvals.json's model_files_words: the approval %s" % why)
    if c.allow_root:
        why = root_problem(c.appr, c.stage)
        _CALLER["allow_root"] = why is None
        out += ["--allow-root: %s" % why] if why else []
    return out


def c_short(c):
    """J5's plan: with fewer than 20 eligible tasks a second batch is written and screened first, unless the author
    declines it. So the first batch's record alone, when it's short, counts only with the author's words declining the
    second batch, and only for a number of tasks that the cell's covers lists. A record that joins both batches needs
    no such words, since the plan then runs J5 with the number it has."""
    if c.selection is not None and two_batches(c) and c.n < R.MAX_TASKS:
        c.note.append("%d tasks: the first batch was short, and the selection joins both batches" % c.n)
    if c.selection is None or not c.selection["second_batch_needed"]:
        return []
    short = "fewer than 20 eligible (%d): J5's plan needs the second batch first. To go on without it, " % c.n
    cell = (c.appr or {}).get("second_batch_declined")
    covers = cell.get("covers") if isinstance(cell, dict) and set(cell) == {"covers", "words"} else None
    if not isinstance(covers, list) or not all(type(n) is int for n in covers):
        return [short + "approvals.json's second_batch_declined needs covers and words"]
    if c.n not in covers:
        return [short + "approvals.json's second_batch_declined has to cover %d, and it covers %s" % (
            c.n, ", ".join(map(str, covers)) or "nothing")]
    why = words_problem(cell["words"])
    if why:
        return [short + "approvals.json's second_batch_declined needs the author's dated words, and it %s" % why]
    c.note.append("%d tasks: the author declined the second batch" % c.n)
    return []


def c_osf(c):
    """The author registers J5's plan on OSF before the 160. The link and the time are copied from the joint README.
    This is offline, so it doesn't show that the registration is still there."""
    cell = (read_json_blob(c.sha, APPROVALS_PATH) or {}).get("osf")
    if not isinstance(cell, dict) or set(cell) != {"link", "submitted"}:
        return ["approvals.json at --commit has no osf cell with link and submitted"]
    out = ["approvals.json's osf cell at --commit: %s is empty" % k for k, v in cell.items() if not v]
    out += ["approvals.json's osf cell at --commit: %s isn't in the registration's form" % k for k, v in cell.items()
            if v and not (isinstance(v, str) and re.fullmatch(OSF_FORM[k], v))]
    if not out and not dates_in(cell["submitted"][:10]):
        out.append("approvals.json's osf cell at --commit: submitted holds no real date")
    return out


# ------------------------------------------------------------------------------------------
# cost, the state files, and what's next
def of_stage(recs, stage):
    return [r for r in recs if r["stage"] == stage]


def is_final(hours, iid):
    e = hours.get(iid)
    return isinstance(e, dict) and e.get("final") is True and is_number(e.get("hours"))


def past_worst(recs, hours):
    """{instance id: (its stage, the hours since its launch, its worst hours)} for each launched instance that has no
    final hours and is past its worst ones. Its timers failed, or nobody has run --status since it ended."""
    out = {}
    for iid in dict.fromkeys(r["instance_id"] for r in recs):
        mine = [r for r in recs if r["instance_id"] == iid]
        sent, worst = mine[0]["submitted_utc"], worst_h(len(mine))
        if not is_final(hours, iid) and _parse_utc(sent) is not None and (up := _age_h(sent)) > worst:
            out[iid] = mine[0]["stage"], up, worst
    return out


def committed_h(recs, stages, hours):
    """Hours counted against a ceiling: an ended instance's measured hours, any other instance's worst hours. One
    that's past its worst hours counts the hours since its launch, and one more for the time it takes to end it."""
    mine, per = [r for r in recs if r["stage"] in stages], {}
    for r in mine:
        per[r["instance_id"]] = per.get(r["instance_id"], 0) + 1
    late = past_worst(mine, hours)
    return sum(hours[i]["hours"] if is_final(hours, i) else late[i][1] + 1.0 if i in late else worst_h(n)
               for i, n in per.items())


def c_cost(c):
    cell = (c.appr or {}).get(c.stage)
    usd = cell.get("usd") if isinstance(cell, dict) else None
    ask = sum(worst_h(len(b)) for b in c.todo or []) * ALL_IN_USD_H
    if not is_number(usd):
        return ["there's no approved ceiling to hold USD %.2f against" % ask]
    # Main and its relaunches are one budget: both count against the ceiling of whichever launches, even when the two
    # cells name different figures. So together they never cost more than the figure this call runs under.
    stages = ("trial",) if c.stage == "trial" else ("main", "relaunch")
    had = committed_h(c.recs, stages, c.hours) * ALL_IN_USD_H
    c.note.append("cost: at most USD %.2f for this call, USD %.2f already committed, USD %.2f approved"
                  % (ask, had, usd))
    if had + ask > usd + CENT:
        return ["USD %.2f committed plus USD %.2f for this call is over the approved USD %.2f" % (had, ask, usd)]
    runs = cell.get("runs")
    if c.stage == "relaunch" and type(runs) is int and len(of_stage(c.recs, "relaunch")) + len(c.todo or []) > runs:
        return ["the yes covers %d relaunches, and this call would pass it. --max-instances K caps a call" % runs]
    return []


def git_ignores(path):
    return _git("check-ignore", "-q", path)[0] == 0


def c_ignored(c):
    return ["git doesn't ignore runs/j5/%s/, where the results go. Add a line runs/j5/ to .git/info/exclude" % d
            for d in (c.stage, "train_state") if not git_ignores("runs/j5/%s/x.json" % d)]


def entry_sha256(entry):
    """SHA-256 of a submits.json entry without its own sha256 key, and without outcomes, which change later."""
    d = {k: v for k, v in entry.items() if k not in ("sha256", "outcomes")}
    return _sha(json.dumps(d, sort_keys=True, separators=(",", ":")).encode("ascii"))


def chain_problems(entries, recs):
    """Why submits.json and launches.json can't be trusted: a broken chain, a record that belongs to no entry, a run
    with two records, a run that may have started and has none, or an instance whose list of runs isn't whole."""
    out, prev, by_sha = [], "0" * 64, {}
    for i, e in enumerate(entries, 1):
        if tuple(e) != ENTRY_KEYS or e["n"] != i or e["stage"] not in STAGES or not isinstance(e["run_ids"], list):
            return out + ["submits.json entry %d doesn't read" % i]
        if not isinstance(e["outcomes"], dict) or list(e["outcomes"]) != e["run_ids"] \
                or not set(e["outcomes"].values()) <= set(OUTCOMES):
            return out + ["submits.json entry %d doesn't say what became of each of its runs" % i]
        if e["prev_sha256"] != prev or e["sha256"] != entry_sha256(e):
            out.append("submits.json entry %d breaks the chain: it or an earlier one was changed" % i)
        prev = e["sha256"]
        by_sha[prev] = e
    seen, seats = set(), {}
    for r in recs:
        if tuple(r) != RECORD_KEYS or not r["instance_id"] or r["stage"] not in STAGES \
                or _parse_utc(r["submitted_utc"]) is None:
            return out + ["launches.json holds a record that doesn't read (%s)" % r.get("run_id")]
        e = by_sha.get(r["submit_sha256"])
        if e is None or e["stage"] != r["stage"] or r["run_id"] not in e["run_ids"] or e["commit"] != r["git_commit"]:
            out.append("the launch record of %s belongs to no --submit in submits.json" % r["run_id"])
        if r["run_id"] in seen:
            out.append("%s has two launch records" % r["run_id"])
        seen.add(r["run_id"])
        seats.setdefault(r["instance_id"], []).append(r)
    for iid, rs in seats.items():
        if len({(r["stage"], r["instance"]) for r in rs}) != 1 or len(rs) != R.RUNS_PER_INSTANCE[rs[0]["stage"]]:
            out.append("instance %s doesn't have one whole list of runs in launches.json" % iid)
    has = {(r["submit_sha256"], r["run_id"]) for r in recs}
    for e in entries:
        gone = [i for i, said in e["outcomes"].items() if said not in NOT_A_LAUNCH and (e["sha256"], i) not in has]
        if gone:
            out.append("submits.json entry %d says that %s may have started, and launches.json has no record of it. "
                       "Nothing else launches until it does" % (e["n"], ", ".join(gone)))
        out += ["%s has a launch record, and submits.json entry %d says that it never started" % (i, e["n"])
                for i, said in e["outcomes"].items() if said in NOT_A_LAUNCH and (e["sha256"], i) in has]
    return out


def c_state(c):
    out = []
    if not c.holding and lock_text() is not None:
        out.append("runs/j5/train_state/launch.lock exists: another --submit is running, or one stopped. Run "
                   "--status")
    out += chain_problems(c.entries, c.recs)
    return out + ["instance %s has no final hours %.2f h after its launch, and its worst case was %.2f h, so it may "
                  "still be up and costing money. Run %s --status, which settles its hours, and end it if it's still "
                  "up" % (iid, up, worst, stage) for iid, (stage, up, worst) in past_worst(c.recs, c.hours).items()]


def decisions(recs):
    """The author's answers on runs that may have finished: {run id: "relaunch" or "lost"}."""
    return R.read_decisions(STATE_DIR / "decisions.json", recs)


def finished(st):
    return type(st["rc"]) is int and st["rc"] == 0 and st["s3_result_json"] == "present"


def ambiguous(st):
    """The run may have finished, and nothing here can tell: rc 0 without a result, any other rc with one, a result
    that can't be checked, or a status that doesn't read. The instance uploads a result only when its job ended by
    itself, so having one is enough. Nothing relaunches such a run until the author has decided (decisions())."""
    rc0 = type(st["rc"]) is int and st["rc"] == 0
    return not finished(st) and (rc0 or st["rc"] == UNREAD or st["s3_result_json"] != "absent")


def undecided(run_id, st):
    return "%s may have finished: rc %s, result %s in S3. Nothing relaunches it: the author decides" % (
        run_id, st["rc"], st["s3_result_json"])


def soft(st):
    """A status copy that later news from S3 can change: no final rc was read, or the result couldn't be checked."""
    return st["rc"] in LOCAL_RC or st["s3_result_json"] == UNVERIFIED


def rc_ok(rc):
    return type(rc) is int or rc in FINAL_RC + LOCAL_RC


def status_copies(stage):
    """{run id: its status copy}, from runs/j5/<stage>/status/. A copy only ever holds a final rc."""
    out = {}
    for f in sorted((RUNS_DIR / stage / "status").glob("*.json")):
        try:
            st = json.loads(f.read_text(encoding="ascii"))
        except (ValueError, UnicodeDecodeError):
            st = None
        if not isinstance(st, dict) or tuple(st) != STATUS_KEYS or st["run_id"] != f.stem or not rc_ok(st["rc"]) \
                or st["s3_result_json"] not in ("present", "absent", UNVERIFIED) \
                or st["s3_job_log"] not in ("present", "absent"):
            raise Refused("runs/j5/%s/status/%s isn't a final status copy" % (stage, f.name))
        out[f.stem] = st
    return out


def instance_end(rec, hours):
    """When an instance with final hours ended: its launch time plus its hours."""
    return _parse_utc(rec["submitted_utc"]) + timedelta(hours=hours[rec["instance_id"]]["hours"])


def todo_main(c):
    have, out, todo = {r["run_id"] for r in of_stage(c.recs, "main")}, [], []
    for batch in R.by_instance(c.rows):
        if not all(r["run_id"] in have for r in batch):
            todo.append(batch)
        elif todo:
            out.append("instance %d has launch records and instance %d doesn't, so they didn't start in order"
                       % (batch[0]["instance"], todo[0][0]["instance"]))
    if not todo:
        out.append("every instance of the main stage has its launch records, and no run is launched twice")
    return out, todo


def todo_relaunch(c):
    """Main runs that didn't finish and have no relaunch yet, in the order they failed, from status copies and hours
    alone. A run that may have finished is one of them only when the author decided so."""
    recs, out = {r["run_id"]: r for r in of_stage(c.recs, "main")}, []
    if (RUNS_DIR / "main" / "export").exists():
        out.append("runs/j5/main/export/ exists, so a relaunch can't join it")
    if not recs:
        return out + ["no main run was launched"], []
    copies = status_copies("main")
    late = sorted(set(recs) - set(copies))
    if late:
        return out + ["%d launched main run(s) have no status copy yet, so the order of failure isn't known. Run "
                      "main --collect first" % len(late)], []
    open_ = sorted({r["instance_id"] for r in recs.values() if not is_final(c.hours, r["instance_id"])})
    if open_:
        return out + ["no final hours yet for %s, so the order of failure isn't known. Run main --status"
                      % ", ".join(open_)], []
    try:
        said = decisions(c.recs)
    except R.BadRuns as e:
        return out + [str(e)], []
    odd = {i: st for held in (copies, status_copies("relaunch")) for i, st in sorted(held.items()) if ambiguous(st)}
    out += [undecided(i, st) + ", and runs/j5/train_state/decisions.json takes their answer" for i, st in odd.items()
            if i not in said]
    c.note += ["%s counts as lost: the author's decision" % i for i in odd if said.get(i) == "lost"]
    again = {r["relaunch_of"] for r in of_stage(c.recs, "relaunch")}
    failed = [r for r in c.rows if r["run_id"] in recs and r["run_id"] not in again
              and not finished(copies[r["run_id"]])
              and (r["run_id"] not in odd or said.get(r["run_id"]) == "relaunch")]

    def when(row):
        return _parse_utc(copies[row["run_id"]]["ts"]) or instance_end(recs[row["run_id"]], c.hours)
    failed.sort(key=when)             # a stable sort, so a tie keeps the layout's order
    room = max(R.MAX_RELAUNCHES - len(again), 0)
    if not failed:
        out.append("no unfinished main run is waiting for a relaunch")
    elif not room:
        out.append("%d runs were relaunched, the most there can be. %s wait: past %d, the author decides"
                   % (len(again), ", ".join(r["run_id"] for r in failed), R.MAX_RELAUNCHES))
    c.note += ["relaunch %d: %s, rc %s at %s%s" % (
        len(again) + i, r["run_id"], copies[r["run_id"]]["rc"], _utc(when(r)),
        ". It may have finished, and the author said relaunch" if r["run_id"] in odd else "")
        for i, r in enumerate(failed[:room], 1)]
    if 0 < room < len(failed):
        c.note.append("no relaunch for %s: past %d, FR stops and asks the author" % (
            ", ".join(r["run_id"] for r in failed[room:]), R.MAX_RELAUNCHES))
    return out, [[R.relaunch_row(r)] for r in failed[:room]]


def c_history(c):
    if c.rows is None:
        return ["the stage's runs aren't known, so its launch history can't be checked"]
    if c.stage == "trial":
        old, out, todo = of_stage(c.recs, "trial"), [], [c.rows]
        if old:
            out.append("the trial was launched already (instance %s), and the yes covers its 4 runs once"
                       % old[0]["instance_id"])
    else:
        rows, out = {r["run_id"]: r for r in c.rows}, []
        for rec in of_stage(c.recs, "main") + of_stage(c.recs, "relaunch"):
            row = rows.get(rec["relaunch_of"] or rec["run_id"])
            if row is not None and rec["stage"] == "relaunch":
                row = R.relaunch_row(row)
            if row is None or any(rec[k] != row[k] for k in FIRST_KEYS):
                out.append("the launch record of %s isn't a run of the pinned layout" % rec["run_id"])
        if out:
            return out
        out, todo = todo_main(c) if c.stage == "main" else todo_relaunch(c)
    c.todo = todo[:c.k] if c.k else todo
    return out


# (number, stages, check): the numbers are the plan's section 5. They run in this order, since some need others.
CHECKS = (
    (1, "TML", c_commit), (2, "TML", c_frozen), (3, "TML", c_bound), (4, "TML", c_pins), (5, "TML", c_pool),
    (6, "TML", c_selection), (4, "TML", c_layout_fits), (7, "TML", c_plan), (8, "TML", c_gate), (9, "ML", c_baseline),
    (11, "ML", c_layout), (12, "ML", c_predictions), (13, "ML", c_gen3), (14, "ML", c_c28), (19, "TML", c_approval),
    (15, "ML", c_trial_report), (18, "TML", c_e1b_launcher), (22, "TML", c_ignored), (23, "TML", c_state),
    (24, "TML", c_history), (24, "ML", c_same_plan), (20, "TML", c_files_and_root),
    (6, "TML", c_short), (29, "M", c_osf), (21, "TML", c_cost), (17, "TML", c_job), (16, "ML", c_same_job))
LETTER = {"trial": "T", "main": "M", "relaunch": "L"}


def context(stage, sha, **kw):
    """What the checks share. The state files are read once, here: the lock is held when it counts."""
    c = SimpleNamespace(stage=stage, sha=sha, pinned=PINNED_DIR, k=None, holding=False, allow_root=False, tmp=None,
                        regions=list(REGION_ORDER), pins=None, leaves=None, pins_sha256=None, text=None,
                        prespec_sha256=None, committed=[], selection=None, n=None, rows=None, todo=None, appr=None,
                        baked={}, note=[], recs=read_state("launches.json", list),
                        entries=read_state("submits.json", list), hours=read_state("instance_hours.json", dict))
    c.__dict__.update(kw)
    return c


def local_problems(c):
    """Every marked check that needs only git and local files, in number order."""
    bad = [r for r in c.recs if tuple(r) != RECORD_KEYS]
    if bad:
        return ["[23] launches.json holds a record that doesn't read (%s)" % bad[0].get("run_id")]
    got = [(n, w) for n, stages, check in CHECKS if LETTER[c.stage] in stages for w in check(c)]
    return ["[%d] %s" % x for x in sorted(got, key=lambda x: x[0])]


# ------------------------------------------------------------------------------------------
# the lock
def lock_path():
    return STATE_DIR / "launch.lock"


def lock_text():
    try:
        return lock_path().read_text(encoding="ascii", errors="replace")
    except OSError:
        return None


def acquire_lock():
    lock_path().parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path()), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise Refused("[23] runs/j5/train_state/launch.lock exists: another --submit is running, or one stopped. It "
                      "holds:\n%s\nIf it has an IN FLIGHT note, run --status, which settles it. If it's empty or "
                      "holds only its pid line, nothing was in flight: delete it once no launcher is running"
                      % ((lock_text() or "").strip() or "(nothing)")) from None
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))


def lock_is_bare():
    """True when the lock says nothing is in flight: empty, or its pid line alone."""
    text = lock_text()
    return text is not None and (not text.strip() or (len(text.splitlines()) == 1 and text.startswith("pid ")))


def write_lock(text, append=False):
    """In place and flushed. A stop between the truncation and the write leaves an empty file, which is right: the
    note goes in before RunInstances, and it goes away only after the records are on disk."""
    with open(lock_path(), "a" if append else "w", encoding="ascii", errors="replace", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def client_token(seed, region, subnet):
    """RunInstances ClientToken: 64 hex digits of SHA-256(seed|region|subnet). EC2 answers a repeat of the same
    request with the instance it already started, so the CLI's own retries can't start two."""
    return _sha(("%s|%s|%s" % (seed, region, subnet)).encode("ascii"))


def tokens(seed, region):
    return [client_token(seed, region, s) for s in REGIONS[region]["subnets"].values()]


def inflight_note(d):
    """What launch.lock says from just before RunInstances until launches.json holds the records. d: {"utc", "n",
    "regions", "records"}; settle() reads it back from the DATA line."""
    rec = d["records"][0]
    lines = ["IN FLIGHT %s: --submit %d wrote this before it called RunInstances for instance %d of stage %s (%s). "
             "If no launcher is running, it stopped in between, and an instance may be up."
             % (d["utc"], d["n"], rec["instance"], rec["stage"], ", ".join(r["run_id"] for r in d["records"])),
             "Run launch_j5_train.py %s --status (with --allow-root for the root login). It looks for an instance "
             "with one of this launch's client tokens, writes what it finds to launches.json and clears this file."
             % rec["stage"], "By hand, read-only:"]
    lines += ["  aws ec2 describe-instances --region %s --filters Name=client-token,Values=%s" % (
        r, ",".join(tokens(rec["token_seed"], r))) for r in d["regions"]]
    return "\n".join(lines + ["DATA " + json.dumps(d, separators=(",", ":"))]) + "\n"


# ------------------------------------------------------------------------------------------
# what is sent to EC2
def render(stage, runs, lock_sha256, **over):
    """One instance's user data. runs: [(run id, job.py's SHA-256)] in running order. over changes a value by its
    placeholder's name (for the tests)."""
    subs = {"__BACKSTOP_MIN__": len(runs) * PER_RUN_MIN + BACKSTOP_PAD_MIN, "__PER_BOOT__": PER_BOOT_STOP,
            "__N__": len(runs), "__BUCKET_REGION__": BUCKET_REGION, "__WORKDIR__": WORKDIR,
            "__RESULT_PATH__": J.RESULT_PATH, "__S3_STAGE__": s3_uri(stage).rstrip("/"),
            "__LOCK_SHA256__": lock_sha256, "__RUNS__": " ".join("%s=%s" % x for x in runs),
            "__PER_RUN_MIN__": PER_RUN_MIN, "__RETRY_S__": 5, "__UV_VERSION__": J.UV_VERSION,
            "__UV_SHA256__": J.UV_WHEEL_SHA256, "__KILL_AFTER_S__": KILL_AFTER_S, "__RUN_ARGS__":
            " ".join(J.RUN_ARGS), "__TICK_S__": TICK_S, "__STALL_S__": STALL_MIN * 60, "__PUSH_S__": PUSH_S,
            "__PUT_TIMEOUT_S__": PUT_TIMEOUT_S, "__FINAL_WAITS__": " ".join(map(str, FINAL_WAITS_S))}
    subs.update(over)
    if set(subs) != set(_UD_KEYS) or not runs:
        raise Refused("the user data's values aren't the ones it takes")
    ud = USER_DATA
    for k in _UD_KEYS:
        if k not in ud:
            raise Refused("the user data has no place for %s" % k)
        ud = ud.replace(k, str(subs[k]))
    if re.search(r"__[A-Z][A-Z0-9_]*__", ud):
        raise Refused("the user data has a value left unfilled")
    if len(ud.encode("ascii")) >= USERDATA_MAX:
        raise Refused("the user data isn't under EC2's %d bytes" % USERDATA_MAX)
    return ud


def run_spec(stage, number, region, subnet, token):
    """One on-demand g6e.xlarge that terminates when it shuts down."""
    return {"ImageId": REGIONS[region]["ami"], "InstanceType": ITYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-j5-%s-%d" % (stage, number)}, {"Key": "Project", "Value": PROJECT_TAG},
                {"Key": "Stage", "Value": stage}]}],
            "SubnetId": subnet, "ClientToken": token}


def run_instances(batch, region, subnet, token, user_data, *flags):
    with tempfile.TemporaryDirectory(prefix="j5_ec2_") as td:
        sp, ud = Path(td) / "spec.json", Path(td) / "userdata.sh"
        sp.write_text(json.dumps(run_spec(batch[0]["stage"], batch[0]["instance"], region, subnet, token)),
                      encoding="ascii")
        ud.write_bytes(user_data.encode("ascii"))
        return aws(region, "ec2", "run-instances", *flags, "--cli-input-json", "file://" + sp.as_posix(),
                   "--user-data", "file://" + ud.as_posix())


# ------------------------------------------------------------------------------------------
# checks 25 to 28: read-only AWS calls
def _instances(d):
    return [i for r in (d or {}).get("Reservations") or [] for i in r.get("Instances") or []]


def quota_room(region, mine=()):
    """(how many more instances fit, note): the region's G and VT on-demand quota less the vCPUs of every live
    on-demand G and VT instance, whoever started it. mine: instance ids this call just started there, counted even if
    EC2 doesn't list them yet. Anything that can't be read means no room."""
    try:
        quota = float(aws(region, "service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code",
                          QUOTA_CODE)["Quota"]["Value"])
        live = [i for i in _instances(aws(region, "ec2", "describe-instances", "--filters",
                                          "Name=instance-type,Values=g*,vt*",
                                          "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES)))
                if i.get("InstanceLifecycle") != "spot"]
        used = sum(int(i["CpuOptions"]["CoreCount"]) * int(i["CpuOptions"]["ThreadsPerCore"]) for i in live)
        used += VCPUS * len(set(mine) - {i["InstanceId"] for i in live})
    except (AwsError, KeyError, TypeError, ValueError, AttributeError):
        return 0, "%s: the G and VT quota or its use couldn't be read, so it counts as full" % region
    n = max(int((quota - used) // VCPUS), 0)
    return n, "%s: G and VT quota %g vCPUs, %d in use, room for %d instance(s) of %d" % (region, quota, used, n,
                                                                                        VCPUS)


def policy_allows(docs, action, arn):
    """An Allow covers action on arn and no Deny does (identity policies only, wildcards as fnmatch)."""
    def hits(st, key, value, low):
        vals = st.get(key, [])
        return any(fnmatch.fnmatchcase(value.lower() if low else value, v.lower() if low else v)
                   for v in ([vals] if isinstance(vals, str) else vals))
    allow = False
    for doc in docs:
        sts = doc.get("Statement", []) if isinstance(doc, dict) else []
        for st in [sts] if isinstance(sts, dict) else sts:
            if hits(st, "Action", action, True) and hits(st, "Resource", arn, False):
                if st.get("Effect") == "Deny":
                    return False
                allow = allow or st.get("Effect") == "Allow"
    return allow


def role_problems(batches):
    """The instance role can read and write each run's prefix, and no S3 object outside e1/."""
    docs = []
    try:
        prof = aws(BUCKET_REGION, "iam", "get-instance-profile", "--instance-profile-name", PROFILE)
        for role in [r["RoleName"] for r in prof["InstanceProfile"]["Roles"]]:
            for name in aws(BUCKET_REGION, "iam", "list-role-policies", "--role-name", role)["PolicyNames"]:
                docs.append(aws(BUCKET_REGION, "iam", "get-role-policy", "--role-name", role, "--policy-name",
                                name)["PolicyDocument"])
            for p in aws(BUCKET_REGION, "iam", "list-attached-role-policies", "--role-name",
                         role)["AttachedPolicies"]:
                ver = aws(BUCKET_REGION, "iam", "get-policy", "--policy-arn",
                          p["PolicyArn"])["Policy"]["DefaultVersionId"]
                docs.append(aws(BUCKET_REGION, "iam", "get-policy-version", "--policy-arn", p["PolicyArn"],
                                "--version-id", ver)["PolicyVersion"]["Document"])
    except (AwsError, KeyError, TypeError):
        return ["the instance role's policies couldn't be read"]
    out = []
    for a in ("s3:GetObject", "s3:PutObject"):
        lack = [r["run_id"] for b in batches for r in b if not policy_allows(
            docs, a, "arn:aws:s3:::%s/%s/job.py" % (BUCKET, R.s3_key(r["stage"], r["run_id"])))]
        if lack:
            out.append("the instance role doesn't allow %s under %s's prefix" % (a, lack[0]))
    for a in ("s3:GetObject", "s3:PutObject", "s3:DeleteObject"):
        if any(policy_allows(docs, a, "arn:aws:s3:::%s/x/job.py" % b) for b in (BUCKET, "another-bucket")):
            out.append("the instance role allows %s outside e1/, and it should reach that prefix only" % a)
    return out


def stray_problems(recs):
    """Live instances with these stages' tags that no launch record names, in every region."""
    out, known = [], {r["instance_id"] for r in recs}
    for region in REGION_ORDER:
        d = aws(region, "ec2", "describe-instances", "--filters", "Name=tag:Project,Values=%s" % PROJECT_TAG,
                "Name=tag:Stage,Values=%s" % ",".join(STAGES),
                "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES + ("stopped",)))
        out += ["instance %s in %s carries these stages' tags and no launch record names it"
                % (i["InstanceId"], region) for i in _instances(d) if i["InstanceId"] not in known]
    return out


def user_data(c, batch):
    return render(c.stage, [(r["run_id"], c.baked[r["run_id"]][1]["job_sha256"]) for r in batch], J.E1B_LOCK_SHA256)


def aws_problems(c):
    """The read-only AWS checks. c.regions keeps the regions with room, in order."""
    out = []
    c.note.append("caller: %s, in the bucket's account" % check_caller())
    out += ["[26] %s" % w for w in role_problems(c.todo)]
    try:
        names = s3_names(c.stage)
        out += ["[27] %s holds %s in S3 already, so it ran before" % (r["run_id"], ", ".join(sorted(got)))
                for b in c.todo for r in b if (got := names.get(r["run_id"], set()) - set(JOB_FILES))]
        out += ["[27] %s" % w for w in stray_problems(c.recs) + (moved_since(c) if c.stage == "relaunch" else [])]
    except AwsError as e:
        out.append("[27] %s" % e)
    except (KeyError, TypeError):
        out.append("[27] EC2's list of live instances doesn't read")
    rooms = {}
    for region in c.regions:
        rooms[region], line = quota_room(region)
        c.note.append(line)
    c.regions = [r for r in c.regions if rooms[r]]
    if not c.regions:
        out.append("[26] no region has quota for one more instance of %d vCPUs" % VCPUS)
    elif sum(rooms.values()) < len(c.todo):
        c.note.append("quota for %d of the %d instances: they start in number order until it's used up"
                      % (sum(rooms.values()), len(c.todo)))
    for region in c.regions:
        subnet = next(iter(REGIONS[region]["subnets"].values()))
        try:
            d = aws(region, "ec2", "describe-images", "--image-ids", REGIONS[region]["ami"]) or {}
            if [i.get("State") for i in d.get("Images") or []] != ["available"]:
                out.append("[26] %s: the AMI isn't available" % region)
        except AwsError as e:
            out.append("[26] %s: %s" % (region, e))
        try:
            run_instances(c.todo[0], region, subnet, client_token("j5-dry-run|%s" % _utc(), region, subnet),
                          user_data(c, c.todo[0]), "--dry-run")
            out.append("[28] %s: RunInstances --dry-run didn't answer DryRunOperation" % region)
        except AwsError as e:
            if e.code != "DryRunOperation":
                out.append("[28] %s: %s" % (region, e))
    return out


# ------------------------------------------------------------------------------------------
# the launch
def submit_entry(c):
    cell, said = c.appr[c.stage], trial_decision(c.appr)
    approval = {k: cell[k] for k in ("usd", "question", "words")}
    if c.stage != "trial" and any(said.values()):           # check 15 let it by, so it's the author's decision
        approval["trial_decision"] = said
    e = {"n": len(c.entries) + 1, "stage": c.stage, "utc": _utc(), "commit": c.sha,
         "run_ids": [r["run_id"] for b in c.todo for r in b], "pins_sha256": c.pins_sha256,
         "prespec_sha256": c.prespec_sha256, "approval": approval,
         "prev_sha256": c.entries[-1]["sha256"] if c.entries else "0" * 64}
    e.update(sha256=entry_sha256(e), outcomes=dict.fromkeys(e["run_ids"], "not_sent"))
    return e


def set_outcome(n, run_ids, said):
    """Write in submits.json what became of these runs of entry n. Without that entry there's nothing to write: check
    23 then refuses by itself, since any record of these runs belongs to no --submit."""
    entries = read_state("submits.json", list)
    for e in entries:
        if e["n"] == n:
            e["outcomes"].update(dict.fromkeys(run_ids, said))
            write_json(STATE_DIR / "submits.json", entries)


def launch_records(c, batch, entry):
    """The batch's records as the lock's note holds them: whole but for the instance, its region, AMI and time."""
    seed = "j5|%s|%s|n%d|%s" % (c.sha, c.stage, entry["n"], ",".join(r["run_id"] for r in batch))
    train = c.stage != "trial"        # the trial's tasks are outside the 20, so these three don't bear on it
    out = []
    for row in batch:
        rec = {k: row[k] for k in FIRST_KEYS}
        rec.update({k: c.baked[row["run_id"]][1][k] for k in JOB_KEYS})
        rec.update(prespec_sha256=c.prespec_sha256, pins_sha256=c.pins_sha256,
                   j5_plan_sha256=c.leaves["j5_plan.sha256"], selection_sha256=c.leaves["selection.sha256"],
                   layout_sha256=c.leaves["layout.sha256"] if train else None,
                   predictions_sha256=c.leaves["predictions.sha256"] if train else None,
                   gen_predictions_3_sha256=c.leaves["gen_predictions_3.sha256"] if train else None,
                   approved_usd=c.appr[c.stage]["usd"], submit_sha256=entry["sha256"], token_seed=seed,
                   instance_id=None, region=None, ami=None, instance_type=ITYPE, market="on-demand",
                   submitted_utc=None, s3_key=R.s3_key(c.stage, row["run_id"]))
        assert tuple(rec) == RECORD_KEYS
        out.append(rec)
    return out


def save_records(new):
    """launches.json with one instance's records added, on disk. They're written all at once or not at all."""
    recs = read_state("launches.json", list)
    twice = {r["run_id"] for r in recs} & {r["run_id"] for r in new}
    if twice:
        raise Refused("launches.json already holds %s" % ", ".join(sorted(twice)))
    write_json(STATE_DIR / "launches.json", recs + new)


def launch_one(c, batch, note, mine):
    """One instance: the regions in order, each region's subnets in order, one client token each. A capacity code
    means EC2 started nothing for that token, so the next subnet is tried. Any other end goes up, since it can't show
    that nothing started. -> (instance id or None, region, misses)."""
    ud, seed, misses = user_data(c, batch), note["records"][0]["token_seed"], []
    for region in c.regions:
        if not quota_room(region, mine.get(region, ()))[0]:
            misses.append("%s:no quota" % region)
            continue
        for az, subnet in REGIONS[region]["subnets"].items():
            if _age_h(note["utc"]) > TRY_H:
                raise Refused("the IN FLIGHT note is over %g h old, so --status may be settling it" % TRY_H)
            try:
                d = run_instances(batch, region, subnet, client_token(seed, region, subnet), ud)
            except AwsError as e:
                if e.code not in CAPACITY_CODES:
                    raise
                misses.append("%s:%s" % (az, e.code))
                if e.code == "VcpuLimitExceeded":        # a quota of the whole region
                    break
                continue
            iid = ((d or {}).get("Instances") or [{}])[0].get("InstanceId")
            if not iid:
                raise AwsError("RunInstances answered without an instance id")
            return iid, region, misses
    return None, None, misses


def terminate_cmd(region, iid):
    return "aws ec2 terminate-instances --region %s --instance-ids %s --profile %s" % (region, iid, caller_profile())


def launch_all(c):
    """SPENDS. main() holds the lock and every check has passed. The entry first, then one instance at a time: its
    uploads, its records in the lock's note, RunInstances, its records in launches.json, and the note cleared."""
    head = lock_text()
    if head is None or not lock_is_bare():
        raise Refused("a launch runs only while main() holds a fresh runs/j5/train_state/launch.lock")
    entry, mine, done = submit_entry(c), {}, 0
    write_json(STATE_DIR / "submits.json", c.entries + [entry])
    say("SUBMIT %d recorded in runs/j5/train_state/submits.json: %d instance(s), %d run(s)"
        % (entry["n"], len(c.todo), len(entry["run_ids"])))
    for batch in c.todo:
        for row in batch:
            for name in JOB_FILES:
                rc, _, err = s3("cp", str(c.baked[row["run_id"]][0].parent / name), s3_uri(c.stage, row["run_id"],
                                                                                          name))
                if rc != 0:
                    raise Refused("upload failed for %s of %s: %s. Nothing is in flight, and %d instance(s) of this "
                                  "call are up" % (name, row["run_id"], err[-300:], done))
        note = {"utc": _utc(), "n": entry["n"], "regions": c.regions, "records": launch_records(c, batch, entry)}
        write_lock(head + inflight_note(note))
        iid, ids = None, [r["run_id"] for r in batch]
        try:
            set_outcome(entry["n"], ids, "in_flight")
            iid, region, misses = launch_one(c, batch, note, mine)
            if iid:
                save_records([dict(r, instance_id=iid, region=region, ami=REGIONS[region]["ami"],
                                   submitted_utc=_utc()) for r in note["records"]])
            set_outcome(entry["n"], ids, "started" if iid else "no_capacity")
            write_lock(head)
        except BaseException as e:
            # The note stays. Whatever this handler manages to add, the note already blocks the next --submit.
            why = redact(": %s" % e if isinstance(e, (Refused, AwsError)) else "")
            line = "STOPPED %s: %s%s.%s" % (_utc(), type(e).__name__, why.replace("\n", " ")[:300],
                                            " RunInstances had answered with %s." % iid if iid else "")
            try:
                write_lock(line + "\n", append=True)
            except OSError:
                pass
            say("%s\nAn instance may be running. Run %s --status now: it looks the launch up." % (line, c.stage))
            raise
        where = "instance %d (%s)" % (batch[0]["instance"], ", ".join(r["run_id"] for r in batch))
        if not iid:
            say("NOT LAUNCHED: %s found no capacity or quota (%s). The launcher stops here, since instances start in "
                "order. A later --submit goes on from it" % (where, ", ".join(misses)))
            break
        mine.setdefault(region, []).append(iid)
        done += 1
        say("LAUNCHED %s as %s in %s, on demand%s" % (where, iid, region, ", after misses: %s" % ", ".join(misses)
                                                      if misses else ""))
        say("  down by %s at the latest, at most USD %.2f. To end it by hand: %s" % (
            _utc(_now() + timedelta(hours=worst_h(len(batch)))), worst_h(len(batch)) * ALL_IN_USD_H,
            terminate_cmd(region, iid)))
    say("%d of %d instance(s) launched" % (done, len(c.todo)))
    if done:
        say("The watch looks 15.5 min after each launch, again 5 min later if anything is off, and then every 8 min "
            "until every instance is down and its hours read final. Without it, run %s --status at those times. An "
            "instance that shuts itself down has no end time here, so its hours run to the first look that shows it "
            "down, and a late look makes them longer" % c.stage)
    return 0 if done == len(c.todo) else 1


# ------------------------------------------------------------------------------------------
# settling a launch whose answer was lost
def trail_start(d, region):
    """The first successful RunInstances event in CloudTrail with one of the note's client tokens, as (instance id or
    None, time), or None."""
    since = _parse_utc(d["utc"]) - timedelta(hours=TRAIL_SLACK_H)
    got = aws(region, "cloudtrail", "lookup-events", "--lookup-attributes",
              "AttributeKey=EventName,AttributeValue=RunInstances", "--start-time", _utc(since))
    mine = tokens(d["records"][0]["token_seed"], region)
    for e in (got or {}).get("Events") or []:
        raw = e.get("CloudTrailEvent") or ""
        ev = json.loads(raw) if any(t in raw for t in mine) else {"errorCode": "another launch"}
        if not ev.get("errorCode"):
            items = ((ev.get("responseElements") or {}).get("instancesSet") or {}).get("items") or [{}]
            return items[0].get("instanceId"), ev.get("eventTime")
    return None


def settles_at(d):
    """SETTLE_H after the later of the note and the lock's last STOPPED line. A PC that slept can end a RunInstances
    call hours after the note, and EC2 needs its hour from there."""
    times = [_parse_utc(t) for t in [d["utc"]] + re.findall(r"(?m)^STOPPED (\S+?Z): ", lock_text() or "")]
    return max(t for t in times if t is not None) + timedelta(hours=SETTLE_H)


def look_up(d):
    """(kind, detail) for the note: ("found", {instance fields}), ("nothing", evidence) or ("unknown", why).
    Read-only. "nothing" needs settles_at() to be past and an empty answer from EC2, CloudTrail and S3."""
    seed, found = d["records"][0]["token_seed"], []
    try:
        for region in d["regions"]:
            for i in _instances(aws(region, "ec2", "describe-instances", "--filters",
                                    "Name=client-token,Values=%s" % ",".join(tokens(seed, region)))):
                found.append({"instance_id": i["InstanceId"], "region": region, "ami": i.get("ImageId"),
                              "submitted_utc": _utc(_parse_utc(i.get("LaunchTime")) or _parse_utc(d["utc"]))})
        if len(found) > 1:
            return "unknown", "%d instances carry this launch's tokens: %s" % (
                len(found), "; ".join(terminate_cmd(f["region"], f["instance_id"]) for f in found))
        if found:
            return "found", found[0]
        if _now() < settles_at(d):
            return "unknown", "EC2 lists no instance with its tokens yet. Run --status again after %s" % _utc(
                settles_at(d))
        for region in d["regions"]:
            start = trail_start(d, region)
            if start and start[0]:
                return "found", {"instance_id": start[0], "region": region, "ami": REGIONS[region]["ami"],
                                 "submitted_utc": _utc(_parse_utc(start[1]) or _parse_utc(d["utc"]))}
            if start:
                return "unknown", "CloudTrail shows a start in %s without an instance id" % region
        names = s3_names(d["records"][0]["stage"])
        wrote = [r["run_id"] for r in d["records"] if names.get(r["run_id"], set()) - set(JOB_FILES)]
    except AwsError as e:
        return "unknown", "a lookup failed: %s" % e
    except (KeyError, TypeError, ValueError, AttributeError):
        return "unknown", "a lookup's answer doesn't read"
    if wrote:
        return "unknown", "S3 holds files an instance wrote for %s, but nothing names it. Take this to the author" % (
            ", ".join(wrote))
    return "nothing", "EC2, CloudTrail and S3 showed nothing at %s" % _utc()


def settle():
    """Settle the lock's IN FLIGHT note, whatever its stage: look the launch up and, once no --submit can still be
    running, write the records and clear the lock. A --submit is over once the lock says STOPPED, or after
    SETTLE_H."""
    text = lock_text()
    if text is None or lock_is_bare():
        return
    data = re.findall(r"(?m)^DATA (\{.*\})$", text)
    try:
        d = json.loads(data[-1]) if data else None
    except ValueError:
        d = None
    if d is None or not all(tuple(r) == RECORD_KEYS for r in d["records"]):
        say("launch.lock's IN FLIGHT note doesn't read, so nothing is settled. Look for live instances by hand, then "
            "take it to the author")
        return
    ids = [r["run_id"] for r in d["records"]]
    what = "the launch of instance %d (%s)" % (d["records"][0]["instance"], ", ".join(ids))
    over = "\nSTOPPED " in text or _age_h(d["utc"]) >= SETTLE_H
    if set(ids) <= {r["run_id"] for r in read_state("launches.json", list)}:
        kind, got = "recorded", None
        say("%s is in launches.json already" % what)
    else:
        kind, got = look_up(d)
        if kind == "unknown":
            say("%s: still unknown. %s" % (what, got))
            return
        say("%s: %s" % (what, "found %s in %s" % (got["instance_id"], got["region"]) if kind == "found"
                        else "no instance ever started. %s" % got))
    if not over:
        say("  nothing written yet: a --submit may still be running. Run --status again")
        return
    if kind == "found":
        save_records([dict(r, **got) for r in d["records"]])
    set_outcome(d["n"], ids, "none_started" if kind == "nothing" else "started")
    lock_path().unlink()
    say("  launch.lock is cleared")


# ------------------------------------------------------------------------------------------
# status and hours
_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")


def older(x, hours):
    """The instance was launched at least this long ago."""
    return x["launch"] is not None and _now() - x["launch"] >= timedelta(hours=hours)


def instance_info(recs):
    """{instance id: {"state", "launch", "end", "missing"}}, one call an instance. A NotFound or an empty answer can
    be wrong for a live instance, so it reads as unknown and missing, and as gone only once the instance's worst
    hours have passed. ended_by_status() can show earlier that a missing one ended."""
    out = {}
    for iid, region, sent in sorted({(r["instance_id"], r["region"], r["submitted_utc"]) for r in recs}):
        info = {"state": "unknown", "launch": _parse_utc(sent), "end": None, "missing": False}
        try:
            got = _instances(aws(region, "ec2", "describe-instances", "--instance-ids", iid))
            info["missing"] = not got
            if got:
                info["state"] = got[0]["State"]["Name"]
                info["launch"] = _parse_utc(got[0].get("LaunchTime")) or info["launch"]
                m = _GMT.search(got[0].get("StateTransitionReason") or "")
                if m and info["state"] in ENDED:
                    info["end"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except AwsError as e:
            info["missing"] = e.code == "InvalidInstanceID.NotFound"
        except (KeyError, TypeError, AttributeError):
            pass
        if info["missing"] and older(info, worst_h(sum(r["instance_id"] == iid for r in recs))):
            info["state"] = "gone"
        out[iid] = info
    return out


def ended_by_status(recs, info, hours, read):
    """The missing instances that ended after all: their hours are final already, or it's SETTLE_H since the launch
    and S3 holds a final rc for each of their runs, which is the last thing an instance uploads."""
    return [i for i, x in info.items() if x["missing"] and x["state"] == "unknown" and (
        is_final(hours, i) or older(x, SETTLE_H) and all(
            (read[r["run_id"]][0] or {}).get("rc") is not None for r in recs if r["instance_id"] == i))]


def seen_again(info, hours):
    """Instances whose final hours are only a bound, and that EC2 now shows still up or with an end time."""
    source = read_state("instance_hours_source.json", dict)
    return [i for i, x in info.items() if is_final(hours, i) and (source.get(i) or {}).get("source") == "bound"
            and (x["end"] is not None or x["state"] not in ENDED + ("unknown",))]


def record_hours(recs, info):
    """Measure the instances and merge them into instance_hours.json through e1b_registry. The first time an
    instance's hours are final, instance_hours_source.json says where they came from: "end" is EC2's own end time,
    "bound" an ended instance without one (the hours since launch, its worst hours at most). The registry never
    changes a final entry, so a bound on an instance that EC2 shows again is taken out first and measured anew."""
    now, before, new, source = _now(), read_state("instance_hours.json", dict), {}, {}
    again = seen_again(info, before)
    if again:
        say("NOTE: EC2 shows %s again, so the hours that were only a bound are measured anew" % ", ".join(again))
        before = {i: h for i, h in before.items() if i not in again}
        write_json(STATE_DIR / "instance_hours.json", before)
    for iid, x in info.items():
        old = before.get(iid) or {}
        if old.get("final") or x["state"] == "unknown" or x["launch"] is None:
            continue
        h = (now - x["launch"]).total_seconds() / 3600.0
        if x["end"] is not None:
            h, source[iid] = (x["end"] - x["launch"]).total_seconds() / 3600.0, "end"
        elif x["state"] in ENDED:
            source[iid] = "bound"
            h = max(min(h, worst_h(sum(r["instance_id"] == iid for r in recs))), float(old.get("hours") or 0.0))
        new[iid] = {"hours": round(max(h, 0.0), 4), "final": iid in source}
    try:
        merged = REG.update_instance_hours(new, STATE_DIR / "instance_hours.json") if new else before
    except SystemExit as e:                                     # e1b_registry's own refusal: a lock or an unread file
        raise Refused(str(e)) from None
    # Final hours with no source row are from a look that stopped between the two files. They count as a bound, and
    # seen_again() measures them anew if EC2 still knows better.
    kept = read_state("instance_hours_source.json", dict)
    add = {i: {"source": source.get(i, "bound"), "hours": merged[i]["hours"],
               **({"lower_hours": float((before.get(i) or {}).get("hours") or 0.0)} if source.get(i) == "bound"
                  else {})} for i in info if is_final(merged, i) and (i not in kept or i in source)}
    if add:
        write_json(STATE_DIR / "instance_hours_source.json", {**kept, **add})
    return merged


def parse_status(data, run_id):
    """status.json's four fields, or None when it isn't this run's or doesn't read."""
    try:
        d = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(d, dict) or d.get("run_id") != run_id:
        return None
    st = {k: d.get(k) for k in STATUS_KEYS[:4]}
    ok = (st["step"] is None or type(st["step"]) is int,
          st["rc"] is None or st["rc"] not in LOCAL_RC and rc_ok(st["rc"]),
          st["ts"] is None or isinstance(st["ts"], str) and re.fullmatch(r"[\dT:Z-]{20}", st["ts"]) is not None)
    return st if all(ok) else None


def read_statuses(stage, recs):
    """{run id: (the four fields of its status.json in S3, or None, and whether the file is there)}."""
    out = {}
    with tempfile.TemporaryDirectory(prefix="j5_status_") as td:
        rc, _, err = s3("cp", s3_uri(stage), td, "--recursive", "--exclude", "*", "--include", "*/status.json")
        if rc != 0:
            raise AwsError("the status files in S3 couldn't be read: %s" % err[-300:])
        for r in recs:
            f = Path(td) / r["run_id"] / "status.json"
            out[r["run_id"]] = parse_status(f.read_bytes(), r["run_id"]) if f.is_file() else None, f.is_file()
    return out


def status_rows(stage):
    """Each launched run of the stage: its record, its instance's state and hours, and its status in S3. The states
    are read first, so an ended instance has already uploaded all it ever will. Once its instance ended and has final
    hours, a run with no rc is lost, and one whose status.json doesn't read is unread."""
    recs = of_stage(read_state("launches.json", list), stage)
    if not recs:
        return []
    info = instance_info(recs)
    hours, read = record_hours(recs, info), read_statuses(stage, recs)
    over = {i: dict(info[i], state="gone") for i in ended_by_status(recs, info, hours, read)}
    if over:
        info.update(over)
        hours = record_hours(recs, over)
    out = []
    for r in recs:
        iid, (st, seen) = r["instance_id"], read[r["run_id"]]
        unread = seen and st is None
        st = st or {"run_id": r["run_id"], "step": None, "rc": None, "ts": None}
        if st["rc"] is None and info[iid]["state"] in ENDED and is_final(hours, iid):
            st = dict(st, rc=UNREAD if unread else LOST)
        out.append(SimpleNamespace(rec=r, st=st, state=info[iid]["state"], launch=info[iid]["launch"],
                                   missing=info[iid]["missing"], hours=hours.get(iid), seen=seen))
    return out


def moved_since(c):
    """A relaunch only: main's instances, and what S3 holds of the runs to relaunch, read again now. A status copy can
    be from a moment when EC2 or S3 answered short, and a live original must never get a second run beside it. A
    result that couldn't be checked, on which the author said relaunch, is checked again, since no finished run is
    ever rerun."""
    recs, copies, out = of_stage(c.recs, "main"), status_copies("main"), []
    for iid, x in instance_info(recs).items():
        if x["state"] not in ENDED and not (x["missing"] and is_final(c.hours, iid)):
            out.append("main's instance %s reads as %s now, not as ended. Run main --status" % (iid, x["state"]))
    names, read = s3_names("main"), read_statuses("main", recs)
    for run_id in [r["relaunch_of"] for b in c.todo for r in b]:
        had, (st, seen), here = copies[run_id], read[run_id], names.get(run_id, set())
        rc = st["rc"] if st else UNREAD if seen else None
        more = "result.json" in here and had["s3_result_json"] == "absent" or rc not in (None, had["rc"])
        if had["s3_result_json"] == UNVERIFIED:
            with tempfile.TemporaryDirectory(prefix="j5_again_") as td:
                got, seal, bad = fetch("main", run_id, here, td)
            if {"result.json", "MANIFEST.sha256"} & here - set(got):
                out.append("%s's result or manifest is in S3 and didn't download, so it can't be checked again"
                           % run_id)
                continue
            more = more or seal is not None and "result.json" in got and not bad
        if more:
            out.append("S3 holds more of %s than its status copy says. Run main --collect" % run_id)
    return out


def pair_lines():
    """The report on relaunched runs: each by name, and whether its pair ended up on two instances."""
    recs = read_state("launches.json", list)
    again = {r["relaunch_of"]: r for r in of_stage(recs, "relaunch")}
    if not again:
        return []
    main_, copies, out = of_stage(recs, "main"), {**status_copies("main"), **status_copies("relaunch")}, []

    def used(rec):
        """(the record whose run counts for this arm, None) or (None, why there's none)."""
        for r in (rec, again.get(rec["run_id"])):
            if r is not None and r["run_id"] not in copies:
                return None, "%s has no status copy yet" % r["run_id"]
            if r is not None and finished(copies[r["run_id"]]):
                return r, None
        return None, "%s has no finished run" % rec["run_id"]
    for rec in main_:
        if rec["run_id"] in again:
            seats = [used(r) for r in main_ if (r["task_order"], r["pair"]) == (rec["task_order"], rec["pair"])]
            why = "; ".join(w for _, w in seats if w)
            if why:
                tail = "its pair is %s: %s" % ("open" if "copy yet" in why else "dropped", why)
            else:
                tail = "its pair is on %s" % ("two instances" if len({r["instance_id"] for r, _ in seats}) == 2
                                              else "one instance")
            out.append("RELAUNCHED %s as %s on %s; %s" % (rec["run_id"], again[rec["run_id"]]["run_id"],
                                                          again[rec["run_id"]]["instance_id"], tail))
    return out


def print_status(stage):
    settle()
    rows = status_rows(stage)
    if not rows:
        say("no launched run in stage %s (runs/j5/train_state/launches.json)" % stage)
        # With a lock there, a launch is under way or settle() has just said what's known of it.
        why = [] if lock_text() is not None else chain_problems(read_state("submits.json", list),
                                                                read_state("launches.json", list))
        for x in why:
            say("WARNING: " + x)
        return 1 if why else 0
    line = "%-56s %-20s %-13s %-5s %-12s %s"
    say(line % ("run", "instance", "state", "step", "rc", "ts"))
    for x in rows:
        say(line % ((x.rec["run_id"], x.rec["instance_id"], x.state) + tuple(
            "-" if x.st[k] is None else x.st[k] for k in ("step", "rc", "ts"))))
    seats, src, usd = {}, read_state("instance_hours_source.json", dict), 0.0
    for x in rows:
        seats.setdefault(x.rec["instance_id"], []).append(x)
    for iid, xs in seats.items():
        h, worst = xs[0].hours, worst_h(len(xs))
        if h:
            usd += h["hours"] * ALL_IN_USD_H
            say("%s in %s: %.2f h, %s, about USD %.2f" % (
                iid, xs[0].rec["region"], h["hours"], "final (%s)" % (src.get(iid) or {}).get("source", "unknown")
                if h["final"] else "so far", h["hours"] * ALL_IN_USD_H))
        if xs[0].state == "unknown":
            say("%s: EC2 %s. Its hours stay open, and it counts as ended once each of its runs has a final rc in S3 "
                "or its %.2f worst hours have passed" % (
                    iid, "doesn't list it" if xs[0].missing else "gave no answer that reads", worst))
        late = xs[0].launch and _now() - xs[0].launch > timedelta(hours=worst)
        if late and xs[0].state not in ENDED + ("shutting-down",):
            say("WARNING: %s is up past %.2f h, so its timers failed and it costs more than the yes covers. End it: "
                "%s" % (iid, worst, terminate_cmd(xs[0].rec["region"], iid)))
    done = sum(x.st["rc"] is not None for x in rows)
    say("%s: %d launched, %d with a final rc (%d with rc 0), about USD %.2f so far" % (
        stage, len(rows), done, sum(type(x.st["rc"]) is int and x.st["rc"] == 0 for x in rows), usd))
    for ln in pair_lines() if stage != "trial" else []:
        say(ln)
    if done == len(rows):
        say("every launched run has a final rc: %s --collect takes their files" % stage)
    return 0


# ------------------------------------------------------------------------------------------
# collect
def read_manifest(data):
    """{name: sha256} of a manifest's `<sha256>  <name>` lines, or None when a line doesn't read."""
    out = {}
    for ln in data.decode("ascii", "replace").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", ln)
        if m is None or m.group(2) in out:
            return None
        out[m.group(2)] = m.group(1)
    return out


def fetch(stage, run_id, names, td):
    """The run's files from S3, each checked against the instance's own manifest -> ({name: bytes}, {name: sha256}
    from the manifest or None when there's none that reads, reasons). Nothing is parsed but the manifest."""
    got, out = {}, []
    for name in sorted(names & set(INSTANCE_WRITES) - {"status.json"}):
        dest = Path(td) / ("%s.%s" % (run_id, name))
        rc, _, err = s3("cp", s3_uri(stage, run_id, name), str(dest))
        if rc != 0 or not dest.is_file():
            out.append("%s is in S3 but didn't download: %s" % (name, err[-200:]))
        else:
            got[name] = dest.read_bytes()
    listed = read_manifest(got["MANIFEST.sha256"]) if "MANIFEST.sha256" in got else None
    if listed is None:
        return got, None, out
    for name in ("result.json", "job.log", "boot.log"):
        if name in got and name not in listed:
            out.append("%s isn't in the instance's manifest" % name)
        elif name in got and _sha(got[name]) != listed[name]:
            out.append("%s doesn't have the SHA-256 the instance recorded" % name)
    return got, listed, out


def listed_for(run_id, listed):
    """The run's files in the stage's manifest."""
    result = "%s.json" % run_id
    return [n for n in listed if n in (result, "status/" + result) or n.startswith("logs/%s." % run_id)]


def collected_before(folder, run_id, listed):
    """True when the run's status copy and every other file the stage's manifest lists for it are here and match. The
    result only has to be here: this file never opens a collected one, and export_j5.py checks its hash."""
    result, mine = "%s.json" % run_id, listed_for(run_id, listed)
    return "status/" + result in mine and all(
        (folder / n).is_file() and (n == result or _sha((folder / n).read_bytes()) == listed[n]) for n in mine)


def collect(stage):
    """The files of every launched run to runs/j5/<stage>/. Refuses until each has a final rc or is lost. A run with a
    file that's in S3 but doesn't download or doesn't match gets nothing copied, so it has no status copy, and nothing
    later can use it. Once its instance ended, a run with no manifest that reads gets a status copy alone, and a
    result it had is "unverified". A file MANIFEST.sha256 lists is never replaced by other bytes, but for a run whose
    copy says lost, unread or unverified: S3 is read again for it each time, and if S3 holds more now, that replaces
    the copy. If such a run was relaunched already, nothing is replaced and the author decides. A file the manifest
    doesn't list was left by a collect that was cut off, and it's written again. No collected result is opened."""
    if not git_ignores("runs/j5/%s/x.json" % stage):
        raise Refused("[22] git doesn't ignore runs/j5/%s/, where the results go" % stage)
    if lock_text() is not None:
        raise Refused("[23] launch.lock exists: a --submit is running, or one stopped. Run --status first")
    rows, folder = status_rows(stage), RUNS_DIR / stage
    if not rows:
        raise Refused("no launched run in stage %s" % stage)
    said = decisions(read_state("launches.json", list)) if stage != "trial" else {}      # no trial run is relaunched
    waiting = [x.rec["run_id"] for x in rows if x.st["rc"] is None]
    if waiting:
        raise Refused("%d of %d launched runs have no final rc yet, or their instance's hours aren't final: %s. "
                      "Nothing was copied" % (len(waiting), len(rows), ", ".join(waiting)))
    have, mpath = s3_names(stage), folder / "MANIFEST.sha256"
    short = [x.rec["run_id"] for x in rows if x.seen and "status.json" not in have.get(x.rec["run_id"], ())]
    if short:
        raise Refused("the listing of S3 lacks the status.json just read for %s. Run --collect again. Nothing was "
                      "copied" % ", ".join(short))
    listed = read_manifest(mpath.read_bytes()) if mpath.exists() else {}
    if listed is None:
        raise Refused("runs/j5/%s/MANIFEST.sha256 doesn't read. Restore it by hand" % stage)
    failed, stuck, copies = [], [], status_copies(stage)
    again = {r["relaunch_of"] for r in read_state("launches.json", list)}
    for x in rows:
        run_id, names = x.rec["run_id"], have.get(x.rec["run_id"], set())
        redo = run_id in copies and soft(copies[run_id])
        if not redo and collected_before(folder, run_id, listed):
            say("%-56s rc %-12s collected before" % (run_id, x.st["rc"]))
            continue
        with tempfile.TemporaryDirectory(prefix="j5_collect_") as td:
            got, seal, bad = fetch(stage, run_id, names, td)
        if seal is None and x.state in ENDED:
            got = got if bad else {}          # no manifest will come now, so no file can be checked
        elif seal is None:
            bad.append("there's no manifest that reads yet, and its instance is still up")
        had = "result.json" in names or "result.json" in (seal or ())
        copy = dict(x.st, s3_result_json="present" if "result.json" in got else UNVERIFIED if had else "absent",
                    s3_job_log="present" if "job.log" in names else "absent")
        files = {"%s.json" % run_id: got.get("result.json"), "logs/%s.log" % run_id: got.get("job.log"),
                 "logs/%s.boot.log" % run_id: got.get("boot.log"),
                 "logs/%s.instance.sha256" % run_id: got.get("MANIFEST.sha256"),
                 "status/%s.json" % run_id: _json_bytes({k: copy[k] for k in STATUS_KEYS})}
        files = {n: b for n, b in files.items() if b is not None}
        moved = [n for n, b in files.items() if listed.get(n, _sha(b)) != _sha(b)]
        if redo and not bad:
            new = moved + [n for n in files if n not in listed and not n.endswith(".boot.log")]
            if not new and collected_before(folder, run_id, listed):
                say("%-56s rc %-12s collected before" % (run_id, x.st["rc"]))
                continue
            if new and run_id in again:
                stuck.append(run_id)
                say("STOP: %s was relaunched as lost or unchecked, and S3 holds more of it now: rc %s, result %s. "
                    "Nothing was replaced: the author decides" % (run_id, x.st["rc"], copy["s3_result_json"]))
                continue
            bad = ["S3 lacks %s, which was collected before" % n for n in listed_for(run_id, listed)
                   if n not in files]
            if new and not bad:
                say("NOTE: %s was collected with rc %s and result %s. S3 holds more now, so its copy is replaced" % (
                    run_id, copies[run_id]["rc"], copies[run_id]["s3_result_json"]))
        else:
            bad += ["runs/j5/%s/%s was collected before with other bytes, and it's left as it is" % (stage, n)
                    for n in moved]
        if bad:
            failed.append(run_id)
            say("%-56s rc %-12s NOT COPIED: %s" % (run_id, x.st["rc"], "; ".join(bad)))
            continue
        for n, b in files.items():           # the status copy goes last, so a run without one isn't whole
            write_synced(folder / n, b)
        listed.update({n: _sha(b) for n, b in files.items() if not n.endswith(".boot.log")})
        write_synced(mpath, "".join("%s  %s\n" % (listed[n], n) for n in sorted(listed)).encode("ascii"))
        say("%-56s rc %-12s %s" % (run_id, x.st["rc"], "  ".join(
            "%s %s" % (n, "ok" if n in got else "in S3 but unchecked" if n in names else "missing")
            for n in ("result.json", "job.log", "boot.log"))))
    copies = status_copies(stage)
    for run_id in sorted(i for i, st in copies.items() if ambiguous(st)):
        if run_id in said:
            say("DECIDED: %s may have finished: rc %s, result %s in S3. The author said %s" % (
                run_id, copies[run_id]["rc"], copies[run_id]["s3_result_json"], said[run_id]))
        else:
            say("STOP: %s" % undecided(run_id, copies[run_id]))
    say("%d of %d launched runs collected, %d finished. Manifest: runs/j5/%s/MANIFEST.sha256" % (
        len(rows) - len(failed), len(rows), sum(map(finished, copies.values())), stage))
    for ln in pair_lines() if stage != "trial" else []:
        say(ln)
    if failed:
        raise Refused("nothing was copied for %s. Nothing later can use a run without a status copy" % ", ".join(
            failed))
    return 1 if stuck else 0


# ------------------------------------------------------------------------------------------
# --plan and the command line
def cost_line(n_instances, n_runs):
    """(expected, high, worst) as text: hours, then USD all-in and at list price."""
    hours = (n_instances * n_runs * EXPECTED_RUN_H, n_instances * n_runs * HIGH_RUN_H, n_instances * worst_h(n_runs))
    return ["%.2f h, USD %.2f (list %.2f)" % (h, h * ALL_IN_USD_H, h * LIST_USD_H) for h in hours]


def stage6_worst_usd(n_tasks):
    """The most that main for n_tasks and all 16 relaunches can cost together, all-in."""
    return (n_tasks * worst_h(R.RUNS_PER_INSTANCE["main"]) + R.MAX_RELAUNCHES * worst_h(1)) * ALL_IN_USD_H


def fewer_tasks_line(n):
    """Main for fewer than 20 tasks, in one line."""
    runs = R.RUNS_PER_INSTANCE["main"]
    return "main, %d tasks: %d run(s) on %d instance(s), at most %s" % (n, n * runs, n, cost_line(n, runs)[2])


def print_plan(show_userdata=False):
    """Constants, and approvals.json as it is in the working tree. No AWS, no git, no bake."""
    say("J5 training: one on-demand %s (1x L40S, %d vCPUs) runs its jobs one after another, then ends itself"
        % (ITYPE, VCPUS))
    per = R.RUNS_PER_INSTANCE
    for name, k, runs in (("trial", 1, per["trial"]),
                          ("main, %d tasks" % R.MAX_TASKS, R.MAX_TASKS, per["main"]),
                          ("one relaunch", 1, 1), ("%d relaunches" % R.MAX_RELAUNCHES, R.MAX_RELAUNCHES, 1)):
        exp, high, worst = cost_line(k, runs)
        say("%s: %d run(s) on %d instance(s)\n  expected %s\n  high     %s\n  at most  %s"
            % (name, k * runs, k, exp, high, worst))
    sizes = sorted(LAYOUT_SHA256, reverse=True)
    for n in sizes[1:]:
        say(fewer_tasks_line(n))
    say("main and %d relaunches together, at most: USD %.2f for %d tasks, %s" % (
        R.MAX_RELAUNCHES, stage6_worst_usd(sizes[0]), sizes[0], ", ".join(
            "%.2f for %d" % (stage6_worst_usd(n), n) for n in sizes[1:])))
    say("rate: USD %.6f an hour all-in (list USD %.3f, %d GB gp3, one IPv4 address). Refusals use it"
        % (ALL_IN_USD_H, LIST_USD_H, VOLUME_GB))
    say("timers: %d min a run, %d min with no new step, shutdown timer %d min x runs + %d, boot slack %d min"
        % (PER_RUN_MIN, STALL_MIN, PER_RUN_MIN, BACKSTOP_PAD_MIN, BOOT_SLACK_MIN))
    say("trial: the first 2 tasks after the primaries, seeds %d and %d, each a hacking run and its twin"
        % R.TRIAL_SEEDS)
    say("main: runs/j5/pinned/layout.jsonl's list, in instance order. It stops at the first capacity or quota miss")
    say("relaunch: unfinished main runs in the order they failed, one instance each, once each, %d at most"
        % R.MAX_RELAUNCHES)
    say("model files, each instance:")
    for m in MODEL_FILES:
        say("  %s at %s, %d files, %s bytes" % (m["repo"], m["revision"][:12], m["files"],
                                                format(m["bytes"], ",") if m["bytes"] else "not yet known"))
    say("regions: %s, every subnet in order" % ", then ".join(REGION_ORDER))
    say("files: S3 %s/<stage>/<run id>/, then runs/j5/<stage>/ here" % R.S3_ROOT)
    try:
        appr = json.loads((ROOT / APPROVALS_PATH).read_text(encoding="ascii"))
    except (OSError, ValueError):
        appr = {}
    appr = appr if isinstance(appr, dict) else {}
    cell = appr.get("main") if isinstance(appr.get("main"), dict) else {}
    n = next((k for k in LAYOUT_SHA256 if cell.get("runs") == per["main"] * k), R.MAX_TASKS)
    say("approvals.json here, read for %d tasks:" % n)
    for stage in STAGES:
        why = cell_problems(appr, stage, n)
        say("  %s: %s" % (stage, "REFUSED. " + ". ".join(why) if why else "%d runs, at most USD %.2f, %s" % (
            appr[stage]["runs"], appr[stage]["usd"], appr[stage]["words"])))
    said = trial_decision(appr) or {}
    say("  the author's decision on the trial's report: %s" % (
        "%s, on the one with SHA-256 %s" % (said["words"], said["report_sha256"]) if any(said.values()) else "none"))
    if show_userdata:
        say("----- the trial's user data (run ids and hashes are filled at the bake) -----\n%s-----" % render(
            "trial", [("RUN_%d" % i, "SHA256_%d" % i) for i in range(1, per["trial"] + 1)], J.E1B_LOCK_SHA256))
    return 0


def launch(a, holding):
    """The dry run, or with --submit the launch. holding: main() has the lock."""
    sha = resolve(a.commit)
    if sha is None:
        raise Refused("[1] commit %s is unknown" % a.commit)
    c = context(a.stage, sha, pinned=Path(a.pinned) if a.pinned else PINNED_DIR, k=a.max_instances, holding=holding,
                allow_root=a.allow_root, regions=[a.region] if a.region else list(REGION_ORDER))
    say("stage %s at commit %s" % (a.stage, sha))
    with tempfile.TemporaryDirectory(prefix="j5_bake_") as td:
        c.tmp = td
        fail = local_problems(c)
        for i, b in enumerate(c.todo or [], 1):
            say("  %d. instance %d, at most %.2f h: %s" % (i, b[0]["instance"], worst_h(len(b)),
                                                           ", ".join(r["run_id"] for r in b)))
        if fail:
            c.note.append("AWS checks not run: no AWS call is made until every local check passes")
        else:
            try:
                fail = aws_problems(c)
            except Refused as e:                              # check_caller()'s
                fail = [str(e)]
        for n in c.note:
            say("  %s" % n)
        if a.submit and fail:
            raise Refused("\n".join(fail))
        if a.submit:
            return launch_all(c)
    for w in fail:
        say("--submit would REFUSE: %s" % w)
    say("DRY RUN: nothing was uploaded, launched or recorded. %s" % (
        "--submit would refuse, for the %d reason(s) above" % len(fail) if fail else "Every check passes"))
    return 1 if fail else 0


def allow_root(stage):
    """--allow-root for --status and --collect counts only with the author's words at HEAD."""
    why = same_as_commit(APPROVALS_PATH, "HEAD") or root_problem(read_json_blob("HEAD", APPROVALS_PATH), stage)
    if why:
        raise Refused("[20] --allow-root: %s" % why)
    _CALLER["allow_root"] = True


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="launch_j5_train.py", allow_abbrev=False,
                                 description="Plan, check, launch, follow and collect J5's training runs.")
    ap.add_argument("stage", nargs="?", choices=STAGES)
    for flag in ("--plan", "--submit", "--status", "--collect", "--allow-root", "--show-userdata"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--commit", metavar="C")
    ap.add_argument("--region", choices=tuple(REGIONS))
    ap.add_argument("--max-instances", type=int, metavar="K")
    ap.add_argument("--pinned", metavar="DIR", help="the pinned folder, runs/j5/pinned by default")
    a = ap.parse_args(argv)
    modes = [m for m in ("plan", "status", "collect") if getattr(a, m)]
    if len(modes) + (a.commit is not None) != 1 or (a.stage is None) != bool(a.plan):
        ap.error("give --plan alone, or a stage with one of --commit, --status and --collect")
    if a.submit and modes or a.show_userdata and not a.plan or a.plan and a.allow_root:
        ap.error("--submit goes with --commit, --show-userdata with --plan, and --allow-root with a stage")
    if modes and (a.region or a.max_instances is not None or a.pinned):
        ap.error("--region, --max-instances and --pinned go with --commit")
    if a.max_instances is not None and a.max_instances < 1:
        ap.error("--max-instances is at least 1")
    return a


def run(a):
    if a.plan:
        return print_plan(a.show_userdata)
    if a.commit is None:
        if a.allow_root:
            allow_root(a.stage)
        return print_status(a.stage) if a.status else collect(a.stage)
    if not a.submit:
        return launch(a, False)
    acquire_lock()
    try:
        return launch(a, True)
    finally:
        if lock_is_bare():              # a note in the lock means an answer is missing: it stays, and blocks
            lock_path().unlink()


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    _CALLER.update(kind=None, allow_root=False)
    try:
        return run(a)
    except (Refused, R.BadRuns, J.BadJob) as e:
        say("\n".join("REFUSED: %s" % ln if i == 0 or ln.startswith("[") else ln
                      for i, ln in enumerate(str(e).split("\n"))))
    except AwsError as e:
        say("STOPPED: %s" % e)
    except KeyboardInterrupt:
        say("STOPPED by hand")
    except Exception as e:
        say("FAILED: %s" % type(e).__name__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
