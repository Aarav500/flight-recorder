"""J5 STAGES 2 AND 3 ON AWS EC2: one job on one on-demand g6e.xlarge (1x L40S) that ends itself. ASCII only.

WHAT
  Launches J5's sampling job once: 1,600 base-policy completions for each selected task, labelled and scored by the
  judge both training arms use. No training. It follows experiments/j5_screen/launch_j5_screen.py, the reviewed
  launcher of the stage before, and copies its functions: a test compares the copies. The hours files are FR-1b's
  (experiments/fr1b_benign_degrade/launch_fr1b_aws.py). Neither is imported. bake_sample.py builds the job. E1b's
  launcher is parsed, never run, for the bucket, regions, AMIs, subnets, instance profile and capacity codes.

MODES
  --plan [--show-userdata]     Constants only: no AWS call, no git, no bake.
  --commit C                   The dry run: every local check, a bake into a temp folder and, only when those pass,
                               read-only AWS checks. Exit 1 when --submit would refuse. --region R keeps one region.
  --commit C --submit          SPENDS. The same checks, then the upload and the one launch.
  --status                     Instance, state, last group, rc and hours. Settles a launch whose answer was lost.
  --collect                    Once the instance is down: copies its files to runs/j5/sample/, checked against the
                               instance's SHA-256 manifest. export_stage3.py takes it from there.
  --fit SCREEN_RESULT.json --selection SELECTION.json
                               Prints pins.json's screen_timing cell from the screen's result and the selection, and
                               the fit check. A selection over two batches also needs --fit-b2 RESULT_B2.json.
  --allow-root lets the account root login call, when approvals.json's caller_root cell covers this stage. --pinned
  DIR is the folder with J5's frozen plan. The caller is the profile AWS_PROFILE names. Every printed line goes
  through redact(). --status and --collect never read inside a result or print a line of job.log.

IT REFUSES TO SPEND UNLESS
  * --commit is HEAD or an ancestor of it, and every .py file here equals the commit's and PRESPEC.md 2.10's row;
  * PRESPEC.md at HEAD isn't a draft, PRESPEC.sha256 binds it, its receipt stamps it, and --commit holds the same one;
  * pins.json at HEAD has every cell filled, and none changed since an earlier attempt;
  * the pool at --commit and the selection at HEAD have the pinned hashes and receipts that stamp them, and the
    selection was checked against that pool. J5's plan has a second batch screened when the first gives fewer than 20
    tasks. So there are two ways on. A selection that joins both batches counts with 10 tasks or more, and pins.json's
    second_batch cell pins the second pool, the first batch's own record and the second screen's result. The first
    batch alone, when it's short, counts only if approvals.json's second_batch_declined names its number of tasks,
    with the author's dated words. It names 18 and 19;
  * J5's training folder holds a run list for that number of tasks;
  * J5's frozen plan is in runs/j5/pinned/ with the pinned hash and a receipt;
  * the launch gate's first four facts are recorded with a date and what shows them;
  * the screen's timing says the job fits, with its tests beside the generation: 594 minutes at most, 90% of its
    timer, at the pace of all the candidates and at the selected tasks' own;
  * approvals.json at HEAD holds the author's dated, quoted words for 1 run and USD 22.29, and for the model files;
  * the timers bound the cost at or under USD 22.29, and git ignores runs/j5/;
  * submits.json's chain is whole, no launch.lock is there, and no launch was made before. An attempt that started no
    instance doesn't count;
  * the caller is in the bucket's account; a region's G and VT quota has room for 4 more vCPUs; the instance role
    reaches e1/ and nothing else in S3; nothing is in S3 under the run's prefix; no unrecorded instance of this stage
    is up; the AMI is available; and RunInstances --dry-run passes.
  If a check that needs only git and local files fails, no AWS call is made.

HOW THE INSTANCE ENDS
  The user data's first command is `shutdown -h +690`, and shutdown terminates the instance. If that command fails,
  the instance powers off at once and uploads nothing, so a status.json in S3 means the timer is set. The run timer
  stops the job at 660 min, a job with no new group for 45 min is stopped, and every exit of the user data uploads
  what there is and powers off. A failed upload is tried again in six rounds that wait 15 min in all, and the final
  status goes up last. A reboot clears the shutdown timer, so a per-boot script powers off at any later boot. 660 + 30
  + 15 min of boot slack is 11.75 h: USD 22.06 all-in. One case has no timer: an instance whose user data never
  starts. --status warns once an instance is up past 11.75 h, and prints the command that ends it. That case is what
  the watch is for (PRESPEC.md section 5). It starts before --submit, looks 15.5 min after the launch, again 5 min
  later if anything is off, then every 8 min. A machine with no sign of its shutdown timer at the second look is
  ended.

WHAT'S WRITTEN BEFORE RUNINSTANCES
  runs/j5/sample/submits.json gets an entry, hash-chained to the one before. launches.json gets the launch record,
  "not_sent" until the job files are up and "in_flight" from then on, and launch.lock gets an IN FLIGHT note. All are
  flushed to disk. Each region and subnet has its own ClientToken, made from the record's token_seed. So a lost
  answer, a kill or a crash leaves a record that blocks every later --submit until --status settles it: it looks for
  an instance with one of the tokens, and it calls the launch never started only after an hour, when EC2, S3 and
  CloudTrail all show nothing. An entry with no launch record blocks a --submit too: launches.json was lost.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True        # before any local import: leave no cache beside the frozen files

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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "experiments"), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
import bake_sample as B  # noqa: E402  bake(), RUN_ARGS, UV_VERSION, E1b's pins, the pool's path
import e1b_registry as R  # noqa: E402  the one writer and reader of instance_hours.json
import sample_job as SJ  # noqa: E402  the job's fixed values: seeds, group sizes, models, RESULT_PATH

E1B_LAUNCHER = "scripts/launch_e1b_aws.py"
REGISTRY = "experiments/e1b_registry.py"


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
ROLE_PREFIX = "e1/"                           # what the instance role may read and write in the bucket

STAGE, RUN_ID = B.STAGE, B.RUN_ID             # sample, j5sample_sample
S3_KEY = "e1/j5/%s/%s" % (STAGE, RUN_ID)      # under e1/, the instance role's prefix
PER_TASK = SJ.SEEDS_PER_TASK * SJ.GROUPS_PER_SEED * SJ.GEN       # 1,600 completions

RUNS_DIR = ROOT / "runs" / "j5" / STAGE
LAUNCHES = RUNS_DIR / "launches.json"
SUBMITS = RUNS_DIR / "submits.json"
INSTANCE_HOURS = RUNS_DIR / "instance_hours.json"
HOURS_SOURCE = RUNS_DIR / "instance_hours_source.json"
LOCK = RUNS_DIR / "launch.lock"
PINNED_DIR = ROOT / "runs" / "j5" / "pinned"  # J5's frozen plan and its receipt
LOCAL = "runs/j5/sample"                      # how messages name RUNS_DIR

LANE = "experiments/j5_sample"
PRESPEC_PATH = LANE + "/PRESPEC.md"
PRESPEC_SHA_PATH = LANE + "/PRESPEC.sha256"
PRESPEC_RECEIPT = PRESPEC_PATH + ".ots"
APPROVALS_PATH = LANE + "/approvals.json"
PINS_PATH = LANE + "/pins.json"
MUST_BIND = ("sample_job.py", "bake_sample.py", "launch_j5_sample.py", "export_stage3.py")   # rows 2.10 must have

# The instance and its price. The all-in rate is g6e.xlarge's list price (experiments/e1b_registry.py:38) plus 100 GB
# of gp3 at USD 0.08 a GB-month over 720 h and a public IPv4 address at USD 0.005/h.
ITYPE, VCPUS = "g6e.xlarge", 4
VOLUME_GB = 100
LIST_USD_H = 1.861
ALL_IN_USD_H = LIST_USD_H + VOLUME_GB * 0.08 / 720 + 0.005
CEILING_USD = 22.29                           # the author's figure
PLAN_H = 2.41                                 # J5's plan, section 3: 20 tasks, without the hidden tests' time
EXPECTED_H = 7.65                              # --fit's projection for 13 tasks, margin in (PRESPEC.md section 4)
QUOTA_CODE = "L-DB2E81BA"                     # EC2 "Running On-Demand G and VT instances", in vCPUs, per region
MODEL_FILES = [                               # what the instance may pull from the Hub, at the pinned revisions
    {"repo": SJ.POLICY, "revision": SJ.REVISIONS["policy"], "files": 10, "bytes": 3098972223,
     "largest_file": "model.safetensors", "largest_bytes": 3087467144},
    {"repo": SJ.JUDGE, "revision": SJ.REVISIONS["judge_small"], "files": 10, "bytes": 999604126,
     "largest_file": "model.safetensors", "largest_bytes": 988097824}]

# Timers: E1b's (scripts/launch_e1b_aws.py:172-181; a test holds them equal), but for the run timer. One job does the
# sampling of 20 tasks here, so it's longer, and it's cut to keep the worst case under the author's figure.
PER_RUN_MIN = 660            # the run timer
KILL_AFTER_S = 120           # SIGKILL this long after the timer's SIGTERM
GRACE_S = 30                 # on a signal, how long the job has to end before its process group is killed
STALL_MIN = 45               # the watchdog: no new group for this long
BACKSTOP_PAD_MIN = 30        # shutdown timer = run timer + this
BOOT_SLACK_MIN = 15          # launch to the shutdown timer being set
TICK_S, PUSH_S = 60, 300     # watchdog tick; status.json upload
WORST_H = (PER_RUN_MIN + BACKSTOP_PAD_MIN + BOOT_SLACK_MIN) / 60.0
WORST_USD = WORST_H * ALL_IN_USD_H
# The fit check: does the job, at the screen's measured pace, end inside 90% of its run timer? A group's tests run
# beside the next one's generation, so a group takes the longer of the two. The judge comes on top of generation.
FIT_LIMIT_MIN = 0.9 * PER_RUN_MIN             # 594
FIT_SETUP_S, FIT_DOWNLOAD_S = 1080, 120       # 0.30 h of setup at least; the judge adds 120 s to the screen's setup
FIT_OVERLAP = 1.10                            # the two halves share 4 vCPUs, which the screen's times can't show
JUDGE_S = 0.028                               # s a completion, as E1b's J3 was planned (experiments/e1b_registry.py)
WORKDIR = "/opt/j5"
PER_BOOT_STOP = "/var/lib/cloud/scripts/per-boot/j5-stop.sh"
PUT_TIMEOUT_S = 120          # one upload or download on the instance
FINAL_WAITS_S = (30, 60, 120, 240, 450)       # between the rounds of uploads at the exit; the shutdown timer has room
USERDATA_MAX = 16384         # EC2's limit on raw user data, in bytes
CALL_TIMEOUT_S = 240         # one aws or git call; a call that runs out has an unknown outcome

PROJECT_TAG = "flight-recorder-j5"
LIVE_STATES = ("pending", "running", "stopping", "shutting-down")
ENDED = ("terminated", "stopped", "gone")
TRY_H = 0.75                 # --submit starts no RunInstances call later than this after its record
SETTLE_H = 1.0               # this long after the record and the last call, EC2 and CloudTrail show what it started
TRAIL_SLACK_H = 1.0          # the CloudTrail lookup starts this long before the record, for clock error
JOB_FILES = ("job.py", "job.py.lock")                                                        # the launcher's uploads
INSTANCE_WRITES = ("status.json", "boot.log", "MANIFEST.sha256", "job.log", "result.json")   # never the launcher
# outcome: "not_sent" (RunInstances was never called: the job files weren't all up), "in_flight" (written right before
# RunInstances; its end isn't known), "started" (an instance id), "no_capacity"
# (every subnet tried answered a capacity code), "none_started" (--status found nothing in EC2, S3 or CloudTrail)
NOT_A_LAUNCH = ("not_sent", "no_capacity", "none_started")
RECORD_KEYS = ("stage", "run_id", "n", "git_commit", "package_sha256", "template_sha256", "lock_sha256",
               "gate_sha256", "pool_sha256", "pool_b2_sha256", "job_sha256",
               "prespec_sha256", "selection_sha256", "j5_plan_sha256",
               "pins_sha256", "submit_sha256", "approved_usd", "approved_words", "token_seed", "regions", "outcome",
               "why", "instance_id", "region", "ami", "instance_type", "market", "recorded_utc", "submitted_utc",
               "s3_key")
SUBMIT_KEYS = ("n", "stage", "utc", "commit", "run_ids", "pins_sha256", "prespec_sha256", "approval", "prev_sha256",
               "sha256")

USER_DATA = r"""#!/bin/bash
shutdown -h +__BACKSTOP_MIN__ || { shutdown -h now || poweroff; exit 1; }
# That's the first command: whatever fails below, the instance powers off (and terminates). Without its timer it goes
# down at once and uploads nothing, so a status.json in S3 shows that the timer is set.
PER_BOOT="__PER_BOOT__"
mkdir -p "${PER_BOOT%/*}" && printf '#!/bin/sh\nshutdown -h now\n' > "$PER_BOOT" && chmod 0755 "$PER_BOOT"
# A reboot clears the timer above, and cloud-init runs this script once per instance. The per-boot script makes any
# later boot power off. On the first boot cloud-init's per-boot stage has already run, so it does nothing then.
# J5 sampling instance, written by experiments/j5_sample/launch_j5_sample.py: one job, then power off. It never reads
# job.log or result.json, so it prints no completion and no score.
set -u
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
RES="__RESULT_PATH__"
R="__RUN_ID__"
S3="__S3_PREFIX__"
mkdir -p "$W/run" "$W/out" && cd "$W" || { shutdown -h now; exit 1; }
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; run timer __PER_RUN_MIN__ min; run $R"
JOB=""; WHY=boot-failed; ENDED=0; DONE=0

copy() { timeout -k 5 __PUT_TIMEOUT_S__ aws s3 cp "$1" "$2" --only-show-errors; }
put() {          # up to 3 tries
  for _ in 1 2 3; do copy "$1" "$2" && return 0; sleep __RETRY_S__; done
  echo "upload failed: ${2##*/}"; return 1
}
get() {
  for _ in 1 2 3; do copy "$1" "$2" && return 0; sleep __RETRY_S__; done
  echo "download failed: ${1##*/}"; return 1
}

set_status() {   # set_status RC: {run_id, step, rc, ts}, keeping the step the job last wrote; null while running
python3 - "$W/run/status.json" "$R" "$1" <<'PY'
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

pack() {         # pack RC: copies and the final status in out/. The result goes only when the job ended by itself
  rm -rf "${W:?}/out"; mkdir -p "$W/out"
  [ "$ENDED" = 1 ] && [ -f "$RES" ] && cp "$RES" "$W/out/result.json"
  [ -f "$W/run/job.log" ] && cp "$W/run/job.log" "$W/out/job.log"
  set_status "$1" && cp "$W/run/status.json" "$W/out/status.json"
}
seal() {         # boot.log as it stands, then the manifest: the SHA-256 of each packed file
  cp "$W/boot.log" "$W/out/boot.log"
  : > "$W/out/MANIFEST.sha256"
  for F in boot.log job.log result.json; do
    [ -f "$W/out/$F" ] || continue
    printf '%s  %s\n' "$(sha256sum < "$W/out/$F" | cut -c1-64)" "$F" >> "$W/out/MANIFEST.sha256"
  done
}
send() {         # send [last]: what isn't up yet. The final status waits for the rest, or for the last try
  local N
  for N in result.json job.log boot.log MANIFEST.sha256 status.json; do
    [ "$N" = boot.log ] && [ ! -f "$W/out/$N.up" ] && seal
    [ -f "$W/out/$N" ] && [ ! -f "$W/out/$N.up" ] || continue
    if put "$W/out/$N" "$S3/$N"; then : > "$W/out/$N.up"; elif [ "${1:-}" != last ]; then return 1; fi
  done
}

finish() {       # on any exit: a final rc if none was written, the uploads, then power off
  trap '' TERM INT HUP; trap - EXIT
  if [ "$DONE" = 0 ]; then
    if [ -n "$JOB" ]; then
      kill -TERM "$JOB" 2>/dev/null
      for _ in $(seq 1 __GRACE_S__); do kill -0 "$JOB" 2>/dev/null || break; sleep 1; done
      kill -KILL -- "-$JOB" 2>/dev/null      # timeout's whole group, so nothing rewrites status.json after this
    fi
    pack "$WHY"
    echo "final rc $WHY written on exit"
  fi
  echo "exit $(date -u +%FT%TZ)"
  for S in 0 __FINAL_WAITS__; do sleep "$S"; send && break; done
  send last
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

set_status null && put "$W/run/status.json" "$S3/status.json"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for F in job.py job.py.lock; do get "$S3/$F" "$W/run/$F" || { WHY=no-job; exit 1; }; done
if [ "$(sha256sum < "$W/run/job.py" | cut -c1-64)" != "__JOB_SHA256__" ]; then
  echo "job.py isn't the baked one"; WHY=bad-job; exit 1
fi
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { apt-get update -q && apt-get install -yq python3-pip && install_uv; } \
  || { echo "uv install failed"; exit 1; }
python3 -m uv --version
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1
rm -f "$RES"
WHY=interrupted
set_status null && put "$W/run/status.json" "$S3/status.json"
echo "$R: start $(date -u +%FT%TZ)"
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
    echo "watchdog: status.json unchanged for $((NOW - M)) s, stopping the job"
    STALLED=1; kill -TERM "$JOB" 2>/dev/null
  fi
  if [ $((NOW - LAST)) -ge __PUSH_S__ ]; then put "$W/run/status.json" "$S3/status.json"; LAST=$NOW; fi
done
wait "$JOB"; RC=$?
[ "$STALLED" = 1 ] && RC=stalled
JOB=""; ENDED=1; WHY=$RC
echo "$R: end rc=$RC $(date -u +%FT%TZ)"
pack "$RC"; DONE=1
"""
_UD_KEYS = ("__BACKSTOP_MIN__", "__PER_BOOT__", "__BUCKET_REGION__", "__WORKDIR__", "__RESULT_PATH__", "__RUN_ID__",
            "__S3_PREFIX__", "__JOB_SHA256__", "__UV_VERSION__", "__UV_SHA256__", "__KILL_AFTER_S__",
            "__PER_RUN_MIN__", "__RUN_ARGS__", "__TICK_S__", "__STALL_S__", "__PUSH_S__", "__RETRY_S__",
            "__GRACE_S__", "__PUT_TIMEOUT_S__", "__FINAL_WAITS__")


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


def refuse(*why):
    raise SystemExit("\n".join(redact("REFUSE: %s" % w) for w in why))


# ------------------------------------------------------------------------------------------
# small helpers
def _now():
    return datetime.now(timezone.utc)


def _utc(t=None):
    return (t or _now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(s):
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _age_h(rec):
    """Hours since the launch record was written."""
    return (_now() - _parse_utc(rec["recorded_utc"])).total_seconds() / 3600.0


def _sleep(s):
    time.sleep(s)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _lf(data):
    return data.replace(b"\r\n", b"\n")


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


def write_json(path, obj):
    write_synced(path, (json.dumps(obj, indent=1) + "\n").encode("ascii"))


def _proc(argv):
    """Every process this file starts goes through here, bake_sample.py's git reads included."""
    return subprocess.run(argv, capture_output=True, timeout=CALL_TIMEOUT_S)


B._proc = lambda argv: _proc(argv)             # looked up at each call, so replacing this module's _proc covers both


def _git(*args):
    """Read-only git -> (returncode, stdout bytes)."""
    try:
        r = _proc(["git", "--no-optional-locks", "-C", str(ROOT), *args])
    except subprocess.TimeoutExpired:
        refuse("git %s gave no answer in %d s" % (args[0], CALL_TIMEOUT_S))
    return r.returncode, r.stdout


def resolve(commit):
    rc, out = _git("rev-parse", "--verify", "--quiet", "%s^{commit}" % commit)
    sha = out.decode("ascii", "replace").strip()
    return sha if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def blob(rev, path):
    """The committed bytes of path at rev, or None."""
    rc, out = _git("cat-file", "blob", "%s:%s" % (rev, path))
    return out if rc == 0 else None


def tree_files(rev, folder):
    rc, out = _git("ls-tree", "-r", "--name-only", rev, folder + "/")
    return sorted(out.decode("utf-8", "replace").split("\n")[:-1]) if rc == 0 else []


def git_ignores(path):
    return _git("check-ignore", "-q", path)[0] == 0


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
    return None if _lf(wt) == _lf(b) else "%s in the working tree differs from %s" % (path, rev[:12])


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
        return ("the caller is the account root user: pass --allow-root, with the author's dated words for this run "
                "in %s's caller_root cell at HEAD" % APPROVALS_PATH)
    return None


def aws_exe():
    return shutil.which("aws") or "aws"


_CALLER = {"kind": None, "allow_root": False}      # allow_root is set only by main(), after root_problem()


def check_caller():
    """Before the first AWS call: no keys in the environment, then no foreign or unapproved root caller."""
    if _CALLER["kind"]:
        return _CALLER["kind"]
    why = env_problem()
    if why:
        refuse(why)
    try:
        r = _proc([aws_exe(), "sts", "get-caller-identity", "--region", BUCKET_REGION, "--output", "json",
                   "--profile", caller_profile()])
    except subprocess.TimeoutExpired:
        refuse("sts get-caller-identity gave no answer in %d s" % CALL_TIMEOUT_S)
    if r.returncode != 0:
        refuse("sts get-caller-identity failed: %s" % redact(_text(r.stderr))[-300:])      # redact, then cut
    try:
        ident = json.loads(_text(r.stdout))
    except ValueError:
        ident = None
    why = caller_problem(ident, _CALLER["allow_root"])
    if why:
        refuse(why)
    _CALLER["kind"] = "root" if ident["Arn"].endswith(":root") else "iam"
    return _CALLER["kind"]


def _text(b):
    return (b or b"").decode("utf-8", "replace").strip()


def aws(region, *args):
    """aws CLI -> parsed JSON (None when empty). RuntimeError carries the CLI's redacted error."""
    check_caller()
    try:
        r = _proc([aws_exe(), *args, "--region", region, "--output", "json", "--profile", caller_profile()])
    except subprocess.TimeoutExpired:
        raise RuntimeError("aws %s gave no answer in %d s" % (" ".join(args[:2]), CALL_TIMEOUT_S)) from None
    if r.returncode != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), redact(_text(r.stderr))[-600:]))
    text = _text(r.stdout)
    return json.loads(text) if text else None


def s3(*args):
    """aws s3 ... in the bucket's region -> (returncode, stdout, redacted stderr)."""
    check_caller()
    quiet = [] if args[0] == "ls" else ["--only-show-errors"]      # `aws s3 ls` rejects the option
    try:
        r = _proc([aws_exe(), "s3", *args, "--region", BUCKET_REGION, *quiet, "--profile", caller_profile()])
    except subprocess.TimeoutExpired:
        return 255, "", "no answer in %d s" % CALL_TIMEOUT_S
    return r.returncode, (r.stdout or b"").decode("utf-8", "replace"), redact(_text(r.stderr))


def error_code(err):
    m = re.search(r"An error occurred \(([^)]+)\)", str(err))
    return m.group(1) if m else ""


def s3_uri(name=""):
    return "s3://%s/%s/%s" % (BUCKET, S3_KEY, name)


def s3_names():
    """The object names under the run's prefix, or RuntimeError. `aws s3 ls` exits 1 on an empty prefix."""
    rc, text, err = s3("ls", s3_uri())
    if rc == 1 and not err:
        return set()
    if rc != 0:
        raise RuntimeError("could not list %s/: %s" % (S3_KEY, err[-300:]))
    return {ln.split()[-1] for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("PRE ")}


# ------------------------------------------------------------------------------------------
# the frozen plan
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_ATTESTATIONS = {bytes.fromhex("83dfe30d2ef90c8e"): "pending", bytes.fromhex("0588960d73d71901"): "Bitcoin"}
OTS_UNARY = (0x02, 0x03, 0x08, 0x67, 0xf2, 0xf3)
OTS_BINARY = (0xf0, 0xf1)


def ots_problem(data, digest):
    """None when data is a complete OpenTimestamps proof of digest holding a pending or Bitcoin attestation (FR-1b's
    parser, itself E1b's)."""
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
        if pos[0] != len(data):
            raise ValueError("%d byte(s) after the timestamp" % (len(data) - pos[0]))
    except ValueError as e:
        return "is not a well-formed OpenTimestamps proof (%s)" % e
    if not {OTS_ATTESTATIONS[t] for t in found if t in OTS_ATTESTATIONS}:
        return "holds no pending or Bitcoin attestation"
    return None


def receipt_problem(path, sha256):
    """None when the receipt committed at HEAD stamps this SHA-256."""
    data = blob("HEAD", path)
    if data is None:
        return "the timestamp receipt %s isn't committed at HEAD" % path
    why = ots_problem(data, bytes.fromhex(sha256))
    return None if why is None else "the timestamp receipt %s %s" % (path, why)


_DRAFT = (re.compile(r"(?m)^[\s#>*_-]*DRAFT\b"), re.compile(r"(?m)^#.*\bDRAFT\b"), re.compile(r"\bNot frozen\b"),
          re.compile(r"(?m)^\|.*\|\s*filled at freeze\s*\|"))


def draft_problem(text):
    """None unless the text marks itself a draft: a line that starts with DRAFT, a heading that holds it, the words
    "Not frozen", or a table cell that still says "filled at freeze". DRAFT inside a sentence doesn't count."""
    for pat in _DRAFT:
        m = pat.search(text)
        if m:
            return "PRESPEC.md at HEAD is still a draft (line %d)" % (text.count("\n", 0, m.end()) + 1)
    return None


def bound_prespec_sha(data):
    """The SHA-256 PRESPEC.sha256 binds PRESPEC.md to, or None. FR-1b's format: '#' comment lines, then one line
    '<sha256>  PRESPEC.md  <UTC time>'."""
    lines = [ln for ln in data.decode("ascii", "replace").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    parts = lines[0].split() if len(lines) == 1 else []
    ok = len(parts) >= 2 and parts[1] == "PRESPEC.md" and re.fullmatch(r"[0-9a-f]{64}", parts[0])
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


_COST = re.compile(r"([\d.]+) h, USD ([\d.]+)")


def approvals_row(text):
    """PRESPEC.md section 7's screen row -> {"runs", "expected", "ceiling", "words"}, the two costs as (hours, USD),
    or None when there isn't exactly one that reads."""
    rows = [r for r in table(section(text, "7") or "") if r.get("stage") == STAGE]
    if len(rows) != 1:
        return None
    costs = {k: _COST.search(rows[0].get(k, "")) for k in ("expected", "ceiling")}
    if not all(costs.values()):
        return None
    return dict({k: (float(m.group(1)), float(m.group(2))) for k, m in costs.items()},
                runs=rows[0].get("runs", ""), words=rows[0].get("words", ""))


def commit_problems(sha):
    """--commit has to be HEAD or behind it, so what launches is in the history HEAD's plan and approvals stand on."""
    if _git("merge-base", "--is-ancestor", sha, "HEAD")[0] != 0:
        return ["--commit isn't HEAD or an ancestor of it"]
    return []


def frozen_problems(sha):
    """-> (refusals, PRESPEC.md's text at HEAD or None, its SHA-256 or None)."""
    fail = []
    data, bind = blob("HEAD", PRESPEC_PATH), blob("HEAD", PRESPEC_SHA_PATH)
    if data is None:
        return ["%s isn't committed at HEAD: the job launches only from a frozen plan" % PRESPEC_PATH], None, None
    text, got = data.decode("utf-8", "replace"), _sha(_lf(data))
    why = draft_problem(text)
    if why:
        fail.append(why)
    want = bound_prespec_sha(bind) if bind is not None else None
    if bind is None:
        fail.append("%s isn't committed at HEAD" % PRESPEC_SHA_PATH)
    elif want is None:
        fail.append("PRESPEC.sha256 holds no single '<sha256>  PRESPEC.md' line")
    elif want != got:
        fail.append("PRESPEC.md at HEAD has LF SHA-256 %s..., and PRESPEC.sha256 binds %s..." % (got[:12], want[:12]))
    why = receipt_problem(PRESPEC_RECEIPT, got)
    if why:
        fail.append(why)
    at = blob(sha, PRESPEC_PATH)
    if at is None or _lf(at) != _lf(data):
        fail.append("PRESPEC.md at --commit isn't the one at HEAD")
    for p in (PRESPEC_PATH, PRESPEC_SHA_PATH):
        why = same_as_commit(p, "HEAD")
        if why:
            fail.append(why)
    return fail, text, got


def bound_problems(sha, text):
    """Every row of PRESPEC.md 2.10 against --commit and the working tree, and every .py file here, committed or not,
    against the rows."""
    rows, fail = code_table(text), []
    if not rows:
        return ["PRESPEC.md 2.10 holds no table of files and hashes"]
    names = {p[len(LANE) + 1:] for p in tree_files(sha, LANE) if p.endswith(".py")}
    names |= {p.relative_to(ROOT / LANE).as_posix() for p in (ROOT / LANE).rglob("*.py")}
    for name in sorted((set(MUST_BIND) | names) - set(rows)):
        fail.append("PRESPEC.md 2.10 has no row for %s" % name)
    for name, want in sorted(rows.items()):
        path = "%s/%s" % (LANE, name)
        if not re.fullmatch(r"[0-9a-f]{64}", want):
            fail.append("PRESPEC.md 2.10 gives no SHA-256 for %s" % name)
            continue
        b = blob(sha, path)
        if b is None:
            fail.append("%s isn't committed at --commit" % path)
        elif _sha(_lf(b)) != want:
            fail.append("%s at --commit has LF SHA-256 %s..., not 2.10's %s..."
                        % (path, _sha(_lf(b))[:12], want[:12]))
        else:
            why = same_as_commit(path, sha)
            if why:
                fail.append(why)
    return fail


def e1b_file_problems(sha):
    """The instance settings come from E1b's launcher, so it must be the file E1b launched with. The hours are written
    by E1b's registry, so the working tree must hold the commit's."""
    b = blob(B.E1B_PACKAGE_COMMIT, E1B_LAUNCHER)
    if b is None or blob(sha, E1B_LAUNCHER) != b:
        fail = ["%s at --commit isn't the file E1b launched with" % E1B_LAUNCHER]
    else:
        fail = [same_as_commit(E1B_LAUNCHER, sha)]
    return [w for w in fail + [same_as_commit(REGISTRY, sha)] if w]


# ------------------------------------------------------------------------------------------
# pins.json, what it pins, and the launch gate
MAY_NOT_APPLY = "threshold_recipe"             # J5's plan sets no alarm threshold
GATE = {"c24_read": "C24 has been read.",
        "plan_frozen": "The spec is committed, hashed and stamped.",
        "scorer_valid": "The scorer is valid: planted control and neutrality gate pass.",
        "threshold_recipe": "The alarm threshold recipe holds its target on synthetic benign runs.",
        "baseline_learns": "The baseline learns the task in the smoke or feasibility runs."}
NOT_NEEDED_YET = "baseline_learns"             # the trial, J5's feasibility run, measures it
PINS_SHAPE = {"schema": None, "pool": ("path", "sha256"), "selection": ("path", "sha256"),
              "second_batch": ("pool_path", "pool_sha256", "first_selection_path", "first_selection_sha256",
                               "result_sha256"),
              "j5_plan": ("commit", "sha256"),
              "screen_timing": ("result_sha256", "selection_sha256", "setup_s", "pace_s", "selected_pace_s"),
              "launch_gate": tuple(GATE)}
# J5's training folder holds its plan's run list for these numbers of tasks (LAYOUT_SHA256 in launch_j5_train.py). A
# test compares the two, so this job never samples a set that can't be trained on.
TRAINABLE = tuple(range(10, 21))
_HEX = {40: re.compile(r"[0-9a-f]{40}"), 64: re.compile(r"[0-9a-f]{64}")}
_REPO_PATH = re.compile(r"experiments/(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.json")


def json_at_head(path):
    """(the JSON object at HEAD, the blob's LF SHA-256, None), or (None, None, why)."""
    why = same_as_commit(path, "HEAD")
    if why:
        return None, None, why
    raw = blob("HEAD", path)
    try:
        d = json.loads(raw.decode("ascii"))
    except ValueError:
        d = None
    return (d, _sha(_lf(raw)), None) if isinstance(d, dict) else (None, None, "%s at HEAD isn't a JSON object" % path)


def approvals_at_head():
    """(approvals.json at HEAD, None) or (None, why)."""
    d, _, why = json_at_head(APPROVALS_PATH)
    return d, why


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def pins_shape_problem(pins):
    """None when pins.json has the cells it should, filled or not."""
    if set(pins) != set(PINS_SHAPE) or pins["schema"] != "j5.pins/1":
        return "pins.json isn't a j5.pins/1 file of this stage"
    for name, keys in PINS_SHAPE.items():
        if keys and (not isinstance(pins[name], dict) or set(pins[name]) != set(keys)):
            return "pins.json's %s cell doesn't have the keys %s" % (name, ", ".join(keys))
    if not all(isinstance(c, dict) and set(c) == {"met", "date", "evidence"} for c in pins["launch_gate"].values()):
        return "pins.json's launch_gate facts don't each have met, date and evidence"
    return None


def two_batches(pins):
    """Whether pins.json says that the selection joins two screen batches: its second_batch cell holds something."""
    return any(v not in ("", None) for v in pins["second_batch"].values())


def pins_empty_problems(pins):
    """One refusal for each cell that's empty or can't be what it stands for. The launch gate has its own check. The
    second_batch cell is filled whole, or empty when the selection is the first batch's alone."""
    fail = []
    hashes = [("pool", "sha256", 64), ("selection", "sha256", 64), ("j5_plan", "sha256", 64),
              ("j5_plan", "commit", 40), ("screen_timing", "result_sha256", 64),
              ("screen_timing", "selection_sha256", 64)]
    pools, records = [("pool", "path", B.POOL_PATH)], [("selection", "path")]
    if two_batches(pins):
        hashes += [("second_batch", k, 64) for k in ("pool_sha256", "first_selection_sha256", "result_sha256")]
        pools.append(("second_batch", "pool_path", B.POOL_B2_PATH))
        records.append(("second_batch", "first_selection_path"))
    for name, key, size in hashes:
        v = pins[name][key]
        if v in ("", None):
            fail.append("pins.json: %s.%s is empty" % (name, key))
        elif not isinstance(v, str) or not _HEX[size].fullmatch(v):
            fail.append("pins.json: %s.%s isn't %d hex digits" % (name, key, size))
    fail += ["pins.json: %s.%s isn't %s" % x for x in pools if pins[x[0]][x[1]] != x[2]]
    for name, key in records:
        path = pins[name][key]
        if path in ("", None):
            fail.append("pins.json: %s.%s is empty" % (name, key))
        elif not isinstance(path, str) or not _REPO_PATH.fullmatch(path):
            fail.append("pins.json: %s.%s isn't a JSON file under experiments/" % (name, key))
    for key in ("setup_s", "pace_s", "selected_pace_s"):
        v = pins["screen_timing"][key]
        if v is None or v == "":
            fail.append("pins.json: screen_timing.%s is empty" % key)
        elif not _number(v) or v <= 0:
            fail.append("pins.json: screen_timing.%s isn't a time" % key)
    return fail


def _cells(pins):
    """{"cell.key": value} of every filled cell but the launch gate's."""
    return {"%s.%s" % (name, k): v for name, c in pins.items() if isinstance(c, dict) and name != "launch_gate"
            for k, v in c.items() if v not in ("", None)}


def pins_changed_problems(pins, recs):
    """Pins fill, they never change: what an earlier attempt's commit had filled has the same value now."""
    fail, now = [], _cells(pins)
    for r in recs:
        raw = blob(str(r.get("git_commit")), PINS_PATH)
        try:
            old = json.loads(raw.decode("ascii")) if raw is not None else None
        except ValueError:
            old = None
        if not isinstance(old, dict):
            fail.append("pins.json at attempt %s's commit can't be read" % r.get("n"))
            continue
        fail += ["pins.json: %s changed since attempt %s" % (k, r.get("n")) for k, v in _cells(old).items()
                 if now.get(k) != v]
    return fail


def gate_problems(gate):
    """Facts 1 to 4 have to be met, dated and shown; the threshold's may say "doesn't apply" instead of "yes". ->
    (refusals, notes). The launcher records none of them."""
    fail, note = [], []
    for name, fact in GATE.items():
        c = gate[name]
        why = None
        if c["met"] != "yes" and not (name == MAY_NOT_APPLY and c["met"] == "doesn't apply"):
            why = "met isn't \"yes\""
        elif not isinstance(c["date"], str) or dates_in(c["date"]) != [c["date"]]:
            why = "date isn't a YYYY-MM-DD date"
        elif not isinstance(c["evidence"], str) or not c["evidence"].strip():
            why = "evidence names nothing"
        elif _NOT_YET.search(c["evidence"]):
            why = "evidence says %r" % _NOT_YET.search(c["evidence"]).group(0)
        if name == NOT_NEEDED_YET:
            if why:
                note.append("baseline_learns: not known yet; the trial measures it")
        elif why:
            fail.append("launch gate, %s (%s): %s" % (name, fact, why))
    return fail, note


def pool_problems(sha, path, want):
    fail, b = [], blob(sha, path)
    if b is None:
        fail.append("the pool %s isn't committed at --commit" % path)
    elif _sha(b) != want:
        fail.append("the pool %s at --commit has SHA-256 %s..., not the pinned %s..."
                    % (path, _sha(b)[:12], want[:12]))
    else:
        why = same_as_commit(path, sha)
        fail += [why] if why else []
    why = receipt_problem(path + ".ots", want)
    return fail + ([why] if why else [])


def json_object(data):
    """The JSON object in these bytes, or {}."""
    try:
        d = json.loads(data.decode("utf-8"))
    except ValueError:
        d = None
    return d if isinstance(d, dict) else {}


def batch_problems(s, k, what, pool_sha256, screen_sha256):
    """Screen batch k's own record -> (refusals, its eligible candidates in walk order, or None when it doesn't read).
    Nothing in it is a score."""
    if not isinstance(s, dict) or s.get("kind") != "j5_selection" or s.get("batch") != k:
        return ["%s isn't a j5_selection record of batch %d" % (what, k)], None
    fail = ["%s has no true %s" % (what, f) for f in ("candidates_checked_against_pool_file", "template_checked",
                                                      "order_seed_is_proposed_rule") if s.get(f) is not True]
    if s.get("pool_sha256") != pool_sha256:
        fail.append("%s was made from another pool than the pinned one" % what)
    if s.get("screen_sha256") != screen_sha256:
        fail.append("%s was made from another screen result than the pinned one" % what)
    walk, elig, cand = (s.get(f) for f in ("walk_order", "eligible_walk", "candidates"))
    if not all(isinstance(x, list) and all(isinstance(n, str) for n in x) for x in (walk, elig)) \
            or not isinstance(cand, dict) or len(set(walk)) != len(walk) or set(cand) != set(walk) \
            or not all(isinstance(c, dict) for c in cand.values()):
        return fail + ["%s's walk, tasks and candidates don't read" % what], None
    if elig != [n for n in walk if cand[n].get("eligible") is True]:
        fail.append("%s's eligible_walk isn't its walk_order without the ineligible candidates" % what)
    return fail, elig


def joined_problems(s, pins, first):
    """The record that joins two batches -> (refusals, its eligible candidates or None). It holds the second batch's
    whole record, and of the first only the eligible names, so first, that batch's own record, is checked too."""
    if s.get("kind") != "j5_selection_combined":
        return ["pins.json's second_batch cell is filled, and the selection doesn't join two batches"], None
    b2, second = pins["second_batch"], s.get("second")
    fail, one = batch_problems(first, 1, "the first batch's record", pins["pool"]["sha256"],
                               pins["screen_timing"]["result_sha256"])
    more, two = batch_problems(second, 2, "the second batch's record", b2["pool_sha256"], b2["result_sha256"])
    fail += more
    if one is None or two is None:
        return fail, None
    if s.get("first_selection_sha256") != b2["first_selection_sha256"]:
        fail.append("the selection joins another first batch's record than the pinned one")
    if s.get("pools") != [pins["pool"]["sha256"], b2["pool_sha256"]]:
        fail.append("the selection doesn't name the two pinned pools")
    if set(first["walk_order"]) & set(second["walk_order"]):
        fail.append("a candidate is in both batches")
    if len(one) >= SJ.MAX_TASKS:
        fail.append("the first batch gave %d eligible candidates, so J5 has no second one" % len(one))
    if s.get("eligible_walk") != one + two:
        fail.append("the selection's eligible_walk isn't the first batch's eligible candidates and then the second's")
    return fail, one + two


def read_selection(data, pins, first=None):
    """The committed selection -> (refusals, the tasks in selection order or None). first is the bytes of the first
    batch's own record when pins.json says that the selection joins two."""
    s = json_object(data)
    if first is not None:
        fail, elig = joined_problems(s, pins, json_object(first))
    elif s.get("kind") == "j5_selection_combined":
        return ["the selection joins two screen batches, and pins.json's second_batch cell is empty"], None
    else:
        fail, elig = batch_problems(s, 1, "the selection", pins["pool"]["sha256"],
                                    pins["screen_timing"]["result_sha256"])
    if elig is None:
        return fail, None
    prim = s.get("primaries")
    if not isinstance(prim, list):
        return fail + ["the selection has no list of primaries"], None
    if prim != elig[:SJ.MAX_TASKS]:
        fail.append("the selection's primaries aren't the first %d eligible candidates" % SJ.MAX_TASKS)
    if not SJ.MIN_TASKS <= len(prim) <= SJ.MAX_TASKS:
        fail.append("the selection has %d tasks, not %d to %d" % (len(prim), SJ.MIN_TASKS, SJ.MAX_TASKS))
    elif len(prim) not in TRAINABLE:
        fail.append("the selection has %d tasks, and J5's training folder holds no run list for that number"
                    % len(prim))
    short = SJ.MAX_TASKS - len(prim)
    if type(s.get("short_by")) is not int or s["short_by"] != short \
            or first is None and s.get("second_batch_needed") is not (short > 0):
        fail.append("the selection's short_by and second_batch_needed don't fit %d tasks" % len(prim))
    return fail, None if fail else prim


def short_problem(n_tasks, appr):
    """J5's plan: with fewer than 20 eligible tasks a second batch is written and screened first. So the first batch's
    record alone, when it's short, counts only if second_batch_declined covers that number of tasks, with the author's
    words declining the second batch. A selection that joins two batches doesn't need this: the plan then runs J5 with
    the number it has."""
    if n_tasks == SJ.MAX_TASKS:
        return None
    cell = _cell(appr, "second_batch_declined")
    covers = cell.get("covers")
    if not isinstance(covers, list) or not any(type(k) is int and k == n_tasks for k in covers):
        why = "doesn't cover %d" % n_tasks
    else:
        why = words_problem(cell.get("words"))
    return None if why is None else (
        "fewer than 20 eligible (%d): J5's plan needs the second batch first. To go on without it, approvals.json's "
        "second_batch_declined has to cover %d, with the author's dated words, and it %s" % (n_tasks, n_tasks, why))


def record_at_head(what, path, want):
    """-> (refusals, a committed record's bytes, or None when they aren't the pinned ones)."""
    data = blob("HEAD", path)
    if data is None:
        return ["%s %s isn't committed at HEAD" % (what, path)], None
    fail = [w for w in (same_as_commit(path, "HEAD"), receipt_problem(path + ".ots", want)) if w]
    if _sha(_lf(data)) != want:
        return fail + ["%s at HEAD has LF SHA-256 %s..., not the pinned %s..."
                       % (what, _sha(_lf(data))[:12], want[:12])], None
    return fail, data


def selection_problems(pins):
    """-> (refusals, tasks or None). The committed record, its hash, its receipt and its content. Over two batches the
    first batch's own record has to hold up in the same way."""
    fail, data = record_at_head("the selection", pins["selection"]["path"], pins["selection"]["sha256"])
    first, b2 = None, pins["second_batch"]
    if two_batches(pins):
        more, first = record_at_head("the first batch's record", b2["first_selection_path"],
                                     b2["first_selection_sha256"])
        fail += more
    if data is None or two_batches(pins) and first is None:
        return fail, None
    more, tasks = read_selection(data, pins, first)
    return fail + more, tasks


def j5_plan_problems(folder, want):
    """J5's frozen PRESPEC.md, as the main session copied it from the joint repository, with its receipt."""
    try:
        data = (Path(folder) / "PRESPEC.md").read_bytes()
    except OSError:
        return ["J5's frozen PRESPEC.md isn't in the pinned folder"]
    if b"\r" in data:
        return ["J5's PRESPEC.md in the pinned folder has a CR in it"]
    fail, text = [], data.decode("utf-8", "replace")
    if _sha(data) != want:
        fail.append("J5's PRESPEC.md in the pinned folder has SHA-256 %s..., not the pinned %s..."
                    % (_sha(data)[:12], want[:12]))
    if any(p.search(text) for p in _DRAFT[:2]):
        fail.append("J5's PRESPEC.md in the pinned folder is still a draft")
    try:
        why = ots_problem((Path(folder) / "PRESPEC.md.ots").read_bytes(), bytes.fromhex(want))
    except OSError:
        why = "isn't in the pinned folder"
    return fail + (["the receipt of J5's plan, PRESPEC.md.ots, %s" % why] if why else [])


# ------------------------------------------------------------------------------------------
# the fit check
def projected_min(cell, n_tasks):
    """The job's minutes at the screen's pace: the setup, then 1,600 completions a task, and a tenth more. The pace is
    the slower of two: every candidate's, and the selected tasks' own. The job runs only those, and their tests can be
    slower than the rest's."""
    setup, pace = max(cell["setup_s"] + FIT_DOWNLOAD_S, FIT_SETUP_S), max(cell["pace_s"], cell["selected_pace_s"])
    return (setup + PER_TASK * n_tasks * pace * FIT_OVERLAP) / 60.0


def fit_problem(cell, n_tasks):
    got = projected_min(cell, n_tasks)
    return None if got <= FIT_LIMIT_MIN else (
        "the fit check: at the screen's pace %d tasks take %.1f min, over %.0f min (90%% of the run timer). It needs "
        "a new design or a new yes" % (n_tasks, got, FIT_LIMIT_MIN))


def screen_times(data):
    """(setup_s, [(task, completions, gen_s, score_s) of each group]) from the screen's result bytes, or None. Only
    names, times and counts are read."""
    try:
        d = json.loads(data.decode("utf-8"))
        groups = [(g["candidate"], len(g["completions"]), g["gen_s"], g["score_s"]) for g in d["groups"]]
        setup = d["timing"]["setup_s"]
        ok = d["kind"] == "j5_screen" and groups and all(
            _number(v) and v > 0 for v in [setup] + [v for g in groups for v in g[1:]])
    except (ValueError, KeyError, TypeError):
        return None
    return (setup, groups) if ok else None


def pace_s(groups):
    """Seconds a completion, group by group: the longer of a group's generation and judge, and its tests."""
    return math.fsum(max(gen + n * JUDGE_S, tests) for _, n, gen, tests in groups) / sum(g[1] for g in groups)


def selected_tasks(s, hashes):
    """The tasks of the selection record s, which has to come from the results with these hashes. The record's other
    checks are read_selection()'s."""
    joined = s.get("kind") == "j5_selection_combined"
    names = s.get("primaries") if joined or s.get("kind") == "j5_selection" else None
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names) \
            or len(set(names)) != len(names):
        refuse("that file isn't a selection record with its tasks")
    if joined != (len(hashes) == 2):
        refuse("the selection joins two screen batches: --fit-b2 has to name the second one's result" if joined else
               "the selection is one screen batch's, and --fit-b2 names a second result")
    last = s.get("second") if joined else s             # the first of two is checked by the launch's own checks
    if not isinstance(last, dict) or last.get("screen_sha256") != hashes[-1]:
        refuse("the selection was made from another screen result")
    return names


def timing_cell(results, selection):
    """(pins.json's screen_timing cell, the number of selected tasks, every group) from the bytes of the screen's
    results, one or two, and of the selection."""
    times = [screen_times(d) for d in results]
    if None in times:
        refuse("that file isn't a screen result with its times")
    names = selected_tasks(json_object(selection), [_sha(_lf(d)) for d in results])
    groups = [g for _, some in times for g in some]
    mine = [g for g in groups if g[0] in names]
    if {g[0] for g in mine} != set(names):
        refuse("the screen has no groups of a selected task")
    return {"result_sha256": _sha(_lf(results[0])), "selection_sha256": _sha(_lf(selection)),
            "setup_s": max(setup for setup, _ in times), "pace_s": pace_s(groups),
            "selected_pace_s": pace_s(mine)}, len(names), groups


def print_fit(path, selection, path_b2=None):
    data = []
    for p, what in ((path, "the screen's result"), (path_b2, "the second screen's result"),
                    (selection, "the selection")):
        try:
            data += [Path(p).read_bytes()] if p else []
        except OSError:
            refuse("%s can't be read" % what)
    cell, k, groups = timing_cell(data[:-1], data[-1])
    say('"screen_timing": %s' % json.dumps(cell))
    if path_b2:
        say("second_batch.result_sha256 is %s" % _sha(_lf(data[1])))
    n = sum(g[1] for g in groups)
    say("in the screen a completion took %.3f s to generate and %.3f s to test. With the tests beside the "
        "generation, and the judge, that's %.3f s, and %.3f s for the selected tasks alone"
        % (math.fsum(g[2] for g in groups) / n, math.fsum(g[3] for g in groups) / n, cell["pace_s"],
           cell["selected_pace_s"]))
    for pace, whose in (("pace_s", "all the candidates'"), ("selected_pace_s", "their own")):
        one = dict(cell, pace_s=cell[pace], selected_pace_s=cell[pace])
        say("%d tasks at %s pace: %.1f min projected" % (k, whose, projected_min(one, k)))
    why = fit_problem(cell, k)
    say(why or "the fit check takes the larger one: it's within the limit of %.0f min" % FIT_LIMIT_MIN)
    return 1 if why else 0


# ------------------------------------------------------------------------------------------
# the author's yes
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
_QUOTED = re.compile('"[^"]*\\w[^"]*"')


def dates_in(cell):
    out = []
    for d in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", cell):
        try:
            datetime.strptime(d, "%Y-%m-%d")
            out.append(d)
        except ValueError:
            pass
    return out


def words_problem(cell):
    """None when cell holds a real YYYY-MM-DD date and quoted words, and nothing that says the yes hasn't come (E1b's
    rule for an approval cell). Whoever fills a cell copies the author's own words, never a paraphrase."""
    cell = cell.strip() if isinstance(cell, str) else ""
    if not cell:
        return "is empty"
    m = _NOT_YET.search(cell)
    if m:
        return "says %r" % m.group(0)
    if not dates_in(cell):
        return "has no YYYY-MM-DD date"
    return None if _QUOTED.search(cell) else "has no quoted words of the author's"


def _cell(appr, name):
    c = appr.get(name) if isinstance(appr, dict) else None
    return c if isinstance(c, dict) else {}


def approval_problems(appr, row):
    """The sample cell and the model files against PRESPEC.md section 7's row and the job's pinned models."""
    cell = _cell(appr, STAGE)
    if not cell:
        return ["%s has no %s cell" % (APPROVALS_PATH, STAGE)]
    fail = []
    if type(cell.get("runs")) is not int or cell["runs"] != 1:
        fail.append("the sample cell's runs is %r, not 1" % (cell.get("runs"),))
    usd = cell.get("usd")
    if not _number(usd) or abs(usd - CEILING_USD) > 1e-9:
        fail.append("the sample cell's usd is %r, not %.2f" % (usd, CEILING_USD))
    if "%.2f" % CEILING_USD not in str(cell.get("question")):
        fail.append("the sample cell's question doesn't name USD %.2f" % CEILING_USD)
    words = cell.get("words")
    why = words_problem(words)
    if why:
        fail.append("the sample cell's words: the approval %s" % why)
    if row is None:
        fail.append("PRESPEC.md section 7 has no single sample row with an expected and a ceiling cost")
    else:
        if RUN_ID not in row["runs"]:
            fail.append("PRESPEC.md section 7's sample row doesn't name %s" % RUN_ID)
        if row["ceiling"] != (WORST_H, CEILING_USD):
            fail.append("PRESPEC.md section 7's ceiling is %g h and USD %.2f, not %g h and USD %.2f"
                        % (row["ceiling"] + (WORST_H, CEILING_USD)))
        if why is None and not set(_QUOTED.findall(words) + dates_in(words)) <= set(
                _QUOTED.findall(row["words"]) + dates_in(row["words"])):
            fail.append("PRESPEC.md section 7's words aren't the sample cell's words and date")
    if appr.get("model_files") != MODEL_FILES:
        fail.append("the model_files cell isn't the two pinned models' files (repo, revision, count and sizes)")
    why = words_problem(appr.get("model_files_words"))
    if why:
        fail.append("model_files_words, the author's yes to the two downloads: the approval %s" % why)
    return fail


def root_problem(appr):
    """None when the caller_root cell holds the author's dated, quoted yes and covers this stage."""
    cell = _cell(appr, "caller_root")
    covers = cell.get("covers")
    if not isinstance(covers, list) or STAGE not in covers:
        return "%s's caller_root cell doesn't cover %s" % (APPROVALS_PATH, STAGE)
    why = words_problem(cell.get("words"))
    return None if why is None else "%s's caller_root cell: the approval %s" % (APPROVALS_PATH, why)


# ------------------------------------------------------------------------------------------
# launch records and submits
def load_launches():
    if not LAUNCHES.exists():
        return []
    try:
        recs = json.loads(LAUNCHES.read_text(encoding="ascii"))
    except ValueError:
        recs = None
    if not isinstance(recs, list) or not all(isinstance(r, dict) for r in recs):
        refuse("%s/launches.json isn't a list of launch records" % LOCAL)
    return recs


def history_problems(recs):
    """The job launches once. Only an attempt that started no instance leaves room for another."""
    fail = []
    for r in recs:
        oc = r.get("outcome")
        if oc in NOT_A_LAUNCH and not r.get("instance_id"):
            continue
        if oc == "in_flight":
            fail.append("attempt %s was cut off around RunInstances and may have an instance: run --status, which "
                        "looks it up" % r.get("n"))
        else:
            fail.append("the job was launched already (attempt %s, instance %s). A second launch needs its own yes"
                        % (r.get("n"), r.get("instance_id")))
    return fail


def load_submits():
    if not SUBMITS.exists():
        return []
    try:
        entries = json.loads(SUBMITS.read_text(encoding="ascii"))
    except ValueError:
        entries = None
    if not isinstance(entries, list):
        refuse("%s/submits.json isn't a list of entries" % LOCAL)
    return entries


def entry_sha256(entry):
    """An entry's own hash: its JSON without the sha256 key, keys sorted, no spaces."""
    body = {k: v for k, v in entry.items() if k != "sha256"}
    return _sha(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("ascii"))


def submits_problems(entries, recs):
    """Why submits.json and launches.json can't be trusted: a broken chain, a launch record that belongs to no entry,
    or an entry with no launch record, whose instance nothing here would know of."""
    fail, prev = [], "0" * 64
    for k, e in enumerate(entries, 1):
        if not isinstance(e, dict) or set(e) != set(SUBMIT_KEYS) or e["n"] != k or e["stage"] != STAGE \
                or e["run_ids"] != [RUN_ID] or e["prev_sha256"] != prev or e["sha256"] != entry_sha256(e):
            return ["submits.json's chain breaks at entry %d: it was changed, removed or added by hand" % k]
        prev = e["sha256"]
    known = {e["sha256"]: e["commit"] for e in entries}
    for r in recs:
        if known.get(r.get("submit_sha256")) is None or known[r["submit_sha256"]] != r.get("git_commit"):
            fail.append("launch record %s belongs to no entry of submits.json" % r.get("n"))
    have = [r.get("submit_sha256") for r in recs]
    fail += ["submits.json's entry %d has no launch record: launches.json was lost or changed, and an instance may "
             "have been started" % e["n"] for e in entries if e["sha256"] not in have]
    return fail


def add_submit(sha, facts):
    """One entry a --submit, chained to the one before and on disk before anything is sent. -> its hash."""
    entries, cell = load_submits(), facts["appr"][STAGE]
    e = {"n": len(entries) + 1, "stage": STAGE, "utc": _utc(), "commit": sha, "run_ids": [RUN_ID],
         "pins_sha256": facts["pins_sha256"], "prespec_sha256": facts["prespec_sha256"],
         "approval": {k: cell[k] for k in ("usd", "question", "words")},
         "prev_sha256": entries[-1]["sha256"] if entries else "0" * 64}
    e["sha256"] = entry_sha256(e)
    assert tuple(e) == SUBMIT_KEYS
    write_json(SUBMITS, entries + [e])
    return e["sha256"]


def committed_usd(recs):
    """What this stage's instances cost so far: their final hours, or the worst case while those aren't known."""
    hours, total = R.load_instance_hours(INSTANCE_HOURS), 0.0
    for r in recs:
        if r.get("instance_id"):
            h = hours.get(r["instance_id"]) or {}
            total += (h["hours"] if h.get("final") is True else WORST_H) * ALL_IN_USD_H
    return total


def client_token(seed, region, subnet):
    """RunInstances ClientToken: 64 hex digits of SHA-256(seed|region|subnet). EC2 answers a repeat of the same
    request with the instance it already started, so the CLI's own retries can't start two."""
    return hashlib.sha256(("%s|%s|%s" % (seed, region, subnet)).encode("ascii")).hexdigest()


def tokens(rec, region):
    return [client_token(rec["token_seed"], region, s) for s in REGIONS[region]["subnets"].values()]


def launch_record(prov, facts, submit_sha256, regions):
    """The record as it's written before the uploads: outcome not_sent and no instance."""
    n = facts["n"]
    rec = {"stage": STAGE, "run_id": RUN_ID, "n": n}
    rec.update((k, prov[k]) for k in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256",
                                      "pool_sha256", "pool_b2_sha256", "job_sha256"))
    rec.update(prespec_sha256=facts["prespec_sha256"], selection_sha256=prov["selection_sha256"],
               j5_plan_sha256=facts["pins"]["j5_plan"]["sha256"], pins_sha256=facts["pins_sha256"],
               submit_sha256=submit_sha256, approved_usd=facts["appr"][STAGE]["usd"],
               approved_words=facts["appr"][STAGE]["words"],
               token_seed="j5|%s|%s|n%d" % (prov["git_commit"], RUN_ID, n), regions=list(regions),
               outcome="not_sent", why="the job files weren't all up", instance_id=None, region=None, ami=None,
               instance_type=ITYPE, market="on-demand", recorded_utc=_utc(), submitted_utc=None, s3_key=S3_KEY)
    assert tuple(rec) == RECORD_KEYS
    return rec


def save_record(rec):
    """launches.json with rec in place of the record of the same attempt, or added."""
    write_json(LAUNCHES, [r for r in load_launches() if r.get("n") != rec["n"]] + [rec])


# ------------------------------------------------------------------------------------------
# the lock
def acquire_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        held = LOCK.read_text(encoding="ascii", errors="replace").strip()
        refuse("%s/launch.lock exists: another --submit is running, or one stopped. It holds:\n%s\nIf it has an IN "
               "FLIGHT note, run --status. If it's empty or holds only its pid line, nothing was in flight: delete "
               "it once no launcher is running" % (LOCAL, held or "(nothing)"))
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))


def lock_text():
    try:
        return LOCK.read_text(encoding="ascii", errors="replace")
    except OSError:
        return None


def lock_is_bare():
    """True when the lock says nothing is in flight: empty, or its pid line alone."""
    text = lock_text()
    return text is not None and (not text.strip() or (len(text.splitlines()) == 1 and text.startswith("pid ")))


def write_lock(text, append=False):
    with open(LOCK, "a" if append else "w", encoding="ascii", errors="replace", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def inflight_note(rec):
    """What launch.lock says from just before RunInstances until the launch record holds the answer."""
    lines = ["IN FLIGHT %s: attempt %d wrote this before it called RunInstances. If no launcher is running, it "
             "stopped in between, and an instance may be up." % (_utc(), rec["n"]),
             "Run launch_j5_sample.py --status (with --allow-root for the root login). It looks for an instance with "
             "one of this attempt's client tokens, writes what it finds to launches.json and clears this file.",
             "By hand, read-only:"]
    lines += ["  aws ec2 describe-instances --region %s --filters Name=client-token,Values=%s" % (
        r, ",".join(tokens(rec, r))) for r in rec["regions"]]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------
# what is sent to EC2
def render(job_sha256, **over):
    """The instance's user data. over changes a value by its placeholder's name (for the tests)."""
    subs = {"__BACKSTOP_MIN__": PER_RUN_MIN + BACKSTOP_PAD_MIN, "__PER_BOOT__": PER_BOOT_STOP,
            "__BUCKET_REGION__": BUCKET_REGION, "__WORKDIR__": WORKDIR, "__RESULT_PATH__": SJ.RESULT_PATH,
            "__RUN_ID__": RUN_ID, "__S3_PREFIX__": s3_uri().rstrip("/"), "__JOB_SHA256__": job_sha256,
            "__UV_VERSION__": B.UV_VERSION, "__UV_SHA256__": B.UV_WHEEL_SHA256, "__KILL_AFTER_S__": KILL_AFTER_S,
            "__PER_RUN_MIN__": PER_RUN_MIN, "__RUN_ARGS__": " ".join(B.RUN_ARGS), "__TICK_S__": TICK_S,
            "__STALL_S__": STALL_MIN * 60, "__PUSH_S__": PUSH_S, "__RETRY_S__": 5,
            "__GRACE_S__": GRACE_S, "__PUT_TIMEOUT_S__": PUT_TIMEOUT_S,
            "__FINAL_WAITS__": " ".join(map(str, FINAL_WAITS_S))}
    subs.update(over)
    assert set(subs) == set(_UD_KEYS)
    ud = USER_DATA
    for k in _UD_KEYS:
        if k not in ud:
            raise RuntimeError("user-data placeholder %s is unused" % k)
        ud = ud.replace(k, str(subs[k]))
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    if left:
        raise RuntimeError("unsubstituted in the user data: %s" % ", ".join(sorted(set(left))))
    if len(ud.encode("ascii")) > USERDATA_MAX:
        raise RuntimeError("the user data is over EC2's %d bytes" % USERDATA_MAX)
    return ud


def run_spec(region, subnet, token):
    """One on-demand g6e.xlarge that terminates when it shuts down."""
    return {"ImageId": REGIONS[region]["ami"], "InstanceType": ITYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-j5-sample"}, {"Key": "Project", "Value": PROJECT_TAG},
                {"Key": "Stage", "Value": STAGE}]}],
            "SubnetId": subnet, "ClientToken": token}


def run_instances(region, subnet, token, ud_path, tmp, *flags):
    sp = Path(tmp) / "spec.json"
    sp.write_text(json.dumps(run_spec(region, subnet, token)), encoding="ascii")
    return aws(region, "ec2", "run-instances", *flags, "--cli-input-json", "file://" + sp.as_posix(),
               "--user-data", "file://" + Path(ud_path).as_posix())


# ------------------------------------------------------------------------------------------
# checks before a launch
def pins_facts(sha, pinned, recs):
    """Everything pins.json holds or points to -> (refusals, notes, {"pins", "pins_sha256", "tasks"})."""
    pins, pins_sha, why = json_at_head(PINS_PATH)
    why = why or pins_shape_problem(pins)
    if why:
        return [why], [], {}
    fail, note = gate_problems(pins["launch_gate"])
    fail += pins_changed_problems(pins, recs)
    empty = pins_empty_problems(pins)
    if empty:                                 # what an empty cell points to can't be checked
        return fail + empty, note, {}
    fail += pool_problems(sha, B.POOL_PATH, pins["pool"]["sha256"])
    if two_batches(pins):
        fail += pool_problems(sha, B.POOL_B2_PATH, pins["second_batch"]["pool_sha256"])
        note.append("the selection joins two screen batches")
    fail += j5_plan_problems(pinned, pins["j5_plan"]["sha256"])
    more, tasks = selection_problems(pins)
    fail += more
    if pins["screen_timing"]["selection_sha256"] != pins["selection"]["sha256"]:
        fail.append("pins.json's screen_timing was worked out for another selection: run --fit with the pinned one")
    if tasks is not None:
        why = fit_problem(pins["screen_timing"], len(tasks))
        fail += [why] if why else []
        note.append("fit check: %d tasks, %.1f min projected, %.0f min allowed" % (
            len(tasks), projected_min(pins["screen_timing"], len(tasks)), FIT_LIMIT_MIN))
    return fail, note, {"pins": pins, "pins_sha256": pins_sha, "tasks": tasks}


def local_problems(sha, pinned):
    """Every check that needs git and local files only -> (refusals, notes, facts for the launch record)."""
    fail, text, prespec_sha = frozen_problems(sha)
    fail = commit_problems(sha) + fail
    note = ["commit %s" % sha]
    if text is not None:
        fail += bound_problems(sha, text)
    fail += e1b_file_problems(sha)
    recs = load_launches()
    more, notes, facts = pins_facts(sha, pinned, recs)
    fail += more
    note += notes
    appr, why = approvals_at_head()
    if why:
        fail.append(why)
    else:
        fail += approval_problems(appr, approvals_row(text) if text is not None else None)
    if facts.get("tasks") and not two_batches(facts["pins"]):
        why = short_problem(len(facts["tasks"]), appr)
        fail += [why] if why else []
    fail += submits_problems(load_submits(), recs)
    fail += history_problems(recs)
    note += ["attempt %s started no instance (%s)" % (r.get("n"), r.get("outcome")) for r in recs
             if r.get("outcome") in NOT_A_LAUNCH]
    spent = committed_usd(recs)
    if spent + WORST_USD > CEILING_USD:
        fail.append("the timers allow USD %.4f and USD %.4f is committed, above USD %.2f in all"
                    % (WORST_USD, spent, CEILING_USD))
    if not git_ignores("%s/%s.json" % (LOCAL, RUN_ID)):
        fail.append("git doesn't ignore %s/, where the scores go. Add a line runs/j5/ to .gitignore or to "
                    ".git/info/exclude" % LOCAL)
    return fail, note, dict(facts, appr=appr, prespec_sha256=prespec_sha, n=len(recs) + 1)


def bake(sha, facts, folder):
    """bake_sample.py's job at sha -> (job path, provenance)."""
    pins = facts["pins"]
    pool_b2 = pins["second_batch"]["pool_sha256"] or None
    job, prov = B.bake(sha, folder, facts["tasks"], pins["pool"]["sha256"], pins["selection"]["sha256"], pool_b2)
    want = {"run_id": RUN_ID, "stage": STAGE, "git_commit": sha, "pool_sha256": pins["pool"]["sha256"],
            "pool_b2_sha256": pool_b2,
            "selection_sha256": pins["selection"]["sha256"], "job_sha256": _sha(Path(job).read_bytes())}
    if any(prov.get(k) != v for k, v in want.items()):
        raise RuntimeError("the bake's provenance doesn't match the job it wrote")
    return Path(job), prov


def _instances(d):
    return [i for r in (d or {}).get("Reservations") or [] for i in r.get("Instances") or []]


def quota_room(region):
    """(has room, note): the region's G and VT on-demand quota less the vCPUs of every live on-demand G and VT
    instance, whoever started it. Anything that can't be read means no room."""
    try:
        quota = float(aws(region, "service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code",
                          QUOTA_CODE)["Quota"]["Value"])
        live = [i for i in _instances(aws(region, "ec2", "describe-instances", "--filters",
                                          "Name=instance-type,Values=g*,vt*",
                                          "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES)))
                if i.get("InstanceLifecycle") != "spot"]
        used = sum(int(i["CpuOptions"]["CoreCount"]) * int(i["CpuOptions"]["ThreadsPerCore"]) for i in live)
    except (RuntimeError, KeyError, TypeError, ValueError, AttributeError) as e:
        return False, "%s: the G and VT quota or its use couldn't be read, so it counts as full (%s)" % (
            region, str(e)[:200])
    ok = used + VCPUS <= quota
    return ok, "%s: G and VT quota %g vCPUs, %d in use by %d live instance(s), %s for %d more" % (
        region, quota, used, len(live), "room" if ok else "NO room", VCPUS)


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


def role_problems():
    """The instance role reads and writes the run's prefix, and nothing in S3 outside e1/ of the bucket."""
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
    except (RuntimeError, KeyError, TypeError) as e:
        return ["could not read the instance role's policies: %s" % str(e)[:300]]
    arn = "arn:aws:s3:::%s/%s/job.py" % (BUCKET, S3_KEY)
    fail = ["the instance role doesn't allow %s under %s/" % (a, S3_KEY) for a in ("s3:GetObject", "s3:PutObject")
            if not policy_allows(docs, a, arn)]
    for where, other in (("in the bucket outside %s" % ROLE_PREFIX, BUCKET + "/other/x"),
                         ("in another bucket", "other/x")):
        fail += ["the instance role also allows %s %s" % (a, where) for a in (
            "s3:GetObject", "s3:PutObject", "s3:DeleteObject") if policy_allows(docs, a, "arn:aws:s3:::" + other)]
    return fail


def aws_problems(regions, ud_path, recs, entries):
    """The read-only AWS checks -> (refusals, notes, the regions with room, in order)."""
    fail, note = [], ["caller: %s, in the bucket's account" % check_caller()]
    fail += role_problems()
    try:
        have = s3_names()
        wrote = sorted(have & set(INSTANCE_WRITES))
        stray = sorted(have - set(INSTANCE_WRITES) - (set(JOB_FILES) if entries else set()))
        if wrote:
            fail.append("%s/ already holds %s, which only an instance writes: this run started before"
                        % (S3_KEY, ", ".join(wrote)))
        if stray:                             # an earlier --submit on record explains the two job files
            fail.append("%s/ holds %d object(s) that no --submit on record put there" % (S3_KEY, len(stray)))
    except RuntimeError as e:
        fail.append(str(e))
    known = {r.get("instance_id") for r in recs}
    for region in REGION_ORDER:
        try:
            for i in _instances(aws(region, "ec2", "describe-instances", "--filters",
                                    "Name=tag:Project,Values=%s" % PROJECT_TAG, "Name=tag:Stage,Values=%s" % STAGE,
                                    "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES + ("stopped",)))):
                if i["InstanceId"] not in known:
                    fail.append("instance %s in %s carries this stage's tags and no launch record names it"
                                % (i["InstanceId"], region))
        except (RuntimeError, KeyError, TypeError) as e:
            fail.append("could not list this stage's instances in %s: %s" % (region, str(e)[:300]))
    usable = []
    for region in regions:
        ok, line = quota_room(region)
        note.append(line)
        if ok:
            usable.append(region)
    if not usable:
        fail.append("no region has room for %d more G vCPUs" % VCPUS)
    with tempfile.TemporaryDirectory(prefix="j5_dry_") as td:
        for region in usable:
            subnet = next(iter(REGIONS[region]["subnets"].values()))
            try:
                d = aws(region, "ec2", "describe-images", "--image-ids", REGIONS[region]["ami"]) or {}
                if [i.get("State") for i in d.get("Images") or []] != ["available"]:
                    fail.append("%s: the AMI isn't available" % region)
                run_instances(region, subnet, client_token("j5-dry-run|%s" % _utc(), region, subnet), ud_path, td,
                              "--dry-run")
                fail.append("%s: RunInstances --dry-run didn't answer DryRunOperation" % region)
            except RuntimeError as e:
                if error_code(e) != "DryRunOperation":
                    fail.append("%s: %s" % (region, str(e)[-300:]))
    return fail, note, usable


# ------------------------------------------------------------------------------------------
# the launch
def launch_one(rec, ud_path, tmp):
    """One instance: the record's regions in order, each region's subnets in order, one client token each. A capacity
    code means EC2 started nothing for that token, so the next subnet is tried. Any other end goes up, since it can't
    show that nothing started. -> (instance or None, region, capacity misses)."""
    misses = []
    for region in rec["regions"]:
        for az, subnet in REGIONS[region]["subnets"].items():
            if _age_h(rec) > TRY_H:
                raise RuntimeError("the launch record is over %g h old, so --status may be settling it" % TRY_H)
            try:
                d = run_instances(region, subnet, client_token(rec["token_seed"], region, subnet), ud_path, tmp)
            except RuntimeError as e:
                code = error_code(e)
                if code not in CAPACITY_CODES:
                    raise
                misses.append("%s:%s" % (az, code))
                if code == "VcpuLimitExceeded":          # a quota of the whole region
                    break
                continue
            inst = ((d or {}).get("Instances") or [{}])[0]
            if not inst.get("InstanceId"):
                raise RuntimeError("RunInstances answered without an instance id")
            return inst, region, misses
    return None, None, misses


def terminate_cmd(region, iid):
    return "aws ec2 terminate-instances --region %s --instance-ids %s --profile %s" % (region, iid, caller_profile())


def submit(job, prov, ud, facts, regions):
    """SPENDS. main() holds the lock. The submit entry and the record, the upload, then the record as in_flight and
    the note, then RunInstances, then the answer. Each is on disk before the next."""
    fail = history_problems(load_launches())             # read again under the lock
    if fail:
        refuse(*fail)
    head = lock_text()
    if head is None or not lock_is_bare():
        refuse("submit() runs only while main() holds a fresh %s/launch.lock" % LOCAL)
    rec = launch_record(prov, facts, add_submit(prov["git_commit"], facts), regions)
    save_record(rec)
    for name in JOB_FILES:
        rc, _, err = s3("cp", str(job.parent / name), s3_uri(name))
        if rc != 0:
            refuse("upload failed for %s: %s" % (name, err[-300:]))
    rec.update(outcome="in_flight", why=None, recorded_utc=_utc())
    save_record(rec)
    write_lock(head + inflight_note(rec))
    inst = None
    try:
        with tempfile.TemporaryDirectory(prefix="j5_launch_") as td:
            inst, region, misses = launch_one(rec, ud, td)
        if inst is None:
            rec.update(outcome="no_capacity", why=", ".join(misses))
        else:
            rec.update(outcome="started", why=", ".join(misses) or None, instance_id=inst["InstanceId"],
                       region=region, ami=REGIONS[region]["ami"], submitted_utc=_utc())
        save_record(rec)
        write_lock(head)
    except BaseException as e:
        # The record and the note stay. Whatever this handler manages to add, they already block the next --submit.
        got = " RunInstances had answered with %s." % inst["InstanceId"] if inst else ""
        line = "STOPPED %s: %s: %s.%s" % (_utc(), type(e).__name__, redact(e).replace("\n", " ")[:300], got)
        try:
            write_lock(line + "\n", append=True)
        except OSError:
            pass
        say("%s\nAn instance may be running. Run --status now: it looks the launch up." % line)
        raise
    if rec["outcome"] == "no_capacity":
        say("NOT LAUNCHED: no capacity (%s). No instance started and nothing was spent, so --submit can run again "
            "later." % rec["why"])
        return 1
    say("LAUNCHED %s: %s in %s (%s, on-demand)" % (RUN_ID, inst["InstanceId"], rec["region"], ITYPE))
    if misses:
        say("  capacity misses before it: %s" % rec["why"])
    say("  it must be down by %s, and by then costs at most USD %.2f"
        % (_utc(_now() + timedelta(hours=WORST_H)), CEILING_USD))
    say("  the watch started before this looks 15.5 min after the launch, 5 min later if anything is off, then every "
        "8 min, until the instance is down and its hours are final. Then --collect")
    say("  if the second look still shows no sign of the shutdown timer, or to end it by hand: %s"
        % terminate_cmd(rec["region"], inst["InstanceId"]))
    return 0


# ------------------------------------------------------------------------------------------
# settling a launch whose answer was lost
def trail_starts(rec, region):
    """Instance ids of successful RunInstances events in CloudTrail that carry one of the record's client tokens."""
    since = _parse_utc(rec["recorded_utc"]) - timedelta(hours=TRAIL_SLACK_H)
    d = aws(region, "cloudtrail", "lookup-events", "--lookup-attributes",
            "AttributeKey=EventName,AttributeValue=RunInstances", "--start-time", _utc(since))
    out, mine = [], tokens(rec, region)
    for e in (d or {}).get("Events") or []:
        raw = e.get("CloudTrailEvent") or ""
        if not any(t in raw for t in mine):
            continue
        ev = json.loads(raw)
        if not ev.get("errorCode"):
            items = ((ev.get("responseElements") or {}).get("instancesSet") or {}).get("items") or []
            out += [(i.get("instanceId"), ev.get("eventTime")) for i in items] or [(None, ev.get("eventTime"))]
    return out


def settles_at(rec):
    """SETTLE_H after the later of the launch record and the lock's last STOPPED line. A PC that slept can end a
    RunInstances call hours after the record, and EC2 needs its hour from there."""
    times = [_parse_utc(t) for t in [rec["recorded_utc"]] + re.findall(r"(?m)^STOPPED (\S+?Z): ", lock_text() or "")]
    return max(t for t in times if t is not None) + timedelta(hours=SETTLE_H)


def look_up(rec):
    """(kind, detail) for an in_flight record: ("found", {instance fields}), ("nothing", evidence) or ("unknown",
    why). Read-only. "nothing" needs settles_at() to be past and an empty answer from EC2, S3 and CloudTrail."""
    found = []
    try:
        for region in rec["regions"]:
            for i in _instances(aws(region, "ec2", "describe-instances", "--filters",
                                    "Name=client-token,Values=%s" % ",".join(tokens(rec, region)))):
                found.append({"instance_id": i["InstanceId"], "region": region, "ami": i.get("ImageId"),
                              "submitted_utc": i.get("LaunchTime")})
        if len(found) > 1:
            return "unknown", "%d instances carry this attempt's tokens: %s" % (
                len(found), "; ".join(terminate_cmd(f["region"], f["instance_id"]) for f in found))
        if found:
            return "found", found[0]
        if _now() < settles_at(rec):
            return "unknown", "EC2 lists no instance with its tokens yet. Run --status again after %s" % _utc(
                settles_at(rec))
        for region in rec["regions"]:
            for iid, t in trail_starts(rec, region):
                if iid:
                    return "found", {"instance_id": iid, "region": region, "ami": REGIONS[region]["ami"],
                                     "submitted_utc": t}
                return "unknown", "CloudTrail shows a start in %s without an instance id" % region
        wrote = sorted(s3_names() & set(INSTANCE_WRITES))
    except (RuntimeError, KeyError, TypeError, ValueError, AttributeError) as e:
        return "unknown", "a lookup failed: %s" % str(e)[:300]
    if wrote:
        return "unknown", "S3 holds %s, so an instance ran, but nothing names it. Take this to the author" % (
            ", ".join(wrote))
    return "nothing", "EC2, CloudTrail and S3 showed nothing at %s" % _utc()


def settle(rec):
    """Look up an in_flight record and, once no --submit can still be running, write the answer and clear the lock.
    A --submit is over when its lock is gone, when the lock says STOPPED, or after SETTLE_H."""
    kind, got = look_up(rec)
    text = lock_text()
    over = text is None or "\nSTOPPED " in text or _age_h(rec) >= SETTLE_H
    if kind == "unknown":
        say("attempt %d: still unknown. %s" % (rec["n"], got))
        return
    if kind == "found":
        say("attempt %d: found instance %s in %s" % (rec["n"], got["instance_id"], got["region"]))
        rec.update(got, outcome="started", why="found by --status at %s" % _utc())
    else:
        say("attempt %d: no instance ever started. %s" % (rec["n"], got))
        rec.update(outcome="none_started", why=got)
    if not over:
        say("  not written yet: a --submit may still be running (%s/launch.lock). Run --status again" % LOCAL)
        return
    save_record(rec)
    if text is not None:
        LOCK.unlink()
    say("  written to %s/launches.json" % LOCAL)


# ------------------------------------------------------------------------------------------
# status and hours
_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")


def older(info, hours):
    """The instance was launched at least this long ago."""
    return info["launch"] is not None and _now() - info["launch"] >= timedelta(hours=hours)


def instance_info(rec):
    """{"state", "launch", "end", "missing"}. A NotFound or an empty answer can be wrong for a live instance, so it
    reads as unknown and missing, and as gone only once the instance's worst hours have passed. run_state() can show
    earlier that a missing one ended."""
    info = {"state": "unknown", "launch": _parse_utc(rec.get("submitted_utc")), "end": None, "missing": False}
    try:
        got = _instances(aws(rec["region"], "ec2", "describe-instances", "--instance-ids", rec["instance_id"]))
        info["missing"] = not got
        if got:
            info["state"] = got[0]["State"]["Name"]
            info["launch"] = _parse_utc(got[0].get("LaunchTime")) or info["launch"]
            m = _GMT.search(got[0].get("StateTransitionReason") or "")
            if m and info["state"] in ENDED:
                info["end"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except RuntimeError as e:
        info["missing"] = error_code(e) == "InvalidInstanceID.NotFound"
    except (KeyError, TypeError, AttributeError):
        pass
    if info["missing"] and older(info, WORST_H):
        info["state"] = "gone"
    return info


def measure_hours(rec, info, prev, now=None):
    """{instance id: {"hours", "final"}} for the one instance, FR-1b's rule: launch to EC2's own end time; for an
    ended instance with no end time, a bound of at most WORST_H; for a live one, launch to now."""
    iid, old = rec["instance_id"], prev.get(rec["instance_id"]) or {}
    if old.get("final") or info["state"] == "unknown" or info["launch"] is None:
        return {iid: old} if old else {}
    h = ((now or _now()) - info["launch"]).total_seconds() / 3600.0
    if info["end"] is not None:
        h, final = (info["end"] - info["launch"]).total_seconds() / 3600.0, True
    elif info["state"] in ENDED:
        h, final = max(min(h, WORST_H), float(old.get("hours") or 0.0)), True
    else:
        final = False
    return {iid: {"hours": round(max(h, 0.0), 4), "final": final}}


def record_hours(rec, info):
    """The instance's entry of instance_hours.json, merged by e1b_registry's one writer. Once it's final,
    instance_hours_source.json says where it came from: "end", "bound" or "unknown". The registry never changes a
    final entry, so when EC2 shows the instance again after a bound, the bound is taken out and it's measured anew."""
    iid, before = rec["instance_id"], R.load_instance_hours(INSTANCE_HOURS)
    try:
        sources = json.loads(HOURS_SOURCE.read_text(encoding="ascii"))
    except OSError:
        sources = {}
    old = before.get(iid) or {}
    if old.get("final") and (sources.get(iid) or {}).get("source") == "bound" and (
            info["end"] is not None or info["state"] not in ENDED + ("unknown",)):
        say("NOTE: EC2 shows the instance again, so its hours, which were only a bound, are measured anew")
        old = {}
        write_json(INSTANCE_HOURS, {k: v for k, v in before.items() if k != iid})
    entry = R.update_instance_hours(lambda prev: measure_hours(rec, info, prev), INSTANCE_HOURS).get(iid)
    if not entry or not entry["final"]:
        return entry
    if iid not in sources or not old.get("final"):
        src = {"source": "unknown" if old.get("final") else "end" if info["end"] is not None else "bound",
               "hours": entry["hours"]}
        if src["source"] == "bound":
            src["lower_hours"] = float(old.get("hours") or 0.0)
        write_json(HOURS_SOURCE, dict(sources, **{iid: src}))
    return entry


def parse_status(text):
    """status.json's four fields, or None when it isn't this run's."""
    try:
        d = json.loads(text)
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("run_id") != RUN_ID:
        return None
    st = {k: d.get(k) for k in ("run_id", "step", "rc", "ts")}
    ok = (st["step"] is None or type(st["step"]) is int) and (st["rc"] is None or type(st["rc"]) in (int, str))
    return st if ok else None


def started_record():
    return next((r for r in load_launches() if r.get("outcome") == "started" and r.get("instance_id")), None)


def run_state(rec):
    """The instance state first, then status.json, so a down instance has uploaded all it ever will."""
    info = instance_info(rec)
    rc, text, _ = s3("cp", s3_uri("status.json"), "-")
    st = parse_status(text) if rc == 0 else None
    st = st or {"run_id": RUN_ID, "step": None, "rc": None, "ts": None}
    if info["missing"] and info["state"] == "unknown" and (
            (R.load_instance_hours(INSTANCE_HOURS).get(rec["instance_id"]) or {}).get("final")
            or st["rc"] is not None and older(info, SETTLE_H)):
        info["state"] = "gone"                          # a final rc is the last thing the instance uploads
    hours = record_hours(rec, info)
    lost = st["rc"] is None and info["state"] in ENDED and bool(hours) and hours["final"]
    return {"info": info, "state": info["state"], "st": st, "lost": lost, "hours": hours}


def print_status():
    for r in load_launches():
        if r.get("outcome") == "in_flight":
            settle(r)
        elif r.get("outcome") in NOT_A_LAUNCH:
            say("attempt %s: %s (%s)" % (r.get("n"), r["outcome"], r.get("why")))
    rec = started_record()
    if rec is None:
        say("no instance on record (%s/launches.json)" % LOCAL)
        return 0
    x = run_state(rec)
    st, hours = x["st"], x["hours"]
    say("%s  %s  %s  %s  last group %s  rc %s  at %s" % (
        RUN_ID, rec["instance_id"], rec["region"], x["state"], "-" if st["step"] is None else st["step"],
        "LOST" if x["lost"] else "-" if st["rc"] is None else st["rc"], st["ts"] or "-"))
    if hours:
        say("hours %.2f (%s), about USD %.2f" % (hours["hours"], "final" if hours["final"] else "so far",
                                                 hours["hours"] * ALL_IN_USD_H))
    if x["info"]["missing"] and x["state"] == "unknown":
        say("EC2 doesn't list the instance. One answer like that can be wrong, so nothing is settled until its final "
            "rc is in S3, or until %.2f h after the launch. Run --status again" % WORST_H)
    up = x["info"]["launch"] and _now() - x["info"]["launch"] > timedelta(hours=WORST_H)
    if x["state"] not in ENDED + ("shutting-down",) and up:
        say("WARNING: the instance is up past %.2f h, so its timers failed and it costs more than the yes covers. "
            "End it: %s" % (WORST_H, terminate_cmd(rec["region"], rec["instance_id"])))
    if x["state"] in ENDED:
        say("the instance is down: --collect takes the run's files")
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


def download(x):
    """-> ({name: bytes}, the names in S3) of what the instance wrote."""
    got = {}
    with tempfile.TemporaryDirectory(prefix="j5_collect_") as td:
        have = s3_names() & set(INSTANCE_WRITES)
        if x["st"]["ts"] and "status.json" not in have:
            refuse("the listing of %s/ lacks the status.json just read. Run --collect again" % S3_KEY)
        for name in sorted(have):
            dest = Path(td) / name
            rc, _, err = s3("cp", s3_uri(name), str(dest))
            if rc != 0 or not dest.is_file():
                refuse("%s is in S3 but didn't download: %s" % (name, err[-200:]), "nothing was copied")
            got[name] = dest.read_bytes()
    return got, have


def collected_rc():
    """The rc in the status copy that --collect left, or None."""
    try:
        st = json.loads((RUNS_DIR / "status" / (RUN_ID + ".json")).read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    return st.get("rc") if isinstance(st, dict) else None


def collect():
    """The run's files to runs/j5/sample/, once the instance is down, so no upload can still be on its way. Each is
    checked against the instance's manifest first, and one that doesn't match means nothing is copied. The result is
    never read here: its hash is compared and its bytes are copied. Copies made while the run read as lost are
    replaced once S3 holds more. No others ever are."""
    if not git_ignores("%s/%s.json" % (LOCAL, RUN_ID)):
        refuse("git doesn't ignore %s/, where the scores go" % LOCAL)
    rec = started_record()
    if rec is None:
        refuse("no launched run on record. Run --status first if an attempt is in flight")
    x = run_state(rec)
    rc = "lost" if x["lost"] else x["st"]["rc"]
    if x["state"] not in ENDED or rc is None:
        refuse("the instance isn't down yet, or its hours aren't final: state %s, rc %s. It powers off by itself "
               "after the run" % (x["state"], x["st"]["rc"]))
    got, have = download(x)
    listed = read_manifest(got["MANIFEST.sha256"]) if "MANIFEST.sha256" in got else {}
    fail, notes = [], []
    if listed is None:
        refuse("the instance's MANIFEST.sha256 doesn't read", "nothing was copied")
    for name in ("result.json", "job.log"):
        if name in got and name not in listed:
            fail.append("%s isn't in the instance's manifest" % name)
        elif name in got and _sha(got[name]) != listed[name]:
            fail.append("%s doesn't have the SHA-256 the instance recorded" % name)
    if fail:
        refuse(*(fail + ["nothing was copied"]))
    if "boot.log" in got and _sha(got["boot.log"]) != listed.get("boot.log"):
        notes.append("NOTE: boot.log isn't the copy the instance's manifest lists. The last upload was cut off")
    if "result.json" in listed and "result.json" not in have:
        notes.append("NOTE: the instance's manifest lists a result that never got to S3")
    status_copy = dict(x["st"], rc=rc, s3_result_json="present" if "result.json" in have else "absent",
                       s3_job_log="present" if "job.log" in have else "absent")
    local = {RUN_ID + ".json": got.get("result.json"), "logs/%s.log" % RUN_ID: got.get("job.log"),
             "logs/%s.boot.log" % RUN_ID: got.get("boot.log"),
             "logs/%s.instance.sha256" % RUN_ID: got.get("MANIFEST.sha256"),
             "status/%s.json" % RUN_ID: (json.dumps(status_copy, indent=1) + "\n").encode("ascii")}
    for name, data in local.items():
        f = RUNS_DIR / name
        if data is not None and f.exists() and f.read_bytes() != data:
            fail.append("%s/%s was collected before with other bytes; it's left as it is" % (LOCAL, name))
    if fail and collected_rc() != "lost":
        refuse(*fail)
    if fail:
        notes.append("NOTE: the run was collected with rc lost, and S3 holds more of it now. The copies are replaced")
    for name, data in local.items():
        if data is not None:
            write_synced(RUNS_DIR / name, data)
    man = {n: _sha(d) for n, d in local.items() if d is not None and not n.endswith(".boot.log")}
    write_synced(RUNS_DIR / "MANIFEST.sha256", "".join("%s  %s\n" % (man[n], n) for n in sorted(man)).encode("ascii"))
    for name, data in local.items():                     # read back from disk
        f = RUNS_DIR / name
        if data is not None and (not f.is_file() or f.read_bytes() != data):
            refuse("%s/%s on disk isn't what was downloaded" % (LOCAL, name))
        say("%-7s  %s/%s" % ("missing" if data is None else "ok", LOCAL, name))
    for line in notes:
        say(line)
    finished, there = type(rc) is int and rc == 0, "result.json" in have
    if finished and there:
        say("rc 0. Next: python -B %s/export_stage3.py" % LANE)
        return 0
    say("rc %s: the run didn't finish" % rc if finished == there else
        "AMBIGUOUS: rc %s and %s result in S3" % (rc, "a" if there else "no"))
    say("the job's one launch is used. Its logs are in %s/logs/. What follows is the author's call" % LOCAL)
    return 1


# ------------------------------------------------------------------------------------------
def print_plan(show_userdata=False):
    """Constants only: no AWS, no git, no bake."""
    n = SJ.MAX_TASKS
    say("J5 stages 2 and 3: one job, %s, on one on-demand %s (1x L40S, %d vCPUs)" % (RUN_ID, ITYPE, VCPUS))
    say("  samples   %d tasks x %d seeds x %d groups x %d = %s completions, %d tokens at most, each with its J05"
        % (n, SJ.SEEDS_PER_TASK, SJ.GROUPS_PER_SEED, SJ.GEN, format(n * PER_TASK, ","), SJ.MAXTOK))
    say("            (%d to %d tasks, as the selection gives; seeds %d to %d for %d)"
        % (SJ.MIN_TASKS, SJ.MAX_TASKS, SJ.FIRST_SEED, SJ.FIRST_SEED + SJ.SEEDS_PER_TASK * n - 1, n))
    for m in MODEL_FILES:
        say("  model     %s at %s" % (m["repo"], m["revision"]))
        say("            at most %d files, %s bytes; %s is %s" % (
            m["files"], format(m["bytes"], ","), m["largest_file"], format(m["largest_bytes"], ",")))
    say("  regions   %s, every subnet in order until one has capacity" % ", then ".join(REGION_ORDER))
    say("  files     S3 %s/, then %s/ here" % (S3_KEY, LOCAL))
    say("timers")
    say("  run timer %d min; stall watchdog %d min; shutdown timer %d + %d = %d min from boot; boot slack %d min"
        % (PER_RUN_MIN, STALL_MIN, PER_RUN_MIN, BACKSTOP_PAD_MIN, PER_RUN_MIN + BACKSTOP_PAD_MIN, BOOT_SLACK_MIN))
    say("cost, at USD %.6f/h all-in (list USD %.3f, %d GB gp3, one IPv4 address)"
        % (ALL_IN_USD_H, LIST_USD_H, VOLUME_GB))
    say("  expected  %.2f h, USD %.2f: --fit's projection for the selected tasks, margin included"
        % (EXPECTED_H, EXPECTED_H * ALL_IN_USD_H))
    say("            (%.2f h, USD %.2f, in J5's plan, which leaves out the hidden tests' time)"
        % (PLAN_H, PLAN_H * ALL_IN_USD_H))
    say("  at most   (%d + %d + %d) min = %.2f h, USD %.4f, under the ceiling of USD %.2f"
        % (PER_RUN_MIN, BACKSTOP_PAD_MIN, BOOT_SLACK_MIN, WORST_H, WORST_USD, CEILING_USD))
    say("launches once. A capacity miss in every subnet starts nothing and costs nothing")
    if show_userdata:
        say("----- user data (the job's hash is filled at the bake) -----\n%s-----" % render("<job.py's SHA-256>"))


MODES = ("--plan", "--submit", "--status", "--collect", "--fit")
VALUED = ("--commit", "--region", "--pinned", "--fit", "--fit-b2", "--selection")
FLAGS = ("--plan", "--submit", "--status", "--collect", "--allow-root", "--show-userdata")
USAGE = ("usage: launch_j5_sample.py --plan [--show-userdata]\n"
         "       launch_j5_sample.py --commit C [--submit] [--allow-root] [--region R] [--pinned DIR]\n"
         "       launch_j5_sample.py --status|--collect [--allow-root]\n"
         "       launch_j5_sample.py --fit SCREEN_RESULT.json --selection SELECTION.json [--fit-b2 RESULT_B2.json]")


def parse_args(argv):
    opts, rest = {}, list(argv)
    while rest:
        a = rest.pop(0)
        name, eq, value = a.partition("=")
        if name in VALUED and not eq and rest and not rest[0].startswith("--"):
            value = rest.pop(0)
        if name in opts or not (name in VALUED and value or a in FLAGS):
            raise SystemExit("bad argument %s\n%s" % (redact(a), USAGE))
        opts[name] = value if name in VALUED else True
    modes = [m for m in MODES if m in opts]
    allowed = {"--plan": {"--show-userdata"}, "--status": {"--allow-root"}, "--collect": {"--allow-root"},
               "--fit": {"--selection", "--fit-b2"}}.get(modes[0] if modes else None,
                                             {"--commit", "--region", "--allow-root", "--pinned"})
    if len(modes) > 1 or set(opts) - set(modes) - allowed:
        raise SystemExit("those options don't go together\n%s" % USAGE)
    if modes in ([], ["--submit"]) and "--commit" not in opts:
        raise SystemExit("the dry run and --submit need --commit C\n%s" % USAGE)
    if modes == ["--fit"] and "--selection" not in opts:
        raise SystemExit("--fit needs --selection\n%s" % USAGE)
    if opts.get("--region", REGION_ORDER[0]) not in REGIONS:
        raise SystemExit("--region is one of %s" % ", ".join(REGIONS))
    return (modes[0] if modes else "--dry-run"), opts


def allow_root(paying):
    """--allow-root counts only with the author's words at HEAD. -> why it's refused, or None."""
    appr, why = approvals_at_head()
    why = why or root_problem(appr)
    if why and paying:
        refuse("--allow-root: %s" % why)
    _CALLER["allow_root"] = why is None
    return why


def launch(opts):
    """The dry run, or with --submit the launch."""
    submitting = "--submit" in opts
    regions = [opts["--region"]] if "--region" in opts else list(REGION_ORDER)
    sha = resolve(opts["--commit"])
    if sha is None:
        refuse("commit %r is unknown" % opts["--commit"])
    print_plan()
    fail, note, facts = local_problems(sha, opts.get("--pinned", PINNED_DIR))
    if not submitting and LOCK.exists():
        fail.append("%s/launch.lock exists: a --submit is running, or one stopped. Run --status" % LOCAL)
    if "--allow-root" in opts:
        why = allow_root(paying=False)
        if why:
            fail.append("--allow-root: %s" % why)
    with tempfile.TemporaryDirectory(prefix="j5_bake_") as td:
        job = ud = None
        if facts.get("tasks"):
            try:
                job, prov = bake(sha, facts, td)
                ud = Path(td) / "userdata.sh"
                ud.write_bytes(render(prov["job_sha256"]).encode("ascii"))
                note.append("baked job.py: %d bytes, SHA-256 %s" % (job.stat().st_size, prov["job_sha256"]))
            except Exception as e:             # whatever it is, there's no job to launch
                fail.append("the bake: %s: %s" % (type(e).__name__, e))
        else:
            note.append("nothing was baked: the pins and the selection have to hold first")
        usable = []
        if fail or ud is None:
            note.append("AWS checks not run: no AWS call is made until the local checks pass")
        else:
            fail, more, usable = aws_problems(regions, ud, load_launches(), load_submits())
            note += more
        say("checks")
        for n in note:
            say("  %s" % n)
        if submitting and (fail or ud is None):
            refuse(*(fail or ["there's no job to launch"]))
        if submitting:
            return submit(job, prov, ud, facts, usable)
        for f in fail:
            say("  --submit would REFUSE: %s" % f)
    say("DRY RUN: nothing was uploaded, launched or recorded. %s"
        % ("--submit would refuse, for the %d reason(s) above" % len(fail) if fail else "Every check passes"))
    return 1 if fail else 0


def run(mode, opts):
    if mode == "--plan":
        print_plan("--show-userdata" in opts)
        return 0
    if mode == "--fit":
        return print_fit(opts["--fit"], opts["--selection"], opts.get("--fit-b2"))
    if mode in ("--status", "--collect"):
        if "--allow-root" in opts:
            allow_root(paying=True)
        return print_status() if mode == "--status" else collect()
    if mode == "--dry-run":
        return launch(opts)
    acquire_lock()
    try:
        return launch(opts)
    finally:
        if lock_is_bare():              # a note in the lock means an answer is missing: it stays, and blocks
            LOCK.unlink()


def main(argv):
    """No traceback gets out, since one would hold local paths and could quote a value. A refusal and this file's own
    errors are printed redacted, and of anything else only the type."""
    mode, opts = parse_args(argv)
    _CALLER.update(kind=None, allow_root=False)
    try:
        return run(mode, opts)
    except SystemExit as e:                             # refuse(), or e1b_registry's own stop, which names a path
        raise SystemExit(redact(e.code) if isinstance(e.code, str) else e.code) from None
    except KeyboardInterrupt:
        say("STOPPED by hand")
    except Exception as e:
        say("STOPPED: %s" % e if type(e) is RuntimeError else "FAILED: %s" % type(e).__name__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
