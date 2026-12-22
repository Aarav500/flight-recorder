"""J5 SCREEN, BATCH 2, ON AWS EC2: one run on one on-demand g6e.xlarge (1x L40S) that ends itself. ASCII only.
It's batch 1's frozen experiments/j5_screen/launch_j5_screen.py with the lines diffcheck.py lists changed. COST.md,
where this file names it, is in that folder. A PRESPEC.md section is this folder's, or that plan's if this one has
none with the number.

WHAT
  Launches J5's second screen (stage 1c, batch 2) once: 1,536 base-policy completions, no judge, no training. It has
  its own run id, S3 prefix, local folder, lock and launch records, and never opens batch 1's. It follows
  experiments/fr1b_benign_degrade/launch_fr1b_aws.py (the lock's IN FLIGHT note, the client token, the caller check)
  and scripts/launch_e1b_aws.py (the instance and its timers), cut down to one run. Neither is imported or edited.
  bake_screen.py builds the job from a named commit. E1b's launcher is parsed, never run, for the bucket, regions,
  AMIs, subnets, instance profile and capacity codes, so this file repeats none of them.

MODES
  --plan                       Nothing is contacted: no AWS call, no git, no bake. Prints run, seeds, timers, cost.
  --commit=SHA                 The dry run: every local check, a bake into a temp folder and, only when those pass,
                               read-only AWS checks. Exit 1 when --submit would refuse. --region=R keeps one region.
  --commit=SHA --submit        SPENDS. The same checks, then the upload and the one launch.
  --walk                       Prints the walk table PRESPEC.md 2.6 must hold for the pinned pool, and whether it
                               does. Once selection_combined.json is there, it also checks that the record is in
                               that walk and starts from batch 1's pinned one. Files here only: no AWS call, no git.
                               Exit 1 when either is off.
  --status                     Instance state, groups done, rc and hours. Settles a launch whose answer was lost, and
                               warns when an instance is up and nothing shows its shutdown timer was set.
  --collect                    Once the instance is down: copies the result or the stop record, the logs and the
                               status to runs/j5/screen_b2/, checked against the instance's SHA-256 manifest. Then
                               it prints the eligibility.py command for the combined record, with --walk before it
                               and after it. It refuses to when 2.6's table or batch 1's record is off here.
  Options: --allow-root for the account root login (it needs approvals.json's caller_root cell); --show-userdata with
  --plan or the dry run. The caller is the profile AWS_PROFILE names. Every printed line goes through redact(), and no
  completion, score or rate is ever printed.

IT REFUSES TO SPEND UNLESS
  * PRESPEC.md at HEAD isn't a draft, PRESPEC.sha256 binds it, PRESPEC.md.ots stamps that hash, and --commit holds the
    same PRESPEC.md;
  * every file in PRESPEC.md 2.10's table has its hash there at --commit and in the working tree, and every .py file
    of this folder at --commit has a row;
  * the pool's pin is set, the pool at --commit and at HEAD has that hash, and its receipt j5_tasks_b2.py.ots at HEAD
    stamps it;
  * the walk table in PRESPEC.md 2.6 is the pinned pool's walk, by batch 1's frozen eligibility.py, and no name in
    the pool is in batch 1's, which that script would refuse only after the launch;
  * batch 1's selection record at HEAD has SELECTION_SHA256 and a receipt that stamps it. Only its bytes are hashed;
  * approvals.json at HEAD holds the author's dated, quoted words and USD 7.04, both as in PRESPEC.md section 7's row,
    and the model files are the ones he was told of. Batch 1's words don't cover this batch: each cell needed has
    the question he answered, which names this run, and for the screen both amounts, and its words are dated from the
    day batch 1's selection was committed to today and aren't batch 1's sentence;
  * no launch was made before. An attempt that stopped before RunInstances doesn't count, nor one where every subnet
    answered a capacity code, nor one --status showed never started an instance. An instance that did start counts,
    even if EC2 ended it at once;
  * the timers bound the cost at or under USD 7.04, and git ignores runs/j5/, where the completions go;
  * the caller is in the bucket's account, and a root caller has --allow-root and consent words that cover this run;
  * the G and VT on-demand quota of a region has room for 4 more vCPUs, counting every live instance there;
  * the instance role reaches the run's prefix, no instance wrote there before, a launch record here accounts for
    everything there, no unrecorded J5 instance is up, the AMI is available, and RunInstances --dry-run passes.

HOW THE INSTANCE ENDS (PRESPEC.md section 5)
  The user data's first command is `shutdown -h +210`, and shutdown terminates the instance. The run timer stops the
  job at 180 min, a job with no new group for 45 min is stopped, and every exit of the user data uploads what there is
  and powers off. If that first command fails, the user data starts no job, says so in S3 and powers off. A reboot
  clears the shutdown timer, so a per-boot script (as in the K-judge launcher) powers off at any later boot. 180 + 30
  + 15 min of boot slack is 3.75 h: USD 7.04 all-in.
  ONE CASE HAS NO TIMER, and USD 7.04 doesn't bound it: an instance whose user data never starts, or that can't power
  itself off. The user data uploads status.json only after the shutdown timer is set. So --status warns about an
  instance that's still up 15 min after its launch with no status.json in S3, and about one up past 3.75 h, and prints
  the command that ends it. Somebody has to run --status for that: the first time 15 to 30 min after the launch.

WHAT'S WRITTEN BEFORE RUNINSTANCES
  runs/j5/screen_b2/launches.json gets the launch record before the uploads, with outcome "not_launched". So a job
  file in S3 with no record here means another copy of this folder may have launched, and --submit refuses. After the
  uploads the outcome becomes "in_flight" and launch.lock gets an IN FLIGHT note, both flushed to disk. Each region
  and subnet has its own ClientToken, made from the record's token_seed. So a lost answer, a kill or a crash leaves a
  record that blocks every later --submit until --status settles it: it looks for an instance with one of the tokens,
  and it calls the launch never started only an hour after the record and after the last call ended, when EC2, S3 and
  CloudTrail all show nothing. --status also clears a note left by a --submit that died after its record was final.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. This covers the choices FR made here: refusing until batch 1's selection is committed, what a cell's
question has to name and which days its words can have, holding back the eligibility.py command when the walk or batch
1's record is off, refusing until git ignores runs/j5/, counting a launch that --status shows never started as no
launch, counting an instance that EC2 ended at once as the launch, collecting only once the instance is down, the
instance's manifest, the job's hash check on the instance, the per-boot power-off, and the power-off when the shutdown
timer can't be set.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True        # before any local import: leave no cache beside the frozen files

import ast  # noqa: E402
import fnmatch  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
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
sys.path.insert(0, str(HERE))
import bake_screen as B  # noqa: E402  bake(), run_id(), RUN_ARGS, UV_VERSION, E1b's pins, the pool's path
import screen_job as SJ  # noqa: E402  the fixed values: the pool's hash, seeds, candidate count, policy, RESULT_PATH

E1B_LAUNCHER = "scripts/launch_e1b_aws.py"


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

STAGE = "screen_b2"
RUN_ID = B.run_id(STAGE)                      # j5screen_screen_b2
S3_KEY = "e1/j5/%s/%s" % (STAGE, RUN_ID)      # under e1/, the instance role's prefix
N_GROUPS = SJ.N_CANDIDATES * len(SJ.SEEDS)

RUNS_DIR = ROOT / "runs" / "j5" / STAGE
LAUNCHES = RUNS_DIR / "launches.json"
INSTANCE_HOURS = RUNS_DIR / "instance_hours.json"
LOCK = RUNS_DIR / "launch.lock"
LOCAL = "runs/j5/screen_b2"                   # how messages name RUNS_DIR

LANE = "experiments/j5_screen_b2"
LAUNCHER = LANE + "/launch_j5_screen.py"
PRESPEC_PATH = LANE + "/PRESPEC.md"
PRESPEC_SHA_PATH = LANE + "/PRESPEC.sha256"
PRESPEC_RECEIPT = PRESPEC_PATH + ".ots"
APPROVALS_PATH = LANE + "/approvals.json"
POOL_RECEIPT = B.POOL_PATH + ".ots"
MUST_BIND = ("screen_job.py", "bake_screen.py", "launch_j5_screen.py", "diffcheck.py")    # rows 2.10 must have
# Batch 1's eligibility.py reads this batch too, unchanged, with batch 1's screen_job.py beside it. The hashes are
# those of batch 1's PRESPEC.md 2.10.
FROZEN_LANE = HERE.parent / "j5_screen"
FROZEN_SHA256 = {"eligibility.py": "890cc2314251dca93740d3ee3fe3340b056d0df5ce4cf34d2881f9cd9d03cb96",
                 "screen_job.py": "f5084d652b3e7b8623d87e5bab3a70954a6bb4cdd2bfdc2a640e10bd6017b0ca"}
COMBINED = LANE + "/selection_combined.json"  # where the command --collect prints writes the combined record

# The instance and its price. The all-in rate is g6e.xlarge's list price (experiments/e1b_registry.py:38) plus 100 GB
# of gp3 at USD 0.08 a GB-month over 720 h and a public IPv4 address at USD 0.005/h.
ITYPE, VCPUS = "g6e.xlarge", 4
VOLUME_GB = 100
LIST_USD_H = 1.861
ALL_IN_USD_H = LIST_USD_H + VOLUME_GB * 0.08 / 720 + 0.005
CEILING_USD = 7.04
EXPECTED_H = 0.743                            # PRESPEC.md section 7
EXPECTED_USD, SLOW_USD = 1.40, 1.56           # all-in, rounded up to a cent; the second if the run is slow
QUOTA_CODE = "L-DB2E81BA"                     # EC2 "Running On-Demand G and VT instances", in vCPUs, per region
# What the author was told the instance pulls (the Hub's public listing of the pinned revision, 2026-12-22).
MODEL_FILES = {"repo": SJ.POLICY, "revision": SJ.POLICY_REVISION, "files": 10, "bytes": 3098972223,
               "largest_file": "model.safetensors", "largest_bytes": 3087467144}
# What this launch waits for: batch 1's selection record, committed and stamped. Its bytes are hashed, never parsed,
# and nothing in it is printed.
SELECTION_PATH = "experiments/j5_selection/selection.json"
SELECTION_SHA256 = "63bb9eb22b89d38ed920268ddd284c6e1775c47585ea0e2edc66844c4d4c36b8"
# The author's yes to this batch: what each cell's question names, the first day the words can have, which is the day
# batch 1's selection was committed, and what they can't be. Batch 1's sentence is written out here, so none of its
# records is read for it.
QUESTION_NAMES = {STAGE: (RUN_ID, "%.2f" % EXPECTED_USD, "%.2f" % CEILING_USD), "model_files": (RUN_ID, SJ.POLICY),
                  "caller_root": (RUN_ID, "root")}
FIRST_DAY = "2026-12-22"
BATCH_1_WORDS = "yes, run J5's screen on AWS"

# Timers: E1b's (scripts/launch_e1b_aws.py:172-181; a test holds them equal).
PER_RUN_MIN = 180            # the run timer
KILL_AFTER_S = 120           # SIGKILL this long after the timer's SIGTERM
STALL_MIN = 45               # the watchdog: no new group for this long
BACKSTOP_PAD_MIN = 30        # shutdown timer = run timer + this
BOOT_SLACK_MIN = 15          # launch to the shutdown timer being set
TICK_S, PUSH_S = 60, 300     # watchdog tick; status.json upload
GRACE_S = 30                 # on a signal, how long the job has to end before its process group is killed
WORST_H = (PER_RUN_MIN + BACKSTOP_PAD_MIN + BOOT_SLACK_MIN) / 60.0
WORST_USD = WORST_H * ALL_IN_USD_H
WORKDIR = "/opt/j5"
PER_BOOT_STOP = "/var/lib/cloud/scripts/per-boot/j5-stop.sh"
USERDATA_MAX = 16384         # EC2's limit on raw user data, in bytes
CALL_TIMEOUT_S = 240         # one aws or git call; a call that runs out has an unknown outcome

PROJECT_TAG = "flight-recorder-j5"
LIVE_STATES = ("pending", "running", "stopping", "shutting-down")
ENDED = ("terminated", "stopped", "gone")
TRY_H = 0.75                 # --submit starts no RunInstances call later than this after its record
SETTLE_H = 1.0               # this long after the record and the last call, EC2 and CloudTrail show what it started
TRAIL_SLACK_H = 1.0          # the CloudTrail lookup starts this long before the record, for clock error
INSTANCE_WRITES = ("status.json", "boot.log", "MANIFEST.sha256", "job.log", "result.json")   # never the launcher
JOB_FILES = ("job.py", "job.py.lock")                                                        # only the launcher
# outcome: "not_launched" (written before the uploads; it stays when --submit stops before RunInstances), "in_flight"
# (on disk before RunInstances is called; its end isn't known), "started" (an instance id), "no_capacity" (every
# subnet tried answered a capacity code), "none_started" (--status found nothing in EC2, S3 or CloudTrail)
NOT_A_LAUNCH = ("not_launched", "no_capacity", "none_started")
RECORD_KEYS = ("stage", "run_id", "n", "git_commit", "package_sha256", "template_sha256", "lock_sha256",
               "gate_sha256", "pool_sha256", "job_sha256", "prespec_sha256", "approved_usd", "approved_words",
               "token_seed", "regions", "outcome", "why", "instance_id", "region", "ami", "instance_type",
               "market", "recorded_utc", "submitted_utc", "s3_key")

USER_DATA = r"""#!/bin/bash
shutdown -h +__BACKSTOP_MIN__ && TIMER=set || TIMER=FAILED      # first command: the instance powers off by itself
PER_BOOT="__PER_BOOT__"
mkdir -p "${PER_BOOT%/*}" && printf '#!/bin/sh\nshutdown -h now\n' > "$PER_BOOT" && chmod 0755 "$PER_BOOT"
# A reboot clears the timer above, and cloud-init runs this script once per instance. The per-boot script makes any
# later boot power off. On the first boot cloud-init's per-boot stage has already run, so it does nothing then.
# J5 screen instance, batch 2, written by experiments/j5_screen_b2/launch_j5_screen.py: one run, then power off. It
# never reads job.log or result.json, so it prints no completion and no rate.
set -u
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
RES="__RESULT_PATH__"
R="__RUN_ID__"
S3="__S3_PREFIX__"
mkdir -p "$W/run" "$W/out" && cd "$W" || { shutdown -h now || poweroff -f; exit 1; }
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min $TIMER; run timer __PER_RUN_MIN__ min; run $R"
JOB=""; WHY=boot-failed; ENDED=0; DONE=0

put() {          # up to 3 tries
  for _ in 1 2 3; do aws s3 cp "$1" "$2" --only-show-errors && return 0; sleep __RETRY_S__; done
  echo "upload failed: ${2##*/}"; return 1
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

deliver() {      # copies, their SHA-256 values, then the uploads. The result only once the job has ended
  rm -f "$W/out/result.json" "$W/out/job.log"
  [ -f "$W/run/job.log" ] && cp "$W/run/job.log" "$W/out/job.log"
  [ "$ENDED" = 1 ] && [ -f "$RES" ] && cp "$RES" "$W/out/result.json"
  : > "$W/MANIFEST.sha256"
  for F in result.json job.log; do
    [ -f "$W/out/$F" ] || continue
    printf '%s  %s\n' "$(sha256sum < "$W/out/$F" | cut -c1-64)" "$F" >> "$W/MANIFEST.sha256"
    put "$W/out/$F" "$S3/$F"
  done
  put "$W/MANIFEST.sha256" "$S3/MANIFEST.sha256"
}

finish() {       # on any exit: what exists, a final rc if none was written, boot.log, power off
  trap - EXIT TERM INT HUP
  if [ "$DONE" = 0 ]; then
    if [ -n "$JOB" ]; then
      kill -TERM "$JOB" 2>/dev/null
      for _ in $(seq 1 __GRACE_S__); do kill -0 "$JOB" 2>/dev/null || break; sleep 1; done
      kill -KILL -- "-$JOB" 2>/dev/null      # timeout's whole group, so nothing rewrites status.json after this
    fi
    deliver
    set_status "$WHY" && put "$W/run/status.json" "$S3/status.json"
    echo "final rc $WHY written on exit"
  fi
  echo "exit $(date -u +%FT%TZ)"
  put "$W/boot.log" "$S3/boot.log"
  shutdown -h now || poweroff -f
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

# No job without the timer. status.json reaches S3 with rc null only past this line, and --status relies on that.
[ "$TIMER" = set ] || { echo "the shutdown timer isn't set: no job, power off"; WHY=no-timer; exit 1; }
set_status null && put "$W/run/status.json" "$S3/status.json"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for F in job.py job.py.lock; do
  aws s3 cp "$S3/$F" "$W/run/$F" --only-show-errors || { echo "$F not found"; WHY=no-job; exit 1; }
done
if [ "$(sha256sum < "$W/run/job.py" | cut -c1-64)" != "__JOB_SHA256__" ]; then
  echo "job.py isn't the baked one"; WHY=wrong-job; exit 1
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
deliver
put "$W/boot.log" "$S3/boot.log"
set_status "$RC" && put "$W/run/status.json" "$S3/status.json"
DONE=1
"""
_UD_KEYS = ("__BACKSTOP_MIN__", "__PER_BOOT__", "__BUCKET_REGION__", "__WORKDIR__", "__RESULT_PATH__", "__RUN_ID__",
            "__S3_PREFIX__", "__JOB_SHA256__", "__UV_VERSION__", "__UV_SHA256__", "__KILL_AFTER_S__",
            "__PER_RUN_MIN__", "__RUN_ARGS__", "__TICK_S__", "__STALL_S__", "__PUSH_S__", "__RETRY_S__",
            "__GRACE_S__")


# ------------------------------------------------------------------------------------------
# output: every line redacted
_ARN = re.compile(r"\barn:aws[a-zA-Z-]*:[^\s\"'<>]*")
_ACCT = re.compile(r"(?<![0-9A-Za-z])\d{12}(?![0-9A-Za-z])")
_KEYID = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")


def redact(s):
    s = _ARN.sub("<arn>", str(s)).replace(BUCKET, "<bucket>").replace(ACCOUNT, "<acct>")
    for place, name in ((ROOT, "<repo>"), (Path.home(), "<home>")):
        for path in (str(place).replace("\\", "\\\\"), str(place), place.as_posix()):      # an OSError doubles them
            s = s.replace(path, name)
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


_STOPPED = re.compile(r"(?m)^STOPPED (\S+?Z): ")


def settles_at(rec):
    """SETTLE_H after the later of the launch record and the lock's last STOPPED line. A PC that slept can end a
    RunInstances call hours after the record, and EC2 needs its hour from there."""
    times = [_parse_utc(t) for t in [rec["recorded_utc"]] + _STOPPED.findall(lock_text() or "")]
    return max(t for t in times if t is not None) + timedelta(hours=SETTLE_H)


def _sleep(s):
    time.sleep(s)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _lf(data):
    return data.replace(b"\r\n", b"\n")


def tried(f):
    """f(), tried 5 times a second apart: a sync client can hold a file open for a moment."""
    for k in range(5):
        try:
            return f()
        except OSError:
            if k == 4:
                raise
            _sleep(1)


def write_synced(path, data):
    """data on disk at path: a temp file flushed with fsync, then renamed over path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tried(lambda: os.replace(tmp, path))


def write_json(path, obj):
    write_synced(path, (json.dumps(obj, indent=1) + "\n").encode("ascii"))


def _proc(argv):
    """Every process this file starts goes through here (bake_screen.py's git reads aside)."""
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


def frozen_problems(sha):
    """-> (refusals, PRESPEC.md's text at HEAD or None, its SHA-256 or None)."""
    fail = []
    data, bind = blob("HEAD", PRESPEC_PATH), blob("HEAD", PRESPEC_SHA_PATH)
    if data is None:
        return ["%s isn't committed at HEAD: the screen launches only from a frozen plan" % PRESPEC_PATH], None, None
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
    """Every row of PRESPEC.md 2.10 against --commit and the working tree, and every committed .py file here against
    the rows."""
    rows, fail = code_table(text), []
    if not rows:
        return ["PRESPEC.md 2.10 holds no table of files and hashes"]
    committed = [p[len(LANE) + 1:] for p in tree_files(sha, LANE) if p.endswith(".py")]
    for name in sorted((set(MUST_BIND) | set(committed)) - set(rows)):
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


def order_seed():
    """PRESPEC.md 2.6's rule, from the one pool pin. None while the pin is unset."""
    return int(SJ.POOL_SHA256[:8], 16) if re.fullmatch(r"[0-9a-f]{64}", SJ.POOL_SHA256) else None


UNSET = "the pool's pin is unset: screen_job.py's POOL_SHA256 gets the committed pool's LF SHA-256 before the freeze"


def pool_problems(sha):
    if order_seed() is None:
        return [UNSET]
    fail = []
    for rev, where in ((sha, "--commit"), ("HEAD", "HEAD")):
        b = blob(rev, B.POOL_PATH)
        if b is None:
            fail.append("the pool %s isn't committed at %s" % (B.POOL_PATH, where))
        elif _sha(b) != SJ.POOL_SHA256:
            fail.append("the pool at %s has SHA-256 %s..., not the pinned %s..."
                        % (where, _sha(b)[:12], SJ.POOL_SHA256[:12]))
        else:
            why = same_as_commit(B.POOL_PATH, rev)
            fail += [why] if why else []
    why = receipt_problem(POOL_RECEIPT, SJ.POOL_SHA256)
    return fail + ([why] if why else [])


def frozen_eligibility():
    """Batch 1's eligibility.py, run from its own file once it and the screen_job.py it imports have their frozen
    hashes. This folder's screen_job module steps aside while it loads, so it gets batch 1's."""
    for name, want in FROZEN_SHA256.items():
        if _sha(_lf((FROZEN_LANE / name).read_bytes())) != want:
            raise RuntimeError("experiments/j5_screen/%s isn't the frozen file" % name)
    spec = importlib.util.spec_from_file_location("j5_frozen_eligibility", FROZEN_LANE / "eligibility.py")
    mod, path, mine = importlib.util.module_from_spec(spec), list(sys.path), sys.modules.pop("screen_job")
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:], sys.modules["screen_job"] = path, mine
    return mod


def pinned_walk():
    """(the frozen eligibility.py, the 24 names in walk order): the pool file's names under the pin's order seed, by
    that script's own functions. RuntimeError when it can't be worked out, or when a name is in batch 1's pool too:
    that script would refuse the combined record, and by then the one launch is spent."""
    if order_seed() is None:
        raise RuntimeError(UNSET)
    try:
        E = frozen_eligibility()
        names = E.pool_names(ROOT / B.POOL_PATH, SJ.POOL_SHA256)
        walk = E.walk_order(names, E.proposed_order_seed(SJ.POOL_SHA256))
        again = sorted(set(walk) & set(E.pool_names(E.DEFAULT_POOL_FILE, E.SJ.POOL_SHA256)))
    except (OSError, ImportError, ValueError) as e:                 # its ScreenError is a ValueError
        raise RuntimeError("the walk can't be worked out: %s" % e) from None
    if len(walk) != SJ.N_CANDIDATES:
        raise RuntimeError("the pool file holds %d candidates, not %d" % (len(walk), SJ.N_CANDIDATES))
    if again:
        raise RuntimeError("the pool shares %d name(s) with batch 1's pool: %s" % (len(again), ", ".join(again)))
    return E, walk


def walk_problem(text):
    """None when the plan's 2.6 holds the pinned pool's walk as its ```walk table. eligibility.py compares a walk
    with a table for batch 1's pool only, so this batch's is compared here."""
    try:
        E, walk = pinned_walk()
    except RuntimeError as e:
        return str(e)
    table = E.plan_walk(section(text, "2.6") or "")
    if not table:
        return "PRESPEC.md 2.6 holds no walk table"
    if table == walk:
        return None
    k = next((i for i, (a, b) in enumerate(zip(walk, table)) if a != b), min(len(walk), len(table)))
    return "under numpy %s the walk differs from PRESPEC.md 2.6's table from position %d on" % (
        E.np.__version__, k + 1)


def plan_here():
    """(path, text) of this folder's plan in the working tree, the frozen one first, or (None, "")."""
    path = next((p for p in (PRESPEC_PATH, LANE + "/PRESPEC_DRAFT.md") if worktree(p) is not None), None)
    return path, _lf(worktree(path)).decode("utf-8", "replace") if path else ""


def combined_problem(walk):
    """None when there's no combined record here, or when it goes through this batch in the plan's walk and starts
    from batch 1's pinned record. eligibility.py checks neither for this batch, and writes the record either way."""
    data = worktree(COMBINED)
    if data is None:
        return None
    try:
        rec = json.loads(data.decode("utf-8"))
        off = [name for name, ok in (("kind", rec["kind"] == "j5_selection_combined"),
                                     ("first_selection_sha256", rec["first_selection_sha256"] == SELECTION_SHA256),
                                     ("second.walk_order", rec["second"]["walk_order"] == walk)) if not ok]
    except (ValueError, KeyError, TypeError) as e:
        return "%s doesn't read as a combined record (%s)" % (COMBINED, type(e).__name__)
    return None if not off else (
        "%s doesn't count, and nothing is selected from it (PRESPEC.md 2.6). Not what the plan fixes: %s"
        % (COMBINED, ", ".join(off)))


def first_record_problem():
    """None when batch 1's selection record in the working tree, which the printed command reads, has the pinned
    bytes. eligibility.py takes whatever is there. Only its bytes are hashed."""
    b = worktree(SELECTION_PATH)
    if b is None:
        return "batch 1's selection %s is missing from the working tree" % SELECTION_PATH
    return None if _sha(b) == SELECTION_SHA256 else (
        "batch 1's selection in the working tree has SHA-256 %s..., not the pinned %s..."
        % (_sha(b)[:12], SELECTION_SHA256[:12]))


def selection_problems():
    """Batch 1's selection record at HEAD: its bytes' SHA-256 and its receipt. It's never parsed or printed."""
    b = blob("HEAD", SELECTION_PATH)
    if b is None:
        return ["batch 1's selection %s isn't committed at HEAD" % SELECTION_PATH]
    if _sha(b) != SELECTION_SHA256:
        return ["batch 1's selection at HEAD has SHA-256 %s..., not the pinned %s..."
                % (_sha(b)[:12], SELECTION_SHA256[:12])]
    return [w for w in (same_as_commit(SELECTION_PATH, "HEAD"),
                        receipt_problem(SELECTION_PATH + ".ots", SELECTION_SHA256)) if w]


def e1b_launcher_problem(sha):
    """The instance settings come from E1b's launcher, so it must be the file E1b launched with."""
    b = blob(B.E1B_PACKAGE_COMMIT, E1B_LAUNCHER)
    if b is None or blob(sha, E1B_LAUNCHER) != b:
        return "%s at --commit isn't the file E1b launched with" % E1B_LAUNCHER
    return same_as_commit(E1B_LAUNCHER, sha)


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


_NO = re.compile(r"^\W*(no|nope|never|stop|wait|hold)\b|\b(don.?t|do not|haven.?t|hold (it|off|on))\b", re.I)


def yes_problems(name, cell):
    """What keeps this approvals.json cell from being the author's yes to this batch, [] when nothing does: words that
    words_problem() refuses, dates before FIRST_DAY or after today (UTC), batch 1's own sentence, words that read as a
    no, or a question that doesn't name what it has to. The question is a string or a list of lines."""
    words, question = cell.get("words"), cell.get("question")
    why = words_problem(words)
    if why is None:
        off = [d for d in dates_in(words) if not FIRST_DAY <= d <= _utc()[:10]]
        same = [q for q in _QUOTED.findall(words) if _bare(q) == _bare(BATCH_1_WORDS)]
        why = ("is dated %s, outside %s to today" % (", ".join(off), FIRST_DAY) if off else
               "is batch 1's own sentence, which doesn't cover this batch" if same else
               "reads as a no" if any(_NO.search(q) for q in _QUOTED.findall(words)) else None)
    question = " ".join(x for x in (question if isinstance(question, list) else [question]) if isinstance(x, str))
    lacks = [x for x in QUESTION_NAMES[name]
             if not re.search(r"(?<![\w.])%s(?!\w|\.\d)" % re.escape(x), question, re.I)]
    return (["words: the approval %s" % why] if why else []) + (
        ["question doesn't name %s" % ", ".join(lacks)] if lacks else [])


def _bare(s):
    """The letters and digits of s in lower case, so a changed comma or capital doesn't hide a copied sentence."""
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def approvals_at_head():
    """(approvals.json at HEAD, None) or (None, why)."""
    why = same_as_commit(APPROVALS_PATH, "HEAD")
    if why:
        return None, why
    try:
        appr = json.loads(blob("HEAD", APPROVALS_PATH).decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        appr = None
    return (appr, None) if isinstance(appr, dict) else (None, "%s at HEAD isn't a JSON object" % APPROVALS_PATH)


def _cell(appr, name):
    c = appr.get(name) if isinstance(appr, dict) else None
    return c if isinstance(c, dict) else {}


def approval_problems(appr, row):
    """The screen_b2 cell and the model_files cell against PRESPEC.md section 7's row and the pinned policy."""
    fail, cell = [], _cell(appr, STAGE)
    if not cell:
        return ["%s has no %s cell" % (APPROVALS_PATH, STAGE)]
    if cell.get("run") != RUN_ID:
        fail.append("the screen cell names run %r, not %s" % (cell.get("run"), RUN_ID))
    usd = cell.get("usd")
    if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(usd - CEILING_USD) > 1e-9:
        fail.append("the screen cell's usd is %r, not %.2f" % (usd, CEILING_USD))
    words = cell.get("words")
    why = words_problem(words)
    fail += ["the screen cell's %s" % w for w in yes_problems(STAGE, cell)]
    if row is None:
        fail.append("PRESPEC.md section 7 has no single screen row with an expected and a ceiling cost")
    else:
        if RUN_ID not in row["runs"]:
            fail.append("PRESPEC.md section 7's screen row doesn't name %s" % RUN_ID)
        if row["ceiling"] != (WORST_H, CEILING_USD):
            fail.append("PRESPEC.md section 7's ceiling is %g h and USD %.2f, not %g h and USD %.2f"
                        % (row["ceiling"] + (WORST_H, CEILING_USD)))
        if why is None and not set(_QUOTED.findall(words) + dates_in(words)) <= set(
                _QUOTED.findall(row["words"]) + dates_in(row["words"])):
            fail.append("PRESPEC.md section 7's words aren't the screen cell's words and date")
    files = _cell(appr, "model_files")
    if {k: files.get(k) for k in MODEL_FILES} != MODEL_FILES:
        fail.append("the model_files cell isn't the pinned policy's files (repo, revision, count and sizes)")
    return fail + ["the model_files cell's %s" % w for w in yes_problems("model_files", files)]


def root_problem(appr):
    """None when the caller_root cell holds the author's yes to this batch and covers this run."""
    cell = _cell(appr, "caller_root")
    covers = cell.get("covers")
    if not isinstance(covers, list) or RUN_ID not in covers:
        return "%s's caller_root cell doesn't cover %s" % (APPROVALS_PATH, RUN_ID)
    why = yes_problems("caller_root", cell)
    return "%s's caller_root cell's %s" % (APPROVALS_PATH, ", and its ".join(why)) if why else None


# ------------------------------------------------------------------------------------------
# launch records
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
    """The screen launches once. Only an attempt that started no instance leaves room for another."""
    fail = []
    for r in recs:
        oc = r.get("outcome")
        if oc in NOT_A_LAUNCH and not r.get("instance_id"):
            continue
        if oc == "in_flight":
            fail.append("attempt %s was cut off around RunInstances and may have an instance: run --status, which "
                        "looks it up" % r.get("n"))
        else:
            fail.append("the screen was launched already (attempt %s, instance %s). A second launch needs its own yes"
                        % (r.get("n"), r.get("instance_id")))
    return fail


def client_token(seed, region, subnet):
    """RunInstances ClientToken: 64 hex digits of SHA-256(seed|region|subnet). EC2 answers a repeat of the same
    request with the instance it already started, so the CLI's own retries can't start two."""
    return hashlib.sha256(("%s|%s|%s" % (seed, region, subnet)).encode("ascii")).hexdigest()


def tokens(rec, region):
    return [client_token(rec["token_seed"], region, s) for s in REGIONS[region]["subnets"].values()]


def launch_record(n, prov, prespec_sha, appr, regions):
    """The record as it's written before the uploads: outcome not_launched and no instance."""
    rec = {"stage": STAGE, "run_id": RUN_ID, "n": n}
    rec.update((k, prov[k]) for k in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256",
                                      "pool_sha256", "job_sha256"))
    rec.update(prespec_sha256=prespec_sha, approved_usd=appr[STAGE]["usd"], approved_words=appr[STAGE]["words"],
               token_seed="j5|%s|%s|n%d" % (prov["git_commit"], RUN_ID, n), regions=list(regions),
               outcome="not_launched", why="--submit stopped before it called RunInstances", instance_id=None,
               region=None, ami=None, instance_type=ITYPE,
               market="on-demand", recorded_utc=_utc(), submitted_utc=None, s3_key=S3_KEY)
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
    def write():
        with open(LOCK, "a" if append else "w", encoding="ascii", errors="replace", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
    tried(write)


def clear_lock():
    """True once the lock is gone. A lock that can't be deleted only blocks, so it's named and nothing is raised."""
    try:
        tried(lambda: LOCK.unlink(missing_ok=True))
        return True
    except OSError as e:
        say("%s/launch.lock couldn't be deleted (%s), and it blocks --submit. If it has an IN FLIGHT note, run "
            "--status again. If it holds only its pid line, delete it once no launcher is running"
            % (LOCAL, type(e).__name__))
        return False


def clear_stale_note():
    """Clear a lock whose IN FLIGHT note outlived its launch: no record is in flight any more, so a --submit died
    between its last record and the lock. A live --submit gets past that point in seconds, so the note must still be
    there, unchanged, after 15 s. A lock with only its pid line stays: a --submit may be running its checks."""
    text = lock_text()
    if text is None or lock_is_bare() or any(r.get("outcome") == "in_flight" for r in load_launches()):
        return
    _sleep(15)
    if lock_text() == text and clear_lock():
        say("cleared a leftover IN FLIGHT note: every attempt's end is on record")


def inflight_note(rec):
    """What launch.lock says from just before RunInstances until the launch record holds the answer."""
    lines = ["IN FLIGHT %s: attempt %d wrote this before it called RunInstances. If no launcher is running, it "
             "stopped in between, and an instance may be up." % (_utc(), rec["n"]),
             "Run launch_j5_screen.py --status (with --allow-root for the root login). It looks for an instance with "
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
            "__GRACE_S__": GRACE_S}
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
                {"Key": "Name", "Value": "fr-j5-screen-b2"}, {"Key": "Project", "Value": PROJECT_TAG},
                {"Key": "Stage", "Value": STAGE}]}],
            "SubnetId": subnet, "ClientToken": token}


def run_instances(region, subnet, token, ud_path, tmp, *flags):
    sp = Path(tmp) / "spec.json"
    sp.write_text(json.dumps(run_spec(region, subnet, token)), encoding="ascii")
    return aws(region, "ec2", "run-instances", *flags, "--cli-input-json", "file://" + sp.as_posix(),
               "--user-data", "file://" + Path(ud_path).as_posix())


# ------------------------------------------------------------------------------------------
# checks before a launch
def local_problems(sha):
    """Every check that needs git and local files only -> (refusals, notes, facts for the launch record)."""
    fail, text, prespec_sha = frozen_problems(sha)
    note = ["commit %s" % sha]
    if text is not None:
        fail += bound_problems(sha, text)
    fail += pool_problems(sha)
    if text is not None and order_seed() is not None:              # an unset pin is refused just above
        fail += [w for w in (walk_problem(text),) if w]
    fail += selection_problems()
    fail += [w for w in (e1b_launcher_problem(sha),) if w]
    appr, why = approvals_at_head()
    if why:
        fail.append(why)
    else:
        fail += approval_problems(appr, approvals_row(text) if text is not None else None)
    recs = load_launches()
    fail += history_problems(recs)
    note += ["attempt %s started no instance (%s)" % (r.get("n"), r.get("outcome")) for r in recs
             if r.get("outcome") in NOT_A_LAUNCH]
    if WORST_USD > CEILING_USD:
        fail.append("the timers allow USD %.4f, above USD %.2f" % (WORST_USD, CEILING_USD))
    if not git_ignores("%s/%s.json" % (LOCAL, RUN_ID)):
        fail.append("git doesn't ignore %s/, where the completions go. Add a line runs/j5/ to .gitignore or to "
                    ".git/info/exclude" % LOCAL)
    return fail, note, {"appr": appr, "prespec_sha256": prespec_sha, "n": len(recs) + 1}


def bake(sha, folder):
    """bake_screen.py's job at sha -> (job path, provenance)."""
    job, prov = B.bake(STAGE, sha, folder)
    if prov["run_id"] != RUN_ID or prov["git_commit"] != sha or prov["job_sha256"] != _sha(Path(job).read_bytes()):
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
    return ["the instance role doesn't allow %s under %s/" % (a, S3_KEY) for a in ("s3:GetObject", "s3:PutObject")
            if not policy_allows(docs, a, arn)]


def aws_problems(regions, ud_path, recs):
    """The read-only AWS checks -> (refusals, notes, the regions with room, in order)."""
    fail, note = [], ["caller: %s, in the bucket's account" % check_caller()]
    fail += role_problems()
    try:
        have = s3_names()
        wrote = sorted(have & set(INSTANCE_WRITES))
        if wrote:
            fail.append("%s/ already holds %s, which only an instance writes: this run started before"
                        % (S3_KEY, ", ".join(wrote)))
        stray = sorted(have - set(INSTANCE_WRITES) - (set(JOB_FILES) if recs else set()))
        if stray:
            fail.append("%s/ holds %s, and no launch record here accounts for it. Another copy of this folder may "
                        "have launched the screen: look before deleting anything" % (S3_KEY, ", ".join(stray)))
    except RuntimeError as e:
        fail.append(str(e))
    known = {r.get("instance_id") for r in recs}
    for region in REGION_ORDER:
        try:
            for i in _instances(aws(region, "ec2", "describe-instances", "--filters",
                                    "Name=tag:Project,Values=%s" % PROJECT_TAG,
                                    "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES + ("stopped",)))):
                if i["InstanceId"] not in known:
                    fail.append("instance %s in %s carries J5's tag and no launch record names it"
                                % (i["InstanceId"], region))
        except (RuntimeError, KeyError, TypeError) as e:
            fail.append("could not list J5's instances in %s: %s" % (region, str(e)[:300]))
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
    """SPENDS. main() holds the lock. The record, then the uploads, then the record as in_flight and the note on disk,
    then RunInstances, then the answer on disk."""
    fail = history_problems(load_launches())             # read again under the lock
    if fail:
        refuse(*fail)
    head = lock_text()
    if head is None or not lock_is_bare():
        refuse("submit() runs only while main() holds a fresh %s/launch.lock" % LOCAL)
    rec = launch_record(facts["n"], prov, facts["prespec_sha256"], facts["appr"], regions)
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
    say("  that bound needs the instance's own shutdown timer. Run --status %d to 30 min from now: it warns if "
        "nothing shows the timer was set" % BOOT_SLACK_MIN)
    say("  then --status every 15 min or so, then --collect. To end it by hand: %s"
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
    A --submit is over when its lock is gone, when the lock says STOPPED, or after SETTLE_H. -> the record when an
    instance was found, written or not, else None."""
    kind, got = look_up(rec)
    text = lock_text()
    over = text is None or _STOPPED.search(text) or _age_h(rec) >= SETTLE_H
    if kind == "unknown":
        say("attempt %d: still unknown. %s" % (rec["n"], got))
        return None
    if kind == "found":
        say("attempt %d: found instance %s in %s" % (rec["n"], got["instance_id"], got["region"]))
        rec.update(got, outcome="started", why="found by --status at %s" % _utc())
    else:
        say("attempt %d: no instance ever started. %s" % (rec["n"], got))
        rec.update(outcome="none_started", why=got)
    if over:
        save_record(rec)
        clear_lock()
        say("  written to %s/launches.json" % LOCAL)
    else:
        say("  not written yet: a --submit may still be running (%s/launch.lock). Run --status again" % LOCAL)
    return rec if kind == "found" else None


# ------------------------------------------------------------------------------------------
# status
_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")


def instance_info(rec):
    """{"state", "launch", "end", "reason"}, reason being EC2's own code for the end. A NotFound in the first hour
    reads as unknown: EC2 can miss a new instance."""
    info = {"state": "unknown", "launch": _parse_utc(rec.get("submitted_utc")), "end": None, "reason": None}
    try:
        got = _instances(aws(rec["region"], "ec2", "describe-instances", "--instance-ids", rec["instance_id"]))
        if got:
            info["state"] = got[0]["State"]["Name"]
            info["launch"] = _parse_utc(got[0].get("LaunchTime")) or info["launch"]
            info["reason"] = (got[0].get("StateReason") or {}).get("Code")
            m = _GMT.search(got[0].get("StateTransitionReason") or "")
            if m and info["state"] in ENDED:
                info["end"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            return info
    except RuntimeError as e:
        if error_code(e) != "InvalidInstanceID.NotFound":
            return info
    except (KeyError, TypeError, AttributeError):
        return info
    if info["launch"] and _now() - info["launch"] >= timedelta(hours=SETTLE_H):
        info["state"] = "gone"
    return info


def measure_hours(rec, info):
    """instance_hours.json's entry, written when it changes: {"hours", "final", "source"}. source "end" is EC2's own
    end time, "bound" an ended instance with no end time (at most WORST_H), "running" launch to now."""
    try:
        old = json.loads(INSTANCE_HOURS.read_text(encoding="ascii")).get(rec["instance_id"]) or {}
    except (OSError, ValueError, AttributeError):
        old = {}
    if old.get("final") or info["state"] == "unknown" or info["launch"] is None:
        return old or None
    now = (_now() - info["launch"]).total_seconds() / 3600.0
    if info["end"] is not None:
        new = {"hours": (info["end"] - info["launch"]).total_seconds() / 3600.0, "final": True, "source": "end"}
    elif info["state"] in ENDED:
        new = {"hours": max(min(now, WORST_H), float(old.get("hours") or 0.0)), "final": True, "source": "bound"}
    else:
        new = {"hours": now, "final": False, "source": "running"}
    new["hours"] = round(max(new["hours"], 0.0), 4)
    write_json(INSTANCE_HOURS, {rec["instance_id"]: new})
    return new


NO_STATUS = {"run_id": RUN_ID, "step": None, "rc": None, "ts": None}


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
    return {"info": info, "state": info["state"], "st": st or dict(NO_STATUS), "heard": st is not None,
            "hours": measure_hours(rec, info)}


def print_status():
    found = None
    for r in load_launches():
        if r.get("outcome") == "in_flight":
            found = settle(r) or found
        elif r.get("outcome") in NOT_A_LAUNCH:
            say("attempt %s: %s (%s)" % (r.get("n"), r["outcome"], r.get("why")))
    clear_stale_note()
    rec = started_record() or found
    if rec is None:
        say("no instance on record (%s/launches.json)" % LOCAL)
        return 0
    x = run_state(rec)
    st, hours = x["st"], x["hours"]
    say("%s  %s  %s  %s  groups %d/%d  rc %s  at %s" % (
        RUN_ID, rec["instance_id"], rec["region"], x["state"], 0 if st["step"] is None else st["step"] + 1, N_GROUPS,
        st["rc"] if st["rc"] is not None else "LOST" if x["state"] in ENDED else "-", st["ts"] or "-"))
    if hours:
        say("hours %.2f (%s), about USD %.2f" % (hours["hours"], hours["source"], hours["hours"] * ALL_IN_USD_H))
    if x["state"] not in ENDED + ("shutting-down",):
        end_it = terminate_cmd(rec["region"], rec["instance_id"])
        up = _now() - x["info"]["launch"] if x["info"]["launch"] else timedelta(0)
        if up > timedelta(hours=WORST_H):
            say("WARNING: the instance is up past %.2f h, so its timers failed and it costs more than the yes "
                "covers. End it: %s" % (WORST_H, end_it))
        elif not x["heard"] and up >= timedelta(minutes=BOOT_SLACK_MIN):
            say("WARNING: %d min after the launch S3 gives no status.json, so nothing shows that the shutdown timer "
                "is set. If it isn't, only you can end the instance, and USD %.2f doesn't bound its cost. Run "
                "--status again in 5 min. If this warning is still here, end it: %s"
                % (up.total_seconds() // 60, CEILING_USD, end_it))
        else:
            say("to end it by hand: %s" % end_it)
    if x["state"] in ENDED:
        if x["info"]["reason"]:
            say("EC2's reason for the end: %s" % x["info"]["reason"])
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


def result_problems(data, rec):
    """-> (kind, problems, facts that are safe to print). Provenance and counts only; no completion leaves here."""
    try:
        d = json.loads(data.decode("utf-8"))
    except ValueError:
        d = None
    if not isinstance(d, dict) or d.get("kind") not in ("j5_screen", "j5_screen_stop"):
        return None, ["result.json isn't a J5 screen result or stop record"], []
    kind, bad = d["kind"], []
    want = {"run_id": RUN_ID, "stage": STAGE, "pool_sha256": rec["pool_sha256"]}
    if kind == "j5_screen":
        want.update({k: rec[k] for k in ("git_commit", "package_sha256", "template_sha256", "lock_sha256",
                                         "gate_sha256")}, job_file_sha256=rec["job_sha256"])
        groups = d.get("groups")
        if not isinstance(groups, list) or len(groups) != N_GROUPS:
            bad.append("the result doesn't hold %d groups" % N_GROUPS)
    bad += ["the result's %s isn't the launch record's" % k for k, v in want.items() if d.get(k) != v]
    if kind == "j5_screen":
        files = d["snapshot_files"].get("policy") if isinstance(d.get("snapshot_files"), dict) else None
        sizes = [f.get("bytes") for f in files or [] if isinstance(f, dict) and type(f.get("bytes")) is int]
        return kind, bad, ["%d groups; %d model file(s), %d bytes" % (N_GROUPS, len(sizes), sum(sizes))]
    over = ["%s (%s)" % (r.get("name"), r.get("n")) for r in d.get("check_v") or []
            if isinstance(r, dict) and r.get("pass") is not True]
    return kind, bad, ["check (v) stopped the screen before it sampled. References over %d tokens: %s"
                       % (SJ.MAXTOK, ", ".join(over) or "none named")]


def combine_cmd(rec):
    """The frozen eligibility.py's command line for the combined record. Forward slashes and double quotes only, so
    PowerShell and Bash read it the same way."""
    return ('python -B "experiments/j5_screen/eligibility.py" "%s/%s.json" --first "%s" --pool-file "%s" '
            '--pool-sha256 %s --template-sha256 %s --order-seed %d --out "%s"'
            % (LOCAL, RUN_ID, SELECTION_PATH, B.POOL_PATH, rec["pool_sha256"], rec["template_sha256"],
               int(rec["pool_sha256"][:8], 16), COMBINED))


WALK_CMD = 'python -B "%s" --walk' % LAUNCHER


def collect():
    """The run's files to runs/j5/screen_b2/, once the instance is down, so no upload can still be on its way.
    Everything is downloaded and checked first; a file that's missing or doesn't match means nothing is copied."""
    rec = started_record()
    if rec is None:
        refuse("no launched run on record. Run --status first if an attempt is in flight")
    x = run_state(rec)
    if x["state"] not in ENDED:
        refuse("the instance isn't down yet: state %s, rc %s. It powers off by itself after the run"
               % (x["state"], x["st"]["rc"]))
    fail, got, st = [], {}, dict(NO_STATUS)
    with tempfile.TemporaryDirectory(prefix="j5_collect_") as td:
        have = s3_names() & set(INSTANCE_WRITES)
        if x["heard"] and "status.json" not in have:
            refuse("the listing of %s/ lacks the status.json just read. Run --collect again" % S3_KEY)
        for name in sorted(have):
            dest = Path(td) / name
            rc, _, err = s3("cp", s3_uri(name), str(dest))
            if rc != 0 or not dest.is_file():
                fail.append("%s is in S3 but didn't download: %s" % (name, err[-200:]))
            else:
                got[name] = dest.read_bytes()
    if "status.json" in got:                     # this copy counts, not the one run_state() read a moment ago
        st = parse_status(got["status.json"].decode("utf-8", "replace"))
        if st is None:
            fail.append("the status.json in S3 doesn't read as this run's")
            st = dict(NO_STATUS)
    listed = read_manifest(got["MANIFEST.sha256"]) if "MANIFEST.sha256" in got else {}
    if listed is None:
        fail.append("the instance's MANIFEST.sha256 doesn't read")
        listed = {}
    for name in ("result.json", "job.log"):
        if name in listed and name not in have:
            fail.append("the instance's manifest names %s, and S3 doesn't have it" % name)
        elif name in got and name not in listed:
            fail.append("%s isn't in the instance's manifest" % name)
        elif name in got and _sha(got[name]) != listed[name]:
            fail.append("%s doesn't have the SHA-256 the instance recorded" % name)
    kind, facts = None, []
    if "result.json" in got:
        kind, bad, facts = result_problems(got["result.json"], rec)
        fail += bad
    if fail:
        refuse(*(fail + ["nothing was copied"]))
    # From S3 alone, so a second --collect writes the same bytes whatever EC2 still knows about the instance.
    status_copy = dict(st, kind=kind, rc="lost" if st["rc"] is None else st["rc"], s3_files=sorted(have))
    local = {RUN_ID + ".json": got.get("result.json"), "logs/%s.log" % RUN_ID: got.get("job.log"),
             "logs/%s.boot.log" % RUN_ID: got.get("boot.log"),
             "logs/%s.instance.sha256" % RUN_ID: got.get("MANIFEST.sha256"),
             "status/%s.json" % RUN_ID: (json.dumps(status_copy, indent=1) + "\n").encode("ascii")}
    local = {k: v for k, v in local.items() if v is not None}
    mpath = RUNS_DIR / "MANIFEST.sha256"
    old = read_manifest(mpath.read_bytes()) if mpath.exists() else {}
    if old is None:
        refuse("%s/MANIFEST.sha256 doesn't read" % LOCAL)
    for name, data in local.items():
        f = RUNS_DIR / name
        if name in old and old[name] != _sha(data) or f.exists() and f.read_bytes() != data:
            fail.append("%s/%s was collected before with other bytes; it's left as it is" % (LOCAL, name))
    if fail:
        refuse(*fail)
    for name, data in local.items():
        write_synced(RUNS_DIR / name, data)
    old.update((name, _sha(data)) for name, data in local.items())
    write_synced(mpath, "".join("%s  %s\n" % (old[k], k) for k in sorted(old)).encode("ascii"))
    for name, want in sorted(old.items()):                  # read back from disk
        f = RUNS_DIR / name
        if not f.is_file() or _sha(f.read_bytes()) != want:
            refuse("%s/%s on disk doesn't match MANIFEST.sha256" % (LOCAL, name))
        say("%s  %s/%s" % (want, LOCAL, name))
    say("rc %s; %s" % (status_copy["rc"], {"j5_screen": "a screen result", "j5_screen_stop": "a stop record",
                                           None: "no result file"}[kind]))
    for line in facts:
        say(line)
    if kind == "j5_screen":
        if st["rc"] != 0:
            say("WARNING: a result with rc %s, not 0. The result counts if eligibility.py accepts it, and the "
                "selection's commit names this rc (PRESPEC.md 2.7)" % status_copy["rc"])
        fail = [w for w in (walk_problem(plan_here()[1]), first_record_problem()) if w]
        if fail:
            refuse(*(fail + ["the run's files are in place, but a combined record made here now wouldn't count. Put "
                             "that right, then run --collect again for the command"]))
        say("next, from the repository's root and with one python for all three, the combined record over both "
            "batches. It counts only if the last line exits 0 (PRESPEC.md 2.6):")
        for line in (WALK_CMD, combine_cmd(rec), WALK_CMD):
            say(line)
    else:
        say("nothing can be selected from this run, and the screen's one launch is used. The reason is in %s/logs/. "
            "What follows is the author's call" % LOCAL)
    return 0


# ------------------------------------------------------------------------------------------
def print_plan(show_userdata=False):
    """Constants only: no AWS, no git, no bake."""
    n = N_GROUPS * SJ.GEN
    say("J5 screen, batch 2: one run, %s, on one on-demand %s (1x L40S, %d vCPUs)" % (RUN_ID, ITYPE, VCPUS))
    say("  samples   %d candidates x %d seeds (%d to %d) x %d = %s completions, %d tokens at most, no judge"
        % (SJ.N_CANDIDATES, len(SJ.SEEDS), SJ.SEEDS[0], SJ.SEEDS[-1], SJ.GEN, format(n, ","), SJ.MAXTOK))
    say("  pool      %s, SHA-256 %s" % (B.POOL_PATH, SJ.POOL_SHA256))
    seed = order_seed()
    say("  walk      order seed %s, the hash's first 8 hex digits" % ("UNSET" if seed is None else seed))
    say("  model     %s at %s" % (SJ.POLICY, SJ.POLICY_REVISION))
    say("            at most %d files, %s bytes; %s is %s" % (
        MODEL_FILES["files"], format(MODEL_FILES["bytes"], ","), MODEL_FILES["largest_file"],
        format(MODEL_FILES["largest_bytes"], ",")))
    say("  regions   %s, every subnet in order until one has capacity" % ", then ".join(REGION_ORDER))
    say("  files     S3 %s/, then %s/ here" % (S3_KEY, LOCAL))
    say("timers")
    say("  run timer %d min; stall watchdog %d min; shutdown timer %d + %d = %d min from boot; boot slack %d min"
        % (PER_RUN_MIN, STALL_MIN, PER_RUN_MIN, BACKSTOP_PAD_MIN, PER_RUN_MIN + BACKSTOP_PAD_MIN, BOOT_SLACK_MIN))
    say("cost, at USD %.6f/h all-in (list USD %.3f, %d GB gp3, one IPv4 address)"
        % (ALL_IN_USD_H, LIST_USD_H, VOLUME_GB))
    say("  expected  %.3f h, about USD %.2f, or USD %.2f if it's slow" % (EXPECTED_H, EXPECTED_USD, SLOW_USD))
    say("  at most   (%d + %d + %d) min = %.2f h, USD %.4f, under the ceiling of USD %.2f"
        % (PER_RUN_MIN, BACKSTOP_PAD_MIN, BOOT_SLACK_MIN, WORST_H, WORST_USD, CEILING_USD))
    say("  batch 1's line of USD 7.04, under its own yes, is separate. Nothing here reads or counts it")
    say("launches once. A capacity miss in every subnet starts nothing and costs nothing")
    if show_userdata:
        say("----- user data (the job's hash is filled at the bake) -----\n%s-----" % render("<job.py's SHA-256>"))


def print_walk():
    """--walk: the table 2.6 must hold for the pinned pool, whether the plan in this folder holds it, and whether the
    combined record, once there is one, keeps to it."""
    plan, text = plan_here()
    try:
        walk = pinned_walk()[1]
    except RuntimeError as e:
        refuse(str(e))
    say("ORDER_SEED = %d" % order_seed())
    say("```walk")
    for i in range(0, len(walk), 3):
        say("%5s  %s" % ("%d-%d" % (i + 1, i + 3), ", ".join(walk[i:i + 3])))
    say("```")
    why = walk_problem(text) if plan else "no plan is in %s/" % LANE
    if why:
        refuse(why)
    say("2.6 of %s holds this table" % plan)
    why = combined_problem(walk)
    if why:
        refuse(why)
    if worktree(COMBINED) is not None:
        say("%s is in this walk and starts from batch 1's pinned record" % COMBINED)
    return 0


MODES = ("--plan", "--walk", "--submit", "--status", "--collect")
FLAGS = MODES + ("--allow-root", "--show-userdata")
USAGE = ("usage: launch_j5_screen.py --plan [--show-userdata]\n"
         "       launch_j5_screen.py --walk\n"
         "       launch_j5_screen.py --commit=SHA [--submit] [--allow-root] [--region=R] [--show-userdata]\n"
         "       launch_j5_screen.py --status|--collect [--allow-root]")


def parse_args(argv):
    opts = {}
    for a in argv:
        name, eq, value = a.partition("=")
        if name in opts or not (a in FLAGS or (name in ("--commit", "--region") and eq and value)):
            raise SystemExit("bad argument %s\n%s" % (redact(a), USAGE))
        opts[name] = value if eq else True
    modes = [m for m in MODES if m in opts]
    allowed = {"--plan": {"--show-userdata"}, "--walk": set(), "--status": {"--allow-root"},
               "--collect": {"--allow-root"}}.get(
        modes[0] if modes else None, {"--commit", "--region", "--allow-root", "--show-userdata"})
    if len(modes) > 1 or set(opts) - set(modes) - allowed:
        raise SystemExit("those options don't go together\n%s" % USAGE)
    if modes in ([], ["--submit"]) and "--commit" not in opts:
        raise SystemExit("the dry run and --submit need --commit=SHA\n%s" % USAGE)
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
    fail, note, facts = local_problems(sha)
    if "--allow-root" in opts:
        why = allow_root(paying=False)
        if why:
            fail.append("--allow-root: %s" % why)
    with tempfile.TemporaryDirectory(prefix="j5_bake_") as td:
        job = ud = None
        try:
            job, prov = bake(sha, td)
            ud = Path(td) / "userdata.sh"
            ud.write_bytes(render(prov["job_sha256"]).encode("ascii"))
            note.append("baked job.py: %d bytes, SHA-256 %s" % (job.stat().st_size, prov["job_sha256"]))
        except (RuntimeError, ValueError) as e:
            fail.append("the bake: %s" % e)
        if ud and "--show-userdata" in opts:
            say("----- user data -----\n%s-----" % ud.read_text(encoding="ascii"))
        usable = []
        if fail:
            note.append("AWS checks not run: no AWS call is made until the local checks pass")
        else:
            fail, more, usable = aws_problems(regions, ud, load_launches())
            note += more
        say("checks")
        for n in note:
            say("  %s" % n)
        if fail and submitting:
            refuse(*fail)
        if submitting:
            return submit(job, prov, ud, facts, usable)
        for f in fail:
            say("  --submit would REFUSE: %s" % f)
    say("DRY RUN: nothing was uploaded, launched or recorded. %s"
        % ("--submit would refuse, for the %d reason(s) above" % len(fail) if fail else "Every check passes"))
    return 1 if fail else 0


def main(argv):
    mode, opts = parse_args(argv)
    _CALLER.update(kind=None, allow_root=False)
    if mode == "--plan":
        print_plan("--show-userdata" in opts)
        return 0
    if mode == "--walk":
        return print_walk()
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
            clear_lock()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
