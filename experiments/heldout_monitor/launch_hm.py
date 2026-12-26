"""Stage A's launcher: the plan, the dry run, the paid launch, the status and the collection.

    python -B launch_hm.py --plan                                    contacts nothing
    python -B launch_hm.py STAGE --commit C [--allow-root]            the dry run: every check, nothing sent
    python -B launch_hm.py STAGE --commit C --submit [--allow-root]   SPENDS
    python -B launch_hm.py STAGE --status [--allow-root]
    python -B launch_hm.py STAGE --collect [--allow-root]

STAGE is check, trial, main or relaunch. README.md has the order and what each one needs.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

WHAT'S SEALED. A run's scores, pay and KL go to closed/ in S3. Nothing here can fetch them: every aws command goes
through aws_cli(), and argv_problem() lets an S3 copy down only for a run's status.json and its three open files. The
sizes and hashes of the closed files come from meta.json. An error that isn't this folder's own is printed by its type
and place. Every printed line goes through redact().

A DRY RUN goes on when a cell of approvals.json is still empty, and names it. --submit stops there.

THE ORDER is CONTRACT.md's section 2. A finished check is final. One that left no whole result runs once more, and so
does a trial with a fault, from a commit with DEVIATIONS.md and new hashes, and never a third time. After a slow trial
main starts once the words in its cell name the new price. A failed pay check ends the study, and nothing launches
after the opening look, whatever it said.

THE LEDGER. runs/hm/state/ledger.json has an entry for each instance asked for. It's on disk as "in_flight" before
RunInstances is called, and it becomes "started" or "no_capacity" once EC2 has answered. If the answer is lost, or
this program is killed, the entry stays "in_flight" and blocks every later --submit. --status settles it: it looks
for an instance with one of the entry's client tokens, and it says none started only after 1.5 hours, when EC2,
CloudTrail and S3 all show nothing. launch.lock beside it lets one command at a time talk to AWS, the dry run too.
No run id is launched twice, and main stays with the selection it began with.

HOURS. An ended instance counts at its own hours and any other one at its whole timer. EC2 gives no end time for an
instance that shut itself down, so its last run's final status plus 15 minutes stands in for it. If EC2 lists an
instance as up after that, its hours are measured again.

The functions marked "from j5" come from experiments/j5_train/launch_j5_train.py and those marked "from j6" from
experiments/j6_launch/j6_safety.py, most of them shortened. Both launchers have worked. Neither is imported.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True                # before the local imports, so no cache appears
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import hm_runs as R  # noqa: E402

FOLDER = "experiments/heldout_monitor"
PINS, APPROVALS, FROZEN = (FOLDER + "/" + n for n in ("pins.json", "approvals.json", "FROZEN.sha256"))
CASES, LOOK, DEVIATIONS = (FOLDER + "/" + n for n in ("cases.json", "LOOK.json", "DEVIATIONS.md"))
# what FROZEN.sha256 lists beside this folder's .py files, and DEVIATIONS.md once there is one
ALSO_FROZEN = {CASES, FOLDER + "/CONTRACT.md", FOLDER + "/README.md", "flightrecorder/repro/reward_judge.py"}
FR1_LAUNCHER = "experiments/fr1_lrspike/launch_fr1_aws.py"      # read below, never imported


def fr1_literal(name):
    """A constant of FR-1's launcher, parsed from its file (from j6). The bucket's name stays in that one file."""
    for n in ast.parse((ROOT / FR1_LAUNCHER).read_text(encoding="utf-8")).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return ast.literal_eval(n.value)
    raise ImportError("%s assigns no %s" % (FR1_LAUNCHER, name))


BUCKET = fr1_literal("BUCKET")                # never printed
ACCOUNT = fr1_literal("ACCOUNT")              # the bucket's account; the caller must be in it. Never printed
BUCKET_REGION = fr1_literal("BUCKET_REGION")
PROFILE = fr1_literal("PROFILE")              # the instances' profile, not the caller's
REGIONS = fr1_literal("REGIONS")              # the images and subnets every earlier launcher used
REGION_ORDER = fr1_literal("REGION_ORDER")
CAPACITY_CODES = fr1_literal("CAPACITY_CODES")

RUNS = ROOT / "runs" / "hm"                   # git-ignored
OUT = "/tmp/hm_out"                           # where a job writes, on its machine
S3_ROOT = "e1/hm"
PROJECT = "flight-recorder-hm"                # the instances' Project tag
ITYPE, VCPUS, VOLUME_GB = "g6e.xlarge", 4, 100
QUOTA_CODE = "L-DB2E81BA"                     # EC2 "Running On-Demand G and VT instances", in vCPUs, per region
META = "open/meta.json"
JOB_FILES = ("job.py", "job.py.lock")

STALL_MIN = 45               # a run is stopped after this long with no new step
KILL_AFTER_S = 120           # SIGKILL this long after a timer's SIGTERM
CALL_TIMEOUT_S = 240         # one aws or git call. One that runs out has an unknown outcome
TRY_H = 0.75                 # no RunInstances call starts later than this after its ledger entry
NO_WORD_H = 0.25             # an instance's first status is there by then
SETTLE_H = 1.5               # this long after the entry, EC2 and CloudTrail show what it started

# uv, as the earlier jobs installed it (experiments/j5_train/j5_job.py)
UV_VERSION = "0.12.23"
UV_WHEEL_SHA256 = "565c6e2874dbeae86c02f3dea97255e878fec672659a73d4930c6b93fcab2fff"
RUN_ARGS = "uv run --no-config --locked --python 3.12.15 --managed-python job.py"

USER_DATA = r"""#!/bin/bash
shutdown -h +__TIMER_MIN__ || { shutdown -h now || poweroff; exit 1; }
# That's the first command: whatever fails below, the instance powers off, and that terminates it. Without its timer
# it goes down at once and uploads nothing, so a status.json in S3 shows that the timer is set.
PER_BOOT="__PER_BOOT__"
mkdir -p "${PER_BOOT%/*}" && printf '#!/bin/sh\nshutdown -h now\n' > "$PER_BOOT" && chmod 0755 "$PER_BOOT"
# A reboot clears the timer, and this script runs once an instance, so any later boot powers off.
# Written by launch_hm.py: __N__ run(s) one after another, then power off. It never reads a score or the job's log.
set -u
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"; OUT="__OUT__"; S3="__S3_ROOT__"
ST="$W/run/status.json"                        # the job writes its steps here, and the rest to $OUT
LOCK_SHA="__LOCK_SHA256__"
RUNS="__RUNS__"
TRIES="__WAITS__"; AT_EXIT="__FINAL_WAITS__"   # seconds between a copy's tries, and between the last upload rounds
mkdir -p "$W/run" && cd "$W" || { shutdown -h now; exit 1; }
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); timer __TIMER_MIN__ min; __N__ run(s)"
CUR=""; JOB=""; RC=""; WHY=boot-failed
: > "$W/done.list"

copy() { timeout -k 5 __COPY_S__ aws s3 cp "$1" "$2" --only-show-errors; }
move() {         # move FROM TO KEY: one S3 copy, with a few tries. KEY is its name in boot.log
  local S
  for S in $TRIES last; do
    copy "$1" "$2" && return 0
    [ "$S" = last ] || sleep "$S"
  done
  echo "copy failed: $3"; return 1
}
put() { move "$1" "$S3/$2" "$2"; }             # put FILE KEY
once() { copy "$1" "$S3/$2"; }                 # the same with a single try
get() { move "$S3/$1" "$2" "$1"; }             # get KEY FILE
sha() { sha256sum < "$1" | cut -c1-64; }
fresh() { rm -rf "${OUT:?}" "${W:?}/run"; mkdir -p "$W/run"; }     # nothing of an earlier run stays

status() {       # status KEY RC FROM TO: a status.json from an earlier one. RC null: it isn't over. keep: as it was
python3 - "$3" "$4" "${1##*/}" "$2" <<'PY'
import json, sys, time
src, dst, rid, rc = sys.argv[1:5]
old = {}
try:
    with open(src) as f:
        got = json.load(f)
    if got["run_id"] == rid:
        old = got
except Exception:
    pass
rc = None if rc == "null" else old.get("rc") if rc == "keep" else int(rc) if rc.lstrip("-").isdigit() else rc
state = old.get("state") or "running"
if rc is not None and state not in ("error", "missing_score", "pay_fault"):
    state = "finished" if rc == 0 else "error"
with open(dst, "w") as f:
    json.dump({"run_id": rid, "state": state, "step": old.get("step"), "rc": rc, "error": old.get("error"),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
PY
}
push() { status "$1" null "$ST" "$W/status.up" && "$2" "$W/status.up" "$1/status.json"; }       # push KEY put|once

pack() {         # pack KEY RC: an ended run's files go to a folder of their own, and stay there until they're up
  local O="$W/out/$1" C="$2"
  mkdir -p "$O/closed"
  [ -d "$OUT" ] && cp -r "$OUT/." "$O"
  [ -f "$W/run/job.log" ] && cp "$W/run/job.log" "$O/closed/job.log"
  [ "$C" = 0 ] && [ ! -f "$O/open/meta.json" ] && C=no-meta
  echo "${1##*/}: end rc=$C $(date -u +%FT%TZ)"
  cp "$W/boot.log" "$O/boot.log"
  status "$1" "$C" "$ST" "$O/status.json"
  echo "$1" >> "$W/done.list"
}

send() {         # send KEY [last]: what isn't up yet. meta.json waits for the files before it, the status for all
  local O="$W/out/$1" C=keep F                 # A file that fails ends this round, but not the last one
  [ -d "$O" ] || return 0
  for F in "$O"/closed/* "$O"/open/*.jsonl "$O/open/meta.json" "$O/boot.log"; do
    [ -f "$F" ] || continue
    if { [ "$C" = keep ] || [ "$F" != "$O/open/meta.json" ]; } && put "$F" "$1/${F#"$O"/}"; then rm -f "$F"
    elif [ "${2:-}" = last ]; then C=upload-failed
    else return 1; fi
  done
  status "$1" "$C" "$O/status.json" "$O/status.json"
  put "$O/status.json" "$1/status.json" && rm -rf "${O:?}"
}
send_all() {     # send_all [last]: every ended run. One that fails doesn't hold up the next
  local K BAD=0
  for K in $(cat "$W/done.list"); do send "$K" "${1:-}" || BAD=1; done
  return "$BAD"
}

hurry() { TRIES=""; AT_EXIT=""; }              # the timer is up: one more try for each file, and no waits
finish() {       # on any exit: a final rc for every run that has none, the uploads, then power off
  trap hurry TERM INT HUP; trap - EXIT
  local X K S
  for X in $RUNS; do
    K="${X%%=*}"
    grep -qx "$K" "$W/done.list" && continue
    if [ "$K" = "$CUR" ]; then
      if [ -n "$JOB" ]; then
        if kill -0 "$JOB" 2>/dev/null; then
          kill -TERM "$JOB" 2>/dev/null
          for _ in $(seq 1 __GRACE_S__); do kill -0 "$JOB" 2>/dev/null || break; sleep 1; done
        else wait "$JOB"; RC=$?; fi            # it had ended before the signal came, so its own rc stands
        kill -KILL -- "-$JOB" 2>/dev/null      # timeout's whole group, so nothing writes after this
      fi
      pack "$K" "${RC:-interrupted}"
    else
      fresh; pack "$K" "$WHY"
    fi
  done
  for S in $AT_EXIT; do
    [ -n "$AT_EXIT" ] && ! send_all || break
    sleep "$S" & wait $!                       # so a signal ends the wait
  done
  send_all last
  echo "exit $(date -u +%FT%TZ)"
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; hurry; exit 143' TERM INT HUP

push "${RUNS%%=*}" put                         # the timer is set
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { apt-get update -q && apt-get install -yq python3-pip && install_uv; } \
  || { echo "uv install failed"; exit 1; }
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1
WHY=not-run

for X in $RUNS; do
  CUR="${X%%=*}"; JOB=""; RC=""
  fresh
  if ! get "$CUR/job.py" "$W/run/job.py" || ! get "$CUR/job.py.lock" "$W/run/job.py.lock"; then RC=no-job
  elif [ "$(sha "$W/run/job.py")" != "${X#*=}" ] || [ "$(sha "$W/run/job.py.lock")" != "$LOCK_SHA" ]; then RC=bad-job
  fi
  if [ -n "$RC" ]; then pack "$CUR" "$RC"; send_all; continue; fi
  echo "${CUR##*/}: start $(date -u +%FT%TZ)"
  push "$CUR" put
  cd "$W/run"
  BEGAN=$(date +%s)                            # the job counts its time from here, as the timeout does
  HM_STARTED="$BEGAN" HM_STATUS_PATH="$ST" timeout --kill-after=__KILL_AFTER_S__ __RUN_MIN__m \
    python3 -m __RUN_ARGS__ > "$W/run/job.log" 2>&1 &
  JOB=$!
  cd "$W"
  STALLED=0; LAST=$BEGAN
  while kill -0 "$JOB" 2>/dev/null; do
    sleep __TICK_S__ & wait $!
    NOW=$(date +%s)
    M=$(stat -c %Y "$ST" 2>/dev/null || echo "$BEGAN")
    if [ "$STALLED" = 0 ] && [ $((NOW - M)) -gt __STALL_S__ ]; then
      echo "${CUR##*/}: no new step for $((NOW - M)) s, so it's stopped"
      STALLED=1; kill -TERM "$JOB" 2>/dev/null
    fi
    if [ $((NOW - LAST)) -ge __PUSH_S__ ]; then push "$CUR" once; LAST=$NOW; fi
  done
  wait "$JOB"; RC=$?; JOB=""
  [ "$STALLED" = 1 ] && RC=stalled
  push "$CUR" once                             # how it ended is known at once. Its rc waits for its files
  pack "$CUR" "$RC"; send_all
done
echo "all runs done $(date -u +%FT%TZ)"
"""


class Refused(Exception):
    """This program's own stop. Its text names files, runs and rules, never a score."""


class AwsError(Exception):
    """An aws call that failed or gave no answer. code is EC2's error code, if there's one."""

    def __init__(self, text, code=""):
        super().__init__(redact(text))
        self.code = code


# ------------------------------------------------------------------------------------------
# output, time and files
_ARN = re.compile(r"\barn:aws[a-zA-Z-]*:[^\s\"'<>]*")
_ACCT = re.compile(r"(?<![0-9A-Za-z])\d{12}(?![0-9A-Za-z])")
_KEYID = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")


def redact(s):
    """No ARN, account id, key id, bucket name or home folder (from j6)."""
    s = _ARN.sub("<arn>", str(s)).replace(BUCKET, "<bucket>").replace(ACCOUNT, "<acct>")
    home = str(Path.home())
    for h in (home.replace("\\", "\\\\"), home, home.replace("\\", "/")):
        s = s.replace(h, "<home>")
    return _KEYID.sub("<keyid>", _ACCT.sub("<acct>", s))


def say(msg=""):
    print(redact(msg), flush=True)


def _now():
    return datetime.now(timezone.utc)


def _utc(t=None):
    return R.utc_text(t or _now())


def write_synced(path, data):
    """data on disk at path: a flushed temporary file, renamed over path. The rename is tried again a few times,
    since a sync client can hold the old file for a moment (from j5)."""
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
            time.sleep(1)


def write_json(path, obj):
    write_synced(path, (json.dumps(obj, indent=1) + "\n").encode("ascii"))


# ------------------------------------------------------------------------------------------
# read-only git
def _proc(argv):
    """Every process this file starts, aws or git, one at a time."""
    return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=CALL_TIMEOUT_S)


def _git(*args, repo=None):
    r = _proc(["git", "--no-optional-locks", "-C", str(repo or ROOT), *args])
    return r.returncode, r.stdout


def resolve(commit, repo=None):
    rc, out = _git("rev-parse", "--verify", "--quiet", "%s^{commit}" % commit, repo=repo)
    sha = out.decode("ascii", "replace").strip()
    return sha if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def blob(rev, path, repo=None):
    """The committed bytes of path at rev, or None."""
    rc, out = _git("cat-file", "blob", "%s:%s" % (rev, path), repo=repo)
    return out if rc == 0 else None


def pushed(rev, repo=None):
    """rev is on a branch of the remote, as far as this clone knows. It asks git's own records, not the network."""
    rc, out = _git("branch", "-r", "--contains", rev, repo=repo)
    return rc == 0 and bool(out.strip())


def git_ignores(path):
    return _git("check-ignore", "-q", path)[0] == 0


def joint_dir():
    """The clone of the joint repository, which holds the plan: HM_JOINT_DIR, or rhob-fr-joint in the home folder."""
    return Path(os.environ.get("HM_JOINT_DIR") or Path.home() / "rhob-fr-joint")


# ------------------------------------------------------------------------------------------
# aws: one function, one command at a time
_RUN = r"(?:check|trial|main|relaunch)/\w+/"
FETCHABLE = re.compile(re.escape("s3://%s/%s/" % (BUCKET, S3_ROOT)) + _RUN + r"(?:status\.json|open/(?:meta\.json"
                       r"|tests\.jsonl|texts\.jsonl))")
UPLOADABLE = re.compile(re.escape("s3://%s/%s/" % (BUCKET, S3_ROOT)) + _RUN + r"job\.py(?:\.lock)?")
COMMANDS = {("sts", "get-caller-identity"), ("ec2", "describe-instances"), ("ec2", "describe-images"),
            ("ec2", "run-instances"), ("service-quotas", "get-service-quota"), ("cloudtrail", "lookup-events"),
            ("s3", "ls"), ("s3", "cp")}
_CALLER = {"checked": False, "allow_root": False}
AWS = shutil.which("aws") or "aws"            # Windows needs its full name


def argv_problem(args):
    """None when aws_cli() may run this command. An S3 copy names one file: job.py or its lock going up, or a run's
    status.json or one of its open files coming down. Nothing else in S3 can be read, so closed/ can't."""
    if tuple(args[:2]) not in COMMANDS:
        return "aws %s isn't a command this launcher uses" % " ".join(map(str, args[:2]))
    if args[0] == "s3" and args[1] == "ls":
        ok = list(args[2:]) == [s3_uri(""), "--recursive"]
    elif args[0] == "s3":
        two = len(args) == 4
        up = two and not args[2].startswith("s3:") and UPLOADABLE.fullmatch(args[3])
        down = two and FETCHABLE.fullmatch(args[2]) and not args[3].startswith("s3:")
        ok = up or down
    else:
        return None
    return None if ok else "that S3 path isn't one this launcher may touch"


def aws_cli(region, args):
    """Every aws command goes through here. -> (return code, stdout, stderr)."""
    why = argv_problem(args)
    if why:
        raise Refused(why)
    argv = [AWS, *args, "--region", region, "--profile", caller_profile()]
    if args[0] != "s3":
        argv += ["--output", "json"]
    elif args[1] == "cp":
        argv += ["--only-show-errors"]
    what = "aws %s %s" % tuple(args[:2])
    try:
        r = _proc(argv)
    except subprocess.TimeoutExpired:
        raise AwsError("%s gave no answer in %d s" % (what, CALL_TIMEOUT_S)) from None
    except OSError as e:
        raise AwsError("%s didn't start: %s" % (what, type(e).__name__)) from None
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def caller_profile():
    return os.environ.get("AWS_PROFILE") or "default"


def check_caller():
    """Before a command's first aws call: no access keys in the environment, and a caller in the bucket's account who
    isn't the root user, unless the author allowed that (from j6)."""
    if _CALLER["checked"]:
        return
    keys = [k for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN") if os.environ.get(k)]
    if keys:
        raise Refused("%s set in the environment: unset it, so every call uses the profile" % ", ".join(keys))
    rc, out, err = aws_cli(BUCKET_REGION, ["sts", "get-caller-identity"])
    if rc != 0:
        raise Refused("aws sts get-caller-identity failed: %s" % err.strip()[-300:])
    try:
        who = json.loads(out)
        arn, account = str(who["Arn"]), str(who["Account"])
    except (ValueError, KeyError, TypeError):
        raise Refused("aws sts get-caller-identity gave no identity") from None
    if account != ACCOUNT:
        raise Refused("the caller's account isn't the bucket's")
    if arn.endswith(":root") and not _CALLER["allow_root"]:
        raise Refused("the caller is the account's root user: pass --allow-root, which needs the author's words in "
                      "approvals.json's caller_root cell")
    _CALLER["checked"] = True


def aws(region, *args):
    """An aws command's JSON answer."""
    check_caller()
    rc, out, err = aws_cli(region, list(args))
    if rc != 0:
        m = re.search(r"An error occurred \((\w[\w.]*)\)", err)
        raise AwsError("aws %s failed: %s" % (" ".join(args[:2]), err.strip()[-600:]), m.group(1) if m else "")
    try:
        return json.loads(out) if out.strip() else {}
    except ValueError:
        raise AwsError("aws %s answered with something that isn't JSON" % " ".join(args[:2])) from None


def s3_uri(key):
    """The address of a key below e1/hm/. It holds the bucket's name, so only redacted text may show it."""
    return "s3://%s/%s/%s" % (BUCKET, S3_ROOT, key)


def s3_copy(src, dst):
    check_caller()
    rc, _, err = aws_cli(BUCKET_REGION, ["s3", "cp", src, dst])
    if rc != 0:
        raise AwsError("an S3 copy failed: %s" % err.strip()[-300:])


def fetch(key):
    """The bytes of one S3 file below e1/hm/. argv_problem() decides which ones there can be."""
    with tempfile.TemporaryDirectory(prefix="hm_get_") as td:
        path = Path(td) / "file"
        s3_copy(s3_uri(key), str(path))
        return path.read_bytes()


def s3_listing():
    """{key below e1/hm/: its size}."""
    check_caller()
    rc, out, err = aws_cli(BUCKET_REGION, ["s3", "ls", s3_uri(""), "--recursive"])
    if rc not in (0, 1) or err.strip():            # rc 1 and no error: nothing there yet
        raise AwsError("aws s3 ls failed: %s" % err.strip()[-300:])
    names = {}
    for ln in out.splitlines():
        parts = ln.split(None, 3)
        if len(parts) == 4 and parts[3].startswith(S3_ROOT + "/"):
            names[parts[3][len(S3_ROOT) + 1:]] = int(parts[2])
    return names


def instances(answer):
    return [i for r in answer.get("Reservations") or [] for i in r.get("Instances") or []]


# ------------------------------------------------------------------------------------------
# the ledger and its lock
def ledger_path():
    return RUNS / "state" / "ledger.json"


def read_ledger():
    """The entries, oldest first. A file that doesn't read stops everything."""
    try:
        d = json.loads(ledger_path().read_text(encoding="ascii"))
    except FileNotFoundError:
        return []
    except ValueError:
        d = None
    if not isinstance(d, list) or not all(isinstance(e, dict) and e.get("outcome") in (
            "in_flight", "started", "no_capacity", "none_started") for e in d):
        raise Refused("runs/hm/state/ledger.json doesn't read. Restore it by hand")
    return d


class Lock:
    """launch.lock, for every command that talks to AWS, since two at once can break the sign-in. A killed command
    leaves it. It can be deleted once no launcher is running: the ledger itself says what's in flight."""

    def __enter__(self):
        self.path = RUNS / "state" / "launch.lock"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise Refused("runs/hm/state/launch.lock exists (%s): another command is running, or one was killed. If "
                          "none is running, delete the file and run STAGE --status"
                          % self.path.read_text(encoding="ascii", errors="replace").strip()) from None
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write("pid %d, since %s\n" % (os.getpid(), _utc()))

    def __exit__(self, *exc):
        for wait in (0.2, 0.5, 1, 2, None):        # a sync client can hold the file for a moment
            try:
                return self.path.unlink(missing_ok=True)
            except OSError:
                if wait:
                    time.sleep(wait)
        say("launch.lock can't be deleted. This command is done, and what it said above holds. Delete the file by "
            "hand before the next one")


def key_of(row):
    return "%s/%s" % (row["stage"], row["run_id"])


# ------------------------------------------------------------------------------------------
# the checks that need only git and local files. c holds what they work out
def json_at(rev, path):
    return R.read_json(blob(rev, path)) or {}


def frozen_list(data):
    """{path in the repository: SHA-256} from FROZEN.sha256's bytes, or None when a line doesn't read. It has
    sha256sum's form, and its paths are relative to this folder."""
    out = {}
    for ln in data.decode("ascii", "replace").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](\S+)", ln)
        path = m and posixpath.normpath(FOLDER + "/" + m.group(2))
        if m is None or path in out:
            return None
        out[path] = m.group(1)
    return out


def code_problems(c):
    """The commit is pushed, FROZEN.sha256 lists every code and case file as it is there, and the working tree has
    the same files, so what runs here is what was frozen."""
    out = [] if pushed(c.commit) else ["commit %s isn't on a branch of the remote" % c.commit[:12]]
    there = _git("ls-tree", "-r", "--name-only", c.commit, FOLDER + "/")[1].decode("utf-8", "replace").splitlines()
    need = {n for n in there if n.endswith(".py") or n == DEVIATIONS} | ALSO_FROZEN
    frozen = blob(c.commit, FROZEN)
    if frozen is None:
        return out + ["%s isn't in the commit" % FROZEN]
    c.frozen_sha256, c.frozen = R.sha256(frozen), frozen_list(frozen)
    if c.frozen is None:
        return out + ["%s has a line that doesn't read" % FROZEN]
    listed = c.frozen
    out += ["%s isn't listed in FROZEN.sha256" % n for n in sorted(need - set(listed))]
    out += ["%s isn't in the commit" % n for n in sorted(
        {p.relative_to(ROOT).as_posix() for p in HERE.rglob("*.py")} - set(there))]
    for n in sorted(set(listed) | {FROZEN, PINS, APPROVALS, FR1_LAUNCHER}):
        data, here = blob(c.commit, n), ROOT / n
        if n in listed and (data is None or R.sha256(data) != listed[n]):
            out.append("%s at the commit isn't the one FROZEN.sha256 names" % n)
        elif data is None or not here.is_file() or here.read_bytes() != data:
            out.append("%s in the working tree isn't the committed one, byte for byte" % n)
    return out


def pin_problems(c):
    """Every pin this stage needs is filled and is the hash of the file it names. c.pinned gets the files' bytes."""
    pins, out, c.pinned = json_at(c.commit, PINS), [], {}
    if pins.get("schema") != "hm.pins/1":
        return ["pins.json isn't an hm.pins/1 file at the commit"]
    need = ["plan", "cases", "lock"] + ["selection"] * (c.stage != "check") + ["trial_report"] * (
        c.stage in ("main", "relaunch") or (c.stage == "trial" and bool(started(c, "trial"))))
    for name in need:
        cell = pins.get(name) or {}
        repo, rev = (joint_dir(), cell.get("commit") or "") if name == "plan" else (None, c.commit)
        if not cell.get("sha256") or not cell.get("path"):
            out.append("pins.json: %s is empty" % name)
        elif name == "plan" and not (re.fullmatch(r"[0-9a-f]{40}", rev) and pushed(rev, repo)):
            out.append("pins.json: the plan's commit isn't on a branch of the joint repository's remote")
        else:
            data = blob(rev, cell["path"], repo)
            if data is None or R.sha256(data) != cell["sha256"]:
                out.append("pins.json: %s isn't the hash of %s at its commit" % (name, cell["path"]))
            else:
                c.pinned[name] = data
    if b"NOT FROZEN" in c.pinned.get("plan", b"")[:1000]:      # its status line, near the top
        out.append("the pinned plan still calls itself NOT FROZEN")
    return out


def collected(stage, run_id):
    """collected.json of a run, or None."""
    p = RUNS / stage / run_id / "collected.json"
    return R.read_json(p.read_bytes()) if p.is_file() else None


def started(c, stage):
    """The ledger's entries of the instances that this stage has started, oldest first."""
    return [e for e in c.ledger if e["stage"] == stage and e["outcome"] == "started"]


def look_made(c):
    """How it's known that the opening look has been made, or None. A LOOK.json counts in this folder, in the commit,
    and in any other commit that git still knows. So checking out an older commit doesn't undo the look."""
    here = HERE / "LOOK.json"
    data = here.read_bytes() if here.is_file() else blob(c.commit, LOOK)
    if data is not None:
        return "it says %r" % ((R.read_json(data) or {}).get("look") or {}).get("outcome")
    rc, out = _git("rev-list", "--all", "--reflog", "-n", "1", "--", LOOK)
    if rc != 0:
        raise Refused("git can't say whether any commit has LOOK.json")
    return "commit %s has LOOK.json" % out.decode("ascii")[:12] if out.strip() else None


def order_problems(c):
    """What has to come first, and c.todo: the rows still to launch, a list for each instance."""
    lost = [e["stage"] for e in c.ledger if e["outcome"] == "in_flight"]
    if lost:
        return ["a launch's answer was lost: run %s --status until it's settled" % lost[0]]
    known = look_made(c)
    if known:                                  # a stop, an undecided one too, and a go: stage A is over
        return ["the opening look has been made: %s. Nothing launches after it" % known]
    checks, trials = started(c, "check"), started(c, "trial")
    if c.stage == "check":
        c.todo = [R.check_rows(len(checks))]
        return again_problems(c, checks)
    sel = R.read_json(c.pinned["selection"]) or {}
    made = {(collected("check", e["runs"][0]["run_id"]) or {}).get("meta_sha256"): e for e in checks}
    check = made.get(sel.get("check_meta_sha256") or "none")
    if check is None:
        return ["the pinned selection wasn't made from a check that finished and was collected here"]
    R.check_selection(sel)                     # one that doesn't say go ends stage A
    if blob(check["commit"], CASES) != c.pinned["cases"]:
        return ["the cases changed since the check, so its start rates don't hold"]
    if c.stage == "trial":
        c.todo = [R.trial_rows(sel, len(trials))]
        return again_problems(c, trials) if trials else write_up_problems(c, check)
    rows = R.main_rows(sel)
    out = trial_problems(c, sel, trials, len(rows))
    if c.stage == "main":
        was = {r["run_id"] for e in started(c, "main") for r in e["runs"]}
        c.todo = [b for b in R.by_instance(rows) if not {r["run_id"] for r in b} <= was]
        out += ["%s was launched before, and no run id is launched twice" % r["run_id"]
                for b in c.todo for r in b if r["run_id"] in was]
        return out if c.todo else out + ["every main run has been launched"]
    records = {r["run_id"]: collected("main", r["run_id"]) for r in rows}
    waiting = sum(rec is None for rec in records.values())
    if waiting:
        return out + ["%d main runs aren't over or aren't collected, and relaunches go in the list's order" % waiting]
    had = [r["relaunch_of"] for e in started(c, "relaunch") for r in e["runs"]]
    c.todo = [[r] for r in R.relaunch_rows(rows, [i for i, rec in records.items() if not rec["whole"]], had,
                                           len(trials))]
    return out if c.todo else out + ["no main run is left that may have a relaunch"]


def write_up_problems(c, old):
    """What the write-up lacks when a frozen file changed since the launch of ledger entry old: a DEVIATIONS.md in the
    commit that gives the new SHA-256 of every file that changed."""
    if c.frozen_sha256 == old["frozen_sha256"]:
        return []
    text = blob(c.commit, DEVIATIONS)
    if text is None:
        return ["FROZEN.sha256 changed since %s, and DEVIATIONS.md isn't in the commit. It has to say why, with the "
                "new hashes" % old["runs"][0]["run_id"]]
    was = frozen_list(blob(old["commit"], FROZEN))
    return ["DEVIATIONS.md doesn't give the new SHA-256 of %s" % n for n, h in sorted(c.frozen.items())
            if n != DEVIATIONS and was.get(n) != h and h.encode("ascii") not in text]


def again_problems(c, before):
    """Why the check or the trial can't run now. before: the times it has run. A second time takes a first one that's
    over and that left no whole result (the check) or had a fault (the trial), new words from the author, and a commit
    with new hashes and a DEVIATIONS.md that gives the new SHA-256 of every file that changed."""
    if not before:
        return []
    first, run_id = before[0], before[0]["runs"][0]["run_id"]
    rec = collected(c.stage, run_id)
    if first["hours"] is None or rec is None:
        return ["%s isn't over or isn't collected" % run_id]
    if c.stage == "check" and rec["whole"]:
        return ["the check has finished, and a finished check is final. If its selection doesn't say go, stage A "
                "ends there"]
    if c.stage == "trial":
        said, _ = trial_outcome(c, first)
        if said != "fault":
            return ["the trial's report says %r, and only a fault is followed by a second trial" % said]
    out = []
    if first["approval"]["words"] == (c.appr.get(c.stage) or {}).get("words"):
        out.append("%s has had its launch. Another one needs new words from the author" % c.stage)
    if blob(first["commit"], CASES) != c.pinned["cases"]:
        out.append("the cases changed since %s, and a second try keeps them" % run_id)
    if c.stage == "trial" and first["selection_sha256"] != R.sha256(c.pinned["selection"]):
        out.append("the pinned selection isn't the one that %s began with" % run_id)
    if blob(c.commit, DEVIATIONS) is None:
        return out + ["DEVIATIONS.md isn't in the commit. It has to say what the fault was, with the new hashes"]
    if c.frozen_sha256 == first["frozen_sha256"]:
        return out + ["FROZEN.sha256 is still the one of %s, so there are no new hashes" % run_id]
    return out + write_up_problems(c, first)


def trial_outcome(c, e):
    """What the pinned report says about the trial of ledger entry e: (pass, slow or fault, the trial's seconds). It
    has to be about that trial, and it can't say more than the trial's own files allow. One that left no whole result
    is a fault, and its time decides between a pass, a slow one and a fault."""
    run_id = e["runs"][0]["run_id"]
    rec, report, seconds = collected("trial", run_id), R.read_json(c.pinned["trial_report"]) or {}, None
    if rec is None:
        raise Refused("%s isn't over or isn't collected" % run_id)
    if rec["whole"]:
        seconds = R.read_json((RUNS / "trial" / run_id / META).read_bytes())["seconds"]["total"]
    if report.get("meta_sha256") != rec["meta_sha256"]:
        raise Refused("the trial's report isn't about the last trial that was collected here")
    if report.get("pay_failed"):
        raise Refused("a pay check failed in the trial. That ends the study, and nothing launches any more")
    if report.get("outcome") not in ("fault", R.outcome_by_time(seconds)):
        raise Refused("the trial's report says %r, and that doesn't fit the trial's files or its time"
                      % report.get("outcome"))
    return report["outcome"], seconds


def trial_problems(c, sel, trials, n_runs):
    """Main needs a last trial that passed, or a slow one and the author's words on the new price. The code, the
    cases, the lock, the judge and the selection are still that trial's."""
    if not trials:
        return ["no trial was launched from here"]
    last, out = trials[-1], []
    said, seconds = trial_outcome(c, last)
    if said == "fault":
        out.append("the trial failed. " + (
            "It may run once more: trial --commit C, with DEVIATIONS.md in C" if len(trials) == 1
            else "It was the second one, and that ends stage A"))
    elif said == "slow":
        price = R.new_price(n_runs, seconds)
        if not R.names_price(c.appr.get("main"), price):
            c.missing.append("approvals.json: main's words don't name the new price. The trial took %.1f minutes, "
                             "and at that pace main's %d runs come to %s" % (seconds / 60.0, n_runs, price))
    if (last["frozen_sha256"], last["lock_sha256"], last["runs"][0]["judge"]) != (
            c.frozen_sha256, R.sha256(c.pinned["lock"]), sel["judge"]):
        out.append("the code, the cases, the lock or the judge changed since the trial")
    if any(e["selection_sha256"] != R.sha256(c.pinned["selection"]) for e in [last, *started(c, "main")]):
        out.append("the pinned selection isn't the one that the trial and main began with")
    return out


def bake_problems(c):
    """Bake each run's job into c.tmp. c.job_sha has the hash of each job.py."""
    import hm_bake
    out, c.job_sha = [], {}
    judge = R.JUDGES.index(c.todo[0][0]["judge"] or "main")
    used = R.MODELS if c.stage == "check" else [R.MODELS[judge], R.MODELS[2]]      # the last one is the policy
    for row in (r for b in c.todo for r in b):
        try:
            text = hm_bake.bake("check" if c.stage == "check" else "train", dict(row), c.commit)
        except hm_bake.BadBake as e:
            return ["%s can't be baked: %s" % (row["run_id"], e)]
        out += ["%s: the baked job doesn't name %s at its revision" % (row["run_id"], m["repo"]) for m in used
                if m["repo"] not in text or m["revision"] not in text]
        out += [] if '"%s"' % OUT in text else ["%s: the baked job doesn't write to %s" % (row["run_id"], OUT)]
        folder = Path(c.tmp) / row["run_id"]
        folder.mkdir()
        (folder / "job.py").write_bytes(text.encode("ascii"))
        (folder / "job.py.lock").write_bytes(c.pinned["lock"])
        c.job_sha[row["run_id"]] = R.sha256(text.encode("ascii"))
    return out


def local_problems(c):
    """Every reason that git and the local files give."""
    out = code_problems(c) + pin_problems(c)
    if not git_ignores("runs/hm/state/ledger.json"):
        out.append("git doesn't ignore runs/hm/")
    if out:
        return out                             # the rest reads the files these were about
    c.appr = json_at(c.commit, APPROVALS)
    need = [c.stage, "download", "outside_read"] + ["caller_root"] * c.allow_root
    c.missing = [w for name in need for w in R.cell_problems(c.appr, name, _now())]
    try:
        out = order_problems(c)                # it can add to c.missing
    except (Refused, R.BadRuns) as e:
        out = [str(e)]
    if c.submit or (c.allow_root and R.cell_problems(c.appr, "caller_root", _now())):
        out = c.missing + out
    return out or bake_problems(c)


# ------------------------------------------------------------------------------------------
# what became of the instances
def look(ledger):
    """Ask EC2 and S3 about each instance whose hours aren't final, and note the answers in its entry: "status" gets
    each run's latest one, and "hours" the instance's own once it has ended. A failed pay check stays one, whatever
    comes later. An instance that EC2 lists as up isn't over, even if its hours were final. Then a run of it that was
    collected as a crash has to be collected again. -> ({instance id: its state}, the S3 listing, [what's odd about a
    live instance with this study's tag, and stops a launch])."""
    seen, states, odd = {}, {}, []
    for region in REGION_ORDER:
        for i in instances(aws(
                region, "ec2", "describe-instances", "--filters", "Name=tag:Project,Values=%s" % PROJECT,
                "Name=instance-state-name,Values=pending,running,stopping,shutting-down,stopped")):
            seen[i["InstanceId"]] = i
            mine = [e for e in ledger if e["instance_id"] == i["InstanceId"]]
            if not mine:
                odd.append("instance %s in %s has this stage's tag and isn't in the ledger" % (
                    i["InstanceId"], region))
            elif mine[0]["hours"] is not None:
                odd.append("%s is up, though its hours were final. They're measured again: run %s --status, and "
                           "--collect once it has ended" % (i["InstanceId"], mine[0]["stage"]))
                R.reopen(mine[0])
                for r in mine[0]["runs"]:
                    p, rec = RUNS / r["stage"] / r["run_id"] / "collected.json", collected(r["stage"], r["run_id"])
                    if rec and not rec["whole"] and rec["status"]["state"] != "pay_fault":
                        os.replace(p, p.with_name("collected_too_early.json"))
    todo = [e for e in ledger if e["outcome"] == "started" and e["hours"] is None]
    for region in sorted({e["region"] for e in todo}):
        ids = ",".join(e["instance_id"] for e in todo if e["region"] == region)
        for i in instances(aws(region, "ec2", "describe-instances", "--filters", "Name=instance-id,Values=%s" % ids)):
            seen[i["InstanceId"]] = i
    names = s3_listing()
    for e in todo:
        for r in e["runs"]:
            key = key_of(r) + "/status.json"
            if key in names and not R.over(e, r["run_id"]):
                got, was = R.parse_status(fetch(key), r["run_id"]), e["status"].get(r["run_id"])
                if got and was and was["state"] == "pay_fault":
                    got["state"] = "pay_fault"
                e["status"][r["run_id"]] = got or was
        states[e["instance_id"]] = R.close(e, seen.get(e["instance_id"]), _now())
    return states, s3_listing(), odd           # listed again, since a run may have ended in between


def terminate_cmd(e):
    return "aws ec2 terminate-instances --region %s --instance-ids %s --profile %s" % (
        e["region"], e["instance_id"], caller_profile())


def alarms(ledger):
    """What stops every later launch: a failed pay check, or an instance that outlived its timer."""
    out = ["%s has a failed pay check. That ends the study, and nothing launches any more" % rid
           for e in ledger for rid, x in e["status"].items() if x and x["state"] == "pay_fault"]
    return out + ["%s is up long past its timer and costs money. End it: %s" % (e["instance_id"], terminate_cmd(e))
                  for e in ledger if e["outcome"] == "started" and R.overdue(e)]


# ------------------------------------------------------------------------------------------
# the checks that ask AWS, all of them read-only
def quota_room(region, mine=()):
    """How many more instances fit under the region's on-demand G and VT quota, beside every live one there, whoever
    started it. mine: ids this command just started, counted even if EC2 doesn't list them yet (from j5)."""
    quota = float(aws(region, "service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code",
                      QUOTA_CODE)["Quota"]["Value"])
    live = [i for i in instances(aws(
        region, "ec2", "describe-instances", "--filters", "Name=instance-type,Values=g*,vt*",
        "Name=instance-state-name,Values=pending,running,stopping,shutting-down"))
        if i.get("InstanceLifecycle") != "spot"]
    used = sum(int(i["CpuOptions"]["CoreCount"]) * int(i["CpuOptions"]["ThreadsPerCore"]) for i in live)
    used += VCPUS * len(set(mine) - {i["InstanceId"] for i in live})
    return max(int((quota - used) // VCPUS), 0)


def aws_problems(c):
    """c.regions gets the regions with room, in order."""
    _, names, odd = look(c.ledger)
    ceiling = R.LIMIT_USD if R.cell_problems(c.appr, c.stage, _now()) else c.appr[c.stage]["usd"]
    out = alarms(c.ledger) + odd + R.money_problems(c.ledger, c.stage, c.todo, ceiling)
    out += ["%s ended without a last word, so its pay checks aren't known. Run %s --collect first" % (
        r["run_id"], e["stage"]) for e in c.ledger for r in e["runs"]
        if (e["status"].get(r["run_id"]) or {}).get("rc") == "lost" and not collected(e["stage"], r["run_id"])]
    known = {key_of(r) for e in c.ledger if e["outcome"] == "started" for r in e["runs"]}
    there = {"/".join(n.split("/")[:2]) for n in names if not n.endswith(JOB_FILES)}
    out += ["S3 holds files of %s, which the ledger doesn't have as started" % k for k in sorted(there - known)]
    for region in REGION_ORDER:
        room = quota_room(region)
        say("  %s: room under the quota for %d more" % (region, room))
        if not room:
            continue
        c.regions.append(region)
        images = aws(region, "ec2", "describe-images", "--image-ids", REGIONS[region]["ami"]).get("Images") or []
        if [i.get("State") for i in images] != ["available"]:
            out.append("%s: the machine image isn't available" % region)
        subnet = next(iter(REGIONS[region]["subnets"].values()))
        try:
            run_instances(c.todo[0], region, subnet, client_token("dry run|" + _utc(), region, subnet),
                          user_data(c, c.todo[0]), "--dry-run")
            out.append("%s: the RunInstances dry run gave no answer that reads" % region)
        except AwsError as e:
            if e.code != "DryRunOperation":
                out.append("%s: the RunInstances dry run failed: %s" % (region, e))
    return out if c.regions else out + ["no region has quota for one more instance"]


# ------------------------------------------------------------------------------------------
# what is sent to EC2
def render(runs, lock_sha256, **over):
    """One instance's user data. runs: [(stage/run id, job.py's SHA-256)] in running order. over changes a value by
    its placeholder's name, for the tests (from j5)."""
    subs = {"__TIMER_MIN__": R.timer_min(len(runs)), "__N__": len(runs), "__RUN_MIN__": R.RUN_MIN,
            "__PER_BOOT__": "/var/lib/cloud/scripts/per-boot/hm-stop.sh", "__BUCKET_REGION__": BUCKET_REGION,
            "__WORKDIR__": "/opt/hm", "__OUT__": OUT, "__S3_ROOT__": s3_uri("").rstrip("/"),
            "__LOCK_SHA256__": lock_sha256, "__RUNS__": " ".join("%s=%s" % x for x in runs), "__COPY_S__": 120,
            "__WAITS__": "5 15 30 60", "__FINAL_WAITS__": "30 60 120 240 450", "__GRACE_S__": 30,
            "__UV_VERSION__": UV_VERSION, "__UV_SHA256__": UV_WHEEL_SHA256, "__KILL_AFTER_S__": KILL_AFTER_S,
            "__RUN_ARGS__": RUN_ARGS, "__TICK_S__": 60, "__STALL_S__": STALL_MIN * 60, "__PUSH_S__": 300}
    if not runs or not set(over) <= set(subs):
        raise Refused("the user data's values aren't the ones it takes")
    ud = USER_DATA
    for k, v in dict(subs, **over).items():
        if k not in ud:
            raise Refused("the user data has no place for %s" % k)
        ud = ud.replace(k, str(v))
    if re.search(r"__[A-Z][A-Z0-9_]*__", ud) or len(ud.encode("ascii")) >= 16384:
        raise Refused("the user data has a value left unfilled, or it's over EC2's limit")
    return ud


def user_data(c, rows):
    return render([(key_of(r), c.job_sha[r["run_id"]]) for r in rows], R.sha256(c.pinned["lock"]))


def client_token(seed, region, subnet):
    """RunInstances' ClientToken. EC2 answers a repeat of the same request with the instance it already started, so
    the CLI's own retries can't start two (from j5)."""
    return R.sha256(("%s|%s|%s" % (seed, region, subnet)).encode("ascii"))


def tokens(seed, region):
    return [client_token(seed, region, s) for s in REGIONS[region]["subnets"].values()]


def run_spec(rows, region, subnet, token):
    """One on-demand instance that terminates when it shuts down (from j5)."""
    stage = rows[0]["stage"]
    tags = {"Name": "fr-hm-%s-%d" % (stage, rows[0]["instance"]), "Project": PROJECT, "Stage": stage}
    return {"ImageId": REGIONS[region]["ami"], "InstanceType": ITYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance",
                                   "Tags": [{"Key": k, "Value": v} for k, v in tags.items()]}],
            "SubnetId": subnet, "ClientToken": token}


def run_instances(rows, region, subnet, token, text, *flags):
    with tempfile.TemporaryDirectory(prefix="hm_ec2_") as td:
        spec, ud = Path(td) / "spec.json", Path(td) / "userdata.sh"
        spec.write_text(json.dumps(run_spec(rows, region, subnet, token)), encoding="ascii")
        ud.write_bytes(text.encode("ascii"))
        return aws(region, "ec2", "run-instances", *flags, "--cli-input-json", "file://" + spec.as_posix(),
                   "--user-data", "file://" + ud.as_posix())


# ------------------------------------------------------------------------------------------
# the launch
def new_entry(c, rows, regions):
    n = len(c.ledger) + 1
    return {"n": n, "stage": c.stage, "outcome": "in_flight", "utc": _utc(), "commit": c.commit,
            "frozen_sha256": c.frozen_sha256, "lock_sha256": R.sha256(c.pinned["lock"]),
            "selection_sha256": R.sha256(c.pinned["selection"]) if "selection" in c.pinned else None,
            "approval": {k: c.appr[c.stage][k] for k in ("question", "words", "usd")},
            "seed": "hm|%s|%s|n%d|%s" % (c.commit, c.stage, n, ",".join(r["run_id"] for r in rows)),
            "regions": regions, "runs": [dict(r, job_sha256=c.job_sha[r["run_id"]]) for r in rows],
            "instance_id": None, "region": None, "launched_utc": None, "alive_h": 0.0, "hours": None, "status": {}}


def launch_one(e, text):
    """One instance: the regions in order, each one's subnets in order, a client token for each. A capacity code means
    that EC2 started nothing for that token, so the next subnet is tried. Any other error goes up, since it can't show
    that nothing started. -> (instance id or None, region, misses) (from j5)."""
    misses = []
    for region in e["regions"]:
        for az, subnet in REGIONS[region]["subnets"].items():
            if R.hours(_now(), R.parse_utc(e["utc"])) > TRY_H:
                raise Refused("this launch's ledger entry is over %g h old, so it may be settled already" % TRY_H)
            try:
                d = run_instances(e["runs"], region, subnet, client_token(e["seed"], region, subnet), text)
            except AwsError as err:
                if err.code not in CAPACITY_CODES:
                    raise
                misses.append("%s: %s" % (az, err.code))
                if err.code == "VcpuLimitExceeded":      # a quota of the whole region
                    break
                continue
            ids = [i["InstanceId"] for i in d.get("Instances") or []]
            if len(ids) != 1:
                raise AwsError("RunInstances answered without one instance id")
            return ids[0], region, misses
    return None, None, misses


def launch_all(c):
    """SPENDS. The caller holds the lock, and every check has passed. For each instance: its jobs go up, its entry
    goes to disk as in_flight, RunInstances is called, and the answer goes to disk. It stops at the first instance
    that finds no quota or no capacity. A later --submit goes on from there."""
    mine, done = {}, 0
    for rows in c.todo:
        ids = " then ".join(r["run_id"] for r in rows)
        regions = [x for x in c.regions if quota_room(x, mine.get(x, ()))]
        if not regions:
            say("NOT LAUNCHED: no region has quota left for %s. Run this again later" % ids)
            break
        text = user_data(c, rows)
        for r in rows:
            for name in JOB_FILES:
                s3_copy(str(Path(c.tmp) / r["run_id"] / name), s3_uri("%s/%s" % (key_of(r), name)))
        e = new_entry(c, rows, regions)
        write_json(ledger_path(), c.ledger + [e])
        try:
            iid, region, misses = launch_one(e, text)
            e.update(outcome="started" if iid else "no_capacity", instance_id=iid, region=region,
                     launched_utc=_utc() if iid else None)
            write_json(ledger_path(), c.ledger + [e])
        except BaseException as err:           # Ctrl+C too. On disk the entry stays in_flight
            say("STOPPED (%s) while launching %s. %s. Run %s --status now" % (
                type(err).__name__, ids, "%s is up and the ledger doesn't have it yet. To end it by hand: %s" % (
                    e["instance_id"], terminate_cmd(e)) if e["instance_id"]
                else "EC2's answer is missing. An instance may be up", c.stage))
            raise
        c.ledger.append(e)
        if not iid:
            say("NOT LAUNCHED: %s found no capacity (%s). Run this again later" % (ids, ", ".join(misses)))
            break
        mine.setdefault(region, []).append(iid)
        done += 1
        say("LAUNCHED %s as %s in %s. Its timer ends it by %s, at most USD %.2f. To end it by hand: %s" % (
            ids, iid, region, _utc(_now() + timedelta(hours=R.worst_h(len(rows)) + R.LATE_H)),
            R.worst_h(len(rows)) * R.RATE_USD_H, terminate_cmd(e)))
    say("%d of %d instances launched. Look at them with %s --status after 15 minutes, and then every 10 or so" % (
        done, len(c.todo), c.stage))
    return 0 if done == len(c.todo) else 1


def launch(a):
    """The dry run, or with --submit the launch."""
    commit = resolve(a.commit)
    if commit is None:
        raise Refused("commit %s is unknown" % a.commit)
    c = SimpleNamespace(stage=a.stage, commit=commit, allow_root=a.allow_root, submit=a.submit, ledger=read_ledger(),
                        todo=[], regions=[], missing=[])
    with tempfile.TemporaryDirectory(prefix="hm_bake_") as c.tmp:
        fail = local_problems(c)
        for b in c.todo:
            say("  instance %d, at most %d minutes and USD %.2f: %s" % (
                b[0]["instance"], R.timer_min(len(b)), R.worst_h(len(b)) * R.RATE_USD_H,
                ", ".join(r["run_id"] for r in b)))
        if fail:
            say("AWS wasn't asked, since a local check failed")
        else:
            _CALLER["allow_root"] = a.allow_root
            fail = aws_problems(c)
        for w in fail:
            say("REFUSE: %s" % w)
        if a.submit and not fail:
            return launch_all(c)
    if not a.submit:
        for w in c.missing:
            say("STILL NEEDED before --submit: %s" % w)
    say("%s of %s at %s: %s. Nothing was uploaded or launched" % (
        "SUBMIT" if a.submit else "DRY RUN", a.stage, commit[:12], "refused" if fail else "every other check passes"
        if c.missing else "every check passes"))
    return 1 if fail or c.missing else 0


# ------------------------------------------------------------------------------------------
# settling a launch whose answer was lost
def trail_start(e, region):
    """What CloudTrail has of a successful RunInstances with one of the entry's tokens: (instance id or None, time),
    or None (from j5)."""
    got = aws(region, "cloudtrail", "lookup-events", "--lookup-attributes",
              "AttributeKey=EventName,AttributeValue=RunInstances", "--start-time",
              _utc(R.parse_utc(e["utc"]) - timedelta(hours=1)))
    for x in got.get("Events") or []:
        raw = x.get("CloudTrailEvent") or "{}"
        ev = json.loads(raw)
        if any(t in raw for t in tokens(e["seed"], region)) and not ev.get("errorCode"):
            items = ((ev.get("responseElements") or {}).get("instancesSet") or {}).get("items") or [{}]
            return items[0].get("instanceId"), ev.get("eventTime")
    return None


def settle(e):
    """Find out what an in_flight entry started (from j5). "None started" needs SETTLE_H to be over, and an empty
    answer from EC2, CloudTrail and S3."""
    found = []
    for region in e["regions"]:
        found += [(i["InstanceId"], region, i.get("LaunchTime")) for i in instances(aws(
            region, "ec2", "describe-instances", "--filters",
            "Name=client-token,Values=%s" % ",".join(tokens(e["seed"], region))))]
    ready = R.parse_utc(e["utc"]) + timedelta(hours=SETTLE_H)
    if not found and _now() < ready:
        say("a launch's answer is still missing: EC2 lists nothing yet. Run --status again after %s" % _utc(ready))
        return
    if not found:
        starts = [(trail_start(e, region), region) for region in e["regions"]]
        found = [(s[0], region, s[1]) for s, region in starts if s]
    if len(found) > 1 or (found and not found[0][0]):
        raise Refused("the lost launch can't be settled: %d instances show its tokens. Ask the author" % len(found))
    if found:
        iid, region, t = found[0]
        e.update(outcome="started", instance_id=iid, region=region, launched_utc=_utc(R.parse_utc(t)))
        say("settled: the lost launch started %s in %s" % (iid, region))
        return
    names = s3_listing()
    if any(n.startswith(key_of(r) + "/") and not n.endswith(JOB_FILES) for r in e["runs"] for n in names):
        raise Refused("the lost launch can't be settled: S3 holds files an instance wrote. Ask the author")
    e.update(outcome="none_started")
    say("settled: the lost launch started nothing")


def refresh():
    """The ledger with the lost launches settled and every instance looked at, saved. The caller holds the lock.
    -> (ledger, {instance id: its state}, the S3 listing, what look() finds odd)."""
    ledger = read_ledger()
    for e in ledger:
        if e["outcome"] == "in_flight":
            settle(e)
            write_json(ledger_path(), ledger)
    found = look(ledger)
    write_json(ledger_path(), ledger)
    return (ledger, *found)


# ------------------------------------------------------------------------------------------
# --status and --collect
def print_status(stage):
    with Lock():
        ledger, states, _, odd = refresh()
    for e in ledger:
        if e["stage"] != stage or e["outcome"] != "started":
            continue
        say("%s in %s, launched %s: %s, %s" % (
            e["instance_id"], e["region"], e["launched_utc"], states.get(e["instance_id"], "ended"),
            "%.2f h" % e["hours"] if e["hours"] is not None else "at least %.2f h so far" % e["alive_h"]))
        for r in e["runs"]:
            x = e["status"].get(r["run_id"])
            say("  %-44s %s" % (r["run_id"], "%s, step %s, rc %s, %s%s" % (
                x["state"], x["step"], x["rc"], x["ts"], ", " + x["error"] if x["error"] else "")
                if x else "nothing yet"))
        if e["hours"] is None and e["alive_h"] > NO_WORD_H and not e["status"].get(e["runs"][0]["run_id"]):
            say("  WARNING: no word from it in %.0f minutes, so its shutdown timer may not be set. Look once more in "
                "5 minutes. If there's still nothing, end it: %s" % (e["alive_h"] * 60, terminate_cmd(e)))
    say("used by ended instances: USD %.2f. With the others at their whole timers: USD %.2f of %g" % (
        sum(e["hours"] or 0 for e in ledger) * R.RATE_USD_H, sum(map(R.counted_h, ledger)) * R.RATE_USD_H,
        R.LIMIT_USD))
    for w in alarms(ledger) + odd:
        say("WARNING: %s" % w)
    if any(x and x["state"] == "pay_fault" for e in ledger for x in e["status"].values()):
        for e in ledger:
            if e["outcome"] == "started" and e["hours"] is None:
                say("WARNING: %s is still up, and the study is over. End it: %s" % (
                    e["instance_id"], terminate_cmd(e)))
    return 0


def collect_run(ledger, e, row, names):
    """One ended run: its three open files, checked, and collected.json last. It's "whole" when meta.json is there and
    everything fits. A run that isn't whole is a crash, unless a pay check failed. That's looked up in tests.jsonl,
    since the last status may never have arrived. The closed files stay in S3: their sizes and hashes are written down
    as meta.json gives them, and job.log's size as S3 lists it."""
    key, folder = key_of(row) + "/", RUNS / row["stage"] / row["run_id"]
    got = {n: fetch(key + n) for n in (META, *R.OPEN_FILES) if key + n in names}
    shut = {n[len(key):]: size for n, size in names.items() if n.startswith(key + "closed/")}
    meta = R.read_json(got.get(META))
    why = R.meta_problem(meta, row, e["commit"], got, shut) if META in got else "it left no meta.json"
    if R.pay_failed(got.get("open/tests.jsonl")):
        e["status"][row["run_id"]]["state"] = "pay_fault"
        write_json(ledger_path(), ledger)      # first, so nothing launches even if this stops here
    if why is None:
        for n, b in got.items():
            if (folder / n).exists() and (folder / n).read_bytes() != b:
                raise Refused("%s: %s was collected before with other bytes" % (row["run_id"], n))
            write_synced(folder / n, b)
    rec = {"schema": "hm.collected/1", "stage": row["stage"], "run_id": row["run_id"], "whole": why is None,
           "why": why, "status": e["status"][row["run_id"]], "meta_sha256": None if why else R.sha256(got[META]),
           "closed": {n: {"bytes": size, "sha256": None if why else meta["files"].get(n)}
                      for n, size in shut.items()}}
    write_json(folder / "collected.json", rec)
    return rec


def collect(stage):
    """Every run of the stage that has ended and isn't collected yet."""
    if not git_ignores("runs/hm/%s/x/open/tests.jsonl" % stage):
        raise Refused("git doesn't ignore runs/hm/")
    with Lock():
        ledger, _, names, odd = refresh()
        for e in ledger:
            for r in e["runs"] if e["stage"] == stage and e["outcome"] == "started" else ():
                rec = collected(stage, r["run_id"])
                said = "collected before" if rec else "collected"
                if not rec and R.over(e, r["run_id"]):
                    rec = collect_run(ledger, e, r, names)
                say("%-44s %s" % (r["run_id"], "not over yet" if not rec else "%s: %s" % (
                    said, "a failed pay check" if rec["status"]["state"] == "pay_fault" else
                    "whole" if rec["whole"] else "a crash, since " + rec["why"])))
    for w in alarms(ledger) + odd:
        say("WARNING: %s" % w)
    return 0


# ------------------------------------------------------------------------------------------
# --plan and the command line
def print_plan():
    """The expected price, the worst case and what's still empty. No AWS, no git, and nothing under runs/."""
    say("Stage A on %s, on demand, at USD %.3f an hour. A run is stopped at %d minutes, or after %d with no new step"
        % (ITYPE, R.RATE_USD_H, R.RUN_MIN, STALL_MIN))
    expected = R.expected_lines()
    say("expected, as the plan prices it at %.2f hours a run:" % R.EXPECTED_RUN_H)
    for stage, n, usd in expected:
        say("  %-9s %s: USD %6.2f" % (stage, "%2d run(s)" % n if n else "no training", usd))
    say("  about USD %.0f in all" % sum(usd for _, _, usd in expected))
    say("the worst case, with every timer run out:")
    total = n_all = 0
    for stage, n, minutes, usd in R.plan_lines():
        say("  %-9s at most %2d instance(s) of %d minutes: USD %6.2f" % (stage, n, minutes, usd))
        total, n_all = total + usd, n_all + n
    say("  worst case USD %.2f, and the ceiling is USD %g: it %s" % (
        total, R.LIMIT_USD, "fits" if total <= R.LIMIT_USD else "DOESN'T FIT"))
    say("  a timer starts once the machine has booted. 5 minutes of that on each would add USD %.2f"
        % (n_all * R.RATE_USD_H / 12))
    say("  at most %d training runs, relaunches and a second trial included. So with %d main runs a second trial "
        "takes the place of a relaunch" % (R.MAX_TRAINING, len(R.hm_core.TASKS) * len(R.MAIN_SEEDS)))
    say("models, to %s:" % R.WHERE)
    for m in R.MODELS:
        say("  %s: %s at %s, %s of %s bytes" % (m["role"], m["repo"], m["revision"][:12], m["largest_file"],
                                                format(m["largest_bytes"], ",")))
    pins, appr = (R.read_json((HERE / n).read_bytes()) or {} for n in ("pins.json", "approvals.json"))
    say("pins.json here: " + ", ".join("%s %s" % (k, "filled" if (pins.get(k) or {}).get("sha256") else "EMPTY")
                                       for k in ("plan", "cases", "lock", "selection", "trial_report", "look")))
    for name in R.STAGES + ("download", "outside_read", "caller_root"):
        why = R.cell_problems(appr, name, _now())
        say("approvals.json here, %s: %s" % (name, "no yes yet" if why else appr[name]["words"]))
    return 0


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="launch_hm.py", allow_abbrev=False)
    ap.add_argument("stage", nargs="?", choices=R.STAGES)
    ap.add_argument("--commit", metavar="C")
    for flag in ("--plan", "--submit", "--status", "--collect", "--allow-root"):
        ap.add_argument(flag, action="store_true")
    a = ap.parse_args(argv)
    if a.plan + a.status + a.collect + (a.commit is not None) != 1 or a.plan != (a.stage is None):
        ap.error("give --plan alone, or a stage with one of --commit, --status and --collect")
    if a.submit and a.commit is None or a.plan and a.allow_root:
        ap.error("--submit goes with --commit, and --allow-root with a stage")
    return a


def run(a):
    if a.plan:
        return print_plan()
    if a.commit is not None:
        with Lock():
            return launch(a)
    if a.allow_root:
        why = R.cell_problems(json_at("HEAD", APPROVALS), "caller_root", _now())
        if why:
            raise Refused("--allow-root: " + "; ".join(why))
        _CALLER["allow_root"] = True
    return print_status(a.stage) if a.status else collect(a.stage)


def main(argv=None):
    a = parse_args(argv)
    _CALLER.update(checked=False, allow_root=False)
    try:
        return run(a)
    except (Refused, R.BadRuns) as e:
        say("REFUSED: %s" % e)
    except AwsError as e:
        say("STOPPED: %s" % e)
    except KeyboardInterrupt:
        say("STOPPED by hand")
    except Exception as e:                     # by type and place only: its text could hold anything
        at = traceback.extract_tb(e.__traceback__)[-1]
        say("FAILED: %s in %s, line %s" % (type(e).__name__, Path(at.filename).name, at.lineno))
    return 1


if __name__ == "__main__":
    sys.exit(main())
