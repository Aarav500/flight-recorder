import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""The safety code of J6a's launcher, with no J6a run in it, so that another paid job can import it.

It holds the caller checks, the one function that starts a process, the read-only git helpers, the output filter, the
timestamp and approval-word checks, the money line, the launch lock and its IN FLIGHT note, the client tokens, the
quota and role checks, the submit chain, the instance's user data, the manifests, and submit(), the one function that
starts instances. Nothing here knows a run id, a stage or an amount: the caller passes a Lane, and plain records.

A launch record is a dict. This file reads these keys of it: run_id, stage, attempt, timer_min, s3_key, instance_id,
region, submitted_utc and submit_sha256. Records with one instance_id share that instance, and its hard bound is the
sum of their timers plus BACKSTOP_PAD_MIN and BOOT_SLACK_MIN.

The base is the frozen experiments/fr1b_benign_degrade/launch_fr1b_aws.py. Each function here has a line above it
that says "copied unchanged", "changed: ..." or "new: ..." against that file. A test compares the unchanged ones with
the original by their syntax tree. The bucket's name and its account stay in FR-1's launcher and are read from it at
import. They're never printed, and no file that stays behind holds them.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers the Lane, the money line's rule for instances whose hours aren't known, closed()'s rule for a job
whose finish times are sealed, and what goes into the sealed notes.
"""
import ast
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))
import e1b_registry as HOURS  # noqa: E402  update_instance_hours() and load_instance_hours(), which take a path

FR1_LAUNCHER = "experiments/fr1_lrspike/launch_fr1_aws.py"   # FR-1's launcher: read below, never imported or edited
HOURS_MODULE = "experiments/e1b_registry.py"


# copied unchanged
def _fr1_literal(name):
    """A module-level literal of FR-1's launcher, parsed from its working-tree file and never imported. The bucket and
    its account stay written in that one file; a --submit checks the file against its blob at --commit."""
    tree = ast.parse((ROOT / FR1_LAUNCHER).read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return ast.literal_eval(n.value)
    raise ImportError("%s assigns no %s" % (FR1_LAUNCHER, name))


BUCKET = _fr1_literal("BUCKET")               # never printed
ACCOUNT = _fr1_literal("ACCOUNT")             # the bucket's account; the caller must be in it. Never printed
BUCKET_REGION = _fr1_literal("BUCKET_REGION")
PROFILE = _fr1_literal("PROFILE")             # the instance profile the runs use (E1b's), not the caller
REGIONS = _fr1_literal("REGIONS")             # E1b's AMIs and subnets
REGION_ORDER = _fr1_literal("REGION_ORDER")   # us-east-1, then us-east-2
CAPACITY_CODES = _fr1_literal("CAPACITY_CODES")
CALLER_PROFILE_DEFAULT = "fr-launcher"
CREDENTIAL_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")

ITYPE, VCPUS, VOLUME_GB = "g6e.xlarge", 4, 100
QUOTA_CODE = "L-DB2E81BA"            # EC2 "Running On-Demand G and VT instances", in vCPUs, per region
LIVE_STATES = ("pending", "running", "stopping", "shutting-down")   # an instance in one of these can still bill
ENDED = ("terminated", "gone")       # a stopped instance still holds its disk and can start again: not ended
GONE_GRACE_H = 1.0                   # a "gone" read this soon after launch is read as "unknown" (settle_info)
TRAIL_SLACK_H = 1.0                  # the IN FLIGHT note's CloudTrail lines start this long before the note
OVERDUE_ADD_H = 1.0                  # what an instance alive past its bound counts on top of its elapsed hours
EXIT_SLACK_H = 0.25                  # from an instance's "exit" line to the end of its bill, at the most
CENT = 1e-6                          # float slack when two USD sums are compared

KILL_AFTER_S = 120                   # SIGKILL this long after a run timer's SIGTERM
STALL_MIN = 45                       # the watchdog: no new step for this long
BACKSTOP_PAD_MIN = 30                # the shutdown timer is the sum of the run timers plus this
BOOT_SLACK_MIN = 15                  # launch to the shutdown timer being set
GRACE_S = 30                         # on a signal, how long the job has to end before its process group is killed
TICK_S, PUSH_S, RETRY_S = 60, 300, 5
AGAIN_S, UPLOAD_S = 20, 600          # a file that has to arrive is tried this often, for this long in all (put)
WORKDIR = "/opt/fr1"
PER_BOOT_STOP = "/var/lib/cloud/scripts/per-boot/fr-stop.sh"
USERDATA_MAX = 16384                 # EC2's limit on raw user data, in bytes
CALL_TIMEOUT_S = 600                 # one aws or git call; a call that runs out has an unknown outcome
JOB_FILES = ("job.py", "job.py.lock")                # what the launcher uploads; an instance writes everything else

USER_DATA = r"""#!/bin/bash
shutdown -h +__BACKSTOP_MIN__      # backstop first: whatever fails below, the instance powers off (and terminates)
PER_BOOT="__PER_BOOT__"
mkdir -p "${PER_BOOT%/*}" && printf '#!/bin/sh\nshutdown -h now\n' > "$PER_BOOT" && chmod 0755 "$PER_BOOT"
# A reboot clears the timer above, and cloud-init runs this script once per instance, so the per-boot script makes any
# later boot power off. On the first boot cloud-init's per-boot stage has already run, so it does nothing then.
# Batch instance, written by __LAUNCHER__: __N__ run(s) back to back, then power off.
# It reads neither job.log nor a result file, so it prints no metric value.
set -u
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
RES="__RESULT_PATH__"
PART="${RES%.json}_partial.json"
S3="__S3_ROOT__"
RUNS="__RUNS__"
mkdir -p "$W" && cd "$W" || exit 1
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; runs: $RUNS"
CUR=""; JOB=""; RC=""; WHY=not-run; STALLED=0; LOST=0
: > "$W/done.list"

put() {          # put FILE TO [must]: 3 tries; with must, on until this run's uploads have lost __UPLOAD_S__ s
  local N=0 T; T=$(date +%s)
  until aws s3 cp "$1" "$2" --only-show-errors; do
    N=$((N + 1))
    if [ "$N" -lt 3 ]; then sleep __RETRY_S__
    elif [ "${3:-}" = must ] && [ $((LOST + $(date +%s) - T)) -lt __UPLOAD_S__ ]; then sleep __AGAIN_S__
    else echo "upload failed: ${2#"$S3"/}"; N=out; break; fi
  done
  if [ "${3:-}" = must ] && [ "$N" != 0 ]; then LOST=$((LOST + $(date +%s) - T)); fi
  [ "$N" != out ]
}
sha() { sha256sum < "$1" | cut -c1-64; }

set_status() {   # set_status FILE RUN_ID RC: {run_id, step, rc, ts}, keeping the job's last step; null: running
python3 - "$1" "$2" "$3" <<'PY'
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

deliver() {      # deliver KEY RC: the result under RC's name for it, job.log, their SHA-256, boot.log, final status
  local B="$S3/$1" R="${1##*/}" F; LOST=0
  rm -rf "${W:?}/out"; mkdir -p "$W/out"
  if [ "$2" = 0 ]; then [ -f "$RES" ] && cp "$RES" "$W/out/result.json"
  elif [ -f "$PART" ]; then cp "$PART" "$W/out/result_partial.json"
  elif [ -f "$RES" ]; then cp "$RES" "$W/out/result_partial.json"; fi
  [ -f "$W/run/job.log" ] && cp "$W/run/job.log" "$W/out/job.log"
  for F in result.json result_partial.json job.log; do
    [ -f "$W/out/$F" ] || continue
    printf '%s  %s\n' "$(sha "$W/out/$F")" "$F" >> "$W/out/MANIFEST.sha256"
    if [ "$F" = job.log ]; then put "$W/out/$F" "$B/$F"; else put "$W/out/$F" "$B/$F" must; fi
  done
  [ -f "$W/out/MANIFEST.sha256" ] && put "$W/out/MANIFEST.sha256" "$B/MANIFEST.sha256" must
  put "$W/boot.log" "$B/boot.log"
  cp "$W/run/status.json" "$W/final.$R"; set_status "$W/final.$R" "$R" "$2"
  echo "$R" >> "$W/done.list"
  put "$W/final.$R" "$B/status.json" must && rm -f "$W/final.$R"      # one that's left is sent again by finish
}

finish() {       # on any exit: a final rc for every run that has none, boot.log to every run, power off
  trap '' TERM INT HUP; trap - EXIT
  for X in $RUNS; do
    KEY="${X%%:*}"; R="${KEY##*/}"
    if grep -qx "$R" "$W/done.list"; then
      [ -f "$W/final.$R" ] && put "$W/final.$R" "$S3/$KEY/status.json" must
      continue
    fi
    if [ "$R" = "$CUR" ]; then
      if [ -n "$JOB" ]; then
        if kill -0 "$JOB" 2>/dev/null; then
          kill -TERM "$JOB" 2>/dev/null
          for _ in $(seq 1 __GRACE_S__); do kill -0 "$JOB" 2>/dev/null || break; sleep 1; done
        else                                   # it had ended before the signal came, so its own rc stands
          wait "$JOB"; RC=$?; [ "$STALLED" = 1 ] && RC=stalled
          echo "$R: end rc=$RC $(date -u +%FT%TZ)"
        fi
        kill -KILL -- "-$JOB" 2>/dev/null      # timeout's whole group, so nothing writes after this
      fi
      [ -n "$RC" ] || { RC=interrupted; echo "$R: end rc=$RC $(date -u +%FT%TZ)"; }
      deliver "$KEY" "$RC"
    else
      rm -f "$W/other.json"
      set_status "$W/other.json" "$R" "$WHY" && put "$W/other.json" "$S3/$KEY/status.json"
    fi
    echo "$R: final rc written on exit"
  done
  echo "exit $(date -u +%FT%TZ)"
  for X in $RUNS; do put "$W/boot.log" "$S3/${X%%:*}/boot.log" must; done
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { apt-get update -q && apt-get install -yq python3-pip && install_uv; } \
  || { WHY=boot-failed; echo "uv install failed"; exit 1; }
python3 -m uv --version
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1

for X in $RUNS; do
  KEY="${X%%:*}"; R="${KEY##*/}"; SUM="${X##*:}"; MIN="${X#*:}"; MIN="${MIN%:*}"
  CUR="$R"; JOB=""; RC=""; B="$S3/$KEY"
  rm -rf "${W:?}/run" "${RES:?}" "${PART:?}" && mkdir -p "$W/run"
  if ! aws s3 cp "$B/job.py" "$W/run/job.py" --only-show-errors \
    || ! aws s3 cp "$B/job.py.lock" "$W/run/job.py.lock" --only-show-errors; then
    echo "$R: job.py or job.py.lock not found"
    set_status "$W/run/status.json" "$R" no-job && put "$W/run/status.json" "$B/status.json"
    echo "$R" >> "$W/done.list"
    continue
  fi
  if [ "$(sha "$W/run/job.py")" != "$SUM" ]; then
    echo "$R: job.py isn't the baked one"
    set_status "$W/run/status.json" "$R" bad-job && put "$W/run/status.json" "$B/status.json"
    echo "$R" >> "$W/done.list"
    continue
  fi
  set_status "$W/run/status.json" "$R" null && put "$W/run/status.json" "$B/status.json"
  echo "$R: start $(date -u +%FT%TZ)"
  cd "$W/run"
  E1B_STATUS_PATH="$W/run/status.json" timeout --kill-after=__KILL_AFTER_S__ "${MIN}m" \
    python3 -m __RUN_ARGS__ > "$W/run/job.log" 2>&1 &
  JOB=$!
  cd "$W"
  STALLED=0; LAST=$(date +%s)
  while kill -0 "$JOB" 2>/dev/null; do
    sleep __TICK_S__ & wait $!
    NOW=$(date +%s)
    M=$(stat -c %Y "$W/run/status.json" 2>/dev/null || echo "$NOW")
    if [ "$STALLED" = 0 ] && [ $((NOW - M)) -gt __STALL_S__ ]; then
      echo "$R: watchdog: status.json unchanged for $((NOW - M)) s, stopping the job"
      STALLED=1; kill -TERM "$JOB" 2>/dev/null
    fi
    if [ $((NOW - LAST)) -ge __PUSH_S__ ]; then put "$W/run/status.json" "$B/status.json"; LAST=$NOW; fi
  done
  wait "$JOB"; C=$?
  [ "$STALLED" = 1 ] && C=stalled
  JOB=""; RC=$C
  echo "$R: end rc=$RC $(date -u +%FT%TZ)"
  deliver "$KEY" "$RC"
done
CUR=""
echo "all runs done $(date -u +%FT%TZ)"
"""
_UD_KEYS = ("__BACKSTOP_MIN__", "__PER_BOOT__", "__LAUNCHER__", "__N__", "__BUCKET_REGION__", "__WORKDIR__",
            "__RESULT_PATH__", "__S3_ROOT__", "__RUNS__", "__RETRY_S__", "__GRACE_S__", "__UV_VERSION__",
            "__UV_SHA256__", "__KILL_AFTER_S__", "__RUN_ARGS__", "__TICK_S__", "__STALL_S__", "__PUSH_S__",
            "__AGAIN_S__", "__UPLOAD_S__")


# new: the whole of what this file knows about the job that uses it
class Lane(NamedTuple):
    name: str               # for messages, such as "J6a"
    launcher: str           # the launcher's repository path, for messages and the user data's header
    state: Path             # the state folder: launches, submits, instance_hours.json, launch.lock, reports/
    label: str              # that folder's repository path, for messages
    s3_root: str            # the S3 folder of its runs, under e1/
    project: str            # its instances' Project tag
    stages: tuple           # its instances' Stage tags
    limit_usd: float        # the ceiling of every launch together, relaunches included
    rate_usd_h: float       # the all-in USD an instance-hour
    s3_reserve_usd: float   # kept back from the ceiling for S3
    in_flight_max: int      # its instances alive at once
    approvals: str          # approvals.json's repository path, read at HEAD
    early_h: float = None   # set when a run's finish time is sealed: closed() has the rule


# new: one instance to start
class Batch(NamedTuple):
    stage: str              # its Stage tag
    records: tuple          # its launch records in running order, whole but for the five fields submit() fills in
    uploads: tuple          # ((local path, S3 key), ...), done before the instance starts
    user_data: str


# new: this file's own stops. Their text names files, runs and rules, never a score, a time or an amount a run used
class Refused(Exception):
    def __init__(self, *why):
        super().__init__("\n".join(str(w) for w in why))
        self.why = [str(w) for w in why]


# new: an aws call that failed or gave no answer. A RuntimeError, so the copied functions catch it
class AwsError(RuntimeError):
    def __init__(self, text):
        super().__init__(redact(text))


# ------------------------------------------------------------------------------------------
# output: every line redacted
_ARN = re.compile(r"\barn:aws[a-zA-Z-]*:[^\s\"'<>]*")
_ACCT = re.compile(r"(?<![0-9A-Za-z])\d{12}(?![0-9A-Za-z])")
_KEYID = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")


# new: nothing printed or kept holds an ARN, an account id, a key id, the bucket's name or a home path
def redact(s):
    s = _ARN.sub("<arn>", str(s)).replace(BUCKET, "<bucket>").replace(ACCOUNT, "<acct>")
    home = str(Path.home())
    for h in (home.replace("\\", "\\\\"), home, home.replace("\\", "/")):
        s = s.replace(h, "<home>")
    return _KEYID.sub("<keyid>", _ACCT.sub("<acct>", s))


# new: the one function that prints
def say(msg=""):
    print(redact(msg), flush=True)


# ------------------------------------------------------------------------------------------
# small helpers
# copied unchanged
def _now():
    return datetime.now(timezone.utc)


# copied unchanged
def _utc(now=None):
    return (now or _now()).strftime("%Y-%m-%dT%H:%M:%SZ")


# copied unchanged
def _parse_utc(s):
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


# new: SHA-256 of bytes
def sha256(data):
    return hashlib.sha256(data).hexdigest()


# copied unchanged
def _lf_sha(data):
    """LF SHA-256 of committed bytes (yield_gate._sha_lf reads the working-tree file the same way)."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


# copied unchanged
def _json_bytes(obj):
    """The bytes _write_json(path, obj) writes, so a file can be checked before it's written."""
    return (json.dumps(obj, indent=1) + "\n").encode("ascii")


# changed from _write_json_synced: takes bytes, and tries the rename again, since a sync client can hold the old file
def write_synced(path, data):
    """data on disk at path: a temp file flushed and fsync'd, then renamed over path, and on POSIX the folder is
    fsync'd too (Python can't fsync a folder on Windows)."""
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
            break
        except OSError:
            if k == 4:
                raise
            _sleep(0.5)
    if os.name != "nt":
        try:
            fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass


# changed: write_synced's bytes
def _write_json_synced(path, obj):
    write_synced(path, _json_bytes(obj))


# new: so a test can take the wait out
def _sleep(s):
    time.sleep(s)


# new: a line added to a file of the state folder's reports/, redacted
def report(lane, name, text):
    path = lane.state / "reports" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="ascii", errors="replace", newline="\n") as f:
        f.write("%s %s\n" % (_utc(), redact(text).rstrip("\n")))


# new: a state file as JSON of the kind it must be. A sealed file's content is never shown, only its name
def read_state(lane, name, kind):
    path = lane.state / name
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return kind()
    except ValueError:
        d = None
    if not isinstance(d, kind) or not all(isinstance(v, dict) for v in (d if kind is list else d.values())):
        raise Refused("%s/%s doesn't read. Restore it by hand" % (lane.label, name))
    return d


# ------------------------------------------------------------------------------------------
# processes: aws and read-only git
# new: the one function here that starts a process. Tests replace it
def _proc(argv):
    return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=CALL_TIMEOUT_S)


# changed: through _proc, and without git's optional locks
def _git(*args):
    """-> (returncode, stdout bytes). Read-only git only."""
    r = _proc(["git", "--no-optional-locks", "-C", str(ROOT), *args])
    return r.returncode, r.stdout


# copied unchanged
def resolve(commit):
    rc, out = _git("rev-parse", "--verify", "--quiet", "%s^{commit}" % commit)
    sha = out.decode().strip()
    return sha if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


# copied unchanged
def blob(rev, path):
    """The committed bytes of path at rev, or None."""
    rc, out = _git("cat-file", "blob", "%s:%s" % (rev, path))
    return out if rc == 0 else None


# copied unchanged
def same_as_commit(path, rev):
    """None when the working-tree file equals its blob at rev (a CRLF checkout of an LF blob counts as equal)."""
    b = blob(rev, path)
    if b is None:
        return "not committed at %s" % rev[:12]
    f = ROOT / path
    if not f.is_file():
        return "missing from the working tree"
    wt = f.read_bytes()
    return None if wt == b or wt.replace(b"\r\n", b"\n") == b else "differs from its blob at %s" % rev[:12]


# new: the files of a folder at rev, as repository paths
def tree_files(rev, folder):
    rc, out = _git("ls-tree", "-r", "--name-only", rev, folder.rstrip("/") + "/")
    return out.decode("utf-8", "replace").splitlines() if rc == 0 else []


# new: rev is HEAD or an ancestor of it
def in_history(rev):
    return _git("merge-base", "--is-ancestor", rev, "HEAD")[0] == 0


# new: git ignores the path
def git_ignores(path):
    return _git("check-ignore", "-q", path)[0] == 0


# ---- the caller (the AWS identity that launches), never the instance profile
# copied unchanged
def caller_profile(env=None):
    env = os.environ if env is None else env
    return env.get("AWS_PROFILE") or CALLER_PROFILE_DEFAULT


# copied unchanged
def env_problem(env=None):
    """None, or why the environment is refused: access keys in the environment are not the profile's."""
    env = os.environ if env is None else env
    set_ = [k for k in CREDENTIAL_ENV if env.get(k)]
    return ("%s set in the environment; unset it so every call uses profile %s"
            % (", ".join(set_), caller_profile(env)) if set_ else None)


# changed: the messages name neither the account nor another lane's step
def caller_problem(ident, allow_root=False):
    """None for an identity of the bucket's account that is not the root user (or is the root user, when allow_root:
    --allow-root with the author's recorded yes, root_consent_problem), else why it is refused. ident is
    `aws sts get-caller-identity` output {UserId, Account, Arn}."""
    arn = (ident or {}).get("Arn") if isinstance(ident, dict) else None
    if not isinstance(arn, str) or not arn.startswith("arn:"):
        return "sts get-caller-identity returned no identity"
    if (arn.endswith(":root") or re.fullmatch(r"arn:aws[\w-]*:iam::\d{12}:root", arn)) and not allow_root:
        return ("the caller is the account's root user: pass --allow-root, which needs the author's dated, quoted "
                "yes in approvals.json's \"caller_root\" at HEAD")
    if str(ident.get("Account")) != ACCOUNT:
        return "the caller's account isn't the bucket's"
    return None


# copied unchanged
def _aws_exe():
    return shutil.which("aws") or "aws"


# copied unchanged
def aws_argv(region, args, profile=None):
    """The aws CLI argv: the arguments, then --region, --output json and --profile <caller profile>."""
    return [_aws_exe(), *args, "--region", region, "--output", "json", "--profile", profile or caller_profile()]


# copied unchanged
def s3_argv(args, profile=None):
    quiet = [] if args[0] == "ls" else ["--only-show-errors"]      # the real `aws s3 ls` rejects the option
    return [_aws_exe(), "s3", *args, "--region", BUCKET_REGION, *quiet, "--profile", profile or caller_profile()]


_CALLER = {"checked": None, "allow_root": False}    # allow_root is set only after root_consent_problem()


# new: one aws process; a call that runs out of time is an error whose outcome isn't known
def _call(argv, what):
    try:
        r = _proc(argv)
    except subprocess.TimeoutExpired:
        raise AwsError("%s gave no answer in %d s" % (what, CALL_TIMEOUT_S)) from None
    except OSError as e:
        raise AwsError("%s didn't start: %s" % (what, type(e).__name__)) from None
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


# changed: through _call, refuses with Refused, and keeps only whether the caller is root
def check_caller():
    """Before the first AWS call of a command: refuse keys in the environment, then a root or foreign caller.
    -> "root" or "not root"."""
    if _CALLER["checked"]:
        return _CALLER["checked"]
    why = env_problem()
    if why:
        raise Refused(why)
    rc, out, err = _call(aws_argv(BUCKET_REGION, ["sts", "get-caller-identity"]), "aws sts get-caller-identity")
    if rc != 0:
        raise Refused("aws sts get-caller-identity failed with profile %s: %s"
                      % (caller_profile(), err.strip()[-300:]))
    try:
        ident = json.loads(out)
    except ValueError:
        ident = None
    why = caller_problem(ident, bool(_CALLER.get("allow_root")))
    if why:
        raise Refused(why)
    _CALLER["checked"] = "root" if ident["Arn"].endswith(":root") else "not root"
    return _CALLER["checked"]


# changed: through _call; the error is an AwsError
def aws(region, *args):
    """aws CLI -> parsed JSON (None for empty output), as the caller profile. AwsError carries the CLI's error."""
    check_caller()
    what = "aws %s" % " ".join(args[:2])
    rc, out, err = _call(aws_argv(region, list(args)), what)
    if rc != 0:
        raise AwsError("%s failed: %s" % (what, err.strip()[-600:]))
    try:
        return json.loads(out) if out.strip() else None
    except ValueError:
        raise AwsError("%s answered with something that isn't JSON" % what) from None


# changed: through _call
def s3(*args):
    """aws s3 ... against the bucket's region, as the caller profile -> (returncode, stdout, stderr)."""
    check_caller()
    return _call(s3_argv(list(args)), "aws s3 %s" % args[0])


# copied unchanged
def _code(err):
    msg = str(err)
    return msg.split("An error occurred (")[-1].split(")")[0] if "An error occurred (" in msg else ""


# new: an S3 address. Never print one: say() and report() redact the bucket's name
def s3_uri(key):
    return "s3://%s/%s" % (BUCKET, key)


# changed: takes a key prefix instead of a stage
def s3_listing(prefix):
    """Every object key under prefix, from one read-only `s3 ls --recursive`. An empty prefix lists nothing (rc 1)."""
    rc, out, err = s3("ls", s3_uri(prefix.rstrip("/") + "/"), "--recursive")
    if rc not in (0, 1) or (rc == 1 and err.strip()):
        raise AwsError("aws s3 ls failed: %s" % err.strip()[-300:])
    return {ln.split()[-1] for ln in out.splitlines() if ln.strip()} if rc == 0 else set()


# ------------------------------------------------------------------------------------------
# the author's words, the evidence of a condition, and timestamps
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
_QUOTED = re.compile('"[^"]*\\w[^"]*"|\u201c[^\u201d]*\\w[^\u201d]*\u201d')
_NAMES_ONE = re.compile(r"\b[0-9a-f]{7,64}\b|[\w-]+\.[A-Za-z][A-Za-z0-9]{0,5}\b")


# copied unchanged
def _has_date(cell):
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", cell):
        try:
            datetime.strptime(m.group(1), "%Y-%m-%d")
            return True
        except ValueError:
            pass
    return False


# copied unchanged
def approval_problem(cell):
    """None when the cell holds a YYYY-MM-DD date and the author's words in quotes, else why not."""
    cell = (cell or "").strip() if isinstance(cell, str) else ""
    if not cell:
        return "is empty"
    m = _NOT_YET.search(cell)
    if m:
        return "says %r" % m.group(0)
    if not _has_date(cell):
        return "has no YYYY-MM-DD date"
    if not _QUOTED.search(cell):
        return "has no quoted words of the author's"
    return None


# new: a condition's cell {"met", "date", "evidence"}
def condition_problem(cell):
    """None when met is exactly "yes", date is a real date, and evidence names a file, a commit or a hash and doesn't
    say that something hasn't happened yet."""
    if not isinstance(cell, dict) or cell.get("met") != "yes":
        return "isn't marked met"
    date = cell.get("date")
    if not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or not _has_date(date):
        return "has no YYYY-MM-DD date"
    ev = cell.get("evidence")
    if not isinstance(ev, str) or not ev.strip():
        return "has no evidence"
    m = _NOT_YET.search(ev)
    if m:
        return "has evidence that says %r" % m.group(0)
    return None if _NAMES_ONE.search(ev) else "has evidence that names no file, commit or hash"


# changed from _approvals_at_head: reads the Lane's file, and nothing but HEAD's bytes
def approvals_at_head(lane):
    """(approvals.json at HEAD as a dict or None, why not or None). The working-tree file must equal the blob."""
    why = same_as_commit(lane.approvals, "HEAD")
    if why:
        return None, "approvals.json: %s" % why
    try:
        appr = json.loads(blob("HEAD", lane.approvals).decode("utf-8"))
    except ValueError:
        appr = None
    if not isinstance(appr, dict):
        return None, "approvals.json isn't a JSON object at HEAD"
    return appr, None


# changed: takes the approvals it's given
def root_consent_problem(appr):
    """None when the approvals hold the author's dated, quoted yes to launching as the account's root user:
    {"caller_root": {"words": "YYYY-MM-DD \"<his words>\""}}. The words are checked as every approval cell is; the
    launcher can't check what they say, so whoever writes the cell copies the author's own words, never a
    paraphrase."""
    cell = appr.get("caller_root") if isinstance(appr, dict) else None
    if not isinstance(cell, dict):
        return "approvals.json has no \"caller_root\" cell (the author's yes to a launch as the root user)"
    why = approval_problem(cell.get("words"))
    return None if why is None else "approvals.json caller_root %s" % why


OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_ATTESTATIONS = {bytes.fromhex("83dfe30d2ef90c8e"): "pending", bytes.fromhex("0588960d73d71901"): "Bitcoin"}
OTS_UNARY = (0x02, 0x03, 0x08, 0x67, 0xf2, 0xf3)
OTS_BINARY = (0xf0, 0xf1)


# copied unchanged
def ots_problem(data, digest):
    """None when data is a complete OpenTimestamps proof of digest holding a pending or Bitcoin attestation."""
    if data[:31] != OTS_MAGIC:
        return "is not an OpenTimestamps file"
    if data[31:33] != b"\x01\x08":
        return "is not an OpenTimestamps version 1 proof of a SHA-256 file digest"
    if data[33:65] != digest:
        return "stamps another file digest, not the gate file's sha256"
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


# copied unchanged
def _prespec_words(data):
    """The words of PRESPEC.sha256's one line that isn't blank or a '#' comment, or [] (yield_gate._prespec_line on
    bytes)."""
    lines = [ln for ln in data.decode("ascii", "replace").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    return lines[0].split() if len(lines) == 1 else []


# copied unchanged
def prespec_bound_of(data):
    """The SHA-256 PRESPEC.sha256's bytes bind PRESPEC.md to, or None: yield_gate.prespec_bound_sha on bytes. FR-1's
    format: '#' comment lines, then one line '<sha256>  PRESPEC.md  <UTC time>'."""
    parts = _prespec_words(data)
    if len(parts) >= 2 and parts[1] == "PRESPEC.md" and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
        return parts[0]
    return None


_DRAFT = (re.compile(r"(?m)^[\s#>*_|-]*DRAFT\b"), re.compile(r"(?m)^#.*\bdraft\b", re.I),
          re.compile(r"\b(?:not|not yet|isn't|isn't yet)\s+frozen\b", re.I))


# new: the frozen plan can't call itself a draft
def draft_problem(text):
    """None unless a line starts with DRAFT, a heading says draft, or the text says it isn't frozen; else where."""
    for pat in _DRAFT:
        m = pat.search(text)
        if m:
            return "still calls itself a draft or not frozen (line %d)" % (text.count("\n", 0, m.end()) + 1)
    return None


# ------------------------------------------------------------------------------------------
# launch records, the submit chain, instance hours and the money line
# changed from launched_ids: a record is named by its S3 folder, since a run id can have a second attempt
def launched_keys(recs):
    return {r["s3_key"] for r in recs if r.get("instance_id")}


# copied unchanged
def entry_sha256(entry):
    """SHA-256 of one submits.json entry: its JSON with sorted keys, no spaces, ASCII. The next entry carries it as
    "prev_sha256", so a change to an earlier entry breaks the chain."""
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                          .encode("ascii")).hexdigest()


# changed from submits_problems: only what any lane needs, and that each launch record belongs to an entry
def chain_problems(lane, entries, recs):
    """Why submits.json and launches.json can't be trusted together, as a list (empty = fine). Each entry carries the
    SHA-256 of the one before it, no entry is dated before the one before it, and n counts its stage's submits from 1.
    Each launch record names an instance and an entry that lists its run id, and no S3 folder has two records."""
    out, last, count, by_sha, seen = [], None, {}, {}, set()
    for i, e in enumerate(entries):
        where = "submits.json entry %d" % i
        if e.get("prev_sha256") != (entry_sha256(entries[i - 1]) if i else None):
            out.append("%s doesn't carry the SHA-256 of the entry before it: an entry was changed, removed or added"
                       % where)
        t = _parse_utc(e.get("utc"))
        if t is None or (last is not None and t < last):
            out.append("%s has no UTC time, or one before the entry before it" % where)
        last = t or last
        count[e.get("stage")] = count.get(e.get("stage"), 0) + 1
        if e.get("kind") != "submit" or e.get("stage") not in lane.stages or e.get("n") != count[e.get("stage")]:
            out.append("%s has a kind, a stage or an n that can't be right" % where)
        ids = e.get("batches")
        ok = isinstance(ids, list) and all(isinstance(b, list) and b and all(isinstance(x, str) for x in b)
                                           for b in ids)
        if not ok:
            out.append("%s doesn't list its batches of run ids" % where)
        by_sha[entry_sha256(e)] = (e.get("stage"), [tuple(b) for b in ids] if ok else [])
    for iid, rs in by_instance(recs).items():
        ids, shas = tuple(r.get("run_id") for r in rs), {r.get("submit_sha256") for r in rs}
        entry = by_sha.get(shas.pop()) if len(shas) == 1 else None
        if entry is None or ids not in entry[1]:
            out.append("the launch record of %s belongs to no entry of submits.json that lists it" % ", ".join(
                str(x) for x in ids))
    for r in recs:
        if not r.get("instance_id"):
            out.append("the launch record of %s names no instance" % r.get("run_id"))
        if r.get("s3_key") in seen:
            out.append("%s has two launch records of one attempt" % r.get("run_id"))
        seen.add(r.get("s3_key"))
    return out


# copied unchanged
def hours_final(hours, iid):
    """True when instance_hours.json holds final hours for the instance (it has ended and its hours won't change)."""
    h = hours.get(iid) if isinstance(hours, dict) else None
    v = h.get("hours") if isinstance(h, dict) else None
    return isinstance(h, dict) and h.get("final") is True and isinstance(v, (int, float)) and not isinstance(v, bool)


# new: {instance id: its launch records, in running order}
def by_instance(recs):
    out = {}
    for r in recs:
        if r.get("instance_id"):
            out.setdefault(r["instance_id"], []).append(r)
    return out


# changed: the sum of the runs' own timers
def backstop_min(minutes):
    return sum(minutes) + BACKSTOP_PAD_MIN


# new: the most hours the instance of these records can be billed for
def bound_h(rs):
    return (backstop_min([r["timer_min"] for r in rs]) + BOOT_SLACK_MIN) / 60.0


_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")


# copied unchanged
def instance_info(recs):
    """instance id -> {"state", "launch", "end"}, one describe call per instance."""
    out = {}
    for iid, region in sorted({(r["instance_id"], r.get("region", BUCKET_REGION)) for r in recs}):
        info = {"state": "unknown", "launch": None, "end": None}
        try:
            d = aws(region, "ec2", "describe-instances", "--instance-ids", iid)
            if d is not None and d.get("Reservations") == []:
                info["state"] = "gone"
                out[iid] = info
                continue
            i = d["Reservations"][0]["Instances"][0]
            info["state"] = i["State"]["Name"]
            info["launch"] = _parse_utc(i.get("LaunchTime"))
            m = _GMT.search(i.get("StateTransitionReason") or "")
            if m and info["state"] in ENDED:
                info["end"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except RuntimeError as e:
            info["state"] = "gone" if _code(e) == "InvalidInstanceID.NotFound" else "unknown"
        except (KeyError, IndexError, TypeError, ValueError):
            info["state"] = "unknown"
        out[iid] = info
    return out


# copied unchanged
def settle_info(recs, info, now=None):
    """info (instance_info()) with a "gone" read turned to "unknown" for an instance whose launch record's
    submitted_utc is under GONE_GRACE_H old. EC2 can answer InvalidInstanceID.NotFound for a short time after
    RunInstances, and FR-1's measure_hours() makes final hours from a "gone" read. info itself isn't changed."""
    now = now or _now()
    out = dict(info)
    for r in recs:
        if not isinstance(r, dict) or not r.get("instance_id"):
            continue
        iid = r["instance_id"]
        x, t = out.get(iid), _parse_utc(r.get("submitted_utc"))
        if isinstance(x, dict) and x.get("state") == "gone" and t is not None \
                and now - t < timedelta(hours=GONE_GRACE_H):
            out[iid] = dict(x, state="unknown")
    return out


# new: when an instance wrote that it was powering off, from the boot.log it left in S3
def exit_time(rs):
    """The time on the "exit" line of the last boot.log of these records that has one, or None."""
    for r in reversed(rs):
        with tempfile.TemporaryDirectory(prefix="fr_boot_") as td:
            path = Path(td) / "boot.log"
            try:
                rc = s3("cp", s3_uri(r["s3_key"] + "/boot.log"), str(path))[0]
            except AwsError:
                continue
            text = path.read_text(encoding="utf-8", errors="replace") if rc == 0 and path.is_file() else ""
        got = re.findall(r"(?m)^exit (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\r?$", text)
        if got:
            return _parse_utc(got[-1])
    return None


# new: one wrong InvalidInstanceID.NotFound can't end a live instance in the books
def believe_gone(recs, info, now=None):
    """info with each "gone" read held against something else. It stands once the instance's bound has passed, or when
    its boot.log says it powered itself off, and "exit" is then that time. Otherwise it's read as "unknown", and the
    instance goes on counting as alive at its full bound."""
    now, out = now or _now(), dict(info)
    for iid, rs in by_instance(recs).items():
        if (out.get(iid) or {}).get("state") != "gone":
            continue
        t, off = _parse_utc(rs[0].get("submitted_utc")), exit_time(rs)
        if off is None and (t is None or now - t < timedelta(hours=bound_h(rs))):
            out[iid] = dict(out[iid], state="unknown")
        else:
            out[iid] = dict(out[iid], exit=off)
    return out


# new: the hours of an ended instance whose end EC2 no longer gives
def unseen_end_h(rs, launch, off, seen, now):
    """An upper bound: the hours since launch, the instance's hard bound, or its "exit" line plus EXIT_SLACK_H,
    whichever is least. seen: the hours it had when it was last seen alive, which it never counts less than. One seen
    alive past its bound outlived its own shutdown, so nothing but its age bounds it."""
    b = bound_h(rs)
    if launch is None:
        return max(b, seen)
    age = (now - launch).total_seconds() / 3600.0
    if seen > b:
        return age
    if off is not None:
        b = min(b, (off - launch).total_seconds() / 3600.0 + EXIT_SLACK_H)
    return max(min(age, b), seen)


# changed: an ended instance whose end EC2 no longer gives counts at unseen_end_h()
def measure_hours(recs, info, prev, now=None):
    """{instance_id: {"hours", "final"}}: launch to end once EC2 gives the end, an upper bound for an ended instance
    whose end it no longer gives, and the hours so far of one that hasn't ended."""
    now = now or _now()
    out = {}
    for iid, rs in by_instance(recs).items():
        old, x = prev.get(iid), info.get(iid)
        if isinstance(old, dict) and old.get("final"):
            out[iid] = old
            continue
        if x is None or x["state"] == "unknown":
            if old:
                out[iid] = old
            continue
        launch = x["launch"] or min((t for t in (_parse_utc(r.get("submitted_utc")) for r in rs) if t), default=None)
        if x["state"] in ENDED:
            if x["end"] is not None and launch:
                h = (x["end"] - launch).total_seconds() / 3600.0
            else:
                h = unseen_end_h(rs, launch, x.get("exit"), float((old or {}).get("hours") or 0.0), now)
            out[iid] = {"hours": round(max(h, 0.0), 4), "final": True}
        elif launch is not None:
            out[iid] = {"hours": round(max((now - launch).total_seconds() / 3600.0, 0.0), 4), "final": False}
    return out


# changed: takes a Lane, and info that settle_info() has already read
def record_hours(lane, recs, info):
    """Measure the instances of recs and merge them into the state folder's instance_hours.json with
    e1b_registry.update_instance_hours (one writer: lock file, read-merge-write, atomic replace), then record in
    instance_hours_source.json where each newly final value came from (hours_sources). -> the merged hours."""
    path = lane.state / "instance_hours.json"
    before = HOURS.load_instance_hours(path)
    if not recs:
        return before
    merged = HOURS.update_instance_hours(lambda prev: measure_hours(recs, info, prev), path)
    old = read_state(lane, "instance_hours_source.json", dict)
    new = hours_sources(recs, info, before, merged, old)
    if new != old:
        _write_json_synced(lane.state / "instance_hours_source.json", new)
    return merged


# copied unchanged
def hours_sources(recs, info, before, merged, old):
    """old with an entry added for each instance of recs whose hours are final in merged and that has no entry yet
    (the first entry is never changed): {"source": "end", "hours"} when measure_hours took the hours from a parsed
    end time; {"source": "bound", "hours", "lower_hours"} when the instance was ended with no end time (E1b's bound,
    an upper bound), lower_hours being the last running measurement (a lower bound; 0 if none); {"source":
    "unknown", "hours"} when the hours were already final before this measurement but no entry was kept."""
    out = dict(old)
    for iid in sorted({r["instance_id"] for r in recs if r.get("instance_id")}):
        e = merged.get(iid)
        if iid in out or not isinstance(e, dict) or not e.get("final"):
            continue
        b = before.get(iid) if isinstance(before.get(iid), dict) else None
        x = info.get(iid) or {}
        if b is not None and b.get("final"):
            out[iid] = {"source": "unknown", "hours": e["hours"]}
        elif x.get("end") is not None:
            out[iid] = {"source": "end", "hours": e["hours"]}
        elif x.get("state") in ENDED:
            out[iid] = {"source": "bound", "hours": e["hours"],
                        "lower_hours": round(float((b or {}).get("hours") or 0.0), 4)}
        else:
            out[iid] = {"source": "unknown", "hours": e["hours"]}
    return out


# new: the states and hours of every instance, asked once, for the money line and the refusals
def survey(lane, recs):
    """(info, hours). An instance with final hours has ended and isn't asked about again."""
    hours = HOURS.load_instance_hours(lane.state / "instance_hours.json")
    ask = [r for r in recs if not hours_final(hours, r["instance_id"])]
    info = believe_gone(ask, settle_info(ask, instance_info(ask)))
    hours = record_hours(lane, ask, info)
    return info, hours


# new: the seal's rule on time
def closed(rs, hours, early_h=None, now=None):
    """Whether anything may show that the instance of these records has ended: its hours are final and, while early_h
    is set, either they're no more than early_h or its bound has passed. early_h is a time in which no run can finish,
    so an instance that ended within it failed. Every other one goes on counting as alive until its bound, which
    depends on when it launched and on nothing else. So neither what a launcher prints nor what it does tells when a
    run finished."""
    iid = rs[0]["instance_id"]
    if not hours_final(hours, iid):
        return False
    if early_h is None or hours[iid]["hours"] <= early_h:
        return True
    t = _parse_utc(rs[0].get("submitted_utc"))
    return t is None or (now or _now()) - t >= timedelta(hours=bound_h(rs))


# new: what the instances launched so far count against the ceiling
class Account(NamedTuple):
    measured_h: float       # closed() instances
    reserved_h: float       # the full bound of every other instance, or more for one alive past it
    alive: tuple            # instance ids that haven't ended, whose end isn't confirmed, or that aren't closed()
    overdue: tuple          # those of them that are past their bound


# new: the money line's left side, in instance-hours
def account(recs, hours, info=None, now=None, early_h=None):
    """Every launched instance counts at its final hours once it's closed(), and at its full bound before that,
    whatever EC2 says about it. One still alive past its bound counts at its elapsed hours plus OVERDUE_ADD_H."""
    now, info = now or _now(), info or {}
    measured, reserved, alive, overdue = 0.0, 0.0, [], []
    for iid, rs in by_instance(recs).items():
        if closed(rs, hours, early_h, now):
            measured += float(hours[iid]["hours"])
            continue
        alive.append(iid)
        b = bound_h(rs)
        t = (info.get(iid) or {}).get("launch") or _parse_utc(rs[0].get("submitted_utc"))
        run = (now - t).total_seconds() / 3600.0 if t else 0.0
        if run > b and not hours_final(hours, iid):
            overdue.append(iid)
            b = run + OVERDUE_ADD_H
        reserved += b
    return Account(measured, reserved, tuple(alive), tuple(overdue))


# changed from budget_guard: a line on full bounds, where FR-1b's guard uses a planning figure
def line_problem(lane, acc, new_h):
    """None when an instance of new_h hours fits under the ceiling, else why not. The text holds hours and USD, so it
    goes into the sealed notes and never to stdout."""
    if len(acc.alive) >= lane.in_flight_max:
        return "%d instances haven't ended, and the most at once is %d" % (len(acc.alive), lane.in_flight_max)
    h = acc.measured_h + acc.reserved_h + new_h
    usd = h * lane.rate_usd_h + lane.s3_reserve_usd
    if usd <= lane.limit_usd + CENT:
        return None
    return ("the line: %.4f h measured + %.4f h reserved + %.4f h for this one, at USD %.6f an hour, + USD %.2f for "
            "S3 = USD %.2f, over USD %.2f" % (acc.measured_h, acc.reserved_h, new_h, lane.rate_usd_h,
                                              lane.s3_reserve_usd, usd, lane.limit_usd))


# new: what stdout may say about money: the timers' bound of what has launched, which no run's speed changes
def committed_bound_usd(lane, recs):
    return min(sum(bound_h(rs) for rs in by_instance(recs).values()) * lane.rate_usd_h, lane.limit_usd)


# ------------------------------------------------------------------------------------------
# read-only AWS checks
# copied unchanged
def policy_allows(docs, action, arn):
    """An Allow statement covers action on arn and no Deny does (identity policies only; wildcards as fnmatch)."""
    def hits(st, key, value):
        vals = st.get(key, [])
        vals = [vals] if isinstance(vals, str) else vals
        return any(fnmatch.fnmatchcase(value.lower() if key == "Action" else value,
                                       v.lower() if key == "Action" else v) for v in vals)
    allow = False
    for doc in docs:
        sts = doc.get("Statement", []) if isinstance(doc, dict) else []
        for st in [sts] if isinstance(sts, dict) else sts:
            if hits(st, "Action", action) and hits(st, "Resource", arn):
                if st.get("Effect") == "Deny":
                    return False
                allow = allow or st.get("Effect") == "Allow"
    return allow


# changed from aws_guards: its role check, for each run's own prefix
def role_problems(keys):
    """Why the instance role can't read and write under each S3 folder of keys, as a list."""
    docs = []
    try:
        prof = aws(BUCKET_REGION, "iam", "get-instance-profile", "--instance-profile-name", PROFILE)
        for role in [r["RoleName"] for r in prof["InstanceProfile"]["Roles"]]:
            for name in aws(BUCKET_REGION, "iam", "list-role-policies", "--role-name", role)["PolicyNames"]:
                docs.append(aws(BUCKET_REGION, "iam", "get-role-policy", "--role-name", role,
                                "--policy-name", name)["PolicyDocument"])
            for p in aws(BUCKET_REGION, "iam", "list-attached-role-policies", "--role-name",
                         role)["AttachedPolicies"]:
                arn = p["PolicyArn"]
                ver = aws(BUCKET_REGION, "iam", "get-policy", "--policy-arn", arn)["Policy"]["DefaultVersionId"]
                docs.append(aws(BUCKET_REGION, "iam", "get-policy-version", "--policy-arn", arn,
                                "--version-id", ver)["PolicyVersion"]["Document"])
    except (AwsError, KeyError, TypeError):
        return ["the instance role's policies couldn't be read"]
    out = []
    for action in ("s3:GetObject", "s3:PutObject"):
        lack = [k for k in keys if not policy_allows(docs, action, "arn:aws:s3:::%s/%s/job.py" % (BUCKET, k))]
        if lack:
            out.append("the instance role doesn't allow %s under %s" % (action, lack[0]))
    return out


# new: FR-1b's launcher has no quota check
def quota_room(region, mine=()):
    """How many more instances the region's on-demand G and VT quota has room for, beside every live on-demand G and
    VT instance there, whoever started it. mine: instance ids this command just started there, counted even if EC2
    doesn't list them yet. Anything that can't be read means no room."""
    try:
        quota = float(aws(region, "service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code",
                          QUOTA_CODE)["Quota"]["Value"])
        d = aws(region, "ec2", "describe-instances", "--filters", "Name=instance-type,Values=g*,vt*",
                "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES))
        live = [i for res in d["Reservations"] for i in res["Instances"] if i.get("InstanceLifecycle") != "spot"]
        used = sum(int(i["CpuOptions"]["CoreCount"]) * int(i["CpuOptions"]["ThreadsPerCore"]) for i in live)
        used += VCPUS * len(set(mine) - {i["InstanceId"] for i in live})
    except (AwsError, KeyError, TypeError, ValueError):
        return 0
    return max(int((quota - used) // VCPUS), 0)


# changed: the Lane's tags, and stopped instances too
def live_instances(lane):
    """{instance id: (region, state)} of every instance with the Lane's Project tag that hasn't ended, in every
    region. AwsError goes to the caller."""
    out = {}
    for region in REGION_ORDER:
        d = aws(region, "ec2", "describe-instances", "--filters", "Name=tag:Project,Values=%s" % lane.project,
                "Name=instance-state-name,Values=%s" % ",".join(LIVE_STATES + ("stopped",)))
        for res in (d or {}).get("Reservations") or []:
            for i in res.get("Instances") or []:
                out[i["InstanceId"]] = (region, i["State"]["Name"])
    return out


# changed: one line an instance, with the command that ends it
def unrecorded_problems(recs, live):
    """Refusals for live instances with the Lane's tag that no launch record names: an earlier --submit stopped
    between RunInstances and its launch record, and its lock was deleted before the record was added."""
    known = {r.get("instance_id") for r in recs}
    return ["instance %s (%s, %s) has this lane's tag and no launch record. Add its record, or end it with the "
            "author's leave: %s" % (iid, v[0], v[1], terminate_cmd(v[0], iid)) for iid, v in sorted(live.items())
            if iid not in known]


# new: an instance the books have as ended, and EC2 as up
def revived_problems(hours, live):
    return ["instance %s (%s, %s) is up, and instance_hours.json has it as ended. Take its entry out of "
            "instance_hours.json and instance_hours_source.json, then run --settle"
            % (iid, v[0], v[1]) for iid, v in sorted(live.items()) if hours_final(hours, iid)]


# new: the one command that ends an instance by hand
def terminate_cmd(region, iid):
    return "aws ec2 terminate-instances --region %s --instance-ids %s --profile %s" % (region, iid, caller_profile())


# new: the AMI exists and can be launched
def ami_problem(region):
    try:
        d = aws(region, "ec2", "describe-images", "--image-ids", REGIONS[region]["ami"]) or {}
        ok = [i.get("State") for i in d.get("Images") or []] == ["available"]
    except AwsError:
        ok = False
    return None if ok else "%s: the AMI isn't available" % region


# changed from aws_guards: its RunInstances --dry-run, for any batch
def dry_run_problem(lane, region, batch):
    """None when RunInstances --dry-run with the batch's own user data answers DryRunOperation."""
    subnet = next(iter(REGIONS[region]["subnets"].values()))
    token = client_token("%s-dry-run|%s" % (lane.project, _utc()), region, subnet)
    try:
        run_instances(lane, region, subnet, token, batch, 0, "--dry-run")
    except AwsError as e:
        return None if _code(e) == "DryRunOperation" else "%s: RunInstances --dry-run answered %s" % (
            region, _code(e) or "something else")
    return "%s: RunInstances --dry-run didn't answer DryRunOperation" % region


# ------------------------------------------------------------------------------------------
# what is sent to EC2
# changed: each run has its own timer and its job.py's SHA-256, and the values come from the caller
def render(lane, runs, uv_version, uv_sha256, run_args, result_path, **over):
    """The user data of one instance. runs: [(S3 folder and run id below the Lane's root, minutes, job.py's SHA-256)]
    in running order. Every placeholder is used and none is left; ASCII; under EC2's limit. over changes a value by
    its placeholder's name, for the tests."""
    subs = {"__BACKSTOP_MIN__": backstop_min([m for _, m, _ in runs]), "__PER_BOOT__": PER_BOOT_STOP,
            "__LAUNCHER__": lane.launcher, "__N__": len(runs), "__BUCKET_REGION__": BUCKET_REGION,
            "__WORKDIR__": WORKDIR, "__RESULT_PATH__": result_path, "__S3_ROOT__": s3_uri(lane.s3_root),
            "__RUNS__": " ".join("%s:%s:%s" % x for x in runs), "__RETRY_S__": RETRY_S, "__GRACE_S__": GRACE_S,
            "__UV_VERSION__": uv_version, "__UV_SHA256__": uv_sha256, "__KILL_AFTER_S__": KILL_AFTER_S,
            "__RUN_ARGS__": " ".join(run_args), "__TICK_S__": TICK_S, "__STALL_S__": STALL_MIN * 60,
            "__PUSH_S__": PUSH_S, "__AGAIN_S__": AGAIN_S, "__UPLOAD_S__": UPLOAD_S}
    subs.update(over)
    bad = [x for x in runs if not (re.fullmatch(r"[\w-]+(/[\w-]+)*", x[0]) and re.fullmatch(r"[0-9a-f]{64}", x[2]))]
    if set(subs) != set(_UD_KEYS) or not runs or bad or not str(result_path).endswith(".json"):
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


# copied unchanged
def client_token(seed, region, subnet):
    """RunInstances ClientToken (at most 64 ASCII characters): the first 64 hex digits of SHA-256(seed|region|subnet).
    Deterministic, so a repeated identical request returns the instance already started instead of a second one."""
    return hashlib.sha256(("%s|%s|%s" % (seed, region, subnet)).encode("utf-8")).hexdigest()[:64]


# copied unchanged
def batch_tokens(seed, regions):
    """[(region, subnet, ClientToken)] for every region and subnet launch_batch() may try with seed, in its order."""
    return [(region, subnet, client_token(seed, region, subnet)) for region in regions
            for subnet in REGIONS[region]["subnets"].values()]


# changed: the Lane's tags; always on demand, always with a client token
def run_spec(lane, stage, k, region, subnet, token):
    return {"ImageId": REGIONS[region]["ami"], "InstanceType": ITYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "%s-%s-%d" % (lane.project, stage, k)},
                {"Key": "Project", "Value": lane.project}, {"Key": "Stage", "Value": stage}]}],
            "SubnetId": subnet, "ClientToken": token}


# new: the one call that starts an instance
def run_instances(lane, region, subnet, token, batch, k, *flags):
    with tempfile.TemporaryDirectory(prefix="fr_ec2_") as td:
        sp, ud = Path(td) / "spec.json", Path(td) / "userdata.sh"
        sp.write_text(json.dumps(run_spec(lane, batch.stage, k, region, subnet, token)), encoding="ascii")
        ud.write_bytes(batch.user_data.encode("ascii"))
        return aws(region, "ec2", "run-instances", *flags, "--cli-input-json", "file://" + sp.as_posix(),
                   "--user-data", "file://" + ud.as_posix())


# changed: the quota is read again for each region, and the money check is submit()'s
def launch_batch(lane, batch, k, seed, regions, mine):
    """One instance through regions x subnets, one client token each. A capacity code means EC2 started nothing for
    that token, so the next subnet is tried. Any other end goes up, since it can't show that nothing started.
    -> (instance id or None, region or None, misses)."""
    misses = []
    for region in regions:
        if not quota_room(region, mine.get(region, ())):
            misses.append("%s: no quota" % region)
            continue
        for az, subnet in REGIONS[region]["subnets"].items():
            try:
                d = run_instances(lane, region, subnet, client_token(seed, region, subnet), batch, k)
            except AwsError as e:
                code = _code(e)
                if code not in CAPACITY_CODES:
                    raise
                misses.append("%s: %s" % (az, code))
                if code == "VcpuLimitExceeded":      # a regional quota: no other AZ helps
                    break
                continue
            iid = (((d or {}).get("Instances") or [{}])[0] or {}).get("InstanceId")
            if not iid:
                raise AwsError("RunInstances answered without an instance id")
            return iid, region, misses
    return None, None, misses


# ------------------------------------------------------------------------------------------
# the lock and its IN FLIGHT note
_LOCK_HOLD = {"note": None}     # set by hold_lock(): held_lock() then leaves launch.lock in place


# new: where the lock is
def lock_path(lane):
    return lane.state / "launch.lock"


# changed: takes a Lane
def lock_head(lane):
    """The first line of launch.lock, the pid line acquire_lock() wrote, with its LF; None when there's no lock or
    it's empty. While no batch is in flight the lock holds this line only."""
    try:
        first = lock_path(lane).read_text(encoding="ascii", errors="replace").splitlines()[:1]
    except OSError:
        return None
    return first[0] + "\n" if first and first[0].strip() else None


# changed: takes a Lane
def lock_is_bare(lane):
    """True when launch.lock says nothing is in flight: it's empty, or its one line is acquire_lock()'s pid line. A
    lock that can't be read isn't bare. held_lock() deletes the lock only when this is True."""
    try:
        text = lock_path(lane).read_text(encoding="ascii", errors="replace")
    except OSError:
        return False
    lines = text.splitlines()
    return not text.strip() or (len(lines) == 1 and lines[0].startswith("pid "))


# changed: takes a Lane, and redacts what it writes
def write_lock(lane, text):
    """Set launch.lock's content to text, in place, and flush it to disk, so the file says the same after a kill, a
    crash or a lost machine. A stop between the truncation and the write leaves the file empty, which means nothing
    was in flight, since the note goes in before RunInstances and the reset comes after the records."""
    with open(lock_path(lane), "w", encoding="ascii", errors="replace", newline="\n") as f:
        f.write(redact(text))
        f.flush()
        os.fsync(f.fileno())


# changed: takes a Lane, and refuses with Refused
def acquire_lock(lane):
    """launch.lock, created exclusively: one --submit at a time. The refusal shows what the lock holds."""
    path = lock_path(lane)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise Refused(lock_text(lane)) from None
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))


# changed from acquire_lock: its refusal text alone, for a dry run too
def lock_text(lane):
    try:
        held = lock_path(lane).read_text(encoding="ascii", errors="replace").rstrip("\n")
    except OSError:
        held = "(it doesn't read)"
    return ("%s/launch.lock exists: another --submit is running, or one stopped. The file holds:\n%s\nIf it has an "
            "IN FLIGHT note, follow its steps before you delete it, even if no launcher is running: a --submit "
            "writes the note before RunInstances, so a killed one leaves it. If the file is empty or holds only its "
            "pid line, nothing was in flight: once no launcher is running, delete the file and run this again"
            % (lane.label, held or "(nothing: the file is empty)"))


# changed: takes a Lane
def release_lock(lane):
    try:
        lock_path(lane).unlink()
    except FileNotFoundError:
        pass


# changed from main: its lock handling, as a block
@contextmanager
def held_lock(lane):
    """Hold launch.lock. At the end the file is the record of what's in flight: a note in it keeps it, even when a
    second Ctrl+C left _LOCK_HOLD unset."""
    _LOCK_HOLD["note"] = None
    acquire_lock(lane)
    try:
        yield
    finally:
        if _LOCK_HOLD["note"] is None:
            if lock_is_bare(lane):
                release_lock(lane)
            elif lock_path(lane).exists():
                say("%s/launch.lock kept: it holds an IN FLIGHT note. Follow its steps before you delete it."
                    % lane.label)


# changed: takes a Lane
def _reset_lock(lane, head):
    """Put launch.lock back to its pid line after a stop that came once the batch's records were on disk. A failed
    write leaves the note, whose first step finds the records and clears it."""
    try:
        write_lock(lane, head)
    except (OSError, ValueError):
        pass


# changed: by S3 folder
def _all_recorded(lane, keys):
    try:
        have = launched_keys(read_state(lane, "launches.json", list))
    except (Exception, SystemExit):
        return False
    return all(k in have for k in keys)


# changed: the Lane's paths, and the bucket's name is never written: <bucket> stands for it
def inflight_note(lane, n, regions, inflight, err=None):
    """The IN FLIGHT note: what a --submit has in flight between RunInstances and the batch's launch records, and the
    steps that clear the lock. err None: the note submit() writes into the lock before it calls RunInstances, with the
    instance unknown. err an exception: the note hold_inflight() appends when the --submit stopped in between."""
    toks, recs = batch_tokens(inflight["seed"], regions), inflight["records"]
    iid, where = inflight.get("instance") or (None, None)
    if err is None:
        lines = ["IN FLIGHT %s: --submit %d of stage %s wrote this before it called RunInstances. It puts the lock "
                 "back to its pid line once the launch records are written, so if no launcher is running, it stopped "
                 "in between (killed, crashed, or the machine went down)." % (_utc(), n, inflight["stage"]),
                 "  why: not known (written ahead, so no code has to run when the launcher stops)"]
    else:
        why = "%s%s" % (type(err).__name__, ": %s" % err if str(err) else "")
        lines = ["IN FLIGHT %s: --submit %d of stage %s stopped after RunInstances was called, before its launch "
                 "records were written." % (_utc(), n, inflight["stage"]),
                 "  why: %s" % why.replace("\n", " ")[:400]]
    lines += ["  run id(s): %s" % ", ".join(r["run_id"] for r in recs),
              ("  instance: %s in %s (RunInstances answered)" % (iid, where)) if iid else
              "  instance: unknown (RunInstances may have started one)",
              "  ClientToken seed: %s" % inflight["seed"],
              "  ClientToken(s) it may have used, one per region and subnet:"]
    lines += ["    %s %s %s" % t for t in toks]
    lines += ["  Steps, in order:",
              "  1. Look in %s/launches.json first. If it already holds a record for every run id above, the "
              "launcher stopped after writing them: add nothing, and delete launch.lock." % lane.label,
              "  2. Otherwise look the instance up (read-only), one command per region:"]
    for region in regions:
        vals = ",".join(t for r, _, t in toks if r == region)
        lines.append("    aws ec2 describe-instances --region %s --filters Name=client-token,Values=%s --profile %s"
                     % (region, vals, caller_profile()))
    lines += ["  3. If an instance is listed, add the launch record(s) below to launches.json, with any null "
              "instance_id, region, ami and submitted_utc filled in from that answer.",
              "  4. If none is listed, run the commands again no sooner than %s (%g h after this note), since EC2 "
              "can miss a just-started instance for a while. If one is listed then, do step 3."
              % (_utc(_now() + timedelta(hours=GONE_GRACE_H)), GONE_GRACE_H),
              "  5. If they still list none, look in S3 and CloudTrail too (read-only), since EC2 lists an ended "
              "instance for only about an hour. First one S3 listing per run id, with the bucket's name from %s:"
              % FR1_LAUNCHER]
    for r in recs:
        lines.append("    aws s3 ls s3://<bucket>/%s/ --region %s --profile %s"
                     % (r["s3_key"], BUCKET_REGION, caller_profile()))
    since = _utc(_now() - timedelta(hours=TRAIL_SLACK_H))
    lines += ["     Any file there but job.py and job.py.lock means an instance started. The launcher puts those two "
              "there before RunInstances.",
              "     Then one CloudTrail lookup per region: the RunInstances events since %s that hold one of the "
              "ClientTokens above:" % since]
    for region in regions:
        match = " || ".join("contains(CloudTrailEvent, '%s')" % t for r, _, t in toks if r == region)
        lines.append('    aws cloudtrail lookup-events --region %s --lookup-attributes '
                     'AttributeKey=EventName,AttributeValue=RunInstances --start-time %s --profile %s '
                     '--query "Events[?%s]"' % (region, since, caller_profile(), match))
    lines += ["     An event listed there with no errorCode means an instance started: do step 3, with instance_id, "
              "region, ami and submitted_utc from that event (its responseElements, awsRegion, imageId and "
              "eventTime). If only S3 shows a start, keep the lock and take this note to the author: the record "
              "needs the instance id.",
              "     Only when EC2, S3 and CloudTrail all find nothing did none start.",
              "  6. Only then delete launch.lock: once step 3 added the record(s), or every lookup found nothing. "
              "Until it's gone, every --submit refuses.",
              "  launch record(s): %s" % json.dumps(list(recs), sort_keys=False, separators=(",", ":"))]
    return redact("\n".join(lines) + "\n").encode("ascii", "replace").decode("ascii")


# changed: takes a Lane
def hold_inflight(lane, n, regions, inflight, err):
    """submit()'s handler for an exception or Ctrl+C between RunInstances and the launch records: keep the lock first,
    then append the note with why and the instance when RunInstances answered (a short one if inflight_note() itself
    fails, which points to the note above). The note written ahead stays above it."""
    _LOCK_HOLD["note"] = "IN FLIGHT\n"
    try:
        note = inflight_note(lane, n, regions, inflight, err)
    except Exception as e2:
        note = ("IN FLIGHT %s: --submit %s stopped mid-launch (%s), and its full note failed (%s). Follow the steps "
                "of the note above, written before RunInstances, and delete this file only as they say.\n"
                % (_utc(), n, type(err).__name__, type(e2).__name__))
    hold_lock(lane, note)


# changed: takes a Lane, and prints through say()
def hold_lock(lane, note):
    """Keep launch.lock after a --submit stopped mid-launch: tell held_lock() not to delete it, append note to it
    (flushed to disk), and print note. A failed append still keeps the lock."""
    _LOCK_HOLD["note"] = note
    try:
        with open(lock_path(lane), "a", encoding="ascii", errors="replace", newline="\n") as f:
            f.write(redact(note))
            f.flush()
            os.fsync(f.fileno())
    except (OSError, ValueError) as e:
        say("could not append the IN FLIGHT note to launch.lock (%s); the lock stays all the same, with the note "
            "written before RunInstances" % type(e).__name__)
    say("\n" + note + "%s/launch.lock kept." % lane.label)


# ------------------------------------------------------------------------------------------
# the launch
# changed: line_problem() before each instance, a stop at the first miss, and the caller prints
def submit(lane, entry, batches, hours, info, tell, regions=REGION_ORDER, most=None):
    """SPENDS. Starts the batches in order, one instance each, and stops at the first that finds no capacity or quota,
    at lane.in_flight_max alive, after `most` instances, or when the ceiling has no room for the next one. The caller
    holds launch.lock (held_lock()) and has made every check.

    The entry goes into submits.json before the first launch, so a --submit that starts nothing is recorded too. For
    each batch: launches.json is read again, the line is worked out again, job.py and its lock are uploaded, the IN
    FLIGHT note goes into launch.lock and to disk, RunInstances is called, the records go to disk, and only then does
    the lock go back to its pid line. A kill in between leaves the note, and any exception or Ctrl+C keeps the lock.
    entry: the caller's dict, without prev_sha256. hours, info: survey()'s. tell(batch, instance id, region, latest)
    is called after each launch. -> (instances started, why it stopped, detail), where why is "done", "most", "line"
    or "capacity"."""
    head = lock_head(lane)              # the pid line acquire_lock() wrote: the lock's content with nothing in flight
    if head is None or not lock_is_bare(lane):
        raise Refused("submit() runs only while a fresh %s/launch.lock is held" % lane.label)
    entries = read_state(lane, "submits.json", list)
    fail = chain_problems(lane, entries, read_state(lane, "launches.json", list))
    if fail:
        raise Refused(*fail)
    entry = dict(entry, prev_sha256=entry_sha256(entries[-1]) if entries else None)
    fail = chain_problems(lane, entries + [entry], [])
    if fail:
        raise Refused(*fail)
    _write_json_synced(lane.state / "submits.json", entries + [entry])        # on disk before the first RunInstances
    digest, mine, started, inflight = entry_sha256(entry), {}, 0, None
    try:
        for k, batch in enumerate(batches):
            if most is not None and started >= most:
                return started, "most", None
            recs = read_state(lane, "launches.json", list)
            keys = [r["s3_key"] for r in batch.records]
            if set(keys) & launched_keys(recs):
                raise Refused("launches.json changed while the lock was held: it holds %s already" % keys[0])
            why = line_problem(lane, account(recs, hours, info, early_h=lane.early_h), bound_h(batch.records))
            if why:
                return started, "line", why
            for path, key in batch.uploads:
                rc, _, err = s3("cp", str(path), s3_uri(key))
                if rc != 0:
                    raise AwsError("upload of %s failed: %s" % (key, err.strip()[-300:]))
            seed = "%s|%s|%s" % (lane.project, digest, ",".join(keys))
            ahead = {"stage": batch.stage, "seed": seed, "instance": None, "records": [dict(
                r, instance_id=None, region=None, ami=None, submitted_utc=None, submit_sha256=digest)
                for r in batch.records]}
            # The note goes to disk before RunInstances: a kill that runs no Python code still leaves it. A note that
            # can't be built or written raises here, before anything is in flight, and held_lock() lets the lock go.
            write_lock(lane, head + inflight_note(lane, entry["n"], regions, ahead))
            inflight = ahead
            iid, region, misses = launch_batch(lane, batch, k, seed, regions, mine)
            if iid is None:
                inflight = None                 # every region answered a capacity code or had no quota: none started
                write_lock(lane, head)
                return started, "capacity", ", ".join(misses)
            inflight["instance"] = (iid, region)
            new = [dict(r, instance_id=iid, region=region, ami=REGIONS[region]["ami"], submitted_utc=_utc())
                   for r in ahead["records"]]
            inflight["records"] = new
            _write_json_synced(lane.state / "launches.json", read_state(lane, "launches.json", list) + new)
            write_lock(lane, head)              # the launch records are on disk: nothing is in flight
            inflight = None
            mine.setdefault(region, []).append(iid)
            started += 1
            tell(batch, iid, region, _utc(_now() + timedelta(hours=bound_h(batch.records))))
    except BaseException as e:
        if inflight is not None:
            if _all_recorded(lane, [r["s3_key"] for r in inflight["records"]]):
                _reset_lock(lane, head)         # the records are on disk: nothing is in flight
            else:
                hold_inflight(lane, entry["n"], regions, inflight, e)
        raise
    return started, "done", None


# ------------------------------------------------------------------------------------------
# collected files
# changed from read_status: takes bytes, needs the run id, and doesn't say why there's none
def parse_status(data, run_id):
    """{run_id, step, rc, ts} from a status.json's bytes, or None when it isn't a status of that run."""
    try:
        d = json.loads(data.decode("utf-8"))
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("run_id") != run_id:
        return None
    st = {k: d.get(k) for k in ("run_id", "step", "rc", "ts")}
    if not (st["step"] is None or type(st["step"]) is int) or not (st["rc"] is None or type(st["rc"]) in (int, str)):
        return None
    return st


# changed: "#" lines are comments, and bytes are read as well as a path
def read_manifest(source):
    """{name: sha256} of a MANIFEST.sha256, given as a path or as bytes; {} when it's absent. ValueError if a line
    isn't '<sha256>  <name>'."""
    if not isinstance(source, bytes):
        try:
            source = Path(source).read_bytes()
        except FileNotFoundError:
            return {}
    out = {}
    for ln in source.decode("ascii").splitlines():
        if ln.strip() and not ln.startswith("#"):
            m = re.fullmatch(r"([0-9a-f]{64})  (\S.*)", ln)
            if not m:
                raise ValueError("a line isn't '<sha256>  <name>'")
            out[m.group(2)] = m.group(1)
    return out


# changed: takes the new lines, keeps "#" lines, and writes synced
def write_manifest(path, new, notes=(), replace=()):
    """MANIFEST.sha256 with the lines of new ({name: sha256}) added, sorted by name, LF, after its "#" lines and those
    of notes. A line already present is never changed, unless its name is in replace."""
    lines = read_manifest(path)
    clash = sorted(n for n, h in new.items() if lines.get(n, h) != h and n not in replace)
    if clash:
        raise Refused("MANIFEST.sha256 holds another SHA-256 of %s" % ", ".join(clash))
    lines.update(new)
    try:
        old = [ln for ln in Path(path).read_bytes().decode("ascii").splitlines() if ln.startswith("#")]
    except FileNotFoundError:
        old = []
    old += ["# %s" % n for n in notes if "# %s" % n not in old]
    write_synced(path, "".join("%s\n" % ln for ln in old + ["%s  %s" % (lines[n], n) for n in sorted(lines)])
                 .encode("ascii"))
