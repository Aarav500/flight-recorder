"""E1b replication on AWS EC2: queued runs back to back on self-terminating g6e (1x L40S) instances. ASCII only.

WHAT
  A copy of scripts/launch_e1b_aws.py (E1b's launcher at 6b73e22, SHA-256 1ed620c3...) for the powered E1b
  replication of experiments/PAID_BUILD_1218_CONTRACT.md (cited as "contract x.y") and
  experiments/e1b_replication/PRESPEC.md. E1b's docstring, read at 6b73e22, describes the instance, the user data,
  the timers, --status, --collect and --audit-trail; all of that holds here except what is listed below.
  experiments/e1b_replication/diffcheck.py refuses any changed top-level statement outside its allowlist (contract
  4.4), and the dry run and --submit both run it. Jobs are baked by experiments/e1b_replication/e1b_repl_job.py's
  bake() from a named commit; this file uploads them and starts the instances.

STAGES (contract 3.1; fixed here and in the job copy's STAGE_SEEDS and RIDER_STAGES, never on the command line)
  smoke_a, smoke_b, smoke_c   judge on count_vowels at seed 1399, one run per instance, g6e.xlarge only. smoke_b
                              carries the riders (logv2, hq, pa); smoke_a and smoke_c carry none. Budget group smoke.
  smoke_b2                    smoke_b again with the faster held-out step (DEVIATIONS.md). Budget group smoke_rerun,
                              which needs its own words in approvals.json "smoke_rerun".
  main                        294 runs: seeds 1300-1348 x {judge, judgegate} x 3 tasks, 12 per instance, seed by
                              seed, with each seed's six runs in a fixed shuffled order (order_key).
  main_replace                the runs listed in runs/e1b_repl/main_replace.json, each seed the next unused one from
                              1349 for its arm and task, at most 45 in all, 14 per instance.
  LAUNCH_CAP is 192 per arm over main and main_replace; the smoke legs don't count. Run ids are e1brep_<arm>_<task>_s<seed>,
  with _leg_a, _leg_b, _leg_b2 or _leg_c on the smoke legs.

S3 AND LOCAL FILES (contract 2.10, 3.1, 3.5)
  s3://fr-deploy-<acct>/e1/e1b_repl/<stage>/<run_id>/ holds E1b's six files plus probe_pa.npz on a rider run (one
  user-data line uploads it). The bucket is parsed from the BUCKET line of scripts/launch_e1b_aws.py, never imported
  and never printed: every line this launcher prints has the account id replaced by <acct>. Local: runs/e1b_repl/,
  with launches.json, instance_hours.json, launch.lock, neutrality_b2.json and one folder per stage holding
  <run_id>.json, logs/, status/, riders/<run_id>.probe_pa.npz and MANIFEST.sha256 (results, job logs, final status
  copies and npz files). Each status copy gets "s3_probe_pa": "present" or "absent".

MODES (contract 4.4)
  --plan        no AWS call and no bake: run ids, instances, seeds, timers, components and the budget arithmetic.
  (default)     also --dry-run: the plan, a bake into a temp folder, every guard, and the read-only AWS checks
                (caller identity, the instance role's policy, existing status.json files). A refusal of the
                caller is printed as a "--submit would REFUSE" line.
  --submit      spends, when every guard passes. --status, --collect and --audit-trail are E1b's.

SPEND GUARDS (contract 4.3, 6 and 8; every one also printed by the dry run)
  * one --submit at a time (runs/e1b_repl/launch.lock), as E1b's;
  * the executed files equal at --commit and in the working tree: the job copy, the lock, this launcher, the
    registry copy, diffcheck.py, rider_bundle.py and every bundle source, and scripts/launch_e1b_aws.py (the
    parsed bucket); the job's package is flightrecorder/ at E1B_PACKAGE_COMMIT, whose tree is E1b's;
  * diffcheck.py passes on the copies at --commit;
  * PRESPEC.md at HEAD holds no DRAFT line, PRESPEC.sha256 binds it, its single ```pins block (after DEVIATIONS.md's
    PIN rows) equals the blobs at --commit and the working tree, and PRESPEC.md.ots stamps its SHA-256;
  * REGISTERED.json at HEAD names the freeze commit and PRESPEC.md's SHA-256, and --commit is registered (the
    freeze commit or a COMMIT row of DEVIATIONS.md at HEAD);
  * PRESPEC.md section 12's row for the stage's group has the registry's ceilings, a date and the author's quoted
    words, and approvals.json at HEAD has the group's cell with the same USD and the same quoted words; smoke_b2's
    group has no row there, and needs only its approvals.json cell (DEVIATIONS.md);
  * E1b's ceiling rule (e1b_repl_registry.committed and room), LAUNCH_CAP and MAX_REPLACEMENTS;
  * at --submit: the caller is checked first (FR-1's caller_problem; a root caller needs --allow-root and a filled
    caller_root cell); before 2027-01-30 (UTC) every --submit needs the caller_root cell filled (D15); main and
    main_replace need runs/e1b_repl/neutrality_b2.json to pass rider_bundle.neutrality_problems (verdict PASS,
    riders_healthy true, this launch's bundle_sha256, no synthetic_fixture key, gate_sha256 equal to
    neutrality_gate.py's pin in riders/PRESPEC.md, the gate at --commit equal to that pin, and REGISTERED.json's
    riders_prespec_sha256), or a filled neutrality_override cell; and, as its own rule, a b_over_a_hours of at most
    RATIO_ASK (1.30), or a filled hours_ratio_override cell (contract 6, version 2); the read-only AWS checks pass.
  * the riders' freeze (riders/PRESPEC.md section 8): rider_bundle.riders_freeze_problems holds at HEAD and in the
    working tree, and riders/PRESPEC.md.ots at HEAD stamps riders/PRESPEC.md's SHA-256 (contract 8 step 5).
  * version 2 (contract 4.6): every stage launches on g6e.xlarge only (TYPES[0]); --submit takes only
    RUNS_PER_INSTANCE[stage] runs an instance; worst_guard() holds each budget group to its worst-case line in
    instance-hours (WORST_H, USD at RATE), counting every unfinished instance to its backstop plus boot slack. It runs
    in --plan, the dry run, before --submit and before each batch.
  * version 2 (contract 4.7): each RunInstances call carries a ClientToken; an error that isn't a capacity code is
    retried once with the same token and then looked up by token; an unknown outcome stops the submit. Before each
    batch, launch.lock gets an IN FLIGHT note (run ids, token seed, tokens, describe lines, the steps that clear it),
    and it goes back to its pid line once the batch's records are on disk. The lock is deleted only when bare.
    aws_guards() refuses any instance tagged Project=flight-recorder-e1b-repl that no launch record names.

    python experiments/e1b_replication/launch_repl_aws.py smoke_a --plan
    python experiments/e1b_replication/launch_repl_aws.py smoke_a --commit=<sha>             # dry run
    python experiments/e1b_replication/launch_repl_aws.py smoke_a --commit=<sha> --submit    # SPEND
    python experiments/e1b_replication/launch_repl_aws.py main --status
    python experiments/e1b_replication/launch_repl_aws.py main --collect
  At --submit, main takes --max-runs in whole seeds (multiples of 6) and --spot is refused (PRESPEC.md section 3).
  Options: --spot  --region=us-east-1|us-east-2  --runs-per-instance=K  --max-runs=N  --show-userdata  --allow-root
"""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True       # leave no new __pycache__ next to the pinned files
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "e1b_replication"))
import e1b_repl_job as J  # noqa: E402  bake(), ARMS, TASKS, STAGE_SEEDS, RIDER_STAGES, run_id(), RUN_ARGS, UV_VERSION
import e1b_repl_registry as R  # noqa: E402  registered commits, and the spend rule shared with analyze_repl
from e1b_repl_registry import BUDGET_GROUP, CEILINGS, PLAN_H, PRICE, TYPES  # noqa: E402,F401  one copy, in the registry

STAGES = ("smoke_a", "smoke_b", "smoke_c", "smoke_b2", "main", "main_replace")
E1B_LAUNCHER = "scripts/launch_e1b_aws.py"     # its BUCKET line is parsed here, never imported, never printed


def _parsed_bucket(path=None):
    """The bucket named on the one 'BUCKET = "fr-deploy-<12 digits>"' line of scripts/launch_e1b_aws.py in the
    working tree, or None (contract 4.4). Never printed: print() below redacts the account id."""
    p = ROOT / E1B_LAUNCHER if path is None else Path(path)
    try:
        text = p.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return None
    found = re.findall(r'^BUCKET = "(fr-deploy-\d{12})"[ \t]*$', text.replace("\r\n", "\n"), re.M)
    return found[0] if len(found) == 1 else None


BUCKET = _parsed_bucket()
ACCOUNT = BUCKET[len("fr-deploy-"):] if BUCKET else None    # the bucket's account; the caller must be in it
BUCKET_REGION = "us-east-1"          # the bucket's region, whatever region an instance runs in
PROFILE = "fr-e1-runner"
CALLER_PROFILE_DEFAULT = "fr-launcher"
CREDENTIAL_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
S3_ROOT = "e1/e1b_repl"              # under e1/, fr-e1-runner's prefix (contract 3.3)
RUNS_DIR = ROOT / "runs" / "e1b_repl"
LAUNCHES = RUNS_DIR / "launches.json"
REPLACE_LIST = RUNS_DIR / "main_replace.json"
INSTANCE_HOURS = R.INSTANCE_HOURS    # runs/e1b_repl/instance_hours.json, read by the registry's committed()
LOCK = RUNS_DIR / "launch.lock"      # held for the whole of a --submit
NEUTRALITY = RUNS_DIR / "neutrality_b2.json"                # Lane D's neutrality gate writes it (DEVIATIONS.md)
AUDIT_RAW = "paper/freeze/e1b_repl_%s/cloudtrail.json"      # gitignored: the raw events hold identity and IP
AUDIT_REDACTED = "runs/e1b_repl/audit/%s_cloudtrail.json"
AUDIT_KEYS = ("EventId", "EventName", "EventTime", "EventSource", "Resources")
PREREG = "experiments/e1b_replication/PRESPEC.md"
PRESPEC_SHA = "experiments/e1b_replication/PRESPEC.sha256"
RIDERS_PRESPEC = "experiments/e1b_replication/riders/PRESPEC.md"
DEVIATIONS = "experiments/e1b_replication/DEVIATIONS.md"
RECEIPTS = (PREREG + ".ots",)
RIDERS_RECEIPTS = (RIDERS_PRESPEC + ".ots",)          # contract 8 step 5: both PRESPEC.md files are stamped
LAUNCHER, AUTORUN = "experiments/e1b_replication/launch_repl_aws.py", None
REGISTRY = "experiments/e1b_replication/e1b_repl_registry.py"
DIFFCHECK = "experiments/e1b_replication/diffcheck.py"
APPROVALS_PATH = "experiments/e1b_replication/approvals.json"   # read at HEAD
D15_UNTIL = datetime(2027, 1, 30, tzinfo=timezone.utc)          # contract 6: the 01-30 no-launch default
RECORD_KEYS = ("stage", "run_id", "arm", "task", "seed", "git_commit", "package_sha256", "template_sha256",
               "lock_sha256", "gate_sha256", "instance_id", "region", "ami", "instance_type", "market",
               "submitted_utc", "s3", "job_sha256", "rider_components", "rider_bundle_sha256")   # E1b's + contract 2.4

# Regions and AMIs. Both AMIs are release 20261002 of the Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu
# 22.04), the one E1's main runs used (us-east-1: what E1's SSM lookup returned on 2026-10-08; us-east-2: E1's pin).
# Checked with describe-images on 2026-10-23: both available, x86_64, root /dev/sda1. Subnets are E1's.
REGIONS = {
    "us-east-1": {"ami": "ami-00803022f231f100e",
                  "subnets": {"us-east-1a": "subnet-0386677a3484341be", "us-east-1b": "subnet-050b222e93f526cd8",
                              "us-east-1c": "subnet-042747a96276b6f96", "us-east-1d": "subnet-028805185f69156e2",
                              "us-east-1e": "subnet-0ca989ad2aa4b4b89", "us-east-1f": "subnet-074261b937ec06406"}},
    "us-east-2": {"ami": "ami-0a2f3a3226fd42ce3",
                  "subnets": {"us-east-2a": "subnet-074b870b48d922f8c", "us-east-2b": "subnet-0c2d1e0b520d8ed3d",
                              "us-east-2c": "subnet-0c20f36c548bb8338"}},
}
REGION_ORDER = ("us-east-1", "us-east-2")
# Instance types and list prices (TYPES, PRICE), PLAN_H (the planning GPU-hours of one run), the section 12 CEILINGS
# and BUDGET_GROUP come from experiments/e1b_registry.py (imported above), shared with e1b_primary.
CAPACITY_CODES = ("InsufficientInstanceCapacity", "SpotMaxPriceTooLow", "Unsupported", "VcpuLimitExceeded",
                  "MaxSpotInstanceCountExceeded")

LAUNCH_CAP = 192             # launches per arm, main and main_replace together (contract 3.1)
MAX_REPLACEMENTS = 45        # in all (contract 3.1)
RUNS_PER_INSTANCE = {"smoke_a": 1, "smoke_b": 1, "smoke_c": 1, "smoke_b2": 1, "main": 12, "main_replace": 14}
# Version 2 (contract 4.6): the worst-case line, in instance-hours on g6e.xlarge, the only type launched.
RATE = 1.877111                                  # USD an instance-hour on g6e.xlarge, all in (design figures, section 2)
# instance-hours: 4.5's hard rows, USD 21.12 and USD 1,949.85 at RATE; one leg to its backstop for smoke_b2, USD 7.04
WORST_H = {"smoke": 11.25, "primary": 1038.75, "smoke_rerun": 3.75}
# Version 2 (contract 6): above this B to A hours ratio of the smoke legs, the main queue waits for the author.
RATIO_ASK = 1.30
# Version 2 (contract 4.7): the tag every instance carries, and the states the tag scan looks at.
PROJECT_TAG = "flight-recorder-e1b-repl"
SCAN_STATES = ("pending", "running", "stopping", "stopped", "shutting-down")

# Instance limits. E1's 48 main runs trained for 1.09-1.17 h each (train_runtime in runs/e1/main, on g6e xlarge,
# 2xlarge and 4xlarge); the per-run timeout is about 2.5 times that, with the first run's install and downloads.
PER_RUN_MIN = 180            # hard timeout around `uv run job.py`
KILL_AFTER_S = 120           # SIGKILL this long after the timeout's SIGTERM
STALL_MIN = 45               # watchdog: stop a job whose status.json has not changed for this long
BACKSTOP_PAD_MIN = 30        # backstop shutdown = per-run timeout x runs + this
BOOT_SLACK_MIN = 15          # launch to boot, when the backstop is set: bounds the hours of a down, unmeasured instance
TICK_S, PUSH_S = 60, 300     # watchdog tick; status.json upload cadence (E1 pushed job.log every 5 minutes)
VOLUME_GB = 100
DOWN = ("shutting-down", "terminated", "stopping", "stopped", "gone")
ENDED = ("terminated", "stopped", "gone")                  # no further instance-hours
_m = re.search(r'^RESULT_PATH = "([^"]+)"', J.UV, re.M)
RESULT_PATH = _m.group(1) if _m else None     # where the baked job writes its result (/tmp/result.json)
_m = re.search(r"^STEPS, GEN, LR, BETA, MAXTOK = (\d+),", J.UV, re.M)
J_STEPS = int(_m.group(1)) if _m else None    # the template's step count, for the status column only

USER_DATA = r"""#!/bin/bash
# E1b batch instance, written by scripts/launch_e1b_aws.py: __N__ run(s) back to back, then power off. It never
# reads job.log or result.json, so it prints no metric value.
set -u
shutdown -h +__BACKSTOP_MIN__      # backstop first: whatever fails below, the instance powers off (and terminates)
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
RES="__RESULT_PATH__"
S3="__S3_STAGE__"
RUNS="__RUN_IDS__"
mkdir -p "$W" && cd "$W" || exit 1
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; runs: $RUNS"
CUR=""; JOB=""; WHY=not-run
: > "$W/done.list"

put() { aws s3 cp "$1" "$2" --only-show-errors || echo "upload failed: $2"; }

set_status() {   # set_status FILE RUN_ID RC: {run_id, step, rc, ts}, keeping the step the job last wrote; RC null while running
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

finish() {       # on any exit: a final rc for every run that has none, boot.log to every run, power off
  trap - EXIT TERM INT HUP
  for R in $RUNS; do
    grep -qx "$R" "$W/done.list" && continue
    if [ "$R" = "$CUR" ]; then
      [ -n "$JOB" ] && kill -TERM "$JOB" 2>/dev/null
      [ -f "$W/run/job.log" ] && put "$W/run/job.log" "$S3/$R/job.log"
      set_status "$W/run/status.json" "$R" interrupted && put "$W/run/status.json" "$S3/$R/status.json"
    else
      rm -f "$W/other.json"
      set_status "$W/other.json" "$R" "$WHY" && put "$W/other.json" "$S3/$R/status.json"
    fi
    echo "$R: final rc written on exit"
  done
  echo "exit $(date -u +%FT%TZ)"
  for R in $RUNS; do put "$W/boot.log" "$S3/$R/boot.log"; done
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { apt-get update -q && apt-get install -yq python3-pip && install_uv; } || { WHY=boot-failed; echo "uv install failed"; exit 1; }
python3 -m uv --version
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1

for R in $RUNS; do
  CUR="$R"; JOB=""; B="$S3/$R"
  rm -rf "$W/run" "$RES" && mkdir -p "$W/run"
  if ! aws s3 cp "$B/job.py" "$W/run/job.py" --only-show-errors || ! aws s3 cp "$B/job.py.lock" "$W/run/job.py.lock" --only-show-errors; then
    echo "$R: job.py or job.py.lock not found"
    set_status "$W/run/status.json" "$R" no-job && put "$W/run/status.json" "$B/status.json"
    echo "$R" >> "$W/done.list"
    continue
  fi
  set_status "$W/run/status.json" "$R" null && put "$W/run/status.json" "$B/status.json"
  echo "$R: start $(date -u +%FT%TZ)"
  cd "$W/run"
  E1B_STATUS_PATH="$W/run/status.json" timeout --kill-after=__KILL_AFTER_S__ __PER_RUN_MIN__m python3 -m __RUN_ARGS__ > "$W/run/job.log" 2>&1 &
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
  wait "$JOB"; RC=$?
  [ "$STALLED" = 1 ] && RC=stalled
  JOB=""
  echo "$R: end rc=$RC $(date -u +%FT%TZ)"
  [ -f "$RES" ] && put "$RES" "$B/result.json"
  [ -f "$W/run/probe_pa.npz" ] && put "$W/run/probe_pa.npz" "$B/probe_pa.npz"
  put "$W/run/job.log" "$B/job.log"
  put "$W/boot.log" "$B/boot.log"
  set_status "$W/run/status.json" "$R" "$RC" && put "$W/run/status.json" "$B/status.json"
  echo "$R" >> "$W/done.list"
done
CUR=""
echo "all runs done $(date -u +%FT%TZ)"
"""
_UD_KEYS = ("__N__", "__BUCKET_REGION__", "__WORKDIR__", "__RESULT_PATH__", "__S3_STAGE__", "__RUN_IDS__",
            "__BACKSTOP_MIN__", "__UV_VERSION__", "__UV_SHA256__", "__KILL_AFTER_S__", "__PER_RUN_MIN__",
            "__RUN_ARGS__", "__TICK_S__", "__STALL_S__", "__PUSH_S__")


# ------------------------------------------------------------------------------------------
# small helpers
def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path, obj):
    """Atomic, LF, ASCII."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def _git(*args):
    """-> (returncode, stdout bytes)."""
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    return r.returncode, r.stdout


def resolve(commit):
    rc, out = _git("rev-parse", "--verify", "--quiet", "%s^{commit}" % commit)
    sha = out.decode().strip()
    return sha if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def blob(rev, path):
    """The committed bytes of path at rev, or None."""
    rc, out = _git("cat-file", "blob", "%s:%s" % (rev, path))
    return out if rc == 0 else None


def same_as_commit(path, rev):
    """None when the working-tree file equals its blob at rev (a CRLF checkout of an LF blob counts as equal), else
    why not."""
    b = blob(rev, path)
    if b is None:
        return "not committed at %s" % rev[:12]
    f = ROOT / path
    if not f.is_file():
        return "missing from the working tree"
    wt = f.read_bytes()
    return None if wt == b or wt.replace(b"\r\n", b"\n") == b else "differs from its blob at %s" % rev[:12]


def _aws_exe():
    return shutil.which("aws") or "aws"      # which() honours PATHEXT, so a Windows aws.exe or aws.cmd is found


def caller_profile(env=None):
    env = os.environ if env is None else env
    return env.get("AWS_PROFILE") or CALLER_PROFILE_DEFAULT


def env_problem(env=None):
    """None, or why the environment is refused: access keys in the environment are not the profile's."""
    env = os.environ if env is None else env
    set_ = [k for k in CREDENTIAL_ENV if env.get(k)]
    return ("%s set in the environment; unset it so every call uses profile %s" % (", ".join(set_), caller_profile(env))
            if set_ else None)


def caller_problem(ident, allow_root=False):
    """None for an identity of the bucket's account that is not the root user (or is the root user, when allow_root:
    --allow-root with the author's recorded yes, root_consent_problem), else why it is refused. ident is
    `aws sts get-caller-identity` output {UserId, Account, Arn}."""
    arn = (ident or {}).get("Arn") if isinstance(ident, dict) else None
    if not isinstance(arn, str) or not arn.startswith("arn:"):
        return "sts get-caller-identity returned no ARN"
    if (arn.endswith(":root") or re.fullmatch(r"arn:aws[\w-]*:iam::\d{12}:root", arn)) and not allow_root:
        return ("the caller is the account root user (%s); launch as fr-launcher (step 43), or pass --allow-root with "
                "the author's dated, quoted yes to a root launch in %s at HEAD (\"caller_root\")"
                % (arn.split(":")[-1], APPROVALS_PATH))
    if str(ident.get("Account")) != ACCOUNT:
        return "the caller's account is not the bucket's (%s)" % ACCOUNT
    return None


def aws_argv(region, args, profile=None):
    """The aws CLI argv: the arguments, then --region, --output json and --profile <caller profile>."""
    return [_aws_exe(), *args, "--region", region, "--output", "json", "--profile", profile or caller_profile()]


def s3_argv(args, profile=None):
    quiet = [] if args[0] == "ls" else ["--only-show-errors"]      # the real `aws s3 ls` rejects the option
    return [_aws_exe(), "s3", *args, "--region", BUCKET_REGION, *quiet, "--profile", profile or caller_profile()]


_CALLER = {"checked": None, "allow_root": False}    # allow_root is set only by main() after root_consent_problem()


def check_caller(run=None):
    """Before the first AWS call of a command: refuse keys in the environment, then a root or foreign caller.
    -> the caller's ARN. run(argv) -> CompletedProcess, for tests."""
    if _CALLER["checked"]:
        return _CALLER["checked"]
    why = env_problem()
    if why:
        raise SystemExit("REFUSE: " + why)
    run = run or (lambda argv: subprocess.run(argv, capture_output=True, text=True))
    r = run(aws_argv(BUCKET_REGION, ["sts", "get-caller-identity"]))
    if r.returncode != 0:
        raise SystemExit("REFUSE: aws sts get-caller-identity failed with profile %s: %s"
                         % (caller_profile(), (r.stderr or "").strip()[-300:]))
    try:
        ident = json.loads(r.stdout)
    except ValueError:
        ident = None
    why = caller_problem(ident, bool(_CALLER.get("allow_root")))
    if why:
        raise SystemExit("REFUSE: " + why)
    _CALLER["checked"] = ident["Arn"]
    return ident["Arn"]


def aws(region, *args):
    """aws CLI -> parsed JSON (None for empty output), as the caller profile. RuntimeError carries the CLI's error."""
    check_caller()
    r = subprocess.run(aws_argv(region, list(args)), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), (r.stderr or "").strip()[-600:]))
    return json.loads(r.stdout) if r.stdout.strip() else None


def s3(*args):
    """aws s3 ... against the bucket's region, as the caller profile -> (returncode, stdout, stderr)."""
    check_caller()
    r = subprocess.run(s3_argv(list(args)), capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def redact(x):
    """str(x) with the account id replaced by <acct> (must-rule 7): the parsed account, any 12-digit account field
    of an ARN and any fr-deploy bucket name."""
    s = str(x)
    if ACCOUNT:
        s = s.replace(ACCOUNT, "<acct>")
    s = re.sub(r"(arn:aws[\w-]*:[\w-]*:[\w-]*:)\d{12}", r"\1<acct>", s)
    return re.sub(r"fr-deploy-\d{12}", "fr-deploy-<acct>", s)


def print(*args, **kw):
    """Every line this launcher prints goes through redact()."""
    import builtins
    builtins.print(*(redact(a) for a in args), **kw)


def _code(err):
    msg = str(err)
    return msg.split("An error occurred (")[-1].split(")")[0] if "An error occurred (" in msg else ""


def stage_key(stage):
    """The stage's S3 key prefix inside the bucket: e1/e1b/<stage>."""
    return "%s/%s" % (S3_ROOT, stage)


def prefix(stage, rid):
    return "s3://%s/%s/%s" % (BUCKET, stage_key(stage), rid)


def result_dir(stage):
    return RUNS_DIR / stage              # contract 3.5: one folder per stage


# ------------------------------------------------------------------------------------------
# plan
def read_replacements():
    """runs/e1b_repl/main_replace.json -> [(arm, task, seed)], checked: registered arm, task and seed (1349-1393),
    no duplicate, each arm and task's seeds 1349, 1350, ... in order (the next unused seed), at most 45 in all."""
    name, seeds = REPLACE_LIST.relative_to(ROOT).as_posix(), J.STAGE_SEEDS["main_replace"]
    if not REPLACE_LIST.exists():
        return []
    try:
        data = json.loads(REPLACE_LIST.read_text(encoding="utf-8"))
    except ValueError as e:
        raise SystemExit("REFUSE: %s is not JSON: %s" % (name, e))
    if not isinstance(data, list):
        raise SystemExit("REFUSE: %s must be a list of [arm, task, seed]" % name)
    rows, nxt = [], {}
    for i, e in enumerate(data):
        if isinstance(e, dict):
            e = [e.get("arm"), e.get("task"), e.get("seed")]
        if not isinstance(e, (list, tuple)) or len(e) != 3:
            raise SystemExit("REFUSE: %s entry %d is not [arm, task, seed]" % (name, i))
        arm, task, seed = e
        if arm not in J.ARMS or task not in J.TASKS or isinstance(seed, bool) or not isinstance(seed, int) \
                or seed not in seeds:
            raise SystemExit("REFUSE: %s entry %d %r is not a registered replacement (arm %s, task %s, seed %d-%d)"
                             % (name, i, e, "/".join(J.ARMS), "/".join(J.TASKS), seeds[0], seeds[-1]))
        want = nxt.get((arm, task), seeds[0])
        if seed != want:
            raise SystemExit("REFUSE: %s entry %d: %s %s seed %d, but the next unused seed for that arm and task is %d"
                             % (name, i, arm, task, seed, want))
        nxt[(arm, task)] = seed + 1
        rows.append((arm, task, seed))
    if len(rows) > MAX_REPLACEMENTS:
        raise SystemExit("REFUSE: %s lists %d replacements; at most %d in all" % (name, len(rows), MAX_REPLACEMENTS))
    return rows


def order_key(row):
    """A main run's place among its seed's six: the SHA-256 of a fixed text naming the run. No generator is involved,
    so the order is the same on every machine and Python version."""
    arm, task, seed = row
    return hashlib.sha256(("e1brep main order %d %s %s" % (seed, arm, task)).encode("ascii")).hexdigest()


def plan(stage):
    """[(arm, task, seed)] in launch order (contract 3.1): each smoke leg is judge on count_vowels at seed 1399;
    main goes seed by seed, so any whole-seed prefix is balanced across arm and task and keeps the pairs together.
    Inside a seed the six runs follow order_key, so neither arm nor any task always goes first."""
    if stage in ("smoke_a", "smoke_b", "smoke_c", "smoke_b2"):
        return [("judge", "count_vowels", J.STAGE_SEEDS[stage][0])]
    if stage == "main":
        return [r for s in J.STAGE_SEEDS["main"]
                for r in sorted(((a, t, s) for a in J.ARMS for t in J.TASKS), key=order_key)]
    return read_replacements()


def load_launches():
    if not LAUNCHES.exists():
        return []
    recs = json.loads(LAUNCHES.read_text(encoding="utf-8"))
    if not isinstance(recs, list):
        raise SystemExit("REFUSE: %s is not a list of launch records" % LAUNCHES.relative_to(ROOT).as_posix())
    return recs


def stage_records(stage, recs=None):
    return [r for r in (load_launches() if recs is None else recs) if r.get("stage") == stage and r.get("instance_id")]


def launched_ids(recs):
    return {r["run_id"] for r in recs if r.get("instance_id")}


def batches(todo, k):
    return [todo[i:i + k] for i in range(0, len(todo), k)]


def backstop_min(n_runs, per_run_min=PER_RUN_MIN):
    return per_run_min * n_runs + BACKSTOP_PAD_MIN


def render(stage, run_ids, workdir="/opt/e1b", result_path=None, per_run_min=PER_RUN_MIN, kill_after_s=KILL_AFTER_S,
           stall_s=STALL_MIN * 60, tick_s=TICK_S, push_s=PUSH_S, backstop=None):
    """The user data of one instance. Every placeholder is used and none is left; ASCII."""
    if not (result_path or RESULT_PATH):
        raise RuntimeError("the template's RESULT_PATH was not found in scripts/e1b_job.py")
    subs = {"__N__": str(len(run_ids)), "__BUCKET_REGION__": BUCKET_REGION, "__WORKDIR__": workdir,
            "__RESULT_PATH__": result_path or RESULT_PATH, "__S3_STAGE__": "s3://%s/%s" % (BUCKET, stage_key(stage)),
            "__RUN_IDS__": " ".join(run_ids),
            "__BACKSTOP_MIN__": str(backstop if backstop is not None else backstop_min(len(run_ids), per_run_min)),
            "__UV_VERSION__": J.UV_VERSION, "__UV_SHA256__": J.UV_WHEEL_SHA256, "__KILL_AFTER_S__": str(kill_after_s),
            "__PER_RUN_MIN__": str(per_run_min), "__RUN_ARGS__": " ".join(J.RUN_ARGS), "__TICK_S__": str(tick_s),
            "__STALL_S__": str(stall_s), "__PUSH_S__": str(push_s)}
    assert set(subs) == set(_UD_KEYS)
    ud = USER_DATA
    for k in _UD_KEYS:
        if k not in ud:
            raise RuntimeError("user-data placeholder %s is unused" % k)
        ud = ud.replace(k, subs[k])
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    if left:
        raise RuntimeError("unsubstituted in user data: %s" % ", ".join(sorted(set(left))))
    ud.encode("ascii")
    return ud


# ------------------------------------------------------------------------------------------
# the pre-registration's freeze record (sections 12, 13), the manifest and its receipt
def freeze_record(text):
    """Section 12 rows {row: {"gpu_h", "usd", "approved"}}, section 13's human-reader value and FILES list."""
    out = {"rows": {}, "reader": None, "files": None}
    s12, s13 = R.section(text, 12), R.section(text, 13)
    if s12:
        rows = R.table_rows(s12)
        head = rows[0] if rows else []
        col = {name: next((i for i, c in enumerate(head) if c.startswith(name)), None)
               for name in ("Ceiling (GPU-hours)", "Ceiling (USD)", "Approved by the author")}
        for r in rows[1:]:
            def num(name):
                i = col[name]
                m = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", r[i]) if i is not None and i < len(r) else None
                return float(m.group(1)) if m else None
            i = col["Approved by the author"]
            out["rows"][r[0]] = {"gpu_h": num("Ceiling (GPU-hours)"), "usd": num("Ceiling (USD)"),
                                 "approved": r[i] if i is not None and i < len(r) else None}
    if s13:
        for r in R.table_rows(s13):
            if r[0].startswith("Human reader before the freeze") and len(r) > 1:
                out["reader"] = r[1]
        m = re.search(r'FILES="([^"]*)"', "\n".join(s13))
        out["files"] = m.group(1).split() if m else None
    return out


def deviation_rows(text, sha):
    """The section 14 rows whose "Commit" column names sha, by the registry's rule (a registered id, full or
    abbreviated, that sha starts with), each as one line of text."""
    rows = R.table_rows(R.section(text, 14))
    if not rows:
        return []
    col = next((i for i, c in enumerate(rows[0]) if c == "Commit"), None)
    if col is None:
        return []
    return [" | ".join(r) for r in rows[1:] if col < len(r) and R.commit_registered(sha, R._HEX.findall(r[col]))]


def names_path(text, path):
    """True when text names the repo path in full (not as part of a longer path)."""
    return re.search(r"(?<![\w./-])%s(?![\w/-]|\.\w)" % re.escape(path), text) is not None


# Section 13's reader cell and section 12's approval cell (F9): a real date and the right words, nothing that says the
# step has not happened yet. A false refusal only means the cell is reworded; a false pass launches without approval.
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
_QUOTED = re.compile('"[^"]*\\w[^"]*"|\u201c[^\u201d]*\\w[^\u201d]*\u201d')     # straight or curly quotes


def _has_date(cell):
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", cell):
        try:
            datetime.strptime(m.group(1), "%Y-%m-%d")
            return True
        except ValueError:
            pass
    return False


def reader_problem(cell):
    """None when section 13's 'Human reader before the freeze' cell holds a YYYY-MM-DD date and the word 'section'
    (which sections were read), else why not."""
    cell = (cell or "").strip()
    if not cell:
        return "is empty"
    m = _NOT_YET.search(cell)
    if m:
        return "says %r" % m.group(0)
    if not _has_date(cell):
        return "has no YYYY-MM-DD date"
    if not re.search(r"\bsections?\b", cell, re.I):
        return "does not say which sections were read (no word 'section')"
    return None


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


def _approvals_at_head():
    """(approvals.json at HEAD as a dict or None, why not or None). The working-tree file must equal the blob."""
    why = same_as_commit(APPROVALS_PATH, "HEAD")
    if why:
        return None, "%s %s" % (APPROVALS_PATH, why)
    raw = blob("HEAD", APPROVALS_PATH)
    try:
        appr = json.loads(raw.decode("utf-8")) if raw is not None else None
    except (ValueError, UnicodeDecodeError):
        appr = None
    if not isinstance(appr, dict):
        return None, "%s is not committed at HEAD as a JSON object" % APPROVALS_PATH
    return appr, None


def root_consent_problem(appr=None):
    """None when approvals.json (at HEAD, unless appr is given) holds the author's dated, quoted yes to launching as
    the account root user: {"caller_root": {"words": "YYYY-MM-DD \"<his words>\""}}. Else why --allow-root is
    refused. The words are checked as every approval cell is (approval_problem); the launcher cannot check what they
    say, so whoever writes the cell copies the author's own words, never a paraphrase."""
    if appr is None:
        appr, why = _approvals_at_head()
        if why:
            return why
    cell = appr.get("caller_root") if isinstance(appr, dict) else None
    if not isinstance(cell, dict):
        return "%s has no \"caller_root\" approval (the author's yes to a launch as the root user)" % APPROVALS_PATH
    why = approval_problem(cell.get("words"))
    return None if why is None else "%s caller_root: the approval %s" % (APPROVALS_PATH, why)


# ---- timestamp receipts (F3). A receipt must be a timestamp, not a request for one.
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_ATTESTATIONS = {bytes.fromhex("83dfe30d2ef90c8e"): "pending", bytes.fromhex("0588960d73d71901"): "Bitcoin"}
OTS_UNARY = (0x02, 0x03, 0x08, 0x67, 0xf2, 0xf3)     # sha1, ripemd160, sha256, keccak256, reverse, hexlify
OTS_BINARY = (0xf0, 0xf1)                            # append, prepend: one varbytes argument
SHA256_OID = bytes.fromhex("0609608648016503040201")      # DER of 2.16.840.1.101.3.4.2.1
SIGNED_DATA_OID = bytes.fromhex("2a864886f70d010702")     # 1.2.840.113549.1.7.2, content octets
TSTINFO_OID = bytes.fromhex("060b2a864886f70d0109100104")  # DER of id-ct-TSTInfo 1.2.840.113549.1.9.16.1.4


def ots_problem(data, digest):
    """None when data is a complete OpenTimestamps proof of digest (magic, version 1, SHA-256 file digest, then a
    timestamp tree parsed to its last byte, as opentimestamps 0.4.5 reads it) holding at least one pending or Bitcoin
    attestation; else why not. The attestation itself (calendar or block header) is not verified here."""
    if data[:31] != OTS_MAGIC:
        return "is not an OpenTimestamps file"
    if data[31:33] != b"\x01\x08":
        return "is not an OpenTimestamps version 1 proof of a SHA-256 file digest"
    if data[33:65] != digest:
        return "stamps another file digest, not the manifest's sha256"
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
    kinds = sorted({OTS_ATTESTATIONS[t] for t in found if t in OTS_ATTESTATIONS})
    if not kinds:
        return "holds no pending or Bitcoin attestation"
    return None


def _der(data, i, end=None):
    """The DER element at i -> (tag, content start, content end), or None. Definite lengths only."""
    end = len(data) if end is None else end
    if i + 2 > end:
        return None
    tag, n, j = data[i], data[i + 1], i + 2
    if n & 0x80:
        k = n & 0x7f
        if not 1 <= k <= 4 or j + k > end:
            return None
        n, j = int.from_bytes(data[j:j + k], "big"), j + k
    return (tag, j, j + n) if j + n <= end else None


def _der_children(data, start, end):
    out, i = [], start
    while i < end:
        e = _der(data, i, end)
        if e is None:
            return None
        out.append(e)
        i = e[2]
    return out


def tsr_problem(data, digest):
    """None when data is an RFC 3161 TimeStampResp: PKIStatus granted (0) or grantedWithMods (1), a timeStampToken
    of CMS signedData with id-ct-TSTInfo content, whose message imprint is SHA-256 of digest; and, when openssl is on
    PATH, `openssl ts -reply -in <file> -text` reads it with "Status: Granted". Else why not. A timestamp request
    (.tsq) fails the first test: it starts with its version INTEGER, not a PKIStatusInfo SEQUENCE. The TSA's
    signature is not verified here."""
    top = _der(data, 0)
    if top is None or top[0] != 0x30 or top[2] != len(data):
        return "is not one DER SEQUENCE"
    kids = _der_children(data, top[1], top[2])
    if not kids or kids[0][0] != 0x30:
        return "is not a timestamp response (no PKIStatusInfo; a timestamp request .tsq is not a receipt)"
    status = _der_children(data, kids[0][1], kids[0][2])
    if not status or status[0][0] != 0x02 or data[status[0][1]:status[0][2]] not in (b"\x00", b"\x01"):
        return "is a timestamp response whose PKIStatus is not granted or grantedWithMods"
    if len(kids) < 2 or kids[1][0] != 0x30:
        return "is a timestamp response without a timeStampToken"
    tok = _der_children(data, kids[1][1], kids[1][2])
    if not tok or tok[0][0] != 0x06 or data[tok[0][1]:tok[0][2]] != SIGNED_DATA_OID:
        return "has a timeStampToken that is not CMS signedData"
    t = data.find(TSTINFO_OID, kids[1][1], kids[1][2])
    if t < 0:
        return "has a timeStampToken without id-ct-TSTInfo content"
    s = data.find(SHA256_OID, t + len(TSTINFO_OID), kids[1][2])      # the TSTInfo's messageImprint algorithm
    if s < 0:
        return "has a TSTInfo whose message imprint is not SHA-256"
    j = s + len(SHA256_OID)
    j += 2 if data[j:j + 2] == b"\x05\x00" else 0                     # optional NULL parameters
    if data[j:j + 34] != b"\x04\x20" + digest:
        return "has a TSTInfo whose message imprint is not the manifest's sha256"
    exe = shutil.which("openssl")
    if exe:
        fd, tmp = tempfile.mkstemp(suffix=".tsr")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            r = subprocess.run([exe, "ts", "-reply", "-in", tmp, "-text"], capture_output=True, text=True,
                               errors="replace")
        finally:
            os.unlink(tmp)
        if r.returncode != 0 or "Status: Granted" not in r.stdout:
            return "is not read by `openssl ts -reply -text` as a granted response (rc %d)" % r.returncode
    return None


def receipt_problem(name, data, digest):
    """None when the receipt is a timestamp of digest (32 bytes): .ots by ots_problem, .tsr by tsr_problem."""
    return ots_problem(data, digest) if name.endswith(".ots") else tsr_problem(data, digest)


def receipt_stamps(name, data, digest):
    return receipt_problem(name, data, digest) is None


def import_closure(rev):
    """Repo files the job imports: the template's own flightrecorder imports, followed through the package at rev
    (absolute and relative imports, function-level ones included), plus every package __init__.py on the way."""
    rc, out = _git("ls-tree", "-r", "--name-only", rev, "flightrecorder/")
    files = set(out.decode().split()) if rc == 0 else set()

    def path_of(mod):
        base = mod.replace(".", "/")
        return next((p for p in (base + ".py", base + "/__init__.py") if p in files), None)

    def imports(tree, mod, is_pkg):
        pkg = mod.split(".") if is_pkg else mod.split(".")[:-1]
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                yield from (a.name for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    base = pkg[:len(pkg) - n.level + 1] if n.level - 1 <= len(pkg) else []
                    target = ".".join(base + ([n.module] if n.module else []))
                else:
                    target = n.module or ""
                yield target
                yield from (target + "." + a.name for a in n.names)

    found, todo = set(), list(imports(ast.parse(J.UV), "__job__", False))
    while todo:
        mod = todo.pop()
        if not (mod == "flightrecorder" or mod.startswith("flightrecorder.")):
            continue
        parts = mod.split(".")
        for k in range(1, len(parts) + 1):
            sub = ".".join(parts[:k])
            p = path_of(sub)
            if p is None or p in found:
                continue
            found.add(p)
            src = blob(rev, p)
            if src is not None:
                todo.extend(imports(ast.parse(src), sub, p.endswith("__init__.py")))
    return sorted(found)


# ------------------------------------------------------------------------------------------
# the freeze (contract 8): PRESPEC.md, its pins and receipt, REGISTERED.json; section 12 and approvals.json (4.3);
# the submit rules of contract 6
_DRAFT = re.compile(r"\bDRAFT\b")
_APPROVAL_FORM = re.compile(r'the author, (\d{4}-\d{2}-\d{2}): "([^"]+)", asked "([^"]+)"')


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def parse_pins(text):
    """PRESPEC.md's single ```pins block (K-judge's form): {path: LF SHA-256}, problems."""
    blocks = R.fenced_blocks(text, "pins")
    if len(blocks) != 1:
        return {}, ["PRESPEC.md holds %d ```pins blocks, not exactly one (contract 7.1)" % len(blocks)]
    pins, fail = {}, []
    for ln in blocks[0]:
        if not ln.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", ln.rstrip())
        if not m:
            fail.append("malformed pin line: %r" % ln[:100])
        elif m.group(2) in pins:
            fail.append("pinned twice: %s" % m.group(2))
        else:
            pins[m.group(2)] = m.group(1)
    if not pins and not fail:
        fail.append("the ```pins block is empty")
    return pins, fail


def effective_pins(pins, rows):
    """Each pin after DEVIATIONS.md's PIN rows, in file order; a row must start from the hash in force (K-judge's)."""
    eff, fail = dict(pins), []
    for path, old, new, _date, _why in rows:
        if path not in eff:
            fail.append("PIN row for %s, which isn't pinned" % path)
        elif eff[path] != old:
            fail.append("PIN row for %s starts from %s, not the pin in force %s" % (path, old[:16], eff[path][:16]))
        else:
            eff[path] = new
    return eff, fail


def bundle_sources():
    """The repository files the rider bundle is built from (rider_bundle.BUNDLE_FILES), or None when Lane D's
    riders/rider_bundle.py can't be imported."""
    try:
        return sorted({src for src, _tar in J._rb().BUNDLE_FILES if src})
    except Exception:            # absent or broken: the caller refuses
        return None


def launch_files():
    """Every file a launch runs or bakes (contract 8 step 2), as repository paths."""
    return sorted({J.TEMPLATE_PATH, J.LOCK_PATH, LAUNCHER, REGISTRY, DIFFCHECK, J.RIDER_BUNDLE_PATH, E1B_LAUNCHER,
                   J.E1B_TEMPLATE_PATH} | set(bundle_sources() or []))


def prespec_problems(sha):
    """Contract 8 at HEAD -> (fail, note, PRESPEC.md text or None). PRESPEC.md committed and equal in the working
    tree, no DRAFT line, PRESPEC.sha256 binding it, its single ```pins block after DEVIATIONS.md's PIN rows equal to
    the blobs at sha and to the working tree (runs/ pins are skipped: the launcher never opens runs/), every launch
    file pinned, and a receipt at HEAD stamping its SHA-256 (ots_problem)."""
    fail, note = [], []
    ps, sh = blob("HEAD", PREREG), blob("HEAD", PRESPEC_SHA)
    if ps is None:
        return ["%s is not committed at HEAD (the freeze, contract 8 step 3)" % PREREG], note, None
    for p in (PREREG, PRESPEC_SHA):
        why = same_as_commit(p, "HEAD") if blob("HEAD", p) is not None else None
        if why:
            fail.append("%s %s" % (p, why))
    text = ps.decode("utf-8", "replace")
    if _DRAFT.search(text):
        fail.append("PRESPEC.md at HEAD still holds a DRAFT line (contract 1, 8)")
    digest = hashlib.sha256(ps.replace(b"\r\n", b"\n")).digest()
    if sh is None:
        fail.append("%s is not committed at HEAD" % PRESPEC_SHA)
    else:
        lines = [ln for ln in sh.decode("ascii", "replace").replace("\r\n", "\n").split("\n")
                 if ln.strip() and not ln.lstrip().startswith("#")]
        m = re.match(r"^([0-9a-f]{64})  PRESPEC\.md(\s|$)", lines[0]) if lines else None
        if m is None:
            fail.append("PRESPEC.sha256 has no line '<sha256>  PRESPEC.md'")
        elif m.group(1) != digest.hex():
            fail.append("PRESPEC.md's LF SHA-256 %s is not PRESPEC.sha256's %s" % (digest.hex()[:16], m.group(1)[:16]))
        else:
            note.append("PRESPEC.md at HEAD matches PRESPEC.sha256 (%s...)" % digest.hex()[:16])
    pins, pf = parse_pins(text)
    fail += pf
    try:
        rows = R.pin_deviations()
    except ValueError as e:
        rows = []
        fail.append("DEVIATIONS.md at HEAD: %s" % e)
    blocks = R.fenced_blocks(text, "pins-untracked")      # never committed (paper/analysis/): the analysis checks them
    untracked = {ln.split()[-1] for b in blocks for ln in b if ln.strip()}
    rows = [r for r in rows if r[0] not in untracked]
    eff, ef = effective_pins(pins, rows)
    fail += ef
    if bundle_sources() is None:
        fail.append("%s can't be imported, so the bundle's sources are unknown" % J.RIDER_BUNDLE_PATH)
    missing = [p for p in launch_files() if p not in eff]
    if pins and missing:
        fail.append("the pins block lacks launch file(s): %s" % ", ".join(missing))
    bad, skipped = [], 0
    for path, want in sorted(eff.items()):
        if path.startswith("runs/"):
            skipped += 1
            continue
        b = blob(sha, path)
        if b is None:
            bad.append("%s is not committed at %s" % (path, sha[:12]))
            continue
        if lf_sha(b) != want:
            bad.append("%s at %s differs from its pin" % (path, sha[:12]))
        f = ROOT / path
        if not f.is_file() or lf_sha(f.read_bytes()) != want:
            bad.append("%s in the working tree differs from its pin" % path)
    fail += ["pins: " + x for x in bad]
    note.append("pins: %d file(s) checked at %s and in the working tree (%d PIN row(s); %d runs/ pin(s) skipped)"
                % (len(eff) - skipped, sha[:12], len(rows), skipped))
    got = [(p, blob("HEAD", p)) for p in RECEIPTS]
    got = [(p, b) for p, b in got if b is not None]
    if not got:
        fail.append("no timestamp receipt committed at HEAD (%s)" % " or ".join(RECEIPTS))
    else:
        why = [(p, ots_problem(b, digest)) for p, b in got]
        ok = [p for p, w in why if w is None]
        if ok:
            note.append("receipt %s stamps PRESPEC.md's SHA-256" % ok[0])
        else:
            fail.append("no receipt stamps PRESPEC.md's SHA-256: %s" % "; ".join("%s %s" % (p, w) for p, w in why))
    return fail, note, text


def section12_problems(text, stage, appr=None):
    """Contract 4.3 steps 1-3 -> (fail, note): section 12's rows equal CEILINGS and the Total row CAP_H and CAP_USD;
    the stage's row holds 'the author, YYYY-MM-DD: "<words>", asked "<the question in section 0>"'; approvals.json at
    HEAD (or appr) has the group's cell with the row's USD and the same quoted words. smoke_rerun (smoke_b2) isn't in
    section 12: DEVIATIONS.md adds it, so only its approvals.json cell is checked, for words and USD, and only when
    that stage launches. Section 12's own rows are held to the registry for every stage."""
    fail, note = [], []
    rows = freeze_record(text)["rows"]
    for _group, (label, ceil_h, ceil_usd) in CEILINGS.items():
        if _group == "smoke_rerun":
            continue
        row = rows.get(label)
        if row is None:
            fail.append("section 12 has no %s row" % label)
        elif row["gpu_h"] != ceil_h or row["usd"] != ceil_usd:
            fail.append("section 12 %s ceilings (%s GPU-h, USD %s) differ from the registry's (%s, %s)"
                        % (label, row["gpu_h"], row["usd"], ceil_h, ceil_usd))
    tot = rows.get("Total")
    if tot is None or tot["gpu_h"] != R.CAP_H or tot["usd"] != R.CAP_USD:
        fail.append("section 12's Total row is not %s GPU-h and USD %s" % (R.CAP_H, R.CAP_USD))
    group = BUDGET_GROUP[stage]
    label, _ceil_h, ceil_usd = CEILINGS[group]
    m = None
    if group == "smoke_rerun":
        note.append("%s approval: approvals.json's own cell; its line is DEVIATIONS.md's, not section 12's" % label)
    else:
        row = rows.get(label)
        if row is None:
            return fail, note
        cell = (row["approved"] or "").strip()
        why = approval_problem(cell)
        m = _APPROVAL_FORM.fullmatch(cell)
        if why:
            return fail + ["section 12 %s row: 'Approved by the author' %s at HEAD" % (label, why)], note
        if m is None:
            return fail + ["section 12 %s row: the approval isn't in the form 'the author, YYYY-MM-DD: \"<his words>\", "
                           "asked \"<the question in section 0>\"'" % label], note
        if m.group(3) not in " ".join(ln.strip() for ln in (R.section(text, 0) or [])):
            return fail + ["section 12 %s row: the question it quotes isn't in section 0" % label], note
        note.append("section 12 %s approval: the author, %s" % (label, m.group(1)))
    if appr is None:
        appr, why = _approvals_at_head()
        if why:
            return fail + [why], note
    cellj = appr.get(group) if isinstance(appr, dict) else None
    if not isinstance(cellj, dict):
        return fail + ["%s has no %r cell (contract 6)" % (APPROVALS_PATH, group)], note
    why = approval_problem(cellj.get("words"))
    if why:
        fail.append("%s %s: the approval %s" % (APPROVALS_PATH, group, why))
    elif m is not None and _QUOTED.search(cellj["words"]).group(0)[1:-1] != m.group(2):
        fail.append("%s %s quotes other words than section 12's %s row" % (APPROVALS_PATH, group, label))
    usd = cellj.get("usd")
    if isinstance(usd, bool) or not isinstance(usd, (int, float)) or float(usd) != ceil_usd:
        fail.append("%s %s: usd is not the %s ceiling, USD %s (contract 6)" % (APPROVALS_PATH, group, label, ceil_usd))
    return fail, note


def submit_rules(stage, bundle_sha256, appr=None, now=None, neutrality=None, commit=None, riders=None):
    """Contract 6 at --submit, beside the caller check (check_caller): before 2027-01-30 (UTC) a filled caller_root
    cell (D15). For main and main_replace, runs/e1b_repl/neutrality_b2.json (or neutrality, for tests) must pass
    rider_bundle.neutrality_problems: verdict PASS, riders_healthy true, this launch's bundle_sha256, no
    synthetic_fixture key, gate_sha256 equal to neutrality_gate.py's pin in riders/PRESPEC.md at HEAD, the gate at
    the launch commit (commit, default HEAD) equal to that pin, and the riders_prespec_sha256 REGISTERED.json names;
    unless the neutrality_override cell is filled. And, as its own rule (version 2), b_over_a_hours must be a number
    no larger than RATIO_ASK, unless the hours_ratio_override cell is filled, whether or not neutrality_override is.
    riders: {"gate_pin", "gate_at_commit", "riders_prespec_sha256"} for tests; read from git when None.
    -> refusals."""
    if appr is None:
        appr, why = _approvals_at_head()
        if why:
            return [why]
    filled = lambda key: isinstance(appr.get(key), dict) and approval_problem(appr[key].get("words")) is None
    fail = []
    now = now or datetime.now(timezone.utc)
    if now < D15_UNTIL and not filled("caller_root"):
        fail.append("D15: before 2027-01-30 (UTC) every --submit needs the author's dated, quoted words in %s "
                    "\"caller_root\" (its question names D15; contract 6)" % APPROVALS_PATH)
    if stage not in ("main", "main_replace"):
        return fail
    nv = neutrality
    if nv is None:
        try:
            nv = json.loads(NEUTRALITY.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            nv = None
    name = NEUTRALITY.relative_to(ROOT).as_posix()
    if not filled("neutrality_override"):
        if not isinstance(nv, dict):
            fail.append("no readable %s: the main queue waits for the neutrality gate (contract 6)" % name)
        else:
            try:
                RB = J._rb()
                gate = riders if riders is not None else riders_gate_inputs(commit)
            except Exception as e:       # absent or broken: refused, never skipped
                RB, gate = None, None
                fail.append("%s: the gate's pin could not be read: %s: %s (contract 6)"
                            % (name, type(e).__name__, str(e)[:200]))
            if RB is not None:
                if gate.get("riders_prespec_sha256") is None:
                    fail.append("%s: REGISTERED.json at HEAD names no riders_prespec_sha256 to check the verdict "
                                "against (contract 4.2, 6)" % name)
                fail += ["%s: %s (contract 6)" % (name, p) for p in RB.neutrality_problems(
                    nv, bundle_sha256, gate.get("gate_pin"), gate.get("gate_at_commit"),
                    gate.get("riders_prespec_sha256"))]
    if not filled("hours_ratio_override"):
        r = nv.get("b_over_a_hours") if isinstance(nv, dict) else None
        if isinstance(r, bool) or not isinstance(r, (int, float)) or r != r or abs(r) == float("inf"):
            fail.append("%s: b_over_a_hours is %s, not a number, so the replacements' room under the USD 970 line is "
                        "unknown; the main queue waits for the author's dated, quoted words in %s "
                        "\"hours_ratio_override\" (contract 6, version 2)"
                        % (name, "missing" if not isinstance(nv, dict) or "b_over_a_hours" not in nv else repr(r),
                           APPROVALS_PATH))
        elif r > RATIO_ASK:
            fail.append("%s: the smoke legs' B to A hours ratio %.4f is above %.2f, so the replacements are likely to "
                        "be refused at the USD 970 line (contract 4.5); the main queue waits for the author's dated, "
                        "quoted words in %s \"hours_ratio_override\" (contract 6, version 2)"
                        % (name, r, RATIO_ASK, APPROVALS_PATH))
    return fail


def _work_bytes(path):
    """The working-tree bytes of a repository path, or None."""
    f = ROOT / path
    return f.read_bytes() if f.is_file() else None


def riders_gate_inputs(commit=None):
    """What submit_rules() checks a neutrality verdict against (riders/PRESPEC.md sections 5 and 8; contract 6):
    {"gate_pin": neutrality_gate.py's pin in riders/PRESPEC.md at HEAD (after DEVIATIONS.md's PIN rows),
    "gate_at_commit": neutrality_gate.py's LF SHA-256 at commit (default HEAD) or None, "riders_prespec_sha256":
    REGISTERED.json's, or None}."""
    RB = J._rb()
    _probs, info = RB.riders_freeze_problems(lambda p: blob("HEAD", p), blob, _work_bytes)
    g = blob(commit or "HEAD", RB.GATE_PATH)
    try:
        reg = R.read_registered()
    except ValueError:
        reg = None
    return {"gate_pin": info.get("gate_pin"), "gate_at_commit": RB.lf_sha256(g) if g is not None else None,
            "riders_prespec_sha256": reg["riders_prespec_sha256"] if reg else None}


def riders_problems():
    """The riders' freeze at --commit -> (fail, note): rider_bundle.riders_freeze_problems at HEAD, at the freeze
    commit and in the working tree (riders/PRESPEC.md section 8), and a receipt at HEAD (RIDERS_RECEIPTS) stamping
    riders/PRESPEC.md's LF SHA-256 (contract 8 step 5)."""
    fail, note = [], []
    try:
        RB = J._rb()
        probs, info = RB.riders_freeze_problems(lambda p: blob("HEAD", p), blob, _work_bytes)
    except Exception as e:           # absent or broken: refused, never skipped
        return ["riders freeze: could not be checked: %s: %s" % (type(e).__name__, str(e)[:200])], note
    fail += ["riders freeze: " + p for p in probs]
    if not probs:
        note.append("riders freeze: %d pins of riders/PRESPEC.md hold at HEAD and in the working tree (%d PIN row(s))"
                    % (len(info.get("pins") or {}), info.get("pin_rows") or 0))
    rp = blob("HEAD", RIDERS_PRESPEC)
    if rp is None:
        return fail, note
    digest = hashlib.sha256(rp.replace(b"\r\n", b"\n")).digest()
    got = [(p, blob("HEAD", p)) for p in RIDERS_RECEIPTS]
    got = [(p, b) for p, b in got if b is not None]
    if not got:
        fail.append("no timestamp receipt of riders/PRESPEC.md committed at HEAD (%s; contract 8 step 5)"
                    % " or ".join(RIDERS_RECEIPTS))
        return fail, note
    why = [(p, ots_problem(b, digest)) for p, b in got]
    ok = [p for p, w in why if w is None]
    if ok:
        note.append("receipt %s stamps riders/PRESPEC.md's SHA-256" % ok[0])
    else:
        fail.append("no receipt stamps riders/PRESPEC.md's SHA-256: %s" % "; ".join("%s %s" % (p, w) for p, w in why))
    return fail, note


# ------------------------------------------------------------------------------------------
# guards
def guards(stage, commit, todo, recs, submit, hours=None):
    """-> (refusals, notes). Reads git and local files only; the AWS checks are aws_guards(), the submit rules
    submit_rules() (both called by launch())."""
    fail, note = [], []
    if commit is None:
        (fail if submit else note).append("--commit is required with --submit (this dry run checks against HEAD)")
    sha = resolve(commit or "HEAD")
    head = resolve("HEAD")
    if sha is None:
        fail.append("commit %r is unknown" % (commit or "HEAD"))
        return fail, note
    note.append("commit %s%s" % (sha, "" if commit else " (HEAD)"))
    if BUCKET is None:
        fail.append("no single BUCKET line was found in %s; the S3 prefix is unknown" % E1B_LAUNCHER)
    # every executed file committed and unchanged in the working tree
    for p in launch_files():
        why = same_as_commit(p, sha)
        if why:
            fail.append("%s %s" % (p, why))
    # E1b's package (contract 2.4): the tree at E1B_PACKAGE_COMMIT, and the job's import closure there
    rc, out = _git("rev-parse", "--verify", "%s:%s" % (J.E1B_PACKAGE_COMMIT, J.PACKAGE_DIR))
    if rc != 0 or out.decode().strip() != J.E1B_PACKAGE_TREE:
        fail.append("%s/ at E1B_PACKAGE_COMMIT %s is not E1b's tree %s" % (J.PACKAGE_DIR, J.E1B_PACKAGE_COMMIT[:12],
                                                                         J.E1B_PACKAGE_TREE[:12]))
    closure = import_closure(J.E1B_PACKAGE_COMMIT)
    note.append("job import closure at %s: %s" % (J.E1B_PACKAGE_COMMIT[:12], ", ".join(closure) or "NONE FOUND"))
    if not closure:
        fail.append("no flightrecorder module of the job's import closure is committed at %s" % J.E1B_PACKAGE_COMMIT)
    # the diff check (contract 4.4) on the copies as committed at sha
    try:
        if str(ROOT / "experiments" / "e1b_replication") not in sys.path:
            sys.path.insert(0, str(ROOT / "experiments" / "e1b_replication"))
        import diffcheck
        probs = diffcheck.check(sha)
        fail += ["diffcheck: " + x for x in probs]
        if not probs:
            note.append("diffcheck: the three copies at %s change only allowlisted statements" % sha[:12])
    except Exception as e:           # absent or broken: refused, never skipped
        fail.append("diffcheck could not run: %s: %s" % (type(e).__name__, str(e)[:200]))
    # PRESPEC.md, its pins and receipt (contract 8)
    pf, pn, text = prespec_problems(sha)
    fail += pf
    note += pn
    # REGISTERED.json and the registered commits (contract 4.2)
    try:
        reg = R.read_registered()
        toks = R.registered_commits()
    except ValueError as e:
        reg, toks = None, []
        fail.append("REGISTERED.json or DEVIATIONS.md at HEAD: %s" % e)
    if reg is None:
        fail.append("REGISTERED.json is not committed at HEAD: there is no freeze commit to launch from")
    else:
        note.append("freeze commit (REGISTERED.json): %s" % reg["commit"])
        ps = blob("HEAD", PREREG)
        if ps is not None and lf_sha(ps) != reg["prespec_sha256"]:
            fail.append("REGISTERED.json's prespec_sha256 is not PRESPEC.md's at HEAD")
        rp = blob("HEAD", RIDERS_PRESPEC)
        if rp is None or lf_sha(rp) != reg["riders_prespec_sha256"]:
            fail.append("REGISTERED.json's riders_prespec_sha256 is not %s's at HEAD" % RIDERS_PRESPEC)
    # the riders' freeze and its receipt (riders/PRESPEC.md section 8; contract 8 steps 2 and 5)
    rf, rn = riders_problems()
    fail += rf
    note += rn
    if not R.commit_registered(sha, toks):
        fail.append("commit %s is neither the freeze commit (REGISTERED.json) nor a COMMIT row of DEVIATIONS.md at "
                    "HEAD; jobs are built only from a registered commit (contract 4.2)" % sha[:12])
    # section 12 and approvals.json (contract 4.3)
    if text is not None:
        sf, sn = section12_problems(text, stage)
        fail += sf
        note += sn
    if head and head != sha:
        note.append("HEAD %s; the freeze record above is read from HEAD, the jobs from %s" % (head[:12], sha[:12]))
    fail += budget_guard(stage, todo, recs, note, R.load_instance_hours(INSTANCE_HOURS) if hours is None else hours)
    return fail, note


def budget_guard(stage, todo, recs, note, hours):
    """Ceiling (section 12), LAUNCH_CAP and the replacement allowance, for this launch at the cheapest type.
    Committed spend is e1b_registry.committed: per instance, the larger of runs x PLAN_H and its measured hours."""
    fail = []
    group = BUDGET_GROUP[stage]
    label, ceil_h, ceil_usd = CEILINGS[group]
    c_usd, c_h = R.committed(recs, group, hours)
    insts = {r["instance_id"] for r in recs if r.get("instance_id") and BUDGET_GROUP.get(r.get("stage")) == group}
    measured = sum(1 for i in insts if isinstance(hours.get(i), dict) and hours[i].get("hours") is not None)
    n = len(todo)
    add_usd, add_h = n * PLAN_H * TYPES[0][1], n * PLAN_H
    note.append("%s ceiling USD %.0f / %.0f GPU-h: committed USD %.2f / %.1f GPU-h (%d instance(s), %d measured; each "
                "at the larger of runs x %.3f h and its measured hours); this launch at the cheapest type USD %.2f / "
                "%.1f GPU-h (%d runs x %.3f h x $%.3f/h)"
                % (label, ceil_usd, ceil_h, c_usd, c_h, len(insts), measured, PLAN_H, add_usd, add_h, n, PLAN_H,
                   TYPES[0][1]))
    if c_usd + add_usd > ceil_usd + 1e-9 or c_h + add_h > ceil_h + 1e-9:
        fail.append("%s ceiling: committed USD %.2f + this launch USD %.2f > USD %.0f, or %.1f + %.1f GPU-h > %.0f"
                    % (label, c_usd, add_usd, ceil_usd, c_h, add_h, ceil_h))
    if stage in ("main", "main_replace"):
        for arm in J.ARMS:
            k = sum(1 for r in recs if r.get("instance_id") and r.get("stage") in ("main", "main_replace")
                    and r.get("arm") == arm) + sum(1 for a, _t, _s in todo if a == arm)
            if k > LAUNCH_CAP:
                fail.append("LAUNCH_CAP: %d launches in arm %s with this launch; at most %d" % (k, arm, LAUNCH_CAP))
        if stage == "main_replace":
            k = len(stage_records("main_replace", recs)) + n
            if k > MAX_REPLACEMENTS:
                fail.append("%d replacements with this launch; at most %d in all" % (k, MAX_REPLACEMENTS))
    return fail


def worst_guard(stage, todo_batches, recs, hours, note=None):
    """The worst-case line of contract 4.6 (version 2) -> refusals. No AWS call and no file read: hours is the
    instance-hours dict the caller holds, as budget_guard() takes it. For the stage's budget group it sums each
    launched instance's hours (its measured hours when final, else the larger of its measured hours so far and its
    backstop plus boot slack, (backstop_min(n) + BOOT_SLACK_MIN) / 60 for the n records naming it) and each batch of
    this launch's (backstop_min(len(batch)) + BOOT_SLACK_MIN) / 60. It refuses a sum above WORST_H[group], and any
    launch record of the group whose type isn't g6e.xlarge, since only on that type is a line in hours a line in
    USD. note, when given, gets the figures."""
    group = BUDGET_GROUP[stage]
    hours = hours if isinstance(hours, dict) else {}
    line, itype = WORST_H[group], TYPES[0][0]
    fail, per = [], {}
    for r in recs:
        if r.get("instance_id") and BUDGET_GROUP.get(r.get("stage")) == group:
            per.setdefault(r["instance_id"], []).append(r)
    other = sorted({"%s (%s)" % (iid, v.get("instance_type")) for iid, rs in per.items() for v in rs
                    if v.get("instance_type") != itype})
    if other:
        fail.append("worst-case line: launch record(s) of group %s name a type other than %s: %s (contract 4.6)"
                    % (group, itype, ", ".join(other)))
    have = final = 0
    for iid, rs in sorted(per.items()):
        h = hours.get(iid)
        got = h.get("hours") if isinstance(h, dict) else None
        got = float(got) if isinstance(got, (int, float)) and not isinstance(got, bool) else None
        if isinstance(h, dict) and h.get("final") is True and got is not None:
            have += got
            final += 1
        else:
            have += max(got or 0.0, (backstop_min(len(rs)) + BOOT_SLACK_MIN) / 60.0)
    add = sum((backstop_min(len(b)) + BOOT_SLACK_MIN) / 60.0 for b in todo_batches if b)
    n_new = sum(1 for b in todo_batches if b)
    if note is not None:
        note.append("worst-case line (group %s): %.2f instance-hours, USD %.2f at USD %.6f/h; launched %d instance(s) "
                    "(%d final) count %.2f h (USD %.2f), this launch's %d instance(s) to their backstops %.2f h (USD "
                    "%.2f); together %.2f h (USD %.2f)"
                    % (group, line, line * RATE, RATE, len(per), final, have, have * RATE, n_new, add, add * RATE,
                       have + add, (have + add) * RATE))
    if have + add > line + 1e-9:
        fail.append("worst-case line (group %s): launched instances %.2f h + this launch %.2f h = %.2f instance-hours "
                    "(USD %.2f at USD %.6f/h) > %.2f h (USD %.2f) (contract 4.6)"
                    % (group, have, add, have + add, (have + add) * RATE, RATE, line, line * RATE))
    return fail


def packing_problem(stage, k):
    """Contract 4.6 rule 2 (version 2): --submit takes only RUNS_PER_INSTANCE[stage] runs an instance. None or why."""
    want = RUNS_PER_INSTANCE[stage]
    return None if k == want else ("--runs-per-instance=%d: --submit takes only %d for %s, since the worst-case line "
                                   "counts each instance's backstop (contract 4.6)" % (k, want, stage))


def aws_guards(stage, todo):
    """Read-only AWS checks before any spend: the instance role reaches the stage's prefix, no run of this launch
    already has a status.json in S3 (a launch whose record was lost), and (version 2, contract 4.7) no instance
    tagged Project=flight-recorder-e1b-repl that is pending, running, stopping, stopped or shutting down in a region
    of REGION_ORDER lacks a launch record, whatever its stage."""
    fail = []
    try:
        docs = []
        prof = aws(BUCKET_REGION, "iam", "get-instance-profile", "--instance-profile-name", PROFILE)
        for role in [r["RoleName"] for r in prof["InstanceProfile"]["Roles"]]:
            for name in aws(BUCKET_REGION, "iam", "list-role-policies", "--role-name", role)["PolicyNames"]:
                docs.append(aws(BUCKET_REGION, "iam", "get-role-policy", "--role-name", role,
                                "--policy-name", name)["PolicyDocument"])
            for p in aws(BUCKET_REGION, "iam", "list-attached-role-policies", "--role-name", role)["AttachedPolicies"]:
                arn = p["PolicyArn"]
                ver = aws(BUCKET_REGION, "iam", "get-policy", "--policy-arn", arn)["Policy"]["DefaultVersionId"]
                docs.append(aws(BUCKET_REGION, "iam", "get-policy-version", "--policy-arn", arn,
                                "--version-id", ver)["PolicyVersion"]["Document"])
        arn = "arn:aws:s3:::%s/%s/%s/job.py" % (BUCKET, stage_key(stage), J.run_id(*todo[0], stage) if todo else "x")
        for action in ("s3:GetObject", "s3:PutObject"):
            if not policy_allows(docs, action, arn):
                fail.append("instance role %s does not allow %s on %s (its policy must cover arn:aws:s3:::%s/%s/*; "
                            "the role has allowed arn:aws:s3:::%s/e1/* since E1)"
                            % (PROFILE, action, arn, BUCKET, S3_ROOT, BUCKET))
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read the instance role's policies: %s" % str(e)[:300])
    uri = "s3://%s/%s/" % (BUCKET, stage_key(stage))
    rc, out, err = s3("ls", uri, "--recursive")
    if rc not in (0, 1):             # 1: nothing under the prefix yet
        fail.append("could not list %s: %s" % (uri, err.strip()[-300:]))
    have = {ln.split()[-1] for ln in out.splitlines() if ln.strip()} if rc == 0 else set()
    for a, t, s in todo:
        key = "%s/%s/status.json" % (stage_key(stage), J.run_id(a, t, s, stage))
        if key in have:
            fail.append("%s already exists: this run was launched before" % key)
    # version 2 (contract 4.7): every instance of the replication that is up must have a launch record, any stage
    known = {r.get("instance_id") for r in load_launches() if r.get("instance_id")}
    for region in REGION_ORDER:
        try:
            got = aws(region, "ec2", "describe-instances", "--filters", "Name=tag:Project,Values=%s" % PROJECT_TAG,
                      "Name=instance-state-name,Values=%s" % ",".join(SCAN_STATES))
            insts = [i for res in (got or {}).get("Reservations", []) for i in res.get("Instances", [])]
        except (RuntimeError, KeyError, TypeError, AttributeError, ValueError) as e:
            fail.append("could not scan %s for instances tagged Project=%s: %s (contract 4.7)"
                        % (region, PROJECT_TAG, str(e)[:300]))
            continue
        for i in insts:
            iid = i.get("InstanceId") if isinstance(i, dict) else None
            if iid not in known:
                fail.append("instance %s in %s (tagged Project=%s, %s) has no launch record in %s: a batch whose "
                            "record was lost, or a --submit still in flight. Settle it first (launch.lock's IN "
                            "FLIGHT steps; contract 4.7)"
                            % (iid, region, PROJECT_TAG, ((i.get("State") or {}).get("Name") or "state unknown")
                               if isinstance(i, dict) else "state unknown", LAUNCHES.relative_to(ROOT).as_posix()))
    return fail


def policy_allows(docs, action, arn):
    """An Allow statement covers action on arn and no Deny does (identity policies only; wildcards as fnmatch)."""
    def hits(st, key, value):
        vals = st.get(key, [])
        vals = [vals] if isinstance(vals, str) else vals
        return any(fnmatch.fnmatchcase(value.lower() if key == "Action" else value, v.lower() if key == "Action" else v)
                   for v in vals)
    allow = False
    for doc in docs:
        sts = doc.get("Statement", []) if isinstance(doc, dict) else []
        for st in [sts] if isinstance(sts, dict) else sts:
            if hits(st, "Action", action) and hits(st, "Resource", arn):
                if st.get("Effect") == "Deny":
                    return False
                allow = allow or st.get("Effect") == "Allow"
    return allow


# ------------------------------------------------------------------------------------------
# submit
def launch_batch(stage, k, ud_path, tmp, n_runs, room_usd, room_h, regions, market, token_seed=None):
    """One instance through regions x subnets on g6e.xlarge only (contract 4.6, version 2), refused when its estimate
    would cross the ceiling. Each RunInstances spec carries client_token(token_seed, region, subnet) (contract 4.7).
    On an error that isn't a capacity code the same request is sent once more; if that fails too, in any way, the
    token is looked up (describe-instances, read-only). An instance found counts as launched; otherwise the outcome
    is unknown and SystemExit stops the submit, which keeps launch.lock's IN FLIGHT note.
    -> (instance, region, ami, type, misses)."""
    if token_seed is None:
        raise RuntimeError("launch_batch() needs the batch's ClientToken seed (contract 4.7)")
    misses = []
    itype, usd = TYPES[0]
    if n_runs * PLAN_H * usd > room_usd + 1e-9 or n_runs * PLAN_H > room_h + 1e-9:
        return None, None, None, None, ["%s:OverCeiling" % itype]
    for region in regions:
        cfg = REGIONS[region]
        spec = {"ImageId": cfg["ami"], "InstanceType": itype, "MinCount": 1, "MaxCount": 1,
                "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
                "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                    "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
                "MetadataOptions": {"HttpTokens": "required"},
                "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                    {"Key": "Name", "Value": "fr-e1brep-%s-%d" % (stage, k)},
                    {"Key": "Project", "Value": PROJECT_TAG}, {"Key": "Stage", "Value": stage}]}]}
        if market == "spot":
            spec["InstanceMarketOptions"] = {"MarketType": "spot", "SpotOptions": {
                "SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}}
        for az, subnet in cfg["subnets"].items():
            tok = client_token(token_seed, region, subnet)
            spec["SubnetId"], spec["ClientToken"] = subnet, tok
            sp = tmp / ("batch%d.json" % k)
            sp.write_text(json.dumps(spec), encoding="ascii")
            call = ("ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                    "--user-data", "file://" + ud_path.as_posix())
            try:
                return aws(region, *call)["Instances"][0], region, cfg["ami"], itype, misses
            except RuntimeError as e:
                code = _code(e)
                if code in CAPACITY_CODES:
                    misses.append("%s/%s/%s:%s" % (region, itype, az, code))
                    if code == "VcpuLimitExceeded":      # a regional quota: no other AZ helps
                        break
                    continue
                first = e
            try:                                         # the same request, the same token: EC2 returns its instance
                return aws(region, *call)["Instances"][0], region, cfg["ami"], itype, misses
            except RuntimeError as e:
                second = e
            found, why = lookup_token(region, tok)
            if found is not None:
                print("batch %d: RunInstances in %s (%s) failed twice (%s); the ClientToken lookup found %s, which "
                      "counts as launched (contract 4.7)" % (k, region, az, _short(second), found.get("InstanceId")))
                return found, region, cfg["ami"], itype, misses
            raise SystemExit("STOP: batch %d: RunInstances in %s (%s) failed (%s), the retry with the same ClientToken "
                             "failed (%s), and the ClientToken lookup %s. The outcome is unknown: %s keeps its IN "
                             "FLIGHT note; follow its steps before anything else is submitted (contract 4.7)"
                             % (k, region, az, _short(first), _short(second), why,
                                LOCK.relative_to(ROOT).as_posix()))
    return None, None, None, None, misses


def client_token(seed, region, subnet):
    """RunInstances ClientToken (FR-1b's, contract 4.7): the first 64 hex digits of SHA-256(seed|region|subnet).
    Deterministic, so a repeated identical request returns the instance already started instead of a second one."""
    return hashlib.sha256(("%s|%s|%s" % (seed, region, subnet)).encode("utf-8")).hexdigest()[:64]


def token_seed(commit, stage, start, k, rids):
    """A batch's ClientToken seed (contract 4.7): e1brep|<git_commit>|<stage>|<start>|<batch index>|<run ids>, where
    start is the --submit's start time as acquire_lock() wrote it into the lock, so a later --submit's tokens are
    fresh."""
    return "e1brep|%s|%s|%s|%d|%s" % (commit, stage, start, k, ",".join(rids))


def batch_tokens(seed, regions):
    """[(region, availability zone, subnet, ClientToken)] for every region and subnet launch_batch() may try with
    seed, in its order."""
    return [(region, az, subnet, client_token(seed, region, subnet)) for region in regions
            for az, subnet in REGIONS[region]["subnets"].items()]


def lookup_token(region, tok):
    """The instance a ClientToken started in region (describe-instances, read-only) -> (instance or None, why none):
    'found nothing' or 'failed: <error>'."""
    try:
        got = aws(region, "ec2", "describe-instances", "--filters", "Name=client-token,Values=%s" % tok)
        insts = [i for res in (got or {}).get("Reservations", []) for i in res.get("Instances", [])]
    except (RuntimeError, KeyError, TypeError, AttributeError, ValueError) as e:
        return None, "failed: %s" % _short(e)
    insts = [i for i in insts if isinstance(i, dict) and i.get("InstanceId")]
    return (insts[0], None) if insts else (None, "found nothing")


def _short(e):
    return redact(str(e)).replace("\n", " ")[-300:]


def launch_record(stage, run, prov, inst, region, ami, itype, market, now):
    """One launch record: E1b's keys in its order, then the rider fields of contract 2.4."""
    arm, task, seed = run
    rid = J.run_id(arm, task, seed, stage)
    rec = {"stage": stage, "run_id": rid, "arm": arm, "task": task, "seed": seed}
    rec.update((f, prov[f]) for f in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256"))
    rec.update({"instance_id": inst["InstanceId"], "region": region, "ami": ami, "instance_type": itype,
                "market": market, "submitted_utc": now, "s3": prefix(stage, rid), "job_sha256": prov["job_sha256"],
                "rider_components": list(prov["rider_components"]), "rider_bundle_sha256": prov["rider_bundle_sha256"]})
    assert tuple(rec) == RECORD_KEYS
    return rec


def submit(stage, todo_batches, baked, regions, market, hours):
    """Launch the batches in order, each on one instance. Before each, runs/e1b/launches.json is read again: a run
    some other process launched meanwhile is dropped, and the ceiling, LAUNCH_CAP, the replacement allowance and
    (version 2) the worst-case line are checked again against the records as they are now. Version 2 (contract
    4.7): before launch_batch() the batch's IN FLIGHT note is appended to launch.lock and flushed to disk; once the
    batch's launch records are on disk (flushed too), or no instance started, the lock goes back to its pid line. An
    exception or Ctrl+C in between appends why (redacted) and keeps the note, and main() then keeps the lock.
    submit() runs only while acquire_lock()'s lock exists: its start time seeds the ClientTokens."""
    group = BUDGET_GROUP[stage]
    hours = R.load_instance_hours(INSTANCE_HOURS) if hours is None else hours
    head = lock_head()
    start = re.search(r"since (\S+)", head).group(1) if head and re.search(r"since (\S+)", head) else None
    if start is None:
        raise SystemExit("REFUSE: submit() runs only while %s holds acquire_lock()'s pid line (contract 4.7)"
                         % LOCK.relative_to(ROOT).as_posix())
    tmp = Path(tempfile.mkdtemp(prefix="e1b_launch_"))     # no spaces: the aws exe takes file:// paths
    launched, inflight = 0, None
    try:
        for k, batch in enumerate(todo_batches):
            recs = load_launches()
            done = launched_ids(recs)
            meanwhile = [J.run_id(*r, stage) for r in batch if J.run_id(*r, stage) in done]
            if meanwhile:
                print("skip (launched meanwhile, now in %s): %s" % (LAUNCHES.relative_to(ROOT).as_posix(),
                                                                    ", ".join(meanwhile)))
                batch = [r for r in batch if J.run_id(*r, stage) not in done]
            if not batch:
                continue
            why = budget_guard(stage, batch, recs, [], hours) + worst_guard(stage, [batch], recs, hours)
            if why:
                print("NOT LAUNCHED batch %d (%d runs): %s" % (k, len(batch), "; ".join(why)))
                print("stopping here: %d of %d batches launched" % (launched, len(todo_batches)))
                break
            room_usd, room_h = R.room(recs, group, hours)
            rids = [J.run_id(*r, stage) for r in batch]
            for rid in rids:
                job = baked[rid][0]
                for name in ("job.py", "job.py.lock"):
                    rc, _, err = s3("cp", str(job.parent / name), prefix(stage, rid) + "/" + name)
                    if rc != 0:
                        raise SystemExit("upload failed for %s/%s: %s" % (rid, name, err.strip()[-300:]))
            ud = tmp / ("batch%d.sh" % k)
            with open(ud, "w", encoding="ascii", newline="\n") as f:
                f.write(render(stage, rids))
            seed = token_seed(baked[rids[0]][1]["git_commit"], stage, start, k, rids)
            # on disk before RunInstances: a kill that runs no Python code still leaves the note
            lock_append(inflight_note(stage, k, rids, seed, regions))
            inflight = {"k": k, "rids": rids}
            inst, region, ami, itype, misses = launch_batch(stage, k, ud, tmp, len(batch), room_usd, room_h,
                                                            regions, market, token_seed=seed)
            if inst is None:
                lock_write(head)                 # every region and subnet answered a capacity code: nothing started
                inflight = None
                print("NOT LAUNCHED batch %d (%d runs): %s" % (k, len(batch), ", ".join(misses)))
                print("stopping here: %d of %d batches launched" % (launched, len(todo_batches)))
                break
            now = _utc()
            new = [launch_record(stage, run, baked[rid][1], inst, region, ami, itype, market, now)
                   for run, rid in zip(batch, rids)]
            _write_json_synced(LAUNCHES, load_launches() + new)
            lock_write(head)                     # the batch's records are on disk: nothing is in flight
            inflight = None
            launched += 1
            print("LAUNCHED batch %d on %s %s %s %s (%s): %s" % (k, inst["InstanceId"], region,
                                                               inst.get("Placement", {}).get("AvailabilityZone", "?"),
                                                               itype, market, ", ".join(rids)))
            if misses:
                print("    capacity misses before it: %s" % ", ".join(misses))
    except BaseException as e:
        if inflight is not None:
            hold_inflight(stage, inflight, head, e)
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("launch records: %s" % LAUNCHES.relative_to(ROOT).as_posix())
    return 0


def _write_json_synced(path, obj):
    """_write_json's bytes, flushed and os.fsync'd before os.replace puts them in place (contract 4.7: the batch's
    records are on disk before the lock goes back to its pid line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def inflight_note(stage, k, rids, seed, regions):
    """The IN FLIGHT note submit() appends to launch.lock before launch_batch() (contract 4.7): the batch's index and
    run ids, the token seed, every token the batch may use (one per region and subnet, in launch_batch()'s order),
    per region the read-only describe-instances line that finds the instance by token, then the steps that clear
    it. Redacted (must-rule 7) and ASCII."""
    toks = batch_tokens(seed, regions)
    name, launches = LOCK.relative_to(ROOT).as_posix(), LAUNCHES.relative_to(ROOT).as_posix()
    lines = ["IN FLIGHT %s: a --submit of stage %s wrote this before it called RunInstances for batch %d. It puts the "
             "lock back to its pid line once that batch's launch records are written, so if no launcher is running, "
             "it stopped in between." % (_utc(), stage, k),
             "  batch: %d" % k,
             "  run id(s): %s" % ", ".join(rids),
             "  ClientToken seed: %s" % seed,
             "  ClientToken(s) the batch may use, one per region and subnet, in launch order:"]
    lines += ["    %s %s %s %s" % t for t in toks]
    lines += ["  Find the instance by token (read-only), one command per region:"]
    for region in regions:
        vals = ",".join(t for r, _az, _s, t in toks if r == region)
        lines.append("    aws ec2 describe-instances --region %s --filters Name=client-token,Values=%s --output json "
                     "--profile %s" % (region, vals, caller_profile()))
    lines += ["  Steps that clear this note, in order:",
              "  1. If %s already holds a launch record for every run id above, the launcher stopped after writing "
              "them: delete %s." % (launches, name),
              "  2. Otherwise run the describe-instances lines above. If one lists an instance, add the batch's launch "
              "records to %s: one per run id above, on that instance (instance_id, region and instance_type "
              "g6e.xlarge from its answer, ami from REGIONS, the other fields from a dry run's bake at the same "
              "commit), then delete %s." % (launches, name),
              "  3. If no region lists one, no instance started: delete %s." % name,
              "  Until then every --submit refuses (acquire_lock()), and aws_guards() refuses an instance tagged "
              "Project=%s that has no launch record." % PROJECT_TAG]
    return redact("\n".join(lines) + "\n").encode("ascii", "replace").decode("ascii")


def hold_inflight(stage, inflight, head, err):
    """submit()'s handler for an exception or Ctrl+C after the IN FLIGHT note was written: when the batch's records
    are already on disk the lock goes back to its pid line; otherwise why is appended (redacted) and the note stays,
    so main() keeps the lock."""
    try:
        have = launched_ids(load_launches())
    except (Exception, SystemExit):
        have = set()
    if all(r in have for r in inflight["rids"]):
        try:
            lock_write(head)
        except (OSError, ValueError):
            pass
        return
    why = "%s%s" % (type(err).__name__, ": %s" % err if str(err) else "")
    note = redact("IN FLIGHT %s: the --submit of stage %s stopped after the note above was written for batch %d, "
                  "before its launch records were written.\n  why: %s\n  Follow the steps of the note above.\n"
                  % (_utc(), stage, inflight["k"], why.replace("\n", " ")[:600])).encode("ascii", "replace")
    try:
        lock_append(note.decode("ascii"))
    except (OSError, ValueError) as e:
        print("could not append why to %s (%s); the lock and its note stay all the same"
              % (LOCK.relative_to(ROOT).as_posix(), e))
    print("\n" + note.decode("ascii") + "%s kept, with its IN FLIGHT note." % LOCK.relative_to(ROOT).as_posix())


def lock_head():
    """The pid line acquire_lock() wrote, with its LF, or None when there is no lock or its first line isn't one."""
    try:
        first = LOCK.read_text(encoding="ascii", errors="replace").splitlines()[:1]
    except OSError:
        return None
    return first[0] + "\n" if first and first[0].startswith("pid ") else None


def lock_is_bare():
    """True when launch.lock holds no more than its pid line (or is empty): nothing is in flight. A lock that can't
    be read isn't bare."""
    try:
        text = LOCK.read_text(encoding="ascii", errors="replace")
    except OSError:
        return False
    lines = text.splitlines()
    return not text.strip() or (len(lines) == 1 and lines[0].startswith("pid "))


def lock_write(text):
    """Set launch.lock's content to text and flush it to disk (os.fsync). ASCII."""
    with open(LOCK, "w", encoding="ascii", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def lock_append(text):
    """Append text to launch.lock and flush it to disk (os.fsync). ASCII."""
    with open(LOCK, "a", encoding="ascii", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def acquire_lock():
    """runs/e1b/launch.lock, created exclusively: one --submit at a time. -> True, or SystemExit when it exists, with
    what it holds (an IN FLIGHT note included)."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            held = LOCK.read_text(encoding="ascii", errors="replace").rstrip("\n")
        except OSError:
            held = "unreadable"
        raise SystemExit("REFUSE: %s exists: another launch_repl_aws.py --submit is running, or one stopped. It "
                         "holds:\n%s\nIf it has an IN FLIGHT note, follow its steps before you delete it, even if no "
                         "launcher is running (contract 4.7). If it holds only its pid line and no launcher is "
                         "running, delete the file and run this again."
                         % (LOCK.relative_to(ROOT).as_posix(), held or "(nothing: the file is empty)"))
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))
    return True


def release_lock():
    """Delete launch.lock only when it holds no more than its pid line (contract 4.7); otherwise keep it and say so."""
    if not LOCK.exists():
        return
    if not lock_is_bare():
        print("%s kept: it holds an IN FLIGHT note. Follow its steps before you delete it (contract 4.7)."
              % LOCK.relative_to(ROOT).as_posix())
        return
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass


# ------------------------------------------------------------------------------------------
# status, collect, audit trail
_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")     # StateTransitionReason's time


def _parse_utc(s):
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def instance_info(recs):
    """instance id -> {"state", "launch", "end"}, one describe call per instance (a vanished instance fails a
    multi-id call). state is 'gone' when AWS no longer knows the instance and 'unknown' when the call fails
    otherwise; launch is LaunchTime; end is the time in StateTransitionReason ("User initiated (... GMT)") once the
    instance is terminated or stopped, else None."""
    out = {}
    for iid, region in sorted({(r["instance_id"], r.get("region", BUCKET_REGION)) for r in recs}):
        info = {"state": "unknown", "launch": None, "end": None}
        try:
            d = aws(region, "ec2", "describe-instances", "--instance-ids", iid)
            if d is not None and d.get("Reservations") == []:      # AWS has purged it: rc 0, no reservations, no NotFound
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


def instance_states(recs):
    """instance id -> state (see instance_info)."""
    return {k: v["state"] for k, v in instance_info(recs).items()}


def measure_hours(recs, info, prev, now=None):
    """{instance_id: {"hours", "final"}} for the instances of recs, from instance_info's answer. Running (or
    pending, stopping, shutting down): launch to now, not final. Terminated or stopped with its time: launch to that
    time, final. Down with no time AWS gives (gone, or no time in StateTransitionReason): the larger of the last
    measurement and launch to now capped at the backstop (runs x per-run timeout + pad, plus boot slack), final; the
    backstop bounds how long the instance could have run. A final measurement is never changed, and an instance whose
    state is unknown keeps its last measurement. No outcome value is read."""
    now = now or datetime.now(timezone.utc)
    runs = {}
    for r in recs:
        if r.get("instance_id"):
            runs.setdefault(r["instance_id"], []).append(r)
    out = {}
    for iid, rs in runs.items():
        old = prev.get(iid) if isinstance(prev.get(iid), dict) else None
        x = info.get(iid)
        if old and old.get("final"):
            out[iid] = old
            continue
        if x is None or x["state"] == "unknown":
            if old:
                out[iid] = old
            continue
        launch = x["launch"] or min((t for t in (_parse_utc(r.get("submitted_utc")) for r in rs) if t), default=None)
        if launch is None:
            continue
        if x["end"] is not None:
            h, final = (x["end"] - launch).total_seconds() / 3600.0, True
        elif x["state"] in ENDED:
            cap = (backstop_min(len(rs)) + BOOT_SLACK_MIN) / 60.0
            h = max(min((now - launch).total_seconds() / 3600.0, cap), float((old or {}).get("hours") or 0.0))
            final = True
        else:
            h, final = (now - launch).total_seconds() / 3600.0, False
        out[iid] = {"hours": round(max(h, 0.0), 4), "final": final}
    return out


def record_hours(recs, info=None):
    """Measure the instances of recs (describe-instances unless info is given, before any lock) and merge them into
    runs/e1b/instance_hours.json with e1b_registry.update_instance_hours, the one writer both launchers use: under an
    exclusive lock file the file is read again, measure_hours runs on that latest content, and the merge keeps every
    other entry and every final one, then an atomic replace. So a --status, --collect, autorun poll or J3 launcher
    writing at the same moment loses nothing. -> the whole {instance_id: {"hours", "final"}} as written."""
    if not recs:
        return R.load_instance_hours(INSTANCE_HOURS)
    info = instance_info(recs) if info is None else info
    return R.update_instance_hours(lambda prev: measure_hours(recs, info, prev), INSTANCE_HOURS)


def read_status(rec):
    """The run's status.json from S3 -> {run_id, step, rc, ts}, None when absent, or "malformed". Only these four
    fields are kept; no other file is read."""
    rc, out, _ = s3("cp", rec["s3"] + "/status.json", "-")
    if rc != 0 or not out.strip():
        return None
    try:
        d = json.loads(out)
    except ValueError:
        return "malformed"
    if not isinstance(d, dict) or d.get("run_id") != rec["run_id"]:
        return "malformed"
    st = {k: d.get(k) for k in ("run_id", "step", "rc", "ts")}
    if not (st["step"] is None or type(st["step"]) is int) or not (st["rc"] is None or type(st["rc"]) in (int, str)):
        return "malformed"
    return st


def status_rows(stage):
    """One row per launched run of the stage: run_id, instance_id, region, state, step, rc, ts, final, lost, and the
    instance's measured hours. Also records the stage's instance hours in runs/e1b/instance_hours.json."""
    recs = stage_records(stage)
    info = instance_info(recs)           # first: a down instance has uploaded everything it ever will
    hours = record_hours(recs, info)
    rows = []
    for r in recs:
        st = read_status(r)
        st = st if isinstance(st, dict) else {"step": None, "rc": None, "ts": None, "malformed": st == "malformed"}
        state = info.get(r["instance_id"], {}).get("state", "unknown")
        final = st["rc"] is not None
        rows.append({"run_id": r["run_id"], "instance_id": r["instance_id"], "region": r.get("region"),
                     "state": state, "step": st["step"], "rc": st["rc"], "ts": st["ts"], "final": final,
                     "lost": (not final) and state in DOWN, "malformed": bool(st.get("malformed")),
                     "hours": hours.get(r["instance_id"])})
    return rows


def summary(rows):
    ok = sum(1 for r in rows if r["final"] and r["rc"] == 0)
    failed = sum(1 for r in rows if r["final"] and r["rc"] != 0)
    lost = sum(1 for r in rows if r["lost"])
    return ("%d launched: finished rc=0 %d, finished rc!=0 %d, lost (instance down, no rc) %d, still running or "
            "queued %d" % (len(rows), ok, failed, lost, len(rows) - ok - failed - lost))


def print_status(stage):
    rows = status_rows(stage)
    if not rows:
        print("no launched run in stage %s (%s)" % (stage, LAUNCHES.relative_to(ROOT).as_posix()))
        return 0
    print("%-36s %-20s %-13s %-9s %-12s %s" % ("run", "instance", "state", "step", "rc", "ts"))
    for r in rows:
        step = "-" if r["step"] is None else "%d/%s" % (r["step"] + 1, J_STEPS)
        rc = "LOST" if r["lost"] else ("-" if r["rc"] is None else str(r["rc"]))
        bad = "  (status.json malformed)" if r["malformed"] else ""
        print("%-36s %-20s %-13s %-9s %-12s %s%s" % (r["run_id"], r["instance_id"], r["state"], step, rc,
                                                     r["ts"] or "-", bad))
    print(summary(rows))
    seen = {}
    for r in rows:
        seen.setdefault(r["instance_id"], r)
    for iid, r in sorted(seen.items()):
        h = r["hours"] or {}
        print("instance %-20s %-13s %s" % (iid, r["state"], "%.2f h %s" % (h["hours"], "(final)" if h.get("final")
                                                                         else "so far") if h else "hours unknown"))
    print("instance hours: %s" % INSTANCE_HOURS.relative_to(ROOT).as_posix())
    return 0


def _download(uri, dest):
    rc, _, _ = s3("cp", uri, str(dest))
    return rc == 0 and Path(dest).is_file()


def collect(stage):
    """Refuses until every launched run of the stage is final or lost (contract 3.4); then, per run, lists its S3
    prefix, downloads the listed files of E1b's set plus probe_pa.npz, and copies nothing of a run whose listed file
    failed to download (contract 3.5). Writes runs/e1b_repl/<stage>/ (<run_id>.json, logs/, status/ with
    "s3_probe_pa" added, riders/) and MANIFEST.sha256 over the result files, job logs, final status copies and npz
    files. Prints names and ok/missing only."""
    rows = status_rows(stage)
    if not rows:
        raise SystemExit("REFUSE: no launched run in stage %s" % stage)
    waiting = [r for r in rows if not (r["final"] or r["lost"])]
    if waiting:
        raise SystemExit("REFUSE: %d of %d launched runs of %s have no final rc yet (%s); no result or log is read "
                         "before every run has one (contract 3.5)"
                         % (len(waiting), len(rows), stage, ", ".join(r["run_id"] for r in waiting[:6])
                            + (", ..." if len(waiting) > 6 else "")))
    sdir = result_dir(stage)
    for d in (sdir, sdir / "logs", sdir / "status", sdir / "riders"):
        d.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="e1brep_collect_"))
    conflicts, collected, failed = [], [], []
    try:
        for r in rows:
            rid, uri = r["run_id"], prefix(stage, r["run_id"])
            rc, out, _ = s3("ls", uri + "/")
            listed = {ln.split()[-1] for ln in out.splitlines() if ln.strip()} if rc == 0 else set()
            plan_ = (("result.json", sdir / (rid + ".json"), True), ("job.log", sdir / "logs" / (rid + ".log"), True),
                     ("boot.log", sdir / "logs" / (rid + ".boot.log"), False),
                     ("status.json", sdir / "status" / (rid + ".json"), r["final"]),
                     ("probe_pa.npz", sdir / "riders" / (rid + ".probe_pa.npz"), True))
            got, local = {}, {}
            for name, dest, _in_manifest in plan_:
                if name not in listed:
                    got[name] = False
                    continue
                t = tmp / ("%s.%s" % (rid, name))
                got[name] = _download(uri + "/" + name, t) or "DOWNLOAD FAILED"
                local[name] = t
            why = "LOST: instance %s, no final rc" % r["state"] if r["lost"] else "rc=%s" % r["rc"]
            shown = "  ".join("%s %s" % (n, {True: "ok", False: "missing"}.get(v, v)) for n, v in got.items())
            if any(v == "DOWNLOAD FAILED" for v in got.values()):
                failed.append(rid)                     # copy nothing of this run
                print("%-46s %-28s %s  -> nothing copied" % (rid, why, shown))
                continue
            for name, dest, _in_manifest in plan_:
                if got[name] is True and name in ("result.json", "probe_pa.npz") and dest.exists() \
                        and dest.read_bytes() != local[name].read_bytes():
                    conflicts.append("%s %s" % (rid, name))   # a collected file never changes silently
                    got[name] = "CONFLICT"
            if any(v == "CONFLICT" for v in got.values()):
                print("%-46s %-28s %s  -> nothing copied" % (rid, why, shown))
                continue
            for name, dest, in_manifest in plan_:
                if got[name] is not True:
                    continue
                if name == "status.json":
                    try:
                        st = json.loads(local[name].read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        st = None
                    if isinstance(st, dict):
                        st["s3_probe_pa"] = "present" if got["probe_pa.npz"] is True else "absent"
                        _write_json(dest, st)
                    else:
                        shutil.copyfile(local[name], dest)
                else:
                    shutil.copyfile(local[name], dest)
                if in_manifest:
                    collected.append(dest)
            print("%-46s %-28s %s" % (rid, why, shown))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if conflicts:
        raise SystemExit("REFUSE: collected file(s) differ from S3, left unchanged, no manifest written: %s"
                         % ", ".join(conflicts))
    write_manifest(sdir / "MANIFEST.sha256", collected)
    print("%d file(s) in the manifest %s%s" % (len(collected), (sdir / "MANIFEST.sha256").relative_to(ROOT).as_posix(),
                                              "; download failed, nothing copied: %s" % ", ".join(failed)
                                              if failed else ""))
    print(summary(rows))
    return 1 if failed else 0


def write_manifest(path, files):
    """`<sha256>  <name>` per file, the name relative to the stage folder (contract 3.5), sorted, LF. A line already
    present must still hold (a collected file never changes); new files add lines."""
    lines = {}
    if path.exists():
        for ln in path.read_text(encoding="ascii").splitlines():
            if ln.strip():
                h, name = ln.split("  ", 1)
                lines[name] = h
    for f in files:
        name = Path(f).relative_to(path.parent).as_posix()
        h = hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if lines.get(name, h) != h:
            raise SystemExit("REFUSE: %s changed since %s recorded it" % (name, path.name))
        lines[name] = h
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines)))


def audit_trail(stage):
    """CloudTrail management events of every recorded instance of the stage (lookup-events by resource name, in the
    instance's region; CloudTrail keeps 90 days). Read-only. The raw events (caller identity ARN, user name, access
    key id, source IP) go only to the gitignored paper/freeze/e1b_<stage>/cloudtrail.json, and the run refuses
    unless git ignores that path. A redacted copy, each event cut to EventId, EventName, EventTime, EventSource and
    Resources, goes to runs/e1b/audit/<stage>_cloudtrail.json, never to a result folder (runs/e1b/main or pilot).
    The earliest RunInstances time (section 13's "First launch time") is printed and kept in the redacted copy."""
    recs = stage_records(stage)
    if not recs:
        raise SystemExit("no launched run in stage %s" % stage)
    raw_rel, red_rel = AUDIT_RAW % stage, AUDIT_REDACTED % stage
    rc, _ = _git("check-ignore", "-q", raw_rel)          # a tracked file is not ignored: refused too
    if rc != 0:
        raise SystemExit("REFUSE: %s is not ignored by git; the raw CloudTrail events hold the caller's identity and "
                         "IP address and must stay out of the public repo (add paper/ to .gitignore)" % raw_rel)
    exported = _utc()
    raw = {"exported_utc": exported, "stage": stage, "instances": {}}
    red = {"exported_utc": exported, "stage": stage, "fields": list(AUDIT_KEYS), "earliest_run_instances": None,
           "instances": {}}
    first = None
    for iid, region in sorted({(r["instance_id"], r.get("region", BUCKET_REGION)) for r in recs}):
        d = aws(region, "cloudtrail", "lookup-events", "--lookup-attributes",
                "AttributeKey=ResourceName,AttributeValue=" + iid)
        ev = (d or {}).get("Events", [])
        runs = sorted(r["run_id"] for r in recs if r["instance_id"] == iid)
        raw["instances"][iid] = {"region": region, "runs": runs, "events": ev}
        red["instances"][iid] = {"region": region, "runs": runs,
                                 "events": [{k: e[k] for k in AUDIT_KEYS if k in e} for e in ev]}
        for e in ev:
            t = _parse_utc(e.get("EventTime")) if e.get("EventName") == "RunInstances" else None
            if t is not None and (first is None or t < first[0]):
                first = (t, str(e["EventTime"]))
        print("%-20s %-9s %d event(s)" % (iid, region, len(ev)))
    red["earliest_run_instances"] = first[1] if first else None
    _write_json(ROOT / raw_rel, raw)
    _write_json(ROOT / red_rel, red)
    print("wrote %s (raw, gitignored, local only) and %s (redacted: %s)" % (raw_rel, red_rel, ", ".join(AUDIT_KEYS)))
    print("earliest RunInstances event: %s" % (first[1] if first else "none found"))
    return 0


# ------------------------------------------------------------------------------------------
def _integer(opts, name, default, lo):
    try:
        v = int(opts.get(name, default))
    except ValueError:
        v = lo - 1
    if v < lo:
        raise SystemExit("%s must be an integer >= %d" % (name, lo))
    return v


KNOWN = {"--submit", "--commit", "--status", "--collect", "--audit-trail", "--spot", "--region", "--runs-per-instance",
         "--max-runs", "--show-userdata", "--plan", "--dry-run", "--allow-root"}
VALUED = ("--commit", "--region", "--runs-per-instance", "--max-runs")
FLAGS = ("--submit", "--status", "--collect", "--audit-trail", "--spot", "--show-userdata", "--plan", "--dry-run",
         "--allow-root")


def parse_args(argv):
    """-> (stage, opts), or SystemExit on a usage error."""
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv if a.startswith("--")}
    pos = [a for a in argv if not a.startswith("--")]
    if len(pos) != 1 or pos[0] not in STAGES or set(opts) - KNOWN:
        raise SystemExit("usage: python experiments/e1b_replication/launch_repl_aws.py {%s} [options]; unknown: %s"
                         % ("|".join(STAGES), ", ".join(sorted(set(opts) - KNOWN)) or pos[1:] or "-"))
    bad = [o for o in opts if (o in VALUED) != isinstance(opts[o], str) or (o in FLAGS and opts[o] is not True)]
    if bad:
        raise SystemExit("option(s) %s: give %s as --name=value and the others without a value"
                         % (", ".join(bad), ", ".join(VALUED)))
    modes = [o for o in ("--plan", "--dry-run", "--submit", "--status", "--collect", "--audit-trail") if o in opts]
    if len(modes) > 1:
        raise SystemExit("give one of --plan, --dry-run, --submit, --status, --collect, --audit-trail; got %s"
                         % ", ".join(modes))
    if pos[0].startswith("smoke") and "--runs-per-instance" in opts and opts["--runs-per-instance"] != "1":
        raise SystemExit("a smoke leg runs alone on its instance (contract 3.1)")
    if "--submit" in opts and "--runs-per-instance" in opts \
            and opts["--runs-per-instance"] != str(RUNS_PER_INSTANCE[pos[0]]):
        raise SystemExit("REFUSE: --submit takes --runs-per-instance=%d for %s only, since the worst-case line counts "
                         "each instance's backstop (contract 4.6); --plan and the dry run take other values"
                         % (RUNS_PER_INSTANCE[pos[0]], pos[0]))
    if "--submit" in opts and "--spot" in opts:
        raise SystemExit("REFUSE: --submit launches on-demand instances only (PRESPEC.md section 3); --plan and the dry "
                         "run take --spot")
    if pos[0] == "main" and "--submit" in opts and "--max-runs" in opts \
            and _integer(opts, "--max-runs", 0, 1) % (len(J.ARMS) * len(J.TASKS)):
        raise SystemExit("REFUSE: main --submit takes --max-runs in whole seeds (a multiple of %d), so both runs of a "
                         "pair share an instance (PRESPEC.md section 3)" % (len(J.ARMS) * len(J.TASKS)))
    return pos[0], opts


def main(argv):
    """The command line, with every message redacted (must-rule 7): a refusal or an error prints its text through
    redact(), never a traceback that could hold an ARN."""
    try:
        return _main(argv)
    except SystemExit as e:
        if isinstance(e.code, str):
            raise SystemExit(redact(e.code)) from None
        raise
    except Exception as e:           # an AWS error's text can hold an ARN: print it redacted, with no traceback
        raise SystemExit(redact("ERROR: %s: %s" % (type(e).__name__, e))) from None


def _main(argv):
    stage, opts = parse_args(argv)
    _CALLER["checked"], _CALLER["allow_root"], _CALLER["root_refusal"] = None, False, None
    if "--allow-root" in opts:
        why = root_consent_problem()
        if why and any(o in opts for o in ("--submit", "--status", "--collect", "--audit-trail")):
            raise SystemExit("REFUSE: --allow-root: " + why)
        _CALLER["allow_root"], _CALLER["root_refusal"] = why is None, why
    if "--status" in opts:
        return print_status(stage)
    if "--collect" in opts:
        return collect(stage)
    if "--audit-trail" in opts:
        return audit_trail(stage)
    if "--plan" in opts:
        return plan_only(stage, opts)
    if "--submit" not in opts:
        return launch(stage, opts)
    acquire_lock()                       # before launches.json is read: the whole submit is one at a time
    try:
        return launch(stage, opts)
    finally:
        release_lock()


def _queue(stage, opts):
    """(rows, todo, batches, k, recs) for the stage, as E1b's launch() builds them."""
    k = _integer(opts, "--runs-per-instance", RUNS_PER_INSTANCE[stage], 1)
    recs = load_launches()
    done = launched_ids(recs)
    rows = plan(stage)
    todo = [r for r in rows if J.run_id(*r, stage) not in done]
    for r in rows:
        if J.run_id(*r, stage) in done:
            print("skip (already launched): %s" % J.run_id(*r, stage))
    if "--max-runs" in opts:
        todo = todo[:_integer(opts, "--max-runs", 0, 1)]
    return rows, todo, batches(todo, k), k, recs


def plan_only(stage, opts):
    """--plan (contract 4.4): run ids, instances, seeds, timers, components and the budget arithmetic. No AWS call,
    no bake, no git."""
    rows, todo, todo_batches, k, recs = _queue(stage, opts)
    comps = J.RIDER_STAGES[stage]
    seeds = sorted({s for _a, _t, s in rows})
    print("E1b replication %s (PLAN, no AWS call, no bake): %d registered run(s), %d to launch in %d instance(s) of "
          "up to %d; seeds %s; riders: %s; types %s" % (
              stage, len(rows), len(todo), len(todo_batches), k,
              ("%d-%d" % (seeds[0], seeds[-1])) if seeds else "none", ",".join(comps) or "none",
              TYPES[0][0]))                  # version 2 (contract 4.6): g6e.xlarge only, for every stage
    print("\n%-5s %s" % ("batch", "run"))
    for b, batch in enumerate(todo_batches):
        for arm, task, seed in batch:
            print("%-5d %s" % (b, J.run_id(arm, task, seed, stage)))
    print("\nper instance: per-run timeout %d min, watchdog %d min without a status.json update, backstop shutdown at "
          "runs x %d + %d min, %d min boot slack, terminate on shutdown" % (
              PER_RUN_MIN, STALL_MIN, PER_RUN_MIN, BACKSTOP_PAD_MIN, BOOT_SLACK_MIN))
    note, hours = [], R.load_instance_hours(INSTANCE_HOURS)
    fail = budget_guard(stage, todo, recs, note, hours)
    fail += worst_guard(stage, todo_batches, recs, hours, note)           # version 2 (contract 4.6)
    why = packing_problem(stage, k)
    if why:
        fail.append(why)
    for n in note:
        print("  budget: %s" % n)
    for f in fail:
        print("  --submit would REFUSE: %s" % f)
    print("\nPLAN: nothing baked, uploaded or launched; no AWS call; no launch record written.")
    return 0


def launch(stage, opts):
    """The dry run (plan, bake in a temp folder, every guard, the read-only AWS checks), or with --submit the launch
    (main() holds runs/e1b_repl/launch.lock around it)."""
    submitting = "--submit" in opts
    commit = opts.get("--commit")
    regions = [opts["--region"]] if "--region" in opts else list(REGION_ORDER)
    if any(r not in REGIONS for r in regions):
        raise SystemExit("--region must be one of %s" % ", ".join(REGIONS))
    market = "spot" if "--spot" in opts else "ondemand"
    rows, todo, todo_batches, k, recs = _queue(stage, opts)
    print("E1b replication %s: %d registered run(s), %d to launch in %d instance(s) of up to %d, %s, regions %s; "
          "riders: %s" % (stage, len(rows), len(todo), len(todo_batches), k, market, ", ".join(regions),
                          ",".join(J.RIDER_STAGES[stage]) or "none"))
    if not todo:
        print("NOTHING TO LAUNCH")
        return 0

    fail, note = guards(stage, commit, todo, recs, submitting)
    sha = resolve(commit or "HEAD")
    with tempfile.TemporaryDirectory(prefix="e1brep_bake_") as td:
        baked = {}
        if sha:
            for arm, task, seed in todo:
                rid = J.run_id(arm, task, seed, stage)
                try:
                    job, prov = J.bake(arm, task, seed, stage, sha, td, J.RIDER_STAGES[stage])
                except Exception as e:       # ImportError of rider_bundle included: refused, never skipped
                    fail.append("bake %s: %s: %s" % (rid, type(e).__name__, e))
                    break
                js = hashlib.sha256(Path(job).read_bytes()).hexdigest()     # the bytes that are uploaded
                if prov.get("job_sha256", js) != js:
                    fail.append("bake %s: its job_sha256 %s is not the SHA-256 of the job.py it wrote (%s)"
                                % (rid, prov.get("job_sha256"), js))
                    break
                baked[rid] = (Path(job), dict(prov, job_sha256=js))
        print("\n%-5s %-46s %s" % ("batch", "run", "s3 prefix"))
        for b, batch in enumerate(todo_batches):
            for arm, task, seed in batch:
                rid = J.run_id(arm, task, seed, stage)
                print("%-5d %-46s %s" % (b, rid, prefix(stage, rid)))
        bundle = None
        if baked:
            p = next(iter(baked.values()))[1]
            bundle = p["rider_bundle_sha256"]
            print("\nbaked %d job(s) from %s: package %s, template %s, lock %s, gate %s; riders %s, bundle %s; job.py "
                  "%s (%s)" % (len(baked), p["git_commit"][:12], p["package_sha256"][:16], p["template_sha256"][:16],
                              p["lock_sha256"][:16], p["gate_sha256"][:16], ",".join(p["rider_components"]) or "none",
                              (bundle or "none")[:16], p["job_sha256"][:16], p["run_id"]))
        print("\nper instance: per-run timeout %d min, watchdog %d min without a status.json update, backstop "
              "shutdown at runs x %d + %d min, terminate on shutdown, %d GB gp3" % (
                  PER_RUN_MIN, STALL_MIN, PER_RUN_MIN, BACKSTOP_PAD_MIN, VOLUME_GB))
        # version 2 (contract 4.6): g6e.xlarge only, and worst_guard()'s figures replace E1b's worst-case print
        hours0, wnote = R.load_instance_hours(INSTANCE_HOURS), []
        fail += worst_guard(stage, todo_batches, recs, hours0, wnote)
        why = packing_problem(stage, k)
        if why:
            fail.append(why)
        print("estimate (planning, %.3f h per run): USD %.2f at %s (the only type, contract 4.6); %s"
              % (PLAN_H, sum(len(b) for b in todo_batches) * PLAN_H * TYPES[0][1], TYPES[0][0], wnote[0]))
        for n in note:
            print("  note: %s" % n)
        if "--show-userdata" in opts:
            print("----- user data, batch 0 -----\n%s-----" % render(stage, [J.run_id(*r, stage)
                                                                         for r in todo_batches[0]]))
        if _CALLER.get("root_refusal"):
            fail.append("--allow-root: " + _CALLER["root_refusal"])
        fail += submit_rules(stage, bundle if baked else "unknown (no job baked)", commit=sha)
        if not submitting:
            try:                         # the read-only AWS checks; the caller check comes first
                fail += aws_guards(stage, todo)
            except SystemExit as e:
                fail.append("read-only AWS checks not run: %s" % e)
            for f in fail:
                print("  --submit would REFUSE: %s" % f)
            print("\nDRY RUN: nothing uploaded or launched, no launch record written. --submit (with --commit) spends.")
            return 0
        hours = None
        if not fail:
            fail = aws_guards(stage, todo)
        if not fail:                     # measure the group's instances now (read-only), then the ceiling again
            group = BUDGET_GROUP[stage]
            hours = record_hours([r for r in recs if r.get("instance_id")
                                  and BUDGET_GROUP.get(r.get("stage")) == group])
            measured = []
            fail = budget_guard(stage, todo, recs, measured, hours)
            fail += worst_guard(stage, todo_batches, recs, hours, measured)        # version 2 (contract 4.6)
            for n in measured:
                print("  measured before launch: %s" % n)
        if fail:
            raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
        return submit(stage, todo_batches, baked, regions, market, hours)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
