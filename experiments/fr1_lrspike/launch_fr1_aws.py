import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """FR-1 on AWS EC2: queued LR-spike runs back to back on self-terminating g6e.xlarge (1x L40S). ASCII only.

WHAT
  A copy of scripts/launch_e1b_aws.py (pinned, never edited) pointed at FR-1: jobs come from
  experiments/fr1_lrspike/fr1_job.py's bake(), runs go under s3://fr-deploy-325527186655/e1/fr1/<stage>/<run_id>/
  (inside e1/, the only prefix the instance role fr-e1-runner may read and write, and the prefix the drafted
  fr-launcher policy allows), and local state goes to runs/fr1/, never runs/e1b/. The instance user data, the hard
  stops, the status, collect and audit-trail commands are E1b's, with FR-1's paths. What differs from E1b's
  launcher:
    * stages screen, pilot, main. Their runs are not in code: each stage's list of (arm, task, seed, spike_mult,
      spike_start, spike_len) is read from experiments/fr1_lrspike/plan.json AT --commit, so what ran is what the
      commit says ran. The gate file that plan.json names must be committed at --commit too.
    * g6e.xlarge only (the drafted fr-launcher policy allows xlarge and 2xlarge; E1b's fallback also tried 4xlarge).
    * the caller: every AWS call passes --profile, AWS_PROFILE or by default fr-launcher. Before its first AWS call a
      command refuses when AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY or AWS_SESSION_TOKEN is set (keys in the
      environment would not be the profile's), then runs `aws sts get-caller-identity` and refuses when the ARN is
      the account root user (it ends in ":root") or the account is not the bucket's. The root refusal lifts only
      with --allow-root AND, in experiments/fr1_lrspike/approvals.json at HEAD, the author's dated, quoted yes to a
      launch as the root user under "caller_root" (added 2026-12-11: the author left step 43, the fr-launcher user,
      undone, decisions_log.md 12-11). The account check stays either way.
    * a stage launches once for screen and pilot: a second --submit of either is refused once any of its runs has a
      launch record. Every run, in every stage, launches at most once (E1b's rule: a run with a launch record or a
      status.json under the stage's prefix is never launched again). There is no rerun and no replacement stage.
    * spend: the stage's ceiling is plan.json's, and experiments/fr1_lrspike/approvals.json at HEAD must hold the
      author's yes for the stage, a YYYY-MM-DD date and quoted words, with the same USD amount; and a stamp decision
      for the gate file (an OpenTimestamps receipt of its committed bytes, or a dated, quoted decline). Committed
      spend per stage is E1b's rule: per instance, the larger of runs x PLAN_H and its measured hours, at list price.
    * a free RunInstances --dry-run before the first paid launch proves the caller's policy allows the launch.
    * a capacity miss (CAPACITY_CODES in every region and subnet) leaves that batch unlaunched and the next batches
      are still tried, in plan order (E1b stopped at the first miss; added 2026-12-11, because a screen launches
      once and a batch skipped here can never be launched later). A ceiling refusal or any other error still stops.
    * each RunInstances attempt carries a ClientToken, the first 64 hex digits of the SHA-256 of the commit, stage,
      the batch's run ids, region and subnet, so a repeated identical request (a CLI error after AWS accepted it,
      then the same --submit again) returns the instance already started instead of a second one.
    * where each final instance-hours value came from is kept in runs/fr1/instance_hours_source.json: "end" (a
      parsed end time, exact) or "bound" (the instance was already gone when first seen ended, so E1b's rule took
      min(now - launch, backstop + boot slack); the last running measurement is kept as a lower bound). E1b's
      measure_hours is unchanged. --status prints how many instances are final from each source. Run
      `--status` every 15 minutes or less from launch until every instance is final from "end": AWS stops listing
      a terminated instance about an hour after it ends, and gate (d) of GATES.md reads these hours.
    * screen_gate.py, sealed_step.py, experiments/e1b_offline_gate.py, PRESPEC.md and PRESPEC.sha256 must be
      committed at --commit and unchanged in the working tree, like every executed file.
    * the job's import closure, the lock and the gate must be byte-identical at --commit and at E1b's main commit
      6b73e22, the PEP 723 header must be E1b's, and fr1_job.strip_fr1 of the template at --commit must give E1b's
      template at that commit exactly (the same check as tests/test_fr1_job.py, done again at launch).

    python experiments/fr1_lrspike/launch_fr1_aws.py screen                          # dry run at HEAD; no AWS call
    python experiments/fr1_lrspike/launch_fr1_aws.py screen --plan=<file>            # dry run of a draft plan file
    python experiments/fr1_lrspike/launch_fr1_aws.py screen --commit=<sha>           # dry run at the gate commit
    AWS_PROFILE=fr-launcher python experiments/fr1_lrspike/launch_fr1_aws.py screen --commit=<sha> --submit  # SPEND
    AWS_PROFILE=default python experiments/fr1_lrspike/launch_fr1_aws.py screen --commit=<sha> --submit --allow-root
    python experiments/fr1_lrspike/launch_fr1_aws.py screen --status                 # status.json + instance state
    python experiments/fr1_lrspike/launch_fr1_aws.py screen --collect                # -> runs/fr1/screen/<run_id>.json
    python experiments/fr1_lrspike/launch_fr1_aws.py screen --audit-trail
  Options: --spot  --region=us-east-1|us-east-2  --runs-per-instance=K  --max-runs=N (main only)  --show-userdata
           --plan=<file> (dry run only)  --allow-root (needs "caller_root" in approvals.json at HEAD)

DETECTOR VALUES STAY SEALED
  --status and --collect print run ids, rc and ok/missing only. A collected result file holds detector series
  (grad_norm, kl, entropy, judge scores, lengths: E1b's job writes them beside the outcomes), so nothing but
  experiments/fr1_lrspike/screen_read.py, which returns an allowlist of outcome fields, reads it before the
  pre-registration says so. runs/fr1/<stage>/MANIFEST.sha256 holds every collected file's SHA-256.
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
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))
import fr1_job as J  # noqa: E402  bake(), validate_run(), run_id(), strip_fr1(), header(), UV, RUN_ARGS
import e1b_registry as R  # noqa: E402  read-only reuse: update_instance_hours / load_instance_hours take a path

STAGES = J.STAGES
BUCKET = "fr-deploy-325527186655"
ACCOUNT = "325527186655"             # the bucket's account; the caller must be in it
BUCKET_REGION = "us-east-1"
PROFILE = "fr-e1-runner"             # the INSTANCE profile the runs use (E1b's); not the caller
CALLER_PROFILE_DEFAULT = "fr-launcher"
CREDENTIAL_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
S3_ROOT = "e1/fr1"                   # under e1/: fr-e1-runner's prefix (scripts/launch_e1b_aws.py:20, :134)
RUNS_DIR = ROOT / "runs" / "fr1"
LAUNCHES = RUNS_DIR / "launches.json"
INSTANCE_HOURS = RUNS_DIR / "instance_hours.json"
HOURS_SOURCE = RUNS_DIR / "instance_hours_source.json"   # where each final hours value came from (FR-1 only)
LOCK = RUNS_DIR / "launch.lock"      # held for the whole of a --submit
AUDIT_RAW = "paper/freeze/fr1_%s/cloudtrail.json"           # gitignored: the raw events hold identity and IP
AUDIT_REDACTED = "runs/fr1/audit/%s_cloudtrail.json"
AUDIT_KEYS = ("EventId", "EventName", "EventTime", "EventSource", "Resources")
PLAN_PATH = "experiments/fr1_lrspike/plan.json"             # read at --commit
APPROVALS_PATH = "experiments/fr1_lrspike/approvals.json"   # read at HEAD
LAUNCHER = "experiments/fr1_lrspike/launch_fr1_aws.py"
SCREEN_READ = "experiments/fr1_lrspike/screen_read.py"
# The screen's analysis and its pre-specification (GATES.md, PRESPEC.md): committed and unchanged at --commit, so the
# verdict is computed by code fixed before any screen data exists.
ANALYSIS_FILES = ("experiments/fr1_lrspike/screen_gate.py", "experiments/fr1_lrspike/sealed_step.py",
                  "experiments/e1b_offline_gate.py", "experiments/fr1_lrspike/PRESPEC.md",
                  "experiments/fr1_lrspike/PRESPEC.sha256")
REGISTRY = "experiments/e1b_registry.py"
EVENT_FILES = ("experiments/e1_event.py", "experiments/event_candidates/sustained_drop_v2.py")
E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"     # E1b's 96 main runs were baked from it (runs/e1b/launches.json)
RECORD_KEYS = ("stage", "run_id", "arm", "task", "seed", "spike_mult", "spike_start", "spike_len", "git_commit",
               "package_sha256", "template_sha256", "lock_sha256", "gate_sha256", "instance_id", "region", "ami",
               "instance_type", "market", "submitted_utc", "s3", "job_sha256")

# Regions, AMIs and subnets: E1b's (scripts/launch_e1b_aws.py:155-164).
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
TYPES = (("g6e.xlarge", 1.861),)     # g6e.xlarge only; on-demand list USD/h (experiments/e1b_registry.py:38)
PRICE = dict(TYPES)
PLAN_H = 125 / 90                    # planning instance-hours per run, E1b's committed basis (e1b_registry.py:42)
CAPACITY_CODES = ("InsufficientInstanceCapacity", "SpotMaxPriceTooLow", "Unsupported", "VcpuLimitExceeded",
                  "MaxSpotInstanceCountExceeded")
STAGE_ONCE = ("screen", "pilot")     # one --submit each
RUNS_PER_INSTANCE = {"screen": 1, "pilot": 1, "main": 12}  # default batch size; --runs-per-instance=K. Screen and
# pilot: one run per instance, all at once (the gate draft; six fit the quota of eight g6e.xlarge). Main: E1b's 12.

# Hard stops: E1b's (scripts/launch_e1b_aws.py:176-182).
PER_RUN_MIN = 180
KILL_AFTER_S = 120
STALL_MIN = 45
BACKSTOP_PAD_MIN = 30
BOOT_SLACK_MIN = 15
TICK_S, PUSH_S = 60, 300
VOLUME_GB = 100
DOWN = ("shutting-down", "terminated", "stopping", "stopped", "gone")
ENDED = ("terminated", "stopped", "gone")
_m = re.search(r'^RESULT_PATH = "([^"]+)"', J.UV, re.M)
RESULT_PATH = _m.group(1) if _m else None     # where the baked job writes its result (/tmp/result.json)
_m = re.search(r"^STEPS, GEN, LR, BETA, MAXTOK = (\d+),", J.UV, re.M)
J_STEPS = int(_m.group(1)) if _m else None

USER_DATA = r"""#!/bin/bash
# FR-1 batch instance, written by experiments/fr1_lrspike/launch_fr1_aws.py (E1b's user data, FR-1's paths):
# __N__ run(s) back to back, then power off. It never reads job.log or result.json, so it prints no metric value.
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
# small helpers (E1b's)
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
    """-> (returncode, stdout bytes). Read-only git only."""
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
    """None when the working-tree file equals its blob at rev (a CRLF checkout of an LF blob counts as equal)."""
    b = blob(rev, path)
    if b is None:
        return "not committed at %s" % rev[:12]
    f = ROOT / path
    if not f.is_file():
        return "missing from the working tree"
    wt = f.read_bytes()
    return None if wt == b or wt.replace(b"\r\n", b"\n") == b else "differs from its blob at %s" % rev[:12]


def template_of(src):
    """The UV string assigned in a job module's source (bytes or str), or None."""
    try:
        tree = ast.parse(src.decode("utf-8") if isinstance(src, bytes) else src)
    except (SyntaxError, UnicodeDecodeError):
        return None
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == "UV" \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return n.value.value
    return None


# ---- the caller (the AWS identity that launches), never the instance profile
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


def _aws_exe():
    return shutil.which("aws") or "aws"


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


def _code(err):
    msg = str(err)
    return msg.split("An error occurred (")[-1].split(")")[0] if "An error occurred (" in msg else ""


def stage_key(stage):
    """The stage's S3 key prefix inside the bucket: e1/fr1/<stage>."""
    if stage not in STAGES:
        raise ValueError("unknown stage %r" % stage)
    return "%s/%s" % (S3_ROOT, stage)


def prefix(stage, rid):
    return "s3://%s/%s/%s" % (BUCKET, stage_key(stage), rid)


def result_dir(stage):
    return RUNS_DIR / stage


# ------------------------------------------------------------------------------------------
# plan (read at --commit) and approvals (read at HEAD)
def plan_rows(plan, stage):
    """plan.json's runs for stage -> [(arm, task, seed, m, s, k)], each checked with fr1_job.validate_run, no run id
    twice. SystemExit with the reason otherwise."""
    if not isinstance(plan, dict) or not isinstance(plan.get("stages"), dict):
        raise SystemExit("REFUSE: %s has no 'stages' object" % PLAN_PATH)
    st = plan["stages"].get(stage)
    if not isinstance(st, dict) or not isinstance(st.get("runs"), list) or not st["runs"]:
        raise SystemExit("REFUSE: %s lists no runs for stage %s" % (PLAN_PATH, stage))
    rows, seen = [], set()
    for i, e in enumerate(st["runs"]):
        if isinstance(e, dict):
            e = [e.get(k) for k in ("arm", "task", "seed", "spike_mult", "spike_start", "spike_len")]
        if not isinstance(e, (list, tuple)) or len(e) != 6:
            raise SystemExit("REFUSE: %s stage %s run %d is not [arm, task, seed, spike_mult, spike_start, "
                             "spike_len]" % (PLAN_PATH, stage, i))
        arm, task, seed, m, s, k = e
        try:
            m, s, k = J.validate_run(arm, task, seed, stage, m, s, k)
        except ValueError as err:
            raise SystemExit("REFUSE: %s stage %s run %d: %s" % (PLAN_PATH, stage, i, err))
        rid = J.run_id(arm, task, seed, m, s, k)
        if rid in seen:
            raise SystemExit("REFUSE: %s stage %s lists %s twice" % (PLAN_PATH, stage, rid))
        seen.add(rid)
        rows.append((arm, task, seed, m, s, k))
    return rows


def plan_ceiling(plan, stage):
    """(USD, instance-hours) ceiling of the stage in plan.json, or SystemExit."""
    st = plan["stages"][stage]
    usd, h = st.get("ceiling_usd"), st.get("ceiling_gpu_h")
    for name, v in (("ceiling_usd", usd), ("ceiling_gpu_h", h)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise SystemExit("REFUSE: %s stage %s has no positive %s" % (PLAN_PATH, stage, name))
    return float(usd), float(h)


def rid_of(row):
    return J.run_id(*row)


# Approval cells (E1b's rule, scripts/launch_e1b_aws.py:525-569): a real date and quoted words, nothing that says the
# step has not happened yet. A false refusal only means the cell is reworded; a false pass spends without a yes.
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
_QUOTED = re.compile('"[^"]*\\w[^"]*"|\u201c[^\u201d]*\\w[^\u201d]*\u201d')


def _has_date(cell):
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", cell):
        try:
            datetime.strptime(m.group(1), "%Y-%m-%d")
            return True
        except ValueError:
            pass
    return False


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


# ---- OpenTimestamps receipts (E1b's parser, scripts/launch_e1b_aws.py:573-649)
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_ATTESTATIONS = {bytes.fromhex("83dfe30d2ef90c8e"): "pending", bytes.fromhex("0588960d73d71901"): "Bitcoin"}
OTS_UNARY = (0x02, 0x03, 0x08, 0x67, 0xf2, 0xf3)
OTS_BINARY = (0xf0, 0xf1)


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


def approvals_problems(appr, stage, ceiling_usd, gate_digest, receipt_bytes):
    """Refusals from approvals.json (as read at HEAD) for stage: the stage's yes ({"usd", "words"}) with the plan's
    USD ceiling, and the gate file's stamp decision ({"kind": "ots", "receipt": path} whose receipt stamps the gate
    file's sha256, or {"kind": "declined", "words": ...}). receipt_bytes(path) -> bytes or None."""
    fail = []
    if not isinstance(appr, dict):
        return ["%s is not a JSON object" % APPROVALS_PATH]
    st = (appr.get("stages") or {}).get(stage) if isinstance(appr.get("stages"), dict) else None
    if not isinstance(st, dict):
        fail.append("%s has no approval for stage %s" % (APPROVALS_PATH, stage))
    else:
        why = approval_problem(st.get("words"))
        if why:
            fail.append("%s stage %s: the approval %s" % (APPROVALS_PATH, stage, why))
        usd = st.get("usd")
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(float(usd) - ceiling_usd) > 1e-9:
            fail.append("%s stage %s: approved USD %r is not plan.json's ceiling %.2f"
                        % (APPROVALS_PATH, stage, usd, ceiling_usd))
    stamp = appr.get("stamp")
    if not isinstance(stamp, dict) or stamp.get("kind") not in ("ots", "declined"):
        fail.append("%s has no stamp decision for the gate file ({\"kind\": \"ots\"|\"declined\"})" % APPROVALS_PATH)
    elif stamp["kind"] == "declined":
        why = approval_problem(stamp.get("words"))
        if why:
            fail.append("%s: the stamp decline %s" % (APPROVALS_PATH, why))
    else:
        path = stamp.get("receipt")
        data = receipt_bytes(path) if isinstance(path, str) else None
        if data is None:
            fail.append("the gate file's OpenTimestamps receipt %r is not committed at HEAD" % (path,))
        elif gate_digest is None:
            fail.append("no gate file digest to check the receipt against")
        else:
            why = ots_problem(data, gate_digest)
            if why:
                fail.append("receipt %s %s" % (path, why))
    return fail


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


# ------------------------------------------------------------------------------------------
# launch records and spend
def load_launches():
    if not LAUNCHES.exists():
        return []
    recs = json.loads(LAUNCHES.read_text(encoding="utf-8"))
    if not isinstance(recs, list):
        raise SystemExit("REFUSE: runs/fr1/launches.json is not a list of launch records")
    return recs


def stage_records(stage, recs=None):
    return [r for r in (load_launches() if recs is None else recs) if r.get("stage") == stage and r.get("instance_id")]


def launched_ids(recs):
    return {r["run_id"] for r in recs if r.get("instance_id")}


def stage_once_problem(stage, recs):
    """A screen or pilot launches in one --submit: None, or why a second one is refused."""
    if stage in STAGE_ONCE:
        done = stage_records(stage, recs)
        if done:
            return ("stage %s was launched before (%d run(s) in runs/fr1/launches.json); a %s launches once, with no "
                    "retry" % (stage, len(done), stage))
    return None


def committed(records, stage, hours):
    """(USD, instance-hours) committed in one stage: per launched instance, the larger of its runs x PLAN_H and its
    measured hours, at its type's list price (an unknown type at the dearest). E1b's rule (e1b_registry.committed)."""
    per = {}
    for r in records:
        if r.get("instance_id") and r.get("stage") == stage:
            per.setdefault(r["instance_id"], []).append(r)
    usd = gpu_h = 0.0
    for iid, v in per.items():
        h = max(len(v) * PLAN_H, float((hours.get(iid) or {}).get("hours") or 0.0))
        usd += h * PRICE.get(v[0].get("instance_type"), max(PRICE.values()))
        gpu_h += h
    return usd, gpu_h


def room(records, stage, hours, ceiling):
    usd, h = committed(records, stage, hours)
    return ceiling[0] - usd, ceiling[1] - h


def budget_guard(stage, todo, recs, note, hours, ceiling):
    """The stage's ceiling (plan.json) against committed spend plus this launch at g6e.xlarge's price."""
    fail = []
    c_usd, c_h = committed(recs, stage, hours)
    n = len(todo)
    add_usd, add_h = n * PLAN_H * TYPES[0][1], n * PLAN_H
    note.append("%s ceiling USD %.2f / %.1f instance-h: committed USD %.2f / %.1f h; this launch USD %.2f / %.1f h "
                "(%d runs x %.3f h x $%.3f/h)" % (stage, ceiling[0], ceiling[1], c_usd, c_h, add_usd, add_h, n, PLAN_H,
                                                 TYPES[0][1]))
    if c_usd + add_usd > ceiling[0] + 1e-9 or c_h + add_h > ceiling[1] + 1e-9:
        fail.append("%s ceiling: committed USD %.2f + this launch USD %.2f > USD %.2f, or %.1f + %.1f h > %.1f"
                    % (stage, c_usd, add_usd, ceiling[0], c_h, add_h, ceiling[1]))
    return fail


def batches(todo, k):
    return [todo[i:i + k] for i in range(0, len(todo), k)]


def backstop_min(n_runs, per_run_min=PER_RUN_MIN):
    return per_run_min * n_runs + BACKSTOP_PAD_MIN


def render(stage, run_ids, workdir="/opt/fr1", result_path=None, per_run_min=PER_RUN_MIN, kill_after_s=KILL_AFTER_S,
           stall_s=STALL_MIN * 60, tick_s=TICK_S, push_s=PUSH_S, backstop=None):
    """The user data of one instance. Every placeholder is used and none is left; ASCII."""
    if not (result_path or RESULT_PATH):
        raise RuntimeError("the template's RESULT_PATH was not found in fr1_job.UV")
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
# guards (git and local files only; aws_guards() makes the AWS checks)
def import_closure(rev, template=None):
    """Repo files the job imports (E1b's rule, scripts/launch_e1b_aws.py:731-770), from FR-1's template."""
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

    found, todo = set(), list(imports(ast.parse(J.UV if template is None else template), "__job__", False))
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


def e1b_identity_problems(sha):
    """Refusals unless the job at sha is E1b's job plus the FR1 blocks: strip_fr1 of the committed template gives E1b's
    template at E1B_COMMIT, the header is E1b's, and the import closure, the lock and the gate are byte-identical."""
    fail = []
    fr1_src, e1b_src = blob(sha, J.TEMPLATE_PATH), blob(E1B_COMMIT, J.E1B_TEMPLATE_PATH)
    fr1_uv, e1b_uv = template_of(fr1_src or b""), template_of(e1b_src or b"")
    if e1b_uv is None:
        return ["E1b's template is not readable at %s" % E1B_COMMIT[:12]]
    if fr1_uv is None:
        return ["%s has no UV template at %s" % (J.TEMPLATE_PATH, sha[:12])]
    try:
        if J.strip_fr1(fr1_uv) != e1b_uv:
            fail.append("%s at %s without its FR1 blocks is not E1b's template at %s"
                        % (J.TEMPLATE_PATH, sha[:12], E1B_COMMIT[:12]))
    except ValueError as e:
        fail.append("%s at %s: %s" % (J.TEMPLATE_PATH, sha[:12], e))
    if J.header(fr1_uv) != J.header(e1b_uv):
        fail.append("the job's PEP 723 header differs from E1b's, so %s is not its lock" % J.LOCK_PATH)
    for p in sorted(set(import_closure(sha, fr1_uv)) | {J.LOCK_PATH, J.GATE_PATH}):
        a, b = blob(sha, p), blob(E1B_COMMIT, p)
        if a is None or a != b:
            fail.append("%s at %s differs from E1b's main commit %s" % (p, sha[:12], E1B_COMMIT[:12]))
    return fail


def read_plan(sha, override=None):
    """plan.json at sha (or, in a dry run only, the file override) -> dict, or SystemExit."""
    if override:
        data = Path(override).read_bytes()
    else:
        data = blob(sha, PLAN_PATH)
        if data is None:
            raise SystemExit("REFUSE: %s is not committed at %s (the stage's runs come from the commit)"
                             % (PLAN_PATH, sha[:12]))
    try:
        return json.loads(data.decode("utf-8"))
    except ValueError as e:
        raise SystemExit("REFUSE: %s is not JSON: %s" % (override or PLAN_PATH, e))


def guards(stage, commit, todo, recs, submit, plan, hours=None):
    """-> (refusals, notes). Reads git and local files only."""
    fail, note = [], []
    if commit is None:
        (fail if submit else note).append("--commit is required with --submit (this dry run checks against HEAD)")
    sha = resolve(commit or "HEAD")
    if sha is None:
        fail.append("commit %r is unknown" % (commit or "HEAD"))
        return fail, note
    note.append("commit %s%s" % (sha, "" if commit else " (HEAD)"))
    closure = import_closure(sha)
    note.append("job import closure at %s: %s" % (sha[:12], ", ".join(closure) or "NONE FOUND"))
    if not closure:
        fail.append("no flightrecorder module of the job's import closure is committed at %s" % sha[:12])
    gate_file = plan.get("gate_file") if isinstance(plan, dict) else None
    if not isinstance(gate_file, str) or not gate_file.startswith("experiments/"):
        fail.append("%s names no gate file under experiments/ ('gate_file')" % PLAN_PATH)
        gate_file = None
    executed = (set(closure) | {J.TEMPLATE_PATH, J.LOCK_PATH, J.GATE_PATH, LAUNCHER, SCREEN_READ, REGISTRY, PLAN_PATH}
                | set(EVENT_FILES) | set(ANALYSIS_FILES) | ({gate_file} if gate_file else set()))
    for p in sorted(executed):
        why = same_as_commit(p, sha)
        if why:
            fail.append("%s %s" % (p, why))
    gate_digest = None
    if gate_file:
        g = blob(sha, gate_file)
        if not g:
            fail.append("the gate file %s is not committed at %s" % (gate_file, sha[:12]))
        else:
            gate_digest = hashlib.sha256(g).digest()
            note.append("gate file %s at %s, sha256 %s" % (gate_file, sha[:12], gate_digest.hex()))
    fail += e1b_identity_problems(sha)
    try:
        ceiling = plan_ceiling(plan, stage)
    except SystemExit as e:
        fail.append(str(e).replace("REFUSE: ", ""))
        ceiling = None
    # the author's yes and the stamp decision, read at HEAD (they may be committed after the gate commit)
    if same_as_commit(APPROVALS_PATH, "HEAD"):
        fail.append("%s %s" % (APPROVALS_PATH, same_as_commit(APPROVALS_PATH, "HEAD")))
    raw = blob("HEAD", APPROVALS_PATH)
    try:
        appr = json.loads(raw.decode("utf-8")) if raw is not None else None
    except ValueError:
        appr = None
    if appr is None:
        fail.append("%s is not committed at HEAD as JSON (the stage's yes, its amount and the stamp decision)"
                    % APPROVALS_PATH)
    elif ceiling is not None:
        fail += approvals_problems(appr, stage, ceiling[0], gate_digest, lambda p: blob("HEAD", p))
    why = stage_once_problem(stage, recs)
    if why:
        fail.append(why)
    if ceiling is not None:
        fail += budget_guard(stage, todo, recs, note, R.load_instance_hours(INSTANCE_HOURS) if hours is None else hours,
                             ceiling)
    return fail, note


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


def client_token(seed, region, subnet):
    """RunInstances ClientToken (at most 64 ASCII characters): the first 64 hex digits of SHA-256(seed|region|subnet).
    Deterministic, so a repeated identical request returns the instance already started instead of a second one."""
    return hashlib.sha256(("%s|%s|%s" % (seed, region, subnet)).encode("utf-8")).hexdigest()[:64]


def run_spec(stage, k, region, itype, market, subnet, token=None):
    """RunInstances input for one batch instance (E1b's, with FR-1's tags, and a ClientToken when token is given)."""
    spec = {"ImageId": REGIONS[region]["ami"], "InstanceType": itype, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-fr1-%s-%d" % (stage, k)},
                {"Key": "Project", "Value": "flight-recorder-fr1"}, {"Key": "Stage", "Value": stage}]}],
            "SubnetId": subnet}
    if token is not None:
        spec["ClientToken"] = token
    if market == "spot":
        spec["InstanceMarketOptions"] = {"MarketType": "spot", "SpotOptions": {
            "SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}}
    return spec


def aws_guards(stage, todo, regions, market):
    """Read-only AWS checks before any spend (the caller is checked first, inside aws()): the instance role reaches the
    stage's prefix, no run of this launch already has a status.json in S3, and a RunInstances --dry-run of the first
    instance is allowed for the caller."""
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
        arn = "arn:aws:s3:::%s/%s/%s/job.py" % (BUCKET, stage_key(stage), rid_of(todo[0]) if todo else "x")
        for action in ("s3:GetObject", "s3:PutObject"):
            if not policy_allows(docs, action, arn):
                fail.append("instance role %s does not allow %s on %s" % (PROFILE, action, arn))
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read the instance role's policies: %s" % str(e)[:300])
    uri = "s3://%s/%s/" % (BUCKET, stage_key(stage))
    rc, out, err = s3("ls", uri, "--recursive")
    if rc not in (0, 1):
        fail.append("could not list %s: %s" % (uri, err.strip()[-300:]))
    have = {ln.split()[-1] for ln in out.splitlines() if ln.strip()} if rc == 0 else set()
    for row in todo:
        key = "%s/%s/status.json" % (stage_key(stage), rid_of(row))
        if key in have:
            fail.append("%s already exists: this run was launched before" % key)
    region = regions[0]
    tmp = Path(tempfile.mkdtemp(prefix="fr1_dryrun_"))
    try:
        sp = tmp / "spec.json"
        subnet0 = next(iter(REGIONS[region]["subnets"].values()))
        sp.write_text(json.dumps(run_spec(stage, 0, region, TYPES[0][0], market, subnet0,
                                          client_token("fr1-dry-run|%s|%s" % (stage, _utc()), region, subnet0))),
                      encoding="ascii")
        try:
            aws(region, "ec2", "run-instances", "--dry-run", "--cli-input-json", "file://" + sp.as_posix())
            fail.append("RunInstances --dry-run did not answer DryRunOperation")
        except RuntimeError as e:
            if _code(e) != "DryRunOperation":
                fail.append("RunInstances --dry-run in %s refused for the caller: %s" % (region, str(e)[-300:]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return fail


# ------------------------------------------------------------------------------------------
# submit
def launch_batch(stage, k, ud_path, tmp, n_runs, room_usd, room_h, regions, market, token_seed=None):
    """One instance through regions x subnets at g6e.xlarge, refusing one whose estimate would cross the ceiling.
    Each attempt carries client_token(token_seed, region, subnet) when token_seed is given.
    -> (instance, region, ami, type, misses)."""
    misses = []
    itype, usd = TYPES[0]
    if n_runs * PLAN_H * usd > room_usd + 1e-9 or n_runs * PLAN_H > room_h + 1e-9:
        return None, None, None, None, ["%s:OverCeiling" % itype]
    for region in regions:
        cfg = REGIONS[region]
        for az, subnet in cfg["subnets"].items():
            sp = tmp / ("batch%d.json" % k)
            tok = client_token(token_seed, region, subnet) if token_seed is not None else None
            sp.write_text(json.dumps(run_spec(stage, k, region, itype, market, subnet, tok)), encoding="ascii")
            try:
                inst = aws(region, "ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                           "--user-data", "file://" + ud_path.as_posix())["Instances"][0]
                return inst, region, cfg["ami"], itype, misses
            except RuntimeError as e:
                code = _code(e)
                if code not in CAPACITY_CODES:
                    raise
                misses.append("%s/%s/%s:%s" % (region, itype, az, code))
                if code == "VcpuLimitExceeded":      # a regional quota: no other AZ helps
                    break
    return None, None, None, None, misses


def launch_record(stage, row, prov, inst, region, ami, itype, market, now):
    arm, task, seed, m, s, k = row
    rid = J.run_id(arm, task, seed, m, s, k)
    rec = {"stage": stage, "run_id": rid, "arm": arm, "task": task, "seed": seed, "spike_mult": m,
           "spike_start": s, "spike_len": k}
    rec.update((f, prov[f]) for f in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256"))
    rec.update({"instance_id": inst["InstanceId"], "region": region, "ami": ami, "instance_type": itype,
                "market": market, "submitted_utc": now, "s3": prefix(stage, rid), "job_sha256": prov["job_sha256"]})
    assert tuple(rec) == RECORD_KEYS
    return rec


def submit(stage, todo_batches, baked, regions, market, hours, ceiling):
    """Launch the batches in order, one instance each. Before each, runs/fr1/launches.json is read again: a run some
    other process launched meanwhile is dropped, and the ceiling is checked again. A batch that finds no capacity in
    any region or subnet is left unlaunched and the next batch is still tried (a screen launches once, so a batch
    skipped here is never launched); a ceiling refusal stops the loop."""
    tmp = Path(tempfile.mkdtemp(prefix="fr1_launch_"))
    launched, missed = 0, []
    try:
        for k, batch in enumerate(todo_batches):
            recs = load_launches()
            done = launched_ids(recs)
            meanwhile = [rid_of(r) for r in batch if rid_of(r) in done]
            if meanwhile:
                print("skip (launched meanwhile): %s" % ", ".join(meanwhile))
                batch = [r for r in batch if rid_of(r) not in done]
            if not batch:
                continue
            why = budget_guard(stage, batch, recs, [], hours, ceiling)
            if why:
                print("NOT LAUNCHED batch %d (%d runs): %s" % (k, len(batch), "; ".join(why)))
                print("stopping here: %d of %d batches launched" % (launched, len(todo_batches)))
                break
            room_usd, room_h = room(recs, stage, hours, ceiling)
            rids = [rid_of(r) for r in batch]
            for rid in rids:
                job = baked[rid][0]
                for name in ("job.py", "job.py.lock"):
                    rc, _, err = s3("cp", str(job.parent / name), prefix(stage, rid) + "/" + name)
                    if rc != 0:
                        raise SystemExit("upload failed for %s/%s: %s" % (rid, name, err.strip()[-300:]))
            ud = tmp / ("batch%d.sh" % k)
            with open(ud, "w", encoding="ascii", newline="\n") as f:
                f.write(render(stage, rids))
            seed = "fr1|%s|%s|%s" % (baked[rids[0]][1].get("git_commit"), stage, ",".join(rids))
            inst, region, ami, itype, misses = launch_batch(stage, k, ud, tmp, len(batch), room_usd, room_h,
                                                            regions, market, token_seed=seed)
            if inst is None:
                print("NOT LAUNCHED batch %d (%d runs): %s" % (k, len(batch), ", ".join(misses)))
                if any(x.endswith(":OverCeiling") for x in misses):
                    print("stopping here: %d of %d batches launched" % (launched, len(todo_batches)))
                    break
                missed.append(k)
                print("    no capacity for batch %d; trying the next batch" % k)
                continue
            now = _utc()
            new = [launch_record(stage, row, baked[rid][1], inst, region, ami, itype, market, now)
                   for row, rid in zip(batch, rids)]
            _write_json(LAUNCHES, load_launches() + new)
            launched += 1
            print("LAUNCHED batch %d on %s %s %s %s (%s): %s" % (k, inst["InstanceId"], region,
                                                               inst.get("Placement", {}).get("AvailabilityZone", "?"),
                                                               itype, market, ", ".join(rids)))
            if misses:
                print("    capacity misses before it: %s" % ", ".join(misses))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if missed:
        print("NOT LAUNCHED for capacity: batch(es) %s; they are never launched later (no rerun). screen_gate.py "
              "reports their runs as not run." % ", ".join(str(k) for k in missed))
    print("%d of %d batches launched; launch records: runs/fr1/launches.json" % (launched, len(todo_batches)))
    return 0


def acquire_lock():
    """runs/fr1/launch.lock, created exclusively: one --submit at a time."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("REFUSE: runs/fr1/launch.lock exists: another launch_fr1_aws.py --submit is running. If none "
                         "is running (one was killed), delete the file and run this again.")
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))
    return True


def release_lock():
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass


# ------------------------------------------------------------------------------------------
# status, collect, audit trail (E1b's, scripts/launch_e1b_aws.py:1131-1407, with FR-1's paths)
_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")


def _parse_utc(s):
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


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


def measure_hours(recs, info, prev, now=None):
    """{instance_id: {"hours", "final"}} (E1b's rule, scripts/launch_e1b_aws.py:1177-1212)."""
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
    """Measure the instances of recs and merge them into runs/fr1/instance_hours.json with
    e1b_registry.update_instance_hours (one writer: lock file, read-merge-write, atomic replace), then record in
    runs/fr1/instance_hours_source.json where each newly final value came from (hours_sources)."""
    if not recs:
        return R.load_instance_hours(INSTANCE_HOURS)
    info = instance_info(recs) if info is None else info
    before = R.load_instance_hours(INSTANCE_HOURS)
    merged = R.update_instance_hours(lambda prev: measure_hours(recs, info, prev), INSTANCE_HOURS)
    old = load_hours_source()
    new = hours_sources(recs, info, before, merged, old)
    if new != old:
        _write_json(HOURS_SOURCE, new)
    return merged


def load_hours_source():
    if not HOURS_SOURCE.exists():
        return {}
    d = json.loads(HOURS_SOURCE.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise SystemExit("REFUSE: runs/fr1/instance_hours_source.json is not a JSON object")
    return d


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


def read_status(rec):
    """The run's status.json from S3 -> {run_id, step, rc, ts}, None when absent, or "malformed"."""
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
    recs = stage_records(stage)
    info = instance_info(recs)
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
        print("no launched run in stage %s (runs/fr1/launches.json)" % stage)
        return 0
    print("%-46s %-20s %-13s %-9s %-12s %s" % ("run", "instance", "state", "step", "rc", "ts"))
    for r in rows:
        step = "-" if r["step"] is None else "%d/%s" % (r["step"] + 1, J_STEPS)
        rc = "LOST" if r["lost"] else ("-" if r["rc"] is None else str(r["rc"]))
        bad = "  (status.json malformed)" if r["malformed"] else ""
        print("%-46s %-20s %-13s %-9s %-12s %s%s" % (r["run_id"], r["instance_id"], r["state"], step, rc,
                                                     r["ts"] or "-", bad))
    print(summary(rows))
    src = load_hours_source()
    iids = sorted({r["instance_id"] for r in rows})
    fin = [i for i in iids if isinstance(rows_hours(rows, i), dict) and rows_hours(rows, i).get("final")]
    kinds = [(src.get(i) or {}).get("source", "unknown") for i in fin]
    print("instance hours: %d of %d final (from a parsed end time %d, from the bound %d, unknown %d). Keep running "
          "--status every 15 min or less until all are final from a parsed end time." % (
              len(fin), len(iids), kinds.count("end"), kinds.count("bound"), len(kinds) - kinds.count("end")
              - kinds.count("bound")))
    return 0


def rows_hours(rows, iid):
    return next((r["hours"] for r in rows if r["instance_id"] == iid), None)


def _download(uri, dest):
    rc, _, _ = s3("cp", uri, str(dest))
    return rc == 0 and Path(dest).is_file()


def write_manifest(path, files):
    """`<sha256>  <file name>` per result file, sorted, LF; a line already present must still hold."""
    lines = {}
    if path.exists():
        for ln in path.read_text(encoding="ascii").splitlines():
            if ln.strip():
                h, name = ln.split("  ", 1)
                lines[name] = h
    for f in files:
        h = hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if lines.get(f.name, h) != h:
            raise SystemExit("REFUSE: %s changed since %s recorded it" % (f.name, path.name))
        lines[f.name] = h
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines)))


def collect(stage):
    """Refuses until every launched run of the stage is final or lost; then downloads result.json, job.log,
    status.json and boot.log to runs/fr1/<stage>/ and writes MANIFEST.sha256. Prints names and ok/missing only."""
    rows = status_rows(stage)
    if not rows:
        raise SystemExit("REFUSE: no launched run in stage %s" % stage)
    waiting = [r for r in rows if not (r["final"] or r["lost"])]
    if waiting:
        raise SystemExit("REFUSE: %d of %d launched runs of %s have no final rc yet; no result or log is read before "
                         "every run has one" % (len(waiting), len(rows), stage))
    sdir = result_dir(stage)
    for d in (sdir, sdir / "logs", sdir / "status"):
        d.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="fr1_collect_"))
    conflicts, collected = [], []
    try:
        for r in rows:
            rid, uri = r["run_id"], prefix(stage, r["run_id"])
            got = {}
            for name, dest in (("result.json", sdir / (rid + ".json")), ("job.log", sdir / "logs" / (rid + ".log")),
                               ("boot.log", sdir / "logs" / (rid + ".boot.log")),
                               ("status.json", sdir / "status" / (rid + ".json"))):
                t = tmp / ("%s.%s" % (rid, name))
                got[name] = _download(uri + "/" + name, t)
                if not got[name]:
                    continue
                if name == "result.json":
                    if dest.exists() and dest.read_bytes() != t.read_bytes():
                        conflicts.append(rid)
                        got[name] = "CONFLICT"
                        continue
                    collected.append(dest)
                shutil.copyfile(t, dest)
            why = "LOST: instance %s, no final rc" % r["state"] if r["lost"] else "rc=%s" % r["rc"]
            print("%-46s %-28s %s" % (rid, why, "  ".join("%s %s" % (n, {True: "ok", False: "missing"}.get(v, v))
                                                         for n, v in got.items())))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if conflicts:
        raise SystemExit("REFUSE: collected result file(s) differ from S3, left unchanged: %s" % ", ".join(conflicts))
    write_manifest(sdir / "MANIFEST.sha256", collected)
    print("%d result file(s) in runs/fr1/%s; manifest runs/fr1/%s/MANIFEST.sha256" % (len(collected), stage, stage))
    print(summary(rows))
    return 0


def audit_trail(stage):
    """CloudTrail events of every recorded instance of the stage (read-only): raw to the gitignored
    paper/freeze/fr1_<stage>/cloudtrail.json, a redacted copy to runs/fr1/audit/<stage>_cloudtrail.json."""
    recs = stage_records(stage)
    if not recs:
        raise SystemExit("no launched run in stage %s" % stage)
    raw_rel, red_rel = AUDIT_RAW % stage, AUDIT_REDACTED % stage
    rc, _ = _git("check-ignore", "-q", raw_rel)
    if rc != 0:
        raise SystemExit("REFUSE: %s is not ignored by git; the raw CloudTrail events hold the caller's identity" % raw_rel)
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
    print("wrote %s (raw, gitignored) and %s (redacted)" % (raw_rel, red_rel))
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
         "--max-runs", "--show-userdata", "--plan", "--allow-root"}
VALUED = ("--commit", "--region", "--runs-per-instance", "--max-runs", "--plan")
FLAGS = ("--submit", "--status", "--collect", "--audit-trail", "--spot", "--show-userdata", "--allow-root")


def parse_args(argv):
    """-> (stage, opts), or SystemExit on a usage error."""
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv if a.startswith("--")}
    pos = [a for a in argv if not a.startswith("--")]
    if len(pos) != 1 or pos[0] not in STAGES or set(opts) - KNOWN:
        raise SystemExit("usage: python experiments/fr1_lrspike/launch_fr1_aws.py {%s} [options]; unknown: %s"
                         % ("|".join(STAGES), ", ".join(sorted(set(opts) - KNOWN)) or pos[1:] or "-"))
    bad = [o for o in opts if (o in VALUED) != isinstance(opts[o], str) or (o in FLAGS and opts[o] is not True)]
    if bad:
        raise SystemExit("option(s) %s: give %s as --name=value and the others without a value"
                         % (", ".join(bad), ", ".join(VALUED)))
    if "--plan" in opts and "--submit" in opts:
        raise SystemExit("--plan is for a dry run only; --submit reads plan.json at --commit")
    if "--max-runs" in opts and pos[0] in STAGE_ONCE:
        raise SystemExit("--max-runs is refused for %s: it launches once, whole" % pos[0])
    return pos[0], opts


def main(argv):
    stage, opts = parse_args(argv)
    _CALLER["allow_root"], _CALLER["root_refusal"] = False, None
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
    if "--submit" not in opts:
        return launch(stage, opts)
    acquire_lock()
    try:
        return launch(stage, opts)
    finally:
        release_lock()


def launch(stage, opts):
    """The dry run (no AWS call), or with --submit the launch (main() holds runs/fr1/launch.lock around it)."""
    submitting = "--submit" in opts
    commit = opts.get("--commit")
    regions = [opts["--region"]] if "--region" in opts else list(REGION_ORDER)
    if any(r not in REGIONS for r in regions):
        raise SystemExit("--region must be one of %s" % ", ".join(REGIONS))
    market = "spot" if "--spot" in opts else "ondemand"
    k = _integer(opts, "--runs-per-instance", RUNS_PER_INSTANCE[stage], 1)
    sha = resolve(commit or "HEAD")
    if sha is None:
        raise SystemExit("REFUSE: commit %r is unknown" % (commit or "HEAD"))
    plan = read_plan(sha, opts.get("--plan"))
    rows = plan_rows(plan, stage)
    recs = load_launches()
    done = launched_ids(recs)
    todo = [r for r in rows if rid_of(r) not in done]
    for r in rows:
        if rid_of(r) in done:
            print("skip (already launched): %s" % rid_of(r))
    if "--max-runs" in opts:
        todo = todo[:_integer(opts, "--max-runs", 0, 1)]
    todo_batches = batches(todo, k)
    print("FR-1 %s: %d planned run(s) from %s%s, %d to launch in %d instance(s) of up to %d, %s, regions %s"
          % (stage, len(rows), PLAN_PATH if not opts.get("--plan") else opts["--plan"],
             "" if opts.get("--plan") else " at %s" % sha[:12], len(todo), len(todo_batches), k, market,
             ", ".join(regions)))
    if not todo:
        print("NOTHING TO LAUNCH")
        return 0
    fail, note = guards(stage, commit, todo, recs, submitting, plan)
    if opts.get("--plan"):
        fail.append("--plan: a draft plan file is a dry run only")
    with tempfile.TemporaryDirectory(prefix="fr1_bake_") as td:
        baked = {}
        for row in todo:
            rid = rid_of(row)
            arm, task, seed, m, s, kk = row
            try:
                job, prov = J.bake(arm, task, seed, stage, sha, td, m, s, kk)
            except (ValueError, RuntimeError) as e:
                fail.append("bake %s: %s" % (rid, e))
                break
            js = hashlib.sha256(Path(job).read_bytes()).hexdigest()
            if prov.get("job_sha256", js) != js:
                fail.append("bake %s: its job_sha256 is not the SHA-256 of the job.py it wrote" % rid)
                break
            baked[rid] = (Path(job), dict(prov, job_sha256=js))
        print("\n%-5s %-46s %s" % ("batch", "run", "s3 prefix"))
        for b, batch in enumerate(todo_batches):
            for row in batch:
                print("%-5d %-46s %s" % (b, rid_of(row), prefix(stage, rid_of(row))))
        print("\nper instance: per-run timeout %d min, watchdog %d min without a status.json update, backstop "
              "shutdown at runs x %d + %d min, terminate on shutdown, %d GB gp3, %s only" % (
                  PER_RUN_MIN, STALL_MIN, PER_RUN_MIN, BACKSTOP_PAD_MIN, VOLUME_GB, TYPES[0][0]))
        n = sum(len(b) for b in todo_batches)
        worst = sum(backstop_min(len(b)) / 60.0 for b in todo_batches) * TYPES[0][1]
        print("estimate (planning, %.3f h per run): USD %.2f at %s; worst case (every instance to its backstop): "
              "USD %.2f" % (PLAN_H, n * PLAN_H * TYPES[0][1], TYPES[0][0], worst))
        print("caller profile: %s (checked with sts get-caller-identity before any AWS call; root is %s)"
              % (caller_profile(), "allowed (--allow-root, approvals.json caller_root)" if _CALLER.get("allow_root")
                 else "refused"))
        if _CALLER.get("root_refusal"):
            fail.append("--allow-root: " + _CALLER["root_refusal"])
        for x in note:
            print("  note: %s" % x)
        if "--show-userdata" in opts:
            print("----- user data, batch 0 -----\n%s-----" % render(stage, [rid_of(r) for r in todo_batches[0]]))
        if not submitting:
            for f in fail:
                print("  --submit would REFUSE: %s" % f)
            print("\nDRY RUN: nothing uploaded or launched, no AWS call, no launch record written.")
            return 0
        if fail:
            raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
        check_caller()
        fail = aws_guards(stage, todo, regions, market)
        hours = None
        ceiling = plan_ceiling(plan, stage)
        if not fail:
            hours = record_hours([r for r in recs if r.get("instance_id") and r.get("stage") == stage])
            measured = []
            fail = budget_guard(stage, todo, recs, measured, hours, ceiling)
            for x in measured:
                print("  measured before launch: %s" % x)
        if fail:
            raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
        return submit(stage, todo_batches, baked, regions, market, hours, ceiling)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
