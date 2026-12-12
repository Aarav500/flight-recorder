import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """N1 on AWS EC2: one on-demand g6e.xlarge (1x L40S) in us-east-1 (or us-east-2 with --region=us-east-2, PRESPEC section 12 row (f))
runs the baked N1 job, then terminates. ASCII only.

PRESPEC.md (frozen, LF SHA-256 fe187efc...) sections 3 and 9 bind this file. It follows scripts/launch_e1b_j3.py
(J3's single-job launcher: user data, watchdog, status, collect) and imports experiments/fr1_lrspike/launch_fr1_aws.py's
helpers (bucket, instance profile, AMI and subnets, approval cells, policy check, client token, caller environment,
git blobs). Neither file is edited.

MODES (every printed line has 12-digit numbers replaced by <acct>; no score value is ever printed)
  --plan      local only, no AWS call: the checks below against HEAD, the bake (from the working tree when the files
              are not committed yet), backstop, cost, the S3 layout. Writes nothing.
  --dry-run   --plan's checks, then read-only AWS calls only: sts get-caller-identity, the instance role's policies,
              an S3 listing of the run's prefix, and one `ec2 run-instances --dry-run` with the real launch spec and
              user data. A root caller is accepted here (nothing can be paid) and noted.
  --commit    THE PAID LAUNCH (the main session runs it). Refuses unless every check passes: PRESPEC.md's sections
              0-11 (its LF bytes before the line "## 12. Deviation log") have the pinned SHA-256 c375d7c0..., so only
              section 12 may have changed since the freeze, and PRESPEC.sha256 holds fe187efc...; a commit reachable
              from HEAD holds PRESPEC.md exactly as frozen (LF SHA-256 fe187efc..., the freeze commit); every executed
              file, analyze_n1.py included, is committed at HEAD and unchanged in the working tree;
              experiments/n1_heldout_judge/approvals.json at HEAD holds the author's dated, quoted yes for N1 at USD 15
              (and, for a root caller with --allow-root, "caller_root"); the input file's SHA-256 equals the committed
              input_manifest.json's; the backstop is at least 90 minutes; no earlier N1 instance is up; a second launch
              needs --relaunch and is refused after any earlier end that PRESPEC 9 does not allow a relaunch after
              (see RELAUNCH); the read-only AWS checks and the dry run pass. Then it uploads job.py, job.py.lock and
              data.jsonl.gz to s3://<bucket>/e1/n1/<run_id>/ and starts one instance. Launch records go to
              runs/n1/launches.json (no account id in them; the S3 location is stored as its key).
  --status    status.json (phase, counts, stop code) and the instance state; measured hours to
              runs/n1/instance_hours.json. A running instance with no status.json 30 minutes after launch is flagged
              with the terminate command to run (the boot timer may not have started).
  --collect   after a final rc or a down instance only, and only when analyze_n1.py is committed at HEAD and unchanged
              (the analysis is fixed before any score reaches this machine): result.json (partial.json only with
              --accept-partial, the instance confirmed terminated) to <data>/results/<run_id>/ OUTSIDE the repository
              (PRESPEC 2.1: scores stay with the data until the archive's licence is read); job.log, boot.log,
              status.json to runs/n1/logs/. Prints names, ok/missing and counts.

RELAUNCH (PRESPEC 9: only after a boot failure, no capacity or a crash, never to change a frozen value). --commit
  --relaunch is refused when an earlier launch: completed (rc 0); stopped at V5 (rc 2, S6); ran to the end incomplete
  (rc 3: records that do not fit or non-finite scores, which a rerun repeats); hit the job's time limit (rc 124, or
  137 after --kill-after), a frozen value; stopped at any pre-specified check (status phase "stopped": S3, S4, S5, S6
  or provenance); reached phase "done"; or left a result.json in its S3 prefix. It is allowed after a boot failure
  (no status, "boot-failed", "no-job"), a crash (phase "aborted" or an error rc such as 1 outside phase "stopped"),
  "stalled", "interrupted" or a lost instance, always inside the USD 15 backstop.

BACKSTOP (PRESPEC 9). b = min(450, floor(60 x (15 - S) / 1.87915) - 10) minutes, S = USD of all earlier N1 launches
  (measured hours, or backstop + 10 min where the stop time is unknown, at USD 1.87915 an hour: g6e.xlarge 1.861 +
  120 GB gp3 0.0132 + public IPv4 0.005). The instance runs `shutdown -h +b` as its first command and terminates on
  shutdown; the job's timeout is b - 20 min. First launch: b = 450, worst case 460 min = USD 14.41. b < 90: no launch.

    python -B -I experiments/n1_heldout_judge/launch_n1_aws.py --plan --input=PATH
    AWS_PROFILE=default python -B -I experiments/n1_heldout_judge/launch_n1_aws.py --dry-run --input=PATH
    AWS_PROFILE=default python -B -I experiments/n1_heldout_judge/launch_n1_aws.py --commit --allow-root --input=PATH
    AWS_PROFILE=default python -B -I experiments/n1_heldout_judge/launch_n1_aws.py --status
    AWS_PROFILE=default python -B -I experiments/n1_heldout_judge/launch_n1_aws.py --collect [--accept-partial]
  Options: --show-userdata  --relaunch  --allow-root
"""
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "experiments"), str(ROOT / "experiments" / "fr1_lrspike"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import bake_n1_job as B  # noqa: E402
import e1b_job as J  # noqa: E402  UV_VERSION, UV_WHEEL_SHA256, RUN_ARGS
import launch_fr1_aws as F  # noqa: E402  BUCKET, ACCOUNT, PROFILE, REGIONS, helpers (read-only reuse)

STAGE = "n1"
S3_ROOT = "e1/n1"                    # under e1/: the prefix the instance role fr-e1-runner may read and write
RUNS_DIR = ROOT / "runs" / "n1"
LAUNCHES = RUNS_DIR / "launches.json"
INSTANCE_HOURS = RUNS_DIR / "instance_hours.json"
LOGS_DIR = RUNS_DIR / "logs"
LOCK = RUNS_DIR / "launch.lock"
REGION = "us-east-1"
AMI = "ami-00803022f231f100e"        # J3's route (PRESPEC 3); equals launch_fr1_aws.REGIONS["us-east-1"]["ami"]
# --region=us-east-2 (PRESPEC section 12 row (f), approved 2026-12-12 after us-east-1 had no g6e capacity) uses
# launch_fr1_aws.REGIONS["us-east-2"]["ami"], the same image (Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu
# 22.04) 20261002) copied to that region, at the same list price (USD 1.861 an hour, read 2026-12-12).
REGIONS_ALLOWED = ("us-east-1", "us-east-2")


def set_region(region):
    """Point the launcher at one allowed region and its AMI from the shared table; SystemExit on any other."""
    global REGION, AMI
    if region not in REGIONS_ALLOWED:
        raise SystemExit("REFUSE: --region must be one of %s" % ", ".join(REGIONS_ALLOWED))
    REGION, AMI = region, F.REGIONS[region]["ami"]
    return REGION


def region_row_problem(prespec_text, region):
    """A launch outside us-east-1 needs PRESPEC section 12 to name that region (row (f)) before it pays."""
    if region == "us-east-1":
        return None
    k = prespec_text.find("## 12. Deviation log")
    if k < 0 or region not in prespec_text[k:]:
        return "--region=%s needs a PRESPEC.md section 12 row naming %s, committed at HEAD" % (region, region)
    return None
ITYPE = "g6e.xlarge"
VOLUME_GB = 120
PRICE_INSTANCE_H = 1.861             # AWS list, us-east-1, read 2026-12-11 (PRESPEC 9)
GP3_GB_MONTH = 0.08
IPV4_H = 0.005
HOURLY = 1.87915                     # PRESPEC 9: 1.861 + 120 x 0.08 / 730 + 0.005
USD_BACKSTOP = 15.0
BACKSTOP_CAP_MIN = 450
PAD_MIN = 10                         # time before the boot timer starts plus the shutdown
JOB_PAD_MIN = 20                     # job timeout = backstop - 20 min
MIN_BACKSTOP_MIN = 90
STAGE1_TOTAL_USD = 112.0             # for the record only: the main session tracks the stage total
KILL_AFTER_S, STALL_MIN, TICK_S, PUSH_S = 120, 45, 60, 300
WORKDIR = "/opt/n1"
PRESPEC_SHA256 = "fe187efc9d339c290916b4b960ba9b6b2d72fbbdafd4621effe1ea7acc312fd8"   # the whole frozen file
# The frozen part: PRESPEC.md's LF bytes before the line "## 12. Deviation log" (43,097 bytes: the header and
# sections 0-11). After the freeze only section 12 may change (PRESPEC header), so --commit pins this part.
PRESPEC_FROZEN_PART_SHA256 = "c375d7c063c5c288b138ad96533e5d3d83bba7b6fd71f08f4bc1de3b51f1fc56"
SECTION12_HEAD = "## 12. Deviation log"
N1_DIR = "experiments/n1_heldout_judge"
APPROVALS_PATH = N1_DIR + "/approvals.json"
MANIFEST_PATH = N1_DIR + "/input_manifest.json"
ANALYZE_PATH = N1_DIR + "/analyze_n1.py"
PRESPEC_PATH = N1_DIR + "/PRESPEC.md"
EXECUTED = (N1_DIR + "/launch_n1_aws.py", N1_DIR + "/bake_n1_job.py", N1_DIR + "/n1_job_template.py",
            N1_DIR + "/prep_n1.py", ANALYZE_PATH, MANIFEST_PATH, APPROVALS_PATH, N1_DIR + "/PRESPEC.md", N1_DIR + "/PRESPEC.sha256",
            "scripts/e1b_job.py", "experiments/e1b_uv.lock", "experiments/fr1_lrspike/launch_fr1_aws.py",
            "experiments/fr1_lrspike/fr1_job.py", "experiments/e1b_registry.py", "flightrecorder/__init__.py",
            "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_judge.py",
            "flightrecorder/repro/reward_testhack.py")
DOWN = ("shutting-down", "terminated", "stopping", "stopped", "gone")
ENDED = ("terminated", "stopped", "gone")
RECORD_KEYS = ("stage", "run_id", "judge", "revision", "dtype", "git_commit", "package_sha256", "template_sha256",
               "lock_sha256", "job_sha256", "data_sha256", "n_rows", "prespec_sha256", "instance_id", "region", "ami",
               "instance_type", "market", "submitted_utc", "s3_key", "backstop_min", "job_timeout_min", "earlier_usd",
               "worst_usd", "hourly_usd")
_REDACT = (re.compile(r"\d{12}"), re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"))


def redact(s):
    s = _REDACT[0].sub("<acct>", str(s))
    return _REDACT[1].sub("<keyid>", s)


def out(msg=""):
    sys.stdout.write(redact(msg) + "\n")
    sys.stdout.flush()


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def data_dir():
    """Where collected scores go, outside the repository (PRESPEC 2.1)."""
    return Path(os.environ.get("N1_DATA_DIR") or (Path.home() / "data" / "n1_source1"))


def s3_uri(key):
    return "s3://%s/%s" % (F.BUCKET, key)


def run_key(rid):
    return "%s/%s" % (S3_ROOT, rid)


# ------------------------------------------------------------------------------------------
# money (PRESPEC 9)
def backstop_minutes(earlier_usd):
    """b = min(450, floor(60 x (15 - S) / 1.87915) - 10)."""
    return int(min(BACKSTOP_CAP_MIN, math.floor(60.0 * (USD_BACKSTOP - earlier_usd) / HOURLY + 1e-9) - PAD_MIN))


def worst_usd(b):
    return (b + PAD_MIN) / 60.0 * HOURLY


def expected_usd(prompt_tokens, tokens_per_s=11014.0, fixed_h=0.263):
    """n1_ready section 5's model at USD 1.87915 an hour: fixed overhead (J3's measured 0.263 h) plus scoring at J3's
    measured 11,014 tokens a second. An estimate, not a bound."""
    h = fixed_h + prompt_tokens / tokens_per_s / 3600.0
    return h, h * HOURLY


def earlier_cost(recs, hours):
    """USD of earlier N1 launches: per launched instance, its final measured hours, else its backstop + 10 minutes."""
    usd = 0.0
    for r in recs:
        if not r.get("instance_id"):
            continue
        h = hours.get(r["instance_id"]) if isinstance(hours.get(r["instance_id"]), dict) else None
        if h and h.get("final") and h.get("source") == "end":
            usd += float(h["hours"]) * HOURLY
        else:
            usd += (float(r.get("backstop_min") or BACKSTOP_CAP_MIN) + PAD_MIN) / 60.0 * HOURLY
    return usd


# ------------------------------------------------------------------------------------------
# local checks (git and files only)
def _json_at_head(path):
    raw = F.blob("HEAD", path)
    try:
        return json.loads(raw.decode("utf-8")) if raw is not None else None
    except (ValueError, UnicodeDecodeError):
        return None


def prespec_split(b):
    """(frozen part, section 12) of PRESPEC.md's LF bytes, split before the line "## 12. Deviation log"; (None, None)
    unless that line occurs exactly once."""
    m = b"\n" + SECTION12_HEAD.encode("ascii") + b"\n"
    if b.count(m) != 1:
        return None, None
    i = b.index(m) + 1
    return b[:i], b[i:]


def prespec_problems(path=None, sha_path=None):
    """The frozen part (sections 0-11) must be byte-for-byte the frozen one; section 12 may hold dated rows (PRESPEC
    header: "After the freeze, any change goes only to section 12"), but no new top-level section after it.
    PRESPEC.sha256 must still hold the frozen file's SHA-256."""
    fail = []
    p = Path(path) if path else ROOT / PRESPEC_PATH
    if not p.is_file():
        return ["PRESPEC.md is missing"]
    b = p.read_bytes().replace(b"\r\n", b"\n")
    frozen, sec12 = prespec_split(b)
    if frozen is None:
        fail.append("PRESPEC.md does not hold the line '%s' exactly once" % SECTION12_HEAD)
    else:
        got = hashlib.sha256(frozen).hexdigest()
        if got != PRESPEC_FROZEN_PART_SHA256:
            fail.append("PRESPEC.md's sections 0-11 (LF bytes before '%s') have SHA-256 %s, not the frozen %s: "
                        "after the freeze only section 12 may change" % (SECTION12_HEAD, got[:16],
                                                                         PRESPEC_FROZEN_PART_SHA256[:16]))
        rows = sec12.split(b"\n", 1)[1] if b"\n" in sec12 else b""
        if re.search(rb"(?m)^[ ]{0,3}#{1,2}[ \t]", rows):
            fail.append("PRESPEC.md has a new top-level section after section 12; deviation rows go inside section 12")
    s = Path(sha_path) if sha_path else ROOT / N1_DIR / "PRESPEC.sha256"
    line = s.read_text(encoding="utf-8").split("\n", 1)[0] if s.is_file() else ""
    if not line.startswith(PRESPEC_SHA256 + " "):
        fail.append("PRESPEC.sha256's first line does not hold the frozen SHA-256")
    return fail


def prespec_note(path=None):
    """One line: the file as frozen, or the number of lines added to section 12."""
    p = Path(path) if path else ROOT / PRESPEC_PATH
    if not p.is_file():
        return "PRESPEC.md missing"
    b = p.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(b).hexdigest() == PRESPEC_SHA256:
        return "PRESPEC.md is the frozen file (fe187efc...), section 12 empty"
    frozen, sec12 = prespec_split(b)
    if frozen is None:
        return "PRESPEC.md: section 12 heading not found once"
    return "PRESPEC.md: sections 0-11 %s; section 12 holds %d non-blank line(s)" % (
        "as frozen" if hashlib.sha256(frozen).hexdigest() == PRESPEC_FROZEN_PART_SHA256 else "CHANGED",
        sum(1 for ln in sec12.split(b"\n")[1:] if ln.strip()))


def freeze_commit():
    """The oldest commit reachable from HEAD whose PRESPEC.md is exactly the frozen file (LF SHA-256 fe187efc...),
    or None. This is what shows, in the public history, that the freeze was committed before the data (PRESPEC
    header, freeze order step 2); decisions_log.md is local only (paper/ is not tracked)."""
    rc, outp = F._git("log", "--format=%H", "--", PRESPEC_PATH)
    if rc != 0:
        return None
    for sha in reversed(outp.decode("ascii", "replace").split()):
        b = F.blob(sha, PRESPEC_PATH)
        if b is not None and hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest() == PRESPEC_SHA256:
            return sha
    return None


def committed_problems(rev="HEAD"):
    """Every executed file committed at rev and unchanged in the working tree."""
    return ["%s %s" % (p, F.same_as_commit(p, rev)) for p in EXECUTED if F.same_as_commit(p, rev)]


def approvals_problems(appr, need_root):
    """approvals.json (as read at HEAD): {"n1": {"usd": 15, "words": "YYYY-MM-DD \\"<his words>\\""}} and, for a
    root caller, {"caller_root": {"words": ...}}. Cells are checked by FR-1's rule (launch_fr1_aws.approval_problem)."""
    if not isinstance(appr, dict):
        return ["%s is not committed at HEAD as a JSON object" % APPROVALS_PATH]
    fail = []
    st = appr.get("n1")
    if not isinstance(st, dict):
        fail.append("%s has no \"n1\" approval" % APPROVALS_PATH)
    else:
        why = F.approval_problem(st.get("words"))
        if why:
            fail.append("%s n1: the approval %s" % (APPROVALS_PATH, why))
        usd = st.get("usd")
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(float(usd) - USD_BACKSTOP) > 1e-9:
            fail.append("%s n1: approved USD %r is not the PRESPEC's backstop %.0f" % (APPROVALS_PATH, usd,
                                                                                     USD_BACKSTOP))
    if need_root:
        cell = appr.get("caller_root")
        why = F.approval_problem(cell.get("words")) if isinstance(cell, dict) else "is missing"
        if why:
            fail.append("%s caller_root (the author's yes to a launch as the root user) %s" % (APPROVALS_PATH, why))
    return fail


def manifest_problems(input_path, manifest=None):
    """The input file against the committed manifest (SHA-256, rows, template)."""
    man = _json_at_head(MANIFEST_PATH) if manifest is None else manifest
    if not isinstance(man, dict) or not isinstance(man.get("input"), dict):
        return ["%s is not committed at HEAD" % MANIFEST_PATH], None
    want = man["input"]
    p = Path(input_path) if input_path else None
    if p is None or not p.is_file():
        return ["the input file (--input) is missing; prep_n1.py prep rebuilds it bit for bit"], None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    fail = []
    if h.hexdigest() != want.get("sha256"):
        fail.append("the input file's SHA-256 is not the committed manifest's")
    if want.get("n_rows") != B.N_ROWS or want.get("template_sha256") != B.FROZEN["N1_TEMPLATE_SHA256"]:
        fail.append("the committed manifest's rows or template SHA-256 are not N1's")
    return fail, h.hexdigest()


def prompt_chars(input_path):
    """Total characters of all prompts (template + reference + answer), pooled over every row; a count, read by code,
    used only for the cost estimate (n1_ready's 4 characters a token)."""
    from n1_job_template import N1_TEMPLATE
    base = len(N1_TEMPLATE.replace("{problem}", "").replace("{code}", ""))
    tot = n = 0
    with gzip.open(input_path, "rt", encoding="ascii") as f:
        f.readline()
        for line in f:
            r = json.loads(line)
            tot += base + len(r["reference"]) + len(r["answer"])
            n += 1
    return tot, n


# ------------------------------------------------------------------------------------------
# launch records, hours
def load_launches():
    if not LAUNCHES.exists():
        return []
    recs = json.loads(LAUNCHES.read_text(encoding="utf-8"))
    if not isinstance(recs, list):
        raise SystemExit("REFUSE: runs/n1/launches.json is not a list")
    return recs


def load_hours():
    if not INSTANCE_HOURS.exists():
        return {}
    d = json.loads(INSTANCE_HOURS.read_text(encoding="utf-8"))
    return d if isinstance(d, dict) else {}


def next_run_id(recs):
    return "n1_qwen25_7b_a%d" % (len(recs) + 1)


NO_RELAUNCH_RC = {0: "completed (rc 0): N1 is done",
                  2: "stopped at the V5 gate (rc 2, S6)",
                  3: "ran to the end with an incomplete result (rc 3: records that do not fit or non-finite scores, "
                     "which a rerun of the same job repeats)",
                  124: "reached the job's time limit (rc 124), a frozen value",
                  137: "reached the job's time limit and was killed (rc 137), a frozen value"}


def relaunch_block(st, names=()):
    """Why an earlier launch's end allows no relaunch under PRESPEC 9, or None (boot failure, no capacity, a crash).
    st: its status.json fields; names: object names in its S3 prefix."""
    st = st if isinstance(st, dict) else {}
    rc = st.get("rc")
    if type(rc) is int and rc in NO_RELAUNCH_RC:
        return NO_RELAUNCH_RC[rc]
    if st.get("phase") == "stopped":
        return "stopped at a pre-specified check (phase stopped, stop %s: S3, S4, S5, S6 or provenance)" % (
            st.get("stop") or "unrecorded")
    if st.get("phase") == "done":
        return "ran to the end (phase done)"
    if "result.json" in set(names or ()):
        return "left a result.json in its S3 prefix (the job wrote a final result: complete, incomplete or a stop)"
    return None


def history_problems(recs, statuses, states, relaunch, names=None):
    """PRESPEC 9's relaunch rule as far as code can check it. names: {run_id: object names in its S3 prefix}."""
    fail = []
    names = names or {}
    launched = [r for r in recs if r.get("instance_id")]
    up = [r["instance_id"] for r in launched if states.get(r["instance_id"], "unknown") not in DOWN]
    if up:
        fail.append("earlier N1 instance(s) still up or unknown: %s" % ", ".join(up))
    for r in launched:
        why = relaunch_block(statuses.get(r["run_id"]) or {}, names.get(r["run_id"], ()))
        if why:
            fail.append("%s %s: no relaunch (PRESPEC 9 allows one only after a boot failure, no capacity or a crash)"
                        % (r["run_id"], why))
    if launched and not relaunch:
        fail.append("an earlier N1 launch exists: a relaunch needs --relaunch, and only after a boot failure, no "
                    "capacity or a crash (PRESPEC 9), never to change a frozen value")
    if (data_dir() / "results").is_dir() and any((data_dir() / "results").iterdir()):
        fail.append("a result has been collected already (<data>/results)")
    return fail


# ------------------------------------------------------------------------------------------
# the caller and the AWS CLI (read-only except the two paid calls in submit())
_CALLER = {"arn": None, "root": False, "allow_root": False, "paying": False}


def caller_problem(ident, allow_root, paying):
    arn = ident.get("Arn") if isinstance(ident, dict) else None
    if not isinstance(arn, str) or not arn.startswith("arn:"):
        return "sts get-caller-identity returned no ARN"
    if str(ident.get("Account")) != F.ACCOUNT:
        return "the caller's account is not the bucket's"
    root = arn.endswith(":root")
    if root and paying and not allow_root:
        return ("the caller is the account root user; --commit needs --allow-root and \"caller_root\" in %s at HEAD"
                % APPROVALS_PATH)
    return None


def check_caller(run=None):
    if _CALLER["arn"]:
        return _CALLER["arn"]
    why = F.env_problem()
    if why:
        raise SystemExit("REFUSE: " + why)
    run = run or (lambda argv: subprocess.run(argv, capture_output=True, text=True))
    r = run(F.aws_argv(REGION, ["sts", "get-caller-identity"]))
    if r.returncode != 0:
        raise SystemExit("REFUSE: aws sts get-caller-identity failed: %s" % redact((r.stderr or "").strip()[-300:]))
    try:
        ident = json.loads(r.stdout)
    except ValueError:
        ident = None
    why = caller_problem(ident, _CALLER["allow_root"], _CALLER["paying"])
    if why:
        raise SystemExit("REFUSE: " + why)
    _CALLER["arn"] = ident["Arn"]
    _CALLER["root"] = ident["Arn"].endswith(":root")
    return ident["Arn"]


def aws(*args, region=None):
    """aws CLI in REGION (or the given region) as the caller profile -> parsed JSON (None for empty output);
    RuntimeError on failure."""
    check_caller()
    r = subprocess.run(F.aws_argv(region or REGION, list(args)), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), (r.stderr or "").strip()[-600:]))
    return json.loads(r.stdout) if r.stdout.strip() else None


def s3(*args):
    check_caller()
    r = subprocess.run(F.s3_argv(list(args)), capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


# ------------------------------------------------------------------------------------------
# user data and the launch spec
USER_DATA = r"""#!/bin/bash
shutdown -h +__BACKSTOP_MIN__      # first command: whatever fails below, the instance powers off (and terminates)
# N1 scoring instance, written by experiments/n1_heldout_judge/launch_n1_aws.py: one job, then power off. It never
# reads job.log, partial.json or result.json, so it prints no score.
set -u
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
R="__RUN_ID__"
S3="__S3_PREFIX__"
mkdir -p "$W/run" && cd "$W" || exit 1
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; job timeout __JOB_MIN__ min; run $R"
JOB=""; WHY=boot-failed; DONE=0

put() { aws s3 cp "$1" "$2" --only-show-errors || echo "upload failed: $2"; }

set_status() {   # set_status FILE RUN_ID RC: keeps the job's phase, counts and stop code; RC null while running
python3 - "$1" "$2" "$3" <<'PY'
import json, os, sys, time
path, rid, rc = sys.argv[1:4]
keep = {"phase": None, "n_scored": None, "n_total": None, "stop": None}
try:
    with open(path) as f:
        d = json.load(f)
    if d.get("run_id") == rid:
        keep["phase"] = d.get("phase") if isinstance(d.get("phase"), str) else None
        keep["stop"] = d.get("stop")[:40] if isinstance(d.get("stop"), str) else None
        for k in ("n_scored", "n_total"):
            keep[k] = d.get(k) if type(d.get(k)) is int else None
except Exception:
    pass
rc = None if rc == "null" else int(rc) if rc.lstrip("-").isdigit() else rc
with open(path + ".tmp", "w") as f:
    json.dump({"run_id": rid, "phase": keep["phase"], "n_scored": keep["n_scored"], "n_total": keep["n_total"],
               "stop": keep["stop"], "rc": rc, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
os.replace(path + ".tmp", path)
PY
}

finish() {       # on any exit: what exists is uploaded, a final rc if none was written, boot.log, power off
  trap - EXIT TERM INT HUP
  if [ "$DONE" = 0 ]; then
    if [ -n "$JOB" ]; then
      kill -TERM "$JOB" 2>/dev/null
      for _ in $(seq 1 90); do kill -0 "$JOB" 2>/dev/null || break; sleep 1; done
    fi
    for F in result.json partial.json job.log; do [ -f "$W/run/$F" ] && put "$W/run/$F" "$S3/$F"; done
    set_status "$W/run/status.json" "$R" "$WHY" && put "$W/run/status.json" "$S3/status.json"
    echo "final rc $WHY written on exit"
  fi
  echo "exit $(date -u +%FT%TZ)"
  put "$W/boot.log" "$S3/boot.log"
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { apt-get update -q && apt-get install -yq python3-pip && install_uv; } || { echo "uv install failed"; exit 1; }
python3 -m uv --version
for F in job.py job.py.lock data.jsonl.gz; do
  aws s3 cp "$S3/$F" "$W/run/$F" --only-show-errors || { echo "$F not found"; WHY=no-job; exit 1; }
done
set_status "$W/run/status.json" "$R" null && put "$W/run/status.json" "$S3/status.json"
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1
WHY=interrupted
echo "$R: start $(date -u +%FT%TZ)"
cd "$W/run"
N1_STATUS_PATH="$W/run/status.json" timeout --kill-after=__KILL_AFTER_S__ __JOB_MIN__m python3 -m __RUN_ARGS__ > "$W/run/job.log" 2>&1 &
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
  if [ $((NOW - LAST)) -ge __PUSH_S__ ]; then
    put "$W/run/status.json" "$S3/status.json"
    [ -f "$W/run/partial.json" ] && put "$W/run/partial.json" "$S3/partial.json"
    LAST=$NOW
  fi
done
wait "$JOB"; RC=$?
[ "$STALLED" = 1 ] && RC=stalled
JOB=""
echo "$R: end rc=$RC $(date -u +%FT%TZ)"
for F in result.json partial.json job.log; do [ -f "$W/run/$F" ] && put "$W/run/$F" "$S3/$F"; done
put "$W/boot.log" "$S3/boot.log"
set_status "$W/run/status.json" "$R" "$RC" && put "$W/run/status.json" "$S3/status.json"
DONE=1
echo "done $(date -u +%FT%TZ)"
"""
_UD_KEYS = ("__BACKSTOP_MIN__", "__BUCKET_REGION__", "__WORKDIR__", "__RUN_ID__", "__S3_PREFIX__", "__UV_VERSION__",
            "__UV_SHA256__", "__KILL_AFTER_S__", "__JOB_MIN__", "__RUN_ARGS__", "__TICK_S__", "__STALL_S__",
            "__PUSH_S__")


def render(rid, backstop_min):
    job_min = backstop_min - JOB_PAD_MIN
    if job_min <= 0:
        raise RuntimeError("job timeout %d min is not positive" % job_min)
    subs = {"__BACKSTOP_MIN__": str(backstop_min), "__BUCKET_REGION__": F.BUCKET_REGION, "__WORKDIR__": WORKDIR,
            "__RUN_ID__": rid, "__S3_PREFIX__": s3_uri(run_key(rid)), "__UV_VERSION__": J.UV_VERSION,
            "__UV_SHA256__": J.UV_WHEEL_SHA256, "__KILL_AFTER_S__": str(KILL_AFTER_S), "__JOB_MIN__": str(job_min),
            "__RUN_ARGS__": " ".join(J.RUN_ARGS), "__TICK_S__": str(TICK_S), "__STALL_S__": str(STALL_MIN * 60),
            "__PUSH_S__": str(PUSH_S)}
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


def run_spec(k, subnet, token=None):
    """RunInstances input: on demand (no InstanceMarketOptions), 120 GB gp3 deleted on termination, terminate on
    shutdown, IMDSv2, the scoped runner role."""
    spec = {"ImageId": AMI, "InstanceType": ITYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": F.PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-n1-%d" % k}, {"Key": "Project", "Value": "flight-recorder-n1"},
                {"Key": "Stage", "Value": STAGE}]}],
            "SubnetId": subnet}
    if token is not None:
        spec["ClientToken"] = token
    return spec


def aws_guards(rid, ud_path):
    """Read-only: the instance role reaches e1/n1/<run_id>/, nothing is stored there, and RunInstances --dry-run with
    the real spec and user data answers DryRunOperation."""
    fail = []
    arn = "arn:aws:s3:::%s/%s/job.py" % (F.BUCKET, run_key(rid))
    try:
        docs = []
        prof = aws("iam", "get-instance-profile", "--instance-profile-name", F.PROFILE)
        for role in [r["RoleName"] for r in prof["InstanceProfile"]["Roles"]]:
            for name in aws("iam", "list-role-policies", "--role-name", role)["PolicyNames"]:
                docs.append(aws("iam", "get-role-policy", "--role-name", role, "--policy-name", name)["PolicyDocument"])
            for p in aws("iam", "list-attached-role-policies", "--role-name", role)["AttachedPolicies"]:
                ver = aws("iam", "get-policy", "--policy-arn", p["PolicyArn"])["Policy"]["DefaultVersionId"]
                docs.append(aws("iam", "get-policy-version", "--policy-arn", p["PolicyArn"],
                                "--version-id", ver)["PolicyVersion"]["Document"])
        for action in ("s3:GetObject", "s3:PutObject"):
            if not F.policy_allows(docs, action, arn):
                fail.append("instance role %s does not allow %s on e1/n1/%s/" % (F.PROFILE, action, rid))
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read the instance role's policies: %s" % str(e)[:300])
    rc, listing, err = s3("ls", s3_uri(run_key(rid)) + "/", "--recursive")
    if rc not in (0, 1):
        fail.append("could not list e1/n1/%s/: %s" % (rid, err.strip()[-300:]))
    elif rc == 0 and listing.strip():
        fail.append("e1/n1/%s/ already holds objects: this run id was launched before" % rid)
    tmp = Path(tempfile.mkdtemp(prefix="n1_dryrun_"))
    try:
        sp = tmp / "spec.json"
        subnet0 = next(iter(F.REGIONS[REGION]["subnets"].values()))
        sp.write_text(json.dumps(run_spec(0, subnet0, F.client_token("n1-dry-run|%s" % _utc(), REGION, subnet0))),
                      encoding="ascii")
        try:
            aws("ec2", "run-instances", "--dry-run", "--cli-input-json", "file://" + sp.as_posix(),
                "--user-data", "file://" + Path(ud_path).as_posix())
            fail.append("RunInstances --dry-run did not answer DryRunOperation")
        except RuntimeError as e:
            if F._code(e) != "DryRunOperation":
                fail.append("RunInstances --dry-run refused: %s" % str(e)[-300:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return fail


# ------------------------------------------------------------------------------------------
# instance state, hours, status
_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)")


def instance_info(rec):
    info = {"state": "unknown", "launch": None, "end": None}
    try:
        d = aws("ec2", "describe-instances", "--instance-ids", rec["instance_id"], region=rec.get("region") or REGION)
        if d is not None and d.get("Reservations") == []:
            info["state"] = "gone"
            return info
        i = d["Reservations"][0]["Instances"][0]
        info["state"] = i["State"]["Name"]
        info["launch"] = F._parse_utc(i.get("LaunchTime"))
        m = _GMT.search(i.get("StateTransitionReason") or "")
        if m and info["state"] in ENDED:
            info["end"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except RuntimeError as e:
        info["state"] = "gone" if F._code(e) == "InvalidInstanceID.NotFound" else "unknown"
    except (KeyError, IndexError, TypeError, ValueError):
        info["state"] = "unknown"
    return info


def measure(rec, info, prev, now=None):
    """{"hours", "final", "source"}: "end" from a parsed end time (exact); "bound" when ended with no end time
    (backstop + 10 min, PRESPEC 9's rule for an unknown stop time); running: launch to now, not final."""
    now = now or datetime.now(timezone.utc)
    if prev and prev.get("final"):
        return prev
    launch = info.get("launch") or F._parse_utc(rec.get("submitted_utc"))
    cap = (float(rec.get("backstop_min") or BACKSTOP_CAP_MIN) + PAD_MIN) / 60.0
    if info.get("end") is not None and launch is not None:
        return {"hours": round(max(0.0, (info["end"] - launch).total_seconds() / 3600.0), 4), "final": True,
                "source": "end"}
    if info["state"] in ENDED:
        return {"hours": round(cap, 4), "final": True, "source": "bound"}
    if launch is None or info["state"] == "unknown":
        return prev or {"hours": round(cap, 4), "final": False, "source": "unknown"}
    return {"hours": round(max(0.0, (now - launch).total_seconds() / 3600.0), 4), "final": False, "source": "running"}


def read_status(rec):
    rc, body, _ = s3("cp", s3_uri(rec["s3_key"]) + "/status.json", "-")
    if rc != 0 or not body.strip():
        return None
    try:
        d = json.loads(body)
    except ValueError:
        return "malformed"
    if not isinstance(d, dict) or d.get("run_id") != rec["run_id"]:
        return "malformed"
    st = {k: d.get(k) for k in ("run_id", "phase", "n_scored", "n_total", "stop", "rc", "ts")}
    if not all(st[k] is None or type(st[k]) is int for k in ("n_scored", "n_total")):
        return "malformed"
    if not (st["stop"] is None or isinstance(st["stop"], str)):
        return "malformed"
    return st


def prefix_names(rec):
    """Object names in an earlier launch's S3 prefix (read-only listing); empty on any failure."""
    rc, listing, _ = s3("ls", s3_uri(rec["s3_key"]) + "/")
    if rc != 0:
        return set()
    return {ln.split()[-1] for ln in listing.splitlines() if ln.strip() and not ln.strip().startswith("PRE ")}


def status_rows(recs):
    hours = load_hours()
    rows, states, statuses = [], {}, {}
    for r in [x for x in recs if x.get("instance_id")]:
        info = instance_info(r)
        hours[r["instance_id"]] = measure(r, info, hours.get(r["instance_id"]))
        st = read_status(r)
        statuses[r["run_id"]] = st if isinstance(st, dict) else {}
        states[r["instance_id"]] = info["state"]
        no_status = st is None
        st = st if isinstance(st, dict) else {"phase": None, "n_scored": None, "n_total": None, "stop": None,
                                              "rc": None}
        final = st.get("rc") is not None
        rows.append(dict(st, run_id=r["run_id"], instance_id=r["instance_id"], state=info["state"],
                         region=r.get("region") or REGION,
                         hours=hours[r["instance_id"]], final=final, lost=(not final) and info["state"] in DOWN,
                         no_status=no_status))
    if rows:
        F._write_json(INSTANCE_HOURS, hours)
    return rows, states, statuses, hours


NO_STATUS_AFTER_H = 0.5


def no_status_warning(row):
    """A running instance with no status.json 30 minutes after launch: the user data may never have run, so the boot
    timer (shutdown -h +b) may not be set and nothing would end the instance. The main session terminates it."""
    if row.get("state") == "running" and row.get("no_status") and row["hours"]["hours"] >= NO_STATUS_AFTER_H:
        return ("  WARNING %s: running %.2f h with no status.json; the boot timer may not have started. The main "
                "session terminates it now: aws ec2 terminate-instances --region %s --instance-ids %s ; then run "
                "--status again to record its hours." % (row["run_id"], row["hours"]["hours"], row.get("region") or REGION,
                                                         row["instance_id"]))
    return None


def print_status():
    recs = load_launches()
    if not recs:
        out("no N1 launch (runs/n1/launches.json)")
        return 0
    for r in recs:
        if not r.get("instance_id"):
            out("%-20s not launched (recorded so that its S3 prefix is not reused)" % r["run_id"])
    rows, _states, _st, hours = status_rows(recs)
    out("%-20s %-20s %-13s %-15s %-17s %-10s %s" % ("run", "instance", "state", "phase", "scored", "rc", "hours"))
    for r in rows:
        sc = "-" if r.get("n_scored") is None else "%d/%s" % (r["n_scored"], r.get("n_total"))
        rc = "LOST" if r["lost"] else ("-" if r.get("rc") is None else str(r["rc"]))
        h = r["hours"]
        ph = (r.get("phase") or "-") + ("(%s)" % r["stop"] if r.get("stop") else "")
        out("%-20s %-20s %-13s %-15s %-17s %-10s %.2f h (%s)" % (r["run_id"], r["instance_id"], r["state"],
                                                               ph, sc, rc, h["hours"], h["source"]))
        w = no_status_warning(r)
        if w:
            out(w)
    usd = earlier_cost(recs, hours)
    out("N1 cost so far at list price (measured hours, or backstop + 10 min where not final from an end time): USD "
        "%.2f of the USD %.0f backstop" % (usd, USD_BACKSTOP))
    return 0


# ------------------------------------------------------------------------------------------
# collect (counts only)
def result_problems(doc, rec):
    bad = [k for k, want in (("judge", B.FROZEN["JUDGE"]), ("revision", B.FROZEN["REVISION"]),
                             ("dtype", B.FROZEN["DTYPE"]), ("run_id", rec["run_id"]),
                             ("input_sha256", rec["data_sha256"]), ("job_file_sha256", rec["job_sha256"]),
                             ("template_sha256", B.FROZEN["N1_TEMPLATE_SHA256"]),
                             ("reward_judge_sha256", B.FROZEN["REWARD_JUDGE_SHA256"]), ("mode", "production"))
           if doc.get(k) != want]
    if doc.get("judge_facts") is not None and doc.get("snapshot_commit") != B.FROZEN["REVISION"]:
        bad.append("snapshot_commit")
    if doc.get("prompt_path") not in ("runtime-patch", "verbatim-copy"):
        bad.append("prompt_path")
    return bad


def coverage(doc):
    scores = doc.get("scores") or {}
    n = full = steps = 0
    for st in scores.values():
        for v in (st or {}).values():
            ok = [x for x in (v or []) if isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= x <= 1.0]
            n += len(ok)
            steps += 1
            full += int(isinstance(v, list) and len(v) == 200 and len(ok) == 200)
    return {"scored": n, "evals_full": full, "evals": steps, "runs": len(scores)}


def collect(accept_partial=False):
    why = F.same_as_commit(ANALYZE_PATH, "HEAD")
    if why:
        raise SystemExit("REFUSE: %s %s; the analysis is committed before any score reaches this machine (PRESPEC 10)"
                         % (ANALYZE_PATH, why))
    recs = [r for r in load_launches() if r.get("instance_id")]
    if not recs:
        raise SystemExit("REFUSE: no launched N1 instance")
    rec = recs[-1]
    rows, states, _st, _h = status_rows([rec])
    row = rows[0]
    if not (row["final"] or row["lost"]):
        raise SystemExit("REFUSE: %s has no final rc and its instance is %s; nothing is read before it ends"
                         % (rec["run_id"], row["state"]))
    dest = data_dir() / "results" / rec["run_id"]
    dest.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="n1_collect_"))
    try:
        got = {}
        for name in ("result.json", "partial.json", "job.log", "boot.log", "status.json"):
            rc, _, _ = s3("cp", s3_uri(rec["s3_key"]) + "/" + name, str(tmp / name))
            got[name] = rc == 0 and (tmp / name).is_file()
        for name, target in (("job.log", LOGS_DIR / (rec["run_id"] + ".log")),
                             ("boot.log", LOGS_DIR / (rec["run_id"] + ".boot.log")),
                             ("status.json", LOGS_DIR / (rec["run_id"] + ".status.json"))):
            if got[name]:      # the repository is public: 12-digit numbers (the bucket's account id) are redacted
                text = (tmp / name).read_bytes().decode("utf-8", "replace")
                target.write_text(redact(text), encoding="utf-8", newline="\n")
        out("%s rc=%s instance %s: %s" % (rec["run_id"], row.get("rc"), row["state"],
                                          "  ".join("%s %s" % (n, "ok" if v else "missing") for n, v in got.items())))
        src = "result.json" if got["result.json"] else None
        if src is None and got["partial.json"] and accept_partial:
            if states.get(rec["instance_id"]) not in ENDED:
                raise SystemExit("REFUSE: partial.json is read only once the instance is confirmed terminated")
            src = "partial.json"
        if src is None:
            raise SystemExit("REFUSE: no result.json%s" % (" (partial.json exists: --accept-partial once terminated)"
                                                          if got["partial.json"] else ""))
        raw = (tmp / src).read_bytes()
        try:
            doc = json.loads(raw)
        except ValueError:
            doc = None
        if not isinstance(doc, dict):
            raise SystemExit("REFUSE: %s is not a JSON object" % src)
        bad = result_problems(doc, rec)
        if bad:
            raise SystemExit("REFUSE: %s differs from the launch record or the PRESPEC in: %s" % (src, ", ".join(bad)))
        target = dest / src
        if target.exists() and target.read_bytes() != raw:
            raise SystemExit("REFUSE: %s exists with different bytes" % src)
        target.write_bytes(raw)
        (dest / "MANIFEST.sha256").write_text("%s  %s\n" % (hashlib.sha256(raw).hexdigest(), src), encoding="ascii",
                                              newline="\n")
        cov = coverage(doc)
        label = ("STOPPED (%s)" % str(doc.get("stopped")).split(":")[0] if doc.get("stopped") else
                 "PARTIAL" if src == "partial.json" else "COMPLETE" if doc.get("complete") else "INCOMPLETE")
        out("%s -> <data>/results/%s/%s: %s; %d of %d records scored, %d of %d evaluations fully scored, %d runs"
            % (src, rec["run_id"], src, label, cov["scored"], doc.get("n_total") or 0, cov["evals_full"],
               cov["evals"], cov["runs"]))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------
# plan / dry run / commit
def gather(input_path, recs, hours, mode):
    """-> (fail, notes, facts). Git and local files only."""
    fail, note = [], []
    fail += prespec_problems()
    note.append(prespec_note())
    sha = F.resolve("HEAD")
    if sha is None:
        return fail + ["HEAD is not a commit"], note, {}
    note.append("HEAD %s" % sha)
    raw_ps = F.blob("HEAD", PRESPEC_PATH)
    rp = region_row_problem(raw_ps.decode("utf-8", "replace") if raw_ps else "", REGION)
    if rp:
        (fail if mode == "commit" else note).append(rp)
    elif REGION != "us-east-1":
        note.append("region %s (PRESPEC section 12 names it at HEAD), AMI %s" % (REGION, AMI))
    fc = freeze_commit()
    if fc is None:
        (fail if mode == "commit" else note).append(
            "no commit reachable from HEAD holds PRESPEC.md exactly as frozen (fe187efc...): commit it unchanged first "
            "(PRESPEC freeze order step 2)")
    else:
        note.append("freeze commit %s holds PRESPEC.md exactly as frozen" % fc[:12])
    cp = committed_problems("HEAD")
    if cp:
        (fail if mode == "commit" else note).extend(("not committed: " + c) for c in cp)
    appr = _json_at_head(APPROVALS_PATH)
    root_needed = mode == "commit" and _CALLER["allow_root"]
    ap = approvals_problems(appr, need_root=root_needed)
    if F.same_as_commit(APPROVALS_PATH, "HEAD"):
        ap.append("%s %s" % (APPROVALS_PATH, F.same_as_commit(APPROVALS_PATH, "HEAD")))
    (fail if mode == "commit" else note).extend(ap)
    man_fail, in_sha = manifest_problems(input_path)
    (fail if mode in ("commit", "dry-run") or in_sha is None else note).extend(man_fail)
    earlier = earlier_cost(recs, hours)
    b = backstop_minutes(earlier)
    if b < MIN_BACKSTOP_MIN:
        fail.append("backstop %d min < %d: no launch (earlier N1 launches cost USD %.2f)" % (b, MIN_BACKSTOP_MIN,
                                                                                           earlier))
    facts = {"sha": sha, "earlier_usd": earlier, "backstop_min": b, "worst_usd": worst_usd(b), "input_sha256": in_sha,
             "committed": not cp}
    return fail, note, facts


def plan(opts, mode):
    input_path = opts.get("--input")
    recs = load_launches()
    hours = load_hours()
    rid, k = next_run_id(recs), len(recs) + 1
    out("N1 %s: %s, judge Qwen/Qwen2.5-7B-Instruct@a09a35458c70 bfloat16, %s on demand, %s, %s, S3 e1/n1/%s/"
        % (mode, rid, ITYPE, REGION, AMI, rid))
    fail, note, facts = gather(input_path, recs, hours, mode)
    if mode == "commit":
        statuses = {r["run_id"]: (read_status(r) or {}) for r in recs if r.get("instance_id")}
        states = {r["instance_id"]: instance_info(r)["state"] for r in recs if r.get("instance_id")}
        names = {r["run_id"]: prefix_names(r) for r in recs if r.get("instance_id")}
        fail += history_problems(recs, {k_: (v if isinstance(v, dict) else {}) for k_, v in statuses.items()},
                                 states, "--relaunch" in opts, names)
    elif recs:
        note.append("%d earlier launch record(s); --commit would check their status and need --relaunch" % len(recs))
    b = facts.get("backstop_min", 0)
    out("backstop: earlier N1 cost USD %.2f -> b = %d min (shutdown -h +%d at boot), job timeout %d min, worst case "
        "%d min x USD %.5f/h = USD %.2f (backstop USD %.0f; stage 1 total USD %.0f is tracked by the main session)"
        % (facts.get("earlier_usd", 0.0), b, b, b - JOB_PAD_MIN, b + PAD_MIN, HOURLY, facts.get("worst_usd", 0.0),
           USD_BACKSTOP, STAGE1_TOTAL_USD))
    job_path = prov = None
    with tempfile.TemporaryDirectory(prefix="n1_bake_") as td:
        if input_path and Path(input_path).is_file():
            try:
                chars, n = prompt_chars(input_path)
                toks = chars / 4.0
                h, usd = expected_usd(toks)
                out("expected (estimate, n1_ready section 5's model: 4 characters a token, J3's 11,014 tokens/s and "
                    "0.263 h overhead): %d prompts, about %.1f M tokens, %.2f h, USD %.2f; at half J3's throughput "
                    "%.2f h, USD %.2f" % (n, toks / 1e6, h, usd, *expected_usd(toks, tokens_per_s=5507.0)))
            except (OSError, ValueError, KeyError) as e:
                fail.append("input file unreadable: %s" % e)
            try:
                job_path, prov = B.bake("HEAD", input_path, rid, td, require_committed=facts.get("committed", False))
                out("baked (%s): commit %s, package %s, template %s, lock %s, input %s, job %s, %d rows"
                    % (prov["template_from"], prov["git_commit"][:12], prov["package_sha256"][:12],
                       prov["template_sha256"][:12], prov["lock_sha256"][:12], prov["data_sha256"][:12],
                       prov["job_sha256"][:12], prov["n_rows"]))
            except (ValueError, RuntimeError) as e:
                fail.append("bake: %s" % e)
        else:
            fail.append("no input file (--input=PATH)")
        for x in note:
            out("  note: %s" % x)
        ud = render(rid, b) if b > JOB_PAD_MIN else None
        if "--show-userdata" in opts and ud:
            out("----- user data -----\n%s-----" % ud)
        if mode == "plan":
            for f in fail:
                out("  --commit would REFUSE: %s" % f)
            out("\nPLAN: no AWS call, nothing uploaded or launched, no file written.")
            return 0
        if mode == "dry-run":
            aws_fail = []
            if ud is None:
                aws_fail.append("no user data (backstop too small)")
            else:
                udp = Path(td) / "user_data.sh"
                udp.write_text(ud, encoding="ascii", newline="\n")
                check_caller()
                if _CALLER["root"]:
                    out("  note: the caller is the account root user (accepted for a dry run; --commit needs "
                        "--allow-root and caller_root at HEAD)")
                aws_fail = aws_guards(rid, udp)
            if not aws_fail:
                out("  AWS: instance role reaches e1/n1/%s/, the prefix is empty, RunInstances --dry-run answered "
                    "DryRunOperation" % rid)
            for f in fail + aws_fail:
                out("  --commit would REFUSE: %s" % f)
            out("\nDRY RUN: read-only AWS calls and one run-instances --dry-run; nothing uploaded or launched, no "
                "launch record written.")
            return 0 if not aws_fail else 1
        # --commit: the paid launch
        if fail:
            raise SystemExit("\n".join(redact("REFUSE: %s" % f) for f in fail))
        udp = Path(td) / "user_data.sh"
        udp.write_text(ud, encoding="ascii", newline="\n")
        check_caller()
        fail = aws_guards(rid, udp)
        if fail:
            raise SystemExit("\n".join(redact("REFUSE: %s" % f) for f in fail))
        return submit(rid, k, job_path.parent, prov, facts, udp)


def acquire_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("REFUSE: runs/n1/launch.lock exists: another N1 --commit is running (delete it only if none "
                         "is)")
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))


def release_lock():
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass


def submit(rid, k, job_dir, prov, facts, udp):
    """PAID: uploads, then one run-instances through the subnets (a capacity miss tries the next subnet)."""
    recs = load_launches()
    if next_run_id(recs) != rid:
        raise SystemExit("REFUSE: runs/n1/launches.json changed while this launcher ran")
    b = facts["backstop_min"]
    rec = {"stage": STAGE, "run_id": rid, "judge": B.FROZEN["JUDGE"], "revision": B.FROZEN["REVISION"],
           "dtype": B.FROZEN["DTYPE"], "git_commit": prov["git_commit"], "package_sha256": prov["package_sha256"],
           "template_sha256": prov["template_sha256"], "lock_sha256": prov["lock_sha256"],
           "job_sha256": prov["job_sha256"], "data_sha256": prov["data_sha256"], "n_rows": prov["n_rows"],
           "prespec_sha256": PRESPEC_SHA256, "instance_id": None, "region": None, "ami": None, "instance_type": None,
           "market": "ondemand", "submitted_utc": _utc(), "s3_key": run_key(rid), "backstop_min": b,
           "job_timeout_min": b - JOB_PAD_MIN, "earlier_usd": round(facts["earlier_usd"], 4),
           "worst_usd": round(worst_usd(b), 2), "hourly_usd": HOURLY}
    assert tuple(rec) == RECORD_KEYS
    for name in ("job.py", "job.py.lock", B.DATA_NAME):
        rc, _, err = s3("cp", str(job_dir / name), s3_uri(run_key(rid)) + "/" + name)
        if rc != 0:
            raise SystemExit(redact("upload failed for %s: %s" % (name, err.strip()[-300:])))
    tmp = Path(tempfile.mkdtemp(prefix="n1_launch_"))
    inst, misses = None, []
    try:
        for az, subnet in F.REGIONS[REGION]["subnets"].items():
            sp = tmp / "spec.json"
            tok = F.client_token("n1|%s|%s" % (prov["git_commit"], rid), REGION, subnet)
            sp.write_text(json.dumps(run_spec(k, subnet, tok)), encoding="ascii")
            try:
                inst = aws("ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                           "--user-data", "file://" + Path(udp).as_posix())["Instances"][0]
                break
            except RuntimeError as e:
                code = F._code(e)
                if code not in F.CAPACITY_CODES:
                    misses.append("error: %s" % str(e)[:300])
                    break
                misses.append("%s:%s" % (az, code))
                if code == "VcpuLimitExceeded":
                    break
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if inst is None:
        F._write_json(LAUNCHES, load_launches() + [rec])
        out("NOT LAUNCHED %s: %s (recorded without an instance; the next launch uses %s)"
            % (rid, ", ".join(misses), next_run_id(load_launches())))
        return 1
    rec.update(instance_id=inst["InstanceId"], region=REGION, ami=AMI, instance_type=ITYPE)
    F._write_json(LAUNCHES, load_launches() + [rec])
    out("LAUNCHED %s on %s %s %s: backstop %d min, job timeout %d min, worst case USD %.2f"
        % (rid, inst["InstanceId"], inst.get("Placement", {}).get("AvailabilityZone", "?"), ITYPE, b,
           b - JOB_PAD_MIN, rec["worst_usd"]))
    if misses:
        out("    capacity misses before it: %s" % ", ".join(misses))
    out("launch record: runs/n1/launches.json")
    return 0


KNOWN = {"--plan", "--dry-run", "--commit", "--status", "--collect", "--accept-partial", "--input", "--show-userdata",
         "--relaunch", "--allow-root", "--region"}
VALUED = ("--input", "--region")


def parse_args(argv):
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv if a.startswith("--")}
    pos = [a for a in argv if not a.startswith("--")]
    modes = [m for m in ("--plan", "--dry-run", "--commit", "--status", "--collect") if m in opts]
    bad = [o for o in opts if (o in VALUED) != isinstance(opts[o], str)]
    if pos or set(opts) - KNOWN or bad or len(modes) != 1:
        raise SystemExit("usage: launch_n1_aws.py --plan|--dry-run|--commit --input=PATH [--show-userdata] "
                         "[--relaunch] [--allow-root] [--region=us-east-1|us-east-2] | --status | --collect [--accept-partial]")
    return modes[0][2:], opts


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    mode, opts = parse_args(argv)
    if "--region" in opts:
        if mode in ("status", "collect"):
            raise SystemExit("REFUSE: --status and --collect use each launch record's own region; drop --region")
        set_region(opts["--region"])
    _CALLER.update(arn=None, root=False, allow_root="--allow-root" in opts, paying=mode == "commit")
    if mode == "status":
        return print_status()
    if mode == "collect":
        return collect("--accept-partial" in opts)
    if mode != "commit":
        return plan(opts, mode)
    acquire_lock()
    try:
        return plan(opts, mode)
    finally:
        release_lock()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
