import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """C24 K-judge rescore of E1b on AWS EC2: one on-demand g6e.xlarge (1x L40S) in us-east-1 (or us-east-2 when the
pre-spec names it in a region row) runs the baked K-judge job, then terminates. ASCII only.

experiments/kjudge_e1b/CONTRACT.md section 8 binds this file (sections 2, 3.1, 6.3 and 9.4 too). It follows
experiments/n1_heldout_judge/launch_n1_aws.py, copied rather than imported (CONTRACT 1.3, choice D2), and imports
read-only helpers from experiments/fr1_lrspike/launch_fr1_aws.py (as F): BUCKET, ACCOUNT, BUCKET_REGION, PROFILE,
REGIONS, CAPACITY_CODES, approval_problem, policy_allows, client_token, env_problem, aws_argv, s3_argv, blob, resolve,
_code, _parse_utc and _write_json. Neither file is edited. The job comes from experiments/kjudge_e1b/bake_kjudge_job.py
(as B: B.FROZEN and B.bake), imported on first use.

MODES (every printed line goes through redact(): an ARN becomes <arn>, a run of 12 digits <acct>, an AKIA/ASIA key
id <keyid>, while instance ids stay whole; no score value is ever printed; the data SHA-256 is printed as its first 16
characters only)
  --plan      the default when no mode is given. No AWS call, nothing written: the run id, the judges, the freeze and
              commit checks against HEAD, the bake, the backstop, the job timeout, the worst case, the money already
              used, the room left and the region. --show-userdata adds the rendered user data.
  --dry-run   --plan's checks, then read-only AWS calls only: the caller (printed "root" or "iam"), the instance role's
              policies (s3:GetObject and s3:PutObject on every object of e1/kjudge/<run_id>/), head-object on J3's data
              object (ContentLength 38,400,176), an S3 listing of the run's prefix (it must be empty), a scan of
              us-east-1 and us-east-2 for instances tagged Stage=kjudge, the earlier launches' states and status.json,
              and one `ec2 run-instances --dry-run` with the real spec and user data. Nothing is uploaded or copied
              and no file is written.
  --submit    THE PAID LAUNCH (the main session runs it). Refuses unless every guard in CONTRACT 8.2 holds (listed in
              GUARDS below). Then: a server-side `aws s3 cp` of J3's data object into e1/kjudge/<run_id>/ (nothing
              is downloaded to this machine), head-object on the copy (same size and ETag as the source), uploads of
              job.py and job.py.lock, one run-instances (a try that ends in anything but a capacity code is tried
              again with the same client token, and then the token is looked up), and the launch record in
              runs/kjudge/launches.json (no account id, no ARN, the S3 location stored as its key without the
              bucket). The instance id is printed before the record is written. A run-instances outcome that can't
              be read is recorded as "unknown", never as not launched.
  --status    the tag scan (a WARNING for any instance tagged Stage=kjudge that no record names), a lookup by client
              token of every record whose run-instances outcome is unknown (written to launches.json when no
              --submit holds the lock), status.json (phase, judge, judges done, counts, stop code, rc) and the
              instance state, WARNINGs for an instance past its backstop or with a stale status.json; measured hours
              to runs/kjudge/instance_hours.json, keyed by run id.
  --collect   once the instance is confirmed terminated, and only when analyze_kjudge.py is committed at HEAD and
              unchanged: result.json and result_<key>.json (partial_<key>.json only with --accept-partial, for a judge
              with no result file) to runs/kjudge/results/<run_id>/ byte for byte, MANIFEST.sha256 beside them, and
              job.log, boot.log and status.json through redact() to runs/kjudge/logs/. Checks per CONTRACT 6.3.

GUARDS before --submit (each refuses with a reason; the local ones run before any AWS call)
  * the freeze (CONTRACT 9.4): PRESPEC.md and PRESPEC.sha256 are committed at HEAD, unchanged in the working tree,
    and the hash matches; PRESPEC.md has no DRAFT marker; every pin in its ```pins block equals the file both at HEAD
    and in the working tree (or a committed DEVIATIONS.md ```pins-deviation row);
  * every file the launch runs (EXECUTED plus every repository module this process loaded) is identical in the
    working tree and at HEAD, the commit the bake reads;
  * the bake is from that commit, not a worktree, and isn't a test bake; B.FROZEN agrees with CONTRACT 3 and 4;
  * approvals.json is committed at HEAD and unchanged; its "kjudge" cell passes approval_problem with usd 22.53;
  * the caller is in the bucket's account; a root caller needs --allow-root AND a filled "caller_root" cell (filled
    2026-12-18 with the author's words; an empty cell refuses a root caller);
  * no access keys in the environment (env_problem), and runs/kjudge/launch.lock is free;
  * no earlier K-judge instance is up or unknown, no record's run-instances outcome is unknown, and no instance
    tagged Stage=kjudge is up in us-east-1 or us-east-2 without a record; CONTRACT 2.5's relaunch rules hold
    (--relaunch, earlier launch collected, only the judges still missing are baked; rc 0, 2 and 3 count as the job's
    only with phase done);
  * the region is us-east-1, or us-east-2 when PRESPEC.md or DEVIATIONS.md at HEAD names it in a region row;
  * money (CONTRACT 8.3): S = earlier K-judge launches (measured hours from an exact end time; otherwise the larger of
    the hours measured so far and backstop + 10 min; an unknown outcome at backstop + 10 min) at USD 1.87915/h;
    b = min(720, floor(60 x (22.53 - S) / 1.87915) - 10); refuse when b is below the minimum
    for the number of judges (550, 419, 288, 157 min for 4, 3, 2, 1) or when S + (b + 10) / 60 x 1.87915 > 22.53;
  * the instance role allows get and put under the run prefix, J3's data object has 38,400,176 bytes, nothing is
    stored under the run prefix yet, and RunInstances --dry-run answers DryRunOperation.

    python -B -I experiments/kjudge_e1b/launch_kjudge_aws.py --plan [--show-userdata]
    AWS_PROFILE=default python -B -I experiments/kjudge_e1b/launch_kjudge_aws.py --dry-run [--region=us-east-2] [--relaunch]
    AWS_PROFILE=default python -B -I experiments/kjudge_e1b/launch_kjudge_aws.py --submit [--region=...] [--relaunch] [--allow-root]
    AWS_PROFILE=default python -B -I experiments/kjudge_e1b/launch_kjudge_aws.py --status
    AWS_PROFILE=default python -B -I experiments/kjudge_e1b/launch_kjudge_aws.py --collect [--accept-partial]
"""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "experiments"), str(ROOT / "experiments" / "fr1_lrspike"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import e1b_job as J  # noqa: E402  UV_VERSION, UV_WHEEL_SHA256, RUN_ARGS
import launch_fr1_aws as F  # noqa: E402  read-only reuse (see the docstring)
try:
    import bake_kjudge_job as B  # noqa: E402  B.FROZEN, B.bake (Lane B); None until that file exists
except ImportError:
    B = None

STAGE = "kjudge"
S3_ROOT = "e1/kjudge"                # under e1/: the prefix the instance role fr-e1-runner may read and write
RUNS_DIR = ROOT / "runs" / "kjudge"  # local only (.git/info/exclude lists it)
LAUNCHES = RUNS_DIR / "launches.json"
INSTANCE_HOURS = RUNS_DIR / "instance_hours.json"
LOCK = RUNS_DIR / "launch.lock"
LOGS_DIR = RUNS_DIR / "logs"
RESULTS_DIR = RUNS_DIR / "results"
WT_ROOT = ROOT                       # the working tree the commit checks read; tests point it at a fixture tree

KJ_DIR = "experiments/kjudge_e1b"
PRESPEC_PATH = KJ_DIR + "/PRESPEC.md"
PRESPEC_SHA_PATH = KJ_DIR + "/PRESPEC.sha256"
DEVIATIONS_PATH = KJ_DIR + "/DEVIATIONS.md"
APPROVALS_PATH = KJ_DIR + "/approvals.json"
ANALYZE_PATH = KJ_DIR + "/analyze_kjudge.py"
LAUNCHER_PATH = KJ_DIR + "/launch_kjudge_aws.py"
BAKE_PATH = KJ_DIR + "/bake_kjudge_job.py"
TEMPLATE_PATH = KJ_DIR + "/kjudge_job_template.py"
GATE_ITEMS_PATH = KJ_DIR + "/gate_items.json"
LOCK_PATH = "experiments/e1b_uv.lock"
# Every file the launch runs or the job embeds; each must be identical at HEAD and in the working tree (CONTRACT 8.2).
EXECUTED = (LAUNCHER_PATH, BAKE_PATH, TEMPLATE_PATH, GATE_ITEMS_PATH, ANALYZE_PATH, APPROVALS_PATH, PRESPEC_PATH,
            PRESPEC_SHA_PATH, "scripts/e1b_job.py", LOCK_PATH, "experiments/fr1_lrspike/launch_fr1_aws.py",
            "experiments/fr1_lrspike/fr1_job.py", "experiments/e1b_registry.py", "flightrecorder/__init__.py",
            "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_judge.py",
            "flightrecorder/repro/reward_testhack.py", "flightrecorder/repro/reward_codeset.py")
# Files the pin table (CONTRACT 9.2) must hold for --submit: what this launch runs.
REQUIRED_PINS = (LAUNCHER_PATH, BAKE_PATH, TEMPLATE_PATH, GATE_ITEMS_PATH, ANALYZE_PATH, "scripts/e1b_job.py",
                 LOCK_PATH, "flightrecorder/repro/reward_judge.py", "flightrecorder/repro/reward_testhack.py",
                 "flightrecorder/repro/reward_codeset.py", "experiments/fr1_lrspike/launch_fr1_aws.py")

# The judges (CONTRACT 4.1): key, repo, full revision, parameters, bytes fetched. Run order is this order.
JUDGE_TABLE = (
    ("mistral7b_v03", "mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71",
     7248023552, 14498795835),
    ("phi4_mini", "microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083",
     3836021760, 7693941682),
    ("granite33_2b", "ibm-granite/granite-3.3-2b-instruct", "707f574c62054322f6b5b04b6d075f0a8f05e0f0",
     2533539840, 5071858627),
    ("smollm2_1p7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674",
     1711376384, 3426155020),
)
ORDER = tuple(r[0] for r in JUDGE_TABLE)
JUDGES = {r[0]: {"repo": r[1], "revision": r[2], "params": r[3], "bytes": r[4]} for r in JUDGE_TABLE}
TOTAL_BYTES = 30690751164
DTYPE = "bfloat16"
STATUSES = ("complete", "incomplete", "gate_failed", "aborted")
FINAL_STATUSES = ("complete", "gate_failed")       # a judge with one of these is never scored again (CONTRACT 2.5)

# The data object (CONTRACT 3.1, 3.2): J3's, copied server-side.
SOURCE_KEY = "e1/e1b/j3/e1b_j3_qwen25_7b_a1/data.jsonl.gz"
DATA_NAME = "data.jsonl.gz"
DATA_BYTES = 38400176
DATA_SHA256 = ("b63003196f62159048e7c6e5c6c899e8194321"   # split so that no run of 12 digits sits in the source;
               "2870864f068772bb79324d9d83")              # never compared after redact()
N_COMPLETIONS = 307200
N_RUNS = 96
RUN_IDS_SHA256 = "cb0bf22fe12bbb297f103c77c74d924c59f59816829329acf0ad70b4d3907435"
LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"     # experiments/e1b_uv.lock

# The instance (CONTRACT 8.3).
REGION = "us-east-1"
AMI = "ami-00803022f231f100e"        # J3's and N1's; equals launch_fr1_aws.REGIONS["us-east-1"]["ami"]
REGIONS_ALLOWED = ("us-east-1", "us-east-2")
ITYPE = "g6e.xlarge"
VOLUME_GB = 120
PRICE_INSTANCE_H = 1.861             # AWS list, us-east-1, read 2026-12-11 (N1's PRESPEC 9)
GP3_GB_MONTH = 0.08
IPV4_H = 0.005
HOURLY = 1.87915                     # 1.861 + 120 x 0.08 / 730 + 0.005 (N1's constant, CONTRACT 8.3)
USD_LINE = 22.53                     # the stage line over every K-judge launch, timers included
BACKSTOP_CAP_MIN = 720
PAD_MIN = 10                         # time before the boot timer starts plus the shutdown
JOB_PAD_MIN = 20                     # job timeout = backstop - 20 min
HIGH_SETUP_H, HIGH_PER_JUDGE_H = 0.084, 2.184    # the design's high case: 5 min download + J3's 2.184 h per judge
PLAN_SETUP_H, J3_SCORING_H, J3_PARAMS, DOWNLOAD_BPS = 0.30, 1.88, 7.6e9, 100e6   # the design's expected case
KILL_AFTER_S, STALL_MIN, TICK_S, PUSH_S = 120, 45, 60, 300
WORKDIR = "/opt/kjudge"
USERDATA_MAX = 16384                 # EC2's limit on raw user data
DOWN = ("shutting-down", "terminated", "stopping", "stopped", "gone")
ENDED = ("terminated", "stopped", "gone")
TERMINATED = ("terminated", "gone")  # "confirmed terminated" for the collector (gone: AWS no longer lists it)
# The tag scan (--status, --dry-run, --submit): every instance tagged Stage=kjudge in these states, in both regions.
SCAN_STATES = ("pending", "running", "stopping", "stopped", "shutting-down")
# A run-instances try that ends in anything but a capacity code is tried again with the same client token (EC2 returns
# the instance it already started for that token, and starts none twice), then the token is looked up.
RUNI_TRIES, RUNI_RETRY_S = 3, 20
STALE_STATUS_H = 1.0                 # a running instance whose status.json is older than this gets a WARNING
PER_BOOT_STOP = "/var/lib/cloud/scripts/per-boot/kjudge-stop.sh"
LAUNCHER_WRITES = ("job.py", "job.py.lock", "data.jsonl.gz")     # what --submit puts under a run prefix itself
RECORD_KEYS = ("stage", "run_id", "judges", "revisions", "dtype", "git_commit", "package_sha256", "template_sha256",
               "lock_sha256", "job_sha256", "gate_items_sha256", "data_sha256", "data_source_key", "n_completions",
               "n_runs", "run_ids_sha256", "instance_id", "region", "ami", "instance_type", "market",
               "submitted_utc", "caller_kind", "s3", "backstop_min", "job_timeout_min", "plan_h", "worst_usd",
               "earlier_usd", "hourly_usd", "launch_outcome")
# launch_outcome: "launched" (run-instances returned the instance), "not_launched" (nothing reached run-instances, or
# AWS answered every try with a capacity code, or the instance was shown absent by its client token at once),
# "unknown" (run-instances was reached and its outcome couldn't be read: counted at backstop + 10 min, and every later
# launch refuses until --status settles it), "found_later" and "absent_later" (an unknown that --status settled).
OUTCOMES = ("launched", "not_launched", "unknown", "found_later", "absent_later")
PROV_KEYS = ("run_id", "judges", "git_commit", "package_sha256", "template_sha256", "lock_sha256", "job_sha256",
             "gate_items_sha256", "data_sha256", "n_rows", "worktree", "test_data")
# Redaction (CONTRACT 0 rule 7): ARNs first (they hold the account id and IAM user or role names), then any run of 12
# digits, then AKIA/ASIA key ids. Instance ids are left whole, so a terminate command printed with one stays usable
# (an id of 17 hex digits holds a run of 12 decimal digits about 2% of the time).
_ARN = re.compile(r"\barn:aws[a-zA-Z-]*:[^\s\"'<>]*")
_REDACT = (re.compile(r"\d{12}"), re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"))
_IID = re.compile(r"\b(i-[0-9a-f]{17}|i-[0-9a-f]{8})\b")
_DRAFT = re.compile(r"\bDRAFT\b")


def _redact_part(s):
    s = _ARN.sub("<arn>", s)
    s = _REDACT[0].sub("<acct>", s)
    return _REDACT[1].sub("<keyid>", s)


def redact(s):
    parts = _IID.split(str(s))          # odd positions are instance ids (the pattern's one group)
    return "".join(p if i % 2 else _redact_part(p) for i, p in enumerate(parts))


def out(msg=""):
    sys.stdout.write(redact(msg) + "\n")
    sys.stdout.flush()


def refuse(*reasons):
    raise SystemExit("\n".join(redact("REFUSE: %s" % r) for r in reasons))


def _now():
    """The current UTC time. Tests replace this function."""
    return datetime.now(timezone.utc)


def _sleep(s):
    """time.sleep. Tests replace this function."""
    time.sleep(s)


def _write_json(path, obj):
    """launch_fr1_aws._write_json (atomic, LF, ASCII). Tests replace this function."""
    F._write_json(path, obj)


def _utc():
    return _now().strftime("%Y-%m-%dT%H:%M:%SZ")


def outcome(r):
    """A launch record's launch_outcome (OUTCOMES); a record without the field is read from its instance_id."""
    oc = r.get("launch_outcome")
    if oc in OUTCOMES:
        return oc
    return "launched" if r.get("instance_id") else "not_launched"


def s3_uri(key):
    return "s3://%s/%s" % (F.BUCKET, key)


def run_key(rid):
    return "%s/%s" % (S3_ROOT, rid)


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def run_ids_sha(run_ids):
    return hashlib.sha256(("\n".join(sorted(run_ids)) + "\n").encode("ascii")).hexdigest()


def judge_subset_problem(judges):
    judges = list(judges or ())
    if not judges:
        return "no judge to score"
    it = iter(ORDER)
    if len(set(judges)) != len(judges) or not all(any(j == o for o in it) for j in judges):
        return "judges %s are not an ordered subsequence of %s" % (judges, list(ORDER))
    return None


# ------------------------------------------------------------------------------------------
# money (CONTRACT 8.3)
def backstop_minutes(earlier_usd):
    """b = min(720, floor(60 x (22.53 - S) / 1.87915) - 10)."""
    return int(min(BACKSTOP_CAP_MIN, math.floor(60.0 * (USD_LINE - earlier_usd) / HOURLY + 1e-9) - PAD_MIN))


def min_backstop_minutes(n_judges):
    """The smallest b with b - 20 >= ceil(60 x (0.084 + 2.184 n)): the design's high case for n judges."""
    return int(math.ceil(60.0 * (HIGH_SETUP_H + HIGH_PER_JUDGE_H * n_judges) - 1e-9)) + JOB_PAD_MIN


def worst_usd(b):
    return (b + PAD_MIN) / 60.0 * HOURLY


def plan_hours(judges):
    """The design's expected case (its section 6) for these judges: 0.30 h setup, J3's 1.88 h of scoring per 7.6B
    parameters, the download at 100 MB/s. An estimate for the record (plan_h), never a bound."""
    p = sum(JUDGES[k]["params"] for k in judges)
    by = sum(JUDGES[k]["bytes"] for k in judges)
    return PLAN_SETUP_H + p / J3_PARAMS * J3_SCORING_H + by / DOWNLOAD_BPS / 3600.0


def high_hours(n_judges):
    return HIGH_SETUP_H + HIGH_PER_JUDGE_H * n_judges


def earlier_cost(recs, hours):
    """USD of earlier K-judge launches at USD 1.87915 an hour. A launched instance counts its measured hours when they
    are final from an exact end time; otherwise the larger of the hours measured so far and its backstop + 10 minutes
    (the backstop is an in-memory timer that a reboot clears, so an instance can outlive it). A record whose
    run-instances outcome is unknown counts backstop + 10 minutes. Records with no instance cost nothing."""
    usd = 0.0
    for r in recs:
        cap = (float(r.get("backstop_min") or BACKSTOP_CAP_MIN) + PAD_MIN) / 60.0
        if not r.get("instance_id"):
            if outcome(r) == "unknown":
                usd += cap * HOURLY
            continue
        h = hours.get(r["run_id"]) if isinstance(hours.get(r.get("run_id")), dict) else None
        h = h if h and h.get("instance_id") == r["instance_id"] else None
        if h and h.get("final") and h.get("source") == "end":
            usd += float(h["hours"]) * HOURLY
        else:
            got = h.get("hours") if h else None
            measured = float(got) if isinstance(got, (int, float)) and not isinstance(got, bool) else 0.0
            usd += max(measured, cap) * HOURLY
    return usd


def money_problems(earlier, b, n_judges):
    fail = []
    if earlier > USD_LINE + 1e-9:        # stated outright: with b < 0 the worst-case check below can't see it
        fail.append("earlier K-judge launches already count USD %.2f, above the USD %.2f line" % (earlier, USD_LINE))
    mb = min_backstop_minutes(n_judges)
    if b < mb:
        fail.append("backstop %d min is below the minimum %d min for %d judge(s) (the design's high case %.2f h plus "
                    "the 20 min job pad); earlier K-judge launches count USD %.2f of the USD %.2f line"
                    % (b, mb, n_judges, high_hours(n_judges), earlier, USD_LINE))
    if earlier + worst_usd(b) > USD_LINE + 1e-9:
        fail.append("earlier USD %.2f + this instance's worst case USD %.2f is above the USD %.2f line"
                    % (earlier, worst_usd(b), USD_LINE))
    return fail


# ------------------------------------------------------------------------------------------
# git and files (read-only). blob/resolve/wt_read are module level so tests can replace them.
def resolve(rev):
    return F.resolve(rev)


def blob(rev, path):
    return F.blob(rev, path)


def wt_read(path):
    p = Path(WT_ROOT) / path
    return p.read_bytes() if p.is_file() else None


def same_as(path, rev):
    """None when the working-tree file equals its blob at rev (a CRLF checkout of an LF blob counts as equal); a copy
    of launch_fr1_aws.same_as_commit's rule that reads through blob() and wt_read()."""
    b = blob(rev, path)
    if b is None:
        return "not committed at %s" % rev[:12]
    wt = wt_read(path)
    if wt is None:
        return "missing from the working tree"
    return None if wt == b or wt.replace(b"\r\n", b"\n") == b else "differs from its blob at %s" % rev[:12]


_FENCE = re.compile(r"^[ ]{0,3}```[ \t]*([^\s`]*)[ \t]*$")


def fenced_blocks(text, info):
    """The bodies (lists of lines) of the ``` blocks whose info string is exactly info. Only a bare ``` closes."""
    blocks, cur, cur_info = [], None, None
    for ln in text.replace("\r\n", "\n").split("\n"):
        m = _FENCE.match(ln)
        if cur is None:
            if m:
                cur, cur_info = [], m.group(1)
            continue
        if m and m.group(1) == "":
            if cur_info == info:
                blocks.append(cur)
            cur, cur_info = None, None
            continue
        cur.append(ln)
    return blocks


def parse_pins(text):
    """PRESPEC.md's single ```pins block: {path: LF SHA-256}, problems."""
    blocks = fenced_blocks(text, "pins")
    if len(blocks) != 1:
        return {}, ["PRESPEC.md holds %d ```pins blocks, not exactly one (CONTRACT 9.2)" % len(blocks)]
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


def parse_deviations(text):
    """DEVIATIONS.md's ```pins-deviation rows: [(path, old, new, date, reason)], problems (CONTRACT 9.3)."""
    rows, fail = [], []
    for blk in fenced_blocks(text, "pins-deviation"):
        for ln in blk:
            if not ln.strip():
                continue
            m = re.fullmatch(r"PIN (\S+) ([0-9a-f]{64}) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)", ln.strip())
            ok = False
            if m:
                try:
                    datetime.strptime(m.group(4), "%Y-%m-%d")
                    ok = True
                except ValueError:
                    pass
            if ok:
                rows.append(m.groups())
            else:
                fail.append("malformed pins-deviation row: %r" % ln[:100])
    return rows, fail


def effective_pins(pins, rows):
    """Each pin after its deviation rows, in file order; a row must start from the hash in force."""
    eff, fail = dict(pins), []
    for path, old, new, _date, _why in rows:
        if path not in eff:
            fail.append("pins-deviation row for %s, which isn't pinned" % path)
        elif eff[path] != old:
            fail.append("pins-deviation row for %s starts from %s, not the pin in force %s" % (path, old[:16],
                                                                                              eff[path][:16]))
        else:
            eff[path] = new
    return eff, fail


def freeze_problems(rev):
    """CONTRACT 9.4 at rev (HEAD's sha) and in the working tree -> (fail, note)."""
    fail, note = [], []
    ps, sh = blob(rev, PRESPEC_PATH), blob(rev, PRESPEC_SHA_PATH)
    if ps is None:
        fail.append("%s is not committed at HEAD (the freeze, CONTRACT 9.1 step 3)" % PRESPEC_PATH)
    if sh is None:
        fail.append("%s is not committed at HEAD" % PRESPEC_SHA_PATH)
    for p in (PRESPEC_PATH, PRESPEC_SHA_PATH):
        why = same_as(p, rev) if blob(rev, p) is not None else None
        if why:
            fail.append("%s %s" % (p, why))
    if ps is None or sh is None:
        return fail, note
    lines = [ln for ln in sh.decode("ascii", "replace").replace("\r\n", "\n").split("\n")
             if ln.strip() and not ln.lstrip().startswith("#")]
    m = re.match(r"^([0-9a-f]{64})  PRESPEC\.md(\s|$)", lines[0]) if lines else None
    got = lf_sha(ps)
    if m is None:
        fail.append("PRESPEC.sha256 has no line '<sha256>  PRESPEC.md'")
    elif m.group(1) != got:
        fail.append("PRESPEC.md's LF SHA-256 %s is not PRESPEC.sha256's %s" % (got[:16], m.group(1)[:16]))
    else:
        note.append("PRESPEC.md at HEAD matches PRESPEC.sha256 (%s...)" % got[:16])
    text = ps.decode("utf-8", "replace")
    if _DRAFT.search(text):
        fail.append("PRESPEC.md still holds a DRAFT marker (CONTRACT 9.4)")
    pins, pf = parse_pins(text)
    fail += pf
    dev, wt_dev = blob(rev, DEVIATIONS_PATH), wt_read(DEVIATIONS_PATH)
    rows = []
    if dev is None and wt_dev is not None:
        fail.append("%s exists in the working tree but isn't committed at HEAD (its rows count only once committed)"
                    % DEVIATIONS_PATH)
    elif dev is not None:
        why = same_as(DEVIATIONS_PATH, rev)
        if why:
            fail.append("%s %s" % (DEVIATIONS_PATH, why))
        rows, df = parse_deviations(dev.decode("utf-8", "replace"))
        fail += df
        if rows:
            note.append("%s holds %d pins-deviation row(s)" % (DEVIATIONS_PATH, len(rows)))
    eff, ef = effective_pins(pins, rows)
    fail += ef
    missing = [p for p in REQUIRED_PINS if p not in eff]
    if pins and missing:
        fail.append("the pin table lacks: %s" % ", ".join(missing))
    skipped = 0
    for path, want in sorted(eff.items()):
        if path.startswith("runs/"):
            skipped += 1                 # local data the analysis checks; the launcher never opens runs/
            continue
        b = blob(rev, path)
        if b is None:
            fail.append("pinned %s is not committed at HEAD" % path)
        elif lf_sha(b) != want:
            fail.append("pinned %s at HEAD has %s, the pin is %s" % (path, lf_sha(b)[:16], want[:16]))
        w = wt_read(path)
        if w is None:
            fail.append("pinned %s is missing from the working tree" % path)
        elif lf_sha(w) != want:
            fail.append("pinned %s in the working tree has %s, the pin is %s" % (path, lf_sha(w)[:16], want[:16]))
    if pins:
        note.append("%d pin(s) checked at HEAD and in the working tree%s" % (
            len(eff) - skipped, ", %d under runs/ left to the analysis" % skipped if skipped else ""))
    return fail, note


def executed_files():
    """EXECUTED, DEVIATIONS.md when it exists, and every repository .py module this process has loaded."""
    files = set(EXECUTED)
    if blob("HEAD", DEVIATIONS_PATH) is not None or wt_read(DEVIATIONS_PATH) is not None:
        files.add(DEVIATIONS_PATH)
    root = ROOT.resolve()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not str(f).endswith(".py"):
            continue
        try:
            rel = Path(f).resolve().relative_to(root)
        except (ValueError, OSError):
            continue
        if any(p.startswith(".") or p in ("site-packages", "tests", "__pycache__") for p in rel.parts):
            continue
        files.add(rel.as_posix())
    return sorted(files)


def committed_problems(rev):
    """Every file the launch runs identical at rev and in the working tree."""
    return ["%s %s" % (p, why) for p in executed_files() for why in [same_as(p, rev)] if why]


def approvals_at(rev):
    raw = blob(rev, APPROVALS_PATH)
    try:
        return json.loads(raw.decode("utf-8")) if raw is not None else None
    except (ValueError, UnicodeDecodeError):
        return None


def approvals_problems(appr, need_root):
    """approvals.json (as read at HEAD): "kjudge" {"usd": 22.53, "words": "YYYY-MM-DD \\"<his words>\\""} and, for a
    root caller, "caller_root" {"words": ...}. Cells are checked by launch_fr1_aws.approval_problem."""
    if not isinstance(appr, dict):
        return ["%s is not committed at HEAD as a JSON object" % APPROVALS_PATH]
    fail = []
    st = appr.get("kjudge")
    if not isinstance(st, dict):
        fail.append("%s has no \"kjudge\" approval" % APPROVALS_PATH)
    else:
        why = F.approval_problem(st.get("words"))
        if why:
            fail.append("%s kjudge: the approval %s" % (APPROVALS_PATH, why))
        usd = st.get("usd")
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(float(usd) - USD_LINE) > 1e-9:
            fail.append("%s kjudge: approved USD %r is not the line %.2f" % (APPROVALS_PATH, usd, USD_LINE))
    if need_root:
        cell = appr.get("caller_root")
        why = F.approval_problem(cell.get("words")) if isinstance(cell, dict) else "is missing"
        if why:
            fail.append("%s caller_root (the author's yes to a launch as the root user) %s" % (APPROVALS_PATH, why))
    return fail


def set_region(region):
    """Point the launcher at one allowed region and its AMI from the shared table; SystemExit on any other."""
    global REGION, AMI
    if region not in REGIONS_ALLOWED:
        raise SystemExit("REFUSE: --region must be one of %s" % ", ".join(REGIONS_ALLOWED))
    REGION, AMI = region, F.REGIONS[region]["ami"]
    return REGION


def region_row_problem(rev, region=None):
    """A launch outside us-east-1 needs a line naming "region" and that region in PRESPEC.md or DEVIATIONS.md at rev."""
    region = region or REGION
    if region == "us-east-1":
        return None
    for path in (PRESPEC_PATH, DEVIATIONS_PATH):
        raw = blob(rev, path)
        if raw is None:
            continue
        for ln in raw.decode("utf-8", "replace").split("\n"):
            if re.search(r"(?i)\bregion\b", ln) and region in ln:
                return None
    return ("--region=%s needs a region row naming %s in PRESPEC.md or a committed DEVIATIONS.md at HEAD"
            % (region, region))


# ------------------------------------------------------------------------------------------
# the bake (Lane B)
def bake_module():
    global B
    if B is None:
        import bake_kjudge_job as _b
        B = _b
    return B


def _frozen_judges(j):
    """{key: (repo, revision)} from B.FROZEN["JUDGES"] as a dict keyed by judge key, or a list of dicts with "key"
    (or "judge"), or of (key, repo, revision, ...) tuples; None for any other shape."""
    got = {}
    if isinstance(j, dict):
        for k, v in j.items():
            if not isinstance(v, dict):
                return None
            got[k] = (v.get("repo"), v.get("revision"))
    elif isinstance(j, (list, tuple)):
        for v in j:
            if isinstance(v, dict):
                got[v.get("key") or v.get("judge")] = (v.get("repo"), v.get("revision"))
            elif isinstance(v, (list, tuple)) and len(v) >= 3:
                got[v[0]] = (v[1], v[2])
            else:
                return None
    else:
        return None
    return got


def frozen_problems(frozen):
    """B.FROZEN must agree with this launcher's copy of CONTRACT 3 and 4."""
    if not isinstance(frozen, dict):
        return ["B.FROZEN is not a dict"]
    fail = []
    for k, want in (("ORDER", list(ORDER)), ("DTYPE", DTYPE), ("DATA_SHA256", DATA_SHA256),
                    ("DATA_BYTES", DATA_BYTES), ("N_ROWS", N_COMPLETIONS), ("N_RUNS", N_RUNS),
                    ("RUN_IDS_SHA256", RUN_IDS_SHA256)):
        got = frozen.get(k)
        got = list(got) if isinstance(got, (list, tuple)) else got
        if got != want:
            fail.append("B.FROZEN[%r] is %r, not CONTRACT's %r" % (k, got if k != "DATA_SHA256" else str(got)[:16],
                                                                   want if k != "DATA_SHA256" else want[:16]))
    if "LOCK_SHA256" in frozen and frozen["LOCK_SHA256"] != LOCK_SHA256:
        fail.append("B.FROZEN['LOCK_SHA256'] is not %s's %s..." % (LOCK_PATH, LOCK_SHA256[:16]))
    sk = frozen.get("SOURCE_KEY")
    if sk not in (SOURCE_KEY, SOURCE_KEY.rsplit("/", 1)[0]):
        fail.append("B.FROZEN['SOURCE_KEY'] is %r, not %r" % (sk, SOURCE_KEY))
    jj = _frozen_judges(frozen.get("JUDGES"))
    if jj is None:
        fail.append("B.FROZEN['JUDGES'] has a shape this launcher can't read")
    elif jj != {k: (JUDGES[k]["repo"], JUDGES[k]["revision"]) for k in ORDER}:
        fail.append("B.FROZEN['JUDGES'] repos or revisions differ from CONTRACT 4.1")
    return fail


def prov_problems(prov, job_path, rid, judges, sha, paying):
    if not isinstance(prov, dict):
        return ["the bake returned no provenance dict"]
    fail = ["provenance lacks %s" % k for k in PROV_KEYS if k not in prov]
    if fail:
        return fail
    raw = Path(job_path).read_bytes() if job_path and Path(job_path).is_file() else None
    for k, got, want in (("run_id", prov["run_id"], rid), ("judges", list(prov["judges"] or ()), list(judges)),
                         ("git_commit", prov["git_commit"], sha), ("lock_sha256", prov["lock_sha256"], LOCK_SHA256),
                         ("data_sha256", prov["data_sha256"], DATA_SHA256), ("n_rows", prov["n_rows"], N_COMPLETIONS),
                         ("job_sha256", prov["job_sha256"],
                          hashlib.sha256(raw).hexdigest() if raw is not None else "<no job file>")):
        if got != want:
            fail.append("the bake's %s is not this launch's" % k)
    if prov["worktree"] or prov["test_data"]:
        (fail if paying else []).append("the bake is a %s bake, not one from a commit"
                                        % ("test-data" if prov["test_data"] else "worktree"))
    return fail


# ------------------------------------------------------------------------------------------
# launch records, hours, relaunch (CONTRACT 2.1, 2.5)
def load_launches():
    if not LAUNCHES.exists():
        return []
    recs = json.loads(LAUNCHES.read_text(encoding="utf-8"))
    if not isinstance(recs, list):
        raise SystemExit("REFUSE: runs/kjudge/launches.json is not a list")
    return recs


def load_hours():
    if not INSTANCE_HOURS.exists():
        return {}
    d = json.loads(INSTANCE_HOURS.read_text(encoding="utf-8"))
    return d if isinstance(d, dict) else {}


def next_run_id(recs):
    return "kjudge_e1b_a%d" % (len(recs) + 1)


NO_RELAUNCH_RC = {0: "completed (rc 0)",
                  2: "every judge failed a gate (rc 2)",
                  3: "ended with an incomplete judge (rc 3), which a rerun of the same job repeats",
                  124: "reached the job's time limit (rc 124), a frozen value",
                  137: "reached the job's time limit and was killed (rc 137), a frozen value"}
OUTSIDE_STOP_RC = ("stalled", "interrupted", 143)
JOB_ONLY_RC = (0, 2, 3)              # the job's own codes; it writes phase "done" before it returns any of them


def rc_not_the_jobs(st):
    """True when rc is 0, 2 or 3 but the phase isn't "done": then the code isn't the job's (uv exits 2 on its own
    errors, before or around the job), and the end is read as a boot-type failure."""
    st = st if isinstance(st, dict) else {}
    rc = st.get("rc")
    return type(rc) is int and rc in JOB_ONLY_RC and st.get("phase") != "done"


def relaunch_block(st, names=()):
    """Why an earlier launch's end allows no relaunch under CONTRACT 2.5, or None. st: its status.json fields; names:
    object names in its S3 prefix. rc 0, 2 and 3 carry their CONTRACT 2.4 meaning only with phase "done", because the
    job writes that phase before it returns any of them and uv's own errors also exit 2. rc 124 and 137 come from the
    timeout wrapper whatever the phase. The K-judge job writes result.json (the index) in a finally block, after an
    exception or SIGTERM too (CONTRACT 6.2), so its presence alone doesn't say the job ended on its own: it refuses
    only when the status doesn't show a stall, an outside stop or a crash (phase aborted)."""
    st = st if isinstance(st, dict) else {}
    rc = st.get("rc")
    if type(rc) is int and rc in NO_RELAUNCH_RC and not rc_not_the_jobs(st):
        return NO_RELAUNCH_RC[rc]
    if st.get("phase") == "stopped":
        return "stopped at a pre-specified check (phase stopped, stop %s)" % (st.get("stop") or "unrecorded")
    if st.get("phase") == "done":
        return "ran to the end (phase done)"
    if "result.json" in set(names or ()):
        outside = (isinstance(rc, str) and rc in OUTSIDE_STOP_RC) or (type(rc) is int and rc == 143)
        if not (outside or st.get("phase") == "aborted"):
            return ("left a result.json in its S3 prefix, and its status shows no stall, outside stop or crash "
                    "(rc %r, phase %r)" % (rc, st.get("phase")))
    return None


def collected_finals(recs):
    """From the collected results of earlier launches: {judge key: (run_id, status)} for statuses complete and
    gate_failed, the run ids not collected yet, and problems (a file that doesn't match its MANIFEST)."""
    finals, not_collected, fail = {}, [], []
    for r in [x for x in recs if x.get("instance_id")]:
        d = RESULTS_DIR / r["run_id"]
        man = d / "MANIFEST.sha256"
        if not man.is_file():
            not_collected.append(r["run_id"])
            continue
        for ln in man.read_text(encoding="ascii").splitlines():
            m = re.fullmatch(r"([0-9a-f]{64})  (result_([a-z0-9_]+)\.json)", ln.strip())
            if not m:
                continue
            p = d / m.group(2)
            raw = p.read_bytes() if p.is_file() else None
            if raw is None or hashlib.sha256(raw).hexdigest() != m.group(1):
                fail.append("collected %s/%s doesn't match its MANIFEST.sha256" % (r["run_id"], m.group(2)))
                continue
            try:
                doc = json.loads(raw)
            except ValueError:
                doc = None
            st = doc.get("status") if isinstance(doc, dict) else None
            if st in FINAL_STATUSES and m.group(3) in JUDGES:
                if m.group(3) in finals:
                    fail.append("judge %s has a final result in both %s and %s" % (m.group(3), finals[m.group(3)][0],
                                                                                  r["run_id"]))
                finals[m.group(3)] = (r["run_id"], st)
    return finals, not_collected, fail


def judges_left(finals):
    return [k for k in ORDER if k not in finals]


def unknown_problem(r):
    return ("%s's run-instances outcome is unknown: an instance tagged Name=fr-kjudge-%s may exist in %s. Run --status "
            "first: it looks the instance up by its client token and records what it finds. Until then the record "
            "counts its backstop + 10 min and no launch goes ahead" % (r["run_id"], r["run_id"].rsplit("_a", 1)[-1],
                                                                       r.get("region") or REGION))


def local_history_problems(recs, relaunch, not_collected=()):
    """The parts of CONTRACT 2.5 that need no AWS call: no unsettled run-instances outcome, --relaunch, and every
    earlier launch collected first."""
    fail = [unknown_problem(r) for r in recs if outcome(r) == "unknown" and not r.get("instance_id")]
    if any(r.get("instance_id") for r in recs) and not relaunch:
        fail.append("an earlier K-judge launch exists: a relaunch needs --relaunch, and only after a boot failure, "
                    "no capacity, a crash or a stall (CONTRACT 2.5), never to change a frozen value")
    for rid in not_collected:
        fail.append("%s hasn't been collected: run --collect (with --accept-partial if it left no result.json) "
                    "before a relaunch" % rid)
    return fail


def aws_history_problems(recs, statuses, states, names=None):
    """The parts of CONTRACT 2.5 and 8.2 read from AWS: no earlier instance up or unknown, and each earlier end allows
    a relaunch. names: {run_id: object names in its S3 prefix}."""
    fail = []
    names = names or {}
    launched = [r for r in recs if r.get("instance_id")]
    up = [r["instance_id"] for r in launched if states.get(r["instance_id"], "unknown") not in DOWN]
    if up:
        fail.append("earlier K-judge instance(s) still up or unknown: %s" % ", ".join(up))
    for r in launched:
        why = relaunch_block(statuses.get(r["run_id"]) or {}, names.get(r["run_id"], ()))
        if why:
            fail.append("%s %s: no relaunch (CONTRACT 2.5 allows one only after a boot failure, no capacity, a crash "
                        "or a stall)" % (r["run_id"], why))
    return fail


def history_problems(recs, statuses, states, relaunch, names=None, not_collected=()):
    """CONTRACT 2.5 and 8.2 as far as code can check them (both parts above)."""
    return aws_history_problems(recs, statuses, states, names) + local_history_problems(recs, relaunch, not_collected)


# ------------------------------------------------------------------------------------------
# the caller and the AWS CLI (read-only except the paid calls in submit())
_CALLER = {"arn": None, "kind": None, "allow_root": False, "paying": False}


def caller_problem(ident, allow_root, paying):
    arn = ident.get("Arn") if isinstance(ident, dict) else None
    if not isinstance(arn, str) or not arn.startswith("arn:"):
        return "sts get-caller-identity returned no ARN"
    if str(ident.get("Account")) != F.ACCOUNT:
        return "the caller's account is not the bucket's"
    if arn.endswith(":root") and paying and not allow_root:
        return ("the caller is the account root user; --submit needs --allow-root and the \"caller_root\" cell in %s "
                "at HEAD" % APPROVALS_PATH)
    return None


def sts_identity():
    """aws sts get-caller-identity as the caller profile -> dict or None. Tests replace this function."""
    r = subprocess.run(F.aws_argv(F.BUCKET_REGION, ["sts", "get-caller-identity"]), capture_output=True, text=True)
    if r.returncode != 0:
        refuse("aws sts get-caller-identity failed: %s" % (r.stderr or "").strip()[-300:])
    try:
        return json.loads(r.stdout)
    except ValueError:
        return None


def check_caller():
    """-> "root" or "iam". Refuses access keys in the environment, a foreign account, or a paying root caller
    without --allow-root. Never prints the ARN."""
    if _CALLER["arn"]:
        return _CALLER["kind"]
    why = F.env_problem()
    if why:
        refuse(why)
    ident = sts_identity()
    why = caller_problem(ident, _CALLER["allow_root"], _CALLER["paying"])
    if why:
        refuse(why)
    _CALLER["arn"] = ident["Arn"]
    _CALLER["kind"] = "root" if ident["Arn"].endswith(":root") else "iam"
    return _CALLER["kind"]


def aws(*args, region=None):
    """aws CLI in REGION (or the given region) as the caller profile -> parsed JSON (None for empty output);
    RuntimeError on failure. Tests replace this function."""
    check_caller()
    r = subprocess.run(F.aws_argv(region or REGION, list(args)), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), (r.stderr or "").strip()[-600:]))
    return json.loads(r.stdout) if r.stdout.strip() else None


def s3(*args):
    """aws s3 ... against the bucket's region -> (returncode, stdout, stderr). Tests replace this function."""
    check_caller()
    r = subprocess.run(F.s3_argv(list(args)), capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def head_object(key):
    """head-object on a key of the bucket -> (dict, None) or (None, why)."""
    try:
        d = aws("s3api", "head-object", "--bucket", F.BUCKET, "--key", key, region=F.BUCKET_REGION)
    except RuntimeError as e:
        return None, "head-object on %s failed: %s" % (key, str(e)[-300:])
    if not isinstance(d, dict) or type(d.get("ContentLength")) is not int:
        return None, "head-object on %s gave no ContentLength" % key
    return d, None


# ------------------------------------------------------------------------------------------
# user data and the launch spec
USER_DATA = r"""#!/bin/bash
shutdown -h +__BACKSTOP_MIN__      # first command: whatever fails below, the instance powers off (and terminates)
PER_BOOT="__PER_BOOT__"; mkdir -p "${PER_BOOT%/*}" && printf '#!/bin/sh\nshutdown -h now\n' > "$PER_BOOT" && chmod 0755 "$PER_BOOT"
# The timer above lives in /run, which a reboot clears, and cloud-init runs this script once per instance. The line
# above makes every later boot power off (and so terminate) when cloud-init's per-boot stage runs. On the first boot
# that stage runs before this script (Ubuntu's cloud_final_modules order), and in any other order it would run only
# after this script has ended and powered off.
# C24 K-judge instance, written by experiments/kjudge_e1b/launch_kjudge_aws.py: one job, then power off. It never
# reads job.log or a result file, so it prints no score.
set -u
export AWS_DEFAULT_REGION=__BUCKET_REGION__
export HOME="${HOME:-/root}"
W="__WORKDIR__"
R="__RUN_ID__"
S3="__S3_PREFIX__"
JUDGES="__JUDGES__"
mkdir -p "$W/run" "$W/pushed" && cd "$W" || exit 1
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; job timeout __JOB_MIN__ min; run $R; judges $JUDGES"
JOB=""; WHY=boot-failed; DONE=0

put() { aws s3 cp "$1" "$2" --only-show-errors && return 0; echo "upload failed: $2"; return 1; }

push_new() {     # push_new NAME: upload run/NAME when it exists and changed since its last upload
  local f="$W/run/$1" s="$W/pushed/$1"
  if [ -f "$f" ] && [ "$f" -nt "$s" ]; then
    touch -r "$f" "$s.tmp" && put "$f" "$S3/$1" && mv "$s.tmp" "$s"
  fi
}

push_all() {     # every 300 s: each judge's partial and result file, and the index, when changed
  for K in $JUDGES; do push_new "partial_$K.json"; push_new "result_$K.json"; done
  push_new result.json
}

final_push() {   # at the end: everything that exists, unconditionally (status.json goes last, separately)
  for K in $JUDGES; do
    for F in "result_$K.json" "partial_$K.json"; do [ -f "$W/run/$F" ] && put "$W/run/$F" "$S3/$F"; done
  done
  for F in result.json job.log; do [ -f "$W/run/$F" ] && put "$W/run/$F" "$S3/$F"; done
}

set_status() {   # set_status FILE RUN_ID RC: keeps the job's fields (CONTRACT 2.3); sets rc and ts
python3 - "$1" "$2" "$3" <<'PY'
import json, os, sys, time
path, rid, rc = sys.argv[1:4]
keep = {"phase": None, "judge": None, "judges_done": [], "n_scored": None, "n_total": None, "stop": None}
try:
    with open(path) as f:
        d = json.load(f)
    if d.get("run_id") == rid:
        keep["phase"] = d.get("phase") if isinstance(d.get("phase"), str) else None
        keep["judge"] = d.get("judge") if isinstance(d.get("judge"), str) else None
        jd = d.get("judges_done")
        keep["judges_done"] = [x for x in jd if isinstance(x, str)] if isinstance(jd, list) else []
        keep["stop"] = d.get("stop")[:40] if isinstance(d.get("stop"), str) else None
        for k in ("n_scored", "n_total"):
            keep[k] = d.get(k) if type(d.get(k)) is int else None
except Exception:
    pass
rc = None if rc == "null" else int(rc) if rc.lstrip("-").isdigit() else rc
with open(path + ".tmp", "w") as f:
    json.dump({"run_id": rid, "phase": keep["phase"], "judge": keep["judge"], "judges_done": keep["judges_done"],
               "n_scored": keep["n_scored"], "n_total": keep["n_total"], "stop": keep["stop"], "rc": rc,
               "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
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
    final_push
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
KJUDGE_STATUS_PATH="$W/run/status.json" timeout --kill-after=__KILL_AFTER_S__ __JOB_MIN__m python3 -m __RUN_ARGS__ > "$W/run/job.log" 2>&1 &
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
    push_all
    LAST=$NOW
  fi
done
wait "$JOB"; RC=$?
[ "$STALLED" = 1 ] && RC=stalled
JOB=""
echo "$R: end rc=$RC $(date -u +%FT%TZ)"
final_push
put "$W/boot.log" "$S3/boot.log"
set_status "$W/run/status.json" "$R" "$RC" && put "$W/run/status.json" "$S3/status.json"
DONE=1
echo "done $(date -u +%FT%TZ)"
"""
_UD_KEYS = ("__BACKSTOP_MIN__", "__PER_BOOT__", "__BUCKET_REGION__", "__WORKDIR__", "__RUN_ID__", "__S3_PREFIX__",
            "__JUDGES__", "__UV_VERSION__", "__UV_SHA256__", "__KILL_AFTER_S__", "__JOB_MIN__", "__RUN_ARGS__",
            "__TICK_S__", "__STALL_S__", "__PUSH_S__")


def render(run_id, backstop_min, judges):
    """The instance's user data for this run id, backstop and judges (an ordered subsequence of ORDER)."""
    why = judge_subset_problem(judges)
    if why:
        raise RuntimeError(why)
    if not re.fullmatch(r"kjudge_e1b_a[1-9][0-9]*", run_id):
        raise RuntimeError("run id %r is not kjudge_e1b_a<k>" % run_id)
    job_min = backstop_min - JOB_PAD_MIN
    if job_min <= 0:
        raise RuntimeError("job timeout %d min is not positive" % job_min)
    subs = {"__BACKSTOP_MIN__": str(backstop_min), "__PER_BOOT__": PER_BOOT_STOP,
            "__BUCKET_REGION__": F.BUCKET_REGION, "__WORKDIR__": WORKDIR,
            "__RUN_ID__": run_id, "__S3_PREFIX__": s3_uri(run_key(run_id)), "__JUDGES__": " ".join(judges),
            "__UV_VERSION__": J.UV_VERSION, "__UV_SHA256__": J.UV_WHEEL_SHA256, "__KILL_AFTER_S__": str(KILL_AFTER_S),
            "__JOB_MIN__": str(job_min), "__RUN_ARGS__": " ".join(J.RUN_ARGS), "__TICK_S__": str(TICK_S),
            "__STALL_S__": str(STALL_MIN * 60), "__PUSH_S__": str(PUSH_S)}
    assert set(subs) == set(_UD_KEYS)
    ud = USER_DATA
    for k in _UD_KEYS:
        if k not in ud:
            raise RuntimeError("user-data placeholder %s is unused" % k)
        ud = ud.replace(k, subs[k])
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    if left:
        raise RuntimeError("unsubstituted in user data: %s" % ", ".join(sorted(set(left))))
    if len(ud.encode("ascii")) > USERDATA_MAX:
        raise RuntimeError("user data is %d bytes, above EC2's %d" % (len(ud), USERDATA_MAX))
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
                {"Key": "Name", "Value": "fr-kjudge-%d" % k}, {"Key": "Project", "Value": "flight-recorder-kjudge"},
                {"Key": "Stage", "Value": STAGE}]}],
            "SubnetId": subnet}
    if token is not None:
        spec["ClientToken"] = token
    return spec


def object_names(judges):
    """What the instance reads (job.py, job.py.lock, data.jsonl.gz) and writes under its run prefix."""
    names = ["job.py", "job.py.lock", DATA_NAME, "status.json", "result.json", "job.log", "boot.log"]
    for k in judges:
        names += ["result_%s.json" % k, "partial_%s.json" % k]
    return names


def role_problems(rid, judges):
    """Read-only: the instance role's identity policies allow s3:GetObject and s3:PutObject on every object of the run
    prefix (CONTRACT 8.1); printed without the bucket."""
    fail = []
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
            miss = [n for n in object_names(judges)
                    if not F.policy_allows(docs, action, "arn:aws:s3:::%s/%s/%s" % (F.BUCKET, run_key(rid), n))]
            if miss:
                fail.append("instance role %s does not allow %s on %s/{%s}" % (F.PROFILE, action, run_key(rid),
                                                                              ",".join(miss)))
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read the instance role's policies: %s" % str(e)[:300])
    return fail


def prefix_problem(rid):
    rc, listing, err = s3("ls", s3_uri(run_key(rid)) + "/", "--recursive")
    if rc not in (0, 1):
        return "could not list %s/: %s" % (run_key(rid), (err or "").strip()[-300:])
    if rc == 0 and listing.strip():
        return "%s/ already holds objects: this run id was used before" % run_key(rid)
    return None


def source_problem():
    """J3's data object exists with CONTRACT 3.1's size -> (head dict or None, problem or None)."""
    d, why = head_object(SOURCE_KEY)
    if why:
        return None, why
    if d["ContentLength"] != DATA_BYTES:
        return d, "J3's data object has ContentLength %d, not %d" % (d["ContentLength"], DATA_BYTES)
    return d, None


def dry_run_problem(ud_path):
    tmp = Path(tempfile.mkdtemp(prefix="kjudge_dryrun_"))
    try:
        sp = tmp / "spec.json"
        subnet0 = next(iter(F.REGIONS[REGION]["subnets"].values()))
        sp.write_text(json.dumps(run_spec(0, subnet0, F.client_token("kjudge-dry-run|%s" % _utc(), REGION, subnet0))),
                      encoding="ascii")
        try:
            aws("ec2", "run-instances", "--dry-run", "--cli-input-json", "file://" + sp.as_posix(),
                "--user-data", "file://" + Path(ud_path).as_posix(), region=REGION)
            return "RunInstances --dry-run did not answer DryRunOperation"
        except RuntimeError as e:
            if F._code(e) != "DryRunOperation":
                return "RunInstances --dry-run refused: %s" % str(e)[-300:]
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def copy_problems(src, dst):
    """The server-side copy landed whole: ContentLength 38,400,176 on both and the source's ETag (a copy made by the
    same CLI with the same part size gives the same ETag)."""
    fail = []
    if dst is None:
        return ["head-object on the copy failed"]
    if dst.get("ContentLength") != DATA_BYTES or src.get("ContentLength") != DATA_BYTES:
        fail.append("the copy's ContentLength %r is not %d" % (dst.get("ContentLength"), DATA_BYTES))
    if not dst.get("ETag") or dst.get("ETag") != src.get("ETag"):
        fail.append("the copy's ETag %r is not the source's %r (the CLI's multipart part size may differ from the "
                    "one J3's upload used; the run id is recorded without an instance)" % (dst.get("ETag"),
                                                                                         src.get("ETag")))
    return fail


# ------------------------------------------------------------------------------------------
# the tag scan and the client-token lookup: no K-judge instance goes unrecorded or uncounted
def _instances_of(d):
    return [i for res in ((d or {}).get("Reservations") or []) for i in (res.get("Instances") or [])]


def terminate_cmd(region, iid):
    return "aws ec2 terminate-instances --region %s --instance-ids %s" % (region, iid)


def scan_instances():
    """Read-only: every instance tagged Stage=kjudge in SCAN_STATES, in us-east-1 and us-east-2 -> (list of
    {"instance_id", "region", "state", "name"}, problems). A region that can't be read is a problem, never a pass."""
    found, fail = [], []
    for region in REGIONS_ALLOWED:
        try:
            d = aws("ec2", "describe-instances", "--filters", "Name=tag:Stage,Values=%s" % STAGE,
                    "Name=instance-state-name,Values=%s" % ",".join(SCAN_STATES), region=region)
            for i in _instances_of(d):
                tags = {t.get("Key"): t.get("Value") for t in (i.get("Tags") or []) if isinstance(t, dict)}
                found.append({"instance_id": i["InstanceId"], "region": region, "state": i["State"]["Name"],
                              "name": tags.get("Name")})
        except (RuntimeError, KeyError, TypeError, AttributeError) as e:
            fail.append("could not list the instances tagged Stage=%s in %s: %s" % (STAGE, region, str(e)[:300]))
    return found, fail


def unrecorded(recs, found):
    known = {r.get("instance_id") for r in recs if r.get("instance_id")}
    return [x for x in found if x["instance_id"] not in known]


def unrecorded_problems(recs, found):
    return ["instance %s (%s, %s, Name=%s) is tagged Stage=%s but no launch record names it. The main session "
            "terminates it (%s) before any launch; if it's a launch whose record failed to write, the main session "
            "decides whether to add that record by hand" % (x["instance_id"], x["region"], x["state"], x["name"], STAGE,
                                                            terminate_cmd(x["region"], x["instance_id"]))
            for x in unrecorded(recs, found)]


def record_tokens(rec, region):
    """The client tokens a launch record's run-instances used, one per subnet of its region (choice C17's seed)."""
    seed = "kjudge|%s|%s" % (rec.get("git_commit"), rec["run_id"])
    return [F.client_token(seed, region, s) for s in F.REGIONS[region]["subnets"].values()]


def lookup_by_token(region, tokens):
    """Read-only: the instances started with any of these client tokens -> (list, None) or (None, why)."""
    try:
        d = aws("ec2", "describe-instances", "--filters", "Name=client-token,Values=%s" % ",".join(tokens),
                region=region)
        insts = _instances_of(d)
        if not all(isinstance(i.get("InstanceId"), str) for i in insts):
            raise TypeError("an instance without an InstanceId")
        return insts, None
    except (RuntimeError, KeyError, TypeError, AttributeError) as e:
        return None, "describe-instances by client token in %s failed: %s" % (region, str(e)[:300])


def prefix_listing(rec):
    """Object names in a run prefix -> (set, None) or (None, why). aws s3 ls exits 1 on an empty prefix."""
    rc, listing, err = s3("ls", s3_uri(rec["s3"]) + "/")
    if rc not in (0, 1):
        return None, "could not list %s/: %s" % (rec["s3"], (err or "").strip()[-300:])
    if rc == 1:
        return set(), None
    return {ln.split()[-1] for ln in (listing or "").splitlines()
            if ln.strip() and not ln.strip().startswith("PRE ")}, None


def resolve_unknown(rec):
    """An unknown run-instances outcome, looked up (read-only) -> ("found", instance dict, note) when an instance
    carries one of the launch's client tokens; ("absent", None, note) when AWS answers that none does and the run
    prefix holds only what the launcher wrote; ("unknown", None, why) otherwise. EC2 lists a terminated instance for
    about an hour, so an instance that ran and ended earlier is caught by what it left in the prefix (status.json,
    boot.log and the rest), and then the outcome stays unknown."""
    region = rec.get("region") or REGION
    if region not in F.REGIONS:
        return "unknown", None, "the record's region %r isn't in launch_fr1_aws.REGIONS" % region
    insts, why = lookup_by_token(region, record_tokens(rec, region))
    if why:
        return "unknown", None, why
    if len(insts) > 1:
        return "unknown", None, "%d instances carry this launch's client tokens: %s" % (
            len(insts), ", ".join(i["InstanceId"] for i in insts))
    if insts:
        return "found", insts[0], "instance %s carries this launch's client token" % insts[0]["InstanceId"]
    names, why = prefix_listing(rec)
    if why:
        return "unknown", None, why
    ran = sorted(n for n in names if n not in LAUNCHER_WRITES)
    if ran:
        return "unknown", None, ("AWS lists no instance with its client token, but its prefix holds %s, which only an "
                                 "instance writes: one ran, and its hours can't be measured any more" % ", ".join(ran))
    return "absent", None, ("AWS lists no instance with its client token, and its prefix holds only what the launcher "
                            "wrote")


def settle_unknowns(recs):
    """Looks up every record whose run-instances outcome is unknown and updates it in recs: found -> instance_id,
    region, ami, instance_type and launch_outcome "found_later"; absent -> launch_outcome "absent_later".
    -> (lines to print, whether anything changed). The caller writes launches.json."""
    lines, changed = [], False
    for r in recs:
        if outcome(r) != "unknown" or r.get("instance_id"):
            continue
        kind, inst, why = resolve_unknown(r)
        region = r.get("region") or REGION
        if kind == "found":
            r.update(instance_id=inst["InstanceId"], region=region,
                     ami=inst.get("ImageId") or F.REGIONS[region]["ami"],
                     instance_type=inst.get("InstanceType") or ITYPE, launch_outcome="found_later")
            lines.append("  %s: run-instances outcome settled: FOUND %s in %s (%s): %s. It's a launched record now: "
                         "--status measures it, and a relaunch needs --relaunch and --collect first" % (
                             r["run_id"], inst["InstanceId"], region, (inst.get("State") or {}).get("Name"), why))
            changed = True
        elif kind == "absent":
            r["launch_outcome"] = "absent_later"
            lines.append("  %s: run-instances outcome settled: NOT LAUNCHED (%s)" % (r["run_id"], why))
            changed = True
        else:
            lines.append("  %s: run-instances outcome still UNKNOWN: %s" % (r["run_id"], why))
    return lines, changed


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
    """{"instance_id", "hours", "final", "source"}: "end" from a parsed end time (exact); "bound" when ended with no end
    time (backstop + 10 min); running: launch to now, not final."""
    now = now or _now()
    iid = rec["instance_id"]
    if prev and prev.get("final") and prev.get("instance_id") == iid:
        return prev
    launch = info.get("launch") or F._parse_utc(rec.get("submitted_utc"))
    cap = (float(rec.get("backstop_min") or BACKSTOP_CAP_MIN) + PAD_MIN) / 60.0
    if info.get("end") is not None and launch is not None:
        return {"instance_id": iid, "hours": round(max(0.0, (info["end"] - launch).total_seconds() / 3600.0), 4),
                "final": True, "source": "end"}
    if info["state"] in ENDED:
        return {"instance_id": iid, "hours": round(cap, 4), "final": True, "source": "bound"}
    if launch is None or info["state"] == "unknown":
        if prev and prev.get("instance_id") == iid:
            return prev
        return {"instance_id": iid, "hours": round(cap, 4), "final": False, "source": "unknown"}
    return {"instance_id": iid, "hours": round(max(0.0, (now - launch).total_seconds() / 3600.0), 4), "final": False,
            "source": "running"}


STATUS_KEYS = ("run_id", "phase", "judge", "judges_done", "n_scored", "n_total", "stop", "rc", "ts")


def read_status(rec):
    rc, body, _ = s3("cp", s3_uri(rec["s3"]) + "/status.json", "-")
    if rc != 0 or not (body or "").strip():
        return None
    try:
        d = json.loads(body)
    except ValueError:
        return "malformed"
    if not isinstance(d, dict) or d.get("run_id") != rec["run_id"]:
        return "malformed"
    st = {k: d.get(k) for k in STATUS_KEYS}
    if not all(st[k] is None or type(st[k]) is int for k in ("n_scored", "n_total")):
        return "malformed"
    if not (st["stop"] is None or isinstance(st["stop"], str)) or not (st["judge"] is None or
                                                                       isinstance(st["judge"], str)):
        return "malformed"
    if not isinstance(st["judges_done"], list):
        st["judges_done"] = []
    return st


def prefix_names(rec):
    """Object names in an earlier launch's S3 prefix (read-only listing); empty on any failure."""
    rc, listing, _ = s3("ls", s3_uri(rec["s3"]) + "/")
    if rc != 0:
        return set()
    return {ln.split()[-1] for ln in (listing or "").splitlines() if ln.strip() and not ln.strip().startswith("PRE ")}


def status_rows(recs, write=True):
    hours = load_hours()
    rows, states, statuses = [], {}, {}
    for r in [x for x in recs if x.get("instance_id")]:
        info = instance_info(r)
        hours[r["run_id"]] = measure(r, info, hours.get(r["run_id"]))
        st = read_status(r)
        statuses[r["run_id"]] = st if isinstance(st, dict) else {}
        states[r["instance_id"]] = info["state"]
        no_status = st is None
        st = st if isinstance(st, dict) else {k: None for k in STATUS_KEYS}
        final = st.get("rc") is not None
        rows.append(dict(st, run_id=r["run_id"], instance_id=r["instance_id"], state=info["state"],
                         region=r.get("region") or REGION, hours=hours[r["run_id"]], final=final,
                         lost=(not final) and info["state"] in DOWN, no_status=no_status,
                         backstop_min=r.get("backstop_min")))
    if rows and write:
        _write_json(INSTANCE_HOURS, hours)
    return rows, states, statuses, hours


NO_STATUS_AFTER_H = 0.5


def no_status_warning(row):
    """A running instance with no status.json 30 minutes after launch: the user data may never have run, so the boot
    timer may not be set. The main session terminates it."""
    if row.get("state") == "running" and row.get("no_status") and row["hours"]["hours"] >= NO_STATUS_AFTER_H:
        return ("  WARNING %s: running %.2f h with no status.json; the boot timer may not have started. The main "
                "session terminates it now: %s ; then run --status again to record its hours."
                % (row["run_id"], row["hours"]["hours"], terminate_cmd(row.get("region") or REGION,
                                                                        row["instance_id"])))
    return None


def overrun_warning(row):
    """An instance still up past its backstop + 10 minutes: its in-memory shutdown timer is gone (a reboot clears it),
    so nothing on the instance bounds its cost any more."""
    h = row.get("hours") or {}
    cap = (float(row.get("backstop_min") or BACKSTOP_CAP_MIN) + PAD_MIN) / 60.0
    got = h.get("hours")
    if (row.get("state") in ("pending", "running") and h.get("source") == "running"
            and isinstance(got, (int, float)) and got > cap):
        return ("  WARNING %s: up %.2f h, past its backstop of %s min + 10 (%.2f h), at USD %.5f an hour: its shutdown "
                "timer is gone (a reboot clears it). The main session terminates it now: %s ; then run --status again "
                "to record its hours." % (row["run_id"], got, row.get("backstop_min"), cap, HOURLY,
                                          terminate_cmd(row.get("region") or REGION, row["instance_id"])))
    return None


def stale_status_warning(row):
    """A running instance whose status.json is more than STALE_STATUS_H old: the job writes it every minute and the
    user data pushes it every 300 s, so the job, its pushes and maybe the boot timer are gone (after a reboot the old
    status.json is still there, so no_status_warning stays silent)."""
    if row.get("state") != "running" or row.get("no_status") or not isinstance(row.get("ts"), str):
        return None
    ts = F._parse_utc(row["ts"])
    if ts is None:
        return None
    age = (_now() - ts).total_seconds() / 3600.0
    if age <= STALE_STATUS_H:
        return None
    return ("  WARNING %s: running, but its status.json was last written %.2f h ago (%s): the job, its pushes and "
            "maybe its timer are gone (a reboot clears the timer). The main session checks it and terminates it if "
            "it's idle: %s ; then run --status again." % (row["run_id"], age, row["ts"],
                                                          terminate_cmd(row.get("region") or REGION,
                                                                        row["instance_id"])))


def rc_note(row):
    if rc_not_the_jobs(row):
        return ("  NOTE %s: rc %s came with phase %s, not done, so it isn't the job's own code (the job writes phase "
                "done before it returns 0, 2 or 3, and uv exits 2 on its own errors). It's read as a boot-type "
                "failure, which allows a relaunch (CONTRACT 2.5)." % (row["run_id"], row.get("rc"), row.get("phase")))
    return None


def row_warnings(row):
    return [w for w in (no_status_warning(row), stale_status_warning(row), overrun_warning(row), rc_note(row)) if w]


def print_status():
    recs = load_launches()
    found, scan_fail = scan_instances()
    lines, changed = settle_unknowns(recs)
    if changed:
        if LOCK.exists():
            lines.append("  note: runs/kjudge/launch.lock exists (a --submit is running), so this wasn't written to "
                         "runs/kjudge/launches.json; run --status again once it ends")
        else:
            _write_json(LAUNCHES, recs)
            lines.append("  written to runs/kjudge/launches.json")
    if not recs and not found and not scan_fail:
        out("no K-judge launch (runs/kjudge/launches.json), and no instance tagged Stage=%s in %s"
            % (STAGE, " or ".join(REGIONS_ALLOWED)))
        return 0
    for ln in lines:
        out(ln)
    for r in recs:
        if r.get("instance_id"):
            continue
        oc = outcome(r)
        if oc == "unknown":
            out("%-18s run-instances outcome UNKNOWN: counted at its backstop + 10 min (%s min) and every launch "
                "refuses until it's settled" % (r["run_id"], (r.get("backstop_min") or BACKSTOP_CAP_MIN) + PAD_MIN))
        elif oc == "absent_later":
            out("%-18s not launched (shown by its client token after an unknown outcome; recorded so that its S3 "
                "prefix is never reused)" % r["run_id"])
        else:
            out("%-18s not launched (recorded so that its S3 prefix is never reused)" % r["run_id"])
    rows, _states, _st, hours = status_rows(recs)
    if rows:
        out("%-18s %-20s %-13s %-22s %-14s %-6s %-15s %-12s %s" % ("run", "instance", "state", "phase", "judge",
                                                                  "done", "scored", "rc", "hours"))
    for r in rows:
        sc = "-" if r.get("n_scored") is None else "%d/%s" % (r["n_scored"], r.get("n_total"))
        rc = "LOST" if r["lost"] else ("-" if r.get("rc") is None else str(r["rc"]) + ("*" if rc_not_the_jobs(r)
                                                                                      else ""))
        ph = (r.get("phase") or "-") + ("(%s)" % r["stop"] if r.get("stop") else "")
        done = "%d" % len(r.get("judges_done") or [])
        h = r["hours"]
        out("%-18s %-20s %-13s %-22s %-14s %-6s %-15s %-12s %.2f h (%s)" % (
            r["run_id"], r["instance_id"], r["state"], ph, r.get("judge") or "-", done, sc, rc, h["hours"],
            h["source"]))
        for w in row_warnings(r):
            out(w)
    for p in unrecorded_problems(recs, found):
        out("  WARNING: " + p)
    for p in scan_fail:
        out("  WARNING: " + p + "; an instance there can't be ruled out")
    usd = earlier_cost(recs, hours)
    out("K-judge cost so far at list price (measured hours from an exact end time; otherwise the larger of the hours "
        "measured so far and backstop + 10 min; an unknown outcome at backstop + 10 min): USD %.2f of the USD %.2f "
        "line" % (usd, USD_LINE))
    return 0


# ------------------------------------------------------------------------------------------
# collect (CONTRACT 2.6, 6.3): counts only, never a score
def result_problems(doc, rec):
    """The fields of one result_<key>.json (or partial_<key>.json) that differ from CONTRACT 4.1, 3.1 and the launch
    record. Identity fields are checked for every status; snapshots and the runs table are checked whenever present,
    and must be present for status complete."""
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    key = doc.get("judge")
    if key not in JUDGES or key not in (rec.get("judges") or ()):
        return ["judge"]
    j = JUDGES[key]
    bad = [k for k, want in (("format", "kjudge_judge_result v1"), ("repo", j["repo"]), ("revision", j["revision"]),
                             ("dtype", DTYPE), ("run_id", rec["run_id"]), ("stage", STAGE),
                             ("job_file_sha256", rec["job_sha256"]), ("data_sha256", DATA_SHA256),
                             ("gate_items_sha256", rec["gate_items_sha256"]), ("mode", "e1b"))
           if doc.get(k) != want]
    status = doc.get("status")
    if status not in STATUSES:
        bad.append("status")
    snaps = doc.get("snapshots")
    if snaps:
        if snaps != {j["repo"]: j["revision"]}:
            bad.append("snapshots")
    elif status == "complete":
        bad.append("snapshots")
    runs = doc.get("runs")
    if runs:
        if not isinstance(runs, dict) or len(runs) != N_RUNS or run_ids_sha(runs) != RUN_IDS_SHA256:
            bad.append("runs")
    elif status == "complete":
        bad.append("runs")
    if status == "complete" and not (doc.get("complete") is True and doc.get("n_scored") == N_COMPLETIONS
                                     and doc.get("n_total") == N_COMPLETIONS):
        bad.append("complete")
    return bad


def index_problems(idx, rec):
    """result.json (the index, CONTRACT 6.2) against the launch record."""
    if not isinstance(idx, dict):
        return ["not a JSON object"]
    bad = [k for k, want in (("format", "kjudge_result_index v1"), ("run_id", rec["run_id"]), ("stage", STAGE),
                             ("job_file_sha256", rec["job_sha256"]), ("data_sha256", DATA_SHA256),
                             ("gate_items_sha256", rec["gate_items_sha256"])) if idx.get(k) != want]
    js = idx.get("judges")
    if not isinstance(js, list) or not all(isinstance(e, dict) for e in js):
        return bad + ["judges"]
    keys = [e.get("judge") for e in js]
    if judge_subset_problem(keys) and keys:
        bad.append("judges")
    elif not set(keys) <= set(rec.get("judges") or ()):
        bad.append("judges")
    for e in js:
        k = e.get("judge")
        if k in JUDGES and (e.get("repo") != JUDGES[k]["repo"] or e.get("revision") != JUDGES[k]["revision"]):
            bad.append("judges[%s]" % k)
    return bad


def _index_entry(idx, key):
    for e in (idx or {}).get("judges") or []:
        if isinstance(e, dict) and e.get("judge") == key:
            return e
    return None


def _forbidden_text(raw):
    return b"fr-deploy" in raw or b"arn:aws" in raw


def _gates_line(doc):
    g = doc.get("gates") if isinstance(doc.get("gates"), dict) else {}
    return " ".join("%s=%s" % (n, (g.get(n) or {}).get("pass") if isinstance(g.get(n), dict) else None)
                    for n in ("G1", "G2", "G3"))


def collect(accept_partial=False):
    why = same_as(ANALYZE_PATH, "HEAD")
    if why:
        refuse("%s %s; the analysis is committed before any score reaches this machine" % (ANALYZE_PATH, why))
    recs = [r for r in load_launches() if r.get("instance_id")]
    if not recs:
        refuse("no launched K-judge instance")
    rec = recs[-1]
    rid = rec["run_id"]
    rows, _states, _st, _h = status_rows([rec])
    row = rows[0]
    if row["state"] not in TERMINATED:
        refuse("%s's instance is %s; the collector reads nothing before the instance is confirmed terminated"
               % (rid, row["state"]))
    names = ["result.json"] + ["result_%s.json" % k for k in rec["judges"]] + ["partial_%s.json" % k
                                                                              for k in rec["judges"]]
    tmp = Path(tempfile.mkdtemp(prefix="kjudge_collect_"))
    try:
        got = {}
        for name in names + ["job.log", "boot.log", "status.json"]:
            rc, _, _ = s3("cp", s3_uri(rec["s3"]) + "/" + name, str(tmp / name))
            got[name] = rc == 0 and (tmp / name).is_file()
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        for name, target in (("job.log", LOGS_DIR / (rid + ".log")), ("boot.log", LOGS_DIR / (rid + ".boot.log")),
                             ("status.json", LOGS_DIR / (rid + ".status.json"))):
            if got[name]:      # the repository is public: 12-digit numbers (the bucket's account id) are redacted
                text = (tmp / name).read_bytes().decode("utf-8", "replace")
                target.write_text(redact(text), encoding="utf-8", newline="\n")
        out("%s rc=%s instance %s: %s" % (rid, row.get("rc"), row["state"],
                                          "  ".join("%s %s" % (n, "ok" if got[n] else "missing")
                                                    for n in names + ["job.log", "boot.log", "status.json"])))
        raw = {n: (tmp / n).read_bytes() for n in names if got[n]}
        bad_text = [n for n, b in raw.items() if _forbidden_text(b)]
        if bad_text:
            refuse("%s hold the text fr-deploy or arn:aws; nothing collected" % ", ".join(bad_text))
        idx = None
        if "result.json" in raw:
            try:
                idx = json.loads(raw["result.json"])
            except ValueError:
                refuse("result.json is not JSON")
            bad = index_problems(idx, rec)
            if bad:
                refuse("result.json differs from the launch record or CONTRACT 6.2 in: %s" % ", ".join(bad))
        elif not accept_partial:
            refuse("no result.json (the index)%s" % ("; --accept-partial collects what exists" if raw else ""))
        keep, labels = {}, []
        for k in rec["judges"]:
            rn, pn = "result_%s.json" % k, "partial_%s.json" % k
            entry = _index_entry(idx, k)
            if rn in raw:
                try:
                    doc = json.loads(raw[rn])
                except ValueError:
                    doc = None
                bad = result_problems(doc, rec)
                if bad:
                    refuse("%s differs from CONTRACT 6.3 or the launch record in: %s" % (rn, ", ".join(bad)))
                if doc.get("judge") != k:
                    refuse("%s holds judge %r" % (rn, doc.get("judge")))
                if idx is not None and (entry is None or entry.get("sha256") != hashlib.sha256(raw[rn]).hexdigest()):
                    refuse("%s's SHA-256 is not the index's entry" % rn)
                keep[rn] = raw[rn]
                labels.append((k, str(doc.get("status")).upper(), doc))
            else:
                if entry is not None and entry.get("sha256"):
                    refuse("the index lists %s with a SHA-256, but the file is missing" % rn)
                if accept_partial and pn in raw:
                    try:
                        doc = json.loads(raw[pn])
                    except ValueError:
                        doc = None
                    bad = result_problems(doc, rec)
                    if not bad and (doc.get("partial") is not True or doc.get("judge") != k):
                        bad = ["partial"]
                    if bad:
                        refuse("%s differs from CONTRACT 6.3 or the launch record in: %s" % (pn, ", ".join(bad)))
                    keep[pn] = raw[pn]
                    labels.append((k, "PARTIAL", doc))
                else:
                    labels.append((k, "MISSING", None))
        if idx is not None:
            keep["result.json"] = raw["result.json"]
        dest = RESULTS_DIR / rid
        for n, b in keep.items():
            t = dest / n
            if t.exists() and t.read_bytes() != b:
                refuse("%s/%s exists with different bytes" % (rid, n))
        manifest = "".join("%s  %s\n" % (hashlib.sha256(keep[n]).hexdigest(), n) for n in sorted(keep))
        mp = dest / "MANIFEST.sha256"
        if mp.exists() and mp.read_text(encoding="ascii") != manifest:
            refuse("%s/MANIFEST.sha256 exists and lists other files or bytes" % rid)
        dest.mkdir(parents=True, exist_ok=True)
        for n, b in keep.items():
            (dest / n).write_bytes(b)
        mp.write_text(manifest, encoding="ascii", newline="\n")
        for k, label, doc in labels:
            if doc is None:
                out("  %-14s %s" % (k, label))
            else:
                out("  %-14s %-12s %s; %s of %s E1b completions scored; complete=%s" % (
                    k, label, _gates_line(doc), doc.get("n_scored"), doc.get("n_total"), doc.get("complete")))
        out("collected %d file(s) to runs/kjudge/results/%s/ with MANIFEST.sha256%s" % (
            len(keep), rid, "" if keep else " (nothing scored: the manifest is empty)"))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------
# plan / dry run / submit
def gather(mode, relaunch):
    """Local checks only (git and files, no AWS call) -> dict. "would" lists what --submit would refuse on."""
    g = {"would": [], "note": []}
    recs = load_launches()
    hours = load_hours()
    g.update(recs=recs, hours=hours, rid=next_run_id(recs), k=len(recs) + 1)
    sha = resolve("HEAD")
    if sha is None:
        g["would"].append("HEAD is not a commit")
        g.update(sha=None, judges=list(ORDER), earlier=0.0, b=backstop_minutes(0.0), finals={}, not_collected=[],
                 appr=None)
        return g
    g["sha"] = sha
    g["note"].append("HEAD %s" % sha)
    fp, fn = freeze_problems(sha)
    g["would"] += fp
    g["note"] += fn
    g["would"] += ["not identical at HEAD: " + c for c in committed_problems(sha)
                   if c.split(" ")[0] not in (PRESPEC_PATH, PRESPEC_SHA_PATH)]     # the freeze check names those
    appr = approvals_at(sha)
    g["appr"] = appr
    g["would"] += approvals_problems(appr, need_root=False)
    why = same_as(APPROVALS_PATH, sha) if appr is not None else None
    if why:
        g["would"].append("%s %s" % (APPROVALS_PATH, why))
    rp = region_row_problem(sha)
    if rp:
        g["would"].append(rp)
    elif REGION != "us-east-1":
        g["note"].append("region %s is named in a region row at HEAD; AMI %s; the price basis is us-east-1's list "
                         "price (N1 read us-east-2's g6e.xlarge at the same USD 1.861 on 2026-12-12)" % (REGION, AMI))
    why = F.env_problem()
    if why:
        g["would"].append(why)
    if LOCK.exists() and mode != "submit":          # --submit holds it itself (acquire_lock in main)
        g["would"].append("runs/kjudge/launch.lock exists: another K-judge --submit is running (delete it only if "
                          "none is)")
    try:
        g["would"] += frozen_problems(bake_module().FROZEN)
    except Exception as e:             # an import or attribute error in Lane B's file is reported, not raised
        g["would"].append("bake_kjudge_job.py can't be used: %s: %s" % (type(e).__name__, str(e)[:200]))
    finals, not_collected, ff = collected_finals(recs)
    g["would"] += ff
    g["finals"], g["not_collected"] = finals, not_collected
    judges = judges_left(finals)
    g["judges"] = judges or []
    if not judges:
        g["would"].append("every judge has a collected final result (complete or gate_failed): nothing to score")
    launched = [r for r in recs if r.get("instance_id")]
    if launched and mode == "plan":
        g["note"].append("%d earlier launched record(s); --dry-run and --submit read their state and status"
                         % len(launched))
    g["would"] += local_history_problems(recs, relaunch, not_collected)
    g["earlier"] = earlier_cost(recs, hours)
    g["b"] = backstop_minutes(g["earlier"])
    if judges and mode == "plan":       # --dry-run and --submit check money after measuring earlier instances
        g["would"] += money_problems(g["earlier"], g["b"], len(judges))
        if launched:
            g["note"].append("money counts earlier instances from runs/kjudge/instance_hours.json (backstop + 10 "
                             "min where not measured from an end time); --dry-run and --submit measure them first")
    return g


def bake_into(g, td, paying):
    """B.bake at HEAD for this launch's judges into td -> (job_path, prov, lock_path) or Nones; problems to g."""
    try:
        job_path, prov = bake_module().bake(g["sha"], g["rid"], td, judges=list(g["judges"]))
        job_path = Path(job_path)
    except BaseException as e:       # noqa: B036  a refusal (SystemExit) or error inside the bake is reported
        if isinstance(e, KeyboardInterrupt):
            raise
        g["would"].append("bake: %s: %s" % (type(e).__name__, str(e)[:300]))
        return None, None, None
    pp = prov_problems(prov, job_path, g["rid"], g["judges"], g["sha"], paying)
    g["would"] += pp
    if isinstance(prov, dict) and (prov.get("worktree") or prov.get("test_data")) and not paying:
        g["note"].append("the bake is a %s bake: --submit refuses it" % ("test-data" if prov.get("test_data")
                                                                         else "worktree"))
    lock = blob(g["sha"], LOCK_PATH)
    if lock is None or hashlib.sha256(lock).hexdigest() != LOCK_SHA256:
        g["would"].append("%s at HEAD doesn't have SHA-256 %s..." % (LOCK_PATH, LOCK_SHA256[:16]))
        return job_path, prov, None
    lock_path = job_path.parent / "job.py.lock"
    if lock_path.exists():
        if lock_path.read_bytes() != lock:
            g["would"].append("the bake's job.py.lock is not %s at HEAD" % LOCK_PATH)
    else:
        lock_path.write_bytes(lock)
    return job_path, prov, lock_path


def print_money(g):
    n = len(g["judges"])
    b = g["b"]
    out("money: earlier K-judge launches USD %.2f; room USD %.2f of the USD %.2f line -> b = %d min (shutdown -h +%d "
        "at boot), job timeout %d min, worst case %d min x USD %.5f/h = USD %.2f; minimum b for %d judge(s) %d min"
        % (g["earlier"], USD_LINE - g["earlier"], USD_LINE, b, b, b - JOB_PAD_MIN, b + PAD_MIN, HOURLY, worst_usd(b),
           n, min_backstop_minutes(n) if n else 0))
    if n:
        out("hours (design figures, not bounds): expected %.2f h (USD %.2f), high case %.2f h (USD %.2f)"
            % (plan_hours(g["judges"]), plan_hours(g["judges"]) * HOURLY, high_hours(n), high_hours(n) * HOURLY))


def plan(opts, mode):
    paying = mode == "submit"
    relaunch = "--relaunch" in opts
    g = gather(mode, relaunch)
    rid = g["rid"]
    out("K-judge %s: %s, judges %s, %s on demand, %s, %s, S3 %s/" % (mode, rid, " ".join(g["judges"]) or "-", ITYPE,
                                                                   REGION, AMI, run_key(rid)))
    if g.get("finals"):
        out("  already final (collected): %s" % ", ".join("%s (%s, %s)" % (k, v[1], v[0])
                                                          for k, v in sorted(g["finals"].items())))
    if paying and g["would"]:
        refuse(*g["would"])          # every local guard before any AWS call
    with tempfile.TemporaryDirectory(prefix="kjudge_bake_") as td:
        job_path = prov = lock_path = None
        if g.get("sha") and g["judges"]:
            job_path, prov, lock_path = bake_into(g, td, paying)
            if prov and isinstance(prov, dict) and job_path is not None:
                out("baked: commit %s, package %s, template %s, lock %s, gate items %s, job %s, data %s..., %s rows"
                    % (str(prov.get("git_commit"))[:12], str(prov.get("package_sha256"))[:12],
                       str(prov.get("template_sha256"))[:12], str(prov.get("lock_sha256"))[:12],
                       str(prov.get("gate_items_sha256"))[:12], str(prov.get("job_sha256"))[:12],
                       str(prov.get("data_sha256"))[:16], prov.get("n_rows")))
        if paying and g["would"]:
            refuse(*g["would"])
        if mode == "plan":
            print_money(g)
            for x in g["note"]:
                out("  note: %s" % x)
            ud = render(rid, g["b"], g["judges"]) if g["judges"] and g["b"] > JOB_PAD_MIN else None
            if "--show-userdata" in opts and ud:
                out("----- user data -----\n%s-----" % ud)
            for f in g["would"]:
                out("  --submit would REFUSE: %s" % f)
            out("\nPLAN: no AWS call, nothing uploaded or launched, no file written.")
            return 0
        # --dry-run and --submit: read-only AWS calls from here
        kind = check_caller()
        aws_fail = []
        if kind == "root" and paying:
            rp = approvals_problems(g.get("appr"), need_root=True)
            if rp:
                refuse(*rp)              # before any further AWS call
            out("  caller: root (--allow-root, and the caller_root cell at HEAD)")
        elif kind == "root":
            out("  caller: root (accepted for a dry run; --submit needs --allow-root and a filled caller_root cell "
                "at HEAD)")
        else:
            out("  caller: iam")
        found, scan_fail = scan_instances()          # both regions: no K-judge instance may be up unrecorded
        aws_fail += scan_fail + unrecorded_problems(g["recs"], found)
        launched = [r for r in g["recs"] if r.get("instance_id")]
        rows, states, statuses, hours = status_rows(launched, write=paying)
        for row in rows:
            for w in row_warnings(row):
                out(w)
        names = {r["run_id"]: prefix_names(r) for r in launched}
        aws_fail += aws_history_problems(g["recs"], statuses, states, names)
        g["earlier"] = earlier_cost(g["recs"], hours)
        b = backstop_minutes(g["earlier"])
        if b != g["b"]:
            out("  note: measured hours changed the backstop from %d to %d min" % (g["b"], b))
            g["b"] = b
        if g["judges"]:
            aws_fail += money_problems(g["earlier"], b, len(g["judges"]))
        print_money(g)
        for x in g["note"]:
            out("  note: %s" % x)
        ud = render(rid, b, g["judges"]) if g["judges"] and b > JOB_PAD_MIN else None
        if "--show-userdata" in opts and ud:
            out("----- user data -----\n%s-----" % ud)
        src = None
        if ud is None:
            aws_fail.append("no user data (no judge left or the backstop is too small)")
        else:
            udp = Path(td) / "user_data.sh"
            udp.write_text(ud, encoding="ascii", newline="\n")
            aws_fail += role_problems(rid, g["judges"])
            src, why = source_problem()
            if why:
                aws_fail.append(why)
            why = prefix_problem(rid)
            if why:
                aws_fail.append(why)
            why = dry_run_problem(udp)
            if why:
                aws_fail.append(why)
        if mode == "dry-run":
            if not aws_fail:
                out("  AWS: the instance role reaches %s/, J3's data object has %d bytes (ETag %s; --submit's copy "
                    "must match it), the prefix is empty, RunInstances --dry-run answered DryRunOperation"
                    % (run_key(rid), DATA_BYTES, (src or {}).get("ETag")))
            for f in g["would"] + aws_fail:
                out("  --submit would REFUSE: %s" % f)
            out("\nDRY RUN: read-only AWS calls and one run-instances --dry-run; nothing uploaded, copied or "
                "launched, no file written.")
            return 0 if not aws_fail else 1
        if aws_fail:
            refuse(*aws_fail)
        return submit(g, job_path, lock_path, prov, src, udp, kind)


def acquire_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        refuse("runs/kjudge/launch.lock exists: another K-judge --submit is running (delete it only if none is)")
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))


def release_lock():
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass


class NotLaunched(Exception):
    pass


def make_record(g, prov, kind):
    b = g["b"]
    rec = {"stage": STAGE, "run_id": g["rid"], "judges": list(g["judges"]),
           "revisions": {k: JUDGES[k]["revision"] for k in g["judges"]}, "dtype": DTYPE,
           "git_commit": prov["git_commit"], "package_sha256": prov["package_sha256"],
           "template_sha256": prov["template_sha256"], "lock_sha256": prov["lock_sha256"],
           "job_sha256": prov["job_sha256"], "gate_items_sha256": prov["gate_items_sha256"],
           "data_sha256": DATA_SHA256, "data_source_key": SOURCE_KEY, "n_completions": N_COMPLETIONS,
           "n_runs": N_RUNS, "run_ids_sha256": RUN_IDS_SHA256, "instance_id": None, "region": None, "ami": None,
           "instance_type": None, "market": "on-demand", "submitted_utc": _utc(), "caller_kind": kind,
           "s3": run_key(g["rid"]), "backstop_min": b, "job_timeout_min": b - JOB_PAD_MIN,
           "plan_h": round(plan_hours(g["judges"]), 4), "worst_usd": round(worst_usd(b), 2),
           "earlier_usd": round(g["earlier"], 4), "hourly_usd": HOURLY, "launch_outcome": "not_launched"}
    assert tuple(rec) == RECORD_KEYS
    return rec


def _run_once(spec_path, udp):
    """One paid run-instances -> ("ok", instance dict), ("capacity", code) or ("other", why). Only a listed capacity
    code proves that AWS started nothing; any other error, or an answer without an instance id, proves nothing."""
    try:
        d = aws("ec2", "run-instances", "--cli-input-json", "file://" + Path(spec_path).as_posix(),
                "--user-data", "file://" + Path(udp).as_posix(), region=REGION)
    except RuntimeError as e:
        code = F._code(e)
        return ("capacity", code) if code in F.CAPACITY_CODES else ("other", str(e)[:300])
    try:
        inst = d["Instances"][0]
        if not isinstance(inst["InstanceId"], str) or not inst["InstanceId"]:
            raise TypeError("no instance id")
        return "ok", inst
    except (KeyError, IndexError, TypeError):
        return "other", "run-instances answered without an instance id"


def launch_instance(g, prov, udp, tmp, state):
    """The paid step -> (instance dict or None, misses, outcome "launched", "not_launched" or "unknown").

    Subnets are tried in order, each with its own client token (choice C17). A capacity code means AWS started nothing
    for that token, so the next subnet is tried (VcpuLimitExceeded stops). Any other end is tried again with the same
    token, RUNI_TRIES times in all, RUNI_RETRY_S apart: EC2 returns the instance it already started for a token and
    never starts a second. If no try gives an answer, the token is looked up: an instance found is this launch's; none
    found (AWS answering) means nothing started; a lookup that fails leaves the outcome unknown."""
    misses = []
    seed = "kjudge|%s|%s" % (prov["git_commit"], g["rid"])
    for az, subnet in F.REGIONS[REGION]["subnets"].items():
        tok = F.client_token(seed, REGION, subnet)
        sp = tmp / "spec.json"
        sp.write_text(json.dumps(run_spec(g["k"], subnet, tok)), encoding="ascii")
        whys, kind, val = [], None, None
        for attempt in range(RUNI_TRIES):
            if attempt:
                _sleep(RUNI_RETRY_S)
            state["reached"] = True
            kind, val = _run_once(sp, udp)
            if kind == "ok":
                if whys:
                    misses.append("%s: %d try(s) without an answer (last: %s), then the same client token returned "
                                  "%s" % (az, len(whys), whys[-1], val["InstanceId"]))
                return val, misses, "launched"
            if kind == "capacity":
                break
            whys.append(val)
        if kind == "capacity":
            misses.append("%s:%s" % (az, val))
            if val == "VcpuLimitExceeded":
                return None, misses, "not_launched"
            continue
        insts, why = lookup_by_token(REGION, [tok])
        if why:
            misses.append("error: %s (%d tries with the same client token in %s; then %s)" % (whys[-1], len(whys), az,
                                                                                              why))
            return None, misses, "unknown"
        if insts:
            misses.append("%s: %d try(s) without an answer (last: %s), then its client token showed %s" % (
                az, len(whys), whys[-1], ", ".join(i["InstanceId"] for i in insts)))
            return insts[0], misses, "launched"
        misses.append("error: %s (%d tries with the same client token in %s; AWS lists no instance with it)"
                      % (whys[-1], len(whys), az))
        return None, misses, "not_launched"
    return None, misses, "not_launched"


def _append_record(rec, tries=3):
    """launches.json plus rec, tried a few times (the folder may sit on a synced drive that holds files briefly)."""
    for t in range(tries):
        try:
            _write_json(LAUNCHES, load_launches() + [rec])
            return
        except OSError:
            if t + 1 == tries:
                raise
            _sleep(2)


def _record_failure(g, rec, oc, why, reached):
    """Records a run id that started no known instance (its prefix is never reused) and says what to do."""
    hint = "an instance tagged Name=fr-kjudge-%d (Stage=%s) in %s" % (g["k"], STAGE, REGION)
    if oc == "unknown":
        rec.update(region=REGION, ami=AMI, instance_type=ITYPE, launch_outcome="unknown")
        _append_record(rec)
        out("OUTCOME UNKNOWN %s: %s. %s may be running. The record counts its backstop + 10 min (USD %.2f), and every "
            "later launch refuses until --status looks the instance up by its client token: run --status as soon as "
            "AWS answers again." % (g["rid"], why, hint[0].upper() + hint[1:], rec["worst_usd"]))
        return 1
    rec["launch_outcome"] = "not_launched"
    _append_record(rec)
    out("NOT LAUNCHED %s: %s (recorded without an instance; the next launch uses %s)%s" % (
        g["rid"], why, next_run_id(load_launches()),
        (". run-instances was reached: if %s shows up, terminate it before anything else and run --status" % hint)
        if reached else ""))
    return 1


def submit(g, job_path, lock_path, prov, src, udp, kind):
    """PAID: the server-side copy, the two uploads, then one run-instances through the subnets (launch_instance).
    Once anything is written under the run prefix, the launch record is written even when no instance starts, so the
    prefix is never reused (CONTRACT 2.1). A run-instances outcome that can't be read is recorded as unknown, never as
    not launched."""
    rid = g["rid"]
    if next_run_id(load_launches()) != rid:
        refuse("runs/kjudge/launches.json changed while this launcher ran")
    rec = make_record(g, prov, kind)
    dest = s3_uri(run_key(rid))
    inst, misses, oc = None, [], "not_launched"
    state = {"reached": False}
    try:
        # 1. the data: a server-side copy (s3 to s3, nothing on this machine), then the same size and ETag
        rc, _, err = s3("cp", s3_uri(SOURCE_KEY), dest + "/" + DATA_NAME)
        if rc != 0:
            raise NotLaunched("the server-side copy of J3's data object failed: %s" % (err or "").strip()[-300:])
        d, why = head_object(run_key(rid) + "/" + DATA_NAME)
        fail = [why] if why else copy_problems(src, d)
        if fail:
            raise NotLaunched("; ".join(fail))
        out("data: server-side copy of %s to %s/%s: %d bytes and ETag %s, as the source" % (
            SOURCE_KEY, run_key(rid), DATA_NAME, d["ContentLength"], d.get("ETag")))
        # 2. the job and its lock
        for name, path in (("job.py", job_path), ("job.py.lock", lock_path)):
            rc, _, err = s3("cp", str(path), dest + "/" + name)
            if rc != 0:
                raise NotLaunched("upload failed for %s: %s" % (name, (err or "").strip()[-300:]))
        # 3. one instance
        tmp = Path(tempfile.mkdtemp(prefix="kjudge_launch_"))
        try:
            inst, misses, oc = launch_instance(g, prov, udp, tmp, state)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if inst is None:
            raise NotLaunched(", ".join(misses) or "run-instances returned no instance")
    except NotLaunched as e:
        return _record_failure(g, rec, oc, str(e), state["reached"])
    except Exception as e:             # anything else after the first write: the run id stays used
        return _record_failure(g, rec, "unknown" if state["reached"] else "not_launched",
                               "%s: %s" % (type(e).__name__, str(e)[:300]), state["reached"])
    rec.update(instance_id=inst["InstanceId"], region=REGION, ami=AMI, instance_type=ITYPE, launch_outcome="launched")
    out("INSTANCE %s started in %s for %s (backstop %d min); writing its launch record" % (
        inst["InstanceId"], REGION, rid, rec["backstop_min"]))
    try:
        _append_record(rec)
    except Exception as e:             # the instance runs: say so loudly, with its id and the terminate command
        out("RECORD NOT WRITTEN for %s: %s: %s. Instance %s runs in %s with its %d min backstop, and no launch record "
            "names it, so --status warns and every launch refuses while it's up. The main session terminates it now "
            "(%s) or adds its record by hand." % (rid, type(e).__name__, str(e)[:200], inst["InstanceId"], REGION,
                                                  rec["backstop_min"], terminate_cmd(REGION, inst["InstanceId"])))
        return 1
    out("LAUNCHED %s on %s %s %s: judges %s, backstop %d min, job timeout %d min, worst case USD %.2f"
        % (rid, inst["InstanceId"], inst.get("Placement", {}).get("AvailabilityZone", "?"), ITYPE,
           " ".join(rec["judges"]), rec["backstop_min"], rec["job_timeout_min"], rec["worst_usd"]))
    if misses:
        out("    before it: %s" % ", ".join(misses))
    out("launch record: runs/kjudge/launches.json")
    return 0


MODES = ("--plan", "--dry-run", "--submit", "--status", "--collect")
FLAGS = ("--show-userdata", "--relaunch", "--allow-root", "--accept-partial")
USAGE = ("usage: launch_kjudge_aws.py [--plan|--dry-run|--submit] [--show-userdata] [--relaunch] [--allow-root] "
         "[--region=us-east-1|us-east-2] | --status | --collect [--accept-partial]")


def parse_args(argv):
    """-> (mode, opts). No mode means --plan (the default is a dry run with no AWS call)."""
    opts, i = {}, 0
    argv = list(argv)
    while i < len(argv):
        a = argv[i]
        if a.startswith("--region"):
            if a == "--region" and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                opts["--region"] = argv[i + 1]
                i += 2
                continue
            if a.startswith("--region=") and len(a) > len("--region="):
                opts["--region"] = a.split("=", 1)[1]
                i += 1
                continue
            raise SystemExit(USAGE)
        if a in MODES or a in FLAGS:
            if a in opts:
                raise SystemExit(USAGE)
            opts[a] = True
            i += 1
            continue
        raise SystemExit(USAGE)
    modes = [m for m in MODES if m in opts]
    if len(modes) > 1:
        raise SystemExit(USAGE)
    mode = modes[0][2:] if modes else "plan"
    if "--accept-partial" in opts and mode != "collect":
        raise SystemExit(USAGE)
    if mode in ("status", "collect") and set(opts) & {"--show-userdata", "--relaunch", "--allow-root"}:
        raise SystemExit(USAGE)
    return mode, opts


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    try:
        mode, opts = parse_args(argv)
        if "--region" in opts:
            if mode in ("status", "collect"):
                refuse("--status and --collect use each launch record's own region; drop --region")
            set_region(opts["--region"])
        _CALLER.update(arn=None, kind=None, allow_root="--allow-root" in opts, paying=mode == "submit")
        if mode == "status":
            return print_status()
        if mode == "collect":
            return collect("--accept-partial" in opts)
        if mode != "submit":
            return plan(opts, mode)
        acquire_lock()
        try:
            return plan(opts, mode)
        finally:
            release_lock()
    except SystemExit as e:
        if isinstance(e.code, str):
            raise SystemExit(redact(e.code))
        raise
    except Exception:                  # never print an unredacted traceback: errors can carry the bucket name
        sys.stderr.write(redact(traceback.format_exc()))
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
