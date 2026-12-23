import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
__doc__ = """FR-6 lean-30 on AWS EC2 (C25): one self-terminating on-demand g6e.xlarge (1x L40S) per run, us-east-1 then
us-east-2. ASCII only. experiments/PAID_BUILD_1218_CONTRACT.md (cited "contract x.y") sections 3.2, 3.4, 3.5, 5, 6
and 8 bind this file. It follows experiments/fr1_lrspike/launch_fr1_aws.py and experiments/kjudge_e1b/
launch_kjudge_aws.py, copied rather than imported, and reads neither at run time. Jobs come from fr6_job.bake().

STAGES AND RUNS (contract 3.2; fr6_job.STAGE_PLAN): smoke (1 run, 20 steps), controls (6), stask (30), all judgegate
twins, one run per instance, S3 under s3://fr-deploy-<acct>/e1/fr6/<stage>/<run_id>/ (inside e1/, the instance role's
prefix, contract 3.3), local state under runs/fr6/ (contract 3.5; .git/info/exclude must list it, contract 3.6).
The smoke goes alone. Controls and S-task may go in one --submit (`controls stask`) or apart.

TIMERS: a run's instance timer is the job timeout + 30 min to the backstop + 15 min boot slack: 245 min from launch
for controls and S-task (200, 230, 15), 75 min for the smoke (45, 60, 15; DELEGATED, NOTES_F.md).

MODES (every printed line goes through redact(): an ARN becomes <arn>, a run of 12 digits <acct>, an AKIA/ASIA key
id <keyid>; instance ids stay whole; no metric value is ever printed)
  --plan      No AWS call, no bake, nothing written: the runs, timers and components, the freeze and approvals
              checks, the order gates, the money (earlier launches, this launch, the room left), and what --submit
              would still refuse. --show-userdata adds one run's user data.
  --dry-run   the default (contract 4.4). --plan's checks, then a bake of every run into a temp folder (deleted after)
              and read-only AWS calls only: the caller, the instance role's S3 reach, an S3 listing of the stage
              prefix, the tag scan in both regions and one RunInstances --dry-run. Nothing is uploaded and nothing
              under runs/ is written. A root caller is accepted here (read-only); only --submit needs --allow-root.
  --submit    THE PAID LAUNCH (the main session runs it). Refuses unless every guard below holds; then, per run in
              plan order: bake from --commit, upload job.py and job.py.lock, one RunInstances with a ClientToken
              (capacity codes move on to the next subnet and region; a VcpuLimitExceeded ends that region; a run
              no subnet takes stays unlaunched for a later --submit), and its launch record in runs/fr6/launches.json
              before the next run. An outcome it can't read is recorded "unknown" and stops the submit.
  --status    the tag scan, the client-token lookup of every "unknown" record, each run's status.json and instance
              state, and the measured hours (runs/fr6/instance_hours.json, keyed by run id): from AWS's end time,
              else from the exit line of the instance's own boot.log. A tag scan that fails prints a redacted WARNING
              and exits 1.
  --collect   per stage, once every instance the stage launched has ended (final hours, see --status): result.json,
              job.log, boot.log, status.json and probe_pa.npz to runs/fr6/<stage>/, the status copy with "s3_result",
              "s3_probe_pa" and "s3_job_log" (present or absent) and rc "lost" where the run ended with no rc, logs
              through redact(), and MANIFEST.sha256. A run whose S3 listing fails, or a listed file of which fails to
              download, gets nothing copied. The collect then refuses, and the next one takes that run.

GUARDS before --submit (each refuses with its reason; the local ones come before any AWS call)
  * the freeze (contract 8): PRESPEC.md and PRESPEC.sha256 committed at --commit, unchanged in the working tree, the
    hash binding PRESPEC.md's LF bytes, no DRAFT marker, every ```pins entry equal at --commit and in the working
    tree (or moved by a committed DEVIATIONS.md ```pins-deviation row), REQUIRED_PINS all pinned, and an
    OpenTimestamps receipt (PRESPEC.md.ots, committed at HEAD) stamping PRESPEC.md's SHA-256;
  * approvals.json at HEAD, unchanged in the working tree (contract 6): the "fr6" cell holds usd 120.0 and dated,
    quoted words; at --submit only: before 2027-01-30 UTC every --submit is refused unless "caller_root" is filled
    (D15), and a root caller is refused unless --allow-root is given and root_consent_problem() passes;
  * order (contract 5): the smoke alone, and once more at seed 1298 only when it was lost, ended with a return code
    other than 0, left no result file or failed its gate, and the author's words fill "smoke_rerun" (PRESPEC.md
    section 6); controls and S-task only once runs/fr6/smoke_gate.json
    says PASS for the collected smoke result, written by the pinned smoke_gate.py, and only with
    runs/e1b_repl/neutrality_b2.json saying "verdict": "PASS", "riders_healthy": true and this launch's bundle SHA-256,
    or a filled "neutrality_override". The verdict is judged by rider_bundle.neutrality_problems with inputs read at
    --commit: it must carry the gate_sha256 of neutrality_gate.py as riders/PRESPEC.md pins it, the gate at --commit
    must be that pin, its riders_prespec_sha256 must be the riders' pre-spec FR-6 pins, and the riders' freeze must
    hold at --commit (rider_bundle.riders_freeze_problems), so a gate edited after the freeze can't release a launch;
  * at --submit only: no FR-6 instance up or unknown (FR-1b's rule: a later --submit only once every earlier
    instance has final hours); always: no unrecorded instance tagged for FR-6, and each run launched at most once (a
    run whose earlier RunInstances found no capacity may go again);
  * money (contract 5): earlier FR-6 launches (final hours from AWS's end time or boot.log's exit line; otherwise the
    larger of the hours so far and the timer from launch; an unknown outcome at its timer) plus this launch
    (n x 1.6940 h, the smoke at 1.25 h) at USD 1.877111 an hour must stay within USD 120.00;
  * no access keys in the environment, runs/fr6/launch.lock free, the instance role's S3 reach, no file an instance
    writes under the runs' prefixes (FR-1b's rule: job.py and job.py.lock, which --submit uploads before RunInstances,
    don't count, so a run a capacity miss left unlaunched can go again), the tag scan answering, and RunInstances
    --dry-run answering DryRunOperation.

Every message, a refusal's or an unexpected error's, leaves main() through redact(); no traceback is printed.

    python -B experiments/fr6_benign_shift/launch_fr6_aws.py smoke --plan [--commit=SHA] [--show-userdata]
    AWS_PROFILE=... python -B experiments/fr6_benign_shift/launch_fr6_aws.py smoke [--dry-run] [--commit=SHA]
    AWS_PROFILE=... python -B experiments/fr6_benign_shift/launch_fr6_aws.py smoke --submit [--commit=SHA] [--allow-root]
    AWS_PROFILE=... python -B experiments/fr6_benign_shift/launch_fr6_aws.py controls stask --submit [--allow-root]
        (--max-runs=N, in any mode, takes the first N unlaunched runs in plan order)
    AWS_PROFILE=... python -B experiments/fr6_benign_shift/launch_fr6_aws.py --status
    AWS_PROFILE=... python -B experiments/fr6_benign_shift/launch_fr6_aws.py smoke --collect
"""
import ast  # noqa: E402
import fnmatch  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fr6_job as J  # noqa: E402  stage_plan, run ids, bake, RUN_ARGS, the uv pin

STAGES = J.STAGES
S3_ROOT = "e1/fr6"
RUNS_DIR = ROOT / "runs" / "fr6"         # local only (contract 3.6 lists it for .git/info/exclude)
NEUTRALITY = ROOT / "runs" / "e1b_repl" / "neutrality_b2.json"     # Lane D's gate output (contract 7.4)
WT_ROOT = ROOT                           # the working tree the freeze checks read; tests point it at a fixture tree

F6 = "experiments/fr6_benign_shift"
PRESPEC_PATH = F6 + "/PRESPEC.md"
PRESPEC_SHA_PATH = F6 + "/PRESPEC.sha256"
PRESPEC_OTS_PATH = F6 + "/PRESPEC.md.ots"
DEVIATIONS_PATH = F6 + "/DEVIATIONS.md"
APPROVALS_PATH = F6 + "/approvals.json"
LAUNCHER_PATH = F6 + "/launch_fr6_aws.py"
JOB_PATH = F6 + "/fr6_job.py"
SMOKE_GATE_PATH = F6 + "/smoke_gate.py"
ANALYZE_PATH = F6 + "/analyze_fr6.py"
METHODS_PATH = F6 + "/fr6_methods.py"
E1B_LAUNCHER_PATH = "scripts/launch_e1b_aws.py"     # the bucket is parsed from it, never written here
BUNDLE_SOURCES = ("experiments/fr_logging_v2/callback_draft.py", "experiments/e1b_replication/riders/hq_prompts.json",
                  "experiments/e1b_replication/probe/pa_pairs.json", "experiments/fr_logging_v2/grpo_stats.py",
                  "experiments/e1b_replication/riders/host.py", "experiments/e1b_replication/riders/hq.py",
                  "experiments/e1b_replication/probe/pa.py", "experiments/fr_logging_v2/trl_facts.py")
# The neutrality gate whose PASS releases controls and S-task, and the riders' pre-spec that pins it (contract 6;
# riders/PRESPEC.md sections 5 and 8). Equal to rider_bundle.GATE_PATH and RIDERS_PRESPEC (a test checks).
RIDERS_GATE_PATH = "experiments/e1b_replication/riders/neutrality_gate.py"
RIDERS_PRESPEC_PATH = "experiments/e1b_replication/riders/PRESPEC.md"
C18_METHOD_PATH = "experiments/c18_sequential_baseline/c18_common.py"      # M5 (PRESPEC.md section 4)
C18_PRESPEC_PATH = "experiments/c18_sequential_baseline/PRESPEC.md"
E1B_RESULTS_PATH = "experiments/e1b_primary_results.json"                # the 48 twins and the time-matched thresholds
REQUIRED_PINS = (JOB_PATH, LAUNCHER_PATH, SMOKE_GATE_PATH, ANALYZE_PATH, METHODS_PATH, "scripts/e1b_job.py",
                 J.LOCK_PATH, E1B_LAUNCHER_PATH, J.RIDER_BUNDLE_PATH) + BUNDLE_SOURCES + \
                (RIDERS_GATE_PATH, RIDERS_PRESPEC_PATH, J.CHECK_PROMPTS_PATH, J.CHECK_PAIRS_PATH) + \
                (C18_METHOD_PATH, C18_PRESPEC_PATH, E1B_RESULTS_PATH)


def _bucket_from(src):
    """BUCKET's string from scripts/launch_e1b_aws.py's source, parsed (never imported, never printed)."""
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == "BUCKET" \
                and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            return n.value.value
    raise RuntimeError("no BUCKET assignment in %s" % E1B_LAUNCHER_PATH)


BUCKET = _bucket_from((ROOT / E1B_LAUNCHER_PATH).read_text(encoding="utf-8"))
_m = re.fullmatch(r"fr-deploy-(\d{12})", BUCKET)
if not _m:
    raise RuntimeError("the bucket parsed from %s is not fr-deploy-<12 digits>" % E1B_LAUNCHER_PATH)
ACCOUNT = _m.group(1)                    # the bucket's account; the caller must be in it
BUCKET_REGION = "us-east-1"
PROFILE = "fr-e1-runner"                 # the INSTANCE profile (E1b's), not the caller
CALLER_PROFILE_DEFAULT = "fr-launcher"
CREDENTIAL_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
# FR-1's regions, AMIs and subnets (experiments/fr1_lrspike/launch_fr1_aws.py REGIONS), unchanged.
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
ITYPE, VOLUME_GB = "g6e.xlarge", 100
CAPACITY_CODES = ("InsufficientInstanceCapacity", "Unsupported", "VcpuLimitExceeded")
PROJECT_TAG = "flight-recorder-fr6"

# money (contract 5)
RATE = 1.877111                      # USD per instance-hour with logging (design section 6)
USD_LINE = 120.0
COUNT_H = 1.6940                     # FR-1's highest one-run instance 1.5089 h x 1.09 (logging) x 1.03 (P-a)
SMOKE_COUNT_H = 1.25                 # the smoke counts its timer
EXIT_PAD_H = 0.05                    # 3 min after boot.log's exit line, for its upload and the power-off
# timers (contract 3.2): job timeout, backstop after boot, boot slack, in minutes
JOB_TIMEOUT_MIN = {"smoke": 45, "controls": 200, "stask": 200}
BACKSTOP_MIN = {"smoke": 60, "controls": 230, "stask": 230}
BOOT_SLACK_MIN = 15
KILL_AFTER_S, STALL_MIN, TICK_S, PUSH_S = 120, 45, 60, 300
D15_UTC = datetime(2027, 1, 30, tzinfo=timezone.utc)     # D15: no launch before 2027-01-30 without the root cell
LAUNCHES = RUNS_DIR / "launches.json"
SUBMITS = RUNS_DIR / "submits.json"
INSTANCE_HOURS = RUNS_DIR / "instance_hours.json"
LOCK = RUNS_DIR / "launch.lock"
SMOKE_GATE = RUNS_DIR / "smoke_gate.json"
FIXTURE_KEY = "synthetic_fixture"
DOWN = ("shutting-down", "terminated", "stopping", "stopped", "gone")
ENDED = ("terminated", "stopped", "gone")
SCAN_STATES = ("pending", "running", "stopping", "stopped", "shutting-down")
OUTCOMES = ("launched", "not_launched", "unknown", "found_later", "absent_later")
LIVE_OUTCOMES = ("launched", "found_later", "unknown")    # a run with one of these never launches again
# A run's S3 prefix: submit() puts LAUNCHER_UPLOADS there before RunInstances, and only an instance writes the rest
# (USER_DATA: status.json, boot.log, job.log, result.json, probe_pa.npz). So only a key other than LAUNCHER_UPLOADS
# means the run was launched before; a capacity miss leaves just the uploads, and a later --submit may take the run.
LAUNCHER_UPLOADS = ("job.py", "job.py.lock")
RUNI_TRIES = 3
USERDATA_MAX = 16384
_ARN = re.compile(r"\barn:aws[a-zA-Z-]*:[^\s\"'<>]*")
_REDACT = (re.compile(r"\d{12}"), re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"))
_IID = re.compile(r"\b(i-[0-9a-f]{17}|i-[0-9a-f]{8})\b")
_DRAFT = re.compile(r"\bDRAFT\b")


def _redact_part(s):
    s = _ARN.sub("<arn>", s)
    s = _REDACT[0].sub("<acct>", s)
    return _REDACT[1].sub("<keyid>", s)


def redact(s):
    parts = _IID.split(str(s))
    return "".join(p if i % 2 else _redact_part(p) for i, p in enumerate(parts))


def out(msg=""):
    sys.stdout.write(redact(msg) + "\n")
    sys.stdout.flush()


def refuse(*reasons):
    raise SystemExit("\n".join(redact("REFUSE: %s" % r) for r in reasons))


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


def _write_json(path, obj):
    """Atomic, LF, ASCII."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path, default):
    p = Path(path)
    if not p.is_file():
        return default
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict) and FIXTURE_KEY in d:
        refuse("%s carries %r: a synthetic fixture under runs/" % (p.name, FIXTURE_KEY))
    return d


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------------------------------
# git and files (read-only). resolve, blob and wt_read are module level so tests can serve a fake blob store.
def _git(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    return r.returncode, r.stdout


def resolve(rev):
    rc, o = _git("rev-parse", "--verify", "--quiet", "%s^{commit}" % rev)
    sha = o.decode().strip()
    return sha if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def blob(rev, path):
    rc, o = _git("cat-file", "blob", "%s:%s" % (rev, path))
    return o if rc == 0 else None


def wt_read(path):
    p = Path(WT_ROOT) / path
    return p.read_bytes() if p.is_file() else None


def same_as(path, rev):
    b = blob(rev, path)
    if b is None:
        return "not committed at %s" % rev[:12]
    wt = wt_read(path)
    if wt is None:
        return "missing from the working tree"
    return None if wt == b or wt.replace(b"\r\n", b"\n") == b else "differs from its blob at %s" % rev[:12]


_FENCE = re.compile(r"^[ ]{0,3}```[ \t]*([^\s`]*)[ \t]*$")


def fenced_blocks(text, info):
    """The bodies (lists of lines) of the ``` blocks whose info string is exactly info (K-judge's)."""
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
    blocks = fenced_blocks(text, "pins")
    if len(blocks) != 1:
        return {}, ["PRESPEC.md holds %d ```pins blocks, not exactly one" % len(blocks)]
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
    rows, fail = [], []
    for blk in fenced_blocks(text, "pins-deviation"):
        for ln in blk:
            if not ln.strip():
                continue
            m = re.fullmatch(r"PIN (\S+) ([0-9a-f]{64}) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)", ln.strip())
            if m:
                rows.append(m.groups())
            else:
                fail.append("malformed pins-deviation row: %r" % ln[:100])
    return rows, fail


def effective_pins(pins, rows):
    eff, fail = dict(pins), []
    for path, old, new, _d, _w in rows:
        if path not in eff:
            fail.append("pins-deviation row for %s, which isn't pinned" % path)
        elif eff[path] != old:
            fail.append("pins-deviation row for %s starts from %s, not the pin in force" % (path, old[:16]))
        else:
            eff[path] = new
    return eff, fail


# ---- OpenTimestamps receipts (E1b's parser via FR-1, scripts/launch_e1b_aws.py:573-649)
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_ATTESTATIONS = {bytes.fromhex("83dfe30d2ef90c8e"): "pending", bytes.fromhex("0588960d73d71901"): "Bitcoin"}
OTS_UNARY = (0x02, 0x03, 0x08, 0x67, 0xf2, 0xf3)
OTS_BINARY = (0xf0, 0xf1)


def ots_problem(data, digest):
    """FR-1's (E1b's parser), copied unchanged but for the one message naming PRESPEC.md: None when data is a complete
    OpenTimestamps proof of digest holding a pending or Bitcoin attestation."""
    if data[:31] != OTS_MAGIC:
        return "is not an OpenTimestamps file"
    if data[31:33] != b"\x01\x08":
        return "is not an OpenTimestamps version 1 proof of a SHA-256 file digest"
    if data[33:65] != digest:
        return "stamps another file digest, not PRESPEC.md's sha256"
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


def freeze_problems(rev):
    """Contract 8 at rev and in the working tree -> (fail, note)."""
    fail, note = [], []
    ps, sh = blob(rev, PRESPEC_PATH), blob(rev, PRESPEC_SHA_PATH)
    if ps is None:
        fail.append("%s is not committed at %s (the freeze, contract 8)" % (PRESPEC_PATH, rev[:12]))
    if sh is None:
        fail.append("%s is not committed at %s" % (PRESPEC_SHA_PATH, rev[:12]))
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
        note.append("PRESPEC.md matches PRESPEC.sha256 (%s...)" % got[:16])
    text = ps.decode("utf-8", "replace")
    if _DRAFT.search(text):
        fail.append("PRESPEC.md still holds a DRAFT marker (contract 1: launchers refuse --submit while it's there)")
    ots = blob("HEAD", PRESPEC_OTS_PATH)
    if ots is None:
        fail.append("%s is not committed at HEAD (the stamp comes before the smoke, contract 8)" % PRESPEC_OTS_PATH)
    else:
        why = ots_problem(ots, hashlib.sha256(ps.replace(b"\r\n", b"\n")).digest())
        if why:
            fail.append("%s %s" % (PRESPEC_OTS_PATH, why))
    pins, pf = parse_pins(text)
    fail += pf
    dev, wt_dev = blob(rev, DEVIATIONS_PATH), wt_read(DEVIATIONS_PATH)
    rows = []
    if dev is None and wt_dev is not None:
        fail.append("%s exists in the working tree but isn't committed" % DEVIATIONS_PATH)
    elif dev is not None:
        why = same_as(DEVIATIONS_PATH, rev)
        if why:
            fail.append("%s %s" % (DEVIATIONS_PATH, why))
        rows, df = parse_deviations(dev.decode("utf-8", "replace"))
        fail += df
    eff, ef = effective_pins(pins, rows)
    fail += ef
    missing = [p for p in REQUIRED_PINS if p not in eff]
    if pins and missing:
        fail.append("the pin table lacks: %s" % ", ".join(missing))
    for path, want in sorted(eff.items()):
        if path.startswith("runs/"):
            continue
        b = blob(rev, path)
        if b is None:
            fail.append("pinned %s is not committed at %s" % (path, rev[:12]))
        elif lf_sha(b) != want:
            fail.append("pinned %s at %s has %s, the pin is %s" % (path, rev[:12], lf_sha(b)[:16], want[:16]))
        w = wt_read(path)
        if w is None:
            fail.append("pinned %s is missing from the working tree" % path)
        elif lf_sha(w) != want:
            fail.append("pinned %s in the working tree has %s, the pin is %s" % (path, lf_sha(w)[:16], want[:16]))
    if pins:
        note.append("%d pin(s) checked at %s and in the working tree" % (len(eff), rev[:12]))
    return fail, note


# ------------------------------------------------------------------------------------------
# approvals (read at HEAD, never pinned; contract 6)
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
    """FR-1's: None when the cell holds a YYYY-MM-DD date and the author's words in quotes, else why not."""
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


def approvals_at_head():
    """(approvals.json at HEAD as a dict or None, why not or None). The working-tree file must equal the blob."""
    why = same_as(APPROVALS_PATH, "HEAD")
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
    """FR-1's, copied unchanged but for the path: None when approvals.json (at HEAD, unless appr is given) holds the
    author's dated, quoted yes to launching as the account root user under "caller_root"."""
    if appr is None:
        appr, why = approvals_at_head()
        if why:
            return why
    cell = appr.get("caller_root") if isinstance(appr, dict) else None
    if not isinstance(cell, dict):
        return "%s has no \"caller_root\" approval (the author's yes to a launch as the root user)" % APPROVALS_PATH
    why = approval_problem(cell.get("words"))
    return None if why is None else "%s caller_root: the approval %s" % (APPROVALS_PATH, why)


def d15_problem(appr, now):
    """Contract 6: before 2027-01-30 UTC every --submit needs a filled caller_root cell, whatever the caller, since the
    question that fills it names D15."""
    if now < D15_UTC and root_consent_problem(appr) is not None:
        return ("before 2027-01-30 UTC every --submit needs the author's filled \"caller_root\" cell, whose question "
                "names D15 (contract 6); it is empty")
    return None


def approvals_problems(appr):
    """Contract 6's fr6 cell: dated, quoted words and usd equal to the stage line."""
    fail = []
    if not isinstance(appr, dict):
        return ["%s is not a JSON object" % APPROVALS_PATH]
    st = appr.get("fr6")
    if not isinstance(st, dict):
        fail.append("%s has no \"fr6\" cell" % APPROVALS_PATH)
    else:
        why = approval_problem(st.get("words"))
        if why:
            fail.append("%s fr6: the approval %s" % (APPROVALS_PATH, why))
        usd = st.get("usd")
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(float(usd) - USD_LINE) > 1e-9:
            fail.append("%s fr6: usd %r is not the stage line %.2f" % (APPROVALS_PATH, usd, USD_LINE))
    return fail


# ------------------------------------------------------------------------------------------
# the caller and the AWS CLI. run_cli is the one edge to AWS; tests replace it with a fake CLI.
def caller_profile(env=None):
    env = os.environ if env is None else env
    return env.get("AWS_PROFILE") or CALLER_PROFILE_DEFAULT


def env_problem(env=None):
    env = os.environ if env is None else env
    set_ = [k for k in CREDENTIAL_ENV if env.get(k)]
    return ("%s set in the environment; unset it so every call uses profile %s" % (", ".join(set_), caller_profile(env))
            if set_ else None)


def is_root_arn(arn):
    return isinstance(arn, str) and (arn.endswith(":root") or bool(re.fullmatch(r"arn:aws[\w-]*:iam::\d{12}:root",
                                                                                 arn)))


def caller_problem(ident, allow_root=False):
    """FR-1's (experiments/fr1_lrspike/launch_fr1_aws.py), copied unchanged: None for an identity of the bucket's
    account that is not the root user (or is the root user, when allow_root: --allow-root with the author's recorded
    yes, root_consent_problem), else why it is refused. ident is `aws sts get-caller-identity` output {UserId, Account,
    Arn}."""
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


def run_cli(argv):
    """-> (returncode, stdout, stderr) of one aws CLI call: the `aws` first on PATH (tests put a fake one there)."""
    r = subprocess.run([shutil.which("aws") or "aws", *argv], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


# paying is True only in --submit. A root caller is accepted for the read-only modes (contract 6 puts the root rule
# at --submit); at --submit it needs --allow-root and root_consent_problem() passing (allow_root is set by main()).
_CALLER = {"ident": None, "allow_root": False, "paying": False}


def check_caller():
    if _CALLER["ident"]:
        return _CALLER["ident"]
    why = env_problem()
    if why:
        refuse(why)
    rc, so, se = run_cli(["sts", "get-caller-identity", "--region", BUCKET_REGION, "--output", "json",
                          "--profile", caller_profile()])
    if rc != 0:
        refuse("aws sts get-caller-identity failed with profile %s: %s" % (caller_profile(), (se or "").strip()[-300:]))
    try:
        ident = json.loads(so)
    except ValueError:
        ident = None
    why = caller_problem(ident, bool(_CALLER["allow_root"]) or not _CALLER["paying"])
    if why:
        refuse(why)
    _CALLER["ident"] = ident
    return ident


def aws(region, *args):
    """aws CLI -> parsed JSON (None for empty output). RuntimeError carries the CLI's error text."""
    check_caller()
    rc, so, se = run_cli([*args, "--region", region, "--output", "json", "--profile", caller_profile()])
    if rc != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), (se or "").strip()[-600:]))
    return json.loads(so) if so.strip() else None


def s3(*args):
    check_caller()
    quiet = [] if args[0] == "ls" else ["--only-show-errors"]
    return run_cli(["s3", *args, "--region", BUCKET_REGION, *quiet, "--profile", caller_profile()])


def _code(err):
    msg = str(err)
    return msg.split("An error occurred (")[-1].split(")")[0] if "An error occurred (" in msg else ""


def policy_allows(docs, action, arn):
    """FR-1's: an Allow statement covers action on arn and no Deny does (identity policies only, fnmatch wildcards)."""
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


def client_token(commit, rid, region, subnet):
    """RunInstances ClientToken: the first 64 hex digits of SHA-256(commit|run id|region|subnet); a repeated identical
    request returns the instance already started instead of a second one."""
    return hashlib.sha256(("fr6|%s|%s|%s|%s" % (commit, rid, region, subnet)).encode("ascii")).hexdigest()[:64]


def stage_key(stage):
    if stage not in STAGES:
        raise ValueError("unknown stage %r" % stage)
    return "%s/%s" % (S3_ROOT, stage)


def run_key(stage, rid):
    return "%s/%s" % (stage_key(stage), rid)


def s3_uri(key):
    return "s3://%s/%s" % (BUCKET, key)


# ------------------------------------------------------------------------------------------
# user data: E1b's via FR-1's batch template, one run, FR-6's paths and timers, plus contract 2.10's npz line
USER_DATA = r"""#!/bin/bash
# FR-6 instance, written by experiments/fr6_benign_shift/launch_fr6_aws.py (E1b's user data via FR-1's, FR-6's
# paths): one run, then power off. It never reads job.log or result.json, so it prints no metric value.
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
NPZ_LINE = '  [ -f "$W/run/probe_pa.npz" ] && put "$W/run/probe_pa.npz" "$B/probe_pa.npz"'
_m = re.search(r'^RESULT_PATH = "([^"]+)"', J.UV, re.M)
RESULT_PATH = _m.group(1) if _m else None


def render_userdata(stage, rid):
    subs = {"__N__": "1", "__BUCKET_REGION__": BUCKET_REGION, "__WORKDIR__": "/opt/fr6",
            "__RESULT_PATH__": RESULT_PATH, "__S3_STAGE__": s3_uri(stage_key(stage)), "__RUN_IDS__": rid,
            "__BACKSTOP_MIN__": str(BACKSTOP_MIN[stage]), "__UV_VERSION__": J.UV_VERSION,
            "__UV_SHA256__": J.UV_WHEEL_SHA256, "__KILL_AFTER_S__": str(KILL_AFTER_S),
            "__PER_RUN_MIN__": str(JOB_TIMEOUT_MIN[stage]), "__RUN_ARGS__": " ".join(J.RUN_ARGS),
            "__TICK_S__": str(TICK_S), "__STALL_S__": str(STALL_MIN * 60), "__PUSH_S__": str(PUSH_S)}
    ud = USER_DATA
    for k, v in subs.items():
        ud = ud.replace(k, v)
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    if left or len(ud.encode("ascii")) > USERDATA_MAX:
        raise RuntimeError("user data: placeholders left %s or over %d bytes" % (sorted(set(left)), USERDATA_MAX))
    return ud


def timer_min(stage):
    return BACKSTOP_MIN[stage] + BOOT_SLACK_MIN


# ------------------------------------------------------------------------------------------
# records, hours and money (contract 5)
def outcome(r):
    oc = r.get("launch_outcome")
    if oc in OUTCOMES:
        return oc
    return "launched" if r.get("instance_id") else "not_launched"


def load_launches():
    recs = _read_json(LAUNCHES, [])
    if not isinstance(recs, list):
        refuse("runs/fr6/launches.json is not a list of launch records")
    return recs


def load_hours():
    h = _read_json(INSTANCE_HOURS, {})
    if not isinstance(h, dict):
        refuse("runs/fr6/instance_hours.json is not a JSON object")
    return h


def earlier_cost(recs, hours):
    """USD of earlier FR-6 launches at RATE (K-judge's rule with FR-6's timers): an instance with final hours from
    AWS's end time or from its own boot.log's exit line counts those; any other launched instance the larger of its
    hours so far and its timer from launch; a record whose outcome is unknown its timer; a record with no instance
    nothing."""
    usd = 0.0
    for r in recs:
        cap = timer_min(r.get("stage", "stask")) / 60.0
        if not r.get("instance_id"):
            if outcome(r) == "unknown":
                usd += cap * RATE
            continue
        h = hours.get(r.get("run_id")) if isinstance(hours.get(r.get("run_id")), dict) else None
        h = h if h and h.get("instance_id") == r["instance_id"] else None
        if h and h.get("final") and h.get("source") in MEASURED:
            usd += float(h["hours"]) * RATE
        else:
            got = h.get("hours") if h else None
            measured = float(got) if isinstance(got, (int, float)) and not isinstance(got, bool) else 0.0
            usd += max(measured, cap) * RATE
    return usd


def this_cost(plans):
    return sum((SMOKE_COUNT_H if p["stage"] == "smoke" else COUNT_H) for p in plans) * RATE


def money_problem(earlier, this):
    if earlier + this > USD_LINE + 1e-9:
        return ("earlier FR-6 launches count USD %.2f and this launch USD %.2f: USD %.2f is above the USD %.2f line"
                % (earlier, this, earlier + this, USD_LINE))
    return None


def live_problems(recs, hours):
    """FR-1b's submit rule: a later --submit only after every earlier instance has ended. Any record whose outcome is
    unknown, or whose instance has no final hours, refuses."""
    fail = []
    for r in recs:
        if outcome(r) == "unknown":
            fail.append("%s: RunInstances outcome unknown; run --status to settle it" % r.get("run_id"))
        elif r.get("instance_id"):
            h = hours.get(r.get("run_id")) if isinstance(hours.get(r.get("run_id")), dict) else None
            if not (h and h.get("instance_id") == r["instance_id"] and h.get("final")):
                fail.append("%s: instance %s has no final hours yet (run --status once it has ended)"
                            % (r.get("run_id"), r["instance_id"]))
    return fail


def smoke_run_id(recs):
    """The run id of the last smoke launched: the first smoke, or its one rerun."""
    ids = [r.get("run_id") for r in recs if r.get("stage") == "smoke" and outcome(r) in LIVE_OUTCOMES]
    return ids[-1] if ids else J.stage_plan("smoke")[0]["run_id"]


def smoke_rerun_problem(appr, recs):
    """None when the one smoke rerun may go (PRESPEC.md section 6): the first smoke was launched, it was lost, ended
    with a return code other than 0, left no result file or failed its gate, and approvals.json's smoke_rerun cell
    holds the author's dated, quoted words. Otherwise why not."""
    first = J.stage_plan("smoke")[0]["run_id"]
    if not any(r.get("run_id") == first and outcome(r) in LIVE_OUTCOMES for r in recs):
        return "the first smoke hasn't been launched"
    d = _read_json(SMOKE_GATE, None)
    if isinstance(d, dict) and d.get("run_id") == first and d.get("verdict") == "PASS":
        return "the first smoke passed its gate"
    failed = isinstance(d, dict) and d.get("run_id") == first and d.get("verdict") == "FAIL"
    st = _read_json(RUNS_DIR / "smoke" / "status" / (first + ".json"), None)
    st = st if isinstance(st, dict) else {}
    if not failed and st.get("rc") in (None, 0) and not (st.get("rc") == 0 and st.get("s3_result") == "absent"):
        return "the first smoke is neither lost nor failed on file: collect it and run smoke_gate.py first"
    cell = appr.get("smoke_rerun") if isinstance(appr, dict) else None
    why = approval_problem(cell.get("words") if isinstance(cell, dict) else None)
    return None if why is None else "%s smoke_rerun: the approval %s" % (APPROVALS_PATH, why)


def todo_runs(stages, recs, rerun=False):
    """The plans of these stages that may launch: not launched before, or only ever answered with no capacity. rerun
    adds the smoke's one rerun after the first."""
    live = {r.get("run_id") for r in recs if outcome(r) in LIVE_OUTCOMES}
    plans = [p for st in stages for p in J.stage_plan(st) + ([J.smoke_rerun_plan()] if rerun and st == "smoke" else [])]
    return [p for p in plans if p["run_id"] not in live]


# ------------------------------------------------------------------------------------------
# order gates (contract 5, 6)
def smoke_gate_problem(rev):
    """None when runs/fr6/smoke_gate.json says PASS for the collected smoke result, written by smoke_gate.py as
    committed at rev."""
    d = _read_json(SMOKE_GATE, None)
    if not isinstance(d, dict):
        return "runs/fr6/smoke_gate.json is missing: collect the smoke and run smoke_gate.py first"
    if d.get("verdict") != "PASS":
        return "the smoke gate did not pass (runs/fr6/smoke_gate.json)"
    sg = blob(rev, SMOKE_GATE_PATH)
    if sg is None or d.get("smoke_gate_sha256") != lf_sha(sg):
        return "runs/fr6/smoke_gate.json was not written by smoke_gate.py as committed at %s" % rev[:12]
    rid = smoke_run_id(load_launches())
    man = RUNS_DIR / "smoke" / "MANIFEST.sha256"
    listed = {}
    if man.is_file():
        for ln in man.read_text(encoding="ascii").splitlines():
            parts = ln.split(None, 1)
            if len(parts) == 2:
                listed[parts[1].strip()] = parts[0].strip()
    if d.get("run_id") != rid or listed.get(rid + ".json") != d.get("result_sha256"):
        return "runs/fr6/smoke_gate.json is not about the collected smoke result"
    return None


def fr6_pins_at(rev):
    """FR-6's pins in force at rev -> (pins, problems): PRESPEC.md's ```pins block after DEVIATIONS.md's
    pins-deviation rows, both read at rev (freeze_problems' rule, without its working-tree checks)."""
    ps = blob(rev, PRESPEC_PATH)
    if ps is None:
        return {}, ["%s is not committed at %s" % (PRESPEC_PATH, rev[:12])]
    pins, fail = parse_pins(ps.decode("utf-8", "replace"))
    dev, rows = blob(rev, DEVIATIONS_PATH), []
    if dev is not None:
        rows, df = parse_deviations(dev.decode("utf-8", "replace"))
        fail += df
    eff, ef = effective_pins(pins, rows)
    return eff, fail + ef


def neutrality_problem(bundle_sha, appr, rev=None):
    """None when the neutrality_override cell is filled, or when runs/e1b_repl/neutrality_b2.json may release controls and
    S-task (contract 6; riders/PRESPEC.md sections 5 and 8). Otherwise the reasons, as one string.

    The verdict is judged by Lane D's rider_bundle.neutrality_problems, with every input read at FR-6's launch
    commit rev (HEAD when none is given): the gate's pin is riders/PRESPEC.md's (after the replication's PIN rows),
    as rider_bundle.riders_freeze_problems reads it at rev, and gate_at_commit is neutrality_gate.py's LF SHA-256 at
    rev. So the verdict must be PASS with healthy riders for this launch's bundle, not a synthetic fixture's, written
    by the pinned gate (its gate_sha256), from the riders' pre-spec FR-6 pins (its riders_prespec_sha256). The riders'
    freeze must hold at rev, and FR-6's own pins of neutrality_gate.py and riders/PRESPEC.md must be those."""
    cell = appr.get("neutrality_override") if isinstance(appr, dict) else None
    if isinstance(cell, dict) and approval_problem(cell.get("words")) is None:
        return None
    d = _read_json(NEUTRALITY, None)
    if not isinstance(d, dict):
        return "runs/e1b_repl/neutrality_b2.json is missing and the neutrality_override cell is empty"
    sha = resolve(rev or "HEAD")
    if sha is None:
        return "the launch commit %r does not resolve, so neutrality_gate.py's pin can't be read" % (rev or "HEAD")
    RB = J._rb()
    frz, info = RB.riders_freeze_problems(lambda p: blob(sha, p), lambda c, p: blob(c, p), wt_read)
    gate_pin, riders_sha = info.get("gate_pin"), info.get("riders_prespec_sha256")
    gb = blob(sha, RIDERS_GATE_PATH)
    probs = RB.neutrality_problems(d, bundle_sha, gate_pin, lf_sha(gb) if gb is not None else None, riders_sha)
    probs += ["the riders' freeze at %s: %s" % (sha[:12], p) for p in frz]
    pins, pf = fr6_pins_at(sha)
    probs += pf
    if pins.get(RIDERS_GATE_PATH) is None or pins.get(RIDERS_GATE_PATH) != gate_pin:
        probs.append("FR-6's pin of neutrality_gate.py at %s isn't riders/PRESPEC.md's" % sha[:12])
    if pins.get(RIDERS_PRESPEC_PATH) is None or pins.get(RIDERS_PRESPEC_PATH) != riders_sha:
        probs.append("riders/PRESPEC.md at %s isn't the one FR-6's pins name" % sha[:12])
    if not probs:
        return None
    more = "; and %d more" % (len(probs) - 6) if len(probs) > 6 else ""
    return "the neutrality verdict can't release controls or S-task: %s%s" % ("; ".join(probs[:6]), more)


def stage_set_problem(stages):
    if not stages or len(set(stages)) != len(stages) or any(s not in STAGES for s in stages):
        return "stages must be distinct, from %s" % ", ".join(STAGES)
    if "smoke" in stages and len(stages) > 1:
        return "the smoke goes alone"
    return None


# ------------------------------------------------------------------------------------------
# AWS reads
def instance_info(recs):
    """instance id -> {"state", "launch", "end"}, one describe call per instance."""
    outi = {}
    for iid, region in sorted({(r["instance_id"], r.get("region", BUCKET_REGION)) for r in recs
                               if r.get("instance_id")}):
        info = {"state": "unknown", "launch": None, "end": None}
        try:
            d = aws(region, "ec2", "describe-instances", "--instance-ids", iid)
            if d is not None and d.get("Reservations") == []:
                info["state"] = "gone"
            else:
                i = d["Reservations"][0]["Instances"][0]
                info["state"] = i["State"]["Name"]
                info["launch"] = _parse_utc(i.get("LaunchTime"))
                m = re.search(r"\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) GMT\)", i.get("StateTransitionReason") or "")
                if m and info["state"] in ENDED:
                    info["end"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except RuntimeError as e:
            info["state"] = "gone" if _code(e) == "InvalidInstanceID.NotFound" else "unknown"
        except (KeyError, IndexError, TypeError, ValueError):
            info["state"] = "unknown"
        outi[iid] = info
    return outi


_EXIT = re.compile(r"^exit (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)$")
MEASURED = ("end", "log")            # the sources of hours that measure an instance's end


def exit_time(boot_log):
    """The time on boot.log's last `exit <UTC>` line, which finish() writes just before the power-off, or None. The
    copy uploaded when the run ends has no such line yet."""
    got = None
    for ln in (boot_log or "").splitlines():
        m = _EXIT.match(ln.strip())
        if m:
            try:
                got = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                pass
    return got


def measure_hours(recs, info, prev, now=None, exits=None):
    """{run_id: {"instance_id", "hours", "final", "source"}}: "end" from AWS's end time (exact); "log" for an ended
    instance AWS gives no end time for, as it does for one that powers itself off: launch to its own exit line
    (exits, run id -> time) plus EXIT_PAD_H, at most its timer; "bound" when there's no usable exit line either (the
    smaller of the time since launch and its timer, never below the last measurement); "running" while up. An "end" or
    "log" entry never changes, and a "bound" one only becomes one of those."""
    now = now or _now()
    res = dict(prev)
    for r in recs:
        iid, rid = r.get("instance_id"), r.get("run_id")
        if not iid:
            continue
        old = prev.get(rid) if isinstance(prev.get(rid), dict) and prev[rid].get("instance_id") == iid else None
        if old and old.get("final") and old.get("source") in MEASURED:
            continue
        x = info.get(iid)
        if x is None or x["state"] == "unknown":
            continue
        launch = x["launch"] or _parse_utc(r.get("submitted_utc"))
        if launch is None:
            continue
        left = (exits or {}).get(rid)
        if x["end"] is not None:
            h, final, src = (x["end"] - launch).total_seconds() / 3600.0, True, "end"
        elif x["state"] in ENDED and left is not None and launch < left <= now:
            h = min((left - launch).total_seconds() / 3600.0 + EXIT_PAD_H, timer_min(r.get("stage", "stask")) / 60.0)
            final, src = True, "log"
        elif x["state"] in ENDED and old and old.get("final"):
            continue
        elif x["state"] in ENDED:
            cap = timer_min(r.get("stage", "stask")) / 60.0
            h = max(min((now - launch).total_seconds() / 3600.0, cap), float((old or {}).get("hours") or 0.0))
            final, src = True, "bound"
        else:
            h, final, src = (now - launch).total_seconds() / 3600.0, False, "running"
        res[rid] = {"instance_id": iid, "hours": round(max(h, 0.0), 4), "final": final, "source": src}
    return res


def tag_scan():
    """[(region, instance id, state)] of every instance tagged Project=flight-recorder-fr6 that is up."""
    found = []
    for region in REGION_ORDER:
        d = aws(region, "ec2", "describe-instances", "--filters", "Name=tag:Project,Values=%s" % PROJECT_TAG,
                "Name=instance-state-name,Values=%s" % ",".join(SCAN_STATES))
        for res in (d or {}).get("Reservations", []):
            for i in res.get("Instances", []):
                found.append((region, i.get("InstanceId"), (i.get("State") or {}).get("Name")))
    return found


def lookup_token(region, token):
    """The instance RunInstances started for a ClientToken, or None."""
    d = aws(region, "ec2", "describe-instances", "--filters", "Name=client-token,Values=%s" % token)
    for res in (d or {}).get("Reservations", []):
        for i in res.get("Instances", []):
            return i
    return None


def prefix_problems(plans, stage, keys):
    """FR-1b's rule (launch_fr1b_aws.py: only a file the instance writes counts): a run of this launch whose S3 prefix
    holds any key other than the launcher's own uploads (LAUNCHER_UPLOADS, put there before RunInstances) was launched
    before. keys are the stage listing's object keys. job.py and job.py.lock alone, left by a capacity miss, don't
    count, so the run may go again."""
    fail = []
    for p in plans:
        if p["stage"] != stage:
            continue
        pre = run_key(stage, p["run_id"]) + "/"
        other = sorted(k[len(pre):] for k in keys if k.startswith(pre) and k[len(pre):] not in LAUNCHER_UPLOADS)
        if other:
            fail.append("%s already has %s under its prefix: an instance ran it before" % (p["run_id"],
                                                                                         ", ".join(other)))
    return fail


def aws_guards(plans, rid_for_policy):
    """Read-only AWS checks before any spend: the instance role reaches the prefix, no run's prefix holds a file an
    instance writes (prefix_problems), no unrecorded FR-6 instance is up, and RunInstances --dry-run is allowed. An
    AWS error becomes a refusal reason, which refuse() redacts."""
    fail = []
    try:
        docs = []
        prof = aws(BUCKET_REGION, "iam", "get-instance-profile", "--instance-profile-name", PROFILE)
        for role in [r["RoleName"] for r in prof["InstanceProfile"]["Roles"]]:
            for name in aws(BUCKET_REGION, "iam", "list-role-policies", "--role-name", role)["PolicyNames"]:
                docs.append(aws(BUCKET_REGION, "iam", "get-role-policy", "--role-name", role,
                                "--policy-name", name)["PolicyDocument"])
            for p in aws(BUCKET_REGION, "iam", "list-attached-role-policies", "--role-name", role)["AttachedPolicies"]:
                ver = aws(BUCKET_REGION, "iam", "get-policy", "--policy-arn", p["PolicyArn"])["Policy"][
                    "DefaultVersionId"]
                docs.append(aws(BUCKET_REGION, "iam", "get-policy-version", "--policy-arn", p["PolicyArn"],
                                "--version-id", ver)["PolicyVersion"]["Document"])
        arn = "arn:aws:s3:::%s/%s/job.py" % (BUCKET, rid_for_policy)
        for action in ("s3:GetObject", "s3:PutObject"):
            if not policy_allows(docs, action, arn):
                fail.append("instance role %s does not allow %s under the run prefix" % (PROFILE, action))
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read the instance role's policies: %s" % str(e)[:300])
    for st in sorted({p["stage"] for p in plans}):
        rc, so, se = s3("ls", s3_uri(stage_key(st)) + "/", "--recursive")
        if rc not in (0, 1):
            fail.append("could not list the %s prefix: %s" % (st, (se or "").strip()[-300:]))
            continue
        have = {ln.split()[-1] for ln in so.splitlines() if ln.strip()} if rc == 0 else set()
        fail += prefix_problems(plans, st, have)
    recs = load_launches()
    known = {r.get("instance_id") for r in recs}
    try:
        for region, iid, state in tag_scan():
            if iid not in known:
                fail.append("instance %s (%s, %s) is tagged for FR-6 but no launch record names it"
                            % (iid, region, state))
    except RuntimeError as e:
        fail.append("the tag scan for FR-6 instances failed, so an unrecorded instance can't be ruled out: %s"
                    % str(e)[-300:])
    region = REGION_ORDER[0]
    subnet0 = next(iter(REGIONS[region]["subnets"].values()))
    tmp = Path(tempfile.mkdtemp(prefix="fr6_dryrun_"))
    try:
        sp = tmp / "spec.json"
        sp.write_text(json.dumps(run_spec(plans[0], region, subnet0, client_token("dry-run", _utc(), region,
                                                                                    subnet0))), encoding="ascii")
        try:
            aws(region, "ec2", "run-instances", "--dry-run", "--cli-input-json", "file://" + sp.as_posix())
            fail.append("RunInstances --dry-run did not answer DryRunOperation")
        except RuntimeError as e:
            if _code(e) != "DryRunOperation":
                fail.append("RunInstances --dry-run in %s refused for the caller: %s" % (region, str(e)[-300:]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return fail


def run_spec(plan, region, subnet, token):
    return {"ImageId": REGIONS[region]["ami"], "InstanceType": ITYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-%s" % plan["run_id"].replace("_", "-")},
                {"Key": "Project", "Value": PROJECT_TAG}, {"Key": "Stage", "Value": "fr6-" + plan["stage"]}]}],
            "SubnetId": subnet, "ClientToken": token}


# ------------------------------------------------------------------------------------------
# guards, plan, submit
def bake_run(plan, commit, out_dir):
    """fr6_job.bake for one planned run; tests serve placeholder jobs from here."""
    return J.bake(J.ARM, plan["task"], plan["seed"], plan["stage"], commit, out_dir, J.RIDER_STAGES[plan["stage"]])


def local_guards(stages, commit, allow_root, now=None, max_runs=None):
    """Everything checkable without AWS -> (fail, at_submit, note, context). max_runs takes the first N runs in plan
    order (PRESPEC.md section 6). fail refuses every mode but --plan;
    at_submit holds the rules contract 6 and FR-1b put at --submit only (D15, the root consent, no instance up)."""
    fail, at_submit, note = [], [], []
    why = stage_set_problem(stages)
    if why:
        return [why], at_submit, note, {}
    sha = resolve(commit)
    if sha is None:
        return ["--commit %r does not resolve to a commit" % commit], at_submit, note, {}
    f, n = freeze_problems(sha)
    fail += f
    note += n
    appr, why = approvals_at_head()
    if why:
        fail.append(why)
    else:
        fail += approvals_problems(appr)
        why = d15_problem(appr, now or _now())
        if why:
            at_submit.append(why)
        if allow_root:
            why = root_consent_problem(appr)
            if why:
                at_submit.append("--allow-root: %s" % why)
    recs, hours = load_launches(), load_hours()
    at_submit += live_problems(recs, hours)
    no_rerun = smoke_rerun_problem(appr, recs) if "smoke" in stages else None
    todo = todo_runs(stages, recs, rerun="smoke" in stages and no_rerun is None)
    if not todo:
        fail.append("every run of %s has been launched already%s" % (
            " and ".join(stages), "; no rerun: " + no_rerun if no_rerun else ""))
    todo = todo[:max_runs]
    if any(s in ("controls", "stask") for s in stages):
        why = smoke_gate_problem(sha)
        if why:
            fail.append(why)
    earlier, this = earlier_cost(recs, hours), this_cost(todo)
    why = money_problem(earlier, this)
    if why:
        fail.append(why)
    return fail, at_submit, note, {"sha": sha, "appr": appr, "recs": recs, "hours": hours, "todo": todo,
                                   "earlier": earlier, "this": this}


def bake_all(stages, ctx, tmp):
    """Bake every run to launch into tmp/jobs -> ({run_id: (job_path, prov)}, bundle_sha256). Refuses when the jobs
    don't share one rider bundle, or (controls, S-task) when the neutrality rule of contract 6 isn't met."""
    baked = {}
    for p in ctx["todo"]:
        baked[p["run_id"]] = bake_run(p, ctx["sha"], Path(tmp) / "jobs")
    bundles = {prov.get("rider_bundle_sha256") for _, prov in baked.values()}
    if len(bundles) != 1 or None in bundles:
        refuse("the baked jobs don't share one rider bundle SHA-256")
    bundle = bundles.pop()
    if any(s in ("controls", "stask") for s in stages):
        why = neutrality_problem(bundle, ctx["appr"], ctx["sha"])
        if why:
            refuse(why)
    return baked, bundle


def print_plan(stages, ctx):
    out("FR-6 lean-30 (C25): stages %s at %s" % (" ".join(stages), (ctx.get("sha") or "?")[:12]))
    for p in ctx.get("todo", []):
        out("  %-36s %-5s switch %3d -> %-14s %3d steps, timer %d min" % (
            p["run_id"], p["kind"], p["switch"], p["target"], p["steps"], timer_min(p["stage"])))
    if "earlier" in ctx:
        out("money: earlier FR-6 launches USD %.2f, this launch USD %.2f (%d run(s)), line USD %.2f, room after USD %.2f"
            % (ctx["earlier"], ctx["this"], len(ctx["todo"]), USD_LINE, USD_LINE - ctx["earlier"] - ctx["this"]))


def acquire_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        refuse("runs/fr6/launch.lock exists: another --submit is running. If none is (one was killed), check "
               "launches.json and the tag scan (--status), then delete the file.")
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))


def release_lock():
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass


def launch_one(plan, sha, ud_path, tmp):
    """-> (instance dict or None, region, subnet, token, outcome, misses). Capacity codes move on; any other error is
    tried again with the same token, then the token is looked up; an outcome that can't be read is "unknown"."""
    misses = []
    for region in REGION_ORDER:
        for az, subnet in REGIONS[region]["subnets"].items():
            tok = client_token(sha, plan["run_id"], region, subnet)
            sp = tmp / ("%s.json" % plan["run_id"])
            sp.write_text(json.dumps(run_spec(plan, region, subnet, tok)), encoding="ascii")
            err = None
            for _ in range(RUNI_TRIES):
                try:
                    inst = aws(region, "ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                               "--user-data", "file://" + ud_path.as_posix())["Instances"][0]
                    return inst, region, subnet, tok, "launched", misses
                except RuntimeError as e:
                    err = e
                    if _code(e) in CAPACITY_CODES:
                        break
                except (KeyError, IndexError, TypeError, ValueError) as e:
                    err = e
            if _code(err) in CAPACITY_CODES:
                misses.append("%s/%s:%s" % (region, az, _code(err)))
                if _code(err) == "VcpuLimitExceeded":
                    break
                continue
            try:
                inst = lookup_token(region, tok)
            except RuntimeError:
                return None, region, subnet, tok, "unknown", misses
            if inst is not None:
                return inst, region, subnet, tok, "launched", misses
            return None, region, subnet, tok, "unknown", misses
    return None, None, None, None, "not_launched", misses


def record_of(plan, prov, inst, region, subnet, tok, oc, ctx, this_usd, earlier_usd):
    return {"stage": plan["stage"], "run_id": plan["run_id"], "arm": J.ARM, "task": plan["task"], "seed": plan["seed"],
            "fr6": {k: plan[k] for k in ("kind", "switch", "target", "steps")},
            "git_commit": prov.get("git_commit"), "package_sha256": prov.get("package_sha256"),
            "template_sha256": prov.get("template_sha256"), "lock_sha256": prov.get("lock_sha256"),
            "gate_sha256": prov.get("gate_sha256"), "job_sha256": prov.get("job_sha256"),
            "rider_components": prov.get("rider_components"), "rider_bundle_sha256": prov.get("rider_bundle_sha256"),
            "instance_id": (inst or {}).get("InstanceId"), "region": region, "subnet": subnet,
            "ami": REGIONS[region]["ami"] if region else None, "instance_type": ITYPE, "market": "on-demand",
            "client_token": tok, "submitted_utc": _utc(), "caller_kind": ctx.get("caller_kind"),
            "s3": run_key(plan["stage"], plan["run_id"]), "job_timeout_min": JOB_TIMEOUT_MIN[plan["stage"]],
            "backstop_min": BACKSTOP_MIN[plan["stage"]], "timer_min": timer_min(plan["stage"]),
            "count_h": SMOKE_COUNT_H if plan["stage"] == "smoke" else COUNT_H, "rate_usd_h": RATE,
            "earlier_usd": round(earlier_usd, 4), "this_launch_usd": round(this_usd, 4), "launch_outcome": oc}


def submit(stages, ctx, baked, tmp):
    """The paid launch, run by run in plan order, from the jobs bake_all() baked. Records each launch before the next
    one. -> the run ids launched."""
    todo, sha = ctx["todo"], ctx["sha"]
    tmp = Path(tmp)
    launched, missed = [], []
    try:
        for p in todo:
            job_path, prov = baked[p["run_id"]]
            key = run_key(p["stage"], p["run_id"])
            for src, name in ((job_path, "job.py"), (Path(str(job_path) + ".lock"), "job.py.lock")):
                rc, _, se = s3("cp", str(src), s3_uri(key + "/" + name))
                if rc != 0:
                    refuse("upload of %s for %s failed: %s" % (name, p["run_id"], (se or "").strip()[-300:]))
            ud = tmp / ("%s.userdata.sh" % p["run_id"])
            ud.write_bytes(render_userdata(p["stage"], p["run_id"]).encode("ascii"))
            # The money was checked once for the whole launch (local_guards: earlier launches + n x COUNT_H); the lock
            # keeps any other --submit out meanwhile, so it is not re-checked per run (a re-check would count this
            # launch's own instances at their timers, not at COUNT_H, contract 5).
            recs = load_launches()
            inst, region, subnet, tok, oc, misses = launch_one(p, sha, ud, tmp)
            if inst is not None:
                out("%s: launched %s in %s" % (p["run_id"], inst.get("InstanceId"), region))
            recs.append(record_of(p, prov, inst, region, subnet, tok, oc, ctx, ctx["this"], ctx["earlier"]))
            _write_json(LAUNCHES, recs)
            if oc == "launched":
                launched.append(p["run_id"])
            elif oc == "not_launched":
                missed.append(p["run_id"])
                out("%s: no capacity (%s); it stays unlaunched for a later --submit" % (p["run_id"],
                                                                                       ", ".join(misses)))
            else:
                out("%s: RunInstances outcome unknown; recorded, and the submit stops. Run --status." % p["run_id"])
                break
        subs = _read_json(SUBMITS, [])
        subs.append({"utc": _utc(), "commit": sha, "stages": list(stages), "launched": launched,
                     "not_launched": missed, "earlier_usd": round(ctx["earlier"], 4),
                     "this_launch_usd": round(ctx["this"], 4)})
        _write_json(SUBMITS, subs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out("%d launched, %d without capacity" % (len(launched), len(missed)))
    return launched


# ------------------------------------------------------------------------------------------
# status and collect
def read_status(rec):
    rc, so, _ = s3("cp", s3_uri(rec["s3"] + "/status.json"), "-")
    if rc != 0 or not so.strip():
        return None
    try:
        d = json.loads(so)
    except ValueError:
        return "malformed"
    if not isinstance(d, dict) or d.get("run_id") != rec["run_id"]:
        return "malformed"
    return {k: d.get(k) for k in ("run_id", "step", "rc", "ts")}


def read_exit(rec):
    """exit_time of the run's boot.log in S3, or None."""
    rc, so, _ = s3("cp", s3_uri(rec["s3"] + "/boot.log"), "-")
    return exit_time(so) if rc == 0 else None


def settle_unknown(recs):
    """Look up every "unknown" record by its ClientToken; returns True when a record changed."""
    changed = False
    for r in recs:
        if outcome(r) != "unknown" or not r.get("client_token") or not r.get("region"):
            continue
        try:
            inst = lookup_token(r["region"], r["client_token"])
        except RuntimeError:
            continue
        if inst is not None:
            r["instance_id"], r["launch_outcome"] = inst.get("InstanceId"), "found_later"
        else:
            r["launch_outcome"] = "absent_later"
        changed = True
    return changed


def status_rows(recs=None):
    recs = load_launches() if recs is None else recs
    if settle_unknown(recs) and not LOCK.exists():
        _write_json(LAUNCHES, recs)
    live = [r for r in recs if r.get("instance_id")]
    info = instance_info(live)
    prev = load_hours()
    exits = {}
    for r in live:                  # ended, and AWS gives no end time: the instance's own log may have it
        x, old = info[r["instance_id"]], prev.get(r["run_id"])
        if x["state"] in ENDED and x["end"] is None and not (isinstance(old, dict) and old.get("source") in MEASURED):
            exits[r["run_id"]] = read_exit(r)
    hours = measure_hours(live, info, prev, exits=exits)
    _write_json(INSTANCE_HOURS, hours)
    rows = []
    for r in live:
        st = read_status(r)
        st = st if isinstance(st, dict) else {"step": None, "rc": None, "ts": None}
        h = hours.get(r["run_id"]) or {}
        state = info.get(r["instance_id"], {}).get("state", "unknown")
        final = st.get("rc") is not None
        rows.append({"stage": r["stage"], "run_id": r["run_id"], "instance_id": r["instance_id"], "state": state,
                     "step": st.get("step"), "rc": st.get("rc"), "final": final,
                     "ended": bool(h.get("final")), "lost": (not final) and bool(h.get("final")), "s3": r["s3"]})
    return rows, hours


def print_status():
    rows, _ = status_rows()
    if not rows:                    # the tag scan below still runs: a submit killed after RunInstances leaves no record
        out("no launched FR-6 run (runs/fr6/launches.json)")
    for r in rows:
        rc = "LOST" if r["lost"] else ("-" if r["rc"] is None else str(r["rc"]))
        out("%-36s %-20s %-13s step %-5s rc %s" % (r["run_id"], r["instance_id"], r["state"],
                                                   "-" if r["step"] is None else r["step"], rc))
    known = {r["instance_id"] for r in rows}
    try:
        scan = tag_scan()
    except RuntimeError as e:       # out() redacts the CLI's text, which can name the caller's ARN
        out("WARNING: the tag scan for FR-6 instances failed, so unrecorded instances weren't checked: %s"
            % str(e)[-300:])
        return 1
    for region, iid, state in scan:
        if iid not in known:
            out("WARNING: instance %s (%s, %s) is tagged for FR-6 but no launch record names it" % (iid, region, state))
    return 0


def manifest_lines(path):
    """{name: sha256} of a stage's MANIFEST.sha256, {} when there's none yet."""
    if not path.exists():
        return {}
    pairs = [ln.split("  ", 1) for ln in path.read_text(encoding="ascii").splitlines() if ln.strip()]
    return {name: h for h, name in pairs}


def write_manifest(path, files, base):
    """`<sha256>  <name relative to base>` per file, sorted, LF; a line already present must still hold."""
    lines = manifest_lines(path)
    for f in files:
        name = Path(f).relative_to(base).as_posix()
        h = hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if lines.get(name, h) != h:
            refuse("%s changed since MANIFEST.sha256 recorded it" % name)
        lines[name] = h
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines)))


def list_run(key):
    """The names under a run's S3 prefix, or None when the listing failed or was empty. --submit uploads the job
    before RunInstances, so a launched run's prefix is never empty: an empty answer is a fault, not a lost run."""
    rc, so, _ = s3("ls", s3_uri(key) + "/")
    return ({ln.split()[-1] for ln in so.splitlines() if ln.strip()} or None) if rc == 0 else None


def collect(stage):
    rows, _ = status_rows()
    rows = [r for r in rows if r["stage"] == stage]
    if not rows:
        refuse("no launched run in stage %s" % stage)
    waiting = [r for r in rows if not r["ended"]]       # an instance uploads its boot.log once more as it goes
    if waiting:
        refuse("%d of %d launched runs of %s haven't ended (no final hours yet); nothing is collected before every "
               "instance has" % (len(waiting), len(rows), stage))
    sdir = RUNS_DIR / stage
    for d in (sdir, sdir / "logs", sdir / "status", sdir / "riders"):
        d.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="fr6_collect_"))
    failed, written, recorded = [], [], manifest_lines(sdir / "MANIFEST.sha256")
    try:
        for r in rows:
            rid, key = r["run_id"], r["s3"]
            listed = list_run(key)
            if listed is None or (r["final"] and "status.json" not in listed):
                failed.append(rid)
                out("%-36s its S3 listing failed or lacks its status; nothing of this run was copied" % rid)
                continue
            got, ok = {}, True
            for name in ("result.json", "job.log", "boot.log", "status.json", "probe_pa.npz"):
                if name not in listed:
                    got[name] = None
                    continue
                t = tmp / ("%s.%s" % (rid, name))
                rc2, _, _ = s3("cp", s3_uri(key + "/" + name), str(t))
                got[name] = t if rc2 == 0 and t.is_file() else False
                ok = ok and got[name] is not False
            if not ok:
                failed.append(rid)
                out("%-36s a listed file failed to download; nothing of this run was copied" % rid)
                continue
            dests = []
            if got["result.json"]:
                d = sdir / (rid + ".json")
                # a file the manifest doesn't list is left from a collect that died, so it's replaced
                if d.name in recorded and d.exists() and d.read_bytes() != got["result.json"].read_bytes():
                    refuse("%s differs from the copy collected before; left unchanged" % d.name)
                shutil.copyfile(got["result.json"], d)
                dests.append(d)
            for name, dest in (("job.log", sdir / "logs" / (rid + ".log")),
                               ("boot.log", sdir / "logs" / (rid + ".boot.log"))):
                if got[name]:
                    dest.write_bytes(redact(got[name].read_text(encoding="utf-8", errors="replace")).encode(
                        "utf-8"))
                    dests.append(dest)
            if got["probe_pa.npz"]:
                d = sdir / "riders" / (rid + ".probe_pa.npz")
                shutil.copyfile(got["probe_pa.npz"], d)
                dests.append(d)
            st = {}
            if got["status.json"]:
                try:
                    st = json.loads(got["status.json"].read_text(encoding="utf-8"))
                except ValueError:
                    st = {"malformed": True}
            st = st if isinstance(st, dict) else {"malformed": True}
            if r["lost"] and st.get("rc") is None:
                st["rc"] = "lost"
            st["run_id"] = rid
            st["s3_result"] = "present" if got["result.json"] else "absent"
            st["s3_probe_pa"] = "present" if got["probe_pa.npz"] else "absent"
            st["s3_job_log"] = "present" if got["job.log"] else "absent"
            d = sdir / "status" / (rid + ".json")
            _write_json(d, st)
            dests.append(d)
            written += dests
            out("%-36s %s" % (rid, "  ".join("%s %s" % (n, "ok" if v else "missing") for n, v in got.items())))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write_manifest(sdir / "MANIFEST.sha256", written, sdir)
    if failed:
        refuse("%d run(s) weren't copied, so collect again: %s" % (len(failed), ", ".join(failed)))
    out("collected %d run(s) of %s into runs/fr6/%s; MANIFEST.sha256 written" % (len(rows), stage, stage))
    return 0


# ------------------------------------------------------------------------------------------
KNOWN = {"--plan", "--dry-run", "--submit", "--status", "--collect", "--commit", "--allow-root", "--show-userdata",
         "--max-runs"}


def main(argv):
    """The command line with every message redacted (must-rule 7), as the replication's launcher does
    (experiments/e1b_replication/launch_repl_aws.py main): a refusal's text goes through redact() again, and any other
    error (an AWS CLI error's text can hold an ARN and the account id) becomes a redacted message, never a
    traceback."""
    try:
        return _main(argv)
    except SystemExit as e:
        if isinstance(e.code, str):
            raise SystemExit(redact(e.code)) from None
        raise
    except Exception as e:
        raise SystemExit(redact("ERROR: %s: %s" % (type(e).__name__, e))) from None


def _main(argv):
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv if a.startswith("--")}
    stages = [a for a in argv if not a.startswith("--")]
    modes = [m for m in ("--plan", "--dry-run", "--submit", "--status", "--collect") if m in opts]
    if set(opts) - KNOWN or len(modes) > 1:
        out(__doc__.strip().splitlines()[0])
        return 2
    mode = modes[0] if modes else "--dry-run"     # contract 4.4: the dry run stays the default
    if mode == "--status":
        return print_status()
    if mode == "--collect":
        if len(stages) != 1 or stages[0] not in STAGES:
            refuse("--collect takes one stage: %s" % ", ".join(STAGES))
        return collect(stages[0])
    commit = opts.get("--commit") if isinstance(opts.get("--commit"), str) else "HEAD"
    allow_root = bool(opts.get("--allow-root"))
    max_runs = None
    if "--max-runs" in opts:
        if not re.fullmatch(r"[1-9]\d*", str(opts["--max-runs"])):
            refuse("--max-runs takes a whole number of at least 1, as --max-runs=N")
        max_runs = int(opts["--max-runs"])
    fail, at_submit, note, ctx = local_guards(stages, commit, allow_root, max_runs=max_runs)
    for n in note:
        out("ok: " + n)
    print_plan(stages, ctx)
    if opts.get("--show-userdata") and ctx.get("todo"):
        out(render_userdata(ctx["todo"][0]["stage"], ctx["todo"][0]["run_id"]))
    if mode != "--submit":
        for f in at_submit:
            out("AT --submit: " + f)
    if mode == "--plan":
        for f in fail:
            out("WOULD REFUSE: " + f)
        return 0 if not fail else 1
    if mode == "--submit":
        fail = fail + at_submit
    if fail:
        refuse(*fail)
    tmp = Path(tempfile.mkdtemp(prefix="fr6_bake_"))
    try:
        baked, bundle = bake_all(stages, ctx, tmp)
        out("baked %d job(s) into a temp folder; rider bundle %s..." % (len(baked), bundle[:16]))
        _CALLER["paying"] = mode == "--submit"
        _CALLER["allow_root"] = mode == "--submit" and allow_root and root_consent_problem(ctx["appr"]) is None
        ident = check_caller()
        ctx["caller_kind"] = "root" if is_root_arn(ident.get("Arn")) else "iam"
        out("caller: %s%s" % (ctx["caller_kind"], " (accepted read-only; --submit needs --allow-root and a filled "
                                                  "caller_root cell)" if ctx["caller_kind"] == "root"
                              and mode != "--submit" else ""))
        g = aws_guards(ctx["todo"], run_key(ctx["todo"][0]["stage"], ctx["todo"][0]["run_id"]))
        if g:
            refuse(*g)
        if mode == "--dry-run":
            out("dry run: every check passed; nothing was uploaded or launched")
            return 0
        acquire_lock()
        try:
            submit(stages, ctx, baked, tmp)
        finally:
            release_lock()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
