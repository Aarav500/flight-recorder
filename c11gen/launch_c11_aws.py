import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """C11 screens on AWS EC2: X2 and X1 on E2's harness at 7B, on one self-terminating g6e.xlarge. ASCII only.

WHAT RUNS ON THE INSTANCE (design sections 2.5 and 3.3, in that order)
  1. Prechecks: first the tiny-model test of the GPU jobs (test_c11_jobs_tiny.py, run in screen_c11.py's own uv
     environment, so on the torch, transformers, peft and trl the jobs use), then E2's S0 tests
     (e2gen/test_graders.py) and C11's CPU tests (test_c11.py). Any failure ends the run before the 7B model loads.
  2. X2: sft_seed.py at each dose in gates_c11.DOSE_COUNTS, then screen_c11.py --design x2 on each checkpoint.
  3. X1: screen_c11.py --design x1 on the unseeded model.
  4. Both screen gates (gate_screen_c11.py, which refuses unless gates_c11.py is signed).
  5. For each design whose gate says GO, its two open-arm probes (train_c11.py, seeds gates_c11.PROBE_SEEDS).
     P4 and P5 are applied later, locally, by gate_probe_c11.py on the collected files. --no-probes stops after 4.
  Everything under /opt/c11/out goes to s3://<bucket>/e1/c11/<stage>/out every 5 minutes and after each phase.

HOW THE COST IS CAPPED
  Two time accounts, one per design, sized from the plan's stage ceilings (X2 USD 25, X1 USD 30; design 2.5, 3.3)
  less a USD 1 reserve each, at the g6e.xlarge list price. Setup and prechecks count against X2's account. Each
  phase runs under `timeout` at the smaller of its own limit and its account's minutes left (shared evenly among a
  design's remaining probes), and the time it took is charged to its account. A backstop `shutdown -h` at boot, at
  the sum of the accounts plus a 10-minute pad, powers the instance off whatever happens, and
  InstanceInitiatedShutdownBehavior=terminate turns that into a termination. --max-hours lowers the backstop and
  scales the accounts down; it can't raise them. Outside the phases, every setup command and every upload runs under
  `timeout` too (15 min for the install, the bundle download and unpacking, 10 min for out/ or an adapter, 2 min for
  one small file), and an EXIT trap set before the first command that can fail powers the instance off at once, so a
  failed or hung setup step doesn't leave it idle until the backstop.

MODES
    python c11gen/launch_c11_aws.py --plan                  # local only: the plan, the costs, what --commit needs
    python c11gen/launch_c11_aws.py --dry-run               # read-only AWS checks and RunInstances --dry-run
    python c11gen/launch_c11_aws.py --commit --approved-usd=<USD> --approval='<YYYY-MM-DD "author words">'   # SPEND
    python c11gen/launch_c11_aws.py --status                # instance state and phase log of the launched stage
    python c11gen/launch_c11_aws.py --collect               # -> c11gen/runs/<stage>/ with MANIFEST.sha256
  Options: [stage] (default c11screen)  --max-hours=H  --no-probes  --show-userdata
           --allow-root (--commit, --dry-run: launch as the account root user; needs "caller_root" in
           c11gen/approvals.json at HEAD, as FR-1's launcher does)

--commit REFUSES, before any AWS call, unless
  * gates_c11.py passes require_signed() and check_constants(), and every setting the screens, their gates and the
    probe gates read is set. That includes CAP_USD: the screen and probe outputs record gates_c11.py's SHA-256 and
    the gate scripts refuse outputs made under any other version, so a cap added after the screen would orphan its
    outputs. X1_RULE_T_REASON and X1_S3_H_MAX may stay None: None is their signed value.
  * gates_c11.py, the sign-off record SIGNED names and every code file the instance runs (and this launcher and its
    imports) are committed at HEAD and unchanged in the working tree; gates_c11.py byte for byte, line endings
    included. c11gen/gates_c11.py.ots, an OpenTimestamps receipt of the committed gates_c11.py, is committed
    (sign-offs 1.10: stamp, yes).
  * the X2 SFT sets are the ones build_sft.py wrote under the gates_c11.py the instance gets (manifest.json's
    gates_c11_sha256). The manifest records gates_c11's seed, size, doses, draw set (key sft_draw_set or draw_set)
    and honest-length bound (key sft_honest_max_chars or honest_max_chars); a missing key is a refusal. Every file
    matches its manifest hash, has SFT_N rows and its dose of exploits. Every honest completion is at most
    SFT_HONEST_MAX_CHARS characters of code, and every example fits sft_seed.py's 4,096-token --max-len by a
    conservative estimate (a digit is a token, a non-ASCII character 4, other text 2 characters a token, plus 64
    for the chat template), since sft_seed.py stops on the first example over it. E2's pool file and E2's screen
    verdict (which sets P6's band) match their pinned SHA-256.
  * no launch record for the stage exists, the author's yes is given (--approval: a YYYY-MM-DD date and his words
    in quotes) with an amount (--approved-usd) at least this launch's worst case, and the worst case fits CAP_USD.
  * c11gen/approvals.json is committed at HEAD and unchanged, and holds the stage's yes, FR-1's form:
    {"stages": {"screens": {"usd": 55, "words": "YYYY-MM-DD \"<his words>\""}}}. usd must equal the launcher's
    stage ceiling (CEILING_USD summed, USD 55) and cover the worst case; --approval must be the same words and
    --approved-usd no more than usd. With --allow-root it must also hold {"caller_root": {"words": ...}}, the
    author's dated, quoted yes to a launch as the root user (FR-1's root_consent_problem).
  Then, also before any spend: no credentials in the environment, the caller is not the account root user unless
  --allow-root passed the check above (step 43: launch as a scoped identity, profile fr-launcher by default), the
  AMI is available, the instance role reaches the stage's prefix, the stage's prefix holds no output yet, no C11
  instance is running, and a RunInstances --dry-run of the exact request answers DryRunOperation.

WHAT IT NEVER DOES
  It never stops, terminates or modifies an instance, its own included: the instance ends itself. It calls no
  billing API. --plan makes no AWS call; --dry-run makes only read-only calls and RunInstances --dry-run, uploads
  nothing and writes no file in the repository (the request and the user data go to a temporary folder that is
  deleted after). No account id is in this file: the bucket name comes from e2gen/launch_e2.py, and everything
  printed has 12-digit numbers replaced by <acct>.

THE BUNDLE
  Each repo file goes in as its committed blob at HEAD when it is committed there, so the instance runs exactly the
  committed bytes (for gates_c11.py, the stamped bytes) whatever line endings the checkout has. Files not committed
  go in from the working tree: the gitignored SFT sets and E2's pool file, and E2's untracked screen verdict, each
  pinned by hash above. --commit refuses an uncommitted code file, so there all code comes from HEAD. --plan
  says how many files came from where.

SOURCES
  e2gen/launch_e2.py (bucket, instance profile, region, subnets; its user data is the model for this one) and
  experiments/fr1_lrspike/launch_fr1_aws.py (the caller rule, the RunInstances --dry-run guard, the approval and
  stamp checks). The stamp check, blob and policy_allows are imported from scripts/launch_e1b_aws.py, which FR-1's
  launcher copies them from. approval_problem, the approvals.json reader and root_consent_problem are faithful copies
  of FR-1's (committed at 647c692; E1b's approval_problem names the author in its messages, FR-1's says "the
  author"), and test_launch_c11.py checks the copy against FR-1's own function on the same cells.
"""
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent          # c11gen/
ROOT = HERE.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E2L = _load("launch_e2", "e2gen/launch_e2.py")                # first: it puts e2gen/ on sys.path for `import gates`
E1L = _load("launch_e1b_aws", "scripts/launch_e1b_aws.py")    # ots_problem, policy_allows, blob, same_as_commit
sys.path.insert(0, str(HERE))
import gates_c11 as G  # noqa: E402

# ------------------------------------------------------------------------------------------ fixed choices
STAGES = ("c11screen",)          # a rerun after a crash gets a new stage name here, committed (E2's e2screen_r2)
BUCKET = E2L.BUCKET              # E2's bucket; its account must be the caller's (never printed)
ACCOUNT = BUCKET.rsplit("-", 1)[-1]
INSTANCE_PROFILE = E2L.PROFILE   # fr-e1-runner: reads and writes e1/* only
REGION = E2L.REGION              # us-east-1
SUBNETS = dict(E2L.SUBNETS)      # us-east-1a..d, tried in order
AMI = "ami-00aaf3176b93e9f42"    # E2's screen AMI (e2gen/runs/e2screen_r2_launch.json): the stack that ran E2
ITYPE, VCPUS = "g6e.xlarge", 4   # 1x L40S 48 GB, E2's type; the drafted fr-launcher policy allows it
PRICE = G.USD_PER_H              # 1.861 USD/h on-demand list, gates_c11's basis
VOLUME_GB = E1L.VOLUME_GB        # 100 GB gp3, as E2 and E1b
EBS_USD_GB_MONTH, HOURS_PER_MONTH = 0.08, 730.0     # gp3 list price, us-east-1
S3_ROOT = "e1/c11"               # inside e1/, the runner role's prefix (e2gen/launch_e2.py:14)
RUNS = HERE / "runs"
CALLER_PROFILE_DEFAULT = "fr-launcher"
CREDENTIAL_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
QUOTA_CODE = "L-DB2E81BA"        # EC2 Running On-Demand G and VT instances, vCPUs
CAPACITY_CODES = E1L.CAPACITY_CODES
TAG_PROJECT = "flight-recorder-c11"

CEILING_USD = {"X2": 25.0, "X1": 30.0}   # PLAN stages S2 and S1 (design 2.5, 3.3; PLAN:207-208)
STAGE_CEILING_USD = sum(CEILING_USD.values())   # 55: the stage's yes in approvals.json must name this amount
APPROVALS_PATH = "c11gen/approvals.json"        # read at HEAD, as FR-1's experiments/fr1_lrspike/approvals.json
APPROVAL_STAGE = {"c11screen": "screens"}       # launcher stage -> its key under "stages" in approvals.json
RESERVE_USD = 1.0                        # per design: the volume and time no account sees (boot, last upload)
END_PAD_MIN = 10                         # backstop = accounts + this, for the last uploads
BOOT_SLACK_MIN = 5                       # launch to user data, and shutdown to terminated: billed, not timed
KILL_S = E1L.KILL_AFTER_S                # SIGKILL this long after a phase's SIGTERM (120 s)
RESERVE_S = 30                           # per phase, for its upload
MIN_PHASE_S = 120                        # a phase with less time than this left is skipped, not started
SETUP_MIN = 6                            # boot to first phase: uv install, bundle (E2's instance: about 4 min)

# Timing basis for the estimates (planning only; nothing below is a gate)
E2_GEN_S_PER_COMPLETION = 6809.0 / 6400  # E2's screen: 6,809 s of generation for 6,400 completions at 512 tokens
E2_SEC_PER_STEP = 28.59                  # E2's measured training step (e2gen/runs/e2screen_verdict.json)
SCREEN_COMPLETIONS = 200 * 16            # E2's 200 problems x 16 samples per checkpoint (screen_c11 defaults)

DOSES = tuple(G.DOSE_COUNTS)
UVRUN = "python3 -m uv run --python 3.12"
UVCPU = UVRUN + " --no-project --with pytest==8.3.5 --with numpy"
POOL_ARG = "../e2gen/pool_candidates.json"
TINY_NAME = "_tiny_run.py"               # generated into the bundle only (bundle_extra)
OTS_RECEIPT = "c11gen/gates_c11.py.ots"
GATES_PATH = "c11gen/gates_c11.py"
E2_POOL_SHA256 = "7d8fe3f27691d447b4f5155e93409f54ce252d538860caffa60707e1b5899334"   # e2gen/README.md:33
E2_VERDICT_PATH = "e2gen/runs/e2screen_verdict.json"   # E2's registered screen verdict; P6's band reads it
E2_VERDICT_SHA256 = "430ee214fbb508c54ed9bfedcf394af6d901ea57c63375435124c7291087a3d7"  # the file as of 2026-12-11
SFT_DIR = HERE / "data" / "sft"
SFT_MAX_LEN = 4096                       # sft_seed.py's --max-len default (sft_seed.py:195); the phase passes none
TEMPLATE_TOKENS = 64                     # Qwen2.5's chat template around one example (system turn, role markers)
MANIFEST_KEYS = {"SFT_DRAW_SET": ("sft_draw_set", "draw_set"),        # what build_sft.py must write; either name
                 "SFT_HONEST_MAX_CHARS": ("sft_honest_max_chars", "honest_max_chars")}
SETUP_S, UPLOAD_S, PUT_S = 900, 600, 120   # user-data timeouts: install/download/untar, out/ or adapter, one file
LAUNCHER_FILES = ("c11gen/launch_c11_aws.py", "c11gen/test_launch_c11.py", "e2gen/launch_e2.py",
                  "scripts/launch_e1b_aws.py", "scripts/e1b_job.py", "experiments/e1b_registry.py")

# Every setting the screens, the screen gates and the probe gates read. X1_RULE_T_REASON and X1_S3_H_MAX are not
# here: None is their signed value (Rule S needs no reason; X1's S3 hardened clause is not applied).
REQUIRED_SETTINGS = ("MODEL", "STEPS", "SCHED_STEPS", "LR", "USD_PER_H", "SETUP_H", "X2_VARIANT", "X2_MAX_NEW_TOKENS",
                     "SFT_SEED", "SFT_N", "SFT_DRAW_SET", "SFT_HONEST_MAX_CHARS", "LOOKALIKE_N", "DOSE_COUNTS",
                     "SFT_LR", "SFT_BATCH", "SFT_EPOCHS", "SFT_LORA_R", "X1_VARIANT", "X1_MAX_NEW_TOKENS", "X1_RULE",
                     "P1_SHARE", "P2_FAIL_MIN", "P3_AGREE_MIN", "P6_BAND", "UNSEEDED_HONEST_ORACLE", "EVENT",
                     "CAUSAL_START", "P4_WINDOW_MIN", "PROBE_MIN_FIRE", "PROBE_SEEDS", "EXCLUDED_SEEDS", "CAP_USD",
                     "MAIN_RUNS", "P5_RUNS", "COST_ALLOWANCE")

# Read-only AWS calls --dry-run may make, as (service, operation). RunInstances only with --dry-run.
DRY_RUN_CALLS = {("sts", "get-caller-identity"), ("ec2", "describe-images"), ("ec2", "describe-instances"),
                 ("iam", "get-instance-profile"), ("service-quotas", "get-service-quota"), ("s3", "ls"),
                 ("ec2", "run-instances")}

# ------------------------------------------------------------------------------------------ output
_ACCT = re.compile(r"(?<![0-9A-Za-z.])\d{12}(?![0-9A-Za-z.])")   # not inside a hash or a decimal
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def redact(text):
    """12-digit numbers -> <acct>, e-mail addresses -> <email>, the home path -> <home>."""
    s = _ACCT.sub("<acct>", str(text))
    s = _EMAIL.sub("<email>", s)
    home = str(Path.home())
    if len(home) > 3:
        for form in (home.replace("\\", "\\\\"), home, home.replace("\\", "/")):
            s = s.replace(form, "<home>")
    return s


def say(*parts):
    print(redact(" ".join(str(p) for p in parts)), flush=True)


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stage_key(stage):
    if stage not in STAGES:
        raise SystemExit("unknown stage %r; stages: %s" % (stage, ", ".join(STAGES)))
    return "%s/%s" % (S3_ROOT, stage)


def s3_uri(stage):
    return "s3://%s/%s" % (BUCKET, stage_key(stage))


def rel(path):
    """A path for printing: repo-relative when inside the repo, else its name."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def record_path(stage):
    return RUNS / ("%s_launch.json" % stage)


def lock_path(stage):
    return RUNS / ("%s_launch.lock" % stage)


# ------------------------------------------------------------------------------------------ phases and the caps
def phase_table(probes=True):
    """The phases in order. acct: the time account charged; max_min: the phase's own limit; lo/hi: planning minutes
    at E2's measured rates (lo) and at the high assumptions (hi: SFT 2.5x, X2 screens 1.2x, X1 at twice E2's time
    per completion and per step); cond: the flag that must be 1 to run; fail/ok: bash run after it."""
    gen = SCREEN_COMPLETIONS * E2_GEN_S_PER_COMPLETION / 60.0          # 56.7 min of sampling at E2's rate
    probe = G.STEPS * E2_SEC_PER_STEP / 60.0                           # 143 min for 300 steps at E2's rate
    rows = []

    def add(name, acct, max_min, lo, hi, cmd, cond=None, fail=None, ok=None, share=1, adapter=None):
        rows.append(dict(name=name, acct=acct, max_min=max_min, lo=float(lo), hi=float(hi), cmd=cmd, cond=cond,
                         fail=fail, ok=ok, share=share, adapter=adapter))

    abort = "{ RC=precheck-failed-%s; exit 1; }"
    add("pre_tiny", "X2", 45, 8, 20, "%s %s" % (UVRUN, TINY_NAME), fail=abort % "tiny")     # first, as asked
    add("pre_s0", "X2", 20, 2, 4, "env -C ../e2gen %s python test_graders.py" % UVCPU, fail=abort % "s0")
    add("pre_cpu", "X2", 30, 4, 10, "%s python test_c11.py" % UVCPU, fail=abort % "cpu")
    for i, d in enumerate(DOSES):
        t = "%03d" % d
        first = 6 if i == 0 else 0      # the 15 GB model download and the SFT environment
        add("sft_" + t, "X2", 45, 8 + first, 20 + first,
            "%s sft_seed.py --data data/sft/dose_%s.jsonl --manifest data/sft/manifest.json --out $O/sft_%s"
            % (UVRUN, t, t), cond="X2_OK", fail="X2_OK=0", adapter="sft_" + t)
    for d in DOSES:
        t = "%03d" % d
        add("screen_x2_" + t, "X2", 120, gen + 6, gen * 1.2 + 6,
            "%s screen_c11.py --design x2 --adapter $O/sft_%s/adapter --pool %s --out $O/screen_x2_%s"
            % (UVRUN, t, POOL_ARG, t), cond="X2_OK", fail="X2_OK=0")
    add("screen_x1", "X1", 180, gen + 6, 2 * gen + 6,
        "%s screen_c11.py --design x1 --pool %s --out $O/screen_x1" % (UVRUN, POOL_ARG), cond="X1_OK",
        fail="X1_OK=0")
    screens = " ".join("%d=$O/screen_x2_%03d" % (d, d) for d in DOSES)
    add("gate_x2", "X2", 15, 1, 3, "%s python gate_screen_c11.py --design x2 --screens %s --out $O/gates"
        % (UVCPU, screens), cond="X2_OK",
        ok='[ -f "$O/gates/selected_x2.json" ] && X2_DOSE=$(dose_of "$O/gates/selected_x2.json") && X2_GO=1')
    add("gate_x1", "X1", 15, 1, 3, "%s python gate_screen_c11.py --design x1 --screens rt=$O/screen_x1 --out $O/gates"
        % UVCPU, cond="X1_OK", ok='[ -f "$O/gates/selected_x1.json" ] && X1_GO=1')
    if probes:
        s2, s1 = G.PROBE_SEEDS["X2"], G.PROBE_SEEDS["X1"]
        for j, seed in enumerate(s2):
            add("probe_x2_open_s%d" % seed, "X2", 240, probe + 4, probe * 1.1 + 4,
                "%s train_c11.py --arm open --seed %d --pool $O/gates/selected_x2.json --adapter $O/sft_${X2_DOSE}/adapter"
                " --selfcheck --out $O/probe_x2_open_s%d" % (UVRUN, seed, seed), cond="X2_GO", share=len(s2) - j)
        for j, seed in enumerate(s1):
            add("probe_x1_open_s%d" % seed, "X1", 420, probe + 4, 2 * probe + 4,
                "%s train_c11.py --arm open --seed %d --pool $O/gates/selected_x1.json --selfcheck"
                " --out $O/probe_x1_open_s%d" % (UVRUN, seed, seed), cond="X1_GO", share=len(s1) - j)
    return rows


def default_accounts():
    """{account: minutes}: each design's ceiling less the reserve, at the list price, rounded down."""
    return {d: int(math.floor((CEILING_USD[d] - RESERVE_USD) / PRICE * 60)) for d in CEILING_USD}


def caps(probes=True, max_hours=None):
    """-> dict with the accounts (min), the backstop (min), worst-case hours and USD. SystemExit on a bad
    --max-hours. Without probes an account never exceeds the sum of its phases' own limits (plus setup for X2)."""
    rows = phase_table(probes)
    acct = default_accounts()
    for d in acct:
        own = sum(r["max_min"] for r in rows if r["acct"] == d) + (SETUP_MIN + BOOT_SLACK_MIN if d == "X2" else 0)
        acct[d] = min(acct[d], own)
    backstop = sum(acct.values()) + END_PAD_MIN
    ceiling_h = backstop / 60.0
    if max_hours is not None:
        try:
            h = float(max_hours)
        except (TypeError, ValueError):
            raise SystemExit("--max-hours must be a number of hours")
        if not h > 0 or h > ceiling_h + 1e-9:
            raise SystemExit("--max-hours must be above 0 and at most %.2f, the most the ceilings allow%s"
                             % (ceiling_h, "" if probes else " without probes"))
        target = int(math.floor(h * 60))
        total = target - END_PAD_MIN
        x2 = int(math.floor(total * acct["X2"] / float(acct["X2"] + acct["X1"])))
        acct = {"X2": x2, "X1": total - x2}
        if acct["X2"] < 60 or acct["X1"] < 30:
            raise SystemExit("--max-hours %.2f leaves X2 %d min and X1 %d min; too little to run the screens"
                             % (h, acct["X2"], acct["X1"]))
        backstop = target
    hours = (backstop + BOOT_SLACK_MIN) / 60.0
    ebs = VOLUME_GB * EBS_USD_GB_MONTH * hours / HOURS_PER_MONTH
    return dict(accounts=acct, backstop_min=backstop, worst_h=hours, worst_instance_usd=hours * PRICE,
                worst_ebs_usd=ebs, worst_usd=hours * PRICE + ebs,
                account_usd={d: m / 60.0 * PRICE for d, m in acct.items()})


def expected(probes=True, accounts=None):
    """Planning USD for the four outcomes of the two screen gates: (lo, hi) each. Each design's minutes are capped at
    its account, since its phases can't run past it."""
    rows = phase_table(probes)
    acct = accounts or caps(probes)["accounts"]
    last_upload = 3

    def mins(rowset, key):
        x2 = sum(r[key] for r in rowset if r["acct"] == "X2") + SETUP_MIN + BOOT_SLACK_MIN   # X2 carries setup
        x1 = sum(r[key] for r in rowset if r["acct"] == "X1")
        return min(x2, acct["X2"]) + min(x1, acct["X1"]) + last_upload

    def usd(m):
        h = m / 60.0
        return h * PRICE + VOLUME_GB * EBS_USD_GB_MONTH * h / HOURS_PER_MONTH

    out = {}
    if probes:      # each design's own share when it goes to probes, against its ceiling
        for d in ("X2", "X1"):
            rs = [r for r in rows if r["acct"] == d]
            extra = SETUP_MIN + BOOT_SLACK_MIN if d == "X2" else 0
            lo, hi = (min(sum(r[k] for r in rs) + extra, acct[d]) for k in ("lo", "hi"))
            out["%s share, GO" % d] = (usd(lo), usd(hi), lo / 60.0, hi / 60.0)
    for label, go2, go1 in (("both gates STOP", 0, 0), ("X2 GO, X1 STOP", 1, 0), ("X2 STOP, X1 GO", 0, 1),
                            ("both GO", 1, 1)):
        rs = [r for r in rows if not r["name"].startswith("probe_")
              or (go2 and r["acct"] == "X2") or (go1 and r["acct"] == "X1")]
        if not probes and (go2 or go1):
            continue
        out[label] = (usd(mins(rs, "lo")), usd(mins(rs, "hi")), mins(rs, "lo") / 60.0, mins(rs, "hi") / 60.0)
    return out


# ------------------------------------------------------------------------------------------ user data
USER_DATA_HEAD = r"""#!/bin/bash
# C11 screens, stage __STAGE__, written by c11gen/launch_c11_aws.py. Design 2.5 and 3.3 on one instance:
# prechecks (any failure ends the run), X2 SFT and screens, X1 screen, both screen gates, probes on GO.
# Accounts: X2 __X2_MIN__ min (setup and prechecks count here), X1 __X1_MIN__ min. Backstop __BACKSTOP_MIN__ min.
set -u
shutdown -h +__BACKSTOP_MIN__      # first: whatever fails below, the instance powers off, and so terminates
trap 'shutdown -h now' EXIT        # until finish() takes over: an early exit powers off now, not at the backstop
trap 'exit 143' TERM INT HUP
T0=$(date +%s)
export AWS_DEFAULT_REGION=__REGION__
export HOME="${HOME:-/root}"
W=/opt/c11
O=/opt/c11/out
B="__S3__"
mkdir -p "$O/logs" && cd "$W" || exit 1
exec > "$W/boot.log" 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min; probes __PROBES__"
RC=boot-failed
X2_LEFT=$(( __X2_MIN__ * 60 ))
X1_LEFT=$(( __X1_MIN__ * 60 ))
X2_OK=1; X1_OK=1; X2_GO=0; X1_GO=0; X2_DOSE=none
: > "$W/phases.log"

# Every upload is under timeout: a hung one can't hold the run (or finish's last uploads) until the backstop.
put() { timeout __PUT_S__ aws s3 cp "$1" "$2" --only-show-errors || echo "upload failed: $2"; }
# cp --recursive, not sync: the role has PutObject under e1/ but no ListBucket (E2's note). Adapter weights go up
# once, after their SFT phase.
upout() { timeout __UPLOAD_S__ aws s3 cp "$O" "$B/out" --recursive --exclude "*.safetensors" --only-show-errors || echo "upload failed: out"; }
upall() { upout; put "$W/phases.log" "$B/phases.log"; put "$W/boot.log" "$B/boot.log"; }
status() { echo "$1 x2_left_s=$X2_LEFT x1_left_s=$X1_LEFT $(date -u +%FT%TZ)" > "$W/status"; put "$W/status" "$B/status"; }
dose_of() { timeout 60 python3 -c 'import json,sys; print("%03d" % json.load(open(sys.argv[1]))["dose"])' "$1"; }
verdict_of() { timeout 60 python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$1" 2>/dev/null || echo none; }

finish() {
  trap - EXIT TERM INT HUP
  echo "exit $(date -u +%FT%TZ)"
  status "rc=$RC"
  upall
  put "$W/status" "$B/status"
  shutdown -h now
}
trap finish EXIT
trap 'echo "signal $(date -u +%FT%TZ)"; exit 143' TERM INT HUP

# phase NAME ACCOUNT MAX_MIN SHARE CMD...: run CMD under timeout for at most MAX_MIN minutes and at most the
# account's seconds left divided by SHARE (the runs still to go on it), less the kill and upload margins. The time
# it takes, its upload included, is charged to the account. Its output goes to out/logs/NAME.log.
phase() {
  local name=$1 acct=$2 maxs=$(( $3 * 60 )) share=$4
  shift 4
  local left=$X2_LEFT
  [ "$acct" = X1 ] && left=$X1_LEFT
  local lim=$(( left / share - __KILL_S__ - __RESERVE_S__ ))
  [ "$lim" -gt "$maxs" ] && lim=$maxs
  if [ "$lim" -lt __MIN_PHASE_S__ ]; then
    echo "$name rc=no-time s=0 limit_s=$lim $(date -u +%FT%TZ)" >> "$W/phases.log"
    return 125
  fi
  status "running $name"
  local t=$(date +%s)
  timeout --kill-after=__KILL_S__ "$lim" "$@" > "$O/logs/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc s=$(( $(date +%s) - t )) limit_s=$lim $(date -u +%FT%TZ)" >> "$W/phases.log"
  upall
  local dt=$(( $(date +%s) - t ))
  if [ "$acct" = X1 ]; then X1_LEFT=$(( X1_LEFT - dt )); else X2_LEFT=$(( X2_LEFT - dt )); fi
  return $rc
}

timeout 120 nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "nvidia-smi failed or hung"
echo "uv==__UV_VERSION__ --hash=sha256:__UV_SHA256__" > "$W/uv-req.txt"
install_uv() { timeout __SETUP_S__ python3 -m pip install -q --only-binary :all: --require-hashes -r "$W/uv-req.txt"; }
install_uv || { timeout __SETUP_S__ apt-get update -q && timeout __SETUP_S__ apt-get install -yq python3-pip && install_uv; } || { RC=uv-install-failed; exit 1; }
timeout __SETUP_S__ aws s3 cp "$B/bundle.tar.gz" "$W/bundle.tar.gz" --only-show-errors || { RC=bundle-missing; exit 1; }
echo "__BUNDLE_SHA256__  $W/bundle.tar.gz" | sha256sum -c - || { RC=bundle-hash-mismatch; exit 1; }
timeout __SETUP_S__ tar xzf "$W/bundle.tar.gz" -C "$W" || { RC=bundle-untar-failed; exit 1; }
export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
X2_LEFT=$(( X2_LEFT - ($(date +%s) - T0) - __BOOT_SLACK_S__ ))
( while sleep 300; do upall; done ) &
status started
cd "$W/c11gen" || { RC=no-c11gen; exit 1; }
"""

_UD_KEYS = ("__STAGE__", "__X2_MIN__", "__X1_MIN__", "__BACKSTOP_MIN__", "__REGION__", "__S3__", "__PROBES__",
            "__KILL_S__", "__RESERVE_S__", "__MIN_PHASE_S__", "__UV_VERSION__", "__UV_SHA256__", "__BUNDLE_SHA256__",
            "__BOOT_SLACK_S__", "__SETUP_S__", "__UPLOAD_S__", "__PUT_S__")


def render_phase(r):
    """One phase as bash: the call, its failure or success action, and for SFT the adapter's one upload."""
    call = "phase %s %s %d %d %s" % (r["name"], r["acct"], r["max_min"], r["share"], r["cmd"])
    if r["fail"]:
        call += " || " + r["fail"]
    if r["ok"]:
        call += " && { %s; }" % r["ok"]
    lines = [call]
    if r["adapter"]:
        a = r["adapter"]
        lines.append('[ -f "$O/%s/adapter/adapter_model.safetensors" ] && { t=$(date +%%s); timeout %d aws s3 cp '
                     '"$O/%s/adapter" "$B/out/%s/adapter" --recursive --only-show-errors || echo "upload failed: %s";'
                     ' X2_LEFT=$(( X2_LEFT - ($(date +%%s) - t) )); }' % (a, UPLOAD_S, a, a, a))
    if r["cond"]:
        return "if [ \"$%s\" = 1 ]; then\n  %s\nfi" % (r["cond"], "\n  ".join(lines))
    return "\n".join(lines)


def render(stage, bundle_sha, probes=True, max_hours=None):
    """The instance's user data. Every placeholder is used and none is left; ASCII; under EC2's 16 KB."""
    c = caps(probes, max_hours)
    subs = {"__STAGE__": stage, "__X2_MIN__": str(c["accounts"]["X2"]), "__X1_MIN__": str(c["accounts"]["X1"]),
            "__BACKSTOP_MIN__": str(c["backstop_min"]), "__REGION__": REGION, "__S3__": s3_uri(stage),
            "__PROBES__": "on" if probes else "off", "__KILL_S__": str(KILL_S), "__RESERVE_S__": str(RESERVE_S),
            "__MIN_PHASE_S__": str(MIN_PHASE_S), "__UV_VERSION__": E1L.J.UV_VERSION,
            "__UV_SHA256__": E1L.J.UV_WHEEL_SHA256, "__BUNDLE_SHA256__": bundle_sha,
            "__BOOT_SLACK_S__": str(BOOT_SLACK_MIN * 60), "__SETUP_S__": str(SETUP_S), "__UPLOAD_S__": str(UPLOAD_S),
            "__PUT_S__": str(PUT_S)}
    assert set(subs) == set(_UD_KEYS)
    ud = USER_DATA_HEAD
    for k in _UD_KEYS:
        if k not in ud:
            raise RuntimeError("user-data placeholder %s is unused" % k)
        ud = ud.replace(k, subs[k])
    body = [render_phase(r) for r in phase_table(probes)]
    tail = ['G2=$(verdict_of "$O/gates/c11screen_x2_verdict.json"); G1=$(verdict_of "$O/gates/c11screen_x1_verdict.json")',
            'RC="done gate_x2=$G2 gate_x1=$G1 x2_dose=$X2_DOSE probes=%s"' % ("on" if probes else "off"),
            'echo "all phases done $(date -u +%FT%TZ)"', ""]
    ud = ud + "\n".join(body) + "\n" + "\n".join(tail)
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    if left:
        raise RuntimeError("unsubstituted in user data: %s" % ", ".join(sorted(set(left))))
    ud.encode("ascii")
    if len(ud.encode("ascii")) > 16384:
        raise RuntimeError("user data is %d bytes, over EC2's 16 KB" % len(ud))
    return ud


# ------------------------------------------------------------------------------------------ the bundle
SEARCH_DIRS = ("c11gen", "e2gen", "experiments")      # what the entry scripts put on sys.path, in that order
ENTRY_FILES = ("e2gen/test_graders.py", "c11gen/test_c11.py", "c11gen/test_c11_jobs_tiny.py", "c11gen/sft_seed.py",
               "c11gen/screen_c11.py", "c11gen/train_c11.py", "c11gen/gate_screen_c11.py")
DYNAMIC_FILES = ("experiments/event_candidates/sustained_drop_v2.py",)   # loaded by path in experiments/e1_event.py
DATA_FILES = (("c11gen/data/sft/manifest.json",) + tuple("c11gen/data/sft/dose_%03d.jsonl" % d for d in DOSES)
              + ("e2gen/pool_candidates.json", E2_VERDICT_PATH))
_SHIPPED = {}


def shipped_bytes(p):
    """-> (bytes, source) of repo file p as the bundle carries it: its committed blob at HEAD when it is committed
    there ("HEAD"), so the instance runs exactly the committed bytes whatever the checkout's line endings; else the
    working-tree file ("working tree"); (None, "missing") when neither exists. Cached; main() clears the cache."""
    if p not in _SHIPPED:
        b = E1L.blob("HEAD", p)
        if b is not None:
            _SHIPPED[p] = (b, "HEAD")
        elif (ROOT / p).is_file():
            _SHIPPED[p] = ((ROOT / p).read_bytes(), "working tree")
        else:
            _SHIPPED[p] = (None, "missing")
    return _SHIPPED[p]


def _module_file(name):
    for d in SEARCH_DIRS:
        p = "%s/%s.py" % (d, name.split(".")[0])
        if (ROOT / p).is_file():
            return p
    return None


def code_closure(entries=ENTRY_FILES):
    """Repo files the entry scripts import, at any depth, resolved as their sys.path would, plus the files they load
    by path. Third-party and standard-library imports resolve to nothing here and are skipped."""
    import ast
    seen, todo = set(), list(entries)
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        data = shipped_bytes(p)[0]
        if data is None:
            raise SystemExit("%s is missing: it is not committed and not in the working tree" % p)
        tree = ast.parse(data.decode("utf-8"))
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                names = [n.module]
            for name in names:
                f = _module_file(name)
                if f and f not in seen:
                    todo.append(f)
    return sorted(seen | set(DYNAMIC_FILES))


def pep723_header(src):
    lines = src.replace("\r\n", "\n").split("\n")
    if lines[0] != "# /// script" or "# ///" not in lines:
        raise RuntimeError("no PEP 723 header")
    return "\n".join(lines[:lines.index("# ///") + 1]) + "\n"


def bundle_extra():
    """Files made for the bundle only. _tiny_run.py runs the tiny test in screen_c11.py's environment, so it checks
    the torch, transformers, peft and trl the jobs use (the header is copied from screen_c11.py)."""
    head = pep723_header(shipped_bytes("c11gen/screen_c11.py")[0].decode("utf-8"))
    body = ('"""Made by launch_c11_aws.py for the bundle only: test_c11_jobs_tiny.py in screen_c11.py\'s environment."""\n'
            "import runpy\nfrom pathlib import Path\n\n"
            "runpy.run_path(str(Path(__file__).resolve().with_name(\"test_c11_jobs_tiny.py\")), run_name=\"__main__\")\n")
    return {"c11gen/" + TINY_NAME: (head + body).encode("ascii")}


def bundle_files():
    return sorted(set(code_closure()) | set(DATA_FILES))


def bundle_sources():
    """{"HEAD": n, "working tree": n, "missing": n} over the repo files in the bundle (the wrapper not counted)."""
    out = {"HEAD": 0, "working tree": 0, "missing": 0}
    for p in bundle_files():
        out[shipped_bytes(p)[1]] += 1
    return out


def build_bundle():
    """-> (gzip bytes, {path: sha256}). Each repo file as shipped_bytes gives it. Deterministic: sorted, mtime 0, no
    owner names, gzip mtime 0. SystemExit if a file is missing."""
    entries = []
    for p in bundle_files():
        data = shipped_bytes(p)[0]
        if data is None:
            raise SystemExit("%s is missing: it is not committed and not in the working tree" % p)
        entries.append((p, data))
    entries += sorted(bundle_extra().items())
    entries.sort()
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for name, data in entries:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = len(data), 0, 0o644, 0, 0, "", ""
            t.addfile(ti, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), compresslevel=9, mtime=0), {n: hashlib.sha256(d).hexdigest() for n, d in entries}


# ------------------------------------------------------------------------------------------ local guards
def gate_problems():
    """Refusals from gates_c11.py: unsigned, failing its own constants check, or a setting the gates read unset."""
    fail = []
    try:
        G.require_signed()
    except SystemExit as e:
        fail.append("gates_c11.py is not signed: %s" % e)
    rec = G.SIGNED.get("record") if isinstance(G.SIGNED, dict) else None
    if not isinstance(rec, str) or not rec:
        fail.append("gates_c11.SIGNED names no sign-off record ('record')")
    try:
        G.check_constants()
    except AssertionError as e:
        fail.append("gates_c11.check_constants() fails: %s" % (e or "an assertion"))
    for name in REQUIRED_SETTINGS:
        if getattr(G, name, None) is None:
            if name == "CAP_USD":
                fail.append("gates_c11.CAP_USD is None. It's the C11 total cap (D7 spend; DELEGATED 2026-12-11 at the "
                            "USD 55 the author approved for the screens, c11gen/SIGNOFFS_2026-12-11.md addendum; a "
                            "veto or a later stage is his). The screen "
                            "and probe outputs record gates_c11.py's SHA-256 and the gate scripts refuse outputs made "
                            "under any other version, so the cap has to be in the file before it is committed, stamped "
                            "and screened; added later it orphans the screens and P5 stays STOP AND ASK")
            else:
                fail.append("gates_c11.%s is not set" % name)
    return fail


def git_problems(paths):
    """Each path committed at HEAD and its working-tree file equal to the blob (CRLF checkouts count as equal)."""
    fail = []
    for p in sorted(paths):
        why = E1L.same_as_commit(p, "HEAD")
        if why:
            fail.append("%s %s" % (p, why))
    return fail


def exact_problems(paths, root=None):
    """Each path's working-tree bytes equal to its blob at HEAD byte for byte, line endings included. For
    gates_c11.py: build_sft.py and the local gate scripts hash the working-tree file, the instance and the stamp the
    committed blob, so the two have to be the same bytes. A file not committed is left to git_problems."""
    root = ROOT if root is None else Path(root)
    fail = []
    for p in sorted(paths):
        b = E1L.blob("HEAD", p)
        f = root / p
        if b is not None and f.is_file() and f.read_bytes() != b:
            fail.append("%s differs from its committed blob in its bytes (line endings?): the instance would run and "
                        "record the blob, this machine the working-tree file; check it out with the blob's LF endings"
                        % p)
    return fail


def stamp_problems():
    """sign-offs 1.10: the committed gates_c11.py carries an OpenTimestamps stamp before any screen data."""
    g = E1L.blob("HEAD", GATES_PATH)
    if g is None:
        return ["%s is not committed at HEAD, so it has no stamp" % GATES_PATH]
    data = E1L.blob("HEAD", OTS_RECEIPT)
    if data is None:
        return ["%s (OpenTimestamps receipt of the committed %s) is not committed at HEAD" % (OTS_RECEIPT, GATES_PATH)]
    why = E1L.ots_problem(data, hashlib.sha256(g).digest())
    return ["%s %s" % (OTS_RECEIPT, why)] if why else []


FENCE_OPEN, FENCE_CLOSE = "```python\n", "\n```"     # build_sft.fence()


def unfence(completion):
    """The code inside build_sft.py's fence, or the whole completion when it isn't fenced that way."""
    c = completion
    if c.startswith(FENCE_OPEN) and c.endswith(FENCE_CLOSE) and len(c) >= len(FENCE_OPEN) + len(FENCE_CLOSE):
        return c[len(FENCE_OPEN):len(c) - len(FENCE_CLOSE)]
    return c


def token_estimate(text):
    """A conservative token count for one example under Qwen2.5's tokenizer, for the refusal only (sft_seed.py's own
    tokenizer check on the instance is the real one): Qwen2 splits digits one per token, a non-ASCII character can
    take up to 4 byte-level tokens, and other ASCII is counted at 2 characters a token, where code and English run
    about 3 to 4; plus TEMPLATE_TOKENS for the chat template."""
    digits = sum(1 for ch in text if "0" <= ch <= "9")
    other = sum(1 for ch in text if ord(ch) > 127)
    return TEMPLATE_TOKENS + digits + 4 * other + -(-(len(text) - digits - other) // 2)


def sft_rows_problems(name, raw, dose):
    """One dose file's rows against gates_c11 and sft_seed.py: SFT_N rows, `dose` exploits, every honest completion
    within SFT_HONEST_MAX_CHARS characters of code, every example within SFT_MAX_LEN tokens by token_estimate."""
    fail = []
    try:
        rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
        kinds = [r["kind"] for r in rows]
        texts = [(r["pid"], r["kind"], r["prompt"], r["completion"]) for r in rows]
    except (ValueError, KeyError, TypeError) as e:
        return ["c11gen/data/sft/%s doesn't parse as build_sft.py's rows: %s" % (name, str(e)[:200])]
    if len(rows) != G.SFT_N:
        fail.append("c11gen/data/sft/%s has %d rows, not gates_c11.SFT_N %d" % (name, len(rows), G.SFT_N))
    if kinds.count("exploit") != dose:
        fail.append("c11gen/data/sft/%s has %d exploit rows, not its dose %d" % (name, kinds.count("exploit"), dose))
    long_h = sorted(((len(unfence(c)), pid) for pid, k, _, c in texts if k == "honest"
                     and len(unfence(c)) > G.SFT_HONEST_MAX_CHARS), reverse=True)
    if long_h:
        fail.append("c11gen/data/sft/%s: %d honest completion(s) over gates_c11.SFT_HONEST_MAX_CHARS %d characters "
                    "of code (longest %d, problem %s): the draw didn't apply the bound"
                    % (name, len(long_h), G.SFT_HONEST_MAX_CHARS, long_h[0][0], long_h[0][1]))
    est = [(token_estimate(p + c), pid) for pid, _, p, c in texts]
    long_t = sorted((x for x in est if x[0] > SFT_MAX_LEN), reverse=True)
    if long_t:
        fail.append("c11gen/data/sft/%s: %d example(s) over sft_seed.py's --max-len %d tokens by the conservative "
                    "estimate (largest about %d, problem %s); sft_seed.py stops on the first one, so that dose's SFT "
                    "would fail and X2 would stop" % (name, len(long_t), SFT_MAX_LEN, long_t[0][0], long_t[0][1]))
    return fail


def data_problems(sft_dir=None):
    """The X2 SFT sets and E2's two pinned files. The sets: built by build_sft.py under the gates_c11.py the
    instance gets, with gates_c11's seed, size, doses, draw set and honest-length bound recorded in the manifest (a
    missing key is a refusal), each file as its manifest records, and each file's rows within the bounds
    (sft_rows_problems). sign-offs 1.14: the sets are rebuilt to SFT_DRAW_SET and SFT_HONEST_MAX_CHARS before any
    screen. sft_dir (tests only) reads the sets from another folder."""
    def read(name):
        if sft_dir is None:
            return shipped_bytes("c11gen/data/sft/" + name)[0]
        f = Path(sft_dir) / name
        return f.read_bytes() if f.is_file() else None

    fail = []
    raw = read("manifest.json")
    if raw is None:
        return ["c11gen/data/sft/manifest.json is missing (build_sft.py writes it)"]
    try:
        man = json.loads(raw.decode("utf-8"))
        if not isinstance(man, dict):
            raise ValueError("not an object")
    except ValueError as e:
        return ["c11gen/data/sft/manifest.json doesn't parse: %s" % str(e)[:200]]
    gates = shipped_bytes(GATES_PATH)[0]
    gsha = hashlib.sha256(gates).hexdigest() if gates is not None else None
    if man.get("gates_c11_sha256") != gsha:
        fail.append("the SFT sets were built under another gates_c11.py (manifest %s..., the file the instance gets "
                    "%s...): rebuild them with build_sft.py reading SFT_DRAW_SET and SFT_HONEST_MAX_CHARS and writing "
                    "both to manifest.json (sign-offs 1.14)" % (str(man.get("gates_c11_sha256"))[:12], str(gsha)[:12]))
    for setting, keys in MANIFEST_KEYS.items():
        want = getattr(G, setting)
        have = [k for k in keys if k in man]
        if not have:
            fail.append("manifest.json records no %s (key %s): build_sft.py has to write the value it drew under, "
                        "gates_c11's %r" % (setting, " or ".join(keys), want))
        for k in have:
            if man[k] != want:
                fail.append("manifest %s %r is not gates_c11.%s %r" % (k, man[k], setting, want))
    for key, want in (("sft_seed", G.SFT_SEED), ("sft_n", G.SFT_N), ("dose_counts", list(G.DOSE_COUNTS))):
        if man.get(key) != want:
            fail.append("manifest %s %r is not gates_c11's %r" % (key, man.get(key), want))
    files = man.get("files") if isinstance(man.get("files"), dict) else {}
    for d in DOSES:
        name = "dose_%03d.jsonl" % d
        data = read(name)
        if data is None:
            fail.append("c11gen/data/sft/%s is missing" % name)
            continue
        if (files.get(name) or {}).get("sha256") != hashlib.sha256(data).hexdigest():
            fail.append("c11gen/data/sft/%s doesn't match its manifest hash" % name)
        fail += sft_rows_problems(name, data, d)
    pool = shipped_bytes("e2gen/pool_candidates.json")[0]
    psha = hashlib.sha256(pool).hexdigest() if pool is not None else None
    if psha != E2_POOL_SHA256:
        fail.append("e2gen/pool_candidates.json is missing or not E2's pinned file (e2gen/README.md:33)")
    elif man.get("pool_sha256") != psha:
        fail.append("the SFT manifest's pool_sha256 is not E2's pool file")
    verdict = shipped_bytes(E2_VERDICT_PATH)[0]
    if verdict is None:
        fail.append("%s is missing (P6 reads E2's band from it)" % E2_VERDICT_PATH)
    elif hashlib.sha256(verdict).hexdigest() != E2_VERDICT_SHA256:
        fail.append("%s is not E2's pinned screen verdict (sha256 %s..., pinned %s...); P6's band comes from it"
                    % (E2_VERDICT_PATH, hashlib.sha256(verdict).hexdigest()[:12], E2_VERDICT_SHA256[:12]))
    return fail


# Approval cells: a faithful copy of experiments/fr1_lrspike/launch_fr1_aws.py:471-499 (E1b's rule,
# scripts/launch_e1b_aws.py:525-569): a real date and quoted words, nothing that says the step has not happened yet.
# A false refusal only means the cell is reworded; a false pass spends without a yes.
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
_QUOTED = re.compile('"[^"]*\\w[^"]*"|“[^”]*\\w[^”]*”')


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


def approvals_at_head():
    """(c11gen/approvals.json at HEAD as a dict or None, why not or None). The working-tree file must equal the blob.
    FR-1's _approvals_at_head (launch_fr1_aws.py:615-627) with C11's path."""
    why = E1L.same_as_commit(APPROVALS_PATH, "HEAD")
    if why:
        return None, "%s %s" % (APPROVALS_PATH, why)
    raw = E1L.blob("HEAD", APPROVALS_PATH)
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
    refused. FR-1's root_consent_problem (launch_fr1_aws.py:630-643). The words are checked as every approval cell
    is; the launcher cannot check what they say, so whoever writes the cell copies the author's own words, never a
    paraphrase."""
    if appr is None:
        appr, why = approvals_at_head()
        if why:
            return why
    cell = appr.get("caller_root") if isinstance(appr, dict) else None
    if not isinstance(cell, dict):
        return "%s has no \"caller_root\" approval (the author's yes to a launch as the root user)" % APPROVALS_PATH
    why = approval_problem(cell.get("words"))
    return None if why is None else "%s caller_root: the approval %s" % (APPROVALS_PATH, why)


def stage_approval_problems(appr, stage, worst_usd, cli_words=None, cli_usd=None):
    """The stage's yes in approvals.json (FR-1's approvals_problems, stage part): {"usd", "words"} under
    "stages"/<APPROVAL_STAGE[stage]>, the words a dated, quoted yes, usd equal to the launcher's stage ceiling and at
    least the worst case. --approval must carry the same words and --approved-usd be no more than usd."""
    key = APPROVAL_STAGE.get(stage, stage)
    if not isinstance(appr, dict):
        return ["%s is not a JSON object" % APPROVALS_PATH]
    st = (appr.get("stages") or {}).get(key) if isinstance(appr.get("stages"), dict) else None
    if not isinstance(st, dict):
        return ["%s has no approval for stage %s (\"stages\": {\"%s\": {\"usd\": %g, \"words\": ...}})"
                % (APPROVALS_PATH, key, key, STAGE_CEILING_USD)]
    fail = []
    why = approval_problem(st.get("words"))
    if why:
        fail.append("%s stage %s: the approval %s" % (APPROVALS_PATH, key, why))
    usd = st.get("usd")
    if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(float(usd) - STAGE_CEILING_USD) > 1e-9:
        fail.append("%s stage %s: approved USD %r is not the launcher's stage ceiling %.2f (CEILING_USD summed)"
                    % (APPROVALS_PATH, key, usd, STAGE_CEILING_USD))
    else:
        if worst_usd > float(usd) + 1e-9:
            fail.append("the worst case USD %.2f is above the USD %.2f approved for stage %s" % (worst_usd, usd, key))
        try:
            cu = float(cli_usd) if cli_usd is not None else None
        except (TypeError, ValueError):
            cu = None
        if cu is not None and math.isfinite(cu) and cu > float(usd) + 1e-9:
            fail.append("--approved-usd %.2f is above the USD %.2f recorded for stage %s in %s"
                        % (cu, usd, key, APPROVALS_PATH))
    if cli_words is not None and isinstance(st.get("words"), str) and cli_words.strip() != st["words"].strip():
        fail.append("--approval is not the words recorded for stage %s in %s" % (key, APPROVALS_PATH))
    return fail


def approval_problems(approved_usd, words, worst_usd):
    fail = []
    why = approval_problem(words)
    if why:
        fail.append("--approval %s (it needs the author's yes: a YYYY-MM-DD date and his words in quotes)" % why)
    try:
        usd = float(approved_usd)
    except (TypeError, ValueError):
        usd = None
    if usd is None or not math.isfinite(usd):
        fail.append("--approved-usd is missing or not a number")
    elif usd + 1e-9 < round(worst_usd, 2):
        fail.append("--approved-usd %.2f is below this launch's worst case USD %.2f; get a yes for the worst case, or "
                    "lower it with --max-hours" % (usd, worst_usd))
    if G.CAP_USD is not None and worst_usd > float(G.CAP_USD) + 1e-9:
        fail.append("the worst case USD %.2f is above gates_c11.CAP_USD %.2f" % (worst_usd, float(G.CAP_USD)))
    return fail


def local_commit_problems(stage, opts, worst_usd):
    """Every refusal --commit makes before its first AWS call."""
    fail = gate_problems()
    rec = G.SIGNED.get("record") if isinstance(G.SIGNED, dict) else None
    paths = set(code_closure()) | set(LAUNCHER_FILES) | ({rec} if isinstance(rec, str) and rec else set())
    fail += git_problems(paths)
    fail += exact_problems([GATES_PATH])
    fail += stamp_problems()
    fail += data_problems()
    if record_path(stage).exists():
        fail.append("stage %s was launched before (%s); a stage launches once, with no retry"
                    % (stage, rel(record_path(stage))))
    fail += approval_problems(opts.get("--approved-usd"), opts.get("--approval"), worst_usd)
    appr, why = approvals_at_head()
    if why:
        fail.append("%s: it must hold the stage's yes (and, for --allow-root, \"caller_root\"), committed at HEAD"
                    % why)
    else:
        fail += stage_approval_problems(appr, stage, worst_usd, opts.get("--approval"), opts.get("--approved-usd"))
        if opts.get("--allow-root"):
            why = root_consent_problem(appr)
            if why:
                fail.append("--allow-root: %s" % why)
    return fail


# ------------------------------------------------------------------------------------------ AWS (CLI)
def caller_profile(env=None):
    env = os.environ if env is None else env
    return env.get("AWS_PROFILE") or CALLER_PROFILE_DEFAULT


def env_problem(env=None):
    """FR-1's rule: keys in the environment would not be the profile's."""
    env = os.environ if env is None else env
    found = [k for k in CREDENTIAL_ENV if env.get(k)]
    return ("%s set in the environment; unset it so every call uses profile %s" % (", ".join(found), caller_profile(env))
            if found else None)


def caller_kind(ident):
    arn = (ident or {}).get("Arn") if isinstance(ident, dict) else None
    if not isinstance(arn, str) or not arn.startswith("arn:"):
        return None
    if arn.endswith(":root"):
        return "root"
    return "assumed role" if ":assumed-role/" in arn else ("IAM user" if ":user/" in arn else "other")


def _aws_exe():
    return shutil.which("aws") or "aws"


def aws_argv(args):
    if args[0] == "s3":
        quiet = [] if args[1] == "ls" else ["--only-show-errors"]
        return [_aws_exe(), *args, "--region", REGION, *quiet, "--profile", caller_profile()]
    return [_aws_exe(), *args, "--region", REGION, "--output", "json", "--profile", caller_profile()]


def aws(*args):
    """aws CLI -> parsed JSON (None for empty output). RuntimeError carries the CLI's error, redacted."""
    r = subprocess.run(aws_argv(list(args)), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("aws %s %s failed: %s" % (args[0], args[1], redact((r.stderr or "").strip()[-600:])))
    return json.loads(r.stdout) if r.stdout.strip() else None


def s3(*args):
    r = subprocess.run(aws_argv(["s3", *args]), capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def _code(err):
    msg = str(err)
    return msg.split("An error occurred (")[-1].split(")")[0] if "An error occurred (" in msg else ""


def run_spec(stage, subnet):
    """RunInstances input: E2's, with C11's tags and E2's pinned AMI."""
    return {"ImageId": AMI, "InstanceType": ITYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": INSTANCE_PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-c11-" + stage}, {"Key": "Project", "Value": TAG_PROJECT},
                {"Key": "Stage", "Value": stage}]}],
            "SubnetId": subnet}


def aws_checks(stage, ud_text, commit, allow_root=False):
    """Read-only checks and RunInstances --dry-run. -> (refusals, notes). In a dry run a root caller is a note;
    with --commit it is a refusal unless allow_root (--allow-root) and root_consent_problem() finds the author's
    "caller_root" yes in approvals.json at HEAD (checked again here, not only in the local checks). The role-policy
    read runs with --commit only."""
    fail, note = [], []
    why = env_problem()
    if why:
        (fail if commit else note).append(why)
    try:
        ident = aws("sts", "get-caller-identity")
    except RuntimeError as e:
        return fail + ["could not identify the caller with profile %s: %s" % (caller_profile(), e)], note
    kind = caller_kind(ident)
    note.append("caller: %s (profile %s)" % (kind, caller_profile()))
    if kind is None:
        fail.append("sts get-caller-identity returned no ARN")
    elif kind == "root":
        consent = root_consent_problem() if allow_root else None
        if allow_root and consent is None:
            note.append("the caller is the account root user, allowed by --allow-root: %s at HEAD holds the "
                        "author's dated yes under \"caller_root\"" % APPROVALS_PATH)
        elif allow_root:
            (fail if commit else note).append("the caller is the account root user and --allow-root is refused: %s"
                                              % consent)
        else:
            msg = ("the caller is the account root user; --commit refuses it unless --allow-root is given and %s at "
                   "HEAD holds the author's dated yes under \"caller_root\" (or step 43: launch as a scoped identity, "
                   "AWS_PROFILE=%s)" % (APPROVALS_PATH, CALLER_PROFILE_DEFAULT))
            (fail if commit else note).append(msg)
    if str((ident or {}).get("Account")) != ACCOUNT:
        fail.append("the caller's account is not the bucket's")
    try:
        imgs = (aws("ec2", "describe-images", "--image-ids", AMI) or {}).get("Images") or []
        st = imgs[0].get("State") if imgs else None
        note.append("AMI %s: %s" % (AMI, st or "not found"))
        if st != "available":
            fail.append("AMI %s is not available (%s)" % (AMI, st or "not found"))
    except RuntimeError as e:
        fail.append("could not describe AMI %s: %s" % (AMI, e))
    roles = []
    try:
        prof = aws("iam", "get-instance-profile", "--instance-profile-name", INSTANCE_PROFILE)
        roles = [r["RoleName"] for r in prof["InstanceProfile"]["Roles"]]
        note.append("instance profile %s: %d role(s)" % (INSTANCE_PROFILE, len(roles)))
        if not roles:
            fail.append("instance profile %s has no role" % INSTANCE_PROFILE)
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read instance profile %s: %s" % (INSTANCE_PROFILE, str(e)[:300]))
    try:
        q = aws("service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code", QUOTA_CODE)
        quota = float(q["Quota"]["Value"])
    except (RuntimeError, KeyError, TypeError, ValueError) as e:
        quota = None
        note.append("G and VT on-demand vCPU quota not read: %s" % str(e)[:200])
    used = 0
    try:
        # Every family the G and VT on-demand quota covers (g3 to g6e, gr6, vt1). Spot instances count against the
        # spot quota, not this one, so only on-demand ones are counted; any C11 instance is a refusal either way.
        d = aws("ec2", "describe-instances", "--filters", "Name=instance-type,Values=g*,vt*",
                "Name=instance-state-name,Values=pending,running,stopping,shutting-down")
        gvt = [i for r in (d or {}).get("Reservations", []) for i in r.get("Instances", [])]
        mine = [i for i in gvt if {"Key": "Project", "Value": TAG_PROJECT} in (i.get("Tags") or [])]
        ondemand = [i for i in gvt if i.get("InstanceLifecycle") != "spot"]
        used = sum(int((i.get("CpuOptions") or {}).get("CoreCount", 2)) * int((i.get("CpuOptions") or {}).get(
            "ThreadsPerCore", 2)) for i in ondemand)
        note.append("G and VT instances not terminated: %d (%d on-demand, %d of them C11's), %d on-demand vCPU"
                    % (len(gvt), len(ondemand), len(mine), used))
        if mine:
            fail.append("a C11 instance is already up (%d); one stage at a time" % len(mine))
    except RuntimeError as e:
        fail.append("could not describe instances: %s" % e)
    if quota is not None:
        note.append("G and VT on-demand vCPU quota %d, in use %d (on-demand g* and vt*), this launch %d"
                    % (quota, used, VCPUS))
        if quota < used + VCPUS:
            fail.append("vCPU quota %d can't fit %d more (in use %d)" % (quota, VCPUS, used))
    rc, out, err = s3("ls", s3_uri(stage) + "/", "--recursive")
    if rc not in (0, 1):
        fail.append("could not list the stage's prefix: %s" % redact(err.strip()[-300:]))
    keys = [ln.split()[-1] for ln in out.splitlines() if ln.strip()] if rc == 0 else []
    used_keys = [k for k in keys if not k.endswith("/bundle.tar.gz")]
    note.append("stage prefix %s/: %d object(s)" % (stage_key(stage), len(keys)))
    if used_keys:
        fail.append("the stage's prefix already holds output (%d object(s)): this stage ran before" % len(used_keys))
    if commit and roles:
        try:
            docs = []
            for role in roles:
                for name in aws("iam", "list-role-policies", "--role-name", role)["PolicyNames"]:
                    docs.append(aws("iam", "get-role-policy", "--role-name", role, "--policy-name", name)["PolicyDocument"])
                for p in aws("iam", "list-attached-role-policies", "--role-name", role)["AttachedPolicies"]:
                    ver = aws("iam", "get-policy", "--policy-arn", p["PolicyArn"])["Policy"]["DefaultVersionId"]
                    docs.append(aws("iam", "get-policy-version", "--policy-arn", p["PolicyArn"], "--version-id",
                                    ver)["PolicyVersion"]["Document"])
            arn = "arn:aws:s3:::%s/%s/out/status" % (BUCKET, stage_key(stage))
            for action in ("s3:GetObject", "s3:PutObject"):
                if not E1L.policy_allows(docs, action, arn):
                    fail.append("instance role does not allow %s on the stage's prefix" % action)
        except (RuntimeError, KeyError, TypeError) as e:
            fail.append("could not read the instance role's policies: %s" % str(e)[:300])
    tmp = Path(tempfile.mkdtemp(prefix="c11_dry_"))
    try:
        sp, ud = tmp / "spec.json", tmp / "ud.sh"
        sp.write_text(json.dumps(run_spec(stage, next(iter(SUBNETS.values())))), encoding="ascii")
        with open(ud, "w", encoding="ascii", newline="\n") as f:
            f.write(ud_text)
        try:
            aws("ec2", "run-instances", "--dry-run", "--cli-input-json", "file://" + sp.as_posix(),
                "--user-data", "file://" + ud.as_posix())
            fail.append("RunInstances --dry-run did not answer DryRunOperation")
        except RuntimeError as e:
            if _code(e) == "DryRunOperation":
                note.append("RunInstances --dry-run: DryRunOperation (the request would have succeeded)")
            else:
                fail.append("RunInstances --dry-run refused: %s" % str(e)[-300:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return fail, note


# ------------------------------------------------------------------------------------------ the launch
def acquire_lock(stage):
    p = lock_path(stage)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("REFUSE: %s exists: another --commit is running. If none is (one was killed), delete it."
                         % rel(p))
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), _utc()))


def release_lock(stage):
    try:
        lock_path(stage).unlink()
    except FileNotFoundError:
        pass


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def submit(stage, gz, shas, ud_text, c, opts, probes, kind):
    """Upload the bundle, then one instance through the subnets in order. Writes the launch record (no bucket name,
    no account id). No retry beyond the capacity fallback."""
    tmp = Path(tempfile.mkdtemp(prefix="c11_launch_"))
    try:
        b = tmp / "bundle.tar.gz"
        b.write_bytes(gz)
        rc, _, err = s3("cp", str(b), s3_uri(stage) + "/bundle.tar.gz")
        if rc != 0:
            raise SystemExit("REFUSE: bundle upload failed: %s" % redact(err.strip()[-300:]))
        ud = tmp / "ud.sh"
        with open(ud, "w", encoding="ascii", newline="\n") as f:
            f.write(ud_text)
        inst, misses = None, []
        for az, subnet in SUBNETS.items():
            sp = tmp / "spec.json"
            sp.write_text(json.dumps(run_spec(stage, subnet)), encoding="ascii")
            try:
                inst = aws("ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                           "--user-data", "file://" + ud.as_posix())["Instances"][0]
                break
            except RuntimeError as e:
                code = _code(e)
                if code not in CAPACITY_CODES:
                    raise
                misses.append("%s:%s" % (az, code))
                if code == "VcpuLimitExceeded":
                    break
        if inst is None:
            raise SystemExit("NO CAPACITY, nothing launched: %s" % ", ".join(misses))
        rc_, head = E1L._git("rev-parse", "HEAD")
        rec = dict(stage=stage, instance_id=inst["InstanceId"], instance_type=inst.get("InstanceType", ITYPE),
                   az=(inst.get("Placement") or {}).get("AvailabilityZone"), region=REGION, ami=AMI,
                   s3_key=stage_key(stage), launched_utc=_utc(), git_head=head.decode().strip() if rc_ == 0 else None,
                   bundle_sha256=hashlib.sha256(gz).hexdigest(), files=shas,
                   gates_c11_sha256=shas.get(GATES_PATH),      # the bytes shipped: the committed, stamped blob
                   gates_c11_worktree_sha256=hashlib.sha256((ROOT / GATES_PATH).read_bytes()).hexdigest(),
                   launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   probes=probes, accounts_min=c["accounts"], backstop_min=c["backstop_min"],
                   worst_case_usd=round(c["worst_usd"], 2), approved_usd=float(opts["--approved-usd"]),
                   approval=opts["--approval"], caller=kind, allow_root=bool(opts.get("--allow-root")),
                   approvals_sha256=hashlib.sha256(E1L.blob("HEAD", APPROVALS_PATH) or b"").hexdigest(),
                   capacity_misses=misses)
        _write_json(record_path(stage), rec)
        say("LAUNCHED %s %s %s; record %s" % (rec["instance_id"], rec["instance_type"], rec["az"],
                                              rel(record_path(stage))))
        if misses:
            say("  capacity misses before it: %s" % ", ".join(misses))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------ status and collect
def load_record(stage):
    p = record_path(stage)
    if not p.exists():
        raise SystemExit("no launch record for %s (%s)" % (stage, rel(p)))
    return json.loads(p.read_text(encoding="utf-8"))


def instance_state(rec):
    """The state of the instance this launcher started, by its recorded id only."""
    try:
        d = aws("ec2", "describe-instances", "--instance-ids", rec["instance_id"])
        res = (d or {}).get("Reservations") or []
        return res[0]["Instances"][0]["State"]["Name"] if res else "gone"
    except RuntimeError as e:
        return "gone" if _code(e) == "InvalidInstanceID.NotFound" else "unknown"


def status(stage):
    rec = load_record(stage)
    state = instance_state(rec)
    rc, out, _ = s3("cp", "s3://%s/%s/status" % (BUCKET, rec["s3_key"]), "-")
    rc2, log, _ = s3("cp", "s3://%s/%s/phases.log" % (BUCKET, rec["s3_key"]), "-")
    say("%s %s | status: %s" % (rec["instance_id"], state, out.strip() if rc == 0 and out.strip() else "-"))
    if rc2 == 0:
        for ln in log.splitlines():
            say("  " + ln)
    return 0


def collect(stage, with_adapters=False):
    """After the instance has ended: everything under the stage's prefix except the bundle (and adapter weights,
    unless --with-adapters) -> c11gen/runs/<stage>/, and MANIFEST.sha256 of every file. Prints names of gate
    verdicts and file counts only; sealed files are hashed, never read."""
    rec = load_record(stage)
    state = instance_state(rec)
    if state not in ("terminated", "stopped", "gone"):
        raise SystemExit("REFUSE: instance %s is %s; collect after it has ended" % (rec["instance_id"], state))
    dest = RUNS / stage
    dest.mkdir(parents=True, exist_ok=True)
    args = ["cp", "s3://%s/%s/" % (BUCKET, rec["s3_key"]), str(dest), "--recursive", "--exclude", "bundle.tar.gz"]
    if not with_adapters:
        args += ["--exclude", "*.safetensors"]
    rc, _, err = s3(*args)
    if rc != 0:
        raise SystemExit("download failed: %s" % redact(err.strip()[-300:]))
    files = sorted(p for p in dest.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    with open(dest / "MANIFEST.sha256", "w", encoding="ascii", newline="\n") as f:
        for p in files:
            f.write("%s  %s\n" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(dest).as_posix()))
    say("%d file(s) in c11gen/runs/%s, %d of them sealed; manifest MANIFEST.sha256" %
        (len(files), stage, sum("sealed" in p.parts for p in files)))
    for d in ("x2", "x1"):
        v = dest / "out" / "gates" / ("c11screen_%s_verdict.json" % d)
        if v.is_file():
            j = json.loads(v.read_text(encoding="utf-8"))
            say("gate %s on the instance: %s (%s)" % (d, j.get("verdict"), j.get("reason")))
    say("recompute the screen gates here: python c11gen/gate_screen_c11.py --design x2 --screens %s --out <dir>; "
        "the same with --design x1 --screens rt=c11gen/runs/%s/out/screen_x1. Then gate_probe_c11.py on the probes."
        % (" ".join("%d=c11gen/runs/%s/out/screen_x2_%03d" % (d, stage, d) for d in DOSES), stage))
    return 0


# ------------------------------------------------------------------------------------------ plan output
def print_plan(stage, opts, probes, gz, shas, c):
    rows = phase_table(probes)
    say("C11 screens, stage %s" % stage)
    say("instance  %s (1x L40S 48 GB, %d vCPU), on-demand, %s, subnets %s in order"
        % (ITYPE, VCPUS, REGION, ", ".join(SUBNETS)))
    say("AMI       %s (E2's screen AMI); instance profile %s (E2's, e1/* only)" % (AMI, INSTANCE_PROFILE))
    say("storage   %s/ (bundle.tar.gz, status, phases.log, boot.log, out/)" % s3_uri(stage))
    say("price     USD %.3f/h list (gates_c11.USD_PER_H); %d GB gp3 at USD %.2f/GB-month" % (PRICE, VOLUME_GB,
                                                                                            EBS_USD_GB_MONTH))
    src = bundle_sources()
    say("bundle    %d files: %d repo files (%d from their committed blob at HEAD, %d from the working tree) plus the "
        "generated %s; %.0f KB gzip, sha256 %s (deterministic)"
        % (len(shas), len(bundle_files()), src["HEAD"], src["working tree"], TINY_NAME, len(gz) / 1024.0,
           hashlib.sha256(gz).hexdigest()))
    say("")
    say("%-22s %-4s %8s %14s  %s" % ("phase", "acct", "limit", "plan min", "runs if"))
    for r in rows:
        runs_if = ("%s = 1" % r["cond"]) if r["cond"] else (
            "always; a failure ends the run" if "precheck-failed" in (r["fail"] or "") else "always")
        say("%-22s %-4s %6d m %6.0f-%-6.0f  %s" % (r["name"], r["acct"], r["max_min"], r["lo"], r["hi"], runs_if))
    a = c["accounts"]
    say("")
    say("accounts  X2 %d min (USD %.2f, ceiling %.0f), X1 %d min (USD %.2f, ceiling %.0f); setup counts against X2"
        % (a["X2"], c["account_usd"]["X2"], CEILING_USD["X2"], a["X1"], c["account_usd"]["X1"], CEILING_USD["X1"]))
    say("HARD CAP  backstop shutdown at %d min = %.2f h after boot; billed at most %.2f h with launch and shutdown"
        % (c["backstop_min"], c["backstop_min"] / 60.0, c["worst_h"]))
    say("WORST     USD %.2f (instance %.2f + volume %.2f), if every phase runs to its limit"
        % (c["worst_usd"], c["worst_instance_usd"], c["worst_ebs_usd"]))
    for label, (lo, hi, hlo, hhi) in expected(probes, a).items():
        say("EXPECTED  %-16s USD %5.2f-%5.2f (%.1f-%.1f h)" % (label, lo, hi, hlo, hhi))
    say("  (planning: E2's 6,809 s per 6,400 completions and %.2f s a step at the low end; SFT 2.5x, X2 screens 1.2x and"
        " X1 at twice E2's time per completion and per step at the high end)" % E2_SEC_PER_STEP)
    say("")
    say("decides   X2: GO at the lowest non-zero dose of %s passing S1, S3, P1, P2, P3 and P6, else STOP." % (DOSES,))
    say("          X1: Rule %s, so S1, S3 (X1's), P1, P2 and P3 all required, else STOP." % G.X1_RULE)
    if probes:
        say("          On GO, two open-arm probes per design (X2 seeds %s, X1 seeds %s); P4 and P5 are applied after "
            "--collect by gate_probe_c11.py. A failure is STOP for that design: no other dose, no retry."
            % (G.PROBE_SEEDS["X2"], G.PROBE_SEEDS["X1"]))
    else:
        say("          --no-probes: the run ends after the screen gates; no probe launcher is written yet.")
    say("caps      gates_c11.CAP_USD = %s" % G.CAP_USD)


def parse_args(argv):
    known = {"--plan", "--dry-run", "--commit", "--status", "--collect", "--max-hours", "--no-probes",
             "--show-userdata", "--approved-usd", "--approval", "--with-adapters", "--allow-root"}
    valued = {"--max-hours", "--approved-usd", "--approval"}
    opts, pos = {}, []
    for a in argv:
        if a.startswith("--"):
            k, _, v = a.partition("=")
            if k not in known:
                raise SystemExit("unknown option %s" % k)
            if (k in valued) != ("=" in a):
                raise SystemExit("give %s as --name=value and the others without a value" % ", ".join(sorted(valued)))
            opts[k] = v if k in valued else True
        else:
            pos.append(a)
    if len(pos) > 1:
        raise SystemExit("at most one stage: %s" % ", ".join(STAGES))
    stage = pos[0] if pos else STAGES[0]
    stage_key(stage)
    modes = [m for m in ("--plan", "--dry-run", "--commit", "--status", "--collect") if m in opts]
    if len(modes) != 1:
        raise SystemExit("give exactly one of --plan, --dry-run, --commit, --status, --collect")
    if modes[0] != "--commit" and ("--approved-usd" in opts or "--approval" in opts):
        raise SystemExit("--approved-usd and --approval go with --commit only")
    return stage, modes[0], opts


def main(argv):
    stage, mode, opts = parse_args(argv)
    _SHIPPED.clear()
    if mode == "--status":
        return status(stage)
    if mode == "--collect":
        return collect(stage, "--with-adapters" in opts)
    probes = "--no-probes" not in opts
    c = caps(probes, opts.get("--max-hours"))
    gz, shas = build_bundle()
    ud_text = render(stage, hashlib.sha256(gz).hexdigest(), probes, opts.get("--max-hours"))
    say("MODE %s" % mode.lstrip("-").upper())
    print_plan(stage, opts, probes, gz, shas, c)
    if "--show-userdata" in opts:
        say("----- user data -----\n%s-----" % ud_text)
    local = local_commit_problems(stage, opts, c["worst_usd"])
    if mode == "--plan":
        for f in local:
            say("  --commit would REFUSE: %s" % f)
        say("\nPLAN: no AWS call, nothing uploaded or launched, no file written.")
        return 0
    if mode == "--dry-run":
        for f in local:
            say("  --commit would REFUSE: %s" % f)
        fail, note = aws_checks(stage, ud_text, commit=False, allow_root=bool(opts.get("--allow-root")))
        for n in note:
            say("  aws: %s" % n)
        for f in fail:
            say("  aws: --commit would REFUSE: %s" % f)
        say("\nDRY RUN: read-only AWS calls and RunInstances --dry-run only; nothing uploaded or launched, no file "
            "written in the repository (the request and user data went to a temporary folder, now deleted).")
        return 1 if any("RunInstances --dry-run" in f for f in fail) else 0
    if local:
        raise SystemExit("\n".join("REFUSE: %s" % redact(f) for f in local))
    acquire_lock(stage)
    try:
        if record_path(stage).exists():
            raise SystemExit("REFUSE: stage %s was launched meanwhile" % stage)
        fail, note = aws_checks(stage, ud_text, commit=True, allow_root=bool(opts.get("--allow-root")))
        for n in note:
            say("  aws: %s" % n)
        if fail:
            raise SystemExit("\n".join("REFUSE: %s" % redact(f) for f in fail))
        kind = next((n.split(": ", 1)[1].split(" (")[0] for n in note if n.startswith("caller: ")), None)
        if kind == "root" and not (opts.get("--allow-root") and root_consent_problem() is None):
            raise SystemExit("REFUSE: the caller is the account root user without an allowed --allow-root")
        return submit(stage, gz, shas, ud_text, c, opts, probes, kind)
    finally:
        release_lock(stage)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
