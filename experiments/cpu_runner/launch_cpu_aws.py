import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """CPU runner on AWS EC2: one on-demand c7i.2xlarge per launch runs CPU-only tasks in order, then powers
off. ASCII only. Built to the CPU runner contract of 2026-12-12 (cpu_runner_contract_2026-12-12.md, local only and
gitignored), which binds the shapes; its section 7 rows are cited below by number, and row (7) is the one dated
2026-12-19 (cpu4, cpu5 and the USD 3.00 total). cpu5t, 2026-12-21, checks cpu5's code and timing before cpu5 runs.
cpu5c, 2026-12-22, counts a rounding case in E1b's logs (C1c) and comes with a total of USD 4.00. cpu5s, 2026-12-22,
runs C24's supplement again after it stopped at a bug in cpu5. cpu5x, 2026-12-22, checks that supplement's numbers and
C24's G4 values with programs of their own.

WHAT
  A task list (contract section 4) names, per task, a `python -B <script>` command, its Python (3.12.15 or 3.13.14,
  installed on the instance with uv), exact pins (`uv run --no-project --with ...`), a timeout, the repo-relative
  outputs it writes and the repo-relative inputs it needs. This launcher packs every input into one bundle at its
  repo-relative path (working-tree bytes, MANIFEST.sha256 inside; the APPS train file and the N1 archive go under
  _ext/), uploads the bundle and the task list to s3://<bucket>/e1/cpu/<launch_id>/in/, and launches one instance
  whose user data sets the backstop shutdown first, traps any exit to power off, and runs run_tasks.py (embedded in
  the user data, checked by SHA-256). run_tasks.py runs the tasks with timeouts and uploads each task's outputs, log
  and status as it goes (see its docstring). --collect brings the outputs back into their declared paths only.

  Reused by import from experiments/fr1_lrspike/launch_fr1_aws.py (itself E1b's launcher with FR-1's paths): the
  bucket and its account, the instance profile fr-e1-runner, the us-east-1 subnets, the capacity codes and the
  ClientToken rule, the caller checks (keys in the environment, root, foreign account) and the approval-cell rule
  (a YYYY-MM-DD date and the author's quoted words).

MODES (launch name cpu1, cpu2, cpu3, cpu4, cpu5, cpu5t, cpu5c, cpu5s or cpu5x; contract order, section 7 rows (3),
(4) and (7): cpu1 = c7, c8; cpu2 = c12_fit; cpu3 = c12; cpu4 = j6reads, j6reads_b; cpu5 = kjudge, kjudge_supp; cpu5t =
cpu5checks; cpu5c = c1c_count; cpu5s = kjudge_supp; and cpu5x = kjudge_crosscheck)
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --plan --tasks=<file> [--out=<dir>] [--show-userdata]
        local only: validates the task list, builds the bundle into --out (default: the system temp folder, never
        inside the repository), prints its size, file count, the task list and the worst-case cost, and writes the
        user data scrubbed of the account id (user_data.scrubbed.sh). No AWS call.
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --dry-run --tasks=<file> [--allow-root] [--ami=<id>]
        the plan, then read-only AWS calls only (sts get-caller-identity, pricing get-products, ec2 describe-*,
        iam get-instance-profile and get-role, s3 ls) and a RunInstances --dry-run of the real request. Builds the
        bundle in a temp folder; writes nothing in the repository and uploads nothing.
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --submit --tasks=<file> --allow-root   # SPEND (main)
        every --dry-run check, then uploads bundle.tar.gz and tasks.json, launches one instance and writes
        runs/cpu/<launch_id>/launch.json (plus tasks.json and MANIFEST.sha256 beside it).
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --status [--launch-id=<id>] [--allow-root]
        status.json from S3 and the instance state; per task: state, rc, time. Prints PAST BACKSTOP and exits 2 when
        the instance is still pending or running after backstop + boot slack (the backstop failed; the main session
        terminates it, this launcher never does).
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --collect [--launch-id=<id>] [--allow-root]
        once every task is final (or the instance is down): each out/<task>.tar.gz is checked (members inside the
        task's declared outputs only, no absolute path, no '..', regular files only, no account id or local home
        path inside) and unpacked into the same repo-relative paths; a file that exists with other bytes is a
        conflict and that task writes nothing. Logs (12-digit numbers redacted) and status.json go to
        runs/cpu/<launch_id>/, with collect.json and collected.sha256.

REFUSALS (--submit refuses; --plan and --dry-run print "--submit would REFUSE")
  * a task list that breaks the schema (run_tasks.validate_tasks), a needed path that is missing, excluded (paper/,
    except exactly the four analysis scripts of contract section 7 row (1), spelled as in PAPER_ALLOWED;
    runs/e1b/audit/; .pem and other key or credential files) or outside the repository, an external file whose
    SHA-256 does not start with the contract's prefix;
  * task ids not in the contract's order for the launch name;
  * a worst case above the launch's budget line (cpu1 USD 1.00, cpu2 USD 0.50, cpu3 USD 0.70, cpu4 USD 0.60, cpu5
    USD 0.60, cpu5t USD 0.25, cpu5c USD 0.60, cpu5s and cpu5x USD 0.19), or recorded launches plus this one
    above USD 4.00 in total (USD 2.00 until row (7), 2026-12-19, and USD 3.00 until 2026-12-22), or a second launch
    of the same name, unless every earlier launch of that name failed at setup (SETUP-ONLY RELAUNCH below);
  * cpu3 before cpu2's fit pass is collected (contract section 7 row (4); PREREQUISITE below): exactly one cpu2 launch
    record, its collect.json showing task c12_fit done with rc 0 and its outputs written with no conflict, and every
    declared output of c12_fit listed in its collected.sha256 and on disk with those bytes. That the E1 rows were
    read before cpu3 is a person's step the launcher cannot check (DEVIATIONS.md section 4 of C12);
  * experiments/cpu_runner/approvals.json at HEAD (working tree equal to it) without, for cpu1, cpu2 and cpu3,
      {"launches": {"<name>": {"usd": <the budget line>,
                               "words": "<...> 2026-12-12 \\"Use the AWS instance, go ahead\\""}},
       "caller_root": {"words": "<...> 2026-12-12 \\"Use the AWS instance, go ahead\\""}}
    and, for cpu4 and cpu5 (contract section 7 row (7), 2026-12-19; LAUNCH_WORDS, ROOT_KEY, YES_SINCE below),
      {"launches": {"<name>": {"usd": 0.60,
                               "words": "<...> 2026-12-19 \\"Do everything in aws\\" <...> YYYY-MM-DD \\"<yes>\\""}},
       "caller_root_1219": {"words": "<...> 2026-12-19 \\"Do everything in aws\\" <...> YYYY-MM-DD \\"<yes>\\""}}
    where <yes> is the author's own yes to the launch, dated 2026-12-19 or later (the root line of the launch name
    whenever --allow-root is given); cpu5t needs 2026-12-21 "Run on AWS" in its cell and in caller_root_1221,
    cpu5c needs C1C_WORDS below in its cell and in caller_root_1222, cpu5s needs SUPP_WORDS below in its cell
    and in caller_root_1222s, and cpu5x needs CROSS_WORDS below in its cell and in caller_root_1222x;
    launch_cpu_aws.py, run_tasks.py, or a module the launcher takes its rules from
    (IMPORTED_PATHS: launch_fr1_aws.py, fr1_job.py, e1b_registry.py) not equal to HEAD;
  * for a launch in HEAD_CHECKS (cpu5, cpu5s, cpu5x), a check script not equal to HEAD, a file that its
    pins-added rows name
    (PINS_ADDED) differing from its row, a file in ALSO_AT_HEAD not equal to HEAD (cpu5: the second task's plan and
    script; cpu5c: the count's script and limits; cpu5s: the supplement's files and C24's collected output;
    cpu5x: the check's files, the supplement's plan and output, and two of C24's), a task
    list other than the committed one (TASKS_FILE), or one of its checks failing: cpu5's
    kjudge_needs.py --check-head, which fails when the HEAD record its bundle carries is stale or an input is missing,
    and kjudge_supp.py --check-freeze, which fails when the second task would refuse its own plan. cpu5s runs the
    first one too, and kjudge_supp_task.py --check, which adds that C24's output is the five files cpu5
    collected. cpu5x runs the first one;
  * a root caller without --allow-root (every mode that calls AWS); --allow-root without the root line's words at
    HEAD (FR-1's rule: --submit, --status and --collect refuse at once; --dry-run keeps root refused and lists it);
    keys in the environment; a foreign account;
  * a live list price (pricing get-products) that differs from the pinned one below; no Amazon Linux 2023 x86_64
    AMI; the instance profile missing; a RunInstances --dry-run that does not answer DryRunOperation.

WORST CASE (contract section 1)
  backstop = SETUP_MIN + sum(timeout_min + PER_TASK_PAD_MIN) + END_PAD_MIN minutes. Contract worst case = backstop
  hours x (instance list price + 100 GB gp3 + one public IPv4). The budget check uses backstop + BOOT_SLACK_MIN
  (DELEGATED: launch to the backstop being set), which is never below the contract figure.

OUTPUT NEVER HOLDS THE ACCOUNT ID
  Everything printed and every record written (launch.json, collect.json, status.json, instance_hours.json) passes
  through scrub(), which turns the account id into <acct> and the local home folder into ~; launch.json stores the
  S3 prefix in that form. Collected logs also lose every run of exactly 12 digits (contract section 2), as the
  instance already did before uploading them. --plan writes the user data scrubbed (user_data.scrubbed.sh, for
  reading); the real user data, which names the bucket and so the account id, exists only in the temp folder that
  --dry-run and --submit remove when they end. Not scrubbed: bundle.tar.gz and MANIFEST.sha256 hold working-tree
  bytes and paths as they are (the bundle goes only to the private bucket), and tasks.json is the task list as given.

CASE
  This disk ignores case and the instance's does not. Bundle exclusions and protected output paths are compared up
  to case, and a need whose case differs from the path on disk is refused (the instance would not find it).
"""
import base64
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT / "experiments" / "fr1_lrspike")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import run_tasks as RT  # noqa: E402  the task-spec schema and the instance-side runner (one copy)
import launch_fr1_aws as F  # noqa: E402  bucket, profile, subnets, capacity codes, caller and approval checks

# ---- reused (FR-1's launcher, which took them from E1b's)
BUCKET, ACCOUNT, BUCKET_REGION = F.BUCKET, F.ACCOUNT, F.BUCKET_REGION
INSTANCE_PROFILE = F.PROFILE                   # fr-e1-runner: reads and writes the bucket's e1/ prefix only
CREDENTIAL_ENV = F.CREDENTIAL_ENV
CAPACITY_CODES = F.CAPACITY_CODES
REGION = "us-east-1"
SUBNETS = dict(F.REGIONS[REGION]["subnets"])   # zone -> default subnet (default security group, public IPv4)
UV_VERSION = F.J.UV_VERSION                    # the uv every GPU job pins; the installer URL names it
UV_SHA256 = F.J.UV_WHEEL_SHA256                # PyPI's SHA-256 of that uv's manylinux x86_64 wheel (pip's pin)

# ---- contract section 1
LAUNCH_NAMES = ("cpu1", "cpu2", "cpu3", "cpu4", "cpu5", "cpu5t", "cpu5c", "cpu5s", "cpu5x")
# Each "DELEGATED" mark in this file means: DELEGATED 2026-12-12: chosen by the assistant on the author's
# instruction; he has not read the final text and can veto it. Each "DELEGATED 2026-12-19" mark means the same for
# his instruction of 2026-12-19, "Do everything in aws".
# Contract section 7 row (3), 2026-12-12: N1's prep and the C11 SFT rebuild ran locally, so they are not runner
# tasks; launch 1 runs c7 then c8. Row (4), 2026-12-12, replaces row (3)'s cpu2 line: C12 runs in two passes, so P4's
# fix path stays open; cpu2 runs c12_fit (c12_run.py --fit-only, no E1b row) and cpu3 runs c12 (the full build).
# Budget lines: cpu1 section 1's USD 1.00 (launch1_tasks.json's worst case is USD 0.7960), cpu2 USD 0.50, cpu3 USD
# 0.70. The lines themselves are not summed: cost_problems checks recorded launches (counted_usd: the worst case each
# wrote in runs/cpu/<launch_id>/launch.json, or the bound of a setup-only failure) plus this launch's worst case
# against the total. With the setup-failed cpu1_20261212T1850Z at USD 0.1047, cpu1 again 0.7960, cpu2 0.4042 and
# cpu3 0.4042 come to USD 1.7091 (row (5)), within the USD 2 total of the 2026-12-12 rows.
# Row (7), 2026-12-19 (DELEGATED 2026-12-19): the author's "Do everything in aws" (2026-12-19), given when two jobs
# were stuck on this machine's memory (about 1.1 GB free physical against the 3 GB the memory rule needs), moves
# them here: cpu4 runs j6reads then j6reads_b (J6 item 9's free reads: the primary script, then the blind second
# script), cpu5 runs kjudge (C24's K-judge analysis). Budget lines USD 0.60 each, and TOTAL_USD goes from 2.00 to
# 3.00. Recorded USD 1.7091 + cpu4 0.5161 (30 + 30 min) + cpu5 at most 0.5597 (its 70 min cap) = USD 2.7849; at the
# two lines, 1.7091 + 0.60 + 0.60 = USD 2.9091.
# 2026-12-21, before cpu5 launched: cpu5 gets a second task, kjudge_supp (C24's supplement; it reads what kjudge just
# wrote, so it runs after it). With 40 + 18 min cpu5 is USD 0.5037 and the total USD 2.7289; both lines stand.
# 2026-12-21: cpu5t, one task (cpu5checks, cpu5_checks.py) that times cpu5's two scripts at full size on synthetic
# runs and runs their tests on Linux, before cpu5. The author's yes: "Run on AWS", to "Run the test-and-timing launch
# on AWS, worst case USD 0.25?". 20 min is USD 0.2487; with cpu4 and cpu5 the total is USD 2.9776.
# 2026-12-22: cpu5c, one task (c1c_count, experiments/c1c_count/): how often E1b's logs hold a group of 8 equal
# rewards whose float32 mean isn't exact, under limits fixed before the count. The author's yes: "yes, raise it to
# USD 4 and run the count", to a question naming one run at most USD 0.60 and a total of USD 4. 10 min is USD
# 0.1866, so with cpu4, cpu5t and cpu5 the total is USD 3.1642.
# 2026-12-22: cpu5s, one task (kjudge_supp, started by kjudge_supp_task.py): C24's supplement, which stopped at a bug
# in cpu5 (experiments/kjudge_supp/DEVIATIONS.md). The author's yes: "Yes, launch it", to "Launch the C24 supplement
# once on AWS, worst case USD 0.19?". 10 min is USD 0.1866, so with every launch above the total is USD 3.3508.
# 2026-12-22: cpu5x, one task (kjudge_crosscheck): the supplement's numbers and C24's three G4 values, counted
# again by programs written from the plans' text (experiments/kjudge_crosscheck/README.md). The author's yes:
# "yes, run the judge check once on AWS", to "Can I run that judge check once on AWS, for at most USD 0.19?".
# 10 min is USD 0.1866, so with every launch above the total is USD 3.5373.
# cpu1, cpu2, cpu3 and their rules are unchanged; neither new name has a prerequisite, and the setup-only relaunch
# rule below applies to every name, the new ones included.
CONTRACT_ORDER = {"cpu1": ("c7", "c8"), "cpu2": ("c12_fit",), "cpu3": ("c12",),
                  "cpu4": ("j6reads", "j6reads_b"), "cpu5": ("kjudge", "kjudge_supp"),
                  "cpu5t": ("cpu5checks",), "cpu5c": ("c1c_count",), "cpu5s": ("kjudge_supp",),
                  "cpu5x": ("kjudge_crosscheck",)}
BUDGET_USD = {"cpu1": 1.00, "cpu2": 0.50, "cpu3": 0.70,      # worst case per launch, at most
              "cpu4": 0.60, "cpu5": 0.60, "cpu5t": 0.25, "cpu5c": 0.60, "cpu5s": 0.19, "cpu5x": 0.19}
# Row (4)'s order, checked by local_problems (DELEGATED, added 2026-12-12 after review): cpu3 needs cpu2's task
# c12_fit collected, done (rc 0) and installed, so the full build cannot be submitted before the fit pass's rows
# exist here. cpu4 and cpu5 read none of each other's outputs and have no entry.
PREREQUISITE = {"cpu3": ("cpu2", "c12_fit")}
TOTAL_USD = 4.00                               # every CPU launch together, worst case (USD 2.00 until row (7),
                                               # USD 3.00 until 2026-12-22)
# SETUP-ONLY RELAUNCH (contract section 7 row (5), DELEGATED, added 2026-12-12 after cpu1_20261212T1850Z): launch
# cpu1's setup stopped when the uv installer fetch got HTTP 403 twice, so the runner set c7 and c8 to rc 90
# (RC_SETUP) and powered off before any task started; no C7 or C8 number exists. A name may launch again only when
# --collect found every earlier launch of it ended with every task failed at rc RC_SETUP (setup_failed). Such a
# launch counts toward TOTAL_USD at a bound on what it cost, not its worst case (counted_usd): the hours from
# submitted_utc (written after RunInstances returned) to first_ended_utc (the first --collect that saw it terminated
# or gone; kept on later collects, older records fall back to collected_utc) plus BOOT_SLACK_MIN, at its recorded
# prices. "stopped" never qualifies: a stopped instance keeps its volume and bills on.
BOUND_ENDED = ("terminated", "gone")
INSTANCE_TYPE = "c7i.2xlarge"
PRICE_USD_H = 0.357          # pricing get-products 2026-12-12: on-demand Linux, shared, us-east-1, eff. 2026-12-01
GP3_USD_GB_MONTH = 0.08      # pricing get-products 2026-12-12: EBS:VolumeUsage.gp3, us-east-1
GP3_MONTH_H = 720            # DELEGATED: a 30-day month (AWS's per-second prorating example); 730 would cost less
IPV4_USD_H = 0.005           # pricing get-products 2026-12-12: USE1-PublicIPv4:InUseAddress
VOLUME_GB = 100
SETUP_MIN = 10               # DELEGATED: bundle download and unpack, uv and Python install
PER_TASK_PAD_MIN = 3         # DELEGATED: kill grace (1 min) plus packing and uploading one task's outputs
END_PAD_MIN = 2              # DELEGATED: last uploads before the power-off
BOOT_SLACK_MIN = 5           # DELEGATED: launch to the backstop being set, billed but not under the backstop
KILL_GRACE_S = 60
MAX_BUNDLE_BYTES = 6 * 1024 ** 3
MAX_OUT_BYTES = 4 * 1024 ** 3
MAX_OUT_FILES = 200000
USER_DATA_MAX = 16384        # EC2's limit on raw user data

# ---- paths and approvals
S3_ROOT = "e1/cpu"
RUNS_DIR = ROOT / "runs" / "cpu"
LOCK = RUNS_DIR / "launch.lock"
APPROVALS_PATH = "experiments/cpu_runner/approvals.json"
LAUNCHER_PATH = "experiments/cpu_runner/launch_cpu_aws.py"
RUNNER_PATH = "experiments/cpu_runner/run_tasks.py"
# The modules this launcher imports its safety rules from (caller and approval rules, BUCKET, ACCOUNT, profile,
# ClientToken; the uv version): --submit needs each to equal HEAD, as it does the launcher and the runner.
IMPORTED_PATHS = ("experiments/fr1_lrspike/launch_fr1_aws.py", "experiments/fr1_lrspike/fr1_job.py",
                  "experiments/e1b_registry.py")
# Per launch name, checks of the launch's own that --dry-run and --submit run here, read-only and with no AWS call,
# and that must each exit 0. cpu5's bundle carries kjudge_head_record.json, which stands in for git on the instance;
# only this machine can compare it with git at HEAD (experiments/kjudge_e1b/DEVIATIONS.md section 1 item 2;
# 2026-12-21). The second is the supplement's own freeze check, which would otherwise first fail on the instance.
HEAD_CHECKS = {"cpu5": (("experiments/kjudge_e1b/kjudge_needs.py", "--check-head"),
                        ("experiments/kjudge_supp/kjudge_supp.py", "--check-freeze")),
               "cpu5s": (("experiments/kjudge_e1b/kjudge_needs.py", "--check-head"),
                         ("experiments/kjudge_supp/kjudge_supp_task.py", "--check")),
               "cpu5x": (("experiments/kjudge_e1b/kjudge_needs.py", "--check-head"),)}
# Per launch name, the committed task list that --tasks must equal, so a stale or edited list can't use up the launch.
TASKS_FILE = {"cpu5": "experiments/cpu_runner/launch5_tasks.json",
              "cpu5t": "experiments/cpu_runner/launch5t_tasks.json",
              "cpu5c": "experiments/cpu_runner/launch5c_tasks.json",
              "cpu5s": "experiments/cpu_runner/launch5s_tasks.json",
              "cpu5x": "experiments/cpu_runner/launch5x_tasks.json"}
# The file whose rows "ADD <path> <LF SHA-256> ..." pin that launch's added code, the check script included. The rows
# are compared here with this file's own code, so the check script does not vouch for itself.
PINS_ADDED = {n: "experiments/kjudge_e1b/DEVIATIONS.md" for n in ("cpu5", "cpu5s", "cpu5x")}
_ADD_ROW = re.compile(r"^ADD (\S+) ([0-9a-f]{64}) ", re.M)
# Files of that launch no row above names, which must equal HEAD too: the supplement's frozen plan and its script, so
# neither can run before it is committed. For cpu5c, the count's script and the file that fixes its limits. For cpu5s,
# the supplement's files, its starter included, and the five output files of C24 that it reads. For cpu5x, every
# input that cpu5's first task didn't have: the check's four files, the supplement's plan and output, and the two of
# C24's files that it checks. cpu5x's --check-head covers the rest.
ALSO_AT_HEAD = {"cpu5": ("experiments/kjudge_supp/PRESPEC.md", "experiments/kjudge_supp/PRESPEC.sha256",
                         "experiments/kjudge_supp/kjudge_supp.py"),
                "cpu5t": ("experiments/cpu_runner/cpu5_checks.py",),
                "cpu5c": ("experiments/c1c_count/c1c_count_rev2c.py", "experiments/c1c_count/CUTOFF_REV2.md",
                          "experiments/c1c_count/CUTOFF_REV2.sha256"),
                "cpu5s": ("experiments/kjudge_supp/PRESPEC.md", "experiments/kjudge_supp/PRESPEC.sha256",
                          "experiments/kjudge_supp/kjudge_supp.py", "experiments/kjudge_supp/kjudge_supp_task.py") +
                tuple("experiments/kjudge_e1b/out/" + n for n in (
                    "channels.json", "gates.json", "inputs.json", "report.txt", "secondary.json")),
                "cpu5x": tuple("experiments/kjudge_crosscheck/" + n for n in (
                    "blind2.py", "g4_count.py", "compare.py", "crosscheck_task.py")) +
                tuple("experiments/kjudge_supp/" + n for n in (
                    "PRESPEC.md", "out/supp.json", "out/supp_report.txt")) +
                ("experiments/kjudge_e1b/out/gates.json", "experiments/kjudge_e1b/out/channels.json")}
AUTHOR_WORDS = '2026-12-12 "Use the AWS instance, go ahead"'    # 12-12 rows: cpu1, cpu2, cpu3, caller_root
AWS_WORDS = '2026-12-19 "Do everything in aws"'                  # row (7): cpu4, cpu5, caller_root_1219
CHECK_WORDS = '2026-12-21 "Run on AWS"'                          # cpu5t, caller_root_1221: his yes to that launch
C1C_WORDS = '2026-12-22 "yes, raise it to USD 4 and run the count"'   # cpu5c, caller_root_1222: his yes to it
SUPP_WORDS = '2026-12-22 "Yes, launch it"'                       # cpu5s, caller_root_1222s: his yes to that launch
CROSS_WORDS = '2026-12-22 "yes, run the judge check once on AWS"'   # cpu5x, caller_root_1222x: his yes to it
# Per launch name, the author's words its approval cell must hold (LAUNCH_WORDS) and the approvals.json line whose
# words --allow-root needs (ROOT_KEY). DELEGATED 2026-12-19: cpu4 and cpu5 get a root line of their own,
# caller_root_1219, so the 12-12 caller_root line, given for at most USD 2 in total, stays as it was written and keeps
# serving cpu1, cpu2 and cpu3.
LAUNCH_WORDS = {"cpu1": AUTHOR_WORDS, "cpu2": AUTHOR_WORDS, "cpu3": AUTHOR_WORDS, "cpu4": AWS_WORDS,
                "cpu5": AWS_WORDS, "cpu5t": CHECK_WORDS, "cpu5c": C1C_WORDS, "cpu5s": SUPP_WORDS,
                "cpu5x": CROSS_WORDS}
ROOT_KEY = {"cpu1": "caller_root", "cpu2": "caller_root", "cpu3": "caller_root", "cpu4": "caller_root_1219",
            "cpu5": "caller_root_1219", "cpu5t": "caller_root_1221", "cpu5c": "caller_root_1222",
            "cpu5s": "caller_root_1222s", "cpu5x": "caller_root_1222x"}
# DELEGATED 2026-12-19: "Do everything in aws" is the instruction, not a yes to a launch and its worst case, which
# the main session still needs before it runs --dry-run, --submit, --status or --collect. So a cpu4 or cpu5 cell,
# and its root line, must also quote that yes: one more `YYYY-MM-DD "<words>"`, dated YES_SINCE[name] or later,
# besides AWS_WORDS itself (dated_quotes, words_problem).
YES_SINCE = {"cpu4": "2026-12-19", "cpu5": "2026-12-19"}
# Data from outside the repository (contract section 3): bundle path -> (parts under the home folder, SHA-256 prefix)
EXT_SOURCES = {
    "_ext/apps/train.jsonl": (("data", "apps", "train.jsonl"), "45e82ef2"),
    "_ext/n1_source1/which-loopholes-eval-logs-v1.tar.gz":
        (("data", "n1_source1", "which-loopholes-eval-logs-v1.tar.gz"), "c75d9059"),
}
# Never in a bundle (contract section 3), whatever a task needs.
EXCLUDE_PREFIXES = ("paper", "runs/e1b/audit")
# Contract section 7 row (1), 2026-12-12: C7 (and C8, through experiments/e1_primary.py) import these four analysis
# scripts from the gitignored paper/ folder. Exactly these four files may go in a bundle (code only; the bucket is
# private), each as a need of its own. The match is exact and case-sensitive (Paper/analysis/_common.py is still
# excluded), need_problem also wants the path's case on disk, and every other path under paper/ (a folder need such
# as paper/analysis, another script, any draft, .tex or .md file) stays excluded.
PAPER_ALLOWED = ("paper/analysis/_common.py", "paper/analysis/detection_metrics.py",
                 "paper/analysis/grid_benchmark.py", "paper/analysis/threshold_sweep.py")
EXCLUDE_DIR_NAMES = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".worktrees", ".claude",
                     ".aws", ".ssh", ".venv", "venv"}
EXCLUDE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".ppk", ".pyc", ".pyo")
EXCLUDE_NAMES = {".env", "credentials", "credentials.json", ".netrc", ".pypirc", "settings.local.json",
                 "launch.lock"}
EXCLUDE_NAME_PREFIXES = ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", ".env.")
DOWN = ("shutting-down", "terminated", "stopping", "stopped", "gone")
ENDED = ("terminated", "stopped", "gone")
MODES = ("--plan", "--dry-run", "--submit", "--status", "--collect")


# ------------------------------------------------------------------------------------------
# output: never the account id, never the home folder
def scrub(text):
    """The account id -> <acct>, the home folder -> ~. Only those exact values: a blanket 12-digit rule would also
    hit SHA-256 hex strings in the records (logs get that rule too, in scrub_log)."""
    text = str(text).replace(ACCOUNT, "<acct>")
    home = Path.home()
    for h in sorted({str(home), home.as_posix(), str(home).replace("\\", "\\\\")}, key=len, reverse=True):
        text = re.sub(re.escape(h), "~", text, flags=re.I)
    return text


def scrub_log(text):
    """For logs (contract section 2): every run of exactly 12 digits, then scrub()."""
    return scrub(RT.redact(str(text)))


def say(msg=""):
    print(scrub(msg), flush=True)


def write_json(path, obj):
    """Atomic, LF, ASCII, scrubbed (no account id, no home folder)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(scrub(json.dumps(obj, indent=1)) + "\n")
    os.replace(tmp, path)


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_launch_id(name, now=None):
    now = now or datetime.now(timezone.utc)
    return "%s_%s" % (name, now.strftime("%Y%m%dT%H%MZ"))


LAUNCH_ID_RE = re.compile(r"(?:%s)_\d{8}T\d{4}Z" % "|".join(LAUNCH_NAMES))


def launch_key(launch_id):
    if not LAUNCH_ID_RE.fullmatch(launch_id or ""):
        raise ValueError("launch id %r is not <name>_<yyyymmddThhmmZ> for a name in %s"
                         % (launch_id, "/".join(LAUNCH_NAMES)))
    return "%s/%s" % (S3_ROOT, launch_id)


def s3_uri(launch_id, *rest):
    return "/".join(["s3://%s/%s" % (BUCKET, launch_key(launch_id))] + list(rest))


def sha256_file(path):
    return RT.sha256_file(str(path))


# ------------------------------------------------------------------------------------------
# cost (contract section 1)
def _prices(price, gp3, ipv4):
    return (PRICE_USD_H if price is None else price, GP3_USD_GB_MONTH if gp3 is None else gp3,
            IPV4_USD_H if ipv4 is None else ipv4)


def hourly(price=None, gp3=None, ipv4=None):
    """USD per hour of one instance: list price + 100 GB gp3 + one public IPv4 (the pinned prices by default)."""
    price, gp3, ipv4 = _prices(price, gp3, ipv4)
    return price + VOLUME_GB * gp3 / GP3_MONTH_H + ipv4


def backstop_min(tasks):
    return SETUP_MIN + sum(t["timeout_min"] + PER_TASK_PAD_MIN for t in tasks) + END_PAD_MIN


def worst_case(tasks, price=None, gp3=None, ipv4=None):
    price, gp3, ipv4 = _prices(price, gp3, ipv4)
    b = backstop_min(tasks)
    h = hourly(price, gp3, ipv4)
    billed = b + BOOT_SLACK_MIN
    return {"backstop_min": b, "billed_min": billed, "usd_per_h": h,
            "contract_usd": b / 60.0 * h, "usd": billed / 60.0 * h,
            "parts_usd": {"instance": billed / 60.0 * price, "gp3": billed / 60.0 * VOLUME_GB * gp3 / GP3_MONTH_H,
                          "ipv4": billed / 60.0 * ipv4}}


def max_timeout_sum(name, n_tasks, price=None):
    """The largest sum of timeout_min that n_tasks tasks may have under the launch's budget line."""
    total_min = math.floor(BUDGET_USD[name] / hourly(price) * 60 + 1e-9)
    return total_min - BOOT_SLACK_MIN - SETUP_MIN - END_PAD_MIN - n_tasks * PER_TASK_PAD_MIN


def cost_problems(name, tasks, recorded_usd):
    wc = worst_case(tasks)
    fail = []
    if wc["usd"] > BUDGET_USD[name] + 1e-9:
        fail.append("worst case USD %.4f is above %s's budget line USD %.2f (timeouts sum to %d min; at most %d fit)"
                    % (wc["usd"], name, BUDGET_USD[name], sum(t["timeout_min"] for t in tasks),
                       max_timeout_sum(name, len(tasks))))
    if recorded_usd + wc["usd"] > TOTAL_USD + 1e-9:
        fail.append("recorded CPU launches USD %.4f + this launch USD %.4f is above the USD %.2f total"
                    % (recorded_usd, wc["usd"], TOTAL_USD))
    return fail


# ------------------------------------------------------------------------------------------
# the bundle (contract section 3)
def ext_local(key):
    return Path.home().joinpath(*EXT_SOURCES[key][0])


def excluded(rel):
    """None when rel may go in a bundle, else why not. Compared up to case: this disk ignores case, so Runs/e1b/audit
    or PAPER/x name the same files as runs/e1b/audit and paper/x. The one exception is an exact, case-sensitive match
    with one of the four PAPER_ALLOWED files (contract section 7 row (1)); the other rules still apply to it."""
    c = rel.casefold()
    parts = c.split("/")
    for pre in EXCLUDE_PREFIXES:
        if RT.under(c, pre.casefold()) and not (pre == "paper" and rel in PAPER_ALLOWED):
            return "under %s/" % pre if pre != "paper" else \
                "under paper/ (only the four files of contract section 7 row (1) may go in, each named exactly)"
    if any(p in EXCLUDE_DIR_NAMES for p in parts):
        return "a cache, VCS, environment or credentials folder"
    name = parts[-1]
    if name.endswith(EXCLUDE_SUFFIXES) or name in EXCLUDE_NAMES or name.startswith(EXCLUDE_NAME_PREFIXES):
        return "a key, credential or bytecode file"
    return None


def need_problem(rel, root=None):
    """None when the bundle can hold the needed path rel, else why not."""
    root = Path(root or ROOT)
    if rel.startswith("_ext/") or rel == "_ext":
        if rel not in EXT_SOURCES:
            return "is not a known external file (%s)" % ", ".join(sorted(EXT_SOURCES))
        return None if ext_local(rel).is_file() else "the local copy ~/%s is missing" % "/".join(EXT_SOURCES[rel][0])
    why = excluded(rel)
    if why:
        return "is excluded from every bundle (%s)" % why
    p = root.joinpath(*rel.split("/"))
    if p.is_symlink():
        return "is a symbolic link"
    if not p.exists():
        return "does not exist in the working tree"
    try:
        real = p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return "resolves outside the repository"
    if real != rel:     # this disk ignores case, the instance's does not: the task would read a path not there
        return "differs from the path on disk (%s) in case or form" % real
    if rel in PAPER_ALLOWED and not p.is_file():
        return "is one of the four paper/analysis files of contract section 7 row (1) but not a regular file"
    return None


def gather(tasks, root=None):
    """-> ({bundle path: local Path}, [(skipped path, why)]) for every task's needs. A need the bundle cannot hold
    (need_problem) is a refusal here too, so a direct call cannot skip validate_tasks's check."""
    root = Path(root or ROOT)
    files, skipped = {}, []
    for need in sorted({n for t in tasks for n in t["needs"]}):
        why = RT.rel_path_problem(need) or need_problem(need, root)
        if why:
            raise SystemExit("REFUSE: the bundle cannot hold need %s: %s" % (need, why))
        if need in EXT_SOURCES:
            files[need] = ext_local(need)
            continue
        p = root.joinpath(*need.split("/"))
        if p.is_file():
            files[need] = p
            continue
        for d, dirs, fs in os.walk(p):
            rel_d = Path(d).relative_to(root).as_posix()
            keep = []
            for x in sorted(dirs):
                rel = rel_d + "/" + x
                why = excluded(rel) or ("a symbolic link" if os.path.islink(os.path.join(d, x)) else None)
                (skipped.append((rel, why)) if why else keep.append(x))
            dirs[:] = keep
            for x in sorted(fs):
                rel = rel_d + "/" + x
                full = os.path.join(d, x)
                why = excluded(rel) or ("a symbolic link" if os.path.islink(full) else None) \
                    or (None if os.path.isfile(full) else "not a regular file")
                if why:
                    skipped.append((rel, why))
                else:
                    files[rel] = Path(full)
    return files, skipped


def _tarinfo(name, size):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = size, 0, 0o644, 0, 0, "", ""
    return ti


def build_bundle(tasks, out_dir, root=None):
    """bundle.tar.gz and tasks.json in out_dir. Deterministic: sorted members, fixed mtime, no owner names, a gzip
    header with no name or time. MANIFEST.sha256 (`<sha256>  <path>` per file) is the first member.
    -> dict (path, bytes, sha256, files, skipped, manifest_sha256, tasks_path, tasks_sha256), or SystemExit."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, skipped = gather(tasks, root)
    hashes = {}
    for name in sorted(files):
        hashes[name] = sha256_file(files[name])
        if name in EXT_SOURCES and not hashes[name].startswith(EXT_SOURCES[name][1]):
            raise SystemExit("REFUSE: %s (local copy ~/%s) has SHA-256 %s..., not the contract's %s..."
                             % (name, "/".join(EXT_SOURCES[name][0]), hashes[name][:8], EXT_SOURCES[name][1]))
    manifest = "".join("%s  %s\n" % (hashes[n], n) for n in sorted(files)).encode("ascii")
    path = out_dir / "bundle.tar.gz"
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                tf.addfile(_tarinfo("MANIFEST.sha256", len(manifest)), io.BytesIO(manifest))
                for name in sorted(files):
                    with open(files[name], "rb") as f:
                        tf.addfile(_tarinfo(name, os.path.getsize(files[name])), f)
    size = path.stat().st_size
    if size > MAX_BUNDLE_BYTES:
        raise SystemExit("REFUSE: the bundle is %.2f GB, above %.0f GB" % (size / 1e9, MAX_BUNDLE_BYTES / 1e9))
    tasks_path = out_dir / "tasks.json"
    with open(tasks_path, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(tasks, indent=1) + "\n")
    with open(out_dir / "MANIFEST.sha256", "wb") as f:
        f.write(manifest)
    return {"path": path, "bytes": size, "sha256": sha256_file(path), "files": len(files), "skipped": skipped,
            "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "tasks_path": tasks_path,
            "tasks_sha256": sha256_file(tasks_path)}


# ------------------------------------------------------------------------------------------
# user data
USER_DATA = r"""#!/bin/bash
# CPU runner instance, launch __LAUNCH_ID__ (experiments/cpu_runner/launch_cpu_aws.py). The backstop first; then
# run_tasks.py runs in/tasks.json in order with timeouts; any exit powers the instance off, and so terminates it.
set -u
shutdown -h +__BACKSTOP_MIN__
DEADLINE=$(( $(date +%s) + __BACKSTOP_MIN__ * 60 ))
trap 'shutdown -h now' EXIT
trap 'exit 143' TERM INT HUP
export AWS_DEFAULT_REGION=__REGION__
export HOME="${HOME:-/root}"
mkdir -p /work/logs && cd /work || exit 1
exec >> /work/logs/_runner.log 2>&1
echo "boot $(date -u +%FT%TZ); backstop +__BACKSTOP_MIN__ min"
python3 -B -c 'import base64, gzip, hashlib, sys
b = gzip.decompress(base64.b64decode(sys.argv[1]))
if hashlib.sha256(b).hexdigest() != sys.argv[2]:
    sys.exit("run_tasks.py does not match its SHA-256")
open("/work/run_tasks.py", "wb").write(b)' "__RUNNER_B64__" "__RUNNER_SHA256__" || exit 1
python3 -B /work/run_tasks.py run --s3 "__S3_LAUNCH__" --work /work --deadline "$DEADLINE" \
  --uv-version __UV_VERSION__ --uv-sha256 __UV_SHA256__ --tasks-sha256 __TASKS_SHA256__ \
  --bundle-sha256 __BUNDLE_SHA256__ --task-pad-s __TASK_PAD_S__ --kill-grace-s __KILL_GRACE_S__
echo "runner exit $? $(date -u +%FT%TZ)"
"""
_UD_KEYS = ("__LAUNCH_ID__", "__BACKSTOP_MIN__", "__REGION__", "__RUNNER_B64__", "__RUNNER_SHA256__",
            "__S3_LAUNCH__", "__UV_VERSION__", "__UV_SHA256__", "__TASKS_SHA256__", "__BUNDLE_SHA256__",
            "__TASK_PAD_S__", "__KILL_GRACE_S__")


def runner_bytes():
    return (ROOT / RUNNER_PATH).read_bytes()


def render(launch_id, backstop, tasks_sha256, bundle_sha256, runner=None):
    """The instance's user data. Every placeholder is used and none is left; ASCII; under EC2's 16 KB."""
    runner = runner_bytes() if runner is None else runner
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(runner)
    subs = {"__LAUNCH_ID__": launch_id, "__BACKSTOP_MIN__": str(int(backstop)), "__REGION__": BUCKET_REGION,
            "__RUNNER_B64__": base64.b64encode(raw.getvalue()).decode("ascii"),
            "__RUNNER_SHA256__": hashlib.sha256(runner).hexdigest(), "__S3_LAUNCH__": s3_uri(launch_id),
            "__UV_VERSION__": UV_VERSION, "__UV_SHA256__": UV_SHA256, "__TASKS_SHA256__": tasks_sha256,
            "__BUNDLE_SHA256__": bundle_sha256,
            "__TASK_PAD_S__": str(PER_TASK_PAD_MIN * 60), "__KILL_GRACE_S__": str(KILL_GRACE_S)}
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
    if len(ud) >= USER_DATA_MAX:
        raise RuntimeError("user data is %d bytes, EC2's limit is %d" % (len(ud), USER_DATA_MAX))
    return ud


def run_spec(launch_id, ami, subnet, token):
    """RunInstances input: one on-demand c7i.2xlarge, the runner profile, terminate on shutdown, 100 GB gp3 on the
    AMI's root device, IMDSv2, the subnet's default security group, no key pair."""
    tags = [{"Key": "Name", "Value": "fr-cpu-" + launch_id}, {"Key": "Project", "Value": "flight-recorder-cpu"},
            {"Key": "Launch", "Value": launch_id}]
    return {"ImageId": ami["id"], "InstanceType": INSTANCE_TYPE, "MinCount": 1, "MaxCount": 1,
            "IamInstanceProfile": {"Name": INSTANCE_PROFILE}, "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": ami["root_device"], "Ebs": {
                "VolumeSize": VOLUME_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required", "HttpEndpoint": "enabled"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": tags},
                                  {"ResourceType": "volume", "Tags": tags}],
            "SubnetId": subnet, "ClientToken": token}


# ------------------------------------------------------------------------------------------
# AWS: one gate for every call
_STATE = {"mode": None, "allow_root": False, "caller": None, "root_refusal": None,    # allow_root: set by main() only
          "name": None}                                                             # the launch name, for messages
ALLOWED = {"--plan": set(), "--dry-run": {"read", "dry"}, "--status": {"read", "download"},
           "--collect": {"read", "download"}, "--submit": {"read", "dry", "upload", "launch"}}
READ_ONLY = {("sts", "get-caller-identity"), ("pricing", "get-products"), ("iam", "get-role"),
             ("iam", "get-instance-profile"), ("s3", "ls")}


def classify(args):
    """read (free, read-only), dry (RunInstances --dry-run), upload or download (s3 cp), launch, or other."""
    if len(args) < 2:
        return "other"
    svc, op = args[0], args[1]
    if (svc, op) in READ_ONLY or (svc == "ec2" and op.startswith("describe-")):
        return "read"
    if (svc, op) == ("ec2", "run-instances"):
        return "dry" if "--dry-run" in args else "launch"
    if (svc, op) == ("s3", "cp") and len(args) >= 4:
        src, dst = args[2], args[3]
        if dst.startswith("s3://") and not src.startswith("s3://"):
            return "upload"
        if src.startswith("s3://") and not dst.startswith("s3://"):
            return "download"
    return "other"


def caller_profile():
    return os.environ.get("AWS_PROFILE") or "default"


def aws_argv(args, region=REGION):
    exe = shutil.which("aws") or "aws"
    if args[0] == "s3":
        quiet = [] if args[1] == "ls" else ["--only-show-errors"]
        return [exe, *args, "--region", BUCKET_REGION, *quiet, "--profile", caller_profile()]
    return [exe, *args, "--region", region, "--output", "json", "--profile", caller_profile()]


def _run(argv):
    """The one place a process starts for AWS (the tests replace it)."""
    return subprocess.run(argv, capture_output=True, text=True)


def run_aws(args, region=REGION):
    """-> CompletedProcess. Refuses a call the mode does not allow; checks the caller before the first call."""
    kind = classify(args)
    mode = _STATE["mode"]
    if kind not in ALLOWED.get(mode, set()):
        raise SystemExit("REFUSE: a %s AWS call (aws %s) is not allowed in %s" % (kind, " ".join(args[:2]), mode))
    if tuple(args[:2]) != ("sts", "get-caller-identity"):
        check_caller()
    return _run(aws_argv(args, region))


def aws_json(args, region=REGION):
    r = run_aws(args, region)
    if r.returncode != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), (r.stderr or "").strip()[-600:]))
    return json.loads(r.stdout) if (r.stdout or "").strip() else None


def caller_problem(ident, allow_root):
    """FR-1's rule (launch_fr1_aws.caller_problem): an ARN of the bucket's account, root only with allow_root."""
    why = F.caller_problem(ident, allow_root)
    if why and "root user" in why:
        key = ROOT_KEY.get(_STATE.get("name"))
        line = ("\"%s\"" % key) if key else ("\"caller_root\" (cpu1 to cpu3), \"caller_root_1219\" (cpu4, cpu5), "
                                             "\"caller_root_1221\" (cpu5t), \"caller_root_1222\" (cpu5c), "
                                             "\"caller_root_1222s\" (cpu5s) or \"caller_root_1222x\" (cpu5x)")
        return ("the caller is the account root user; pass --allow-root with the author's words under %s in %s at "
                "HEAD" % (line, APPROVALS_PATH))
    return why


def check_caller():
    """Keys in the environment are refused; then sts get-caller-identity: root only with --allow-root, the bucket's
    account only. -> "root" or "iam" (never the ARN)."""
    if _STATE["caller"]:
        return _STATE["caller"]
    keys = [k for k in CREDENTIAL_ENV if os.environ.get(k)]
    if keys:
        raise SystemExit("REFUSE: %s set in the environment; unset it so every call uses profile %s"
                         % (", ".join(keys), caller_profile()))
    r = run_aws(["sts", "get-caller-identity"], BUCKET_REGION)
    if r.returncode != 0:
        raise SystemExit("REFUSE: aws sts get-caller-identity failed with profile %s: %s"
                         % (caller_profile(), (r.stderr or "").strip()[-300:]))
    try:
        ident = json.loads(r.stdout)
    except ValueError:
        ident = None
    why = caller_problem(ident, _STATE["allow_root"])
    if why:
        if _STATE.get("root_refusal") and "root user" in why:
            why += " (--allow-root was given, but %s)" % _STATE["root_refusal"]
        raise SystemExit("REFUSE: " + why)
    arn = ident["Arn"]
    _STATE["caller"] = "root" if arn.endswith(":root") else "iam"
    return _STATE["caller"]


def code_of(err):
    return F._code(err)


# ---- read-only checks
LOCATION = "US East (N. Virginia)"


def _tm(field, value):
    return "Type=TERM_MATCH,Field=%s,Value=%s" % (field, value)


def ondemand_prices(resp, usagetype=None):
    """Distinct positive on-demand USD prices in a pricing get-products answer (optionally one usagetype)."""
    out = set()
    for s in (resp or {}).get("PriceList", []):
        p = json.loads(s) if isinstance(s, str) else s
        if usagetype and p.get("product", {}).get("attributes", {}).get("usagetype") != usagetype:
            continue
        for term in p.get("terms", {}).get("OnDemand", {}).values():
            for dim in term.get("priceDimensions", {}).values():
                v = float(dim.get("pricePerUnit", {}).get("USD", 0) or 0)
                if v > 0:
                    out.add(round(v, 10))
    return sorted(out)


def live_prices():
    """-> (prices dict, problems). The pinned prices must equal AWS's list prices today."""
    fail = []
    q = {"instance": (["pricing", "get-products", "--service-code", "AmazonEC2", "--filters",
                       _tm("instanceType", INSTANCE_TYPE), _tm("location", LOCATION), _tm("operatingSystem", "Linux"),
                       _tm("tenancy", "Shared"), _tm("preInstalledSw", "NA"), _tm("capacitystatus", "Used")],
                      None, PRICE_USD_H),
         "gp3": (["pricing", "get-products", "--service-code", "AmazonEC2", "--filters",
                  _tm("volumeApiName", "gp3"), _tm("location", LOCATION), _tm("productFamily", "Storage")],
                 "EBS:VolumeUsage.gp3", GP3_USD_GB_MONTH),
         "ipv4": (["pricing", "get-products", "--service-code", "AmazonVPC", "--filters", _tm("location", LOCATION),
                   _tm("usagetype", "USE1-PublicIPv4:InUseAddress")], "USE1-PublicIPv4:InUseAddress", IPV4_USD_H)}
    got = {}
    for key, (args, usage, pinned) in q.items():
        try:
            vals = ondemand_prices(aws_json(args, "us-east-1"), usage)
        except (RuntimeError, ValueError) as e:
            fail.append("pricing get-products (%s) failed: %s" % (key, str(e)[-200:]))
            continue
        if len(vals) != 1:
            fail.append("pricing get-products (%s) gave %d prices, not one: %s" % (key, len(vals), vals))
        elif abs(vals[0] - pinned) > 1e-9:
            fail.append("the %s list price is USD %s now, the launcher pins USD %s: update the pin and plan again"
                        % (key, vals[0], pinned))
        got[key] = vals[0] if len(vals) == 1 else None
    return got, fail


AMI_NAME = re.compile(r"^al2023-ami-2023\.\d+\.\d+\.\d+-kernel-[0-9.]+-x86_64$")


def choose_ami(resp, image_id=None):
    """The newest Amazon Linux 2023 x86_64 EBS image (or image_id, checked the same way) -> dict, or None."""
    ok = []
    for im in (resp or {}).get("Images", []):
        if (AMI_NAME.match(im.get("Name") or "") and im.get("Architecture") == "x86_64"
                and im.get("State") == "available" and im.get("RootDeviceType") == "ebs"
                and im.get("ImageOwnerAlias") == "amazon" and im.get("RootDeviceName")
                and (image_id is None or im.get("ImageId") == image_id)):
            ok.append(im)
    if not ok:
        return None
    im = max(ok, key=lambda x: (x.get("CreationDate") or "", x.get("ImageId")))
    return {"id": im["ImageId"], "name": im["Name"], "created": im.get("CreationDate"),
            "root_device": im["RootDeviceName"]}


def find_ami(image_id=None):
    args = ["ec2", "describe-images", "--owners", "amazon"]
    if image_id:
        args += ["--image-ids", image_id]
    else:
        args += ["--filters", "Name=name,Values=al2023-ami-2023.*-kernel-*-x86_64", "Name=architecture,Values=x86_64",
                 "Name=state,Values=available", "Name=root-device-type,Values=ebs"]
    return choose_ami(aws_json(args), image_id)


def profile_problems():
    fail = []
    try:
        prof = aws_json(["iam", "get-instance-profile", "--instance-profile-name", INSTANCE_PROFILE])
        roles = [r.get("RoleName") for r in prof["InstanceProfile"]["Roles"]]
        if roles != [INSTANCE_PROFILE]:
            fail.append("instance profile %s holds roles %s, not [%s]" % (INSTANCE_PROFILE, roles, INSTANCE_PROFILE))
        role = aws_json(["iam", "get-role", "--role-name", INSTANCE_PROFILE])["Role"]
        if "ec2.amazonaws.com" not in json.dumps(role.get("AssumeRolePolicyDocument")):
            fail.append("role %s is not assumable by EC2" % INSTANCE_PROFILE)
    except (RuntimeError, KeyError, TypeError) as e:
        fail.append("could not read instance profile %s: %s" % (INSTANCE_PROFILE, str(e)[-300:]))
    return fail


def offered_subnets():
    """[(zone, subnet)] of the reused subnets whose zone offers c7i.2xlarge, in their usual order."""
    d = aws_json(["ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                  "--filters", "Name=instance-type,Values=" + INSTANCE_TYPE])
    zones = {o.get("Location") for o in (d or {}).get("InstanceTypeOfferings", [])}
    return [(z, s) for z, s in SUBNETS.items() if z in zones]


def dry_run_problem(spec_path, ud_path):
    try:
        aws_json(["ec2", "run-instances", "--dry-run", "--cli-input-json", "file://" + Path(spec_path).as_posix(),
                  "--user-data", "file://" + Path(ud_path).as_posix()])
        return "RunInstances --dry-run did not answer DryRunOperation"
    except RuntimeError as e:
        return None if code_of(e) == "DryRunOperation" else "RunInstances --dry-run refused: %s" % str(e)[-300:]


def client_token(launch_id, bundle_sha256, subnet):
    return F.client_token("cpu|%s|%s" % (launch_id, bundle_sha256), REGION, subnet)


# ------------------------------------------------------------------------------------------
# git (read-only) and approvals
def git_head():
    return F.resolve("HEAD")


def head_problem(rel):
    """None when the working-tree file equals its blob at HEAD."""
    return F.same_as_commit(rel, "HEAD")


def approvals_at_head():
    """(approvals.json at HEAD as a dict or None, why not or None)."""
    why = head_problem(APPROVALS_PATH)
    if why:
        return None, "%s %s" % (APPROVALS_PATH, why)
    raw = F.blob("HEAD", APPROVALS_PATH)
    try:
        appr = json.loads(raw.decode("utf-8")) if raw is not None else None
    except (ValueError, UnicodeDecodeError):
        appr = None
    if not isinstance(appr, dict):
        return None, "%s is not committed at HEAD as a JSON object" % APPROVALS_PATH
    return appr, None


_DATED_QUOTE = re.compile(r'(\d{4}-\d{2}-\d{2}) "([^"]+)"')


def dated_quotes(cell):
    """Every `YYYY-MM-DD "<words>"` in an approval cell, as `YYYY-MM-DD "<words>"` strings with their dates."""
    return [(d, '%s "%s"' % (d, q)) for d, q in _DATED_QUOTE.findall(cell if isinstance(cell, str) else "")]


def words_problem(cell, name="cpu1"):
    """None when an approval cell of launch name (its launches line or its root line) holds a YYYY-MM-DD date and the
    author's quoted words (FR-1's rule), the author's words LAUNCH_WORDS[name] and, for a name in YES_SINCE, his yes:
    another `YYYY-MM-DD "<words>"` dated YES_SINCE[name] or later. Else why not."""
    why = F.approval_problem(cell)
    if why:
        return why
    need = LAUNCH_WORDS[name]
    if need not in cell:
        return "does not hold the author's words %s" % need
    since = YES_SINCE.get(name)
    if since and not any(d >= since and dq != need for d, dq in dated_quotes(cell)):
        return ("holds %s, his instruction, but not his yes to the launch: another `YYYY-MM-DD \"<his words>\"`, "
                "dated %s or later (contract section 7 row (7), 2026-12-19)" % (need, since))
    return None


def root_consent_problem(name="cpu1"):
    """None when approvals.json at HEAD holds the launch name's root line, ROOT_KEY[name]: {"words": ...}, with the
    author's dated, quoted words (FR-1's root_consent_problem, plus the words words_problem wants for name), else
    why --allow-root is refused."""
    appr, why = approvals_at_head()
    if why:
        return why
    key = ROOT_KEY[name]
    cr = appr.get(key)
    why = words_problem(cr.get("words"), name) if isinstance(cr, dict) else "is missing"
    return None if why is None else "%s %s %s" % (APPROVALS_PATH, key, why)


def approvals_problems(appr, name, root):
    """Refusals from approvals.json for launch name; root: the caller is (or may be) the root user."""
    if not isinstance(appr, dict):
        return ["%s is not a JSON object" % APPROVALS_PATH]
    fail = []
    launches = appr.get("launches")
    cell = launches.get(name) if isinstance(launches, dict) else None
    if not isinstance(cell, dict):
        fail.append("%s has no approval for launch %s (\"launches\": {\"%s\": {\"usd\", \"words\"}})"
                    % (APPROVALS_PATH, name, name))
    else:
        usd = cell.get("usd")
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or abs(float(usd) - BUDGET_USD[name]) > 1e-9:
            fail.append("%s launches.%s.usd is %r, not the budget line %.2f" % (APPROVALS_PATH, name, usd,
                                                                               BUDGET_USD[name]))
        why = words_problem(cell.get("words"), name)
        if why:
            fail.append("%s launches.%s.words %s" % (APPROVALS_PATH, name, why))
    if root:
        key = ROOT_KEY[name]
        cr = appr.get(key)
        why = words_problem(cr.get("words"), name) if isinstance(cr, dict) else "is missing"
        if why:
            fail.append("%s %s %s" % (APPROVALS_PATH, key, why))
    return fail


# ------------------------------------------------------------------------------------------
# launch records
def launch_dirs(name=None):
    if not RUNS_DIR.is_dir():
        return []
    return sorted(d for d in RUNS_DIR.iterdir() if d.is_dir() and (d / "launch.json").is_file()
                  and (name is None or d.name.startswith(name + "_")))


def collect_record(d):
    """runs/cpu/<launch_id>/collect.json as a dict, or None when it is missing or unreadable."""
    try:
        col = json.loads((d / "collect.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return col if isinstance(col, dict) else None


def setup_failed(d, rec=None):
    """True when --collect found launch d's instance ended and every launched task failed at rc RC_SETUP: setup
    stopped before any task started, so no task ran and no output exists (SETUP-ONLY RELAUNCH)."""
    col = collect_record(d)
    if col is None or col.get("instance_state") not in BOUND_ENDED:
        return False
    try:
        rec = rec or json.loads((d / "launch.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    ids = rec.get("task_ids") if isinstance(rec, dict) else None
    tasks = col.get("tasks")
    if not isinstance(ids, list) or not ids or not isinstance(tasks, dict) or sorted(tasks) != sorted(ids):
        return False
    return all(isinstance(e, dict) and e.get("state") == "failed" and e.get("rc") == RT.RC_SETUP
               and e.get("outputs") == "no out/%s.tar.gz" % tid and e.get("log") == "missing"
               for tid, e in tasks.items())


def counted_usd(d, rec):
    """USD launch d counts toward TOTAL_USD: its recorded worst case; for a setup-only failure, the smaller of that
    and the bound (first_ended_utc - submitted_utc + BOOT_SLACK_MIN) x its recorded hourly price. A record with no
    usable worst case counts its name's budget line (TOTAL_USD for an unknown name)."""
    wc = rec.get("worst_case_usd")
    if isinstance(wc, bool) or not isinstance(wc, (int, float)) or not math.isfinite(wc) or wc <= 0:
        wc = BUDGET_USD.get(rec.get("name") or d.name.split("_")[0], TOTAL_USD)
    wc = float(wc)
    if not setup_failed(d, rec):
        return wc
    col = collect_record(d)
    t0 = F._parse_utc(rec.get("submitted_utc"))
    t1 = F._parse_utc(col.get("first_ended_utc") or col.get("collected_utc"))
    p = rec.get("price_usd")
    if t0 is None or t1 is None or t1 < t0 or not isinstance(p, dict):
        return wc
    try:
        rate = (float(p["instance_h"]) + float(p["volume_gb"]) * float(p["gp3_gb_month"]) / float(p["gp3_month_h"])
                + float(p["ipv4_h"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return wc
    hours = (t1 - t0).total_seconds() / 3600.0 + BOOT_SLACK_MIN / 60.0
    return min(wc, hours * rate)


def live_launch_dirs(name):
    """The launch records of name that are not setup-only failures."""
    out = []
    for d in launch_dirs(name):
        try:
            rec = json.loads((d / "launch.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = None
        if not (isinstance(rec, dict) and setup_failed(d, rec)):
            out.append(d)
    return out


def recorded_usd():
    total = 0.0
    for d in launch_dirs():
        rec = json.loads((d / "launch.json").read_text(encoding="utf-8"))
        total += counted_usd(d, rec)
    return total


def find_launch(name, launch_id=None):
    """-> (launch dir, record). One launch per name, unless --launch-id names one."""
    if launch_id:
        launch_key(launch_id)
        if not launch_id.startswith(name + "_"):
            raise SystemExit("REFUSE: launch id %s is not a %s launch" % (launch_id, name))
        dirs = [RUNS_DIR / launch_id] if (RUNS_DIR / launch_id / "launch.json").is_file() else []
    else:
        dirs = launch_dirs(name)
    if len(dirs) != 1:
        raise SystemExit("REFUSE: %d launch record(s) for %s under runs/cpu/; name one with --launch-id"
                         % (len(dirs), launch_id or name))
    return dirs[0], json.loads((dirs[0] / "launch.json").read_text(encoding="utf-8"))


def acquire_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("REFUSE: runs/cpu/launch.lock exists: another --submit is running. If none is (one was "
                         "killed), delete the file and run this again.")
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write("pid %d, since %s\n" % (os.getpid(), utc()))


def release_lock():
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass


# ------------------------------------------------------------------------------------------
# plan, dry run, submit
def load_tasks(path):
    if not path:
        raise SystemExit("REFUSE: --tasks=<file> is required")
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit("REFUSE: the task list %s could not be read as JSON: %s" % (path, e))


def out_dir_for(name, opts, mode):
    if mode == "--plan" and opts.get("--out"):
        d = Path(opts["--out"]).resolve()
    else:
        d = Path(tempfile.mkdtemp(prefix="cpu_runner_%s_" % name))
    try:
        d.relative_to(ROOT.resolve())
        raise SystemExit("REFUSE: the bundle folder %s is inside the repository" % d)
    except ValueError:
        pass
    return d


def print_tasks(tasks):
    say("%-10s %-8s %7s %5s  %s" % ("task", "python", "timeout", "pins", "command / needs / outputs"))
    for t in tasks:
        say("%-10s %-8s %5d m %5d  %s" % (t["id"], t["python"], t["timeout_min"], len(t["with"]), " ".join(t["cmd"])))
        say("%-36s needs:   %s" % ("", ", ".join(t["needs"]) or "-"))
        say("%-36s outputs: %s" % ("", ", ".join(t["outputs"])))


def print_cost(name, tasks):
    wc = worst_case(tasks)
    say("cost: %s on-demand USD %.3f/h + %d GB gp3 USD %.4f/h + public IPv4 USD %.3f/h = USD %.6f/h"
        % (INSTANCE_TYPE, PRICE_USD_H, VOLUME_GB, VOLUME_GB * GP3_USD_GB_MONTH / GP3_MONTH_H, IPV4_USD_H,
           wc["usd_per_h"]))
    say("backstop: %d min = setup %d + tasks (%s) + pad %d x %d + end %d"
        % (wc["backstop_min"], SETUP_MIN, " + ".join(str(t["timeout_min"]) for t in tasks), PER_TASK_PAD_MIN,
           len(tasks), END_PAD_MIN))
    say("worst case (contract formula, backstop hours): USD %.4f" % wc["contract_usd"])
    say("worst case (budget check, backstop + %d min boot slack): USD %.4f (instance %.4f, gp3 %.4f, IPv4 %.4f); "
        "%s budget line USD %.2f; the timeouts may sum to at most %d min"
        % (BOOT_SLACK_MIN, wc["usd"], wc["parts_usd"]["instance"], wc["parts_usd"]["gp3"], wc["parts_usd"]["ipv4"],
           name, BUDGET_USD[name], max_timeout_sum(name, len(tasks))))
    return wc


def collected_sums(d):
    """runs/cpu/<launch_id>/collected.sha256 -> {repo-relative path: SHA-256}; {} when it is absent."""
    p = d / "collected.sha256"
    if not p.is_file():
        return {}
    out = {}
    for ln in p.read_text(encoding="ascii").splitlines():
        h, _, rel = ln.partition("  ")
        if re.fullmatch(r"[0-9a-f]{64}", h) and rel:
            out[rel] = h
    return out


def prerequisite_problems(name, root=None):
    """[] when the launch name has no prerequisite (PREREQUISITE) or the one it has is met; else why not. Met means:
    exactly one launch record of the earlier name, its tasks.json the launched one, its collect.json showing the task
    done with rc 0 and its outputs written or already there with no conflict, and every declared output of the task
    holding at least one file in collected.sha256, each on disk under the repository with exactly those bytes. Local
    files only; no AWS call."""
    if name not in PREREQUISITE:
        return []
    root = Path(root or ROOT)
    pre, tid = PREREQUISITE[name]
    head = "%s runs only after %s's task %s is collected with its outputs installed (contract section 7 row (4))" % (
        name, pre, tid)
    dirs = live_launch_dirs(pre)
    if len(dirs) != 1:
        return ["%s: %d %s launch record(s) under runs/cpu/ that did not fail at setup" % (head, len(dirs), pre)]
    d = dirs[0]
    try:
        rec = json.loads((d / "launch.json").read_text(encoding="utf-8"))
        tasks = local_tasks(d, rec)
    except (OSError, ValueError) as e:
        return ["%s: runs/cpu/%s unreadable (%s)" % (head, d.name, e)]
    except SystemExit as e:
        return ["%s: %s" % (head, str(e.code).replace("REFUSE: ", ""))]
    t = next((x for x in tasks if isinstance(x, dict) and x.get("id") == tid), None)
    if t is None:
        return ["%s: runs/cpu/%s/tasks.json has no task %s" % (head, d.name, tid)]
    cp = d / "collect.json"
    if not cp.is_file():
        return ["%s: runs/cpu/%s has no collect.json (run %s --collect first)" % (head, d.name, pre)]
    try:
        col = json.loads(cp.read_text(encoding="utf-8"))
        e = col["tasks"][tid]
    except (OSError, ValueError, KeyError, TypeError):
        return ["%s: runs/cpu/%s/collect.json names no task %s" % (head, d.name, tid)]
    if not isinstance(e, dict) or e.get("state") != "done" or e.get("rc") != 0:
        return ["%s: collect.json has %s as %s, rc %s, not done with rc 0" % (
            head, tid, e.get("state") if isinstance(e, dict) else e, e.get("rc") if isinstance(e, dict) else None)]
    o = e.get("outputs")
    if not isinstance(o, dict) or o.get("conflicts") != 0 or not (o.get("written", 0) + o.get("same", 0)):
        return ["%s: collect.json has %s's outputs as %r, not written with no conflict" % (head, tid, o)]
    sums = collected_sums(d)
    fail = []
    for out in t["outputs"]:
        mine = sorted(n for n in sums if RT.under(n, out))
        if not mine:
            fail.append("%s: %s is not in runs/cpu/%s/collected.sha256" % (head, out, d.name))
        for n in mine:
            f = root.joinpath(*n.split("/"))
            if not f.is_file():
                fail.append("%s: %s is not on disk" % (head, n))
            elif sha256_file(f) != sums[n]:
                fail.append("%s: %s differs from the bytes collected" % (head, n))
    return fail


def _head_check_run(argv):
    """(exit code, what it printed) of one HEAD_CHECKS script on this machine; tests replace this."""
    r = subprocess.run([sys.executable, "-B"] + argv, cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=600)
    return r.returncode, " ".join((r.stdout + " " + r.stderr).split())


def pins_added_problems(name):
    """[] when every file named by the launch's PINS_ADDED rows equals its row (CRLF read as LF) and one of them is
    the launch's own check script."""
    if name not in PINS_ADDED:
        return []
    f = ROOT / PINS_ADDED[name]
    rows = _ADD_ROW.findall(f.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")) if f.is_file() else []
    bad = []
    first = HEAD_CHECKS[name][0][0]
    if first not in [p for p, _sha in rows]:
        bad.append("%s has no ADD row for %s" % (PINS_ADDED[name], first))
    for p, sha in rows:
        g = ROOT / p
        if not g.is_file() or hashlib.sha256(g.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != sha:
            bad.append("%s is not the file its row in %s pins" % (p, PINS_ADDED[name]))
    return bad


def head_check_problems(name):
    """This launch name's HEAD_CHECKS and ALSO_AT_HEAD: [] when it has neither, or when its check scripts and its
    ALSO_AT_HEAD files equal HEAD and every script exits 0."""
    checks = HEAD_CHECKS.get(name, ())
    paths = list(dict.fromkeys([c[0] for c in checks] + list(ALSO_AT_HEAD.get(name, ()))))
    bad = ["%s %s (%s runs only the committed one)" % (p, why, name) for p, why in (
        (p, head_problem(p)) for p in paths) if why]
    bad = bad or pins_added_problems(name)
    if bad:
        return bad
    for rel, *args in checks:
        try:
            rc, said = _head_check_run([str(ROOT / rel)] + args)
        except (OSError, subprocess.TimeoutExpired) as e:
            bad.append("%s %s did not finish (%s)" % (rel, " ".join(args), type(e).__name__))
            continue
        if rc != 0:
            bad.append("%s %s exited %d: %s" % (rel, " ".join(args), rc, said[-600:] or "no output"))
    return bad


def task_list_problems(name, tasks):
    """[] when this launch name has no TASKS_FILE, or its tasks are exactly that file's at HEAD."""
    if name not in TASKS_FILE:
        return []
    raw = F.blob("HEAD", TASKS_FILE[name])
    try:
        same = raw is not None and json.loads(raw.decode("utf-8")) == tasks
    except ValueError:
        same = False
    return [] if same else ["the task list is not %s as committed at HEAD" % TASKS_FILE[name]]


def local_problems(name, tasks, root_possible):
    """Refusals --submit would make that need no AWS call (git is read locally)."""
    fail = []
    ids = tuple(t["id"] for t in tasks)
    if ids != CONTRACT_ORDER[name]:
        fail.append("task ids %s are not the contract's order for %s: %s" % (list(ids), name,
                                                                             list(CONTRACT_ORDER[name])))
    live = live_launch_dirs(name)
    if live:
        fail.append("%s was launched before (%s); each launch name launches once (again only after a launch whose "
                    "setup failed before any task started)" % (name, ", ".join(d.name for d in live)))
    fail += prerequisite_problems(name)
    fail += cost_problems(name, tasks, recorded_usd())
    appr, why = approvals_at_head()
    fail += [why] if why else approvals_problems(appr, name, root_possible)
    for rel in (LAUNCHER_PATH, RUNNER_PATH) + IMPORTED_PATHS:
        why = head_problem(rel)
        if why:
            fail.append("%s %s (the runner that launches, and the modules it takes its rules from, must be the "
                        "committed ones)" % (rel, why))
    fail += task_list_problems(name, tasks) + head_check_problems(name)
    return fail


def cmd_launch(name, opts, mode):
    tasks = load_tasks(opts.get("--tasks"))
    bad = RT.validate_tasks(tasks, need_problem)
    if bad:
        for b in bad:
            say("REFUSE: %s" % b)
        raise SystemExit("REFUSE: the task list breaks the contract (%d problem(s)); nothing built" % len(bad))
    fail = local_problems(name, tasks, root_possible=("--allow-root" in opts))
    out = out_dir_for(name, opts, mode)
    if mode == "--plan":
        return launch_steps(name, tasks, opts, mode, fail, out)
    try:
        return launch_steps(name, tasks, opts, mode, fail, out)
    finally:
        shutil.rmtree(out, ignore_errors=True)       # --dry-run and --submit: the temp bundle folder goes


def launch_steps(name, tasks, opts, mode, fail, out):
    say("CPU runner %s %s: %d task(s) from %s" % (name, mode, len(tasks), opts["--tasks"]))
    print_tasks(tasks)
    b = build_bundle(tasks, out)
    say("bundle: %s, %d bytes (%.1f MB), %d files + MANIFEST.sha256, sha256 %s"
        % (b["path"], b["bytes"], b["bytes"] / 1e6, b["files"], b["sha256"]))
    say("tasks.json: %s, sha256 %s" % (b["tasks_path"], b["tasks_sha256"]))
    paper = sorted({n for t in tasks for n in t["needs"] if n in PAPER_ALLOWED})
    say("paper/ files in the bundle (contract section 7 row (1), listed in MANIFEST.sha256): %d of %d%s"
        % (len(paper), len(PAPER_ALLOWED), (": " + ", ".join(paper)) if paper else ""))
    if b["skipped"]:
        say("left out of the bundle: %d path(s), first: %s" % (len(b["skipped"]), "; ".join(
            "%s (%s)" % s for s in b["skipped"][:5])))
    wc = print_cost(name, tasks)
    launch_id = new_launch_id(name)
    ud = render(launch_id, wc["backstop_min"], b["tasks_sha256"], b["sha256"])
    if mode == "--plan":    # for reading only: the bucket as fr-deploy-<acct>, so --out never holds the account id
        ud_path, ud_text = out / "user_data.scrubbed.sh", scrub(ud)
    else:                   # the real one, only in the temp folder that cmd_launch removes
        ud_path, ud_text = out / "user_data.sh", ud
    with open(ud_path, "w", encoding="ascii", newline="\n") as f:
        f.write(ud_text)
    say("user data: %d bytes (limit %d), backstop shutdown -h +%d first, power off on any exit; %s"
        % (len(ud), USER_DATA_MAX, wc["backstop_min"], ud_path.name))
    if "--show-userdata" in opts:
        say("----- user data (embedded runner elided) -----")
        say(re.sub(r'"[A-Za-z0-9+/=]{200,}"', '"<run_tasks.py, gzip+base64>"', ud) + "-----")
    words = "... %s%s" % (LAUNCH_WORDS[name], " ... YYYY-MM-DD \"<his yes>\" (%s or later)" % YES_SINCE[name]
                                                  if name in YES_SINCE else "")
    words = words.replace('"', '\\"')
    say("approvals.json at HEAD must hold: {\"launches\": {\"%s\": {\"usd\": %.2f, \"words\": \"%s\"}}%s}"
        % (name, BUDGET_USD[name], words,
           ", \"%s\": {\"words\": \"%s\"}" % (ROOT_KEY[name], words) if "--allow-root" in opts else ""))
    if mode == "--plan":
        for f in fail:
            say("  --submit would REFUSE: %s" % f)
        say("PLAN: no AWS call, nothing uploaded or launched, nothing written in the repository.")
        return 0
    return aws_part(name, tasks, opts, mode, fail, b, wc, launch_id, ud_path, out)


def aws_part(name, tasks, opts, mode, fail, b, wc, launch_id, ud_path, out):
    submitting = mode == "--submit"
    if submitting and fail:
        raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
    caller = check_caller()
    say("caller: %s (profile %s)" % ("the account root user" if caller == "root" else "an IAM identity",
                                     caller_profile()))
    aws_fail = []
    prices, why = live_prices()
    aws_fail += why
    say("list prices now: instance %s, gp3 %s per GB-month, IPv4 %s per hour"
        % (prices.get("instance"), prices.get("gp3"), prices.get("ipv4")))
    ami = find_ami(opts.get("--ami"))
    if ami is None:
        aws_fail.append("no Amazon Linux 2023 x86_64 EBS image found%s" % (" for %s" % opts["--ami"]
                                                                          if opts.get("--ami") else ""))
    else:
        say("AMI: %s %s (created %s, root %s)" % (ami["id"], ami["name"], ami["created"], ami["root_device"]))
    aws_fail += profile_problems()
    subnets = offered_subnets()
    say("zones offering %s among the subnets: %s" % (INSTANCE_TYPE, ", ".join(z for z, _ in subnets) or "NONE"))
    if not subnets:
        aws_fail.append("no reused us-east-1 subnet is in a zone that offers %s" % INSTANCE_TYPE)
    r = run_aws(["s3", "ls", "s3://%s/%s/" % (BUCKET, S3_ROOT)])
    prior = [ln.split()[-1] for ln in (r.stdout or "").splitlines() if ln.strip()] if r.returncode == 0 else []
    say("prior launch prefixes under e1/cpu/: %s" % (", ".join(prior) or "none"))
    if launch_id + "/" in prior:
        aws_fail.append("s3 prefix e1/cpu/%s/ already exists" % launch_id)
    if ami is not None and subnets:
        spec_path = out / "spec_dry.json"
        z0, s0 = subnets[0]
        dry_token = client_token(launch_id + "-dry", b["sha256"], s0)
        spec_path.write_text(json.dumps(run_spec(launch_id, ami, s0, dry_token)), encoding="ascii")
        why = dry_run_problem(spec_path, ud_path)
        say("RunInstances --dry-run in %s: %s" % (z0, why or "DryRunOperation (allowed)"))
        if why:
            aws_fail.append(why)
    if not submitting:
        for f in fail + aws_fail:
            say("  --submit would REFUSE: %s" % f)
        say("DRY RUN: nothing uploaded or launched, no launch record written.")
        return 0
    if aws_fail:
        raise SystemExit("\n".join("REFUSE: %s" % f for f in aws_fail))
    return submit(name, tasks, b, wc, launch_id, ud_path, out, ami, subnets, prices, caller)


def submit(name, tasks, b, wc, launch_id, ud_path, out, ami, subnets, prices, caller):
    """Upload bundle and tasks.json, launch one instance through the offered subnets (capacity misses move on),
    write runs/cpu/<launch_id>/launch.json."""
    for local, key in ((b["path"], "in/bundle.tar.gz"), (b["tasks_path"], "in/tasks.json")):
        r = run_aws(["s3", "cp", str(local), s3_uri(launch_id, key)])
        if r.returncode != 0:
            raise SystemExit("REFUSE: upload of %s failed: %s" % (key, (r.stderr or "").strip()[-300:]))
    r = run_aws(["s3", "ls", s3_uri(launch_id, "in") + "/"])
    sizes = {ln.split()[-1]: int(ln.split()[-2]) for ln in (r.stdout or "").splitlines() if len(ln.split()) >= 4}
    if sizes.get("bundle.tar.gz") != b["bytes"] or sizes.get("tasks.json") != b["tasks_path"].stat().st_size:
        raise SystemExit("REFUSE: the uploaded sizes %s do not match the local files; nothing launched" % sizes)
    say("uploaded in/bundle.tar.gz and in/tasks.json to %s" % s3_uri(launch_id))
    misses = []
    for zone, subnet in subnets:
        sp = out / "spec.json"
        sp.write_text(json.dumps(run_spec(launch_id, ami, subnet, client_token(launch_id, b["sha256"], subnet))),
                      encoding="ascii")
        try:
            inst = aws_json(["ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                             "--user-data", "file://" + Path(ud_path).as_posix()])["Instances"][0]
        except RuntimeError as e:
            code = code_of(e)
            if code not in CAPACITY_CODES:
                raise SystemExit("REFUSE: RunInstances in %s failed: %s" % (zone, str(e)[-300:]))
            misses.append("%s:%s" % (zone, code))
            if code == "VcpuLimitExceeded":
                break
            continue
        rec = launch_record(name, tasks, b, wc, launch_id, inst, zone, subnet, ami, prices, caller, ud_path, misses)
        d = RUNS_DIR / launch_id
        write_json(d / "launch.json", rec)
        shutil.copyfile(b["tasks_path"], d / "tasks.json")
        shutil.copyfile(out / "MANIFEST.sha256", d / "MANIFEST.sha256")
        say("LAUNCHED %s: %s in %s (%s); record runs/cpu/%s/launch.json%s"
            % (launch_id, inst["InstanceId"], zone, INSTANCE_TYPE, launch_id,
               "; capacity misses before it: " + ", ".join(misses) if misses else ""))
        say("backstop: the instance powers off by itself %d min after boot at the latest; worst case USD %.4f"
            % (wc["backstop_min"], wc["usd"]))
        return 0
    raise SystemExit("NOT LAUNCHED: no capacity in any zone (%s). The uploaded inputs stay under %s; run --submit "
                     "again later (a new launch id)." % (", ".join(misses), s3_uri(launch_id, "in")))


def launch_record(name, tasks, b, wc, launch_id, inst, zone, subnet, ami, prices, caller, ud_path, misses):
    appr, _ = approvals_at_head()
    words = ((appr or {}).get("launches") or {}).get(name, {}).get("words") if isinstance(appr, dict) else None
    return {"launch_id": launch_id, "name": name, "instance_id": inst["InstanceId"], "region": REGION,
            "availability_zone": zone, "subnet": subnet, "instance_type": INSTANCE_TYPE, "market": "on-demand",
            "ami": ami, "submitted_utc": utc(), "s3": scrub(s3_uri(launch_id)), "caller": caller,
            "git_head": git_head(), "bundle": {"sha256": b["sha256"], "bytes": b["bytes"], "files": b["files"],
                                               "manifest_sha256": b["manifest_sha256"]},
            "tasks_sha256": b["tasks_sha256"], "task_ids": [t["id"] for t in tasks],
            "runner_sha256": hashlib.sha256(runner_bytes()).hexdigest(),
            "user_data_sha256": sha256_file(ud_path), "uv_version": UV_VERSION,
            "uv_wheel_sha256": UV_SHA256,
            "backstop_min": wc["backstop_min"], "boot_slack_min": BOOT_SLACK_MIN,
            "price_usd": {"instance_h": PRICE_USD_H, "gp3_gb_month": GP3_USD_GB_MONTH, "gp3_month_h": GP3_MONTH_H,
                          "ipv4_h": IPV4_USD_H, "volume_gb": VOLUME_GB, "checked_live": prices, "checked_utc": utc()},
            "worst_case_usd": round(wc["usd"], 6), "worst_case_contract_usd": round(wc["contract_usd"], 6),
            "budget_usd": BUDGET_USD[name], "total_budget_usd": TOTAL_USD, "capacity_misses": misses,
            "approval_words": words}


# ------------------------------------------------------------------------------------------
# status and collect
_GMT = F._GMT


def instance_info(rec):
    """{"state", "launch", "end"} of the launch's instance (describe-instances)."""
    info = {"state": "unknown", "launch": None, "end": None}
    try:
        d = aws_json(["ec2", "describe-instances", "--instance-ids", rec["instance_id"]], rec.get("region", REGION))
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
        info["state"] = "gone" if code_of(e) == "InvalidInstanceID.NotFound" else "unknown"
    except (KeyError, IndexError, TypeError, ValueError):
        info["state"] = "unknown"
    return info


def parse_status(text, task_ids):
    """status.json -> {task: {"state", "rc", "ts"}}; ValueError when it breaks the contract's shape."""
    d = json.loads(text)
    if not isinstance(d, list):
        raise ValueError("status.json is not a list")
    out = {}
    for e in d:
        if not isinstance(e, dict) or set(e) != {"task", "state", "rc", "ts"}:
            raise ValueError("a status.json entry is not {task, state, rc, ts}")
        if e["task"] not in task_ids or e["state"] not in RT.STATES:
            raise ValueError("status.json names task %r or state %r" % (e["task"], e["state"]))
        if type(e["rc"]) is not int or not isinstance(e["ts"], str):      # rc: int (contract section 2)
            raise ValueError("status.json rc or ts has the wrong type")
        out[e["task"]] = {"state": e["state"], "rc": e["rc"], "ts": e["ts"]}
    return out


def read_status(rec, task_ids):
    r = run_aws(["s3", "cp", s3_uri(rec["launch_id"], "status.json"), "-"])
    if r.returncode != 0 or not (r.stdout or "").strip():
        return {}, None
    try:
        return parse_status(r.stdout, task_ids), r.stdout
    except ValueError as e:
        raise SystemExit("REFUSE: %s" % e)


def local_tasks(d, rec):
    p = d / "tasks.json"
    if not p.is_file() or sha256_file(p) != rec.get("tasks_sha256"):
        raise SystemExit("REFUSE: runs/cpu/%s/tasks.json is missing or not the launched task list" % d.name)
    return json.loads(p.read_text(encoding="utf-8"))


def task_rows(tasks, status, inst_state):
    rows = []
    for t in tasks:
        st = status.get(t["id"])
        final = bool(st) and st["state"] in RT.FINAL
        rows.append({"task": t["id"], "state": st["state"] if st else "not reached", "rc": st["rc"] if st else None,
                     "ts": st["ts"] if st else None, "final": final, "lost": (not final) and inst_state in DOWN})
    return rows


def past_backstop(rec, tasks, info, now=None):
    """-> (hours since launch, limit hours) while the instance is pending or running beyond backstop + boot slack,
    else None. The on-instance backstop is the only spend limit (contract section 1); an instance still up past it
    means the user data never ran or the instance rebooted. This launcher never terminates: the main session does."""
    if info["state"] not in ("pending", "running"):
        return None
    start = info["launch"] or F._parse_utc(rec.get("submitted_utc"))
    if start is None:
        return None
    b = rec.get("backstop_min")
    b = b if isinstance(b, (int, float)) and not isinstance(b, bool) else backstop_min(tasks)
    slack = rec.get("boot_slack_min")
    slack = slack if isinstance(slack, (int, float)) and not isinstance(slack, bool) else BOOT_SLACK_MIN
    h = ((now or datetime.now(timezone.utc)) - start).total_seconds() / 3600.0
    limit = (b + slack) / 60.0
    return (h, limit) if h > limit else None


def cmd_status(name, opts):
    """-> 0, or 2 when the instance is still up past its backstop (PAST BACKSTOP)."""
    d, rec = find_launch(name, opts.get("--launch-id"))
    tasks = local_tasks(d, rec)
    info = instance_info(rec)
    status, _ = read_status(rec, [t["id"] for t in tasks])
    rows = task_rows(tasks, status, info["state"])
    say("%s: instance %s %s" % (rec["launch_id"], rec["instance_id"], info["state"]))
    past = past_backstop(rec, tasks, info)
    if past:
        say("PAST BACKSTOP: the instance is %s %.3f h after launch, beyond its backstop + boot slack of %.3f h, so "
            "the on-instance backstop did not power it off. Terminate %s from the main session (this launcher never "
            "terminates); it bills about USD %.4f per hour while up."
            % (info["state"], past[0], past[1], rec["instance_id"], hourly()))
    say("%-10s %-12s %-6s %s" % ("task", "state", "rc", "ts"))
    for r in rows:
        say("%-10s %-12s %-6s %s" % (r["task"], "LOST" if r["lost"] else r["state"],
                                    "-" if r["rc"] is None else r["rc"], r["ts"] or "-"))
    if info["launch"] is not None:
        end = info["end"] or datetime.now(timezone.utc)
        h = max((end - info["launch"]).total_seconds() / 3600.0, 0.0)
        say("instance hours so far %.3f (%s), about USD %.4f at USD %.6f/h; worst case USD %.4f"
            % (h, "final, from its end time" if info["end"] else ("ended, end time unread" if info["state"] in ENDED
                                                                   else "running"),
               h * hourly(), hourly(), float(rec.get("worst_case_usd") or 0)))
        if info["end"] is not None and not (d / "instance_hours.json").is_file():
            write_json(d / "instance_hours.json", {"hours": round(h, 4), "final": True, "source": "end",
                                                   "measured_utc": utc()})
    done = sum(r["final"] for r in rows)
    say("%d of %d task(s) final, %d lost; --collect %s" % (done, len(rows), sum(r["lost"] for r in rows),
                                                           "can run" if all(r["final"] or r["lost"] for r in rows)
                                                           else "waits"))
    return 2 if past else 0


def git_identity():
    """The author's git user.name and user.email (read-only git config), only ever searched for, never written."""
    out = []
    for key in ("user.name", "user.email"):
        rc, val = F._git("config", "--get", key)
        v = val.decode("utf-8", "replace").strip() if rc == 0 else ""
        if len(v) >= 4:
            out.append(v)
    return out


def identity_needles():
    """(label, bytes, case-insensitive) values no collected output may hold."""
    name = Path.home().name.lower()
    out = [("the account id", ACCOUNT.encode("ascii"), False)]
    if name:
        for sep in ("/", "\\", "\\\\"):
            out.append(("the local home path", ("users" + sep + name).encode("utf-8"), True))
    for v in git_identity():
        out.append(("the author's git name or email", v.lower().encode("utf-8"), True))
    return out


def scan(fileobj, needles):
    """-> labels of needles found in a stream (read in chunks, with overlap)."""
    found = set()
    keep = max(len(n) for _, n, _ in needles) - 1
    tail = b""
    while True:
        chunk = fileobj.read(1 << 20)
        if not chunk:
            break
        buf = tail + chunk
        low = buf.lower()
        for label, n, ci in needles:
            if (n in low) if ci else (n in buf):
                found.add(label)
        tail = buf[-keep:] if keep > 0 else b""
    return sorted(found)


def check_output_tar(path, outputs, needles=None):
    """Problems with one task's out/<task>.tar.gz; [] means every member may be written."""
    needles = identity_needles() if needles is None else needles
    fail, total, count, seen = [], 0, 0, set()
    try:
        with tarfile.open(path, "r:gz") as tf:
            for m in tf:
                count += 1
                if count > MAX_OUT_FILES:
                    fail.append("more than %d members" % MAX_OUT_FILES)
                    break
                name = m.name.rstrip("/") if m.isdir() else m.name
                why = RT.output_member_problem(name, outputs)
                if why:
                    fail.append("member %r %s" % (m.name, why))
                    continue
                if name.lower() in seen:          # twice, or twice up to case (one file on Windows)
                    fail.append("member %r appears twice" % m.name)
                    continue
                seen.add(name.lower())
                if not (m.isfile() or m.isdir()):
                    fail.append("member %r is not a regular file or directory" % m.name)
                    continue
                if m.isfile():
                    total += m.size
                    if total > MAX_OUT_BYTES:
                        fail.append("more than %.0f GB unpacked" % (MAX_OUT_BYTES / 1e9))
                        break
                    hit = scan(tf.extractfile(m), needles)
                    if hit:
                        fail.append("member %r holds %s" % (m.name, " and ".join(hit)))
    except (tarfile.TarError, OSError, EOFError) as e:
        fail.append("not a readable tar.gz: %s" % e)
    return fail


def install_outputs(path, root=None):
    """Write a checked tarball's files under root. All or nothing: a file that exists with other bytes (or a folder
    in a file's place) is a conflict, and then nothing is written. -> {"written", "same", "conflicts"}."""
    root = Path(root or ROOT).resolve()
    plan, conflicts, same = [], [], []
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            dest = root.joinpath(*m.name.split("/"))
            try:
                dest.resolve().relative_to(root)
            except ValueError:
                conflicts.append(m.name + " (resolves outside the repository)")
                continue
            if dest.is_dir():
                conflicts.append(m.name + " (a folder is there)")
            elif dest.exists():
                h = hashlib.sha256()
                src = tf.extractfile(m)
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    h.update(chunk)
                (same if h.hexdigest() == sha256_file(dest) else conflicts).append(m.name)
            else:
                plan.append(m.name)
    if conflicts:
        return {"written": [], "same": same, "conflicts": conflicts}
    todo = set(plan)
    with tarfile.open(path, "r:gz") as tf:
        for m in tf:
            if m.name not in todo:
                continue
            dest = root.joinpath(*m.name.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".cpu_collect_tmp")
            src = tf.extractfile(m)
            with open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)
            os.replace(tmp, dest)
    return {"written": sorted(plan), "same": sorted(same), "conflicts": []}


def redact_file(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "r", encoding="utf-8", errors="replace") as f, open(dest, "w", encoding="utf-8",
                                                                      newline="\n") as g:
        for ln in f:
            g.write(scrub_log(ln))


def cmd_collect(name, opts):
    d, rec = find_launch(name, opts.get("--launch-id"))
    tasks = local_tasks(d, rec)
    info = instance_info(rec)
    status, raw = read_status(rec, [t["id"] for t in tasks])
    rows = task_rows(tasks, status, info["state"])
    waiting = [r["task"] for r in rows if not (r["final"] or r["lost"])]
    if waiting:
        past = past_backstop(rec, tasks, info)
        raise SystemExit("REFUSE: task(s) %s are not final and the instance is %s; collect after they are%s"
                         % (", ".join(waiting), info["state"],
                            "" if not past else ". PAST BACKSTOP: %.3f h after launch, beyond %.3f h; terminate %s "
                            "from the main session, then collect" % (past[0], past[1], rec["instance_id"])))
    tmp = Path(tempfile.mkdtemp(prefix="cpu_collect_"))
    summary, problems, files = {}, [], {}
    try:
        for t, r in zip(tasks, rows):
            tid = t["id"]
            entry = {"state": "LOST" if r["lost"] else r["state"], "rc": r["rc"]}
            tp = tmp / (tid + ".tar.gz")
            got = run_aws(["s3", "cp", s3_uri(rec["launch_id"], "out", tid + ".tar.gz"), str(tp)])
            if got.returncode != 0 or not tp.is_file():
                entry["outputs"] = "no out/%s.tar.gz" % tid
            else:
                bad = check_output_tar(tp, t["outputs"])
                if bad:
                    entry["outputs"] = "REFUSED: " + "; ".join(bad[:5])
                    problems.append("%s: %s" % (tid, entry["outputs"]))
                else:
                    res = install_outputs(tp)
                    entry["outputs"] = {k: len(v) for k, v in res.items()}
                    if res["conflicts"]:
                        entry["conflicts"] = res["conflicts"][:20]
                        problems.append("%s: %d conflict(s), nothing written, first %s"
                                        % (tid, len(res["conflicts"]), res["conflicts"][0]))
                    for n in res["written"] + res["same"]:
                        files[n] = sha256_file(ROOT.joinpath(*n.split("/")))
            lp = tmp / (tid + ".log")
            got = run_aws(["s3", "cp", s3_uri(rec["launch_id"], "logs", tid + ".log"), str(lp)])
            entry["log"] = "ok" if got.returncode == 0 and lp.is_file() else "missing"
            if entry["log"] == "ok":
                redact_file(lp, d / "logs" / (tid + ".log"))
            summary[tid] = entry
            say("%-10s %-10s rc=%-5s outputs %s, log %s" % (tid, entry["state"], entry["rc"], entry["outputs"],
                                                              entry["log"]))
        lp = tmp / "_runner.log"
        got = run_aws(["s3", "cp", s3_uri(rec["launch_id"], "logs", "_runner.log"), str(lp)])
        if got.returncode == 0 and lp.is_file():
            redact_file(lp, d / "logs" / "_runner.log")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if raw is not None:
        write_json(d / "status.json", json.loads(raw))
    prev, now = collect_record(d) or {}, utc()
    first_ended = prev.get("first_ended_utc") or (prev.get("collected_utc")
                                                  if prev.get("instance_state") in BOUND_ENDED else None)
    if first_ended is None and info["state"] in BOUND_ENDED:
        first_ended = now
    col = {"collected_utc": now, "instance_state": info["state"], "tasks": summary}
    if first_ended:
        col["first_ended_utc"] = first_ended          # the first collect that saw it ended; never moved later
    write_json(d / "collect.json", col)
    with open(d / "collected.sha256", "w", encoding="ascii", newline="\n") as f:
        f.write("".join("%s  %s\n" % (files[n], n) for n in sorted(files)))
    say("collect.json, collected.sha256, status.json and logs/ in runs/cpu/%s/" % d.name)
    if problems:
        for p in problems:
            say("NOT WRITTEN: %s" % p)
        return 1
    return 0


# ------------------------------------------------------------------------------------------
KNOWN = {"--plan", "--dry-run", "--submit", "--status", "--collect", "--tasks", "--out", "--allow-root", "--ami",
         "--launch-id", "--show-userdata"}
VALUED = ("--tasks", "--out", "--ami", "--launch-id")


def parse_args(argv):
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv if a.startswith("--")}
    pos = [a for a in argv if not a.startswith("--")]
    modes = [m for m in MODES if m in opts]
    names = "{%s}" % "|".join(LAUNCH_NAMES)
    usage = ("usage: launch_cpu_aws.py %s --plan|--dry-run|--submit --tasks=<file> [--out=<dir>] "
             "[--allow-root] [--ami=<id>] [--show-userdata]\n       launch_cpu_aws.py %s "
             "--status|--collect [--launch-id=<id>] [--allow-root]" % (names, names))
    if len(pos) != 1 or pos[0] not in LAUNCH_NAMES or set(opts) - KNOWN or len(modes) != 1:
        raise SystemExit(usage)
    bad = [o for o in opts if (o in VALUED) != isinstance(opts[o], str)]
    if bad:
        raise SystemExit("option(s) %s: give %s as --name=value and the others without a value\n%s"
                         % (", ".join(bad), ", ".join(VALUED), usage))
    if "--out" in opts and modes[0] != "--plan":
        raise SystemExit("--out is for --plan only (--dry-run and --submit build in a temp folder they remove)")
    return pos[0], modes[0], opts


def main(argv):
    name, mode, opts = parse_args(argv)
    _STATE.update(mode=mode, allow_root=False, caller=None, root_refusal=None, name=name)
    if "--allow-root" in opts and mode != "--plan":     # FR-1's rule: --allow-root counts only with a root line
        why = root_consent_problem(name)                # at HEAD, the launch name's own (ROOT_KEY[name])
        if why and mode in ("--submit", "--status", "--collect"):
            raise SystemExit("REFUSE: --allow-root: " + why)
        _STATE.update(allow_root=why is None, root_refusal=why)     # --dry-run: a root caller stays refused
    if mode in ("--plan", "--dry-run"):
        return cmd_launch(name, opts, mode)
    if mode == "--submit":
        acquire_lock()
        try:
            return cmd_launch(name, opts, mode)
        finally:
            release_lock()
    if mode == "--status":
        return cmd_status(name, opts)
    return cmd_collect(name, opts)


def cli(argv):
    """main() with every message scrubbed of the account id and the home folder."""
    try:
        return main(argv)
    except SystemExit as e:
        if isinstance(e.code, str):
            raise SystemExit(scrub(e.code))
        raise
    except Exception:       # an unexpected error: its traceback scrubbed too
        print(scrub(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli(sys.argv[1:]))
