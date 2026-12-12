# CPU runner (AWS, one c7i.2xlarge per launch)

Runs the CPU-only analysis steps on a small AWS instance instead of this machine. Built to the shared contract
`paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md` (local only, gitignored), which fixes the shapes the
runner and the analysis code share. Approval: the author's "Use the AWS instance, go ahead" (2026-12-12), for at
most USD 2 in total, worst case, across every CPU launch.

This folder is infrastructure, not an analysis: it computes no estimand and holds no result. Its prices are
readings of AWS's list prices taken on 2026-12-12 (POST HOC readings, not results). Choices marked DELEGATED were
made by the assistant, not the author. Each such mark here and in the code means: DELEGATED 2026-12-12: chosen by
the assistant on the author's instruction; he has not read the final text and can veto it.

## Files

| File | What it is |
|---|---|
| `launch_cpu_aws.py` | The local launcher: `--plan`, `--dry-run`, `--submit`, `--status`, `--collect` |
| `run_tasks.py` | The instance side, run by the system python3 (3.9) of Amazon Linux 2023. Also holds the task-spec schema the launcher imports, so both check one copy |
| `launch1_tasks.json` | The cpu1 task list: c7 then c8, from `c7_needs.task_entry()` and `c8_needs.task_entry()` |
| `launch2_tasks.json` | The cpu2 task list: c12_fit only (C12's first pass, `c12_run.py --fit-only`), from `c12_needs.fit_task_entry()` |
| `launch3_tasks.json` | The cpu3 task list: c12 only (C12's full build), from `c12_needs.task_entry()` |
| `tests/` | CPU tests with tiny synthetic fixtures. No AWS call, no process start, no network |
| `approvals.json` | The main session's: it writes and commits it (shape below). The launcher reads every launch's line from it at HEAD, cpu3's included |

## Modes

Launch names are `cpu1` (c7 then c8; worst case at most USD 1.00), `cpu2` (c12_fit; at most USD 0.50) and `cpu3`
(c12; at most USD 0.70). Contract section 7 row (3), 2026-12-12: N1's prep and the C11 SFT rebuild ran locally and are
not runner tasks, so cpu1 runs c7 then c8. Row (4), 2026-12-12, replaces row (3)'s cpu2 line: C12 runs in two passes
so that P4's fix path stays open (a definition bug found in the E1 fit is fixed before the E1b check runs). cpu2 runs
task c12_fit, `c12_run.py --fit-only`, which writes only the fit pass's files and computes no E1b row; the E1 fit rows
are then read for definition bugs; cpu3 runs task c12, the full build. The two tasks declare disjoint files (the fit
pass: `out/c12_fit.json`, `out/c12_fit.txt`, `verify/c12_fit_gates.txt`, `verify/c12_fit_causality.txt`; the full
build: `out/c12.json`, `out/c12.txt`, `out/c12_recheck.json`, `verify/gates.txt`, `verify/causality.txt`,
`verify/recheck.txt`, all under `experiments/c12_drift_noise/`), so their outputs cannot collide at `--collect`.
`launch1_tasks.json`, `launch2_tasks.json` and `launch3_tasks.json` here are the entries those `*_needs` functions
return, unchanged. cpu3 is launched only after cpu2 has been collected and its E1 rows read. The launcher checks
the first half (DELEGATED 2026-12-12, after a review): it refuses cpu3 unless `runs/cpu/` holds exactly one cpu2
record whose `collect.json` shows task c12_fit done with rc 0 and its outputs written with no conflict, and whose
`collected.sha256` lists every file c12_fit declares, each on disk with exactly those bytes (`PREREQUISITE`,
`prerequisite_problems`). The reading itself is a person's step and no code checks it. If cpu2 fails (setup, crash,
timeout, a conflict at `--collect`, or a C12 gate stop), cpu3 stays refused, and since each name launches once,
c12_fit cannot run again under cpu2: a rerun needs a new launch name and budget line, which is a new dated contract
row by the main session with the author (C12's `DEVIATIONS.md` section 4, note of 2026-12-12).

    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --plan --tasks=<file> [--out=<dir>] [--show-userdata]
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --dry-run --tasks=<file> --allow-root
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --submit --tasks=<file> --allow-root     # SPEND
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --status --allow-root
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --collect --allow-root

* `--plan`: local only. Validates the task list, builds the bundle into `--out` (default: the system temp folder;
  a folder inside the repository is refused), prints its size, file count, the task list and the worst-case cost,
  and lists what `--submit` would refuse. It writes the user data with the bucket as `fr-deploy-<acct>`
  (`user_data.scrubbed.sh`, for reading only), so `--out` never holds the account id; the real user data exists
  only in the temp folder that `--dry-run` and `--submit` remove. No AWS call.
* `--dry-run`: the plan, then read-only AWS calls only (sts get-caller-identity, pricing get-products, ec2
  describe-images and describe-instance-type-offerings, iam get-instance-profile and get-role, s3 ls) and a
  RunInstances `--dry-run` of the real request. The bundle goes to a temp folder that is removed. Nothing is written
  in the repository and nothing is uploaded.
* `--submit` (the main session runs it): every dry-run check, then uploads `bundle.tar.gz` and `tasks.json`,
  launches one instance and writes `runs/cpu/<launch_id>/launch.json`, with `tasks.json` and `MANIFEST.sha256`
  beside it. A capacity miss in one zone moves to the next; each RunInstances attempt carries a ClientToken, so a
  repeated identical request returns the instance already started.
* `--status`: status.json from S3 and the instance state, per task state, rc and time; the instance hours so far.
  When the instance is still pending or running after its backstop plus the 5 min boot slack, it prints
  `PAST BACKSTOP` and exits 2: the on-instance backstop did not power it off (user data never ran, or a reboot), and
  the main session terminates it. The launcher never terminates anything; `--collect` names the same case when it
  refuses to wait.
* `--collect`: once every task is final (or the instance is down), downloads each `out/<task>.tar.gz`, checks it
  and unpacks it into the same repo-relative paths; logs and status.json go to `runs/cpu/<launch_id>/`, with
  `collect.json` and `collected.sha256`.

Every AWS call goes through one gate that allows, per mode, only the kinds listed above (`--plan`: none;
`--dry-run`: read-only and RunInstances `--dry-run`; `--status` and `--collect`: read-only and downloads;
`--submit`: those plus the two uploads and one RunInstances). The caller is checked before the first call: access
keys in the environment are refused, the account must be the bucket's, and the root user needs `--allow-root`.
`--allow-root` counts only when `approvals.json` at HEAD holds the `caller_root` words (FR-1's rule):
`--submit`, `--status` and `--collect` refuse at once without them; `--dry-run` goes on, keeps a root caller
refused, and lists the missing words among what `--submit` would refuse; `--plan` makes no AWS call and only lists
them.

## Task list (contract section 4)

A JSON list, run in order. Each task has exactly these keys:

    {"id": "c7",
     "cmd": ["python", "-B", "experiments/c7_completion_monitors/c7_run.py", "--out", "experiments/c7_completion_monitors/out"],
     "python": "3.12.15",
     "with": ["numpy==2.1.3"],
     "timeout_min": 40,
     "outputs": ["experiments/c7_completion_monitors/out"],
     "needs": ["experiments/c7_completion_monitors", "runs/e1b/main"]}

* `id`: `[a-z][a-z0-9_]*`, at most 40 characters, unique. `--submit` needs the ids in the contract's order.
* `cmd`: starts with `python`, then flags, then a repo-relative `.py` script that lies under one of `needs`. No
  local Windows path in any argument; external data is passed as `_ext/...` paths, which must be in `needs`.
* `python`: `3.12.15` or `3.13.14`.
* `with`: exact pins `name==version` only (copy the local versions).
* `timeout_min`: 1 to 240. It includes uv's package install for the task.
* `outputs`: repo-relative paths, at least two parts deep, not overlapping another task's, and never under `paper/`,
  `runs/e1/`, `runs/e1b/`, `runs/fr1/`, `runs/cpu/`, `runs/batch/`, `runs/prime/`, `e2gen/`,
  `experiments/fr1_lrspike/`, `experiments/cpu_runner/`, `_ext/`, `.git/`, nor `c11gen/gates_c11.py` or any
  `PRESPEC.md` or `PRESPEC.sha256`. These checks and the overlap check ignore case (`Paper/x` and `RUNS/e1/x` are
  refused), because this disk ignores case.
* `needs`: repo-relative files or folders the bundle must hold, spelled in the same case as on disk (the
  instance's disk is case-sensitive, so a wrong-case need is refused), or one of the two external files:
  `_ext/apps/train.jsonl` (local copy `~/data/apps/train.jsonl`, SHA-256 must start `45e82ef2`) and
  `_ext/n1_source1/which-loopholes-eval-logs-v1.tar.gz` (local copy under `~/data/n1_source1/`, SHA-256 must start
  `c75d9059`). Under `paper/`, only the four files of contract section 7 row (1) may be needs, each named on its
  own and exactly (case included): `paper/analysis/_common.py`, `paper/analysis/detection_metrics.py`,
  `paper/analysis/grid_benchmark.py` and `paper/analysis/threshold_sweep.py` (`PAPER_ALLOWED` in the launcher).
  Every other `paper/` path is refused: a folder such as `paper/analysis`, another script such as
  `paper/analysis/other.py`, any draft, `.tex` or `.md` file, and `Paper/analysis/_common.py` (another case).

## The bundle

Every needed path goes in at its repo-relative path as working-tree bytes; the instance unpacks it to `/work/repo`
and runs each task with that as its working folder. `MANIFEST.sha256` (first member) lists every file's SHA-256;
the instance refuses a bundle with a file missing, changed or not listed. The tar is deterministic: sorted members,
fixed time, no owner names, and a gzip header with no name or time. Never in a bundle: anything under `paper/`
(except the four analysis scripts above, code only, which `MANIFEST.sha256` then lists like every other file) or
`runs/e1b/audit/`, `.pem` and other key files, `.env`, credential files, `.git`, `.claude`, caches and bytecode.
These exclusions ignore case (`Runs/e1b/audit` and `PAPER/x` are refused too); the four-file exception does not
(`Paper/analysis/_common.py` stays refused). `--plan` prints how many of the four the bundle holds. The bundle holds
working-tree bytes as they are and goes only to the private bucket.

## On the instance

User data (under EC2's 16 KB limit; about 15.3 KB now) does, in order: `shutdown -h +<backstop>` first; traps any
exit to `shutdown -h now` (the instance terminates on shutdown); writes `run_tasks.py` from an embedded gzip+base64
copy checked against its SHA-256; runs it. `run_tasks.py` then:

1. downloads `in/tasks.json` and `in/bundle.tar.gz`, checks both against the SHA-256 values in the user data,
   validates the tasks, unpacks the bundle (regular files only, no absolute or `..` member) and checks the manifest;
2. installs uv, pinned to the version the GPU jobs use, the way the GPU launchers do: `python3 -m pip install
   --only-binary :all: --require-hashes --target /work/uvpip` with a line naming that version and the SHA-256 of
   its manylinux x86_64 wheel (`fr1_job.UV_WHEEL_SHA256`, passed in the user data as `--uv-sha256`), so pip takes
   no other file; if pip is missing it adds `python3-pip` once with dnf and tries again. Only if that fails, uv's
   official installer (`https://astral.sh/uv/<version>/install.sh`), fetched with `curl -f` and run with sh. uv must
   then report that version. Changed 2026-12-12 (DELEGATED) after launch cpu1: its setup stopped before any task
   because the installer fetch, then made with Python's urllib, got HTTP 403 twice (both tasks rc 90). The log names
   no cause; a block of urllib's own user agent is the likely one. The new step is tested with fakes only and has not
   run on an instance. Then both allowed Pythons (3.12.15 and 3.13.14) with `uv python install`, whichever the tasks
   name: C7 and C8 run under 3.13.14 and call uv's managed 3.12.15 with no download for their offline gate
   (DELEGATED 2026-12-12; before, only the tasks' own Pythons were installed, and 3.12.15 came only with c11_sft,
   which is no longer a runner task);
3. runs each task as `uv run --no-project --no-config --python <py> --managed-python --with <pin> ... -- <cmd>`
   with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONIOENCODING=utf-8` and `AWS_EC2_METADATA_DISABLED=true` (tasks never
   need the instance role), in its own process group, stopped at the earlier of its timeout and the backstop less
   3 minutes;
4. after each task uploads `out/<task>.tar.gz` (regular files under its declared outputs only), `logs/<task>.log`
   (every run of exactly 12 digits replaced by `<acct>`) and `status.json`; a failed task does not stop the next;
5. at the end, or on SIGTERM, gives every task a final state, uploads its own log as `logs/_runner.log`, and exits,
   which powers the instance off.

S3 keys under `s3://<bucket>/e1/cpu/<launch_id>/` (contract section 2, plus section 7 row (2)):

    in/bundle.tar.gz, in/tasks.json     uploaded by --submit
    out/<task_id>.tar.gz                each task's declared outputs
    logs/<task_id>.log                  each task's stdout and stderr, every run of exactly 12 digits -> <acct>
    logs/_runner.log                    the runner's own setup and teardown log (user data and run_tasks.py),
                                        redacted the same way; contract section 7 row (2), 2026-12-12. It can never
                                        be a task's log, since task ids start with a letter. --collect brings it
                                        back to runs/cpu/<launch_id>/logs/_runner.log
    status.json                         one {"task", "state", "rc", "ts"} per task reached

`status.json` is a list with one `{"task", "state", "rc", "ts"}` per task reached. `state` is `running`, `done`
(rc 0) or `failed`. `rc` is always an integer, as contract section 2 writes it. Besides the command's own exit code,
rc can be: 90 setup failed (task not run), 91 too little time left before the backstop, 92 the runner stopped
before reaching it, 93 placeholder while the state is `running` (no exit code yet; read the state first), 124
stopped at its timeout, 127 the command could not start, 143 the runner was stopped while the task ran. The
launcher's `--status` and `--collect` refuse a status.json whose rc is not an integer.

## Worst case (contract section 1)

    backstop (min)  = 10 setup + sum(timeout_min + 3) + 2 end
    hourly (USD/h)  = 0.357 c7i.2xlarge + 100 GB x 0.08 / 720 gp3 + 0.005 public IPv4 = 0.373111
    contract figure = backstop / 60 x hourly
    budget check    = (backstop + 5 boot slack) / 60 x hourly  <= the launch's budget line

With these numbers the timeouts may sum to at most 137 min for cpu1 (two tasks, c7 and c8), 60 min for cpu2 (one
task, c12_fit) and 92 min for cpu3 (one task, c12). `launch1_tasks.json` asks for 45 + 60 = 105 min: backstop 10 + 48 +
63 + 2 = 123 min, contract figure USD 0.7649, budget check (128 min) USD 0.7960, under the USD 1.00 line.
`launch2_tasks.json` and `launch3_tasks.json` each ask for 45 min: backstop 10 + 48 + 2 = 60 min, contract figure USD
0.3731, budget check (65 min) USD 0.4042, under the USD 0.50 and USD 0.70 lines. Row (4)'s total: cpu1 0.7960 + 0.50 +
0.70 = USD 1.996, within USD 2 (the three task files' worst cases come to USD 1.6044).
Recorded launches plus a new one must stay at or under USD 2.00, and each launch name launches once. The one exception
(contract section 7 row (5), 2026-12-12, DELEGATED): a name may launch again when `--collect` found every earlier
launch of it terminated (or gone) with every task failed at rc 90, outputs `no out/<task>.tar.gz` and log `missing`,
that is, setup stopped before any task started (cpu1_20261212T1850Z: the uv installer fetch got HTTP 403). Such a
launch counts toward the total at a bound, (first_ended_utc - submitted_utc + 5 min) at its recorded hourly price,
where first_ended_utc is the first `--collect` that saw it ended and later collects keep it. With two records of one
name, `--status` and `--collect` need `--launch-id <id>`. S3 storage of
the inputs and outputs (a few hundred MB for days) costs well under a cent and is not in the figure.

DELEGATED choices: 10 min setup, 3 min per task for the kill grace and uploads, 2 min at the end, 5 min boot slack
(launch to the backstop being set, billed but not under the backstop), a 720-hour month for gp3 (AWS's per-second
prorating example uses a 30-day month; 730 would cost less), and rc 93 as the running placeholder. The
`logs/_runner.log` key, once a DELEGATED extra, is now contract section 7 row (2).

The pinned prices are AWS's list prices read with `pricing get-products` on 2026-12-12 (effective 2026-12-01).
`--dry-run` and `--submit` read them again and refuse if any differs; then the pin is updated and the plan rerun.

## approvals.json (main session writes and commits it)

`--submit` reads `experiments/cpu_runner/approvals.json` at HEAD (the working-tree file must equal it):

    {"caller_root": {"words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""},
     "launches": {"cpu1": {"usd": 1.00, "words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""},
                  "cpu2": {"usd": 0.50, "words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""},
                  "cpu3": {"usd": 0.70, "words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""}}}

Each `words` cell must hold a YYYY-MM-DD date, the author's words in quotes, nothing like "not yet" or "pending"
(FR-1's rule), and the exact text `2026-12-12 "Use the AWS instance, go ahead"`. `usd` must equal the launch's
budget line (so a cpu2 line still at row (3)'s USD 0.95 is refused). `caller_root` is needed whenever
`--allow-root` is passed, in every mode that calls AWS.
`launch_cpu_aws.py` and `run_tasks.py` must also equal their committed versions at HEAD, so the public repository
holds the runner that ran, and so must the modules the launcher imports its safety rules from:
`experiments/fr1_lrspike/launch_fr1_aws.py` (caller and approval rules, bucket, account, instance profile,
ClientToken), `experiments/fr1_lrspike/fr1_job.py` (the uv version and its wheel's SHA-256) and
`experiments/e1b_registry.py`.

## What comes back (contract section 6)

`--collect` refuses, per task and all or nothing: a member outside the task's declared outputs, an absolute path,
`..`, a backslash, a drive letter, a character Windows refuses or a reserved device name, anything that is not a
regular file or folder (links included), a name twice (also up to case), more than 4 GB or 200,000 files, and any
file that holds the account id, the local home path, or the author's git name or email. A file that already exists
with other bytes is a conflict and then that task writes nothing. Nothing is committed by the runner.

## Reused code

From `experiments/fr1_lrspike/launch_fr1_aws.py` (FR-1's copy of E1b's launcher), by import: the bucket and its
account, the instance profile `fr-e1-runner` (get and put on the bucket's `e1/` prefix only, so the runner uses
`aws s3 cp` of known keys and never lists), the us-east-1 default subnets, the capacity codes, the ClientToken
rule, the caller checks and the approval-cell rule. Amazon Linux 2023 replaces the GPU launchers' Ubuntu AMI: it
ships python3 and the AWS CLI, and its root device (`/dev/xvda`) is read from the image, not assumed.

## Tests

Run from the repo root with no AWS credentials (the session aborts otherwise, and any attempt to start a process
fails the test before it starts):

    env -u AWS_PROFILE AWS_ACCESS_KEY_ID= AWS_SECRET_ACCESS_KEY= AWS_CONFIG_FILE=/nonexistent \
        AWS_SHARED_CREDENTIALS_FILE=/nonexistent PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 \
        python -B -m pytest -q -p no:cacheprovider experiments/cpu_runner/tests
