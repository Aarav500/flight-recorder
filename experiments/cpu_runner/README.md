# CPU runner (AWS, one c7i.2xlarge per launch)

Runs the CPU-only analysis steps on a small AWS instance instead of this machine. Built to the shared CPU runner
contract of 2026-12-12 (`cpu_runner_contract_2026-12-12.md`, local only and gitignored), which fixes the shapes the
runner and the analysis code share; its section 7 rows are cited below by number (row (7) is the one dated
2026-12-19). Approval: the author's "Use the AWS instance, go ahead" (2026-12-12), for at most USD 2 in total, worst
case, across every CPU launch before row (7) (cpu1, cpu2, cpu3). Row (7), 2026-12-19, adds two launches, cpu4 and
cpu5, and raises the total to USD 3.00, on the author's "Do everything in aws" (2026-12-19); the main session runs
`--dry-run`, `--submit`, `--status` and `--collect` for them only after his yes naming both launches and their worst
case (section "Row (7)" below).

This folder is infrastructure, not an analysis: it computes no estimand and holds no result. Its prices are
readings of AWS's list prices taken on 2026-12-12 (POST HOC readings, not results). Choices marked DELEGATED were
made by the assistant, not the author. Each such mark here and in the code means: DELEGATED 2026-12-12: chosen by
the assistant on the author's instruction; he has not read the final text and can veto it. A mark DELEGATED
2026-12-19 means the same for his instruction of 2026-12-19, "Do everything in aws".

## Files

* `launch_cpu_aws.py`: the local launcher: `--plan`, `--dry-run`, `--submit`, `--status`, `--collect`.
* `run_tasks.py`: the instance side, run by the system python3 (3.9) of Amazon Linux 2023. Also holds the task-spec
  schema the launcher imports, so both check one copy. It reads no launch name, so row (7) leaves it unchanged.
* `launch1_tasks.json`: the cpu1 task list: c7 then c8, from `c7_needs.task_entry()` and `c8_needs.task_entry()`.
* `launch2_tasks.json`: the cpu2 task list: c12_fit only (C12's first pass, `c12_run.py --fit-only`), from
  `c12_needs.fit_task_entry()`.
* `launch3_tasks.json`: the cpu3 task list: c12 only (C12's full build), from `c12_needs.task_entry()`.
* `launch4_tasks.json` (row (7); the main session writes it): the cpu4 task list: j6reads then j6reads_b, from
  `j6_needs.task_entry_a()` and `j6_needs.task_entry_b()` in `experiments/j6_free_reads_1219/`.
* `launch5_tasks.json` (row (7); the main session writes it): the cpu5 task list: kjudge then kjudge_supp, from
  `kjudge_needs.task_entry()` in `experiments/kjudge_e1b/` and `kjudge_supp.task_entry()` in
  `experiments/kjudge_supp/`.
* `launch5t_tasks.json` and `cpu5_checks.py`: launch cpu5t and the script it runs (section "cpu5t").
* `launch5c_tasks.json`: launch cpu5c, the C1c count (section "cpu5c").
* `launch5s_tasks.json`: launch cpu5s, C24's supplement again (section "cpu5s"). It holds
  `kjudge_supp_task.task_entry()` in `experiments/kjudge_supp/`.
* `launch5x_tasks.json`: launch cpu5x, the check of that supplement and of C24's G4 values (section "cpu5x").
* `tests/`: CPU tests with tiny synthetic fixtures. No AWS call, no process start, no network.
* `approvals.json`: the main session's: it writes and commits it (shape below). The launcher reads every launch's
  line from it at HEAD, cpu3's, cpu4's and cpu5's included.

## Modes

Launch names are `cpu1` (c7 then c8; worst case at most USD 1.00), `cpu2` (c12_fit; at most USD 0.50), `cpu3`
(c12; at most USD 0.70), `cpu4` (j6reads then j6reads_b; at most USD 0.60), `cpu5` (kjudge then kjudge_supp; at most
USD 0.60), `cpu5t` (cpu5checks; at most USD 0.25), `cpu5c` (c1c_count; at most USD 0.60), `cpu5s` (kjudge_supp; at
most USD 0.19) and `cpu5x` (kjudge_crosscheck; at most USD 0.19).
Contract section 7 row (3), 2026-12-12: N1's prep and the C11 SFT rebuild ran locally and are not runner tasks, so
cpu1 runs c7 then c8. Row (4), 2026-12-12, replaces row (3)'s cpu2 line: C12 runs in two passes so that P4's fix
path stays open (a definition bug found in the E1 fit is fixed before the E1b check runs). cpu2 runs task c12_fit,
`c12_run.py --fit-only`, which writes only the fit pass's files and computes no E1b row; the E1 fit rows are then
read for definition bugs; cpu3 runs task c12, the full build. The two tasks declare disjoint files (the fit pass:
`out/c12_fit.json`, `out/c12_fit.txt`, `verify/c12_fit_gates.txt`, `verify/c12_fit_causality.txt`; the full build:
`out/c12.json`, `out/c12.txt`, `out/c12_recheck.json`, `verify/gates.txt`, `verify/causality.txt`,
`verify/recheck.txt`, all under `experiments/c12_drift_noise/`), so their outputs cannot collide at `--collect`.
`launch1_tasks.json` to `launch5_tasks.json` here are the entries those `*_needs` functions return, unchanged. cpu3
is launched only after cpu2 has been collected and its E1 rows read. The launcher checks the first half (DELEGATED
2026-12-12, after a review): it refuses cpu3 unless `runs/cpu/` holds exactly one cpu2 record whose `collect.json`
shows task c12_fit done with rc 0 and its outputs written with no conflict, and whose `collected.sha256` lists every
file c12_fit declares, each on disk with exactly those bytes (`PREREQUISITE`, `prerequisite_problems`). The reading
itself is a person's step and no code checks it. If cpu2 fails (setup, crash, timeout, a conflict at `--collect`, or
a C12 gate stop), cpu3 stays refused, and since each name launches once, c12_fit cannot run again under cpu2: a rerun
needs a new launch name and budget line, which is a new dated contract row by the main session with the author
(C12's `DEVIATIONS.md` section 4, note of 2026-12-12).

### Row (7), 2026-12-19: cpu4 and cpu5

Two jobs could not run on this machine. J6 item 9's free reads and C24's K-judge analysis each wait, under the
memory rule, for 3 GB of free physical memory before they load run files, and the machine had about 1.1 GB free;
the K-judge analysis gave up after 4 hours of waiting without reading anything (its runs and spend untouched). Asked
about it, the author answered "Do everything in aws" (2026-12-19). Both move to this runner as two new launch names
(contract section 7 row (7); its budget lines and total are DELEGATED 2026-12-19, and bind only once the author's
yes names both launches and their worst case):

* `cpu4` runs task `j6reads` (`experiments/j6_free_reads_1219/cpu_task.py`, the primary script) and then task
  `j6reads_b` (`experiments/j6_free_reads_1219/check_b/reads_b.py`, the blind second script), 30 min each, under
  Python 3.13.14. Budget line USD 0.60.
* `cpu5` runs task `kjudge` (`experiments/kjudge_e1b/kjudge_cpu_task.py`, C24's K-judge analysis), under Python
  3.13.14, with a timeout of at most 70 min. Budget line USD 0.60. Added 2026-12-21, before cpu5 launched: a second
  task, `kjudge_supp` (`experiments/kjudge_supp/kjudge_supp.py`, C24's supplement), which reads what `kjudge` has just
  written and so runs after it.
* The total for every CPU launch together goes from USD 2.00 to USD 3.00 (arithmetic under "Worst case").
* The two are independent: neither has a prerequisite (`PREREQUISITE` stays cpu3's alone), and either may launch
  first. cpu1, cpu2 and cpu3 and their rules (cpu3's prerequisite, the setup-only relaunch) are unchanged; the
  setup-only relaunch rule applies to cpu4 and cpu5 as to every name.
* Their approvals are new lines in `approvals.json`, with their own root line `caller_root_1219` (DELEGATED
  2026-12-19; section "approvals.json" below).
* The task scripts are their own lanes' files, not this runner's. Per the contract, each patches only its memory
  probe on Linux, where physical memory is read as MemAvailable and the commit headroom as MemAvailable + SwapFree
  from `/proc/meminfo`, and changes no rule, threshold, estimand, input or output.

### cpu5t, 2026-12-21: cpu5's tests and timing, before cpu5

cpu5 launches once, and a task that runs past its timeout is stopped with nothing to show for it. So cpu5t first runs
`cpu5_checks.py` on the same instance type. The author's yes was "Run on AWS" (2026-12-21), to "Run the
test-and-timing launch on AWS, worst case USD 0.25?". It does two things:

* It times C24's analysis and then its supplement on 96 synthetic runs and four synthetic judges, and records the peak
  memory. cpu5 gives them 40 and 18 min.
* It runs the K-judge port's tests and the supplement's tests on Linux. Eight port tests are left out, because three
  need git and five check that the run files are there. They run on the author's machine.

The bundle holds code, plans and tests, with no run file and no judge result, and the script computes no result of the
study. The K-judge and supplement files in it may not be committed yet, so the log prints each one's LF SHA-256, and
cpu5 may use the outcome only for files with those hashes. `launch5t_tasks.json` and `cpu5_checks.py` must equal HEAD.
Logs come back in `runs/kjudge/checks/`, which git ignores. The last line reads `CHECKS PASSED` or `CHECKS FAILED`.

### Commands

The examples use cpu1; any launch name takes its place.

    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --plan --tasks=<file> [--out=<dir>] [--show-userdata]
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --dry-run --tasks=<file> --allow-root
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --submit --tasks=<file> --allow-root     # SPEND
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --status --allow-root
    python -B experiments/cpu_runner/launch_cpu_aws.py cpu1 --collect --allow-root

* `--plan`: local only. Validates the task list, builds the bundle into `--out` (default: the system temp folder;
  a folder inside the repository is refused), prints its size, file count, the task list and the worst-case cost,
  names the approval words the launch needs, and lists what `--submit` would refuse. It writes the user data with
  the bucket as `fr-deploy-<acct>` (`user_data.scrubbed.sh`, for reading only), so `--out` never holds the account
  id; the real user data exists only in the temp folder that `--dry-run` and `--submit` remove. No AWS call.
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
`--allow-root` counts only when `approvals.json` at HEAD holds the launch name's root line (FR-1's rule):
`caller_root` for cpu1 to cpu3, `caller_root_1219` for cpu4 and cpu5, `caller_root_1221` for cpu5t,
`caller_root_1222` for cpu5c, `caller_root_1222s` for cpu5s and `caller_root_1222x` for cpu5x. `--submit`,
`--status` and `--collect` refuse at once without it; `--dry-run` goes on, keeps a root caller refused, and lists the
missing words among what `--submit` would refuse; `--plan` makes no AWS call and only lists them.

### cpu5c, 2026-12-22: the C1c count

cpu5c runs `experiments/c1c_count/c1c_count_rev2c.py` once, on E1b's 96 main run files. It counts training steps whose
8 rewards are all equal and whose mean isn't exact in float32. The limits it's judged by are in
`experiments/c1c_count/CUTOFF_REV2.md`, fixed before any count. The author's yes was "yes, raise it to USD 4 and run
the count" (2026-12-22), to "Can I raise the limit for small AWS analysis runs from USD 3 to USD 4, to run that count
once for at most USD 0.60?". So the total for every CPU launch goes from USD 3.00 to USD 4.00. The script and the file
with the limits must equal HEAD, and the task list must be `launch5c_tasks.json` as committed.

### cpu5s, 2026-12-22: C24's supplement again

In cpu5, C24's own analysis finished and its supplement stopped at a bug in its memory check, before it read a judge
file (`experiments/kjudge_supp/DEVIATIONS.md`). A name launches once, so the supplement gets a launch of its own. The
script and its plan are unchanged. `kjudge_supp_task.py` starts the script with a working memory probe, and refuses
unless C24's output folder holds exactly the five files cpu5 wrote. The author's yes was "Yes, launch it"
(2026-12-22), to "Launch the C24 supplement once on AWS, worst case USD 0.19?". Before the launch, this machine runs
`kjudge_needs.py --check-head` and `kjudge_supp_task.py --check`, and the supplement's files and C24's five files must
equal HEAD.

### cpu5x, 2026-12-22: the supplement and the G4 values checked

`experiments/kjudge_crosscheck/` counts the supplement's numbers again on the same saved scores, with a program
written from the plan's text alone, and counts C24's three G4 values with a second one. It writes its own
numbers before it opens the supplement's output, then compares the two. The author's yes was "yes, run the judge
check once on AWS" (2026-12-22), to "Can I run that judge check once on AWS, for at most USD 0.19?". The check's
files, the supplement's plan and output, and C24's gates.json and channels.json must equal HEAD.

## Task list (contract section 4)

A JSON list, run in order. Each task has exactly these keys:

    {"id": "c7",
     "cmd": ["python", "-B", "experiments/c7_completion_monitors/c7_run.py",
             "--out", "experiments/c7_completion_monitors/out"],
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
   no cause; a block of urllib's own user agent is the likely one. The new step, first tested with fakes only, has
   since run on cpu1_20261212T2006Z, cpu2_20261212T2029Z and cpu3_20261212T2052Z: each time pip was missing, dnf
   added python3-pip, and pip then installed uv from the pinned wheel (their `logs/_runner.log`). Then both allowed
   Pythons (3.12.15 and 3.13.14) with `uv python install`, whichever the tasks name: C7 and C8 run under 3.13.14 and
   call uv's managed 3.12.15 with no download for their offline gate (DELEGATED 2026-12-12; before, only the tasks'
   own Pythons were installed, and 3.12.15 came only with c11_sft, which is no longer a runner task);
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
task, c12_fit), 92 min for cpu3 (one task, c12), and 73 min each for cpu4 (two tasks, j6reads and j6reads_b) and
cpu5 (two tasks, kjudge and kjudge_supp). `launch1_tasks.json` asks for 45 + 60 = 105 min: backstop
10 + 48 + 63 + 2 = 123 min, contract figure USD 0.7649, budget check (128 min) USD 0.7960, under the USD 1.00 line.
`launch2_tasks.json` and `launch3_tasks.json` each ask for 45 min: backstop 10 + 48 + 2 = 60 min, contract figure USD
0.3731, budget check (65 min) USD 0.4042, under the USD 0.50 and USD 0.70 lines. Row (4)'s total: cpu1 0.7960 + 0.50
+ 0.70 = USD 1.996, within USD 2 (the three task files' worst cases come to USD 1.6044).

Row (7), 2026-12-19, at the same hourly figure USD 0.373111. A USD 0.60 line allows floor(0.60 / 0.373111 x 60)
= 96 billed minutes, so the timeouts may sum to at most 96 - 5 boot slack - 10 setup - 2 end - 3 per task: 73 min
for a launch of two tasks (cpu4, and cpu5 since 2026-12-21) and 76 min for one task (cpu5 before that).

* cpu4 asks for 30 + 30 = 60 min (`launch4_tasks.json`): backstop 10 + 33 + 33 + 2 = 78 min, contract figure
  78 / 60 x 0.373111 = USD 0.4850, budget check (83 min) USD 0.5161, under the USD 0.60 line.
* cpu5's timeout is the K-judge lane's choice, at most 70 min (`launch5_tasks.json`). At 70 min: backstop
  10 + 73 + 2 = 85 min, contract figure USD 0.5286, budget check (90 min) USD 0.5597, under the USD 0.60 line. At a
  timeout of T min (T at most 70), the backstop is T + 15 min and the budget check (T + 20) / 60 x 0.373111;
  `--plan` prints the figure for the file as written. `launch5_tasks.json` asks for 40 min and, for `kjudge_supp`
  (2026-12-21), 18 min: backstop 10 + 43 + 21 + 2 = 76 min, contract figure USD 0.4726, budget check (81 min) USD
  0.5037.
* The new total, with the recorded launches counted as the launcher counts them (`counted_usd`): the setup-failed
  cpu1_20261212T1850Z at its bound, USD 0.1047 (submitted 18:52:10, first seen ended 19:04:00, plus the 5 min boot
  slack, at USD 0.373111/h), and cpu1_20261212T2006Z, cpu2_20261212T2029Z and cpu3_20261212T2052Z at the worst
  cases their `launch.json` holds, USD 0.7960, 0.4042 and 0.4042: USD 1.7091 recorded. Then cpu4 0.5161 and cpu5 at
  most 0.5597 come to at most USD 2.7849; at the two budget lines, 1.7091 + 0.60 + 0.60 = USD 2.9091. Both are
  within USD 3.00 and both are over the old USD 2.00, which is why the total moves (DELEGATED 2026-12-19). With
  the task files as written (cpu5 USD 0.5037), the total is USD 2.7289, and cpu4 and cpu5 together are USD 1.0198,
  the "about USD 1.02 together" the author said yes to on 2026-12-19.
* cpu5t (2026-12-21) asks for 20 min: backstop 10 + 23 + 2 = 35 min, budget check (40 min) USD 0.2487, under its USD
  0.25 line. The total for every CPU launch is then 1.7091 + 0.5161 + 0.2487 + 0.5037 = USD 2.9776.
* cpu5c (2026-12-22) asks for 10 min: backstop 10 + 13 + 2 = 25 min, budget check (30 min) USD 0.1866, under its USD
  0.60 line. The total for every CPU launch is then USD 3.1642, within the USD 4.00 the author set that day.
* cpu5s (2026-12-22) asks for 10 min too: USD 0.1866, under its USD 0.19 line. The total is then USD 3.3508.
* cpu5x (2026-12-22) is the same size: USD 0.1866, under its USD 0.19 line. The total is then USD 3.5373.
* c14b (2026-12-24) has its own copy of the launcher's constants (`experiments/c14b_port/`) and its own records, so the
  launcher here doesn't count it. It counts by hand: 20 min, USD 0.2488 under its USD 0.25 line. The total is then at
  most USD 3.7861. A later launch here has to add that to what the launcher prints.

Recorded launches plus a new one must stay at or under USD 4.00 (USD 2.00 until row (7), USD 3.00 until
2026-12-22), and each launch name
launches once. The one exception (contract section 7 row (5), 2026-12-12, DELEGATED): a name may launch again when
`--collect` found every earlier launch of it terminated (or gone) with every task failed at rc 90, outputs
`no out/<task>.tar.gz` and log `missing`, that is, setup stopped before any task started (cpu1_20261212T1850Z: the
uv installer fetch got HTTP 403). Such a launch counts toward the total at a bound, (first_ended_utc -
submitted_utc + 5 min) at its recorded hourly price, where first_ended_utc is the first `--collect` that saw it
ended and later collects keep it. With two records of one name, `--status` and `--collect` need `--launch-id <id>`.
S3 storage of the inputs and outputs (a few hundred MB for days) costs well under a cent and is not in the figure.

DELEGATED choices: 10 min setup, 3 min per task for the kill grace and uploads, 2 min at the end, 5 min boot slack
(launch to the backstop being set, billed but not under the backstop), a 720-hour month for gp3 (AWS's per-second
prorating example uses a 30-day month; 730 would cost less), and rc 93 as the running placeholder. The
`logs/_runner.log` key, once a DELEGATED extra, is now contract section 7 row (2). DELEGATED 2026-12-19: the USD
0.60 lines for cpu4 and cpu5 and the USD 3.00 total.

The pinned prices are AWS's list prices read with `pricing get-products` on 2026-12-12 (effective 2026-12-01).
`--dry-run` and `--submit` read them again and refuse if any differs; then the pin is updated and the plan rerun.

## approvals.json (main session writes and commits it)

`--submit` reads `experiments/cpu_runner/approvals.json` at HEAD (the working-tree file must equal it):

    {"caller_root": {"words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""},
     "caller_root_1219": {"words": "<what was approved> 2026-12-19 \"Do everything in aws\" <...> <yes>"},
     "caller_root_1221": {"words": "<what was approved> 2026-12-21 \"Run on AWS\" <...>"},
     "caller_root_1222": {"words": "<what was approved> 2026-12-22 \"yes, raise it to USD 4 and run the count\""},
     "caller_root_1222s": {"words": "<what was approved> 2026-12-22 \"Yes, launch it\" <...>"},
     "caller_root_1222x": {"words": "<...> 2026-12-22 \"yes, run the judge check once on AWS\" <...>"},
     "launches": {
       "cpu1": {"usd": 1.00, "words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""},
       "cpu2": {"usd": 0.50, "words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""},
       "cpu3": {"usd": 0.70, "words": "<what was approved> 2026-12-12 \"Use the AWS instance, go ahead\""},
       "cpu4": {"usd": 0.60, "words": "<what was approved> 2026-12-19 \"Do everything in aws\" <...> <yes>"},
       "cpu5": {"usd": 0.60, "words": "<what was approved> 2026-12-19 \"Do everything in aws\" <...> <yes>"},
       "cpu5t": {"usd": 0.25, "words": "<what was approved> 2026-12-21 \"Run on AWS\" <...>"},
       "cpu5c": {"usd": 0.60,
                 "words": "<what was approved> 2026-12-22 \"yes, raise it to USD 4 and run the count\""},
       "cpu5s": {"usd": 0.19, "words": "<what was approved> 2026-12-22 \"Yes, launch it\" <...>"},
       "cpu5x": {"usd": 0.19, "words": "<...> 2026-12-22 \"yes, run the judge check once on AWS\" <...>"}}}

Each `words` cell must hold a YYYY-MM-DD date, the author's words in quotes, nothing like "not yet" or "pending"
(FR-1's rule, which refuses the word "not" anywhere in the cell), and the exact text of its round:
`2026-12-12 "Use the AWS instance, go ahead"` for cpu1, cpu2, cpu3 and `caller_root`; `2026-12-19 "Do everything in
aws"` for cpu4, cpu5 and `caller_root_1219`; `2026-12-21 "Run on AWS"`, which is itself his yes, for cpu5t and
`caller_root_1221`; `2026-12-22 "yes, raise it to USD 4 and run the count"`, also his yes, for cpu5c and
`caller_root_1222`; `2026-12-22 "Yes, launch it"`, his yes too, for cpu5s and `caller_root_1222s`; and
`2026-12-22 "yes, run the judge check once on AWS"`, his yes again, for cpu5x and `caller_root_1222x`
(`LAUNCH_WORDS`). A 2026-12-19 cell must also hold `<yes>`: the
author's yes to the launch as `YYYY-MM-DD "<his own words>"`, straight quotes, dated 2026-12-19 or later, other
than "Do everything in aws" itself (`YES_SINCE`; DELEGATED 2026-12-19: that sentence is his instruction, not the
yes naming both launches and their worst case that the main session needs first). `usd` must equal the launch's
budget line (so a cpu2 line still at row (3)'s USD 0.95, or a cpu4 line at anything but USD 0.60, is refused).
`--allow-root` needs the launch name's root line in every mode that calls AWS: `caller_root` for cpu1 to cpu3,
`caller_root_1219` for cpu4 and cpu5, `caller_root_1221` for cpu5t, `caller_root_1222` for cpu5c,
`caller_root_1222s` for cpu5s, `caller_root_1222x` for cpu5x (`ROOT_KEY`; DELEGATED 2026-12-19:
a line of its own, so the 12-12 line, given for at most USD 2 in total, stays as it was written and keeps serving
cpu1 to cpu3).
`launch_cpu_aws.py` and `run_tasks.py` must also equal their committed versions at HEAD, so the repository
holds the runner that ran, and so must the modules the launcher imports its safety rules from:
`experiments/fr1_lrspike/launch_fr1_aws.py` (caller and approval rules, bucket, account, instance profile,
ClientToken), `experiments/fr1_lrspike/fr1_job.py` (the uv version and its wheel's SHA-256) and
`experiments/e1b_registry.py`.
For cpu5, `--submit` also runs `experiments/kjudge_e1b/kjudge_needs.py --check-head` (`HEAD_CHECKS`; 2026-12-21) and
refuses unless it exits 0; `--dry-run` runs it too and lists the refusal. The bundle carries a record of what HEAD
holds, because the instance has no git, and only this machine can tell whether that record is stale. The launcher
first compares the files `experiments/kjudge_e1b/DEVIATIONS.md` pins in its ADD rows, that script included, with code
of its own (`PINS_ADDED`). It also refuses unless the second task's plan and script equal HEAD (`ALSO_AT_HEAD`) and
`kjudge_supp.py --check-freeze` exits 0, so the supplement can't run before its plan is committed or with a file that
differs from its pins; and unless the task list equals `launch5_tasks.json` at HEAD (`TASKS_FILE`).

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

The test of `launch4_tasks.json` and `launch5_tasks.json` is skipped until the main session writes those files.
