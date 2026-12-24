# Test suites on one AWS CPU machine

Runs the pytest suites under `experiments/*/tests` on one c7i.2xlarge instead of the author's PC, which has too little
free memory. The author's words, 2026-12-22 (UTC): "AWs for all the things", to "Should I still move our test runs to
AWS, with a USD 5 limit in total, or keep them on your PC?". This folder computes no result.

## Use

Run from the repository's root. Only `--submit` spends money.

    python -B experiments/cpu_tests/launch_tests_aws.py --plan    --suites=fr1b,n1
    python -B experiments/cpu_tests/launch_tests_aws.py --dry-run --suites=fr1b,n1 --allow-root
    python -B experiments/cpu_tests/launch_tests_aws.py --submit  --suites=fr1b,n1 --plan-id=<id> --allow-root
    python -B experiments/cpu_tests/launch_tests_aws.py --status  --allow-root
    python -B experiments/cpu_tests/launch_tests_aws.py --collect --allow-root

* `--plan` makes no AWS call. It builds the bundle in a temporary folder, checks it with the machine's own unpacker,
  prints the worst-case cost, what `--submit` would refuse, and the plan id that `--submit` wants back.
* `--dry-run` adds read-only AWS checks: earlier test launches and their machines, caller, prices, image, profile,
  zones, and RunInstances with `--dry-run`.
* `--status` and `--collect` take the newest launch, or the one `--launch-id` names. Both first ask AWS about every
  launch whose end isn't on record, whichever is named. `--collect` prints one line per suite and a last line PASS or
  FAIL, and exits 0 only on PASS.
* `--allow-root` is for an AWS login that is the account's root user. It counts only with the words in
  `approvals.json` at HEAD. Leave it out for an ordinary login.
* `--suites=all` takes every row of `suites.json` that isn't blocked. The blocked ones, and folders under
  `experiments/` that hold tests and have no row, are named on the plan and beside the verdict.

**Run `--status` after every launch until the machine is gone.** It powers itself off at the end, at its backstop and
at any later boot, and power-off terminates it. The stop at a later boot is a script the machine runs at each boot, as
in the K-judge launcher; it hasn't been tried on a real machine from here. If the start script never runs, nothing
ends the machine. `--status` then says PAST BACKSTOP and exits 2, and somebody has to terminate it by hand.

**One test machine at a time.** `--submit` refuses while an earlier one is up or can't be accounted for, so a repeated
command can't start a second one. If the answer to a launch was lost, its machine is found again by its tag. If AWS
lists none 15 minutes after the launch, the launch is over and keeps its worst case.

**Never commit `runs/cpu_tests/`.** Each launch keeps its record there. The folder isn't ignored by git, and it holds
instance ids. `--collect` writes nowhere else in the repository.

## Money

* All test launches together: at most USD 5.00, worst case. One launch: at most USD 0.60, which is 76 minutes for the
  suites with their setup. This is apart from the CPU runner's own total, and neither count sees the other.
* The record is written before the machine starts. A launch counts at its worst case until AWS shows its machine
  terminated. If AWS gives the end time, the launch counts the hours it really ran, over the worst case or not. If
  not, it counts the time up to that look plus 5 minutes, if that's less. AWS forgets a terminated machine after about
  an hour, so look within the hour or the launch stays at its worst case. A machine still up counts at least the hours
  so far.
* `--dry-run` and `--submit` also list the test launches on S3. One with no readable record here (another clone, a
  cleaned folder) counts USD 0.60. `--plan` makes no AWS call, so it counts only the records here.
* A record that can't be read counts USD 0.60. A launch that found no capacity in any zone, or whose upload failed,
  counts nothing.

## What is shipped

* The working tree's bytes of the files each suite names under `needs`, uncommitted edits included. The record holds
  each file's LF SHA-256, HEAD's commit id and the plan id.
* Never: `runs/`, `docs/`, `experiments/usd0_1210/` (but for the one file below), `paper/` (but for the four files the
  CPU runner allows), sealed folders, `.git` folders, keys and credentials. A file reached through a link or a Windows
  junction stops the launch.
* `experiments/usd0_1210/causal/c3_forms.py`, code without data, goes with the suites that import it: "yes, copy
  c3_forms.py and run them on AWS" (the author, 2026-12-22). The launcher holds it to one path and one SHA-256
  (`HELD_OK`). It's still kept out of git, so those suites can't run from a clone.
* For suites with `needs_git`: a git bundle of HEAD and its history, no other branch, ref or stash. The launcher
  refuses unless HEAD is on `origin/main`, as this PC knows it. That history does hold tracked files under `runs/`
  and `docs/`, which are on GitHub already. On the machine they stay in git's objects: nothing is checked out, so a
  suite sees HEAD through git and the shipped files on disk, nothing else.

On the machine every suite gets a tree of its own with only its own files, its own home and temporary folder, no AWS
access, and its own timeout. Four run at a time, the longest first.

## The verdict

PASS needs every requested suite to have counts, rc 0, no failure or error, at least `min_passed` passed tests, and no
skip that its row doesn't list with its reason. Missing counts are a FAIL. A PASS never covers deselected or skipped
tests, blocked suites or folders without a row, and all of them are printed.

`suites.json` has one row per suite. All suites share the pins under `with`. Test names are relative to the suite's
folder and match exactly; a name without `[parameters]` stands for all its parameter sets.

* `min_passed`: how many tests have to pass, from the last check of the row on the PC. Fewer means that tests are gone
  or weren't collected. When a lane drops tests on purpose, lower it. It also counts the tests that failed in that
  check only because of the PC, so they have to pass on the machine: 26 in `kjudge_e1b`, 2 in `n1`, 3 in
  `e1b_replication`, 11 in `j5_sample` and 9 in `j5_train` (paths too long for Windows), 1 in `j6_launch` (a 20 s
  timer on a busy PC) and 1 in `kjudge_crosscheck` (it takes Windows' `nul` for a file). `c13_c17_port` fails one test
  of its own there, `test_the_real_notes`, and will fail it on the machine too.
* `expect_skipped`: tests that skip by themselves on the machine. `why` is a part of the skip's own message, so a test
  that skips for a new reason is a FAIL. One that ran after all is printed, and its entry can go.
* `linux_failures`: tests that fail there only because of the platform. They're deselected, and still have to run on
  the PC.
* `withheld_failures`: tests that fail, on any system, because the rules above keep a file or a commit back. They're
  deselected in the same way. This list isn't in the build contract: such tests neither skip nor fail for the
  platform, so neither list of the contract fits them.
* `blocked`: why a whole suite can't run there. No row has it now.

When a lane adds a file its tests read, or freezes a draft (`PRESPEC_DRAFT.md` becomes `PRESPEC.md` with its
`.sha256`), update the row's `needs`. `--plan` refuses a file that's gone. It can't see one that was never listed:
that shows up as a failed or skipped test. Another session may have changed a suite since its row was checked, so read
the FAIL lines with that in mind.

## Files

* `launch_tests_aws.py`: the launcher, on the PC.
* `run_suites.py`: runs the suites on the machine as the one task of the CPU runner's `run_tasks.py`. It also holds
  the verdict, so the machine and `--collect` judge with the same code.
* `suites.json`, `approvals.json`: the rows, and the author's words with the total. Approvals count only at HEAD.
* `tests/`: a made-up repository with real git, and a fake AWS. A real `aws` process fails the test before it starts.

## What comes from the CPU runner, and what doesn't

`load_runner` loads a private second copy of `experiments/cpu_runner/launch_cpu_aws.py` and sets its constants for
test launches (folder, S3 prefix, totals, approvals, exclusions). It refuses if one of them no longer exists there.
From that copy come the bundle, the user data with its backstop, prices, image, caller and profile checks, `--status`,
redaction and the output scan. The plan id covers the runner's five files and this folder's three, so `--submit`
refuses when any of them changed since `--plan`.

Written here instead, because the runner's version can't be reused without an edit:

* The local refusals: the runner's allow one launch per name and want its files equal to HEAD.
* Submit: the runner's writes the record only after the machine has started.
* The count of what was spent: the runner's skips a folder with no record.
* Collect: the runner's unpacks into the repository tree and exits 0 when a task failed.

## Seen on Linux, and not

The first launches ran on 2026-12-22. Seen since then: git installed from inside a task, the packages with torch,
suites that read HEAD through git, and each suite's time and peak memory, which `--collect` prints. Not seen yet: the
end of a suite that runs past its `timeout_min`, when its process group has to be killed.

Each `timeout_min` comes from the suite's runs from its shipped files on the PC, about five times the slowest or, for
runs measured while the PC was overloaded, somewhat over the slowest. `e1b_replication` has 60 against 32 measured,
because one launch can't hold more. Replace them with the times `--collect` prints. A suite that gets back its
deselected tests needs more.
