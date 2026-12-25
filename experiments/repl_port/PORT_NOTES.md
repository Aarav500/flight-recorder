# Port notes: the replication's registered analysis on the AWS CPU runner (launch repla)

Written 2026-12-24 and 25, after all 294 main runs had ended and before any main run's result file was opened. The
port adds no analysis and holds no result. It starts the frozen program once, unchanged, on the CPU runner
(experiments/cpu_runner/README.md), the way launches fr6a and c14b did.

DELEGATED 2026-12-24: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every choice below.

The author's instruction is "PLs do everything on aws" (2026-12-21) and "Can you do it on aws" (2026-12-24). Neither
is a yes to the launch. The launch needs the author's own yes to a question that names the replication's main analysis
and its limit, USD 0.50. That yes goes in approvals.json.

## 1. Why

analyze_repl.py waits up to 30 minutes for 3 GB of free physical and 3.5 GB of free virtual memory before it reads the
runs, and then stops. The author's machine had 1.1 GB of physical memory free at 23:21Z on 2026-12-24. The author was
asked to close programs so that it had the memory, and answered "Can you do it on aws".

## 2. What runs

One task, `python -X utf8 -B experiments/e1b_replication/analyze_repl.py`, from the repository root. It's the
program's own command; `-X utf8` only fixes the text encoding. repla_task.py starts it and checks what's around it. It
never prints a p value, a verdict or a count from the report. The one count it repeats is how many runs are owed, when
the program stops for that. When the program stops with an error, the task repeats the error and no other line.

Before the command, the task refuses unless:

- every bundled file is the one repla_head_record.json names (committed files by LF SHA-256, the others by SHA-256);
- repla_task.py, repla_needs.py and standin_git.py equal their rows in section 6;
- Python is 3.13.14, numpy 2.4.3 and scipy 1.17.1 (experiments/e1b_pins.json);
- uv can run Python 3.12.15 without a download, since the program computes the gate g again under the Python that each
  run logged;
- the program's free-memory question gets an answer;
- experiments/e1b_replication/out/ doesn't exist, and no earlier try left a record.

Then the program makes all of its own checks: the freeze, the pins, the manifest, and its memory floors.

After it, record.json has one of these states.

- "done", exit 0: the program exited 0, wrote its report and its results file, changed no other file, and got an
  answer to every git request. When the planted control fails, the program also writes its sealed file. The task
  prints that file's name and hash, as it does for the other two, and nothing in it.
- "runs needed first", exit 9: the program found that a run has to be launched or replaced before the analysis
  (PRESPEC.md section 8), changed no file, and got an answer to every git request. It stops there before it computes
  any detector value. That isn't the registered analysis, and the replacement runs need the author's yes. This job
  can't go again after them: it bundles the main stage alone, and its limit is used up.
- "failed" or "refused", any other exit: the record says why.
- "running" or "checking": the machine or the 60-minute limit stopped it, and the record doesn't say why. With no
  record at all the task never started. The runner's log says more in both cases.

An output whose record doesn't say "done" isn't used.

## 3. What differs from a run on the author's machine

No pinned file changes, and nothing is patched in memory. Three things differ, and the plan's DEVIATIONS.md has a
dated entry for them, committed before the launch.

1. The machine is one AWS instance with Linux. It downloads uv's managed builds of both Pythons and the two packages
   before the command starts, and nothing after that. The versions are the ones of the author's machine. The builds
   aren't, so a computed figure could differ in its last digits.
2. The program reads free memory through PowerShell, and there is none. The task puts a program named powershell on
   PATH that runs experiments/e1b_replication/tests/linux_powershell.py. It answers that one question with the
   instance's own numbers from /proc/meminfo, and fails on any other: physical is MemAvailable, and virtual is
   MemAvailable plus free swap. Both floors still hold. That file was written for the replication's tests and isn't
   pinned by its plan; the record holds its hash as committed.
3. The instance has no git and no history. The program asks git for four files as committed at HEAD, for PRESPEC.md at
   the freeze commit, and for the job template and the lock at each run's commit. It also checks that four modules
   aren't committed at HEAD. standin_git.py answers exactly those requests, from the bundled files and the hashes in
   repla_head_record.json. So on the instance the program does NOT talk to real git. Real git made the record on the
   author's machine, and `--check-head` compares every answer with real git again right before the launch. There it
   also runs the program's own check of its freeze against real git.

## 4. The files that go to AWS

353 single files, about 1.6 GB, go to the private bucket and the instance: 51 committed ones, the record, and 301 that
git doesn't hold. Those are the 294 main runs with their manifest, the launch records, the measured hours, and four
analysis modules that the program imports. The runs were trained on AWS and came from that bucket. Their logs, the
riders' files and the status copies stay on the author's machine.

The files hold the models' answers as well as the numbers. They stay in the author's own private bucket.

## 5. Cost, time and order

One c7i.2xlarge at USD 0.3731 an hour with its disk and address. The task's timeout is 60 minutes. With setup, padding
and boot slack that's 80 billed minutes, so at most USD 0.4975. The limit is USD 0.50, which leaves no room for a
second launch.

The time goes to two steps that the tests' 198 made-up runs hardly touch. The program scores up to 58,800 different
answers of the twins, each in a Python process of its own, 8 at a time. It also computes the gate again for the 3,200
answers of each run. tests/test_speed.py times both. On 2026-12-25 all tests of this folder passed on the Linux test
machine, which is the same instance type (launch tests_20261225T0028Z: 72 passed, and the 2 skipped ones need the run
files and pass on the author's machine). There an answer took 12.3 ms and a run's gate 0.53 s, so the two steps take
about 15 minutes at the most answers there can be. The author's machine would need about 19. The rest of the program
took under a minute on the made-up runs.

The money is outside the CPU runner's USD 4.00 total. It counts toward the replication's own line, whose worst case
goes from USD 1,965.45 to USD 1,965.95, under the USD 1,971 that the author was told on 2026-12-18.

1. Stop any program or chat on the author's machine that has started analyze_repl.py or would start it. Check that no
   such process is waiting for memory: it leaves no out/ folder while it waits, so no check here would see it.
2. Commit this folder and the entry in the plan's DEVIATIONS.md. The entry has to name "launch repla".
3. When all 294 runs and their manifest are here: `repla_needs.py --record`, then commit repla_head_record.json.
4. Put the author's yes and its question in approvals.json, in both cells (launches.repla.words and
   caller_root.words), and commit it. Each cell needs the instruction of 2026-12-21, the new dated quote,
   "replication" and "USD 0.50". The check refuses those two instructions as the yes, whatever their date. It can't
   tell whether another quote is one, so read it.
5. `repla_needs.py --check-head`, then `launch_repla_aws.py` with `--plan`, `--dry-run`, `--submit`, `--status` and
   `--collect`. If `--submit` ends without saying LAUNCHED, look for an instance named fr-cpu-repla_* before trying
   again. A second `--submit` wouldn't know about it.
6. After the launch, don't start analyze_repl.py on the author's machine. Until `--collect` there's no out/ folder
   there, so nothing would refuse it.
7. After `--collect`, check that out/repla/record.json is there and says "done" before opening anything in the plan's
   out/ folder. run.log holds the whole report, so the same goes for it. If the record says "runs needed first",
   run.log holds the selection lines only (reasons, arms, tasks and seeds, no outcome) and may be opened to see which
   runs are owed.

The analysis runs once. If the task fails, its record or the runner's log says why, and nothing is launched again
without a new yes. After any state but "done", a dated DEVIATIONS.md entry and the author's word come before anything
runs again. After any state but "done" or "runs needed first", nothing in out/ is opened, and not run.log either.

A sealed file, if there is one, stays unopened and uncommitted, and nobody computes H1 or H2 another way, until a
rerun's control passes or the author records that the search has ended (experiments/e1b_analysis_spec.md, section
1.13, which PRESPEC.md follows on a failed control). No ignore rule covers it, so commit the plan's out/ folder by
exact path.

runs/cpu_repla/ holds the launch's records and an instance id. No ignore rule covers it, so it's never committed:
commit other files by exact path.

## 6. Hashes

LF SHA-256, printed by `repla_needs.py --pins`. The launcher compares them before it starts anything.

ADD experiments/repl_port/repla_task.py 8eb79fa0192e53a471896dee415d1f0dce14e73dc871dec05bbef7417022ec70 2026-12-25 port file
ADD experiments/repl_port/repla_needs.py 4fd43f4d402c66ca9d6023d14286e85c25a33288a86f0e58b7b7fc790f457b97 2026-12-25 port file
ADD experiments/repl_port/standin_git.py b42b065e853a724c51327fb25b67725e45d2af1140276025bb70a7d8abb17ce8 2026-12-25 port file
