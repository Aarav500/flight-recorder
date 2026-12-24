# Port notes: C14b's locked test on the AWS CPU runner (launch c14b)

Written 2026-12-24, after the plan was frozen (commit 255fd19) and before any FR-1b detector value was read. The port
adds no analysis and holds no result. It starts the frozen program once, unchanged, on the CPU runner
(experiments/cpu_runner/README.md), the way launch fr6a did (experiments/fr6_port/).

DELEGATED 2026-12-24: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every choice below. The author's words are in approvals.json.

## 1. Why

The author asked for the run to be on AWS. The author's machine also rarely has 3 GB of memory free, which this
project asks for before it loads E1b's runs.

## 2. What runs

One task, `python -X utf8 -B experiments/c14b_fr1b_detectors/run.py --run`, from the repository root. It's the command
in PRESPEC.md section 10; `-X utf8` only fixes the text encoding. c14b_task.py starts it and checks what's around it.
It never prints a count, a p value or a verdict, and of the results it reads only whether the two scripts agreed.

Before the command, the task refuses unless:

- every bundled file is the one c14b_head_record.json names (committed files by LF SHA-256, the others by SHA-256);
- c14b_task.py, c14b_needs.py and standin_git.py equal their rows in section 6;
- Python is 3.13.14, numpy 2.4.3 and scipy 1.17.1 (experiments/e1b_pins.json);
- experiments/c14b_fr1b_detectors/out/ doesn't exist, and no earlier try left a record.

Then run.py makes all of its own checks. It opens no FR-1b run until its --check part has given back E1b's and C14's
known numbers on that machine.

After it, the task fails unless the program exited 0, wrote its five files and changed no other file, was refused
nothing by the git stand-in, and says in comparison.json that c14b_core.py and recheck.py agree. An output whose
record doesn't say "done" isn't used.

## 3. What differs from a run on the author's machine

None of the five frozen files changes, and nothing is patched in memory. Two things differ.

1. The machine is one AWS instance with Linux. It downloads Python and the two packages before the command starts.
   PRESPEC.md section 10 says to run from the checkout that holds the runs and that the run needs no network and no
   paid machine. It isn't run there, so the plan's DEVIATIONS.md has a dated entry, committed before the launch.
2. The instance has no git and no history. run.py asks git three things: the repository's folder, whether its frozen
   files are committed, and whether they differ from the committed ones. standin_git.py answers from the bundled files
   and the hashes in c14b_head_record.json. So on the instance the program does NOT talk to real git. Real git made
   the record on the author's machine, and `--check-head` compares it with real git again right before the launch.
   There it also compares the frozen files with the freeze commit itself, and runs the program's own checks of the
   freeze, the pins, the census and the manifests against real git.

## 4. The files that go to AWS

241 single files, 717 MB, go to the private bucket and the instance: 30 committed ones, the record, and 210 that git
doesn't hold. Those are E1b's 96 runs with their manifest, FR-1b's census, its three stage manifests and its 105 runs,
and four analysis modules that E1b's code imports. FR-1b's runs were trained on AWS and came from that bucket. The
logs and status copies stay on the author's machine.

The files hold the models' answers as well as the numbers. They stay in the author's own private bucket.

## 5. Cost and order

One c7i.2xlarge at USD 0.3731 an hour with its disk and address. The task's timeout is 20 minutes. With setup, padding
and boot slack that's 40 billed minutes, so at most USD 0.2488. The limit is USD 0.25, which leaves no room for a
second launch.

This counts toward the CPU runner's USD 4.00 total, of which the earlier launches count USD 3.5373 at their worst
case. With this one it's at most USD 3.7861. The runner's own launcher doesn't see this launch, because its records
are in another folder. So the total is kept by hand, in the runner's README.md.

1. Commit this folder and the entry in the plan's DEVIATIONS.md. The entry has to name "launch c14b".
2. `c14b_needs.py --record`, then commit c14b_head_record.json.
3. `c14b_needs.py --check-head`, then `launch_c14b_aws.py` with `--plan`, `--dry-run`, `--submit`, `--status` and
   `--collect`. If `--submit` ends without saying LAUNCHED, look for an instance named fr-cpu-c14b_* before trying
   again. A second `--submit` wouldn't know about it.
4. The approval check can't tell whether a quote in approvals.json is a yes, so read it.
5. After the launch, don't start run.py --run on the author's machine. Until `--collect` there's no out/ folder there,
   so nothing would refuse it.
6. After `--collect`, check that out/c14b/record.json is there and says "done" before opening anything in the plan's
   out/ folder.

The test runs once. If the task fails, its record says why, and nothing is launched again without a new yes.
PRESPEC.md section 10 says what happens when the two scripts disagree or recheck.py stops. After any other stop, open
nothing in out/ and not run.log either, write a DEVIATIONS.md entry, and ask the author.

runs/cpu_c14b/ holds the launch's records and an instance id. No ignore rule covers it, so commit by exact path and
never commit it.

## 6. Hashes

LF SHA-256, printed by `c14b_needs.py --pins`. The launcher compares them before it starts anything.

ADD experiments/c14b_port/c14b_task.py 8eed5445c00f580ff11cc2ce435fd32bc72dde73f2a80b3ecff26ad33561dd66 2026-12-24 port file
ADD experiments/c14b_port/c14b_needs.py 3f5f9011d8da630ff174a4ad95c7f1e80a977ea9475d88d8d0c111406e68a664 2026-12-24 port file
ADD experiments/c14b_port/standin_git.py 3cc72a0ec70f31b9c5baf762f88bc2a8f3519e1641117d0d31d84581a31e5899 2026-12-24 port file
