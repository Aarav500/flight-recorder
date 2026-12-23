# Port notes: phase B of C18 to C22 on the AWS CPU runner (launch phasec)

Written 2026-12-23, before any launch and before any of the five programs loaded an array of the real cache or scored
anything. The port adds no analysis and holds no result. It starts the frozen commands of five folders, unchanged, on
the CPU runner (experiments/cpu_runner/README.md).

DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every choice below. The instruction is "Do everything in aws" (2026-12-19), "PLs do
everything on aws" (2026-12-21) and "Yes, build it" (2026-12-23), the last one to building and testing this launch.
None of them is a yes to the launch, which needs the author's own yes naming it and its limit, USD 1.93.

C18 to C22 below are the PRESPEC.md files of experiments/c18_sequential_baseline, c19_protocol_tests,
c20_metric_panel, c21_onset_uncertainty and c22_usd0_fr4_fr6, with line numbers.

## 1. What runs

One launch, phasec, with five tasks. phasec_needs.py makes the task entries, which are kept in launch_tasks.json.
launch_phasec_aws.py starts them: it's the CPU runner's launcher with this launch's limits, approvals, storage and
records set on a private copy.

| task | commands, in order | text | timeout |
|---|---|---|---|
| c19 | phasec_trial.py (made-up data), then c19_run.py --real | c19_run.py's docstring | 120 min |
| c18 | c18_run.py | c18_run.py's docstring | 20 min |
| c20 | c20_run.py | C20:485 | 30 min |
| c21 | c21_run.py, then c21_recheck.py | C21:281, C21:283 | 60 min |
| c22 | c22_run.py | C22:250 | 30 min |

Each command is started as `python -X utf8 -B <script> <arguments>` from the repository root, in its own process, with
PYTHONIOENCODING=utf-8 and PYTHONDONTWRITEBYTECODE=1. A test compares the arguments with the frozen texts.

- The cache is the one launch phaseb built and its gates passed. It's bundled as it stands. Nothing is extracted
  again.
- 19 single files and one folder go to private storage and the instance without being in git. The files are the
  cache's 12 arrays; the four scripts under paper/analysis/ that the CPU runner allows; and c3_forms.py,
  fpi_harness.py and out/c3_rescore.json under experiments/usd0_1210/causal/. Nothing else under
  experiments/usd0_1210/ goes. C19's study shipped the first two of those three, and launch phaseb the first and the
  third. The folder is runs/e1b/main, which holds 96 of C20's run files with their logs, status files and manifest.
  Launch phaseb shipped it too.
- C18 prints C19's verdicts beside its rows, so C19 goes first and C18 is refused unless C19 finished. C18's text
  allows a run without them (C18:475-482), but then its table would have to be made again.
- No other task depends on another. One that fails stops nothing but C18, and that only when it's C19.
- A task stops at the first command that exits nonzero, whose output doesn't pass the check in section 4, that writes
  outside its declared files or leaves one out, or that asks a stand-in for something it doesn't answer.

## 2. The code is launch phaseb's

experiments/c13_c17_port/ ran C13 to C17 on this runner on 2026-12-23. Its wrapper, its lists' code and its two
stand-ins are reused as they are, and that folder isn't edited. phasec_needs.py and phasec_task.py each load a private
copy of the matching file there and set this launch's lists on it. A name the copy doesn't have is refused, so a list
can't stay at phaseb's by a spelling mistake. The four reused files have rows in section 9 too.

One pair of names reads oddly in the copy. Launch phaseb had one lane, C17, whose text wants its DEVIATIONS.md hashed
beside it. Here that lane is C22, so the copy's C17 and C17_DEV_SHA hold C22's paths.

The list code has 11 lanes, not five. C13 to C17's folders are in the bundle because C19 scans every lane folder and
lists each one (C19:130-200). Their code and texts are hashed like the rest, and nothing of theirs is started.

## 3. What differs from the frozen texts, and why

No file that a pre-spec hashes changes, and nothing in the lanes is patched in memory. Five things differ.

1. Where it runs. Each text has the line "No AWS, no downloads, no installs" (C18:57, C19:46, C20:36 and C20:50,
   C21:23, C22:22) and a cost line that says USD 0 (C18:24, C19:30, C20:18, C21:12, C22:9). The port runs them on one
   paid AWS instance, at most USD 1.93, which downloads Python and the pinned packages before the commands start. The
   reason is memory: the commands wait for 3 GB free and the author's machine rarely has it. Python 3.13.14, numpy
   2.4.3 and scipy 1.17.1 are the versions in experiments/e1b_pins.json. C20 also needs scikit-learn, so all five
   tasks get scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0, as C15 did. The wrapper refuses other versions.
2. git. The instance has no git and no history. The five guards ask git which commit last touched each PRESPEC file
   and what it held, and C22 asks when C18 froze. A stand-in program named git answers them from
   phasec_head_record.json. So on the instance the guards do NOT talk to real git. They compare the bundled files with
   a record that real git made on the author's machine before the launch. experiments/c13_c17_port/PORT_NOTES.md
   section 3 describes both.
3. The platform is Linux, not the author's Windows machine. The working rules name PowerShell for the memory check.
   All five use the Linux branch of C7's memory code, so the powershell stand-in is only there because the wrapper
   checks that both answer.
4. The trial in front of C19's command (section 5).
5. The lanes' synthetic tests aren't run on the instance. They run on the author's machine before the launch, and each
   deviation entry gives the date.

Each of the five folders has a dated entry in its DEVIATIONS.md, and C22's is hashed in DEVIATIONS.sha256. The task
refuses to start while one is missing.

## 4. What the wrapper checks after a command

The gate file of every lane has to end in ALL PASS. These checks come on top. Each finds something that a missing file
or a machine difference would leave out while the program still exits 0. None reads a rate, a count or which way a
verdict went.

| task | the task fails unless |
|---|---|
| c19 | nothing was left out (the list below) |
| c18 | c18.json says it read C19's verdicts, with none dropped as stale |
| c20 | c20.json says it used C14's output, for both families |
| c21 | verify/recheck.txt starts with RECHECK PASS |
| c22 | verify/gates_c22.txt says M5 is in |

For C19, the output says it's complete. C18's, C20's and C22's hook modules each have a row, and the scan names the
six lanes without a hook. Every row has its checks, and none reads ERROR in all of them, which is what C19 writes when
it couldn't score the target at all. The child process ran, and it wasn't refused a file outside the scoring. The leak
screen ran.

Anything else passes here and is kept: a FAIL, an ERROR short of all five checks, and a T2(b) FAIL because the child
couldn't score one target or was refused a file for it. C19's text keeps these in its output and goes on (C19:299,
C19:663-668, C19:700-711), so the port doesn't throw them out. The trial does stop on an ERROR or a T2(b) FAIL. XB11's
row may have no checks when C19's own Gate X refused it.

A T2(b) FAIL or any ERROR in the real run is checked for a machine cause before it's written up as a finding. C19
reads a T2(b) FAIL as a detector that uses what it shouldn't, but the comparison is bit for bit and the output doesn't
say how far apart the scores were. A difference in the last bits would look the same.

"Before" means on the author's machine, before the bundle is made.

| what | checked by | when |
|---|---|---|
| this file's ADD rows against the port's eight files | the launcher's own code (PINS_ADDED) | before |
| the same rows | phasec_start.py, then phaseb_task.py's code | on the instance, each task |
| this file, the record, the launcher, the task list and phasec_needs.py, against HEAD | the launcher | before |
| the record against real git | phasec_needs.py --check-head, run by the launcher | before |
| the 150 run files C20 reads, against the hashes in the cache's index.json | phasec_needs.py --check-head | before |
| every bundled file against the manifest | run_tasks.py | on the instance, once |
| every input but C20's run files, against the record | the wrapper | on the instance, each task |
| each pre-spec and its code hashes, and the cache against its gates | the lane's own guard | each command |

The wrapper prints no result. What the programs print goes to out/<task>/<step>.log, which git ignores and which comes
back with the outputs. out/<task>/record.json holds the commit, the hashes, the versions, and each command's exit
code, time and peak memory. Files come back even from a task that failed, so read or quote no log and no output of a
task whose record.json doesn't say done.

Exit codes: 7 refused before the first command, 8 a check failed after a command that exited 0, 9 the trial failed,
143 stopped at the timeout, otherwise the frozen command's own code.

## 5. The trial

C19's J1 T2(b) scores each target again in a child process that refuses to open any file it doesn't expect. When C19's
tests ran on Linux on 2026-12-22 that child couldn't start, because the bundle lacked
experiments/usd0_1210/causal/fpi_harness.py. The file is bundled now, but the child has still never passed on Linux.
If it failed for the first time in the real run, C19's real output would hold a fault of the port.

So the c19 task starts with phasec_trial.py: C19's whole --real command, as it is, on the cache folder's own small
fixture (seed 3, E1b only), in a temporary folder outside the repository copy. It has to exit 0, be labelled
SYNTHETIC, pass the wrapper's own check for C19, hold no ERROR in any check, and have the child process agree bit for
bit on every target. Otherwise it exits 9 and the real command isn't started. A plain FAIL of a check doesn't stop it:
on a cache this small 9 of the 240 come out FAIL on the author's machine too. It reads no run and no real cache, and
its output is deleted.

## 6. Time and cost

Timed 2026-12-23 on the author's machine by the rehearsal: each program at its frozen size on one made-up cache of
full size (fixture.make_fixture, realistic and blind), through the wrapper, while other jobs ran. The trial uses its
own small cache.

| step | time here | timeout |
|---|---|---|
| the trial, then C19 | 5.7 min, then 12.1 min | 120 min |
| C18 | 2.5 min | 20 min |
| C20, without its run-file pass and XB11's rows | 50 s | 30 min |
| C21, then its recheck | 4.3 min, then 3.6 min | 60 min |
| C22 | 7.0 min | 30 min |

That's 36 min in all. Launch phaseb's programs took between a quarter of their time here and about the same on the
instance, so the tasks should need 15 to 45 min there. With the start-up and the packages, expect 25 to 60 min and USD
0.16 to 0.37. C19's text guesses 2 to 3 hours of CPU (C19:716-724) from a timing on a loaded machine; its whole
command took 12.1 min here. A second full-size C19 the same day, on the final files, took 41.9 min, because Windows
ran it at reduced speed as a background program. Its limit holds for that one too.

Worst case: timeouts sum to 260 min, backstop 287 min, and 292 billed minutes at the runner's hourly figure, USD
0.3731 for one c7i.2xlarge with its disk and address, are USD 1.8158. The limit is USD 1.93 in all. The rest leaves
room for one try whose setup fails before any task starts, which the runner lets a name repeat; cpu1's counted USD
0.1047. For that, --collect has to see the machine gone within about 13 minutes of the submit, or the runner counts
more and refuses. Any other failure uses up the launch, and another needs a new yes.

This money is outside the CPU runner's own total, which the author set at USD 4.00 on 2026-12-22 and which stood at
USD 3.5373 (experiments/cpu_runner/README.md). C19's study, at most USD 1.62, and launch phaseb, at most USD 1.93, are
outside it too. With this one the four come to at most USD 9.02. The question the author answers has to say so.

## 7. Tests

`python -X utf8 -B -m pytest -p no:cacheprovider experiments/cpu_port_c18_c22/tests` with PYTHONDONTWRITEBYTECODE=1,
and PHASEC_FULL=1 for the rehearsal. The commands and stand-ins are real processes.

- test_needs.py: the task entries, the lists, the record, the run files' hashes, and what --check-head must refuse.
- test_task.py: the commands against the frozen texts, the order, each check in section 4, the pins and the starter.
- test_guards.py: the lanes' own guards on the real cache's files, in a tree that holds only the bundled files, with
  real git's answers behind the stand-in. The memory rule is replaced by a stop, so no array is loaded and nothing is
  scored. For C22 only its pre-spec check and M5's condition run, not its cache guard.
- test_launcher.py: this launch's limits and approvals on the runner's launcher. No AWS call.
- test_whole.py: the trial through the wrapper; and, as the rehearsal, every lane's frozen program at its frozen size
  on a full-size made-up cache, through the wrapper, in a tree that holds only the bundled files.

What they can't show: the gates that compare with stored numbers, C20's run-file pass and XB11's rows run only on real
data. Every test here ran on Windows. The Linux run is new for these programs as a whole, though the suites of C18,
C20, C21 and C22 passed on an AWS Linux machine on 2026-12-22.

Last run, 2026-12-23: all passed, the trial and the five rehearsals included. The five folders' own synthetic tests
passed the same day, with their deviation entries in place: C18 56, C19 155, C20 104, C21 33 with 1 skipped, C22 38.
The skipped one applies only to C21's draft.

## 8. Order before a launch

1. Commit this folder with the five DEVIATIONS.md files and C22's DEVIATIONS.sha256.
2. Run `phasec_needs.py --record` and commit phasec_head_record.json.
3. After the author's yes, commit approvals.json here: `launches.phasec` with usd 1.93 and the author's dated words,
   and `caller_root` with the same. The launcher wants the instruction, 2026-12-21 "PLs do everything on aws", another
   dated quote, and the words "C18 to C22" and "USD 1.93". It refuses "Yes, build it". It can't tell whether the quote
   is a yes, so read it.
4. `phasec_needs.py --check-head` must exit 0. Then the launcher's --plan, --dry-run and --submit.
5. The launch record is written only after AWS has accepted the instance. So if --submit ends without LAUNCHED or NOT
   LAUNCHED, look for an instance named fr-cpu-phasec_* before trying again. A second --submit wouldn't know about it.

runs/cpu_phasec/ holds the launch's records and an instance id, and is never committed. A later commit that changes
any input the record covers makes it stale; run step 2 again. A change to one of the eight files below needs a new row
here (`phasec_needs.py --pins` prints them) and then step 2.

## 9. Pins

LF SHA-256 of the port's own files and the four it reuses. These rows are over 118 characters because a path and a
hash can't be split.

ADD experiments/cpu_port_c18_c22/phasec_start.py ae3ca83c695c9d337d4200264ace7029d2afb6f3fd78910c34801078590e9154 2026-12-23 port file
ADD experiments/cpu_port_c18_c22/phasec_task.py 226b5b33a9e6e614e6be2be1158851323008a216e1550373c579cafb30b2d620 2026-12-23 port file
ADD experiments/cpu_port_c18_c22/phasec_needs.py c9b0fef19af279342e36d119003434baa4429bae20bba0748310ee35befbf561 2026-12-23 port file
ADD experiments/cpu_port_c18_c22/phasec_trial.py 20117da67ec8538fe6857337dbc284b6862d8cfa1988b2bda02eb38bbcde57fe 2026-12-23 port file
ADD experiments/c13_c17_port/phaseb_task.py c95fb382ca742cdfe277c34bb93b6f8859168409ae9cf06e9388752942ea1e82 2026-12-23 port file
ADD experiments/c13_c17_port/phaseb_needs.py 8ca4ef8d30ec1e2205059d30e198973e4cadfcb662f729af925f10e8d3b2ea29 2026-12-23 port file
ADD experiments/c13_c17_port/standin_git.py eddafeff11d8d8882b1abd5af9e8d5f3d2989e72f5659e3a60f2878f13bd6d10 2026-12-23 port file
ADD experiments/c13_c17_port/standin_powershell.py 0013ba00b5d498a4d37465176ff864bf84bd98271ed42f51573034959238b1db 2026-12-23 port file
