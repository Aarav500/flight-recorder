# Port notes: phase B of C13 to C17 on the AWS CPU runner (launch phaseb)

Written 2026-12-21 and finished 2026-12-23, before any launch and before any real cache existed. The port adds no
analysis and holds no result. It starts the frozen commands of six folders, unchanged, on the CPU runner
(experiments/cpu_runner/README.md).

DELEGATED 2026-12-21: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every choice below. The instruction is "Do everything in aws" (2026-12-19) and "PLs do
everything on aws" (2026-12-21). Neither is a yes to this launch, which needs the author's own yes naming it and its
limit, USD 1.93.

CPS and C13 to C17 below are the PRESPEC.md files of experiments/c13_cache, c13_resolution_digest,
c14_mechanism_degradation, c15_channel_ladder, c16_detection_limits and c17_out_of_family, with line numbers.

## 1. What runs

One launch, phaseb, with six tasks in the frozen order (CPS:46-50). phaseb_needs.py makes the task entries, which are
kept in launch_tasks.json. launch_phaseb_aws.py starts them: it's the CPU runner's launcher with this launch's limits,
approvals, storage and records set on a private copy, as experiments/c19_aws/ does. The runner's folder isn't edited.

| task | frozen commands, in order | text | timeout |
|---|---|---|---|
| cache | extract.py with all 12 families, then gates.py | CPS section 9 | 25 min |
| c13 | run_c13rd.py, then d3_trace.py --runs | C13:888, C13:891 | 15 min |
| c14 | c14_run.py, then c14_recheck.py | C14:439, C14:441 | 15 min |
| c15 | c15_run.py | C15:727 | 160 min |
| c16 | c16_run.py | C16:689 | 25 min |
| c17 | c17_run.py | C17:304 | 15 min |

Each command is started as `python -X utf8 -B <script> <arguments>` from the repository root, in its own process, with
PYTHONIOENCODING=utf-8 and PYTHONDONTWRITEBYTECODE=1. A test compares the arguments with the pre-specs' own text.

- C13 to C17 are refused unless the cache task finished in this launch, gates.txt ends ALL PASS, and no cache file has
  changed since. If the gates fail, no lane runs and the author decides what happens next (CPS:207).
- C16 is also refused unless C15 finished. Without C15's output C16 still runs, on a different reading
  (c16_run.py:576-596), so after it the wrapper also checks that C16's header says it read C15.
- C13's, C14's or C17's failure stops nothing else. No pre-spec makes one lane's success a condition of the next.
- A task stops at the first command that exits nonzero, whose gate file doesn't end in its pass line, that writes
  outside its declared files or leaves one out, or that asks a stand-in for something it doesn't answer.
- d3_trace.py exits 1 when it finds a trace problem. The c13 task then counts as failed, though run_c13rd.py's files
  are complete and come back. Read record.json before treating C13 as lost.

## 2. What differs from the frozen texts, and why

No file in the six folders changes, and nothing is patched in memory. Five things differ.

1. Where it runs. Each text has the line "No AWS, no downloads, no installs" (CPS:10, C13:48, C14:27, C15:37, C16:42,
   C17:24). The cost lines C13:23-24, C14:16, C15:14, C16:33 and C17:13 say USD 0, and in different words no spend, no
   launch or no network. The port runs them on one paid AWS instance, at most USD 1.93, which downloads Python and the
   pinned packages before the commands start. The reason is memory: the commands wait for 3 GB free and the author's
   machine rarely has it. Python 3.13.14, numpy 2.4.3 and scipy 1.17.1 are the versions in experiments/e1b_pins.json.
   C15 also gets scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0, as C8 did on this runner. The wrapper
   refuses other versions.
2. git. The instance has no git and no history. Six guards ask git which commit last touched each PRESPEC file and
   what it held, and d3_trace.py asks for two job files at three commits. A stand-in program named git answers them
   (section 3). So on the instance the guards do NOT talk to real git. They compare the bundled files with a record
   that real git made on the author's machine before the launch.
3. C16's memory query. c16_run.py:338-347 asks PowerShell and has no Linux branch. A stand-in program named powershell
   gives it /proc/meminfo's numbers in the same form, by the rule C7's Linux branch uses
   (experiments/c7_completion_monitors/c7_common.py:100-118). C16's thresholds and waits are its own.
4. The platform is Linux, not the author's Windows machine. The working rules name PowerShell for the memory check. On
   the instance the cache, C13, C14, C15 and C17 use the Linux branch their own code has.
5. The lanes' synthetic tests, which C13:877, C14:434, C15:734, C16:703 and C17:295 list, aren't run on the instance.
   They run on the author's machine before the launch, and each deviation entry gives the date.

The texts' rules on changes after the freeze are at CPS:362, C13:862, C14:306, C15:641, C16:631 and C17:262. CPS wants
an entry before the run and C17 before any number prints; all six get a dated entry before the run. The task refuses
to start while any of the six DEVIATIONS.md files, or C17's DEVIATIONS.sha256, is missing. C13's and C16's texts want
the entry in the result note or file as well, so it's carried over when those are written.

## 3. The git stand-in and its record

phaseb_head_record.json is made by `phaseb_needs.py --record` with read-only git, after everything else is committed.
It names the commit it was made at. It holds git's answers to the guards' questions, the SHA-256 of each blob they and
the trace read, and the hash of every committed input except run data. One result file and five scripts that git
doesn't hold are listed by hash.

Before the launch `phaseb_needs.py --check-head` asks real git again and exits 1 unless the record is committed, its
commit is HEAD or an ancestor of it, every hash is the same at HEAD, at that commit and in the working tree, each
pre-spec and its code table match, and the trace's commits are the ones runs/e1b/launches.json names. It also refuses
when a run file that git holds differs from HEAD or has a stranger beside it, and when launch_tasks.json isn't what
phaseb_needs.py makes. extract.py checks the run files of E1, E1b and FR-1 against pinned hashes itself. The launcher
runs it and refuses to submit when it fails.

standin_git.py answers `log -1 --format=%H` or `%H %cI` for the 12 PRESPEC paths and `show <commit>:<path>` for the
recorded blobs, and exits 128 for anything else. For `show` it prints the bundled file, and only when its hash is the
recorded one. Each request goes into the task's record, and a refused one fails the task. The unit tests compare its
output with real git byte for byte.

## 4. Who checks what

"Before" means on the author's machine, before the bundle is made.

| what | checked by | when |
|---|---|---|
| this file's ADD rows against the port's five files | the launcher's own code (PINS_ADDED) | before |
| the same rows | phaseb_start.py, before it starts the wrapper | on the instance, each task |
| the same rows again | phaseb_task.py | on the instance, each task |
| this file, the record, the launcher, the task list and phaseb_needs.py, against HEAD | the launcher | before |
| the record against real git | phaseb_needs.py --check-head, run by the launcher | before |
| every bundled file against the manifest | run_tasks.py | on the instance, once |
| every committed input but run data, against the record | phaseb_task.py | on the instance, each task |
| run data that git holds, against HEAD | phaseb_needs.py --check-head | before |
| each pre-spec and its code hashes | the frozen lane's own guard, through the stand-in | each command |
| the cache against its gate record | the frozen lane's own code; the wrapper compares hashes too | each lane |

The wrapper prints no result. What the frozen scripts print goes to out/<task>/<step>.log, which git ignores and which
comes back with the outputs. out/<task>/record.json holds the commit, the hashes of the port, the pre-specs and every
output, the versions, and each command's exit code, time and peak memory. Files come back even from a task that
failed, so read or quote no log and no output of a task whose record.json doesn't say done. The one exception is c13
when only d3_trace.py failed.

Exit codes: 7 refused before the first command, 8 a check failed after a command that exited 0, 143 stopped at the
timeout, otherwise the frozen command's own code.

## 5. Time and cost

Timed 2026-12-21 on the author's machine, on one synthetic cache of full size (fixture.make_fixture, realistic and
blind), one BLAS thread, while other jobs ran. The last column is an estimate; nothing here has been timed on the
instance.

| step | CPU time | peak memory | expected on the instance |
|---|---|---|---|
| extract and gates | not timed: they need run files | the text says at most 300 MB | 4 to 8 min |
| C13's D3 and D1, then D2 | 71 s, then 6 s | 175 MB | 1 to 3 min |
| C14 and its recheck | 9 s, then 7 s | 154 MB | about 1 min |
| C15 | 150 s and 314 s with 1/20 and 3/20 of most draws | 215 MB | 30 to 60 min |
| C16 | 123 s | 315 MB | 3 to 5 min |
| C17 | 14 s | 133 MB | about 1 min |

C15's estimate is a straight line through its two short runs, far outside the range they cover, so its timeout is the
150 CPU minutes its text allows plus 10 for the install and gates. A task that times out leaves the later ones to run,
but C16 is refused without C15, and the launch can't be repeated without a new yes.

Worst case: timeouts sum to 255 min, backstop 285 min, and 290 billed minutes at the runner's hourly figure, USD
0.3731 for one c7i.2xlarge with its disk and address, are USD 1.8034. The limit is USD 1.93 in all. The rest leaves
room for one try whose setup fails before any task starts, which the runner lets a name repeat; cpu1's counted USD
0.1047. Any other failure uses up the launch, a package download that fails as the cache task starts included, and
another needs a new yes. Expected: 50 to 90 min, about USD 0.31 to 0.56.

This money is outside the CPU runner's own total, which the author set at USD 4.00 on 2026-12-22 and which stood at
USD 3.5373 (experiments/cpu_runner/README.md). C19's launch, at most USD 1.62, is outside it too. With this one the
three come to at most USD 7.09. The question the author answers has to say so.

## 6. Tests

`python -X utf8 -B -m pytest -p no:cacheprovider experiments/c13_c17_port/tests` with PYTHONDONTWRITEBYTECODE=1, and
PHASEB_FULL=1 for the two rehearsals. All data is synthetic, and the commands and stand-ins are real processes.

- test_needs.py: the task entries, the pins, the record, and each way --check-head must refuse.
- test_standins.py: both stand-ins, compared with real git byte for byte, and each frozen guard run against them.
- test_task.py: the wrapper's checks before a command, after it, and when it's stopped.
- test_launcher.py: this launch's limits and approvals on the runner's launcher.
- test_whole.py: the frozen cache commands end to end on tiny source files, then a real failing gate; and, as the
  rehearsal, every lane's frozen program on a full-size synthetic cache through the same wrapper.

What they can't show: C13's D2 and its trace, and the gates that compare with stored numbers, run only on real data.
Every test here ran on Windows. The Linux parts (the sh stand-ins, wait4, SIGTERM) first run on the instance, where
the wrapper tries the stand-ins and one command of its own before it opens a run file.

Last run, 2026-12-23: all passed, both rehearsals included, except the SIGTERM test, which Windows skips. The six
folders' own synthetic tests passed the same day, with their deviation entries in place.

## 7. Order before a launch

1. Add the six DEVIATIONS.md files and C17's DEVIATIONS.sha256, and commit them with this folder.
2. Run `phaseb_needs.py --record` and commit phaseb_head_record.json.
3. After the author's yes, commit approvals.json here: `launches.phaseb` with usd 1.93 and the author's dated words,
   and `caller_root` with the same. The launcher checks only that a dated quote is there, so read it: it has to be a
   yes that names this launch and USD 1.93.
4. `phaseb_needs.py --check-head` must exit 0. Then the launcher's --plan, --dry-run and --submit.

runs/cpu_phaseb/ holds the launch's records and an instance id, and is never committed. A later commit that changes
any input the record covers makes it stale; run step 2 again. A change to one of the five files below needs a new row
here (`phaseb_needs.py --pins` prints them) and then step 2.

## 8. Pins

LF SHA-256 of the port's own files. Nothing else pins them. These rows are over 118 characters because a path and
a hash can't be split.

ADD experiments/c13_c17_port/phaseb_start.py 9637ceb8a3d3436ef61856dba59cc3dd11a98998799a11fd070c429731d614b7 2026-12-23 the starter the runner names
ADD experiments/c13_c17_port/phaseb_task.py c95fb382ca742cdfe277c34bb93b6f8859168409ae9cf06e9388752942ea1e82 2026-12-23 the wrapper
ADD experiments/c13_c17_port/phaseb_needs.py 8ca4ef8d30ec1e2205059d30e198973e4cadfcb662f729af925f10e8d3b2ea29 2026-12-23 task entries, record, HEAD check
ADD experiments/c13_c17_port/standin_git.py eddafeff11d8d8882b1abd5af9e8d5f3d2989e72f5659e3a60f2878f13bd6d10 2026-12-21 the git stand-in
ADD experiments/c13_c17_port/standin_powershell.py 0013ba00b5d498a4d37465176ff864bf84bd98271ed42f51573034959238b1db 2026-12-21 C16's memory query
