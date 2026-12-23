# J6a's paid stages

J6a trains 57 runs on rented GPU machines: a pilot of 3, 48 main runs of the constrained arm (C), and 6 drift reruns
of E1b's runs. This folder launches them, collects them, checks them and exports them for the analysis. The job itself
is in `experiments/j6_constrained_twin/`, and E1b's job for the reruns is `scripts/e1b_job.py`.

Only `launch_j6_aws.py --submit` spends. The author's yes of 2026-12-22 is in `approvals.json`: 57 runs, and USD 926
for all launches together, relaunches included.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers each choice marked (D) below.

## Files

| File | What it is |
|---|---|
| `j6_registry.py` | the 57 runs, their order, packing, timers and paths, and how a run ended |
| `j6_safety.py` | the safety code, with no J6a run in it, so that another paid job can import it |
| `launch_j6_aws.py` | plan, dry run, submit, settle, status, collect |
| `approvals.json` | the author's words, and the evidence of each condition. Read at HEAD |
| `pins.json` | the SHA-256 of what mustn't change. Read at HEAD |
| `pinned/` | the launch order and the reducer, byte for byte as the analysis has them |
| `DEVIATIONS.md` | changes after the freeze, one line each: `<file> <old sha256> <new sha256> <date> <reason>` |
| `j6_read.py`, `link_check.py`, `pilot_report.py`, `drift_check.py` | the reader and the checks |
| `export_j6.py`, `EXPORT.md` | the analysis's input files, and what's in them |

## The seal

C redraws until 8 completions pass its gate, so its time and cost give its pass rate away, and a forecast of that rate
is still open. Until the seal ends, everything a run or a launch leaves behind stays in `runs/j6/SEALED/`, which is
never committed. For a run, the scripts print its id and one word: queued, running, finished or failed. For money they
print the timers' bound of what has launched, which no run's speed changes. A refusal that rests on a sealed thing
prints one fixed text, and its reason goes to `runs/j6/SEALED/reports/launch_notes.txt`. Don't copy anything from that
folder into a note, a message or a commit.

When a run finished is sealed too, since launch times are printed and the difference is its hours. So the launcher
shows nothing of an instance's end until the instance's hard bound has passed: 10 h 45 min after launch for a C run,
13 h 45 min for a host's pair. Until then its runs are `running`, `--collect` leaves them, and it keeps its place
among the 18. Only an instance that ended within an hour of its launch shows at once, because no run can finish in
that time. What `--status` prints and when `main --submit` finds a free place are then the same whatever C's speed.
One thing still shows: if C is so slow that the money runs out, launches stop before the 48th. A `seal_ended` row in
`decisions.json` drops the rule.

## Commands, in order

Run them from the repository's root. Leave `--allow-root` out unless the caller is the account's root user.

1. Before anything launches, in this order:
   1. Add the line `runs/j6/` to `.git/info/exclude`. Commit this folder and the job's, with the cells empty. That
      commit is C, the one every C run is baked from.
   2. Have C reviewed. A change to a module or a job file after that needs a new review and a new C.
   3. Write `JOB_PINS.md` in the joint repository, push it, and copy it to `runs/j6/pinned/` with the frozen
      `PRESPEC.md`, `PRESPEC.sha256` and `PRESPEC.md.ots`. J6's plan froze before this folder did, and says that no C
      run starts without that file. It names C in full (40 digits) and the LF SHA-256 of the job's three files, the
      eight modules here and the two pinned files. Each file's hash is
      `git show <C>:<path> | tr -d '\r' | sha256sum`.
   4. Fill `pins.json` and `approvals.json` (below), and commit. Later launches still say `--commit <C>`.
2. `python -B experiments/j6_launch/launch_j6_aws.py --plan` prints the runs and the hard bounds. No AWS call.
3. `... launch_j6_aws.py pilot --commit <C> --allow-root` is the dry run. It prints every reason not to launch at
   once. The same with `--submit` launches. The pilot can cost USD 60.54 at most.
4. `... launch_j6_aws.py --settle --allow-root` about every 45 minutes while instances are up. It keeps the hours of
   those that ended and prints one line that never changes. `--status` prints a word for each run.
5. `... launch_j6_aws.py --collect --allow-root` once the instances' time is up. `reports/launch_notes.txt` in the
   sealed folder has the times. Then `link_check.py`, and after the pilot `pilot_report.py`.
6. `... launch_j6_aws.py main --commit <C> --allow-root --submit`. The first submit can cost USD 374.48. Then a round
   of `--collect`, `link_check.py` and `main --submit` each time instances' time is up, until all 48 have launched.
   The main stage takes about two days.
7. `... launch_j6_aws.py relaunch --allow-root --submit`, if a run needs its one relaunch. Then `drift_check.py` and
   `export_j6.py`.

**Settle the hours in time.** EC2 forgets an ended instance about an hour after it ends. If nothing has asked by then,
the money line uses the time its boot log says it powered off, or, without that line, the hours since launch up to its
full bound, USD 20.18 for a C run. That's for good. It's an upper bound only if the instance's own shutdown worked.
One that outlived it, left no exit line and was never looked at counts too low, so look it up in CloudTrail. Put
`--settle` on a clock, and don't wait until you think a run has ended.

**OVERDUE.** An instance that has outlived its own shutdown costs money until someone ends it. `--settle`, `--status`
and every launch print it with the command that ends it.

## The cells to fill

`pins.json`: `plan.commit` is the joint repository's commit that holds the frozen plan, `plan.sha256` and
`plan.job_pins` are the LF SHA-256 of `PRESPEC.md` and `JOB_PINS.md`, and `job` has the job's three files.

`approvals.json`: a cell of words holds a date and the author's quoted words. Each condition holds `met`: "yes", a
`date` and `evidence`. The evidence names a file committed here, a commit of this repository, or `joint:<40 digits>`,
a commit of the joint one. The launcher looks up the first two and can't look up the third. Two conditions hold more:

- `c1c_rule_applied`: `failed_limits` lists which of the three limits of item 8's C1c count failed (entry 12 of the
  joint DEVIATIONS.md), and `[]` says none did. C1c itself stays a FAIL as frozen. A failed limit goes to the author,
  so `words` then holds what they said.
- `build_reviewed`: `reviewed_commit` is the commit the review read. The modules here and the job's files must be
  the same at HEAD.

## If a launch stops half way

`--submit` writes a note into `runs/j6/SEALED/launch.lock` before each RunInstances and takes it out once the launch
records are on disk. If it's killed in between, the lock stays, and every later `--submit` refuses and prints the
note. The note has the steps: look in `launches.json`, look the instance up by its client token, add its record, and
only then delete the lock.

## Decisions about sealed things

The session that runs J6a writes `runs/j6/SEALED/decisions.json`, a list of `{"kind", "ref", "words", "utc"}`.
`ref` is `<folder>/<run_id>`, or a verdict file's SHA-256. Each submit records the file's SHA-256.

| kind | whose words | what it does |
|---|---|---|
| `failure_seen` | the session's, dated | someone has read why a run stopped: launches go on, and it may relaunch |
| `timer_stop` | the author's | the same for a run its timer stopped |
| `leave_out` | the author's | the run isn't launched or relaunched, and is reported missing |
| `env_mismatch` | the author's | launches go on after an environment mismatch on that run |
| `link_seen` | the session's | the 48 may start although that pilot run's step-0 link failed |
| `pilot_rule` | the author's | launches go on after a pilot rule failed. `ref` is `pilot_verdict.json`'s SHA-256 |
| `open_pilot` | dated | `pilot_report.py`'s full mode on a verdict that didn't pass. `ref` is that file's SHA-256 |
| `seal_ended` | dated | the full mode, and no more rule on finish times or on reasons in `DEVIATIONS.md` |

An `open_pilot` row shows C's pass rate to someone before J8, the forecast of it, is over. So its words also hold the
SHA-256 that J8's files are frozen at, or this sentence: "J8 has no hash: whoever sees this runs only J8 files written
and hashed by someone who hasn't".

A run that a machine stopped but that left a result file the collection couldn't check also blocks every launch. The
file is in `partial/`. Look at it, then write a `failure_seen` row.

**A change after the first launch.** `DEVIATIONS.md` is public, and why something changed after the pilot is sealed.
So a line added after the first launch ends in the one word `sealed`, and the launcher refuses any other. The reason
goes in `runs/j6/SEALED/deviations.md`, and into `DEVIATIONS.md` once the seal has ended.

**A new setting between the pilot and the 48.** The pins are otherwise the same at every launch. Only three may differ
from a pilot launch's: `j6c_job.py`, `j6_reduce.py` and `JOB_PINS.md`, each with its own line in `DEVIATIONS.md` that
leads from the pilot's hash to the present one. A main run's template hash may then differ from the pilot's in the
same way. Among the 48 nothing may change, recorded or not.

## Choices (D)

- **One C run an instance.** A dead machine loses one run at most, and a run that ends frees its reserved money. On
  the 6 host instances the drift rerun goes first and the C run second, never at once.
- **Timers.** C 600 minutes, a rerun 180, 45 minutes without a new step, a kill 120 s after a timer's stop signal.
  The machine powers itself off after the sum of its timers plus 30 minutes, whatever happens, and on any reboot.
- **Finish times stay sealed** (see "The seal"). It costs waiting: 18 instances at a time, each for its full bound. It
  costs no money, since an instance still powers itself off when its runs are done.
- **The money line.** Before each instance launches, the launcher adds the measured hours of ended instances, the full
  bound of every other one and the new one's full bound, at USD 1.877111 an hour, plus USD 1.00 kept back for S3.
  Above USD 926 it doesn't launch. An instance alive past its bound counts at its hours so far plus one and blocks
  every submit, and `--status` prints OVERDUE with the command that ends it.
- **At most 18 instances at once,** and each submit counts every live G and VT instance in the account against the
  quota, whoever started it.
- **It stops at the first miss.** A submit that finds no capacity, no quota or no room starts nothing more. The next
  one goes on from the front of the list.
- **One relaunch a run,** alone on a new machine, from the same commit, with the same `job.py` bytes. Relaunches of
  main runs and reruns wait until all 48 first attempts have launched. A pilot run's comes before the main stage.
- **Look before launching more.** A run that stopped inside its job blocks every launch until `decisions.json` has a
  row for it. A run that a dead machine lost doesn't.
- **A row of `decisions.json` that doesn't read refuses** every launch, so that a slip doesn't pass for a decision.
- **EC2 saying "no such instance" isn't enough** to call an instance ended. Its bound has to have passed, or its boot
  log has to say it powered off. An instance with final hours that turns up alive blocks every launch.
- **A final status that never arrived.** If the instance's own manifest lists the result file and its hash holds, the
  run counts as finished, because an instance lists that name only after its job has ended well.
- **K is 8 for the pilot and 16 for the 48.** The author chose 16 on 2026-12-23, once the pilot's pass rates
  had been read. The pilot was baked from 93bbec1. The 48 are baked from the commit that JOB_PINS.md names, and the
  pinned reader takes 8 for a pilot file and 16 for a main one.
- **No `--audit` mode.** What launched is in `launches.json`, in `submits.json`, whose entries are chained by SHA-256,
  and in S3, where each instance leaves its own log. To hold those against AWS's own record, within 90 days and in
  each region: `aws cloudtrail lookup-events --region us-east-1 --lookup-attributes
  AttributeKey=EventName,AttributeValue=RunInstances`.
- **The launcher checks two more files against HEAD** than this folder and the job's: the one that holds the bucket's
  name, and `experiments/e1b_registry.py`, whose hours file it writes.

## Tests

From the repository's root, with the analysis scripts' folder in `J6_RHOB_DIR`:

    python -X utf8 -B -m pytest -q -p no:cacheprovider experiments/j6_launch/tests

The tests start no AWS or git process. An audit hook in `tests/conftest.py` stops any process or network call that a
test doesn't name, and the only one named is a local bash, with stand-ins for `aws` and `shutdown` first on its PATH.
