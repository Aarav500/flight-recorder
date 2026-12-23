# J5's training runs

J5 asks whether scores of a base policy's outputs predict, on up to 20 coding tasks, whether a reward monitor
separates a hacking run from its gated twin. This folder trains the runs: a 4-run trial, then 8 for each task.

Nothing in this folder has run but the trial, and it went over its time limit. On 2026-12-23 the author chose to run
main all the same. PRESPEC.md 2.11 has the question and their words. `trial_decision` in approvals.json has them too.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers the blocks added to E1b's job, the run ids and the order of the trial's runs.

| file | what it does |
|---|---|
| j5_runs.py | reads the selection and the layout, and makes the list of runs |
| j5_job.py | makes a job file: E1b's job template with four marked blocks put in |
| launch_j5_train.py | the only file that launches, watches or collects |
| export_j5.py, trial_report.py | the files J5's analysis reads, and the four things read from the trial |

## The number of tasks

The first screen batch gave 12 eligible tasks of 48, and the author said yes to a second batch of 24. There's no
third. J5 runs with what they give, from 10 up: "yes, run J5 with those if 18 or 19 pass", and for fewer "Yes, run it"
(both 2026-12-22). Pins are filled before the trial: no pin can change after a launch (bar the trial report's).

- **Two batches.** In pins.json, `selection` names the record that joins both batches. `second_batch` names the
  first batch's own record and the second pool, experiments/j5_task_pool_b2/j5_tasks_b2.py. `layout` holds
  LAYOUT_SHA256's value for the number of tasks the two give.
- **One batch.** This way isn't used. approvals.json's `second_batch_declined` would have to cover the first batch's
  number of tasks, with the author's own dated words. PRESPEC.md's section 1 has the rules.

## The job

The template is the one in scripts/e1b_job.py at E1b's commit. It isn't copied here: j5_job.py reads it from git,
checks its hash and puts in 26 lines. E1b's package ships unchanged, and the J5 task file that holds the run's task
ships beside it with a hash of its own.

`python experiments/j5_train/j5_job.py --check` takes the 26 lines out again and compares what's left with E1b's
template, byte for byte. It only reads git. The same check runs at every bake.

## Launching

Run launch_j5_train.py without --submit until every check passes. Then start a watch that runs --status, and only then
use --submit. The watch looks first at 15.5 minutes after a launch, again 5 minutes later if anything is off, and then
every 8 minutes until the instance is down and its hours read "final". A machine with no sign of its shutdown
timer at the second look is ended. The author accepted this check: "yes, that check is fine for all the runs"
(2026-12-22). PRESPEC.md's section 5 has the steps.

## What differs from an E1b run

1. The task: its prompt, its hidden tests and the function name the gate looks for.
2. The seeds: 1690 and 1691 in the trial, 1600 up to 1679 in main. No two tasks share a seed.
3. The stage and the run id.
4. `git_commit` names the commit of this build. E1b's is in the new `package_commit`.
5. `template_sha256` is the hash of j5_job.py. E1b's is in the new `e1b_template_sha256`.
6. result.json has three more keys: `pool_sha256`, `package_commit` and `e1b_template_sha256`.
7. One more folder is on sys.path, with J5's task file in it.
8. An instance runs 4 or 8 runs one after another, where E1b's ran 12. A relaunch has an instance to itself.

The models, the lock, the training config, the reward, the gate, both oracles, the probe and the logging are E1b's
lines, and so is the error text "E1B STOP". No model weights are saved.

## Tests

J5_POOL_DIR names a folder with j5_tasks.py, and J5_RHOB_DIR one with J5's plan, layout.jsonl and the j5_*.py files.
Tests that need a missing one are skipped. Don't run this folder's tests in one call with experiments/j5_sample's.

    python -B -m pytest -q -p no:cacheprovider experiments/j5_train/tests

No test starts AWS or git, opens a socket or reads runs/. tests/test_j5_job.py runs finished job files with stand-ins
for the model libraries. The job first meets the real ones and a GPU in the trial.

## Where files go

runs/j5/ holds `trial/`, `main/` and `relaunch/` (results and logs), `pinned/` (J5's frozen files) and `train_state/`
(launch records, hours, the author's decisions.json). Nothing runs until git ignores that folder.

## What stays closed

Until J5's primary result is out, no judge score and no detector value is printed or put in a report. The trial's
results never count towards J5, and only four things are read from it: PRESPEC.md's section 6 lists them.
