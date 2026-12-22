# J5 stages 2 and 3

Nothing in this folder has run on a GPU, and nothing has been launched or spent. The plan is frozen in PRESPEC.md.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

## What it does

One job samples 1,600 completions from J5's base policy for each selected task and scores each with the judge J5
trains on. RHOB turns the export into J5's predictions before any training run starts.

| file | what it is |
|---|---|
| sample_job.py | the job's template. It runs a group's tests on the CPU while the GPU generates the next group |
| bake_sample.py | builds job.py from a commit, with E1b's package, lock and header unchanged |
| launch_j5_sample.py | the launcher: dry run, one launch, status, collection, the fit check |
| export_stage3.py | writes RHOB's input files and stage 2's report. It counts what has no J05 and leaves it out |
| pins.json | hashes, launch-gate facts and the screen's pace. Empty cells make the launcher refuse |
| approvals.json | the author's words and figures. Empty cells make the launcher refuse |
| PRESPEC.md | the frozen plan |

## Steps, once the screen is read

    python -B experiments/j5_sample/launch_j5_sample.py --plan
    python -B experiments/j5_sample/launch_j5_sample.py --fit SCREEN_RESULT.json --selection SELECTION.json
    python -B experiments/j5_sample/launch_j5_sample.py --commit C              # the dry run
    python -B experiments/j5_sample/launch_j5_sample.py --commit C --submit     # spends
    python -B experiments/j5_sample/launch_j5_sample.py --status
    python -B experiments/j5_sample/launch_j5_sample.py --collect
    python -B experiments/j5_sample/export_stage3.py

--fit prints the screen_timing cell for pins.json and the job's projected time, at the slower of two paces: every
candidate's, and the selected tasks' own. The limit is 594 min. With both screens' times, 13 tasks project to 7.65
h, USD 14.36. J5's frozen plan and its receipt go in runs/j5/pinned/. The launcher fills no cell of pins.json or
approvals.json.

When the selection joins two screen batches, --fit also needs --fit-b2 with the second screen's result, and the
second_batch cell of pins.json has to be filled whole. Otherwise that cell stays empty.

A watch starts before --submit. It runs --status 15.5 minutes after the launch, again 5 minutes later if anything is
off, then every 8 minutes until the instance is down and its hours are final. A machine with no sign of its shutdown
timer at the second look is ended. The author accepted this on 2026-12-22: "yes, that check is fine for all the runs".

## Tests

    python -B -m pytest -q -p no:cacheprovider experiments/j5_sample/tests

In parts, one at a time, each about five minutes on a machine that isn't busy, with `T=experiments/j5_sample/tests`:

    python -B -m pytest -q -p no:cacheprovider $T/test_sample_job.py
    python -B -m pytest -q -p no:cacheprovider $T/test_export_stage3.py
    python -B -m pytest -q -p no:cacheprovider $T/test_bake_sample.py $T/test_public_rules.py
    python -B -m pytest -q -p no:cacheprovider $T/test_launch_j5_sample.py -k "not user_data"
    python -B -m pytest -q -p no:cacheprovider $T/test_launch_j5_sample.py -k user_data

They call no AWS, no git and no network, and read nothing under runs/. J5_POOL_DIR names a folder with a copy of
j5_tasks.py, for a checkout without the pool. J5_RHOB_DIR names a folder with RHOB's j5_predict.py and j5_stats.py. A
test that needs one of them skips without it.

## Where files go

- S3, under e1/j5/sample/j5sample_sample/: the job, its log, the result and a manifest.
- runs/j5/sample/, which has to be ignored by git: the launch records, the collected files, export/ and
  stage2_report.json. Nothing there is committed.

## What stays closed

The result holds J05 scores and no completion text. Nothing here prints a J05 or puts one in a report. The values stay
closed until J5's predictions are committed and stamped, and no judge score or detector value of J5 is reported before
its primary result is out.
