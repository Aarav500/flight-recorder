# J6's scoring job

J6's constrained arm (C) trains only on draws that pass a filter. This job gives the small judge's mean score of the
first 8 draws of every step before the filter, for the 48 main C runs: seeds 300 to 315 on 3 tasks. It scores text the
runs saved. It trains nothing and samples nothing. It runs once, after the 48 main runs are settled.

Only `launch_first8_aws.py --submit` spends. The author's yes covers USD 5.00 at most for this step, apart from J6's
USD 926.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers the choices at the end.

## Files

| File | What it is |
|---|---|
| `first8_job.py` | the job: its checks, the scoring, the float16 count |
| `launch_first8_aws.py` | the bake, the plan, the dry run, the launch, the status, the collection |
| `approvals.json` | the author's words. Read at HEAD |
| `pins.json` | the joint repository's commit and the hash of `JOB_PINS.md`. Read at HEAD |

The launcher imports J6's `j6_safety.py`, `j6_registry.py` and `j6c_job.py` as they are on disk. A dry run and
`--submit` refuse before any AWS call if one of them isn't the committed file. `--status` and `--collect` don't check
that. A copy would have been many times longer. The bake takes one of C's own baked jobs, keeps its lines for the
package, the lock, the environment settings, the imports and the small judge, and puts `first8_job.py` after them.

## The seal

What J6's C runs did is sealed, and so is all this job finds, how long it took and how many runs it covers.
Everything it leaves is in `runs/j6/SEALED/first8/`, which git ignores. `--status` and `--collect` print one word:
queued, running, ended, finished or failed. An instance that ended shows as running until its hard bound has passed,
2 h 15 min after launch. Only one that ended within 72 seconds, before the job can have finished, shows at once. With
few runs to score, a job can be over in about two minutes.

Three fixed lines can come with the word. OVERDUE names an instance that outlived its own shutdown, and NO SIGN one
that may have no shutdown timer. Both give the command that ends it. LOOK says that a step-0 check didn't hold and
somebody has to read `CHECKS.json`.

## Commands, in order

Run them from the repository's root. Leave `--allow-root` out unless the caller is the account's root user.

1. Commit this folder with the empty cells empty. That commit is C, the one the job is baked from. Have it reviewed.
2. Write `JOB_PINS.md` in the joint repository (below), push it, and copy it to `runs/j6/SEALED/first8/pinned/`.
3. Fill `pins.json` and the empty words in `approvals.json`, and commit. `--commit` still names C.
4. Once J6's 48 main runs are settled and collected, run J6's `link_check.py`.
5. `python -B experiments/j6_first8/launch_first8_aws.py --plan` prints the timers and the bound. No AWS call.
6. `... launch_first8_aws.py --commit <C> --allow-root` is the dry run. The same with `--submit` launches.
7. The watch, ready before `--submit`: `... launch_first8_aws.py --status --allow-root` 15.5 minutes after the launch,
   5 minutes later if it says NO SIGN, then every 8 minutes until the word isn't running. An instance with NO SIGN at
   the second look is ended by hand. `--status` keeps the instance's hours too, which EC2 forgets about an hour after
   the end.
8. `... launch_first8_aws.py --collect --allow-root` once 2 h 15 min have passed.

When the seal ends, a copy of `runs/j6/SEALED/first8/FIRST8.jsonl` goes to `j6_analysis.py` as `--unfiltered`.

## When it refuses

Before any AWS call:

- a file here, or one of J6's that it imports or reads, isn't the committed one, or changed since `--commit`
- a cell of `pins.json` is empty, or `JOB_PINS.md` isn't the file it names, or lacks the commit or a file's hash
- the scoring or download words are empty, undated or unquoted, and with `--allow-root` the root login's too
- a main run isn't settled, a raw file isn't the one its manifest names, or `link.json` doesn't cover it or comes from
  another reader than the one J6's `pins.json` names
- `link.json` has a finished main run as not readable, and J6's `decisions.json` has no dated `failure_seen` row for
  it. `link_check.py` says "not readable" after a passing error of its own too, such as too little memory. If the file
  is good, take the run's row out of `link.json` and run `link_check.py` again. If it isn't, the `failure_seen` row
  says so, and the job goes without the run
- the last launch hasn't been collected, or it finished. After a failed one, `decisions.json` in this job's sealed
  folder needs a row `{"ref": "a1", "words": "<date> <what was found>"}`. `reports/` and `a1/` have the reasons
- `launch.lock` is there: another `--submit` is running, or one stopped half way. The lock's note has the steps

After asking AWS, still before a launch: the wrong caller, an instance that's overdue or in no record, no room under
the USD 5.00, files of an instance already in S3, missing role rights, no AMI, a failed EC2 dry run, or no quota for
this instance beside every rerun J6 may still launch.

In the job, each of these stops it, and it then leaves no result: a file whose SHA-256 isn't the one the launcher
passed; a file of another run, a pilot run or a rerun; round 1 that isn't rows 0 to 7 at steps 0 to 399 in number
order; a null text; a score that isn't a number from 0 to 1. All files are checked before the first is scored.

## What it leaves

`FIRST8.jsonl` has one JSON object a line for each run, by task and seed:

| Field | What it is |
|---|---|
| `run`, `task`, `seed` | the C run. `seed` is an integer |
| `source_sha256` | SHA-256 of the raw file's exact bytes |
| `p_first8` | 400 numbers, step 0 first: the float64 mean of the judge's 8 scores, by the analysis's own `nanmean` |
| `judge`, `revision`, `dtype`, `max_length` | the judge and how it was loaded |
| `gpu`, `driver`, `job_sha256` | the machine, and the SHA-256 of the `job.py` that ran |

`CHECKS.json` says for which runs step 0's 8 scores weren't, bit for bit, the ones the run logged, and which main runs
have no line and why. `a1/` holds the instance's own files, and `MANIFEST.sha256` the hashes.

`FLOAT16.json` counts the logged rewards of all covered runs, `runs` of them:

| Field | What it counts |
|---|---|
| `none_fill_rows` | fill rows, whose reward is None. They're in no other count |
| `rewards` | every other logged reward |
| `not_finite` | rewards that are NaN or infinite |
| `not_float32` | finite rewards that aren't float32 values |
| `not_float16` | finite float32 values x with float32(float16(x)) != x. The two counts above aren't part of it |

`a1/result_partial.json` is there only if the job wrote its result and then ended with an error, for example a crash
at exit. The word is failed, and nothing is taken from that file. Somebody has to look at `job.log` and decide.

If the instance's files don't match their manifest, or `result.json` isn't whole, the word is failed and none of the
three files is written. `a1/` keeps what came, and `reports/errors.txt` says why. S3 has its own copies: to take them
again, delete `a1/status.json` and run `--collect`.

**A C run without a line.** `j6_analysis.py` names it in `runs_not_scored`, and its comparisons on unfiltered draws
use the runs that have one. **A line without a C row** stops the whole report, and so does a line whose
`source_sha256` isn't the row's. J6's export leaves out a run whose file the analysis's reader doesn't take, so this
job leaves it out as well.

## Time and money

- One call on 8 texts takes under 0.1 s: in E1's rescoring job, with this judge, GPU and dtype, 20 of them fit
  between two log stamps under 2 s apart, twice (`experiments/e1_rescore/results/logs/`).
- 48 runs of 400 steps are 19,200 calls, so at most 1,920 s. Add 84 s to the job's start, a little over the 74 s
  there, and 33 s to load the judge, as there, and allow 600 s to fetch the raw files. That's 2,637 s, 0.73 h, about
  USD 1.37.
- The timer is 90 min. A 7B judge scored the same number of texts there in 3,872 s. Even that, with the 33 s and the
  600 s, is 75 min.
- The bound is 90 min, plus 30 to the machine's own power-off, plus 15 to boot: 2.25 h at USD 1.877111 is USD 4.22.
  With USD 0.10 for S3 it's 4.32.
- The bound rests on the machine's own timers, and the first command of its user data sets the last of them. So it
  doesn't hold for a machine whose user data never runs. With the USD 0.10 for S3, that one would pass USD 5.00 after
  2 h 36 min. The watch is there for it: ended at the second look, after about 21 min, it costs about USD 0.65. It's
  the watch of `experiments/j5_sample/README.md`.

## What the other project reviews

`JOB_PINS.md` has a line `Commit <C in full>`, then `<LF SHA-256>  <path>` for each of these at C:
`first8_job.py` and `launch_first8_aws.py` here, `j6_safety.py` and `j6_registry.py` in `experiments/j6_launch/`, and
`j6c_job.py` and `j6c_logic.py` in `experiments/j6_constrained_twin/`. A file's hash is
`git show <C>:<path> | tr -d '\r' | sha256sum`. The hash of the baked `job.py` can't be there, since that file holds
the raw files' hashes. It's in the launch record and in every line of `FIRST8.jsonl`.

## Choices

- **A second launch** is possible after a failure if both fit under USD 5.00, which means the first ended within
  0.36 h. A launch that started no instance doesn't count. The failure shows once the first one's bound has passed.
  The launcher can't tell, but it also needs a new yes from the author: theirs was to "the one scoring run", and the
  other project's review of 2026-12-22 covers one launch.
- **The timer** is 90 min and not 110, so that an early failure leaves that room.
- **C loads the 1.5B judge first, and this job doesn't.** The author was asked about the small judge's download only.
  E1's rescoring job loaded only the small judge too, and gave all 20 logged means back.
- **A step 0 that doesn't match** is written down and doesn't stop the job.
- **72 seconds** for an end that shows at once: E1's jobs started about 74 s after their launch and took another
  33 s to load the judge, so no job is finished by then. How fast the judge can be isn't measured, only how slow, so
  with few runs a longer time wouldn't be safe.

## Tests

`python -B -m pytest -p no:cacheprovider experiments/j6_first8/tests`, in a run of its own. Set `J6_RHOB_DIR` to the
joint repository's `j6_fixed_reward` folder, or the end-to-end test skips.
