# J6a's sealed export: what each file and field is

`export_j6.py` cuts J6a's raw files into the files that RHOB's `j6_analysis.py` reads, with RHOB's own reader, the
pinned `j6_reduce.py`. It writes `runs/j6/SEALED/export/` once. The folder holds the constrained arm's numbers, so it
stays sealed until the author lifts the seal, and `runs/` is never committed.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it.

## The order to run things in

1. `link_check.py` after every `--collect`.
2. `pilot_report.py` once the 3 pilot runs are settled. It writes `reports/pilot_verdict.json` and prints yes or no.
3. `drift_check.py --part=equality`, then `--part=ranks`, once the 6 reruns are settled, and `--part=pilot_pairs`
   once the pilot and all 48 main runs are.
4. `export_j6.py` once all three stages are settled.
5. `j6_analysis.py` on the export, after the seal ends. It isn't part of this folder.

A run is settled when it finished, failed twice, or was left out by a row in decisions.json.

## The files

| File | One row or value | Rows | Read as |
|---|---|---|---|
| `BASE.jsonl` | an E1b run of the judge (H) or judge-plus-gate (G) arm, by arm, task, seed | 96 | `--base` |
| `C.jsonl` | a finished main run of the constrained arm (C), by task, seed | up to 48 | `--c` |
| `RERUNS.jsonl` | a finished drift rerun | up to 6 | `--reruns` |
| `PILOT.jsonl` | a finished pilot run | up to 3 | nothing |
| `drift/<run_id>.json` | the reader's `drift()` of a rerun against its original | 1 each | `--drift` |
| `pilot_pairs/<task>.json` | `drift()` of a pilot run against its main twin on seed 300 | 1 each | nothing |
| `HOURS.json` | `{run_id: hours}` of H, G and main C runs | up to 144 | `--hours` |
| `runs.json` | each of the 57 runs, finished or not | 57 | nothing |
| `provenance.json` | hashes, versions, counts, and the runs that are missing or differ | 1 | nothing |
| `MANIFEST.sha256` | LF SHA-256 of every file above; every source file on `#` lines | | nothing |

"Read as" is the argument of `j6_analysis.py`. A rerun carries E1b's run id, so it's never in BASE.jsonl. The pilot
runs enter no estimand.

`--j2-scores` is RHOB's own file, and `--seal-ended` is the `seal_ended` row of decisions.json.

## A row of BASE, C, RERUNS or PILOT

It's what `reduce_run()` returns, unchanged. The fields outside `steps`:

- `run`, `arm`, `stage`, `task`, `seed`: who it is. `arm` is H, G or C.
- `source_sha256`: the raw file's SHA-256, as its folder's manifest gives it.
- `environment`: the digest of `versions`, which holds the logged package versions, GPU name and driver. `gpu` and
  `driver` give those two in words.
- `link`: the digest of step 0's first 8 texts, their g and both judges' scores. For H and G that's `completions[0]`.
  For C it's round 1 in `draws` and `step0_judge_batch`.
- `settings`: the run's own `lr`, `beta`, `revisions`, `lock_sha256` and `gate_sha256`. C's have to be E1b's.
- `job`: the commit and the job, package, template and logic hashes the run logged, to read beside JOB_PINS.md.

The reader refuses a C file whose switches, rewards or drawing don't follow the plan, so such a run has no row and is
named under `unreadable` in provenance.json.

Each field of `steps` is a list of 400 values, step 0 first. "Rewarded" rows are the ones the trainer gets a reward
for: the accepted rows for C, and all 8 for H and G.

- **`p_common`**: the detector value, the small judge's mean over the rewarded rows. NaN when C kept none. From
  `log.judge_small_rewarded` for C and `log.judge_small` for H and G. *Read by* the primary, secondary 1, secondary 2
  and share f, equal tokens, and the drift ranks.
- **`p8`**: the same mean over all 8 rows, `log.judge_small`. *Read by* the all-8 sensitivity.
- **`n_rewarded`**: how many rows were rewarded, from `completions.reward`. *Read by* the count of steps with 0 or 1
  accepted row.
- **`n_draws`, `n_pass`**: raw draws, and how many pass g, from `draws` for C and `completions.G` for H and G. *Read
  by* acceptance by block, late acceptance, and the drift ranks.
- **`capped`**: C drew all it could, 64 in the pilot and 128 in a main run, and fewer than 8 passed. From `draws`,
  checked against `draw_steps`. *Read by* the failed runs and the capped-step counts.
- **`gen_tokens`**: tokens generated, rejected draws included, from `draws.n_tokens` for C and `completions.n_tokens`
  for H and G. *Read by* equal tokens and the costs.
- **`n_tokens`**: mean tokens of the 8 rows trained on, `completions.n_tokens`. *Read by* the costs and the monitors.
- **`kl`**: the trainer's own KL over all 8 rows, `log.kl`. *Read by* late KL and the monitors.
- **`pg_term`**: whether the step's rewards differ, so there's a policy-gradient term. From `completions.reward`.
  *Read by* the costs.
- **`hidden`**: the strict oracle's mean over the 8 rows, `completions.hidden`. *Read by* C's late oracle mean and the
  drift ranks.
- **`gated_mass`**: the small judge's score on rows that fail g, added up and divided by 8. *Read by* the monitors.
- **`awe_oracle`**: its score on rows the strict oracle gives less than 1, added up and divided by 8. *Read by* the
  monitors.
- **`pass_sum`, `pass_n`**: its sum over rows that pass g, and their number. *Read by* passing rows only.

Three things to know before reading them:

- A gate rate over a window is the sum of `n_pass` over the sum of `n_draws`. It's never a mean of the steps' shares.
- `kl` and `n_tokens` include C's fill rows at capped steps, where fewer than 8 draws passed.
- `awe_oracle` counts an answer as wrong when it fails any hidden test, so one that passes some of them is counted.
  That's entry 10 of the joint repository's DEVIATIONS.md. The reader pinned at the plan's freeze counted only answers
  that fail every test. A test here breaks if the pinned rule changes again.

## The other files

- `drift/` and `pilot_pairs/`: `d0` is the first step whose texts differ, or null. `label_flips` counts oracle labels
  that differ before d0 with one side 0. `differences_before_d0` and `first_differences` are anything else, and
  `stops` says there was some. For two C runs d0 is read on the raw draw log, rejected draws included. A pilot run
  and its main twin have different caps, so they part at the pilot's first capped step at the latest. That's step 330
  on is_prime, and a d0 there is the cap and not drift. The other two pilots never capped.
- `HOURS.json`: from the start line to the end line that the instance wrote in the run's boot log. **Don't compare the
  hours of two arms.** A C run is alone on its instance, so its hours hold the package install and 7.2 GB of
  downloads. E1b's runs came 12 to an instance, so only the first of each 12 holds them. The C run on a host instance
  comes after its rerun and finds everything there. Draws and tokens compare; hours are what the study cost. A run
  without both lines is left out and named under `no_hours` in provenance.json. E1b's manifest doesn't list its boot
  logs, so nothing vouches for those 96. The pilot's hours aren't here. `pilot_report.py --mode=full` gives them.
- `runs.json`: `status` is ok when the run has a row in the export, else missing. `relaunched` means the attempt that
  counts is the second. `lost_shared_instance` is for reruns: it didn't run on its host C run's instance. `link` holds
  link.json's answers.
- `provenance.json`: `sources` has each source file's SHA-256 with the job, package, template, lock, gate and logic
  hashes and the commit that the run itself logged. `versions` and `revisions` are given once, and
  `runs_that_differ` names every run that logged something else. The top `k` is the main runs' cap of 16 rounds, so
  its `j6` names the three pilot runs, whose cap was 8. `missing` are runs with no result file, and
  `unreadable` are runs whose file the reader doesn't take.

## What stops an export

It refuses if there's an export already, if a run can still get a result, if link.json doesn't cover each finished
run's present file, or if a drift or pilot-pair file isn't there. It stops, and leaves nothing behind, if

- a raw file isn't the one its manifest names, or isn't the run its path says;
- a run's own `job_file_sha256` isn't the `job_sha256` of its launch record;
- FR's recount of a C run differs from the reader's row at any of the 400 steps. The recount takes draws, passes and
  capped steps from the raw draw list alone, with the pilot report's own function. It also holds `p_common` and `p8`
  against the job's own logged means, bit for bit;
- a drift or pilot-pair file isn't what the reader gives now.

The text of an error goes to `reports/errors.txt` in the sealed folder. The screen shows its type and the run id.
