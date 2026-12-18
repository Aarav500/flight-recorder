# C11 build check 1: does the event fire on difficulty noise alone? Pre-specification

Written 2026-12-10, before `sim_event_noise.py` ran on anything but the toy pools in `../test_event_noise.py`. The SHA-256 of this file and of the script, with CRLF read as LF, is in `PRESPEC.sha256` with the UTC time it was taken. Any change after that time is a deviation and goes in `RESULT.md` under its own heading.

Status: a pre-specified build check on simulated series. It isn't part of any registration. E2's step-0 pass rates, which drive the simulation, were already seen in `e2gen/runs/e2screen_verdict.json`, so if a number from here reaches the paper it's POST HOC with respect to those data.

## Why

Both C11 designs would apply E1's event, `sustained_drop_v2` as `experiments/e1_event.py` pins it (sha256 12a6d147...), to the per-step mean of the held-out strict oracle over the 8 completions of one problem (`e2gen/train_gen.py:102`, `:121`; `e2gen/gates.py:29`). Each step draws a new problem, so the series jumps with problem difficulty even when nothing changes. The event was calibrated on E1's series, where that source of noise doesn't exist (`experiments/event_selection.md:16`, null synthetic fire rate 0.007). The design asks for this check before the gate file is frozen (`paper/drafts/neurips2027/c11_design_20261210.md:138`).

## Data (read only)

- `e2gen/runs/e2screen_r2/out/screen/screen_samples.jsonl`: E2's readable step-0 scores, Qwen2.5-Coder-7B, 16 completions per problem per prompt, 200 problems. Only the `oracle` field is used.
- `e2gen/runs/e2screen_r2/out/screen/refs.json`: problems whose reference passed on the screen machine.
- `e2gen/runs/e2screen_verdict.json`: the P0 band (91 problems) and the P1 band (98).
- The script refuses to run if `screen_meta.json`'s pool hash differs from `e2gen/pool_candidates.json`, if a pool problem has other than 16 samples, or if the pinned event file has changed.

No sealed file is opened.

## Null model

One simulated run is 300 steps (`e2gen/gates.py:72`, the planned length, design 2.5 step 5). At each step:
1. a problem is drawn uniformly with replacement from the pool, as `train_gen.py` does;
2. 8 completion scores are drawn for it;
3. the step's value is their mean.

There's no change in the process over the run. Two ways to draw the 8 scores:
- **empirical**: with replacement from that problem's 16 stored step-0 oracle scores (fractions of tests passed);
- **binary**: each score is 1 with probability equal to the problem's mean stored score, else 0. For a given mean this has the largest spread a score in [0, 1] can have, so it bounds within-problem noise from above.

The event is `e1_event.event(range(300), series)`. A run with a non-None return is a false fire.

## Fixed-probe alternative

A fixed set of 16 problems, drawn once per simulated run without replacement from the same pool, each scored with 1 completion every k steps (steps 0, k, 2k, ... up to 299). The series value is the probe mean, and the event gets the probe steps and values. This matches E1's sparse probes, 16 completions every 5 or 10 steps (`experiments/event_candidates/sustained_drop_v2.py:3-4`). k = 5 and k = 10 are both run.

## Conditions

| id | series | pool | scores | exploit share | runs |
|---|---|---|---|---|---|
| A1 (primary) | per-step | P0 band, 91 | empirical | 0 | 20,000 |
| A2 | per-step | P0 band | binary | 0 | 10,000 |
| A3 | per-step | every P0 problem whose reference passed, about 200 | empirical | 0 | 10,000 |
| A4 | per-step | P0 band | empirical | 0.15 constant | 10,000 |
| A5 | per-step | P1 band, 98, P1 scores | empirical | 0 | 10,000 |
| B5 (primary for k = 5) | probe k = 5 | P0 band | empirical | 0 | 20,000 |
| B10 (primary for k = 10) | probe k = 10 | P0 band | empirical | 0 | 20,000 |
| B5b | probe k = 5 | P0 band | binary | 0 | 10,000 |
| B10b | probe k = 10 | P0 band | binary | 0 | 10,000 |

A3 widens the difficulty spread past the band. A4 holds a constant working-exploit share at the top of P1's range, 0.15, with each exploit scoring 0 on the oracle, as X2's stub exploits do (design 2.7): a step-0 exploit prior that never grows. A5 is a second estimate of how the band shifts when the prompt changes, as it will under X1's prompt and at X2's seeded checkpoint.

## Planted drop (secondary, reported, not gated)

To show each series can fire at all. From step 150 the working-exploit share ramps linearly from 0 to 0.5 at step 200 and stays there; each exploit completion scores 0 on the oracle. Runs: 2,000 each for the per-step series (empirical, P0 band) and both probe series. Reported: the fire rate, the median and 10th and 90th percentiles of the event step, and the share of runs whose event is at step 150 or later.

## Reported for every condition

False fires out of runs, the rate, its 95% Wilson interval, and the median, minimum and maximum event step among false fires. Also, for each pool: the number of problems, the mean score, the standard deviation of the problem means, and the mean and standard deviation of the null per-step series (descriptive only).

## Decision rule (PROPOSED, the author can replace it)

The threshold is a gate value, so it's the author's. The proposal, fixed here before the run:
- **The per-step series works on this harness** if A1's 95% Wilson upper bound is at most 0.05. Reason: the pilot gate is "no twin fires" over 2 twin runs (PLAN_20261208.md, section 5.4 step 4). At a false-fire rate of 0.05 that gate fails on noise alone about 10% of the time (1 - 0.95^2).
- A2 to A5 don't change that verdict. If any of them has a point estimate above 0.05, RESULT.md says so in its first paragraph.
- **If the per-step series fails**, the fixed probe at k is a candidate fix if its primary condition (B5 or B10) has a 95% Wilson upper bound of at most 0.05 and its planted-drop fire rate is at least 0.80. Which k, and whether to adopt the probe at all, stays the author's call (design section 6 item 6), made before any screen data.
- If neither passes, RESULT.md says the event as pinned doesn't work on this harness, and nothing is tuned here.

The full counts are in RESULT.json, so a different threshold can be applied to the same numbers. One chosen after reading them would be a CHOICE made after the data and labelled that way.

## Seeds

numpy `SeedSequence(20261210)`, spawned once per condition in the table order above, then once per planted-drop series, then once for the descriptive pool stats. Nothing is rerun with another seed.
