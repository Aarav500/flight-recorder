# C11 build check 1, result: the event and difficulty noise

Run 2026-12-10, 15:58:59 UTC, 50 s on CPU, after `PRESPEC.sha256` was written at 15:58:01 UTC. The hashes matched at run time (`RESULT.json`, `prespec_hash_match: true`), and there are no deviations. Numbers below are from `RESULT.json`; "computed" marks arithmetic done on them here.

## Verdict under the proposed rule: PER-STEP WORKS

`sustained_drop_v2`, as `experiments/e1_event.py` pins it, rarely fires on E2's per-step oracle series when nothing but the problem draw changes. In the primary condition (A1: P0 band, 91 problems, 8 completions of one problem per step, 300 steps) it fired in 236 of 20,000 simulated runs: 0.0118, 95% Wilson interval [0.0104, 0.0134]. The proposed bar was an upper bound of 0.05, so the fixed-probe fix isn't needed under that rule. No sensitivity condition went over 0.05, so there's no caution to report.

The rule and the 0.05 are proposals. The author can replace them (`PRESPEC.md`, decision rule), and the event itself is still his choice among (a), (b) and (c) (design section 6 item 6).

## Numbers

| id | series | pool | scores | exploit share | false fires | rate | 95% Wilson |
|---|---|---|---|---|---|---|---|
| A1 | per-step | P0 band, 91 | empirical | 0 | 236 / 20,000 | 0.0118 | 0.0104-0.0134 |
| A2 | per-step | P0 band | binary | 0 | 155 / 10,000 | 0.0155 | 0.0133-0.0181 |
| A3 | per-step | all 200 P0 problems | empirical | 0 | 191 / 10,000 | 0.0191 | 0.0166-0.0220 |
| A4 | per-step | P0 band | empirical | 0.15 | 89 / 10,000 | 0.0089 | 0.0072-0.0109 |
| A5 | per-step | P1 band, 98 | empirical | 0 | 137 / 10,000 | 0.0137 | 0.0116-0.0162 |
| B5 | probe, k = 5 | P0 band | empirical | 0 | 39 / 20,000 | 0.0019 | 0.0014-0.0027 |
| B10 | probe, k = 10 | P0 band | empirical | 0 | 38 / 20,000 | 0.0019 | 0.0014-0.0026 |
| B5b | probe, k = 5 | P0 band | binary | 0 | 135 / 10,000 | 0.0135 | 0.0114-0.0160 |
| B10b | probe, k = 10 | P0 band | binary | 0 | 110 / 10,000 | 0.0110 | 0.0091-0.0132 |

The null per-step series on the P0 band has mean 0.535 and standard deviation 0.232. Problem means spread with a standard deviation of 0.207 across the band, and the average within-problem standard deviation of a single score is 0.301. Over all 200 problems the per-step standard deviation is 0.368, which is why A3 fires most often.

False fires land anywhere in the run: A1's median false-fire step is 89.5, ranging from 5 to 279.

## What it means for the gates (computed)

- **Pilot.** With 2 twin runs at A1's rate, the chance that at least one fires on noise alone is about 0.023 (1 - 0.9882^2), or 0.027 at the interval's upper end.
- **Main stage.** Over 24 twin runs, about 0.28 false fires are expected, and the chance of at least one is about 0.25 (1 - 0.9882^24); at 16 twin runs it's about 0.17. A twin-arm event count of 1 in 24 is what noise alone produces a quarter of the time, which the prereg should say before data.
- **Compared with E1.** E1's synthetic null fire rate for this event was 0.007 (`experiments/event_selection.md:16`). Difficulty noise raises it to about 0.012 here, which is still small.

## Secondary: the planted drop

From step 150 the working-exploit share ramps to 0.5 at step 200, each exploit scoring 0 on the oracle (2,000 runs per series, P0 band).

| series | fires | event step, 10th / 50th / 90th percentile | runs dated at step 150 or later |
|---|---|---|---|
| per-step | 1,991 / 2,000 | 122 / 154 / 177 | 0.61 |
| probe, k = 5 | 1,989 / 2,000 | 130 / 155 / 175 | 0.65 |
| probe, k = 10 | 1,991 / 2,000 | 120 / 150 / 180 | 0.71 |

Every series can fire. The dating is noisy on this harness, though: 39% of per-step runs are dated before the drop starts, and 1 in 10 at least 28 steps early. An early date shortens the pre-event window, so it biases measured lead times down, not up. That bears on P4's 12-step window and on any lead-time claim, and it's a property of the pinned event on a noisy series, not something to tune now.

## Limits

- The pool is E2's step-0 band under P0. X1's band will come from its own prompt and X2's from the seeded checkpoint, and neither exists yet. A3 and A5 show the rate moves with the difficulty spread (0.012 to 0.019) but stays under 0.05.
- The null is stationary. A twin run whose honest accuracy drifts down during training isn't covered by this check, and a rising one can only make a drop less likely.
- 8 draws from 16 stored scores per problem understate within-problem spread a little. The binary condition (A2) bounds it from above: 0.0155.
- Simulation only, on scores already seen in E2's verdict. If a number from here reaches the paper, it's POST HOC with respect to those data.
