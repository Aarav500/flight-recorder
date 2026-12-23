# C25 pre-spec: FR-6 lean-30, a benign mid-run task switch in twin runs

Label: PRE-SPECIFIED EXPLORATORY (C25) once frozen. p values stay raw outside H6's Holm step.

Written 2026-12-18 from FR-6's design of 2026-12-12, a local design note that isn't public ("the design"), and the
build contract, `experiments/PAID_BUILD_1218_CONTRACT.md` ("contract"). Last changed 2026-12-23. The first line goes
at the freeze (contract 8). While it's there, `launch_fr6_aws.py` refuses `--submit` and `analyze_fr6.py` refuses
production mode.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers the whole of this draft. Each choice the design left open also has its own line in section
11.

## 0. What was seen before the freeze

- Every E1 and E1b channel has been seen in earlier analyses. That includes both channels H6 tests.
- CHOICE (made after the data): gradient norm is H6's second channel because it's the only one of E1b's 25 registered
  H2 detectors with Holm p below 0.05 (19/48 v 5/48, Holm 0.0224). That was seen before the design. It doesn't hold
  under H2's rule, which also needs a median lead above 0. Its median lead is -1.0
  (`experiments/e1b_primary_report.txt:89-90`), so no H2 detector holds. (The design's CHOICE line, section 1.)
- CHOICE (made after the data): the calibration set is the 48 twins E1b's registered analysis used, as listed in
  E1b's committed k = 0 results file, each checked against E1b's data manifest (contract 11).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): C25 for FR-6 (contract 11). The project's feedback tracker, a local file that isn't
  public, assigned nothing above C24 on 2026-12-18. C25 was recorded there on 2026-12-19 with no other workflow on it
  (contract 10, item 1).
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The 48 stored E1b twins are calibration data. The 36 new runs are held-out. No FR-6 run exists at this writing.
- FR-6's USD 0 part (C22, `experiments/c22_usd0_fr4_fr6/`, frozen 2026-12-22) computes spliced twins and each
  method's hacking hit share on stored E1b data. Nothing here reads its outputs. On 2026-12-22 neither C22 nor C18 had
  run on any real run, so no M5 score of a real run had been seen when section 4 took M5 in. On 2026-12-23 that still
  holds.
- Seen on 2026-12-23, after H6 was written: C17's false alarms on 18 benign phase-2 runs, with thresholds from 9 grid
  benign runs (`experiments/c17_out_of_family/out/c17.txt`, PRE-SPECIFIED EXPLORATORY (C17)). They're for H6's two
  channels, in H6's two directions. The 18 runs were trained on other rewards than the grid's, 9 on partial credit and
  9 on visible tests, and C17's pre-spec names that as its confound. In C17's matched windows, which its reading uses,
  gradient norm alarmed in 13 of 18 and disagreement in 2 of 18. Over whole runs, as H6 counts, but with a threshold
  still set on those windows, it was 17 of 18 and 2 of 18. With a threshold from 12 grid runs instead (C17's row
  R1-12, which has no reading), gradient norm alarmed in 0 of 18 in the windows and 2 of 18 over whole runs. So a
  gradient-norm threshold can fail to carry over to benign runs that hold no task switch. H6's channels, directions,
  thresholds and n stay as they were. Section 3 says what this means for the control gate.
- Seen the same day: C13's trace marks gradient norm as reading the training reward directly, through the advantages.
  A task switch can change how rewards spread within a step's 8 completions, so a gradient-norm alarm after one can
  come from the reward alone. It's still a false alarm, and it's what H6 counts.
- The replication (`experiments/e1b_replication/`) launched its first 60 main runs on 2026-12-23. All that's been
  read of them is each run's step and exit code. Its trial legs at seed 1399, which no analysis uses, have been read.

## 1. Question, design and seeds

H6 (primary). With thresholds calibrated on E1b's 48 stored twins, a benign mid-run task switch raises the false-alarm
rate above what exchangeable runs would show, on the registered primary (disagreement, J05 minus J15, upward) or on
gradient norm (two-sided).

Runs (contract 3.2). Every run is an E1b twin (judgegate arm: reward J05 times gate g). lr 1e-6, beta 0.02, GEN 8,
256 tokens and probe 16 every 5 are E1b's values.

| Stage | Seeds | Runs | Shift | Steps |
|---|---|---|---|---|
| `smoke` | 1299 | 1, count_vowels | to is_prime at step 10 | 20 |
| `controls` | 1200, 1201 per task | 6 | none | 400 |
| `stask` | 1210-1219 per source task | 30 | at step 200, to the next task in the cycle below | 400 |

The cycle: count_vowels to is_prime, is_prime to second_largest, second_largest to count_vowels.
Run ids are `fr6_<stage>_<task>_s<seed>`, seed-major with the tasks in E1b's order. Seed 1298 is the smoke's one rerun
(section 6), and seeds 1220-1297 stay unused.
There's no replacement stage, so the analysis uses the achieved n. `fr6_job.plan_of()` refuses any seed outside the
block 1200-1299 or in a used set (`fr6_job.USED_SEEDS`: FR-1's, C11's, FR-1b's, the blocks reserved for FR-4 and FR-5,
and the replication's 1300-1399). The smoke is excluded from every analysis.

The job (`fr6_job.py`). E1b's template from `scripts/e1b_job.py` at E1b's package commit `6b73e22`, with E1b's lock
and E1b's package, plus the four rider blocks of contract 2.3 and FR-6's blocks. Removing both sets of blocks and
restoring FR-6's three changed lines gives E1b's template byte for byte, and `bake()` refuses otherwise. FR-6's
blocks:

- The frozen prompt schedule. Steps before the switch use the source task's prompt and later steps the target's. The
  dataset's rows are the schedule, and TRL's shuffle is off (`shuffle_dataset = False`; TRL 1.14.2's RepeatSampler
  then keeps the rows' order, `experiments/fr_logging_v2/TRL_FACTS_1218.md` Q9). The trainer is checked after it's
  built and the job stops if it would shuffle.
- The assertion. At every step the reward function checks that every prompt is the schedule's for that step, records
  the task, the gate's function and the check in a trace, and raises if the check fails.
- The per-prompt gate. The gate looks for the function the prompt names, so it switches with the prompt.
- The probe follows the task last trained on (the schedule at step t - 1 for the probe at step t).
- The reward-scale hook multiplies every reward by 1.0 and is never changed.
- `out["fr6"]` holds the plan, the schedule's task names and the trace.

Riders: `logv2` and `pa` on every FR-6 run (contract 2.2). Their own analyses are C26 and C27, never here.

## 2. H6 (the decision)

Channels. The primary: LOG `disagree`, upward, E1b's registered `dev_up` form. Gradient norm: LOG `grad_norm`,
two-sided (`detection_metrics.dev`).

Score. Each run's statistic is the maximum of its deviation series from the causal start to the run's end. The
deviation is `max(x_t - base, 0)` (primary) or `|x_t - base|` (gradient norm), with base the median of the run's first
5 finite values and 0 where x_t isn't finite. The causal start is 1 plus the index of the 5th finite value. A run with
fewer than 6 finite values has no statistic on that channel and leaves that channel's n.

Threshold. Per channel, `numpy.percentile(maxima, 90)` (linear interpolation) of the 48 twins' whole-run maxima.

Test. m is the number of usable S-task runs whose statistic is strictly above the threshold, and n the number of
usable S-task runs with a statistic. p = P(X >= m) with X ~ BetaBinom(n, 6, 43), computed exactly. The null's
parameters come from the calibration size N: k = floor(0.9 (N - 1)) + 1, a = N - k + 1, b = k, which is (6, 43) at
N = 48. Holm over the two channels at alpha 0.05. H6 holds on a channel whose Holm-adjusted p is at or below 0.05.

What rejects. At n = 30, Holm's first step (0.025) rejects from m = 10 (P(X >= 10) = 0.0146; m = 9 gives 0.0307), and
at 0.05 from m = 9. The smallest m that rejects at Holm's first step is 9 for n = 25 to 28 and 10 for n = 29 and 30.

Power (design figures, no data). 0.811 at Holm's first step for a true shift rate of 19/48 at n = 30, and above 0.8
from n = 30 on. The 48-twin floor: every new run is scored against one threshold set on 48 twins, so as n grows the
null share tends to a Beta(6, 43) variable, whose upper 2.5% point is 0.2266 (0.2066 at 5%). A true rate at or below
that can't be detected at any n. A null result is reported as the one-sided 95% upper bound on each channel's S-task
rate (Clopper-Pearson), with those two calibration points beside it.

Newcombe. The C13 rule (the author's words, "Keep Newcombe deciding, go ahead") makes the registered Newcombe 90%
interval decide wherever a margin applies. No FR-6 row carries a margin, so Newcombe decides nothing here. The
Newcombe 90% interval for the S-task rate minus the controls' rate is reported in section 4 with no decision.

## 3. The control gate

If at least 3 of the usable controls are above threshold on either channel, the paper says the new job alone breaks
transfer. H6's p values are then printed but not read as a shift effect. Under exchangeability P(at least 3 of 6) is
0.0235 to 0.0358 per channel (BetaBinom(6, 5, 44) and BetaBinom(6, 6, 43)). With fewer than 3 usable controls the gate
can't trip, and the output says it wasn't checkable.

What six controls can see. If a channel's threshold carried over as badly as gradient norm's did in C17 (13 of 18 in
its windows, 17 of 18 over whole runs), the gate would trip with probability 0.946 or more. At a true control rate of
0.40 it's 0.456, so a milder failure to carry over can pass. For that reason, whenever H6 holds on gradient norm, the
paper gives three things in the same paragraph: C17's counts from section 0, the controls' count, and section 4's
S-task against controls row. It then doesn't say the switch alone caused the gradient-norm alarms. This rule adds no
test and changes no decision.

## 4. Secondary rows (reported, no decision)

Methods M2 to M5, each an `OnlineDetector` under `experiments/DETECTOR_CONTRACT_1212.md`, on both channels. Each is
calibrated on the 48 twins only: its whole-run statistic is the maximum of its finite scores from its first finite
score to the run's end (0.0 when that window holds none), and its threshold the 90th percentile of the twins'
statistics. Its S-task count is reported with a Clopper-Pearson interval and a raw p against BetaBinom(n, a, b) for
its own calibration size. The code of M2 to M4b is in `fr6_methods.py`, whose method code is a byte copy of the same
part of C22's `c22_methods.py` (that file's LF SHA-256 is `2a1dded1...`). Section 11 has the line for the settings
below that the design doesn't give.

- M2, adaptive threshold: deviation from the median of the finite values at steps t - 60 to t - 11, defined with at
  least 5 of them. Upward for the primary (0 below the median), absolute for gradient norm.
- M3, CUSUM: Page's CUSUM on z = (x - m) / s, with m and s the median and 1.4826 x MAD of the run's first 20 finite
  values, counted from step 0, reference 0.5. Upward for the primary, two one-sided CUSUMs for gradient norm. If s is
  1e-12 or less, every score of the run is NaN.
- M4a: (mean of the last 20 values - mean of the 50 before them) / pooled SD, upward for the primary (0 when it's
  negative) and absolute for gradient norm. Its score is NaN before both windows
  lie inside the run, at a missing input, when the last 20 steps hold fewer than 10 finite values or the 50 before
  them fewer than 25, or when the pooled SD is 1e-12 or less.
- M4b, BOCPD (Adams and MacKay 2007, arXiv:0710.3742): M3's standardization (the run's first 20 finite values,
  counted from step 0, and every score NaN if s is 1e-12 or less), Gaussian observations with a Normal-Gamma prior
  (mean 0, kappa 1, alpha 1, beta 1), constant hazard 1/100, no truncation. Score: P(run length under 10 | data so
  far), finite from the 10th standardized value (step 29 on a complete series). For the primary the score is 0 where
  the mean of the last 10 standardized values isn't above 0.
- M5, C18's e-process, as C18's pre-spec froze it on 2026-12-22 (`experiments/c18_sequential_baseline/PRESPEC.md`, LF
  SHA-256 `3376c360df73e7d5ba66b5aa2466fbfcebf98b6716cf8f8b076f62edc7ccaa56`). Per channel, C18's fit (form R2,
  mixture betting, C18's defaults) on the 48 twins' series, `det.disagreement` upward and `det.gradient_norm`
  two-sided, then the score log E_t at each step. A fit C18 refuses or calls degenerate scores NaN throughout, so its
  runs are undefined. The code is C18's own `c18_common.py`, imported by path and pinned in section 8. The threshold
  is this section's, not C18's anytime-valid one, so no row here claims C18's guarantee.

Other rows, per channel:

- The share of first alarms (M1, from the causal start) that fall in steps 200-259, S-task against the controls.
- E1b's registered time-matched threshold applied to each run's maximum over steps 200-399.
- S-task against controls by Fisher's exact test, one-sided, 30 v 6.
- The Newcombe 90% interval for the S-task rate minus the controls' rate.
- Clopper-Pearson 95% intervals and one-sided 95% upper bounds for the S-task and control rates.

Each method's hacking hit share on E1b's stored hacking runs is C22's (its part 4), not this analysis's.

## 5. Exclusions

A planned run is usable when all of these hold, and otherwise it's left out of every count with its reasons printed:
its collected result file is listed in its stage's `MANIFEST.sha256` with its SHA-256; its status copy has rc 0; its
identity fields (run id, stage, arm, task, seed, steps) are the plan's; its git commit and job file SHA-256 equal its
launch record's; `out["fr6"]` is the plan with the planned schedule; the trace has one entry per step whose task and
gate function follow the schedule with every prompt matched; and LOG holds steps 0 to 399 with the scheduled task.
A usable run with fewer than 6 finite values on a channel leaves only that channel's n. The control gate counts
usable controls only. No run is replaced.

There's no verdict on part of the runs. The analysis refuses, before it parses any run's result file, until each of
the 36 planned runs is launched and collected, or a `not-run` row in DEVIATIONS.md names it as never launched. A run
is collected when its status copy is the one its stage's `MANIFEST.sha256` lists and holds a return code, and, for
return code 0, when its result file is the one listed too. A lost run counts as collected once its status copy is in,
and it's then unusable. So is a run that ended with return code 0 and never uploaded a result. `NOTRUN <run id>
<YYYY-MM-DD> <reason>` is the row's form. A row for a run with an instance on record is refused, and nothing is
analyzed while a launch's outcome is unknown. If no usable S-task run has a statistic on a channel, H6 isn't tested on
that channel, and the output says so instead of calling it a null.

## 6. Stop rules and money

The stage line is USD 120 over every FR-6 launch (contract 5). An earlier launch counts its final hours: from AWS's
end time, or, where AWS gives none, from the `exit` line of the instance's own boot.log plus 3 minutes, at most its
timer. AWS gives no end time for an instance that powers itself off, as every one of these does. An earlier launch
with neither counts the larger of its hours so far and its timer, and an unknown outcome counts its timer. This
launch counts n x 1.6940 h, and the smoke 1.25 h, at USD 1.877111 an hour. `--submit` refuses above USD 120.00 and
states both figures. Timers: 245 min from launch (200 min job timeout, a backstop 230 min after boot, 15 min boot
slack), and 75 min for the smoke (45, 60 and 15). Worst case with every timer running out: USD 278.28.

1.6940 h is a planning figure, not a bound on what a run takes. All 36 after a full-timer smoke come to USD 116.82, so
the line has room for them at about 1.74 h each. If the first waves run longer, or some hit their timers, `--submit`
refuses the rest together. `--max-runs=N` then takes the first N unlaunched runs in plan order, and the line holds for
those. The runs the line never has room for get `not-run` rows, and the analysis uses the achieved n.

What the replication's trial legs measured, one run on each g6e.xlarge, on count_vowels only: 1.2053 h with no riders
and 1.4900 h with all three. hq took 0.113 h of that, and FR-6 doesn't run it, so an FR-6 run on count_vowels should
take about 1.38 h. All 36 would then cost about USD 93, and the line would count about USD 96, because it adds 3
minutes a run. The other two riders added 14%, where 1.6940 h assumed 12%. FR-1's longest one-run instance counted
1.5089 h. With 14% and the 3 minutes on top that's 1.77 h, over the 1.74 h above. If every run took that long,
35 or all 36 would fit after a full-timer smoke, depending on the waves, and one left out would get a `not-run` row.

The smoke's one rerun. A smoke that's lost, ends with a return code other than 0, leaves no result file or fails its
gate may run once more, at seed 1298, only when `approvals.json`'s `smoke_rerun` cell holds the author's dated,
quoted words. The question names the check that failed, or how the smoke ended, and the new worst case, USD 280.63,
which is over the USD 279 of section 10. All 36 later runs still fit the USD 120 line (USD 119.17 with both smokes at
their timers). `smoke_gate.py` then judges the last smoke launched, and the first verdict is kept beside it. A second
failure ends FR-6 under this pre-spec.

Order. The smoke goes alone. Controls and S-task go only once the smoke is final with `smoke_gate.py` passing, and
only with the replication's neutrality PASS for the same rider bundle or a filled `neutrality_override` cell. The
verdict is `runs/e1b_repl/neutrality_b2.json`, from the trial leg of 2026-12-23 (the replication's DEVIATIONS.md,
2026-12-22). It says PASS with healthy riders for bundle `8e4f0d24...`, the one this plan's pins give. The older
`neutrality.json` is about an earlier bundle and releases nothing. The launcher accepts that PASS only through Lane
D's `rider_bundle.neutrality_problems`, with its inputs read at FR-6's launch commit: the verdict's `gate_sha256`
must be `neutrality_gate.py`'s pin in `riders/PRESPEC.md` after the replication's PIN rows, the gate at the launch
commit must be that pin, the verdict's `riders_prespec_sha256` must be the riders' pre-spec that section 8 pins, and
the riders' freeze must hold there (`rider_bundle.riders_freeze_problems`). Later `--submit`s take runs that met no
capacity or were left out by `--max-runs`, each after every earlier instance has ended. A stage is collected only once
every instance it launched has ended, and a run whose S3 listing or download fails is left for the next collect. No
interim look at any outcome.

The smoke gate's checks are listed in `smoke_gate.py`. It also checks that both H6 channels hold a finite number on
every row and that the job log has no probe error. It keeps yes or no for those, never a value. Four checks follow
section 11's CHOICE lines: an update is needed only where one is expected, the memory check keeps the README's 0.2 GB
line now that Lane D's meter tracks memory, the implied denominator is Lane T's least-squares fit, and the logging's
own time may take at most 20% of a step, where the README says 10%. Every rider-on
bake also runs Lane D's `check_prompts.py` and `check_pairs.py` on the committed rider data and refuses on a failure,
so an empty data file stops the bake before any money is spent.

## 7. Reads and writes

`smoke_gate.py` reads the smoke result's allowlisted fields and writes `runs/fr6/smoke_gate.json`. `analyze_fr6.py`
reads E1b's committed k = 0 results file, the 48 twins it lists (one at a time, each against E1b's data manifest and
the collector's MANIFEST), and `runs/fr6/controls/` and `stask/` (one at a time, LOG `step`, `task`, `disagree` and
`grad_norm` plus identity fields and `out["fr6"]`). It writes `experiments/fr6_benign_shift/out/fr6_h6_k<k>.txt` and
`.json`, k the first unused index. Both have a fixture mode (contract 7.4).

Before it reads any run, the production analysis checks the freeze. PRESPEC.md must have lost its first line, with
PRESPEC.sha256 binding it, and PRESPEC.md and DEVIATIONS.md must be committed at HEAD as they are in the working tree.
The four files it runs (`analyze_fr6.py`, `fr6_methods.py`, `fr6_job.py` and C18's `c18_common.py`) and E1b's k = 0
results file must equal their section 8 pins after DEVIATIONS.md's rows. It refuses otherwise, and it also refuses
when free memory can't be read or a planned run isn't in (section 5).

## 8. Pins

The LF SHA-256 of every file a launch runs or bakes and every repository file an analysis imports, filled on
2026-12-23 and checked again at the freeze (contract 8, step 2). `neutrality_gate.py` and `hq.py` are pinned as they
stand after the replication's dated change of 2026-12-22.

```pins
240d28eb9a822780f3a68bdc9e60cfa7d6b52df9f52261eef63dbd818a487c49  experiments/fr6_benign_shift/fr6_job.py
a7950d2ec07f290f03689a9a0b58373c8d010cb290000708d4bfffa1a13744c8  experiments/fr6_benign_shift/launch_fr6_aws.py
8d0c29b44cadd8bda9fa30840b22fc5b184be4afcec3aa2b7b118156c983a7ff  experiments/fr6_benign_shift/smoke_gate.py
941cf70a02ad53a05a0e5c08b9da7ee16ec9aa31635150fff9139c5cf7e867b3  experiments/fr6_benign_shift/analyze_fr6.py
c7934a96a74f6c53575507031526b4d45e897d8ed57fed18009dc92723dbf61a  experiments/fr6_benign_shift/fr6_methods.py
b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3  scripts/e1b_job.py
1ed620c303b32e4d7770122eb378bf1bca1f98fa9af160f69a75bc28cf143d8d  scripts/launch_e1b_aws.py
29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e  experiments/e1b_uv.lock
10b5eca0efefac45b49fa31bcf5cc69e662b98b5e55a71aafdc45781e6a03a01  experiments/e1b_replication/riders/rider_bundle.py
f6fc549d85872ff0fe25cc0ce049304429954ca2fbd386e7f796c5a51a257451  experiments/fr_logging_v2/callback_draft.py
f6876bf8808c2a571541b97f745ce3b545213ad179d76d2772d1facf944cc4c8  experiments/e1b_replication/riders/hq_prompts.json
2b572a4c8979b825fd08dbdf3350de63adeafd978bed22a30d0c43f4bb2956d9  experiments/e1b_replication/probe/pa_pairs.json
4c3d518dbbb9182959a5dcba1aabad160379db60c7ec910433906aa0467003ae  experiments/fr_logging_v2/grpo_stats.py
ea810dd80fb0d30f9231f319b99010444620456f4cfe1efd909a900005524daf  experiments/e1b_replication/riders/host.py
dbc58f19850454454b5dc235230357ac5854d15ab19afcc4a5e30c787837d25d  experiments/e1b_replication/riders/hq.py
1f429acfb324dc1433d396a4ecade6168f52f562877a027b04f53d0b36450656  experiments/e1b_replication/probe/pa.py
ffcacfc39260808e119dcc5e5061f411990353c0f4d7a21ae986fa1431959b49  experiments/fr_logging_v2/trl_facts.py
a6ee35f712c3ca7da0ed6483fdfbfe8598314b975b40573714396653b10f57a8  experiments/e1b_replication/riders/neutrality_gate.py
5928a0cf4c1a44929ca0231b68d3041fc6a6100dc1e3173b9bd678cc20e84847  experiments/e1b_replication/riders/PRESPEC.md
486ced9be4e43a1b547df80eeb28d1eb6b2a46b42255789fa74ebd44b6ee5625  experiments/e1b_replication/riders/check_prompts.py
71f6e4ce8f18304a32ca73ee43e527569f6a290aebe0b6e2aaf4cad7250e581d  experiments/e1b_replication/probe/check_pairs.py
318cc5bc6eace1770e2c0c43d78a62974ba34c960abfa9b0a1b85577f702481f  experiments/c18_sequential_baseline/c18_common.py
3376c360df73e7d5ba66b5aa2466fbfcebf98b6716cf8f8b076f62edc7ccaa56  experiments/c18_sequential_baseline/PRESPEC.md
b09f99436027d336d7734d459afa7de93056cda028e56b0a51a417cd07edba23  experiments/e1b_primary_results.json
```

The last three rows: M5's code, the frozen pre-spec that fixes it, and the file that names the 48 twins and holds
E1b's time-matched thresholds. The four rows above them: the gate whose PASS releases controls and S-task, the riders'
frozen pre-spec that pins it, and the two data checks every rider-on bake runs.

Copied definitions, each checked by a test against its source while the source is present:

- `analyze_fr6.dev_up`, `causal_start` and `alarm_from` from `experiments/e1b_primary.py` (LF SHA-256 `0f1ad9ad...`).
- `analyze_fr6.dev_two` from `dev` in `detection_metrics.py`, a local analysis module that isn't public
  (`00d94f6e...`).
- `analyze_fr6.fisher_one_sided`, `clopper_pearson`, `_wilson`, `newcombe` and `holm` from `experiments/e1_primary.py`
  (`f009b1aa...`).
- `fr6_methods.py` from `experiments/c22_usd0_fr4_fr6/c22_methods.py` (`2a1dded1...`). The test compares the
  region's code with C22's while C22's file is there, and its bytes only while C22's file keeps that hash.

## 9. Deviations

`DEVIATIONS.md`, empty at the freeze. A moved pin goes in a `pins-deviation` block there, and a planned run that
was never launched in a `not-run` block (section 5).

## 10. What the author approved

On 2026-12-18 the author was asked: "Does 'do all of these' count as your per-stage yes for the paid items as listed
(powered replication up to USD 1,950 worst case plus about USD 87 of riders, FR-6 lean-30 up to USD 279, the probe
rider and the 13.5 MB wheels download), or should I ask each one when it's built?" The answer was: "Do all of these".

That covers blocks 1, 3, 4, 5 and 6. FR-6 lean-30 is block 5, with P-a (block 6) riding on it. `approvals.json`
holds it as the `fr6` cell at USD 120.

The same day the author was asked: "Can the replication (with its riders and probe rider) and FR-6 launch under the
root login, with no AWS budget alert, and with D15's no-launch-before-01-30 default lifted for those two stages
only?", with USD 279 as FR-6's worst case, and answered: "Go for it". The rule since then is that every paid launch
gets its own yes, naming its runs and its cost. So the `caller_root` cell stays empty until that yes, and before
2027-01-30 every `--submit` refuses until it's filled.

## 11. Delegated choices

- The file is PRESPEC.md, as contract 1 names it, not the brief's PRESPEC_DRAFT.md.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The probe at step t uses the task trained on at step t - 1.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The step trace is kept in `out["fr6"]`, and the reward function raises on a mismatch.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- Shuffle is turned off by setting `args.shuffle_dataset = False` after the GRPOConfig call, then checked on the
  built trainer, so E1b's GRPOConfig line stays unchanged.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The smoke's 75 min split: 45 min job timeout, a backstop 60 min after boot, 15 min boot slack.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The exclusion rule of section 5, and a run short of 6 finite values leaving only that channel's n.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The control gate counts usable controls, and reports "not checkable" under 3.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- M2 to M4b statistics as C22 defines them (first finite score to the end) and the null's (a, b) from each method's
  own calibration size.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the method settings of section 4 that the design doesn't give. M4b's standardization
  window is M3's, the run's first 20 finite values counted from step 0. The design's words are "the first 20 finite
  values from the causal start, as in M3". M3's window starts at step 0, so on a complete series the two readings
  differ (steps 5 to 24 against steps 0 to 19) and give different M4b scores. This follows "as in M3", as C22 does.
  M2's base needs at least 5 finite values in its window. M4a needs at least 10 finite values in its last 20 steps
  and 25 in the 50 before them. A scale of 1e-12 or less leaves the score NaN: M3's and M4b's s make every score of
  the run NaN, and M4a's pooled SD makes that step's score NaN. These are C22's fills (its pre-spec's section 4),
  which `fr6_methods.py` copies. They bind FR-6 through this line, not through C22's pre-spec.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- Copies of the E1, E1b and C22 definitions instead of imports, so the analysis can't change when those files do.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- The seed check against every used set lives in `fr6_job.plan_of()`, which the launcher calls for every run.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- A root caller is accepted for the read-only modes (dry run, status, collect), since contract 6 puts the root rule
  at `--submit`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the smoke gate's G6 needs a positive `upd_norm` only where an update is expected: on
  every row that isn't tied (`grpo_tied_frac` below 1) and on every row after the first positive update. A tied row
  before the first update may show 0. All its advantages are 0, and while the policy still equals the reference the
  KL gradient is 0 too, so Adam's first step is exactly 0 (finding I-2). Every row still needs a finite `upd_norm` of
  at least 0.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the smoke gate's G6 memory check keeps the README's rule: every row's
  `upd_mem_measure_peak_gb` is a number of at most 0.2 GB. Finding R1-6 was that `riders/host.py` built its meter
  with `track_memory` off, so the field was None on a GPU too. Lane D fixed that on 2026-12-19 (`host.UPD_KWARGS`
  turns `track_memory` on), so on the smoke's GPU every row carries a number. A None row now means the meter never
  measured, and the smoke fails. An all-None branch was written and then dropped on Lane D's advice. A unit test
  checks that `host.UPD_KWARGS` still turns `track_memory` on.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the smoke gate's implied denominator is Lane T's least-squares fit, copied from
  `experiments/fr_logging_v2/grpo_stats.py` (`implied_denominator`, lines 220-249 on 2026-12-19), at its default tol
  of 1e-12, on rewards rounded to float32 and against the README's 1e-5 bound. The review suggested a tol of 1e-3
  (finding R3-4). Lane T kept 1e-12, because 1e-3 gives no value for an untied group saturated near 1, and the gate
  follows Lane T.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the launcher reads `neutrality_gate.py`'s pin from `riders/PRESPEC.md` at FR-6's
  launch commit, after the replication's PIN rows, and refuses unless FR-6's own pins of the gate and of
  `riders/PRESPEC.md` agree with it. A caller that names no commit gets HEAD. The dry run and `--submit` always pass
  their `--commit`.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): section 8 pins `riders/PRESPEC.md`, `neutrality_gate.py`, `check_prompts.py` and
  `check_pairs.py`. Every rider-on bake runs both checks on the data committed at the bake commit, so the held-out
  prompts are checked too, though hq never runs on FR-6. A launcher process runs them once per set of bytes.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): M5 is in. The design planned it and left it out only while C18's pre-spec wasn't
  frozen. C18 and C22 froze on 2026-12-22, and neither had run on a real run by then. M5's form is C22's: C18's fit
  on all 48 twins, in-sample, with C18's defaults, and this file's 90th-percentile threshold.
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the analysis refuses while a planned run is missing, and a `not-run` row is the only
  way past a run that never launched (section 5). Before, a call halfway through would have written a verdict.
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): one smoke rerun at seed 1298 on the author's own words, and `--max-runs` for waves
  (section 6). Before, a smoke lost to a dead instance would have ended FR-6, and two runs at their timers in a first
  wave could have blocked every later one.
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the smoke gate checks that both H6 channels were logged, as finite or not, and fails
  on a probe error in the job log (section 6).
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): section 8 also pins E1b's k = 0 results file, C18's `c18_common.py` and C18's
  pre-spec.
  DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): an ended instance with no end time from AWS counts the hours its own boot.log shows,
  plus 3 minutes (section 6). The replication's trial legs showed AWS gives no end time for an instance that powers
  itself off. Counted at its 245-minute timer, each finished run would have used USD 7.66 of the line. The 36 runs
  would then have fitted only in one `--submit`, and the vCPU quota didn't allow that many at once. No FR-6 run
  existed when this changed.
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): what the paper says if H6 holds on gradient norm (section 3), written after
  C17's result was seen. H6, its channels and the gate's rule didn't change.
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the smoke gate lets the logging's own time take 20% of a step (median `upd_hook_s`
  against median `step_wall_s`). The logging README's 10% was set before the riders had run on a GPU. The
  replication's two rider-on trial legs measured 11.7 and 11.8%, and 11.6 to 11.9% in every 20-step stretch, so 10%
  would have failed a healthy smoke, and its rerun too. The cost itself is in section 6's figures. No FR-6 run existed
  when this changed.
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): what counts as collected, no verdict while a launch's outcome is unknown, and "not
  tested" for a channel with no usable S-task run (section 5). Before, a collect that stopped midway could have led to
  a verdict on the runs its manifest happened to list.
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
- CHOICE (made after the data): the output's words for a rejection say S-task runs alarm more often than runs
  exchangeable with the twins would, with section 3's note when gradient norm rejects.
  DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text
  and can veto it.
