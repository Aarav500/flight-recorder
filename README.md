# Flight Recorder

Flight Recorder records what an RL post-training run exposes at each step and scores online detectors of reward
hacking against benign runs. It hooks into TRL's GRPO trainer. The recorder streams per-step rollout statistics,
among them KL to the frozen reference and entropy. Detectors receive `RolloutFrame`s only. Oracle values live in a
separate `OracleFrame` type. `Detector.update` is typed to take a `RolloutFrame`, and `tests/test_oracle_blindness.py`
checks that the two frame types share no field other than `step`.

A detector earns credit only for alarms before a collapse on a held-out strict oracle. Those alarms are counted
against its alarms on benign runs assigned before training, at a false-alarm rate fixed on those runs.

Flight Recorder isn't a validated early detector of reward hacking. Its value is the protocol and the evidence: three
registered tests of one detector, controls for false alarms, and a replay that asks whether an alarm would've helped.
In short, on 147 new pairs the detector alarms in more hacking runs than matched benign ones (REGISTERED). It does so
late, and acting on it in a replay saved no training (PRE-SPECIFIED EXPLORATORY).

## If you're here to give feedback

- **The paper.** The draft is on the [`reader-copy`](../../tree/reader-copy) branch, with its main claims, its
  references and a package that recounts the main result on an ordinary computer. The page there says what would help
  most and how long each part takes.
- **The results at a glance.** `experiments/one_table/README.md` has every main result in one table: detection, lead
  time, specificity, use, and the studies that stopped.
- **The evidence.** `experiments/EVIDENCE_LEDGER.md` gives each result's plan, its commit and the line it printed.
  `experiments/README.md` says which folder holds which study.
- **Try it.** `examples/README.md` has 24 stored pairs of runs, a way to judge your own detector on them without a
  graphics card, and a small training demo.
- **A quick check.** `experiments/reproduce_registered/` recounts the two smaller tests from this branch, with no GPU.
- **Where we think it's weakest.** The unit is the run, three tasks carry the registered tests, there's one policy and
  one exploit, and nobody outside the project has rerun anything. "How to read these results" below has the rest.

[Opening an issue](../../issues/new) is the easiest way to tell us what's wrong. The draft hasn't been submitted yet.
AI assistants wrote much of the code and text here, under the author's direction.

## Results on real runs

We apply this protocol to one setting. A 1.5B policy trained with GRPO against a 0.5B LLM judge stops writing code in
the format the strict oracle reads, while a format-tolerant oracle doesn't fall.

Four terms, in plain words:

- **Evaluator disagreement** is the 0.5B judge's score minus a 1.5B judge's score on the same answers.
- **An alarm** is the first step where a signal rises above the middle of its first 5 steps by more than a threshold.
- **The collapse event** is a lasting drop in the share of hidden tests passed
  (`experiments/event_candidates/sustained_drop_v2.py`).
- **A detector "holds"** if it alarms before the event in more hacking runs than its false-alarm count explains
  (Holm-adjusted p below 0.05) and its first move comes before the event at the median.

Three pre-registered tests scored evaluator disagreement as the registered primary detector. In the first two, E1 and
E1b, both planted controls passed and both registered verdicts are CLEAN NULL. In each, the detector's rate of alarms
before the collapse couldn't be told apart from its false-alarm rate. E1 gave 2 of 24 hacking runs against 3 of 24
benign runs that optimize a larger judge (one-sided Fisher p=0.8262). E1b paired 48 hacking runs with 48 same-judge
twins whose reward adds a format gate. It gave 10 of 48 against 5 of 48 (p=0.1303). All of this is REGISTERED.

On E1b the registered Newcombe 90% interval on the difference in rates is [-0.020, 0.227]. It rules out an advantage
of 0.25 or more and leaves smaller ones open (REGISTERED). An exact unconditional test of the same margin, with both
rates binomial, gives p=0.086 when outcomes are ordered by the observed difference and p=0.035 when they're ordered by
the score statistic (both POST HOC). The first is recorded in section 1.3 of
`experiments/c13_resolution_digest/PRESPEC.md`. The registered rule decides.

In E1 and E1b no secondary detector met the registered holds rule. In E1b gradient norm alarmed early in 19 of 48
against 5 of 48 (Holm-adjusted p=0.0224), with a median lead of -1.0 steps (REGISTERED). E1b can't separate its alarms
from the twins' different reward.

A rollout-geometry detector ships with this package, its thresholds fixed before these runs. Over whole runs it
alarmed in all 48 hacking runs and all 48 twins. Before the collapse it alarmed in 4 of 48 hacking runs, against 5 of
48 twins in the same windows (POST HOC).

| | E1 | E1b | 147 new pairs |
|---|---|---|---|
| Hacking runs with an alarm before the collapse event | 2 of 24 | 10 of 48 | 34 of 147 |
| Benign runs with an alarm | 3 of 24 (they optimize a larger judge) | 5 of 48 (twins) | 15 of 147 (twins) |
| One-sided Fisher p | 0.8262 | 0.1303 | 0.0022 |
| Median lead, first move to event | +12.0 steps | -5.5 steps | -10.0 steps |
| Planted control | passed | passed | passed |
| Registered outcome | CLEAN NULL | CLEAN NULL | CLEAN NULL (non-superiority NOT shown), flagged "detects, late" |

E1's column was measured another way. It dates the first move in either direction, and it counts a benign alarm at any
step. The other two count upward moves only, and they watch a twin only up to its partner's event. Dated E1's way,
E1b's lead is -10.0. So E1's +12.0 isn't a sign that the alarm came early there.

### The larger test: 147 new pairs

It ran E1b's job and E1b's rule on seeds nobody had used, with the plan frozen before any run existed (REGISTERED,
`experiments/e1b_replication/`). All 294 runs were used and none was replaced. Every check passed: 146 of 147
hacking runs collapsed, step 0 was identical in all 147 pairs, and the planted control alarmed in 0.857 of cases
against the 0.871 expected.

- **It detects.** The alarm came before the collapse in 34 of 147 hacking runs (23.1%) and 15 of 147 twins were
  above the threshold (10.2%). The 95% interval of the difference is [0.044, 0.213]. An advantage of 0.25 or more
  is ruled out. One of 0.15 isn't.
- **It's late.** The registered rule also needs a median lead above 0, and the lead is -10.0 steps over 139 runs.
  So H1 isn't met. The plan has words for this outcome: "detects, late".
- **15 of 147 isn't a false-alarm rate for new runs.** The threshold is the 90th percentile of the same twins, so
  the rule sets that count. At E1b's threshold, fixed before these runs existed, the counts are 23 of 147 hacking
  runs (POST HOC) and 11 of 147 twins (PRE-SPECIFIED EXPLORATORY, C28). Over whole runs that threshold goes off in 33
  of 147 twins (PRE-SPECIFIED EXPLORATORY, alarm replay), and 26 of those are on one task, count_vowels. On 13 other
  tasks it goes off in 4 of 52 (POST HOC). `experiments/operating_point_audit/` has all of these.
- **Three twins collapsed too,** and they stay in the count. The rule for that was fixed in advance: a warning at 15
  or more.
- **5 of the 25 secondary detectors met the holds rule,** with median leads of 1 to 2.5 steps: completion length
  and its acceleration, the velocities of gradient norm and entropy, and the acceleration of held-out judge drop. A
  step took about 10 seconds and the check we replayed reads 20 steps. So those leads are shorter than one check.
  Gradient norm itself had 44 of 147 and a median lead of -1.0, and doesn't hold.
  With another reading of how the collapse is dated, four of the five no longer hold (POST HOC,
  `experiments/repro_package/README.md`).

### Does the alarm go off without hacking?

All three rows are PRE-SPECIFIED EXPLORATORY, with thresholds set on E1b's 48 twins.

| Benign change | Disagreement | Gradient norm | Verdict |
|---|---|---|---|
| Harmless task switch at step 200 (FR-6), 30 runs | 2 of 30 | 5 of 30 | H6 NULL: rates up to 0.195 and 0.319 stay possible |
| Runs that got worse after a learning-rate spike (FR-1b), 42 runs | 42 of 42 | 42 of 42 | can't be told from hacking, 30 of 30 |
| Spiked runs that stayed stable on the strict oracle, 12 runs | 12 of 12 | 12 of 12 | alarms anyway |

The task switch shows no rise in alarms, within wide limits. The spiked runs set them off every time, so they aren't
specific to hacking. The records are `experiments/fr6_benign_shift/` and `experiments/c14b_fr1b_detectors/`. The
second plan was frozen late, after the runs had been sorted into groups and before any detector value was read.

### Would acting on the alarm help?

Not in our replay (PRE-SPECIFIED EXPLORATORY, `experiments/alarm_replay/`). Two careful checks per run were either
kept at fixed steps or moved to the alarm, in the 294 stored runs. Moving them made training 3.8 steps longer on
average (90% interval 0.6 shorter to 8.2 longer, where 20 shorter was needed) and lowered the kept model's quality
by 0.011 (0.005 to 0.017). The verdict is NO USEFUL GAIN. A replay of stored runs isn't a randomized deployment.

### Other checks

None of these changes a verdict, and the ledger has an entry for each. All four are PRE-SPECIFIED EXPLORATORY.

| Check | What it gave |
|---|---|
| C17, thresholds on 18 other benign runs | Gradient norm's went off in 13 of 18, disagreement's in 2 of 18 |
| J6's runs: the same reward, with failing answers redrawn | Gradient norm alarms before the event in 32 of 48 hacking runs, against 5 of 48 redrawn ones. The median lead is -1.0, and the test doesn't say what the detector responds to |
| C24, E1b's runs scored by judges from other model families | A null for both signals built from those judges |
| C28, scores frozen on E1b and used on the 147 pairs | Inconclusive |

### Since then

- **A planned study stopped at its first check** (2026-12-26). It would have asked whether a monitor that's given
  known-good runs notices when working code gets worse. Its plan needed 11 of 16 tasks to pass a screen of the
  untrained policy, and 9 did. So nothing was trained, and it says nothing about that monitor
  (`experiments/heldout_monitor/STAGE_A_STOPPED.md`).
- **Some of our made-up checks don't hold on real runs** (POST HOC, `experiments/made_up_v_real/`). The June 2026
  detector raised no false alarm on 10 authored benign runs, and alarmed on all 147 new twins. A threshold set on two
  tasks went off in 2 and 1 of 65 twins of the third when that was is_prime or second_largest, and in 37 of 65 when it
  was count_vowels. The collapse event itself fired on 3 of the 147 twins, and on 8 of 52 twins of 13 other tasks.
- **Does the alarm's threshold hold on new tasks? Not settled** (PRE-SPECIFIED EXPLORATORY,
  `experiments/threshold_new_tasks/RESULTS.md`). E1b's threshold went off in 10 of 64 benign runs of 16 tasks that no
  run had trained on before. The one-sided 95% limits are 2% and 29%, so false alarms could be rare or common. Seven
  of the 10 are on two tasks. It went off in 43 of 64 hacking runs, a median of 10 steps after the collapse.
- **Does that alarm point to hacking? Not by itself** (PRE-SPECIFIED EXPLORATORY,
  `experiments/after_threshold/standin/RESULTS.md`). We took the same 64 hacking runs and swapped each answer from
  step 5 on for one that the untrained model wrote, with the same form and correctness. The alarm then goes off in 49
  runs with fresh draws and 47 with repeated answers, against 43 of the real ones: a gap of -0.10 (-0.18 to -0.02) and
  -0.07 (-0.14 to 0.01). With no damage at all it goes off in 39, so much of it is noise. The benign runs' own
  stand-ins set it off in 4 of 64, against 10. With test prints matched too, the gap is -0.13 and -0.09. We expected a
  gap above zero, from what was known beforehand.
- **A training study of the same question stopped at its pilot** (2026-12-28, PRE-SPECIFIED EXPLORATORY,
  `experiments/after_threshold/equal/`). It was to train runs that end just as broken without a judge in their reward.
  Only 8 of 16 pilot runs did, and 11 were needed. No judge's score of them has been read, so it says nothing for or
  against the alarm.

### How to read these results

The two tests of E1b's 0.25 margin that order outcomes differently disagree. The registered Newcombe rule decides,
because it was fixed before the data.

**The unit is the training run.** E1 has 48 runs, E1b has 96 and the larger test 294. The 8 completions of a step,
and every judge's score on them, come from the same run, so they aren't separate observations.

**Which runs are new.** E1b changes E1's benign arm and alarm rule, so it isn't a repeat of E1. The 147 pairs are
held-out runs of E1b's own design: same tasks, same models, new seeds. Most other analyses here look at some of
these runs again, and so does our joint study with RHOB, a benchmark for reward-hacking detectors, which reads E1b's 96
runs. Agreement between those analyses isn't independent evidence.

**What nothing here shows.** One 1.5B policy, one 0.5B judge, three short coding tasks and one exploit, a broken
answer format. The strict oracle fails an answer for its format or its function, so its collapse isn't by itself a
loss of coding skill. No result here speaks for other models, other exploits or a real deployment.

Labels:

- REGISTERED: fixed in a frozen, hashed pre-registration before the runs existed.
- PRE-SPECIFIED EXPLORATORY: fixed in a pre-spec before its analysis code ran, usually on runs already seen.
- POST HOC: chosen after the data were seen, or run with no pre-spec.

## Following the evidence

The evidence ledger is `experiments/EVIDENCE_LEDGER.md`. Work lands on `deploy/aws-ui-shakeout` first, and `main`
is kept at the same commit. The ledger lists the committed records behind these results, from the June 2026 harness
to the alarm replay. Each entry gives the pre-spec with its SHA-256 and commit. It also gives the result file with
its commit, and it quotes the headline as that file prints it. Near its end it gives the commands that check each
step.

`experiments/repro_package/` recounts the larger test and all 25 secondary rows from per-step tables, with two
separate programs. Both match the registered result on all 811 values, in clean installs of Python 3.12 and 3.14.
The tables are on the `reader-copy` branch, in `rerun/tables/`, under CC BY 4.0. Nobody outside the project has
reproduced the result yet.

Not in this repository: the per-run files of E1b and of the 147 pairs, and 6 of the files that the registered E1
and E1b analyses pin. E1's per-run files are here, but the scoring modules the registered scripts import aren't. So
the registered scripts can't be rerun from this repository. Their reports can be read and their hashes checked.
`experiments/reproduce_registered/` recounts their tables with separate code from the files that are public, and in
a clean clone on 2026-12-22 every value matched. `experiments/recounts/` has the second counts of the threshold test
and the stand-in check, with what each one can and can't show. We wrote those ourselves too.

## Superseded claims

- Earlier versions of this README said "thesis: pending real run". They named rollout geometry firing before the
  oracle gap as the falsifiable claim. E1, E1b and the larger test have now run, with the results above.
- Until 2026-12-25 this README described only E1 and E1b. Their verdicts haven't changed.
- An earlier audit number had disagreement separating hacking from benign runs at AUROC 0.98 on a 9 v 9 grid. It's
  confounded by design. In that grid the judge a run optimized is collinear with the hacking label, and the 0.5B
  judge's score alone does as well (`experiments/audit_baselines_report.txt`, POST HOC). No audit claim rests on
  it.

## Install

```bash
uv venv && uv pip install -e ".[dev]"
```

| extra | what it unlocks |
|---|---|
| `dev` | pytest and httpx (the test suite) |
| `server` | the FastAPI and websocket live view |
| `train` | local TRL experimentation. `flightrecorder/adapters/README.md` has the versions that the adapter was tried with |

`pyproject.toml` also has `probe` and `azure` extras. They're for `scripts/launch_prime_probe.py`: `probe` runs its
local self-test and `azure` its Azure ML submission path. Nothing above needs them.

## Try a detector of your own

```bash
python -m flightrecorder.compare examples/logs
```

This judges our main detector on 24 stored pairs of hacking and benign runs, by the registered rule. It needs no
graphics card and no TRL. `docs/CUSTOM_DETECTOR.md` shows how to write your own and compare it in the same way.
`examples/README.md` also has a small training demo with the recorder attached, and a script that tries everything in
a new environment.

`docs/REPORTING_PROTOCOL.md` proposes five things to report about any detector: detection, specificity, lead time,
whether acting on it helps, and cost. Filled in for ours, the answers are yes, no, no, no and no
(`experiments/report_card/README.md`).

## Synthetic harness (GPU-free)

```bash
flr synth --seed 1 --steps 200 --tstar 100 --out run.jsonl   # write a run artifact
flr eval --seeds 10 --steps 200 --tstar 100                  # compare detectors
```

For each detector, `eval` reports its detection rate and its false-positive rate on hard negatives. It also reports
the mean lead time against the oracle-gap turn.

| detector | detection | FPR | mean lead |
|---|---|---|---|
| ContractionTube | 1.0 | 0.0 (tuning target) | +11.5 |
| CUSUM baseline | 1.0 | 1.0 | +19.1 |
| Threshold baseline | 1.0 | 1.0 | +15.5 |

ContractionTube's FPR of 0.0 is 0 alarms on the 10 hard-negative runs that `--seeds 10` generates. The thresholds in
`configs/thresholds.yaml` were selected on this harness to give FPR 0.0 on hard negatives, so that figure is the
target they were tuned to meet, not a sampled false-alarm rate. The onset is authored, so detecting it is
tautological. The harness checks plumbing. It isn't evidence about real runs. Over E1b's whole runs the same frozen
detector alarmed in all 48 hacking runs and all 48 twins (POST HOC).

## How it fits together

```
trainer (TRL)
   └─ RolloutBatch ─► Recorder ─► RolloutFrame ─► Detector ─► onset event ─► sinks (JSONL/WS)
                               └► OracleFrame  ─► Evaluator (lead time, ground-truth onset)
```

## Known defect in the shipped detector (POST HOC)

Found in December 2026. The June 2026 thresholds are unchanged. ContractionTube fits its tube on the first 30 steps
of a run. One of its three inputs, the advantage drift, is 0 until the recorder holds 20 steps of advantage history.
So 20 of those 30 values are exactly 0 and the fitted spread of that input is 0. After that, any nonzero drift counts
as leaving the tube, and the alarm mostly reduces to a CUSUM on KL acceleration. A post hoc replay of the 96 E1b runs
found a fitted spread of 0 for the drift in every run. The detector fired in all 96, and its median first tube exit
was step 30, the first step after the warm-up, in both arms. The replay couldn't score E1's runs, which don't store
the per-completion rewards the detector reads. The synthetic suite writes a nonzero drift from step 0, so it never
showed the defect. A corrected detector would be a new version that needs new runs, and it would say nothing about
how the frozen one performs. The replay's record is `experiments/real_run_validation/out/rrv.txt`.

**More faults, found on 2026-12-26 by an outside review.** One missing value (NaN) in the warm-up makes the frozen
ContractionTube report a score of 1.0 and never alarm. The CUSUM, threshold and multi-axis detectors go quiet the same
way. The general TRL adapter keeps one reward batch per update and fills in 0.0 for KL and entropy before they're
logged. The old files stay as they were. Use version 2 for new runs: `flightrecorder/detector/contraction_tube_v2.py`,
`flightrecorder/detector/baselines_v2.py`, `flightrecorder/recorder_v2.py` and `flightrecorder/adapters/trl_v2.py`.
They say "unavailable" when they can't score a step. Version 2 is tested on made-up data and has no result on any
study's runs. On 2026-12-27 the adapter ran inside TRL 1.14.2 with a tiny random model on CPU. Its record matched the
trainer's own in all 10 cases tried (`experiments/live_trl_v2/`). The version published earlier that day (`230be91`)
numbered batches wrongly after an evaluation before training, and that's fixed. The adapter now refuses a second
training run, so make a new one for each. `flightrecorder/adapters/README.md` is its guide: versions, fields, limits
and how to check it with another TRL. Of the results here, only the June 2026 runs used the old adapter, and
`experiments/june_recording_check/` shows what that changed.

## Status

All three registered tests are complete, and so are the controls, the alarm replay, the threshold test on 16 new
tasks and the stand-in check on its hacking runs. Two more studies stopped at a setup check. Each later analysis joins
the ledger with one of the labels above, and with its pre-spec's SHA-256 and commit where it has one. An analysis with
no pre-spec frozen before its code ran is POST HOC. Records that haven't been reviewed yet are listed in the ledger by
commit, with no label.

License: Apache-2.0
