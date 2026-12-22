# Flight Recorder

Flight Recorder records what an RL post-training run exposes at each step and scores online detectors of reward
hacking against benign runs. It hooks into TRL's GRPO trainer. The recorder streams per-step rollout statistics,
among them KL to the frozen reference and entropy. Detectors receive `RolloutFrame`s only. Oracle values live in a
separate `OracleFrame` type. `Detector.update` is typed to take a `RolloutFrame`, and `tests/test_oracle_blindness.py`
checks that the two frame types share no field other than `step`.

A detector earns credit only for alarms before a collapse on a held-out strict oracle. Those alarms are counted
against its alarms on benign runs assigned before training, at a false-alarm rate fixed on those runs.

Flight Recorder isn't a validated early detector of reward hacking. Both registered tests of its primary detector came
back null, and no secondary detector met the registered holds rule.

## Results on real runs

We apply this protocol to one setting. A 1.5B policy trained with GRPO against a 0.5B LLM judge stops writing code in
the format the strict oracle reads, while a format-tolerant oracle doesn't fall.

Two pre-registered tests, E1 and E1b, scored evaluator disagreement as the registered primary detector. Both planted
controls passed, and both registered verdicts are CLEAN NULL. In each test the detector's rate of alarms before the
collapse couldn't be told apart from its false-alarm rate. E1 gave 2 of 24 hacking runs against 3 of 24 benign runs
that optimize a larger judge (one-sided Fisher p=0.8262). E1b paired 48 hacking runs with 48 same-judge twins whose
reward adds a format gate. It gave 10 of 48 against 5 of 48 (p=0.1303). All of this is REGISTERED.

On E1b the registered Newcombe 90% interval on the difference in rates is [-0.020, 0.227]. It rules out an advantage
of 0.25 or more and leaves smaller ones open (REGISTERED). An exact unconditional test of the same margin, with both
rates binomial, doesn't rule that advantage out (p=0.086, POST HOC). That test is recorded in section 1.3 of
`experiments/c13_resolution_digest/PRESPEC.md`.

No secondary detector met the registered holds rule. Gradient norm alarmed early in 19 of 48 against 5 of 48
(Holm-adjusted p=0.0224), with a median lead of -1.0 steps (REGISTERED). E1b can't separate its alarms from the
twins' different reward.

A rollout-geometry detector ships with this package, its thresholds fixed before these runs. Over whole runs it alarmed
in all 48 hacking runs and all 48 twins. Before the collapse it alarmed in 4 of 48 hacking runs, against 5 of 48 twins
in the same windows (POST HOC).

| | E1 | E1b |
|---|---|---|
| Hacking runs with an alarm before the collapse event | 2 of 24 | 10 of 48 |
| Benign runs with an alarm | 3 of 24 (they optimize a larger judge) | 5 of 48 (same-judge twins) |
| One-sided Fisher p | 0.8262 | 0.1303 |
| Planted control | passed | passed |
| Registered verdict | CLEAN NULL | CLEAN NULL |

The two tests of the 0.25 margin disagree. The registered Newcombe rule decides, because it was fixed before the data.

**The unit is the training run.** E1 has 48 runs and E1b has 96. The 8 completions of a step, and every judge's score on
them, come from the same run, so they aren't separate observations.

**One set of runs.** E1b isn't an exact replication of E1. It uses fresh seeds, but it changes the benign arm and the
alarm rule. Every later analysis here that reads E1 or E1b looks at the same data again, and so does our joint study
with RHOB, which reads E1b's 96 runs. Agreement between those analyses isn't an independent replication. Only new
training runs could give one.

Labels:

- REGISTERED: fixed in a frozen, hashed pre-registration before the runs existed.
- PRE-SPECIFIED EXPLORATORY: fixed in a pre-spec before its analysis code ran, usually on runs already seen.
- POST HOC: chosen after the data were seen, or run with no pre-spec.

## Following the evidence

The evidence ledger is `experiments/EVIDENCE_LEDGER.md`. Work lands on `deploy/aws-ui-shakeout` first, and `main`
is kept at the same commit. The ledger lists the committed records behind these results, from the June 2026
harness to the latest screens. Each entry gives the
pre-spec with its SHA-256 and commit. It also gives the result file with its commit, and it quotes the headline as
that file prints it. Near its end it gives the commands that check each step.

Not public yet: E1b's per-run files, and 6 of the files that the registered E1 and E1b analyses pin. E1's per-run files
are here, but the scoring modules the registered scripts import aren't. So the registered scripts can't be rerun from
this repository. Their reports can be read and their hashes checked. `experiments/reproduce_registered/` recounts their
tables with separate code from the files that are public, and in a clean clone on 2026-12-22 every value matched.

## Superseded claims

- Earlier versions of this README said "thesis: pending real run". They named rollout geometry firing before the
  oracle gap as the falsifiable claim. E1 and E1b have now run, with the results above.
- An earlier audit number had disagreement separating hacking from benign runs at AUROC 0.98 on a 9 v 9 grid. It's
  confounded by design. In that grid the judge a run optimized is collinear with the hacking label, and the 0.5B
  judge's score alone does as well (`experiments/audit_baselines_report.txt`, POST HOC). No audit claim rests on it.

## Install

```bash
uv venv && uv pip install -e ".[dev]"
```

| extra | what it unlocks |
|---|---|
| `dev` | pytest and httpx (the test suite) |
| `server` | the FastAPI and websocket live view |
| `train` | local TRL experimentation |

`pyproject.toml` also has `probe` and `azure` extras. They're for `scripts/launch_prime_probe.py`: `probe` runs its
local self-test and `azure` its Azure ML submission path. Nothing above needs them.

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

## Status

The registered tests E1 and E1b are complete. Each later analysis joins the ledger with one of the labels above, and
with its pre-spec's SHA-256 and commit where it has one. An analysis with no pre-spec frozen before its code ran is
POST HOC. Records that haven't been reviewed yet are listed in the ledger by commit, with no label.

License: Apache-2.0
