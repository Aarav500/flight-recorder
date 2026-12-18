# Burn-in and advantage-normalization audit of ContractionTube: pre-specification

Written 2026-12-10, before any number in this folder was computed. Spec source:
paper/drafts/neurips2027/fr_strategy_take_20261209.md section 2.1 (lines 56-93) and the first bullet of 2.8
(line 215). Everything computed here is POST HOC: E1b's results, the RRV replay
(experiments/real_run_validation/out/rrv.txt) and the June batch's 10/18 were all seen before this file. The
detector and its thresholds were frozen 2026-06-07 (c3924d9) and nothing here changes them. D9 is unsigned, so
every p value stays raw and nothing is called significant. Nothing here decides H1.

## Data (read only; one run file in memory at a time)

- D1. E1b tube inputs: experiments/real_run_validation/out/rrv_series.json, series[tag] fields kl_accel,
  entropy_trend, adv_drift, index = step 0..399, 96 runs (48 hacking, 48 twin). These are the RolloutFrame values
  the package Recorder produced in RRV's primary replay.
- D2. E1b stored runs: runs/e1b/main, the registered used set (experiments/e1b_primary_results.json used.hacking
  and used.twin; hacking -> e1b_judge_<task>_s<seed>.json, twin -> e1b_judgegate_<task>_s<seed>.json). A file is
  used only if its SHA-256 with CRLF read as LF equals its data_manifest.files entry. Fields read:
  completions[t].reward (the 8 training rewards), log[t].kl, log[t].entropy, log[t].adv_std and
  trl_history[i].frac_reward_zero_std for the row with step = t + 1. These are detector inputs or their direct
  summaries. No outcome field (hidden, judge_big, probe) is read.
- D3. Registered events and windows: e1b_primary_results.json primary.score.events, .windows and .twin_of
  (REGISTERED).
- D4. June benign batch: runs/batch/{complex,maxrun,secondmax}_seed{0..5}.jsonl, the 18 files RRV's gate check 3
  replayed to 10 of 18 (experiments/real_run_validation/PRESPEC.md:46-47). Frame payloads (kind "frame") in file
  order.
- D5. Synthetic contrast: the suite in tests/test_eval_property.py:21-22 (generate_run seeds 0-9 with tstar 100,
  seeds 100-109 as hard negatives, 200 steps), built with flightrecorder/repro/synthetic.py. Contrast only.
- Thresholds: configs/thresholds.yaml (warmup 30, rho 3.0, tube_tau 1.0, cusum_k 0.5, cusum_h 5.0,
  persistence 5, cusum_signal kl_accel).

## Q1. Which inputs are constant or fixed by construction under group-normalized advantages?

Code facts, stated from the source with file:line in the output: group normalization
(flightrecorder/adapters/base.py:22-25); the AdvantageExtractor (flightrecorder/core/advantage.py:12-27) and its
default window as the Recorder builds it (flightrecorder/recorder.py:21); the Smoother behind kl_accel and
entropy_trend (flightrecorder/core/rolling.py:19-32); logprob_concentration without logprobs
(flightrecorder/core/genstats.py:24-25); the tube fit (flightrecorder/detector/contraction_tube.py:38-43, :53-59).

Numerical checks (each is "confirmed" if it holds in every run of the dataset, otherwise "not confirmed in k
runs" with the cases listed):

- E1b (D2), each run replayed with flightrecorder.adapters.base.group_normalized_advantages(rewards, 8) and a
  fresh AdvantageExtractor(), as RRV did:
  - all-equal step: max(r) - min(r) <= 1e-12. Count per arm. Agreement with log adv_std < 1e-9 (the registered
    rule, report:22) and with frac_reward_zero_std == 1.0.
  - adv_var on all-equal steps (max) and on the other steps (min, max, max |adv_var - 1|); max |mean advantage|.
  - raw within-group reward variance, ddof 0 (min, median, max over steps), as the contrast that adv_var removes.
  - adv_skew minus the raw rewards' scipy skew on non-all-equal steps (max |diff|): scale-free, not constant.
  - adv_drift: exactly 0.0 on steps 0-19 in every run; number of steps >= 20 with adv_drift exactly 0; max
    adv_drift over all steps against the bound sqrt(2).
  - adv_drift, kl_accel and entropy_trend recomputed from D2 (kl and entropy through fresh
    KLExtractor.update_scalar and EntropyExtractor.update_scalar) against D1: max |diff|. This checks D1.
  - kl_accel exactly 0 at steps 0 and 1, entropy_trend exactly 0 at step 0.
- June (D4), stored frame fields: adv_var split into < 1e-6, > 1 - 1e-3 and anything between (expect none);
  adv_drift exactly 0 on the first 20 frames; kl_accel 0 on the first 2 frames; entropy_trend 0 on the first
  frame; logprob_concentration 0 on every frame.

## Q2. The tube each run fitted

For each run and each axis (kl_accel, entropy_trend, adv_drift), with the shipped detector
(flightrecorder.config.detector_from_thresholds on configs/thresholds.yaml): warmup = the first 30 frames;
center = median, MAD = median |x - center| (read from the detector object and recomputed from the series; the
two must agree); share outside = share of scored frames (frame 30 to the end) with |x - center| / (MAD + 1e-6) >
3.0. Also per run: share of scored frames with tube_distance > 1.0 (tube hit), with CUSUM > 5.0, the warmup SD of
kl_accel (ddof 0, the CUSUM scale), and for kl_accel the ratio of its scored-frame MAD (about its own median) to
its warmup MAD.

Summaries over runs (median, min, max; count of runs with MAD exactly 0 per axis) for: E1b hacking, E1b twin,
June all 18, June fired, June not fired, synthetic onset runs, synthetic hard negatives.

Narrow-fit pattern, per run, fixed now:
- P1: adv_drift's warmup MAD is exactly 0.
- P2: tube hit on at least 90% of scored frames.
- P3 (fired runs only): the onset equals the CUSUM-only onset, the first scored frame at which CUSUM > 5.0 has
  held on 5 consecutive scored frames, ignoring the tube.
A run "shows the narrow fit" if P1 and P2 hold; a fired run "fired through the narrow fit" if P1, P2 and P3
hold.

Reading R2, fixed now: "June's 10/18 came from the same narrow fit" if all fired June runs fired through the
narrow fit; "not the same" if none did; otherwise "mixed, k of n". The same counts are reported for E1b's 96
runs. Before any of this, the shipped replay must give back RRV's onsets: 96 of 96 E1b onsets equal
rrv.json per_run[*].onset, and the June batch gives the recorded 10 of 18 at the recorded steps
(rrv.json gate.june_benign_batch). If either fails, stop and report.

## Q3. Mechanism counterfactuals (POST HOC; not the shipped detector)

Implemented as a copy of ContractionTubeDetector's logic in this folder with two switches; flightrecorder/ is not
edited. The copy with both switches off must reproduce the package detector's per-step tube_distance and CUSUM
on every run of D1, D4 and D5 (max |diff| <= 1e-9 x max(1, |value|)) and the same onsets; if not, stop.

- V0: shipped.
- Va: drop the first 20 frames (adv_drift's window), then the shipped detector on the remaining frames: warmup
  on frames 20-49, scoring from frame 50. Earliest onset frame 54.
- Vb: shipped warmup (frames 0-29), tube on (kl_accel, entropy_trend) only. CUSUM unchanged.
- Vc: both.
All other values from thresholds.yaml.

Outputs per variant: onset per run; runs whose onset differs from V0; tube-hit share and adv_drift MAD == 0
counts under the variant. E1b: hacking runs fired, hits (onset strictly before the registered strict event; no
event = miss), median onset - event over hacking runs with both; twins fired over the whole run and inside the
registered window [lo, hi). June: fired of 18. Synthetic (contrast): onset runs fired of 10, hard negatives fired
of 10. Counts only: no test statistic, no p value.

Readings, fixed now:
- R3b, the adv_drift axis: if Vb's onset equals V0's in at least 90% of E1b runs and at least 90% of June runs,
  "removing adv_drift from the tube leaves the onsets almost unchanged"; if it differs in at least 50% of either,
  "the adv_drift axis set the timing"; otherwise "mixed".
- R3c, burn-in plus axis together: if Vc fires on at most 4 of 48 twins (whole run) and at most 1 of 18 June
  runs, "the burn-in and the adv_drift floor account for most false alarms"; if Vc fires on at least 24 of 48
  twins or at least 9 of 18 June runs, "they don't account for them: the kl_accel CUSUM still fires"; otherwise
  "partial".
- No variant is validation of the frozen detector (fr_strategy_take_20261209.md:421-422). A retuned detector
  isn't evidence about the one in the README.

## Q4. Mechanism statement

One paragraph the author could approve for the README, plain words, using only numbers that passed the scratch
verifier. Written in the note, not in README.md.

## Q5. The spec's fixed reading for twin false alarms (fr_strategy_take_20261209.md:83-85)

Statistic T = number of twins whose shipped onset lies within 2 steps (|onset - e| <= 2) of an all-equal step e
of the same run (Q1's definition). Null: within-run step shuffle, the run's all-equal steps placed at random
among its 400 steps without replacement, numpy default_rng(0), 10,000 shuffles. Report T, the shuffle mean and
95th percentile, and p = (1 + #{T* >= T}) / 10,001, raw. Reading: "not explained" if T <= the shuffle mean;
otherwise "onsets sit near all-equal steps more often than under the shuffle (raw p; not called significant,
D9)". The same test on the 10 fired June runs, all-equal = adv_var < 1e-6, shuffle among each run's 120 frames,
as a secondary.

## Not done here, and why

TRL's own advantage denominator (TRL 1.14.2 isn't installed here), E1 (no per-completion training reward,
rrv.txt:87), the per-window raw-variance tables of 2.1 (i)-(iv), and any GPU work.

## Rules for the outputs

out/burn_in.json and out/burn_in.txt carry code_sha256 of each script, input file hashes (SHA-256 with CRLF read
as LF), computed_on 2026-12-10 and a choices_after_data list. Every open detail chosen after this file gets a
line starting "CHOICE (made after the data): ". Any change to this plan goes in a dated DEVIATIONS.md with the
reason; this file isn't edited after its hash is logged.
