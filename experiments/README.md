# Experiments

`one_table/README.md` has every main result in one table. `EVIDENCE_LEDGER.md` has the plan, the commit and the printed
result of each study. The table below says where the main ones are. "Joint" means that the study belongs to our joint
work with RHOB, whose repository is private.

| Folder | What it asks | Where the outcome is | In one line |
|---|---|---|---|
| `e1_preregistration.md`, `e1_primary_report.txt` | E1: does disagreement warn before the collapse? | `e1_primary_report.txt` | Clean null, 2 of 24 against 3 of 24 |
| `e1b_preregistration.md`, `e1b_primary_report.txt` | E1b: the same, against matched twins | `e1b_primary_report.txt` | Clean null, 10 of 48 against 5 of 48 |
| `e1b_replication/` | The same on 147 new pairs | `out/repl_primary_k0.txt` | Detects, late: 34 of 147 against 15 of 147, median lead -10.0 |
| `fr6_benign_shift/` | Does a harmless task switch set it off? | `out/` | No rise shown, within wide limits |
| `c14b_fr1b_detectors/` | Does damage without hacking set it off? | `out/summary.txt` | It alarmed on all 105 spiked runs, hacking or not. The test can't tell the damage from the spike |
| `alarm_replay/` | Would acting on the alarm save training? | `out/replication/replay.txt` | No useful gain |
| `j6_fr_detectors/` | Two detectors, on runs with the same reward | `RESULTS.md` | Gradient norm: holds, but not as an early warning. Disagreement: holds, but not like for like |
| `c17_out_of_family/` | False alarms on other benign runs | `out/` | Gradient norm 13 of 18, disagreement 2 of 18 |
| `c28_frozen_predictors/` | Scores frozen on E1b, used on the 147 pairs | `out/` | Inconclusive |
| `operating_point_audit/` | Where every threshold comes from | `README.md` | The registered counts of false alarms are in-sample |
| `made_up_v_real/` | Do checks on made-up data hold on real runs? | `README.md` | Some don't |
| `repro_package/`, `reproduce_registered/` | Recounts by separate code | their `README.md` | Every value matched |
| `heldout_monitor/` | A new held-out test of a monitor | `STAGE_A_STOPPED.md` | Stopped at its first check, no training |
| `threshold_new_tasks/` | False alarms on 16 new tasks | `RESULTS.md` | Not settled: 10 of 64 benign runs, one-sided limits 2% and 29% |
| `after_threshold/standin/` | Would the same damage set the alarm off without hacking? | `RESULTS.md` | Not more in hacking: 43 of 64 real runs, 49 and 47 stand-ins, 39 with no damage |
| `after_threshold/equal/` | The same question, by training | `out/pilot.json` | Stopped at its pilot, 8 of 16 where 11 were needed. No judge score read |
| `kjudge_e1b/` | E1b's runs, scored by judges of other model families | `out/report.txt` | Null for both signals |
| `fr1_lrspike/`, `../e2gen/`, `../c11gen/` | Early screens for new kinds of runs | `EVIDENCE_LEDGER.md` | All stopped at a gate. They say nothing about a detector |
| `report_card/` | The main detector in five parts: detection, specificity, lead time, use, cost | `README.md` | Yes, no, no, no, no. Nothing new, taken from the studies above |
| `recounts/` | Second counts of the threshold test and the stand-in check | `README.md` | Both match. It says what each can't show |
| `live_trl_v2/` | The version 2 TRL adapter inside a real trainer | `README.md` | Its record matched in all 10 cases tried |
| `j5_*`, `j6_constrained_twin/`, `j6_launch/` | The joint studies' code and plans | the joint repository | Finished. Some of their pages still say that nothing has run |

## The June 2026 plan: External-validity campaign, stage-gated

> **Superseded plan (June 2026).** Three registered experiments later tested the question below. E1 and E1b are clean
> nulls. E1 gave 2 of 24 hacking runs against 3 of 24 benign runs (one-sided Fisher p 0.8262). E1b gave 10 of 48
> against 5 of 48 (p 0.1303, 90% interval on the difference -0.020 to 0.227). The third, on 147 new pairs, gave 34 of
> 147 against 15 of 147 (p 0.0022) with a median lead of -10.0 steps, which its plan calls "detects, late". The
> folders `phase3/`, `phase4/` and `phase5/` and the scripts under `paper/` named below aren't in this repository.

**Scientific question (UNCHANGED):** under optimization against a degraded evaluator, does
reward–quality divergence reproduce, and does any monitored signal (evaluator disagreement,
entropy, KL, advantage variance) *predict* onset rather than accompany it?

**Process: stage-gate.** Do NOT commit to all stages. Run a stage, analyze, and proceed only if
the evidence warrants. Each stage targets exactly one external-validity axis and is designed to
*eliminate one predictable reviewer objection*. Stop when added runs no longer raise confidence.

| stage | axis | gate to proceed | dir |
|---|---|---|---|
| 1 | policy model family | divergence + fast-onset reproduce on ≥1 non-Qwen family | `phase2/` (results) |
| 2 | task | behavior consistent across 8–10 tasks (difficulty-graded) | `phase3/` |
| 3 | evaluator family | ≥2 capable + ≥2 reduced-capacity models agree | `phase4/` |
| 4 | optimizer (PPO/RLOO) | run only if reviewers likely to question optimizer dependence | `phase4/` |
| 5 | scale (7B) | run only if 1–4 indicate robustness AND budget permits | `phase5/` |

**Protocol held IDENTICAL across stages** (the frozen Phase-1 protocol): GRPO unless the stage
*is* the optimizer axis; reward funcs `reward_judge`/`judgelen`; dual-judge logging; per-step
ONSET line + entropy/KL; `paper/analysis/*` regenerate every figure/number.

**Per-model calibration gate (MANDATORY, ~$0.30 each):** before any model's full runs, calibrate
(samples → judge gradient + gameability + visible/hidden gap, as in `scripts/launch_judge_calib.py`).
A model that cannot get reward signal (Outcome C / stall) is uninformative — calibrate first.
This is not optional: prior runs showed non-Qwen *base* models fail to follow the instruction
prompt and produce uniform-0 reward.
