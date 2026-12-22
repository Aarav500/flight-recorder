# External-validity campaign — stage-gated

> **Superseded plan (June 2026).** Two registered experiments later tested the question below, and both primaries are
> clean nulls. E1 gave 2 of 24 hacking runs against 3 of 24 benign runs (one-sided Fisher p 0.8262). E1b gave 10 of 48
> against 5 of 48 (p 0.1303, 90% interval on the difference -0.020 to 0.227). Start with `EVIDENCE_LEDGER.md`. The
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
