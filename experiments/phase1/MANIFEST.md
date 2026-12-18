# Phase 1 — FROZEN (do not modify)

**Frozen:** 2026-06-26. This snapshot is immutable; all later stages write to `experiments/phaseN/`.

- **Dataset:** `phase1b_dataset.json` — sha256 `db6c65f3a1ceec1f28abb19896f81dbb078e583c366f6e8b8778ef72212018d1` (338,809 bytes)
- **Source of record:** `runs/phase1b_dataset.json` (identical copy).
- **Analysis (frozen):** `paper/analysis/{_common,audit,stats,figures,tables}.py`
- **Figures/tables/stats/appendices (frozen):** `paper/{figures,tables,stats,appendix}/`
- **Paper (frozen):** `paper/neurips_paper.{tex,pdf}`

## Contents (12 runs × 200 GRPO steps, Qwen2.5-1.5B, lr 1e-5)
| condition | task(s) × seeds | job ids |
|---|---|---|
| plain_judge (1.5B) | sum_list, is_prime, longest × 1 seed | 6a3e77eb, 6a3e8039, 6a3e803c |
| reduced_capacity (0.5B) | sum_list × 3 | 6a3ea87b, 6a3ea87f, 6a3ea884 |
| verbosity | sum_list × 3, is_prime × 3 | 6a3e8ee7, 6a3e9710, 6a3e9713, 6a3e9717, 6a3e971a, 6a3e971d |

## Headline results (frozen, do not restate more strongly)
- Reproducible divergence: reduced_capacity 3/3, verbosity 6/6, final hidden 0.000 (SD 0.000).
- Disagreement is a steady-state **signature** of exploitation (Δjudge +0.2…+0.55).
- Lead/lag **indeterminate** at ~5–10 step onset (timing estimators disagree). No demonstrated precursor.
- Control is n=1 per task (descriptive only).
