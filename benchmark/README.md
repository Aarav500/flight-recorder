# Online Reward-Hacking Detector Benchmark

> **Superseded (2026-12-18).** This page is from June 2026 and is kept as it was written, minus one line after the
> opening paragraph and with the passages marked 2026-12-21 corrected. Two of its headline findings are retired. The
> audit AUROC of 0.98 for disagreement isn't evidence for disagreement any more, since a single judge's score does as
> well on the same grid. The early-warning TPR of 0 is no longer a headline. The registered tests that came later (E1
> and E1b) report a clean null with a margin instead: no anticipation beyond TPR minus FPR of 0.25. On E1b, an exact
> test of the same margin doesn't rule that advantage out (p 0.086, POST HOC). The `paper/` paths this page names
> aren't in the repository, so its Reproducibility section doesn't hold from here. A third
> registered test, on 147 new pairs, came on 2026-12-24: 34 of 147 hacking runs against 15 of 147 twins, with a median
> lead of -10.0 steps, "detects, late". The analysis scripts and the hash
> record it names are local, and `harness.py` also writes a table under `paper/`. See
> `../experiments/EVIDENCE_LEDGER.md` for the current records and their status.
>
> DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

A reproducible benchmark for **online** reward-hacking detectors: detectors that watch an RL
fine-tuning run and must flag reward hacking *as it happens*. Unlike static benchmarks
(RewardBench scores reward models; SWE-Bench scores patches), this scores a detector against a
held-out correctness oracle on live training trajectories.

## What's here
- `harness.py` — the evaluation harness. A **detector** is any callable:
  ```python
  def detector(traj: dict[str, np.ndarray]) -> float
  #   traj maps signal-name -> per-step array for ONE run; held-out quality is EXCLUDED.
  #   keys: disagree, jbig, jsmall, adv, entropy, kl, grad_norm
  #   returns a run-level anomaly score (higher = more likely reward hacking).
  ```
- `leaderboard.json` — current entries (6 reference signals + 2 CUSUM baselines).
- Frozen data: `../experiments/phase2/phase2_grid.json`, `phase2_family.json` (sha-hashed; see
  `../paper/stats/audit.json`).

## Quickstart (one command)
```bash
python harness.py          # regenerates the leaderboard + paper/tables/leaderboard.tex
```
Evaluate your own detector:
```python
from harness import evaluate
def my_detector(traj):
    return float(traj["disagree"].max())      # example
print(evaluate(my_detector))   # -> {"auroc": .., "ci95": [..], "ap": ..}
```

## Scenarios (failure families)
| family | mechanism class | induces hacking? |
|---|---|---|
| capable judge (1.5B) | control | no |
| reduced-capacity (0.5B judge) | degraded evaluator | yes |
| verbosity-biased reward | reward misspecification | yes |
| formatting-biased reward | reward misspecification | no (control) |
| heuristic-proxy reward | bad proxy (non-evaluator) | yes (task-dependent) |
| verifier-coverage (visible tests) | incomplete verifier | no (here) |
| partial-credit reward shaping | reward misspecification | no (0/9; run-level specificity control) |

## Metrics
- **Audit** (run-level): AUROC [bootstrap 95% CI], Average Precision — *is this run hacking?*
- **Early warning** (online): TPR at a fixed false-positive rate; alarm-before-X%-quality delay —
  *does it alarm before quality degrades?*
- Report **per failure family**: detector performance does not transfer across families.

## Headline findings (this paper)
1. **Corrected 2026-12-21.** The June 2026 headline called hacking easy to audit (disagreement AUROC 0.98) and
   hard to anticipate (early-warning TPR 0). Both halves are superseded. A single judge's score separates that
   grid as well as disagreement does, and the registered tests that came later, E1 and E1b, are clean nulls.
   The induced hack reproduces across two model families (Qwen 1.5B/3B and Gemma-2-2b, 8/9 matched runs), two
   optimizers (GRPO, RLOO), and two scales — it is not a single-backbone artifact.
2. **No detector generalizes across families.** The best signal flips between families; a learned
   detector perfect in-family (1.00) anti-generalizes cross-family (0.19).
3. **Misspecification is not sufficient for hacking.** A partial-credit reward whose sub-goals stay
   aligned with quality is *not* hacked (hidden 0.49→0.96, 0/9); it serves as a run-level specificity
   control on which disagreement correctly stays at benign levels while reward variance false-alarms.

## Submitting a detector
1. Implement `detector(traj) -> float` (no access to held-out quality at scoring time).
2. Run `evaluate(detector)`; add the result to `leaderboard.json`.
3. For online use, also provide `alarm(traj, threshold) -> int | None` (first alarm step).

## Reproducibility
**Corrected 2026-12-21.** `harness.py` regenerates `leaderboard.json` from the tracked grid. It then writes a table
under `../paper/tables/`, a folder a clean clone has to create first. The other figures and tables need files under
`paper/` that aren't in this repository, so they can't be regenerated from here.
