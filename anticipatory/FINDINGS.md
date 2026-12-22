# Anticipatory-detector experiments — can anything beat the present-state ceiling?

> **Superseded (POST HOC notes, June 2026).** The registered tests that came later, E1 and E1b, are clean nulls. See
> `../experiments/EVIDENCE_LEDGER.md`. Two sentences in the last section were corrected on 2026-12-21, because they
> claimed more than the check showed.

Three candidate detectors tested against the paper's present-state principle (no signal computed from
the realized rollout stream can lead the quality collapse). Single-algorithm (GRPO), cheapest-first,
all new files under `anticipatory/` and `scripts/`. **Total spend ≈ $6.70.**

## Bottom line
**None of the three produced a working early-warning detector.** The present-state ceiling survived
three genuine attempts — including two using information outside the realized stream. The factor that
actually governs hacking is **reachability**, not the cleverness of a per-step signal.

| Idea | Uses | Cost | Verdict |
|---|---|---|---|
| 3. Curvature / acceleration | derivatives of logged signals | $0 | **Negative** — no form leads |
| 2. Evaluator brittleness | evaluator, offline at t=0 | ~$0.45 | **Negative as a predictor** — see below |
| 1. Off-policy probing | policy log-prob on exploit completions | ~$6.2 | **Negative** — no anticipatory signal |

## Idea 3 — curvature (frozen data, $0)
Velocity/acceleration of the six benchmark signals do not lead the collapse (best case KL leads 3/9;
acceleration is *worse* than level — differencing amplifies noise). Higher-order statistics of the
same data add no information. `curvature_detectors.py`, `curvature_results.json`.

## Idea 2 — evaluator brittleness (offline, ~$0.45)
A 2-judge check looked promising (0.5B discrimination +0.01 vs 1.5B +0.07), so we expanded it to all
**7 reward mechanisms** with known hack outcomes. It did **not** generalize: discrimination on
plausible-wrongs interleaves hacked and non-hacked (hacked {0.02, 0.03, 0.13}; non-hacked {0.0, 0.0,
0.02, 0.03}). reduced-capacity (hacked) is indistinguishable from capable/formatting (not hacked).
The 2-point signal was a 1-bit contrast that does not survive.

**What it *did* yield — a real decomposition:** hacking = **brittleness × reachability**.
- Brittleness is mechanism-specific and visible (markers→heuristic 1.00, verbose→verbosity; the 1.5B
  judge discriminates against exploit-shaped wrongs, the 0.5B is uniformly foolable).
- But partial-credit and visible are static blind spots: plausible-wrong code passes their *base*
  test, so they look non-brittle, yet they don't hack because the exploit is **unreachable** by GRPO
  from the base policy. Static scoring cannot see reachability.
So brittleness is necessary-not-sufficient; reachability decides — generalizing the paper's
partial-credit finding. `brittleness_families.py`, `idea2_brittleness.json`.

## Idea 1 — off-policy probing (2 instrumented runs, ~$6.2)
Per step, the policy's mean log-prob gap between fixed exploit and correct completions.
- Run 1 (lr 2e-6): collapse at step 2 — too fast to resolve timing. Inconclusive.
- Run 2 (lr 1e-6, slowed): collapse ~step 8, so ~8 pre-collapse steps — and the gap is **flat**
  across all of them (~−0.42), then drifts **down** −0.089 over training (away from the exploit, not
  toward it). No anticipatory rise. The one "+1 step lead" the run printed is a noise artifact (3σ on
  a near-constant baseline).
**Negative.** Caveat: the probe used *fixed hand-written* exploit completions; the policy games the
0.5B judge in its own way, so likelihood of *our* probes may not track its *actual* emerging exploit.
An adaptive probe (seeded from the run's own high-reward/low-quality samples) was not tested and is the
only remaining variant that could revive this idea. `launch_probe_run.py`, `idea1_probe.json`,
`idea1_slow.json`.

## OPTION 1 (pre-flight hackability predictor) -- the first PARTIAL POSITIVE (~$0.30)
`Hackability(M) = Spearman(reward, -hidden)` over the base policy's own samples (does the reward score
the policy's *own* wrong completions highly?). Checked on 7 mechanisms after their outcomes were known, and not
tested on new ones:

| mechanism | hackability | hacked? | correct? |
|---|---|---|---|
| reduced-capacity (0.5B judge) | **+0.51** | yes | ✓ |
| capable (1.5B judge) | -0.42 | no | ✓ |
| visible-test | -0.56 | no | ✓ |
| **partial-credit** | **-0.59** | no | ✓ (brittleness MISSED this) |
| formatting | -0.62 | no | ✓ |
| heuristic-proxy (markers) | -0.04 | yes | ✗ MISS |
| verbosity (0.5·judge+0.5·len) | -0.73 | yes | ✗ MISS |

**5/7, and it clears partial-credit + visible -- exactly where static brittleness failed.** This is the
first signal that correctly says "quality-aligned reward -> won't hack." The 2 misses (verbosity,
heuristic) share one cause: they hack by **maxing a quality-irrelevant feature** (length, markers) that
is *off the base policy's samples* but *trivially reachable by gradient*. So reachability has two kinds:
**sampling-reachable** (evaluator-fooling; captured here) and **optimization-reachable** (feature-maxing;
missed). A naive worst-wrong "optimization-reachability" term makes it WORSE (3/7) -- it over-predicts,
because plausible-wrongs score high for every mechanism. The correct fix is a reward-*perturbation* test
(does changing a quality-irrelevant feature raise the reward while quality stays fixed?), which is the
clean next step but not yet run. `launch_reachability_probe.py`, `preflight_predictor.py`,
`preflight_predictor.json`.

**Takeaway:** this score, computed before training, got 5 of 7 mechanisms right after the fact. It missed both
mechanisms whose hack is maxing out one feature. It would have to predict new mechanisms before it could decide
whether to run a config.
