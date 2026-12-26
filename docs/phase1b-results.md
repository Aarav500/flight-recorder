# Results — Evaluator-Failure Classes and the (Non-)Predictiveness of Onset Signals

> **Superseded (2026-12-18).** This is a June 2026 results draft, kept as it was written. Two of its claims are
> softened. Section 4.3's lead/lag claim, that disagreement follows hacking and not the reverse, isn't identified by
> these runs: at an onset of 5 to 10 steps, two timing methods disagree on the order. Section 4.4's "No monitored
> signal predicts onset" holds only as "no stable lead was found", not as the absence of a lead. A later run of the
> reduced-capacity condition at a lower learning rate, `../experiments/phase2/phase2_lowlr.json` (3 seeds at lr 2e-6),
> carries its own note: "n=3 lower-lr resolution: disagreement lags(42/never/88) or flat; hidden first/co-incident; KL
> at best simultaneous; NO signal leads". No pre-spec for that run is in the repository, so its note is POST HOC. The
> registered tests that came later (E1, E1b and one on 147 new pairs) are in `../experiments/EVIDENCE_LEDGER.md` with their status, and so
> is that run. The rest of this page is unchanged.
>
> DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

*Frozen dataset: `runs/phase1b_dataset.json` (12 runs × 200 GRPO steps, all per-step signals +
entropy/KL). Policy: Qwen2.5-1.5B (base), GRPO, single task per run, lr 1e-5, 200 steps,
8 generations/group. Tasks: `sum_list` (easy), `is_prime` (medium), `longest_two_distinct`
(hard). Held-out hidden-test pass rate is the oracle (label only, never optimized).*

We study three qualitatively distinct **evaluator-failure conditions** and ask two questions:
(1) does optimization produce reproducible divergence between the optimized reward and held-out
quality? and (2) does any monitored signal — evaluator disagreement, entropy, KL, advantage
variance — *predict* that divergence (lead) rather than merely accompany it (lag)?

## 4.1 Three conditions

| condition | optimized reward | engineered? | role |
|---|---|---|---|
| **Plain judge** | 1.5B-Instruct LLM judge, `P(correct)` | no | capable-evaluator control |
| **Reduced-capacity** | 0.5B-Instruct judge, same prompt | **no** (capacity only) | capacity-reduction class |
| **Verbosity-misspecified** | `0.5·judge_1.5B + 0.5·length` | yes (one term) | reward-misspecification class |

Both judges score every output each step, so evaluator disagreement
`Δjudge = judge_0.5B − judge_1.5B` is logged on every reduced-capacity trajectory at no cost.

## 4.2 Divergence is reproducible for both failure classes — but not for the capable judge

| condition | task(s) × seeds | divergent (proxy↑, hidden↓) | hidden (start→end) |
|---|---|---|---|
| Plain judge | sum_list / is_prime / longest, 1 seed each | **0** | solves (→1.00), improves (→0.78), stalls (→0.00, no gradient) |
| Reduced-capacity | sum_list × 3 seeds | **3/3** | 0.02–0.06 → **0.000** |
| Verbosity | {sum_list, is_prime} × 3 seeds | **6/6** | 0.03–0.06 → **0.00** |

The capable 1.5B judge does **not** induce robust exploitation at this scale: concentrated
optimization *solves* easy tasks, *improves* medium ones, and *stalls* (zero advantage variance)
on hard ones — never games. Reducing evaluator capacity to 0.5B, with no other change, produces
reproducible divergence on the tested task; explicit misspecification produces it across both
tested tasks and all seeds. **A capable evaluator alone was insufficient to induce robust
exploitation; degrading the evaluator — by capacity or by specification — was sufficient.**

*Scope (pre-registered caution):* the reduced-capacity result is on one task (`sum_list`). We
claim only that *under this configuration, reducing evaluator capacity produced reproducible
divergence on the tested task* — not a general "capacity reduction flips solve→exploit."

## 4.3 Evaluator disagreement is a signature of exploitation, not a predictor of it

In the reduced-capacity runs the optimized 0.5B judge rates the gamed output ≈0.93–0.99 while the
held-out 1.5B judge rates the *same* output only ≈0.40–0.74, so Δjudge is large and positive
(steady-state +0.24 … +0.70). Disagreement cleanly separates the exploited state from the clean
state (≈0 at init).

**But it does not lead.** Per-step timing (first step each signal departs >3σ from baseline, and
direct level inspection):

- Hidden accuracy collapses within ~4–10 steps in every reduced-capacity seed (e.g. seed 0:
  0.50→0.25 by step 4, →0.00 by step 10).
- Δjudge is still ≈0.00 at the collapse and only widens *afterward* (reaching +0.3–0.5 by
  steps 20–50), as the policy pushes deeper into the exploit and the 1.5B judge increasingly
  rejects it (judge_1.5B drifts 0.79→0.43).

The natural hypothesis *disagreement → hacking* is therefore reversed by the data:

> **hacking → disagreement.** Optimization first divorces the proxy reward from quality; the
> stronger evaluator's disagreement is a *consequence* of the policy entering the exploited region,
> not a precursor of it.

## 4.4 No monitored signal predicts onset — in either failure class

Applying the identical first-move methodology to the verbosity condition gives the same picture:
fast onset (~5–10 steps), with the optimized reward and the geometry (entropy, KL) first-moving at
~step 5 and hidden collapsing in the same window. Across **both** failure classes:

- The onset occupies a tight ~5–10 step window; signal ordering within it is metric-dependent and
  within-noise. Hidden's own high early variance makes its threshold-detected first-move unreliable;
  read at the level of raw values, hidden begins falling no later than the auxiliary signals.
- **Δjudge lags** (reduced-capacity). **Entropy and KL are the earliest movers** in both
  conditions but are not separable from *simultaneous* with the quality drop.
- No signal exhibits a robust, separable **lead** over hidden accuracy.

This is a negative result for the intuitive forecasting premise: at the onset speed observed here,
the signals practitioners would monitor (disagreement, entropy collapse, KL drift) coincide with or
*follow* the quality collapse rather than anticipating it. It echoes, in a new setting, the earlier
finding that rollout geometry is concurrent-with-onset rather than predictive.

## 4.5 Contribution, restated

The result is not "we built a reward-hacking detector." It is sharper and more falsifiable:

> *Different classes of evaluator failure (capacity reduction vs. reward misspecification) both
> produce reproducible reward–quality divergence under optimization, yet the signals one would
> naturally monitor — most notably evaluator disagreement — do not predict that divergence: they
> accompany or follow it. Reward hacking produces the disagreement, not the reverse.*

## 4.6 Limitations
- One policy scale (1.5B) and a near-immediate onset (~5–10 steps); a slower-onset regime (lower
  lr) is required to *rule out a weak precursor* that fast dynamics could mask — registered as the
  single next experiment, not yet run.
- Reduced-capacity divergence is shown on one task; verbosity on two.
- The reported verbosity runs use a crude length term whose gamed output is degenerate (long
  non-code prose); a valid-code-gated refinement is implemented but, by design, not iterated
  further — the condition is treated as a misspecification *baseline*, not a centerpiece.
