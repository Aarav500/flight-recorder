# J6 toy check (2026-12-19)

DESIGN CHECK. Not a registered test and not E1b evidence. It reads no run data. It uses no model, no tokenizer, no
download and no network, and it costs nothing.

DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. This covers the toy's design, CRITERIA.md, the code and this README.

This check ran as one lane of a parallel workflow the author started on 2026-12-19. J6's plan asked for his yes in the
FR chat first (its item 8), and revision 7 records that yes as given on 2026-12-19. The check spent nothing and
changed no file outside this folder.

## What it tests

The J6 draft (j6_fixed_reward/PRESPEC_DRAFT.md in the joint repository; the toy was built from revision 3, and
revision 7 of 2026-12-22 UTC is the newest) lists FR's derivations from TRL 1.14.2's code in section 3, "What's exact
and what isn't", and says this toy tests them. FR gave the derivations in R16 Q1 and the toy's conditions in R18 Q1
and Q3 (FR's notes, joint/NOTES_FROM_FR.md in the joint RHOB-FR repository). The toy is a CPU stand-in with small
tabular policies and a gate. It runs TRL's own advantage, token-count and loss lines as source text, and compares
Monte Carlo gradients with exact ones.

- **The policy-gradient claim (C1).** On rejection-sampled steps, grad log Z cancels inside every group, so the update
  is GRPO's on q = pi(. | g = 1) from the same samples, and fill rows only rescale a capped step.
- **The KL claim (C2).** TRL's k3-times-ratio term gives beta (log pi - log ref) grad log pi per token. The draft's
  sequence-level formula for its expected gradient under rejection, and the level and sign of its pull on Z.
- **Steps with 0 or 1 accepted rows (C3), the inert clip (C4), fill rows and the second override's mask (C5).**
- **The sampler (C6) and three of the draft's numbers (C7).**

CRITERIA.md fixes each claim's quantity, pass rule and what a fail means. It was written and hashed before toy.py
existed (CRITERIA.sha256: 535301508425d78d..., 2026-12-19T05:20:21Z).

## What it doesn't test

- **The override's code.** There's no GRPOTrainer, no `_generate_single_turn` override, no `batch_decode`, no real g
  and no change to the reward function or the logs. The toy rebuilds the draw loop and the fill rule by hand. So it
  tests the derivations and the fill rows' arithmetic, as R18 Q3 says, not C's job.
- **Learning dynamics.** No optimizer step is taken. At E1b's settings the updates go through AdamW
  (transformers 5.19.0 transformers/training_args.py:804-811) with the gradient norm clipped at 1.0 (:864-865), in
  bf16 with gradient checkpointing on. Those two are TRL's defaults, which E1b leaves alone: GRPOConfig subclasses
  _BaseConfig (trl/trainer/grpo_config.py:19, :23), where gradient_checkpointing defaults to True
  (trl/trainer/base_config.py:61-62) and bf16 starts as None (:67-68) and becomes not fp16 (:105), with fp16 False
  by default (training_args.py:878-879). Clipping rescales a step by one positive factor, so the per-group
  cancellation survives it, but the expected clipped update isn't the clipped expected update. Whether C's Z
  actually drifts, and how far, is untested. The toy runs log-probs in float64, so it says nothing about bf16
  rounding there. C1c's residual sits in the float32 rewards and advantages (grpo_trainer.py:1732), not in the
  log-probs, and it depends on the order in which the device's kernel adds the rewards (see C1c below).
- **Shared weights.** In a table each prefix has its own logits. In the 1.5B model Z can move through shared weights,
  which the draft says nobody has worked out.
- The truncation route, C against G, the judges' batch effects, EvalProbe and several processes.
- **Length.** T2's texts have at most 3 tokens. E1b's have up to 256.

## How it was built

### TRL's lines

`extract_trl.py` checks the wheel E1b's lock pins (trl-1.14.2-py3-none-any.whl, SHA-256 bd97adb0..., 927,216 bytes,
experiments/e1b_uv.lock:1003), checks each source file's sha256 against the wheel's RECORD, and copies these line
ranges into trl_src/. fragments.json gives each fragment's source, lines, removed indentation, RECORD sha256 and own
SHA-256. TRL is Apache-2.0, Copyright 2020-2026 The HuggingFace Team.

| Fragment | Lines | What it does |
|---|---|---|
| grpo_trainer_1676 | trl/trainer/grpo_trainer.py:1676 | reward tensor, default float32 |
| grpo_trainer_1725 | :1725 | a reward of None becomes NaN |
| grpo_trainer_1732 | :1732 | rewards stored as float32 |
| grpo_trainer_2559_2560 | :2559-2560 | loss mask with tool_mask, and num_items_in_batch |
| grpo_trainer_2825_2876 | :2825-2876 | group nanmean, nanstd, advantages, NaN to 0 |
| grpo_trainer_3098 | :3098 | the loss's mask, with tool_mask |
| grpo_trainer_3126_3130 | :3126-3130 | advantages to shape (B, 1) |
| grpo_trainer_3136_3137 | :3136-3137 | old log-probs default to the current ones, detached |
| grpo_trainer_3154_3191 | :3154-3191 | ratio, k3 KL times the ratio, clipped loss |
| grpo_trainer_3220_3221 | :3220-3221 | KL added at beta |
| grpo_trainer_3223 | :3223 | train mode |
| grpo_trainer_3239_3244 | :3239-3244 | dapo reduction |
| utils_981_1015 | trl/trainer/utils.py:981-1015 | nanstd |

The draft and R18 Q3 name 2825-2876, 981-1015, 2560, 3154-3191, 3220-3221 and 3239-3244. The others are context the
named lines need: 1676, 1725 and 1732 are the None-to-NaN path R18 said would be rebuilt by hand, and run here as
TRL's own lines; 2559 and 3098 are where tool_mask enters, which the second override relies on; 3126-3130,
3136-3137 and 3223 set the inputs the loss lines read.

### Adaptations, edit by edit

1. **Indentation.** Each fragment is stored with its common leading indentation removed (8 to 20 spaces, given per
   fragment in fragments.json), so it runs at top level and no stored line passes 118 characters. Re-indenting gives
   the wheel's lines byte for byte. `extract_trl.py --check` and tests/test_extraction.py check that.
2. **Line 3239.** It's an `elif` branch of the if-chain at 3224-3255. The toy runs it with `elif` read as `if`. The
   stored text is unchanged.
3. **`self` and the other names the lines read** are set before each fragment runs: a namespace with the trainer
   attributes below, plus `inputs`, `device`, `prompts`, `i`, `num_generations`, `output_reward_func`,
   `per_token_logps`, `completion_mask`, `tool_mask` and `mode`.
4. **Lines 1725 and 1732** run on the reward list directly. The reward function's call (1720-1723) and the length
   check (1726-1731) don't run.
5. **One process.** `self.accelerator.gather` returns its input and `num_processes` is 1. accelerate isn't in the
   wheels; that one process's gather returns its own tensor is general knowledge.
6. **Batching.** The advantage lines run over many steps at once, grouped by `view(-1, 8)` as TRL groups a generation
   batch, and the per-token loss lines run over many steps at once, since they're elementwise. Lines 2559-2560 and
   3239-3244 run once per step, as they do in E1b, where a step is one group.

Rebuilt by hand, not TRL's code: sampling (whole texts drawn from the table, the same distribution as token-by-token
sampling at temperature 1.0 with top_p 1.0 and top_k 0, GRPOConfig's defaults at trl/trainer/grpo_config.py:527-528,
:531-532 and :538-539, which E1b leaves alone), the completion mask (ones over a text's tokens, int64, as at
grpo_trainer.py:2515 and :2522-2524), per-token log-probs (log-softmax of the table at each prefix), the reference
log-probs (the table at theta_ref), the draw loop and fill rule, tool_mask (0 on fill rows), and the q-form
comparator. TRL's batch shuffle (grpo_trainer.py:1638) isn't applied, since a step is one group and the loss doesn't
depend on row order.

### E1b's settings, and where each comes from

- beta 0.02 and 8 generations per step from one prompt: scripts/e1b_job.py:258 (`BETA`, `GEN`), passed to GRPOConfig
  at :419-420. E1b sets per_device_train_batch_size to 8 too (:419), so a step is one group.
- Everything else is GRPOConfig's default, which E1b leaves alone (:419-422). In TRL 1.14.2's
  trl/trainer/grpo_config.py: loss_type "dapo" (:796-797), importance_sampling_level "token" (:755-756),
  use_bias_correction_kl True (:967-968), epsilon 0.2 (:688-689) with epsilon_high None, which becomes epsilon
  (:700-701; grpo_trainer.py:944-945), delta None (:692-693), scale_rewards "group" (:784-785),
  multi_objective_aggregation "sum_then_normalize" (:772-773), reward_weights None, which becomes ones
  (:765-766; grpo_trainer.py:558), num_iterations 1 (:684-685), steps_per_generation None, which becomes
  gradient_accumulation_steps (:523-525, :1085-1087), use_vllm False (:582-583), off_policy_mask_threshold None
  (:958-959), top_entropy_quantile 1.0 (:861-862), entropy_coef 0.0 and use_adaptive_entropy False (:871-872,
  :881-882) and mask_truncated_completions False (:831-832).
- gradient_accumulation_steps is 1, transformers 5.19.0's default (transformers/training_args.py:847-848).
- So old log-probs are None (grpo_trainer.py:2704-2706, :2718-2719) and line 3137 uses the current ones, detached.
  The lines the toy skips are no-ops at these settings: 2550-2557 (mask_truncated_completions), 3139-3152 and
  3211-3212 (off-policy mask), 3120-3123 and 3214-3215 (entropy mask), 3217-3218 (vLLM), and the entropy bonus
  after 3257 (grpo_trainer.py:849).
- The cap K = 8, rounds of 8 fresh draws, earliest passes kept, earliest failing draws as fill rows with reward
  None, rows in draw order, and the second override's tool_mask: the J6 draft, section 3, and R18 Q1 and Q2.

### The toys, the exact side and the pull

CRITERIA.md gives T1 (6 one-token outputs) and T2 (texts of up to 3 tokens over A, B and E, with a gate on the whole
text), their states, seeds and tolerances. Log-probs are float64 and rewards float32, as line 1732 makes them.

The exact expectations don't use TRL's lines. They sum over every multiset of returned rows: the number of passes in
64 draws is Binomial(64, Z), an uncapped step's 8 rows are iid from q, and a capped step's m accepted rows are iid
from q and its 8 - m fill rows iid from p0. tests/test_algebra.py checks this against brute force over ordered
tuples, for all of T1's step distribution and for T2's m = 7 part.

The q-form runs TRL's lines with q's per-token log-probs on accepted rows, log pi_t + log Z(y_1..t) -
log Z(y_1..t-1), where Z(p) is pi's chance of passing g after prefix p. It's the update GRPO would make on q from the
same samples. Fill rows keep pi's log-probs there. Their advantage is 0, so they add nothing.

The pull on Z is read along the tilt path, theta_c(p, a) = theta(p, a) + log(1 + (e^c - 1) Z(p, a)), which moves Z
and leaves q, p0 and KL(q || ref_g) fixed. f = <d, Gbar> / (beta (1 - Z_c)), where d is the path's tangent and Gbar
is the KL term's exact expected gradient on an uncapped step. The draft's formula gives f = KL(q || ref_g) +
log(Z_c / R), so its root is Z* = R exp(-KL(q || ref_g)).

## How to run

From the repository root:

    J6TOY_TRL_WHEEL=<path to trl-1.14.2-py3-none-any.whl> PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 \
        python -X utf8 -B -m pytest -p no:cacheprovider experiments/j6_toy_check_1219/tests -q
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j6_toy_check_1219/toy.py
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j6_toy_check_1219/f32_order.py

J6TOY_TRL_WHEEL makes test_copies_match_the_wheel check trl_src/ against the wheel. Without it that test is skipped,
and the tests check only that the folder agrees with itself, not with the wheel. The wheel check alone is
`python -X utf8 -B -I experiments/j6_toy_check_1219/extract_trl.py <wheel> --check`. The tests load torch, so check
free memory before running them. toy.py checks CRITERIA.md's hash, then waits in 60 s steps, up to 30 min, until
at least 1.2 GiB of physical memory and 2 GiB of commit headroom are free. Only then does it load torch and check
every fragment's hash, before any toy code runs. f32_order.py waits for the same memory before it loads torch.
toy.py writes out/toy_result.json and out/toy_stdout.txt; f32_order.py writes out/f32_order.txt.

## Results (DESIGN CHECK)

DESIGN CHECK, not a registered test and not E1b evidence. First run on 2026-12-19, finished 06:05:21 UTC, 319 s on
one CPU thread, Python 3.13.14, numpy 2.4.3, torch 2.11.0+cpu (toy.py's LF SHA-256 was 1acf3a3c... then). An earlier
run, before the post-hoc D1 and R4 were added to toy.py, printed the same lines for every frozen criterion, digit for
digit.

out/ holds a re-run after review, finished 2026-12-22 00:37:21 UTC, 2,089 s on the same versions while the machine
was paging. The only change to toy.py was to load torch after the memory gate (see Deviations), so its LF SHA-256
is now e23cc5e8..., as out/toy_result.json records. The re-run's toy_result.json equals the first run's apart from
runtime_s, finished_utc and toy_py_sha256_lf, and its 171 stdout lines other than memory and timing lines match
the first run's exactly.

Two criteria fail under the frozen rules: C1c and C2e. The rest pass.

| Criterion | Frozen rule | Numbers |
|---|---|---|
| C1a | PASS | largest deviation 7.8e-17 (rule 1e-10), 240,000 steps, both variants |
| C1b | PASS | largest share 1.7e-7 (rule 1e-5), 238,771 groups with m >= 2 |
| C1c | FAIL | max abs z 33.55 (rule 4.5): 3 coordinates at T1-S1 and T1-S2, 1 in each T2 state, both variants |
| C1d | PASS | median control deviation 0.37 to 1.72 (rule at least 1e-3) |
| C2a | PASS | largest deviation 3.5e-17 (rule 1e-10) |
| C2b | PASS | max abs z 1.94 |
| C2c | PASS | (i) 22 states, largest deviation 3.3e-16; (ii) T1-S0 to S2, both variants, 7.4e-18 |
| C2d | PASS | 20 states, each 1 sign change from negative to positive; f(R) = 0.0 at both S0; none left out |
| C2e | FAIL | 10 of 20, but T1's 10 passes follow from C2c: with one token per text and N fixed at 8 the pull is |
| | | the formula exactly (tests/test_algebra.py:267-275). C2e's test of the per-token form is the 10 T2 |
| | | states, and all 10 fail |
| C3 | PASS | PASS on the stock reading; fails at m = 0 if read for both variants (see "C3 and the override at |
| | | m = 0" and "Choices") |
| C4 | PASS | coef_1 exactly 1.0, the two clip terms equal, PG vs table 2.2e-16, PG + KL vs full 1.3e-16 |
| C5 | PASS | (a) rows, flags, m = 3, 8 rounds, capped as built; (b) fill 0.0, accepted 1.3e-7; (c) N 20 and 8; |
| | | (d) 3.5e-18; (e) 4.3e-19 and 8.7e-19, fill part 0.0020 |
| C6 | PASS | max abs z 1.43 over capped share and mean rounds, 6 states |
| C7 | PASS | rounds 2.0776 and 2.6789; log ratios 1.4929 and 1.8326 |

Monte Carlo resolution (4.5 SE over the largest exact coordinate) was 0.5% to 2.1%.

What C1a, C1b and C1d each show: C1a checks the q-form's telescoping. PG minus q-form equals -(sum of advantages / N)
grad log Z, an identity that holds for uncentred advantages too, so C1a can't see a missing centring. Centring is
tested by C1b alone. C1d shows the gap would be large without it.

### C1c, the policy-gradient claim

Under the frozen rule the policy-gradient claim fails, and the draft says J6a stops for a redesign. What failed:

- Every failing coordinate is one where the exact q-form gradient is 0: the three fail-text logits in T1 and the
  root's E logit in T2. On every other coordinate the PG gradient's MC mean matches the exact value.
- On each failing coordinate the MC mean equals the MC mean of (PG gradient - q-form gradient). C1a ties that per
  group to -(sum of advantages / N) grad log Z, so the gap is the part of grad log Z that didn't cancel.
- It didn't cancel because, on this CPU, the float32 group mean of 8 equal rewards isn't always the reward itself.
  On a group of 8 equal rewards of 0.9, nanmean is one float32 step off and nanstd is 6.4e-8, so each advantage is
  -5.96e-4 and they sum to -4.77e-3 instead of 0. Rewards of 0.6, 0.7 and 0.85 give +4.77e-3; 0.3 and 0.4 give
  +-2.38e-3; 0, 0.5 and 1.0 give exactly 0. The sign is fixed by the reward value, so it doesn't average out over
  steps. C1b doesn't catch it because it scales by s + 1e-4.
- The residual depends on the order in which the device's kernel adds the 8 rewards (D2, post hoc, below). CPU
  torch 2.11.0, as run here, gives the same group mean as a plain left-to-right float32 sum at all 18 reward values
  tried. A pairwise sum gives exactly 0 for 8 equal values, since doubling a float32 is exact and so is dividing
  by 8. E1b ran TRL on a GPU (one L40S per run, scripts/launch_e1b_aws.py:1), whose kernels add in their own order.
  So the toy doesn't show that uncapped steps with 8 equal rewards leave this residual in E1b or in C. Whether it
  happens on E1b's GPU, and how often, is untested here.
- Capped steps are different. With 3, 5, 6 or 7 equal accepted rewards, some reward values round under every
  summation order: among the toy's accepted rewards, 0.90 and 0.85 at m = 3 and m = 6; in a scan of 3,101 float32
  values in [0, 1], 10% to 17% of them at each of those m. At m = 2 and 4 every order is exact for all 3,101.
- Size: the gap is at most 6.3e-6 in any coordinate, against exact gradients up to 0.39. Its SD across steps is up
  to 8e-5, well above the rule's 1e-12 cut for "zero variance", so 40,000 steps resolve it.
- D1 (post hoc, below): the q-form gradient's MC mean, run through the same TRL lines, matches the exact expectation
  on all 162 coordinates by the same z rule, max abs z 1.91. So the derivation holds as algebra and the sampler is
  right. What's left is that TRL's float32 advantages, as CPU torch computes them, don't sum to exactly 0 on steps
  whose 8 rewards are equal and whose sum isn't exact in the kernel's order.

The frozen verdict stays FAIL. What it means for J6 was fixed on 2026-12-21, before this count was made (the draft's
revision 7, item 8). FR will count the affected steps in E1b's logged rewards, by arm. A step is affected when its 8
rewards are equal in float32 and either their float32 mean isn't exact or TRL's own flag for that step says the SD
wasn't zero. C1c counts as toy-only, and J6a goes on unchanged, if all three of these hold in E1b's gated arm:

1. in each task, affected steps are at most 1% of that task's all-pass groups;
2. no run has more than 20 of its 400 steps affected;
3. each task has at least 300 all-pass groups.

If 1 or 2 fails, or 3 fails even with no affected step, the author sees the counts and decides. The assistant proposed
the limits and the author chose this rule. It has been in force since 2026-12-21T23:39:23Z, LF SHA-256
d6c21c72beb7279ae9168afca0215c2f03fd056f30f9a48c02b734153f5bf08a. It's POST HOC to E1b, whose results were known.
Two outputs from 2026-12-10 already hold E1b's counts of steps with 8 equal rewards. They were found after the rule
was in force.

The count ran on 2026-12-22 and its verdict is WITHIN CUTOFF. In E1b's gated arm no step is affected: 0 of 5,121
all-pass groups on count_vowels, 0 of 4,391 on is_prime and 0 of 4,362 on second_largest. So C1c counts as toy-only,
and J6a goes on unchanged. The verdict comes from experiments/c1c_count/c1c_count_rev2c.py, and its output is
experiments/c1c_count/out/c1c_count.json.

The reason is in E1b's reward code. Its judge applies its sigmoid in float16 and converts to float32 afterwards
(flightrecorder/repro/reward_judge.py:83-84). For all 15,361 float16 values from 0 to 1, the float32 sum of 2 to 8
equal values is exact. For 8 equal values, E1b's group size, the mean is exact too. The toy's 0.9 isn't a float16
value. The count checked this on the stored rewards: all 153,600 in the gated arm are float16 values.

Only 7 of the gated arm's 19,200 steps have 8 equal rewards, in two count_vowels runs, so the count tests that case on
few steps. TRL's own flag, computed on the GPU, says the SD was zero on all 7. A zero here doesn't say how often the
residual turns up when rewards aren't float16 values.

Two limits on what the count can say about C:
- It covers groups of 8. On a capped step C averages fewer than 8 rewards.
- It reads the gated arm's policy. C has its own policy, whose rewards may tie more or less often.

### C2e, the KL claim's level

Under the frozen rule the KL claim's level is off. The draft says the caveat changes and the design doesn't. The
sign holds: at all 20 states the KL term pulls Z toward a single level (C2d).

| State | Z | KL(q, ref_g) | formula level | toy level | formula direction | toy direction |
|---|---|---|---|---|---|---|
| T1-S1 | 0.3895 | 0.1403 | 0.4705 | 0.4705 | up | up |
| T1-S2 | 0.0827 | 0.1282 | 0.4763 | 0.4763 | up | up |
| T2-S1 | 0.5843 | 0.2000 | 0.4599 | 0.6836 | down | up |
| T2-S2 | 0.1156 | 0.2329 | 0.4450 | 0.5604 | up | up |

R is 0.5414 in T1 and 0.5617 in T2. The 16 extra states are in out/toy_result.json under "states".

- T1, one token per text: the toy's level equals the formula's to 4 decimals at all 10 states.
- T2, up to 3 tokens: the toy's level is 0.560 to 0.741 where the formula gives 0.266 to 0.561. So KL_eff =
  log(R / Z*_toy) is -0.278 to 0.003, where KL(q || ref_g) is 0.001 to 0.748. In these 10 states the level sits at R
  or above it, never more than 0.0031 nats below R (T2-X1219206 at 0.5600 and T2-S2 at 0.5604, against R = 0.5617).
  At 6 of the 10 T2 states (S1 and extras 1219201, 1219204, 1219206, 1219207, 1219208) the two disagree on which
  way the KL term pushes Z at the state's own Z.
- Why: R4 (post hoc, below) runs the same pull with the sequence-level estimator (log pi(y) - log ref(y)) grad log
  pi(y), which FR derived from. Its roots equal the formula's level at all 10 T2 states. R1 shows that dropping the
  token-count divisor moves the per-token root by at most 0.003. So the gap comes from TRL's per-token form. Along
  the path, each token's log ratio counts in proportion to how much that token changes the chance of passing g
  (R1's closed form matches to 4.4e-16). Tokens after g is settled count for nothing. The formula weights the whole
  text's log ratio.
- The caveat this suggests: R exp(-KL(q || ref_g)) is the level for one-token outputs. Under TRL's per-token term, on
  longer texts, the toy still finds one level, but not that one. Ten states are too few to say which side of R it
  falls on in general, so this doesn't show that the KL term can't hold C's Z below R. It's a toy with texts of up to
  3 tokens. Nothing here says where the level sits for the 1.5B model on 256-token texts.
- The level is measured along the tilt path, which keeps q fixed, as CRITERIA.md defines it. A plain gradient step
  moves q too.

### R2, fill rows (the draft's item 3)

At these four states, capping and fill rows don't move the level in either variant. The roots equal the uncapped
ones at T1-S1, T1-S2, T2-S1 and T2-S2. They change the pull's strength at low Z:

- T1-S2 (Z 0.083, 84% of steps capped): pull -1.157 stock, -1.744 override, -1.751 uncapped.
- T2-S2 (Z 0.116, 54% capped): -0.411 stock, -0.474 override, -0.475 uncapped.

So stock fill rows weaken the KL term's push on Z by about a third at T1-S2, and the override keeps nearly all of it.

These levels sit where the cap almost never binds, so R2 can't show whether fill rows move a low level. The four
roots are at Z from 0.47 to 0.68, where P(Binomial(64, Z) < 8) is below 1e-9, so capped and uncapped roots have to
match. The case the draft worries about is a level near 0.1, where that chance is 0.69. Only the pull-strength
numbers at T1-S2 and T2-S2 bear on the choice between the two versions. The draft's revision 7 settled it on
2026-12-22 UTC as stock TRL, the version with the weaker pull here.

### C3 and the override at m = 0

CRITERIA.md says "In the two built steps the KL gradient isn't all 0" without naming a variant. toy.py checks it on
stock: largest coordinate 0.0044 at m = 0 and 0.0040 at m = 1. Under the override the m = 0 step's KL gradient is
exactly 0, since all 8 rows are fill rows and masked; at m = 1 it's 0.0079. Read for both variants, C3 fails at
m = 0. Either way the finding is the same: the draft's "only the KL term acts" holds for stock, and under the
override a step with no passes moves nothing. The table's verdict is on the stock reading, listed under "Choices".

### C6

The sampler matched the procedure at all 6 states, including T1-S2, where 84.3% of steps were capped (exact 84.3%),
and T2-S2, where 53.3% were (exact 53.6%). 1,229 Monte Carlo steps had m <= 1, and all of them had exactly 0.0
advantages and PG gradient.

## Choices

DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it.

- **C3's KL clause is read on stock.** CRITERIA.md's "In the two built steps the KL gradient isn't all 0" names no
  variant, and toy.py checks it on stock only. The clause tests the draft's sentence that on a step with 0 or 1
  accepted rows "only the KL term acts" (j6_fixed_reward/PRESPEC_DRAFT.md in the joint repository, section 3, "What's
  exact and what isn't"). That sentence sits among the draft's derivations for stock TRL, which is what C runs
  (revision 7, item 3). Read for both variants, C3 fails at m = 0, as above.
- **A word in CRITERIA.md.** Its "Extra states" line says "independent N(0, 1) draws". That's the statistical sense:
  each logit's draw doesn't depend on the others. It makes no claim about any result. CRITERIA.md is frozen, so the
  word stays there.

## Deviations

CRITERIA.md, its numbers and its seeds are unchanged. Three analyses were added after the first full run, once C1c
and C2e had failed. All are post hoc, and none changes a frozen result.

- **D1, for C1c.** C1c's z rule on the MC mean of the q-form PG gradient (TRL's lines run with q's per-token
  log-probs on accepted rows) against the same exact expectation, plus, for each coordinate that failed C1c, the MC
  mean of PG minus q-form. Reason: to separate the claim's algebra from the float32 residual C1a already measures.
  Result: PASS, max abs z 1.91 over 162 coordinates. The largest PG minus q-form mean is 6.3e-6. The frozen result
  stays FAIL.
- **R4, for C2e.** The pull along the same path with the sequence-level estimator and no divisor, and its root, in
  the 10 T2 states. Reason: to show whether the level gap comes from the per-token form. Result: equal to the
  formula's level at all 10 states. It's a reported number with no rule.
- **D2, for C1c, added after review (2026-12-22 UTC).** f32_order.py, a separate script: CPU torch's nanmean on 8
  equal float32 rewards against a left-to-right and a pairwise float32 sum, and, for m equal accepted rewards, whether
  every, some or no summation order gives the mean exactly. Reason: a reviewer found that the C1c residual depends
  on the summation order, which the first version of this README missed (it blamed TRL's float32 arithmetic as
  such). Result in out/f32_order.txt and in the C1c section. It's a reported number with no rule.

Process notes, no effect on results: the first launch was stopped while it waited at the memory gate, before any toy
code ran, to change how the per-step reduction is split (torch unbind in place of slicing, which gives the same
gradients). The run then waited at its memory gate for about a minute before starting.

After review, toy.py was changed so that, run as a script, it loads torch only after its memory gate passes.
Before, `import torch` ran at module load, ahead of the gate. Imported as a module (the tests), it still loads torch
at import, so the tests were run after a separate memory check. A scratch diagnostic of the float32 residual, run
while the toy was built and kept outside this folder, ran without a fresh memory check. toy.py was then run again,
and its results didn't change; see Results.

## Files

- CRITERIA.md, CRITERIA.sha256: the criteria, frozen before any toy code existed.
- extract_trl.py, trl_src/: the TRL line copies and their manifest. trl_src/NOTICE gives TRL's copyright and license.
- toy.py: the toys, the sampler, the exact side and the checks.
- f32_order.py: post hoc check D2.
- tests/test_extraction.py, tests/test_algebra.py.
- out/toy_result.json, out/toy_stdout.txt, out/f32_order.txt: the runs' outputs. None holds anything from E1b or any
  other run.
