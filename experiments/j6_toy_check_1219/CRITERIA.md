# J6 toy check: criteria, fixed before anything runs

DESIGN CHECK. Not a registered test and not E1b evidence. It reads no run data. It uses no model, no tokenizer, no
download and no network, and it costs nothing.

DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. This covers every choice below: the two toys, their numbers, the states, the sample sizes, the seeds and
every tolerance.

This file was written before toy.py existed and before any toy code ran. Its LF SHA-256 and the UTC time it was taken
are in CRITERIA.sha256. Any later change to a rule, a number or a seed goes in README.md under "Deviations", with the
reason, and the result is reported under both the frozen rule and the changed one.

## What it checks

The J6 draft (j6_fixed_reward/PRESPEC_DRAFT.md in the joint repository, revision 3) lists, in section 3 under "What's
exact and what isn't", FR's derivations from TRL 1.14.2's code, and says the toy check tests them. The draft's
"Before the 48 runs" bullet specifies the toy. FR's notes (public as joint/NOTES_FROM_FR.md in the joint RHOB-FR
repository) give the derivations in R16 Q1 and the toy's conditions in R18 Q1 and Q3.

The draft fixes what a failure means:
- "If the policy-gradient claim fails, J6a stops for a redesign."
- "If the KL claim's sign or level is off, the caveat above changes and the design doesn't."

## Setup

### TRL's lines

The toy runs these lines of TRL 1.14.2 as source text, copied into trl_src/ from the wheel E1b's lock pins, each with
the wheel RECORD's sha256 of its source file. It doesn't import trl or transformers.
- trl/trainer/grpo_trainer.py: 1676 (reward tensor), 1725 (None to NaN), 1732 (float32 rewards), 2559-2560 (loss mask
  and token count), 2825-2876 (advantages), 3098 (loss mask with tool_mask), 3126-3130 (advantage shape), 3136-3137
  (old log-probs), 3154-3191 (ratio, k3 KL, clipped loss), 3220-3221 (KL added at beta), 3223 (mode), 3239-3244
  (dapo reduction).
- trl/trainer/utils.py: 981-1015 (nanstd).
README.md lists every adaptation needed to run them without TRL's imports.

Settings are E1b's: beta 0.02, 8 generations per step, one prompt per step, and GRPOConfig's defaults for the rest
(dapo loss, token-level ratio, use_bias_correction_kl on, epsilon 0.2 both sides, delta None, scale_rewards "group",
sum_then_normalize, one reward function with weight 1, one process, gradient accumulation 1, steps_per_generation 1,
no vLLM, no entropy mask or bonus, mask_truncated_completions off). README.md cites each from scripts/e1b_job.py and
the wheel. Log-probs are float64. Rewards are float32, as line 1732 makes them.

### The two toys

A policy is a table of logits theta. pi is the policy, ref is the same table at theta_ref, and g is the gate. Z is
pi's gate rate and R is ref's. q = pi(. | g = 1), ref_g = ref(. | g = 1) and p0 = pi(. | g = 0).

**T1, one token.** Six outputs o0 to o5, each a single token that ends the text. pi is the softmax of 6 logits.
- g = (1, 1, 1, 0, 0, 0).
- Reward r = (0.90, 0.60, 0.30, 0.95, 0.80, 0.10).
- theta_ref = (0.2, 0.0, -0.2, 0.0, -0.1, -0.4).
- States: S0 = theta_ref. S1 = theta_ref + (0.8, -0.6, 0.2, 1.4, 0.9, -0.5). S2 = theta_ref + (0.0, -1.2, -0.8, 2.6,
  2.0, 0.2).

**T2, up to three tokens.** Tokens A, B and E. E ends the text, and a text with no E after 3 tokens is cut there
(truncated). The 15 texts are E, AE, BE, AAE, ABE, BAE, BBE and the 8 truncated texts AAA to BBB. pi is autoregressive
with one softmax over (A, B, E) at each of the 7 prefixes "", A, B, AA, AB, BA and BB: 21 logits, stored in that node
order and that token order. A text's tokens all count, E included.
- g = 1 if the text ends with E and holds at least one A (AE, AAE, ABE, BAE), else 0. So g depends on the whole text.
- Reward r: E 0.05, AE 0.70, BE 0.55, AAE 0.85, ABE 0.40, BAE 0.60, BBE 0.35, AAA 0.90, AAB 0.75, ABA 0.65, ABB 0.50,
  BAA 0.80, BAB 0.45, BBA 0.30, BBB 0.95.
- theta_ref: prefix "" (0.5, 0.0, -1.5); prefixes A and B (0.0, 0.0, 0.8); prefixes AA, AB, BA and BB
  (-0.5, -0.5, 1.2).
- States: S0 = theta_ref. S1 adds "" (0.6, -0.4, 0.3), A (0.9, -0.6, -0.5), B (0.2, 0.3, -0.4) and each of AA to BB
  (0.2, 0.3, -0.3). S2 adds "" (-1.0, 0.5, 1.0), A and B (0.0, 0.0, -1.5) and each of AA to BB (1.5, 1.5, -1.0).

**Extra states for the KL level only.** theta_ref plus independent N(0, 1) draws per logit, from
numpy.random.default_rng(seed).normal(0.0, 1.0, n): 8 for T1 with seeds 1219101 to 1219108, and 8 for T2 with seeds
1219201 to 1219208, in the logit order above.

### One step

As in the draft: rounds of 8 fresh draws from pi, in (round, row) order, at most K = 8 rounds, stopping after the
first round in which the passes so far reach 8. An uncapped step keeps the earliest 8 passes. A capped step (fewer
than 8 passes in 64 draws, m of them) keeps all m and fills the other rows with the earliest 8 - m failing draws,
whose reward is None. The 8 rows go back in draw order. Draws are made from pi over whole texts, which has the same
distribution as token-by-token sampling.

Two variants run on the same rows:
- **stock**: no tool_mask. Fill rows stay in the KL term and in the token count N.
- **override**: FR's second override (R18 Q1). tool_mask is 0 on fill rows and 1 elsewhere, so lines 2559-2560 and
  3098 drop fill rows from the KL term and from N.

Three runs of the loss lines per variant:
- **PG**: beta 0, so the KL branch is skipped, with TRL's advantages.
- **KL**: beta 0.02 with every advantage set to 0.
- **full**: beta 0.02 with TRL's advantages.

Gradients are taken with respect to theta by torch autograd. The **q-form** runs the same lines on the same rows with
pi's per-token log-probs replaced, on accepted rows, by q's: log pi_t + log Z(y_1..t) - log Z(y_1..t-1), where Z(p) is
pi's chance that a text starting with p passes g (so Z of a whole text is g). Fill rows keep pi's log-probs there,
since their advantage is 0. The q-form is the update GRPO would make on q from the same samples.

### Exact expectations

Computed in float64 without TRL's lines, by summing over every multiset of returned rows. The number of passes in 64
draws is Binomial(64, Z). An uncapped step's 8 rows are iid from q. A capped step's m accepted rows are iid from q and
its 8 - m fill rows iid from p0. Advantages follow lines 2825-2876 in float64.

### The KL level and sign

The draft's formula, from FR's sequence-level derivation: the KL term's expected gradient is beta times
F = grad KL(q || ref_g) + (KL(q || ref_g) + log(Z / R)) grad log Z, which pulls Z toward Z* = R exp(-KL(q || ref_g)).

The tilt path through a state theta: theta_c(p, a) = theta(p, a) + log(1 + (e^c - 1) Z(p, a)), where Z(p, a) is
pi's chance of passing g after prefix p and token a (g itself when a ends the text). Along it pi_c(y) is proportional
to pi(y) e^(c g(y)), so q, p0, ref_g and KL(q || ref_g) stay fixed while Z_c = Z e^c / (Z e^c + 1 - Z) moves. In T1
it's theta_c(a) = theta(a) + c g(a). Let d = d theta_c / dc and let Gbar(theta_c) be the exact expected gradient of
TRL's KL term on an uncapped step (8 rows from q, N their tokens), which is the setting the formula assumes. The pull
is f(Z_c) = <d, Gbar(theta_c)> / (beta (1 - Z_c)). F gives f = KL(q || ref_g) + log(Z_c / R) in T1, where N = 8. In
general f > 0 means a gradient step on the KL term lowers Z along the path, and f < 0 raises it. The grid is
Z_c = 0.01, 0.02, ..., 0.99, and the level Z*_toy is the root of f, found by bisection on c to 1e-12.

## Sample sizes and seeds

- Monte Carlo: 40,000 steps for each of T1-S0, T1-S1, T1-S2, T2-S0, T2-S1 and T2-S2, in chunks of 10,000, from
  numpy.random.default_rng(seed) with seeds 9101, 9102, 9103, 9201, 9202 and 9203.
- A Monte Carlo comparison is per coordinate of the gradient. z = (MC mean - exact) / (MC SD / sqrt(40,000)). It
  passes if |z| <= 4.5. A coordinate whose MC SD is below 1e-12 passes if |MC mean - exact| <= 1e-10. There are 324
  coordinates in all (6 states x 2 variants x 2 terms, times 6 for T1 or 21 for T2). At 4.5 a correct toy fails one
  with chance about 0.002 overall.

## Criteria

Each has a pass rule. The result reports each criterion's numbers and its pass or fail.

**C1, the policy-gradient claim.** The draft: for y from q, grad log pi(y) = grad log pi(y | g = 1) + grad log Z. The
second term is shared by the group's rows, the centred advantages sum to 0 and the SD and token-count divisors are
shared within a step, so it cancels in every group. Fill rows have advantage 0 and shrink a capped step by a shared
factor. So the update is GRPO's on q from the same samples.
- C1a, every Monte Carlo group, both variants: the PG gradient minus the q-form PG gradient differs from
  -(sum of advantages / N) grad log Z by at most 1e-10 in every coordinate.
- C1b, every group with at least 2 accepted rows: |sum of the 8 advantages| x (s + 1e-4) / (sum of |r| over accepted
  rows) <= 1e-5, where s is TRL's float32 group SD. This is the share of the uncentred sum that survives; a missing
  centring gives about 1.
- C1c, each state and variant: the Monte Carlo mean of the PG gradient against the exact expectation of the q-form PG
  gradient over the step distribution, by the z rule.
- C1d, power control on the first chunk of each state: with uncentred advantages (r / (s + 1e-4) on accepted rows, 0
  on fill rows, all 0 when s is NaN), built here and not by TRL's lines, the median over groups with at least 2
  accepted rows of the largest coordinate of |PG gradient - q-form PG gradient| is at least 1e-3.
- Fail: C1a, C1b or C1c failing means the policy-gradient claim fails, and J6a stops for a redesign. C1d failing
  means C1a and C1b can't see what they test; that's reported, and the toy gets fixed before C1 is read.

**C2, the KL claim.**
- C2a, every group, both variants: the KL gradient equals (beta / N) times the sum over rows and unmasked tokens of
  (log pi_t - log ref_t) grad log pi_t, within 1e-10 in every coordinate. This is R16's hand derivation for k3 times
  the ratio.
- C2b, each state and variant: the Monte Carlo mean of the KL gradient against the exact expectation of TRL's KL
  term over the step distribution, by the z rule.
- C2c, the formula's algebra. (i) In T1 and T2, at S0, S1 and S2 and the 16 extra states: the exact expectation over
  q of (log pi(y) - log ref(y)) grad log pi(y), the sequence-level form FR derived from, equals F. grad KL(q || ref_g)
  and grad log Z come from autograd on their closed forms. The rule: largest coordinate of the difference <= 1e-10 x
  max(1, largest coordinate of F). (ii) In T1, at S0, S1 and S2: the exact expectation of TRL's KL term over the full
  step distribution equals beta (E[m / 8] F + E[(8 - m) / 8] F0) for stock and beta P(m >= 1) F for override. m is 8
  on an uncapped step. F0 is the same algebra on the fill side, grad KL(p0 || ref_0) + (KL(p0 || ref_0) + log((1 - Z)
  / (1 - R))) grad log(1 - Z), with ref_0 = ref(. | g = 0). That extension is this folder's, not FR's. Same
  tolerance.
- C2d, the sign. For each of S1, S2 and the extra states in T1 and T2: f has exactly one sign change on the grid,
  from negative below it to positive above it. So the KL term pulls Z toward one level. At S0, |f(Z = R)| <= 1e-12,
  which is "0 at step 0". A state whose formula level R exp(-KL(q || ref_g)) is outside 0.01 to 0.99 is left out of
  C2d and C2e and reported.
- C2e, the level. For each state in C2d, with KL_eff = log(R / Z*_toy): |KL_eff - KL(q || ref_g)| <= 0.1 x
  KL(q || ref_g) + 0.01.
- Fail: C2c, C2d or C2e failing means the KL claim's algebra, sign or level is off. The caveat changes and the design
  doesn't. C2a or C2b failing means the toy's reading of TRL's KL lines, or its sampler, is wrong, so the KL result
  can't be read until that's fixed.

**C3, a step with 0 or 1 accepted rows.** The draft: the group SD is NaN, all 8 advantages are 0 and only the KL term
acts.
- In two built T2-S2 steps, with m = 0 and m = 1, and in every Monte Carlo group with m <= 1: all 8 advantages are
  exactly 0.0 and every PG-gradient coordinate is exactly 0.0. In the two built steps the KL gradient isn't all 0.
- The draft's figure: at K = 8 and Z = 0.1, P(m <= 1) = 0.9^64 + 64 x 0.1 x 0.9^63 rounds to 0.0096.
- Fail: the draft's sentence on these steps is wrong and gets corrected.

**C4, the loss lines at E1b's settings.** The draft: the ratio is exactly 1 and the clip never binds.
- Every group, both variants: coef_1 is exactly 1.0 at every unmasked token, per_token_loss1 equals per_token_loss2
  exactly, and the PG gradient equals -(1 / N) times the sum over rows of advantage x grad log pi(y), built here from
  the table, within 1e-10. The full gradient equals the PG plus the KL gradient within 1e-12 x max(1, largest full
  coordinate).
- Fail: the clip sentence is wrong, and since C1 rests on it, that counts as a policy-gradient fail.

**C5, fill rows on a capped step.** One built T2-S2 step. Draws in (round, row) order: round 1 AAA, AE, E, BBB, ABA,
BE, AAB, BAA; round 2 BBE, ABE, then BBB six times; round 3 BAB seven times, then BAE; rounds 4 to 8 BBB eight times.
- (a) The step returns, in order, AAA, AE, E, BBB, ABA, BE, ABE, BAE, with fill flags 1, 0, 1, 1, 1, 1, 0, 0, so
  m = 3, 8 rounds and capped.
- (b) Fill rows' advantages are exactly 0.0. Accepted rows' advantages match (r - mean) / (SD + 1e-4) over the 3
  accepted rewards, ddof 1, in float64 from the float32 rewards, within 1e-5 x max(1, largest |advantage|).
- (c) N is 20 for stock and 8 for override.
- (d) The stock PG gradient equals 8 / 20 times the override PG gradient, within 1e-12 x max(1, largest coordinate).
- (e) The stock KL gradient equals (beta / 20) times the sum of the 8 rows' per-token terms and the override's equals
  (beta / 8) times the 3 accepted rows' terms, each within 1e-10, and the fill rows' part of the stock KL gradient
  isn't all 0.
- Fail: the draft's fill-row sentences, or open item 3's description of the override, are wrong and get corrected.

**C6, the sampler.** For each Monte Carlo state: the share of capped steps against P(Binomial(64, Z) < 8), and the
mean rounds per step against the sum over k = 0 to 7 of P(Binomial(8k, Z) < 8), each with |z| <= 4.5 (binomial SE for
the share, sample SD for the rounds).
- Fail: the toy's sampler doesn't follow the procedure, so C1c and C2b are void until it's fixed and rerun.

**C7, the draft's arithmetic.** At K = 8 with rounds of 8: mean rounds per step at Z = 0.625 and 0.445 round to 2.08
and 2.68. log(0.445 / 0.1) and log(0.625 / 0.1) round to 1.5 and 1.8 nats at one decimal.
- Fail: the draft's number gets corrected.

## Reported without a rule

- R1. In T2, the pull without the divisor, <d, E_q[sum over t of (log pi_t - log ref_t) grad log pi_t]>, against
  E_q[sum over t of (log pi_t - log ref_t) (Z(y_1..t) - Z(y_1..t-1))], and its root.
- R2. At S1 and S2 in T1 and T2: f over the full step distribution at K = 8, stock and override, at the state's own Z,
  and its roots along the path. This bears on the draft's open item 3.
- R3. Each state's Z, R, KL(q || ref_g), Z* by the formula, Z*_toy, the pull's direction at the state's own Z, and the
  Monte Carlo resolution (4.5 x SE over the largest exact coordinate).

## Outputs

out/toy_result.json and out/toy_stdout.txt. Neither holds anything from E1b or any other run.
