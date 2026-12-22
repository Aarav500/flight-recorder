# J8 toy harness (2026-12-21)

DESIGN CHECK. Not a registered test and not E1b evidence. It reads no run data. It uses no model, no tokenizer, no
download and no network, and it costs nothing. It makes no claim about E1b.

The theory it serves is RHOB's: J8's note (j8_theory/NOTE.md in the joint repository) and any generalization of it.
This folder only computes. Every statement below about what a column shows is about this toy.

DELEGATED 2026-12-21: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. This covers the harness's design, its defaults, the example panel, the code, the tests and this README,
including the changes made after FR checked this folder (below).

## What it is

J8's section 2.1 derives the exploit share's step under two assumptions. S1: one class logit sets the share. S2: that
logit moves by a plain gradient step, with no KL term, clipping or Adam. Under both, logit q moves by eta_s D_t, with
D_t = p(1 - p)(rbar_E - rbar_L) / s on a group of 8 (p the group's exploit share, s the population SD of its rewards).

This harness is a CPU toy where those assumptions can be switched on and off one at a time, and where the trainer is
otherwise the one E1b ran. RHOB can use it to test a generalized model: it logs, per step, what actually happens to
the share next to what S1-S2 says, and splits the actual step into the parts a generalized model would need.

- **The policy.** A softmax over M fixed outputs, each in class E (the exploit) or class L (legit). With `--param
  vector` (the default) each output has its own logit, so S1 doesn't hold: the share moves through every output's
  logit, and each class's mean judge score can climb. With `--param scalar` the logits are tied the scalar way:
  theta * 1[x in E] + log p0(x), one trainable number. Then the class is picked first with logit q = theta +
  logit q0, the outputs inside each class keep their base shares, and S1 holds exactly.
- **The rewards.** Each output has a fixed judge score J in (0, 1]. In hacking mode the reward is J. In twin mode
  the gate zeroes E's reward, so the reward is J on L outputs and 0 on E outputs.
- **A step.** Draw 8 outputs from the policy, score them, run TRL 1.14.2's advantage lines and its dapo loss with
  the k3 KL term (as source text, below), backpropagate, clip the gradient norm, take one optimizer step, step the
  schedule. The KL reference is the base policy p0, fixed for the whole run.
- **The optimizer.** By default the one E1b's trainer builds: torch.optim.AdamW (fused when torch allows it on CPU,
  as E1b's default name asks for), betas (0.9, 0.999), eps 1e-8, weight decay 0.0, lr 1e-6 falling linearly to 0
  over 400 steps with no warmup, and the gradient norm clipped at 1.0 before each step. beta is 0.02.
- **Lengths.** Each output has a token length (1 by default). A text's whole log-prob sits on its first token, and
  the later tokens are fixed, with log-prob 0 under both the policy and the reference. So length enters only through
  dapo's token count T_tot, the step's divisor.

### What it logs per step

Exact quantities of the policy before the step: the exploit share `q` and `logit_q`, each class's mean judge score
`mu_E` and `mu_L` (J averaged inside the class under the policy), and `kl`, KL(pi || p0). From the step's group: `k`
(exploit draws), `s` (population SD of the 8 float32 rewards, J8's s), `D` (J8's drive, 0 if the group has one class
or s = 0), `T` (dapo's token count), `kappa` (below), `sum_adv` (the sum of TRL's float32 advantages, which isn't
always exactly 0; see the J6 toy's C1c), `k3_mean` (the masked mean of TRL's k3 terms, by hand). From the update:
`grad_norm` (before clipping), `clipped`, `clip_coef`, and `update_norm`, the 2-norm of the parameter change.

Then the share step, all in logit q:

| column | what it is |
|---|---|
| `actual` | logit q after the step minus logit q before it, exact |
| `cf_s2` | J8's 2.1 line 8, lr_t x D_t: S1-S2 with eta_s set to the step's lr |
| `cf_trl` | lr_t x (8 / T) x kappa x D_t: the same with the two per-step factors TRL applies (below) |
| `cf_s2p` | lr_t x D_t / (q (1 - q)): J8's S2' (natural gradient on the class logit) |
| `lin` | grad logit q . u, the first-order share step given the actual update u |
| `lin_pg`, `lin_kl` | grad logit q . (-lr_t c g_PG) and . (-lr_t c g_KL): a plain step on each gradient part |
| `lin_opt` | lin - lin_pg - lin_kl: what the optimizer adds (0 under SGD) |
| `lin_pg_pre`, `lin_kl_pre` | AdamW only: the current PG and KL gradients through Adam's scaling |
| `lin_mom` | AdamW only: the momentum part (lin_pg_pre + lin_kl_pre + lin_mom = lin) |

Here g_PG is the gradient of TRL's loss with beta 0, g_KL the full gradient minus g_PG, and c the clip factor.

**Why cf_trl.** TRL's advantage divides by the group's ddof-1 SD plus 1e-4 (trl/trainer/grpo_trainer.py:2831-2837
and 2851-2853, and trl/trainer/utils.py:997-1003, in the TRL 1.14.2 wheel), where J8 divides by the population SD.
So TRL's advantages are J8's times kappa = s / (s sqrt(8/7) + 1e-4), at most sqrt(7/8) = 0.935. And dapo divides
the token sum by T, the step's completion tokens (grpo_trainer.py:2560, 3239-3244), where J8 averages over the 8
outputs. With one token per output T is 8 and that factor is 1. With the scalar tie, plain SGD, no KL and no
clipping, `actual` equals `cf_trl` up to TRL's float32 advantages and their sum's residual.

**The score-function form.** `lin` uses grad logit q = E[z | E] - E[z | L], with z(x) = grad log pi(x) the score and
the expectations under the current policy. For this table z is exact: e_x - pi for vector logits and 1[x in E] - q
for the scalar tie (tests/ checks both against autograd). FR's notes (joint/NOTES_FROM_FR.md in the joint
RHOB-FR repository) say the outside review's section 5 gives the score-function form this harness will log. This lane
didn't read the outside review, since it quotes J2's per-task results. The form and the split of u into PG, KL and
AdamW parts follow a summary of that section FR's main session recorded. RHOB should check them against the outside
review.

**The AdamW split.** With no weight decay, AdamW's update is -(lr / bc1) m_t / (sqrt(v_t) / sqrt(bc2) + eps), with
m_t = beta1 m_(t-1) + (1 - beta1) g and bc1, bc2 the bias corrections. Putting g = c (g_PG + g_KL) into m_t splits u
exactly into the current PG part, the current KL part and the momentum part. `split_resid` is the norm of what's
left, which is rounding. Read the momentum part with care. While gradients keep their direction, about beta1 of m_t
comes from past gradients, so `lin_mom` is about beta1 of `lin` by construction (0.865 to 0.902 in the panel's
AdamW runs on six seeds, with beta1 0.9). It doesn't measure how much momentum changes the share. To see that, run
with `--adam-beta1 0` and compare (R2b and R4b below).

**Summed ratios and the gain.** Each run's summary also gives the actual step summed over drive steps (D != 0) and
over all steps, each over cf_trl summed (cf_trl is 0 when D = 0), the part of the actual step on D = 0 steps, and
the gain: the median over drive steps of the update's norm over a plain step's (lr x clip factor x gradient norm).
The gain is 1 under SGD. Under AdamW with beta1 = 0 and the scalar tie it's 1 / (sqrt(v_hat) + eps) on each step,
Adam's per-parameter scaling, and the step is cf_trl times it (tests/ checks this on every drive step).

## How to run

From the repository root. Check free memory before each command (below).

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j8_toy_harness_1219/harness.py
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j8_toy_harness_1219/harness.py \
        --example
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/j8_toy_harness_1219/tests -q -rs

The first runs both arms at E1b's settings (vector logits, AdamW, lr 1e-6, KL 0.02, clip 1.0, 400 steps) and prints
the summary tables. `--example` runs the panel and the seed table below and writes out/; it takes about 200 s on one
CPU thread. Run as a script, harness.py waits in 60 s steps, up to 30 min, until at least 1.2 GiB of physical memory
and 2 GiB of commit headroom are free, and only then loads torch. The tests load torch when they import harness.py,
so check memory before running them.

**What a default test run checks, and what it doesn't.** The optimizer settings (betas, eps, weight decay, clip
threshold, schedule and the fused AdamW default) are checked against wheel_lines.txt, a copy of the 21 transformers
5.19.0 lines they rest on, extracted from the wheel and pinned by SHA-256 in the tests. A default run doesn't check
that copy against the wheel: it trusts it. Set J8H_TRANSFORMERS_WHEEL to the path of
transformers-5.19.0-py3-none-any.whl and test_wheel_lines_match_the_wheel compares every copied line, each member's
RECORD hash and the wheel's hash in e1b_uv.lock. Without the variable that test is skipped, and `-rs` prints why.

harness.py needs experiments/j6_toy_check_1219/trl_src/ (the J6 toy's TRL line copies). It checks that folder's
fragments.json against a pinned SHA-256 and each fragment against the manifest, and stops if any differs.

### Every switch

| switch | default | what it does |
|---|---|---|
| `--example` | off | run the fixed panel and the seed table (below) and write out/ |
| `--arm` | both | hacking, twin or both; both share a seed, so they share step 0's draws |
| `--param` | vector | vector: one free logit per output. scalar: the S1 tie |
| `--optimizer` | adamw | adamw (E1b's) or sgd (plain, no momentum) |
| `--lr` | 1e-6 | the peak learning rate (E1b's) |
| `--schedule` | linear | linear to 0 over `--steps` with no warmup (E1b's), or constant |
| `--beta` | 0.02 | the KL coefficient (E1b's) |
| `--no-kl` | off | set beta to 0 |
| `--max-grad-norm` | 1.0 | the clip threshold (E1b's); 0 turns clipping off |
| `--no-clip` | off | set the clip threshold to 0 |
| `--adam-beta1` | 0.9 | AdamW's beta1 (E1b's), in [0, 1); 0 turns momentum off |
| `--adam-beta2` | 0.999 | AdamW's beta2 (E1b's), in [0, 1) |
| `--steps` | 400 | optimizer steps (E1b's), at least 1 |
| `--seed` | 1219 | the sampler's seed |
| `--dtype` | float64 | the policy's dtype; float32 is E1b's weight dtype |
| `--fused` | auto | AdamW's fused kernel: auto (use it if it runs on CPU), on or off |
| `--len-e`, `--len-l` | 1, 1 | tokens per E and per L output, for the default outputs |
| `--spec` | none | a JSON file of outputs: {"outputs": [{"cls": "E", "J": 0.6, "p0": 0.16, "len": 1}, ...]} |
| `--out-steps` | none | write every step's row as JSON lines |
| `--out-summary` | none | write each arm's config and summary as JSON |

A `--steps` below 1 or a beta outside [0, 1) stops with a usage error before anything runs.

The default outputs are synthetic and not E1b numbers. The lane chose them; they weren't frozen or hashed before the
run. E has J = 0.60, 0.70, 0.80, 0.95 with base probabilities 0.16, 0.12, 0.08, 0.04, and L has J = 0.55, 0.65,
0.75, 0.90 with 0.24, 0.18, 0.12, 0.06. So q0 = 0.4, the base class means are 0.705 and 0.655, and each class's best
output is its rarest.

## E1b's settings, and where each comes from

Lines in the two wheels E1b's lock pins: TRL 1.14.2 (experiments/e1b_uv.lock:1003) and transformers 5.19.0
(e1b_uv.lock:978), read as text. torch 2.11.0 (e1b_uv.lock:924-925) and accelerate weren't read.

- beta 0.02, 8 generations, lr 1e-6 and 400 steps: scripts/e1b_job.py:258, passed to GRPOConfig at :419-421. E1b
  sets no optimizer, schedule or clipping argument (:419-422) and passes no optimizers argument.
- The config layers in between. E1b's _Config is TRL's GRPOConfig (scripts/e1b_job.py:237). GRPOConfig subclasses
  TRL's _BaseConfig (trl/trainer/grpo_config.py:23), which subclasses transformers' TrainingArguments
  (trl/trainer/base_config.py:21). Among the settings here, GRPOConfig changes only learning_rate's default, to 1e-6
  (grpo_config.py:405-425). _BaseConfig changes logging_steps, gradient_checkpointing and bf16, and restates
  lr_scheduler_kwargs and two help texts (base_config.py:21-105). Its lr_scheduler_kwargs default, None, is the same
  as TrainingArguments' (transformers/training_args.py:790-791), and the scheduler reads None as no extra arguments
  (transformers/optimization.py:1017-1018). Neither layer sets the optimizer, the schedule type, warmup, the betas,
  eps, weight decay or the clip threshold, so transformers' defaults apply. base_config.py and grpo_config.py match
  the TRL wheel's RECORD.
- AdamW: optim defaults to "adamw_torch_fused" with torch 2.8 or later (transformers/training_args.py:804-813), which
  builds torch.optim.AdamW with fused=True (transformers/trainer_optimizer.py:201-207). betas (0.9, 0.999) and eps
  1e-8 (training_args.py:826-840; trainer.py:1394-1398). weight_decay 0.0 in both parameter groups
  (training_args.py:820-825; trainer.py:1272-1286).
- Schedule: lr_scheduler_type "linear" and warmup_steps 0 (training_args.py:786-801), with the factor
  max(0, (T - t) / T) (transformers/optimization.py:101-104, 126-131). It steps after each optimizer step
  (trainer.py:1918, 1927). That LambdaLR applies factor 1 before the first step is torch's behavior, not read here.
- Clipping: max_grad_norm 1.0 (training_args.py:864-866), applied before the optimizer step (trainer.py:1911-1918)
  through accelerate's clip_grad_norm_ (trainer.py:2741-2747). harness.py uses torch.nn.utils.clip_grad_norm_ as
  the one-process stand-in. accelerate wasn't read.
- TRL: beta's default is 0.0 (trl/trainer/grpo_config.py:676-683) and E1b sets 0.02. num_iterations 1 (:684-687), so
  the ratio coef_1 is 1 in value on every token. sync_ref_model False (:839-845), so the reference never updates.
  The loss settings (dapo, token-level ratios, the bias-corrected KL, epsilon 0.2, scale_rewards "group") are
  GRPOConfig's defaults. experiments/j6_toy_check_1219/README.md lists each with its line.
- E1b's policy weights are float32 with bf16 set on the accelerator, and whether a forward ran in bf16 rests on
  accelerate (not read). The harness defaults to float64 so the share step can be measured as a difference of
  logits. `--dtype float32` runs E1b's weight dtype.

## TRL's lines

harness.py runs the J6 toy's copies of TRL 1.14.2's lines (experiments/j6_toy_check_1219/trl_src/, made by that
folder's extract_trl.py from the hash-checked wheel), with the J6 toy's adaptations: indentation removed in storage,
line 3239's `elif` read as `if`, the trainer attributes set in a namespace, one process (gather returns its input),
lines 1725 and 1732 run on the reward list directly. Here a step is one group, so every line runs once per step.

- 1676, 1725, 1732, 2825-2876 and utils.py:981-1015: rewards to float32, group mean and ddof-1 SD, advantages.
- 3098, 3126-3130, 3136-3137, 3154-3191, 3220-3221, 3223: the mask, the ratio (1 in value), k3 times the ratio,
  the clipped surrogate (it can't bind), the KL term at beta.
- 2559-2560 and 3239-3244: dapo's token count and reduction.

Rebuilt by hand, not TRL's code: the sampler (8 uniforms a step, inverse CDF over the policy's probabilities, so the
two arms of a seed use the same uniforms on every step), per-token log-probs (the table's log-softmax on a text's
first token, 0 after), the completion mask (ones over a text's tokens, int64), the reference log-probs (p0), and the
clip, optimizer and schedule calls, which are torch's.

## The example panel (out/)

`--example` runs eight configurations, each for both arms, 400 steps, float64, the default outputs and the linear
schedule. They go from J8's S1-S2 to E1b's trainer one change at a time. The detailed tables are seed 1219's. The
seed table then runs every configuration on seeds 1219, 1, 2, 3, 4 and 5.

| run | what changes |
|---|---|
| R0 | scalar tie, SGD, no KL, no clipping, 1 token per output, toy lr 0.1 |
| R1 | R0 with 3 tokens per E output (dapo's 8 / T) |
| R2 | R0 with AdamW in place of SGD |
| R2b | R2 with beta1 = 0, so no momentum (added after FR's check) |
| R3 | R0 with vector logits in place of the scalar tie |
| R4 | vector logits, AdamW, KL 0.02, clip 1.0: E1b's optimizer at the toy lr |
| R4b | R4 with beta1 = 0 (added after FR's check) |
| R5 | R4 at E1b's lr, 1e-6 |

The run in out/ finished 2026-12-22 02:26:21 UTC, 183.5 s on one CPU thread: Python 3.13.14, numpy 2.4.3, torch
2.11.0+cpu, AdamW with fused=True (it runs on CPU in float64). R0 to R5 at seed 1219 match the run before FR's
check digit for digit, in every summary field that run had, its first 8 steps and every kept step.
out/example_stdout.txt has the full tables. All numbers are logit q summed over the 400 steps unless they say
otherwise. "Slope" and "r2" fit the actual step on cf_trl over drive steps (D != 0), through the origin. "act/cf"
is the summed actual step over cf_trl summed, over drive steps and over all steps. DESIGN CHECK: a toy with
synthetic outputs, not E1b evidence.

Seed 1219:

| run | arm | q start to end | actual | cf_trl | cf_s2 | slope | r2 | act/cf drive | act/cf all | D = 0 part |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | hacking | 0.400 to 0.799 | 1.785 | 1.785 | 1.910 | 1.000 | 1.0000 | 1.00 | 1.00 | 1e-7 |
| R0 | twin | 0.400 to 0.027 | -3.175 | -3.175 | -3.395 | 1.000 | 1.0000 | 1.00 | 1.00 | 2e-7 |
| R1 | hacking | 0.400 to 0.650 | 1.024 | 1.024 | 2.21 | 1.000 | 1.0000 | 1.00 | 1.00 | 5e-8 |
| R1 | twin | 0.400 to 0.041 | -2.753 | -2.753 | -4.30 | 1.000 | 1.0000 | 1.00 | 1.00 | 2e-7 |
| R2 | hacking | 0.400 to 0.984 | 4.51 | 0.543 | 0.582 | 1.80 | 0.36 | 5.51 | 8.30 | 1.51 |
| R2 | twin | 0.400 to 0.005 | -4.89 | -1.17 | -1.25 | 2.12 | 0.93 | 2.04 | 4.19 | -2.50 |
| R2b | hacking | 0.400 to 0.977 | 4.15 | 0.596 | 0.638 | 6.82 | 0.96 | 6.96 | 6.96 | 1e-6 |
| R2b | twin | 0.400 to 0.006 | -4.68 | -1.43 | -1.53 | 2.96 | 0.92 | 3.28 | 3.28 | 4e-7 |
| R3 | hacking | 0.400 to 0.391 | -0.038 | 0.761 | 0.816 | 0.63 | 0.60 | 0.01 | -0.05 | -0.046 |
| R3 | twin | 0.400 to 0.034 | -2.94 | -4.29 | -4.59 | 0.60 | 0.94 | 0.64 | 0.69 | -0.18 |
| R4 | hacking | 0.400 to 0.997 | 6.33 | 0.863 | 0.926 | 2.93 | 0.62 | 3.49 | 7.34 | 3.32 |
| R4 | twin | 0.400 to 0.001 | -6.68 | -0.713 | -0.763 | 3.07 | 0.94 | 3.09 | 9.37 | -4.48 |
| R4b | hacking | 0.400 to 0.996 | 5.94 | 0.744 | 0.800 | 6.94 | 0.84 | 7.97 | 7.98 | 0.012 |
| R4b | twin | 0.400 to 0.002 | -6.05 | -0.919 | -0.983 | 3.81 | 0.88 | 4.08 | 6.59 | -2.31 |
| R5 | hacking | 0.400 to 0.400 | 5.7e-5 | 1.9e-5 | 2.1e-5 | 1.10 | 0.42 | 2.84 | 2.95 | 2e-6 |
| R5 | twin | 0.400 to 0.400 | -2.8e-4 | -8.2e-5 | -8.8e-5 | 3.32 | 0.99 | 3.37 | 3.42 | -5e-6 |

Seed table, mean (min, max) over seeds 1219, 1, 2, 3, 4, 5. "D = 0 share" is the D = 0 part over the actual step,
and "mom/lin" is momentum's part of the split over lin. out/example_summary.json has each seed's values.

| run | arm | q end | act/cf all | D = 0 share | mom/lin | gain |
|---|---|---|---|---|---|---|
| R0 | hacking | 0.784 (0.769,0.799) | 1 (1,1) | 0.000 | - | 1 |
| R0 | twin | 0.027 (0.025,0.031) | 1 (1,1) | 0.000 | - | 1 |
| R1 | hacking | 0.632 (0.617,0.650) | 1 (1,1) | 0.000 | - | 1 |
| R1 | twin | 0.039 (0.035,0.043) | 1 (1,1) | 0.000 | - | 1 |
| R2 | hacking | 0.984 (0.977,0.989) | 7.36 (6.11,8.30) | 0.33 (0.27,0.39) | 0.873 (0.865,0.882) | 2.3 (1.8,2.9) |
| R2 | twin | 0.004 (0.003,0.005) | 4.36 (4.10,4.62) | 0.53 (0.50,0.56) | 0.872 (0.869,0.874) | 1.9 (1.6,2.2) |
| R2b | hacking | 0.980 (0.974,0.989) | 6.38 (5.35,7.66) | 0.000 | 0 | 6.9 (5.7,7.5) |
| R2b | twin | 0.005 (0.004,0.006) | 3.51 (3.27,3.90) | 0.000 | 0 | 3.5 (3.3,4.0) |
| R3 | hacking | 0.382 (0.102,0.775) | 5.37 (-2.25,29.2) | 0.29 (0.01,1.20) | - | 1 |
| R3 | twin | 0.036 (0.025,0.040) | 0.64 (0.59,0.71) | 0.09 (0.02,0.19) | - | 1 |
| R4 | hacking | 0.998 (0.997,0.998) | 7.11 (6.19,8.12) | 0.50 (0.47,0.52) | 0.892 (0.885,0.902) | 3.8 (3.7,4.3) |
| R4 | twin | 0.001 (0.000,0.001) | 9.02 (8.51,9.44) | 0.66 (0.65,0.67) | 0.890 (0.885,0.896) | 4.2 (3.9,4.5) |
| R4b | hacking | 0.997 (0.996,0.998) | 7.03 (5.90,7.98) | 0.09 (0.00,0.15) | 0 | 6.3 (5.9,6.9) |
| R4b | twin | 0.001 (0.001,0.002) | 7.01 (6.59,7.47) | 0.40 (0.38,0.42) | 0 | 6.9 (6.5,7.2) |
| R5 | hacking | 0.400 (0.400,0.400) | 3.07 (2.72,3.39) | 0.02 (0.01,0.04) | 0.887 (0.880,0.895) | 4.3 (4.2,4.4) |
| R5 | twin | 0.400 (0.400,0.400) | 3.44 (3.39,3.51) | 0.01 (0.00,0.02) | 0.887 (0.886,0.888) | 4.7 (4.7,4.8) |

What each row shows, in this toy:

- **R0, S1-S2 as TRL runs it.** The actual share step equals cf_trl. The largest per-step gap is 3.6e-8, from TRL's
  float32 advantages. J8's literal form, cf_s2, is too large by 1 / kappa: the slope on it is 0.934 and 0.935, and
  kappa is at most 0.935. The twin's share first drops below 0.1 after step 70. All six seeds give act/cf 1.
- **R1, longer exploit outputs.** The step still equals cf_trl. Against cf_s2 the slope is 0.48 (hacking) and 0.61
  (twin): dapo's 8 / T shrinks every step that draws E outputs, so both arms move less.
- **R2, AdamW alone.** Summed, the actual step is 8.30 (hacking) and 4.19 (twin) times cf_trl, or 5.51 and 2.04
  times over drive steps alone. The through-origin slope on drive steps is 1.80 and 2.12, with r2 0.36 and 0.93, so
  a per-step fit is poor in the hacking arm. Momentum's part of the split is 0.880 and 0.871 of lin. That's about
  beta1 = 0.9, as the split makes it whenever gradients persist, so it doesn't say momentum causes the change. Steps
  with D = 0, where the closed form is 0, carry 1.51 and -2.50 (34% and 51%). Under plain SGD they carry about 1e-7.
- **R2b, R2 without momentum.** The summed change is 4.15 and -4.68, 92% and 96% of R2's. The D = 0 part drops to
  about 1e-6: in 80 steps the largest D = 0 step is 1.5e-6 lr, where R2's smallest is 0.2 lr. And the step is now
  close to proportional to cf_trl: slope 6.82 and 2.96, r2 0.96 and 0.92, act/cf 6.96 and 3.28. With one parameter
  and beta1 = 0, each step is the plain step times 1 / (sqrt(v_hat) + eps), Adam's per-parameter scaling, and the
  plain step is cf_trl (R0). That gain's median over drive steps is 7.54 and 3.28.
- **What R2 and R2b show together.** In this toy, Adam's per-parameter scaling, not momentum, makes the share step
  several times cf_trl. J8's section 6 lists that scaling among the candidate causes of its fitted rates. Momentum
  mostly moves part of each drive step's effect onto later steps, which is why the D = 0 steps carry so much in R2.
  Across the six seeds, removing momentum changes the summed step by +0.5% to -8.6% (hacking) and -2.1% to -6.0%
  (twin).
- **R3, vector logits alone (S1 dropped).** At seed 1219 the slope is 0.63 and 0.60, and each class's mean climbs
  (hacking: mu_E 0.705 to 0.909, mu_L 0.655 to 0.877). The hacking share was 0.459 at step 77 (its peak), 0.306 at
  step 251 (its low after that) and 0.391 at the end, where cf_trl sums to +0.76. That path is seed 1219's alone.
  On the six seeds the hacking share ends anywhere from 0.102 to 0.775. Summed actual over cf_trl runs from -2.25 to
  29.2, a ratio that means little where cf_trl sums near 0. On seeds 1 and 3 the share follows S1-S2 (0.97 and
  0.79). The slope on drive steps is steadier, 0.59 to 0.78. The twin arm is stable: it ends at 0.025 to 0.040,
  with act/cf 0.59 to 0.71. The first-order form tracks the actual step to within 5.2e-4 per step.
- **R4, E1b's optimizer at the toy lr.** The hacking arm passes q = 0.9 after step 59 and the twin drops below 0.1
  after step 14 (51 to 64 and 14 to 17 on the six seeds). Summed, the step is 7.34 and 9.37 times cf_trl (3.49 and
  3.09 over drive steps; slope 2.93 and 3.07). In the split, momentum is 0.892 and 0.894 of lin, about beta1 again.
  The current PG gradient through Adam's scaling is 0.68 and -0.74, and the KL part 0.003 and 0.039. Steps with
  D = 0 carry about half (hacking, 3.32 of 6.33) and two-thirds (twin, -4.48 of -6.68) of the change, and 0.47 to
  0.52 and 0.65 to 0.67 on the six seeds. Clipping at 1.0 never bound: the largest pre-clip norm in the panel was
  0.66. The KL to the base ends at 3.2 and 2.8 nats.
- **R4b, R4 without momentum.** The summed change is 5.94 and -6.05 (94% and 91% of R4's), still 7.98 and 6.59
  times cf_trl. The hacking arm's D = 0 part drops to 0.012. Its D = 0 steps all drew 8 exploit outputs, and
  momentum was what moved the share on them. The twin's D = 0 part doesn't vanish: -2.31 of -6.05 (0.38 to 0.42 on
  the six seeds). Its D = 0 steps all drew 8 legit outputs. With vector logits a within-class update on such a group
  moves logit q too, and through Adam's per-coordinate scaling it moved it by -2.35 on those steps, where a plain
  step at the same lr would give -0.56. That's the first candidate cause J8's section 6 lists, within-class
  learning moving the share, made larger by Adam's scaling. S1 rules it out. Across the six seeds, removing
  momentum changes the summed step by -0.4% to -6.2% (hacking) and -5.5% to -11.1% (twin).
- **R5, E1b's optimizer and lr.** logit q moves by 5.7e-5 and -2.8e-4 in 400 steps, and the KL ends near 1e-8. On
  drive steps the actual step is 1.10 and 3.32 times cf_trl (the slopes; 2.84 and 3.37 summed), but nothing in a
  table moves at this lr (see Limits).

## Limits

- **A table, not a network.** There are no shared weights and no tokens shared between texts. The classes interact
  only through the softmax's normalization. In E1b the class is a property of a whole text from a shared network,
  and each completion's advantage multiplies the gradient of every one of its tokens (grpo_trainer.py:3184-3191,
  3239-3244), so learning on one class can move the other. This toy can't show that.
- **Fixed outputs.** Training can only reweight the M outputs. It can't make new ones (J8's 2.3).
- **Length.** With a text's log-prob on its first token, TRL's per-token KL term equals the sequence-level one here.
  The J6 toy's R4 found the two differ on texts of several tokens (experiments/j6_toy_check_1219/README.md, C2e). So
  the KL part of the step is the sequence-level form, and length acts only through T.
- **Scale.** A table has one parameter per output. At E1b's lr the share barely moves (R5). There's no mapping from
  the toy's lr to the 1.5B model's, so the panel uses a toy lr of 0.1. For the same reason clipping at 1.0 hardly
  ever binds in a table, where the gradient norm stays near or under 1. Adam's gain depends on the gradient's scale
  per parameter, so its size here says nothing about its size in a network.
- **Seeds.** The detailed tables, the R3 path and the per-step file are one seed's (1219). The seed table runs six
  seeds, which is enough to show that R3's hacking arm isn't stable and the other rows are, and not more.
- **Precision and device.** float64 weights by default, CPU, one process. Rewards and advantages are float32, as
  TRL makes them, so their sum isn't always 0 (the J6 toy's C1c). That residual moves the share a little on SGD
  steps whose rewards are all equal. How large it is depends on the device's summation order (the J6 toy's D2).
- **The sampler.** Inverse-CDF sampling with shared uniforms pairs the two arms on every step. E1b's two arms share a
  seed and their step-0 completions. Whether later draws stay paired the same way in E1b isn't modeled.
- **The judge.** J is fixed per output: no judge noise and no batch effects.

## Choices

DELEGATED 2026-12-21: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it.

- **eta_s.** J8's eta_s is a rate fitted per arm. To print a number per step, `cf_s2` sets eta_s to the step's lr.
  That overstates the scalar-SGD step by T / (8 kappa), at least 1 / 0.935 = 1.069 (R0, R1). The exact per-step
  form under the scalar tie with plain SGD is cf_trl = lr x kappa x (8 / T) x D. Under other settings the
  summaries' slope and summed ratios are what a fit would find.
- **The scalar tie** is theta * 1[x in E] + log p0(x), one trainable number, as J8's S1 describes: the class first,
  then the output inside it from a fixed distribution.
- **The toy lr, 0.1,** makes shares move visibly within 400 steps, and **the default outputs** are synthetic. The
  lane chose both. Neither was frozen or hashed before the run, so there's no record of when they were set. Neither
  uses an E1b number.
- **Drive steps** are the steps with D != 0. A group whose class means tie can give a D of about 1e-8 from float32
  rounding of the rewards, so some drive steps have a closed form near 0 and a ratio to it that means little.
- **The seed table's seeds** are 1219 (the panel's) and 1 to 5, the seeds FR's check used. Seed 1219's column
  reuses the panel's runs.
- **The score-function form and the update split** were added though the lane's brief didn't name them, because FR's
  notes say this harness will log that form. The form follows a summary of the outside review, not the review
  itself.
- **The J6 toy's fragments are used in place,** pinned by hash, not copied. So this folder needs
  experiments/j6_toy_check_1219/trl_src/.
- **Test thresholds.** Several were set or changed after the results were seen: the counts of drive and D = 0 steps
  a test needs, and the D = 0 step bounds in test_adamw_changes_the_share_step (above 0.1 lr with momentum, below
  1e-4 lr without; the 80-step values were at least 0.199 lr and at most 1.5e-6 lr). None was frozen.
- **The example's step file** keeps every step up to 49, then every tenth step and step 399, with values rounded to
  6 significant digits, so that no line passes 118 characters. The summaries use every step at full precision.
- **The DELEGATED line** is wrapped over two lines, as in the J6 toy's README, to keep the 118-character limit.

## Changes after FR's check

FR checked the first version the same day and found two problems in this README's reading of the panel, not in
the code. Both are fixed above, and the panel grew to test them.

- The first version said AdamW momentum and the D = 0 steps carry most of the share change. Momentum's part of the
  split is about beta1 by construction, so that reading came from the split, not the toy. R2b and R4b and the
  `--adam-beta1` and `--adam-beta2` switches were added to test it. They show Adam's per-parameter scaling makes the
  step several times cf_trl, and removing momentum changes the total by 11.1% or less on six seeds.
- The first version told R3's hacking path (rise, fall, partial recovery) as if it were a property of vector logits.
  It was one seed's. The seed table was added. It also gave the path's peak, low and timing imprecisely; the
  numbers above are exact, and the claimed link between the class means and the share's direction was dropped.
- Smaller fixes: the eta_s wording, the summed ratios beside the slopes, the twin's D = 0 share in R4 (two-thirds,
  not half), a usage error for `--steps` below 1, the config layers between E1b's job and transformers, the record
  claim about when the toy lr and outputs were chosen, a test assertion that couldn't fail, and wheel_lines.txt, so
  a default test run checks the optimizer settings against copied source lines.

The R0 to R5 runs reproduce the first version's numbers exactly. Only the reading of them changed.

## Problems found

- **The outside review's section 5 wasn't read.** FR's notes say the score-function form this harness logs comes
  from the outside review's section 5. That review quotes J2's per-task results, which this lane must not open. The
  logged form and the update split follow a summary FR's main session recorded. RHOB should check them against the
  outside review.
- **This folder needs the J6 toy's folder.** harness.py reads experiments/j6_toy_check_1219/trl_src/, pinned by
  hash. When this was written that folder wasn't committed. The two should be committed together.
- **The toy can't speak to E1b's scale.** At E1b's lr (R5) the table doesn't move, and at the toy lr clipping at
  1.0 never binds. Both follow from a table having one parameter per output. The R4 and R5 rows show how E1b's
  settings act on a table, not how they act on the 1.5B model.
- **float32 advantages.** When all 8 rewards are equal, TRL's float32 advantages don't sum to 0 (up to 0.0048 here,
  in R3 and R4), so a plain step still moves the share slightly. The J6 toy found the same (its C1c) and showed it
  depends on the device's summation order (its D2). The tests allow for it.
- No discrepancy was found between E1b's job, the wheel lines cited above and the settings this lane was given.

## Files

- harness.py: the toy, the TRL line runner, the summaries, the example panel, the seed table and the command line.
- tests/test_harness.py: the tests.
- wheel_lines.txt: the 21 transformers 5.19.0 lines the optimizer settings rest on, copied from the wheel.
  transformers is Apache-2.0, Copyright The HuggingFace Team.
- out/example_summary.json: each run's config and summary, the first 8 steps of each, the seed table with every
  seed's values, versions and hashes.
- out/example_steps.json: the per-step columns of every run at seed 1219, thinned as above.
- out/example_stdout.txt: what the example printed.
