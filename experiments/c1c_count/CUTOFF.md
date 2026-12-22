# C1c count: cutoff fixed before the count

Written 2026-12-21T23:16:44Z. The count has not been run. Nothing here is a result.

The author chose to fix a cutoff before counting ("set a cutoff now, before you count", 2026-12-21).
The numbers are DELEGATED 2026-12-21: chosen by the assistant on the author's instruction; he has not
approved the values yet and can change them until the count starts.

## What is counted

Each training step is one group of 8 rewards. A step is affected when its 8 rewards are equal in float32 and
either a sequential float32 mean of them is not exact, or TRL's own flag for that step (frac_reward_zero_std)
says the group's SD was not zero on the GPU. The second test widens the definition the author was given, so it
can only raise the count.

## Cutoff (E1b's gated arm: 48 runs of 400 steps, 19,200 steps)

WITHIN CUTOFF needs both:
1. affected steps are at most 1% of all gated steps (at most 192 of 19,200);
2. no single gated run has more than 5% of its steps affected (at most 20 of 400).

- WITHIN CUTOFF: C1c stays FAIL as frozen, counts as toy-only for J6, and J6a goes on unchanged.
- OVER CUTOFF: the author sees the counts and the effect size and decides. Nothing is redesigned automatically.
- NO VERDICT: a missing run, step or TRL flag. Fix the read, not the rule.

The ungated arm's counts are reported and do not decide.

## Why these numbers

- They are a judgment call, not a derived threshold.
- Size is not a criterion. For rewards between 0 and 1 the sequential error is at most two float32 steps, so a
  spurious advantage was at most 0.0012 in 500,000 random values, against a usual spread of about 1. How often it
  happens is what varies.
- The per-run limit is there because a long tied stretch in one run would be hidden by the pooled share.

## Limits

- POST HOC: E1b's results were known when this was written, including analyses of its reward spread (adv_std).
  No affected-step count had been made or seen. One run file was opened to check its layout and key names.
- E1b's gated arm is a stand-in for J6's arm C, which has its own policy and may tie more or less often.

## Code

c1c_count.py applies this rule. test_c1c_count.py is synthetic and passes. Hashes are in CUTOFF.sha256.
