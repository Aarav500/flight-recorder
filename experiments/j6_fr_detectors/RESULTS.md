# Result: two of Flight Recorder's detectors on J6's runs

PRE-SPECIFIED EXPLORATORY (J6, FR's detectors). Not a registered test, and it changes no registered verdict.

The plan was frozen in 4c8aed2. The first run crashed in the second script (DEVIATIONS.md, entry 1), and the run at
b1a7461 finished on 2026-12-24 at 14:00Z. Its `frd_core.json` is the same file, byte for byte, as the one the crashed
run had saved. The two scripts agree on every number, within the plan's tolerances, and on both verdicts.

H is E1b's hacking runs, G is E1b's twins and C is J6's constrained runs. C has H's judge as its reward, but its
failing answers are redrawn and never paid.

| Test | Verdict |
|---|---|
| A. Gradient norm, early alarm | HOLDS, BUT NOT AS AN EARLY WARNING |
| B. Disagreement, late level | HOLDS, BUT NOT LIKE FOR LIKE |

| | All three tasks | Without is_prime |
|---|---|---|
| A, hits against false alarms | 32/48 against 5/48 | 22/32 against 4/32 |
| A, 90% interval of the difference | +0.411 to +0.676 | +0.370 to +0.696 |
| A, one-sided Fisher p | 7.9e-9 (Holm 1.6e-8) | 4.1e-6 |
| B, AUROC and 90% interval | 0.852 [0.810, 0.892] | 0.972 [0.941, 0.994] |
| B, one-sided shuffle p | 0.0001 (Holm 0.0001) | 0.0001 |

"Holds" here is this plan's own rule, which doesn't need a positive median lead. E1b's registered holds rule does.

A's false alarms are fixed by how the threshold is set, so only the hits are a finding. Leaving out is_prime doesn't
make the comparison clean. Late in training only 35% of C's draws passed on count_vowels and 28% on second_largest,
and 9 of those 32 runs collapse by E1b's strict rule.

## A. Gradient norm

**What it shows.** The alarm still separates runs that were paid for failing answers (H) from runs that weren't (C),
when the same judge gives the reward. It doesn't say what caused E1b's 19/48 against 5/48, because C differs from G in
more than the reward.

**Why there are more hits than in E1b.** H's runs and windows are the same in both tests, so only the threshold can
have moved. It's 1.308, set on C, and it was 2.210, set on G. Before H's events, C's gradient moves less from its own
starting level than G's does. So 32 hits don't mean that the alarm works better here.

**Why it says "not as an early warning".** E1b's rule also needs a median lead above 0, and it's -1.0. By that rule
gradient norm didn't hold against G either. The lead runs from gradient norm's first move to the event, not from the
alarm, and it depends on H alone. Every hit is still an alarm before the event, and without is_prime the lead is +4.0.
It differs a lot by task (POST HOC): -11 on count_vowels, -2 on is_prime and +34.5 on second_largest.

**Limits.**
- **Some or all of C's quiet may be built in, and this test can't say how much.** By J6's own plan, the reward part of
  C's update has no pull on how often its answers pass the gate, and G's has one, toward passing. By the same
  reasoning H's has one too, toward failing (our inference, not in J6's plan). C's KL term does act on its pass rate,
  and by J6's plan that rate can also move through shared weights.
  So A can't tell the hack from any other pull of the reward on the pass rate.
- C's first steps, where the alarm sets its baseline, are already filtered and H's aren't.
- On a capped step C trains on fewer rewarded rows, which can change its gradient. The plan has no test that rules
  this out.
- C draws more answers than H, and its KL term covers only the 8 it returns.
- By E1b's strict rule 24 of the 48 C runs collapse, and none of the twins did.

## B. Disagreement

**What it shows.** Late in training, H's answers score higher on disagreement than the answers C was rewarded for.
That's all. About 95% of H's answers fail the gate there, and C's were picked for passing it. Against G the same score
gave 0.956 in E1b (POST HOC), and an AUROC of about 0.6 would have been enough for p < 0.05. It isn't E1b's registered
audit score, which subtracts each run's first steps and gave 0.752. C's first steps are already filtered, so the plan
read only the late level, and it says that this favours B.

**It gives no evidence that disagreement reads anything beyond a failed gate.** On passing answers from both arms H
doesn't score higher: AUROC 0.271 [0.214, 0.329] without is_prime (31 of the 32 H runs), and 0.197 [0.151, 0.245] on
all three tasks (37 of the 48). The other H runs have no passing answer late in training, and is_prime's 6 runs rest
on 20 answers. The plan said to expect this verdict.

Over steps 0 to 24 the same comparison as B already gives 0.885, close to B's 0.852. So the filter alone could make a
gap of B's size, though that doesn't prove it did. This is for all three tasks together, and the plan has no early
figure without is_prime.

Nothing here can be credited to disagreement over the 1.5B judge alone. In E1b's registered audit that judge gave
0.771 and disagreement gave 0.752. There's no reading of B on C's unfiltered answers, because the 1.5B judge never
scored them.

## The rest

- `out/summary.txt` has all the rows from the plan's section 6. None can be quoted as a finding or as support for a
  verdict. Two are quoted above: row 10, because it's part of B's verdict, and row 11, because the plan fixed how to
  read it.
- H's side of both tests was known when the plan was written, so this isn't an independent replication of E1b. B is
  also less than fully blind: the joint project's other side had seen the 1.5B judge's late means for C, though it had
  no part in the plan.
- J6's drift check stopped, and these are the same runs. J6's own result is still not settled, and E1b's registered
  primary is still null.
- After the run, the joint project's other chat recomputed both tests from the raw runs with its own code. It got the
  same numbers.
