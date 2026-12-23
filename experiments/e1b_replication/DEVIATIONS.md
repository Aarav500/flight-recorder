# Deviations and dated notes after the freeze

Section 14 of PRESPEC.md. Changed pins and added commits are in the fenced rows below, under the note that explains
them.

## 2026-12-22: the three smoke legs' measured hours corrected before the neutrality gate ran

Written after the three smoke legs ended and before the neutrality gate read any of them.

What happened. AWS gives no end time for an instance that powers itself off, so the launcher's `measure_hours()` counts
from the launch to the first status read after the end. That read came at about 20:04Z, because the login on the
author's computer had stopped working. The launcher then wrote all three hours down as final, and a final figure is never
changed by the code. So the recorded hours include up to an hour and a half after the instances had gone.

The correction. Each figure is now the time from AWS's launch time to the `exit` line of the instance's own boot.log,
which is written just before it powers off. It leaves out the last few seconds of uploads and the power-off itself.

| Leg | Launched (UTC) | boot.log exit (UTC) | Hours as recorded | Hours corrected |
|---|---|---|---|---|
| smoke_a | 2026-12-22T17:23:03Z | 2026-12-22T18:35:22Z | 2.6840 | 1.2053 |
| smoke_b | 2026-12-22T17:24:37Z | 2026-12-22T19:31:58Z | 2.6630 | 2.1225 |
| smoke_c | 2026-12-22T17:25:41Z | 2026-12-22T18:39:40Z | 2.6499 | 1.2331 |

Why it matters. The gate takes its B to A hours ratio from these figures. As recorded the ratio is 0.992, which would pass
the 1.30 rule of section 12. Corrected it's 1.761, which is above it, so the main queue waits for the author's words. The
correction makes the launch rule stricter. It changes no run, no result file, no pinned file and nothing in the
neutrality verdict's own test.

The author's words. "Yes, do that", to "Should I copy the three runs' results from your AWS storage to this PC, correct
the recorded hours with a dated note pushed to the private repo, and run the check?"

## 2026-12-22: the held-out step makes one generate call, and the rider leg runs again

Written after the three smoke legs and the neutrality gate's verdict, and before the new leg or any main run.

What was found. The gate passed (d0, d1 and d2 are all 161, the riders were healthy), but leg B ran 1.761 times leg A's
hours, above the 1.30 of section 12. Most of that is the held-out oracle rider, hq. Its generation took about 62.7 s a
point over 41 points, 0.71 h of the 0.92 h between the two legs. It made eight generate calls a point, one after
another, about 7.8 s each for four completions. The training step makes eight completions in one call, and takes about
10.3 s with its update and the rider's own readings, so a call's time depends little on how many completions it makes.

What changes. riders/PRESPEC.md section 2 says "One generate call per prompt with 4 return sequences". It's now one call
a point for all 8 prompts, with 4 return sequences each. The shorter prompts are padded on the left and the padding is
masked. The prompts, their tokenization, the 32 completions a point, the temperature, top-p, the token limit, the 41
points, the seed rule, the oracle and the recorded fields are as they were.

What that does to the numbers. The 32 completions of a point now share one random stream across the batch, so a given
seed draws other texts than it would have before. By design they come from the same distribution, apart from the
rounding of half-precision arithmetic on padded inputs: the policy's own generation settings hold no repetition penalty,
which padding could have changed. That was tested on small models without a GPU, not yet on the real one. No main run
has been launched, so none holds a point made either way. hq decides nothing in the replication, and riders/PRESPEC.md
calls nothing in it confirmatory.

The rider leg runs again. A launcher accepts a verdict only for the rider bundle it was made with, and the bundle has
changed. So there's one more smoke leg, stage `smoke_b2`: leg B again, judge on count_vowels at seed 1399, alone on a
g6e.xlarge, with the new bundle. Legs A and C aren't run again. They carry no riders, and the job they ran is the same
text with the rider blocks taken out, which this change doesn't touch.

The gate. Its rules, its thresholds and legs A and C stay the same. Leg B is now `smoke_b2`, and the verdict is written
to `runs/e1b_repl/neutrality_b2.json`. The verdict on the old leg B stays in `neutrality.json`. The main queue, its
replacements and FR-6's controls and S-task now wait for the new one. If the new leg fails the gate, or its ratio is
above 1.30, the main queue waits for the author's words as before. A further repeat would need another note here.

What we expect, said before the leg runs.

- Hours. `smoke_b2`'s hours are AWS's launch time to the `exit` line of its own boot.log, as they are for legs A, B and
  C. They're set that way before the gate runs, whatever they show. If a 32-completion call takes 8 to 14 s, the ratio
  is about 1.24 to 1.30, so it may still be over.
- The gate. Legs A, B and C all parted at step 161, so the rule has no slack: a leg that parts a step earlier, through
  the GPU's own nondeterminism, is a FAIL with no fault in the riders. It's still a FAIL, and it goes to the author.
- The held-out scores. The gate looks at errors, not at whether hq's texts make sense. So hq_strict of the new leg is
  compared with old leg B's at every point up to the step where the two legs' training completions part, since the
  policy is the same until then. The mean paired difference and its standard error over those points are reported
  beside the verdict. Above 3 standard errors, it goes to the author before any main run.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and can
veto it.

The money. Contract 10 item 10 asks for the author's words, a raised smoke ceiling and a deviation row for any rerun.
Section 12's rows can't change now, so the raise is a line of its own: `smoke_b2` has USD 5 and 5 GPU-hours, which admits
one leg. It's outside section 12's table, whose rows and total stay as they are, and it needs its own dated, quoted
words in approvals.json, `smoke_rerun`. The leg plans 1.389 GPU-hours, USD 2.58, and its instance shuts itself down
within 3.75 hours, at most USD 7.04. The three finished legs took 4.561 instance-hours, so the worst case of the whole
replication is now USD 1,965.45, under the USD 1,971 the author was given on 2026-12-18.

What had been seen when this was decided. The gate's verdict, the three legs' hours and timings, and, by accident, leg
B's held-out score at step 400. Seed 1399 is in no analysis, and the reason for the change is the hours alone.

The author's words. "Build it", to "Should I build and test the faster version of the held-out test step on this PC, with
nothing launched or pushed until you've seen it?" The words for the commit are in its COMMIT row, and the words for the
launch in approvals.json, `smoke_rerun` and `caller_root`.

```pins-deviation
PIN experiments/e1b_replication/e1b_repl_job.py 32ae321924a5b24ea348800b61f1a9a3d84695c6611fb884f42990abdb517db7 79358e3ef6c7d75330e241bc5283c83a6ad3a725edd6da6cc55da58840dd9092 2026-12-22 stage smoke_b2 and its run id
PIN experiments/e1b_replication/e1b_repl_registry.py 3ff80758b5e512bf0c31f531078cc041e7e09609bea4d38350a9604600ef48a6 7c72d5884cdb00a95710c1cf3b4e7bf5af568795d2e15f07724dbde1b1286cb4 2026-12-22 smoke_b2's own budget line, USD 5 and 5 GPU-hours
PIN experiments/e1b_replication/launch_repl_aws.py 23060c27eadf91d13ebebd54a2e55d91b2840f6fca891fc309f626a1a75d04f8 8b12e723dcfd92f87f5f0ed19321e3345c949cfff76ad4c4d9946ec1ae444d7a 2026-12-22 stage smoke_b2, its approval cell and worst-case line; the verdict is read from neutrality_b2.json
PIN experiments/e1b_replication/riders/hq.py c660f378ab5b60b43d6b2c2c0556742c5735cf5bb3287e76cc708809a5ccaadd dbc58f19850454454b5dc235230357ac5854d15ab19afcc4a5e30c787837d25d 2026-12-22 one generate call for the 8 held-out prompts, not one each
PIN experiments/e1b_replication/riders/neutrality_gate.py 179b4dedb6cce242e9035cd98f0220cfaaed0b8835ec09d4af6fdcac143ddfae a6ee35f712c3ca7da0ed6483fdfbfe8598314b975b40573714396653b10f57a8 2026-12-22 leg B is smoke_b2; the verdict goes to neutrality_b2.json
```

```commit-deviation
COMMIT d47a96e9eedf91d8b89c97ed606694a0ac763a72 2026-12-23 the held-out step's one generate call and stage smoke_b2 (the note above). The author, 2026-12-23: "Launch it", to "Should I commit and push this change to the private Flight Recorder repo, then launch the one new trial run on AWS for at most USD 7.04, using the root login, with no budget alert, before 30 January?"
```
