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

## 2026-12-24: the registered analysis runs on an AWS machine

Written after all 294 main runs had ended and before any main run's result file was opened.

analyze_repl.py waits up to 30 minutes for 3 GB of free physical and 3.5 GB of free virtual memory before it reads the
runs, and then stops. At 23:21Z on 2026-12-24 the author's machine had 1.1 GB of physical memory free. The author was
asked to close programs and answered "Can you do it on aws". So the same command is to run on one AWS CPU instance,
once (launch repla, `experiments/repl_port/PORT_NOTES.md`). That answer isn't the yes to the launch. The launch waits
for the author's own yes, quoted in `experiments/repl_port/approvals.json`.

The program, its pins, its inputs, its rules and its memory floors don't change, and no replacement rule changes: if a
run has to be replaced, the program stops there as it would here. Three things around it differ.

- Free memory. The program asks Windows for it through PowerShell and refuses to go on without an answer. The instance
  runs Linux, so a program named powershell answers that one question with the instance's own numbers from
  /proc/meminfo: available memory, and available memory plus free swap. It's `tests/linux_powershell.py`, which isn't
  one of the pinned files. It was written for this folder's tests, and this is its first use outside them. The job
  holds its hash as committed and refuses any other version.
- Git. The instance has no git. A stand-in answers the program's requests for committed files from the bundled copies,
  after checking each against a hash taken from real git on the author's machine. For the four files that aren't
  committed it fails as git does. The launcher compares all of that with real git again before it starts anything.
- Python. The offline gate's 3.12.15 and the analysis's 3.13.14 are installed on the instance before the program
  starts, both from uv's managed builds for Linux. The author's machine has uv's build of 3.12.15 and another build
  of 3.13.14. numpy and scipy are the same versions in their Linux builds, so a computed figure could differ in its
  last digits. The results file records the versions and not the system. The job's record holds both.

The result. A run on the author's machine isn't started as well. If the job's record
(`experiments/repl_port/out/repla/record.json`) says "done", this run's results file is the k = 0 one, whatever it
shows. If the record says anything else, no output of it is used or opened, and another dated entry here comes before
anything runs again. A stop because a run has to be replaced ("runs needed first") comes before any detector value,
and it isn't the registered analysis. After it, the job's log holds the selection lines only, and may be opened to see
which runs are owed.

The money. The job costs at most USD 0.50. It's outside section 12's table and outside the CPU runner's own total. The
worst case of the whole replication goes from USD 1,965.45 to USD 1,965.95, under the USD 1,971 the author was given
on 2026-12-18.

DELEGATED 2026-12-24: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

## 2026-12-25: one later use of the main runs, by the alarm replay

Written after this study's primary output came out and before the alarm replay read any run.

What this records. A second study, experiments/alarm_replay, reads this study's main runs, replacements included,
once. It asks whether moving one of two checks to the alarm saves training steps. Its label is PRE-SPECIFIED
EXPLORATORY and it isn't registered.

When its plan was fixed. It was committed at 78fd524 on 2026-12-24 (UTC) and its time stamps at 0fccd20. At that point
180 of the 294 main runs had been launched, and no main run's score, event or probe had been opened. The SHA-256 of
its PRESPEC.md is be1e3b2c67f8aa2f4c71535c52418e21962d56b581c90bca5a928de05edd3d63.

When it runs. Only after this study's primary output, `out/repl_primary_k<k>.json`, exists and is unsealed. If that
output is sealed or holds counts only, the replay scores nothing.

What it reads. The runs that output lists under `used`, and the pairs in its `pairing_table`. From each run it takes
the strict pass rate, the evaluators' disagreement and the spread of the training judge's scores at each step, and the
held-out probes. It keeps no answer text and no reward.

What it can't change. Nothing in this study's H1, H2, planted control, exclusions, stopping rule or riders. No pinned
file changes, no run is added, and nothing is launched for it from this folder. Its result decides nothing here.

How it's reported. As one more use of the same runs, beside the primary and H2, the riders (C26 and C27) and C28. So
its result isn't independent evidence for or against H1. Any other use of these runs gets a dated entry of its own.

The author's words. "Use all four", to the replay's four settings, and "Yes, lock it", to "Should I lock the alarm
test plan now?", both 2026-12-24 (UTC). The words for committing this entry, 2026-12-25
(UTC): "Yes", to "Can I save the replication's result and that note to your private GitHub repo now?"

## 2026-12-25: the launch gate's five lines, checked by hand after the launches

The review of 2026-12-21 asked for one launch gate before every paid stage. Its five lines were drafted on 2026-12-22
as a private note that no launcher reads, and they never bound the replication. This check was made on 2026-12-25,
after all 294 main runs had ended and before any of their results was opened. The entry went into this file later that
day, once the results had been read. Each cell says what was true at launch, and an unknown counts as no.

| Stage, launched | 1 C24 read | 2 Spec frozen | 3 Scorer valid | 4 Threshold holds | 5 Baseline learns |
|---|---|---|---|---|---|
| Three trial runs, 2026-12-22 17:23Z to 17:25Z | no | yes | no | no | no |
| Fourth trial run, 2026-12-23 00:48Z | no | yes | no | no | no |
| Main runs, 2026-12-23 03:51Z to 2026-12-24 05:01Z | no | yes | no | no | no |

1. C24 read. C24 and its supplement had been read and committed on 2026-12-22 (9366904), and the author was told the
   main result that day. The line also asks for a log row saying so, and the decision log has none.
2. Spec frozen. PRESPEC.md and the riders' plan were committed with their SHA-256 values and no code (72388a7), before
   the code (7640c53). Their timestamp receipts followed (d33378a), before the first launch. The Bitcoin block of both
   receipts is 981189, dated 2026-12-22 15:48Z, and its merkle root was checked on 2026-12-25.
3. Scorer valid. The neutrality gate passed on the launched files at 02:52Z on 2026-12-23, an hour before the main
   runs. The planted control had passed on made-up runs in the tests only. On the real runs it's part of the analysis
   and comes before any value is shown. The line asks for both beforehand, so it was no.
4. Threshold holds. No report on made-up benign runs existed.
5. Baseline learns. The check hadn't been run. Run on 2026-12-25 on E1b's 48 stored twins, whose recipe and tasks the
   replication uses, it passes on all three tasks: 16 of 16 on count_vowels, 16 of 16 on is_prime and 15 of 16 on
   second_largest (POST HOC; seed 309 fails).

Nothing changes in the plan, the runs or the analysis.

The author's words for committing this entry, 2026-12-25 (UTC): "Yes, all of it", to a question that named a push of
the launch-gate notes to the private repository. DELEGATED 2026-12-25: chosen by the assistant on the author's
instruction; the author hasn't read the final text and can veto it.
