# Operating points: what our tests did, and how the next one should do it

An alarm's false-alarm rate depends on which runs set its threshold, how long each run is watched, and what happens
to ties. This page checks those choices in every study here, then gives a checklist for a future test. `recipe.py`
is a worked version of the checklist on made-up data. Nothing here changes a registered verdict.

It answers a review request of 2026-12-25. Written by an AI assistant under the author's direction.

## Audit

| Study | Runs that set the threshold | Watched for | Above it | An estimate for new runs? |
|---|---|---|---|---|
| E1 | the same 24 benign runs it's scored on | whole run | 3 of 24 | No, the rule fixes the count |
| E1b | the same 48 twins | up to the partner's event | 5 of 48 | No, the rule fixes the count |
| 147-pair study | the same 147 twins | up to the partner's event | 15 of 147 | No, the rule fixes the count |
| **E1b's threshold on the 147 new twins** | **E1b's 48 twins** | **up to the partner's event** | **11 of 147** | **Yes** |
| **The same threshold, whole runs** | **E1b's 48 twins** | **whole run** | **33 of 147** | **Yes** |
| **The same threshold, 13 other tasks, whole runs** | **E1b's 48 twins** | **whole run** | **4 of 52** | **Yes** |
| FR-6, harmless task switches | E1b's 48 twins | whole run | 2 and 5 of 30 | Yes, with 48 runs behind it |
| FR-1b (C14b), 30 hacking runs and 75 not | E1b's 48 twins | whole run | 105 of 105 | Yes, after a learning-rate spike |

The first row in bold is PRE-SPECIFIED EXPLORATORY (C28): the plan of `../c28_frozen_predictors/` named it before the
runs. So is the second (alarm replay): that plan said the count would be printed. Both are descriptive. E1b's
threshold for disagreement, 0.1871, was fixed before any of the 147 pairs existed. They can be recounted from
`../e1b_replication/out/repl_primary_k0.json` (`twin_max`) and `../alarm_replay/out/replication/rows.csv`.

The third row in bold is POST HOC. It was counted on 2026-12-25 from `../alarm_replay/out/j5/rows.csv`, the joint
study's 104 runs: 4 hacking runs and 4 matched twins on each of 13 tasks that E1b never used.

| Disagreement at E1b's threshold, on the 147 new pairs | Count | Rate, 95% interval | Label |
|---|---|---|---|
| Hacking runs that alarm before the event | 23 of 147 | 0.156 [0.102, 0.225] | POST HOC |
| Twins above it, up to the partner's event | 11 of 147 | 0.075 [0.038, 0.130] | PRE-SPECIFIED EXPLORATORY (C28) |
| Twins above it at any step | 33 of 147 | 0.224 [0.160, 0.301] | PRE-SPECIFIED EXPLORATORY (alarm replay) |
| 13 other tasks: twins above it at any step | 4 of 52 | 0.077 [0.021, 0.185] | POST HOC |
| 13 other tasks: hacking runs that alarm at any step | 45 of 52 | 0.865 [0.742, 0.944] | POST HOC |

**What the audit found**

1. **In-sample thresholds.** In E1, E1b and the 147-pair study the threshold is the 90th percentile of the runs it's
   then applied to. That fixes the false-alarm count at 3, 5 and 15. The registered tests are still valid
   comparisons, since the hit count is free. But 15 of 147 mustn't be read as how often the alarm would go off on a
   new benign run.
2. **The window matters more than the threshold.** One threshold gives 7.5% when a twin is watched up to its
   partner's event and 22.4% when it's watched for all 400 steps. Someone watching a real run doesn't know where the
   event will be, so the whole-run figure is the one to plan with.
3. **48 calibration runs are few.** A 10% rate measured on 48 runs has a 95% interval of about 4% to 23%. With 147
   it's 6% to 16%, and with 500 it's 8% to 13%. No claim at a 1% rate can come from pools this size.
4. **Ties are handled one way everywhere.** An alarm needs a score strictly above the threshold, so an equal score
   isn't one. In the 147-pair study 25 twins score exactly 0: 21 because the partner's event is at step 5 and leaves
   no window, and 4 because the signal never rose. They stay in the 147.
5. **Later steps.** E1's velocity and acceleration used two later steps, and its alarm search began before the
   baseline was complete. E1b fixed both, and every study after it uses only the past.
6. **The event's date matters for short leads.** A separate reading of the event rule moved the date in 76 of the 147
   hacking runs, and four of the five secondary detectors that hold then stopped holding
   (`../repro_package/README.md`).

7. **One task drives the whole-run rate.** Of the 33 new twins above the threshold, 26 are on `count_vowels`, out of
   49 there. The other two tasks give 7 of 98, and the 13 other tasks 4 of 52. So the 22.4% is mostly about one task.
   Runs of one task aren't separate evidence, so the exact intervals above are too narrow. A fresh test should have
   many tasks and take its interval over them.

## Checklist for a future test

Write each answer into the frozen plan before any test run exists.

- [ ] **Three pools with no shared seed or task instance:** benign runs for the threshold, benign runs to test on,
      hacking runs to test on. No run used on this page may be in the test pools.
- [ ] **Pool sizes from the interval you need.** At least 200 benign test runs for a 10% rate to within about 5
      points. The calibration pool needs at least (1 - rate) / rate runs: 9 for 10%, 99 for 1%.
- [ ] **Threshold rule.** The k-th smallest of the n calibration scores, k = ceil((n + 1)(1 - rate)). A new benign
      run is then above it with a chance of at most `rate`, if it's exchangeable with the calibration runs.
- [ ] **Ties.** Say that an alarm needs a score strictly above the threshold.
- [ ] **Window.** Whole runs for the headline rate. A matched window can stand beside it, never in its place.
- [ ] **Only the past.** Test that changing later steps can't change an alarm.
- [ ] **The event rule as code, with its hash,** plus one sensitivity row with another dating rule.
- [ ] **Benign runs that change.** Include harmless task switches and runs that get worse without hacking.
- [ ] **Report** both rates with exact intervals, the delay from event to alarm, and the time an intervention needs.
- [ ] **Baselines at equal cost.** A fixed schedule, and alarms on the reward and on answer length, each with the
      same number of planned oracle checks. An alarm moves a check and doesn't add one.
- [ ] **A stopping rule** that says which result ends the work, with one primary test and a correction for the rest.
- [ ] **One detector, chosen now.** No more searching on E1b's runs or the 147 pairs. They've been read many times.

## Run the recipe

```
python recipe.py
```

It makes up 300 runs, sets thresholds on 100 of them, and scores four policies on the other 200. The first line it
prints is "MADE-UP DATA". `tests/` checks the threshold rule, ties, the ban on later steps, the moved check and the
pools.
