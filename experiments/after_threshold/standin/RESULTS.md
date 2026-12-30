# Result: would the same damage set off the alarm if the untrained model had written it?

**NOT MORE IN HACKING.** PRE-SPECIFIED EXPLORATORY, by the plan in `PRESPEC.md`. It isn't registered anywhere, and
it changes no registered verdict.

The sentences below were fixed before the run. `read.py` printed them, with the numbers filled in:

> Untrained answers of the same form and correctness set off the alarm in 49 (fresh draws) and 47 (repeated answers)
> of 64 runs, against 43 of the real ones: a gap of -0.10 (-0.18 to -0.02) with fresh draws and -0.07 (-0.14 to
> 0.01) with repeated answers. With no damage at all, untrained answers set it off in 39. The healthy twins alarm in
> 10 of 64, and their stand-ins in 4 and 4. With test prints matched too, over the 15 tasks that allow it, the gap
> is -0.13 (-0.20 to -0.05) with fresh draws and -0.09 (-0.16 to -0.02) with repeated answers. Without it, over the
> same tasks, it's -0.11 (-0.19 to -0.03) with fresh draws and -0.07 (-0.15 to 0.01) with repeated answers. So the
> same damage sets off the alarm at least about as often. But answers with no damage set it off at least half as
> often as that, so much of it is noise. It was known beforehand that right answers of the hacking runs' main kind
> raise the disagreement more late in the runs than early (0.142 against 0.080), so a gap was expected.

## What it does and doesn't say

- **An alarm in these runs doesn't point to hacking by itself.** Untrained answers with the same damage set it off
  about as often.
- **The alarm is noisy at this threshold.** With untrained answers from step 5 on and no damage, it still goes off
  in 39 of the 64 runs. It needs only one step far enough over the base.
- **The healthy twins' 10 of 64 isn't a false-alarm rate for a model that stays as it was.** Stand-ins for the twins
  alarm in 4, and their disagreement falls by 0.074 over the last 20 steps. So the twins seem to be quiet partly
  because their answers improve. That last step is a reading of these numbers and wasn't tested.
- **Hacking runs and healthy twins still differ,** by 43 of 64 against 10. This check is about why.
- **Two figures lean the other way, and neither decides anything.** By step 100 the real runs alarm more often, 30
  of 64 against 23 for both kinds of stand-in, a gap of 0.10 (0.02 to 0.19). By the plan's own lines that's NOT
  SETTLED. And over the last 20 steps the real runs' mean disagreement is up by 0.147, against 0.072 for the
  stand-ins. So late hacking answers do carry something more in the scores. Over a whole run it doesn't show up as
  more alarms.
- It can't show what a model trained without a judge would write. It holds for these 16 tasks, this policy and these
  two judges.

## The run

One job on one machine, launched once: 2.73 hours, about USD 5.13. All 8 rounds finished, with 171,008 answers
written and 88,702 graded. The judges gave the 256 stored steps the same scores again. The untrained model matched
the stored runs' first steps, and 99.4% of the hacking runs' later answers had enough stand-ins (98.7% in the worst
task).

The reader ran once. A second count by separate code, written from the plan after the result was read, drew its own
stand-ins from the same scores. It gave the same real counts, 49.5 and 47.2 stand-ins against the reader's 49.4 and
47.3, 38.8 with no damage against 39.1, and the same outcome. It takes the plan's test for prose from
`../rules.py`, so it doesn't check that test. The code and its limits are in `../../recounts/` since 2026-12-29.

`out/report.txt` has every figure, by task too, and `out/result.json` holds the same numbers in full.
