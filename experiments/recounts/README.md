# Two separate recounts, and what they can't check

These are the second counts that two result pages mention. Each was written apart from the study's own reader, from
the words of its frozen plan. They add no result and change no outcome.

| Program | Study | From public files | From the stored runs, on the author's computer |
|---|---|---|---|
| `threshold.py` | `../threshold_new_tasks/` | every number agrees | every number agrees |
| `standin.py` | `../after_threshold/standin/` | every number agrees | the same outcome, counts within half a run |

From the repository's root, with Python 3.10 or later and nothing installed:

```bash
python experiments/recounts/threshold.py
python experiments/recounts/standin.py
```

Each prints its table, then `SAME` or the numbers that differ, and exits with 0 when none does. The tests need
pytest, numpy and scipy: `python -m pytest experiments/recounts/tests`. `raw_threshold.txt` and `raw_standin.txt` are
what the two printed on 2026-12-29 from the stored runs, which was with `--raw`.

## What you can check from here, and what you can't

**With public files.** `threshold.py` starts from each run's alarm steps and collapse date, in
`../threshold_new_tasks/out/result.json`. It redoes the counts, the delays, the limits and the outcome. `standin.py`
starts from the counts by task in `../after_threshold/standin/out/result.json`. It redoes the sums, the gaps, their
limits and the outcomes, and checks the real runs' counts against the threshold test's own list.

**Not without the stored runs.** The 128 runs and the 171,008 stand-in answers aren't public. So nobody outside can
check the steps from a judge's score to an alarm, or draw the stand-ins again.

## Limits of `threshold.py`

- It was written from the plan before any score of these runs was read. The only record of that is a private file
  date.
- It takes the collapse dates from the study's own event rule (`../event_candidates/sustained_drop_v2.py`). So it
  doesn't check that rule, and an error in it would be in both counts.
- It takes the judges' scores and the pass rates as stored.

## Limits of `standin.py`

- It was written after the result was read. So it can show a slip in the reader, but it isn't a blind check.
- It takes the plan's test for prose from `../after_threshold/rules.py`, so it doesn't check that test.
- With `--raw` it draws other random numbers and 400 stand-ins a run, where the reader drew 1,000. Its figures can't
  match to the last digit. It found 49.5, 47.2 and 38.8 with no damage, against 49.4, 47.3 and 39.1.
- With `--raw` it doesn't redo the comparison with test prints matched, or the job's checks of the judges and the
  untrained model.
- It takes the judges' scores as stored. No answer is written or scored again.

## Limits of both

- One AI assistant wrote the readers and both recounts, in separate sessions, for the same author. If a plan can be
  misread, both counts may misread it the same way. Nobody outside the project has done either.
- A recount reads the same runs again. It isn't a replication, and it says nothing about new runs.

## What was changed for this copy

The figures on the result pages came from two scratch programs, with SHA-256
`c81c3297ed93213850cd5cab94b6cc4adf2708b8717fe4a70317f5cf8b1e8d4d` (threshold test) and
`67f8e9ce44ff4c116c1179e56e925348ace96c0eb4e2342acd53add24644fa55` (stand-in check). The calculations are the same.
These copies have clearer names, and they gained the part that starts from public files and the tests. The first lost
a mode that tried the code on the joint study's older runs. The second no longer prints a figure without damage for
the healthy twins, which the plan doesn't ask for. Both copies were run again on the stored runs, and they gave what
the scratch programs gave.

## The other recounts

| Study | Where its recount is |
|---|---|
| E1 and E1b, the registered tables | `../reproduce_registered/` |
| The 147 pairs, the registered result and 25 secondary rows | `../repro_package/`, two programs |
| C24, how well three of its judges tell passes from failures | `../kjudge_crosscheck/g4_count.py` |
| C24, its seven channel rows | not public. Two reads, from score files that stay local |
| Held-out monitor study, the screen of 16 tasks | not public. It reads the screen's answers, which stay local |
