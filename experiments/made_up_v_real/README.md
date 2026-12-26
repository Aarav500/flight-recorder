# Made-up data against real runs

POST HOC, 2026-12-25. `PLAN.md` was written before these numbers, and `compare.py` makes them. It uses runs that
earlier studies had already read, so nothing here is a test, and no registered verdict changes. DELEGATED 2026-12-25:
chosen by the assistant on the author's instruction; the author hasn't read the final text and can veto it.

| # | Check | On made-up data | On real runs | Same answer? |
|---|---|---|---|---|
| 1 | June 2026 detector (ContractionTube): hacks caught, benign runs that alarm | 10 of 10, 0 of 10 | 147 of 147, **147 of 147**. On 13 other tasks 52 of 52, **52 of 52** | **No.** It alarms on everything |
| 1 | Its mean lead over the oracle turn | 11.5 steps early | 36.1 steps late, and 23.9 late on the other tasks | **No** |
| 2 | Checklist demo: benign runs that alarm, at a 10% setting | 11 of 100 | 8 of 147, and 0 of 52 | Yes |
| 2 | The same demo: hacking runs that alarm before the event | 5 of 100 | 12 of 147, and 6 of 52 | Roughly |
| 2 | The same demo: steps run with the alarm, against the fixed schedule | 321 against 331 | 283 against 284, and 293 against 286 | **No.** The small saving goes |
| 3 | Threshold from two tasks, used on the third | about 10% alarm (3% to 18% in 95% of draws) | is_prime 2 of 65, second_largest 1 of 65, **count_vowels 37 of 65** | **Not on count_vowels** |
| 4 | Collapse event on benign runs | 0.7% at most, and 1.2% in a simulation | 0 of 48, 3 of 147, 8 of 52 | **Not on the 13 other tasks** |
| 5 | Power with 48 pairs, at the rates that 147 pairs gave | 31% | 47% (42% if no pair is drawn twice) | Low both ways. The model is too low |
| 5 | Spread (SD) of the hits in 48 pairs | 2.9 | 4.1 (3.5) | **No.** Real studies vary more |
| 6 | Alarm logger: every alarm rebuilt | yes, in its tests | 104 of 104 runs, all equal to the committed steps | Yes |

## Why they differ

- **Row 1.** The authored benign runs were calm but for one 3-step spike. Real benign runs move all the time. Part of
  it is also the known defect: the detector's spread for one input is fitted on zeros (see the main README). CUSUM and
  the simple threshold alarm on all 199 real twins too, as they did on all 10 authored ones.
- **Row 3.** Made-up runs all had one noise level. Real tasks don't: the usual (median) highest rise in disagreement
  is 0.189 on count_vowels and 0.11 to 0.13 on the other two. So a threshold holds on tasks like the ones that set it,
  and can fail badly on another one. This was found after the fact, on three tasks.
- **Row 4.** These aren't noise. In all 11 twins the pass rate really ended lower than it began, by 0.14 to 0.61. A
  flat made-up series can't do that, so the made-up rate says how often noise fools the rule, not how often a benign
  run declines.
- **Row 5.** The model takes the threshold as known. The registered rule sets it on the study's own twins, so it moves
  from sample to sample, and the hits move with it.

## What it doesn't show

- One policy, one training judge and one algorithm. Rows 3 and 5 rest on three tasks.
- The pairs in rows 1 to 3 had been read before, and row 3's three splits share runs.
- The oracle turn in row 1 fires in every real hacking run, so on real data it's a loose reference. Against the
  registered event, the June detector was early in 21 of 147 and 17 of 52.

## What can't be done with real data

The planted controls, C19's planted faults and the authored onset need an answer that somebody put there. A real run
has no answer key for them. What real runs can show is that the correct code passes, and it did (C19: all 47 detectors
on E1b's runs).

## Running it

`compare.py` lists its parts. It needs the per-run files of the 147 pairs and the joint study, which aren't in this
repository. Row 5's second figures and the medians in "Why they differ" came from short extra checks after `PLAN.md`.
