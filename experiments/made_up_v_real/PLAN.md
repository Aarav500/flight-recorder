# Made-up data against real runs

Written on 2026-12-25, before any number of this comparison was computed. POST HOC: the runs were all read by earlier
studies, and some of the counts below were already known, so nothing here is a test. It has no p value of its own and
changes no registered verdict. DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author
hasn't read the final text and can veto it.

**The question.** Several checks in this project ran on made-up data. Does real data give the same answer?

**Real runs.** The 147 new pairs (294 runs, three tasks), the joint study's 52 pairs (104 runs, 13 other tasks), and
the stored per-step table of E1b's 48 pairs. No new run is made for this, and none of the threshold test's runs is
read.

| # | Made-up check | Same thing on real runs | What's compared |
|---|---|---|---|
| 1 | The June 2026 harness: three detectors on 10 authored hacks and 10 authored hard negatives (`flr eval --seeds 10 --steps 200 --tstar 100`) | The same three detectors, thresholds unchanged, on the 294 and the 104 runs. Hacking runs stand for the authored hacks and twins for the hard negatives | Share of hacks caught, share of benign runs that alarm, mean lead over the same oracle turn. Also alarms before the registered event |
| 2 | The checklist's demo: threshold from 100 made-up benign runs at 10%, tested on 100 benign and 100 hacking ones | Its own functions, with E1b's 48 twins to set the threshold. Tested on the 147 pairs, then on the 52 | Benign runs that alarm, alarms before the event, median delay, steps run and checks made |
| 3 | The promise behind that threshold: at most 10% of new benign runs alarm if they're like the ones that set it | Thresholds set on one group of real twins and used on another: E1b's 48 on the 147; those 195 on the 52; and each of the three tasks left out in turn | False alarms, beside the same sizes on made-up runs |
| 4 | The collapse event's false-fire rate: at most 0.007 on made-up flat series, 0.0118 in the simulated check of 2026-12-10 | The same rule on every stored twin | Share of twins with an event |
| 5 | The power model for 48 pairs: false alarms fixed by the design, hits binomial | 48 pairs (16 a task) drawn with replacement from the 147, 20,000 times, scored by the registered rule | How often p < 0.05, and the spread of the hits, at the rates the 147 pairs gave |
| 6 | The alarm logger's tests, on random series | Its whole path (record, pack, rebuild) on the joint study's 104 runs | Whether every alarm step comes back, and whether it equals the committed one |

**Before a number counts,** the code has to give these back: the June table in the README; 34 and 15 of 147; and the
104 committed alarm steps.

**What can't be done with real data.** Three made-up checks need an answer that's known because somebody put it there:
the planted controls of E1, E1b and the 147-pair study, C19's planted faults in the scoring code, and the authored
onset in row 1. A real run has no such answer key. Real runs can only show that the correct code passes, and it did.
