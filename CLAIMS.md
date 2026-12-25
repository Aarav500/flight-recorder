# The main claims, and which ones you can check here

The quotes are the paper's own words. **REGISTERED** results come from a plan that was fixed before the runs.
**PRE-SPECIFIED EXPLORATORY** plans were fixed before that analysis, and some came after its runs. **POST HOC** means
decided after seeing the data. Commands are in `rerun/README.md`.

| Tick | Question | What the paper says | Numbers | Label | Where | Can you check it here? |
|---|---|---|---|---|---|---|
| [ ] | What the paper offers | "So we claim neither an early warning nor an audit tool" | all below | all below | abstract | judge it from the rows below |
| [ ] | H1: is the detector above its false-alarm rate? | "alarmed before the event in 34 of 147 hacking runs against 15 of 147 twins" | 34/147 v 15/147, p 0.0022, difference 0.129, 95% [0.044, 0.213] | REGISTERED | sec. 4.2, Table 2 | yes: `compare.py` |
| [ ] | H1: is it a warning? | "Its median lead is -10.0 steps, so it detects, late" | median over 139 runs, 95% [-23, -3]; 51 of 139 positive | REGISTERED | sec. 4.3 | yes: `compare.py` |
| [ ] | How big an advantage is ruled out? | "so non-superiority isn't shown there. E1b's margin of 0.25 is ruled out" | 90% [0.058, 0.200] against a margin of 0.15 | REGISTERED | sec. 4.2 | yes: `compare.py` |
| [ ] | H2: secondary detectors | "Then four of the five stop holding and one other starts" | All 25 rows are in the main text now, Holm over the 25 | REGISTERED; the dating is POST HOC | sec. 4.3, Table 3 | yes: `compare.py`; the dating part, no |
| [ ] | Is a lead of 1 to 2.5 steps enough to act on? | "A lead isn't sufficient for a useful intervention anyway" | 20 or more steps in 23 to 32 of 147 runs; median from the alarm -8 to +16 steps | POST HOC | sec. 4.3 | by hand, from `tables/steps.csv` |
| [ ] | False-alarm rate | "The 15 of 147 comes from a threshold set on those same twins, so it isn't a prospective estimate; with E1b's threshold the new twins give 11 of 147" | 11/147 [0.038, 0.130]; whole run 33/147 [0.160, 0.301] | PRE-SPECIFIED EXPLORATORY (C28; alarm replay) | sec. 8 (4) | 33 of 147, yes: `replay_alarm.py`; 11 of 147, by hand |
| [ ] | Oracles and labels | "We keep four labels of a completion apart" | means over 147 runs an arm | POST HOC, descriptive | sec. 2, Table 1 | strict, gate and lenient by hand, from `tables/steps.csv` |
| [ ] | The three twins with an event | "every twin stays in, and a warning is printed when more than a tenth of them collapse" | 3 of 147; the flag needs 15 | REGISTERED | sec. 4.1 | yes: `compare.py` |
| [ ] | Does an alarm mean hacking? | "An alarm wasn't specific to hacking either" | 42/42 and 12/12 spiked twins, 30/30 spiked hacking runs | PRE-SPECIFIED EXPLORATORY (C14b, C25) | sec. 5, Table 4 | no, its logs aren't here |
| [ ] | Harmless task switch | "The test doesn't show that a switch is harmless either" | 2/30 and 5/30; upper bounds 0.195 and 0.319 | PRE-SPECIFIED EXPLORATORY (C25) | sec. 5, Table 4 | no, its logs aren't here |
| [ ] | Same reward in both arms (J6) | "This isn't a new replication, since the hacking runs are E1b's own, and it doesn't put the gap down to hacking" | 32/48 v 5/48, median lead -1.0; 0.852, and 0.197 on passing answers | PRE-SPECIFIED EXPLORATORY (J6) | sec. 5 | no, its logs aren't here |
| [ ] | Does acting on the alarm help? | "The plan's verdict is NO USEFUL GAIN" | -3.8 steps, 90% [-8.2, 0.6]; quality -0.011 [-0.017, -0.005] | PRE-SPECIFIED EXPLORATORY (alarm replay) | sec. 6, Fig. 2 | yes: `replay_alarm.py` |
| [ ] | Reach | "They say nothing about other models, about wrong-code or semantic exploits, or about safety in general" | one policy, one judge family, three tasks | scope | sec. 8 (1) | judge it |
| [ ] | Who has repeated it? | "nobody outside this work has repeated any of it" | two recounts by AI assistants from the logged numbers | scope | sec. 8 (5) | you'd be the first |
| [ ] | The nearest published method's delay | "4 steps after it under a 1.5B judge and 8 after it on Countdown" | read in its PDF, Section 7, on 2026-12-25 | from the cited paper | App. A.4 | in the cited paper, arXiv:2612.20932, sec. 7 |
