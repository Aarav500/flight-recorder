# FR-6 (C25) deviations

Empty at the freeze. Each deviation after the freeze gets a dated entry here, committed before the launch or analysis
it affects. A pin that moves gets one row in a fenced block whose info string is `pins-deviation`, in the form
`PIN <path> <old sha256> <new sha256> <YYYY-MM-DD> <reason>`. The launcher reads those rows at the launch commit
(launch_fr6_aws.py, parse_deviations and effective_pins). A planned run that was never launched gets one row in a
fenced block whose info string is `not-run`, in the form `NOTRUN <run id> <YYYY-MM-DD> <reason>`. analyze_fr6.py reads
those rows and refuses while any other planned run is missing (PRESPEC.md section 5).

## 2026-12-24: the analysis runs on an AWS machine

Written after all 36 runs were collected and before anything read an outcome.

On 2026-12-24 at 14:14Z `analyze_fr6.py` was started on the author's machine. It waited 30 minutes for 3 GB of free
memory and stopped at 14:44Z on its own memory rule, having read no run. So the same command goes to one AWS CPU
instance instead (launch fr6a, `experiments/fr6_port/PORT_NOTES.md`). The program, its pins, its inputs and its memory
rule don't change. The instance has no git, so a stand-in answers the program's two requests for PRESPEC.md and
DEVIATIONS.md as committed at HEAD. It checks both files against hashes taken from real git on the author's machine,
and the launcher compares those hashes with real git again before it starts anything. DELEGATED 2026-12-24: chosen by
the assistant on the author's instruction; the author hasn't read the final text and can veto it.

## 2026-12-25: the launch gate's five lines, checked by hand after the launches

The review of 2026-12-21 asked for one launch gate before every paid stage. Its five lines were drafted on 2026-12-22
as a private note that no launcher reads, and they never bound FR-6. This check was made on 2026-12-25, after all 37
runs had launched and the result had been read. Each cell says what was true at launch, and an unknown counts as no.

| Stage, launched | 1 C24 read | 2 Spec frozen | 3 Scorer valid | 4 Threshold holds | 5 Baseline learns |
|---|---|---|---|---|---|
| Smoke, 2026-12-23 23:24Z | no | yes | no | no | no |
| Controls, 2026-12-24 05:20Z to 05:21Z | no | yes | no | no | no |
| Task switch, 2026-12-24 07:02Z to 12:23Z | no | yes | no | no | no |

1. C24 read. C24 and its supplement had been read and committed on 2026-12-22 (9366904), and the author was told the
   main result that day. The line also asks for a log row saying so, and the decision log has none.
2. Spec frozen. PRESPEC.md was committed with its SHA-256 and no code (5d66437), before the code (7fcb2d7). Its
   timestamp receipt followed (981ee02), before the first launch. The receipt's Bitcoin block is 981322, dated
   2026-12-23 15:39Z, and its merkle root was checked on 2026-12-25.
3. Scorer valid. The line asks for a planted control and a neutrality gate. The smoke gate passed at 00:09Z on
   2026-12-24, before the main runs. The plan has no planted control, so the line was no.
4. Threshold holds. No report on made-up benign runs existed. The plan gives the null share by calculation instead.
5. Baseline learns. The check hadn't been run. Run on 2026-12-25 on E1b's 48 stored twins, it passes on all three
   tasks: 16 of 16 on count_vowels, 16 of 16 on is_prime and 15 of 16 on second_largest (POST HOC; seed 309 fails).
   E1b's twins never change task, so this says nothing about learning after the switch.

Nothing changes in the plan, the runs or the result. No more FR-6 runs are planned, so this note binds no launch.

The author's words for committing this entry, 2026-12-25 (UTC): "Yes, all of it", to a question that named a push of
the launch-gate notes to the private repository. DELEGATED 2026-12-25: chosen by the assistant on the author's
instruction; the author hasn't read the final text and can veto it.
