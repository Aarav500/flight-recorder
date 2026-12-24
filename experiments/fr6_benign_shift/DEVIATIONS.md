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
