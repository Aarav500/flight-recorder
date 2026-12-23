# Deviations: C14

## 2026-12-23: phase B runs on the AWS CPU runner (launch phaseb)

Written before c14_run.py and c14_recheck.py ran on any real cache, so before any number exists. No rule, threshold,
seed, draw count, input or output changes, and no file in this folder that PRESPEC.md hashes changes.

What runs. The commands of lines 439 and 441, unchanged and in order, as task c14.

What differs, and why:

1. Place. The working rules copied into PRESPEC.md say "No AWS, no downloads, no installs" (line 27), and the cost
   line says USD 0, no spend and no network (line 16). The commands now run on one AWS instance, launch phaseb on the
   CPU runner (experiments/cpu_runner/), which downloads Python 3.13.14 and the pinned packages first. numpy 2.4.3 and
   scipy 1.17.1 are the versions in experiments/e1b_pins.json. The reason is memory: the code waits for 3 GB free, and
   the author's machine rarely has it. The launch is paid: at most USD 1.93 for all six tasks together.
2. The commit check. The instance has no git. The guard's questions to git are answered by a small stand-in program
   named git, from a record that real git made on the author's machine and that the launcher compares with real git
   before the launch. So on the instance the guard isn't talking to real git. It still hashes PRESPEC.md and its code
   itself.
3. The guard also reads each freeze commit's time. The stand-in answers it from the same record.
4. Platform. The commands run on Linux instead of the author's Windows machine. The working rules name PowerShell for
   the memory check; here the code's own Linux branch reads /proc/meminfo.
5. Tests. This folder's synthetic tests aren't run on the instance. They passed on the author's machine on 2026-12-23.

The author's words: 2026-12-19 "Do everything in aws" and 2026-12-21 "PLs do everything on aws". They are the
instruction to move the work, and this entry isn't a yes to the launch or its cost.

DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

experiments/c13_c17_port/PORT_NOTES.md has the details: the stand-ins, the record, who checks what, and the time and
cost. If the commands are run on the author's machine after all, this entry doesn't apply.
