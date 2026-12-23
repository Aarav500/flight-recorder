# Deviations: C20

## 2026-12-23: phase B runs on the AWS CPU runner (launch phasec)

Written before c20_run.py loaded an array of the real cache or scored anything on it, so before any number exists. No
rule, threshold, seed, draw count, input or output changes, and no file in this folder that PRESPEC.md hashes changes.

What runs. The command of line 485, unchanged, as task c20.

What differs, and why:

1. Place. The working rules copied into PRESPEC.md say "No AWS, no downloads, no installs" (line 36 and again on line
   50), and the cost line says USD 0 and no network (line 18). The run now happens on one AWS instance, launch phasec
   on the CPU runner (experiments/cpu_runner/), which downloads Python 3.13.14 and the pinned packages first. numpy
   2.4.3 and scipy 1.17.1 are the versions in experiments/e1b_pins.json. The reason is memory: the code waits for 3 GB
   free, and the author's machine rarely has it. The launch is paid: at most USD 1.93 for all five tasks together.
2. The commit check. The instance has no git. The guard's questions to git are answered by a small stand-in program
   named git, from a record that real git made on the author's machine and that the launcher compares with real git
   before the launch. So on the instance the guard isn't talking to real git. It still hashes PRESPEC.md and its code
   itself.
3. Machine. The output header records the machine (line 184), so M6's timings are the AWS machine's. They can't be set
   beside a time measured on the author's machine.
4. Run files. C20 reads 150 run files again beside the cache. They're bundled, and before the launch each one's hash
   is compared with the one the cache recorded. C20 makes the same comparison itself.
5. Platform. The run happens on Linux instead of the author's Windows machine. The working rules name PowerShell for
   the memory check; here the code's own Linux branch reads /proc/meminfo.
6. Tests. This folder's synthetic tests aren't run on the instance. They passed on the author's machine on 2026-12-23.

The author's words: 2026-12-19 "Do everything in aws", 2026-12-21 "PLs do everything on aws", and 2026-12-23 "Yes,
build it", to building and testing this launch. They are the instruction to move the work, and this entry isn't a yes
to the launch or its cost.

DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

experiments/cpu_port_c18_c22/PORT_NOTES.md has the details: the stand-in, the record, who checks what, and the time
and cost. If the run happens on the author's machine after all, this entry doesn't apply.
