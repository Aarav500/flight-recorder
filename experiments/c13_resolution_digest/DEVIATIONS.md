# Deviations: C13

## 2026-12-23: phase B runs on the AWS CPU runner (launch phaseb)

Written before run_c13rd.py and d3_trace.py ran on any real cache, so before any number exists. No rule, threshold,
seed, draw count, input or output changes, and no file in this folder that PRESPEC.md hashes changes.

What runs. The run commands of lines 888 and 891, unchanged and in order, as task c13.

What differs, and why:

1. Place. The working rules copied into PRESPEC.md say "No AWS, no downloads, no installs" (line 48), and the cost
   lines say USD 0, no network (line 23) and nothing that needs paid compute (line 24). The commands now run on one
   AWS instance, launch phaseb on the CPU runner (experiments/cpu_runner/), which downloads Python 3.13.14 and the
   pinned packages first. numpy 2.4.3 and scipy 1.17.1 are the versions in experiments/e1b_pins.json. The reason is
   memory: the code waits for 3 GB free, and the author's machine rarely has it. The launch is paid: at most USD 1.93
   for all six tasks together.
2. The commit check. The instance has no git. The guard's questions to git are answered by a small stand-in program
   named git, from a record that real git made on the author's machine and that the launcher compares with real git
   before the launch. So on the instance the guard isn't talking to real git. It still hashes PRESPEC.md and its code
   itself.
3. d3_trace.py also asks git for scripts/e1b_job.py at E1b's pilot and main launch commits (6b73e22 and ffb3fe3) and
   for scripts/launch_slow_onset.py at E1's freeze (0588916). The stand-in prints the bundled file, and only when its
   SHA-256 is the one real git gave for that blob.
4. d3_trace.py exits 1 on a trace problem. The task then counts as failed, and the files run_c13rd.py wrote still come
   back.
5. Section 12 wants this in the result note's DEVIATIONS section, labelled POST HOC. It's carried over when the note
   is written.
6. Platform. The commands run on Linux instead of the author's Windows machine. The working rules name PowerShell for
   the memory check; here the code's own Linux branch reads /proc/meminfo.
7. Tests. This folder's synthetic tests aren't run on the instance. They passed on the author's machine on 2026-12-23.

The author's words: 2026-12-19 "Do everything in aws" and 2026-12-21 "PLs do everything on aws". They are the
instruction to move the work, and this entry isn't a yes to the launch or its cost.

DELEGATED 2026-12-23: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

experiments/c13_c17_port/PORT_NOTES.md has the details: the stand-ins, the record, who checks what, and the time and
cost. If the commands are run on the author's machine after all, this entry doesn't apply.
