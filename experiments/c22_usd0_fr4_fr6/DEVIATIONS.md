# Deviations: C22

## 2026-12-23: phase B runs on the AWS CPU runner (launch phasec)

Written before c22_run.py loaded an array of the real cache or scored anything on it, so before any number exists. No
rule, threshold, seed, draw count, input or output changes, and no file in this folder that PRESPEC.md hashes changes.

What runs. The command of line 250, unchanged, as task c22.

What differs, and why:

1. Place. The working rules copied into PRESPEC.md say "No AWS, no downloads, no installs" (line 22), and the cost
   line says USD 0, no network and no launch (line 9). The run now happens on one AWS instance, launch phasec on the
   CPU runner (experiments/cpu_runner/), which downloads Python 3.13.14 and the pinned packages first. numpy 2.4.3 and
   scipy 1.17.1 are the versions in experiments/e1b_pins.json. The reason is memory: the code waits for 3 GB free, and
   the author's machine rarely has it. The launch is paid: at most USD 1.93 for all five tasks together.
2. The commit check. The instance has no git. The guard's questions to git are answered by a small stand-in program
   named git, from a record that real git made on the author's machine and that the launcher compares with real git
   before the launch. So on the instance the guard isn't talking to real git. It still hashes PRESPEC.md and its code
   itself.
3. M5. C22 leaves M5 out, and goes on, when it can't see that C18 froze first (G5). On the instance the stand-in
   answers that question too, and the task fails if the gate file doesn't say M5 is in.
4. DEVIATIONS.sha256 holds this file's SHA-256 with CRLF read as LF, as section 10 asks.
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
