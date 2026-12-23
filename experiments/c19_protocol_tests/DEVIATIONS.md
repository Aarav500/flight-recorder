# C19: deviations from the frozen pre-spec

PRESPEC.md is frozen (commit c5e1778) and isn't edited. Each entry says what changed, why, and when it was written.

## D1. The third blinded run moves to an AWS machine

Written on 2026-12-22 (UTC), before the run and before any C19 run used seeds 9 to 13.

- **What section 6b says.** The main session runs it "on this machine, under the memory rule, with no other C19
  process running".
- **What changes.** The main session starts it on one AWS machine instead (c7i.2xlarge, Linux, 16 GB), on the author's
  words "Start it on aws" (2026-12-22). The files are in experiments/c19_aws/. Python 3.13.14, numpy 2.4.3 and
  scipy 1.17.1 are the versions this PC has. Nothing else runs on that machine, so the memory rule isn't applied there.
- **Added before the study.** The job first runs the same command at full size on seed 0, into a temporary folder.
  C19's tests already use seed 0. The job prints the trial's exit code and time, and drops its output. If the trial
  fails, or if five more seeds plus 10 percent wouldn't fit in the 240 minutes, the job stops and seeds 9 to 13 stay
  unused. This is about time and crashes only: no verdict of the trial is shown or used.
- **What doesn't change.** The seeds, the code, the data recipe, the command, the blinding, the predictions and the
  stop rules. The freeze file was written on this PC with the command in section 6b, on the code of commit 1a5cc35,
  and is shipped as it is. The study refuses to start if a file it lists differs.
- **What it could affect.** Linux and Windows builds of numpy and scipy can differ in a number's last digits. The
  runs aren't compared number by number: the study reports verdicts against section 4's predictions.
- **Partial output.** The study's log holds verdict letters under opaque ids, and it's stored with the launch. Nobody
  opens it before verdicts.sha256 is back. If the study crashes or runs out of time, the partial output is kept and
  reported, as section 6b says, and seeds 9 to 13 count as used.

## D2. Phase B runs on the AWS CPU runner (launch phasec)

Written on 2026-12-23 (UTC).

Written before c19_run.py --real loaded an array of the real cache or scored anything on it, so before any number
exists. No rule, threshold, seed, draw count, input or output changes, and no file in this folder that PRESPEC.md
hashes changes.

What runs. The --real command in c19_run.py's own docstring, unchanged, as task c19, after a trial on made-up data.

What differs, and why:

1. Place. The working rules copied into PRESPEC.md say "No AWS, no downloads, no installs" (line 46), and the cost
   line says USD 0, no network and no spend (line 30). The run now happens on one AWS instance, launch phasec on the
   CPU runner (experiments/cpu_runner/), which downloads Python 3.13.14 and the pinned packages first. numpy 2.4.3 and
   scipy 1.17.1 are the versions in experiments/e1b_pins.json. The reason is memory: the code waits for 3 GB free, and
   the author's machine rarely has it. The launch is paid: at most USD 1.93 for all five tasks together.
2. The commit check. The instance has no git. The guard's questions to git are answered by a small stand-in program
   named git, from a record that real git made on the author's machine and that the launcher compares with real git
   before the launch. So on the instance the guard isn't talking to real git. It still hashes PRESPEC.md and its code
   itself.
3. The trial. J1 T2(b) scores each target again in a child process, which refuses to open any file it doesn't expect.
   That child has never passed on Linux: when this folder's tests ran there on 2026-12-22, fpi_harness.py was missing
   from the bundle. So the task first runs the same --real command on a small made-up cache (the cache folder's
   fixture, seed 3, E1b only), in a temporary folder that is deleted afterwards. If any part doesn't run, any check
   raises, or the child process disagrees on a target, the real command isn't started. The trial changes nothing in
   this folder and its output isn't kept. D1 did the same before its study.
4. What fails the task afterwards. A FAIL, or an ERROR short of all five checks, is kept and doesn't fail the task, as
   lines 299, 663 to 668 and 700 to 711 have it. A T2(b) FAIL or any ERROR is checked for a machine cause before it's
   written up as a finding. The task counts as failed when a verdict is missing: the output isn't complete, one of the
   three hook modules has no row, the scan doesn't list the six lanes without a hook, a row has no checks, a target
   couldn't be scored at all, the child process or the leak screen didn't run, or the child was refused a file outside
   the scoring.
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
