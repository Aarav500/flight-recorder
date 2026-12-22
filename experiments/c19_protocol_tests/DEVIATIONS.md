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
