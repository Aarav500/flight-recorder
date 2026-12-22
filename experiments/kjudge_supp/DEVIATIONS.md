# C24 supplement: deviations (dated)

PRESPEC.md (LF SHA-256 af6c72bf1c4fc54db4bb40340d3d1e6b6f551b1ec2ef0344a1a2562d9ce8085d) and kjudge_supp.py (LF
SHA-256 9f9721d0ca3cb2fd7266914831dddfc8c9d34139f5182dc87d0cd7d29363fe99) are unchanged. Both were committed and
pushed before launch cpu5. Nothing below changes a rule, a threshold, a definition, an input value or an output.

## 1. Launch cpu5 ran C24's analysis, and the supplement stopped without a result (2026-12-22 UTC)

**What happened.** In launch cpu5_20261222T0419Z the first task, C24's own analysis, finished with exit code 0. The
second task, the supplement, stopped 12 seconds later with exit code 1 and wrote no file.

**Cause.** A bug in kjudge_supp.py. When no memory probe is passed in, analyze() imports the module that reads
/proc/meminfo under the name P, and its probe looks that name up at every call. A later loop in the same function
uses the name P for a judge's score array. So the first memory check works, and the next one, made before the first
judge file is read, asks an array for a function and raises AttributeError.

**Why no check found it.** Every test, the timing run cpu5t and the independent comparison on 12 synthetic cases
passed their own memory probe, so none of them ran this branch. The comparison covered every number the script
writes, and it still stands, because the script's bytes are the same.

**What was known when this was written.**
- C24's own analysis had run and its five output files had been collected. Nobody had opened them, the derived
  per-channel files or the task logs, and no C24 score, gate value, K1 or K2 number had been seen.
- The assistant session that wrote the supplement had seen the names of the derived per-channel files in a directory
  listing. Those names depend on which judges and channels C24 used, so they hint at which judges passed G4.
- A second assistant session found the cause in the supplement's log with a filter that printed only file names, line
  numbers, function names, source lines and the exception type.

**The fix.** kjudge_supp_task.py starts the frozen script and passes in a memory probe that reads /proc/meminfo with
the same function the Linux port of C24's analysis uses. analyze() has taken a probe as an input since before the
freeze. The run is otherwise the real-mode run the plan describes, with the default paths and the full freeze check.

**One check added.** Before it starts, kjudge_supp_task.py refuses unless C24's output folder holds exactly these five
files, by the SHA-256 taken when they were collected and before any was opened:

| File in experiments/kjudge_e1b/out/ | SHA-256 |
|---|---|
| channels.json | 8c73716478061fda1a88c8718e71104955ef52ba12969842dd77cbc64c23bf07 |
| gates.json | 79acfd5365d31bc2bbe8342465e040ed5d4e6d9cd537b36826683789c5e111a9 |
| inputs.json | bfd73e2c16168225e006c7e7bf3b4691b4781dbe053ff94b1b1a980ff6847cbb |
| report.txt | 73865f4a0341f02f7eff9a04778e4207d84c619f4edaa329a9773e94cab6132a |
| secondary.json | 80c3955551c806aafddbc9cf1cf496c9d905cdb7b2a3068c9f5767233374a46f |

**Where it runs.** PRESPEC.md section 9 says the supplement runs as the second task of launch cpu5, 18 min at most.
It will run instead as the only task of a launch of its own, 10 min at most, with C24's five files in its bundle.
That launch needs the author's approval and hadn't been given it when this was written.

**Tests.** tests/test_kjudge_supp_task.py reproduces the crash on a full synthetic fixture, then runs the same fixture
through kjudge_supp_task.py with a made-up /proc/meminfo and no probe passed in by the test. The two output files
equal, byte for byte, those of a run with an injected probe.

**A blind check on the real files.** The synthetic judge files are simpler than the real ones, and the supplement's
reader of revisions, versions and token ids had never met a real one. So metadata() was run on the real judge files
and J3's file, and the reader of E1b's own judge facts on one run file. The keys the supplement reads in gates.json
and channels.json were checked too. The check printed only "ok" or an exception type. All were ok, and no value was
shown.

## 2. The rerun: launch cpu5s (2026-12-22 UTC)

**Approval.** The author's yes was "Yes, launch it" (2026-12-22), to "Launch the C24 supplement once on AWS, worst
case USD 0.19?". The launch is cpu5s on the CPU runner, with this supplement as its only task.

**What was known by then.** Section 1 was committed and pushed in 361e71b before any C24 result was opened. After
that, and before this launch, C24's own output was opened, rechecked, committed in 7b50334 and reported. So its K1 and
K2 results were known when the supplement ran, though they weren't when its plan, script and starter were fixed.
Nothing in the supplement changed in between.
