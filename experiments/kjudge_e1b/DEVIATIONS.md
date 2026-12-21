# C24 deviations and fills (dated; written before any C24 analysis number exists)

PRESPEC.md SHA-256 (CRLF read as LF) b273a73ceaa79a4f4ded5b76c3594a40985fb4b5e5f538942fdb28de410d755e, checked
2026-12-21 against PRESPEC.sha256 before this file was written: match. The freeze check (CONTRACT 9.4) and the
module-pin check (CONTRACT 9.2) both held on the build machine that day, with real git.

DELEGATED 2026-12-21: chosen by the assistant on the author's instruction "Do everything in aws" (2026-12-19); he has
not read the final text and can veto it.

This file holds no pins-deviation block: no pinned file changes, and every pin in PRESPEC.md stands as frozen.

## 1. Where the analysis runs: the AWS CPU runner, launch cpu5 (2026-12-21)

A departure from CONTRACT.md in where the analysis runs and how it reads free memory, and none in what it computes.
CONTRACT section 7 says it "runs on CPU on this machine", and rule 0.5 names the PowerShell probe; both change
here, as items 1 to 3 below say.

What happened. The analysis (analyze_kjudge.py --run-id kjudge_e1b_a2, CONTRACT 7.11) was to run on the build
machine after launch kjudge_e1b_a2 was collected on 2026-12-18. The wrapper that waited for memory gave up after
4 hours (it wanted more free memory than the machine had), so the analysis never started and read nothing.

The author's words. 2026-12-19: "Do everything in aws", in answer to a question about jobs stuck on this machine's
memory. 2026-12-19: "Yes", in answer to "Can I launch cpu4 (J6 reads) and cpu5 (K-judge analysis) on AWS as soon as
the build passes review, worst case about USD 1.02 together?"

How it runs. Task kjudge of launch cpu5 on the CPU runner (experiments/cpu_runner/, one on-demand c7i.2xlarge in
us-east-1, CPU runner contract section 7 row (7)): `python -B experiments/kjudge_e1b/kjudge_cpu_task.py` under uv
with CPython 3.13.14, numpy 2.4.3 and scipy 1.17.1, the versions experiments/e1b_pins.json _env names. The task entry
is kjudge_needs.task_entry(); its timeout is 45 min. The wrapper runs `--run-id kjudge_e1b_a2` with every other input
at the analysis's DEFAULTS, from the bundle's copy of the repository.

What the wrapper changes, on Linux only (kjudge_cpu_task.py's header gives the detail; on Windows it patches nothing):

1. The memory probe. The analysis reads free memory with PowerShell (CONTRACT rule 0.5), which Linux lacks. The
   wrapper reads /proc/meminfo instead: free physical = MemAvailable, free virtual = MemAvailable + SwapFree, standing
   in for Windows' free commit charge (Linux's default overcommit enforces no commit limit). The thresholds (3 GiB
   physical, 3.5 GiB virtual), the 60 s waits up to 30 min, the refusal and the points where the analysis checks
   memory are unchanged. Each memory record in inputs.json gains one field, "probe", naming this source.
2. The HEAD side of the freeze check. The analysis reads PRESPEC.md, PRESPEC.sha256, this file and every pinned file
   at HEAD with read-only git; the bundle carries no git history. kjudge_head_record.json holds, for each of those
   paths, the LF SHA-256 of its blob at HEAD (or null when HEAD has none), read with read-only git on the build
   machine as the last step before the launch, after every other file here is committed (so this file is at HEAD in
   it), and the commit it was read at. On the instance the freeze check gets, for a
   path the record says HEAD holds, the bundled file when its LF SHA-256 equals the record's value, and otherwise
   bytes that match no pin, so the freeze fails and the analysis refuses; for every other path it gets nothing, as
   git gives for a path not at HEAD. Everything else in the freeze check runs as written: the PRESPEC.md hash, the
   DRAFT check, every pin compared with the bundled file, and the module-pin check. Right before --submit, on the
   build machine, the record is checked against read-only git at HEAD (kjudge_needs.head_problems, also a test), and
   on the instance the wrapper refuses to start when any bundled file differs from the record.
3. One added report line. report.txt gains one [BOOKKEEPING] line naming 1 and 2, the record's commit and the
   wrapper's LF SHA-256, so the output says where and how it ran and which patch code ran. With the "probe" field
   of item 1, that is every change to the outputs.

The child process starts from `python -c` and imports only analyze_kjudge and what it imports, so the analysis's
module-pin check (CONTRACT 9.2), which fails on any loaded repository module that is not pinned, passes. That check
does not cover the patch code itself: it comes from kjudge_cpu_task.py, which is unpinned, and runs inside the
analysis process from -c, where the check cannot see it. The report line in item 3 names its LF SHA-256 for that
reason, and tests on the build machine run the patched analysis on a synthetic fixture and compare every number
with the unpatched analysis.

Inputs the bundle holds besides the pinned files: experiments/phase2/phase2_grid.json (opened at import by the
analysis code e1_primary imports; not pinned, found with an audit hook on 2026-12-21), experiments/e1b_pins.json,
runs/e1b/main (whole), runs/e1b/j3/qwen25_7b.json and its MANIFEST.sha256, runs/kjudge/launches.json and
runs/kjudge/results/kjudge_e1b_a2 (whole). The bundle goes only to the private bucket.

Downloads. As on every CPU-runner launch, the instance installs uv, CPython 3.13.14, numpy 2.4.3 and scipy 1.17.1
from their public indexes. CONTRACT rule 0.9 approved only the four judges' weights as downloads for the build; the
author's 2026-12-19 "Yes" to launching cpu5 covers these, on the instance only. Nothing is downloaded to this
machine.

Outputs: experiments/kjudge_e1b/out/ and runs/kjudge/derived/out/, collected back by the runner's --collect.

Unchanged: every rule, threshold, estimand, label, input and output file name of PRESPEC.md; every rule of
CONTRACT.md except the two named at the top of this section; and analyze_kjudge.py and every other pinned file,
byte for byte.

What was known when this was written. Launch kjudge_e1b_a2 had been collected, so its result files' names and sizes
were on disk. This port opened none of them and no C24 analysis has run, so no C24 analysis number exists.
