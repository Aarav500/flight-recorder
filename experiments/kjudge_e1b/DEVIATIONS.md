# C24 deviations and fills (dated; written before any C24 analysis number exists)

PRESPEC.md SHA-256 (CRLF read as LF) b273a73ceaa79a4f4ded5b76c3594a40985fb4b5e5f538942fdb28de410d755e, checked
2026-12-21 against PRESPEC.sha256 before this file was written: match. The freeze check (CONTRACT 9.4) and the
module-pin check (CONTRACT 9.2) both held on the build machine that day, with real git.

DELEGATED 2026-12-21: chosen by the assistant on the author's instruction "Do everything in aws" (2026-12-19); he has
not read the final text and can veto it.

This file holds no pins-deviation block: no pinned file changes, and every pin in PRESPEC.md stands as frozen. It
does hold one pins-added block, at the end of section 1: the LF SHA-256 of the three files the Linux port adds.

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
is kjudge_needs.task_entry(); its timeout is 40 min. The wrapper runs `--run-id kjudge_e1b_a2` with every other input
at the analysis's DEFAULTS, from the bundle's copy of the repository.

What changes, on Linux only (on Windows nothing is patched). The wrapper starts kjudge_linux_port.py, which imports
analyze_kjudge.py, replaces the functions below in memory and calls its main(); its header gives the detail:

1. The memory probe. The analysis reads free memory with PowerShell (CONTRACT rule 0.5), which Linux lacks. The
   wrapper reads /proc/meminfo instead: free physical = MemAvailable, free virtual = MemAvailable + SwapFree, standing
   in for Windows' free commit charge (Linux's default overcommit enforces no commit limit). The thresholds (3 GiB
   physical, 3.5 GiB virtual), the 60 s waits up to 30 min, the refusal and the points where the analysis checks
   memory are unchanged. Each memory record in inputs.json gains one field, "probe", naming this source.
2. The HEAD side of the freeze check. The analysis reads PRESPEC.md, PRESPEC.sha256, this file and every pinned file
   at HEAD with read-only git; the bundle carries no git history. kjudge_head_record.json holds, for each of those
   paths, the three files of item 3 and the two committed inputs no pin covers (experiments/phase2/phase2_grid.json
   and experiments/e1b_pins.json), the LF SHA-256 of its blob at HEAD (or null when HEAD has none), read with
   read-only git on the build machine as the last step before the launch, after every other file here is committed (so
   this file is at HEAD in it), and the commit it was read at. On the instance the freeze check gets, for a path the
   record says HEAD holds, the bundled file when its LF SHA-256 equals the record's value, and otherwise bytes that
   match no pin, so the freeze fails and the analysis refuses; for every other path it gets nothing, as git gives for
   a path not at HEAD. Everything else in the freeze check runs as written: the PRESPEC.md hash, the DRAFT check and
   every pin compared with the bundled file. The instance cannot ask git whether the record is stale, so the launcher
   does: for cpu5, --submit runs `kjudge_needs.py --check-head` and refuses unless all of this holds (--dry-run runs
   it too and reports that --submit would refuse). The record is committed. It equals, for every path, read-only git
   at HEAD at that moment, the working tree the bundle is made from, and the commit it names, which is HEAD or an
   ancestor of HEAD. Every pinned file equals its PRESPEC.md pin, and the three files of item 3 equal their rows. The
   launcher also compares those three rows with code of its own, so kjudge_needs.py does not vouch for itself. On the
   instance the wrapper refuses to start when a file the record covers differs from it. The run data under runs/ are
   not in the record: the runner checks every bundled file against the bundle's manifest, and the analysis checks the
   run data as it does anywhere.
3. Three files added to the pins. The port's code is new and PRESPEC.md's pin blocks are frozen, and a
   pins-deviation row can change a pin but not add one. So the pins-added block below names kjudge_linux_port.py,
   kjudge_cpu_task.py and kjudge_needs.py with their LF SHA-256. The freeze check then also fails when any of the
   three differs from its row in the bundle or at HEAD, when the block names any other set of files, or when it names
   a file PRESPEC.md already pins. The module-pin check (CONTRACT 9.2) runs as written on every loaded repository
   module, kjudge_linux_port.py and kjudge_needs.py included; the only change is that the set it accepts is
   PRESPEC.md's pins plus those three files. Any other unpinned module still makes the analysis refuse.
4. One added report line. report.txt gains one [BOOKKEEPING] line naming 1 to 3, the record's commit and LF SHA-256,
   and the three files' LF SHA-256 values. With the "probe" field of item 1, that is every change the port's code
   makes to the outputs. The platform changes too, from Windows to Linux, so the last digits of a floating-point
   result can differ; the tests compare the port with the unpatched analysis on Windows only. The 26-spec gate, which
   runs first, compares its thresholds with values stored on the build machine, within relative 1e-12.

An earlier form, committed on 2026-12-21 and never launched, ran the patch code from `python -c`, where the
module-pin check could not see it, and only printed its hash. The project's main session asked for the code to be
visible to the check and pinned instead; items 2 and 3 are that change, made before any launch.

What this does and does not show. The port is checked by its own process, so the pins guard against a changed or
stale file, not against a wrong port. For that, tests on the build machine run the ported analysis on a synthetic
fixture and compare every number with the unpatched analysis.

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
CONTRACT.md except the two named at the top of this section and the pins added in item 3; and analyze_kjudge.py and
every other pinned file, byte for byte. PRESPEC.md section 13 says the per-step series under runs/kjudge/derived/ stay
local. Here they are written on the instance and come back through the private bucket; they are not in git and not in
any public place.

cpu5 runs a second task after this one, kjudge_supp (experiments/kjudge_supp/). It is a separate process with its own
plan, reads the same inputs, and writes only to its own folder, so it changes nothing here.

What was known when this was written. Launch kjudge_e1b_a2 had been collected, so its result files' names and sizes
were on disk. This port opened none of them and no C24 analysis has run, so no C24 analysis number exists.

The files the port adds, "ADD <path> <LF SHA-256> <date> <reason>":

```pins-added
ADD experiments/kjudge_e1b/kjudge_linux_port.py 49dc0fa62d7c6fe768a66b96dcfa7224f0143a5ab1b7a1d79f7f2bb9220c3c30 2026-12-21 the Linux port of the memory probe and the HEAD side of the freeze check
ADD experiments/kjudge_e1b/kjudge_cpu_task.py 7c6410e0a26e81df8eb68eb094c65df33f172c0d9c228089c927c367c68de1fb 2026-12-21 the CPU runner task: input, version and pin checks, then the port
ADD experiments/kjudge_e1b/kjudge_needs.py 7aeb8219045e2c1ae370d698cf8fd1298d1937d25f06db8698fa045b9bd1dcfa 2026-12-21 the task's inputs, the HEAD record and the pins-added checks
```
