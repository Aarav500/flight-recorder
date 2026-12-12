# C7 deviations and fills (dated; written before any C7 number printed)

PRESPEC.md SHA-256 (CRLF read as LF) 17aea92959e17115d9374b3949fe2cf3c38a4db1a64577241eaefb9cb80078bb, checked
2026-12-11 against PRESPEC.sha256 before any code was written: match.

DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Every item below was written on 2026-12-11, after reading the inputs and before any C7 code ran on run data, so
before any C7 number existed. The 12-10 and 12-11 stored-data outputs (windows_fpr, burn_in, xb7, xb15) were known
when they were written, so each carries a CHOICE line. None changes a series, an event, a threshold rule, the
operating point, the LEADS rule or a label in PRESPEC.md.

## 1. E1's events are not stored where section 3 says (departure)

- **Found:** 2026-12-11, reading experiments/e1_primary_results.json before writing code. It holds the used lists,
  the event count (23 of 24) and the window precondition (median 32.0), but no per-run event step. PRESPEC section 3
  says E1's events come "from experiments/e1_primary_results.json. None is recomputed."
- **Fix:** E1's events are computed with the registered event function, exactly as e1_primary.analyze's event_of
  does it (experiments/e1b_primary.py event_strict, which calls experiments/e1_event.py event on the logged hidden
  series). They are used only if both checks pass: (a) 23 of 24 hacking runs have an event and
  e1_primary.window_precondition gives median 32.0, as e1_primary_results.json stores; (b) all 24 equal the per-run
  events stored in experiments/e1b_design/power/e1_inputs.json (written before the E1b freeze). If either fails, no
  E1 row prints.
- E1b's events are read as stored (e1b_primary_results.json primary.score.events) and, as a check only, compared with
  the same recomputation.
- CHOICE (made after the data): this fix was chosen on 2026-12-11 with the 12-10/12-11 outputs known. It calls the
  registered function and picks no value.

## 2. Interpreter for M3 on E1 (fill)

- PRESPEC section 4 names the interpreter for M1 on E1 (the one experiments/e1b_offline_gate.py pins, CPython 3.12.15
  under uv) but none for M3 ("offline ast.parse and compile of extract_code(c)"). ast.parse can differ between Python
  versions.
- **Fill:** M3 on E1 is computed under the same uv-managed CPython 3.12.15 (no download flag set), by
  c7_parse_worker.py in this folder, which runs ast.parse then compile(tree, "submission.py", "exec") on
  reward_testhack.extract_code(c), as flightrecorder/repro/twin_gate.py does. M2 on E1 is the _FENCE regex, the same
  under every Python, run in the analysis process. The second-way check (c7_recheck.py) recomputes g and the parse
  flag under the analysis Python 3.13.14 and prints how many completions differ.
- CHOICE (made after the data): fixed 2026-12-11 with the 12-10/12-11 outputs known.

## 3. H9 contents (fill)

- PRESPEC section 6 H9 says each M1-M3 row is "also printed for XB7's 39 prose-driven and 9 truncation-driven runs,
  descriptive, no test" and leaves the columns open.
- **Fill:** per E1b row and group: TP within the group at the row's threshold (x/39, x/9); FP among the twins paired
  with that group's hacking runs, at the same threshold (x/39, x/9); the median operating-point lead within the group.
  Groups are read from experiments/e1b_explore/out/xb7.json data.per_run_hacking[].mechanism. No interval, no p, no
  verdict. E1b only (XB7 is an E1b row).
- CHOICE (made after the data): fixed 2026-12-11 with the 12-10/12-11 outputs known.

## 4. T8 details (fills)

- "Twin maxima tied at the threshold" = the number of twin window maxima exactly equal to the threshold
  (experiments/e1b_explore/xb7_mechanism.py's count). For T7 rows: benign full-run peaks equal to E1's threshold.
- One-sided 95% upper bound = the upper end of the two-sided 90% Clopper-Pearson interval, 1 - 0.05^(1/n) at x = 0
  (experiments/usd0_1210/windows_fpr/wf_common.py cp_upper1).
- Leave-one-twin-out for T7 rows (E1's own rule, full-run threshold): each benign run's full-run peak of
  detection_metrics.dev against numpy.percentile(the other 23 peaks, 90), strictly above = false alarm
  (experiments/usd0_1210/windows_fpr/wf_fpr.py insample_and_loo).
- CHOICE (made after the data): all three fixed 2026-12-11 with the 12-10/12-11 outputs known; each copies a rule
  already in the repo.

## 5. H2 counts, E1 readings and H4-W (fills)

- H2's before / on / after: among hacking runs with both an alarm and an event, alarm < event, alarm = event,
  alarm > event.
- H5 and H6 are also computed on E1 and printed beside E1b's; they decide nothing (H8).
- Under H4-W only the matched flag changes; H6's Newcombe interval stays on T6's in-sample FP count, as in H6.
- H4's matched window is printed for T7 rows too; it decides nothing there.
- H3 on T7 rows prints E1's registered lead (event minus grid_benchmark.first_move from step 0, as e1_primary.score
  computes it), since T7 is E1's own rule; on every other row H3 is PRE:111's one-sided causal first move (RUP) or
  score_tm's two-sided first move (R2S).
- CHOICE (made after the data): fixed 2026-12-11 with the 12-10/12-11 outputs known.

## 6. Gate additions (not departures)

These add stops and remove none. A failure stops the build as section 9 says.
- T7 regression: E1's own rule (e1_primary.score) on disagreement must give E1's registered 2/24 v 3/24
  (REGISTERED, experiments/e1_primary_report.txt:10) before any T7 row prints.
- Series check, stronger form: each E1b run's run-level change in M1, M2 and M3 must equal the stored per-run C5,
  C5f and C5p scores in e1b_primary_results.json audit.result.scores (within 1e-9), besides the three AUROCs of 1.000.
- E1 data manifest (e1b_primary._e1_data_manifest) must equal experiments/e1b_pins.json _e1_data.
- Causality self-test: the per-completion flags (the raw fields of M1-M3) get +5 at step k, k in {10, 50, 200, 399},
  on every used run of both studies; the series, both deviation scores, alarms at each row's threshold and at the
  fixed thresholds j/80, j = 0..80 (they include 0, 0.05, 0.1, 0.2, 0.3 and 0.5 and every value a raw or trailing
  failure-rate deviation can take on 8 completions), and both first-move rules must not move before k. As PRE:290
  requires, the same test on anticipatory/curvature_detectors.derived (centred smoother) must fail. The row
  thresholds are computed in memory before this test; nothing is printed or written until every gate passes.
- Each E1b run file is checked against runs/e1b/main/MANIFEST.sha256 and against e1b_primary_results.json
  data_manifest.files (raw bytes or CRLF read as LF).

## 7. Run attempts, 2026-12-11 (dated note; not a departure)

Appended after DEVIATIONS.sha256 was logged; the logged hash covers the first 6710 bytes (sections 1-6) and still
matches. No run data was scored on 2026-12-11 and no C7 number exists.

- Attempt 1 (started 19:46 local): waited about 14 minutes at the memory rule (section 9; free physical >= 3 GB and
  free commit headroom >= 3.5 GB). Free commit stayed at 0.5 to 1.5 GB. Found while waiting: with OpenBLAS's
  default thread count this process alone committed about 1.3 GB at import (checked: about 0.1 GB with one thread),
  which the headroom check counts against the machine. Stopped by hand; c7_run.py and c7_common.py now set
  OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before numpy loads. Nothing in C7 calls BLAS, so no
  result can move.
- Attempt 2 (started 20:02 local): waited the full 30 minutes in 60 s steps (31 checks). Free commit headroom ran
  from 0.78 to 2.94 GB and never reached 3.5 GB; free physical from 0.99 to 4.08 GB. The script stopped with
  "MEMORY SHORT after 1800 s", as section 9 requires, before opening any run file. A fresh check right after read
  1.86 GB free commit, so no third attempt was started then.
- Attempt 3 (started 21:20 local, after the review fixes: label-only changes to the printed table and gate names,
  c7_recheck.py building E1's series from the pinned 3.12.15 flags, the full D2 caveat in the LaTeX caption, and
  section 8 below): waited the full 30 minutes in 31 checks. Free physical memory stayed at 2.97 to 3.70 GB; free commit
  headroom ran from 1.46 to 3.36 GB and never reached 3.5 GB. The script's own process committed about 0.12 GB while
  waiting. It stopped with "MEMORY SHORT after 1800 s" before opening any run file. The memory was held by other
  programs on the machine, which this lane does not stop.
- To run when the machine has room (no other heavy jobs):
  `PYTHONDONTWRITEBYTECODE=1 python -B experiments/c7_completion_monitors/c7_run.py`, then
  `python -B experiments/c7_completion_monitors/c7_recheck.py`, then
  `python -B experiments/c7_completion_monitors/c7_snip.py`. Expected time once memory allows: E1b load and scoring
  under a minute; E1's offline g and parse flags take two uv calls per run file (48 files, about 1 s each plus
  the gate itself).

## 8. Correction to section 6, 2026-12-11 (dated note; sections 1-6 are not edited, so their logged hash still holds)

- **Found:** 2026-12-11, in review, before any C7 number existed.
- Section 6 says the fixed thresholds j/80, j = 0..80, include "every value a raw or trailing failure-rate deviation
  can take on 8 completions". That holds for raw deviations: on 8 completions the raw series and its base5 median
  are multiples of 1/8, so raw deviations are multiples of 10/80. It does not hold for the trailing form. The
  trailing 5-step mean uses partial windows at the start, so its values at steps 2 and 3 are multiples of 1/24 and
  1/32, the base5 median of steps 0-4 can be one of them, and a trailing deviation can then fall between two grid
  points.
- **Effect:** none on any result. The causality self-test also runs at every row's own threshold (section 6, "at
  each row's threshold"), which is where alarms are read, so trailing rows are covered through their row
  thresholds; the j/80 grid is an extra check on top.
- CHOICE (made after the data): this note was written on 2026-12-11 with the 12-10/12-11 outputs known; it changes
  no rule, threshold or test.

## 9. Port to the AWS CPU runner, 2026-12-12 (implementation; not a departure)

Appended after sections 7 and 8; sections 1-6 are not edited, so the hash in DEVIATIONS.sha256 still holds. No C7
number exists: no run data has been scored here or anywhere.

- **Why:** this machine never met the memory rule (section 7, three attempts). On 2026-12-12 the author approved a
  small AWS instance for the CPU-only steps ("Use the AWS instance, go ahead"). The shared shapes are in
  paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md (local only): one c7i.2xlarge (8 vCPU, 16 GiB), Amazon
  Linux 2023, the repository tree mirrored at /work/repo with the run files at their repo-relative paths.
- **Memory rule on Linux (PRESPEC section 9).** The thresholds stay: free physical memory at least 3 GB and free
  commit headroom at least 3.5 GB, GB read as KB / 1024^2 as on Windows, 60 s steps up to 30 minutes, then stop. On
  Linux the readings come from /proc/meminfo (contract section 5): physical = MemAvailable; commit headroom =
  CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable + SwapFree (Amazon Linux's default
  is 0). A failed read counts as 0, so the script waits and then stops, as a failed PowerShell query does. The
  Windows path (PowerShell Get-CimInstance Win32_OperatingSystem) is unchanged. c7_common.py and c7_recheck.py each
  carry the reading, since c7_recheck.py shares no code with c7_run.py.
- **Input check (adds a stop, removes none).** c7_needs.py lists every repo-relative input: C7's own files, the code
  c7_common.py imports through experiments/e1b_primary.py (four of them under paper/analysis/, which
  experiments/e1_primary.py imports, so the bundle has to hold them), the registered results and stored-data
  files, runs/e1b/main/MANIFEST.sha256, runs/e1/main_launch.json, and the 96 E1b and 48 E1 run files named by the
  results files' used lists. c7_run.py and c7_recheck.py check it first and stop before the memory wait if any is
  missing. It reads no run file.
- **One command (adds stops, removes none).** c7_cpu_task.py runs c7_run.py, c7_recheck.py and c7_snip.py in that
  order, each in its own process, and stops at the first failure (section 7's command list). Before them it checks
  that the interpreter, numpy and scipy are the versions experiments/e1b_pins.json _env names (CPython 3.13.14,
  numpy 2.4.3, scipy 1.17.1) and that uv runs the managed CPython 3.12.15 of section 2 with no download.
- **Paths.** Every input already resolves from the repository root (the scripts' grandparent folder), never from
  the working folder, so the same code reads the same files at /work/repo. Outputs keep repo-relative names.
- **Unchanged:** PRESPEC.md; every series, event, threshold rule, operating point, the LEADS rule and every label;
  the interpreters of section 2 (M1 and M3 on E1 under CPython 3.12.15 through uv, the analysis under 3.13.14); the
  input files and the manifests they are checked against; the estimands.
- **Amended 2026-12-12, after a review of the task entry against the runner (still no C7 number).** Implementation
  only; no threshold, interpreter, input file or estimand changes.
  - uv. The runner installs uv outside PATH and starts the task through uv's full path; uv names itself to the task
    only in the UV variable. c7_needs.uv_on_path() puts that folder first on PATH when uv is not on it. c7_cpu_task.py
    calls it before any check, and c7_run.py and c7_recheck.py call it when run as scripts, so the bare `uv` that the
    offline gate (experiments/e1b_offline_gate.py), the parse worker and the environment check call is found.
  - Needs. The task entry lists the two run folders whole (runs/e1b/main, runs/e1/main), since the runner takes no
    glob. The check above still names the 96 and 48 run files one by one.
  - Order of the check. Run as scripts, c7_run.py and c7_recheck.py now check the inputs before they import numpy,
    c7_common, e1b_primary, flightrecorder or paper/analysis, so a missing input stops with the list, not an
    ImportError.
  - Outputs back: out/ and verify/. snip_c7.tex is rebuilt locally with c7_snip.py from out/c7.json (formatting
    only), because the local placeholder would make --collect refuse the whole task.
  - Interpreters. The task runs under CPython 3.13.14 with numpy 2.4.3 and scipy 1.17.1 (e1b_pins.json _env). The
    runner installs CPython 3.12.15 (section 2) only when a task in the same launch names it (in the first launch,
    c11_sft does); without it the environment check stops before any step.
  - Open, not this lane's: the CPU runner's launcher keeps every paper/ file out of a bundle (contract section 3),
    and C7 imports four of them (above). Until a dated contract row and a launcher change let in exactly those
    four, the launcher refuses the c7 entry.
- CHOICE (made after the data): written 2026-12-12 with the 12-10/12-11 outputs known; it changes no rule, threshold
  or test.
- DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can
  veto it.

## 10. Where C7 runs (2026-12-12, before any C7 number exists)

Memory on this machine recovered on 2026-12-12 (4.06 GB free physical, 4.49 GB free virtual), so C7 runs here, with
the PowerShell reading and the thresholds of PRESPEC section 9, not on the AWS CPU instance section 9 of this file
prepared for. The Linux reading stays in the code, unused. No threshold, estimand or label changes. DELEGATED
2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 11. Where C7 runs, revised (2026-12-12, before any C7 number exists)

Section 10 is superseded. The local run started at 2026-12-12T16:09Z and stopped at its memory wait after 30 min
(free physical memory 2.44-2.93 GB against the 3 GB bar; free virtual 7.8-9.9 GB), before any run file was opened, so
no C7 number exists. C7 therefore runs on the AWS CPU instance as section 9 describes (launch cpu1, task c7, then c8),
with the Linux memory reading and the thresholds of PRESPEC section 9 unchanged. The runner installs both CPython
3.12.15 and 3.13.14 on every launch (run_tasks.pythons_to_install), and the bundle holds the four paper/analysis
files C7 imports (CPU runner contract rows 7(1) and 7(3)). The table snippet is rebuilt locally from the collected
out/ files. No threshold, estimand or label changes. DELEGATED 2026-12-12: chosen by the assistant on the author's
instruction; he has not read the final text and can veto it.
