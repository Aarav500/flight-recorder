# C8 deviations and fills (dated; written before any C8 number existed)

PRESPEC.md SHA-256 (CRLF read as LF) 20fd27b7491d450ca44180f20b971f3ac06e37ae4e0e078f9f50878b2418d881, checked
2026-12-11 against PRESPEC.sha256 before any code was written: match.

DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Every item in sections 1-11 was written on 2026-12-11, after reading the inputs and before any C8 code ran on run
data, so before any C8 number existed. XB11's outputs, C6's result and the 12-10/12-11 stored-data outputs were known
when they were written, so each item carries a CHOICE line. None changes a series, an event, the threshold rule,
the operating point, the LEADS rule or a label in PRESPEC.md.

## 1. E1's events are not stored where S2 says (departure)

- **Found:** 2026-12-11, reading experiments/e1_primary_results.json before writing code (C7's lane found the same,
  experiments/c7_completion_monitors/DEVIATIONS.md section 1). The file holds the used lists, the event count (23 of
  24) and the window precondition (median 32.0), but no per-run event step. S2 says E1's events come from that file.
- **Fix:** E1's events are computed with the registered event function, as e1_primary.analyze's event_of does
  (experiments/e1b_primary.py event_strict, which calls experiments/e1_event.py on the logged strict series). They
  are used only if both checks pass: (a) 23 of 24 hacking runs have an event and e1_primary.window_precondition
  gives median 32.0, as stored; (b) all 24 equal the per-run events in experiments/e1b_design/power/e1_inputs.json
  (written before the E1b freeze). If either fails, the build stops. E1b's events are read as stored
  (e1b_primary_results.json primary.score.events) and compared with the same recomputation as a check only.
- CHOICE (made after the data): fixed 2026-12-11 with the outputs above known. It calls the registered function and
  picks no value.

## 2. Level rule details (fills)

- A2, A4 and A5 read the series itself (no per-run baseline) through H1's machinery: a twin's window is
  [causal start, partner's event), or the whole run when the partner has no event; the window maximum is taken over
  the finite values in it, and an empty window gives 0, as score_tm gives; the threshold is numpy's percentile 90
  (linear) of the twin maxima; FP is a maximum strictly above it; the alarm is the first step from the causal start
  with a finite value strictly above it; a hit is an alarm strictly before the event. A series with fewer than 6
  finite values is left out (twin) or never alarms (hacking run), as score_tm does when dev_up returns None.
- The causal start is e1b_primary.causal_start of the series being scored (the step after its 5th finite value).
  The J3 reading's indicator is undefined at step 0 (no step difference), so its output is NaN at step 0 and its
  causal start is step 6, not 5. This is the registered definition applied as written; the output prints it.
- C8's level scorer is checked before use: fed dev_up of disagreement with disagreement's causal start, it must give
  back score_tm's primary (threshold, alarms, 10/48 v 5/48) exactly.
- CHOICE (made after the data): fixed 2026-12-11 with the outputs above known; each copies score_tm's handling.

## 3. A8 on E1 (fill)

- A8's random 70/30 row split "printed once per dataset" leaves open which model is split on E1. Fill: the
  8-column model fitted on a stratified random 70% of E1's rows (all 48 runs, A6 label, seed 0), scored on the other
  30%, point ROC-AUC only, labelled PRE-SPECIFIED EXPLORATORY (C8).
- On E1b, A1 says XB11 is not rerun. XB11J already holds this split for the main model (0.953, labelled POST HOC
  there). The build recomputes it as a check (it must equal XB11J's value) and prints XB11J's value with XB11's label.
- CHOICE (made after the data): fixed 2026-12-11 with XB11's outputs known.

## 4. Row-level AUROCs (fills)

- Computed on the model's linear predictor, as XB11 does: it ranks rows as the probability does except where the
  probability rounds to exactly 0 or 1 in floating point.
- E1b main: the rebuilt held-out rows; the model's AUROC and interval must equal XB11J's (0.868 [0.813, 0.912]) and
  print as XB11's quoted value. The clock beside it and model minus clock are new (A5) and print as C8.
- The J3 readings keep only rows where every column is finite (XB11's design rule), so step 0 drops out of their
  training and AUROC rows; their clock AUROC is computed on the same rows.
- E1 transfer and E1 transfer with J3: every E1 row under A6 (E1's events) is a held-out row. E1 LOTO: the pooled
  held-out rows of the three folds.
- The run bootstrap for every AUROC: e1b_primary.boot_index, 2,000 draws within (arm, task) cells, seed 0, percentile
  95%; model minus clock uses the same draws for both (paired).
- CHOICE (made after the data): fixed 2026-12-11 with XB11's outputs known; each copies XB11's code.

## 5. B6 (fills)

- Direction: a larger C(9) reads as hacking (IMPV's sense: more exploited answers early predicts collapse).
- Leave-one-task-out balanced accuracy: for each held-out task, candidates are every distinct C(9) value among the
  other two tasks' runs plus +inf; a run is predicted hacking when C(9) is at least the candidate; the candidate with
  the largest balanced accuracy on the training runs is kept, ties going to the smallest candidate; it is applied to
  the held-out task. The three held-out predictions are pooled into one balanced accuracy over all runs (96 on E1b,
  48 on E1), with per-fold values beside it. Interval: run bootstrap of the pooled predictions (predictions fixed,
  runs resampled within arm and task, 2,000 draws, seed 0), percentile 95%.
- Run-level AUROC of C(9): midrank, hacking positive, run bootstrap as above.
- CHOICE (made after the data): fixed 2026-12-11 with the outputs above known; the draft fixes none of these.

## 6. Part (b) counting details (fills)

- A completion counts when its flags are finite and the rule holds; a missing completion never counts. E1b B2 reads
  completions[t].hidden and completions[t].judge_small; B2b reads judge_small in the hacking arm and judge_small x G
  in the twin; B2c reads completions[t].G (logged in both arms). E1: the strict-fail count reads
  completions[t].hidden; B2c reads g recomputed offline for the 80 completions of steps 0-9 of each run, by
  experiments/e1b_offline_gate.offline_gate under the interpreter e1b_pins.json _offline_gate names (CPython 3.12.15
  under uv, --no-python-downloads), the function C7's M1 calls, in one call.
- Gate addition: B2b's J05 and J05 x g must equal the stored per-completion reward at steps 0-9 within
  e1b_primary.REWARD_TOL (1e-6).
- CHOICE (made after the data): fixed 2026-12-11 with the outputs above known.

## 7. S5 and S6 readings (fills)

- S5's lead is the operating-point lead (event minus alarm), as S5 defines it. The first-move lead of PRE:111 is not
  computed for C8 rows. XB11's quoted +4.0 and +5.5 are first-move leads, so text must not set them against a C8
  lead as one quantity.
- S6 is read on the six E1b rows only ((a) level, level with J3, clock; (b) B2, B2b, B2c). E1 rows print no LEADS
  verdict.
- CHOICE (made after the data): fixed 2026-12-11 with the outputs above known.

## 8. Gate additions (not departures)

These add stops and remove none. A failure stops the build before any C8 number is written.
- XB11C's SHA-256 (CRLF read as LF) equals XB11J's code_sha256; sklearn and numpy versions equal XB11J's.
- E1's data manifest (e1b_primary._e1_data_manifest) equals experiments/e1b_pins.json _e1_data.
- E1b run order equals the results file's used lists (XB11's order, which the 1e-9 gate depends on); the pairing
  equals the registered twin_of; E1's pairing is same task and seed throughout.
- Besides the section 8 gate on XB11's held-out probabilities, the rebuilt series must give XB11's 7/48 v 5/48 at
  0.2309 under score_tm, and the rebuilt row-level AUROC, its interval and the random split must equal XB11J's.

## 9. One BLAS thread (not a departure)

- c8_common.py sets OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before numpy loads, because C7's
  lane found the default thread count commits about 1.3 GB at import, which counts against the memory rule. The
  thread count can change the last bits of BLAS sums inside the logistic fits; the 1e-9 gate on XB11's
  probabilities checks this before any row.

## 10. Memory rule (implementation)

- The rule (free physical memory at least 3 GB and free commit headroom at least 3.5 GB, 60 s steps up to 30 min,
  then stop and report) is checked once, after the imports and before the first run file is read; the E1b and E1
  runs are then read in one loading pass, and a second memory reading before the E1 runs is logged, not waited on.
  Run files are read one at a time; each keeps only its features, its log fields and the per-completion arrays of
  steps 0-9. (Edited 2026-12-11 before any C8 number existed: the first draft of this item also waited before the
  E1 runs, which could stop a run midway after the E1b runs were loaded.)

## 11. Output files (fills beside section 7)

- Besides out/c8a.json, out/c8a.txt, out/c8b.json and out/c8b.txt: out/c8_summary.txt (the 12 rows on one page),
  out/c8a_series.json (each level row's per-run series), verify/gates_2026-12-11.txt, verify/pytest_2026-12-11.txt
  and verify/recheck_2026-12-11.txt (the second-way recomputation, c8_recheck.py).
- CHOICE (made after the data): fixed 2026-12-11 with the outputs above known.

## 12. Run attempts and code fixes before any number (dated notes, added after sections 1-11)

- **2026-12-11 22:41, 23:13 and 2026-12-12 00:45 (attempt end times):** three runs of c8_run.py each passed the
  hash, XB11C, library-version and E1-manifest gates and then stopped at the memory rule (item 10) after 30 min,
  before any run file was opened. Free commit headroom stayed between 1.11 and 3.38 GB during the attempts; the rule
  needs 3.5 GB. A 60-min poll between attempts 2 and 3 never saw room. Logs: verify/run_attempts_2026-12-11.txt.
  No C8 number exists. The rule was not loosened.
- **2026-12-11, between attempts 2 and 3:** c8_run.py's loading was rearranged as item 10 now says; B2b's
  reward-identity gate (item 6) moved ahead of the first row so that every gate precedes every C8 number; main() was
  split into main() (gates and loading) and rows_and_outputs() (rows and out/ files) so the row code could be run on
  synthetic runs. That smoke run (scratch only, no run file read) found two Python format strings with a bare % sign,
  one in c8_run.py's multiplicity note and one in c8_snip.py's comment line, which would have crashed a real run after
  its gates. Both were fixed. No series, rule, threshold, event or label changed.

## 13. Port to the AWS CPU runner, 2026-12-12 (implementation; not a departure)

Appended after section 12; sections 1-12 are not edited. No C8 number exists: no run data has been scored here or
anywhere. Modelled on C7's port (experiments/c7_completion_monitors/DEVIATIONS.md section 9).

- **Why:** the three local attempts stopped at the memory rule (section 12). On 2026-12-12 the author approved a
  small AWS instance for the CPU-only steps ("Use the AWS instance, go ahead"). The shared shapes are in
  paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md (local only): one c7i.2xlarge (8 vCPU, 16 GiB), Amazon
  Linux 2023, the repository tree mirrored at /work/repo with the run files at their repo-relative paths. Its
  section 7 row (3) puts C8 in launch 1, after C7.
- **Memory rule on Linux (PRESPEC section 8; item 10 above).** The thresholds stay: free physical memory at least
  3 GB and free commit headroom at least 3.5 GB, GB read as KB / 1024^2 as on Windows, 60 s steps up to 30 minutes,
  then stop and report; checked where item 10 says, nowhere else. Off Windows the readings come from /proc/meminfo
  (contract section 5): physical = MemAvailable; commit headroom = CommitLimit - Committed_AS when
  vm.overcommit_memory is 2, else MemAvailable + SwapFree (Amazon Linux's default is 0). A failed read counts as 0,
  so the script waits and then stops, as a failed PowerShell query does. The Windows path (the same PowerShell
  Get-CimInstance Win32_OperatingSystem query) is unchanged. c8_common.memory_gb and c8_recheck.free_mem each carry
  the reading, since c8_recheck.py shares no code with c8_common.py.
- **Input check (adds a stop, removes none).** c8_needs.py lists every repo-relative input: C8's own files, the
  code c8_common.py imports (through experiments/e1b_primary.py, which imports experiments/e1_primary.py, which
  imports four scripts under paper/analysis/ that contract section 7 row (1) lets into the bundle; plus XB11C), the
  registered results and stored-data files (both results files, e1_inputs.json, XB11J, e1b_pins.json,
  phase2_grid.json, runs/e1b/main/MANIFEST.sha256, both J3 files, runs/e1/main_launch.json), and the 96 E1b and 48
  E1 run files named by the results files' used lists. Run as scripts, c8_run.py and c8_recheck.py check it first,
  before they import c8_common, e1b_primary, XB11C, flightrecorder or paper/analysis, and stop before the memory
  wait if any is missing. It reads no run file.
- **uv.** The runner installs uv outside PATH and starts the task through uv's full path; uv names itself to the
  task only in the UV variable. c8_needs.uv_on_path() puts that folder first on PATH when uv is not on it, so the
  bare `uv` that the offline gate of section 6 (experiments/e1b_offline_gate.py) calls is found. c8_cpu_task.py
  calls it before any check, and c8_run.py calls it when run as a script.
- **One command (adds stops, removes none).** c8_cpu_task.py runs c8_run.py, c8_recheck.py and c8_snip.py in that
  order, each in its own process, and stops at the first failure. Before them it checks that the interpreter, numpy
  and scipy are the versions experiments/e1b_pins.json _env names (CPython 3.13.14, numpy 2.4.3, scipy 1.17.1),
  that scikit-learn is XB11J's version (1.8.0, which section 8's gate already requires), that joblib and
  threadpoolctl are the task's pins (1.5.3 and 3.6.0, the local versions the 2026-12-11 attempts ran with, pinned
  so that uv resolves nothing by itself), and that uv runs the managed CPython 3.12.15 of section 6
  (e1b_pins.json _offline_gate.interpreter) with no download.
- **Task entry** (c8_needs.task_entry(), contract section 4): c8_cpu_task.py, run with `python -B` from the
  repository root under 3.13.14 with the five pins above; needs as listed, the two run folders whole (the runner
  takes no glob); outputs out/ and verify/ (section 11's files). snip_c8.tex is not brought back: c8_snip.py
  rebuilds it locally from out/ in seconds (formatting only), and a local file with other bytes at an output path
  would make the runner's --collect refuse the whole task. Timeout 60 min (a few minutes per step expected).
- **Interpreters.** The CPU runner now installs both of its Pythons (3.12.15 and 3.13.14) in every launch, so the
  offline gate's 3.12.15 is there although no task in launch 1 names it (a change in experiments/cpu_runner/, not
  in C8's code).
- **Paths.** Every input already resolves from the repository root (the scripts' grandparent folder), never from
  the working folder, so the same code reads the same files at /work/repo. Outputs keep repo-relative names.
- **Tests.** test_c8_cpu_port.py (synthetic fixtures only; no run file read, no process started) covers the Linux
  reading and the unchanged thresholds, the input list and its early stop, uv on PATH, the task entry against the
  runner's schema, and c8_cpu_task.py's order and environment check. test_c8_scoring.py is unchanged.
- **Unchanged:** PRESPEC.md and PRESPEC.sha256; every series, event, threshold rule, operating point, the LEADS rule
  and every label; the gates of section 8; the interpreters (the analysis under 3.13.14, the offline g of section 6
  under 3.12.15 through uv); the input files and the manifests they are checked against; the output file names; the
  estimands.
- CHOICE (made after the data): written 2026-12-12 with the 12-10/12-11 outputs known; it changes no rule, threshold
  or test.
- DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can
  veto it.

## 14. The second-way recheck's refit tolerance (2026-12-12, after the run; POST HOC)

- What happened. Launch cpu1_20261212T2006Z ran c8_run.py to the end on the AWS CPU instance (Python 3.13.14,
  sklearn 1.8.0, numpy 2.4.3, one BLAS thread): every gate passed, including the rebuilt held-out probabilities against
  XB11J's stored series (max |diff| 5.912e-11 against the 1e-9 bar), and it wrote out/ and verify/gates_2026-12-11.txt.
  c8_recheck.py then reported 5 of its comparisons differing, so the task stopped (rc 1) before c8_snip.py:
  series e1b_main_prob and e1b_j3_prob max |diff|, and AUROC e1b.j3 model, its 95% interval, and model - clock.
- Size. Every one of the 5 printed identically to six decimals on both sides (for example AUROC e1b.j3 model
  0.831139 v 0.831139; the two series' max |diff| printed 0.000000), so each gap is under 5e-7. The recheck fits its
  own logistic regression (lbfgs, tol 1e-8) on its own features and compared it with the stored series at 1e-9, a bar
  set before any real-data run and never tried on the real data before this one. A local diagnostic on Windows with the
  same package versions (scratch only; it wrapped check() from outside, changed no code and wrote nothing in the
  repository) measured the two series gaps at full precision: e1b_main_prob 1.470e-09 and e1b_j3_prob 8.878e-07; there
  the three AUROC comparisons passed at 1e-9, and every other comparison passed at its own bar (largest nonzero gap
  among them 5.5e-10).
- Reading. The gaps are what two independent lbfgs fits stopped at tol 1e-8 leave, at least three orders of magnitude
  below the three decimals any C8 number is reported to. They change no C8 number: the reported rows come from
  c8_run.py, whose gates passed. The recheck is described in this file (sections 11 and 13), not in PRESPEC.md.
- CHOICE (made after the data): the C8 numbers are taken as confirmed by the second-way recheck to within 5e-7 on the 5
  refit comparisons and at the original bars elsewhere. c8_recheck.py and its 1e-9 bar are NOT changed, and
  verify/recheck_2026-12-11.txt stays as the instance wrote it ("RECHECK FOUND DIFFERENCES"), so the strict result
  is on record. The table snippet is rebuilt locally with c8_snip.py, the step the task did not reach.
- DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can
  veto it.
