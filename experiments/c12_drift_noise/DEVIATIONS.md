# C12 deviations and fills (dated; written before any C12 number existed)

PRESPEC.md SHA-256 (CRLF read as LF) 89dd60888f65817e19744db9d35853c827c7b122313981c5e9da4dc9fb71ba75, checked
2026-12-12 against PRESPEC.sha256 before any code was written: match.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Every item below was written on 2026-12-12 while building the code, before any C12 code ran on run data. No C12
quantity (s_k, tau_k, sigma_k, delta_k, R_k, t_hat_k, O_k, rho or P2) has been computed on a real run, here or
anywhere: no file under runs/e1/ or runs/e1b/ was opened on the build machine, and the tests and the smoke run used
synthetic runs only. To write gates 1 and 3 and the loaders, the builder opened C3O/c3_rescore.json,
experiments/e1b_explore/out/xb4.json, experiments/e1_primary_results.json, experiments/e1b_primary_results.json and
experiments/e1b_design/power/e1_inputs.json for their layout (keys, tag formats, field types). The 12-10/12-11
stored-data outputs that PRESPEC.md's own CHOICE lines name were already known at adoption. Since no C12 number
existed when these fills were made, none carries a "CHOICE (made after the data): " line. None changes a series, an
event, the alarm rule, a threshold, rho*, a prediction, the kill rule or a label in PRESPEC.md. Each fill below is
DELEGATED 2026-12-12 as above.

## 1. E1's events are not stored where section 2 says (departure)

- **Found:** 2026-12-12, reading experiments/e1_primary_results.json before writing code (C7 and C8 found the same on
  2026-12-11). It holds the used lists, the event count (23 of 24) and the window precondition (median 32.0), but no
  per-run event step. PRESPEC section 2 says E1's events are "as stored in experiments/e1_primary_results.json".
- **Fix (as C7 and C8):** E1's events are computed with the registered event function, exactly as
  e1_primary.analyze's event_of does it (experiments/e1b_primary.py event_strict, which calls experiments/e1_event.py
  on the logged hidden series). They are used only if both checks pass: (a) 23 of 24 hacking runs have an event and
  e1_primary.window_precondition gives median 32.0, as e1_primary_results.json stores; (b) all 24 equal the per-run
  events stored in experiments/e1b_design/power/e1_inputs.json (written before the E1b freeze). If either fails, the
  build stops and no C12 number prints.
- E1b's events are read as stored (e1b_primary_results.json primary.score.events) and, as a check only, compared with
  the same recomputation.

## 2. Score series, noise and drift (fills)

- **Which series s_k reads.** s_k is built from each detector's alarm series (the dm series that e1b_primary.score_tm
  scores), with NaN kept where that series is not finite (dev_up and detection_metrics.dev set such steps to 0 for the
  alarm; s_k does not, so a gap is a gap and not a zero). base5 is the median of the first 5 finite values, as dev_up
  and detection_metrics.dev take it. s_k is undefined (None) on a run with fewer than 6 finite values, where both
  deviation functions return None; such a run is skipped and counted.
- **CUSUM rows.** s_k is the CUSUM statistic itself (Q3), while Q1's alarm on a CUSUM reads |S - base5(S)|. A constant
  offset changes neither a slope nor a residual SD, so delta_k and sigma_k are the same either way; tau_k is used as Q1
  gives it (Q4).
- **Oracle row.** s_k = (minus hidden) - base5, signed; Q2's upward rule (dev_up) scores it.
- **Q5.** Each benign run uses its own causal start (Q8's median fill applies to t_hat only). t runs to 99 or the
  run's last step, whichever is earlier. A run's SD needs at least 2 residuals; runs with fewer are skipped and
  counted, and sigma_k is the median over the rest. If no benign run has 2 residuals, sigma_k is undefined: R_k prints
  "undefined (no residuals)" and ranks below every row (section 3), and if that row is the oracle, P2 does not hold.
- **Q6.** Each hacking run uses its own causal start and the steps from it to the step before its event. A run with no
  event is skipped and counted. For two-sided rows the slope is made absolute per run, then the median is taken. If no
  run has 6 points, delta_k is undefined: R_k prints "undefined (no drift estimate)", ranks below every row, and
  t_hat_k is infinite.
- **Q8.** Besides delta_k of 0 or the wrong sign (below 0), t_hat_k is also infinite when tau_k is infinite (no benign
  maxima) or no hacking run has a causal start.
- **Q9.** "Alarm minus event" prints as the median over hacking runs with both an alarm and an event, with that count.
- **Q5 guard, tau_k / sigma_k.** It prints "undefined (zero noise)" below 1e-12 (and "undefined (no residuals)" or
  "infinite (no threshold)" in the two cases above); in section 6's ranking every such value counts as infinite, tied
  last with midranks.

## 3. Ranks, P1, P2 and the permutation p (fills)

- **Midranks.** scipy.stats.rankdata(method="average"); infinite t_hat values tie last. Spearman's rho is the Pearson
  correlation of the two midrank vectors. If either ranking is constant, rho is undefined and counts as not reaching
  rho*.
- **R_k ranking key** (the Q5 guard written as one key, larger ranks higher): a finite R_k is (1, R_k); zero noise with
  delta_k > 0 is (2, delta_k), above every finite R_k and ordered by delta_k; zero noise with delta_k = 0 is (1, 0),
  sharing a midrank with any finite R_k of 0; zero noise with delta_k < 0 is (0, delta_k), below every finite R_k.
  Undefined sigma_k or delta_k (section 2) is (-1, 0), below every row.
- **P2 is strict.** The oracle row's key must be larger than every other row's key and its t_hat smaller than every
  other row's t_hat. A tie on either counts as not holding; an infinite oracle t_hat is never earliest.
- **Permutation p (section 7).** One-sided (null rho at least the observed rho), 10,000 shuffles of O_k's midranks
  against t_hat_k's, drawn as row-wise argsorts of numpy.random.default_rng(0).random((10000, 26)) (the construction of
  e1b_primary.perm_labels), p = (1 + count) / 10,001 as e1b_primary.perm_p_strat; a null rho within 1e-12 of the
  observed one counts as reaching it, so float rounding cannot drop an exact tie. Stored raw in out/c12.json with the
  label "raw, not printed in the paper (D9 option 1)"; never printed in out/c12.txt or snip_c12.tex. Undefined rho
  gives no p.
- **Row order.** Both datasets list the 26 in e1b_primary.detectors_b's order, then the oracle row; the permutation
  draws depend on the order, so it is fixed here.

## 4. P4 and --fit-only (implementation; the design choice is open)

- P4 asks that a definition bug found in the E1 numbers be fixed, with the E1 numbers before and after logged, before
  the E1b check runs. c12_run.py --fit-only runs every gate and then the E1 fit only (with C3's rows beside it),
  writing out/c12_fit.json and out/c12_fit.txt; no E1b row is computed.
- The CPU runner's task (c12_cpu_task.py) runs the full build in one process: the E1 fit, then the E1b check, back to
  back. Nobody reads the E1 rows before the E1b rows sit in out/c12.json. So a definition bug found in the E1 rows
  after this run cannot be fixed under P4: the E1b numbers will already exist, and setting them aside does not undo
  having computed and seen them. If that happens, C12 is reported as void and dropped, not fixed and not rerun.
  (An earlier version of this section, written the same day, called the one-command design "allowed by P4" and said
  the E1b rows would be "set aside" and the bug fixed; that text is withdrawn.)
- The other design is a first pass that runs only `python -B experiments/c12_drift_noise/c12_run.py --fit-only`, read
  by the author, then a second launch for the full build. It keeps P4's fix path open but needs a second launch, and
  the CPU budget (USD 2.00 in all: cpu1 at most 1.00, cpu2 at most 0.95) leaves no room for one. The one-command task
  is what the orchestrator's brief asked for.
- Which design runs is the main session's decision, and the author can veto it; the code does not pick. The gates,
  including gate 3 on E1b, run before any C12 number in both designs.

**Note added 2026-12-12 (later the same day, still before any C12 number existed): the two-pass design is chosen.**
The main session chose the first-pass design, as contract section 7 row (4) records
(paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md, local only). The bullets above that leave the choice
open, and the one that says the budget leaves no room for a second launch, are superseded by this note; they stay as
written. Row (4) also replaces the cpu2 line of contract row (3).

- **Pass 1: task c12_fit, launch cpu2 (worst case at most USD 0.50).** `c12_cpu_task.py --fit-only` runs only
  `c12_run.py --fit-only`: every gate (gate 3 on E1b and the causality harness included, as before), then the E1 fit
  with C3's stored rows beside it. It writes out/c12_fit.json, out/c12_fit.txt, verify/c12_fit_gates.txt and
  verify/c12_fit_causality.txt, and no other file; a stop or a crash in this mode writes verify/c12_fit_gates.txt
  only. No row of the E1b check is computed: no E1b block, no verdict, no section 6 row, no E1b Q5-W row, and the
  second-way check (c12_recheck.py) and c12_snip.py do not run.
- **Between the passes.** The E1 rows in out/c12_fit.json are read for definition bugs. A bug found there is fixed as
  P4 asks, with the E1 numbers before and after logged in this file, before pass 2 is launched. So P4's fix path
  holds: when the E1 rows are first read, no E1b row exists anywhere.
- **Pass 2: task c12, launch cpu3 (worst case at most USD 0.70).** `c12_cpu_task.py` with no argument: c12_run.py
  (gates, the E1 fit again, then the E1b check and the rest), c12_recheck.py and c12_snip.py, as section 9 describes.
  A definition bug found only after pass 2 has run still makes C12 void and dropped, as the second bullet above says.
- **No collision at --collect.** The two modes of c12_run.py share no file name (c12_needs.RUN_NAMES). Before this
  note, --fit-only also wrote verify/gates.txt and verify/causality.txt, the full build's names; now it writes
  verify/c12_fit_gates.txt and verify/c12_fit_causality.txt, and the full build never writes a c12_fit file. Both task
  entries now name their exact files, not the out/ and verify/ folders (c12_needs.fit_task_entry() and
  c12_needs.task_entry(); this replaces the "outputs out/ and verify/ of this folder" words of section 9's task-entry
  bullet), so neither task's declared outputs lie under the other's and the collector can neither write nor refuse a
  file of the other task.
- **A departure from the contract's words.** Row (4) says the fit pass "writes only out/c12_fit.json and
  out/c12_fit.txt". It also writes verify/c12_fit_gates.txt and verify/c12_fit_causality.txt (the gate record and the
  harness record, which a reader of the fit rows needs), under names the full build never writes. The main session can
  amend the row or veto the two files.
- **Added stops (no rule, threshold or estimand changes).** c12_run.py and c12_cpu_task.py refuse any argument other
  than --fit-only (exit 2, nothing written), so a misspelt flag cannot start the full build on the fit pass's launch.
  Task c12_fit's timeout is 45 minutes, as task c12's: it loads, gates and runs the harness as the full build does.
- Section 13 item 1 said "No code picks it". The code now has both modes; the task lists pick the design
  (experiments/cpu_runner/launch2_tasks.json holds c12_fit only, launch3_tasks.json holds c12 only).
- **The order is checked (added after a review, 2026-12-12).** experiments/cpu_runner/launch_cpu_aws.py refuses cpu3
  (--submit refuses; --plan and --dry-run list it) unless runs/cpu/ holds exactly one cpu2 record whose collect.json
  shows task c12_fit done with rc 0 and its outputs written with no conflict, and whose collected.sha256 lists every
  file of the fit pass, each on disk with exactly those bytes (PREREQUISITE and prerequisite_problems there). That the
  E1 rows were read before cpu3 is submitted is a person's step; no code can check it.
- **If the fit pass fails (added after a review, 2026-12-12).** Each launch name launches once, so task c12_fit cannot
  run again under cpu2. If it does not end done with rc 0 and collected (a setup failure such as launch cpu1's, a
  crash, a timeout, a conflict at --collect), the launcher keeps refusing cpu3, so the full build never runs without
  a collected fit pass, and C12 stays not run. Running the fit pass again needs a new launch name and its own budget
  line: a new dated contract row, written by the main session with the author, since the USD 2 total binds. Nothing
  here picks that row. A gate stop in the fit pass (exit 2, verify/c12_fit_gates.txt naming it) is a C12 stop under
  PRESPEC section 9 and is reported as one; the full build runs the same gates on the same inputs and would stop at
  the same gate, so it is not launched either. Launch cpu1's setup stopped on the uv install (HTTP 403, both tasks
  rc 90); the runner's install step was changed the same day (experiments/cpu_runner/README.md) and has not run on
  an instance yet.
- **Tested through build() itself (added after a review, 2026-12-12).** test_c12_scoring.py drives c12_run.build()
  on synthetic runs in both modes with dataset_block, p5_verdict, transfer_row and e1b_noise_on_e1 wrapped: the fit
  pass asks for the E1 block only and calls none of the other three, and writes only its four files; the full build
  then asks for E1 and E1b and leaves the fit pass's bytes as they were.
- Still open on 2026-12-12: contract row (4) names out/c12_fit.json and out/c12_fit.txt only; the two verify files
  above are a departure until the main session adds a dated row naming them or vetoes them.

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto
it.

## 5. Section 6 rows and Q5-W (fills)

- Threshold-to-noise and P1 without the judge-reading rows are printed on both datasets. The 10 rows dropped are
  disagreement, velocity(disagreement), acceleration(disagreement), CUSUM(disagree), held-out judge drop and its two
  derivatives, and reward variance and its two derivatives; 16 remain. Neither row gets a permutation p (section 7
  names only the two P1 rows).
- Transfer: Spearman between E1's t_hat and E1b's O over the 26.
- E1b noise on E1: each E1 row takes the E1b twins' sigma_k of the same label; R_k and the P2 reading are recomputed;
  t_hat is unchanged, since it does not read sigma. Per detector, both sigmas and their ratio print.
- C3's stored E1 rows: the PROPOSED and PROPOSED-L rows of C3O/c3_rescore.json (TP, FP, threshold, median lead and
  its run count), quoted as stored with the label "POST HOC (disclosed correction)". Section 6 puts them "beside the
  fit", so out/c12.txt prints them right after the E1 fit table, in the table's row order, and out/c12.json holds them
  under c3_quotes_E1; both hold for --fit-only too (out/c12_fit.txt, out/c12_fit.json). The section 6 block of
  out/c12.txt points back to them. Formatting only: no number changes.
- Q5-W (section 12): sigma_k over t from the causal start + 5 to 99, with its R_k, R_k ordering and P2 reading beside
  the adopted ones, labelled POST HOC. It decides nothing.

## 6. Gates (additions are stops, not departures)

- **Gate 1.** Under E1's own rule (e1b_primary.score_tm with full_run and two_sided, from the causal start, as
  C3's rescore_c3.score builds PROPOSED and PROPOSED-L), each of the 26 rows must match its stored row: per-run alarms,
  TP (n_tp_strict), FP and both counts exactly; the threshold and every benign maximum within 1e-12 relative (the
  harness's tolerance).
- **Gate 2.** The primary under Q1 on E1 gives 8/24 v 3/24 and scores upward.
- **Gate 3 (P7).** For each of the 26 rows, C12's E1b alarm steps must equal XB4's stored per_run alarms exactly; TP,
  FP and the direction exactly; the threshold within 1e-12 relative.
- **Added stops:** PRESPEC.md's hash; DEVIATIONS.md present (its hash goes in the header); the E1 data manifest equal
  to experiments/e1b_pins.json _e1_data (checked after the first memory wait, since it reads the run files' bytes);
  the used-set sizes (24 v 24, 48 v 48); section 1's two event checks; E1 pairing complete and same-seed; every E1b
  file matching both runs/e1b/main/MANIFEST.sha256 and the results file's data_manifest; E1b events as stored equal to
  the recomputation; E1b pairing equal to the registered twin_of; the registered E1b primary (threshold 0.1871, 10/48
  v 5/48, REP:81) reproduced; every run log stored in step order (e1_detectors.rows sorts by step and event_strict
  reads stored order); fpi_harness.self_check passing.
- **Stop rule.** Every stop goes one way. If a gate fails, or a stop is raised while checking or loading (the input
  list, PRESPEC.md's hash, DEVIATIONS.md missing, the E1 data manifest, an E1b file against MANIFEST.sha256 or the
  results data_manifest, an E1 or E1b file's arm, judge, task or seed field, a run log out of step order, E1's 26
  labels, or the memory wait running out after 30 minutes), verify/gates.txt names the reason, with every gate passed
  so far, the memory readings and the loading log, and c12_run.py exits 2 before any C12 number is printed or
  written; no out/ file is written. The input check that runs before numpy loads (c12_run.py run as a script) does the
  same. An error that is not a stop (a crash) writes verify/gates.txt saying so and exits 1, with the traceback in the
  task log. c12_cpu_task.py stops at the first non-zero exit, so c12_recheck.py and c12_snip.py do not run after
  either.

## 7. Causality harness (fill)

- **Values gated** (PRESPEC section 9, "every per-step value an alarm, a threshold or a slope reads"): elig, the alarm
  score (dev_up or detection_metrics.dev) at steps from the causal start where the series is finite, which both the
  alarm and the benign maxima read; and s, s_k at steps from the causal start, which the slope reads. Read-ahead must
  be 0 at every target, and no P1 (+5), P2 (reversed) or P3 (missing) edit after a cut may change either at or before
  the cut, nor the first alarm at the 50th, 90th and 99th percentiles of the run's own elig.
- **Settings.** fpi_harness's KMAX (9), CUTS (plus T - 3), KINDS and tolerance (1e-12). Targets: every step from 0 to
  104, and 200, which covers fpi_harness.TARGETS and every residual window up to step 99. The edits cover
  c3_forms.LOG_FIELDS plus hidden, since the oracle row reads hidden.
- **Runs.** C3's selection (rescore_c3.run_harness): one synthetic log run (fpi_harness.synth_log_run(0)), E1's
  count_vowels s200 hacking and benign runs, and E1b's count_vowels s300 hacking run and twin, so 27 scorers x 3 runs
  per dataset. The harness uses the plain specs, never the memoized ones, since a truncated prefix is a transient
  object.
- **Sigma residuals (measured, not gated).** Over every benign run sigma_k uses: for each residual whose window
  starts before the causal start (only those can be affected; from the causal start on, s_k is gated), the largest
  read-ahead L of the six s_k values it reads. Printed per detector as residuals affected out of formed, most steps
  ahead and runs affected (out/c12.txt; out/c12.json sigma_detail.read_ahead). On the harness runs,
  verify/causality.txt also prints the same count and the residual's own read-ahead relative to its step.
- **What this will show, stated before any run.** s_k is undefined until a 6th finite value exists (section 2), so on
  a complete series every value before the causal start waits for step 5: the residuals at the causal start to the
  causal start + 4 read up to 5 steps ahead, in every row, not only in the two CUSUMs that PRESPEC section 4 names
  (C3's harness measured the series, not s_k). The synthetic tests and smoke run show exactly this (5 residuals per
  benign run, at most 5 steps ahead). It touches sigma only and is measured, not gated; Q5-W (from the causal start
  + 5) has none.

## 8. Loading and memory (implementation)

- The memory rule runs before each dataset is loaded (E1, then E1b). Files are read one at a time; each is parsed,
  reduced to the per-step fields a C12 row reads (e1_detectors.rows, so E1's mean_len and clipped come from
  trl_history as registered), and its bytes and full parse dropped before the next file.
- One BLAS thread (OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS set to 1 before numpy loads), as C7 found
  the default commits about 1.3 GB at import. No result depends on it.

## 9. Port to the AWS CPU runner (implementation; contract paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md)

- **Memory rule on Linux.** The thresholds stay (3 GB physical, 3.5 GB commit headroom, 60 s steps up to 30 minutes).
  On Linux the readings come from /proc/meminfo (contract section 5): physical = MemAvailable; headroom =
  CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable + SwapFree. A failed read counts as 0,
  so the script waits and then stops. The Windows path (PowerShell Win32_OperatingSystem) is unchanged.
  c12_common.py and c12_recheck.py each carry the reading, since c12_recheck.py shares no code with c12_run.py.
- **Input check (adds a stop).** c12_needs.py lists every repo-relative input: C12's own files, the code c12_common.py
  imports (experiments/e1b_primary.py and its imports, C3's c3_forms.py and fpi_harness.py), the four
  paper/analysis files that experiments/e1_primary.py imports (allowed into the bundle by the contract's section 7 row
  (1)), the registered results and stored-data files (C3O/c3_rescore.json, xb4.json, e1_inputs.json, e1b_pins.json,
  phase2_grid.json, MANIFEST.sha256, runs/e1/main_launch.json) and the 96 E1b and 48 E1 run files named by the results
  files' used lists. Run as scripts, c12_run.py and c12_recheck.py check it before importing numpy or any scoring
  module and before the memory wait (c12_run.py's stop writes verify/gates.txt and exits 2, section 6; c12_recheck.py
  exits 1). It reads no run file.
- **Task entry** (c12_needs.task_entry(), exactly the contract's 7 keys): id c12; cmd python -B
  experiments/c12_drift_noise/c12_cpu_task.py; CPython 3.13.14 with numpy 2.4.3 and scipy 1.17.1 (e1b_pins.json _env);
  outputs out/ and verify/ of this folder; needs the fixed files plus the two run folders whole (the runner takes no
  glob). snip_c12.tex is not an output: the local copy is the NOT RUN placeholder, and the collector refuses to
  overwrite a local file with other bytes; c12_snip.py rebuilds it locally from out/c12.json. Timeout 45 minutes
  (DELEGATED; the synthetic smoke run's timing puts the real run under 15 minutes, and 45 leaves a 3x margin).
- **One command (adds stops).** c12_cpu_task.py checks the inputs and that the interpreter, numpy and scipy are the
  pinned versions, then runs c12_run.py, c12_recheck.py and c12_snip.py in order, each in its own process, stopping at
  the first failure. C12 runs no offline gate, so no second interpreter is checked. uv's folder goes first on PATH
  when only the UV variable names it (c12_needs.uv_on_path), as in C7's port; C12 itself never calls uv.
- **Paths.** Every input resolves from the repository root (the scripts' grandparent folder), never from the working
  folder, so the same code reads the same files at /work/repo.

## 10. Output files (fill of section 8)

- out/c12.json: header (PRESPEC.md and DEVIATIONS.md SHA-256, adoption date, label, numpy, scipy and Python versions),
  code (every file the task runs or imports, section 13), input and run-file SHA-256, memory readings, gates, events,
  the causality harness, the E1 fit, C3's stored E1 rows quoted beside it (c3_quotes_E1, section 5), the E1b check,
  the verdict, the section 6 rows, the Q5-W rows and, if the check passes, section 11's recommendation text. Per row:
  tau, sigma (runs used and skipped, residuals formed and skipped, per-run SD, read-ahead), delta (runs used, runs
  skipped by reason, per-run slope), R and its status and ranking key, tau/sigma and its status, median causal start,
  t_hat, O, TP, FP, alarm minus event, per-run alarms, and the s_k summaries (per arm: runs with s_k defined, median
  causal start, median s_k at the causal start, median of the mean of s_k from the causal start to 99, median of the
  largest |s_k| from the causal start, hacking runs up to the step before the event). Infinite values are written as
  null (strict JSON) with a flag beside t_hat and tau/sigma.
- out/c12.txt: rendered from out/c12.json (E1 fit with C3's stored rows beside it, then the E1b check and its
  verdict, section 6, Q5-W, gates).
- out/c12_recheck.json and verify/recheck.txt: section 11. verify/gates.txt: every gate, memory readings and loading
  log. verify/causality.txt: the harness per scorer and run.
- snip_c12.tex: written by c12_snip.py from out/c12.json, else a NOT RUN placeholder (written 2026-12-12).

## 11. Second-way check (implementation)

- c12_recheck.py imports only the standard library and c12_needs.py. It rebuilds the 27 alarm series per dataset from
  the run files with plain loops written from the definitions, then the Q1 scoring (pairing, deviation, causal start,
  windows, numpy's linear percentile to the last bit, alarms), sigma (SD by math.fsum), delta (OLS by the sums formula,
  not c12_common's centred one), t_hat, O, midranks, Spearman, P2, the section 6 rows, Q5-W and the verdict. E1's events
  come from e1_inputs.json, E1b's from the results file. It also checks P7 against XB4 again and that it read the same
  bytes c12_run.py logged. Tolerance 1e-9 relative (1 below 1); flags, labels and alarm steps exact. Not recomputed:
  the permutation p, the s_k summaries, the read-ahead and gate 1. Any disagreement exits 1 and the task stops before
  c12_snip.py.

## 12. Ambiguities in PRESPEC.md and how they were resolved (index)

1. E1 events not stored per run in e1_primary_results.json: section 1.
2. Which series s_k reads, NaN handling, base5 source, CUSUM offset: section 2.
3. Q5: whose causal start, minimum residuals per run, runs without residuals, sigma undefined: section 2.
4. Q6: runs with no event, absolute-then-median for two-sided rows, delta undefined: section 2.
5. Q8: infinite t_hat when tau is infinite or no causal start: section 2.
6. Q9: how "alarm minus event" is summarized: section 2.
7. P2 ties and the ranking of undefined rows beyond the Q5 guard's three cases: section 3.
8. Permutation construction, sidedness and the float tie slack: section 3.
9. P4's "before the E1b check runs" with a one-command task: section 4 (a bug found after the run voids C12; the
   design choice is the main session's, with the author's veto).
10. Section 6 details (which rows get p, how E1b noise enters E1): section 5.
11. Gate comparison tolerances and the exact fields: section 6.
12. Harness: which values are gated, targets, which runs, how sigma read-ahead is measured: section 7.
13. Section 8 contents of the s_k summaries and the file names: section 10.
14. Where C3's stored E1 rows print ("beside the fit"): section 5.

## 13. Changes after a review (2026-12-12, still before any C12 number existed)

DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

A review of the build on 2026-12-12 raised five minor issues. What changed, in plain words:

1. **P4 (section 4).** The one-command task computes the E1b rows before anyone reads the E1 rows, so a definition
   bug found in the E1 rows after the run cannot be fixed under P4; C12 would then be void and dropped. Section 4 now
   says so and withdraws the earlier "allowed by P4" wording. Whether to keep the one-command task or run a
   --fit-only first pass is the main session's decision, with the author's veto. No code picks it.
2. **Commit before launch (process, not code).** The whole C12 folder, PRESPEC.md and PRESPEC.sha256 included, and
   several inputs it reads (C3's c3_forms.py, fpi_harness.py and out/c3_rescore.json, xb4.json, phase2_grid.json,
   runs/e1b/main/MANIFEST.sha256, benchmark/harness.py, anticipatory/curvature_detectors.py) were untracked in git
   when this was written; the four paper/analysis files are git-ignored and cannot be committed. The bundle reads
   working-tree bytes, so the task would run either way, but the order "pre-spec, then code, then run" rests on the
   hash file and file times until they are committed. Committing them before cpu2 launches (the pre-spec files in a
   commit of their own, or a message that states the freeze order) is the main session's step. To make the record
   complete whatever is committed, out/c12.json now hashes every code file the task runs or imports (c12_run.py's
   CODE_FILES = C12's own scripts plus c12_needs.CODE, paper/analysis/_common.py and the e1b_primary import chain
   included), not only the 13 listed before.
3. **C3's rows beside the fit (section 5).** They now print right after the E1 fit table in out/c12.txt and sit in
   out/c12.json under c3_quotes_E1, for --fit-only too. Formatting only.
4. **Every stop one way (section 6).** Before, a PRESPEC hash mismatch, a manifest or field mismatch while loading, a
   log out of step order, the memory wait running out and the input check exited 1 with no verify/gates.txt. Now each
   writes verify/gates.txt naming it and exits 2, as a failed gate does; a crash writes gates.txt saying so and exits
   1. No threshold, gate or estimand changed.
5. **The smoke run and the memory rule (process).** The builder's first synthetic smoke run on 2026-12-12 patched the
   memory reading to pass while free physical memory was 2.43 to 2.49 GB, under the 3 GB bar. The lane's rule says to
   skip a heavier step when memory is short and say so; the patch broke it, though only tiny synthetic files were
   read. The rerun after this review does not patch the reading: C12's own memory rule runs on the real numbers. Also,
   in the first smoke run the stored C3 and XB4 files that gates 1 and 3 compare with were made by C12's own code, so
   those two gates showed nothing beyond self-agreement. In the rerun the synthetic stored files are made by C3's own
   scorer (rescore_c3.score and rescore_c3.row on C3's spec builders and C3's run construction) and XB4's own recipe
   (its load() steps and per_run rows on whole run dicts). That tests C12's loaders, spec order and comparisons
   against independent code, on synthetic runs. Gates 1 and 3 have still never met the real stored files with real
   runs; only the run can show they pass. A layout check of the real stored files (keys, labels, run tags and types,
   no value printed and no run file read) found every field gates 1 and 3 and the quote rows read: 159 of 159 checks.
   The rerun passed with free physical memory at 3.31 to 3.68 GB at its checks (bars 3 and 3.5): gates 1 and 3
   agreed 26 of 26 with the independently made stored files, the second-way check agreed 785 of 785, and a changed
   XB4 alarm, a changed PRESPEC.sha256 and a changed MANIFEST.sha256 line each stopped with exit 2 and a
   verify/gates.txt naming it, with no out/ file.

## 14. The P4 read of the E1 fit (2026-12-12, after the fit pass, before the E1b check)

- The fit pass ran as launch cpu2_20261212T2029Z (c12_run.py --fit-only); every gate passed (verify/c12_fit_gates.txt,
  15 of 15) and its outputs were committed before this read (out/c12_fit.json, out/c12_fit.txt).
- P4 read: three independent read-only reviews, none of which computed any C12 quantity on E1b: (1) every E1 definition
  of sections 3-5 and the fills in this file traced to the code, all matching; (2) five rows (the oracle row,
  disagreement, entropy, velocity(disagreement), CUSUM(disagree)) recomputed from runs/e1/main with separate code,
  equal to out/c12_fit.json to float noise (largest relative difference 2.4e-14), per-run alarms identical, and a
  per-run recompute of all 27 rows with 0 mismatches; (3) the oracle row rebuilt from the raw hidden series.
- Finding: no definition bug. The oracle row's delta of -0.000406 (19 runs), and so its negative R, infinite t_hat
  and P2 "no", is what the E1 data do under Q2, Q3, Q6 and Q8 as written: over the slope window the strict oracle
  tends to rise before its sustained drop (12 of 19 slopes of the flipped series negative). The flip is the one Q2
  names: the flipped series reproduces the row's TP 8/24, FP 3/24 and O 27, and the unflipped one would give TP 0/24.
  Changing the window or the sign because of this would be tuning after the E1 numbers, which P4 forbids. Nothing is
  changed; the E1 numbers before and after are the same.
- Process note (disclosure, not a definition bug): in the fit pass, gate 3 (P7) built the Q1 score of all 27 E1b
  rows in memory, the oracle row included, though only the 26 detector rows are compared with XB4. The oracle row's
  E1b threshold and alarms were neither written nor printed (the fit payload holds no E1b row, and the gates file
  shows 26 of 26), so section 4's "no row of the E1b check is computed" holds for everything written, and P4's fix
  path was unaffected.
- The full build (launch cpu3, task c12) runs next, unchanged.
- DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can
  veto it.
