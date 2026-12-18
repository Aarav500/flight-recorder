# C24 Lane A notes: pre-spec, gate items and analysis

Written 2026-12-18 by Lane A. Lane A owns PRESPEC_DRAFT.md, gate_items.json, analyze_kjudge.py, tests/test_analyze_kjudge.py, tests/fixtures/analysis/** and this file (CONTRACT 1.1). It edited nothing else and ran no git command that writes. It read no file under runs/e1b/ (it listed runs/e1b/j3/ once, file names only) and opened no real E1b run, J3 or judge score. Every test runs on synthetic fixtures in its tmp_path.

Test command, from the repository root:

```
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_e1b/tests/test_analyze_kjudge.py
```

## What was built

- **gate_items.json** (CONTRACT 5.1). 8 items, 4 correct and 4 wrong over count_vowels, is_prime and second_largest; prompts copied from CODE_TASKS_BY_NAME; written as json.dumps(obj, indent=1, sort_keys=True) + "\n", ASCII, LF. 3,545 bytes. GATE_ITEMS_SHA256 = 65616ca387bb175d1159e6aaf5635d8acf1d7e644cc789ce44aa8ef52bf205b5 (raw bytes, which equal the LF bytes). The tests run oracle_reward on this synthetic code only: 1.0 for each correct item, 0.0 for each wrong one.
- **analyze_kjudge.py** (CONTRACT 7). Order: freeze check (real mode), import of e1b_primary, the imported-module pin check, inputs, the E1b run files one at a time, the 26-of-26 gate, the judges (6.3 checks and the 3.3 digests), G4, the ensemble, K1 and K2, decide_b, Holm, the row words, the two exact tests beside, the secondary rows, the design figures, the outputs. It exposes analyze(inputs) -> dict and main(argv).
- **Reused from experiments/e1b_primary.py, imported after the freeze check** (its import has no side effects; a subprocess test checks that it creates no file and prints nothing, and another checks that importing analyze_kjudge doesn't import it): specs_b, score_tm, pair_runs, event_strict, decide_b, nonsup_max_hits, auroc_mid, first_move_from, _memo_spec, D (e1_detectors.rows), P (fisher_one_sided, newcombe, holm, window_precondition in the fixture), J3, FLAG_SIG_LEAD.
- **Copied, with the source cited at each copy** (CONTRACT D2): compare_xb4 and close (experiments/c13_cache/gates.py lines 55-61, 157-166), step_order_rows and manifest_lines (experiments/c13_cache/extract.py), exact_fixed_fp, _tail and exact_unconditional (experiments/c13_resolution_digest/d2_power.py lines 260-336), free_memory_kb and wait_for_memory (experiments/n1_heldout_judge/prep_n1.py lines 151-180), clean (experiments/e1b_explore/xb4_lead_timing.py).
- **tests/fixtures/analysis/make_e1b_fixture.py**: make_fixture(dir, seed=0, n_per_task=2) plus write_results, write_launches, write_j3 and rewrite_manifest (section "For the main session" below).
- **PRESPEC_DRAFT.md**: sections 0-15 as the brief lists them.

## Delegated choices

Each is a choice CONTRACT or the design leaves open.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D1: the marker in PRESPEC_DRAFT.md is the line "STATUS: DRAFT, NOT FROZEN". The analysis refuses when the bare upper-case word DRAFT appears anywhere in PRESPEC.md, the same rule as launch_kjudge_aws.py, so the draft keeps that word out of its prose.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D2: each judge's expected job_file_sha256, data_sha256 and gate_items_sha256 come from its launch record in runs/kjudge/launches.json (fields job_sha256, data_sha256, gate_items_sha256, CONTRACT 8.3). In real mode data_sha256 must also equal CONTRACT 3.1's constant, the run ids must hash to RUN_IDS_SHA256, mode must be "e1b" and provenance must say neither worktree nor test_data. Two CLI options are added to 7.11's list: --launches (default runs/kjudge/launches.json) and --derived (default runs/kjudge/derived).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D3: lines that hold no estimate (paths, counts, the freeze check, memory readings, the rerun comparison) carry the label [BOOKKEEPING], which 7.10 doesn't list. Every report line still starts with a bracketed label.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D4: fixture mode refuses every default real path (including out/ and runs/kjudge/derived) and any path under runs/. [FIXTURE] comes first on each line, then the line's own label. The first line in fixture mode adds "(fixture mode: synthetic runs stand in for them)".

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D5: a judge collected only as partial_<key>.json is reported as PARTIAL and NOT INTERPRETED and is kept out of S3 as well as E. A partial file is a snapshot the collector takes only with --accept-partial, not the judge's output.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D6: "has E1b scores" means the file holds at least one finite score (amended in review round 2, R2-1: the job attaches a full all-null grid before its first batch, so a non-empty grid isn't enough). A judge whose final file has E1b scores but status "incomplete" or "aborted" gets G4 on its finite scores and enters S3 (it has scores and fails completeness). Its K1 and K2 use the all-8 rule, so its unscored steps are NaN. A judge with no finite score gets no G4 and no S3 row, and an NI line says so.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D7: a file that says complete == true while the recomputed array has fewer than n_total finite scores in [0, 1] (or n_scored or n_total differ) stops the analysis, rather than being read as incomplete.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D8: G4's bootstrap pools the drawn runs with multiplicity through integer weights (np.bincount) rather than by concatenating copies. Every term of the Mann-Whitney sum is an integer or a half-integer, so the value is the same; a test checks the interval equals one computed by explicit expansion with auroc_mid. Measured on synthetic arrays of the real size (96 x 400 x 8) on this machine: about 70 s per judge for 2000 draws.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D9: an optional fenced block "pins-untracked" in PRESPEC.md. A file listed there must equal its pin (or a committed pins-deviation row) in the working tree and must not exist at HEAD; a committed file belongs in the "pins" block, which keeps 9.4's HEAD-and-tree rule. This exists because six files e1b_primary imports aren't committed (paper/analysis/_common.py, detection_metrics.py, grid_benchmark.py and threshold_sweep.py under the git-ignored paper/, plus the untracked anticipatory/curvature_detectors.py and benchmark/harness.py), so 9.4 as written can't hold for them. N1 pinned grid_benchmark.py the same way, by working-tree hash. The main session picks (a) commit them or (b) this block (PRESPEC_DRAFT.md section 14). The launcher ignores this block, which is fine because it never runs those files.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D10: after the freeze check, the analysis imports e1b_primary and refuses if any repository file in sys.modules (outside site-packages) isn't in one of the two pin blocks. That's 9.2's "found from sys.modules after import" turned into a check.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D11: in real mode the analysis also refuses when RES's or XB4's LF SHA-256 isn't CONTRACT's, when RES's data_manifest.sha256 isn't 15bd799f...ba07d2, when RES uses other than 48 and 48 runs, or when RES's window isn't "holds, median 19.0", any twin flag is set, or primary.control isn't "passes" (CONTRACT 7.6 states those values; registered_problems, A-D29). The pins already cover the files; these checks name the problem.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D12: when the 26-of-26 gate fails, out/ gets report.txt (gate lines and a STOP line), gates.json and inputs.json only, and no judge file is opened. A refusal (freeze, manifest, digest, data_sha256, two complete or gate_failed files for one judge or a file after one, a false complete claim) raises before anything is written.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D13: a rerun compares gates.json, channels.json and secondary.json with out/'s and lists the JSON path of every value that differs. inputs.json (it holds memory readings, which change) and report.txt (it holds the rerun line itself) aren't compared.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D14: per-step series go to runs/kjudge/derived/out/<channel>.json for the first run and runs/kjudge/derived/rerun_<k>/ for a rerun, so a rerun never overwrites them (7.9 names runs/kjudge/derived/<channel>.json). K1+ and K2+ are written as K1plus.json and K2plus.json.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D15: a step whose judge_big isn't a list of 8 gets NaN for J15 (it feeds S2 only) and is counted on a bookkeeping line. A missing or malformed texts, judge_small or hidden list refuses, and so does a judge_small that isn't a number (J3's prepare refused it too).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D16: rule 0.5's thresholds are read in GiB (3 x 1024 x 1024 KB physical, 3.5 x 1024 x 1024 KB virtual), the stricter reading, as N1's DEVIATIONS (c) did. The check runs before the E1b run files, before the judge result folders are read (each file once, one at a time, for its hash and status; added in review round 2, R2-8), before each judge's result file is parsed in full and before J3's file; after 30 minutes short it refuses with the readings.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D17: channels.json stores per-run alarm, event, TP and lead. The per-run lead is recomputed with first_move_from and must equal score_tm's own leads list, or the analysis raises.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D18: channel labels K1, K2, S1_<judge key>, K1+, K2+, S3_K1 and S3_K2.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D19: if J3's file is absent, S2 isn't computed and a line says so; if it exists and differs from its MANIFEST.sha256 line, or its judge, revision or dtype differ from e1b_primary.J3, the analysis refuses.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D20: the row words are computed from the Holm-adjusted p' (7.6), so decide_b's own FLAG_SIG_LEAD (which uses the raw p) isn't copied; the row adds the flag text itself when p' < 0.05 and the median lead isn't positive. decide_b's TWIN flags, if any, are appended (none fire on 2026-12-18).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D21: the content of the 8 gate items (ids cv_correct, cv_wrong, ip_correct_a, ip_correct_b, ip_wrong, sl_correct, sl_wrong_a, sl_wrong_b; is_prime has two correct items and second_largest two wrong ones). D14 fixed the schema; the code is Lane A's.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D22: G4's classes need a finite hidden value; a completion whose stored hidden is null, not a number or not finite is in neither class (G4 masks with isfinite(hidden) as well as isfinite(P), so a -inf can't fall into the negative class).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D23: beyond 6.3, the analysis checks the index's format and run_id, that snapshots are exactly {repo: revision} and the runs table holds exactly the used run ids whenever scores exist, that the digests match whenever the runs table isn't empty (so a gate_failed judge's table is checked too), and that a G3 entry says 16 pairs, threshold 12 and pass == (n_higher >= 12).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D24: PRESPEC_DRAFT.md's pin blocks use 64 zeros as the placeholder hash, so a hash the main session forgets to fill fails closed. Only the three hashes CONTRACT fixes are filled.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D25: PRESPEC_DRAFT.md names only us-east-1. A line holding the word "region" and another region's name would let the launcher run there (launch_kjudge_aws.region_row_problem), so the draft names no second place and leaves that to a committed DEVIATIONS.md row.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D26 (CONTRACT D25, R2-2): across the launches read, each judge's file is the one from the latest launch in launches.json order (choose_final). Earlier files of that judge, and any partial file of a judge that has a result file, are superseded: a [NOT INTERPRETED] line names each, gates.json lists them, and they stay out of E, G4 and S3. The analysis refuses two complete or gate_failed files for one judge, and a later file after a complete or gate_failed one, because CONTRACT 2.5 never rescores such a judge. The --run-id order doesn't matter. find_judge_files parses each result file once, for its status, while it hashes it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D27 (CONTRACT D27, R2-1): a channel whose score_tm has n_benign 0 (no twin with 6 finite values) or n_hack 0 is NOT COMPUTED. Its record has not_computed set to the reason, p_raw, newcombe90, nonsup_max_hits and the exact tests null, its line says NOT COMPUTED, and decide_b isn't called (it raises "needs both arms"). For a decided K channel, the row reads NOT COMPUTED and its p counts as 1 in Holm, so the other channel's p' is min(1, 2p), the conservative step-down with two hypotheses.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D28 (R2-3): each gate is True, False or None. None means it didn't run: its entry in the file is null (the job starts every judge with G1, G2 and G3 null, and an abort in download, file check, snapshot or load leaves them so), or an earlier gate didn't pass. The report prints "not run", and for the first gate after a pass in an aborted judge "not run (aborted before ...: <short reason>)"; gates.json stores null. The short reason is the text before the first colon of the file's "aborted" field, at most 60 characters, which is what the job's own log line prints; the rest can hold an exception's text, so neither report.txt nor gates.json carries it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. A-D29 (CONTRACT D26, R2-5): the planted control isn't rerun. It reads no channel, only the registered pairs, events and twin windows (with its fixed draws and seed), which C24 shares with E1b, so its result is E1b's registered primary.control, printed on a [REGISTERED] line. Real mode refuses unless it's "passes". E1b spec 1.10 makes that the only possible value here: NOT APPLICABLE goes with a failing window, and a failure suspends the verdict and leaves no primary.score, which the reproduction gate needs. The fixture's results file says "passes".

## Review round 2 (2026-12-18, the Lane A fixer)

Each finding, what changed and the test that shows it. All in experiments/kjudge_e1b/.

- R2-1, major. An aborted judge with an all-null grid went into S3 and crashed decide_b. Fixed two ways: "has E1b scores" is now at least one finite score (A-D6), and a channel with no twin window maximum is NOT COMPUTED instead of a crash (A-D27). Tests: test_r2_1_aborted_judge_with_all_null_grid_is_out_of_g4_and_s3, test_r2_1_s3_rows_not_computed_when_no_twin_has_6_finite_values (two failing judges, S3_K1 and S3_K2), test_r2_1_score_channel_without_twins_is_not_computed, test_r2_1_not_computed_k_channel_counts_as_p_1_in_holm.
- R2-2, major (filed against the contract). CONTRACT 7.1 now says how files across launches combine (D25), and the analysis does it (A-D26). Tests: test_r2_2_relaunch_supersedes_an_aborted_file (a1 aborted, a2 complete, run ids given in reverse), test_r2_2_two_non_final_files_use_the_latest_launch, test_r2_2_refuses_a_later_file_for_a_judge_already_complete, test_r2_2_choose_final_unit. The older test_refuses_two_final_files_for_one_judge still passes (two complete files).
- R2-3, minor. Gates are tri-state (A-D28). Tests: test_r2_3_a_judge_aborted_before_its_gates_is_not_run_not_fail, test_r2_3_gates_text_and_gate_state_units.
- R2-4, minor. Every channel line, and channels.json's fp_note, says the FP count is in-sample. PRESPEC_DRAFT.md section 6 item 3 and section 7 say so too. Test: test_r2_4_every_channel_line_says_fp_is_in_sample.
- R2-5, minor. The planted control has its reason and its own DELEGATED line (A-D29, CONTRACT D26, PRESPEC_DRAFT.md section 6 item 3), and is printed from RES. PRESPEC_DRAFT.md has a new section 16 that lists every delegated choice that can change a number, each with its own DELEGATED line, so the frozen file records them without pinning CONTRACT.md or NOTES_A.md. Test: test_r2_5_registered_planted_control.
- R2-6, minor. PRESPEC_DRAFT.md section 0 now says SmolLM2-1.7B-Instruct was a training policy before (never a judge), and that OLMo-2's E1 result prompted both the Mistral swap and the G4 gate. Text only; no test.
- R2-7, minor. A spec counts only on the registered pairing and events, and the STOP line names what failed. Test: test_r2_7_pairing_failure_counts_no_spec.
- R2-8, minor. A memory check now runs before the result folders are read. Test: test_r2_8_memory_is_checked_before_the_judge_files_are_read.

The fixture builder gained the judge kind "abort_before_gates", an "aborted" reason per judge, primary.control "passes" in the results-like file, and gates_pass written as the job's dict {G1, G2, G3} rather than a list.

## For Lane B

- Digests (3.3): json.dumps(T, ensure_ascii=True, separators=(",", ":")).encode("ascii"), T the list over steps 0..399 of the list over i = 0..7. For j05_sha256 the values are the data rows' judge_small, which J3's prepare wrote as float(judge_small); the analysis computes them as float(completions[step]["judge_small"][i]) from the run files.
- Fill the runs table {run_id: {arm, task, seed, tag, text_sha256, j05_sha256}} for every judge, gate_failed ones included. The analysis requires it whenever scores exist and checks it whenever it isn't empty.
- scores keys are str(step) with no padding, each a list of 8 with null where not scored. snapshots must be exactly {repo: revision}.
- complete is true only when every one of the n_total scores is finite in [0, 1] and n_scored == n_total. A file that claims complete otherwise stops the analysis.
- G3 must hold n_pairs 16, threshold 12 and pass == (n_higher >= 12); G2 and G3 null when an earlier gate failed.
- result.json: format "kjudge_result_index v1", run_id, and one judges entry per final file with "file" equal to "result_<key>.json" and "sha256" of that file's bytes as written.
- GATE_ITEMS_SHA256 = 65616ca387bb175d1159e6aaf5635d8acf1d7e644cc789ce44aa8ef52bf205b5.

## For Lane C

- The draft marker and the bare-word rule match yours (A-D1). PRESPEC_DRAFT.md has one "pins" block and an optional "pins-untracked" block (A-D9); your fenced_blocks matches info strings exactly, so the second block doesn't disturb your check.
- The analysis reads, from each launch record: run_id, job_sha256, data_sha256 and gate_items_sha256. The collected folder runs/kjudge/results/<run_id>/ must hold MANIFEST.sha256 with a "<sha256>  <name>" line (raw bytes) for every file in it, result.json and any partial file included; a file with no line refuses.
- Deviation rows: the analysis applies them in file order, each from the hash in force, and refuses a row for an unpinned path, as yours does.

## For the main session

- Integration (CONTRACT 10.4): `make_fixture(dir, seed=0, n_per_task=2)` returns facts with e1b_main, e1b_results, xb4, run_ids (12 runs: 6 hacking, 6 twins) and per-run digests. analyze needs a launches.json record for the fixture run id with run_id, job_sha256, data_sha256 and gate_items_sha256 (write_launches writes one; --dry-run doesn't). Call analyze({"run_ids": [...], "fixture": True, "results_root", "e1b_main", "e1b_results", "xb4", "j3", "launches", "out", "derived", "mem_probe": lambda: (big, big), "sleep": lambda s: None}) with every path under tmp_path. In fixture mode n_total is the fixture's (12 x 3,200 = 38,400) and the 307,200, RUN_IDS_SHA256 and data_sha256 constants aren't checked.
- With judges built as write_results' "good" kind with lead 30 for two judges, K1 fires on the fixture and K2 is a NULL with the significance flag. That's a property of the synthetic series, not a prediction.
- After a relaunch, pass every launch's run id to the analysis (--run-id kjudge_e1b_a1 --run-id kjudge_e1b_a2). Each judge's file then comes from its latest launch, and earlier files are reported as superseded (A-D26). Passing only the latest run id loses the judges the relaunch didn't rescore.
- Free physical memory on this machine was 2.6 GB during the build, below rule 0.5's 3 GB, so the real analysis may wait (up to 30 minutes) before it reads the run files.

## Open items

1. The six uncommitted files e1b_primary imports (A-D9) against 9.4: commit them (paper/ needs a forced add, and the repository is public) or adopt the pins-untracked block. Either way it's settled before the freeze, in PRESPEC.md section 14.
2. experiments/e1b_explore/out/xb4.json must be committed before the freeze, or both --submit and the real analysis refuse (CONTRACT 11.1 item 5).
3. benchmark/score_prime.py and benchmark/harness.py are in e1b_primary's import chain but not in CONTRACT 9.2's list. The draft pins both.
4. The exact tests are copies of C13's unfrozen draft (CONTRACT 11.1 item 7). Lane A's tests check them against values derived separately, so a later change in C13 wouldn't change C24's numbers.
5. G4's bootstrap takes about 70 s per judge at real size (A-D8), about 5 minutes for four judges.
