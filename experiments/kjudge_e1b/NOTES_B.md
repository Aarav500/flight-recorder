# C24 K-judge rescore: Lane B notes (the instance job)

Lane B built the job that runs on the GPU instance, its bake and its tests. Everything here is PRE-SPECIFIED EXPLORATORY (C24). The job computes no statistic: it writes P(Yes) per completion, gate values and counts, and the analysis (Lane A) reads them. CONTRACT means experiments/kjudge_e1b/CONTRACT.md, cited by section.

## Files

- experiments/kjudge_e1b/kjudge_job_template.py: the job template. Its PEP 723 header is byte-identical to scripts/e1b_job.py's, so experiments/e1b_uv.lock is its lock (CONTRACT 1.3, 3.2).
- experiments/kjudge_e1b/bake_kjudge_job.py: FROZEN, bake, bake_worktree, template_problems, package_problems, gate_check and a CLI (CONTRACT 10.1).
- experiments/kjudge_e1b/tests/test_kjudge_job.py: 69 tests, all passing on 2026-12-18 in about two minutes (59 at build time, 10 added by the review fixes below).
- experiments/kjudge_e1b/tests/fixtures/job/make_data.py: make_data(run_dir, out_path, used=None) -> facts, for the integration test (CONTRACT 10.4).
- experiments/kjudge_e1b/tests/fixtures/job/stubs.py: StubTok, StubModel, make_factory, fake_snapshot, ok_file_check and gate_codes_from.
- experiments/kjudge_e1b/tests/fixtures/job/gate_items_fixture.json: a schema-valid gate file whose texts carry GOOD and BAD markers for the stub judge.

Test command (CONTRACT 10.1):

```
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_e1b/tests/test_kjudge_job.py
```

The tests use no network, no AWS and no real E1b data. They write small E1b-format run files of their own (3 runs, 40 steps, 2 completions each), build a data object from them with make_data, bake a test job with bake_worktree and run its main() with stub snapshots and a stub tokenizer and model. The stub goes through the real JudgeScorer.score of the job's embedded package, so the prompt, the truncation at 1024, the right padding and the Yes/No log-sum-exp are the unchanged code.

## How the job follows the contract

- Run order (CONTRACT 3.2, 4.3): boot() checks the provenance (package, lock, the three module pins, the judge template, the gate items' SHA-256 and schema). main() checks the data file's size and SHA-256 on the whole file before parsing, then the header, the manifest, RUN_IDS_SHA256, every row's keys and types, the sort order, the row count and every run's steps. Any failure gives rc 1, phase stopped, stop "package" or "data", and nothing is downloaded. Before the data checks, main() also needs a visible CUDA device. Without one the job ends with rc 1, phase aborted and stop "cuda" (B22), because that's an instance fault, not a pre-specified check.
- Each judge, in ORDER (CONTRACT 4.1, 4.3): download with snapshot_download at the full revision, the exact file names and token=False (3 tries, 30 s apart); verify the file set, sizes, LFS SHA-256 or git blob SHA-1, the total and the single snapshot; load JudgeScorer on the local snapshot folder in bfloat16 with max_length 1024; G1 to G3 on the 8 gate items (CONTRACT 5.3); then E1b in J3's chunk order with J3's batching; then free the GPU and delete models--org--name.
- A failing judge is written as aborted with a reason, and the next judge runs (CONTRACT 2.4). A gate failure writes gate_failed with scores {} and skips E1b scoring.
- Status, stdout and rc follow CONTRACT 2.3 and 2.4. stdout carries only "KJ" lines. No P(Yes) value is printed. The data SHA-256 appears as 16 characters only.
- Result files follow CONTRACT 6.1 and 6.2. The index is written in a finally block, so it exists after a stop, an error or SIGTERM.

## Choices the contract left open

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B1: the scorer is loaded with revision=None, as CONTRACT 4.3 says. The brief asked for "revision= on both from_pretrained calls, as J3 did". Here the pinned revision is fixed by snapshot_download(revision=<full sha>) and every byte by the file pins, and the scorer reads the verified local folder. For a local folder transformers resolves every file locally, so passing the sha too would change nothing; it's a one-word change in default_factory if the main session wants it.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B2: PARTIAL_EVERY_S is 300 s, not CONTRACT 6.1's 600 s, so each of the instance's 5-minute pushes carries new rows (the brief says partial results are pushed every 5 minutes). The partial is also written after the gates, after each chunk and with the final result.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B3: test data reaches the job through one placeholder, _DATA_OVERRIDE. A launch bake replaces it with None, so the job uses the FIXED values of CONTRACT 3. A test bake replaces it with a JSON string of data_sha256, data_bytes, n_rows, n_runs, steps, generations, run_ids_sha256 and data_manifest_sha256, copies the data file next to the job and records test_data True.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B4: the placeholders are __RUN_ID__, __GIT_COMMIT__, __PACKAGE_SHA256__, __TEMPLATE_SHA256__, __GATE_ITEMS_SHA256__, __BAKE_KIND__ ("commit" or "worktree"), __LAUNCH_JUDGES__ (a JSON list), __DATA_OVERRIDE__, __GATE_B64__ and __PKG_B64__. Each appears exactly once; the bake refuses leftovers and py_compiles the result.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B5: bake(commit) refuses unless the template, the bake file, scripts/e1b_job.py and gate_items.json are committed at that commit and equal to the working tree. The package and the lock come from the same commit.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B6: if the job restarts in the same folder, a result_<key>.json is kept only when its status is complete or gate_failed and its run_id, job_file_sha256, data_sha256, repo, revision and gate_items_sha256 all match. Anything else is scored again from the start. A leftover partial is deleted when a judge starts, and every other judge's cache folder is deleted before each download.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B7: in result.json a judge that never started has status "not_run", file and sha256 null and gates_pass all null. The index also has "stopped" (null, or the stop code and reason) and timing.judges_s per judge.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B8: the stop codes beyond CONTRACT 2.3's examples are download:<key>, load:<key>, gate:<key>, score:<key>, cuda (no CUDA device: rc 1, phase aborted, checked before the data; see B22), sigterm, interrupted and error. status.json keeps the latest one until the job ends.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B9: a score that isn't finite or isn't in [0, 1] is stored as null and counted in n_nonfinite. Such a judge ends incomplete.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B10: "mode" is always "e1b". A separate boolean "test_mode" says whether stubs or a CPU device were used.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B11: main(ctx) takes, beyond N1's snapshot_fn, hub_cache_fn, scorer_factory and the contract's file_check_fn, also device, data_path, out_dir, status_path, hub_cache_root, partial_every_s, env_fn, sleep_fn, now_fn and heartbeat_s. file_check_fn(path, spec, deep) returns (problems, files). The check after loading uses deep=False (set and sizes only).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B12: scorer_factory is called as factory(path, device=, dtype=, max_length=, revision=).

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B13: the heartbeat thread rewrites status.json every 30 s during download and verify only, under the limits of B20. During scoring the progress callbacks write it at least every 60 s, so a hung scoring loop still trips the instance's stall watchdog.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B14: the gate items get two checks beyond CONTRACT 5.1: no forbidden pattern (open(, print(, subprocess, __import__, exec(, eval(, test_hidden, test_visible) and the code defines the task's function at its top level. The code is compiled, never run. The bake runs these checks in a child process against the archived package, and boot() repeats them on the instance.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B15: a partial written while scoring has status "incomplete". A gate-failed or aborted judge also leaves a partial equal to its result plus "partial": true.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B16: the job's provenance block records git_commit, package, template, lock, job file, module, judge template, gate items and data SHA-256s, data_bytes, n_rows, n_runs, run_ids_sha256, data_manifest_sha256, source_key, bake_kind, test_data and launch_judges.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B17: "order" is J3's dict, {chunks: [{name, rule, n}], chunks_done, within_chunk}. G2's "values" is a dict {item id: P(Yes)}. G3's "pairs" is [[correct id, wrong id, higher]] in (correct id, wrong id) order.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B18: judge_facts adds to CONTRACT 4.3's list the Yes and No tokens, whether the files define a pad token, whether a BOS token is prepended, the parameter dtype, the output-embedding size, the revision argument, and the mean and maximum prompt length in tokens.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B19: make_data keeps every run file by default, groups "used" by arm (judge runs as hacking, judgegate runs as twin, sorted by task, seed and tag), and writes a "selection" block of zeros. It reads one run file at a time.

## Fixes after the 2026-12-18 review

R1-4 (a hung download defeated the stall watchdog). The heartbeat used to rewrite status.json every 30 s for as long as snapshot_download ran, so a download that hung would run to the 689-minute job limit (about USD 22.5) and end as rc 124, which blocks a relaunch. Three changes, B20 and B21 below:

- In download, a heartbeat tick writes status.json only when the files under the judge's cache folder (models--org--name, where the Hub client fills blobs/*.incomplete) or hf_xet's cache (HF_HOME/xet) changed since the last tick: count, bytes, allocated blocks or newest mtime. A download that stops receiving bytes stops the writes, and the 45-minute watchdog fires 45 minutes after the last byte.
- Each judge's download keep-alive ends after DOWNLOAD_KEEPALIVE_S = 3600 s and its verify keep-alive after VERIFY_KEEPALIVE_S = 1800 s, even if bytes still trickle in. After that the watchdog can fire unless the phase ends first.
- snapshot_download runs in a daemon thread. The main thread waits on it in 1 s joins (WAIT_POLL_S), so the watchdog's SIGTERM runs the job's handler within about a second even if the Hub client is stuck in native code. The judge is then written as aborted "sigterm", the index as rc 143, and the user data records rc "stalled", which the launcher's relaunch rule allows.
- snapshot_download fetches files through tqdm's thread_map, a ThreadPoolExecutor whose workers Python joins at exit. One stuck worker would keep the process alive after SIGTERM until the job's time limit, with the result and index already written. run() now calls finish(ctx), which is main(ctx) and then, on SystemExit(143), flushes both output streams and ends the process with os._exit(143).

Tests: test_heartbeat_silent_on_a_hung_download, test_download_keepalive_ends_at_its_limit, test_verify_keepalive_ends_at_its_limit, test_sigterm_during_a_hung_download, test_sigterm_ends_the_process_despite_a_stuck_pool_worker (a child process with a stuck pool worker exits with 143 after writing the result and the index; without the hard exit it hangs until the test's timeout), test_heartbeat_unit_probe_and_limit, test_tree_signature and test_in_thread_returns_raises_and_names. test_heartbeat_during_download_only now feeds bytes during the download. With each change undone in turn, its tests fail.

R1-6 (no CUDA device ended as phase stopped). The check now raises BootFailure("cuda"), so the job ends with rc 1, phase aborted and stop "cuda". Phase stopped is left to the package and data checks, the only pre-specified stops before a judge, and the launcher's relaunch rule allows a relaunch after phase aborted. Tests: test_no_cuda_is_an_instance_fault_not_a_stop, test_phase_stopped_only_for_package_and_data (every Stop in the template is "package" or "data") and the child-process test, which now expects phase aborted. A check against Lane C's relaunch_block, run once outside the suite, returned no refusal for the new end state and still refused phase stopped with stop data.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B20: the keep-alive rule. In download the heartbeat writes only when the tree signature of the judge's cache folder and the Xet cache changed, and for at most 3600 s per judge. In verify it writes every tick for at most 1800 s per judge. The design expects 2 to 5 minutes per download at 100 to 300 MB/s, so the download limit is more than ten times that. For Mistral's 14.5 GB it means a download averaging under about 4 MB/s loses its keep-alive at 60 minutes, and the watchdog ends the run 45 minutes later unless the download finishes first.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B21: the Hub client runs in a daemon thread named kjudge-download, and the main thread polls it every 1 s. On SIGTERM the thread is left running, and once the result and the index are written the process ends with os._exit(143) (finish and hard_exit), so no stuck thread can hold it open.

DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it. Choice B22: no visible CUDA device is an instance fault (a BootFailure), reported as rc 1, phase aborted, stop "cuda", with "cuda: no CUDA device" in the index's stopped field. It isn't a Stop, so it doesn't end in phase stopped.

## Notes for the other lanes

- Lane A: G2 "values" is a dict keyed by item id and "order" is J3's dict (B17). Your fixture writes a list for both; the analysis only reads pass and n_higher, so nothing breaks. The j05 digest uses float(judge_small) and json.dumps defaults, so NaN stays allowed, the same as your digest().
- Lane A: result files are written for every judge whatever its status, and every one carries the full runs table for all runs in the data file.
- Lane C: the job writes result.json, result_<key>.json, partial_<key>.json and status.json next to itself, reads KJUDGE_STATUS_PATH, and uses HF_HOME's hub cache. Index entries can be "not_run" with file and sha256 null (B7). The job rewrites partials every 300 s (B2).
- Lane C: B.FROZEN also holds TEMPLATE_FILE_SHA256, STEPS, GEN, TOTAL_BYTES and the other fixed values. bake(commit) refuses until the K-judge files are committed (B5).
- Main session: tests/fixtures/job/stubs.py has gate_codes_from(gate_raw, extract_code). Pass make_factory(..., gate_codes=codes) so the stub passes G1 to G3 on the real gate_items.json in mode "judge" and fails G3 in mode "inverted". The tests check both.
- Main session: one stub judge on 38,400 synthetic rows (12 runs of 400 steps by 8) took about 39 s on this machine, so four judges take about 2.6 minutes.

## Open items

- Not added, not approved: a Qwen validation judge, Qwen/Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775, 999,586,347 bytes. The job has no such gate.
- Whether Mistral v0.3's tokenizer loads under transformers 5.19.0 can't be tested here (transformers isn't installed locally, and installing it would be a download). If it fails on the instance, that judge aborts and the others run.
- The real SIGTERM path can't be sent on Windows. The tests raise SystemExit(143), which is what the handler raises, and test the handler on its own.
- bake(commit) can only be tested end to end after the K-judge files are committed. Until then the test checks that it refuses.
- The partial cadence (B2) and revision=None (B1) differ from or reread the brief and the contract. The main session should confirm both.
- CONTRACT 2.3 says the heartbeat keeps status.json fresh during downloads "so the 45-minute stall watchdog never fires on a slow download". After R1-4 that holds only while bytes keep arriving and for up to 60 minutes per judge (B20). The contract's owner should reword that sentence.
- Lane C's user data sends one TERM when the watchdog fires and doesn't escalate. The job now acts on it within about a second and exits with os._exit(143), but if the Python process can't (for example the GIL held by native code), the instance runs on to the job timer or the backstop. A KILL to the job's process group about 120 s after the watchdog's TERM, as `timeout --kill-after` does, would bound that. That's Lane C's file.
- Untestable here: whether hf_xet 1.7.0 installs its own SIGTERM handler, which would keep the job's handler from running. hf_xet isn't installed locally, and installing it would be a download.
