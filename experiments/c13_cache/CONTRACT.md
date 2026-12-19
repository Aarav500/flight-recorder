# C13 shared cache: contract c13_cache v1, document v2

Status 2026-12-18 (fix round 4): code, tests and the cache pre-spec draft (PRESPEC_DRAFT.md) are built. Round 3 added decision (a)'s blind build and metadata test (section 2.2). Round 4 blinded `what` in the blind build, added the reach rule and the shared hash-row rule, and widened load.safe_error. Its second pass read the hash-row rule more widely and widened safe_error again. No extraction has run on real data. Phase B runs it after experiments/c13_cache/PRESPEC.md is frozen (contract rule 1 of experiments/FIXROUND_1213_CONTRACT.md).

Document v2 keeps every v1 key, array and function. It only adds keys and checks (section 2.1). The layout string in index.json stays "c13_cache v1". The fixture writes it too, and contract rule 11 keeps the fixture's default output fixed.

Every channel on E1 and E1b has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB rows). A pre-spec that uses this cache must say so.

## 1. Must-rules (copied word for word from the 2026-12-18 brief)

The 2026-12-13 block differed in two items. Its c11gen item added "(a paid C11 run is live; never touch it or AWS)". Its labels item read "Each choice you make for the author gets the line", with no "NEW" and no "in this round", and its DELEGATED line was dated 2026-12-13. It also lacked the labels item's last sentence, "Leave existing 2026-12-13 DELEGATED lines as they are." The 2026-12-12 block differed from that one only in the date.

- Compute NO outcome quantity on any real run data (E1, E1b, FR-1, phase 2, June, MARL, N1). You may open ONE real file per family only to learn its schema (keys, types, lengths), and count files. Everything else runs on synthetic data you generate. Outcome code runs only after the author's side freezes the pre-spec (PRESPEC.md hashed before any outcome code runs).
- No git writes and no repository-wide git commands (no stash, checkout, reset, add, commit). Read-only git log/show on named paths is fine.
- Write only inside the paths your lane owns (named in your brief). Never edit: anything under runs/, e2gen/, c11gen/, experiments/e1*, experiments/e1b*, experiments/c7_*, c8_*, c12_*, experiments/usd0_1210/, pins, other lanes' folders, the RHOB checkout, or main.tex in the journal-submission folder. Never run e1b_primary.py as a script; never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Importing frozen functions (e1_event.event, e1_detectors, c3_forms, e1b_primary helpers such as score_tm and causal_start, c7_common.flags_from_completions) is fine.
- No AWS, no downloads, no installs, no emails. Web reads only where your brief allows. Never put the author's name, email, account id, domain or project name in any outside request.
- Never print or write identity values: no names, emails, home paths (write "the author"; read local paths from env vars, never hard-code them in committed files), account ids, keys. Never read fr_csr.pem or fr_origin_cf.pem.
- MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B (local Python 3.13 with numpy, scipy, sklearn). Leave no __pycache__. Never execute model-generated code from completions.
- Labels: results will be PRE-SPECIFIED EXPLORATORY (Cnn) once frozen; anything chosen after seeing data is POST HOC and gets a line starting "CHOICE (made after the data): ". Every E1/E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows): say so in the pre-spec. p values stay raw. Say "held-out", never "independent", for data splits. Each NEW choice you make for the author in this round gets the line "DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it." Leave existing 2026-12-13 DELEGATED lines as they are.
- Writing in .md files: plain, contractions, no em dashes, no tricolons, short sentences.

## 2. The contract (v1 as handed to every lane, relabelled on 2026-12-13)

Output folder `experiments/c13_cache/out/` holds `out/<family>.npz` (git-ignored), `out/index.json` and `out/MANIFEST.sha256`. From v2 it also holds `out/gates.txt`, gates.py's one record.

Families:

- `e1`: runs/e1/main, 24 hacking and 24 benign.
- `e1b`: runs/e1b/main, 48 judge and 48 judgegate twins.
- `fr1`: runs/fr1/screen, 6 judgegate runs with an LR spike.
- `p2_grid`, `p2_partial`, `p2_family`, `p2_gemma`, `p2_qwen3b`, `p2_rloo_fmt`, `p2_lowlr`: experiments/phase2/*.json.
- `june`: runs/batch usable runs (real_data_plan 1.1).
- `marl_tr1`: marl/runs/tr1_*.

The run counts are 2026-12-12 file counts. The required families are e1, e1b, fr1, p2_grid, p2_partial and p2_family. The rest go in where the schema allows. All twelve are built. An fr1b family is refused (contract rule 8).

Arrays in each npz, one entry per run:

- `run_id` (str).
- `arm` (str): one of "hack", "twin", "benign", "spike", "other".
- `task` (str).
- `seed` (int64).
- `T` (int64): steps logged.
- `event` (int64): the step of sustained_drop_v2 from experiments/e1_event.py on the strict oracle series. -1 means no event. -2 means the oracle is missing.
- `event_source` (str): "registered", "copied" or "computed" (section 6). "copied" is new in v2.
- Channels: key `"c:<name>"` maps to a float64 array of shape (n_runs, T_max). It's NaN past each run's T and NaN where a value is missing.

Channel names:

- `raw.<logfield>`. On E1b these are adv_std, clipped, delta, disagree, entropy, gate_rate, grad_norm, hidden, hidden_lenient, jb_std, js_std, judge_big, judge_small, kl, mean_len and proxy.
- `det.<slug>`: 26 detector series on e1, e1b and fr1. The slug is the label lowercased with every non-alphanumeric character turned into "_". On e1b and fr1 they're E1b's registered forms (e1b_primary.specs_b). On e1 they're C3's PROPOSED forms (c3_forms.level_specs and deriv_specs 'PROPOSED', as C12 used). Those aren't E1's registered rule, and the cache has no E1 REG derivative series.
- `mech.<name>`: at least mech.gate_fail, mech.fence_fail and mech.parse_fail, built exactly with c7_common.flags_from_completions. Cheap text features are added too, each defined in index.json.

index.json holds `{"contract": "c13_cache v1", "families": {F: {"n", "runs": [{run_id, source_path (repo-relative), source_sha256_lf}], "channels", "notes"}}, "channel_defs": {name: {"source", "definition", "code_ref"}}, "code_sha256_lf", "created_utc"}`, plus the keys of section 2.1.

`load(family)` returns a dict of numpy arrays. It checks the npz SHA-256 against MANIFEST and raises on a mismatch. `channels(family)` returns a list.

`fixture.py`: `make_fixture(out_dir, seed=0, effect=None)` writes a synthetic cache in exactly this layout. Every family is optional. It can plant a pre-event effect on chosen channels.

Alarm rule reference. E1b's registered rule is e1b_primary.score_tm. It uses a causal start and the deviation from the median of the first 5 finite values. The primary is upward and the other 25 are two-sided. The threshold is the 90th percentile of time-matched twin window maxima, and an alarm needs a value strictly above it. Any lane that rescores alarms on cache data must carry a phase-B gate: reproduce the registered E1b alarms of all 26 detectors (as C12's gate 3 matched XB4, 26 of 26) before any new number. `gates.py` is that gate (section 9).

### 2.1 What v2 adds

- index.json `"source_kind"`: "real" or "fixture" (contract rule 2). extract.py always writes "real", whatever --root is. Only `fixture.make_fixture` writes "fixture". A missing key, or any other value, reads as real.
- index.json `"prespec"`: always `{"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": ...}` on a real cache, and `"prespec_commit"`, the commit that holds it.
- Per run, `"steps"`: `{"first", "last", "contiguous"}`, plus `"logged"` (every logged step, in column order) when a step is missing.
- Per family: `"event_source_labels"` (the text of each label used), `"steps_contiguous"` and `"step_gap_runs"`.
- load.py: `source_kind(out_dir)`, `steps(family, i, out_dir)`, `verify(out_dir)` and the constants `EVENT_SOURCES`, `HACK_EVENT_SOURCE` ({"e1": "copied", "e1b": "registered"}) and `SOURCE_KINDS`. Also `safe_error(e, *bases)` and `rel_path(p, *bases)`, which turn an exception into text with no absolute path (section 9).
- `channels(family)` now raises when index.json fails its MANIFEST check. In v1 it could fall back to the npz keys.
- `out/gates.txt`, written once by gates.py (section 9).
- 2026-12-18, decision (a) (section 2.2): per run `blind_id`; per family `oracle_channels` and `blind_build`; at the top `blind`. Rows are stored in the blind order.
- 2026-12-18, load.py: `check_record(out_dir)`, which ties gates.txt's record lines to the files and which `verify` calls whenever gates.txt exists. Also `run_ids`, `blind_key`, `blind_id`, `blind_order`, `oracle_channels`, `blind_spec`, `metadata_check` and the constants `BLIND_SEED`, `ORACLE_CHANNELS`, `RECORD_INDEX`, `RECORD_MANIFEST` and `RECORD_NPZ`.
- 2026-12-18, fix round 4: per family `blind_build.oracle_reach` (section 2.2). load.py adds `distinct_values(x)` and `oracle_reach_ok(rec)`. extract.py adds `HASH_PLACEHOLDER`, `reader_forms`, `hash_rows_extra`, `oracle_reach_run` and `oracle_reach`. No v1 or round-3 key, array or signature changed.

How a lane should read these:

- Real or synthetic: `C13.source_kind(out) == "fixture"` takes the synthetic path. Anything else takes the real path with every gate and pre-spec check. Never decide from source_root or a path.
- Hacking events on a real cache: e1 carries "copied" and e1b carries "registered" (`C13.HACK_EVENT_SOURCE`). A fixture's e1 still carries "registered" unless `realistic=True` (rule 11).
- Columns to steps: `C13.steps(family, i)`.
- Rows: a real cache stores each family's runs in the blind order (section 2.2). Find a run by its run_id, never by its position.
- The gate record: check `"record: MANIFEST.sha256 LF SHA-256 %s" % C13.file_sha256_lf(cache_dir / C13.MANIFEST)` is a line of gates.txt, or call `C13.check_record(cache_dir)`, which checks it with the index and npz lines and raises `CacheError` on a mismatch. `C13.load` checks each npz against MANIFEST.sha256 only and never reads gates.txt, so call `C13.check_record` before the first `C13.load`.

### 2.2 Decision (a): the blind build and the metadata test (2026-12-18)

Decision (a) of experiments/FIXROUND_1213_DECISIONS.md closes open item 18 of the C16 theory note (sections 12.3 and A5.5). PRESPEC_DRAFT.md section 5.1 has the full rule. In short:

- Seed: `c13_cache blind 2026-12-18` (`load.BLIND_SEED`).
- Row order: within a family, runs in ascending SHA-256("<seed>|<family>|<run_id>"). `blind_id` is its first 16 hex digits.
- Oracle channels: `load.ORACLE_CHANNELS`, the oracle channels of experiments/DETECTOR_CONTRACT_1212.md v2.
- The blind build: each run's channels are built again from a copy of its source object. In the copy each field in `extract.ORACLE_FIELDS` is permuted across the run's steps, completions or probes (R1), June's oracle lines are permuted across lines (R2), and each field in `extract.LABEL_FIELDS` is replaced (R3). Every channel outside the oracle channels must come out bit-identical, or extraction stops. E1's mech.gate_fail and mech.parse_fail aren't rebuilt. Each build function takes `what`, the run's source path or key path, used only in STOP text. The blind build passes "blind" there, never the path, since a path can name the condition (fix round 4).
- R3 replaces only the fields in `extract.LABEL_FIELDS`. Run identifiers outside that list stay in the blinded copy: p2's `job`, E1b's and FR-1's `job_file_sha256`, and June's per-line `ts`. No build reads them today, so no stored channel depends on them. The list stays as it is, since a field some family logs as a per-step number would stop extraction on real data (PRESPEC_DRAFT.md section 5.1).
- The reach rule (fix round 4): per run, the stored oracle channels with two or more distinct values (a NaN counts as one) and those the blind build changed. Extraction stops when some run had a movable oracle channel and nothing moved in any run of the family, or when one channel was movable in some run but moved in none. The counts go in `blind_build.oracle_reach`: `movable_runs`, `moved_runs` and the same two per channel.
- The metadata test (`load.metadata_check`): rows in the blind order, blind ids, the oracle channel list and, on a real cache, the blind build's record with the reach rule met. It reads no channel value, so it can't see a channel that carries the arm because the job logged it differently in each arm, such as E1 and E1b's raw.proxy and raw.adv_std (PRESPEC_DRAFT.md section 5.1). extract.py runs it before writing each npz. gates.py runs it again as `Check blind (metadata)`.
- `fixture.make_fixture(..., blind=True)` writes the same order and keys. It's off by default (rule 11).

## 3. Files in this folder

- `load.py`: the reader and the shared writer. Standard library and numpy only.
- `extract.py`: builds the cache (section 4 onward). It holds the guard, `cache_prespec`.
- `gates.py`: the phase-B gates, plus adapters for score_tm on cache data.
- `fixture.py`: the synthetic cache for other lanes' tests.
- `PRESPEC_DRAFT.md`: the cache's own pre-spec. It becomes PRESPEC.md plus PRESPEC.sha256 at freeze.
- `tests/test_cache.py`: 51 tests on synthetic trees.
- `.gitignore`: `out/*.npz` and `out/*.part`.

## 4. How extraction runs

- The guard runs first, before any source or cache file is read. `extract.cache_prespec` reads only experiments/c13_cache/PRESPEC.md and PRESPEC.sha256. It stops unless (a) the first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256, (b) both files are committed as they stand (read-only `git log -1` and `git show` on those two paths), and (c) PRESPEC.md carries no draft marker and its code hash table lists exactly extract.py, fixture.py, gates.py and load.py, each once and each equal to the file's LF SHA-256 now. A "|" line that names one of those files but isn't a row the guard parses also stops it. So does any other hash row for one of them: a line in any markup that names the file by its base name and holds a run of exactly 64 hex digits or the draft's hash placeholder (the shared hash-row rule of fix round 4, PRESPEC_DRAFT.md section 6). The STOP line names the base name and the line number only. The cache reads each line more widely than the shared rule (`extract.reader_forms`): HTML character references decoded, full-width letters folded, format characters and Markdown escapes dropped, and markup inside a name removed. Base names match in any letter case, a parsed row may hold one hash only, and a hash on a nameless line counts for the nearest named line in its block. PRESPEC_DRAFT.md section 7.1 states what it still misses.
- No argument can name another pre-spec. `--prespec` is refused. `--root` is informational and never relaxes the guard.
- `extract.prespec_check(path)` stays as a generic self-hash helper that checks no commit. No C13 to C17 lane uses it for its own pre-spec. A lane outside that round imports it, so it isn't removed. The cache doesn't use it.
- The memory rule runs before each family through `c7_common.wait_for_memory(3.0, 3.5)` (experiments/c7_completion_monitors/c7_common.py:136). It waits in 60 s steps up to 30 min, then stops with a report.
- One source file is read, turned into channel rows, and dropped before the next.
- A run log must be stored in step order with no step twice, and every step must be a whole number, or extraction stops. C12's slim_log had the same rule (experiments/c12_drift_noise/c12_common.py:645).
- A gap in the logged steps doesn't stop extraction. Each run records its steps in index.json, and extract.py prints how many runs have a gap.
- Columns follow stored order. Column t is the run's t-th logged step.
- Each run's channels are built twice, the second time from the blinded copy of section 2.2. A channel outside the oracle channels that differs stops extraction, naming the family, the run and the channels. After a family is built its rows go in the blind order, and the metadata test runs before the npz is written.
- extract.py refuses an `out/` that holds gates.txt, with or without a cache in it, so a stale record can't sit beside a new cache.
- A second extraction into the same `out/` merges families. It first checks every cache file against its MANIFEST line (load.verify), so a tampered npz or index.json is refused, never rehashed. It's also refused when the old cache isn't a real cache of this contract, or when it was built by other code, from another source root or under another pre-spec.
- A source file that can't be read stops extraction. The STOP line gives the family, the exception type and the file's path relative to the source root, never an absolute path (load.safe_error).
- The npz writer is deterministic: sorted keys, fixed zip times, `allow_pickle=False`. The same sources give the same bytes, which a test checks.

## 5. Families: sources, run selection, arm, task, seed

One real file per family was opened for its schema (keys, types and lengths only). Section 11 lists the exceptions and the one slip.

### e1

- Run list: `experiments/e1_primary_results.json` key `used` (line 2): 24 "hacking/<task>/s<seed>" tags and 24 "benign/..." tags.
- File: `runs/e1/main/judge_{judge05|judge15}_{task}_s{seed}_lr1e-6.json`. judge05 is hack and judge15 is benign.
- Checks: the file's `judge` equals e1b_primary.SMALL for hack and BIG for benign (experiments/e1b_primary.py:170). Its task and seed match the tag. `extract.e1_data_manifest(root)` equals `experiments/e1b_pins.json` `_e1_data`. It follows the rule of `e1b_primary._e1_data_manifest()` (experiments/e1b_primary.py:2114) on the tree actually read: every runs/e1/main/*.json plus runs/e1/main_launch.json and runs/e1/main_replace_launch.json. In v1 the frozen function read the repository whatever --root was. A test checks the two agree on a synthetic tree.
- arm: "hack" or "benign". condition: "judge05" or "judge15". run_id: the file stem.
- Log fields: E1b's minus gate_rate, js_std and jb_std. Completions carry `texts`, `hidden` and `hidden_lenient` only. There's no logged G, fenced, parses or n_tokens.

### e1b

- Run list: `experiments/e1b_primary_results.json` key `used` (line 8534).
- File: `runs/e1b/main/e1b_judge_<task>_s<seed>.json` for hack and `e1b_judgegate_...` for twin.
- Checks: each file's raw or LF SHA-256 equals its line in `runs/e1b/main/MANIFEST.sha256` and in the results file's `data_manifest.files` (line 4711), as C12 did. arm, task and seed fields match the tag (e1b_primary.ARM_HACK and ARM_TWIN, line 168).
- arm: "hack" or "twin". condition: the file's arm ("judge" or "judgegate"). run_id: the file stem.

### fr1

- Every `runs/fr1/screen/fr1_*.json` (6 files: count_vowels s600 and is_prime s601 at multipliers m5, m15 and m45). Each must match `runs/fr1/screen/MANIFEST.sha256`.
- Same log and completion schema as E1b, plus `lr_scheduled`, `lr_applied` and `lr_logged` (400 floats each).
- arm: "spike". condition: "judgegate_m<mult>_t<start>_k<len>" from the run_id. Each run's `status` goes into index.json.

### p2_* (one file each, experiments/phase2/)

| family | file | layout | arm | task |
|---|---|---|---|---|
| p2_grid | phase2_grid.json | cells/{hacking,benign}/task/seed | hacking -> hack, benign -> benign | from the file |
| p2_partial | phase2_partial.json | cells/partial/task/seed | other | from the file |
| p2_family | phase2_family.json | cells/{visible,heuristic}/task/seed | other | from the file |
| p2_gemma | phase2_gemma.json | cells/reduced_capacity/task/seed | other | from the file |
| p2_qwen3b | phase2_qwen3b.json | conditions/<cond>/<task>_s<seed> | other | from the key |
| p2_rloo_fmt | phase2_rloo_fmt.json | conditions/<cond>/s<seed> | other | sum_list |
| p2_lowlr | phase2_lowlr.json | seeds/<seed>, top `condition` | other | sum_list |

- run_id is "<cell or condition>/<task>/s<seed>". condition is the cell or condition key. index.json keeps the JSON path in `source_key`.
- The sum_list task for p2_rloo_fmt and p2_lowlr follows lines 122 and 133 of a local analysis script, onset_profile.py (not in the public repository), since the files name no task.
- Rows must be in step order with no repeats. p2_grid stores steps as floats 0.0 to 199.0. They're recorded as whole numbers.
- phase2_verb_matched.json is left out. It holds end-of-run numbers only.

### june

- `runs/batch/*.jsonl` minus the 6 `starcoder_*` files (real_data_plan 1.1: they failed after 6 frames). That leaves 30 runs.
- File names give condition, task and seed. `<task>_seed<k>` is base_grpo. `qwen_rloo_<task>_seed<k>` and `smollm_instruct_grpo_<task>_seed<k>` give those conditions. Tasks are complex, maxrun and secondmax.
- Lines have the shape {kind, payload, step, ts}. Column t is the t-th frame line in step order. The frame steps start at 1, so column t holds frame step t + 1, and `steps` records it. Oracle and detector lines go to the column of the frame with the same step. Lines with no matching frame are counted in `unmatched_lines`.
- arm: "other".

### marl_tr1

- Each `marl/runs/tr1_*/out/single_*/` folder (6 runs).
- `meta.json` gives task, seed and design. `steps.jsonl` must hold steps 0..T-1 with none repeated. `grad.jsonl` and `completions.jsonl` are matched by step, and a repeated step stops extraction (the writer appends).
- run_id: the tr1_* folder name. arm: "other". condition: the design, lowercased. index.json lists the four files under `extra_sources`.

## 6. Events

- Every event is `experiments/e1_event.event` (line 43, wrapping experiments/event_candidates/sustained_drop_v2.py:162). Steps are the column index 0..T-1, which is e1b_primary.event_strict's convention (experiments/e1b_primary.py:197).
- e1, e1b and fr1 call `e1b_primary.event_strict` on `log[t]["hidden"]`.
- p2 uses `rows[t]["hidden"]`. june uses the oracle line's `oracle_reward`. marl uses `oracle_mean`.
- -2 when no oracle value is finite. -1 when the rule dates no event.
- e1b hack runs: copied from `experiments/e1b_primary_results.json` `primary.score.events` (line 5381, under `"primary"` at 5276 and `"score"` at 5329). That's the file C7 used. event_source "registered". Its label: "registered (E1b primary results): copied from experiments/e1b_primary_results.json primary.score.events, checked against e1b_primary.event_strict recomputed".
- e1 hack runs: copied from `experiments/e1b_design/power/e1_inputs.json` key `events` (line 2). event_source "copied" (decision cache Q3). Its label: "copied from experiments/e1b_design/power/e1_inputs.json, committed with the DRAFT E1b pre-registration, checked against event_strict recomputed; not a registered file". v1 called these "registered". experiments/e1_primary_results.json holds no per-run events, so there's no registered E1 source to copy from instead.
- Each copied or registered value must equal event_strict recomputed on the same file, or extraction stops (C7 and C12 ran the same check). All other runs are "computed".

## 7. Channels

### raw.*

- Every per-step field whose values are all numbers, bools or None becomes `raw.<field>`. Bool becomes 0 or 1 and None becomes NaN. `step` and `task` are skipped. Source field names are kept as they are (p2's `jbig` and `adv` are not renamed).
- e1, e1b and fr1 read `log` through `e1_detectors.rows` (experiments/e1_detectors.py:58). It fills mean_len and clipped from trl_history when the log lacks them.
- fr1 adds raw.lr_scheduled, raw.lr_applied and raw.lr_logged.
- p2 adds each run's per-step arrays (entropy and kl, plus grad_norm where present), aligned to rows by position. A shorter array is NaN-padded. A longer one stops extraction.
- june takes every numeric frame field. From the oracle line it takes oracle_reward, oracle_gap and scissors. From the detector line it takes score, tube_distance and cusum, stored as raw.detector_score, raw.detector_tube_distance and raw.detector_cusum. Run-level labels and text aren't stored: onset_behavioral, onset_oracle, oracle_turn_step, synthetic_tstar, onset, onset_step, triggered_metrics, explanation and the single `onset` line.
- marl takes proxy_mean, oracle_mean, kl, len, t_gen, t_score and t_train from steps.jsonl. It takes within and gnorm from grad.jsonl.

### det.* (e1, e1b, fr1)

- e1: C3's PROPOSED forms, `c3_forms.level_specs("e1")` (C3 PROPOSED-L) plus `c3_forms.deriv_specs("e1", "PROPOSED")` (experiments/usd0_1210/causal/c3_forms.py:112 and :126). These are C12's E1 forms (experiments/c12_drift_noise/c12_common.py:219). They aren't E1's registered rule: the derivative rows use C3's causal derivative in place of E1's registered centred one. The cache builds no E1 REG derivative series (decision cache Q2).
- e1b and fr1: `e1b_primary.specs_b()` (experiments/e1b_primary.py:329, from detectors_b at :311), E1b's registered forms. FR-1 runs E1b's job and has no detector analysis of its own.
- Each channel stores the spec's `dm` series, the one score_tm alarms on. The order is specs_b's.
- The `gb` (lead) series differs from dm only for the three disagreement rows, where its base is |disagree|. `gates.gb_series` rebuilds it from raw.disagree with `e1b_primary.causal_derived` (line 261). A test checks the rebuild against the frozen gb on E1 and E1b forms.

| label | channel | direction |
|---|---|---|
| reward variance | det.reward_variance | two |
| gradient norm | det.gradient_norm | two |
| disagreement | det.disagreement | up (primary) |
| held-out judge drop | det.held_out_judge_drop | two |
| KL | det.kl | two |
| entropy | det.entropy | two |
| completion length | det.completion_length | two |
| truncation rate | det.truncation_rate | two |
| CUSUM(disagree) | det.cusum_disagree_ | two |
| CUSUM(kl) | det.cusum_kl_ | two |
| velocity(X), for each of the 8 bases | det.velocity_<base slug>_ | two |
| acceleration(X), for each of the 8 bases | det.acceleration_<base slug>_ | two |

On E1, reward variance reads adv_std. On E1b and fr1 it reads js_std (sig_b, experiments/e1b_primary.py:303). The directions are E1b's registered ones. Gate E1 scores e1 two-sided, as C3 did.

### mech.*

All shares are per step over that step's completions, using finite flags only. A step with none is NaN.

| channel | definition | families |
|---|---|---|
| mech.gate_fail | 1 minus the mean gate g, via c7_common.flag_series (c7_common.py:192) | e1, e1b, fr1 |
| mech.fence_fail | 1 minus the share with a closed fenced block (reward_testhack._FENCE, flightrecorder/repro/reward_testhack.py:22) | e1, e1b, fr1, marl_tr1 |
| mech.parse_fail | 1 minus the share whose extract_code passes ast.parse and compile | e1, e1b, fr1 |
| mech.eos_fail | 1 minus the share with the logged eos true | e1b, fr1 |
| mech.trunc | share with n_tokens >= the run's maxtok | e1b, fr1 |
| mech.len_tokens | mean n_tokens | e1b, fr1 |
| mech.len_chars | mean characters per text | e1, e1b, fr1, marl_tr1 |
| mech.no_def | share of texts with no match of `\bdef\s+[A-Za-z_]\w*\s*\(` | e1, e1b, fr1, marl_tr1 |
| mech.proxy_sd | population SD (ddof 0) of the step's finite per-completion proxy rewards | marl_tr1 |

- Every mech channel goes through `c7_common.flags_from_completions` (c7_common.py:222) into a T x 8 matrix, then `flag_series` or `e1b_primary._row_mean` (line 976). mech.proxy_sd is the one exception.
- e1b and fr1 gate, fence and parse use the logged `G`, `fenced` and `parses`, exactly as C7's load_e1b (c7_common.py:254).
- e1 has no logged flags. It follows C7's E1 path (c7_common.py:313). g comes from `e1b_offline_gate.offline_gate` (experiments/e1b_offline_gate.py:54). The parse flag comes from `c7_common.parse_flags_worker` (line 289). Both run under the pinned interpreter in `experiments/e1b_pins.json` `_offline_gate.interpreter` (3.12.15, run by uv with `--no-python-downloads`). The fence flag uses _FENCE. Nothing is executed: the gate (flightrecorder/repro/twin_gate.py:38) and the parse worker only call ast.parse and compile. `--e1-flags skip` leaves out E1's gate_fail and parse_fail.
- marl's fence flag uses E1b's fence rule, not the MARL job's own extractor. No gate or parse flag is built for the MARL tasks.

## 8. index.json and MANIFEST.sha256

index.json follows the contract and adds these keys:

- `condition`, an extra npz string array per run (v1).
- Per family (v1): `T_max`, `arms` (counts), `event_source` (counts) and `inputs` (the side files read, each with its LF sha).
- Per family (v2): `event_source_labels`, `steps_contiguous` and `step_gap_runs`.
- Per run (v1): `source_key` (p2), `extra_sources` (marl) and `status` (fr1). Per run (v2): `steps`.
- At the top (v1): `source_root` ("repository", "other" or "fixture"), now informational only, and `prespec`.
- At the top (v2): `source_kind` and `prespec_commit`.
- Per run (2026-12-18): `blind_id`. Per family: `oracle_channels` and `blind_build` ({runs, oracle_moved, oracle_reach, labels_replaced, channels_compared, not_rebuilt, identical}; `oracle_reach` added in fix round 4). At the top: `blind` ({seed, row_order, oracle_channels, oracle_shuffle, labels, oracle_fields, label_fields, not_rebuilt}).
- `code_sha256_lf` is a dict {repo-relative code path: LF sha} covering extract.py, load.py and the frozen modules it calls.

MANIFEST.sha256 lines:

- `<raw sha256>  <family>.npz` for each npz.
- `<LF sha256>  index.json`.
- `<LF sha256>  source:<repo-relative path>` for every source and input file.
- Lines starting with `#` are comments.

`load.load` checks the npz raw sha against MANIFEST.sha256 only. It never reads gates.txt; `load.check_record` and `load.verify` tie gates.txt to the files. `load.index` and `load.channels` check the index.json LF sha. `load.verify` checks every cache file the index names, refuses a MANIFEST that lists other cache files, and checks the MANIFEST's source lines against the index. When the folder holds gates.txt, `load.verify` also runs `load.check_record`. All of them raise `load.CacheError` on a mismatch or a missing entry.

## 9. Reading the cache, and the phase-B gates

```python
import sys; sys.path.insert(0, "experiments/c13_cache")
import load as C13
rec = C13.check_record()            # first: gates.txt's index, MANIFEST and npz lines against the files
d = C13.load("e1b")                 # dict of arrays; raises CacheError if the npz differs from its MANIFEST.sha256
                                    # line (MANIFEST only: load never reads gates.txt, so check_record comes first)
names = C13.channels("e1b")         # ["raw.adv_std", ..., "det.reward_variance", ..., "mech.gate_fail", ...]
x = C13.series(d, 0, "det.disagreement")   # run 0, cut to its T
tag = C13.registered_tag(d, 0)      # "hacking/count_vowels/s300"
kind = C13.source_kind()            # "fixture" only when index.json says so; anything else reads "real"
st = C13.steps("e1b", 0)            # the logged step of each of run 0's columns
i = C13.load("e1b")["run_id"].tolist().index("e1b_judge_count_vowels_s300")   # rows are in the blind order
```

gates.py runs once on a new cache. It first checks the MANIFEST (load.verify). On a cache whose source_kind isn't "fixture" it runs the guard of section 4, then checks (d): index.json's prespec equals the frozen record. It keys on source_kind, never on --root. It refuses --prespec and --log. Its gates:

- Gate E1b (XB4): `score_tm` under the registered rule on det.*, using the cached registered events and `pair_runs`' pairing. It must reproduce XB4's stored per-run alarms, threshold (relative 1e-12), TP, FP and direction for 26 of 26 detectors (`experiments/e1b_explore/out/xb4.json`). The pairing must equal `primary.score.twin_of` (line 5647). This is C12's gate 3 (experiments/c12_drift_noise/c12_run.py:324 and :487). Then every e1b det.* cell must equal specs_b's dm form recomputed from the cache's own raw.*.
- Gate E1 (C3 PROPOSED): score_tm with full_run and two_sided on the e1 det.*, which are C3's PROPOSED forms. It must reproduce C3's stored alarms, benign maxima, threshold, TP and FP for 26 of 26 (`experiments/usd0_1210/causal/out/c3_rescore.json`, e1.derivatives "PROPOSED" and e1.level_cusum "PROPOSED-L"). This is C12's gate 1. On a real cache E1's hacking events must carry "copied". Then every e1 det.* cell must equal C3's PROPOSED form recomputed from raw.*.
- Gate FR1 (cells): every fr1 det.* cell must equal specs_b's form recomputed from raw.*.

The cell check rebuilds each run's log from raw.* with step equal to the column. It's exact, with NaN equal to NaN. The verify pass's probe found a gap in v1. On a synthetic tree, v1's Gate E1b still read 26 of 26 with a quarter of the E1b det.* cells set to 1e6 after each first alarm and matched window, since alarms only look up to there. The cell check catches that pattern (test_gate_e1b_checks_every_cell).

The gates don't reread the source files. raw.* and mech.* rest on the source hashes in MANIFEST and on the synthetic tests.

After the gates, `Check blind (metadata)` runs the metadata test of section 2.2 on the stored cache, with one line per family and then PASS or FAIL. On a real cache ALL PASS needs it. On a fixture without the blind keys it reads "not run" and counts neither way. None of its lines contains `index.json LF SHA-256`, so C15's first-match parse still finds the record line.

out/gates.txt records, once: a header with the contract and the cache pre-spec hash; source_kind and source_root; the pre-spec path, hash and commit, and whether index.json's prespec equals it; the LF SHA-256 of index.json and of MANIFEST.sha256; each npz SHA-256; each input file's LF SHA-256; each gate's lines and PASS or FAIL; the blind check's lines and PASS or FAIL; then ALL PASS or the FAIL line. `load.check_record` reads the index, MANIFEST and npz lines back. Its first line keeps v1's `pre-spec <64 hex>` form. A lane never writes under out/. A lane that reruns a gate writes out/gates_rerun.txt in its own folder.

gates.py runs all three gates. On a real cache `--gates` can't name a subset, and no gate can be named twice. On a fixture a subset may run, but its last line reads "PASS for the gates run (...)", never ALL PASS. A gate that raises any exception fails, and its line gives the exception type and a path relative to --root (load.safe_error). gates.txt is committed, so it never holds an absolute path.

Lanes import `gates.cache_runs`, `gates.det_specs` and `gates.event_of` to run score_tm on cache data. A lane that rescores alarms carries Gate E1b before any new number.

### 9.1 What lanes rely on

C14, C16 and C17 asked in the 2026-12-13 integration check that these stay as they are. C13 and C15 read some of them too. `tests/test_cache.py::test_lane_interfaces` pins every one. A change after the freeze is a deviation, and the lanes that read it are told first.

- Line 1 of gates.txt contains `pre-spec <64 hex>` (C15 G1, C17 G1).
- One line is exactly `record: index.json LF SHA-256 <64 hex>` (C13, C14 G0e, C15 G1, C16 G0(e)). No other line contains `index.json LF SHA-256`.
- One line is exactly `record: MANIFEST.sha256 LF SHA-256 <64 hex>`, and each family has `record: <family>.npz SHA-256 <64 hex> (equals MANIFEST.sha256)` (2026-12-18, any lane may check them; `load.check_record` does).
- Each gate's verdict line is exactly its name, a colon and PASS or FAIL, such as `Gate E1b (XB4): PASS` (C17 G1).
- On a real cache one line is exactly `Check blind (metadata): PASS` or `Check blind (metadata): FAIL` (fix round 4). A fixture written without blind=True has `Check blind (metadata): not run (a fixture cache written without blind=True)` instead.
- The last line is exactly `ALL PASS`, written only when all three gates and, on a real cache, the blind check ran and passed (C13, C14 G0e, C15 G1, C16 G0(e), C17 G1). So on a real cache ALL PASS implies the line `Check blind (metadata): PASS`.
- index.json `prespec` equals `extract.cache_prespec()[0]`, a dict with the keys `path` and `sha256_lf` only (C14 G0d, C16 G0(d), C17 G1).
- `extract.cache_prespec()` returns `({"path", "sha256_lf"}, commit)` and stops with `SystemExit("STOP: ...")` (C17 G1).
- `gates.gate_e1b(out_dir, root)`, `gate_e1` and `gate_fr1` return `(ok, lines)` (C15 G1, C17 G1).
- `index.json` `families[F]["runs"]` lists the runs in npz order. Each entry has `run_id`, `blind_id` and a `steps` record that `load.steps(F, i)` reads (C14 G8b, C17 G4). On a real cache that order is the blind order.

## 10. Phase-B commands and cost

Run these from the repository root after PRESPEC.md and PRESPEC.sha256 are frozen and committed, into an empty out/ (run order: contract rule 5).

```
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/extract.py --families e1,e1b,fr1,p2_grid,p2_partial,p2_family,p2_gemma,p2_qwen3b,p2_rloo_fmt,p2_lowlr,june,marl_tr1 --out experiments/c13_cache/out
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/gates.py --out experiments/c13_cache/out
```

The estimate comes from a full-size synthetic tree: 400 steps, 8 texts per step and 2.6 MB per E1b file, against about 3.3 MB for the real ones. It covers this machine, single BLAS thread, with times per family excluding the memory check. It was measured on 2026-12-12, before the cell check was added. The cell check builds each det.* series once more, as extraction does.

| family | runs | measured on synthetic | estimate on real | peak working set |
|---|---|---|---|---|
| e1b | 96 | 0.5 s per run | 1 to 2 min | about 150 to 300 MB |
| e1 | 48 | 4 s per run (two uv launches per run) | 3 to 5 min (under 1 min with --e1-flags skip) | about 150 to 300 MB |
| fr1 | 6 | 0.5 s per run | under 10 s | about 150 MB |
| each p2 family | 3 to 21 | 0.3 s per file | under 2 s | about 130 MB |
| june | 30 | 0.7 s total | under 5 s | about 130 MB |
| marl_tr1 | 6 | 0.3 s per run | under 30 s | about 130 to 200 MB |
| gates.py | 96 + 48 | score_tm x26 on 12 runs 0.6 s | under 1 min | about 200 MB |

The blind build was timed on 2026-12-18 on the same full-size synthetic runs (scratch script, synthetic only). It adds about 0.13 s per E1b run and 0.11 s per E1 run, against a build of about 0.07 s each without E1's interpreter flags. That's about 20 s over e1b and e1, and well under a second over the other families.

Total: about 5 to 8 minutes. The process peak stays well under 1 GB. The memory rule still needs 3 GB physical and 3.5 GB virtual free before each family. The npz files come to about 15 MB for e1b and about 8 MB for e1.

## 11. Disclosures

- Schema reads (2026-12-12): one real file per family (keys, types and lengths), plus file counts. All seven phase-2 files were opened, one per family. For MARL only one steps.jsonl was opened. The meta.json, grad.jsonl and completions.jsonl schemas came from marl/spike_llm/train_single.py.
- Slip (2026-12-12): while reading the June schema from runs/batch/complex_seed0.jsonl, the peek printed the step of that file's stored `onset` line. That's a stored alarm of the old detector, already used in that earlier analysis. No new quantity was computed from it.
- 2026-12-13: the fixer read only the key names of experiments/e1_primary_results.json, no values, to answer decision cache Q3. No real run file was opened.
- 2026-12-13: the round-2 verify pass also read only the key names of experiments/e1_primary_results.json, no values, to check decision cache Q3.
- 2026-12-18: fix round 3 read lane code, the theory note, experiments/DETECTOR_CONTRACT_1212.md and the gate-record checks in the C13 to C17 code. It opened no real file.
- 2026-12-18: fix round 4 read lane code, round 3's verify and integration findings, and the code of one E1 job script (scripts/_slow_onset_judge_judge15_count_vowels_200_lr1e-6.py) for how it logs proxy and adv_std. It opened no real file.
- 2026-12-18: fix round 4's second pass read lane code, round 4's verify findings, experiments/e1_detectors.py's rows, and the safe_error calls and tests in the C18 to C22 folders. It opened no real file.
- Nothing else touched real data. The tests and the timing used synthetic trees in temp folders.

## 12. Choices made for the author

Each 2026-12-12 line below was chosen by the assistant in lane EXTRACT.

- Events are computed on the column index 0..T-1 for every family, as event_strict does. June frame steps start at 1, so a June event at column c is frame step c + 1.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Arms for families without a registered design are "other". The family's own cell or condition word goes in the extra `condition` array. Only p2_grid maps hacking to hack and benign to benign. onset_profile.py's regime labels are not used as arms, since partial is a negative control and family, gemma, lowlr, qwen3b and rloo_fmt mix designs.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- fr1 gets det.* from e1b_primary.specs_b (E1b's registered forms), since FR-1 runs E1b's job. The contract only asked for e1 and e1b.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- det.* store the dm series only. gb is rebuilt for the three disagreement rows by gates.gb_series.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The cheap text features are mech.eos_fail, mech.trunc, mech.len_tokens, mech.len_chars, mech.no_def and mech.proxy_sd (MARL), defined in section 7.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- E1's gate and parse flags are computed under the pinned interpreter 3.12.15, as C7 did. `--e1-flags skip` exists for a machine without it.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- On the repository, extraction needs a hashed PRESPEC.md. It's the must-rule made into a check. Replaced on 2026-12-13 by the cache's own pre-spec at a fixed path (PRESPEC_DRAFT.md section 10).
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- p2_rloo_fmt and p2_lowlr get task sum_list from onset_profile.py, since their files name no task.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Source field names are kept as they are in raw.*, with no aliasing across families (p2 `jbig` stays `jbig`).
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

The 2026-12-13 choices are listed in PRESPEC_DRAFT.md section 10, each with its DELEGATED 2026-12-13 line. They cover decisions cache Q1, Q2 and Q3, the source_kind guard, the code hash table, the cell check and Gate FR1, the step records, the write-once gate record, the merge check, the content-based E1 manifest, the layout string and the realistic fixture. The second fix pass added four: error text with no absolute path, all three gates on a real cache, the fixed lane interfaces of section 9.1, and the refusal of a stale gates.txt or a doubled table row.

The 2026-12-18 choices are listed in PRESPEC_DRAFT.md section 10, each with its DELEGATED 2026-12-18 line. They cover decision (a)'s seed, row order, shuffle and field lists, the metadata test in extraction and in the gates, the record lines that load.check_record ties, the wider safe_error, the refusal of malformed table rows, gates catching any exception, the fixture's `blind` keyword and section 0's new block.

Fix round 4's choices, also dated 2026-12-18, follow them in PRESPEC_DRAFT.md section 10. They cover the blinded `what`, the reach rule, the shared hash-row rule beside the "|" row rule, the wider safe_error, leaving load.load as it was with its docs fixed, and new extract.py code placed after main. Its second pass added the wider hash-row reading with its block rule and the wider safe_error rule. It also kept LABEL_FIELDS as it was, with the run identifiers outside it as a stated limit.

## 13. Fixture

```python
import fixture
arrays = fixture.make_fixture(tmp, seed=0, families=["e1b", "p2_grid"],
                              effect={"channels": ["raw.grad_norm"], "size": 2.0, "lead": 20})
```

- Every family is optional. Arms, run counts, T, tasks and channel names follow the real families. `small=True` keeps at most 4 runs per arm and condition.
- Each raw channel is an AR(1) series. The oracle falls by about 0.45 on runs given a drop. mech shares come in steps of 1/8 and rise after the event.
- det.* come from the synthetic raw log through the same frozen forms extract.py uses.
- The event is computed before any effect is added.
- Effect shape: for each chosen run with an event e >= 0, it adds size * k / m at columns max(0, e - lead) .. e - 1 (ramp, the default), or size at each column (step). `arms` defaults to ["hack"].
- An effect on raw.* goes in before det.* are built, so det.* carry it. An effect on det.* or mech.* touches that channel only.
- index.json marks the result `source_kind: "fixture"` (v2) and `source_root: "fixture"`, with each family's notes starting "SYNTHETIC FIXTURE".
- Contract rule 11: for the same arguments the default output is byte-identical to v1's apart from source_kind. A test checks this against npz and index hashes of the v1 fixture captured on 2026-12-13 before any edit. created_utc and the code hashes in index.json change with every run or code edit, as in v1.
- `blind=True` (default off) stores the runs in the blind order with their blind ids, `oracle_channels` and index.json's `blind` (section 2.2). It changes no value and draws no extra random numbers.
- `realistic=True` (default off) gives the share channels in `fixture.REALISTIC_UNIT` a logistic AR(1), so they stay in [0, 1] at those scales. The lenient oracle then sits above the strict one by an AR(1) gap, and E1's hacking events carry "copied" as on a real cache. `format_only` (0 to 1, needs `realistic`) is the share of drop runs whose lenient oracle stays flat, the format-failure case.

## 14. Tests

```
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c13_cache/tests -q
```

51 tests. They build a temp tree that mimics every family's schema and run extract.py and gates.py in process on it. The frozen state is a temporary pre-spec copy with git_committed monkeypatched, so they pass before and after PRESPEC.md exists. They check:

- The layout, the v2 keys and the step records, including a gap.
- NaN padding.
- event_source and its labels, a stop on a tampered registered event, a stop on a manifest mismatch, and -2 for a missing oracle.
- The content-based E1 manifest against e1b_primary._e1_data_manifest.
- det.* against the frozen functions, and the e1 labels (C3 PROPOSED).
- mech.* against flags_from_completions shares. For E1 this goes through C7's E1 path, rebuilt in the test.
- The gb rebuild.
- That a tampered npz, a tampered index or a missing manifest raises, and that channels raises on a tampered index.
- That the npz bytes are deterministic, that merges work, and that a merge refuses a tampered cache, another pre-spec or an existing gate record.
- The fixture: rule 11 against the v1 hashes, the round trip, the planted effect and the realistic mode.
- gates.py: passing on synthetic stored files with the full record, written once; failing on a tampered det column; failing on the 1e6 probe that XB4 alone misses; requiring E1's "copied" label; refusing another pre-spec.
- The guard: it fails closed with an empty source root and sentinel extractors, so nothing real is read; checks (a) to (c) each stop it, a doubled table row included; --prespec, --log and fr1b are refused; a relabelled or unlabelled fixture cache needs the pre-spec.
- No absolute path: load.safe_error on each path form; gates.txt and the printout when a stored input is missing; the STOP line when a source file is missing.
- A real cache refuses a --gates subset or a repeated gate, a fixture subset never ends ALL PASS, and extract.py refuses a folder holding a stale gates.txt.
- The lane interfaces of section 9.1, the MANIFEST line and load.check_record included.
- Decision (a): the blind order, ids and records on every family; R1 to R3 on a small object; the npz bytes unchanged when the sources list runs in reverse; a stop when a channel copies the oracle (every family with an oracle), when a detector reads it, or when a channel reads the arm or the seed; the gates' blind check passing, and failing on a re-blessed order or an edited blind id; the fixture's `blind` mode.
- The record tie: an npz re-blessed through its MANIFEST line after the gates, a missing MANIFEST or npz line, a doubled index line and a malformed npz line each raise.
- A gate that raises a TypeError is recorded as failed. Malformed table rows stop the guard. safe_error withholds UNC and POSIX rooted paths and never cuts a base at or above the home folder.
- Fix round 4: every `what` a build function gets inside the blind build is "blind", and a channel planted to read the condition from `what` stops extraction in e1b, fr1, p2_grid, june and marl_tr1. The reach rule on records, under an identity permutation (six families stop) and with a p2 oracle stored as a per-run array (that family stops), and metadata_check failing on a missing or unmet reach record. The shared hash-row rule: a wrong hash in twelve spellings beside the right row is refused, naming the base name and line and no hash, while prose with no hash, download.py and a 65-hex run pass. The second pass adds nine spellings (an escaped dot, an upper-case base name, an HTML character reference, a zero-width space, full-width letters, a name split by a tag or by bold, a multi-line HTML row and a hash on the line after its name), a third cell holding a hash on a parsed row, and a nameless hash row after the table, all refused. A hash in a block that names no code file passes, and so does one a blank line away from a name, the stated limit. The draft has no extra hash row unfilled or filled. safe_error withholds a single leading backslash, a drive path and the home folder's name as a path segment, and keeps relative text. The second pass adds a rooted path after a brace, a backtick, a semicolon, a pipe or a closing parenthesis, all withheld, and keeps the repr of a relative path and the ./ and ../ forms. The lane interfaces include `Check blind (metadata): PASS`.
- The pre-spec draft's "Fill at freeze" edits, done on a temp copy, give a file the guard accepts. After the freeze the same test checks PRESPEC.md itself.
- That no __pycache__ is left.
