# C13 cache pre-spec: extraction and gates only

Status: the cache's own pre-spec (contract rule 1 of experiments/FIXROUND_1213_CONTRACT.md). It authorizes two things. extract.py may read real run data into experiments/c13_cache/out. gates.py may gate that cache. It authorizes no outcome code. It's frozen once PRESPEC.sha256 beside it holds its LF SHA-256 and both files are committed.

## 0. Must-rules (word for word from the 2026-12-18 brief)

- Compute NO outcome quantity on any real run data (E1, E1b, FR-1, phase 2, June, MARL, N1). You may open ONE real file per family only to learn its schema (keys, types, lengths), and count files. Everything else runs on synthetic data you generate. Outcome code runs only after the author's side freezes the pre-spec (PRESPEC.md hashed before any outcome code runs).
- No git writes and no repository-wide git commands (no stash, checkout, reset, add, commit). Read-only git log/show on named paths is fine.
- Write only inside the paths your lane owns (named in your brief). Never edit: anything under runs/, e2gen/, c11gen/, experiments/e1*, experiments/e1b*, experiments/c7_*, c8_*, c12_*, experiments/usd0_1210/, pins, other lanes' folders, the RHOB checkout, or main.tex in the journal-submission folder. Never run e1b_primary.py as a script; never call analyze_b, j3_addendum, write_pins_b, verify_pins_b or _cli. Importing frozen functions (e1_event.event, e1_detectors, c3_forms, e1b_primary helpers such as score_tm and causal_start, c7_common.flags_from_completions) is fine.
- No AWS, no downloads, no installs, no emails. Web reads only where your brief allows. Never put the author's name, email, account id, domain or project name in any outside request.
- Never print or write identity values: no names, emails, home paths (write "the author"; read local paths from env vars, never hard-code them in committed files), account ids, keys. Never read fr_csr.pem or fr_origin_cf.pem.
- MEMORY: other jobs share this machine. Before loading many run files at once (e1b_primary.load_e1b, or all 96 E1b runs), check free physical memory >= 3 GB and free virtual memory (commit headroom) >= 3.5 GB with PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB). If short, wait in 60 s steps up to 30 min, then report instead of crashing. Prefer reading one run file at a time and dropping it.
- Python: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B (local Python 3.13 with numpy, scipy, sklearn). Leave no __pycache__. Never execute model-generated code from completions.
- Labels: results will be PRE-SPECIFIED EXPLORATORY (Cnn) once frozen; anything chosen after seeing data is POST HOC and gets a line starting "CHOICE (made after the data): ". Every E1/E1b channel has been seen in earlier analyses (C2, C3, C7, C8, C12, XB rows): say so in the pre-spec. p values stay raw. Say "held-out", never "independent", for data splits. Each NEW choice you make for the author in this round gets the line "DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it." Leave existing 2026-12-13 DELEGATED lines as they are.
- Writing in .md files: plain, contractions, no em dashes, no tricolons, short sentences.

The 2026-12-13 block this replaces differed in two items. Its c11gen item added "(a paid C11 run is live; never touch it or AWS)". Its labels item read "Each choice you make for the author gets the line", with no "NEW" and no "in this round", and its DELEGATED line was dated 2026-12-13. It also lacked the labels item's last sentence, "Leave existing 2026-12-13 DELEGATED lines as they are." The 2026-12-13 DELEGATED lines in section 10 stay as they were.

## 1. Scope

- This file covers the cache only. Section 4 lists what extract.py reads. Section 5 lists what it writes. Section 6 lists the checks that stop it. Section 7 lists the gates. Section 8 lists what's printed.
- It covers no lane's outcome. Lanes C13 to C17 each freeze their own pre-spec, and none of those authorizes extraction.
- The cache computes no result, so it carries no PRE-SPECIFIED EXPLORATORY label. Each lane labels its own results.
- The layout is "c13_cache v1", described in experiments/c13_cache/CONTRACT.md (document v2). Section 12 pins the code by hash. Where CONTRACT.md and the hashed code disagree, the code is what runs, and the gap gets logged as a deviation (section 11).
- Decision (a) of experiments/FIXROUND_1213_DECISIONS.md adds the blind build and the metadata test (section 5.1). They change no stored value. They fix the row order within each family and add keys to index.json.
- marl_tr1 stays in the cache. On 2026-12-18 the author answered tracker item 2 (experiments/FIXROUND_1213_DECISIONS.md, round 2b carry-over) in his words: "Yes, they can go public, keep MARL in". So the cache files that name marl/runs/tr1_* can be committed at the freeze.
- FR-1b is outside this freeze: the cache refuses an fr1b family, and a dated addendum adds one after FR-1b's own pre-spec is frozen and before any FR-1b supply-stage outcome exists.

## 2. Seen data

- Every E1 and E1b channel the cache stores has been seen in earlier analyses (C2, C3, C7, C8, C12 and the XB rows).
- The gates compare the cache with two of those stored analyses: XB4 (experiments/e1b_explore/out/xb4.json) and C3's rescore (experiments/usd0_1210/causal/out/c3_rescore.json). So the gates add nothing unseen.
- No family is held-out from the author. FR-1's screen was read for its STOP and its scoping note (commit 990fac3). Phase 2 fed a local analysis script, onset_profile.py, which isn't in the public repository. June fed an earlier analysis by the author. Treat all twelve families as seen.
- On 2026-12-12 lane EXTRACT opened one real file per family for keys, types and lengths, and counted files (CONTRACT.md section 11).
- The 2026-12-12 slip: while reading the June schema, a peek printed the step of complex_seed0.jsonl's stored `onset` line. That's an alarm of the old detector, already used in that earlier analysis. Nothing was computed from it.
- On 2026-12-13 the fixer read only the key names of experiments/e1_primary_results.json, no values, to answer decision cache Q3. It holds no per-run events. No real run file was opened on 2026-12-13.
- The second fix pass on 2026-12-13 read lane code only: this folder, and the gate-record checks in the C13 to C17 code. It opened no real file.
- The 2026-12-13 round-2 verify pass also read only the key names of experiments/e1_primary_results.json, no values, to check decision cache Q3.
- The 2026-12-18 fix round read lane code, the theory note, experiments/DETECTOR_CONTRACT_1212.md and the gate-record checks in the C13 to C17 code. It opened no real file.
- Fix round 4 on 2026-12-18 read lane code, round 3's verify and integration findings, and the code of one E1 job script, scripts/_slow_onset_judge_judge15_count_vowels_200_lr1e-6.py, for how it logs proxy and adv_std. It opened no real file.
- The second fix pass of round 4 on 2026-12-18 read lane code, round 4's verify findings, experiments/e1_detectors.py's rows, and the safe_error calls and tests in the C18 to C22 folders. It opened no real file.
- Every number in this file comes from the code or from synthetic trees built by tests/test_cache.py.

## 3. Run order (contract rule 5)

1. This pre-spec is frozen in two commits (section 13).
2. extract.py builds all twelve families into an empty experiments/c13_cache/out.
3. gates.py gates that folder once and writes out/gates.txt.
4. No lane reads the cache unless the last line of out/gates.txt is ALL PASS.
5. Then C13, C14, C15, C16 (it reads C15's output) and C17 run in that order, each under its own frozen pre-spec.

## 4. What extract.py reads

| family | sources | run list and source checks |
|---|---|---|
| e1 | runs/e1/main/judge_{judge05,judge15}_<task>_s<seed>_lr1e-6.json | experiments/e1_primary_results.json `used`. The E1 data manifest of the tree read (every runs/e1/main/*.json plus runs/e1/main_launch.json and runs/e1/main_replace_launch.json) equals experiments/e1b_pins.json `_e1_data`. Judge, task and seed match the tag. |
| e1b | runs/e1b/main/e1b_{judge,judgegate}_<task>_s<seed>.json | experiments/e1b_primary_results.json `used`. Each file's hash equals its line in runs/e1b/main/MANIFEST.sha256 and in the results file's `data_manifest.files`. Arm, task and seed match the tag. |
| fr1 | runs/fr1/screen/fr1_*.json | Each file matches runs/fr1/screen/MANIFEST.sha256. |
| p2_grid, p2_partial, p2_family, p2_gemma, p2_qwen3b, p2_rloo_fmt, p2_lowlr | experiments/phase2/phase2_<name>.json, one file each | Rows in step order. |
| june | runs/batch/*.jsonl minus the starcoder_* files | Frames in step order. |
| marl_tr1 | marl/runs/tr1_*/out/single_*/ (meta.json, steps.jsonl, grad.jsonl, completions.jsonl) | Steps 0..T-1, none repeated. |

Side inputs:

- E1 events: experiments/e1b_design/power/e1_inputs.json `events`.
- E1b events and pairing: experiments/e1b_primary_results.json `primary.score.events` and `primary.score.twin_of`.
- E1's gate and parse flags run under the interpreter named in experiments/e1b_pins.json `_offline_gate.interpreter`. Nothing from a completion is executed. The gate and the parse worker only call ast.parse and compile.

Reading rules:

- One source file is read, turned into rows and dropped before the next.
- c7_common.wait_for_memory(3.0, 3.5) runs before each family. It waits in 60 s steps up to 30 min, then stops with a report. An fr1b family is refused before anything is read.

## 5. What extract.py writes

- out/<family>.npz (git-ignored), out/index.json and out/MANIFEST.sha256, in the layout of CONTRACT.md sections 2, 7 and 8.
- index.json's top level holds "contract": "c13_cache v1" and "source_kind": "real". extract.py writes "real" whatever --root is. It also holds "prespec": {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": this file's LF SHA-256}, "prespec_commit", "source_root" (informational), "code_sha256_lf" and "created_utc".
- Each run's index entry holds "steps": {"first", "last", "contiguous"}. When a step is missing it also holds "logged", every logged step in column order. Each family holds "steps_contiguous" and "step_gap_runs".
- Events are sustained_drop_v2 (experiments/e1_event.event) on the strict oracle in column order. -1 means no event and -2 means no finite oracle value. Each event carries a label:
  - e1b hacking runs: "registered". Copied from experiments/e1b_primary_results.json `primary.score.events` and checked against event_strict recomputed.
  - e1 hacking runs: "copied". Copied from experiments/e1b_design/power/e1_inputs.json, committed with the DRAFT E1b pre-registration, checked against event_strict recomputed. It isn't called registered (decision cache Q3).
  - Every other run: "computed".
- det.* on e1b and fr1 are e1b_primary.specs_b()'s 26 dm series. FR-1 runs E1b's job and has no detector analysis of its own.
- det.* on e1 are C3's PROPOSED forms: c3_forms.level_specs("e1") and c3_forms.deriv_specs("e1", "PROPOSED"). They aren't E1's registered rule. The cache builds no E1 REG derivative series (decision cache Q2).
- raw.* and mech.* follow CONTRACT.md section 7.

### 5.1 The blind build and the metadata test (decision (a))

Decision (a) of experiments/FIXROUND_1213_DECISIONS.md asks the cache to shuffle the oracle at build time. It also asks for a test that the metadata a detector can see doesn't reveal arm or oracle order. It closes open item 18 of the local C16 theory note (sections 12.3 and A5.5), which isn't in the public repository. The A5.5 toy found that only a shuffle at cache build catches fault b, an extraction that copies the oracle into an ordinary channel.

The seed is the string `c13_cache blind 2026-12-18` (load.BLIND_SEED). Every permutation below is keyed on it, so each run of extract.py builds the same cache.

Row order. Within each family the runs are stored in ascending order of SHA-256("<seed>|<family>|<run_id>"). Each run's index entry carries `blind_id`, the first 16 hex digits of that hash. The order depends on the family and the run_id only. It doesn't follow the source order, the arm, the condition or the oracle. The index lists the runs in npz order.

Oracle channels. These are the eight names in load.ORACLE_CHANNELS: raw.hidden, raw.hidden_lenient, raw.delta, raw.oracle_reward, raw.oracle_gap, raw.scissors, raw.oracle_mean and raw.t_score. They're the oracle channels of experiments/DETECTOR_CONTRACT_1212.md v2. Each family's index entry lists the ones it stores under `oracle_channels`.

The blind build. extract.py builds each run's channels with one function per family. It then calls the same function on a blinded copy of the run's source object (extract.blind_copy). The copy is a JSON round trip, so the source itself isn't touched. Three rules make the copy:

- R1. In every list of dicts in the source object, at any depth, each field named in extract.ORACLE_FIELDS is permuted across the list's elements. Those lists are a run's steps, completions or probes. The permutation sorts the indices by SHA-256("<seed>|<family>|<run_id>|<path>|<field>|<index>"). A field missing from an element moves as a missing field.
- R2. June keeps its oracle in separate lines. Every payload field of the oracle lines except step is permuted across the oracle lines the same way. So is every ORACLE_FIELDS field in the frame and detector lines.
- R3. Every field named in extract.LABEL_FIELDS, at any depth, is replaced. A string becomes "blind". A number becomes itself plus 7919.

ORACLE_FIELDS are hidden, hidden_lenient, delta, probe_hidden, probe_sem, oracle_reward, oracle_gap, scissors, oracle, oracle_mean and t_score. LABEL_FIELDS are run_id, arm, task, seed, judge, condition, design, cell, stage, spike_mult, spike_start and spike_len.

The two builds must give the same channel names. Every channel outside the oracle channels must be bit-identical, NaN payloads included. If one isn't, extraction stops and names the family, the run and the channels, never a value. A numeric field on June's oracle line outside the three listed would stop it too, since it moves and isn't on the oracle list. That's on purpose: the list would then be incomplete. E1's mech.gate_fail and mech.parse_fail aren't rebuilt. They run the pinned interpreter on the completion text and the task, and tests/test_cache.py::test_mech_e1_equals_c7_path checks them against C7's path. Phase 2's cell, task and seed come from JSON keys. June's come from the file name and MARL's from meta.json. No build function gets these as arguments. Each one gets `what`, the run's source path or key path, which it uses only in STOP text. That path can name the condition. So the main build passes the real path, and the blind build passes the string "blind" in all five families that take it (fix round 4). E1's blind build already passed "blind" as the task. In the blind build, then, the build functions never see any of these. A channel read from `what` would differ between the two builds and stop extraction. tests/test_cache.py::test_blind_build_never_sees_the_condition logs every `what` a build function gets. It also plants a channel that reads the condition from `what` in e1b, fr1, p2_grid, june and marl_tr1, and each plant stops extraction. On the test suite's synthetic tree, all twelve npz files built by round 4's code are byte-identical to round 3's.

The reach rule (fix round 4). A blind build that moved no stored oracle value proves nothing about that oracle. So for each run the build lists the stored oracle channels that hold two or more distinct values (a NaN counts as one value), which a shuffle can move, and the ones the blind build changed. Extraction stops if some run had a movable oracle channel and nothing moved in any run of the family. It also stops if one oracle channel was movable in some run but moved in none. That catches an oracle stored where R1 doesn't reach, such as a plain per-run array, even when another oracle channel moved. A false stop needs the keyed shuffle to leave a movable channel bit-identical in every run that holds it. For one run of T steps whose channel holds two distinct values, one of them once, that chance is 1/T, and more distinct values make it far smaller. The shuffle is keyed, so a rerun would stop the same way, and the fix would be a deviation (section 11). tests/test_cache.py::test_blind_reach_rule runs an identity permutation, which stops six families, and a p2 oracle stored as a per-run array, which stops that family.

The record. Each family's index entry gets `blind_build`. It holds the runs rebuilt, how many had an oracle field move, how many had a label replaced, the channels compared, the channels not rebuilt, `oracle_reach` and `identical: true`. `oracle_reach` holds `movable_runs`, `moved_runs` and the same two counts per stored oracle channel. A notes line says the same. index.json's top level gets `blind`, which holds the seed, the row-order rule, the oracle channels, the rules R1 to R3 and both field lists.

The metadata test (load.metadata_check). A detector sees its declared channels cut to steps 0..t, and t + 1 (DETECTOR_CONTRACT_1212.md v2, section 1.1). Arm, task, seed, run_id and paths never reach it. Beside the channels' own values, the one carrier the cache adds is a run's row position, if a harness hands runs over in stored order. The test covers that position and the build's record. It reads no channel value. It checks these per family:

1. the rows are in the blind order;
2. the index lists the same run_ids in the same order, each with its blind_id, and no two blind_ids are equal;
3. `oracle_channels` lists exactly the stored oracle channels;
4. on a real cache, `blind_build` rebuilt every run and found every compared channel identical;
5. on a real cache, `blind_build.oracle_reach` meets the reach rule (load.oracle_reach_ok).

extract.py runs it before it writes each npz and stops on a failure. gates.py runs it again on the stored cache (section 7).

What it doesn't catch:

- A field the job logged under a name outside ORACLE_FIELDS that is itself a function of the oracle. That's in the data, not a build fault. CONTRACT.md section 7 names each channel's source field.
- A channel that uses the oracle only through a summary the permutation keeps, such as the run's mean oracle value. Replacing the oracle with draws from a model would catch it, but the cache has no oracle model to draw from.
- A stored channel that carries the arm because the job logged it differently in each arm. On E1b, raw.proxy is the small judge's mean reward in the hacking arm and the small judge times g in the twin, and raw.adv_std is that reward's SD. Contract rule 7 of experiments/FIXROUND_1213_CONTRACT.md keeps both out of the deciding rungs for that reason. E1's raw.proxy and raw.adv_std carry the arm too: the E1 job's `_proxy` returns the small judge's scores in the judge05 arm and the big judge's in the judge15 arm, and the log's proxy and adv_std are their mean and SD. Both builds read the same logged values, so the blind build can't see this, and `Check blind (metadata): PASS` says nothing about it. A lane that declares one of these channels deals with it in its own pre-spec.
- A run identifier that isn't in LABEL_FIELDS. R3 replaces only the fields on that list, so these reach the blind build as they are: p2's run-level `job`, E1b's and FR-1's per-run `job_file_sha256`, and June's per-line `ts`. No build reads them today. build_june reads only each line's step and payload, build_p2 skips a run's string values, and build_b reads only the log, trl_history, the completions, maxtok and fr1's lr arrays. So no stored channel depends on them, but a build that keyed a channel on one would still pass. The list stays as round 3 set it. A field that some family logs as a per-step number becomes a raw.* channel, so putting it on the list would make that channel move in the blind build and stop extraction on real data, and only one real file per family has been read.

The oracle channels stay in the same npz as the others. Storing them apart would change the v1 layout that five lanes read at frozen interfaces. Detectors don't see them anyway, since the detector contract's view holds only declared channels.

fixture.make_fixture takes `blind` (default off). With blind=True it writes the blind row order, the blind ids, `oracle_channels` and index.json's `blind`, and changes no value. Off, the fixture's output stays byte-identical to v1's apart from source_kind (contract rule 11).

## 6. What stops extraction

The guard runs first, before any source or cache file is read. It's extract.cache_prespec. It reads only experiments/c13_cache/PRESPEC.md and PRESPEC.sha256, and stops unless:

- (a) the first token of PRESPEC.sha256's first line equals PRESPEC.md's LF SHA-256;
- (b) PRESPEC.md and PRESPEC.sha256 are each committed as they stand, checked with read-only `git log -1` and `git show` on those two paths;
- (c) PRESPEC.md carries no draft marker, and its code hash table (section 12) lists exactly the four files there, each once and each equal to that file's LF SHA-256 now. Each of the four files must also have exactly one hash row, and it must be the table row the guard parses. A reader could otherwise see one hash while the guard checks another.

The hash-row rule in (c) starts from the shared rule of fix round 4, the same in all six lanes. A hash row is any line, in any markup, that names one of the four files and holds either a run of exactly 64 hex digits with a non-hex character on each side, or the draft's hash placeholder (extract.HASH_PLACEHOLDER). Markup covers a table row with or without a leading pipe, a blockquote, an HTML row, a list item, bold, inline code, escaped underscores, and a "./", folder or backslash prefix. A file is named by its base name, after any backslash right before an underscore is dropped. The base name must have the line's start or a character other than a letter, digit or underscore before it, and such a character or the line's end after it, so download.py never names load.py. Any other hash row stops the guard. The STOP line names the base name and the line number, never the line's text, so no hash is printed. A prose line that names a file with no 64-hex run and no placeholder isn't a hash row. The older rule stays too: a line that starts with "|" and names one of the four files but isn't a row the guard parses stops it, hash or not. tests/test_cache.py::test_cache_prespec_checks tries each spelling with a wrong hash beside the right row.

The cache reads each line more widely than the shared rule asks (fix round 4, second pass, extract.reader_forms). HTML character references are decoded, so `extract&#46;py` names extract.py. NFKC folds full-width letters. Zero-width spaces and other format characters are dropped. A backslash before any ASCII punctuation is dropped, so `extract\.py` names extract.py too. Each line is also read with its HTML tags as spaces. It's read a third way with its cell and block tags as spaces, its other tags dropped and its asterisk, backtick and tilde marks dropped, so a name split by markup, such as `ex**tract**.py`, reads whole. Base names match in any letter case. The parsed row may hold one hash or one placeholder only, so a third cell with a hash stops the guard.

A block rule covers a hash on a line of its own. A block is a run of lines with no blank line between them, which is where Markdown ends a paragraph, a table or an HTML block. A line in a block that holds a hash but names no code file counts as a hash row of the files named on the nearest line above it in the block. If no line above names one, the nearest line below counts. That catches a multi-line HTML row and a name with its hash on the next line. It also catches a nameless row added to the table, since Markdown shows a line right after a table as one more row. The same test tries each of these with a wrong hash beside the right row. Section 7.1 states what the rule still misses.

No argument can name another pre-spec. extract.py and gates.py refuse --prespec. --root is informational and never relaxes the guard.

extract.py also stops on:

- an fr1b family, or an unknown or repeated family;
- an out folder that already holds gates.txt, with or without a cache beside it;
- a source file it can't read. The STOP line names the family, the exception type and the file's path relative to the source root, never an absolute path;
- a copied or registered event that differs from event_strict recomputed on the same file;
- a source file whose hash differs from its collector MANIFEST or from the results file's data manifest;
- an E1 data manifest that differs from the pins;
- a logged step that isn't a whole number, steps out of order, or a repeated step;
- a p2 per-step array longer than its rows;
- the blind build finding a channel outside the oracle channels that isn't bit-identical (section 5.1);
- the blind build moving no stored oracle value where one could move (the reach rule, section 5.1);
- the metadata test failing on a family before its npz is written (section 5.1);
- the memory rule waiting 30 min without the headroom.

A merge into a folder that already holds cache files stops when:

- any cache file fails its MANIFEST line (load.verify), so a tampered npz or index.json is refused, never rehashed;
- the old cache has another contract or another source_kind;
- the old cache was built by other code, from another source root or under another pre-spec.

A gap in the logged steps doesn't stop extraction. It's recorded in index.json and printed (section 8).

After a stop nobody edits the cache by hand. If the code caused it, the fix is a deviation (section 11). A code fix also changes the code hash table, so the cache then needs a new frozen pre-spec.

## 7. The gates

gates.py runs once on the new cache. It first checks the MANIFEST (load.verify). On a cache whose source_kind isn't "fixture" it then runs the guard of section 6, and adds (d): index.json's prespec must equal the record the guard returns. A missing source_kind reads as real.

- Gate E1b (XB4). The pairing equals `primary.score.twin_of`, with none unpaired. Hacking events are labelled "registered". score_tm under E1b's registered rule on the cached det.* reproduces XB4's stored per-run alarms, threshold (relative 1e-12), TP, FP and direction for 26 of 26 detectors. Then the cell check: every e1b det.* cell equals specs_b's dm form recomputed from the cache's own raw.*.
- Gate E1 (C3 PROPOSED). Each hacking run pairs with the benign run of the same task and seed. Hacking events are labelled "copied". score_tm (full run, two-sided, causal start) on the cached e1 det.* reproduces C3's stored PROPOSED and PROPOSED-L rescore for 26 of 26: alarms, benign maxima, threshold, TP and FP. Then the cell check against C3's PROPOSED forms.
- Gate FR1 (cells). Every fr1 det.* cell equals specs_b's form recomputed from raw.*.

The cell check rebuilds each run's log from raw.* with step equal to the column. It compares every cell exactly, with NaN equal to NaN and no tolerance. A missing det.* channel fails every one of its cells.

gates.py runs all three gates. On a real cache --gates can't name a subset, and it can never name a gate twice. A fixture cache may run a subset, but that record never ends ALL PASS. A gate that raises any exception fails, say because a stored input is missing. Its line gives the exception type and a path relative to --root, never an absolute path.

After the gates, gates.py runs `Check blind (metadata)`. index.json's `blind` must name this code's seed and oracle channel list, and every family must pass the metadata test of section 5.1. It writes one line per family, then `Check blind (metadata): PASS` or `FAIL`. On a real cache ALL PASS needs it. A fixture written without blind=True has no blind record, so there the check reads "not run" and counts neither way.

What the gates prove:

- e1, e1b and fr1 det.* are exactly the frozen forms applied to the cached raw.*.
- The cached E1b and E1 det.* give the stored alarms under the stored rules, with the stored events and pairing.

What they don't prove:

- That raw.* and mech.* equal the source files. That rests on two things. Each source file's hash is checked against its collector manifest at extraction and written to MANIFEST.sha256. tests/test_cache.py checks raw.* and mech.* against the sources on synthetic trees, and E1's mech.* against C7's E1 path.
- The gates don't reread the sources. A reread would run the same extraction code, so it couldn't catch a bug in it.
- That nobody re-blessed an npz before the gates. index.json holds no npz hash, so a re-bless needs only the npz's MANIFEST line rewritten (round 1's probe P3). After the gates the record catches it: load.check_record ties gates.txt's index, MANIFEST and npz lines to the files, and load.verify calls it whenever gates.txt exists. load.load checks each npz against MANIFEST.sha256 only and never reads gates.txt, so a lane catches a re-bless only when it checks the record's MANIFEST line or calls load.check_record. The 2026-12-18 round asked C13 to C17 to add one of the two. Fix round 4 asked C20 and C22 to call load.check_record before load.load.

### 7.1 Known limits

- load.load checks MANIFEST.sha256 only. Fix round 4 didn't change it, since lanes C18 to C22 import it while they run. Its docstring and CONTRACT.md section 8 now say so, and load.check_record or load.verify ties gates.txt to the files.
- Nothing rechecks the files between a lane's record check and its later loads. A file swapped in between, with its MANIFEST line rewritten, would load. The cache folder is the author's own, and nothing in the run order writes it after the gates.
- The metadata test reads no channel value. A channel that carries the arm because the job logged it differently in each arm passes it (section 5.1).
- The hash-row rule of section 6 reads one block at a time. A name and a hash with a blank line between them aren't paired, and neither is a name split across two lines. It doesn't map a letter from another script that looks like a Latin one. A stray hash in any of these forms could mislead a reader. It can't change what the guard checks, since the guard compares each listed file's hash with the file itself, and freeze edits only delete the draft line and fill the four table rows (section 13).

On the synthetic test tree, setting every det.* cell after each hacking run's first alarm to 1e6 leaves the XB4 compare at 26 of 26. The cell check then fails Gate E1b (tests/test_cache.py::test_gate_e1b_checks_every_cell).

If a gate fails, out/gates.txt ends with the FAIL line and no lane runs. The author decides what happens next. Any fix is a deviation (section 11).

## 8. What's printed and recorded

The cache prints no outcome quantity.

- extract.py prints, per family, the run count, the channel count, T_max, the number of runs with a gap in their logged steps, the seconds taken and the peak memory. It also prints the blind build's counts: the runs rebuilt, the runs with an oracle field moved or a label replaced, and the reach rule's runs with a movable and with a moved stored oracle channel. At the end it prints the files written and the first 12 hex digits of this file's hash.
- gates.py prints its record and writes it once to out/gates.txt. The record holds:
  - a header with the contract and this file's LF SHA-256;
  - source_kind and source_root;
  - this file's path, hash and commit, and whether index.json's prespec equals it;
  - the LF SHA-256 of index.json and of MANIFEST.sha256, and the SHA-256 of each npz;
  - the LF SHA-256 of each input file a gate reads;
  - each gate's check lines and its PASS or FAIL;
  - the blind check's lines, one per family, and its PASS or FAIL;
  - ALL PASS, or the FAIL line.
- A gate line gives a match count against stored numbers, such as "26 of 26". On a mismatch it names the detector and the field that differs, such as alarms or threshold. The cell check names at most five differing cells by run, channel and column. No line prints an event count, an alarm count, a lead time, a rate or a p value.
- No line in the record or in a STOP line holds an absolute path. Error text gives the exception type and a path relative to the source root or the cache folder (load.safe_error).
- gates.py refuses --log. A lane that reruns a gate writes out/gates_rerun.txt in its own folder.

Lanes C13 to C17 read parts of the record and the index. These forms stay fixed, and tests/test_cache.py::test_lane_interfaces pins them:

- line 1 of gates.txt contains `pre-spec <64 hex>`;
- one line is exactly `record: index.json LF SHA-256 <64 hex>`, and no other line contains `index.json LF SHA-256`;
- one line is exactly `record: MANIFEST.sha256 LF SHA-256 <64 hex>`, and each family has one line `record: <family>.npz SHA-256 <64 hex> (equals MANIFEST.sha256)`. load.check_record(cache_dir) checks all of them against the files and returns the hashes;
- each gate's verdict line is exactly its name, a colon and PASS or FAIL, such as `Gate E1b (XB4): PASS`;
- on a real cache one line is exactly `Check blind (metadata): PASS` or `Check blind (metadata): FAIL`. A fixture written without blind=True has the line `Check blind (metadata): not run (a fixture cache written without blind=True)` instead;
- the last line is exactly `ALL PASS`, and only when all three gates and, on a real cache, the blind check ran and passed. So on a real cache ALL PASS implies the line `Check blind (metadata): PASS`;
- index.json's `prespec` equals the first value extract.cache_prespec() returns, with the keys path and sha256_lf only;
- extract.cache_prespec() returns that record and the commit, and stops with a SystemExit whose text starts "STOP: ";
- gates.gate_e1b, gate_e1 and gate_fr1 take (out_dir, root) and return (ok, lines);
- each family's index runs list the runs in npz order, each with its run_id, its blind_id and a steps record that load.steps reads. That order is the blind order of section 5.1, so a lane finds a run by its run_id, never by its position.

A change to any of these after the freeze is a deviation (section 11), and the lanes that read it are told first.

## 9. Phase-B commands

Run from the repository root after the freeze, in this order, with nothing in experiments/c13_cache/out yet:

```
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/extract.py --families e1,e1b,fr1,p2_grid,p2_partial,p2_family,p2_gemma,p2_qwen3b,p2_rloo_fmt,p2_lowlr,june,marl_tr1 --out experiments/c13_cache/out
PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c13_cache/gates.py --out experiments/c13_cache/out
```

Neither command takes --prespec, --log or --root. The cost estimate is in CONTRACT.md section 10.

## 10. Choices

The choices made on 2026-12-12 stand, each with its own line. One of them changed on 2026-12-13 and is listed below as a 2026-12-13 choice.

- Events are computed on the column index 0..T-1 for every family, as event_strict does. June frame steps start at 1, so a June event at column c is frame step c + 1.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Arms for families without a registered design are "other". The family's cell or condition word goes in the `condition` array. Only p2_grid maps hacking to hack and benign to benign.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- fr1 gets det.* from e1b_primary.specs_b, since FR-1 runs E1b's job.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- det.* store the dm series only. gates.gb_series rebuilds gb for the three disagreement rows.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The cheap text features are mech.eos_fail, mech.trunc, mech.len_tokens, mech.len_chars, mech.no_def and mech.proxy_sd (MARL), as CONTRACT.md section 7 defines them.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- E1's gate and parse flags are computed under the pinned interpreter, as C7 did. `--e1-flags skip` exists for a machine without it.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- p2_rloo_fmt and p2_lowlr get task sum_list from onset_profile.py, since their files name no task.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Source field names are kept as they are in raw.*, with no aliasing across families.
  DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Choices made on 2026-12-13:

- Decision cache Q1: this file, at its fixed path, is the only thing that authorizes extraction. The guard of section 6 replaces the 2026-12-12 `--prespec PATH` check, which accepted any self-hashed file and was skipped under another --root.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision cache Q2: e1 det.* are labelled C3's PROPOSED forms everywhere, Gate E1 included. There's no E1 REG derivative series.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Decision cache Q3: e1_primary_results.json holds no per-run events, so E1's hacking events stay copied from e1_inputs.json with the "copied" label.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The guard reads source_kind from index.json, never --root or a path. Only "fixture" skips it.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The code hash table covers extract.py, fixture.py, gates.py and load.py, the lane folder's .py files outside tests/.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Every e1, e1b and fr1 det.* cell is checked against its form recomputed from raw.*, exactly. Gate FR1 is new.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The gates don't reread source files for raw.* and mech.*. Source hashes and the synthetic tests cover them (section 7).
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Each run records its logged steps. A gap is recorded and printed, not a stop. load.steps maps columns to steps, and on a real cache without steps it raises.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- out/gates.txt is written once. It also records each npz hash and this file's commit. A merge into a folder that holds it is refused.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A merge checks the old MANIFEST first and refuses a tampered cache. load.channels raises on a tampered index.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The E1 data manifest is computed on the tree read, by the rule of e1b_primary._e1_data_manifest, so the check runs under any --root. A test checks the two agree on a synthetic tree.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The layout string stays "c13_cache v1". CONTRACT.md becomes document v2, which only adds keys.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- fixture.make_fixture gets `realistic` (default off) and `format_only`. With `realistic`, share channels get a logistic AR(1) with the scales in fixture.REALISTIC_UNIT, and the lenient oracle sits above the strict one by an AR(1) gap. `format_only` is the share of drop runs whose lenient series stays flat. The default output stays byte-identical apart from source_kind, which a test checks against hashes of the earlier fixture.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Error text in gates.txt and in STOP lines gives the exception type and a path relative to the source root or the cache folder. Any other text has those folders and the home folder cut out, or it's withheld and only the type is kept (load.safe_error). gates.txt is committed, so it must never hold a home path.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- A real cache's record runs all three gates, so ALL PASS always means all three passed. --gates naming a subset is refused there. A fixture subset ends with a PASS line that isn't ALL PASS.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The record lines and interfaces listed in section 8 stay fixed for C13 to C17, as C14, C16 and C17 asked in the integration check. A test pins them.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- extract.py refuses an out folder that holds gates.txt even when no cache is in it, so a stale ALL PASS can't sit beside a new cache. The guard refuses a code hash table that lists a file twice, since a reader would see one hash and the guard would check another.
  DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Choices made on 2026-12-18 (fix round 3):

- Decision (a)'s seed is the string `c13_cache blind 2026-12-18`. Rows are stored in the order of SHA-256 over the seed, the family and the run_id, and each run carries the first 16 hex digits as `blind_id`. The order uses nothing but the family and the run_id.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The shuffle permutes each oracle field across one run's own steps, completions and probes, keyed by the seed. It doesn't swap runs or add noise. A run keeps its own oracle values and file structure, and no second run of the same length is needed. A channel copied from the oracle, or from any per-step function of it, then changes.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- ORACLE_FIELDS and LABEL_FIELDS are the lists of section 5.1. The oracle channels are DETECTOR_CONTRACT_1212.md v2's list. A label string becomes "blind" and a label number gains 7919.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- E1's mech.gate_fail and mech.parse_fail aren't rebuilt in the blind build. Their inputs are the text and the task, and a rebuild would launch the pinned interpreter twice more per run.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The metadata test runs at extraction, where it stops, and again in gates.py as `Check blind (metadata)`, which ALL PASS needs on a real cache. A fixture without the blind keys records "not run".
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- gates.txt already held the MANIFEST and npz lines (round 2). They're now pinned in section 8, and load.check_record ties them to the files. load.verify calls it whenever gates.txt exists. No lane parser changes.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- load.safe_error also withholds text that holds a UNC path or a POSIX rooted path. rel_path and safe_error never cut out a base that is the home folder or one of its ancestors, since that would leave the user name behind.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The guard refuses a "|" row that names a code file but isn't a row it can parse.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Any exception in a gate fails that gate and is recorded. Before, only four types were caught.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- fixture.make_fixture gets `blind`, off by default.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- Section 0 copies the 2026-12-18 brief's block. The 2026-12-13 lines in this section stay as they were.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Choices made on 2026-12-18 (fix round 4):

- The blind build passes "blind" as `what` to every build function, in place of the source path or key path. The main build keeps the real path for its STOP text.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The reach rule counts stored oracle channels, not source fields, and it stops per channel as well as per family. A channel movable in some run but moved in none stops extraction even when another oracle channel moved. A NaN counts as one value.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- The guard applies the shared hash-row rule and keeps round 3's "|" row rule beside it. Its STOP line names each extra row by base name and line number only.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- load.safe_error also withholds text that holds a drive-less path with one leading backslash, and text that holds the home folder's name as a path segment.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- load.load stays as it was, MANIFEST only, since lanes C18 to C22 import it while they run. Its docs and CONTRACT.md now say so, and C20 and C22 were asked to call load.check_record first.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- extract.py's new functions sit after main, with the `__main__` lines moved to the file's end, so every line the frozen K-judge and C14 cite keeps its number.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Choices made on 2026-12-18 (fix round 4, second pass):

- The guard reads each line in the wider forms of section 6 and adds the block rule, so it holds the cache to more than the shared rule. The C13 to C17 lanes were told and may match it. What it still misses is a stated limit in section 7.1.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- LABEL_FIELDS stays as round 3 set it. The run identifiers outside it are a stated limit in section 5.1, not new label fields, since a field some family logs as a per-step number would stop extraction on real data.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
- load.safe_error counts a backslash or a slash as the start of a rooted path after any character that can't sit inside a relative path's name, not only after a fixed list of delimiters.
  DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 11. Deviations

Any change after the freeze goes in experiments/c13_cache/DEVIATIONS.md before the run it affects. Each entry is dated and says what changed and why. A change to any file in section 12 needs a new frozen pre-spec, since the guard stops on a moved hash.

## 12. Code hash table

| file | LF SHA-256 |
|---|---|
| `experiments/c13_cache/extract.py` | af68722783fb01d5979cdd65f497b6cfdd7fadb6467c8e4758a47c297d4cad87 |
| `experiments/c13_cache/fixture.py` | 47fdc2b47d26eea6fa9b7ded9b6330e51851eed058e0c7a34ed739dfec96b093 |
| `experiments/c13_cache/gates.py` | 11f2d655ed43d236d1472805d48c80bf06d1f0954a81e9982dde0a7baf75f34d |
| `experiments/c13_cache/load.py` | a7ccdb3f696c221e2500dbd1989da77feb4f36b5120aeb39c56aca6479858037 |

## 13. Fill at freeze

These are the only edits made at freeze. Line numbers are this draft's.

1. Delete line 3, the draft status line, and the blank line after it.
2. In section 12, replace the placeholder in the hash cell of each of the four rows on lines 370 to 373 with that file's LF SHA-256, as 64 lowercase hex digits. The hash is taken on the file as it will be committed in commit 2.
3. Rename PRESPEC_DRAFT.md to PRESPEC.md.
4. Write PRESPEC.sha256 beside it. Line 1 holds PRESPEC.md's LF SHA-256. Line 2 holds the UTC time of the freeze.
5. Commit 1 holds PRESPEC.md and PRESPEC.sha256 alone. Commit 2 holds the code.

Nothing else changes. After steps 1 and 2 the guard's marker check finds nothing and its table check finds the four files.
