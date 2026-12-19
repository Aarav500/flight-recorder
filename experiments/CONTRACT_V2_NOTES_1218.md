# Contract v2 accepted: what C18, C19, C20 and C23 change (2026-12-18)

experiments/DETECTOR_CONTRACT_1212.md, version 2, was accepted on 2026-12-18. Its status line and its changelog's
acceptance entry say how. Each of the contract lane's 12 asks was answered with the lane's recommendation, and
each answer carries its own DELEGATED 2026-12-18 line in the contract. This note lists what each lane changes
because of an answer. The contract lane edits no other lane's folder, so the owning lanes make these changes.

The three built lanes, C18 to C20, were applying v2 while this note was written, and their code changed by the
minute. So this note says what each answer asks, not what a lane has done. It's a checklist to read a lane against
at its freeze. It gives no line numbers into those three folders, since they kept moving.

The reads behind this note were of code and text, apart from some text searches that also read run outputs. The
rules allow one real file per family, for its schema only, so these went past them. Each looked only for a hash or
for the contract's name. None printed a value or computed anything, and nothing was run on run data.

- On the first pass, a search for the contract's old hash and a count of matches of its name ran over every file
  under experiments/, run-output JSON included. They printed file names and counts only. The main session's
  decisions log, which isn't in the repository, records them as a slip.
- On the later pass, two searches, one for the contract's hash and one for this note's, also read .txt files
  inside out/ folders. They matched nothing. A search for the old hash over the session's scratch folder, which
  other jobs share and which may hold copies of run files, was stopped before it printed anything. These three are
  reported to the main session for the same log.

Later checks for this note and the contract searched .md and .py files only, outside every out/ folder.

Ask numbers follow the contract's changelog table. In short:

| Ask | Answer | Contract section |
|---|---|---|
| 1 | The narrowed ScheduleReset wrapper is accepted, with SCHEDULE-AWARE rows and S5's placebo | 1.3 |
| 2 | 1.5's rule and its six stored oracle channels are accepted | 1.5 |
| 3 | C23 scores no outside detector on real data before C19's oracle lists carry 1.5's channels | 6 |
| 4 | The label key is partner_token, set on both runs of a pair | 4.3 |
| 5 | C19 tests hook targets under one in-sample "negatives" fit with calib fixed. C18 prints C19's verdicts beside its cross-fit rows | 5.4 |
| 6 | C19_TARGETS takes the single dict shape only | 5.2 |
| 7 | FIXROUND rules 1 to 4, 8 and 9 apply to C18, C19 and C20 | 7 |
| 8 | On real data a hook runs only from a module whose hash matches its lane's frozen table, checked before import | 5.4 |
| 9 | 1.4's fields are oracle channels | 1.4 |
| 10 | Every schedule channel (raw.lr_*, upd_lr) is barred from detectors | 1.3 |
| 11 | C19 covers XB11 with a stored-series target | 5.1 |
| 12 | A wrapped detector's rows print only with S5's placebo hit share beside them, and are dropped where none can be built | 1.3 |

## Every lane that cites the contract

- Cite "experiments/DETECTOR_CONTRACT_1212.md, version 2" and the sections used (contract section 6).
- The contract's LF SHA-256 changed twice on 2026-12-18, at the acceptance and at the later cite fixes. A pre-spec
  may copy it as an ordinary draft edit, and should copy the final one before its freeze. No .md or .py file under
  experiments/ had copied an earlier one.
- Ask 7 brings in FIXROUND rule 9. Each new choice gets its own DELEGATED line, and data splits are "held-out",
  never "independent".
- Ask 7 brings in rule 4 for the pre-spec text as well as the code. PRESPEC_DRAFT.md carries a "Fill at freeze"
  section and a code hash table of every .py in the lane folder outside tests/.

## C18 (experiments/c18_sequential_baseline/)

- Ask 4. labels.json sets partner_token on both runs of a pair, the twin's row included. It's null only on an
  unpaired run. C18's earlier label code set it on hacking rows only.
- Ask 5. C18 prints C19's verdict for each C19_TARGETS entry beside its own cross-fit rows. It says the verdicts
  come from C19's one in-sample "negatives" fit with calib fixed, while its own rows fit on half the twins.
- Ask 6. C19_TARGETS holds contract 5.5's six entries, as plain dicts in 5.2's shape. A list of tuples or a
  function isn't a hook form.
- Ask 8. The module that defines C19_TARGETS has a row in C18's frozen code hash table. A row is
  `| <path> | <hash> |`, with the repository-relative path and the LF SHA-256, as in C14's table. C19 checks it
  before it imports the module on real data.
- Ask 7, rule 2. C18 takes the synthetic path only when load.source_kind of the cache is "fixture". Anything else
  is real, with every gate. A --synthetic flag may build a fixture, but it doesn't decide the path by itself.
- Ask 7, rule 3. C18's gate G2 reruns C13's Gate E1b, the 26-of-26 gate. The record of that rerun goes to
  out/gates_rerun.txt. C18's log of its own gates may stay where its pre-spec puts it.
- Ask 7, rule 4. C18 reads its pre-spec only at the fixed path experiments/c18_sequential_baseline/PRESPEC.md. It
  makes checks (a) to (d): the hash, the committed blob, the code hash table and index.json's prespec. Its
  pre-spec's G0 row says the same, not that any pre-spec whose first heading names C18 will do.
- Ask 7, rule 8. No fr1b family is read under this freeze. A later one enters by a dated addendum.
- Asks 2 and 9. No C18 detector declares an oracle channel, in section 1's sense as 1.4 and 1.5 extend it.
  load.ORACLE_CHANNELS holds the eight stored oracle names (experiments/c13_cache/load.py). 1.4's names are in no
  stored family yet, but they're barred all the same.
- Ask 10. No C18 detector declares a schedule channel.
- Asks 1 and 12. C18 wraps no detector. A "+reset" row would need S5's placebo beside it.

## C19 (experiments/c19_protocol_tests/)

- Ask 8. C19 finds a hook by parsing each file with the ast module, for a top-level assignment to C19_TARGETS
  (contract 5.1). A text match isn't enough, and that holds for the skip test too. On a real cache it checks these
  before any import, in this order:
  - the owning lane's PRESPEC.md, at experiments/<lane folder>/PRESPEC.md, passes FIXROUND rule 4's (a) and (b);
  - that lane's code hash table has a row for the module;
  - the module's LF SHA-256 equals the row.
- On any miss the entry is "not run: hook module not frozen", with the miss named (5.4). c14_run.py's _TABLE_ROW
  pattern names C14's folder, so C19's parser puts the owning lane's folder in its place.
- Ask 6. C19 accepts only 5.2's dict. Its 2026-12-13 loader also took a function of C19's module and unpacked
  (name, target) tuples. Both go. Each entry is checked for the five required keys, the two optional ones, no other
  key, and each value's type. Anything else is "hook failed", with the reason.
- Asks 2 and 9, in the same entry check. An entry's channels hold no oracle channel unless oracle_ceiling is True
  (5.3).
- Ask 10, in the same entry check. An entry's channels never hold a schedule channel (5.3). The schedule channels
  named today are raw.lr_scheduled, raw.lr_applied, raw.lr_logged, upd_lr and sched.segment.
- Ask 5. C19 builds calib once, from the design's true negatives in the unaltered data, sorted by content hash
  (5.3). It's held fixed through all five checks. The output says the battery is in-sample and doesn't test a lane's
  cross-fit.
- Ask 2. C19's oracle lists carry 1.5's six stored channels before C19 runs on a family that carries any of them.
  load.ORACLE_CHANNELS holds all eight stored names. The static list holds bare field names too, such as hidden.
  The six have bare names, but "delta" is a common word in lane code. C15's hand-off rows use it as a key (FIXROUND
  rule 6). So C19's pre-spec says how its static scan treats the bare name delta.
- Ask 9. Before C19 runs on a family that carries 1.4's fields, its lists carry them. No stored family does today,
  so this can wait for that family's dated addendum. The names:
  - hq_strict, hq_n, hq_sem, hq_gen_s and hq_oracle_s;
  - oracle_s and oracle_calls;
  - oracle_s_<label>, one per oracle;
  - reward_fn_s and step_wall_s, in a job whose reward function calls the oracle.
- Ask 11. C19 adds the stored-series target for XB11 (5.1). It runs checks 3 and 5 with check 4's window-end part,
  and check 1's proxy scan. The output says check 5 tested the threshold only, not the fit. The "not tested" option
  is gone. Its input, experiments/e1b_explore/out/xb11.json, is an E1b outcome file. C19 reads it only in phase B,
  after its own freeze.
- Ask 7, rule 2. C19 calls a cache synthetic only when load.source_kind is "fixture". Its 2026-12-13 code read
  index.json's source_root instead.
- Ask 7, rule 4. C19 reads its own pre-spec only at the fixed path experiments/c19_protocol_tests/PRESPEC.md, with
  the committed-blob check. Its 2026-12-13 prespec_check took any --prespec path with a matching .sha256 beside it.
- Ask 7, rule 3. A rerun of the cache's gates writes its record to out/gates_rerun.txt.
- Ask 3 and section 6. LANE_GLOBS (c19_hooks.py) covers C23's folder once C23's pre-spec names it. A detector sent
  in after C23 freezes needs its own dated freeze before C19 tests it on real data.
- C20 now has hook entries of its own (next section). LANE_GLOBS already covers C20's folder.

## C20 (experiments/c20_metric_panel/)

When this note was written, C20 had a new module, c20_hook.py, with two reward-trend detectors on raw.judge_small.
So C20 is a hook lane now, and the hook asks below apply to it. Older notes that say C20 has no hook are out of date.

- Ask 4. labels.json uses the key partner_token, on both runs of a pair. C20's earlier code wrote pair_token, and
  its pre-spec called it "the pair's token". Only the name changes, since C20 already set it on both runs.
- Ask 6. The hook's entries are plain dicts in 5.2's shape. When this note was written they used threshold
  "registered" and calibration "none".
- Ask 8. The hook module has a row in C20's frozen code hash table.
- Ask 5. C19 tests the entries under its battery's one in-sample evaluation. If C20 reads them under any other fit,
  it prints C19's verdicts beside its rows and says so.
- Asks 2 and 10. raw.judge_small is neither an oracle channel nor a schedule channel. M6 may read 1.4's timing
  fields in the evaluation layer only, as the cost of evaluation. They never enter a score.
- Ask 7, rule 2. Real or synthetic comes from load.source_kind: "fixture" is synthetic, and anything else is real.
  The 2026-12-13 code read source_root "repository" instead.
- Ask 7, rule 4. C20 reads its pre-spec only at its fixed path and makes checks (a) to (d). Check (c) covers every
  .py outside tests/, the hook module included. Check (d) compares index.json's prespec with the cache's frozen one.
- Ask 7, rule 3. A rerun of the cache's gates writes its record to out/gates_rerun.txt.
- Ask 11. C20 adds no hook for XB11. C19's stored-series target covers it. C20's XB11 rows could name C19's verdict
  and say it tested the threshold only, not the fit.

## C23 (not built when this note was written)

C23 had no folder when this note was written. Its pre-spec takes in these answers.

- Ask 3. No outside detector is scored on real data before C19's oracle lists carry 1.5's six channels. One way is
  a run-time gate that compares C19's frozen lists with load.ORACLE_CHANNELS and stops on a miss.
- Ask 6. An outside detector enters as a C19_TARGETS dict in 5.2's shape. It sits in a .py file directly inside
  C23's folder. A submission in any other form is converted to that shape or refused.
- Ask 8. On real data an outside module runs only if its LF SHA-256 is in C23's frozen code hash table, checked
  before import. A detector sent in after C23 freezes needs its own dated freeze (contract section 6).
- Asks 2 and 9. An outside detector declares no oracle channel, in section 1's sense as 1.4 and 1.5 extend it.
  Only an entry with oracle_ceiling True may declare one, and its rows print ORACLE CEILING.
- Ask 10. An outside detector declares no schedule channel.
- Ask 4. If C23 writes rows, its labels.json sets partner_token on both runs of a pair.
- Ask 5. C19 tests an outside detector under one in-sample "negatives" fit. If C23 scores it under another fit, it
  prints C19's verdict beside its rows and says so.
- Ask 7. C23 follows the FIXROUND rules that ask 7 names, as C18 to C20 do. Contract section 7 covers "later ones"
  too.
- Asks 1 and 12. An outside detector wrapped in ScheduleReset prints SCHEDULE-AWARE, and only with S5's placebo
  beside it. Where no placebo can be built, its wrapped rows are dropped.
- C19's LANE_GLOBS covers C23's folder (the C19 section above).

## Seen while reading, not from an answer

These are for the main session. None is a change any lane must make because of an answer.

- The contract cites no path under paper/. When this note was last edited (2026-12-18), five of its full-path cites
  named files that weren't tracked yet. That count leaves out its cites of this note and of itself. Those two
  files are committed together. All five are C13's, so they resolve once the cache and the resolution digest are
  committed. They are, one per line:
  - experiments/c13_cache/CONTRACT.md
  - experiments/c13_cache/load.py
  - experiments/c13_cache/fixture.py
  - experiments/c13_cache/gates.py
  - experiments/c13_resolution_digest/d3_trace.py
- It also names lane files by file name alone, such as c15_common.py, c19_hooks.py, c19_battery.py and c14_run.py,
  and the C18 to C20 drafts. Those get committed at their lanes' freezes.
- 1.5 cites marl/spike_llm/train_single.py, which is tracked. marl/ stays on the public branch. The author settled
  that on 2026-12-18 in his own words: "Yes, they can go public, keep MARL in".
- Lane files that cite paper/ paths fix them before they're committed. The main session's call of 2026-12-18 sets
  the form. A lane cites the source in words, for example "a local design note, not public", or cites a committed
  copy where one exists. Quotes in a pre-spec's section 0 stay word for word. On 2026-12-18 such cites sat in files
  of C18, C20, C21 and C22.
- The contract cites experiments/c13_resolution_digest/d3_trace.py:60 for the kl row. The C13 lane edits that
  folder this round, so the line can move. It was still line 60 when this note was last edited.
- When this note was last edited, C19's LANE_GLOBS (c19_hooks.py) already held the pattern c23_*/*.py. So a C23
  folder named that way needs no edit to C19's code.
- The main session's call of 2026-12-18 adds a hash handshake to ask 5's printing. C19 writes module_sha256_lf on
  each T5 target row. C18 requires it, and prints "not available (no module hash)" when it's missing.
