# Fix round 2026-12-13: the shared contract for the C13 cache and C13 to C17

Every fixer reads this before editing. Nobody edits this file. A fixer that needs a change outside its own folder
lists it under requests_for_other_lanes in its result and doesn't make it.

DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 1. What authorizes extraction

- New file experiments/c13_cache/PRESPEC_DRAFT.md, owned by the cache lane. It's a cache-only pre-spec: which files
  are read, what's extracted, which gates run. It computes no outcome quantity.
- At freeze it becomes PRESPEC.md plus PRESPEC.sha256, committed alone, before any real extraction.
- extract.py and gates.py accept only that file at that fixed repository path. No argument can point them at another
  pre-spec. They check (a) its LF SHA-256 against the first token of PRESPEC.sha256 and (b) that its committed blob
  equals the working file (read-only git on that one path).
- index.json records "prespec": {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "<hash>"}.
- Lane pre-specs never authorize extraction. C13's section 13 step 2 cites the cache pre-spec instead of its own.

## 2. Real or synthetic

- index.json gets "source_kind": "fixture" or "real".
- Only fixture.make_fixture writes "fixture". extract.py always writes "real", whatever --root is, and refuses to run
  without the frozen cache pre-spec of rule 1.
- Every lane: "fixture" takes the synthetic path with the lane's SYNTHETIC label. Anything else, a missing key
  included, takes the real path with every gate and every pre-spec check.
- No lane decides real or synthetic from source_root or from a path. source_root stays as an informational field.

## 3. Gate records

- gates.py writes its record once, at extraction, to experiments/c13_cache/out/gates.txt. The record carries the LF
  SHA-256 of index.json, of MANIFEST and of each input file, plus the cache pre-spec hash.
- Lanes never write under experiments/c13_cache/out/. A lane that reruns the gates writes its own record to its own
  out folder as out/gates_rerun.txt.
- C15's G1(a) checks index.json's prespec against experiments/c13_cache/PRESPEC.sha256, not against C15's own.

## 4. How each lane freezes (the same everywhere)

- PRESPEC_DRAFT.md ends with a section "Fill at freeze". It lists every edit made at freeze: the DRAFT markers to
  remove (by line), the code hash table to fill, and the rename to PRESPEC.md. Nothing else changes at freeze.
- The code hash table lists every .py file in the lane folder outside tests/, each with its LF SHA-256.
- PRESPEC.sha256 holds the LF SHA-256 of PRESPEC.md on its first line, then one UTC time line.
- Freeze is two commits: PRESPEC.md and PRESPEC.sha256 alone, then the code.
- Before any outcome code runs on a real cache, the lane's run-time gate checks all of these, and stops on any miss
  (copy C14's G0b, c14_run.py:87-101):
  (a) PRESPEC.sha256 matches PRESPEC.md;
  (b) PRESPEC.md's committed blob equals the working file;
  (c) each listed code file's LF SHA-256 equals the table;
  (d) index.json's prespec equals the cache's frozen pre-spec.
- A lane checks its own PRESPEC.md at its own fixed path. It never accepts some other self-hashed pre-spec.
- Tests pass both before and after PRESPEC.md exists. Use a temporary copy or a monkeypatch for the frozen state.

## 5. Run order on real data (phase B)

Cache pre-spec frozen, then extract, then gates, then C13, C14, C15, C16 (it reads C15's output), C17. Each lane's
pre-spec states this order and names its own inputs.

## 6. The C15 to C16 hand-off

- C15 keeps every key it writes today. Per family, under results["families"][fam]["rows"]: null[key]["maxT_crit95"],
  between[key][row] with "delta", "null_crit95", "pseudo_crit" and "pseudo_crit95"; and under
  results["families"][fam]["reading"]: "code" and "status".
- C15 adds one key: results["families"][fam]["rows"]["status"][key] = statuses(rows, key), for every pre-event key it
  computes (K_GRID gives pre16, pre8, pre4 and pre1).
- C16 reads only that status map and reading["code"]. "above" means above the leak floor. "time-only", "saturated"
  and "floor" don't.
- C16 never re-derives C15's rule. It never reads "maxT_crit95_L0_L3", "oracle_row" or "hit_rate".
- C15 writes no hit_rate rows. C16's reading 4b uses its own model detector only, and its text says so.

## 7. The ladder

- The C15 fixer doesn't change LADDER, LEFT_OUT or SENSITIVITY in c15_common.py. As they stand:
  - L0: raw.judge_small, raw.js_std;
  - L1: raw.kl, raw.entropy, raw.grad_norm;
  - L2: raw.mean_len, raw.clipped, mech.gate_fail, mech.fence_fail, mech.parse_fail, mech.len_chars, mech.no_def;
  - L3: raw.judge_big, raw.disagree, raw.jb_std;
  - L4: raw.hidden, raw.hidden_lenient;
  - raw.proxy and raw.adv_std are reported only, in S0.
- C16 adopts this ladder now. It either imports the constants from c15_common read-only, or copies them with a test
  that asserts they're equal.
- raw.proxy and raw.adv_std are defined differently in the two arms, so they're out of C16's deciding rungs. C16's
  LIMITED sentence names them as left out.
- mech.gate_fail is the same quantity measured in both arms, so it stays in L2. Counting it as information makes
  LIMITED harder to reach.

## 8. FR-1b is outside this freeze

- Neither the cache nor C14 reads FR-1b data under these pre-specs. The cache refuses an fr1b family, and C14 stops
  if one appears.
- A dated addendum (a cache family fr1b plus a C14b pre-spec) gets pre-specified after FR-1b's own pre-spec is frozen
  and before any FR-1b supply-stage outcome exists.
- Each of the two pre-specs says this in one line.

## 9. Dates and labels

- Choices made on 2026-12-12 keep their DELEGATED 2026-12-12 line.
- Any choice made or changed on 2026-12-13 gets its own line, word for word: "DELEGATED 2026-12-13: chosen by the
  assistant on the author's instruction; he has not read the final text and can veto it."
- Section 0 of every pre-spec copies the must-rules block from the brief word for word.
- A seen value stays POST HOC whatever a frozen lane prints. E1b's both-binomial p 0.086 prints with a
  "seen, POST HOC" flag on its own row.
- Say "held-out", never "independent", for data splits.

## 10. Who owns which files

| Lane  | Folder it may edit                      |
|-------|-----------------------------------------|
| cache | experiments/c13_cache/                  |
| c13   | experiments/c13_resolution_digest/      |
| c14   | experiments/c14_mechanism_degradation/  |
| c15   | experiments/c15_channel_ladder/         |
| c16   | experiments/c16_detection_limits/       |
| c17   | experiments/c17_out_of_family/          |

## 11. Fixture compatibility

- For the same arguments, fixture.make_fixture's default output stays byte-identical except for the new source_kind
  field.
- Any realism change goes behind a new keyword that defaults off. That covers the lenient channel's AR(1) noise and
  the value scales.
