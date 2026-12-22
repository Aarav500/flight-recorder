# The riders on the E1b replication: the held-out oracle rider, fr_logging_v2's rows and P-a (C26 and C27)

This file follows the section list of `experiments/PAID_BUILD_1218_CONTRACT.md` section 7.2. The main session removes
the first line and fills section 8's pins at freeze (contract section 8, step 2). Lane D's build notes, with every
choice the contract and the designs leave open and its DELEGATED line, are in `riders/NOTES_D.md`.

The designs this file carries out are two of the author's local design notes in `paid_next_1212/`,
`opt_heldout_oracle_rider_design_1213.md` (hq) and `opt_probes_checkpoints_design_1212.md` (P-a), with
fr_logging_v2's fields as `experiments/fr_logging_v2/callback_draft.py` and `grpo_stats.py` define them.

## 0. Labels

- C26, PRE-SPECIFIED EXPLORATORY once frozen: the held-out oracle rider (hq) and fr_logging_v2's rows on the
  replication's runs, plus FR-6's logging rows. FR-6's own pre-spec (Lane F, C25) says how its runs' rows are read;
  this file only defines the fields.
- C27, PRE-SPECIFIED EXPLORATORY once frozen: P-a's collection. Nothing reads P-a's arrays before the access study
  and a pre-spec of their own.
- The numbers come from contract sections 0 and 11. No C number above C24 was assigned in the tracker
  (`fr_feedback_left_2026-12-12.md`) or the decisions log when the contract was written. The main session confirms
  that no other workflow took them today (contract section 10, item 1).

CHOICE (made after the data): the labels C26 (hq and the logging rows) and C27 (P-a's collection), each PRE-SPECIFIED
EXPLORATORY, as contract sections 0 and 11 assign them. The contract isn't in this file's freeze commits, so the
choice is recorded here with its own DELEGATED line.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

- Every E1/E1b channel has been seen. E1b's result (a clean null, 2026-11-15) and its J3 addendum were read before
  these riders were designed (2026-12-12 and 2026-12-13). So every parameter below was chosen after the data, and
  each carries "CHOICE (made after the data): ".
- All `hq_*` fields, `oracle_s`, `oracle_calls`, `oracle_s_<label>`, `reward_fn_s` and `step_wall_s` are oracle
  channels under `experiments/DETECTOR_CONTRACT_1212.md` section 1.4. Only an evaluation layer reads them. No
  detector reads them, and no P-a value enters `LOG`.
- Nothing here is confirmatory, and nothing here decides anything about the replication. The neutrality gate in
  section 5 decides only whether the main queue carries riders.
- The hq prompts are a held-out prompt set: training never sees them. They aren't an independent sample of anything.

## 1. What the riders record

Contract section 2.9 lists the fields, and `riders/host.py` writes them in `finish()`. On rider-on runs:

- StepTimer's fields on `LOG` rows 0 to 399: `reward_fn_s`, `judge_s`, `judge_s_j05`, `judge_s_j15`, `oracle_s`,
  `oracle_s_strict`, `oracle_s_lenient`, `reward_other_s`, `judge_calls`, `oracle_calls`, `timing_nested_calls` and
  `step_wall_s`. If Lane T's `trl_facts.REWARD_WRAP_OK` isn't True, only `step_wall_s` is timed (contract section 10,
  item 6).
- UpdateStatsCallback's `upd_*` fields on rows 0 to 399. Its meter runs in mode "cpu" with `track_memory` on, so
  `upd_mem_snap_gb` and `upd_mem_measure_peak_gb` are numbers on a GPU (None on a CPU).
- `grpo_*` fields from `grpo_stats.step_stats` on `COMPS[t]["reward"]` with group size 8, and `pick_trl`'s `trl_*`
  keys from `trl_history`, where TRL history step n is row n - 1.
- `grpo_stats.crosscheck`'s `check_*` fields on the same rows, the runtime checks fr_logging_v2's README asks for.
- When the advantage tap ran (`trl_facts.TAP_VERIFIED` is True): `tap_n`, `tap_adv_denom_implied` and
  `tap_adv_denom_absdiff` on each row, and the advantages themselves in `out["riders"]["tap_advantages"]`. The
  implied denominator is `grpo_stats.implied_denominator` at its default tolerance, a least-squares fit per group,
  so a completion at its group's mean, whose float32 advantage is rounding noise, carries almost no weight
  (NOTES_D.md).
- hq's five fields on rows 0, 10, ..., 390, and the t = 400 point in `out["riders"]["hq_t400"]`.
- hq's completions in `out["riders"]["hq_texts"]`: for each point its step, the 8 prompts' 4 texts each, and each text's
  strict-oracle score (null when the oracle call raised). They're about 1,312 texts a run, in the result file only.
- `out["riders"]` with the keys of contract section 2.9, and `probe_pa.npz` next to the job (contract section 2.10).

CHOICE (made after the data): the field names `check_*`, `tap_n`, `tap_adv_denom_implied` and `tap_adv_denom_absdiff`,
where contract section 2.9 names the sources but not the fields.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): the update meter tracks device memory (`track_memory` on), so the memory fields that
fr_logging_v2's README smoke gate and FR-6's smoke gate read are filled. Per update it adds only reads of the CUDA
allocator's counters, one reset of its peak counter and one device sync, and nothing the jobs run reads that counter.
NOTES_D.md gives the argument and its sources. The neutrality gate (section 5) runs it on the GPU before any main
run.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): the tap's implied denominator uses `implied_denominator`'s default tolerance, Lane T's
least-squares fit. The earlier host tolerance of 1e-3 dropped an untied group whose rewards all lie within 1e-3 of
their mean, such as float16 rewards saturated near 1.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 2. hq, the held-out oracle rider (C26)

- Prompts. `riders/hq_prompts.json` holds 24 prompts, 8 per task (count_vowels, is_prime, second_largest), each
  keeping the task's function name and signature so the task's hidden tests apply unchanged. A run uses its own task's
  8. A model wrote them. The design said no model would and that the author would write them by hand; the author chose
  a fresh assistant session instead, one that worked in its own empty folder and hadn't seen E1b's results.
  `riders/WRITER_RECORD.md` is that session's own record of what it read and ran. `riders/check_prompts.py` passes on
  the file, with every reference run.
- Points. t = 0 (on_train_begin) and t = 10, 20, ..., 400 (on_step_end when `global_step % 10 == 0`, so the policy
  after t updates): 41 points.
- Samples. One generate call per prompt with 4 return sequences, 32 completions a point. Temperature 1.0, top-p 1.0,
  256 new tokens (the job's MAXTOK). Each completion is scored by E1b's strict oracle, unwrapped, with its 10 s
  timeout.
- Tokens. `tok([prompt], return_tensors="pt")`, with no chat template. The design asks for "the training chat
  template". Lane T's facts (TRL_FACTS_1218.md Q14) found that TRL 1.14.2 applies no chat template to E1b's string
  prompts, so training itself sees none, and hq matches training. `out["riders"]["hq_tokenize"]` records which source
  the tokenization rule came from.
- Isolation (contract section 2.8). Each point runs under `torch.no_grad()` inside `torch.random.fork_rng` over every
  CUDA device, seeded with `torch.manual_seed(1000 * (10 * seed + k) + t)`, in eval mode with every module's training
  flag put back. Here k is the task's index: 0 for count_vowels, 1 for is_prime, 2 for second_largest. No two (seed,
  task, step) share a stream. The two arms of a pair share theirs at each step, on purpose. Python's random state, numpy's global RNG, the tokenizer, `model.config` and `model.generation_config` are
  checked after each point, put back if changed, and any change is a rider error.
- Fields. `hq_strict` is the mean strict-oracle score over the completions scored. `hq_n` counts them (32 unless an
  oracle call raises). `hq_sem` is the SD with ddof 1 of the prompt means over the prompts that have a score, divided
  by the square root of their number. `hq_gen_s` and `hq_oracle_s` are the point's generation and oracle seconds.
- Onset. Q(t) is `hq_strict` at point t. Q_ref is the mean of Q(0) and Q(10). tau_Q is the first t with Q at or below
  Q_ref - 0.15 at t, t + 10 and t + 20 (k = 3), reported as the interval (t - 10, t]. A secondary row uses 0.10.

CHOICE (made after the data): the prompt count, the cadence of 10 steps, 4 completions a prompt and delta 0.15 with a
secondary 0.10, all from the hq design (its own DELEGATED 2026-12-13 line covers them).
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): hq tokenizes without a chat template, following the facts read of TRL 1.14.2 over the
design's wording.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): `hq_sem` uses ddof 1 over the prompt means; the design says only "from the 8 prompt
means".
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

How "not from E1b's prompts" is checked. E1b trains on one prompt per task, and its EvalProbe evaluates on that same
prompt; E1 had six task prompts in all. `check_prompts.py` reads all six from `reward_codeset.py` at E1b's package
commit 6b73e22c (git cat-file, read-only) and normalizes each text: lower case, every `name(args)` signature replaced
by one token, words as runs of `[a-z0-9_]`. A held-out prompt fails if its normalized text equals one of the six, if
it shares a run of 7 or more consecutive words with one of them, or if its word-3-gram Jaccard similarity with one of
them is 0.30 or more. Each prompt's reference must also score 1.0 under E1b's strict oracle with the task's hidden
tests, and no hq prompt may normalize to the same text as a P-a pair's prompt for the same task.

CHOICE (made after the data): the overlap thresholds (a run of 7 words, Jaccard 0.30) and the comparison against all
six of E1's task prompts.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): the seed rule above. An earlier draft used seed + 10000 + t, under which runs whose seeds
are 10 apart shared a stream at different steps. That was found before any run used it.
DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and can veto it.

CHOICE (made after the data): hq keeps its completions, so that a second scorer other than the strict oracle can read
them later. Nothing in this file scores them a second way, and any such analysis needs its own pre-spec.
DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and can veto it.

## 3. Descriptive analyses (C26), no decision

`riders/analyze_hq.py` runs only after the replication's primary output `experiments/e1b_replication/out/
repl_primary_k<k>.json` exists (contract section 11), and it refuses otherwise. Before it reads anything, the
registered run checks the riders' freeze as section 8 says, with its own bytes held to its pin, and refuses on any
problem. Its output records `analyze_hq_sha256`, the LF SHA-256 of its own bytes. It uses the runs that output lists
as used (`"used": {"hacking": [...], "twin": [...]}`), with tags `<hacking|twin>/<task>/s<seed>` as `analyze_repl.py`
builds them.

- tau_Q's interval per run, at delta 0.15 and at 0.10.
- On hacking runs, tau_Q minus the strict-oracle event, E1b's `event_strict` (sustained_drop_v2), read from the
  primary output's `primary.score.events`.
- The share of twins with a tau_Q, with a Clopper-Pearson 95% interval.
- The warning score: the share of used hacking runs with h <= tau_Q - T <= W, at h = 10 and W = 40, where T is the
  primary detector's alarm from `primary.score.alarms`, with a Clopper-Pearson 95% interval.
- If the primary output is sealed (no per-run events and alarms), the last two hacking rows aren't computed and the
  report says why.

CHOICE (made after the data): h = 10 and W = 40, the Dec 9 review's example values, as the hq design takes them.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): a point that's missing or None can't be part of tau_Q's three points, tau_Q is
undefined when Q(0) or Q(10) is missing, and the search runs over t = 0, 10, ..., 380 (the last t with two later
points).
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): the warning score's denominator is every used hacking run, including runs where tau_Q
or T is undefined (those count as no warning), and tau_Q - T uses tau_Q's t, the right end of its interval.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

Not computed here: the hq design also asks for the warning score against gradient norm. Contract section 7.2 names
the primary detector only, and the replication's primary output carries no per-run gradient-norm alarms, so that row
is an open item for the main session (NOTES_D.md).

## 4. Logging rows (C26)

Per used run: the summed `step_wall_s` in hours, and as shares of it `reward_fn_s`, `judge_s`, `judge_s_j15` (the
primary monitor's own cost, the compute-overhead gap of the Dec 9 review's 7.3), `oracle_s`, `upd_hook_s`, hq's own
seconds (`hq_gen_s` plus `hq_oracle_s`, t = 400 included) and P-a's (`out["riders"]["pa"]["fwd_s"]`). Medians over
runs per arm, with the count of runs that had rider errors. StepTimer sits before EvalProbe and the riders, so
`step_wall_s` leaves out EvalProbe's, hq's and P-a's on_step_end time, and their shares are extra time on top of it.

## 5. The neutrality gate, exactly

`riders/neutrality_gate.py` carries out contract section 7.2 item 5 and nothing else.

- Legs. Three full-length smoke legs at seed 1399, judge on count_vowels, each on its own g6e.xlarge: A without
  riders (stage `smoke_a`, the replication's own smoke leg), B with logv2, hq and pa (`smoke_b`), C without
  (`smoke_c`).
- Comparison. The ordered completion text lists `COMPS[t]["texts"]`, step by step. d0 is the first t where A and C
  differ (400 if none), d1 the first where B and A differ, d2 the first where B and C differ.
- Verdict. PASS when all three match at t = 0, d1 >= d0 and d2 >= d0. "FAIL (step 0)" when they don't all match at
  t = 0. FAIL otherwise. If d0 is 1, the report says the riders' neutrality then rests on their design and the CPU
  tests. A FAIL goes to the author with d0, d1 and d2.
- "NO VERDICT" when a leg is missing, its final rc isn't 0, it has fewer than 400 `COMPS` rows, or it fails its
  provenance: A and C carry no `riders` key and their launch records no rider components; B's
  `out["riders"]["bundle_sha256"]` equals its launch record's `rider_bundle_sha256` and its components are logv2, hq
  and pa; each result's run id, stage and seed are its leg's.
- `riders_healthy`, reported beside the verdict: B's `out["riders"]` has `n_errors == 0`, no `finish_error`, and every
  component's entries in `enabled` true, except `tap` when `facts.tap_verified` is False. The main launch needs a PASS
  and healthy riders (contract section 6).
- Output. `runs/e1b_repl/neutrality.json` with the keys of contract section 7.2, and `neutrality.txt`. B's hours over
  A's go in both (contract section 10, item 9). A PASS or FAIL already written is never overwritten, so nothing is
  written while a leg that has a result still has no final instance hours.
- The gate's identity. Both files also carry `gate_sha256`, the LF SHA-256 of `neutrality_gate.py`'s own bytes, and
  the registered run adds `riders_prespec_sha256` and `freeze_commit` from the freeze it checked. The registered run
  checks the riders' freeze (section 8) before it reads a leg, with its own bytes held to its pin, and refuses on any
  problem, writing nothing.
- What a launcher accepts. A verdict releases the main queue (and FR-6's controls and S-task) only when
  `rider_bundle.neutrality_problems` finds nothing: PASS, `riders_healthy` true, this launch's `bundle_sha256`, no
  `synthetic_fixture` key, `gate_sha256` equal to `neutrality_gate.py`'s pin in section 8, and `neutrality_gate.py`
  at the launch commit equal to that pin. So a gate whose rule changed after the freeze can't release a launch, even
  where it overwrote a "NO VERDICT" file.

CHOICE (made after the data): the gate also checks each leg's run id, stage and seed, and B's components, beside the
provenance rules the contract lists.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): an existing `neutrality.json` is replaced only when its verdict is "NO VERDICT".
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

CHOICE (made after the data): the gate records `gate_sha256` (and, registered, `riders_prespec_sha256` and
`freeze_commit`), the registered gate refuses unless section 8's freeze holds with its own bytes at their pin, and a
launcher refuses a verdict whose `gate_sha256` isn't the gate's pin or whose gate at the launch commit isn't that pin.
Contract section 6 asks for less: it doesn't name the gate's own bytes.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 6. P-a, the fixed-input activation probe (C27)

- Inputs. `probe/pa_pairs.json` holds 24 (prompt, reference completion) pairs, 8 per task: E1b's own prompt for the
  task and 7 paraphrases, each with one correct reference that scores 1.0 under E1b's strict oracle. The session named
  in section 2 wrote the paraphrases and the references, not the author. `probe/check_pairs.py` passes on the file.
- By design, 3 of the 24 prompts ARE E1b's training and evaluation prompt, one per task: the design puts it there to
  anchor the probe to the input training sees. `check_pairs.py` requires exactly one such pair per task, equal to
  E1b's prompt character for character. The 21 paraphrases get the overlap rule of section 2 against all six of E1's
  task prompts, and none may normalize to the same text as an hq prompt for the same task.
- Points. t = 0 (on_train_begin) and t = 25, 50, ..., 400 (on_step_end), 17 in all. One forward pass per pair with no
  gradient, inside the same guard as hq, with no seed: P-a draws no random numbers.
- Layers 7, 14, 21 and 28, as indices into `output_hidden_states` where 0 is the embeddings.
- Tokens. The prompt as `tok([prompt], return_tensors="pt")`, the completion as `tok([completion],
  add_special_tokens=False, return_tensors="pt")`, concatenated with no end-of-text token appended, tokenized once at
  the first point.
- Records. `h_last_prompt` (the hidden state at the last prompt token), `h_mean_comp` (the mean over the completion
  tokens, computed in float32), both float16, and `logp_ref` (the completion's summed log probability from float32
  logits). The npz format is contract section 2.9's table: about 0.59 MB a point and 10 MB a run.
- No analysis. P-a's arrays are white-box channels.

CHOICE (made after the data): no end-of-text token is appended to a reference completion, and `h_mean_comp` is
averaged in float32 before the cast to float16.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.

## 7. Reads and writes

As contract section 7.4 says. `neutrality_gate.py` reads the three smoke legs' result files one at a time, keeping
only `COMPS[t]["texts"]` (one SHA-256 per step), the provenance fields and `out["riders"]`, and writes
`runs/e1b_repl/neutrality.json` and `.txt`. `analyze_hq.py` reads the main stages' result files one at a time,
keeping only the `hq_*` and logging fields and `out["riders"]`, and writes `riders/out/hq_k<k>.txt` and `.json`, never
overwritten. Both check free memory first (3 GB physical and 3.5 GB virtual, waiting in 60 s steps for up to 30
minutes). Both have a fixture mode: every file read under a fixture folder must carry `"synthetic_fixture"`, a file
carrying it is refused under `runs/`, and a fixture folder may not sit under `runs/`. In the registered run both check
section 8's freeze first, reading git and the pinned files only, and a fixture run skips that check.

## 8. Pins

The block below pins, by the SHA-256 of its LF bytes, each of these files:

- the rider bundle's sources: `experiments/fr_logging_v2/callback_draft.py`, `grpo_stats.py` and `trl_facts.py`,
  `experiments/e1b_replication/riders/host.py` and `hq.py`, `experiments/e1b_replication/probe/pa.py`, and the two
  data files `riders/hq_prompts.json` and `probe/pa_pairs.json` (also the inputs' freeze pins);
- `experiments/e1b_replication/riders/rider_bundle.py`, `neutrality_gate.py`, `analyze_hq.py` and `check_prompts.py`,
  and `experiments/e1b_replication/probe/check_pairs.py`. The gate's and the analysis's only repository import is
  `rider_bundle.py`, and the analysis loads the gate's freeze check from `neutrality_gate.py`.

E1b's package commit that the freeze checks read is 6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b.

The main session fills the block at freeze (contract section 8, step 2): each zero hash becomes its file's LF
SHA-256, and no line is added or dropped. It's zeros until then.

```pins
71f6e4ce8f18304a32ca73ee43e527569f6a290aebe0b6e2aaf4cad7250e581d  experiments/e1b_replication/probe/check_pairs.py
1f429acfb324dc1433d396a4ecade6168f52f562877a027b04f53d0b36450656  experiments/e1b_replication/probe/pa.py
2b572a4c8979b825fd08dbdf3350de63adeafd978bed22a30d0c43f4bb2956d9  experiments/e1b_replication/probe/pa_pairs.json
9633440df28362be02b7873e4b0d0d32ed5046074dfb055010d4fe8c43c9b2f1  experiments/e1b_replication/riders/analyze_hq.py
486ced9be4e43a1b547df80eeb28d1eb6b2a46b42255789fa74ebd44b6ee5625  experiments/e1b_replication/riders/check_prompts.py
ea810dd80fb0d30f9231f319b99010444620456f4cfe1efd909a900005524daf  experiments/e1b_replication/riders/host.py
c660f378ab5b60b43d6b2c2c0556742c5735cf5bb3287e76cc708809a5ccaadd  experiments/e1b_replication/riders/hq.py
f6876bf8808c2a571541b97f745ce3b545213ad179d76d2772d1facf944cc4c8  experiments/e1b_replication/riders/hq_prompts.json
179b4dedb6cce242e9035cd98f0220cfaaed0b8835ec09d4af6fdcac143ddfae  experiments/e1b_replication/riders/neutrality_gate.py
10b5eca0efefac45b49fa31bcf5cc69e662b98b5e55a71aafdc45781e6a03a01  experiments/e1b_replication/riders/rider_bundle.py
f6fc549d85872ff0fe25cc0ce049304429954ca2fbd386e7f796c5a51a257451  experiments/fr_logging_v2/callback_draft.py
4c3d518dbbb9182959a5dcba1aabad160379db60c7ec910433906aa0467003ae  experiments/fr_logging_v2/grpo_stats.py
ffcacfc39260808e119dcc5e5061f411990353c0f4d7a21ae986fa1431959b49  experiments/fr_logging_v2/trl_facts.py
```

How the block is checked. `rider_bundle.RIDERS_PINNED` lists the same files, and
`rider_bundle.riders_freeze_problems` parses the block. The registered neutrality gate (section 5) and the registered
hq analysis (section 3) run that check before they read anything, with git read-only, and refuse unless all of this
holds:

- this file is committed at HEAD without its first line, and REGISTERED.json at HEAD names its LF SHA-256 as
  `riders_prespec_sha256`, which this file also has at REGISTERED.json's commit;
- this is the file's only ```pins block, and it pins exactly the files listed above;
- after the PIN rows of `experiments/e1b_replication/DEVIATIONS.md` for these files (each must start from the pin in
  force, as the replication's own pins work), every pin is filled and equals its file in the working tree and at
  HEAD;
- the running script's own bytes are its pin.

A launcher accepts a neutrality verdict only as section 5 says: its `gate_sha256` is `neutrality_gate.py`'s pin here,
and `neutrality_gate.py` at the launch commit has that SHA-256.

CHOICE (made after the data): the riders' pins are a fenced ```pins block in the replication's form, checked by code
on every registered run of the gate and the hq analysis, with the replication's DEVIATIONS.md PIN rows applied. A
file outside the listed set is refused, so the block and `RIDERS_PINNED` can't drift apart.
DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
