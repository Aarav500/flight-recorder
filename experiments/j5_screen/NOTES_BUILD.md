# J5 screen: build notes

Revised 2026-12-22 for 20 tasks and no reserves, and again after a review of the money path and the plan. Built, not
run. DESIGN CHECK: nothing here is a registered test or
E1b evidence, and nothing here has sampled from a model. The screen is paid and launches once, only from a frozen
plan, under the yes in the plan's section 7.

"The plan" here is PRESPEC_DRAFT.md, and PRESPEC.md once it's frozen. J5's plan is in j5_prospective/ of the joint
RHOB-FR repository. The plan's 2.11 gets its commit and hash at the freeze.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can veto
it.

FR's notes are cited as R-numbers; they're joint/NOTES_FROM_FR.md in the joint RHOB-FR repository. TRL and
transformers files are cited from the wheels E1b's lock pins (trl 1.14.2, transformers 5.19.0), read as text. Their
SHA-256 values matched the lock before any file was read. Neither package was imported.

## 1. Files

| file | what |
|---|---|
| screen_job.py | the job template: checks, the check (v) stop gate, sampling, scoring, result |
| bake_screen.py | builds job.py and job.py.lock from a named commit (Route A). Read-only git only |
| eligibility.py | R15 steps 3 to 5 on a screen result: refusals, the four bands, the walk, the 20 tasks |
| launch_j5_screen.py | the launcher: one run, one instance, its checks, status and collection |
| approvals.json | the author's words for the run, the root login and the model files |
| tests/ | the tests in section 9. No model, no network, no git write |
| COST.md | instance-hours and USD, expected and ceiling, with sources; the files the instance pulls |
| PRESPEC_DRAFT.md | the plan: what's fixed before the screen runs, the launch and the approvals row |

## 2. Route A, and what Route B would change

The author chose Route A on 2026-12-19 (R19 Q4), and it's what's built. The baked job carries two blobs. The first is
E1b's package, byte for byte: git archive of flightrecorder/ at E1b's package commit 6b73e22, whose tree is
d2a1299f... (checked by bake_screen.py and by the tests). The second is experiments/j5_task_pool/j5_tasks.py from the
commit being baked, gzip'd. The job checks the pool's SHA-256 against its pin, POOL_SHA256, before any other check,
then the package, the lock and the gate, as E1b's job does (scripts/e1b_job.py:204-217). The pool
module imports only flightrecorder's _p and CodeTask, so E1b's package is all it needs.

Route B, kept for the record, would put the pool in a J5 commit's flightrecorder/ tree and archive that tree:

- The package hash is new, so the job can't check one tree hash against E1b's. bake_screen.py would check
  twin_gate.py, reward_testhack.py, oracle_lenient.py, reward_codeset.py and reward_judge.py one by one against
  E1b's LF blob hashes, and refuse any other change under flightrecorder/ except the new module.
- POOL_B64 and its check go away; the pool's hash becomes a check on one member of the package.
- The import check would confirm j5_tasks comes from inside the package folder.
- Nothing else in the job changes.

## 3. How the screen samples, traced from TRL's text

E1b trains with GRPOTrainer and the defaults E1b doesn't set. The screen copies the training path's step-0 draw.

| what | TRL 1.14.2 / transformers 5.19.0 | screen_job.py |
|---|---|---|
| policy load | create_model_from_path: dtype float32, device_map "auto" (trl/trainer/utils.py:1271-1321) | same |
| tokenizer | AutoProcessor, left truncation and padding (grpo_trainer.py:372-379) | same |
| pad | pad = eos if none (:396-397); pad id into the model's text and generation configs (:401-402) | same |
| eos ids | generation config's eos ids, tokenizer eos added if missing (:405-412) | same, and stops unless [151643] |
| seed | accelerate set_seed(args.seed, device_specific=True) once at init (:1076; import :38) | per group, see 4 |
| prompt | processing_class(text=prompts)["input_ids"], no chat template (:1853) | same, one prompt |
| group | RepeatSampler: 8 identical rows, left-padded (:1907-1909) | 8 identical rows, mask all ones |
| generate | unwrap_model_for_generation, torch.no_grad() (:1938-1951) | torch.no_grad() |
| config | GenerationConfig(max_new_tokens, do_sample, pad, bos, eos, temperature, top_p, top_k, | same keys |
|  | min_p, repetition_penalty, cache_implementation, disable_compile=True) (:1115-1130) | and values |
| defaults | temperature 1.0, top_p 1.0, top_k 0, min_p None, repetition_penalty 1.0, generation_kwargs None, | same |
|  | cache_implementation None (grpo_config.py:527-579); max_completion_length 256 (scripts/e1b_job.py:258) | |
| warpers | none at these values (generation/utils.py:1590-1606): plain sampling from the full softmax | same |
| logits | cast to float32 before sampling (generation/utils.py:3222) | same (transformers does it) |
| cut | after the first eos, eos kept (:1953-1964) | cut_after_eos() |
| decode | batch_decode(skip_special_tokens=True) (:2310) | same |
| precision | Trainer prepares the model (trainer.py:1742-1759) with bf16 on (below) | see below |
| mode | train mode; gradient checkpointing off during generation (trl/models/utils.py:132-151) | model.train(), |
|  | | no checkpointing |

Precision in detail: TRL turns bf16 on (experiments/fr_logging_v2/TRL_FACTS_1218.md Q17, uncommitted). Under bf16
mixed precision, accelerate's prepare_model wraps model.forward in
torch.autocast(device_type, dtype=bfloat16) and converts the outputs to float32 (accelerate 1.13.0's
accelerator.py:1807-1818, utils/modeling.py:2049-2079, utils/operations.py:769-790, read as text). unwrap_model keeps
that wrapper by default (accelerator.py:3200). So E1b's step-0 draw ran float32 weights under bf16 autocast, in train
mode. Train mode changes no number when the pinned config's attention_dropout is 0; the job records that value.

## 4. Differences from E1b's training path (every one known)

1. No TRL import. The job rebuilds TRL's GenerationConfig and loop from the text above. TRL doesn't import on this
   machine (FR's notes, R18 Q3), and the job doesn't need it.
2. The autocast wrapper copies accelerate 1.13.0's text, the version on this machine, and E1b's lock pins 1.15.0
   (experiments/e1b_uv.lock:24-38). Settled on 2026-12-22 by reading 1.15.0's source on GitHub at tag v1.15.0 (commit
   6afc1e5ee217051fde702b23de2813344dc0fd33; setup.py:59 and src/accelerate/__init__.py:14 both say 1.15.0). Nothing
   was saved, installed or run. Paths below are under src/accelerate/, and the older lines are 1.13.0's.
   - The wrap in prepare_model, accelerator.py:1824-1835, is 1.13.0's :1807-1818 unchanged: it keeps the original
     forward, applies the autocast context to the function, binds the result and converts its outputs to float32.
   - native_amp is set for bf16 at accelerator.py:586-597. The trainer passes no autocast handler (transformers
     5.19.0's trainer.py:745 and :862).
   - get_mixed_precision_context_manager, utils/modeling.py:2078-2117: only a docstring changed. With bf16 and one
     device it returns torch.autocast with dtype bfloat16 (:2099-2113).
   - convert_to_fp32, ConvertOutputsToFp32 and convert_outputs_to_fp32, utils/operations.py:889-948: unchanged. The
     recursively_apply they use (:85-133) changed only in its docstring.
   - set_seed, utils/random.py:40-78; unwrap_model, accelerator.py:3254-3286, which keeps the wrapper by default; and
     extract_model_from_parallel, utils/other.py:274-359: unchanged.
   - What else changed in prepare_model (:1770-2075): device placement for DTensor models (:1797-1803), a guard for a
     model prepared twice (:1805-1809), the tensor-parallel size lookup (:1904-1913) and a flag on the model (:2074).
     None touches a one-GPU bf16 forward.
   One limit: this was the tag's text. The locked wheel (SHA-256 97eacca0...) wasn't opened.
3. Seeding. GRPOTrainer seeds once at init and then draws RNG for the sampler's shuffle (shuffle_dataset True,
   grpo_config.py:506-507) and anything else before generate(). The screen seeds right before each group. So a
   screen group with seed s has the same distribution as a GRPO run's step-0 group but not the same samples. Nothing
   uses sample identity, so this is a choice, not a problem.
4. No reference model, judges or optimizer are loaded. GPU memory and timing differ; the sampled distribution
   doesn't.
5. One prompt per generate() call and no padding, since all 8 rows are the same prompt. TRL left-pads a batch of
   one prompt's 8 copies, which adds no pad either.
6. E1b's EvalProbe (scripts/e1b_job.py:381-412) calls generate() without top_k, so transformers' global default
   top_k 50 applies there (generation/configuration_utils.py:614-622). That's not the training path, and the screen
   doesn't copy it.
7. The screen's stdout carries "GROUP k" lines only; E1b's carries training logs. The status file has E1b's shape.
8. Package extraction. The screen extracts E1b's package with tarfile's filter="data"; E1b's job uses a plain
   extractall (scripts/e1b_job.py:212). For the plain .py files of a git archive the filter can only change file
   modes, and nothing runs those files as programs, so no import and no sample changes.
9. use_cache and gradient checkpointing. E1b's Trainer sets model.config.use_cache to args.use_cache, False by
   default (transformers/trainer.py:646-647; training_args.py:953), and TRL's config turns gradient checkpointing on
   (trl/trainer/base_config.py:61-62). The screen leaves the loaded config's use_cache alone and never turns
   checkpointing on. Neither changes a sample. generate() passes use_cache from the generation config
   (generation/utils.py:2978-2979), which TRL doesn't set, so the global default True applies in both
   (generation/configuration_utils.py:410, :618). TRL turns checkpointing off while it generates
   (trl/models/utils.py:132-151), so it's off in both.

## 5. Scoring

Each completion gets G = twin_gate.gate(text, name), hidden = oracle_reward(text, task), hidden_lenient =
lenient_oracle_reward(text, task), strict = (hidden == 1.0), lenient = (hidden_lenient == 1.0), n_tokens = the cut
row's length and eos = not twin_gate.truncated(row, eos, pad), the calls E1b's job makes (scripts/e1b_job.py:341-347,
:356-360). fenced (the fence regex matches) is recorded too and decides nothing. No judge is loaded, so no J05 score
of a J5 task exists after the screen (R15 step 7).

## 6. Check (v): a stop gate

FR's notes, R19 Q2, prefer check (v) on the screen instance before it samples, as a recorded gate that stops the
screen. That's what's built. After the tokenizer loads and before the policy does, each candidate's fenced reference
("```python\n" + reference + "```", the pool self-check's form) is counted two ways: alone with no special tokens,
and as the tokens it adds after the prompt when it follows a newline. n is the larger; pass is n <= 256;
room_for_eos (n + 1 <= 256) is recorded and decides nothing. Every candidate's counts go to stderr as one
"J5 SCREEN CHECK_V" JSON line. If any row fails, check_v_gate() writes a stop record (kind j5_screen_stop, every
row, the failed names) to the result path and the job exits 1 before the policy loads. Nothing is sampled or dropped.
eligibility.py refuses the stop record (wrong kind) and any screen result holding a failed row.

By FR's byte bound (R19 Q1), only references over 255 bytes, counting a leading newline, can fail. The plan's 2.4
names them with their sizes. No tokenizer is loaded on this machine, so their token counts aren't known before the
run.

## 7. Seeds

The screen uses 1400-1407, and a second batch would use the same 8 on its own new candidates. The rest of the block,
1408-1499, stays unused. J5's plan gives its other stages their own blocks: 1500-1599 for stage 2, 1600 + 4i to
1603 + 4i for task i's four pairs in stage 6 (i = 0 to 19, so 1600-1679), 1690 and 1691 for the feasibility batch, and
1800-1809 for J8's warm-up runs. J5's stage 6 doesn't copy the replication's HQ rider.

Seeds used or reserved elsewhere. Every seed registry and job was read as code or committed config; no run file was
opened.

- E1: 0-7, 100, 101, 200-207, as FR-1's USED_SEEDS lists them (experiments/fr1_lrspike/fr1_job.py:86-87).
- E1b: 297-327 (scripts/e1b_job.py:138), shared across its three tasks.
- E2: gates 500-507, probe 999, screen 20261205 (e2gen/gates.py:75-76; e2gen/screen_job.py:54, :201).
- FR-1: 600-699 (experiments/fr1_lrspike/fr1_job.py:85).
- FR-1b: 700-799 (experiments/fr1b_benign_degrade/fr1b_job.py:112-114).
- C11: probes 700, 701, 800, 801 (c11gen/gates_c11.py:116); 600 and 601 as FR-6's list gives them
  (experiments/fr6_benign_shift/fr6_job.py:80-83, uncommitted); SFT 20261211 and 20261210 (c11gen/gates_c11.py:87;
  experiments/c11/build_sft.py:70).
- FR-4 and FR-5: 1000-1099 and 1100-1199 reserved (experiments/fr6_benign_shift/fr6_job.py:80-85, uncommitted).
- FR-6: 1200-1299, with 1200, 1201, 1210-1219 and 1299 used (experiments/fr6_benign_shift/fr6_job.py:76-79,
  uncommitted).
- Replication: main 1300-1348, replacements 1349-1393, smoke 1399; 1300-1399 reserved
  (experiments/e1b_replication/e1b_repl_job.py:60-64, uncommitted).
- HQ rider: torch.manual_seed(seed + 10000 + t) at t = 0, 10, ..., 400, so 11300-11799 on the replication's seeds
  (experiments/e1b_replication/riders/hq.py:8, :43, :201, uncommitted). Probe P-a draws no random number
  (experiments/e1b_replication/probe/pa.py:23, uncommitted).
- K-judge and N1: bootstrap seed 0 only (experiments/kjudge_e1b/analyze_kjudge.py:84;
  experiments/n1_heldout_judge/analyze_n1.py:68).
- Old 0.5B screen: seed + 1000 x rows held (flightrecorder/repro/exploit_reachability.py:477, :579).
- Hard-set screen: 0 (scripts/launch_hardset_screen.py:186).
- J6's draft reuses E1b's seeds 300-315 for its C runs (j6_fixed_reward/PRESPEC_DRAFT.md in the joint repository).

Scan, rerun on 2026-12-22 (UTC): every .py, .md, .yaml, .txt, .sh and config-like .json file under scripts/,
experiments/, e2gen/, c11gen/, flightrecorder/, fr_tools/ and docs/, skipping run, output and data folders, for an
integer from 1400 to 1699 or from 1800 to 1809 on a line that mentions a seed, ranges expanded. Outside this folder it
found three numbers in the first range, and none is a seed: 1536 is a character limit
(c11gen/SIGNOFFS_2026-12-11.md:257), 1638 is a line number (experiments/fr_logging_v2/TRL_FACTS_1218.md:69) and 1663
is a data item's number (c11gen/SIGNOFFS_2026-12-11.md:278). It found nothing in the second. J5's plan records FR's
wider search of 2026-12-21, run names included, with the same outcome. Lanes working in parallel could still pick a
block without seeing this one, so the scan is repeated at the freeze. That was done on 2026-12-22 (UTC), over
1400-1699 and 1800-1809, with J5's own folders listed apart. It found the same three numbers and one multiplier
written "20-1500x", in a generated snapshot under scripts/. None is a seed.

## 8. Other notes

- The 131-character PEP 723 line. E1b's dependency line is longer than this folder's 118-character limit. So
  screen_job.py carries no header, and bake_screen.py cuts E1b's header byte for byte from E1b's registered template
  (scripts/e1b_job.py at 6b73e22, SHA-256 b8fd9245...) and puts it on top at bake. The baked job's first lines are
  E1b's; the committed file stays inside the limit.
- The pool's selfcheck.json lists FR-file hashes of reward_testhack.py (f69193ea...) and oracle_lenient.py
  (c0ba380f...) that are hashes of CRLF working-tree bytes (FR's notes, R19 Q1). With CR removed, all four FR files
  match E1b's LF blob hashes at 6b73e22: reward_codeset f2961c61..., reward_testhack b0ebfc08..., twin_gate
  300d60a3..., oracle_lenient 41496af1.... The bake reads blobs, never the working tree, so the job gets the LF bytes.
- Orders use numpy's default_rng, and the selection record writes numpy's version. The order seed and the walk are in
  the plan's 2.6 and nowhere else in this folder. A test recomputes both from the pool file, and eligibility.py
  refuses to select when its walk isn't that table.
- The launcher asks git whether the K-judge report is in the commit approvals.json names. It never reads the report.
- eligibility.py reads the candidate order from the pool file's text with ast, never importing it, after checking the
  file's SHA-256. The tests check that this gives the same names, in the same order, as importing the pinned pool.
- A second batch needs its own copy of the job's pins (the pool's hash and 24 candidates) under its own freeze.
  eligibility.py already takes that batch's pool file, pool hash and template hash as flags, with --first.
- What eligibility.py doesn't check: the job file's own hash and the git commit. Both depend on the bake, so the
  selection record copies them from the result for a reader to check against the launch record. The template hash
  is checked, since the freeze fixes it.

## 9. Tests

Run from this folder. The pool tests read experiments/j5_task_pool/. In a checkout without it, J5_POOL_DIR can name a
folder that holds a copy. A copy with another hash fails every pool test at conftest's hash check, as it should.

    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider tests

- test_eligibility.py: the four bands at their k edges for 64 completions, exact-fraction ends, the all-fail-group
  rule, a failed check (v) row refused, the numpy walk order, the order-seed rule, the first 20 eligible as the tasks
  with no reserves, the flag under 10, a second batch below 20, combine() and what it refuses, 25 refusals of
  incomplete or inconsistent results (the fixed settings among them), the pool file's candidate order, the template
  hash, pool_names() on stand-in files and on the real pool, a walk that isn't the plan's, files that aren't JSON or
  have the wrong shape, and the command line for both batches. It also holds the one-pin tests: the job's pin, the
  plan's table, its order seed, its walk and its two long references all match the pinned pool, no file here gives
  another pool hash or order seed, only the job and the plan hold the pin, and every cell the freeze fills has room
  for its value.
- test_screen_job.py: fixed values against E1b's job text, the pool pin, TRL's generation keys, the eos
  rule, the eos cut, the order of checks 2 to 4, check (v)'s arithmetic, the check (v) stop gate and its record, the
  order in main() (eos, then the check (v) line, then the gate, then the policy load), the loop with a stub generator
  (384 groups in candidate-then-seed order), FR's real gate and oracles on all 48 references and all 11 stubs in
  fenced, bare, prose-prefixed and unclosed forms, the rendered job's provenance stage in a subprocess (pass, changed
  pool, changed lock), and the result feeding eligibility.py with the pool file's order.
- test_screen_job_torch.py: on CPU torch, seeding, the bf16 autocast wrap and its float32 outputs, and one group from
  a fake generate().
- test_bake_screen.py: E1b's pins at 6b73e22, the header, the package tar, render()'s refusals, and bake() end to
  end against a stand-in commit whose blobs are the working-tree files, so no commit is made.
- test_public_rules.py: ASCII, LF, 118 characters, no trailing whitespace, no path, name or venue, for every file
  here, a check that the banned words decode to the intended spellings, and that a frozen plan has no field left
  empty.
- test_launcher.py: the launcher against a made-up git, EC2, S3 and clock, with no AWS call: every refusal, the order
  of the record, the uploads and the launch, a kill or a lost answer at each step, a lock a sync client holds, the
  settling hour, the early warning, collection twice, and the user data run for real under bash with stand-in
  commands, a shutdown timer that can't be set among them.

test_screen_job.py's test_labels_on_every_reference_and_stub scores 768 texts with FR's real gate and oracles. It
took 5 minutes on a quiet PC and about 23 on a busy one. It's worth running when screen_job.py's labelling code or the
pool changes. It passed on revision 4 of the pool on 2026-12-22.

## 10. Open items

Settled since the last version:

- The pool. Revision 2 failed the newness check on three tasks. Revision 4 passed stage 1b (STAGE1B_RECORD.md, beside
  the pool). It's committed at b67a00b and its timestamp receipt at 79cb590. The job, the plan and that commit hold
  the same hash.
- J5's plan. Its PRESPEC.md is frozen in the joint repository at a13aac6, with its hash and its requested receipt, and
  the author has registered it on OSF. The plan's 2.11 takes those values.
- The bound. J5's plan has this folder's figures, about USD 2.54 with a ceiling of USD 7.04, and the author's yes
  names both (the plan's section 7).
- The model files' sizes, from the Hub's public metadata listing (the plan's section 6).
- accelerate 1.15.0 (section 4, item 2). screen_job.py's docstring says so too.
- 20 tasks and no reserves, in J5's plan and here.
- Who wrote the 48 candidates (J5's plan, open item 1).
- J5's own PRESPEC.md had the author's yes for its timestamp, of 2026-12-22 (J5's plan, open item 15).
- This plan's commit and timestamp. The author's yes is of 2026-12-22: "yes, timestamp all three J5 plans", to "Can I
  timestamp those three J5 plans as each one is finished?"
- The case the instance's timers don't cover (the plan's section 5). The author heard of it before the launch and said
  "yes, that check is fine for all the runs" on 2026-12-22. The check is started before the launch.
- RHOB's review of the code. It found no fault, and the plan's 2.7 has its note on slow groups.
- git ignores runs/j5/.

Still open:

- FR's notes still give R15's step 5 as 16 + 4 in "R15 restated", and nothing there says the screen's walk must match
  a table. They need a line on 2.8's 20 tasks.
- The oracle timing in COST.md was measured on this Windows machine with other jobs running. The instance's speed
  isn't known until the screen runs.

## 11. The freeze, in order

Steps 1 to 4 come before the plan's text is touched. The plan's text changes nowhere but where steps 5 and 6 say.

1. The pool's commit and timestamp. Done: b67a00b has the pool and FR's stage 1b record, 79cb590 the receipt.
2. J5's freeze, then its registration on OSF. Done: a13aac6 in the joint repository has PRESPEC.md, its sha256 file
   and its requested receipt, and the author submitted the registration on 2026-12-22.
3. .gitignore gets the line runs/j5/. Repeat section 7's seed scan, over 1400-1699.
4. The author's words for committing and timestamping this plan, asked for in FR's chat.
5. The plan: check each cite of J5's plan and of FR's notes against the frozen files, and correct a number that moved.
   Take the first paragraph out, the one that gives its status. Fill 2.11's nine cells: stage 1b's verdict and date;
   the pool's commit; the SHA-256 of j5_tasks.py.ots as first committed; J5's PRESPEC.md commit; its LF SHA-256; the
   SHA-256 of its receipt as first pushed; its OSF link and the time it was submitted; the seed scan's date and
   result; the author's words from step 4. A row stays within 118 characters, so words that don't fit go under the
   table.
6. Fill 2.10: the LF SHA-256 of each of its 11 files, once the review is over and nothing in them will change. Every
   .py file in this folder needs a row. Then rename the file to PRESPEC.md and run every test again.
7. PRESPEC.sha256: one line, the LF SHA-256 of PRESPEC.md, two spaces, PRESPEC.md, two spaces and the UTC time.
8. Commit this folder and .gitignore together. Then timestamp PRESPEC.md and commit its receipt, PRESPEC.md.ots.
9. approvals.json: a line for each of the yes's two conditions, with its date and commit. The K-judge line names the
   commit with that analysis's output. The other names step 8's first commit. Commit it. The launcher reads this file
   at HEAD, and it isn't in 2.10, so this changes nothing that's frozen.
10. Read OSF's public record: the registration must still be there. Then the dry run, then the launch. Both take
    --commit with the commit of step 9 or any later one that leaves the bound files alone.

## 12. Moving to another pool

Only before the freeze. After it, a new pool needs a new plan. Two files hold the pool's hash, its order seed or its
walk: screen_job.py and the plan. The tests in section 9 fail until they agree with each other and with the pool file.

1. Stage 1b passes on the new file. Take its LF SHA-256 and write it over experiments/j5_task_pool/j5_tasks.py, with
   its records. The tests read that folder first, and J5_POOL_DIR only when it holds no j5_tasks.py. The new file
   gets its own commit and its own timestamp, so 2.11's rows for the pool take the new ones.
2. screen_job.py: POOL_SHA256, and the comment above it, which gives the revision and its date.
3. PRESPEC_DRAFT.md, 2.1: the pinned row's status becomes "superseded, DATE", and a new row gets the new hash and
   "pinned". The point on what stage 1b matched gets a line on what was replaced.
4. The same file, 2.6: the ORDER_SEED line and the walk block. The command under this list prints both.
5. The same file, 2.4: the references over 255 bytes, if the new tasks change them. The test prints the right names
   and sizes when the plan's are wrong.
6. Run every test, with test_labels_on_every_reference_and_stub this time, since the references changed. Then review
   again. Nothing else changes: the bake, the launcher, eligibility.py and the tests take the hash from screen_job.py
   and work the seed and the walk out, and COST.md's counts stay the same.

Step 4's command, run from this folder with the new file and its hash:

```sh
python -B - POOL_FILE NEW_SHA256 <<'PY'
import sys; sys.path.insert(0, "."); import eligibility as E
f, h = sys.argv[1:]; s = E.proposed_order_seed(h); w = E.walk_order(E.pool_names(f, h), s); print("ORDER_SEED =", s)
for i in range(0, 48, 4): print("%5s  %s" % ("%d-%d" % (i + 1, i + 4), ", ".join(w[i:i + 4])))
PY
```

## 13. Changes

2026-12-22, after the review:

- The pool pin moved from revision 2 to revision 4, and bake_screen.py's copy of it is gone. screen_job.py's changes
  are the pin, its comment and one docstring line. Its labelling code is as it was.
- The launcher: the instance runs no job when its shutdown timer can't be set. --status warns 15 min after the launch
  if S3 has no status, prints the command that ends the instance while one is up, prints EC2's reason for an end, and
  clears a note left by a --submit that died after its record was final. The settling hour runs from the last call's
  end when that's later than the record. The launch record is written before the uploads, so a job file in S3 with no
  record is refused. A held lock file is tried again. A second --collect after EC2 forgets the instance works, and
  the run's exit code comes from the status file it downloaded. The yes's conditions need a commit that shows them.
- eligibility.py: the first batch's walk must be the plan's table; a file that isn't JSON, or has the wrong shape, is
  refused with a reason; below_minimum is new.
- The plan: the rule for under 10 tasks, the second batch's blindness, a result with a nonzero exit code, the case
  with no timer, what counts as the launch, what the instance installs, J5's registration on OSF before this freeze,
  and J5's hashes and the registration at the freeze.

2026-12-22, the change to 20 tasks:

- eligibility.py: 20 primaries and no reserves (N_RESERVE and the record's reserves are gone; short_by is new). The
  walk's seed always comes from the pool hash, so --order-seed is optional and only a cross-check. --first runs the
  second batch and writes the combined record. combine() takes exactly one checked record of each batch, and refuses
  if the first batch already gave 20. --seeds and --n-candidates are gone: the batch fixes both.
- The plan: 20 tasks, the new seed blocks, one table for the pool's revisions, the accelerate reading, the file
  listing, the author's question and answer, the launcher as built, and a freeze record (2.11).
- tests: the one-pin tests, the 20-task and second-batch tests, and the frozen-plan check.
- COST.md: the second batch, the listing, and J5's figures, which now match.

2026-12-21, the fix round:

- eligibility.py began to refuse a result whose maxtok, policy, policy revision, sampling values or dtypes aren't the
  screen's, and, on the command line, one whose candidates aren't the pool file's order or whose template_sha256 isn't
  the frozen one.
- screen_job.py: docstring wording on the seed and a note on the extraction filter. No behaviour changed.
- The plan and these notes were rewritten to match the code: the pool's revision 2, check (v) as a stop gate.
