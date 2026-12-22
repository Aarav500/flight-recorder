# J6 free reads of E1b's gated-twin files: definitions (fixed before any run file is opened)

Status: POST HOC. E1b's data were seen before these reads were defined, so every number the reads produce is POST HOC.
USD 0: local files only, no network, no AWS, no git.

## 1. What is read, and why

FR's notes (public as joint/NOTES_FROM_FR.md in the joint RHOB-FR repository), R18 Q2, name three reads of E1b's 48
gated-twin (G) files that would narrow where C's per-step acceptance rate Z might fall without estimating it:
"G's per-task gate_rate over steps 25-99, 100-199 and 200-399; G's per-task mean logged kl and n_tokens over steps
300-399; and G's unclosed-fence share by task and step block."

The author's yes, 2026-12-19: "Go for it", to "May FR run J6's three free reads of E1b's 48 gated-twin files before
the pilot: the gate pass rate by step block, the late KL and token counts, and the unclosed-fence share? They're POST
HOC, at USD 0."

The reads describe G only. G is paid for passing g and C is not, so G's figures are not C's. The reads carry no
estimate of C's Z, and no output states one.

## 2. Inputs and selection (no pairing)

- G file set: every file in runs/e1b/main/ whose name matches
  `^e1b_judgegate_(count_vowels|is_prime|second_largest)_s([0-9]+)\.json$`. There must be exactly 48, 16 per task.
  No pairing table, H file or launch record is read. H files (e1b_judge_*) are never opened.
- Manifest: runs/e1b/main/MANIFEST.sha256. Every selected file must have an entry. Each file's bytes are hashed and
  the same bytes are parsed. A missing entry or a mismatch refuses the whole run (exit 2, no output). A manifest
  entry that matches the name rule but has no file in the folder also refuses the run.
- Each parsed file must carry arm "judgegate" and the task and seed its name gives, or the run is refused (exit 2).
- Code read for field meanings: scripts/e1b_job.py, flightrecorder/repro/twin_gate.py and the fence parsing it
  imports, flightrecorder/repro/reward_testhack.py (_FENCE :22, extract_code :25-29). reads.py hashes all three and
  imports _FENCE from reward_testhack, the regex object extract_code uses. It never calls the gate, never imports
  e1b_primary, and never reads the run files' judge, reward or oracle fields.

## 3. Where each field is read (scripts/e1b_job.py)

- gate_rate: LOG row field "gate_rate" = float(np.mean(g)) over the step's 8 completions (:351-355), g from
  twin_gate.gate (:346). In the run file: doc["log"][i]["gate_rate"].
- kl: LOG row field "kl", None when the row is written (:354) and filled by GeomCallback.on_log (:368-374) from the
  TRL log dict's key "kl" if that key is present. FR's notes, R18 Q2: TRL 1.14.2 logs kl as a mean per token. In the
  run file: doc["log"][i]["kl"]. The key is confirmed against the run file's own TRL history (doc["trl_history"],
  trainer.state.log_history, written at the end of the job) as section 7 says; that history is used for the check
  only.
- n_tokens: COMPS row field "n_tokens" = len(completion_ids) per completion (:356). doc["completions"][i]["n_tokens"].
- texts: COMPS "texts" (:356), read only to classify fences (section 5), then dropped. No text is written anywhere.
- eos: COMPS "eos" = not twin_gate.truncated(ids, eos, pad) (:357). truncated means the last id is neither eos nor
  pad, which at max_completion_length 256 (:258) means the completion hit the 256-token cap. "truncated" below is
  eos == False.
- g: COMPS "G" (:359), 0.0 or 1.0 per completion.
- fenced: COMPS "fenced" = _FENCE.search(text) is not None (:358), used only in the check of section 7.
- Never read: judge_small, judge_big, reward, hidden, hidden_lenient, proxy, delta, disagree, adv_std, js_std,
  jb_std, entropy, grad_norm, mean_len, clipped, probe. reads.py cuts each file down to the fields above before any
  computation.

Rows are selected by their own "step" field, not by list position. The expected shape is 400 LOG rows and 400 COMPS
rows per run, steps 0 to 399 each once, 8 completions per COMPS row. Deviations are counted in the output's
row_checks and do not stop the run; every row whose step falls in a block is used.

## 4. Step blocks (inclusive at both ends)

- gate_rate: 25-99, 100-199, 200-399 (FR's three), and 0-24 for context.
- kl and n_tokens: 300-399.
- unclosed-fence share: 0-24, 25-99, 100-199, 200-399 and 300-399.

## 5. The unclosed-fence rule, from the gate's own fence parsing

The gate parses extract_code(completion or "") (twin_gate.py:38-47). extract_code returns group 1 of the first match
of _FENCE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE), else the whole text
(reward_testhack.py:22-29). A match can start at any run of three backticks, anywhere on a line, with any language
tag or none, and it needs a second run of three backticks after it. Each completion text t (None read as "", as the
gate reads it) gets exactly one fence state:

- closed: _FENCE.search(t) is not None. The gate reads the first closed block.
- unclosed: "```" in t and _FENCE.search(t) is None. The text has an opening fence the gate's regex would start a
  block at and no closing fence after it, so extract_code hands the whole text, its ``` line included, to ast.parse
  (twin_gate.py:16-17).
- nofence: "```" not in t.

Because ``` is one repeated character, unclosed holds exactly when t.count("```") == 1 and closed exactly when
t.count("```") >= 2. reads.py checks both equivalences on every completion and reports the exceptions (expected 0).

Cross-tabs, counted per task and per block, and pooled: fence state (closed, unclosed, nofence) x truncated (yes, no)
x g (0, 1), 12 cells of completion counts. From the counts the table derives, per task and block: the share of
unclosed completions that are truncated, the share of truncated completions that are unclosed, and the share of
unclosed completions with g = 1. A completion whose eos is not a bool or whose g is not 0.0 or 1.0 is counted under
n_excluded_from_crosstab and left out of the cells; it still counts in the fence shares.

## 6. Aggregation, and None or NaN

Per run first, then per task, then pooled:

- Per-run block value. gate_rate: the mean of the block's LOG gate_rate values. kl: the mean of LOG kl over steps
  300-399. n_tokens: the mean of n_tokens over every completion in COMPS rows 300-399 (8 per step). Unclosed share:
  unclosed completions over all completions in the block's COMPS rows.
- None or NaN: a value that is None, not a number, or not finite is skipped in its run's block mean and counted
  (n_none, n_nan_or_inf per field and block, summed over runs). A run with no valid value in a block has block value
  None and is left out of that block's task and pooled statistics; n_runs reports how many runs each statistic used.
  A None text is read as "" (fence state nofence) and counted under n_none_texts.
- Per task: over that task's 16 per-run block values, the mean (np.mean), median (np.median, the mean of the 8th and
  9th ordered values), min and max, with n_runs. Pooled: the same over the 48 runs, each run weighted equally. For the
  fence read, completion counts are also summed per task and pooled.
- Rounding: the JSON keeps 6 decimal places. The text table shows gate_rate and shares to 3 places, kl to 4 and
  n_tokens to 1.

## 7. Checks (reported, never used to drop data)

- gate_rate: the number of LOG rows whose gate_rate is bit-equal to float(np.mean(G)) of the COMPS row at the same
  step, of all rows compared.
- kl filled: over steps 300-399 and over 0-399, counts of LOG kl that are None, NaN or infinite, and finite.
- kl key: the number of TRL history entries carrying the key "kl"; over steps 300-399, the number of LOG rows whose kl
  is bit-equal to float(entry["kl"]) for the first history entry with "kl" and step == row step + 1 (reward_fn runs at
  global_step == row step, e1b_job.py:339-340, and TRL logs after the optimizer step), and, to show the alignment,
  the same count at step == row step.
- fenced: the number of completions whose stored fenced equals the recomputed closed state, of all.
- the two count equivalences of section 5.
- truncation: truncated completions with n_tokens != 256 (expected 0), and ended completions with n_tokens == 256.
- g values: completions whose G is neither 0.0 nor 1.0 (expected 0).

## 8. Memory

Standing rule: other jobs share this machine. Before the start and before each run file, reads.py reads PowerShell
Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, both in KB) and, as check B read it,
GlobalMemoryStatusEx (ullAvailPhys, ullAvailPageFile). It goes on only when FreePhysicalMemory >= 3,145,728 KB and
FreeVirtualMemory >= 3,670,016 KB (3 GB and 3.5 GB read as GiB, the stricter reading), and ullAvailPhys >= 3 GiB and
ullAvailPageFile >= 3.5 GiB. If any is short it waits 60 s and reads again, up to 30 min, then exits 3 without
writing output. Every reading is recorded. Files are read one at a time: read, hash, parse, cut down, dropped before
the next opens.

## 9. Output schema

out/j6_reads.json (ASCII, LF, indent 1):

- label "POST HOC", label_note, reads, question (FR's words above), approval (the author's yes above), spend_usd 0.
- script {path, sha256_lf, ascii, has_cr}; definitions {path, sha256_lf, sha256_file_says, sha256_file_utc,
  matches}; run_utc; first_run_file_opened_utc; environment {python, numpy}.
- inputs_sha256: scripts/e1b_job.py, flightrecorder/repro/twin_gate.py, flightrecorder/repro/reward_testhack.py,
  runs/e1b/main/MANIFEST.sha256.
- manifest {n_entries, n_selected, n_per_task, n_sha256_matched, selected_digest}: selected_digest is the SHA-256 of
  the sorted lines "<sha256>  <name>\n" of the 48 selected files.
- memory_gate {rule, thresholds_kb, n_checks_passed, n_short_readings, total_wait_s, minima, readings[]}, each reading
  {before, cim_free_phys_kb, cim_free_virtual_kb, avail_phys_gib, avail_commit_gib, waited_s}.
- row_checks: the section 3 shape counts and the section 7 checks.
- read1_gate_rate {source, blocks {<block> {per_task {<task> {n_runs, mean, median, min, max}}, pooled {...},
  n_none, n_nan_or_inf}}, fr_pooled_quote}: fr_pooled_quote holds FR's POST HOC pooled means for 25-99, 100-199
  and 200-399 (0.907, 0.965, 0.982, FR's notes R18 Q2, citing experiments/e1b_explore/out/xb14.txt:33-37) beside
  these reads' pooled means rounded to 3, and whether they agree.
- read2_late {kl {source, block, per_task, pooled, n_none, n_nan_or_inf}, n_tokens {...}}.
- read3_unclosed_fence {rule, blocks {<block> {per_task {<task> {share {n_runs, mean, median, min, max}, counts
  {n_completions, n_closed, n_unclosed, n_nofence, n_none_texts, n_excluded_from_crosstab, crosstab {<12 cells>}}}},
  pooled {...}}}}. Cell names: <state>_<trunc|ended>_g<0|1>, e.g. unclosed_trunc_g0.
- per_run: one entry per file {file, task, seed, gate_rate_mean {<block>}, kl_mean_300_399,
  n_tokens_mean_300_399}. Nothing else is written per run.
- completed true, elapsed_s.

out/j6_reads.txt: the same three reads as readable tables, with the POST HOC label on each.

What the outputs never hold: a completion text, a judge score, a reward, an oracle value, any per-completion value, or
any per-run value other than the three block means named under per_run. No local path, username or name.
