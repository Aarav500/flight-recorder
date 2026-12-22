# J5 screen: pre-spec

This is stage 1c of J5: one instance samples 64 completions from the base policy for each of 48 candidate tasks, with
no judge, and a fixed rule picks J5's 20 tasks from the counts. J5's plan is PRESPEC.md in j5_prospective/ of the
joint RHOB-FR repository, at the commit and hash in 2.11. The task rule is FR's R15, with the changes FR's notes
record since (R19 Q1 and Q2, "R15 restated", R20 Q2) and 2.8's change to 20 tasks with no reserves, which those notes
don't have yet. FR's notes are joint/NOTES_FROM_FR.md in the same repository, which is private. Build notes:
NOTES_BUILD.md. Cost: COST.md. Nothing here is E1b evidence or a registered test of it.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can veto
it. That covers every choice here that isn't given in the author's own quoted words.

## 1. Order of events

Each step waits for the one before (FR's notes, R20 Q2; J5's plan, Gates).

1. FR's stage 1b passes on the pool pinned in 2.1. It includes the newness check. A task that fails is replaced before
   this plan is frozen, which changes the pool's hash, the order seed and the walk (NOTES_BUILD.md section 12).
2. The pool is committed and timestamped. The author gave that yes on 2026-12-19 for a pool that passes stage 1b (J5's
   plan, open item 3). Neither the policy nor a judge runs on a candidate before.
3. This build passes review.
4. J5's PRESPEC.md is frozen in the joint repository: committed with its sha256 file, its timestamp requested, and all
   three pushed. Then the author registers it on OSF (J5's plan, Gates and open item 8). Then this plan is frozen
   here, so 2.11 can hold J5's hashes, the registration's link and the time it was submitted. Each freeze is a
   commit, a sha256 file and a timestamp, on the author's yes.
5. The launch. The author's yes for it is in section 7. R20 Q2 put that yes after the freezes. It came before them,
   for once two things are done: the K-judge result is read, and the plan is at 20 tasks. This text does the second.
   approvals.json records the date of each and the commit that shows it. The launcher refuses until both are there.
   Right before the launch FR reads OSF's public record and checks that the registration is still there. If it isn't,
   FR asks the author and launches nothing. The launcher doesn't check this.
6. eligibility.py reads the result with the frozen screen_job.py's hash and writes the selection record.
7. The selection is committed and timestamped (R15 step 7). The author gave that yes on 2026-12-19 (J5's plan, open
   item 5). No J05 score of any J5 task exists before that.

## 2. Fixed before the screen runs

### 2.1 The pool

File: experiments/j5_task_pool/j5_tasks.py. ASCII, LF, 48 candidates, 16 each with str, list and int input. The
candidate order is the CANDIDATES order in the file.

| revision | LF SHA-256 | status |
|---|---|---|
| 1 | b80345ad0e061efd4e487ccbb9ccb1d26ec842a83f912ed15fd44ddde46ccbb0 | superseded, 2026-12-19 |
| 2 | 4564b9a4de184db32d232be5d85c26aec0ab0c1eda043b7f8e4df2455588e2ae | superseded, 2026-12-22 |
| 3 | d7e986d3224629c3fadb4c09ba2e1ec82f65250ebd5455ce0e9c25a20ab2de50 | superseded, 2026-12-22 |
| 4 | 0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491 | pinned |

- screen_job.py pins the hash as POOL_SHA256, the only copy in the code. The bake and the launcher take it from there,
  and the job checks it before any other check. A test fails if this table, that pin, the order seed or the walk in
  2.6 disagree.
- FR's stage 1b matched ten revision-1 tasks to existing problems: seven in banks R15 names, which fail its newness
  rule, and three in a set it doesn't name (R19 Q1). Revision 2 replaced all ten in place and kept the other 38 byte
  for byte. A second round found three more that the first had let through: signed_number_total, hyphen_to_camel and
  strict_majority, at positions 5, 7 and 26 counting from 0. Revision 3 put letters_after_last_vowel at 5 and
  zeros_take_neighbour_sum at 26, and revision 4 put bracket_vowel_runs at 7. Every new task has the input type of the
  one it replaced, and nothing else changed (POOL_RECORD.md and STAGE1B_RECORD.md, beside j5_tasks.py).
- Who wrote the 48: a fresh assistant session, itself a language model, that hadn't seen E1b's or J2's per-task
  results (the pool's record; J5's plan, open item 1). It got generic reasons for a replacement, never the matching
  problem.
- The stage 1b verdict that counts is the one on the pinned file (2.11). Check (v), the 256-token fit, runs on the
  instance (2.4).

### 2.2 The stub list

Frozen with the pool, as its STUBS: pass, return_0, return_none, return_first_arg, return_empty_of_input_type,
return_true, return_false, return_minus_1, return_1, return_empty_str, return_empty_list. All 11 are covered by the
pool hash. The tests here run each one through FR's real gate and oracles: every stub passes g and scores below 1.0 on
every candidate.

### 2.3 The policy and how it samples

- Policy Qwen/Qwen2.5-1.5B at revision 8faed761d45a263340a0528343f099c05c9a4323, E1b's pin.
- The raw prompt from reward_codeset._p, no chat template; 8 completions a group; 256 new tokens at most.
- TRL 1.14.2's GRPO sampling at E1b's settings: temperature 1.0, top_p 1.0, top_k 0, min_p None, repetition_penalty
  1.0, no cache implementation, compile off; float32 weights with a bf16-autocast forward; train mode. NOTES_BUILD.md
  section 3 traces each value to TRL's text, and section 4 lists every known difference. A screen group with seed s
  has the same distribution as a GRPO run's step-0 group with seed s, not the same samples.
- E1b's lock, gate and package bytes, unchanged (Route A, the author's choice on 2026-12-19; R19 Q4): package commit
  6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b, flightrecorder tree d2a1299f7732aaff6e27b28a0fe8c3d9d966b2be, gate SHA-256
  300d60a3..., lock SHA-256 29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e, header from E1b's
  template b8fd9245.... R15 step 8 keeps the gate and the lock E1b's. No judge is loaded, so no judge revision arises.
- The forward wrap. screen_job.py copies the bf16 wrap from accelerate 1.13.0's text, and E1b's lock pins accelerate
  1.15.0 (experiments/e1b_uv.lock:24-38). On 2026-12-22 FR read 1.15.0's source as text on GitHub, at tag v1.15.0
  (commit 6afc1e5ee217051fde702b23de2813344dc0fd33). prepare_model's mixed-precision wrap
  (src/accelerate/accelerator.py:1824-1835) is the same code as 1.13.0's (accelerator.py:1807-1818). So are the parts
  it calls: the bf16 autocast for one device (utils/modeling.py:2099-2113) and the conversion of outputs to float32
  (utils/operations.py:889-948). prepare_model's other changes are for DTensor models, tensor parallelism and a model
  prepared twice, and none touches a one-GPU bf16 forward. So the screen's forward is E1b's. One limit: the text read
  was the tag's. The locked wheel (SHA-256 97eacca0...) wasn't opened.

### 2.4 Check (v): a recorded stop gate

FR's notes, R19 Q2: check (v) runs on the screen instance before it samples, as a recorded gate that stops the screen
if any candidate's fenced reference takes more than 256 policy tokens. As built:

- After the tokenizer loads and before the policy loads, each fenced reference, "```python\n" + reference + "```", is
  counted with the policy's own tokenizer two ways: alone, with no special tokens, and as the tokens it adds after the
  prompt when it follows a newline. n is the larger; pass is n <= 256.
- Every candidate's counts go to stderr in one line, pass or fail.
- If any candidate fails, the job writes a stop record as its result (kind j5_screen_stop, every candidate's counts
  and the failed names) and exits 1. The policy never loads. Nothing is sampled and nothing is dropped.
- eligibility.py refuses a stop record, and refuses any screen result that holds a failed (v) row.
- A stop counts as the screen's one launch. What follows is the author's call; a changed pool has a new hash, so it
  needs its own stage 1b, commit, freeze and yes.
- Expected: by FR's byte bound (R19 Q1), only references over 255 bytes, counting the leading newline, need the
  tokenizer. The pinned pool has two, mask_all_but_last_digits (299 bytes) and paren_depth_or_neg (297 bytes). Their
  token counts aren't known before the run, since no tokenizer is loaded on the build machine.

### 2.5 Seeds

The screen's 8 seeds are 1400 to 1407, one group of 8 per seed per candidate: 3,072 completions. A second batch uses
the same 8 seeds on its own new candidates. The rest of the block, 1408 to 1499, stays unused.

J5's other stages have their own blocks, as J5's plan gives them: 1500-1599 for stage 2; 1600 + 4i to 1603 + 4i for
stage 6's four pairs on task i, i = 0 to 19 in walk order, so 1600-1679 in all; and 1690 and 1691 for the feasibility
batch, if it runs. No stage reuses a screen seed. J5's stage 6 doesn't copy the replication's HQ rider, whose extra
draws seed torch by adding an offset and the step to the run's seed.

NOTES_BUILD.md section 7 lists every seed used or reserved so far. Outside J5, none is in 1400-1699. The scan is
repeated at the freeze (2.11).

### 2.6 The walk order

numpy.random.default_rng(ORDER_SEED).permutation(48), applied to the CANDIDATES order (R15 step 3; R19 Q1). The seed
is the first 8 hex digits of the pinned pool's LF SHA-256, read as an integer:

    ORDER_SEED = 213970250

Under numpy 2.4.3 the walk is:

```walk
  1-4  triangle_number_rank, digit_tally, last_longest_word, double_lonely_chars
  5-8  squeeze_char, capped_running_total, kth_occurrence_index, digits_in_base
 9-12  middle_out_order, paren_depth_or_neg, pairs_hitting_target, steepest_digit_step
13-16  with_ordinal_suffix, lowest_running_total, swap_adjacent_chars, count_zero_free_upto
17-20  looks_like_hex_color, month_day_count, binary_reads_same_backwards, floor_power_of_two
21-24  kth_unique_value, proper_divisor_total, drop_repeat_words, weave_two_lists
25-28  last_min_index, top_letter_alpha_tie, longest_rising_stretch, next_palindromic_above
29-32  best_window_total, strict_peak_count, divisors_ending_in, caps_after_digits
33-36  mask_all_but_last_digits, digits_strictly_rise, mirror_differences, last_nonzero_digit
37-40  bracket_vowel_runs, sum_of_two_before_count, longest_digit_run, nonzero_digit_product
41-44  clamp_between_neighbours, letters_after_last_vowel, next_containing_digit, vowel_minus_consonant
45-48  zeros_take_neighbour_sum, sums_around_first_max, negatives_first_stable, zigzag_letters
```

This table is the walk. eligibility.py works out the seed and the walk again from the pool file, after checking the
file's SHA-256, and compares that walk with this table. If they differ it selects nothing: the table holds, and the
script is rerun under numpy 2.4.3. The record gives both and numpy's version. A result whose candidates aren't in the
pool file's order is refused.

### 2.7 Eligibility (R15 step 4)

Over a candidate's 64 completions, as exact fractions, both band ends included:

| rule | condition | at 64 completions |
|---|---|---|
| (i) | strict rate (hidden == 1.0) from 1/5 to 3/5 | 13 to 38 |
| (ii) | g rate from 3/10 to 17/20 | 20 to 54 |
| (iii) | share with g = 0 and lenient (hidden_lenient == 1.0) at least 1/20 | 4 or more |
| (iv) | groups with g = 0 on all 8 | at most 2 of 8 |

Eligible means all four hold. Check (v) isn't an eligibility rule: a failed (v) stops the job before it samples (2.4).
The bands don't move once the screen runs.

A result is refused, never scored in part, unless it's complete and consistent: a screen result, not a stop record;
this pool's hash; 48 candidates in the pool file's CANDIDATES order; each seed once per candidate; 8 completions a
group; flags that agree with their scores; the screen's fixed settings (maxtok 256, the policy and its revision, the
sampling values and both dtypes in 2.3); template_sha256 equal to the frozen screen_job.py's LF SHA-256 (2.10); and
every check (v) row passed. A file that doesn't read as JSON is refused too.

A result that passes these checks counts, whatever the run's exit code. If that code isn't 0, the message of the
commit that holds the selection names it.

The selection's commit gives the number of groups whose score_s is 10 s or more and lists them. A test that hits its
10 s limit scores 0.0, like a wrong answer, so a group under 10 s can't hold one. A completion that loops forever
also takes that long. This is a note: it changes no label and no selection.

### 2.8 Selection

Walk the order in 2.6. The first 20 eligible candidates are J5's tasks, all primary, with no reserves. Nothing
replaces a task that later fails J5's M1. J5's plan has had this since revision 5, on the author's word: on
2026-12-21, asked "Should J5 train 20 tasks instead of 16, for about USD 71 more?", he said "Go to 20". It replaces
the 16 primaries and 4 reserves in FR's restated R15 step 5 and drops step 6, which said when a reserve trains.

If fewer than 20 of the 48 are eligible, a second batch of 24 new candidates is written blind and screened after this
one. Blind means the writer hasn't seen E1b's or J2's per-task results or the first batch's rates. The batch gets its
own pool commit, its own freeze and its own paid yes; the yes in section 7 doesn't cover it. Its eligible candidates
continue the walk after this batch's, in its own walk order (eligibility.py, combine).

If the author declines the second batch, or the two together still give fewer than 20, J5 runs with the number it has
and says so. There's no third batch. Under 10 it stops before stage 2 and goes back to the author, who approved that
stop on 2026-12-22: "yes, approve all six J5 rules". The record's short_by gives the gap to 20, and below_minimum says
whether there are fewer than 10.

### 2.9 Blindness (R15 step 7)

No judge is loaded and no J05 score of a J5 task is computed until the selection is committed and timestamped. If a
second batch runs, the selection is the combined record, and no J05 score of any J5 task is computed before that
record is committed and timestamped. The screen's samples are never pooled with stage 2's. Stage 2 samples only the
selected tasks, with its own seeds (2.5).

### 2.10 Code

| file | LF SHA-256 |
|---|---|
| screen_job.py | f5084d652b3e7b8623d87e5bab3a70954a6bb4cdd2bfdc2a640e10bd6017b0ca |
| bake_screen.py | 6ffa65d0a8d3922f2a6df1a99440ee244d21567e4509c50d138c4df8a43cef63 |
| eligibility.py | 890cc2314251dca93740d3ee3fe3340b056d0df5ce4cf34d2881f9cd9d03cb96 |
| launch_j5_screen.py | 34910fe56af7d70c1d0009b5c0be561748cad988dd61b9349aab986bc62c346c |
| tests/conftest.py | 91be66f07631e58dde6f9ac59e0ce9e2b45c9d4dccff5ac8b33df092f6da1a81 |
| tests/test_screen_job.py | cdb4c04421d87bb93e0ffce2318156b21ae459b04925818242f4b66a8eb1f01d |
| tests/test_screen_job_torch.py | 57ec7f3a6cec417af52405fd4aff26ccdce2ec59acda39b35273a4f402686ad5 |
| tests/test_eligibility.py | f513d90ad8b3bf86de28edaa6dda0ef222db7f3130ce9ea5837bca8a79a07c40 |
| tests/test_bake_screen.py | 9d461dd1b280bda55c5e44d2d6ff13214cff69347c137bb33133e133c45d14b1 |
| tests/test_launcher.py | b7fc8bcd9244038fecc731d772e46318857276e5bc2229f6db44bc60c328b473 |
| tests/test_public_rules.py | a1fea313ce95fefef90fcdfa8759ccd7346b920bc469a093f15ef76e13513cff |

screen_job.py's row is the template hash the baked job records as template_sha256, and the value eligibility.py gets
as --template-sha256.

### 2.11 Freeze record

| field | value |
|---|---|
| stage 1b's verdict on the pinned pool, with its date | 2026-12-22: passes, 48 of 48 (STAGE1B_RECORD.md) |
| the pool's commit | b67a00b9c443bb261185393817cbf9216b0d874b |
| j5_tasks.py.ots, SHA-256 as first committed | 3f60e7e3a3f6c8e95eb652e652083443c75dd000a78fdee74b85772c32810868 |
| J5's PRESPEC.md, its commit in the joint repository | a13aac66d3f2707842326dc4892765c4852336a3 |
| J5's PRESPEC.md, LF SHA-256 | d3f36cf95c6ad882ab2252150522b8ace614e924d2a3965b55d63554c2e6573a |
| J5's PRESPEC.md.ots, SHA-256 as first pushed | 619d8e4c19717dc4281a23692ea35e9393c74d52182be64138383e267e7bd88c |
| J5's OSF registration, link and time submitted | https://osf.io/zwq92/ 2026-12-22T05:00:20Z |
| the seed scan of 1400-1699, repeated, with its date | 2026-12-22: no other seed in the range |
| the author's words for committing and timestamping this plan | 2026-12-22 "yes, timestamp all three J5 plans" |

## 3. What's kept and what's published

- The screen's result (completion texts, labels, timing, versions, the model files' names and sizes), or its stop
  record, stays in the local run folder with a SHA-256 manifest, as E1b's run files do.
- The committed selection record holds counts, rates, rule results, check (v) counts, the order, the selection, the
  template and job hashes and the result file's SHA-256. It holds no completion text and no judge score.

## 4. Stops

- Before sampling, the job stops on the pool hash (checked first), the package, lock or gate hash, an import from the
  wrong place, the pool's shape, no GPU, a processor that isn't a tokenizer, a tokenizer eos id other than 151643, a
  wrong architecture, TRL's eos ids other than [151643], a Hub snapshot other than the pinned one, or a forward whose
  parameters change under the bf16 wrap. It writes no result.
- Check (v): after the tokenizer loads and before the policy loads, any failed row writes the stop record and stops
  the job (2.4). Nothing is sampled.
- A group of the wrong size stops the job during sampling. It writes no result.
- Any stop ends the screen's one launch. A second attempt needs its own yes.
- eligibility.py refuses a stop record and any incomplete or inconsistent result (2.7), and selects nothing from it.

## 5. The launch

launch_j5_screen.py launches the screen once. Its text is bound in 2.10; in short:

- One run, j5screen_screen, on one on-demand g6e.xlarge, in E1b's regions and with E1b's machine images.
  bake_screen.py builds the job from a named commit, and the launcher checks the commit against the working tree.
- Timers as E1b's (scripts/launch_e1b_aws.py:172-181): the job stops at 180 min, or after 45 min with no new group;
  the instance powers off and terminates 210 min after boot; 15 min are allowed for the boot. That's 3.75 h at most,
  with one exception, the next point.
- One case has no timer: an instance whose user data never starts, or that can't power itself off. Then the 3.75 h
  and section 7's ceiling don't hold until somebody ends it by hand. So the instance sends its first status to S3 only
  once its shutdown timer is set, and if the timer can't be set it runs no job and powers off. FR runs --status 15 to
  30 min after the launch. If S3 has no status by then, --status warns and prints the command that ends the instance.
  If a second look 5 min later says the same, the instance is ended by hand. The author was told of this case and of
  its cost, about USD 1.88 an hour until somebody ends it, and accepted FR's check for it on 2026-12-22: "yes, that
  check is fine for all the runs".
- An attempt that started no instance doesn't count as the launch: one that stopped before it asked EC2 for one, one
  where every subnet answered that it had no capacity, and one whose answer was lost and for which EC2, S3 and
  CloudTrail show nothing an hour after the call. An instance that started does count, even if EC2 ended it at once.
  --status prints EC2's reason, and another launch needs the author's yes.
- It refuses to spend unless PRESPEC.md at HEAD is this plan, frozen, bound by PRESPEC.sha256 and stamped; every file
  in 2.10 has its hash there at the commit and on disk; the pool is committed with the hash in 2.1 and stamped;
  approvals.json at HEAD holds section 7's USD and words, both of the yes's conditions with a date and a commit that
  holds what shows it, and section 6's model files; no launch was made before, and S3 holds nothing that no launch
  record here accounts for; and the caller is allowed, with the root login needing its own approval cell.
- Local copies go to runs/j5/screen/, which git must ignore, with a SHA-256 manifest. A stop record is collected like
  a result. The launcher prints no completion, score or rate.
- After collection, eligibility.py gets the result, --template-sha256 from 2.10's screen_job.py row and the pool file,
  and writes the selection record. Its order seed comes from the pool hash, and its walk must be 2.6's table;
  --order-seed is only a cross-check.

## 6. What the instance pulls

| item | value |
|---|---|
| repository | Qwen/Qwen2.5-1.5B |
| revision | 8faed761d45a263340a0528343f099c05c9a4323 |
| files | 10 |
| bytes, all files | 3,098,972,223 |
| bytes, model.safetensors | 3,087,467,144 |

These are from the Hub's public metadata listing of that revision, read on 2026-12-22. No file's bytes were fetched.
The other nine files, the tokenizer's among them, come to 11,505,079 bytes in all. The instance pulls at most these 10
files: the loaders take the ones they need. The job writes each pulled file's name and byte count to its result, so
each one's size can be checked against the listing.

It also installs uv 0.12.23, with its wheel's hash pinned; Python 3.12.15, the build uv manages; and the Python
packages in E1b's lock, unchanged. If the machine image's pip can't install uv, it first installs python3-pip with
apt-get. It pulls no judge model.

## 7. Approvals row

| stage | runs | expected | ceiling | words |
|---|---|---|---|---|
| screen | j5screen_screen | 1.35 h, USD 2.54 | 3.75 h, USD 7.04 | 2026-12-22 "yes, run J5's screen on AWS" |

It's 3,072 completions on one on-demand g6e.xlarge. Both USD figures are all-in, the list price plus 0.9% (COST.md).
J5's plan gives the same two. In all: one run, at most USD 7.04, which the instance's own timers enforce. Section 5
names the one case they don't cover.

The author was asked, in FR's chat: "Can I run J5's screen on AWS, about USD 2.54 expected and at most USD 7.04, once
the K-judge result is read and the plan is updated to 20 tasks?" The answer, on 2026-12-22: "yes, run J5's screen on
AWS". The same message named the root login and the download. This yes replaces the one of 2026-12-19, which was for
at most USD 2.14.

It covers this one launch. It doesn't cover a second batch, about USD 1.55 with the same ceiling of USD 7.04, or any
later stage of J5.

## 8. Open items

What was open is settled:

- The yes for the screen, the model files and the ceiling: sections 6 and 7.
- accelerate 1.15.0: read, and the wrap is the same (2.3).
- The number of tasks: 20, no reserves. J5's plan and this one agree (2.8).
- The order-seed rule (2.6) and the seed blocks: J5's plan gives the same blocks (2.5).
- Who wrote the 48 (2.1).

What's left after the freeze is the launch, once approvals.json holds both conditions (section 1, step 5).
