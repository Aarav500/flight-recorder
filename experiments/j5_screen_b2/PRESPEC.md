# J5 screen, batch 2: pre-spec

The first batch's screen gave J5 fewer than 20 tasks. J5's rules allow one second batch of 24 new candidates, and this
is its plan. It follows experiments/j5_screen/PRESPEC.md, LF SHA-256
9a4db3c50c32f5a7026b8ec1a0453a80693b5dbbc3a561586d9b80258554a204, called the first plan here, except for the
differences in section 1. A section number this file doesn't have is the first plan's. NOTES_BUILD.md and COST.md are
in that plan's folder too. Nothing here is E1b evidence or a registered test of it.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers every choice here that isn't given in the author's own quoted words.

## 1. What differs, and what doesn't

What differs:

1. The pool: 24 new candidates in a file of their own, with its own hash, order seed and walk (2.1, 2.6). At the same
   8 seeds and 8 completions a group that's 192 groups and 1,536 completions.
2. The code: copies of the first plan's job, bake and launcher with a fixed list of changed lines (2.10).
3. The launch: its own run id, S3 prefix, local folder, lock and launch records, and one new condition in place of the
   first plan's two (5).
4. The cost and the yes. The launcher now also checks the question the yes answers and the days it can be from (7).
5. What refuses a wrong walk. For the first pool eligibility.py selects nothing when the walk isn't the plan's table.
   It can't do that for this pool, so the launcher does it, before the launch and on the combined record (2.6).
6. Check (v), the 256-token fit, is expected to pass for every candidate. The writer had to keep each fenced reference
   at 255 bytes or less, counting a leading newline, and by the first plan's byte bound (its 2.4) none of those can
   take more than 256 tokens. The check still runs on the instance, and still stops the screen if one does.

What doesn't: the policy and how it samples, the seeds 1400 to 1407, the stub list, the scoring, the four bands of
2.7, what gets a result refused, the machine, its timers, and what's kept and published. The bands are the difficulty
rule, and the writer got them as the first plan has them. Nothing about the first batch's outcome moved them.

What the first plan already fixed for this batch (its 2.8 and 2.9), said again:

- The first batch's eligible candidates come first, in their walk order. This batch's eligible candidates follow, in
  the walk order of 2.6. The first 20 over both are J5's tasks, all primary, with no reserves.
- There's no third batch. If the two together give fewer than 20, J5 runs with the number it has, as long as it's 10
  or more, and says so. Under 10 it stops before stage 2 and goes back to the author.
- If this batch runs, the selection is the combined record over both. No J05 score of any J5 task, from either batch,
  is computed before that record is committed and timestamped. Nothing from this screen is pooled with stage 2's
  samples.

What it left open is fixed here, before the screen runs. If this batch's screen gives no result that eligibility.py
accepts and no second attempt is approved, the first batch's committed record is the selection, with the same rules
for fewer than 20 and for under 10. Until it's settled which record is the selection, no J05 score of any J5 task is
computed.

A second attempt is possible only if eligibility.py accepts no result from this one. It uses the same pool, seeds and
bands. It needs its own yes from the author and an amended, timestamped plan, since this launcher refuses once an
instance has started. It's decided on why the run gave no accepted result, before anyone works out a pass rate from a
result that was refused. If check (v) stops the screen, there's no second attempt, since the pool has had its one
change (2.1), and the first batch's record is the selection.

The order of events. Each step waits for the one before, except that two things came early: the build's review and the
author's yes for the launch.

1. The writer finishes. FR checks all 30 tasks and fills any gap from the spares (2.1).
2. The pool is committed and timestamped, on the author's words for it (2.11).
3. The pool's hash goes into screen_job.py and 2.6. This build passed its review on 2026-12-22, with a made-up pool in
   place of this one.
4. The author's yes for the launch is in section 7. It came on 2026-12-22, before the 24 tasks were final, for a
   launch once they are. Without it nothing below happens.
5. This plan is frozen with the author's words in it, committed and timestamped.
6. Right before the launch FR reads OSF's public record and checks that J5's registration, the one in the first plan's
   2.11, is still there. If it isn't, FR asks the author and launches nothing. The launcher doesn't check this.
7. The screen runs once. eligibility.py writes the combined record, and launch_j5_screen.py --walk passes on it (2.6).
8. That record is committed and timestamped.

Neither the policy nor a judge runs on a candidate before the launch.

## 2. Fixed before the screen runs

### 2.1 The pool

File: experiments/j5_task_pool_b2/j5_tasks_b2.py. ASCII, LF, 24 candidates, 8 each with string, list and integer
input. The candidate order is the CANDIDATES order in the file. screen_job.py pins the file's hash as POOL_SHA256, the
only copy in the code.

**The writer is blind** in the first plan's sense (its 2.8): it hasn't seen E1b's or J2's per-task results, or the
first batch's rates. That rests on POOL_RECORD_B2.md, the writer's own list of what it opened and what it was shown,
and on 2.11's row for it. The writer is a fresh assistant session, itself a language model, and works in a folder of
its own. It was given a brief, copies of the four FR files that define a task and its checkers (reward_codeset.py,
reward_testhack.py, twin_gate.py and oracle_lenient.py), the list of names already used, with an input type where
there's one to give, two empty templates, one of them with the first pool's stub list, and a self-check script that
runs no model. The brief told it to open nothing outside that folder: no other repository or project folder, and no
memory, notes, handover, review or assessment files. It wasn't to read other sessions either. The brief said that
nobody had told it how the first batch did, on purpose, and not to find out, guess or adjust for it.

**Which spare goes where** was in the brief before anyone checked a task. The writer also makes 6 spares, 2 of each
input type. FR checks all 30 for newness and shape. A candidate that fails is replaced by the first spare of its
input type, in file order, that passed and isn't used yet. If two candidates of one type fail, the lower index gets
the first spare. The spare takes the failed task's index. If no spare of that type is left, the writer is asked for a
new one, and hears only "not new enough" or the shape rule it broke. Unused spares are dropped. The file changes at
most once for this, after all the verdicts are in, and the hash it then has sets the walk.

**The verdict that counts** is the one on the pinned file, 24 of 24, with the file's SHA-256 (2.11), since the one on
the 30 comes before any swap. It checks that each swapped-in task is byte for byte the spare that passed, at the
failed task's index, and that nothing else changed. Newness covers the first batch's 48 tasks too: what they do, not
only their names. The launcher refuses a pool that shares a name with the first one.

### 2.6 The walk order

numpy.random.default_rng(ORDER_SEED).permutation(24), applied to the CANDIDATES order. The seed is the first 8 hex
digits of the pool's LF SHA-256, read as an integer.

| item | value |
|---|---|
| the pool's LF SHA-256 | ca9d492cdba71ff82decedcd4effd2919062fd444f7f192c6b98b9d42bd036a8 |
| ORDER_SEED | 3399305516 |
| numpy, when the table was made | 2.4.3 |

```walk
  1-3  clear_lowest_set_bits, next_with_extra_set_bit, best_two_part_split
  4-6  number_word_repeats, shared_half_letters, record_high_indices
  7-9  pairwise_max_total, multiple_of_previous_count, digit_letter_alternation
10-12  max_digit_positions, ragged_column_totals, doubled_digit_steps
13-15  total_between_outer_zeros, parenthesize_digit_runs, commonest_neighbour_step
16-18  back_half_heavier, prefix_of_another_count, chained_word_links
19-21  first_multiple_with_k_digits, words_longer_than_previous, consonants_between_vowels
22-24  set_bit_span, even_minus_odd_digits, dot_pad_words
```

This table is the walk. eligibility.py compares a walk with a table for the first batch's pool only, and writes a
combined record whatever this batch's walk is, with walk_checked_against_plan false. So launch_j5_screen.py makes the
comparison, with that script's own functions, on the walk it works out from the pinned pool file. When the table is
missing or differs, it refuses to launch, and after the run it holds back the eligibility.py command.

**A combined record counts only if** its second.walk_order is this table and its first_selection_sha256 is 2.11's hash
of the first batch's record. launch_j5_screen.py --walk checks both. If either is off, nothing is selected from that
record. The table holds, and eligibility.py is run again under the numpy named above, on the first batch's record as
committed.

### 2.10 Code

| file | LF SHA-256 |
|---|---|
| screen_job.py | e901b2c7cd755821d25ce4db3f98099d071034f52f838260239096eb6d8e12a5 |
| bake_screen.py | 9c691aacbee328d8d63f4d4d1d50a89cc91f74d6893132cbc6c2b0a4f93784d4 |
| launch_j5_screen.py | 6fe5401a56d8310fa53370dc509fb207c90c1262f37e4b316deeba5b880abd1e |
| diffcheck.py | 95d33181df2cfc23a2c7072fba196d8fe31e5d9df3bf4f0543f9acf54ed0f607 |
| tests/conftest.py | 3ab65a27b5c73c73e5e4fb3842e20b623902fc6b678f650331c8a3308e94d19b |
| tests/standin_pool.py | ffacc6101954b86cb889db5b2638b67d1502033d87884b4d7a0b0ed1766c3ddb |
| tests/test_screen_job.py | d6eb41c72d85cba013fbb6195332aab1f67e81ebbc86b432d7825130fc2c74a9 |
| tests/test_screen_job_torch.py | 57ec7f3a6cec417af52405fd4aff26ccdce2ec59acda39b35273a4f402686ad5 |
| tests/test_eligibility.py | c96168a78fdc8ea061e9d29a634f549d57d1d9a0a5256dafd72babc499567826 |
| tests/test_bake_screen.py | 5152197a7d8fb4eb80490cd62391c42cdb3637ca1404b18d02f688112c9ab4a5 |
| tests/test_launcher.py | b847381b084b9869e3f25c79a20365b45f539a29558f2b0e57e5b2a6f4e159b8 |
| tests/test_diffcheck.py | 366d360c0537296308d97001bca82346c7a18a4b5f5b1361998adfb8682865df |
| tests/test_end_to_end.py | 4b5a581f74ce9e65010f009b752b4a6cffc0c5533d08683a11ddd74c0fd42afc |
| tests/test_public_rules.py | e9d7769cd6966f5e37097140067614b1322460be0b1889eb660a7a3c40340392 |

The first three are the first plan's files of the same names with changed lines. diffcheck.py holds every changed line
and the first plan's hashes, and fails on any other difference. The pool's pin is the one value it leaves open.
screen_job.py's row is the template hash the baked job records, and the value eligibility.py gets as
--template-sha256.

The selection runs experiments/j5_screen/eligibility.py as the first plan froze it, LF SHA-256
890cc2314251dca93740d3ee3fe3340b056d0df5ce4cf34d2881f9cd9d03cb96. It imports the screen_job.py beside it, LF SHA-256
f5084d652b3e7b8623d87e5bab3a70954a6bb4cdd2bfdc2a640e10bd6017b0ca, for the settings that both batches share.

### 2.11 Freeze record

| field | value |
|---|---|
| FR's newness and shape verdict on the 30 tasks, with its date | 2026-12-22: 27 of 30 pass (STAGE1B_RECORD.md) |
| spares used, as index, out, in | 21, ones_on_odd_bit_positions, set_bit_span |
| FR's newness and shape verdict on the pinned file, with its date | 2026-12-22: 24 of 24 (STAGE1B_RECORD.md) |
| anything the writer's record says it saw from outside its folder | app notices, settings, two messages on the swap |
| the author's words for committing and timestamping the pool | 2026-12-22 "yes, screen the second batch" |
| the pool's commit | 0ac3b9d3b4e21c7afcadc76d1291c362eb566fe8 |
| j5_tasks_b2.py.ots, SHA-256 as first committed | abdeaf01372c816ed2f27d77d3c4473dce878bf08685c3b5b622d973834a9509 |
| the seed scan of 1400-1699, repeated, with its date | 2026-12-22: no other seed in the range |
| the author's words for committing and timestamping this plan | 2026-12-22 "yes, timestamp all three J5 plans" |
| the first batch's selection record, its commit | 1034660401dbb670648bfc49aa9e455c3a6f9b8c |
| the first batch's selection record, SHA-256 | 63bb9eb22b89d38ed920268ddd284c6e1775c47585ea0e2edc66844c4d4c36b8 |
| its receipt's commit | dda3861903ecca7525930c16613190b9b988b4d5 |

## 5. The launch

launch_j5_screen.py launches this screen once. The first plan's section 5 holds here, its timers, its one case with no
timer and what counts as the launch included, with these differences:

- One run, j5screen_screen_b2, at stage screen_b2. S3 has it under e1/j5/screen_b2/, and local copies go to
  runs/j5/screen_b2/, which git must ignore. The lock, the launch records and the client tokens are this batch's own.
  The launcher never reads, writes or counts the first batch's.
- It also refuses to spend unless the pool's pin is set and matches the committed file, no name in that pool is in the
  first batch's, the table in 2.6 is that pool's walk, and the first batch's selection record is committed with the
  SHA-256 in 2.11 and a receipt that stamps it. The launcher hashes that record and prints nothing from it. This one
  condition replaces the first plan's two. Their dates also kept a yes from being dated after today, and section 7's
  check on dates does that now.
- An instance whose user data never starts, or that can't power itself off, still has no timer. FR runs --status 15
  to 30 min after the launch, as for the first batch, and ends the instance by hand if S3 stays silent.
- After collection the launcher checks 2.6's table and the bytes of the first batch's record again. Then it prints
  three lines to run with one python: --walk, the eligibility.py command with that record as --first, which writes the
  combined record, and --walk again, which checks it.

## 7. Approvals row

| stage | runs | expected | ceiling | words |
|---|---|---|---|---|
| screen_b2 | j5screen_screen_b2 | 0.743 h, USD 1.40 | 3.75 h, USD 7.04 | 2026-12-22 "Yes launch on those terms" |

It's 1,536 completions on one on-demand g6e.xlarge. The USD figures are all-in, the list price plus 0.9%, rounded up
to a cent.

The expected hours come from the first batch's timing, and from nothing else about it. These were read from its own
record on 2026-12-22. Its instance was up 1.2477 h (instance_hours.json). Sampling and scoring took 1.0333 h of that
(gen_s and score_s, summed over its groups). The other 0.2144 h is the boot, the installs, the download and the
loading. This batch pays that part again in full, and half of the 1.0333 h for half the candidates: that comes to
0.731 h, USD 1.38. The table keeps 0.743 h and USD 1.40, the estimate the author was given, which is a little higher.
If all 24 are as slow as the slowest half of the first batch's, sampling and scoring take 0.6027 h, so the run takes
0.817 h, USD 1.54. The launcher prints USD 1.56 for that case, the earlier estimate. COST.md's 0.825 h and USD 1.55
are older: they rest on an assumed setup of 0.30 h and the build machine's scoring speed.

The ceiling is the first batch's, since the timers don't shrink with the batch: 180 + 30 + 15 min is 3.75 h, and USD
7.0392 at USD 1.877111 an hour. In all: one run, at most USD 7.04, which the instance's own timers enforce, but for
the case in section 5. The first batch's USD 7.04 is a line of its own.

The question the author was asked, with the root login and the download in it:

> Once the 24 tasks are final, can I launch the second J5 screen (j5screen_screen_b2) with your root login,
> downloading Qwen/Qwen2.5-1.5B (3.1 GB) to the AWS machine only, for about USD 1.40, up to USD 1.56 if it's slow,
> and at most USD 7.04?

The first plan says that the author's yes there doesn't cover a second batch. This one's yes has to answer a question
that names the run, both amounts, the root login if it's used, and the model download. approvals.json holds that
question beside the words, and the launcher refuses unless it names them. It also refuses words dated before
2026-12-22, the day the first batch's selection was committed, or after the day it runs, and words that are the
sentence the first batch's yes was given in. The yes covers one launch and no later stage of J5.

## 8. Open items

None.

DELEGATED 2026-12-22: 2.11 rests on two readings of the author's words, and the author can veto either.

- The pool's commit and timestamp. The words are the author's yes to this batch. The author was then told the list
  would be frozen and timestamped, and had said yes on 2026-12-19 to doing the same with the first pool.
- This plan's commit and timestamp. That yes was given for three plans: the first screen's, the sampling's and the
  training's. The assistant read it as covering this one too. After the yes for the launch, and before this freeze,
  the author was told that this plan would be committed and timestamped.
