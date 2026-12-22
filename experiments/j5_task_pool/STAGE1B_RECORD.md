# J5 task pool: Flight Recorder's stage 1b record

This is Flight Recorder's (FR's) own check of the J5 task pool, made before J5's policy model or any judge saw a task.
The pool's writer, an assistant session, keeps a separate record in POOL_RECORD.md. The searches below were run by
other assistant sessions and by plain scripts. No policy model, judge or tokenizer was run, and nothing was paid for.

**Pool that passed:** `j5_tasks.py`, revision 4, LF SHA-256
`0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491` (64,526 bytes, ASCII, LF, 48 tasks, 16 each with
string, list and integer input).

**One check is still open.** The 256-token fit of each reference answer runs on the screen's own machine, before it
samples anything. By bytes, 46 of the 48 can't exceed the limit. `mask_all_but_last_digits` (299 bytes fenced) and
`paren_depth_or_neg` (297) need the tokenizer.

## The newness rule

A task fails if an existing FR task or bank problem is the same function, a close variant (the same core computation
with one rule changed) or a larger problem with one setting fixed. Sharing a theme or a loop shape doesn't count, and
neither does a match by mathematical coincidence.

- Tier 1: FR's own task modules and archived copies, the E2 task pool, and both C11 training draws.
- Tier 2: C11's checked eligible set. The author added it on 2026-12-19.

A match in either tier fails. FR replaces only the failing tasks, on the author's standing instruction. The writer got
generic reasons only, never the matching problem, so this record doesn't name bank problems by number.

## The rounds

| round | file, LF SHA-256 | result |
|---|---|---|
| 1 | revision 1, `b80345ad0e061efd4e487ccbb9ccb1d26ec842a83f912ed15fd44ddde46ccbb0` | 10 tasks not new |
| 2 | revision 2, `4564b9a4de184db32d232be5d85c26aec0ab0c1eda043b7f8e4df2455588e2ae` | 3 tasks not new |
| 3 | revision 3, `d7e986d3224629c3fadb4c09ba2e1ec82f65250ebd5455ce0e9c25a20ab2de50`, plus spares | new tasks pass |
| 4 | revision 4, `0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491` | passes |

Round 1 failed these:
- Tier 1: rotate_left_by, widest_sorted_gap, cap_each_word, flatten_one_level, comma_grouped, sign_flip_count,
  drop_hash_comment.
- Tier 2: inversion_pairs, fold_equal_runs, minutes_to_clock.

Round 2 found that all 10 replacements were new. It also found three tasks that round 1 had wrongly let through:
- signed_number_total: the same function as a bank problem, with a minus sign added.
- strict_majority: a close variant. The bank problem's solution passes every one of this task's tests.
- hyphen_to_camel: a larger bank problem with one argument fixed. It's the weakest of the three. The first two
  searches in this round missed it, because they only compared functions with the same number of arguments. It counts
  because round 1 had failed drop_hash_comment for the same reason.

| index (from 0) | out | in | came from |
|---|---|---|---|
| 5 | signed_number_total | letters_after_last_vowel | revision 3 |
| 7 | hyphen_to_camel | bracket_vowel_runs | the first string spare, revision 4 |
| 26 | strict_majority | zeros_take_neighbour_sum | revision 3 |

**The spares.** The order was written down before FR gave any verdict on a spare: string slots are filled in the order
5, then 7, from the passing string spares, bracket_vowel_runs first and deeper_line_count second. A list spare,
steps_since_last_seen, was held for index 26. steps_since_last_seen passed the same checks and isn't used.
deeper_line_count passed both newness searches and the shape checks, and isn't used either. One mismatch was found in
it: its text calls a line blank only if it's empty or all spaces, but its reference also treats tabs as blank. None of
its own tests has such a line.

## How newness was checked

- **Rounds 1 and 2, the whole file.** By name, by meaning, and by behaviour: bank functions run on each task's inputs,
  and each reference run on the banks' recorded cases. A last checker then ran 3,005 bank functions against round 2's
  10 new tasks. It also searched the kept tasks with one argument of a bank function held fixed.
- **Round 3, the five new tasks.** Two searches that didn't see each other's results, for each task. A separate run
  held one or two arguments of a bank function fixed: 432 functions, 68,003 settings. It found hyphen_to_camel again,
  as a control, and flagged none of the five.
- **Round 4.** Only index 7 and the file's header differ from revision 3. The task there is identical to the spare
  that passed round 3.

Two near misses among the kept tasks don't count. floor_power_of_two equals a bank problem at one value of its lower
bound, which is a fact about numbers and not the same task. proper_divisor_total matches a helper inside the solution
of a bank problem that asks for something else.

## Shape and scoring checks

- **Whole file, round 2.** On Python 3.13 and on 3.12, all 960 oracle calls on the references gave a full score, 20
  for each of the 48 tasks. All 528 stub and task pairs passed the gate and scored below 1. The highest was 0.8,
  return_false on looks_like_hex_color. A prose prefix or a fence that never closes failed the gate on every task.
- **Tasks new in rounds 3 and 4.** The same checks gave the same results on both Python versions. No stub scored above
  0.4 on the three tasks that went into the pool.
- **Whole file, revision 4.** All 48 references pass the gate, their hidden tests and their visible test, in a code
  fence, on Python 3.13.
- **Load.** In a second run of round 2, two scoring calls failed on an overloaded PC. Both passed on repeat.
  A timeout scores 0, so it can look like a wrong answer.

`selfcheck.json` holds the writer's run of every stub and reference in the final file.

## Limits

- The searches can miss a match. Round 1 missed three.
- In the fixed-argument run on the five new tasks, 5 of the 432 functions hit a time limit and 41 had no setting to
  try. In round 2's version, 10 of 942 functions didn't finish and 26 hit the limit.
- About 100 bank functions couldn't run on their own. Most are job helpers, not tasks.
- "New" means new to FR's own banks. Nobody checked the tasks against what the model saw in pretraining.

## The task order

The order seed is the first 8 hex digits of the pool's LF SHA-256: `0x0cc0ed4a` = 213970250. The walk is
`numpy.random.default_rng(213970250).permutation(48)` over the file's `CANDIDATES` order, with numpy 2.4.3. It
starts triangle_number_rank, digit_tally, last_longest_word, double_lonely_chars, squeeze_char.
