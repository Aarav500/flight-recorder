# J5 task pool, second batch: Flight Recorder's stage 1b record

This is Flight Recorder's (FR's) own check of the second batch, made on 2026-12-22 (UTC), before J5's policy model or
any judge saw one of its tasks. The writer, a fresh assistant session, keeps a separate record in POOL_RECORD_B2.md.
The searches below were run by other assistant sessions and by plain scripts. No policy model, judge or tokenizer was
run, and nothing was paid for.

**Pool that passed:** `j5_tasks_b2.py`, LF SHA-256
`ca9d492cdba71ff82decedcd4effd2919062fd444f7f192c6b98b9d42bd036a8` (34,404 bytes, ASCII, LF, 24 tasks, 8 each with
string, list and integer input).

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers the verdicts and how the rule was read where a pair was close.

## The newness rule

It's the first batch's rule, with the first batch added to what counts as known. A task fails if an existing task is
the same function, a close variant (the same core computation with one rule changed, where most of the known
problem's cases or of the task's tests agree) or a larger problem with one or two of its settings fixed. Sharing a
theme or a loop shape doesn't count, and neither does a match by coincidence, such as a fact about numbers.

The clause on agreement was in the first batch's checking brief too, though that batch's record
(experiments/j5_task_pool/STAGE1B_RECORD.md) leaves it out. It can only let a task pass, and back_half_heavier
passes because of it. Two of the fails below were read more strictly than the words require: two_back_echo_count and
digits_matching_position.

- Tier 1: FR's own task modules and archived copies, the E2 task pool, both C11 training draws, and J5's first batch
  with its spares.
- Tier 2: C11's checked eligible set, 745 problems.

A match in either tier fails. The writer hears only "not new enough" or the shape rule that was broken, so this record
doesn't name bank problems by number.

## The verdicts

The writer delivered 24 candidates and 6 spares, 2 of each input type:

- `j5_tasks_b2.py` as delivered, LF SHA-256 `c9a84ffd987bfc69a9e263bb5163b9cbedaf5119a1bab9eb605c794b21c018dc`
- `j5_spares_b2.py`, LF SHA-256 `166eae29c3e4dcd453bcf867be07ea6fafc32d0017e26443f42c9f2078b249f9`

All 30 got a verdict before any was sent. 27 pass, and all 30 pass the shape rules. Three aren't new enough:

- ones_on_odd_bit_positions, the candidate at index 21: a close variant of a bank problem in both tiers. That
  problem says whether there's at least one such bit, and this task says how many. 7 of the problem's 10 cases agree
  if True counts as 1, as the scorer counts it, and none if it doesn't.
- two_back_echo_count, a string spare: a bank problem in both tiers with one setting fixed and one rule changed. The
  rule names those two separately. Here they come together, and 5 of the 6 task tests agree.
- digits_matching_position, an integer spare: a bank problem in both tiers with one of its inputs fixed. It's the
  closest call of the three, since no single fixed input works for numbers of every length.

| index (from 0) | out | in | came from |
|---|---|---|---|
| 21 | ones_on_odd_bit_positions | set_bit_span | the first integer spare that passed |

The rule for the swap was in the writer's brief before any task was checked: a failed candidate is replaced by the
first unused spare of its input type, in file order, that passed. The file changed once. The other spares that passed
(uniform_word_count, isolated_one_cells, drop_below_running_max) aren't used. The spares file stays as
delivered, so set_bit_span is in both files. The writer's self-check reports that repeat on the final pair of files.

**The verdict that counts** is the one on the final file: 24 of 24. FR worked out the one allowed swap from the two
delivered files, in all four places that hold a task (the task, its input type, its arguments, its reference). The
writer's final file is byte for byte that text.

**Close passes.** The seven with the most against them, as far as the checks showed, and the figures.

- back_half_heavier adds up two halves of a list, as one bank problem does with a digit string. It asks another
  question of them, and the two agree on 4 of that problem's 9 cases and on 2 of the 6 task tests. Without the
  clause on agreement, the rule could fail it.
- parenthesize_digit_runs wraps runs of characters, as bracket_vowel_runs in the first batch does. The kind of
  character, the bracket and the shortest run wrapped all differ. If two such tasks are too alike for one study,
  that's a separate choice from this rule.
- first_multiple_with_k_digits rounds up to a multiple inside bounds, as one bank problem does. Read directly, none
  of that problem's 19 cases agree. If one of its bounds is worked out from k, it passes 4 of the 6 task tests and
  agrees on 3,316 of 4,000 inputs (1,539 of 2,223 where the answer isn't -1). It passes because that bound changes
  with k, so nothing is held fixed.
- chained_word_links looks at where neighbouring words meet, as one bank problem does. That problem takes an overlap
  of any length, gives up on the whole list if one pair doesn't fit, and returns the letters. Called once per pair
  of words, with the pairs counted by the checker, it passes all 6 task tests and agrees on 2,861 of 3,000 random
  texts. It passes because that wrapper does most of the task, and the problem's own answers never equal it.
- dot_pad_words pads every word to the longest one's length. One bank problem pads a single string to a given width.
  Called once per word, with the width worked out from the longest word, it passes all 6 task tests and agrees on
  3,000 of 3,000 texts. It passes because that width changes with the input, so it isn't a setting held fixed.
- pairwise_max_total: two bank problems' solutions each solve 4 of its 6 tests. It passes because both compute
  something else. The nearer one picks the best set of items that don't touch, not one item from every fixed pair,
  and agrees on 1,943 of 4,000 random lists.
- set_bit_span, the task that was swapped in: the index of the last largest item, run on the list of bits, gives the
  span on 4,095 of 4,096 numbers. It passes because that's a fact about binary numbers (the top bit is always 1).
  The code that matched was also a checker's rewrite of an FR task, and the real task takes and returns something
  else.

## How newness was checked

- **Three kinds of search on all 30 tasks, by five sessions that ran separately.** By name and by behaviour: bank
  functions run on each task's inputs, and each reference run on the banks' recorded cases. With one or two
  arguments of a bank function held fixed: 502 functions, 992,485 settings. By meaning: three sessions, one per
  input type, read the bank's problems against each task's core computation and ran searches of their own.
- **A last ruling, by three more sessions, one per input type.** Each worked from the searches' flags, wrote a new
  search that shares no code with the earlier ones, and ruled on its 10 tasks. An earlier session that was to rule
  on all 30 was cut off before it ruled on any. The three reused one file from it (see Limits).
- **Controls.** The first search planted four known matches and found all four, in both directions. The search with
  fixed arguments found three known matches again. The last checker for lists planted ten, one per task, and found
  all ten. The one for integers had a single control that fits its tasks, which it missed on its first pass and
  found on its third. The one for strings reported none.
- **Where the searches disagreed or were unsure, six tasks.** Three pass: back_half_heavier, parenthesize_digit_runs
  and first_multiple_with_k_digits. Three fail, and each of those had passed at least one search.

## Shape and scoring checks

- **All 30, as delivered.** Names, input types, prompts, test counts, edge tests, argument lists, reference size, no
  floats and no randomness. On Python 3.13 and 3.12, all 600 oracle calls a version on the references gave a full
  score. Three other calls timed out on a busy PC, one on a stub and two on references in a second format, and each
  gave the expected score when it was rerun. All 330 stub and task pairs passed the gate and scored below 1, 0.6 at
  most. Text before the code, or a fence that never closes, failed the gate on every task.
- **The final file, all 24.** A shorter run of the same kind of checks on Python 3.13, with 6 oracle calls a
  reference. Every reference scored 1, no call had to be repeated, every stub scored below 1, and the largest fenced
  reference is 210 bytes. The writer's own full self-check also passes every task on this file.
- **The 256-token fit** still runs on the screen's own machine before it samples anything. None of the 24 can fail
  it, since a reference can't have more tokens than bytes.

## Limits

- The searches can miss a match. In the first batch a round let three through.
- In every search some bank functions finished only part of their settings (37 by the integer checker's count). In
  some sessions dozens more didn't load, ran out of time or weren't run. For most of those the checkers went by the
  text or the name, or relied on another session's run. A few of the partly run ones are near a task in theme. The
  checkers read those or tested them directly, and found no match.
- The three last checkers shared one file of 863 bank functions, built by the session that was cut off. A gap in it
  would be missed by all three. FR's own tasks are in it as that session's rewrites. One of those didn't match the
  real task, and three couldn't be tested.
- Where a bank function had more than two or three arguments to hold, few combinations were tried.
- The checkers read the start of most bank problems, not all of every text.
- "New" means new to FR's own banks and J5's first batch. Nobody checked the tasks against what the model saw in
  pretraining.
- FR has only the writer's own account of what it opened. That's in POOL_RECORD_B2.md.

## The task order

The order seed is the first 8 hex digits of the pool's LF SHA-256: `0xca9d492c` = 3399305516. The walk is
`numpy.random.default_rng(3399305516).permutation(24)` over the file's `CANDIDATES` order, with numpy 2.4.3. The
screen's plan holds the whole table (experiments/j5_screen_b2/PRESPEC.md, 2.6).
