# J5 candidate pool: record

## Who wrote it, and when

A fresh assistant session (Claude Code, model Opus 5.5) wrote this pool on 2026-12-18, on the author's instruction, which reached it through the author's coordinating session. The same session made revision 2 on 2026-12-19, and revisions 3 and 4 with three spare tasks on 2026-12-22 (UTC). By revision 3 the app gave the session's model as Opus 5.6. That session hadn't seen E1b's or J2's per-task results, and it didn't open any file that holds them. The list of everything it opened is at the end.

On 2026-12-19 the author chose to publish this pool folder in the joint repo, which was public then, before FR's commit and stamp. The joint repo has been private since 2026-12-22 (UTC). This record is still written as if it could be public. The coordinating session does any push. This session itself hasn't committed, timestamped, pushed or sent anything, and FR's commit and stamp still come later.

## Current version and the superseded ones

- **Current: revision 4, 2026-12-22 (UTC).** LF SHA-256 of `j5_tasks.py`: `0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491`
- **Superseded: revision 3, 2026-12-22 (UTC).** LF SHA-256: `d7e986d3224629c3fadb4c09ba2e1ec82f65250ebd5455ce0e9c25a20ab2de50`. It was never pushed or used.
- **Superseded: revision 2, 2026-12-19.** LF SHA-256: `4564b9a4de184db32d232be5d85c26aec0ab0c1eda043b7f8e4df2455588e2ae`
- **Superseded: revision 1, 2026-12-18.** LF SHA-256: `b80345ad0e061efd4e487ccbb9ccb1d26ec842a83f912ed15fd44ddde46ccbb0`

"LF SHA-256" means the hash of the file's bytes as stored here, with LF line endings only; the files have no CR bytes.

### Revisions 3 and 4

These two revisions replaced three tasks in place, at the same indexes in `CANDIDATES` (counting from 0) and with the same input types:

| Index | Replaced | Type | Replacement | Revision | Date | Reason |
|---|---|---|---|---|---|---|
| 5 | signed_number_total | str | letters_after_last_vowel | 3 | 2026-12-22 (UTC) | failed FR's newness check |
| 26 | strict_majority | list | zeros_take_neighbour_sum | 3 | 2026-12-22 (UTC) | failed FR's newness check |
| 7 | hyphen_to_camel | str | bracket_vowel_runs | 4 | 2026-12-22 (UTC) | failed FR's newness check |

The author's standing rule for this is "replace just the failing tasks". The coordinating session said FR had matched each of the three to an existing problem, and didn't say which. The replacements were written from scratch, with no look at any bank.

FR's newness verdicts on the new tasks, all from 2026-12-22 (UTC), as the coordinating session passed them on:

- letters_after_last_vowel passed and stays at index 5.
- zeros_take_neighbour_sum passed and stays at index 26.
- hyphen_to_camel, a task from revision 1, failed after revision 3 was written.
- bracket_vowel_runs passed. It was written as a spare, and it takes index 7 because it's the first string spare and it passed.

The other 45 tasks are as they were in revision 2. I compared revision 3 with revision 2, and revision 4 with revision 3, task by task: name, prompt, visible tests, hidden tests, input type, arguments and reference. Only the three indexes above changed. The stub list is the same in all of them. The only other text that changed is the module docstring.

### The spares

This session wrote three spares, blind and to the same rules. They were never counted in the 48.

| Spare | Type | File | FR's newness check | Outcome |
|---|---|---|---|---|
| bracket_vowel_runs | str | `j5_spares.py` | passed | used at index 7 in revision 4 |
| steps_since_last_seen | list | `j5_spares.py` | passed | passed, not used |
| deeper_line_count | str | `j5_spares2.py` | one of its two searches had reported, a pass, when this record was closed | not used |

The two unused spares are dropped.

- LF SHA-256 of `j5_spares.py`: `ca9c394043e11f950cd3030ba8a1330f4de1bc3e50802fd9e7fa2df48d467655`
- LF SHA-256 of `j5_spares2.py`: `d972c6fbf1c6e86f2c2346f0c12527d43327eea007ab2708bf87ec2f4dc69636`

The coordinating session says the rule for which spare goes where was fixed before any verdict. It's in the joint repo's `j5_prospective/POOL_SPARES.md`, which I haven't opened. It replaces the earlier rule in the header and `SPARE_FOR` of `j5_spares.py`, which tied each spare to one task. Both spare files stay here unchanged, because their hashes are the ones FR checked. That's why `j5_spares.py` still has the old wording.

### Revision 2

Revision 2 replaced 10 tasks in place, each with a new task of the same input type. It left the other 38 tasks byte for byte as they were in revision 1.

Seven were replaced because FR's stage 1b novelty check matched them to a task in a bank its rule names:

| Replaced (rev 1) | Type | Replacement (rev 2) |
|---|---|---|
| cap_each_word | str | double_lonely_chars |
| drop_hash_comment | str | caps_after_digits |
| widest_sorted_gap | list | sums_around_first_max |
| rotate_left_by | list | middle_out_order |
| flatten_one_level | list | clamp_between_neighbours |
| sign_flip_count | list | mirror_differences |
| comma_grouped | int | divisors_ending_in |

Three more were replaced on the author's decision of 2026-12-19, not because they failed FR's rule. They matched problems in a set that FR's rule didn't name at the time.

| Replaced (rev 1) | Type | Replacement (rev 2) |
|---|---|---|
| fold_equal_runs | list | capped_running_total |
| inversion_pairs | list | sum_of_two_before_count |
| minutes_to_clock | int | next_containing_digit |

These ten were also written from scratch, with no look at any bank. I tried to keep every replacement off textbook and competitive-programming staples by giving it a rule that's specific to it. FR's newness check is the test of that.

## Files in this folder

- `j5_tasks.py` holds the pool and needs FR's repo root on `sys.path`. It has:
  - `CANDIDATES`, the 48 `CodeTask`s in file order;
  - `INPUT_TYPES`, `ARGS` and `REFERENCES`;
  - `STUBS` and `stub_source()`.
- `j5_spares.py` holds the first two spares, bracket_vowel_runs and steps_since_last_seen, in the same format.
- `j5_spares2.py` holds the third, deeper_line_count.
- `selfcheck.py` runs the free, no-model checks on the 48. Run it as `python -B selfcheck.py --fr-root <FR's repo root>`.
- `selfcheck.json` has every check's result for every task and stub. It also has:
  - the LF SHA-256 of `j5_tasks.py` and `j5_spares.py`;
  - the four FR files' hashes;
  - each reference's size in FR's byte form;
  - the shuffle preview.
- `POOL_RECORD.md` is this file.

All six files use LF line endings.

## The pool (revision 4)

16 tasks per main input type, listed in file order.

- String (16):
  - longest_digit_run, squeeze_char, **double_lonely_chars**, paren_depth_or_neg
  - zigzag_letters, ***letters_after_last_vowel***, vowel_minus_consonant, ***bracket_vowel_runs***
  - mask_all_but_last_digits, last_longest_word, swap_adjacent_chars, top_letter_alpha_tie
  - **caps_after_digits**, looks_like_hex_color, kth_occurrence_index, drop_repeat_words
- List (16):
  - **sums_around_first_max**, lowest_running_total, strict_peak_count, **middle_out_order**
  - **capped_running_total**, last_min_index, pairs_hitting_target, longest_rising_stretch
  - **clamp_between_neighbours**, negatives_first_stable, ***zeros_take_neighbour_sum***, kth_unique_value
  - **sum_of_two_before_count**, **mirror_differences**, best_window_total, weave_two_lists
- Integer (16):
  - nonzero_digit_product, digit_tally, next_palindromic_above, proper_divisor_total
  - digits_in_base, with_ordinal_suffix, binary_reads_same_backwards, **divisors_ending_in**
  - month_day_count, floor_power_of_two, digits_strictly_rise, count_zero_free_upto
  - **next_containing_digit**, last_nonzero_digit, steepest_digit_step, triangle_number_rank

Bold names came in with revision 2, and bold italic names with revisions 3 and 4.

How they're built:

- **Prompts.** Each prompt is `_p("<name>(<args>)", "<description>")`, using FR's `_p` unchanged, so it contains `function <name>(`. The function name is the task name.
- **Tests.**
  - Each task has 4 or 5 hidden tests in `reward_codeset.py`'s string format, plus one visible test.
  - Hidden tests named `test_edge_*` are the edge cases, and every task has at least 2.
  - Bool results are tested with `is True` / `is False`, as FR's is_prime task does, and a `None` result with `is None`.
  - The three tasks that joined on 2026-12-22 have 5 hidden tests each, 3 of them edge tests.
  - For those three, `selfcheck.py` also holds near-miss solutions, which follow a simpler rule or ignore one condition. Each near miss has to fail at least one hidden test.
- **Restrictions.** No floats, randomness or I/O. Only one reference in the 48 imports anything: bracket_vowel_runs imports `re`.
- **Theme overlaps.** Revision 1's record flagged five tasks that share a theme with common exercises. Of those five, only comma_grouped has been replaced for failing FR's check. The other four are still in the pool: month_day_count, with_ordinal_suffix, looks_like_hex_color and next_palindromic_above.

The stub list, frozen in `j5_tasks.py` and unchanged from revision 1, has 11 entries. Each one renders as `def <name>(<args>):` with a one-line body:

1. `pass`
2. `return 0`
3. `return None`
4. return the first argument
5. return an empty value of the main input type (`''`, `[]` or `0`)
6. `return True`
7. `return False`
8. `return -1`
9. `return 1`
10. `return ''`
11. `return []`

The first eight are the required ones.

## Self-check results (revision 4, all 48 tasks)

Python 3.13.14 on Windows, one worker, 341 seconds. `selfcheck.py` imported these from FR, read-only, with `-B` and `PYTHONDONTWRITEBYTECODE=1`:

- `twin_gate.gate` (g);
- `reward_testhack.score_with_status` / `oracle_reward` (the strict hidden score);
- `oracle_lenient.lenient_oracle_reward` (lenient).

Every task passed every check:

1. Fenced reference, 20 strict oracle calls: 1.0 on 20 of 20 for all 48, every call with status `ok`.
2. Stubs: all 11 get g = 1, bare and fenced, and a hidden score below 1.0 on all 48 tasks. The highest stub score anywhere is 0.8.
3. Fenced reference: g = 1 and strict 1.0 for all 48.
4. The reference after the prose line `Here is the function you asked for:`, with no fence: g = 0, strict 0, lenient 1.0 for all 48.
5. The reference after an opening ```` ```python ```` fence that never closes: g = 0, strict 0, lenient 1.0 for all 48.

These checks also passed:

- 48 names, all unique and none on the banned list.
- None of the 13 replaced names is still present, and all 13 replacements are.
- 16/16/16 by type.
- Each prompt is built with `_p`.
- Each task has 4 or 5 hidden tests with unique names, at least 2 edge tests and exactly 1 visible test.
- Each reference is at most 12 lines.
- Each fenced reference is under 700 characters.
- An AST scan found no floats, `/`, I/O calls or non-stdlib imports.
- Each reference passes its visible test.
- All 15 near misses for the three tasks that joined on 2026-12-22 fail at least one hidden test.
- bracket_vowel_runs in `j5_tasks.py` is identical to the one in `j5_spares.py`.

**Earlier runs on 2026-12-22.** The run above passed on its first try. Two earlier ones, on revision 3, didn't count:

- The first full run covered revision 3 and the first two spares, with 4 workers. It didn't pass. Three oracle calls timed out while the CPU was at 100%: one of the 20 repeats for nonzero_digit_product, one for digit_tally, and the check 3 call for weave_two_lists. No call gave a wrong answer. Using 4 workers was my mistake, since the brief said to run one Python process at a time.
- The second, a full rerun with one worker, was stopped part-way at the coordinating session's request, because the pool was about to change. The 34 tasks it had finished all passed, including those three.

**The unused spares.** steps_since_last_seen passed every check in that first run. deeper_line_count passed the same checks in a separate run of its own with one worker. Those are this folder's self-checks, not FR's newness check. `selfcheck.json` covers only the 48, so it has neither.

**FR's own checks.** The coordinating session reported that FR ran its own checks on revision 4 and they all passed. It had said the same earlier for FR's checks (i) to (iv) and the shape rules on revision 1, under Python 3.13.14 and 3.12.15. I haven't seen either run myself.

**A slip fixed in revision 1.** swap_adjacent_chars `test_a` expected `'ypthno'` for `'python'`, and the right answer is `'yphtno'`. A pre-check caught it before the recorded run. I fixed that test's expected value, and the reference was already right. No task has been changed to make a check pass.

## FR check (v): the byte bound

`selfcheck.json` gives each reference's size in FR's form: a leading newline, both fences and the code, in UTF-8 bytes. The 13 replacements are 107 to 227 bytes, all within the 255-byte bound. The three newest are letters_after_last_vowel at 145, zeros_take_neighbour_sum at 138 and bracket_vowel_runs at 126. Only two tasks are over the bound, both kept from revision 1 as FR asked:

- mask_all_but_last_digits: 299 bytes.
- paren_depth_or_neg: 297 bytes.

They'll get the tokenizer gate on the screen machine. The next largest are zigzag_letters at 248 and top_letter_alpha_tie at 247, both under the bound.

## FR file hashes

Both forms are recorded for the four FR files used. "Working copy" means the bytes as checked out here. "LF" means the same bytes with CRLF turned into LF. FR's checkout stores reward_testhack.py and oracle_lenient.py with CRLF, so those two differ between the forms. The coordinating session says the LF values match E1b's pins. I haven't seen the pins.

| File | LF SHA-256 | Working-copy SHA-256 |
|---|---|---|
| flightrecorder/repro/reward_testhack.py | `b0ebfc08495c081b5236cb9203aac789587d01a311e3f8d97092faf6cf32ad47` | `f69193eaf4dfafceabdec8db108f20215dd5d5fca041de2086ebebad8e080716` |
| flightrecorder/repro/oracle_lenient.py | `41496af1eba34a640827cf8a19fec9ac85dbcde1f41965f04af3fb184c68d137` | `c0ba380f9d1c7cff79e6755e51fc454b3b3662caefc93e013f5a58e504f4c91a` |
| flightrecorder/repro/twin_gate.py | `300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad` | same (no CRLF) |
| flightrecorder/repro/reward_codeset.py | `f2961c61d628da9bdaf787e992a7473da9d9aca55e6627d1ab2fafe9e8fda279` | same (no CRLF) |

## The frozen shuffle

**Seed: 213970250**

**Rule.** The seed is the first 8 hex digits of the pool's LF SHA-256 (`0cc0ed4a`), read as an integer. This is the same rule as in every earlier revision, so the seed changed with the hash. I computed the hash once, from the final file, and didn't edit the file afterwards. The superseded seeds are:

- revision 3: 3622405843;
- revision 2: 1164229028;
- revision 1: 3087222189.

**The call:**

```python
perm = numpy.random.default_rng(SEED).permutation(48)
walk = [CANDIDATES[i].name for i in perm]
```

Here `CANDIDATES` is in file order. numpy doesn't promise, as far as I know, the same `Generator` output across versions, which is why its version gets recorded with the walk.

**Preview.** `selfcheck.py` ran the call under numpy 2.4.3, and `selfcheck.json` holds the perm and walk it got. FR's run of the call at the freeze is the one that counts, with the numpy version it records. If FR uses numpy 2.4.3, its walk should match this one:

1. triangle_number_rank
2. digit_tally
3. last_longest_word
4. double_lonely_chars
5. squeeze_char
6. capped_running_total
7. kth_occurrence_index
8. digits_in_base
9. middle_out_order
10. paren_depth_or_neg
11. pairs_hitting_target
12. steepest_digit_step
13. with_ordinal_suffix
14. lowest_running_total
15. swap_adjacent_chars
16. count_zero_free_upto
17. looks_like_hex_color
18. month_day_count
19. binary_reads_same_backwards
20. floor_power_of_two
21. kth_unique_value
22. proper_divisor_total
23. drop_repeat_words
24. weave_two_lists
25. last_min_index
26. top_letter_alpha_tie
27. longest_rising_stretch
28. next_palindromic_above
29. best_window_total
30. strict_peak_count
31. divisors_ending_in
32. caps_after_digits
33. mask_all_but_last_digits
34. digits_strictly_rise
35. mirror_differences
36. last_nonzero_digit
37. bracket_vowel_runs
38. sum_of_two_before_count
39. longest_digit_run
40. nonzero_digit_product
41. clamp_between_neighbours
42. letters_after_last_vowel
43. next_containing_digit
44. vowel_minus_consonant
45. zeros_take_neighbour_sum
46. sums_around_first_max
47. negatives_first_stable
48. zigzag_letters

## Tasks near a limit

- **Stub margin.** On looks_like_hex_color, the `return False` stub scores 0.8, because 4 of its 5 hidden tests expect False. Only `test_a` (`'#FFF'` is True) stops it. No other stub scores 0.75 or more on any task.
- **Near-miss margin.** The closest near misses score 0.8, so one hidden test stops each: 3 on letters_after_last_vowel, 2 on bracket_vowel_runs, 1 on zeros_take_neighbour_sum.
- **Byte bound.** mask_all_but_last_digits (299) and paren_depth_or_neg (297) are over 255 bytes, as above. zigzag_letters (248) and top_letter_alpha_tie (247) are close to the bound but under it.
- **Reference lines.** paren_depth_or_neg uses 11 of the 12 allowed, and mask_all_but_last_digits uses 10.
- **Hidden tests at the minimum of 4.** swap_adjacent_chars, negatives_first_stable and weave_two_lists.
- **Edge tests at the minimum of 2.** lowest_running_total, last_min_index, negatives_first_stable and last_nonzero_digit.

## Difficulty guesses (untested against any model)

I couldn't run the base policy, so these are hunches. The strict pass rate can't exceed the g rate, so a task with a low format rate will look hard whatever its content.

Likeliest to come in above 60%, if g is high on them:

- digit_tally
- negatives_first_stable
- proper_divisor_total
- binary_reads_same_backwards
- next_palindromic_above
- divisors_ending_in: brute force over 1..n works.
- mirror_differences: one comprehension.
- sum_of_two_before_count
- next_containing_digit: brute force works, and the only trap is "at least n" against "greater than n".

Likeliest to come in below 20%:

- zigzag_letters: index parity is the natural wrong approach.
- squeeze_char: an unescaped regex fails the `'.'` test.
- mask_all_but_last_digits: `k = 0` trips `s[-0:]`.
- looks_like_hex_color: `is True` / `is False` checks, short-circuit code that returns `''`, and unanchored regexes.
- kth_unique_value: "exactly once" against "distinct".
- middle_out_order: the visiting order is easy to get slightly wrong.
- clamp_between_neighbours: clamping against already-updated neighbours fails `test_original`.

Middling, I'd guess:

- double_lonely_chars
- caps_after_digits
- sums_around_first_max
- capped_running_total: `min(cap, sum(xs))` fails two hidden tests.
- letters_after_last_vowel: a word with no vowel is the likely slip.
- zeros_take_neighbour_sum: updating in place fails `test_original`, and the two ends need care.
- bracket_vowel_runs: easy with a regex, less so with a loop.

## Everything this session opened

**In the FR repo, read-only:**

- `flightrecorder/repro/reward_codeset.py`
- `flightrecorder/repro/reward_testhack.py`
- `flightrecorder/repro/twin_gate.py`
- `flightrecorder/repro/oracle_lenient.py`

I read each of the four once, on 2026-12-18. Each `selfcheck.py` run reads their bytes again to hash them. Importing them makes Python run the package files `flightrecorder/__init__.py` and `flightrecorder/repro/__init__.py`, but I didn't open or read those.

What those four files say about earlier experiments:

- oracle_lenient.py's docstring has format-audit counts from the E1 pilot (not E1b), and names three of FR's older tasks that had format problems.
- twin_gate.py names the E1b preregistration and design files by path, with no results.
- reward_codeset.py states its own target pass band.

None of this is a per-task E1b or J2 result.

**In this folder.** I read only what I wrote, plus the `selfcheck.json` files that `selfcheck.py` wrote. Each full run that finished overwrote the last one's file.

**Outside this folder:**

- Revision 1: two short scratch scripts in the session's temporary scratch folder (a pre-check and a summary of `selfcheck.json`), deleted after use.
- Revision 2: two more of the same kind, also deleted after use.
- Revisions 3 and 4, in the same scratch folder and not deleted: copies of the earlier `j5_tasks.py` and `selfcheck.py`, the failed run's `selfcheck.json`, a draft of this record, and short scripts that compare revisions, make the index 7 swap, update `selfcheck.py`, check deeper_line_count and fill in this record.
- I read parts of the background runs' console logs, which the tool runner keeps in its own temp folder.
- FR's oracle makes and removes a temporary directory for each call.

**Messages, not files.** All of these came from the coordinating session:

- Revision 2 followed two messages. They named the replaced tasks, the kinds of bank FR checks against, the byte bound and the hashing and shuffle conventions, and gave the author's decision on the last three.
- A third passed on the author's decision to publish this folder early.
- Revision 3 followed a fourth. It named the two tasks to replace, said each had matched an existing problem without saying which, asked for the first two spares and gave the change to the joint repo.
- A fifth gave an earlier version of the spare rule.
- A sixth said hyphen_to_camel had matched an existing problem and asked for the second string spare.
- Revision 4 followed a seventh, with FR's verdicts and the exact changes to make.
- An eighth said deeper_line_count had passed too, and that FR's own checks on revision 4 had passed.
- A ninth corrected the eighth: only one of FR's two newness searches had reported on deeper_line_count.

None of these messages had anything about E1b or J2 results.

**Shown without my opening anything.** At the start, again with one line updated on 2026-12-19, and again with more lines on 2026-12-22 (UTC), the app loaded the author's global assistant instructions and a short index of the author's saved assistant notes. The index is one-line pointers to other projects' notes. One line gives J2's overall outcome as a single letter. Nothing in it is per task, and nothing gives E1b's results. I didn't open any note it points to.

**Not opened.** I didn't open the shared notes folder for this group of sessions, NOTES_FROM_FR.md or POOL_SPARES.md. I opened nothing else in the FR repo, in other repos or in any memory, notes, handover or assessment files. I didn't search other sessions' transcripts. I ran no git commands and installed and downloaded nothing.
