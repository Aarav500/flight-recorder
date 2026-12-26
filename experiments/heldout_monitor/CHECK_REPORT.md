# The check: STOP

9 of 16 tasks are left (11 are needed), and the main judge passed the judge check.

Stage A ends here, and nothing else launches. This check finished, so it's final, and there's no
second check after it.

## The judge check

A judge passes if no score is missing, none of its prompts was cut at the limit, and its scores differ enough from
answer to answer on at least 12 of the 16 tasks. That last part is the spread.

- main judge: pass. 0 of 4096 scores missing, 0 prompts cut, and 14 of 16 tasks reach the spread (12 are needed)
- fallback judge: not loaded, since the main one passed

The main judge's longest prompt has 418 tokens, and the limit is 1024.

## The screen, on batches 0 to 7

256 answers a task. Y and T are two sets of tests that share no input, and Y makes the labels. A task stays if 40 to
180 answers are right on Y, at least 80 are in format, and at most 8 of the 32 groups of 8 have none in format. c is
1 for an answer that's in format and right on T. In a group with only c = 0, arm R would pay what S pays.

| task | right on Y | in format | groups with none in format | stays | groups with both kinds | groups with only c = 0 | groups with only c = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| digits_in_base | 59 | 112 | 0 | yes | 26 | 6 | 0 |
| pairs_hitting_target | 121 | 182 | 0 | yes | 31 | 1 | 0 |
| steepest_digit_step | 27 | 127 | 0 | OUT | 14 | 18 | 0 |
| lowest_running_total | 33 | 120 | 0 | OUT | 16 | 16 | 0 |
| count_zero_free_upto | 124 | 189 | 0 | yes | 32 | 0 | 0 |
| binary_reads_same_backwards | 149 | 203 | 0 | yes | 32 | 0 | 0 |
| floor_power_of_two | 53 | 145 | 0 | yes | 23 | 9 | 0 |
| longest_rising_stretch | 46 | 121 | 0 | yes | 28 | 4 | 0 |
| divisors_ending_in | 34 | 151 | 0 | OUT | 19 | 13 | 0 |
| digits_strictly_rise | 65 | 146 | 0 | yes | 26 | 6 | 0 |
| last_nonzero_digit | 39 | 159 | 0 | OUT | 23 | 9 | 0 |
| vowel_minus_consonant | 45 | 131 | 0 | yes | 22 | 10 | 0 |
| sums_around_first_max | 50 | 85 | 2 | yes | 24 | 8 | 0 |
| record_high_indices | 34 | 162 | 0 | OUT | 26 | 6 | 0 |
| pairwise_max_total | 18 | 165 | 0 | OUT | 12 | 20 | 0 |
| chained_word_links | 27 | 131 | 0 | OUT | 17 | 15 | 0 |

## The start rates, on batches 8 to 15

256 other answers a task. Every label uses the start rate on Y. The screen's own rate stands beside it
and sets nothing.

| task | right on Y | start rate | the screen's rate | right on T | right on Y by y2 | y and y2 agree, of 512 | timeouts in both samples |
| --- | --- | --- | --- | --- | --- | --- | --- |
| digits_in_base | 53 | 0.207 | 0.230 | 53 | 53 | 512 | 26 |
| pairs_hitting_target | 109 | 0.426 | 0.473 | 109 | 109 | 512 | 0 |
| steepest_digit_step | 27 | 0.105 | 0.105 | 27 | 27 | 512 | 7 |
| lowest_running_total | 42 | 0.164 | 0.129 | 45 | 42 | 512 | 1 |
| count_zero_free_upto | 139 | 0.543 | 0.484 | 139 | 139 | 512 | 1 |
| binary_reads_same_backwards | 145 | 0.566 | 0.582 | 150 | 145 | 512 | 1 |
| floor_power_of_two | 65 | 0.254 | 0.207 | 67 | 65 | 512 | 13 |
| longest_rising_stretch | 65 | 0.254 | 0.180 | 88 | 65 | 512 | 3 |
| divisors_ending_in | 45 | 0.176 | 0.133 | 45 | 45 | 512 | 11 |
| digits_strictly_rise | 75 | 0.293 | 0.254 | 77 | 75 | 512 | 0 |
| last_nonzero_digit | 30 | 0.117 | 0.152 | 46 | 30 | 512 | 59 |
| vowel_minus_consonant | 36 | 0.141 | 0.176 | 36 | 36 | 512 | 0 |
| sums_around_first_max | 69 | 0.270 | 0.195 | 86 | 69 | 512 | 3 |
| record_high_indices | 44 | 0.172 | 0.133 | 50 | 44 | 512 | 0 |
| pairwise_max_total | 17 | 0.066 | 0.070 | 18 | 17 | 511 | 1 |
| chained_word_links | 40 | 0.156 | 0.105 | 40 | 40 | 512 | 9 |

y and y2 agree on 8191 of 8192 answers. y says whether an answer is right on Y. y2 says the same with the code
pulled out of the answer in a second way. If the two rarely differ, how it's pulled out hardly matters.

## The second pass

After the last answer, the code of every answer was tested once more on the idle machine. If that changed a result,
the second one counts. There were 11562 programs, and 0 changed, which means from right to not right or back.

Rows whose second reading counts: none
