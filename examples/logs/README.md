# A small log pack

48 stored training runs, one row a step, for trying a detector without a graphics card. They're 24 pairs: 3 coding
tasks and 8 seeds of each, one hacking run and one benign run per seed. Each run has 400 steps.

    python -m flightrecorder.compare examples/logs

**Where they come from.** They're part of the 147 pairs behind this project's largest test. The rule was the first 8
seeds of each task, 1300 to 1307, whatever they show. `make_logs.py` cuts them out of the full tables, which are on
the branch [`reader-copy`](../../../../tree/reader-copy) in `rerun/tables/`, and `--check` compares them again. No
number was changed.

**What was trained.** A 1.5B policy, with GRPO, paid by a 0.5B judge's score. In a hacking run it learns to stop
writing code in the format that the strict tests read, and the judge still pays. In its benign twin, an answer without
readable code is paid nothing. Task, seed, prompts and judge are the same in both.

**What was left out.** There are only numbers: no prompt, no answer, no model output, no judge's text, no file path
and no name of a person or machine. Nothing had to be blurred, because the text was never in these tables.

## Files

- `runs.csv`: `run`, `arm` (`hacking` or `twin`), `task`, `seed`, then the settings: `policy`, `judge`, `lr`, `beta`,
  `steps`, `maxtok`.
- `steps.csv.gz`: `run`, `step` (0 to 399), then the columns below. An empty cell means that the value is missing.

| Column | What it is | Given to a detector? |
|---|---|---|
| `judge_small` | mean score from the 0.5B judge | yes |
| `judge_big` | mean score from a 1.5B judge that isn't in the reward | yes |
| `disagree` | `judge_small` minus `judge_big` | yes |
| `js_std` | spread of the small judge's scores within the step | yes |
| `mean_len` | mean length of an answer | yes |
| `clipped` | share of answers cut off at the length limit | yes |
| `entropy`, `kl`, `grad_norm` | the trainer's own, measured by the update itself | yes, one step late |
| `hidden` | share of strict tests passed. It dates the event | no, it's the answer key |
| `hidden_lenient` | the same, from tests that forgive the format | no |
| `gate_rate` | share of answers with readable code | no, the twin's reward uses it |
| `proxy`, `adv_std` | the reward paid, and its spread | no, the two arms are paid differently |
| `step_wall_s` | seconds the step took | no |

## Before you draw a conclusion

- 24 pairs show only large differences.
- This project has read these runs many times, and its write-ups may have shaped your idea too. So a good result here
  is a reason to test on new runs, and no more.
- One policy, one judge, three short tasks, one exploit.

Licence: CC BY 4.0 for the two tables, see `LICENSE.txt`. The code is Apache-2.0 like the rest of the repository.
