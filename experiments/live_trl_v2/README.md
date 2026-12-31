# The version 2 adapter inside a real TRL trainer

This runs `flightrecorder/adapters/trl_v2.py` inside TRL 1.14.2 and transformers 5.19.0, and compares its record with
a second one taken inside the trainer. It's a software check on a tiny model with random weights, on CPU, run on
2026-12-27. It says nothing about whether the alarm works, and no study's number comes from it.

**The second record** (`Truth` in `live.py`) comes from the trainer: the reward tensor it goes on with, the advantages
it makes, the advantages in each loss, and each loss's KL and entropy.

**Pass rule.** Rewards are equal value for value as float32, in the same order. Completions, counts, update numbers
and time marks are equal. For a value x, KL and entropy may differ by 1e-7 * (1 + |x|) and advantages by 1e-4 * (1 +
|x|). A KL that wasn't logged has to be marked missing. The rule was written before the runs, in a private note, so
there's no public record of that. `test_checker.py` plants 14 faults and checks that the comparison finds each one.

## What it showed

| | Case | Before the fix | With the fix |
|---|---|---|---|
| 1 | One reward batch per update | pass | pass, 48 rewards |
| 2 | Two batches per update | pass | pass, 48. Version 1 beside it kept 24 of the 48 |
| 3 | One larger batch over two steps | pass | pass, 48 |
| 4 | One batch used for two updates | pass | pass, 12 |
| 5 | KL logged every 5 updates | pass | pass, 48. KL is fresh at updates 6 and 11 only |
| 6 | Evaluations before and during training | **fail** | pass, 24. All 16 evaluation batches stayed out |
| 7 | A short last update | pass | pass, 40 |
| 8 | Stop, then resume | pass | pass, 16 and then 12 |
| 9 | A batch lost, or handed in twice | pass | pass. Both runs stopped at update 3 and said why |
| 10 | A restart with `auto_find_batch_size` | can't happen | can't happen. The trainer refuses the setting |
| 11 | Two processes | pass | pass, 40 |

**The fault in case 6.** Four batches were scored in an evaluation before training. They used up rollout numbers, so
the first training batch was number 4 and not 0. The rewards, KL and entropy were right. The fix is one line, and
`tests/test_trl_adapter_v2.py` has a test for it that fails on the adapter as published in `230be91`.

**`train()` called twice with one adapter.** In the first two runs here the numbers went on from the first training,
and the second one's first frame had an old KL mark. The recorder and the detector remember the first training too, so
the second one's alarm would be judged by the wrong baseline. The adapter now refuses a second `train()`. Make a new
callback, recorder and detector for each. The last test in `test_d.py` checks the refusal, and then a new callback on
the same trainer. Both passed in the third run. It isn't one of the 11.

**Limits.** One version of each package, one tiny model, CPU only. A real model, a graphics card or another version of
TRL could behave differently.

## Files

- `live.py`: the model, the second record and the comparison. `test_a.py` to `test_d.py`: the cases.
- `out/1_before_the_fix/`: the logs with the adapter as published in `230be91`. `out/2_with_the_fix/`: the logs with
  the fixed one. The test files were the same in both. `out/3_second_training_refused/`: the logs after the adapter
  got that refusal, with the last test rewritten. All 10 cases matched again. An earlier launch stopped because scipy
  was missing from the packages. It showed only that case 10 can't happen, and it isn't here.
- The third run used the adapter and the tests as they are here.

## Run it

From the repository's root, with Python 3.13 and the packages in `requirements.txt`. It downloads no model.

    python -B -m pytest -q -p no:cacheprovider experiments/live_trl_v2/test_a.py

Run `test_b.py`, `test_c.py` and `test_d.py` the same way. `test_checker.py` needs only numpy, scipy and pytest, with
the repository's `tests` folder on `PYTHONPATH`.

`run_all.py` runs all five test files and writes one report. It was written after the runs above. On 2026-12-31 it
ran as the last step of `examples/fresh_install.py`, on a new machine and in an environment made from nothing, and
all five passed. The adapter was the same file as in the third run. `out/4_from_nothing/` has the short record:
`fresh.log` and `summary.json` are from that machine, and `light_windows.txt` is the install without TRL on a PC.
The adapter's guide is `flightrecorder/adapters/README.md`.
