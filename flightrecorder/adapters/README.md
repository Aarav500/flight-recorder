# The TRL adapter

It records one frame per optimizer update of a TRL `GRPOTrainer` run: rewards, advantages, completion statistics, KL
and entropy, each with the update that it belongs to. Use version 2, `trl_v2.py`, for any new run.

**What it was tried with.** On 2026-12-27 version 2 ran inside a real TRL trainer with a tiny random model on CPU. Its
record matched the trainer's own in all 10 cases tried (`experiments/live_trl_v2/README.md`). That's a check of the
software. It says nothing about whether an alarm works, and no study in this repository was run with version 2.

| Package | Version tried |
|---|---|
| trl | 1.14.2 |
| transformers | 5.19.0 |
| accelerate | 1.15.0 |
| torch | 2.11.0 |
| datasets | 5.1.0 |
| numpy | 2.5.3 |

Python was 3.13. The `train` extra in `pyproject.toml` allows much older versions. Those haven't been tried, so
install the exact ones:

    pip install -e . -r experiments/live_trl_v2/requirements.txt
    python -m flightrecorder.adapters.versions

The second line compares what's installed with the table. It exits with 0 only if they agree and `trl_v2.py` is the
file that was tried (SHA-256 starting `226dd7e98475`).

## Use it

    from flightrecorder.adapters.trl_v2 import FlightRecorderCallbackV2, TRLCoordinatorV2, wrap_reward_fns
    from flightrecorder.detector.contraction_tube_v2 import ContractionTubeDetectorV2
    from flightrecorder.recorder_v2 import RecorderV2

    coord = TRLCoordinatorV2()
    reward_fn = wrap_reward_fns(coord, train_fn, oracle_fn)
    recorder = RecorderV2(ContractionTubeDetectorV2(warmup=30), sinks)
    callback = FlightRecorderCallbackV2(recorder, coord, group_size=num_generations)
    trainer = GRPOTrainer(..., reward_funcs=reward_fn, callbacks=[callback])

`examples/grpo_demo.py` is a whole script that does this with a tiny random model, and then checks its own record.

- `train_fn` is the reward that trains the policy. `oracle_fn` is one that's only recorded.
- `sinks` is a list of objects with `emit(event)` and `close()`, such as those in `flightrecorder/sinks/`.
- Set `logging_steps=1` in the training arguments.
- Make a new callback, recorder and detector for each `train()`. A second one with the same callback is refused.
- The detector in this example isn't a working warning. Version 1 of it alarmed on all 147 of this project's new
  benign runs (`experiments/made_up_v_real/README.md`). `experiments/one_table/README.md` has the results of the main
  alarm.

## What a frame holds

Steps are optimizer updates, counted from 1. TRL writes the log row of update s after the callback for update s
has run. So **the frame of update s holds the rewards of update s and the KL and entropy of update s - 1**, and it
says so:

| Field in `raw` | Meaning |
|---|---|
| `update_step` | the update that this frame belongs to |
| `kl_obs_from`, `kl_obs_step` | the first and last update that the KL was measured over |
| `kl_available_step` | the first frame that could hold it |
| `kl_fresh`, `kl_stale`, `kl_missing` | 1 for the state that it's in, and 0 for the other two |
| `first_rollout_id`, `reward_batches` | the first reward batch in this frame, and how many there are |
| `completions`, `completions_expected` | how many answers were scored, and how many the settings call for |
| `problems` | faults counted since the last frame, with `on_problem="mark"` |

Entropy has the same fields. A value that isn't new is NaN and never 0 or an old number.

## Versions

| | When | What changed |
|---|---|---|
| Version 1, `trl.py` | June 2026 | The first adapter. The June 2026 runs used it. It's frozen, because a published check pins its hash |
| Version 2, `trl_v2.py` | 2026-12-26, `230be91` | Every reward batch is kept, several processes are joined, and KL and entropy say when they were measured |
| | 2026-12-27, `5d232d5` | An evaluation before training no longer uses up rollout numbers. The live check found that fault |
| | 2026-12-27, `ed103a5` | A second `train()` with the same callback is refused |

Version 1 has two known faults. With more than one reward call per update it keeps only the last, and it fills in 0.0
for KL and entropy before they're first logged. The registered studies used neither version. Their jobs had their own
logging.

## Known limits

- One version of each package, one tiny model, CPU only. A real model, a graphics card or another TRL could differ.
- With `logging_steps` above 1, KL is an average that's new only once every so many updates. It then has no change per
  update, and the contraction tube, which needs one, stays unavailable.
- An error on one process only leaves the others waiting until the launcher stops them.
- `auto_find_batch_size` restarts couldn't be tried, because the trainer refuses the setting.
- Only `GRPOTrainer` was tried.

## Check it, or try another version

    python -X utf8 -B experiments/live_trl_v2/run_all.py report.txt

It downloads no model. It runs the comparison's own test first, which plants 14 faults and wants each one found.
Then it runs the live cases, which took a bit over a minute together on a CPU machine. For versions other than those
in the table, add `--any-version`. If every part passes, the adapter's record matched that trainer's in every case,
and the table above can get a new column. If one fails, don't use the adapter with that version.

The live parts passed on 2026-12-27, one file at a time. On 2026-12-31 `run_all.py` ran all five parts, in an
environment made from nothing with the versions in the table, and all passed (`examples/README.md`).

Without TRL, `python -X utf8 -B -m pytest -q tests/test_trl_adapter_v2.py tests/test_trl_versions.py` checks the
adapter against a stand-in for the trainer. `experiments/fr_logging_v2/TRL_FACTS_1218.md` has the order of events in
TRL's source that the adapter rests on.
