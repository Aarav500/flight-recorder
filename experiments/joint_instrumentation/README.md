# Alarm log, live split and rebuild check

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

`instrument.py` records what a detector did during a training run, so that someone else can rebuild every alarm
later. It says nothing about whether a detector works. It hasn't run in a trainer yet, only on made-up runs.

| Part | Writes | Rule |
|---|---|---|
| `SplitSink(folder, channels)` | `observed.jsonl`, `evaluation.jsonl` | A sink for `flightrecorder.Recorder`. Frames and detector events go to the first file. Every other event goes to the second, oracle events included. A frame may hold the recorder's own fields and the channels you declare, one number each. Anything else is refused |
| `AlarmLog(path, ...)` | `alarms.jsonl` | One line per detector: at the first score strictly above its frozen threshold, or at the run's end with step -1 |
| `pack(run_folder, thresholds, out)` | those three files, `thresholds.json`, `MANIFEST.sha256` | Refuses an existing folder, and a string under any name but the few known text fields (`STRINGS`) |
| `verify(out, detectors, code)` | nothing | Replays each detector over the packed frames. An empty list means that every alarm line came out again |

A detector follows `experiments/DETECTOR_CONTRACT_1212.md` section 2: `channels`, `reset()` and `update(step,
values)`.

```python
channels = [c for d in detectors for c in d.channels]      # every value a detector reads
sink = SplitSink(folder, channels)                         # one folder per run
recorder = Recorder(geometry_detector, sinks=[sink])
with AlarmLog(folder / "alarms.jsonl", run=random_hex_id, thresholds="thresholds.json", code={"d1": "d1.py"},
              commit=git_commit, usd_per_h=price, action="log_only") as log:
    ...
    log.step("d1", step, score, seconds=scoring_seconds)   # every step, for every detector
sink.close()
```

## What to know before using it

- The contract's oracle channels, schedule channels and run labels can't be declared, with or without `raw.` in
  front. That part is a list of names. If you declare an oracle value under a name of your own, nothing here can
  tell.
- The action (`alert`, `abstain` or `log_only`) is fixed when the log opens, before any score exists.
- `verify` rebuilds the step, the score and the last step seen, and checks the threshold, both hashes and the cost
  sum. It can't rebuild the run id, the commit, the action, the hourly price, the time or `cost_s`. It only checks
  that every line gives the same run, commit, action and price.
- `pack` can't see text that's stored as numbers, or read what a known text field says.
- A run that dies leaves no line for a detector that hadn't alarmed. `verify` then says that the run didn't end.
- A score that isn't finite counts as no score, so it never alarms.
- `seconds` includes a held-out judge's time and leaves out the oracle's. The caller measures it.
- Existing files are never overwritten. A relaunch needs a new folder.
- A wrong call raises `Refused`. A paid job should decide beforehand whether that stops the run or is only logged.
- J5 has its own exporter (`experiments/j5_train/export_j5.py`), and this folder doesn't replace it. For its frames,
  call `rebuild(((row["step"], row["signals"]) for row in one_run), make_detector, threshold)` per run. A name that
  isn't in `signals` is refused.

Tests: `python -B -m pytest experiments/joint_instrumentation/tests`.
