# Did the June recorder's faults move a published number?

POST HOC defect check on the June 2026 runs. It trains nothing, reads the files already in `runs/`, and was written
after those runs' results were known. It changes no earlier result.

The general TRL adapter (`flightrecorder/adapters/trl.py`) has two faults:

1. It keeps one reward batch. With more than one reward call per update, all but the last are lost.
2. It fills in 0.0 for KL and entropy before the trainer has logged any, and it repeats an old value with no sign that
   it's old.

**Which results used it.** Only the June runs, through `flightrecorder/repro/trl_grpo_qwen.py`. E1, E1b, the 147 pairs
and every later study have their own logger, which doesn't import this adapter.

**The lost batches: none.** The June runs made one reward call per update, on one process, with no gradient
accumulation. The check confirms that each file holds steps 1 to 120 once each.

**The 0.0: in every June run, at step 1.** Later steps also hold the KL and entropy of the update before, which is the
order in which the trainer logs them. `out/check.txt` has every run. The number of runs in which the frozen detector
fired:

| Runs | As stored | Without the 0.0 | Without it, and each step beside its own KL and entropy |
|---|---|---|---|
| Qwen GRPO, 18 | 10 | 10 | 10 |
| Qwen RLOO, 6 | 0 | 0 | 0 |
| SmolLM2 GRPO, 6 | 0 | 1 | 1 |
| `gentle_seed0` | 1 | 1 | 1 |

So the "10 of 18" stands. One of those ten onsets moves, from step 82 to 92 or 96, and the other nine move by one step
at most. The SmolLM2 "0/6 fire" does depend on the made-up 0.0. In C17's rows on these runs, one count of the twelve
moves: entropy, upward, 2 to 3 of 18. That row gives no reading either way.

The missing-value fault in the detectors touched none of these runs: every input is a finite number.

    python -X utf8 -B experiments/june_recording_check/check.py
