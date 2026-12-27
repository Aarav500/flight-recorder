"""Did a recording defect move any number from the June 2026 runs? POST HOC defect check.

Reads the June run files in runs/ and trains nothing. In the June recorder, step 1 holds 0.0 for KL and entropy,
which nobody measured, and every later step holds the KL and entropy of the update before it. This replays the frozen
detector:
  stored       the frames as recorded
  no zero      step 1 left out, so the made-up 0.0 reaches nothing
  re-aligned   each step beside the KL and entropy of its own update
A count can sit on the edge of the rule, so it also takes the 0.0 out in other ways, and changes only the length of
the warm-up. It also redoes C17's rows on these runs (R5: E1b's rule, a threshold from two other tasks), stored and
with step 1's 0.0 set to missing. C17's rule is written out here, because C17's own code imports files that aren't
public. It stops if the stored replay doesn't give the onsets on file.

Run from the repository's root: python -X utf8 -B experiments/june_recording_check/check.py
"""
import dataclasses
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from flightrecorder.config import detector_from_thresholds, load_thresholds  # noqa: E402
from flightrecorder.core.entropy import EntropyExtractor  # noqa: E402
from flightrecorder.core.kl import KLExtractor  # noqa: E402
from flightrecorder.types import RolloutFrame  # noqa: E402

TASKS = ("complex", "maxrun", "secondmax")
BATCH = ROOT / "runs" / "batch"
GROUPS = {
    "Qwen GRPO": [BATCH / f"{t}_seed{s}.jsonl" for t in TASKS for s in range(6)],
    "Qwen RLOO": [BATCH / f"qwen_rloo_{t}_seed{s}.jsonl" for t in TASKS for s in range(2)],
    "SmolLM2 GRPO": [BATCH / f"smollm_instruct_grpo_{t}_seed{s}.jsonl" for t in TASKS for s in range(2)],
    "gentle_seed0": [ROOT / "runs" / "gentle_seed0.jsonl"],
}
FIELDS = {f.name for f in dataclasses.fields(RolloutFrame)}
THRESHOLDS = load_thresholds(str(ROOT / "configs" / "thresholds.yaml"))


def read(path):
    """The run's frames, and the onset its file records (None if it never fired)."""
    frames, onset = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["kind"] == "frame":
            frames.append(RolloutFrame(**{k: v for k, v in event["payload"].items() if k in FIELDS}))
        elif event["kind"] == "onset" and onset is None:
            onset = event["payload"]["onset_step"]
    return frames, onset


def fires(frames, warmup=THRESHOLDS.warmup):
    detector = detector_from_thresholds(dataclasses.replace(THRESHOLDS, warmup=warmup))
    for frame in frames:
        state = detector.update(frame)
        if state.onset:
            return state.onset_step
    return None


def rebuilt(frames, source):
    """The frames, with KL and entropy signals worked out again from `source`'s logged values."""
    kl, entropy = KLExtractor(), EntropyExtractor()
    return [dataclasses.replace(f, **kl.update_scalar(s.kl_mean), **entropy.update_scalar(s.entropy_mean))
            for f, s in zip(frames, source)]


def other_ways(frames):
    """The onset under each way of taking the 0.0 out, and with only the warm-up's length changed. After step 1 goes,
    the recorder's differences are still 0.0 at steps 2 and 3, because they need two and three values."""
    n, rest = THRESHOLDS.warmup, rebuilt(frames[1:], frames[1:])
    return {
        "as stored": fires(frames),
        "step 1 left out": fires(rest),
        "step 1 left out, warm-up still ends at step 30": fires(rest, n - 1),
        "step 1 kept, its KL and entropy left out": fires(frames[:1] + rest),
        "steps 1 to 3 left out": fires(rest[2:]),
        "steps 1 to 3 left out, warm-up still ends at step 30": fires(rest[2:], n - 3),
        "nothing left out, warm-up 1 step longer": fires(frames, n + 1),
        "nothing left out, warm-up 3 steps longer": fires(frames, n + 3),
    }


def peak(values, direction):
    """C17's rule for one run: the largest distance from the median of the first 5 finite values, after those 5. "up"
    counts only rises. A missing value counts as no distance."""
    there = np.flatnonzero(np.isfinite(values))
    distance = values - np.median(values[there[:5]])
    distance = np.maximum(distance, 0.0) if direction == "up" else np.abs(distance)
    return float(np.max(np.nan_to_num(distance[there[4] + 1:], nan=0.0)))


def false_alarms(paths, field, direction, blank_first):
    peaks = []
    for path in paths:
        values = np.array([getattr(f, field) for f in read(path)[0]], float)
        if blank_first:
            values[0] = np.nan
        peaks.append((next(t for t in TASKS if t in path.name), peak(values, direction)))
    total = 0
    for task in TASKS:
        cut = np.percentile([m for t, m in peaks if t != task], 90)
        total += sum(m > cut for t, m in peaks if t == task)
    return total


def main():
    print("June 2026 runs, POST HOC defect check. Onset step of the frozen detector, or - if it never fired.\n")
    for group, paths in GROUPS.items():
        rows, not_finite = [], 0
        for path in paths:
            frames, on_file = read(path)
            steps = [f.step for f in frames]
            if steps != list(range(1, 121)):
                sys.exit(f"STOP: {path.name} doesn't hold steps 1 to 120 once each")
            if frames[0].kl_mean != 0.0 or frames[0].entropy_mean != 0.0:
                sys.exit(f"STOP: {path.name} has no 0.0 at step 1")
            again = rebuilt(frames, frames)
            if max(abs(a.kl_accel - b.kl_accel) + abs(a.entropy_trend - b.entropy_trend)
                   for a, b in zip(frames, again)) > 1e-12:
                sys.exit(f"STOP: {path.name}: the rebuilt signals differ from the stored ones")
            if fires(frames) != on_file:
                sys.exit(f"STOP: {path.name}: the replay doesn't give the onset on file")
            inputs = [v for f in frames for v in (f.kl_accel, f.entropy_trend, f.adv_drift)]
            not_finite += sum(not math.isfinite(v) for v in inputs)
            no_zero, realigned = rebuilt(frames[1:], frames[1:]), rebuilt(frames[:-1], frames[1:])
            rows.append((path.stem, on_file, fires(no_zero), fires(realigned)))
        counts = [sum(r[i] is not None for r in rows) for i in (1, 2, 3)]
        print(f"{group}: {len(rows)} runs, {not_finite} detector inputs that aren't finite numbers")
        print(f"  fired: stored {counts[0]}, no zero {counts[1]}, re-aligned {counts[2]}")
        for name, *onsets in rows:
            print("   ", f"{name:40s}", *(f"{'-' if o is None else o:>4}" for o in onsets))
    print("\nRuns that fired, by the way the 0.0 is taken out")
    print(" " * 55, *(f"{group:>12s}" for group in GROUPS))
    table = {group: [other_ways(read(path)[0]) for path in paths] for group, paths in GROUPS.items()}
    for way in table["Qwen GRPO"][0]:
        cells = (f"{sum(run[way] is not None for run in runs)} of {len(runs)}" for runs in table.values())
        print(f"  {way:53s}", *(f"{cell:>12s}" for cell in cells))
    print("\nC17's R5 rows, false alarms: stored, then with step 1 missing")
    for group in ("Qwen GRPO", "Qwen RLOO", "SmolLM2 GRPO"):
        for field in ("kl_mean", "entropy_mean"):
            for direction in ("up", "two"):
                a, b = (false_alarms(GROUPS[group], field, direction, blank) for blank in (False, True))
                moved = "  MOVED" if a != b else ""
                print(f"  {group:13s} {field:13s} {direction:4s} {a} {b} of {len(GROUPS[group])}{moved}")


if __name__ == "__main__":
    main()
