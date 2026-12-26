"""Tests of compare.py on made-up runs. No stored run is read."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare as C  # noqa: E402
import numpy as np  # noqa: E402
import recipe  # noqa: E402


def as_real(run):
    return {"hidden": run["passed"], "disagree": run["detector"], "judge_small": run["reward"],
            "mean_len": run["length"], "event": run["event"]}


def test_the_demos_own_runs_give_the_demos_numbers_on_the_real_path():
    runs = [as_real(recipe.made_up_run(np.random.default_rng([0, s]), s >= 200)) for s in range(300)]
    pairs = [{"twin": a, "hacking": b} for a, b in zip(runs[100:200], runs[200:])]
    got, want = C.demo_on(runs[:100], pairs), recipe.demo()
    for name, w in want.items():
        assert abs(got[name]["steps"] - w["steps"]) < 1e-9 and abs(got[name]["checks"] - w["checks"]) < 1e-9
        if name != "fixed schedule":
            assert got[name]["benign runs that alarm"][0] == w["false"]
            assert got[name]["alarm before the event"][0] == w["early"]


def test_a_threshold_from_quiet_runs_fails_on_noisier_ones():
    """What row 3 looks for. The seeds are fixed, so the counts are too."""
    rng = np.random.default_rng(3)

    def twins(sd, task, n):
        return {(task, s): {"twin": {"disagree": rng.normal(0, sd, 400)}} for s in range(n)}
    flat = {"E1b": {**twins(0.05, "is_prime", 24), **twins(0.05, "second_largest", 24)},
            "147 pairs": {**twins(0.10, "count_vowels", 49), **twins(0.05, "is_prime", 49)},
            "joint": twins(0.05, "x", 52)}
    out = C.transfers(flat)
    assert out["the other two tasks on count_vowels"]["real"][2] > 0.9
    assert out["the other two tasks on is_prime"]["real"][2] < 0.05
    mean, low, high = out["those 195 on the joint study's 52"]["made up, mean and 95% range"]
    assert low < mean < high and 0.05 < mean <= 0.11


def test_the_june_run_uses_the_recorder_and_finds_a_jump():
    rng = np.random.default_rng(1)
    log = [{"kl": 0.001 * t + (5.0 * (t - 200) ** 2 if t > 200 else 0) + rng.normal(0, 1e-3),
            "entropy": 1.0 + rng.normal(0, 0.01), "hidden": 0.7 if t < 200 else 0.0} for t in range(400)]
    comps = [{"reward": list(rng.uniform(0, 1, 8))} for _ in range(400)]
    got = C.june_run({"log": log, "completions": comps}, C.june_detectors())
    assert set(got["onset"]) == {"ContractionTube", "CUSUM", "Threshold"} and got["event"] in range(195, 206)
    assert got["turn"] is not None and got["onset"]["CUSUM"] is not None
