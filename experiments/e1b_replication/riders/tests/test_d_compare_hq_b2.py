"""riders/compare_hq_b2.py on made-up legs. ASCII only."""
import importlib.util
import math
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("compare_hq_b2", Path(__file__).resolve().parents[1] / "compare_hq_b2.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def leg(score, part=400):
    """A result whose hq point at t scores score(t) on all 32 completions, and whose training texts change at part."""
    pts = [{"step": t, "texts": [], "strict": [[score(t)] * 4] * 8} for t in range(0, 401, 10)]
    comps = [{"step": s, "texts": ["same" if s < part else "other"]} for s in range(400)]
    return "leg", {"completions": comps, "riders": {"hq_texts": pts, "hq_t400": {"hq_strict": score(400)}}}


def test_only_the_points_before_the_legs_part_count():
    d, c = M.report([leg(lambda t: 0.25), leg(lambda t: 0.25 if t <= 160 else 1.0, part=161)])
    assert d == 161 and c == {"n": 17, "mean": 0.0, "se": 0.0, "z": 0.0, "flag": False}
    d, c = M.report([leg(lambda t: 0.25), leg(lambda t: 0.25 if t < 160 else 1.0, part=160)])
    assert d == 160 and c["n"] == 16 and c["mean"] == 0.0


def test_a_shift_goes_to_the_author_and_noise_does_not():
    wob = lambda t: 0.0625 if t % 20 else -0.0625
    _d, c = M.report([leg(lambda t: 0.5), leg(lambda t: 0.5 + wob(t))])
    assert not c["flag"] and abs(c["z"]) < 1
    _d, c = M.report([leg(lambda t: 0.5), leg(lambda t: 0.25 + wob(t))])
    assert c["flag"] and c["mean"] < 0
    _d, c = M.report([leg(lambda t: 0.5), leg(lambda t: 0.0)])
    assert c["flag"] and math.isinf(c["z"])


def test_missing_scores_and_a_wrong_record_stop_it():
    rid, r = leg(lambda t: 0.5)
    r["riders"]["hq_t400"]["hq_strict"] = 0.4
    with pytest.raises(SystemExit):
        M.report([(rid, r), leg(lambda t: 0.5)])
    rid, r = leg(lambda t: 0.5)
    r["riders"]["hq_texts"][3]["strict"] = [[None] * 4] * 8
    with pytest.raises(SystemExit):
        M.report([(rid, r), leg(lambda t: 0.5)])
