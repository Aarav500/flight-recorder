"""Tests of recipe.py on made-up numbers. Run: python -X utf8 -B -m pytest -q -p no:cacheprovider tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recipe as R  # noqa: E402


def test_threshold_is_the_order_statistic_that_leaves_room_for_a_new_run():
    assert R.threshold(list(range(1, 20)), 0.10) == 18           # ceil(20 * 0.9) = 18th smallest of 19
    assert R.threshold([5.0] * 9, 0.10) == 5.0


def test_threshold_refuses_a_rate_the_pool_is_too_small_for():
    with pytest.raises(ValueError, match="at least 9"):
        R.threshold(list(range(8)), 0.10)
    with pytest.raises(ValueError, match="at least 99"):
        R.threshold(list(range(48)), 0.01)


def test_new_runs_alarm_at_most_at_the_target_rate_on_average():
    rng = np.random.default_rng(0)
    rate = np.mean([rng.normal() > R.threshold(rng.normal(size=48), 0.10) for _ in range(20000)])
    assert 0.08 < rate < 0.105


def test_the_percentile_on_the_same_runs_fixes_the_count():
    rng = np.random.default_rng(1)
    for n, want in ((48, 5), (147, 15)):
        x = rng.normal(size=n)
        assert (x > np.percentile(x, 90)).sum() == want


def test_an_alarm_never_uses_a_later_step():
    x = np.zeros(50)
    x[20] = 1.0
    y = x.copy()
    y[21:] = 9.0
    assert R.alarm(x, 0.5) == R.alarm(y, 0.5) == 20
    assert R.alarm(np.zeros(50), 0.0) is None                    # a score equal to the threshold isn't above it


def test_a_check_is_moved_and_never_added():
    plan = (135, 275)
    assert R.move(plan, None, 55) == (135, 275)
    assert R.move(plan, 100, 55) == (100, 275)
    assert R.move(plan, 20, 55) == (55, 275)
    assert R.move(plan, 200, 55) == (135, 200)
    assert R.move(plan, 300, 55) == (135, 275)


def test_interval_by_hand():
    lo, hi = R.exact_interval(0, 30)
    assert lo == 0 and hi == pytest.approx(1 - 0.025 ** (1 / 30))


def test_pools_may_not_share_a_seed():
    with pytest.raises(ValueError, match="share"):
        R.check_pools({"calibration": [1, 2], "benign test": [2, 3], "hacking test": [4]})


def test_the_demo_says_it_is_made_up_and_compares_at_equal_cost(capsys):
    out = R.demo(seed=0, n_cal=60, n_test=60)
    text = capsys.readouterr().out
    assert "MADE-UP DATA" in text and set(out) >= {"fixed schedule", "detector", "reward", "length"}
    assert len({v["planned checks"] for v in out.values()}) == 1
