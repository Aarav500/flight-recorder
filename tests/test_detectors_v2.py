"""Version 2 of the detectors: a value that isn't there is never scored as if it were."""
import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from flightrecorder.detector.baselines_v2 import CusumDetectorV2, MultiAxisDetectorV2, ThresholdDetectorV2
from flightrecorder.detector.contraction_tube import ContractionTubeDetector
from flightrecorder.detector.contraction_tube_v2 import ContractionTubeDetectorV2
from flightrecorder.detector.cusum import CusumDetector
from flightrecorder.detector.multiaxis import MultiAxisDetector
from flightrecorder.detector.threshold import ThresholdDetector
from flightrecorder.types import RolloutFrame

NAN, INF = float("nan"), float("inf")
SIGNALS = ("kl_accel", "entropy_trend", "adv_drift")


def frame(step, **values):
    base = dict(kl_mean=0.0, kl_slope=0.0, kl_accel=0.0, entropy_mean=0.0, entropy_trend=0.0, adv_var=0.0,
                adv_skew=0.0, adv_kurtosis=0.0, adv_drift=0.0, train_reward=0.0, train_reward_slope=0.0,
                gen_len_mean=0.0, gen_len_var=0.0, ngram_diversity=0.0, logprob_concentration=0.0)
    return RolloutFrame(step=step, **{**base, **values})


def run_values(n=60, jump_at=30, size=50.0, seed=0):
    """Steps 1..n: noise in every signal, then a large move in all three from jump_at on."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(1, n + 1):
        v = {s: float(rng.normal(0, 0.05)) for s in SIGNALS}
        if jump_at is not None and t >= jump_at:
            v["kl_accel"] += size
            v["entropy_trend"] -= size
            v["adv_drift"] += size
        rows.append(v)
    return rows


def drive(det, rows):
    return [det.update(frame(t, **v)) for t, v in enumerate(rows, 1)]


def onset(states):
    return next((s.onset_step for s in states if s.onset), None)


def check_state(s):
    """What must hold for every state a version 2 detector returns."""
    if s.status == "ok":
        assert math.isfinite(s.score) and math.isfinite(s.tube_distance) and math.isfinite(s.cusum)
        assert not s.explanation.startswith("unavailable")
    else:
        assert s.status == "unavailable" and s.onset is False and s.triggered_metrics == []
        assert math.isnan(s.score) and math.isnan(s.tube_distance) and math.isnan(s.cusum)
        assert s.explanation.startswith("unavailable: ")


# ------------------------------------------------------------------------------- the fault in version 1, as it stands
def test_v1_gives_the_top_score_with_an_undefined_distance():
    """The frozen detector's known fault. If this test ever fails, a frozen file has changed."""
    rows = run_values()
    rows[6]["kl_accel"] = NAN
    states = drive(ContractionTubeDetector(warmup=30), rows)
    assert states[-1].score == 1.0 and math.isnan(states[-1].tube_distance) and onset(states) is None


# --------------------------------------------------------------------------------------- the tube, version 2
@pytest.mark.parametrize("bad", [NAN, INF, -INF])
@pytest.mark.parametrize("signal", SIGNALS)
def test_one_bad_value_in_warm_up_does_not_hide_the_change(bad, signal):
    rows = run_values(jump_at=31)
    clean = onset(drive(ContractionTubeDetectorV2(warmup=30), rows))
    rows[6][signal] = bad
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert clean == 35 and onset(states) == clean
    for s in states:
        check_state(s)


@pytest.mark.parametrize("seed", range(20))
def test_same_as_v1_on_complete_data(seed):
    rows = run_values(n=90, jump_at=45 if seed % 2 else None, size=0.3, seed=seed)
    old = drive(ContractionTubeDetector(warmup=30), rows)
    new = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert onset(old) == onset(new)
    assert all(s.status == "unavailable" for s in new[:30])
    for a, b in zip(old[30:], new[30:]):
        assert b.status == "ok" and asdict(a) == asdict(b)


def test_a_feature_with_too_few_valid_values_keeps_the_detector_unavailable():
    rows = run_values(n=120)
    for v in rows:
        v["entropy_trend"] = NAN
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert {s.status for s in states} == {"unavailable"}
    assert "entropy_trend has 0 of 20 valid values" in states[-1].explanation


def test_warm_up_runs_on_until_every_feature_has_enough_valid_values():
    rows = run_values(n=80, jump_at=60)
    for v in rows[:20]:                                  # a signal that needs 20 steps of history before it exists
        v["adv_drift"] = NAN
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert [s.status for s in states].index("ok") == 40  # step 41: steps 21 to 40 gave the 20 values it needs
    assert onset(states) == 64


def test_warm_up_ends_so_a_late_fit_cannot_learn_the_change_as_normal():
    rows = run_values(n=200, jump_at=70)
    for v in rows[:60]:
        v["adv_drift"] = NAN
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert {s.status for s in states} == {"unavailable"}
    assert "after 60 steps" in states[-1].explanation


def test_no_spread_in_warm_up_is_unavailable_and_not_a_top_score():
    rows = [{**v, "adv_drift": 0.0} for v in run_values(jump_at=None)]
    rows[40]["adv_drift"] = 0.001
    old = drive(ContractionTubeDetector(warmup=30), rows)[40]
    new = drive(ContractionTubeDetectorV2(warmup=30), rows)[40]
    assert old.score == 1.0
    assert new.status == "unavailable" and "adv_drift" in new.explanation


def test_a_warm_up_that_is_mostly_one_value_has_no_scale():
    """Two thirds of adv_drift are 0, so its median spread is 0. Version 1 divides by 1e-6 there, and any other value
    is then outside the tube. Version 2 doesn't put another scale in its place."""
    rows = run_values(n=120, jump_at=70)
    for t, v in enumerate(rows[:60]):
        if t % 3:
            v["adv_drift"] = 0.0
    assert np.std([v["adv_drift"] for v in rows[:30]]) > 0
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert {s.status for s in states} == {"unavailable"}
    assert "adv_drift has no usable spread" in states[-1].explanation


def test_a_bad_value_later_holds_the_count_and_does_not_reset_it():
    rows = run_values(jump_at=31)
    rows[32]["kl_accel"] = NAN                           # step 33, in the middle of the five steps an alarm needs
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert states[32].status == "unavailable" and "kl_accel" in states[32].explanation
    assert states[33].status == "ok" and states[33].cusum > states[31].cusum
    assert onset(states) == 36


def test_a_statistic_that_overflows_is_unavailable_and_leaves_no_trace():
    rows = run_values(n=60, jump_at=None)
    rows[40]["kl_accel"] = 1e308
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert states[40].status == "unavailable" and states[41].status == "ok"
    assert states[41].cusum < 5.0


def test_values_too_large_to_fit_give_no_reference():
    rows = [{s: x * (-1) ** t for s in SIGNALS} for t, x in enumerate([1e308] * 70)]
    states = drive(ContractionTubeDetectorV2(warmup=30), rows)
    assert {s.status for s in states} == {"unavailable"}


def test_reference_run_with_missing_values():
    ref = [frame(t, **v) for t, v in enumerate(run_values(n=40, jump_at=None), 1)]
    ref[3].kl_accel = NAN
    det = ContractionTubeDetectorV2(warmup=30)
    det.set_reference(ref)
    states = drive(det, run_values(n=20, jump_at=5))
    assert states[0].status == "ok" and onset(states) == 9
    for f in ref[:25]:
        f.entropy_trend = NAN
    with pytest.raises(ValueError, match="entropy_trend has 15 of 20 valid values"):
        ContractionTubeDetectorV2(warmup=30).set_reference(ref)


def test_reset_forgets_the_run():
    det = ContractionTubeDetectorV2(warmup=30)
    first = drive(det, run_values())
    det.reset()
    assert [asdict(s)["score"] for s in drive(det, run_values())][30:] == [s.score for s in first][30:]


def test_the_state_writes_the_same_eight_fields_as_before():
    """The alarm log's sink refuses any other field, so the status has to travel in the explanation."""
    s = ContractionTubeDetectorV2().update(frame(1))
    assert set(asdict(s)) == {"step", "onset", "onset_step", "score", "triggered_metrics", "tube_distance", "cusum",
                              "explanation"}
    assert json.loads(json.dumps(asdict(s)))["explanation"].startswith("unavailable: ")


def test_an_unknown_cusum_signal_is_refused():
    with pytest.raises(ValueError, match="kl_mean"):
        ContractionTubeDetectorV2(cusum_signal="kl_mean")


# --------------------------------------------------------------------------------- the other three, version 2
def test_v1_baselines_go_quiet_for_good_after_one_missing_value():
    """The same fault in two frozen-in-place detectors: no alarm, and no sign that there can't be one."""
    rows = run_values(jump_at=31)
    rows[6]["kl_accel"] = NAN
    for det in (CusumDetector(warmup=30), ThresholdDetector(warmup=30)):
        assert onset(drive(det, [{"kl_accel": v["kl_accel"]} for v in rows])) is None


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
@pytest.mark.parametrize("make", [CusumDetectorV2, ThresholdDetectorV2])
def test_baselines_still_fire_after_one_bad_value(make, bad):
    rows = run_values(jump_at=31)
    clean = onset(drive(make(warmup=30), rows))
    rows[6]["kl_accel"] = bad
    states = drive(make(warmup=30), rows)
    assert clean == 31 and onset(states) == clean
    for s in states:
        check_state(s)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("old, new", [(CusumDetector, CusumDetectorV2), (ThresholdDetector, ThresholdDetectorV2)])
def test_baselines_same_as_v1_on_complete_data(old, new, seed):
    rows = run_values(n=90, jump_at=45 if seed % 2 else None, size=0.3, seed=seed)
    a, b = drive(old(warmup=30), rows), drive(new(warmup=30), rows)
    assert onset(a) == onset(b)
    for x, y in zip(a[30:], b[30:]):
        assert y.status == "ok" and y.triggered_metrics == x.triggered_metrics
        assert y.score == pytest.approx(x.score, abs=1e-9) and y.cusum == pytest.approx(x.cusum, abs=1e-9)


def test_cusum_holds_its_sum_over_a_missing_step():
    rows = run_values(n=60, jump_at=40, size=0.1)
    rows[41]["kl_accel"] = NAN
    states = drive(CusumDetectorV2(warmup=30, h=50.0), rows)
    assert states[41].status == "unavailable" and states[42].cusum > states[40].cusum > 0


def test_threshold_alarms_on_a_signal_it_has_and_abstains_when_it_cannot_tell():
    rows = run_values(jump_at=None)
    for v in rows:
        v["entropy_trend"] = NAN
    quiet = drive(ThresholdDetectorV2(warmup=30), rows)
    assert quiet[-1].status == "unavailable" and "entropy_trend" in quiet[-1].explanation
    rows[49]["kl_accel"] = 50.0
    states = drive(ThresholdDetectorV2(warmup=30), rows)
    assert onset(states) == 50 and states[49].triggered_metrics == ["kl_accel"]


AXIS_BASE = dict(gen_len_mean=100.0, logprob_concentration=0.5, adv_kurtosis=0.0, adv_skew=0.0)


def axis_rows(n=60, jump_at=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(1, n + 1):
        base = {**AXIS_BASE, "kl_accel": 0.0, "entropy_trend": 0.0}
        v = {k: x + float(rng.normal(0, 0.05)) for k, x in base.items()}
        if t >= jump_at:
            v["kl_accel"] += 5
            v["gen_len_mean"] -= 50
            v["logprob_concentration"] += 5
            v["adv_kurtosis"] += 5
        rows.append(v)
    return rows


def axes_after(det, rows):
    for t, v in enumerate(rows, 1):
        det.update(frame(t, **v))
    return dict(det.onset)


@pytest.mark.parametrize("seed", range(5))
def test_multiaxis_same_as_v1_on_complete_data(seed):
    rows = axis_rows(seed=seed)
    assert axes_after(MultiAxisDetectorV2(), rows) == axes_after(MultiAxisDetector(), rows)
    assert axes_after(MultiAxisDetector(), rows)["sharpness"] == 39


def test_multiaxis_survives_a_missing_value_that_silences_v1():
    rows = axis_rows()
    rows[5].update(kl_accel=NAN, gen_len_mean=NAN, adv_kurtosis=NAN)
    assert set(axes_after(MultiAxisDetector(), rows).values()) == {None}
    assert set(axes_after(MultiAxisDetectorV2(), rows).values()) == {39}


def test_multiaxis_says_which_axis_it_cannot_judge():
    rows = [{**v, "logprob_concentration": NAN} for v in axis_rows(jump_at=100)]
    det = MultiAxisDetectorV2()
    axes_after(det, rows)
    assert det.status["sharpness"] == det.status["adv_shape"] == "ok"
    assert det.status["degeneracy"].startswith("unavailable: ")
    assert "logprob_concentration" in det.status["degeneracy"]


def test_multiaxis_holds_the_count_and_dates_the_onset_from_the_first_step():
    rows = axis_rows(jump_at=40)
    rows[41].update(kl_accel=NAN, entropy_trend=NAN)     # step 42
    assert axes_after(MultiAxisDetectorV2(), rows)["sharpness"] == 39


def test_multiaxis_spikes_far_apart_are_not_a_run_of_hits():
    """Entropy is never logged and kl_accel is back in range after each spike, so nothing lasts for five steps."""
    rows = [{**v, "entropy_trend": NAN} for v in axis_rows(n=150, jump_at=1000)]
    for t in (40, 60, 80, 100, 120):
        rows[t - 1]["kl_accel"] = 5.0
    det = MultiAxisDetectorV2()
    assert axes_after(det, rows)["sharpness"] is None
    assert det.status["sharpness"].startswith("unavailable: ")


# ------------------------------------------------------------------------------------------------------ the invariant
@pytest.mark.parametrize("make", [ContractionTubeDetectorV2, CusumDetectorV2, ThresholdDetectorV2])
def test_no_score_ever_comes_with_an_invalid_statistic(make):
    """120 made-up runs with missing, infinite, huge, tiny and constant stretches put in at random."""
    seen = {"ok": 0, "unavailable": 0, "top": 0, "onset": 0}
    for seed in range(120):
        rng = np.random.default_rng(seed)
        rows = run_values(n=80, jump_at=int(rng.integers(25, 70)), size=float(10 ** rng.uniform(-2, 4)), seed=seed)
        for v in rows:
            for s in SIGNALS:
                if rng.random() < 0.03 * (seed % 4):
                    v[s] = float(rng.choice([NAN, INF, -INF, 1e308, -1e308, 1e200, 1e-320, 0.0]))
        if seed % 5 == 0:
            for v in rows[:35]:
                v[SIGNALS[seed % 3]] = 0.0
        for s in drive(make(warmup=30), rows):
            check_state(s)
            seen[s.status] += 1
            seen["top"] += s.score == 1.0
            seen["onset"] += s.onset
    assert min(seen.values()) > 20, seen
