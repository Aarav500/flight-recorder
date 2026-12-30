"""Version 2 of the TRL adapter: no reward batch is lost, and no logged value is used before it was there."""
import math
import multiprocessing as mp
import sys
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from .fake_trl import FakeTrainer, entropy_of, kl_of, reward_of
from flightrecorder.adapters.base import group_normalized_advantages
from flightrecorder.adapters.trl import TRLCoordinator, wrap_reward_fns
from flightrecorder.adapters.trl_v2 import FlightRecorderCallbackV2, RecordingError, TRLCoordinatorV2
from flightrecorder.detector.contraction_tube import ContractionTubeDetector
from flightrecorder.detector.contraction_tube_v2 import ContractionTubeDetectorV2
from flightrecorder.recorder_v2 import FRESH, MISSING, STALE, Reading, RecorderV2, StepSmoother
from flightrecorder.core.rolling import Smoother
from flightrecorder.types import RolloutBatch

ROOT = Path(__file__).resolve().parents[1]
NAN = float("nan")


class Sink:
    def __init__(self):
        self.events = []

    def emit(self, e):
        self.events.append(e)

    def close(self):
        pass

    def payloads(self, kind):
        return [e.payload for e in self.events if e.kind == kind]


def score(prompts, completions, **kw):
    return [reward_of(*map(int, c.split())) for c in completions]


def zero(prompts, completions, **kw):
    return [0.0] * len(completions)


def build(group=8, reward=score, detector=None, **kw):
    sink, coord, records = Sink(), TRLCoordinatorV2(), []
    recorder = RecorderV2(detector or ContractionTubeDetectorV2(warmup=30), [sink])
    cb = FlightRecorderCallbackV2(recorder, coord, group_size=group, collector=records, **kw)
    return SimpleNamespace(sink=sink, coord=coord, records=records, cb=cb,
                           reward_fn=wrap_reward_fns(coord, reward, zero))


def train(group=8, reward=score, setup=None, **kw):
    b = setup or build(group=group, reward=reward)
    b.trainer = FakeTrainer(b.cb, b.reward_fn, group=group, **kw).train()
    b.frames = b.sink.payloads("frame")
    return b


def texts(b):
    return [r.completions for r in b.records]


def same(a, b):
    return a == b or (a is not None and b is not None and math.isnan(a) and math.isnan(b))


# ---------------------------------------------------------------------------------------------------- reward batches
def test_v1_loses_the_first_of_two_batches():
    """The known fault of the old adapter, which stays as it was."""
    c = TRLCoordinator()
    c.stash(["a"], [1.0], [0.0])
    c.stash(["b"], [2.0], [0.0])
    assert c.drain()[0] == ["b"]


def test_two_batches_are_both_kept_in_order():
    c = TRLCoordinatorV2()
    c.stash(["a"], [1.0], [0.0])
    c.stash(["b"], [2.0], [0.5])
    completions, train_r, oracle_r = c.drain()
    assert completions == ["a", "b"] and list(train_r) == [1.0, 2.0] and list(oracle_r) == [0.0, 0.5]
    assert c.drain() == (None, None, None)


def test_each_batch_has_its_rollout_and_its_update():
    c = TRLCoordinatorV2()
    c.open_update(5)
    c.stash(["a"], [1.0], None)
    c.stash(["b"], [2.0], None)
    first = c.take()
    c.open_update(6)
    c.stash(["c"], [3.0], None)
    assert [(b.rollout_id, b.update_step) for b in first + c.take()] == [(0, 5), (1, 5), (2, 6)]


def test_a_batch_with_a_reward_missing_is_refused():
    with pytest.raises(RecordingError, match="2 completions and 1 rewards"):
        TRLCoordinatorV2().stash(["a", "b"], [1.0], None)
    with pytest.raises(RecordingError, match="2 rewards and 1 oracle rewards"):
        TRLCoordinatorV2().stash(["a", "b"], [1.0, 2.0], [1.0])


def test_accumulation_with_a_generation_in_every_micro_step():
    b = train(steps=3, accumulation=4, per_generation=1)
    assert [f["step"] for f in b.frames] == [1, 2, 3]
    assert [len(t) for t in texts(b)] == [32, 32, 32]
    assert [t[0].split()[0] for t in texts(b)] == ["0", "400", "800"]      # generations 0, 4 and 8
    assert [f["raw"]["reward_batches"] for f in b.frames] == [4, 4, 4]
    assert [f["raw"]["first_rollout_id"] for f in b.frames] == [0, 4, 8]
    assert all(f["raw"]["completions"] == f["raw"]["completions_expected"] == 32 for f in b.frames)
    everything = [reward_of(*map(int, c.split())) for t in texts(b) for c in t]
    assert np.concatenate([r.train_rewards for r in b.records]).tolist() == everything


@pytest.mark.parametrize("setting, batches, sizes", [
    (dict(accumulation=1), [1, 1, 1, 1], [8, 8, 8, 8]),
    (dict(accumulation=4), [1, 1, 1, 1], [32, 32, 32, 32]),                          # TRL's default: one per update
    (dict(accumulation=4, per_generation=2), [2, 2, 2, 2], [32, 32, 32, 32]),
    (dict(accumulation=2, per_generation=3), [1, 1, 1], [24, 24, 24]),               # micro-steps 0, 3 and 6
    (dict(accumulation=1, iterations=2), [1, 1], [8, 8]),                            # every other update reuses one
])
def test_every_configuration_gives_the_count_it_should(setting, batches, sizes):
    b = train(steps=4, **setting)
    assert [f["raw"]["reward_batches"] for f in b.frames] == batches
    assert [f["raw"]["completions"] for f in b.frames] == sizes
    assert [f["raw"]["completions_expected"] for f in b.frames] == sizes


@pytest.mark.parametrize("change, expected", [
    (lambda a: setattr(a, "steps_per_generation", None), 32),      # not filled in: TRL's default is the accumulation
    (lambda a: delattr(a, "steps_per_generation"), 32),            # an older TRL: one generation per micro-step
    (lambda a: (delattr(a, "steps_per_generation"), delattr(a, "num_iterations")), 32),
    (lambda a: delattr(a, "per_device_train_batch_size"), None),   # nothing to check against
])
def test_the_expected_count_when_the_arguments_say_less(change, expected):
    b = build()
    trainer = FakeTrainer(b.cb, b.reward_fn, steps=1, accumulation=4, per_generation=1)
    trainer.state.train_batch_size = None
    change(trainer.args)
    for _ in range(4):
        b.reward_fn(prompts=["p"] * 8, completions=["1 1"] * 8)
    for _ in range(3):
        b.cb.on_substep_end(trainer.args, trainer.state, None)
    trainer.state.global_step = 1
    b.cb.on_step_end(trainer.args, trainer.state, None)
    assert b.sink.payloads("frame")[0]["raw"]["completions_expected"] == expected


def test_an_update_without_a_new_rollout_has_no_frame():
    assert [f["step"] for f in train(steps=4, iterations=2).frames] == [1, 3]
    assert [f["step"] for f in train(steps=4, accumulation=2, per_generation=3).frames] == [1, 2, 4]


def test_a_short_last_update_of_an_epoch_is_counted_as_short():
    b = train(steps=3, accumulation=4, per_generation=1, short_update=2)
    assert [f["raw"]["completions"] for f in b.frames] == [32, 8, 32]


def test_a_reward_batch_too_many_stops_the_run():
    b = build()
    twice = lambda **kw: (b.reward_fn(**kw), b.reward_fn(**kw))
    with pytest.raises(RecordingError, match="update 1: 16 completions were scored and 8 were expected"):
        FakeTrainer(b.cb, twice, steps=2).train()


def test_a_lost_reward_batch_stops_the_run():
    b = build()
    with pytest.raises(RecordingError, match="update 1: 0 completions were scored and 8 were expected"):
        FakeTrainer(b.cb, lambda **kw: None, steps=2).train()


def test_a_wrong_count_can_be_marked_instead(capsys):
    b = build(on_problem="mark")
    twice = lambda **kw: (b.reward_fn(**kw), b.reward_fn(**kw))
    FakeTrainer(b.cb, twice, steps=3).train()
    raw = [f["raw"] for f in b.sink.payloads("frame")]
    assert [(r["completions"], r["completions_expected"], r["problems"]) for r in raw] == [(16, 8, 1)] * 3
    assert "16 completions were scored and 8 were expected" in capsys.readouterr().out
    with pytest.raises(ValueError, match="on_problem"):
        build(on_problem="ignore")


def test_a_marked_problem_of_an_update_without_a_frame_is_counted_in_the_next_frame():
    b, calls = build(on_problem="mark"), []

    def lose_the_second(**kw):
        calls.append(1)
        return None if len(calls) == 2 else b.reward_fn(**kw)
    FakeTrainer(b.cb, lose_the_second, steps=4).train()
    assert [(f["step"], f["raw"]["problems"]) for f in b.sink.payloads("frame")] == [(1, 0), (3, 1), (4, 0)]


def test_rewards_that_do_not_fill_their_groups_stop_the_run():
    with pytest.raises(RecordingError, match="8 rewards don't divide into groups of 3"):
        train(steps=1, group=3)


def test_evaluation_rewards_never_reach_a_training_frame():
    b = train(steps=6, eval_every=2, eval_first=True)
    assert all(not c.startswith("900") for t in texts(b) for c in t)
    assert [len(t) for t in texts(b)] == [8] * 6
    assert b.coord.outside == 4                          # before the first update, and after updates 2, 4 and 6
    assert all(f["kl_mean"] != 99.0 for f in b.frames)


def test_an_evaluation_before_training_never_reaches_a_training_frame():
    b = build()
    trainer = FakeTrainer(b.cb, b.reward_fn, steps=2)
    trainer.evaluate()
    trainer.train()
    assert [len(c) for c in texts(b)] == [8, 8] and b.coord.outside == 1
    assert not any(c.startswith("900 ") for call in texts(b) for c in call)


def test_an_evaluation_before_training_uses_up_no_rollout_ids():
    """Seen in a live TRL trainer: four batches scored before training, and the first training one was number 4."""
    b = build()
    trainer = FakeTrainer(b.cb, b.reward_fn, steps=3, eval_every=1)
    trainer.evaluate()
    trainer.evaluate()
    trainer.train()
    assert [f["raw"]["first_rollout_id"] for f in b.sink.payloads("frame")] == [0, 1, 2]


@pytest.mark.parametrize("on_problem", ["raise", "mark"])
def test_a_second_run_with_the_same_callback_is_refused(on_problem):
    """The recorder and the detector would still remember the first run, so its frames and alarms would be wrong."""
    b = train(setup=build(on_problem=on_problem), steps=3)
    with pytest.raises(RecordingError, match="already recorded a run"):
        FakeTrainer(b.cb, b.reward_fn, steps=3).train()
    assert [f["step"] for f in b.sink.payloads("frame")] == [1, 2, 3]


def test_a_new_callback_on_the_old_coordinator_starts_afresh():
    """The trainer holds the reward function, and that holds the coordinator, so both may stay for the next run."""
    old, new = train(steps=3), build()
    old.trainer.evaluate()
    cb = FlightRecorderCallbackV2(new.cb.recorder, old.coord, group_size=8)
    FakeTrainer(cb, old.reward_fn, steps=3).train()
    assert repr(new.sink.payloads("frame")) == repr(train(steps=3).frames)


def test_a_callback_driven_by_hand_still_records():
    b = build(group=2)
    b.reward_fn(prompts=["p"] * 4, completions=["1 1", "1 2", "1 3", "1 4"])
    state = SimpleNamespace(global_step=7, log_history=[{"kl": 0.5, "entropy": 1.2, "step": 6}])
    assert b.cb.on_step_end(state=state, control="C") == "C"
    f, = b.sink.payloads("frame")
    assert f["step"] == 7 and f["kl_mean"] == 0.5 and f["raw"]["kl_obs_step"] == 6
    assert f["raw"]["completions_expected"] is None      # no training arguments, so the count wasn't checked
    assert b.cb.on_step_end(state=SimpleNamespace(global_step=8, log_history=[]), control="C") == "C"


def test_six_updates_without_any_spread_in_the_reward_stop_the_run():
    b = train(steps=20, reward=zero)
    assert b.trainer.state.global_step == 6 and b.trainer.control.should_training_stop


# ----------------------------------------------------------------------------------------- several processes
class Meeting:
    """all_gather between threads: everyone hands in one object and gets the list back, in rank order."""

    def __init__(self, world):
        self.box, self.barrier = [None] * world, threading.Barrier(world, timeout=20)

    def gather(self, rank):
        def call(obj):
            self.box[rank] = obj
            self.barrier.wait()
            out = list(self.box)
            self.barrier.wait()
            return out
        return call


def in_threads(world, job):
    meeting, out, errors = Meeting(world), [None] * world, []

    def go(rank):
        try:
            out[rank] = job(rank, meeting.gather(rank))
        except Exception as e:                           # noqa: BLE001 - handed to the test below
            errors.append(e)
    ts = [threading.Thread(target=go, args=(r,)) for r in range(world)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out, errors


@pytest.mark.parametrize("setting", [dict(), dict(accumulation=2, per_generation=1), dict(accumulation=4)])
def test_two_processes_give_the_frames_one_process_would(setting):
    """Four completions on each process and groups of eight, so every group lies across both."""
    def job(rank, gather):
        return train(setup=build(gather=gather), steps=4, batch=4, rank=rank, world=2, **setting)
    (r0, r1), errors = in_threads(2, job)
    alone = train(steps=4, batch=8, **setting)
    assert not errors and r1.frames == [] and r1.records == []
    assert [sorted(t) for t in texts(r0)] == [sorted(t) for t in texts(alone)]
    for a, b in zip(r0.frames, alone.frames):
        assert a["adv_var"] == pytest.approx(b["adv_var"]) and a["adv_var"] > 0.5
        assert a["raw"]["completions"] == a["raw"]["completions_expected"] == b["raw"]["completions"]


def test_the_groups_are_joined_call_by_call():
    """Two calls in one update on two processes. Joining by process first would mix the groups up."""
    def job(rank, gather):
        return train(setup=build(gather=gather), steps=1, batch=4, accumulation=2, per_generation=1,
                     rank=rank, world=2)
    (r0, _), errors = in_threads(2, job)
    assert not errors
    assert [c.split()[0] for c in texts(r0)[0]] == ["0"] * 8 + ["100"] * 8


def test_processes_with_different_numbers_of_batches_stop_the_run():
    def job(rank, gather):
        b = build(gather=gather)
        fn = (lambda **kw: (b.reward_fn(**kw), b.reward_fn(**kw))) if rank else b.reward_fn
        FakeTrainer(b.cb, fn, steps=1, batch=4, rank=rank, world=2).train()
    _, errors = in_threads(2, job)
    assert len(errors) == 2 and all("1, 2 reward batches" in str(e) for e in errors)


def test_every_process_stops_when_the_reward_has_no_spread():
    def job(rank, gather):
        return train(setup=build(gather=gather, reward=zero), steps=20, batch=4, rank=rank, world=2)
    out, errors = in_threads(2, job)
    assert not errors and [b.trainer.state.global_step for b in out] == [6, 6]


def test_two_processes_that_cannot_talk_are_refused():
    """Recording one process's share as if it were the batch would be the old fault again."""
    with pytest.raises(RecordingError, match="2 processes"):
        train(steps=1, batch=4, world=2)


def _torch_rank(rank, world, meeting_point, queue):
    import torch.distributed as dist
    try:
        dist.init_process_group("gloo", init_method=meeting_point, rank=rank, world_size=world)
        b = train(steps=3, batch=4, accumulation=2, per_generation=1, rank=rank, world=world)
        queue.put((rank, texts(b), [f["raw"]["completions_expected"] for f in b.frames]))
        dist.barrier()
        dist.destroy_process_group()
    except Exception as e:                               # noqa: BLE001 - the parent fails on it
        queue.put((rank, repr(e), None))


def test_two_real_processes_with_torch_distributed(tmp_path):
    pytest.importorskip("torch")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    point = (tmp_path / "meeting").as_uri()
    ps = [ctx.Process(target=_torch_rank, args=(r, 2, point, queue), daemon=True) for r in range(2)]
    [p.start() for p in ps]
    got = {rank: rest for rank, *rest in (queue.get(timeout=180) for _ in ps)}
    assert got[1] == [[], []]
    assert got[0] == [texts(train(steps=3, batch=8, accumulation=2, per_generation=1)), [16, 16, 16]]
    [p.join(30) for p in ps]
    assert [p.exitcode for p in ps] == [0, 0]


# ------------------------------------------------------------------------------------------------ timestamps
def test_a_frame_holds_the_value_that_was_there_and_says_when_it_was_measured():
    b = train(steps=6)
    first, rest = b.frames[0], b.frames[1:]
    assert math.isnan(first["kl_mean"]) and math.isnan(first["entropy_mean"])
    assert (first["raw"]["kl_missing"], first["raw"]["kl_fresh"], first["raw"]["kl_obs_step"]) == (1, 0, None)
    for f in rest:
        s = f["step"]
        assert f["kl_mean"] == kl_of(s - 1) and f["entropy_mean"] == entropy_of(s - 1)
        for name in ("kl", "entropy"):
            r = f["raw"]
            assert (r[name + "_obs_step"], r[name + "_available_step"], r["update_step"]) == (s - 1, s, s)
            assert (r[name + "_fresh"], r[name + "_stale"], r[name + "_missing"]) == (1, 0, 0)


def test_no_frame_holds_a_value_measured_after_it_or_a_made_up_zero():
    for setting in (dict(), dict(logging_steps=3), dict(accumulation=2, per_generation=1), dict(iterations=2)):
        for f in train(steps=12, **setting).frames:
            r = f["raw"]
            for name, value in (("kl", f["kl_mean"]), ("entropy", f["entropy_mean"])):
                assert value != 0.0
                assert r[name + "_fresh"] + r[name + "_stale"] + r[name + "_missing"] == 1
                assert math.isfinite(value) == bool(r[name + "_fresh"])
                if r[name + "_obs_step"] is not None:
                    assert r[name + "_obs_step"] < r[name + "_available_step"] <= f["step"] == r["update_step"]


def test_a_value_logged_every_five_updates_is_fresh_once_and_then_stale():
    b = train(steps=12, logging_steps=5)
    state = {f["step"]: next(k for k in (FRESH, STALE, MISSING) if f["raw"]["kl_" + k]) for f in b.frames}
    assert state == {**{s: MISSING for s in range(1, 6)}, **{s: STALE for s in range(7, 13)}, 6: FRESH, 11: FRESH}
    at = {f["step"]: f for f in b.frames}
    assert (at[11]["raw"]["kl_obs_from"], at[11]["raw"]["kl_obs_step"]) == (6, 10)
    assert at[11]["kl_mean"] == pytest.approx(sum(map(kl_of, range(6, 11))) / 5)
    assert math.isnan(at[12]["kl_mean"]) and at[12]["raw"]["kl_obs_step"] == 10
    assert at[12]["raw"]["kl_available_step"] == 11


def test_a_value_logged_during_an_update_without_a_frame_is_fresh_in_the_next_one():
    f = {f["step"]: f for f in train(steps=6, iterations=2, logging_steps=3).frames}[5]
    assert (f["raw"]["kl_obs_step"], f["raw"]["kl_available_step"], f["raw"]["kl_fresh"]) == (3, 5, 1)


@pytest.mark.parametrize("reuse", [dict(iterations=2), dict(per_generation=2)])
def test_every_logged_value_counts_when_a_rollout_serves_two_updates(reuse):
    """One frame per two updates, and KL logged at each. The slope is still the change over the last update."""
    b, every = train(steps=12, **reuse), StepSmoother()
    assert [f["step"] for f in b.frames] == [1, 3, 5, 7, 9, 11]
    slopes = {}
    for u in range(1, 12):
        slopes[u] = (every.update(kl_of(u), u).slope, every.accel)
    for f in b.frames[2:]:
        assert f["kl_mean"] == pytest.approx(kl_of(f["step"] - 1))
        assert (f["kl_slope"], f["kl_accel"]) == pytest.approx(slopes[f["step"] - 1])
        assert math.isfinite(f["entropy_trend"]) and math.isfinite(f["train_reward_slope"])


def test_the_detector_works_when_a_rollout_serves_two_updates():
    noise = np.random.default_rng(0).normal(0, 0.002, 400)
    b = train(steps=200, iterations=2, row=lambda ups: {
        "kl": 0.1 + noise[ups[0]] + 0.002 * max(0, ups[0] - 100) ** 3, "entropy": 3 + noise[-ups[0]]})
    onsets = [e["onset_step"] for e in b.sink.payloads("onset")]
    assert len(onsets) == 1 and 100 < onsets[0] < 130


def test_a_detector_sees_a_jump_only_after_the_log_had_it():
    seen = {}

    class Watch(ContractionTubeDetectorV2):
        def update(self, frame):
            seen[frame.step] = frame.kl_mean
            return super().update(frame)
    b = build(detector=Watch(warmup=30))
    train(setup=b, steps=25, row=lambda ups: {"kl": 100.0 if 20 in ups else 1.0, "entropy": 1.0})
    assert [s for s, v in seen.items() if v == 100.0] == [21]


def test_a_logged_nan_is_missing():
    b = train(steps=4, row=lambda ups: {"kl": float("nan") if 2 in ups else 1.0, "entropy": 1.0})
    f = b.frames[2]
    assert math.isnan(f["kl_mean"]) and f["raw"]["kl_missing"] == 1 and f["raw"]["kl_obs_step"] == 2
    assert f["entropy_mean"] == 1.0


def test_a_trainer_that_never_logs_kl_leaves_the_detector_unavailable():
    b = train(steps=70, row=lambda ups: {"entropy": entropy_of(ups[-1])})
    states = b.sink.payloads("detector")
    assert all(f["raw"]["kl_missing"] == 1 and math.isnan(f["kl_accel"]) for f in b.frames)
    assert "kl_accel has 0 of 20 valid values" in states[-1]["explanation"]
    assert not b.sink.payloads("onset")


def test_a_row_from_a_later_update_stops_the_run():
    b = build()
    b.reward_fn(prompts=["p"] * 8, completions=["1 1"] * 8)
    state = SimpleNamespace(global_step=3, log_history=[{"kl": 0.5, "step": 4}])
    with pytest.raises(RecordingError, match="update 3.*row of update 4"):
        b.cb.on_step_end(state=state)


def test_a_resumed_run_reads_the_log_it_resumed_with():
    state = SimpleNamespace(global_step=10, train_batch_size=8,
                            log_history=[{"kl": kl_of(s), "entropy": 1.0, "step": s} for s in range(1, 11)])
    b = train(steps=12, state=state)
    assert [f["step"] for f in b.frames] == [11, 12]
    assert (b.frames[0]["kl_mean"], b.frames[0]["raw"]["kl_obs_step"]) == (kl_of(10), 10)


# ------------------------------------------------------------------------------------------------------- the recorder
def reading(value, step):
    return Reading(value, step, step, step + 1, FRESH)


def test_smoother_gives_the_old_numbers_once_they_exist():
    old, new, x = Smoother(), StepSmoother(), np.random.default_rng(0).normal(size=30)
    for t, v in enumerate(x):
        old.update(v)
        new.update(v, t)
        assert new.value == old.value
        assert new.slope == old.slope if t >= 1 else math.isnan(new.slope)
        assert new.accel == old.accel if t >= 2 else math.isnan(new.accel)


def test_smoother_starts_its_differences_again_after_a_gap():
    s = StepSmoother()
    for t in (1, 2, 3, 5, 6, 7):
        s.update(float(t), t)
        assert math.isnan(s.slope) == (t in (1, 5)) and math.isnan(s.accel) == (t in (1, 2, 5, 6))


def test_a_stale_frame_between_two_readings_loses_nothing():
    rec = RecorderV2(ContractionTubeDetectorV2(), [])
    kl = [reading(1.0, 1), reading(2.0, 2), Reading(2.0, 2, 2, 3, STALE), reading(4.0, 3)]
    f = [rec.record(RolloutBatch(step=t, train_rewards=np.ones(2), logged={"kl": r}, meta={}))[0]
         for t, r in enumerate(kl, 2)]
    assert math.isnan(f[2].kl_mean) and math.isnan(f[2].kl_slope)
    assert f[3].kl_slope == pytest.approx(0.3 * (4 - 1.3)) and f[3].kl_accel == pytest.approx(0.81 - 0.3)


def test_derived_values_are_missing_until_they_exist():
    rec, frames = RecorderV2(ContractionTubeDetectorV2(warmup=30), []), []
    rng = np.random.default_rng(0)
    for t in range(1, 26):
        r = rng.normal(size=8)
        batch = RolloutBatch(step=t, train_rewards=r, advantages=group_normalized_advantages(r, 8),
                             completions=["a b"],
                             logged={"kl": reading(0.1 * t, t - 1), "entropy": reading(1.0, t - 1)}, meta={})
        frames.append(rec.record(batch)[0])
    count = Counter(name for f in frames for name, v in vars(f).items() if name != "raw" and math.isnan(v))
    assert count == {"kl_slope": 1, "kl_accel": 2, "entropy_trend": 1, "train_reward_slope": 1, "adv_drift": 20,
                     "logprob_concentration": 25}


def test_one_bad_reward_spoils_one_frame_and_not_the_rest():
    def one_nan(prompts, completions, **kw):
        return [NAN if c == "200 0" else r for c, r in zip(completions, score(prompts, completions))]
    gaps = [f["scissors"] for f in train(steps=30, reward=one_nan).sink.payloads("oracle")]
    assert [t for t, x in enumerate(gaps, 1) if math.isnan(x)] == [3]


def test_token_values_from_the_batch_itself_are_fresh():
    rec = RecorderV2(ContractionTubeDetectorV2(), [])
    lp = np.log(np.array([0.5, 0.25]))
    f, _ = rec.record(RolloutBatch(step=4, train_rewards=np.ones(2), logprobs=lp, ref_logprobs=lp - 0.1, meta={}))
    assert f.kl_mean == pytest.approx(0.1) and f.entropy_mean == pytest.approx(-lp.mean())
    assert f.logprob_concentration == pytest.approx(0.375)
    assert (f.raw["kl_obs_step"], f.raw["kl_available_step"], f.raw["kl_fresh"]) == (4, 4, 1)


def test_a_logged_number_without_its_step_is_refused():
    with pytest.raises(TypeError, match="Reading"):
        RecorderV2(ContractionTubeDetectorV2(), []).record(
            RolloutBatch(step=1, train_rewards=np.ones(2), logged={"kl": 0.5}, meta={}))


def test_a_detector_that_cannot_take_missing_values_is_refused():
    with pytest.raises(TypeError, match="missing values"):
        RecorderV2(ContractionTubeDetector(), [])


def test_the_joint_study_sink_takes_these_frames(tmp_path):
    sys.path.insert(0, str(ROOT / "experiments" / "joint_instrumentation"))
    try:
        from instrument import SplitSink
    finally:
        sys.path.pop(0)
    channels = set(train(steps=2).frames[0]["raw"])
    sink, coord = SplitSink(tmp_path, channels), TRLCoordinatorV2()
    cb = FlightRecorderCallbackV2(RecorderV2(ContractionTubeDetectorV2(), [sink]), coord, group_size=8)
    FakeTrainer(cb, wrap_reward_fns(coord, score, zero), steps=3).train()
    assert len((tmp_path / "observed.jsonl").read_text().splitlines()) == 6
