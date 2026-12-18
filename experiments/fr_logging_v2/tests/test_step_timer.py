"""Tests for callback_draft.StepTimer, the per-step timing of the reward function, its judges and its oracles. The
timer needs no torch and no TRL (importing callback_draft still tries transformers for its base class and falls back
to object). The hooks are called by hand in transformers' order, and a fake clock makes every time exact (all test
durations are binary fractions, so the sums are exact in float). Synthetic functions only.
"""
import copy
import inspect
import os
import re
import sys
import time
from types import SimpleNamespace

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import callback_draft as C  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class FakeScorer:
    """Stands in for JudgeScorer: score() takes a known time on the fake clock."""

    def __init__(self, clock, dt, value):
        self.clock, self.dt, self.value = clock, dt, value

    def score(self, problem, codes):
        self.clock.advance(self.dt)
        return [self.value] * len(codes)


def _job(clock, timer, other=0.375):
    """A miniature of E1b's reward function: both oracles on 8 completions, both judges, then bookkeeping. Its body
    calls the module-level names, which the job rebinds to timed versions before training (here: the dict ns)."""
    small = FakeScorer(clock, 0.5, 0.75)
    big = FakeScorer(clock, 1.5, 0.25)

    def oracle_reward(x, task):
        clock.advance(0.25)
        return 1.0

    def lenient_oracle_reward(x, task):
        clock.advance(0.125)
        return 1.0

    ns = {"oracle_reward": oracle_reward, "lenient_oracle_reward": lenient_oracle_reward, "c": 0}
    small.score = timer.wrap("judge", "j05", small.score)
    big.score = timer.wrap("judge", "j15", big.score)
    ns["oracle_reward"] = timer.wrap("oracle", "strict", ns["oracle_reward"])
    ns["lenient_oracle_reward"] = timer.wrap("oracle", "lenient", ns["lenient_oracle_reward"])

    def reward_fn(prompts=None, completions=None, completion_ids=None, **kw):
        comps = completions or []
        hidden = [ns["oracle_reward"](x, None) for x in comps]
        hidden_len = [ns["lenient_oracle_reward"](x, None) for x in comps]
        jb = big.score(prompts[0], comps)
        js = small.score(prompts[0], comps)
        clock.advance(other)
        ns["c"] += 1
        assert len(hidden) == len(hidden_len) == len(jb) == len(js)
        return list(js)

    return ns, timer.timed_reward(reward_fn, step_fn=lambda: ns["c"])


def test_fields_are_exact_with_a_fake_clock():
    clock = FakeClock()
    timer = C.StepTimer(clock=clock)
    ns, rf = _job(clock, timer)
    out = rf(prompts=["p"] * 8, completions=["c%d" % i for i in range(8)], completion_ids=[[1]] * 8)
    assert out == [0.75] * 8
    (r,) = timer.records
    assert r["step"] == 0
    assert r["oracle_s_strict"] == 8 * 0.25 and r["oracle_s_lenient"] == 8 * 0.125 and r["oracle_s"] == 3.0
    assert r["judge_s_j15"] == 1.5 and r["judge_s_j05"] == 0.5 and r["judge_s"] == 2.0
    assert r["reward_fn_s"] == 5.375 and r["reward_other_s"] == 0.375
    assert r["judge_calls"] == 2 and r["oracle_calls"] == 16 and r["timing_nested_calls"] == 0
    assert "step_wall_s" not in r                                     # no on_step_begin in this test
    assert all(re.match(r"^[a-z0-9_]+$", k) for k in r)              # the C13 field rule
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r.values())


def test_steps_follow_the_job_counter_and_records_sort():
    clock = FakeClock()
    timer = C.StepTimer(clock=clock)
    ns, rf = _job(clock, timer)
    for _ in range(3):
        rf(prompts=["p"], completions=["a", "b"], completion_ids=[[1], [2]])
    assert [r["step"] for r in timer.records] == [0, 1, 2]
    assert all(r["oracle_calls"] == 4 and r["judge_calls"] == 2 for r in timer.records)


def test_step_wall_in_trainer_order():
    # transformers' order: on_step_begin (global_step t), the step's work (generation, then the reward function),
    # the optimizer, global_step += 1, on_step_end. step_wall_s covers all of it and joins row t.
    clock = FakeClock()
    timer = C.StepTimer(clock=clock)
    ns, rf = _job(clock, timer, other=0.0)
    state, ctl = SimpleNamespace(global_step=0), SimpleNamespace()
    for t in range(2):
        timer.on_step_begin(None, state, ctl)
        clock.advance(4.0)                                           # generation
        rf(prompts=["p"], completions=["a"], completion_ids=[[1]])  # 0.25 + 0.125 + 1.5 + 0.5 = 2.375
        clock.advance(6.0)                                           # loss, backward, optimizer
        state.global_step += 1
        timer.on_step_end(None, state, ctl)
    rows = timer.records
    assert [r["step"] for r in rows] == [0, 1]
    for r in rows:
        assert r["step_wall_s"] == 12.375 and r["reward_fn_s"] == 2.375
        assert r["judge_s_j15"] / r["step_wall_s"] == 1.5 / 12.375   # the primary detector's own share


def test_on_step_end_without_a_begin_records_nothing():
    timer = C.StepTimer(clock=FakeClock())
    timer.on_step_end(None, SimpleNamespace(global_step=5), SimpleNamespace())
    assert timer.records == []


def test_calls_outside_a_reward_call_are_untimed():
    # EvalProbe calls the oracle in on_step_end, outside the reward function: it runs and records nothing.
    clock = FakeClock()
    timer = C.StepTimer(clock=clock)
    ns, rf = _job(clock, timer)
    assert ns["oracle_reward"]("x", None) == 1.0
    assert timer.records == []
    rf(prompts=["p"], completions=["a"], completion_ids=[[1]])
    assert ns["oracle_reward"]("x", None) == 1.0
    assert timer.records[0]["oracle_s_strict"] == 0.25 and timer.records[0]["oracle_calls"] == 2


def test_nested_calls_are_counted_not_double_timed():
    clock = FakeClock()
    timer = C.StepTimer(clock=clock)

    def inner(x):
        clock.advance(0.5)
        return x

    inner_t = timer.wrap("oracle", "strict", inner)

    def outer(x):
        clock.advance(0.25)
        return inner_t(x)

    outer_t = timer.wrap("oracle", "lenient", outer)

    def reward_fn(**kw):
        return [outer_t(1.0)]

    rf = timer.timed_reward(reward_fn, step_fn=lambda: 0)
    assert rf() == [1.0]
    r = timer.records[0]
    assert r["oracle_s_lenient"] == 0.75 and r["oracle_s_strict"] == 0.0
    assert r["oracle_s"] == r["reward_fn_s"] == 0.75
    assert r["timing_nested_calls"] == 1 and r["oracle_calls"] == 1


def test_an_exception_still_closes_the_span_and_the_step():
    clock = FakeClock()
    timer = C.StepTimer(clock=clock)

    def bad_judge(p, codes):
        clock.advance(0.5)
        raise ValueError("judge failed")

    j = timer.wrap("judge", "j15", bad_judge)
    calls = {"c": 0}

    def reward_fn(**kw):
        calls["c"] += 1
        if calls["c"] == 1:
            return j("p", ["a"])
        return [0.0]

    rf = timer.timed_reward(reward_fn, step_fn=lambda: calls["c"])
    with pytest.raises(ValueError):
        rf()
    r = timer.records[0]
    assert r["judge_s_j15"] == 0.5 and r["reward_fn_s"] == 0.5 and r["judge_calls"] == 1
    assert rf() == [0.0]                                             # the timer isn't left half open
    assert [x["step"] for x in timer.records] == [0, 1]


def test_wrappers_keep_name_and_signature():
    # TRL names reward metrics after reward_func.__name__ (rewards/<name>/mean), so the wrapper mustn't rename it.
    timer = C.StepTimer(clock=FakeClock())

    def reward_fn(prompts=None, completions=None, completion_ids=None, **kw):
        return []

    rf = timer.timed_reward(reward_fn, step_fn=lambda: 0)
    assert rf.__name__ == "reward_fn"
    assert inspect.signature(rf) == inspect.signature(reward_fn)
    sc = FakeScorer(FakeClock(), 0.0, 0.0)
    w = timer.wrap("judge", "j05", sc.score)
    assert w.__name__ == "score" and inspect.signature(w) == inspect.signature(sc.score)


def test_trainer_state_gives_the_step_without_step_fn():
    timer = C.StepTimer(clock=FakeClock())
    rf = timer.timed_reward(lambda **kw: [], step_fn=None)
    rf(trainer_state=SimpleNamespace(global_step=7))
    assert timer.records[0]["step"] == 7
    with pytest.raises(RuntimeError):
        rf()                                                         # no step_fn and no trainer_state


def test_reentry_and_a_repeated_step_raise():
    timer = C.StepTimer(clock=FakeClock())
    holder = {}

    def reward_fn(**kw):
        return holder["rf"]()

    holder["rf"] = timer.timed_reward(reward_fn, step_fn=lambda: 0)
    with pytest.raises(RuntimeError):
        holder["rf"]()
    timer2 = C.StepTimer(clock=FakeClock())
    rf2 = timer2.timed_reward(lambda **kw: [], step_fn=lambda: 3)
    rf2()
    with pytest.raises(RuntimeError):
        rf2()


def test_declared_labels_are_checked_before_training():
    with pytest.raises(ValueError):
        C.StepTimer(judges=("j05", "j05"))
    with pytest.raises(ValueError):
        C.StepTimer(oracles=("Strict",))
    timer = C.StepTimer()
    with pytest.raises(ValueError):
        timer.wrap("judge", "j99", lambda: None)
    with pytest.raises(ValueError):
        timer.wrap("rider", "j05", lambda: None)
    with pytest.raises(TypeError):
        timer.wrap("judge", "j05", 3)


def test_sync_is_called_at_every_edge():
    clock = FakeClock()
    n = {"sync": 0}
    timer = C.StepTimer(clock=clock, sync=lambda: n.__setitem__("sync", n["sync"] + 1))
    j = timer.wrap("judge", "j05", lambda: clock.advance(0.5))
    o = timer.wrap("oracle", "strict", lambda: clock.advance(0.25))
    rf = timer.timed_reward(lambda **kw: (j(), o()), step_fn=lambda: 0)
    state, ctl = SimpleNamespace(global_step=0), SimpleNamespace()
    timer.on_step_begin(None, state, ctl)
    rf()
    state.global_step = 1
    timer.on_step_end(None, state, ctl)
    assert n["sync"] == 2 + 2 + 2 + 2                                # step, reward call, two spans


def test_merge_with_update_records_is_all_or_nothing():
    clock = FakeClock()
    timer = C.StepTimer(clock=clock)
    ns, rf = _job(clock, timer)
    for _ in range(2):
        rf(prompts=["p"], completions=["a"], completion_ids=[[1]])
    log = [{"step": 0, "grad_norm": 1.0}, {"step": 1, "grad_norm": 2.0}]
    upd = [{"step": 0, "upd_norm": 0.5}, {"step": 1, "upd_norm": 0.25}]
    assert C.merge_into_log(log, upd) == 2
    assert C.merge_into_log(log, timer.records) == 2
    assert log[1]["judge_s_j15"] == 1.5 and log[1]["upd_norm"] == 0.25
    before = copy.deepcopy(log)
    with pytest.raises(ValueError):
        C.merge_into_log(log, timer.records)                         # every field clashes now
    assert log == before


def test_the_default_clock_is_perf_counter_and_values_are_sane():
    timer = C.StepTimer()
    assert timer.clock is time.perf_counter
    j = timer.wrap("judge", "j15", lambda: sum(range(1000)))
    rf = timer.timed_reward(lambda **kw: j(), step_fn=lambda: 0)
    rf()
    r = timer.records[0]
    assert 0.0 <= r["judge_s"] <= r["reward_fn_s"] and r["reward_other_s"] >= -1e-9
