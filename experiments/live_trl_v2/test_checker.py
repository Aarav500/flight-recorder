"""Does the comparison in live.py find faults? It uses the stand-in trainer, so it needs no trl.

    python -X utf8 -B -m pytest -q -p no:cacheprovider test_checker.py     (PYTHONPATH: the repository, its tests)
"""
import copy

import pytest

import live
from fake_trl import FakeTrainer, entropy_of, kl_of

SHAPES = {
    "one batch": dict(),
    "two batches": dict(accumulation=2, per_generation=1),
    "one split batch": dict(accumulation=2),
    "reused": dict(iterations=2),
    "log every 5": dict(steps=11, logging_steps=5),
    "evaluation": dict(eval_every=2, eval_first=True),
    "short update": dict(accumulation=2, per_generation=1, steps=3, short_update=3),
}


def fake(shape):
    """The adapter on the stand-in, and what the stand-in used. -> (frames, records, truth)."""
    kw = {"steps": 7, "batch": 4, "group": live.GROUP, **SHAPES[shape]}
    a, truth = live.Recorded(), {"calls": [], "used": []}

    def reward_fn(prompts, completions, trainer_state=None, **k):
        out = a.reward_fn(prompts=prompts, completions=completions)
        train, r = trainer_state is not None, [float(live.np.float32(x)) for x in out]
        truth["calls"].append({"update": t.state.global_step + 1, "train": train, "rewards": r, "dtype": "float32",
                               "prompts": prompts, "completions": completions,
                               "advantages": live.trl_advantages(r).tolist() if train else []})
        return out
    t = FakeTrainer(a.callbacks[0], reward_fn, **kw)
    t.train()
    acc, per = t.args.gradient_accumulation_steps, t.args.steps_per_generation
    train, micro = [c for c in truth["calls"] if c["train"]], 0
    for u in range(1, kw["steps"] + 1):
        for _ in range(1 if u == t.short_update else acc):
            c, part = train[micro // (per * t.args.num_iterations)], micro % per
            truth["used"].append({"update": u, "train": True, "advantages": c["advantages"][part * 4:part * 4 + 4],
                                  "kl": kl_of(u), "entropy": entropy_of(u)})
            micro += 1
    return a.frames(), a.records(), truth, kw.get("logging_steps", 1)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_right_record_has_no_problem(shape):
    frames, records, truth, every = fake(shape)
    bad, n = live.check(frames, records, truth, logging_steps=every)
    assert bad == []
    assert n["frames"] == len(frames) > 0 and n["rewards"] == sum(len(r["rewards"]) for r in records) > 0
    assert live.power(truth) == []


def swap(frames, records, truth):
    r = records[2]["rewards"]
    r[0], r[1] = r[1], r[0]


def nudge(frames, records, truth):
    records[2]["rewards"][0] *= 1 + 1e-6


def drop_a_batch(frames, records, truth):
    for k in ("rewards", "completions", "oracle"):
        records[2][k] = records[2][k][4:]


def drop_a_frame(frames, records, truth):
    del frames[2], records[2]


def repeat_a_frame(frames, records, truth):
    frames.insert(2, frames[2]), records.insert(2, records[2])


def shift_a_frame(frames, records, truth):
    records[2]["rewards"] = records[1]["rewards"]


def zero_before_the_first_kl(frames, records, truth):
    frames[0]["kl_mean"] = 0.0


def late_kl(frames, records, truth):
    frames[3]["kl_mean"] = frames[2]["kl_mean"]


def wrong_time(frames, records, truth):
    frames[3]["raw"]["kl_obs_step"] += 1


def wrong_count(frames, records, truth):
    frames[3]["raw"]["completions_expected"] += 4


def made_up_change(frames, records, truth):
    frames[1]["kl_slope"] = 0.0


def other_text(frames, records, truth):
    records[3]["completions"][0] += "x"


def other_loss(frames, records, truth):
    truth["used"][5]["advantages"] = [x + 0.01 for x in truth["used"][5]["advantages"]]


def entropy_off(frames, records, truth):
    frames[4]["entropy_mean"] += 1e-5


@pytest.mark.parametrize("fault", [swap, nudge, drop_a_batch, drop_a_frame, repeat_a_frame, shift_a_frame,
                                   zero_before_the_first_kl, late_kl, wrong_time, wrong_count, made_up_change,
                                   other_text, other_loss, entropy_off], ids=lambda f: f.__name__)
def test_every_planted_fault_is_found(fault):
    frames, records, truth, _ = copy.deepcopy(fake("two batches"))
    fault(frames, records, truth)
    assert live.check(frames, records, truth)[0]


def test_two_processes_are_put_together_in_rank_order():
    frames, records, truth, _ = fake("two batches")
    half = [{"calls": [{**c, **{k: c[k][i * 2:i * 2 + 2] for k in ("prompts", "completions", "advantages")}}
                       for c in truth["calls"]],
             "used": [{**u, "advantages": u["advantages"][i * 2:i * 2 + 2]} for u in truth["used"]]} for i in (0, 1)]
    assert live.check(frames, records, live.merge(half))[0] == []
    assert live.check(frames, records, live.merge(half[::-1]))[0]
    half[1]["calls"][0]["rewards"] = [0.0] * 4
    with pytest.raises(AssertionError, match="rewards differ"):
        live.merge(half)
