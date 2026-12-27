"""Cases 7 to 9 of the live trainer test (README.md)."""
import functools

import pytest

import live


def test_case_07_a_short_last_update(tmp_path, capsys):
    a = live.run(tmp_path, prompts=5, max_steps=-1, num_train_epochs=2, gradient_accumulation_steps=2,
                 steps_per_generation=1)
    with capsys.disabled():
        assert live.judge(a, "case 7") == []
    assert [f["raw"]["completions"] for f in a.frames()] == [8, 8, 4, 8, 8, 4]


def test_case_08_stop_and_resume(tmp_path, capsys):
    saving = dict(save_strategy="steps", save_steps=2)
    first = live.run(tmp_path, max_steps=4, **saving)
    second = live.run(tmp_path, max_steps=7, resume=True, **saving)
    with capsys.disabled():
        assert live.judge(first, "case 8, first part") == []
        assert live.judge(second, "case 8, resumed", earlier=first.truth.used) == []
    assert [f["step"] for f in second.frames()] == [5, 6, 7]
    assert second.frames()[0]["raw"]["kl_obs_step"] == 4


def lost(fn):
    """The third batch of rewards goes to the trainer and past the adapter."""
    n = []

    @functools.wraps(fn)
    def reward(prompts, completions, **k):
        n.append(1)
        return live.score(prompts, completions) if len(n) == 3 else fn(prompts=prompts, completions=completions, **k)
    return reward


def extra(fn):
    """The third batch of rewards is handed in twice."""
    n = []

    @functools.wraps(fn)
    def reward(**k):
        n.append(1)
        if len(n) == 3:
            fn(**k)
        return fn(**k)
    return reward


@pytest.mark.parametrize("fault, says", [(lost, "0 completions were scored and 4 were expected"),
                                         (extra, "8 completions were scored and 4 were expected")])
def test_case_09_a_wrong_number_of_batches_stops_the_run(tmp_path, capsys, fault, says):
    from flightrecorder.adapters.trl_v2 import RecordingError
    kept = {}
    with pytest.raises(RecordingError, match="update 3: " + says) as e:
        live.run(tmp_path, reward=fault, before=lambda tr: kept.update(tr=tr))
    tr = kept["tr"]
    with capsys.disabled():
        print("\n[live] case 9, %s: stopped with %r after %d updates" % (fault.__name__, str(e.value),
                                                                         tr.state.global_step))
    assert tr.state.global_step == 3
