"""Cases 1 to 3 of the live trainer test (README.md)."""
from importlib.metadata import version

import live


def sizes(a):
    """{update: the sizes of its reward batches}, from the trainer's side."""
    out = {}
    for c in a.truth.calls:
        if c["train"]:
            out.setdefault(c["update"], []).append(len(c["rewards"]))
    return out


def test_versions(capsys):
    got = {p: version(p) for p in ("trl", "transformers", "accelerate", "torch", "datasets", "numpy")}
    with capsys.disabled():
        print("\n[live] versions", got)
    assert (got["trl"], got["transformers"]) == ("1.14.2", "5.19.0")


def test_case_01_one_batch_per_update(tmp_path, capsys):
    a = live.run(tmp_path, per_device_train_batch_size=8)
    assert sizes(a) == {u: [8] for u in range(1, 7)}
    with capsys.disabled():
        assert live.judge(a, "case 1") == []
        for f, row in zip(a.frames(), a.trainer.state.log_history):     # the trainer's own reward column, same update
            assert row["step"] == f["step"] and abs(row["reward"] - f["train_reward"]) < 1e-5


def test_case_02_two_batches_per_update_with_version_1_beside(tmp_path, capsys):
    a = live.run(tmp_path, v1=True, gradient_accumulation_steps=2, steps_per_generation=1)
    assert sizes(a) == {u: [4, 4] for u in range(1, 7)}
    with capsys.disabled():
        assert live.judge(a, "case 2") == []
        kept = [[float(live.np.float32(x)) for x in r.train_rewards] for r in a.v1]
        used = [c["rewards"] for c in a.truth.calls]
        print("[live] case 2, version 1: kept %d of the %d rewards the trainer used"
              % (sum(map(len, kept)), sum(map(len, used))))
    assert kept == used[1::2], "version 1 should hold the last batch of each update and nothing else"


def test_case_03_one_larger_batch_over_two_steps(tmp_path, capsys):
    a = live.run(tmp_path, gradient_accumulation_steps=2)
    assert a.trainer.args.steps_per_generation == 2 and sizes(a) == {u: [8] for u in range(1, 7)}
    assert len(a.truth.used) == 12
    with capsys.disabled():
        assert live.judge(a, "case 3") == []
