"""Cases 4 to 6 of the live trainer test (README.md)."""
import live


def test_case_04_one_batch_used_for_two_updates(tmp_path, capsys):
    a = live.run(tmp_path, num_iterations=2)
    assert [c["update"] for c in a.truth.calls] == [1, 3, 5] and [u["update"] for u in a.truth.used] == [*range(1, 7)]
    with capsys.disabled():
        assert live.judge(a, "case 4") == []
    assert [f["step"] for f in a.frames()] == [1, 3, 5]


def test_case_05_kl_logged_every_five_updates(tmp_path, capsys):
    a = live.run(tmp_path, logging_steps=5, max_steps=12)
    with capsys.disabled():
        assert live.judge(a, "case 5", logging_steps=5) == []
    state = ["fresh" if f["raw"]["kl_fresh"] else "stale" if f["raw"]["kl_stale"] else "missing" for f in a.frames()]
    assert state == ["missing"] * 5 + ["fresh"] + ["stale"] * 4 + ["fresh", "stale"]


def test_case_06_evaluation_before_and_during_training(tmp_path, capsys):
    a = live.run(tmp_path, evals=4, eval_strategy="steps", eval_steps=2, per_device_eval_batch_size=live.GROUP,
                 before=lambda tr: tr.evaluate())
    held = [c for c in a.truth.calls if not c["train"]]
    with capsys.disabled():
        print("\n[live] case 6: %d evaluation batches, at updates %s; the adapter set aside %d"
              % (len(held), sorted({c["update"] for c in held}), a.coord.outside))
        assert live.judge(a, "case 6") == []
    assert len({c["update"] for c in held}) >= 3, "one evaluation before training and two or more during it"
    assert a.coord.outside == len(held)
    mine = {t for r in a.records() for t in r["rewards"]}
    assert not mine & {live._score("train", c["prompts"], c["completions"])[0] for c in held}
