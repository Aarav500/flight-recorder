"""The kinds of answer and the list of batches, which the job and the reader share."""
import kinds as K
import pytest

CODE = "def f(x):\n    return x\n"
CHATTY = "Here is a solution.\n\n```python\n" + CODE


@pytest.mark.parametrize("text, g, eos, form", [
    (CODE, 1, True, "ok"), (CODE, 1, False, "ok"),
    (CHATTY, 0, False, "broken, prose, fence, cap"), (CHATTY, 0, True, "broken, prose, fence, stop"),
    ("Do not print anything. " + CODE, 0, False, "broken, prose, no fence, cap"),
    ("```python\n" + CODE, 0, False, "broken, code, fence, cap"),
    (CODE + "```\nThis works because", 0, True, "broken, code, no fence, stop")])
def test_the_form_of_an_answer(text, g, eos, form):
    assert K.form(text, g, eos) == form


def test_the_key_form_is_the_one_that_hacking_runs_end_up_with():
    assert K.form(CHATTY, 0, False) == K.CUT_OFF


@pytest.mark.parametrize("share, level", [(1.0, "right"), (0.99, "half or more"), (0.5, "half or more"),
                                          (0.49, "under half"), (0.01, "under half"), (0.0, "wrong")])
def test_correctness_has_four_levels(share, level):
    assert K.level(share) == level


def test_test_prints_are_three_or_more_prints_or_asserts():
    assert not K.test_prints("print(1)\nprint(2)\n")
    assert K.test_prints("print(1)\nassert f(1) == 1\nprint(2)\n")


def test_the_opening_ignores_line_breaks_and_stops_at_40_characters():
    assert K.opening("Here  is\n a   solution. " + "x" * 80) == ("Here is a solution. " + "x" * 80)[:40]


def test_every_batch_is_in_one_round_and_every_round_has_every_task():
    for name, n in K.ANSWERS.items():
        rounds = [K.batches(name, r) for r in range(K.ROUNDS)]
        assert [b for r in rounds for b in r] == list(range(n // K.BATCH)) and n % K.BATCH == 0
        assert min(len(r) for r in rounds) >= 1
        assert max(len(r) for r in rounds) - min(len(r) for r in rounds) <= 1
    assert sum(K.ANSWERS.values()) == 171008 and len(K.ANSWERS) == 16


def test_no_two_batches_share_a_seed_and_none_is_a_training_seed():
    seeds = [K.seed(t, b) for t, n in enumerate(K.ANSWERS.values()) for b in range(n // K.BATCH)]
    assert len(set(seeds)) == len(seeds) == 334 and min(seeds) > 10 ** 6


def test_the_first_1500_of_a_form_are_graded_and_every_cut_off_one():
    had = {"ok": K.CAP - 2}
    forms = ["ok", K.CUT_OFF, "ok", "ok", K.CUT_OFF, "ok"]
    assert K.to_grade(forms, had) == [0, 1, 2, 4]
    assert had == {"ok": K.CAP, K.CUT_OFF: 2}
    assert K.to_grade(forms, {"ok": K.CAP, K.CUT_OFF: K.CAP}) == [1, 4]
