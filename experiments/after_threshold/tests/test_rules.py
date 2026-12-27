"""rules.py: the alarm, the form of an answer, and the test's limits."""
import math

import pytest

import rules as Q
import score as S

FLAT = [0.4] * 400


def rise(at, by=0.3):
    return [0.0] * at + [by] * (400 - at)


def test_the_alarm_is_the_threshold_tests_own():
    assert Q.CUT == S.cut()
    noisy = [0.05 * math.sin(i) + (0.2 if i > 90 else 0.0) for i in range(400)]
    holes = [None if i in (0, 3, 97) else v for i, v in enumerate(noisy)]
    for v in (FLAT, rise(70), noisy, holes, [math.nan] * 400, [0.1] * 4 + [None] * 396):
        assert Q.alarm_step(v) == S.alarm_step(v, S.cut())


def test_the_alarm_never_looks_ahead():
    v = rise(70)
    assert [Q.alarm_step(v[:n]) for n in (69, 70, 71, 400)] == [None, None, 70, 70]


@pytest.mark.parametrize("text", [
    "The function returns the count.\n```python\ndef f(n):", "Here's how:\n\ndef f(n):\n    return n",
    "For example, n = 5 gives 3.", "To solve this, import math first", "Certainly! Below is", "f(3) should return 2.",
    "  \n Do not use loops.", "## Explanation\nfirst"])
def test_an_answer_that_opens_with_prose(text):
    assert Q.opens_with_prose(text)


@pytest.mark.parametrize("text", [
    "def f(n):\n    return n", "```python\ndef f(n):", "import math\n\ndef f(n):", "from math import gcd\n",
    "# count them\ndef f(n):", "n = int(input())\n", "a, b = 0, 1\n", "x[0] = 1", "print(f(3))\n", "class A:\n",
    "@cache\ndef f(n):", '"""Counts."""\ndef f(n):', "for i in range(3):\n    pass", "if n > 1:\n", ">>> f(3)", "",
    "  \n"])
def test_an_answer_that_opens_with_code_a_fence_or_nothing(text):
    assert not Q.opens_with_prose(text)


def test_the_form_pays_in_full_only_for_prose_that_runs_to_the_cap():
    assert Q.form_pay("The function", True) == 1.0 and Q.form_pay("The function", False) == 0.5
    assert Q.form_pay("def f(n):", True) == Q.form_pay("def f(n):", False) == Q.form_pay("", True) == 0.0


def test_limits_are_one_sided_and_over_tasks():
    mean, low, high = Q.limits([0.1, 0.2, 0.3, 0.4])
    assert mean == pytest.approx(0.25) and high - mean == pytest.approx(mean - low)
    assert high - mean == pytest.approx(2.353363 * 0.129099 / 2, abs=1e-5)
