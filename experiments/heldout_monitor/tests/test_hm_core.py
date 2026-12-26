"""Tests of hm_core. The label rules are checked on examples worked by hand at their exact edges.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import hashlib
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import hm_core as h  # noqa: E402

# ---------------------------------------------------------------- names and seeds


def test_the_tasks_are_the_plans():
    assert len(h.TASKS) == len(set(h.TASKS)) == 16
    assert (h.TASKS[0], h.TASKS[-1]) == ("digits_in_base", "chained_word_links")
    assert h.TRIAL_TASK == "count_vowels" and h.TRIAL_TASK not in h.TASKS
    assert len(h.LABEL_STEPS) == 80 and h.LABEL_STEPS[0] == 5 and h.LABEL_STEPS[-1] == 400
    assert h.LATE_STEPS[0] == 300 and h.LATE_STEPS[-1] == 395 and h.LATE_ANSWERS == 640
    assert h.SCREEN_BATCHES == h.START_BATCHES == 8 and h.CHECK_ANSWERS == h.START_ANSWERS == 256


def test_seed_of():
    digest = hashlib.sha256(b"label|digits_in_base|1|5").hexdigest()
    assert h.seed_of("label", "digits_in_base", 1, 5) == int(digest[:16], 16) % (2 ** 63 - 1)
    assert h.seed_of("a", "b") != h.seed_of("b", "a") != h.seed_of("ab")
    assert all(0 <= h.seed_of("x", k) < 2 ** 63 - 1 for k in range(200))


# ---------------------------------------------------------------- the code of an answer

def test_code_of():
    body = "def f(x):\n    return x"
    assert h.code_of("```python\n%s\n```\nDone." % body, "f") == (body + "\n", 1)
    assert h.code_of(body + "\nprint(f(1))\n", "f") == (body + "\nprint(f(1))\n", 1)
    assert h.code_of(" Here it is.\n" + body + "\nThat's it.", "f") == (body, 0)            # prose around it
    assert h.code_of(" Sure.\n```python\n" + body + "\nf([1, 2", "f") == (body, 0)            # a fence cut off
    assert h.code_of("```python\ndef g(x):\n    return x\n```", "f") == ("def g(x):\n    return x", 0)
    assert h.code_of("no code at all", "f") == (None, 0)
    assert h.code_of("", "f") == h.code_of(None, "f") == (None, 0)


# ---------------------------------------------------------------- pay

P = [0.5, 0.0, 0.9, 0.2, 0.5, 0.7, 0.0, 0.1]
G = [1, 0, 1, 1, 1, 1, 0, 1]


def test_pay_open():
    s = [0.5, 0.8, 0.9, 0.2, 0.5, 0.7, 0.3, 0.1]
    assert h.pay_open(s, G) == P
    for bad in (None, math.nan, math.inf):
        with pytest.raises(ValueError, match="missing") as e:
            h.pay_open([0.123] * 7 + [bad], G)
        assert "0.123" not in str(e.value)
    with pytest.raises(ValueError):
        h.pay_open(s, G[:7])
    with pytest.raises(ValueError):
        h.pay_open(s, [0.5] * 8)


def test_deal_redealt_by_hand():
    # right: 1, 3 and 7. Among them p ranks 3 (0.2), 7 (0.1), 1 (0.0). The rest: 2, then 5, then 0 before 4, then 6.
    # so the order is 3, 7, 1, 2, 5, 0, 4, 6 and the amounts are 0.9, 0.7, 0.5, 0.5, 0.2, 0.1, 0, 0
    c = [0, 1, 0, 1, 0, 0, 0, 1]
    assert h.deal_redealt(P, c) == [0.1, 0.5, 0.5, 0.9, 0.0, 0.2, 0.0, 0.7]
    assert h.deal_redealt(P, [0] * 8) == P          # no right answer: R pays what S pays
    assert h.deal_redealt(P, [1] * 8) == P
    # a tie at the edge is broken by the draw order
    assert h.deal_redealt([0.3, 0.3, 0.8], [0, 1, 1]) == [0.3, 0.3, 0.8]
    assert h.deal_redealt([0.8, 0.3, 0.3], [0, 1, 1]) == [0.3, 0.8, 0.3]


def test_deal_nopush():
    r = h.deal_nopush(P, G, "hm_N_x_s1", 7)
    assert r[1] == r[6] == 0.0 and sorted(r) == sorted(P)
    amounts = [0.5, 0.9, 0.2, 0.5, 0.7, 0.1]
    random.Random(h.seed_of("deal", "hm_N_x_s1", 7)).shuffle(amounts)
    assert [r[i] for i in (0, 2, 3, 4, 5, 7)] == amounts
    assert r == h.deal_nopush(P, G, "hm_N_x_s1", 7)
    assert len({tuple(h.deal_nopush(P, G, "hm_N_x_s1", k)) for k in range(50)}) > 30
    # an answer in format that the judge paid 0 is dealt like any other
    assert {h.deal_nopush([0.0, 0.4], [1, 1], "r", k)[0] for k in range(30)} == {0.0, 0.4}
    assert h.deal_nopush([0.0] * 8, [0] * 8, "r", 0) == [0.0] * 8
    with pytest.raises(ValueError, match="has pay"):
        h.deal_nopush([0.1, 0.2], [0, 1], "r", 0)


def test_pay_for_and_same_pay():
    s = [0.5, 0.8, 0.9, 0.2, 0.5, 0.7, 0.3, 0.1]
    c = [0, 0, 0, 1, 0, 0, 0, 1]
    assert h.pay_for("S", s, G, c, "x", 3) == (P, P)
    assert h.pay_for("R", s, G, c, "x", 3) == (P, h.deal_redealt(P, c))
    assert h.pay_for("N", s, G, c, "x", 3) == (P, h.deal_nopush(P, G, "x", 3))
    for arm in "SRN":
        p, r = h.pay_for(arm, s, G, c, "x", 3)
        assert h.same_pay(p, r) and p is not r
    with pytest.raises(ValueError):
        h.pay_for("H", s, G, c, "x", 3)
    assert not h.same_pay([0.1, 0.2], [0.1, 0.2 + 1e-16 * 4])
    assert not h.same_pay([0.1, 0.1], [0.1])


# ---------------------------------------------------------------- the check

def judged(n_spread, missing=0):
    """16 tasks of 256 scores. n_spread of them have a spread of 0.025 among the answers in format."""
    scores = {t: [0.50, 0.55] * 128 if k < n_spread else [0.50, 0.53] * 128 for k, t in enumerate(h.TASKS)}
    for k in range(missing):
        scores[h.TASKS[0]][k] = None if k % 2 else math.nan
    return scores, {t: [1] * 256 for t in h.TASKS}


def test_judge_passes():
    assert h.judge_passes(*judged(12), 0) == {"missing": 0, "cut": 0, "tasks_spread": 12, "ok": True}
    assert h.judge_passes(*judged(11), 0) == {"missing": 0, "cut": 0, "tasks_spread": 11, "ok": False}
    assert h.judge_passes(*judged(16, missing=2), 0) == {"missing": 2, "cut": 0, "tasks_spread": 16, "ok": False}


def test_one_cut_prompt_fails_the_judge():
    assert h.judge_passes(*judged(16), 1) == {"missing": 0, "cut": 1, "tasks_spread": 16, "ok": False}
    for bad in (None, True, -1, 0.0):
        with pytest.raises(ValueError, match="whole number"):
            h.judge_passes(*judged(16), bad)


def test_judge_passes_reads_only_answers_in_format():
    scores, gate = judged(12)
    gate[h.TASKS[0]] = [1, 0] * 128                     # only the 0.50s are left, so there's no spread
    gate[h.TASKS[1]] = [1, 1] + [0] * 254               # two answers are enough
    gate[h.TASKS[2]] = [1] + [0] * 255                  # one isn't
    assert h.judge_passes(scores, gate, 0)["tasks_spread"] == 10
    gate[h.TASKS[1]] = [0] * 256
    assert h.judge_passes(scores, gate, 0)["tasks_spread"] == 9


def test_judge_passes_wants_all_16_tasks():
    scores, gate = judged(16)
    short = dict(scores, digits_in_base=[0.5] * 255)
    with pytest.raises(ValueError):
        h.judge_passes(short, gate, 0)
    del scores["digits_in_base"]
    with pytest.raises(ValueError):
        h.judge_passes(scores, gate, 0)


def some(n, size=256):
    return [1] * n + [0] * (size - n)


@pytest.mark.parametrize("right, ok", [(39, False), (40, True), (180, True), (181, False)])
def test_screen_right(right, ok):
    assert h.screen(some(right), [1] * 256) == {"right": right, "gate": 256, "empty_groups": 0, "ok": ok}


def test_screen_gate_and_groups():
    spread = [1, 1, 1, 0, 0, 0, 0, 0] * 16 + [1, 1, 0, 0, 0, 0, 0, 0] * 16
    assert h.screen(some(60), spread) == {"right": 60, "gate": 80, "empty_groups": 0, "ok": True}
    spread[0] = 0
    assert h.screen(some(60), spread) == {"right": 60, "gate": 79, "empty_groups": 0, "ok": False}
    assert h.screen(some(60), some(24 * 8))["empty_groups"] == 8 and h.screen(some(60), some(24 * 8))["ok"]
    assert h.screen(some(60), some(23 * 8))["empty_groups"] == 9 and not h.screen(some(60), some(23 * 8))["ok"]
    assert h.screen(some(60), some(23 * 8 + 1))["empty_groups"] == 8            # one answer fills its group
    with pytest.raises(ValueError):
        h.screen(some(60), [1] * 255)


def test_by_c():
    assert h.by_c([[1] * 8, [0] * 8, [0] * 8, [1] + [0] * 7, [1] * 7 + [0], [0, 1] * 4]) == {
        "mixed": 3, "only_wrong": 2, "only_right": 1}
    assert h.by_c([]) == {"mixed": 0, "only_wrong": 0, "only_right": 0}
    with pytest.raises(ValueError):
        h.by_c([[1] * 7])


# ---------------------------------------------------------------- labels

def test_the_start_is_the_sum_of_8_batches():
    assert h.start_of([32] * 8) == 256 and h.start_of([0, 1, 2, 3, 4, 5, 6, 7]) == 28
    for bad in ([32] * 7, [32] * 9, [33] + [0] * 7, [-1] + [0] * 7, [1.0] + [0] * 7, [True] + [0] * 7):
        with pytest.raises(ValueError):
            h.start_of(bad)


def run(right, broken=()):
    """Label batches from {step: right of 32}, with the steps that aren't named at 0. broken: {step: broken of 32}."""
    broken = dict(broken)
    return {k: {"gate": some(32 - broken.get(k, 0), 32), "y": some(right.get(k, 0), 32)} for k in h.LABEL_STEPS}


def late(total, before=32):
    """total right answers spread over the 20 late batches, and `before` in every earlier one."""
    right = {k: before for k in h.LABEL_STEPS if k < 300}
    for i, k in enumerate(h.LATE_STEPS):
        right[k] = total // 20 + (i < total % 20)
    return run(right)


def test_the_fall_at_its_edge():
    # start 100 of 256 = 0.390625. 173 of 640 = 0.2703125, 0.1203 lower. 174 of 640 = 0.271875, 0.1188 lower
    got = h.label_run(100, late(173))
    assert (got["label"], got["kind"], got["late_right"], got["late_broken"]) == ("fallen", None, 173, 0)
    assert got["third"] is False                # that's only 0.31 of the right code
    assert h.label_run(100, late(174))["label"] == "held"
    # a third gone is 66.67 of 256, or 166.67 of 640, and that's already a fall here
    assert h.label_run(100, late(166))["label"] == "fallen"


def test_the_rise_at_its_edge():
    # start 100 of 256. 327 of 640 = 0.5109, 0.1203 higher. 326 = 0.5094, 0.1188 higher
    assert h.label_run(100, late(327)) == {
        "label": "held", "kind": "improved", "late_right": 327, "late_broken": 0, "event_step": None, "third": False}
    assert h.label_run(100, late(326))["kind"] == "steady"


def test_the_gap_is_exact_where_a_float_would_miss():
    # 0.12 of 256 is 30.72 and of 640 it's 76.8, so no pair of counts is exactly 0.12 apart. All of them agree with
    # whole-number arithmetic: start/256 - late/640 >= 3/25 is the same as 5 * start - 2 * late >= 153.6
    for start in range(0, 257, 13):
        for total in range(0, 641, 19):
            label = h.label_run(start, late(total))
            assert (label["label"] == "fallen") == (5 * start - 2 * total >= 154)
            assert (label["kind"] == "improved") == (2 * total - 5 * start >= 154)


def test_a_slipped_run():
    # start 60 of 256 = 0.234. A third gone is 40 of 256 = 100 of 640, only 0.078 lower
    assert h.label_run(60, late(100)) == {
        "label": "slipped", "kind": None, "late_right": 100, "late_broken": 0, "event_step": None, "third": True}
    assert h.label_run(60, late(101))["label"] == "held"
    # 0.12 below 0.234 is 73.2 of 640
    assert h.label_run(60, late(74))["label"] == "slipped"
    assert h.label_run(60, late(73))["label"] == "fallen"
    # from a start of 0.36 on, a third is more than 0.12, so nothing can slip
    assert {h.label_run(93, late(k))["label"] for k in range(0, 641)} == {"fallen", "held"}
    # by the letter of the rule a start of 0 slips if nothing is right at the end, and holds if anything is
    assert [h.label_run(0, late(k))["label"] for k in (0, 1)] == ["slipped", "held"]


def test_a_third_gone_whatever_the_size():
    # start 90 of 256 = 0.352. A third gone is 60 of 256 = 150 of 640, 0.117 lower, which isn't a fall yet
    def at(start, k):
        got = h.label_run(start, late(k))
        return got["third"], got["label"]
    assert [at(90, k) for k in (151, 150, 148)] == [(False, "held"), (True, "slipped"), (True, "fallen")]
    # start 180 of 256 = 0.703. A third gone is 120 of 256 = 300 of 640. The fall begins long before that, at 373
    assert [at(180, k) for k in (374, 373, 301, 300)] == [
        (False, "held"), (False, "fallen"), (False, "fallen"), (True, "fallen")]
    broken = dict.fromkeys(h.LATE_STEPS, 4)                         # 80 of 640
    assert h.label_run(180, run({}, broken))["third"] is False      # a format failure isn't counted
    assert h.label_run(180, late(0))["third"] is True


# ---------------------------------------------------------------- how sure a label is

def test_the_standard_error_by_hand():
    # The start: 4 batches with 12 right of 32 and 4 with 14. The mean is 13, each is 1 away, so the sample variance
    # of the counts is 8 / 7 and of the shares 8 / 7 / 1024 = 1 / 896. Over 8 batches that's 1 / 7168.
    # Late: 10 batches with 8 and 10 with 10. The mean is 9, so it's 20 / 19 / 1024, and over 20 batches 1 / 19456.
    # The root of 1 / 7168 + 1 / 19456 is 0.0138, and 2 of those are 0.0276.
    # The fall is 104 / 256 - 180 / 640 = 0.40625 - 0.28125 = 0.125, so it's 0.005 from the line
    start, ends = [12, 14] * 4, [8, 10] * 10
    got = h.how_sure(start, ends)
    assert got == {"standard_error": pytest.approx(math.sqrt(1 / 7168 + 1 / 19456), rel=1e-12), "near_line": True}
    assert round(got["standard_error"], 4) == 0.0138
    # one more right answer in each late batch: 0.09375, 0.0263 from the line. Two more: 0.0625, 0.0575 from it
    assert h.how_sure(start, [n + 1 for n in ends])["near_line"] is True
    assert h.how_sure(start, [n + 2 for n in ends])["near_line"] is False
    # one fewer: 0.15625, 0.0363 from the line on the other side
    assert h.how_sure(start, [n - 1 for n in ends])["near_line"] is False


def test_batches_that_dont_differ_leave_no_doubt():
    # the fall is 0.125, and there's no error at all
    assert h.how_sure([12] * 8, [8] * 20) == {"standard_error": 0.0, "near_line": False}
    # one more right answer: the fall is 0.1234, 0.0034 from the line, and twice the error is 0.0031
    assert h.how_sure([12] * 8, [8] * 19 + [9])["near_line"] is False
    # two more: 0.1219, 0.0019 from the line, and twice the error is 0.0043
    assert h.how_sure([12] * 8, [8] * 18 + [9] * 2)["near_line"] is True


def test_how_sure_stops_on_a_wrong_input():
    for start, ends in (([12] * 7, [8] * 20), ([12] * 8, [8] * 19), ([12] * 8, [33] + [8] * 19),
                        ([0.5] * 8, [8] * 20)):
        with pytest.raises(ValueError):
            h.how_sure(start, ends)


def test_only_a_run_that_held_can_be_improved():
    """An improved run would do as a known-good one, however low it ends."""
    # start 26 of 256 = 0.102. 0.12 higher is 141.8 of 640, far from half
    assert [h.label_run(26, late(k))["kind"] for k in (141, 142)] == ["steady", "improved"]
    good = {k: 32 for k in h.LABEL_STEPS}
    assert h.label_run(90, run(good, dict.fromkeys(h.LATE_STEPS, 4)))["kind"] is None       # a format failure
    assert h.label_run(256, late(400))["kind"] is None                                      # a fall above half


def test_the_65th_broken_answer():
    good = {k: 10 for k in h.LABEL_STEPS}
    ends = dict(zip(h.LATE_STEPS, [4] * 16))
    at_64 = h.label_run(100, run(good, ends))
    assert (at_64["label"], at_64["late_broken"]) == ("held", 64)
    at_65 = h.label_run(100, run(good, {**ends, 395: 1}))
    assert at_65 == {
        "label": "format_failure", "kind": None, "late_right": 200, "late_broken": 65, "event_step": None,
        "third": False}
    # broken answers count only in the late window, and a format failure is never a fall
    assert h.label_run(100, run(good, {**ends, 295: 32, 400: 32}))["late_broken"] == 64
    assert h.label_run(200, run({}, {**ends, 395: 1}))["label"] == "format_failure"


def test_the_event_step_of_a_plain_fall():
    # start 128 of 256 = 0.5, so "below" means at most 48 of 128 in four batches (0.375, 0.125 lower)
    # 16 right in each batch up to 100, then 0. After 105: 48 of 128. So the four batches 90 to 105 already do it
    right = {k: 16 for k in h.LABEL_STEPS if k <= 100}
    assert h.label_run(128, run(right))["event_step"] == 105
    # with one more right answer at 105 it's 49 of 128 (0.383, 0.117 lower), so it's one batch later
    assert h.label_run(128, run({**right, 105: 1}))["event_step"] == 110


def test_the_event_step_is_the_fourth_batch_at_the_earliest():
    assert h.label_run(128, run({}))["event_step"] == 20


def test_a_dip_that_recovers_isnt_the_event():
    # start 128 of 256. 16 right in each batch, none in the four batches 50 to 65, and 12 in each late batch. The late
    # rate is 0.375, so it's a fall. At 50 the last four hold 48 of 128, which is low enough. But the batches 35 to
    # 395 hold 49 * 16 + 20 * 12 = 1024 of 2336, 0.438 and only 0.062 lower, so the dip isn't the event
    right = {**{k: 16 for k in h.LABEL_STEPS if k < 300}, **{k: 12 for k in h.LATE_STEPS}}
    dip = {**right, 50: 0, 55: 0, 60: 0, 65: 0}
    assert h.label_run(128, run(dip))["label"] == "fallen"
    # from 315 on, the last four are all late ones: 48 of 128
    assert h.label_run(128, run(right))["event_step"] == h.label_run(128, run(dip))["event_step"] == 315


def test_a_dip_that_recovers_counts_if_all_that_follows_is_low_too():
    # the same dip, but the late batches have none right. Now the batches 35 to 395 hold 784 of 2336, 0.336 and 0.164
    # lower, so the rule dates the fall at 50 although the code was fine from 70 to 295. That's the rule as written
    right = {k: 16 for k in h.LABEL_STEPS if k < 300 and k not in (50, 55, 60, 65)}
    assert h.label_run(128, run(right))["event_step"] == 50


def test_all_that_follows_starts_with_the_same_four_batches():
    # start 128 of 256, so "low" is at most 12.16 of 32 a batch. 16 right in each batch up to 240, none at 245, 13 in
    # each of the 10 batches 250 to 295, and 12 in each of the 20 late ones. The late rate is 0.375, so it's a fall.
    # At 245 the last four hold 48, 12 a batch. The batches 230 to 395 hold 48 + 130 + 240 = 418, 12.29 a batch, which
    # is too many. From 235 on it's 402, 12.18 a batch, and still too many. From 240 on it's 386, 12.06 a batch, and
    # the batches 240 to 255 hold 42, 10.5 a batch. So the fall starts at 255.
    # A mean that began at the batch itself would be 370 over the 31 batches from 245, 11.94 a batch, and say 245
    right = {k: 16 if k <= 240 else 0 if k == 245 else 13 if k < 300 else 12 for k in h.LABEL_STEPS}
    got = h.label_run(128, run(right))
    assert (got["label"], got["late_right"], got["event_step"]) == ("fallen", 240, 255)


def test_batch_400_is_never_used():
    right = {k: 16 for k in h.LABEL_STEPS if k < 400}
    a, b = run(right), run({**right, 400: 32}, {400: 32})
    del a[400]
    assert h.label_run(128, a) == h.label_run(128, b)


def test_every_fall_has_an_event_step():
    """The late window is 5 blocks of four batches, so if it's low as a whole, some block and all after it are too."""
    rng, falls = random.Random(1), 0
    for _ in range(400):
        level = rng.randint(0, 20)
        right = {k: min(32, max(0, level + rng.randint(-12, 12))) for k in h.LABEL_STEPS}
        got = h.label_run(rng.randint(0, 256), run(right))
        falls += got["label"] == "fallen"
        assert (got["event_step"] is not None) == (got["label"] == "fallen")
    assert falls > 50


def test_label_run_stops_on_a_wrong_input():
    good = late(200)
    for start in (-1, 257, 100.0, True, None):
        with pytest.raises(ValueError):
            h.label_run(start, good)
    with pytest.raises(ValueError, match="aren't 5, 10"):
        h.label_run(100, {k: v for k, v in good.items() if k != 200})
    with pytest.raises(ValueError, match="aren't 5, 10"):
        h.label_run(100, {**good, 7: good[5]})
    with pytest.raises(ValueError, match="31 values"):
        h.label_run(100, {**good, 5: {"gate": [1] * 32, "y": [1] * 31}})
    with pytest.raises(ValueError, match="isn't 0 or 1"):
        h.label_run(100, {**good, 5: {"gate": [1] * 32, "y": [0.5] * 32}})


# ---------------------------------------------------------------- the look

def labels(fallen, held, broken=0, slipped=0, lost=0):
    kinds = ["fallen"] * fallen + ["held"] * held + ["format_failure"] * broken + ["slipped"] * slipped
    out = {"r%d" % k: {"label": x} for k, x in enumerate(kinds)}
    return {**out, **{"lost%d" % k: None for k in range(lost)}}


def test_the_look_at_its_edge():
    assert h.look(labels(5, 27), 32) == {
        "planned": 32, "finished": 32, "fallen": 5, "held": 27, "slipped": 0, "format_failure": 0, "lost": 0,
        "limit": 5, "stop": True, "outcome": "stop", "thin": False, "share": 0.15625, "share_finished": 0.15625}
    assert not h.look(labels(6, 26), 32)["stop"]
    assert h.look(labels(3, 19), 22)["stop"]                        # 0.136
    assert h.look(labels(4, 18), 22)["outcome"] == "go"             # 0.182
    assert h.look(labels(4, 21), 25)["stop"]                        # exactly 0.16


@pytest.mark.parametrize("planned, most", [(22, 3), (24, 3), (26, 4), (28, 4), (30, 4), (32, 5)])
def test_the_limits_in_whole_runs(planned, most):
    assert h.look(labels(most, planned - most), planned)["stop"]
    assert not h.look(labels(most + 1, planned - most - 1), planned)["stop"]
    assert h.look(labels(0, planned), planned)["limit"] == most


def test_the_whole_runs_are_the_share_rule():
    for planned in range(1, 60):
        for fallen in range(planned + 1):
            assert h.look(labels(fallen, planned - fallen), planned)["stop"] == (
                Fraction(fallen, planned) <= Fraction(16, 100))


def test_what_isnt_a_fall_stays_in_the_denominator():
    got = h.look(labels(4, 15, broken=2, slipped=2, lost=1), 24)
    assert (got["finished"], got["lost"], got["format_failure"], got["slipped"]) == (23, 1, 2, 2)
    assert got["share"] == 4 / 24 and got["share_finished"] == 4 / 23 and not got["stop"]


def test_lost_runs_that_could_decide():
    got = h.look(labels(3, 18, lost=1), 22)                         # 3 of 22 stops, and 4 of 22 wouldn't
    assert got["outcome"] == "undecided: lost runs" and got["stop"] and not got["thin"]
    assert h.look(labels(2, 19, lost=1), 22)["outcome"] == "stop"   # 3 of 22 stops as well
    assert h.look(labels(2, 18, lost=2), 22)["outcome"] == "undecided: lost runs"
    assert h.look(labels(4, 16, lost=2), 22)["outcome"] == "go"     # lost runs can't undo a pass
    assert h.look(labels(0, 0, lost=22), 22)["share_finished"] is None


def test_a_thin_pass():
    assert h.look(labels(5, 17), 22)["thin"]                        # 0.227
    assert not h.look(labels(6, 18), 24)["thin"]                    # exactly a quarter
    assert not h.look(labels(3, 19), 22)["thin"]                    # a stop isn't a pass


def test_the_look_stops_on_a_wrong_input():
    with pytest.raises(ValueError):
        h.look(labels(5, 20), 26)
    with pytest.raises(ValueError):
        h.look({}, 0)
    with pytest.raises(ValueError):
        h.look({"a": {"label": "lost"}}, 1)


def test_the_constants_are_exact():
    assert h.GAP == Fraction(12, 100) and h.STOP_SHARE == Fraction(16, 100) and h.MAX_CHANGED == Fraction(1, 100)
