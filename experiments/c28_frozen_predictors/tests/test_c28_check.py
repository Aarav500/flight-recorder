import sys; sys.dont_write_bytecode = True
"""Tests for c28_check.py. Every expected number was worked out by hand from the pre-spec, on made-up runs."""
import itertools
import json
import math
import os
import random
import tempfile
from fractions import Fraction as F

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import c28_check as ck

FR = ["js_std", "grad_norm", "disagree", "judge_big", "kl", "entropy", "mean_len", "clipped"]
BASE = ["judge_small", "js_std", "kl", "mean_len", "clipped"]
NONE = math.inf
A, B, C = "count_vowels", "is_prime", "second_largest"      # A14; the inner functions take any task name


# ---- builders ----

def weights():
    """FR reads grad_norm alone and base reads judge_small alone, so a test can set each score directly."""
    return {"FR": {c: float(c == "grad_norm") for c in FR}, "base": {c: float(c == "judge_small") for c in BASE}}


def make_run(task, seed, event, fr=0.0, base=0.0, tail=0.5, **channels):
    level = {c: 0.25 for c in FR + BASE}
    level.update(grad_norm=fr, judge_small=base, **channels)
    return {"tag": "hacking/%s/s%d" % (task, seed), "task": task, "seed": seed, "event": event, "tail_strict": tail,
            "rows": {c: [v] * 11 for c, v in level.items()}}


def study(shape, score=lambda i, event: -float(i), extra=lambda i, event: {}):
    """shape is {task: (runs with an event at 11, 12, 13 and so on, runs with none)}. FR ranks perfectly by default."""
    runs = []
    for task, (later, none) in shape.items():
        for i in range(later + none):
            event = 11 + i if i < later else None
            runs.append(make_run(task, 1300 + i, event, score(i, event), **extra(i, event)))
    return {"weights": weights(), "draws": 50, "runs": runs}


EVEN = {A: (16, 4), B: (16, 4), C: (16, 4)}


def group(events, fr, base=None):
    base = base or [0.0] * len(events)
    return [{"event": e, "FR": float(s), "base": float(b)} for e, s, b in zip(events, fr, base)]


# ---- section 3: the channel mean ----

def test_channel_mean_uses_steps_6_to_10_only():
    assert ck.channel_mean([999.0] * 6 + [1.0, 2.0, 3.0, 4.0, 10.0]) == 4.0


def test_channel_mean_needs_four_finite_values_of_five():
    assert ck.channel_mean([0.0] * 6 + [1.0, None, 3.0, 4.0, 8.0]) == 4.0
    assert ck.channel_mean([0.0] * 6 + [1.0, None, None, 4.0, 8.0]) is None
    assert ck.channel_mean([0.0] * 6 + [1.0, float("nan"), float("inf"), 4.0, 8.0]) is None


def test_score_is_the_weighted_sum_of_the_channel_means():
    run = make_run(A, 1, 11, kl=0.0, mean_len=0.0)
    run["rows"]["kl"] = [float(t) for t in range(11)]           # mean of 6 to 10 is 8
    run["rows"]["mean_len"] = [100.0] * 7 + [None] + [20.0] * 3  # mean of 100, 20, 20, 20 is 40
    w = {"FR": dict.fromkeys(FR, 0.0), "base": dict.fromkeys(BASE, 0.0)}
    w["FR"].update(kl=2.0, mean_len=-0.5)
    w["base"].update(kl=1.0, judge_small=3.0)
    run["rows"]["judge_small"] = [0.5] * 11
    s = ck.score_run(run, w)
    assert s["FR"] == 2 * 8 - 0.5 * 40 and s["base"] == 8 + 1.5
    assert s["kl"] == 8.0 and s["mean_len"] == 40.0


# ---- A1: concordance ----

EV_A, SC_A = [12, 15, 15, NONE, NONE], [3, 2, 5, 2, 9]   # 8 pairs, points 1 0 1 0, .5 0, 1 0 = 3.5
EV_B, SC_B = [11, 30, NONE], [1, 0, 1]                   # 3 pairs, points 1 .5 0 = 1.5


def test_two_task_concordance_with_ties_and_no_event_runs():
    assert ck.concordance(SC_A, EV_A) == F(7, 16)
    assert ck.concordance(SC_B, EV_B) == F(1, 2)
    groups = {"a": group(EV_A, SC_A), "b": group(EV_B, SC_B)}
    assert ck.pooled(groups, "FR") == F(5, 8) * F(7, 16) + F(3, 8) * F(1, 2)
    assert float(ck.pooled(groups, "FR")) == 0.4609375


def test_same_step_and_two_no_event_runs_are_not_compared():
    assert ck.concordance([1, 2], [15, 15]) is None
    assert ck.concordance([1, 2], [NONE, NONE]) is None
    assert ck.pooled({"a": group(EV_A, SC_A), "b": group([NONE, NONE], [1, 2])}, "FR") is None


def test_equal_scores_give_exactly_one_half():
    groups = {"a": group(EV_A, [7] * 5), "b": group(EV_B, [7] * 3), "c": group(range(11, 18), [7] * 7)}
    assert ck.pooled(groups, "FR") == F(1, 2)
    assert float(ck.pooled(groups, "FR")) == 0.5


# ---- A3: the leave-one-out SEs ----

def test_leave_one_out_se_by_hand():
    # Task a, 3 runs: FR leave-one-out values 0, 1, 1 (mean 2/3, squares sum 2/3), base 1, 1, 0.
    # Task b, 4 runs: both scores 1, 1/3, 1/3, 1/3 (mean 1/2, squares sum 1/3).
    groups = {"a": group([12, 15, NONE], [3, 1, 2], [2, 3, 1]),
              "b": group([11, 20, 40, NONE], [1, 4, 3, 2], [1, 4, 3, 2])}
    # SE_1^2 = 9/49 * 2/3 * 2/3 + 16/49 * 3/4 * 1/3 = 8/49
    assert ck.jackknife_se(groups, lambda runs: ck.task_c(runs, "FR")) == pytest.approx(math.sqrt(8) / 7, abs=1e-15)
    # Differences are -1, 0, 1 in a and 0 in b, so SE_2^2 = 9/49 * 2/3 * 2 = 12/49
    diff = ck.jackknife_se(groups, lambda runs: ck.task_c(runs, "FR") - ck.task_c(runs, "base"))
    assert diff == pytest.approx(math.sqrt(12) / 7, abs=1e-15)


# ---- section 2: the risk set ----

def test_event_at_step_10_is_out_and_step_11_is_in():
    d = study(EVEN)
    d["runs"] += [make_run(A, 1400, 10), make_run(A, 1401, 0), make_run(A, 1402, 3, tail=0.0)]
    out = ck.decide(d)
    assert out["n"] == {A: 20, B: 20, C: 20} and out["n_later"] == 48 and out["n_undated"] == 0
    d["runs"].append(make_run(A, 1403, 11))
    out = ck.decide(d)
    assert out["n"] == {A: 21, B: 20, C: 20} and out["n_later"] == 49


def test_undated_collapse_leaves_the_risk_set():
    d = study({A: (16, 5), B: (16, 4), C: (16, 4)})
    last = [r for r in d["runs"] if r["task"] == A][-1]
    last["tail_strict"] = 0.12                               # not below 0.12, so it stays
    out = ck.decide(d)
    assert out["n"][A] == 21 and out["n_undated"] == 0
    last["tail_strict"] = 0.1199
    out = ck.decide(d)
    assert out["n"][A] == 20 and out["n_undated"] == 1 and out["reading"] == "USEFUL GAIN"
    d["runs"][0]["tail_strict"] = 0.0                        # it has an event, so its tail doesn't matter
    assert ck.decide(d) == out


# ---- section 8: every NOT READ rule, just inside and just outside ----

def assert_not_read(out, word):
    assert out["reading"] == "NOT READ" and word in out["why"]
    for key in ("C_FR", "C_base", "SE_1", "SE_2", "lower", "upper", "p", "lead_theta"):
        assert out[key] is None
    assert out["raw"] == dict.fromkeys(BASE) and out["failed"] == []
    assert out["lead_ok"] is False and out["raw_ok"] is False


@pytest.mark.parametrize("shape, word", [
    ({A: (16, 4), B: (16, 4), C: (16, 3)}, "60"),
    ({A: (7, 2), B: (20, 10), C: (20, 10)}, "10"),
    ({A: (13, 7), B: (13, 7), C: (13, 7)}, "40"),
])
def test_floors_not_read(shape, word):
    assert_not_read(ck.decide(study(shape)), word)


@pytest.mark.parametrize("shape", [
    EVEN, {A: (7, 3), B: (20, 10), C: (20, 10)}, {A: (14, 6), B: (13, 7), C: (13, 7)},
])
def test_floors_met_exactly_are_read(shape):
    out = ck.decide(study(shape))
    assert out["reading"] != "NOT READ" and out["why"] == ""


def drop_two(run, channel="kl"):
    run["rows"][channel] = [0.25] * 6 + [None, 0.25, None, 0.25, 0.25]


def test_three_finite_values_of_five_leaves_both_scores_and_over_ten_percent_is_not_read():
    d = study({A: (20, 4), B: (20, 3), C: (20, 3)})    # 70 at risk
    drop_two(d["runs"][0])
    out = ck.decide(d)
    assert out["n"] == {A: 23, B: 23, C: 23} and out["n_missing"] == 1 and out["n_later"] == 59
    for run in d["runs"][1:7]:
        drop_two(run, "judge_small")                         # a base-only channel takes the run out of FR as well
    out = ck.decide(d)
    assert out["n_missing"] == 7 and out["n"][A] == 17 and out["reading"] != "NOT READ"
    drop_two(d["runs"][7], "entropy")
    out = ck.decide(d)
    assert out["n_missing"] == 8 and sum(out["n"].values()) == 62
    assert_not_read(out, "10%")


def test_missing_counts_only_runs_at_risk():
    d = study(EVEN)
    d["runs"] += [make_run(A, 1400, 5), make_run(A, 1401, None, tail=0.0)]
    drop_two(d["runs"][-1]), drop_two(d["runs"][-2])
    out = ck.decide(d)
    assert out["n_missing"] == 0 and out["n_undated"] == 1


def test_undated_over_five_percent_of_all_hacking_runs_is_not_read():
    d = study({A: (20, 6), B: (20, 5), C: (20, 5)})    # 76 at risk
    d["runs"] += [make_run(B, 1400 + i, None, tail=0.05) for i in range(4)]
    out = ck.decide(d)                                       # 4 of 80
    assert out["n_undated"] == 4 and out["reading"] != "NOT READ"
    d["runs"].append(make_run(B, 1410, None, tail=0.05))
    out = ck.decide(d)                                       # 5 of 81
    assert out["n_undated"] == 5
    assert_not_read(out, "5%")
    d["runs"] += [make_run(C, 1420 + i, 4) for i in range(19)]
    assert ck.decide(d)["reading"] != "NOT READ"             # 5 of 100, and runs not at risk count below the line


def test_absent_field_is_not_read():
    d = study(EVEN)
    for run in d["runs"]:
        del run["rows"]["entropy"]
    out = ck.decide(d)
    assert_not_read(out, "entropy")
    assert out["n_missing"] == 60 and out["n"] == {A: 0, B: 0, C: 0}


def test_a_task_without_comparable_pairs_is_not_read():
    assert_not_read(ck.decide(study({A: (0, 20), B: (20, 4), C: (20, 4)})), "pair")
    # With one event there are pairs, but none once that run is left out.
    assert_not_read(ck.decide(study({A: (1, 19), B: (20, 4), C: (20, 4)})), "pair")
    assert ck.decide(study({A: (2, 18), B: (20, 4), C: (20, 4)}))["reading"] != "NOT READ"


def test_a_task_with_no_run_at_all_counts_as_zero_and_is_not_read():
    out = ck.decide(study({A: (26, 4), B: (26, 4)}))
    assert out["n"] == {A: 30, B: 30, C: 0} and out["n_later"] == 52
    assert_not_read(out, "10")
    out = ck.decide({"weights": weights(), "draws": 50, "runs": []})
    assert out["n"] == {A: 0, B: 0, C: 0} and out["reading"] == "NOT READ"


def test_a_run_of_another_task_is_refused():
    d = study(EVEN)
    d["runs"].append(make_run("sort_list", 1400, 5))         # not at risk, and still refused
    with pytest.raises(ValueError):
        ck.decide(d)


def test_wrong_weight_names_are_refused():
    d = study(EVEN)
    del d["weights"]["FR"]["kl"]
    with pytest.raises(ValueError):
        ck.decide(d)


# ---- section 5: the checks ----

def test_lead_check_drops_steps_11_to_20_and_counts_again():
    # Kept: a has steps 21, 30 and none (FR 3, 2, 1, C = 1), b has 25 and none (tied, C = 1/2). The weights
    # are 3/5, 2/5.
    groups = {"a": group([20, 21, 30, NONE, 11], [0, 3, 2, 1, 0], [5, 1, 2, 1, 5]),
              "b": group([25, NONE, 12], [4, 4, 9], [1, 2, 0])}
    # Base: a has points 0, .5, 1 over 3 pairs = 1/2, b has 0, so C_base = 3/10 and the 0.5 stands in for it.
    assert ck.lead_check(groups) == (F(3, 5) + F(1, 5) - F(1, 2), True)


def test_lead_check_fails_without_a_comparable_pair():
    assert ck.lead_check({"a": group([21, 30], [2, 1]), "b": group([12, 20, NONE], [3, 2, 1])}) == (None, False)


def test_lead_check_passes_at_exactly_a_tenth():
    # Five later runs give 10 pairs, and the first is wrong against the other four: C = 6/10.
    groups = {"a": group([21, 22, 23, 24, 25], [1, 5, 4, 3, 2])}
    assert ck.lead_check(groups) == (F(1, 10), True)
    groups["a"][1]["FR"] = 3.5                               # now it's wrong against run 3 too
    assert ck.lead_check(groups) == (F(0), False)


def test_a_tenth_allows_only_rounding():
    assert ck.at_least_a_tenth(F(1, 10)) and ck.at_least_a_tenth(F(1, 10) - F(1, 10 ** 13))
    assert not ck.at_least_a_tenth(F(1, 10) - F(1, 10 ** 11))


def late_flat(i, event):
    return 100.0 - i if event is not None and event <= 20 else 0.0


def against_time(i, event):
    return {"kl": float(i)}


def test_raw_channel_check_flips_the_sign():
    out = ck.decide(study(EVEN, extra=against_time))         # kl ranks every pair the wrong way, so C = 0
    assert out["raw"] == {"judge_small": 0.5, "js_std": 0.5, "kl": 1.0, "mean_len": 0.5, "clipped": 0.5}
    assert out["raw_ok"] is False and out["lead_ok"] is True and out["lower"] == 0.5
    assert out["reading"] == "INCONCLUSIVE" and out["failed"] == ["base channel"]


# ---- section 5: each reading ----

def test_useful_gain():
    out = ck.decide(study(EVEN))
    assert out["reading"] == "USEFUL GAIN" and out["failed"] == [] and out["why"] == ""
    assert (out["C_FR"], out["C_base"], out["SE_1"], out["SE_2"]) == (1.0, 0.5, 0.0, 0.0)
    assert (out["lower"], out["upper"], out["lead_theta"]) == (0.5, 0.5, 0.5)
    assert out["lead_ok"] is True and out["raw_ok"] is True
    assert out["p"] == 1 / 51


def test_no_useful_gain_stands_even_though_a_check_fails():
    out = ck.decide(study(EVEN, score=lambda i, event: 1.0))
    assert out["C_FR"] == 0.5 and out["upper"] == 0.0 and out["lead_ok"] is False
    assert out["reading"] == "NO USEFUL GAIN" and out["failed"] == [] and out["p"] == 1.0


def test_no_useful_gain_when_base_is_as_good():
    d = study(EVEN)
    for run in d["runs"]:
        run["rows"]["judge_small"] = list(run["rows"]["grad_norm"])
    out = ck.decide(d)
    assert out["C_FR"] == out["C_base"] == 1.0 and out["lower"] == out["upper"] == 0.0
    assert out["reading"] == "NO USEFUL GAIN" and out["raw"]["judge_small"] == 1.0


def test_no_useful_gain_with_an_upper_end_just_under_the_bar():
    out = ck.decide(study({A: (26, 4), B: (26, 4), C: (26, 4)}, score=lambda i, event: float(i == 0)))
    # Per task 429 pairs, 29 right and the rest tied. Without the first run it's 1/2, without one of 25 other events
    # 28 right of 400, and without one of 4 with no event 28 right of 403.
    loo = [F(1, 2)] + [F(1, 2) + F(14, 400)] * 25 + [F(1, 2) + F(14, 403)] * 4
    mean = sum(loo) / 30
    se = math.sqrt(F(1, 3) * F(29, 30) * sum((v - mean) ** 2 for v in loo))
    assert out["upper"] == pytest.approx(14.5 / 429 + 1.881 * se, abs=1e-15) and 0.05 < out["upper"] < 0.10
    assert out["reading"] == "NO USEFUL GAIN"


def test_bounds_take_the_base_comparison_when_it_is_the_smaller():
    d = study(EVEN)
    for run in d["runs"]:
        run["rows"]["judge_small"] = [float(run["seed"] < 1303)] * 11
    out = ck.decide(d)
    swapped = ck.decide(study(EVEN, score=lambda i, event: float(i < 3)))
    assert out["C_FR"] == 1.0 and out["SE_1"] == 0.0 and out["C_base"] == pytest.approx(117.5 / 184, abs=1e-15)
    assert out["SE_2"] == pytest.approx(swapped["SE_1"], abs=1e-15)
    assert out["lower"] == pytest.approx(66.5 / 184 - 1.881 * swapped["SE_1"], abs=1e-15)
    assert out["upper"] == pytest.approx(66.5 / 184 + 1.881 * swapped["SE_1"], abs=1e-15)
    assert out["reading"] == "USEFUL GAIN"


def test_inconclusive_when_the_lead_check_fails():
    out = ck.decide(study(EVEN, score=late_flat))
    # Per task 45 + 100 right pairs, and 15 + 24 tied ones, of 184.
    assert out["C_FR"] == pytest.approx(329 / 368, abs=1e-15)
    assert out["lower"] > 0.10 and out["lead_theta"] == 0.0 and out["raw_ok"] is True
    assert out["reading"] == "INCONCLUSIVE" and out["failed"] == ["lead"]
    out = ck.decide(study(EVEN, score=late_flat, extra=against_time))
    assert out["failed"] == ["lead", "base channel"]


def test_inconclusive_when_a_task_has_no_later_pair():
    out = ck.decide(study({A: (10, 10), B: (16, 4), C: (16, 4)}))
    assert out["lead_theta"] is None and out["lead_ok"] is False and out["failed"] == ["lead"]


def test_inconclusive_interval_by_hand():
    out = ck.decide(study(EVEN, score=lambda i, event: float(i < 3)))
    # Per task: 3 tied pairs, 51 right, 130 tied, of 184. Leave out one of the first 3, one of 13 other events, or
    # one of 4 without an event, and it's 99.5/165, 106.5/165 or 108/168.
    loo = [F(199, 330)] * 3 + [F(213, 330)] * 13 + [F(108, 168)] * 4
    mean = sum(loo) / 20
    se = math.sqrt(F(3, 9) * F(19, 20) * sum((v - mean) ** 2 for v in loo))
    c = 117.5 / 184
    assert out["C_FR"] == pytest.approx(c, abs=1e-15)
    assert out["SE_1"] == pytest.approx(se, abs=1e-15) and out["SE_2"] == pytest.approx(se, abs=1e-15)
    assert out["lower"] == pytest.approx(c - 0.5 - 1.881 * se, abs=1e-15) and out["lower"] < 0.10
    assert out["upper"] == pytest.approx(c - 0.5 + 1.881 * se, abs=1e-15) and out["upper"] > 0.10
    assert out["reading"] == "INCONCLUSIVE" and out["lead_ok"] is False and out["failed"] == []


# ---- A5: the p value ----

def slow_c(groups, events):
    """C_FR with other events, one pair at a time."""
    n = sum(len(runs) for runs in groups.values())
    return sum(F(len(runs), n) * ck.concordance([r["FR"] for r in runs], events[t]) for t, runs in groups.items())


SMALL = {"a": group([11, 13, NONE, 13], [2, 2, 1, 5]), "b": group([12, NONE, 14], [1, 2, 0])}


def test_p_value_against_full_enumeration():
    actual = slow_c(SMALL, {t: [r["event"] for r in runs] for t, runs in SMALL.items()})
    orders = itertools.product(*(itertools.permutations([r["event"] for r in runs]) for runs in SMALL.values()))
    hits = [slow_c(SMALL, dict(zip(SMALL, order))) >= actual for order in orders]
    assert len(hits) == 24 * 6
    exact = sum(hits) / len(hits)
    draws = 100000
    assert 0.05 < exact < 0.95
    assert ck.p_value(SMALL, float(actual), draws) == pytest.approx(exact, abs=5 * math.sqrt(0.25 / draws))


def test_p_value_draw_by_draw():
    draws = 300
    actual = slow_c(SMALL, {t: [r["event"] for r in runs] for t, runs in SMALL.items()})
    rng = np.random.default_rng(20261221)
    perms = {t: rng.permuted(np.tile(np.arange(len(SMALL[t])), (draws, 1)), axis=1) for t in ("a", "b")}
    hits = 0
    for k in range(draws):
        events = {t: [runs[i]["event"] for i in perms[t][k]] for t, runs in SMALL.items()}
        hits += slow_c(SMALL, events) >= actual
    assert ck.p_value(SMALL, float(actual), draws) == (1 + hits) / (draws + 1)


# ---- the whole thing ----

def test_run_order_in_the_input_does_not_matter():
    rand = random.Random(5)
    d = study(EVEN, score=lambda i, event: round(rand.gauss(0, 1), 1))
    d["draws"] = 2000
    first = ck.decide(d)
    rand.shuffle(d["runs"])
    assert ck.decide(d) == first and 0.05 < first["p"] < 0.95


def test_command_line_reads_and_writes_json():
    d = study(EVEN)
    d["runs"][0]["rows"]["kl"][8] = None
    with tempfile.TemporaryDirectory() as folder:
        source, target = os.path.join(folder, "in.json"), os.path.join(folder, "out.json")
        with open(source, "w", encoding="utf-8") as f:
            json.dump(d, f)
        ck.main([source, target])
        with open(target, encoding="utf-8") as f:
            out = json.load(f)
    assert out == ck.decide(d)
    assert set(out) == {"n", "n_later", "n_undated", "n_missing", "C_FR", "C_base", "SE_1", "SE_2", "lower", "upper",
                        "p", "lead_theta", "lead_ok", "raw", "raw_ok", "reading", "failed", "why"}
