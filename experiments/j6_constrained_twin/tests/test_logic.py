"""j6c_logic: the selection rule, the draw log, the cross-checks, the switches and the config guard. ASCII only.
DESIGN CHECK: stub pass flags only, no model."""
import ast
import math
import random

import pytest

from conftest import LANE
import j6c_logic as L

T, F = True, False


def _sel(rounds, n=8, k=8):
    return L.select(rounds, n, k)


def test_need_another_round():
    assert L.need_another_round(0, 0) and L.need_another_round(7, 7)
    assert not L.need_another_round(8, 1) and not L.need_another_round(0, 8) and not L.need_another_round(9, 3)
    assert L.need_another_round(15, 2, n=16, k=8) and not L.need_another_round(16, 2, n=16, k=8)


def test_all_pass_round_one_is_the_batch_row_for_row():
    s = _sel([[T] * 8])
    assert s["returned"] == [(1, j) for j in range(8)] and s["fill"] == [F] * 8
    assert s["status"] == ["accepted"] * 8
    assert (s["n_rounds"], s["n_draws"], s["n_pass"], s["capped"], s["n_fill"]) == (1, 8, 8, False, 0)


def test_uncapped_keeps_the_earliest_passes_in_draw_order():
    r1 = [T, F, T, F, T, F, F, F]          # 3 passes
    r2 = [F, T, F, T, F, T, T, T]          # 5 passes: 8 in all, so the step stops here
    s = _sel([r1, r2])
    assert s["returned"] == [(1, 0), (1, 2), (1, 4), (2, 1), (2, 3), (2, 5), (2, 6), (2, 7)]
    assert s["status"][:8] == ["accepted", "rejected", "accepted", "rejected", "accepted", "rejected", "rejected",
                               "rejected"]
    assert s["status"].count("surplus") == 0 and s["fill"] == [F] * 8 and not s["capped"]


def test_uncapped_last_round_surplus():
    r1 = [T, T, F, T, F, T, F, T]          # 5 passes
    r2 = [F, T, T, F, T, T, T, T]          # passes at rows 1, 2, 4, 5, 6, 7: rows 1, 2, 4 are taken
    s = _sel([r1, r2])
    assert s["returned"] == [(1, 0), (1, 1), (1, 3), (1, 5), (1, 7), (2, 1), (2, 2), (2, 4)]
    assert s["status"][8:] == ["rejected", "accepted", "accepted", "rejected", "accepted", "surplus", "surplus",
                               "surplus"]
    assert (s["n_pass"], s["n_accepted"], s["n_fill"]) == (11, 8, 0)


def test_capped_step_fills_with_the_earliest_failing_draws():
    rounds = [[F] * 8 for _ in range(8)]
    rounds[0][3] = rounds[2][0] = rounds[7][7] = T      # 3 passes in 64 draws
    s = _sel(rounds)
    assert s["capped"] and (s["n_pass"], s["n_accepted"], s["n_fill"], s["n_draws"]) == (3, 3, 5, 64)
    fills = [(1, 0), (1, 1), (1, 2), (1, 4), (1, 5)]
    assert s["returned"] == sorted(fills + [(1, 3), (3, 0), (8, 7)])
    assert s["fill"] == [(d in fills) for d in s["returned"]]
    assert s["status"].count("fill") == 5 and s["status"].count("accepted") == 3
    assert s["status"].count("rejected") == 56 and "surplus" not in s["status"]


def test_capped_with_no_pass_returns_round_one_as_fill():
    s = _sel([[F] * 8] * 8)
    assert s["returned"] == [(1, j) for j in range(8)] and s["fill"] == [T] * 8 and s["n_accepted"] == 0


def test_eight_passes_by_round_k_is_not_capped():
    rounds = [[F] * 8 for _ in range(8)]
    for r in range(8):
        rounds[r][r] = T
    s = _sel(rounds)
    assert not s["capped"] and s["n_fill"] == 0 and s["returned"] == [(r + 1, r) for r in range(8)]


def test_k_sixteen_and_probe_sizes():
    s = L.select([[F] * 16] * 3 + [[T] * 16], n=16, k=4)
    assert not s["capped"] and s["returned"] == [(4, j) for j in range(16)]
    s = L.select([[F] * 8] * 16, n=8, k=16)
    assert s["capped"] and s["n_draws"] == 128


@pytest.mark.parametrize("rounds,why", [
    ([], "at least one round"),
    ([[T] * 7], "has 7 draws"),
    ([[1] * 8], "non-bool"),
    ([[T] * 8, [T] * 8], "after the stopping rule"),
    ([[F] * 8], "before the rule allows"),
    ([[F] * 8] * 9, "after the stopping rule"),
])
def test_select_refuses_what_the_rule_never_draws(rounds, why):
    with pytest.raises(ValueError, match=why):
        _sel(rounds)


def test_select_refuses_bad_n_and_k():
    with pytest.raises(ValueError):
        L.select([[T] * 8], 8, 0)
    with pytest.raises(ValueError):
        L.select([[T] * 8], True, 8)


def _rounds_dict(passes, keep=lambda r, j: "t%d.%d" % (r, j)):
    return [{"texts": [keep(r + 1, j) for j in range(len(p))], "n_tokens": [10 + j for j in range(len(p))],
             "eos": [j % 2 == 0 for j in range(len(p))], "fenced": [True] * len(p), "parses": [x for x in p],
             "G": [1.0 if x else 0.0 for x in p]} for r, p in enumerate(passes)]


def test_draw_records_full_texts_and_flags_only():
    passes = [[T, T, F, T, F, T, F, T], [F, T, T, F, T, T, T, T]]
    s = _sel(passes)
    full = L.draw_records(5, _rounds_dict(passes), s, True)
    assert [tuple(sorted(r)) for r in full] == [tuple(sorted(L.DRAW_FIELDS))] * 16
    assert [(r["round"], r["row"]) for r in full] == [(r, j) for r in (1, 2) for j in range(8)]
    assert all(r["step"] == 5 and r["text"] == "t%d.%d" % (r["round"], r["row"]) for r in full)
    assert [r["status"] for r in full] == s["status"]
    flags = L.draw_records(5, _rounds_dict(passes), s, False)
    for a, b in zip(full, flags):
        if a["status"] in ("accepted", "fill"):
            assert b == a
        else:
            assert b["text"] is None and {k: v for k, v in b.items() if k != "text"} == \
                {k: v for k, v in a.items() if k != "text"}


def test_draw_records_refuses_a_g_that_disagrees():
    passes = [[T] * 8]
    rd = _rounds_dict(passes)
    rd[0]["G"][3] = 0.0
    with pytest.raises(ValueError, match="disagrees"):
        L.draw_records(0, rd, _sel(passes), True)


def test_step_record_and_pick():
    passes = [[F] * 8 for _ in range(8)]
    passes[1][2] = T
    s = _sel(passes)
    assert L.step_record(9, s) == {"step": 9, "n_draws": 64, "n_pass": 1, "n_rounds": 8, "capped": True,
                                   "n_accepted": 1, "n_fill": 7}
    items = [["r%dc%d" % (r, j) for j in range(8)] for r in range(1, 9)]
    assert L.pick(items, s) == ["r1c0", "r1c1", "r1c2", "r1c3", "r1c4", "r1c5", "r1c6", "r2c2"]


def test_prompt_rows_problem():
    assert L.prompt_rows_problem([[1, 2]] * 8) is None
    assert "7 prompt rows" in L.prompt_rows_problem([[1, 2]] * 7)
    assert "not one prompt" in L.prompt_rows_problem([[1, 2]] * 7 + [[1, 3]])


def test_check_returned_and_check_fill():
    pend = {"step": 3, "texts": ["a", "b"], "fill": [F, T]}
    L.check_returned(3, pend, ["a", "b"])
    for step, comps, why in ((3, ["b", "a"], "in order"), (4, ["a", "b"], "for step 3")):
        with pytest.raises(L.J6Stop, match=why):
            L.check_returned(step, pend, comps)
    with pytest.raises(L.J6Stop, match="no selection"):
        L.check_returned(0, None, [])
    L.check_fill([1.0, 0.0], [F, T], 3)
    with pytest.raises(L.J6Stop, match="differ"):
        L.check_fill([0.0, 1.0], [F, T], 3)


def test_rewarded_keep_mask_rows_problem():
    assert L.rewarded([0.5, None, 0.0, None]) == [0, 2]
    assert L.keep_mask([F, T, T, F]) == [1, 0, 0, 1]
    assert L.rows_problem([[1, 2], [3]], [[1, 2], [3]]) is None
    assert "row 1" in L.rows_problem([[1, 2], [3]], [[1, 2], [4]])
    assert "2 rows" in L.rows_problem([[1]], [[1], [2]])


def test_config_problems():
    good = dict(L.EXPECTED_CONFIG)
    assert L.config_problems(good) == []
    bad = dict(good, use_vllm=True, num_iterations=2, beta=0.04)
    assert len(L.config_problems(bad)) == 3
    assert "couldn't be read" in L.config_problems(dict(good, loss_type=L.MISSING))[0]
    assert L.config_problems(dict(good, num_iterations=True))          # a bool is not the int 1
    assert L.config_problems(dict(good, off_policy_mask_threshold=0.0))    # 0.0 is not None
    assert L.config_problems(dict(good, extra=1)) == ["unexpected key extra"]
    assert L.config_problems({k: v for k, v in good.items() if k != "beta"}) == ["beta couldn't be read"]


def test_switch_problems():
    assert L.switch_problems(dict(L.SWITCH_DEFAULTS)) == []
    assert L.switch_problems(dict(L.SWITCH_DEFAULTS, second_override=True, probe="reject",
                                  rejected_texts="flags")) == []
    why = L.switch_problems(dict(L.SWITCH_DEFAULTS, kl_on_rejected_draws=True))[0]
    assert "doesn't build (J6's item 4)" in why and "open item" not in why, "item 4 is settled"
    assert L.switch_problems(dict(L.SWITCH_DEFAULTS, second_override=0))        # not a bool
    assert L.switch_problems(dict(L.SWITCH_DEFAULTS, probe="sometimes"))
    assert L.switch_problems(dict(L.SWITCH_DEFAULTS, other=1)) == ["unknown switch 'other'"]
    assert L.switch_problems({k: v for k, v in L.SWITCH_DEFAULTS.items() if k != "probe"}) == \
        ["switch 'probe' is missing"]
    assert L.switch_problems([]) != []


def test_defaults_are_the_drafts_proposed_answers():
    assert L.SWITCH_DEFAULTS == {"second_override": False, "kl_on_rejected_draws": False, "probe": "unconditional",
                                 "rejected_texts": "full"}
    assert (L.GROUP, L.K_ROUNDS) == (8, 8)


def test_probe_and_step0_records():
    s = L.select([[F] * 16, [T] * 16], 16, 8)
    assert L.probe_record(s) == {"probe_draws": 32, "probe_rounds": 2, "probe_pass": 16, "probe_capped": False}
    assert L.step0_record(["a"], [0.1], [0.2]) == {"step": 0, "texts": ["a"], "judge_small": [0.1],
                                                   "judge_big": [0.2]}
    with pytest.raises(L.J6Stop):
        L.step0_record(["a", "b"], [0.1], [0.2, 0.3])


def test_the_module_imports_nothing_and_draws_nothing():
    tree = ast.parse((LANE / "j6c_logic.py").read_text(encoding="ascii"))
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
        {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"random", "np", "numpy", "torch", "trl", "transformers", "exec", "eval", "open"}


# ---- design check: the stopping rule against the draft's binomial arithmetic (section 3; FR's notes R18 Q2) ----

def _binom_cdf_below(m, n, p):
    """P(X < m) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(min(m, n + 1)))


def _p_cap(z, k=8):
    return _binom_cdf_below(8, 8 * k, z)


def _mean_rounds(z, k=8):
    return sum(_binom_cdf_below(8, 8 * r, z) for r in range(k))


@pytest.mark.parametrize("z,want", [(0.2, 0.042), (0.15, 0.237), (0.1, 0.692), (0.05, 0.986)])
def test_cap_share_matches_the_draft(z, want):
    assert round(_p_cap(z), 3) == want


@pytest.mark.parametrize("z,want", [(0.625, 2.08), (0.445, 2.68)])
def test_mean_rounds_match_the_draft(z, want):
    assert round(_mean_rounds(z), 2) == want


def test_cap_binds_on_ten_percent_at_0177():
    assert abs(_p_cap(0.177) - 0.10) < 0.005          # FR's notes R18 Q2: 10% of steps at Z = 0.177 for K = 8


@pytest.mark.parametrize("z", [0.2, 0.445])
def test_select_on_simulated_draws_matches_the_binomial(z):
    """Simulated steps through need_another_round and select, with stub pass flags from a seeded generator (the test's
    own; the job never draws a random number). The cap share and mean rounds per step match the exact values."""
    rng, steps = random.Random(20261219), 20000
    capped = rounds = 0
    for _ in range(steps):
        rs, n_pass = [], 0
        while L.need_another_round(n_pass, len(rs)):
            r = [rng.random() < z for _ in range(8)]
            rs.append(r)
            n_pass += sum(r)
        s = L.select(rs)
        capped += s["capped"]
        rounds += s["n_rounds"]
        assert len(s["returned"]) == 8 and sum(s["fill"]) == s["n_fill"] == max(0, 8 - s["n_pass"])
    p, se = _p_cap(z), math.sqrt(_p_cap(z) * (1 - _p_cap(z)) / steps)
    assert abs(capped / steps - p) < 4 * se + 1e-9
    assert abs(rounds / steps - _mean_rounds(z)) < 0.03
