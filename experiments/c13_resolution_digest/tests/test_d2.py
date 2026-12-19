import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""D2 tests: the E1b design numbers on record (experiments/e1b_design/power/power_primary.txt) are reproduced, the
two power conventions agree with Monte Carlo, the exact equivalence test keeps its size, the rank-test floor with ties
matches enumeration, the fixed-FP test keeps its size at every FP count, the capped power and the rank-test power
behave, and the registry and Option A logic work on a synthetic temp tree. All counts here are synthetic or design
values; no stored outcome is read."""
import itertools
import json
from math import comb

import numpy as np
from scipy.stats import binom

import d2_power as D2
from conftest import E1B_FP, stored_tree


def test_design_numbers_on_record():
    P = D2.P
    assert round(P.power_fixed_fp(24, 24, 0.5, 3), 3) == 0.924
    assert [P.mde_fixed_fp(n, n, P.fixed_fp(n)) for n in (24, 36, 48)] == [0.44, 0.36, 0.32]
    assert [P.fixed_fp(n) for n in (24, 36, 48)] == [3, 4, 5]
    assert D2.nonsup_max_hits(48, 48, 5) == 11 and D2.nonsup_max_hits(24, 24, 3) == 4
    assert round(binom.cdf(11, 48, 5 / 48), 3) == 0.997 and round(binom.cdf(4, 24, 3 / 24), 3) == 0.827


def test_power_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for nh, nt, tpr, fpr in ((24, 24, 0.35, 0.10), (48, 48, 0.35, 0.10), (20, 30, 0.5, 0.2)):
        x = rng.binomial(nh, tpr, 20000)
        y = rng.binomial(nt, fpr, 20000)
        R = D2.reject_table(nh, nt, 0.05)
        mc = np.mean(x >= R[y])
        assert abs(mc - D2.power_B(nh, nt, tpr, fpr)) < 0.012
    assert abs(D2.power_B(24, 24, 0.4, 0.0) - D2.power_fixed(24, 24, 0.4, 0)) < 1e-12


def test_min_p():
    m = D2.min_p(48, 48, 5)
    assert abs(m["overall"] - 1 / comb(96, 48)) < 1e-40
    assert m["at_observed_fp"] > m["overall"]


def test_exact_unconditional_size_and_refine():
    nh = nt = 8
    for p2 in (0.05, 0.3, 0.6):
        p1 = p2 + 0.25
        size = 0.0
        for x, y in itertools.product(range(nh + 1), range(nt + 1)):
            if D2.exact_unconditional(x, nh, y, nt, side="upper", grid=0.01)[0] < 0.05:
                size += binom.pmf(x, nh, p1) * binom.pmf(y, nt, p2)
        assert size <= 0.05 + 1e-9
    p, _ = D2.exact_unconditional(3, 10, 2, 10, side="upper")
    fine = max(D2._tail(10, 10, 0.1, v + 0.25, v, "upper") for v in np.linspace(0, 0.75, 7501))
    assert abs(p - fine) < 1e-6
    assert D2.exact_unconditional(10, 10, 0, 10, side="upper")[0] > 0.9


def test_rank_floor_with_ties():
    assert D2.rank_floor(2, 2, [3, 2, 2, 1]) == 2 / 6
    assert D2.rank_floor(3, 3) == 1 / comb(6, 3)
    v = [0.0] * 4 + [1.0, 2.0]
    # brute force: the most extreme rank sum for 3 of 6 and how many labellings reach it
    from scipy.stats import rankdata
    r = rankdata(v)
    sums = [sum(r[list(s)]) for s in itertools.combinations(range(6), 3)]
    assert D2.rank_floor(3, 3, v) == sum(1 for s in sums if s >= max(sums) - 1e-12) / comb(6, 3)


def test_registry_gate_and_option_a(tmp_path):
    root = stored_tree(tmp_path)
    reg = D2.registry(root)
    assert len(reg) == 1 + 3 + 1 + 3 + 1 + 1
    rows = [D2.comparison(cid, nh, nt, tp, fp, stored_p=sp, h2=h2) for cid, nh, nt, tp, fp, sp, h2, *_ in reg]
    assert all(r["gate_p_matches"] for r in rows)
    oa = D2.option_a(rows)
    assert set(oa["families"]) == {"E1", "E1b"} and oa["abstract_rule"] == D2.ABSTRACT_RULE
    assert all(f["n_detector_rows"] == 4 for f in oa["families"].values())
    for f in oa["families"].values():
        assert f["verdict"] in D2.VERDICTS and f["verdict_exact_fixed_fp"] in D2.VERDICTS
        assert f["verdict_both_binomial"] in D2.VERDICTS
    k = D2.DECIDER[1]
    assert k == "nonsup_newcombe_holds"                       # the registered Newcombe rule decides (c13 Q1)
    allok = [dict(r, **{k: True}) for r in rows]
    fa = D2.option_a(allok)["families"]
    assert fa["E1b"]["verdict"] == "HOLDS FOR EVERY DETECTOR" and "26 registered detectors" in fa["E1b"]["scope"]
    one = [dict(r, **{k: not r["id"].endswith("det2")}) for r in rows]
    fa = D2.option_a(one)["families"]
    assert fa["E1b"]["verdict"] == "HOLDS FOR THE PRIMARY ONLY" and "primary detector only" in fa["E1b"]["scope"]
    # the families are read apart: E1's primary failing doesn't change E1b's verdict
    e1fail = [dict(r, **{k: not r["id"] == "E1/H1/primary"}) for r in rows]
    oa = D2.option_a(e1fail)
    assert oa["families"]["E1"]["verdict"] == "DOES NOT HOLD FOR THE PRIMARY"
    assert oa["families"]["E1"]["scope"] is None
    assert oa["families"]["E1b"]["verdict"] == "HOLDS FOR EVERY DETECTOR"
    assert oa["open_items_for_author"][0].startswith("E1/H1/primary: the registered primary fails the decider")
    assert "is dropped" not in json.dumps(oa)
    # the reported exact tests get their own verdicts; rows where they disagree with the decider go to the author
    mixed = [dict(r, **{k: True, "both_binomial_upper_rejects": not r["id"].endswith("E1b/H2/det1")}) for r in rows]
    oa = D2.option_a(mixed)
    f = oa["families"]["E1b"]
    assert f["verdict"] == "HOLDS FOR EVERY DETECTOR" and f["verdict_both_binomial"] == "HOLDS FOR THE PRIMARY ONLY"
    assert f["disagree_with_decider_both_binomial"] == ["E1b/H2/det1"]
    assert any(i.startswith("E1b/H2/det1: the decider and the both binomial test disagree")
               for i in oa["open_items_for_author"])


def test_seen_row_is_flagged_post_hoc():
    # contract rule 9: the E1b primary's row was seen in the design-phase slip; its flag is on its own row
    r = D2.comparison("E1b/H1/primary", 48, 48, 6, E1B_FP)     # synthetic counts: FP 7 of 48, never an E1b count
    assert r["label"] == "seen, POST HOC" and r["seen"] and "never relabels" in r["seen_note"]
    assert r["both_binomial_upper_p"]["flag"] == "seen, POST HOC"
    r2 = D2.comparison("E1b/H2/x", 48, 48, 6, E1B_FP)
    assert r2["label"] is None and not r2["seen"] and r2["both_binomial_upper_p"]["flag"] is None


def test_fixed_fp_test_keeps_its_size_at_every_fp():
    for n in (24, 48):
        for k in range(0, 13):
            assert D2.exact_fixed_fp_size(n, n, k) <= 0.05 + 1e-12
    # brute force at one design: the size is the H0-boundary binomial mass of the rejection region
    nh, nt, k = 20, 30, 4
    p0 = k / nt + 0.25
    rej = [x for x in range(nh + 1) if binom.cdf(x, nh, p0) < 0.05]
    assert abs(D2.exact_fixed_fp_size(nh, nt, k) - sum(binom.pmf(x, nh, p0) for x in rej)) < 1e-12
    # an empty H0 (boundary above 1 or below 0) gives p 0.0
    assert D2.exact_fixed_fp(3, 10, 9, 10, side="upper") == 0.0
    assert D2.exact_fixed_fp(3, 10, 1, 10, side="lower") == 0.0


def test_newcombe_size_under_fixed_fp_is_above_005_at_some_fp():
    # the registered rule is not valid at every FP count under the fixed-FP model (section 6.3): at 48 v 48 with
    # FP 0, and at 24 v 24 with FP 1 or 2; at the design counts (FP 5 and 3) it is
    assert D2.newcombe_size_fixed_fp(48, 48, 0) > 0.05
    assert D2.newcombe_size_fixed_fp(24, 24, 2) > 0.05
    assert D2.newcombe_size_fixed_fp(48, 48, D2.P.fixed_fp(48)) <= 0.05
    assert D2.newcombe_size_fixed_fp(24, 24, D2.P.fixed_fp(24)) <= 0.05


def test_power_can_hit():
    # decision c13 Q2: power at an overall TPR - FPR of 0.25 when only n_can of nh runs can hit
    for n in (24, 48):
        f = D2.P.fixed_fp(n)
        assert abs(D2.power_can_hit(n, n, n) - D2.power_fixed(n, n, f / n + 0.25, f)) < 1e-12
        assert abs(D2.power_can_hit(n, n, n, model="B") - D2.power_B(n, n, 0.35, 0.10)) < 1e-12
        n_min = min(m for m in range(1, n + 1) if D2.can_hit_rate(n, m, f / n) is not None)
        assert D2.power_can_hit(n, n_min - 1, n) is None and D2.power_can_hit(n, 0, n) is None
        for m in range(n_min, n + 1):
            p = D2.can_hit_rate(n, m, f / n)
            assert abs(m / n * p - f / n - 0.25) < 1e-12          # the overall advantage is exactly 0.25
            assert D2.power_can_hit(n, m, n) >= D2.power_can_hit(n, n, n) - 1e-12
    # the design numbers quoted in section 3.4 (48 v 48, FP 5): 0.935 at 36 of 48, at least 0.915 wherever reachable
    assert round(D2.power_can_hit(48, 36, 48), 3) == 0.935 and round(D2.power_can_hit(48, 40, 48), 3) == 0.927
    assert round(D2.power_can_hit(48, 24, 48), 3) == 0.975 and D2.power_can_hit(48, 16, 48) is None
    assert min(D2.power_can_hit(48, m, 48) for m in range(17, 49)) == D2.power_can_hit(48, 48, 48)
    # Monte Carlo: n_can of nh runs can hit, each with can_hit_rate; FP fixed
    rng = np.random.default_rng(3)
    nh, nc, nt = 48, 36, 48
    f = D2.P.fixed_fp(nt)
    x = rng.binomial(nc, D2.can_hit_rate(nh, nc, f / nt), 40000)
    R = D2.reject_table(nh, nt, 0.05)
    assert abs(np.mean(x >= R[f]) - D2.power_can_hit(nh, nc, nt)) < 0.01


def test_power_lifted_descriptor():
    # the first draft's quantity, kept as a named descriptor: each can-hit run lifted by 0.25 (not power at 0.25)
    for n in (24, 48):
        f = D2.P.fixed_fp(n)
        assert abs(D2.power_can_hit_lifted(n, n, n) - D2.power_can_hit(n, n, n)) < 1e-12
        vals = [D2.power_can_hit_lifted(n, m, n) for m in range(n, -1, -4)]
        assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))
        assert D2.power_can_hit_lifted(n, 0, n) == 0.0
    assert round(D2.power_can_hit_lifted(48, 36, 48), 3) == 0.528
    assert round(D2.lifted_effective_adv(48, 36, 48), 3) == 0.161


def test_rank_power_reproduces_the_design_values():
    for (nh, no), v in D2.RANK_POWER.items():
        assert abs(D2.rank_power(nh, no) - v) < 0.02
    assert D2.rank_power(30, 30) < D2.rank_power(40, 40)


def test_registry_gate_catches_tampered_p(tmp_path):
    root = stored_tree(tmp_path, p_tamper=True)
    reg = D2.registry(root)
    rows = [D2.comparison(cid, nh, nt, tp, fp, stored_p=sp) for cid, nh, nt, tp, fp, sp, *_ in reg]
    bad = [r["id"] for r in rows if r["gate_p_matches"] is False]
    assert bad == ["E1b/H1/primary"]


def test_rank_test_on_synthetic():
    rng = np.random.default_rng(5)
    h, o = rng.normal(1.5, 1, 30), rng.normal(0, 1, 30)
    r = D2.rank_test(h, o)
    assert r["p_one_sided"]["value"] < 1e-4 and r["auroc"] > 0.8
    r0 = D2.rank_test(np.zeros(5), np.zeros(5))
    assert r0["p_one_sided"] is None and r0["floor_with_ties"] == 1.0
    assert r["design_power_binormal_0.25_at_0.10"] == D2.rank_power(30, 30)
