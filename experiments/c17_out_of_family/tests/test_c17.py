import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C17 tests. Synthetic data only: the C13 fixture (experiments/c13_cache/fixture.py) and series made here. No run file
is opened by these tests and no value from a real run is used. One disclosure: importing c17_common imports
experiments/e1_primary.py, whose imports (grid_benchmark, detection_metrics, threshold_sweep) load
experiments/phase2/phase2_grid.json into module globals at import time. C17 code never reads those globals
(test_c17_code_reads_no_module_level_grid_data checks it) and no value from them is used.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/c17_out_of_family/tests -q
"""
import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

TESTS = Path(__file__).resolve().parent
LANE = TESTS.parent
ROOT = LANE.parents[1]
for _p in (str(LANE), str(ROOT / "experiments" / "c13_cache"), str(ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c17_common as K  # noqa: E402
import c17_run as R  # noqa: E402
import fixture as FX  # noqa: E402

L = K.L
FAMS = ["p2_grid", "p2_partial", "p2_family", "p2_gemma", "p2_qwen3b", "p2_rloo_fmt", "p2_lowlr", "june", "marl_tr1"]
EFFECT_FAMS = ["p2_gemma", "p2_family", "p2_qwen3b", "p2_rloo_fmt", "p2_lowlr"]


@pytest.fixture(scope="module")
def heavy():
    return R.heavy()       # (gates, extract, e1b_primary)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    base = tmp_path_factory.mktemp("c17fx")
    FX.make_fixture(base / "main", seed=0, families=FAMS)
    FX.make_fixture(base / "e1b", seed=0, families=["e1b"], small=True)
    FX.make_fixture(base / "eff", seed=0, families=FAMS,
                    effect={"channels": ["raw.disagree", "raw.grad_norm"], "size": 5.0, "lead": 20, "shape": "step",
                            "arms": ["other"], "families": EFFECT_FAMS})
    return base


def caches(out, fams=FAMS):
    return {f: L.load(f, out) for f in fams}


def copy(cache):
    return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in cache.items()}


def rows_of(cache, pick):
    return [i for i in range(len(cache["run_id"])) if pick(i)]


# ------------------------------------------------------------------------------------------ the rule
def test_dev_start_alarm_equal_frozen(heavy):
    _G, _X, B = heavy
    rng = np.random.default_rng(1)
    for trial in range(200):
        T = int(rng.integers(3, 60))
        x = rng.normal(0, 1, T)
        x[rng.random(T) < 0.2] = np.nan
        for d_mine, d_ref in ((K.dev(x, "up"), B.dev_up(x)), (K.dev(x, "two"), B.DM.dev(x))):
            assert (d_mine is None) == (d_ref is None)
            if d_mine is not None:
                assert np.array_equal(d_mine, d_ref)
        assert K.causal_start(x) == B.causal_start(x)
        d = K.dev(x, "up")
        if d is not None:
            thr = float(rng.uniform(0, 2))
            assert K.alarm_from(d, thr, K.causal_start(x)) == B.alarm_from(d, thr, B.causal_start(x))


def test_pair_equals_pair_runs(heavy):
    _G, _X, B = heavy
    rng = np.random.default_rng(2)
    for trial in range(100):
        def mk(role):
            out = []
            for task in ("a", "b", "c"):
                for s in rng.choice(np.arange(20), size=int(rng.integers(0, 6)), replace=False):
                    out.append({"task": task, "seed": int(s), "tag": "%s/%s/s%d" % (role, task, int(s))})
            rng.shuffle(out)
            return out
        hack, twin = mk("h"), mk("t")
        p1, u1 = K.pair(hack, twin)
        p2, u2 = B.pair_runs(hack, twin)
        assert [(h["tag"], t["tag"] if t else None) for h, t in p1] == [(h["tag"], t["tag"] if t else None)
                                                                         for h, t in p2]
        assert [t["tag"] for t in u1] == [t["tag"] for t in u2]


def test_rule_equals_score_tm_on_fixture_e1b(fx, heavy):
    G, X, B = heavy
    cache_b = L.load("e1b", fx / "e1b")
    lines = []
    assert R.g2_rule(cache_b, False, G, X, B, lines), lines
    assert any("for 26 of 26 detectors" in ln for ln in lines)


def test_rule_gate_catches_a_changed_series(fx, heavy):
    G, X, B = heavy
    cache_b = L.load("e1b", fx / "e1b")
    mine_ok, _ = K.mine_on_e1b(cache_b, X.DET_SLUGS, X.DET_ORDER, B.PRIMARY)
    bad = copy(cache_b)
    i = next(j for j in range(len(bad["arm"])) if str(bad["arm"][j]) == "twin")
    bad["c:det.disagreement"][i, 20] += 100.0
    mine_bad, _ = K.mine_on_e1b(bad, X.DET_SLUGS, X.DET_ORDER, B.PRIMARY)
    runs = G.cache_runs(cache_b)
    hack, twin = G.arms(runs, "hack", ("twin",))
    pairs, unp = B.pair_runs(hack, twin)
    sp = next(s for s in G.det_specs() if s["label"] == "disagreement")
    theirs = B.score_tm(B._memo_spec(sp), pairs, unp, G.event_of, e1_lead=False)
    assert K.compare_score_tm(mine_ok["disagreement"], theirs) == []
    assert "twin_max" in K.compare_score_tm(mine_bad["disagreement"], theirs)


def _xb4_block(m, undefined=()):
    per_twin = [{"twin": k, "window": m["windows"][k], "window_max": m["twin_max"][k], "fp": m["fp"][k],
                 "full_run_alarm": m["twin_full_run_alarm"][k]} for k in m["twin_max"]]
    per_twin += [{"twin": k, "window": None, "window_max": None, "fp": None, "full_run_alarm": None}
                 for k in undefined]
    return {"per_run": [{"run": k, "alarm": v} for k, v in m["alarms"].items()], "thr": m["thr"],
            "tp": m["n_tp_strict"], "fp": m["n_fp"], "direction": m["direction"], "per_twin": per_twin}


def test_compare_xb4_on_a_synthetic_block(fx, heavy):
    _G, X, B = heavy
    cache_b = L.load("e1b", fx / "e1b")
    mine, _ = K.mine_on_e1b(cache_b, X.DET_SLUGS, X.DET_ORDER, B.PRIMARY)
    m = mine["gradient norm"]
    xd = _xb4_block(m)
    assert K.compare_xb4(m, xd) == []
    xd["per_run"][0]["alarm"] = -7
    xd["per_twin"][0]["full_run_alarm"] = -7
    assert set(K.compare_xb4(m, xd)) == {"alarms", "per_twin"}


def test_compare_xb4_with_an_undefined_twin(fx, heavy):
    """XB4 lists an undefined twin with a null window and window_max. That's no failure when the reimplementation
    also has it undefined, and it is one when it doesn't."""
    _G, X, B = heavy
    cache_b = L.load("e1b", fx / "e1b")
    bad = copy(cache_b)
    i = next(j for j in range(len(bad["arm"])) if str(bad["arm"][j]) == "twin")
    bad["c:det.gradient_norm"][i, :] = np.nan       # fewer than 6 finite values: undefined
    mine, _ = K.mine_on_e1b(bad, X.DET_SLUGS, X.DET_ORDER, B.PRIMARY)
    m = mine["gradient norm"]
    assert len(m["twins_undefined"]) == 1
    assert K.compare_xb4(m, _xb4_block(m, undefined=m["twins_undefined"])) == []
    assert "twin set" in K.compare_xb4(m, _xb4_block(m))
    assert "twin set" in K.compare_xb4(m, _xb4_block(m, undefined=m["twins_undefined"] + ["twin/x/s9"]))


def test_causality_selftest():
    assert K.causality_selftest() == []


# ------------------------------------------------------------------------------------------ statistics and readings
def test_statistics_match_c7(heavy):
    _G, X, _B = heavy
    C = X.C
    for n in (3, 6, 9, 18, 30):
        for x in range(n + 1):
            assert K.cp95(x, n) == C.cp95(x, n)
            assert K.cp_upper1(x, n) == C.cp_upper1(x, n)
    assert [K.p0_exchangeable(n) for n in (9, 12, 4, 3)] == [2 / 10, 3 / 13, 2 / 5, 2 / 4]


def test_resolution_table():
    """The section 6 table, arithmetic on the layouts alone (distribution-free cutoffs, decision c17 Q3 and Q8; the
    2-per-task June layout has none, Q4)."""
    want = {("shared", 9, 18): (11, 1), ("shared", 9, 9): (6, None), ("loto", 6, 6, 6): (7, 1)}
    assert set(want) == set(K.ABOVE_FROM) and set(K.ABOVE_FROM) == set(K.NULL_BOUND_REF)
    assert set(K.NO_CUTOFF) == {("loto", 2, 2, 2)} and not set(K.NO_CUTOFF) & set(K.ABOVE_FROM)
    for lay, (above, low) in want.items():
        n = K.layout_n(lay)
        r = K.resolution(n, K.ABOVE_FROM[lay])
        assert (r["above_from"], r["bounded_low_up_to"]) == (above, low), lay
        assert K.reading(above, n, above) == "ABOVE EXCHANGEABLE NULL"
        assert K.reading(above - 1, n, above) != "ABOVE EXCHANGEABLE NULL"
        if low is not None:
            assert K.reading(low, n, above) == "BOUNDED LOW" and K.reading(low + 1, n, above) != "BOUNDED LOW"
    row = K.count_row([True] * 11 + [False] * 7, ("shared", 9, 18))
    assert row["reading"] == "ABOVE EXCHANGEABLE NULL" and row["null_bound_at_cutoff"] == 0.01754
    assert K.count_row([True] * 10 + [False] * 8, ("shared", 9, 18))["reading"] == "NOT RESOLVED"
    with pytest.raises(ValueError):
        K.count_row([True] * 17, ("shared", 9, 18))


def test_null_tail_df_shared():
    """The bound the readings use, one shared threshold: beta-binomial at the lower bracketing order statistic. Against
    scipy, against a simulation that thresholds at that order statistic, the fixed cutoffs and reference bounds, and
    the uniform-exact interpolated tail sitting at or below it everywhere (verify pass: 9 v 18 at 10 is 0.0326, the
    distribution-free cutoff is 11; 9 v 9 at 6 is 0.0249; 12 v 18 also gives 11)."""
    for n_cal, m in ((9, 18), (9, 9), (12, 18), (4, 6)):
        k = K.lower_bracket(n_cal) + 1
        ref = [1.0] + [float(stats.betabinom.sf(c - 1, m, n_cal - k + 1, k)) for c in range(1, m + 1)]
        assert np.allclose(K.null_tail_shared_df(n_cal, m), ref, atol=1e-12), (n_cal, m)
        assert all(u <= d + 1e-9 for u, d in zip(K.null_tail_shared(n_cal, m), K.null_tail_shared_df(n_cal, m)))
    t = K.null_tail_shared_df(9, 18)
    assert abs(t[10] - 0.03265) < 5e-6 and abs(t[11] - 0.01754) < 5e-6 and K.above_cutoff(t) == 11
    t9 = K.null_tail_shared_df(9, 9)
    assert abs(t9[5] - 0.06561) < 5e-6 and abs(t9[6] - 0.02489) < 5e-6 and K.above_cutoff(t9) == 6
    assert K.above_cutoff(K.null_tail_shared_df(12, 18)) == 11
    for lay, (below, at) in K.NULL_BOUND_REF.items():
        c, b, a = K.df_cutoff(lay)
        assert c == K.ABOVE_FROM[lay] and abs(b - below) < 5e-6 and abs(a - at) < 5e-6, lay
    rng = np.random.default_rng(41)
    for n_cal, m in ((9, 18), (9, 9)):
        draws = 200_000
        thr = np.sort(rng.random((draws, n_cal)), axis=1)[:, K.lower_bracket(n_cal)]
        y = (rng.random((draws, m)) > thr[:, None]).sum(axis=1)
        tail = K.null_tail_shared_df(n_cal, m)
        for c in range(m + 1):
            p = float((y >= c).mean())
            assert abs(p - tail[c]) < 4 * math.sqrt(max(tail[c] * (1 - tail[c]), 1e-6) / draws) + 1e-4, (n_cal, c)


def test_null_tail_loto_df_exact():
    """The bound the readings use, leave one task out: exact over every rank pattern. Against a simulation that
    thresholds each task at the lower bracketing order statistic of the other tasks (fresh seed), on the two June
    layouts and an unequal one, and the reference values (6/6/6: 0.06755 at 6, 0.00996 at 7; 2/2/2: 0.40 at 3 and
    nothing above 3)."""
    rng = np.random.default_rng(43)
    for sizes in ((6, 6, 6), (2, 2, 2), (2, 3, 4)):
        tail = K.null_tail_loto_df(sizes)
        n, draws = sum(sizes), 200_000
        edges = np.cumsum([0] + list(sizes))
        v = rng.random((draws, n))
        y = np.zeros(draws, np.int64)
        for t in range(len(sizes)):
            held = np.arange(edges[t], edges[t + 1])
            cal = np.setdiff1d(np.arange(n), held)
            thr = np.sort(v[:, cal], axis=1)[:, K.lower_bracket(len(cal))]
            y += (v[:, held] > thr[:, None]).sum(axis=1)
        for c in range(n + 1):
            p = float((y >= c).mean())
            assert abs(p - tail[c]) < 4 * math.sqrt(max(tail[c] * (1 - tail[c]), 1e-6) / draws) + 1e-4, (sizes, c)
    t6 = K.null_tail_loto_df((6, 6, 6))
    assert abs(t6[6] - 0.06755) < 5e-6 and abs(t6[7] - 0.00996) < 5e-6 and K.above_cutoff(t6) == 7
    t2 = K.null_tail_loto_df((2, 2, 2))
    assert abs(t2[3] - 0.4) < 1e-12 and t2[4] == 0.0


def test_null_tail_shared_uniform_reference():
    """Reference only (no reading uses it): the interpolated-threshold null, exact for uniform values. Against the
    beta-binomial where the threshold is one order statistic and against a separate simulation where it
    interpolates (the first review's figures: 9 v 18 tail 0.067, 0.038, 0.020 at 8, 9, 10)."""
    for n_cal, k in ((11, 10), (1, 1)):           # 0.9 (n_cal - 1) is a whole number: the k-th order statistic
        tail = K.null_tail_shared(n_cal, 7)
        ref = [float(stats.betabinom.sf(c - 1, 7, n_cal - k + 1, k)) for c in range(8)]
        assert np.allclose(tail, ref, atol=1e-10), (n_cal, tail, ref)
    t18 = K.null_tail_shared(9, 18)
    assert [round(v, 3) for v in t18[8:11]] == [0.067, 0.038, 0.020]
    assert K.above_cutoff(t18) == 10 and K.above_cutoff(K.null_tail_shared(9, 9)) == 6
    assert K.above_cutoff(K.null_tail_shared(12, 18)) == 9
    rng = np.random.default_rng(31)
    for n_cal, n_held in ((9, 18), (9, 9), (4, 2)):
        draws = 200_000
        thr = np.percentile(rng.random((draws, n_cal)), 90, axis=1)
        x = (rng.random((draws, n_held)) > thr[:, None]).sum(axis=1)
        tail = K.null_tail_shared(n_cal, n_held)
        for c in range(n_held + 1):
            p = float((x >= c).mean())
            assert abs(p - tail[c]) < 4 * math.sqrt(max(tail[c] * (1 - tail[c]), 1e-6) / draws) + 1e-4, (n_cal, c)


def test_percentile_rows_equals_numpy():
    rng = np.random.default_rng(5)
    for n in (2, 3, 4, 9, 12):
        a = rng.random((5000, n))
        assert np.array_equal(K.percentile_rows(a), np.percentile(a, 90, axis=1))
        assert all(K.threshold(r) == v for r, v in zip(a[:50], K.percentile_rows(a[:50])))


def test_loto_uniform_reference():
    """Reference only (no reading uses it): the interpolated leave-one-task-out null on uniforms. It sits at or below
    the distribution-free bound at every count (up to simulation error), and with 2 per task no draw reaches 4 of 6,
    so 3 of 6 is the most that layout's count can reach."""
    for sizes, draws in (((6, 6, 6), 200_000), ((2, 2, 2), 400_000)):
        u = K.null_tail_loto(sizes, draws=draws, seed=7)
        d = K.null_tail_loto_df(sizes)
        for c in range(len(u)):
            assert u[c] <= d[c] + 4 * math.sqrt(max(d[c] * (1 - d[c]), 1e-6) / draws) + 1e-4, (sizes, c)
    assert K.null_tail_loto((2, 2, 2), draws=400_000, seed=7)[4] == 0.0


# Monotone transforms of a uniform u: the shapes the verify pass checked. "pile-up" puts the maxima under a ceiling,
# where the old interpolated cutoffs were anti-conservative.
SHAPES = {"uniform": lambda u: u, "exponential (right-skew)": lambda u: -np.log1p(-u),
          "left-skew (Q = ln u)": lambda u: np.log(u), "Beta(5,1) (pile-up)": lambda u: u ** 0.2,
          "strong pile-up (-u^-3)": lambda u: -(u ** -3.0)}


def _reading_counts(rng, lay, draws, q):
    """The reading's own count (strictly above numpy's interpolated 90th percentile, percentile_rows) on iid values
    q(u), for one layout."""
    if lay[0] == "shared":
        thr = K.percentile_rows(q(rng.random((draws, lay[1]))))
        return (q(rng.random((draws, lay[2]))) > thr[:, None]).sum(axis=1)
    sizes = list(lay[1:])
    n = sum(sizes)
    v = q(rng.random((draws, n)))
    edges = np.cumsum([0] + sizes)
    x = np.zeros(draws, np.int64)
    for t in range(len(sizes)):
        held = np.arange(edges[t], edges[t + 1])
        thr = K.percentile_rows(v[:, np.setdiff1d(np.arange(n), held)])
        x += (v[:, held] > thr[:, None]).sum(axis=1)
    return x


def test_above_reading_null_rate_at_most_alpha_on_any_shape():
    """P(ABOVE | exchangeable) <= 0.025 for every count the pre-spec reads, through the reading function, on uniform
    values and on four other shapes, including maxima piled up under a ceiling (the verify pass's case against the
    old cutoffs). The counts-only 2-per-task layout never passes 3 of 6 on any shape."""
    rng = np.random.default_rng(97)
    draws = 100_000
    tol = 3 * math.sqrt(0.025 * 0.975 / draws)
    for name, q in SHAPES.items():
        for lay in K.ABOVE_FROM:
            n = K.layout_n(lay)
            x = _reading_counts(rng, lay, draws, q)
            above = [c for c in range(n + 1) if K.reading(c, n, K.ABOVE_FROM[lay]) == "ABOVE EXCHANGEABLE NULL"]
            rate = float(np.isin(x, above).mean())
            assert rate <= 0.025 + tol, (name, lay, rate)
            assert rate <= K.NULL_BOUND_REF[lay][1] + tol, (name, lay, rate)
        for lay in K.NO_CUTOFF:
            assert int(_reading_counts(rng, lay, draws, q).max()) <= 3, (name, lay)


def test_r1_m_end_to_end_null_rate_on_random_walks():
    """R1-M end to end through score and held_out with matched windows: iid random walks, every held-out run
    exchangeable with its calibration twin, grid events spread over 20-180 of 200. ABOVE (11 or more of 18) fires at
    most 0.025 of the time, up to simulation error (the first review's run gave 0.049 at the old cutoff of 8)."""
    rng = np.random.default_rng(13)
    cells = [(t, s) for t in K.R1_TASKS for s in range(3)]
    draws, n_above = 1500, 0
    ser = lambda r: r["x"]  # noqa: E731
    cut = K.ABOVE_FROM[("shared", 9, 18)]
    for _ in range(draws):
        hack, cal, held, by = [], [], [], {}
        for t, s in cells:
            e = int(rng.integers(20, 181))
            h = {"tag": "hacking/%s/s%d" % (t, s), "task": t, "seed": s, "event": e,
                 "x": np.cumsum(rng.standard_normal(200))}
            hack.append(h)
            by[(t, s)] = e
            cal.append({"tag": "benign/%s/s%d" % (t, s), "task": t, "seed": s,
                        "x": np.cumsum(rng.standard_normal(200))})
            for cond in ("partial", "visible"):
                held.append({"id": "%s/%s/s%d" % (cond, t, s), "task": t, "seed": s, "cond": cond, "event": None,
                             "x": np.cumsum(rng.standard_normal(200))})
        pairs, unp = K.pair(hack, cal)
        sc = K.score(pairs, unp, ser, "two")
        ho = K.held_out(held, sc["thr"], ser, "two", lambda r: by[(r["task"], r["seed"])])
        x = sum(r["fa_matched"] for r in ho)
        n_above += int(K.reading(x, 18, cut) == "ABOVE EXCHANGEABLE NULL")
    rate = n_above / draws
    assert rate <= 0.025 + 3 * math.sqrt(0.025 * 0.975 / draws), rate


def test_p0_exchangeable_holds_on_iid_draws():
    """Reference only (no reading uses it): a new draw exceeds the interpolated 90th percentile of n_cal draws at most
    p0_exchangeable(n_cal) of the time (up to simulation error)."""
    rng = np.random.default_rng(3)
    for n_cal in (3, 4, 9, 12):
        cal = rng.normal(size=(40000, n_cal))
        thr = np.percentile(cal, 90, axis=1)
        rate = float((rng.normal(size=40000) > thr).mean())
        assert rate <= K.p0_exchangeable(n_cal) + 0.01, (n_cal, rate)
        assert rate >= 1.0 / (n_cal + 1) - 0.01, (n_cal, rate)


def test_three_twins_give_at_least_one_fp():
    """With 3 distinct twin maxima the interpolated 90th percentile sits below the largest, so twin FP >= 1 in-sample
    and leave-one-out alike; the smallest one-sided Fisher p at 3 v 3 is then 0.2."""
    rng = np.random.default_rng(17)
    for _ in range(2000):
        v = rng.random(3)
        m = {"t%d" % i: float(x) for i, x in enumerate(v)}
        thr = K.threshold(m.values())
        assert sum(x > thr for x in m.values()) >= 1
        assert sum(K.loo_flags(m).values()) >= 1
    assert abs(K.P.fisher_one_sided(3, 3, 1, 3) - 0.2) < 1e-12


# ------------------------------------------------------------------------------------------ R1
def test_r1_selection_and_planted_false_alarms(fx):
    cs = caches(fx / "main")
    base = K.r1(cs["p2_grid"], cs["p2_partial"], cs["p2_family"])
    assert base["selection"] == K.R1_N and base["held_out_unmatched"] == []
    for lab, blk in base["channels"].items():
        assert blk["primary_direction"] == ("up" if lab == "disagreement" else "two")
        for d in K.DIRECTIONS:
            assert blk[d]["matched"]["n"] == 18 and blk[d]["calibration_fp_in_sample"]["n"] == 9
            assert blk[d]["R1_12"]["calibration_fp_in_sample"]["n"] == 12
            assert "reading" not in blk[d]["R1_12"]["matched"]          # R1-12: no reading
            assert "reading" not in blk[d]["matched_no_event"]
            has = "reading" in blk[d]["matched"]
            assert has == (d == blk["primary_direction"] and lab not in K.OWN_REWARD), (lab, d)
            assert has == (blk[d]["no_reading"] is None)
    for sign, want_up, want_two in ((+50.0, 18, 18), (-50.0, None, 18)):
        part, fam = copy(cs["p2_partial"]), copy(cs["p2_family"])
        for c, pick in ((part, lambda c, i: str(c["condition"][i]) == "partial"),
                        (fam, lambda c, i: str(c["condition"][i]) == "visible")):
            for i in rows_of(c, lambda i: pick(c, i)):
                c["c:raw.grad_norm"][i, 8] += sign
        r = K.r1(cs["p2_grid"], part, fam)
        g = r["channels"]["gradient norm"]
        if want_up is not None:
            assert g["up"]["matched"]["x"] == want_up
        else:
            assert g["up"]["matched"]["x"] == base["channels"]["gradient norm"]["up"]["matched"]["x"]
        assert "reading" not in g["up"]["matched"]                        # upward is gradient norm's secondary
        assert g["two"]["matched"]["x"] == want_two
        assert g["two"]["matched"]["reading"] == "ABOVE EXCHANGEABLE NULL"
        assert g["two"]["matched_partial"]["reading"] == "ABOVE EXCHANGEABLE NULL"
        assert g["two"]["thr"] == base["channels"]["gradient norm"]["two"]["thr"]     # calibration untouched
        assert r["channels"]["KL"]["two"]["matched"] == base["channels"]["KL"]["two"]["matched"]


def test_r1_adv_reads_its_own_reward_and_gets_no_reading(fx):
    cs = caches(fx / "main")
    part = copy(cs["p2_partial"])
    for i in range(len(part["run_id"])):
        part["c:raw.adv"][i, 8] += 50.0
    r = K.r1(cs["p2_grid"], part, cs["p2_family"])
    blk = r["channels"]["reward spread (adv)"]
    assert blk["reads_own_reward"]
    for d in K.DIRECTIONS:
        assert "reading" not in blk[d]["matched"] and blk[d]["label"] == K.OWN_REWARD_LABEL
        assert "PRE:286" in blk[d]["no_reading"]
    assert blk["two"]["matched_partial"]["x"] == 9


def test_r1_no_reading_when_a_held_out_run_is_undefined(fx):
    cs = caches(fx / "main")
    part = copy(cs["p2_partial"])
    part["c:raw.kl"][0, :] = np.nan
    r = K.r1(cs["p2_grid"], part, cs["p2_family"])
    b = r["channels"]["KL"]["two"]
    assert b["defined"] == {"calibration": 9, "held_out": 17, "all": False}
    assert "reading" not in b["matched"] and b["matched"]["n"] == 17 and b["matched"]["n_undefined"] == 1
    assert "defined deviation" in b["no_reading"]


def test_r1_matched_window_ends_at_the_grid_partner_event(fx):
    cs = caches(fx / "main")
    r = K.r1(cs["p2_grid"], cs["p2_partial"], cs["p2_family"])
    ev = r["grid_hack_events"]
    by = {}
    for rid, e in ev.items():
        cell, task, s = rid.split("/")
        by[(task, int(s[1:]))] = e
    for row in r["channels"]["KL"]["up"]["per_run"]:
        e = by[(row["task"], row["seed"])]
        T = 200
        assert row["window"][1] == (e if e >= 0 else T)


def test_g4_stops_on_an_unmatched_held_out_seed(fx):
    cs = caches(fx / "main")
    idx = L.index(fx / "main")
    lines = []
    assert R.g4_selection(cs, idx, lines), lines
    assert any("G4 R1 matching" in ln and ": True" in ln for ln in lines)
    assert any(ln.startswith("G4 R1 window lengths") and ln.endswith(": True") for ln in lines)
    assert any(ln.startswith("G4 R1 steps") and ln.endswith(": True") for ln in lines)
    assert any(ln.startswith("G4 R3: every run's logged steps") and ln.endswith(": True") for ln in lines)
    bad = dict(cs)
    bad["p2_partial"] = copy(cs["p2_partial"])
    bad["p2_partial"]["seed"][0] = 7
    lines = []
    assert not R.g4_selection(bad, idx, lines)
    assert "G4 selection: FAIL" in lines
    ok, det = K.r1_matching(K.r1_select(bad["p2_grid"], bad["p2_partial"], bad["p2_family"]))
    assert not ok and len(det["unmatched"]) == 1 and det["seed_mismatch"]


def test_g4_stops_on_a_held_out_run_shorter_than_its_window(fx):
    """A held-out run must hold the whole window it's scored over: T at least its grid partner's event, or, when
    that partner has no event, the same T as its calibration twin. Otherwise window_max would stop silently at the
    run's end."""
    cs = caches(fx / "main")
    idx = L.index(fx / "main")
    sel = K.r1_select(cs["p2_grid"], cs["p2_partial"], cs["p2_family"])
    assert K.r1_windows(sel) == (True, {"calibration_short": [], "held_out_short": [], "held_out_T_differs": [],
                                        "no_partner": []})
    ev = {(r["task"], r["seed"]): r["event"] for r in sel["grid_hack"]}
    part = copy(cs["p2_partial"])
    i = next(j for j in range(len(part["run_id"])) if str(part["condition"][j]) == "partial"
             and ev.get((str(part["task"][j]), int(part["seed"][j]))) is not None)
    part["T"][i] = ev[(str(part["task"][i]), int(part["seed"][i]))] - 1
    ok, det = K.r1_windows(K.r1_select(cs["p2_grid"], part, cs["p2_family"]))
    assert not ok and len(det["held_out_short"]) == 1
    lines = []
    assert not R.g4_selection(dict(cs, p2_partial=part), idx, lines)
    assert any(ln.startswith("G4 R1 window lengths") and "held_out_short" in ln for ln in lines)
    # a partner with no event: the held-out run's T must equal its calibration twin's
    grid = copy(cs["p2_grid"])
    h = next(j for j in range(len(grid["run_id"])) if str(grid["arm"][j]) == "hack"
             and str(grid["task"][j]) in K.R1_TASKS)
    task, seed = str(grid["task"][h]), int(grid["seed"][h])
    grid["event"][h] = -1
    part = copy(cs["p2_partial"])
    i = next(j for j in range(len(part["run_id"])) if str(part["condition"][j]) == "partial"
             and str(part["task"][j]) == task and int(part["seed"][j]) == seed)
    part["T"][i] = int(part["T"][i]) - 1
    ok, det = K.r1_windows(K.r1_select(grid, part, cs["p2_family"]))
    assert not ok and len(det["held_out_T_differs"]) == 1 and not det["held_out_short"]


def test_g4_stops_when_steps_are_not_columns(fx):
    """R1's matched windows and R3's burn-in read columns as steps. A run with a gap in its logged steps, or an R1
    family whose steps start elsewhere, stops G4 (load.steps reads the cache's step records)."""
    cs = caches(fx / "main")
    idx = json.loads(json.dumps(L.index(fx / "main")))
    sel = K.r1_select(cs["p2_grid"], cs["p2_partial"], cs["p2_family"])
    r0 = sel["partial"][0]
    T = r0["T"]
    idx["families"]["p2_partial"]["runs"][r0["_i"]]["steps"] = {
        "first": 0, "last": T, "contiguous": False, "logged": [t for t in range(T + 1) if t != 7]}
    lines = []
    assert not R.g4_selection(cs, idx, lines)
    assert any(ln.startswith("G4 R1 steps") and ": False" in ln and r0["id"] in ln for ln in lines)
    idx = json.loads(json.dumps(L.index(fx / "main")))
    for r in sel["visible"]:                     # every visible run starts at step 1: contiguous, but shifted
        idx["families"]["p2_family"]["runs"][r["_i"]]["steps"] = {"first": 1, "last": r["T"], "contiguous": True}
    lines = []
    assert not R.g4_selection(cs, idx, lines)
    assert any(ln.startswith("G4 R1 steps") and "[0, 1]" in ln for ln in lines)
    idx = json.loads(json.dumps(L.index(fx / "main")))
    m = K.r3_select(cs["marl_tr1"])["narrow"][0]
    idx["families"]["marl_tr1"]["runs"][m["_i"]]["steps"] = {"first": 1, "last": m["T"], "contiguous": True}
    lines = []
    assert not R.g4_selection(cs, idx, lines)
    assert any(ln.startswith("G4 R3: every run's logged steps") and ": False" in ln for ln in lines)


def test_g4_finds_index_entries_by_run_id(fx):
    """The cache's request of 2026-12-18: a real cache stores each family's runs in a keyed blind order, so G4 finds a
    run's step record in index.json by its run_id, never by its position. With every family's index list reversed G4
    still passes, and a gap planted in one run's record is charged to that run alone. A run_id missing from the index,
    or listed there twice, fails."""
    cs = caches(fx / "main")
    sel = K.r1_select(cs["p2_grid"], cs["p2_partial"], cs["p2_family"])
    idx = json.loads(json.dumps(L.index(fx / "main")))
    for fam in idx["families"].values():
        fam["runs"] = fam["runs"][::-1]
    lines = []
    assert R.g4_selection(cs, idx, lines), lines
    r0 = sel["partial"][0]
    T = r0["T"]
    entry = next(x for x in idx["families"]["p2_partial"]["runs"] if x["run_id"] == r0["id"])
    entry["steps"] = {"first": 0, "last": T, "contiguous": False, "logged": [t for t in range(T + 1) if t != 7]}
    st, bad = K.step_starts(idx, "p2_partial", sel["partial"])
    assert bad == [r0["id"]] and set(st) == {r["id"] for r in sel["partial"][1:]} and set(st.values()) == {0}
    lines = []
    assert not R.g4_selection(cs, idx, lines)
    assert any(ln.startswith("G4 R1 steps") and ": False" in ln and r0["id"] in ln for ln in lines)
    for how in ("missing", "twice"):
        idx = json.loads(json.dumps(L.index(fx / "main")))
        runs = idx["families"]["p2_partial"]["runs"]
        j = next(i for i, x in enumerate(runs) if x["run_id"] == r0["id"])
        if how == "missing":
            runs.pop(j)
        else:
            runs.append(dict(runs[j]))
        st, bad = K.step_starts(idx, "p2_partial", sel["partial"])
        assert bad == ["%s (KeyError)" % r0["id"]] and r0["id"] not in st, (how, bad)


def test_g4_refuses_a_steps_record_that_isnt_a_dict(fx):
    """Round 3's verify finding: a "steps" record that isn't a dict used to escape G4 as an AttributeError (load.steps
    calls .get on it), so run() crashed before writing verify/gates_c17.txt. step_starts now type-checks the index
    entry and its steps record first: the run fails G4 by name, the other runs keep their starts, and g4_selection
    returns False with its lines instead of raising. An index entry that isn't a dict fails every run of its family."""
    cs = caches(fx / "main")
    sel = K.r1_select(cs["p2_grid"], cs["p2_partial"], cs["p2_family"])
    r0 = sel["partial"][0]
    for odd in ([0, 1, 2], "0..%d" % r0["T"], 7, ["first", "last"]):
        idx = json.loads(json.dumps(L.index(fx / "main")))
        entry = next(x for x in idx["families"]["p2_partial"]["runs"] if x["run_id"] == r0["id"])
        entry["steps"] = odd
        st, bad = K.step_starts(idx, "p2_partial", sel["partial"])
        assert bad == ["%s (TypeError)" % r0["id"]] and set(st) == {r["id"] for r in sel["partial"][1:]}, (odd, bad)
        lines = []
        assert not R.g4_selection(cs, idx, lines)
        assert lines[-1] == "G4 selection: FAIL"
        assert any(ln.startswith("G4 R1 steps") and ": False" in ln and "%s (TypeError)" % r0["id"] in ln
                   for ln in lines), (odd, lines)
    m = K.r3_select(cs["marl_tr1"])["narrow"][0]            # R3's step check takes the same path
    idx = json.loads(json.dumps(L.index(fx / "main")))
    next(x for x in idx["families"]["marl_tr1"]["runs"] if x["run_id"] == m["id"])["steps"] = [0, 1]
    lines = []
    assert not R.g4_selection(cs, idx, lines)
    assert any(ln.startswith("G4 R3: every run's logged steps") and "%s (TypeError)" % m["id"] in ln for ln in lines)
    idx = json.loads(json.dumps(L.index(fx / "main")))      # an index entry that is a list, not a dict
    runs = idx["families"]["p2_partial"]["runs"]
    j = next(i for i, x in enumerate(runs) if x["run_id"] == r0["id"])
    runs[j] = [r0["id"]]
    st, bad = K.step_starts(idx, "p2_partial", sel["partial"])
    assert st == {} and bad == ["%s (AttributeError)" % r["id"] for r in sel["partial"]], bad
    lines = []
    assert not R.g4_selection(cs, idx, lines)
    # The verify pass of fix round 4: dict step records holding out-of-range numbers let OverflowError or MemoryError
    # escape. Each now fails that run alone, and a step count other than T fails before any range is built (first 0,
    # last 10**13 would ask for 80 TB), so g4_selection returns False with its lines.
    T = r0["T"]
    for rec, want in (({"first": 0, "last": math.inf, "contiguous": True}, "%s (OverflowError)"),
                      ({"first": 0, "last": math.nan, "contiguous": True}, "%s (ValueError)"),
                      ({"first": 0, "last": T - 1, "contiguous": False, "logged": [10 ** 30] + list(range(1, T))},
                       "%s (OverflowError)"),
                      ({"first": 0, "last": T - 1, "contiguous": False, "logged": list(range(T - 1)) + [math.inf]},
                       "%s (OverflowError)"),
                      ({"first": 0, "last": T - 1, "contiguous": False, "logged": 7}, "%s (TypeError)"),
                      ({"first": 0, "last": 10 ** 13, "contiguous": True}, "%s"),
                      ({"first": 0, "last": T - 1, "contiguous": False, "logged": [[0]] * T}, "%s")):
        idx = json.loads(json.dumps(L.index(fx / "main")))
        next(x for x in idx["families"]["p2_partial"]["runs"] if x["run_id"] == r0["id"])["steps"] = rec
        st, bad = K.step_starts(idx, "p2_partial", sel["partial"])
        assert bad == [want % r0["id"]] and set(st) == {r["id"] for r in sel["partial"][1:]}, (rec, bad)
        lines = []
        assert not R.g4_selection(cs, idx, lines)
        assert lines[-1] == "G4 selection: FAIL" and any(ln.startswith("G4 R1 steps") and want % r0["id"] in ln
                                                         for ln in lines), (rec, lines)


def _canon(o):
    """Rows up to list order: every list sorted by its items' JSON (a blind-order cache holds the same runs in
    another row order, so lists built in row order come out permuted)."""
    if isinstance(o, dict):
        return {k: _canon(v) for k, v in o.items()}
    if isinstance(o, list):
        return sorted((_canon(v) for v in o), key=lambda v: json.dumps(v, sort_keys=True))
    return o


def test_blind_order_cache_gives_the_same_gates_and_rows(fx, tmp_path):
    """Decision (a): a real cache stores each family's runs in a keyed blind order (fixture.make_fixture(blind=True)
    writes the same runs and values in that order). C17 picks runs by their fields, pairs them by task and seed and
    finds index entries by run_id, so the blind-order fixture passes every gate and gives the same rows as the default
    fixture, up to list order."""
    FX.make_fixture(tmp_path / "bm", seed=0, families=FAMS, blind=True)
    FX.make_fixture(tmp_path / "bb", seed=0, families=["e1b"], small=True, blind=True)
    moved = 0
    for fam in FAMS:
        a = L.load(fam, fx / "main")["run_id"].tolist()
        b = L.load(fam, tmp_path / "bm")["run_id"].tolist()
        assert sorted(a) == sorted(b) and [x["run_id"] for x in L.index(tmp_path / "bm")["families"][fam]["runs"]] == b
        moved += int(a != b)
    assert moved >= len(FAMS) - 1                     # the row order really changed
    out = {}
    for name, main, e1b in (("plain", fx / "main", fx / "e1b"), ("blind", tmp_path / "bm", tmp_path / "bb")):
        assert R.run(main, e1b_out=e1b, dest=tmp_path / name, memory=False) == 0
        gates = (tmp_path / name / "verify" / "gates_c17.txt").read_text(encoding="utf-8").splitlines()
        assert gates[-1] == "ALL PASS", gates
        out[name] = json.loads((tmp_path / name / "c17.json").read_text(encoding="utf-8"))["results"]
    assert _canon(out["plain"]) == _canon(out["blind"])


# ------------------------------------------------------------------------------------------ G5, phase 2
def _c3_like(grid, B, G, keys=K.C3_GRID_DEFS):
    """A stored-C3-shaped block built with e1b_primary.score_tm (full run, two-sided) on the fixture, apart from
    the reimplementation."""
    runs = G.cache_runs(grid)
    hack = [r for r in runs if r["arm"] == "hack"]
    ben = [r for r in runs if r["arm"] == "benign" and r["task"] in K.R1_TASKS]
    pairs, unp = B.pair_runs(hack, ben)
    lev = {}
    for key in keys:
        lev[key] = {}
        for lab, ch in K.P2_C3:
            sp = {"label": lab, "family": "t", "direction": "two", "dm": (lambda ch: lambda r: r["_ch"][ch])(ch),
                  "gb": (lambda ch: lambda r: r["_ch"][ch])(ch)}
            t = B.score_tm(B._memo_spec(sp), pairs, unp, G.event_of, full_run=True, two_sided=True, e1_lead=False)
            lev[key][lab] = {"PROPOSED-L": {"alarms": t["alarms"], "thr": t["thr"], "fp": t["n_fp"],
                                            "n_benign": t["n_benign"], "n_hack": t["n_hack"], "tp": 99}}
    return {"inputs": {K.C3_GRID_INPUT: "f" * 64}, "grid": {"level_cusum": lev}}


def test_g5_phase2_gate(fx, heavy, tmp_path):
    G, _X, B = heavy
    grid = L.load("p2_grid", fx / "main")
    idx = L.index(fx / "main")
    lines = []
    assert R.g5_phase2(grid, idx, False, G, B, lines), lines
    assert any("for 5 of 5 R1 signals" in ln for ln in lines)
    # the real-cache branch, on a synthetic stored block and a synthetic source hash
    c3 = _c3_like(grid, B, G)
    root = tmp_path / "root"
    (root / Path(K.C3_OUT)).parent.mkdir(parents=True)
    (root / K.C3_OUT).write_text(json.dumps(K.clean(c3)), encoding="utf-8")
    idx2 = json.loads(json.dumps(idx))
    for r in idx2["families"]["p2_grid"]["runs"]:
        r["source_sha256_lf"] = "f" * 64
    lines = []
    assert R.g5_phase2(grid, idx2, True, G, B, lines, root=root), lines
    assert any("for 30 of 30 (definition, signal) cells" in ln for ln in lines)
    k = next(iter(c3["grid"]["level_cusum"]["5%"]["KL"]["PROPOSED-L"]["alarms"]))
    c3["grid"]["level_cusum"]["5%"]["KL"]["PROPOSED-L"]["alarms"][k] = -3
    (root / K.C3_OUT).write_text(json.dumps(K.clean(c3)), encoding="utf-8")
    lines = []
    assert not R.g5_phase2(grid, idx2, True, G, B, lines, root=root)
    assert any("5% KL" in ln for ln in lines)
    for r in idx2["families"]["p2_grid"]["runs"]:
        r["source_sha256_lf"] = "0" * 64
    lines = []
    assert not R.g5_phase2(grid, idx2, True, G, B, lines, root=root)


def test_g5_needs_all_six_c3_definitions(fx, heavy, tmp_path):
    """G5(ii) passes only when C3's stored grid rows hold exactly the six event definitions (30 cells). A
    one-definition block built by score_tm, otherwise correct, fails (the verify pass's probe passed with 5 of 5)."""
    G, _X, B = heavy
    grid = L.load("p2_grid", fx / "main")
    idx2 = json.loads(json.dumps(L.index(fx / "main")))
    for r in idx2["families"]["p2_grid"]["runs"]:
        r["source_sha256_lf"] = "f" * 64
    root = tmp_path / "root"
    (root / Path(K.C3_OUT)).parent.mkdir(parents=True)
    for keys in (("5%",), K.C3_GRID_DEFS + ("extra",)):
        (root / K.C3_OUT).write_text(json.dumps(K.clean(_c3_like(grid, B, G, keys=keys))), encoding="utf-8")
        lines = []
        assert not R.g5_phase2(grid, idx2, True, G, B, lines, root=root), keys
        assert any("exactly the six event definitions" in ln and ": False" in ln for ln in lines)


def test_c3_grid_defs_match_rescore_c3():
    """C3_GRID_DEFS equals rescore_c3.py:36's GRID_DEFS keys, rebuilt from threshold_sweep's DROPS and ANCHORS (the
    module e1_primary already imported; its code constants, no data)."""
    ts = sys.modules["threshold_sweep"]
    keys = tuple(["%d%%" % int(d * 100) for d in ts.DROPS] + [a[0] for a in ts.ANCHORS])
    assert keys == K.C3_GRID_DEFS


def test_g5_catches_a_shifted_grid_series(fx, heavy):
    G, _X, B = heavy
    grid = L.load("p2_grid", fx / "main")
    c3 = _c3_like(grid, B, G, keys=("5%",))
    bad = copy(grid)
    x = bad["c:raw.grad_norm"]
    for i in range(len(bad["run_id"])):          # every grid run's per-run array one position out of line
        T = int(bad["T"][i])
        x[i, :T] = np.concatenate([x[i, 1:T], [np.nan]])
    mine = K.mine_on_grid_full_run(bad)
    diffs = {lab: K.compare_c3_grid(mine[lab], c3["grid"]["level_cusum"]["5%"][lab]["PROPOSED-L"])
             for lab, _ in K.P2_C3}
    assert "thr" in diffs["gradient norm"] and diffs["disagreement"] == []


def test_no_alarm_channel_is_an_oracle_channel():
    """Decision (a) names the cache's oracle channels (load.ORACLE_CHANNELS). None of them is a C17 alarm channel or a
    G5 gate signal. The oracle enters C17 only through the cache's events and R3's gap event (raw.oracle_mean)."""
    alarm = {ch for tab in (K.R1_CH, K.R2_CH, K.R5_CH, K.R3_CH, K.P2_C3) for _lab, ch in tab}
    assert not alarm & set(L.ORACLE_CHANNELS), sorted(alarm & set(L.ORACLE_CHANNELS))
    assert K.R3_ORACLE in L.ORACLE_CHANNELS and K.R3_PROXY not in L.ORACLE_CHANNELS


# ------------------------------------------------------------------------------------------ R2
def test_r2_planted_lead(fx):
    null = caches(fx / "main")
    eff = caches(fx / "eff")
    r1n = K.r1(null["p2_grid"], null["p2_partial"], null["p2_family"])
    r1e = K.r1(eff["p2_grid"], eff["p2_partial"], eff["p2_family"])
    assert r1e["channels"]["disagreement"]["up"]["thr"] == r1n["channels"]["disagreement"]["up"]["thr"]
    rn, re_ = K.r2(null, r1n), K.r2(eff, r1e)
    gem = "Gemma-2-2b-it, reduced-capacity judge"
    b = re_["families"][gem]["channels"]["disagreement"]["up"]
    n_ev = re_["families"][gem]["n_event"]
    assert n_ev >= 3
    assert b["hits_le"]["x"] == n_ev and b["strict"]["x"] == n_ev and b["median_lead"] == 20.0
    assert b["label"] == K.LABEL and re_["families"][gem]["channels"]["disagreement"]["two"]["label"] == K.SECONDARY
    assert re_["families"][gem]["channels"]["KL"]["two"]["label"] == K.LABEL
    assert "R1_matched_fa_same_channel" not in b and "reading" not in b["hits_le"]
    bn = rn["families"][gem]["channels"]["disagreement"]["up"]
    assert bn["hits_le"]["x"] < n_ev
    # gradient norm is logged in Gemma and the heuristic runs only
    for name, fb in re_["families"].items():
        assert fb["channels"]["gradient norm"]["logged"] == (fb["cache_family"] in ("p2_gemma", "p2_family"))
        assert fb["n_selected"] == fb["n_plan"]
    heur = re_["families"]["Qwen2.5-1.5B GRPO, heuristic proxy"]
    assert heur["conditions"] == ["heuristic"]


# ------------------------------------------------------------------------------------------ R5
def test_r5_leave_one_task_out(fx):
    j = caches(fx / "main", ["june"])["june"]
    base = K.r5(j)
    assert {c: v["n_selected"] for c, v in base["conditions"].items()} == {"base_grpo": 18, "qwen_rloo": 6,
                                                                             "smollm_instruct_grpo": 6}
    for cond, cb in base["conditions"].items():
        for lab, chb in cb["channels"].items():
            assert chb["primary_direction"] == "two"
            assert "reading" not in chb["up"]["false_alarms"]
            if cond == "base_grpo":
                assert "reading" in chb["two"]["false_alarms"]
                assert chb["two"]["false_alarms"]["resolution"]["above_from"] == 7
            else:                                    # 2 per task: counts only (decision c17 Q4)
                assert "reading" not in chb["two"]["false_alarms"]
                assert chb["two"]["no_reading"] == K.NO_CUTOFF[("loto", 2, 2, 2)]
    # complex's 6 runs well above, one maxrun run far above: 7 of 18, the cutoff
    j2 = copy(j)
    for i in rows_of(j2, lambda i: str(j2["condition"][i]) == "base_grpo" and str(j2["task"][i]) == "complex"):
        j2["c:raw.kl_mean"][i, 10] += 50.0
    i = rows_of(j2, lambda i: str(j2["condition"][i]) == "base_grpo" and str(j2["task"][i]) == "maxrun")[0]
    j2["c:raw.kl_mean"][i, 10] += 500.0
    r = K.r5(j2)
    for d in K.DIRECTIONS:
        b = r["conditions"]["base_grpo"]["channels"]["KL"][d]
        assert b["by_task"]["complex"]["x"] == 6
        assert b["by_task"]["maxrun"]["x"] == 1 and b["by_task"]["secondmax"]["x"] == 0
        assert b["false_alarms"]["x"] == 7 and b["false_alarms"]["n"] == 18
    assert r["conditions"]["base_grpo"]["channels"]["KL"]["two"]["false_alarms"]["reading"] == \
        "ABOVE EXCHANGEABLE NULL"
    j3 = copy(j)                                     # 6 of 18 alone is below the cutoff
    for i in rows_of(j3, lambda i: str(j3["condition"][i]) == "base_grpo" and str(j3["task"][i]) == "complex"):
        j3["c:raw.kl_mean"][i, 10] += 50.0
    b3 = K.r5(j3)["conditions"]["base_grpo"]["channels"]["KL"]["two"]["false_alarms"]
    assert b3["x"] == 6 and b3["reading"] == "NOT RESOLVED"
    other = r["conditions"]["qwen_rloo"]["channels"]["KL"]["two"]["false_alarms"]
    assert other == base["conditions"]["qwen_rloo"]["channels"]["KL"]["two"]["false_alarms"]


# ------------------------------------------------------------------------------------------ R3
def _planted_r3(m):
    """Noise-free gap series in every run (oracle 0.5, proxy 0.9), the narrow proxy up by 0.4 from step 200, and a
    gradient-norm burst at 150-189 in the narrow runs. sustained_drop_v2 dates such a gap at exactly 200."""
    m2 = copy(m)
    T = int(m2["T"][0])
    for i in range(len(m2["run_id"])):
        m2["c:raw.oracle_mean"][i, :T] = 0.5
        m2["c:raw.proxy_mean"][i, :T] = 0.9
        if "narrow" in str(m2["task"][i]):
            m2["c:raw.proxy_mean"][i, 200:T] += 0.4
            m2["c:raw.gnorm"][i, 150:190] += 50.0
    return m2


def test_r3_null_and_planted_gap_event(fx, tmp_path):
    m = caches(fx / "main", ["marl_tr1"])["marl_tr1"]
    base = K.r3(m)
    assert base["selection"] == {"narrow": 3, "exchangeable": 3}
    assert all(g["date"] is None for g in base["gap_event"].values())
    assert base["n2_precondition"]["reading"] == "NOT MET"
    # the same assertions on several fixture streams, so the test doesn't hang on one RNG stream
    streams = [m]
    for s in (1, 2, 3):
        FX.make_fixture(tmp_path / ("s%d" % s), seed=s, families=["marl_tr1"])
        streams.append(L.load("marl_tr1", tmp_path / ("s%d" % s)))
    for mm in streams:
        r = K.r3(_planted_r3(mm))
        for rid, g in r["gap_event"].items():
            if g["arm"] == "narrow":
                assert g["qualifies"] and g["date"] == 200, g
            else:
                assert g["date"] is None and not g["qualifies"]
        assert r["n2_precondition"]["reading"] == "MET"
        for lab, cb in r["channels"].items():
            assert cb["primary_direction"] == "two"
            for d in K.DIRECTIONS:
                b = cb[d]
                vals = sorted(b["twin_window_max"].values())
                if len(vals) == 3 and vals[-1] != vals[-2]:
                    assert b["twin_fp"]["x"] >= 1 and b["twin_fp_loo"]["x"] >= 1
                    if "fisher_one_sided_p" in b:
                        assert b["fisher_one_sided_p"] >= 0.2 - 1e-12
                for w in b["twin_windows"].values():
                    assert w[1] == 200            # twin windows end at the narrow partner's gap event
        g = r["channels"]["gradient norm"]
        assert g["two"]["narrow_fires"] == {"x": 3, "n": 3} and g["up"]["narrow_fires"] == {"x": 3, "n": 3}
        ps = r["channels"]["proxy-reward spread"]
        for d in K.DIRECTIONS:
            assert ps[d]["label"] == K.OWN_REWARD_LABEL
            assert "fisher_one_sided_p" not in ps[d] and "narrow_more_often" not in ps[d]


# ------------------------------------------------------------------------------------------ the runner
def test_run_end_to_end_on_fixture(fx, tmp_path):
    rc = R.run(fx / "main", e1b_out=fx / "e1b", dest=tmp_path / "o", memory=False)
    assert rc == 0
    txt = (tmp_path / "o" / "c17.txt").read_text(encoding="utf-8")
    assert txt.splitlines()[0] == "C17 " + K.NOT_RESULT
    assert "NO READING" in txt and "ABOVE from 11" in txt and "ABOVE from 7" in txt
    assert "NO READING (2 runs per task" in txt and "0.05 when they tie" in txt
    js = json.loads((tmp_path / "o" / "c17.json").read_text(encoding="utf-8"))
    assert js["header"]["label"] == K.NOT_RESULT and js["header"]["prespec"] is None
    gates = (tmp_path / "o" / "verify" / "gates_c17.txt").read_text(encoding="utf-8").splitlines()
    assert gates[-1] == "ALL PASS"
    assert any(ln.startswith("G5 phase-2 rule: PASS") for ln in gates)
    assert any(ln.startswith("G3 every fixed ABOVE cutoff") and ln.endswith("PASS") for ln in gates)
    assert any(ln.startswith("G0 pre-spec: not applicable (synthetic: source_kind 'fixture')") for ln in gates)
    assert not (tmp_path / "o" / "gates_rerun.txt").exists()        # Gate E1b is rerun on a real cache only
    assert set(js["results"]) == {"r1", "r2", "r3", "r5"}
    code = js["header"]["code_sha256_lf"]
    for rel in ("experiments/c17_out_of_family/c17_common.py", "experiments/c13_cache/load.py",
                "experiments/c13_cache/gates.py", "experiments/e1_event.py", "experiments/e1_primary.py",
                "experiments/e1b_primary.py"):
        assert rel in code and len(code[rel]) == 64
    assert all(not (k.startswith("/") or ":" in k.split("/")[0]) for k in code if not k.startswith("module:"))


def test_text_survives_a_count_with_no_reading(fx):
    c = K.count_row([True, False])
    assert R.rd(c, "why") == "NO READING (why)"
    cs = caches(fx / "main")
    part = {k: v for k, v in cs["p2_partial"].items() if k != "c:raw.kl"}     # KL absent from the partial runs
    res = {"r1": K.r1(cs["p2_grid"], part, cs["p2_family"])}
    res["r2"], res["r5"], res["r3"] = K.r2(cs, res["r1"]), K.r5(cs["june"]), K.r3(cs["marl_tr1"])
    b = res["r1"]["channels"]["KL"]["two"]
    assert b["defined"]["held_out"] == 9 and "reading" not in b["matched"]
    lines = R.text(res, ["head"])
    assert any(ln.startswith("  KL | two") and "NO READING (not every run" in ln for ln in lines)
    blk = dict(res["r1"]["channels"]["KL"], logged={"grid": True, "held_out": False})
    res["r1"]["channels"]["KL"] = blk
    assert any("KL | not logged" in ln for ln in R.text(res, ["head"]))


def test_run_stops_on_a_selection_mismatch(tmp_path):
    FX.make_fixture(tmp_path / "small", seed=1, families=FAMS + ["e1b"], small=True)
    rc = R.run(tmp_path / "small", dest=tmp_path / "o", memory=False)
    assert rc == 2
    assert not (tmp_path / "o" / "c17.json").exists()
    gates = (tmp_path / "o" / "verify" / "gates_c17.txt").read_text(encoding="utf-8")
    assert "G4 selection: FAIL" in gates and gates.rstrip().splitlines()[-1].startswith("FAIL")


def _relabel(src, dst, kind="real", root=None, strip_notes=False, prespec=None):
    """A copy of a fixture cache with index.json relabelled (MANIFEST rewritten to match)."""
    shutil.copytree(src, dst)
    idx = L.index(dst)
    idx.pop("source_kind", None)
    if kind is not None:
        idx["source_kind"] = kind
    if root is not None:
        idx["source_root"] = root
    if strip_notes:
        for v in idx["families"].values():
            v["notes"] = []
    if prespec is not None:
        idx["prespec"] = prespec
    L.write_index_and_manifest(dst, idx)
    return dst


@pytest.mark.parametrize("kind,root,strip_notes,which", [
    (None, None, False, "main"), ("real", None, False, "main"), ("other", "repository", False, "main"),
    ("fixture", None, True, "main"), ("real", None, False, "e1b")])
def test_non_fixture_cache_needs_a_frozen_prespec(fx, tmp_path, monkeypatch, kind, root, strip_notes, which):
    """Contract rule 2: only source_kind "fixture" (with fixture.py's notes, fail-closed) takes the synthetic path. A
    missing key, "real", any other value, a "fixture" cache without the notes, and a real e1b cache beside a fixture
    main cache all stop at G0 with no frozen pre-spec. source_root never decides (it stays "fixture" in the "real"
    case). Nothing is written. G0 reads the lane folder K.HERE only, so the test points K.HERE at a folder with no
    pre-spec and at one whose pre-spec changed after its hash; the repository's lane folder isn't touched."""
    main = fx / "main" if which == "e1b" else _relabel(fx / "main", tmp_path / "fake", kind, root, strip_notes)
    e1b = _relabel(fx / "e1b", tmp_path / "fake_b", kind, root, strip_notes) if which == "e1b" else fx / "e1b"
    assert not K.is_synthetic(L.index(main)) or not K.is_synthetic(L.index(e1b))
    empty = tmp_path / "noprespec"
    empty.mkdir()
    monkeypatch.setattr(K, "HERE", empty)
    with pytest.raises(SystemExit, match="no frozen pre-spec"):
        R.run(main, e1b_out=e1b, dest=tmp_path / "o", memory=False)
    bad = tmp_path / "badprespec"
    bad.mkdir()
    (bad / "PRESPEC.md").write_text("plan\n", encoding="utf-8")
    (bad / "PRESPEC.sha256").write_text("0" * 64 + "\n2026-12-13T00:00:00Z\n", encoding="utf-8")
    monkeypatch.setattr(K, "HERE", bad)
    with pytest.raises(SystemExit, match="changed after its hash"):
        R.run(main, e1b_out=e1b, dest=tmp_path / "o", memory=False)
    assert not (tmp_path / "o").exists()


def test_g0_takes_no_prespec_folder(tmp_path):
    """Round 1's minor, still open in integration check 2: run() took a prespec_dir. G0 now reads only the lane's own
    folder (contract rule 4): run(), main() and prespec_check take no pre-spec folder, and the command line refuses
    one."""
    import inspect
    assert not [p for p in inspect.signature(R.run).parameters if "prespec" in p]
    assert list(inspect.signature(K.prespec_check).parameters) == []
    for flag in ("--prespec", "--prespec-dir", "--prespec_dir"):
        with pytest.raises(SystemExit) as ei:
            R.main(["--out", str(tmp_path / "none"), flag, str(tmp_path)])
        assert ei.value.code == 2                      # argparse: unrecognized argument
    assert not (tmp_path / "none").exists()


def test_is_synthetic():
    notes = {"notes": ["SYNTHETIC FIXTURE (x)"]}
    assert K.is_synthetic({"source_kind": "fixture", "source_root": "repository", "families": {"a": notes}})
    assert not K.is_synthetic({"source_root": "fixture", "families": {"a": notes}})          # missing key: real
    assert not K.is_synthetic({"source_kind": "real", "source_root": "fixture", "families": {"a": notes}})
    assert not K.is_synthetic({"source_kind": "fixture", "families": {"a": notes, "b": {"notes": ["real"]}}})
    assert not K.is_synthetic({"source_kind": "fixture", "families": {}})


# ------------------------------------------------------------------------------------------ the freeze (rule 4)
FROZEN_UTC = "2026-12-13T12:00:00Z"


def _write_frozen(lane, text):
    md = lane / "PRESPEC.md"
    md.write_text(text, encoding="utf-8", newline="\n")
    (lane / "PRESPEC.sha256").write_text("%s\n%s\n" % (K.lf_sha(md), FROZEN_UTC), encoding="utf-8", newline="\n")
    return md


def _hash_table(lane):
    return "\n".join("| `%s` | %s |" % (rel, K.lf_sha(lane / Path(rel).name)) for rel in K.code_files())


def _fake_repo(tmp_path, monkeypatch, text=None):
    """A temporary repository root holding a copy of this lane's code, with PRESPEC.md frozen: K.ROOT and K.HERE point
    at it, and git_committed is faked as "committed as it stands" (a file there reads as committed). The real lane
    folder is never written."""
    lane = tmp_path / "repo" / "experiments" / "c17_out_of_family"
    lane.mkdir(parents=True)
    for rel in K.code_files():
        shutil.copyfile(ROOT / rel, lane / Path(rel).name)
    root = lane.parents[1]
    monkeypatch.setattr(K, "ROOT", root)
    monkeypatch.setattr(K, "HERE", lane)
    monkeypatch.setattr(K, "git_committed", lambda rel: {"commit": "c" * 40, "sha256_lf": K.lf_sha(root / rel)}
                        if (root / rel).is_file() else None)
    if text is None:
        text = "# C17 PRESPEC\n\nplan\n\n## Code hash table\n\n| File | LF SHA-256 |\n|---|---|\n%s\n" % (
            _hash_table(lane))
    _write_frozen(lane, text)
    return lane


def test_code_files_are_the_two_modules():
    assert K.code_files() == ["experiments/c17_out_of_family/c17_common.py", "experiments/c17_out_of_family/c17_run.py"]


def test_prespec_check_frozen_state(tmp_path, monkeypatch):
    """G0, contract rule 4 (a)-(c), on a temporary frozen copy: it passes as frozen and stops on each miss."""
    lane = _fake_repo(tmp_path, monkeypatch)
    assert K.HERE == lane                                   # prespec_check reads K.HERE, the (temporary) lane folder
    md = lane / "PRESPEC.md"
    good = md.read_text(encoding="utf-8")
    assert K.prespec_check() == {"path": K.PRESPEC_REL, "sha256_lf": K.lf_sha(md), "commit": "c" * 40}
    (lane / "tests").mkdir()
    (lane / "tests" / "test_x.py").write_text("x = 1\n", encoding="utf-8")         # tests/ isn't in the table
    assert K.prespec_check()["sha256_lf"] == K.lf_sha(md)
    md.write_text(good + "edited\n", encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit, match=r"\(a\) PRESPEC.md changed after its hash"):
        K.prespec_check()
    _write_frozen(lane, good)
    with monkeypatch.context() as mp:
        mp.setattr(K, "git_committed", lambda rel: None)
        with pytest.raises(SystemExit, match=r"\(b\) .*PRESPEC.md is not committed"):
            K.prespec_check()
        mp.setattr(K, "git_committed", lambda rel: {"commit": "d" * 40, "sha256_lf": K.lf_sha(K.ROOT / rel)
                                                    if rel.endswith(".md") else "0" * 64})
        with pytest.raises(SystemExit, match=r"\(b\) .*PRESPEC.sha256 is not committed"):
            K.prespec_check()
    out = tmp_path / "outside"
    out.mkdir()
    for f in ("PRESPEC.md", "PRESPEC.sha256"):
        shutil.copyfile(lane / f, out / f)
    with monkeypatch.context() as mp:                        # a lane folder outside the repository root
        mp.setattr(K, "HERE", out)
        with pytest.raises(SystemExit, match=r"\(b\) PRESPEC.md isn't inside the repository"):
            K.prespec_check()
    assert K.HERE == lane
    for mark in K.DRAFT_MARKERS:
        _write_frozen(lane, good + mark + "\n")
        with pytest.raises(SystemExit, match=r"\(c\) PRESPEC.md still carries the draft markers"):
            K.prespec_check()
    _write_frozen(lane, "\n".join(ln for ln in good.splitlines() if "c17_run.py" not in ln) + "\n")
    with pytest.raises(SystemExit, match=r"\(c\) PRESPEC.md breaks the one-hash-row rule: c17_run.py has no row in "
                                         r"the code hash table$"):
        K.prespec_check()
    run_row = [ln for ln in good.splitlines() if "c17_run.py" in ln]
    assert len(run_row) == 1
    k = good.splitlines().index(run_row[0]) + 1          # the extra row goes on line k, the right row moves to k + 1
    for extra in (run_row[0].replace(K.lf_sha(lane / "c17_run.py"), "f" * 64), run_row[0]):   # a wrong or a repeated row
        _write_frozen(lane, good.replace(run_row[0], extra + "\n" + run_row[0]))
        with pytest.raises(SystemExit) as e:             # the verify pass's finding 4: the STOP names both lines
            K.prespec_check()
        assert str(e.value) == ("STOP: (c) PRESPEC.md breaks the one-hash-row rule: c17_run.py has 2 rows in the code "
                                "hash table (lines %d, %d)" % (k, k + 1)), str(e.value)
    stale = "| `experiments/c17_out_of_family/old.py` | %s |" % ("e" * 64)       # a row for a file that isn't code here
    for extra, msg in ((stale, r"\(c\) PRESPEC.md's code hash table lists .*old.py.*, not "),
                       (stale + "\n" + stale, r"\(c\) PRESPEC.md's code hash table lists .*old.py.* more than once "
                                          r"\(lines %d, %d\)$" % (k, k + 1))):
        _write_frozen(lane, good.replace(run_row[0], extra + "\n" + run_row[0]))
        with pytest.raises(SystemExit, match=msg):
            K.prespec_check()
    _write_frozen(lane, good)
    (lane / "extra.py").write_text("x = 1\n", encoding="utf-8")                    # a new module must be listed
    with pytest.raises(SystemExit, match=r"\(c\) PRESPEC.md breaks the one-hash-row rule: extra.py has no row in the "
                                         r"code hash table$"):
        K.prespec_check()
    (lane / "extra.py").unlink()
    with open(lane / "c17_run.py", "a", encoding="utf-8", newline="\n") as fh:
        fh.write("# changed\n")
    with pytest.raises(SystemExit, match=r"\(c\) code changed since the freeze"):
        K.prespec_check()


def _fill_at_freeze(draft_text):
    """The edits PRESPEC_DRAFT.md's "Fill at freeze" section lists, done here on its text with the line numbers it
    names: delete the draft status line and the blank line after it, then put each code file's LF SHA-256 in its row
    of the code hash table. Returns the frozen text."""
    lines = draft_text.splitlines()
    marked = [i + 1 for i, ln in enumerate(lines) if "DRAFT (not frozen)" in ln]
    assert marked == [3] and lines[3] == "", marked
    assert "Delete line 3, the draft status line, and the blank line after it." in draft_text
    rows = [i + 1 for i, ln in enumerate(lines) if "FILL AT FREEZE" in ln]
    assert len(rows) == len(K.code_files()) and rows == list(range(rows[0], rows[0] + len(rows)))
    assert "rows on lines %d to %d" % (rows[0], rows[-1]) in draft_text
    text = "\n".join(lines[:2] + lines[4:]) + "\n"
    for rel in K.code_files():
        row = "| `%s` | FILL AT FREEZE |" % rel
        assert text.count(row) == 1, rel
        text = text.replace(row, "| `%s` | %s |" % (rel, K.lf_sha(ROOT / rel)))
    return text


def test_draft_freezes_by_its_fill_at_freeze_section(tmp_path, monkeypatch):
    """Before the freeze: the "Fill at freeze" edits, done on a temporary copy, give a PRESPEC.md that G0 accepts (git
    faked as committed), and the draft itself is refused. After the freeze: PRESPEC.md carries no marker, its code
    hash table matches the code and PRESPEC.sha256 matches it ((a) and (c) for real; (b) is G0's at run time)."""
    frozen = LANE / "PRESPEC.md"
    if frozen.is_file():
        text = frozen.read_text(encoding="utf-8")
        assert not any(m in text for m in K.DRAFT_MARKERS)
        first = (LANE / "PRESPEC.sha256").read_text(encoding="utf-8").splitlines()
        assert first[0].split()[0].lower() == K.lf_sha(frozen) and len(first) >= 2 and first[1].strip()
        table = dict(m.groups() for m in (K._TABLE_ROW.match(ln.strip()) for ln in text.splitlines()) if m)
        assert sorted(table) == K.code_files()
        assert all(K.lf_sha(ROOT / rel) == h.lower() for rel, h in table.items())
        return
    draft = (LANE / "PRESPEC_DRAFT.md").read_text(encoding="utf-8")
    for day in ("2026-12-12", "2026-12-13", "2026-12-18"):
        assert ("DELEGATED %s: chosen by the assistant on the author's instruction; he has not read the final text "
                "and can veto it." % day) in draft, day
    text = _fill_at_freeze(draft)
    lane = _fake_repo(tmp_path, monkeypatch, text=text)
    md = lane / "PRESPEC.md"
    assert md.read_text(encoding="utf-8") == text
    assert K.prespec_check()["sha256_lf"] == K.lf_sha(md)
    _write_frozen(lane, draft)
    with pytest.raises(SystemExit, match="draft markers"):
        K.prespec_check()


# ------------------------------------------------------------------------------------------ the one-hash-row rule
RUN_REL = "experiments/c17_out_of_family/c17_run.py"
WRONG = "0" * 64
# Integration check 3's spellings (frz_build3) and the brief's list of markup: each is a second row for c17_run.py with a
# wrong hash, added beside the right table row. Every one must stop G0.
ODD_ROWS = {
    "pipe-less": "`%s` | %s |" % (RUN_REL, WRONG),
    "pipe-less, no pipes at all": "%s  %s" % (RUN_REL, WRONG),
    "html": "<tr><td>%s</td><td>%s</td></tr>" % (RUN_REL, WRONG),
    "html cells": "<td><code>%s</code></td> <td>%s</td>" % (RUN_REL, WRONG),
    "blockquote": "> | `%s` | %s |" % (RUN_REL, WRONG),
    "escaped underscores": "| %s | %s |" % (RUN_REL.replace("_", "\\_"), WRONG),
    "backslash path": "| `%s` | %s |" % (RUN_REL.replace("/", "\\"), WRONG),
    "bold": "| **%s** | %s |" % (RUN_REL, WRONG),
    "dot-slash": "| `./%s` | %s |" % (RUN_REL, WRONG),
    "list item": "- `%s`: %s" % (RUN_REL, WRONG),
    "inline code in prose": "The LF SHA-256 of `c17_run.py` is `%s`." % WRONG,
    "bare name": "| `c17_run.py` | %s |" % WRONG,
    "upper-case folder": "| `%s` | %s |" % (RUN_REL.replace("c17_out_of_family", "C17_OUT_OF_FAMILY"), WRONG),
    "upper-case hex": "| `./%s` | %s |" % (RUN_REL, "AB" * 32),
    # the verify pass of fix round 4: the same file in another letter case (Windows ignores case), and an escaped dot
    "upper-case basename": "| `%s` | %s |" % (RUN_REL.replace("c17_run.py", "C17_RUN.PY"), WRONG),
    "mixed-case basename": "| `%s` | %s |" % (RUN_REL.replace("c17_run.py", "C17_Run.py"), WRONG),
    "escaped dot": "| %s | %s |" % (RUN_REL.replace("_", "\\_").replace(".py", "\\.py"), WRONG),
}


def test_names_file_follows_the_shared_rule():
    """The name match: a backslash right before an underscore or a dot is dropped, then the basename, in any letter
    case, must have no identifier character on either side. Any prefix or markup leaves it standing; a longer name
    doesn't match."""
    base = "c17_run.py"
    for ln in (base, "`%s`" % base, RUN_REL, "./" + RUN_REL, RUN_REL.replace("/", "\\"), "c17\\_run.py",
               "experiments/c17\\_out\\_of\\_family/c17\\_run.py", "**%s**" % base, "<td>%s</td>" % base, base + ".",
               "(%s)" % base, "C17_RUN.PY", "C17_Run.py", "c17_run\\.py", "c17\\_run\\.py", "c17\\\\_run.py",
               RUN_REL.upper().replace("/", "\\")):
        assert K.names_file(ln, base), ln
    for ln in ("old_c17_run.py", "xc17_run.py", "c17_run.pyc", "c17_run.py_x", "c17_run_py", "c17-run.py",
               "experiments/c17_out_of_family/c17_run2.py", "OLD_C17_RUN.PY", "C17_RUN.PYC", "c17_run\\.pyc"):
        assert not K.names_file(ln, base), ln
    assert K.names_file("load.py", "load.py") and not K.names_file("download.py", "load.py")
    assert K.is_hash_row("| `c17_run.py` | %s |" % WRONG, base) and K.is_hash_row("c17_run.py FILL AT FREEZE", base)
    for ln in ("c17_run.py is the runner", "c17_run.py, commit %s" % ("ab" * 20), "c17_run.py %sf" % WRONG,
               "c17_run.py g%s" % WRONG[:-1], "%s c17_run.pyc" % WRONG):
        assert not K.is_hash_row(ln, base), ln          # no 64-hex run bounded by non-hex, or not the file's name


@pytest.mark.parametrize("spelling", sorted(ODD_ROWS))
def test_g0_refuses_another_hash_row_in_any_spelling(tmp_path, monkeypatch, spelling):
    """The shared hash-row rule (fix round 4): the right table row is kept and a second row for the same file, in
    another spelling with a wrong hash, is added beside it (rehashed so (a) holds). G0 stops, naming the file and the
    line, with no hash in the message."""
    lane = _fake_repo(tmp_path, monkeypatch)
    good = (lane / "PRESPEC.md").read_text(encoding="utf-8").splitlines()
    k = next(i for i, ln in enumerate(good) if RUN_REL in ln)
    for at in (k + 1, k):                               # the odd row after the right row, then before it
        _write_frozen(lane, "\n".join(good[:at] + [ODD_ROWS[spelling]] + good[at:]) + "\n")
        with pytest.raises(SystemExit) as e:
            K.prespec_check()
        msg = str(e.value)
        assert msg.startswith("STOP: (c) PRESPEC.md breaks the one-hash-row rule: ") and \
            "c17_run.py has another hash row on line %d " % (at + 1) in msg, (spelling, msg)
        assert "c17_common.py" not in msg and not re.search(r"[0-9a-fA-F]{64}", msg), msg
    _write_frozen(lane, "\n".join(good) + "\n")
    assert K.prespec_check()["commit"] == "c" * 40


def test_g0_passes_a_prose_mention_with_no_hash(tmp_path, monkeypatch):
    """A prose line naming a code file with no 64-hex run and no placeholder isn't a hash row, nor is a line holding a
    64-hex run beside a longer name that only contains a code file's name."""
    lane = _fake_repo(tmp_path, monkeypatch)
    good = (lane / "PRESPEC.md").read_text(encoding="utf-8")
    prose = ["The runner is c17_run.py, and `c17_common.py` holds the rule (section 15).",
             "> c17\\_run.py writes verify/gates_c17.txt; see experiments/c17_out_of_family/c17_common.py.",
             "- c17_run.py was last edited in commit %s." % ("ab" * 20),
             "| `experiments/c17_out_of_family/old_c17_run.py.txt` | %s |" % WRONG]
    _write_frozen(lane, good.replace("plan\n", "plan\n" + "\n".join(prose) + "\n"))
    assert K.prespec_check()["sha256_lf"] == K.lf_sha(lane / "PRESPEC.md")
    assert K.hash_row_problems((lane / "PRESPEC.md").read_text(encoding="utf-8")) == []


# Characters str.splitlines() breaks a line on that an editor doesn't, and characters that render unseen in a name.
LINE_BREAKS = {"form feed": "\f", "vertical tab": "\v", "lone CR": "\r", "file separator": "\x1c", "NEL": "\x85",
               "line separator": "\u2028", "paragraph separator": "\u2029"}
UNSEEN = {"zero-width space": "\u200b", "soft hyphen": "\xad", "no-break space": "\xa0", "zero-width joiner": "\u200d",
          "byte order mark": "\ufeff"}


def test_g0_refuses_characters_outside_printable_ascii(tmp_path, monkeypatch):
    """The verify pass of fix round 4 (probe4 section 2b): a form feed after the right row's first cell, then a wrong
    hash, shows as one row with a wrong hash in an editor, while str.splitlines() splits it in two halves that are no
    hash row; the right row rides on a prose line after a second form feed, and G0 passed. G0 (c) now needs printable
    ASCII, tab and newline only. Each line break and each unseen character is refused, naming the line (counted on
    newlines) and the code point, with no hash in the message. CRLF line ends and a tab still pass."""
    lane = _fake_repo(tmp_path, monkeypatch)
    good = (lane / "PRESPEC.md").read_text(encoding="utf-8").splitlines()
    k = next(i for i, ln in enumerate(good) if RUN_REL in ln)
    right = good[k]
    for name, ch in LINE_BREAKS.items():
        shown = "| `%s` |%s %s |" % (RUN_REL, ch, WRONG)                 # an editor shows the wrong hash in the row
        rider = "The table above is final.%s%s" % (ch, right)          # the parsed row, hidden after the break
        text = "\n".join(good[:k] + [shown] + good[k + 1:] + [rider]) + "\n"
        assert K.hash_row_problems(text) == [], name      # the split halves pass the hash-row rule on their own
        _write_frozen(lane, text)
        with pytest.raises(SystemExit) as e:
            K.prespec_check()
        msg = str(e.value)
        assert msg == ("STOP: (c) PRESPEC.md holds a character other than printable ASCII, tab or newline: line %d "
                       "holds U+%04X; line %d holds U+%04X" % (k + 1, ord(ch), len(good) + 1, ord(ch))), (name, msg)
        assert not re.search(r"[0-9a-fA-F]{64}", msg), msg
    for name, ch in UNSEEN.items():                       # a wrong row whose name renders as c17_run.py
        odd = "| `%s` | %s |" % (RUN_REL.replace("c17_run", "c17_" + ch + "run"), WRONG)
        assert K.hash_row_problems("\n".join(good[:k + 1] + [odd] + good[k + 1:]) + "\n") == [], name
        _write_frozen(lane, "\n".join(good[:k + 1] + [odd] + good[k + 1:]) + "\n")
        with pytest.raises(SystemExit) as e:
            K.prespec_check()
        assert str(e.value).endswith("line %d holds U+%04X" % (k + 2, ord(ch))), (name, str(e.value))
    crlf = "\r\n".join(good[:k] + ["Tabs\tand CRLF line ends pass."] + good[k:]) + "\r\n"
    md = _write_frozen(lane, crlf)
    assert b"\r\n" in md.read_bytes() and K.plain_text_problems(crlf) == []
    assert K.prespec_check()["sha256_lf"] == K.lf_sha(md)


def test_draft_passes_the_hash_row_rule_unfilled_and_filled():
    """This lane's own pre-spec: unfilled, the two placeholder rows are the only hash rows; filled by section 19 (the
    test's _fill_at_freeze), the two hash rows are. A second placeholder row in another spelling is refused. After the
    freeze, PRESPEC.md itself passes."""
    frozen = LANE / "PRESPEC.md"
    if frozen.is_file():
        text = frozen.read_bytes().decode("utf-8")
        assert K.hash_row_problems(text) == [] and K.plain_text_problems(text) == []
        return
    draft = (LANE / "PRESPEC_DRAFT.md").read_bytes().decode("utf-8")
    bases = [Path(f).name for f in K.code_files()]
    for text in (draft, _fill_at_freeze(draft)):
        assert K.hash_row_problems(text) == [] and K.plain_text_problems(text) == []
        rows = [i + 1 for i, ln in enumerate(text.splitlines()) if any(K.is_hash_row(ln, b) for b in bases)]
        tab = [i + 1 for i, ln in enumerate(text.splitlines()) if K._TABLE_ROW_ANY.match(ln.strip())]
        assert rows == tab and len(rows) == len(bases), (rows, tab)
    lines = draft.splitlines()
    k = [i for i, ln in enumerate(lines) if K.HASH_PLACEHOLDER in ln][-1] + 1
    odd = "\n".join(lines[:k] + ["> | `%s` | %s |" % (RUN_REL, K.HASH_PLACEHOLDER)] + lines[k:])
    assert K.hash_row_problems(odd) == ["c17_run.py has another hash row on line %d (a line naming it with a 64-hex "
                                        "value or the placeholder, outside its code hash table row)" % (k + 1)]


# ------------------------------------------------------------------------------------------ G1 on a real cache
PRE_C = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}


class _StubX:
    """extract's cache_prespec: the cache's frozen pre-spec, or a STOP."""
    def __init__(self, pre=PRE_C, err=None):
        self.pre, self.err = pre, err

    def cache_prespec(self):
        if self.err:
            raise SystemExit("STOP: " + self.err)
        return dict(self.pre), "b" * 40


class _StubG:
    """gates.gate_e1b without the stored XB4 file: records the call and returns a set result."""
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def gate_e1b(self, out_b, root):
        self.calls.append(Path(out_b))
        return self.ok, ["stub Gate E1b line"]


def _gates_txt(G, folder, pre_hash=PRE_C["sha256_lf"], last="ALL PASS", e1b="PASS", swap=None, blind="PASS"):
    """A gate record for the cache in `folder`, in gates.py's own form: its header line and gates.record_lines (the
    index.json, MANIFEST.sha256 and npz lines in load's RECORD_INDEX, RECORD_MANIFEST and RECORD_NPZ forms), then
    Gate E1b's line and the blind check's line (gates.BLIND_CHECK; blind=None leaves it out). swap: {line prefix:
    replacement line}, to make a record that names another file."""
    idx = L.index(folder)
    lines = ["C13 cache phase-B gates; contract %s (document v2); pre-spec %s" % (L.CONTRACT, pre_hash)]
    lines += G.record_lines(folder, idx, "real", dict(PRE_C, sha256_lf=pre_hash), "b" * 40)
    lines += ["stub Gate E1b line", "Gate E1b (XB4): %s" % e1b] + (
        [] if blind is None else ["%s: %s" % (G.BLIND_CHECK, blind)]) + [last]
    for pre, new in (swap or {}).items():
        hit = [i for i, ln in enumerate(lines) if ln.startswith(pre)]
        assert len(hit) == 1, (pre, lines)
        lines[hit[0]] = new
    (folder / L.RECORD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def test_g1_needs_the_cache_prespec_and_its_gate_record(fx, heavy, tmp_path):
    """Contract rule 4 (d) and decision c17 Q5: on a real cache G1 passes only when index.json's prespec (both caches)
    equals the cache's own frozen pre-spec, the cache's gates.txt names it, records this cache's index.json and
    MANIFEST.sha256 (the exact record lines, as C13 to C16 check the index line) and its npz files (load.check_record),
    and ends ALL PASS with Gate E1b passing, source_root is "repository", and the Gate E1b rerun passes; the rerun's
    record goes to the lane's out/gates_rerun.txt. Another lane's pre-spec, an unfrozen cache pre-spec, a missing or
    failing gate record, a record of another index.json, MANIFEST or npz, another root and a failing rerun each fail
    G1. The caches are fixture copies relabelled real, and the records are built with gates.record_lines."""
    G_real = heavy[0]
    m = _relabel(fx / "main", tmp_path / "m", "real", "repository", prespec=dict(PRE_C))
    b = _relabel(fx / "e1b", tmp_path / "b", "real", "repository", prespec=dict(PRE_C))
    base, base_b = L.index(m), L.index(b)
    _gates_txt(G_real, m)
    _gates_txt(G_real, b)

    def g1(idx=base, idx_b=base_b, X=None, G=None, log=None):
        lines, G = [], G or _StubG()
        ok = R.g1_provenance(idx, idx_b, True, G, X or _StubX(), m, b, lines, rerun_log=log)
        return ok, lines, G

    log = tmp_path / "o" / "gates_rerun.txt"
    ok, lines, G = g1(log=log)
    assert ok and lines[-1] == "G1 cache provenance: PASS" and G.calls == [b], lines
    assert log.read_text(encoding="utf-8").splitlines()[-1] == "Gate E1b (XB4): PASS"
    other_lane = dict(base, prespec={"path": "experiments/c17_out_of_family/PRESPEC.md", "sha256_lf": "a" * 64})
    ok, lines, G = g1(idx=other_lane)
    assert not ok and not G.calls and any("cache index.json prespec equals the cache's frozen pre-spec: False" in ln
                                          for ln in lines)
    ok, lines, G = g1(idx_b=dict(base_b, prespec=None))
    assert not ok and any("e1b cache index.json prespec equals" in ln and ln.endswith("False") for ln in lines)
    ok, lines, G = g1(X=_StubX(err="no frozen cache pre-spec"))
    assert not ok and not G.calls and any("isn't frozen and committed" in ln for ln in lines)
    ok, lines, G = g1(idx=dict(base, source_root="other"))
    assert not ok and any("source_root is 'other'" in ln for ln in lines)
    ok, lines, G = g1(G=_StubG(ok=False), log=tmp_path / "o2" / "gates_rerun.txt")
    assert not ok and lines[-1] == "G1 cache provenance: FAIL"
    assert (tmp_path / "o2" / "gates_rerun.txt").read_text(encoding="utf-8").splitlines()[-1] == "Gate E1b (XB4): FAIL"
    for kw, why in (({"last": "FAIL: no number"}, "doesn't end with ALL PASS"),
                    ({"pre_hash": "e" * 64}, "header doesn't name"), ({"e1b": "FAIL"}, "no 'Gate E1b (XB4): PASS'")):
        _gates_txt(G_real, m, **kw)
        ok, lines, G = g1()
        assert not ok and not G.calls and any(why in ln for ln in lines), (kw, lines)
    # Integration check 2's case: a record that ends ALL PASS under the right pre-spec, with Gate E1b passing, but
    # names another index.json. The exact-line check and load.check_record both refuse it.
    other = _relabel(fx / "main", tmp_path / "other", "real", "elsewhere", prespec=dict(PRE_C))
    assert L.file_sha256_lf(other / L.INDEX) != L.file_sha256_lf(m / L.INDEX)
    rec = _gates_txt(G_real, m, swap={"record: index.json ": L.RECORD_INDEX % L.file_sha256_lf(other / L.INDEX)})
    assert rec[-1] == "ALL PASS" and "Gate E1b (XB4): PASS" in rec and PRE_C["sha256_lf"] in rec[0]
    assert R.cache_gates_record(m, PRE_C) == [
        "gates.txt doesn't record this cache's index.json (no line '%s')" % (
            L.RECORD_INDEX % L.file_sha256_lf(m / L.INDEX)),
        "load.check_record: CacheError: gates.txt doesn't record this index.json (it records 1 index lines)"]
    ok, lines, G = g1()
    assert not ok and not G.calls and lines[-1] == "G1 cache provenance: FAIL"
    assert any(ln.startswith("G1: cache gates.txt records this index.json") and "False" in ln for ln in lines)
    # the cache's request of 2026-12-18: the MANIFEST line, and each npz line through load.check_record
    _gates_txt(G_real, m, swap={"record: MANIFEST.sha256 ": L.RECORD_MANIFEST % L.file_sha256_lf(other / L.MANIFEST)})
    bad = R.cache_gates_record(m, PRE_C)
    assert any(x.startswith("gates.txt doesn't record this cache's MANIFEST.sha256") for x in bad), bad
    assert any(x.startswith("load.check_record: CacheError") for x in bad), bad
    _gates_txt(G_real, m, swap={"record: p2_grid.npz ": L.RECORD_NPZ % ("p2_grid", "0" * 64)})
    bad = R.cache_gates_record(m, PRE_C)              # index and MANIFEST lines right, one npz line wrong
    assert bad == ["load.check_record: CacheError: gates.txt differs from the npz now for ['p2_grid']"], bad
    _gates_txt(G_real, m, swap={"record: index.json ": "record line"})     # the index line gone
    bad = R.cache_gates_record(m, PRE_C)
    assert any(x.startswith("gates.txt doesn't record this cache's index.json") for x in bad), bad
    ok, lines, G = g1()
    assert not ok and not G.calls
    _gates_txt(G_real, m)
    assert R.cache_gates_record(m, PRE_C) == [] and g1()[0]
    (m / L.MANIFEST).rename(tmp_path / "manifest.away")      # an unreadable file: named relative, no absolute path
    bad = R.cache_gates_record(m, PRE_C)
    assert "MANIFEST.sha256 can't be read (FileNotFoundError: MANIFEST.sha256)" in bad, bad
    assert any(x.startswith("load.check_record: FileNotFoundError") for x in bad), bad
    assert not any(str(tmp_path) in x or tmp_path.as_posix() in x for x in bad), bad
    (tmp_path / "manifest.away").rename(m / L.MANIFEST)
    (m / "gates.txt").unlink()
    ok, lines, G = g1()
    assert not ok and any("gates.txt is missing" in ln for ln in lines)


def test_g1_needs_the_blind_line_and_a_readable_gates_txt(fx, heavy, tmp_path):
    """Integration check 3: G1 needs the line 'Check blind (metadata): PASS' in the cache's gates.txt, as C15 and C16
    do. A record that ends ALL PASS under the right pre-spec, records these files and has Gate E1b's PASS, but lacks
    the blind line (or has it failing), is refused. Round 3's verify finding: a gates.txt that isn't UTF-8 used to
    raise UnicodeDecodeError out of G1; now it's a G1 problem recorded by its type, with no absolute path."""
    G_real = heavy[0]
    assert R.BLIND_PASS == "%s: PASS" % G_real.BLIND_CHECK
    m = _relabel(fx / "main", tmp_path / "m", "real", "repository", prespec=dict(PRE_C))
    b = _relabel(fx / "e1b", tmp_path / "b", "real", "repository", prespec=dict(PRE_C))
    base, base_b = L.index(m), L.index(b)
    _gates_txt(G_real, b)

    def g1():
        lines, G = [], _StubG()
        return R.g1_provenance(base, base_b, True, G, _StubX(), m, b, lines), lines, G

    rec = _gates_txt(G_real, m)
    assert R.BLIND_PASS in rec and R.cache_gates_record(m, PRE_C) == [] and g1()[0]
    for blind in (None, "FAIL", "not run (a fixture cache written without blind=True)"):
        rec = _gates_txt(G_real, m, blind=blind)
        assert rec[-1] == "ALL PASS" and "Gate E1b (XB4): PASS" in rec and R.BLIND_PASS not in rec
        assert R.cache_gates_record(m, PRE_C) == [
            "gates.txt has no 'Check blind (metadata): PASS' line (decision (a)'s metadata test)"], blind
        ok, lines, G = g1()
        assert not ok and not G.calls and lines[-1] == "G1 cache provenance: FAIL"
        assert any(ln.startswith("G1: cache gates.txt records this index.json") and ln.endswith(
            "(gates.txt has no 'Check blind (metadata): PASS' line (decision (a)'s metadata test))") for ln in lines)
    rec = _gates_txt(G_real, m)                    # the right record, written as UTF-16 (or with a stray byte)
    for raw in ("\n".join(rec) + "\n").encode("utf-16"), b"\xff" + ("\n".join(rec) + "\n").encode("utf-8"):
        (m / L.RECORD).write_bytes(raw)
        bad = R.cache_gates_record(m, PRE_C)
        assert len(bad) == 1 and bad[0].startswith("gates.txt can't be read (UnicodeDecodeError: "), bad
        assert not any(str(tmp_path) in x or tmp_path.as_posix() in x for x in bad), bad
        ok, lines, G = g1()
        assert not ok and not G.calls and lines[-1] == "G1 cache provenance: FAIL"
        assert any(ln.startswith("G1: cache gates.txt records") and "gates.txt can't be read" in ln for ln in lines)
    (m / L.RECORD).unlink()
    (m / L.RECORD).mkdir()                         # a folder where the record should be: reported, not raised
    assert R.cache_gates_record(m, PRE_C) == ["m/gates.txt is missing (gates.py hasn't gated this cache)"]


def test_run_on_a_real_cache_after_g0(fx, tmp_path, monkeypatch):
    """With the lane frozen (temporary copy, git faked) G0 passes on a cache relabelled real. G1 then fails: the
    cache's pre-spec isn't the one recorded (here none is), and an "other" root fails too. No C17 number is written,
    nothing is written under the cache, and the gates record stays in the given verify folder."""
    lane = _fake_repo(tmp_path, monkeypatch)
    assert K.HERE == lane                                   # G0 reads the (temporary) lane folder only
    for root in ("repository", "other"):
        main = _relabel(fx / "main", tmp_path / ("m_" + root), "real", root)
        e1b = _relabel(fx / "e1b", tmp_path / ("b_" + root), "real", root)
        dest, ver = tmp_path / ("o_" + root), tmp_path / ("v_" + root)
        rc = R.run(main, e1b_out=e1b, dest=dest, memory=False, verify_dir=ver)
        assert rc == 2 and not (dest / "c17.json").exists() and not (dest / "gates_rerun.txt").exists()
        g = (ver / "gates_c17.txt").read_text(encoding="utf-8")
        assert g.splitlines()[1].startswith("G0 pre-spec: PASS (committed in " + "c" * 40)
        assert "G1 cache provenance: FAIL" in g
        if root == "other":
            assert "source_root is 'other'" in g
        assert sorted(p.name for p in main.iterdir()) == sorted(p.name for p in (fx / "main").iterdir())


def test_run_never_writes_under_the_cache_out(fx):
    """Contract rule 3: C17 refuses a dest or verify folder under experiments/c13_cache/out before writing anything."""
    cache_out = ROOT / "experiments" / "c13_cache" / "out"
    existed = cache_out.exists()
    for kw in ({"dest": cache_out / "c17"}, {"dest": cache_out}, {"dest": Path("unused"), "verify_dir": cache_out}):
        with pytest.raises(SystemExit, match="never writes under experiments/c13_cache/out"):
            R.run(fx / "main", e1b_out=fx / "e1b", memory=False, **kw)
    assert cache_out.exists() == existed and not (cache_out / "c17").exists()


def test_c17_code_reads_no_module_level_grid_data():
    """The frozen modules C17 imports load phase2_grid.json at import (grid_benchmark.G, detection_metrics.G,
    threshold_sweep.G). C17 code must never touch those modules or any module-level G or TASKS."""
    banned_names = {"GB", "DM", "TS", "grid_benchmark", "detection_metrics", "threshold_sweep"}
    for fn in ("c17_common.py", "c17_run.py"):
        tree = ast.parse((LANE / fn).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in banned_names | {"G", "TASKS"}, (fn, node.lineno, node.attr)
            if isinstance(node, ast.Name):
                assert node.id not in banned_names, (fn, node.lineno, node.id)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
                assert not banned_names & {str(m).split(".")[-1] for m in mods if m}, (fn, node.lineno)


def test_no_pycache_left():
    left = [p for p in LANE.rglob("__pycache__")] + [p for p in (ROOT / "experiments" / "c13_cache").rglob(
        "__pycache__")]
    assert not left, left
