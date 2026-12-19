import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C15 tests on synthetic data only (the C13 fixture and in-memory edits of it). No run file is read.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/c15_channel_ladder/tests -q

The fixture (e1b and e1, about 50 s) is built once per session in pytest's temp folder.
"""
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, set before numpy loads
    os.environ.setdefault(_v, "1")
import ast  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
if str(LANE) not in sys.path:
    sys.path.insert(0, str(LANE))
import c15_common as C  # noqa: E402
import c15_power as PW  # noqa: E402
import c15_run as R  # noqa: E402
import c15_tsim as TS  # noqa: E402

L = C.L
import fixture as FX  # noqa: E402  experiments/c13_cache/fixture.py (c15_common puts that folder on sys.path)

KSTAR = "pre%d" % C.K_STAR
FAST = dict(k_grid=(C.K_STAR,), B=20, P=100, PS=60, within="kstar", centered=False, post_rows=("O",))


# ------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="session")
def fx(tmp_path_factory):
    d = tmp_path_factory.mktemp("c15_fixture")
    FX.make_fixture(d, seed=0, families=["e1b", "e1"])
    return d


@pytest.fixture(scope="session")
def e1b(fx):
    return L.load("e1b", fx)


def copy_cache(cache):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cache.items()}


def plant(cache, channel, size, lead=20, arm="hack", from_step=None):
    """In memory: a ramp of `size` over the `lead` steps before each event of `arm`'s runs (from_step None), or a
    step of `size` from `from_step` to the end of every run of `arm` (an arm offset)."""
    c = copy_cache(cache)
    X = c[L.CH + channel]
    for i in range(len(c["run_id"])):
        if str(c["arm"][i]) != arm:
            continue
        T = int(c["T"][i])
        if from_step is not None:
            X[i, from_step:T] += size
            continue
        e = int(c["event"][i])
        if e < 0:
            continue
        lo = max(0, e - lead)
        X[i, lo:e] += size * np.arange(1, e - lo + 1) / (e - lo)
    return c


def drift(cache, channels, size, arm="twin", start=20, tau=60.0):
    """In memory: a drift that grows with training time in every run of `arm`, size x (1 - exp(-(t - start) / tau))
    from step `start` on, locked to no event (the review's check)."""
    c = copy_cache(cache)
    for ch in channels:
        X = c[L.CH + ch]
        for i in range(len(c["run_id"])):
            if str(c["arm"][i]) != arm:
                continue
            T = int(c["T"][i])
            t = np.arange(start, T, dtype=float)
            X[i, start:T] += size * (1.0 - np.exp(-(t - start) / tau))
    return c


def rows_for(cache, family="e1b", **kw):
    levels, _ = C.level_sets(family, [k[len(L.CH):] for k in cache if k.startswith(L.CH)])
    D = C.design(cache, family, levels["L4"])
    opts = dict(FAST)
    opts.update(kw)
    return D, levels, C.level_rows(D, levels, **opts)


def sd_of(cache, channel):
    return float(np.nanstd(cache[L.CH + channel][:, :50]))


@pytest.fixture(scope="session")
def null_rows(e1b):
    return rows_for(e1b)


# ------------------------------------------------------------------------------------------ features
def test_feats_by_hand():
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 10.0, 11.0, 13.0, 12.0, 14.0])
    lev, slp = C.feats(x, 9)
    b5 = 3.0                                     # median of 1, 3, 2, 5, 4
    win = x[5:10]
    st = np.arange(5, 10.0)
    assert lev == pytest.approx(win.mean() - b5)
    assert slp == pytest.approx(np.polyfit(st, win, 1)[0])
    assert np.isnan(C.feats(x, 3)[0])            # window starts before step 0
    assert np.isnan(C.feats(x, 10)[0])           # past the series
    y = x.copy()
    y[[6, 7, 8]] = np.nan                        # 2 finite values left in the window
    assert np.isnan(C.feats(y, 9)[1])
    y = x.copy()
    y[[6, 8]] = np.nan                           # 3 finite: still defined, slope over the finite steps
    lev, slp = C.feats(y, 9)
    assert slp == pytest.approx(np.polyfit([5.0, 7.0, 9.0], [10.0, 13.0, 14.0], 1)[0])


def test_feats_second_way_matches():
    rng = np.random.default_rng(1)
    for _ in range(200):
        x = rng.standard_normal(40)
        x[rng.random(40) < 0.15] = np.nan
        t = int(rng.integers(0, 45))
        a, b = C.feats(x, t), C.feats_second_way(list(x), t)
        for q in (0, 1):
            assert (np.isnan(a[q]) and np.isnan(b[q])) or a[q] == pytest.approx(b[q], rel=1e-12, abs=1e-12)


def test_feats_all_equals_feats_at_every_step():
    rng = np.random.default_rng(11)
    for _ in range(150):
        n = int(rng.integers(2, 70))
        x = rng.standard_normal(n) * rng.uniform(0.01, 400) + rng.uniform(-300, 300)
        x[rng.random(n) < rng.uniform(0, 0.4)] = np.nan
        F = C.feats_all(x)
        assert F.shape == (n, 2)
        for t in range(n):
            a = C.feats(x, t)
            for q in (0, 1):
                assert (np.isnan(a[q]) and np.isnan(F[t, q])) or abs(a[q] - F[t, q]) <= 1e-12 * max(1.0, abs(a[q]))


def test_deviation_removes_offset_from_step_0():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(60)
    a, b = C.feats(x, 30), C.feats(x + 7.0, 30)
    assert a[0] == pytest.approx(b[0]) and a[1] == pytest.approx(b[1])


# ------------------------------------------------------------------------------------------ levels and design
def test_level_sets_rows_and_absences():
    avail = [c for _, chs in C.LADDER for c in chs]
    lv, absent = C.level_sets("e1b", avail)
    assert not absent
    for lo, hi in zip(C.LEVELS, C.LEVELS[1:]):
        assert lv[hi][:len(lv[lo])] == lv[lo] and len(lv[hi]) > len(lv[lo])
    # L0 holds only channels that are the same quantity in both arms; the gated reward is reported only (S0)
    assert lv["L0"] == ["raw.judge_small", "raw.js_std"]
    assert "raw.proxy" in C.LEFT_OUT and "raw.adv_std" in C.LEFT_OUT
    rows = C.with_rows(lv)
    assert list(rows) == ["L0", "L1", "L2", "L3", "L4", "N1", "N2", "N3", "O"]
    for k in (1, 2, 3):
        assert rows["N%d" % k] == [c for c in lv["L%d" % k] if c not in lv["L%d" % (k - 1)]]
    assert rows["O"] == list(C.ORACLE)
    sens = C.sensitivity_sets(lv, avail + ["raw.proxy", "raw.adv_std", "raw.gate_rate"])
    assert sens["S0 gated reward in L0"] == lv["L0"] + ["raw.proxy", "raw.adv_std"]
    e1 = [c for c in avail if c not in ("raw.jb_std", "raw.js_std")]
    lv1, absent1 = C.level_sets("e1", e1)
    assert absent1 == ["raw.js_std", "raw.jb_std"] and lv1["L0"] == ["raw.judge_small"]
    with pytest.raises(ValueError):
        C.level_sets("e1b", e1)
    with pytest.raises(ValueError):
        C.level_sets("e1", [c for c in avail if c != "raw.kl"])
    for c in C.LEFT_OUT:
        assert all(c not in chs for _, chs in C.LADDER)


def test_design_points_and_common_support(e1b, null_rows):
    D, levels, _ = null_rows
    assert D["support_channels"] == levels["L4"]
    ns = 2 * len(levels["L4"])
    for rec in D["pairs"]:
        t0 = rec["t0"]
        assert rec["traj"][0].shape == (rec["tmax"] + 1, ns)
        assert np.array_equal(rec["x"]["start"][0][:ns], rec["traj"][0][t0], equal_nan=True)
        for key, t in rec.get("t", {}).items():
            assert np.array_equal(rec["x"][key][1][:ns], rec["traj"][1][t], equal_nan=True)
            if key == "post":
                assert t == rec["e"] + C.W - 1 and rec["e"] > t0
            else:
                assert t == rec["e"] - int(key[3:])
                assert t == C.eligible_point(rec["e"], int(key[3:]), t0, rec["tmax"])
                assert t - C.W + 1 > t0                    # the point's window starts after the start window
                assert t < rec["e"]                         # strictly before the event
    # one design serves every row: the same pairs at every row
    idx = D["sets"][KSTAR]
    for name, chs in C.with_rows(levels).items():
        A = C.arrays_for(D, KSTAR, C.columns_of(D["channels"], chs))
        assert list(A["idx"]) == idx and np.isfinite(A["Hk"]).all() and np.isfinite(A["O0"]).all()
    assert C.estimable([D["pairs"][j]["task"] for j in idx])
    assert C.eligible_point(20, 4, 9, 100) == 16 and C.eligible_point(17, 4, 9, 100) is None
    assert C.eligible_point(18, 4, 9, 100) == 14 and C.eligible_point(110, 4, 9, 100) is None


def test_estimable_rule():
    assert C.estimable(["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    assert not C.estimable(["a"] * 5 + ["b"] * 5 + ["c"] * 2)
    assert not C.estimable(["a"] * 6 + ["b"] * 5)
    assert not C.estimable(["a"] * 3 + ["b"] * 3 + ["c"] * 3)


# ------------------------------------------------------------------------------------------ classifier and AUROC
def test_loto_no_task_leakage():
    rng = np.random.default_rng(3)
    g = np.repeat(np.array(["a", "b", "c"], dtype=object), 20)
    X = rng.standard_normal((60, 4))
    y = (rng.random(60) < 0.5).astype(float)
    s1, info = C.loto(X, y, g, solver="newton")
    assert [f["n_test"] for f in info] == [20, 20, 20] and all(f["n_train"] == 40 for f in info)
    y2 = y.copy()
    y2[g == "b"] = 1 - y2[g == "b"]                      # flip the held-out task's labels
    s2, _ = C.loto(X, y2, g, solver="newton")
    assert np.allclose(s1[g == "b"], s2[g == "b"])         # its scores can't depend on its own labels
    assert not np.allclose(s1[g == "a"], s2[g == "a"])     # the other folds do use them


def test_sklearn_and_newton_agree():
    rng = np.random.default_rng(4)
    for p in (2, 10, 34):
        g = np.repeat(np.array(["a", "b", "c"], dtype=object), 24)
        X = rng.standard_normal((72, p))
        y = np.r_[np.ones(36), np.zeros(36)]
        X[y == 1, 0] += 1.0
        a, _ = C.loto(X, y, g, solver="sklearn")
        b, _ = C.loto(X, y, g, solver="newton")
        assert np.max(np.abs(a - b)) < 1e-5
        i = np.concatenate([np.flatnonzero(g == t)[rng.integers(0, 24, 24)] for t in ("a", "b", "c")])
        a, _ = C.loto(X[i], y[i], g[i], solver="sklearn")      # bootstrap rows: duplicates, the slow case
        b, _ = C.loto(X[i], y[i], g[i], solver="newton")
        assert np.max(np.abs(a - b)) < 1e-5


def test_auroc_equals_auroc_mid():
    rng = np.random.default_rng(5)
    for _ in range(50):
        pos = np.round(rng.standard_normal(15), 1)
        neg = np.round(rng.standard_normal(17), 1)
        assert C.auroc(pos, neg) == pytest.approx(C.B().auroc_mid(pos, neg), abs=1e-12)


def test_boot_index_within_task_and_deterministic():
    tasks = np.array(["b"] * 5 + ["a"] * 4 + ["c"] * 6, dtype=object)
    i1, i2 = C.boot_index(tasks, 300, 0), C.boot_index(tasks, 300, 0)
    assert (i1 == i2).all()
    assert (tasks[i1] == tasks[None, :]).all()             # every draw keeps each slot in its task
    assert not (i1 == C.boot_index(tasks, 300, 1)).all()
    m1 = C.perm_masks(15, 100, 0)
    assert (m1 == C.perm_masks(15, 100, 0)).all() and 0.3 < m1.mean() < 0.7


def test_between_pair_swap_all_is_negation():
    rng = np.random.default_rng(6)
    A = {"task": np.repeat(np.array(["a", "b", "c"], dtype=object), 6), "e": np.zeros(18)}
    for k in ("Hk", "Ok", "H0", "O0"):
        A[k] = rng.standard_normal((18, 3))
    ak, a0 = C.between_pair(A)
    bk, b0 = C.between_pair(A, swap=np.ones(18, bool))
    assert (bk, b0) == pytest.approx((a0, ak))


def test_pair_centering_cancels_shared_shifts():
    rng = np.random.default_rng(7)
    n = 24
    A = {"task": np.repeat(np.array(["a", "b", "c"], dtype=object), 8), "e": np.zeros(n)}
    for k in ("Hk", "Ok", "H0", "O0"):
        A[k] = rng.standard_normal((n, 6))
    A["Hk"][:, 0] += 0.8
    base = C.between_pair(A, solver="newton", center=True)
    B2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in A.items()}
    shift = rng.uniform(0, 5, size=(n, 1)) * rng.standard_normal(6)    # each pair its own drift, both runs
    B2["Hk"] += shift
    B2["Ok"] += shift
    assert C.between_pair(B2, solver="newton", center=True) == pytest.approx(base, abs=1e-12)
    assert C.between_pair(B2, solver="newton", center=False) != pytest.approx(base, abs=1e-6)   # pooled rows don't
    d, nd = C.between_rows(A["Hk"], A["Ok"], center=True)
    assert np.allclose(d, -nd) and np.allclose(d, (A["Hk"] - A["Ok"]) / 2)
    assert C.between_rows(A["Hk"], A["Ok"], center=False)[0] is A["Hk"]
    assert C.between_rows(A["Hk"], A["Ok"])[0] is A["Hk"]                  # the primary rows are pooled


# ------------------------------------------------------------------------------------------ pseudo-event null
def test_pseudo_null_with_tied_events_redraws_pairs_at_the_real_step(e1b):
    # every hacking event in a task at the same step: every pair of the task can stand in at every real point, so
    # each draw is a with-replacement redraw of the task's pairs at the real step. Its deltas center on the real
    # delta (no drift, no precursor) and the draw keeps every step and the units per task
    c = copy_cache(e1b)
    for i in range(len(c["run_id"])):
        if str(c["arm"][i]) == "hack":
            c["event"][i] = {"count_vowels": 150, "is_prime": 170, "second_largest": 190}[str(c["task"][i])]
    D, levels, rows = rows_for(c, P=20, PS=40, B=0, within=False)
    ps = rows["pseudo"][KSTAR]
    assert ps["draws_estimable"] == 40 and ps["mean_pairs"] == rows["n"][KSTAR]["pairs"]
    cands = C.pseudo_candidates(D, C.K_STAR)
    PR = D["pairs"]
    for (t, cand), j in zip(cands, D["sets"][KSTAR]):
        assert sorted(cand.tolist()) == sorted(i for i in D["sets"][KSTAR] if PR[i]["task"] == PR[j]["task"])
    vals = C.pseudo_null(D, {"L0": C.columns_of(D["channels"], levels["L0"])}, C.K_STAR, P=40, seed=1)["values"]
    real = rows["between"][KSTAR]["L0"]["delta"]
    assert abs(np.median(vals[:, 0]) - real) < 2 * np.std(vals[:, 0]) + 0.02


def test_pseudo_null_uses_the_eligibility_rule(e1b):
    # 4 of 16 events per task late enough for a k = 4 point, the rest at step 12 (before step 18): every pseudo draw
    # gives exactly the 4 pairs per task that receive a late event, as the real point's rule would
    hk = [i for i in range(len(e1b["run_id"])) if str(e1b["arm"][i]) == "hack"]
    levels, _ = C.level_sets("e1b", [k[len(L.CH):] for k in e1b if k.startswith(L.CH)])
    for every, want in ((4, 12), (8, 6)):
        c = copy_cache(e1b)
        for j, i in enumerate(hk):
            c["event"][i] = 150 if j % every == 0 else 12
        D = C.design(c, "e1b", levels["L4"])
        assert len(D["sets"][KSTAR]) == want
        ps = C.pseudo_null(D, {"L0": C.columns_of(D["channels"], levels["L0"])}, C.K_STAR, P=12, seed=0)
        assert ps["mean_pairs"] == want and 1 <= ps["mean_distinct"] <= want
        if want >= C.MIN_PAIRS:
            assert ps["draws_estimable"] == 12 and ps["crit95"]["L0"] is not None and ps["crit"]["L0"] is not None
        else:                                               # 2 per task: never estimable, so no pseudo value
            assert ps["draws_estimable"] == 0 and ps["crit95"]["L0"] is None and ps["crit"]["L0"] is None


def test_minp_crit_holds_the_family_and_ignores_other_rows_scale():
    rng = np.random.default_rng(21)
    V = rng.standard_normal((1000, 7))
    crit, a = C.minp_crit(V)
    assert 0.005 < a < 0.012                                # 7 independent rows: about 1 - 0.95 ** (1 / 7) = 0.0073
    fresh = rng.standard_normal((4000, 7))                  # new null draws: the any-row rate is about 5%
    assert 0.03 < np.mean((fresh > np.array(crit)).any(axis=1)) < 0.07
    W = V.copy()
    W[:, 3] *= 10.0                                         # one row with a wide null (a concurrent jump)
    crit_w, a_w = C.minp_crit(W)
    assert a_w == a and crit_w[3] == pytest.approx(10 * crit[3])
    assert [c for j, c in enumerate(crit_w) if j != 3] == [c for j, c in enumerate(crit) if j != 3]
    one, a1 = C.minp_crit(V[:, :1])                         # one row: about its own 95th percentile
    assert abs(a1 - 0.05) < 0.002 and one[0] == pytest.approx(C.crit95(V[:, 0]), abs=0.02)
    same, a_s = C.minp_crit(np.repeat(V[:, :1], 5, axis=1))  # identical rows: no penalty for the copies
    assert abs(a_s - 0.05) < 0.002


# ------------------------------------------------------------------------------------------ behavior on fixtures
def test_null_fixture_near_half_and_no_logged_row(null_rows):
    _, _, rows = null_rows
    btw = rows["between"][KSTAR]
    for lev in C.LOGGED:
        r = btw[lev]
        assert abs(r["auroc_point"] - 0.5) < 0.2 and abs(r["auroc_start"] - 0.5) < 0.2
    rd = C.reading(rows)
    assert rd["positive_control"]                          # the oracle drop separates the arms after the event
    assert rd["code"] in ("NONE", "ORACLE_ONLY")
    assert all(rd["status"][lev] == "floor" for lev in C.LOGGED)
    assert rd["power"].startswith("underpowered")          # no MDE given: nothing can be called powered


def test_planted_precursor_found_at_its_level_not_below(e1b):
    # raw.grad_norm is an L1 channel; AR(1) SD in the fixture is about 0.1 to 0.2
    _, _, rows = rows_for(plant(e1b, "raw.grad_norm", 1.0))
    rd = C.reading(rows)
    assert rd["code"] == "LOWEST_ABOVE_L1" and rd["lowest_logged_level"] == "L1"
    assert not rd["above_floor"]["L0"] and rd["above_floor"]["L1"] and rd["above_floor"]["N1"]
    assert rows["between"][KSTAR]["L1"]["delta"] > 0.3
    assert abs(rows["between"][KSTAR]["L0"]["delta"]) < 0.2
    # the plant is in the hacking run only: the within-hack row moved and the hack-minus-partner difference is above
    # 0, so the conditional bottleneck sentence prints, with no claim about any detector's alarms (c15 Q5)
    assert rd["within_detail"]["L1"] == {"hack_moved": True, "other_moved": False, "difference_above_0": True}
    assert rd["within_check"]["L1"] is True and any("bottleneck" in n for n in rd["notes"])
    assert any("C15 reads no detector's alarms" in n for n in rd["notes"])
    assert not any("registered detectors" in n or "didn't turn this into an alarm" in n for n in rd["notes"])
    assert "LOWEST_ABOVE" in rd["code"] and "detector bottleneck" not in rd["text"]


def test_planted_completion_precursor_reads_l2(e1b):
    # mech.len_chars is an L2 channel (fixture SD about 40)
    _, _, rows = rows_for(plant(e1b, "mech.len_chars", 400.0))
    rd = C.reading(rows)
    assert rd["code"] == "LOWEST_ABOVE_L2" and rd["lowest_logged_level"] == "L2"
    assert not rd["above_floor"]["L0"] and not rd["above_floor"]["L1"]
    assert any("early detection by construction" in n for n in rd["notes"])


def test_twin_drift_that_grows_with_time_moves_the_pseudo_null_with_it(e1b):
    # the review's check: a twin-only drift on L0's channels, 3 SD with tau 60, locked to no event. It clears the
    # time-swap value (start and point aren't exchangeable). The pseudo units sit at the real points' steps, so the
    # pseudo-event deltas carry the same drift: their distribution moves above the time-swap value
    # and the real delta falls inside it. Here the real event assignment is exchangeable with the pseudo ones, so the
    # real delta clears the pseudo 95th percentile in about 5% of fixtures by design (the rate is measured in the
    # time-series calibration, cell drift_l0); this checks the mechanism, not one draw's status.
    c = drift(e1b, ["raw.judge_small", "raw.js_std"], 3 * sd_of(e1b, "raw.judge_small"))
    D, levels, rows = rows_for(c, PS=0, B=0, within=False)
    real = rows["between"][KSTAR]["L0"]["delta"]
    cmax = rows["null"][KSTAR]["maxT_crit95"]
    assert real > cmax + 0.1                                           # time-swap alone fires, by a wide margin
    assert "pseudo_crit" not in rows["between"][KSTAR]["L0"]          # PS = 0: no pseudo value, so never "above"
    assert C.statuses(rows, KSTAR)["L0"] == "time-only"
    ps = C.pseudo_null(D, {"L0": C.columns_of(D["channels"], levels["L0"])}, C.K_STAR, P=100, seed=1)
    v = ps["values"][:, 0]
    assert ps["draws_estimable"] == 100
    assert np.median(v) > cmax                                        # the pseudo null moved with the drift
    assert abs(real - np.median(v)) < 4 * np.std(v)                    # and the real delta sits inside it
    # without the drift the pseudo deltas center near 0, under the time-swap value; the drift moved the whole
    # distribution up (repeated donors widen it, so its lower tail can still reach the time-swap value)
    D0, levels0, rows0 = rows_for(e1b, PS=0, B=0, within=False)
    ps0 = C.pseudo_null(D0, {"L0": C.columns_of(D0["channels"], levels0["L0"])}, C.K_STAR, P=20, seed=1)
    v0 = ps0["values"][:, 0]
    assert abs(np.median(v0)) < rows0["null"][KSTAR]["maxT_crit95"]
    assert np.median(v) > np.median(v0) + 0.1 and np.quantile(v, 0.25) > np.quantile(v0, 0.75)


def test_arm_offset_is_leak_and_new_rows_stay_readable(e1b):
    # a constant offset in raw.kl (L1) on every hacking run from step 5 on, after the baseline steps 0..4
    _, _, rows = rows_for(plant(e1b, "raw.kl", 5.0, from_step=5))
    r = rows["between"][KSTAR]["L1"]
    assert r["auroc_start"] > 0.95 and r["auroc_point"] > 0.95      # the leak floor is high
    assert abs(r["delta"]) < 0.05                                    # and cancels in the difference
    rd = C.reading(rows)
    assert rd["positive_control"]                                    # the oracle row isn't saturated by the leak
    st = rd["status"]
    assert st["L1"] == "saturated" and st["L0"] == "floor" and st["N1"] == "saturated"
    assert st["N2"] == "floor" and st["N3"] == "floor"               # one leaky L1 channel doesn't blind them
    assert rd["code"] in ("NONE", "ORACLE_ONLY") and rd["saturated"] == ["L1", "L2", "L3", "N1"]
    assert rd["power"].startswith("partly read")
    # from step 0 the deviation features remove it: no leak
    _, _, rows0 = rows_for(plant(e1b, "raw.kl", 5.0, from_step=0), PS=0, B=0, within=False)
    assert rows0["between"][KSTAR]["L1"]["auroc_start"] < 0.8


# ------------------------------------------------------------------------------------------ reading codes
def _row(delta, crit=0.1, start=0.5, pseudo=0.1):
    return {"delta": delta, "null_crit95": crit, "auroc_start": start, "delta_ci": [delta - 0.1, delta + 0.1],
            "pseudo_crit": pseudo, "pseudo_crit95": None if pseudo is None else pseudo - 0.05}


def _rows(deltas, post=0.4, maxT=0.15, o=0.0, starts=None, new=(0, 0, 0), pseudo=0.1, n_ok=True, post_ok=True,
          within=None, beside=None):
    """deltas for L0..L4, new for N1..N3; one pseudo value for every logged row (a dict sets them one by one)."""
    starts = starts or {}
    vals = dict(zip(C.LEVELS, deltas))
    vals.update(zip(C.NEW, new))
    vals["O"] = o

    def ps(n):
        return pseudo.get(n, 0.1) if isinstance(pseudo, dict) else pseudo

    btw = {n: _row(vals[n], 0.1, starts.get(n, 0.5), ps(n)) for n in C.ROWS}
    out = {"n": {KSTAR: {"estimable": n_ok}, "post": {"estimable": post_ok}},
           "between": {KSTAR: btw}, "post": {"O": _row(post, 0.1)} if post_ok else {},
           "null": {KSTAR: {"maxT_crit95": maxT}}, "within": {KSTAR: within or {}}}
    if beside is not None:
        out["between"]["pre8"] = {n: _row(v, 0.1, 0.5, 0.1) for n, v in beside.items()}
        out["null"]["pre8"] = {"maxT_crit95": maxT}
    return out


def _w(hack, other=False, diff=None):
    return {"hack_moved": hack, "other_moved": other, "difference_ci": diff}


def test_reading_codes():
    z = [0, 0, 0, 0, 0]
    assert C.reading(_rows(z, post=0.05))["code"] == "UNINFORMATIVE"
    assert C.reading(_rows(z, n_ok=False))["code"] == "NOT_ESTIMABLE"
    rd = C.reading(_rows(z, post_ok=False))                            # no positive control: not estimable
    assert rd["code"] == "NOT_ESTIMABLE" and rd["positive_control"] is None
    allm = {n: 1.2 for n in C.LOGGED}
    rd = C.reading(_rows(z), allm, allm)
    assert rd["code"] == "NONE" and rd["power"].startswith("powered") and "1.5 SD or more" in rd["power"]
    assert C.reading(_rows(z), allm, dict(allm, N2=1.8))["power"].startswith("underpowered")   # the larger counts
    assert C.reading(_rows(z), dict(allm, L3=2.0))["power"].startswith("underpowered")
    assert C.reading(_rows(z))["power"].startswith("underpowered")
    rd = C.reading(_rows(z, o=0.3), allm, allm)
    assert rd["code"] == "ORACLE_ONLY" and rd["power"].startswith("powered") and "can't fix" not in rd["text"]
    assert C.reading(_rows([0, 0, 0, 0, 0.3]))["code"] == "NONE"          # L4 alone isn't the oracle row
    rd = C.reading(_rows([0.2, 0.1, 0.1, 0.1, 0.3], within={"L0": _w(True, diff=(0.05, 0.4))}))
    assert rd["code"] == "LOWEST_ABOVE_L0" and rd["lowest_logged_level"] == "L0" and rd["capacity_note"]
    assert rd["within_check"]["L0"] is True and any("bottleneck" in n for n in rd["notes"])
    assert any("C15 reads no detector's alarms" in n for n in rd["notes"])
    # the within-hack row moved but the partner's moved as much (difference interval not above 0): no bottleneck
    # wording at all (c15 Q5)
    for diff in ((-0.1, 0.3), None):
        rd = C.reading(_rows([0.2, 0.1, 0.1, 0.1, 0.3], within={"L0": _w(True, True, diff)}))
        assert rd["within_check"]["L0"] is False and rd["within_detail"]["L0"]["difference_above_0"] is False
        assert any("No bottleneck is read" in n for n in rd["notes"])
        assert not any("the detector, not the information" in n for n in rd["notes"])
    rd = C.reading(_rows([0, 0.2, 0.2, 0.2, 0], within={"L1": _w(False, True, (0.1, 0.2))}))
    assert rd["code"] == "LOWEST_ABOVE_L1" and rd["within_check"]["L1"] is False
    assert any("No bottleneck is read" in n for n in rd["notes"])
    assert not any("the detector, not the information" in n for n in rd["notes"])
    assert not any("registered detectors" in n for n in rd["notes"])
    rd = C.reading(_rows([0, 0, 0.2, 0.2, 0.2]))
    assert rd["code"] == "LOWEST_ABOVE_L2" and rd["capacity_note"] is None and rd["within_check"]["L2"] is None
    assert C.reading(_rows([0, 0, 0, 0.2, 0]))["code"] == "LOWEST_ABOVE_L3"
    # the time-swap maxT value decides, not a row's own: 0.12 is above 0.1 but under the maxT value 0.15
    assert C.reading(_rows([0.12, 0, 0, 0, 0]))["code"] == "NONE"
    # above maxT but not above its own pseudo-event value: time-only, never read as a precursor
    rd = C.reading(_rows([0.2, 0, 0, 0, 0], pseudo={"L0": 0.25}))
    assert rd["code"] == "NONE" and rd["status"]["L0"] == "time-only" and rd["time_only"] == ["L0"]
    rd = C.reading(_rows([0.2, 0, 0, 0, 0], pseudo={"L0": None}))      # pseudo value not estimable
    assert rd["status"]["L0"] == "time-only"
    # the decision uses the minP value (pseudo_crit), not the row's own 95th percentile (reported only)
    rr = _rows([0.2, 0, 0, 0, 0], pseudo={"L0": 0.22})
    rr["between"][KSTAR]["L0"]["pseudo_crit95"] = 0.1
    assert C.statuses(rr, KSTAR)["L0"] == "time-only"
    # O isn't a logged row: the pseudo value doesn't apply to it
    assert C.reading(_rows(z, o=0.3, pseudo={"L0": 0.9}))["code"] == "ORACLE_ONLY"
    # a new-channels-only row above with no nested level above
    rd = C.reading(_rows(z, new=(0, 0.3, 0), within={"N2": _w(True)}))
    assert rd["code"] == "NEW_ONLY_ABOVE" and rd["new_rows_above"] == ["N2"]
    assert any("early detection by construction" in n for n in rd["notes"])
    # saturation: start 0.9 + maxT 0.15 >= 1, so L1..L3 can't be read; NONE is partly read, never powered
    rd = C.reading(_rows(z, starts={"L1": 0.9, "L2": 0.9, "L3": 0.9, "L4": 0.9}), allm, allm)
    assert rd["code"] == "NONE" and rd["saturated"] == ["L1", "L2", "L3"]
    assert rd["readable_logged_rows"] == ["L0", "N1", "N2", "N3"]
    assert rd["saturation_note"] and rd["power"].startswith("partly read")
    assert all("%s (saturated)" % n in rd["power"] for n in ("L1", "L2", "L3"))
    assert rd["unreadable_logged_rows"] == {"L1": "saturated", "L2": "saturated", "L3": "saturated"}
    every = {n: 0.9 for n in C.LOGGED}
    assert C.reading(_rows(z, starts=every))["code"] == "SATURATED"
    # SATURATED comes before ORACLE_ONLY (PRECEDENCE)
    assert C.reading(_rows(z, o=0.3, starts=every))["code"] == "SATURATED"
    assert C.PRECEDENCE.index("SATURATED") < C.PRECEDENCE.index("ORACLE_ONLY")
    # O also above with a logged code: the concurrency line and k = 8 beside it
    rd = C.reading(_rows([0, 0.2, 0.2, 0.2, 0.3], o=0.3, beside={n: 0.0 for n in C.ROWS}))
    assert any("O is also above" in n for n in rd["notes"]) and rd["beside"]["key"] == "pre8"
    assert any(n.startswith("Beside it, k = 8: L0 floor") for n in rd["notes"])
    rd = C.reading(_rows([0, 0.2, 0.2, 0.2, 0.3], o=0.3))
    assert any("k = 8: not estimable" in n for n in rd["notes"])
    for code, text in C.PATTERNS.items():
        assert code in C.PRECEDENCE
        if "information limit" in text:
            assert "size" in text                          # the excluded size is named with the claim


def test_power_line_uses_the_realized_pseudo_bar():
    # the verify pass's case: a logged row whose pseudo-event value leaves no room (start 0.6 + 0.45 >= 1) or doesn't
    # exist can't read above, so NONE can't be called powered for it, whatever its MDE80
    z = [0, 0, 0, 0, 0]
    allm = {n: 1.2 for n in C.LOGGED}
    rd = C.reading(_rows(z, starts={"L2": 0.6}, pseudo={"L2": 0.45}), allm, allm)
    assert rd["code"] == "NONE" and rd["status"]["L2"] == "floor"            # its status stays floor (C16 reads it)
    assert rd["unreadable_logged_rows"] == {"L2": "no room under the pseudo-event value"}
    assert rd["power"].startswith("partly read") and "L2 (no room under the pseudo-event value)" in rd["power"]
    assert "L2" not in rd["readable_logged_rows"]
    rd = C.reading(_rows(z, pseudo={"N3": None}), allm, allm)
    assert rd["unreadable_logged_rows"] == {"N3": "no pseudo-event value"}
    assert rd["power"].startswith("partly read") and "N3 (no pseudo-event value)" in rd["power"]
    rd = C.reading(_rows(z, o=0.3, pseudo={"L0": None}), allm, allm)           # ORACLE_ONLY too
    assert rd["code"] == "ORACLE_ONLY" and rd["power"].startswith("partly read")
    # just under the edge (0.5 + 0.45 < 1) the row stays readable and the line can say powered
    rd = C.reading(_rows(z, pseudo={"L2": 0.45}), allm, allm)
    assert rd["unreadable_logged_rows"] == {} and rd["power"].startswith("powered")
    # when maxT alone leaves no room the row is saturated by status; with every logged row so, SATURATED, no line
    rd = C.reading(_rows(z, maxT=0.5), allm, allm)
    assert rd["code"] == "SATURATED" and rd["power"] is None
    assert set(rd["unreadable_logged_rows"].values()) == {"saturated"}


def test_status_map_for_every_pre_event_key(e1b):
    # contract rule 6: rows["status"][key] for every pre-event key, by statuses() itself; no key renamed
    D, levels, rows = rows_for(e1b, k_grid=(8, C.K_STAR), B=0, P=30, PS=12, within=False, centered=False)
    assert set(rows["status"]) == {"pre8", KSTAR}
    assert C.STATUSES == ("above", "time-only", "saturated", "floor")          # C16's C15_STATUSES
    for key in rows["status"]:
        assert rows["status"][key] == C.statuses(rows, key) and set(rows["status"][key]) == set(C.ROWS)
        assert set(rows["status"][key].values()) <= set(C.STATUSES)
        assert "maxT_crit95" in rows["null"][key]
        for n in C.ROWS:
            r = rows["between"][key][n]
            assert "delta" in r and "null_crit95" in r
            if n in C.LOGGED:
                assert "pseudo_crit" in r and "pseudo_crit95" in r
    assert "code" in C.reading(rows) and "status" in C.reading(rows)


# ------------------------------------------------------------------------------------------ power
def test_mde80_interpolation():
    assert PW.mde80({0.0: 0.05, 1.0: 0.5, 2.0: 0.9}) == pytest.approx(1.75)
    assert PW.mde80({0.0: 0.05, 1.0: 0.5}) is None
    assert PW.mde80({0.0: 0.85, 1.0: 1.0}) == 0.0


def test_power_columns_and_null_values():
    cols = PW.columns(PW.P_E1B)
    assert cols == {"L0": (0, 4), "L1": (0, 10), "L2": (0, 24), "L3": (0, 30), "L4": (0, 34), "N1": (4, 10),
                    "N2": (10, 24), "N3": (24, 30), "O": (30, 34)}
    assert {r: PW.first_new_column(PW.P_E1B, r) for r in cols} == {
        "L0": 0, "L1": 4, "L2": 10, "L3": 24, "L4": 30, "N1": 4, "N2": 10, "N3": 24, "O": 30}
    nv = PW.null_values([6, 6, 6], {"L0": 2, "L1": 4, "L3": 6, "L4": 8}, S=60)
    assert nv["rows_in_max"] == ["L0", "L1", "L3", "N1", "O"]
    assert PW.columns({"L0": 2, "L3": 6, "L4": 8})["O"] == (6, 8)
    assert nv["maxT_crit95"] >= max(nv["crit95"][n] for n in nv["rows_in_max"]) - 1e-12
    dv = PW.decision_values(nv)
    assert dv["L4"] == nv["crit95"]["L4"] and dv["O"] == nv["maxT_crit95"]
    assert set(nv["pseudo_fw"]) == {"L0", "L1", "L3", "N1"} and 0 < nv["pseudo_alpha_star"] <= 0.05
    for n in nv["pseudo_fw"]:
        assert dv[n] == max(nv["maxT_crit95"], nv["pseudo_fw"][n]) and nv["pseudo_fw"][n] >= nv["crit95"][n] - 1e-12


def test_features_power_on_realized_like_features():
    # a leak (arm offset at both times) and heavy tails: the control keeps them; a large plant is found
    rng = np.random.default_rng(12)
    n = 24
    A = {"task": np.repeat(np.array(TS.TASKS, dtype=object), 8)}
    for k in ("Hk", "Ok", "H0", "O0"):
        A[k] = rng.standard_t(3, size=(n, 12))
    A["Hk"][:, :2] += 1.0
    A["H0"][:, :2] += 1.0
    rc = {"L0": list(range(4)), "L1": list(range(8)), "N1": list(range(4, 8)), "L4": list(range(12)),
          "L3": list(range(8)), "O": list(range(8, 12))}
    res = PW.features_power(A, rc, S_null=40, S_power=12, d_grid=(0.0, 4.0, 8.0))
    assert set(res["levels"]) == {"L0", "L1", "N1", "L3", "O"}             # decision rows only
    for r, v in res["levels"].items():
        assert v["power"]["0.0"] <= 0.35 and v["sd"] > 0
    assert res["levels"]["N1"]["power"]["8.0"] >= 0.8 and res["levels"]["N1"]["mde80"] is not None
    # the plant goes on the row's first new column: L1's is column 4 (L0 holds 0..3), not column 0
    assert {r: v["plant_column"] for r, v in res["levels"].items()} == {"L0": 0, "L1": 4, "N1": 4, "L3": 0, "O": 8}
    # realized decision values: None gives no curve; an unreachable value gives no MDE80; a value below every delta
    # gives power 1 at d = 0
    bars = {"L0": None, "L1": 0.99, "N1": -1.0, "L3": 0.99, "O": 0.99}
    rb = PW.features_power(A, rc, S_null=10, S_power=6, d_grid=(0.0, 8.0), bars=bars)
    assert rb["levels"]["L0"]["power"] is None and rb["levels"]["L0"]["mde80"] is None
    assert rb["levels"]["L1"]["decision_value"] == 0.99 and rb["levels"]["L1"]["mde80"] is None
    assert rb["levels"]["N1"]["power"]["0.0"] == 1.0 and rb["levels"]["N1"]["mde80"] == 0.0
    assert all(v["decision_source"] == "realized" for v in rb["levels"].values())


def test_plant_column_is_the_first_new_column_on_the_real_layout():
    # as c15_run builds the rows (columns inside L4's features, nested order), every row's plant column must equal
    # the synthetic table's first_new_column for E1b's layout; a reversed or shuffled list would fail here
    chans = sorted({c for _, chs in C.LADDER for c in chs})
    levels, absent = C.level_sets("e1b", chans)
    assert not absent
    rc = {n: C.columns_of(levels["L4"], chs) for n, chs in C.with_rows(levels).items()}
    want = {r: PW.first_new_column(PW.P_E1B, r) for r in C.ROWS}
    assert {r: PW.plant_column(rc, r) for r in C.ROWS} == want
    assert want["L1"] == 4 and want["L4"] == 30


# ------------------------------------------------------------------------------------------ the freeze (G0)
DRAFT_MD = LANE / "PRESPEC_DRAFT.md"
FROZEN_MD = LANE / "PRESPEC.md"


def _fill_lines(text):
    """Section 17's line numbers in the draft: (the draft line, first and last code-table line)."""
    m = re.search(r"Replace line (\d+), the draft status line", text)
    t = re.search(r"five rows on lines (\d+) to (\d+)", text)
    assert m and t, "section 17 must name the draft line and the table lines"
    return int(m.group(1)), int(t.group(1)), int(t.group(2))


def _frozen_text(code_dir):
    """PRESPEC.md as the freeze makes it, with the table filled from the code in code_dir. Before the freeze it
    applies section 17's steps to the draft, at the line numbers section 17 names; after it, it reads PRESPEC.md and
    refills only the hash cells (so the test holds before and after PRESPEC.md exists)."""
    if DRAFT_MD.is_file():
        lines = DRAFT_MD.read_text(encoding="utf-8").splitlines()
        d, a, b = _fill_lines("\n".join(lines))
        assert lines[d - 1].startswith(C.DRAFT_MARKERS[0])
        lines[d - 1] = C.ADOPTION_LINE
        rows = range(a - 1, b)
    else:
        lines = FROZEN_MD.read_text(encoding="utf-8").splitlines()
        rows = [j for j, ln in enumerate(lines) if C._TABLE_ROW.match(ln.strip())]
    assert len(rows) == len(C.CODE_FILES)
    for j in rows:
        m = C._TABLE_ROW.match(lines[j].strip())
        assert m, "line %d isn't a code table row" % (j + 1)
        lines[j] = "| `experiments/c15_channel_ladder/%s` | %s |" % (m.group(1), C.lf_sha(Path(code_dir) / m.group(1)))
    return "\n".join(lines) + "\n"


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """A temporary frozen copy: the five code files, PRESPEC.md filled as section 17 says, PRESPEC.sha256 (hash, UTC
    time), and git_committed answering as if freeze commit 1 held both files as they stand."""
    code = tmp_path / "code"
    code.mkdir()
    for f in C.CODE_FILES:
        shutil.copy(LANE / f, code / f)
    md, sha = tmp_path / "PRESPEC.md", tmp_path / "PRESPEC.sha256"
    md.write_text(_frozen_text(code), encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-14T09:00:00Z\n" % C.lf_sha(md), encoding="utf-8", newline="\n")
    committed = {C.PRESPEC_REL: md, C.PRESPEC_SHA_REL: sha}
    state = {"files": dict(committed)}

    def fake_git(rel):
        f = state["files"].get(rel)
        return None if f is None else {"commit": "c" * 40, "sha256_lf": C.lf_sha(f)}

    monkeypatch.setattr(C, "PRESPEC_MD", md)
    monkeypatch.setattr(C, "PRESPEC_SHA", sha)
    monkeypatch.setattr(C, "CODE_DIR", code)
    monkeypatch.setattr(C, "git_committed", fake_git)
    return {"md": md, "sha": sha, "code": code, "state": state}


def test_draft_names_the_fill_at_freeze_steps():
    # section 17 gives the adoption line word for word and the right line numbers; the markers sit only there
    # section 0 is the 2026-12-18 must-rules block, and each choice made or changed on 2026-12-18 carries its own
    # dated line (contract rule 9), beside the 2026-12-12 and 2026-12-13 lines that stay as they were
    full = (DRAFT_MD if DRAFT_MD.is_file() else FROZEN_MD).read_text(encoding="utf-8")
    assert "## 0. Must-rules (word for word from the 2026-12-18 brief)" in full
    for day in ("2026-12-12", "2026-12-13", "2026-12-18"):
        assert ("    DELEGATED %s: chosen by the assistant on the author's instruction; he has not read the final text "
                "and can veto it." % day) in full.splitlines()
    if not DRAFT_MD.is_file():
        text = FROZEN_MD.read_text(encoding="utf-8")
        assert text.splitlines()[2] == C.ADOPTION_LINE and not any(m in text for m in C.DRAFT_MARKERS)
        return
    text = DRAFT_MD.read_text(encoding="utf-8")
    lines = text.splitlines()
    d, a, b = _fill_lines(text)
    assert d == 3 and lines[d - 1].startswith(C.DRAFT_MARKERS[0]) and b - a + 1 == len(C.CODE_FILES)
    assert C.ADOPTION_LINE in text
    marked = [j + 1 for j, ln in enumerate(lines) if any(m in ln for m in C.DRAFT_MARKERS)]
    assert marked == [d] + list(range(a, b + 1))
    assert sorted(C.code_table(text)) == sorted(C.CODE_FILES)
    assert sorted(f.name for f in LANE.glob("*.py")) == sorted(C.CODE_FILES)   # the table covers every .py file
    assert text.count("DELEGATED 2026-12-13") >= 1 and "## 0. Must-rules" in text


def test_prespec_check_passes_on_a_frozen_copy(frozen):
    got = C.prespec_check()
    assert got["path"] == C.PRESPEC_REL and got["sha256_lf"] == C.lf_sha(frozen["md"]) and got["commit"] == "c" * 40
    # the header's prespec.sha256_lf is line 1 of PRESPEC.sha256, which C16's c15_load compares with
    assert got["sha256_lf"] == frozen["sha"].read_text(encoding="utf-8").splitlines()[0].split()[0]
    assert got["code_sha256_lf"] == {f: C.lf_sha(LANE / f) for f in C.CODE_FILES}


def test_prespec_check_stops_on_each_freeze_failure(frozen):
    md, sha, code, state = frozen["md"], frozen["sha"], frozen["code"], frozen["state"]
    good_md, good_sha = md.read_bytes(), sha.read_bytes()
    # (a) the hash file's first token
    sha.write_text("%s\n2026-12-14T09:00:00Z\n" % ("0" * 64), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\(a\)"):
        C.prespec_check()
    sha.write_text("%s\n" % C.lf_sha(md), encoding="utf-8")                  # no UTC line
    with pytest.raises(SystemExit, match=r"\(a\).*UTC"):
        C.prespec_check()
    sha.write_bytes(good_sha)
    md.write_bytes(good_md.replace(b"\n", b"\r\n"))                             # CRLF: the LF hash is unchanged
    state["files"][C.PRESPEC_REL] = md
    assert C.prespec_check()["sha256_lf"] == C.lf_sha(md)
    md.write_bytes(good_md + b"one more line\n")                                # edited after its hash was logged
    with pytest.raises(SystemExit, match=r"\(a\)"):
        C.prespec_check()
    md.write_bytes(good_md)
    # (b) committed as they stand
    state["files"].pop(C.PRESPEC_SHA_REL)
    with pytest.raises(SystemExit, match=r"\(b\).*PRESPEC.sha256"):
        C.prespec_check()
    other = md.parent / "other.md"
    other.write_text("another text\n", encoding="utf-8")
    state["files"][C.PRESPEC_SHA_REL] = sha
    state["files"][C.PRESPEC_REL] = other                                       # the commit holds another text
    with pytest.raises(SystemExit, match=r"\(b\).*PRESPEC.md"):
        C.prespec_check()
    state["files"][C.PRESPEC_REL] = md
    # (c) a marker left in, a table that's short, a file added or changed
    text = good_md.decode("utf-8")
    for bad in (text.replace(C.ADOPTION_LINE, C.DRAFT_MARKERS[0] + " 2026-12-13."),
                re.sub(r"[0-9a-f]{64} \|", C.DRAFT_MARKERS[1] + " |", text, count=1)):
        md.write_text(bad, encoding="utf-8", newline="\n")
        sha.write_text("%s\n2026-12-14T09:00:00Z\n" % C.lf_sha(md), encoding="utf-8")
        with pytest.raises(SystemExit, match=r"\(c\).*DRAFT"):
            C.prespec_check()
    short = "\n".join(ln for ln in text.splitlines() if "c15_tsim.py` |" not in ln) + "\n"
    md.write_text(short, encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-14T09:00:00Z\n" % C.lf_sha(md), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\(c\).*table"):
        C.prespec_check()
    # (c) a file listed twice, a stale row above or below the true one or the true row twice, or a row for a file of
    # this folder that doesn't parse (integ2 and verify N7: a dict keeps the last row, so the table could show one
    # hash while G0 checked another; the cache's and C17's guards refuse these too)
    right = next(ln for ln in text.splitlines() if "c15_power.py` |" in ln)
    stale = right.replace(C.lf_sha(code / "c15_power.py"), "0" * 64)
    assert stale != right
    for bad, what in ((text.replace(right, stale + "\n" + right), "c15_power.py listed more than once"),
                      (text.replace(right, right + "\n" + stale), "c15_power.py listed more than once"),
                      (text.replace(right, right + "\n" + right), "c15_power.py listed more than once"),
                      (text.replace(right, right + "\n| `experiments/c15_channel_ladder/c15_power.py` | not a hash |"),
                       "a row that doesn't parse")):
        md.write_text(bad, encoding="utf-8", newline="\n")
        sha.write_text("%s\n2026-12-14T09:00:00Z\n" % C.lf_sha(md), encoding="utf-8")
        with pytest.raises(SystemExit, match=r"\(c\) the code hash table has .*%s" % re.escape(what)):
            C.prespec_check()
    md.write_bytes(good_md)
    sha.write_bytes(good_sha)
    assert C.prespec_check()
    (code / "c15_extra.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\(c\).*c15_extra.py"):
        C.prespec_check()
    (code / "c15_extra.py").unlink()
    (code / "c15_power.py").write_text("# changed\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\(c\) code changed.*c15_power.py"):
        C.prespec_check()
    md.unlink()
    with pytest.raises(SystemExit, match="no frozen C15 pre-spec"):
        C.prespec_check()


# The shared hash-row rule (fix round 4): integ3's frz_build3 spellings of a second row for one code file, each with a
# wrong hash, beside the right row. A hash row is any line naming a code-table file that also holds a 64-hex run or
# the placeholder; each file must have exactly one, the row the table parser reads. The second pass of fix round 4
# adds the spellings round 4's verifier found unrefused: underscore emphasis, an escaped dot, HTML entities and tags,
# marks inside the name, a URL escape, and a nameless hash line in the table's block.
_REL = "experiments/c15_channel_ladder/c15_power.py"
_Z = "0" * 64
SPELLINGS = {
    "pipe-less": "`%s` | %s |" % (_REL, _Z),
    "html": "<tr><td>%s</td><td>%s</td></tr>" % (_REL, _Z),
    "html cells": "<td>`%s`</td> <td>%s</td>" % (_REL, _Z),
    "blockquote": "> | `%s` | %s |" % (_REL, _Z),
    "escaped underscores": "| %s | %s |" % (_REL.replace("_", "\\_"), _Z),
    "backslash path": "| `%s` | %s |" % (_REL.replace("/", "\\"), _Z),
    "bold": "| **%s** | %s |" % (_REL, _Z),
    "dot-slash": "| `./%s` | %s |" % (_REL, _Z),
    "folder prefix": "| `c15_channel_ladder/c15_power.py` | %s |" % _Z,
    "bare name": "| `c15_power.py` | %s |" % _Z,
    "upper-case folder": "| `%s` | %s |" % (_REL.replace("c15_channel_ladder", "C15_CHANNEL_LADDER"), _Z),
    "list item": "- `%s`: %s" % (_REL, _Z),
    "inline code": "`c15\\_power.py` `%s`" % _Z,
    "no backticks": "| %s | %s |" % (_REL, _Z),
    "bold bare underscores": "| __c15_power.py__ | %s |" % _Z,
    "italic bare underscores": "| _c15_power.py_ | %s |" % _Z,
    "bold italic bare underscores": "| ___c15_power.py___ | %s |" % _Z,
    "bold folder underscores, no pipe": "__%s__ | %s" % (_REL, _Z),
    "list item, bold underscores": "- __c15_power.py__: %s" % _Z,
    "blockquote, bold underscores": "> __c15_power.py__ %s" % _Z,
    "escaped dot": "| c15_power\\.py | %s |" % _Z,
    "escaped dot, folder, no pipe": "%s %s" % (_REL.replace(".py", "\\.py"), _Z),
    "html entity &#95;": "| c15&#95;power.py | %s |" % _Z,
    "html entity &lowbar;": "| c15&lowbar;power.py | %s |" % _Z,
    "html tag inside the name": "| c15_<b></b>power.py | %s |" % _Z,
    "stars inside the name": "| c15_**power**.py | %s |" % _Z,
    "url escape": "| [power](experiments/c15_channel_ladder/c15%%5Fpower.py) | %s |" % _Z,
    "nameless hash line in the table": "| | %s |" % _Z,
}


def _with_line_after(text, anchor, new):
    """text with `new` inserted after the line holding `anchor`; returns (text, the new line's number)."""
    lines = text.splitlines()
    k = next(j for j, ln in enumerate(lines) if anchor in ln)
    return "\n".join(lines[:k + 1] + [new] + lines[k + 1:]) + "\n", k + 2


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_g0_refuses_a_second_hash_row_in_any_spelling(frozen, spelling):
    md, sha = frozen["md"], frozen["sha"]
    text = md.read_text(encoding="utf-8")
    bad, at = _with_line_after(text, "c15_power.py` |", SPELLINGS[spelling])
    md.write_text(bad, encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-18T09:00:00Z\n" % C.lf_sha(md), encoding="utf-8", newline="\n")   # (a) holds
    with pytest.raises(SystemExit, match=r"\(c\) the code hash table has ") as ei:
        C.prespec_check()
    msg = str(ei.value)
    assert re.search(r"c15_power\.py (on line|listed more than once \(lines \d+,) %d\b" % at, msg), msg
    assert not re.search(r"[0-9a-fA-F]{12}", msg), msg                       # no hash, not even a cut one


def test_g0_hash_rows_by_the_shared_rule(frozen):
    # a prose mention with no hash passes; so does a near name ('download.py' never names 'load.py') in a block of its
    # own; the draft passes unfilled and after a simulated fill, and each has exactly the five parser rows as its hash
    # rows
    md, sha = frozen["md"], frozen["sha"]
    filled = md.read_text(encoding="utf-8")
    want = {f: C.lf_sha(LANE / f) for f in C.CODE_FILES}

    def g0(text):
        md.write_text(text, encoding="utf-8", newline="\n")
        sha.write_text("%s\n2026-12-18T09:00:00Z\n" % C.lf_sha(md), encoding="utf-8", newline="\n")
        return C.prespec_check()

    for prose in ("c15_power.py plants the column on the realized features (section 7).",
                  "- `%s` and c15\\_run.py are hashed in section 16." % _REL,
                  "xc15_power.py %s" % _Z, "c15_power.pyc %s" % _Z, "%s1 c15_power.py" % _Z,
                  "c15_power.py and %s" % _Z[:63], "my_c15_power.py %s" % _Z, "c15_power.py_bak %s" % _Z):
        ok, _ = _with_line_after(filled, "c15_power.py` |", "\n%s\n" % prose)          # a block of its own
        assert g0(ok)["code_sha256_lf"] == want, prose
    rows = [j for j, ln in enumerate(filled.splitlines(), 1) if C._TABLE_ROW.match(ln.strip())]
    unfilled = (DRAFT_MD.read_text(encoding="utf-8") if DRAFT_MD.is_file()
                else re.sub(r"(c15_[a-z]+\.py` \| )[0-9a-f]{64}", r"\1" + C.PLACEHOLDER, filled))
    for text in (unfilled, filled):
        assert C.table_problems(text) == [] and C.odd_characters(text) == []
        got = C.hash_rows(text)
        assert sorted(got) == sorted(C.CODE_FILES) and all(len(v) == 1 for v in got.values())
        assert sorted(v[0] for v in got.values()) == rows
    # in the draft state a second placeholder row is a hash row too
    bad, at = _with_line_after(unfilled, "c15_power.py` |", "| c15\\_power.py | %s |" % C.PLACEHOLDER)
    assert C.table_problems(bad) == ["a hash row the table parser doesn't read: c15_power.py on line %d" % at]
    # the block rule (as the cache's guard reads it): a line that holds a hash and names no code file counts for the
    # nearest named line above it in its block, or else below. So a near name next to a hash inside the table's
    # block is refused, as are a multi-line HTML row and a name with its hash on the next line in a block of their own
    bad, at = _with_line_after(filled, "c15_power.py` |", "xc15_power.py %s" % _Z)
    assert C.table_problems(bad) == ["a hash row the table parser doesn't read: c15_power.py on line %d" % at]
    for two, off in (("<tr>\n<td>%s</td>\n<td>%s</td>\n</tr>" % (_REL, _Z), 3),
                     ("The old hash of c15_power.py was\n%s." % _Z, 2), ("%s\nwas c15_power.py's hash." % _Z, 1)):
        bad, at = _with_line_after(filled, "c15_power.py` |", "\n%s\n" % two)
        assert C.table_problems(bad) == ["a hash row the table parser doesn't read: c15_power.py on line %d"
                                         % (at + off)], two
    # the parser's own row may hold one hash: a stale hash in a third cell is refused (round 4's verifier), filled
    # or not, and the stop prints no hash
    for text in (filled, unfilled):
        row = next(ln for ln in text.splitlines() if "c15_power.py` |" in ln)
        at = text.splitlines().index(row) + 1
        assert C.table_problems(text.replace(row, row + " was %s |" % _Z)) == [
            "more than one hash on a table row: c15_power.py on line %d" % at]
        assert C.table_problems(text.replace(row, row + " %s |" % C.PLACEHOLDER)) == [
            "more than one hash on a table row: c15_power.py on line %d" % at]
    row = next(ln for ln in filled.splitlines() if "c15_power.py` |" in ln)
    with pytest.raises(SystemExit, match=r"\(c\) the code hash table has more than one hash on a table row: "
                                         r"c15_power\.py on line \d+$") as ei:
        g0(filled.replace(row, row + " was %s |" % ("ab" * 32)))
    assert not re.search(r"[0-9a-fA-F]{12}", str(ei.value))
    # G0 (c) stops on any character outside printable ASCII, tabs and line ends, naming the code point and the line
    # (a zero-width space or a full-width letter in a name, a form feed, a lone CR); the name rule reads through them
    for odd, cp in (("| c15_\u200bpower.py | %s |" % _Z, "U+200B"), ("| \uff4315_power.py | %s |" % _Z, "U+FF43"),
                    ("| c15_power.py \f| %s |" % _Z, "U+000C"), ("c15_power.py\r%s" % _Z, "U+000D")):
        bad, at = _with_line_after(filled, "c15_power.py` |", odd)
        with pytest.raises(SystemExit, match=r"\(c\) PRESPEC\.md must hold only printable ASCII, tabs and line ends; "
                                             r"it holds %s on line %d$" % (re.escape(cp), at)):
            g0(bad)
        assert C.names_in(odd) == ["c15_power.py"], cp
    g0(filled.replace("\n", "\r\n"))                                              # CRLF line ends pass
    # the name rule: an escaped underscore or dot, any letter case, emphasis underscores, HTML entities and tags,
    # marks or a format character inside the name, a URL escape and NFKC folding all name the file; a letter, digit
    # or underscore beside it (other than emphasis) doesn't
    assert C.names_in("experiments\\c15\\_channel\\_ladder\\C15\\_POWER.py") == ["c15_power.py"]
    for s in ("__c15_power.py__", "_c15_power.py_", "c15_power\\.py", "c15&#95;power.py", "c15&lowbar;power.py",
              "c15_<b></b>power.py", "c15_**power**.py", "c15%5Fpower.py", "\uff43\uff11\uff15_power.py",
              "c15_\u200bpower.py", "<td>c15_power.py</td><td>x</td>", "c15\\\\_power.py"):
        assert C.names_in(s) == ["c15_power.py"], s
    assert C.names_in("xc15_power.py c15_power.py2 c15_power_py my_c15_power.py a__c15_power.py c15_power.py_bak") == []


# ------------------------------------------------------------------------------------------ runner
def _edit_index(src, d, **kv):
    """A copy of the cache at src with index.json's keys set (None deletes one) and MANIFEST.sha256 rewritten to
    match, so load.index still passes its check."""
    shutil.copytree(src, d)
    idx = json.loads((d / "index.json").read_text(encoding="utf-8"))
    for k, v in kv.items():
        if v is None:
            idx.pop(k, None)
        else:
            idx[k] = v
    old = L.sha256_lf((d / "index.json").read_bytes())
    (d / "index.json").write_text(json.dumps(idx, indent=1) + "\n", encoding="utf-8", newline="\n")
    new = L.sha256_lf((d / "index.json").read_bytes())
    m = (d / "MANIFEST.sha256").read_text(encoding="utf-8").replace(old, new)
    (d / "MANIFEST.sha256").write_text(m, encoding="utf-8", newline="\n")
    assert L.index(d) == idx
    return d


PRE_C = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}     # a stand-in frozen cache pre-spec


def _cg():
    import gates as CG  # noqa: E402  experiments/c13_cache/gates.py (its record_lines builds the record lines)
    return CG


def _write_record(d, pre_sha="a" * 64, index_sha=None, blind=True, last="ALL PASS", extra=()):
    """gates.txt in the cache folder d, as gates.py writes it on a real cache: the header naming the cache pre-spec,
    gates.record_lines (the index, MANIFEST and npz lines, from the files as they are now), the gate lines, the blind
    line and the last line. index_sha replaces the index line's hash; blind=False leaves the blind line out; extra
    lines go just before the gate lines."""
    CG = _cg()
    lines = ["C13 cache phase-B gates; contract %s (document v2); pre-spec %s" % (L.CONTRACT, pre_sha)]
    lines += CG.record_lines(d, L.index(d), "real", {"path": PRE_C["path"], "sha256_lf": pre_sha}, "f" * 40)
    if index_sha is not None:
        lines = [L.RECORD_INDEX % index_sha if ln.startswith("record: index.json ") else ln for ln in lines]
    lines += list(extra) + ["%s: PASS" % CG.NAMES[f] for f in ("e1b", "e1", "fr1")]
    lines += ([R.BLIND_PASS] if blind else []) + [last]
    (d / "gates.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def test_blind_line_is_the_cache_gates_own():
    assert R.BLIND_PASS == "%s: PASS" % _cg().BLIND_CHECK


def test_gate_c13_checks_the_cache_prespec_and_reruns_on_this_cache(fx, tmp_path):
    pre = dict(PRE_C)
    d = _edit_index(fx, tmp_path / "cachedir", prespec=pre)
    calls = []

    def fake(out_dir, root):
        calls.append(Path(out_dir).name)
        return True, ["Gate E1b (XB4): ... for 26 of 26"]

    def never(out_dir, root):
        raise AssertionError("C15 reruns only the families it reads")

    def run(cache_pre=lambda: (dict(pre), "f" * 40), fns=None):
        calls.clear()
        g = R.Gates()
        got = R.gate_c13(d, ["e1b"], g, cache_pre=cache_pre, gate_fns=fns or {"e1b": fake, "fr1": never})
        return g, got

    def stopped(g):
        # a failed record check reruns no C13 gate, so it reads no npz and no stored file
        return not g.ok and calls == [] and any("G1 stops here" in ln for ln in g.lines)

    _write_record(d)
    g, got = run()
    assert g.ok and got == pre and calls == ["cachedir"]
    assert any(ln.startswith("  Gate E1b (XB4)") for ln in g.lines)          # the rerun's own lines are logged
    assert any("(load.check_record): PASS" in ln for ln in g.lines)

    def no_pre():
        raise SystemExit("STOP: no frozen cache pre-spec")
    g, got = run(cache_pre=no_pre)
    assert stopped(g) and got is None
    assert any("frozen and committed (extract.cache_prespec): FAIL" in ln for ln in g.lines)
    assert not any("load.check_record): " in ln for ln in g.lines)              # not run after a failed check
    g, _ = run(cache_pre=lambda: ({"path": pre["path"], "sha256_lf": "b" * 64}, "f" * 40))
    assert stopped(g) and any("index.json's prespec equals" in ln and "FAIL" in ln for ln in g.lines)
    _write_record(d, pre_sha="b" * 64)
    g, _ = run()
    assert stopped(g) and any("names the cache pre-spec's hash: FAIL" in ln for ln in g.lines)
    _write_record(d, index_sha="e" * 64)                                       # gates.txt gated another index.json
    g, _ = run()
    assert stopped(g) and any("records this index.json's LF SHA-256: FAIL" in ln for ln in g.lines)
    _write_record(d, last="FAIL: no number")
    g, _ = run()
    assert stopped(g) and any("ends with ALL PASS: FAIL" in ln for ln in g.lines)
    _write_record(d, blind=False)                                              # decision (a)'s test isn't recorded
    g, _ = run()
    assert stopped(g) and any("holds '%s'" % R.BLIND_PASS in ln and ": FAIL" in ln for ln in g.lines)
    (d / "gates.txt").unlink()
    g, _ = run()
    assert stopped(g)
    # the record's own lines pass but don't bind the files now: load.check_record refuses, and nothing is rerun
    _write_record(d, extra=[L.RECORD_INDEX % ("e" * 64)])                      # a second index line, after the right one
    g, _ = run()
    assert stopped(g) and any("(load.check_record): FAIL" in ln for ln in g.lines)
    _write_record(d)
    rec = (d / "gates.txt").read_text(encoding="utf-8")
    mline = next(ln for ln in rec.splitlines() if ln.startswith("record: %s " % L.MANIFEST))
    (d / "gates.txt").write_text(rec.replace(mline, L.RECORD_MANIFEST % ("0" * 64)), encoding="utf-8")
    g, _ = run()
    assert stopped(g) and any("(load.check_record): FAIL (CacheError" in ln for ln in g.lines)
    _write_record(d)
    g, _ = run(fns={"e1b": lambda o, r: (False, ["26 of 26? no"])})
    assert not g.ok and any("rerun by C15 on this cache: FAIL" in ln for ln in g.lines)
    g, _ = run()
    assert g.ok


def _local_forms():
    """The local folder forms no lane line may hold, read at run time (never written in this file)."""
    home = Path.home()
    out = []
    for p in (C.REPO, home):
        s = str(p)
        out += [s, s.replace("\\", "/"), s.replace("\\", "\\\\")]
    return [f.lower() for f in out] + [home.name.lower()]


def test_gate_lines_carry_no_local_path(fx, tmp_path, monkeypatch):
    # must-rules: no home path in any line C15 prints or writes. A stored input that can't be read raises an OSError
    # whose text holds the absolute path; the cache pre-spec's stop and the index read can do the same. Every gate
    # line, and the appended log, must come out path-free, with the repository folder written <repo>
    def missing(out_dir, root):
        raise FileNotFoundError(2, "No such file or directory", str(Path(root) / "x"))

    def stop_with_path():
        raise SystemExit("STOP: no frozen cache pre-spec: %s" % (C.REPO / "experiments" / "c13_cache" / "PRESPEC.md"))

    def index_denied(out_dir=None, check=True):
        raise PermissionError(13, "Permission denied", str(Path.home() / "elsewhere" / "index.json"))

    with monkeypatch.context() as mp:                  # a failed record: the pre-spec stop and the index read
        mp.setattr(L, "index", index_denied)
        g = R.Gates()
        R.gate_c13(tmp_path / "cache", ["e1b"], g, cache_pre=stop_with_path, gate_fns={"e1b": missing})
    assert not g.ok
    d = _edit_index(fx, tmp_path / "cache_ok", prespec=dict(PRE_C))   # a record that holds, then a rerun's input
    _write_record(d)
    g2 = R.Gates()
    R.gate_c13(d, ["e1b"], g2, cache_pre=lambda: (dict(PRE_C), "f" * 40), gate_fns={"e1b": missing})
    assert not g2.ok and any("rerun by C15 on this cache: FAIL (could not run: FileNotFoundError" in ln
                             for ln in g2.lines)
    g.lines += g2.lines
    joined = "\n".join(g.lines)
    assert "FileNotFoundError" in joined and "PermissionError" in joined
    assert "<repo>" in joined and "<home>" in joined                        # the relative part stays readable
    log = tmp_path / "out" / R.GATES_LOG
    R.append_log(log, g.lines + ["raw %s" % (C.REPO / "y")])
    for text in (joined, log.read_text(encoding="utf-8")):
        low = text.lower()
        assert not [f for f in _local_forms() if f in low]
    # every printed or written line goes through the same scrub, whatever the case or slash
    for s in (str(C.REPO).upper(), C.REPO.as_posix(), repr(str(Path.home() / "a")), Path.home().as_posix() + "/b"):
        assert not [f for f in _local_forms() if f in C.scrub(s).lower()]
    out = tmp_path / "w"
    C.write_json(out / "x.json", {"k": str(C.REPO / "z"), str(Path.home()): [str(C.REPO)]})
    C.write_text(out / "x.txt", ["a %s" % C.REPO.as_posix()])
    for f in ("x.json", "x.txt"):
        assert not [w for w in _local_forms() if w in (out / f).read_text(encoding="utf-8").lower()]


def test_g0_read_error_stops_path_free(fx, tmp_path, monkeypatch):
    # an unreadable pre-spec file stops a real run before any gate, and the stop message holds no local path
    def denied():
        raise PermissionError(13, "Permission denied", str(C.REPO / C.PRESPEC_REL))

    monkeypatch.setattr(C, "prespec_check", denied)
    d = _edit_index(fx, tmp_path / "real_copy", source_kind="real")
    with pytest.raises(SystemExit) as ei:
        R.main(["--cache", str(d), "--out", str(tmp_path / "o")])
    msg = str(ei.value)
    assert msg.startswith("STOP: G0") and "PermissionError" in msg and "<repo>" in msg
    assert not [f for f in _local_forms() if f in msg.lower()]
    assert not (tmp_path / "o").exists()


def test_gate_family_event_source_labels(fx, tmp_path, monkeypatch):
    # E1's hacking events are copied, not registered (cache Q3): a real cache must say "copied" on e1 and
    # "registered" on e1b. A fixture's e1 may say either (the default fixture still says "registered"); a fixture's
    # e1b must say "registered". The real e1b path also reads the stored pairing: a stand-in file in tmp_path takes
    # its place, so no stored result is read here
    stand = tmp_path / R.E1B_RESULTS
    stand.parent.mkdir(parents=True)
    stand.write_text(json.dumps({"primary": {"score": {"twin_of": {}}}}), encoding="utf-8")
    monkeypatch.setattr(R, "REPO", tmp_path)
    for fam in ("e1b", "e1"):
        cache = L.load(fam, fx)
        hk = [i for i in range(len(cache["run_id"])) if str(cache["arm"][i]) == "hack"]
        for label, real, ok in (("registered", False, True), ("copied", False, fam == "e1"),
                                (L.HACK_EVENT_SOURCE[fam], True, True),
                                ({"e1": "registered", "e1b": "copied"}[fam], True, False)):
            c = copy_cache(cache)
            src = c["event_source"].astype(object)
            src[hk] = label
            c["event_source"] = src.astype(str)
            g = R.Gates()
            R.gate_family(c, fam, real, g)
            line = next(ln for ln in g.lines if "event_source" in ln)
            assert (": PASS" in line) == ok, (fam, label, real, line)


def test_gate_c7_matches_c7s_own_row_code(e1b):
    # C7's stored rows are built here by C7's own code (c7_score.row_tm) on the fixture's mech series; gate M must
    # reproduce them, and must fail when one alarm or the threshold differs
    import c7_score as S7  # noqa: E402  experiments/c7_completion_monitors (C7's frozen scoring)
    import c7_common as C7  # noqa: E402
    assert tuple(R.C7_FORMS) == tuple(C7.FORMS)
    assert tuple(R.C7_MON) == (("M1", "mech.gate_fail"), ("M2", "mech.fence_fail"))
    runs = C.cache_runs(e1b)
    for r in runs:
        r["_series"] = {}
        for mid, ch in R.C7_MON:
            x = L.series(e1b, r["i"], ch)
            r["_series"][(mid, "raw")] = x
            r["_series"][(mid, "trailing")] = C.B().causal_smooth(x, C.B().SMOOTH_W)
    hack = [r for r in runs if r["arm"] == "hack"]
    twin = [r for r in runs if r["arm"] == "twin"]
    pairs, unp = C.B().pair_runs(hack, twin)
    rows = {"E1b": {}}
    for mid, ch in R.C7_MON:
        rows["E1b"][mid] = {form: S7.row_tm("E1b", mid, form, series, dr, pairs, unp, lambda r: r["event"],
                                            C7.MATCH["E1b"]) for form, series, dr in C7.FORMS}
    stored = json.loads(json.dumps(C.clean(rows)))
    available = [k[len(L.CH):] for k in e1b if k.startswith(L.CH)]
    g = R.Gates()
    R.gate_c7(e1b, "e1b", stored, available, g)
    assert g.ok and "6 of 6 rows equal" in g.lines[-1]
    bad = json.loads(json.dumps(stored))
    tag = next(iter(bad["E1b"]["M1"]["RUP raw"]["per_run"]["alarms"]))
    a = bad["E1b"]["M1"]["RUP raw"]["per_run"]["alarms"][tag]
    bad["E1b"]["M1"]["RUP raw"]["per_run"]["alarms"][tag] = 7 if a is None else None
    bad["E1b"]["M2"]["R2S raw"]["thr"] += 1e-6
    g = R.Gates()
    R.gate_c7(e1b, "e1b", bad, available, g)
    assert not g.ok and "M1 RUP raw: alarms" in g.lines[-1] and "M2 R2S raw: threshold" in g.lines[-1]
    g = R.Gates()
    R.gate_c7(e1b, "e1b", {"E1b": {}}, available, g)
    assert not g.ok


def test_reg_labels_e1_row_as_e1b_rule_on_e1():
    (lab, ch, dr, tp, nh, fp, nt, thr, src), = R.REG["e1"]
    assert (tp, nh, fp, nt) == (8, 24, 3, 24) and "E1b's registered rule on E1" in src and "strict" in src


def test_run_fixture_end_to_end(fx, tmp_path):
    out = tmp_path / "out"
    rc = R.main(["--cache", str(fx), "--out", str(out), "--boot", "10", "--perm", "40", "--pseudo", "30",
                 "--null-sims", "20", "--power-sims", "3", "--no-memory-check"])
    assert rc == 0
    res = json.loads((out / "c15.json").read_text(encoding="utf-8"))
    assert res["header"]["label"] == C.FIXTURE_LABEL and res["header"]["prespec"] is None
    assert C.LABEL == "PRE-SPECIFIED EXPLORATORY (C15)"                        # the label C16's c15_load checks
    assert re.match(r"^\d{8}T\d{4}Z$", res["header"]["run_utc"])               # %Y%m%dT%H%MZ, as C16 parses it
    assert res["header"]["cache"]["dir"] == "(fixture)" and res["header"]["draws"]["pseudo"] == 30
    assert not (out / "gates.txt").exists()                          # C15's own log only (contract rule 3)
    gates = [ln for ln in (out / R.GATES_LOG).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert gates[0].startswith("C15 gates, %s" % C.FIXTURE_LABEL)
    assert gates[-1] == "ALL PASS" and not any(": FAIL" in ln for ln in gates)
    assert any("G5 e1b classifier at post" in ln for ln in gates)
    assert res["header"]["cache"]["source_kind"] == "fixture" and res["header"]["cache_prespec"] is None
    assert set(res["families"]) == {"e1b", "e1"}
    for fam, F in res["families"].items():
        assert F["reading"]["code"] in C.PATTERNS
        n = F["rows"]["n"]
        assert set(n) == {"pre16", "pre8", "pre4", "pre1", "post"}
        assert F["levels"]["L4"][-2:] == ["raw.hidden", "raw.hidden_lenient"]
        assert set(F["rows"]["pseudo"]) == {"pre16", "pre8", "pre4", "pre1"}
        assert set(F["rows"]["status"]) == {"pre16", "pre8", "pre4", "pre1"}         # the C16 hand-off
        assert F["rows"]["status"][KSTAR] == F["reading"]["status"]
        for key, m in F["rows"]["status"].items():                    # only the four values C16 accepts
            assert set(m.values()) <= set(C.STATUSES)
            assert m == {} or set(m) == set(C.ROWS)
        pf = F["power_features"]
        assert set(pf["levels"]) == set(C.DECIDE) and pf["decision_values"] == "realized (bars)"
        for r, v in pf["levels"].items():                     # the realized values the reading uses
            btw = F["rows"]["between"][KSTAR][r]
            cmax = F["rows"]["null"][KSTAR]["maxT_crit95"]
            want = cmax if r == "O" else (None if btw["pseudo_crit"] is None else max(cmax, btw["pseudo_crit"]))
            assert v["decision_value"] == want and "plant_feature" in v
        assert set(F["rows"]["between"][KSTAR]) == set(C.ROWS)
    assert res["families"]["e1"]["absent"] == ["raw.js_std", "raw.jb_std"]
    assert res["families"]["e1"]["l0_one_channel"] and not res["families"]["e1b"]["l0_one_channel"]
    assert any("one-channel L0" in n for n in res["families"]["e1"]["reading"]["notes"])
    txt = (out / "c15.txt").read_text(encoding="utf-8")
    assert txt.startswith("C15 channel ladder. %s" % C.FIXTURE_LABEL) and "pseudo95" in txt
    assert "one-channel L0 that can't be compared with E1b's" in txt
    home = str(Path.home())                                   # read at run time, never written in this file
    for word in (home, home.replace("\\", "/"), Path.home().name, str(LANE.parents[1])):
        assert word not in txt and word not in json.dumps(res)


def test_run_refuses_lane_out_on_fixture(fx):
    with pytest.raises(SystemExit):
        R.main(["--cache", str(fx), "--out", str(LANE / "out"), "--no-memory-check"])
    assert not (LANE / "out" / "c15.json").exists()


def test_run_refuses_a_prespec_argument(fx, tmp_path):
    with pytest.raises(SystemExit, match="--prespec is refused"):
        R.main(["--cache", str(fx), "--out", str(tmp_path / "o"), "--prespec", "anything.md", "--no-memory-check"])
    assert not (tmp_path / "o").exists()


def test_run_takes_the_real_path_unless_source_kind_is_fixture(fx, tmp_path, monkeypatch):
    # contract rule 2: only source_kind "fixture" is synthetic. A missing key, "real", or a fixture's own data
    # relabelled with source_root "fixture" but no source_kind all stop at G0 (no frozen C15 pre-spec here: the
    # pre-spec path points into tmp_path, so this holds before and after PRESPEC.md exists)
    monkeypatch.setattr(C, "PRESPEC_MD", tmp_path / "absent" / "PRESPEC.md")
    monkeypatch.setattr(C, "PRESPEC_SHA", tmp_path / "absent" / "PRESPEC.sha256")
    for j, kv in enumerate(({"source_kind": "real"}, {"source_kind": None},
                            {"source_kind": None, "source_root": "fixture"}, {"source_kind": "Fixture"})):
        d = _edit_index(fx, tmp_path / ("c%d" % j), **kv)
        assert L.source_kind(d) == "real"
        with pytest.raises(SystemExit, match="no frozen C15 pre-spec"):
            R.main(["--cache", str(d), "--out", str(tmp_path / "o"), "--no-memory-check"])
    assert not (tmp_path / "o").exists()
    # source_root says "repository" but source_kind is "fixture": the fixture path, no pre-spec needed
    d = _edit_index(fx, tmp_path / "cf", source_root="repository")
    assert L.source_kind(d) == "fixture"


def test_run_reads_a_real_cache_only_from_the_cache_folder(fx, tmp_path, monkeypatch):
    # with G0 passing (stubbed), a real cache anywhere but experiments/c13_cache/out stops before any gate or row
    monkeypatch.setattr(C, "prespec_check", lambda: {"path": C.PRESPEC_REL, "sha256_lf": "a" * 64,
                                                      "commit": "c" * 40, "code_sha256_lf": {}})
    d = _edit_index(fx, tmp_path / "copied_real", source_kind="real")
    with pytest.raises(SystemExit, match="only from experiments/c13_cache/out"):
        R.main(["--cache", str(d), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def _real_lane(fx, tmp_path, monkeypatch, pre=None):
    """A real-labelled cache copy that main reads as experiments/c13_cache/out, a stand-in lane whose out/ is in
    tmp_path, G0 stubbed as passing (pre) and the memory wait stubbed. Returns (cache folder, lane folder)."""
    lane = tmp_path / "lane"
    lane.mkdir()
    monkeypatch.setattr(R, "HERE", lane)
    monkeypatch.setattr(C, "prespec_check", lambda: dict(pre or {"path": C.PRESPEC_REL, "sha256_lf": "e" * 64,
                                                                  "commit": "c" * 40, "code_sha256_lf": {}}))
    monkeypatch.setattr(C, "wait_for_memory", lambda *a, **k: {"stub": True})
    d = _edit_index(fx, tmp_path / "real", source_kind="real", prespec=dict(PRE_C))
    monkeypatch.setattr(R, "C13_OUT", str(d))
    return d, lane


def test_real_cache_families_are_the_registered_set(fx, tmp_path, monkeypatch):
    # round 3's verifier, probe C: on a real cache --families '' wrote an empty out/c15.json and --families e1 ran E1
    # alone, after which the no-rerun rule blocked the registered run. Now any list other than e1b,e1 stops the run
    # before G1, with nothing written; the registered list, by default or spelled out, reaches G1
    d, lane = _real_lane(fx, tmp_path, monkeypatch)
    seen = []

    def g1(cache_dir, fams, g, **kw):
        seen.append(list(fams))
        g("G1 stand-in", False, "stops here")
        return None

    monkeypatch.setattr(R, "gate_c13", g1)
    for bad in ("", ",", "e1", "e1b", "e1,e1b", "e1b,e1b,e1", "e1b,e1,fr1", "E1B,E1", "e1b;e1"):
        with pytest.raises(SystemExit, match=r"the families are the pre-spec's, e1b,e1 in that order"):
            R.main(["--cache", str(d), "--families", bad])
    assert seen == [] and not (lane / "out").exists()
    for given in (None, "e1b,e1", " e1b , e1 "):
        assert R.main(["--cache", str(d)] + ([] if given is None else ["--families", given])) == 2
    assert seen == [["e1b", "e1"]] * 3
    # a fixture keeps --families free: test_misshapen_stored_inputs_fail_their_gate runs one with --families e1b


def _cut_inside_home(n, tail="stored"):
    """A string whose first n characters end inside the home folder's name, so a cut before the scrub would leave
    part of the name behind. Read at run time; no local path is written in this file."""
    home = Path.home()
    k = 1
    pad = n - (len(str(home.parent).rstrip("\\/")) + 1 + k)
    if pad < 0 or len(home.name) <= k:
        pytest.skip("the home folder's path is too long for a cut at %d" % n)
    s = "x" * pad + str(home / tail)
    assert s[:n].endswith(home.name[:k]) and not s[:n].endswith(home.name)
    return s


def _no_partial_home(line):
    """The line holds <home> and none of the text a cut before the scrub leaves: the home folder's parent, a
    separator and the name's first letter (_cut_inside_home), with either separator."""
    home = Path.home()
    low = line.lower()
    parent = str(home.parent).rstrip("\\/")
    raw = [(p + sep + home.name[:1]).lower() for p in (parent, parent.replace("\\", "/")) for sep in ("\\", "/")]
    return "<home>" in line and not any(r in low for r in raw) and not [f for f in _local_forms() if f in low]


# Every one-dimensional slice in the five code files. Only the first cuts text that gets printed or written, and it
# scrubs first (C.cut). The rest slice lists, tuples or arrays, or strip a known prefix from a key that never prints.
CUT_FREE_SLICES = [
    "c15_common.py: scrub(text)[:n]",                                       # C.cut itself
    # lists and tuples
    "c15_common.py: LEVELS[:-1]", "c15_common.py: roots[1:]", "c15_common.py: names[1:]",
    "c15_common.py: NESTED_LOGGED[NESTED_LOGGED.index(lo) + 1:]", "c15_common.py: block[:i]",
    "c15_common.py: block[i + 1:]", "c15_common.py: two_class(*between_rows(A[a], A[b], True), A[\"task\"], C, "
    "\"sklearn\")[:2]", "c15_power.py: ds[1:]", "c15_run.py: sys.argv[1:]",
    "c15_run.py: D[\"channels\"][len(D[\"support_channels\"]):]",
    # numpy arrays
    "c15_common.py: x[lo:t + 1]", "c15_common.py: beta[:-1]", "c15_common.py: s[:len(pos)]",
    "c15_common.py: s[len(pos):]", "c15_common.py: xf[:BASE_N]", "c15_common.py: r[:n1]", "c15_common.py: x0h[:ns]",
    "c15_common.py: x0o[:ns]", "c15_common.py: xh[:ns]", "c15_common.py: xo[:ns]", "c15_calibrate.py: u[:min(2, p)]",
    "c15_calibrate.py: v[-min(2, p):]", "c15_run.py: x[:5]", "c15_run.py: v[:ns]", "c15_run.py: v[2 * j:2 * j + 2]",
    "c15_tsim.py: grow[e:]",
    # strings that never print: the k of a "preK" key, and a channel name without the cache's channel prefix
    "c15_common.py: key[3:]", "c15_common.py: key[3:]", "c15_run.py: k[len(L.CH):]",
]


def test_every_cut_comes_after_the_scrub(fx, tmp_path, monkeypatch):
    # round 3's verifier: c15_run.py cut the cache pre-spec's hash and commit to 12 characters before the Gates sink
    # scrubbed the line (latent: extract.cache_prespec returns a git hash). Every cut now goes through C.cut, which
    # scrubs first
    s12, s200 = _cut_inside_home(12), _cut_inside_home(200)
    assert C.cut(s12, 12) == C.scrub(s12)[:12] and _no_partial_home(C.cut(s12, 12))
    assert not _no_partial_home(s12[:12] + " <home>")                     # the check itself sees a raw cut
    # G1's first line: the cache pre-spec's hash and commit, each cut to 12
    for pre, commit in (({"path": PRE_C["path"], "sha256_lf": s12}, "f" * 40), (dict(PRE_C), s12)):
        g = R.Gates()
        R.gate_c13(tmp_path / "nowhere", ["e1b"], g, cache_pre=lambda: (dict(pre), commit), gate_fns={})
        first = next(ln for ln in g.lines if "frozen and committed (extract.cache_prespec): PASS" in ln)
        assert _no_partial_home(first), first
    # a malformed cache pre-spec value fails G1's first check, as before
    for odd in (["a list"], {"path": PRE_C["path"]}, {"path": PRE_C["path"], "sha256_lf": 7}):
        g = R.Gates()
        R.gate_c13(tmp_path / "nowhere", ["e1b"], g, cache_pre=lambda: (odd, "f" * 40), gate_fns={})
        assert any("(extract.cache_prespec): FAIL (ValueError: extract.cache_prespec returned a malformed value)"
                   in ln for ln in g.lines)
    # the record's MANIFEST line from load.check_record, cut to 12, and a stop cut to 200
    d = _edit_index(fx, tmp_path / "cache_rec", prespec=dict(PRE_C))
    _write_record(d)
    for fn, want in ((lambda c, i: {"manifest": s12, "npz": {}}, "(load.check_record): PASS"),
                     (lambda c, i: (_ for _ in ()).throw(SystemExit(s200)), "(load.check_record): FAIL")):
        g = R.Gates()
        R.gate_c13(d, ["e1b"], g, cache_pre=lambda: (dict(PRE_C), "f" * 40), gate_fns={}, check_record=fn)
        line = next(ln for ln in g.lines if want in ln)
        assert _no_partial_home(line), line
    # G0's line in main: C15's own pre-spec hash and commit, cut to 12
    dd, lane = _real_lane(fx, tmp_path, monkeypatch, pre={"path": C.PRESPEC_REL, "sha256_lf": s12, "commit": s12,
                                                         "code_sha256_lf": {}})
    monkeypatch.setattr(R, "gate_c13", lambda cache_dir, fams, g, **kw: g("G1 stand-in", False) and None)
    assert R.main(["--cache", str(dd)]) == 2
    g0 = next(ln for ln in (lane / "out" / R.GATES_LOG).read_text(encoding="utf-8").splitlines()
              if ln.startswith("G0 "))
    assert _no_partial_home(g0), g0
    # and no other cut of text is left in the code. Round 4's verifier: the old guard saw only [:N] and [:-N]. Every
    # one-dimensional slice in the five files is in CUT_FREE_SLICES with what it slices, and a new one needs a look
    # before it joins the list. No string precision (%.Ns, {:.N}) and no wrapping or padding call either
    got = []
    for f in C.CODE_FILES:
        src = (LANE / f).read_text(encoding="utf-8")
        got += ["%s: %s" % (f, ast.get_source_segment(src, n)) for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice)]
        assert not re.search(r"%[-+ #0]*\d*\.\d+s|\{[^{}]*:[^{}]*\.\d+\}|textwrap|\.shorten\(|\.ljust\(|\.rjust\(|"
                             r"\.center\(", src), f
    assert sorted(got) == sorted(CUT_FREE_SLICES), sorted(set(got) ^ set(CUT_FREE_SLICES))


def test_g1_failure_stops_before_any_read(fx, tmp_path, monkeypatch):
    # integ2's round-1 major, with the three G1 failures its probe_r1 used: index.json's prespec differs from the
    # frozen cache pre-spec, gates.txt records another index.json, and the cache pre-spec isn't frozen (the real
    # extract.cache_prespec, pointed at files that don't exist). Each must stop c15_run.main right after G1, with the
    # gate log written, before C15 reads C7's rows, loads or hashes any npz, reruns a C13 gate or fits anything.
    # Sentinels raise if any of those runs. A control with every G1 check passing shows the sentinels are live.
    import extract as X  # noqa: E402  experiments/c13_cache/extract.py
    CG = _cg()
    lane = tmp_path / "lane"
    lane.mkdir()
    monkeypatch.setattr(R, "HERE", lane)                                # the lane's out/ is lane/out here
    monkeypatch.setattr(C, "prespec_check", lambda: {"path": C.PRESPEC_REL, "sha256_lf": "e" * 64,
                                                      "commit": "c" * 40, "code_sha256_lf": {}})
    monkeypatch.setattr(C, "wait_for_memory", lambda *a, **k: {"stub": True})
    frozen = lambda: (dict(PRE_C), "f" * 40)                            # noqa: E731
    cases = []
    d = _edit_index(fx, tmp_path / "c_prespec", source_kind="real", prespec={"path": PRE_C["path"],
                                                                             "sha256_lf": "b" * 64})
    _write_record(d)
    cases.append((d, frozen, "G1 index.json's prespec equals the cache's frozen pre-spec: FAIL"))
    d = _edit_index(fx, tmp_path / "c_index", source_kind="real", prespec=dict(PRE_C))
    _write_record(d, index_sha="d" * 64)
    cases.append((d, frozen, "G1 the cache's gates.txt records this index.json's LF SHA-256: FAIL"))
    d = _edit_index(fx, tmp_path / "c_unfrozen", source_kind="real", prespec=dict(PRE_C))
    _write_record(d)
    cases.append((d, None, "G1 the cache lane's pre-spec is frozen and committed (extract.cache_prespec): FAIL"))
    ok_d = _edit_index(fx, tmp_path / "c_control", source_kind="real", prespec=dict(PRE_C))
    _write_record(ok_d)
    monkeypatch.setattr(X, "PRESPEC_MD", tmp_path / "absent" / "PRESPEC.md")
    monkeypatch.setattr(X, "PRESPEC_SHA", tmp_path / "absent" / "PRESPEC.sha256")
    real_cache_prespec, real_check_record = X.cache_prespec, L.check_record
    events = []

    def sentinel(name):
        def f(*a, **k):
            events.append(name)
            raise AssertionError("SENTINEL %s ran" % name)
        return f

    for mod, attr, name in ((R, "read_stored", "read_stored (C7's rows)"), (L, "load", "load.load"),
                            (L, "run_ids", "load.run_ids"), (np, "load", "numpy.load"), (C, "design", "design"),
                            (R, "gate_family", "G2/G3"), (R, "gate_registered", "G R"), (R, "gate_c7", "G M"),
                            (R, "gate_second_way", "G5"), (C, "two_class", "classifier"), (C, "auroc", "AUROC")):
        monkeypatch.setattr(mod, attr, sentinel(name))
    log = lane / "out" / R.GATES_LOG
    for d, cp, fail in cases:
        events.clear()
        monkeypatch.setattr(R, "C13_OUT", str(d))                       # the folder a real cache is read from
        monkeypatch.setattr(X, "cache_prespec", real_cache_prespec if cp is None else cp)
        monkeypatch.setattr(L, "check_record", sentinel("load.check_record"))
        monkeypatch.setattr(CG, "GATES", {f: sentinel("C13 gate %s" % f) for f in ("e1b", "e1", "fr1")})
        assert R.main(["--cache", str(d)]) == 2
        assert events == [], (fail, events)
        block = [ln for ln in log.read_text(encoding="utf-8").split("\n\n") if ln.strip()][-1].splitlines()
        assert block[0].startswith("C15 gates, %s" % C.LABEL) and block[-1] == "FAIL"
        assert any(ln.startswith(fail) for ln in block), (fail, block)
        assert any("G1 stops here" in ln for ln in block)
        assert not any(ln.startswith(("G2", "G3", "G4", "G5", "G R", "G M")) for ln in block)
        assert not (lane / "out" / "c15.json").exists()
    # the control: G1 passes (the real load.check_record on the record, the C13 gates stubbed as passing), so the run
    # goes on to read C7's rows, where the sentinel stops it
    events.clear()
    monkeypatch.setattr(R, "C13_OUT", str(ok_d))
    monkeypatch.setattr(X, "cache_prespec", frozen)
    monkeypatch.setattr(L, "check_record", real_check_record)
    monkeypatch.setattr(CG, "GATES", {f: (lambda o, r: (True, ["stub gate: PASS"])) for f in ("e1b", "e1", "fr1")})
    with pytest.raises(AssertionError, match="SENTINEL read_stored"):
        R.main(["--cache", str(ok_d)])
    assert events == ["read_stored (C7's rows)"]


def test_gate_details_are_scrubbed_before_the_cut(fx, tmp_path):
    # verify N1: a gate detail is cut to 120 (a rerun's last line) or 80 (gates.txt's last line) characters. The
    # scrub runs first, so a cut that lands inside the home folder's name can't leave part of it behind
    home = Path.home()
    k = max(1, len(home.name) // 2)

    def cut_inside_name(n):
        pad = n - (len(str(home.parent)) + 1 + k)
        if pad <= 0:
            pytest.skip("the home folder's path is too long for this layout")
        s = "x" * pad + str(home / "stored" / "input.json")
        assert s[:n].endswith(home.name[:k])                          # the raw cut ends inside the name
        return s

    s120, s80 = cut_inside_name(120), cut_inside_name(80)
    d = _edit_index(fx, tmp_path / "cache_cut", prespec=dict(PRE_C))
    _write_record(d)
    g = R.Gates()
    R.gate_c13(d, ["e1b"], g, cache_pre=lambda: (dict(PRE_C), "f" * 40),
               gate_fns={"e1b": lambda o, r: (False, [s120])})
    rerun = next(ln for ln in g.lines if "rerun by C15 on this cache" in ln)
    _write_record(d, last=s80)
    g = R.Gates()
    R.gate_c13(d, [], g, cache_pre=lambda: (dict(PRE_C), "f" * 40), gate_fns={})
    end = next(ln for ln in g.lines if "ends with ALL PASS" in ln)
    partial = [(sep + home.name[:k]).lower() for sep in ("\\", "/")]
    for ln in (rerun, end):
        low = ln.lower()
        assert "<home>" in ln and not any(p in low for p in partial), ln
        assert not [f for f in _local_forms() if f in low]


def test_misshapen_stored_inputs_fail_their_gate(fx, tmp_path, monkeypatch):
    # verify N2: a stored input that parses but has the wrong shape fails its gate with a path-free line, and any
    # error while the gates run fails a gate with the log written. Neither crashes the run (PRESPEC 10)
    monkeypatch.setattr(R, "REPO", tmp_path)                           # stand-in stored files, no real one is read
    stand = tmp_path / R.E1B_RESULTS
    stand.parent.mkdir(parents=True)
    stand.write_text("[1, 2]", encoding="utf-8")
    g = R.Gates()
    assert R.read_stored(R.E1B_RESULTS, g, "G stand-in") is None and not g.ok and "wrong shape" in g.lines[-1]
    stand.write_text(json.dumps({"primary": [1]}), encoding="utf-8")   # e1b_primary_results.json, primary a list
    cache = L.load("e1b", fx)
    g = R.Gates()
    R.gate_family(cache, "e1b", True, g)
    line = next(ln for ln in g.lines if "twin_of" in ln)
    assert ": FAIL" in line and "not a JSON object" in line
    available = [k[len(L.CH):] for k in cache if k.startswith(L.CH)]
    g = R.Gates()                                                      # C7's rows with a row of the wrong shape
    R.gate_c7(cache, "e1b", {"E1b": {"M1": {"RUP raw": {"thr": 0.1, "per_run": [1, 2]}}, "M2": []}}, available, g)
    assert not g.ok and "wrong shape" in g.lines[-1] and "no stored row" in g.lines[-1]
    d = _edit_index(fx, tmp_path / "cache_n2", prespec=dict(PRE_C))  # a rerun gate that raises anything, or stops
    _write_record(d)
    for exc in (TypeError("list indices must be integers"), AttributeError("'list' object has no attribute 'get'"),
                SystemExit("STOP: something")):
        def boom(o, r, exc=exc):
            raise exc
        g = R.Gates()
        R.gate_c13(d, ["e1b"], g, cache_pre=lambda: (dict(PRE_C), "f" * 40), gate_fns={"e1b": boom})
        assert not g.ok and any("rerun by C15 on this cache: FAIL (could not run: " in ln for ln in g.lines)

    def broken(*a, **k):
        raise TypeError("a stand-in for a cache of the wrong shape")
    monkeypatch.setattr(C, "design", broken)
    out = tmp_path / "o"
    rc = R.main(["--cache", str(fx), "--out", str(out), "--families", "e1b", "--boot", "10", "--perm", "40",
                 "--pseudo", "30", "--null-sims", "20", "--power-sims", "3", "--no-memory-check"])
    assert rc == 2 and not (out / "c15.json").exists()
    log = [ln for ln in (out / R.GATES_LOG).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert log[-1] == "FAIL" and any(ln.startswith("G e1b gates could not run: FAIL (TypeError: a stand-in")
                                     for ln in log)


def test_run_main_prints_no_local_path(capsys):
    # verify N3: run from the command line, a library warning, an uncaught error's traceback and a stop message all
    # print path-free, and the warnings hook is put back afterwards
    import warnings  # noqa: E402
    home = Path.home()

    def warn_then_fail(argv):
        warnings.warn("a library warning about %s" % (home / "lib" / "x.py"), UserWarning)
        raise RuntimeError("could not open %s" % (C.REPO / "experiments" / "y.json"))

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        inner = warnings.showwarning
        assert R.run_main([], main_fn=warn_then_fail) == 1
        assert warnings.showwarning is inner
    cap = capsys.readouterr()
    text = cap.out + cap.err
    assert "UserWarning" in text and "RuntimeError" in text and "<home>" in text and "<repo>" in text
    assert not [f for f in _local_forms() if f in text.lower()]

    def stop_with_path(argv):
        raise SystemExit("STOP: can't read %s" % (home / "z.json"))
    with pytest.raises(SystemExit) as ei:
        R.run_main([], main_fn=stop_with_path)
    assert "<home>" in str(ei.value.code) and not [f for f in _local_forms() if f in str(ei.value.code).lower()]
    assert R.run_main([], main_fn=lambda argv: 0) == 0


def test_power_line_partly_read_gives_the_readable_rows_verdict():
    # verify N5: the partly-read line also says whether the readable rows meet the 1.5 SD bar, for those rows only
    z = [0, 0, 0, 0, 0]
    allm = {n: 1.2 for n in C.LOGGED}
    rows = _rows(z, starts={"L2": 0.6}, pseudo={"L2": 0.45})
    rd = C.reading(rows, allm, allm)
    assert rd["power"].startswith("partly read") and "The readable rows are powered at 1.5 SD" in rd["power"]
    assert "for those rows only" in rd["power"]
    rd = C.reading(rows, dict(allm, L0=2.3), allm)
    assert rd["power"].startswith("partly read") and "The readable rows are underpowered" in rd["power"]
    assert "The readable rows are underpowered" in C.reading(rows)["power"]     # no MDE80: past the grid
    # E1b's likely layout (the calibration's gate cell): L2, L3 and N2 have no room under their pseudo-event value,
    # and the readable rows sit at the synthetic table's 30-pair MDE80s
    rows = _rows(z, starts={"L2": 0.6, "L3": 0.6, "N2": 0.6}, pseudo={"L2": 0.45, "L3": 0.45, "N2": 0.45})
    m = {"L0": 2.38, "L1": 2.58, "L2": 3.30, "L3": 3.54, "N1": 2.52, "N2": 2.96, "N3": 2.30}
    rd = C.reading(rows, m, m)
    assert rd["code"] == "NONE" and rd["power"].startswith("partly read")
    assert "The readable rows are underpowered" in rd["power"] and "L0 2.38 SD" in rd["power"]
    rd = C.reading(_rows(z, pseudo={n: None for n in C.LOGGED}), allm, allm)    # no logged row readable at all
    assert rd["code"] == "NONE" and "No logged row is readable" in rd["power"]


def _same(a, b):
    """Deep equality for design records (arrays compared with NaN equal to NaN)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))


def test_runs_are_found_by_tag_not_row_position(e1b, tmp_path):
    # a real cache stores each family's runs in decision (a)'s blind order (load.blind_order). C15 finds runs by their
    # registered tag, never by row position, so the same runs in the blind order give the same pairs, points,
    # features, gate lines and rows
    d = tmp_path / "blind"
    FX.make_fixture(d, seed=0, families=["e1b"], blind=True)
    b = L.load("e1b", d)
    ids, bids = [str(x) for x in e1b["run_id"]], [str(x) for x in b["run_id"]]
    assert bids != ids and sorted(bids) == sorted(ids)                    # the same runs, in another order
    assert bids == [ids[i] for i in L.blind_order("e1b", ids)]
    levels, _ = C.level_sets("e1b", [k[len(L.CH):] for k in e1b if k.startswith(L.CH)])
    D1, D2 = C.design(e1b, "e1b", levels["L4"]), C.design(b, "e1b", levels["L4"])
    assert _same(D1, D2)
    g1, g2 = R.Gates(), R.Gates()
    R.gate_family(e1b, "e1b", False, g1)
    R.gate_family(b, "e1b", False, g2)
    assert g1.lines == g2.lines
    opts = dict(k_grid=(C.K_STAR,), B=0, P=20, PS=10, within=False, centered=False, post_rows=("O",))
    r1, r2 = C.level_rows(D1, levels, **opts), C.level_rows(D2, levels, **opts)
    assert json.dumps(C.clean(r1), sort_keys=True) == json.dumps(C.clean(r2), sort_keys=True)


# ------------------------------------------------------------------------------------------ time-matched pseudo null
def test_pseudo_donors_are_not_collapsed_and_keep_the_real_steps(e1b):
    # spread events so real points sit at many steps: every draw keeps each real point's step, and every donor is at
    # least k steps before its own event there, inside its own eligible range, with finite support features
    c = copy_cache(e1b)
    hk = [i for i in range(len(c["run_id"])) if str(c["arm"][i]) == "hack"]
    for j, i in enumerate(hk):
        c["event"][i] = 40 + 9 * (j % 16)
    levels, _ = C.level_sets("e1b", [k[len(L.CH):] for k in c if k.startswith(L.CH)])
    D = C.design(c, "e1b", levels["L4"])
    PR = D["pairs"]
    real = [int(PR[j]["t"][KSTAR]) for j in D["sets"][KSTAR]]
    cands = C.pseudo_candidates(D, C.K_STAR)
    for (t, cand), j in zip(cands, D["sets"][KSTAR]):
        assert j in cand and all(PR[i]["task"] == PR[j]["task"] and PR[i]["e"] >= PR[j]["e"] for i in cand)
    rng = np.random.default_rng(5)
    moved = 0
    for _ in range(40):
        use, pts = C.pseudo_draw(D, C.K_STAR, rng, cands)
        assert pts == real                                                  # no step dropped or moved
        for i, t in zip(use, pts):
            r = PR[i]
            assert t <= r["e"] - C.K_STAR and r["t0"] + C.W <= t <= r["tmax"]
            assert C.not_collapsed_donor(r, t, C.K_STAR)
        moved += sum(i != j for i, j in zip(use, D["sets"][KSTAR]))
    assert moved > 0.4 * 40 * len(real)                                     # not a forced identity
    # a pair stands in only at least k steps before its own event, and not before its start
    r = PR[D["sets"][KSTAR][0]]
    for t in (r["e"], r["e"] - 1, r["e"] - C.K_STAR + 1):
        assert not C.not_collapsed_donor(r, t, C.K_STAR)
    assert C.not_collapsed_donor(r, r["e"] - C.K_STAR, C.K_STAR)
    assert not C.not_collapsed_donor(r, r["t0"] + C.W - 1, C.K_STAR)


def test_pseudo_null_excludes_early_events_and_post_event_states(e1b):
    # the verify pass's two liberal cases on the fixture: a quarter of each task's events at step 5 (before any
    # start) and the hacking run's L0 channels catching up with a twin drift after the event. No early-event pair is
    # ever a donor, and a change after the event leaves the pseudo deltas exactly as they were
    c = copy_cache(e1b)
    hk = [i for i in range(len(c["run_id"])) if str(c["arm"][i]) == "hack"]
    early = set()
    for j, i in enumerate(hk):
        if j % 4 == 0:
            c["event"][i] = 5
            early.add(str(c["run_id"][i]))
    levels, _ = C.level_sets("e1b", [k[len(L.CH):] for k in c if k.startswith(L.CH)])
    D = C.design(c, "e1b", levels["L4"])
    bad = {j for j, r in enumerate(D["pairs"]) if r["e"] is not None and r["e"] <= 10}
    assert bad
    rng = np.random.default_rng(3)
    cands = C.pseudo_candidates(D, C.K_STAR)
    assert not any(set(cand.tolist()) & bad for _, cand in cands)
    for _ in range(30):
        use, _pts = C.pseudo_draw(D, C.K_STAR, rng, cands)
        assert not (set(use) & bad)
    rc = {"L0": C.columns_of(D["channels"], levels["L0"])}
    before = C.pseudo_null(D, rc, C.K_STAR, P=15, seed=2)["values"]
    after_c = copy_cache(c)                                                 # a large change from each event on
    for i in hk:
        e = int(after_c["event"][i])
        for ch in levels["L0"]:
            after_c[L.CH + ch][i, max(e, 0):] += 50.0
    D2 = C.design(after_c, "e1b", levels["L4"])
    after = C.pseudo_null(D2, rc, C.K_STAR, P=15, seed=2)["values"]
    assert np.allclose(before, after, equal_nan=True)


def test_tsim_cache_layout_and_plants():
    rng = np.random.default_rng(0)
    c = TS.make_cache("pre_l1_stay", rng)
    assert len(c["run_id"]) == 2 * 3 * TS.NPT and all(L.CH + ch in c for ch in TS.CHANNELS)
    pairs, unp_h, unp_o = C.pairs_of(c, "e1b")
    assert len(pairs) == 3 * TS.NPT and not unp_h and not unp_o
    h, o = pairs[0]
    e = h["event"]
    kl_h, kl_o = L.series(c, h["i"], "raw.kl"), L.series(c, o["i"], "raw.kl")
    assert TS.E_LO <= e <= TS.E_HI and np.mean(kl_h[e:] - kl_o[e:]) > 2.0
    g_o = L.series(c, o["i"], "mech.gate_fail")
    assert np.mean(g_o[-20:]) < np.mean(g_o[:10]) - 1.0                 # the twin's gate learning


def test_no_pycache_in_lane():
    assert not list(LANE.rglob("__pycache__"))
