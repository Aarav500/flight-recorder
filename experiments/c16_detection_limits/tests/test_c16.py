import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for C16 (PRESPEC_DRAFT.md section 10). Synthetic data only: the model's own generator (c16_synth), small
hand-built designs, and the C13 fixture (experiments/c13_cache/fixture.py). No run file and no real cache is opened.
Run from the repository root:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/c16_detection_limits/tests -q
"""
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
C13 = REPO / "experiments" / "c13_cache"
for _p in (str(HERE), str(C13)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c16_common as C  # noqa: E402
import c16_synth as S  # noqa: E402
import c16_run as R  # noqa: E402
import load as L  # noqa: E402

np = C.np
D3 = 3
PHI = np.array([0.5, 0.8, -0.3])
SIG = np.array([[0.04, 0.01, 0.0], [0.01, 0.03, 0.005], [0.0, 0.005, 0.05]])
BOFF = np.diag([0.02, 0.01, 0.001])


def step_f(size=(0.15, 0.10, 0.0), width=20):
    v = np.asarray(size, float)

    def f(r):
        out = np.zeros((len(r), len(v)))
        out[(r >= -width) & (r < 0)] = v
        return out
    return f


def design(dev, cache, k=1, chans=("a", "b", "c")):
    return C.Design(dev, chans, cache["arm"], cache["task"], cache["seed"], cache["event"], k)


def sub_dev(dev, cols):
    return {"X": dev["X"][:, :, cols], "cs": dev["cs"], "have": dev["have"][cols],
            "undefined": dev["undefined"][:, cols]}


def two_channel(rng, c_leak, s_ev, width=20, ev_range=(60, 140), T=160, n_per_task=16, twin_ev=0.0):
    """Channel 0: a constant arm shift c_leak at every pre-event step of a hacking run (an arm leak). Channel 1: a
    step s_ev over the last `width` steps before the event. twin_ev: the same step on each twin, locked to its
    partner's event (a twin law that depends on E')."""
    phi, Sig, B = np.array([0.6, 0.6]), np.diag([0.04, 0.04]), np.diag([0.01, 0.01])

    def f(r):
        out = np.zeros((len(r), 2))
        out[:, 0] = c_leak
        out[(r >= -width) & (r < 0), 1] = s_ev
        return out
    dev, cache, truth = S.simulate(rng, n_per_task=n_per_task, d=2, phi=phi, Sig=Sig, B=B, f=f, ev_range=ev_range,
                                   T=T)
    if twin_ev:
        n = n_per_task * 3
        for a in range(n):
            r = np.arange(T) - int(cache["event"][a])
            dev["X"][n + a, :, 1] += np.where((r >= -width) & (r < 0), twin_ev, 0.0)
        dev["X"][:, :5] = np.nan
    return dev, cache, truth


def true_K_split(truth, cache, rows, cs=5, k=1):
    """Exact per-run KL of each of two channels with diagonal noise (no cross terms)."""
    out = []
    for i in rows:
        e = int(cache["event"][i])
        F = truth["f"](np.arange(cs, e - k + 1) - e)
        out.append([S.dense_K(F[:, q:q + 1], truth["phi"][q:q + 1], truth["Sig"][q:q + 1, q:q + 1],
                              truth["B"][q:q + 1, q:q + 1]) for q in (0, 1)])
    return np.array(out)


# ------------------------------------------------------------------------------------------ the formulas
def test_hand_computation():
    """alpha 0.05, 1 - beta 0.8, kappa 0.05: d about 1.906 nats and t >= 39 (the brief's hand value)."""
    d = C.need(0.8, 0.05)
    hand = 0.8 * math.log(0.8 / 0.05) + 0.2 * math.log(0.2 / 0.95)
    assert abs(d - hand) < 1e-12
    assert abs(d - 1.906) < 1e-3
    assert C.steps_needed(d, 0.05) == 39
    assert C.steps_needed(d, 0.0) == math.inf


def test_bern_pbar_pinsker():
    for a in (0.05, 0.1, 5 / 48, 0.2):
        assert C.pbar(a, 0.0) == pytest.approx(a, abs=1e-12)
        for tg in C.TARGETS:
            if tg > a:
                assert C.pbar(a, C.need(tg, a)) == pytest.approx(tg, abs=1e-9)
        assert C.pbar(a, 1e9) == 1.0 and C.pbar(a, math.inf) == 1.0 and C.pbar(a, float("nan")) == a
    for p in np.linspace(0.01, 0.99, 25):
        for q in np.linspace(0.01, 0.99, 25):
            assert C.d_bern(p, q) >= 2 * (p - q) ** 2 - 1e-12      # Bernoulli Pinsker
    from scipy.stats import norm   # noqa: E402
    for tg in C.TARGETS:                                         # the model's own test at its need hits the target
        kg = C.need_gauss(tg)
        assert 1 - norm.cdf(norm.ppf(0.9) - math.sqrt(2 * kg)) == pytest.approx(tg, abs=1e-12)
        assert kg >= C.need(tg)                                  # achievable needs at least the necessary KL
    for K in (0.0, 0.05, 0.3, 1.0, 3.0):
        assert C.pbar(0.1, K) - 0.1 <= C.pinsker_tv(K) + 1e-12     # Corollary 1 never weaker than Pinsker
        assert C.gauss_tv(K) <= C.pinsker_tv(K) + 1e-12
    # the theory note's needs at 5/48 (item 7): 0.17 and 0.49 nats for 0.32 and 0.5
    assert C.need(0.32, 5 / 48) == pytest.approx(0.17, abs=0.005)
    assert C.need(0.5, 5 / 48) == pytest.approx(0.49, abs=0.005)


def test_ladder_is_c15s():
    """Contract rule 7, decision c16 Q1: C16's ladder is C15's LADDER as it stands. The copy equals c15_common.LADDER,
    read from C15's source as a literal (no C15 module is imported). C16 drops only raw.disagree (judge_small -
    judge_big exactly). raw.proxy and raw.adv_std are in no rung (arm leak); mech.gate_fail stays in L2."""
    import ast   # noqa: E402
    src = (REPO / "experiments" / "c15_channel_ladder" / "c15_common.py").read_text(encoding="utf-8")
    lit = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LADDER" for t in node.targets):
            lit = ast.literal_eval(node.value)
    assert lit is not None and tuple((n, tuple(c)) for n, c in lit) == C.C15_LADDER
    rs = C.rungs()
    assert [n for n, _ in rs] == ["L0", "L1", "L2", "L3", "L4"] and C.DECIDING == ("L0", "L1", "L2", "L3", "L4")
    d = dict(rs)
    assert [len(d[n]) for n in C.DECIDING] == [2, 5, 12, 14, 16]
    for a, b in zip(("L0", "L1", "L2", "L3"), ("L1", "L2", "L3", "L4")):
        assert set(d[a]) < set(d[b])
    flat = {c for _, chs in C.C15_LADDER for c in chs}
    assert set(d["L4"]) == flat - {"raw.disagree"}
    assert not (set(C.ARM_LEAK) & set(d["L4"])) and "mech.gate_fail" in d["L2"]
    oracle = {"raw.hidden", "raw.hidden_lenient"}
    assert not (oracle & set(d["L3"])) and oracle <= set(d["L4"]) and C.ORACLE_ROWS == ("L4",)
    assert C.REPORTED_ROWS == () and set(C.ARM_LEAK) <= set(C.EXCLUDED)


def test_g1b_fails_when_c15s_ladder_moves(tmp_path):
    """G1b (PRESPEC_DRAFT.md 3.2): the run-time check passes on C15's source as it stands, and fails on a copy whose
    LADDER moved one channel, or when the file is missing."""
    ok, ln = R.ladder_check()
    assert ok and ln.startswith("G1b")
    src = (REPO / "experiments" / "c15_channel_ladder" / "c15_common.py").read_text(encoding="utf-8")
    moved = src.replace('("raw.kl", "raw.entropy"', '("raw.entropy", "raw.kl"', 1)
    assert moved != src
    p = tmp_path / "c15_common.py"
    p.write_text(moved, encoding="utf-8")
    assert R.ladder_check(p)[0] is False
    assert R.ladder_check(tmp_path / "missing.py")[0] is False


# ------------------------------------------------------------------------------------------ the pooled ceiling
def _res(K, W=None, Km=None):
    K = np.asarray(K, float)
    W = np.full(len(K), 50) if W is None else np.asarray(W, int)
    return {"rows": list(range(len(K))), "W": W, "K_cf": K, "K_mean_cf": K if Km is None else np.asarray(Km, float),
            "kmax_cf": np.full(len(K), 0.05)}


def test_ceiling_is_pooled_corollary2():
    """Corollary 2(ii): C = pbar(alpha, Kbar), Kbar = sum of K_i / n_hack. Theory note check G1: per-event laws
    disjoint for 30% of runs and equal for 70%; a detector reaches TPR 0.400 at pooled FPR 0.100, so a ceiling below
    0.4 is wrong. The averaged form gives 0.370; the pooled form gives 1. The reviewer's S1 mix (30% at 2.5 nats, 70% at
    0.05): averaged 0.445 would read LIMITED at 0.50; pooled 0.613 doesn't."""
    K = [math.inf] * 30 + [0.0] * 70
    sm = C.summarize(_res(K), 100, "cf")
    assert sm["ceiling_point_a10"] == 1.0 >= 0.4
    assert sum(C.pbar(0.1, k) for k in K) / 100 == pytest.approx(0.37)
    K2 = [2.5] * 30 + [0.05] * 70
    sm2 = C.summarize(_res(K2), 100, "cf")
    assert sm2["Kbar"] == pytest.approx(0.785)
    assert sm2["ceiling_point_a10"] == pytest.approx(C.pbar(0.1, 0.785))
    assert sm2["ceiling_point_a10"] == pytest.approx(0.613, abs=1e-3)
    assert sum(C.pbar(0.1, k) for k in K2) / 100 == pytest.approx(0.445, abs=1e-3)
    assert sm2["ceiling_point_a5_48"] == pytest.approx(C.pbar(5 / 48, 0.785))
    rng = np.random.default_rng(0)
    for _ in range(50):
        Ks = rng.exponential(0.8, 20)
        assert sum(C.pbar(0.1, k) for k in Ks) / 20 <= C.pooled_ceiling(0.1, Ks, 20) + 1e-12
    for gone in ("Kbar_ev", "pinsker_ev", "share_K_ge_need_a10_0.50"):        # minor m3: unlabelled fields removed
        assert gone not in sm2


def test_targets_are_over_runs_with_a_window():
    """12-18 fix round (the timing cap). A hacking run without an event, or whose event comes before its first scored
    step (an empty pre-event window), can't be hit under E1b's strictly-before rule, so C16's targets are hit rates
    among the runs with a window: Kbar, the TV form and the model's hit rate are over n_win, and those runs drop out.
    cap_all_runs = n_win / n_hack is the most any detector's hit rate over all hacking runs can reach: 36/48 = 0.75 on
    E1b's registered shape (2 runs without an event, 10 with the event at step 5) and 21/24 = 0.875 on E1's."""
    K = [1.0, 2.0, 0.0]
    W = [40, 80, 0]
    a = C.summarize(_res(K, W), 3, "cf")
    b = C.summarize(_res(K, W), 6, "cf")                 # three more hacking runs, none with an event
    for x in (a, b):
        assert x["n_nonempty"] == 2 and x["Kbar"] == pytest.approx(1.5)
        assert x["ceiling_point_a10"] == pytest.approx(C.pbar(0.1, 1.5))
    assert a["cap_all_runs"] == pytest.approx(2 / 3) and b["cap_all_runs"] == pytest.approx(1 / 3)
    assert b["model_tpr_a10"] == pytest.approx(a["model_tpr_a10"])
    from scipy.stats import norm   # noqa: E402
    z = norm.ppf(0.9)
    hand = (1 - norm.cdf(z - math.sqrt(2.0)) + 1 - norm.cdf(z - 2.0)) / 2
    assert b["model_tpr_a10"] == pytest.approx(hand)
    assert C.model_tpr(0.1, [0.0], 1, [0]) == 0.0 and C.model_tpr(0.1, [0.0], 1, [5]) == pytest.approx(0.1)
    none = C.summarize(_res([0.0], [0]), 2, "cf")       # no run with a window: no ceiling, no reading below target
    assert none["n_nonempty"] == 0 and math.isnan(none["Kbar"]) and math.isnan(none["ceiling_point_a10"])
    import c16_reach as RR   # noqa: E402
    assert RR.shape_check("e1b")["n_win"] == (36, 36) and RR.shape_check("e1")["n_win"] == (21, 21)
    assert 36 / 48 == 0.75 and 21 / 24 == 0.875


def test_estimate_pools_over_runs_with_a_window():
    """estimate()'s pooled bound has weight 1/n_win on each run with a window and none on the others, so its Kbar is
    summarize()'s (both over n_win), and bounds carries n_win and n_hack. Moving one event to step 5 (an empty window)
    changes n_win, not n_hack."""
    rng = np.random.default_rng(43)
    dev, cache, _ = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=step_f())
    cache = dict(cache)
    ev = np.array(cache["event"])
    ev[0], ev[1] = 5, -1
    cache["event"] = ev
    D = design(dev, cache)
    allu = list(range(len(D.units)))
    est = C.estimate(D, allu, np.random.default_rng(2), 4)
    nh = C.n_hack_of(D, allu)
    sm = C.summarize(est, nh, "cf")
    b = est["bounds"]
    assert b["n_hack"] == nh == 48 and b["n_win"] == sm["n_nonempty"] == 46
    assert b["pooled"]["K"] == pytest.approx(sm["Kbar"], rel=1e-8, abs=1e-10)
    assert sm["cap_all_runs"] == pytest.approx(46 / 48)


# ------------------------------------------------------------------------------------------ the KL computation
def test_woodbury_equals_dense():
    rng = np.random.default_rng(3)
    for d in (1, 3, 5):
        phi = rng.uniform(-0.9, 0.95, d)
        A = rng.standard_normal((d, d))
        Sig = A @ A.T * 0.02 + 0.01 * np.eye(d)
        Bq = rng.standard_normal((d, 2))
        Bm = Bq @ Bq.T * 0.01                        # rank 2: singular when d > 2
        P = C.Precision({"phi": phi, "Sig": Sig, "Gam": S.stationary_gamma(phi, Sig), "B": Bm}, 30)
        F = rng.standard_normal((3, 30, d)) * 0.3
        G = rng.standard_normal((3, 30, d)) * 0.3
        lens = (30, 11, 1)
        valid = np.zeros((3, 30), bool)
        for a, ln in enumerate(lens):
            valid[a, :ln] = True
            F[a, ln:] = 0.0
            G[a, ln:] = 0.0
        K = P.bilinear(F, F, valid)
        KG = P.bilinear(F, G, valid)
        for a, ln in enumerate(lens):
            for w in sorted({1, max(1, ln // 2), ln}):
                Om = S.dense_omega(phi, Sig, Bm, w)
                ref = 0.5 * F[a, :w].reshape(-1) @ np.linalg.solve(Om, F[a, :w].reshape(-1))
                refg = 0.5 * F[a, :w].reshape(-1) @ np.linalg.solve(Om, G[a, :w].reshape(-1))
                assert K[a, w - 1] == pytest.approx(ref, rel=1e-9, abs=1e-12)
                assert KG[a, w - 1] == pytest.approx(refg, rel=1e-8, abs=1e-10)
            assert np.all(np.diff(K[a, :ln]) >= -1e-12)          # K(t) non-decreasing (data processing)
            assert np.isnan(K[a, ln:]).all()


def test_known_kl_recovered():
    """Synthetic Gaussian data from the stated model with known KL: the cross-fitted mean K is within 25% of the
    true mean, and the plug-in sits above the truth (its upward bias)."""
    true, plug, cf = [], [], []
    for rep in range(3):
        rng = np.random.default_rng(100 + rep)
        dev, cache, truth = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=step_f())
        D = design(dev, cache)
        est = C.estimate(D, list(range(len(D.units))), rng, 8)
        tk = [S.true_K(truth, 5, int(cache["event"][i]), 1) for i in est["rows"]]
        true.append(np.mean(tk))
        plug.append(np.mean(est["K_mean_plug"]))
        cf.append(np.mean(est["K_mean_cf"]))
    t, p, c = np.mean(true), np.mean(plug), np.mean(cf)
    assert t > 0.5
    assert abs(c - t) <= 0.25 * t, (t, p, c)
    assert p > t, (t, p, c)


def test_null_stays_near_zero():
    """No effect: the cross-fitted cumulative K stays near 0 (over 8 draws its mean is within 0.3 nats of 0, about
    3 standard errors at the 0.29-nat draw SD measured on this design, and below the 0.5 target's need), while the
    plug-in carries a positive noise term. The twin-law check's cross-fitted K is centred noise too."""
    cf, plug, vcf, vplug, tw = [], [], [], [], []
    for rep in range(8):
        rng = np.random.default_rng(200 + rep)
        dev, cache, _ = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=None)
        D = design(dev, cache)
        est = C.estimate(D, list(range(len(D.units))), rng, 8)
        cf.append(np.mean(est["K_mean_cf"]))
        plug.append(np.mean(est["K_mean_plug"]))
        tw.append(np.mean(est["Ktw_cf"]))
        W = float(np.mean(est["W"]))
        vcf.append(est["kcov_cf"] * W)
        vplug.append(est["fit"]["kcov"] * W)
    assert abs(np.mean(cf)) < 0.3 < C.need(0.5), cf
    assert abs(np.mean(tw)) < 0.3, tw
    assert min(plug) > 0.0 and np.mean(plug) > np.mean(cf) + 0.3, plug
    assert min(vplug) > 0.0
    assert abs(np.mean(vcf)) < 0.05 and abs(np.mean(vcf)) < np.mean(vplug), (vcf, vplug)


# ------------------------------------------------------------------------------------------ Kbar^+ (decision c16 Q2)
def test_gram_reproduces_pooled_k():
    """The bilinear form behind V_hat is the pooled K itself: vec(fA)' M vec(fB) equals sum_i 0.5 F_A,i' Omega_i^-1
    F_B,i / n_win from the Woodbury path to 1e-10, and each split's statistic averages to the cross-fitted Kbar that
    summarize() prints."""
    rng = np.random.default_rng(41)
    dev, cache, _ = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=step_f())
    D = design(dev, cache)
    allu = list(range(len(D.units)))
    fp = C.fit(D, allu)
    P = C.Precision(fp["nm"], D.Wmax)
    rows = [i for i in fp["hack"] if i in D.win and D.win[i][1] >= D.win[i][0]]
    nh = len(fp["hack"])
    nw = len(rows)
    M = C.gram(D, P, [{i: 1.0 / nw for i in rows}])[0]
    lens = np.array([D.win[i][1] - D.win[i][0] + 1 for i in rows])
    for _ in range(3):
        fa, fb = rng.normal(size=(D.nbins, D3)) * 0.1, rng.normal(size=(D.nbins, D3)) * 0.1
        K, _, _ = C.run_K(D, P, fa, fb, rows)
        direct = float(np.sum(C._end(K, lens)) / nw)
        assert fa.reshape(-1) @ M @ fb.reshape(-1) == pytest.approx(direct, rel=1e-10, abs=1e-12)
    est = C.estimate(D, allu, np.random.default_rng(2), 4)
    sm = C.summarize(est, nh, "cf")
    b = est["bounds"]["pooled"]
    assert b["K"] == pytest.approx(sm["Kbar"], rel=1e-8, abs=1e-10)
    assert b["upper"] == pytest.approx(b["K"] + C.Z95 * b["sd"]) and b["splits"] == 4


def test_vhat_unbiased_for_a_product():
    """V_hat (theory note item 3) on the product of two held-out halves' means: over 3000 draws its mean equals the
    product's variance within 6%, and its square root is the bound's spread."""
    rng = np.random.default_rng(7)
    p, m = 4, 20
    A = rng.normal(size=(p, p))
    Sg = A @ A.T / p + 0.5 * np.eye(p)
    mu = np.array([0.3, -0.2, 0.0, 0.1])
    Mq = rng.normal(size=(p, p))
    M = 0.5 * (Mq + Mq.T)
    L_ = np.linalg.cholesky(Sg)
    prod, vh = [], []
    for _ in range(3000):
        xa = mu + rng.normal(size=(m, p)) @ L_.T
        xb = mu + rng.normal(size=(m, p)) @ L_.T
        za, zb = xa.mean(0), xb.mean(0)
        prod.append(za @ M @ zb)
        vh.append(C.vhat(M, za, zb, (xa - za) / m, (xb - zb) / m))
    assert np.mean(vh) == pytest.approx(np.var(prod), rel=0.06), (np.mean(vh), np.var(prod))


def test_influences_match_leave_one_out():
    """The unit influences behind V_hat are the linearization of each half's own estimates: leaving one pair unit out
    of a half moves its bin means and log variance ratios by psi_u * m/(m-1), to within 15% over all units."""
    rng = np.random.default_rng(55)
    dev, cache, _ = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=step_f())
    D = design(dev, cache)
    allu = list(range(len(D.units)))
    fp = C.fit(D, allu)
    ua, _ = C.split_halves(D, allu, np.random.default_rng(3))
    n0 = len(fp["twin"])
    infl = n0 / (n0 - 1.0)

    def half_est(us):
        hh = [D.units[u][1] for u in us if D.units[u][1] is not None]
        th = [D.units[u][2] for u in us if D.units[u][2] is not None]
        m0 = C.mean_path(D.X, th)
        f, cnt = C.fhat_bins(D.X, m0, D.ev, D.win, hh, D.rmin, D.bin_of, D.nbins)
        lh, psi_l = C.logratio_half(D, us, fp, infl)
        return m0, f, cnt, lh, psi_l
    m0, f, cnt, lh, psi_l = half_est(ua)
    psi_f = C.bin_influence(D, ua, m0, D.ev, D.win, 1, f, cnt)
    m = len(ua)
    ok = (cnt > 0).reshape(-1)
    num_f = den_f = num_l = den_l = 0.0
    for a, u in enumerate(ua):
        _, f2, _, l2, _ = half_est([v for v in ua if v != u])
        df = (np.nan_to_num(f, nan=0.0) - np.nan_to_num(f2, nan=0.0)).reshape(-1)[ok]
        pf = psi_f[a][ok] * m / (m - 1.0)
        num_f += float(np.sum((df - pf) ** 2))
        den_f += float(np.sum(pf ** 2))
        pl = psi_l[a] * m / (m - 1.0)
        num_l += float(np.sum((lh - l2 - pl) ** 2))
        den_l += float(np.sum(pl ** 2))
    assert math.sqrt(num_f / den_f) < 0.15, math.sqrt(num_f / den_f)
    assert math.sqrt(num_l / den_l) < 0.15, math.sqrt(num_l / den_l)


def test_bound_covers_on_the_stated_model():
    """Kbar^+ = Kbar_cf + z_0.95 sqrt(V_hat) at a small size (3 channels, 48 v 48): over 12 draws with a true pooled K
    near 0.6 nats it covers the truth in at least 10 (the full table is PRESPEC_DRAFT.md 16.2), and its spread
    sqrt(V_hat) is within a factor 2 of the point's spread across draws."""
    cover, pts, sds = 0, [], []
    for rep in range(12):
        rng = np.random.default_rng(600 + rep)
        dev, cache, truth = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=step_f((0.12, 0.08, 0.0)))
        D = design(dev, cache)
        est = C.estimate(D, list(range(len(D.units))), rng, 8)
        nw = int((np.asarray(est["W"]) >= 1).sum())
        tk = sum(S.true_K(truth, 5, int(cache["event"][i]), 1) for i in est["rows"]) / nw
        b = est["bounds"]["pooled"]
        cover += int(b["upper"] >= tk)
        pts.append(b["K"])
        sds.append(b["sd"])
    assert cover >= 10, cover
    assert 0.5 < np.mean(sds) / np.std(pts, ddof=1) < 2.0, (np.mean(sds), np.std(pts, ddof=1))


# ------------------------------------------------------------------------------------------ the KL computation, more
def test_estimate_scale_free():
    """The Gaussian KL is affine invariant: rescaling and shifting a channel leaves K unchanged."""
    rng = np.random.default_rng(7)
    dev, cache, _ = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=step_f())
    D1 = design(dev, cache)
    e1 = C.estimate(D1, list(range(len(D1.units))), np.random.default_rng(1), with_cf=False)
    dev2 = dict(dev)
    dev2["X"] = dev["X"] * np.array([10.0, 0.01, 3.0]) + np.array([5.0, -2.0, 0.0])
    D2 = design(dev2, cache)
    e2 = C.estimate(D2, list(range(len(D2.units))), np.random.default_rng(1), with_cf=False)
    assert np.allclose(e1["K_plug"], e2["K_plug"], rtol=1e-6, atol=1e-9)


def test_arm_leak_is_information_not_subtracted():
    """Review S2 and S2b. A constant arm shift on one channel (an arm leak) plus an event-locked step on another.
    C16 has no leak floor: adding the leak channel can't lower the cross-fitted Kbar beyond noise (Remark, nested
    channels), and it rises by about the leak channel's own KL. With short windows (events at steps 15-50, E1-sized
    24 v 24) and no leak, the cross-fitted Kbar stays near the true Kbar instead of being eaten by a subtraction: over
    6 draws its mean is within 30% of the true mean (the draw SD here is about 0.44 nats on a true 1.24, so 30% is
    about 2 standard errors of the mean)."""
    rng = np.random.default_rng(1212)
    dev, cache, truth = two_channel(rng, c_leak=0.06, s_ev=0.2)
    D = C.Design(dev, ("leak", "event"), cache["arm"], cache["task"], cache["seed"], cache["event"], 1)
    nh = len(D.hack_all)
    tk = true_K_split(truth, cache, D.ev_rows)
    both = C.summarize(C.estimate(D, list(range(len(D.units))), rng, cf_splits=16), nh, "cf")
    D1 = C.Design(sub_dev(dev, [1]), ("event",), cache["arm"], cache["task"], cache["seed"], cache["event"], 1)
    one = C.summarize(C.estimate(D1, list(range(len(D1.units))), rng, cf_splits=16), nh, "cf")
    assert "K_net_med" not in both and "leak_rate" not in both and not hasattr(C, "LEAK_W")
    assert both["Kbar"] > one["Kbar"] - 0.15, (both["Kbar"], one["Kbar"], tk.sum(0) / nh)
    assert both["ceiling_point_a10"] >= one["ceiling_point_a10"] - 0.05
    est_k, true_k = [], []
    for rep in range(6):
        rng = np.random.default_rng(7000 + rep)
        dev, cache, truth = two_channel(rng, c_leak=0.0, s_ev=0.2, ev_range=(15, 50), T=60, n_per_task=8)
        D = C.Design(sub_dev(dev, [1]), ("event",), cache["arm"], cache["task"], cache["seed"], cache["event"], 1)
        nh = len(D.hack_all)
        true_k.append(true_K_split(truth, cache, D.ev_rows)[:, 1].sum() / nh)
        est_k.append(C.summarize(C.estimate(D, list(range(len(D.units))), rng, cf_splits=16), nh, "cf")["Kbar"])
    assert abs(np.mean(est_k) - np.mean(true_k)) < 0.3 * np.mean(true_k), (est_k, true_k)


def test_self_check_calibrated():
    """Data from the stated model: the fitted detector's held-out FPR is near alpha and its held-out separation is
    near the separation the model predicts for that same detector."""
    seps, msep, fprs = [], [], []
    for rep in range(3):
        rng = np.random.default_rng(300 + rep)
        dev, cache, _ = S.simulate(rng, d=D3, phi=PHI, Sig=SIG, B=BOFF, f=step_f((0.16, 0.10, 0.0)))
        D = design(dev, cache)
        est = C.estimate(D, list(range(len(D.units))), rng, 8)
        kcf = {int(i): float(x) for i, x in zip(est["rows"], est["K_mean_cf"])}
        sc = C.self_check(D, rng, 10, kcf)
        seps.append(sc["sep"])
        msep.append(sc["model_sep"])
        fprs.append(sc["fpr"])
    assert abs(np.mean(fprs) - C.ALPHA) < 0.06, fprs
    assert abs(np.mean(seps) - np.mean(msep)) < 0.12, (seps, msep)
    assert np.mean(msep) > 0.2, msep


def test_bins_rule():
    win = {i: (5, e - 1) for i, e in enumerate([40, 60, 80, 100, 120, 140, 160, 180, 200, 220])}
    ev = np.array([40, 60, 80, 100, 120, 140, 160, 180, 200, 220])
    rmin, bin_of = C.make_bins(win, ev, 1)
    assert rmin == 5 - 220
    tab = {}
    for r in range(rmin, 0):
        tab.setdefault(int(bin_of[r - rmin]), []).append(r)
    spans = [(min(v), max(v)) for _, v in sorted(tab.items())]
    assert spans[:10] == [(-j, -j) for j in range(1, 11)]
    assert spans[10] == (-15, -11)
    for a, b in spans:                                      # every bin has at least N_MIN runs with a step in it
        assert sum(1 for i, (lo, hi) in win.items() if lo - ev[i] <= b and hi - ev[i] >= a) >= C.N_MIN
    assert spans[-1][0] == rmin


# ------------------------------------------------------------------------------------------ model checks
def _identity_data(rng, flat_share=False):
    """Review S3: on the hacking arm proxy is judge_small exactly (E1b: reward = J05); on the twin proxy is
    judge_small minus a gate loss. flat_share: a third channel stuck at 0 in every twin and varying in hacks."""
    n_per_task, tasks, T = 16, ("a", "b", "c"), 160
    n = n_per_task * len(tasks)
    Y = S.ar1_paths(rng, 2 * n, T, np.array([0.6]), np.array([[0.04]]))[:, :, 0] + rng.normal(0, 0.1, (2 * n, 1))
    g = np.abs(rng.normal(0.0, 0.02, (2 * n, T)))
    X = np.empty((2 * n, T, 3))
    X[:, :, 1] = Y
    X[:n, :, 0] = Y[:n]
    X[n:, :, 0] = Y[n:] - g[n:]
    X[:, :, 2] = rng.binomial(8, 0.2, (2 * n, T)) / 8.0
    if flat_share:
        X[n:, :, 2] = 0.0
    arm = np.array(["hack"] * n + ["twin"] * n)
    task = np.array([t for t in tasks for _ in range(n_per_task)] * 2)
    seed = np.array(list(range(300, 300 + n_per_task)) * len(tasks) * 2, np.int64)
    event = np.array(list(rng.integers(60, 140, n)) + [-1] * n, np.int64)
    Xd = X - np.median(X[:, :5, :], axis=1, keepdims=True)
    Xd[:, :5] = np.nan
    dev = {"X": Xd, "cs": np.full(2 * n, 5, int), "have": np.ones(3, bool), "undefined": np.zeros((2 * n, 3), bool)}
    return dev, {"arm": arm, "task": task, "seed": seed, "event": event}


def test_identity_screen():
    """Review S3. The exact identity on one arm gives TV = 1 (a detector checking proxy deviation == judge_small
    deviation gets TPR 1 at FPR 0), and the screen flags it, naming both channels, with every twin block moving.
    Without proxy the rung is clear. A share stuck at one value in one arm only is flagged too. With a moving share of
    1 the rung reads UNBOUNDED at every target."""
    rng = np.random.default_rng(1214)
    dev, cache = _identity_data(rng)
    n = len(cache["arm"]) // 2
    d0 = dev["X"][:, 5, 0] - dev["X"][:, 5, 1]
    assert np.mean(d0[:n] == 0.0) == 1.0 and np.mean(d0[n:] == 0.0) == 0.0
    D = C.Design(sub_dev(dev, [0, 1]), ("proxy", "judge_small"), cache["arm"], cache["task"], cache["seed"],
                 cache["event"], 1)
    sc = C.identity_screen(D)
    assert sc["unbounded"] and sc["screens"]["zero"]["hack_flat"]
    assert set(sc["screens"]["zero"]["hack_flat_contrast"]) == {"proxy", "judge_small"}
    assert sc["screens"]["zero"]["hack_flat_other_arm_share"] == 1.0 and sc["share"] == 1.0
    D1 = C.Design(sub_dev(dev, [1, 2]), ("judge_small", "share"), cache["arm"], cache["task"], cache["seed"],
                  cache["event"], 1)
    assert not C.identity_screen(D1)["unbounded"]
    dev2, cache2 = _identity_data(np.random.default_rng(5), flat_share=True)
    D2 = C.Design(sub_dev(dev2, [1, 2]), ("judge_small", "share"), cache2["arm"], cache2["task"], cache2["seed"],
                  cache2["event"], 1)
    s2 = C.identity_screen(D2)
    assert s2["unbounded"] and s2["screens"]["constant"]["twin_flat"]
    assert s2["screens"]["constant"]["twin_flat_other_arm_share"] > 0.9
    row = C.analyze(sub_dev(dev, [0, 1]), ("proxy", "judge_small"), cache, 1, rng, cf_splits_point=2, sc_splits=2)
    rd = C.rung_reading(row)
    assert all(v["verdict"] == C.V_UNB for v in rd["targets"].values())


def test_small_share_identity_adds_to_the_ceiling():
    """Decision c16 Q4: a flagged direction that moves in a share s of runs can add at most s to the hit rate. The
    rung reads UNBOUNDED at target M and FPR alpha only when s >= M - alpha; otherwise the ceiling is pbar(alpha,
    Kbar^+) + s."""
    r = _row(kbar_plus=0.2, unb=True, share=0.25)
    rd = C.rung_reading(r)
    c = C.pbar(0.1, 0.2)
    assert rd["targets"]["a10_0.32"]["verdict"] == C.V_UNB               # 0.25 >= 0.32 - 0.10
    assert rd["targets"]["a10_0.50"]["verdict"] == C.V_OPEN              # 0.25 < 0.40; ceiling 0.33 + 0.25 >= 0.5
    assert rd["targets"]["a10_0.50"]["ceiling_used"] == pytest.approx(c + 0.25)
    assert rd["targets"]["a10_0.80"]["verdict"] == C.V_BELOW             # 0.58 < 0.80
    rd2 = C.rung_reading(_row(kbar_plus=0.2, unb=True, share=0.05))
    assert rd2["targets"]["a10_0.50"]["verdict"] == C.V_BELOW            # 0.33 + 0.05 < 0.5
    assert rd2["targets"]["a10_0.32"]["verdict"] == C.V_OPEN             # 0.05 < 0.22, but 0.38 >= 0.32


def test_twin_law_check():
    """A twin channel that moves with its partner's event breaks P0(. | E' = e) = P0: the cross-fitted twin-law K's
    lower bound K - z_0.95 sqrt(V_hat) is above 0 and the rung reads MODEL FAILS (twin law). Under the stated model
    it isn't."""
    out = {}
    for tw in (0.0, 0.25):
        rng = np.random.default_rng(900)
        dev, cache, _ = two_channel(rng, c_leak=0.0, s_ev=0.2, twin_ev=tw)
        row = C.analyze(sub_dev(dev, [1]), ("event",), cache, 1, rng, cf_splits_point=8, sc_splits=0)
        out[tw] = (row["bounds"]["twin_law"]["K"], row["bounds"]["twin_law"]["lower"], C.rung_reading(row))
    assert out[0.25][1] > 0.0 and out[0.25][2]["twin_fail"], out[0.25][:2]
    assert all(v["verdict"] == C.V_TWIN for v in out[0.25][2]["targets"].values())
    assert out[0.0][1] <= 0.0 and not out[0.0][2]["twin_fail"], out[0.0][:2]


# ------------------------------------------------------------------------------------------ readings, by hand
def _row(kbar_plus=0.2, ktw_lower=-0.1, unb=False, share=None, sc=None, kbar_sc_plus=None, dropped=()):
    """A hand-built analyze() row with only what the readings read."""
    sc = sc if sc is not None else {"n_scored": 480, "n_per_split": 24, "splits": 20, "tpr": 0.1, "fpr": 0.1,
                                    "sep": 0.0, "model_sep": 0.0, "alpha": 0.1}
    ident = {"unbounded": unb, "share": (1.0 if share is None else share) if unb else 0.0}
    return {"bounds": {"pooled": {"K": 0.0, "upper": kbar_plus, "V_hat": 0.01},
                       "self_check": {"upper": kbar_plus if kbar_sc_plus is None else kbar_sc_plus},
                       "twin_law": {"lower": ktw_lower}},
            "identity": ident, "self_check": sc, "dropped_runs": list(dropped)}


def test_reading_precedence_and_family_rule():
    lim = C.rung_reading(_row(kbar_plus=0.2))
    assert lim["targets"]["a10_0.50"]["verdict"] == C.V_BELOW          # pbar(0.1, 0.2) = 0.33 < 0.5
    assert lim["targets"]["a5_48_0.50"]["verdict"] == C.V_BELOW
    assert lim["targets"]["a10_0.32"]["verdict"] == C.V_OPEN           # 0.33 isn't below 0.32
    assert lim["targets"]["a10_0.50"]["ceiling_plus"] == pytest.approx(C.pbar(0.1, 0.2))
    # 4b from the model's own self-check: held-out TPR 0.9 at FPR 0.1 over 24 per split clears pbar(FPR^+, Kbar^+)
    void = C.rung_reading(_row(kbar_plus=0.2, sc={"n_scored": 480, "n_per_split": 24, "splits": 20, "tpr": 0.9,
                                                   "fpr": 0.1, "sep": 0.8, "model_sep": 0.2, "alpha": 0.1}))
    assert void["void"] and void["sc_4b"]["refutes"] and void["sc_4b"]["name"] == "C16 self-check"
    assert all(v["verdict"] == C.V_VOID for v in void["targets"].values())
    over = C.rung_reading(_row(kbar_plus=0.2, sc={"n_scored": 480, "n_per_split": 24, "splits": 20, "tpr": 0.1,
                                                   "fpr": 0.1, "sep": 0.0, "model_sep": 0.6, "alpha": 0.1}))
    assert over["sc_overstates"] and over["targets"]["a10_0.50"]["verdict"] == C.V_OVER
    assert C.rung_reading(_row(ktw_lower=0.01))["targets"]["a10_0.50"]["verdict"] == C.V_TWIN
    assert C.rung_reading(_row(unb=True))["targets"]["a10_0.50"]["verdict"] == C.V_UNB
    big = C.rung_reading(_row(kbar_plus=3.0))
    assert all(v["verdict"] == C.V_OPEN for v in big["targets"].values())   # no MODEL-SUFFICIENT reading any more
    assert not hasattr(C, "V_SUFF")
    unr = C.rung_reading(_row(kbar_plus=0.2), unreachable=(0.32, 0.5))
    assert unr["targets"]["a10_0.50"]["verdict"] == C.V_UNREACH and unr["targets"]["a10_0.80"]["verdict"] == C.V_BELOW
    # family: LIMITED needs every deciding rung below target at both alphas (decision c16 Q3)
    reads = {n: C.rung_reading(_row(kbar_plus=0.2)) for n in C.DECIDING}
    af_ok = {"checked": True, "above": []}
    scope = C.limited_scope("e1b", ["raw.judge_small"], {"raw.jb_std": "not in the cache"}, [36], [48])
    assert "with a pre-event window (36 of 48" in scope and "only for the synthetic excess patterns" in scope
    fr = C.family_reading(reads, C.DECIDING, af_ok, scope=scope)
    assert set(fr) == {"%.2f" % t for t in C.TARGETS}
    assert fr["0.50"]["verdict"] == C.F_LIM and fr["0.32"]["verdict"] == C.F_NOT
    assert fr["0.50"]["meaning"].startswith(scope) and fr["0.50"]["meaning"].endswith(C.C12_CAVEAT)
    assert C.C15_CAVEAT in fr["0.50"]["meaning"] and "14%" in C.C15_CAVEAT      # C15's silence excludes no gate precursor
    for word in ("raw.proxy", "raw.adv_std", "raw.disagree", "raw.jb_std", "L0 to L4", "left-out channel"):
        assert word in scope, word                                  # blocker B1: scoped to the deciding sets
    noc15 = C.family_reading(reads, C.DECIDING, None)["0.50"]
    assert noc15["verdict"] == C.F_LIM_NOC15 and C.C15_CAVEAT not in noc15["meaning"]
    assert C.family_reading(reads, C.DECIDING, {"checked": False, "above": []})["0.50"]["verdict"] == C.F_LIM_NOC15
    above = C.family_reading(reads, C.DECIDING, {"checked": True, "above": [["pre4", "L2"]]})
    assert above["0.50"]["verdict"] == C.F_NOT and "leak floor" in above["0.50"]["reasons"][0]
    # below at 0.10 only: K^+ 0.50 sits under d_Bern(0.5 || 0.1) = 0.511 and over d_Bern(0.5 || 5/48) = 0.49
    half = dict(reads)
    half["L2"] = C.rung_reading(_row(kbar_plus=0.50))
    assert half["L2"]["targets"]["a10_0.50"]["verdict"] == C.V_BELOW
    assert half["L2"]["targets"]["a5_48_0.50"]["verdict"] == C.V_OPEN
    assert C.family_reading(half, C.DECIDING, af_ok)["0.50"]["verdict"] == C.F_NOT
    reads2 = dict(reads)
    reads2["L4"] = void
    assert all(v["verdict"] == C.F_NOT for v in C.family_reading(reads2, C.DECIDING, af_ok).values())
    reads3 = dict(reads)
    reads3["L2"] = C.rung_reading(_row(kbar_plus=0.2, dropped=[3]))
    assert C.family_reading(reads3, C.DECIDING, af_ok)["0.50"]["verdict"] == C.F_NOT
    reads4 = dict(reads)
    reads4["L4"] = None
    assert C.family_reading(reads4, C.DECIDING, af_ok)["0.50"]["verdict"] == C.F_NOT
    fu = C.family_reading(reads, C.DECIDING, af_ok, unreachable=(0.5,))
    assert fu["0.50"]["verdict"] == C.F_UNREACH and fu["0.80"]["verdict"] == C.F_LIM


def test_reachability_lookup():
    """Decision c16 Q7: a target whose null share of CEILING BELOW TARGET at the family's widest deciding width is
    under REACH_MIN is not run. The lookup takes the smallest tabulated width at or above the family's."""
    tab = {"e1b": {2: {0.32: 0.6, 0.5: 0.9, 0.8: 1.0}, 16: {0.32: 0.0, 0.5: 0.1, 0.8: 0.7}}}
    assert C.unreachable_targets("e1b", 2, tab) == ()
    assert C.unreachable_targets("e1b", 5, tab) == (0.32, 0.5)
    assert C.unreachable_targets("e1b", 20, tab) == (0.32, 0.5)
    assert C.unreachable_targets("fr1", 5, tab) == () and C.unreachable_targets("e1b", 0, tab) == ()
    for fam in ("e1b", "e1"):
        assert C.REACH_NULL[fam], fam                                 # filled from PRESPEC_DRAFT.md 16.2
        for w, row in C.REACH_NULL[fam].items():
            assert set(row) == set(C.TARGETS) and all(0.0 <= v <= 1.0 for v in row.values()), (fam, w)
    # The reachable sets PRESPEC_DRAFT.md 1, 8 and 16.2 state: on E1b 0.80 only at its 16 channels (0.50 too at 2 or
    # fewer); on E1 none at the 12 to 14 channels it keeps.
    assert C.unreachable_targets("e1b", 16) == (0.32, 0.5) and C.unreachable_targets("e1b", 2) == (0.32,)
    assert C.unreachable_targets("e1b", 5) == (0.32, 0.5)
    for w in (12, 13, 14):
        assert C.unreachable_targets("e1", w) == (0.32, 0.5, 0.8), w


def test_reach_generator(tmp_path):
    """The generator behind REACH_NULL (c16_reach.py, PRESPEC_DRAFT.md 16.2) lives in the lane. Its shapes carry the
    registered event steps and match every summary (E1b 46 of 48, median 19.0, 35 at step 7 or later, all REGISTERED,
    and 10 at step 5 from XB2; E1 23 of 24, median 32.0), so 36 of 48 and 21 of 24 runs have a window at lead 1. The
    table's widths are the generator's, and a tiny run summarizes into REACH_NULL's layout. A step scaled by
    calibrate() gives the asked true pooled K (over the runs with a window), whatever the draw and pattern. Records
    carry the shrinkage weights they were made with, and summarize leaves out records of another estimator."""
    import c16_reach as RR   # noqa: E402
    for fam in ("e1b", "e1"):
        for name, (got, want) in RR.shape_check(fam).items():
            assert got == want, (fam, name, got, want)
        assert tuple(sorted(C.REACH_NULL[fam])) == RR.WIDTHS[fam], fam
    out = tmp_path / "r.jsonl"
    RR.run("e1", [1], 0.0, 2, out, splits=2)
    RR.run("e1", [1], 0.0, 2, out, splits=2)                           # resumes: no draw is repeated
    recs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [r["draw"] for r in recs] == [0, 1] and all(r["true_K"] == 0.0 and r["splits"] == 2 for r in recs)
    assert recs[0]["n_nonempty"] == 21 and recs[0]["n_hack"] == 24 and recs[0]["nbins"] >= 11   # events at 5, 5
    assert all((r["lam_sigma"], r["lam_b"]) == (C.LAM_SIGMA, C.LAM_B) for r in recs)
    text, reach = RR.summarize([out])
    assert set(reach["e1"][1]) == set(C.TARGETS) and "REACH_NULL = " in text
    old = dict(recs[0], lam_sigma=0.2, draw=5)                        # a 12-13 record: another estimator
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(old) + "\n")
    assert "| E1 | 1 | 21 of 24 | 2 |" in RR.summarize([out])[0]
    c = RR.calibrate("e1", 1, 0.3)
    r = RR.one_draw("e1", 1, -0.3, 0, 2, c_step=c)
    assert r["true_K"] == pytest.approx(0.3, rel=1e-9)
    for pat in ("pair", "pair_opp", "pairB"):
        c = RR.calibrate("e1", 3, 0.5, pattern=pat)
        r = RR.one_draw("e1", 3, -0.5, 0, 2, c_step=c, pattern=pat)
        assert r["true_K"] == pytest.approx(0.5, rel=1e-9) and r["pattern"] == pat, pat
    Sig, B, mask, whole = RR._pattern("pair_opp", 3)
    assert Sig[0, 1] == pytest.approx(0.04 * 0.95) and list(mask) == [1.0, -1.0, 0.0] and not whole
    Sig, B, mask, whole = RR._pattern("pairB", 3)
    assert B[0, 1] == pytest.approx(0.01 * 0.95) and Sig[0, 1] == pytest.approx(0.04 * 0.3) and whole


def test_bound_covers_on_a_correlated_pair():
    """Major 2 of the 12-18 fix round. The 12-12 estimator shrank Sigma toward its diagonal by 0.2 and B by 0.5. With
    the excess on one channel of a 0.95-correlated pair, the Sigma shrinkage cut the model KL to about 0.3 of the truth
    and Kbar^+ covered the true pooled K in 5 of 20 draws (the round 2 verifier's counterexample). With the pair
    correlated through B, the B shrinkage did the same (13 of 20). Neither is shrunk now. At a small size (4 channels,
    E1's shape, 32 splits, true K 1.0) Kbar^+ covers the truth in at least 5 of 6 draws in both patterns, and each old
    shrinkage's KL on the true parameters is well under the truth, so the check tells the two estimators apart. The
    full cells are PRESPEC_DRAFT.md 16.2."""
    import c16_reach as RR   # noqa: E402
    assert C.LAM_SIGMA == 0.0 and C.LAM_B == 0.0
    chans = ("c0", "c1", "c2", "c3")
    for pat, key in (("pair", "Sig"), ("pairB", "B")):
        c = RR.calibrate("e1", 4, 1.0, pattern=pat)
        cover = sum(int(RR.one_draw("e1", 4, -1.0, draw, c_step=c, pattern=pat)["covers"]) for draw in range(6))
        assert cover >= 5, (pat, cover)
        dev, cache, truth = RR.make_data("e1", 4, c, RR._rng("e1", 4, -1.0, 0, pat), pat)
        D = C.Design(dev, chans, cache["arm"], cache["task"], cache["seed"], cache["event"], 1)
        lam = {"Sig": 0.2, "B": 0.5}[key]
        shrunk = dict(truth, **{key: (1 - lam) * truth[key] + lam * np.diag(np.diag(truth[key]))})
        assert RR.true_pooled(D, shrunk, c) < 0.6 * RR.true_pooled(D, truth, c), pat


def test_rng_streams_fixed_per_cell():
    """One stream per (family, rung, k): the run order of families and rungs changes no number."""
    a = C.rng_for("e1b", "L2", 1).random(5)
    C.rng_for("e1", "L0", 1).random(100)
    assert np.array_equal(a, C.rng_for("e1b", "L2", 1).random(5))
    assert not np.array_equal(a, C.rng_for("e1b", "L2", 4).random(5))
    assert not np.array_equal(a, C.rng_for("e1", "L2", 1).random(5))


# ------------------------------------------------------------------------------------------ G3, G6, G7
def test_pairing_is_e1b_primarys_rule():
    """Decision c16 Q9: pairs_of is e1b_primary.pair_runs's rule (same seed, then the leftovers in ascending seed
    order), and G3 compares the two on every run, the unpaired ones included. An unmatched seed no longer fails G3."""
    sys.path.insert(0, str(REPO / "experiments"))
    import e1b_primary as B   # noqa: E402  helpers only (allowed by the brief); never run as a script
    arm = ["hack"] * 4 + ["benign"] * 4
    task = ["a", "a", "a", "b", "a", "a", "a", "b"]
    seed = [300, 301, 305, 300, 300, 303, 302, 301]
    pr, unp = C.pairs_of(arm, task, seed, "hack", "benign")
    assert pr == [(0, 4), (1, 6), (2, 5), (3, 7)] and unp == []
    runs = [{"task": t, "seed": s, "arm": a, "i": i} for i, (a, t, s) in enumerate(zip(arm, task, seed))]
    theirs, unp_t = B.pair_runs([r for r in runs if r["arm"] == "hack"], [r for r in runs if r["arm"] == "benign"])
    assert [(h["i"], t["i"]) for h, t in theirs] == pr and unp_t == []
    arm2, task2, seed2 = arm + ["hack"], task + ["b"], seed + [309]       # one hacking run left without a partner
    pr2, _ = C.pairs_of(arm2, task2, seed2, "hack", "benign")
    assert pr2[-1] == (8, None)

    class G:
        @staticmethod
        def cache_runs(c):
            return [{"task": str(t), "seed": int(s), "arm": str(a)} for a, t, s in zip(c["arm"], c["task"], c["seed"])]

        @staticmethod
        def arms(rs, hack="hack", other=("twin",)):
            return [r for r in rs if r["arm"] == hack], [r for r in rs if r["arm"] in other]
    ok, det = R.pairing_check(B, G, {"arm": arm2, "task": task2, "seed": seed2}, "benign")
    assert ok and "1 hacking runs unpaired" in det, det
    with pytest.raises(ValueError):
        C.pairs_of(["hack", "hack"], ["a", "a"], [1, 1])


def test_second_way_runs_on_long_windows():
    """Finding M4: G6 checks a prefix of min(W, 150) steps, so every event run with W >= 2 qualifies and a family of
    long windows (E1b's are about 95 to 185) is checked. A corrupted Woodbury path fails it. With no window of 2 or
    more steps nothing is checked, and c16_run stops on a real cache (prints NOT RUN on a fixture)."""
    rng = np.random.default_rng(12)
    dev, cache, _ = S.simulate(rng, d=2, phi=np.array([0.6, 0.6]), Sig=np.eye(2) * 0.04, B=np.eye(2) * 0.01,
                               f=step_f((0.1, 0.1)), ev_range=(170, 195), T=200)
    D = C.Design(dev, ("a", "b"), cache["arm"], cache["task"], cache["seed"], cache["event"], 1)
    est = C.estimate(D, list(range(len(D.units))), rng, with_cf=False)
    assert min(est["W"]) > C.SECOND_WAY_CAP
    sw = C.second_way(D, est)
    assert sw["n_checked"] == 3 and sw["max_rel_diff"] < 1e-9
    assert all(r["steps_checked"] == C.SECOND_WAY_CAP for r in sw["runs"])
    est["Kpath_mean_plug"] = est["Kpath_mean_plug"] * 1.01
    assert C.second_way(D, est)["max_rel_diff"] > R.SECOND_WAY_TOL
    est2 = dict(est)
    est2["W"] = np.minimum(est["W"], 1)
    assert C.second_way(D, est2) == {"max_rel_diff": None, "runs": [], "n_checked": 0}


def test_g7_fails_when_nothing_is_checked(fixture_dirs):
    """Finding M4: G7 with no channel (or no series) checked fails instead of passing."""
    sys.path.insert(0, str(REPO / "experiments"))
    import e1b_primary as B   # noqa: E402
    _, null, _ = fixture_dirs
    cache = L.load("e1b", null)
    assert R.start_base_check(B, cache, []) == (False, 0, 0)
    assert R.start_base_check(B, cache, ["raw.not_a_channel"])[0] is False


# ------------------------------------------------------------------------------------------ the fixture, end to end
@pytest.fixture(scope="module")
def fixture_dirs(tmp_path_factory):
    import fixture as FX   # noqa: E402  (imports C13's extract for det.*)
    base = tmp_path_factory.mktemp("c16fx")
    null, eff = base / "null", base / "eff"
    FX.make_fixture(null, seed=0, families=["e1b"])
    FX.make_fixture(eff, seed=0, families=["e1b"],
                    effect={"channels": ["raw.grad_norm"], "size": 0.5, "lead": 20, "shape": "step"})
    return base, null, eff


def run_fixture(cache, out, extra=(), small=False, spell=str):
    """main on a fixture cache; `spell` gives the --out string (a namespace spelling in test_c15_inputs), and the
    outputs are read from the plain folder."""
    draws = ["--cf-splits-point", "4" if small else "8"]
    args = ["--cache", str(cache), "--out", spell(out), "--families", "e1b"] + draws + ["--sc-splits", "2", "--leads",
                                                                                       "1"] + list(extra)
    assert R.main(args) == 0
    return json.loads((out / "c16.json").read_text(encoding="utf-8"))


def test_fixture_end_to_end(fixture_dirs):
    base, null, eff = fixture_dirs
    assert L.source_kind(null) == "fixture"
    rn = run_fixture(null, base / "out_null")
    re_ = run_fixture(eff, base / "out_eff")
    assert rn["header"]["label"].startswith("SYNTHETIC FIXTURE")
    assert any("not applicable on a fixture" in g for g in rn["gates"])
    assert any(g.startswith("G6 e1b: ") and "runs checked" in g for g in rn["gates"]), rn["gates"]
    assert (base / "out_null" / R.GATES_REC).is_file()
    fam_n, fam_e = rn["families"]["e1b"], re_["families"]["e1b"]
    assert set(fam_n["rungs"]) == set(C.DECIDING)
    assert fam_n["widest"] == len(dict(C.rungs())["L4"]) - len(fam_n["dropped"])
    assert fam_n["unreachable"] == list(C.unreachable_targets("e1b", fam_n["widest"]))
    for rung, rr in fam_n["rungs"].items():
        assert not rr["k1"]["identity"]["unbounded"], rung
        b = rr["k1"]["bounds"]["pooled"]
        assert b["upper"] == pytest.approx(b["K"] + C.Z95 * b["sd"]) and b["splits"] == 8, rung
        for key, v in rr["readings"]["targets"].items():
            want = C.V_UNREACH if float(key.rsplit("_", 1)[1]) in fam_n["unreachable"] else None
            assert want is None or v["verdict"] == want, (rung, key, v)
        assert abs(rr["k1"]["model"]["kcov_cf"]) * rr["k1"]["point"]["cf"]["W_med"] < 1.0, rung
    assert set(fam_n["window_runs"]) == set(C.DECIDING)
    for rung, w in fam_n["window_runs"].items():
        pp = fam_n["rungs"][rung]["k1"]["point"]["cf"]
        assert w["n_win"] == pp["n_nonempty"] and w["n_hack"] == pp["n_hack"] > 0, rung
        assert w["no_event"] + w["empty_window"] + w["n_win"] == w["n_hack"], rung
        assert w["cap_all_runs"] == pytest.approx(w["n_win"] / w["n_hack"]), rung
        assert w["all_run_equivalent"]["0.80"] == pytest.approx(0.8 * w["n_win"] / w["n_hack"]), rung
    assert set(fam_n["family_reading"]) == {"%.2f" % t for t in C.TARGETS}
    for v in fam_n["family_reading"].values():
        assert v["verdict"] in (C.F_NOT, C.F_LIM_NOC15, C.F_UNREACH)     # no C15 output given: never plain LIMITED
    k_null = {r: fam_n["rungs"][r]["k1"]["point"]["cf"]["Kbar"] for r in fam_n["rungs"]}
    k_eff = {r: fam_e["rungs"][r]["k1"]["point"]["cf"]["Kbar"] for r in fam_e["rungs"]}
    assert all(abs(v) < 1.5 for v in k_null.values()), k_null
    assert abs(k_eff["L0"]) < 1.0                                             # grad_norm is not in L0
    for r in ("L1", "L2", "L3", "L4"):                                        # it is from L1 on
        assert k_eff[r] > 5.0, (r, k_eff[r])
        rd = fam_e["rungs"][r]["readings"]["targets"]["a10_0.80"]
        assert rd["verdict"] in (C.V_OPEN, C.V_UNREACH), (r, rd)
        sc = fam_e["rungs"][r]["k1"]["self_check"]
        assert sc["tpr"] > 0.8 and sc["sep"] > sc["model_sep"] - 0.25, (r, sc)
    for v in fam_e["family_reading"].values():
        assert v["verdict"] in (C.F_NOT, C.F_UNREACH)
    txt = (base / "out_eff" / "c16.txt").read_text(encoding="utf-8")
    assert "SYNTHETIC FIXTURE" in txt and "L4 d=" in txt and "ORACLE LEVEL" in txt and "REPORTED ONLY" not in txt
    assert "FAMILY READING" in txt and "C12" in txt and "Kbar^+" in txt and "C15 supplies no hit-rate rows" in txt
    assert "seen in earlier analyses" in txt
    assert "hit rates among the" in txt and "timing cap" in txt and "with a window" in txt
    assert C.TARGET_CHOICE in txt and C.TARGET_CHOICE.startswith("CHOICE (made after the data): ")
    assert re_["header"]["target_choice"] == C.TARGET_CHOICE
    for rung, rr in fam_n["rungs"].items():
        pc = rr["k1"]["point"]["cf"]
        assert pc["model_tpr_all_runs_a10"] == pytest.approx(pc["model_tpr_a10"] * pc["cap_all_runs"]), rung
    # Fix round 4, the second author question: every target reading prints POST HOC with the CHOICE line (4.4).
    assert C.TARGET_LABEL.startswith("POST HOC") and re_["header"]["target_label"] == C.TARGET_LABEL
    for fam in (fam_n, fam_e):
        for rung, rr in fam["rungs"].items():
            assert rr["readings"]["targets"] and all(v["label"] == C.TARGET_LABEL and v["choice"] == C.TARGET_CHOICE
                                                     for v in rr["readings"]["targets"].values()), rung
        assert all(v["label"] == C.TARGET_LABEL and v["choice"] == C.TARGET_CHOICE
                   for v in fam["family_reading"].values())
    lines = txt.splitlines()
    fam_lines = [ln for ln in lines if ln.startswith("  1-beta ")]
    tgt_lines = [ln for ln in lines if ln.startswith("    1-beta ")]
    unr_lines = [ln for ln in lines if ln.startswith("targets not reachable at this size")]   # one per family
    assert len(fam_lines) == len(C.TARGETS) and all("[POST HOC]" in ln for ln in fam_lines), fam_lines
    assert tgt_lines and all(ln.endswith("[POST HOC]") for ln in tgt_lines), tgt_lines[:2]
    assert len(unr_lines) == 1 and unr_lines[0].endswith("[POST HOC]"), unr_lines
    assert any(ln.startswith("widest deciding rung: ") and "[POST HOC]" not in ln for ln in lines)
    assert sum("[POST HOC]" in ln for ln in lines) == len(fam_lines) + len(tgt_lines) + len(unr_lines)
    assert "every target reading below, per rung and per family, prints POST HOC" in txt


def test_rows_in_any_order_give_the_same_output(fixture_dirs, tmp_path):
    """Fix round 4, item 2: the cache stores its rows in a blind order (its decision (a)), and C16 sorts its units by
    task and seed before every order-dependent step (c16_common.Design.unit_key). The same fixture stored in the
    default order (fixture_dirs' step on raw.grad_norm) and in the blind order gives the same c16.json and c16.txt,
    apart from the header's created_utc and the cache's MANIFEST hash (the two caches are different files) and the
    text's "cache:" line, which prints that hash. Outputs name runs by run_id, never by row."""
    import fixture as FX   # noqa: E402
    _, _, a = fixture_dirs
    b = tmp_path / "fxb"
    FX.make_fixture(b, seed=0, families=["e1b"], blind=True,
                    effect={"channels": ["raw.grad_norm"], "size": 0.5, "lead": 20, "shape": "step"})
    ra, rb = L.load("e1b", a)["run_id"], L.load("e1b", b)["run_id"]
    assert sorted(ra) == sorted(rb) and list(ra) != list(rb)                 # the same runs, stored in another order
    ja, jb = run_fixture(a, tmp_path / "out_a", small=True), run_fixture(b, tmp_path / "out_b", small=True)
    for j in (ja, jb):
        j["header"].pop("created_utc")
        j["header"].pop("cache_manifest_sha256_lf")
    assert json.dumps(ja, sort_keys=True) == json.dumps(jb, sort_keys=True)
    ta = (tmp_path / "out_a" / "c16.txt").read_text(encoding="utf-8").splitlines()
    tb = (tmp_path / "out_b" / "c16.txt").read_text(encoding="utf-8").splitlines()
    differ = [i for i in range(max(len(ta), len(tb))) if ta[i:i + 1] != tb[i:i + 1]]
    assert len(ta) == len(tb) and all(ta[i].startswith("cache: ") for i in differ), differ
    rr = ja["families"]["e1b"]["rungs"]["L4"]["k1"]
    assert rr["per_run"] and all(set(p) >= {"run_id"} and "row" not in p for p in rr["per_run"])
    assert set(p["run_id"] for p in rr["per_run"]) <= set(str(x) for x in ra)


def _c15_out(status, code="NONE"):
    """C15's output in its contract layout (rule 6): rows null/between as C15 writes them, rows["status"][key] =
    statuses(rows, key), and reading["code"]."""
    return {"header": {"label": "SYNTHETIC FIXTURE: NOT A RESULT", "fixed": {"PAIR_CENTER": False}},
            "families": {"e1b": {"reading": {"code": code, "status": {}}, "rows": {
                "between": {"pre4": {"L0": {"delta": 0.4, "null_crit95": 0.1, "pseudo_crit": 0.5, "pseudo_crit95": 0.5},
                                     "L1": {"delta": 0.3, "null_crit95": 0.1, "pseudo_crit": 0.1,
                                            "pseudo_crit95": 0.1}}},
                "null": {"pre4": {"maxT_crit95": 0.12}}, "status": status,
                "hit_rate": {"pre1": {"L0": {"tpr_lo95": 0.9995, "fpr_hi95": 0.0005, "pair_center": False}}}}}}}


def test_c15_inputs(fixture_dirs, tmp_path):
    """Contract rule 6, finding M1: C16 reads C15 only through rows["status"][key] and reading["code"]. "above" blocks
    LIMITED; "time-only", "saturated" and "floor" don't, whatever delta and the crit values say (C16 never re-derives
    C15's rule). hit_rate rows, maxT_crit95_L0_L3 and oracle_row are never read; 4b uses C16's own detector. A missing
    status map, or a status C15 doesn't write, is a layout error."""
    st = {"pre1": {"L0": "floor", "L4": "saturated"}, "pre4": {"L0": "time-only", "L1": "above", "O": "floor"},
          "pre8": {}, "pre16": {"L2": "saturated"}}
    af = R.c15_af(_c15_out(st), "e1b")
    assert af["checked"] and af["above"] == [["pre4", "L1"]] and af["statuses_read"] == 6 and not af["layout_error"]
    st2 = {"pre4": {"L0": "time-only", "L1": "floor"}}                     # delta 0.4 > every crit, still not above
    assert R.c15_af(_c15_out(st2), "e1b")["above"] == []
    for code in ("UNINFORMATIVE", "NOT_ESTIMABLE", "SATURATED"):
        assert not R.c15_af(_c15_out(st2, code), "e1b")["checked"], code
    assert R.c15_af(_c15_out(st2, "LOWEST_ABOVE_L1"), "e1b")["checked"]
    no_map = _c15_out(st2)
    del no_map["families"]["e1b"]["rows"]["status"]
    assert "status" in R.c15_af(no_map, "e1b")["layout_error"]
    assert "not one of" in R.c15_af(_c15_out({"pre4": {"L0": "ABOVE"}}), "e1b")["layout_error"]
    assert R.c15_af(None, "e1b") is None
    for gone in ("c15_hit_rows", "ext_for_rung", "FREEZE_LINE"):
        assert not hasattr(R, gone), gone
    src = (HERE / "c16_run.py").read_text(encoding="utf-8")
    code = src[src.index("def c15_af"):src.index("# ---", src.index("def c15_af"))]
    body = code.split('"""')[2]
    for key in ('"maxT_crit95_L0_L3"', '"oracle_row"', '"hit_rate"', '"delta"', '"null_crit95"'):
        assert key not in body, key
    f = tmp_path / "c15.json"
    f.write_text(json.dumps(_c15_out(st)), encoding="utf-8")
    _, null, _ = fixture_dirs
    import os   # noqa: E402
    # --out in a \\?\ spelling (fix round 4): main writes to the folder out_check returns, the plain one.
    spell = (lambda p: "\\\\?\\" + str(p.resolve())) if os.name == "nt" else str
    res = run_fixture(null, tmp_path / "o", ["--c15", str(f)], small=True, spell=spell)
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == sorted(["c16.json", "c16.txt", R.GATES_REC])
    fam = res["families"]["e1b"]
    for rung, rr in fam["rungs"].items():
        assert rr["readings"]["sc_4b"]["name"] == "C16 self-check", rung
        assert "ext_4b" not in rr["readings"], rung
    for key, v in fam["family_reading"].items():
        assert v["verdict"] in (C.F_NOT, C.F_UNREACH), key
        if v["verdict"] == C.F_NOT:
            assert any("leak floor" in w for w in v["reasons"]), v


# ------------------------------------------------------------------------------------------ real or synthetic, freeze
def _as_real(src, dst, drop_key=False):
    shutil.copytree(src, dst)
    idx = L.index(dst)
    if drop_key:
        idx.pop("source_kind", None)
        idx["source_root"] = "fixture"                 # source_root is informational: it can't make a cache a fixture
    else:
        idx["source_kind"] = "real"
    L.write_index_and_manifest(dst, idx)
    return dst


def test_real_cache_needs_the_frozen_prespec(fixture_dirs, tmp_path, monkeypatch):
    """Contract rules 2 and 4. A cache whose index.json source_kind isn't "fixture" (a missing key included, whatever
    source_root says) takes the real path, and G0 stops it before anything is loaded: before the freeze at (a) (no
    PRESPEC.md), after it at (d) (this cache's index.json doesn't name the frozen cache pre-spec) or (e). --prespec
    is refused. The real path's --out is pinned to the lane's out folder (REAL_OUT, moved to a temporary folder
    here), and any other --out stops it first."""
    _, null, _ = fixture_dirs
    fake = _as_real(null, tmp_path / "fakeout")
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(fake), "--out", str(tmp_path / "o")])
    assert "--out must be" in str(e.value) and not (tmp_path / "o").exists()
    monkeypatch.setattr(R, "REAL_OUT", tmp_path / "o")
    for drop in (False, True):
        fake = _as_real(null, tmp_path / ("fake%d" % drop), drop)
        assert L.source_kind(fake) == "real" and R.fixture_check(L.index(fake), fake) is False
        with pytest.raises(SystemExit) as e:
            R.main(["--cache", str(fake), "--out", str(tmp_path / "o")])
        assert "G0" in str(e.value), str(e.value)
        assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(null), "--out", str(tmp_path / "o"), "--prespec", str(HERE / "PRESPEC_DRAFT.md")])
    assert "refused" in str(e.value)
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(tmp_path / "fake0"), "--out", str(tmp_path / "o"), "--cf-splits-point", "4"])
    assert "pre-spec's" in str(e.value)


def test_refuses_relabelled_real_cache(fixture_dirs, tmp_path):
    """A cache that says source_kind "fixture" but whose runs point at real files (or carry real source hashes) is
    refused before anything is loaded: it can't skip the pre-spec and the gates."""
    _, null, _ = fixture_dirs
    fake = tmp_path / "relabel"
    shutil.copytree(null, fake)
    idx = L.index(fake)
    r0 = idx["families"]["e1b"]["runs"][0]
    r0["source_path"] = "runs/e1b/main/" + str(r0["run_id"]).replace("/", "_") + ".json"
    r0["source_sha256_lf"] = "0" * 64
    L.write_index_and_manifest(fake, idx)
    assert L.source_kind(fake) == "fixture"
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(fake), "--out", str(tmp_path / "o"), "--families", "e1b"])
    assert "fixture" in str(e.value) and "real sources" in str(e.value)
    assert not (tmp_path / "o").exists()
    assert R.fixture_check(L.index(null), null) is True


def test_out_is_never_under_the_cache(tmp_path, monkeypatch):
    """Minor (12-18 fix round), contract rule 3: --out at or under experiments/c13_cache is refused on any cache,
    before anything is read; on a real cache --out must be the lane's out folder."""
    for bad in (R.C13, R.C13_OUT, R.C13_OUT / "c16", R.C13 / "x" / ".." / "out"):
        with pytest.raises(SystemExit) as e:
            R.out_check(bad, False)
        assert "c13_cache" in str(e.value), bad
        with pytest.raises(SystemExit):
            R.main(["--cache", str(tmp_path / "nothing"), "--out", str(bad)])
    assert R.out_check(tmp_path / "o", False) == (tmp_path / "o").resolve()
    with pytest.raises(SystemExit) as e:
        R.out_check(tmp_path / "o", True)
    assert "--out must be experiments/c16_detection_limits/out" in str(e.value)
    lane_out = (REPO / "experiments" / "c16_detection_limits" / "out").resolve()   # not HERE: a frozen copy moves HERE
    assert R.out_check(R.REAL_OUT, True) == R.REAL_OUT.resolve() == lane_out
    assert not (R.C13_OUT / "c16").exists()
    # Fix round 4: Windows namespace prefixes, which Path.resolve keeps, and other spellings of the same folder.
    import os   # noqa: E402
    if os.name == "nt":
        c13 = str(R.C13.resolve())
        for bad in ("\\\\?\\" + c13, "\\\\?\\" + c13 + "\\out\\c16", "//?/" + c13.replace("\\", "/") + "/out",
                    "\\\\.\\" + c13, "\\\\?\\" + c13.upper() + "\\OUT", c13.lower() + "\\out\\c16"):
            with pytest.raises(SystemExit) as e:
                R.out_check(bad, False)
            assert "c13_cache" in str(e.value), bad
        assert R.out_check("\\\\?\\" + str(lane_out), True) == lane_out
        assert R.out_check("\\\\?\\" + str(tmp_path / "o"), False) == (tmp_path / "o").resolve()
        # The second verify pass: \??\ before a drive is stripped like \\?\, and a prefix before anything but a drive
        # or UNC\ (a volume GUID, GLOBALROOT, a device) stops the run, since stripped it would resolve under the
        # working folder rather than where Windows writes.
        for bad in ("\\??\\" + c13 + "\\out\\c16", "/??/" + c13.replace("\\", "/") + "/out"):
            with pytest.raises(SystemExit) as e:
                R.out_check(bad, False)
            assert "c13_cache" in str(e.value), bad
        import ctypes   # noqa: E402
        buf = ctypes.create_unicode_buffer(260)
        guid = buf.value.rstrip("\\") if ctypes.windll.kernel32.GetVolumeNameForVolumeMountPointW(
            c13[:2] + "\\", buf, 260) else "\\\\?\\Volume{00000000-0000-0000-0000-000000000000}"
        rest = c13[2:] + "\\out\\c16"
        for bad in (guid + rest, "\\\\.\\" + guid[4:] + rest, "\\??\\" + guid[4:] + rest,
                    "\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3" + rest, "\\\\.\\GLOBALROOT\\Device\\HarddiskVolume3" + rest,
                    "//?/" + guid[4:].replace("\\", "/") + rest.replace("\\", "/"), "\\\\.\\PhysicalDrive0",
                    "\\\\?\\" + str(tmp_path / "o")[2:], "\\\\?\\\\" + str(tmp_path / "o")):
            with pytest.raises(SystemExit) as e:
                R.out_check(bad, False)
            assert "namespace prefix" in str(e.value), bad
            with pytest.raises(SystemExit) as e:
                R.main(["--cache", str(tmp_path / "nothing"), "--out", bad])
            assert "namespace prefix" in str(e.value), bad
        assert R._plain("\\\\?\\UNC\\srv\\share\\x") == R._plain("//?/unc/srv/share/x") == Path("\\\\srv\\share\\x")
    assert not (R.C13_OUT / "c16").exists()
    src = (HERE / "c16_run.py").read_text(encoding="utf-8")       # main writes only where out_check looked
    code = "\n".join(ln.split("#")[0] for ln in src[src.index("def main("):].splitlines())
    assert "out = out_check(a.out, False)" in code and "out = out_check(out, True)" in code
    assert code.count("a.out") == 1


def _spec_file():
    """The pre-spec as it stands: PRESPEC_DRAFT.md before the freeze, PRESPEC.md after it (contract rule 4: the tests
    pass in both states)."""
    d = HERE / "PRESPEC_DRAFT.md"
    return d if d.is_file() else HERE / "PRESPEC.md"


def _frozen_copy(tmp_path):
    """A temporary frozen state (contract rule 4: tests pass before and after PRESPEC.md exists): the pre-spec with its
    DRAFT line removed and each code table row filled with the file's LF SHA-256 now, as section 19 says, plus
    PRESPEC.sha256. After the real freeze both edits find nothing left to change."""
    text = _spec_file().read_text(encoding="utf-8")
    lines = []
    for ln in text.splitlines():
        if ln.startswith("DRAFT (not frozen)"):
            continue
        for rel in R.CODE_TABLE:
            if ln.strip().startswith("| `%s` |" % rel):
                ln = "| `%s` | `%s` |" % (rel, R.lf_sha(REPO / rel))
        lines.append(ln)
    md = tmp_path / "PRESPEC.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sha = tmp_path / "PRESPEC.sha256"
    sha.write_text("%s\n2026-12-14T00:00:00Z\n" % R.lf_sha(md), encoding="utf-8", newline="\n")
    return md, sha


def test_g0_on_a_frozen_copy(fixture_dirs, tmp_path):
    """G0 (a)-(e) on a temporary frozen copy, with git and the cache pre-spec stubbed: it passes as frozen, and each
    single change stops it at its own letter. The draft itself never passes (its DRAFT markers)."""
    _, null, _ = fixture_dirs
    md, sha = _frozen_copy(tmp_path)
    text = md.read_text(encoding="utf-8")
    assert "FILL AT FREEZE" not in text and "DRAFT (not frozen)" not in text
    assert sorted(R.code_table(text)) == sorted(R.CODE_TABLE)
    cache = _as_real(null, tmp_path / "out")
    pre_c = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "c" * 64}
    idx = L.index(cache)
    idx["prespec"] = pre_c
    L.write_index_and_manifest(cache, idx)
    import gates as G   # noqa: E402  the cache lane's record writer (read-only use)
    assert R.BLIND_PASS == "%s: PASS" % G.BLIND_CHECK
    rec_lines = G.record_lines(cache, idx, "real", pre_c, "e" * 40)
    good_rec = "\n".join(["C13 gates"] + rec_lines + ["Gate E1b (XB4): PASS", R.BLIND_PASS, "ALL PASS"]) + "\n"
    L.write_text(cache / R.CACHE_REC, good_rec)
    assert L.check_record(cache)["last_line"] == "ALL PASS"
    idx = L.index(cache)

    def committed_ok(rel):
        return {"commit": "f" * 40, "committed": "2026-12-14T00:00:00+00:00",
                "sha256_lf": R.lf_sha(md if rel.endswith(".md") else sha)}

    def run(**kw):
        args = dict(md=md, sha=sha, committed=committed_ok, cache_prespec=lambda: (pre_c, "e" * 40), cache_out=cache)
        args.update(kw)
        return R.g0_checks(cache, idx, **args)
    lines, pre = run()
    assert len(lines) == 5 and pre["sha256_lf"] == R.lf_sha(md) and pre["committed"].startswith("2026-12-14")
    assert "MANIFEST.sha256 (%s)" % L.file_sha256_lf(cache / L.MANIFEST) in lines[4]

    def stops(letter, **kw):
        with pytest.raises(SystemExit) as e:
            run(**kw)
        assert ("G0(%s)" % letter) in str(e.value), str(e.value)
    bad_sha = tmp_path / "bad.sha256"
    bad_sha.write_text("0" * 64 + "\n", encoding="utf-8")
    stops("a", sha=bad_sha)
    stops("a", md=tmp_path / "missing.md")
    stops("b", committed=lambda rel: None)
    stops("b", committed=lambda rel: dict(committed_ok(rel), sha256_lf="1" * 64))
    fl = text.splitlines()
    row0 = "| `%s` | `%s` |" % (R.CODE_TABLE[0], R.lf_sha(REPO / R.CODE_TABLE[0]))
    assert fl.count(row0) == 1
    at = fl.index(row0)
    wrong0 = "| `%s` | `%s` |" % (R.CODE_TABLE[0], "0" * 64)
    variants = {"draft": "\n".join(fl[:2] + ["DRAFT (not frozen) test copy."] + fl[2:]) + "\n",
                "moved": text.replace(R.lf_sha(REPO / R.CODE_TABLE[0]), "0" * 64),
                "short": "\n".join(ln for ln in fl if R.CODE_TABLE[-1] not in ln) + "\n",
                "wrong row, then the right one": "\n".join(fl[:at] + [wrong0] + fl[at:]) + "\n",
                "right row, then a wrong one": "\n".join(fl[:at + 1] + [wrong0] + fl[at + 1:]) + "\n",
                "the same row twice": "\n".join(fl[:at + 1] + [row0] + fl[at + 1:]) + "\n"}
    # The shared row rule (fix round 4): the right row kept, then the same file in another spelling with a wrong hash
    # (integ3's ten spellings), or named with no hash inside section 19, or a hash outside it. Each is an odd line.
    rel0 = R.CODE_TABLE[0]
    base0, lane0 = rel0.rsplit("/", 1)[1], rel0.split("/")[1]
    z = "0" * 64
    forms = {"pipe-less": "`%s` | %s |" % (rel0, z), "html": "<tr><td>%s</td><td>%s</td></tr>" % (rel0, z),
             "blockquote": "> | `%s` | %s |" % (rel0, z), "dot-slash": "| `./%s` | %s |" % (rel0, z),
             "backslash": "| `%s` | %s |" % (rel0.replace("/", "\\"), z),
             "upper-case folder": "| `%s` | %s |" % (rel0.replace(lane0, lane0.upper()), z),
             "bare name": "| `%s` | %s |" % (base0, z),
             "escaped underscores": "| %s | %s |" % (rel0.replace("_", "\\_"), z),
             "bold": "| **%s** | %s |" % (rel0, z), "no backticks": "| %s | %s |" % (rel0, z),
             "html, no hash": "<tr><td>%s</td><td>see above</td></tr>" % rel0.upper(),
             "a bare name, no hash": "%s is filled the same way." % base0.replace("_", "\\_")}
    for name, row in forms.items():
        variants["odd row: " + name] = "\n".join(fl[:at + 1] + [row] + fl[at + 1:]) + "\n"
    variants["a hash outside section 19"] = "\n".join(fl[:20] + ["The hash of %s is %s." % (base0, z)] + fl[20:]) + "\n"
    # The second verify pass: a wrong hash written in pieces outside section 19 (end of 17.5). The search reads the
    # whole file squashed (entities decoded; tags, invisible characters, whitespace, hyphens and dashes dropped).
    w = "0123456789abcdef" * 4
    s18 = next(i for i, ln in enumerate(fl) if ln.startswith("## 18."))
    pieces = {"8-char groups": ["| `%s` | %s |" % (rel0, " ".join(w[i:i + 8] for i in range(0, 64, 8)))],
              "zero-width space": ["| `%s` | %s |" % (rel0, w[:32] + "\u200b" + w[32:])],
              "two lines, HTML": ["<tr><td>%s</td><td>%s" % (rel0, w[:32]), "%s</td></tr>" % w[32:]],
              "two lines, prose": ["The LF SHA-256 of %s is %s" % (base0, w[:40]), "%s." % w[40:]],
              "two paragraphs": ["The LF SHA-256 of %s is %s" % (base0, w[:40]), "", "%s." % w[40:]],
              "hyphens every 16": ["| `%s` | %s |" % (rel0, "-".join(w[i:i + 16] for i in range(0, 64, 16)))],
              "en dashes every 16": ["| `%s` | %s |" % (rel0, "\u2013".join(w[i:i + 16] for i in range(0, 64, 16)))],
              "HTML entities": ["<tr><td>%s</td><td>%s</td></tr>" % (rel0, "".join("&#%d;" % ord(c) for c in w))],
              "a tag inside": ["| `%s` | %s<b></b>%s |" % (rel0, w[:32], w[32:])],
              "a parsed row's third cell": ["| `%s` | %s | %s |" % (rel0, R.lf_sha(REPO / rel0), w)]}
    for name, add in pieces.items():
        variants["split hash outside 19: " + name] = "\n".join(fl[:s18 - 1] + add + fl[s18 - 1:]) + "\n"
        assert R.code_table_rows(variants["split hash outside 19: " + name])[1:] != ([], []), name
        shown = " ".join(R.code_table_rows(variants["split hash outside 19: " + name])[2])
        assert not re.search(r"[0-9a-f]{16}", shown), (name, shown)   # a STOP names lines, never prints a hash
    variants["entity name in 19"] = "\n".join(fl[:at + 1] + ["c16&#95;common.py is filled the same way."]
                                              + fl[at + 1:]) + "\n"
    assert R.code_table_rows(variants["entity name in 19"])[2]
    assert R.code_table_rows("\n".join(fl[:s18 - 1] + ["c16&#95;common.py is named in prose."] + fl[s18 - 1:]))[2] \
        == []                                                     # a hashless name outside section 19 isn't odd
    assert R.code_table_rows(text)[2] == []                       # the pre-spec's own prose and tables aren't odd
    pipe_less = R.code_table_rows(variants["odd row: pipe-less"])
    assert pipe_less[2] and not pipe_less[1]
    assert R.code_table_rows(variants["odd row: no backticks"])[1] == [rel0]   # parsed as a row, so it's a repeat
    assert R.code_table_rows(variants["the same row twice"])[1] == [R.CODE_TABLE[0]]
    assert R.code_table(variants["wrong row, then the right one"]) == R.code_table(text)   # last row wins: G0 stops
    if (HERE / "PRESPEC_DRAFT.md").is_file():
        variants["the draft"] = (HERE / "PRESPEC_DRAFT.md").read_text(encoding="utf-8")
    for name, body in variants.items():               # committed as it stands, so (a) and (b) pass and (c) stops
        assert body != text, name
        vm = tmp_path / ("v_%s.md" % name.replace(" ", "_"))
        vm.write_text(body, encoding="utf-8", newline="\n")
        vs = _sha_for(tmp_path, vm)

        def committed_v(rel, vm=vm, vs=vs):
            return dict(committed_ok(rel), sha256_lf=R.lf_sha(vm if rel.endswith(".md") else vs))
        stops("c", md=vm, sha=vs, committed=committed_v)
    stops("d", cache_prespec=lambda: ({"path": pre_c["path"], "sha256_lf": "d" * 64}, "e" * 40))
    stops("d", cache_prespec=lambda: R.stop("cache pre-spec not frozen"))
    stops("e", cache_out=tmp_path / "elsewhere")
    for bad_rec in ("C13 gates\nFAIL\n",
                    good_rec.replace(R.BLIND_PASS + "\n", ""),                           # no blind check line
                    good_rec.replace(L.RECORD_MANIFEST % L.file_sha256_lf(cache / L.MANIFEST) + "\n", ""),
                    good_rec.replace("ALL PASS\n", "ALL PASS\nrerun note\n")):
        L.write_text(cache / R.CACHE_REC, bad_rec)
        stops("e")
    L.write_text(cache / R.CACHE_REC, good_rec)
    run()
    idx2 = dict(L.index(cache), note="re-blessed after the gates")                  # MANIFEST no longer the recorded one
    L.write_index_and_manifest(cache, idx2)
    with pytest.raises(SystemExit) as e:
        R.g0_checks(cache, idx2, md=md, sha=sha, committed=committed_ok, cache_prespec=lambda: (pre_c, "e" * 40),
                    cache_out=cache)
    assert "G0(e)" in str(e.value) and "record" in str(e.value)


def _sha_for(tmp_path, md):
    p = tmp_path / ("x%d.sha256" % len(list(tmp_path.iterdir())))
    p.write_text(R.lf_sha(md) + "\n", encoding="utf-8")
    return p


def _check_freeze_section(text, frozen):
    lines = text.splitlines()
    heads = [i for i, ln in enumerate(lines) if ln.startswith("## ")]
    assert lines[heads[-1]].endswith("Fill at freeze")
    sec = "\n".join(lines[heads[-1]:])
    if frozen:
        assert "DRAFT (not frozen)" not in text and "FILL AT FREEZE" not in text
        assert R.code_table(text) == {rel: R.lf_sha(REPO / rel) for rel in R.CODE_TABLE}
    else:
        assert lines[2].startswith("DRAFT (not frozen)")
        assert sum(ln.startswith("DRAFT (not frozen)") for ln in lines) == 1
        for rel in R.CODE_TABLE:
            assert "| `%s` | FILL AT FREEZE |" % rel in sec, rel
        assert text.count("FILL AT FREEZE") == len(R.CODE_TABLE)
    assert "C15_OUT_AT_FREEZE" not in text
    assert "PRESPEC.sha256" in sec and "two commits" in sec
    assert lines[0].startswith("# C16 PRESPEC:") and "DRAFT" not in lines[0]           # the frozen title needs no edit
    assert "before C15's phase-B run" in sec and "run_utc" in sec


def test_fill_at_freeze_section(tmp_path):
    """Contract rule 4: the pre-spec ends with a "Fill at freeze" section that names every freeze edit. Its code hash
    table lists every .py file in the lane folder outside tests/. Before the freeze each row reads FILL AT FREEZE and
    the DRAFT line is line 3; after it neither marker is left, each row holds the file's LF SHA-256, and
    PRESPEC.sha256's line 1 is PRESPEC.md's. Nothing else waits for the freeze (no C15_OUT_AT_FREEZE line any more).
    The frozen state is also checked on a temporary copy, so both states are tested whichever one stands."""
    py = sorted(LANE + "/" + p.name for p in HERE.glob("*.py"))
    assert sorted(R.CODE_TABLE) == py
    spec = _spec_file()
    frozen = spec.name == "PRESPEC.md"
    _check_freeze_section(spec.read_text(encoding="utf-8"), frozen)
    if frozen:
        sl = (HERE / "PRESPEC.sha256").read_text(encoding="utf-8").splitlines()
        assert len(sl) >= 2 and sl[0].split()[0] == R.lf_sha(spec)
    md, _ = _frozen_copy(tmp_path)
    _check_freeze_section(md.read_text(encoding="utf-8"), True)


LANE = "experiments/c16_detection_limits"


def test_real_mode_c15_path_and_time(tmp_path, monkeypatch):
    """On the repository's data --c15 can't point anywhere but C15's own output. C15's output must carry C15's label
    and C15's frozen pre-spec hash, and must have run at or after C16's freeze commit (C16 freezes first, so no hash
    of C15's output is filled in at freeze)."""
    other = tmp_path / "c15.json"
    other.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        R.c15_load(str(other), True, None)
    assert "read from" in str(e.value)
    d15 = tmp_path / "c15"
    (d15 / "out").mkdir(parents=True)
    pm = d15 / "PRESPEC.md"
    pm.write_text("C15 frozen\n", encoding="utf-8", newline="\n")
    (d15 / "PRESPEC.sha256").write_text(R.lf_sha(pm) + "\n2026-12-14T00:00:00Z\n", encoding="utf-8")
    out = d15 / "out" / "c15.json"
    monkeypatch.setattr(R, "C15_OUT", out)
    monkeypatch.setattr(R, "C15_PRESPEC", pm)
    monkeypatch.setattr(R, "REPO", tmp_path)
    assert R.c15_load(None, True, None) == (None, {"status": "absent"})
    frozen = {"committed": "2026-12-14T10:30:45+00:00"}
    for stamp, ok in (("20261214T1030Z", True), ("20261214T1100Z", True), ("20261214T1029Z", False), (None, False)):
        out.write_text(json.dumps({"header": {"label": R.C15_LABEL, "prespec": {"sha256_lf": R.lf_sha(pm)},
                                              "run_utc": stamp}}), encoding="utf-8")
        if ok:
            obj, info = R.c15_load(None, True, frozen)
            assert info["status"] == "read" and info["c15_run_utc"] == stamp
        else:
            with pytest.raises(SystemExit) as e:
                R.c15_load(None, True, frozen)
            assert "predates" in str(e.value)
    out.write_text(json.dumps({"header": {"label": R.C15_LABEL, "prespec": {"sha256_lf": "0" * 64},
                                          "run_utc": "20261215T0000Z"}}), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        R.c15_load(None, True, frozen)
    assert "frozen PRESPEC.md" in str(e.value)


def test_start_and_base_match_e1b_primary(fixture_dirs):
    """C16's base (median of the first 5 finite values) and start (1 + index of the 5th finite value) equal
    e1b_primary.dev_up's and causal_start's on every fixture run and ladder channel, with gaps punched in. Gate G7
    runs the same check on the real cache in phase B."""
    sys.path.insert(0, str(REPO / "experiments"))
    import e1b_primary as B   # noqa: E402  helpers only (allowed by the brief); never run as a script
    _, null, _ = fixture_dirs
    cache = dict(L.load("e1b", null))
    chans = sorted({c for _, chs in C.rungs() for c in chs})
    rng = np.random.default_rng(4)
    for c in chans[:4]:                                         # gaps early on, so starts move
        key = "c:" + c
        if key in cache:
            y = np.array(cache[key], float)
            y[rng.random(y.shape) < 0.15] = np.nan
            cache[key] = y
    ok, n, bad = R.start_base_check(B, cache, chans)
    assert ok and n > 0 and bad == 0, (n, bad)


def test_math_selftest_passes():
    assert all(ok for _, ok in R.math_selftest())


def test_no_pycache():
    assert not list(HERE.rglob("__pycache__"))
