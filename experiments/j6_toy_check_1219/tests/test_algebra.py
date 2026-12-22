import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for the J6 toy's exact-gradient algebra, its step mechanics and its use of TRL's lines (DESIGN CHECK helper
tests). Synthetic only: no run data, no model. Run from the repository root:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/j6_toy_check_1219/tests -q
"""
import itertools  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import toy as T  # noqa: E402

TOYS = {"T1": T.make_t1(), "T2": T.make_t2()}


def _theta(name, seed):
    tree, ref, _ = TOYS[name]
    return ref + np.random.default_rng(seed).normal(0.0, 0.8, ref.size)


def _logpi_torch(tree, th):
    lp = torch.log_softmax(th.reshape(tree.nn, tree.V), dim=-1)
    out = []
    for pth in tree.paths:
        out.append(sum(lp[j, a] for j, a in pth))
    return torch.stack(out)


@pytest.mark.parametrize("name", ["T1", "T2"])
def test_scores_and_kl_terms_match_autograd(name):
    tree, ref, _ = TOYS[name]
    theta = _theta(name, 1)
    S = tree.scores(theta)
    H, seq = tree.klterms(theta, ref)
    lpr = tree.logP(ref)
    for k, pth in enumerate(tree.paths):
        th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        g = torch.autograd.grad(_logpi_torch(tree, th)[k], th)[0].numpy()
        assert np.abs(g - S[k]).max() < 1e-12
        th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        lp = torch.log_softmax(th.reshape(tree.nn, tree.V), dim=-1)
        surrogate = sum(float(lp[j, a].detach() - lpr[j, a]) * lp[j, a] for j, a in pth)
        h = torch.autograd.grad(surrogate, th)[0].numpy()
        assert np.abs(h - H[k]).max() < 1e-12
        assert abs(seq[k] - sum(tree.logP(theta)[j, a] - lpr[j, a] for j, a in pth)) < 1e-12


@pytest.mark.parametrize("name", ["T1", "T2"])
def test_pi_sums_to_one_and_gate_rate(name):
    tree, ref, _ = TOYS[name]
    theta = _theta(name, 2)
    pi = tree.pi(theta)
    assert abs(pi.sum() - 1.0) < 1e-12
    assert abs(pi[tree.passk].sum() - tree.Zn(theta)[0]) < 1e-12


@pytest.mark.parametrize("name", ["T1", "T2"])
def test_grad_log_Z_analytic_equals_autograd(name):
    tree, ref, _ = TOYS[name]
    theta = _theta(name, 3)
    ex = T.Exact(tree, theta, ref)
    cf = T.closed_forms(tree, theta, ref)
    assert np.abs(ex.glogZ - cf["glogZ"]).max() < 1e-12


@pytest.mark.parametrize("name", ["T1", "T2"])
def test_tilt_path_keeps_q_and_p0_and_d_is_its_tangent(name):
    tree, ref, _ = TOYS[name]
    theta = _theta(name, 4)
    pi = tree.pi(theta)
    Z = pi[tree.passk].sum()
    for c in (-2.0, -0.3, 0.7, 2.5):
        th = tree.tilt(theta, c)
        pc = tree.pi(th)
        Zc = pc[tree.passk].sum()
        assert abs(Zc - Z * math.exp(c) / (Z * math.exp(c) + 1 - Z)) < 1e-12
        assert np.abs(pc[tree.passk] / Zc - pi[tree.passk] / Z).max() < 1e-12
        assert np.abs(pc[tree.failk] / (1 - Zc) - pi[tree.failk] / (1 - Z)).max() < 1e-12
        h = 1e-6
        fd = (tree.tilt(theta, c + h) - tree.tilt(theta, c - h)) / (2 * h)
        d = tree.Zafter(th).reshape(-1)
        assert np.abs(fd - d).max() < 1e-8


def test_multisets_and_probabilities():
    p = np.array([0.5, 0.3, 0.2])
    C = T.multisets(5, 3)
    assert C.shape == (math.comb(7, 2), 3) and (C.sum(axis=1) == 5).all()
    P = T.mult_probs(C, p)
    assert abs(P.sum() - 1.0) < 1e-12
    assert np.abs(P @ C - 5 * p).max() < 1e-12
    assert T.multisets(0, 4).shape == (1, 4)


def test_m_probs_and_expected_rounds():
    for Z in (0.05, 0.1, 0.3, 0.6):
        Pm = T.m_probs(Z)
        assert abs(Pm.sum() - 1.0) < 1e-12 and (Pm >= 0).all()
        # E[rounds] = sum_k k P(rounds = k), with P(rounds <= k) = P(Binomial(8k, Z) >= 8) for k < 8
        cdf = [0.0] + [1.0 - T.binom_pmf(8 * k, Z)[:8].sum() for k in range(1, 8)] + [1.0]
        er = sum(k * (cdf[k] - cdf[k - 1]) for k in range(1, 9))
        assert abs(er - T.expected_rounds(Z)) < 1e-12


def _brute(tree, ex, m, w_fill):
    """Brute force over ordered tuples: accepted iid q (m rows), fill iid p0 (8 - m rows)."""
    pk, fk = tree.passk, tree.failk
    rp = tree.r[pk]
    pg = {"stock": np.zeros(tree.P), "override": np.zeros(tree.P)}
    kl = {"stock": np.zeros(tree.P), "override": np.zeros(tree.P)}
    for acc in itertools.product(range(len(pk)), repeat=m):
        pa = float(np.prod(ex.q[list(acc)])) if m else 1.0
        acc = list(acc)
        ta = int(tree.n[pk][acc].sum()) if m else 0
        if m >= 2:
            r = rp[acc]
            sd = r.std(ddof=1)
            A = (r - r.mean()) / (sd + T.EPS)
            num = (A[:, None] * ex.SQ[acc]).sum(axis=0)
        else:
            num = np.zeros(tree.P)
        klacc = ex.H[pk][acc].sum(axis=0) if m else np.zeros(tree.P)
        pg["override"] += pa * (-num) / max(ta, 1)
        kl["override"] += pa * T.BETA * klacc / max(ta, 1)
        for fil in itertools.product(range(len(fk)), repeat=T.NGEN - m) if w_fill else [()]:
            pf = float(np.prod(ex.p0[list(fil)])) if fil else 1.0
            tf = int(tree.n[fk][list(fil)].sum()) if fil else 0
            klf = ex.H[fk][list(fil)].sum(axis=0) if fil else np.zeros(tree.P)
            pg["stock"] += pa * pf * (-num) / (ta + tf)
            kl["stock"] += pa * pf * T.BETA * (klacc + klf) / (ta + tf)
    return pg, kl


def test_exact_matches_brute_force_t1_every_m():
    tree, ref, states = TOYS["T1"]
    theta = states["S2"]
    ex = T.Exact(tree, theta, ref)
    tot_pg = {"stock": np.zeros(tree.P), "override": np.zeros(tree.P)}
    tot_kl = {"stock": np.zeros(tree.P), "override": np.zeros(tree.P)}
    for m in range(T.NGEN + 1):
        pg, kl = _brute(tree, ex, m, True)
        part = ex.pg_m(m)
        for v in ("stock", "override"):
            assert np.abs(part[v] - pg[v]).max() < 1e-12, (m, v)
            tot_pg[v] += ex.Pm[m] * pg[v]
            tot_kl[v] += ex.Pm[m] * kl[v]
    epg, ekl = ex.pg(), ex.kl()
    for v in ("stock", "override"):
        assert np.abs(epg[v] - tot_pg[v]).max() < 1e-12
        assert np.abs(ekl[v] - tot_kl[v]).max() < 1e-12


def test_exact_matches_brute_force_t2_m7():
    tree, ref, states = TOYS["T2"]
    ex = T.Exact(tree, states["S2"], ref)
    pg, kl = _brute(tree, ex, 7, True)
    part = ex.pg_m(7)
    for v in ("stock", "override"):
        assert np.abs(part[v] - pg[v]).max() < 1e-12
    st = T.BETA * (ex.alpha[7] @ ex.H[tree.passk] + ex.gamma[7] @ ex.H[tree.failk])
    ov = T.BETA * (ex.alpha_o[7] @ ex.H[tree.passk])
    assert np.abs(st - kl["stock"]).max() < 1e-12
    assert np.abs(ov - kl["override"]).max() < 1e-12


def test_select_built_capped_step():
    tree = TOYS["T2"][0]
    rows, fill, m, rounds, capped = T.select(T.t2_draws(tree, T.c5_draws()), tree.g)
    assert [tree.text(k) for k in rows[0]] == ["AAA", "AE", "E", "BBB", "ABA", "BE", "ABE", "BAE"]
    assert [int(x) for x in fill[0]] == [1, 0, 1, 1, 1, 1, 0, 0]
    assert int(m[0]) == 3 and int(rounds[0]) == 8 and bool(capped[0])


def test_select_uncapped_keeps_earliest_passes_in_order():
    tree = TOYS["T2"][0]
    names = (["AE", "E", "AAE", "BBB", "ABE", "BE", "BAE", "AE"] + ["BBB", "AAE", "AE", "AE", "E", "AE", "AE", "AE"]
             + ["AE"] * 48)
    rows, fill, m, rounds, capped = T.select(T.t2_draws(tree, names), tree.g)
    assert [tree.text(k) for k in rows[0]] == ["AE", "AAE", "ABE", "BAE", "AE", "AAE", "AE", "AE"]
    assert not fill.any() and int(m[0]) == 8 and int(rounds[0]) == 2 and not bool(capped[0])
    rows, fill, m, rounds, capped = T.select(T.t2_draws(tree, ["AE"] * 64), tree.g)
    assert int(rounds[0]) == 1 and not bool(capped[0])


def test_trl_advantages_against_float64():
    trl = T.TRL()
    rw = [0.5, None, 0.7, 0.9, None, 0.1, 0.3, 0.2] + [0.4, None, None, None, None, None, None, None]
    adv, std = trl.advantages(rw)
    a = adv.numpy().astype(np.float64)
    r = np.array([np.float32(x) for x in rw[:8] if x is not None], dtype=np.float64)
    want = (r - r.mean()) / (r.std(ddof=1) + 1e-4)
    got = a[:8][[x is not None for x in rw[:8]]]
    assert np.abs(got - want).max() < 1e-5
    assert (a[[1, 4]] == 0.0).all()
    assert (a[8:] == 0.0).all() and math.isnan(float(std[8]))


@pytest.mark.parametrize("name", ["T1", "T2"])
def test_trl_loss_lines_give_the_hand_gradients(name):
    """One group: PG gradient = -(1/N) sum A grad log pi; KL gradient = (beta/N) sum H; ratio exactly 1."""
    trl = T.TRL()
    tree, ref, states = TOYS[name]
    theta = states["S1"]
    rng = np.random.default_rng(5)
    pi = tree.pi(theta)
    rows, fill, m, rounds, capped = T.sample_steps(rng, pi, tree.g, 3)
    b = tree.batch(rows, fill)
    adv, _ = trl.advantages(b.rewards)
    th = torch.tensor(theta, dtype=torch.float64).reshape(1, tree.nn, tree.V).expand(3, -1, -1).clone()
    th.requires_grad_(True)
    rf = torch.tensor(ref, dtype=torch.float64).reshape(1, tree.nn, tree.V).expand(3, -1, -1).clone()
    S = tree.scores(theta)
    H, _ = tree.klterms(theta, ref)
    for tm in (None, b.tmask):
        g_pg, ns, N = T.run_grad(trl, tree, th, rf, b, adv, 0.0, tm)
        g_kl, _, _ = T.run_grad(trl, tree, th, rf, b, torch.zeros_like(adv), T.BETA, tm)
        a64 = adv.double().numpy().reshape(3, 8)
        w = np.ones((3, 8)) if tm is None else (~fill).astype(float)
        assert (N == (tree.n[rows] * w).sum(axis=1)).all()
        Nd = np.maximum(N, 1)
        assert np.abs(g_pg + (a64[:, :, None] * S[rows]).sum(axis=1) / Nd[:, None]).max() < 1e-12
        assert np.abs(g_kl - T.BETA * (w[:, :, None] * H[rows]).sum(axis=1) / Nd[:, None]).max() < 1e-12
        assert bool((ns["coef_1"] == 1.0).all())


@pytest.mark.parametrize("name", ["T1", "T2"])
def test_q_form_differs_by_the_shared_grad_log_Z_term(name):
    trl = T.TRL()
    tree, ref, states = TOYS[name]
    theta = states["S2"]
    pi = tree.pi(theta)
    rows, fill, m, rounds, capped = T.sample_steps(np.random.default_rng(6), pi, tree.g, 4)
    b = tree.batch(rows, fill)
    th = torch.tensor(theta, dtype=torch.float64).reshape(1, tree.nn, tree.V).expand(4, -1, -1).clone()
    th.requires_grad_(True)
    rf = torch.tensor(ref, dtype=torch.float64).reshape(1, tree.nn, tree.V).expand(4, -1, -1).clone()
    cf = T.closed_forms(tree, theta, ref)
    adv = torch.from_numpy(np.random.default_rng(7).normal(size=32).astype(np.float32))   # not centred
    adv = torch.where(torch.from_numpy(b.acc), adv, torch.zeros_like(adv))
    g_pi, _, N = T.run_grad(trl, tree, th, rf, b, adv, 0.0, None)
    g_q, _, _ = T.run_grad(trl, tree, th, rf, b, adv, 0.0, None, qform=True)
    sA = adv.double().numpy().reshape(4, 8).sum(axis=1)
    assert np.abs(g_pi - g_q + (sA / N)[:, None] * cf["glogZ"][None, :]).max() < 1e-12


@pytest.mark.parametrize("name", ["T1", "T2"])
def test_formula_matches_the_sequence_level_estimator(name):
    tree, ref, _ = TOYS[name]
    theta = _theta(name, 8)
    ex = T.Exact(tree, theta, ref)
    cf = T.closed_forms(tree, theta, ref)
    lhs = ex.q @ (ex.seq[tree.passk][:, None] * ex.S[tree.passk])
    assert np.abs(lhs - T.formula_F(cf)).max() < 1e-12
    # the fill side, by the same algebra
    lhs0 = ex.p0 @ (ex.seq[tree.failk][:, None] * ex.S[tree.failk])
    assert np.abs(lhs0 - T.formula_F0(cf)).max() < 1e-12


def test_t1_pull_is_the_formula_on_the_path():
    tree, ref, states = TOYS["T1"]
    theta = states["S1"]
    ex = T.Exact(tree, theta, ref)
    cf = T.closed_forms(tree, theta, ref)
    pull = T.Pull(tree, theta, ref, ex)
    for Zt in (0.05, 0.3, 0.6, 0.9):
        c = pull.c_of(Zt)
        assert abs(pull.f(c) - (cf["KLq"] + math.log(Zt / cf["R"]))) < 1e-10


def test_t2_pull_without_divisor_has_the_closed_form():
    tree, ref, states = TOYS["T2"]
    theta = states["S2"]
    ex = T.Exact(tree, theta, ref)
    pull = T.Pull(tree, theta, ref, ex)
    for Zt in (0.05, 0.3, 0.6, 0.9):
        c = pull.c_of(Zt)
        assert abs(pull.f_nodiv(c) - pull.f_nodiv_closed(c)) < 1e-12
