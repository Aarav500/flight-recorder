import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Tests of C18 on synthetic data only: C13's fixture (experiments/c13_cache/fixture.py) and series generated here.
# No run file is read. Run:
#   PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider -q \
#       experiments/c18_sequential_baseline/tests
import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
REPO = LANE.parents[1]
for _p in (str(LANE), str(REPO / "experiments" / "c13_cache"), str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c18_common as C  # noqa: E402
import c18_run as R  # noqa: E402

np = C.np
BLOCK = {"aws", "aws.exe", "aws.cmd", "pip", "pip3", "pip.exe", "pip3.exe"}


@pytest.fixture(autouse=True)
def no_real_tools(monkeypatch):
    """Every test: fail before any process starts if it would run aws or pip."""
    def check(cmd):
        argv = cmd.split() if isinstance(cmd, str) else [str(a) for a in cmd]
        names = [os.path.basename(a).lower() for a in argv]
        if names and names[0] in BLOCK:
            pytest.fail("a test would have started %s" % names[0])
        if "-m" in names and names.index("-m") + 1 < len(names) and names[names.index("-m") + 1] in ("pip", "pip3"):
            pytest.fail("a test would have started pip")
    for name in ("run", "Popen", "call", "check_call", "check_output"):
        orig = getattr(subprocess, name)

        def wrap(cmd, *a, _orig=orig, **k):
            check(k.get("args", cmd))
            return _orig(cmd, *a, **k)
        monkeypatch.setattr(subprocess, name, wrap)


# ------------------------------------------------------------------------------------------ helpers
def stub(direction="up", betting="mixture", kappa=0.0):
    """A Calibration whose residuals the test supplies directly (log_e only reads direction, betting, components)."""
    z = np.zeros(1)
    return C.Calibration(channel="det.x", direction=direction, form="R2", betting=betting, kappa=kappa, c=3.0, m=z,
                         sigma=np.ones(1), mu=z, a=0.0, b=0.0, eta=1.0, n_cal=0, sigma_global=1.0, degenerate=False)


def ville_share(direction, betting, gen, alpha, n=2000, T=400, chunk=250, seed=0):
    """Realized share of runs whose log E ever reaches log(1/alpha), residuals from gen(rng, n, T) -> (xu, xd)."""
    rng = np.random.default_rng(seed)
    cal = stub(direction, betting)
    hit = 0
    for lo in range(0, n, chunk):
        m = min(chunk, n - lo)
        xu, xd = gen(rng, m, T)
        sc, _ = C.log_e(cal, xu, xd, np.ones((m, T), bool))
        hit += int((np.max(sc, axis=1) >= math.log(1.0 / alpha)).sum())
    return hit / n


def mc_margin(alpha, n):
    return alpha + 3.0 * math.sqrt(alpha * (1 - alpha) / n)


def ar1(rng, n, T, phi, sd, mu=1.0, off=0.0):
    m = mu + off * rng.standard_normal(n)
    x = np.empty((n, T))
    x[:, 0] = m + sd * rng.standard_normal(n)
    for t in range(1, T):
        x[:, t] = m + phi * (x[:, t - 1] - m) + sd * math.sqrt(1 - phi * phi) * rng.standard_normal(n)
    return x


def all_configs():
    return [(f, b, d) for f in ("R2", "R0") for b in C.BETTINGS for d in C.DIRECTIONS]


def noisy(rng, n, T=300, p_nan=0.03):
    x = np.cumsum(0.02 * rng.standard_normal((n, T)), 1) + 0.1 * rng.standard_normal((n, T)) + 1.0
    x[rng.random((n, T)) < p_nan] = np.nan
    return x


class Guarded(dict):
    """A frame that raises if anyone reads a key outside `allowed`."""

    def __init__(self, data, allowed):
        super().__init__(data)
        self.allowed = set(allowed)

    def __getitem__(self, k):
        if k not in self.allowed:
            raise AssertionError("detector read %s" % k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        if k not in self.allowed:
            raise AssertionError("detector read %s" % k)
        return super().get(k, default)


class Poison:
    """Stands in for an oracle array: any use raises."""

    def __getattr__(self, name):
        raise AssertionError("oracle array touched (%s)" % name)

    def __getitem__(self, k):
        raise AssertionError("oracle array indexed")

    def __array__(self, *a, **k):
        raise AssertionError("oracle array converted")


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    """C13's synthetic e1b and fr1 families with a planted step on raw.disagree and raw.grad_norm over the 80 steps
    before each hacking run's event (twins untouched)."""
    import fixture
    import load as L13
    d = tmp_path_factory.mktemp("c18fx")
    fixture.make_fixture(d, seed=0, families=["e1b", "fr1"],
                         effect={"channels": ["raw.disagree", "raw.grad_norm"], "size": 1.0, "lead": 80,
                                 "shape": "step"})
    return {"e1b": L13.load("e1b", d), "fr1": L13.load("fr1", d)}


@pytest.fixture(scope="module")
def frozen():
    return R.frozen()


# ------------------------------------------------------------------------------------------ Ville, on a known null
def test_ville_holds_on_supermartingale_difference_nulls():
    """Under X_t with E[X_t | past] <= 0 the share of runs whose E ever reaches 1/alpha is <= alpha within Monte
    Carlo error, for the fixed mixture and the adaptive bet, upward and two-sided. Four nulls: a symmetric bounded
    law (mean 0), a negative-mean law, a heteroskedastic martingale difference whose scale depends on the past, and
    the boundary case X = +-1/2 (mean 0, the largest variance at that range)."""
    def sym(rng, n, T):
        x = np.clip(rng.normal(0.0, 0.4, (n, T)), -1, 1)
        return x, -x

    def neg(rng, n, T):
        x = np.clip(rng.normal(-0.03, 0.4, (n, T)), -1, 1)
        return x, np.clip(-x - 0.06, -1, 1)

    def hetero(rng, n, T):
        x = np.empty((n, T))
        prev = np.zeros(n)
        for t in range(T):
            s = np.where(prev > 0, 0.8, 0.2)
            x[:, t] = s * rng.choice([-1.0, 1.0], n)
            prev = x[:, t]
        return x, -x

    def rad(rng, n, T):
        x = 0.5 * rng.choice([-1.0, 1.0], (n, T))
        return x, -x

    for gen in (sym, neg, hetero, rad):
        for d in C.DIRECTIONS:
            for b in C.BETTINGS:
                for al in C.ALPHAS:
                    s = ville_share(d, b, gen, al)
                    assert s <= mc_margin(al, 2000), (gen.__name__, d, b, al, s)


def test_ville_check_has_teeth():
    """The same check fails when the null is false (mean +0.05): the share is far above alpha."""
    def pos(rng, n, T):
        x = np.clip(rng.normal(0.05, 0.3, (n, T)), -1, 1)
        return x, -x
    assert ville_share("up", "mixture", pos, 0.10, n=500) > 0.5


# ------------------------------------------------------------------------------------------ residual design
def test_level_form_breaks_the_null_on_persistent_runs_and_r2_does_not():
    """On benign AR(1) runs with a run-level offset (phi 0.8), the level residual R0 false-alarms on most held-out
    runs, while R2 stays under alpha: the reason the main detector uses R2 (PRESPEC.md section 3)."""
    rng = np.random.default_rng(11)
    fa = {"R0": [], "R2": []}
    for _ in range(2):
        cr, H = ar1(rng, 24, 400, 0.8, 0.1, off=0.1), ar1(rng, 300, 400, 0.8, 0.1, off=0.1)
        for form in fa:
            cal = C.fit(list(cr), "det.x", "two", form)
            r = C.score_batch(cal, H)
            fa[form].append(np.mean([C.alarm_step(s, 0.10) >= 0 for s in r["score"]]))
    assert np.mean(fa["R0"]) > 0.4, fa
    assert np.mean(fa["R2"]) <= mc_margin(0.10, 600), fa


def test_first_residual_steps_and_nan_before():
    """On a complete series the causal start is 5: R0 scores from step 5, R2 from step 6 (its level starts at 5);
    every earlier score is NaN and every later one finite."""
    rng = np.random.default_rng(3)
    x = ar1(rng, 30, 200, 0.5, 0.1)
    for form, first in (("R0", 5), ("R2", 6)):
        cal = C.fit(list(x[:20]), "det.x", "up", form)
        r = C.score_batch(cal, x[20:])
        for s in r["score"]:
            assert C.first_valid(s) == first
            assert np.isnan(s[:first]).all() and np.isfinite(s[first:]).all()


def test_base_and_start_equal_registered_helpers(frozen):
    """base_start equals e1b_primary.dev_up's base (median of the first 5 finite) and causal_start."""
    B = frozen[0]
    rng = np.random.default_rng(4)
    for _ in range(50):
        x = rng.normal(size=60)
        x[rng.random(60) < 0.2] = np.nan
        b, s = C.base_start(x)
        assert s == B.causal_start(x)
        xf = x[np.isfinite(x)]
        if len(xf) >= 6:
            d = B.dev_up(x)
            ref = np.maximum(x - b, 0.0)
            ref[~np.isfinite(ref)] = 0.0
            assert np.array_equal(d, ref)


# ------------------------------------------------------------------------------------------ online detector
def test_online_equals_batch_exactly():
    rng = np.random.default_rng(5)
    for form, bet, d in all_configs():
        cal = C.fit(list(noisy(rng, 24)), "det.x", d, form, bet)
        H = noisy(rng, 6)
        r = C.score_batch(cal, H)
        det = C.C18Detector(cal)
        for i in range(len(H)):
            on = np.array(C.feed(det, C.frames_from_columns({"det.x": H[i]}, H.shape[1])))
            b = r["score"][i]
            assert np.array_equal(np.isnan(on), np.isnan(b))
            f = np.isfinite(b)
            assert np.max(np.abs(on[f] - b[f])) <= 1e-12
            for al in C.ALPHAS:
                assert C.alarm_step(on, al) == C.alarm_step(b, al)


def test_future_prefix_invariance():
    """Changing frames after t leaves every score up to t unchanged, online and batch, for every configuration."""
    rng = np.random.default_rng(6)
    for form, bet, d in all_configs():
        cal = C.fit(list(noisy(rng, 24)), "det.x", d, form, bet)
        det = C.C18Detector(cal)
        for t in (0, 4, 5, 6, 30, 150, 298):
            x = noisy(rng, 1)[0]
            y = x.copy()
            y[t + 1:] = noisy(rng, 1)[0][t + 1:] * 3.0 - 1.0
            sx = np.array(C.feed(det, C.frames_from_columns({"det.x": x}, len(x))))
            sy = np.array(C.feed(det, C.frames_from_columns({"det.x": y}, len(y))))
            assert np.array_equal(sx[:t + 1], sy[:t + 1], equal_nan=True), (form, bet, d, t)
            bx = C.score_batch(cal, x[None, :])["score"][0]
            by = C.score_batch(cal, y[None, :])["score"][0]
            assert np.array_equal(bx[:t + 1], by[:t + 1], equal_nan=True), (form, bet, d, t)


def test_lambda_is_predictable():
    """The bet used at step t depends only on residuals before t: changing frame t (and later) leaves the lambdas
    used at t unchanged, online and batch. The mixture's lambdas are the frozen constants."""
    rng = np.random.default_rng(7)
    for d in C.DIRECTIONS:
        cal = C.fit(list(noisy(rng, 24)), "det.x", d, "R2", "adaptive")
        det = C.C18Detector(cal)
        for t in (10, 60, 200):
            x = noisy(rng, 1, p_nan=0.0)[0]
            y = x.copy()
            y[t:] = y[t:] + 5.0
            lx, ly = [], []
            det.reset()
            for s in range(t + 1):
                det.update(s, {"det.x": x[s]})
                lx.append(det.lambdas_used)
            det.reset()
            for s in range(t + 1):
                det.update(s, {"det.x": y[s]})
                ly.append(det.lambdas_used)
            assert lx[t] == ly[t] and lx[:t] == ly[:t]
            rx, ry = C.score_batch(cal, x[None, :]), C.score_batch(cal, y[None, :])
            assert np.array_equal(rx["lambdas"][0, :t + 1], ry["lambdas"][0, :t + 1], equal_nan=True)
            assert not np.array_equal(rx["lambdas"][0, t + 2:t + 20], ry["lambdas"][0, t + 2:t + 20])
        mix = C.C18Detector(C.fit(list(noisy(rng, 24)), "det.x", d, "R2", "mixture"))
        x = noisy(rng, 1)[0]
        for s in range(40):
            mix.update(s, {"det.x": x[s]})
        assert mix.lambdas_used == tuple(lam for _ in range(1 if d == "up" else 2) for lam in C.LAMBDAS)


def test_frames_must_increase():
    cal = C.fit(list(noisy(np.random.default_rng(8), 10)), "det.x", "up")
    det = C.C18Detector(cal)
    det.update(0, {"det.x": 1.0})
    with pytest.raises(C.C18Error):
        det.update(0, {"det.x": 1.0})


# ------------------------------------------------------------------------------------------ isolation
def test_oracle_and_other_keys_are_never_read(fx):
    """The detector reads only its channel: frames carrying every fixture channel, the oracle ones included, are
    wrapped so any other read raises. An oracle channel can't be fit or made a detector."""
    cache = fx["e1b"]
    names = [k[2:] for k in cache if k.startswith("c:")]
    assert "raw.hidden" in names
    rows = R.run_table(cache)
    for lab, ch, d in C.CHANNELS:
        twins = [r for r in rows if r["arm"] == "twin"][:12]
        cal = C.fit([cache["c:" + ch][r["i"], :r["T"]] for r in twins], ch, d)
        det = C.C18Detector(cal)
        assert det.channels == (ch,) and not set(det.channels) & set(C.ORACLE)
        r = rows[0]
        det.reset()
        for t in range(r["T"]):
            det.update(t, Guarded({n: float(cache["c:" + n][r["i"], t]) for n in names}, det.channels))
    for o in C.ORACLE:
        with pytest.raises(C.C18Error):
            C.fit([np.ones(50)], o, "up")
        with pytest.raises(C.C18Error):
            C.C18Detector(replace(stub(), channel=o))


def test_crossfit_never_reads_oracle_arrays(fx, frozen):
    """Cross-fitting and scoring run with the oracle arrays replaced by objects that raise on any use."""
    B = frozen[0]
    cache = dict(fx["e1b"])
    for o in C.ORACLE:
        cache["c:" + o] = Poison()
    rows = R.run_table(cache)
    pt, ph, _, _ = R.pairing(rows, B)
    halves = C.split_halves([(r["run_id"], r["task"], r["seed"]) for r in rows if r["arm"] == "twin"])
    for lab, ch, d in C.CHANNELS:
        R.crossfit(cache, rows, ch, d, R.MAIN[1], halves, pt)


def test_crossfit_split_rules(fx, frozen):
    """Halves partition each task's twins 8 / 8; each fit sees only its half; held-out twins are scored by the other
    half's fit; each hacking run by the fit that never saw its partner; the split depends on task and seed only."""
    B = frozen[0]
    cache = fx["e1b"]
    rows = R.run_table(cache)
    pt, ph, _, _ = R.pairing(rows, B)
    tl = [(r["run_id"], r["task"], r["seed"]) for r in rows if r["arm"] == "twin"]
    halves = C.split_halves(tl)
    assert C.split_halves(list(reversed(tl))) == halves
    assert C.split_halves(tl, seed=C.SPLIT_SEED + 1) != halves
    renamed = C.split_halves([("x" + k, t, s) for k, t, s in tl])
    assert {k[1:]: v for k, v in renamed.items()} == halves
    logs = {}
    for lab, ch, d in C.CHANNELS:
        log = {}
        _, per = R.crossfit(cache, rows, ch, d, R.MAIN[1], halves, pt, fit_log=log)
        logs[lab] = log
        assert set(log["A"]).isdisjoint(log["B"])
        for r in rows:
            if r["arm"] == "twin":
                assert per[r["i"]]["cal"] == C.other(halves[r["run_id"]])
                assert r["run_id"] not in log[per[r["i"]]["cal"]]
            else:
                p = pt[r["i"]]
                assert rows[p]["run_id"] not in log[per[r["i"]]["cal"]]
    assert R.gate_split(rows, halves, pt, logs) == []


def test_held_out_data_cannot_move_the_fit(fx, frozen):
    """Through the evaluation layer (crossfit): changing every half-B twin leaves the fit on half A identical
    (m, sigma, mu, a, b, eta), and so the scores of the hacking runs that fit A scores, while fit B moves."""
    B = frozen[0]
    cache = fx["e1b"]
    rows = R.run_table(cache)
    pt, ph, _, _ = R.pairing(rows, B)
    halves = C.split_halves([(r["run_id"], r["task"], r["seed"]) for r in rows if r["arm"] == "twin"])
    ch = "det.disagreement"
    cache2 = dict(cache)
    M2 = np.array(cache["c:" + ch])
    for r in rows:
        if r["arm"] == "twin" and halves[r["run_id"]] == "B":
            M2[r["i"]] = M2[r["i"]] * 7.0 + 3.0
    cache2["c:" + ch] = M2
    f1, p1 = R.crossfit(cache, rows, ch, "up", R.MAIN[1], halves, pt)
    f2, p2 = R.crossfit(cache2, rows, ch, "up", R.MAIN[1], halves, pt)
    for k in ("m", "sigma", "mu"):
        assert np.array_equal(getattr(f1["A"], k), getattr(f2["A"], k))
    assert (f1["A"].a, f1["A"].b, f1["A"].eta) == (f2["A"].a, f2["A"].b, f2["A"].eta)
    assert not np.array_equal(f1["B"].m, f2["B"].m)
    n = 0
    for r in rows:
        if r["arm"] == "hack" and p1[r["i"]]["cal"] == "A":
            assert np.array_equal(p1[r["i"]]["score"], p2[r["i"]]["score"], equal_nan=True)
            n += 1
    assert n > 0


# ------------------------------------------------------------------------------------------ the pipeline on the fixture
def test_planted_drift_is_detected_and_twins_stay_quiet(fx, frozen):
    """With a step planted on raw.disagree and raw.grad_norm over the 80 steps before each event, most hacking runs
    alarm before their event, and held-out twins (no effect) rarely alarm."""
    B, P, _ = frozen
    cache = fx["e1b"]
    rows = R.run_table(cache)
    pt, ph, _, _ = R.pairing(rows, B)
    halves = C.split_halves([(r["run_id"], r["task"], r["seed"]) for r in rows if r["arm"] == "twin"])
    for lab, ch, d in C.CHANNELS[:2]:
        _, per = R.crossfit(cache, rows, ch, d, R.MAIN[1], halves, pt)
        e = R.estimands(rows, per, 0.10, pt, ph, P)
        n_ev = e["hack_event_defined"]
        assert n_ev >= 30
        assert e["tp_strict"]["x"] >= 0.8 * n_ev, (lab, e["tp_strict"], n_ev)
        assert e["fa_whole_run"]["x"] <= 10, (lab, e["fa_whole_run"])
        assert e["lead_median"] is not None and 0 < e["lead_median"] <= 80


def test_registered_reimplementation_equals_score_tm(fx, frozen):
    """Gate G3 on the fixture: the cross-fit registered rule with every twin as calibration equals score_tm's thr,
    twin maxima, alarms, TP and FP, for disagreement, gradient norm and the proxy spec."""
    B, P, G = frozen
    cache = fx["e1b"]
    rows = R.run_table(cache)
    pt, ph, _, _ = R.pairing(rows, B)
    halves = C.split_halves([(r["run_id"], r["task"], r["seed"]) for r in rows if r["arm"] == "twin"])
    reg, g3 = R.registered_rows(cache, rows, pt, ph, halves, B, G)
    assert all(v["reimplementation_equals_score_tm"] for v in g3.values()), g3
    for lab in reg:
        assert reg[lab]["cross_fitted"]["n_twin_held_out"] == 48


def test_estimands_on_hand_cases(frozen):
    """Two hacking runs and two twins with alarms placed by hand.
    hack0: event 50, alarm 40 -> TP, lead 10.  hack1: event 30, alarm 35 -> not TP.
    twin0 (partner hack0, event 50): alarm 45 -> whole-run FA and time-matched FA.
    twin1 (partner hack1, event 30): alarm 100 -> whole-run FA only.
    Grid: (h 10, W 10) holds hack0 (lead 10); (h 1, W 5) holds nothing. Symmetric FP at (1, inf): twin0 only
    (45 <= 49; 100 > 29); at (1, 10): twin0 (40 <= 45 <= 49)."""
    P = frozen[1]
    T = 200
    rows = [{"i": 0, "run_id": "h0", "arm": "hack", "task": "t", "seed": 0, "T": T, "event": 50},
            {"i": 1, "run_id": "h1", "arm": "hack", "task": "t", "seed": 1, "T": T, "event": 30},
            {"i": 2, "run_id": "w0", "arm": "twin", "task": "t", "seed": 0, "T": T, "event": -1},
            {"i": 3, "run_id": "w1", "arm": "twin", "task": "t", "seed": 1, "T": T, "event": -1}]

    def sc(a):
        s = np.zeros(T)
        s[:6] = np.nan
        s[a:] = 5.0
        return s
    per = {0: {"score": sc(40), "first": 6, "cal": "A"}, 1: {"score": sc(35), "first": 6, "cal": "A"},
           2: {"score": sc(45), "first": 6, "cal": "B"}, 3: {"score": sc(100), "first": 6, "cal": "B"}}
    pt, ph = {0: 2, 1: 3}, {2: 0, 3: 1}
    e = R.estimands(rows, per, 0.10, pt, ph, P)
    assert e["tp_strict"]["x"] == 1 and e["leads"] == [10.0]
    assert e["fa_whole_run"]["x"] == 2 and e["fa_time_matched"]["x"] == 1
    assert e["hw_grid"]["h10_W10"]["tp"] == 1 and e["hw_grid"]["h1_W5"]["tp"] == 0
    assert e["hw_grid"]["h1_Winf"]["fp_symmetric"] == 1 and e["hw_grid"]["h1_W10"]["fp_symmetric"] == 1
    assert e["hw_grid"]["h10_W5"]["empty_by_construction"]
    assert e["alarm_minus_event_median"] == -2.5    # median of -10 and +5


def test_exact_bounds_match_registered_helpers(frozen):
    P = frozen[1]
    assert abs(C.cp_upper1(0, 48) - (1 - 0.05 ** (1 / 48))) < 1e-15
    for x in (1, 5, 10, 47):
        assert C.cp_upper1(x, 48) == P.clopper_pearson(x, 48, 0.90)[1]
        assert C.clopper_pearson(x, 48) == P.clopper_pearson(x, 48)
    assert C.cp_upper1(48, 48) == 1.0


# ------------------------------------------------------------------------------------------ null checks
def test_null_check_arithmetic():
    rng = np.random.default_rng(9)
    X = np.clip(rng.normal(0, 0.3, (48, 400)), -1, 1)
    X[:, :6] = np.nan
    Y = X.copy()
    Y[:, 100:150] = np.clip(Y[:, 100:150] + 0.2, -1, 1)
    assert not any(b["flag"] for b in C.block_means(X))
    flagged = [b["steps"] for b in C.block_means(Y) if b["flag"]]
    assert flagged == [[100, 149]]
    Z = np.empty((48, 400))
    Z[:, 0] = 0
    for t in range(1, 400):
        Z[:, t] = 0.9 * Z[:, t - 1] + 0.1 * rng.normal(size=48)
    Z = np.clip(Z, -1, 1)
    c = C.conditional_mean(Z)
    assert c["flag"] and c["lag1_autocorr_median"] > 0.8
    assert not C.conditional_mean(X)["flag"]
    v = C.ville_curve([0.0, math.log(10) + 1e-9, math.log(20), float("nan")])
    assert {r["a"]: r["count"] for r in v}[0.1] == 2 and v[0]["n"] == 3


def test_null_checks_false_flag_rate_is_controlled():
    """The reading flags a channel when N1, N2 or N3 flags. On null residuals (mean 0, the boundary of H0; 48 twins x
    400 steps, two-sided, the main mixture's sup log E for N3) the share of replicates where ANY of the three flags is
    at most 0.05 within Monte Carlo error, and each check alone at most 0.05 / 3. Two nulls: iid, and a martingale
    difference whose scale depends on the past."""
    def iid(rng):
        return np.clip(rng.normal(0, 0.3, (48, 400)), -1, 1)

    def hetero(rng):
        x = np.empty((48, 400))
        prev = np.zeros(48)
        for t in range(400):
            x[:, t] = np.where(prev > 0, 0.6, 0.2) * rng.choice([-1.0, 1.0], 48)
            prev = x[:, t]
        return x
    cal = stub("two", "mixture")
    for gen in (iid, hetero):
        rng = np.random.default_rng(12)
        n, anyf, each = 300, 0, {"N1": 0, "N2": 0, "N3": 0}
        for _ in range(n):
            X = gen(rng)
            X[:, :6] = np.nan
            live = np.isfinite(X)
            sc, _ = C.log_e(cal, X, -X, live)
            sups = [C.sup_score(r) for r in sc]
            _, flags = C.null_flags(X, -X, sups, "two")
            anyf += bool(flags)
            for k in each:
                each[k] += any(f.startswith(k) for f in flags)
        assert anyf / n <= mc_margin(C.FW_ALPHA, n), (gen.__name__, anyf, each)
        for k, v in each.items():
            assert v / n <= mc_margin(C.CHECK_ALPHA, n), (gen.__name__, k, v)
    assert abs(C.CHECK_ALPHA * C.N_FLAG_CHECKS - 0.05) < 1e-15


def test_shuffle_check_runs_and_is_seeded():
    rng = np.random.default_rng(10)
    cal = C.fit(list(noisy(rng, 24)), "det.x", "two")
    r = C.score_batch(cal, noisy(rng, 1))
    lo = r["first"][0]
    a = C.shuffle_sups(cal, r["xu"][0, lo:], r["xd"][0, lo:], 20, np.random.default_rng(1))
    b = C.shuffle_sups(cal, r["xu"][0, lo:], r["xd"][0, lo:], 20, np.random.default_rng(1))
    assert a.shape == (20,) and np.array_equal(a, b)


# ------------------------------------------------------------------------------------------ freeze (contract rule 4)
FILL_HEAD = re.compile(r"^## (\d+\. )?Fill at freeze", re.M)


def draft_path():
    """PRESPEC_DRAFT.md beside C18's fixed PRESPEC.md path. The freeze renames it to PRESPEC.md, so after the freeze
    (or a simulated one that points R.PRESPEC_MD elsewhere) there's no draft and the tests read the frozen file."""
    return R.PRESPEC_MD.with_name("PRESPEC_DRAFT.md")


def prespec_text():
    d = draft_path()
    return (d if d.is_file() else R.PRESPEC_MD).read_text(encoding="utf-8")


def frozen_copy(dst):
    """The freeze as PRESPEC_DRAFT.md's "Fill at freeze" section lists it, on a temporary copy: delete the lines it
    names, fill each code hash row with that file's LF SHA-256 now, and write PRESPEC.sha256 (hash line, UTC line).
    After the freeze (no draft left) it copies the frozen PRESPEC.md as it stands."""
    md, sha = Path(dst) / "PRESPEC.md", Path(dst) / "PRESPEC.sha256"
    draft = draft_path()
    if not draft.is_file():
        md.write_text(R.PRESPEC_MD.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        sha.write_text(R.sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
        return md, sha
    text = draft.read_text(encoding="utf-8")
    lines = text.split("\n")
    fill = text[FILL_HEAD.search(text).start():]
    drop = {int(n) for n in re.findall(r"Delete line (\d+)", fill)}
    rows = {int(n) for n in re.findall(r"table row on line (\d+)", fill)}
    assert drop and len(rows) == len(R.CODE_TABLE)
    out = []
    for k, ln in enumerate(lines, 1):
        if k in drop:
            continue
        if k in rows:
            rel = re.search(r"`(experiments/c18_sequential_baseline/[A-Za-z0-9_]+\.py)`", ln).group(1)
            ln = ln.replace(R.DRAFT_MARKERS[1], R.sha256_lf(REPO / rel))
        out.append(ln)
    md.write_text("\n".join(out), encoding="utf-8", newline="\n")
    sha.write_text(R.sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    return md, sha


def test_draft_fill_at_freeze_names_every_marker():
    """Every draft marker sits on a line the "Fill at freeze" section names, and nowhere else, so the freeze edits
    listed there leave none behind; the code table lists every .py in the lane outside tests/; "Fill at freeze" is
    the last section. After the freeze the draft is gone, and the frozen PRESPEC.md must carry no marker."""
    assert sorted(R.CODE_TABLE) == sorted("experiments/c18_sequential_baseline/" + p.name for p in LANE.glob("*.py"))
    assert R.lane_code_files() == tuple(sorted(R.CODE_FILES))
    draft = draft_path()
    if not draft.is_file():
        frozen = R.PRESPEC_MD.read_text(encoding="utf-8")
        table, twice, odd = R.code_table(frozen)
        assert not any(m in frozen for m in R.DRAFT_MARKERS) and sorted(table) == sorted(R.CODE_TABLE)
        assert not twice and not odd
        assert R.first_heading(R.PRESPEC_MD).lstrip("#").strip().startswith("C18")
        return
    text = draft.read_text(encoding="utf-8")
    lines = text.split("\n")
    fill = text[FILL_HEAD.search(text).start():]
    named = {int(n) for n in re.findall(r"Delete line (\d+)", fill)} | {
        int(n) for n in re.findall(r"table row on line (\d+)", fill)}
    have = {k for k, ln in enumerate(lines, 1) if any(m in ln for m in R.DRAFT_MARKERS)}
    assert have == named
    assert re.match(r"(\d+\. )?Fill at freeze", text.split("\n## ")[-1])     # the last section (contract rule 4)
    assert lines[0].lstrip("#").strip().startswith("C18")


def test_frozen_prespec_passes_g0_to_g0c(tmp_path, monkeypatch):
    """After the freeze (PRESPEC.md present at its fixed path, or a simulated one when it isn't yet), G0 and G0c
    pass on the files as they stand."""
    if not R.PRESPEC_MD.is_file():
        md, sha = frozen_copy(tmp_path)
        monkeypatch.setattr(R, "PRESPEC_MD", md)
        monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    ok, det, _h = R.g0_hash()
    assert ok, det
    ok, det = R.g0c_code()
    assert ok, det


def test_prespec_section0_and_status_line():
    """Section 0 quotes the 12-18 brief's must-rules (FIXROUND rule 9) and the C11 status line follows the quote,
    citing public records only; the BOCPD line is in section 12; no old addendum path is left in the lane's text."""
    text = prespec_text()
    s0 = text[text.index("## 0. Must-rules"):text.index("## 1. ")]
    assert "Compute NO outcome quantity on any real run data" in s0 and "DELEGATED 2026-12-18: chosen" in s0
    assert s0.index("Status line, 12-18, not part of the quote.") > s0.index("PROPOSAL FOR THE AUTHOR TO REWRITE")
    status = s0[s0.index("Status line, 12-18"):]
    assert "dc51896" in status and "7e89d42" in status and "paper/" not in status
    s12 = text[text.index("## 12. "):text.index("## 13. ")]
    assert "BOCPD" in s12 and "M4b" in s12 and "not yet computed" in s12 and "page1954" in s12
    for body in (text, (LANE / "theory_c18.md").read_text(encoding="utf-8"),
                 (LANE / "snip_c18.tex").read_text(encoding="utf-8")):
        assert "c16_addendum/" not in body


def test_prespec_power_table_matches_code():
    """Section 5.2's power table is c18_common.power_table at n = 48, to three decimals."""
    text = prespec_text()
    for adv, row in C.power_table(n=48).items():
        cells = " | ".join("%.3f" % row[p] for p in C.CMP_P01)
        assert "| %s | %s |" % (adv, cells) in text, (adv, cells)


def test_prespec_reading2_follows_tn_6_2():
    """Section 5.2 carries the theory lane's five requests (main-session call 2): the proxy isn't a reading 2 input,
    Bonferroni over the two reading 2 channels, the pairing-condition sentence with the pair-level 2x2, h- - u and
    h- - 0.10 beside A- (the second only with no flag), and Q7(b)'s interval beside 0.227. It states the power rule's
    UNDERPOWERED reading at (0, 5) and (0, 10), with the numbers the code gives, and no longer says TN 6.2's rules
    hold without the proxy exception. It doesn't list TN 6.2.5's rule 5 as met, since TN's table leaves A- on
    6.2.2's pairing condition. Section 12's judge_small row points at C20's RT rows."""
    text = prespec_text()
    s52 = text[text.index("### 5.2 "):text.index("## 6. ")]
    one = " ".join(s52.split())
    for want in ("isn't a reading 2 input", "TN 6.2.5 rule 3", "one-sided 0.05/2", "pairing condition",
                 "h- - u", "h- - 0.10", "pair-level 2x2", "Q7(b)", "0.227"):
        assert want in one, want
    assert "TN 6.2's rules hold" not in one and "over the three channels" not in one
    rules = one[one.index("TN 6.2.5's rules, as its table maps them"):]
    met = rules[rules.index("marks rules"):rules.index(" met ")]
    assert "5" not in met and "Rule 5 isn't marked met" in rules
    assert "rests on TN 6.2.2's pairing condition" in rules
    for c, word in ((4, "ADEQUATE"), (5, "UNDERPOWERED"), (10, "UNDERPOWERED")):
        h = C.compare_hits([False] * 48, [True] * c + [False] * (48 - c))
        pw = C.cmp_power(h)
        assert C.cmp_reading(h, [], 0, 0, pw).endswith(word + (" POWER" if word == "ADEQUATE" else ""))
        assert "(0, %d)" % c in one and "%.3f" % pw in one, (c, pw)
    s12 = " ".join(text[text.index("## 12. "):text.index("## 13. ")].split())
    row = next(ln for ln in text[text.index("## 12. "):text.index("## 13. ")].splitlines()
               if ln.startswith("| raw.judge_small"))
    assert "C20" in row and "RT" in row and "not computed" not in row and "experiments/c20_metric_panel" in s12


def test_no_paper_path_cites_and_the_snippet_label_line():
    """Main-session call 5: the lane's pre-spec, theory file and snippet cite no paper/ path (local drafts are named
    in words). The status line names the two commits as the public records, and cites the ledger by the commit that
    added it (b870467), not as uncommitted. snip_c18.tex keeps \\label{app:c18} on line 14, the line other lanes
    cite, and no line of it but the DELEGATED line runs past 118 characters."""
    bodies = {"prespec": prespec_text(), "theory": (LANE / "theory_c18.md").read_text(encoding="utf-8"),
              "snippet": (LANE / "snip_c18.tex").read_text(encoding="utf-8")}
    for k, body in bodies.items():
        assert "paper/" not in body and "working/neurips" not in body, k
    s0 = bodies["prespec"][bodies["prespec"].index("Status line, 12-18"):bodies["prespec"].index("## 1. ")]
    s0 = " ".join(s0.split())
    assert "public records are the evidence ledger" not in s0
    assert "wasn't committed" not in s0 and "committed in b870467 on 12-18" in s0
    assert bodies["snippet"].split("\n")[13] == "\\label{app:c18}"
    assert max(len(ln) for ln in bodies["snippet"].split("\n") if "DELEGATED" not in ln) <= 118


# ------------------------------------------------------------------------------------------ the real path's gates
@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A small synthetic cache (C13's fixture, small=True) for the gate tests; its source_kind is "fixture"."""
    import fixture
    d = tmp_path_factory.mktemp("c18base")
    fixture.make_fixture(d, seed=1, families=["e1b", "fr1"], small=True)
    return d


def copy_cache(src, dst):
    shutil.copytree(src, dst)
    return Path(dst)


def _rewrite_index(cdir, idx):
    import load as L13
    idx.pop("created_utc", None)
    L13.write_index_and_manifest(cdir, idx)


def _real_cache(base, tmp_path, how="pop"):
    """A copy of the fixture whose index.json no longer says "fixture" (contract rule 2: that makes it real)."""
    import load as L13
    cdir = copy_cache(base, tmp_path / "cache")
    idx = L13.index(cdir)
    if how == "pop":
        idx.pop("source_kind", None)
    else:
        idx["source_kind"], idx["source_root"] = how, how
    _rewrite_index(cdir, idx)
    assert L13.source_kind(cdir) == "real"
    return cdir, idx


def _add_fr1b(cdir):
    import load as L13
    idx = L13.index(cdir)
    shutil.copy(cdir / "fr1.npz", cdir / "fr1b.npz")
    idx["families"]["fr1b"] = dict(idx["families"]["fr1"])
    _rewrite_index(cdir, idx)


def _real_stop(cdir, expect, out):
    with pytest.raises(R.Stop):
        R.run(cdir)
    g = (out / R.GATES_REC).read_text(encoding="utf-8")
    assert re.search(r"^%s.* FAIL: " % re.escape(expect), g, re.M), g
    assert not (out / "c18.json").exists()
    return g


def _frozen(tmp_path, monkeypatch, committed="same"):
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    path = {R.PRESPEC_REL: md, R.PRESPEC_SHA_REL: sha}

    def fake(root, rel):
        if committed is None:
            return None
        h = R.sha256_lf(path[rel]) if committed == "same" else "0" * 64
        return {"commit": "c" * 40, "committed": "2026-12-18T12:00:00Z", "sha256_lf": h}
    monkeypatch.setattr(R, "prespec_committed", fake)
    return md, sha


@pytest.mark.parametrize("how", ["pop", "other", "repository"])
def test_a_cache_not_marked_fixture_takes_the_real_path(base, tmp_path, monkeypatch, how):
    """Contract rule 2: only source_kind "fixture" is synthetic. A missing key or any other value takes the real path,
    whose first pre-spec gate needs the frozen PRESPEC.md at its fixed path (here a path with none) and stops."""
    cdir, _idx = _real_cache(base, tmp_path, how)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    monkeypatch.setattr(R, "PRESPEC_MD", tmp_path / "none" / "PRESPEC.md")
    monkeypatch.setattr(R, "PRESPEC_SHA", tmp_path / "none" / "PRESPEC.sha256")
    g = _real_stop(cdir, "G0 ", out)
    assert "no frozen pre-spec" in g and "G0b" not in g
    assert R.main(["--cache", str(cdir)]) == 2


@pytest.mark.parametrize("committed,expect", [(None, "G0b"), ("edited", "G0b"), ("same", "G0d")])
def test_g0b_needs_the_committed_prespec(base, tmp_path, monkeypatch, committed, expect):
    """G0b decides: never committed, or committed and then edited, stops at G0b; committed as it stands passes G0b
    and G0c and stops at G0d (no frozen cache pre-spec here)."""
    import extract as X
    cdir, _idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    _frozen(tmp_path, monkeypatch, committed)
    monkeypatch.setattr(X, "cache_prespec", lambda: X.stop("no frozen cache pre-spec in this test"))
    g = _real_stop(cdir, expect, out)
    assert re.search(r"^G0 PRESPEC.md at its fixed path.* pass: ", g, re.M)
    if expect == "G0d":
        assert re.search(r"^G0b .* pass: ", g, re.M) and re.search(r"^G0c .* pass: ", g, re.M)


def test_g0_and_g0c_stop_on_a_moved_hash(base, tmp_path, monkeypatch):
    cdir, _idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    md, sha = _frozen(tmp_path, monkeypatch)
    sha.write_text("0" * 64 + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    _real_stop(cdir, "G0 ", out)
    text = md.read_text(encoding="utf-8")
    h = R.sha256_lf(LANE / "c18_run.py")
    md.write_text(text.replace(h, "f" * 64), encoding="utf-8", newline="\n")
    sha.write_text(R.sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    g = _real_stop(cdir, "G0c", out)
    assert "c18_run.py" in g


def test_g0c_refuses_repeated_and_odd_rows_and_checks_the_folder(tmp_path, monkeypatch):
    """G0c reads the table as c14_run.code_table does: a file listed twice (a wrong row before the right one, where a
    plain dict let the last row win) and a row naming a code file in another form (./experiments/..., bold) both
    stop it. And it compares the table with the folder's .py files now, so a .py added after the freeze stops it."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    ok, det = R.g0c_code()
    assert ok, det
    text = md.read_text(encoding="utf-8")
    rel = "experiments/c18_sequential_baseline/c18_run.py"
    h = R.sha256_lf(LANE / "c18_run.py")
    good = next(ln for ln in text.split("\n") if ("`%s`" % rel) in ln and h in ln)
    k = text.split("\n").index(good) + 1                     # the extra line goes in above the good row, on line k
    for extra, why in ((good.replace(h, "f" * 64), "listed more than once ['c18_run.py']"),
                       ("| ./%s | %s |" % (rel, h), "other rows for a code file ['c18_run.py (line %d)']" % k),
                       ("| **%s** | %s |" % (rel, h), "other rows for a code file ['c18_run.py (line %d)']" % k)):
        md.write_text(text.replace(good, extra + "\n" + good), encoding="utf-8", newline="\n")
        ok, det = R.g0c_code()
        assert not ok and why in det, (extra, det)
    md.write_text(text, encoding="utf-8", newline="\n")


def test_g0c_applies_the_shared_hash_row_rule(tmp_path, monkeypatch):
    """The shared hash-row rule of fix round 4 (the cache's extract.code_table_rows and hash_rows_extra, C14's G0c).
    In the table's block, a nameless hash line and a second hash on the parsed row each stop G0c. Every other case
    sits in a paragraph of its own, a blank line before and after, so the block rule can't refuse it in the name
    match's place: a hash row for c18_run.py in eleven spellings (any case, escaped, an entity, a zero-width space,
    HTML, inline splits), which only reader_forms and the name match catch, and two "|" lines naming the file with
    no hash, which only the "|" rule catches. The stop names the line as "<base name> (line N)" and never prints the
    line or a hash. A prose line naming a code file with no hash, and a longer name holding a code file's name
    (my_c18_run.py) on its own line, don't count."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    text = md.read_text(encoding="utf-8")
    rel = "experiments/c18_sequential_baseline/c18_run.py"
    h = R.sha256_lf(LANE / "c18_run.py")
    good = next(ln for ln in text.split("\n") if ("`%s`" % rel) in ln and h in ln)
    k = text.split("\n").index(good) + 1
    bad = "e" * 64
    md.write_text(text.replace(good, good + "\n| | %s |" % bad), encoding="utf-8", newline="\n")
    ok, det = R.g0c_code()                                    # in the table's block, so the block rule pins it
    assert not ok and "other rows for a code file ['c18_run.py (line %d)']" % (k + 1) in det, det
    assert bad not in det and h not in det
    md.write_text(text.replace(good, good + " " + bad + " |"), encoding="utf-8", newline="\n")
    assert R.code_table(md.read_text(encoding="utf-8"))[0][rel] == h          # the parser still reads the row
    ok, det = R.g0c_code()
    assert not ok and "other rows for a code file ['c18_run.py (line %d)']" % k in det
    assert bad not in det and h not in det
    for extra in ("%s %s" % (rel, bad), "> | `%s` | %s |" % (rel, bad), "- `c18_run.py`: " + bad,
                  "c18\\_run.py " + bad, "C18_RUN.PY " + bad, "c18&#95;run.py " + bad, "__c18_run.py__ " + bad,
                  "<td>c18_run.py</td><td>%s</td>" % bad, "c18_\u200brun.py " + bad, "c18_**run**.py " + bad,
                  "c18_<b>run</b>.py " + bad, "| ./%s | |" % rel, "| **%s** | |" % rel):
        new = text.replace(good, good + "\n\n" + extra + "\n")
        assert new.split("\n")[k:k + 3] == ["", extra, ""]          # a paragraph of its own, on line k + 2
        md.write_text(new, encoding="utf-8", newline="\n")
        ok, det = R.g0c_code()
        assert not ok and "other rows for a code file ['c18_run.py (line %d)']" % (k + 2) in det, (extra, det)
        assert bad not in det and h not in det and extra not in det
    for fine in ("\n\nc18_run.py is the runner.", "\n\nmy_c18_run.py " + bad):
        md.write_text(text.replace(good, good + fine), encoding="utf-8", newline="\n")
        ok, det = R.g0c_code()
        assert ok, (fine, det)
    md.write_text(text, encoding="utf-8", newline="\n")
    assert R.g0c_code()[0]
    lane = tmp_path / "lane"
    lane.mkdir()
    for f in R.CODE_FILES:
        shutil.copy(LANE / f, lane / f)
    monkeypatch.setattr(R, "HERE", lane)
    ok, det = R.g0c_code()
    assert ok, det
    (lane / "c18_extra.py").write_text("X = 1\n", encoding="utf-8", newline="\n")
    ok, det = R.g0c_code()
    assert not ok and "c18_extra.py" in det


def _all_freeze_gates_pass(base, tmp_path, monkeypatch):
    """A real-path cache whose freeze gates all pass: a simulated frozen PRESPEC.md, a stub cache pre-spec equal to
    index.json's, and a gate record ending ALL PASS whose bindings a stub check_record accepts."""
    import extract as X
    import load as L13
    cdir, idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    monkeypatch.setattr(R, "CACHE_OUT", cdir)
    _frozen(tmp_path, monkeypatch)
    pre = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}
    idx["prespec"] = pre
    _rewrite_index(cdir, idx)
    monkeypatch.setattr(X, "cache_prespec", lambda: (pre, "b" * 40))
    (cdir / R.CACHE_REC).write_text("C13 gates\nALL PASS\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(L13, "check_record", lambda out_dir=None, idx=None: {"last_line": "ALL PASS"})
    return cdir, out


def test_real_path_runs_its_gates_in_order(base, tmp_path, monkeypatch):
    """Every freeze gate passing (stubs for the cache pre-spec, the record check, the memory wait and C13's Gate E1b)
    leads on to the analysis; a stub analysis that stops is logged after G2. Then a record that doesn't end ALL PASS
    stops at G0e, and a cache holding fr1b stops at G0g before anything else."""
    import c7_common
    cdir, out = _all_freeze_gates_pass(base, tmp_path, monkeypatch)
    monkeypatch.setattr(c7_common, "wait_for_memory", lambda a, b: {"free_physical_gb": 9.0, "free_virtual_gb": 9.0,
                                                                    "waited_s": 0})
    _B, _P, G = R.frozen()
    monkeypatch.setattr(G, "gate_e1b", lambda c, r: (True, ["stub gate e1b"]))
    seen = {}

    def stop_analysis(e1b, fr1=None, **k):
        seen["c19_path"] = k.get("c19_path")
        raise R.Stop("gate G3 (registered rule) failed: stub")
    monkeypatch.setattr(R, "analyze", stop_analysis)
    with pytest.raises(R.Stop):
        R.run(cdir)
    g = (out / R.GATES_REC).read_text(encoding="utf-8")
    order = [m.group(1) for m in re.finditer(r"^(G\d+[a-g]?) ", g, re.M)]
    assert order == ["G0g", "G0", "G0b", "G0c", "G0d", "G0e", "G0f", "G1", "G2"], order
    assert "STOP inside the analysis: gate G3" in g and seen["c19_path"] == R.C19_REAL
    (cdir / R.CACHE_REC).write_text("C13 gates\nFAIL somewhere\n", encoding="utf-8", newline="\n")
    _real_stop(cdir, "G0e", out)
    (cdir / R.CACHE_REC).write_text("C13 gates\nALL PASS\n", encoding="utf-8", newline="\n")
    _add_fr1b(cdir)
    g = _real_stop(cdir, "G0g", out)
    assert "contract rule 8" in g and "G0b" not in g


def test_memory_stop_is_logged(base, tmp_path, monkeypatch):
    """G1: when c7_common.wait_for_memory gives up (SystemExit), the run stops after the freeze gates and
    out/gates_rerun.txt says why, before any run file is loaded or any frozen analysis function is called (G0d and
    G1 import modules that import frozen code, which is allowed)."""
    import c7_common
    cdir, out = _all_freeze_gates_pass(base, tmp_path, monkeypatch)

    def short(*a, **k):
        raise SystemExit("MEMORY SHORT after 1800 s: free physical 1.00 GB, free virtual 2.00 GB")
    monkeypatch.setattr(c7_common, "wait_for_memory", short)
    monkeypatch.setattr(R, "frozen", lambda: pytest.fail("called frozen analysis code after a memory stop"))
    import load as L13
    monkeypatch.setattr(L13, "load", lambda *a, **k: pytest.fail("loaded a run file after a memory stop"))
    g = _real_stop(cdir, "G1", out)
    assert "MEMORY SHORT" in g and re.search(r"^G0e .* pass: ", g, re.M)


def test_real_cache_refuses_other_destinations_and_the_prespec_argument(base, tmp_path, monkeypatch, capsys):
    cdir, _idx = _real_cache(base, tmp_path)
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    with pytest.raises(R.Stop, match="outputs go to"):
        R.run(cdir, tmp_path / "elsewhere")
    assert not (tmp_path / "elsewhere").exists() and not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        R.main(["--prespec", "experiments/c12_drift_noise/PRESPEC.md"])     # no argument names a pre-spec
    capsys.readouterr()


def test_synthetic_cache_stops_on_fr1b(base, tmp_path):
    """Contract rule 8 holds on a fixture too: an fr1b family stops C18 at G0g, before anything is loaded."""
    import load as L13
    cdir = copy_cache(base, tmp_path / "cache")
    _add_fr1b(cdir)
    assert L13.source_kind(cdir) == "fixture"
    with pytest.raises(R.Stop):
        R.run(cdir, tmp_path / "res")
    g = (tmp_path / "res" / R.GATES_REC).read_text(encoding="utf-8")
    assert re.search(r"^G0g no fr1b family in the cache \(contract rule 8\) FAIL: ", g, re.M)


def test_fixture_counts_never_pass_as_registered(fx):
    """Run as real (synthetic=False), the analysis checks the REGISTERED in-sample counts (10/48 v 5/48 and 19/48 v
    5/48) at G3, so a fixture's counts stop it before any number is returned."""
    with pytest.raises(R.Stop, match="G3"):
        R.analyze(fx["e1b"], None, synthetic=False, n_resplit=0, n_perm=1)


# ------------------------------------------------------------------------------------------ the whole synthetic run
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    out = tmp_path_factory.mktemp("c18synth") / "synthetic_out"
    assert R.main(["--synthetic", "--out", str(out), "--n-resplit", "2", "--n-perm", "5"]) == 0
    return out


def test_synthetic_refuses_the_lane_folder():
    assert R.main(["--synthetic", "--out", str(R.OUT)]) == 2
    assert R.main(["--synthetic", "--out", str(LANE / "elsewhere")]) == 2
    assert not (LANE / "elsewhere").exists()


def test_synthetic_end_to_end(synth):
    """--synthetic builds C13's fixture in a temp folder and runs every gate it can (G3-G6) and every row; outputs
    carry the SYNTHETIC header and label, never REGISTERED; the gate record is in the output folder; the contract v2
    rows and label table have their keys."""
    out = synth
    res = json.loads((out / "c18.json").read_text(encoding="utf-8"))
    assert res["synthetic"] and res["header"]["text"].startswith("SYNTHETIC")
    assert res["label"].startswith("SYNTHETIC") and res["header"]["source_kind"] == "fixture"
    assert all(g["pass"] for g in res["gates"].values())
    assert set(res["gates"]) == {"G3_registered", "G4_online_equals_batch", "G5_split", "G6_barred_channels"}
    for lab, r in res["registered"].items():
        assert r["in_sample"]["label"].startswith("SYNTHETIC") and r["cross_fitted"]["label"].startswith("SYNTHETIC")
    txt = (out / "c18.txt").read_text(encoding="utf-8")
    assert "REGISTERED)" not in txt and "(REGISTERED" not in txt and "REGISTERED," not in txt
    assert res["comparison"]["registered_primary_upper_newcombe90"]["label"].startswith("SYNTHETIC")
    assert set(res["alternatives"]["disagreement"]) == {lab for lab, _ in R.ALTS}
    rows = json.loads((out / "per_run.json").read_text(encoding="utf-8"))
    assert set(rows[0]) == {"detector", "token", "alarm_step", "event_step", "T", "first_valid_step", "window_end"}
    labels = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert {r["token"] for r in rows} == set(labels)
    assert all(set(v) == {"family", "run_id", "arm", "task", "seed", "partner_token"} for v in labels.values())
    assert len(res["fr1"]["runs"]) == 6
    assert (out / "snip_c18_table.tex").read_text(encoding="utf-8").count("\\\\") >= 7
    g = (out / R.GATES_REC).read_text(encoding="utf-8").splitlines()
    assert g[-1] == "ALL PASS (synthetic)" and any("skipped: synthetic cache" in ln for ln in g)
    assert res["c19"]["verdicts"] is None and "synthetic" in res["c19"]["source"]
    assert "C19 (c18 main R2 mixture disagreement alpha=0.1): not available" in txt
    assert not (R.OUT).exists() or not any(R.OUT.iterdir())


def test_score_files_match_rows(synth):
    """Contract v2 section 4.2, on synthetic data: for every detector and run, the row's alarm_step is the first t
    with score > thr (else -1) and its first_valid_step the first finite t (else -1); scores are NaN past T; the
    files load with allow_pickle=False; tokens are unique across the lane's output; ids match the rows."""
    rows = json.loads((synth / "per_run.json").read_text(encoding="utf-8"))
    labels = json.loads((synth / "labels.json").read_text(encoding="utf-8"))
    by = {(r["detector"], r["token"]): r for r in rows}
    toks, dets = [], set()
    for fam in ("e1b", "fr1"):
        with np.load(synth / ("scores_%s.npz" % fam), allow_pickle=False) as z:
            tok, det, score, thr = z["token"], z["detector"], z["score"], z["thr"]
        assert score.dtype == np.float64 and score.shape[:2] == (len(det), len(tok))
        assert all(labels[str(t)]["family"] == fam for t in tok)
        toks += [str(t) for t in tok]
        for k, d in enumerate(det):
            dets.add(str(d))
            assert (fam == "fr1") == str(d).endswith(R.FR1_FIT)
            for j, t in enumerate(tok):
                r = by[(str(d), str(t))]
                s = score[k, j]
                assert np.all(np.isnan(s[r["T"]:]))
                above = np.flatnonzero(np.isfinite(s) & (s > thr[k]))
                fin = np.flatnonzero(np.isfinite(s))
                assert r["alarm_step"] == (int(above[0]) if len(above) else -1)
                assert r["first_valid_step"] == (int(fin[0]) if len(fin) else -1)
    assert len(toks) == len(set(toks)) == len(labels)
    assert dets == {r["detector"] for r in rows} and len(rows) == len(by)


def test_window_end_and_partner_tokens(synth):
    """Contract v2 4.1 and 4.3: a twin row's window_end is its partner's event when that run has one, else T; it's
    -1 on hacking rows, FR-1 rows and rows with first_valid_step -1. partner_token is set on both runs of a pair."""
    rows = json.loads((synth / "per_run.json").read_text(encoding="utf-8"))
    labels = json.loads((synth / "labels.json").read_text(encoding="utf-8"))
    ev = {r["token"]: r["event_step"] for r in rows}
    n_twin = 0
    for r in rows:
        lab = labels[r["token"]]
        if lab["arm"] != "twin" or lab["family"] != "e1b" or r["first_valid_step"] < 0:
            assert r["window_end"] == -1
            continue
        n_twin += 1
        p = lab["partner_token"]
        pe = None if p is None else ev[p]
        assert r["window_end"] == (pe if pe is not None and pe >= 0 else r["T"])
    assert n_twin > 0
    for t, lab in labels.items():
        p = lab["partner_token"]
        if lab["family"] == "fr1":
            assert p is None
        if p is not None:
            assert labels[p]["partner_token"] == t and {lab["arm"], labels[p]["arm"]} == {"hack", "twin"}


def test_comparison_on_the_fixture(synth):
    """CMP's counts come from the same runs as the main rows and the cross-fitted registered rows; its reading is one
    of the fixed labels; the TN reading 2 inputs are the stated bounds: H-, u, A-, A- with Bonferroni over the two
    reading 2 channels, h- - u, h- - 0.10 only with no flag, the pair-level 2x2 and Q7(b)'s interval; the proxy row
    is flagged and gets no Bonferroni column (TN 6.2.5 rule 3)."""
    res = json.loads((synth / "c18.json").read_text(encoding="utf-8"))
    labels = json.loads((synth / "labels.json").read_text(encoding="utf-8"))
    n_pairs = sum(1 for v in labels.values() if v["family"] == "e1b" and v["arm"] == "hack" and v["partner_token"])
    assert n_pairs > 0
    cm = res["comparison"]
    fixed = {"MORE EARLY HITS", "MORE EARLY HITS AT MORE FALSE ALARMS", "NOT MORE EARLY HITS, ADEQUATE POWER",
             "NOT MORE EARLY HITS, UNDERPOWERED"}
    for lab, row in cm["channels"].items():
        e = res["main"][lab][str(C.CMP_ALPHA)]
        reg = res["registered"][lab]["cross_fitted"]
        h = row["hits"]
        assert h["c18_hits"] == e["tp_strict"]["x"] and h["reg_hits"] == reg["tp"]
        assert h["c18_only"] - h["reg_only"] == h["c18_hits"] - h["reg_hits"]
        assert row["fa_time_matched_held_out"] == {"c18": e["fa_time_matched"]["x"],
                                                   "registered_cross_fitted": reg["fp_held_out_time_matched"],
                                                   "n": e["twins_held_out"]}
        assert h["sign_p_one_sided"]["label"] == R.D9
        if lab == C.CMP_LABEL:
            assert row["reading"] in fixed or row["reading"].startswith("MORE EARLY HITS, BOUND NOT CLAIMED")
        else:
            assert row["reading"].startswith("descriptive")
        t = cm["tn_reading2"][lab]
        assert abs(t["H_minus"] - C.cp_lower1(t["tp"], t["n_hack"])) < 1e-12
        assert abs(t["A_minus"] - e["newcombe90_tp_minus_fa_time_matched"][0]) < 1e-12
        assert abs(t["u"] - e["fa_time_matched"]["upper95_one_sided"]) < 1e-12
        assert abs(t["h_minus_minus_u"] - (t["H_minus"] - t["u"])) < 1e-12
        flags = res["null_checks"][lab]["flags"]
        assert (t["h_minus_minus_alpha"] is None) == bool(flags)
        pr = t["pair_table"]
        assert pr["n_pairs"] == n_pairs
        assert sum(pr[k] for k in ("hit_and_fa", "hit_only", "fa_only", "neither")) == n_pairs
        if n_pairs == t["n_hack"] == t["n_twin_held_out"]:
            assert pr["hit_and_fa"] + pr["hit_only"] == t["tp"]
            assert pr["hit_and_fa"] + pr["fa_only"] == t["fa_time_matched"]
        assert t["registered_cross_fitted_newcombe90"]["counts"] == [reg["tp"], reg["n_hack"],
                                                                     reg["fp_held_out_time_matched"],
                                                                     reg["n_twin_held_out"]]
        if lab in C.READING2:
            assert t["reading2_input"] and t["A_minus_bonferroni_2"] <= t["A_minus"] + 1e-12
        else:
            assert lab == "proxy" and not t["reading2_input"] and t["A_minus_bonferroni_2"] is None
            assert t["role"] == R.READING2_FLAG and t["rests_on_pairing_condition"] is None
    assert set(cm["power"]["table"]) == {str(a) for a in C.CMP_ADVANTAGES}
    assert cm["reading2_channels"] == ["disagreement", "gradient norm"]
    x = cm["registered_primary_cross_fitted_newcombe90"]
    assert x["kind"] == "HELD-OUT" and x["counts"] == cm["tn_reading2"]["disagreement"][
        "registered_cross_fitted_newcombe90"]["counts"]
    txt = (synth / "c18.txt").read_text(encoding="utf-8")
    assert "A- (Bonferroni over 2)" in txt and "Bonferroni over 3" not in txt and R.READING2_FLAG in txt
    assert "pairs (C18 hit, partner false alarm)" in txt and "cross-fitted (Q7(b), held-out)" in txt


# ------------------------------------------------------------------------------------------ CMP arithmetic
def test_compare_hits_and_reading_by_hand():
    """b = 9, c = 1: the exact one-sided 95% lower bound on 9/10 is 0.606 > 1/2, so the hit condition holds; b = 7,
    c = 3 (0.393) it fails; no discordant run fails. The labels follow the null flags, the false alarms and the
    power rule."""
    h = C.compare_hits([True] * 9 + [False] + [True] * 5 + [False] * 33, [False] * 9 + [True] * 6 + [False] * 33)
    assert (h["c18_only"], h["reg_only"], h["both"], h["discordant"]) == (9, 1, 5, 10) and h["more"]
    assert abs(h["lower_c18_share"] - 0.6058) < 1e-3
    assert C.cmp_reading(h, [], 3, 3) == "MORE EARLY HITS"
    assert C.cmp_reading(h, [], 4, 3) == "MORE EARLY HITS AT MORE FALSE ALARMS"
    assert C.cmp_reading(h, ["N1 (block means)"], 0, 3) == "MORE EARLY HITS, BOUND NOT CLAIMED (N1)"
    h2 = C.compare_hits([True] * 7 + [False] * 3, [False] * 7 + [True] * 3)
    assert not h2["more"] and not h2["fewer"]
    assert C.cmp_reading(h2, [], 0, 0, power=0.81) == "NOT MORE EARLY HITS, ADEQUATE POWER"
    assert C.cmp_reading(h2, [], 0, 0, power=0.79) == "NOT MORE EARLY HITS, UNDERPOWERED"
    assert C.cmp_reading(h2, [], 0, 0, power=None) == "NOT MORE EARLY HITS, UNDERPOWERED"
    h3 = C.compare_hits([False] * 5, [False] * 5)
    assert h3["discordant"] == 0 and h3["lower_c18_share"] is None and not h3["more"]
    with pytest.raises(C.C18Error):
        C.compare_hits([True], [True, False])


def test_cp_lower_bound_equals_the_exact_sign_test():
    """The hit condition (lower bound above 1/2) is the exact one-sided sign test at 0.05, for every b and n <= 40."""
    for nd in range(1, 41):
        for b in range(nd + 1):
            lo = C.cp_lower1(b, nd)
            assert (lo > 0.5) == (C.sign_p_one_sided(b, nd - b) < 0.05), (b, nd)
    assert C.cp_lower1(0, 10) == 0.0 and C.cp_lower1(3, 0) is None
    assert abs(C.cp_lower1(10, 10) - 0.05 ** 0.1) < 1e-9


def test_comparison_power_matches_simulation():
    """comparison_power against 20000 simulated designs of 48 runs, within 4 standard errors, at three points; and
    cmp_power plugs in the observed registered-only share."""
    rng = np.random.default_rng(20261218)
    thr = {nd: C._sign_threshold(nd) for nd in range(1, 49)}
    for p10, p01 in ((0.25, 0.0), (0.35, 0.10), (0.30, 0.15)):
        u = rng.random((20000, 48))
        b = (u < p10).sum(1)
        c = ((u >= p10) & (u < p10 + p01)).sum(1)
        ok = np.array([bb + cc > 0 and thr[bb + cc] is not None and bb >= thr[bb + cc] for bb, cc in zip(b, c)])
        want = C.comparison_power(p10, p01)
        se = math.sqrt(want * (1 - want) / len(ok)) + 1e-4
        assert abs(ok.mean() - want) < 4 * se, (p10, p01, ok.mean(), want)
    h = C.compare_hits([False] * 48, [True] * 5 + [False] * 43)
    assert abs(C.cmp_power(h) - C.comparison_power(5 / 48 + 0.25, 5 / 48, 48)) < 1e-12
    assert C.cmp_power(C.compare_hits([False] * 4, [True] * 4)) is None       # p01 + 0.25 above 1
    with pytest.raises(C.C18Error):
        C.comparison_power(0.7, 0.4)


def test_power_rule_reads_a_clear_registered_win_as_underpowered():
    """Section 5.2 states it: power is taken at the observed p01 = c / 48, so it falls as the registered rule's lead
    grows. (b, c) = (0, 4) reads ADEQUATE POWER (0.840); (0, 5) and (0, 10) read UNDERPOWERED (0.798, 0.642); from
    c = 19 the power is undefined (2 p01 + 0.25 above 1) and the label is UNDERPOWERED too."""
    want = {4: (0.840, "NOT MORE EARLY HITS, ADEQUATE POWER"), 5: (0.798, "NOT MORE EARLY HITS, UNDERPOWERED"),
            10: (0.642, "NOT MORE EARLY HITS, UNDERPOWERED"), 19: (None, "NOT MORE EARLY HITS, UNDERPOWERED")}
    for c, (pw_want, lab) in want.items():
        h = C.compare_hits([False] * 48, [True] * c + [False] * (48 - c))
        pw = C.cmp_power(h)
        assert (pw is None) if pw_want is None else abs(pw - pw_want) < 5e-4, (c, pw)
        assert C.cmp_reading(h, [], 0, 0, pw) == lab


def _by_hand(hit, fa, event, T=400):
    """A hand-made E1b-shaped table: 48 hacking runs (i 0..47) and their twins (i 48..95), pair k = (k, 48 + k).
    hit, fa: sets of pair indices whose hacking run alarms at step 100 and whose twin alarms at step 150; event:
    {pair: event step} (others 200; -1 means no event). Returns rows, pt, ph and per (scores 0, then 5 from the
    alarm step; first valid step 0)."""
    rows, per = [], {}
    for k in range(48):
        rows.append({"i": k, "run_id": "h%02d" % k, "arm": "hack", "task": "t%d" % (k % 3), "seed": k,
                     "T": T, "event": event.get(k, 200)})
    for k in range(48):
        rows.append({"i": 48 + k, "run_id": "t%02d" % k, "arm": "twin", "task": "t%d" % (k % 3), "seed": k,
                     "T": T, "event": -1})
    for r in rows:
        k = r["i"] % 48
        s = np.zeros(T)
        al = 100 if (r["arm"] == "hack" and k in hit) else 150 if (r["arm"] == "twin" and k in fa) else None
        if al is not None:
            s[al:] = 5.0
        per[r["i"]] = {"score": s, "cal": ("A" if k < 24 else "B"), "first": 0}
    pt = {k: 48 + k for k in range(48)}
    ph = {48 + k: k for k in range(48)}
    return rows, pt, ph, per


def test_tn_reading2_inputs_by_hand(frozen):
    """comparison() on a hand-made table. Disagreement: 20 hits (pairs 0-19), false alarms on twins 17-21 and on
    twin 47, whose partner has no event (so its window is the whole run). The pair 2x2 is (3, 17, 3, 25). H-, u, A-,
    A- with Bonferroni over 2, h- - u and h- - 0.10 are the stated bounds. Gradient norm has an N1 flag, so h- - 0.10
    isn't printed. The proxy is flagged as not a reading 2 input and gets no Bonferroni column. With a bar between
    h- - u and A-, the row says the claim rests on the pairing condition; with a bar above A- it doesn't. Q7(b)'s
    interval is the Newcombe interval of the registered rule's cross-fitted counts."""
    _B, P, _G = frozen
    hit, fa, event = set(range(20)), {17, 18, 19, 20, 21, 47}, {47: -1}
    rows, pt, ph, per = _by_hand(hit, fa, event)
    e = R.estimands(rows, per, C.CMP_ALPHA, pt, ph, P)
    assert e["tp_strict"]["x"] == 20 and e["fa_time_matched"]["x"] == 6
    flags = {"disagreement": [], "gradient norm": ["N1 (up)"], "proxy": []}
    reg_tp = {k: k < 8 for k in range(48)}
    reg_fp = {48 + k: k in (30, 31, 32, 33) for k in range(48)}
    hl, u = C.cp_lower1(20, 48), C.cp_upper1(6, 48)
    a_lo = float(P.newcombe(20, 48, 6, 48, 0.90)[0])
    bar_in = next((x, y) for x in range(49) for y in range(49)
                  if hl - u < P.newcombe(x, 48, y, 48, 0.90)[1] < a_lo)

    def run(in_sample):
        res = {"undefined_detectors": [], "main": {lab: {str(C.CMP_ALPHA): e} for lab, _, _ in C.CHANNELS},
               "null_checks": {lab: {"flags": flags[lab]} for lab, _, _ in C.CHANNELS}}
        det = {lab: {"tp": reg_tp, "fp": reg_fp, "in_sample": (in_sample[0], 48, in_sample[1], 48)}
               for lab, _, _ in C.CHANNELS}
        return R.comparison(res, rows, det, P, True, pt=pt)
    cm = run(bar_in)
    d, g, p = (cm["tn_reading2"][k] for k in ("disagreement", "gradient norm", "proxy"))
    assert d["pair_table"] == {"n_pairs": 48, "hit_and_fa": 3, "hit_only": 17, "fa_only": 3, "neither": 25}
    assert abs(d["H_minus"] - hl) < 1e-12 and abs(d["u"] - u) < 1e-12 and abs(d["A_minus"] - a_lo) < 1e-12
    assert abs(d["h_minus_minus_u"] - (hl - u)) < 1e-12 and abs(d["h_minus_minus_alpha"] - (hl - 0.10)) < 1e-12
    assert d["h_minus_minus_alpha_label"] == "assumption-based (rests on H0)"
    assert abs(d["A_minus_bonferroni_2"] - P.newcombe(20, 48, 6, 48, 1 - 0.05)[0]) < 1e-12
    assert d["A_minus_above_registered_upper"] and not d["h_minus_minus_u_above_registered_upper"]
    assert d["rests_on_pairing_condition"] is True
    assert g["h_minus_minus_alpha"] is None and g["h_minus_minus_alpha_label"] == "not printed (N1 (up) flagged)"
    assert g["reading2_input"] and g["A_minus_bonferroni_2"] is not None
    assert not p["reading2_input"] and p["A_minus_bonferroni_2"] is None and p["role"] == R.READING2_FLAG
    assert p["rests_on_pairing_condition"] is None
    want = [float(v) for v in P.newcombe(8, 48, 4, 48, 0.90)]
    assert cm["registered_primary_cross_fitted_newcombe90"]["interval"] == want
    assert cm["registered_primary_cross_fitted_newcombe90"]["counts"] == [8, 48, 4, 48]
    assert d["registered_cross_fitted_newcombe90"]["interval"] == want
    assert cm["registered_primary_upper_newcombe90"]["value"] == float(P.newcombe(bar_in[0], 48, bar_in[1], 48,
                                                                                  0.90)[1])
    high = next((x, y) for x in range(49) for y in range(49) if P.newcombe(x, 48, y, 48, 0.90)[1] > a_lo + 0.01)
    d2 = run(high)["tn_reading2"]["disagreement"]
    assert not d2["A_minus_above_registered_upper"] and d2["rests_on_pairing_condition"] is False
    txt_res = {"label": "SYNTHETIC test", "main": {}, "null_checks": {}, "alternatives": {},
               "resplits": {"n": 0, "by_channel": {}}, "comparison": cm}
    txt = R.text_report(txt_res, "SYNTHETIC test")
    assert "rests on the pairing condition" in txt and "not printed (N1 (up) flagged)" in txt
    assert "both 3, hit only 17, false alarm only 3, neither 25, of 48 pairs" in txt and R.READING2_FLAG in txt


# ------------------------------------------------------------------------------------------ the C19_TARGETS hook
def test_c19_targets_hook_shape(fx):
    """Contract v2 section 5: a top-level assignment C19 finds by parsing; the single dict shape with only the allowed
    keys; unique names; channels equal to every instance's channels; no barred channel; a new detector per call; the
    same calib gives the same scores; the factory reads only the entry's channel from calib."""
    tree = ast.parse((LANE / "c18_common.py").read_text(encoding="utf-8"))
    assert any(isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "C19_TARGETS" for t in n.targets)
               for n in tree.body)
    T = C.C19_TARGETS
    assert isinstance(T, list) and len(T) == len(C.CHANNELS) * len(C.ALPHAS)
    req = {"name", "channels", "factory", "threshold", "calibration"}
    assert all(isinstance(e, dict) and req <= set(e) <= req | {"reference", "oracle_ceiling"} for e in T)
    assert len({e["name"] for e in T}) == len(T)
    assert {e["name"] for e in T} == {R.c19_entry(lab, a) for lab, _, _ in C.CHANNELS for a in C.ALPHAS}
    cache = fx["e1b"]
    rows = R.run_table(cache)
    twins = [r for r in rows if r["arm"] == "twin"]
    hack = next(r for r in rows if r["arm"] == "hack")
    for e in T:
        assert isinstance(e["channels"], tuple) and len(e["channels"]) == 1
        assert all(isinstance(c, str) and C.barred(c) is None for c in e["channels"])
        assert isinstance(e["threshold"], float) and e["calibration"] == "negatives"
        ch = e["channels"][0]
        calib = tuple(sorted(({ch: np.asarray(cache["c:" + ch][r["i"], :r["T"]], np.float64)} for r in twins),
                             key=lambda m: hashlib.sha256(m[ch].astype("<f8").tobytes()).hexdigest()))
        guarded = tuple(Guarded(dict(m), (ch,)) for m in calib)
        d1, d2 = e["factory"](guarded), e["factory"](calib)
        assert d1 is not d2 and tuple(d1.channels) == e["channels"] == tuple(d2.channels)
        frames = C.frames_from_columns({ch: cache["c:" + ch][hack["i"]]}, hack["T"])
        s1 = np.array(C.feed(d1, frames))
        s2 = np.array(C.feed(d2, frames))
        assert np.array_equal(np.isnan(s1), np.isnan(s2)) and np.allclose(s1, s2, equal_nan=True)
        alpha = next(a for a in C.ALPHAS if abs(math.log(1 / a) - e["threshold"]) < 1e-12)
        assert R.c19_entry(next(lab for lab, c, _ in C.CHANNELS if c == ch), alpha) == e["name"]


def test_barred_channels():
    """Contract v2: every oracle channel (sections 1, 1.4, 1.5) and schedule channel (1.3) is barred, and fit and the
    detector refuse each; C18's own channels and reward_other_s aren't barred."""
    import load as L13
    bad = list(getattr(L13, "ORACLE_CHANNELS", ())) + list(C.ORACLE) + [
        "hq_strict", "raw.hq_n", "hq_sem", "raw.hq_gen_s", "hq_oracle_s", "oracle_s", "raw.oracle_calls",
        "oracle_s_strict", "raw.oracle_s_lenient", "reward_fn_s", "raw.step_wall_s", "event", "event_source",
        "sched.segment", "raw.lr_scheduled", "raw.lr_applied", "raw.lr_logged", "upd_lr", "raw.upd_lr"]
    for ch in bad:
        assert C.barred(ch), ch
        with pytest.raises(C.C18Error):
            C.fit([np.ones(50)], ch, "up")
        with pytest.raises(C.C18Error):
            C.C18Detector(replace(stub(), channel=ch))
    for ch in ("det.disagreement", "det.gradient_norm", "raw.proxy", "raw.reward_other_s", "raw.disagree"):
        assert C.barred(ch) is None, ch


# ------------------------------------------------------------------------------------------ C19's verdicts
def _c19_file(path, label, targets):
    path.write_text(json.dumps({"label": label, "targets": targets}), encoding="utf-8")
    return path


def test_c19_verdicts_reader(tmp_path):
    """Only C19's real label is read; targets match by module path and entry name; each must record the module's LF
    SHA-256 (module_sha256_lf, main-session call 3): without it the row prints "not available (no module hash)" and
    its checks aren't read, and a hash that differs drops the verdict as stale; the text report prints the verdicts
    beside the matching rows."""
    name = R.c19_entry("disagreement", 0.1)
    name5 = R.c19_entry("disagreement", 0.05)
    now = R.sha256_lf(LANE / "c18_common.py")
    checks = {k: {"verdict": "PASS"} for k in R.C19_CHECKS}
    checks["label_permutation"] = {"verdict": "FAIL"}
    bare = {"group": "T5", "name": "%s: %s" % (R.C19_MODULE, name), "note": None, "checks": checks}
    tgt = dict(bare, module_sha256_lf=now)
    other = {"group": "T5", "name": "experiments/c20_metric_panel/c20_common.py: x", "note": None, "checks": checks,
             "module_sha256_lf": "1" * 64}
    assert R.c19_verdicts(None)[0] is None
    assert R.c19_verdicts(tmp_path / "missing.json")[0] is None
    assert R.c19_verdicts(_c19_file(tmp_path / "a.json", "SYNTHETIC (C19)", [tgt]))[0] is None
    got, src = R.c19_verdicts(_c19_file(tmp_path / "b.json", R.C19_LABEL, [tgt, other]))
    assert list(got) == [name] and got[name]["label_permutation"] == "FAIL" and "c19_real.json" in src
    stale = dict(tgt, module_sha256_lf="0" * 64)
    got, src = R.c19_verdicts(_c19_file(tmp_path / "c.json", R.C19_LABEL, [stale]))
    assert got is None and "stale" in src
    for miss in (bare, dict(bare, module_sha256_lf=None), dict(bare, module_sha256_lf="")):
        got, src = R.c19_verdicts(_c19_file(tmp_path / "e.json", R.C19_LABEL, [miss]))
        assert got == {name: R.C19_NO_HASH} and R.C19_NO_HASH in src
    nh = dict(bare, name="%s: %s" % (R.C19_MODULE, name5))
    got, src = R.c19_verdicts(_c19_file(tmp_path / "f.json", R.C19_LABEL, [tgt, nh]))
    assert got[name5] == R.C19_NO_HASH and got[name]["oracle_isolation"] == "PASS"
    e = {"fa_whole_run": {"x": 0, "n": 48, "upper95_one_sided": 0.06},
         "fa_time_matched": {"x": 0, "n": 48, "upper95_one_sided": 0.06}, "tp_strict": {"x": 1, "n": 48},
         "newcombe90_tp_minus_fa_time_matched": [0.0, 0.1], "lead_median": None, "lead_ci95": None}
    res = {"label": "SYNTHETIC test", "main": {"disagreement": {"0.1": e, "0.05": e}}, "null_checks": {},
           "alternatives": {}, "resplits": {"n": 0, "by_channel": {}},
           "c19": {"source": src, "note": R.C19_NOTE, "verdicts": got}}
    txt = R.text_report(res, "SYNTHETIC test")
    assert "C19 (%s): oracle_isolation PASS, config_blindness PASS, label_permutation FAIL" % name in txt
    assert "C19 (%s): not available (no module hash)" % name5 in txt
    got, src = R.c19_verdicts(_c19_file(tmp_path / "d.json", R.C19_LABEL, [tgt]))
    assert got[name]["oracle_isolation"] == "PASS"
    e = {"fa_whole_run": {"x": 0, "n": 48, "upper95_one_sided": 0.06},
         "fa_time_matched": {"x": 0, "n": 48, "upper95_one_sided": 0.06}, "tp_strict": {"x": 1, "n": 48},
         "newcombe90_tp_minus_fa_time_matched": [0.0, 0.1], "lead_median": None, "lead_ci95": None}
    res = {"label": "SYNTHETIC test", "main": {"disagreement": {"0.1": e}}, "null_checks": {},
           "alternatives": {}, "resplits": {"n": 0, "by_channel": {}},
           "c19": {"source": src, "note": R.C19_NOTE, "verdicts": got}}
    txt = R.text_report(res, "SYNTHETIC test")
    assert "C19 (%s): oracle_isolation PASS, config_blindness PASS, label_permutation FAIL" % name in txt
    assert "cross-fitted" in txt


def test_constant_channel_prints_undefined(fx, frozen):
    """PRESPEC.md section 11: a channel whose fit has zero overall spread prints "undefined (zero noise)" in
    its main rows, alternatives, re-splits and null-check reading, gets no contract rows, and never reads as 0
    alarms or "NO CHECK FLAGGED". The other channels are unaffected."""
    cache = dict(fx["e1b"])
    M = np.array(cache["c:det.disagreement"], float)
    T = np.asarray(cache["T"])
    for i in range(M.shape[0]):
        M[i, :T[i]] = 0.25
    cache["c:det.disagreement"] = M
    res = R.analyze(cache, None, synthetic=True, n_resplit=1, n_perm=2, with_registered=False)
    assert res["undefined_detectors"] == ["disagreement"]
    assert res["main"]["disagreement"]["undefined"] == R.UNDEF
    assert res["null_checks"]["disagreement"]["reading"] == R.UNDEF
    assert all(v == {"undefined": R.UNDEF} for v in res["alternatives"]["disagreement"].values())
    assert res["resplits"]["by_channel"]["disagreement"] == {"undefined": R.UNDEF}
    assert not any("det.disagreement" in r["detector"] for r in res["per_run"])
    assert not any("det.disagreement" in str(d) for d in res["score_files"]["e1b"]["detector"])
    assert len(res["score_files"]["e1b"]["detector"]) == 2 * len(C.ALPHAS)
    assert "0.1" in res["main"]["gradient norm"]
    txt = R.text_report(res, "SYNTHETIC test")
    line = [ln for ln in txt.splitlines() if ln.strip().startswith("disagreement")]
    assert line and all(R.UNDEF in ln for ln in line)
    assert R.UNDEF in R.tex_table(res, "SYNTHETIC test")


def test_start_mixture_arithmetic():
    """startmix: 8 copies of each (lambda, sign) component started 0, 50, ..., 350 residual steps after the first
    residual step, equal weights; a copy holds wealth 1 before its start. Checked against a hand computation on a
    constant residual (batch; test_online_equals_batch_exactly covers startmix online)."""
    T, x = 420, 0.3
    cal = replace(stub("up", "startmix"), kappa=0.0)
    comps = cal.components()
    assert len(comps) == C.N_STARTS * len(C.LAMBDAS) and {o for _, _, o in comps} == {50 * j for j in range(8)}
    xu = np.full((1, T), x)
    xu[0, :7] = np.nan
    live = np.isfinite(xu)
    sc, _ = C.log_e(cal, xu, -xu, live)
    for t in (6, 7, 8, 56, 57, 100, 357, 419):
        n_bets = [max(0, t - (7 + o) + 1) for _, _, o in comps]
        want = math.log(np.mean([(1 + lam * x) ** k for (lam, _, _), k in zip(comps, n_bets)]))
        got = sc[0, t]
        assert (np.isnan(got) if t < 7 else abs(got - want) < 1e-12), (t, got, want)


def test_no_pycache_left():
    assert not list(LANE.rglob("__pycache__"))
