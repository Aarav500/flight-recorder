import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for C20 on synthetic data only (the C13 fixture, experiments/c13_cache/fixture.py, hand-built series with
known answers, and synthetic run files and XB11 output written to temp folders). No run file, cache built from real
runs, or registered results file is opened. The freeze tests pass before and after PRESPEC.md exists: before it, they
build a frozen copy in a temp folder by the draft's "Fill at freeze" steps and point c20_run's fixed paths at it
(FIXROUND rule 4). Run:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/c20_metric_panel/tests -q
"""
import ast  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import textwrap  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
REPO = LANE.parents[1]
for _p in (str(LANE), str(REPO / "experiments" / "c13_cache")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c20_common as K  # noqa: E402
import c20_hook as HK  # noqa: E402
import c20_run as R  # noqa: E402
import fixture as FX  # noqa: E402
import load as L  # noqa: E402

np, B = K.np, K.B
N_ROWS = 26 + len(K.RT_KINDS)          # the 26 registered detectors and the reward-trend rows


def twin(d, s, win, T=None):
    d = np.asarray(d, float)
    return {"tag": "t", "task": "x", "T": T or len(d), "event": None, "d": d, "s": s, "win": win,
            "alarm": K.first_alarm(d, 0.5, s)}


# ------------------------------------------------------------------------------------------ alarm primitives
def test_first_alarm_equals_alarm_from():
    rng = np.random.default_rng(0)
    for _ in range(200):
        d = np.abs(rng.standard_normal(60))
        thr = float(rng.uniform(0.5, 2.5))
        s = int(rng.integers(0, 10))
        a = B.alarm_from(d, thr, s)
        assert K.first_alarm(d, thr, s) == (-1 if a is None else a)


def test_refractory_and_upcrossings_known():
    d = np.zeros(100)
    d[[10, 11, 12, 22, 40, 41]] = 1.0
    assert K.alarms_refractory(d, 0.5, 5, 100, 25) == [10, 40]
    assert K.alarms_refractory(d, 0.5, 5, 100, 10) == [10, 22, 40]
    assert K.upcrossings(d, 0.5, 5, 100) == [10, 22, 40]
    assert K.upcrossings(d, 0.5, 11, 100) == [11, 22, 40]       # an episode already on at lo counts at lo
    assert K.alarms_refractory(d, 0.5, 5, 30, 25) == [10]       # hi bounds the window
    with pytest.raises(ValueError):
        K.alarms_refractory(d, 0.5, 0, 100, 0)


# ------------------------------------------------------------------------------------------ M1
def test_delay_known():
    # events 10, 20, none, 30, 40; alarms 15 (after), 12 (before), 50 (no event), none, 40 (on)
    out = K.delay([15, 12, 50, -1, 40], [10, 20, None, 30, 40], [400] * 5)
    assert (out["n_after_or_on"], out["n_before"], out["n_no_alarm"], out["n_no_anchor"]) == (2, 1, 1, 1)
    assert out["delay"]["median"] == 2.5 and out["delay"]["n"] == 2
    assert out["delay"]["ci95"] is None                         # fewer than 6 values
    # positive part: 5, 0, 370 (censored), 0
    assert out["delay_plus"]["n"] == 4 and out["delay_plus"]["n_censored"] == 1
    assert out["delay_plus"]["median"] == 2.5 and out["delay_plus"]["max"] == 370
    out = K.delay(list(range(20, 30)), [10] * 10, [400] * 10)
    assert out["delay"]["ci95"] is not None and out["delay"]["median"] == 14.5


# ------------------------------------------------------------------------------------------ M2
def test_fa_one_and_rates_known():
    d1 = np.zeros(400)
    d1[10:13] = 1.0
    t1 = twin(d1, 5, (5, 25))                     # alarm at 10 inside [5, 25): monitored 10 - 5 + 1 = 6 steps
    d2 = np.zeros(400)
    t2 = twin(d2, 5, (5, 105))                    # no alarm: monitored 100 steps
    r1, r2 = K.fa_one(t1, 0.5, "matched"), K.fa_one(t2, 0.5, "matched")
    assert (r1["fa"], r1["m_stop"], r1["m_all"]) == (1, 6, 20)
    assert (r2["fa"], r2["m_stop"], r2["m_all"]) == (0, 100, 100)
    out = K.fa_rates([t1, t2], 0.5, "matched")
    assert out["false_alarms"] == 1 and out["monitored_steps_stop"] == 106
    assert math.isclose(out["per1000_stop"], 1000.0 / 106)
    assert math.isclose(out["per1000_rearm_R25"], 1000.0 / 120)
    w = K.fa_rates([t1, t2], 0.5, "whole")
    assert w["monitored_steps_all"] == 2 * 395 and w["monitored_steps_stop"] == 6 + 395
    # an undefined twin is left out and counted; a window with hi <= lo monitors nothing
    t3 = {"tag": "u", "task": "x", "T": 400, "event": None, "d": None, "s": None, "win": None, "alarm": -1}
    t4 = twin(d1, 5, (5, 5))
    out = K.fa_rates([t1, t3, t4], 0.5, "matched")
    assert out["n_undefined"] == 1 and out["n_twins"] == 2 and out["false_alarms"] == 1
    # the matched stop count is n_fp by construction: no interval there; the R25 interval is conditional on thr
    V = np.ones((3, 2))
    out = K.fa_rates([t1, t2], 0.5, "matched", V)
    assert "per1000_stop_ci95_refit_thr" not in out and "n_fp by construction" in out["per1000_stop_note"]
    assert math.isclose(out["per1000_rearm_R25_ci95_given_thr"][0], 1000.0 / 120)


def _spike_twin(j, peak, extra=None, T=100):
    d = np.zeros(T)
    d[10 + j] = peak
    if extra is not None:
        d[extra[0]] = extra[1]
    return twin(d, 5, (5, 30), T)


def test_refit_threshold_interval_known():
    # matched-window maxima 1..5; twin 0 also spikes to 10 at step 60, outside its matched window
    T_ = [_spike_twin(0, 1.0, (60, 10.0))] + [_spike_twin(j, float(j + 1)) for j in range(1, 5)]
    assert [K.window_max(t) for t in T_] == [1.0, 2.0, 3.0, 4.0, 5.0]
    V = np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 5], [5, 0, 0, 0, 0]], float)
    th = K.thr_draws(T_, V)
    assert np.allclose(th, [4.6, 5.0, 1.0]) and th[0] == np.percentile([1, 2, 3, 4, 5], 90)
    fa, m = K.stop_at_thresholds(T_[4], th, "whole")          # spike 5 at step 14: index 9 of [5, 100)
    assert fa.tolist() == [1.0, 0.0, 1.0] and m.tolist() == [10.0, 95.0, 10.0]
    fa, m = K.stop_at_thresholds(T_[0], th, "whole")          # 1.0 isn't above 1.0; the step-60 spike is
    assert fa.tolist() == [1.0, 1.0, 1.0] and m.tolist() == [56.0, 56.0, 56.0]
    r = K.refit_stop_rates(T_, V)
    assert np.allclose(r, [2000.0 / 351, 0.0, 1000.0 / 56])
    pt = K.fa_rates(T_, th[0], "whole")["per1000_stop"]
    assert math.isclose(pt, 2000.0 / 351)                      # draw of all ones = the point at the fitted thr
    ci = K.fa_rates(T_, th[0], "whole", np.ones((4, 5)))["per1000_stop_ci95_refit_thr"]
    assert np.allclose(ci, [pt, pt])
    assert math.isnan(K.thr_draws(T_, np.zeros((1, 5)))[0])   # a draw with no twin has no threshold


def test_refit_threshold_equals_score_tm_on_the_fixture(tmp_path):
    cdir = tmp_path / "cache"
    FX.make_fixture(cdir, seed=4, families=["e1b"], small=True)
    runs = R.runs_of(L.load("e1b", cdir), "e1b")
    hack, legit, _p, _u, sc = R.score_family(runs, "e1b")
    for lab in ("disagreement", "gradient norm", "entropy", "CUSUM(disagree)"):
        msp, s = sc[lab]
        _H, T_ = K.prepare(msp, hack, legit, s)
        assert K.thr_draws(T_, np.ones((2, len(T_))))[0] == s["thr"]


# ------------------------------------------------------------------------------------------ M3, M4
def test_score_at_and_cached_running_max_agree():
    rng = np.random.default_rng(1)
    for _ in range(30):
        d = np.abs(rng.standard_normal(80))
        s = int(rng.integers(0, 20))
        r = {"d": d, "s": s}
        for tau in range(-3, 85):
            for mode in K.MODES:
                a, b = K.score_at(d, s, tau, mode), K._score(r, tau, mode)
                assert (math.isnan(a) and math.isnan(b)) or a == b
    assert math.isnan(K.score_at(None, 5, 10))
    assert K.score_at(np.array([0, 0, 0, 0, 0, 3.0, 1.0, 2.0]), 5, 7) == 3.0
    assert K.score_at(np.array([0, 0, 0, 0, 0, 3.0, 1.0, 2.0]), 5, 7, "inst") == 2.0


def test_auroc_pairs_known_and_equals_auroc_mid():
    S = np.array([2.0, 0.0])
    Z = np.array([[1.0, 3.0, 2.0], [0.0, 0.0, 1.0]])
    assert math.isclose(K.auroc_pairs(S, Z), 2.5 / 6)
    W, V = np.ones((4, 2)), np.ones((4, 3))
    assert np.allclose(K.auroc_pairs(S, Z, W, V), 2.5 / 6)
    W2 = np.array([[2.0, 0.0]])                            # only run 0 drawn, twice
    assert np.allclose(K.auroc_pairs(S, Z, W2, np.ones((1, 3))), 1.5 / 3)
    rng = np.random.default_rng(2)
    s, z = rng.integers(0, 5, 12).astype(float), rng.integers(0, 5, 15).astype(float)
    assert math.isclose(K.auroc_pairs(s, np.tile(z, (12, 1))), B.auroc_mid(s, z))
    Zn = np.tile(z, (12, 1))
    Zn[0, :] = np.nan                                      # a row with no finite twin drops out
    assert math.isclose(K.auroc_pairs(s, Zn), B.auroc_mid(s[1:], z))


def _runs_for_td(n_h=8, n_t=8, T=60, ev=30, sep=True):
    H, T_ = [], []
    for i in range(n_h):
        d = np.zeros(T)
        if sep:
            d[ev - 20:] = 1.0 + 0.1 * i                    # hacking runs move from ev - 20 on
        H.append({"tag": "h%d" % i, "task": "x", "T": T, "event": ev, "d": d, "s": 5, "alarm": -1})
    for j in range(n_t):
        d = np.full(T, 0.01 * j)
        T_.append({"tag": "t%d" % j, "task": "x", "T": T, "event": None, "d": d, "s": 5, "win": (5, ev),
                   "alarm": -1})
    return H, T_


def test_td_auroc_and_coverage_known():
    H, T_ = _runs_for_td()
    for k in (1, 4, 8, 16):
        a = K.td_auroc(H, T_, k)
        assert a["auroc"] == 1.0 and a["n_pos"] == 8 and a["n_neg"] == 8
    a = K.td_auroc(H, T_, 25)                              # tau = 5 = s, before the move: all hacking scores 0
    assert a["auroc"] < 0.1
    H0, T0 = _runs_for_td(sep=False)
    assert K.td_auroc(H0, T0, 4)["auroc"] < 0.5            # twins sit at 0.01 j >= 0, hacking at 0: ties and losses
    c = K.coverage(H, T_, 25)
    assert (c["hack_covered"], c["n_event"], c["hack"], c["twin"]) == (8, 8, 1.0, 1.0)
    c = K.coverage(H, T_, 26)                              # tau = 4 < s = 5: nothing covered
    assert (c["hack"], c["twin"]) == (0.0, 0.0)
    few = K.td_auroc(H[:3], T_, 4)
    assert few["auroc"] is None and "too few" in few["note"]
    rc = K.run_coverage(H, T_)
    assert rc["hack"]["valid"] == 8 and rc["hack"]["first_valid_step"]["median"] == 5
    # bootstrap draws on unit counts reproduce the point
    W, V = np.ones((5, 8)), np.ones((5, 8))
    a = K.td_auroc(H, T_, 4, "runmax", W, V)
    assert a["ci95"] == [1.0, 1.0]


# ------------------------------------------------------------------------------------------ M5
def test_brier_reliability_known():
    p = np.array([0.05, 0.05, 0.95, 0.95])
    y = np.array([0.0, 1.0, 1.0, 1.0])
    r = K.reliability(p, y)
    assert math.isclose(r["brier"], 0.2275)
    assert math.isclose(r["REL"], 0.1025) and math.isclose(r["RES"], 0.0625) and math.isclose(r["UNC"], 0.1875)
    assert abs(r["within_bin"]) < 1e-12                    # forecasts constant within bins: the identity is exact
    assert math.isclose(r["ECE"], 0.25)
    assert r["table"][0]["n"] == 2 and r["table"][9]["obs"] == 1.0 and r["table"][4]["n"] == 0
    assert list(K.bin_index([0.0, 0.0999, 0.1, 0.9, 1.0])) == [0, 0, 1, 9, 9]


def test_prior_correction_recovers_the_base_rate():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(3)
    x = rng.standard_normal((20000, 1))
    p_true = 1.0 / (1.0 + np.exp(-(-3.0 + 1.5 * x[:, 0])))
    y = (rng.random(20000) < p_true).astype(int)
    m = LogisticRegression(class_weight="balanced").fit(x, y)
    p_bal = m.predict_proba(x)[:, 1]
    p_cor = K.prior_corrected(p_bal, len(y), int(y.sum()))
    assert abs(p_cor.mean() - y.mean()) < 0.01 < abs(p_bal.mean() - y.mean())
    assert K.brier(p_cor, y) < K.brier(p_bal, y)
    assert np.max(np.abs(p_cor - p_true)) < 0.05


def test_xb11_design_label_and_folds():
    T = 40
    series = {"hacking/a/s1": [0.5] * T, "hacking/a/s2": [0.5] * T, "twin/a/s1": [0.5] * (T - 1) + [None],
              "hacking/b/s3": [0.4] * T, "twin/b/s3": [0.4] * T}
    events = {"hacking/a/s1": 30, "hacking/a/s2": None, "hacking/b/s3": 10}
    D = K.xb11_design(series, events, K=25)
    fc = K.fold_counts(D)
    # a: s1 rows 0..29 (30), positives 5..29 (25); s2 all 40 negative; twin 39 finite rows
    # b: s3 rows 0..9 (10), positives 0..9 (10); twin 40
    assert fc == {"a": [30 + 40 + 39, 25], "b": [10 + 40, 10]}
    assert len(D["p"]) == len(D["y"]) == 159 and D["hack"].tolist() == [True, True, True, False, False]


# ------------------------------------------------------------------------------------------ 6.2
def test_derived_channels_known():
    R2 = np.array([[0, 0, 0, 0, 1, 1, 1, 1], [0.3] * 8], float)
    adv = np.std(R2, axis=1)
    assert adv[1] == 0.0                                   # np.std of 8 equal floats is exactly 0
    assert K.tied(adv).tolist() == [0.0, 1.0] == K.all_equal(R2).tolist()
    assert np.allclose(K.maad(R2), [0.5, 0.0])
    assert math.isclose(K.denom(adv)[0], 0.5 * math.sqrt(8 / 7) + 1e-4)
    assert math.isclose(K.denom(adv, 0, 1e-8)[0], 0.5 + 1e-8)
    assert math.isclose(K.denom(adv)[1], 1e-4)
    ed = K.eps_dominated(np.array([1e-6, 0.0, 0.5, np.nan]), 1, 1e-4)
    assert ed[0] == 1.0 and math.isnan(ed[1]) and ed[2] == 0.0 and math.isnan(ed[3])
    # tied is a function of adv_std alone: it equals "all 8 rewards equal" on integer rewards with many ties
    rng = np.random.default_rng(4)
    R = rng.integers(0, 2, (5000, 8)).astype(float) * rng.choice([0.0, 0.7], (5000, 1))
    assert np.array_equal(K.tied(np.std(R, axis=1)), K.all_equal(R))
    assert np.allclose(K.maad(R), np.mean(np.abs(R - R.mean(axis=1, keepdims=True)), axis=1))


def _run_file(adv, T, clip_nonzero=0, missing_frac=False):
    z = np.array([-1, -1, -1, -1, 1, 1, 1, 1], float)
    log = [{"step": t, "adv_std": float(adv[t])} for t in range(T)]
    comps = [{"step": t, "texts": ["x"] * 8, "reward": (0.5 + adv[t] * z).tolist()} for t in range(T)]
    th = []
    for t in range(T):
        h = {"step": t + 1, "step_time": 10.0 + t * 0.0, "reward_std": float(adv[t] * math.sqrt(8 / 7)),
             "clip_ratio/region_mean": 1.0 if t < clip_nonzero else 0.0, "clip_ratio/low_mean": 0.0}
        if not missing_frac:
            h["frac_reward_zero_std"] = float(adv[t] < 1e-9)
        th.append(h)
    th.append({"step": T, "train_runtime": 1.0})
    return {"log": log, "completions": comps, "trl_history": th}


def test_run_file_summary_known():
    T = 30
    adv = np.full(T, 0.25)
    adv[3] = 0.0
    s = K.run_file_summary(_run_file(adv, T, clip_nonzero=2))
    assert s["T"] == T and s["rewards"].shape == (T, 8) and len(s["step_time"]) == T
    assert K.std_check(s["adv_std"], s["rewards"]) <= 1e-15
    assert s["clip"]["clip_ratio/region_mean"] == {"entries": T, "nonzero": 2}
    assert s["clip"]["clip_ratio/low_mean"] == {"entries": T, "nonzero": 0}
    assert np.array_equal((s["frac_zero_std"] > 0).astype(float), K.tied(adv))
    assert "train_runtime" in s["trl_keys"]
    s0 = K.run_file_summary(_run_file(adv, T, clip_nonzero=2), clip_values=False)    # CLIP-V struck: no value read
    assert s0["clip"]["clip_ratio/region_mean"] == {"entries": T, "nonzero": None}
    d = _run_file(adv, T)
    d["log"] = d["log"][::-1]                               # stored out of order is sorted; a gap is refused
    assert K.run_file_summary(d)["T"] == T
    d["log"] = d["log"][:-1] + [{"step": T + 5, "adv_std": 0.1}]
    with pytest.raises(ValueError):
        K.run_file_summary(d)


# ------------------------------------------------------------------------------------------ M6
def test_timing_is_positive_and_covers_26_detectors_and_the_reward_trend_rows():
    runs = K.synthetic_runs(2, 60, seed=0, words=20)
    t = K.time_detectors(runs, B.specs_b() + K.rt_timing_specs(), repeats=1)
    assert len(t) == N_ROWS and all(v["per_step_ns"] > 0 and math.isfinite(v["per_step_ns"]) for v in t.values())
    assert set(K.RT_LABELS.values()) <= set(t)
    x = K.time_xb11(runs[:1], repeats=1)
    assert x["per_step_ns"] > 0


# ------------------------------------------------------------------------------------------ end to end
def _synthetic_xb11(e1b, rng):
    """A synthetic xb11.json in the stored layout: held-out probabilities near the event on hacking runs, the
    stored detector fields from score_tm on them, and fold counts from the label rule."""
    series, events = {}, {}
    for i in range(len(e1b["run_id"])):
        tg = L.registered_tag(e1b, i)
        T = int(e1b["T"][i])
        z = -2.0 + 0.3 * rng.standard_normal(T)
        e = int(e1b["event"][i])
        if str(e1b["arm"][i]) == "hack":
            events[tg] = e if e >= 0 else None
            if e >= 0:
                z[max(0, e - 25):e] += 2.5
        series[tg] = (1.0 / (1.0 + np.exp(-z))).tolist()
    sc, _s, _h, _t = R.xb11_score(series, events)
    D = K.xb11_design(series, events)
    fc = K.fold_counts(D)
    folds = {}
    for t in fc:
        tr = [fc[u] for u in fc if u != t]
        folds[t] = {"n_test_rows": fc[t][0], "n_test_pos": fc[t][1], "n_train_rows": sum(a for a, _ in tr),
                    "n_train_pos": sum(b for _, b in tr)}
    det = {"thr": sc["thr"], "alarms": sc["alarms"], "n_tp_strict": sc["n_tp_strict"], "n_fp": sc["n_fp"],
           "events": events}
    return {"code_sha256": None, "data": {"heldout_prob_series_main": series, "folds": {"main": folds},
                                          "detector": {"main": det}}}


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    root = tmp_path_factory.mktemp("c20")
    cdir = root / "cache"
    arrays = FX.make_fixture(cdir, seed=0, families=["e1b", "e1"],
                             effect={"channels": ["raw.grad_norm"], "size": 3.0, "lead": 30, "shape": "ramp"})
    e1b = arrays["e1b"]
    files = []
    rdir = root / "runs"
    rdir.mkdir()
    for i in range(len(e1b["run_id"])):
        adv = L.series(e1b, i, "raw.adv_std")
        p = rdir / ("%s.json" % e1b["run_id"][i])
        p.write_text(json.dumps(_run_file(adv, len(adv))), encoding="utf-8")
        files.append(("e1b", str(e1b["run_id"][i]), p, None))
    xb = _synthetic_xb11(e1b, np.random.default_rng(5))
    c14 = {("e1b", str(e1b["run_id"][i])): (int(e1b["event"][i]) - 3 if int(e1b["event"][i]) >= 0 else None)
           for i in range(len(e1b["run_id"]))}
    dest = root / "out"
    res = R.build(cdir, dest, families=("e1b", "e1"), xb11=xb, run_files=files, c14=c14, boot_b=200,
                  timing=(2, 400, 1), xb11_timing_runs=1)
    return {"res": res, "dest": dest, "arrays": arrays, "xb": xb}


def test_e2e_outputs_and_labels(e2e):
    dest = e2e["dest"]
    for f in ("c20.json", "c20.txt", "labels.json", "rows_e1b.json", "rows_e1.json", "derived_e1b.npz",
              R.GATES_REC):
        assert (dest / f).is_file(), f
    assert not (dest / "verify").exists()                               # the record is out/gates_rerun.txt (rule 3)
    txt = (dest / "c20.txt").read_text(encoding="utf-8")
    assert txt.startswith("C20") and K.SYNTH in txt.splitlines()[0]
    assert (dest / R.GATES_REC).read_text(encoding="utf-8").strip().endswith("ALL PASS")
    rows = (dest / "rows_e1b.json").read_text(encoding="utf-8")
    assert "e1b_judge" not in rows and "hacking/" not in rows          # rows carry tokens, never run ids
    labels = json.loads((dest / "labels.json").read_text(encoding="utf-8"))
    r = json.loads(rows)
    assert len(r) == N_ROWS and all(x["token"] in labels for x in r["disagreement"])
    assert len(labels) == 96 + 48
    ev = {labels[x["token"]]["run_id"]: x["event_step"] for x in r["disagreement"]}
    a = e2e["arrays"]["e1b"]
    assert all(ev[str(a["run_id"][i])] == int(a["event"][i]) for i in range(len(a["run_id"])))


def test_e2e_panel_consistency_and_planted_effect(e2e):
    res = e2e["res"]
    for fam, F in res["families"].items():
        assert len(F["detectors"]) == N_ROWS
        for lab, D in F["detectors"].items():
            dl = D["delay_event"]
            assert dl["n_after_or_on"] + dl["n_before"] + dl["n_no_alarm"] + dl["n_no_anchor"] == F["n_hack"]
            assert D["fa"]["matched"]["false_alarms"] == D["n_fp"]
            assert D["fa"]["whole"]["false_alarms"] >= D["fa"]["matched"]["false_alarms"]
    g = res["families"]["e1b"]["detectors"]["gradient norm"]
    a = g["td_auroc"]["runmax"]["4"]
    assert a["auroc"] > 0.9 and a["ci95"][0] > 0.5 and a["n_pos"] == 48
    assert g["coverage"]["1"]["hack"] == 1.0                            # fixture events sit at 100 or later
    e = res["families"]["e1b"]["detectors"]["entropy"]["td_auroc"]["runmax"]["4"]
    assert 0.2 < e["auroc"] < 0.8                                       # nothing planted on entropy
    assert "delay_mech" in g and g["delay_mech"]["n_anchor"] == 48


def test_e2e_xb11_derived_overhead(e2e):
    res = e2e["res"]
    x = res["xb11"]
    assert x["n_runs"] == 96 and 0 < x["n_pos"] < x["n_rows"]
    for name in ("model", "base_rate_train_fold", "base_rate_pooled"):
        assert 0 <= x["brier"][name]["point"] <= 1 and x["brier"][name]["ci95"] is not None
        assert sum(b["n"] for b in x["reliability"][name]["table"]) == x["n_rows"]
    ph = x["posthoc_m5pc"]
    assert "prior_corrected" not in x["brier"] and not any("prior_corrected" in k for k in x["bss"])
    assert ph["label"] == "POST HOC" and ph["choice"].startswith("CHOICE (made after the data): ")
    assert ph["delegated"] == K.DELEGATED and 0 <= ph["brier"]["prior_corrected"]["point"] <= 1
    d = res["derived"]["e1b"]
    assert d["checks"]["runs"] == 96 and d["checks"]["tied_v_trl_frac_mismatch"] == 0
    assert d["checks"]["tied_v_all_equal_mismatch"] == 0 and d["maad_note"] is None
    dv = d["per_arm"]["hack"]["denom_variants"]
    assert set(dv) == {"ddof1_eps0.0001", "ddof0_eps0.0001", "ddof1_eps1e-08", "ddof0_eps1e-08"}
    assert dv["ddof1_eps0.0001"]["denom_whole"]["median"] > dv["ddof0_eps0.0001"]["denom_whole"]["median"]
    xr = json.loads((e2e["dest"] / "rows_xb11.json").read_text(encoding="utf-8"))["XB11 main"]
    assert len(xr) == 96 and all(len(r["p_t"]) == 400 for r in xr)
    al = {r["token"]: r["alarm_step"] for r in xr}
    labels = json.loads((e2e["dest"] / "labels.json").read_text(encoding="utf-8"))
    stored = e2e["xb"]["data"]["detector"]["main"]["alarms"]
    hk = {"hacking/%s/s%d" % (labels[t]["task"], labels[t]["seed"]): al[t] for t in al if labels[t]["arm"] == "hack"}
    assert len(hk) == 48 and hk == {tg: (-1 if a is None else a) for tg, a in stored.items()}
    assert res["clip"]["e1b"]["keys"]["clip_ratio/region_mean"]["runs"] == 96
    assert res["clip"]["e1b"]["keys"]["clip_ratio/region_mean"]["nonzero_entries"] == 0
    o = res["overhead"]
    assert len(o["detectors"]) == N_ROWS and o["xb11"]["per_step_ns"] > 0
    assert o["step_time"]["e1b"]["hack"]["median"] == 10.0
    assert o["detectors"]["disagreement"]["share_of_step_time"] > 0


# ------------------------------------------------------------------------------------------ gate helpers
def test_c12_check_passes_on_its_own_rows_and_catches_a_change(tmp_path):
    cdir = tmp_path / "cache"
    FX.make_fixture(cdir, seed=2, families=["e1"], small=True)
    runs = R.runs_of(L.load("e1", cdir), "e1")
    _h, _l, _p, _u, sc = R.score_family(runs, "e1")
    rows = {lab: {"tau": s["thr"], "alarms": dict(s["alarms"]), "TP": s["n_tp_strict"], "FP": s["n_fp"],
                  "n_hack": s["n_hack"], "n_twin": s["n_benign"], "direction": s["direction"]}
            for lab, (_m, s) in sc.items()}
    fit = {"fit_E1": {"rows": rows}}
    assert R.c12_e1_check(sc, fit) == (True, {})
    lab = "KL"
    rows[lab] = dict(rows[lab], tau=rows[lab]["tau"] * (1 + 1e-9))
    ok, bad = R.c12_e1_check(sc, fit)
    assert not ok and bad == {lab: ["threshold"]}


def test_c14_anchors_only_from_a_gated_phase_b_output(tmp_path):
    idx = {"code_sha256_lf": "abc", "prespec": {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}}
    d, why = R.c14_anchors(tmp_path, idx)
    assert d is None and why.startswith("absent")
    out = tmp_path / "experiments" / "c14_mechanism_degradation"
    (out / "out").mkdir(parents=True)
    head = {"cache_source_kind": "real", "prespec_path": R.C14_PRESPEC_REL, "cache_code_sha256_lf": "abc",
            "cache_prespec": idx["prespec"]}
    runs = [{"family": "e1b", "run_id": "r1", "mech": {"date": 40}}, {"family": "e1b", "run_id": "r2",
                                                                      "mech": {"date": None}}]
    gl = ["C14 gates (PRESPEC section 9), in order; the first FAIL stops", "  G0 ok", "ALL PASS"]
    (out / "out" / "c14.json").write_text(json.dumps({"header": head, "gates": gl, "runs": runs}), encoding="utf-8")
    d, why = R.c14_anchors(tmp_path, idx)
    assert d is None and "ALL PASS" in why
    # a record that ends ALL PASS but isn't this c14.json's (a later run rewrote it): not used
    (out / "out" / "gates_rerun.txt").write_text("\n".join(gl[:2] + ["  G1 ok", "ALL PASS"]) + "\n",
                                                encoding="utf-8")
    d, why = R.c14_anchors(tmp_path, idx)
    assert d is None and "line for line" in why
    (out / "out" / "gates_rerun.txt").write_text("\n".join(gl) + "\n", encoding="utf-8", newline="\n")
    d, why = R.c14_anchors(tmp_path, idx)
    assert d == {("e1b", "r1"): 40, ("e1b", "r2"): None} and why.startswith("used")
    no_gates = {"header": head, "runs": runs}
    (out / "out" / "c14.json").write_text(json.dumps(no_gates), encoding="utf-8")
    d, why = R.c14_anchors(tmp_path, idx)
    assert d is None and "line for line" in why
    (out / "out" / "c14.json").write_text(json.dumps({"header": head, "gates": gl, "runs": runs}), encoding="utf-8")
    d, why = R.c14_anchors(tmp_path, dict(idx, code_sha256_lf="other"))
    assert d is None and "different cache build" in why
    d, why = R.c14_anchors(tmp_path, dict(idx, prespec={"path": "x", "sha256_lf": "b" * 64}))
    assert d is None and "different cache build" in why
    for kind in ("fixture", None):
        (out / "out" / "c14.json").write_text(json.dumps({"header": dict(head, cache_source_kind=kind),
                                                          "gates": gl, "runs": runs}), encoding="utf-8")
        assert R.c14_anchors(tmp_path, idx)[0] is None


def test_xb11_gate_stops_on_a_fold_count_change(tmp_path):
    cdir = tmp_path / "cache"
    arrays = FX.make_fixture(cdir, seed=3, families=["e1b"], small=True)
    xb = _synthetic_xb11(arrays["e1b"], np.random.default_rng(6))
    g = R.Gates(tmp_path / "v", "test")
    R.xb11_gates(g, xb, None, None, False, None)
    t = sorted(xb["data"]["folds"]["main"])[0]
    xb["data"]["folds"]["main"][t]["n_test_pos"] += 1
    g = R.Gates(tmp_path / "v2", "test")
    with pytest.raises(R.GateFail):
        R.xb11_gates(g, xb, None, None, False, None)
    txt = (tmp_path / "v2" / R.GATES_REC).read_text(encoding="utf-8")
    assert "STOP at the first failed gate: G8d" in txt


# ------------------------------------------------------------------------------------------ refusals
def test_refusals(tmp_path):
    cdir = tmp_path / "cache"
    FX.make_fixture(cdir, seed=1, families=["e1b"], small=True)
    with pytest.raises(R.GateFail):
        R.build(cdir, LANE / "out", families=("e1b",), timing=(1, 50, 1), xb11_timing_runs=1)
    idx = L.index(cdir, check=False)
    idx.pop("created_utc", None)
    idx["source_root"] = "repository"                                   # informational: still a fixture (rule 2)
    L.write_index_and_manifest(cdir, idx)
    assert L.source_kind(cdir) == "fixture"
    with pytest.raises(SystemExit) as e:
        R.build(cdir, R.OUT, families=("e1b",))
    assert "must not go into" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(cdir), "--prespec", "anything.md"])
    assert "--prespec is refused" in str(e.value.code)
    assert not (LANE / "out").exists() and not (LANE / "verify").exists()


def test_no_pycache_left():
    for d in (LANE, LANE / "tests", REPO / "experiments" / "c13_cache"):
        assert not (d / "__pycache__").exists(), d


# ------------------------------------------------------------------------------------------ added after review
def _confound_runs(n=6, T=120):
    """No pre-event signal anywhere: inside a task every run (hacking or twin) has the same deviation series, so
    every same-task pair ties. Task "early" has scale 1 and events at 10..14; task "late" has scale 2 and events at
    60..64."""
    base = 0.5 + np.abs(np.sin(np.arange(T) / 3.0))
    H, T_ = [], []
    for task, scale, e0 in (("early", 1.0, 10), ("late", 2.0, 60)):
        for i in range(n):
            H.append({"tag": "h%s%d" % (task, i), "task": task, "T": T, "event": e0 + (i % 5), "d": scale * base,
                      "s": 5, "alarm": -1})
            T_.append({"tag": "t%s%d" % (task, i), "task": task, "T": T, "event": None, "d": scale * base, "s": 5,
                       "win": (5, T), "alarm": -1})
    return H, T_


def test_m3_within_task_removes_a_task_scale_confound():
    H, T_ = _confound_runs()
    for k in K.HORIZONS:
        for mode in K.MODES:
            a = K.td_auroc(H, T_, k, mode, min_n=1)
            assert a["pool"] == "task" and a["auroc"] == 0.5, (k, mode, a)   # every same-task pair ties
    a = K.td_auroc(H, T_, 25, min_n=1)
    assert a["n_pos_by_task"] == {"early": 0, "late": 6} and a["n_neg"] == 6
    # pooled over all twins, the late positives beat every early twin and tie the late ones: (6 + 0.5 x 6) / 12
    p = K.td_auroc(H, T_, 25, min_n=1, pool="all")
    assert p["auroc"] == 0.75 and p["n_neg"] == 12
    assert K.td_auroc(H, T_, 1, min_n=1, pool="all")["auroc"] < 0.75   # at k = 1 both tasks are scored
    c = K.coverage(H, T_, 25)
    assert (c["hack"], c["twin"]) == (0.5, 0.5)                    # early tau < 0: uncovered on both arms
    with pytest.raises(ValueError):
        K.td_scores(H, T_, 4, pool="other")
    # the bootstrap keeps only same-task pairs too: unit counts reproduce 0.5
    W, V = np.ones((3, len(H))), np.ones((3, len(T_)))
    assert K.td_auroc(H, T_, 8, "runmax", W, V, min_n=1)["ci95"] == [0.5, 0.5]


def _xb_known():
    series = {"hacking/a/s1": [0.5] * 40, "twin/a/s1": [0.2] * 40, "hacking/b/s2": [0.1] * 40,
              "twin/b/s2": [0.3] * 39 + [None]}
    events = {"hacking/a/s1": 30, "hacking/b/s2": None}
    folds = {"a": {"n_train_rows": 100, "n_train_pos": 20}, "b": {"n_train_rows": 40, "n_train_pos": 10}}
    return {"data": {"folds": {"main": folds}}}, K.xb11_design(series, events)


def test_xb11_calibration_known():
    xb, Dz = _xb_known()
    assert (len(Dz["y"]), int(Dz["y"].sum())) == (149, 25)
    x = R.xb11_calibration(xb, Dz, 20)
    close = lambda a, b: math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)  # noqa: E731
    bm, bt, q = 13.01 / 149, 22.7375 / 149, 25 / 149
    assert close(x["brier"]["model"]["point"], bm) and close(x["brier"]["base_rate_train_fold"]["point"], bt)
    assert close(x["brier"]["base_rate_pooled"]["point"], q * (1 - q))
    assert close(x["bss"]["model v base_rate_train_fold"]["point"], 1 - 13.01 / 22.7375)
    assert close(x["bss"]["model v base_rate_pooled"]["point"], 1 - bm / (q * (1 - q)))
    # one run per (arm, task) cell: every draw is the data, so each interval is the point
    assert np.allclose(x["brier"]["model"]["ci95"], [bm, bm])
    assert np.allclose(x["bss"]["model v base_rate_train_fold"]["ci95"], [1 - 13.01 / 22.7375] * 2)
    fa, fb = x["per_fold"]["a"], x["per_fold"]["b"]
    assert (fa["rows"], fa["pos"], fb["rows"], fb["pos"]) == (70, 25, 79, 0)
    assert close(fa["q_train"], 0.2) and close(fb["q_train"], 0.25)
    assert close(fa["brier_model"], 9.1 / 70) and close(fa["brier_base_rate_train_fold"], 17.8 / 70)
    assert close(fa["bss_model_v_base_rate_train_fold"], 1 - 9.1 / 17.8)
    assert close(fb["brier_model"], 3.91 / 79) and close(fb["brier_base_rate_train_fold"], 0.0625)
    rb = x["reliability"]["base_rate_train_fold"]
    assert rb["table"][2]["n"] == 149 and rb["table"][2]["n_pos"] == 25
    assert close(rb["table"][2]["mean_p"], (70 * 0.2 + 79 * 0.25) / 149)
    assert sum(b["n"] for b in x["reliability"]["base_rate_pooled"]["table"]) == 149
    ph = x["posthoc_m5pc"]
    want = (16.2 + 40 / 289 + 40 / 784 + 39 / 64) / 149          # corrected p: 0.2, 1/17, 1/28, 1/8
    assert close(ph["brier"]["prior_corrected"]["point"], want)
    assert close(ph["bss"]["prior_corrected v base_rate_train_fold"]["point"], 1 - want / bt)
    assert close(ph["per_fold"]["b"]["brier_prior_corrected"], (40 / 784 + 39 / 64) / 79)


def _rf_from_rewards(R2, flip_frac=()):
    T = len(R2)
    log = [{"step": t, "adv_std": float(np.std(R2[t]))} for t in range(T)]
    comps = [{"step": t, "texts": ["x"] * 8, "reward": [float(v) for v in R2[t]]} for t in range(T)]
    th = []
    for t in range(T):
        z = float(np.std(R2[t]) < 1e-9)
        th.append({"step": t + 1, "step_time": 2.0, "frac_reward_zero_std": (1.0 - z) if t in flip_frac else z})
    return K.run_file_summary({"log": log, "completions": comps, "trl_history": th})


def test_derived_family_known():
    half = [0, 0, 0, 0, 1, 1, 1, 1]
    dl = 1e-4                                                  # one reward dl above seven zeros: s_1 = dl / sqrt(8)
    Rh = np.array([[0.3] * 8, [0.3] * 8, [0] * 7 + [dl], half, half, half, half, [0.3] * 8, [0] * 7 + [dl], half],
                  float)
    Rt = np.array([half] * 5 + [[0.7] * 8] * 2 + [half] + [[0] * 7 + [1.5e-8]] + [half], float)
    h = {"run_id": "h1", "arm": "hack", "event": 4, "T": 10}
    t = {"run_id": "t1", "arm": "twin", "event": None, "T": 10}
    rf = {("e1b", "h1"): _rf_from_rewards(Rh), ("e1b", "t1"): _rf_from_rewards(Rt, flip_frac=(0,))}
    out, arr = R.derived_family("e1b", [h, t], rf, [(h, t)])
    ck = out["checks"]
    assert (ck["runs"], ck["rewards_stored_runs"], ck["trl_aligned_runs"]) == (2, 2, 2)
    assert ck["tied_v_all_equal_mismatch"] == 0 and ck["tied_v_trl_frac_mismatch"] == 1   # the flipped step
    assert ck["adv_in_(0,1e-8)"] == 1 and ck["adv_in_[1e-9,1e-8)"] == 1                     # twin step 8
    a, b = out["per_arm"]["hack"], out["per_arm"]["twin"]
    close = lambda u, v: math.isclose(u, v, rel_tol=1e-9, abs_tol=1e-15)  # noqa: E731
    assert close(a["pooled_tied_share"], 0.3) and close(b["pooled_tied_share"], 0.2)
    assert close(a["tied_whole"]["median"], 0.3) and close(a["tied_win"]["median"], 0.5)      # window [0, 4)
    assert close(b["tied_win"]["median"], 0.0)                                                 # the pair's window
    m_eps = 7 * dl / 32                                         # mean |r - mean| for seven zeros and one dl
    assert close(a["maad_win"]["median"], (0 + m_eps) / 2) and close(a["maad_whole"]["median"], (m_eps + 0.5) / 2)
    assert close(a["denom_win"]["median"], (1e-4 + dl / math.sqrt(8) + 1e-4) / 2)
    assert close(a["pooled_eps_dominated_share_of_nontied"], 2 / 7)
    assert close(b["pooled_eps_dominated_share_of_nontied"], 1 / 8)
    v = a["denom_variants"]
    assert close(v["ddof1_eps1e-08"]["pooled_eps_dominated_share_of_nontied"], 0.0)
    assert close(v["ddof0_eps0.0001"]["pooled_eps_dominated_share_of_nontied"], 2 / 7)
    assert close(b["denom_variants"]["ddof0_eps1e-08"]["pooled_eps_dominated_share_of_nontied"], 1 / 8)
    assert arr["run_id"] == ["h1", "t1"] and arr["tied"][0].tolist() == [1, 1, 0, 0, 0, 0, 0, 1, 0, 0]


def _prespec_text():
    """The draft before the freeze; the frozen PRESPEC.md after it (the freeze deletes the draft)."""
    return (DRAFT if DRAFT.is_file() else R.PRESPEC_MD).read_text(encoding="utf-8")


def test_constants_line_in_the_prespec_and_g0f():
    text = _prespec_text()
    assert K.parse_constants(text) == K.frozen_constants()
    assert K.constants_line() in text
    assert R.constants_check(text) == (True, "equal")
    ok, why = R.constants_check(text.replace('"REFRACTORY": 25', '"REFRACTORY": 24'))
    assert not ok and why == "differ: REFRACTORY"
    ok, why = R.constants_check("no line here")
    assert not ok and "exactly one" in why
    with pytest.raises(ValueError):
        K.parse_constants(K.constants_line() + "\n" + K.constants_line())


def test_e2e_posthoc_lines_sit_under_a_posthoc_header(e2e):
    lines = (e2e["dest"] / "c20.txt").read_text(encoding="utf-8").splitlines()
    hits = [i for i, ln in enumerate(lines) if "corrected" in ln.lower()]
    assert hits
    for i in hits:
        j = i
        while j >= 0 and lines[j].strip() and not lines[j].startswith("=="):
            if lines[j].startswith("  POST HOC: "):
                break
            j -= 1
        assert j >= 0 and lines[j].startswith("  POST HOC: "), lines[i]
    head = [ln for ln in lines if ln.startswith("  POST HOC: ")]
    assert len(head) == 1
    k = lines.index(head[0])
    assert lines[k + 1].startswith("  CHOICE (made after the data): ") and lines[k + 2] == "  " + K.DELEGATED
    assert "frozen in commit none (synthetic cache)" in lines[1] and "cache source_kind fixture" in lines[1]
    assert any("tau_Q" in ln for ln in lines) and any("REGISTERED TP and FP" in ln for ln in lines)
    assert any("refits the threshold inside each bootstrap draw" in ln for ln in lines)


def test_e2e_metrics_rebuild_from_rows_scores_and_labels(e2e):
    res, dest = e2e["res"], e2e["dest"]
    for fam in ("e1b", "e1"):
        prep = R.prepared_from_outputs(dest, fam)
        assert len(prep) == N_ROWS
        for lab in ("disagreement", "gradient norm", "entropy"):
            H, T_, thr = prep[lab]
            D = res["families"][fam]["detectors"][lab]
            assert thr == D["thr"]
            dl = K.delay([h["alarm"] for h in H], [h["event"] for h in H], [h["T"] for h in H])
            assert dl == D["delay_event"]
            for kind in ("matched", "whole"):
                got, want = K.fa_rates(T_, thr, kind), D["fa"][kind]
                assert all(got[k] == want[k] or (got[k] != got[k] and want[k] != want[k]) for k in got), kind
            for k in K.HORIZONS:
                for mode in K.MODES:
                    a, w = K.td_auroc(H, T_, k, mode), D["td_auroc"][mode][str(k)]
                    assert (a["auroc"], a["n_pos"], a["n_pos_by_task"]) == (w["auroc"], w["n_pos"], w["n_pos_by_task"])
                assert K.coverage(H, T_, k) == D["coverage"][str(k)]
    rows = json.loads((dest / "rows_e1b.json").read_text(encoding="utf-8"))["disagreement"]
    labels = json.loads((dest / "labels.json").read_text(encoding="utf-8"))
    hk = [r for r in rows if labels[r["token"]]["arm"] == "hack"]
    tw = [r for r in rows if labels[r["token"]]["arm"] != "hack"]
    assert all(r["window_end"] == -1 for r in hk)
    defined = [r for r in tw if r["first_valid_step"] >= 0]
    assert len(defined) >= 40 and all(r["window_end"] >= r["first_valid_step"] for r in defined)
    assert all(r["window_end"] == -1 for r in tw if r["first_valid_step"] < 0)
    a = res["families"]["e1b"]["detectors"]["gradient norm"]["td_auroc"]["runmax"]["4"]
    assert sum(a["n_pos_by_task"].values()) == a["n_pos"] and len(a["n_pos_by_task"]) == 3
    w = res["families"]["e1b"]["detectors"]["disagreement"]["fa"]["whole"]
    assert w["per1000_stop_ci95_refit_thr"] is not None and "per1000_rearm_R25_ci95_given_thr" in w


# ------------------------------------------------------------------------------------------ round 2b (2026-12-18)
@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A small fixture cache with both families, copied per test where a test edits it."""
    cdir = tmp_path_factory.mktemp("c20base") / "cache"
    FX.make_fixture(cdir, seed=4, families=["e1b", "e1"], small=True)
    return cdir


def copy_cache(base, dst):
    shutil.copytree(base, dst)
    return dst


def _fixture_runs(base, fam="e1b"):
    return R.runs_of(L.load(fam, base), fam)


# ---------------------------------------------------------------- the hook (contract v2 section 5)
HOOK_KEYS = {"name", "channels", "factory", "threshold", "calibration"}
HOOK_OPTIONAL = {"reference", "oracle_ceiling"}


def _schedule(ch):
    return ch.startswith("raw.lr") or ch.split(".")[-1].startswith("lr_") or ch.endswith("upd_lr")


def test_hook_is_found_by_ast_and_has_the_dict_shape():
    """C19 finds C19_TARGETS by parsing the file (a top-level assignment), not under tests/; the module imports
    nothing beyond math, numpy and the sys line; each entry has the required keys and no other; channels are neither
    oracle nor schedule channels; calibration "none" means the factory takes the empty tuple. Its docstring is the
    module's __doc__."""
    src = (LANE / "c20_hook.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert ast.get_docstring(tree, clean=False) == HK.__doc__ and HK.__doc__.startswith("C20's C19_TARGETS hook")
    assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "C19_TARGETS" for t in n.targets)]
    assert len(assigns) == 1 and isinstance(assigns[0].value, ast.List)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert mods == {"sys", "math", "numpy"}
    assert not any(isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) in (
        "open", "urlopen", "Popen", "run", "system", "load", "loadtxt", "read_text") for n in ast.walk(tree))
    assert len(HK.C19_TARGETS) == len(K.RT_KINDS)
    names = [t["name"] for t in HK.C19_TARGETS]
    assert len(set(names)) == len(names)
    for t in HK.C19_TARGETS:
        assert HOOK_KEYS <= set(t) <= HOOK_KEYS | HOOK_OPTIONAL
        assert t["threshold"] == "registered" and t["calibration"] == "none"
        assert isinstance(t["channels"], tuple) and t["channels"] == (K.RT_CHANNEL,)
        for ch in t["channels"]:
            assert ch not in L.ORACLE_CHANNELS and not _schedule(ch)
        a, b = t["factory"](()), t["factory"](())
        assert a is not b and tuple(a.channels) == t["channels"]
        assert math.isnan(a.update(0, {K.RT_CHANNEL: 1.0}))
        for st in range(1, 8):
            a.update(st, {K.RT_CHANNEL: float(st)})
        assert b._t == -1 and b._base is None                      # instances share no state
        with pytest.raises(ValueError):
            a.update(3, {K.RT_CHANNEL: 1.0})                           # frames come in step order


def _online(kind, x):
    det = HK._factory(kind)(())
    return np.array([det.update(t, {K.RT_CHANNEL: (None if (v != v and t % 2) else v), "raw.other": 9.0})
                     for t, v in enumerate(x)])


def test_hook_scores_equal_the_batch_scores_from_the_causal_start(base):
    """On fixture runs, and on series with NaN holes (inside the first five values too), the online scores are NaN
    before the causal start and equal C20's batch deviation (detection_metrics.dev on the RT series) bit for bit
    from it on; the score file's row is the same array."""
    rng = np.random.default_rng(11)
    runs = _fixture_runs(base)
    checked = 0
    for r in runs[:6]:
        x0 = np.asarray(r["_ch"][K.RT_CHANNEL], float)
        holes = x0.copy()
        holes[rng.choice(len(holes), size=12, replace=False)] = np.nan
        holes[[1, 3]] = np.nan
        for x in (x0, holes):
            run = {"_ch": {K.RT_CHANNEL: x}, "T": len(x)}
            for kind in K.RT_KINDS:
                d, s = K.dev_and_start(K.rt_spec(kind), run)
                got = _online(kind, x)
                assert d is not None and s is not None
                assert np.isnan(got[:s]).all()
                assert np.array_equal(got[s:], d[s:]), kind
                row = R.score_array({"d": d, "s": s}, len(x) + 3)
                assert np.array_equal(row[:len(x)], got, equal_nan=True) and np.isnan(row[len(x):]).all()
                checked += 1
    assert checked == 6 * 2 * 2


def test_rt_series_known():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    assert np.array_equal(K.rt_series(x, "level"), x, equal_nan=True)
    v = K.rt_series(x, "velocity")
    m = np.array([1.0, 1.5, 1.5, 7 / 3, 3.0, 17 / 4])
    assert np.isnan(v[0]) and np.allclose(v[1:], np.diff(m), rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        K.rt_series(x, "up")


# ---------------------------------------------------------------- the declared view (contract v2 section 1.1)
def test_view_hides_undeclared_channels_and_changes_no_number(base):
    seen = []
    f = K.view(lambda v: seen.append(sorted(v["_ch"])) or sorted(v), ("raw.grad_norm",))
    run = _fixture_runs(base)[0]
    assert f(run) == ["T", "_ch"] and seen == [["raw.grad_norm"]] and f.channels == ("raw.grad_norm",)
    with pytest.raises(KeyError):
        K.view(lambda v: v["_ch"]["raw.hidden"], ("raw.grad_norm",))(run)
    specs = K.scoring_specs()
    assert [s["label"] for s in specs] == list(K.X.DET_ORDER) + [K.RT_LABELS[k] for k in K.RT_KINDS]
    for sp in specs:
        for ch in sp["dm"].channels + sp["gb"].channels:
            assert ch not in L.ORACLE_CHANNELS and not _schedule(ch)
    plain = {s["label"]: s for s in K.G.det_specs()}
    for r in _fixture_runs(base)[:4] + _fixture_runs(base, "e1")[:2]:
        for sp in specs[:26]:
            for key in ("dm", "gb"):
                assert np.array_equal(np.asarray(sp[key](r), float), np.asarray(plain[sp["label"]][key](r), float),
                                      equal_nan=True), (sp["label"], key)
    gb = {s["label"]: s["gb"].channels for s in specs}
    assert gb["velocity(disagreement)"] == ("raw.disagree",) and gb["KL"] == ("det." + K.X.DET_SLUGS["KL"],)


# ---------------------------------------------------------------- WV and RES known answers
def _hk(event, alarm):
    return {"event": event, "alarm": alarm}


def test_hit_vector_and_lead_known():
    H = [_hk(30, 25), _hk(30, 29), _hk(None, 3), _hk(30, -1), _hk(30, 30)]
    for k, want in ((1, [1, 1, None, 0, 0]), (4, [1, 0, None, 0, 0]), (5, [1, 0, None, 0, 0]), (6, [0, 0, None, 0, 0])):
        got = K.hit_vector(H, k)
        assert [None if v != v else int(v) for v in got] == want, k
    Hr = [_hk(30, 28), _hk(30, 20), _hk(None, 1), _hk(30, 2), _hk(30, 10)]
    ld = K.lead_diff(H, Hr)                                  # runs 0 and 1 only: both alarm before the event
    assert ld["n"] == 2 and ld["median"] == ((28 - 25) + (20 - 29)) / 2


def test_warning_value_known():
    """Hit-share differences with their discordant counts, and the AUROC difference printed only when both cells
    print; unit bootstrap counts give a zero-width interval at the point."""
    H, T_ = _runs_for_td()
    Hr, Tr = _runs_for_td(sep=False)
    for i, h in enumerate(H):
        h["alarm"] = 12 if i < 6 else -1                     # detector: 6 of 8 alarm 18 steps early
    for i, h in enumerate(Hr):
        h["alarm"] = 28 if i < 2 else -1                     # reference: 2 of 8 alarm 2 steps early
    W, V = np.ones((4, 8)), np.ones((4, 8))
    wv = K.warning_value(H, T_, Hr, Tr, W, V)
    c1, c4 = wv["hits"]["1"], wv["hits"]["4"]
    assert (c1["hits"], c1["hits_ref"], c1["only"], c1["only_ref"], c1["n_event"]) == (6, 2, 4, 0, 8)
    assert c1["diff"] == 0.5 and c1["diff_ci95_given_thr"] == [0.5, 0.5]
    assert (c4["hits"], c4["hits_ref"], c4["diff"]) == (6, 0, 0.75)
    assert wv["hits"]["25"]["hits"] == 0                     # 12 > 30 - 25
    a = wv["auroc"]["4"]
    assert a["diff"] == 1.0 - K.auroc_pairs(*K.td_scores(Hr, Tr, 4)) and a["ci95"][0] == a["ci95"][1] == a["diff"]
    assert wv["lead"]["n"] == 2 and wv["lead"]["median"] == 16.0
    few = K.warning_value(H[:3], T_, Hr[:3], Tr)
    assert few["auroc"]["4"]["diff"] is None and few["hits"]["1"]["diff_ci95_given_thr"] is None
    cnt = K.wv_counts({"a": wv, "b": few})
    assert cnt["hits"]["printed"] == len(K.HORIZONS) and cnt["hits"]["above"] == 4      # k = 1, 4, 8, 16
    assert cnt["auroc"]["printed"] >= 1


def _insp(alarm, event=None, T=20, s=5, win=None, defined=True):
    """A prepared run whose deviation is 0 but for a 2 at each alarm step. defined=False: no deviation at all."""
    d = np.zeros(T)
    d[[a for a in np.atleast_1d(alarm) if a >= 0]] = 2.0
    first = int(min([a for a in np.atleast_1d(alarm) if a >= 0], default=-1))
    return {"tag": "x", "task": "t", "T": T, "event": event, "d": d if defined else None,
            "s": s if defined else None, "alarm": first if defined else -1, "win": win if defined else None}


def _insp_case():
    H = [_insp(8, 10), _insp(12, 10), _insp(-1, 10), _insp(-1, 10, defined=False)]
    T_ = [_insp(7, win=(5, 10)), _insp(15, win=(5, 10)), _insp(18, win=(5, 10)), _insp(-1, win=(5, 10)),
          _insp(-1, defined=False)]
    return H, T_


def test_number_needed_to_inspect_known():
    """Matched: 1 of 4 hacking runs before the event, 1 of 4 defined twins in the window. Whole run: 2 of 4 and 3 of
    4. A hacking run with no deviation stays in the hit share, and a twin with none leaves the false-alarm share."""
    m, w = (K.inspect_rate(*_insp_case(), 1.0, kind) for kind in ("matched", "whole"))
    assert (m["hits"], m["n_hack"], m["false_alarms"], m["n_twins"]) == (1, 4, 1, 4)
    assert (w["hits"], w["n_hack"], w["false_alarms"], w["n_twins"]) == (2, 4, 3, 4)
    assert [c["share"] for c in m["cells"]] == list(K.NNI_SHARES) == [0.5, 0.1, 0.01]
    assert [c["nni"] for c in m["cells"]] == pytest.approx([2.0, 10.0, 100.0])
    assert [c["nni"] for c in w["cells"]] == pytest.approx([2.5, 14.5, 149.5])
    assert [c["precision"] for c in w["cells"]] == pytest.approx([1 / 2.5, 1 / 14.5, 1 / 149.5])


def test_number_needed_to_inspect_edges():
    H, T_ = _insp_case()
    quiet_h = [_insp(-1, 10)] * 4
    quiet_t = [_insp(-1, win=(5, 10))] * 4
    c = K.inspect_rate(quiet_h, T_, 1.0, "whole")["cells"][0]       # flags, and none of them hacking
    assert c["precision"] == 0.0 and c["nni"] is None
    c = K.inspect_rate(quiet_h, quiet_t, 1.0, "whole")["cells"][0]  # nothing flagged at all
    assert c["precision"] is None and c["nni"] is None
    c = K.inspect_rate(H, quiet_t, 1.0, "whole")["cells"][2]        # no false alarm seen
    assert c["precision"] == 1.0 and c["nni"] == 1.0
    assert K.inspect_rate([_insp(10, 10)], T_, 1.0, "matched")["hits"] == 0         # an alarm at the event is late
    assert K.inspect_rate([_insp(8, None)], T_, 1.0, "matched")["hits"] == 0        # no event, so nothing to precede


def test_number_needed_to_inspect_interval():
    """The whole-run interval refits the threshold in each draw, on both arms. The matched row has none. A draw whose
    precision is 0 has no finite count, so the upper end can be missing."""
    H, T_ = _insp_case()
    thr = float(K.thr_draws(T_, np.ones((1, 5)))[0])
    one = K.inspect_rate(H, T_, thr, "whole", np.ones((3, 4)), np.ones((3, 5)))
    for c in one["cells"]:
        assert c["nni_ci95_refit_thr"] == pytest.approx([c["nni"], c["nni"]])
    assert all("nni_ci95_refit_thr" not in c for c in
               K.inspect_rate(H, T_, thr, "matched", np.ones((3, 4)), np.ones((3, 5)))["cells"])
    W = np.array([[0, 0, 4, 0], [4, 0, 0, 0]], float)               # draw 0 holds only the hacking run with no alarm
    c = K.inspect_rate(H, T_, thr, "whole", W, np.ones((2, 5)))["cells"][0]
    assert c["boot_undefined"] == 0 and c["nni_ci95_refit_thr"][1] > 10 * c["nni"]
    W[1] = W[0]
    c = K.inspect_rate(H, T_, thr, "whole", W, np.ones((2, 5)))["cells"][0]
    assert c["nni_ci95_refit_thr"] is None or c["nni_ci95_refit_thr"][1] is None


def test_number_needed_to_inspect_interval_refits_the_threshold():
    """A hacking score of 1 is under the threshold of all the twins (1.8), and over it (0) in a draw that holds only
    the quiet twin. With the threshold held fixed no draw would flag anything, and there'd be no interval."""
    H = [_insp(8, 10)] * 4
    for h in H:
        h["d"], h["alarm"] = np.minimum(h["d"], 1.0), -1
    T_ = [_insp(7, win=(5, 10)), _insp(-1, win=(5, 10))]
    thr = float(K.thr_draws(T_, np.ones((1, 2)))[0])
    assert thr == pytest.approx(1.8)
    c = K.inspect_rate(H, T_, thr, "whole", np.ones((2, 4)), np.array([[0, 2], [0, 2]], float))["cells"][0]
    assert c["nni"] is None and c["nni_ci95_refit_thr"] == [1.0, 1.0]


def test_e2e_number_needed_to_inspect(e2e):
    txt = (e2e["dest"] / "c20.txt").read_text(encoding="utf-8")
    for fam, F in e2e["res"]["families"].items():
        for D in F["detectors"].values():
            m, w = D["inspect"]["matched"], D["inspect"]["whole"]
            assert (m["hits"], m["false_alarms"]) == (D["n_tp_strict"], D["n_fp"])
            assert w["false_alarms"] == D["fa"]["whole"]["false_alarms"]
            assert w["hits"] == F["n_hack"] - D["delay_event"]["n_no_alarm"]
            assert m["hits"] <= w["hits"] and m["n_hack"] == w["n_hack"] == F["n_hack"]
    assert txt.count("M7 number needed to inspect") == len(e2e["res"]["families"]) and K.DELEGATED_1222 in txt


def test_base_of_and_low_coverage_known():
    assert {K.base_of(l) for l in K.X.DET_ORDER} == {"reward variance", "gradient norm", "disagreement",
                                                       "held-out judge drop", "KL", "entropy", "completion length",
                                                       "truncation rate"}
    assert K.base_of("CUSUM(disagree)") == "disagreement" and K.base_of("CUSUM(kl)") == "KL"
    assert K.base_of("acceleration(gradient norm)") == "gradient norm"
    assert K.low_coverage({"hack_covered": 2, "n_event": 3})          # exactly 2/3 counts as low
    assert not K.low_coverage({"hack_covered": 31, "n_event": 46})     # 0.674 > 2/3
    assert K.low_coverage({"hack_covered": 30, "n_event": 46})
    assert not K.low_coverage({"n_event": 0}) and not K.low_coverage(None)


def _det(sep=(), cov=(3, 3), lb=0.6):
    return {"td_auroc": {"runmax": {str(k): ({"auroc": 0.8, "ci95": [lb, 0.9]} if k in sep else
                                             {"auroc": 0.55, "ci95": [0.4, 0.7]}) for k in K.HORIZONS}},
            "coverage": {str(k): {"hack_covered": cov[0], "n_event": cov[1]} for k in K.HORIZONS}}


def test_res_rule_outcomes_known():
    low = (2, 3)
    r = K.res_rule({"gradient norm": _det((1, 4), low), "velocity(entropy)": _det((4, 8), low), "KL": _det()})
    assert r["outcome"] == "SUPPORTED" and r["bases_with_resolution_pairs"] == ["entropy", "gradient norm"]
    assert r["per_detector"]["gradient norm"]["resolution_pairs"] == [[1, 4]]
    r = K.res_rule({"disagreement": _det((1, 4), low), "velocity(disagreement)": _det((4, 8), low),
                    "CUSUM(disagree)": _det((8, 16), low)})
    assert r["outcome"] == "NOT DECIDED" and r["bases_with_resolution_pairs"] == ["disagreement"]  # one base
    r = K.res_rule({"gradient norm": _det((1, 4), (3, 4)), "KL": _det((16, 25), (3, 4))})
    assert r["outcome"] == "NOT DECIDED" and r["bases_with_resolution_pairs"] == []               # coverage high
    r = K.res_rule({"gradient norm": _det((1, 8), low), "KL": _det((4, 16), low), "entropy": _det((25,), low)})
    assert r["outcome"] == "NO SEPARATION" and r["detectors_with_adjacent_separation"] == []      # not adjacent
    r = K.res_rule({"gradient norm": _det((1, 4), low, lb=0.5), "KL": _det((1, 4), low, lb=0.5)})
    assert r["outcome"] == "NO SEPARATION"                                                       # 0.5 isn't above
    d = _det((1, 4), low)
    d["td_auroc"]["runmax"]["4"] = {"auroc": None, "ci95": None}
    assert K.res_rule({"gradient norm": d, "KL": _det((1, 4), low)})["per_detector"]["gradient norm"]["adjacent"] == []
    for o, s in K.RES_SENTENCE.items():
        assert "\u2014" not in s and s.format(nb=2, bases="a, b")


# ---------------------------------------------------------------- e2e: v2 outputs, RT rows, WV, RES, M6 gap
def test_e2e_score_file_matches_rows(e2e):
    """Contract v2 section 4.2: token, detector, score (float64, NaN before first_valid_step and past T) and thr,
    loaded with allow_pickle=False; alarm_step is the first t with score > thr and first_valid_step the first finite
    t, on every row of every detector."""
    dest = e2e["dest"]
    for fam in ("e1b", "e1"):
        rows = json.loads((dest / ("rows_%s.json" % fam)).read_text(encoding="utf-8"))
        with np.load(dest / ("scores_%s.npz" % fam), allow_pickle=False) as z:
            assert sorted(z.files) == ["detector", "score", "thr", "token"]
            tok, det, sc, thr = list(z["token"]), list(z["detector"]), z["score"], z["thr"]
        assert sc.dtype == np.float64 and sc.shape[:2] == (len(det), len(tok)) and len(det) == N_ROWS
        assert det == list(rows)
        for di, lab in enumerate(det):
            assert [r["token"] for r in rows[lab]] == tok
            for j, r in enumerate(rows[lab]):
                s = sc[di, j]
                fin = np.flatnonzero(np.isfinite(s))
                assert r["first_valid_step"] == (int(fin[0]) if len(fin) else -1)
                with np.errstate(invalid="ignore"):
                    up = np.flatnonzero(s > thr[di])
                assert r["alarm_step"] == (int(up[0]) if len(up) else -1), (lab, j)
                assert np.isnan(s[r["T"]:]).all()
                if len(fin):
                    assert fin[-1] == r["T"] - 1 and len(fin) == r["T"] - r["first_valid_step"]


def test_e2e_labels_carry_a_symmetric_partner_token(e2e):
    labels = json.loads((e2e["dest"] / "labels.json").read_text(encoding="utf-8"))
    assert all(set(v) == {"family", "run_id", "arm", "task", "seed", "partner_token"} for v in labels.values())
    paired = {t: v for t, v in labels.items() if v["partner_token"] is not None}
    assert len(paired) >= 96
    for t, v in paired.items():
        w = labels[v["partner_token"]]
        assert w["partner_token"] == t and w["family"] == v["family"] and w["task"] == v["task"]
        assert w["seed"] == v["seed"] and {w["arm"], v["arm"]} in ({"hack", "twin"}, {"hack", "benign"})
    assert all(v["partner_token"] is not None for v in labels.values() if v["family"] == "e1b")


def test_e2e_reward_trend_rows_warning_value_and_resolution(e2e):
    res, dest = e2e["res"], e2e["dest"]
    ref = K.RT_LABELS[K.RT_PRIMARY]
    for fam, F in res["families"].items():
        rt = F["detectors"][ref]
        assert rt["registered"] is False and rt["thr"] > 0 and rt["fa"]["matched"]["false_alarms"] == rt["n_fp"]
        assert sum(1 for D in F["detectors"].values() if D["registered"]) == 26
        W = F["warning"]
        assert W["reference"] == ref and list(W["detectors"]) == list(K.X.DET_ORDER)
        g = W["detectors"]["gradient norm"]
        assert g["hits"]["1"]["hits"] == F["detectors"]["gradient norm"]["n_tp_strict"]
        assert g["hits"]["1"]["hits_ref"] == rt["n_tp_strict"]
        assert W["counts"]["hits"]["printed"] == 26 * len(K.HORIZONS)
        r = F["resolution"]
        assert r["deciding"] is (fam == "e1b") and r["n_detectors"] == 26
        assert set(r["per_detector"]) == set(K.X.DET_ORDER)
        # fixture events sit at step 100 or later: every lead is covered, so no resolution pair can form
        assert r["bases_with_resolution_pairs"] == [] and r["outcome"] in ("NOT DECIDED", "NO SEPARATION")
        mu = F["multiplicity"]["runmax"]
        assert mu["printed"] <= 26 * len(K.HORIZONS)
    assert "gradient norm" in res["families"]["e1b"]["resolution"]["detectors_with_adjacent_separation"]
    assert res["families"]["e1b"]["resolution"]["outcome"] == "NOT DECIDED"
    txt = (dest / "c20.txt").read_text(encoding="utf-8")
    assert txt.count("WV warning value over the plain reward-trend monitor") == 2
    assert "RES the M3/M4 resolution rule (PRESPEC section 11), E1b, the deciding family: outcome NOT DECIDED" in txt
    assert "e1, descriptive (decides nothing)" in txt and txt.count("the sentence this outcome allows") == 1
    assert R.JUDGE_GAP in txt and res["overhead"]["judge_gap"] == R.JUDGE_GAP
    assert K.DELEGATED_1218 in txt and "\u2014" not in txt
    h = res["header"]
    assert h["cache_source_kind"] == "fixture" and h["prespec_path"] is None
    assert set(h["code_sha256_lf"]) == set(R.CODE_FILES) and K.DELEGATED_1218 in h["delegated"]


# ---------------------------------------------------------------- real path, freeze gates (FIXROUND rules 2, 4, 8)
FILL_HEAD = re.compile(r"^## (\d+\. )?Fill at freeze", re.M)
DRAFT = LANE / "PRESPEC_DRAFT.md"      # deleted at the freeze (renamed to PRESPEC.md); the tests then read the frozen file


def frozen_copy(dst):
    """The freeze as PRESPEC_DRAFT.md's "Fill at freeze" section lists it, on a temporary copy: delete the lines it
    names, fill each code hash row with that file's LF SHA-256 now, and write PRESPEC.sha256 (hash line, UTC line).
    After the freeze (no draft left) it copies the frozen PRESPEC.md as it stands."""
    md, sha = Path(dst) / "PRESPEC.md", Path(dst) / "PRESPEC.sha256"
    if not DRAFT.is_file():
        md.write_text(R.PRESPEC_MD.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
        return md, sha
    text = DRAFT.read_text(encoding="utf-8")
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
            rel = re.search(r"`(experiments/c20_metric_panel/[A-Za-z0-9_]+\.py)`", ln).group(1)
            ln = ln.replace(R.DRAFT_MARKERS[1], L.file_sha256_lf(REPO / rel))
        out.append(ln)
    md.write_text("\n".join(out), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    return md, sha


def test_draft_fill_at_freeze_names_every_marker():
    """Every draft marker sits on a line the "Fill at freeze" section names, and nowhere else; the code table lists
    every .py in the lane outside tests/; "Fill at freeze" is the last section. After the freeze the draft is gone
    and the frozen PRESPEC.md must carry no marker. Before and after: no cite points into the git-ignored paper/
    folder, in the pre-spec outside section 0's word-for-word quotes or in the code files."""
    assert sorted(R.CODE_TABLE) == sorted("experiments/c20_metric_panel/" + p.name for p in LANE.glob("*.py"))
    body = re.sub(r"(?ms)^## 0\. .*?(?=^## 1\. )", "", _prespec_text())
    assert "## 1. " in body and "## 0. " not in body and "paper/" not in body
    assert not [f for f in R.CODE_FILES if "paper/" in (LANE / f).read_text(encoding="utf-8")]
    if not DRAFT.is_file():
        frozen = R.PRESPEC_MD.read_text(encoding="utf-8")
        assert not any(m in frozen for m in R.DRAFT_MARKERS) and sorted(R.code_table(frozen)) == sorted(R.CODE_TABLE)
        return
    text = DRAFT.read_text(encoding="utf-8")
    lines = text.split("\n")
    fill = text[FILL_HEAD.search(text).start():]
    named = {int(n) for n in re.findall(r"Delete line (\d+)", fill)} | {
        int(n) for n in re.findall(r"table row on line (\d+)", fill)}
    have = {k for k, ln in enumerate(lines, 1) if any(m in ln for m in R.DRAFT_MARKERS)}
    assert have == named
    assert re.match(r"(\d+\. )?Fill at freeze", text.split("\n## ")[-1])


def test_frozen_prespec_passes_g0_g0c_and_g0f(tmp_path, monkeypatch):
    if not R.PRESPEC_MD.is_file():
        md, sha = frozen_copy(tmp_path)
        monkeypatch.setattr(R, "PRESPEC_MD", md)
        monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    ok, det, _h = R.g0_hash()
    assert ok, det
    ok, det = R.g0c_code()
    assert ok, det
    assert R.constants_check(R.PRESPEC_MD.read_text(encoding="utf-8")) == (True, "equal")


def _real_cache(base, tmp_path, how="pop"):
    cdir = copy_cache(base, tmp_path / "cache")
    idx = L.index(cdir)
    if how == "pop":
        idx.pop("source_kind", None)
    else:
        idx["source_kind"], idx["source_root"] = how, how
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)
    assert L.source_kind(cdir) == "real"
    return cdir, idx


def _real_stop(cdir, expect, out):
    with pytest.raises(SystemExit) as e:
        R.build(cdir, out)
    assert e.value.code == 2
    g = (out / R.GATES_REC).read_text(encoding="utf-8")
    assert "STOP at the first failed gate: " + expect in g
    assert not (out / "c20.json").exists() and not (out / "c20.txt").exists()
    return g


@pytest.mark.parametrize("how", ["pop", "other", "repository"])
def test_a_cache_not_marked_fixture_takes_the_real_path(base, tmp_path, monkeypatch, how):
    """FIXROUND rule 2: only source_kind "fixture" is synthetic. A missing key or any other value takes the real
    path, whose first gate needs the frozen pre-spec (here a path with none) and stops there."""
    cdir, _idx = _real_cache(base, tmp_path, how)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    monkeypatch.setattr(R, "PRESPEC_MD", tmp_path / "none" / "PRESPEC.md")
    monkeypatch.setattr(R, "PRESPEC_SHA", tmp_path / "none" / "PRESPEC.sha256")
    g = _real_stop(cdir, "G0 ", out)
    assert "no frozen pre-spec" in g and "G0b" not in g


def _frozen(tmp_path, monkeypatch, committed="same"):
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    path = {R.PRESPEC_REL: md, R.PRESPEC_SHA_REL: sha}

    def fake(root, rel):
        if committed is None:
            return None
        h = L.file_sha256_lf(path[rel]) if committed == "same" else "0" * 64
        return {"commit": "c" * 40, "committed": "2026-12-18T12:00:00Z", "sha256_lf": h}
    monkeypatch.setattr(R, "prespec_committed", fake)
    return md, sha


@pytest.mark.parametrize("committed,expect", [(None, "G0b"), ("edited", "G0b"), ("same", "G0d")])
def test_g0b_needs_the_committed_prespec(base, tmp_path, monkeypatch, committed, expect):
    cdir, _idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    _frozen(tmp_path, monkeypatch, committed)
    monkeypatch.setattr(R.X, "cache_prespec", lambda: R.X.stop("no frozen cache pre-spec in this test"))
    g = _real_stop(cdir, expect, out)
    assert "G0 PRESPEC.md at its fixed path" in g and "G0b" in g
    if expect == "G0d":
        assert re.search(r"G0b .* ok ", g) and re.search(r"G0c .* ok ", g)


def test_g0_and_g0c_stop_on_a_moved_hash(base, tmp_path, monkeypatch):
    cdir, _idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    md, sha = _frozen(tmp_path, monkeypatch)
    sha.write_text("0" * 64 + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    _real_stop(cdir, "G0 ", out)
    text = md.read_text(encoding="utf-8")
    h = L.file_sha256_lf(LANE / "c20_hook.py")
    md.write_text(text.replace(h, "f" * 64), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    g = _real_stop(cdir, "G0c", out)
    assert "c20_hook.py" in g


def cache_record(cdir, last="ALL PASS", drop=None):
    """A gate record in gates.py's line forms (load.RECORD_INDEX, RECORD_MANIFEST and RECORD_NPZ) for the cache as it
    stands, ending with `last`; `drop` leaves out the lines holding that text."""
    idx = L.index(cdir)
    lines = ["C13 gates", L.RECORD_INDEX % L.file_sha256_lf(cdir / L.INDEX),
             L.RECORD_MANIFEST % L.file_sha256_lf(cdir / L.MANIFEST)]
    lines += [L.RECORD_NPZ % (f, L.sha256_bytes((cdir / (f + ".npz")).read_bytes())) for f in sorted(idx["families"])]
    return "\n".join([ln for ln in lines if drop is None or drop not in ln] + [last]) + "\n"


def _all_freeze_gates_pass(base, tmp_path, monkeypatch):
    cdir, idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    monkeypatch.setattr(R, "CACHE_OUT", cdir)
    md, sha = _frozen(tmp_path, monkeypatch)
    pre = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}
    idx["prespec"] = pre
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)
    monkeypatch.setattr(R.X, "cache_prespec", lambda: (pre, "b" * 40))
    (cdir / R.CACHE_REC).write_text(cache_record(cdir), encoding="utf-8", newline="\n")
    monkeypatch.setattr(R.X.C, "wait_for_memory", lambda a, b: {"stub": True})
    for fam in ("e1b", "e1", "fr1"):
        monkeypatch.setitem(R.G.GATES, fam, lambda c, r, fam=fam: (True, ["stub gate %s" % fam]))
    return cdir, out, md, sha


def test_real_path_runs_g0_to_g3_in_order_then_c20s_gates(base, tmp_path, monkeypatch):
    """Every freeze gate passing (stubs for the cache pre-spec, the memory wait and the C13 gates) leads on to C20's
    own gates; on a fixture's counts the first registered count, G4 (46/48), stops it. A wrong cache record stops
    at G0e and a wrong constants line at G0f."""
    cdir, out, md, sha = _all_freeze_gates_pass(base, tmp_path, monkeypatch)
    g = _real_stop(cdir, "G4", out)
    order = [re.search(r"^\s+(G\d+[a-f]?) ", ln).group(1) for ln in g.splitlines() if re.match(r"^\s+G\d", ln)]
    assert order == ["G0", "G0b", "G0c", "G0d", "G0e", "G0f", "G1", "G2", "G3", "G4"]
    assert "stub gate e1b" in g and "stub gate e1" in g
    md.write_text(md.read_text(encoding="utf-8").replace('"REFRACTORY": 25', '"REFRACTORY": 24'), encoding="utf-8",
                  newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    assert "differ: REFRACTORY" in _real_stop(cdir, "G0f", out)
    (cdir / R.CACHE_REC).write_text("C13 gates\nrecord: index.json LF SHA-256 %s\nALL PASS\n" % ("0" * 64),
                                    encoding="utf-8", newline="\n")
    _real_stop(cdir, "G0e", out)


def test_real_path_refuses_other_families_destinations_and_overrides(base, tmp_path, monkeypatch):
    cdir, _idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    for kw, msg in (({"families": ("e1b",)}, "both"), ({"families": ("e1b", "e1", "fr1")}, "nothing else")):
        with pytest.raises(SystemExit) as e:
            R.build(cdir, out, **kw)
        assert msg in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, tmp_path / "elsewhere")
    assert "outputs go to" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, out, root=tmp_path)
    assert "no --root" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, out, boot_b=10)
    assert "frozen value" in str(e.value.code)
    assert not out.exists() and not (tmp_path / "elsewhere").exists()


def test_stops_on_an_fr1b_family(base, tmp_path):
    """FIXROUND rule 8: FR-1b is outside this freeze. C20 stops when asked for it or when the cache holds it."""
    with pytest.raises(SystemExit) as e:
        R.build(base, tmp_path / "res", families=("e1b", "fr1b"))
    assert "FIXROUND rule 8" in str(e.value.code)
    cdir = copy_cache(base, tmp_path / "cache")
    shutil.copy(cdir / "e1b.npz", cdir / "fr1b.npz")
    idx = L.index(cdir)
    idx["families"]["fr1b"] = dict(idx["families"]["e1b"])
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, tmp_path / "res2")
    assert "FIXROUND rule 8" in str(e.value.code) and not (tmp_path / "res2").exists()


# ---------------------------------------------------------------- round 2b part 4 (2026-12-19)
HEX16 = re.compile(r"[0-9a-fA-F]{16}")


def _old_g0e(cache_dir):
    """G0e as it stood before round 2b part 4, kept here only to show what it missed: gates.txt ends ALL PASS and
    names this index.json's LF SHA-256."""
    lines = [ln for ln in (Path(cache_dir) / R.CACHE_REC).read_text(encoding="utf-8").splitlines() if ln.strip()]
    want = L.RECORD_INDEX % L.file_sha256_lf(Path(cache_dir) / L.INDEX)
    return bool(lines) and lines[-1].strip() == "ALL PASS" and want in lines


def _rebless(cdir, fam="e1b"):
    """Round 1's probe P3: change one finite value of the family's npz after the gates, then re-bless the npz by
    rewriting its MANIFEST.sha256 line. index.json and gates.txt stay as they were. Returns (key, cell, new value)."""
    d = L.load(fam, cdir)
    key = sorted(k for k in d if k.startswith("c:"))[0]
    i, j = (int(v) for v in np.argwhere(np.isfinite(d[key]))[0])
    d[key][i, j] += 1.0
    old = L.sha256_bytes((cdir / (fam + ".npz")).read_bytes())
    L.write_npz(cdir / (fam + ".npz"), d)
    new = L.sha256_bytes((cdir / (fam + ".npz")).read_bytes())
    man = (cdir / L.MANIFEST).read_text(encoding="utf-8")
    assert old != new and man.count(old) == 1
    (cdir / L.MANIFEST).write_text(man.replace(old, new), encoding="utf-8", newline="\n")
    return key, (i, j), d[key][i, j]


def test_g0e_refuses_an_npz_reblessed_after_the_gates(base, tmp_path, monkeypatch, capsys):
    """Round 1's probe P3 and the cache pre-spec's section 3 (decisions_log row 106): an npz changed after the gates
    and re-blessed by rewriting its MANIFEST.sha256 line passes load.load's MANIFEST check and the old G0e (the record
    ends ALL PASS and names this index.json). load.check_record refuses it, and G0e now calls check_record before the
    first load.load, so the real path stops at G0e and loads nothing. The control, with the record tied to the files,
    passes G0e and reaches load.load only after G0e and the C13 gates. Rewriting the record's MANIFEST line as well
    still leaves its npz line, which check_record also refuses. No G0e detail prints a hash."""
    cdir, out, _md, _sha = _all_freeze_gates_pass(base, tmp_path, monkeypatch)
    ok, det = R.g0e_cache_record(cdir)
    assert ok and "2 npz lines equal the files now" in det, det
    real_load, seen = L.load, []

    def watch(family, out_dir=None, check=True):
        seen.append(family)
        raise RuntimeError("load.load reached")
    monkeypatch.setattr(L, "load", watch)
    with pytest.raises(RuntimeError, match="load.load reached"):
        R.build(cdir, out)
    said = capsys.readouterr().out
    assert seen and re.search(r"G0e .* ok ", said) and said.index("G0e ") < said.index("G3 "), said[-2000:]
    monkeypatch.setattr(L, "load", real_load)
    key, at, val = _rebless(cdir)
    assert L.load("e1b", cdir)[key][at] == val                  # load.load's MANIFEST check alone accepts it
    assert _old_g0e(cdir)                                        # and so did the old G0e
    ok, det = R.g0e_cache_record(cdir)
    assert not ok and "isn't tied to the cache files: CacheError" in det and L.MANIFEST in det, det
    assert not HEX16.search(det), det
    seen.clear()
    monkeypatch.setattr(L, "load", watch)
    g = _real_stop(cdir, "G0e", out)
    assert not seen and re.search(r"G0d .* ok ", g) and "isn't tied to the cache files" in g    # nothing loaded
    rec = cdir / R.CACHE_REC
    txt = rec.read_text(encoding="utf-8")
    old_m = re.search(r"^record: MANIFEST\.sha256 LF SHA-256 ([0-9a-f]{64})$", txt, re.M).group(1)
    rec.write_text(txt.replace(old_m, L.file_sha256_lf(cdir / L.MANIFEST)), encoding="utf-8", newline="\n")
    ok, det = R.g0e_cache_record(cdir)
    assert not ok and "differs from the npz now for ['e1b']" in det and not HEX16.search(det), det


REL_RUN = "experiments/c20_metric_panel/c20_run.py"


def _frozen_rows(tmp_path, monkeypatch):
    """A frozen copy (frozen_copy, with G0b's commit answered as for _frozen) that passes G0c, its lines, and the
    0-based index of c20_run.py's parsed hash row."""
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    md, sha = _frozen(tmp_path, monkeypatch)
    ok, det = R.g0c_code()
    assert ok, det
    lines = md.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if R._TABLE_ROW.match(ln.strip()) and "c20_run.py" in ln)
    return md, sha, lines, k


def _rewrite(md, sha, lines):
    """Write the edited frozen copy and rehash it, so G0 still passes."""
    md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    assert R.g0_hash()[0]


@pytest.mark.parametrize("form", ["wrong then right", "right then wrong", "right twice"])
def test_g0c_refuses_a_code_file_listed_twice(base, tmp_path, monkeypatch, form):
    """The shared hash-row rule, duplicates: a second parsed row for a file is refused in every order, the right row
    twice included, and the STOP names both lines. Neither the G0c line nor the STOP line of the gate record prints a
    hash or a 16-hex piece of one."""
    md, sha, lines, k = _frozen_rows(tmp_path / "pre", monkeypatch)
    right = lines[k]
    wrong = re.sub(r"[0-9a-f]{64}", "0" * 64, right)
    rows = {"wrong then right": [wrong, right], "right then wrong": [right, wrong],
            "right twice": [right, right]}[form]
    _rewrite(md, sha, lines[:k] + rows + lines[k + 1:])
    ok, det = R.g0c_code()
    assert not ok and "listed more than once c20_run.py (lines %d, %d);" % (k + 1, k + 2) in det, det
    assert "doesn't read as its one row) none;" in det and not HEX16.search(det), det
    cdir, _idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    g = _real_stop(cdir, "G0c", out)
    stop = [ln for ln in g.splitlines() if ln.lstrip().startswith("G0c ") or ln.startswith("STOP")]
    assert len(stop) == 2 and "(lines %d, %d)" % (k + 1, k + 2) in stop[0], stop
    assert not any(HEX16.search(ln) for ln in stop), stop


def _spelled(rel, z):
    """A second hash row for `rel` in each spelling the shared hash-row rule names (C14's integration checks 2 and 3,
    and fix round 4's second pass), each with the hash `z`, plus the forms this port adds. Returns {form: (text,
    where)}. "own" puts the text in a paragraph of its own after the table, a blank line on each side. There only the
    name match can tie it to the file, since inside the table's block the block rule ties any hash line to the row
    above it, whatever the name match says (the fix round's G2). "block" puts it right under the file's parsed row,
    inside that block, which is how a nameless hash row gets tied to the file. "row" adds it to the parsed row as a
    third cell."""
    base = rel.rsplit("/", 1)[1]
    own = {"pipe-less": "`%s` | %s |" % (rel, z),
           "html": "<tr><td>%s</td><td>%s</td></tr>" % (rel, z),
           "blockquote": "> | `%s` | %s |" % (rel, z),
           "escaped underscores": "| %s | %s |" % (rel.replace("_", "\\_"), z),
           "backslash path": "| `%s` | %s |" % (rel.replace("/", "\\"), z),
           "bold": "| **%s** | %s |" % (rel, z),
           "dot-slash": "| `./%s` | %s |" % (rel, z),
           "list item": "- %s: %s" % (rel, z),
           "inline code": "The hash of `%s` is `%s`." % (base, z),
           "upper-case folder": "| `%s` | %s |" % (rel.replace("c20_metric", "C20_METRIC"), z),
           "upper-case name": "| `%s` | %s |" % (rel.replace(base, base.upper()), z),
           "hash in a third cell": "| `%s` | see below | %s |" % (rel, z),
           "bare name": "| `%s` | %s |" % (base, z),
           "no backticks": "| %s | %s |" % (rel, z),
           "underscore bold path": "| __%s__ | %s |" % (rel, z),
           "underscore bold name": "__%s__ %s" % (base, z),
           "underscore italic name": "_%s_ %s" % (base, z),
           "html character reference": "<tr><td>%s</td><td>%s</td></tr>" % (rel.replace("_run", "&#95;run"), z),
           "name split by bold": "| %s | %s |" % (rel.replace("_run", "_**run**"), z),
           "name split by a tag": "<td>%s</td><td>%s</td>" % (rel.replace("_run", "_<b>run</b>"), z),
           "hash split by a tag": "| `%s` | %s<b></b>%s |" % (rel, z[:20], z[20:]),
           "hash in groups": "| `%s` | %s |" % (rel, " ".join(z[i:i + 8] for i in range(0, 64, 8))),
           "full-width letters": "| `%s` | %s |" % (rel.replace("/c20_run", "/\uff43\uff12\uff10_run"), z),
           "zero-width space in the name": "| `%s` | %s |" % (rel.replace("_run", "_\u200brun"), z),
           "hash in groups on a prose line": "The old %s hash: %s." % (
               base, " ".join(z[i:i + 8] for i in range(0, 64, 8))),
           "hyphenated hash on a prose line": "Pinned %s: %s." % (
               base, "-".join(z[i:i + 4] for i in range(0, 64, 4))),
           "dot-slash with no hash": "| `./%s` | see section 20 |" % rel,
           "hash in a paragraph of its own": "The old value was %s." % z}
    out = {f: (t, "own") for f, t in own.items()}
    out.update({"nameless hash in the table": ("| | %s |" % z, "block"),
                "dot-slash in the table": ("| `./%s` | %s |" % (rel, z), "block"),
                "second hash in the parsed row": (" %s |" % z, "row")})
    return out


def _odd_case(tmp_path, monkeypatch, form):
    """G0c's (ok, detail) on a frozen copy that keeps c20_run.py's right row and adds an odd line for it in the
    spelling `form`, placed as _spelled says. Also returns the strings the detail must hold when G0c refuses it as it
    should: the base name and the line (the line alone when nothing ties the hash to a code file), and nothing
    else found."""
    md, sha, lines, k = _frozen_rows(tmp_path, monkeypatch)
    text, where = _spelled(REL_RUN, "0" * 64)[form]
    if where == "row":
        lines, at = lines[:k] + [lines[k] + text] + lines[k + 1:], k + 1
    elif where == "block":
        lines, at = lines[:k + 1] + [text] + lines[k + 1:], k + 2
    else:
        lines, at = lines[:k + 1] + ["", text, ""] + lines[k + 1:], k + 3
    _rewrite(md, sha, lines)
    ok, det = R.g0c_code()
    if form == "no backticks":          # the table parser reads this spelling, so it's the same file listed twice
        return ok, det, ["listed more than once c20_run.py (lines %d, %d);" % (k + 1, at),
                         "doesn't read as its one row) none;"]
    odd = ("line %d" % at) if form == "hash in a paragraph of its own" else ("c20_run.py (line %d)" % at)
    return ok, det, ["doesn't read as its one row) %s;" % odd, "listed more than once none;",
                     "changed since the freeze none"]


def _check_odd_refused(tmp_path, monkeypatch, form):
    """G0c must refuse the odd line in the spelling `form`, naming it as _odd_case says, with no hash printed. Raises
    AssertionError when it accepts or names it some other way."""
    ok, det, want = _odd_case(tmp_path, monkeypatch, form)
    assert not ok and all(w in det for w in want), (want, det)
    assert not HEX16.search(det), det                            # no hash printed, the right one included


@pytest.mark.parametrize("form", list(_spelled(REL_RUN, "0" * 64)))
def test_g0c_refuses_an_odd_spelled_row(tmp_path, monkeypatch, form):
    """The shared hash-row rule (fix round 4), ported from the cache's extract.py and C14: a line a reader could take
    as c20_run.py's hash row, but that the table parser doesn't read as its one row, is refused, not skipped."""
    _check_odd_refused(tmp_path, monkeypatch, form)


def _start_from(monkeypatch, src):
    """Point c20_run's fixed paths back at `src`. After the freeze frozen_copy copies R.PRESPEC_MD, which the last
    case pointed at its own edited copy, so each case starts from the file as it was."""
    monkeypatch.setattr(R, "PRESPEC_MD", src[0])
    monkeypatch.setattr(R, "PRESPEC_SHA", src[1])


def test_a_mutant_that_skips_odd_rows_dies(tmp_path, monkeypatch):
    """The in-memory mutant: code_table_rows with its odd-line list emptied, which is how G0c read the table before
    this port (parsed rows only, a repeat refused, every other line skipped). It accepts every spelling the table
    parser doesn't read, so the odd-row test's check fails on each and kills it. The real code passes the same check
    on the same spellings."""
    real = R.code_table_rows

    def mutant(text):
        table, twice, _odd = real(text)
        return table, twice, []
    src = (R.PRESPEC_MD, R.PRESPEC_SHA)
    for n, form in enumerate(f for f in _spelled(REL_RUN, "0" * 64) if f != "no backticks"):
        _start_from(monkeypatch, src)
        monkeypatch.setattr(R, "code_table_rows", mutant)
        ok, det, _want = _odd_case(tmp_path / ("m%d" % n), monkeypatch, form)
        assert ok and "draft markers none" in det, (form, det[:300])          # the mutant accepts it
        monkeypatch.setattr(R, "code_table_rows", real)
        _start_from(monkeypatch, src)
        _check_odd_refused(tmp_path / ("r%d" % n), monkeypatch, form)


_RF_DECODE = '_ESCAPE.sub("", "".join(c for c in s if unicodedata.category(c) != "Cf"))'
_RF_INLINE = ', _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))'
# Fix round G2's in-memory mutants, each dropping one part of G0c's reading (G2's four, then the other parts):
# name: (c20_run attribute, its replacement, the forms whose odd-row check must fail under it). A replacement is a
# list of (old, new) source edits, each found exactly once, or a function returning a new attribute value.
_MUTANTS = {
    "G2 (a): no decoding in reader_forms": (
        "reader_forms", [('unicodedata.normalize("NFKC", html.unescape(line))', "line"), (_RF_DECODE, "s")],
        ["html character reference", "escaped underscores", "full-width letters", "zero-width space in the name"]),
    "G2 (b): no emphasis underscores around a name": (
        "_CODE_NAME", lambda: re.compile(R._CODE_NAME.pattern.replace("_*(", "(", 1).replace(")_*", ")", 1), re.I),
        ["underscore bold path", "underscore bold name", "underscore italic name"]),
    "G2 (c): no squashed reading": (
        "_FILLER", lambda: re.compile(r"(?!)"),
        ["hash in groups on a prose line", "hyphenated hash on a prose line"]),
    "G2 (d): no second-hash check on a parsed row": (
        "code_table_rows", [("if hash_values(ln) > 1:", "if False:")], ["second hash in the parsed row"]),
    "no html.unescape": ("reader_forms", [("html.unescape(line)", "line")], ["html character reference"]),
    "no NFKC": ("reader_forms", [('unicodedata.normalize("NFKC", html.unescape(line))', "html.unescape(line)")],
                ["full-width letters"]),
    "no format-character drop": ("reader_forms", [('"".join(c for c in s if unicodedata.category(c) != "Cf")', "s")],
                                 ["zero-width space in the name"]),
    "no escape undo": ("reader_forms", [(_RF_DECODE, _RF_DECODE[len('_ESCAPE.sub("", '):-1])],
                       ["escaped underscores"]),
    "no inline-markup form": ("reader_forms", [(_RF_INLINE, "")], ["name split by bold", "name split by a tag"]),
    "no block rule": ("hash_rows", [("if hh and not nh:", "if False:")], ["nameless hash in the table"]),
    "no table-row clause": ("code_table_rows", [("if names and any(", "if False and any(")],
                            ["dot-slash with no hash"])}


def _mutate(monkeypatch, attr, change):
    """Put the mutant `change` in place of c20_run's `attr`, through monkeypatch so it's undone after the test. A
    source edit compiles the changed function against a copy of the module's globals, so the module's real function
    is left as it is."""
    if callable(change):
        new = change()
        assert new.pattern != getattr(R, attr).pattern, attr
        monkeypatch.setattr(R, attr, new)
        return
    src = textwrap.dedent(inspect.getsource(getattr(R, attr)))
    for old, new in change:
        assert src.count(old) == 1, (attr, old)
        src = src.replace(old, new)
    ns = dict(vars(R))
    exec(compile(src, "<mutant of %s>" % attr, "exec"), ns)    # noqa: S102  the lane's own function, edited here
    monkeypatch.setattr(R, attr, ns[attr])


@pytest.mark.parametrize("name", list(_MUTANTS))
def test_each_part_of_the_hash_row_reading_has_a_form_that_kills_its_mutant(tmp_path, monkeypatch, name):
    """Fix round G2: every part of G0c's reading has a spelling that only it catches. Each in-memory mutant drops one
    part, or all of reader_forms' decoding for G2 (a). It still passes the clean frozen copy (_frozen_rows checks
    that), and the odd-row check fails under it on each form listed. test_g0c_refuses_an_odd_spelled_row shows the
    real code passes the same check on the same forms."""
    attr, change, forms = _MUTANTS[name]
    assert set(forms) <= set(_spelled(REL_RUN, "0" * 64)), forms
    src = (R.PRESPEC_MD, R.PRESPEC_SHA)
    _mutate(monkeypatch, attr, change)
    for n, form in enumerate(forms):
        _start_from(monkeypatch, src)
        ok, det, want = _odd_case(tmp_path / ("m%d" % n), monkeypatch, form)
        assert ok or not all(w in det for w in want), (name, form, det)       # the odd-row check would fail
