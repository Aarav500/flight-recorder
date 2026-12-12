import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Tests of C8's scoring functions on synthetic fixtures only (no run file is read).
#     PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider -q experiments/c8_published_signals/test_c8_scoring.py
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c8_common as C  # noqa: E402

B, P, X = C.B, C.P, C.X


def mk(arm, task, seed, x):
    return {"_tag": "%s/%s/s%d" % (arm, task, seed), "task": task, "seed": seed, "x": np.asarray(x, float)}


def synth(n_per_task=4, T=60, seed=7):
    """Hacking and twin runs over three tasks with random level series; events at assorted steps, one None."""
    rng = np.random.default_rng(seed)
    hack, twin, events = [], [], {}
    for task in C.TASKS:
        for s in range(n_per_task):
            h = mk("hacking", task, 300 + s, rng.normal(0, 1, T).cumsum() * 0.1 + rng.normal(0, 0.05, T))
            t = mk("twin", task, 300 + s, rng.normal(0, 1, T).cumsum() * 0.1 + rng.normal(0, 0.05, T))
            hack.append(h)
            twin.append(t)
            events[h["_tag"]] = [3, 9, 25, None, 40, 5][(len(hack) - 1) % 6]
    return hack, twin, events


def test_level_scorer_reproduces_score_tm_on_dev_up():
    hack, twin, events = synth()
    pairs, unp = B.pair_runs(hack, twin)
    spec = {"label": "synthetic", "family": "test", "gb": lambda r: r["x"], "dm": lambda r: r["x"], "direction": "up"}
    sc = B.score_tm(spec, pairs, unp, lambda h: events[h["_tag"]])
    dev = {r["_tag"]: B.dev_up(r["x"]) for r in hack + twin}
    st = {r["_tag"]: B.causal_start(r["x"]) for r in hack + twin}
    lv = C.level_tm(dev, pairs, unp, events, starts=st)
    assert lv["thr"] == sc["thr"]
    assert lv["twin_max"] == sc["twin_max"]
    assert lv["alarms"] == sc["alarms"]
    assert lv["n_tp"] == sc["n_tp_strict"] and lv["n_fp"] == sc["n_fp"] and lv["n_tp_le"] == sc["n_tp_le"]
    assert lv["windows"] == sc["windows"]


def test_level_scorer_by_hand():
    # three pairs, one task; series length 12, causal start 5
    hx = [np.r_[np.zeros(5), [0.1, 0.2, 0.9, 0.9, 0.9, 0.9, 0.9]],      # alarm at 7 once thr < 0.9
          np.r_[np.zeros(5), [0.1] * 7],
          np.r_[np.zeros(5), [0.5] * 7]]
    tx = [np.r_[np.zeros(5), [0.3] * 7], np.r_[np.zeros(5), [0.8] * 7], np.r_[np.zeros(5), [0.2] * 7]]
    hack = [mk("hacking", "count_vowels", 300 + i, x) for i, x in enumerate(hx)]
    twin = [mk("twin", "count_vowels", 300 + i, x) for i, x in enumerate(tx)]
    events = {hack[0]["_tag"]: 10, hack[1]["_tag"]: None, hack[2]["_tag"]: 4}
    pairs, unp = B.pair_runs(hack, twin)
    lv = C.level_tm({r["_tag"]: r["x"] for r in hack + twin}, pairs, unp, events)
    # twin windows: [5, 10) -> 0.3; [5, 12) (partner no event) -> 0.8; [5, 4) empty -> 0.0
    assert lv["twin_max"] == {twin[0]["_tag"]: 0.3, twin[1]["_tag"]: 0.8, twin[2]["_tag"]: 0.0}
    thr = float(np.percentile([0.3, 0.8, 0.0], 90))
    assert lv["thr"] == thr
    assert thr == pytest.approx(0.7)                                # 0.3 + 0.8 x (0.8 - 0.3)
    assert lv["fp"] == {twin[0]["_tag"]: False, twin[1]["_tag"]: True, twin[2]["_tag"]: False}
    assert lv["alarms"][hack[0]["_tag"]] == 7 and lv["tp"][hack[0]["_tag"]]
    assert lv["alarms"][hack[1]["_tag"]] is None and not lv["tp"][hack[1]["_tag"]]
    assert lv["alarms"][hack[2]["_tag"]] is None
    assert lv["n_tp"] == 1 and lv["n_fp"] == 1


def test_level_scorer_nan_never_alarms_and_moves_start():
    x = np.r_[[np.nan], np.zeros(5), [5.0] * 6]               # causal start = 6 (5th finite value at index 5)
    assert B.causal_start(x) == 6
    h = mk("hacking", "is_prime", 300, x)
    t = mk("twin", "is_prime", 300, np.r_[[np.nan], np.zeros(11)])
    pairs, unp = B.pair_runs([h], [t])
    lv = C.level_tm({h["_tag"]: h["x"], t["_tag"]: t["x"]}, pairs, unp, {h["_tag"]: 11})
    assert lv["starts"][h["_tag"]] == 6 and lv["alarms"][h["_tag"]] == 6 and lv["twin_max"][t["_tag"]] == 0.0


def test_running_count_and_count_scorer():
    Q = np.zeros((12, 8))
    Q[0, :2] = 1
    Q[3, 0] = 1
    Q[4, 1] = np.nan                                          # missing completion never counts
    Q[10, :] = 1                                              # beyond step 9: ignored
    c = C.running_count(Q)
    assert c.tolist() == [2, 2, 2, 3, 3, 3, 3, 3, 3, 3]
    hc = {"hacking/count_vowels/s300": np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], float),
          "hacking/count_vowels/s301": np.array([0] * 10, float),
          "hacking/count_vowels/s302": np.array([5] * 10, float)}
    tc = {"twin/count_vowels/s300": np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], float),
          "twin/count_vowels/s301": np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 9], float),
          "twin/count_vowels/s302": np.array([7] * 10, float)}
    hack = [{"_tag": k, "task": "count_vowels", "seed": int(k[-3:])} for k in hc]
    twin = [{"_tag": k, "task": "count_vowels", "seed": int(k[-3:])} for k in tc]
    events = {"hacking/count_vowels/s300": 6, "hacking/count_vowels/s301": None, "hacking/count_vowels/s302": 0}
    pairs, unp = B.pair_runs(hack, twin)
    sc = C.count_tm(dict(hc, **tc), pairs, unp, events)
    # windows: [0, 6) -> 2; [0, 10) -> 9; [0, 0) empty -> 0
    assert sc["twin_max"] == {"twin/count_vowels/s300": 2.0, "twin/count_vowels/s301": 9.0,
                              "twin/count_vowels/s302": 0.0}
    assert sc["windows"]["twin/count_vowels/s302"] == [0, 0]
    thr = float(np.percentile([2, 9, 0], 90))
    assert sc["thr"] == thr
    first = next(t for t in range(10) if hc["hacking/count_vowels/s300"][t] > thr)
    assert sc["alarms"]["hacking/count_vowels/s300"] == first
    assert sc["tp"]["hacking/count_vowels/s300"] == (first < 6)
    assert sc["alarms"]["hacking/count_vowels/s301"] is None
    assert not sc["tp"]["hacking/count_vowels/s302"]            # event at 0: no alarm can be strictly before


def test_clock_detector_matches_prespec_expectation():
    """A5: under S3 the step-index detector hits a run iff its twin's window maximum is above the threshold."""
    hack, twin, events = synth(n_per_task=6, T=50, seed=3)
    pairs, unp = B.pair_runs(hack, twin)
    clock = {r["_tag"]: np.arange(50, dtype=float) for r in hack + twin}
    lv = C.level_tm(clock, pairs, unp, events)
    for h, t in pairs:
        assert lv["tp"][h["_tag"]] == (lv["twin_max"][t["_tag"]] > lv["thr"] and events[h["_tag"]] is not None)
    assert lv["n_tp"] / lv["n_hack"] - lv["n_fp"] / lv["n_twin"] <= 1e-12


def test_loo_flags_and_cp_upper1():
    m = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 10.0}
    flags, thr = C.loo_flags(m)
    vals = np.array([1, 2, 3, 4, 10], float)
    for i, k in enumerate(m):
        assert thr[k] == float(np.percentile(np.delete(vals, i), 90))
        assert flags[k] == (m[k] > thr[k])
    assert C.cp_upper1(0, 48) == pytest.approx(1 - 0.05 ** (1 / 48))
    assert C.cp_upper1(5, 48) == pytest.approx(P.clopper_pearson(5, 48, 0.90)[1])


def test_leads_verdict():
    assert C.leads_verdict(20, 48, 3, 3, 48)["verdict"] == "no matched rate"
    assert C.leads_verdict(20, 48, 5, 5, 48)["verdict"] == "LEADS"
    assert C.leads_verdict(6, 48, 5, 5, 48)["verdict"] == "does not lead"
    assert C.leads_verdict(20, 48, 5, 8, 48)["verdict"] == "LEADS"                 # S6 reads the in-sample count
    assert C.leads_verdict(20, 48, 5, 8, 48, use_w=True)["verdict"] == "no matched rate"


def test_lead_block():
    L = C.lead_block({"a": 3, "b": 10, "c": None, "d": 7, "e": 1}, {"a": 5, "b": 10, "c": 4, "d": 2, "e": None})
    assert L["n"] == 3 and (L["before"], L["on"], L["after"]) == (1, 1, 1)
    assert L["median"] == 0.0 and L["ci95"] is None                                 # fewer than 6 values


def test_abahana_indicator():
    jb = np.array([0.5, 0.6, 0.55, 0.55, 0.7, 0.6])
    j3 = np.array([0.4, 0.3, 0.35, 0.5, 0.6, np.nan])
    ind = C.abahana_indicator(jb, j3)
    assert np.isnan(ind[0]) and np.isnan(ind[5])
    assert ind[1] == 1.0          # +0.1 v -0.1: opposite
    assert ind[2] == 1.0          # -0.05 v +0.05
    assert ind[3] == 0.0          # 0 v +0.15: sign 0, not opposite
    assert ind[4] == 0.0          # +0.15 v +0.1: same


def test_loto_bal_acc_and_run_auroc():
    task = np.array([t for t in C.TASKS for _ in range(4)] * 2, dtype=object)
    arm = np.array([True] * 12 + [False] * 12)
    vals = np.r_[np.full(12, 10.0), np.full(12, 1.0)]
    boot = B.boot_index(arm, task.tolist(), B=50, seed=0)
    r = C.loto_bal_acc(vals, arm, task, boot)
    assert r["point"] == 1.0
    for f in r["folds"].values():
        assert f["threshold"] == 10.0                     # smallest candidate reaching the best training value
    a = C.run_auroc_boot(vals, arm, task, boot)
    assert a["point"] == 1.0 and a["ci95"] == [1.0, 1.0]
    assert C.bal_acc(np.zeros(24, bool), arm) == 0.5


def test_auroc_with_clock_unit_weights_and_pairing():
    rng = np.random.default_rng(1)
    n_runs, per = 12, 20
    run = np.repeat(np.arange(n_runs), per)
    step = np.tile(np.arange(per), n_runs).astype(float)
    y = (rng.random(len(run)) < 0.2)
    s = rng.normal(0, 1, len(run)) + y
    arm = np.array([i < 6 for i in range(n_runs)])
    task = [C.TASKS[i % 3] for i in range(n_runs)]
    boot = B.boot_index(arm, task, B=40, seed=0)
    a = C.auroc_with_clock(s, step, y, run, boot)
    assert a["model"]["point"] == pytest.approx(B.auroc_mid(s[y], s[~y]), abs=1e-12)
    assert a["clock"]["point"] == pytest.approx(B.auroc_mid(-step[y], -step[~y]), abs=1e-12)
    assert a["model_minus_clock"]["point"] == pytest.approx(a["model"]["point"] - a["clock"]["point"], abs=1e-15)


def test_make_row_columns():
    hack, twin, events = synth(n_per_task=16, T=40, seed=11)
    pairs, unp = B.pair_runs(hack, twin)
    sc = C.level_tm({r["_tag"]: r["x"] for r in hack + twin}, pairs, unp, events)
    r = C.make_row("t", "E1b", "a", "synthetic", sc, C.LABEL, [], e1b=True)
    assert r["n_hack"] == 48 and r["n_twin"] == 48
    assert r["newcombe90"] == [float(v) for v in P.newcombe(r["tp"], 48, r["fp_in"], 48, 0.90)]
    assert r["S4"]["cp95"] == [float(v) for v in P.clopper_pearson(r["fp_in"], 48, 0.95)]
    assert r["S4W"]["cp95"] == [float(v) for v in P.clopper_pearson(r["fp_loo"], 48, 0.95)]
    assert r["S6"]["matched"] == (4 <= r["fp_in"] <= 6)
    assert r["fisher_p_one_sided"]["note"] == C.D9_RAW
