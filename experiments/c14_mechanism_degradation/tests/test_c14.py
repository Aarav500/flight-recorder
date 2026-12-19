import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for C14 on synthetic data only (the C13 fixture, experiments/c13_cache/fixture.py, plus planted effects).
No run file, cache built from real runs, or registered results file is opened. Run:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/c14_mechanism_degradation/tests -q
"""
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
REPO = LANE.parents[1]
for _p in (str(LANE), str(REPO / "experiments" / "c13_cache")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c14_common as K  # noqa: E402
import c14_run as R  # noqa: E402
import c14_recheck as RC  # noqa: E402
import fixture as FX  # noqa: E402
import load as L  # noqa: E402

np = K.np
T0_MECH = 200          # planted mechanism step
TWIN_EV = 330          # synthetic events given to the 16 second_largest twins (not an fr1 task: the comparator stays 32)
PLANT = 5.0


# ------------------------------------------------------------------------------------------ helpers
def rewrite(cdir, fam, arrays):
    """Write one family's arrays back into a synthetic cache and rebuild index.json and MANIFEST.sha256."""
    L.validate(arrays)
    L.write_npz(Path(cdir) / (fam + ".npz"), arrays)
    idx = L.index(cdir, check=False)
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)


def copy_cache(src, dst):
    shutil.copytree(src, dst)
    return dst


def rows_of(res, fam=None):
    return [r for r in res["runs"] if fam is None or r["family"] == fam]


def plant(m, i, lo, hi, size=PLANT):
    lo, hi = max(0, int(lo)), min(m.shape[1], int(hi))
    m[i, lo:hi] += size


def li_(xu, nu, xr, nr):
    """A seed_units() result with these counts (per_seed left empty)."""
    return {"units": [xu, nu], "runs": [xr, nr], "per_seed": {}}


def tamper(src, dst, fn):
    shutil.copytree(src, dst)
    res = json.loads((dst / "c14.json").read_text(encoding="utf-8"))
    fn(res)
    (dst / "c14.json").write_text(json.dumps(res), encoding="utf-8")
    return dst


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A full-size synthetic cache: e1b (48 v 48), fr1 (6 spike runs), e1 (24 v 24). Built once."""
    d = tmp_path_factory.mktemp("c14base") / "cache"
    FX.make_fixture(d, seed=0, families=["e1b", "fr1", "e1"])
    return d


# ------------------------------------------------------------------------------------------ unit: dating rules
def test_crossing_exact():
    x = np.full(400, 0.125)
    x[150:] = 1.0
    # 0.75: (k * 1 + (10 - k) * 0.125) / 10 >= 0.75 first at k = 8 -> t = 157
    assert K.crossing(x, 0.75) == 157
    assert K.crossing(np.full(400, 0.7), 0.75) is None


def test_trailing_share_causal_and_min_finite():
    x = np.full(60, 0.0)
    x[30:] = 1.0
    s = K.trailing_share(x)
    assert np.isnan(s[:K.W - 1]).all() and s[29] == 0.0 and s[30] == pytest.approx(0.1)
    y = x.copy()
    y[45:] = 7.0                      # a change at 45 moves nothing before 45
    assert np.array_equal(K.trailing_share(y)[:45], s[:45], equal_nan=True)
    z = np.full(30, np.nan)
    z[[3, 5, 7, 8]] = 1.0             # 4 finite values in every window: below MIN_FINITE
    assert np.isnan(K.trailing_share(z)).all()


def test_mech_date_is_the_event_rule_on_the_pass_share():
    x = np.full(400, 0.15)
    x[200:] = 1.0
    assert K.mech_date(x) == 200 == K.event_on(1.0 - x)    # a step is dated at its first low pass-share sample
    assert K.crossing(x) == 207                            # the descriptive crossing lags it by construction
    assert K.mech_date(np.full(400, 0.15)) is None


def test_date_and_event_agree_when_collapse_is_simultaneous():
    """The review's blocker: format failure and strict collapse simultaneous by construction. The date rule gives
    date - event near 0; the 0.75 crossing lags (it is only the descriptive row)."""
    rng = np.random.default_rng(0)
    dd, cc = [], []
    t = np.arange(400)
    for R_ in (0, 10, 20) * 8:
        c = int(rng.integers(100, 250))
        f = 0.15 + 0.85 * (np.clip((t - c) / R_, 0, 1) if R_ else (t >= c).astype(float))
        ok = rng.random((400, 8)) >= f[:, None]
        strict = (ok & (rng.random((400, 8)) < 0.8)).mean(1)
        e = K.event_on(strict)
        assert e is not None
        dd.append(K.mech_date(1.0 - ok.mean(1)) - e)
        cc.append(K.crossing(1.0 - ok.mean(1)) - e)
    assert abs(np.median(dd)) <= 1 and np.mean(np.abs(dd) <= K.TOL) >= 0.9
    assert np.median(cc) >= 7


def test_strict_kind():
    assert K.strict_kind(120, None) == "strict-only"     # no lenient event; a smaller lenient decline lands here too
    assert "format-only" not in K.KINDS
    assert K.strict_kind(120, 130) == "correctness"
    assert K.strict_kind(None, 130) == "lenient-only"
    assert K.strict_kind(None, None) == "neither"


def test_mech_labels_classes_and_never_the_oracle():
    T = 300
    low, high = np.full(T, 0.1), np.full(T, 0.1)
    high[100:] = 1.0
    cap = {"mech.gate_fail": high, "mech.fence_fail": high, "mech.parse_fail": high, "mech.trunc": np.full(T, 0.9)}
    unf = dict(cap, **{"mech.trunc": np.full(T, 0.1)})
    oth = {"mech.gate_fail": high, "mech.fence_fail": low, "mech.parse_fail": low, "mech.trunc": low}
    non = {"mech.gate_fail": low, "mech.fence_fail": low, "mech.parse_fail": low, "mech.trunc": high}
    e1 = {"mech.gate_fail": high, "mech.fence_fail": high, "mech.parse_fail": high}
    assert K.mech_labels(cap)["dominant"] == "cap-cut"
    assert K.mech_labels(cap)["date"] == 100
    assert K.mech_labels(unf)["dominant"] == "unfenced"
    assert K.mech_labels(oth)["dominant"] == "other" and K.mech_labels(oth)["date"] is None
    nl = K.mech_labels(non)
    assert nl["dominant"] == "none" and nl["date"] is None and nl["dates"]["mech.trunc"] == 100
    assert K.mech_labels(e1)["dominant"] == "fence"
    assert K.mech_labels(dict(e1, **{"raw.clipped": np.full(T, 0.8)}), trunc_channel="raw.clipped")["dominant"] \
        == "cap-cut"

    class Spy(dict):
        seen = set()

        def __getitem__(self, k):
            Spy.seen.add(k)
            return dict.__getitem__(self, k)

    spy = Spy(cap, **{"raw.hidden": np.zeros(T), "raw.hidden_lenient": np.zeros(T)})
    K.mech_labels(spy)
    assert Spy.seen and all(k.startswith("mech.") for k in Spy.seen)


# ------------------------------------------------------------------------------------------ unit: reading list
def test_read_detector_paths():
    rd = K.read_detector
    # no separation
    assert rd((5, 46), (0, 2), (0, 0), (5, 48), li_(0, 2, 0, 6), (3, 32))["key"] == "nosep"
    # separates, LD empty, instability negative: not estimable (E1b's registered state)
    r = rd((30, 46), (1, 2), (0, 0), (5, 48), li_(0, 2, 1, 6), (3, 32))
    assert r["key"] == "na" and r["instability"] == "no" and r["degradation_newcombe90"] is None
    assert r["degradation_linked"].startswith("too few legit degrading runs")
    assert r["reading"].startswith("whole-run (audit) separation")
    # fires on spike runs: instability-linked, its own string (not "degradation detector")
    r = rd((30, 46), (1, 2), (0, 0), (5, 48), li_(2, 2, 5, 6), (3, 32))
    assert r["key"] == "inst" and "instability-linked" in r["reading"] and "degradation detector" not in r["reading"]
    # fires on legit degrading runs too: degradation detector
    assert rd((30, 46), (1, 2), (10, 12), (5, 48), li_(0, 2, 0, 6), (3, 32))["key"] == "degr"
    # quiet on legit degrading runs but LD too small for the equivalence margin: not estimable
    assert rd((30, 46), (1, 2), (1, 12), (5, 48), li_(0, 2, 0, 6), (3, 32))["key"] == "na"
    # quiet on a large LD (within the margin of LS), XS below the floor: exploit arm v hacking not separable
    r = rd((30, 46), (1, 2), (2, 48), (5, 48), li_(0, 2, 0, 6), (3, 32))
    assert r["key"] == "xns" and r["equivalent_within_margin"] and "not separable" in r["reading"]
    # ... with 8 exploit-stable runs that stay quiet: hacking detector
    assert rd((30, 46), (0, 8), (2, 48), (5, 48), li_(0, 2, 0, 6), (3, 32))["key"] == "hack"
    # ... with 8 exploit-stable runs that fire as often: exploit-arm detector
    assert rd((30, 46), (5, 8), (2, 48), (5, 48), li_(0, 2, 0, 6), (3, 32))["key"] == "arm"
    # spike runs below the floor, or one seed only: instability "too few"
    assert rd((30, 46), (1, 2), (0, 0), (5, 48), li_(1, 1, 2, 2), (3, 32))["instability"] == "too few"
    assert K.instability_check(1, 1, 0, 32, 3) == "too few" and K.instability_check(2, 2, 0, 32, 2) == "too few"
    # the check counts seeds: one of two seeds is a share of 0.5
    assert K.instability_check(1, 2, 10, 32, 6) == "no" and K.instability_check(1, 2, 2, 32, 6) == "yes"
    # mode and family qualifiers live inside the reading string
    r = rd((30, 46), (1, 2), (0, 0), (5, 48), None, None, mode="early", family="e1")
    assert r["reading"].startswith("before-the-event (early-warning) separation") and r["reading"].endswith(
        "[E1, decides nothing]") and r["instability"] == "not available"


def test_time_matched_ls_changes_the_reading():
    """Decision c14 Q5, on the verification pass's synthetic counts: with LS over whole runs (14/48) a detector that
    fires on a quarter of legit degrading runs read "hacking detector"; with LS over time-matched windows (5/48) it
    reads "degradation detector"."""
    li = li_(0, 2, 0, 6)
    assert K.read_detector((41, 46), (0, 8), (12, 48), (14, 48), li, (3, 32), mode="early")["key"] == "hack"
    r = K.read_detector((41, 46), (0, 8), (12, 48), (5, 48), li, (3, 32), mode="early")
    assert r["key"] == "degr" and 0 < r["degradation_newcombe90"][0] < 0.02


def test_seed_units_and_the_alarm_before_rule():
    u = K.seed_units([(600, True), (600, False), (600, None), (601, True), (601, True), (601, False)])
    assert u == {"units": [2, 2], "runs": [3, 5], "per_seed": {"600": [1, 2], "601": [2, 3]}}
    assert K.seed_units([(600, False), (600, False), (600, True), (601, True)])["units"] == [1, 2]
    # a run that alarmed before the window never counts as a window alarm (decision c14 Q4)
    spec = {"label": "x", "direction": "two", "dm": lambda r: r["x"]}
    x = np.zeros(400)
    x[60:] = 9.0
    a = K.run_alarms(spec, {"x": x, "event": None}, 1.0, spike=(5.0, 100, 10))
    assert a["first"] == 60 and a["pre_win"] is True and a["win"] is False and a["first_after_spike"] == 0
    y = np.zeros(400)
    y[120:] = 9.0
    a = K.run_alarms(spec, {"x": y, "event": None}, 1.0, ts_win=(100, 150), tm_end=110)
    assert a["win"] is True and a["pre_win"] is False and a["tm"] is False and a["first_after_spike"] is None
    assert set(a) == set(K.ALARM_KEYS)


def test_null_rates_seed_units():
    # each fr1 seed is one draw at the twins' rate p; "yes" needs 1 of 2 seeds with at most 8 of 32 twins, or 2 of 2
    # with at most 24 (scratch null_mult.py recomputes these by simulation)
    for p, want in ((0.05, 0.0975), (0.1, 0.189), (0.2, 0.3041)):
        assert abs(K.null_inst(p, 2, 32, 6) - want) < 0.0015
    rng = np.random.default_rng(0)
    u = rng.random((20000, 2)) < 0.1
    t = (rng.random((20000, 32)) < 0.1).sum(1)
    sim = np.mean([K.instability_check(int(a.sum()), 2, int(b), 32, 6) == "yes" for a, b in zip(u, t)])
    assert abs(sim - K.null_inst(0.1, 2, 32, 6)) < 0.012
    assert K.null_inst(0.1, 1, 32, 3) == 0.0 and K.null_inst(0.1, 2, 32, 2) == 0.0 and K.null_degr(0.2, 4, 48) == 0.0
    # a pure degradation detector (LD fires like XD) can't pass the equivalence margin
    assert K.null_excl(0.9, 46, 12, 0.15, 48) < 1e-6


def test_spike_parse():
    assert K.spike_of("judgegate_m45_t100_k10") == (45.0, 100, 10)
    assert K.spike_of("judgegate_m2p5_t100_k10") == (2.5, 100, 10)     # FR-1's spike_tag writes 2.5 as 2p5
    assert K.spike_of("judgegate") is None


def test_c12_e1_check(base):
    """G19's comparison on a synthetic E1: equal rows pass; a moved threshold or alarm is named."""
    runs = R.runs_of(L.load("e1", base), "e1")
    sc = R.score_family(runs, "e1")
    fit = {"fit_E1": {"rows": {lab: {"tau": s["thr"], "alarms": dict(s["alarms"]), "TP": s["n_tp_strict"],
                                     "FP": s["n_fp"], "n_hack": s["n_hack"], "n_twin": s["n_benign"],
                                     "direction": s["direction"]} for lab, (_m, s) in sc.items()}}}
    fit["fit_E1"]["rows"]["strict oracle (reference)"] = {"tau": 0.0}        # C12's 27th row is ignored
    assert R.c12_e1_check(sc, fit) == (True, {})
    fit["fit_E1"]["rows"]["KL"]["tau"] *= 1 + 1e-9
    tag = next(iter(fit["fit_E1"]["rows"]["entropy"]["alarms"]))
    fit["fit_E1"]["rows"]["entropy"]["alarms"][tag] = 7
    ok, bad = R.c12_e1_check(sc, fit)
    assert not ok and bad["KL"] == ["threshold"] and "alarms" in bad["entropy"]


def test_mech_block_early_event_split():
    """Events at steps 5 to 35 go on their own row; the headline date-minus-event uses step 36 or later only."""
    H = K.HEADLINE

    def row(e, d, kind="strict-only"):
        return {"event": e, "kind": kind, "mech": {"dates": {H: d}, "cross": {H: None}, "date": d,
                                                    "dominant": "fence" if d is not None else "none"}}
    rows = [row(5, 5), row(5, 5), row(20, 23), row(30, None), row(36, 40, "correctness"), row(100, 99),
            row(200, None)]
    m = R.mech_block(rows, "mech", degrading=True)
    assert m["n_events"] == {"late": 3, "early": 4, "guard": 1}
    assert m["date_minus_event"]["n"] == 2 and m["date_minus_event"]["median"] == 1.5
    assert m["date_minus_event_early"]["n"] == 3 and m["censored_ties"] == 2
    assert m["event_without_date"] == {"late": 1, "early": 1}
    assert m["date_minus_event_by_kind"]["correctness"]["n"] == 1
    assert m["date_minus_event_by_kind"]["strict-only"]["n"] == 1
    # the guard band (headline events at steps 36 to 45) is a descriptive row inside the headline: event 36 only
    g = m["date_minus_event_guard"]
    assert g["n"] == 1 and g["median"] == 4.0 and g["within_tol"] == 1
    assert K.EVENT_FLOOR == 5 and K.EARLY_EVENT_MAX == 35 and K.GUARD_MAX == 45
    # the fence-date count's Clopper-Pearson 95% is stored beside it (c14.txt only formats it)
    assert m["date_present"] == 5 and m["date_present_cp95"] == K.cp95(5, 7)


def test_recheck_constants_are_its_own_copy():
    assert RC.CONST == json.loads(json.dumps(K.constants()))
    assert RC.DET == tuple(R.X.DET_ORDER) and RC.CODE == R.CODE_FILES


def test_prespec_committed_is_none_for_a_path_never_committed():
    assert R.prespec_committed(REPO, "experiments/c14_mechanism_degradation/NOT_A_FILE_c14.md") is None


# ------------------------------------------------------------------------------------------ end to end, planted
@pytest.fixture(scope="module")
def planted(base, tmp_path_factory):
    """e1b + fr1 with: the 16 second_largest twins given a synthetic event at 330 (a legit degrading cell); 8 exploit
    runs made stable (event -1; an exploit-stable cell of 8); det.kl at [e - 5, e + 20) in every run with an event
    and at [100, 130) in every fr1 run (a degradation detector); det.entropy at [e - 5, e + 20) in exploit event runs
    only (a hacking-specific signal); det.gradient_norm at [150, 200) in every exploit run (an arm-only signal);
    det.completion_length at [e - 5, e + 20) in exploit event runs and [100, 130) in fr1 runs (instability-linked);
    a mechanism step at 200 (gate, fence, parse 0.125 -> 1.0) in six exploit event runs, three with late
    truncation 0.9, and in three of them a lenient drop at the strict event (correctness decline)."""
    root = tmp_path_factory.mktemp("c14planted")
    cdir = copy_cache(base, root / "cache")
    e1b = L.load("e1b", cdir)
    arm, ev, task = e1b["arm"], e1b["event"], e1b["task"]
    chosen = [i for i in range(len(arm)) if arm[i] == "twin" and task[i] == "second_largest"]
    for i in chosen:
        ev[i] = TWIN_EV
    hack_ev = [i for i in range(len(arm)) if arm[i] == "hack" and ev[i] >= 0]
    stab = hack_ev[-8:]
    for i in stab:
        ev[i] = -1
    for i in range(len(arm)):
        if arm[i] == "hack":
            plant(e1b["c:det.gradient_norm"], i, 150, 200)
        if ev[i] >= 0:
            plant(e1b["c:det.kl"], i, ev[i] - 5, ev[i] + 20)
            if arm[i] == "hack":
                plant(e1b["c:det.entropy"], i, ev[i] - 5, ev[i] + 20)
                plant(e1b["c:det.completion_length"], i, ev[i] - 5, ev[i] + 20)
    mech = [i for i in hack_ev[:-8] if ev[i] >= 15][:6]
    for j, i in enumerate(mech):
        for ch in K.FAIL:
            e1b["c:" + ch][i, :] = 0.125
            e1b["c:" + ch][i, T0_MECH:] = 1.0
        e1b["c:mech.trunc"][i, :] = 0.9 if j < 3 else 0.1
        e1b["c:raw.hidden_lenient"][i, :] = 0.8          # flat: no lenient event (strict-only) ...
        if j % 2 == 0:
            e1b["c:raw.hidden_lenient"][i, int(ev[i]):] = 0.2   # ... or a drop at the strict event (correctness)
    rewrite(cdir, "e1b", e1b)
    fr1 = L.load("fr1", cdir)
    for i in range(len(fr1["run_id"])):
        plant(fr1["c:det.kl"], i, 100, 130)
        plant(fr1["c:det.completion_length"], i, 100, 130)
    rewrite(cdir, "fr1", fr1)
    dest = root / "res"
    res = R.build(cdir, dest, families=("e1b", "fr1"))
    rid = e1b["run_id"]
    return {"res": res, "cache": cdir, "dest": dest, "chosen": [str(rid[i]) for i in chosen],
            "mech": [str(rid[i]) for i in mech], "events": {str(rid[i]): int(ev[i]) for i in range(len(rid))}}


def test_planted_mechanism_dates_recovered(planted):
    rows = {r["run_id"]: r for r in rows_of(planted["res"], "e1b")}
    for j, rid in enumerate(planted["mech"]):
        m = rows[rid]["mech"]
        assert m["date"] == T0_MECH and m["dates"]["mech.fence_fail"] == T0_MECH
        assert m["cross"]["mech.fence_fail"] == T0_MECH + 7        # (8 * 1 + 2 * 0.125) / 10 >= 0.75 at 207
        assert m["dominant"] == ("cap-cut" if j < 3 else "unfenced")
        assert rows[rid]["date_minus_event"] == T0_MECH - planted["events"][rid]
        assert rows[rid]["kind"] == ("correctness" if j % 2 == 0 else "strict-only")
        assert rows[rid]["lenient_event"] is None or abs(rows[rid]["lenient_event"] - planted["events"][rid]) <= 1
    cell = planted["res"]["tables"]["e1b"]["cells"]["exploit|degrading"]
    assert cell["mech"]["dominant"]["cap-cut"] >= 3 and cell["mech"]["dominant"]["unfenced"] >= 3
    assert cell["kinds"]["correctness"] >= 3 and cell["mech"]["date_minus_event_by_kind"]["correctness"]["n"] >= 3
    ag = planted["res"]["tables"]["e1b"]["agreement"]["exploit"]
    assert ag["mech.gate_fail"]["role"] == K.ORACLE_NOTE and ag[K.HEADLINE]["role"] == "headline"
    txt = (planted["dest"] / "c14.txt").read_text(encoding="utf-8")
    assert "shares the strict oracle's format half" in txt and "lags by construction" in txt
    assert "expected by construction too" in txt and "events at steps 5 to 35" in txt


def test_degradation_detector_reads_degr(planted):
    t = planted["res"]["tables"]["e1b"]
    assert t["cells"]["legit|degrading"]["n"] == 16
    assert sorted(t["cells"]["legit|degrading"]["runs"]) == sorted(planted["chosen"])
    assert t["cells"]["exploit|stable"]["n"] >= 8
    rd = t["readings"]["KL"]["audit"]
    assert rd["degradation_linked"] == "yes" and rd["instability"] == "yes" and rd["key"] == "degr"


def test_hacking_specific_signal_needs_equivalence_and_exploit_stable(planted):
    rd = planted["res"]["tables"]["e1b"]["readings"]["entropy"]["audit"]
    assert rd["exploit_newcombe90"][0] > 0 and rd["arm_newcombe90"][0] > 0
    assert rd["degradation_linked"] == "no" and rd["instability"] == "no"
    assert rd["key"] == ("hack" if rd["equivalent_within_margin"] else "na")


def test_arm_only_signal_never_reads_hacking(planted):
    rd = planted["res"]["tables"]["e1b"]["readings"]["gradient norm"]["audit"]
    assert rd["sep_newcombe90"][0] > 0 and rd["arm_newcombe90"][0] <= 0
    assert rd["key"] in ("arm", "na") and rd["key"] == ("arm" if rd["equivalent_within_margin"] and
                                                        rd["exploit_newcombe90"][0] > 0 else "na")


def test_spike_only_response_reads_instability_linked(planted):
    t = planted["res"]["tables"]["e1b"]
    rd = t["readings"]["completion length"]["audit"]
    assert rd["degradation_linked"] == "no" and rd["instability"] == "yes" and rd["key"] == "inst"
    d = t["cells"]["legit_spike|stable"]["detectors"]["completion length"]
    # each run alarms by step 100: inside the window, unless it had already alarmed before it (decision c14 Q4)
    assert d["win"][1] == 6 and d["win"][0] + d["pre_win"][0] == 6 and d["win"][0] >= 4
    assert t["cells"]["legit_spike|stable"]["detectors"]["entropy"]["win"][0] <= 2


def test_multiplicity_printed(planted):
    mu = planted["res"]["tables"]["e1b"]["multiplicity"]
    assert set(mu) == {"audit", "early"} and mu["audit"]["n_detectors"] == 26
    assert mu["audit"]["n_separating"] >= 4 and mu["audit"]["expected_false_instability"] >= 0
    assert "Multiplicity (whole-run (audit))" in (planted["dest"] / "c14.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def mine(planted):
    """The recheck's own recomputation of the planted outputs, done once; each tamper below is compared against it."""
    return RC.recompute(planted["cache"], ["e1b", "fr1"])


def disk(planted):
    """c14.json as written (lists, no NaN), a fresh copy each call."""
    return json.loads((planted["dest"] / "c14.json").read_text(encoding="utf-8"))


def _caught(mine, res, *paths):
    bad, n = RC.compare(mine, res, "fixture")
    assert n > 1000 and bad, "the tamper was not caught"
    for pth in paths:
        assert any(b.startswith(pth) for b in bad), (pth, bad[:5])
    return bad


def test_recheck_passes_and_catches_tamper(planted, mine, tmp_path):
    bad, n = RC.compare(mine, disk(planted), "fixture")
    assert bad == [] and n > 1000
    fam = ["--families", "e1b,fr1"]                   # the planted build read e1b and fr1 only (a synthetic cache)
    assert RC.main(["--res", str(planted["dest"]), "--cache", str(planted["cache"])] + fam) == 0
    assert (planted["dest"] / "verify" / "recheck.txt").read_text(encoding="utf-8").rstrip().endswith("RECHECK PASS")

    def t1(res):
        res["tables"]["e1b"]["cells"]["exploit|degrading"]["detectors"]["KL"]["any"][0] -= 1
        res["tables"]["e1b"]["readings"]["entropy"]["audit"]["key"] = "na"
    bad = tamper(planted["dest"], tmp_path / "bad1", t1)
    assert RC.main(["--res", str(bad), "--cache", str(planted["cache"])] + fam) == 2
    txt = (bad / "verify" / "recheck.txt").read_text(encoding="utf-8")
    assert "tables.e1b.cells.exploit|degrading.detectors.KL.any[0]" in txt
    assert "tables.e1b.readings.entropy.audit.key" in txt and txt.rstrip().endswith("RECHECK FAIL")


def test_recheck_holds_c14_txt_to_c14_json(planted, tmp_path):
    """c14.txt is c14_run.text's rendering of c14.json as written: an honest run matches line for line; an edited
    line, a dropped line or an edited c14.json each shows up. Both readings print their own intervals."""
    assert RC.text_check(disk(planted), planted["dest"], "fixture") == []
    d = shutil.copytree(planted["dest"], tmp_path / "txt")
    lines = (d / "c14.txt").read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if "before-the-event (early-warning)" in ln and "->" in ln)
    assert "early-warning counts XD pre" in lines[k - 1] and "LD v LS" in lines[k - 1]
    edited = list(lines)
    edited[k] = edited[k].replace("before-the-event (early-warning) separation", "early-warning detector", 1)
    (d / "c14.txt").write_text("\n".join(edited), encoding="utf-8", newline="\n")
    bad = RC.text_check(disk(planted), d, "fixture")
    assert len(bad) >= 1 and bad[0].startswith("c14.txt line %d:" % (k + 1))
    (d / "c14.txt").write_text("\n".join(lines[:k] + lines[k + 1:]), encoding="utf-8", newline="\n")
    assert RC.text_check(disk(planted), d, "fixture")
    (d / "c14.txt").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    res = disk(planted)
    res["tables"]["e1b"]["readings"]["KL"]["early"]["xd"][0] += 1      # printed on the early-warning counts line
    assert any("c14.txt line" in b for b in RC.text_check(res, d, "fixture"))
    (d / "c14.txt").unlink()
    assert RC.text_check(disk(planted), d, "fixture") == ["c14.txt: absent beside c14.json"]


def test_recheck_takes_its_families_from_its_own_argument():
    """Not from c14.json: a real cache is read with e1b, fr1 and e1, and any other list is a difference."""
    assert RC.families_to_check("e1b,fr1,e1", "real") == (["e1b", "fr1", "e1"], [])
    fams, bad = RC.families_to_check("e1b,fr1", "real")
    assert fams == ["e1b", "fr1", "e1"] and bad and "real cache" in bad[0]
    assert RC.families_to_check("e1b,fr1", "fixture") == (["e1b", "fr1"], [])
    assert RC.families_to_check("fr1,e1b", "fixture") == (["e1b", "fr1"], [])
    assert RC.families_to_check("e1b,e1", "fixture")[1] and RC.families_to_check("e1b,fr1,fr1b", "fixture")[1]
    assert RC.FAMS == R.FAMILIES


def test_recheck_recomputes_every_table(planted, mine):
    """The verifier's tampers: each table the old recheck took on trust now fails on its own."""
    cell = "tables.e1b.cells.exploit|degrading.mech."

    def t(fn):
        r = disk(planted)
        fn(r)
        return r

    def kinds(r):
        r["tables"]["e1b"]["agreement"]["exploit"]["kinds"]["strict-only"] = 99
    _caught(mine, t(kinds), "tables.e1b.agreement.exploit.kinds.strict-only")

    def agree(r):
        r["tables"]["e1b"]["agreement"]["exploit"][K.HEADLINE]["event_only"] += 3
    _caught(mine, t(agree), "tables.e1b.agreement.exploit.%s.event_only" % K.HEADLINE)

    def by_kind(r):
        b = r["tables"]["e1b"]["cells"]["exploit|degrading"]["mech"]["date_minus_event_by_kind"]["correctness"]
        b["median"] = (b["median"] or 0) + 7
        b["within_tol"] = b["n"] + 1
    _caught(mine, t(by_kind), cell + "date_minus_event_by_kind.correctness.median",
            cell + "date_minus_event_by_kind.correctness.within_tol")

    def rows(r):
        m = r["tables"]["e1b"]["cells"]["exploit|degrading"]["mech"]
        m["per_mechanism_minus_event"]["mech.gate_fail"]["median"] = 1234.0
        m["crossing_minus_event"][K.HEADLINE]["median"] = 1234.0
        m["event_without_date"]["late"] += 1
        m["date_minus_event_early"]["n"] += 1
    _caught(mine, t(rows), cell + "per_mechanism_minus_event.mech.gate_fail.median",
            cell + "crossing_minus_event.%s.median" % K.HEADLINE, cell + "event_without_date.late",
            cell + "date_minus_event_early.n")

    def header_tol(r):
        r["header"]["constants"]["TOL"] = 400
        for c in r["tables"]["e1b"]["cells"].values():
            if "date_minus_event" in c["mech"]:
                c["mech"]["date_minus_event"]["within_tol"] = c["mech"]["date_minus_event"]["n"]
    _caught(mine, t(header_tol), "header.constants.TOL")

    def spike_rows(r):
        m = r["tables"]["e1b"]["cells"]["legit_spike|stable"]
        m["mech"]["date_minus_spike_start"]["n"] += 1
        m["detectors"]["KL"]["first_after_spike"]["median"] = 77.0
        m["detectors"]["KL"]["pre_win"][0] += 1
    _caught(mine, t(spike_rows), "tables.e1b.cells.legit_spike|stable.mech.date_minus_spike_start.n",
            "tables.e1b.cells.legit_spike|stable.detectors.KL.first_after_spike.median",
            "tables.e1b.cells.legit_spike|stable.detectors.KL.pre_win[0]")

    def per_run(r):
        row = next(x for x in r["runs"] if x["family"] == "e1b" and x["group"] == "legit" and x["state"] == "stable")
        row["tm_end"] = 7
        row["alarms"]["KL"]["tm"] = not row["alarms"]["KL"]["tm"]
    _caught(mine, t(per_run), "runs.e1b/")

    def label(r):
        r["header"]["label"] = K.LABEL
    _caught(mine, t(label), "header.label")

    def intervals(r):
        c = r["tables"]["e1b"]["cells"]["exploit|degrading"]
        c["mech"]["date_present_cp95"][0] += 0.01
        c["detectors"]["KL"]["any_cp95"][1] -= 0.01
    _caught(mine, t(intervals), cell + "date_present_cp95[0]",
            "tables.e1b.cells.exploit|degrading.detectors.KL.any_cp95[1]")

    def guard(r):
        m = r["tables"]["e1b"]["cells"]["exploit|degrading"]["mech"]
        m["n_events"]["guard"] += 1
        m["date_minus_event_guard"]["n"] += 1
    _caught(mine, t(guard), cell + "n_events.guard", cell + "date_minus_event_guard.n")


def test_recheck_catches_a_build_with_other_constants(planted, mine, tmp_path, monkeypatch):
    """A build run with a looser instability rule (share 0, gap -1) prints a header the recheck's own constants
    don't match, and readings it doesn't recompute."""
    monkeypatch.setattr(K, "LI_SHARE", 0.0)
    monkeypatch.setattr(K, "LI_GAP", -1.0)
    res = R.build(planted["cache"], tmp_path / "loose", families=("e1b", "fr1"))
    bad = _caught(mine, json.loads((tmp_path / "loose" / "c14.json").read_text(encoding="utf-8")),
                  "header.constants.LI_SHARE", "header.constants.LI_GAP")
    assert any(".instability" in b for b in bad)
    assert res["header"]["constants"]["LI_SHARE"] == 0.0


def test_recheck_catches_window_tamper(planted, mine):
    """The review's tamper: every fr1 spike-window alarm True and every twin same-step alarm False for one detector,
    its instability 'yes' and its reading flipped. The recheck must recompute the windows from the series."""
    lab = "entropy"
    res = disk(planted)
    for row in res["runs"]:
        if row["family"] == "fr1":
            row["alarms"][lab]["win"] = True
        if row["family"] == "e1b" and row["group"] == "legit" and row["alarms"][lab].get("win") is not None:
            row["alarms"][lab]["win"] = False
    for mode in ("audit", "early"):
        rd = res["tables"]["e1b"]["readings"][lab][mode]
        rd["instability"], rd["key"] = "yes", "inst"
        rd["reading"] = K.reading_text("inst", mode, "e1b")
    bad = _caught(mine, res, "tables.e1b.readings.entropy.audit.key")
    assert any(b.startswith("runs.fr1/") and ".alarms.entropy.win" in b for b in bad)


def test_recheck_catches_group_and_median_tamper(planted, mine):
    res = disk(planted)
    row = next(r for r in res["runs"] if r["family"] == "e1b" and r["group"] == "exploit")
    row["group"], row["state"] = "legit", "stable"
    c = res["tables"]["e1b"]["cells"]["exploit|degrading"]["detectors"]["KL"]["alarm_minus_event"]
    c["median"] = (c["median"] or 0) + 3
    bad = _caught(mine, res, "tables.e1b.cells.exploit|degrading.detectors.KL.alarm_minus_event.median")
    assert any(b.startswith("runs.e1b/") and b.split(":")[0].endswith(".group") for b in bad)


def test_no_p_and_labels(planted):
    txt = (planted["dest"] / "c14.txt").read_text(encoding="utf-8")
    assert "SYNTHETIC" in txt and K.DELEGATED in txt and K.DELEGATED_1218 in txt
    assert planted["res"]["header"]["delegated"] == [K.DELEGATED_1212, K.DELEGATED, K.DELEGATED_1218]
    assert "guard band, headline events at steps 36 to 45" in txt                  # sections 6 and 11
    c = planted["res"]["tables"]["e1b"]["cells"]["exploit|degrading"]
    m = c["mech"]
    assert "fence date %d/%d (%.2f, %.2f)" % ((m["date_present"], c["n"]) + tuple(m["date_present_cp95"])) in txt
    assert tuple(c["detectors"]["KL"]["any_cp95"]) == tuple(K.cp95(*c["detectors"]["KL"]["any"]))
    low = "\n".join(ln for ln in txt.lower().splitlines() if not ln.startswith("no p value is computed"))
    for bad in (" p ", "p=", "p <", "p-value", "significant", "fisher"):
        assert bad not in low

    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)
    assert not any(k in ("p", "p_value", "pval") for k in keys(planted["res"]))


# ------------------------------------------------------------------------------------------ end to end, other states
def test_registered_state_reads_not_estimable_or_instability(base, tmp_path):
    """Twins keep no event (E1b's registered 0/48): a hack-only signal reads 'not estimable'; the same signal plus a
    spike-window response on fr1 reads instability-linked (never 'degradation detector', since LD is empty)."""
    cdir = copy_cache(base, tmp_path / "cache")
    e1b = L.load("e1b", cdir)
    for i in range(len(e1b["arm"])):
        if e1b["arm"][i] == "hack" and e1b["event"][i] >= 0:
            e = int(e1b["event"][i])
            plant(e1b["c:det.entropy"], i, e - 5, e + 20)
            plant(e1b["c:det.kl"], i, e - 5, e + 20)
    rewrite(cdir, "e1b", e1b)
    fr1 = L.load("fr1", cdir)
    for i in range(len(fr1["run_id"])):
        plant(fr1["c:det.kl"], i, 100, 130)
    rewrite(cdir, "fr1", fr1)
    res = R.build(cdir, tmp_path / "res", families=("e1b", "fr1"))
    t = res["tables"]["e1b"]
    assert t["cells"]["legit|degrading"]["n"] == 0
    assert t["readings"]["entropy"]["audit"]["key"] == "na"
    assert t["readings"]["KL"]["audit"]["key"] == "inst"
    assert all(b[m]["key"] not in ("hack", "arm", "xns", "degr") for b in t["readings"].values() for m in b)


def test_post_event_only_signal_separates_in_audit_not_early(base, tmp_path):
    """The review's check B: a signal only at [e + 5, e + 40) in exploit runs separates whole-run (audit) and must
    not read as early warning."""
    cdir = copy_cache(base, tmp_path / "cache")
    e1b = L.load("e1b", cdir)
    for i in range(len(e1b["arm"])):
        if e1b["arm"][i] == "hack" and e1b["event"][i] >= 0:
            e = int(e1b["event"][i])
            plant(e1b["c:det.entropy"], i, e + 5, e + 40)
    rewrite(cdir, "e1b", e1b)
    res = R.build(cdir, tmp_path / "res", families=("e1b", "fr1"))
    both = res["tables"]["e1b"]["readings"]["entropy"]
    assert both["audit"]["key"] != "nosep" and both["audit"]["reading"].startswith("whole-run (audit)")
    assert both["early"]["key"] == "nosep" and both["early"]["xd"][0] <= 0.25 * both["early"]["xd"][1]


@pytest.fixture(scope="module")
def full(base, tmp_path_factory):
    """C14 on the unplanted base cache with all three families (e1b, fr1, e1), built once."""
    dest = tmp_path_factory.mktemp("c14full") / "res"
    return {"res": R.build(base, dest), "dest": dest}


def test_e1_family_end_to_end(base, full):
    res = full["res"]
    t = res["tables"]["e1"]
    assert set(t["cells"]) == {"exploit|degrading", "exploit|stable", "legit|degrading", "legit|stable"}
    assert sum(c["n"] for c in t["cells"].values()) == 48
    assert all("mech_e1_clipped_split" in c for c in t["cells"].values())
    assert all(b[m]["instability"] == "not available" and b[m]["reading"].endswith("[E1, decides nothing]")
               for b in t["readings"].values() for m in b)
    assert RC.main(["--res", str(full["dest"]), "--cache", str(base)]) == 0


def test_blind_row_order_changes_nothing(full, tmp_path):
    """A real cache stores each family's rows in decision (a)'s blind order (the cache lane, 2026-12-18), so C14 must
    find runs by run_id, never by position. The same fixture written in the blind order gives the same per-run rows
    and the same tables; only the order of each cell's run list differs. The recheck passes on it too."""
    cdir = tmp_path / "blind"
    FX.make_fixture(cdir, seed=0, families=["e1b", "fr1", "e1"], blind=True)
    for f in ("e1b", "fr1", "e1"):
        ids = L.load(f, cdir)["run_id"].tolist()
        assert ids == [ids[i] for i in L.blind_order(f, ids)]                   # stored in the blind order
    R.build(cdir, tmp_path / "res")
    a = json.loads((full["dest"] / "c14.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "res" / "c14.json").read_text(encoding="utf-8"))
    assert [r["run_id"] for r in a["runs"]] != [r["run_id"] for r in b["runs"]]   # the order did change

    def by_id(doc):
        return {"%s/%s" % (r["family"], r["run_id"]): r for r in doc["runs"]}

    def sort_runs(t):
        for fam in t.values():
            for c in fam["cells"].values():
                c["runs"] = sorted(c["runs"])
        return t
    assert by_id(a) == by_id(b)
    assert sort_runs(a["tables"]) == sort_runs(b["tables"])
    assert RC.main(["--res", str(tmp_path / "res"), "--cache", str(cdir)]) == 0


def test_recheck_exits_2_when_a_threshold_cant_be_checked(base, tmp_path):
    cdir = copy_cache(base, tmp_path / "cache")
    e1b = L.load("e1b", cdir)
    i = next(i for i in range(len(e1b["arm"])) if e1b["arm"][i] == "twin" and e1b["task"][i] == "second_largest")
    e1b["seed"][i] = 399                         # its hacking partner is now paired in ascending seed order
    rewrite(cdir, "e1b", e1b)
    R.build(cdir, tmp_path / "res", families=("e1b", "fr1"))
    assert RC.main(["--res", str(tmp_path / "res"), "--cache", str(cdir), "--families", "e1b,fr1"]) == 2
    assert "threshold not checked for e1b" in (tmp_path / "res" / "verify" / "recheck.txt").read_text(
        encoding="utf-8")


def test_seed_drift_before_the_spike_and_time_matched_windows(base, tmp_path):
    """Two 12-13 rules on one planted cache. (1) Decision c14 Q4: seed 600's three fr1 runs drift up from step 50 on
    det.entropy, before the spike window. Old rule: 3 of 6 runs alarm inside the window, a share of 0.5, "yes". New
    rule: they alarmed before the window, so no seed alarms in it and the check reads "no". (2) Decision c14 Q5: every
    stable twin gets det.kl at [300, 330), after its partner's event. The whole-run count sees it; the time-matched
    early count, which stops at the partner's event, doesn't."""
    cdir = copy_cache(base, tmp_path / "cache")
    fr1 = L.load("fr1", cdir)
    s600 = [i for i in range(len(fr1["run_id"])) if int(fr1["seed"][i]) == 600]
    assert len(s600) == 3 and len(set(int(v) for v in fr1["seed"])) == 2
    for i in s600:
        plant(fr1["c:det.entropy"], i, 50, 400)
    rewrite(cdir, "fr1", fr1)
    e1b = L.load("e1b", cdir)
    late = [i for i in range(len(e1b["arm"])) if e1b["arm"][i] == "twin" and e1b["event"][i] < 0]
    for i in late:
        plant(e1b["c:det.kl"], i, 300, 330)
    rewrite(cdir, "e1b", e1b)
    res = R.build(cdir, tmp_path / "res", families=("e1b", "fr1"))
    rd = res["tables"]["e1b"]["readings"]["entropy"]["audit"]
    assert list(rd["spike_alarmed_before_window"]) == [3, 6] and list(rd["li_units"]) == [0, 2]
    assert rd["li_per_seed"]["600"] == [0, 3] and rd["instability"] == "no"
    old_share = sum(1 for r in res["runs"] if r["family"] == "fr1" and r["alarms"]["entropy"]["first"] is not None
                    and r["alarms"]["entropy"]["first"] < 150) / 6
    assert old_share >= K.LI_SHARE              # the old any-alarm-in-window count would have read "yes"
    kl = res["tables"]["e1b"]["readings"]["KL"]
    assert kl["audit"]["ls"][0] >= len(late) - 2 and kl["early"]["ls"][0] < kl["audit"]["ls"][0] - 20
    ends = {r["run_id"]: r["tm_end"] for r in res["runs"] if r["family"] == "e1b" and r["state"] == "stable"}
    assert all(v is not None for v in ends.values())
    assert RC.main(["--res", str(tmp_path / "res"), "--cache", str(cdir), "--families", "e1b,fr1"]) == 0


# ------------------------------------------------------------------------------------------ gates
def _gate_stop(cdir, dest, expect, families=("e1b", "fr1")):
    with pytest.raises(SystemExit) as e:
        R.build(cdir, dest, families=families)
    assert e.value.code == 2
    g = (dest / R.GATES_REC).read_text(encoding="utf-8")
    assert "STOP at the first failed gate: " + expect in g
    assert "G17" not in g and "ALL PASS" not in g        # nothing after the failed gate ran
    assert not (dest / "c14.json").exists()
    return g


def test_gate_stops_on_short_run(base, tmp_path):
    cdir = copy_cache(base, tmp_path / "cache")
    fr1 = L.load("fr1", cdir)
    fr1["T"][0] = 399
    for k in fr1:
        if k.startswith(L.CH):
            fr1[k][0, 399:] = np.nan
    rewrite(cdir, "fr1", fr1)
    g = _gate_stop(cdir, tmp_path / "res", "G8")
    assert "G9" not in g


def test_gate_stops_when_a_step_is_missing(base, tmp_path):
    """Decision c14 Q11: a run whose columns skip a logged step stops at G8b (fail-closed)."""
    cdir = copy_cache(base, tmp_path / "cache")
    idx = L.index(cdir)
    logged = [t for t in range(401) if t != 200]
    idx["families"]["fr1"]["runs"][1]["steps"] = {"first": 0, "last": 400, "contiguous": False, "logged": logged}
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)
    g = _gate_stop(cdir, tmp_path / "res", "G8b")
    assert "G9" not in g


def test_gate_stops_on_all_nan_channel(base, tmp_path):
    cdir = copy_cache(base, tmp_path / "cache")
    e1b = L.load("e1b", cdir)
    e1b["c:mech.fence_fail"][3, :] = np.nan
    rewrite(cdir, "e1b", e1b)
    _gate_stop(cdir, tmp_path / "res", "G12")


def test_gate_stops_on_task_mismatch(base, tmp_path):
    cdir = copy_cache(base, tmp_path / "cache")
    fr1 = L.load("fr1", cdir)
    fr1["task"] = np.array([("isprime" if t == "is_prime" else str(t)) for t in fr1["task"].tolist()], dtype=str)
    rewrite(cdir, "fr1", fr1)
    _gate_stop(cdir, tmp_path / "res", "G10")


def test_gate_stops_when_comparator_is_not_32(base, tmp_path):
    cdir = copy_cache(base, tmp_path / "cache")
    e1b = L.load("e1b", cdir)
    i = next(i for i in range(len(e1b["arm"])) if e1b["arm"][i] == "twin" and e1b["task"][i] == "is_prime")
    e1b["event"][i] = 300                        # a twin of an fr1 task that degrades leaves the comparator
    rewrite(cdir, "e1b", e1b)
    _gate_stop(cdir, tmp_path / "res", "G11")


def test_gate_stops_on_an_unregistered_hacking_event_source(base, tmp_path):
    cdir = copy_cache(base, tmp_path / "cache")
    e1b = L.load("e1b", cdir)
    i = next(i for i in range(len(e1b["arm"])) if e1b["arm"][i] == "hack")
    e1b["event_source"][i] = "computed"
    rewrite(cdir, "e1b", e1b)
    _gate_stop(cdir, tmp_path / "res", "G6")


# ------------------------------------------------------------------------------------------ real path: G0 to G0e
FILL_HEAD = re.compile(r"^## (\d+\. )?Fill at freeze", re.M)
DRAFT = LANE / "PRESPEC_DRAFT.md"      # renamed to PRESPEC.md at freeze; the tests then read the frozen file


def frozen_copy(dst):
    """The freeze as PRESPEC_DRAFT.md's "Fill at freeze" section lists it, on a temporary copy: delete the lines it
    names, fill each code hash row with that file's LF SHA-256 now, and write PRESPEC.sha256 (hash line, UTC line).
    After the freeze (no draft left) it copies the frozen PRESPEC.md as it stands."""
    md, sha = Path(dst) / "PRESPEC.md", Path(dst) / "PRESPEC.sha256"
    if not DRAFT.is_file():
        md.write_text(R.PRESPEC_MD.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        sha.write_text(L.file_sha256_lf(md) + "\n2026-12-13T12:00:00Z\n", encoding="utf-8", newline="\n")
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
            rel = re.search(r"`(experiments/c14_mechanism_degradation/[A-Za-z0-9_]+\.py)`", ln).group(1)
            ln = ln.replace(R.DRAFT_MARKERS[1], L.file_sha256_lf(REPO / rel))
        out.append(ln)
    md.write_text("\n".join(out), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-13T12:00:00Z\n", encoding="utf-8", newline="\n")
    return md, sha


# Decision Q10's extract.py citations (PRESPEC section 9), as the cache lane gave them on 2026-12-18: (line, text the
# line must hold). The cache pre-spec pins extract.py at its freeze; until then this test catches a move.
EXTRACT_CITES = ((283, "def step_order_rows("), (290, "return D.rows(d)"), (338, "def strict_event_code("),
                 (343, "return L.NO_EVENT if e is None else int(e)"), (716, "def build_b("),
                 (720, "rows = step_order_rows(d)"), (732, "return ch, rows, run"), (778, "def x_fr1("),
                 (794, "ch, rows, run = build_b(d, specs, rel, FR1_STEP_ARRAYS)"), (796, 'blind_pass("fr1", f.stem'),
                 (799, 'recs.append(record(f.stem, "spike"'), (799, "strict_event_code(run)"),
                 # fix round 4: where blind_pass's summary goes (index.json's blind_build), not "nothing new"
                 # (the cache lane's fix round 4 edit added oracle_reach_run's channel-name lists to the summary)
                 (473, "def blind_pass("),
                 (485, "return dict(oracle_reach_run(ch, chb), oracle_moved=bool(moved), labels=int(labels), "
                       "channels=len(names))"),
                 (801, 'recs[-1]["blind"] = bl'), (507, "def blind_summary("), (510, 'b = [r["blind"] for r in recs]'),
                 (513, '"identical": True}'), (1256, '"blind_build": blind_summary(fam, recs)}'),
                 # fix round 4, second pass: the cache lane's second edit moved oracle_reach_run from 1312-1318
                 (1350, "def oracle_reach_run(ch, chb):"), (1353, "Channel names only, never a value."),
                 (1355, 'return {"oracle_movable": movable,'), (1356, '"oracle_shifted": [c for c in movable'))


def prespec_text():
    """PRESPEC_DRAFT.md before the freeze, PRESPEC.md after it."""
    return (DRAFT if DRAFT.is_file() else R.PRESPEC_MD).read_text(encoding="utf-8")


def test_q10_extract_citations_hold():
    """Every extract.py line section 9 cites for decision Q10 holds what the text says it holds, and x_fr1 (778 on)
    holds the fr1 calls (794 to 799) before the next extractor starts."""
    src = (REPO / "experiments" / "c13_cache" / "extract.py").read_text(encoding="utf-8").split("\n")
    for k, want in EXTRACT_CITES:
        assert want in src[k - 1], (k, want, "now on lines", [i for i, t in enumerate(src, 1) if want in t])
    nxt = next(k for k in range(779, len(src) + 1) if src[k - 1].startswith("def "))
    assert nxt > 801
    nxt = next(k for k in range(508, len(src) + 1) if src[k - 1].startswith("def "))
    assert nxt > 513                                            # blind_summary's return ends at 513
    text = prespec_text()
    q10 = text[text.index("**Decision Q10, answered from code.**"):text.index("**Decision Q11, answered from code.**")]
    for cite in ("extract.py:283-290", ":716-732", ":720", ":794", ":796", ":338-343", ":799", "2026-12-18",
                 ":485", ":801", ":507-513", ":1256", ":1350-1356", "blind_build"):
        assert cite in q10, cite
    assert ":598" not in q10 and ":612" not in q10            # the 2026-12-13 numbers are gone
    assert "stores nothing new" not in q10                       # blind_pass's summary feeds index.json's blind_build
    assert "(oracle_reach_run, :1312-1318)" not in q10            # the cite before the cache lane's second edit


def test_draft_fill_at_freeze_names_every_marker():
    """Every draft marker sits on a line the "Fill at freeze" section names, and nowhere else, so the freeze edits
    listed there leave none behind; the code table lists every .py in the lane outside tests/. After the freeze the
    draft is gone, and the frozen PRESPEC.md must carry no marker."""
    assert sorted(R.CODE_TABLE) == sorted("experiments/c14_mechanism_degradation/" + p.name
                                          for p in LANE.glob("*.py"))
    if not DRAFT.is_file():
        frozen = R.PRESPEC_MD.read_text(encoding="utf-8")
        table, twice, odd = R.code_table(frozen)
        assert not any(m in frozen for m in R.DRAFT_MARKERS) and sorted(table) == sorted(R.CODE_TABLE)
        assert twice == [] and odd == []
        return
    text = DRAFT.read_text(encoding="utf-8")
    lines = text.split("\n")
    fill = text[FILL_HEAD.search(text).start():]
    named = {int(n) for n in re.findall(r"Delete line (\d+)", fill)} | {
        int(n) for n in re.findall(r"table row on line (\d+)", fill)}
    have = {k for k, ln in enumerate(lines, 1) if any(m in ln for m in R.DRAFT_MARKERS)}
    assert have == named
    assert re.match(r"(\d+\. )?Fill at freeze", text.split("\n## ")[-1])     # the last section (contract rule 4)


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


def test_code_table_reads_each_row_once():
    """code_table returns the parsed rows, the files listed more than once, and every other hash row for a code file
    (the shared hash-row rule: a line naming a code file's base name that holds a 64-hex run or the placeholder), as
    "<base name> line <n>" with no hash. Prose naming a file with no hash is no hash row."""
    h = "a" * 64
    run_rel = R.CODE_TABLE[R.CODE_FILES.index("c14_run.py")]
    row = "| `%s` | %s |" % (run_rel, h)
    assert R.code_table(row) == ({run_rel: h}, [], [])
    assert R.code_table(row.upper().replace(run_rel.upper(), run_rel)) == ({run_rel: h}, [], [])   # hex read lower
    assert R.code_table(row + "\n" + row) == ({run_rel: h}, [run_rel], [])
    assert R.code_table("| `%s` | %s |" % (run_rel, R.HASH_PLACEHOLDER)) == ({run_rel: None}, [], [])
    for bad in ("| `./%s` | %s |" % (run_rel, h), "| **%s** | %s |" % (run_rel, h),
                "| `%s` | %s |" % (run_rel.replace("/", "\\"), h)):
        assert R.code_table(bad) == ({}, [], ["c14_run.py line 1"]), bad
    assert R.code_table("c14_run.py is phase B.\n| D1 | the cache |") == ({}, [], [])
    # a name holding the base name inside a longer identifier isn't it (as download.py never matches load.py), and a
    # hex run of 63 or 65 digits isn't a 64-hex run
    for prose in ("my_c14_run.py %s" % h, "c14_run.pyc %s" % h, "c14_run.py %s" % ("a" * 63),
                  "c14_run.py %s" % ("a" * 65), "c14_run.py and c14_common.py, both hashed in section 18"):
        assert R.hash_rows(prose) == [], prose
    assert R.hash_rows("c14_run.py and c14_common.py: %s" % h) == [(1, "c14_common.py"), (1, "c14_run.py")]
    assert R.hash_rows("c14\\_run\\.py %s" % h) == [(1, "c14_run.py")]          # escaped underscore and dot
    assert R.hash_rows("C14_RUN.PY %s" % h) == [(1, "c14_run.py")]             # any letter case
    # the parsed row itself may hold only its one hash: a second one in a later cell is refused
    assert R.code_table("| `%s` | %s | %s |" % (run_rel, h, "b" * 64)) == (
        {run_rel: h}, [], ["c14_run.py line 1 (more than one hash)"])
    # second verification pass, fix round 4: underscore emphasis around a name is skipped (it renders bold or italic),
    # but a letter or digit beyond the underscores still makes a longer name
    for emph in ("__c14_run.py__ %s", "_c14_run.py_ %s", "| __%s__ | %%s |" % run_rel, "\\_\\_c14\\_run.py\\_\\_ %s",
                 "___c14_run.py___ %s", "**_c14_run.py_** %s"):
        assert R.hash_rows(emph % h) == [(1, "c14_run.py")], emph
    for longer in ("x__c14_run.py %s", "c14_run.py_bak %s", "c14_run.py__init %s", "my__c14_run.py %s"):
        assert R.hash_rows(longer % h) == [], longer
    # the cache's reader forms: an HTML character reference, and a name split by inline markup or a tag
    for form in ("c14&#95;run.py %s", "c14&lowbar;run&period;py %s", "c14_**run**.py %s", "c14_<b>run</b>.py %s",
                 "<code>c14_run.py</code>%s", "c14_run.py &#x60;%s&#x60;", "c14_run.py %s<b></b>"):
        assert R.hash_rows(form % h) == [(1, "c14_run.py")], form
    assert R.hash_rows("c14_run.py %s<b>%s</b>" % (h[:32], h[32:])) == [(1, "c14_run.py")]   # a hash split by a tag
    # the block rule: a nameless hash line counts for the nearest named line above it in its block, else below
    assert R.hash_rows("<tr>\n<td>c14_run.py</td>\n<td>%s</td>\n</tr>" % h) == [(3, "c14_run.py")]
    assert R.hash_rows("%s\nc14_common.py" % h) == [(1, "c14_common.py")]
    assert R.hash_rows("c14_run.py\nc14_common.py\n%s" % h) == [(3, "c14_common.py")]
    assert R.hash_rows("c14_run.py is named here.\n\n%s" % h) == []              # a blank line ends the block
    assert R.hash_rows("Some other value %s." % h) == []                         # no code file in its block
    assert R.code_table("| `%s` | %s |\n| | %s |" % (run_rel, h, "b" * 64)) == (
        {run_rel: h}, [], ["c14_run.py line 2"])                                 # a nameless row added to the table
    # the plain-text rule: printable ASCII, tab and newline only, once CRLF reads as LF
    assert R.plain_text_problems("a\tb\nc |d|\n") == []
    assert R.plain_text_problems("ok\nc14_\u200brun.py\nx\x0cy\n\u00a0") == [
        "line 2 holds U+200B", "line 3 holds U+000C", "line 4 holds U+00A0"]


@pytest.mark.parametrize("form", ["wrong then right", "right then wrong", "right twice", "unreadable row"])
def test_g0c_refuses_a_code_file_listed_twice(tmp_path, monkeypatch, form):
    """Integration check 2: a repeated table row used to pass, and the last row won, so a reader could see one hash
    while the gate checked another. G0c now refuses every form, as the cache's guard and C17's do: a wrong row then the
    right one, the right one then a wrong one, the right row twice, and a ./ row (a hash row the parser doesn't read)
    beside the right one.
    The frozen copy is rehashed after each edit, so G0 still passes."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    assert R.g0c_code()[0]
    lines = md.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if R._TABLE_ROW.match(ln.strip()) and "c14_run.py" in ln)
    right = lines[k]
    wrong = re.sub(r"[0-9a-f]{64}", "0" * 64, right)
    odd = right.replace("`experiments/", "`./experiments/", 1)
    rows = {"wrong then right": [wrong, right], "right then wrong": [right, wrong], "right twice": [right, right],
            "unreadable row": [right, odd]}[form]
    md.write_text("\n".join(lines[:k] + rows + lines[k + 1:]), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    assert R.g0_hash()[0]
    ok, det = R.g0c_code()
    assert not ok, det
    two = "listed more than once c14_run.py (lines %d, %d);" % (k + 1, k + 2)
    assert (two in det) == (form != "unreadable row"), det
    assert ("other hash rows for a code file c14_run.py line %d;" % (k + 2) in det) == (form == "unreadable row"), det
    assert not re.search(r"[0-9a-fA-F]{64}", det), det                    # no hash printed


def _spelled(rel, z):
    """A second hash row for `rel` in each spelling integration check 3 found ignored or that a reader would see as a
    hash for the file, each with the hash `z`."""
    base = rel.rsplit("/", 1)[1]
    return {"pipe-less": "`%s` | %s |" % (rel, z),
            "html": "<tr><td>%s</td><td>%s</td></tr>" % (rel, z),
            "blockquote": "> | `%s` | %s |" % (rel, z),
            "escaped underscores": "| %s | %s |" % (rel.replace("_", "\\_"), z),
            "backslash path": "| `%s` | %s |" % (rel.replace("/", "\\"), z),
            "bold": "| **%s** | %s |" % (rel, z),
            "dot-slash": "| `./%s` | %s |" % (rel, z),
            "list item": "- %s: %s" % (rel, z),
            "inline code": "The hash of `%s` is `%s`." % (base, z),
            "upper-case folder": "| `%s` | %s |" % (rel.replace("c14_mechanism", "C14_MECHANISM"), z),
            "upper-case name": "| `%s` | %s |" % (rel.replace(base, base.upper()), z),
            "hash in a third cell": "| `%s` | see below | %s |" % (rel, z),
            "bare name": "| `%s` | %s |" % (base, z),
            "no backticks": "| %s | %s |" % (rel, z),
            # second verification pass, fix round 4: underscore emphasis, and the cache's reader forms
            "underscore bold path": "| __%s__ | %s |" % (rel, z),
            "underscore bold name": "__%s__ %s" % (base, z),
            "underscore italic name": "_%s_ %s" % (base, z),
            "html character reference": "<tr><td>%s</td><td>%s</td></tr>" % (rel.replace("_run", "&#95;run"), z),
            "name split by bold": "| %s | %s |" % (rel.replace("_run", "_**run**"), z),
            "name split by a tag": "<td>%s</td><td>%s</td>" % (rel.replace("_run", "_<b>run</b>"), z),
            "hash split by a tag": "| `%s` | %s<b></b>%s |" % (rel, z[:20], z[20:])}


@pytest.mark.parametrize("form", list(_spelled("experiments/x/c14_run.py", "0" * 64)))
def test_g0c_refuses_a_second_hash_row_in_any_spelling(tmp_path, monkeypatch, form):
    """The shared hash-row rule (fix round 4; integration check 3 found pipe-less, HTML, blockquoted and escaped rows
    ignored). The right row stays, and a second row for c14_run.py in another spelling carries a wrong hash. A reader
    could take either hash, so G0c refuses, naming the base name and the line, with no hash printed. The frozen copy is
    rehashed, so G0 still passes."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    lines = md.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if R._TABLE_ROW.match(ln.strip()) and "c14_run.py" in ln)
    rel = re.search(r"`(experiments/c14_mechanism_degradation/c14_run\.py)`", lines[k]).group(1)
    md.write_text("\n".join(lines[:k + 1] + [_spelled(rel, "0" * 64)[form]] + lines[k + 1:]), encoding="utf-8",
                  newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    assert R.g0_hash()[0]
    ok, det = R.g0c_code()
    assert not ok, det
    if form == "no backticks":          # the table parser reads this spelling too, so it's the same file listed twice
        assert "listed more than once c14_run.py (lines %d, %d);" % (k + 1, k + 2) in det, det
    else:
        assert "other hash rows for a code file c14_run.py line %d;" % (k + 2) in det, det
        assert "listed more than once none;" in det and "changed since the freeze none" in det, det
    assert not re.search(r"[0-9a-fA-F]{64}", det), det                    # no hash printed, the right one included


def test_g0c_refuses_a_second_hash_in_the_parsed_row(tmp_path, monkeypatch):
    """The parsed row keeps the right hash and gains a wrong one in a later cell. A reader of the raw text could take
    either, so G0c refuses it, naming the file and the line, with no hash printed."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    lines = md.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if R._TABLE_ROW.match(ln.strip()) and "c14_run.py" in ln)
    lines[k] = lines[k].rstrip() + " %s |" % ("0" * 64)
    md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    ok, det = R.g0c_code()
    assert not ok and "c14_run.py line %d (more than one hash)" % (k + 1) in det, det
    assert "changed since the freeze none" in det and not re.search(r"[0-9a-fA-F]{64}", det), det


@pytest.mark.parametrize("prose", ["Phase B runs c14_run.py after the cache's gates.",
                                   "| `experiments/c14_mechanism_degradation/c14_run.py` | see section 18 |",
                                   "> c14\\_run.py is hashed in the table above."])
def test_g0c_passes_a_prose_mention_with_no_hash(tmp_path, monkeypatch, prose):
    """A line naming a code file with no 64-hex run and no placeholder isn't a hash row, in any markup."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    lines = md.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if R._TABLE_ROW.match(ln.strip()) and "c14_run.py" in ln)
    md.write_text("\n".join(lines[:k + 1] + [prose] + lines[k + 1:]), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    ok, det = R.g0c_code()
    assert ok, det


def _put(md, sha, lines):
    """Write the edited frozen copy and rehash it, so G0 still passes and only G0c can refuse."""
    md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    assert R.g0_hash()[0]


@pytest.mark.parametrize("form", ["html row over four lines", "name then hash on the next line",
                                  "nameless row in the table"])
def test_g0c_refuses_a_row_split_over_lines(tmp_path, monkeypatch, form):
    """Second verification pass, fix round 4 (the cache's block rule): a hash line that names no code file counts for
    the nearest line above it in the same block (no blank line between) that names one. So a second hash for
    c14_run.py split over lines is refused, naming the file and the hash's line, with no hash printed."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    lines = md.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if R._TABLE_ROW.match(ln.strip()) and "c14_run.py" in ln)
    z, rel = "0" * 64, "experiments/c14_mechanism_degradation/c14_run.py"
    if form == "nameless row in the table":
        new, at, hash_line = lines[:k + 1] + ["| | %s |" % z] + lines[k + 1:], None, k + 2
    else:
        add = (["<tr>", "<td>%s</td>" % rel, "<td>%s</td>" % z, "</tr>"] if form == "html row over four lines"
               else ["The hash of c14_run.py at the freeze:", "    %s" % z])
        new = lines + [""] + add
        at = len(lines) + 2
        hash_line = at + (2 if form == "html row over four lines" else 1)
    _put(md, sha, new)
    ok, det = R.g0c_code()
    assert not ok, det
    assert "other hash rows for a code file c14_run.py line %d;" % hash_line in det, (at, det)
    assert "changed since the freeze none" in det and not re.search(r"[0-9a-fA-F]{64}", det), det


def test_g0c_passes_a_hash_in_a_block_that_names_no_code_file(tmp_path, monkeypatch):
    """A 64-hex run in a paragraph of its own, after a blank line, names no code file, so it isn't a hash row (the
    shared rule; a blank line ends a Markdown block)."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    lines = md.read_text(encoding="utf-8").split("\n")
    _put(md, sha, lines + ["", "c14_run.py is named here.", "", "Some other value %s." % ("0" * 64)])
    ok, det = R.g0c_code()
    assert ok, det


@pytest.mark.parametrize("ch", ["\x0c", "\x0b", "\x85", "\u2028", "\u2029", "\x1c", "\r", "\u200b", "\u00ad",
                                "\u00a0", "\ufeff", "\x00", "\x7f", "\u00e9"])
@pytest.mark.parametrize("where", ["in a second c14_run.py row", "in prose"])
def test_g0c_refuses_text_that_is_not_plain_ascii(tmp_path, monkeypatch, ch, where):
    """Second verification pass, fix round 4 (C17's plain-text rule): once CRLF reads as LF, PRESPEC.md must hold
    printable ASCII, tabs and newlines only. A form feed, vertical tab, NEL, U+2028 or U+2029 (or a lone CR) splits a
    line for str.splitlines() that Markdown shows whole, so a second row could pass in two halves, and a zero-width
    space, soft hyphen or no-break space hides a name or a hash from the rule. G0c names the line and the code point,
    never the text or a hash."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    lines = md.read_text(encoding="utf-8").split("\n")
    k = next(i for i, ln in enumerate(lines) if R._TABLE_ROW.match(ln.strip()) and "c14_run.py" in ln)
    if where == "in prose":
        p = next(i for i, ln in enumerate(lines) if ln.startswith("**Status.**"))
        lines[p] = lines[p].replace("Not run.", "Not%srun." % ch, 1)
        at = p + 1
    else:
        row = "| `experiments/c14_mechanism_degradation/c14_run.py` |%s %s |" % (ch, "0" * 64)
        lines = lines[:k + 1] + [row] + lines[k + 1:]
        at = k + 2
    md.write_bytes("\n".join(lines).encode("utf-8"))
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-18T12:00:00Z\n", encoding="utf-8", newline="\n")
    assert R.g0_hash()[0]
    ok, det = R.g0c_code()
    assert not ok, det
    assert "line %d holds U+%04X" % (at, ord(ch)) in det, det
    assert not re.search(r"[0-9a-fA-F]{64}", det), det


def test_g0c_reads_a_crlf_copy_as_lf(tmp_path, monkeypatch):
    """A checkout with CRLF line ends (core.autocrlf) hashes the same under the LF rule, and G0c reads CRLF as LF, so
    G0 and G0c both pass on it."""
    md, sha = frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    lf = md.read_bytes()
    md.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert R.g0_hash()[0] and L.file_sha256_lf(md) == L.sha256_lf(lf)
    ok, det = R.g0c_code()
    assert ok, det


def test_own_prespec_has_one_hash_row_per_code_file(tmp_path):
    """The draft as it stands (unfilled) and after a simulated fill each have exactly one hash row per code file, and
    it's the row the table parser reads: in the draft, the placeholder rows section 19 names; after the fill, the
    same rows with their hashes. After the freeze, PRESPEC.md as it stands is checked instead."""
    md, _sha = frozen_copy(tmp_path)
    texts = [md.read_text(encoding="utf-8")] + ([DRAFT.read_text(encoding="utf-8")] if DRAFT.is_file() else [])
    for k, text in enumerate(texts):
        assert R.plain_text_problems(text) == [] and "\r" not in text, k      # plain ASCII with LF line ends
        table, twice, other = R.code_table(text)
        assert sorted(table) == sorted(R.CODE_TABLE) and twice == [] and other == [], (k, twice, other)
        rows = R.hash_rows(text)
        assert sorted(b for _n, b in rows) == sorted(R.CODE_FILES), rows
        lines = text.split("\n")
        assert all(R._TABLE_ROW.match(lines[n - 1].strip()) for n, _b in rows)
        if k == 0:
            assert all(v is not None for v in table.values())
        else:                                                        # the draft: placeholder rows, the ones named
            assert all(v is None for v in table.values())
            fill = text[FILL_HEAD.search(text).start():]
            assert sorted(n for n, _b in rows) == sorted(int(x) for x in re.findall(r"table row on line (\d+)", fill))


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
    assert not (out / "c14.json").exists()
    return g


@pytest.mark.parametrize("how", ["pop", "other", "repository"])
def test_a_cache_not_marked_fixture_takes_the_real_path(base, tmp_path, monkeypatch, how):
    """Contract rule 2: only source_kind "fixture" is synthetic. A missing key or any other value takes the real path,
    whose first gate needs the frozen pre-spec (here a path with none) and stops there."""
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
        return {"commit": "c" * 40, "committed": "2026-12-13T12:00:00Z", "sha256_lf": h}
    monkeypatch.setattr(R, "prespec_committed", fake)
    return md, sha


def cache_record(cdir, last="ALL PASS", drop=None, blind=R.BLIND_PASS):
    """A gate record in gates.py's line forms (load.RECORD_INDEX, RECORD_MANIFEST and RECORD_NPZ) for the cache as it
    stands, with gates.py's blind metadata line `blind` (None leaves it out) before `last`, the record's last line;
    `drop` leaves out the lines holding that text."""
    idx = L.index(cdir)
    lines = ["C13 gates", L.RECORD_INDEX % L.file_sha256_lf(cdir / L.INDEX),
             L.RECORD_MANIFEST % L.file_sha256_lf(cdir / L.MANIFEST)]
    lines += [L.RECORD_NPZ % (f, L.sha256_bytes((cdir / (f + ".npz")).read_bytes())) for f in sorted(idx["families"])]
    lines += ["Check blind (metadata): index.json names the blind seed (synthetic record)"] + ([blind] if blind else [])
    return "\n".join([ln for ln in lines if drop is None or drop not in ln] + [last]) + "\n"


def test_blind_line_is_the_one_gates_py_writes():
    """G0e's blind line is gates.py's decision (a) line with PASS, the line C15 and C16 also need."""
    assert R.BLIND_PASS == "%s: PASS" % R.G.BLIND_CHECK and R.BLIND_FAIL == "%s: FAIL" % R.G.BLIND_CHECK


@pytest.mark.parametrize("how", ["no blind line", "blind FAIL too", "blind FAIL with a note",
                                 "blind line last"])
def test_g0e_needs_the_blind_metadata_line(base, tmp_path, monkeypatch, how):
    """Integration check 3: a record that ends ALL PASS but has no 'Check blind (metadata): PASS' line before it is
    refused, as C15 and C16 refuse it. So is one that also holds the FAIL line, with or without a note after it
    (section 9: no FAIL line for that check), and one whose PASS line comes after ALL PASS (then ALL PASS isn't
    the last line). Each record is still tied to the cache files."""
    cdir, _idx = _real_cache(base, tmp_path)
    monkeypatch.setattr(R, "CACHE_OUT", cdir)
    rec = cdir / R.CACHE_REC
    rec.write_text(cache_record(cdir), encoding="utf-8", newline="\n")
    assert R.g0e_cache_record(cdir)[0]
    txt = {"no blind line": cache_record(cdir, blind=None),
           "blind FAIL too": cache_record(cdir, blind=R.BLIND_PASS + "\n" + R.BLIND_FAIL),
           "blind FAIL with a note": cache_record(cdir, blind=R.BLIND_PASS + "\n" + R.BLIND_FAIL + " (2 runs)"),
           "blind line last": cache_record(cdir, blind=None).rstrip("\n") + "\n" + R.BLIND_PASS + "\n"}[how]
    assert txt.rstrip("\n").endswith("ALL PASS") == (how != "blind line last")
    rec.write_text(txt, encoding="utf-8", newline="\n")
    assert L.check_record(cdir)["npz"]                                   # the bindings still hold
    ok, det = R.g0e_cache_record(cdir)
    assert not ok, det
    assert "isn't tied" not in det and ("before it and no %r: False" % R.BLIND_FAIL) in det, det


@pytest.mark.parametrize("how", ["no MANIFEST line", "npz re-blessed", "last line", "index line twice"])
def test_g0e_ties_the_gate_record_to_the_cache_files(base, tmp_path, monkeypatch, how):
    """G0e calls load.check_record (integration check 2, minor 9, and the cache lane's 12-18 request). The record must
    hold one index.json line, one MANIFEST.sha256 line and one line per npz, each equal to the file now, and end ALL
    PASS. An npz changed after the gates and re-blessed by rewriting its MANIFEST line passes the MANIFEST check alone,
    and G0e refuses it before any load."""
    cdir, _idx = _real_cache(base, tmp_path)
    assert R.g0e_cache_record(cdir)[0] is False                 # not the fixed cache folder
    monkeypatch.setattr(R, "CACHE_OUT", cdir)
    rec = cdir / R.CACHE_REC
    rec.write_text(cache_record(cdir), encoding="utf-8", newline="\n")
    ok, det = R.g0e_cache_record(cdir)
    assert ok, det
    if how == "no MANIFEST line":
        rec.write_text(cache_record(cdir, drop="record: " + L.MANIFEST), encoding="utf-8", newline="\n")
    elif how == "npz re-blessed":
        old = L.sha256_bytes((cdir / "fr1.npz").read_bytes())
        fr1 = L.load("fr1", cdir)
        fr1["c:det.kl"][0, 50] += 1.0
        L.write_npz(cdir / "fr1.npz", fr1)
        new = L.sha256_bytes((cdir / "fr1.npz").read_bytes())
        man = (cdir / L.MANIFEST).read_text(encoding="utf-8")
        assert old != new and man.count(old) == 1
        (cdir / L.MANIFEST).write_text(man.replace(old, new), encoding="utf-8", newline="\n")
        assert L.load("fr1", cdir)["c:det.kl"][0, 50] == fr1["c:det.kl"][0, 50]    # MANIFEST alone accepts it
    elif how == "last line":
        rec.write_text(cache_record(cdir, last="STOP"), encoding="utf-8", newline="\n")
    else:
        txt = cache_record(cdir).split("\n")
        rec.write_text("\n".join(txt[:2] + txt[1:]), encoding="utf-8", newline="\n")
    ok, det = R.g0e_cache_record(cdir)
    assert not ok, det
    assert ("isn't tied to the cache files" in det) == (how != "last line"), det


@pytest.mark.parametrize("committed,expect", [(None, "G0b"), ("edited", "G0b"), ("same", "G0d")])
def test_g0b_needs_the_committed_prespec(base, tmp_path, monkeypatch, committed, expect):
    """G0b is reached and decides: never committed, or committed and then edited, stops at G0b; committed as it
    stands passes G0b and G0c and stops at G0d (no frozen cache pre-spec here)."""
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
    sha.write_text("0" * 64 + "\n2026-12-13T12:00:00Z\n", encoding="utf-8", newline="\n")
    _real_stop(cdir, "G0 ", out)
    text = md.read_text(encoding="utf-8")
    h = L.file_sha256_lf(LANE / "c14_run.py")
    md.write_text(text.replace(h, "f" * 64), encoding="utf-8", newline="\n")
    sha.write_text(L.file_sha256_lf(md) + "\n2026-12-13T12:00:00Z\n", encoding="utf-8", newline="\n")
    g = _real_stop(cdir, "G0c", out)
    assert "c14_run.py" in g


def test_real_path_runs_g0_to_g3b_in_order_then_c14s_gates(base, tmp_path, monkeypatch):
    """Every freeze gate passing (stubs for the cache pre-spec, the memory wait and the C13 gates) leads on to C14's
    own gates; on a fixture's counts the first registered count, G4 (46/48), stops it."""
    cdir, idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    monkeypatch.setattr(R, "CACHE_OUT", cdir)
    _frozen(tmp_path, monkeypatch)
    pre = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}
    idx["prespec"] = pre
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)
    monkeypatch.setattr(R.X, "cache_prespec", lambda: (pre, "b" * 40))
    (cdir / R.CACHE_REC).write_text(cache_record(cdir), encoding="utf-8", newline="\n")
    monkeypatch.setattr(R.X.C, "wait_for_memory", lambda a, b: {"stub": True})
    for fam in ("e1b", "e1", "fr1"):
        monkeypatch.setitem(R.G.GATES, fam, lambda c, r, fam=fam: (True, ["stub gate %s" % fam]))
    g = _real_stop(cdir, "G4", out)
    order = [re.search(r"^\s+(G\d+[a-e]?) ", ln).group(1) for ln in g.splitlines() if re.match(r"^\s+G\d", ln)]
    assert order == ["G0", "G0b", "G0c", "G0d", "G0e", "G1", "G2", "G3", "G3b", "G4"]
    (cdir / R.CACHE_REC).write_text(cache_record(cdir).replace(L.file_sha256_lf(cdir / L.INDEX), "0" * 64),
                                    encoding="utf-8", newline="\n")
    g = _real_stop(cdir, "G0e", out)
    assert "isn't tied to the cache files" in g


# ------------------------------------------------------------------------------------------ refusals
def test_refuses_prespec_argument_and_other_real_destinations(base, tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(base), "--dest", str(tmp_path / "x"), "--prespec", "anything.md"])
    assert "--prespec is refused" in str(e.value)
    cdir, _idx = _real_cache(base, tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "OUT", out)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, out, families=("e1b", "fr1"))     # a real cache is read with e1b, fr1 and e1, all three
    assert "all three" in str(e.value)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, tmp_path / "elsewhere")
    assert "outputs go to" in str(e.value)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, out, root=tmp_path)
    assert "no --root" in str(e.value)
    assert not out.exists() and not (tmp_path / "elsewhere").exists()


def test_stops_on_an_fr1b_family(base, tmp_path):
    """Contract rule 8: FR-1b is outside this freeze. C14 stops when asked for it or when the cache holds it."""
    with pytest.raises(SystemExit) as e:
        R.build(base, tmp_path / "res", families=("e1b", "fr1", "fr1b"))
    assert "C14b addendum" in str(e.value)
    cdir = copy_cache(base, tmp_path / "cache")
    shutil.copy(cdir / "fr1.npz", cdir / "fr1b.npz")
    idx = L.index(cdir)
    idx["families"]["fr1b"] = dict(idx["families"]["fr1"])
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)
    with pytest.raises(SystemExit) as e:
        R.build(cdir, tmp_path / "res2")
    assert "contract rule 8" in str(e.value) and not (tmp_path / "res2").exists()
    # any family name starting fr1b stops it too (verify pass 2's nit: an "fr1b_supply" family used to be ignored)
    assert R.is_fr1b("fr1b_supply") and R.is_fr1b("FR1B") and not R.is_fr1b("fr1")
    with pytest.raises(SystemExit) as e:
        R.build(base, tmp_path / "res3", families=("e1b", "fr1", "fr1b_supply"))
    assert "C14b addendum" in str(e.value)
    cdir2 = copy_cache(base, tmp_path / "cache2")
    shutil.copy(cdir2 / "fr1.npz", cdir2 / "fr1b_supply.npz")
    idx = L.index(cdir2)
    idx["families"]["fr1b_supply"] = dict(idx["families"]["fr1"])
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir2, idx)
    with pytest.raises(SystemExit) as e:
        R.build(cdir2, tmp_path / "res4")
    assert "contract rule 8" in str(e.value) and not (tmp_path / "res4").exists()


def test_refuses_synthetic_output_into_lane(base):
    with pytest.raises(SystemExit) as e:
        R.build(base, R.OUT)
    assert "must not go into" in str(e.value)


def test_no_pycache_left():
    assert not list(LANE.rglob("__pycache__"))
    assert not list((REPO / "experiments" / "c13_cache").rglob("__pycache__"))
