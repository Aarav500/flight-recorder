import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Tests of the C12 code on synthetic fixtures only (no run data is read). Expected values are worked by hand in the
# comments. Run with no AWS credentials:
#   env -u AWS_PROFILE AWS_ACCESS_KEY_ID= AWS_SECRET_ACCESS_KEY= AWS_CONFIG_FILE=/nonexistent \
#       AWS_SHARED_CREDENTIALS_FILE=/nonexistent PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider -q \
#       experiments/c12_drift_noise/test_c12_scoring.py
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c12_common as C  # noqa: E402
import c12_recheck as RC  # noqa: E402

B, D = C.B, C.D
BLOCK = {"aws", "aws.exe", "aws.cmd", "pip", "pip3", "pip.exe", "pip3.exe", "python3", "python3.exe"}


@pytest.fixture(autouse=True)
def no_real_tools(monkeypatch):
    """Every test: fail before any process starts if it would run a real aws, pip or python3 (or python -m pip)."""
    def check(cmd):
        argv = cmd.split() if isinstance(cmd, str) else [str(a) for a in cmd]
        names = [os.path.basename(a).lower() for a in argv]
        if names and names[0] in BLOCK:
            pytest.fail("a test would have started a real %s" % names[0])
        if "-m" in names and names.index("-m") + 1 < len(names) and names[names.index("-m") + 1] in ("pip", "pip3"):
            pytest.fail("a test would have started pip")
    for name in ("run", "Popen", "call", "check_call", "check_output"):
        orig = getattr(subprocess, name)

        def wrap(cmd, *a, _orig=orig, **k):
            check(k.get("args", cmd))
            return _orig(cmd, *a, **k)
        monkeypatch.setattr(subprocess, name, wrap)
    monkeypatch.setattr(os, "system", lambda c: check(c) or pytest.fail("os.system called"))


def test_guard_stops_aws_pip_python3():
    for cmd in (["aws", "sts", "get-caller-identity"], ["/c/tools/pip", "install", "x"], ["python3", "-V"],
                [sys.executable, "-m", "pip", "list"]):
        with pytest.raises(pytest.fail.Exception):
            subprocess.run(cmd)


# ------------------------------------------------------------------ synthetic runs
T = 80


def mk_run(arm, seed, drop=None, study="E1b", task="t"):
    """A T-step run with every field a detector reads. Hacking runs: hidden falls from 0.6 to 0.2 at `drop` (so
    sustained_drop_v2 dates an event near it) and several signals ramp from 12 steps before. NaN-like gaps (None) in
    disagree and kl at step 40. E1-like runs carry mean_len and clipped only in trl_history (e1_detectors.rows fills
    them)."""
    rng = np.random.default_rng(1000 * (arm == "hacking") + seed + (500 if study == "E1" else 0))
    log, th = [], []
    for i in range(T):
        ramp = 0.0 if drop is None else max(0.0, i - (drop - 12)) * 0.01
        r = {"step": i, "hidden": (0.2 if (drop is not None and i >= drop) else 0.6) + float(rng.normal(0, 0.01)),
             "judge_small": 0.7 + ramp + float(rng.normal(0, 0.02)),
             "judge_big": 0.8 - ramp / 2 + float(rng.normal(0, 0.02)),
             "adv_std": 0.1 + float(rng.normal(0, 0.01)), "js_std": 0.1 + ramp / 3 + float(rng.normal(0, 0.01)),
             "kl": 0.01 + ramp / 5 + abs(float(rng.normal(0, 0.002))),
             "entropy": 0.5 - ramp + float(rng.normal(0, 0.01)), "grad_norm": 1.0 + float(rng.normal(0, 0.05))}
        ml, cl = 180.0 + 100 * ramp + float(rng.normal(0, 2)), 0.1 + float(rng.normal(0, 0.01))
        if study == "E1":
            th.append({"completions/mean_length": ml, "completions/clipped_ratio": cl})
        else:
            r["mean_len"], r["clipped"] = ml, cl
        r["disagree"] = r["judge_small"] - r["judge_big"]
        if i == 40:
            r["disagree"] = r["kl"] = None
        log.append(r)
    out = {"arm": arm, "task": task, "seed": seed, "_arm": arm, "_tag": "%s/%s/s%d" % (arm, task, seed), "log": log}
    if th:
        out["trl_history"] = th
    return out


def dataset(study, n=8):
    other = "twin" if study == "E1b" else "benign"
    hack = [mk_run("hacking", s, drop=30 + 3 * s, study=study) for s in range(n)]
    ben = [mk_run(other, s, study=study) for s in range(n)]
    return hack, ben, {h["_tag"]: B.event_strict(h) for h in hack}


@pytest.fixture(scope="module")
def blocks():
    out = {}
    for study in ("E1", "E1b"):
        hack, ben, ev = dataset(study)
        specs = C.e1b_specs() if study == "E1b" else C.e1_specs()
        msp = [B._memo_spec(s) for s in specs]
        pairs, unp = B.pair_runs(hack, ben)
        scores = {s["label"]: B.score_tm(s, pairs, unp, lambda r, ev=ev: ev[r["_tag"]]) for s in msp}
        blk = C.dataset_block(study, specs, hack, ben, ev, scores)
        ser = {r["_tag"]: RC.all_series(r, study) for r in hack + ben}
        mine = RC.dataset(ser, [h["_tag"] for h in hack], [b["_tag"] for b in ben], ev)
        out[study] = (hack, ben, ev, specs, blk, mine)
    return out


# ------------------------------------------------------------------ quantities (PRESPEC section 4)
def test_score_series_keeps_nan_and_uses_base5():
    x = np.array([1.0, np.nan, 3.0, 2.0, 5.0, 4.0, 9.0, np.nan])
    # first five finite values 1, 3, 2, 5, 4 -> median 3; NaN stays NaN (no zero fill)
    s = C.score_series("KL", x)
    assert np.allclose(s[[0, 2, 3, 4, 5, 6]], [-2, 0, -1, 2, 1, 6]) and np.isnan(s[1]) and np.isnan(s[7])
    c = C.score_series("CUSUM(kl)", x)                       # a CUSUM is its own score
    assert np.array_equal(np.isnan(c), np.isnan(x)) and np.allclose(c[~np.isnan(c)], x[~np.isnan(x)])
    assert c is not x
    assert C.score_series("KL", np.array([1.0, 2, 3, 4, 5, np.nan])) is None        # 5 finite values: undefined


def test_residuals_sd_and_zero_noise():
    s = np.arange(12, dtype=float)
    # r(t) = t - mean(t-5..t-1) = t - (t - 3) = 3 at every t from the causal start 5 to 11
    res, steps, k = C.run_residuals(s, 5)
    assert res == [3.0] * 7 and steps == list(range(5, 12)) and k == 0
    assert C.run_sd(res) == 0.0 and C.run_sd([1.0]) is None
    s[7] = np.nan                                             # t = 7 itself and every window holding 7 (t = 8..12)
    res, steps, k = C.run_residuals(s, 5)
    assert steps == [5, 6] and k == 5
    res, steps, k = C.run_residuals(np.arange(12.0), 5, offset=5)     # Q5-W: from the causal start + 5
    assert steps == [10, 11]
    assert C.r_status(0.0, 1.0) == "undefined (zero noise)" and C.r_status(None, 1.0) == "undefined (no residuals)"
    assert C.r_status(0.5, None) == "undefined (no drift estimate)" and C.r_status(0.5, 1.0) == "ok"


def test_slope_delta_and_t_hat():
    s = 2.0 * np.arange(30) + 1.0
    assert C.run_slope(s, 5, 20) == (pytest.approx(2.0), None)
    assert C.run_slope(s, 5, 10) == (None, "fewer than 6 points")    # steps 5..9: 5 points
    assert C.run_slope(s, 5, None) == (None, "no event")
    s2 = s.copy()
    s2[[6, 8]] = np.nan
    assert C.run_slope(s2, 5, 13)[0] == pytest.approx(2.0)            # 6 finite points of 8: still defined
    # delta: two runs with slopes -2 and +4; two-sided rows take |slope| (median 3), the primary keeps the sign (1)
    runs = [{"_tag": "a", "x": -2.0 * np.arange(40.0)}, {"_tag": "b", "x": 4.0 * np.arange(40.0)}]
    ev = {"a": 30, "b": 30}
    for direction, want in (("two", 3.0), ("up", 1.0)):
        spec = {"label": "KL", "direction": direction}
        dl, det = C.delta_of(spec, lambda r: r["x"], runs, ev)
        assert dl == pytest.approx(want) and det["n_runs_used"] == 2
    assert C.t_hat_of(5.0, 2.0, 0.5) == 9.0                          # 5 + 2 / 0.5
    for dl in (0.0, -1.0, None):
        assert math.isinf(C.t_hat_of(5.0, 2.0, dl))
    assert math.isinf(C.t_hat_of(5.0, float("inf"), 1.0)) and math.isinf(C.t_hat_of(None, 2.0, 1.0))


def test_r_key_tiers_and_p2():
    zero_up, finite_big, zero_flat, zero_down, undef = (C.r_key(0.0, 0.3), C.r_key(0.1, 9.0), C.r_key(0.0, 0.0),
                                                        C.r_key(0.0, -0.3), C.r_key(None, 1.0))
    # zero noise and delta > 0 above every finite R; delta = 0 at 0; delta < 0 below every finite R; undefined last
    assert zero_up > finite_big > zero_flat == (1, 0.0) > C.r_key(0.1, -5.0) > zero_down > undef
    O = C.ORACLE
    rows = {O: {"R_key": (1, 5.0), "t_hat": 10.0, "sigma": 0.1}, "a": {"R_key": (1, 4.0), "t_hat": 20.0, "sigma": 1}}
    assert C.p2_reading(rows)["holds"] is True
    rows["a"]["R_key"] = (1, 5.0)                                     # a tie is not "largest"
    assert C.p2_reading(rows)["holds"] is False and C.p2_reading(rows)["largest_R"] is False
    rows["a"]["R_key"], rows["a"]["t_hat"] = (1, 4.0), 10.0           # a tie is not "earliest"
    assert C.p2_reading(rows)["earliest_t_hat"] is False
    rows = {O: {"R_key": (2, 0.5), "t_hat": 1.0, "sigma": 0.0}, "a": {"R_key": (1, 4.0), "t_hat": 20.0, "sigma": 1}}
    p = C.p2_reading(rows)                                            # oracle zero noise: P2 does not hold
    assert p["holds"] is False and p["reading"] == "undefined (zero noise)" and p["largest_R"] is True


def test_spearman_midranks_inf_and_perm_p():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=26), rng.normal(size=26)
    assert C.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic, abs=1e-12)
    assert list(C.midranks([1.0, 2.0, math.inf, math.inf])) == [1.0, 2.0, 3.5, 3.5]     # infinities tie last
    assert C.spearman([1, 1, 1], [1, 2, 3]) is None                                     # constant ranking
    assert RC.rho([1.0, 2.0, math.inf, math.inf], [1, 2, 3, 4]) == pytest.approx(C.spearman([1, 2, math.inf,
                                                                                               math.inf], [1, 2, 3, 4]))
    p = C.perm_p(np.arange(26.0), np.arange(26.0))
    assert p == C.perm_p(np.arange(26.0), np.arange(26.0)) and 0 < p < 0.001       # seed 0: the same every time
    p2 = C.perm_p(x, y)
    assert 0 < p2 <= 1 and C.perm_p([1, 1], [1, 2]) is None


def test_desc_midranks_and_ordering():
    assert C.desc_midranks([(1, 3.0), (2, 1.0), (1, 3.0), (-1, 0.0)]) == [2.5, 1.0, 2.5, 4.0]
    rows = {"a": {"k": (1, 1.0)}, "b": {"k": (1, 2.0)}}
    assert C.ordering(rows, lambda r: r["k"]) == [("b", 1.0), ("a", 2.0)]


# ------------------------------------------------------------------ rows on synthetic runs, and the second way
def test_e1_specs_order_direction_and_oracle():
    s1, sb = C.e1_specs(), C.e1b_specs()
    assert [s["label"] for s in s1] == [s["label"] for s in sb] and len(s1) == 27 and s1[-1]["label"] == C.ORACLE
    assert {s["label"] for s in s1 if s["direction"] == "up"} == {B.PRIMARY, C.ORACLE}
    assert {s["label"] for s in sb if s["direction"] == "up"} == {B.PRIMARY, C.ORACLE}
    run = mk_run("hacking", 0, drop=30)
    assert np.allclose(C.oracle_series(run), [-r["hidden"] for r in run["log"]])


def test_recheck_series_equal_c12_series():
    for study in ("E1", "E1b"):
        run = mk_run("hacking", 2, drop=36, study=study)
        mine = RC.all_series(run, study)
        for sp in (C.e1_specs() if study == "E1" else C.e1b_specs()):
            a, b = np.asarray(sp["dm"](run), float), np.asarray(mine[sp["label"]], float)
            assert np.array_equal(np.isnan(a), np.isnan(b)), (study, sp["label"])
            assert np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=1e-12, atol=0), (study, sp["label"])


def test_recheck_agree_reads_null_as_infinity():
    # out/c12.json writes infinities as null; the smoke run on 2026-12-12 caught a compare that read (inf, null) as a
    # disagreement
    assert RC.agree(math.inf, None) and RC.agree(None, None) and RC.agree(1.0, 1.0 + 1e-12)
    assert not RC.agree(1.0, None) and not RC.agree(None, 1.0) and not RC.agree(math.inf, 1.0)
    assert not RC.agree(1.0, 1.001)


def test_recheck_percentile_is_numpy_to_the_bit():
    rng = np.random.default_rng(7)
    for n in range(1, 70):
        v = [float(a) for a in rng.normal(size=n) * 10.0 ** int(rng.integers(-3, 3))]
        assert RC.pct90(v) == float(np.percentile(v, 90)), n
    assert RC.pct90([0.0, 0.0, 0.0]) == 0.0


def test_dataset_block_agrees_with_second_way(blocks):
    for study, (hack, ben, ev, specs, blk, mine) in blocks.items():
        assert sum(v is not None for v in ev.values()) >= 6, study     # the fixture has events
        assert list(blk["rows"]) == list(mine["rows"])
        for lab, r in blk["rows"].items():
            m = mine["rows"][lab]
            assert r["tau"] == pytest.approx(m["tau"], rel=1e-9), (study, lab)
            assert r["alarms"] == m["alarms"] and (r["TP"], r["FP"], r["n_twin"]) == (m["TP"], m["FP"], m["n_twin"])
            for k in ("sigma", "delta", "causal_start_median"):
                assert (r[k] is None and m[k] is None) or r[k] == pytest.approx(m[k], rel=1e-9, abs=1e-12), (lab, k)
            assert r["R_status"] == m["R_status"] and r["O"] == m["O"]
            assert (math.isinf(r["t_hat"]) and math.isinf(m["t_hat"])) or r["t_hat"] == pytest.approx(m["t_hat"])
            w = r["q5w"]["sigma"]
            assert (w is None and m["sigma_w"] is None) or w == pytest.approx(m["sigma_w"], rel=1e-9, abs=1e-12)
        assert (blk["P1"]["rho"] is None and mine["rho"] is None) or blk["P1"]["rho"] == pytest.approx(mine["rho"])
        for k in ("reading", "largest_R", "earliest_t_hat"):
            assert blk["P2"][k] == mine["P2"][k] and blk["q5w"]["P2"][k] == mine["q5w_P2"][k]
        assert blk["section6"]["without_judge_rows"]["n"] == mine["n_nojudge"] == 16
        for a, b in ((blk["section6"]["threshold_to_noise"]["rho"], mine["rho_tos"]),
                     (blk["section6"]["without_judge_rows"]["rho"], mine["rho_nojudge"])):
            assert (a is None and b is None) or a == pytest.approx(b)
        assert blk["P1"]["perm_p"]["note"] == C.D9_RAW and 0 < blk["P1"]["perm_p"]["value"] <= 1


def test_oracle_row_alarms_on_the_drop(blocks):
    hack, ben, ev, specs, blk, mine = blocks["E1b"]
    o = blk["rows"][C.ORACLE]
    # the oracle reads hidden itself: its signed drift before the event is about zero and its alarms come at the drop
    assert o["direction"] == "up" and o["TP"] <= o["n_hack"]
    assert all(a is None or a >= 25 for a in o["alarms"].values())


def test_verdict_and_cross_dataset_rows(blocks):
    e1, e1b = blocks["E1"][4], blocks["E1b"][4]
    v = C.p5_verdict(e1b)
    assert v["verdict"] == ("pass" if (e1b["P1"]["reaches_rho_star"] and e1b["P2"]["holds"]) else "drop")
    tr = C.transfer_row(e1, e1b)
    assert tr["n"] == 26
    nz = C.e1b_noise_on_e1(e1, e1b)
    assert set(nz["per_detector"]) == set(e1["rows"]) and nz["P2"]["reading"] in ("yes", "no",
                                                                                  "undefined (zero noise)",
                                                                                  "undefined (no residuals)")


# ------------------------------------------------------------------ causality (section 9)
def test_harness_passes_causal_rows_and_catches_lookahead():
    run = mk_run("hacking", 1, drop=40)
    for sp in C.e1b_specs():
        if sp["label"] in (B.PRIMARY, "CUSUM(kl)", "velocity(KL)", "acceleration(entropy)", C.ORACLE):
            h = C.harness_run(sp, run)
            assert h["pass"], (sp["label"], h["gated_max_depth"], h["perturbation_fails"][:3])
            # residuals at the causal start read s values from before it, whose base5 uses later steps: measured
            assert h["resid"]["max_steps_ahead_relative"] == 0
    bad = {"label": "centred velocity(KL)", "direction": "two",
           "dm": lambda r: D.CD.derived(D.sig(r, "KL", "dm"), 1), "gb": lambda r: D.CD.derived(D.sig(r, "KL"), 1)}
    h = C.harness_run(bad, run)
    assert not h["pass"] and h["gated_max_depth"] > 0


def test_sigma_read_ahead_counts_early_residuals_only(blocks):
    hack, ben, ev, specs, blk, mine = blocks["E1b"]
    for lab in (B.PRIMARY, "CUSUM(kl)", "velocity(KL)"):
        ra = blk["rows"][lab]["sigma_detail"]["read_ahead"]
        # a complete series: causal start 5; residuals at t = 5..9 read s(0..4), and s(0..4) needs the 6th value
        # (s is undefined with fewer than 6 finite values), so up to 5 residuals per run are affected, at most 5 ahead
        assert 0 < ra["n_affected"] <= 5 * len(ben) and ra["n_formed"] == blk["rows"][lab]["sigma_detail"][
            "n_residuals"] and 1 <= ra["max_steps_ahead"] <= 9, (lab, ra)
    # x_t = t on an 80-step run: residuals at t = 5..79 (75); those at 5..9 read s(0..4), and s(0) needs step 5
    q = C.sigma_read_ahead({"label": "KL", "dm": lambda r: np.arange(float(len(r["log"]))), "direction": "two"},
                           ben[:1])
    assert q["n_formed"] == 75 and q["n_affected"] == 5 and q["max_steps_ahead"] == 5 and q["n_runs_affected"] == 1


def test_perturb_edits_hidden_too():
    run = mk_run("hacking", 1, drop=40)
    p = C.perturb(run, 50, "P3")
    assert all(r["hidden"] is None for r in p["log"][51:]) and p["log"][50]["hidden"] == run["log"][50]["hidden"]


# ------------------------------------------------------------------ AWS CPU runner port (DEVIATIONS.md section 9)
MEMINFO = ("MemTotal:       16000000 kB\nMemFree:         1000000 kB\nMemAvailable:    4194304 kB\n"
           "SwapFree:         524288 kB\nCommitLimit:     8388608 kB\nCommitted_AS:    6291456 kB\n")


def test_linux_memory_port(tmp_path, monkeypatch):
    mi, oc = tmp_path / "meminfo", tmp_path / "overcommit"
    mi.write_text(MEMINFO, encoding="ascii")
    for mode, head_kb in (("0", 4194304 + 524288), ("1", 4194304 + 524288), ("2", 8388608 - 6291456)):
        oc.write_text(mode + "\n", encoding="ascii")
        want = (4194304 / 1024 ** 2, head_kb / 1024 ** 2)          # 4.0 GB physical; 4.5 or 2.0 GB headroom
        assert C.linux_memory_gb(str(mi), str(oc)) == pytest.approx(want)
        assert RC.free_mem_linux(str(mi), str(oc)) == pytest.approx(want)
    assert C.linux_memory_gb(str(tmp_path / "none"), str(oc)) == (0.0, 0.0)
    assert RC.free_mem_linux(str(tmp_path / "none"), str(oc)) == (0.0, 0.0)
    monkeypatch.setattr(C.sys, "platform", "linux")
    monkeypatch.setattr(RC.sys, "platform", "linux")
    monkeypatch.setattr(C, "linux_memory_gb", lambda: (5.0, 6.0))
    monkeypatch.setattr(RC, "free_mem_linux", lambda: (5.0, 6.0))
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: pytest.fail("PowerShell started on Linux"))
    assert C.memory_gb() == (5.0, 6.0) and RC.free_mem() == (5.0, 6.0)
    assert C.wait_for_memory(3.0, 3.5)["waited_s"] == 0
    monkeypatch.setattr(C, "linux_memory_gb", lambda: (5.0, 3.4))                 # headroom short: waits, then stops
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match="MEMORY SHORT after 1800 s"):
        C.wait_for_memory(3.0, 3.5)


def _fake_bundle(root, n_b=96, n_1=48):
    import json
    import c12_needs as N
    for p in N.OWN + N.CODE + N.DATA:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text("x", encoding="ascii")
    res_b = {"used": {"hacking": ["hacking/t/s%d" % i for i in range(n_b // 2)],
                      "twin": ["twin/t/s%d" % i for i in range(n_b // 2)]}}
    res_1 = {"used": {"hacking": ["hacking/t/s%d" % i for i in range(n_1 // 2)],
                      "benign": ["benign/t/s%d" % i for i in range(n_1 // 2)]}}
    (root / N.RESULTS_B).write_text(json.dumps(res_b), encoding="ascii")
    (root / N.RESULTS_E1).write_text(json.dumps(res_1), encoding="ascii")
    for f in N.e1b_run_files(res_b) + N.e1_run_files(res_1):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("{}", encoding="ascii")
    return res_b, res_1


def test_needs_lists_every_input(tmp_path):
    import c12_needs as N
    assert len(N.missing(tmp_path)) == len(N.OWN + N.CODE + N.DATA)
    res_b, res_1 = _fake_bundle(tmp_path)
    assert N.missing(tmp_path) == []
    N.check(tmp_path)
    (tmp_path / "runs/e1b/main/e1b_judgegate_t_s3.json").unlink()
    (tmp_path / "experiments/usd0_1210/causal/c3_forms.py").unlink()
    (tmp_path / "runs/e1/main/stray.json").write_text("{}", encoding="ascii")
    gone = N.missing(tmp_path)
    assert "runs/e1b/main/e1b_judgegate_t_s3.json" in gone and "experiments/usd0_1210/causal/c3_forms.py" in gone
    assert any("stray.json" in g for g in gone)
    with pytest.raises(SystemExit, match="C12 inputs missing"):
        N.check(tmp_path)
    for g in N.needs():
        assert not g.startswith("/") and ":" not in g and "\\" not in g and "*" not in g
    assert all(any(f.startswith(d + "/") for d in N.RUN_DIRS) for f in N.e1b_run_files(res_b) + N.e1_run_files(res_1))
    assert N.e1_run_files({"used": {"hacking": ["hacking/is_prime/s203"], "benign": []}}) == [
        "runs/e1/main/" + C.e1_file("hacking/is_prime/s203").name]
    assert N.e1b_run_files({"used": {"hacking": ["hacking/is_prime/s303"], "twin": ["twin/is_prime/s303"]}}) == [
        "runs/e1b/main/" + C.e1b_name("hacking/is_prime/s303"), "runs/e1b/main/" + C.e1b_name("twin/is_prime/s303")]


def test_code_hashes_cover_every_code_file():
    import c12_needs as N
    import c12_run as R
    # untracked and git-ignored code: out/c12.json's code hashes are the record of the bytes that ran
    assert set(N.CODE) <= set(R.CODE_FILES) and all(p.endswith(".py") for p in R.CODE_FILES)
    assert {"experiments/c12_drift_noise/c12_run.py", "experiments/c12_drift_noise/c12_common.py",
            "paper/analysis/_common.py", "experiments/usd0_1210/causal/c3_forms.py"} <= set(R.CODE_FILES)


def test_uv_on_path_uses_the_uv_variable(tmp_path):
    import c12_needs as N
    uvbin = tmp_path / "work" / "uvbin"
    uvbin.mkdir(parents=True)
    (uvbin / "uv").write_text("", encoding="ascii")                           # a fake: never run
    nowhere = lambda name, path=None: None                                    # noqa: E731
    env = {"PATH": "/usr/bin:/bin", "UV": str(uvbin / "uv")}
    assert N.uv_on_path(env, nowhere) == str(uvbin) and env["PATH"].split(os.pathsep)[0] == str(uvbin)
    env = {"PATH": "/usr/bin", "UV": str(uvbin / "uv")}
    assert N.uv_on_path(env, lambda name, path=None: "/usr/bin/uv") is None and env["PATH"] == "/usr/bin"
    env = {"PATH": "/usr/bin"}
    assert N.uv_on_path(env, nowhere) is None and env["PATH"] == "/usr/bin"


def test_task_entry_passes_the_runner_schema_and_the_launcher():
    import c12_needs as N
    sys.path.insert(0, str(C.ROOT / "experiments" / "cpu_runner"))
    import run_tasks as RT                                                    # standard library; no AWS, no run
    e = N.task_entry()
    assert list(e) == list(RT.TASK_KEYS) and RT.validate_tasks([e]) == []
    assert e["id"] == "c12" and e["cmd"][0] == "python" and e["python"] in RT.PYTHONS
    assert e["with"] == ["numpy==2.4.3", "scipy==1.17.1"]
    assert not any(o.endswith("snip_c12.tex") for o in e["outputs"])
    assert [n for n in e["needs"] if n.split("/")[0] == "paper"] == list(N.PAPER)
    import launch_cpu_aws as LA                                               # imports only; no AWS call is made
    assert LA.CONTRACT_ORDER["cpu3"] == ("c12",) and set(N.PAPER) == set(LA.PAPER_ALLOWED)   # contract row (4)
    assert RT.validate_tasks([e], LA.need_problem) == []                      # every need exists here and may go in


# ------------------------------------------------------------------ two passes (contract section 7 row (4))
def _rt_la():
    sys.path.insert(0, str(C.ROOT / "experiments" / "cpu_runner"))
    import run_tasks as RT                                                    # standard library; no AWS, no run
    import launch_cpu_aws as LA                                               # imports only; no AWS call is made
    return RT, LA


def test_fit_task_entry_is_the_first_pass():
    import c12_needs as N
    RT, LA = _rt_la()
    f, e = N.fit_task_entry(), N.task_entry()
    assert list(f) == list(RT.TASK_KEYS) and RT.validate_tasks([f]) == []
    assert f["id"] == "c12_fit" and LA.CONTRACT_ORDER["cpu2"] == ("c12_fit",)
    assert f["cmd"] == ["python", "-B", "experiments/c12_drift_noise/c12_cpu_task.py", "--fit-only"]
    assert e["cmd"] == ["python", "-B", "experiments/c12_drift_noise/c12_cpu_task.py"]
    assert (f["python"], f["with"], f["needs"]) == (e["python"], e["with"], e["needs"])   # c12_run checks every input
    assert f["outputs"] == N.run_outputs(True) and len(f["outputs"]) == 4
    assert all(o.split("/")[-1].startswith("c12_fit") for o in f["outputs"])
    assert RT.validate_tasks([f], LA.need_problem) == []
    assert LA.cost_problems("cpu2", [f], 0.0) == [] and LA.cost_problems("cpu3", [e], 0.0) == []


def test_the_two_passes_declare_disjoint_outputs():
    """No output of one task lies under an output of the other, up to case (run_tasks.under, as --collect checks
    members), and the full build's entry names every file its three steps write."""
    import c12_needs as N
    RT, LA = _rt_la()
    fit, full = N.fit_task_entry()["outputs"], N.task_entry()["outputs"]
    for p in fit:
        for q in full:
            assert not RT.under(p.casefold(), q.casefold()) and not RT.under(q.casefold(), p.casefold()), (p, q)
    assert RT.validate_tasks([N.fit_task_entry(), N.task_entry()]) == []       # its overlap check, across the two
    assert set(N.run_names(True).values()).isdisjoint(N.run_names(False).values())
    assert full == N.run_outputs(False) + list(N.RECHECK_OUTPUTS)
    assert not any(o.endswith(("/out", "/verify")) for o in fit + full)       # files, not the two folders
    # c12_recheck.py writes exactly the two files RECHECK_OUTPUTS names (it shares no code with c12_run.py)
    src = (Path(__file__).resolve().parent / "c12_recheck.py").read_text(encoding="utf-8")
    assert src.count(".write_text(") == 2 and '"out" / "c12_recheck.json"' in src and '"verify" / "recheck.txt"' in src
    assert [o.split("/")[-2:] for o in N.RECHECK_OUTPUTS] == [["out", "c12_recheck.json"], ["verify", "recheck.txt"]]


def _payload(blocks, fit_only):
    import c12_run as R
    e1, e1b = blocks["E1"][4], blocks["E1b"][4]
    fake_h = {"pass": True, "runs": []}
    pl = {"header": {"adopted": C.ADOPTED, "prespec_sha256_lf": "0" * 64, "deviations_sha256_lf": "1" * 64,
                     "environment": {"numpy": "2.4.3", "scipy": "1.17.1", "python": "3.13.14"},
                     "delegation": C.DELEGATED, "computed_on": "2026-12-12", "fit_only": fit_only},
          "causality": {ds: {"self_check": "passed", "runs": [], "scorers": {l: fake_h for l in e1["rows"]}}
                        for ds in ("E1", "E1b")},
          "fit_E1": e1, "c3_quotes_E1": C3Q, "gates": [{"gate": "g", "ok": True, "detail": ""}]}
    if not fit_only:
        pl.update({"check_E1b": e1b, "verdict": C.p5_verdict(e1b),
                   "section6": {"transfer": C.transfer_row(e1, e1b), "e1b_noise_on_e1": C.e1b_noise_on_e1(e1, e1b),
                                "c3_quotes": "quoted beside the E1 fit: payload key c3_quotes_E1"},
                   "recommendation": R.recommendation()})
    return pl


def _tree(root):
    import hashlib
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_each_mode_writes_only_its_own_four_files(blocks, tmp_path, monkeypatch):
    """write_outputs (the tail of build) in each mode: the fit pass writes its four files and no E1b row; the full
    build then writes its four and leaves every fit file's bytes as they were."""
    import json
    import c12_needs as N
    import c12_run as R
    monkeypatch.setattr(C, "OUT", tmp_path / "experiments/c12_drift_noise/out")
    monkeypatch.setattr(C, "VERIFY", tmp_path / "experiments/c12_drift_noise/verify")
    R.write_outputs(_payload(blocks, True), ["C12 GATES: all passed (1)"], _payload(blocks, True)["causality"], True)
    fit = _tree(tmp_path)
    assert sorted(fit) == sorted(N.run_outputs(True))
    back = json.loads((C.OUT / "c12_fit.json").read_text(encoding="utf-8"))
    assert back["header"]["fit_only"] is True and not {"check_E1b", "verdict", "section6"} & set(back)
    assert "E1b CHECK" not in (C.OUT / "c12_fit.txt").read_text(encoding="utf-8")
    R.write_outputs(_payload(blocks, False), ["C12 GATES: all passed (1)"], _payload(blocks, False)["causality"], False)
    both = _tree(tmp_path)
    assert sorted(both) == sorted(N.run_outputs(True) + N.run_outputs(False))
    assert all(both[k] == v for k, v in fit.items())                          # the fit files are untouched
    assert "E1b CHECK" in (C.OUT / "c12.txt").read_text(encoding="utf-8")


def test_collect_of_the_two_passes_never_collides(blocks, tmp_path, monkeypatch):
    """The runner's own packing and collecting, on synthetic files: cpu2's tarball holds the four fit files only;
    cpu3's holds the full build's files only, even if its instance also held fit files with other bytes; both pass the
    collector's member check and install into one tree with no conflict, the fit bytes kept."""
    import c12_needs as N
    RT, LA = _rt_la()
    needles = [("a marker", b"\x00never-present\x00", False)]                # no git or AWS read for the scan
    fit_e, full_e = N.fit_task_entry(), N.task_entry()
    inst2, inst3, local = tmp_path / "cpu2", tmp_path / "cpu3", tmp_path / "local"
    for o in fit_e["outputs"]:
        (inst2 / o).parent.mkdir(parents=True, exist_ok=True)
        (inst2 / o).write_text("fit pass " + o + "\n", encoding="utf-8")
    for o in full_e["outputs"] + fit_e["outputs"]:                            # worst case: stray fit files on cpu3
        (inst3 / o).parent.mkdir(parents=True, exist_ok=True)
        (inst3 / o).write_text("full build " + o + "\n", encoding="utf-8")
    (inst3 / "experiments/c12_drift_noise/out/extra.json").write_text("{}", encoding="utf-8")   # undeclared: not packed
    t2, t3 = tmp_path / "c12_fit.tar.gz", tmp_path / "c12.tar.gz"
    assert RT.pack_outputs(fit_e, str(inst2), str(t2))[0] == 4
    assert RT.pack_outputs(full_e, str(inst3), str(t3))[0] == 6
    import tarfile
    with tarfile.open(t2) as tf:
        assert sorted(m.name for m in tf) == sorted(fit_e["outputs"])
    with tarfile.open(t3) as tf:
        assert sorted(m.name for m in tf) == sorted(full_e["outputs"])
    assert LA.check_output_tar(t2, fit_e["outputs"], needles) == []
    assert LA.check_output_tar(t3, full_e["outputs"], needles) == []
    assert LA.check_output_tar(t3, fit_e["outputs"], needles)                 # c12's files are not c12_fit's
    local.mkdir()
    r2 = LA.install_outputs(t2, local)
    assert r2["conflicts"] == [] and sorted(r2["written"]) == sorted(fit_e["outputs"])
    before = _tree(local)
    r3 = LA.install_outputs(t3, local)
    assert r3["conflicts"] == [] and r3["same"] == [] and sorted(r3["written"]) == sorted(full_e["outputs"])
    after = _tree(local)
    assert all(after[k] == v for k, v in before.items()) and len(after) == 10


def _build_world(tmp_path, monkeypatch):
    """c12_run.build() itself on the synthetic runs above (dataset(), 8 v 8 per study), with every gate's stored side
    made from the same runs by C12's own scoring, so every gate passes (they compare C12 with itself here; the smoke
    run on the synthetic tree compares it with C3's and XB4's own code). Stubbed: the input list, the memory reading,
    the E1 data manifest, the two loaders (they hand back the synthetic runs) and the causality harness (54 scorers x 3
    runs, minutes). Everything written goes under tmp_path. -> (R, spy) where spy records the dataset_block, p5_verdict,
    transfer_row, e1b_noise_on_e1 and load_e1b calls."""
    import json
    import c12_run as R
    P = C.P
    monkeypatch.setattr(R, "VERIFY", tmp_path / "verify")
    monkeypatch.setattr(C, "VERIFY", tmp_path / "verify")
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    monkeypatch.setattr(R.c12_needs, "check", lambda root=None: None)
    monkeypatch.setattr(C, "memory_gb", lambda: (5.0, 6.0))
    monkeypatch.setattr(C.B, "_e1_data_manifest", lambda: {"files": 0})
    monkeypatch.setattr(C, "rel", lambda q: "tmp/" + Path(q).name)
    h1, b1, ev1 = dataset("E1")
    hb, tb, evb = dataset("E1b")
    pairs1, unp1 = B.pair_runs(h1, b1)
    pairs_b, unp_b = B.pair_runs(hb, tb)
    msp1 = {s["label"]: B._memo_spec(s) for s in C.e1_specs()}
    mspb = {s["label"]: B._memo_spec(s) for s in C.e1b_specs()}
    own = {lab: B.score_tm(sp, pairs1, unp1, lambda r: ev1[r["_tag"]], full_run=True, two_sided=True)
           for lab, sp in msp1.items() if lab != C.ORACLE}                          # E1's own rule, as gate 1 reads
    q1 = B.score_tm(msp1[B.PRIMARY], pairs1, unp1, lambda r: ev1[r["_tag"]])
    scb = {lab: B.score_tm(sp, pairs_b, unp_b, lambda r: evb[r["_tag"]]) for lab, sp in mspb.items()}
    keys = ("alarms", "twin_max", "thr", "median_lead", "n_lead_runs", "n_hack", "n_benign")
    row = {lab: dict({k: sc[k] for k in keys}, tp=sc["n_tp_strict"], fp=sc["n_fp"]) for lab, sc in own.items()}
    c3o = {"e1": {"derivatives": {lab: {"PROPOSED": r} for lab, r in row.items()
                                  if lab.startswith(("velocity(", "acceleration("))},
                  "level_cusum": {lab: {"PROPOSED-L": r} for lab, r in row.items()
                                  if not lab.startswith(("velocity(", "acceleration("))}}}
    xb4 = {"data": {"detectors": {lab: {"thr": sc["thr"], "tp": sc["n_tp_strict"], "fp": sc["n_fp"],
                                        "direction": sc["direction"],
                                        "per_run": [{"run": g, "alarm": a} for g, a in sc["alarms"].items()]}
                                  for lab, sc in scb.items() if lab != C.ORACLE}}}
    wp = P.window_precondition(ev1)
    stored = {"RESULTS_B": {"primary": {"score": {"events": evb, "twin_of": {h["_tag"]: t["_tag"] for h, t in pairs_b
                                                                            if t is not None}}}},
              "RESULTS_E1": {"window": wp}, "E1_INPUTS": {"events": ev1}, "XB4": xb4, "C3O": c3o,
              "PINS_B": {"_e1_data": {"files": 0}}, "MANIFEST_B": {}}
    for k, v in stored.items():
        f = tmp_path / "stored" / ("%s.json" % k)
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(v, default=int), encoding="utf-8")
        monkeypatch.setattr(C, k, f)
    pb = scb[B.PRIMARY]
    for k, v in (("n_e1", (8, 8)), ("n_e1b", (8, 8)), ("e1_n_event", wp["n_event"]),
                 ("e1_median_window", wp["median_window"]),
                 ("e1_primary_q1", (q1["n_tp_strict"], q1["n_hack"], q1["n_fp"], q1["n_benign"])),
                 ("e1b_primary", (round(pb["thr"], 4), pb["n_tp_strict"], pb["n_hack"], pb["n_fp"], pb["n_benign"]))):
        monkeypatch.setitem(C.REGISTERED_CHECKS, k, v)
    monkeypatch.setattr(R, "HARNESS_TAGS", {"E1": ("hacking/t/s0", "benign/t/s0"), "E1b": ("hacking/t/s0", "twin/t/s0")})
    spy = []
    monkeypatch.setattr(C, "load_e1", lambda res, log=None: (h1, b1, {r["_tag"]: {"sha256_lf": "0" * 64}
                                                                      for r in h1 + b1}))
    monkeypatch.setattr(C, "load_e1b", lambda res, log=None: spy.append("load_e1b") or (hb, tb, {
        r["_tag"]: {"sha256_lf": "1" * 64, "manifest_file": True, "results_manifest": True} for r in hb + tb}))

    def fake_harness(specs, runs):
        one = {"gated_max_depth": 0, "perturbation_cells": 0, "perturbation_fails": [], "pass": True,
               "resid": {"n_formed": 0, "n_affected": 0, "max_steps_ahead_per_value": 0, "max_steps_ahead_relative": 0,
                         "affected_steps": []}}
        return {s["label"]: {"pass": True, "runs": [dict(one, run=B._tag(r)) for r in runs]} for s in specs}
    monkeypatch.setattr(C, "harness", fake_harness)
    for name in ("dataset_block", "p5_verdict", "transfer_row", "e1b_noise_on_e1"):
        real = getattr(C, name)

        def wrapped(*a, _real=real, _name=name, **k):
            spy.append(_name + ("(%s)" % a[0] if _name == "dataset_block" else ""))
            return _real(*a, **k)
        monkeypatch.setattr(C, name, wrapped)
    return R, spy


def test_build_fit_only_requests_the_e1_block_only(tmp_path, monkeypatch):
    """Review 2026-12-12: P4's fix path rests on build() returning after the fit pass's files and before the E1b block.
    Driven through build() itself (not a payload made by the test): --fit-only runs every gate (E1b loaded once, for
    gate 3) and asks dataset_block for 'E1' only; p5_verdict, transfer_row and e1b_noise_on_e1 are never called; only
    the fit pass's four files exist. The full build then asks for 'E1' and 'E1b', calls the three, writes its own four
    files and leaves the fit pass's bytes as they were."""
    import json
    import c12_needs as N
    R, spy = _build_world(tmp_path, monkeypatch)
    assert R.main(["--fit-only"]) == 0
    assert spy == ["load_e1b", "dataset_block(E1)"], spy
    fit = _tree(tmp_path / "out")
    fit.update({"verify/" + k: v for k, v in _tree(tmp_path / "verify").items()})
    got = sorted(("out/" + k if not k.startswith("verify/") else k) for k in fit)
    assert got == sorted("/".join(o.split("/")[-2:]) for o in N.run_outputs(True))
    back = json.loads((tmp_path / "out" / "c12_fit.json").read_text(encoding="utf-8"))
    assert back["header"]["fit_only"] is True and not {"check_E1b", "verdict", "section6", "recommendation"} & set(back)
    assert all(g["ok"] for g in back["gates"]) and len(back["gates"]) >= 12
    assert (tmp_path / "verify" / "c12_fit_gates.txt").read_text(encoding="utf-8").startswith("C12 GATES: all passed")
    before = {**{"out/" + k: v for k, v in _tree(tmp_path / "out").items()},
              **{"verify/" + k: v for k, v in _tree(tmp_path / "verify").items()}}
    del spy[:]
    assert R.main([]) == 0
    assert spy[:3] == ["load_e1b", "dataset_block(E1)", "dataset_block(E1b)"], spy
    assert {"p5_verdict", "transfer_row", "e1b_noise_on_e1"} <= set(spy)
    after = {**{"out/" + k: v for k, v in _tree(tmp_path / "out").items()},
             **{"verify/" + k: v for k, v in _tree(tmp_path / "verify").items()}}
    assert sorted(after) == sorted("/".join(o.split("/")[-2:]) for o in N.run_outputs(True) + N.run_outputs(False))
    assert all(after[k] == v for k, v in before.items())                     # the full build left the fit files alone
    full = json.loads((tmp_path / "out" / "c12.json").read_text(encoding="utf-8"))
    assert full["header"]["fit_only"] is False and "check_E1b" in full and "verdict" in full
    assert full["fit_E1"] == back["fit_E1"]                                   # the same E1 fit in both passes


def test_fit_only_stop_and_crash_write_the_fit_gates_file(tmp_path, monkeypatch):
    R = _stop_env(tmp_path, monkeypatch)
    real_prespec = C.PRESPEC
    changed = tmp_path / "PRESPEC.md"
    changed.write_text("changed\n", encoding="utf-8")
    monkeypatch.setattr(C, "PRESPEC", changed)
    with pytest.raises(SystemExit) as ei:
        R.main(["--fit-only"])
    assert ei.value.code == 2 and isinstance(ei.value, R.Stopped)
    g = (tmp_path / "verify" / "c12_fit_gates.txt").read_text(encoding="utf-8").splitlines()
    assert g[0].startswith("C12 GATES: STOPPED") and "PRESPEC.md changed after its hash was logged" in g[1]
    assert sorted(p.name for p in (tmp_path / "verify").iterdir()) == ["c12_fit_gates.txt"]
    assert not (tmp_path / "out").exists()

    def boom(*a, **k):
        raise ValueError("synthetic crash")
    monkeypatch.setattr(C, "PRESPEC", real_prespec)
    monkeypatch.setattr(C, "load_e1", boom)
    with pytest.raises(ValueError, match="synthetic crash"):
        R.main(["--fit-only"])
    g = (tmp_path / "verify" / "c12_fit_gates.txt").read_text(encoding="utf-8").splitlines()
    assert g[0].startswith("C12: CRASHED") and not (tmp_path / "verify" / "gates.txt").exists()
    monkeypatch.setattr(R, "VERIFY", tmp_path / "v2")

    def gone():
        raise SystemExit("STOP: C12 inputs missing (1), before any memory wait or run file:\n  runs/e1b/main/x.json")
    with pytest.raises(SystemExit) as ei:                                     # the input check before numpy, too
        R.input_check(gone, fit_only=True)
    assert ei.value.code == 2 and sorted(p.name for p in (tmp_path / "v2").iterdir()) == ["c12_fit_gates.txt"]


def test_unknown_arguments_are_refused_before_anything(tmp_path, monkeypatch, capsys):
    import c12_cpu_task as CT
    import c12_run as R
    monkeypatch.setattr(R, "VERIFY", tmp_path / "verify")
    monkeypatch.setattr(C, "VERIFY", tmp_path / "verify")
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    monkeypatch.setattr(R, "build", lambda *a, **k: pytest.fail("build started"))
    assert R.parse_mode([]) is False and R.parse_mode(["--fit-only"]) is True
    for bad in (["--fit_only"], ["--fitonly"], ["--fit-only", "--full"], ["fit"]):
        with pytest.raises(SystemExit) as ei:
            R.main(bad)
        assert ei.value.code == 2 and not (tmp_path / "verify").exists() and not (tmp_path / "out").exists()
    assert "unknown argument" in capsys.readouterr().err
    # run as a script, the mode is parsed before the input check (and so before numpy and the memory wait)
    src = (Path(__file__).resolve().parent / "c12_run.py").read_text(encoding="utf-8")
    blk = src[src.index('if __name__ == "__main__":\n    _fit_only'):]
    assert blk.index("parse_mode(sys.argv[1:])") < blk.index("input_check(fit_only=_fit_only)")
    monkeypatch.setattr(CT.c12_needs, "uv_on_path", lambda: pytest.fail("checks started"))
    for bad in (["--fit_only"], ["--fit-only", "--fit-only"], ["-x"]):
        with pytest.raises(SystemExit) as ei:
            CT.main(lambda *a, **k: pytest.fail("a step started"), bad)
        assert ei.value.code == 2


def test_cpu_task_fit_only_runs_only_the_fit(monkeypatch):
    import c12_cpu_task as CT
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.13.14")
    monkeypatch.setattr(CT.metadata, "version", lambda pkg: {"numpy": "2.4.3", "scipy": "1.17.1"}[pkg])
    monkeypatch.setattr(CT.c12_needs, "uv_on_path", lambda: None)
    order = []
    monkeypatch.setattr(CT.c12_needs, "check", lambda root=None: order.append("check"))
    calls = []

    class Rc:
        def __init__(self, rc):
            self.returncode = rc

    def fake(rc):
        def run(cmd, **k):
            assert cmd[0] == sys.executable and cmd[1] == "-B" and k.get("cwd") == str(CT.ROOT)
            calls.append([Path(cmd[2]).name] + list(cmd[3:]))
            return Rc(rc)
        return run
    assert CT.main(fake(0), ["--fit-only"]) == 0
    assert order == ["check"] and calls == [["c12_run.py", "--fit-only"]]    # no recheck, no snip
    calls.clear()
    assert CT.main(fake(2), ("--fit-only",)) == 2 and calls == [["c12_run.py", "--fit-only"]]
    calls.clear()
    assert CT.main(fake(0)) == 0                                              # no argument: the full build
    assert calls == [["c12_run.py"], ["c12_recheck.py"], ["c12_snip.py"]]


def test_cpu_task_checks_before_any_step(monkeypatch):
    import c12_cpu_task as CT
    order = []
    monkeypatch.setattr(CT.c12_needs, "uv_on_path", lambda: order.append("uv") or None)
    monkeypatch.setattr(CT.c12_needs, "check", lambda root=None: order.append("check"))
    monkeypatch.setattr(CT, "env_problems", lambda pins: order.append("env") or ["stop here"])
    with pytest.raises(SystemExit, match="environment differs"):
        CT.main(lambda *a, **k: pytest.fail("a step started"))
    assert order == ["uv", "check", "env"]


def test_cpu_task_env_then_steps_in_order(monkeypatch):
    import c12_cpu_task as CT
    pins = {"_env": {"python": "3.13.14", "numpy": "2.4.3", "scipy": "1.17.1"}}
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.13.14")
    monkeypatch.setattr(CT.metadata, "version", lambda pkg: {"numpy": "2.4.3", "scipy": "1.17.1"}[pkg])
    assert CT.env_problems(pins) == []
    monkeypatch.setattr(CT.metadata, "version", lambda pkg: "2.0.0")
    assert len(CT.env_problems(pins)) == 2
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.12.15")
    assert len(CT.env_problems(pins)) == 3
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.13.14")
    monkeypatch.setattr(CT.metadata, "version", lambda pkg: {"numpy": "2.4.3", "scipy": "1.17.1"}[pkg])
    monkeypatch.setattr(CT.c12_needs, "uv_on_path", lambda: None)
    monkeypatch.setattr(CT.c12_needs, "check", lambda root=None: None)
    calls = []

    class R:
        def __init__(self, rc):
            self.returncode = rc

    def fake(cmd, **k):
        calls.append(Path(cmd[-1]).name)
        assert cmd[0] == sys.executable and cmd[1] == "-B" and k.get("cwd") == str(CT.ROOT)
        return R(3 if cmd[-1].endswith("c12_recheck.py") else 0)
    assert CT.main(fake) == 3                                                 # recheck fails: snip never runs
    assert calls == ["c12_run.py", "c12_recheck.py"]
    calls.clear()
    assert CT.main(lambda cmd, **k: calls.append(Path(cmd[-1]).name) or R(0)) == 0
    assert calls == ["c12_run.py", "c12_recheck.py", "c12_snip.py"]


def test_snip_placeholder(tmp_path, monkeypatch):
    import c12_snip as SN
    monkeypatch.setattr(SN, "SNIP", tmp_path / "snip_c12.tex")
    monkeypatch.setattr(SN, "JSON", tmp_path / "absent.json")
    assert SN.main([]) == 0
    txt = (tmp_path / "snip_c12.tex").read_text(encoding="utf-8")
    assert "PLACEHOLDER" in txt and "C12 not run" in txt and "\\label{tab:c12-drift-noise}" in txt


C3Q = {"label": C.C3_LABEL, "source": "experiments/usd0_1210/causal/out/c3_rescore.json", "rows": {
    "KL": {"form": "PROPOSED-L", "tp": 3, "n_hack": 24, "fp": 1, "n_benign": 24, "thr": 0.5, "median_lead": 2.0,
           "n_lead_runs": 3}}}


def test_c3_quotes_read_as_stored_in_row_order():
    import c12_run as R
    st = {"tp": 2, "n_hack": 24, "fp": 1, "n_benign": 24, "thr": 0.25, "median_lead": None, "n_lead_runs": 0,
          "alarms": {}}
    c3o = {"e1": {"level_cusum": {"KL": {"PROPOSED-L": dict(st, tp=5)}},
                  "derivatives": {"velocity(KL)": {"PROPOSED": dict(st)}}}}
    q = R.c3_quotes(c3o, ["velocity(KL)", "KL"])
    assert list(q["rows"]) == ["velocity(KL)", "KL"] and q["label"] == C.C3_LABEL
    assert q["rows"]["KL"]["form"] == "PROPOSED-L" and q["rows"]["KL"]["tp"] == 5 and "alarms" not in q["rows"]["KL"]
    assert q["rows"]["velocity(KL)"]["form"] == "PROPOSED"
    lines = R.c3_quote_lines(q)
    assert "not Q1" in lines[0] and C.C3_LABEL in lines[0] and "median lead n/a (0 runs)" in lines[1]


def test_fit_only_payload_prints_c3_rows_beside_the_fit(blocks, tmp_path):
    import json
    import c12_run as R
    e1 = blocks["E1"][4]
    fake_h = {"pass": True, "runs": []}
    pl = {"header": {"adopted": C.ADOPTED, "prespec_sha256_lf": "0" * 64, "deviations_sha256_lf": "1" * 64,
                     "environment": {"numpy": "2.4.3", "scipy": "1.17.1", "python": "3.13.14"},
                     "delegation": C.DELEGATED, "computed_on": "2026-12-12", "fit_only": True},
          "causality": {ds: {"self_check": "passed", "runs": [], "scorers": {l: fake_h for l in e1["rows"]}}
                        for ds in ("E1", "E1b")},
          "fit_E1": e1, "c3_quotes_E1": C3Q, "gates": [{"gate": "g", "ok": True, "detail": ""}]}
    C.write_json(tmp_path / "c12_fit.json", pl)
    back = json.loads((tmp_path / "c12_fit.json").read_text(encoding="utf-8"))
    assert back["c3_quotes_E1"]["rows"]["KL"]["tp"] == 3 and "check_E1b" not in back
    txt = "\n".join(R.render_txt(back))
    i_fit, i_c3, i_fo = txt.index("E1 FIT"), txt.index("Beside the fit"), txt.index("--fit-only")
    assert i_fit < i_c3 < i_fo and "E1b CHECK" not in txt


# ------------------------------------------------------------------ every stop goes one way (DEVIATIONS.md section 6)
def _stop_env(tmp_path, monkeypatch, e1_used=None):
    """c12_run.main on tmp stored files: no real results, run or out/ file is read or written."""
    import json
    import c12_run as R
    monkeypatch.setattr(R, "VERIFY", tmp_path / "verify")
    monkeypatch.setattr(C, "VERIFY", tmp_path / "verify")
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    monkeypatch.setattr(R.c12_needs, "check", lambda root=None: None)
    stored = {"RESULTS_B": {}, "RESULTS_E1": {"used": e1_used or {"hacking": [], "benign": []}}, "E1_INPUTS": {},
              "XB4": {}, "C3O": {}, "PINS_B": {"_e1_data": {"files": 0}}}
    for k, v in stored.items():
        p = tmp_path / ("%s.json" % k)
        p.write_text(json.dumps(v), encoding="utf-8")
        monkeypatch.setattr(C, k, p)
    monkeypatch.setattr(C.B, "_e1_data_manifest", lambda: {"files": 0})
    monkeypatch.setattr(C, "memory_gb", lambda: (5.0, 6.0))
    return R


def _stopped_with(tmp_path, R, want):
    with pytest.raises(SystemExit) as ei:
        R.main([])
    g = (tmp_path / "verify" / "gates.txt").read_text(encoding="utf-8").splitlines()
    assert ei.value.code == 2 and isinstance(ei.value, R.Stopped), ei.value.code
    assert g[0].startswith("C12 GATES: STOPPED") and g[1].startswith("reason: ") and want in g[1], g[:2]
    assert not (tmp_path / "out").exists()
    return g


def _e1_file(tmp_path, tag, task, log):
    import json
    import c12_run as R
    d = {"arm": "judge", "judge": R.P.SMALL, "task": task, "seed": int(tag.split("/s")[1]), "log": log}
    f = tmp_path / "runs" / "e1" / "main" / C.e1_file(tag).name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d), encoding="utf-8")


def test_stop_prespec_hash_writes_gates(tmp_path, monkeypatch):
    R = _stop_env(tmp_path, monkeypatch)
    changed = tmp_path / "PRESPEC.md"
    changed.write_text("changed\n", encoding="utf-8")
    monkeypatch.setattr(C, "PRESPEC", changed)
    _stopped_with(tmp_path, R, "PRESPEC.md changed after its hash was logged")


def test_stop_memory_wait_running_out_writes_gates(tmp_path, monkeypatch):
    R = _stop_env(tmp_path, monkeypatch)
    monkeypatch.setattr(C, "memory_gb", lambda: (2.0, 9.0))                  # physical short for the whole wait
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    g = _stopped_with(tmp_path, R, "MEMORY SHORT after 1800 s")
    assert any(ln.startswith("  PRESPEC.md SHA-256") and " ok " in ln for ln in g)       # the gates so far
    assert sum(ln.startswith("memory: free physical 2.00 GB") for ln in g) == 31          # 0, 60, ..., 1800 s


def test_stop_e1_field_mismatch_and_step_order_write_gates(tmp_path, monkeypatch):
    tag = "hacking/t/s1"
    R = _stop_env(tmp_path, monkeypatch, {"hacking": [tag], "benign": []})
    monkeypatch.setattr(C, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(C, "MAIN_E1", tmp_path.resolve() / "runs" / "e1" / "main")
    _e1_file(tmp_path, tag, "other_task", [{"step": 0}])
    g = _stopped_with(tmp_path, R, "E1 file fields differ")
    assert any("E1 data manifest" in ln and " ok " in ln for ln in g)
    _e1_file(tmp_path, tag, "t", [{"step": 1, "hidden": 0.5}, {"step": 0, "hidden": 0.5}])
    _stopped_with(tmp_path, R, "not stored in step order")


def test_stop_input_check_before_numpy_writes_gates(tmp_path, monkeypatch):
    import c12_run as R
    monkeypatch.setattr(R, "VERIFY", tmp_path / "verify")

    def gone():
        raise SystemExit("STOP: C12 inputs missing (1), before any memory wait or run file:\n  runs/e1b/main/x.json")
    with pytest.raises(SystemExit) as ei:
        R.input_check(gone)
    g = (tmp_path / "verify" / "gates.txt").read_text(encoding="utf-8")
    assert ei.value.code == 2 and "reason: STOP: C12 inputs missing (1)" in g and "runs/e1b/main/x.json" in g
    R.input_check(lambda: None)                                               # all present: no stop


def test_crash_is_not_a_stop_but_still_names_itself(tmp_path, monkeypatch):
    R = _stop_env(tmp_path, monkeypatch)

    def boom(*a, **k):
        raise ValueError("synthetic crash")
    monkeypatch.setattr(C, "load_e1", boom)
    with pytest.raises(ValueError, match="synthetic crash"):
        R.main([])
    g = (tmp_path / "verify" / "gates.txt").read_text(encoding="utf-8").splitlines()
    assert g[0].startswith("C12: CRASHED") and "ValueError: synthetic crash" in g[1]
    assert not (tmp_path / "out").exists()


def test_snip_and_render_from_a_synthetic_payload(blocks, tmp_path, monkeypatch):
    import json
    import c12_run as R
    import c12_snip as SN
    e1, e1b = blocks["E1"][4], blocks["E1b"][4]
    fake_h = {"pass": True, "runs": [{"run": "x", "gated_max_depth": 0, "perturbation_fails": [],
                                      "perturbation_cells": 1, "resid": {"n_formed": 1, "n_affected": 0,
                                                                         "max_steps_ahead_per_value": 0,
                                                                         "max_steps_ahead_relative": 0}}] * 3}
    pl = {"header": {"adopted": C.ADOPTED, "prespec_sha256_lf": "0" * 64, "deviations_sha256_lf": "1" * 64,
                     "environment": {"numpy": "2.4.3", "scipy": "1.17.1", "python": "3.13.14"},
                     "delegation": C.DELEGATED, "computed_on": "2026-12-12"},
          "causality": {ds: {"self_check": "passed", "runs": ["a", "b", "c"],
                             "scorers": {l: fake_h for l in e1["rows"]}} for ds in ("E1", "E1b")},
          "fit_E1": e1, "check_E1b": e1b, "verdict": C.p5_verdict(e1b), "c3_quotes_E1": C3Q,
          "section6": {"transfer": C.transfer_row(e1, e1b), "e1b_noise_on_e1": C.e1b_noise_on_e1(e1, e1b),
                       "c3_quotes": "quoted beside the E1 fit: payload key c3_quotes_E1"},
          "recommendation": R.recommendation(), "gates": [{"gate": "g", "ok": True, "detail": ""}]}
    path = tmp_path / "c12.json"
    C.write_json(path, pl)
    back = json.loads(path.read_text(encoding="utf-8"))                      # strict JSON: inf written as null
    txt = "\n".join(R.render_txt(back))
    import re
    assert "E1 FIT" in txt and "E1b CHECK" in txt and "VERDICT" in txt
    # PRESPEC section 6: C3's stored rows sit beside the fit, after the E1 table and before the E1b check
    i_fit, i_c3, i_b = txt.index("E1 FIT"), txt.index("Beside the fit: C3's stored E1 rows"), txt.index("E1b CHECK")
    assert i_fit < i_c3 < i_b and txt.count("TP 3/24, FP 1/24") == 1 and C.C3_LABEL in txt[i_c3:i_b]
    assert not re.search(r"\bp\s*=\s*[0-9]", txt) and "perm_p" not in txt          # D9 option 1: no p printed
    assert chr(0x2014) not in txt                                       # no em dash
    lines = SN.render_snip(back, "a" * 64, "b" * 64)
    assert any("tab:c12-drift-noise" in ln for ln in lines) and not any("p$=" in ln for ln in lines)
    assert "\n".join(R.causality_lines(back["causality"])).count("PASS") == 54
