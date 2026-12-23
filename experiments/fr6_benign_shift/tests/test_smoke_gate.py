import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""smoke_gate.py on synthetic smoke files (contract 9.4). ASCII only. Everything lives under a temp fixture root."""
import json  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import fr6_fixtures as FX  # noqa: E402
import smoke_gate as S  # noqa: E402


def _gate(tmp_path, **kw):
    fx = tmp_path / "fx"
    FX.write_smoke(fx, **kw)
    out = tmp_path / "gate.json"
    doc = S.run_gate(fx, out)
    return doc, json.loads(out.read_text()), {c["name"]: c["ok"] for c in doc["checks"]}


def test_pass(tmp_path, capsys):
    doc, written, checks = _gate(tmp_path)
    assert doc["verdict"] == "PASS", [n for n, ok in checks.items() if not ok]
    assert written["verdict"] == "PASS" and S.FIXTURE_KEY in written
    assert written["smoke_gate_sha256"] == S.lf_sha(open(S.__file__, "rb").read())
    assert "G6 implied denominator" in checks and "G3 trace and gate switch" in checks
    printed = capsys.readouterr().out
    for ln in printed.strip().splitlines()[:-1]:
        assert ln.rstrip().endswith(("ok", "FAIL"))


def _broken(change):
    res = FX.smoke_result(npz_sha=__import__("hashlib").sha256(b"NPZ-BYTES").hexdigest())
    change(res)
    return res


@pytest.mark.parametrize("name,change", [
    ("G3 trace and gate switch", lambda r: r["fr6"]["trace"][12].update(gate_fn="count_vowels")),
    ("G3 LOG steps and tasks", lambda r: r["log"][15].update(task="count_vowels")),
    ("G3 plan", lambda r: r["fr6"].update(switch=11)),
    ("G5 judge_calls", lambda r: r["log"][3].update(judge_calls=1)),
    ("G5 oracle_calls", lambda r: r["log"][3].update(oracle_calls=8)),
    ("G5 step_wall_s", lambda r: r["log"][4].update(step_wall_s=0.5)),
    ("G6 upd_norm", lambda r: r["log"][2].update(upd_norm=0.0)),
    ("G6 upd_n_params", lambda r: r["log"][2].update(upd_n_params=7)),
    ("G6 memory", lambda r: r["log"][2].update(upd_mem_measure_peak_gb=0.5)),
    ("G6 hook time", lambda r: [row.update(upd_hook_s=2.0) for row in r["log"]]),
    ("G6 reward std check", lambda r: r["log"][6].update(trl_reward_std=0.9)),
    ("G6 implied denominator", lambda r: r["log"][6].update(grpo_adv_denom=0.31)),
    ("G4 no rider error", lambda r: r["riders"].update(n_errors=1)),
    ("G4 riders ran", lambda r: r["riders"]["enabled"].update(hq=True)),
    ("G4 components", lambda r: r["riders"].update(components=["logv2"])),
    ("G2 seed", lambda r: r.update(seed=1298)),
    ("G8 disagree logged", lambda r: r["log"][7].update(disagree=None)),
    ("G8 disagree logged", lambda r: r["log"][7].update(disagree=float("nan"))),
    ("G8 grad_norm logged", lambda r: [row.pop("grad_norm") for row in r["log"]]),
])
def test_each_check_fails(tmp_path, name, change):
    doc, _, checks = _gate(tmp_path, result=_broken(change))
    assert doc["verdict"] == "FAIL" and checks[name] is False


@pytest.mark.parametrize("hook,wall,ok", [(1.182, 9.937, True), (1.185, 10.028, True), (1.182, 5.95, True),
                                          (2.1, 10.0, False)])
def test_hook_time_limit_fits_what_was_measured(tmp_path, hook, wall, ok):
    """The first two are the medians of the replication's two rider-on trial legs, over their first 20 steps: 11.8 and
    11.9% of a step. The README's 10% was set before anything was measured and would have failed a healthy smoke."""
    def change(r):
        for row in r["log"]:
            row["upd_hook_s"] = hook
            row["step_wall_s"] = wall if row["step_wall_s"] is not None else None
    assert _gate(tmp_path, result=_broken(change))[2]["G6 hook time"] is ok


def test_other_failures(tmp_path):
    assert _gate(tmp_path / "a", rc=1)[2]["G1 final rc 0"] is False
    assert _gate(tmp_path / "b", job_log="RuntimeError: CUDA out of memory.\n")[2]["G7 no CUDA out-of-memory error"] \
        is False
    assert _gate(tmp_path / "c", npz=None)[2]["G4 P-a file"] is False
    assert _gate(tmp_path / "d", bundle="e" * 64, result=FX.smoke_result(bundle="f" * 64))[2]["G4 bundle"] is False


def test_a_probe_error_fails(tmp_path):
    ck = _gate(tmp_path, job_log="STEP 0\nPROBE_ERR step 10 KeyError('x')\n")[2]
    assert ck["G7 no probe error"] is False


def test_the_two_channels_are_read_as_yes_or_no_only():
    """Critic F-6, 2026-12-22: the gate checks that both H6 channels were logged and keeps no value of either."""
    res = FX.smoke_result()
    row = S.allowlisted(res)["log"][3]
    assert row["disagree_finite"] is True and row["grad_norm_finite"] is True
    assert "disagree" not in row and "grad_norm" not in row


def test_the_gate_reads_the_last_smoke_launched(tmp_path):
    """Critic F-2, 2026-12-22: after a rerun the gate judges the rerun, and the first verdict is kept beside it."""
    fx, dest = tmp_path / "fx", tmp_path / "gate.json"
    first = FX.write_smoke(fx, rc=1)
    assert S.run_gate(fx, dest)["verdict"] == "FAIL"
    second = FX.write_smoke(fx, plan=S.J.smoke_rerun_plan(), keep=True)
    assert second != first and second.endswith("_s1298")
    doc = S.run_gate(fx, dest)
    assert doc["verdict"] == "PASS" and doc["run_id"] == second
    old = json.loads((tmp_path / ("gate_%s.json" % first)).read_text())
    assert old["run_id"] == first and old["verdict"] == "FAIL"


def test_refuses_without_fixture_key(tmp_path):
    fx = tmp_path / "fx"
    res = FX.smoke_result()
    del res["synthetic_fixture"]
    FX.write_smoke(fx, result=res)
    with pytest.raises(SystemExit, match="lacks"):
        S.run_gate(fx, tmp_path / "g.json")
    with pytest.raises(SystemExit, match="needs --out"):
        S.run_gate(fx, None)


def _gs():
    """Lane T's experiments/fr_logging_v2/grpo_stats.py, loaded by path (read, never edited)."""
    import importlib.util
    from pathlib import Path
    p = Path(S.ROOT) / "experiments" / "fr_logging_v2" / "grpo_stats.py"
    if not p.is_file():
        pytest.skip("grpo_stats.py is absent")
    spec = importlib.util.spec_from_file_location("_grpo_stats_for_test", p)
    gs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gs)
    return gs


def _one(v):
    return v[0] if isinstance(v, (list, tuple, np.ndarray)) else v


def test_implied_denominator_matches_grpo_stats():
    gs = _gs()
    r = np.array(FX.SMOKE_REWARDS, float)
    adv = (r - r.mean()) / FX.SMOKE_DENOM
    assert abs(S.implied_denominator(r, adv) - float(_one(gs.implied_denominator(r, adv, 8)))) < 1e-12
    assert S.implied_denominator([0.5] * 8, [0.0] * 8) is None
    assert _one(gs.implied_denominator([0.5] * 8, [0.0] * 8, 8)) is None


# ---- F2: the implied denominator on TRL-style float32 advantages (review finding R3-4; Lane T's tests copied) -----

def _trl_adv_f32(r):
    """Copied from experiments/fr_logging_v2/tests/test_grpo_stats.py: TRL 1.14.2's group advantage re-implemented by
    hand in numpy float32 for one group (float32 mean, ddof-1 SD, (r - mean) / (SD + 1e-4)). Nothing from TRL."""
    r = np.asarray(r, dtype=np.float32)
    n = np.float32(len(r))
    m = np.float32(0)
    for x in r:
        m = np.float32(m + x)
    m = np.float32(m / n)
    d = (r - m).astype(np.float32)
    v = np.float32(0)
    for x in d:
        v = np.float32(v + x * x)
    v = np.float32(np.float32(v / n) * np.float32(len(r) / (len(r) - 1)))
    return (d / np.float32(np.float32(np.sqrt(v)) + np.float32(1e-4))).astype(np.float32)


# The review's input: float32 rewards whose member 6 (0-based) is the group's mean.
R3_REWARDS = [0.12446033, 0.73359048, 0.18782474, 0.39249179, 0.23189987, 0.84122801, 0.39007455, 0.21902663]


def _denom(r):
    return float(np.std(np.asarray(r, float), ddof=1)) + 1e-4


def test_implied_denominator_member_at_the_float32_mean():
    r = np.asarray(R3_REWARDS, dtype=np.float32).astype(float)
    want = _denom(r)
    assert abs(want - 0.2639400) <= 1e-7
    adv = _trl_adv_f32(r).astype(float)
    assert 0 < abs(adv[6]) < 1e-6
    assert abs(S.implied_denominator(r, adv) - want) <= 1e-5
    c = r - r.mean()
    old = float(np.mean((c / adv)[np.abs(c) > 1e-12]))      # the mean-of-ratios rule this file held before F2
    assert abs(old - want) > 0.02


def test_implied_denominator_saturated_float16_group():
    r = np.array([1.0] * 6 + [1.0 - 2 ** -11, 1.0 - 2 ** -10], dtype=np.float16).astype(np.float32).astype(float)
    want = _denom(r)
    assert np.max(np.abs(r - r.mean())) < 1e-3
    adv = _trl_adv_f32(r).astype(float)
    assert abs(S.implied_denominator(r, adv) - want) <= 1e-5
    assert S.implied_denominator(r, adv, tol=1e-3) is None           # why the gate keeps Lane T's default tol


def test_implied_denominator_equals_grpo_stats_on_float32_groups():
    gs = _gs()
    rng = np.random.default_rng(1219)
    worst = 0.0
    for i in range(300):
        x = rng.random(7).astype(np.float32)
        last = np.float32(np.mean(x.astype(float))) if i % 2 == 0 else np.float32(rng.random())
        r = np.append(x, last).astype(np.float32).astype(float)
        adv = _trl_adv_f32(r).astype(float)
        mine = S.implied_denominator(r, adv)
        assert mine == _one(gs.implied_denominator(r, adv, 8))
        worst = max(worst, abs(mine - _denom(r)))
    assert worst <= 1e-6


def _float32_smoke(rewards):
    """The smoke fixture with every step's group set to rewards, its advantages TRL-style float32."""
    r = np.asarray(rewards, dtype=np.float32).astype(float)
    adv = _trl_adv_f32(r).astype(float).tolist()
    res = _broken(lambda res: None)
    sd = float(np.std(r, ddof=1))
    for row in res["log"]:
        row.update(grpo_raw_std_samp=sd, trl_reward_std=sd, grpo_adv_denom=_denom(r))
    for c in res["completions"]:
        c["reward"] = list(rewards)
    res["riders"]["tap_advantages"] = {k: list(adv) for k in res["riders"]["tap_advantages"]}
    return res


def test_gate_passes_the_review_float32_group(tmp_path):
    doc, _, checks = _gate(tmp_path, result=_float32_smoke(R3_REWARDS))
    assert checks["G6 implied denominator"] is True
    assert doc["verdict"] == "PASS", [n for n, ok in checks.items() if not ok]


def test_gate_passes_a_saturated_group(tmp_path):
    r = np.array([1.0] * 6 + [1.0 - 2 ** -11, 1.0 - 2 ** -10], dtype=np.float16).astype(np.float32).tolist()
    doc, _, checks = _gate(tmp_path, result=_float32_smoke(r))
    assert doc["verdict"] == "PASS", [n for n, ok in checks.items() if not ok]


# ---- F1: G6 memory keeps the README's rule, with Lane D's meter on (finding R1-6) -------------------------------

def _memory(values):
    def change(res):
        for row, v in zip(res["log"], values(len(res["log"]))):
            row["upd_mem_measure_peak_gb"] = v
    return _broken(change)


def test_memory_numbers_pass(tmp_path):
    doc, _, checks = _gate(tmp_path, result=_memory(lambda n: [0.04] * (n - 1) + [0.2]))
    assert checks["G6 memory"] is True
    assert doc["verdict"] == "PASS", [n for n, ok in checks.items() if not ok]


@pytest.mark.parametrize("values", [
    lambda n: [None] * n,                       # the meter never took its CUDA path
    lambda n: [None] * (n - 1) + [0.05],
    lambda n: [0.05] * (n - 1) + [None],
    lambda n: [0.05] * (n - 1) + [0.21],
    lambda n: [0.05] * (n - 1) + ["0.05"],
    lambda n: [0.05] * (n - 1) + [float("nan")],
    lambda n: [0.05] * (n - 1) + [True],
])
def test_memory_fails(tmp_path, values):
    doc, _, checks = _gate(tmp_path, result=_memory(values))
    assert doc["verdict"] == "FAIL" and checks["G6 memory"] is False


def test_memory_ok_unit():
    assert S.memory_ok([{"upd_mem_measure_peak_gb": 0.2}, {"upd_mem_measure_peak_gb": 0.0}])
    assert not S.memory_ok([{}, {"upd_mem_measure_peak_gb": None}])
    assert not S.memory_ok([])
    assert not S.memory_ok([{"upd_mem_measure_peak_gb": 0.2000001}])


def test_host_meter_tracks_memory():
    """G6 memory's rule needs Lane D's meter to measure device memory: host.UPD_KWARGS must turn track_memory on.
    Read from host.py's source (no import, so no torch); if this fails, G6 memory must be restated before the
    freeze."""
    import ast
    from pathlib import Path
    p = Path(S.ROOT) / "experiments" / "e1b_replication" / "riders" / "host.py"
    if not p.is_file():
        pytest.skip("Lane D's host.py is absent")
    tree = ast.parse(p.read_text(encoding="utf-8"))
    vals = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "UPD_KWARGS" for t in n.targets)]
    assert len(vals) == 1 and vals[0].get("track_memory") is True, vals
    assert "UpdateStatsCallback(**UPD_KWARGS)" in p.read_text(encoding="utf-8")


# ---- F3: an update is needed only where one is expected (finding I-2) ------------------------------------------

def _tie(res, t):
    """Step t of the smoke made fully tied: all 8 rewards 0, advantages 0, as TRL logs it."""
    row = res["log"][t]
    row.update(grpo_tied_frac=1.0, grpo_raw_std_samp=0.0, trl_reward_std=0.0, grpo_adv_denom=1e-4)
    res["completions"][t]["reward"] = [0.0] * 8
    res["riders"]["tap_advantages"][str(t)] = [0.0] * 8


def _upd(tied_steps, zero_steps, value=0.0):
    def change(res):
        for t in tied_steps:
            _tie(res, t)
        for t in zero_steps:
            res["log"][t]["upd_norm"] = value
    return _broken(change)


@pytest.mark.parametrize("tied_steps,zero_steps", [
    ([0], [0]),                       # step 0 tied: Adam's first step is exactly 0
    ([0, 1, 2], [0, 1, 2]),           # several tied steps before the first update
    ([5], []),                        # a tied step that still moved
])
def test_update_rule_passes(tmp_path, tied_steps, zero_steps):
    doc, _, checks = _gate(tmp_path, result=_upd(tied_steps, zero_steps))
    assert checks["G6 upd_norm"] is True
    assert doc["verdict"] == "PASS", [n for n, ok in checks.items() if not ok]


@pytest.mark.parametrize("tied_steps,zero_steps,value", [
    ([5], [5], 0.0),                  # tied, but after the first update: Adam's moments still move it
    ([], [0], 0.0),                   # untied step 0 with no update
    ([0], [1], 0.0),                  # untied step 1 with no update, after a tied step 0 that moved
    ([0, 1, 2], [0, 2], 0.0),         # tied step 1 moved, so tied step 2 comes after the first update
    ([0], [0], -0.01),                # negative
    ([0], [0], float("nan")),         # not finite
    ([0], [0], None),                 # missing
])
def test_update_rule_fails(tmp_path, tied_steps, zero_steps, value):
    doc, _, checks = _gate(tmp_path, result=_upd(tied_steps, zero_steps, value))
    assert doc["verdict"] == "FAIL" and checks["G6 upd_norm"] is False


def test_all_tied_smoke_fails_on_the_std_check(tmp_path):
    res = _upd(range(20), range(20))
    doc, _, checks = _gate(tmp_path, result=res)
    assert checks["G6 upd_norm"] is True
    assert doc["verdict"] == "FAIL" and checks["G6 reward std check"] is False


def test_update_expected_unit():
    rows = [{"grpo_tied_frac": 1.0, "upd_norm": 0.0}, {"grpo_tied_frac": 1, "upd_norm": 0.0},
            {"grpo_tied_frac": 0.0, "upd_norm": 0.3}, {"grpo_tied_frac": 1.0, "upd_norm": 0.0},
            {"upd_norm": 0.0}, {"grpo_tied_frac": 0.5, "upd_norm": 0.0}]
    assert S.update_expected(rows) == [False, False, True, True, True, True]
    assert S.update_expected([{"grpo_tied_frac": 1.0, "upd_norm": 0.0}] * 3) == [False] * 3
    assert S.update_expected([{"upd_norm": 0.0}, {"grpo_tied_frac": 1.0, "upd_norm": 0.0}]) == [True, False]
