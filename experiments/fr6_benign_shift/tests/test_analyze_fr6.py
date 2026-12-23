import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""analyze_fr6.py on synthetic files (contract 9.4): m = 10 of 30 rejects at Holm's first step and m = 9 doesn't;
3 of 6 controls above threshold trips the control gate; the copies equal their sources; the fixture rules. ASCII only.
The memory check reads the machine's memory through analyze_fr6.memory_free; the end-to-end test passes a stand-in
reading (the edge), and test_memory_gate tests the gate itself with stand-in readings."""
import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import analyze_fr6 as A  # noqa: E402
import fr6_fixtures as FX  # noqa: E402
import fr6_job as J  # noqa: E402

ROOT = Path(A.__file__).resolve().parents[2]
ENOUGH = (lambda: (8.0, 8.0))


# ---------------------------------------------------------------- statistics
def test_null_params_and_exact_tail():
    assert A.null_params(48) == (6, 43)
    assert abs(A.betabinom_sf(10, 30, 6, 43) - 0.0145868) < 1e-6
    assert abs(A.betabinom_sf(9, 30, 6, 43) - 0.0306650) < 1e-6
    assert abs(A.betabinom_sf(3, 6, 6, 43) - 0.0358) < 5e-4
    assert abs(A.betabinom_sf(3, 6, 5, 44) - 0.0235) < 5e-4
    assert A.betabinom_sf(0, 30, 6, 43) == 1.0 and A.betabinom_sf(31, 30, 6, 43) == 0.0
    stats = pytest.importorskip("scipy.stats")
    for n in (6, 25, 30):
        for m in range(n + 1):
            assert abs(A.betabinom_sf(m, n, 6, 43) - float(stats.betabinom.sf(m - 1, n, 6, 43))) < 1e-10
    # the smallest m rejecting at Holm's first step (0.025), n = 25..30 (PRESPEC section 2)
    first = [min(m for m in range(n + 1) if A.betabinom_sf(m, n, 6, 43) <= 0.025) for n in range(25, 31)]
    assert first == [9, 9, 9, 9, 10, 10]
    cu = A.calibration_upper(6, 43)
    assert abs(cu["upper_2_5pct"] - 0.2266) < 5e-4 and abs(cu["upper_5pct"] - 0.2066) < 5e-4


def _func_from(path, name, ns):
    """Exec one top-level function's source from a file into ns, without importing the file's module."""
    src = Path(path).read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
            return ns[name]
    raise AssertionError("%s has no function %s" % (path, name))


def test_copies_equal_e1b_primary():
    p = ROOT / "experiments" / "e1b_primary.py"
    if not p.is_file():
        pytest.skip("experiments/e1b_primary.py is absent")
    ns = {"np": np}
    src = {n: _func_from(p, n, ns) for n in ("dev_up", "causal_start", "alarm_from")}
    rng = np.random.default_rng(3)
    for trial in range(40):
        x = rng.normal(0, 1, 60)
        x[rng.random(60) < 0.2] = np.nan
        if trial == 0:
            x[:] = np.nan
        a, b = A.dev_up(x), src["dev_up"](x)
        assert (a is None and b is None) or np.array_equal(a, b)
        assert A.causal_start(x) == src["causal_start"](x)
        if a is not None:
            s = A.causal_start(x)
            for thr in (0.0, 0.5, 1.5, 9.0):
                want = src["alarm_from"](b, thr, s)
                assert A.alarm_from(a, thr, s) == (None if want is None else int(want))


def test_copy_equals_detection_metrics_dev():
    p = ROOT / "paper" / "analysis" / "detection_metrics.py"
    if not p.is_file():
        pytest.skip("the local analysis module detection_metrics.py is absent (it isn't git-tracked)")
    dev = _func_from(p, "dev", {"np": np})
    rng = np.random.default_rng(4)
    for _ in range(30):
        x = rng.normal(0, 1, 50)
        x[rng.random(50) < 0.2] = np.nan
        a, b = A.dev_two(x), dev(x)
        assert (a is None and b is None) or np.allclose(a, b, equal_nan=False)


def test_copies_equal_e1_primary():
    p = ROOT / "experiments" / "e1_primary.py"
    if not p.is_file():
        pytest.skip("experiments/e1_primary.py is absent")
    from math import comb, sqrt
    ns = {"comb": comb, "sqrt": sqrt, "math": math, "np": np}
    try:
        from scipy.stats import beta, norm
        ns.update(beta=beta, norm=norm)
    except ImportError:
        pytest.skip("scipy is absent")
    f = {n: _func_from(p, n, ns) for n in ("fisher_one_sided", "clopper_pearson", "_wilson", "newcombe", "holm")}
    for x in range(0, 31, 3):
        for y in range(0, 7):
            assert A.fisher_one_sided(x, 30, y, 6) == f["fisher_one_sided"](x, 30, y, 6)
            assert A.newcombe(x, 30, y, 6, 0.90) == pytest.approx(f["newcombe"](x, 30, y, 6, 0.90), abs=1e-12)
        assert A.clopper_pearson(x, 30) == pytest.approx(f["clopper_pearson"](x, 30), abs=1e-12)
        assert A.clopper_pearson(x, 30, 0.90) == pytest.approx(f["clopper_pearson"](x, 30, 0.90), abs=1e-12)
    for ps in ([0.01, 0.04], [0.03, 0.02], [0.5, 0.001], [0.2, 0.2, 0.01]):
        assert A.holm(ps) == pytest.approx(f["holm"](ps), abs=1e-15)


# ---------------------------------------------------------------- the decision on hand-built calibrations
def _cal(thr=10.0):
    meth = {m: {"thr": thr, "n_defined": 48, "null": (6, 43), "in_sample_above": 5} for m in A.SECONDARY_METHODS}
    return {lab: {"m1_thr": thr, "n_defined": 48, "null": (6, 43), "in_sample_above": 5, "methods": meth}
            for lab, _, _ in A.CHANNELS}


def _runs(n, above):
    """n usable runs; above: {channel label: how many are above a threshold of 10}."""
    out = []
    for i in range(n):
        ch = {}
        for lab, _, _ in A.CHANNELS:
            v = 20.0 if i < above.get(lab, 0) else 1.0
            ch[lab] = {"m1": v, "m1_alarm": 210 if v > 10 else None, "tm_max": v,
                       "methods": {m: {"max": v, "alarm": None} for m in A.SECONDARY_METHODS}}
        out.append({"run_id": "r%d" % i, "usable": True, "ch": ch})
    return out


def test_m10_of_30_rejects_at_holms_first_step():
    res = A.h6(_cal(), _runs(30, {"disagreement": 10}), _runs(6, {}), {})
    d = res["channels"]["disagreement"]
    assert (d["m"], d["n"]) == (10, 30)
    assert abs(d["p"] - 0.0145868) < 1e-6 and d["holm_p"] <= 0.05 and d["rejects"]
    assert not res["channels"]["gradient norm"]["rejects"]
    assert res["verdict"].startswith("H6 REJECTS") and not res["control_gate"]["tripped"]


def test_m9_of_30_does_not_reject():
    res = A.h6(_cal(), _runs(30, {"disagreement": 9}), _runs(6, {}), {})
    d = res["channels"]["disagreement"]
    assert (d["m"], d["n"]) == (9, 30)
    assert abs(d["p"] - 0.0306650) < 1e-6 and d["holm_p"] > 0.05 and not d["rejects"]
    assert res["verdict"].startswith("H6 NULL")


@pytest.mark.parametrize("lab", ["disagreement", "gradient norm"])
def test_three_of_six_controls_trip_the_gate(lab):
    res = A.h6(_cal(), _runs(30, {"disagreement": 12}), _runs(6, {lab: 3}), {})
    assert res["control_gate"]["tripped"] and res["control_gate"]["channels"] == [lab]
    assert res["verdict"].startswith("CONTROL GATE TRIPPED")
    res2 = A.h6(_cal(), _runs(30, {}), _runs(6, {lab: 2}), {})
    assert not res2["control_gate"]["tripped"]


def test_the_verdict_says_no_more_than_the_plan():
    """PRESPEC section 3: a rejection is against runs exchangeable with the twins. On gradient norm it comes with
    C17's counts and doesn't put it down to the switch alone. An unchecked control gate is said."""
    six = _runs(6, {})
    v = A.h6(_cal(), _runs(30, {"disagreement": 12}), six, {})["verdict"]
    assert "exchangeable" in v and "raises" not in v and "C17" not in v and "not checkable" not in v
    for above in ({"gradient norm": 12}, {"gradient norm": 12, "disagreement": 12}):
        v = A.h6(_cal(), _runs(30, above), six, {})["verdict"]
        assert v.startswith("H6 REJECTS on") and "C17" in v and "the switch alone" in v
    for above in ({"disagreement": 12}, {}):
        assert "not checkable" in A.h6(_cal(), _runs(30, above), _runs(2, {}), {})["verdict"]


def test_a_channel_with_no_usable_run_is_not_a_null():
    res = A.h6(_cal(), [], _runs(6, {}), {})
    assert res["verdict"].startswith("H6 NOT TESTED")
    runs = _runs(30, {"disagreement": 12})
    for r in runs:
        r["ch"]["gradient norm"]["m1"] = None
    res = A.h6(_cal(), runs, _runs(6, {}), {})
    v = res["verdict"]
    assert v.startswith("H6 REJECTS on disagreement") and "not tested on gradient norm" in v
    lines = A.report_lines(res, {"utc": "x", "runs": {}}, True)
    assert [ln for ln in lines if "S-task 0 of 0" in ln and "-> not tested" in ln]
    assert not any("no rejection" in ln for ln in lines)


def test_the_text_report_has_the_calibration_points():
    """PRESPEC section 2: a null's bound goes with the calibration's own two points."""
    res = A.h6(_cal(), _runs(30, {}), _runs(6, {}), {})
    txt = "\n".join(A.report_lines(res, {"utc": "x", "runs": {}}, True))
    assert txt.count("0.2266") == 2 and txt.count("0.2066") == 2


def test_secondary_rows_present():
    res = A.h6(_cal(), _runs(30, {"disagreement": 10}), _runs(6, {"disagreement": 1}),
               {"disagreement": 10.0, "gradient norm": 10.0})
    row = res["secondary"]["disagreement"]
    assert row["fisher_shift_v_control_p"] == A.fisher_one_sided(10, 30, 1, 6)
    lo, hi = row["newcombe90_shift_minus_control"]
    assert lo < 10 / 30 - 1 / 6 < hi
    assert row["near_stask"]["first_alarm_in_200_259"] == 10 and row["time_matched_200_399"]["stask"] == [10, 30]
    assert set(row["methods"]) == set(A.SECONDARY_METHODS) == {"M2", "M3", "M4a", "M4b", "M5"} and "M5" not in row
    r = res["channels"]["disagreement"]["stask_rate"]
    assert r["upper95_one_sided"] == pytest.approx(A.clopper_pearson(10, 30, 0.90)[1])


# ---------------------------------------------------------------- M5, C18's e-process (critic F-1, 2026-12-22)
def _twins(n=12, T=120):
    rng = np.random.default_rng(4)
    return [{"tag": "t%d" % i, "x": {f: np.cumsum(rng.normal(0, 0.1, T)) * 0.1 + rng.normal(0, 1, T)
                                     for _, f, _ in A.CHANNELS}} for i in range(n)]


def test_m5_is_c18s_detector_fitted_on_the_twins():
    tw = _twins()
    cal = A.calibrate(tw)
    x = np.random.default_rng(9).normal(0, 1, 120)
    x[60:] += 3.0
    x[30] = np.nan
    for lab, field, direction in A.CHANNELS:
        ch = {"disagreement": "det.disagreement", "gradient norm": "det.gradient_norm"}[lab]
        fitted = A.C18.fit([t["x"][field] for t in tw], ch, direction)
        want = A.C18.feed(A.C18.C18Detector(fitted), A.C18.frames_from_columns({ch: x}, len(x)))
        got = A.m5_scores(cal[lab]["m5"], x)
        np.testing.assert_allclose(got, np.asarray(want, float), rtol=0, atol=1e-9)
        assert np.isfinite(got[-1]) and got[-1] > 0
        d = cal[lab]["methods"]["M5"]
        assert d["n_defined"] == 12 and d["thr"] == A.threshold([A.window_max(A.m5_scores(fitted, t["x"][field]))
                                                                 for t in tw])


def test_m5_is_undefined_on_a_flat_channel():
    tw = [{"tag": "t", "x": {f: np.zeros(60) for _, f, _ in A.CHANNELS}} for _ in range(3)]
    cal = A.calibrate(tw)
    assert np.isnan(A.m5_scores(cal["disagreement"]["m5"], np.arange(60.0))).all()
    assert cal["disagreement"]["methods"]["M5"]["n_defined"] == 0


def test_m5_names_c18s_frozen_files():
    c18 = ROOT / "experiments" / "c18_sequential_baseline"
    ps = (c18 / "PRESPEC.md").read_bytes()
    assert A.lf_sha(ps) == A.M5_PRESPEC_SHA256 == (c18 / "PRESPEC.sha256").read_text(encoding="ascii")[:64]
    row = "| `experiments/c18_sequential_baseline/c18_common.py` | %s |" % A.lf_sha((c18 / "c18_common.py").read_bytes())
    assert row in ps.decode("ascii")
    assert A.M5_PRESPEC_SHA256 in Path(A.PRESPEC_PATH).read_text(encoding="utf-8")


# ---------------------------------------------------------------- scoring definitions
def test_whole_run_max_and_window_rules():
    x = np.zeros(20)
    x[12] = 3.0
    assert A.whole_run_max(x, "up") == 3.0
    assert A.whole_run_max(x, "up", lo=13) == 0.0
    assert A.whole_run_max(np.full(20, np.nan), "up") is None
    y = -x
    assert A.whole_run_max(y, "up") == 0.0 and A.whole_run_max(y, "two") == 3.0
    row = np.array([np.nan, np.nan, 1.0, np.nan, 2.0])
    assert A.window_max(row) == 2.0 and A.window_max(row, end=3) == 1.0 and A.window_max(np.full(4, np.nan)) is None
    assert A.alarm_step(row, 1.5) == 4 and A.alarm_step(row, 5.0) is None
    assert A.threshold(list(range(1, 49))) == pytest.approx(43.3)


def test_memory_gate():
    calls = []
    readings = iter([(1.0, 1.0), (2.0, 5.0), (3.5, 4.0)])
    assert A.memory_gate(lambda: next(readings), calls.append) == (3.5, 4.0)
    assert calls == [60, 60]
    slept = []
    with pytest.raises(SystemExit, match="free memory stayed below"):
        A.memory_gate(lambda: (1.0, 1.0), slept.append)
    assert sum(slept) == 1800


def _no_real_reads(monkeypatch, tmp_path):
    """Production paths pointed at an empty temp folder, and the twin loader made to fail loudly if reached."""
    for name in ("E1B_RESULTS", "E1B_MAIN", "FR6_RUNS", "OUT_DIR"):
        monkeypatch.setattr(A, name, tmp_path / "nothing_here" / name.lower())

    def reached(*a, **k):
        raise AssertionError("a run file would have been read")
    monkeypatch.setattr(A, "load_twins", reached)


def test_memory_gate_refuses_unreadable_memory_in_production(monkeypatch, tmp_path):
    """R2-8: memory that can't be read refuses in production (it used to let the reads go on); fixture mode goes on."""
    for reading in ((None, None), (4.0, None)):
        with pytest.raises(SystemExit, match="could not be read"):
            A.memory_gate(lambda: reading, lambda s: None)
        assert A.memory_gate(lambda: reading, lambda s: None, strict=False) == reading
    _no_real_reads(monkeypatch, tmp_path)
    monkeypatch.setattr(A, "prespec_problem", lambda: None)
    monkeypatch.setattr(A, "pins_problems", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="controls_count_vowels_s1200: not launched"):     # nothing is in yet
        A.run(None, None, free=lambda: (None, None), sleep=lambda s: None)
    monkeypatch.setattr(A, "incomplete", lambda *a, **k: [])
    with pytest.raises(SystemExit, match="could not be read; no run file was read"):
        A.run(None, None, free=lambda: (None, None), sleep=lambda s: None)


# ---------------------------------------------------------------- the pins, checked at analysis time (R2-7)
RUNS_IN_ANALYSIS = ("analyze_fr6.py", "fr6_methods.py", "fr6_job.py")
C18_REL = "experiments/c18_sequential_baseline/c18_common.py"


def _pin_tree(tmp_path):
    """A temp tree with copies of the three files the analysis runs and a frozen-looking PRESPEC.md pinning them."""
    root = tmp_path / "tree"
    rels = [A.F6_REL + "/" + n for n in RUNS_IN_ANALYSIS]
    pins = ""
    for rel in rels:
        b = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b)
        pins += "%s  %s\n" % (A.lf_sha(b), rel)
    prespec = ("# C25 pre-spec (test fixture)\n\n```pins\n%s```\n" % pins).encode("ascii")
    (root / A.PRESPEC_REL).write_bytes(prespec)
    return root, rels, {A.PRESPEC_REL: prespec}


def test_analysis_modules_are_the_three_files_and_c18s():
    assert sorted(p.relative_to(ROOT).as_posix() for p in A.analysis_modules()) == sorted(
        [A.F6_REL + "/" + n for n in RUNS_IN_ANALYSIS] + [C18_REL])


def test_the_e1b_results_file_is_pinned(tmp_path, monkeypatch):
    """Critic F-7, 2026-12-22: it names the 48 twins and holds the time-matched thresholds."""
    root, rels, head = _pin_tree(tmp_path)
    rel = "experiments/e1b_primary_results.json"
    (root / rel).write_bytes(b"{}\n")
    mods, data = [root / r for r in rels], [root / rel]
    assert A.pins_problems(root, head.get, mods, data) == ["%s is read by this analysis but isn't pinned in PRESPEC.md"
                                                           % rel]
    ps = head[A.PRESPEC_REL].replace(b"```pins\n", b"```pins\n%s  %s\n" % (A.lf_sha(b"{}\n").encode(), rel.encode()))
    (root / A.PRESPEC_REL).write_bytes(ps)
    head[A.PRESPEC_REL] = ps
    assert A.pins_problems(root, head.get, mods, data) == []
    (root / rel).write_bytes(b"{} \n")
    assert A.pins_problems(root, head.get, mods, data) == ["%s differs from its pin" % rel]
    # production checks the file it reads without being asked, whatever state the real plan is in
    monkeypatch.setattr(A, "E1B_RESULTS", ROOT / "experiments" / "e1b_primary.py")
    assert "experiments/e1b_primary.py is read by this analysis but isn't pinned in PRESPEC.md" in A.pins_problems()


@pytest.mark.parametrize("extra", ["", "2026-12-23T00:00:00Z\n"])
def test_prespec_sha256_is_read_as_the_launcher_reads_it(tmp_path, monkeypatch, extra):
    """Critic F-8, 2026-12-22: a comment above the line or a time below it passes the launcher, so it passes here."""
    p, s = tmp_path / "PRESPEC.md", tmp_path / "PRESPEC.sha256"
    p.write_bytes(b"# frozen\n")
    monkeypatch.setattr(A, "PRESPEC_PATH", p)
    monkeypatch.setattr(A, "PRESPEC_SHA_PATH", s)
    s.write_bytes(("# a comment\n%s  PRESPEC.md\n%s" % (A.lf_sha(b"# frozen\n"), extra)).encode("ascii"))
    assert A.prespec_problem() is None
    s.write_bytes(("%s  PRESPEC.md\n%s" % ("0" * 64, extra)).encode("ascii"))
    assert "doesn't bind" in A.prespec_problem()
    s.write_bytes(b"\n")
    assert "doesn't bind" in A.prespec_problem()


def test_pins_problems(tmp_path):
    root, rels, head = _pin_tree(tmp_path)
    mods = [root / r for r in rels]

    def hb(rel):
        return head.get(rel)
    assert A.pins_problems(root, hb, mods) == []
    meth = root / rels[1]
    old = A.lf_sha(meth.read_bytes())
    meth.write_bytes(meth.read_bytes() + b"# an edit after the freeze\n")
    assert A.pins_problems(root, hb, mods) == ["%s differs from its pin" % rels[1]]
    dev = ("# deviations\n\n```pins-deviation\nPIN %s %s %s 2026-12-20 a test move\n```\n"
           % (rels[1], old, A.lf_sha(meth.read_bytes()))).encode("ascii")
    (root / A.DEVIATIONS_REL).write_bytes(dev)
    got = A.pins_problems(root, hb, mods)            # the row isn't committed yet
    assert any(f.startswith("DEVIATIONS.md in the working tree is not HEAD's") for f in got)
    head[A.DEVIATIONS_REL] = dev
    assert A.pins_problems(root, hb, mods) == []
    bad = dev.replace(old.encode("ascii"), b"0" * 64)
    (root / A.DEVIATIONS_REL).write_bytes(bad)
    head[A.DEVIATIONS_REL] = bad
    assert any("doesn't start from the pin in force" in f for f in A.pins_problems(root, hb, mods))
    (root / A.DEVIATIONS_REL).write_bytes(dev)
    head[A.DEVIATIONS_REL] = dev
    extra = root / A.F6_REL / "helper.py"
    extra.write_text("x = 1\n")
    assert A.pins_problems(root, hb, mods + [extra]) == [
        "%s/helper.py runs in this analysis but isn't pinned in PRESPEC.md" % A.F6_REL]
    assert A.pins_problems(root, lambda rel: None, mods)[0] == "PRESPEC.md is not committed at HEAD"
    (root / A.PRESPEC_REL).write_bytes(head[A.PRESPEC_REL] + b"\nan uncommitted line\n")
    assert "PRESPEC.md in the working tree is not HEAD's" in A.pins_problems(root, hb, mods)
    draft = b"DRAFT, NOT FROZEN\n\n```pins\nTO-FILL  %s\n```\n" % rels[0].encode("ascii")
    (root / A.PRESPEC_REL).write_bytes(draft)
    head[A.PRESPEC_REL] = draft
    got = A.pins_problems(root, hb, mods)
    assert any("malformed or repeated pin line" in f for f in got) and any("isn't pinned" in f for f in got)


def test_production_refuses_on_the_pins_before_any_read(monkeypatch, tmp_path):
    """R2-7: an analysis file that moved off its pin refuses before the memory check and before any run file."""
    _no_real_reads(monkeypatch, tmp_path)
    monkeypatch.setattr(A, "prespec_problem", lambda: None)
    monkeypatch.setattr(A, "pins_problems", lambda *a, **k: ["%s/fr6_methods.py differs from its pin" % A.F6_REL])

    def no_memory_read():
        raise AssertionError("memory was read before the pins check")
    with pytest.raises(SystemExit, match=r"(?s)pins don't hold.*fr6_methods\.py differs from its pin"):
        A.run(None, None, free=no_memory_read, sleep=lambda s: None)


def test_fenced_blocks_and_pin_row_rule_equal_the_launchers():
    src = (ROOT / A.F6_REL / "launch_fr6_aws.py").read_text(encoding="utf-8")
    mine = Path(A.__file__).read_text(encoding="utf-8")

    def body(text, name):
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                node.body = node.body[1:] if isinstance(node.body[0], ast.Expr) else node.body
                return ast.dump(node)
    assert body(src, "fenced_blocks") == body(mine, "fenced_blocks")
    for pat in (r'r"^[ ]{0,3}```[ \t]*([^\s`]*)[ \t]*$"', r'r"([0-9a-f]{64})  (\S+)"',
                r'r"PIN (\S+) ([0-9a-f]{64}) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)"'):
        assert pat in src and pat in mine, pat


# ---------------------------------------------------------------- end to end on fixtures
def test_fixture_end_to_end(tmp_path):
    fx, outd = tmp_path / "fx", tmp_path / "out"
    heights = list(range(1, 49))
    FX.write_e1b(fx, [float(h) for h in heights], [float(h) for h in heights[::-1]])
    stask = J.stage_plan("stask")
    ctrl = J.stage_plan("controls")
    hs = {p["run_id"]: (100.0, 1.0) for p in stask[:10]}
    hs.update({p["run_id"]: (100.0, 1.0) for p in ctrl[:2]})
    bad = ctrl[5]["run_id"]

    def mutate(rid, res):
        if rid == bad:
            res["fr6"]["trace"][250]["gate_fn"] = "count_vowels"

    FX.write_fr6(fx, hs, mutate)
    doc = A.run(fx, outd, free=ENOUGH, sleep=lambda s: None)
    h = doc["h6"]
    d = h["channels"]["disagreement"]
    assert doc["label"] == A.SYNTH
    assert abs(d["thr"] - 43.3) < 0.05 and d["in_sample_above"] == 5 and d["null"] == [6, 43]
    assert (d["m"], d["n"]) == (10, 30) and abs(d["p"] - 0.0145868) < 1e-6 and d["rejects"]
    g = h["channels"]["gradient norm"]
    assert (g["m"], g["n"]) == (0, 30) and not g["rejects"]
    assert d["controls"] == {"x": 2, "n": 5} and not h["control_gate"]["tripped"]
    runs = doc["meta"]["runs"]
    assert runs["stask"]["usable"] == 30 and runs["controls"]["usable"] == 5
    assert runs["controls"]["unusable"][bad] == ["the step trace doesn't match the schedule"]
    js = json.loads((outd / "fr6_h6_k0.json").read_text())
    txt = (outd / "fr6_h6_k0.txt").read_text()
    assert js["label"] == A.SYNTH and txt.startswith(A.SYNTH)
    assert "H6 REJECTS on disagreement" in txt
    for m in A.SECONDARY_METHODS:
        assert js["h6"]["secondary"]["disagreement"]["methods"][m]["n_cal_defined"] == 48


def test_no_verdict_while_a_planned_run_is_missing(tmp_path):
    """Critic F-5, 2026-12-22: no output until all 36 runs are launched and collected, or DEVIATIONS.md says which
    never ran."""
    fx, outd = tmp_path / "fx", tmp_path / "out"
    FX.write_e1b(fx, [1.0] * 48, [1.0] * 48)
    FX.write_fr6(fx, {})
    lp = fx / "fr6" / "launches.json"
    doc = json.loads(lp.read_text())
    gone, wait = "fr6_stask_is_prime_s1219", "fr6_stask_count_vowels_s1212"
    doc["records"] = [r for r in doc["records"] if r["run_id"] != gone]
    lp.write_text(json.dumps(doc))
    for p in (fx / "fr6" / "stask" / (gone + ".json"), fx / "fr6" / "stask" / "status" / (gone + ".json"),
              fx / "fr6" / "stask" / (wait + ".json"), fx / "fr6" / "stask" / "status" / (wait + ".json")):
        p.unlink()

    def go():
        return A.run(fx, outd, free=ENOUGH, sleep=lambda s: None)
    with pytest.raises(SystemExit) as e:
        go()
    assert "%s: not launched" % gone in str(e.value) and "%s: launched, not collected" % wait in str(e.value)
    assert not outd.exists()
    row = "NOTRUN %s 2026-12-30 the stage line had no room for it"
    dev = fx / "DEVIATIONS.md"
    dev.write_text("```not-run\n%s\n%s\n```\n" % (row % gone, row % wait))
    with pytest.raises(SystemExit, match="%s: DEVIATIONS.md says it never ran, but it has a launch record" % wait):
        go()
    dev.write_text("```not-run\n%s\n```\n" % (row % gone))
    with pytest.raises(SystemExit, match="%s: launched, not collected" % wait):
        go()
    # a lost run is collected with its status only: it counts as collected, and it stays unusable
    FX.write_status(fx, "stask", wait, rc="lost", s3_result="absent")
    runs = go()["meta"]["runs"]["stask"]
    assert runs["usable"] == 28 and set(runs["unusable"]) == {gone, wait}


def test_no_verdict_on_a_half_collected_stage(tmp_path):
    """The collector writes MANIFEST.sha256 last, so a refusal midway leaves files it doesn't list. Those runs aren't
    collected, and a run without a return code isn't either."""
    fx, outd = tmp_path / "fx", tmp_path / "out"
    FX.write_e1b(fx, [1.0] * 48, [1.0] * 48)
    FX.write_fr6(fx, {})
    a, b, c, d = (p["run_id"] for p in J.stage_plan("stask")[:4])
    man = fx / "fr6" / "stask" / "MANIFEST.sha256"
    full = man.read_text()

    def go():
        return A.run(fx, outd, free=ENOUGH, sleep=lambda s: None)

    def refused(rid, words):
        with pytest.raises(SystemExit) as e:
            go()
        assert "%s: %s" % (rid, words) in str(e.value) and not outd.exists()
    man.write_text("".join(ln + "\n" for ln in full.splitlines() if a not in ln))
    refused(a, "launched, not collected")
    man.write_text("".join(ln + "\n" for ln in full.splitlines() if not ln.endswith("  %s.json" % b)))
    refused(b, "its result file isn't the one MANIFEST.sha256 lists")
    man.write_text(full)
    FX.write_status(fx, "stask", c, rc=None, s3_result="present")
    refused(c, "its status copy has no return code")
    FX.write_status(fx, "stask", c, rc=0, s3_result="present")
    # rc 0 but the instance never uploaded a result: collected, and unusable
    FX.write_status(fx, "stask", d, rc=0, s3_result="absent")
    (fx / "fr6" / "stask" / (d + ".json")).unlink()
    man.write_text("".join(ln + "\n" for ln in man.read_text().splitlines() if not ln.endswith("  %s.json" % d)
                           or "status/" in ln))
    runs = go()["meta"]["runs"]["stask"]
    assert runs["usable"] == 29 and runs["unusable"] == {d: ["no collected result file"]}


def test_an_unknown_launch_blocks_the_verdict(tmp_path):
    """A record left at "unknown" may have an instance behind it, so a not-run row can't cover it."""
    fx, outd = tmp_path / "fx", tmp_path / "out"
    FX.write_e1b(fx, [1.0] * 48, [1.0] * 48)
    FX.write_fr6(fx, {})
    lp, rid = fx / "fr6" / "launches.json", "fr6_stask_is_prime_s1219"
    doc = json.loads(lp.read_text())
    for r in doc["records"]:
        if r["run_id"] == rid:
            r.update(launch_outcome="unknown", instance_id=None)
    lp.write_text(json.dumps(doc))
    (fx / "DEVIATIONS.md").write_text("```not-run\nNOTRUN %s 2026-12-30 no capacity\n```\n" % rid)
    with pytest.raises(SystemExit, match="%s: its launch outcome is unknown" % rid):
        A.run(fx, outd, free=ENOUGH, sleep=lambda s: None)


def test_not_run_rows_are_strict():
    good = "NOTRUN fr6_stask_is_prime_s1219 2026-12-30 a reason"
    assert A.not_run_rows("```not-run\n%s\n```\n" % good) == ({"fr6_stask_is_prime_s1219"}, [])
    assert A.not_run_rows("no block here\n") == (set(), [])
    for bad in ("NOTRUN fr6_stask_is_prime_s1219 a reason", "NOTRUN fr6_stask_is_prime_s1250 2026-12-30 not planned"):
        assert A.not_run_rows("```not-run\n%s\n```\n" % bad)[1], bad


def test_next_k_never_overwrites(tmp_path):
    assert A.next_k(tmp_path) == 0
    (tmp_path / "fr6_h6_k0.txt").write_text("x")
    assert A.next_k(tmp_path) == 1
    (tmp_path / "fr6_h6_k1.json").write_text("x")
    assert A.next_k(tmp_path) == 2


def test_fixture_rules(tmp_path, monkeypatch):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"x": 1}))
    with pytest.raises(SystemExit, match="lacks"):
        A.load_json(p, fixture=True)
    q = tmp_path / "b.json"
    q.write_text(json.dumps({"synthetic_fixture": "t"}))
    with pytest.raises(SystemExit, match="outside a fixture root"):
        A.load_json(q, fixture=False)
    assert A.load_json(q, fixture=True)[1]["synthetic_fixture"] == "t"
    fake_runs = tmp_path / "runs"            # a stand-in runs/ folder; the real one is never read
    (fake_runs / "fr6").mkdir(parents=True)
    r = fake_runs / "fr6" / "c.json"
    r.write_text(json.dumps({"synthetic_fixture": "t"}))
    monkeypatch.setattr(A, "RUNS", fake_runs)
    with pytest.raises(SystemExit, match="outside a fixture root"):
        A.load_json(r, fixture=True)
    with pytest.raises(SystemExit, match="may not lie under runs"):
        A.run(fake_runs / "fr6", tmp_path / "o", free=ENOUGH)
    with pytest.raises(SystemExit, match="needs --out"):
        A.run(tmp_path, None, free=ENOUGH)


def test_production_refuses_before_the_freeze(tmp_path, monkeypatch):
    """On a draft plan of its own: with the real one locked and the runs in, this call would write the verdict."""
    _no_real_reads(monkeypatch, tmp_path)
    p, s = tmp_path / "PRESPEC.md", tmp_path / "PRESPEC.sha256"
    p.write_bytes(b"DRAFT, NOT FROZEN\n\n# a plan\n")
    s.write_bytes(("%s  PRESPEC.md\n" % A.lf_sha(p.read_bytes())).encode("ascii"))
    monkeypatch.setattr(A, "PRESPEC_PATH", p)
    monkeypatch.setattr(A, "PRESPEC_SHA_PATH", s)
    with pytest.raises(SystemExit, match="still holds a DRAFT marker"):
        A.run(None, None, free=ENOUGH)


def test_usability_reasons():
    plan = J.stage_plan("stask")[0]
    res = FX.fr6_result(plan)
    rec = {"git_commit": FX.COMMIT, "job_sha256": FX.JOB_SHA}
    assert A.usability(plan, res, {"rc": 0}, rec) == []
    assert "final rc is not 0" in A.usability(plan, res, {"rc": 1}, rec)
    assert "no launch record" in A.usability(plan, res, {"rc": 0}, None)
    res2 = FX.fr6_result(plan)
    res2["log"][300]["task"] = plan["task"]
    assert any("LOG rows" in w for w in A.usability(plan, res2, {"rc": 0}, rec))
    res3 = FX.fr6_result(plan)
    res3["fr6"]["switch"] = 150
    assert any("fr6.switch" in w for w in A.usability(plan, res3, {"rc": 0}, rec))
