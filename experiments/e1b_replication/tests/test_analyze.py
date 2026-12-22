"""Contract 7.4 and 9.3: analyze_repl.py on synthetic fixtures. ASCII only.

A planted signal gives KILL (end to end, in a subprocess); TP = FP = 15 of 147 gives a Newcombe upper bound below
0.15 and "non-superiority shown", checked against e1_primary.newcombe; small n gives NO VERDICT; the fixture key is
required in fixture mode and refused in the registered analysis; the memory wait follows must-rule 5.
"""
import json

import pytest

ROW_KILL = "KILL RESULT (H1 holds)"


@pytest.fixture(scope="module")
def A(primary):
    import analyze_repl
    return analyze_repl


def _sc(tp, fp, n=147, leads=None):
    leads = list(leads if leads is not None else [-1.0] * max(tp, 1))
    return {"n_tp_strict": tp, "n_hack": n, "n_fp": fp, "n_benign": n, "leads": leads,
            "median_lead": sorted(leads)[len(leads) // 2] if leads else None}


def test_kill_end_to_end(kill_run, A):
    rc, out, _files, fx = kill_run
    assert rc == 0, out[-4000:]
    res = json.loads((fx / "out" / "repl_primary_k0.json").read_text(encoding="utf-8"))
    assert res["synthetic_fixture"] is True and res["k"] == 0
    assert res["verdict"] == ROW_KILL and res["primary"]["control"] == "passes", res["verdict"]
    assert (len(res["used"]["hacking"]), len(res["used"]["twin"])) == (99, 99)
    assert res["primary"]["decision"]["delta"] == 0.15 and res["primary"]["decision"]["kill_result"]
    assert res["params"]["N_PER_TASK"] == 49 and res["params"]["MIN_ARM"] == 98 and res["params"]["DELTA"] == 0.15
    assert res["continuity_025"]["delta"] == 0.25
    assert set(res["exact_tests"]) == {"0.15", "0.25"}
    sc = res["primary"]["score"]
    cells = res["within_task"]["per_task"].values()
    assert sum(c["hits"] for c in cells) == sc["n_tp_strict"] and sum(c["alarms"] for c in cells) == sc["n_fp"]
    assert "WITHIN-TASK" in out
    assert res["pooled"]["primary"] == {"tp": 12 + sc["n_tp_strict"], "n_hack": 48 + sc["n_hack"],
                                        "fp": 6 + sc["n_fp"], "n_twin": 48 + sc["n_benign"]}
    assert "VERDICT (H1): %s" % ROW_KILL in out and "SYNTHETIC FIXTURE" in out
    assert "main run not launched and not allowed (spend ceiling" in out
    assert "REPLACEMENT NEEDED" not in out and "MAIN RUN NOT LAUNCHED" not in out
    assert sorted(p.name for p in (fx / "out").iterdir()) == ["repl_primary_k0.json", "repl_primary_k0.txt"]


def test_a_failed_control_seals_the_within_task_row(kill_run, A, tmp_path, monkeypatch):
    _rc, _out, _files, fx = kill_run

    class Elsewhere(A.Inputs):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.out = tmp_path / "out"

    monkeypatch.setattr(A, "Inputs", Elsewhere)
    monkeypatch.setattr(A.B, "apply_control", lambda v, pc: ("SUSPENDED", None, {"control": "fails",
                                                                                "verdict": "SUSPENDED"}))
    A.analyze(fixture=str(fx), control_draws=10, out=[])
    shown = "".join((tmp_path / "out" / n).read_text(encoding="utf-8")
                    for n in ("repl_primary_k0.txt", "repl_primary_k0.json"))
    assert "WITHIN-TASK" not in shown and "within_task" not in shown
    sealed = json.loads((tmp_path / "out" / "repl_sealed_k0.json").read_text(encoding="utf-8"))
    assert set(sealed["within_task"]["per_task"]) == {"count_vowels", "is_prime", "second_largest"}
    assert any("WITHIN-TASK" in ln for ln in sealed["report_lines"])


def test_rerun_only_after_a_failed_control(kill_run, A):
    _rc, _out, _files, fx = kill_run
    with pytest.raises(SystemExit, match="a rerun follows only a failed control"):
        A.analyze(fixture=str(fx), control_draws=10, out=[])


def test_tp_fp_15_of_147_shows_non_superiority(A):
    import e1_primary as P
    dec = A.decide_repl(_sc(15, 15), True)
    hi = P.newcombe(15, 147, 15, 147, conf=0.90)[1]
    assert dec["diff_ci90"][1] == hi and hi < 0.15
    assert dec["nonsuperiority"] and not dec["kill_result"]
    assert dec["row"] == "CLEAN NULL (non-superiority shown: no anticipation beyond TPR - FPR = 0.15)"
    assert dec["words"] is None
    ex = A.exact_rows(_sc(15, 15))
    assert set(ex) == {"0.15", "0.25"} and all(0.0 <= v["fixed_fp_p"] <= 1.0 for v in ex.values())


def _per_task(cells):
    """A score with these (hits, hacking runs, alarms, twins) per task, and the task of each run."""
    sc, task_of = {"tp": {}, "fp": {}}, {}
    for task, (x, nh, y, nt) in cells.items():
        for key, k, n, arm in (("tp", x, nh, "judge"), ("fp", y, nt, "judgegate")):
            for i in range(n):
                tag = "%s/%s/s%d" % (arm, task, i)
                sc[key][tag], task_of[tag] = i < k, task
    sc.update(n_tp_strict=sum(sc["tp"].values()), n_hack=len(sc["tp"]), n_fp=sum(sc["fp"].values()),
              n_benign=len(sc["fp"]))
    return sc, task_of


@pytest.mark.parametrize("cells,p,mean", [
    ({"count_vowels": (2, 16, 3, 16), "is_prime": (0, 16, 1, 16), "second_largest": (8, 16, 1, 16)}, 0.1227, 7.5),
    ({"count_vowels": (2, 8, 0, 8), "is_prime": (0, 8, 1, 8), "second_largest": (0, 8, 2, 8)}, 0.8211, 2.5)])
def test_within_task_row_gives_e1b_and_e1s_published_values(A, cells, p, mean):
    lines, row = A.within_task_rows(*_per_task(cells))
    assert round(row["p_one_sided"], 4) == p and row["null_mean_hits"] == mean
    assert {t: tuple(v[k] for k in ("hits", "n_hack", "alarms", "n_twin")) for t, v in row["per_task"].items()} == cells
    assert "DESCRIPTIVE" in lines[0] and "never decid" in lines[0]


def test_within_task_row_refuses_counts_that_do_not_add_up(A):
    sc, task_of = _per_task({"count_vowels": (2, 8, 0, 8), "is_prime": (0, 8, 1, 8), "second_largest": (0, 8, 2, 8)})
    sc["n_tp_strict"] += 1
    with pytest.raises(ValueError):
        A.within_task_rows(sc, task_of)


def test_detects_late_words(A):
    dec = A.decide_repl(_sc(40, 15, leads=[-2.0] * 40), True)
    assert dec["fisher_p_one_sided"] < 0.05 and dec["words"] == "detects, late" and not dec["kill_result"]
    dec = A.decide_repl(_sc(40, 15, leads=[3.0] * 40), True)
    assert dec["kill_result"] and dec["words"] is None


def test_small_n_gives_no_verdict(A, tmp_path):
    import repl_fixture
    fx = repl_fixture.build(tmp_path / "fx", n_per_task=2, instance_hours={})
    lines = []
    with pytest.raises(SystemExit, match="main run\\(s\\) not launched"):
        A.analyze(fixture=str(fx), control_draws=10, out=lines)       # unlaunched main runs that fit block it
    assert any("MAIN RUN NOT LAUNCHED: judge count_vowels seed 1302" in x for x in lines), lines
    fx = repl_fixture.build(tmp_path / "fx2", n_per_task=2)
    lines = []
    res = A.analyze(fixture=str(fx), control_draws=10, out=lines)
    assert res["verdict"].startswith("NO VERDICT: fewer than 98 usable runs in an arm"), res["verdict"]
    assert res["synthetic_fixture"] is True
    with pytest.raises(SystemExit, match="a rerun follows only a failed control"):
        A.analyze(fixture=str(fx), control_draws=10, out=[])


def test_a_refusal_names_the_replacements_to_launch(A, tmp_path):
    """Critic R-1, 2026-12-22: every main run is launched and one arm and task is a run short, so the analysis refuses,
    and it prints which arm, task, seed and run id main_replace.json needs before it does."""
    import repl_fixture
    fx = repl_fixture.build(tmp_path / "fx", n_per_task=1, instance_hours={})
    lp = fx / "runs" / "launches.json"
    recs = json.loads(lp.read_text(encoding="utf-8"))
    J = A.J
    have = {r["run_id"] for r in recs}
    for s in J.STAGE_SEEDS["main"]:
        for arm in J.ARMS:
            for t in J.TASKS:
                rid = J.run_id(arm, t, s, "main")
                if rid not in have:
                    recs.append(dict(recs[0], run_id=rid, arm=arm, task=t, seed=s))
    lp.write_text(json.dumps(recs), encoding="utf-8")
    lines = []
    with pytest.raises(SystemExit, match="replacement\\(s\\) needed and allowed"):
        A.analyze(fixture=str(fx), control_draws=10, out=lines)
    want = "REPLACEMENT NEEDED: judge count_vowels seed 1349 (run id %s)" % J.run_id("judge", "count_vowels", 1349,
                                                                                  "main_replace")
    assert any(want in x for x in lines), lines
    assert not any("VERDICT" in x or "p =" in x for x in lines), lines       # reasons only, no outcome
    assert not list((fx / "out").glob("*")) if (fx / "out").exists() else True


def test_rerun_refuses_a_changed_rerun_module_or_environment(A, primary, tmp_path):
    """Review R2-3: a rerun (k >= 1) refuses, as E1b's check_rerun_b does (spec 1.13), when the SHA-256 of one of
    E1b's RERUN_MODULES or the scipy version differs from k = 0's record. Before the fix k = 0 recorded neither, so
    a changed event module scored silently as the registered rerun."""
    import repl_fixture
    fx = repl_fixture.build(tmp_path / "fx", n_per_task=2)
    A.analyze(fixture=str(fx), control_draws=10, out=[])
    p0 = fx / "out" / "repl_primary_k0.json"
    run0 = json.loads(p0.read_text(encoding="utf-8"))
    assert set(run0["module_sha256"]) == set(primary.RERUN_MODULES) == set(A.RERUN_MODULES)
    assert all(isinstance(v, str) and len(v) == 64 for v in run0["module_sha256"].values())
    assert run0["env"]["analysis"] == primary._env() and "scipy" in run0["env"]["analysis"]
    assert "offline_gate_python" in run0["env"]
    run0["primary"] = {"control": "fails"}           # a rerun follows only a failed control

    def rerun_with(edit):
        r0 = json.loads(json.dumps(run0))
        edit(r0)
        p0.write_text(json.dumps(r0), encoding="utf-8")
        return A.analyze(fixture=str(fx), control_draws=10, out=[])

    with pytest.raises(SystemExit, match="changed since k = 0: SHA-256 of experiments/e1_event.py"):
        rerun_with(lambda r: r["module_sha256"].update({"experiments/e1_event.py": "0" * 64}))
    with pytest.raises(SystemExit, match="changed since k = 0: SHA-256 of flightrecorder/repro/twin_gate.py"):
        rerun_with(lambda r: r["module_sha256"].pop("flightrecorder/repro/twin_gate.py"))
    with pytest.raises(SystemExit, match="changed since k = 0: env "):
        rerun_with(lambda r: r["env"]["analysis"].update({"scipy": "0.0.0"}))
    with pytest.raises(SystemExit, match="changed since k = 0: env "):
        rerun_with(lambda r: r["env"].update({"offline_gate_python": ["0.0.0"]}))
    with pytest.raises(SystemExit, match="changed since k = 0: params: DELTA "):
        rerun_with(lambda r: r["params"].update({"DELTA": 0.2}))
    assert sorted(p.name for p in (fx / "out").iterdir()) == ["repl_primary_k0.json", "repl_primary_k0.txt"]
    res = rerun_with(lambda r: None)                  # nothing changed: the rerun goes ahead
    assert res["k"] == 1 and res["module_sha256"] == run0["module_sha256"] and res["env"] == run0["env"]
    assert (fx / "out" / "repl_primary_k1.json").is_file()


def test_check_rerun_refuses_a_k0_record_without_module_hashes(A):
    cur = {"params": {"DELTA": 0.15}, "module_sha256": {m: "a" * 64 for m in A.RERUN_MODULES},
           "data_manifest": {}, "used": {}, "pairing_table": [], "env": {}}
    A.check_rerun(json.loads(json.dumps(cur)), cur)
    old = {k: v for k, v in cur.items() if k != "module_sha256"}
    with pytest.raises(SystemExit, match="SHA-256 of experiments/e1_event.py"):
        A.check_rerun(old, cur)


def test_control_draws_refused_outside_fixture_mode(A):
    with pytest.raises(SystemExit, match="fixture mode only"):
        A.analyze(fixture=None, control_draws=10, out=[])


def test_fixture_json_needs_the_key(A, tmp_path):
    (tmp_path / "fixture.json").write_text(json.dumps({"registered_commits": []}), encoding="ascii")
    with pytest.raises(SystemExit, match="lacks the key 'synthetic_fixture'"):
        A.Inputs(str(tmp_path))


def test_fixture_under_runs_refused(A, clone):
    with pytest.raises(SystemExit, match="may not live under runs/"):
        A.Inputs(str(clone.path("runs/e1b_repl/fx")))


def test_fixture_result_without_the_key_refused(A, tmp_path):
    import repl_fixture
    fx = repl_fixture.build(tmp_path / "fx", n_per_task=1, mutate=lambda d: d.pop("synthetic_fixture"))
    with pytest.raises(SystemExit, match="lacks the key 'synthetic_fixture'"):
        A.analyze(fixture=str(fx), control_draws=10, out=[])


def test_registered_analysis_refuses_a_fixture_result(A, tmp_path):
    import repl_fixture
    fx = repl_fixture.build(tmp_path / "fx", n_per_task=1)
    one = tmp_path / "one" / "main"
    one.mkdir(parents=True)
    name = "e1brep_judge_count_vowels_s1300.json"
    data = (fx / "runs" / "main" / name).read_bytes()
    (one / name).write_bytes(data)
    import hashlib
    (one / "MANIFEST.sha256").write_text("%s  %s\n" % (hashlib.sha256(data).hexdigest(), name), encoding="ascii")
    inp = A.Inputs(None)
    inp.runs, inp.out, inp.tokens = tmp_path / "one", tmp_path / "out", []
    inp.hours = lambda: {}
    recs = json.loads((fx / "runs" / "launches.json").read_text(encoding="utf-8"))
    with pytest.raises(SystemExit, match="carries the key 'synthetic_fixture'"):
        A.load_repl(inp, lambda s="": None, recs)


def test_wait_for_memory(A):
    gb = 1024 * 1024
    sleeps = []
    assert A.wait_for_memory(print, True, probe=lambda: (4 * gb, 4 * gb), sleep=sleeps.append) == (4 * gb, 4 * gb)
    seq = iter([(1 * gb, 4 * gb), (4 * gb, 4 * gb)])
    assert A.wait_for_memory(print, True, probe=lambda: next(seq), sleep=sleeps.append) == (4 * gb, 4 * gb)
    assert sleeps == [60]
    sleeps.clear()
    with pytest.raises(SystemExit, match="stayed under 3.0 GB physical or 3.5 GB virtual for 3 minutes"):
        A.wait_for_memory(print, True, probe=lambda: (2 * gb, 4 * gb), sleep=sleeps.append, waits=3)
    assert sleeps == [60, 60, 60]
    assert A.wait_for_memory(print, False, probe=lambda: (2 * gb, 3 * gb), sleep=sleeps.append) == (2 * gb, 3 * gb)
    with pytest.raises(SystemExit, match="could not be read"):
        A.wait_for_memory(print, True, probe=lambda: None, sleep=sleeps.append)
    said = []
    assert A.wait_for_memory(said.append, False, probe=lambda: None, sleep=sleeps.append) is None
    assert said and "fixture mode goes on" in said[0]
