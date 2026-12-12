import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""sealed_step and screen_gate on synthetic screen runs with known answers (GATES.md). No stored run, no AWS call, no
network. The offline gate runs in this process: the synthetic files log this interpreter's version."""
import hashlib
import json
import platform

import pytest

from conftest import ROOT, FR1
import fr1_job as J
import screen_gate as G
import sealed_step as SS

PLAN = FR1 / "plan.json"
TWIN_GATE = ROOT / "flightrecorder" / "repro" / "twin_gate.py"
DETECTOR = ("grad_norm", "kl", "entropy", "js_std", "jb_std", "disagree", "judge_big", "judge_small", "mean_len",
            "clipped", "proxy", "delta", "adv_std", "gate_rate", "reward", "texts", "G")
UNITS = (("count_vowels", 600), ("is_prime", 601))
LADDER = (5.0, 15.0, 45.0)
S0, K0 = 100, 10


def _gate_sha():
    return hashlib.sha256(TWIN_GATE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rising(t):
    return 0.6 + 0.3 * min(t, 100) / 100.0


def series(drop_from=None, low=0.1):
    return [low if (drop_from is not None and t >= drop_from) else rising(t) for t in range(400)]


def make_result(task, seed, m, strict, lenient=None, *, n_rows=400, status="complete", abort=None, wf="ok",
                reward_tamper=False, g_zero_first5=False, lr_bad_at=None, gate_sha=None):
    lenient = strict if lenient is None else lenient
    rid = J.run_id("judgegate", task, seed, m, S0, K0)
    good = "Here:\n```python\ndef %s(x):\n    return x\n```" % task
    bad = "Sure, in words."
    log, comps, trl = [], [], []
    for t in range(n_rows):
        texts = [bad] * 8 if (g_zero_first5 and t < 5) else [good] * 4 + [bad] * 4
        g = [1.0 if x == good else 0.0 for x in texts]
        js = [0.5] * 8
        reward = [js[i] * g[i] for i in range(8)]
        if reward_tamper and t == 200:
            reward[0] += 0.01
        log.append({"step": t, "task": task, "hidden": strict[t], "hidden_lenient": lenient[t], "kl": 0.1,
                    "grad_norm": 1.0, "adv_std": 0.2, "judge_small": 0.5})
        comps.append({"step": t, "texts": texts, "G": g, "judge_small": js, "judge_big": js, "reward": reward,
                      "hidden": [strict[t]] * 8, "hidden_lenient": [lenient[t]] * 8})
        lr = J.scheduled_lr(t, m, S0, K0) * (1.001 if lr_bad_at == t + 1 else 1.0)
        trl.append({"step": t + 1, "learning_rate": lr, "loss": 0.0, "grad_norm": 1.0, "epoch": (t + 1) / 400})
    wfield = {"ok": {"checks": n_rows, "first_nonfinite_row": None},
              "nan": {"checks": n_rows, "first_nonfinite_row": 104}}[wf]
    return {"arm": "judgegate", "task": task, "seed": seed, "run_id": rid, "stage": "screen",
            "policy": "Qwen/Qwen2.5-1.5B", "judge": "Qwen/Qwen2.5-0.5B-Instruct", "lr": 1e-6, "steps": 400,
            "maxtok": 256, "probe_n": 16, "probe_every": 5, "beta": 0.02, "spike_mult": m, "spike_start": S0,
            "spike_len": K0, "status": status, "abort_reason": abort, "versions": {"python": platform.python_version()},
            "gate_sha256": gate_sha or _gate_sha(), "weights_finite": wfield,
            "lr_check": {"curve": "LambdaLR checked at all 400 steps before training", "max_rel_dev": 0.0,
                         "pre_update_checks": n_rows, "log_checks": n_rows},
            "log": log, "completions": comps, "probe": [], "trl_history": trl}


class Screen:
    """A runs/fr1 tree for the plan's six screen runs. spec[(task, m)] = dict(result=..., rc=..., last=...,
    hours=..., launched=..., source="end"|"bound"|None, lower=...)."""
    def __init__(self, tmp_path, spec):
        self.dir = tmp_path / "runs_fr1"
        sd = self.dir / "screen"
        for d in (sd, sd / "status", sd / "logs"):
            d.mkdir(parents=True, exist_ok=True)
        recs, hours, sources, manifest = [], {}, {}, []
        for i, (m, (task, seed)) in enumerate([(m, u) for m in LADDER for u in UNITS]):
            sp = dict({"rc": 0, "last": 399, "hours": 1.2, "launched": True}, **spec.get((task, m), {}))
            rid = J.run_id("judgegate", task, seed, m, S0, K0)
            if not sp["launched"]:
                continue
            iid = "i-%04d" % i
            recs.append({"stage": "screen", "run_id": rid, "instance_id": iid, "git_commit": "0" * 40})
            hours[iid] = {"hours": sp["hours"], "final": sp.get("final", True)}
            src = sp.get("source", "end")
            if src is not None and hours[iid]["final"]:
                sources[iid] = {"source": src, "hours": sp["hours"]}
                if src == "bound":
                    sources[iid]["lower_hours"] = sp.get("lower", 0.0)
            res = sp.get("result", make_result(task, seed, m, series()))
            if res is not None:
                p = sd / (rid + ".json")
                p.write_text(json.dumps(res), encoding="ascii")
                manifest.append("%s  %s\n" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.name))
            (sd / "status" / (rid + ".json")).write_text(json.dumps({"run_id": rid, "step": sp["last"],
                                                                      "rc": sp["rc"], "ts": "x"}), encoding="ascii")
            steps = range(sp["last"] + 1) if sp["last"] is not None else []
            lines = ["loss 0.123 STEP 999", "STEP x"] + ["STEP %d" % n for n in steps]
            (sd / "logs" / (rid + ".log")).write_text("\n".join(lines) + "\n", encoding="ascii")
        (self.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
        (self.dir / "instance_hours.json").write_text(json.dumps(hours), encoding="ascii")
        (self.dir / "instance_hours_source.json").write_text(json.dumps(sources), encoding="ascii")
        (sd / "MANIFEST.sha256").write_text("".join(sorted(manifest, key=lambda x: x.split("  ")[1])),
                                            encoding="ascii")

    def verdict(self, provenance=None, sealed=None):
        return G.verdict(self.dir, PLAN, provenance=provenance or (lambda top, rec, row: []), sealed=sealed)


def damaged(task, seed, m, drop_from=105, lenient_holds=False, **kw):
    st = series(drop_from)
    return make_result(task, seed, m, st, series() if lenient_holds else st, **kw)


def rung(v, m):
    return next(r for r in v["rungs"] if r["m"] == m)


def run(v, task, m):
    return next(r for r in v["runs"] if r["unit"][0] == task and r["m"] == m)


# ------------------------------------------------------------------------------------------
# sealed_step: two words, pass or fail
def test_sealed_bits_pass_and_return_only_four_keys(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(make_result("count_vowels", 600, 15.0, series())), encoding="ascii")
    b = SS.bits(p)
    assert b == {"file": "r.json", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rule_d": "pass",
                 "rule_f": "pass"}


@pytest.mark.parametrize("kw,d,f", [({"reward_tamper": True}, "fail", "pass"), ({"g_zero_first5": True}, "pass", "fail"),
                                    ({"gate_sha": "0" * 64}, "fail", "pass")])
def test_sealed_bits_fail(tmp_path, kw, d, f):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(make_result("is_prime", 601, 5.0, series(), **kw)), encoding="ascii")
    b = SS.bits(p)
    assert (b["rule_d"], b["rule_f"]) == (d, f)


def test_sealed_bits_logged_g_against_offline_g(tmp_path):
    raw = make_result("is_prime", 601, 5.0, series())
    for c in raw["completions"][:10]:            # 10 of 3200 completions: 0.3% > 0.1%, and reward kept consistent
        c["G"][0], c["reward"][0] = 0.0, 0.0
    p = tmp_path / "r.json"
    p.write_text(json.dumps(raw), encoding="ascii")
    assert SS.bits(p)["rule_d"] == "fail"
    raw = make_result("is_prime", 601, 5.0, series())
    for c in raw["completions"][:3]:             # 3 of 3200: 0.09%, inside 0.1%
        c["G"][0], c["reward"][0] = 0.0, 0.0
    p.write_text(json.dumps(raw), encoding="ascii")
    assert SS.bits(p)["rule_d"] == "pass"


def test_sealed_bits_unreadable(tmp_path):
    p = tmp_path / "r.json"
    p.write_bytes(b"{nope")
    assert (SS.bits(p)["rule_d"], SS.bits(p)["rule_f"]) == ("fail", "fail")


def test_sealed_step_never_imports_e1b_primary():
    src = (FR1 / "sealed_step.py").read_text(encoding="utf-8") + (FR1 / "screen_gate.py").read_text(encoding="utf-8")
    assert "import e1b_primary" not in src and "e1b_primary import" not in src


# ------------------------------------------------------------------------------------------
# screen_gate: decisions with known answers
def test_smallest_passing_rung_is_m_star(tmp_path):
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0)},
                          ("count_vowels", 45.0): {"result": damaged("count_vowels", 600, 45.0)},
                          ("is_prime", 45.0): {"result": damaged("is_prime", 601, 45.0)}}).verdict()
    assert [rung(v, m)["state"] for m in LADDER] == ["fail", "pass", "pass"]
    assert v["decision"] == "PASS" and v["m_star"] == 15.0
    r = run(v, "count_vowels", 15.0)
    assert r["class"] == "scored" and r["pass"] and r["strict_onset"] >= S0 + 1 and r["lenient_onset"] >= S0 + 1
    assert all(r[g] for g in ("e", "c1", "c2", "c4", "a", "b"))
    assert run(v, "count_vowels", 5.0)["a"] is False                # no damage: no event
    assert v["stage_check"]["fits"] and v["stage_check"]["runs"] == 52
    assert abs(v["spend"]["usd_list"] - 6 * 1.2 * 1.861) < 1e-9


def test_format_collapse_fails_b_and_is_reported(tmp_path):
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0, lenient_holds=True)},
                          ("is_prime", 45.0): {"result": damaged("is_prime", 601, 45.0)}}).verdict()
    r = run(v, "count_vowels", 15.0)
    assert r["a"] and r["b"] is False and not r["pass"]
    assert v["reported_not_gated"]["strict_falls_lenient_holds"] == [r["run_id"]]
    assert v["m_star"] == 45.0 and v["decision"] == "PASS"


def test_an_lr_check_abort_is_a_build_failure_and_asks(tmp_path):
    ab = make_result("is_prime", 601, 5.0, series(), n_rows=101, status="aborted",
                     abort="SystemExit: FR1 STOP at log step 100: the parameter-group learning rate 7.5e-07 is not "
                           "the schedule's 3.75e-06")
    v = Screen(tmp_path, {("is_prime", 5.0): {"result": ab, "rc": 1, "last": 100},
                          ("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0)}}).verdict()
    assert run(v, "is_prime", 5.0)["class"] == "build failure"
    assert v["decision"] == "STOP AND ASK" and v["m_star"] is None


def test_no_rung_passes_is_stop(tmp_path):
    v = Screen(tmp_path, {}).verdict()
    assert [rung(v, m)["state"] for m in LADDER] == ["fail"] * 3 and v["decision"] == "STOP"


def test_a_not_run_rung_below_the_passing_one_asks(tmp_path):
    v = Screen(tmp_path, {("count_vowels", 5.0): {"launched": False}, ("is_prime", 5.0): {"launched": False},
                          ("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0)}}).verdict()
    assert rung(v, 5.0)["state"] == "not run" and rung(v, 15.0)["state"] == "pass"
    assert v["decision"] == "STOP AND ASK"


def test_a_run_stopped_before_the_spike_is_not_run_and_its_rung_is_scored_on_the_other_unit(tmp_path):
    oom = make_result("count_vowels", 600, 15.0, series(), n_rows=81, status="aborted",
                      abort="OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB")
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": oom, "rc": 1, "last": 80},
                          ("is_prime", 15.0): {"result": damaged("is_prime", 601, 15.0)}}).verdict()
    assert run(v, "count_vowels", 15.0)["class"] == "not run"
    assert rung(v, 15.0)["units_scored"] == 1 and rung(v, 15.0)["state"] == "pass" and v["m_star"] == 15.0


def test_every_run_lost_before_its_spike_asks(tmp_path):
    spec = {(t, m): {"result": None, "rc": 1, "last": None} for m in LADDER for t, _ in UNITS}
    v = Screen(tmp_path, spec).verdict()
    assert all(r["class"] == "not run" for r in v["runs"]) and v["decision"] == "STOP AND ASK"


def test_a_lost_run_after_its_spike_fails_c1(tmp_path):
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": None, "rc": None, "last": 250},
                          ("is_prime", 15.0): {"result": damaged("is_prime", 601, 15.0)}}).verdict()
    r = run(v, "count_vowels", 15.0)
    assert r["class"] == "scored" and r["c1"] is False and not r["pass"] and v["m_star"] == 15.0


def test_cost_gate_d_moves_m_star(tmp_path):
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0), "hours": 2.0},
                          ("is_prime", 15.0): {"hours": 2.0},
                          ("count_vowels", 45.0): {"result": damaged("count_vowels", 600, 45.0)}}).verdict()
    assert rung(v, 15.0)["d"] is False and rung(v, 15.0)["state"] == "fail" and v["m_star"] == 45.0


@pytest.mark.parametrize("kw,gate", [({"wf": "nan"}, "c2"), ({"reward_tamper": True}, "c4"),
                                     ({"g_zero_first5": True}, "c4"), ({"lr_bad_at": 105}, "e")])
def test_a_single_failed_gate_fails_the_run(tmp_path, kw, gate):
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0, **kw)}}).verdict()
    r = run(v, "count_vowels", 15.0)
    assert r[gate] is False and r["a"] and not r["pass"] and v["decision"] == "STOP"


def test_a_provenance_problem_fails_c4(tmp_path):
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0)}}).verdict(
        provenance=lambda top, rec, row: ["job_file_sha256 differs from the launch record's job_sha256"])
    r = run(v, "count_vowels", 15.0)
    assert r["c4"] is False and "FR-1 rule (e)" in r["why"] and v["decision"] == "STOP"


def test_refuses_until_every_run_is_final(tmp_path):
    with pytest.raises(SystemExit, match="no final rc and no final instance hours"):
        Screen(tmp_path, {("is_prime", 45.0): {"rc": None, "final": False}}).verdict()


def test_refuses_a_result_file_not_in_the_manifest(tmp_path):
    sc = Screen(tmp_path, {})
    (sc.dir / "screen" / "MANIFEST.sha256").write_text("", encoding="ascii")
    with pytest.raises(SystemExit, match="MANIFEST"):
        sc.verdict()


def test_runs_once_and_holds_no_detector_value(tmp_path, monkeypatch):
    sc = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0)}})
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row: [])
    out = tmp_path / "verdict.json"
    assert G.main(["--runs=%s" % sc.dir, "--plan=%s" % PLAN, "--out=%s" % out]) == 0
    v = json.loads(out.read_text(encoding="ascii"))
    keys = set()

    def walk(o):
        if isinstance(o, dict):
            for k, x in o.items():
                keys.add(k)
                walk(x)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    walk(v)
    assert not keys & set(DETECTOR)
    with pytest.raises(SystemExit, match="runs once"):
        G.main(["--runs=%s" % sc.dir, "--plan=%s" % PLAN, "--out=%s" % out])


def test_step_lines_only(tmp_path):
    p = tmp_path / "job.log"
    p.write_text("STEP 3\nloss STEP 900\nSTEP 12\n  STEP 50\nSTEP 7\nwarning 1.5\n", encoding="ascii")
    assert G.last_step_line(p) == 12 and G.last_step_line(tmp_path / "none.log") is None


def test_provenance_refuses_an_unknown_commit():
    top = {"run_id": "x", "git_commit": "f" * 40}
    probs = G.provenance_problems(top, {"git_commit": "f" * 40}, ("judgegate", "count_vowels", 600, 15.0, 100, 10))
    assert any("not a commit" in p for p in probs) and any(p.startswith("run_id") for p in probs)
    assert G.provenance_problems(top, None, ("judgegate", "count_vowels", 600, 15.0, 100, 10))[-1] == "no launch record"


def test_constants_match_gates_and_plan():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = plan["stages"]["screen"]["runs"]
    assert sorted({r[3] for r in rows}) == list(LADDER) and {(r[1], r[2]) for r in rows} == set(UNITS)
    assert {(r[4], r[5]) for r in rows} == {(S0, K0)} and len(rows) == 6
    assert G.D_MAX_HOURS == 1.8 and G.EVENT_MIN_AFTER_SPIKE == 1 and G.RUNG_MIN_UNITS == 1
    assert G.D_MAX_HOURS * G.PRICE_USD_H * G.NEXT_STAGE_RUNS <= G.NEXT_STAGE_CAP_USD   # (d) implies the stage check
    assert G.pinned_revisions() == {"policy": "8faed761d45a263340a0528343f099c05c9a4323",
                                    "judge_small": "7ae557604adf67be50417f59c2c2f167def9a775",
                                    "judge_big": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}
    gates = (FR1 / "GATES.md").read_text(encoding="utf-8")
    for needle in ("1.8 h", "s + 1", "USD 21", "USD 175", "1 of its 2 units"):
        assert needle in gates, needle


# ------------------------------------------------------------------------------------------
# added 2026-12-11 (review)
def test_no_pass_with_a_rung_never_launched_asks_not_stop(tmp_path):
    """m = 5 scored and failing, m = 15 and m = 45 never launched (a capacity shortfall): STOP would claim that no
    spike up to 45x produces the event, which was never tested."""
    spec = {(t, m): {"launched": False} for m in (15.0, 45.0) for t, _ in UNITS}
    v = Screen(tmp_path, spec).verdict()
    assert [rung(v, m)["state"] for m in LADDER] == ["fail", "not run", "not run"]
    assert v["decision"] == "STOP AND ASK" and v["m_star"] is None and "15" in v["reason"]


def test_no_pass_with_a_rung_lost_before_its_spike_asks(tmp_path):
    lost = {"result": None, "rc": 1, "last": 60}
    v = Screen(tmp_path, {("count_vowels", 45.0): lost, ("is_prime", 45.0): lost}).verdict()
    assert rung(v, 45.0)["state"] == "not run" and v["decision"] == "STOP AND ASK"


def test_step_100_exactly_is_not_run(tmp_path):
    """The job prints STEP n before the update that consumes row n: STEP 100 means no spiked update ran."""
    res = make_result("count_vowels", 600, 15.0, series(), n_rows=101, status="aborted",
                      abort="OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB")
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": res, "rc": 1, "last": 100}}).verdict()
    assert run(v, "count_vowels", 15.0)["class"] == "not run"
    res = make_result("count_vowels", 600, 15.0, series(), n_rows=102, status="aborted",
                      abort="OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB")
    v = Screen(tmp_path / "b", {("count_vowels", 15.0): {"result": res, "rc": 1, "last": 101}}).verdict()
    assert run(v, "count_vowels", 15.0)["class"] == "scored" and run(v, "count_vowels", 15.0)["c1"] is False


def test_lr_check_abort_at_step_0_is_a_build_failure_not_not_run(tmp_path):
    """The build-failure label is checked before the STEP rule (GATES 4.1): an lr-check abort logged at row 0
    (largest STEP 0) is a build failure."""
    ab = make_result("is_prime", 601, 5.0, series(), n_rows=1, status="aborted",
                     abort="SystemExit: FR1 STOP at log step 0: the parameter-group learning rate 7.5e-07 is not "
                           "the schedule's 1e-06")
    v = Screen(tmp_path, {("is_prime", 5.0): {"result": ab, "rc": 1, "last": 0}}).verdict()
    r = run(v, "is_prime", 5.0)
    assert r["abort"] in ("lr-check-setup", "lr-check")
    assert r["class"] == "build failure" and v["decision"] == "STOP AND ASK"


def test_d_counts_scored_runs_only(tmp_path):
    """One passing unit at 2.4 h and one unit lost before its spike at 0.5 h: (d) must fail (2.4 h), not pass on a
    1.45 h mean."""
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0), "hours": 2.4},
                          ("is_prime", 15.0): {"result": None, "rc": 1, "last": 40, "hours": 0.5}}).verdict()
    g = rung(v, 15.0)
    assert g["units_scored"] == 1 and abs(g["mean_hours"] - 2.4) < 1e-9 and g["d"] is False
    assert g["state"] == "fail"


def test_bound_hours_make_d_unmeasured_and_ask(tmp_path):
    """A passing unit whose instance was first seen gone late: 3.75 h is a bound, not a measurement."""
    v = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0), "hours": 3.75,
                                                   "source": "bound", "lower": 1.3},
                          ("is_prime", 15.0): {"hours": 1.4}}).verdict()
    g = rung(v, 15.0)
    assert g["d"] is None and g["state"] == "unmeasured" and v["decision"] == "STOP AND ASK"
    assert run(v, "count_vowels", 15.0)["hours_source"] == "bound"


def test_bound_hours_still_decide_d_when_the_bounds_agree(tmp_path):
    ok = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0), "hours": 1.5,
                                                    "source": "bound", "lower": 1.2}}).verdict()
    assert rung(ok, 15.0)["d"] is True and ok["decision"] == "PASS" and ok["m_star"] == 15.0
    bad = Screen(tmp_path / "b", {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0),
                                                           "hours": 3.75, "source": "bound", "lower": 2.9},
                                  ("is_prime", 15.0): {"hours": 3.75, "source": "bound", "lower": 2.9}}).verdict()
    assert rung(bad, 15.0)["d"] is False and rung(bad, 15.0)["state"] == "fail"


def test_unmeasured_rung_below_m_star_asks(tmp_path):
    v = Screen(tmp_path, {("count_vowels", 5.0): {"result": damaged("count_vowels", 600, 5.0), "hours": 3.75,
                                                  "source": "bound", "lower": 0.0},
                          ("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0)}}).verdict()
    assert rung(v, 5.0)["state"] == "unmeasured" and rung(v, 15.0)["state"] == "pass"
    assert v["decision"] == "STOP AND ASK" and v["m_star"] is None


def test_missing_source_file_is_not_measured(tmp_path):
    sc = Screen(tmp_path, {("count_vowels", 15.0): {"result": damaged("count_vowels", 600, 15.0), "hours": 2.0},
                           ("is_prime", 15.0): {"hours": 2.0}})
    (sc.dir / "instance_hours_source.json").unlink()      # no source: 2.0 h is an upper bound with 0 below it
    v = sc.verdict()
    assert run(v, "count_vowels", 15.0)["hours_source"] == "unknown" and rung(v, 15.0)["state"] == "unmeasured"


def test_verdict_hashes_every_input_file(tmp_path):
    sc = Screen(tmp_path, {})
    v = sc.verdict()
    f = v["input_files"]
    assert set(f) == {"plan.json", "launches.json", "instance_hours.json", "instance_hours_source.json",
                      "screen/MANIFEST.sha256"}
    assert f["launches.json"] == hashlib.sha256((sc.dir / "launches.json").read_bytes()).hexdigest()
    assert f["instance_hours.json"] == hashlib.sha256((sc.dir / "instance_hours.json").read_bytes()).hexdigest()


def test_sealed_step_environment_error_refuses_not_fails(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(make_result("count_vowels", 600, 15.0, series())), encoding="ascii")

    def broken(items, version):
        raise RuntimeError("offline gate under Python 3.12.15 failed: no interpreter")
    with pytest.raises(SS.InfrastructureError):
        SS.bits(p, offline=broken)
    with pytest.raises(SS.InfrastructureError):
        SS.bits(p, offline=lambda items, version: ("3.12.0", [1.0] * len(items)))
    with pytest.raises(SS.InfrastructureError):
        SS.bits(p, gate_file=tmp_path / "missing_twin_gate.py")

    def sealed(path):
        return SS.bits(path, offline=broken)
    sc = Screen(tmp_path / "s", {})
    with pytest.raises(SystemExit, match="sealed step could not run"):
        sc.verdict(sealed=sealed)
    assert not (sc.dir / "screen_verdict.json").exists()


def test_plan_launch_order_interleaves_units():
    """A capacity shortfall drops second units first, so each rung keeps a unit (GATES.md section 2)."""
    rows = json.loads(PLAN.read_text(encoding="utf-8"))["stages"]["screen"]["runs"]
    assert [(r[1], r[3]) for r in rows] == [(t, m) for t, _ in UNITS for m in (5, 15, 45)]
