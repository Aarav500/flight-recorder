"""j6_registry.py: the 57 runs, their order and reruns, the packing and bounds, the paths, and how a run ended."""
import hashlib
import json

import numpy as np
import pytest

import e1b_job as E
import j6_registry as R
import j6c_job as J
import j6c_logic as LG
from conftest import LANE

ORDER = (LANE / "pinned" / "launch_order.jsonl").read_bytes()


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SEALED", tmp_path)

    def put(path, value):
        path = tmp_path / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="ascii")
    return put


def test_the_file_is_the_contracts():
    assert hashlib.sha256((LANE / "j6_registry.py").read_bytes()).hexdigest() == (
        "a54f784eb21f8c434dffb940c5e19d53820abf63b7d28c979a1fa4249ee2c744")


def test_the_order_is_the_plans():
    assert R.MAIN_ORDER == tuple(int(i) for i in np.random.default_rng(R.ORDER_SEED).permutation(48))
    assert R.order_problems(ORDER) == []
    assert len(R.order_problems(ORDER.replace(b'"seed": 307', b'"seed": 306', 1))) == 2
    assert R.order_problems(ORDER.replace(b"\n", b"\r\n")) == ["launch_order.jsonl isn't the pinned file"]
    assert len(R.order_problems(b"{")) == 2


def test_the_reruns_are_the_plans_draw():
    rng, free, want = np.random.default_rng(20261222), [s for s in R.SEEDS if s != 300], {}
    for t in sorted(R.TASKS):
        h, g = (int(s) for s in rng.choice(free, size=2, replace=False))
        want[t, h], want[t, g] = "judge", "judgegate"
    assert want == R.RERUNS


def test_the_57_runs_are_both_jobs_own():
    runs = R.all_runs()
    assert len(runs) == 57 and len({r.run_id for r in runs}) == 57
    for r in R.pilot_runs() + R.main_runs():
        assert r.run_id == J.run_id("constrained", r.task, r.seed, r.stage) and r.seed in J.STAGE_SEEDS[r.stage]
    for r in R.drift_runs():
        assert r.run_id == E.run_id(r.arm, r.task, r.seed) and r.seed in E.STAGE_SEEDS["main"]
        host = R.find("main", r.host)
        assert (host.task, host.seed, host.launch) == (r.task, r.seed, r.launch)
    assert J.E1B_PACKAGE_COMMIT == R.E1B_COMMIT and (LG.GROUP, LG.K_ROUNDS) == (R.GROUP, R.K_ROUNDS)
    with pytest.raises(KeyError):
        R.find("main", "e1b_judge_is_prime_s300")


def test_the_packing_and_the_bounds():
    b = R.instances("main")
    assert len(b) == 48 and sum(map(len, b)) == 54 and all(x[-1].arm == "constrained" for x in b)
    assert [x[-1].launch for x in b] == list(range(48))
    c, pair, rerun = ["constrained"], ["judge", "constrained"], ["judge"]
    assert [R.bound_h(x) for x in (c, pair, rerun)] == [10.75, 13.75, 3.75]
    assert [round(R.bound_usd(x), 2) for x in (c, pair, rerun)] == [20.18, 25.81, 7.04]
    assert round(sum(R.bound_usd([r.arm for r in x]) for x in R.instances("pilot")), 2) == 60.54
    first = sum(R.bound_h([r.arm for r in x]) for x in b[:18])
    assert first == 199.5 and round(first * R.RATE_USD_H, 2) == 374.48
    with pytest.raises(ValueError):
        R.instances("drift")


def test_how_a_run_ended(sealed):
    r, m = R.pilot_runs()[0], R.main_runs()[-1]
    ref = "pilot/" + r.run_id
    assert R.outcome(r)["state"] == "queued"
    sealed("launches.json", [{"stage": "pilot", "run_id": r.run_id, "attempt": 1}])
    assert R.outcome(r)["state"] == "running"
    sealed("pilot/status/%s.json" % r.run_id, {"rc": 0})
    assert R.outcome(r)["state"] == "failed" and R.relaunch_needs(R.outcome(r)) == "failure_seen"
    sealed("pilot/partial/%s_partial.json" % r.run_id, {})
    assert R.outcome(r)["state"] == "failed", "a partial file isn't a result"
    sealed("pilot/%s.json" % r.run_id, {})
    assert R.outcome(r)["state"] == "finished"
    with pytest.raises(ValueError):
        R.relaunch_needs(R.outcome(r))
    sealed("pilot/status/%s.json" % r.run_id, {"rc": 124, "timer_stop": True})
    o = R.outcome(r)
    assert o == {"state": "failed", "attempt": 1, "rc": 124, "timer_stop": True}
    assert R.relaunch_needs(o) == "timer_stop" and R.unseen_failures() == [ref]
    sealed("decisions.json", [{"kind": "timer_stop", "ref": "pilot/other", "words": "x"}])
    assert R.unseen_failures() == [ref], "a row for another run"
    sealed("decisions.json", [{"kind": "timer_stop", "ref": ref, "words": "x"}])
    assert R.unseen_failures() == []
    for rc in R.MACHINE_RC:
        sealed("pilot/status/%s.json" % r.run_id, {"rc": rc})
        assert R.unseen_failures() == [] and R.relaunch_needs(R.outcome(r)) is None
    assert r.run_id in R.unsettled("pilot")
    sealed("decisions.json", [{"kind": "leave_out", "ref": ref, "words": "x"},
                              {"kind": "leave_out", "ref": "main/" + m.run_id, "words": "x"}])
    assert len(R.unsettled("pilot")) == 2 and len(R.unsettled("main")) == 47
    sealed("launches.json", [{"stage": "main", "run_id": m.run_id, "attempt": 1}])
    assert m.run_id in R.unsettled("main"), "a run that's running isn't settled, whatever a row says"


def test_the_paths_keep_the_attempts_apart():
    r = R.main_runs()[0]
    for f in (R.result_path, R.partial_path, R.log_path, R.boot_log_path, R.status_path):
        a, b = f("main", r.run_id), f("main", r.run_id, 2)
        assert a != b and "main_r2" in b.parts and "SEALED" in a.parts
    assert R.s3_key("main", r.run_id, 2) == "e1/j6/main_r2/" + r.run_id
    with pytest.raises(ValueError):
        R.folder("main", 3)
