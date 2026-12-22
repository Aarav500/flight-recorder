"""Integration test 9.5(f) of experiments/PAID_BUILD_1218_CONTRACT.md, version 2: the replication's ceilings and the
worst-case line of contract 4.6 on the same synthetic records. ASCII only. About two minutes.

THE RECORDS. Launch records made by the launcher's own launch_record() (so each has RECORD_KEYS in its order), on
g6e.xlarge, with fake provenance values: the three smoke legs one run an instance, and the 294-run main queue twelve
runs an instance (25 instances, the last with 6). instance_hours.json gives each instance its runs x a per-run rate,
final, as --collect would record them. main_replace.json lists the 45 replacements in E1b's order (seeds 1349 up, the
next unused seed for each arm and task), so --plan packs them 14, 14, 14 and 3.

TWO PATHS, SAME RECORDS.
  In process: budget_guard() and worst_guard() of the draft clone's launcher (conftest puts it first on sys.path),
    with the records and hours passed in. No file is read.
  --plan: a scratch clone of its own (Lane R's make_clone) with launches.json, instance_hours.json and
    main_replace.json written to its runs/e1b_repl/ (a temp folder, never the repository's runs/), and
    launch_repl_aws.py --plan run in a subprocess, which reads those files and prints both guards' refusals as
    "--submit would REFUSE". --plan makes no AWS call and no git call.
EXPECTED (contract 9.5(f)): three smoke legs allowed, a fourth refused; the 294-run main queue at plan allowed; the 45
replacements allowed after the main instances measure 1.359 h a run, refused at 1.965 h, allowed at 1.55 h and refused
at 1.57 h. Version 2: every case the ceilings allow is also allowed by the worst-case line, since those main
instances are final, and the refusals are the Primary ceiling's alone.
CHOICE: the smoke legs' final hours are 1.25 h each (the smoke's 75 min timer), so the three fit the USD 10 line and a
fourth does not; with no hours recorded (all three still up) the worst-case line itself refuses the fourth. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
No real AWS, no network; fake account 000000000000 (conftest's fake aws is first on PATH, though --plan calls none).
"""
import json

import pytest

from conftest import LANE, fake_env, make_clone, run_launcher, write

RATES = [(1.359, True), (1.55, True), (1.57, False), (1.965, False)]
SMOKE_H = 1.25
WOULD = "--submit would REFUSE"


@pytest.fixture(scope="module")
def L(clone):
    import launch_repl_aws
    assert str(launch_repl_aws.__file__).startswith(str(clone.root)), launch_repl_aws.__file__
    return launch_repl_aws


def _prov(stage):
    return {"git_commit": "c" * 40, "package_sha256": "1" * 64, "template_sha256": "2" * 64, "lock_sha256": "3" * 64,
            "gate_sha256": "4" * 64, "job_sha256": "5" * 64,
            "rider_components": ["logv2", "hq", "pa"] if stage in ("smoke_b", "main", "main_replace") else [],
            "rider_bundle_sha256": "6" * 64 if stage in ("smoke_b", "main", "main_replace") else None}


def _records(L, stage, runs, per, tag):
    out = []
    for i, run in enumerate(runs):
        inst = {"InstanceId": "i-%s%012d" % (tag, i // per)}
        out.append(L.launch_record(stage, run, _prov(stage), inst, "us-east-1", "ami-00000000000000000", "g6e.xlarge",
                                   "ondemand", "2026-12-20T00:00:00Z"))
    return out


def _hours(recs, per_run):
    n = {}
    for r in recs:
        n[r["instance_id"]] = n.get(r["instance_id"], 0) + 1
    return {iid: {"hours": k * per_run, "final": True} for iid, k in n.items()}


def _smoke(L):
    return [r for st in ("smoke_a", "smoke_b", "smoke_c") for r in _records(L, st, L.plan(st), 1, st[-1] * 3)]


def _main(L):
    return _records(L, "main", L.plan("main"), 12, "mmm")


def _replacements(L):
    J = L.J
    seeds = J.STAGE_SEEDS["main_replace"]
    return [(a, t, seeds[k]) for k in range(8) for a in J.ARMS for t in J.TASKS][:45]


@pytest.fixture(scope="module")
def plan_clone(tmp_path_factory):
    base = tmp_path_factory.mktemp("integ_ceilings")
    return make_clone(base / "repo"), fake_env(base / "state")


def _plan(plan_clone, stage, recs, hours, replacements=None):
    c, env = plan_clone
    rd = c.path("runs/e1b_repl")
    for name in ("launches.json", "instance_hours.json", "main_replace.json"):
        if (rd / name).exists():
            (rd / name).unlink()
    if recs:
        write(rd / "launches.json", json.dumps(recs, indent=1))
    if hours:
        write(rd / "instance_hours.json", json.dumps(hours, indent=1))
    if replacements is not None:
        write(rd / "main_replace.json", json.dumps([list(r) for r in replacements]))
    rc, out = run_launcher(c, [stage, "--plan"], env)
    assert rc == 0, out[-3000:]
    return out, [ln.strip() for ln in out.splitlines() if WOULD in ln]


def test_records_are_the_launchers_shape(L):
    recs = _smoke(L) + _main(L)
    assert all(tuple(r) == L.RECORD_KEYS for r in recs)
    main = [r for r in recs if r["stage"] == "main"]
    per = {}
    for r in main:
        per[r["instance_id"]] = per.get(r["instance_id"], 0) + 1
    assert len(main) == 294 and len(per) == 25 and sorted(set(per.values())) == [6, 12]
    rep = _replacements(L)
    assert len(rep) == 45 and len(L.batches(rep, L.RUNS_PER_INSTANCE["main_replace"])) == 4


def test_smoke_three_legs_allowed_a_fourth_refused(L, plan_clone):
    smoke = _smoke(L)
    leg = [("judge", "count_vowels", 1399)]
    two, three = smoke[:2], smoke
    final_two, final_three = _hours(two, SMOKE_H), _hours(three, SMOKE_H)
    # the third leg: both guards allow it, on final hours and while the first two are still up
    assert L.budget_guard("smoke_c", leg, two, [], final_two) == []
    assert L.worst_guard("smoke_c", [leg], two, final_two) == []
    assert L.worst_guard("smoke_c", [leg], two, {}) == []          # 3 x 3.75 h = 11.25 h, exactly the line
    out, would = _plan(plan_clone, "smoke_c", two, final_two)
    assert would == [] and "1 to launch in 1 instance(s)" in out, out[-3000:]
    # a fourth leg: the USD 10 ceiling refuses it; the worst-case line too while the legs have no final hours
    fourth = L.budget_guard("smoke_a", leg, three, [], final_three)
    assert len(fourth) == 1 and fourth[0].startswith("Smoke ceiling"), fourth
    assert L.worst_guard("smoke_a", [leg], three, final_three) == []    # 3 x 1.25 + 3.75 h: under 11.25 h
    w = L.worst_guard("smoke_a", [leg], three, {})
    assert len(w) == 1 and "15.00 instance-hours" in w[0] and "11.25 h" in w[0], w


def test_main_queue_at_plan_is_allowed_by_both(L, plan_clone):
    main = L.plan("main")
    note = []
    assert L.budget_guard("main", main, [], [], {}) == []
    assert L.worst_guard("main", L.batches(main, 12), [], {}, note) == []
    assert "together 900.75 h" in note[0], note
    out, would = _plan(plan_clone, "main", [], {})
    assert would == [] and "294 to launch in 25 instance(s) of up to 12" in out, out[-3000:]
    assert "together 900.75 h (USD 1690.81)" in out, out[-3000:]           # 900.75 h x USD 1.877111/h


@pytest.mark.parametrize("rate,allowed", RATES)
def test_replacements_against_measured_main_hours(L, plan_clone, rate, allowed):
    """45 replacements after the 25 main instances are final at rate h a run: the Primary ceiling allows them at 1.359
    and 1.55 and refuses them at 1.57 and 1.965; the worst-case line allows every one of the four (at most 577.71 h of
    final main hours plus 138 h for the four replacement instances, under 1,038.75 h). --plan prints the same."""
    main = _main(L)
    hours = _hours(main, rate)
    rep = _replacements(L)
    fail = L.budget_guard("main_replace", rep, main, [], hours)
    note = []
    worst = L.worst_guard("main_replace", L.batches(rep, 14), main, hours, note)
    assert (fail == []) == allowed, (rate, fail)
    assert worst == [], (rate, worst)
    assert "launched 25 instance(s) (25 final)" in note[0] and "this launch's 4 instance(s) to their backstops " \
                                                             "138.00 h" in note[0], note
    if not allowed:
        assert len(fail) == 1 and fail[0].startswith("Primary ceiling"), fail
    out, would = _plan(plan_clone, "main_replace", main, hours, rep)
    assert "45 to launch in 4 instance(s) of up to 14" in out, out[-3000:]
    assert would == ([] if allowed else ["--submit would REFUSE: " + fail[0]]), (rate, would)
