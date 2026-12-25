import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""launch_repla_aws.py: this launch's own limits on the CPU runner's launcher. No AWS call is made: _run refuses."""
import json

import pytest

import launch_repla_aws as A
import repla_needs as N
from conftest import REPO

TASKS = json.loads((REPO / N.TASK_LIST).read_text(encoding="ascii"))
INSTRUCTION = '2026-12-21 "PLs do everything on aws"'
YES = INSTRUCTION + '; 2026-12-25 "yes" to "Can I run the replication\'s main analysis once, at most USD 0.50?"'
ID = A.NAME + "_20261225T0100Z"
APPROVALS = REPO / N.FOLDER / "approvals.json"


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("an AWS call")
    monkeypatch.setattr(A.M, "_run", refuse)


def test_the_runner_accepts_the_task_list():
    if not (REPO / N.LAUNCHES).is_file():
        pytest.skip("the runs aren't in this checkout")
    absent = {p for p in TASKS[0]["needs"] if not (REPO / p).exists()}
    assert all(p == N.RECORD or p.startswith(N.MAIN + "/") for p in absent)     # until the runs are copied here
    assert A.M.RT.validate_tasks(TASKS, lambda rel: None if rel in absent else A.M.need_problem(rel)) == []


def test_the_limit_is_one_launch():
    wc = A.M.worst_case(TASKS)["usd"]
    assert wc <= A.M.TOTAL_USD == A.USD == 0.50 and A.M.cost_problems(A.NAME, TASKS, 0.0) == []
    assert A.M.cost_problems(A.NAME, TASKS, 0.01)
    assert 1965.45 + A.USD < 1971                    # the replication's worst case so far, and what was given for it


def test_its_records_storage_and_tags_are_its_own():
    assert A.M.RUNS_DIR == REPO / "runs" / "cpu_repla" and A.M.LOCK.parent == A.M.RUNS_DIR
    assert A.M.launch_key(ID) == "e1/cpu_repla/" + ID
    with pytest.raises(ValueError):
        A.M.launch_key("c14b_20261224T1757Z")
    spec = A.M.run_spec(ID, {"id": "ami-x", "root_device": "/dev/xvda"}, "subnet-x", "t")
    tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
    assert tags["Name"] == "fr-cpu-" + ID and tags["Project"] == "flight-recorder-cpu-repla"
    ud = A.M.render(ID, A.M.backstop_min(TASKS), "0" * 64, "1" * 64)
    assert "e1/cpu_repla/" + ID in ud and "e1/cpu/" not in ud and len(ud) < A.M.USER_DATA_MAX


def problems(monkeypatch, doc):
    monkeypatch.setattr(A.M, "approvals_at_head", lambda: (doc, None))
    for f in ("head_problem", "live_launch_dirs"):
        monkeypatch.setattr(A.M, f, lambda *a: None)
    monkeypatch.setattr(A.M, "task_list_problems", lambda *a: [])
    monkeypatch.setattr(A.M, "head_check_problems", lambda *a: [])
    monkeypatch.setattr(A.M, "recorded_usd", lambda: 0.0)
    return A.M.local_problems(A.NAME, TASKS, True)


def cells(words, usd=A.USD):
    return {"launches": {A.NAME: {"usd": usd, "words": words}}, "caller_root": {"words": words}}


@pytest.mark.parametrize("words", ["", INSTRUCTION, YES.replace("2026-12-25", "2026-12-23"),
                                   YES.replace("USD 0.50", "USD 5"), YES.replace("replication", "test"),
                                   YES.replace('2026-12-25 "yes"', '2026-12-24 "Can you do it on aws"'),
                                   YES.replace('2026-12-25 "yes"', '2026-12-25 "can you do it on AWS? "'),
                                   YES.replace('2026-12-25 "yes"', '2026-12-25 "PLs do everything on aws"')])
def test_without_a_yes_to_this_launch_it_does_not_launch(monkeypatch, words):
    assert problems(monkeypatch, cells(words))


def test_a_yes_that_names_it_and_its_limit_does(monkeypatch):
    assert problems(monkeypatch, cells(YES)) == [] and problems(monkeypatch, cells(YES, usd=5.0))
    assert problems(monkeypatch, cells(YES + '; before it, 2026-12-24 "Can you do it on aws"')) == []
    if APPROVALS.is_file():                          # written after the author's answer, not before
        assert problems(monkeypatch, json.loads(APPROVALS.read_text(encoding="ascii"))) == []


def test_what_decides_the_run_must_be_committed_and_checked():
    assert set(A.M.ALSO_AT_HEAD[A.NAME]) == {N.LAUNCHER, N.NOTES, N.RECORD}
    assert A.M.HEAD_CHECKS == {A.NAME: ((N.NEEDS_PY, "--check-head"),)} and A.M.PINS_ADDED == {A.NAME: N.NOTES}
    assert A.M.pins_added_problems(A.NAME) == []
