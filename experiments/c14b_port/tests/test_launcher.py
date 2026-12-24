import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""launch_c14b_aws.py: this launch's own limits on the CPU runner's launcher. No AWS call is made: _run refuses."""
import json

import pytest

import c14b_needs as N
import launch_c14b_aws as A
from conftest import REPO

TASKS = json.loads((REPO / N.TASK_LIST).read_text(encoding="ascii"))
REAL = json.loads((REPO / N.FOLDER / "approvals.json").read_text(encoding="ascii"))
INSTRUCTION = '2026-12-21 "PLs do everything on aws"'
YES = INSTRUCTION + '; 2026-12-24 "yes, do it on aws" to "Can I run the locked FR-1b test once?", at most USD 0.25'
ID = A.NAME + "_20261224T2100Z"
CPU_RUNNER_SO_FAR = 3.5373                          # experiments/cpu_runner/README.md, its last total


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("an AWS call")
    monkeypatch.setattr(A.M, "_run", refuse)


def test_the_runner_accepts_the_task_list():
    if not (REPO / N.CELLS).is_file():
        pytest.skip("the runs aren't in this checkout")
    absent = {p for p in TASKS[0]["needs"] if not (REPO / p).exists()}
    assert absent <= {N.RECORD}
    assert A.M.RT.validate_tasks(TASKS, lambda rel: None if rel in absent else A.M.need_problem(rel)) == []


def test_the_limit_is_one_launch_inside_the_runners_total():
    wc = A.M.worst_case(TASKS)["usd"]
    assert wc <= A.M.TOTAL_USD == A.USD == 0.25 and A.M.cost_problems(A.NAME, TASKS, 0.0) == []
    assert A.M.cost_problems(A.NAME, TASKS, 0.01) and CPU_RUNNER_SO_FAR + A.USD < 4.00


def test_its_records_storage_and_tags_are_its_own():
    assert A.M.RUNS_DIR == REPO / "runs" / "cpu_c14b" and A.M.LOCK.parent == A.M.RUNS_DIR
    assert A.M.launch_key(ID) == "e1/cpu_c14b/" + ID
    with pytest.raises(ValueError):
        A.M.launch_key("fr6a_20261224T1757Z")
    spec = A.M.run_spec(ID, {"id": "ami-x", "root_device": "/dev/xvda"}, "subnet-x", "t")
    tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
    assert tags["Name"] == "fr-cpu-" + ID and tags["Project"] == "flight-recorder-cpu-c14b"
    ud = A.M.render(ID, A.M.backstop_min(TASKS), "0" * 64, "1" * 64)
    assert "e1/cpu_c14b/" + ID in ud and "e1/cpu/" not in ud and len(ud) < A.M.USER_DATA_MAX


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


@pytest.mark.parametrize("words", ["", INSTRUCTION, YES.replace("2026-12-24", "2026-12-23"),
                                   YES.replace("USD 0.25", "USD 3"), YES.replace("FR-1b", "it")])
def test_without_a_yes_to_this_launch_it_does_not_launch(monkeypatch, words):
    assert problems(monkeypatch, cells(words))


def test_a_yes_that_names_it_and_its_limit_does(monkeypatch):
    assert problems(monkeypatch, cells(YES)) == [] and problems(monkeypatch, cells(YES, usd=5.0))
    assert problems(monkeypatch, REAL) == []


def test_what_decides_the_run_must_be_committed_and_checked():
    assert set(A.M.ALSO_AT_HEAD[A.NAME]) == {N.LAUNCHER, N.NOTES, N.RECORD}
    assert A.M.HEAD_CHECKS == {A.NAME: ((N.NEEDS_PY, "--check-head"),)} and A.M.PINS_ADDED == {A.NAME: N.NOTES}
    assert A.M.pins_added_problems(A.NAME) == []
