import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""launch_phasec_aws.py: this launch's own limits on the CPU runner's launcher. No AWS call is made: _run refuses."""
import json
import re

import pytest

import launch_phasec_aws as A
from conftest import REPO, N

TASKS = json.loads((REPO / A.TASKS).read_text(encoding="ascii"))
INSTRUCTION = '2026-12-21 "PLs do everything on aws"'
YES = INSTRUCTION + '; 2026-12-24 "Yes" to "Launch C18 to C22 once, at most USD 1.93?"'
ID = A.NAME + "_20261224T0600Z"


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("an AWS call")
    monkeypatch.setattr(A.M, "_run", refuse)


def test_the_committed_task_list_is_the_ports_own():
    assert TASKS == N.task_entries()
    assert A.M.CONTRACT_ORDER == {A.NAME: N.TASK_IDS} and A.M.TASKS_FILE == {A.NAME: A.TASKS}


def test_the_runner_accepts_the_task_list():
    # a need that isn't on disk yet (the record, a deviation entry) is the launcher's refusal, not a broken list
    absent = tuple(p for t in N.TASK_IDS for p in N.needs(t) if not (REPO / p).exists())
    assert set(absent) <= {N.RECORD, N.C17_DEV_SHA} | set(N.DEVIATIONS)
    assert A.M.RT.validate_tasks(TASKS, lambda rel: None if rel in absent else A.M.need_problem(rel)) == []


def test_the_limit_leaves_room_for_one_failed_setup_and_no_second_launch():
    wc = A.M.worst_case(TASKS)["usd"]
    assert A.M.cost_problems(A.NAME, TASKS, 0.0) == [] and A.M.TOTAL_USD == A.USD == 1.93
    assert A.M.cost_problems(A.NAME, TASKS, 0.1047) == []        # what cpu1's failed setup counted (README.md there)
    assert A.M.cost_problems(A.NAME, TASKS, wc) and 2 * wc > A.USD


def test_its_records_storage_and_tags_are_its_own():
    assert A.M.RUNS_DIR == REPO / "runs" / "cpu_phasec" and A.M.LOCK.parent == A.M.RUNS_DIR
    assert A.M.launch_key(ID) == "e1/cpu_phasec/" + ID
    for other in ("cpu5_20261222T0419Z", "phaseb_20261223T0600Z"):
        with pytest.raises(ValueError):
            A.M.launch_key(other)
    spec = A.M.run_spec(ID, {"id": "ami-x", "root_device": "/dev/xvda"}, "subnet-x", "t")
    tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
    assert tags["Name"] == "fr-cpu-" + ID and tags["Project"] == "flight-recorder-cpu-phasec"
    assert A.M.scrub("see runs/cpu/x and e1/cpu/x") == "see runs/cpu_phasec/x and e1/cpu_phasec/x"


def test_the_machines_start_script_fits():
    ud = A.M.render(ID, A.M.backstop_min(TASKS), "0" * 64, "1" * 64)
    assert "e1/cpu_phasec/" + ID in ud and "e1/cpu/" not in ud and len(ud) < A.M.USER_DATA_MAX


def problems(monkeypatch, words, usd=None):
    doc = {"launches": {A.NAME: {"usd": A.USD if usd is None else usd, "words": words}},
           "caller_root": {"words": words}}
    monkeypatch.setattr(A.M, "approvals_at_head", lambda: (doc, None))
    for f in ("head_problem", "live_launch_dirs"):
        monkeypatch.setattr(A.M, f, lambda *a: None)
    monkeypatch.setattr(A.M, "task_list_problems", lambda *a: [])
    monkeypatch.setattr(A.M, "head_check_problems", lambda *a: [])
    monkeypatch.setattr(A.M, "recorded_usd", lambda: 0.0)
    return A.M.local_problems(A.NAME, TASKS, True)


@pytest.mark.parametrize("words", [
    "", INSTRUCTION, INSTRUCTION + '; 2026-12-22 "Launch them"', INSTRUCTION + '; 2026-12-23 "Yes, build it"',
    INSTRUCTION + '; 2026-12-23 "Yes, build it" to "Build the launch of C18 to C22, at most USD 1.93?"',
    INSTRUCTION + '; 2026-12-30 "Maybe later"', YES.replace("USD 1.93", "USD 3"), YES.replace("C18 to C22", "it")])
def test_without_a_yes_given_after_the_plan_it_does_not_launch(monkeypatch, words):
    assert problems(monkeypatch, words)


def test_a_yes_to_the_cost_does(monkeypatch):
    assert problems(monkeypatch, YES) == [] and problems(monkeypatch, YES, usd=5.0)


def test_the_file_as_built_holds_no_yes(monkeypatch):
    """Until the author says yes the cells are empty. Once they are filled, they quote a question naming the cost."""
    doc = json.loads((REPO / A.M.APPROVALS_PATH).read_text(encoding="ascii"))
    words = [doc["launches"][A.NAME]["words"], doc["caller_root"]["words"]]
    assert doc["launches"][A.NAME]["usd"] == A.USD
    for w in words:
        assert w == "" or ("USD 1.93" in w and "C18 to C22" in w and '"Yes, build it"' not in w)
    if words == ["", ""]:
        assert problems(monkeypatch, "")


def test_what_decides_the_run_must_be_committed_and_checked():
    assert set(A.M.ALSO_AT_HEAD[A.NAME]) == {A.LAUNCHER, N.NOTES, N.RECORD}
    assert A.M.HEAD_CHECKS == {A.NAME: ((N.NEEDS_PY, "--check-head"),)} and A.M.PINS_ADDED == {A.NAME: N.NOTES}
    assert A.M.pins_added_problems(A.NAME) == []
    # every other committed input is in the record, which --check-head compares with git at HEAD
    covered = set(N.tracked_paths()) | {N.RECORD} | set(N.UNTRACKED)
    assert {p for t in TASKS for p in t["needs"]} == covered | {p for t in N.TASK_IDS for p in N.RUN_DATA[t]}


def test_the_runners_own_module_is_left_alone():
    src = (REPO / A.M.LAUNCHER_PATH).read_text(encoding="utf-8")
    assert A.NAME not in re.search(r"^LAUNCH_NAMES = .*$", src, re.M).group(0)
    assert A.M.__name__ not in sys.modules
