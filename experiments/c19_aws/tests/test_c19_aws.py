import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Tests of the AWS job for C19's third blinded run. No AWS call, no network, and no C19 study on any seed."""
import json
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import c19_blinded3_task as T  # noqa: E402
import launch_c19_aws as A  # noqa: E402

TASKS = json.loads((ROOT / A.TASKS).read_text(encoding="ascii"))
INSTRUCTION = '2026-12-22 "Start it on aws"'
YES = INSTRUCTION + '; 2026-12-22 "Yes" to "Launch it once, worst case USD 1.62?"'


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("an AWS call")
    monkeypatch.setattr(A.M, "_run", refuse)


# ---------------------------------------------------------------- the job on the machine
class Fake:
    """Stands in for run(argv, quiet) -> (exit code, seconds)."""

    def __init__(self, *results):
        self.results, self.calls = list(results), []

    def __call__(self, argv, quiet):
        self.calls.append((argv, quiet))
        return self.results.pop(0)


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "code_freeze.sha256").write_text("x")
    return tmp_path


def test_trial_comes_first_on_a_test_seed_then_the_study(folder):
    run = Fake((0, 1300.0), (0, 6500.0))
    assert T.job(run, folder, 240) == 0
    (trial, quiet1), (study, quiet2) = run.calls
    assert trial[trial.index("--seeds") + 1] == "0" and quiet1
    assert "blinded3" not in trial[trial.index("--out") + 1]
    assert study == T.STUDY and not quiet2


def test_the_study_command_is_the_pre_specs():
    text = " ".join((ROOT / "experiments/c19_protocol_tests/PRESPEC.md").read_text(encoding="utf-8").split())
    assert " ".join(["c19_run.py"] + T.STUDY[1:]) in text


def test_trial_and_study_differ_only_in_seed_and_folder(folder):
    run = Fake((0, 1.0), (0, 1.0))
    T.job(run, folder, 240)
    diff = [(a, b) for a, b in zip(run.calls[0][0], run.calls[1][0]) if a != b]
    assert len(run.calls[0][0]) == len(run.calls[1][0]) and len(diff) == 2


@pytest.mark.parametrize("trial", [(1, 900.0), (0, 2400.0)])
def test_a_failed_or_slow_trial_leaves_the_fresh_seeds_unused(folder, trial):
    run = Fake(trial)
    assert T.job(run, folder, 240) == T.RC_TRIAL
    assert len(run.calls) == 1


def test_the_studys_exit_code_is_the_jobs(folder):
    assert T.job(Fake((0, 1.0), (7, 1.0)), folder, 240) == 7


def test_refuses_when_the_folder_holds_more_than_the_freeze_file(folder):
    (folder / "sealed_key.json").write_text("{}")
    run = Fake()
    assert T.job(run, folder, 240) == T.RC_FOLDER and not run.calls


def test_refuses_without_the_freeze_file(tmp_path):
    run = Fake()
    assert T.job(run, tmp_path, 240) == T.RC_FOLDER and not run.calls


def test_quiet_output_shows_only_an_error(capfd):
    assert T.run(["-c", "print('F1 caught')"], True)[0] == 0
    assert "caught" not in "".join(capfd.readouterr())
    assert T.run(["-c", "print('F1 caught'); raise SystemExit('no such file')"], True)[0] == 1
    said = "".join(capfd.readouterr())
    assert "no such file" in said and "caught" not in said


# ---------------------------------------------------------------- the launcher
def test_the_runner_accepts_the_task_list():
    assert A.M.RT.validate_tasks(TASKS, A.M.need_problem) == []
    assert [t["id"] for t in TASKS] == ["c19_blinded3"]
    assert TASKS[0]["outputs"] == ["experiments/c19_protocol_tests/blinded3"]
    assert TASKS[0]["timeout_min"] == T.TIMEOUT_MIN


def test_python_and_packages_are_this_pcs_and_scipy_is_there():
    import numpy
    import scipy        # e1b_primary.py imports it
    assert TASKS[0]["with"] == ["numpy==" + numpy.__version__, "scipy==" + scipy.__version__]
    assert TASKS[0]["python"] == sys.version.split()[0]


def test_only_the_named_private_files_are_shipped():
    private = {n for n in TASKS[0]["needs"] if n.startswith(("paper", "runs", "docs", "experiments/usd0_1210"))}
    assert private == {"experiments/usd0_1210/causal/c3_forms.py", "experiments/usd0_1210/causal/fpi_harness.py",
                       "paper/analysis/_common.py", "paper/analysis/detection_metrics.py",
                       "paper/analysis/grid_benchmark.py", "paper/analysis/threshold_sweep.py"}
    assert all((ROOT / n).is_file() for n in TASKS[0]["needs"])


def test_the_worst_case_is_the_budget_line():
    wc = A.M.worst_case(TASKS)["usd"]
    assert wc <= A.USD and A.USD - wc < 0.01
    assert A.M.cost_problems(A.NAME, TASKS, 0.0) == []
    assert A.M.cost_problems(A.NAME, TASKS, 0.05)       # no room for a second launch


def test_its_records_and_storage_are_its_own():
    assert A.M.RUNS_DIR == ROOT / "runs" / "cpu_c19" and A.M.LOCK.parent == A.M.RUNS_DIR
    assert A.M.launch_key(A.NAME + "_20261222T0600Z") == "e1/cpu_c19/c19b3_20261222T0600Z"
    with pytest.raises(ValueError):
        A.M.launch_key("cpu5_20261222T0419Z")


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


def test_the_instruction_alone_does_not_launch(monkeypatch):
    assert any("his yes" in p for p in problems(monkeypatch, INSTRUCTION))


def test_a_yes_to_the_cost_does(monkeypatch):
    assert problems(monkeypatch, YES) == []


def test_another_amount_does_not(monkeypatch):
    assert problems(monkeypatch, YES, usd=5.0)


def test_every_file_that_decides_the_run_must_be_committed():
    need = set(A.M.ALSO_AT_HEAD[A.NAME])
    lane = "experiments/c19_protocol_tests/"
    assert {A.OWN + "launch_c19_aws.py", A.OWN + "c19_blinded3_task.py", lane + "PRESPEC.md", lane + "DEVIATIONS.md",
            "experiments/c13_cache/load.py", "experiments/c13_cache/fixture.py"} <= need
    code = ("c19_battery.py", "c19_faults.py", "c19_hooks.py", "c19_protocol.py", "c19_run.py")
    assert {lane + f for f in code} <= need
    assert A.M.TASKS_FILE == {A.NAME: A.TASKS}


def test_the_runners_own_module_is_left_alone():
    src = (ROOT / A.M.LAUNCHER_PATH).read_text(encoding="utf-8")
    assert A.NAME not in re.search(r"^LAUNCH_NAMES = .*$", src, re.M).group(0)
    assert A.M.__name__ not in sys.modules
