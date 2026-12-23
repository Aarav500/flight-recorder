import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""The rehearsal: every lane's frozen program on the cache's full-size fixture, through the same wrapper, in a tree
that holds only the bundled files. Made-up data only. The lanes refuse to write a fixture's output into their own
folders, so it goes beside the task's record. It takes from minutes to an hour, so it runs only with PHASEC_FULL=1.
The parts share nothing and can run side by side. Name one by its full id: -k c22 matches this folder's name too.
Every program runs at its frozen size, except that the gates which compare with stored numbers don't apply to a
fixture, and C20 gets no run files."""
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

import pytest  # noqa: E402

import phasec_task as PT  # noqa: E402
import phasec_trial as TR  # noqa: E402
from conftest import N, T, record, rerecord, run_task, write  # noqa: E402

FIXTURE = """import sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, "experiments/c13_cache")
import fixture
fixture.make_fixture(Path("experiments/c13_cache/out"), realistic=True, blind=True)
"""
C20 = """import sys; sys.dont_write_bytecode = True
sys.path.insert(0, "experiments/c20_metric_panel")
import c20_run
c20_run.build("experiments/c13_cache/out", sys.argv[1])
"""
CACHE = N.CACHE + "/out"
# What a real run writes and a fixture run can't: the reruns of the cache's gates, XB11's rows, the run files' arrays
REAL_ONLY = {"rows_xb11.json", "derived_e1b.npz", "derived_e1.npz", "derived_fr1.npz"}


def test_the_trial_as_the_wrapper_runs_it(tree, memory):
    """The trial in front of C19's real command, as it is: a small made-up cache, C19's whole command, its check."""
    assert run_task(tree, "c19", {"c19": T.STEPS["c19"][:1]}) == 0
    r = record(tree, "c19")
    log = (tree / r["steps"][0]["log"]).read_text(encoding="utf-8")
    assert r["state"] == "done" and r["outputs"] == {} and "TRIAL PASS" in log.splitlines()[-1], log[-1500:]
    assert sorted(p.name for p in tree.parent.iterdir()) == ["meminfo", "overcommit", "repo"]        # it cleans up


@pytest.mark.skipif(os.environ.get("PHASEC_FULL") != "1", reason="minutes to an hour; set PHASEC_FULL=1")
@pytest.mark.parametrize("task", N.TASK_IDS)
def test_every_lane_on_the_fixture(tree, memory, task):
    write(tree / "experiments/make_fixture.py", FIXTURE)
    write(tree / "experiments/c20_on_a_fixture.py", C20)
    p = subprocess.run([sys.executable, "-X", "utf8", "-B", "experiments/make_fixture.py"], cwd=str(tree),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stderr[-2000:]
    rerecord(tree)
    into = "%s/%s/made" % (N.TASK_OUT, task)
    lane = {t: N.LANE_OUT[t][0].rsplit("/", 1)[0] for t in N.TASK_IDS}[task]
    steps = {
        "c19": [T.step("c19_run", lane + "/c19_run.py", ["--real", "--out", into], [],
                       lambda r: (PT.c19_problems(r, into)
                                  + TR.problems(PT.read_json(r, into + "/c19_real.json")[0])))],
        "c18": [T.step("c18_run", lane + "/c18_run.py", ["--out", into], [])],
        "c20": [T.step("c20_run", "experiments/c20_on_a_fixture.py", [into], [])],
        "c21": [T.step("c21_run", lane + "/c21_run.py", ["--dest", into], []),
                T.step("c21_recheck", lane + "/c21_recheck.py", ["--dest", into], [],
                       lambda r: PT.recheck_problems(r, into))],
        "c22": [T.step("c22_run", lane + "/c22_run.py", ["--out", CACHE, "--dest", into], [],
                       lambda r: PT.c22_problems(r, into + "/verify"))]}
    if task == "c18":                               # it waits for C19, whose own rehearsal is another of these parts
        write(tree / "experiments/nothing.py", "")
        assert run_task(tree, "c19", {"c19": [T.step("c19_run", "experiments/nothing.py", [], [])]}) == 0
    rc = run_task(tree, task, steps)
    keep = os.environ.get("PHASEC_KEEP")                                       # a folder for the records, for reading
    if keep:
        shutil.copytree(tree / N.TASK_OUT / task, os.path.join(keep, task))
    r = record(tree, task)
    logs = "".join(f.read_text(encoding="utf-8") for f in sorted((tree / N.TASK_OUT / task).glob("*.log")))
    assert rc == 0 and r["state"] == "done", (task, r["why"], logs[-1500:])
    assert not [a for s in r["steps"] for a in s["stand_in_requests"] if a["refused"]]
    # the files it wrote are the ones the real command declares, less the ones only a real cache gives
    wrote = {f.rsplit("/", 1)[1] for f in T.files_under(tree, into)}
    declared = {f.rsplit("/", 1)[1] for s in T.STEPS[task] for f in s["files"]}
    real_only = REAL_ONLY | ({"gates_rerun.txt"} if task == "c22" else set())
    assert wrote == declared - real_only
