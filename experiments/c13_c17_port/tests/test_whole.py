import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""The whole wrapper on whole commands. Synthetic data only.

1. The cache task with the frozen commands: extract.py and gates.py run unpatched on the tiny source files that the
   cache's own tests build (experiments/c13_cache/tests/test_cache.py, build_tree and stored_files), ask the stand-in
   for git, and end ALL PASS. Then the real C14 command runs on that cache: it is far too small for C14's registered
   counts, so C14's own gate fails and the task stops before its second command.
2. Every lane's frozen program on the cache's full-size fixture, through the same wrapper, in the form the lanes allow
   on a fixture (other output arguments, few draws). It takes minutes, so it runs only with PHASEB_FULL=1. The two
   halves share nothing and can run side by side (-k "c13 or c15" picks one by its first lane). C16 refuses a fixture
   at the repository's cache path (c16_run.py, fixture_check), so it reads a copy in another folder.
"""
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

import pytest  # noqa: E402

import phaseb_needs as N  # noqa: E402
import phaseb_task as T  # noqa: E402
from conftest import REPO, record, rerecord, run_task, write  # noqa: E402

BUILD = """import json, shutil, sys; sys.dont_write_bytecode = True
from pathlib import Path
repo, root = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(repo / "experiments/c13_cache"), str(repo / "experiments/c13_cache/tests")]
import test_cache as C
truth = C.build_tree(root)
C.stored_files(root, truth)
pins = root / C.X.PINS_B
d = json.loads(pins.read_text(encoding="utf-8"))
# the task lists six MARL runs and build_tree makes seed 300 of each task: the other two seeds are copies of it
for task in ("csv_exchangeable", "csv_narrow"):
    for s in (301, 302):
        run = root / C.X.MARL_DIR / ("tr1_%s_s%d" % (task, s))
        shutil.copytree(root / C.X.MARL_DIR / ("tr1_%s_s300" % task), run)
        one = run / "out" / ("single_%s_s%d" % (task, s))
        (run / "out" / ("single_%s_s300" % task)).rename(one)
        meta = json.loads((one / "meta.json").read_text(encoding="utf-8"))
        C.write_json(one / "meta.json", dict(meta, seed=s))
d["_env"] = json.loads((repo / C.X.PINS_B).read_text(encoding="utf-8"))["_env"]
C.write_json(pins, d)
"""
FIXTURE = """import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, "experiments/c13_cache")
import fixture, gates
out = Path("experiments/c13_cache/out")
fixture.make_fixture(out, realistic=True, blind=True)
idx = json.loads((out / "index.json").read_text(encoding="utf-8"))
lines = ["made-up gate record of a fixture; no gate ran"] + gates.record_lines(out, idx, "fixture", None, None)
gates.L.write_text(out / "gates.txt", "\\n".join(lines + ["Check blind (metadata): PASS", "ALL PASS"]) + "\\n")
"""


def steps_of(root, task):
    r = record(root, task)
    for s in r["steps"]:
        assert not [a for a in s["stand_in_requests"] if a["refused"]], s
    return r, [(s["name"], s["rc"]) for s in r["steps"]]


@pytest.fixture
def source(tree, memory):
    """The tree with the cache tests' tiny source files in place of the placeholders."""
    for p in list((tree / "runs").rglob("synthetic.json")):
        p.unlink()
    shutil.rmtree(tree / "marl/runs")
    p = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", BUILD, str(REPO), str(tree)], cwd=str(tree),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stderr[-3000:]
    rerecord(tree)
    return tree


def test_the_frozen_cache_commands_then_a_real_failing_gate(source, capfd):
    tree = source
    rc = run_task(tree, "cache")                                                # T.STEPS as they are
    said = capfd.readouterr().out
    logs = "".join(p.read_text(encoding="utf-8") for p in sorted((tree / N.TASK_OUT / "cache").glob("*.log")))
    assert rc == 0, said + logs[-3000:]
    r, done = steps_of(tree, "cache")
    assert done == [("extract", 0), ("gates", 0)] and len(r["outputs"]) == 15
    gates = (tree / N.CACHE / "out/gates.txt").read_text(encoding="utf-8")
    assert gates.splitlines()[-1] == "ALL PASS" and "source_kind real" in gates and "26 of 26" in gates
    assert r["prespec"][N.CACHE]["sha256_lf"] in gates.splitlines()[0]
    for s in r["steps"]:                       # the guard asked in both; off Linux, C7's memory probe asks as well
        assert {a["program"] for a in s["stand_in_requests"]} - {"powershell"} == {"git"}
    assert "26 of 26" not in said and gates.splitlines()[1] not in said                         # no result is printed

    rc = run_task(tree, "c14")
    said = capfd.readouterr().out
    r, done = steps_of(tree, "c14")
    assert rc != 0 and r["state"] == "failed" and done == [("c14_run", rc)], (rc, r, said)
    assert "c14_recheck" not in said and not (tree / N.C14 / "verify").exists()


@pytest.mark.skipif(os.environ.get("PHASEB_FULL") != "1", reason="minutes each; set PHASEB_FULL=1")
@pytest.mark.parametrize("tasks", [("cache", "c13", "c14", "c17"), ("cache", "c15", "c16")],
                         ids=["c13-c14-c17", "c15-c16"])
def test_every_lane_on_the_fixture(tree, memory, tasks):
    """The lanes refuse to write a fixture's output into their own folders, so it goes beside the task's record."""
    cache, copy = N.CACHE + "/out", "experiments/fixture_copy"
    write(tree / "experiments/make_fixture.py", FIXTURE)
    rerecord(tree)
    into = {t: "%s/%s/made" % (N.TASK_OUT, t) for t in N.TASK_IDS}
    made = ["index.json", "MANIFEST.sha256", "gates.txt"] + [f + ".npz" for f in T.FAMILIES]
    few = ["--no-memory-check", "--boot", "50", "--perm", "50", "--pseudo", "50", "--null-sims", "10", "--power-sims",
           "5"]
    lanes = {
        "cache": [T.step("fixture", "experiments/make_fixture.py", [], T.under(cache, *made), T.gates_pass)],
        "c13": [T.step("run_c13rd", N.C13 + "/run_c13rd.py", ["--cache", cache, "--out", into["c13"], "--parts",
                                                              "d3,d1", "--no-memory-check"], [])],
        "c14": [T.step("c14_run", N.C14 + "/c14_run.py", ["--cache", cache, "--dest", into["c14"]], []),
                T.step("c14_recheck", N.C14 + "/c14_recheck.py", ["--res", into["c14"], "--cache", cache], [])],
        "c15": [T.step("c15_run", N.C15 + "/c15_run.py", ["--cache", cache, "--out", into["c15"]] + few, [])],
        "c16": [T.step("c16_run", N.C16 + "/c16_run.py", ["--cache", copy, "--out", into["c16"]], [])],
        "c17": [T.step("c17_run", N.C17 + "/c17_run.py", ["--out", cache, "--dest", into["c17"]], [])]}
    # the names a real run writes, less what a fixture run leaves out: C13's D2 and its gate file, C17's gate file
    names = {"cache": [], "c13": ["d1.json", "d3.json"],
             "c14": ["c14.json", "c14.txt", "gates_rerun.txt", "verify/recheck.txt"],
             "c15": ["c15.json", "c15.txt", "gates_rerun.txt"], "c16": ["c16.json", "c16.txt", "gates_rerun.txt"],
             "c17": ["c17.json", "c17.txt", "verify/gates_c17.txt"]}
    keep = os.environ.get("PHASEB_KEEP")                                       # a folder for the records, for reading
    for task in tasks:
        rc = run_task(tree, task, lanes)
        if keep:
            shutil.copytree(tree / N.TASK_OUT / task, os.path.join(keep, task))
        r, done = steps_of(tree, task)
        logs = "".join(p.read_text(encoding="utf-8") for p in sorted((tree / N.TASK_OUT / task).glob("*.log")))
        assert rc == 0 and r["state"] == "done", (task, r["why"], done, logs[-1500:])
        assert [f[len(into[task]) + 1:] for f in T.files_under(tree, into[task])] == names[task], task
        if task == "cache":
            shutil.copytree(tree / cache, tree / copy)
