import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""A made-up repository for the FR-6 port's tests: a real git repository in a temp folder that holds only the files
the machine gets, with the frozen analysis itself and as many made-up runs and steps as the real data has. The one
change to the analysis is its memory limits, because the machine that runs the tests rarely has 3 GB free; the made-up
PRESPEC.md pins that copy.
Nothing under the real runs/ is opened here. From the repository root:

    PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/fr6_port/tests -q
"""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

PORT = Path(__file__).resolve().parents[1]
REPO = PORT.parents[1]
F6 = REPO / "experiments" / "fr6_benign_shift"
for p in (PORT, F6, F6 / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import fr6a_needs as N  # noqa: E402
import fr6a_task as T  # noqa: E402

LIMITS = "MEM_PHYS_GB, MEM_VIRT_GB, MEM_STEP_S, MEM_MAX_S = 3.0, 3.5, 60, 1800"
LOW = "MEM_PHYS_GB, MEM_VIRT_GB, MEM_STEP_S, MEM_MAX_S = 0.3, 0.3, 1, 5"


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false"] + list(args),
                          capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout


def write(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b if isinstance(b, bytes) else b.encode("utf-8"))
    return p


def commit(root, *paths):
    git(root, "add", "-f", "--", *paths)
    git(root, "commit", "-q", "--allow-empty", "-m", "test")


def settle(root):
    """Pins, task list, commit, record, commit: the order of PORT_NOTES.md."""
    write(root / N.NOTES, "".join(N.pin_rows_now(root)))
    write(root / N.TASK_LIST, json.dumps([N.task_entry(root)], indent=1) + "\n")
    commit(root, *(p for p in N.TRACKED if (root / p).is_file()))
    N.write_record(root)
    commit(root, N.RECORD)


@pytest.fixture(scope="session")
def base(tmp_path_factory):
    import fr6_fixtures as FX
    root = tmp_path_factory.mktemp("fr6a") / "work" / "repo"
    code = [p for p in N.TRACKED if p.endswith(".py")]
    for p in code:
        b = (REPO / p).read_bytes().replace(b"\r\n", b"\n")
        if p == N.ANALYSIS:
            assert b.count(LIMITS.encode()) == 1
            b = b.replace(LIMITS.encode(), LOW.encode())
        write(root / p, b)
    key, FX.KEY = FX.KEY, {}                        # production mode refuses a file that carries the fixture key
    try:
        h = [float(k) for k in range(1, 49)]
        FX.write_e1b(root / "runs", h, h[::-1])
        stask = FX.J.stage_plan("stask")
        FX.write_fr6(root / "runs", {p["run_id"]: (100.0, 1.0) for p in stask[:10]})
    finally:
        FX.KEY = key
    os.replace(root / "runs" / "e1b_primary_results.json", root / N.E1B_RESULTS)
    lp = root / N.LAUNCHES
    write(lp, json.dumps(json.loads(lp.read_text())["records"]))
    rows = "".join("%s  %s\n" % (N.sha256_lf((root / p).read_bytes()), p) for p in (
        N.ANALYSIS, N.F6 + "/fr6_methods.py", N.F6 + "/fr6_job.py", N.C18_COMMON, N.E1B_RESULTS))
    md = write(root / N.F6 / "PRESPEC.md", "# made-up plan for a test\n\n```pins\n%s```\n" % rows)
    write(root / N.F6 / "PRESPEC.sha256", "%s  PRESPEC.md\n" % N.sha256_lf(md.read_bytes()))
    write(root / N.F6 / "DEVIATIONS.md", "# made-up deviations\n\nlaunch fr6a\n")
    root.mkdir(exist_ok=True)
    git(root, "init", "-q")
    settle(root)
    return root


@pytest.fixture
def tree(base, tmp_path):
    root = tmp_path / "work" / "repo"
    shutil.copytree(base, root)
    return root


@pytest.fixture
def machine(tree):
    """The tree as the AWS machine has it: only the files in the task's needs, and no .git."""
    root = tree.parents[1] / "aws" / "repo"
    for p in N.needs(tree):
        write(root / p, (tree / p).read_bytes())
    return root


_spec = importlib.util.spec_from_file_location("_exe", PORT.parent / "c13_c17_port" / "tests" / "conftest.py")


def programs():
    """How a test puts a program named git on PATH: Windows starts only .exe files by a bare name."""
    if os.name != "nt":
        return T.linux_program
    sys.path.insert(0, str(PORT.parent / "c13_c17_port"))
    try:
        m = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(m)
    finally:
        sys.path.pop(0)
    return lambda folder, script, conf: m.exe_programs(folder, {"git": (script, conf)})


@pytest.fixture(scope="session")
def make():
    return programs()


def record(root):
    return json.loads((root / N.TASK_OUT / "record.json").read_text(encoding="ascii"))
