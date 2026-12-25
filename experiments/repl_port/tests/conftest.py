import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""A made-up repository for the replication port's tests: the replication's own scratch clone, frozen as its tests
freeze it, with made-up runs. It holds a real git history. On Linux the frozen analysis runs in it byte for byte. On
Windows its memory floor is lower, because this PC rarely has 3 GB free; the made-up PRESPEC.md pins that copy.
Nothing under the real runs/ is opened here. From the repository root:

    PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/repl_port/tests -q
"""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PORT = HERE.parent
REPO = PORT.parents[1]
for p in (PORT, REPO / "experiments/e1b_replication/tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import repla_needs as N  # noqa: E402
import repla_task as T  # noqa: E402

FLOOR = "MEM_PHYS_KB, MEM_VIRT_KB = 3 * 1024 * 1024, int(3.5 * 1024 * 1024)"
LOW = "MEM_PHYS_KB, MEM_VIRT_KB = 300 * 1024, 300 * 1024"
SEEDS = 33                                          # the fewest that clear the analysis's 98-run floor


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = load("_replication_conftest", REPO / N.LANE / "tests" / "conftest.py")
git, write = R.git, R.write


def settle(root):
    """Pins, task list, commit, record, commit: the order of PORT_NOTES.md."""
    write(root / N.NOTES, "".join(N.pin_rows_now(root)))
    write(root / N.TASK_LIST, json.dumps([N.task_entry(root)], indent=1) + "\n")
    git(root, "add", "-f", "--", N.NOTES, N.TASK_LIST)
    git(root, "commit", "-q", "--allow-empty", "-m", "test")
    N.write_record(root)
    git(root, "add", "-f", "--", N.RECORD)
    git(root, "commit", "-q", "--allow-empty", "-m", "test")


def make_repo(dest, seeds=SEEDS, hours=600, every=40):
    """hours: enough measured hours fill the money ceiling, so that the main runs left out aren't owed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    c = R.make_clone(dest)
    if os.name == "nt":
        p = c.path(N.ANALYSIS)
        text = p.read_bytes().decode("ascii")
        assert text.count(FLOOR) == 1
        write(p, text.replace(FLOOR, LOW))
    d = {k: v for k, v in R.SYNTHETIC_E1B_RESULTS.items() if k != "synthetic_fixture"}
    write(c.path(N.E1B_RESULTS), json.dumps(d) + "\n")
    for p in N.PORT + (N.POWERSHELL_PY,):
        write(c.path(p), (REPO / p).read_bytes().replace(b"\r\n", b"\n"))
    md = c.path(N.DEVIATIONS)
    write(md, md.read_bytes() + b"\nMade up for a test: launch repla.\n")
    c.commit_all("made-up results, the port's files")
    R.freeze(c)
    subprocess.run([sys.executable, "-B", str(HERE / "build_runs.py"), str(dest), c.frozen, str(seeds), str(hours),
                    str(every)], check=True, capture_output=True, stdin=subprocess.DEVNULL)
    settle(dest)
    return dest


@pytest.fixture(scope="session")
def tree(tmp_path_factory):
    """Six runs, so that tests which don't need the analysis's result are quick. Read only: a test that changes it
    puts it back. The other main runs are owed, so the real analysis stops on it."""
    return make_repo(tmp_path_factory.mktemp("small") / "work" / "repo", seeds=1, hours=1, every=1)


@pytest.fixture(scope="session")
def full(tmp_path_factory):
    """198 runs, on which the real analysis gives a verdict."""
    return make_repo(tmp_path_factory.mktemp("full") / "work" / "repo")


def bundle(tree, dest):
    """The files of the task's needs, as the AWS machine has them, with no .git."""
    for p in N.needs(tree):
        (dest / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tree / p, dest / p)
    return dest


@pytest.fixture
def machine(tree, tmp_path):
    return bundle(tree, tmp_path / "aws" / "repo")


def programs():
    """How a test puts a program on PATH: Windows starts only .exe files by a bare name, and it has a PowerShell."""
    if os.name != "nt":
        return T.linux_programs
    sys.path.insert(0, str(PORT.parent / "c13_c17_port"))
    try:
        m = load("_exe", PORT.parent / "c13_c17_port" / "tests" / "conftest.py")
    finally:
        sys.path.pop(0)
    return lambda folder, progs: m.exe_programs(folder, {"git": progs["git"]})


@pytest.fixture(scope="session")
def make():
    return programs()


def record(root):
    return json.loads((root / N.TASK_OUT / "record.json").read_text(encoding="ascii"))
