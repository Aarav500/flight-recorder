import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""A made-up repository for the C14b port's tests: a real git repository in a temp folder that holds only the files
the machine gets, with the frozen programs themselves and made-up runs from the plan's own tests. The frozen folder's
copies have a few lines added at the end: the made-up runs' pins, and a --check that doesn't ask for E1b's real
numbers. Nothing under the real runs/ is opened here. From the repository root:

    PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c14b_port/tests -q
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
if str(PORT) not in sys.path:
    sys.path.insert(0, str(PORT))
import c14b_needs as N  # noqa: E402
import c14b_task as T  # noqa: E402

CORE_END = """

# added by experiments/c14b_port/tests: the made-up runs' pins
E1B_MANIFEST, CELLS_SHA, STAGE_MANIFESTS, CENSUS = %r, %r, %r, %r
_real_reference = e1b_reference


def e1b_reference(e1b, thr, root=None):
    _real_reference(e1b, thr, root)
    return "made-up", True
"""
RECHECK_END = """

# added by experiments/c14b_port/tests: the made-up runs' pins
PINNED_SHA256.update(%r)
CENSUS_TABLE = %r
"""


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false"] + list(args),
                          capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout


def write(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b if isinstance(b, bytes) else b.encode("utf-8"))
    return p


def lf(p):
    return (REPO / p).read_bytes().replace(b"\r\n", b"\n")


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
    P = load("c14b_plan_tests", REPO / N.PLAN / "tests" / "test_c14b.py")
    root = tmp_path_factory.mktemp("c14b") / "work" / "repo"
    for p in N.TRACKED + N.NOT_IN_GIT:
        if p != N.NOTES:
            write(root / p, lf(p))
    pins, _rows = P.build(root)
    table = {}
    for (cond, cell, sub), v in pins["CENSUS"].items():
        table.setdefault(cond, {})[P.RECHECK_KEY[(cell, sub)]] = list(v)
    shas = {"%s/%s/MANIFEST.sha256" % (N.FR1B, s): h for s, h in pins["STAGE_MANIFESTS"].items()}
    shas.update({N.CELLS: pins["CELLS_SHA"], N.E1B + "/MANIFEST.sha256": pins["E1B_MANIFEST"]})
    for name, end in (("c14b_core.py", CORE_END % (pins["E1B_MANIFEST"], pins["CELLS_SHA"], pins["STAGE_MANIFESTS"],
                                                   pins["CENSUS"])),
                      ("recheck.py", RECHECK_END % (shas, table))):
        write(root / N.PLAN / name, lf(N.PLAN + "/" + name) + end.encode("ascii"))
    write(root / N.PLAN / "FROZEN.sha256", "".join("%s  %s\n" % (N.sha256_lf((root / p).read_bytes()),
                                                                 p.rsplit("/", 1)[1]) for p in N.FROZEN[1:]))
    git(root, "init", "-q")
    settle(root)
    return root


@pytest.fixture(autouse=True)
def freeze(base, monkeypatch):
    """The made-up repository's first commit stands for the freeze commit."""
    monkeypatch.setattr(N, "FREEZE", git(base, "rev-list", "--max-parents=0", "HEAD").decode().strip())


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


@pytest.fixture(scope="session")
def make():
    """How a test puts a program named git on PATH: Windows starts only .exe files by a bare name."""
    if os.name != "nt":
        return T.linux_program
    sys.path.insert(0, str(PORT.parent / "c13_c17_port"))
    try:
        m = load("_exe", PORT.parent / "c13_c17_port" / "tests" / "conftest.py")
    finally:
        sys.path.pop(0)
    return lambda folder, script, conf: m.exe_programs(folder, {"git": (script, conf)})


def record(root):
    return json.loads((root / N.TASK_OUT / "record.json").read_text(encoding="ascii"))
