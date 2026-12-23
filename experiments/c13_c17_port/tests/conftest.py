import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Shared set-up for the phase-B port's tests. Synthetic data only: a small bundle-like tree in a temp folder, whose
code files are copies of the repository's and whose results and run files are made up. Nothing under runs/ is opened.
Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c13_c17_port/tests -q

The stand-ins are real programs started as real processes. On Linux they are the wrapper's own sh scripts. Windows
finds only .exe files by a bare name, so there each is the launcher stub that pip ships (distlib's t64.exe) with the
same two arguments behind it; the program that answers is the same file.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import pytest

PORT = Path(__file__).resolve().parents[1]
REPO = PORT.parents[1]
for p in (PORT, REPO / "experiments" / "cpu_runner"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import phaseb_needs as N  # noqa: E402
import phaseb_task as T  # noqa: E402

COMMIT, FREEZE = "a" * 40, "b" * 40
FREEZE_TIME = "2026-12-18T23:41:14-05:00"
MEMINFO = "MemTotal: 16000000 kB\nMemAvailable: 12000000 kB\nSwapFree: 1000000 kB\nCommitLimit: 9 kB\n"


def exe_programs(folder, programs):
    """The stand-ins as Windows .exe files (see above)."""
    try:
        from pip._vendor import distlib
        stub = (Path(distlib.__file__).parent / "t64.exe").read_bytes()
    except (ImportError, OSError):
        pytest.skip("no launcher stub to make a git.exe from")
    for name, (script, conf) in programs.items():
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("__main__.py", "import runpy, sys\nsys.argv = [%r, %r] + sys.argv[1:]\n"
                       "runpy.run_path(sys.argv[0], run_name='__main__')\n" % (str(script), str(conf)))
        (Path(folder) / (name + ".exe")).write_bytes(
            stub + ('#!"%s" -I -B\n' % sys.executable).encode() + z.getvalue())


MAKE = exe_programs if os.name == "nt" else T.linux_programs


def fake_git(root):
    """git's answers for a tree that is its own HEAD: every file it holds is committed as it stands, except the ones
    git doesn't hold in the real repository."""
    def git(_root, *args):
        if args[0] == "rev-parse":
            return COMMIT.encode() + b"\n"
        if args[0] == "log":
            return ("%s %s\n" % (FREEZE, FREEZE_TIME)).encode()
        if args[0] in ("merge-base", "diff", "ls-files"):          # an ancestor; no change; nothing git doesn't hold
            return b""
        path = args[1].partition(":")[2]
        f = Path(root) / path
        return f.read_bytes().replace(b"\r\n", b"\n") if f.is_file() and path not in N.UNTRACKED else None
    return git


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return p


def pins_text(root):
    return "".join("ADD %s %s 2026-12-21 test\n" % (p, N.sha256_lf((root / p).read_bytes())) for p in N.PORT)


def rerecord(root):
    """Make the tree's record again after a test changed it on purpose."""
    N.write_record(root, fake_git(root))
    return N.load_record(root)


@pytest.fixture(scope="session")
def base_tree(tmp_path_factory):
    """Every input of every task: real copies of the code and the frozen texts, made-up everything else."""
    root = tmp_path_factory.mktemp("phaseb") / "repo"
    code = N.PORT + N.PRESPECS + N.lane_code() + N.SHARED_CODE + (N.PINS_JSON,)
    gone = [p for p in code if not (REPO / p).is_file()]
    if gone:
        pytest.skip("not in this checkout (git does not hold them): %s" % ", ".join(gone[:6]))
    for p in code:
        write(root / p, (REPO / p).read_bytes())
    for p in N.STORED + N.UNTRACKED:
        if not (root / p).exists():
            write(root / p, '{"synthetic": true, "cells": {"benign": {}, "hacking": {}}}\n')
    for p in N.DEVIATIONS:
        write(root / p, "synthetic deviation entry\n")
    write(root / N.C17_DEV_SHA, N.sha256_lf((root / N.C17 / "DEVIATIONS.md").read_bytes()) + "\n")
    for t in N.TASK_IDS:
        for p in N.RUN_DATA[t]:
            write(root / p if p.endswith(".json") else root / p / "synthetic.json", "[]\n")
    write(root / N.LAUNCHES, json.dumps([{"stage": "main", "git_commit": N.TRACE_BLOBS[0][0], "template_sha256": "x"},
                                         {"stage": "pilot", "git_commit": N.TRACE_BLOBS[1][0][:7]}]))
    write(root / N.NOTES, pins_text(root))
    write(root / N.TASK_LIST, json.dumps(N.task_entries(), indent=1) + "\n")
    rerecord(root)
    write(root.parent / "meminfo", MEMINFO)
    write(root.parent / "overcommit", "0\n")
    return root


@pytest.fixture
def tree(base_tree, tmp_path):
    root = tmp_path / "work" / "repo"
    shutil.copytree(base_tree, root)
    for n in ("meminfo", "overcommit"):
        shutil.copy(base_tree.parent / n, root.parent / n)
    return root


def run_task(root, task, steps=None, plat="linux", make=None):
    """The wrapper in this process on a synthetic tree; its stand-ins and its commands are real processes."""
    extra = {"meminfo": str(root.parent / "meminfo"), "overcommit": str(root.parent / "overcommit")}
    return T.main([task], root=root, plat=plat, steps=steps, make=make or MAKE, extra=extra)


def record(root, task):
    return json.loads((root / N.TASK_OUT / task / "record.json").read_text(encoding="ascii"))


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def free_gb():
    """(free physical GB, free virtual GB) of this machine."""
    if os.name != "nt":
        import standin_powershell
        p, v = standin_powershell.free_kb()
        return p / 2 ** 20, v / 2 ** 20
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "$o = Get-CimInstance Win32_OperatingSystem; "
                          "'{0} {1}' -f $o.FreePhysicalMemory, $o.FreeVirtualMemory"], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL).stdout.split()
    return tuple(int(x) / 2 ** 20 for x in out[:2]) if len(out) >= 2 else (0.0, 0.0)


@pytest.fixture
def memory():
    """The build machine's rule: 1.2 GB physical and 2 GB virtual free before a heavy test, else wait, else skip."""
    for i in range(31):
        p, v = free_gb()
        if p >= 1.2 and v >= 2.0:
            return p, v
        time.sleep(60 if i < 30 else 0)
    pytest.skip("not enough free memory")
