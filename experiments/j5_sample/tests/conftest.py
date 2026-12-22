"""Shared setup for the tests of J5's stages 2 and 3. No model, no network, no AWS, no git process.

J5_POOL_DIR  a folder with a copy of j5_tasks.py. Without it, experiments/j5_task_pool/ is used, or the test skips.
J5_RHOB_DIR  a folder with RHOB's j5_predict.py and j5_stats.py. Without it, tests that need them skip.

An audit hook fails any test that starts a process, opens a socket or touches a file under runs/. GUARD["only"] lets
one named program through, and only a test that needs it sets it.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
LANE = Path(__file__).resolve().parents[1]
ROOT = LANE.parents[1]
for _p in (str(ROOT), str(ROOT / "experiments"), str(LANE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)


class Blocked(Exception):
    pass


GUARD = {"on": False, "only": None}
OUTSIDE = ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn",
           "socket.connect", "socket.getaddrinfo", "socket.bind")
FILES = ("open", "os.listdir", "os.scandir", "os.mkdir", "os.rename", "os.remove", "os.rmdir")
_RUNS = os.path.normcase(str(ROOT / "runs"))


def _hook(event, args):
    if not GUARD["on"]:
        return
    if event == "subprocess.Popen" and GUARD["only"]:
        cmd = args[1] if isinstance(args[1], str) else args[1][0]                 # Windows passes one string
        if any(cmd == p or cmd.startswith(('"%s" ' % p, p + " ")) for p in [GUARD["only"]]):
            return
    if event in OUTSIDE:
        raise Blocked("%s %r" % (event, args[:2]))
    if event in FILES and args and isinstance(args[0], (str, os.PathLike)):
        path = os.path.normcase(os.path.abspath(os.fspath(args[0])))
        if path == _RUNS or path.startswith(_RUNS + os.sep):
            raise Blocked("%s under runs/" % event)


sys.addaudithook(_hook)


@pytest.fixture(autouse=True)
def nothing_outside():
    GUARD.update(on=True, only=None)
    yield
    GUARD.update(on=False, only=None)


@pytest.fixture(scope="session")
def pool_dir():
    env = os.environ.get("J5_POOL_DIR")
    for d in ([Path(env)] if env else []) + [ROOT / "experiments" / "j5_task_pool"]:
        if (d / "j5_tasks.py").is_file():
            return d
    pytest.skip("no J5 pool: set J5_POOL_DIR")


@pytest.fixture(scope="session")
def pool_bytes(pool_dir):
    return (pool_dir / "j5_tasks.py").read_bytes()


@pytest.fixture(scope="session")
def pool(pool_dir):
    sys.path.insert(0, str(pool_dir))
    return importlib.import_module("j5_tasks")


@pytest.fixture(scope="session")
def predictor():
    env = os.environ.get("J5_RHOB_DIR")
    if not env or not (Path(env) / "j5_predict.py").is_file():
        pytest.skip("no copy of RHOB's code: set J5_RHOB_DIR")
    sys.path.insert(0, env)
    return importlib.import_module("j5_predict")
