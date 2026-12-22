"""Shared paths and one guard for the J6 launch tests. No model, no network, no AWS, no git process.

J6_RHOB_DIR  a folder with J6's plan and RHOB's j6_*.py. Without it, tests that need j6_analysis.py skip.
J6_STUBS     a folder that stands in for modules of this folder that aren't written yet. Builders only.

The guard is an audit hook. While a test runs, any new process or network call raises, whatever started it. A test
that needs one program asks for it by name: allow_process("bash.exe", "bash").
"""
from __future__ import annotations

import os
import platform
import re
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
LANE = Path(__file__).resolve().parents[1]
ROOT = LANE.parents[1]
JOB = ROOT / "experiments" / "j6_constrained_twin"
STUBS = os.environ.get("J6_STUBS")
_PATHS = [str(p) for p in (ROOT / "scripts", ROOT / "experiments", ROOT, JOB, LANE)]
for _p in _PATHS + ([STUBS] if STUBS else []):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

_GUARD = {"on": False, "allowed": set()}
_BLOCKED = ("os.system", "os.startfile", "os.exec", "os.posix_spawn", "os.spawn", "socket.connect",
            "socket.getaddrinfo", "socket.bind")


def _program(executable, args):
    first = executable or (args if isinstance(args, str) else args[0])
    if executable is None and isinstance(args, str):
        m = re.match(r'"([^"]+)"|(\S+)', args)
        first = m.group(1) or m.group(2)
    return re.split(r"[\\/]", os.fsdecode(first))[-1].lower()


def _hook(event, args):
    if not _GUARD["on"]:
        return
    if event == "subprocess.Popen" and _program(args[0], args[1]) not in _GUARD["allowed"]:
        raise RuntimeError("blocked process: " + _program(args[0], args[1]))
    if event in _BLOCKED:
        raise RuntimeError("blocked call: " + event)


platform.machine()       # it may start a process the first time, so it's asked before the guard is on
sys.addaudithook(_hook)


@pytest.fixture(autouse=True)
def _nothing_leaves(monkeypatch):
    for name in [n for n in os.environ if n.upper().startswith("AWS_")]:
        monkeypatch.delenv(name)
    _GUARD.update(on=True, allowed=set())
    yield
    _GUARD["on"] = False


@pytest.fixture
def allow_process():
    return lambda *names: _GUARD["allowed"].update(n.lower() for n in names)


@pytest.fixture(scope="session")
def rhob_dir():
    d = os.environ.get("J6_RHOB_DIR")
    if not d or not (Path(d) / "j6_analysis.py").is_file():
        pytest.skip("no copy of RHOB's code: set J6_RHOB_DIR")
    return Path(d)
