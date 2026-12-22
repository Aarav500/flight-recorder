"""Shared setup for the J5 screen tests. No model, no network, no AWS, no git write.

The pool is read from experiments/j5_task_pool/j5_tasks.py once it's committed. Until then, set J5_POOL_DIR to a
folder holding a copy of j5_tasks.py; its SHA-256 must be the pinned one. Tests that need the pool skip without it.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
LANE = Path(__file__).resolve().parents[1]
ROOT = LANE.parents[1]
for _p in (str(LANE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import screen_job as SJ  # noqa: E402


def pool_dir():
    d = ROOT / "experiments" / "j5_task_pool"
    if (d / "j5_tasks.py").is_file():
        return d
    env = os.environ.get("J5_POOL_DIR")
    if env and (Path(env) / "j5_tasks.py").is_file():
        return Path(env)
    return None


@pytest.fixture(scope="session")
def pool_bytes():
    d = pool_dir()
    if d is None:
        pytest.skip("no J5 pool: commit experiments/j5_task_pool/j5_tasks.py or set J5_POOL_DIR")
    data = (d / "j5_tasks.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == SJ.POOL_SHA256, "the pool copy isn't the pinned file"
    return data


@pytest.fixture(scope="session")
def pool(pool_bytes):
    d = str(pool_dir())
    if d not in sys.path:
        sys.path.insert(0, d)
    mod = importlib.import_module("j5_tasks")
    assert Path(mod.__file__).resolve().parent == Path(d).resolve()
    return mod


@pytest.fixture(scope="session")
def fns():
    return SJ.fr_functions()
