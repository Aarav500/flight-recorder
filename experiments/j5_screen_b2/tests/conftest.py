"""Shared setup for the second screen's tests. No model, no network, no AWS, no git write.

TEST_POOL is the pool the tests run on. Once screen_job.py's pin is set it's the committed pool, and a missing or
different file fails every test here. While the pin is unset it's standin_pool.py's made-up one, and SJ.POOL_SHA256
holds that one's hash for the test run. FILE_PIN keeps what the file says.

E is batch 1's frozen eligibility.py, loaded by the launcher's own loader. This folder has no copy of it.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
LANE = Path(__file__).resolve().parents[1]
ROOT = LANE.parents[1]
for _p in (str(LANE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import standin_pool  # noqa: E402
import screen_job as SJ  # noqa: E402

FILE_PIN = SJ.POOL_SHA256
PINNED = re.fullmatch(r"[0-9a-f]{64}", FILE_PIN) is not None
POOL_FILE = ROOT / "experiments" / "j5_task_pool_b2" / "j5_tasks_b2.py"
TEST_POOL = POOL_FILE.read_bytes() if PINNED else standin_pool.source()
SJ.POOL_SHA256 = FILE_PIN if PINNED else standin_pool.sha256(TEST_POOL)
assert SJ.check_pool.__defaults__ == (FILE_PIN,)
SJ.check_pool.__defaults__ = (SJ.POOL_SHA256,)                      # it took the file's pin when it was imported
assert standin_pool.sha256(TEST_POOL) == SJ.POOL_SHA256, "the pool file isn't the pinned one"

import launch_j5_screen as L  # noqa: E402

E = L.frozen_eligibility()
FROZEN = L.FROZEN_LANE


def pinned_template(sha256=None):
    """screen_job.py's LF bytes with the pin's one line holding the test pool's hash, as the freeze leaves it."""
    data = (LANE / "screen_job.py").read_bytes().replace(b"\r\n", b"\n")
    line = b'POOL_SHA256 = "%s"\n'
    assert data.count(line % FILE_PIN.encode()) == 1
    return data.replace(line % FILE_PIN.encode(), line % (SJ.POOL_SHA256 if sha256 is None else sha256).encode())


@pytest.fixture(scope="session")
def pool_bytes():
    return TEST_POOL


@pytest.fixture(scope="session")
def pool(tmp_path_factory):
    """The test pool, imported from a file. While the pin is unset that's a copy in a temp folder."""
    path = POOL_FILE
    if not PINNED:
        path = tmp_path_factory.mktemp("pool") / "j5_tasks_b2.py"
        path.write_bytes(TEST_POOL)
    spec = importlib.util.spec_from_file_location("j5_tasks_b2_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def fns():
    return SJ.fr_functions()
