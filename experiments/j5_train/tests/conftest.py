"""Shared paths for the J5 training tests. No model, no network, no AWS, no git process.

J5_POOL_DIR  a folder with a copy of j5_tasks.py. Without it, experiments/j5_task_pool/ is used, or the test skips.
J5_RHOB_DIR  a folder with J5's plan, layout.jsonl and RHOB's j5_*.py. Without it, tests that need them skip.
J5_STUBS     a folder that stands in for modules of this folder that aren't written yet. Builders only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
LANE = Path(__file__).resolve().parents[1]
ROOT = LANE.parents[1]
STUBS = os.environ.get("J5_STUBS")
for _p in [str(ROOT), str(ROOT / "experiments"), str(LANE)] + ([STUBS] if STUBS else []):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)


@pytest.fixture(scope="session")
def pool_dir():
    env = os.environ.get("J5_POOL_DIR")
    for d in ([Path(env)] if env else []) + [ROOT / "experiments" / "j5_task_pool"]:
        if (d / "j5_tasks.py").is_file():
            return d
    pytest.skip("no J5 pool: set J5_POOL_DIR")


@pytest.fixture(scope="session")
def rhob_dir():
    env = os.environ.get("J5_RHOB_DIR")
    if not env or not (Path(env) / "j5_analysis.py").is_file():
        pytest.skip("no copy of RHOB's code: set J5_RHOB_DIR")
    return Path(env)
