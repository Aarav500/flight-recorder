"""Shared set-up of the scoring job's tests. It loads the J6 launch tests' own conftest.py and hands on its names: the
guard that blocks every process and every network call while a test runs, allow_process() and rhob_dir, and ROOT, LANE
and JOB, which those tests' helpers import from "conftest". So their stand-ins for AWS, git and bash, and their
builder of made-up runs, serve here too. HERE is this job's folder.

Run this folder's tests in a pytest of their own: a run that also takes J6's tests would mix the two conftest.py.
J6_RHOB_DIR names the joint repository's j6_fixed_reward folder. Without it the end-to-end test skips.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
_theirs = HERE.parent / "j6_launch" / "tests" / "conftest.py"
_spec = importlib.util.spec_from_file_location("j6_launch_conftest", _theirs)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ROOT, LANE, JOB, STUBS = _mod.ROOT, _mod.LANE, _mod.JOB, _mod.STUBS
_nothing_leaves, allow_process, rhob_dir = _mod._nothing_leaves, _mod.allow_process, _mod.rhob_dir
for _p in (str(_theirs.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import j6_registry as R  # noqa: E402
import synth_j6  # noqa: E402


@pytest.fixture(scope="session")
def raw_files(tmp_path_factory):
    """get(k): (path, run) of made-up main C run number k in task and seed order, written once by C's own logging code
    with its made-up judge. Seeds differ, so no two are alike."""
    top, made = tmp_path_factory.mktemp("raw"), {}
    runs = sorted(R.main_runs(), key=lambda r: (r.task, r.seed))

    def get(k):
        if k not in made:
            path = top / (runs[k].run_id + ".json")
            synth_j6.make("constrained", runs[k].task, runs[k].seed, path)
            made[k] = path
        return made[k], runs[k]
    return get


@pytest.fixture
def world(tmp_path, monkeypatch, capsys):
    """The launcher's made-up world (first8_world.World)."""
    from first8_world import World
    return World(tmp_path, monkeypatch, capsys)
