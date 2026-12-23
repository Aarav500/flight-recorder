import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Shared set-up for the phase-C port's tests: a small bundle-like tree in a temp folder, whose code and frozen texts
are copies of the repository's and whose results and run files are made up. Nothing under runs/ is opened. Run from
the repository root:

    PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/cpu_port_c18_c22/tests -q

The small helpers are the ones of launch phaseb's tests (experiments/c13_c17_port/tests/conftest.py), read from a
private copy that is pointed at this launch's lists. That file isn't edited.
"""
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

PORT = Path(__file__).resolve().parents[1]
REPO = PORT.parents[1]
for p in (PORT, REPO / "experiments" / "cpu_runner"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import phasec_needs  # noqa: E402
import phasec_task  # noqa: E402

N, T = phasec_needs.N, phasec_task.T
_spec = importlib.util.spec_from_file_location("_phaseb_test_helpers",
                                               REPO / "experiments/c13_c17_port/tests/conftest.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
H.N, H.T = N, T
write, fake_git, rerecord, run_task, record, free_gb = (H.write, H.fake_git, H.rerecord, H.run_task, H.record,
                                                        H.free_gb)
COMMIT = H.COMMIT
RUNS = {"e1": "runs/e1/main/a.json", "e1b": "runs/e1b/main/b.json", "fr1": "runs/fr1/screen/c.json"}


def made_up_index(root):
    """An index.json that names one made-up run file per family, with its hash, in the cache's own field names."""
    fams = {f: {"runs": [{"run_id": f, "source_path": p, "source_sha256_lf": N.sha256_lf((root / p).read_bytes())}]}
            for f, p in RUNS.items()}
    return json.dumps({"source_kind": "made up", "families": fams}) + "\n"


@pytest.fixture(scope="session")
def base_tree(tmp_path_factory):
    """Every input of every task: real copies of the code and the frozen texts, made-up everything else."""
    root = tmp_path_factory.mktemp("phasec") / "repo"
    code = N.PORT + N.PRESPECS + N.lane_code() + N.SHARED_CODE + (N.PINS_JSON,)
    gone = [p for p in code if not (REPO / p).is_file()]
    if gone and all(p in N.UNTRACKED for p in gone):
        pytest.skip("not in this checkout (git does not hold them): %s" % ", ".join(gone[:6]))
    assert gone == []
    for p in code:
        write(root / p, (REPO / p).read_bytes())
    for p in N.STORED + N.UNTRACKED:
        if not (root / p).exists():
            write(root / p, '{"synthetic": true, "cells": {"benign": {}, "hacking": {}}}\n')
    for p in N.DEVIATIONS:
        write(root / p, "synthetic deviation entry\n")
    write(root / N.C17_DEV_SHA, N.sha256_lf((root / N.C17 / "DEVIATIONS.md").read_bytes()) + "\n")
    for p in RUNS.values():
        write(root / p, "[]\n")
    write(root / phasec_needs.INDEX, made_up_index(root))
    write(root / N.NOTES, H.pins_text(root))
    write(root / N.TASK_LIST, json.dumps(N.task_entries(), indent=1) + "\n")
    rerecord(root)
    write(root.parent / "meminfo", H.MEMINFO)
    write(root.parent / "overcommit", "0\n")
    return root


@pytest.fixture
def tree(base_tree, tmp_path):
    root = tmp_path / "work" / "repo"
    shutil.copytree(base_tree, root)
    for n in ("meminfo", "overcommit"):
        shutil.copy(base_tree.parent / n, root.parent / n)
    return root


def child_env(root):
    """The environment the wrapper gives a frozen command, with the stand-ins first on PATH, for a test that starts
    one itself. The caller closes the stand-ins."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    return T.StandIns(root, env, H.MAKE, {"meminfo": str(root.parent / "meminfo"),
                                          "overcommit": str(root.parent / "overcommit")})


@pytest.fixture
def memory():
    """The build machine's rule: 1.2 GB physical and 2 GB virtual free before a heavy test, else wait, else skip."""
    import time
    for i in range(31):
        p, v = free_gb()
        if p >= 1.2 and v >= 2.0:
            return p, v
        time.sleep(60 if i < 30 else 0)
    pytest.skip("not enough free memory")
