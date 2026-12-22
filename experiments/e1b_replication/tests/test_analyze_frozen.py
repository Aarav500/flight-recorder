"""Contract 7.4 and 8: the registered analysis's freeze check, in the frozen clone, as subprocesses. It passes there
(both pins blocks, the import trace of the process), then stops at the missing launches.json; a changed pinned file
makes it refuse before anything is read. No run file exists in the clone. ASCII only."""
import os
import subprocess
import sys

from conftest import LANE


def _run(c, timeout=900):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-B", str(c.path(LANE + "/analyze_repl.py"))], cwd=str(c.root), env=env,
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def test_freeze_check_passes_then_stops_without_launch_records(frozen_clone, primary):
    c = frozen_clone
    if c.path("runs/e1b_repl/launches.json").exists():       # another test launched a smoke leg in this clone
        os.replace(c.path("runs/e1b_repl/launches.json"), c.path("runs/e1b_repl/launches.json.bak"))
    try:
        rc, out = _run(c)
    finally:
        if c.path("runs/e1b_repl/launches.json.bak").exists():
            os.replace(c.path("runs/e1b_repl/launches.json.bak"), c.path("runs/e1b_repl/launches.json"))
    assert rc != 0 and "PROVENANCE FAILURE: no readable launches.json" in out, out[-3000:]
    assert "the freeze does not hold" not in out


def test_freeze_check_refuses_a_changed_pinned_file(frozen_clone, primary):
    c = frozen_clone
    for rel in ("experiments/e1_event.py", "paper/analysis/_common.py"):
        p = c.path(rel)
        orig = p.read_bytes()
        try:
            p.write_bytes(orig + b"\n# changed after the freeze\n")
            rc, out = _run(c)
        finally:
            p.write_bytes(orig)
        assert rc != 0 and "the freeze does not hold" in out and "%s differs from its pin" % rel in out, out[-3000:]
