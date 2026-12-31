"""Both installs from nothing, as tests. They need the internet and take minutes, so the usual test run, which reads
tests/ only, leaves them out:

    python -m pytest -q examples/test_fresh_install.py

Each report is printed even if the test passes, so a log of the run keeps it.
"""
import subprocess
import sys
from pathlib import Path

import pytest

FR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind,steps", [("--light", 6), ("", 10 if sys.platform.startswith("linux") else 9)])
def test_from_nothing(tmp_path, capsys, kind, steps):
    done = subprocess.run([sys.executable, "-B", "examples/fresh_install.py", "--dir", str(tmp_path / "new"),
                           *kind.split()], cwd=FR, text=True, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with capsys.disabled():
        print(done.stdout)
    assert done.returncode == 0 and "PASS: %d of %d steps ran" % (steps, steps) in done.stdout
