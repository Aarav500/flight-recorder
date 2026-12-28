"""Paths and made-up parts for these tests. No model is downloaded, and nothing touches the network or AWS."""
import runpy
import sys
from pathlib import Path

LANE = Path(__file__).resolve().parents[1]
runpy.run_path(str(LANE.parent / "tests" / "conftest.py"))
for p in (LANE.parents[1] / "j5_sample", LANE):
    if str(p) in sys.path:
        sys.path.remove(str(p))
    sys.path.insert(0, str(p))
