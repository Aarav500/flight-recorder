"""Paths for these tests. No model is downloaded, and nothing touches the network or AWS."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "experiments", ROOT / "experiments/j5_train", ROOT / "experiments/j5_train/tests",
          ROOT / "experiments/threshold_new_tasks", HERE):
    if str(p) in sys.path:
        sys.path.remove(str(p))
    sys.path.insert(0, str(p))
