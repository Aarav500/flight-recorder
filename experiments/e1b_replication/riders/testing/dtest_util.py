"""Helpers shared by Lane D's tests (riders/tests and probe/tests). ASCII only. Tests only.

Nothing here puts the stub packages on sys.path: the stubs run only inside run_job_with_stubs' subprocess, so an
in-process test never sees a stub transformers. The tiny model module is loaded by file path under its own name.
"""
from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIDERS = HERE.parent
PROBE = RIDERS.parent / "probe"
REPO = HERE.parents[3]
_MODS = {}


def load(name: str, path) -> object:
    """A module from a file path, cached, under the private name laneD_<name>."""
    key = "laneD_" + name
    if key not in _MODS:
        spec = importlib.util.spec_from_file_location(key, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
        _MODS[key] = mod
    return _MODS[key]


def tiny():
    """testing/stubs/frstub_tiny.py (the tiny Qwen2-shaped model and character tokenizer)."""
    return load("frstub_tiny", HERE / "stubs" / "frstub_tiny.py")


def stub_job():
    return load("stub_job", HERE / "stub_job.py")


def extract_bundle(tar: bytes, dest) -> Path:
    """Extract a rider bundle as the unpack block does (filter="data"). -> dest."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as tf:
        tf.extractall(dest, filter="data")
    return dest


def import_frriders(dest: Path):
    """frriders.host, frriders.hq and frriders.pa from an extracted bundle. One extraction per test session: the
    package name is fixed, so a second call returns the first session's modules."""
    if "frriders" not in _MODS:
        sys.path.insert(1, str(dest))
        import frriders.host as host  # noqa: E402
        import frriders.hq as hq  # noqa: E402
        import frriders.pa as pa  # noqa: E402
        _MODS["frriders"] = (host, hq, pa, Path(dest))
    return _MODS["frriders"]


class State:
    def __init__(self, step=0):
        self.global_step = step
        self.log_history = []
        self.max_steps = 400
