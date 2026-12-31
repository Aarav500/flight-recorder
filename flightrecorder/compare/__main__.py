"""Compare detectors on a folder of paired runs.

    python -m flightrecorder.compare LOGS                                    the study's main detector
    python -m flightrecorder.compare LOGS --detector my_file.py:MyDetector   yours
    python -m flightrecorder.compare LOGS --detector "KL level" --threshold 0.02

--detector can be given more than once, and then the p values are corrected for all of them. Give one --threshold per
detector, in the same order, or none. The exit code is 0 if the comparison ran, whatever it found, and 2 if it didn't.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from .logs import TIMINGS, load_pairs, rows_of
from .rule import compare_many, render, render_many
from .signals import check_signal, registered


def _find(name: str):
    known = registered()
    if name in known:
        return known[name]
    path, _, cls = name.rpartition(":")
    if not path.endswith(".py"):
        raise ValueError("no detector %r. Give FILE.py:CLASS or one of these:\n  %s" % (name, "\n  ".join(known)))
    if not Path(path).is_file():
        raise ValueError("there's no file " + path)
    spec = importlib.util.spec_from_file_location("your_detector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, cls):
        raise ValueError("%s has no class %s" % (path, cls))
    return getattr(module, cls)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m flightrecorder.compare", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs")
    p.add_argument("--detector", action="append")
    p.add_argument("--threshold", action="append", type=float)
    p.add_argument("--timing", choices=TIMINGS, default="live")
    p.add_argument("--out", help="write every number to this JSON file")
    a = p.parse_args(argv)
    names = a.detector or ["disagreement level"]
    try:
        if a.threshold and len(a.threshold) != len(names):
            raise ValueError("%d thresholds for %d detectors" % (len(a.threshold), len(names)))
        pairs, makers = load_pairs(a.logs), {}
        for name in names:
            make = _find(name)
            faults = check_signal(make, rows_of(pairs[0].hacking, a.timing))
            if faults:
                raise ValueError("%s:\n  %s" % (name, "\n  ".join(faults)))
            if make().name in makers:
                raise ValueError("two detectors are called %r" % make().name)
            makers[make().name] = make
        results = compare_many(makers, pairs, dict(zip(makers, a.threshold or [])), a.timing)
    except (OSError, ValueError) as e:
        print("STOP: %s" % e)
        return 2
    print(render_many(results) if len(results) > 1 else render(*results.values()))
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1) + "\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main())
