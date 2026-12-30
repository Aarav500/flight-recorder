"""Runs every part of the live check, one after another, and writes one report.

    python -X utf8 -B experiments/live_trl_v2/run_all.py REPORT.txt [--any-version]

A part passes if pytest passes it and at least one test ran. The exit code is 0 if every part passes. --any-version
leaves out the one test that wants TRL 1.14.2 and transformers 5.19.0, for trying the adapter with other versions.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FR = HERE.parents[1]
PARTS = [HERE / ("test_%s.py" % k) for k in ("checker", "a", "b", "c", "d")]       # the quick one first


def python(*args):
    paths = os.pathsep.join([str(FR), str(FR / "tests"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return subprocess.run([sys.executable, "-X", "utf8", "-B", *args], cwd=FR, text=True, encoding="utf-8",
                          errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env={**os.environ, "PYTHONPATH": paths, "PYTHONDONTWRITEBYTECODE": "1"})


def run(parts, report, any_version=False):
    text, words = [python("-m", "flightrecorder.adapters.versions").stdout.rstrip(), ""], []
    for part in parts:
        t = time.time()
        r = python("-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(Path(part).parent),
                   *(["-k", "not test_versions"] if any_version else []), str(part))
        word = "PASSED" if r.returncode == 0 and re.search(r"\b[1-9]\d* passed", r.stdout) else "FAILED"
        words.append(word)
        line = "%-18s %s  %.0f s" % (Path(part).name, word, time.time() - t)
        print(line, flush=True)
        text += [line, r.stdout.rstrip(), ""]
    outcome = "PASSED" if words and set(words) == {"PASSED"} else "FAILED"
    text.append("ALL PARTS: " + outcome)
    Path(report).write_text("\n".join(text).encode("ascii", "replace").decode() + "\n", "ascii", newline="\n")
    print(text[-1])
    return int(outcome != "PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report", type=Path)
    ap.add_argument("--any-version", action="store_true")
    a = ap.parse_args()
    sys.exit(run(PARTS, a.report, a.any_version))
