"""Installs Flight Recorder into a new, empty environment and tries it there. Nothing else on the computer changes.

    python examples/fresh_install.py --light     the detector comparison only: no TRL and no torch
    python examples/fresh_install.py             everything: the versions of TRL and its packages that the adapter was
                                                 tried with, the demo, and the adapter's own live check
    ... --plan                                   prints the commands and runs nothing

It writes a report with each step's time and the size on disk, and stops at the first step that fails. The exit code
is 0 if every step passed. The new environment goes into --dir, which must not exist yet, and you can delete it
afterwards. It needs no graphics card, and Python 3.13 is what the adapter was tried with. Standard library only.
"""
import argparse
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FR = Path(__file__).resolve().parents[1]
WANT = "experiments/live_trl_v2/requirements.txt"
CPU_TORCH = "https://download.pytorch.org/whl/cpu"


def plan(folder: Path, light: bool) -> list[tuple[str, list[str]]]:
    env = folder / "env"
    py = str(env / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    pip = [py, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check", "-q"]
    steps = [("make an empty environment", [sys.executable, "-m", "venv", str(env)])]
    if light:
        steps.append(("install Flight Recorder", pip + ["-e", "."]))
    else:
        if sys.platform.startswith("linux"):               # the usual Linux build brings gigabytes for graphics cards
            torch = next(x for x in (FR / WANT).read_text().split() if x.startswith("torch=="))
            steps.append(("install torch for the CPU", pip + [torch, "--index-url", CPU_TORCH]))
        steps += [("install Flight Recorder and TRL", pip + ["-e", ".", "-r", WANT]),
                  ("the versions are the ones that were tried", [py, "-m", "flightrecorder.adapters.versions"])]
    steps += [("the packages fit together", [py, "-m", "pip", "check"]),
              ("compare a detector on the stored runs", [py, "-m", "flightrecorder.compare", "examples/logs"]),
              ("compare a detector of your own", [py, "-m", "flightrecorder.compare", "examples/logs", "--detector",
                                                  "examples/custom_detector.py:CutOffVelocity"]),
              ("check a report card", [py, "-m", "flightrecorder.compare.card", "check",
                                       "experiments/report_card/card.json"])]
    if not light:
        steps += [("train the demo inside TRL", [py, "examples/grpo_demo.py", "--out", str(folder / "demo")]),
                  ("the adapter's live check", [py, "experiments/live_trl_v2/run_all.py", str(folder / "live.txt")])]
    return steps


def run_steps(steps, cwd) -> list[dict]:
    """Runs them in order and stops after the first that fails."""
    clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    rows = []
    for name, command in steps:
        print("%s ..." % name, flush=True)
        t = time.time()
        r = subprocess.run(command, cwd=cwd, env={**clean, "PYTHONUTF8": "1"}, text=True, encoding="utf-8",
                           errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        rows.append({"name": name, "exit": r.returncode, "seconds": time.time() - t, "tail": r.stdout[-4000:]})
        if r.returncode:
            break
    return rows


def size(folder: Path) -> float:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink()) / 1e9


def report(rows: list[dict], planned: int | None = None, gigabytes: float | None = None) -> str:
    good = all(r["exit"] == 0 for r in rows) and len(rows) == (planned or len(rows))
    out = ["%s: %d of %d steps ran" % ("PASS" if good else "FAIL", len(rows), planned or len(rows)),
           "%s %s, Python %s, %s processors" % (platform.system(), platform.machine(), platform.python_version(),
                                                os.cpu_count())]
    if gigabytes is not None:
        out.append("The new environment takes %.2f GB" % gigabytes)
    out += ["%-44s %s %6.0f s" % (r["name"], "ok    " if r["exit"] == 0 else "FAILED", r["seconds"]) for r in rows]
    for r in rows:
        if r["tail"].strip():
            out += ["", "----- " + r["name"], r["tail"].strip()]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--light", action="store_true", help="no TRL and no torch")
    ap.add_argument("--plan", action="store_true", help="print the commands and run nothing")
    ap.add_argument("--dir", type=Path, help="where to put the new environment. It must not exist yet")
    a = ap.parse_args(argv)
    if a.plan:
        for name, command in plan(a.dir or Path("NEW_FOLDER"), a.light):
            print("# %s\n%s" % (name, " ".join(command)))
        return 0
    if a.dir and a.dir.exists():
        ap.error("%s is already there. Give a folder that doesn't exist yet" % a.dir)
    folder = (a.dir or Path(tempfile.mkdtemp(prefix="flight_recorder_"))).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    steps = plan(folder, a.light)
    rows = run_steps(steps, FR)
    text = report(rows, len(steps), size(folder / "env"))
    (folder / "report.txt").write_text(text, encoding="utf-8")
    print("\n%s\nThe report is %s" % (text, folder / "report.txt"))
    return 0 if text.startswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
