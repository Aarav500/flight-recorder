import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""C19's third blinded run as one task on an AWS CPU machine (C19's PRESPEC.md section 6b, DEVIATIONS.md D1).

    python -B experiments/c19_aws/c19_blinded3_task.py            the job, on the machine
    python -B experiments/c19_aws/c19_blinded3_task.py --check    on the PC, before a launch: runs no study

Seeds 9 to 13 can be used once. So the job first runs the same command at full size on seed 0, which C19's tests
already use, into a temporary folder. It prints that trial's exit code and time, drops its output, and stops before
the fresh seeds if the trial failed or the study wouldn't fit in the time left.
"""
import os
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANE = "experiments/c19_protocol_tests"
OUT = LANE + "/blinded3"
FREEZE = OUT + "/code_freeze.sha256"
SEEDS = "9,10,11,12,13"
STUDY = [LANE + "/c19_run.py", "--suite", "--seeds", SEEDS, "--out", OUT, "--code-freeze", FREEZE]
TIMEOUT_MIN = 240           # the task's timeout in launch_tasks.json
MARGIN = 1.1                # the study may take this many times five trials
RC_FOLDER, RC_TRIAL = 3, 4


def run(argv, quiet):
    """-> (exit code, seconds). quiet drops the output and leaves only an error's text."""
    t0 = time.monotonic()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rc = subprocess.run([sys.executable, "-B"] + argv, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL if quiet else None).returncode
    return rc, time.monotonic() - t0


def folder_problem(folder):
    names = sorted(p.name for p in Path(folder).iterdir()) if Path(folder).is_dir() else []
    if names == ["code_freeze.sha256"]:
        return None
    return "blinded3/ must hold the code-freeze file alone, not %s" % names


def job(run, folder, minutes):
    why = folder_problem(folder)
    if why:
        print("STOP: %s. Nothing was run." % why, flush=True)
        return RC_FOLDER
    with tempfile.TemporaryDirectory() as tmp:
        swap = {SEEDS: "0", OUT: tmp}
        rc, sec = run([swap.get(a, a) for a in STUDY], True)
    need = sec + MARGIN * len(SEEDS.split(",")) * sec
    print("trial on seed 0: exit code %d, %.0f s; with the study %.0f of %d min" % (rc, sec, need / 60, minutes),
          flush=True)
    if rc != 0 or need > minutes * 60:
        print("STOP before the study: seeds %s were not used." % SEEDS, flush=True)
        return RC_TRIAL
    rc, sec = run(STUDY, False)
    print("study: exit code %d, %.0f s" % (rc, sec), flush=True)
    return rc


def check():
    """The folder and the code against the freeze file, by C19's own check."""
    why = folder_problem(ROOT / OUT)
    if why:
        raise SystemExit("STOP: " + why)
    sys.path.insert(0, str(ROOT / LANE))
    import c19_faults as FX
    print("%d code files match the freeze file" % len(FX.check_code_freeze(ROOT / FREEZE)))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("usage: c19_blinded3_task.py [--check]")
    raise SystemExit(check() if sys.argv[1:] else job(run, ROOT / OUT, TIMEOUT_MIN))
