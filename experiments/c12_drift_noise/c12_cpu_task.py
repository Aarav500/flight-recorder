import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C12 as one task on the AWS CPU runner (paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md, task "c12",
# launch cpu2). Written 2026-12-12 (DEVIATIONS.md section 9). It runs, in order and each in its own process under this
# interpreter:
#   c12_run.py      (gates, then out/c12.json, out/c12.txt, verify/gates.txt, verify/causality.txt)
#   c12_recheck.py  (out/c12_recheck.json, verify/recheck.txt)
#   c12_snip.py     (snip_c12.tex, formatting only; not a task output, see c12_needs.py)
# and stops at the first one that fails, with its exit code. Before any of them it checks, in a few seconds and with
# no run file read: every input in c12_needs.py is present; this interpreter, numpy and scipy are the versions
# experiments/e1b_pins.json _env names (3.13.14, 2.4.3, 1.17.1). C12 runs no offline gate, so no uv-managed second
# interpreter is checked. The checks add stops and remove none; no rule, threshold or estimand changes. Standard
# library only; it imports neither numpy nor any C12 scoring module.
#
# P4 (DEVIATIONS.md section 4): c12_run.py computes the E1 fit and then the E1b check in one process, so the E1b rows
# sit in out/c12.json before anyone reads the E1 rows. A definition bug found in the E1 rows after this task has run
# can then no longer be fixed "before the E1b check runs" as P4 requires; C12 would be reported as void and dropped,
# not fixed. A first pass that runs only `c12_run.py --fit-only` (the E1 fit, no E1b row) would keep P4's fix path
# open but needs a second launch. Which design runs is the main session's choice, and the author's veto.
#
#     uv run --no-project --python 3.13.14 --with numpy==2.4.3 --with scipy==1.17.1 \
#         python -B experiments/c12_drift_noise/c12_cpu_task.py
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c12_needs  # noqa: E402

STEPS = ("c12_run.py", "c12_recheck.py", "c12_snip.py")


def say(s):
    print("[c12_cpu_task] " + s, flush=True)


def env_problems(pins):
    """[] when the interpreter, numpy and scipy are the pinned ones."""
    want = pins["_env"]
    bad = []
    if platform.python_version() != want["python"]:
        bad.append("analysis Python is %s, not %s (e1b_pins.json _env)" % (platform.python_version(), want["python"]))
    for pkg in ("numpy", "scipy"):
        try:
            got = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            got = None
        if got != want[pkg]:
            bad.append("%s is %s, not %s (e1b_pins.json _env)" % (pkg, got, want[pkg]))
    return bad


def main(run=subprocess.run):
    added = c12_needs.uv_on_path()      # harmless when uv is already on PATH; children inherit PATH
    if added:
        say("uv was not on PATH; put the folder the UV variable names first on it (%s)" % (
            added if added.startswith("/work/") else "a folder outside /work, not printed"))
    c12_needs.check()
    pins = json.loads((ROOT / "experiments" / "e1b_pins.json").read_text(encoding="utf-8"))
    bad = env_problems(pins)
    if bad:
        raise SystemExit("STOP: C12 environment differs from the pins, before any run file:\n  " + "\n  ".join(bad))
    say("inputs present (%d entries), Python %s, numpy and scipy as pinned" % (len(c12_needs.needs()),
                                                                              platform.python_version()))
    for step in STEPS:
        say("start " + step)
        r = run([sys.executable, "-B", str(HERE / step)], cwd=str(ROOT), stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            say("%s failed with exit %d; later steps not run" % (step, r.returncode))
            return r.returncode
        say("done " + step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
