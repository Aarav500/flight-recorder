import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C12 on the AWS CPU runner (paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md), in two passes since
# 2026-12-12 (contract section 7 row (4); DEVIATIONS.md section 4, note of 2026-12-12). Written 2026-12-12
# (DEVIATIONS.md section 9). Two modes, each step in its own process under this interpreter:
#   --fit-only  (task "c12_fit", launch cpu2) only
#                 c12_run.py --fit-only  (gates, then out/c12_fit.json, out/c12_fit.txt, verify/c12_fit_gates.txt,
#                                         verify/c12_fit_causality.txt; no E1b row)
#   no argument (task "c12", launch cpu3), in order
#                 c12_run.py      (gates, then out/c12.json, out/c12.txt, verify/gates.txt, verify/causality.txt)
#                 c12_recheck.py  (out/c12_recheck.json, verify/recheck.txt)
#                 c12_snip.py     (snip_c12.tex, formatting only; not a task output, see c12_needs.py)
# The two modes share no output file (c12_needs.RUN_NAMES). Any other argument is refused before any check. It stops at
# the first step that fails, with its exit code. Before any step it checks, in a few seconds and with
# no run file read: every input in c12_needs.py is present; this interpreter, numpy and scipy are the versions
# experiments/e1b_pins.json _env names (3.13.14, 2.4.3, 1.17.1). C12 runs no offline gate, so no uv-managed second
# interpreter is checked. The checks add stops and remove none; no rule, threshold or estimand changes. Standard
# library only; it imports neither numpy nor any C12 scoring module.
#
# P4 (DEVIATIONS.md section 4): the first pass computes the E1 fit and no E1b row; its E1 rows are read for definition
# bugs before the second pass (the full build, which computes the E1b check) is launched, so a bug found there can be
# fixed before the E1b check runs. Chosen by the main session per contract row (4); the author can veto it.
#
#     uv run --no-project --python 3.13.14 --with numpy==2.4.3 --with scipy==1.17.1 \
#         python -B experiments/c12_drift_noise/c12_cpu_task.py [--fit-only]
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c12_needs  # noqa: E402

STEPS = (("c12_run.py",), ("c12_recheck.py",), ("c12_snip.py",))        # task c12, the full build (cpu3)
FIT_STEPS = (("c12_run.py", "--fit-only"),)                               # task c12_fit, the first pass (cpu2)
USAGE = "usage: c12_cpu_task.py [--fit-only]"


def steps_for(argv):
    """-> FIT_STEPS for ["--fit-only"], STEPS for no argument; SystemExit (exit 2) for anything else."""
    argv = list(argv)
    if argv == ["--fit-only"]:
        return FIT_STEPS
    if not argv:
        return STEPS
    print("[c12_cpu_task] REFUSED (exit 2): arguments %s; %s" % (" ".join(map(repr, argv)), USAGE), file=sys.stderr,
          flush=True)
    raise SystemExit(2)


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


def main(run=subprocess.run, argv=()):
    """argv: () for the full build, ("--fit-only",) for the first pass (the script passes sys.argv[1:])."""
    steps = steps_for(argv)
    added = c12_needs.uv_on_path()      # harmless when uv is already on PATH; children inherit PATH
    if added:
        say("uv was not on PATH; put the folder the UV variable names first on it (%s)" % (
            added if added.startswith("/work/") else "a folder outside /work, not printed"))
    c12_needs.check()
    pins = json.loads((ROOT / "experiments" / "e1b_pins.json").read_text(encoding="utf-8"))
    bad = env_problems(pins)
    if bad:
        raise SystemExit("STOP: C12 environment differs from the pins, before any run file:\n  " + "\n  ".join(bad))
    say("inputs present (%d entries), Python %s, numpy and scipy as pinned; %s" % (
        len(c12_needs.needs()), platform.python_version(),
        "first pass (--fit-only): c12_run.py --fit-only only" if steps == FIT_STEPS else "full build"))
    for step in steps:
        name = " ".join(step)
        say("start " + name)
        r = run([sys.executable, "-B", str(HERE / step[0])] + list(step[1:]), cwd=str(ROOT), stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            say("%s failed with exit %d; later steps not run" % (name, r.returncode))
            return r.returncode
        say("done " + name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(argv=sys.argv[1:]))
