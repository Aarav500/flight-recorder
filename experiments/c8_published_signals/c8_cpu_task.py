import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C8 as one task on the AWS CPU runner (paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md, task "c8").
# Added 2026-12-12 (DEVIATIONS.md section 13), modelled on experiments/c7_completion_monitors/c7_cpu_task.py. It runs,
# in order and each in its own process under this interpreter:
#   c8_run.py      (gates, then out/c8a.json, c8a.txt, c8b.json, c8b.txt, c8_summary.txt, c8a_series.json and
#                   verify/gates_2026-12-11.txt)
#   c8_recheck.py  (verify/recheck_2026-12-11.txt; exit 1 if any comparison differs)
#   c8_snip.py     (snip_c8.tex, formatting only)
# and stops at the first one that fails, with its exit code. Before any of them it checks, in a few seconds and with
# no run file read: every input in c8_needs.py is present; this interpreter, numpy and scipy are the versions
# experiments/e1b_pins.json _env names (3.13.14, 2.4.3, 1.17.1); scikit-learn is XB11J's data.sklearn_version
# (1.8.0, the version c8_run.py's gate wants); joblib and threadpoolctl are the task's pins; uv runs the pinned
# offline-gate interpreter (_offline_gate.interpreter, 3.12.15) with no download. The checks add stops and remove
# none; no rule, threshold or estimand changes. Standard library only; it imports neither numpy nor any C8 scoring
# module.
#
# uv on the instance: the runner installs uv outside PATH and starts this file as `<work>/uvbin/uv run ...`, so uv
# reaches its child only as the UV variable. First of all, c8_needs.uv_on_path() puts that folder first on PATH, so
# the bare `uv` that the environment check and the offline gate call is found, here and in every step (children
# inherit PATH). The runner installs both allowed Pythons in every launch (run_tasks.pythons_to_install).
#
#     uv run --no-project --python 3.13.14 --with numpy==2.4.3 --with scipy==1.17.1 --with scikit-learn==1.8.0 \
#         --with joblib==1.5.3 --with threadpoolctl==3.6.0 python -B experiments/c8_published_signals/c8_cpu_task.py
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c8_needs  # noqa: E402

STEPS = ("c8_run.py", "c8_recheck.py", "c8_snip.py")
XB11J = ROOT / "experiments" / "e1b_explore" / "out" / "xb11.json"


def say(s):
    print("[c8_cpu_task] " + s, flush=True)


def wanted(pins, sklearn_version):
    """{distribution: version} this task must run with: e1b_pins.json _env for numpy and scipy, XB11J's scikit-learn,
    and the task's own pins for scikit-learn's two dependencies."""
    task = dict(p.split("==", 1) for p in c8_needs.TASK_WITH)
    return {"numpy": pins["_env"]["numpy"], "scipy": pins["_env"]["scipy"], "scikit-learn": sklearn_version,
            "joblib": task["joblib"], "threadpoolctl": task["threadpoolctl"]}


def env_problems(pins, sklearn_version, run=subprocess.run):
    """[] when the interpreter, the five packages and the uv-managed offline-gate interpreter are the pinned ones."""
    bad = []
    want_py = pins["_env"]["python"]
    if platform.python_version() != want_py:
        bad.append("analysis Python is %s, not %s (e1b_pins.json _env)" % (platform.python_version(), want_py))
    task = dict(p.split("==", 1) for p in c8_needs.TASK_WITH)
    for pkg, want in wanted(pins, sklearn_version).items():
        try:
            got = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            got = None
        if got != want:
            bad.append("%s is %s, not %s" % (pkg, got, want))
        if task.get(pkg) != want:
            bad.append("the task pins %s==%s, but C8 needs %s" % (pkg, task.get(pkg), want))
    gpy = pins["_offline_gate"]["interpreter"]
    cmd = ["uv", "run", "--no-project", "--python", gpy, "--managed-python", "--no-python-downloads", "python", "-I",
           "-B", "-c", "import platform; print(platform.python_version())"]
    try:
        r = run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        got = r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        got = None
    if got != gpy:
        bad.append("uv cannot run the managed CPython %s with no download (got %s); install it first with "
                   "`uv python install %s`" % (gpy, got, gpy))
    return bad


def main(run=subprocess.run):
    added = c8_needs.uv_on_path()       # before anything calls `uv` (see the header); children inherit PATH
    if added:
        say("uv was not on PATH; put the folder the UV variable names first on it (%s)" % (
            added if added.startswith("/work/") else "a folder outside /work, not printed"))
    c8_needs.check()
    pins = json.loads((ROOT / "experiments" / "e1b_pins.json").read_text(encoding="utf-8"))
    skl = json.loads(XB11J.read_text(encoding="utf-8"))["data"]["sklearn_version"]
    bad = env_problems(pins, skl, run)
    if bad:
        raise SystemExit("STOP: C8 environment differs from the pins, before any run file:\n  " + "\n  ".join(bad))
    say("inputs present (%d entries), Python %s, numpy, scipy, scikit-learn, joblib and threadpoolctl as pinned, "
        "offline gate %s runnable" % (len(c8_needs.needs()), platform.python_version(),
                                      pins["_offline_gate"]["interpreter"]))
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
