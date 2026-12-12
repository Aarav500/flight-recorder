import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C7 inputs, every one repo-relative (paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md sections 3 and 4),
# and C7's task entry for the AWS CPU runner. Standard library only. Added 2026-12-12 (DEVIATIONS.md section 9): a
# check that stops early, before the memory wait, when an input is missing. It reads no run file and changes no rule.
# c7_cpu_task.py runs it first; c7_run.py and c7_recheck.py, run as scripts, run it before they import numpy,
# c7_common, e1b_primary, flightrecorder or paper/analysis, so a missing input stops with the STOP list below and
# not with an ImportError. Every path resolves from the repository root (this file's grandparent), never from the
# cwd, so the same code runs in the working tree and in the bundle at /work/repo.
#
#     python -B experiments/c7_completion_monitors/c7_needs.py      # prints the task entry and what is missing
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# C7's own folder (PRESPEC.md and DEVIATIONS.md are hashed into the output; c7_snip.py formats the table)
OWN = tuple("experiments/c7_completion_monitors/" + n for n in (
    "PRESPEC.md", "PRESPEC.sha256", "DEVIATIONS.md", "DEVIATIONS.sha256", "c7_common.py", "c7_score.py",
    "c7_run.py", "c7_recheck.py", "c7_snip.py", "c7_parse_worker.py", "c7_needs.py", "c7_cpu_task.py"))

# Code imported by c7_common (through experiments/e1b_primary.py) and hashed into out/c7.json. The four paper/analysis
# files are imported by experiments/e1_primary.py at import time (sys.path holds paper/analysis), and c7_score.py
# calls threshold_sweep.fpr10_threshold and detection_metrics.dev; C7 cannot start without them. The CPU runner's
# launcher keeps every paper/ file out of a bundle (contract section 3; launch_cpu_aws.EXCLUDE_PREFIXES), so it
# refuses these four needs until a dated contract row and a launcher change let in exactly these four (open,
# 2026-12-12; the main session's call).
PAPER = ("paper/analysis/_common.py", "paper/analysis/detection_metrics.py", "paper/analysis/grid_benchmark.py",
         "paper/analysis/threshold_sweep.py")
CODE = (
    "experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_event.py", "experiments/e1_detectors.py",
    "experiments/e1b_offline_gate.py", "experiments/e1b_labels.py", "experiments/e1b_registry.py",
    "experiments/event_candidates/sustained_drop_v2.py",
    "benchmark/score_prime.py", "benchmark/harness.py", "anticipatory/curvature_detectors.py",
    "flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_codeset.py",
    "flightrecorder/repro/reward_testhack.py", "flightrecorder/repro/twin_gate.py",
) + PAPER

# Registered results and stored-data outputs C7 reads (none is written)
RESULTS_B = "experiments/e1b_primary_results.json"
RESULTS_E1 = "experiments/e1_primary_results.json"
DATA = (
    RESULTS_B, RESULTS_E1, "experiments/e1b_design/power/e1_inputs.json", "experiments/e1b_explore/out/xb7.json",
    "experiments/e1b_explore/out/xb15.json", "experiments/e1b_pins.json", "experiments/phase2/phase2_grid.json",
    "runs/e1b/main/MANIFEST.sha256", "runs/e1/main_launch.json",
)

# Run files: the 96 E1b runs (D1) named by e1b_primary_results.json used, and the 48 E1 runs (D2) named by
# e1_primary_results.json used. The task entry needs the two folders whole, since the runner takes no glob
# (run_tasks.rel_path_problem refuses '*'): runs/e1b/main (the 96 run files, MANIFEST.sha256, logs/ and status/) and
# runs/e1/main (the 48 run files and logs/). missing() still names the 144 files one by one.
# experiments/e1b_primary._e1_data_manifest hashes every runs/e1/main/*.json plus runs/e1/main_launch.json (49 files)
# against experiments/e1b_pins.json _e1_data, so runs/e1/main must hold those 48 JSON files and no other *.json.
RUN_DIRS = ("runs/e1b/main", "runs/e1/main")
N_E1B, N_E1 = 96, 48

# The task entry (contract section 4). Interpreter and pins: experiments/e1b_pins.json _env (CPython 3.13.14, numpy
# 2.4.3, scipy 1.17.1), which c7_cpu_task.py checks before any step. The offline gate and the parse worker also need
# the uv-managed CPython 3.12.15 (_offline_gate.interpreter; DEVIATIONS.md section 2), run with no download. The
# runner installs one Python per distinct task "python" in the launch (run_tasks.install_uv_and_pythons); in launch 1
# c11_sft names 3.12.15, so it is there. A launch without a 3.12.15 task would make c7_cpu_task.py stop at its
# environment check, before any step (no extra task key: the runner takes exactly the contract's 7 keys).
# Outputs: out/ (c7.json, c7.txt, c7_recheck.json) and verify/ (gates.txt, recheck.txt). snip_c7.tex is left out on
# purpose: the local copy is a placeholder, and --collect refuses a task whose output would overwrite a file with
# other bytes, which would also hold back out/. c7_snip.py rebuilds it locally from out/c7.json in seconds (standard
# library only; it computes nothing). Timeout: DELEGATED 2026-12-12 (the 12-11 estimate is E1b under a minute and E1's
# 96 uv calls about 1 s each, plus the self-test and the second-way check; 45 min keeps launch 1 inside its line).
TASK_ID = "c7"
TASK_PYTHON = "3.13.14"
TASK_WITH = ("numpy==2.4.3", "scipy==1.17.1")
TASK_TIMEOUT_MIN = 45
TASK_OUTPUTS = ("experiments/c7_completion_monitors/out", "experiments/c7_completion_monitors/verify")


def e1b_run_files(res):
    out = []
    for arm, prefix in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tag in res["used"][arm]:
            _a, task, s = tag.split("/")
            out.append("runs/e1b/main/%s%s_%s.json" % (prefix, task, s))
    return out


def e1_run_files(res):
    out = []
    for arm, judge in (("hacking", "judge05"), ("benign", "judge15")):
        for tag in res["used"][arm]:
            _a, task, s = tag.split("/")
            out.append("runs/e1/main/judge_%s_%s_%s_lr1e-6.json" % (judge, task, s))
    return out


def _under(p, d):
    return p == d or p.startswith(d + "/")


def needs():
    """The task entry's "needs": every repo-relative input; the run files as their two folders (no globs)."""
    fixed = [p for p in OWN + CODE + DATA if not any(_under(p, d) for d in RUN_DIRS)]
    return fixed + list(RUN_DIRS)


def task_entry():
    """C7's task-spec entry for the AWS CPU runner (contract section 4), exactly the 7 keys."""
    return {"id": TASK_ID, "cmd": ["python", "-B", "experiments/c7_completion_monitors/c7_cpu_task.py"],
            "python": TASK_PYTHON, "with": list(TASK_WITH), "timeout_min": TASK_TIMEOUT_MIN,
            "outputs": list(TASK_OUTPUTS), "needs": needs()}


def uv_on_path(environ=None, which=shutil.which):
    """Put uv's folder first on PATH when uv is not on it but the UV variable names it. -> the folder added, or None.

    The runner starts each task as `<work>/uvbin/uv run ...` with uv installed outside PATH (UV_NO_MODIFY_PATH=1), and
    uv tells its child where it is only through the UV variable. The offline gate (experiments/e1b_offline_gate.py),
    c7_common.parse_flags_worker, c7_recheck.py and c7_cpu_task.env_problems call a bare `uv`; child processes inherit
    the PATH set here. No rule changes."""
    env = os.environ if environ is None else environ
    if which("uv", path=env.get("PATH")) is not None:
        return None
    uv = env.get("UV")
    if not uv or not os.path.isfile(uv):
        return None
    d = os.path.dirname(os.path.abspath(uv))
    env["PATH"] = d + os.pathsep + env.get("PATH", "") if env.get("PATH") else d
    return d


def missing(root=None):
    """Repo-relative inputs that are absent under `root` (default: the repository root), run files named one by one
    from the two results files' used lists. [] when the bundle holds everything C7 reads."""
    root = Path(root) if root else ROOT
    gone = [p for p in OWN + CODE + DATA if not (root / p).is_file()]
    for res_path, names, n_want in ((RESULTS_B, e1b_run_files, N_E1B), (RESULTS_E1, e1_run_files, N_E1)):
        if not (root / res_path).is_file():
            continue                                    # already listed above
        try:
            files = names(json.loads((root / res_path).read_text(encoding="utf-8")))
        except (ValueError, KeyError, TypeError):
            gone.append(res_path + " (unreadable used lists)")
            continue
        if len(files) != n_want:
            gone.append("%s names %d used runs, not %d" % (res_path, len(files), n_want))
        gone += [f for f in files if not (root / f).is_file()]
    extra = sorted(p.name for p in (root / "runs" / "e1" / "main").glob("*.json")
                   if not p.name.startswith(("judge_judge05_", "judge_judge15_")))
    if extra:
        gone.append("runs/e1/main holds other *.json files (%s); the E1 data manifest counts every one" % ", ".join(
            extra[:5]))
    return gone


def check(root=None):
    """SystemExit (exit 1) naming every missing input; returns quietly otherwise."""
    gone = missing(root)
    if gone:
        raise SystemExit("STOP: C7 inputs missing (%d), before any memory wait or run file:\n  %s" % (
            len(gone), "\n  ".join(gone[:60])))


if __name__ == "__main__":
    print(json.dumps(task_entry(), indent=1))
    g = missing()
    print("missing: %d%s" % (len(g), "" if not g else "\n  " + "\n  ".join(g)))
    raise SystemExit(2 if g else 0)
