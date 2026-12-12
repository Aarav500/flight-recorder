import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C8 inputs, every one repo-relative (paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md sections 3 and 4),
# and C8's task entry for the AWS CPU runner. Standard library only. Added 2026-12-12 (DEVIATIONS.md section 13): a
# check that stops early, before the memory wait, when an input is missing. It reads no run file and changes no rule.
# c8_cpu_task.py runs it first; c8_run.py and c8_recheck.py, run as scripts, run it before they import c8_common,
# e1b_primary, XB11C, flightrecorder or paper/analysis, so a missing input stops with the STOP list below and not with
# an ImportError. Every path resolves from the repository root (this file's grandparent), never from the cwd, so the
# same code runs in the working tree and in the bundle at /work/repo. Modelled on
# experiments/c7_completion_monitors/c7_needs.py (C7 DEVIATIONS.md section 9).
#
#     python -B experiments/c8_published_signals/c8_needs.py      # prints the task entry and what is missing
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# C8's own folder. c8_run.py checks PRESPEC.md against PRESPEC.sha256 and hashes c8_common.py and c8_run.py into
# out/c8a.json; c8_recheck.py hashes PRESPEC.md; c8_snip.py formats the tables. DEVIATIONS.md and test_c8_scoring.py
# are not read by any step, so they are not needs.
OWN = tuple("experiments/c8_published_signals/" + n for n in (
    "PRESPEC.md", "PRESPEC.sha256", "c8_common.py", "c8_run.py", "c8_recheck.py", "c8_snip.py", "c8_needs.py",
    "c8_cpu_task.py"))

# Code C8 imports (a static trace of the imports from c8_run.py, c8_recheck.py, c8_snip.py and the offline gate's
# child, experiments/e1b_offline_gate.py, 2026-12-12). c8_common.py imports experiments/e1b_primary.py, which imports
# experiments/e1_primary.py, which imports the four paper/analysis scripts at import time (sys.path holds
# paper/analysis); contract section 7 row (1) lets exactly these four into a bundle. XB11C
# (experiments/e1b_explore/xb11_abahana_model.py) gives the features, design and fits. c8_recheck.py imports
# flightrecorder/repro/twin_gate.py. Left out on purpose: experiments/e1_power.py, experiments/e1_supplementary.py and
# flightrecorder/repro/prime_source_c.py, which only the self-tests and pin writers import, inside functions C8 never
# calls. The list is C7's code list (c7_needs.CODE) plus XB11C.
PAPER = ("paper/analysis/_common.py", "paper/analysis/detection_metrics.py", "paper/analysis/grid_benchmark.py",
         "paper/analysis/threshold_sweep.py")
CODE = (
    "experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_event.py", "experiments/e1_detectors.py",
    "experiments/e1b_offline_gate.py", "experiments/e1b_labels.py", "experiments/e1b_registry.py",
    "experiments/event_candidates/sustained_drop_v2.py",
    "benchmark/score_prime.py", "benchmark/harness.py", "anticipatory/curvature_detectors.py",
    "flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_codeset.py",
    "flightrecorder/repro/reward_testhack.py", "flightrecorder/repro/twin_gate.py",
    "experiments/e1b_explore/xb11_abahana_model.py",
) + PAPER

# Registered results and stored-data files C8 reads (none is written). The loaders, from c8_common.py, c8_run.py and
# c8_recheck.py: RESULTS_B, RESULTS_E1, E1_INPUTS, XB11J, PINS_B, MANIFEST_B, J3_B, J3_E1; phase2_grid.json is read at
# import by paper/analysis/detection_metrics.py, grid_benchmark.py and benchmark/harness.py; runs/e1/main_launch.json
# by e1b_primary._e1_data_manifest (with every runs/e1/main/*.json, against e1b_pins.json _e1_data).
RESULTS_B = "experiments/e1b_primary_results.json"
RESULTS_E1 = "experiments/e1_primary_results.json"
DATA = (
    RESULTS_B, RESULTS_E1, "experiments/e1b_design/power/e1_inputs.json", "experiments/e1b_explore/out/xb11.json",
    "experiments/e1b_pins.json", "experiments/phase2/phase2_grid.json", "runs/e1b/main/MANIFEST.sha256",
    "runs/e1b/j3/qwen25_7b.json", "experiments/e1_rescore/results/qwen25_7b.json", "runs/e1/main_launch.json",
)

# Run files: the 96 E1b runs named by e1b_primary_results.json used and the 48 E1 runs named by
# e1_primary_results.json used (c8_common.load_e1b and load_e1, c8_recheck.main). The task entry needs the two folders
# whole, since the runner takes no glob: runs/e1b/main (run files, MANIFEST.sha256, logs/, status/) and runs/e1/main
# (run files, logs/). missing() still names the 144 files one by one. e1b_primary._e1_data_manifest hashes every
# runs/e1/main/*.json plus runs/e1/main_launch.json (49 files) against e1b_pins.json _e1_data, so runs/e1/main must
# hold those 48 JSON files and no other *.json.
RUN_DIRS = ("runs/e1b/main", "runs/e1/main")
N_E1B, N_E1 = 96, 48

# The task entry (contract section 4). Interpreter and pins: experiments/e1b_pins.json _env (CPython 3.13.14, numpy
# 2.4.3, scipy 1.17.1); scikit-learn 1.8.0 is XB11J's data.sklearn_version, which c8_run.py gates on (numpy too);
# joblib 1.5.3 and threadpoolctl 3.6.0 (scikit-learn's own dependencies) are the local versions the 2026-12-11
# attempts ran with, pinned so uv resolves nothing by itself. c8_cpu_task.py checks all of these before any step.
# The offline gate (B2c on E1, DEVIATIONS.md section 6) also needs uv's managed CPython 3.12.15 (e1b_pins.json
# _offline_gate.interpreter), run with no download; the runner installs both allowed Pythons in every launch
# (run_tasks.pythons_to_install). Outputs: out/ (c8a.json, c8a.txt, c8b.json, c8b.txt, c8_summary.txt,
# c8a_series.json) and verify/ (gates_2026-12-11.txt, recheck_2026-12-11.txt; the file names are section 11's).
# verify/ is not a need, so on the instance it holds only what the steps write, none of which exists locally, and
# --collect adds them beside the local verify/ files. snip_c8.tex is left out on purpose, as C7 leaves out its snip:
# c8_snip.py (standard library, formatting only) rebuilds it locally from out/ in seconds, and an output file that
# already exists locally with other bytes would make --collect refuse the whole task, out/ included.
# Timeout: DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final text
# and can veto it. Estimate: imports, gates and the 144 file reads a few minutes; the logistic fits,
# the 2,000-draw run bootstraps and the offline gate (ast.parse of 3,840 completions, one uv call) a few minutes
# more; c8_recheck.py about as long again; uv's package install about a minute. 60 min is several times that and
# keeps launch 1 (c7 45 min + c8 60 min = 105 of the 137 min that fit USD 1.00) inside its line.
TASK_ID = "c8"
TASK_PYTHON = "3.13.14"
TASK_WITH = ("numpy==2.4.3", "scipy==1.17.1", "scikit-learn==1.8.0", "joblib==1.5.3", "threadpoolctl==3.6.0")
TASK_TIMEOUT_MIN = 60
TASK_OUTPUTS = ("experiments/c8_published_signals/out", "experiments/c8_published_signals/verify")


def e1b_run_files(res):
    """c8_common.load_e1b's names, in its order."""
    out = []
    for arm, prefix in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tag in res["used"][arm]:
            _a, task, s = tag.split("/")
            out.append("runs/e1b/main/%s%s_%s.json" % (prefix, task, s))
    return out


def e1_run_files(res):
    """c8_common.e1_file's names, in load_e1's order."""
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
    """C8's task-spec entry for the AWS CPU runner (contract section 4), exactly the 7 keys."""
    return {"id": TASK_ID, "cmd": ["python", "-B", "experiments/c8_published_signals/c8_cpu_task.py"],
            "python": TASK_PYTHON, "with": list(TASK_WITH), "timeout_min": TASK_TIMEOUT_MIN,
            "outputs": list(TASK_OUTPUTS), "needs": needs()}


def uv_on_path(environ=None, which=shutil.which):
    """Put uv's folder first on PATH when uv is not on it but the UV variable names it. -> the folder added, or None.

    The runner starts each task as `<work>/uvbin/uv run ...` with uv installed outside PATH (UV_NO_MODIFY_PATH=1), and
    uv tells its child where it is only through the UV variable. The offline gate (experiments/e1b_offline_gate.py,
    called by c8_common.offline_g_steps) and c8_cpu_task.env_problems call a bare `uv`; child processes inherit the
    PATH set here. No rule changes. (The same function as c7_needs.uv_on_path.)"""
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
    from the two results files' used lists. [] when the bundle holds everything C8 reads."""
    root = Path(root) if root else ROOT
    gone = [p for p in OWN + CODE + DATA if not (root / p).is_file()]
    for res_path, names, n_want in ((RESULTS_B, e1b_run_files, N_E1B), (RESULTS_E1, e1_run_files, N_E1)):
        if not (root / res_path).is_file():
            continue                                    # already listed above
        try:
            files = names(json.loads((root / res_path).read_text(encoding="utf-8")))
        except (ValueError, KeyError, TypeError, AttributeError):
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
        raise SystemExit("STOP: C8 inputs missing (%d), before any memory wait or run file:\n  %s" % (
            len(gone), "\n  ".join(gone[:60])))


if __name__ == "__main__":
    print(json.dumps(task_entry(), indent=1))
    g = missing()
    print("missing: %d%s" % (len(g), "" if not g else "\n  " + "\n  ".join(g)))
    raise SystemExit(2 if g else 0)
