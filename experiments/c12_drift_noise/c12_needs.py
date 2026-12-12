import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C12 inputs, every one repo-relative (paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md sections 3 and 4),
# and C12's two task entries for the AWS CPU runner (task "c12_fit", launch cpu2, and task "c12", launch cpu3;
# contract section 7 row (4)). Standard library only. It stops early,
# before the memory wait, when an input is missing; it reads no run file and changes no rule (DEVIATIONS.md section
# 9). c12_cpu_task.py runs it first; c12_run.py and c12_recheck.py, run as scripts, run it before they import numpy,
# c12_common, e1b_primary or paper/analysis, so a missing input stops with the STOP list below and not with an
# ImportError. Every path resolves from the repository root (this file's grandparent), never from the cwd, so the same
# code runs in the working tree and in the bundle at /work/repo.
#
#     python -B experiments/c12_drift_noise/c12_needs.py      # prints both task entries and what is missing
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# C12's own folder (PRESPEC.md and DEVIATIONS.md are hashed into the output; c12_snip.py formats the table)
OWN = tuple("experiments/c12_drift_noise/" + n for n in (
    "PRESPEC.md", "PRESPEC.sha256", "DEVIATIONS.md", "c12_common.py", "c12_run.py", "c12_recheck.py", "c12_snip.py",
    "c12_needs.py", "c12_cpu_task.py"))

# Code imported by c12_common: experiments/e1b_primary.py and what it imports (as C7's list), plus C3's forms and
# harness (read-only). The four paper/analysis files are imported by experiments/e1_primary.py at import time; the
# contract's dated row (1) lets exactly these four into a bundle (launch_cpu_aws.PAPER_ALLOWED).
PAPER = ("paper/analysis/_common.py", "paper/analysis/detection_metrics.py", "paper/analysis/grid_benchmark.py",
         "paper/analysis/threshold_sweep.py")
CODE = (
    "experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_event.py", "experiments/e1_detectors.py",
    "experiments/e1b_offline_gate.py", "experiments/e1b_labels.py", "experiments/e1b_registry.py",
    "experiments/event_candidates/sustained_drop_v2.py",
    "experiments/usd0_1210/causal/c3_forms.py", "experiments/usd0_1210/causal/fpi_harness.py",
    "benchmark/score_prime.py", "benchmark/harness.py", "anticipatory/curvature_detectors.py",
    "flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_codeset.py",
    "flightrecorder/repro/reward_testhack.py", "flightrecorder/repro/twin_gate.py",
) + PAPER

# Registered results and stored-data outputs C12 reads (none is written). phase2_grid.json is read at import by
# paper/analysis/grid_benchmark.py and detection_metrics.py; runs/e1/main_launch.json by e1b_primary._e1_data_manifest.
RESULTS_B = "experiments/e1b_primary_results.json"
RESULTS_E1 = "experiments/e1_primary_results.json"
DATA = (
    RESULTS_B, RESULTS_E1, "experiments/e1b_design/power/e1_inputs.json", "experiments/e1b_explore/out/xb4.json",
    "experiments/usd0_1210/causal/out/c3_rescore.json", "experiments/e1b_pins.json",
    "experiments/phase2/phase2_grid.json", "runs/e1b/main/MANIFEST.sha256", "runs/e1/main_launch.json",
)

# Run files: the 96 E1b runs named by e1b_primary_results.json used and the 48 E1 runs named by
# e1_primary_results.json used. The task entry needs the two folders whole, since the runner takes no glob
# (run_tasks.rel_path_problem refuses '*'); missing() still names the 144 files one by one.
# e1b_primary._e1_data_manifest hashes every runs/e1/main/*.json plus runs/e1/main_launch.json (49 files) against
# experiments/e1b_pins.json _e1_data, so runs/e1/main must hold those 48 JSON files and no other *.json.
RUN_DIRS = ("runs/e1b/main", "runs/e1/main")
N_E1B, N_E1 = 96, 48

# The task entry (contract section 4). Interpreter and pins: experiments/e1b_pins.json _env (CPython 3.13.14, numpy
# 2.4.3, scipy 1.17.1), which c12_cpu_task.py checks before any step. C12 runs no uv-managed second interpreter.
# Outputs: out/ (c12.json, c12.txt, c12_recheck.json) and verify/ (gates.txt, causality.txt, recheck.txt), named
# file by file since 2026-12-12 (two passes, below; before, the two folders whole).
# snip_c12.tex is left out on purpose: the local copy is a NOT RUN placeholder, and --collect refuses a task whose
# output would overwrite a file with other bytes; c12_snip.py rebuilds it locally from out/c12.json in seconds.
# Timeout: DELEGATED 2026-12-12. Estimate from the synthetic smoke run (harness 94-163 s on 150- and 400-step runs on
# the build machine): loading 144 files of 1-3 MB, the harness on 54 scorers x 3 runs of 400 steps, the read-ahead over
# 72 benign runs, the rows and the second-way check together under 15 minutes; 45 leaves a 3x margin and keeps the
# launch inside its line (since 2026-12-12 task c12 is launch cpu3: launch_cpu_aws.max_timeout_sum("cpu3", 1) is 92;
# the fit pass c12_fit is launch cpu2: max_timeout_sum("cpu2", 1) is 60).
TASK_ID = "c12"
TASK_PYTHON = "3.13.14"
TASK_WITH = ("numpy==2.4.3", "scipy==1.17.1")
TASK_TIMEOUT_MIN = 45

# Two passes (contract section 7 row (4), 2026-12-12; DEVIATIONS.md section 4, note of 2026-12-12): task c12_fit
# (launch cpu2) runs only `c12_run.py --fit-only`; task c12 (launch cpu3) runs the full build. Each mode of c12_run.py
# writes its own four files, named here (c12_run.py takes the names from here), and no name is shared:
#   --fit-only  out/c12_fit.json, out/c12_fit.txt, verify/c12_fit_gates.txt, verify/c12_fit_causality.txt
#               (a stop or a crash writes verify/c12_fit_gates.txt only)
#   full        out/c12.json, out/c12.txt, verify/gates.txt, verify/causality.txt
#               (a stop or a crash writes verify/gates.txt only); then c12_recheck.py writes out/c12_recheck.json and
#               verify/recheck.txt
# Both task entries declare these exact files, not the out/ and verify/ folders, so neither task's outputs lie under
# the other's (run_tasks.under, up to case) and --collect of one can never write, or refuse on, a file of the other.
# The DELEGATED mark at the top of DEVIATIONS.md applies to these names.
FOLDER = "experiments/c12_drift_noise"
OUT_DIR, VERIFY_DIR = FOLDER + "/out", FOLDER + "/verify"
RUN_NAMES = {"full": {"json": "c12.json", "txt": "c12.txt", "gates": "gates.txt", "causality": "causality.txt"},
             "fit": {"json": "c12_fit.json", "txt": "c12_fit.txt", "gates": "c12_fit_gates.txt",
                     "causality": "c12_fit_causality.txt"}}
RUN_DIR_OF = {"json": OUT_DIR, "txt": OUT_DIR, "gates": VERIFY_DIR, "causality": VERIFY_DIR}
RECHECK_OUTPUTS = (OUT_DIR + "/c12_recheck.json", VERIFY_DIR + "/recheck.txt")     # c12_recheck.py, full build only

FIT_TASK_ID = "c12_fit"
# DELEGATED 2026-12-12: the fit pass loads both datasets, runs every gate and the harness as the full build does and
# skips only the E1b block and the second-way check, so the full build's 45 minutes (3x its estimate) stays.
FIT_TIMEOUT_MIN = 45


def run_names(fit_only):
    """{"json", "txt", "gates", "causality"} -> file name, for one mode of c12_run.py."""
    return dict(RUN_NAMES["fit" if fit_only else "full"])


def run_outputs(fit_only):
    """The repo-relative files c12_run.py writes in one mode, in the order json, txt, gates, causality."""
    return [RUN_DIR_OF[k] + "/" + n for k, n in run_names(fit_only).items()]


TASK_OUTPUTS = tuple(run_outputs(False)) + RECHECK_OUTPUTS
FIT_TASK_OUTPUTS = tuple(run_outputs(True))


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
    """C12's task-spec entry for the full build (task c12, launch cpu3; contract section 4 and section 7 row (4)),
    exactly the 7 keys."""
    return {"id": TASK_ID, "cmd": ["python", "-B", "experiments/c12_drift_noise/c12_cpu_task.py"],
            "python": TASK_PYTHON, "with": list(TASK_WITH), "timeout_min": TASK_TIMEOUT_MIN,
            "outputs": list(TASK_OUTPUTS), "needs": needs()}


def fit_task_entry():
    """The first pass (task c12_fit, launch cpu2; contract section 7 row (4)), exactly the 7 keys: c12_cpu_task.py
    --fit-only runs only c12_run.py --fit-only. Same needs as the full build (c12_run.py checks every input of
    c12_needs.check() in both modes); outputs are the fit pass's four files only."""
    return {"id": FIT_TASK_ID, "cmd": ["python", "-B", "experiments/c12_drift_noise/c12_cpu_task.py", "--fit-only"],
            "python": TASK_PYTHON, "with": list(TASK_WITH), "timeout_min": FIT_TIMEOUT_MIN,
            "outputs": list(FIT_TASK_OUTPUTS), "needs": needs()}


def uv_on_path(environ=None, which=shutil.which):
    """Put uv's folder first on PATH when uv is not on it but the UV variable names it. -> the folder added, or None.

    The runner starts each task as `<work>/uvbin/uv run ...` with uv outside PATH, and uv names itself to the task only
    in the UV variable. C12 itself calls no uv; this keeps any child that does find it (as C7's port does). No rule
    changes."""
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
    from the two results files' used lists. [] when the bundle holds everything C12 reads."""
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
    e1dir = root / "runs" / "e1" / "main"
    extra = sorted(p.name for p in e1dir.glob("*.json")
                   if not p.name.startswith(("judge_judge05_", "judge_judge15_"))) if e1dir.is_dir() else []
    if extra:
        gone.append("runs/e1/main holds other *.json files (%s); the E1 data manifest counts every one" % ", ".join(
            extra[:5]))
    return gone


def check(root=None):
    """SystemExit (exit 1) naming every missing input; returns quietly otherwise."""
    gone = missing(root)
    if gone:
        raise SystemExit("STOP: C12 inputs missing (%d), before any memory wait or run file:\n  %s" % (
            len(gone), "\n  ".join(gone[:60])))


if __name__ == "__main__":
    print(json.dumps([fit_task_entry(), task_entry()], indent=1))
    g = missing()
    print("missing: %d%s" % (len(g), "" if not g else "\n  " + "\n  ".join(g)))
    raise SystemExit(2 if g else 0)
