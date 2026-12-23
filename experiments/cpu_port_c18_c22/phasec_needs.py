import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Phase B of the C18 to C22 lanes on the AWS CPU runner (experiments/cpu_runner/README.md): the five task entries of
# launch phasec, the inputs each needs, the pins of the port's files, and the HEAD record that stands in for git on
# the instance. PORT_NOTES.md says what differs from the frozen texts and why.
#
#   c19  a trial on made-up data, then c19_run.py --real     c21  c21_run.py, then c21_recheck.py
#   c18  c18_run.py (refused unless c19 finished)            c22  c22_run.py
#   c20  c20_run.py
#
# The code is launch phaseb's (experiments/c13_c17_port/phaseb_needs.py), which already ran on AWS and isn't edited:
# this loads a private copy of it as N and sets this launch's lists on that copy. Standard library only. Nothing here
# parses a run file. --check-head hashes the 150 run files C20 reads and compares them with the cache's index.json.
#
#     python -B experiments/cpu_port_c18_c22/phasec_needs.py                # the task entries, then what is missing
#     python -B experiments/cpu_port_c18_c22/phasec_needs.py --tasks        # the entries alone, as launch_tasks.json
#     python -B experiments/cpu_port_c18_c22/phasec_needs.py --pins         # the ADD rows for PORT_NOTES.md
#     python -B experiments/cpu_port_c18_c22/phasec_needs.py --record       # rewrites phasec_head_record.json
#     python -B experiments/cpu_port_c18_c22/phasec_needs.py --check-head   # exit 1 unless everything holds at HEAD;
#                                                       # the launcher (launch_phasec_aws.py) runs it
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDER = "experiments/cpu_port_c18_c22"             # C19 scans folders named c13_* to c23_*, so not one of those
PHASEB = "experiments/c13_c17_port"                 # launch phaseb's folder, whose files are reused as they are


def load_private(rel, name):
    """A second copy of a repository module under a private name, so the ordinary import of it stays as it is."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def set_all(module, values, what):
    """Set each value on the private copy. Each must already exist there, so a renamed one can't silently leave the
    earlier launch's own in force."""
    for key, val in values.items():
        if not hasattr(module, key):
            raise SystemExit("REFUSE: %s has no %s any more; bring %s up to date" % (what, key, FOLDER))
        setattr(module, key, val)


N = load_private(PHASEB + "/phaseb_needs.py", "_phaseb_needs_for_phasec")
_run_data_problems = N.run_data_problems            # the earlier launch's: run files git holds are HEAD's
_missing = N.missing

# ------------------------------------------------------------------------------------------ the lanes
C18 = "experiments/c18_sequential_baseline"
C19 = "experiments/c19_protocol_tests"
C20 = "experiments/c20_metric_panel"
C21 = "experiments/c21_onset_uncertainty"
C22 = "experiments/c22_usd0_fr4_fr6"
FIVE = (C18, C19, C20, C21, C22)
# Every .py each lane's PRESPEC.md hashes. The cache's and C13's to C17's are here too: the cache's own code reads the
# cache, and C19 scans the others' folders and lists each one it finds.
LANE_CODE = dict(N.LANE_CODE, **{
    C18: ("c18_common.py", "c18_design_check.py", "c18_run.py"),
    C19: ("c19_battery.py", "c19_faults.py", "c19_hooks.py", "c19_protocol.py", "c19_run.py"),
    C20: ("c20_common.py", "c20_hook.py", "c20_run.py"),
    C21: ("c21_calibrate.py", "c21_common.py", "c21_recheck.py", "c21_run.py"),
    C22: ("c22_common.py", "c22_methods.py", "c22_run.py")})
LANES = tuple(LANE_CODE)

# ------------------------------------------------------------------------------------------ the inputs
CACHE_OUT = N.CACHE + "/out"
INDEX = CACHE_OUT + "/index.json"
CACHE_NPZ = tuple("%s/%s.npz" % (CACHE_OUT, f) for f in (
    "e1", "e1b", "fr1", "june", "marl_tr1", "p2_family", "p2_gemma", "p2_grid", "p2_lowlr", "p2_partial",
    "p2_qwen3b", "p2_rloo_fmt"))
HARNESS = "experiments/usd0_1210/causal/fpi_harness.py"         # C19's future-prefix cuts; git doesn't hold it
# Launch phaseb's lists whole (a few of their files are only for its lanes), and what C18 to C22 read besides.
SHARED_CODE = N.SHARED_CODE + (HARNESS, "experiments/e1b_explore/xb11_abahana_model.py")
STORED = N.STORED + (INDEX, CACHE_OUT + "/MANIFEST.sha256", CACHE_OUT + "/gates.txt",
                     "experiments/e1b_explore/out/xb11.json", N.C14 + "/out/c14.json", N.C14 + "/out/gates_rerun.txt")
UNTRACKED = N.UNTRACKED + (HARNESS,) + CACHE_NPZ
RUN_FOLDERS = {"e1": "runs/e1/main", "e1b": "runs/e1b/main", "fr1": "runs/fr1/screen"}      # C20's run-file pass
TASK_IDS = ("c19", "c18", "c20", "c21", "c22")
PORT = (FOLDER + "/phasec_start.py", FOLDER + "/phasec_task.py", FOLDER + "/phasec_needs.py",
        FOLDER + "/phasec_trial.py", N.TASK, N.NEEDS_PY, N.GIT_PY, N.POWERSHELL_PY)


# ------------------------------------------------------------------------------------------ this launch's checks
def missing(root=None, tasks=TASK_IDS):
    """The earlier launch's, whose own default is its own task names."""
    return _missing(root, tasks)


def run_data_problems(root=None, git=N._git):
    """[] when the run files git holds are HEAD's, and all the files that index.json names for C20's three families
    are on disk with the hash the cache recorded when it read them. C20 checks each hash itself; this finds a
    difference before the launch is spent. Hashes only: no run file is parsed."""
    root = Path(root or ROOT)
    bad = _run_data_problems(root, git)
    try:
        fams = json.loads((root / INDEX).read_text(encoding="utf-8"))["families"]
        named = {f: [(r["source_path"], r["source_sha256_lf"]) for r in fams[f]["runs"]] for f in RUN_FOLDERS}
    except (OSError, ValueError, KeyError, TypeError) as e:
        return bad + ["%s is unreadable (%s)" % (INDEX, type(e).__name__)]
    for fam, files in named.items():
        if not files:
            bad.append("%s names no run file of %s" % (INDEX, fam))
        for p, sha in files:
            if p.rsplit("/", 1)[0] != RUN_FOLDERS[fam]:
                bad.append("%s is outside the run folders" % p)
            elif not (root / p).is_file() or N.sha256_lf((root / p).read_bytes()) != sha:
                bad.append("%s is not the file index.json names" % p)
    return bad


def task_list_problems(root=None):
    """[] when launch_tasks.json is what --tasks prints now. The launcher compares it only with its committed copy."""
    try:
        same = json.loads((Path(root or ROOT) / N.TASK_LIST).read_text(encoding="ascii")) == N.task_entries()
    except (OSError, ValueError):
        same = False
    return [] if same else ["%s is not the output of phasec_needs.py --tasks" % N.TASK_LIST]


set_all(N, dict(
    HERE=HERE, FOLDER=FOLDER, START=PORT[0], TASK=PORT[1], NEEDS_PY=PORT[2], PORT=PORT,
    NOTES=FOLDER + "/PORT_NOTES.md", RECORD=FOLDER + "/phasec_head_record.json",
    RECORD_FORMAT="phasec_head_record v1", TASK_LIST=FOLDER + "/launch_tasks.json", TASK_OUT=FOLDER + "/out",
    LANE_CODE=LANE_CODE, LANES=LANES, PRESPECS=tuple(d + "/" + n for d in LANES for n in ("PRESPEC.md",
                                                                                      "PRESPEC.sha256")),
    DEVIATIONS=tuple(d + "/DEVIATIONS.md" for d in FIVE),
    # the one lane whose text wants its DEVIATIONS.md hashed beside it: C17 in launch phaseb, C22 here
    C17=C22, C17_DEV_SHA=C22 + "/DEVIATIONS.sha256",
    SHARED_CODE=SHARED_CODE, STORED=STORED, UNTRACKED=UNTRACKED,
    RUN_DATA={t: tuple(RUN_FOLDERS.values()) if t == "c20" else () for t in TASK_IDS},
    RUN_TRACKED=(RUN_FOLDERS["e1"], RUN_FOLDERS["fr1"]),                # git doesn't hold runs/e1b/main
    TRACE_BLOBS=(), launch_commit_problems=lambda root=None: [],        # no lane here asks for an old job file
    # C20 imports scikit-learn. All five get the same packages, so the wrapper's one version check covers them.
    WITH=N.WITH_SKLEARN, TASK_IDS=TASK_IDS,
    TIMEOUT_MIN={"c19": 120, "c18": 20, "c20": 30, "c21": 60, "c22": 30},
    LANE_OUT={"c19": (C19 + "/out",), "c18": (C18 + "/out",), "c20": (C20 + "/out",),
              "c21": (C21 + "/out", C21 + "/verify"), "c22": (C22 + "/out", C22 + "/verify")},
    # C18 prints C19's verdicts beside its rows. Its text allows a run without them, but then the table would have to
    # be made again, so here it waits for C19.
    AFTER={"c19": (), "c18": ("c19",), "c20": (), "c21": (), "c22": ()},
    missing=missing, run_data_problems=run_data_problems, task_list_problems=task_list_problems), "phaseb_needs.py")


if __name__ == "__main__":
    raise SystemExit(N.main(sys.argv[1:]))
