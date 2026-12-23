import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Launches the data build (launch rel1, one task) on one AWS CPU machine, once. ASCII only.

    python -B experiments/data_release_144/launch_release_aws.py --plan | --dry-run | --submit | --status | --collect
        (all but --plan with --allow-root; --submit spends money)

A private copy of the CPU runner's launcher (experiments/cpu_runner/) with this launch's constants, as launches phaseb and
phasec did. That folder isn't edited. The run files go to the author's private storage, as in the earlier launches.
"""
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLDER = "experiments/data_release_144"
NAME, USD = "rel1", 0.19
WORDS = '2026-12-21 "PLs do everything on aws"'     # the author's instruction; the yes must be a later quote
CODE = ("build_release.py", "check_release.py", "release_task.py", "launch_release_aws.py", "README.md")


def load_runner():
    spec = importlib.util.spec_from_file_location("_cpu_runner_for_rel1", ROOT / "experiments/cpu_runner/launch_cpu_aws.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    runs, scrub, run_spec = ROOT / "runs" / "cpu_release", m.scrub, m.run_spec

    def tagged(*args):
        return json.loads(json.dumps(run_spec(*args)).replace("flight-recorder-cpu", "flight-recorder-cpu-release"))

    values = dict(
        LAUNCH_NAMES=(NAME,), LAUNCH_ID_RE=re.compile(NAME + r"_\d{8}T\d{4}Z"), S3_ROOT="e1/cpu_release",
        RUNS_DIR=runs, LOCK=runs / "launch.lock", CONTRACT_ORDER={NAME: ("rel",)}, BUDGET_USD={NAME: USD},
        TOTAL_USD=USD, PREREQUISITE={}, PINS_ADDED={}, HEAD_CHECKS={},
        ALSO_AT_HEAD={NAME: tuple(FOLDER + "/" + c for c in CODE)}, TASKS_FILE={NAME: FOLDER + "/launch_tasks.json"},
        APPROVALS_PATH=FOLDER + "/approvals.json", LAUNCH_WORDS={NAME: WORDS}, ROOT_KEY={NAME: "caller_root"},
        YES_SINCE={NAME: "2026-12-23"}, run_spec=tagged,
        scrub=lambda t: scrub(t).replace("runs/cpu/", "runs/cpu_release/").replace("e1/cpu/", "e1/cpu_release/"))
    for key, val in values.items():
        if not hasattr(m, key):
            raise SystemExit("REFUSE: the CPU runner has no %s any more; bring %s up to date" % (key, FOLDER))
        setattr(m, key, val)
    return m


M = load_runner()

if __name__ == "__main__":
    launching = {"--plan", "--dry-run", "--submit"} & set(sys.argv[1:])
    raise SystemExit(M.cli([NAME] + (["--tasks=" + str(ROOT / FOLDER / "launch_tasks.json")] if launching else []) + sys.argv[1:]))
