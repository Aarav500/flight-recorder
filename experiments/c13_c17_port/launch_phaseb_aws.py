import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Launches phase B of C13 to C17 on one AWS CPU machine, once (PORT_NOTES.md). ASCII only.

    python -B experiments/c13_c17_port/launch_phaseb_aws.py --plan
    python -B experiments/c13_c17_port/launch_phaseb_aws.py --dry-run --allow-root
    python -B experiments/c13_c17_port/launch_phaseb_aws.py --submit  --allow-root      spends money
    python -B experiments/c13_c17_port/launch_phaseb_aws.py --status  --allow-root
    python -B experiments/c13_c17_port/launch_phaseb_aws.py --collect --allow-root

Everything else is the CPU runner's (experiments/cpu_runner/), unchanged: this sets the constants of a private copy
of its launcher and calls it, as experiments/c19_aws/launch_c19_aws.py does. That folder isn't edited.
"""
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phaseb_needs as N  # noqa: E402

LAUNCHER = N.FOLDER + "/launch_phaseb_aws.py"
TASKS = N.TASK_LIST                                 # the output of `phaseb_needs.py --tasks`
NAME, USD = "phaseb", 1.93                          # one launch, plus one try whose setup failed before any task
WORDS = '2026-12-21 "PLs do everything on aws"'     # the author's instruction; the yes must be a later quote


def load_runner():
    """A second copy of the runner's launcher with this launch's constants. Each must already exist there, so a
    renamed one can't silently leave the runner's own value in force."""
    spec = importlib.util.spec_from_file_location("_cpu_runner_for_phaseb",
                                                  ROOT / "experiments" / "cpu_runner" / "launch_cpu_aws.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    runs, scrub, run_spec = ROOT / "runs" / "cpu_phaseb", m.scrub, m.run_spec

    def tagged(*args):
        return json.loads(json.dumps(run_spec(*args)).replace("flight-recorder-cpu", "flight-recorder-cpu-phaseb"))

    for key, val in dict(
            LAUNCH_NAMES=(NAME,), LAUNCH_ID_RE=re.compile(NAME + r"_\d{8}T\d{4}Z"), S3_ROOT="e1/cpu_phaseb",
            RUNS_DIR=runs, LOCK=runs / "launch.lock", CONTRACT_ORDER={NAME: N.TASK_IDS}, BUDGET_USD={NAME: USD},
            TOTAL_USD=USD, PREREQUISITE={}, PINS_ADDED={NAME: N.NOTES},
            HEAD_CHECKS={NAME: ((N.NEEDS_PY, "--check-head"),)}, ALSO_AT_HEAD={NAME: (LAUNCHER, N.NOTES, N.RECORD)},
            TASKS_FILE={NAME: TASKS}, APPROVALS_PATH=N.FOLDER + "/approvals.json", LAUNCH_WORDS={NAME: WORDS},
            ROOT_KEY={NAME: "caller_root"}, YES_SINCE={NAME: "2026-12-23"}, run_spec=tagged,
            # some of its messages name its own folders
            scrub=lambda t: (scrub(t).replace("runs/cpu/", "runs/cpu_phaseb/")
                             .replace("e1/cpu/", "e1/cpu_phaseb/"))).items():
        if not hasattr(m, key):
            raise SystemExit("REFUSE: the CPU runner has no %s any more; bring load_runner up to date" % key)
        setattr(m, key, val)
    return m


M = load_runner()


if __name__ == "__main__":
    launching = {"--plan", "--dry-run", "--submit"} & set(sys.argv[1:])
    raise SystemExit(M.cli([NAME] + (["--tasks=" + str(ROOT / TASKS)] if launching else []) + sys.argv[1:]))
