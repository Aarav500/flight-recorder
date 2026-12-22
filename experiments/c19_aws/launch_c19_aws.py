import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Launches C19's third blinded run on one AWS CPU machine, once (README.md). ASCII only.

    python -B experiments/c19_aws/launch_c19_aws.py --plan
    python -B experiments/c19_aws/launch_c19_aws.py --dry-run --allow-root
    python -B experiments/c19_aws/launch_c19_aws.py --submit  --allow-root      spends money
    python -B experiments/c19_aws/launch_c19_aws.py --status  --allow-root
    python -B experiments/c19_aws/launch_c19_aws.py --collect --allow-root

Everything else is the CPU runner's (experiments/cpu_runner/), unchanged: this sets the constants of a private copy
of its launcher and calls it. That folder isn't edited.
"""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWN = "experiments/c19_aws/"
TASKS = OWN + "launch_tasks.json"
NAME, USD = "c19b3", 1.62           # one launch, worst case
WORDS = '2026-12-22 "Start it on aws"'
LANE = "experiments/c19_protocol_tests/"
COMMITTED = tuple(OWN + f for f in ("launch_c19_aws.py", "c19_blinded3_task.py")) + tuple(LANE + f for f in (
    "PRESPEC.md", "PRESPEC.sha256", "DEVIATIONS.md", "c19_battery.py", "c19_faults.py", "c19_hooks.py",
    "c19_protocol.py", "c19_run.py")) + (
    "experiments/c13_cache/load.py", "experiments/c13_cache/fixture.py", "experiments/e1b_primary.py")


def load_runner():
    """A second copy of the runner's launcher with this launch's constants. Each must already exist there, so a
    renamed one can't silently leave the runner's own value in force."""
    spec = importlib.util.spec_from_file_location("_cpu_runner_for_c19",
                                                  ROOT / "experiments" / "cpu_runner" / "launch_cpu_aws.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    runs, scrub, run_spec = ROOT / "runs" / "cpu_c19", m.scrub, m.run_spec

    def tagged(*args):
        return json.loads(json.dumps(run_spec(*args)).replace("fr-cpu-", "fr-cpu-c19-")
                          .replace("flight-recorder-cpu", "flight-recorder-cpu-c19"))

    for key, val in dict(
            LAUNCH_NAMES=(NAME,), LAUNCH_ID_RE=re.compile(NAME + r"_\d{8}T\d{4}Z"), S3_ROOT="e1/cpu_c19",
            RUNS_DIR=runs, LOCK=runs / "launch.lock", CONTRACT_ORDER={NAME: ("c19_blinded3",)},
            BUDGET_USD={NAME: USD}, TOTAL_USD=USD, PREREQUISITE={}, PINS_ADDED={},
            HEAD_CHECKS={NAME: ((OWN + "c19_blinded3_task.py", "--check"),)}, ALSO_AT_HEAD={NAME: COMMITTED},
            TASKS_FILE={NAME: TASKS}, APPROVALS_PATH=OWN + "approvals.json", LAUNCH_WORDS={NAME: WORDS},
            ROOT_KEY={NAME: "caller_root"}, YES_SINCE={NAME: "2026-12-22"}, run_spec=tagged,
            # some of its messages name its own folders
            scrub=lambda t: scrub(t).replace("runs/cpu/", "runs/cpu_c19/").replace("e1/cpu/", "e1/cpu_c19/")).items():
        if not hasattr(m, key):
            raise SystemExit("REFUSE: the CPU runner has no %s any more; bring load_runner up to date" % key)
        setattr(m, key, val)
    return m


M = load_runner()


if __name__ == "__main__":
    launching = {"--plan", "--dry-run", "--submit"} & set(sys.argv[1:])
    raise SystemExit(M.cli([NAME] + (["--tasks=" + str(ROOT / TASKS)] if launching else []) + sys.argv[1:]))
