import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Launches phase B of C18 to C22 on one AWS CPU machine, once (PORT_NOTES.md). ASCII only.

    python -B experiments/cpu_port_c18_c22/launch_phasec_aws.py --plan
    python -B experiments/cpu_port_c18_c22/launch_phasec_aws.py --dry-run --allow-root
    python -B experiments/cpu_port_c18_c22/launch_phasec_aws.py --submit  --allow-root      spends money
    python -B experiments/cpu_port_c18_c22/launch_phasec_aws.py --status  --allow-root
    python -B experiments/cpu_port_c18_c22/launch_phasec_aws.py --collect --allow-root

Everything else is the CPU runner's (experiments/cpu_runner/), unchanged: this sets the constants of a private copy
of its launcher and calls it, as launch phaseb did (experiments/c13_c17_port/). That folder isn't edited.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phasec_needs as PN  # noqa: E402

N = PN.N
LAUNCHER = N.FOLDER + "/launch_phasec_aws.py"
TASKS = N.TASK_LIST                                 # the output of `phasec_needs.py --tasks`
NAME, USD = "phasec", 1.93                          # one launch, plus one try whose setup failed before any task
WORDS = '2026-12-21 "PLs do everything on aws"'     # the author's instruction; the yes must be a later quote
NAMED = ("C18 to C22", "USD %.2f" % USD)            # what the question behind the yes has to name
NOT_A_YES = '"Yes, build it"'                       # 2026-12-23: to building and testing this, not to launching it


def load_runner():
    """A second copy of the runner's launcher with this launch's constants."""
    m = PN.load_private("experiments/cpu_runner/launch_cpu_aws.py", "_cpu_runner_for_phasec")
    runs, scrub, run_spec, words_problem = ROOT / "runs" / "cpu_phasec", m.scrub, m.run_spec, m.words_problem

    def named(cell, name=NAME):
        """The runner's own check, which takes any later quote for a yes, and then these."""
        why = words_problem(cell, name)
        if why is None and (NOT_A_YES in cell or not all(w in cell for w in NAMED)):
            why = "is not a yes to a question that names %s and %s" % NAMED
        return why

    def tagged(*args):
        return json.loads(json.dumps(run_spec(*args)).replace("flight-recorder-cpu", "flight-recorder-cpu-phasec"))

    PN.set_all(m, dict(
        LAUNCH_NAMES=(NAME,), LAUNCH_ID_RE=re.compile(NAME + r"_\d{8}T\d{4}Z"), S3_ROOT="e1/cpu_phasec",
        RUNS_DIR=runs, LOCK=runs / "launch.lock", CONTRACT_ORDER={NAME: N.TASK_IDS}, BUDGET_USD={NAME: USD},
        TOTAL_USD=USD, PREREQUISITE={}, PINS_ADDED={NAME: N.NOTES},
        HEAD_CHECKS={NAME: ((N.NEEDS_PY, "--check-head"),)}, ALSO_AT_HEAD={NAME: (LAUNCHER, N.NOTES, N.RECORD)},
        TASKS_FILE={NAME: TASKS}, APPROVALS_PATH=N.FOLDER + "/approvals.json", LAUNCH_WORDS={NAME: WORDS},
        ROOT_KEY={NAME: "caller_root"}, YES_SINCE={NAME: "2026-12-23"}, run_spec=tagged,
        words_problem=named,
        # some of its messages name its own folders
        scrub=lambda t: (scrub(t).replace("runs/cpu/", "runs/cpu_phasec/")
                         .replace("e1/cpu/", "e1/cpu_phasec/"))), "the CPU runner")
    return m


M = load_runner()


if __name__ == "__main__":
    launching = {"--plan", "--dry-run", "--submit"} & set(sys.argv[1:])
    raise SystemExit(M.cli([NAME] + (["--tasks=" + str(ROOT / TASKS)] if launching else []) + sys.argv[1:]))
