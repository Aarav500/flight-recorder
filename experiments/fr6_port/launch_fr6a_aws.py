import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Launches FR-6's locked analysis on one AWS CPU machine, once (PORT_NOTES.md). ASCII only.

    python -B experiments/fr6_port/launch_fr6a_aws.py --plan
    python -B experiments/fr6_port/launch_fr6a_aws.py --dry-run --allow-root
    python -B experiments/fr6_port/launch_fr6a_aws.py --submit  --allow-root      spends money
    python -B experiments/fr6_port/launch_fr6a_aws.py --status  --allow-root
    python -B experiments/fr6_port/launch_fr6a_aws.py --collect --allow-root

Everything else is the CPU runner's (experiments/cpu_runner/), unchanged: this sets the constants of a private copy of
its launcher and calls it, as launch phasec did (experiments/cpu_port_c18_c22/). That folder isn't edited.
"""
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fr6a_needs as N  # noqa: E402

NAME, USD = "fr6a", 0.50                            # one launch, plus one try whose setup failed before the task
WORDS = '2026-12-21 "PLs do everything on aws"'     # the author's instruction; the yes must be a later quote
NAMED = ("FR-6", "USD %.2f" % USD)                  # what the question behind the yes has to name
NOT_A_YES = "build it for aws"                      # 2026-12-24: to building and testing this, not to launching it


def load_runner():
    """A second copy of the runner's launcher with this launch's constants."""
    spec = importlib.util.spec_from_file_location("_cpu_runner_for_fr6a",
                                                  N.ROOT / "experiments/cpu_runner/launch_cpu_aws.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    runs, scrub, run_spec, words_problem = N.ROOT / "runs" / "cpu_fr6a", m.scrub, m.run_spec, m.words_problem

    def named(cell, name=NAME):
        """The runner's own check, which takes any later quote for a yes, and then these. Neither can tell whether the
        quote is one: PORT_NOTES.md section 5, step 4."""
        why = words_problem(cell, name)
        if why is None and (NOT_A_YES in cell.lower() or not all(w in cell for w in NAMED)):
            why = "is not a yes to a question that names %s and %s" % NAMED
        return why

    def tagged(*args):
        return json.loads(json.dumps(run_spec(*args)).replace("flight-recorder-cpu", "flight-recorder-cpu-fr6a"))

    for key, val in dict(
            LAUNCH_NAMES=(NAME,), LAUNCH_ID_RE=re.compile(NAME + r"_\d{8}T\d{4}Z"), S3_ROOT="e1/cpu_fr6a",
            RUNS_DIR=runs, LOCK=runs / "launch.lock", CONTRACT_ORDER={NAME: (N.TASK_ID,)}, BUDGET_USD={NAME: USD},
            TOTAL_USD=USD, PREREQUISITE={}, PINS_ADDED={NAME: N.NOTES},
            HEAD_CHECKS={NAME: ((N.NEEDS_PY, "--check-head"),)},
            ALSO_AT_HEAD={NAME: (N.LAUNCHER, N.NOTES, N.RECORD)}, TASKS_FILE={NAME: N.TASK_LIST},
            APPROVALS_PATH=N.FOLDER + "/approvals.json", LAUNCH_WORDS={NAME: WORDS}, ROOT_KEY={NAME: "caller_root"},
            YES_SINCE={NAME: "2026-12-24"}, run_spec=tagged, words_problem=named,
            # some of its messages name its own folders
            scrub=lambda t: (scrub(t).replace("runs/cpu/", "runs/cpu_fr6a/")
                             .replace("e1/cpu/", "e1/cpu_fr6a/"))).items():
        if not hasattr(m, key):
            raise SystemExit("REFUSE: the CPU runner has no %s any more; bring this file up to date" % key)
        setattr(m, key, val)
    return m


M = load_runner()


if __name__ == "__main__":
    launching = {"--plan", "--dry-run", "--submit"} & set(sys.argv[1:])
    raise SystemExit(M.cli([NAME] + (["--tasks=" + str(N.ROOT / N.TASK_LIST)] if launching else []) + sys.argv[1:]))
