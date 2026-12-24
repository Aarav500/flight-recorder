import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Launches the alarm replay on one AWS CPU machine: the replication's runs, or J5's. Each is its own launch, once. ASCII only.

    python -B experiments/alarm_replay_launch/launch_alarm_aws.py replication|j5 --plan | --dry-run | --submit | --status | --collect
        (all but --plan with --allow-root; --submit spends money)

A private copy of the CPU runner's launcher (experiments/cpu_runner/) with this launch's constants, as launches phasec and
rel1 did. That folder isn't edited. README.md says what has to happen first; alarm_needs.py --check looks at it on every submit.
"""
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import alarm_needs as N  # noqa: E402

NAME = {"replication": "alarmrep", "j5": "alarmj5"}
USD = 0.38                                          # one launch, plus one try whose setup failed before the task started
WORDS = '2026-12-21 "PLs do everything on aws"'     # the author's instruction; the yes must be a later quote
NAMED = {"replication": ("alarm test", "replication", "USD %.2f" % USD), "j5": ("alarm test", "J5", "USD %.2f" % USD)}
NOT_A_YES = '"Yes, build it"'                       # 2026-12-24: to building this, not to launching it
CODE = ("alarm_task.py", "alarm_needs.py", "launch_alarm_aws.py", "README.md")


def load_runner(dataset):
    spec = importlib.util.spec_from_file_location("_cpu_runner_for_" + NAME[dataset], ROOT / "experiments/cpu_runner/launch_cpu_aws.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    name, place = NAME[dataset], "cpu_alarm/" + dataset
    runs, scrub, run_spec, words_problem = ROOT / "runs" / place, m.scrub, m.run_spec, m.words_problem

    def named(cell, name=name):
        """The runner's own check, which takes any later quote for a yes, and then this launch's."""
        why = words_problem(cell, name)
        if why is None and (NOT_A_YES in cell or not all(w in cell for w in NAMED[dataset])):
            why = "is not a yes to a question that names the %s, the %s and %s" % NAMED[dataset]
        return why

    def tagged(*args):
        return json.loads(json.dumps(run_spec(*args)).replace("flight-recorder-cpu", "flight-recorder-cpu-alarm"))

    locked = tuple(sorted(N.T.locked_files(ROOT))) + (N.T.REPLAY + "/FILES.sha256", N.T.EVENT)
    values = dict(
        LAUNCH_NAMES=(name,), LAUNCH_ID_RE=re.compile(name + r"_\d{8}T\d{4}Z"), S3_ROOT="e1/" + place, RUNS_DIR=runs,
        LOCK=runs / "launch.lock", CONTRACT_ORDER={name: ("alarm",)}, BUDGET_USD={name: USD}, TOTAL_USD=USD, PREREQUISITE={},
        PINS_ADDED={}, HEAD_CHECKS={name: ((N.FOLDER + "/alarm_needs.py", "--check", dataset),)},
        ALSO_AT_HEAD={name: tuple(N.FOLDER + "/" + c for c in CODE) + locked}, TASKS_FILE={name: N.list_file(dataset)},
        APPROVALS_PATH=N.FOLDER + "/approvals.json", LAUNCH_WORDS={name: WORDS}, ROOT_KEY={name: "caller_root_" + dataset},
        YES_SINCE={name: "2026-12-24"}, run_spec=tagged, words_problem=named,
        scrub=lambda t: scrub(t).replace("runs/cpu/", "runs/%s/" % place).replace("e1/cpu/", "e1/%s/" % place))
    for key, val in values.items():
        if not hasattr(m, key):
            raise SystemExit("REFUSE: the CPU runner has no %s any more; bring %s up to date" % (key, N.FOLDER))
        setattr(m, key, val)
    return m


def main(argv):
    if not argv or argv[0] not in NAME:
        raise SystemExit("usage: launch_alarm_aws.py replication|j5 --plan|--dry-run|--submit|--status|--collect [--allow-root]")
    launching = {"--plan", "--dry-run", "--submit"} & set(argv[1:])
    why = N.j5_entry_problem() if launching and argv[0] == "j5" else None
    if why:                                         # before the bundle, which opens its files
        raise SystemExit("REFUSED: " + why)
    listed = ["--tasks=" + str(ROOT / N.list_file(argv[0]))] if launching else []
    return load_runner(argv[0]).cli([NAME[argv[0]]] + listed + argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
