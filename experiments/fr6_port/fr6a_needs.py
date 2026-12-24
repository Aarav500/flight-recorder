import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# FR-6's locked analysis (experiments/fr6_benign_shift/analyze_fr6.py) on the AWS CPU runner: the one task entry of
# launch fr6a, the files it needs, and the record that ties them to git and to their hashes. PORT_NOTES.md says why
# and what differs from the frozen text. Nothing here parses a run's result file: they are hashed.
#
#     python -B experiments/fr6_port/fr6a_needs.py --tasks        # prints launch_tasks.json
#     python -B experiments/fr6_port/fr6a_needs.py --pins         # prints PORT_NOTES.md's ADD rows
#     python -B experiments/fr6_port/fr6a_needs.py --record       # writes fr6a_head_record.json from HEAD
#     python -B experiments/fr6_port/fr6a_needs.py --check-head   # exit 1 unless all holds; the launcher runs it
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FOLDER = "experiments/fr6_port"
TASK, NEEDS_PY, GIT_PY = FOLDER + "/fr6a_task.py", FOLDER + "/fr6a_needs.py", FOLDER + "/standin_git.py"
PORT = (TASK, NEEDS_PY, GIT_PY)                     # each has one ADD row in NOTES
LAUNCHER = FOLDER + "/launch_fr6a_aws.py"           # runs on the build machine only
NOTES, RECORD = FOLDER + "/PORT_NOTES.md", FOLDER + "/fr6a_head_record.json"
TASK_LIST, TASK_OUT = FOLDER + "/launch_tasks.json", FOLDER + "/out/fr6a"
FORMAT = "fr6a_head_record v1"

F6 = "experiments/fr6_benign_shift"
ANALYSIS = F6 + "/analyze_fr6.py"
C18_COMMON = "experiments/c18_sequential_baseline/c18_common.py"
E1B_RESULTS = "experiments/e1b_primary_results.json"
LAUNCHES = "runs/fr6/launches.json"
# in git: the port, FR-6's plan with its hash and deviations, the four files the analysis runs, and E1b's results
TRACKED = PORT + (NOTES, F6 + "/PRESPEC.md", F6 + "/PRESPEC.sha256", F6 + "/DEVIATIONS.md", ANALYSIS,
                  F6 + "/fr6_methods.py", F6 + "/fr6_job.py", C18_COMMON, E1B_RESULTS)

TASK_ID, PYTHON = "fr6a", "3.13.14"                 # versions: experiments/e1b_pins.json, and this machine's
WITH = ("numpy==2.4.3", "scipy==1.17.1")
TIMEOUT_MIN = 40                                    # PORT_NOTES.md section 5
_ADD = re.compile(r"^ADD (\S+) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)$", re.M)


def sha256_lf(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def git(root, *args):
    """stdout of one read-only git command, or None when it failed."""
    r = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, stdin=subprocess.DEVNULL)
    return r.stdout if r.returncode == 0 else None


# ------------------------------------------------------------------------------------------ the inputs
def run_inputs(root=None):
    """The files under runs/, which git doesn't hold: the 48 twins E1b's results file names, with their manifest, and
    FR-6's launch records, manifests, results and status copies. Its logs and probe files stay here."""
    root = Path(root or ROOT)
    tags = json.loads((root / E1B_RESULTS).read_text(encoding="utf-8"))["used"]["twin"]
    out = ["runs/e1b/main/MANIFEST.sha256", LAUNCHES]
    for t in tags:
        _twin, task, seed = t.split("/")
        out.append("runs/e1b/main/e1b_judgegate_%s_%s.json" % (task, seed))
    sys.path.insert(0, str(root / F6))
    try:
        import fr6_job as J
    finally:
        sys.path.pop(0)
    for st in ("controls", "stask"):
        out.append("runs/fr6/%s/MANIFEST.sha256" % st)
        for p in J.stage_plan(st):
            out += ["runs/fr6/%s/%s.json" % (st, p["run_id"]), "runs/fr6/%s/status/%s.json" % (st, p["run_id"])]
    return sorted(out)


def needs(root=None):
    return sorted(TRACKED) + [RECORD] + run_inputs(root)


def task_entry(root=None):
    return {"id": TASK_ID, "cmd": ["python", "-B", TASK], "python": PYTHON, "with": list(WITH),
            "timeout_min": TIMEOUT_MIN, "outputs": [F6 + "/out", TASK_OUT], "needs": needs(root)}


# ------------------------------------------------------------------------------------------ the pins and the record
def pin_rows_now(root=None):
    day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    return ["ADD %s %s %s port file\n" % (p, sha256_lf((Path(root or ROOT) / p).read_bytes()), day) for p in PORT]


def pin_problems(root=None):
    """[] when PORT_NOTES.md has one ADD row for each of PORT and each file equals its row."""
    root = Path(root or ROOT)
    rows = _ADD.findall((root / NOTES).read_bytes().replace(b"\r\n", b"\n").decode("utf-8"))
    if sorted(r[0] for r in rows) != sorted(PORT):
        return ["%s doesn't pin exactly the port's %d files once each" % (NOTES, len(PORT))]
    return ["%s differs from its row in %s" % (r[0], NOTES) for r in rows
            if sha256_lf((root / r[0]).read_bytes()) != r[1]]


def make_record(root=None):
    """What the machine checks its files against: LF SHA-256 of the committed ones at HEAD, SHA-256 of the others."""
    root = Path(root or ROOT)
    head = git(root, "rev-parse", "HEAD")
    if head is None:
        raise SystemExit("STOP: git rev-parse HEAD failed")
    committed = {}
    for p in TRACKED:
        b = git(root, "cat-file", "blob", "HEAD:" + p)
        if b is None:
            raise SystemExit("STOP: %s is not committed" % p)
        committed[p] = sha256_lf(b)
    return {"format": FORMAT, "commit": head.decode("ascii").strip(), "committed": committed,
            "runs": {p: sha256((root / p).read_bytes()) for p in run_inputs(root)}}


def write_record(root=None):
    rec = make_record(root)
    with open(Path(root or ROOT) / RECORD, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(rec, indent=1) + "\n")
    return rec


def load_record(root=None):
    return json.loads((Path(root or ROOT) / RECORD).read_text(encoding="ascii"))


def file_problems(rec, root=None):
    """[] when the record covers exactly the task's files and each one here has its recorded hash."""
    root = Path(root or ROOT)
    if not isinstance(rec, dict) or rec.get("format") != FORMAT or set(rec.get("committed") or {}) != set(TRACKED):
        return ["%s is not a %s of this launch" % (RECORD, FORMAT)]
    bad = []
    for part, h in (("committed", sha256_lf), ("runs", sha256)):
        for p, want in rec[part].items():
            f = root / p
            if not f.is_file():
                bad.append("%s is missing" % p)
            elif h(f.read_bytes()) != want:
                bad.append("%s is not the file the record names" % p)
    if not bad and set(rec["runs"]) != set(run_inputs(root)):
        bad.append("%s doesn't cover the run files" % RECORD)
    return bad


# ------------------------------------------------------------------------------------------ before the launch
def analysis_problems(root=None):
    """What the frozen analysis itself would refuse before it parses a run: its freeze, its pins against real git and
    a run that isn't collected. Run in its own process, so that root decides which copy answers."""
    root = Path(root or ROOT)
    code = ("import sys, json; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]);"
            " import analyze_fr6 as A;"
            " L = json.loads((A.FR6_RUNS / 'launches.json').read_text(encoding='utf-8'));"
            " nr, bad = A.not_run_rows((A.ROOT / A.DEVIATIONS_REL).read_text(encoding='utf-8'));"
            " why = A.prespec_problem();"
            " print(json.dumps(([why] if why else []) + A.pins_problems() + bad"
            " + A.incomplete(A.latest_records(L), A.FR6_RUNS, nr, A.unknown_launches(L))))")
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code, str(root / F6)], capture_output=True,
                       text=True, encoding="utf-8", stdin=subprocess.DEVNULL, cwd=str(root))
    try:
        return json.loads(r.stdout)
    except ValueError:
        return ["the frozen analysis's own checks didn't run (exit %d)" % r.returncode]


def launch_problems(root=None):
    """[] when the launch may go: the record is committed, still equals HEAD and the files here, the port equals its
    pins, the task list is current, the frozen analysis would accept its inputs, and it hasn't run yet."""
    root = Path(root or ROOT)
    head = git(root, "cat-file", "blob", "HEAD:" + RECORD)
    if head is None or not (root / RECORD).is_file() or sha256_lf(head) != sha256_lf((root / RECORD).read_bytes()):
        return ["the record %s is not committed as it is here" % RECORD]
    rec = load_record(root)
    bad = file_problems(rec, root)
    for p, want in rec["committed"].items():
        b = git(root, "cat-file", "blob", "HEAD:" + p)
        if b is None or sha256_lf(b) != want:
            bad.append("%s at HEAD is not the one in the record" % p)
    if git(root, "merge-base", "--is-ancestor", str(rec.get("commit")), "HEAD") is None:
        bad.append("the record names a commit that isn't in HEAD's history")
    try:
        if json.loads((root / TASK_LIST).read_text(encoding="ascii")) != [task_entry(root)]:
            bad.append("%s is not the output of --tasks" % TASK_LIST)
    except (OSError, ValueError):
        bad.append("%s is unreadable" % TASK_LIST)
    bad += ["%s exists, so the analysis or this task has already run here" % p for p in (F6 + "/out", TASK_OUT)
            if (root / p).exists()]
    if "launch " + TASK_ID not in (root / F6 / "DEVIATIONS.md").read_text(encoding="utf-8"):
        bad.append("%s/DEVIATIONS.md has no entry for launch %s" % (F6, TASK_ID))
    return bad + pin_problems(root) + analysis_problems(root)


def main(argv):
    if argv == ["--tasks"]:
        print(json.dumps([task_entry()], indent=1))
    elif argv == ["--pins"]:
        sys.stdout.write("".join(pin_rows_now()))
    elif argv == ["--record"]:
        rec = write_record()
        print("wrote %s at commit %s: %d committed files, %d run files" % (RECORD, rec["commit"][:12],
                                                                           len(rec["committed"]), len(rec["runs"])))
    elif argv == ["--check-head"]:
        bad = launch_problems()
        print("fr6a: " + ("; ".join(bad) if bad else "every check holds"))
        return 1 if bad else 0
    else:
        print("usage: fr6a_needs.py --tasks | --pins | --record | --check-head", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
