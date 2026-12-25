import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# The replication's registered analysis (experiments/e1b_replication/analyze_repl.py) on the AWS CPU runner: the one
# task entry of launch repla, the files it needs, and the record that ties them to git and to their hashes.
# PORT_NOTES.md says why and what differs from the frozen text. Nothing here parses a run's result file: they are
# hashed.
#
#     python -B experiments/repl_port/repla_needs.py --tasks        # prints launch_tasks.json
#     python -B experiments/repl_port/repla_needs.py --pins         # prints PORT_NOTES.md's ADD rows
#     python -B experiments/repl_port/repla_needs.py --record       # writes repla_head_record.json from HEAD
#     python -B experiments/repl_port/repla_needs.py --check-head   # exit 1 unless all holds; the launcher runs it
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FOLDER = "experiments/repl_port"
TASK, NEEDS_PY, GIT_PY = FOLDER + "/repla_task.py", FOLDER + "/repla_needs.py", FOLDER + "/standin_git.py"
PORT = (TASK, NEEDS_PY, GIT_PY)                     # each has one ADD row in NOTES
LAUNCHER = FOLDER + "/launch_repla_aws.py"          # runs on the build machine only
NOTES, RECORD = FOLDER + "/PORT_NOTES.md", FOLDER + "/repla_head_record.json"
TASK_LIST, TASK_OUT = FOLDER + "/launch_tasks.json", FOLDER + "/out/repla"
FORMAT = "repla_head_record v1"

LANE = "experiments/e1b_replication"
ANALYSIS, OUT = LANE + "/analyze_repl.py", LANE + "/out"
PRESPEC, REGISTERED, DEVIATIONS = (LANE + "/" + n for n in ("PRESPEC.md", "REGISTERED.json", "DEVIATIONS.md"))
JOB, LOCK, E1B_RESULTS = LANE + "/e1b_repl_job.py", "experiments/e1b_uv.lock", "experiments/e1b_primary_results.json"
POWERSHELL_PY = LANE + "/tests/linux_powershell.py"   # the replication's own answer to the free-memory question
RUNS = "runs/e1b_repl"
LAUNCHES, HOURS, MAIN = RUNS + "/launches.json", RUNS + "/instance_hours.json", RUNS + "/main"

TASK_ID, PYTHON = "repla", "3.13.14"                # versions: experiments/e1b_pins.json, and this machine's
WITH = ("numpy==2.4.3", "scipy==1.17.1")
GATE_PYTHON = "3.12.15"                             # the runs' own Python, under which g is computed again
TIMEOUT_MIN = 60                                    # PORT_NOTES.md section 5
_ADD = re.compile(r"^ADD (\S+) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)$", re.M)
_PIN = re.compile(r"^[0-9a-f]{64}  (\S+)$", re.M)


def sha256_lf(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def git(root, *args):
    """stdout of one read-only git command, or None when it failed."""
    r = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, stdin=subprocess.DEVNULL)
    return r.stdout if r.returncode == 0 else None


# ------------------------------------------------------------------------------------------ the inputs
def pinned(root, info):
    """The paths of PRESPEC.md's one block with this info string: "pins" (committed files) or "pins-untracked"."""
    text = (root / PRESPEC).read_bytes().replace(b"\r\n", b"\n").decode("ascii")
    blocks = re.findall(r"^```%s\n(.*?)^```$" % info, text, re.M | re.S)
    if len(blocks) != 1:
        raise SystemExit("STOP: PRESPEC.md holds %d ```%s blocks, not one" % (len(blocks), info))
    return tuple(_PIN.findall(blocks[0]))


def tracked(root):
    """The committed files the task needs. The analysis checks every pinned one."""
    return tuple(sorted(set(PORT + (NOTES, PRESPEC, REGISTERED, DEVIATIONS, POWERSHELL_PY) + pinned(root, "pins"))))


def main_runs(root):
    """The launch records of the main stage."""
    recs = json.loads((root / LAUNCHES).read_text(encoding="utf-8"))
    return [r for r in recs if r.get("stage") == "main"]


def run_inputs(root=None):
    """The files git doesn't hold: the four modules of the pins-untracked block, the launch records, the measured
    hours, and the main stage's result files with their manifest. Its logs, riders and status copies stay here."""
    root = Path(root or ROOT)
    return sorted(pinned(root, "pins-untracked") + (LAUNCHES, HOURS, MAIN + "/MANIFEST.sha256")
                  + tuple("%s/%s.json" % (MAIN, r["run_id"]) for r in main_runs(root)))


def needs(root=None):
    root = Path(root or ROOT)
    return list(tracked(root)) + [RECORD] + run_inputs(root)


def task_entry(root=None):
    return {"id": TASK_ID, "cmd": ["python", "-B", TASK], "python": PYTHON, "with": list(WITH),
            "timeout_min": TIMEOUT_MIN, "outputs": [OUT, TASK_OUT], "needs": needs(root)}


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


def git_requests(root):
    """What the analysis asks git, as (answered, refused as absent). The commits: the freeze commit, and every commit
    that a main run was launched from."""
    freeze = json.loads((root / REGISTERED).read_text(encoding="ascii"))["commit"]
    commits = sorted({r["git_commit"] for r in main_runs(root)})
    if not all(re.fullmatch(r"[0-9a-f]{40}", str(c)) for c in [freeze] + commits):
        raise SystemExit("STOP: a commit in REGISTERED.json or launches.json isn't a full id")
    return (["show HEAD:" + p for p in (PRESPEC, REGISTERED, DEVIATIONS, E1B_RESULTS)]
            + ["cat-file blob %s:%s" % (freeze, PRESPEC)]
            + ["cat-file blob %s:%s" % (c, p) for c in commits for p in (JOB, LOCK)],
            ["show HEAD:" + p for p in pinned(root, "pins-untracked")])


def make_answers(root):
    """Real git's answers, as {request: SHA-256}, and the requests it fails because the commit has no such file. The
    machine answers from the bundled files, so each one has to be the blob git holds, byte for byte in LF form."""
    answered, absent = git_requests(root)
    out = {}
    for ask in answered:
        b = git(root, *ask.split(" "))
        if b is None or sha256(b) != sha256_lf((root / ask.partition(":")[2]).read_bytes()):
            raise SystemExit("STOP: the file here isn't what `git %s` gives" % ask)
        out[ask] = sha256(b)
    for ask in absent:
        if git(root, *ask.split(" ")) is not None:
            raise SystemExit("STOP: `git %s` should find nothing, and it does" % ask)
    return out, absent


def make_record(root=None):
    """What the machine checks its files against: LF SHA-256 of the committed ones at HEAD, SHA-256 of the others, and
    what git answers to the analysis."""
    root = Path(root or ROOT)
    head = git(root, "rev-parse", "HEAD")
    if head is None:
        raise SystemExit("STOP: git rev-parse HEAD failed")
    committed = {}
    for p in tracked(root):
        b = git(root, "cat-file", "blob", "HEAD:" + p)
        if b is None:
            raise SystemExit("STOP: %s is not committed" % p)
        committed[p] = sha256_lf(b)
    answers, absent = make_answers(root)
    return {"format": FORMAT, "commit": head.decode("ascii").strip(), "committed": committed, "answers": answers,
            "absent": absent, "others": {p: sha256((root / p).read_bytes()) for p in run_inputs(root)}}


def write_record(root=None):
    rec = make_record(root)
    with open(Path(root or ROOT) / RECORD, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(rec, indent=1) + "\n")
    return rec


def load_record(root=None):
    return json.loads((Path(root or ROOT) / RECORD).read_text(encoding="ascii"))


def file_problems(rec, root=None):
    """[] when each file the record names is here with its recorded hash, and the record covers exactly the task's
    files and git requests."""
    root = Path(root or ROOT)
    parts = ("committed", "others", "answers", "absent")
    if not isinstance(rec, dict) or rec.get("format") != FORMAT or not all(rec.get(p) for p in parts):
        return ["%s is not a %s" % (RECORD, FORMAT)]
    bad = []
    for part, h in (("committed", sha256_lf), ("others", sha256)):
        for p, want in rec[part].items():
            f = root / p
            if not f.is_file():
                bad.append("%s is missing" % p)
            elif h(f.read_bytes()) != want:
                bad.append("%s is not the file the record names" % p)
    if not bad:
        answered, absent = git_requests(root)
        if set(rec["committed"]) != set(tracked(root)) or set(rec["others"]) != set(run_inputs(root)):
            bad.append("%s doesn't cover exactly the task's files" % RECORD)
        if set(rec["answers"]) != set(answered) or set(rec["absent"]) != set(absent):
            bad.append("%s doesn't cover exactly the analysis's git requests" % RECORD)
    return bad


# ------------------------------------------------------------------------------------------ before the launch
def data_problems(rec, root):
    """[] when the main folder holds exactly the launched runs, its manifest lists each with the recorded hash, and
    no replacement was launched."""
    have = {p.relative_to(root).as_posix() for p in (root / MAIN).glob("*.json")}
    want = {p for p in rec["others"] if p.startswith(MAIN + "/") and p.endswith(".json")}
    bad = ["%s is here, and the launch records have no such main run" % p for p in sorted(have - want)]
    listed = dict(ln.split("  ")[::-1] for ln in (root / MAIN / "MANIFEST.sha256").read_text(
        encoding="ascii").splitlines() if ln.strip())
    bad += ["%s doesn't match its line in the manifest" % p for p in sorted(want)
            if listed.get(p.rsplit("/", 1)[1]) != rec["others"][p]]
    if (root / RUNS / "main_replace").exists():
        bad.append("there's a main_replace folder, and this job was built for the main stage alone")
    return bad


OWN_CHECKS = """
import sys, json; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import analyze_repl as A
bad = []
try:
    A.verify_pins()
    tokens = A.Inputs().registered_commits()
    commits = {r["git_commit"] for r in json.loads((A.RUNS / "launches.json").read_text()) if r["stage"] == "main"}
    bad += ["a main run was launched from %s, which isn't a registered commit" % c for c in sorted(commits)
            if not A.RR.commit_registered(c, tokens)]
except (Exception, SystemExit) as e:
    bad.append("%s: %s" % (type(e).__name__, e))
print("CHECKS " + json.dumps(bad))
"""


def program_problems(root=None):
    """What the frozen program's own check of its freeze says, against real git. No run file is opened. Run in its own
    process, so that root decides which copy answers."""
    root = Path(root or ROOT)
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", OWN_CHECKS, str(root / LANE)], capture_output=True,
                       text=True, encoding="utf-8", stdin=subprocess.DEVNULL, cwd=str(root))
    got = [ln for ln in r.stdout.splitlines() if ln.startswith("CHECKS ")]
    return json.loads(got[0][7:]) if len(got) == 1 else ["the frozen program's own checks didn't run (exit %d)"
                                                         % r.returncode]


def launch_problems(root=None):
    """[] when the launch may go: the record is committed, still equals HEAD, real git and the files here, the port
    equals its pins, the task list is current, the runs are complete, the frozen program accepts its freeze, and it
    hasn't run yet."""
    root = Path(root or ROOT)
    head = git(root, "cat-file", "blob", "HEAD:" + RECORD)
    if head is None or not (root / RECORD).is_file() or sha256_lf(head) != sha256_lf((root / RECORD).read_bytes()):
        return ["the record %s is not committed as it is here" % RECORD]
    rec = load_record(root)
    bad = file_problems(rec, root)
    if bad:
        return bad
    for p, want in rec["committed"].items():
        b = git(root, "cat-file", "blob", "HEAD:" + p)
        if b is None or sha256_lf(b) != want:
            bad.append("%s at HEAD is not the one in the record" % p)
    try:
        if make_answers(root) != (rec["answers"], rec["absent"]):
            bad.append("git's answers aren't the ones in the record")
    except SystemExit as e:
        bad.append(str(e))
    if git(root, "merge-base", "--is-ancestor", str(rec.get("commit")), "HEAD") is None:
        bad.append("the record names a commit that isn't in HEAD's history")
    try:
        if json.loads((root / TASK_LIST).read_text(encoding="ascii")) != [task_entry(root)]:
            bad.append("%s is not the output of --tasks" % TASK_LIST)
    except (OSError, ValueError):
        bad.append("%s is unreadable" % TASK_LIST)
    bad += ["%s exists, so the analysis or this task has already run here" % p for p in (OUT, TASK_OUT)
            if (root / p).exists()]
    if "launch " + TASK_ID not in (root / DEVIATIONS).read_text(encoding="utf-8"):
        bad.append("%s has no entry for launch %s" % (DEVIATIONS, TASK_ID))
    return bad + pin_problems(root) + data_problems(rec, root) + program_problems(root)


def main(argv):
    if argv == ["--tasks"]:
        print(json.dumps([task_entry()], indent=1))
    elif argv == ["--pins"]:
        sys.stdout.write("".join(pin_rows_now()))
    elif argv == ["--record"]:
        rec = write_record()
        print("wrote %s at commit %s: %d committed files, %d others, %d main runs" % (
            RECORD, rec["commit"][:12], len(rec["committed"]), len(rec["others"]), len(main_runs(ROOT))))
    elif argv == ["--check-head"]:
        bad = launch_problems()
        print("repla: " + ("; ".join(bad) if bad else "every check holds"))
        return 1 if bad else 0
    else:
        print("usage: repla_needs.py --tasks | --pins | --record | --check-head", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
