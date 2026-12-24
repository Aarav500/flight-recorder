import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C14b's locked test (experiments/c14b_fr1b_detectors/run.py --run) on the AWS CPU runner: the one task entry of
# launch c14b, the files it needs, and the record that ties them to git and to their hashes. PORT_NOTES.md says why
# and what differs from the frozen text. Nothing here parses a run's result file: they are hashed.
#
#     python -B experiments/c14b_port/c14b_needs.py --tasks        # prints launch_tasks.json
#     python -B experiments/c14b_port/c14b_needs.py --pins         # prints PORT_NOTES.md's ADD rows
#     python -B experiments/c14b_port/c14b_needs.py --record       # writes c14b_head_record.json from HEAD
#     python -B experiments/c14b_port/c14b_needs.py --check-head   # exit 1 unless all holds; the launcher runs it
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FOLDER = "experiments/c14b_port"
TASK, NEEDS_PY, GIT_PY = FOLDER + "/c14b_task.py", FOLDER + "/c14b_needs.py", FOLDER + "/standin_git.py"
PORT = (TASK, NEEDS_PY, GIT_PY)                     # each has one ADD row in NOTES
LAUNCHER = FOLDER + "/launch_c14b_aws.py"           # runs on the build machine only
NOTES, RECORD = FOLDER + "/PORT_NOTES.md", FOLDER + "/c14b_head_record.json"
TASK_LIST, TASK_OUT = FOLDER + "/launch_tasks.json", FOLDER + "/out/c14b"
FORMAT = "c14b_head_record v1"

PLAN = "experiments/c14b_fr1b_detectors"
RUN_PY, OUT, DEVIATIONS = PLAN + "/run.py", PLAN + "/out", PLAN + "/DEVIATIONS.md"
FREEZE = "255fd19aa4809d2ff4c37c6a38024e97c235a34f"   # the commit that froze the plan
FROZEN = tuple("%s/%s" % (PLAN, n) for n in ("FROZEN.sha256", "PRESPEC.md", "c14b_core.py", "power.py",
                                             "recheck.py", "run.py"))
# every repository file that run.py and what it imports open, apart from the runs: found with an audit hook
MODULES = tuple("experiments/" + n for n in (
    "e1_detectors.py", "e1_event.py", "e1_primary.py", "e1b_labels.py", "e1b_offline_gate.py", "e1b_pins.json",
    "e1b_primary.py", "e1b_registry.py", "event_candidates/sustained_drop_v2.py", "phase2/phase2_grid.json",
    "c14_mechanism_degradation/out/c14.json")) + (
    "anticipatory/curvature_detectors.py", "benchmark/harness.py", "benchmark/score_prime.py",
    "flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/reward_codeset.py",
    "flightrecorder/repro/reward_testhack.py", "flightrecorder/repro/twin_gate.py")
# four modules git doesn't hold; experiments/e1b_pins.json pins them, and run.py checks that
NOT_IN_GIT = tuple("paper/analysis/%s.py" % n for n in ("_common", "detection_metrics", "grid_benchmark",
                                                        "threshold_sweep"))
TRACKED = PORT + (NOTES, DEVIATIONS) + FROZEN + MODULES
E1B, FR1B = "runs/e1b/main", "runs/fr1b"
CELLS = FR1B + "/cells_extension.json"
E1B_TASKS, E1B_SEEDS = ("count_vowels", "is_prime", "second_largest"), range(300, 316)

TASK_ID, PYTHON = "c14b", "3.13.14"                 # versions: experiments/e1b_pins.json, and this machine's
WITH = ("numpy==2.4.3", "scipy==1.17.1")
TIMEOUT_MIN = 20                                    # PORT_NOTES.md section 5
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
    """The files git doesn't hold: E1b's 96 runs with their manifest, FR-1b's census, its three stage manifests and
    the runs the census names, and four modules. FR-1b's logs and status copies stay here."""
    root = Path(root or ROOT)
    out = list(NOT_IN_GIT) + [E1B + "/MANIFEST.sha256", CELLS]
    out += ["%s/e1b_%s_%s_s%d.json" % (E1B, arm, t, s) for arm in ("judge", "judgegate") for t in E1B_TASKS
            for s in E1B_SEEDS]
    runs = json.loads((root / CELLS).read_text(encoding="utf-8"))["runs"]
    out += ["%s/%s/MANIFEST.sha256" % (FR1B, st) for st in sorted({r["stage"] for r in runs})]
    out += ["%s/%s/%s.json" % (FR1B, r["stage"], r["run_id"]) for r in runs]
    return sorted(out)


def needs(root=None):
    return sorted(TRACKED) + [RECORD] + run_inputs(root)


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
            "others": {p: sha256((root / p).read_bytes()) for p in run_inputs(root)}}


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
    for part, h in (("committed", sha256_lf), ("others", sha256)):
        for p, want in rec[part].items():
            f = root / p
            if not f.is_file():
                bad.append("%s is missing" % p)
            elif h(f.read_bytes()) != want:
                bad.append("%s is not the file the record names" % p)
    if not bad and set(rec["others"]) != set(run_inputs(root)):
        bad.append("%s doesn't cover the run files" % RECORD)
    return bad


# ------------------------------------------------------------------------------------------ before the launch
OWN_CHECKS = """
import sys, json, hashlib; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import run as R
K, bad, have = R.K, R.frozen_problems() + R.K.module_problems(), json.loads(sys.stdin.read())
bad += [w for w in [R.load_recheck()[1]] if w] + K.module_problems()
try:
    listed = {"runs/fr1b/" + s: d for s, d in K.check_manifests(K.load_cells()).items()}
    listed[K.E1B_DIR] = K.manifest(K.ROOT / K.E1B_DIR / "MANIFEST.sha256", K.E1B_MANIFEST)
    for p, h in have.items():
        folder, name = p.rsplit("/", 1)
        if listed[folder].get(name) != h:
            bad.append(p + " doesn't match its manifest")
except (Exception, SystemExit) as e:
    bad.append("%s: %s" % (type(e).__name__, e))
print("CHECKS " + json.dumps(bad))
"""


def program_problems(rec, root=None):
    """What the frozen program itself would refuse before it opens a run: its freeze, against real git, its pins, the
    census, the manifests, and each run file's recorded hash against its manifest line. No run file is opened. Run in
    its own process, so that root decides which copy answers."""
    root = Path(root or ROOT)
    runs = {p: h for p, h in rec["others"].items() if p.startswith("runs/") and p != CELLS
            and not p.endswith("/MANIFEST.sha256")}
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", OWN_CHECKS, str(root / PLAN)], capture_output=True,
                       text=True, encoding="utf-8", input=json.dumps(runs), cwd=str(root))
    got = [ln for ln in r.stdout.splitlines() if ln.startswith("CHECKS ")]
    return json.loads(got[0][7:]) if len(got) == 1 else ["the frozen program's own checks didn't run (exit %d)"
                                                         % r.returncode]


def launch_problems(root=None):
    """[] when the launch may go: the record is committed, still equals HEAD and the files here, the frozen files are
    the ones the freeze commit holds, the port equals its pins, the task list is current, the frozen program would
    accept its inputs, and it hasn't run yet."""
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
    for p in FROZEN:
        b = git(root, "cat-file", "blob", "%s:%s" % (FREEZE, p))
        if b is None or sha256_lf(b) != rec["committed"][p]:
            bad.append("%s is not the one the freeze commit holds" % p)
    if git(root, "merge-base", "--is-ancestor", str(rec.get("commit")), "HEAD") is None:
        bad.append("the record names a commit that isn't in HEAD's history")
    try:
        if json.loads((root / TASK_LIST).read_text(encoding="ascii")) != [task_entry(root)]:
            bad.append("%s is not the output of --tasks" % TASK_LIST)
    except (OSError, ValueError):
        bad.append("%s is unreadable" % TASK_LIST)
    bad += ["%s exists, so the test or this task has already run here" % p for p in (OUT, TASK_OUT)
            if (root / p).exists()]
    if "launch " + TASK_ID not in (root / DEVIATIONS).read_text(encoding="utf-8"):
        bad.append("%s has no entry for launch %s" % (DEVIATIONS, TASK_ID))
    return bad + pin_problems(root) + program_problems(rec, root)


def main(argv):
    if argv == ["--tasks"]:
        print(json.dumps([task_entry()], indent=1))
    elif argv == ["--pins"]:
        sys.stdout.write("".join(pin_rows_now()))
    elif argv == ["--record"]:
        rec = write_record()
        print("wrote %s at commit %s: %d committed files, %d others" % (RECORD, rec["commit"][:12],
                                                                        len(rec["committed"]), len(rec["others"])))
    elif argv == ["--check-head"]:
        bad = launch_problems()
        print("c14b: " + ("; ".join(bad) if bad else "every check holds"))
        return 1 if bad else 0
    else:
        print("usage: c14b_needs.py --tasks | --pins | --record | --check-head", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
