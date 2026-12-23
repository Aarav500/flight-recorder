import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Phase B of the C13 to C17 lanes on the AWS CPU runner (experiments/cpu_runner/README.md): the six task entries of
# launch phaseb, the inputs each needs, the pins of the port's own files, and the HEAD record that stands in for git
# on the instance. PORT_NOTES.md says what differs from the frozen texts and why.
#
#   cache  extract.py, then gates.py              c15  c15_run.py
#   c13    run_c13rd.py, then d3_trace.py --runs  c16  c16_run.py (refused unless c15 finished)
#   c14    c14_run.py, then c14_recheck.py        c17  c17_run.py
#
# Standard library only. Nothing here opens a run file: inputs are only stat'ed. The exception is --check-head, which
# reads three metadata fields (stage, git_commit, template_sha256) of runs/e1b/launches.json, as C13's static trace
# does, and has git compare the run files it holds with HEAD. Every path resolves from the repository root (this
# file's grandparent), never from the cwd, so the same code runs in the working tree and in the bundle at /work/repo.
#
#     python -B experiments/c13_c17_port/phaseb_needs.py                # the six task entries, then what is missing
#     python -B experiments/c13_c17_port/phaseb_needs.py --tasks        # the entries alone, as launch_tasks.json
#     python -B experiments/c13_c17_port/phaseb_needs.py --pins         # the ADD rows for PORT_NOTES.md
#     python -B experiments/c13_c17_port/phaseb_needs.py --record       # rewrites phaseb_head_record.json from HEAD
#     python -B experiments/c13_c17_port/phaseb_needs.py --check-head   # exit 1 unless everything holds at HEAD; the
#                                                       # launcher (launch_phaseb_aws.py) runs it
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# ------------------------------------------------------------------------------------------ the port's own files
FOLDER = "experiments/c13_c17_port"
START = FOLDER + "/phaseb_start.py"                # what the runner starts: checks the pins, then starts TASK
TASK = FOLDER + "/phaseb_task.py"
NEEDS_PY = FOLDER + "/phaseb_needs.py"
GIT_PY = FOLDER + "/standin_git.py"
POWERSHELL_PY = FOLDER + "/standin_powershell.py"
PORT = (START, TASK, NEEDS_PY, GIT_PY, POWERSHELL_PY)      # each has one ADD row in NOTES
NOTES = FOLDER + "/PORT_NOTES.md"
RECORD = FOLDER + "/phaseb_head_record.json"
RECORD_FORMAT = "phaseb_head_record v1"
TASK_LIST = FOLDER + "/launch_tasks.json"          # the output of --tasks, which the launcher sends
TASK_OUT = FOLDER + "/out"                         # <task>/record.json and the captured output of each step

# ------------------------------------------------------------------------------------------ the frozen lanes
CACHE = "experiments/c13_cache"
C13 = "experiments/c13_resolution_digest"
C14 = "experiments/c14_mechanism_degradation"
C15 = "experiments/c15_channel_ladder"
C16 = "experiments/c16_detection_limits"
C17 = "experiments/c17_out_of_family"
# Every .py the lane's PRESPEC.md hashes, by name: C15 and C17 refuse any other .py in their folder.
LANE_CODE = {
    CACHE: ("extract.py", "fixture.py", "gates.py", "load.py"),
    C13: ("c13rd_common.py", "d1_advantage.py", "d1_resolution.py", "d2_power.py", "d3_digest.py", "d3_trace.py",
          "run_c13rd.py"),
    C14: ("c14_common.py", "c14_recheck.py", "c14_run.py"),
    C15: ("c15_calibrate.py", "c15_common.py", "c15_power.py", "c15_run.py", "c15_tsim.py"),
    C16: ("c16_common.py", "c16_reach.py", "c16_run.py", "c16_synth.py"),
    C17: ("c17_common.py", "c17_run.py"),
}
LANES = tuple(LANE_CODE)
PRESPECS = tuple(d + "/" + n for d in LANES for n in ("PRESPEC.md", "PRESPEC.sha256"))
DEVIATIONS = tuple(d + "/DEVIATIONS.md" for d in LANES)    # one dated entry per lane, written before this launch
C17_DEV_SHA = C17 + "/DEVIATIONS.sha256"                   # C17's text wants its deviation file hashed too
# Imported by the lanes, or read by d3_trace.py as text (the last four). Found with an audit hook on a scratch copy.
SHARED_CODE = (
    "anticipatory/curvature_detectors.py", "benchmark/harness.py", "benchmark/score_prime.py",
    "experiments/c7_completion_monitors/c7_common.py", "experiments/c7_completion_monitors/c7_parse_worker.py",
    "experiments/e1_detectors.py", "experiments/e1_event.py", "experiments/e1_primary.py",
    "experiments/e1b_labels.py", "experiments/e1b_offline_gate.py", "experiments/e1b_primary.py",
    "experiments/e1b_registry.py", "experiments/event_candidates/sustained_drop_v2.py",
    "experiments/usd0_1210/causal/c3_forms.py", "flightrecorder/__init__.py", "flightrecorder/repro/__init__.py",
    "flightrecorder/repro/reward_codeset.py", "flightrecorder/repro/reward_testhack.py",
    "flightrecorder/repro/twin_gate.py", "paper/analysis/_common.py", "paper/analysis/detection_metrics.py",
    "paper/analysis/grid_benchmark.py", "paper/analysis/threshold_sweep.py",
    "scripts/e1b_job.py", "scripts/launch_slow_onset.py", "flightrecorder/core/advantage.py",
    "flightrecorder/adapters/base.py")
PINS_JSON = "experiments/e1b_pins.json"            # _env and _offline_gate: the versions the wrapper checks
STORED = (
    PINS_JSON, "experiments/e1_primary_results.json", "experiments/e1b_primary_results.json",
    "experiments/e1b_design/power/e1_inputs.json", "experiments/e1b_explore/out/xb4.json",
    "experiments/e1b_explore/out/xb7.json", "experiments/usd0_1210/causal/out/c3_rescore.json",
    "experiments/c7_completion_monitors/out/c7.json", "experiments/c8_published_signals/out/c8a.json",
    "experiments/c8_published_signals/out/c8b.json", "experiments/c12_drift_noise/out/c12_fit.json",
    "experiments/phase2/phase2_grid.json", "experiments/phase2/phase2_partial.json",
    "experiments/phase2/phase2_family.json", "experiments/phase2/phase2_gemma.json",
    "experiments/phase2/phase2_qwen3b.json", "experiments/phase2/phase2_rloo_fmt.json",
    "experiments/phase2/phase2_lowlr.json")
# Not in git, and carried by cpu2 and cpu3 before (the paper/ four by cpu1 too). The record holds each one's hash.
UNTRACKED = ("experiments/usd0_1210/causal/c3_forms.py", "experiments/usd0_1210/causal/out/c3_rescore.json",
             "paper/analysis/_common.py", "paper/analysis/detection_metrics.py", "paper/analysis/grid_benchmark.py",
             "paper/analysis/threshold_sweep.py")
LAUNCHES = "runs/e1b/launches.json"
# The runner takes no glob, so run folders go whole.
RUN_DATA = {
    "cache": ("runs/e1/main", "runs/e1/main_launch.json", "runs/e1b/main", "runs/fr1/screen", "runs/batch",
              "marl/runs/tr1_csv_exchangeable_s300", "marl/runs/tr1_csv_exchangeable_s301",
              "marl/runs/tr1_csv_exchangeable_s302", "marl/runs/tr1_csv_narrow_s300",
              "marl/runs/tr1_csv_narrow_s301", "marl/runs/tr1_csv_narrow_s302"),
    "c13": ("runs/e1b/main", LAUNCHES), "c14": ("runs/fr1/screen_verdict.json",), "c15": (), "c16": (), "c17": ()}
# Git holds every run path but this one. extract.py checks it against the manifest that E1b's committed results name.
RUN_TRACKED = tuple(sorted({p for ps in RUN_DATA.values() for p in ps} - {"runs/e1b/main"}))

# The two job files d3_trace.py asks git for, at the commits it names: E1b's pilot and main launches (C13's PRESPEC.md
# section 7.3) and the E1 freeze (d3_trace.E1_FREEZE). --check-head compares the first two with the commits that
# runs/e1b/launches.json names.
JOB = "scripts/e1b_job.py"
E1_JOB = "scripts/launch_slow_onset.py"
TRACE_BLOBS = (("6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b", JOB), ("ffb3fe34b908fd9808d5a9bcc8785e98a5dec876", JOB),
               ("05889160d82048bd32103669d03d13f0763c58ed", E1_JOB))

# ------------------------------------------------------------------------------------------ the task entries
# Interpreter and packages: experiments/e1b_pins.json _env; C15 also imports scikit-learn, with the three pins C8 ran
# under on launch cpu1. Timeouts: DELEGATED 2026-12-21; their basis is PORT_NOTES.md section 5.
PYTHON = "3.13.14"
WITH = ("numpy==2.4.3", "scipy==1.17.1")
WITH_SKLEARN = WITH + ("scikit-learn==1.8.0", "joblib==1.5.3", "threadpoolctl==3.6.0")
TASK_IDS = ("cache", "c13", "c14", "c15", "c16", "c17")
TIMEOUT_MIN = {"cache": 25, "c13": 15, "c14": 15, "c15": 160, "c16": 25, "c17": 15}
LANE_OUT = {"cache": (CACHE + "/out",), "c13": (C13 + "/out",), "c14": (C14 + "/out", C14 + "/verify"),
            "c15": (C15 + "/out",), "c16": (C16 + "/out",), "c17": (C17 + "/out", C17 + "/verify")}
# A task starts only if every task named here finished in this launch: its record says so, its files are unchanged.
AFTER = {"cache": (), "c13": ("cache",), "c14": ("cache",), "c15": ("cache",), "c16": ("cache", "c15"),
         "c17": ("cache",)}

_ADD_ROW = re.compile(r"^ADD (\S+) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)$", re.M)


def sha256_lf(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def lane_code():
    return tuple(d + "/" + n for d in LANES for n in LANE_CODE[d])


def tracked_paths():
    """Every file the record must find at HEAD: the port and its notes, the frozen texts and code, the deviation
    entries, and the shared code and stored results that git holds."""
    return tuple(p for p in PORT + (NOTES,) + PRESPECS + DEVIATIONS + (C17_DEV_SHA,) + lane_code() + SHARED_CODE
                 + STORED if p not in UNTRACKED)


def needs(task):
    """The task entry's "needs": every repo-relative input, run data as whole folders. The files a lane reads from an
    earlier task of this launch aren't here, because the launcher refuses a need that isn't on disk; the wrapper
    checks them."""
    return list(tracked_paths()) + [RECORD] + list(UNTRACKED) + list(RUN_DATA[task])


def task_entry(task):
    """One task-spec entry (README.md, "Task list"), exactly its 7 keys."""
    return {"id": task, "cmd": ["python", "-B", START, task], "python": PYTHON,
            "with": list(WITH_SKLEARN if task == "c15" else WITH), "timeout_min": TIMEOUT_MIN[task],
            "outputs": list(LANE_OUT[task]) + [TASK_OUT + "/" + task], "needs": needs(task)}


def task_entries():
    return [task_entry(t) for t in TASK_IDS]


def exact_case(root, rel):
    """True when every part of rel exists under root in exactly this case (the instance's disk is case-sensitive, the
    build machine's isn't)."""
    cur = Path(root)
    for part in rel.split("/"):
        try:
            names = os.listdir(cur)
        except OSError:
            return False
        if part not in names:
            return False
        cur = cur / part
    return True


def missing(root=None, tasks=TASK_IDS):
    """The tasks' inputs that are absent under root, or there in another case, or an empty folder."""
    root = Path(root or ROOT)
    gone = []
    for p in dict.fromkeys(p for t in tasks for p in needs(t)):
        if not exact_case(root, p):
            gone.append(p)
        elif (root / p).is_dir() and not any((root / p).iterdir()):
            gone.append(p + " (an empty folder)")
    return gone


# ------------------------------------------------------------------------------------------ the pins
def pin_rows(text):
    """PORT_NOTES.md's rows "ADD <path> <LF SHA-256> <YYYY-MM-DD> <reason>" as ({path: sha256}, problems). They must
    name exactly PORT, once each."""
    found = _ADD_ROW.findall(text.replace("\r\n", "\n"))
    rows = {p: sha for p, sha, _d, _r in found}
    bad = []
    if len(found) != len(rows):
        bad.append("%s pins a file twice" % NOTES)
    if len(found) != len(re.findall(r"^ADD ", text.replace("\r\n", "\n"), re.M)):
        bad.append("%s holds a malformed ADD row" % NOTES)
    if set(rows) != set(PORT):
        bad.append("%s pins %s, not exactly %s" % (NOTES, sorted(rows), sorted(PORT)))
    return rows, bad


def pin_problems(root=None):
    """[] when the port's files under root equal their ADD rows."""
    root = Path(root or ROOT)
    if not (root / NOTES).is_file():
        return ["%s does not exist" % NOTES]
    rows, bad = pin_rows((root / NOTES).read_bytes().decode("utf-8"))
    for p, sha in sorted(rows.items()):
        f = root / p
        if not f.is_file():
            bad.append("%s is pinned and does not exist" % p)
        elif sha256_lf(f.read_bytes()) != sha:
            bad.append("%s differs from its row in %s" % (p, NOTES))
    return bad


def frozen_problems(root=None):
    """[] when each lane's PRESPEC.md equals its PRESPEC.sha256, and holds a row naming each of the lane's .py files
    with that file's LF SHA-256 now. The lane's own guard decides on the instance; this finds a difference before the
    launch is spent."""
    root = Path(root or ROOT)
    bad = []
    for d in LANES:
        try:
            md = (root / d / "PRESPEC.md").read_bytes()
            first = (root / d / "PRESPEC.sha256").read_text(encoding="utf-8").split()[0].lower()
        except (OSError, IndexError):
            bad.append("%s: PRESPEC.md or PRESPEC.sha256 is unreadable" % d)
            continue
        if sha256_lf(md) != first:
            bad.append("%s/PRESPEC.md differs from its PRESPEC.sha256" % d)
        for n in LANE_CODE[d]:
            f = root / d / n
            row = "| `%s/%s` | %s |" % (d, n, sha256_lf(f.read_bytes()) if f.is_file() else "absent")
            if row not in md.decode("utf-8"):
                bad.append("%s/%s is not the file its PRESPEC.md hashes" % (d, n))
    dev, sha = root / C17 / "DEVIATIONS.md", root / C17_DEV_SHA
    if dev.is_file() and sha.is_file() and (sha.read_text(encoding="utf-8").split()[:1]
                                            != [sha256_lf(dev.read_bytes())]):
        bad.append("%s's first word is not the LF SHA-256 of the DEVIATIONS.md beside it" % C17_DEV_SHA)
    return bad


# ------------------------------------------------------------------------------------------ the HEAD record
def _git(root, *args):
    """stdout of one read-only git command, or None when it failed."""
    r = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, stdin=subprocess.DEVNULL)
    return r.stdout if r.returncode == 0 else None


def _blobs_at(root, rev, git):
    out = {}
    for p in tracked_paths():
        b = git(root, "show", rev + ":" + p)
        out[p] = None if b is None else {"sha256_lf": sha256_lf(b), "bytes": len(b)}
    return out


def _guard_answers(root, git):
    """What git answers the frozen code: for each PRESPEC path its last commit and commit time, and for each blob the
    code asks for (those 12 and the trace's three) the raw SHA-256 and size. Each blob must equal the LF bytes of the
    file in the tree, because the stand-in serves the bundled file's LF bytes. Raises SystemExit when it doesn't."""
    log, show = {}, []

    def blob(commit, p):
        b = git(root, "show", commit + ":" + p)
        if b is None:
            raise SystemExit("STOP: git show %s:%s failed" % (commit[:12], p))
        f = Path(root) / p
        if not f.is_file() or f.read_bytes().replace(b"\r\n", b"\n") != b:
            raise SystemExit("STOP: %s at %s is not the LF bytes of the file in the tree" % (p, commit[:12]))
        show.append({"commit": commit, "path": p, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)})

    for p in PRESPECS:
        said = (git(root, "log", "-1", "--format=%H %cI", "--", p) or b"").decode("ascii").split()
        if len(said) != 2:
            raise SystemExit("STOP: git log names no commit for %s" % p)
        log[p] = {"commit": said[0], "committed": said[1]}
        blob(said[0], p)
    for commit, p in TRACE_BLOBS:
        blob(commit, p)
    return log, show


def make_record(root=None, git=_git):
    """The HEAD record, read with read-only git on the build machine as the last step before the launch, after every
    other file here is committed."""
    root = Path(root or ROOT)
    head = git(root, "rev-parse", "HEAD")
    if head is None:
        raise SystemExit("STOP: git rev-parse HEAD failed; the HEAD record needs the repository")
    log, show = _guard_answers(root, git)
    return {"format": RECORD_FORMAT, "commit": head.decode("ascii").strip(),
            "made_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "how": ["log: git log -1 --format='%H %cI' -- <path>, for the frozen lanes' guards",
                    "show: git show <commit>:<path>, SHA-256 of the raw blob; standin_git.py serves the bundled file",
                    "blobs: git show HEAD:<path>, SHA-256 with CRLF read as LF; null when HEAD holds no such file",
                    "untracked: the file in the working tree, SHA-256 with CRLF read as LF; git does not hold it"],
            "log": log, "show": show, "blobs": _blobs_at(root, "HEAD", git),
            "untracked": {p: sha256_lf((root / p).read_bytes()) if (root / p).is_file() else None for p in UNTRACKED}}


def write_record(root=None, git=_git):
    rec = make_record(root, git)
    with open(Path(root or ROOT) / RECORD, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(rec, indent=1, ensure_ascii=True) + "\n")
    return rec


def load_record(root=None):
    return json.loads((Path(root or ROOT) / RECORD).read_text(encoding="ascii"))


def _hex(s, n):
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{%d}" % n, s) is not None


def record_problems(rec):
    """[] when the record has its format, names a commit and covers every path; else the reasons."""
    if not isinstance(rec, dict) or rec.get("format") != RECORD_FORMAT or not all(
            isinstance(rec.get(k), t) for k, t in (("log", dict), ("show", list), ("blobs", dict),
                                                   ("untracked", dict))):
        return ["%s is not a %s" % (RECORD, RECORD_FORMAT)]
    bad = [] if _hex(rec.get("commit"), 40) else ["%s names no commit" % RECORD]
    for p in PRESPECS:
        e = rec["log"].get(p)
        if not (isinstance(e, dict) and _hex(e.get("commit"), 40) and isinstance(e.get("committed"), str)):
            bad.append("%s has no log answer for %s" % (RECORD, p))
    want = {(e["commit"], p) for p, e in rec["log"].items() if isinstance(e, dict) and "commit" in e}
    got = {(e.get("commit"), e.get("path")) for e in rec["show"] if isinstance(e, dict) and _hex(e.get("sha256"), 64)}
    bad += ["%s has no blob answer for %s at %s" % (RECORD, p, str(c)[:12])
            for c, p in sorted((want | set(TRACE_BLOBS)) - got)]
    bad += ["%s does not cover %s" % (RECORD, p) for p in tracked_paths() if p not in rec["blobs"]]
    bad += ["%s: HEAD holds no %s" % (RECORD, p) for p in tracked_paths() if rec["blobs"].get(p, 0) is None]
    bad += ["%s: no hash for %s" % (RECORD, p) for p in UNTRACKED if not _hex(rec["untracked"].get(p), 64)]
    return bad


def bundle_problems(rec, root=None):
    """[] when every file the record covers is under root with its recorded LF SHA-256; else the files that differ."""
    root = Path(root or ROOT)
    bad = record_problems(rec)
    if bad:
        return bad
    want = {p: rec["blobs"][p]["sha256_lf"] for p in tracked_paths()}
    want.update({p: rec["untracked"][p] for p in UNTRACKED})
    for p, sha in want.items():
        f = root / p
        if not f.is_file():
            bad.append("%s is in the record and not in the bundle" % p)
        elif sha256_lf(f.read_bytes()) != sha:
            bad.append("%s differs from the record" % p)
    return bad


def launch_commit_problems(root=None):
    """[] when every (commit, job file hash) that runs/e1b/launches.json names is a blob the record answers for, so
    d3_trace.py never asks the stand-in for one it doesn't hold. Reads that file's metadata fields only."""
    try:
        recs = json.loads((Path(root or ROOT) / LAUNCHES).read_text(encoding="utf-8"))
        named = sorted({str(r.get("git_commit")) for r in recs})
    except (OSError, ValueError, AttributeError, TypeError) as e:
        return ["%s is unreadable (%s)" % (LAUNCHES, type(e).__name__)]
    held = [c for c, p in TRACE_BLOBS if p == JOB]
    return ["%s names commit %s, whose %s the record does not hold" % (LAUNCHES, c[:12], JOB) for c in named
            if not (re.fullmatch(r"[0-9a-f]{7,40}", c) and any(h.startswith(c) for h in held))]


def run_data_problems(root=None, git=_git):
    """[] when every run file git holds is on disk as it is at HEAD, with no file beside them that git doesn't hold.
    extract.py compares E1's, E1b's and FR-1's files with pinned hashes, but only hashes June's and MARL's."""
    root = Path(root or ROOT)
    bad = []
    for args, what in ((("diff", "--name-only", "HEAD"), "differs from HEAD"),
                       (("ls-files", "--others"), "is not in git")):
        said = git(root, *args, "--", *RUN_TRACKED)
        if said is None:
            return ["git could not compare the run files with HEAD"]
        bad += ["%s %s" % (p, what) for p in said.decode("utf-8", "replace").splitlines()[:20]]
    return bad


def task_list_problems(root=None):
    """[] when launch_tasks.json is what --tasks prints now. The launcher compares it only with its committed copy."""
    try:
        same = json.loads((Path(root or ROOT) / TASK_LIST).read_text(encoding="ascii")) == task_entries()
    except (OSError, ValueError):
        same = False
    return [] if same else ["%s is not the output of phaseb_needs.py --tasks" % TASK_LIST]


def launch_problems(root=None, git=_git):
    """Build machine only, read-only git: [] when the record is the committed one and equals what git answers now and
    at the commit it names (HEAD or an ancestor), the working tree the bundle is made from equals it, the port's files
    equal their pins, every frozen text and its code match, the trace's commits are covered, the run files git holds
    are HEAD's, and the task list is this file's. The launcher refuses to submit otherwise."""
    root = Path(root or ROOT)
    head = git(root, "show", "HEAD:" + RECORD)
    if head is None:
        return ["%s is not committed at HEAD" % RECORD]
    if not (root / RECORD).is_file() or sha256_lf(head) != sha256_lf((root / RECORD).read_bytes()):
        return ["%s in the working tree differs from its blob at HEAD" % RECORD]
    rec = load_record(root)
    bad = record_problems(rec)
    if bad:
        return bad
    if git(root, "merge-base", "--is-ancestor", rec["commit"], "HEAD") is None:
        bad.append("%s names commit %s, which is not HEAD or an ancestor of it" % (RECORD, rec["commit"][:12]))
    else:
        for rev, what in (("HEAD", "HEAD now"), (rec["commit"], "the commit it names")):
            now = _blobs_at(root, rev, git)
            bad += ["%s: %s holds another %s" % (RECORD, what, p) for p in now if now[p] != rec["blobs"][p]]
    try:
        log, show = _guard_answers(root, git)
        if (log, show) != (rec["log"], rec["show"]):
            bad.append("%s: git's answers for the frozen guards have changed" % RECORD)
    except SystemExit as e:
        bad.append(str(e.code))
    return (bad + bundle_problems(rec, root) + pin_problems(root) + frozen_problems(root)
            + launch_commit_problems(root) + run_data_problems(root, git) + task_list_problems(root))


def main(argv):
    if argv == ["--check-head"]:
        bad = ["%s is missing" % p for p in missing()] or launch_problems()
        print("phase B: " + ("; ".join(bad) if bad else "the record is committed and equals HEAD and the working "
                             "tree; every input is there"))
        return 1 if bad else 0
    if argv == ["--record"]:
        rec = write_record()
        gone = [p for p, e in rec["blobs"].items() if e is None]
        print("wrote %s at commit %s (%d paths, %d of them not at HEAD)" % (RECORD, rec["commit"][:12],
                                                                            len(rec["blobs"]), len(gone)))
        return 0
    if argv == ["--pins"]:
        day = datetime.date.today().isoformat()
        for p in PORT:
            print("ADD %s %s %s port file" % (p, sha256_lf((ROOT / p).read_bytes()), day))
        return 0
    if argv not in ([], ["--tasks"]):
        print("usage: phaseb_needs.py [--tasks | --pins | --record | --check-head]", file=sys.stderr)
        return 2
    print(json.dumps(task_entries(), indent=1))
    if argv:
        return 0
    gone = missing()
    print("missing: %d%s" % (len(gone), "" if not gone else "\n  " + "\n  ".join(gone)))
    return 2 if gone else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
