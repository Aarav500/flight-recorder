import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C24's analysis on the AWS CPU runner (experiments/cpu_runner/README.md): the task entry of launch cpu5, the inputs
# it needs, and the HEAD record the freeze check reads on the instance, which has no git (DEVIATIONS.md section 1).
# The author's "Do everything in aws" (2026-12-19) moved the analysis there after the local run waited 4 hours on this
# machine's memory and read nothing.
#
#   task "kjudge"  python -B experiments/kjudge_e1b/kjudge_cpu_task.py
#                   kjudge_cpu_task.py checks the inputs below, then runs analyze_kjudge.py --run-id kjudge_e1b_a2
#                   with every other input at its DEFAULTS (on Linux with the memory probe and HEAD record ported)
#
# Standard library only. Nothing here reads a run file or a judge result: missing() only stats paths and reads the
# used lists of experiments/e1b_primary_results.json. Every path resolves from the repository root (this file's
# grandparent), never from the cwd, so the same code runs in the working tree and in the bundle at /work/repo.
#
#     python -B experiments/kjudge_e1b/kjudge_needs.py            # prints the task entry and what is missing
#     python -B experiments/kjudge_e1b/kjudge_needs.py --record   # rewrites kjudge_head_record.json from HEAD
#     python -B experiments/kjudge_e1b/kjudge_needs.py --check-head   # exit 1 unless the record is HEAD's and every
#                                                 # input is there; the CPU runner's launcher runs it for cpu5
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FOLDER = "experiments/kjudge_e1b"
ANALYSIS = FOLDER + "/analyze_kjudge.py"
CPU_TASK = FOLDER + "/kjudge_cpu_task.py"
NEEDS_PY = FOLDER + "/kjudge_needs.py"
PORT = FOLDER + "/kjudge_linux_port.py"
ADDED = (PORT, CPU_TASK, NEEDS_PY)                 # the port's own files, pinned by DEVIATIONS.md's pins-added block
PRESPEC = FOLDER + "/PRESPEC.md"
PRESPEC_SHA = FOLDER + "/PRESPEC.sha256"
DEVIATIONS = FOLDER + "/DEVIATIONS.md"
RECORD = FOLDER + "/kjudge_head_record.json"
RECORD_FORMAT = "kjudge_head_record v1"
PINS_JSON = "experiments/e1b_pins.json"            # _env: the interpreter and package versions kjudge_cpu_task checks

RUN_ID = "kjudge_e1b_a2"                           # the launch whose four result files were collected on 2026-12-18

# Read by the analysis but not pinned in PRESPEC.md: experiments/phase2/phase2_grid.json is opened at import by the
# analysis code e1_primary imports (found with an audit hook on 2026-12-21; C12's needs list it for the same reason).
EXTRA = ("experiments/phase2/phase2_grid.json", PINS_JSON)

# The analysis's DEFAULTS that are not pinned files (the pinned ones, e1b_primary_results.json and xb4.json, come with
# the pin list). runs/e1b/main and the collected results folder go whole: the runner takes no glob.
E1B_MAIN = "runs/e1b/main"
RESULTS_DIR = "runs/kjudge/results/" + RUN_ID
DATA = (E1B_MAIN, "runs/e1b/j3/qwen25_7b.json", "runs/e1b/j3/MANIFEST.sha256", "runs/kjudge/launches.json",
        RESULTS_DIR)
JUDGE_FILES = tuple("result_%s.json" % k for k in ("mistral7b_v03", "phi4_mini", "granite33_2b", "smollm2_1p7b"))

# What the analysis writes with its DEFAULTS (analyze_kjudge._finish): out/ (gates.json, inputs.json, report.txt, and
# channels.json and secondary.json unless the gate stops it) and the derived series under runs/kjudge/derived/out/.
# Neither exists in the working tree, so --collect installs them without a conflict.
OUTPUTS = (FOLDER + "/out", "runs/kjudge/derived")

# The task entry (experiments/cpu_runner/README.md, "Task list"): the interpreter and packages
# experiments/e1b_pins.json _env names, as for C12. Timeout: DELEGATED 2026-12-21. On the build machine the synthetic
# fixture analysis took 15.5 s and one full-size G4 bootstrap (96 x 400 x 8 scores, 2000 draws) 24.9 s; the real run
# reads 96 run files of about 0.6 MB and four judge files of up to 3.8 MB, runs G4 for at most four judges, the
# 26-spec gate and the channels. That is a few minutes; 40 min leaves a wide margin, and with the supplement's 18
# keeps cpu5 at USD 0.5037.
TASK_ID = "kjudge"
TASK_PYTHON = "3.13.14"
TASK_WITH = ("numpy==2.4.3", "scipy==1.17.1")
TASK_TIMEOUT_MIN = 40

_PINS_BLOCK = re.compile(r"^```pins[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)          # as analyze_kjudge.py reads them
_UNTR_BLOCK = re.compile(r"^```pins-untracked[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
_ADDED_BLOCK = re.compile(r"^```pins-added[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)     # DEVIATIONS.md
_ADDED_ROW = re.compile(r"ADD (\S+) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)")


def sha256_lf(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def _pin_rows(root):
    """PRESPEC.md's two pin blocks as two lists of (LF SHA-256, path), in file order."""
    text = (Path(root or ROOT) / PRESPEC).read_text(encoding="utf-8")
    out = []
    for block in (_PINS_BLOCK, _UNTR_BLOCK):
        found = block.findall(text)
        out.append([tuple(ln.split()[:2]) for ln in (found[0].splitlines() if found else ()) if ln.strip()])
    return out


def pinned(root=None):
    """(pins, untracked pins): the repo-relative paths of PRESPEC.md's two pin blocks, in file order."""
    return tuple(tuple(p for _sha, p in rows) for rows in _pin_rows(root))


def pin_problems(root=None):
    """[] when every file PRESPEC.md pins is in the tree with its pinned LF SHA-256. The analysis's own freeze check
    decides on the instance; this finds a difference before the launch is spent."""
    root = Path(root or ROOT)
    bad = []
    for sha, p in sum(_pin_rows(root), []):
        f = root / p
        if not f.is_file():
            bad.append("%s is pinned and does not exist" % p)
        elif sha256_lf(f.read_bytes()) != sha:
            bad.append("%s in the working tree differs from its PRESPEC.md pin" % p)
    return bad


def added_pins(text):
    """DEVIATIONS.md's one "pins-added" block, rows "ADD <path> <LF sha256> <YYYY-MM-DD> <reason>", as
    ({path: sha256}, problems). It must name exactly the files of ADDED, once each."""
    blocks = _ADDED_BLOCK.findall(text.replace("\r\n", "\n"))
    if len(blocks) != 1:
        return {}, ["DEVIATIONS.md has %d pins-added blocks, not 1" % len(blocks)]
    rows, bad = {}, []
    for ln in blocks[0].splitlines():
        if not ln.strip():
            continue
        m = _ADDED_ROW.fullmatch(ln.strip())
        if not m:
            bad.append("pins-added row malformed: %r" % ln[:80])
        elif m.group(1) in rows:
            bad.append("pins-added names %s twice" % m.group(1))
        else:
            rows[m.group(1)] = m.group(2)
    if set(rows) != set(ADDED):
        bad.append("pins-added names %s, not exactly %s" % (sorted(rows), sorted(ADDED)))
    return rows, bad


def added_problems(rows, root, show_head, pinned_set):
    """[] when every pins-added file equals its row in the tree and at HEAD (show_head(path) -> bytes or None), and
    none is a path PRESPEC.md already pins; else the reasons."""
    bad = []
    for p, sha in sorted(rows.items()):
        f = Path(root) / p
        if p in pinned_set:
            bad.append("%s is in pins-added and in PRESPEC.md's pins" % p)
        if not f.is_file():
            bad.append("%s (pins-added) does not exist" % p)
        elif sha256_lf(f.read_bytes()) != sha:
            bad.append("%s in the working tree differs from its pins-added row" % p)
        head = show_head(p)
        if head is None:
            bad.append("%s (pins-added) is not committed at HEAD" % p)
        elif sha256_lf(head) != sha:
            bad.append("%s at HEAD differs from its pins-added row" % p)
    return bad


def record_paths(root=None):
    """Every path whose HEAD side the freeze check reads: PRESPEC.md, PRESPEC.sha256, DEVIATIONS.md, every pinned path
    (analyze_kjudge.freeze_problems) and the port's own files (kjudge_linux_port.py); and the two committed inputs no
    pin covers (EXTRA), so the bundle's copies are compared with HEAD too."""
    pins, untracked = pinned(root)
    return (PRESPEC, PRESPEC_SHA, DEVIATIONS) + pins + untracked + ADDED + EXTRA


def needs(root=None):
    """The task entry's "needs": every repo-relative input, run data as whole folders (no globs)."""
    pins, untracked = pinned(root)
    own = (CPU_TASK, PORT, NEEDS_PY, RECORD, DEVIATIONS, PRESPEC, PRESPEC_SHA)
    out = []
    for p in own + pins + untracked + EXTRA + DATA:
        if p not in out:
            out.append(p)
    return out


def task_entry():
    """C24's task-spec entry (task kjudge, launch cpu5; contract section 7 row (7)), exactly the 7 keys."""
    return {"id": TASK_ID, "cmd": ["python", "-B", CPU_TASK], "python": TASK_PYTHON, "with": list(TASK_WITH),
            "timeout_min": TASK_TIMEOUT_MIN, "outputs": list(OUTPUTS), "needs": needs()}


def exact_case(root, rel):
    """True when every part of rel exists under root with exactly this case (the instance's disk is case-sensitive,
    this machine's is not)."""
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


def e1b_used_files(res):
    """The 96 used E1b run files the analysis reads, by name (analyze_kjudge.read_e1b_runs)."""
    out = []
    for word, prefix in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tag in (res.get("used") or {}).get(word) or []:
            _w, task, s = tag.split("/")
            out.append("%s/%s%s_%s.json" % (E1B_MAIN, prefix, task, s))
    return out


def missing(root=None):
    """Repo-relative inputs that are absent under root (default: the repository root), or present in another case;
    the used run files and the four judge files named one by one. [] when the bundle holds everything."""
    root = Path(root or ROOT)
    try:
        want = needs(root)
    except (OSError, ValueError, IndexError) as e:
        return ["%s unreadable (%s)" % (PRESPEC, type(e).__name__)]
    gone = [p for p in want if not exact_case(root, p)]
    res_path = root / "experiments/e1b_primary_results.json"
    if res_path.is_file():
        try:
            files = e1b_used_files(json.loads(res_path.read_text(encoding="utf-8")))
        except (ValueError, KeyError, AttributeError):
            files = None
            gone.append("experiments/e1b_primary_results.json (unreadable used lists)")
        if files is not None:
            if len(files) != 96:
                gone.append("experiments/e1b_primary_results.json names %d used runs, not 96" % len(files))
            gone += [f for f in files + [E1B_MAIN + "/MANIFEST.sha256"] if not exact_case(root, f)]
    gone += [RESULTS_DIR + "/" + n for n in ("MANIFEST.sha256", "result.json") + JUDGE_FILES
             if not exact_case(root, RESULTS_DIR + "/" + n)]
    return gone


# ------------------------------------------------------------------------------------------ the HEAD record
def _git(root, *args):
    r = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True)
    return r.stdout if r.returncode == 0 else None


def _blobs_at(root, rev):
    """{record path: {LF SHA-256, size} of its blob at rev, or None when rev holds none}, with read-only git."""
    blobs = {}
    for p in record_paths(root):
        b = _git(root, "show", rev + ":" + p)
        blobs[p] = None if b is None else {"sha256_lf": sha256_lf(b), "bytes": len(b)}
    return blobs


def make_record(root=None):
    """The HEAD record: for each record path, the LF SHA-256 and size of its blob at HEAD, or null when HEAD has no
    such blob, read with read-only git (git rev-parse, git show). Made on the build machine before the bundle."""
    root = Path(root or ROOT)
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        raise SystemExit("STOP: git rev-parse HEAD failed; the HEAD record needs the repository")
    return {"format": RECORD_FORMAT, "commit": head.decode("ascii").strip(),
            "made_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "how": ["read with read-only git show HEAD:<path> on the build machine",
                    "sha256_lf: SHA-256 of the blob with CRLF read as LF (analyze_kjudge.sha256_lf)",
                    "null: HEAD holds no blob at that path"],
            "blobs": _blobs_at(root, "HEAD")}


def write_record(root=None):
    rec = make_record(root)
    path = Path(root or ROOT) / RECORD
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(rec, indent=1, ensure_ascii=True) + "\n")
    return rec


def load_record(root=None):
    return json.loads((Path(root or ROOT) / RECORD).read_text(encoding="ascii"))


def record_problems(rec, root=None):
    """[] when the record covers every record path, in its format; else the reasons."""
    root = Path(root or ROOT)
    if not isinstance(rec, dict) or rec.get("format") != RECORD_FORMAT or not isinstance(rec.get("blobs"), dict):
        return ["%s is not a %s" % (RECORD, RECORD_FORMAT)]
    if not re.fullmatch(r"[0-9a-f]{40}", str(rec.get("commit"))):
        return ["%s names no commit" % RECORD]
    bad = []
    for p in record_paths(root):
        if p not in rec["blobs"]:
            bad.append("%s has no entry for %s" % (RECORD, p))
            continue
        e = rec["blobs"][p]
        if e is not None and not (isinstance(e, dict) and re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256_lf")))):
            bad.append("%s entry for %s is malformed" % (RECORD, p))
    return bad


def bundle_problems(rec, root=None):
    """[] when every file the record says HEAD holds is present with that LF SHA-256 (the bundle equals HEAD on every
    file the freeze check reads at HEAD); else the files that differ. The freeze check itself still runs."""
    root = Path(root or ROOT)
    bad = record_problems(rec, root)
    if bad:
        return bad
    for p, e in rec["blobs"].items():
        if e is None:
            continue
        f = root / p
        if not f.is_file():
            bad.append("%s is at HEAD per the record but not in the bundle" % p)
        elif sha256_lf(f.read_bytes()) != e["sha256_lf"]:
            bad.append("%s differs from its HEAD blob per the record" % p)
    return bad


def head_problems(rec, root=None):
    """Build machine only: [] when the record equals what read-only git gives at HEAD now (commit aside)."""
    now = make_record(root)
    return ["%s: record %s, HEAD now %s" % (p, (rec.get("blobs") or {}).get(p, "absent"), e)
            for p, e in now["blobs"].items() if (rec.get("blobs") or {}).get(p, "absent") != e]


def commit_problems(rec, root=None):
    """Build machine only: [] when the commit the record names is HEAD or an ancestor of HEAD and holds exactly the
    record's blobs. The report prints that commit, so a reader can check the run against it."""
    root = Path(root or ROOT)
    c = rec["commit"]
    if _git(root, "merge-base", "--is-ancestor", c, "HEAD") is None:
        return ["%s names commit %s, which is not HEAD or an ancestor of HEAD" % (RECORD, c)]
    return ["%s: record %s, the commit it names (%s) holds %s" % (p, rec["blobs"].get(p, "absent"), c[:12], e)
            for p, e in _blobs_at(root, c).items() if rec["blobs"].get(p, "absent") != e]


def launch_problems(root=None):
    """Build machine only, read-only git: [] when the record is the committed one, covers every path, equals HEAD now,
    the commit it names and the working tree the bundle is made from, every pinned file equals its PRESPEC.md pin, and
    the pins-added rows hold in the tree and at HEAD. The CPU runner's launcher refuses cpu5 otherwise, so a stale
    record cannot be launched."""
    root = Path(root or ROOT)
    head = _git(root, "show", "HEAD:" + RECORD)
    if head is None:
        return ["%s is not committed at HEAD" % RECORD]
    if not (root / RECORD).is_file() or sha256_lf(head) != sha256_lf((root / RECORD).read_bytes()):
        return ["%s in the working tree differs from its blob at HEAD" % RECORD]
    rec = load_record(root)
    bad = record_problems(rec, root)
    if bad:
        return bad
    if b"\r" in (root / PRESPEC).read_bytes():         # every hash here reads CRLF as LF; the analysis doesn't
        return ["%s has CRLF line ends, and analyze_kjudge.py finds its pin blocks with LF only" % PRESPEC]
    dev = _git(root, "show", "HEAD:" + DEVIATIONS)
    rows, bad = added_pins((dev or b"").decode("utf-8"))
    pins, untracked = pinned(root)
    return (bad + pin_problems(root)
            + added_problems(rows, root, lambda p: _git(root, "show", "HEAD:" + p), set(pins + untracked))
            + head_problems(rec, root) + commit_problems(rec, root) + bundle_problems(rec, root))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-head"]:
        g = launch_problems() + ["%s is missing" % p for p in missing()]
        print("HEAD record: " + ("; ".join(g) if g else "current, committed, and equal to the working tree; every "
                                 "input is there"))
        raise SystemExit(1 if g else 0)
    if sys.argv[1:] == ["--record"]:
        r = write_record()
        print("wrote %s at commit %s (%d paths)" % (RECORD, r["commit"][:12], len(r["blobs"])))
        raise SystemExit(0)
    print(json.dumps(task_entry(), indent=1))
    g = missing()
    print("missing: %d%s" % (len(g), "" if not g else "\n  " + "\n  ".join(g)))
    raise SystemExit(2 if g else 0)
