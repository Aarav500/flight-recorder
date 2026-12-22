import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# J6 free reads on the AWS CPU runner (experiments/cpu_runner/README.md): the two task entries of launch cpu4, the
# inputs each task needs, and the pins cpu_task.py checks. The author's "Do everything in aws" (2026-12-19) moved the
# reads there after the local run stopped on this machine's memory before it read any run file.
#
#   task "j6reads"   (first)  python -B experiments/j6_free_reads_1219/cpu_task.py
#                              cpu_task.py checks the inputs and pins below, then runs reads.py's own main path
#                              (on Linux with the shared contract's memory probe, C6; see cpu_task.py)
#   task "j6reads_b" (second) python -B experiments/j6_free_reads_1219/check_b/reads_b.py
#                              the blind second script, written by another lane from DEFINITIONS.md alone
#
# Standard library only. Nothing here reads a run file: missing_a() and missing_b() only stat paths, and
# missing_a() lists runs/e1b/main by name to count the 48 gated-twin files. Every path resolves from the repository
# root (this file's grandparent), never from the cwd, so the same code runs in the working tree and in the bundle.
#
#     python -B experiments/j6_free_reads_1219/j6_needs.py      # prints both task entries and what is missing
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FOLDER = "experiments/j6_free_reads_1219"
READS_PY = FOLDER + "/reads.py"
CPU_TASK = FOLDER + "/cpu_task.py"
NEEDS_PY = FOLDER + "/j6_needs.py"
DEFINITIONS = FOLDER + "/DEFINITIONS.md"
DEFINITIONS_SHA = FOLDER + "/DEFINITIONS.sha256"
READS_B = FOLDER + "/check_b/reads_b.py"

# reads.py as frozen (C7 of the shared contract: never edited). The LF SHA-256 is the SHA-256 of the file's bytes,
# which hold no CR (reads.py refuses to run otherwise). cpu_task.py refuses to load any other reads.py.
READS_PY_SHA256_LF = "072c507c91c3cd4a0bba4facbdc10281ac8bfef835f82312b1319573af53045e"
# DEFINITIONS.md as hashed before any run file was read; DEFINITIONS.sha256 holds this value and this time.
DEFINITIONS_SHA256_LF = "672c0b787f55a8fc9926f627f781666683bd2691b366c63cf97c3263e10e45ba"
DEFINITIONS_UTC = "2026-12-19T05:37:03Z"

# What reads.py imports from the repository (flightrecorder.repro.twin_gate, which imports .reward_testhack, and
# reward_testhack itself; both packages' __init__ files load on import), and the code it hashes into its output
# (REL_CODE: scripts/e1b_job.py, twin_gate.py, reward_testhack.py). Its other imports are the standard library and
# numpy.
CODE_A = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/twin_gate.py",
          "flightrecorder/repro/reward_testhack.py", "scripts/e1b_job.py")

# The code files reads_b.py hashes into inputs_sha256 (DEFINITIONS.md section 9); it imports none of them.
CODE_B = ("scripts/e1b_job.py", "flightrecorder/repro/twin_gate.py", "flightrecorder/repro/reward_testhack.py")

# Run files: the 48 gated-twin (G) files and MANIFEST.sha256, inside runs/e1b/main. The runner takes no glob, so
# both tasks need the folder whole (as C7, C8 and C12 do); reads.py opens only the 48 G files and the manifest.
RUN_DIR = "runs/e1b/main"
MANIFEST = RUN_DIR + "/MANIFEST.sha256"
G_NAME_RE = re.compile(r"^e1b_judgegate_(count_vowels|is_prime|second_largest)_s([0-9]+)\.json$")   # reads.py's
TASKS = ("count_vowels", "is_prime", "second_largest")
N_PER_TASK = 16

# The task entries (experiments/cpu_runner/README.md, "Task list"): CPython 3.13.14 under uv, numpy pinned to the
# version this machine has (2.4.3, which reads.py records as environment.numpy). reads.py and reads_b.py import
# nothing else outside the standard library.
TASK_A_ID = "j6reads"
TASK_B_ID = "j6reads_b"
TASK_PYTHON = "3.13.14"
NUMPY_VERSION = "2.4.3"
TASK_WITH = ("numpy==" + NUMPY_VERSION,)
# Timeout: 30 min each, the value the main session set for launch cpu4. reads.py reads the 48 files one at a time,
# and a c7i.2xlarge (16 GiB) clears its 3 GiB memory gate at once. 2 x (30 + 3) + 12 min of setup and end is a 78 min
# backstop, USD 0.52 by the runner's budget check (experiments/cpu_runner/README.md, "Worst case"), under the
# USD 0.60 line for cpu4.
TIMEOUT_MIN = 30
OUTPUTS_A = (FOLDER + "/out/j6_reads.json", FOLDER + "/out/j6_reads.txt")
OUTPUTS_B = (FOLDER + "/check_b/out/j6_reads_b.json", FOLDER + "/check_b/out/j6_reads_b.txt")


def needs_a():
    """Task j6reads's needs (contract C3): the definitions, the two scripts, this file, every repository file
    reads.py imports or reads, and the run folder."""
    return [DEFINITIONS, DEFINITIONS_SHA, READS_PY, CPU_TASK, NEEDS_PY] + list(CODE_A) + [RUN_DIR]


def needs_b():
    """Task j6reads_b's needs (contract C4): the definitions, the blind second script, the three code files it
    hashes into inputs_sha256 (DEFINITIONS.md section 9; added 2026-12-21 after review) and the run folder."""
    return [DEFINITIONS, DEFINITIONS_SHA, READS_B] + list(CODE_B) + [RUN_DIR]


def task_entry_a():
    """Task j6reads, exactly the 7 keys of the runner's task list."""
    return {"id": TASK_A_ID, "cmd": ["python", "-B", CPU_TASK], "python": TASK_PYTHON, "with": list(TASK_WITH),
            "timeout_min": TIMEOUT_MIN, "outputs": list(OUTPUTS_A), "needs": needs_a()}


def task_entry_b():
    """Task j6reads_b, exactly the 7 keys of the runner's task list."""
    return {"id": TASK_B_ID, "cmd": ["python", "-B", READS_B], "python": TASK_PYTHON, "with": list(TASK_WITH),
            "timeout_min": TIMEOUT_MIN, "outputs": list(OUTPUTS_B), "needs": needs_b()}


def exact_case(root, rel):
    """True when rel exists under root spelled in exactly this case, part by part (the instance's disk is
    case-sensitive; this machine's is not, so is_file() alone would pass a wrong-case path here)."""
    p = Path(root)
    for part in rel.split("/"):
        try:
            names = os.listdir(p)
        except OSError:
            return False
        if part not in names:
            return False
        p = p / part
    return True


def _missing(root, files, list_runs):
    root = Path(root) if root else ROOT
    gone = [f for f in files if not (exact_case(root, f) and (root / f).is_file())]
    if not (exact_case(root, RUN_DIR) and (root / RUN_DIR).is_dir()):
        return gone + [RUN_DIR + " (folder)"]
    if not list_runs:
        return gone
    if not (exact_case(root, MANIFEST) and (root / MANIFEST).is_file()):
        gone.append(MANIFEST)
    names = [n for n in os.listdir(root / RUN_DIR) if G_NAME_RE.match(n)]
    per = {t: sum(1 for n in names if G_NAME_RE.match(n).group(1) == t) for t in TASKS}
    if any(per[t] != N_PER_TASK for t in TASKS):
        gone.append("%s holds %s gated-twin files by name, not %d per task" % (
            RUN_DIR, ", ".join("%s %d" % (t, per[t]) for t in TASKS), N_PER_TASK))
    return gone


def missing_a(root=None, list_runs=True):
    """Task j6reads's inputs that are absent under root (default: the repository root), in exact case. With
    list_runs, also MANIFEST.sha256 and the 48 G files by name (16 per task). No file is opened."""
    return _missing(root, [p for p in needs_a() if p != RUN_DIR], list_runs)


def missing_b(root=None, list_runs=True):
    """The same for task j6reads_b. Stats check_b/reads_b.py; never opens it."""
    return _missing(root, [p for p in needs_b() if p != RUN_DIR], list_runs)


if __name__ == "__main__":
    print(json.dumps([task_entry_a(), task_entry_b()], indent=1))
    ga, gb = missing_a(), missing_b()
    print("missing for j6reads: %d%s" % (len(ga), "" if not ga else "\n  " + "\n  ".join(ga)))
    print("missing for j6reads_b: %d%s" % (len(gb), "" if not gb else "\n  " + "\n  ".join(gb)))
    raise SystemExit(2 if ga or gb else 0)
