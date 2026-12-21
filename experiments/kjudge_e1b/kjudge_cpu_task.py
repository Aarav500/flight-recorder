import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C24's analysis on the AWS CPU runner: task "kjudge", launch cpu5 (experiments/cpu_runner/README.md; DEVIATIONS.md
# section 1). Written 2026-12-21. It changes no rule, threshold, estimand, input or output file of PRESPEC.md or
# CONTRACT.md, and edits no pinned file.
#
# First, in seconds and before any run file or judge result is opened, it checks (exit 7 on any failure):
#   * no argument was given, and the platform is Windows or Linux;
#   * every input kjudge_needs.py names is present in exact case (the 96 used E1b run files and the four judge files
#     by name);
#   * this interpreter, numpy and scipy are the versions experiments/e1b_pins.json _env names;
#   * on Linux: kjudge_head_record.json covers every path the freeze check reads at HEAD, and every file it says HEAD
#     holds is in the bundle with that LF SHA-256.
# Then it runs the analysis in a child process and returns its exit code (0 written, 1 refused, 2 stopped at the
# gate; a crash in the child also exits 1, and uv and argparse report their own errors with 2, so read the task log
# and report.txt before calling a 2 a gate stop):
#   * Windows: python -B experiments/kjudge_e1b/analyze_kjudge.py --run-id kjudge_e1b_a2, unchanged;
#   * Linux:   python -B -c BOOT <root> linux /proc/meminfo <record> <this file's LF SHA-256> --run-id kjudge_e1b_a2,
#              where BOOT imports analyze_kjudge, applies PATCH below in the child's memory, and calls
#              analyze_kjudge.main. The child runs from `-c` so that its __main__ has no file: the analysis's
#              module-pin check (CONTRACT 9.2) then sees only pinned repository modules, never this unpinned wrapper.
# PATCH, Linux only, replaces three things and adds one line:
#   1. free_memory_kb: /proc/meminfo, free physical = MemAvailable, free virtual = MemAvailable + SwapFree, standing
#      in for Windows' free commit charge (Linux's default overcommit enforces no commit limit). Thresholds (3 GiB,
#      3.5 GiB), the 60 s waits up to 30 min and the refusal are the analysis's own. Each memory record gains a
#      "probe" field naming this source.
#   2. git_show_head: the instance has no git, so the freeze check's HEAD side comes from kjudge_head_record.json
#      (each HEAD blob's LF SHA-256, read with read-only git on the build machine). For a path the record says HEAD
#      holds, it returns the bundled file's bytes when their LF SHA-256 equals the record's, and otherwise bytes that
#      match no pin, so the freeze fails and the analysis refuses; for any other path it returns None, as git does
#      for a path not at HEAD. The working-tree side, every pin comparison, the DRAFT check and the module-pin check
#      run as written.
#   3. _finish: appends one [BOOKKEEPING] line to report.txt naming 1 and 2, the record's commit and this file's LF
#      SHA-256, then writes the outputs as before. PATCH is code from this unpinned file running inside the analysis;
#      the module-pin check (CONTRACT 9.2) cannot see it, since it runs from -c, so the report line names its hash.
#
#     uv run --no-project --python 3.13.14 --with numpy==2.4.3 --with scipy==1.17.1 \
#         python -B experiments/kjudge_e1b/kjudge_cpu_task.py
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import kjudge_needs as N  # noqa: E402

EXIT_REFUSED = 7                                    # the analysis uses 0, 1 and 2
MEMINFO = "/proc/meminfo"

PATCH = r'''
import hashlib as _hashlib
import json as _json
from pathlib import Path as _Path

PROBE_LABEL = ("/proc/meminfo: free physical = MemAvailable, free virtual = MemAvailable + SwapFree, standing in for "
               "Windows' free commit charge (Linux's default overcommit enforces no commit limit); thresholds and "
               "waits are the analysis's own")
PORT_LINE = ("run on the AWS CPU runner, Linux (experiments/kjudge_e1b/DEVIATIONS.md section 1): memory read from "
             "/proc/meminfo (free physical = MemAvailable, free virtual = MemAvailable + SwapFree), thresholds "
             "unchanged; the instance has no git, so the freeze check read each file's HEAD side from "
             "experiments/kjudge_e1b/kjudge_head_record.json (LF SHA-256 values read with read-only git at commit "
             "%s) and matched each against the bundled file; this code ran from experiments/kjudge_e1b/"
             "kjudge_cpu_task.py with LF SHA-256 %s, unpinned and outside the module-pin check (CONTRACT 9.2), "
             "which cannot see code run from python -c; the instance's cost is in the CPU runner's launch record, "
             "not here")
MISMATCH = b"kjudge_head_record: the bundled file is not the HEAD blob the record names\n"


def _sha256_lf(b):
    return _hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def meminfo_kb(text, stop):
    """(MemAvailable, MemAvailable + SwapFree) in kB from /proc/meminfo text; stop(msg) on anything unexpected."""
    vals = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemAvailable:", "SwapFree:"):
            if len(parts) != 3 or parts[2] != "kB" or not parts[1].isdigit():
                stop("memory probe: unexpected /proc/meminfo line for %s" % parts[0])
            vals[parts[0][:-1]] = int(parts[1])
    if "MemAvailable" not in vals or "SwapFree" not in vals:
        stop("memory probe: /proc/meminfo has no MemAvailable or no SwapFree line")
    return vals["MemAvailable"], vals["MemAvailable"] + vals["SwapFree"]


def install(A, root, meminfo_path, record_rel, wrapper_sha="unknown"):
    """Patch the imported analyze_kjudge module A (see kjudge_cpu_task.py's header). Returns the record."""
    root = _Path(root)
    rec = _json.loads((root / record_rel).read_text(encoding="ascii"))
    blobs = rec["blobs"]

    def free_memory_kb(run=None):
        try:
            with open(meminfo_path, "r", encoding="ascii") as f:
                text = f.read()
        except OSError as e:
            A.stop("memory probe: %s could not be read (%s)" % (meminfo_path, type(e).__name__))
        return meminfo_kb(text, A.stop)

    orig_wait = A.wait_for_memory

    def wait_for_memory(what, probe=None, sleep=None, step_s=60, max_wait_s=1800):
        out = orig_wait(what, probe, sleep, step_s, max_wait_s)
        out["probe"] = PROBE_LABEL
        return out

    def git_show_head(rel_path, root_=None):
        e = blobs.get(rel_path)
        if not isinstance(e, dict):
            return None
        f = root / rel_path
        b = f.read_bytes() if f.is_file() else None
        if b is None or _sha256_lf(b) != e.get("sha256_lf"):
            return MISMATCH
        return b

    orig_finish = A._finish

    def _finish(result, lines, *args, **kwargs):
        lines.append((A.L_BOOK, PORT_LINE % (str(rec.get("commit"))[:12], wrapper_sha)))
        return orig_finish(result, lines, *args, **kwargs)

    A.free_memory_kb = free_memory_kb
    A.wait_for_memory = wait_for_memory
    A.git_show_head = git_show_head
    A._finish = _finish
    return rec
'''

BOOT = PATCH + r'''
import sys
sys.dont_write_bytecode = True
_root, _mode, _meminfo, _record, _wrapper_sha = sys.argv[1:6]
sys.path[0] = str(_Path(_root) / "experiments" / "kjudge_e1b")    # as when analyze_kjudge.py runs as a script
import analyze_kjudge as A
if _mode == "linux":
    install(A, _root, _meminfo, _record, _wrapper_sha)
raise SystemExit(A.main(sys.argv[6:]))
'''


def say(s):
    print("[kjudge_cpu_task] " + s, flush=True)


def refuse(msg):
    print("[kjudge_cpu_task] REFUSED (exit %d): %s" % (EXIT_REFUSED, msg), file=sys.stderr, flush=True)
    return EXIT_REFUSED


def env_problems(root):
    """[] when this interpreter, numpy and scipy are the versions experiments/e1b_pins.json _env names."""
    want = json.loads((Path(root) / N.PINS_JSON).read_text(encoding="utf-8"))["_env"]
    bad = []
    if platform.python_version() != want["python"]:
        bad.append("Python is %s, not %s" % (platform.python_version(), want["python"]))
    for pkg in ("numpy", "scipy"):
        try:
            got = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            got = None
        if got != want[pkg]:
            bad.append("%s is %s, not %s" % (pkg, got, want[pkg]))
    return bad


def command(plat, root):
    """The child's argv for this platform."""
    args = ["--run-id", N.RUN_ID]
    if plat == "win32":
        return [sys.executable, "-B", str(Path(root) / N.ANALYSIS)] + args
    sha = N.sha256_lf((Path(root) / N.CPU_TASK).read_bytes())
    return [sys.executable, "-B", "-c", BOOT, str(root), "linux", MEMINFO, N.RECORD, sha] + args


def main(argv=None, root=None, plat=None, run=subprocess.run):
    argv = sys.argv[1:] if argv is None else list(argv)
    root = Path(root or ROOT)
    plat = plat or sys.platform
    if argv:
        return refuse("kjudge_cpu_task.py takes no arguments (got %s)" % " ".join(map(repr, argv)))
    if not (plat == "win32" or plat.startswith("linux")):
        return refuse("no memory probe for platform %s" % plat)
    gone = N.missing(root)
    if gone:
        return refuse("inputs missing or in another case (%d):\n  %s" % (len(gone), "\n  ".join(gone[:60])))
    bad = env_problems(root)
    if bad:
        return refuse("environment differs from experiments/e1b_pins.json _env: " + "; ".join(bad))
    if plat != "win32":
        try:
            rec = N.load_record(root)
        except (OSError, ValueError) as e:
            return refuse("%s unreadable (%s)" % (N.RECORD, type(e).__name__))
        bad = N.bundle_problems(rec, root)
        if bad:
            return refuse("the bundle is not HEAD per %s:\n  %s" % (N.RECORD, "\n  ".join(bad[:60])))
        say("HEAD record of commit %s covers %d paths and matches the bundle"
            % (rec["commit"][:12], len(rec["blobs"])))
    say("inputs present (%d entries), Python %s, numpy and scipy as pinned; running analyze_kjudge.py --run-id %s%s"
        % (len(N.needs(root)), platform.python_version(), N.RUN_ID,
           "" if plat == "win32" else " (Linux: memory probe and HEAD record ported, DEVIATIONS.md section 1)"))
    r = run(command(plat, root), cwd=str(root), stdin=subprocess.DEVNULL)
    say("analyze_kjudge.py exited %d" % r.returncode)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
