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
#   * on Linux: kjudge_head_record.json covers every path the freeze check reads at HEAD, every file it says HEAD
#     holds is in the bundle with that LF SHA-256, and this file, kjudge_linux_port.py and kjudge_needs.py equal
#     their pins-added rows in DEVIATIONS.md.
# Then it runs the analysis in a child process and returns its exit code (0 written, 1 refused, 2 stopped at the
# gate; a crash in the child also exits 1, and uv and argparse report their own errors with 2, so read the task log
# and report.txt before calling a 2 a gate stop):
#   * Windows: python -B experiments/kjudge_e1b/analyze_kjudge.py --run-id kjudge_e1b_a2, unchanged;
#   * Linux:   python -B experiments/kjudge_e1b/kjudge_linux_port.py /proc/meminfo <record> --run-id kjudge_e1b_a2,
#              which calls analyze_kjudge.main with the memory probe and the HEAD side of the freeze check replaced.
#              Its header lists every replacement. It and kjudge_needs.py are seen and checked by the analysis's
#              module-pin check (CONTRACT 9.2); this file is not loaded in that process, and is checked by its hash.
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
    return [sys.executable, "-B", str(Path(root) / N.PORT), MEMINFO, N.RECORD] + args


def added_pin_problems(root):
    """[] when the port's files in the bundle equal DEVIATIONS.md's pins-added rows (bundle_problems has compared
    them, and DEVIATIONS.md, with the HEAD record; the freeze check in the child checks both sides again)."""
    root = Path(root)
    rows, bad = N.added_pins((root / N.DEVIATIONS).read_text(encoding="utf-8"))
    pins, untracked = N.pinned(root)
    return bad + N.added_problems(rows, root, lambda p: (root / p).read_bytes() if (root / p).is_file() else None,
                                  set(pins + untracked))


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
        bad = added_pin_problems(root)
        if bad:
            return refuse("the port's files are not the ones DEVIATIONS.md pins:\n  %s" % "\n  ".join(bad))
        say("HEAD record of commit %s covers %d paths and matches the bundle; the port's %d files equal their pins"
            % (rec["commit"][:12], len(rec["blobs"]), len(N.ADDED)))
    say("inputs present (%d entries), Python %s, numpy and scipy as pinned; running analyze_kjudge.py --run-id %s%s"
        % (len(N.needs(root)), platform.python_version(), N.RUN_ID,
           "" if plat == "win32" else " (Linux: memory probe and HEAD record ported, DEVIATIONS.md section 1)"))
    r = run(command(plat, root), cwd=str(root), stdin=subprocess.DEVNULL)
    say("analyze_kjudge.py exited %d" % r.returncode)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
