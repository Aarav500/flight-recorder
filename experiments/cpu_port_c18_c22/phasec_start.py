import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# What the CPU runner starts for each task of launch phasec: it compares the port's files, phasec_task.py and the
# reused ones of launch phaseb among them, with their ADD rows in PORT_NOTES.md, and starts phasec_task.py only when
# all of them match (exit 7 otherwise). So the wrapper never vouches for itself. This file has a row too; the
# launcher's own code compares every row before the bundle is made (launch_phasec_aws.py, PINS_ADDED), and the runner
# compares every bundled file with the manifest. It imports nothing of the port, for the same reason.
#
#     python -B experiments/cpu_port_c18_c22/phasec_start.py <c19 | c18 | c20 | c21 | c22>
import hashlib  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FOLDER = "experiments/cpu_port_c18_c22"
FILES = tuple("%s/%s" % (FOLDER, n) for n in ("phasec_start.py", "phasec_task.py", "phasec_needs.py",
                                              "phasec_trial.py")) + tuple(
    "experiments/c13_c17_port/" + n for n in ("phaseb_task.py", "phaseb_needs.py", "standin_git.py",
                                              "standin_powershell.py"))
EXIT_REFUSED = 7                                    # the frozen scripts use 0, 1 and 2


def problems(root=ROOT):
    """[] when PORT_NOTES.md has exactly one ADD row for each of FILES and each file equals its row (CRLF as LF)."""
    root = Path(root)
    try:
        text = (root / FOLDER / "PORT_NOTES.md").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    except (OSError, ValueError) as e:
        return ["PORT_NOTES.md is unreadable (%s)" % type(e).__name__]
    rows = re.findall(r"^ADD (\S+) ([0-9a-f]{64}) ", text, re.M)
    if sorted(p for p, _ in rows) != sorted(FILES):
        return ["PORT_NOTES.md does not pin exactly the port's %d files once each" % len(FILES)]
    bad = []
    for p, sha in rows:
        f = root / p
        if not f.is_file() or hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != sha:
            bad.append("%s is not the file its row in PORT_NOTES.md pins" % p)
    return bad


def main(argv):
    bad = problems()
    if bad:
        print("[phasec_start] REFUSED (exit %d): %s" % (EXIT_REFUSED, "; ".join(bad)), file=sys.stderr, flush=True)
        return EXIT_REFUSED
    print("[phasec_start] the port's %d files equal their pins; starting phasec_task.py" % len(FILES), flush=True)
    # the runner's SIGTERM reaches the wrapper too, which then writes its record: wait for it (a handler, not SIG_IGN,
    # because the wrapper would inherit that)
    signal.signal(signal.SIGTERM, lambda _sig, _frame: None)
    return subprocess.run([sys.executable, "-B", str(ROOT / FOLDER / "phasec_task.py")] + argv,
                          stdin=subprocess.DEVNULL).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
