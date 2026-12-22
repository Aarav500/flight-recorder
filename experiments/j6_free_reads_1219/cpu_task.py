import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# J6 free reads as task "j6reads" (launch cpu4) on the AWS CPU runner (experiments/cpu_runner/README.md). The
# author's "Do everything in aws" (2026-12-19) moved the reads there: the local run waited on this machine's memory
# and was stopped before it read the manifest, so no run file had been read.
#
# What it does, in order:
#   1. checks, in seconds and with no run file opened: every input j6_needs.missing_a() names is present in exact
#      case (the 48 gated-twin files by name only); this interpreter is CPython 3.13.14 and numpy is 2.4.3;
#      DEFINITIONS.sha256 still records the hash and time j6_needs.py pins and DEFINITIONS.md's LF SHA-256 equals
#      it; reads.py's LF SHA-256 equals j6_needs.READS_PY_SHA256_LF. Any failure stops here with exit 7, before
#      reads.py is loaded.
#   2. loads reads.py as a module and, on Linux only, replaces its memory probes in-process (below).
#   3. calls reads.py's own main(), so its checks, refusals (exit 2 to 6), outputs, hashes and memory record are the
#      ones reads.py writes. Its exit code is this task's exit code.
# On Windows step 2 changes nothing: reads.py runs exactly as it does when started as a script.
#
# The Linux port of the memory gate (the only change). reads.py's gate, mem_gate(), reads two Windows probes before
# the start and before each run file: cim_now() (PowerShell Get-CimInstance Win32_OperatingSystem, KB) and
# gmse_now() (ctypes GlobalMemoryStatusEx, bytes). Linux has neither (and its default overcommit enforces no commit
# limit). On Linux both are replaced by one reading of /proc/meminfo (kB):
#     physical = MemAvailable                 cim_now() -> (physical, virtual) in kB
#     virtual  = MemAvailable + SwapFree      gmse_now() -> (physical * 1024, virtual * 1024) in bytes
# The thresholds (3 GiB physical, 3.5 GiB virtual), the 60 s waits up to 30 min, exit 3 when still short and exit 4
# when the probe cannot be read are reads.py's own and unchanged. reads.py's readings keep their Windows field names,
# so on Linux each reading also gets a "probe" field naming /proc/meminfo, and the text table gets closing lines
# (PROBE_LINES) saying the same and that its "USD 0" is reads.py's own spend, not the instance's; nothing else in
# either output changes. No rule, threshold, estimand, input or output path changes.
#
#     uv run --no-project --python 3.13.14 --with numpy==2.4.3 python -B experiments/j6_free_reads_1219/cpu_task.py
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import platform  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import j6_needs  # noqa: E402

EXIT_REFUSED = 7                        # reads.py uses 2 to 6; the runner's own codes are 90 and up
PROBES = ("cim_now", "gmse_now")        # every memory probe reads.py has; mem_gate() is their only caller
MEMINFO = "/proc/meminfo"
PROBE_LABEL = ("linux /proc/meminfo, not Windows (cpu_task.py): cim_free_phys_kb = MemAvailable, "
               "cim_free_virtual_kb = MemAvailable + SwapFree, in kB; avail_phys_gib and avail_commit_gib are the "
               "same two values in GiB")
PROBE_LINES = (
    "LINUX RUN (cpu_task.py, the AWS CPU runner's wrapper). Every memory reading above is /proc/meminfo, not a",
    "  Windows probe; the fields keep reads.py's names: cim_free_phys_kb and avail_phys_gib = MemAvailable;",
    "  cim_free_virtual_kb and avail_commit_gib = MemAvailable + SwapFree. Thresholds, waits and refusals are",
    "  reads.py's own. USD 0 above is reads.py's own spend (no network); the instance's cost is in the runner's",
    "  launch record (runs/cpu/<launch_id>/launch.json).")


def say(s):
    print("[j6 cpu_task] " + s, flush=True)


def refuse(problems):
    sys.stderr.write("[j6 cpu_task] REFUSED (exit %d), before reads.py was loaded:\n  %s\n" % (
        EXIT_REFUSED, "\n  ".join(problems)))
    sys.stderr.flush()
    return EXIT_REFUSED


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def hash_problem(root, rel, want):
    """None when rel's bytes have the LF SHA-256 `want`, else why not (a CRLF copy of the right text is named as
    such: reads.py refuses CR bytes in itself and in DEFINITIONS.md)."""
    b = (Path(root) / rel).read_bytes()
    got = sha256_bytes(b)
    if got == want:
        return None
    if sha256_bytes(b.replace(b"\r\n", b"\n")) == want:
        return "%s has CRLF line endings; reads.py needs the LF bytes (SHA-256 %s)" % (rel, want)
    return "%s has SHA-256 %s, not the pinned %s" % (rel, got, want)


def definitions_problems(root):
    """[] when DEFINITIONS.sha256 records the pinned hash and time and DEFINITIONS.md has that hash."""
    bad = []
    lines = (Path(root) / j6_needs.DEFINITIONS_SHA).read_bytes().decode("ascii", "replace").split("\n")
    said = lines[0].strip() if lines else ""
    utc = lines[1].strip() if len(lines) > 1 else ""
    if said != j6_needs.DEFINITIONS_SHA256_LF or utc != j6_needs.DEFINITIONS_UTC:
        bad.append("%s records %r at %r, not %s at %s" % (j6_needs.DEFINITIONS_SHA, said, utc,
                                                          j6_needs.DEFINITIONS_SHA256_LF, j6_needs.DEFINITIONS_UTC))
    why = hash_problem(root, j6_needs.DEFINITIONS, j6_needs.DEFINITIONS_SHA256_LF)
    if why:
        bad.append(why)
    return bad


def env_problems(python_version=None, numpy_version=None):
    """[] when the interpreter and numpy are the pinned versions (j6_needs.TASK_PYTHON, NUMPY_VERSION)."""
    pv = platform.python_version() if python_version is None else python_version
    if numpy_version is None:
        try:
            numpy_version = metadata.version("numpy")
        except metadata.PackageNotFoundError:
            numpy_version = "absent"
    bad = []
    if pv != j6_needs.TASK_PYTHON:
        bad.append("Python is %s, not %s" % (pv, j6_needs.TASK_PYTHON))
    if numpy_version != j6_needs.NUMPY_VERSION:
        bad.append("numpy is %s, not %s" % (numpy_version, j6_needs.NUMPY_VERSION))
    return bad


def check(root=None, python_version=None, numpy_version=None):
    """Every problem step 1 finds, [] when none. Missing inputs stop the list early (nothing to hash)."""
    root = Path(root) if root else ROOT
    gone = j6_needs.missing_a(root)
    if gone:
        return ["input missing: " + g for g in gone]
    bad = env_problems(python_version, numpy_version) + definitions_problems(root)
    why = hash_problem(root, j6_needs.READS_PY, j6_needs.READS_PY_SHA256_LF)
    if why:
        bad.append(why)
    return bad


def linux_meminfo_kb(path=MEMINFO):
    """(physical_kb, virtual_kb) = (MemAvailable, MemAvailable + SwapFree) from /proc/meminfo. KeyError when either
    line is absent, ValueError when a value is not an integer in kB, OSError when the file cannot be read."""
    vals = {}
    with open(path, encoding="ascii") as f:
        for line in f:
            key, sep, rest = line.partition(":")
            parts = rest.split()
            if sep and parts and key.strip() in ("MemAvailable", "SwapFree"):
                if len(parts) != 2 or parts[1] != "kB":
                    raise ValueError("%s is not given in kB" % key.strip())
                vals[key.strip()] = int(parts[0])
    phys = vals["MemAvailable"]
    return phys, phys + vals["SwapFree"]


def patch_linux(mod, meminfo=MEMINFO):
    """Replace reads.py's memory probes in `mod` with the /proc/meminfo reading, tag each reading the gate keeps with
    PROBE_LABEL, and add PROBE_LINES to the text table. Changes nothing else in the module."""
    for name in PROBES + ("mem_gate", "table", "die", "MEM"):
        if not hasattr(mod, name):
            raise RuntimeError("reads.py has no %s; the memory port does not fit it" % name)

    def read():
        try:
            return linux_meminfo_kb(meminfo)
        except (OSError, ValueError, KeyError, UnicodeDecodeError) as e:
            mod.die(4, "%s could not be read: %s" % (MEMINFO, type(e).__name__))

    def cim_now():
        phys_kb, virt_kb = read()
        return phys_kb, virt_kb

    def gmse_now():
        phys_kb, virt_kb = read()
        return phys_kb * 1024, virt_kb * 1024

    gate = mod.mem_gate
    table = mod.table

    def mem_gate(label):
        n = len(mod.MEM["readings"])
        gate(label)
        for reading in mod.MEM["readings"][n:]:
            reading["probe"] = PROBE_LABEL

    def table_with_probe(out):
        return table(out) + "\n".join(PROBE_LINES) + "\n"

    mod.cim_now, mod.gmse_now, mod.mem_gate, mod.table = cim_now, gmse_now, mem_gate, table_with_probe


def prepare(mod, plat, meminfo=MEMINFO):
    """Linux: patch_linux(mod). Windows: nothing at all. -> True when the module was patched."""
    if plat.startswith("linux"):
        patch_linux(mod, meminfo)
        return True
    return False


def load_reads(root=None):
    """reads.py as a module (its main() is not run). Loading imports numpy and flightrecorder.repro; no file is read
    beyond those modules."""
    root = Path(root) if root else ROOT
    spec = importlib.util.spec_from_file_location("j6_reads", str(root / j6_needs.READS_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=(), platform_name=None, meminfo=MEMINFO):
    """-> exit code. argv must be empty. platform_name and meminfo are for tests only (default: this machine)."""
    if list(argv):
        return refuse(["arguments %s; usage: cpu_task.py (no arguments)" % " ".join(map(repr, argv))])
    plat = sys.platform if platform_name is None else platform_name
    linux = plat.startswith("linux")
    if not linux and plat != "win32":
        return refuse(["platform %s: reads.py's memory gate runs on Windows, and this port on Linux only" % plat])
    problems = check(ROOT)
    if problems:
        return refuse(problems)
    say("inputs present (%d entries, %d gated-twin files by name); Python %s, numpy %s; DEFINITIONS.md and "
        "reads.py as pinned" % (len(j6_needs.needs_a()), j6_needs.N_PER_TASK * len(j6_needs.TASKS),
                                platform.python_version(), metadata.version("numpy")))
    mod = load_reads(ROOT)
    if prepare(mod, plat, meminfo):
        say("Linux: memory probes %s replaced in-process by %s (physical = MemAvailable, virtual = MemAvailable + "
            "SwapFree); thresholds, waits and refusals unchanged" % (", ".join(PROBES), MEMINFO))
    else:
        say("Windows: reads.py runs unchanged")
    say("start reads.py main()")
    try:
        rc = mod.main()
    except SystemExit as e:
        say("reads.py stopped with exit %s" % (e.code,))
        raise
    say("reads.py main() returned %s" % (rc,))
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
