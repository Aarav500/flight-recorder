import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C24's analysis on Linux: runs the frozen analyze_kjudge.py's own main() with the few functions that need Windows or
# git replaced in memory (DEVIATIONS.md section 1). kjudge_cpu_task.py starts it as a script on the AWS CPU runner:
#
#     python -B experiments/kjudge_e1b/kjudge_linux_port.py <meminfo path> <HEAD record> --run-id kjudge_e1b_a2
#
# Visible to the freeze guard, on purpose. This file is the process's __main__ and kjudge_needs.py is an ordinary
# import, so both have a file and the analysis's module-pin check (CONTRACT 9.2) sees both. PRESPEC.md's pin blocks
# are frozen and cannot name them, and a pins-deviation row (CONTRACT 9.3) can change a pin but not add one. So
# DEVIATIONS.md has a "pins-added" block with the LF SHA-256 of each file the port adds (kjudge_needs.ADDED), and
# install() makes the freeze check stricter by those files: each must equal its row in the bundle and at HEAD, or the
# analysis refuses.
#
# What install() replaces. Everything else in analyze_kjudge.py runs as written.
#   1. free_memory_kb: /proc/meminfo, free physical = MemAvailable, free virtual = MemAvailable + SwapFree, standing
#      in for Windows' free commit charge (Linux's default overcommit enforces no commit limit). Thresholds (3 GiB,
#      3.5 GiB), the 60 s waits up to 30 min and the refusal are the analysis's own. wait_for_memory is wrapped only
#      to add a "probe" field naming this source to each memory record.
#   2. git_show_head: the instance has no git, so the freeze check's HEAD side comes from kjudge_head_record.json
#      (each HEAD blob's LF SHA-256, read with read-only git on the build machine; the launcher refuses to launch when
#      it is not what HEAD holds). For a path the record says HEAD holds, it returns the bundled file's bytes when
#      their LF SHA-256 equals the record's, and otherwise bytes that match no pin, so the freeze fails; for any other
#      path it returns None, as git does for a path not at HEAD.
#   3. freeze_problems: the analysis's own result, plus every problem with the pins-added rows. It can only add
#      reasons to refuse.
#   4. pinned_paths: the analysis's own set, plus the files the pins-added rows name. module_pin_problems itself is
#      untouched, so any other repository module still makes the analysis refuse.
#   5. _finish: appends one [BOOKKEEPING] line to report.txt naming all this, then writes the outputs as before.
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import kjudge_needs as N  # noqa: E402

PROBE_LABEL = ("/proc/meminfo: free physical = MemAvailable, free virtual = MemAvailable + SwapFree, standing in for "
               "Windows' free commit charge (Linux's default overcommit enforces no commit limit); thresholds and "
               "waits are the analysis's own")
PORT_LINE = ("run on the AWS CPU runner, Linux (experiments/kjudge_e1b/DEVIATIONS.md section 1): memory read from "
             "/proc/meminfo (free physical = MemAvailable, free virtual = MemAvailable + SwapFree), thresholds "
             "unchanged; the instance has no git, so the freeze check read each file's HEAD side from "
             "experiments/kjudge_e1b/kjudge_head_record.json (LF SHA-256 values read with read-only git at commit "
             "%s; the record's own LF SHA-256 %s) and matched each against the bundled file; the port's files are "
             "pinned by DEVIATIONS.md's pins-added rows and were checked by this run's freeze and module-pin checks: "
             "%s; the instance's cost is in the CPU runner's launch record, not here")
MISMATCH = b"kjudge_head_record: the bundled file is not the HEAD blob the record names\n"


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


def install(A, root, meminfo_path, record_rel):
    """Patch the imported analyze_kjudge module A as the header says. Returns the record."""
    root = Path(root)
    rec_b = (root / record_rel).read_bytes()
    rec = json.loads(rec_b.decode("ascii"))
    blobs = rec["blobs"]
    orig_wait, orig_freeze, orig_pinned, orig_finish = (A.wait_for_memory, A.freeze_problems, A.pinned_paths,
                                                        A._finish)

    def free_memory_kb(run=None):
        try:
            with open(meminfo_path, "r", encoding="ascii") as f:
                text = f.read()
        except OSError as e:
            A.stop("memory probe: %s could not be read (%s)" % (meminfo_path, type(e).__name__))
        return meminfo_kb(text, A.stop)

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
        if b is None or N.sha256_lf(b) != e.get("sha256_lf"):
            return MISMATCH
        return b

    def added(root_, git_show=None):
        """The pins-added rows of DEVIATIONS.md as committed at HEAD, where the frozen code reads its own rows."""
        dev = (git_show or A.git_show_head)(N.DEVIATIONS)
        return N.added_pins(dev.decode("utf-8") if dev is not None else "")

    def freeze_problems(root_=A.ROOT, git_show=None):
        show = git_show or A.git_show_head
        rows, bad = added(root_, show)
        return orig_freeze(root_, git_show) + bad + N.added_problems(rows, root_, show, orig_pinned(root_))

    def pinned_paths(root_=A.ROOT):
        return orig_pinned(root_) | set(added(root_)[0])

    def _finish(result, lines, *args, **kwargs):
        files = ", ".join("%s %s" % (p.rsplit("/", 1)[1], N.sha256_lf((root / p).read_bytes())) for p in N.ADDED)
        lines.append((A.L_BOOK, PORT_LINE % (rec.get("commit"), N.sha256_lf(rec_b), files)))
        return orig_finish(result, lines, *args, **kwargs)

    A.free_memory_kb, A.wait_for_memory, A.git_show_head = free_memory_kb, wait_for_memory, git_show_head
    A.freeze_problems, A.pinned_paths, A._finish = freeze_problems, pinned_paths, _finish
    return rec


def main(argv):
    if len(argv) < 2:
        print("[kjudge_linux_port] REFUSED: give the meminfo path and the HEAD record", file=sys.stderr)
        return 7
    import analyze_kjudge as A
    install(A, A.ROOT, argv[0], argv[1])
    return A.main(argv[2:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
