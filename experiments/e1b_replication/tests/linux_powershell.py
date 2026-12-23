"""Stands in for `powershell` on a machine that has none, for one question: the free memory that the registered gate
and the analysis ask Windows for. It answers with this machine's own numbers from /proc/meminfo, in KB, so their
memory floors still hold there. Any other question fails, as a missing program would. conftest.py puts it on PATH, in
tests only. ASCII only."""
import sys


def answer(args, meminfo):
    """'<physical> <virtual>' in KB, or None when args isn't that question."""
    if len(args) != 3 or args[:2] != ["-NoProfile", "-Command"]:
        return None
    if "$o.FreePhysicalMemory" not in args[2] or "$o.FreeVirtualMemory" not in args[2]:
        return None
    kb = {k: int(v.split()[0]) for k, v in (ln.split(":") for ln in meminfo.splitlines() if ln.strip())}
    return "%d %d" % (kb["MemAvailable"], kb["MemAvailable"] + kb.get("SwapFree", 0))


if __name__ == "__main__":
    with open("/proc/meminfo", encoding="ascii") as f:
        said = answer(sys.argv[1:], f.read())
    if said is None:
        raise SystemExit(1)
    print(said)
