import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# THIS IS NOT POWERSHELL. C16's memory check (c16_run.py, memory_gb) asks PowerShell for Windows' free memory and has
# no Linux branch, unlike C7's and C15's. phaseb_task.py puts a program named "powershell" that runs this file first
# on PATH. It answers that one command and nothing else, with /proc/meminfo's numbers in the same JSON and unit (kB):
#
#   FreePhysicalMemory  MemAvailable
#   FreeVirtualMemory   MemAvailable + SwapFree, or CommitLimit - Committed_AS when vm.overcommit_memory is 2
#                       (experiments/c7_completion_monitors/c7_common.py, linux_memory_gb, uses the same two)
#
# C16's thresholds, waits and stop are its own and unchanged. A failed read prints nothing and exits 1, which C16
# reads as no free memory, so it waits and then stops.
#
#     python -I -B standin_powershell.py <settings.json> <powershell's arguments>   settings: {"log"[, "meminfo",
#                                                                                   "overcommit"]}
import json  # noqa: E402

ASKED = ["-NoProfile", "-NonInteractive", "-Command",
         "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
         "ConvertTo-Json -Compress"]


def free_kb(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """(free physical kB, free virtual kB)."""
    vals = {}
    with open(meminfo, encoding="ascii") as f:
        for ln in f:
            k, _, rest = ln.partition(":")
            if rest.split():
                vals[k.strip()] = int(rest.split()[0])
    with open(overcommit, encoding="ascii") as f:
        mode = f.read().strip()
    phys = vals["MemAvailable"]
    virt = vals["CommitLimit"] - vals["Committed_AS"] if mode == "2" else phys + vals.get("SwapFree", 0)
    return phys, max(virt, 0)


def main(argv):
    with open(argv[0], encoding="utf-8") as f:
        conf = json.load(f)
    out = why = None
    if argv[1:] != ASKED:
        why = "not the command this stand-in answers"
    else:
        try:
            p, v = free_kb(**{k: conf[k] for k in ("meminfo", "overcommit") if k in conf})
            out = json.dumps({"FreePhysicalMemory": p, "FreeVirtualMemory": v}, separators=(",", ":"))
        except (OSError, ValueError, KeyError) as e:
            why = "free memory is unreadable (%s)" % type(e).__name__
    with open(conf["log"], "a", encoding="ascii", newline="\n") as f:
        f.write(json.dumps({"program": "powershell", "asked": "free memory" if out else argv[1:],
                            "refused": why}) + "\n")
    if why:
        print("powershell stand-in (experiments/c13_c17_port/standin_powershell.py): %s" % why, file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
