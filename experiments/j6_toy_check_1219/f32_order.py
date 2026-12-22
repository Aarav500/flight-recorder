import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Post hoc check D2 for C1c (README.md, Deviations). DESIGN CHECK: not a registered test and not E1b evidence.

C1c's residual comes from TRL's float32 group mean of equal rewards. This shows it depends on the order in which the
rewards are added. Part 1: on a group of 8 equal float32 rewards, CPU torch's nanmean (the call at TRL 1.14.2
grpo_trainer.py:2831) against a plain left-to-right float32 sum and a pairwise one. Part 2: for m equal accepted
rewards on a capped step (8 - m rewards NaN), whether every, some or no summation order (every binary tree of float32
additions) gives the reward back exactly as the mean. No model, no run data, nothing from TRL's code but the call.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j6_toy_check_1219/f32_order.py

Waits for the same memory as toy.py before it loads torch. Writes out/f32_order.txt.
"""
import ctypes  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
MEM_PHYS_KB = int(1.2 * 1024 * 1024)
MEM_COMMIT_KB = 2 * 1024 * 1024
F32 = np.float32
ACCEPTED = {"T1": [0.90, 0.60, 0.30], "T2": [0.70, 0.85, 0.40, 0.60]}   # CRITERIA.md: rewards of texts with g = 1
OTHER = [0.95, 0.80, 0.10, 0.05, 0.55, 0.35, 0.75, 0.65, 0.50, 0.45, 0.0, 1.0]
SCAN_SEED = 12345
SCAN_N = 3000


def memory_ok():
    if os.name != "nt":
        return True, None, None

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    phys, commit = ms.ullAvailPhys // 1024, ms.ullAvailPageFile // 1024
    return phys >= MEM_PHYS_KB and commit >= MEM_COMMIT_KB, phys, commit


def seq_sum(x, m):
    s = F32(x)
    for _ in range(m - 1):
        s = F32(s + F32(x))
    return s


def pairwise_sum(x, m):
    vals = [F32(x)] * m
    while len(vals) > 1:
        nxt = [F32(vals[i] + vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def every_order_sum(x, m):
    """Every float32 value a binary tree of additions of m copies of x can give."""
    sums = {1: {F32(x)}}
    for n in range(2, m + 1):
        out = set()
        for k in range(1, n):
            for a in sums[k]:
                for b in sums[n - k]:
                    out.add(F32(a + b))
        sums[n] = out
    return sums[m]


def order_class(x, m):
    xx = F32(x)
    ok = [F32(s / F32(m)) == xx for s in every_order_sum(x, m)]
    return "every" if all(ok) else ("some" if any(ok) else "none")


def main():
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("f32_order.py, post hoc check D2 for C1c. DESIGN CHECK: not a registered test and not E1b evidence.")
    for i in range(31):
        ok, phys, commit = memory_ok()
        if ok:
            log("memory: physical %s KB, commit %s KB, ok" % (phys, commit))
            break
        log("memory short: physical %s KB, commit %s KB; waiting 60 s (%d/30)" % (phys, commit, i + 1))
        if i == 30:
            log("STOP: memory stayed short for 30 min; nothing ran")
            return 3
        time.sleep(60)
    import torch  # noqa: E402  loaded only after the memory gate
    torch.set_num_threads(1)
    log("python %s, numpy %s, torch %s" % (platform.python_version(), np.__version__, torch.__version__))
    log("")
    log("Part 1. 8 equal float32 rewards x: group mean minus x, by CPU torch nanmean, left-to-right, pairwise")
    agree = True
    for x in ACCEPTED["T1"] + ACCEPTED["T2"][:3] + OTHER:
        r = torch.full((1, 8), x, dtype=torch.float32)
        d_torch = float(torch.nanmean(r, dim=1)[0]) - float(F32(x))
        d_seq = float(F32(seq_sum(x, 8) / F32(8))) - float(F32(x))
        d_pair = float(F32(pairwise_sum(x, 8) / F32(8))) - float(F32(x))
        agree = agree and d_torch == d_seq
        log("  x %.2f: torch %+.3e, left-to-right %+.3e, pairwise %+.3e" % (x, d_torch, d_seq, d_pair))
    log("  CPU torch equals the left-to-right sum at every x: %s" % agree)
    log("")
    log("Part 2. m equal accepted rewards: does every, some or no summation order give the mean exactly?")
    for x in ACCEPTED["T1"] + ACCEPTED["T2"][:3]:
        log("  x %.2f: %s" % (x, ", ".join("m %d %s" % (m, order_class(x, m)) for m in range(2, 9))))
    xs = [F32(v) for v in np.random.default_rng(SCAN_SEED).uniform(0.0, 1.0, SCAN_N)]
    xs += [F32(k / 100.0) for k in range(101)]
    log("  scan of %d float32 values (%d uniform on [0, 1] from seed %d, plus 0.00 to 1.00 by 0.01):" % (
        len(xs), SCAN_N, SCAN_SEED))
    for m in range(2, 9):
        c = {"every": 0, "some": 0, "none": 0}
        for x in xs:
            c[order_class(x, m)] += 1
        log("    m %d: every order exact %d, some orders %d, no order %d" % (m, c["every"], c["some"], c["none"]))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "f32_order.txt"), "wb") as fh:
        fh.write(("\n".join(lines) + "\n").encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
