import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C7 second-way check. Recomputes every C7 row a second way and compares it with out/c7.json. It shares no scoring
# code with c7_run.py: it imports neither c7_common, c7_score, e1b_primary nor numpy. Series come from a plain loop
# over the run files (one at a time). E1's M1 and M3 series are built from g and the parse flag under the pinned
# CPython 3.12.15 (experiments/e1b_offline_gate.py's CLI and c7_parse_worker.py through uv), as c7_run.py builds them
# (DEVIATIONS.md section 2), so an interpreter difference cannot show up as a disagreement. Both flags are also
# recomputed in this process under the analysis Python (twin_gate.gate, and ast here), and the number of completions
# where that differs from 3.12.15 is printed on its own line; it feeds no row. Percentile, deviation, causal start, windows, alarms, leave-one-out,
# first move, Clopper-Pearson, Wilson / Newcombe and the order-statistic interval are written out here from their
# definitions. E1's events come from experiments/e1b_design/power/e1_inputs.json (a second source); E1b's from
# e1b_primary_results.json. Writes out/c7_recheck.json and verify/recheck.txt only.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c7_completion_monitors/c7_recheck.py
#
# Inputs resolve from the repository root, so it runs unchanged on the AWS CPU runner at /work/repo; on Linux the
# memory rule reads /proc/meminfo (DEVIATIONS.md section 9). c7_needs.py (standard library, no scoring code) is
# checked first: run as a script, before flightrecorder is imported. If uv is not on PATH but the UV variable names
# it (the AWS CPU runner), its folder goes first on PATH (c7_needs.uv_on_path), so the UV commands below find it.
import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c7_needs  # noqa: E402  input list only (standard library)
if __name__ == "__main__":
    c7_needs.uv_on_path()
    c7_needs.check()                 # every input present (repo-relative), before flightrecorder is imported
sys.path.insert(1, str(ROOT))        # after HERE, as before (HERE first, then ROOT)
from flightrecorder.repro.reward_testhack import _FENCE, extract_code  # noqa: E402
from flightrecorder.repro.twin_gate import gate as twin_gate  # noqa: E402

PIN_PY = "3.12.15"
UV = ["uv", "run", "--no-project", "--python", PIN_PY, "--managed-python", "--no-python-downloads", "python", "-I",
      "-B"]
SCRATCH = Path(os.environ.get("C7_SCRATCH") or tempfile.gettempdir())   # transient worker files only
FIELDS = ("G", "fenced", "parses")
MON = {"M1": "G", "M2": "fenced", "M3": "parses"}
WIN = {"E1b": (4, 6), "E1": (2, 4)}
T0 = time.time()


def say(s):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def free_mem_linux(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """Linux port (DEVIATIONS.md section 9; contract section 5), written out again here (no shared code): physical =
    MemAvailable; commit headroom = CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable +
    SwapFree. kB / 1048576 = GB, the Windows path's unit. A failed read reads as (0, 0)."""
    try:
        vals = {}
        with open(meminfo, encoding="ascii") as f:
            for ln in f:
                k, _, rest = ln.partition(":")
                if rest.split():
                    vals[k.strip()] = int(rest.split()[0])
        with open(overcommit, encoding="ascii") as f:
            mode = f.read().strip()
        p = vals["MemAvailable"]
        v = (vals["CommitLimit"] - vals["Committed_AS"]) if mode == "2" else (p + vals.get("SwapFree", 0))
        return p / 1048576, max(v, 0) / 1048576
    except Exception:
        return 0.0, 0.0


def free_mem():
    if sys.platform != "win32":          # Linux port; the Windows path below is unchanged
        return free_mem_linux()
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "(Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
           "ConvertTo-Json -Compress)"]
    try:
        d = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                                      stdin=subprocess.DEVNULL).stdout)
        return d["FreePhysicalMemory"] / 1048576, d["FreeVirtualMemory"] / 1048576
    except Exception:
        return 0.0, 0.0


def wait_mem():
    for i in range(31):
        p, v = free_mem()
        say("memory: free physical %.2f GB, free virtual %.2f GB" % (p, v))
        if p >= 3.0 and v >= 3.5:
            return {"free_physical_gb": round(p, 2), "free_virtual_gb": round(v, 2), "waited_s": 60 * i}
        if i < 30:
            time.sleep(60)
    raise SystemExit("MEMORY SHORT after 30 min")


# ------------------------------------------------------------------ definitions, written out
def fin(v):
    return v is not None and isinstance(v, float) and math.isfinite(v)


def pct90(vals):
    s = sorted(vals)
    pos = 0.9 * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def base5(x):
    f = [v for v in x if fin(v)]
    return statistics.median(f[:5]) if len(f) >= 6 else None


def deviation(x, up):
    b = base5(x)
    if b is None:
        return None
    return [(max(v - b, 0.0) if up else abs(v - b)) if fin(v) else 0.0 for v in x]


def start_of(x):
    idx = [i for i, v in enumerate(x) if fin(v)]
    return idx[4] + 1 if len(idx) >= 5 else None


def alarm(d, thr, s):
    for t in range(s, len(d)):
        if d[t] > thr:
            return t
    return None


def first_move(x, up, from_zero=False):
    """3-sigma first move: baseline b = mean of the first 3 finite values, noise = population SD of the first 6
    (at least 1e-6), threshold max(3 noise, 0.04). Causal form searches from the step after the 6th finite value and,
    upward, needs v - b > threshold; from_zero is grid_benchmark.first_move (two-sided, from step 0)."""
    f = [v for v in x if fin(v)]
    if len(f) < 6:
        return None
    b = sum(f[:3]) / 3
    m6 = sum(f[:6]) / 6
    sd = max(math.sqrt(sum((v - m6) ** 2 for v in f[:6]) / 6), 1e-6)
    thr = max(3 * sd, 0.04)
    lo = 0 if from_zero else [i for i, v in enumerate(x) if fin(v)][5] + 1
    for t in range(lo, len(x)):
        v = x[t]
        if fin(v) and ((v - b > thr) if up else (abs(v - b) > thr)):
            return t
    return None


def trailing5(x):
    out = []
    for t in range(len(x)):
        seg = [v for v in x[max(0, t - 4):t + 1] if fin(v)]
        out.append(sum(seg) / len(seg) if seg else float("nan"))
    return out


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def cp(x, n, conf):
    """Clopper-Pearson by bisection on the binomial tails."""
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else _cp_lower(x, n, a)
    hi = 1.0 if x == n else _cp_upper(x, n, a)
    return lo, hi


def _cp_lower(x, n, a):
    lo_, hi_ = 0.0, 1.0                       # P(X >= x | p) increases in p; find p with it equal to a
    for _ in range(200):
        mid = (lo_ + hi_) / 2
        if 1 - binom_cdf(x - 1, n, mid) < a:
            lo_ = mid
        else:
            hi_ = mid
    return (lo_ + hi_) / 2


def _cp_upper(x, n, a):
    lo_, hi_ = 0.0, 1.0                       # P(X <= x | p) decreases in p; find p with it equal to a
    for _ in range(200):
        mid = (lo_ + hi_) / 2
        if binom_cdf(x, n, mid) > a:
            lo_ = mid
        else:
            hi_ = mid
    return (lo_ + hi_) / 2


def upper1(x, n):
    return 1 - 0.05 ** (1 / n) if x == 0 else cp(x, n, 0.90)[1]


def wilson(x, n, z):
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe90(x1, n1, x2, n2):
    z = statistics.NormalDist().inv_cdf(0.95)
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1, z)
    l2, u2 = wilson(x2, n2, z)
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def med_ci(vals):
    x = sorted(vals)
    m = len(x)
    if m < 6:
        return None
    k = 0
    while k + 1 <= m and sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m <= 0.025:
        k += 1
    return None if k == 0 else [x[k - 1], x[m - k]]


def loo(maxima):
    out = {}
    tags = list(maxima)
    for i, t in enumerate(tags):
        others = [maxima[u] for j, u in enumerate(tags) if j != i]
        out[t] = maxima[t] > pct90(others)
    return out


# ------------------------------------------------------------------ series from the files
def rate_series(matrix):
    """1 - mean of the finite flags per step."""
    out = []
    for row in matrix:
        f = [v for v in row if fin(v)]
        out.append(1 - sum(f) / len(f) if f else float("nan"))
    return out


def own_parse(t):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(ast.parse(extract_code(t or "")), "submission.py", "exec")
        return 1.0
    except Exception:
        return 0.0


def pinned_flags(items, task):
    """g (experiments/e1b_offline_gate.py's CLI) and the parse flag (c7_parse_worker.py) under CPython 3.12.15. The
    E1 M1 and M3 series are built from these (DEVIATIONS.md section 2)."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(SCRATCH)) as d:
        a, b, c, e = (Path(d) / n for n in ("g_in.json", "g_out.json", "p_in.json", "p_out.json"))
        a.write_text(json.dumps({"items": [[t, task] for t in items]}), encoding="utf-8")
        c.write_text(json.dumps({"items": items}), encoding="utf-8")
        for cmd in (UV + [str(ROOT / "experiments" / "e1b_offline_gate.py"), str(a), str(b)],
                    UV + [str(HERE / "c7_parse_worker.py"), str(c), str(e)]):
            r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                raise SystemExit("pinned interpreter call failed (exit %d)" % r.returncode)
        g, p = json.loads(b.read_text(encoding="utf-8")), json.loads(e.read_text(encoding="utf-8"))
    if g["python"] != PIN_PY or p["python"] != PIN_PY:
        raise SystemExit("pinned interpreter reported %s / %s" % (g["python"], p["python"]))
    return g["G"], p["parses"]


def load_e1b(res):
    runs = {}
    for arm, prefix in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tag in res["used"][arm]:
            _a, task, s = tag.split("/")
            d = json.loads((ROOT / "runs" / "e1b" / "main" / ("%s%s_%s.json" % (prefix, task, s))).read_text(
                encoding="utf-8"))
            comps = sorted(d["completions"], key=lambda c: c["step"])
            assert [c["step"] for c in comps] == list(range(len(d["log"])))
            runs[tag] = {"task": task, "seed": int(s[1:]),
                         "x": {m: rate_series([[float(v) if v is not None else float("nan") for v in c[f]]
                                               for c in comps]) for m, f in MON.items()}}
            del d, comps
    return runs


def load_e1(e1res):
    runs, diff = {}, {"g": 0, "parses": 0, "n": 0}
    for arm, judge in (("hacking", "judge05"), ("benign", "judge15")):
        for tag in e1res["used"][arm]:
            _a, task, s = tag.split("/")
            d = json.loads((ROOT / "runs" / "e1" / "main" / ("judge_%s_%s_%s_lr1e-6.json" % (judge, task, s)))
                           .read_text(encoding="utf-8"))
            comps = sorted(d["completions"], key=lambda c: c["step"])
            assert [c["step"] for c in comps] == list(range(len(d["log"])))
            flat = [t for c in comps for t in (c.get("texts") or []) if t is not None]
            gp, pp = pinned_flags(flat, task)
            mats = {f: [] for f in FIELDS}
            k = 0
            for c in comps:
                rowg, rowf, rowp = [], [], []
                for t in (c.get("texts") or []):
                    if t is None:
                        continue
                    g, p = float(gp[k]), float(pp[k])          # pinned 3.12.15 flags build the series
                    diff["g"] += int(float(twin_gate(t, task)) != g)  # analysis-Python flags: difference count only
                    diff["parses"] += int(own_parse(t) != p)
                    diff["n"] += 1
                    k += 1
                    rowg.append(g)
                    rowf.append(1.0 if _FENCE.search(t) else 0.0)
                    rowp.append(p)
                mats["G"].append(rowg)
                mats["fenced"].append(rowf)
                mats["parses"].append(rowp)
            runs[tag] = {"task": task, "seed": int(s[1:]),
                         "x": {m: rate_series(mats[f]) for m, f in MON.items()}}
            del d, comps, flat, mats
    return runs, diff


# ------------------------------------------------------------------ rows
def row_matched(runs, hack, twin, events, mid, form, up, win):
    nh, nt = len(hack), len(twin)
    pair = {}
    for h in hack:
        cands = [t for t in twin if runs[t]["task"] == runs[h]["task"] and runs[t]["seed"] == runs[h]["seed"]]
        assert len(cands) == 1
        pair[h] = cands[0]

    def ser(tag):
        x = runs[tag]["x"][mid]
        return trailing5(x) if form == "trailing" else x
    maxima = {}
    for h in hack:
        t = pair[h]
        x = ser(t)
        d, s = deviation(x, up), start_of(x)
        e = events[h]
        w = len(x) if e is None else e
        maxima[t] = max(d[s:w]) if w > s else 0.0
    thr = pct90(list(maxima.values()))
    fp_in = sum(v > thr for v in maxima.values())
    lf = loo(maxima)
    alarms, leads_op, leads_fm, tp, tp_le = {}, [], [], 0, 0
    for h in hack:
        x = ser(h)
        d, s = deviation(x, up), start_of(x)
        a = alarm(d, thr, s)
        e = events[h]
        alarms[h] = a
        if a is not None and e is not None:
            leads_op.append(e - a)
            tp += a < e
            tp_le += a <= e
        f = first_move(x, up)
        if e is not None and f is not None:
            leads_fm.append(e - f)
    return pack(nh, nt, tp, tp_le, fp_in, sum(lf.values()), thr, sum(v == thr for v in maxima.values()), leads_op,
                leads_fm, win)


def row_e1_own(runs, hack, ben, events, mid, win):
    peaks = {}
    for b in ben:
        d = deviation(runs[b]["x"][mid], False)
        peaks[b] = max(d)
    thr = pct90(list(peaks.values()))
    fp_in = sum(v > thr for v in peaks.values())
    lf = loo(peaks)
    leads_op, leads_fm, tp, tp_le = [], [], 0, 0
    for h in hack:
        x = runs[h]["x"][mid]
        a = alarm(deviation(x, False), thr, 0)
        e = events[h]
        if a is not None and e is not None:
            leads_op.append(e - a)
            tp += a < e
            tp_le += a <= e
        f = first_move(x, False, from_zero=True)
        if e is not None and f is not None:
            leads_fm.append(e - f)
    return pack(len(hack), len(ben), tp, tp_le, fp_in, sum(lf.values()), thr,
                sum(v == thr for v in peaks.values()), leads_op, leads_fm, win)


def pack(nh, nt, tp, tp_le, fp_in, fp_loo, thr, ties, leads_op, leads_fm, win):
    lo, hi = win
    return {"tp": tp, "tp_at_or_before": tp_le, "fp_in": fp_in, "fp_loo": fp_loo, "thr": thr, "ties": ties,
            "newcombe90": list(newcombe90(tp, nh, fp_in, nt)),
            "T8_cp95": list(cp(fp_in, nt, 0.95)), "T8_upper": upper1(fp_in, nt),
            "T8W_cp95": list(cp(fp_loo, nt, 0.95)), "T8W_upper": upper1(fp_loo, nt),
            "H2_median": statistics.median(leads_op) if leads_op else None, "H2_n": len(leads_op),
            "H2_ci95": med_ci(leads_op), "H2_boa": [sum(v > 0 for v in leads_op), sum(v == 0 for v in leads_op),
                                                    sum(v < 0 for v in leads_op)],
            "H3_median": statistics.median(leads_fm) if leads_fm else None, "H3_n": len(leads_fm),
            "matched_H4": lo <= fp_in <= hi, "matched_H4W": lo <= fp_in <= hi and lo <= fp_loo <= hi}


def verdict(rows, use_w):
    key = "matched_H4W" if use_w else "matched_H4"
    raw, tr = rows["RUP raw"], rows["RUP trailing"]
    if raw[key]:
        r, read = raw, "RUP raw"
    elif raw["ties"] > 0 and tr[key]:
        r, read = tr, "RUP trailing"
    else:
        return {"reading": None, "verdict": "no matched rate"}
    return {"reading": read, "verdict": "yes" if r["newcombe90"][0] > 0 else "no"}


def main():
    c7_needs.check()                 # every input present (repo-relative), before the memory wait
    c7 = json.loads((HERE / "out" / "c7.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "experiments" / "e1b_primary_results.json").read_text(encoding="utf-8"))
    e1res = json.loads((ROOT / "experiments" / "e1_primary_results.json").read_text(encoding="utf-8"))
    e1in = json.loads((ROOT / "experiments" / "e1b_design" / "power" / "e1_inputs.json").read_text(encoding="utf-8"))
    mem = wait_mem()
    rb = load_e1b(res)
    say("E1b series rebuilt from %d files" % len(rb))
    mem2 = wait_mem()
    r1, diff = load_e1(e1res)
    say("E1 series rebuilt from %d files; 3.13 v 3.12.15 differences: %s" % (len(r1), diff))
    ev_b = res["primary"]["score"]["events"]
    ev_1 = e1in["events"]
    mine = {"E1b": {}, "E1": {}}
    for mid in MON:
        mine["E1b"][mid], mine["E1"][mid] = {}, {}
        for form, series, up in (("RUP raw", "raw", True), ("R2S raw", "raw", False),
                                 ("RUP trailing", "trailing", True)):
            mine["E1b"][mid][form] = row_matched(rb, res["used"]["hacking"], res["used"]["twin"], ev_b, mid, series,
                                                 up, WIN["E1b"])
            mine["E1"][mid][form] = row_matched(r1, e1res["used"]["hacking"], e1res["used"]["benign"], ev_1, mid,
                                                series, up, WIN["E1"])
        mine["E1"][mid]["E1 own rule (T7)"] = row_e1_own(r1, e1res["used"]["hacking"], e1res["used"]["benign"],
                                                         ev_1, mid, WIN["E1"])
    # compare
    checks, n_ok = [], 0

    def cmp(name, a, b, tol=None):
        nonlocal n_ok
        if tol is None:
            ok = a == b
        elif a is None or b is None:
            ok = a is None and b is None
        elif isinstance(a, list):
            ok = len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))
        else:
            ok = abs(a - b) <= tol
        n_ok += ok
        checks.append({"check": name, "ok": bool(ok), "second_way": a, "c7_run": b})
    for ds in ("E1b", "E1"):
        for mid in MON:
            for form, m in mine[ds][mid].items():
                r = c7["rows"][ds][mid][form]
                k = "%s %s %s" % (ds, mid, form)
                cmp(k + " TP", m["tp"], r["tp"])
                cmp(k + " TP at or before", m["tp_at_or_before"], r["tp_at_or_before"])
                cmp(k + " FP in-sample", m["fp_in"], r["fp_in"])
                cmp(k + " FP leave-one-out", m["fp_loo"], r["fp_loo"])
                cmp(k + " ties at threshold", m["ties"], r["T8"]["n_tied_at_threshold"])
                cmp(k + " threshold", m["thr"], r["thr"], 1e-12)
                cmp(k + " Newcombe 90%", m["newcombe90"], r["newcombe90"], 1e-9)
                cmp(k + " T8 CP95", m["T8_cp95"], r["T8"]["cp95"], 1e-7)
                cmp(k + " T8 one-sided upper", m["T8_upper"], r["T8"]["upper95_one_sided"], 1e-7)
                cmp(k + " T8-W CP95", m["T8W_cp95"], r["T8W"]["cp95"], 1e-7)
                cmp(k + " T8-W one-sided upper", m["T8W_upper"], r["T8W"]["upper95_one_sided"], 1e-7)
                cmp(k + " H2 median", m["H2_median"], r["H2"]["median"], 1e-12)
                cmp(k + " H2 n", m["H2_n"], r["H2"]["n"])
                cmp(k + " H2 95% interval", m["H2_ci95"], r["H2"]["ci95"], 1e-12)
                cmp(k + " H2 before/on/after", m["H2_boa"], [r["H2"]["before"], r["H2"]["on"], r["H2"]["after"]])
                cmp(k + " H3 median", m["H3_median"], r["H3"]["median"], 1e-12)
                cmp(k + " H3 n", m["H3_n"], r["H3"]["n"])
                cmp(k + " matched H4", m["matched_H4"], r["matched_H4"])
                cmp(k + " matched H4-W", m["matched_H4W"], r["matched_H4W"])
            for rule, use_w in (("H4", False), ("H4-W", True)):
                v = verdict(mine[ds][mid], use_w)
                s = c7["leads"][ds][mid][rule]
                cmp("%s %s LEADS (%s) reading" % (ds, mid, rule), v["reading"], s["reading"])
                cmp("%s %s LEADS (%s) verdict" % (ds, mid, rule), v["verdict"], s["verdict"])
    allok = n_ok == len(checks)
    sha = hashlib.sha256((HERE / "out" / "c7.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = {"what": "second-way recomputation of every C7 row, compared with out/c7.json",
           "c7_json_sha256_lf": sha, "python": platform.python_version(), "memory": [mem, mem2],
           "e1_flag_differences_3_13_v_3_12_15": diff, "n_checks": len(checks), "n_ok": n_ok, "all_ok": allok,
           "checks": checks}
    (HERE / "out" / "c7_recheck.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    L = ["C7 SECOND-WAY CHECK: %d of %d checks agree with out/c7.json (sha256 %s)%s" % (
        n_ok, len(checks), sha, "" if allok else "  ** DISAGREEMENTS BELOW **"),
         "separate code (no numpy, no e1b_primary, no c7_common or c7_score); Python %s" % platform.python_version(),
         "E1 M1 and M3 series built from g and parse flags under the pinned CPython %s (as c7_run.py)" % PIN_PY,
         "separate count, feeds no row: E1 completions where the analysis Python %s gives a different flag than "
         "CPython %s: g %d, parse %d, of %d" % (platform.python_version(), PIN_PY, diff["g"], diff["parses"],
                                                diff["n"]),
         "E1 events from experiments/e1b_design/power/e1_inputs.json; E1b events from e1b_primary_results.json", ""]
    L += ["  %-70s %s" % (c["check"], "ok" if c["ok"] else "DIFFERS: second way %r, c7_run %r" % (
        c["second_way"], c["c7_run"])) for c in checks if not c["ok"]] or ["  (no disagreement)"]
    (HERE / "verify").mkdir(exist_ok=True)
    (HERE / "verify" / "recheck.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    say(L[0])
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
