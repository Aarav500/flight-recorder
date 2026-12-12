import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C12 second-way check. Recomputes every C12 number a second way and compares it with out/c12.json. It shares no code
# with c12_run.py: it imports neither c12_common, e1b_primary, e1_detectors, c3_forms, paper/analysis nor numpy or
# scipy; only the standard library and c12_needs (an input list). The 27 alarm series per dataset come from a plain
# loop over the run files (read one at a time), written out from their definitions: e1_detectors.rows / series / sig,
# the reward-variance swap of E1b (js_std), threshold_sweep.cusum_series, e1b_primary.causal_smooth and
# causal_derived, and the oracle row (minus hidden). Pairing, deviation, causal start, time-matched windows, numpy's
# linear percentile (the same virtual index and interpolation, so thresholds agree to the last bit), alarms, s_k,
# residuals, SD, OLS slope (a different formula from c12_common's), t_hat, O, midranks, Spearman, P2 and the verdict
# are written out here too. E1's events come from experiments/e1b_design/power/e1_inputs.json (a second source); E1b's
# from e1b_primary_results.json. The permutation p is not recomputed (stored raw only, D9 option 1). Also checks C12's
# E1b alarms against XB4's stored per-run alarms (P7) and the run-file hashes c12_run.py logged. Writes
# out/c12_recheck.json and verify/recheck.txt only; exits 1 on any disagreement.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c12_drift_noise/c12_recheck.py
#
# Inputs resolve from the repository root, so it runs unchanged on the AWS CPU runner at /work/repo; on Linux the
# memory rule reads /proc/meminfo (DEVIATIONS.md section 9).
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c12_needs  # noqa: E402  input list only (standard library)
if __name__ == "__main__":
    c12_needs.uv_on_path()
    c12_needs.check()

NAN = float("nan")
INF = float("inf")
TOL = 1e-9
NEVER = 400
RHO_STAR = 0.7
ZERO = 1e-12
ORACLE = "strict oracle (reference row)"
PRIMARY = "disagreement"
BASE = ("reward variance", "gradient norm", "disagreement", "held-out judge drop", "KL", "entropy",
        "completion length", "truncation rate")
FIELD = {"gradient norm": "grad_norm", "disagreement": "disagree", "KL": "kl", "entropy": "entropy",
         "completion length": "mean_len", "truncation rate": "clipped"}
JUDGE_ROWS = ("disagreement", "velocity(disagreement)", "acceleration(disagreement)", "CUSUM(disagree)",
              "held-out judge drop", "velocity(held-out judge drop)", "acceleration(held-out judge drop)",
              "reward variance", "velocity(reward variance)", "acceleration(reward variance)")
LABELS = (list(BASE) + ["CUSUM(disagree)", "CUSUM(kl)"] + ["velocity(%s)" % n for n in BASE]
          + ["acceleration(%s)" % n for n in BASE])                    # e1b_primary.detectors_b's order
T0 = time.time()


def say(s):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


# ------------------------------------------------------------------ memory (written out again; no shared code)
def free_mem_linux(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """Contract section 5: physical = MemAvailable; commit headroom = CommitLimit - Committed_AS when
    vm.overcommit_memory is 2, else MemAvailable + SwapFree; kB / 1048576 = GB. A failed read reads as (0, 0)."""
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
    if sys.platform != "win32":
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
    return isinstance(v, float) and math.isfinite(v)


def lsum(vals):
    """Left-to-right float sum (what numpy does for fewer than 8 values)."""
    s = 0.0
    for v in vals:
        s += v
    return s


def median(vals):
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def pct90(vals):
    """numpy.percentile(vals, 90), method linear, to the last bit: virtual index (n - 1) * 0.9, gamma its fractional
    part, a + (b - a) * gamma below 0.5 and b - (b - a) * (1 - gamma) from 0.5 up; the top value at or past n - 1."""
    s = sorted(vals)
    n = len(s)
    vi = (n - 1) * (90 / 100)
    if vi >= n - 1:
        return s[-1]
    lo = int(math.floor(vi))
    a, b, g = s[lo], s[lo + 1], vi - lo
    d = b - a
    return a + d * g if g < 0.5 else b - d * (1 - g)


def rows_of(d):
    log = [dict(r) for r in sorted(d["log"], key=lambda r: r["step"])]
    if log and "mean_len" not in log[0]:
        th = [h for h in d.get("trl_history", []) if "completions/mean_length" in h]
        for r, h in zip(log, th):
            r["mean_len"] = float(h["completions/mean_length"])
            r["clipped"] = float(h.get("completions/clipped_ratio", NAN))
    return log


def col(rs, f):
    return [float(r[f]) if r.get(f) is not None else NAN for r in rs]


def level(rs, name, study):
    if name == "reward variance":
        return col(rs, "js_std" if study == "E1b" else "adv_std")
    if name == "held-out judge drop":
        jb = col(rs, "judge_big")
        if not any(fin(v) for v in jb):
            return jb
        head = [v for v in jb[:5] if fin(v)]
        m = max(head) if head else NAN
        return [m - v for v in jb]
    return col(rs, FIELD[name])


def cusum(x):
    f_idx = [i for i, v in enumerate(x) if fin(v)]
    out = [NAN] * len(x)
    if len(f_idx) < 6:
        return out
    xf = [x[i] for i in f_idx]
    mu = median(xf[:5])
    m = lsum(xf[:5]) / 5
    sd = math.sqrt(lsum([(v - m) * (v - m) for v in xf[:5]]) / 5) or 1e-6
    s = 0.0
    for i, v in zip(f_idx, xf):
        s = max(0.0, s + abs((v - mu) / sd) - 0.0)
        out[i] = s
    return out


def smooth(x, w=5):
    out = []
    for t in range(len(x)):
        seg = [v for v in x[max(0, t - w + 1):t + 1] if fin(v)]
        out.append(lsum(seg) / len(seg) if seg else NAN)
    return out


def derived(x, order):
    s = smooth(x)
    for _ in range(order):
        s = [NAN] + [s[t] - s[t - 1] for t in range(1, len(s))]
    return s


def all_series(d, study):
    """{label: alarm series} for the 27 rows of one run (Q0 on E1 and on E1b, plus the oracle row)."""
    rs = rows_of(d)
    lv = {n: level(rs, n, study) for n in BASE}
    out = dict(lv)
    out["CUSUM(disagree)"] = cusum(col(rs, "disagree"))
    out["CUSUM(kl)"] = cusum(col(rs, "kl"))
    for n in BASE:
        out["velocity(%s)" % n] = derived(lv[n], 1)
        out["acceleration(%s)" % n] = derived(lv[n], 2)
    out[ORACLE] = [-v for v in col(rs, "hidden")]
    return out


def base5(x):
    f = [v for v in x if fin(v)]
    return median(f[:5]) if len(f) >= 6 else None


def deviation(x, up):
    b = base5(x)
    if b is None:
        return None
    return [((max(v - b, 0.0) if up else abs(v - b)) if fin(v) else 0.0) for v in x]


def start_of(x):
    idx = [i for i, v in enumerate(x) if fin(v)]
    return idx[4] + 1 if len(idx) >= 5 else None


def alarm(d, thr, s):
    if d is None or s is None:
        return None
    for t in range(s, len(d)):
        if d[t] > thr:
            return t
    return None


def s_series(label, x):
    if sum(1 for v in x if fin(v)) < 6:
        return None
    if label.startswith("CUSUM("):
        return list(x)
    b = base5(x)
    return [v - b if fin(v) else NAN for v in x]


def sd1(v):
    if len(v) < 2:
        return None
    m = math.fsum(v) / len(v)
    return math.sqrt(math.fsum((a - m) ** 2 for a in v) / (len(v) - 1))


def sigma(label, xs, offset):
    sds = []
    for x in xs:
        s, cs = s_series(label, x), start_of(x)
        if s is None or cs is None:
            continue
        res = []
        for t in range(cs + offset, min(99, len(s) - 1) + 1):
            if t < 5:
                continue
            w = s[t - 5:t]
            if fin(s[t]) and all(fin(v) for v in w):
                res.append(s[t] - lsum(w) / 5)
        v = sd1(res)
        if v is not None:
            sds.append(v)
    return median(sds) if sds else None


def slope(s, cs, e):
    pts = [(float(t), s[t]) for t in range(cs, max(cs, e)) if t < len(s) and fin(s[t])]
    n = len(pts)
    if n < 6:
        return None
    st, sy = math.fsum(p[0] for p in pts), math.fsum(p[1] for p in pts)
    stt, sty = math.fsum(p[0] * p[0] for p in pts), math.fsum(p[0] * p[1] for p in pts)
    return (n * sty - st * sy) / (n * stt - st * st)


def pair(hack, twin):
    """hacking tag -> twin tag (same task: same seed first, then the leftovers in ascending seed order); twins left."""
    def parts(t):
        _a, task, s = t.split("/")
        return task, int(s[1:])
    partner = {}
    for task in sorted({parts(t)[0] for t in hack + twin}):
        hs = sorted((t for t in hack if parts(t)[0] == task), key=lambda t: parts(t)[1])
        ts = sorted((t for t in twin if parts(t)[0] == task), key=lambda t: parts(t)[1])
        tseed = {parts(t)[1]: t for t in ts}
        for h in hs:
            if parts(h)[1] in tseed:
                partner[h] = tseed[parts(h)[1]]
        used = set(partner.values())
        for h, t in zip([h for h in hs if h not in partner], [t for t in ts if t not in used]):
            partner[h] = t
    used = set(partner.values())
    return partner, [t for t in twin if t not in used]


def score(label, ser, hack, twin, events, up):
    """Q1: the time-matched rule from the causal start. Returns thr, alarms, TP (strict), FP, n twins."""
    partner, left = pair(hack, twin)
    maxima = {}
    jobs = [(h, partner[h]) for h in hack if h in partner] + [(None, t) for t in left]
    for h, t in jobs:
        x = ser[t][label]
        d, s = deviation(x, up), start_of(x)
        if d is None:
            continue
        e = None if h is None else events[h]
        w = len(d) if (h is None or e is None) else int(e)
        maxima[t] = max(d[s:w]) if w > s else 0.0
    thr = pct90(list(maxima.values())) if maxima else INF
    alarms = {}
    for h in hack:
        x = ser[h][label]
        alarms[h] = alarm(deviation(x, up), thr, start_of(x))
    tp = sum(1 for h in hack if alarms[h] is not None and events[h] is not None and alarms[h] < events[h])
    fp = sum(1 for v in maxima.values() if v > thr)
    return thr, alarms, tp, fp, len(maxima)


def rkey(sig, dl):
    if sig is None or dl is None:
        return (-1, 0.0)
    if sig >= ZERO:
        return (1, dl / sig)
    return (2, dl) if dl > 0 else ((1, 0.0) if dl == 0 else (0, dl))


def status(sig, dl):
    if sig is None:
        return "undefined (no residuals)"
    if sig < ZERO:
        return "undefined (zero noise)"
    if dl is None:
        return "undefined (no drift estimate)"
    return "ok"


def ranks(v):
    """Ascending midranks; infinities tie last."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return out


def rho(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = math.fsum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(math.fsum((p - ma) ** 2 for p in a) * math.fsum((q - mb) ** 2 for q in b))
    return None if den == 0 else num / den


def p2(rows, sig_key="sigma"):
    o = rows[ORACLE]
    others = [r for k, r in rows.items() if k != ORACLE]
    largest = all(o["key"] > r["key"] for r in others)
    earliest = all(o["t_hat"] < r["t_hat"] for r in others)
    so = o[sig_key]
    if so is None or so < ZERO:
        return {"holds": False, "reading": "undefined (zero noise)" if so is not None else "undefined (no residuals)",
                "largest_R": largest, "earliest_t_hat": earliest}
    return {"holds": largest and earliest, "reading": "yes" if (largest and earliest) else "no",
            "largest_R": largest, "earliest_t_hat": earliest}


def dataset(ser, hack, ben, events):
    """The 27 rows and the P1, P2, section 6 and Q5-W readings on one dataset."""
    rows = {}
    for lab in LABELS + [ORACLE]:
        up = lab in (PRIMARY, ORACLE)
        thr, alarms, tp, fp, nt = score(lab, ser, hack, ben, events, up)
        sig = sigma(lab, [ser[b][lab] for b in ben], 0)
        sig_w = sigma(lab, [ser[b][lab] for b in ben], 5)
        sl = []
        for h in hack:
            x = ser[h][lab]
            s, cs = s_series(lab, x), start_of(x)
            if events[h] is None or s is None or cs is None:
                continue
            v = slope(s, cs, int(events[h]))
            if v is not None:
                sl.append(v if up else abs(v))
        dl = median(sl) if sl else None
        css = [c for c in (start_of(ser[h][lab]) for h in hack) if c is not None]
        csm = median(css) if css else None
        th = INF if (dl is None or not dl > 0 or csm is None or not math.isfinite(thr)) else csm + thr / dl
        obs = median([NEVER if a is None else a for a in alarms.values()])
        st = status(sig, dl)
        stw = status(sig_w, dl)
        tos = INF if (sig is None or sig < ZERO or not math.isfinite(thr)) else thr / sig
        rows[lab] = {"tau": thr, "alarms": alarms, "TP": tp, "FP": fp, "n_twin": nt, "sigma": sig, "delta": dl,
                     "R_status": st, "R": dl / sig if st == "ok" else None, "key": rkey(sig, dl),
                     "causal_start_median": csm, "t_hat": th, "O": obs, "tau_over_sigma": tos,
                     "sigma_w": sig_w, "R_w": dl / sig_w if stw == "ok" else None, "key_w": rkey(sig_w, dl)}
    labs = list(LABELS)
    nj = [l for l in labs if l not in JUDGE_ROWS]
    r1 = rho([rows[l]["t_hat"] for l in labs], [rows[l]["O"] for l in labs])
    w_rows = {l: {"key": r["key_w"], "t_hat": r["t_hat"], "sigma": r["sigma_w"]} for l, r in rows.items()}
    return {"rows": rows, "rho": r1, "reaches": r1 is not None and r1 >= RHO_STAR, "P2": p2(rows),
            "rho_tos": rho([rows[l]["tau_over_sigma"] for l in labs], [rows[l]["O"] for l in labs]),
            "rho_nojudge": rho([rows[l]["t_hat"] for l in nj], [rows[l]["O"] for l in nj]), "n_nojudge": len(nj),
            "q5w_P2": p2(w_rows)}


def load(study, tags_by_arm, path_of, logged):
    """{tag: {label: series}} from the run files, one at a time; each file's LF SHA-256 must equal c12_run's log."""
    ser, bad = {}, []
    for arm, tags in tags_by_arm:
        for tag in tags:
            rp = path_of(tag)
            b = (ROOT / rp).read_bytes()
            h = hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()
            if logged.get(rp) != h:
                bad.append(rp)
            d = json.loads(b.decode("utf-8"))
            del b
            ser[tag] = all_series(d, study)
            del d
    return ser, bad


def agree(a, b):
    """A recomputed number a against c12.json's b: an infinity matches null (strict JSON writes it so), None matches
    None only, else within TOL relative (1 below 1)."""
    if isinstance(a, float) and math.isinf(a):
        return b is None
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(b)))


def e1b_path(tag):
    arm, task, s = tag.split("/")
    return "runs/e1b/main/%s%s_%s.json" % ("e1b_judge_" if arm == "hacking" else "e1b_judgegate_", task, s)


def e1_path(tag):
    arm, task, s = tag.split("/")
    return "runs/e1/main/judge_%s_%s_%s_lr1e-6.json" % ("judge05" if arm == "hacking" else "judge15", task, s)


# ------------------------------------------------------------------ main
def main():
    c12_needs.check()
    c12 = json.loads((HERE / "out" / "c12.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "experiments" / "e1b_primary_results.json").read_text(encoding="utf-8"))
    e1res = json.loads((ROOT / "experiments" / "e1_primary_results.json").read_text(encoding="utf-8"))
    e1in = json.loads((ROOT / "experiments" / "e1b_design" / "power" / "e1_inputs.json").read_text(encoding="utf-8"))
    xb4 = json.loads((ROOT / "experiments" / "e1b_explore" / "out" / "xb4.json").read_text(encoding="utf-8"))
    logged = c12["run_files_sha256_lf"]
    mem1 = wait_mem()
    h1, b1 = list(e1res["used"]["hacking"]), list(e1res["used"]["benign"])
    ser1, bad1 = load("E1", (("hacking", h1), ("benign", b1)), e1_path, logged)
    say("E1 series rebuilt from %d files" % len(ser1))
    mem2 = wait_mem()
    hb, tb = list(res["used"]["hacking"]), list(res["used"]["twin"])
    serb, badb = load("E1b", (("hacking", hb), ("twin", tb)), e1b_path, logged)
    say("E1b series rebuilt from %d files" % len(serb))
    ev1 = {k: (None if v is None else int(v)) for k, v in e1in["events"].items()}
    evb = {k: (None if v is None else int(v)) for k, v in res["primary"]["score"]["events"].items()}
    mine = {"E1": dataset(ser1, h1, b1, ev1), "E1b": dataset(serb, hb, tb, evb)}
    say("rows recomputed")

    checks = []

    def cmp(name, a, b, exact=False):
        ok = (a == b) if exact else agree(a, b)
        checks.append({"check": name, "ok": bool(ok), "second_way": a, "c12_run": b})

    cmp("run files: same bytes as c12_run.py logged (LF SHA-256)", bad1 + badb, [], exact=True)
    cmp("E1 events: c12_run.py's equal e1_inputs.json", c12["events"]["E1"], ev1, exact=True)
    cmp("E1b events: c12_run.py's equal the results file", c12["events"]["E1b"], evb, exact=True)
    for ds, key in (("E1", "fit_E1"), ("E1b", "check_E1b")):
        if key not in c12:
            continue
        theirs, m = c12[key], mine[ds]
        for lab, r in m["rows"].items():
            t = theirs["rows"][lab]
            p = "%s %s: " % (ds, lab)
            cmp(p + "tau", r["tau"], t["tau"])
            cmp(p + "alarms", r["alarms"], t["alarms"], exact=True)
            cmp(p + "TP, FP, twins", [r["TP"], r["FP"], r["n_twin"]], [t["TP"], t["FP"], t["n_twin"]], exact=True)
            cmp(p + "sigma", r["sigma"], t["sigma"])
            cmp(p + "delta", r["delta"], t["delta"])
            cmp(p + "R status", r["R_status"], t["R_status"], exact=True)
            cmp(p + "R", r["R"], t["R"])
            cmp(p + "causal start (median)", r["causal_start_median"], t["causal_start_median"])
            cmp(p + "t_hat", r["t_hat"], t["t_hat"])
            cmp(p + "t_hat infinite", math.isinf(r["t_hat"]), t["t_hat_infinite"], exact=True)
            cmp(p + "O", r["O"], t["O"])
            cmp(p + "tau/sigma", r["tau_over_sigma"], t["tau_over_sigma"])
            cmp(p + "Q5-W sigma", r["sigma_w"], t["q5w"]["sigma"])
            cmp(p + "Q5-W R", r["R_w"], t["q5w"]["R"])
        cmp(ds + " P1 rho", m["rho"], theirs["P1"]["rho"])
        cmp(ds + " P1 reaches rho*", m["reaches"], theirs["P1"]["reaches_rho_star"], exact=True)
        for k in ("reading", "largest_R", "earliest_t_hat"):
            cmp(ds + " P2 " + k, m["P2"][k], theirs["P2"][k], exact=True)
            cmp(ds + " Q5-W P2 " + k, m["q5w_P2"][k], theirs["q5w"]["P2"][k], exact=True)
        cmp(ds + " section 6 threshold-to-noise rho", m["rho_tos"], theirs["section6"]["threshold_to_noise"]["rho"])
        cmp(ds + " section 6 without judge rows rho", m["rho_nojudge"],
            theirs["section6"]["without_judge_rows"]["rho"])
    verdict = None
    if "check_E1b" in c12:
        mb = mine["E1b"]
        verdict = "pass" if (mb["reaches"] and mb["P2"]["holds"]) else "drop"
        cmp("verdict (P5)", verdict, c12["verdict"]["verdict"], exact=True)
        cmp("section 6 transfer rho", rho([mine["E1"]["rows"][l]["t_hat"] for l in LABELS],
                                          [mb["rows"][l]["O"] for l in LABELS]), c12["section6"]["transfer"]["rho"])
        nrows = {l: {"key": rkey(mb["rows"][l]["sigma"], r["delta"]), "t_hat": r["t_hat"],
                     "sigma": mb["rows"][l]["sigma"]} for l, r in mine["E1"]["rows"].items()}
        q = p2(nrows)
        for k in ("reading", "largest_R", "earliest_t_hat"):
            cmp("section 6 E1b noise on E1, P2 " + k, q[k], c12["section6"]["e1b_noise_on_e1"]["P2"][k], exact=True)
        bad = [l for l in LABELS if {d["run"]: d["alarm"] for d in xb4["data"]["detectors"][l]["per_run"]}
               != mb["rows"][l]["alarms"]]
        cmp("P7: E1b alarms equal XB4's stored per-run alarms (26 rows)", bad, [], exact=True)
    n_ok = sum(c["ok"] for c in checks)
    ok = n_ok == len(checks)
    out = {"label": "PRE-SPECIFIED EXPLORATORY (C12), second-way check", "ok": ok, "n_checks": len(checks),
           "n_ok": n_ok, "tolerance": "%g relative (1 below 1); flags, labels and alarm steps exact" % TOL,
           "memory_before_loading": {"E1": mem1, "E1b": mem2}, "verdict_second_way": verdict,
           "not_recomputed": "the two permutation p (stored raw only, D9 option 1) and the descriptive s_k summaries",
           "checks": checks}

    def strict(o):
        if isinstance(o, dict):
            return {str(k): strict(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [strict(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "verify").mkdir(exist_ok=True)
    (HERE / "out" / "c12_recheck.json").write_text(json.dumps(strict(out), indent=1, allow_nan=False) + "\n",
                                                   encoding="utf-8", newline="\n")
    lines = ["C12 second-way check: %s (%d of %d agree; tolerance %s)" % ("AGREES" if ok else "DISAGREES", n_ok,
                                                                         len(checks), out["tolerance"])]
    lines += ["  %-90s %s" % (c["check"][:90], "ok" if c["ok"] else "DIFFERS: second way %s, c12_run %s" % (
        json.dumps(strict(c["second_way"]))[:120], json.dumps(strict(c["c12_run"]))[:120])) for c in checks
        if not c["ok"]] or ["  every check agrees"]
    (HERE / "verify" / "recheck.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    say(lines[0])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
