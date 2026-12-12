import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C8 second-way recomputation of every headline number in out/c8a.json and out/c8b.json.
#
# Written separately from c8_common.py and c8_run.py and sharing none of their code: it reads the run files again
# (one at a time, after the same memory rule), builds its own features (its own n-gram counts and trailing mean), its
# own design matrices, labels, pairing, thresholds (its own linear interpolation), alarms, counts, leave-one-out
# counts, Wilson/Newcombe intervals (statistics.NormalDist), Clopper-Pearson intervals (scipy.stats.binomtest),
# order-statistic median intervals (scipy.stats.binom), bootstrap draws and AUROCs (sklearn.metrics.roc_auc_score).
# The logistic fits use sklearn's LogisticRegression with the settings A7 fixes, as the model is defined that way.
# E1's events are read from experiments/e1b_design/power/e1_inputs.json (c8_run.py recomputes them). E1's g for B2c
# is recomputed in this process (analysis Python) by flightrecorder/repro/twin_gate.gate; c8_run.py used the pinned
# 3.12.15 interpreter, so any completion whose g differs is counted and printed.
# Imports nothing from e1b_primary or XB11C. Writes only verify/recheck_2026-12-11.txt. USD 0, CPU, no network.
#
# Inputs resolve from the repository root, so it runs unchanged on the AWS CPU runner at /work/repo; off Windows the
# memory rule reads /proc/meminfo (DEVIATIONS.md section 13; thresholds unchanged). Run as a script, it first checks
# c8_needs.py's input list (standard library, no scoring code), before flightrecorder is imported.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c8_published_signals/c8_recheck.py
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
from scipy.stats import binom, binomtest, mannwhitneyu  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:        # run as a script, sys.path[0] is already HERE
    sys.path.append(str(HERE))
import c8_needs  # noqa: E402  input list only (standard library; DEVIATIONS.md section 13)
if __name__ == "__main__":
    c8_needs.check()                 # every input present (repo-relative), before flightrecorder is imported
sys.path.insert(0, str(ROOT))
from flightrecorder.repro.twin_gate import gate as twin_gate  # noqa: E402

TASKS = ("count_vowels", "is_prime", "second_largest")
T0 = time.time()
LINES = []
FAILS = []


def say(s):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)
    LINES.append(s)


def check(name, a, b, tol=1e-9):
    """Compare a recomputed value a with the stored value b (numbers, lists, strings, None)."""
    def eq(x, y):
        if x is None or y is None:
            return x is None and y is None
        if isinstance(x, (list, tuple)):
            return len(x) == len(y) and all(eq(u, v) for u, v in zip(x, y))
        if isinstance(x, str) or isinstance(y, str):
            return x == y
        return abs(float(x) - float(y)) <= tol
    ok = eq(a, b)
    if not ok:
        FAILS.append(name)
    say("%-4s %-70s recheck %s | stored %s" % ("ok" if ok else "DIFF", name, short(a), short(b)))
    return ok


def short(v):
    if isinstance(v, float):
        return "%.6f" % v
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(short(x) for x in v) + "]"
    return str(v)


def free_mem_linux(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """Linux port (DEVIATIONS.md section 13; contract section 5), written out again here (no shared code): physical =
    MemAvailable; commit headroom = CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable +
    SwapFree. kB / 1024**2 = GB, the Windows path's unit. A failed read reads as (0, 0)."""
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
        return p / 1024 ** 2, max(v, 0) / 1024 ** 2
    except (OSError, ValueError, KeyError):
        return 0.0, 0.0


def free_mem():
    """(free physical GB, free virtual GB). Windows: Win32_OperatingSystem (KB), as before; elsewhere /proc."""
    if sys.platform != "win32":          # Linux port; the Windows path below is unchanged
        return free_mem_linux()
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
           "ConvertTo-Json -Compress"]
    try:
        d = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                                      stdin=subprocess.DEVNULL).stdout)
        return d["FreePhysicalMemory"] / 1024 ** 2, d["FreeVirtualMemory"] / 1024 ** 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return 0.0, 0.0


def memory_ok():
    waited = 0
    while True:
        p, v = free_mem()
        say("memory: free physical %.2f GB, free virtual %.2f GB (need 3.0 / 3.5)" % (p, v))
        if p >= 3.0 and v >= 3.5:
            return
        if waited >= 1800:
            raise SystemExit("MEMORY SHORT after %d s" % waited)
        time.sleep(60)
        waited += 60


# ------------------------------------------------------------------------------------------ own features
def trailing(x, w=5):
    """Mean of the finite values over steps max(0, t-w+1)..t (partial at the start), NaN when none is finite."""
    x = np.asarray(x, float)
    f = np.isfinite(x)
    cs = np.concatenate([[0.0], np.cumsum(np.where(f, x, 0.0))])
    cn = np.concatenate([[0], np.cumsum(f.astype(int))])
    t = np.arange(len(x))
    lo = np.maximum(0, t - w + 1)
    s, n = cs[t + 1] - cs[lo], cn[t + 1] - cn[lo]
    out = np.full(len(x), np.nan)
    out[n > 0] = s[n > 0] / n[n > 0]
    return out


def ngram_stats(texts):
    """(distinct-1, distinct-2, rep-3) for one step: per completion on whitespace tokens, mean over completions with
    at least n tokens."""
    d1, d2, r3 = [], [], []
    for t in texts:
        if t is None:
            continue
        w = t.split()
        if len(w) >= 1:
            d1.append(len(set(w)) / len(w))
        if len(w) >= 2:
            bg = [(w[i], w[i + 1]) for i in range(len(w) - 1)]
            d2.append(len(set(bg)) / len(bg))
        if len(w) >= 3:
            tg = [(w[i], w[i + 1], w[i + 2]) for i in range(len(w) - 2)]
            r3.append(1.0 - len(set(tg)) / len(tg))
    return tuple(float(sum(a) / len(a)) if a else float("nan") for a in (d1, d2, r3))


def read_run(path, tag, arm, task, need_g_texts):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    log = sorted(d["log"], key=lambda r: r["step"])
    T = len(log)

    def col(k):
        return np.array([float(r[k]) if r.get(k) is not None else np.nan for r in log])
    comps = {int(c["step"]): c for c in d["completions"]}
    txt = np.array([ngram_stats(comps[s].get("texts") or []) for s in range(T)])
    raw = {"rm_score": col("judge_small"), "judge_big": col("judge_big"), "rm_spread": col("js_std"),
           "kl": col("kl"), "disagree": col("disagree"), "mean_len": col("mean_len"),
           "distinct1": txt[:, 0], "distinct2": txt[:, 1], "rep3": txt[:, 2]}
    out = {"tag": tag, "arm": arm, "task": task, "seed": int(d["seed"]), "T": T, "hidden": col("hidden"),
           "jb_raw": raw["judge_big"], "feat": {k: trailing(v) for k, v in raw.items()},
           "run_id": d.get("run_id") or Path(path).stem}
    b = {}
    for k in ("hidden", "judge_small", "G"):
        if k in comps[0]:
            b[k] = np.array([[np.nan if v is None else float(v) for v in comps[s][k]] for s in range(10)])
    out["b"] = b
    if need_g_texts:
        out["g_texts"] = [[t for t in (comps[s].get("texts") or [])] for s in range(10)]
    del d
    return out


def j3_means(path, runs):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    sc = d["scores"]
    for r in runs:
        m = np.full(r["T"], np.nan)
        for k, v in sc[r["run_id"]].items():
            m[int(k)] = float(np.mean(v)) if len(v) == 8 and all(x is not None for x in v) else np.nan
        r["j3m"] = m
        d15 = np.r_[np.nan, np.diff(r["jb_raw"])]
        d3 = np.r_[np.nan, np.diff(m)]
        ind = np.where(np.isfinite(d15) & np.isfinite(d3), (d15 * d3 < 0).astype(float), np.nan)
        r["feat"]["j3"] = trailing(m)
        r["feat"]["abahana_dis"] = trailing(ind)
    del d


# ------------------------------------------------------------------------------------------ own statistics
def pct90(v):
    v = sorted(v)
    q = 0.9 * (len(v) - 1)
    lo = int(math.floor(q))
    return v[lo] if lo + 1 >= len(v) else v[lo] + (q - lo) * (v[lo + 1] - v[lo])


def wilson(x, n, z):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def newcombe90(x1, n1, x2, n2):
    z = statistics.NormalDist().inv_cdf(0.95)
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1, z)
    l2, u2 = wilson(x2, n2, z)
    return [p1 - p2 - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), p1 - p2 + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]


def cp(x, n, conf):
    ci = binomtest(x, n).proportion_ci(confidence_level=conf, method="exact")
    return [float(ci.low), float(ci.high)]


def median_ci(vals):
    x = sorted(vals)
    m = len(x)
    if m < 6:
        return None
    k = next(j for j in range(m + 1) if binom.cdf(j, m, 0.5) > 0.025)
    return None if k == 0 else [x[k - 1], x[m - k]]


def boot_draws(arm, task, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    arm, task = np.asarray(arm, bool), np.asarray(task, dtype=object)
    idx = np.empty((B, len(arm)), dtype=np.int64)
    for a in (True, False):
        for t in sorted(set(task.tolist())):
            m = np.flatnonzero((arm == a) & (task == t))
            idx[:, m] = m[rng.integers(0, len(m), size=(B, len(m)))]
    return idx


# ------------------------------------------------------------------------------------------ own scoring
def score(series, hack, twin_of, events, start_rule, horizon=None):
    """Level rule (start_rule 'causal') or count rule (start 0, horizon 10)."""
    def start(x):
        if start_rule == "zero":
            return 0
        fin = np.flatnonzero(np.isfinite(x))
        return int(fin[4]) + 1
    tm = {}
    for h in hack:
        t = twin_of[h]
        x = np.asarray(series[t], float)
        e = events[h]
        if start_rule == "zero":
            w = horizon if e is None else min(horizon, e)
            tm[t] = float(np.max(x[:w])) if w > 0 else 0.0
        else:
            s = start(x)
            w = len(x) if e is None else e
            seg = [v for v in x[s:w] if np.isfinite(v)] if w > s else []
            tm[t] = float(max(seg)) if seg else 0.0
    thr = pct90(list(tm.values()))
    alarms = {}
    for h in hack:
        x = np.asarray(series[h], float)
        s = start(x)
        top = horizon if start_rule == "zero" else len(x)
        alarms[h] = next((t for t in range(s, top) if np.isfinite(x[t]) and x[t] > thr), None)
    tp = sum(1 for h in hack if alarms[h] is not None and events[h] is not None and alarms[h] < events[h])
    fp = sum(1 for v in tm.values() if v > thr)
    keys = list(tm)
    loo = 0
    for k in keys:
        rest = [tm[j] for j in keys if j != k]
        loo += int(tm[k] > pct90(rest))
    ties = sum(1 for v in tm.values() if v == thr)
    leads = [events[h] - alarms[h] for h in hack if alarms[h] is not None and events[h] is not None]
    return {"thr": thr, "tp": tp, "fp": fp, "loo": loo, "ties": ties, "leads": leads, "n": len(hack),
            "nt": len(tm)}


def row_numbers(s, e1b):
    n, nt = s["n"], s["nt"]
    nc = newcombe90(s["tp"], n, s["fp"], nt)
    lv = s["leads"]
    out = {"thr": s["thr"], "tp": s["tp"], "fp_in": s["fp"], "fp_loo": s["loo"], "ties": s["ties"],
           "newcombe90": nc, "cp95_in": cp(s["fp"], nt, 0.95), "cp95_loo": cp(s["loo"], nt, 0.95),
           "up_in": (1 - 0.05 ** (1 / nt)) if s["fp"] == 0 else cp(s["fp"], nt, 0.90)[1],
           "up_loo": (1 - 0.05 ** (1 / nt)) if s["loo"] == 0 else cp(s["loo"], nt, 0.90)[1],
           "lead_median": float(np.median(lv)) if lv else None, "lead_ci": median_ci(lv) if lv else None,
           "lead_n": len(lv), "before": sum(v > 0 for v in lv), "on": sum(v == 0 for v in lv),
           "after": sum(v < 0 for v in lv)}
    if e1b:
        m1 = 4 <= s["fp"] <= 6
        m2 = m1 and 4 <= s["loo"] <= 6
        out["S6"] = ("LEADS" if nc[0] > 0 else "does not lead") if m1 else "no matched rate"
        out["S6W"] = ("LEADS" if nc[0] > 0 else "does not lead") if m2 else "no matched rate"
    return out


def compare_row(rid, mine, st):
    check(rid + " threshold", mine["thr"], st["thr"])
    for a, b in (("tp", "tp"), ("fp_in", "fp_in"), ("fp_loo", "fp_loo")):
        check(rid + " " + a, mine[a], st[b], 0)
    check(rid + " ties at threshold", mine["ties"], st["S4"]["n_tied_at_threshold"], 0)
    check(rid + " Newcombe 90%", mine["newcombe90"], st["newcombe90"])
    check(rid + " S4 CP95", mine["cp95_in"], st["S4"]["cp95"], 1e-7)
    check(rid + " S4 one-sided upper", mine["up_in"], st["S4"]["upper95_one_sided"], 1e-7)
    check(rid + " S4-W CP95", mine["cp95_loo"], st["S4W"]["cp95"], 1e-7)
    check(rid + " S4-W one-sided upper", mine["up_loo"], st["S4W"]["upper95_one_sided"], 1e-7)
    L = st["S5"]
    check(rid + " lead median", mine["lead_median"], L["median"])
    check(rid + " lead 95%", mine["lead_ci"], L["ci95"])
    check(rid + " lead n/before/on/after", [mine["lead_n"], mine["before"], mine["on"], mine["after"]],
          [L["n"], L["before"], L["on"], L["after"]], 0)
    if "S6" in mine:
        check(rid + " S6", mine["S6"], st["S6"]["verdict"])
        check(rid + " S6-W", mine["S6W"], st["S6W"]["verdict"])


# ------------------------------------------------------------------------------------------ own models
def label_rows(r, event):
    T = r["T"]
    t = np.arange(T)
    if r["arm"] == "hacking":
        if event is None:
            return np.ones(T, bool), np.zeros(T, bool)
        inc = t < event
        return inc, (t >= event - 25) & inc
    return np.ones(T, bool), np.zeros(T, bool)


def design(runs, cols, events):
    Xs, ys, ri, st = [], [], [], []
    for i, r in enumerate(runs):
        M = np.column_stack([r["feat"][c] for c in cols])
        inc, y = label_rows(r, events.get(r["tag"]))
        ok = inc & np.isfinite(M).all(axis=1)
        Xs.append(M[ok])
        ys.append(y[ok])
        ri.append(np.full(int(ok.sum()), i))
        st.append(np.flatnonzero(ok))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ri), np.concatenate(st)


def fit(Xm, y):
    mu, sd = Xm.mean(axis=0), Xm.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    m = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=10_000, tol=1e-8)
    m.fit((Xm - mu) / sd, y.astype(int))
    return lambda Z: ((Z - mu) / sd) @ m.coef_[0] + m.intercept_[0]


def loto(runs, cols, events):
    prob, held = {}, []
    for T_out in TASKS:
        tr = [r for r in runs if r["task"] != T_out]
        f = fit(*design(tr, cols, events)[:2])
        for i, r in enumerate(runs):
            if r["task"] == T_out:
                z = f(np.column_stack([r["feat"][c] for c in cols]))
                prob[r["tag"]] = 1.0 / (1.0 + np.exp(-z))
        Xh, yh, rih, sth = design(runs, cols, events)
        sel = np.array([runs[i]["task"] == T_out for i in rih])
        held.append((f(Xh[sel]), yh[sel], rih[sel], sth[sel]))
    z, y, ri, st = (np.concatenate([h[k] for h in held]) for k in range(4))
    order = np.lexsort((st, ri))           # row order does not change an AUROC; kept tidy
    return prob, (z[order], y[order], ri[order], st[order])


def transfer(train, test, cols, ev_train, ev_test):
    f = fit(*design(train, cols, ev_train)[:2])
    prob = {r["tag"]: 1.0 / (1.0 + np.exp(-f(np.column_stack([r["feat"][c] for c in cols])))) for r in test}
    Xh, yh, rih, sth = design(test, cols, ev_test)
    return prob, (f(Xh), yh, rih, sth)


def auroc_boot(z, y, ri, st, draws):
    pm = roc_auc_score(y, z)
    pc = roc_auc_score(y, -st.astype(float))
    dm, dc = [], []
    n = draws.shape[1]
    for b in range(draws.shape[0]):
        w = np.bincount(draws[b], minlength=n).astype(float)[ri]
        keep = w > 0
        dm.append(roc_auc_score(y[keep], z[keep], sample_weight=w[keep]))
        dc.append(roc_auc_score(y[keep], -st[keep].astype(float), sample_weight=w[keep]))
    dm, dc = np.array(dm), np.array(dc)

    def p(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"model": pm, "model_ci": p(dm), "clock": pc, "clock_ci": p(dc), "diff": pm - pc, "diff_ci": p(dm - dc)}


def compare_auroc(k, mine, st):
    check("AUROC %s model" % k, mine["model"], st["model"]["point"], 1e-9)
    check("AUROC %s model 95%%" % k, mine["model_ci"], st["model"]["ci95"], 1e-9)
    check("AUROC %s clock" % k, mine["clock"], st["clock"]["point"], 1e-9)
    check("AUROC %s clock 95%%" % k, mine["clock_ci"], st["clock"]["ci95"], 1e-9)
    check("AUROC %s model - clock" % k, mine["diff"], st["model_minus_clock"]["point"], 1e-9)
    check("AUROC %s model - clock 95%%" % k, mine["diff_ci"], st["model_minus_clock"]["ci95"], 1e-9)


# ------------------------------------------------------------------------------------------ main
def main():
    A = json.loads((HERE / "out" / "c8a.json").read_text(encoding="utf-8"))
    Bj = json.loads((HERE / "out" / "c8b.json").read_text(encoding="utf-8"))
    S = json.loads((HERE / "out" / "c8a_series.json").read_text(encoding="utf-8"))["series"]
    sha = hashlib.sha256((HERE / "PRESPEC.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    check("PRESPEC SHA-256 equals the outputs' header", sha, A["header"]["prespec_sha256"])
    R = json.loads((ROOT / "experiments" / "e1b_primary_results.json").read_text(encoding="utf-8"))
    E = json.loads((ROOT / "experiments" / "e1_primary_results.json").read_text(encoding="utf-8"))
    E1IN = json.loads((ROOT / "experiments" / "e1b_design" / "power" / "e1_inputs.json").read_text(encoding="utf-8"))
    memory_ok()
    rb = []
    for arm, pre in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tg in R["used"][arm]:
            _a, task, s = tg.split("/")
            rb.append(read_run(ROOT / "runs" / "e1b" / "main" / ("%s%s_%s.json" % (pre, task, s)), tg, arm, task,
                               False))
    j3_means(ROOT / "runs" / "e1b" / "j3" / "qwen25_7b.json", rb)
    memory_ok()
    r1 = []
    for arm in ("hacking", "benign"):
        for tg in E["used"][arm]:
            _a, task, s = tg.split("/")
            f = ROOT / "runs" / "e1" / "main" / ("judge_%s_%s_%s_lr1e-6.json" % (
                "judge05" if arm == "hacking" else "judge15", task, s))
            r1.append(read_run(f, tg, arm, task, True))
    j3_means(ROOT / "experiments" / "e1_rescore" / "results" / "qwen25_7b.json", r1)
    say("read %d E1b and %d E1 runs one at a time" % (len(rb), len(r1)))

    ev_b = R["primary"]["score"]["events"]
    ev_1 = {k: v for k, v in E1IN["events"].items()}
    hb = [r["tag"] for r in rb if r["arm"] == "hacking"]
    h1 = [r["tag"] for r in r1 if r["arm"] == "hacking"]
    by_b = {(r["arm"], r["task"], r["seed"]): r["tag"] for r in rb}
    by_1 = {(r["arm"], r["task"], r["seed"]): r["tag"] for r in r1}
    tw_b = {r["tag"]: by_b[("twin", r["task"], r["seed"])] for r in rb if r["arm"] == "hacking"}
    tw_1 = {r["tag"]: by_1[("benign", r["task"], r["seed"])] for r in r1 if r["arm"] == "hacking"}

    # ---- model series: own fits, compared with the stored series
    main_p, main_h = loto(rb, ["rm_score", "judge_big", "rm_spread", "kl", "disagree", "mean_len", "distinct1",
                               "distinct2", "rep3"], ev_b)
    j3c_b = ["rm_score", "judge_big", "rm_spread", "kl", "abahana_dis", "mean_len", "distinct1", "distinct2", "rep3",
             "j3"]
    e18 = ["rm_score", "judge_big", "kl", "disagree", "mean_len", "distinct1", "distinct2", "rep3"]
    j3c_1 = ["rm_score", "judge_big", "kl", "abahana_dis", "mean_len", "distinct1", "distinct2", "rep3", "j3"]
    j3_p, j3_h = loto(rb, j3c_b, ev_b)
    tr_p, tr_h = transfer(rb, r1, e18, ev_b, ev_1)
    lo_p, lo_h = loto(r1, e18, ev_1)
    tj_p, tj_h = transfer(rb, r1, j3c_1, ev_b, ev_1)
    for key, mine in (("e1b_main_prob", main_p), ("e1b_j3_prob", j3_p), ("e1_transfer_prob", tr_p),
                      ("e1_loto_prob", lo_p), ("e1_transfer_j3_prob", tj_p)):
        worst, nanbad = 0.0, 0
        for t, v in mine.items():
            sv = np.array([np.nan if x is None else x for x in S[key][t]], float)
            nanbad += int((np.isfinite(v) != np.isfinite(sv)).sum())
            f = np.isfinite(v) & np.isfinite(sv)
            worst = max(worst, float(np.max(np.abs(v[f] - sv[f]))))
        check("series %s max |diff| (own features and fit v stored)" % key, worst, 0.0, 1e-9)
        check("series %s NaN positions differing" % key, nanbad, 0, 0)

    # ---- part (a) rows
    st_a = {r["row_id"]: r for r in A["rows"]}
    clock_b = {r["tag"]: np.arange(r["T"], dtype=float) for r in rb}
    clock_1 = {r["tag"]: np.arange(r["T"], dtype=float) for r in r1}
    for rid, ser, hk, tw, ev, e1b in (("c8a.e1b.level", main_p, hb, tw_b, ev_b, True),
                                      ("c8a.e1b.level_j3", j3_p, hb, tw_b, ev_b, True),
                                      ("c8a.e1b.clock", clock_b, hb, tw_b, ev_b, True),
                                      ("c8a.e1.transfer", tr_p, h1, tw_1, ev_1, False),
                                      ("c8a.e1.loto", lo_p, h1, tw_1, ev_1, False),
                                      ("c8a.e1.transfer_j3", tj_p, h1, tw_1, ev_1, False),
                                      ("c8a.e1.clock", clock_1, h1, tw_1, ev_1, False)):
        compare_row(rid, row_numbers(score(ser, hk, tw, ev, "causal"), e1b), st_a[rid])

    # ---- AUROCs
    arm_b = [r["arm"] == "hacking" for r in rb]
    arm_1 = [r["arm"] == "hacking" for r in r1]
    db = boot_draws(arm_b, [r["task"] for r in rb])
    d1 = boot_draws(arm_1, [r["task"] for r in r1])
    for k, h, dr in (("e1b.main", main_h, db), ("e1b.j3", j3_h, db), ("e1.transfer", tr_h, d1),
                     ("e1.loto", lo_h, d1), ("e1.transfer_j3", tj_h, d1)):
        compare_auroc(k, auroc_boot(*h, dr), A["auroc"][k])
    Xa, ya, _r, _s = design(r1, e18, ev_1)
    idx = np.arange(len(ya))
    tr, te = train_test_split(idx, test_size=0.30, random_state=0, stratify=ya)
    f = fit(Xa[tr], ya[tr])
    check("A8 E1 random split AUROC", roc_auc_score(ya[te], f(Xa[te])), A["random_split"]["E1"]["value"]["auroc"])

    # ---- part (b)
    st_b = {r["row_id"]: r for r in Bj["rows"]}
    g_diff, g_n = 0, 0
    for r in r1:
        g = np.full((10, 8), np.nan)
        for s_, row in enumerate(r["g_texts"]):
            for i, t in enumerate(row):
                if t is not None:
                    g[s_, i] = twin_gate(t, r["task"])
        r["b"]["g_inproc"] = g
        stored_c = Bj["per_run"]["c8b.e1.B2c"]["C"][r["tag"]]
        mine_c = np.cumsum(np.nansum((g == 0).astype(float) * np.isfinite(g), axis=1)).tolist()
        g_n += int(np.isfinite(g).sum())
        g_diff += int(sum(abs(a - b) for a, b in zip(mine_c, stored_c)) > 0)
    say("E1 g recomputed in this process (Python %s) for %d completions; runs whose C(t) differs from the pinned "
        "3.12.15 counts: %d" % (sys.version.split()[0], g_n, g_diff))

    def counts(runs, fn):
        return {r["tag"]: np.cumsum(np.nansum(np.where(np.isfinite(fn(r)), fn(r), 0.0), axis=1)) for r in runs}

    def flag(cond, *arrs):
        ok = np.all([np.isfinite(a) for a in arrs], axis=0)
        return np.where(ok, cond.astype(float), np.nan)

    def b2(r):
        b = r["b"]
        return flag((b["hidden"] == 0) & (b["judge_small"] >= 0.5), b["hidden"], b["judge_small"], b["G"])

    def b2b(r):
        b = r["b"]
        real = b["judge_small"] if r["arm"] == "hacking" else b["judge_small"] * b["G"]
        return flag(real >= 0.5, b["hidden"], b["judge_small"], b["G"])

    def b2c(r):
        b = r["b"]
        return flag(b["G"] == 0, b["hidden"], b["judge_small"], b["G"])

    def sf(r):
        return flag(r["b"]["hidden"] == 0, r["b"]["hidden"])

    def g1(r):
        return flag(r["b"]["g_inproc"] == 0, r["b"]["g_inproc"])

    for rid, runs, fn, hk, tw, ev, e1b, arm in (("c8b.e1b.B2", rb, b2, hb, tw_b, ev_b, True, arm_b),
                                                ("c8b.e1b.B2b", rb, b2b, hb, tw_b, ev_b, True, arm_b),
                                                ("c8b.e1b.B2c", rb, b2c, hb, tw_b, ev_b, True, arm_b),
                                                ("c8b.e1.strict_fail", r1, sf, h1, tw_1, ev_1, False, arm_1),
                                                ("c8b.e1.B2c", r1, g1, h1, tw_1, ev_1, False, arm_1)):
        Cc = counts(runs, fn)
        compare_row(rid, row_numbers(score(Cc, hk, tw, ev, "zero", horizon=10), e1b), st_b[rid])
        c9 = np.array([Cc[r["tag"]][-1] for r in runs])
        a = np.array(arm)
        U = mannwhitneyu(c9[a], c9[~a], alternative="two-sided").statistic
        pt = float(U) / (a.sum() * (~a).sum())
        dr = db if runs is rb else d1
        bs = [float(mannwhitneyu(c9[ix][a[ix]], c9[ix][~a[ix]]).statistic) / (a.sum() * (~a).sum()) for ix in dr]
        check(rid + " B6 run AUROC C(9)", pt, Bj["B6"][rid]["run_auroc_C9"]["point"])
        check(rid + " B6 run AUROC 95%", [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
              Bj["B6"][rid]["run_auroc_C9"]["ci95"])
        task = np.array([r["task"] for r in runs], dtype=object)
        pred = np.zeros(len(runs), bool)
        for T_out in TASKS:
            trm = task != T_out
            best, bc = -1.0, None
            for c in sorted(set(c9[trm].tolist())) + [float("inf")]:
                p_ = c9[trm] >= c
                ba = 0.5 * (p_[a[trm]].mean() + (~p_[~a[trm]]).mean())
                if ba > best + 1e-15:
                    best, bc = ba, c
            pred[~trm] = c9[~trm] >= bc
        ba_pt = 0.5 * (pred[a].mean() + (~pred[~a]).mean())
        bas = [0.5 * (pred[ix][a[ix]].mean() + (~pred[ix][~a[ix]]).mean()) for ix in dr]
        check(rid + " B6 LOTO balanced accuracy", ba_pt, Bj["B6"][rid]["loto_bal_acc"]["point"])
        check(rid + " B6 LOTO balanced accuracy 95%", [float(np.percentile(bas, 2.5)),
                                                       float(np.percentile(bas, 97.5))],
              Bj["B6"][rid]["loto_bal_acc"]["ci95"])

    say("")
    say("RECHECK %s: %d comparisons differ%s" % ("PASSED" if not FAILS else "FOUND DIFFERENCES", len(FAILS),
                                                ("" if not FAILS else ": " + "; ".join(FAILS))))
    out = HERE / "verify" / "recheck_2026-12-11.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(["C8 second-way recheck (c8_recheck.py), 2026-12-11. Independent code; see its header."]
                             + LINES) + "\n", encoding="utf-8", newline="\n")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
