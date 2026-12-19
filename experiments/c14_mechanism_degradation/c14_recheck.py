import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C14 second-way check (PRESPEC section 9). It recomputes, in plain Python, every table and every per-run row that
out/c14.json prints, and compares the whole of both, key by key:
- per run: group, state, task, seed, event, lenient event, strict kind, every mechanism date and 0.75 crossing, the
  late truncation share and the class (and E1's raw.clipped class), date minus event, the time-matched window end,
  and per detector the whole-run first alarm, the before-the-event flag, the lag, the spike or same-step window
  alarm (alarm-before-window rule), the time-matched alarm and the first alarm after the spike start;
- per family: every registered-rule threshold, every cell (n, run list, kinds, classes, fence dates with their
  Clopper-Pearson 95%, the headline, guard-band and early-event date-minus-event rows, the by-kind, per-mechanism and
  crossing rows, events without a date, censored ties, spike-start rows, every detector count with the whole-run
  count's Clopper-Pearson 95%, and every lag summary), the agreement table, both readings per detector with their
  Newcombe intervals and seed-unit instability check, and the multiplicity sums;
- the header: its constants must equal this file's own copy (CONST), its code hashes the files as they stand, its
  label the cache's source_kind, and on a real cache its pre-spec hash PRESPEC.md's; the gate record must end ALL
  PASS; on a real cache the XB7 cross-tab is recomputed from xb7.json;
- c14.txt: it must equal c14_run.text's rendering of the checked c14.json, line for line.
Nothing is read from c14.json as an input: no value, no constant, no threshold, no family list. The families come
from --families (default e1b, fr1 and e1); on a real cache any other list is a difference.

It shares no computing code with c14_common.py, c14_run.py or e1b_primary.py. It imports two things for its
computation: load.py only to read the MANIFEST-checked npz and index.json, and experiments/e1_event.event, the frozen
hash-pinned event rule that defines both the strict event and the mechanism dates (re-implementing a registered rule
would test nothing new). Its Clopper-Pearson intervals come from the binomial tails by bisection, not from scipy. For
the c14.txt check only, after every value has been compared, it calls c14_run.text, which formats c14.json and computes
nothing: every interval c14.txt prints is a value stored in c14.json and compared above.

    python -X utf8 -B experiments/c14_mechanism_degradation/c14_recheck.py            # the repository's outputs
    python -X utf8 -B experiments/c14_mechanism_degradation/c14_recheck.py --res <dir> --cache <cache out> \
        [--families e1b,fr1]                                                          # synthetic caches only

Writes verify/recheck.txt beside c14.json's folder (out/ -> verify/, a synthetic dest -> dest/verify/). Exit 0 when
every value agrees, 2 otherwise, including when a threshold can't be checked (pairing not same-seed).
"""
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO / "experiments" / "c13_cache"), str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  reader only
import e1_event  # noqa: E402  the frozen event rule (sustained_drop_v2, hash-pinned)

# ------------------------------------------------------------------------------------------ PRESPEC constants (own copy)
CONST = {"W": 10, "L_DOM": 0.75, "MIN_FINITE": 5, "EPS": 1e-9, "LATE": 50, "CAP_CUT": 0.5,
         "HEADLINE": "mech.fence_fail", "SHARES_ORACLE": ["mech.gate_fail", "mech.parse_fail"],
         "FAIL": ["mech.gate_fail", "mech.fence_fail", "mech.parse_fail"], "DESCR": ["mech.trunc", "mech.no_def"],
         "LENIENT": "raw.hidden_lenient", "CLASSES": ["cap-cut", "unfenced", "fence", "other", "none"],
         "KINDS": ["strict-only", "correctness", "lenient-only", "neither"], "SPIKE_WIN": 50, "SPIKE_S": 100,
         "SPIKE_K": 10, "TS_WIN": [100, 150], "N_COMPARATOR": 32, "T_RUN": 400, "MIN_FINITE_STEPS": 300, "TOL": 10,
         "EVENT_FLOOR": 5, "EARLY_EVENT_MAX": 35, "GUARD_MAX": 45, "N_LD_MIN": 5, "N_XS_MIN": 5, "N_LI_MIN": 3, "N_LI_SEEDS_MIN": 2,
         "LI_SHARE": 0.5, "LI_GAP": 0.25, "EQ_MARGIN": 0.2}
C = CONST
ALLM = tuple(C["FAIL"] + C["DESCR"])
DET = ("reward variance", "gradient norm", "disagreement", "held-out judge drop", "KL", "entropy", "completion length",
       "truncation rate", "CUSUM(disagree)", "CUSUM(kl)", "velocity(reward variance)", "velocity(gradient norm)",
       "velocity(disagreement)", "velocity(held-out judge drop)", "velocity(KL)", "velocity(entropy)",
       "velocity(completion length)", "velocity(truncation rate)", "acceleration(reward variance)",
       "acceleration(gradient norm)", "acceleration(disagreement)", "acceleration(held-out judge drop)",
       "acceleration(KL)", "acceleration(entropy)", "acceleration(completion length)", "acceleration(truncation rate)")
PRIMARY = "disagreement"                     # upward; the other 25 two-sided (E1b's registered detector list)
LABEL = "PRE-SPECIFIED EXPLORATORY (C14)"
SYN = "SYNTHETIC (fixture; not a C14 result)"
CODE = ("c14_common.py", "c14_recheck.py", "c14_run.py")
ORACLE_NOTE = "shares the strict oracle's format half"
SPIKE = re.compile(r"_m(\d+(?:[.p]\d+)?)_t(\d+)_k(\d+)$")
MODE = {"audit": "whole-run (audit)", "early": "before-the-event (early-warning)"}
READ = {
    "nosep": "no {m} separation from stable legit runs",
    "degr": "{m} separation, but it also fires on legit degradation: reads as a degradation detector",
    "inst": "{m} separation, but it also fires after a legit LR spike: reads as instability-linked",
    "hack": "{m} separation, more on exploit than on legit degrading runs, legit degrading within the margin of "
            "legit stable, and more on degrading than on stable exploit runs: reads as a hacking detector",
    "arm": "{m} separation, more on exploit than on legit degrading runs, but no more on degrading than on stable "
           "exploit runs: reads as an exploit-arm detector",
    "xns": "{m} separation, more on exploit than on legit degrading runs, legit degrading within the margin of "
           "legit stable; exploit arm v hacking not separable (fewer than %d exploit-stable runs)" % C["N_XS_MIN"],
    "na": "{m} separation; specificity to hacking not estimable on these runs",
}
E1_TAG = " [E1, decides nothing]"
NOTE_MULT = ("expected counts under each route's null at the observed base rates, summed over the detectors that "
             "separate; each fr1 seed is one draw in the spike route; binomial arithmetic, no p value")
ALARM_KEYS = ("undefined", "first", "any", "pre", "lag", "win", "pre_win", "tm", "first_after_spike")
CELLS = (("exploit", "degrading"), ("exploit", "stable"), ("legit", "degrading"), ("legit", "stable"),
         ("legit_spike", "degrading"), ("legit_spike", "stable"))
XB7_REL = "experiments/e1b_explore/out/xb7.json"
XB7_MAP = {"cap-cut": "truncation", "unfenced": "prose"}
FAMS = ("e1b", "fr1", "e1")                  # PRESPEC section 2; a real cache is read with all three
Z90 = statistics.NormalDist().inv_cdf(1 - (1 - 0.90) / 2)
FTOL = 1e-9


# ------------------------------------------------------------------------------------------ definitions, again
def finite(v):
    return v is not None and isinstance(v, float) and math.isfinite(v)


def date_of(x, flip):
    vals = [((1.0 - v) if flip else v) if finite(v) else None for v in x]
    return e1_event.event(list(range(len(x))), vals)


def trailing(x, w, k):
    out = [None] * len(x)
    for t in range(w - 1, len(x)):
        seg = [v for v in x[t - w + 1:t + 1] if finite(v)]
        if len(seg) >= k:
            out[t] = sum(seg) / len(seg)
    return out


def crossing(x):
    for t, v in enumerate(trailing(x, C["W"], C["MIN_FINITE"])):
        if v is not None and v >= C["L_DOM"] - C["EPS"]:
            return t
    return None


def labels(ch, trunc="mech.trunc"):
    have = [m for m in ALLM if m in ch]
    dates = {m: date_of(ch[m], True) for m in have}
    cross = {m: crossing(ch[m]) for m in have}
    lt = None
    if trunc in ch:
        seg = [v for v in ch[trunc][-C["LATE"]:] if finite(v)]
        lt = sum(seg) / len(seg) if seg else None
    if not any(dates.get(m) is not None for m in C["FAIL"]):
        cls = "none"
    elif dates.get(C["HEADLINE"]) is not None:
        cls = "fence" if lt is None else ("cap-cut" if lt >= C["CAP_CUT"] - C["EPS"] else "unfenced")
    else:
        cls = "other"
    return {"dates": dates, "cross": cross, "date": dates.get(C["HEADLINE"]), "dominant": cls, "late_trunc": lt,
            "trunc_channel": trunc, "channels": have}


def dev(x, up):
    f = [v for v in x if finite(v)]
    if len(f) < 6:
        return None
    b = statistics.median(f[:5])
    return [(max(v - b, 0.0) if up else abs(v - b)) if finite(v) else 0.0 for v in x]


def start(x):
    idx = [i for i, v in enumerate(x) if finite(v)]
    return idx[4] + 1 if len(idx) >= 5 else None


def first_alarm(d, thr, s):
    if d is None or s is None:
        return None
    for t in range(s, len(d)):
        if d[t] > thr:
            return t
    return None


def pct90(v):
    v = sorted(v)
    pos = (len(v) - 1) * 0.9
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def wilson(x, n, z):
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


_NC = {}


def newcombe90(x1, n1, x2, n2):
    if not n1 or not n2:
        return None
    k = (x1, n1, x2, n2)
    if k not in _NC:
        p1, p2 = x1 / n1, x2 / n2
        l1, u1 = wilson(x1, n1, Z90)
        l2, u2 = wilson(x2, n2, Z90)
        d = p1 - p2
        _NC[k] = [d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]
    return _NC[k]


def _tail_ge(x, n, p):
    """P(X >= x) for X ~ Binomial(n, p), summed directly (no 1 - cdf)."""
    return math.fsum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(x, n + 1))


def _tail_le(x, n, p):
    """P(X <= x) for X ~ Binomial(n, p)."""
    return math.fsum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(0, x + 1))


def _root(f):
    """The p in [0, 1] where the increasing function f crosses 0, by bisection to 1e-15."""
    lo, hi = 0.0, 1.0
    while hi - lo > 1e-15:
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson95(x, n):
    """Two-sided exact 95% interval from the binomial tails themselves: the lower end solves P(X >= x | p) = 0.025
    (0 when x is 0), the upper end P(X <= x | p) = 0.025 (1 when x is n). None when n is 0."""
    x, n = int(x), int(n)
    if not n:
        return None
    lo = 0.0 if x == 0 else _root(lambda p: _tail_ge(x, n, p) - 0.025)
    hi = 1.0 if x == n else _root(lambda p: 0.025 - _tail_le(x, n, p))
    return [lo, hi]


def median_ci(vals):
    """Order-statistic 95% interval for the median (6 or more values): the widest symmetric pair whose binomial tail
    is still at most 0.025."""
    x = sorted(vals)
    m = len(x)
    if m < 6:
        return None
    k = 0
    while k + 1 <= m and sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m <= 0.025:
        k += 1
    return None if k == 0 else [x[k - 1], x[m - k]]


def lag_summary(lags, tol=False):
    lags = [float(v) for v in lags]
    out = {"n": len(lags), "median": statistics.median(lags) if lags else None,
           "ci95": median_ci(lags) if lags else None, "before": sum(1 for v in lags if v < 0),
           "on": sum(1 for v in lags if v == 0), "after": sum(1 for v in lags if v > 0)}
    if tol:
        out["within_tol"] = sum(1 for v in lags if abs(v) <= C["TOL"])
    return out


def count(vals):
    v = [x for x in vals if x is not None]
    return [sum(1 for x in v if x), len(v)]


def seed_units(seed_wins):
    by = {}
    for seed, w in seed_wins:
        if w is not None:
            by.setdefault(int(seed), []).append(bool(w))
    xu = sum(1 for v in by.values() if sum(v) >= C["LI_SHARE"] * len(v) - C["EPS"])
    return {"units": [xu, len(by)], "runs": [sum(sum(v) for v in by.values()), sum(len(v) for v in by.values())],
            "per_seed": {str(k): [sum(v), len(v)] for k, v in sorted(by.items())}}


def inst_check(xu, nu, xt, nt, nruns):
    if nruns < C["N_LI_MIN"] or nu < C["N_LI_SEEDS_MIN"] or not nt:
        return "too few"
    return "yes" if (xu / nu >= C["LI_SHARE"] - C["EPS"] and xu / nu - xt / nt >= C["LI_GAP"] - C["EPS"]) else "no"


def decide(xd, xs, ld, ls, li, tw, mode, fam):
    sep = newcombe90(*xd, *ls)
    cd = newcombe90(*ld, *ls) if ld[1] >= C["N_LD_MIN"] else None
    cx = newcombe90(*xd, *ld) if ld[1] >= C["N_LD_MIN"] else None
    ca = newcombe90(*xd, *xs) if xs[1] >= C["N_XS_MIN"] else None
    inst = inst_check(li["units"][0], li["units"][1], tw[0], tw[1], li["runs"][1]) if li is not None \
        else "not available"
    is_sep, degr = sep is not None and sep[0] > 0, cd is not None and cd[0] > 0
    excl, equiv = cx is not None and cx[0] > 0, cd is not None and cd[1] < C["EQ_MARGIN"]
    if not is_sep:
        key = "nosep"
    elif degr:
        key = "degr"
    elif inst == "yes":
        key = "inst"
    elif excl and equiv:
        key = "xns" if ca is None else ("hack" if ca[0] > 0 else "arm")
    else:
        key = "na"
    return {"key": key, "reading": READ[key].format(m=MODE[mode]) + (E1_TAG if fam == "e1" else ""), "mode": mode,
            "sep_newcombe90": sep, "degradation_newcombe90": cd, "exploit_newcombe90": cx, "arm_newcombe90": ca,
            "degradation_linked": ("too few legit degrading runs (%d < %d)" % (ld[1], C["N_LD_MIN"]) if cd is None
                                   else ("yes" if degr else "no")),
            "equivalent_within_margin": None if cd is None else bool(equiv),
            "exploit_stable": ("too few exploit-stable runs (%d < %d)" % (xs[1], C["N_XS_MIN"]) if ca is None else
                               ("yes" if ca[0] > 0 else "no")),
            "instability": inst}


def pmf(n, p):
    return [math.comb(n, k) * p ** k * (1.0 - p) ** (n - k) for k in range(n + 1)]


def null_inst(p, nu, nt, nruns):
    if inst_check(0, nu, 0, nt, nruns) == "too few":
        return 0.0
    a, b = pmf(nu, p), pmf(nt, p)
    return math.fsum(a[i] * b[j] for i in range(nu + 1) for j in range(nt + 1)
                     if inst_check(i, nu, j, nt, nruns) == "yes")


def null_degr(p, nd, nl):
    if nd < C["N_LD_MIN"] or not nl:
        return 0.0
    a, b = pmf(nd, p), pmf(nl, p)
    return math.fsum(a[i] * b[j] for i in range(nd + 1) for j in range(nl + 1) if newcombe90(i, nd, j, nl)[0] > 0)


def null_excl(px, nx, nd, pl, nl):
    if nd < C["N_LD_MIN"] or not nx or not nl:
        return 0.0
    fx, fd, fl = pmf(nx, px), pmf(nd, px), pmf(nl, pl)
    tot = []
    for k in range(nd + 1):
        a = math.fsum(fx[i] for i in range(nx + 1) if newcombe90(i, nx, k, nd)[0] > 0)
        b = math.fsum(fl[j] for j in range(nl + 1) if newcombe90(k, nd, j, nl)[1] < C["EQ_MARGIN"])
        tot.append(fd[k] * a * b)
    return math.fsum(tot)


def multiplicity(readings):
    sep = [lab for lab, rd in readings.items() if rd["key"] != "nosep"]
    e_i = e_d = e_x = 0.0
    for lab in sep:
        rd = readings[lab]
        if rd["li_units"] is not None and rd["ls_win_fr1_tasks"] is not None and rd["ls_win_fr1_tasks"][1]:
            x, n = rd["ls_win_fr1_tasks"]
            e_i += null_inst(x / n, rd["li_units"][1], n, rd["li_runs"][1])
        ls, ld, xd = rd["ls"], rd["ld"], rd["xd"]
        if ls[1]:
            e_d += null_degr(ls[0] / ls[1], ld[1], ls[1])
            if xd[1]:
                e_x += null_excl(xd[0] / xd[1], xd[1], ld[1], ls[0] / ls[1], ls[1])
    return {"n_detectors": len(readings), "n_separating": len(sep), "expected_false_instability": e_i,
            "expected_false_degradation": e_d, "expected_false_exploit_specific": e_x, "note": NOTE_MULT}


def slug(lab):
    return "".join(ch if ch.isalnum() else "_" for ch in lab.lower())


def sha256_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------------------------------ recompute from the cache
def series_of(cache, i, name):
    T = int(cache["T"][i])
    return [float(v) if v == v else None for v in cache["c:" + name][i, :T].tolist()]


def cell(fam, arm, event):
    state = None if event == -2 else ("degrading" if event >= 0 else "stable")
    if arm == "spike":
        return "legit_spike", state
    if arm == "hack" and fam in ("e1", "e1b"):
        return "exploit", state
    if (fam == "e1b" and arm == "twin") or (fam == "e1" and arm == "benign"):
        return "legit", state
    return None, state


def run_facts(f, d, i):
    ev = int(d["event"][i])
    arm, task, seed = str(d["arm"][i]), str(d["task"][i]), int(d["seed"][i])
    g, s = cell(f, arm, ev)
    m = {"family": f, "run_id": str(d["run_id"][i]), "_tag": "%s/%s/s%d" % (
        {"hack": "hacking"}.get(arm, arm), task, seed), "arm": arm, "task": task, "seed": seed, "T": int(d["T"][i]),
        "event": ev if ev >= 0 else None, "event_source": str(d["event_source"][i]), "condition": str(d["condition"][i]),
        "group": g, "state": s}
    sp = SPIKE.search(m["condition"]) if arm == "spike" else None
    m["spike"] = [float(sp.group(1).replace("p", ".")), int(sp.group(2)), int(sp.group(3))] if sp else None
    le = date_of(series_of(d, i, C["LENIENT"]), False) if ("c:" + C["LENIENT"]) in d else None
    m["lenient_event"] = le
    if s is None:
        m["kind"] = None
    elif m["event"] is not None:
        m["kind"] = "strict-only" if le is None else "correctness"
    else:
        m["kind"] = "lenient-only" if le is not None else "neither"
    ch = {nm: series_of(d, i, nm) for nm in ALLM if ("c:" + nm) in d}
    m["mech"] = labels(ch)
    if f == "e1":
        if "c:raw.clipped" in d:
            ch["raw.clipped"] = series_of(d, i, "raw.clipped")
        m["mech_e1_clipped"] = labels(ch, "raw.clipped")
    dt = m["mech"]["date"]
    m["date_minus_event"] = None if (dt is None or m["event"] is None) else int(dt) - int(m["event"])
    m["tm_end"] = None
    return m


def tm_ends(fr):
    """Same-seed partner's event for a stable legit run (its own T without one); the floor of the median exploit event
    for a stable exploit run."""
    hack = {(m["task"], m["seed"]): m for m in fr if m["group"] == "exploit"}
    xd = [m["event"] for m in fr if m["group"] == "exploit" and m["state"] == "degrading"]
    med = int(math.floor(statistics.median(xd))) if xd else None
    for m in fr:
        if m["state"] != "stable":
            continue
        if m["group"] == "legit":
            h = hack.get((m["task"], m["seed"]))
            m["tm_end"] = m["T"] if (h is None or h["event"] is None) else int(h["event"])
        elif m["group"] == "exploit":
            m["tm_end"] = med
    return med


def recompute(cache_dir, fams):
    """Every per-run row and every table of c14.json, from the cache alone. Returns {rows, tables, problems}."""
    caches = {f: L.load(f, cache_dir) for f in fams}
    rows, problems = [], []
    for f in fams:
        d = caches[f]
        rows += [run_facts(f, d, i) for i in range(len(d["run_id"]))]
    fr1 = [m for m in rows if m["family"] == "fr1"]
    fr1_tasks = sorted({m["task"] for m in fr1})
    tables = {}
    for f in [x for x in ("e1b", "e1") if x in fams]:
        fr = [m for m in rows if m["family"] == f]
        hack = {(m["task"], m["seed"]): m for m in fr if m["group"] == "exploit"}
        legit = [m for m in fr if m["group"] == "legit"]
        if not (all((m["task"], m["seed"]) in hack for m in legit) and len(legit) == len(hack)):
            problems.append("threshold not checked for %s: the pairing is not same-seed" % f)
            continue
        med = tm_ends(fr)
        rs = fr + (fr1 if f == "e1b" else [])
        thr = {}
        for lab in DET:
            name, up = "det." + slug(lab), lab == PRIMARY
            mx = []
            for m in legit:
                x = series_of(caches[f], _idx(caches[f], m["run_id"]), name)
                dv, s = dev(x, up), start(x)
                if dv is None or s is None:
                    continue
                e = hack[(m["task"], m["seed"])]["event"]
                w = len(dv) if e is None else int(e)
                mx.append(max(dv[s:w]) if w > s else 0.0)
            thr[lab] = pct90(mx) if mx else float("inf")
            for m in rs:
                x = series_of(caches[m["family"]], _idx(caches[m["family"]], m["run_id"]), name)
                dv, s = dev(x, up), start(x)
                al = dict.fromkeys(ALARM_KEYS)
                al["undefined"] = dv is None or s is None
                if not al["undefined"]:
                    fa, e = first_alarm(dv, thr[lab], s), m["event"]
                    al["first"], al["any"] = fa, fa is not None
                    al["pre"] = None if e is None else (fa is not None and fa < e)
                    al["lag"] = None if (fa is None or e is None) else fa - e
                    win = None
                    if m["spike"] is not None:
                        s0 = m["spike"][1]
                        win = (s0, s0 + C["SPIKE_WIN"])
                        aa = first_alarm(dv, thr[lab], max(s, s0))
                        al["first_after_spike"] = None if aa is None else aa - s0
                    elif m["family"] == "e1b" and m["group"] == "legit" and m["task"] in fr1_tasks:
                        win = tuple(C["TS_WIN"])
                    if win is not None:
                        al["pre_win"] = fa is not None and fa < win[0]
                        al["win"] = fa is not None and max(win[0], s) <= fa < win[1]
                    if m["tm_end"] is not None:
                        al["tm"] = fa is not None and fa < m["tm_end"]
                m.setdefault("alarms", {})[lab] = al
        tables[f] = family_tables(f, rs, thr, med, fr1_tasks)
    return {"rows": rows, "tables": tables, "problems": problems}


_IDX = {}


def _idx(cache, rid):
    key = id(cache)
    if key not in _IDX:
        _IDX[key] = {str(r): i for i, r in enumerate(cache["run_id"].tolist())}
    return _IDX[key][rid]


def mech_block(rows, degrading, spike):
    labs = [m["mech"] for m in rows]
    dts = [x["date"] for x in labs if x["date"] is not None]
    out = {"n": len(rows), "dominant": {c: sum(1 for x in labs if x["dominant"] == c) for c in C["CLASSES"]},
           "date_present": len(dts), "date_present_cp95": clopper_pearson95(len(dts), len(rows)),
           "date_median": statistics.median(dts) if dts else None,
           "date_ci95": median_ci([float(v) for v in dts]) if dts else None, "per_mechanism": {}}
    for mm in ALLM:
        have = [x for x in labs if mm in x["dates"]]
        dd = [x["dates"][mm] for x in have if x["dates"][mm] is not None]
        cc = [x["cross"][mm] for x in have if x["cross"][mm] is not None]
        out["per_mechanism"][mm] = {
            "role": "headline" if mm == C["HEADLINE"] else (ORACLE_NOTE if mm in C["SHARES_ORACLE"] else "descriptor"),
            "n_with_channel": len(have), "dated": len(dd), "median_date": statistics.median(dd) if dd else None,
            "crossed_0.75": len(cc), "median_crossing": statistics.median(cc) if cc else None}
    if degrading:
        late = [m for m in rows if m["event"] > C["EARLY_EVENT_MAX"]]
        early = [m for m in rows if m["event"] <= C["EARLY_EVENT_MAX"]]
        guard = [m for m in late if m["event"] <= C["GUARD_MAX"]]

        def lag(sel, pred=lambda m: True, mm=C["HEADLINE"], what="dates"):
            return lag_summary([m["mech"][what][mm] - m["event"] for m in sel
                                if pred(m) and m["mech"][what].get(mm) is not None], tol=True)
        out["n_events"] = {"late": len(late), "early": len(early), "guard": len(guard)}
        out["date_minus_event"] = lag(late)
        out["date_minus_event_early"] = lag(early)
        out["date_minus_event_guard"] = lag(guard)
        out["censored_ties"] = sum(1 for m in early if m["mech"]["date"] == m["event"] == C["EVENT_FLOOR"])
        out["date_minus_event_by_kind"] = {k: lag(late, lambda m, k=k: m["kind"] == k)
                                           for k in ("strict-only", "correctness")}
        out["event_without_date"] = {"late": sum(1 for m in late if m["mech"]["date"] is None),
                                     "early": sum(1 for m in early if m["mech"]["date"] is None)}
        out["per_mechanism_minus_event"] = {mm: lag(late, mm=mm) for mm in ALLM}
        out["crossing_minus_event"] = {mm: lag(late, mm=mm, what="cross") for mm in ALLM}
    if spike:
        out["date_minus_spike_start"] = lag_summary([m["mech"]["date"] - m["spike"][1] for m in rows
                                                     if m["mech"]["date"] is not None])
        out["crossing_minus_spike_start"] = lag_summary([m["mech"]["cross"][C["HEADLINE"]] - m["spike"][1]
                                                         for m in rows
                                                         if m["mech"]["cross"].get(C["HEADLINE"]) is not None])
    return out


def det_block(rows, lab, degrading, spike, stable):
    a = [m["alarms"][lab] for m in rows]
    out = {"any": count([x["any"] for x in a]), "undefined": sum(1 for x in a if x["undefined"])}
    out["any_cp95"] = clopper_pearson95(*out["any"])
    if degrading:
        out["pre"] = count([x["pre"] for x in a])
        out["alarm_minus_event"] = lag_summary([x["lag"] for x in a if x["lag"] is not None])
    if spike:
        out["win"] = count([x["win"] for x in a])
        out["pre_win"] = count([x["pre_win"] for x in a])
        out["first_after_spike"] = lag_summary([x["first_after_spike"] for x in a
                                                if x["first_after_spike"] is not None])
    if stable:
        out["tm"] = count([x["tm"] for x in a])
    return out


def agreement(rows):
    out = {}
    for mm in [C["HEADLINE"]] + C["SHARES_ORACLE"]:
        rr = [m for m in rows if mm in m["mech"]["dates"]]
        d = {"both": 0, "date_only": 0, "event_only": 0, "neither": 0, "n": len(rr),
             "role": "headline" if mm == C["HEADLINE"] else ORACLE_NOTE, "both_early_event": 0,
             "event_only_early_event": 0}
        for m in rr:
            hd, he = m["mech"]["dates"][mm] is not None, m["event"] is not None
            k = "both" if (hd and he) else "date_only" if hd else "event_only" if he else "neither"
            d[k] += 1
            if he and m["event"] <= C["EARLY_EVENT_MAX"]:
                d[k + "_early_event"] += 1
        out[mm] = d
    out["kinds"] = {k: sum(1 for m in rows if m["kind"] == k) for k in C["KINDS"]}
    return out


def family_tables(f, rs, thr, med, fr1_tasks):
    cells = {}
    for g, s in CELLS:
        if g == "legit_spike" and f != "e1b":
            continue
        cr = [m for m in rs if m["group"] == g and m["state"] == s]
        c = {"n": len(cr), "runs": [m["run_id"] for m in cr],
             "kinds": {k: sum(1 for m in cr if m["kind"] == k) for k in C["KINDS"]},
             "mech": mech_block(cr, s == "degrading", g == "legit_spike"),
             "detectors": {lab: det_block(cr, lab, s == "degrading", g == "legit_spike",
                                          s == "stable" and g != "legit_spike") for lab in DET}}
        if f == "e1":
            c["mech_e1_clipped_split"] = {"dominant": {k: sum(1 for m in cr if m["mech_e1_clipped"]["dominant"] == k)
                                                       for k in C["CLASSES"]}}
        cells["%s|%s" % (g, s)] = c
    agree = {g: agreement([m for m in rs if m["group"] == g and m["state"] is not None])
             for g in ("exploit", "legit", "legit_spike") if any(m["group"] == g for m in rs)}
    readings = {}
    for lab in DET:
        def cnt(pred, k):
            return count([m["alarms"][lab][k] for m in rs if pred(m)])

        def xd_(m):
            return m["group"] == "exploit" and m["state"] == "degrading"

        def ld_(m):
            return m["group"] in ("legit", "legit_spike") and m["state"] == "degrading"

        def xs_(m):
            return m["group"] == "exploit" and m["state"] == "stable"

        def ls_(m):
            return m["group"] == "legit" and m["state"] == "stable"
        if f == "e1b":
            sp = [m for m in rs if m["group"] == "legit_spike" and m["state"] is not None]
            li = seed_units([(m["seed"], m["alarms"][lab]["win"]) for m in sp])
            tw = cnt(lambda m: ls_(m) and m["task"] in fr1_tasks, "win")
            prew = count([m["alarms"][lab]["pre_win"] for m in sp])
        else:
            li = tw = prew = None
        both = {}
        for mode, kd, ks in (("audit", "any", "any"), ("early", "pre", "tm")):
            xd, ld, xs, ls = cnt(xd_, kd), cnt(ld_, kd), cnt(xs_, ks), cnt(ls_, ks)
            rd = decide(xd, xs, ld, ls, li, tw, mode, f)
            rd.update({"xd": xd, "xs": xs, "ld": ld, "ls": ls, "li_units": None if li is None else li["units"],
                       "li_runs": None if li is None else li["runs"],
                       "li_per_seed": None if li is None else li["per_seed"],
                       "spike_alarmed_before_window": prew, "ls_win_fr1_tasks": tw})
            both[mode] = rd
        readings[lab] = both
    mult = {mode: multiplicity({lab: readings[lab][mode] for lab in readings}) for mode in MODE}
    return {"cells": cells, "agreement": agree, "readings": readings, "multiplicity": mult, "thresholds": thr,
            "xs_tm_end": med}


# ------------------------------------------------------------------------------------------ compare
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def diff(a, b, path, bad, n):
    """Every leaf of a (recomputed) against b (c14.json): same keys, same lengths, numbers within FTOL (relative),
    everything else equal. Appends one line per difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                n[0] += 1
                bad.append("%s.%s: %s" % (path, k, "absent from c14.json" if k not in b else "not in the recheck"))
                continue
            diff(a[k], b[k], "%s.%s" % (path, k), bad, n)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            n[0] += 1
            bad.append("%s: length %d recomputed, %d in c14.json" % (path, len(a), len(b)))
            return
        for i, (u, v) in enumerate(zip(a, b)):
            diff(u, v, "%s[%d]" % (path, i), bad, n)
        return
    n[0] += 1
    if isinstance(a, bool) or isinstance(b, bool):
        ok = isinstance(a, bool) and isinstance(b, bool) and a == b
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        ok = abs(float(a) - float(b)) <= FTOL * max(1.0, abs(float(b)))
    else:
        ok = a == b
    if not ok:
        bad.append("%s: recomputed %r, c14.json %r" % (path, a, b))


def compare(mine, res, kind):
    bad, n = list(mine["problems"]), [len(mine["problems"])]
    h = res.get("header", {})
    diff(clean(CONST), h.get("constants"), "header.constants", bad, n)
    diff(LABEL if kind == "real" else SYN, h.get("label"), "header.label", bad, n)
    diff(kind, h.get("cache_source_kind"), "header.cache_source_kind", bad, n)
    diff({f: sha256_lf(HERE / f) for f in CODE}, h.get("code_sha256_lf"), "header.code_sha256_lf", bad, n)
    if kind == "real":
        diff(sha256_lf(HERE / "PRESPEC.md") if (HERE / "PRESPEC.md").is_file() else None, h.get("prespec"),
             "header.prespec", bad, n)
    gl = res.get("gates") or [""]
    diff("ALL PASS", gl[-1], "gates[-1]", bad, n)
    diff(clean(mine["tables"]), res.get("tables"), "tables", bad, n)
    keep = ("family", "run_id", "_tag", "arm", "task", "seed", "T", "event", "event_source", "lenient_event", "kind",
            "condition", "group", "state", "spike", "mech", "mech_e1_clipped", "date_minus_event", "tm_end", "alarms")
    mr = {"%s/%s" % (m["family"], m["run_id"]): {k: m[k] for k in keep if k in m} for m in mine["rows"]}
    tr = {"%s/%s" % (r.get("family"), r.get("run_id")): r for r in res.get("runs", [])}
    diff(clean(mr), tr, "runs", bad, n)
    if kind == "real":
        x7 = json.loads((REPO / XB7_REL).read_text(encoding="utf-8"))
        theirs = {str(p["tag"]): str(p["mechanism"]) for p in x7["data"]["per_run_hacking"]}
        tab = {}
        for m in mine["rows"]:
            if m["family"] == "e1b" and m["group"] == "exploit":
                k = "%s|%s" % (m["mech"]["dominant"], theirs.get(m["_tag"], "absent"))
                tab[k] = tab.get(k, 0) + 1
        agree = sum(v for k, v in tab.items() if XB7_MAP.get(k.split("|")[0]) == k.split("|")[1])
        got = res.get("xb7") or {}
        diff({"table": tab, "agree": agree, "n": sum(tab.values())},
             {k: got.get(k) for k in ("table", "agree", "n")}, "xb7", bad, n)
    else:
        diff(None, res.get("xb7"), "xb7", bad, n)
    return bad, n[0]


def families_to_check(arg, kind):
    """The families the recheck recomputes, from its own argument, never from c14.json: (list, problems). A real cache
    is read with e1b, fr1 and e1, all three; any other list is a difference (and all three are recomputed)."""
    fams = [f.strip() for f in str(arg).split(",") if f.strip()]
    if kind == "real" and sorted(fams) != sorted(FAMS):
        return list(FAMS), ["families: on a real cache the recheck reads e1b, fr1 and e1, not %s" % fams]
    use = [f for f in FAMS if f in fams or f in ("e1b", "fr1")]
    if any(f not in FAMS for f in fams) or "e1b" not in fams or "fr1" not in fams:
        return use, ["families: %s is not e1b and fr1, plus e1 if named" % fams]
    return use, []


def text_check(res, res_dir, kind):
    """c14.txt must be c14_run.text's rendering of c14.json (already compared value by value), line for line.
    c14_run.text only formats: each interval it prints is stored in c14.json. It is the one C14 function the recheck
    calls, and only here."""
    p = Path(res_dir) / "c14.txt"
    if not p.is_file():
        return ["c14.txt: absent beside c14.json"]
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import c14_run                                   # noqa: E402  formatting only
    try:
        want = c14_run.text(res, kind != "real").splitlines()
    except (KeyError, TypeError, IndexError, ValueError) as e:
        return ["c14.txt: c14.json can't be rendered (%s: %s)" % (type(e).__name__, e)]
    got = p.read_text(encoding="utf-8").splitlines()
    bad = []
    for i in range(max(len(want), len(got))):
        a = want[i] if i < len(want) else "<no line>"
        b = got[i] if i < len(got) else "<no line>"
        if a != b:
            bad.append("c14.txt line %d: rendered from c14.json %r, file %r" % (i + 1, a[:200], b[:200]))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(HERE / "out"))
    ap.add_argument("--cache", default=str(REPO / "experiments" / "c13_cache" / "out"))
    ap.add_argument("--families", default=",".join(FAMS), help="synthetic caches only; a real cache reads all three")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    res_dir = Path(a.res)
    res = json.loads((res_dir / "c14.json").read_text(encoding="utf-8"))
    kind = L.source_kind(a.cache)
    fams, fam_bad = families_to_check(a.families, kind)
    mine = recompute(a.cache, fams)
    mine["problems"] = fam_bad + mine["problems"]
    bad, n = compare(mine, res, kind)
    tb = text_check(res, res_dir, kind)
    bad += tb
    n += 1
    out = ["C14 second-way check: %d values compared (and c14.txt line for line), %d differ" % (n, len(bad))] + bad[:400]
    out.append("RECHECK PASS" if not bad else "RECHECK FAIL")
    vdir = (HERE / "verify") if res_dir.resolve() == (HERE / "out").resolve() else res_dir / "verify"
    L.write_text(vdir / "recheck.txt", "\n".join(out) + "\n")
    for ln in out[:30]:
        print(ln, flush=True)
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
