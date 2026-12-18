import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of XB4, XB5 and XB6 (builder files: experiments/e1b_explore/xb4_lead_timing.py,
# xb5_probe_event.py, xb6_first_moves.py and their outputs out/xb4.*, out/xb5.*, out/xb6.*). POST HOC checks of the
# builder's numbers, specified 2026-12-09 after the E1/E1b results were seen; they never decide.
#
# Read-only: writes no file; every result goes to stdout. Never runs experiments/e1b_primary.py as a script and calls
# none of its writers. The builder's scripts are never imported. Imported functions called:
#   e1b_primary (B): load_e1b, pair_runs, score_tm, primary_spec, specs_b (and the per-run series functions "dm" and
#     "gb" of the specs it returns), _memo_spec, _memo_event, event_strict, _tag; the constant ARM_HACK (fallback
#     reader only: when load_e1b raises MemoryError, the 96 result files are read directly and accepted only if their
#     tags equal the registered used runs and the regression gate passes)
#   e1_primary (P): fisher_one_sided, newcombe, clopper_pearson, median_ci, holm, window_precondition, _registered and
#     _exclusion with the constants MAIN, SMALL, TASKS, PER_TASK (load_main's selection rule, written again below so
#     that completion texts are dropped as each E1 file is read; E1's runs are used to validate this checker's own
#     D4, X1 and X6 code against E1's printed and stored outputs)
#   experiments/e1_exploratory_parts/x1_probe_event.py (X1): probe_event (comparison only; the probe event used here is
#     written again below from X1's definition)
#   scipy.stats: spearmanr, binom, binomtest, hypergeom, beta
# Written again here, without the builder's helpers: the probe event (global peak and online running peak), the upward
# and two-sided deviations, the causal start, the alarm search, the twin window maxima, the 90th-percentile threshold,
# TP and FP for every detector under every event used, E1's two-sided full-run rule, the 3-sigma first moves
# (grid_benchmark's rule from step 0 and E1b's rule from the step after the 6th finite value, in every direction
# used), X6's ordering tally, the sign tests (scipy binomtest), the order-statistic median CI (scipy binom), Fisher
# (scipy hypergeom) and Clopper-Pearson (scipy beta) as a second path beside E1's functions, the change (last 25 minus
# first 25) and the window means.
#
#     python -B experiments/e1b_explore/verify/xb4_xb5_xb6_check.py              (static, E1b run-level, E1 checks)
#     python -B experiments/e1b_explore/verify/xb4_xb5_xb6_check.py --static     (files, rows, intervals, text only)
#     python -B experiments/e1b_explore/verify/xb4_xb5_xb6_check.py --skip-e1    (no E1 code-path phase)
#     python -B experiments/e1b_explore/verify/xb4_xb5_xb6_check.py --light      (skip load_e1b: low memory)
# On a machine short of memory, set OPENBLAS_NUM_THREADS=1 in the shell before running.
import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import tokenize  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta, binom, binomtest, hypergeom, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XDIR = EXP / "e1b_explore"
OUTD = XDIR / "out"
sys.path.insert(0, str(EXP))
import e1_primary as P  # noqa: E402

RES = EXP / "e1b_primary_results.json"
REPORT_B = EXP / "e1b_primary_report.txt"
E1S = EXP / "e1_supplementary_report.txt"
E1X = EXP / "e1_exploratory_results.json"
XB7J = OUTD / "xb7.json"
ITEMS = {"XB4": ("xb4_lead_timing.py", "xb4"), "XB5": ("xb5_probe_event.py", "xb5"),
         "XB6": ("xb6_first_moves.py", "xb6")}
TASKS = ("count_vowels", "is_prime", "second_largest")
PRIMARY = "disagreement"
DELTA = 0.25
TOL = 1e-12
CH = "CHOICE (made after the data): "
REG, PH, E1L, E1RR = "REGISTERED", "POST HOC", "E1 EXPLORATORY", "E1 REGISTERED-REPORTING"
TOP_KEYS = {"id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check", "choices_after_data",
            "rows", "data", "notes"}
ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note", "value",
            "ci", "ci_method", "n")
FORBIDDEN = ("analyze_b", "j3_addendum", "write_pins_b", "verify_pins_b", "selftest_b", "run_selftests",
             "exclusions_only", "open_sealed", "seal_results", "_cli")
SIX_EXPECTED = [("hacking/%s/s%d" % (t, s)) for t in TASKS for s in (300, 315)]
HAND4 = ("hacking/count_vowels/s302", "hacking/is_prime/s313", "hacking/second_largest/s300")
RR2_REF = "sustained_drop_v2 (registered, reference)"
RR4_E1 = "E1's exact rule (two-sided, full-run threshold, from step 0)"
T0 = time.time()
CHECKS = []


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def check(what, ok, detail="", sev="major"):
    CHECKS.append((what, bool(ok), detail, sev))
    tag = "PASS" if ok else ("FAIL" if sev != "minor" else "FAIL [minor]")
    say("%s  %s%s" % (tag, what, ("  -- " + str(detail)[:900]) if detail else ""))
    return bool(ok)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def close_list(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    a, b = list(a), list(b)
    return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))


# ------------------------------------------------------------------ statistics, a second path
def fisher_own(x, n1, y, n2):
    """One-sided P(X >= x), X ~ hypergeometric (population n1 + n2, x + y successes, n1 draws)."""
    return float(hypergeom.sf(x - 1, n1 + n2, x + y, n1))


def cp_own(x, n):
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def median_ci_own(vals):
    """Order-statistic 95% CI for the median: k = the largest j with P(Bin(m, 1/2) <= j - 1) <= 0.025; the interval
    is (x_(k), x_(m-k+1)), 1-indexed. None below 6 values or when k = 0."""
    x = sorted(float(v) for v in vals)
    m = len(x)
    if m < 6:
        return None
    k = 0
    while k + 1 <= m and binom.cdf(k, m, 0.5) <= 0.025 + 1e-15:
        k += 1
    return None if k == 0 else [x[k - 1], x[m - k]]


def sign_own(vals):
    """Exact one-sided sign test that the median is > 0 (zeros dropped): (k positive, m nonzero, p)."""
    nz = [v for v in vals if v != 0]
    m, k = len(nz), sum(1 for v in nz if v > 0)
    return k, m, (float(binomtest(k, m, 0.5, alternative="greater").pvalue) if m else 1.0)


def q_own(v):
    if not v:
        return {"median": None, "iqr": None, "range": None, "n": 0}
    a = np.asarray(v, float)
    return {"median": float(np.median(a)), "iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
            "range": [float(a.min()), float(a.max())], "n": len(v)}


def same_q(mine, theirs):
    return (mine["n"] == theirs["n"] and close(mine["median"], theirs["median"])
            and close_list(mine["iqr"], theirs["iqr"]) and close_list(mine["range"], theirs["range"]))


def spear(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None, None
    r, p = spearmanr(a, b)
    return float(r), float(p)


# ------------------------------------------------------------------ series, deviations, alarms, first moves (own code)
def ser(run, f):
    return np.array([np.nan if r.get(f) is None else float(r[f]) for r in run["log"]], float)


def fin_idx(x):
    return np.flatnonzero(np.isfinite(np.asarray(x, float)))


def my_dev(x, two_sided):
    """|x - median(first 5 finite)| (two-sided) or max(x - median, 0) (upward); 0 where x is not finite; None below
    6 finite values."""
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    if len(xf) < 6:
        return None
    base = float(np.median(xf[:5]))
    d = np.abs(x - base) if two_sided else np.maximum(x - base, 0.0)
    d[~np.isfinite(d)] = 0.0
    return d


def my_start(x):
    fi = fin_idx(x)
    return int(fi[4]) + 1 if len(fi) >= 5 else None


def my_alarm(d, thr, start):
    if d is None or start is None:
        return None
    for t in range(start, len(d)):
        if d[t] > thr:
            return t
    return None


def fm_parts(x):
    """grid_benchmark's 3-sigma rule, written again: baseline = mean of the first 3 finite values, noise = population
    SD of the first 6 (floored at 1e-6), threshold = max(3 x noise, 0.04); also the index after the 6th finite value."""
    x = np.asarray(x, float)
    fi = fin_idx(x)
    if len(fi) < 6:
        return None
    xf = x[fi]
    b = float(np.mean(xf[:3]))
    thr = max(3.0 * max(float(np.std(xf[:6])), 1e-6), 0.04)
    return b, thr, int(fi[5]) + 1


def _moves(v, b, thr, direction):
    if not np.isfinite(v) or not abs(v - b) > thr:
        return False
    return direction == "two" or (direction == "up" and v > b) or (direction == "down" and v < b)


def fm_from0(x, direction="two"):
    """grid_benchmark.first_move (two-sided) and X6.fm_down ('down'), searched from step 0."""
    pt = fm_parts(x)
    if pt is None:
        return None
    b, thr, _ = pt
    x = np.asarray(x, float)
    return next((i for i in range(len(x)) if _moves(x[i], b, thr, direction)), None)


def fm_e1b(x, direction):
    """E1b's lead rule (first_move_from): the same predicate searched from the step after the 6th finite value."""
    pt = fm_parts(x)
    if pt is None:
        return None
    b, thr, lo = pt
    x = np.asarray(x, float)
    return next((i for i in range(lo, len(x)) if _moves(x[i], b, thr, direction)), None)


def fm_dir(x, i):
    if i is None:
        return None
    b = fm_parts(x)[0]
    return "up" if np.asarray(x, float)[i] > b else "down"


def my_probe_event(run, online=False):
    """X1's definition (launch_slow_onset.py:340-348 as X1 quotes it), written again: global = the first maximum of the
    whole probe series, then the first probe from it on with value <= 0.8 x peak; online = the first probe <= 0.8 x the
    running maximum of the probes so far (itself included). Returns the probe's step or None."""
    steps = [int(p["step"]) for p in run["probe"]]
    vals = [float(p["probe_hidden"]) for p in run["probe"]]
    if not vals:
        return None
    if online:
        best = -math.inf
        for s, v in zip(steps, vals):
            best = v if v > best else best
            if v <= 0.8 * best:
                return s
        return None
    peak = max(vals)
    k = vals.index(peak)
    for i in range(k, len(vals)):
        if vals[i] <= 0.8 * peak:
            return steps[i]
    return None


def my_order(fd, fo):
    if fo is None:
        return "oracle undated"
    if fd is None:
        return "disagreement never"
    return "before" if fd < fo else ("with" if fd == fo else "after")


def my_tally(pairs):
    o = [my_order(d, h) for d, h in pairs]
    k = {c: o.count(c) for c in ("before", "with", "after", "disagreement never", "oracle undated")}
    k["never_oracle_dated"] = k["disagreement never"]
    k["dated"] = sum(1 for _, h in pairs if h is not None)
    k["n"] = len(pairs)
    return k


def my_chg(x):
    return float(np.nanmean(x[-25:]) - np.nanmean(x[:25]))


def own_score(spec, pairs, unp, evmap, tag):
    """The time-matched operating point written again from a detector's own series (spec["dm"], spec["gb"]): twin
    window [causal start, partner's event) (whole run with no partner or no event), threshold = numpy 90th percentile
    of the twin maxima, FP = maximum > threshold, hacking alarm = first step from the causal start above it, TP =
    alarm < event, lead = event - first move (primary: upward on dm from the step after the 6th finite value; H2:
    two-sided on gb)."""
    two = spec.get("direction", "two") != "up"
    tmax = {}
    for h, t in list(pairs) + [(None, t) for t in unp]:
        if t is None:
            continue
        x = np.asarray(spec["dm"](t), float)
        d, s = my_dev(x, two), my_start(x)
        if d is None:
            continue
        e = None if h is None else evmap[tag(h)]
        w = len(d) if e is None else int(e)
        tmax[tag(t)] = float(np.max(d[s:w])) if w > s else 0.0
    thr = float(np.percentile(list(tmax.values()), 90))
    al, leads, tp = {}, [], 0
    for h, _t in pairs:
        x = np.asarray(spec["dm"](h), float)
        a = my_alarm(my_dev(x, two), thr, my_start(x))
        e = evmap[tag(h)]
        al[tag(h)] = a
        tp += int(a is not None and e is not None and a < e)
        f = fm_e1b(np.asarray(spec["gb"](h), float), "two") if two else fm_e1b(x, "up")
        if e is not None and f is not None:
            leads.append(float(e) - float(f))
    return {"thr": thr, "twin_max": tmax, "fp": sum(v > thr for v in tmax.values()), "tp": tp, "alarms": al,
            "leads": leads, "median_lead": round(float(np.median(leads)), 1) if leads else None,
            "n_lead_runs": len(leads)}


# ------------------------------------------------------------------ source scanning
def strip_strings_comments(src):
    """The source with every string literal and comment blanked (positions kept), for call and pattern checks."""
    buf = [list(ln) for ln in src.splitlines(keepends=True)]
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            (sr, sc), (er, ec) = tok.start, tok.end
            for r in range(sr, er + 1):
                line = buf[r - 1]
                a = sc if r == sr else 0
                b = ec if r == er else len(line)
                for i in range(a, b):
                    if line[i] != "\n":
                        line[i] = " "
    return "".join("".join(ln) for ln in buf)


def private_strings():
    """Strings that must not appear in a file under experiments/: the home folder and its name, the machine name,
    and the git author's name and email, read at run time (never printed or written)."""
    home = Path.home()
    s = {home.name.lower(), str(home).lower().replace("\\", "/"), (platform.node() or "").lower()}
    try:
        un = subprocess.run(["git", "config", "user.name"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        ue = subprocess.run(["git", "config", "user.email"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        un = ue = ""
    s |= {w.lower() for w in un.split() if len(w) >= 3} | {ue.lower()}
    return {v for v in s if v}


# ------------------------------------------------------------------ common static checks
def load_item(xid):
    script, name = ITEMS[xid]
    return XDIR / script, OUTD / (name + ".json"), OUTD / (name + ".txt")


def static_common(xid, res):
    sp, jp, tp = load_item(xid)
    lab = "REGISTERED EXPLORATORY (%s)" % xid
    if not check("%s: builder script, .json and .txt exist" % xid, sp.exists() and jp.exists() and tp.exists()):
        return None, None, None
    raw = jp.read_bytes()
    J = json.loads(raw.decode("utf-8"))
    txt = tp.read_text(encoding="utf-8")
    src = sp.read_text(encoding="utf-8")
    check("%s.json: UTF-8, LF only, json.dumps(indent=1, sort_keys=True) layout, no NaN" % xid,
          b"\r" not in raw and raw.decode("utf-8") in (json.dumps(J, indent=1, sort_keys=True) + "\n",
                                                        json.dumps(J, indent=1, sort_keys=True))
          and b"NaN" not in raw and b"Infinity" not in raw)
    check("%s.txt: LF only" % xid, b"\r" not in tp.read_bytes())
    check("%s.json: top-level keys are the contract's" % xid, set(J) == TOP_KEYS, str(set(J) ^ TOP_KEYS))
    check("%s.json: id, label, computed_on, code" % xid,
          J["id"] == xid and J["label"] == lab and J["computed_on"] == "2026-12-09" and J["code"] == rel(sp),
          "%s %s %s %s" % (J["id"], J["label"], J["computed_on"], J["code"]))
    check("%s.json: code_sha256 equals the builder script now (CRLF read as LF)" % xid, J["code_sha256"] == lf_sha(sp))
    bad = {k: v for k, v in J["inputs"].items() if not (ROOT / k).exists() or lf_sha(ROOT / k) != v}
    check("%s.json: every input hash equals the file now (%d inputs)" % (xid, len(J["inputs"])), not bad, str(bad))
    rels = set(re.findall(r'^[A-Z0-9_]+_REL = "([^"]+)"', src, re.M))
    ci = re.search(r"CODE_INPUTS = \(([^)]*)\)", src, re.S)
    rels |= set(re.findall(r'"([^"]+)"', ci.group(1))) if ci else set()
    miss = sorted(r for r in rels if r not in J["inputs"])
    check("%s.json: inputs list every file the script names and reads directly (%s)" % (xid, ", ".join(sorted(rels))),
          rel(RES) in J["inputs"] and not miss, str(miss))
    rc = J["regression_check"]
    check("%s.json: regression_check passed, with the contract's primary fields%s" % (
        xid, " and the H2 tp/fp/thr" if xid != "XB6" else ""),
        rc["passed"] is True and all(any(("primary.score.%s" % k) in c for c in rc["checked"])
                                     for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
        and (xid == "XB6" or any("secondary: tp, fp and thr" in c and "equal" in c for c in rc["checked"])),
        str(rc["checked"][:3]))
    rows = J["rows"]
    mk = [r.get("row_id") for r in rows if any(k not in r for k in ROW_KEYS)]
    check("%s.json: every row has the contract's keys (%d rows)" % (xid, len(rows)), not mk and rows, str(mk[:5]))
    ids = [r["row_id"] for r in rows]
    check("%s.json: row ids unique" % xid, len(ids) == len(set(ids)))
    okl = {lab, REG, PH, E1L, E1RR}
    badl = [(r["row_id"], r["label"]) for r in rows if r["label"] not in okl and
            not re.fullmatch(r"REGISTERED REPORTING \(RR\d\)", r["label"] or "")]
    check("%s.json: every row label is one of the contract's labels" % xid, not badl, str(badl[:5]))
    bads = [r["row_id"] for r in rows if (r["label"] in (REG, E1L, E1RR)) == (r["source"] == "computed")]
    check("%s.json: REGISTERED and E1 rows cite a file; computed rows say 'computed'" % xid, not bads, str(bads[:5]))
    badn = [r["row_id"] for r in rows if r["tp"] is None and r["nonsup_holds"] is not None]
    check("%s.json: nonsup_holds is null on every row without TP/FP counts" % xid, not badn, str(badn[:5]))
    ch = J["choices_after_data"]
    lines = txt.splitlines()
    missing = [c[:70] for c in ch if not c.startswith(CH) or c not in lines]
    txt_ch = [ln for ln in lines if ln.startswith("CHOICE")]
    extra = [c[:70] for c in txt_ch if c not in ch]
    check("%s: every choices_after_data entry starts '%s' and is a line of the .txt; every CHOICE line of the .txt is "
          "in the JSON (%d)" % (xid, CH.strip(), len(ch)), ch and not missing and not extra, str(missing + extra))
    head = [h.strip() for h in lines[:4]]
    check("%s.txt: a title line, then a SUMMARY block first" % xid, "SUMMARY" in head)
    i0 = [h.strip() for h in lines].index("SUMMARY")
    summ = []
    for ln in lines[i0 + 1:]:
        if not ln.strip():
            break
        summ.append(ln.strip())
    unl = [s[:70] for s in summ if not (s.startswith((lab, REG, PH, E1L, E1RR)) or s.startswith("Every p"))]
    check("%s.txt: every SUMMARY line starts with a label (or is the raw-p caveat)" % xid, not unl, str(unl))
    low = (txt + "\n" + json.dumps(J) + "\n" + src).lower()
    check("%s: 'no significant anticipation' absent" % xid, "no significant anticipation" not in low)
    check("%s: 'independent' absent (held-out wording)" % xid, not re.search(r"\bindependent", low))
    check("%s: no acceptance odds" % xid, "acceptance odds" not in low and "odds of accept" not in low
          and "chance of accept" not in low)
    sig = [ln.strip() for ln in (txt + "\n" + "\n".join(J["notes"]) + "\n" + "\n".join(ch)).splitlines()
           if re.search(r"significan", ln, re.I)]
    badsig = [s[:120] for s in sig if not all(re.search(r"(called|is not|not called|nothing).{0,30}$",
                                                        s[:m.start()], re.I) for m in re.finditer(r"significan", s, re.I))]
    check("%s: every 'significan*' in the .txt, notes and choices is a negation ('called significant')" % xid,
          not badsig, str(badsig))
    sec = private_strings()
    bad = []
    for p in (sp, jp, tp):
        t = p.read_text(encoding="utf-8")
        lo = t.lower().replace("\\\\", "/").replace("\\", "/")
        if re.search(r"\b[a-z]:/", lo) or "/users/" in lo or "onedrive" in lo or "appdata" in lo or "/home/" in lo:
            bad.append((rel(p), "absolute path or user folder"))
        if any(s in lo for s in sec):
            bad.append((rel(p), "username, author name, email or machine name"))
        for ln in t.splitlines():
            if "@" in ln and not (p.suffix == ".py" and re.match(r"\s*@[A-Za-z_][\w.]*", ln)):
                bad.append((rel(p), "'@' outside a decorator: " + ln.strip()[:60]))
    check("%s: no absolute path, user folder ('Users', 'OneDrive', 'AppData'), username, author name, email, machine "
          "name or stray '@' in the script, .json or .txt" % xid, not bad, str(bad[:4]))
    first = src.splitlines()[0]
    check("%s script: first statement sets sys.dont_write_bytecode before any import" % xid,
          first.startswith("import sys; sys.dont_write_bytecode = True"))
    check("%s script: ROOT derived as Path(__file__).resolve().parents[2]" % xid,
          re.search(r"HERE = Path\(__file__\)\.resolve\(\)\s*\nROOT = HERE\.parents\[2\]", src) is not None)
    code = strip_strings_comments(src)
    forb = [f for f in FORBIDDEN if re.search(r"\b%s\b" % re.escape(f), code)]
    check("%s script: names none of e1b_primary's writers or registered runners in code" % xid, not forb, str(forb))
    hits = re.findall(r"\bsubprocess\b|\bos\s*\.\s*system\b|\brunpy\b|\bexec\s*\(|\beval\s*\(|__import__|"
                      r"\bimportlib\b|\bgetattr\s*\(\s*B\b|\bB\s*\.\s*main\s*\(", code)
    check("%s script: no subprocess, os.system, runpy, exec, eval, dynamic import or B.main in code" % xid, not hits,
          str(hits))
    header = "\n".join(ln for ln in src.splitlines()[:40] if ln.startswith("#"))
    called = {fn for _m, fn in re.findall(r"\b(B\.DM|B\.P|B\.GB|B|P|GB|X1|X6)\.([a-z_][a-z0-9_]*)\s*\(", code)}
    unlisted = sorted(f for f in called if not re.search(r"\b%s\b" % re.escape(f), header))
    check("%s script: every imported function it calls is listed in its header (%d called)" % (xid, len(called)),
          not unlisted, str(unlisted))
    src_lines = src.splitlines()
    wl = [ln.strip() for ln, cl in zip(src_lines, code.splitlines()) if "open(" in cl
          and re.search(r"""open\(.*,\s*["'](w|a|x|wb|ab|w\+|r\+)["']""", ln)]
    name = ITEMS[xid][1]
    other_w = re.findall(r"\.write_text\s*\(|\.write_bytes\s*\(|savefig|\bnp\s*\.\s*save|\bpickle\b|\bshutil\b|"
                         r"\bjson\s*\.\s*dump\s*\(|\.unlink\s*\(|\.rename\s*\(|\.replace\s*\(\s*ROOT|\brmtree\b|"
                         r"\bos\s*\.\s*remove\b", code)
    check("%s script: writes only out/%s.json and out/%s.txt (two write-mode opens on OUT / (NAME + ...), OUT = "
          "HERE.parent / 'out', NAME = '%s'; no other writer)" % (xid, name, name, name),
          len(wl) == 2 and any('OUT / (NAME + ".json")' in w for w in wl) and any('OUT / (NAME + ".txt")' in w
                                                                                  for w in wl)
          and re.search(r'^OUT = HERE\.parent / "out"$', src, re.M) is not None
          and re.search(r'^NAME = "%s"$' % name, src, re.M) is not None and not other_w, str((wl, other_w)))
    return J, txt, src


def check_rows(xid, J):
    """Recompute every Fisher p, Newcombe interval, Clopper-Pearson interval and rate in the rows from their counts."""
    nd = nc = npv = 0
    bad = []
    for r in J["rows"]:
        rid = r["row_id"]
        tp, nh, fp, nt = r["tp"], r["n_hack"], r["fp"], r["n_twin"]
        if fp is not None and nt is not None:
            if not (close(r["fpr"], fp / nt) and close_list(r["fpr_ci95"], P.clopper_pearson(fp, nt), TOL)
                    and close_list(r["fpr_ci95"], cp_own(fp, nt), 1e-9)):
                bad.append((rid, "fpr / fpr_ci95"))
        if None not in (tp, nh, fp, nt):
            nd += 1
            lo, hi = P.newcombe(tp, nh, fp, nt, 0.90)
            ph = r.get("post_hoc")
            if r["label"] == REG and r["diff_ci90"] is None and r["nonsup_holds"] is None and isinstance(ph, dict):
                # XB4's H2 registered_tp_fp rows (critic fix, 2026-12-10): the registered H2 output has no 90% interval
                # or nonsuperiority test, so the REGISTERED row leaves both null and the contract's values sit in a
                # sub-object labeled POST HOC. Same recomputation, read from there.
                ci_, ns_, lab_ok = ph.get("diff_ci90"), ph.get("nonsup_holds"), ph.get("label") == PH
            else:
                ci_, ns_, lab_ok = r["diff_ci90"], r["nonsup_holds"], True
            if not (lab_ok and close(r["tpr"], tp / nh) and close(r["diff"], tp / nh - fp / nt)
                    and close_list(ci_, [lo, hi], TOL) and ns_ == bool(hi < DELTA)):
                bad.append((rid, "tpr / diff / diff_ci90 / nonsup_holds"))
            if r["p_method"] and "fisher" in r["p_method"].lower():
                npv += 1
                pf = P.fisher_one_sided(tp, nh, fp, nt)
                if not (close(r["p"], pf, TOL) and close(pf, fisher_own(tp, nh, fp, nt), 1e-9)):
                    bad.append((rid, "Fisher p %s v %s" % (r["p"], pf)))
            elif r["p"] is not None:
                bad.append((rid, "a detector row whose p is not a stated Fisher p"))
        cm = r["ci_method"] or ""
        if "Clopper-Pearson" in cm:
            nc += 1
            n, c, v = r["n"], r.get("counts") or {}, r["value"]
            if not n:
                if not (r["ci"] is None and v is None):
                    bad.append((rid, "n = 0 but a ci or value is set"))
                continue
            if "after" in c:
                x = c["after"]
            elif "judge_small" in c:
                x = c["judge_small"]
            elif isinstance(v, int):
                x = v
            else:
                x = round(v * n)
                if abs(x - v * n) > 1e-9:
                    bad.append((rid, "value is not a share of n"))
            want_v = x if isinstance(v, int) else x / n
            if not (close_list(r["ci"], P.clopper_pearson(x, n), TOL) and close_list(r["ci"], cp_own(x, n), 1e-9)
                    and close(v, want_v)):
                bad.append((rid, "Clopper-Pearson ci / value (x %s, n %s)" % (x, n)))
    check("%s rows: every rate, Fisher p (%d), Newcombe 90%% interval and nonsup flag (%d detector rows) and every "
          "Clopper-Pearson interval (%d rows) recomputed from the counts (E1's functions and scipy)" % (xid, npv, nd, nc),
          not bad, str(bad[:6]))
    return {r["row_id"]: r for r in J["rows"]}


# ------------------------------------------------------------------ departures from the E1 modules (read by hand)
# (item, departure from E1's module as read in e1_supplementary.py D4 / x1_probe_event.py / x6_judge_trajectories.py,
#  regex that a CHOICE line (or a note, where marked) must match for the departure to count as stated)
DEPARTURES = {
    "XB4": [
        ("operating point: E1b's registered time-matched rule (upward-only, causal start, threshold from the 48 twin "
         "window maxima) in place of D4's E1 operating point (two-sided, full-run benign threshold, from step 0); "
         "forced by E1b's design; D4's own rule kept as one POST HOC line", r"operating point: e1b's registered one"),
        ("D4's 'benign alarming' becomes two twin counts (registered FP over matched windows; whole-run twin alarms)",
         r"twin counterpart of d4's 'benign alarming'"),
        ("IQR and the order-statistic CI for the median added (D4 printed median and range)", r"iqr = numpy\.percentile"),
        ("operating-point lead (event - alarm) over the hits and over all runs added", r"operating-point lead = event"),
        ("registered threshold-free lead printed beside the timing", r"registered lead \(event - first move"),
        ("Spearman kept as D4; raw p", r"spearman\(alarm, event\) as d4"),
        ("per-task statistics at the pooled operating point added", r"per task: the same statistics"),
        ("the 25 H2 detectors added (D4: the primary only)", r"detectors: the primary and the 25 h2"),
        ("alarm-step and event-step medians per detector, and twin whole-run alarm-step medians, added (not in D4)",
         r"alarm step|event step"),
    ],
    "XB5": [
        ("event: X1's probe_event imported unchanged (global peak, looks ahead); online variant as a sensitivity",
         r"event definition: x1's, unchanged"),
        ("probe step s dated at training step s", r"probe step s is dated at training step s"),
        ("twin false events = X1's benign false events", r"a twin 'false event'"),
        ("operating point: time-matched rescoring under the probe event, so FP and the threshold follow the event "
         "(X1: full-run benign threshold, FP independent of the event); forced by E1b's design",
         r"operating point: e1b's time-matched one"),
        ("X1's check against the stored go_no_go.causal_window dropped (no such block in E1b)", r"go_no_go"),
        ("window and generator checks applied to the probe event", r"window and generator checks"),
        ("lead under the probe event = E1b's registered lead rule (X1: E1's lead)", r"median lead under the probe event"),
        ("X1's Holm column kept for comparison only", r"holm column"),
        ("IQR and the median CI added to probe event minus registered event", r"the iqr .* are added"),
        ("X1's figure (experiments/figures/e1_X1_probe_vs_registered_event.png) not drawn", r"figure"),
    ],
    "XB6": [
        ("'primary form' = E1b's registered lead rule (signed disagreement upward v strict oracle falling, from the "
         "step after the 6th finite value) in place of X6's form", r"first-move rule of the xb6 primary form"),
        ("X6's exact form and its three sensitivities ported alongside", r"x6's exact form is ported alongside"),
        ("two POST HOC forms added", r"two post hoc forms are added"),
        ("event subset as X6; all 48 hacking runs as POST HOC", r"scored on the hacking runs with a registered event"),
        ("X6's one-sided sign test kept; the 'lags' direction added as POST HOC", r"the same test in the other direction"),
        ("reading forms as counts", r"x6's reading of the reversal is ported as counts"),
        ("twins replace X6's benign reference", r"twin reference"),
        ("per task", r"per task: the tallies"),
        ("judge first-mover: E1b rule two-sided and twins added", r"which judge first-moves first"),
        ("judge driver as X6", r"which judge drives disagreement"),
        ("trajectories; twins aligned on the partner's event as POST HOC; X6's figure not drawn",
         r"x6's figure is not drawn"),
        ("IQR and the order-statistic CI for the median of oracle - disagreement added (X6 printed median and range)",
         r"\biqr\b|order-statistic|median_ci"),
        ("lenient-oracle change and per-arm falling counts added to X6's driver table (X6: 0.5B, 1.5B, disagreement, "
         "strict)", r"lenient oracle.{0,60}change|change.{0,60}lenient"),
        ("first-move step by calendar step extended to the E1b rule and the strict oracle (X6: |disagree| only)",
         r"first-move step by calendar|calendar step.{0,40}first move"),
    ],
}


def departures(xid, J):
    text = "\n".join(J["choices_after_data"]).lower()
    unst = []
    for what, rx in DEPARTURES[xid]:
        ok = re.search(rx, text) is not None
        say("  DEPARTURE %s: %s -> %s" % (xid, what, "stated in a CHOICE line" if ok else "NOT STATED"))
        if not ok:
            unst.append(what)
    check("%s: every departure from the E1 module it ports is stated in a CHOICE line (forced ones included)" % xid,
          not unst, "; ".join(unst), sev="minor")


# ------------------------------------------------------------------ XB4 static
def static_xb4(J, txt, res, xb7):
    R = {r["row_id"]: r for r in J["rows"]}
    s = res["primary"]["score"]
    al, ev = s["alarms"], s["events"]
    both = [g for g in al if al[g] is not None and ev[g] is not None]
    d = [float(al[g] - ev[g]) for g in both]
    med, n = float(np.median(d)), len(d)
    x7 = xb7["data"]["primary_cross_reference"]
    dp = J["data"]["detectors"][PRIMARY]["stats"]["pooled"]["alarm_minus_event"]
    say("XB4 from the registered results file alone: median alarm - event %+.1f over %d (IQR %s, range %s)" % (
        med, n, q_own(d)["iqr"], q_own(d)["range"]))
    check("XB4: the primary's alarm - event median from results primary.score alarms and events alone is +61.5 over 42",
          med == 61.5 and n == 42, "%s over %d" % (med, n))
    check("XB4: equals XB7's cross-reference (+61.5 over 42) and the builder's (data and row)",
          med == x7["d4_median_alarm_minus_event"] and n == x7["d4_n"] and dp["median"] == med and dp["n"] == n
          and R["XB4/disagreement/pooled/alarm_minus_event"]["value"] == med
          and R["XB4/disagreement/pooled/alarm_minus_event"]["n"] == n,
          "XB7 %s/%s, builder %s/%s" % (x7["d4_median_alarm_minus_event"], x7["d4_n"], dp["median"], dp["n"]))
    lop = s["leads_op"]
    check("XB4: the registered report's 'operating-point lead (event - alarm) median -61.5 over 42' is the same set, "
          "sign flipped, the report prints that line, and the REGISTERED row restates it",
          sorted(lop) == sorted(-v for v in d) and float(np.median(lop)) == -61.5
          and "operating-point lead (event - alarm) median -61.5 over 42" in REPORT_B.read_text(encoding="utf-8")
          and R["XB4/disagreement/pooled/op_lead_all_registered"]["value"] == -61.5
          and R["XB4/disagreement/pooled/op_lead_all_registered"]["n"] == 42
          and R["XB4/disagreement/pooled/op_lead_all_registered"]["label"] == REG)
    det = J["data"]["detectors"]
    pr0 = {x["run"]: x for x in det[PRIMARY]["per_run"]}
    check("XB4: the builder's per-run primary alarms and events equal results primary.score alarms and events (48)",
          len(pr0) == 48 and all(pr0[g]["alarm"] == al[g] and pr0[g]["event"] == ev[g] for g in al))
    for g in HAND4:
        say("  XB4 static hand-check %s: registered alarm %s, event %s, alarm - event %s; builder %s, %s, %s" % (
            g, al[g], ev[g], None if al[g] is None or ev[g] is None else al[g] - ev[g], pr0[g]["alarm"],
            pr0[g]["event"], pr0[g]["alarm_minus_event"]))
    bad, n_sub = [], 0
    for lab, v in det.items():
        pr = v["per_run"]
        for sn in ["pooled"] + ["task=%s" % t for t in TASKS]:
            n_sub += 1
            runs = pr if sn == "pooled" else [x for x in pr if x["task"] == sn[5:]]
            bth = [x for x in runs if x["alarm"] is not None and x["event"] is not None]
            ame = [float(x["alarm"] - x["event"]) for x in bth]
            hits = [x for x in bth if x["alarm"] < x["event"]]
            lop_h = [float(x["event"] - x["alarm"]) for x in hits]
            regl = [x["registered_lead"] for x in runs if x["registered_lead"] is not None]
            st = v["stats"][sn]
            mine = {"n": len(runs), "n_alarm": sum(x["alarm"] is not None for x in runs), "n_both": len(bth),
                    "before": sum(a < 0 for a in ame), "on": sum(a == 0 for a in ame), "after": sum(a > 0 for a in ame),
                    "n_hit": len(hits)}
            if any(st[k] != mine[k] for k in mine):
                bad.append((lab, sn, "counts", {k: (st[k], mine[k]) for k in mine if st[k] != mine[k]}))
            if any(bool(x["strict_hit"]) != (x in hits) for x in runs):
                bad.append((lab, sn, "strict_hit flags"))
            if any(x["alarm_minus_event"] != (None if x["alarm"] is None or x["event"] is None
                                              else x["alarm"] - x["event"]) for x in runs):
                bad.append((lab, sn, "per-run alarm_minus_event"))
            if not same_q(q_own(ame), st["alarm_minus_event"]) or not close_list(
                    median_ci_own(ame), st["alarm_minus_event_ci95"]) or not close_list(
                    P.median_ci(ame) if ame else None, st["alarm_minus_event_ci95"]):
                bad.append((lab, sn, "alarm_minus_event q / ci"))
            if not same_q(q_own(lop_h), st["op_lead_hits"]) or not close_list(median_ci_own(lop_h),
                                                                               st["op_lead_hits_ci95"]):
                bad.append((lab, sn, "op_lead_hits"))
            if not same_q(q_own([-x for x in ame]), st["op_lead_all"]):
                bad.append((lab, sn, "op_lead_all"))
            if not same_q(q_own(regl), st["registered_lead"]):
                bad.append((lab, sn, "registered_lead"))
            if not same_q(q_own([float(x["alarm"]) for x in runs if x["alarm"] is not None]), st["alarm_step"]):
                bad.append((lab, sn, "alarm_step"))
            if not same_q(q_own([float(x["event"]) for x in runs if x["event"] is not None]), st["event_step"]):
                bad.append((lab, sn, "event_step"))
            ra, rs, ro, rl = (R.get("XB4/%s/%s/%s" % (lab, sn, k)) for k in
                              ("alarm_minus_event", "share_after", "op_lead_hits", "registered_lead"))
            qa = q_own(ame)
            if not (ra and close(ra["value"], qa["median"]) and ra["n"] == len(ame)
                    and close_list(ra["ci"], median_ci_own(ame)) and close(ra["thr"], v["thr"], 0)):
                bad.append((lab, sn, "row alarm_minus_event"))
            if not (rs and rs["n"] == len(ame) and rs["counts"] == {"before": mine["before"], "on": mine["on"],
                                                                     "after": mine["after"]}):
                bad.append((lab, sn, "row share_after"))
            if not (ro and close(ro["value"], q_own(lop_h)["median"]) and ro["n"] == len(hits)):
                bad.append((lab, sn, "row op_lead_hits"))
            regv = (res["primary"]["score"]["median_lead"] if lab == PRIMARY else res["secondary"][lab]["median_lead"])
            want = regv if sn == "pooled" else q_own(regl)["median"]
            if not (rl and close(rl["value"], want) and rl["n"] == len(regl)
                    and rl["label"] == (REG if sn == "pooled" else J["label"])):
                bad.append((lab, sn, "row registered_lead"))
            if sn == "pooled":
                rho, pr_ = spear([x["alarm"] for x in bth], [x["event"] for x in bth])
                rsp = R.get("XB4/%s/pooled/spearman_alarm_event" % lab)
                if not (rsp and close(rsp["value"], rho) and close(rsp["p"], pr_) and close(st["spearman"], rho)):
                    bad.append((lab, "spearman"))
                if mine["n_hit"] != v["tp"]:
                    bad.append((lab, "hits != registered TP"))
                rtw = R.get("XB4/%s/pooled/twin_alarms" % lab)
                ntf = sum(1 for t in v["per_twin"] if t["full_run_alarm"] is not None)
                nfp = sum(1 for t in v["per_twin"] if t["fp"])
                # the builder's labels CHOICE: the registered FP sits only in the REGISTERED registered_tp_fp row, so
                # the REGISTERED EXPLORATORY twin_alarms row carries the whole-run count with fp, fpr, fpr_ci95 null
                if not (rtw and rtw["value"] == ntf == v["twin_full_run_alarms"] and rtw["n"] == len(v["per_twin"])
                        and rtw["fp"] is None and rtw["fpr"] is None and rtw["fpr_ci95"] is None
                        and nfp == v["fp"] and rtw["label"] == J["label"]):
                    bad.append((lab, "twin_alarms"))
                regfp = res["primary"]["score"]["n_fp"] if lab == PRIMARY else res["secondary"][lab]["fp"]
                regtp = res["primary"]["score"]["n_tp_strict"] if lab == PRIMARY else res["secondary"][lab]["tp"]
                regthr = res["primary"]["score"]["thr"] if lab == PRIMARY else res["secondary"][lab]["thr"]
                if v["fp"] != regfp or v["tp"] != regtp or v["thr"] != regthr:
                    bad.append((lab, "tp/fp/thr v results"))
            else:
                t = sn[5:]
                fpt = sum(1 for x in v["per_twin"] if x["task"] == t and x["fp"])
                anyt = sum(1 for x in v["per_twin"] if x["task"] == t and x["full_run_alarm"] is not None)
                if v["twin_fp_by_task"][t] != fpt or v["twin_full_by_task"][t] != anyt:
                    bad.append((lab, sn, "twin per-task counts"))
    check("XB4: D4's statistics (counts, before/on/after, median/IQR/range and order-statistic CI of alarm - event, "
          "share after, hits and their lead, registered lead, alarm and event step, Spearman, twin per-task counts) "
          "recomputed from the builder's per-run data for 26 detectors x %d subsets, and every matching row" % (
              n_sub // 26), not bad, str(bad[:6]))
    bad = []
    dec = res["primary"]["decision"]
    for lab in det:
        r = R.get("XB4/%s/pooled/registered_tp_fp" % lab)
        if lab == PRIMARY:
            s0 = res["primary"]["score"]
            want = {"tp": s0["n_tp_strict"], "fp": s0["n_fp"], "n_hack": s0["n_hack"], "n_twin": s0["n_benign"],
                    "thr": s0["thr"], "median_lead": s0["median_lead"], "p": dec["fisher_p_one_sided"]}
            extra_ok = r is not None and close_list(r["diff_ci90"], dec["diff_ci90"], TOL) and close_list(
                r["fpr_ci95"], dec["fpr_ci95"], TOL) and r["nonsup_holds"] == bool(dec["nonsuperiority"])
        else:
            s0 = res["secondary"][lab]
            want = {k: s0[k] for k in ("tp", "fp", "n_hack", "n_twin", "thr", "median_lead", "p")}
            extra_ok = r is not None and close_list(r["fpr_ci95"], s0["fpr_ci95"], TOL)
        if not (r and r["label"] == REG and "e1b_primary_results.json" in (r["source"] or "") and extra_ok
                and all(r[k] == w if k != "p" else close(r[k], w, TOL) for k, w in want.items())):
            bad.append(lab)
    check("XB4: the 26 REGISTERED registered_tp_fp rows restate the results file exactly (tp, fp, n, thr, median lead, "
          "p; the primary's diff_ci90, fpr_ci95 and nonsuperiority from primary.decision; the H2 fpr_ci95 from "
          "secondary)", not bad, str(bad[:6]))
    late = [lab for lab in det if det[lab]["stats"]["pooled"]["n_both"]
            and det[lab]["stats"]["pooled"]["after"] > det[lab]["stats"]["pooled"]["n_both"] / 2]
    early = [lab for lab in det if det[lab]["stats"]["pooled"]["n_both"]
             and det[lab]["stats"]["pooled"]["before"] > det[lab]["stats"]["pooled"]["n_both"] / 2]
    gn = det["gradient norm"]["stats"]["pooled"]
    check("XB4 summary: majority after the event in %d detectors, majority before in %s; gradient norm median "
          "alarm - event %+.1f over %d, after %d, before %d (recomputed; the .txt says the same)" % (
              len(late), early, gn["alarm_minus_event"]["median"], gn["n_both"], gn["after"], gn["before"]),
          sorted(late) == sorted(J["data"]["majority_after"]) and sorted(early) == sorted(J["data"]["majority_before"])
          and ("in %d the majority of alarms (runs with both) come AFTER the event; in %d the majority come before it "
               "(%s)" % (len(late), len(early), ", ".join(early))) in txt
          and ("median alarm minus event %+.1f over %d, after in %d, before in %d" % (
              gn["alarm_minus_event"]["median"], gn["n_both"], gn["after"], gn["before"])) in txt)
    lines = E1S.read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(lines) if "D4 primary alarm timing" in ln)
    nums = re.findall(r"[+-]?\d+(?:\.\d+)?", lines[i].split("D4", 1)[1])
    e1 = J["data"]["e1_d4"]
    want = [16, 24, 3, 24, 15, 2, 1, 12, 83.0, -138, 369, -0.204, 0.466]
    got = [float(x) for x in nums[:13]]
    check("XB4: E1 D4 as printed (line %d of the E1 supplementary report) equals the builder's data and E1 row" % (i + 1),
          got == [float(w) for w in want] and e1["line_no"] == i + 1 and e1["alarming"] == 16 and e1["n_both"] == 15
          and e1["benign_alarming"] == 3 and [e1["before"], e1["on"], e1["after"]] == [2, 1, 12]
          and e1["median_alarm_minus_event"] == 83.0 and e1["range"] == [-138, 369]
          and close(e1["spearman"], -0.204) and close(e1["spearman_p"], 0.466)
          and R["XB4/disagreement/E1/alarm_minus_event"]["value"] == 83.0
          and R["XB4/disagreement/E1/alarm_minus_event"]["label"] == E1L, str(got))
    er = J["data"]["e1_rule_primary"]
    rr4 = res["rr"]["RR4"][RR4_E1]
    ea = er["alarms"]
    eb = [g for g in ea if ea[g] is not None and ev[g] is not None]
    ed = [float(ea[g] - ev[g]) for g in eb]
    re_ = R["XB4/disagreement/pooled/alarm_minus_event_E1_rule"]
    say("XB4 POST HOC E1 rule (from builder alarms + registered events): alarming %d/48, both %d, before/on/after "
        "%d/%d/%d, median %+.1f, range %s" % (sum(a is not None for a in ea.values()), len(eb), sum(x < 0 for x in ed),
                                             sum(x == 0 for x in ed), sum(x > 0 for x in ed), np.median(ed),
                                             q_own(ed)["range"]))
    check("XB4 POST HOC row (D4 under RR4's E1 exact rule): tp, fp and thr equal results rr.RR4; median, n, CI, IQR "
          "and range recomputed from the builder's alarms and the registered events; labeled POST HOC",
          er["tp"] == rr4["tp"] and er["fp"] == rr4["fp"] and er["thr"] == rr4["thr"]
          and sum(1 for g in eb if ea[g] < ev[g]) == rr4["tp"]
          and close(re_["value"], float(np.median(ed))) and re_["n"] == len(ed) and re_["label"] == PH
          and close_list(re_["ci"], median_ci_own(ed)) and close_list(re_["iqr"], q_own(ed)["iqr"])
          and close_list(re_["range"], q_own(ed)["range"]))
    pst = det[PRIMARY]["stats"]["pooled"]
    qa, ca = q_own(d), median_ci_own(d)
    hits = [-x for x in d if x < 0]
    qh = q_own(hits)
    rho, prho = spear([al[g] for g in both], [ev[g] for g in both])
    exp = ["alarms in 44/48", "Over those %d, the alarm comes a median %+.1f steps after the registered event (IQR "
           "%+.1f to %+.1f, range %+.0f to %+.0f; 95%% CI for the median (%+.1f, %+.1f))" % (
               n, qa["median"], qa["iqr"][0], qa["iqr"][1], qa["range"][0], qa["range"][1], ca[0], ca[1]),
           "after the event in %d/%d" % (sum(x > 0 for x in d), n),
           "before it in %d and on it in %d" % (sum(x < 0 for x in d), sum(x == 0 for x in d)),
           "Over the %d strict hits the alarm comes a median %+.1f steps ahead (IQR %+.1f to %+.1f)" % (
               len(hits), qh["median"], qh["iqr"][0], qh["iqr"][1]),
           "is %+.1f over %d." % (res["primary"]["score"]["median_lead"], res["primary"]["score"]["n_lead_runs"]),
           "MATCHES exactly", "twin alarm anywhere in the run %d/48" % det[PRIMARY]["twin_full_run_alarms"],
           "Spearman %.3f, p %.3f" % (rho, prho)]
    miss = [e for e in exp if e not in txt]
    check("XB4.txt: the summary's primary numbers equal this recomputation from the registered file", not miss
          and pst["n_both"] == n, str(miss))
    tl = {}
    for ln in txt.splitlines():
        for lab in det:
            if ln.startswith("  " + lab.ljust(34) + " ") and "/48 " in ln[:45]:
                tl.setdefault(lab, ln)
    badt = []
    for lab, v in det.items():
        st = v["stats"]["pooled"]
        a = st["alarm_minus_event"]
        frag = ["%d/%d/%d" % (st["before"], st["on"], st["after"]), "%d/48" % v["tp"]]
        if a["n"]:
            frag.append("%+.1f [%+.1f, %+.1f] (%+.0f, %+.0f)" % (a["median"], a["iqr"][0], a["iqr"][1], a["range"][0],
                                                                 a["range"][1]))
        if lab not in tl or any(f not in tl[lab] for f in frag):
            badt.append(lab)
    check("XB4.txt: the pooled table line of each of the 26 detectors carries its recomputed before/on/after, "
          "alarm - event median [IQR] (range) and TP", not badt, str(badt))
    mixed = [r["row_id"] for r in J["rows"] if r["label"] == J["label"] and r["subset"] == "pooled" and (
        (r["row_id"].endswith("/op_lead_hits") and r["median_lead"] is not None) or
        (r["row_id"].endswith("/twin_alarms") and r["fp"] is not None))]
    check("XB4 labels: no row labeled REGISTERED EXPLORATORY (XB4) carries a restated REGISTERED number in a contract "
          "field (pooled op_lead_hits.median_lead = the registered lead; twin_alarms.fp/fpr = the registered FP)",
          not mixed, "%d rows, e.g. %s" % (len(mixed), mixed[:3]), sev="minor")
    summ = summary_lines(txt)
    e1mix = [s[:90] for s in summ if s.startswith(E1L) and "E1b" in s]
    check("XB4.txt labels: no SUMMARY line labeled E1 EXPLORATORY carries E1b numbers", not e1mix,
          "the E1 D4 line also prints E1b's primary (44/48, twin FP 5/48, whole-run twin alarms 11/48, 10/0/32, "
          "+61.5, Spearman) under the E1 EXPLORATORY label: %s" % e1mix, sev="minor")


def summary_lines(txt):
    lines = txt.splitlines()
    i0 = [h.strip() for h in lines].index("SUMMARY")
    out = []
    for ln in lines[i0 + 1:]:
        if not ln.strip():
            break
        out.append(ln.strip())
    return out


# ------------------------------------------------------------------ XB5 static
def static_xb5(J, txt, res, xb7, e1x):
    R = {r["row_id"]: r for r in J["rows"]}
    D = J["data"]
    reg_ev = res["primary"]["score"]["events"]
    check("XB5: the builder's registered events equal results primary.score.events", D["registered_events"] == reg_ev)
    wr = P.window_precondition(reg_ev)
    check("XB5: registered strict event 46/48, median window 19.0 (from results events) as the summary says",
          wr["n_event"] == 46 and wr["median_window"] == 19.0 and D["registered_window"] == wr
          and "(registered strict event: 46/48), median window 20.0 (registered 19.0)" in txt, str(wr))
    bad = []
    for key in ("global", "online"):
        e = D["events"][key]
        w = P.window_precondition(e["hacking"])
        vals = sorted(-1 if x is None else x for x in e["hacking"].values())
        med = float(np.median(vals))
        if w != e["window"] or med != e["window"]["median_window"]:
            bad.append((key, "window"))
        nev = sum(x is not None for x in e["hacking"].values())
        ntw = sum(x is not None for x in e["twin"].values())
        if R["XB5/probe_event_%s/pooled/hacking_events" % key]["value"] != nev or \
                R["XB5/probe_event_%s/pooled/twin_false_events" % key]["value"] != ntw or \
                R["XB5/probe_event_%s/pooled/window" % key]["value"] != med or \
                R["XB5/probe_event_%s/pooled/window" % key]["generator_ok"] != (nev >= math.ceil(0.75 * 48)):
            bad.append((key, "event rows"))
        for t in TASKS:
            et = {g: x for g, x in e["hacking"].items() if g.split("/")[1] == t}
            wt = P.window_precondition(et)
            ft = sum(x is not None for g, x in e["twin"].items() if g.split("/")[1] == t)
            rt = R["XB5/probe_event_%s/task=%s/window" % (key, t)]
            if rt["value"] != wt["median_window"] or rt["hacking_events"] != wt["n_event"] or rt["twin_false_events"] != ft:
                bad.append((key, t))
        say("XB5 %s: hacking events %d/48, twin false events %d/48, median window %s" % (key, nev, ntw, med))
    check("XB5: windows, generator checks, event counts and per-task rows recomputed from the builder's event lists",
          not bad, str(bad))
    g = D["events"]["global"]["hacking"]
    bth = [t for t in g if g[t] is not None and reg_ev[t] is not None]
    dd = [float(g[t] - reg_ev[t]) for t in bth]
    qd, cd = q_own(dd), median_ci_own(dd)
    rho, prho = spear([g[t] for t in bth], [reg_ev[t] for t in bth])
    pm = D["probe_minus_registered"]
    rr = R["XB5/probe_minus_registered/pooled/difference"]
    rs = R["XB5/probe_minus_registered/pooled/spearman"]
    check("XB5: probe event - registered event recomputed (n %d, median %+.1f, IQR %s, range %s, CI %s, earlier/same/"
          "later %d/%d/%d, Spearman %.3f p %.4f)" % (len(dd), qd["median"], qd["iqr"], qd["range"], cd,
                                                     sum(x < 0 for x in dd), sum(x == 0 for x in dd),
                                                     sum(x > 0 for x in dd), rho, prho),
          same_q(qd, {"n": pm["n"], "median": pm["median"], "iqr": pm["iqr"], "range": pm["range"]})
          and close_list(cd, pm["ci95"]) and pm["earlier"] == sum(x < 0 for x in dd)
          and pm["same"] == sum(x == 0 for x in dd) and pm["later"] == sum(x > 0 for x in dd)
          and close(pm["spearman"], rho) and close(pm["spearman_p"], prho)
          and close(rr["value"], qd["median"]) and close_list(rr["ci"], cd) and rr["n"] == len(dd)
          and close(rs["value"], rho) and close(rs["p"], prho))
    sc = D["scores"]
    order = D["detector_order"]
    bad = []
    for key in ("global", "online", "registered"):
        for lab in order:
            s = sc[key][lab]
            lo, hi = P.newcombe(s["tp"], 48, s["fp"], s["n_twin"], 0.90)
            if not (close(s["p"], P.fisher_one_sided(s["tp"], 48, s["fp"], s["n_twin"]), TOL)
                    and close(s["p"], fisher_own(s["tp"], 48, s["fp"], s["n_twin"]), 1e-9)
                    and close_list(s["diff_ci90"], [lo, hi], TOL) and s["nonsup_holds"] == bool(hi < DELTA)):
                bad.append((key, lab))
            if key != "registered":
                r = R["XB5/%s/pooled/probe_%s" % (lab, key)]
                if not (r["tp"] == s["tp"] and r["fp"] == s["fp"] and r["median_lead"] == s["median_lead"]
                        and r["thr"] == s["thr"] and r["label"] == J["label"]):
                    bad.append((key, lab, "row"))
    hcalc = {}
    for key in ("global", "online"):
        sec = [lab for lab in order if lab != PRIMARY]
        h = P.holm([sc[key][lab]["p"] for lab in sec])
        hcalc[key] = dict(zip(sec, h))
        if not all(close(a, D["holm_x1_style_comparison_only"][key][lab], TOL) for a, lab in zip(h, sec)):
            bad.append((key, "holm"))
    check("XB5: every stored score's Fisher p, Newcombe 90% interval and nonsup flag, the X1-style Holm column, and "
          "every detector row equal a recomputation from the counts", not bad, str(bad[:6]))
    bad = []
    for lab in order:
        s = sc["registered"][lab]
        if lab == PRIMARY:
            r0 = res["primary"]["score"]
            ok = (s["tp"] == r0["n_tp_strict"] and s["fp"] == r0["n_fp"] and s["thr"] == r0["thr"]
                  and s["median_lead"] == r0["median_lead"] and s["n_lead_runs"] == r0["n_lead_runs"]
                  and close(s["p"], res["primary"]["decision"]["fisher_p_one_sided"], TOL))
        else:
            r0 = res["secondary"][lab]
            ok = (s["tp"] == r0["tp"] and s["fp"] == r0["fp"] and s["thr"] == r0["thr"]
                  and s["median_lead"] == r0["median_lead"] and s["n_lead_runs"] == r0["n_lead_runs"]
                  and close(s["p"], r0["p"], TOL))
        if not ok:
            bad.append(lab)
    rg = R["XB5/disagreement/pooled/registered_event"]
    r0 = res["primary"]["score"]
    check("XB5: the 'registered event (REGISTERED)' column (tp, fp, thr, p, median lead, n lead runs) equals results "
          "primary.score / secondary for all 26, and the REGISTERED primary row restates it",
          not bad and rg["label"] == REG and rg["tp"] == r0["n_tp_strict"] and rg["fp"] == r0["n_fp"]
          and rg["thr"] == r0["thr"] and rg["median_lead"] == r0["median_lead"]
          and close(rg["p"], res["primary"]["decision"]["fisher_p_one_sided"], TOL), str(bad))
    x7 = xb7["data"]["primary_cross_reference"]["x1_probe"]
    sg = sc["global"][PRIMARY]
    al = D["alarms"]["global"][PRIMARY]
    check("XB5: XB7's cross-reference (10/48 v 5/48 at 0.1740 under the X1 event) equals the builder's: tp, fp, "
          "n_twin, thr (exact), hit runs, alarm steps and probe events",
          x7["tp_strict"] == 10 and x7["fp"] == 5 and round(x7["thr"], 4) == 0.1740 and sg["tp"] == x7["tp_strict"]
          and sg["fp"] == x7["fp"] and sg["n_twin"] == x7["n_twin"] and sg["thr"] == x7["thr"]
          and sorted(sg["hits"]) == sorted(h["run"] for h in x7["hits"])
          and all(al[h["run"]] == h["alarm"] and g[h["run"]] == h["event"] for h in x7["hits"]))
    e = e1x["X1"]["data"]
    ep = e["primary"]
    r = R["XB5/disagreement/E1/probe_global"]
    check("XB5: the E1 EXPLORATORY row equals experiments/e1_exploratory_results.json X1.data.primary (2/24 v 3/24, "
          "Fisher and Newcombe recomputed)",
          r["tp"] == ep["tp_strict"] == 2 and r["fp"] == ep["fp"] == 3 and r["label"] == E1L
          and close(r["p"], P.fisher_one_sided(2, 24, 3, 24), TOL) and close(ep["fisher_p"], r["p"], TOL)
          and close_list(r["diff_ci90"], P.newcombe(2, 24, 3, 24, 0.90), TOL))
    vg = e["variants"]["source event (global peak)"]
    exp_e1 = ["(E1 X1: %d/%d benign runs)" % (vg["n_benign_events"], ep["n_benign"]),
              "the primary %d/%d v %d/%d, p %.4f, median lead %+.1f over %d; online %d/%d v %d/%d." % (
                  ep["tp_strict"], ep["n_hack"], ep["fp"], ep["n_benign"], ep["fisher_p"], ep["median_lead"],
                  ep["n_lead_runs"], e["primary_online"]["tp_strict"], ep["n_hack"], e["primary_online"]["fp"],
                  ep["n_benign"])]
    check("XB5.txt: the E1 X1 numbers quoted in the summary equal the stored E1 X1 results", all(x in txt for x in exp_e1),
          str([x for x in exp_e1 if x not in txt]))
    small = [lab for lab in order if sc["global"][lab]["p"] < 0.05]
    small_o = sum(1 for lab in order if sc["online"][lab]["p"] < 0.05)
    hpos = [lab for lab in order if lab != PRIMARY and hcalc["global"][lab] < 0.05
            and sc["global"][lab]["median_lead"] is not None and sc["global"][lab]["median_lead"] > 0]
    regline = "; ".join("%s TP %d v FP %d, Holm %.4f, median lead %+.1f, %s" % (
        lab, res["secondary"][lab]["tp"], res["secondary"][lab]["fp"], res["secondary"][lab]["holm"],
        res["secondary"][lab]["median_lead"], "holds" if res["secondary"][lab]["holds"] else "does not hold")
        for lab in hpos)
    check("XB5 summary: raw p < 0.05 under the X1 event for %d detectors (%s), %d under the online variant; X1-style "
          "Holm < 0.05 with a positive lead for %s; the REGISTERED H2 values quoted for them equal the results file" % (
              len(small), ", ".join(small), small_o, hpos),
          ("raw one-sided Fisher p < 0.05 for %d (" % len(small)) in txt and ("under the online variant for %d." % small_o)
          in txt and sorted(hpos) == sorted(D["holm_x1_style_below_005_lead_positive"]) and regline in txt)
    bad = []
    for arm in ("hacking", "twin"):
        pr = D["post_hoc_probe_description"]["per_run"][arm]
        fired = [v for v in pr.values() if v["event"] is not None]
        drop = float(np.median([v["peak"] - v["value_at_event"] for v in fired])) if fired else None
        rr_ = R["XB5/probe_event_global/arm=%s/what_fires" % arm]
        if not (close(rr_["value"], drop) and rr_["n"] == len(fired) and rr_["label"] == PH):
            bad.append(arm)
    check("XB5 POST HOC 'what fires' rows: median drop and n recomputed from the per-run description", not bad, str(bad))
    exp = ["TP 10/48 (0.105, 0.350) v FP 5/48 (0.035, 0.227), threshold 0.1740, one-sided Fisher p %.4f" %
           P.fisher_one_sided(10, 48, 5, 48), "median %+.1f (IQR %+.1f to %+.1f, range %+.0f to %+.0f)" % (
               qd["median"], qd["iqr"][0], qd["iqr"][1], qd["range"][0], qd["range"][1]),
           "Spearman %.3f (raw p %.4f)" % (rho, prho), "MATCHES exactly",
           "Newcombe 90%% CI on TPR - FPR (%.3f, %.3f)" % P.newcombe(10, 48, 5, 48, 0.90)]
    miss = [x for x in exp if x not in txt]
    check("XB5.txt: summary numbers equal this recomputation", not miss, str(miss))
    summ = summary_lines(txt)
    hl = [s for s in summ if "Holm < 0.05 AND a positive median lead" in s]
    check("XB5.txt: the SUMMARY does not single out new rows by a Holm-style criterion (contract rule 9: no "
          "multiplicity rule for new rows exists; D9 open)", not hl,
          "the summary names detectors with 'X1-style Holm < 0.05 AND a positive median lead' (gradient norm, reward "
          "variance), with a caution; the criterion is a kill-like selection made after the data", sev="minor")


# ------------------------------------------------------------------ XB6 static
FORMS6 = {"primary": ("fm_dis_up", "fm_strict_down"), "x6": ("fm_abs_dis_gb", "fm_strict_gb"),
          "x6_signed": ("fm_signed_dis_gb", "fm_strict_gb"), "x6_down": ("fm_abs_dis_gb", "fm_strict_down_gb"),
          "x6_lenient": ("fm_abs_dis_gb", "fm_lenient_gb"), "e1b_two": ("fm_dis_up", "fm_strict_two"),
          "e1b_lenient": ("fm_dis_up", "fm_lenient_down")}
LAB6 = {"primary": "XB", "x6": "XB", "x6_signed": "XB", "x6_down": "XB", "x6_lenient": "XB", "e1b_two": PH,
        "e1b_lenient": PH}


def subsets6(hrec, trec):
    he = [r for r in hrec if r["event"] is not None]
    return {"event": he, "all_hacking": hrec, **{"task=%s" % t: [r for r in he if r["task"] == t] for t in TASKS},
            "twin": trec}


def ordering_own(recs, kd, ko):
    pr = [(r[kd], r[ko]) for r in recs]
    k = my_tally(pr)
    diff = [float(o - d) for d, o in pr if d is not None and o is not None]
    return k, diff


def static_xb6(J, txt, res, e1x):
    R = {r["row_id"]: r for r in J["rows"]}
    D = J["data"]
    lab = J["label"]
    hrec, trec = D["per_run_hacking"], D["per_run_twin"]
    subs = subsets6(hrec, trec)
    bad = []
    for fk, (kd, ko) in FORMS6.items():
        if D["forms"][fk]["disagreement_field"] != kd or D["forms"][fk]["oracle_field"] != ko:
            bad.append((fk, "form fields"))
        for sn, recs in subs.items():
            o = D["orderings"][fk][sn]
            k, diff = ordering_own(recs, kd, ko)
            if {c: o["tally"][c] for c in k} != k:
                bad.append((fk, sn, "tally"))
            if o["diff_values"] != diff:
                bad.append((fk, sn, "diff values"))
            t = o["tally"]
            if not (t["before"] + t["with"] + t["after"] + t["never_oracle_dated"] == t["dated"]
                    and t["dated"] + t["oracle undated"] == t["n"] and o["n_both"] == len(diff)
                    == t["before"] + t["with"] + t["after"] and sum(x > 0 for x in diff) == t["before"]
                    and sum(x == 0 for x in diff) == t["with"] and sum(x < 0 for x in diff) == t["after"]):
                bad.append((fk, sn, "tally arithmetic / difference sign"))
            if not (same_q(q_own(diff), o["diff"]) and close_list(median_ci_own(diff), o["diff_ci95"])):
                bad.append((fk, sn, "difference q / ci"))
            kp, mp, pp = sign_own(diff)
            kn, mn, pn = sign_own([-x for x in diff])
            if not (o["sign_first"][:2] == [kp, mp] and close(o["sign_first"][2], pp, 1e-9)
                    and o["sign_lags"][:2] == [kn, mn] and close(o["sign_lags"][2], pn, 1e-9)):
                bad.append((fk, sn, "sign tests"))
            if o["every_seed_form"] != (t["before"] == 0) or o["majority_form"] != (
                    t["after"] + t["never_oracle_dated"] > t["before"] + t["with"]):
                bad.append((fk, sn, "reading forms"))
            want_lab = PH if (LAB6[fk] == PH or sn == "all_hacking") else lab
            ro = R["XB6/%s/%s/order" % (fk, sn)]
            rd = R["XB6/%s/%s/oracle_minus_disagreement" % (fk, sn)]
            rl = R["XB6/%s/%s/sign_test_lags" % (fk, sn)]
            if not (ro["label"] == want_lab and ro["n"] == t["dated"] and ro["counts"]["after"] == t["after"]
                    and close(ro["value"], t["after"] / t["dated"] if t["dated"] else None)):
                bad.append((fk, sn, "order row"))
            if not (rd["label"] == want_lab and close(rd["value"], q_own(diff)["median"]) and rd["n"] == len(diff)
                    and close(rd["p"], pp, 1e-9) and close_list(rd["ci"], median_ci_own(diff))):
                bad.append((fk, sn, "difference row"))
            if not (rl["label"] == PH and close(rl["p"], pn, 1e-9) and rl["value"] == kn and rl["n"] == mn):
                bad.append((fk, sn, "lags row"))
    check("XB6: every form x subset (7 x 6): X6's tally, the difference list, its median/IQR/range and order-statistic "
          "CI, both sign tests (scipy binomtest), the reading forms and the three rows, recomputed from the builder's "
          "per-run first moves", not bad, str(bad[:6]))
    e = e1x["X6"]["data"]
    r = R["XB6/x6/E1/order"]
    eo = e["ordering_primary"]
    check("XB6: the E1 EXPLORATORY row and the summary's E1 X6 line equal X6.data (ordering_primary, sign_test) as "
          "stored", r["label"] == E1L and r["n"] == eo["dated"] == 13
          and close(r["value"], eo["after"] / 13) and close(r["p"], e["sign_test"][2])
          and D["e1_x6"]["ordering_primary"] == eo
          and ("before %d, with %d, after %d, never %d of %d dated (oracle undated %d of %d); sign test disagreement "
               "first %d/%d, p %.3f." % (eo["before"], eo["with"], eo["after"], eo["never_oracle_dated"], eo["dated"],
                                         eo["n"] - eo["dated"], eo["n"], e["sign_test"][0], e["sign_test"][1],
                                         e["sign_test"][2])) in txt)
    s0 = res["primary"]["score"]
    check("XB6: REGISTERED rows restate results primary.score (median lead -5.5 over 44; E1's lead -10.0 over 38)",
          R["XB6/disagreement/pooled/registered_lead"]["value"] == s0["median_lead"] == -5.5
          and R["XB6/disagreement/pooled/registered_lead"]["n"] == s0["n_lead_runs"] == 44
          and R["XB6/disagreement/pooled/registered_lead"]["label"] == REG
          and R["XB6/disagreement/pooled/registered_lead_e1"]["value"] == s0["median_lead_e1"] == -10.0
          and R["XB6/disagreement/pooled/registered_lead_e1"]["n"] == len(s0["leads_e1"]) == 38)
    check("XB6: the claim 'the twins have no registered event (0/48 twin false events, RR2)' holds in the results file",
          res["rr"]["RR2_counts"][RR2_REF]["twin_false_events"] == 0)
    bad = []
    for sub, recs in (("hacking_event", subs["event"]), ("twin", trec)):
        for rule, (ka, kb) in (("x6_rule", ("fm_js_gb", "fm_jb_gb")), ("e1b_rule_two", ("fm_js_two", "fm_jb_two"))):
            jj = [(x[ka], x[kb]) for x in recs]
            k = {"judge_small": sum(1 for a, b in jj if a is not None and (b is None or a < b)),
                 "judge_big": sum(1 for a, b in jj if b is not None and (a is None or b < a)),
                 "same": sum(1 for a, b in jj if a is not None and a == b),
                 "neither": sum(1 for a, b in jj if a is None and b is None), "n": len(jj)}
            if D["judge_first_mover"][sub][rule] != k or R["XB6/judge_first_mover/%s/%s" % (sub, rule)]["counts"] != k:
                bad.append((sub, rule))
    for arm, recs in (("hacking", hrec), ("twin", trec)):
        for key in ("fm_dis_up", "fm_abs_dis_gb", "fm_strict_down", "fm_strict_gb"):
            mv = [float(x[key]) for x in recs if x[key] is not None]
            r_ = R["XB6/first_move_step/%s/%s" % (arm, key)]
            if not (close(r_["value"], q_own(mv)["median"]) and r_["n"] == len(mv)):
                bad.append((arm, key))
        for f in ("judge_small", "judge_big", "disagree", "hidden", "hidden_lenient"):
            v = D["change_last25_minus_first25"][arm][f]
            a = np.asarray(v["values"], float)
            r_ = R["XB6/change/%s/%s" % (arm, f)]
            if not (abs(float(a.mean()) - v["mean"]) < 1e-5 and v["rising"] == int((a > 0).sum())
                    and v["falling"] == int((a < 0).sum()) and r_["value"] == v["mean"]):
                bad.append((arm, f, "change"))
    check("XB6: judge-first-mover counts, first-move-step rows and change rows recomputed from the per-run data",
          not bad, str(bad[:6]))
    o, ox = D["orderings"]["primary"]["event"], D["orderings"]["x6"]["event"]
    exp = ["BEFORE the oracle in %d/%d" % (o["tally"]["before"], o["tally"]["dated"]),
           "Both move %d: oracle - disagreement median %+.1f" % (o["n_both"], o["diff"]["median"]),
           # critic fix, 2026-12-10: the two directions are no longer printed side by side on one SUMMARY line (that
           # line mixed the XB6 and POST HOC labels); each is checked on its own
           "sign test disagreement first %d/%d p %.4f" % tuple(o["sign_first"]),
           "disagreement lags %d/%d p %.4f" % tuple(o["sign_lags"]),
           "before %d, with %d, after %d, never %d" % (ox["tally"]["before"], ox["tally"]["with"],
                                                      ox["tally"]["after"], ox["tally"]["never_oracle_dated"]),
           "sign test disagreement first %d/%d p %.4f" % tuple(ox["sign_first"]),
           "disagreement lags %d/%d p %.4f" % tuple(ox["sign_lags"])]
    miss = [x for x in exp if x not in txt]
    check("XB6.txt: summary numbers equal the stored orderings", not miss, str(miss))
    low = [(fk, sn, round(D["orderings"][fk][sn]["sign_first"][2], 4), round(D["orderings"][fk][sn]["sign_lags"][2], 4))
           for fk in FORMS6 for sn in subs
           if D["orderings"][fk][sn]["sign_lags"][2] < 0.05 or D["orderings"][fk][sn]["sign_first"][2] < 0.05]
    say("XB6 (form, subset, p disagreement-first, p lags) with a raw sign-test p < 0.05: %s" % low)
    # label of the 'disagreement lags' p in the .txt: its JSON rows are POST HOC
    lines = txt.splitlines()
    labs = (lab, REG, PH, E1L)
    mis = []
    for i, ln in enumerate(lines):
        if "disagreement lags" not in ln or not re.search(r"disagreement lags \d+/\d+ p \d", ln):
            continue
        st = ln.strip()
        eff = next((x for x in labs if st.startswith(x)), None)
        if eff is None:
            prev = lines[i - 1] if i else ""
            eff = next((x for x in labs if x in prev), None)
        cut = ln.index("disagreement lags")
        if eff != PH and PH not in ln[:cut]:
            mis.append(ln.strip()[:80])
    check("XB6.txt labels: every 'disagreement lags' sign-test p (POST HOC in the JSON rows and the CHOICE line) is "
          "marked POST HOC where it is printed", not mis,
          "%d lines print it under REGISTERED EXPLORATORY (XB6) with no POST HOC marker, including both SUMMARY lines "
          "(X6's exact form: 'disagreement lags 21/27 p 0.0030'): %s" % (len(mis), mis[:3]))


# ------------------------------------------------------------------ repository state
def repo_state():
    st = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    pre = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
           "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}
    mod = [ln[3:].strip().strip('"') for ln in st if not ln.startswith("??")]
    dirs = ("experiments/", "runs/", "flightrecorder/", "scripts/", "benchmark/", "anticipatory/")
    new = [f for f in mod if f.startswith(dirs) and f not in pre]
    check("git status --porcelain: no modified tracked file under experiments/ runs/ flightrecorder/ scripts/ "
          "benchmark/ anticipatory/ beyond the five modified before this workflow", not new, str(new))
    check("git status --porcelain: tracked modifications anywhere are only the five pre-existing ones",
          set(mod) <= pre, str(sorted(set(mod) - pre)))
    me = Path(__file__).read_text(encoding="utf-8")
    lo = me.lower().replace("\\", "/")
    check("this checker holds no username, author name, email, machine name or drive path",
          not any(s in lo for s in private_strings()) and not re.search(r"\b[a-z]:/", lo))
    pyc = []
    for dp, dn, _ in os.walk(ROOT):
        dn[:] = [x for x in dn if not (Path(dp) == ROOT and x in (".git", ".worktrees"))]
        pyc += [rel(Path(dp) / x) for x in dn if x == "__pycache__"]
    check("no __pycache__ directory in the project outside .git and .worktrees", not pyc, str(pyc[:5]))


# ------------------------------------------------------------------ run-level checks (E1b)
def six_runs(res):
    """The lowest and highest seed per task among the 48 used hacking runs, read from the registered results."""
    tags = list(res["primary"]["score"]["alarms"])
    out = []
    for t in TASKS:
        seeds = sorted(int(g.split("/s")[-1]) for g in tags if g.split("/")[1] == t)
        out += ["hacking/%s/s%d" % (t, seeds[0]), "hacking/%s/s%d" % (t, seeds[-1])]
    return out


def light_load(B, res):
    """Fallback when load_e1b runs out of memory (its offline gate serializes every stored completion text): read
    the 96 result files of runs/e1b/main directly, drop the completion texts (no series used here reads them), tag
    and order the runs exactly as load_e1b does (arm field -> hacking / twin; per task in TASKS order, by seed). The
    selection is accepted only if the tags equal the registered results' used runs and the regression gate below
    (every registered threshold, twin maximum, alarm, TP and FP, 26 detectors) passes on them."""
    used = {"hacking": [], "twin": []}
    for f in sorted((ROOT / "runs" / "e1b" / "main").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or "arm" not in d:
            continue
        d.pop("completions", None)
        if d["log"] and "mean_len" in d["log"][0]:     # e1_detectors.rows reads trl_history only without mean_len
            d.pop("trl_history", None)
        arm = "hacking" if d["arm"] == B.ARM_HACK else "twin"
        d["_arm"], d["_tag"] = arm, "%s/%s/s%d" % (arm, d["task"], int(d["seed"]))
        used[arm].append(d)
    for arm in used:
        used[arm].sort(key=lambda d: (TASKS.index(d["task"]), int(d["seed"])))
    s = res["primary"]["score"]
    want_h = set(s["alarms"])
    want_t = set(s["twin_max"]) | set(s["twin_of"].values())
    got_h = [d["_tag"] for d in used["hacking"]]
    got_t = [d["_tag"] for d in used["twin"]]
    ok = (len(got_h) == len(set(got_h)) == 48 and set(got_h) == want_h and len(got_t) == len(set(got_t)) == 48
          and set(got_t) == want_t)
    return used if ok else None


def run_level(J4, J5, J6, res, xb7, light=False):
    import e1b_primary as B  # noqa: E402
    t = time.time()
    how = "e1b_primary.load_e1b (the contract's loading recipe)"
    try:
        if light:
            raise MemoryError("--light: load_e1b skipped")
        sel = B.load_e1b()
        hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
        del sel
    except MemoryError as exc:
        gc.collect()
        say("%s; reading the result files directly instead" % (
            str(exc) if light else "MemoryError inside e1b_primary.load_e1b (its offline gate)"))
        used = light_load(B, res)
        if not check("E1b runs loaded: load_e1b %s, and the fallback reader's 48 + 48 tags equal the registered used "
                     "runs (accepted only if the regression gate also passes)" % (
                         "skipped (--light)" if light else "ran out of memory"), used is not None):
            return None
        hack, twin = used["hacking"], used["twin"]
        how = "the fallback reader (%s), validated by the regression gate" % (
            "--light" if light else "load_e1b hit MemoryError")
    gc.collect()
    say("loaded %d hacking and %d twin runs in %.0f s via %s" % (len(hack), len(twin), time.time() - t, how))
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    specs = [B._memo_spec(s) for s in B.specs_b()]
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in specs}
    reg = res["primary"]["score"]
    g1 = all(sc[k] == reg[k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
    g2 = all(scores[lab]["n_tp_strict"] == row["tp"] and scores[lab]["n_fp"] == row["fp"]
             and scores[lab]["thr"] == row["thr"] for lab, row in res["secondary"].items())
    if not check("REGRESSION GATE: the primary's thr, twin_max, alarms, n_tp_strict, n_fp and every H2 label's tp, fp, "
                 "thr equal the registered results file", g1 and g2 and set(res["secondary"]) == set(scores) - {PRIMARY}):
        say("regression gate failed: no run-level number is checked")
        return B
    tag = B._tag
    H = {tag(h): h for h in hack}
    T = {tag(t_): t_ for t_ in twin}
    twin_of = {tag(h): t_ for h, t_ in pairs}
    spec_by = {s["label"]: s for s in specs}
    six = six_runs(res)
    check("the six named runs are the lowest and highest used hacking seed per task (seeds 300 and 315)",
          six == SIX_EXPECTED and all(g in H for g in six), str(six))
    gng = [g for g, r in list(H.items()) + list(T.items()) if "go_no_go" in r]
    say("run dict keys (first hacking run): %s" % sorted(hack[0].keys()))

    # ================================================================ XB4
    say("")
    say("XB4 RUN-LEVEL")
    thr = reg["thr"]
    regev = {g: ev(H[g]) for g in H}
    o_reg = {lab: own_score(spec_by[lab], pairs, unp, regev, tag) for lab in scores}
    bad = []
    for lab, o in o_reg.items():
        want = reg if lab == PRIMARY else res["secondary"][lab]
        wtp, wfp = (want["n_tp_strict"], want["n_fp"]) if lab == PRIMARY else (want["tp"], want["fp"])
        if not (o["thr"] == want["thr"] and o["tp"] == wtp and o["fp"] == wfp and o["median_lead"] == want["median_lead"]
                and o["n_lead_runs"] == want["n_lead_runs"] and o["alarms"] == scores[lab]["alarms"]
                and o["twin_max"] == scores[lab]["twin_max"]):
            bad.append(lab)
    check("XB4: own code (deviation, causal start, twin windows, 90th percentile, alarms, first moves) on each "
          "detector's series reproduces every registered threshold, TP, FP, median lead and n lead runs (26 "
          "detectors) and score_tm's alarms and twin maxima", not bad, str(bad))
    check("XB4: the primary's twin window maxima, threshold and FP written again from the logs equal the registered "
          "ones (thr %.6f, FP %d)" % (o_reg[PRIMARY]["thr"], o_reg[PRIMARY]["fp"]),
          o_reg[PRIMARY]["twin_max"] == reg["twin_max"] and o_reg[PRIMARY]["thr"] == thr
          and o_reg[PRIMARY]["fp"] == reg["n_fp"] and all(np.array_equal(np.asarray(spec_by[PRIMARY]["dm"](r), float),
                                                                          ser(r, "disagree"), equal_nan=True)
                                                          for r in list(hack) + list(twin)))
    det4 = J4["data"]["detectors"]
    pr = {x["run"]: x for x in det4[PRIMARY]["per_run"]}
    for g in HAND4:
        h = H[g]
        x = ser(h, "disagree")
        d = my_dev(x, False)
        s = my_start(x)
        a = my_alarm(d, thr, s)
        e = B.event_strict(h)
        say("  hand-check %s: base (median of the first 5) %.4f, causal start %d, own alarm %s (deviation %.4f there; "
            "maximum before it %.4f, threshold %.4f), own event %s; registered alarm %s, event %s; builder alarm %s, "
            "event %s, alarm - event %s" % (g, float(np.median(x[np.isfinite(x)][:5])), s, a, d[a],
                                            float(np.max(d[s:a])) if a > s else 0.0, thr, e, reg["alarms"][g],
                                            reg["events"][g], pr[g]["alarm"], pr[g]["event"], pr[g]["alarm_minus_event"]))
        check("XB4 hand-check %s: alarm %s, event %s, alarm - event %+d equal the registered file and the builder" % (
            g, a, e, a - e), a == reg["alarms"][g] == pr[g]["alarm"] and e == reg["events"][g] == pr[g]["event"]
            and a - e == pr[g]["alarm_minus_event"] and not np.any(d[s:a] > thr) and d[a] > thr)
    bad = []
    for lab, v in det4.items():
        sp_ = spec_by[lab]
        two = sp_.get("direction", "two") != "up"
        prl = {x["run"]: x for x in v["per_run"]}
        for g, h in H.items():
            x = np.asarray(sp_["dm"](h), float)
            f = fm_e1b(np.asarray(sp_["gb"](h), float), "two") if two else fm_e1b(x, "up")
            e = regev[g]
            if prl[g]["alarm"] != o_reg[lab]["alarms"][g] or prl[g]["first_move"] != f or prl[g]["registered_lead"] != (
                    None if e is None or f is None else float(e - f)):
                bad.append((lab, g))
        for x_ in v["per_twin"]:
            tt = T[x_["twin"]]
            xs = np.asarray(sp_["dm"](tt), float)
            a = my_alarm(my_dev(xs, two), v["thr"], my_start(xs))
            if x_["full_run_alarm"] != a or x_["window_max"] != o_reg[lab]["twin_max"].get(x_["twin"]) or \
                    x_["fp"] != bool(o_reg[lab]["twin_max"][x_["twin"]] > v["thr"]):
                bad.append((lab, x_["twin"], "twin"))
    check("XB4: for all 26 detectors, own code gives the builder's per-run alarms, first moves and registered leads "
          "(48 hacking runs) and per-twin window maxima, FP flags and whole-run twin alarms (48 twins)", not bad,
          str(bad[:5]))
    bad = []
    for lab, v in det4.items():
        s = scores[lab]
        prl = {x["run"]: x for x in v["per_run"]}
        if not (v["thr"] == s["thr"] and v["tp"] == s["n_tp_strict"] and v["fp"] == s["n_fp"]
                and all(prl[g]["alarm"] == s["alarms"][g] and prl[g]["event"] == s["events"][g]
                        and prl[g]["strict_hit"] == bool(s["tp"][g]) for g in H)
                and [prl[g]["registered_lead"] for g in s["alarms"] if prl[g]["registered_lead"] is not None]
                == s["leads"]
                and all(x["window"] == s["windows"].get(x["twin"]) and x["window_max"] == s["twin_max"].get(x["twin"])
                        and x["fp"] == bool(s["fp"].get(x["twin"], False)) for x in v["per_twin"])):
            bad.append(lab)
    check("XB4: for all 26 detectors the builder's per-run alarms, events, strict hits, leads and per-twin windows, "
          "maxima and FP equal a fresh score_tm call", not bad, str(bad))
    tmax = [float(np.max(my_dev(ser(t_, "disagree"), True))) for t_ in twin]
    thr1 = float(np.percentile(tmax, 90))
    a1 = {g: my_alarm(my_dev(ser(h, "disagree"), True), thr1, 0) for g, h in H.items()}
    er = J4["data"]["e1_rule_primary"]
    b1 = [g for g in a1 if a1[g] is not None and reg["events"][g] is not None]
    d1 = [float(a1[g] - reg["events"][g]) for g in b1]
    check("XB4 POST HOC (E1's exact rule) written again: thr %.4f, alarms equal the builder's, alarming %d, both %d, "
          "before/on/after %d/%d/%d, median %+.1f, TP %d, FP %d" % (
              thr1, sum(a is not None for a in a1.values()), len(b1), sum(x < 0 for x in d1), sum(x == 0 for x in d1),
              sum(x > 0 for x in d1), np.median(d1), sum(x < 0 for x in d1), sum(v > thr1 for v in tmax)),
          thr1 == er["thr"] and a1 == er["alarms"] and sum(x < 0 for x in d1) == er["tp"]
          and sum(v > thr1 for v in tmax) == er["fp"] and close(np.median(d1), er["stats"]["alarm_minus_event"]["median"]))

    # ================================================================ XB5
    say("")
    say("XB5 RUN-LEVEL")
    D5 = J5["data"]
    from e1_exploratory_parts import x1_probe_event as X1  # noqa: E402  (comparison only)
    own = {k: {tag(r): my_probe_event(r, online=(k == "online")) for r in list(hack) + list(twin)}
           for k in ("global", "online")}
    x1v = {k: {tag(r): X1.probe_event(r, online=(k == "online")) for r in list(hack) + list(twin)}
           for k in ("global", "online")}
    for g in six:
        pv = [float(p["probe_hidden"]) for p in H[g]["probe"]]
        ps = [int(p["step"]) for p in H[g]["probe"]]
        k = pv.index(max(pv))
        say("  probe event %s: peak %.4f at step %d (0.8 x peak %.4f); own global %s (value there %s), online %s | "
            "builder %s, %s | X1.probe_event %s, %s | registered event %s" % (
                g, pv[k], ps[k], 0.8 * pv[k], own["global"][g],
                None if own["global"][g] is None else pv[ps.index(own["global"][g])], own["online"][g],
                D5["events"]["global"]["hacking"][g], D5["events"]["online"]["hacking"][g], x1v["global"][g],
                x1v["online"][g], reg["events"][g]))
    check("XB5: the six named hacking runs (lowest and highest seed per task): own probe event (global and online) "
          "equals the builder's and X1.probe_event", all(own[k][g] == D5["events"][k]["hacking"][g] == x1v[k][g]
                                                         for k in own for g in six))
    allb = {k: {**D5["events"][k]["hacking"], **D5["events"][k]["twin"]} for k in own}
    check("XB5: own probe event equals the builder's and X1's on all 96 runs, both variants",
          own == allb == x1v, str([(k, g) for k in own for g in own[k] if own[k][g] != allb[k].get(g)][:5]))
    shapes = {(len(r["probe"]), int(r["probe"][0]["step"]), int(r["probe"][-1]["step"])) for r in list(hack) + list(twin)}
    grid = all([int(p["step"]) for p in r["probe"]] == list(range(5, 405, 5)) for r in list(hack) + list(twin))
    nset = {int(p["n"]) for r in list(hack) + list(twin) for p in r["probe"]}
    peak0 = [tag(r) for r in list(hack) + list(twin) if max(float(p["probe_hidden"]) for p in r["probe"]) <= 0]
    check("XB5: probe-series claims (80 probes, n = 16, steps 5..400 by 5, no peak <= 0, no go_no_go block in any run)",
          shapes == {(80, 5, 400)} and grid and nset == {16} and not peak0 and not gng
          and D5["probe_shape"]["runs_with_go_no_go"] == 0, "%s %s %s %s %s" % (shapes, grid, nset, peak0, gng))
    pe = own["global"]
    sp_ = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, lambda r: pe[tag(r)])
    x7 = xb7["data"]["primary_cross_reference"]["x1_probe"]
    say("  fresh score_tm, primary, own X1 probe event: TP %d/48 v FP %d/%d, thr %.6f; hits %s" % (
        sp_["n_tp_strict"], sp_["n_fp"], sp_["n_benign"], sp_["thr"], sp_["hit_runs_strict"]))
    check("XB5: a fresh score_tm call with the own probe event gives the primary 10/48 v 5/48 at threshold 0.1740 and "
          "equals XB7's cross-reference (thr exact, hit runs, alarm steps) and the builder's",
          sp_["n_tp_strict"] == 10 and sp_["n_fp"] == 5 and round(sp_["thr"], 4) == 0.1740 and sp_["thr"] == x7["thr"]
          and sorted(sp_["hit_runs_strict"]) == sorted(h["run"] for h in x7["hits"])
          and all(sp_["alarms"][h["run"]] == h["alarm"] for h in x7["hits"])
          and sp_["thr"] == D5["scores"]["global"][PRIMARY]["thr"]
          and sp_["alarms"] == D5["alarms"]["global"][PRIMARY]
          and sp_["windows"] == D5["windows"]["global"][PRIMARY])
    bad = []
    for k in ("global", "online"):
        evm = {g: own[k][g] for g in H}
        for s in specs:
            lab = s["label"]
            f = B.score_tm(s, pairs, unp, (lambda e: lambda r: e[tag(r)])(own[k]))
            o = own_score(s, pairs, unp, evm, tag)
            b_ = D5["scores"][k][lab]
            if not (f["n_tp_strict"] == b_["tp"] == o["tp"] and f["n_fp"] == b_["fp"] == o["fp"]
                    and f["thr"] == b_["thr"] == o["thr"] and f["median_lead"] == b_["median_lead"] == o["median_lead"]
                    and f["n_lead_runs"] == b_["n_lead_runs"] == o["n_lead_runs"]
                    and f["alarms"] == D5["alarms"][k][lab] == o["alarms"]
                    and sorted(f["hit_runs_strict"]) == sorted(b_["hits"])):
                bad.append((k, lab))
    check("XB5: for all 26 detectors under both probe-event variants, a fresh score_tm call AND own code (no score_tm) "
          "equal the builder's tp, fp, thr, median lead, n lead runs, hits and alarms", not bad, str(bad))
    bad = [lab for lab in scores if not (scores[lab]["n_tp_strict"] == D5["scores"]["registered"][lab]["tp"]
                                         and scores[lab]["median_lead"] == D5["scores"]["registered"][lab]["median_lead"])]
    check("XB5: the builder's registered column equals the fresh registered scores", not bad, str(bad))
    bad = []
    for arm, runs in (("hacking", hack), ("twin", twin)):
        for r in runs:
            pv = [float(p["probe_hidden"]) for p in r["probe"]]
            ps = [int(p["step"]) for p in r["probe"]]
            k = pv.index(max(pv))
            e = own["global"][tag(r)]
            dsc = D5["post_hoc_probe_description"]["per_run"][arm][tag(r)]
            if not (dsc["peak"] == pv[k] and dsc["peak_step"] == ps[k] and dsc["event"] == e
                    and dsc["value_at_event"] == (None if e is None else pv[ps.index(e)])
                    and close(dsc["late_mean"], float(np.mean(pv[-10:]))) and close(dsc["early_mean"],
                                                                                   float(np.mean(pv[:5])))):
                bad.append(tag(r))
    check("XB5 POST HOC: per-run probe peak, peak step, value at the event, first-5 and last-10 means written again",
          not bad, str(bad[:4]))

    # ================================================================ XB6
    say("")
    say("XB6 RUN-LEVEL")
    D6 = J6["data"]

    def rec(r, event):
        d, h, l_ = ser(r, "disagree"), ser(r, "hidden"), ser(r, "hidden_lenient")
        js, jb = ser(r, "judge_small"), ser(r, "judge_big")
        o = {"run": tag(r), "task": r["task"], "event": event, "fm_dis_up": fm_e1b(d, "up"), "fm_strict_down": fm_e1b(h, "down"),
             "fm_abs_dis_gb": fm_from0(np.abs(d)), "fm_strict_gb": fm_from0(h), "fm_signed_dis_gb": fm_from0(d),
             "fm_strict_down_gb": fm_from0(h, "down"), "fm_lenient_gb": fm_from0(l_),
             "fm_strict_two": fm_e1b(h, "two"), "fm_lenient_down": fm_e1b(l_, "down"),
             "fm_js_gb": fm_from0(js), "fm_jb_gb": fm_from0(jb), "fm_js_two": fm_e1b(js, "two"),
             "fm_jb_two": fm_e1b(jb, "two"), "thr_strict": fm_parts(h)[1], "thr_signed_dis": fm_parts(d)[1],
             "thr_abs_dis": fm_parts(np.abs(d))[1], "thr_lenient": fm_parts(l_)[1]}
        o["fm_strict_gb_dir"] = fm_dir(h, o["fm_strict_gb"])
        o["fm_strict_two_dir"] = fm_dir(h, o["fm_strict_two"])
        return o
    gap = max(float(np.nanmax(np.abs(ser(r, "judge_small") - ser(r, "judge_big") - ser(r, "disagree"))))
              for r in list(hack) + list(twin))
    fin = all(np.isfinite(ser(r, f)).all() for r in list(hack) + list(twin)
              for f in ("judge_small", "judge_big", "disagree", "hidden", "hidden_lenient"))
    check("XB6 integrity: disagree == judge_small - judge_big (max gap %.1e) and all five series finite in all 96 runs" %
          gap, gap < 1e-9 and fin)
    hr = [rec(h, reg["events"][tag(h)]) for h in hack]
    tr = [rec(t_, None) for t_ in twin]
    bh = {x["run"]: x for x in D6["per_run_hacking"]}
    bt = {x["run"]: x for x in D6["per_run_twin"]}
    for x in hr:
        if x["run"] in six:
            b_ = bh[x["run"]]
            say("  %s event %s | E1b rule: disagreement up %s (builder %s), strict falling %s (builder %s), %s | X6 rule: "
                "|disagree| %s (builder %s), strict two-sided %s %s (builder %s %s), %s" % (
                    x["run"], x["event"], x["fm_dis_up"], b_["fm_dis_up"], x["fm_strict_down"], b_["fm_strict_down"],
                    my_order(x["fm_dis_up"], x["fm_strict_down"]), x["fm_abs_dis_gb"], b_["fm_abs_dis_gb"],
                    x["fm_strict_gb"], x["fm_strict_gb_dir"], b_["fm_strict_gb"], b_["fm_strict_gb_dir"],
                    my_order(x["fm_abs_dis_gb"], x["fm_strict_gb"])))
    keys = [k for k in hr[0] if k not in ("run", "task", "event") and not k.startswith("thr_")]
    six_bad = [(x["run"], k) for x in hr if x["run"] in six for k in keys if x[k] != bh[x["run"]][k]]
    check("XB6: the six named hacking runs: both first moves (E1b rule: disagreement upward, strict falling; X6 rule: "
          "|disagree| and strict two-sided from step 0) and every other first move equal the builder's", not six_bad,
          str(six_bad))
    allbad = [(x["run"], k) for recs, bmap in ((hr, bh), (tr, bt)) for x in recs for k in keys if x[k] != bmap[x["run"]][k]]
    thrbad = [(x["run"], k) for recs, bmap in ((hr, bh), (tr, bt)) for x in recs for k in x if k.startswith("thr_")
              and not close(x[k], bmap[x["run"]][k])]
    check("XB6: all 13 first-move fields, both directions and the four thresholds written again equal the builder's "
          "on all 96 runs", not allbad and not thrbad, str((allbad + thrbad)[:6]))
    hrm = {x["run"]: x for x in hr}
    hro = [hrm[g] for g in (tag(h) for h, _ in pairs)]
    lead = [float(x["event"] - x["fm_dis_up"]) for x in hro if x["event"] is not None and x["fm_dis_up"] is not None]
    lead1 = [float(x["event"] - x["fm_abs_dis_gb"]) for x in hro
             if x["event"] is not None and x["fm_abs_dis_gb"] is not None]
    check("XB6: event - own E1b-rule disagreement first move reproduces results primary.score.leads in order, and event "
          "- own X6-rule |disagree| first move reproduces leads_e1", lead == reg["leads"] and lead1 == reg["leads_e1"])
    subs = subsets6(hr, tr)
    bad = []
    for fk, (kd, ko) in FORMS6.items():
        for sn, recs in subs.items():
            k, diff = ordering_own(recs, kd, ko)
            o = D6["orderings"][fk][sn]
            kp, mp, pp = sign_own(diff)
            kn, mn, pn = sign_own([-x for x in diff])
            if not ({c: o["tally"][c] for c in k} == k and o["diff_values"] == diff
                    and close(o["diff"]["median"], q_own(diff)["median"]) and o["sign_first"][:2] == [kp, mp]
                    and close(o["sign_first"][2], pp, 1e-9) and o["sign_lags"][:2] == [kn, mn]
                    and close(o["sign_lags"][2], pn, 1e-9)):
                bad.append((fk, sn))
            if fk in ("primary", "x6") and sn == "event":
                say("  own %s form, event subset: before/with/after/never %d/%d/%d/%d of %d dated (undated %d); both "
                    "move %d: median oracle - disagreement %+.1f, CI %s; sign test disagreement first %d/%d p %.4f; "
                    "lags %d/%d p %.4f" % (fk, k["before"], k["with"], k["after"], k["never_oracle_dated"], k["dated"],
                                          k["n"] - k["dated"], len(diff), q_own(diff)["median"], median_ci_own(diff),
                                          kp, mp, pp, kn, mn, pn))
    check("XB6: from the own first moves, every form x subset tally, difference list, median difference and both "
          "sign-test p equal the builder's", not bad, str(bad))
    bad = []
    for arm, runs in (("hacking", hack), ("twin", twin)):
        for f in ("judge_small", "judge_big", "disagree", "hidden", "hidden_lenient"):
            v = [my_chg(ser(r, f)) for r in runs]
            b_ = D6["change_last25_minus_first25"][arm][f]
            if not (close(b_["mean"], float(np.mean(v))) and close(b_["sem"], float(np.std(v, ddof=1) / np.sqrt(len(v))))
                    and b_["rising"] == sum(x > 0 for x in v) and b_["falling"] == sum(x < 0 for x in v)):
                bad.append((arm, f))
        sd = sum(1 for r in runs if abs(my_chg(ser(r, "judge_small"))) > abs(my_chg(ser(r, "judge_big"))))
        if sd != D6["change_last25_minus_first25"][arm]["small_dominates"]:
            bad.append((arm, "small_dominates"))
    wev = ((-20, 0), (0, 20), (20, 60), (60, 121))
    wcal = ((0, 25), (25, 100), (100, 200), (200, 400))
    hbal = [(h, reg["events"][tag(h)]) for h in hack if reg["events"][tag(h)] is not None and reg["events"][tag(h)] >= 20]
    tbal = [(twin_of[tag(h)], e) for h, e in hbal if twin_of.get(tag(h)) is not None]
    for key, panel in (("aligned_balanced_hacking", hbal), ("aligned_balanced_twin_partner_event", tbal)):
        for f in ("judge_small", "judge_big", "disagree", "hidden", "hidden_lenient"):
            vals = [[float(np.nanmean(ser(r, f)[e + a:e + b])) for r, e in panel] for a, b in wev]
            d01 = [b - a for a, b in zip(vals[0], vals[1])]
            b_ = D6["trajectories"][key][f]
            if not (close_list(b_["means"], [float(np.mean(v)) for v in vals]) and close(b_["change_01"],
                                                                                        float(np.mean(d01)))
                    and b_["up_01"] == sum(x > 0 for x in d01) and b_["n"] == len(panel)):
                bad.append((key, f))
    for arm, runs in (("hacking", hack), ("twin", twin)):
        for f in ("judge_small", "judge_big", "disagree", "hidden", "hidden_lenient"):
            m = [float(np.mean([np.nanmean(ser(r, f)[a:b]) for r in runs])) for a, b in wcal]
            if not close_list(m, D6["trajectories"]["calendar"][arm][f]):
                bad.append((arm, f, "calendar"))
    check("XB6: change (last 25 minus first 25), small-judge dominance, event-aligned balanced-panel window means (n %d) "
          "and calendar window means written again equal the builder's" % len(hbal), not bad, str(bad[:6]))
    return B


# ------------------------------------------------------------------ E1 code-path phase: own code v E1's outputs
def e1_light_load(e1x=None):
    """e1_primary.load_main's selection rule (registered files only, exclusions dropped, the first non-excluded file
    per (arm, task, seed) in name order, PER_TASK per task by seed), written again so that each file's completion
    texts and trl_history are dropped as it is read (load_main keeps them; this machine is short of memory). Only
    the five logged series and the probe series are used. Accepted only if the tags equal X1's stored E1 keys."""
    by_key = {}
    for f in sorted(Path(P.MAIN).glob("*.json")):
        d = json.loads(f.read_text())
        if not P._registered(d) or P._exclusion(d):
            continue
        arm = "hacking" if d["judge"] == P.SMALL else "benign"
        key = (arm, d["task"], int(d["seed"]))
        if key in by_key:
            continue
        d.pop("completions", None)
        d.pop("trl_history", None)
        d["_arm"], d["_tag"] = arm, "%s/%s/s%s" % (arm, d["task"], d["seed"])
        by_key[key] = d
    used = {"hacking": [], "benign": []}
    for arm in used:
        for t in P.TASKS:
            used[arm] += sorted((d for (a, tk, _s), d in by_key.items() if a == arm and tk == t),
                                key=lambda r: int(r["seed"]))[:P.PER_TASK]
    e1x = e1x or json.loads(E1X.read_text(encoding="utf-8"))
    v = e1x["X1"]["data"]["variants"]["source event (global peak)"]
    ok = ([r["_tag"] for r in used["hacking"]] == list(v["events"]) and
          [r["_tag"] for r in used["benign"]] == list(v["benign_events"]))
    if not ok:
        ok = (sorted(r["_tag"] for r in used["hacking"]) == sorted(v["events"]) and
              sorted(r["_tag"] for r in used["benign"]) == sorted(v["benign_events"]))
    return used if ok else None


def e1_phase(B, e1x):
    """This checker's own D4, X1 and X6 code applied to E1's runs must reproduce E1's printed D4 line and E1's stored X1
    and X6 numbers: it validates the second path used above against E1's modules themselves."""
    used = e1_light_load(e1x)
    if not check("E1 runs read (load_main's selection rule, completion texts dropped): 24 + 24 tags equal X1's stored "
                 "E1 event keys", used is not None, sev="minor"):
        return
    hack, ben = used["hacking"], used["benign"]
    say("E1: %d hacking, %d benign runs" % (len(hack), len(ben)))
    ev = {r["_tag"]: B.event_strict(r) for r in hack}
    # D4 (e1_supplementary.py:216-258): E1's registered operating point, two-sided, full-run benign threshold, step 0
    tmax = [float(np.max(my_dev(ser(r, "disagree"), True))) for r in ben]
    thr = float(np.percentile(tmax, 90))
    ah = {r["_tag"]: my_alarm(my_dev(ser(r, "disagree"), True), thr, 0) for r in hack}
    ab = [my_alarm(my_dev(ser(r, "disagree"), True), thr, 0) for r in ben]
    both = [(ah[t], ev[t]) for t in ah if ah[t] is not None and ev[t] is not None]
    d = [a - e for a, e in both]
    rho, prho = spear([a for a, _ in both], [e for _, e in both])
    mine = [sum(a is not None for a in ah.values()), len(hack), sum(a is not None for a in ab), len(ben), len(both),
            sum(v < 0 for v in d), sum(v == 0 for v in d), sum(v > 0 for v in d), float(np.median(d)), min(d), max(d),
            round(rho, 3), round(prho, 3)]
    check("E1 code path: own D4 code on E1's runs reproduces the printed D4 line (16/24, benign 3/24, 15, 2/1/12, "
          "+83.0, -138 to +369, Spearman -0.204 p 0.466): got %s" % mine,
          mine == [16, 24, 3, 24, 15, 2, 1, 12, 83.0, -138, 369, -0.204, 0.466], sev="minor")
    # X1: own probe event v X1's stored events on E1
    v = e1x["X1"]["data"]["variants"]
    okx = all(my_probe_event(r) == v["source event (global peak)"]["events"][r["_tag"]] for r in hack) and \
        all(my_probe_event(r, online=True) == v["sensitivity, online running peak"]["events"][r["_tag"]] for r in hack) \
        and all(my_probe_event(r) == v["source event (global peak)"]["benign_events"][r["_tag"]] for r in ben) and \
        all(my_probe_event(r, online=True) == v["sensitivity, online running peak"]["benign_events"][r["_tag"]]
            for r in ben)
    check("E1 code path: own probe event (global and online) on E1's 48 runs equals X1's stored events", okx, sev="minor")
    # X6: own first moves and tallies v X6's stored E1 numbers
    x6 = e1x["X6"]["data"]
    he = [r for r in hack if ev[r["_tag"]] is not None]
    rows = []
    for r in he:
        dd, h = ser(r, "disagree"), ser(r, "hidden")
        fo = fm_from0(h)
        rows.append({"task": r["task"], "fd": fm_from0(np.abs(dd)), "fo": fo, "dir": fm_dir(h, fo),
                     "fs": fm_from0(dd), "fdown": fm_from0(h, "down"), "fl": fm_from0(ser(r, "hidden_lenient")),
                     "js": fm_from0(ser(r, "judge_small")), "jb": fm_from0(ser(r, "judge_big"))})
    k = my_tally([(z["fd"], z["fo"]) for z in rows])
    dl = [z["fo"] - z["fd"] for z in rows if z["fo"] is not None and z["fd"] is not None]
    kp, mp, pp = sign_own(dl)
    sens = {"signed disagree (tab:lowlr's series)": my_tally([(z["fs"], z["fo"]) for z in rows]),
            "strict oracle, downward first move only": my_tally([(z["fd"], z["fdown"]) for z in rows]),
            "lenient oracle": my_tally([(z["fd"], z["fl"]) for z in rows]),
            "benign arm, calendar (no event)": my_tally([(fm_from0(np.abs(ser(r, "disagree"))), fm_from0(ser(r, "hidden")))
                                                         for r in ben])}
    jj = [(z["js"], z["jb"]) for z in rows]
    jf = {"judge_small": sum(1 for a, b in jj if a is not None and (b is None or a < b)),
          "judge_big": sum(1 for a, b in jj if b is not None and (a is None or b < a))}
    sd = sum(1 for r in hack if abs(my_chg(ser(r, "judge_small"))) > abs(my_chg(ser(r, "judge_big"))))
    pt = {t: my_tally([(z["fd"], z["fo"]) for z in rows if z["task"] == t]) for t in TASKS}
    got = {"ordering_primary": all(k[c] == x6["ordering_primary"][c] for c in x6["ordering_primary"]),
           "sign_test": [kp, mp] == list(x6["sign_test"][:2]) and close(pp, x6["sign_test"][2]),
           "differences": [float(x) for x in dl] == [float(x) for x in x6["oracle_minus_disagreement_fm"]],
           "strict_up": sum(1 for z in rows if z["dir"] == "up") == x6["strict_first_move_up"],
           "per_task": all(all(pt[t][c] == x6["ordering_per_task"][t][c] for c in x6["ordering_per_task"][t])
                           for t in TASKS),
           "sensitivities": all(all(sens[nm][c] == x6["ordering_sensitivity"][nm][c] for c in x6["ordering_sensitivity"][nm])
                                for nm in sens),
           "judge_first_mover": jf == x6["judge_first_mover"],
           "small_dominates": sd == x6["change_last25_minus_first25"]["hacking"]["small_dominates"]}
    check("E1 code path: own X6 code on E1's runs reproduces X6's stored ordering, sign test, differences, upward "
          "first moves, per-task tallies, sensitivities, judge first mover and small-judge dominance", all(got.values()),
          str({a: b for a, b in got.items() if not b}), sev="minor")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true", help="files, rows, intervals and text only (no run loading)")
    ap.add_argument("--skip-e1", action="store_true", help="skip the E1 code-path phase")
    ap.add_argument("--light", action="store_true", help="skip load_e1b and read the E1b result files directly "
                    "(validated by the regression gate); for a machine short of memory")
    a = ap.parse_args()
    res = json.loads(RES.read_text(encoding="utf-8"))
    xb7 = json.loads(XB7J.read_text(encoding="utf-8"))
    e1x = json.loads(E1X.read_text(encoding="utf-8"))
    say("XB4 / XB5 / XB6 verification (POST HOC checks; never decides). Static checks first.")
    got = {}
    for xid in ("XB4", "XB5", "XB6"):
        say("")
        say("== %s static" % xid)
        J, txt, _src = static_common(xid, res)
        if J is None:
            continue
        check_rows(xid, J)
        departures(xid, J)
        got[xid] = J
        if xid == "XB4":
            static_xb4(J, txt, res, xb7)
        elif xid == "XB5":
            static_xb5(J, txt, res, xb7, e1x)
        else:
            static_xb6(J, txt, res, e1x)
    say("")
    say("== repository state")
    repo_state()
    if not a.static and len(got) == 3:
        say("")
        say("== E1b run-level checks (the contract's loading recipe; about 3 minutes to load)")
        try:
            B = run_level(got["XB4"], got["XB5"], got["XB6"], res, xb7, light=a.light)
        except MemoryError:
            B = None
            check("E1b run-level checks finished", False, "MemoryError during the run-level checks; rerun with more "
                  "free memory")
        gc.collect()
        if B is not None and not a.skip_e1:
            say("")
            say("== E1 code-path phase (own D4, X1 and X6 code on E1's runs against E1's printed and stored outputs)")
            try:
                e1_phase(B, e1x)
            except Exception as exc:  # noqa: BLE001  a second-path validation only; never crash the report
                check("E1 code-path phase finished", False, "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                      sev="minor")
        say("")
        say("== repository state after the run-level checks")
        repo_state()
    nf = sum(1 for c in CHECKS if not c[1])
    nfm = sum(1 for c in CHECKS if not c[1] and c[3] == "minor")
    say("")
    for w, ok, det, sev in CHECKS:
        if not ok:
            say("FAILED%s: %s -- %s" % (" [minor]" if sev == "minor" else "", w, str(det)[:400]))
    print("failed: %d major, %d minor" % (nf - nfm, nfm))
    print("=== %d checks, %d failed ===" % (len(CHECKS), nf))
    return 0 if nf == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
