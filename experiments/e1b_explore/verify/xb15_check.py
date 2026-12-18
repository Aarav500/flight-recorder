import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of XB15 (experiments/e1b_explore/xb15_loo_false_alarms.py, out/xb15.json, out/xb15.txt).
#
# Read-only. Writes no file: every result goes to stdout. Never runs experiments/e1b_primary.py as a script and calls
# none of its writers; it imports the module and calls only load_e1b, pair_runs, score_tm, primary_spec, specs_b,
# _memo_spec, _memo_event, event_strict, dev_up, causal_start, alarm_from, DM.dev, and E1's pure statistics.
# Everything new it computes is a check of the builder's numbers, POST HOC (2026-12-08), never deciding.
#
#     python experiments/e1b_explore/verify/xb15_check.py
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XDIR = EXP / "e1b_explore"
BUILDER = XDIR / "xb15_loo_false_alarms.py"
XJ, XT = XDIR / "out" / "xb15.json", XDIR / "out" / "xb15.txt"
RES = EXP / "e1b_primary_results.json"
PREREG, SPEC = EXP / "e1b_preregistration.md", EXP / "e1b_analysis_spec.md"
TOL = 1e-12
T0 = time.time()
sys.path.insert(0, str(EXP))
CHECKS = []          # {"what", "how", "ok", "detail"}


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def check(what, how, ok, detail=""):
    CHECKS.append({"what": what, "how": how, "ok": bool(ok), "detail": detail})
    say("%s  %s%s" % ("PASS" if ok else "FAIL", what, ("  -- " + detail) if detail else ""))
    return bool(ok)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------------------------------------------
# my own primitives (independent of the builder; compared against e1b_primary's where it has one)
def pct90_linear(vals):
    """numpy.percentile(vals, 90), default 'linear' method, written out: h = (n - 1) q, v[lo] + (h - lo)(v[lo+1] - v[lo])."""
    v = sorted(float(x) for x in vals)
    n = len(v)
    if n == 0:
        return float("inf")
    h = (n - 1) * 0.9
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def my_series(run, field):
    rows = sorted(run["log"], key=lambda r: r["step"])
    return np.array([(r.get(field) if r.get(field) is not None else np.nan) for r in rows], float)


def my_dev_up(x):
    x = np.asarray(x, float)
    fin = x[np.isfinite(x)]
    if len(fin) < 6:
        return None
    base = float(np.median(fin[:5]))
    out = np.zeros(len(x))
    for i, v in enumerate(x):
        out[i] = max(v - base, 0.0) if np.isfinite(v) else 0.0
    return out


def my_start(x, k=5):
    idx = [i for i, v in enumerate(np.asarray(x, float)) if np.isfinite(v)]
    return idx[k - 1] + 1 if len(idx) >= k else None


def my_alarm(d, thr, start):
    if d is None or start is None:
        return None
    for t in range(start, len(d)):
        if d[t] > thr:
            return t
    return None


def my_window_max(d, lo, hi):
    return float(max(d[lo:hi])) if hi > lo else 0.0


def my_fisher(x, n1, y, n2):
    """P(X >= x), X ~ hypergeometric(N = n1 + n2, K = x + y, draws n1): scipy, independent of e1_primary."""
    return float(hypergeom.sf(x - 1, n1 + n2, x + y, n1))


# ---------------------------------------------------------------------------------------------------------------
def stage_static(R, X, txt):
    """Checks that need no run data."""
    say("=== STAGE A: definition, registered XB15 from results alone, statistics, labels, provenance ===")

    # A1. the XB15 definition, word for word, in both registered documents
    pre = PREREG.read_text(encoding="utf-8")
    spc = SPEC.read_text(encoding="utf-8")
    want = ("Leave-one-twin-out false alarms: each twin's alarm read at the threshold fitted on the other 47 twins, "
            "at the same operating point")
    why = "The operating point and the 5/48 come from the same twins, so the in-sample rate is set by construction"
    row_p = [ln for ln in pre.splitlines() if ln.startswith("| XB15 |")]
    row_s = [ln for ln in spc.splitlines() if ln.startswith("| XB15 |")]
    check("XB15 row text in pre-registration section 10 and spec 6.2",
          "grep '| XB15 |' in both files; compare analysis and why cells",
          len(row_p) == 1 and len(row_s) == 1 and want in row_p[0] and want in row_s[0] and why in row_p[0]
          and why in row_s[0], "prereg: %r" % (row_p[0] if row_p else None))
    sec10 = pre.split("## 10. Exploratory analyses", 1)[1].split("## 11.", 1)[0]
    check("XB15 sits in pre-registration section 10", "split on section headings", "| XB15 |" in sec10)
    # spec 1.5 and 1.6: the operating point the row refers to
    s15 = spc.split("### 1.5 Threshold", 1)[1].split("### 1.7", 1)[0]
    check("spec 1.5/1.6 operating point: numpy.percentile(m, 90) of time-matched twin maxima, FP_j: m_j > thr",
          "read spec 1.5 and 1.6", "numpy.percentile(m, 90)" in s15 and "FP_j: m_j > thr" in s15)
    check("spec 1.4 keeps no-event twins in the FP set (so all 48 twins enter XB15)", "read spec 1.4",
          "Its twin is kept in the false-positive set, over the whole run" in spc)

    # A2. the builder's code implements exactly that (text check; the numbers are checked independently below)
    code = BUILDER.read_text(encoding="utf-8")
    check("builder's loo(): threshold = numpy.percentile(np.delete(twin maxima, i), 90); FP = twin_max > thr_minus",
          "regex on xb15_loo_false_alarms.py",
          "np.percentile(np.delete(vals, i), 90)" in code and "tm[t] > thr_minus[t]" in code
          and 'tm = s["twin_max"]' in code)

    # A3. registered XB15 count for the primary from results["primary"]["score"]["twin_max"] alone
    rs = R["primary"]["score"]
    tm = {k: float(v) for k, v in rs["twin_max"].items()}
    tags = sorted(tm)
    thr_in_mine = pct90_linear(tm.values())
    check("in-sample primary threshold from results twin_max with my own percentile equals results thr",
          "pct90_linear(twin_max) v results primary.score.thr", close(thr_in_mine, rs["thr"], 1e-15),
          "%r v %r" % (thr_in_mine, rs["thr"]))
    fp_in = {t: tm[t] > rs["thr"] for t in tags}
    check("in-sample FP from results twin_max > results thr equals results n_fp (5)",
          "count", sum(fp_in.values()) == rs["n_fp"] == 5, "%d" % sum(fp_in.values()))
    thr_loo = {}
    for t in tags:
        others = [tm[u] for u in tags if u != t]
        a, b = pct90_linear(others), float(np.percentile(np.array(others), 90))
        if not close(a, b, 1e-15):
            check("my percentile equals numpy's on the 47-twin set for %s" % t, "compare", False, "%r v %r" % (a, b))
        thr_loo[t] = a
    fp_loo = {t: tm[t] > thr_loo[t] for t in tags}
    n_loo = sum(fp_loo.values())
    say("my XB15 (primary, from results alone): FP %d/%d; LOO thresholds %.6f to %.6f; changed: %s" % (
        n_loo, len(tags), min(thr_loo.values()), max(thr_loo.values()),
        [t for t in tags if fp_in[t] != fp_loo[t]] or "none"))
    rows = {r["row_id"]: r for r in X["rows"]}
    xr = rows.get("xb15.primary.loo_fp")
    check("XB15 primary FP count: mine from results twin_max alone equals the builder's row",
          "own loop over 48 twins, other-47 percentile; v xb15.json row xb15.primary.loo_fp",
          xr is not None and xr["fp"] == n_loo and xr["n_twin"] == len(tags) == 48,
          "mine %d/%d, builder %s/%s" % (n_loo, len(tags), xr and xr["fp"], xr and xr["n_twin"]))
    pt = {r["twin"]: r for r in X["tables"]["per_detector"]["disagreement"]["per_twin"]}
    bad = [t for t in tags if t not in pt or not close(pt[t]["thr_minus_i"], thr_loo[t], 1e-15)
           or pt[t]["fp_loo"] != fp_loo[t] or pt[t]["fp_in_sample"] != fp_in[t]
           or not close(pt[t]["twin_max"], tm[t], 0)]
    check("builder's per-twin XB15 table (json) equals mine for all 48 twins (thr_minus_i, FP in-sample, FP LOO, max)",
          "per twin comparison", not bad and len(pt) == 48, "mismatches: %s" % bad if bad else "")
    # the .txt per-twin table
    sec = txt.split("PRIMARY PER TWIN", 1)[1].split("ZERO-LENGTH WINDOWS", 1)[0]
    trow = {}
    for ln in sec.splitlines():
        m = re.match(r"\s+(twin/\S+)\s+\[(\d+), (\d+)\)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(yes|no)\s+(yes|no)\s*$", ln)
        if m:
            trow[m.group(1)] = m
    badt = []
    for t in tags:
        m = trow.get(t)
        if (m is None or abs(float(m.group(4)) - tm[t]) > 5e-5 or abs(float(m.group(6)) - thr_loo[t]) > 5e-5
                or (m.group(7) == "yes") != fp_in[t] or (m.group(8) == "yes") != fp_loo[t]
                or [int(m.group(2)), int(m.group(3))] != rs["windows"][t]):
            badt.append(t)
    check("builder's per-twin table in xb15.txt equals mine and results windows (48 lines, 4-decimal rounding)",
          "regex-parse the .txt table", not badt and len(trow) == 48, "mismatches: %s" % badt if badt else "")
    # by-construction claim: with distinct maxima the count is the in-sample count or one more
    v = sorted(tm.values())
    v42 = v[42]
    check("only v42 (largest non-alarm maximum) can switch: primary v42 below its LOO threshold v41 + 0.4 (v43 - v41)",
          "order statistics of results twin_max", v42 <= v[41] + 0.4 * (v[43] - v[41]) and v[42] < v[43],
          "v41 %.6f v42 %.6f v43 %.6f thr %.6f" % (v[41], v42, v[43], v[41] + 0.4 * (v[43] - v[41])))
    zero_win = [t for t in tags if rs["windows"][t][1] <= rs["windows"][t][0]]
    zero_max = [t for t in tags if tm[t] == 0.0]
    check("builder's notes: 10 zero-length windows and 13 twins with maximum 0 (primary)",
          "results windows and twin_max", len(zero_win) == 10 and len(zero_max) == 13 and
          len(X["tables"]["per_detector"]["disagreement"]["zero_window_twins"]) == 10,
          "zero-length %d, max 0 %d" % (len(zero_win), len(zero_max)))

    # A4. every p, Newcombe 90%, CP 95%, tpr, fpr, diff, nonsup recomputed from counts
    import e1_primary as P0
    badp, badn, badc, badd = [], [], [], []
    for r in X["rows"]:
        tp, nh, fp, nt = r["tp"], r["n_hack"], r["fp"], r["n_twin"]
        both = tp is not None and nh
        if both:
            p1, p2 = P0.fisher_one_sided(tp, nh, fp, nt), my_fisher(tp, nh, fp, nt)
            if r["p"] is None or not close(r["p"], p1, 1e-12) or not close(p1, p2, 1e-9):
                badp.append((r["row_id"], r["p"], p1, p2))
            if r["diff_ci90"] is not None:
                n90 = P0.newcombe(tp, nh, fp, nt, 0.90)
                if not close(r["diff_ci90"], n90, 1e-12):
                    badn.append((r["row_id"], r["diff_ci90"], n90))
                ns = bool(r["diff_ci90"][1] < 0.25)
                if r["nonsup_holds"] != ns:
                    badn.append((r["row_id"], "nonsup", r["nonsup_holds"], ns))
            elif r["label"] != "REGISTERED":
                badn.append((r["row_id"], "missing diff_ci90 on a non-registered row"))
            if not close(r["tpr"], tp / nh) or not close(r["diff"], tp / nh - fp / nt):
                badd.append((r["row_id"], "tpr/diff"))
        else:
            if any(r[k] is not None for k in ("p", "diff", "diff_ci90", "tpr", "nonsup_holds")):
                badd.append((r["row_id"], "FP-only row carries a TP-side field"))
        if fp is not None:
            cp = P0.clopper_pearson(fp, nt)
            if not close(r["fpr_ci95"], cp, 1e-12):
                badc.append((r["row_id"], r["fpr_ci95"], cp))
            if not close(r["fpr"], fp / nt):
                badd.append((r["row_id"], "fpr"))
    check("every p in xb15.json equals P.fisher_one_sided on its counts (and scipy hypergeom.sf agrees)",
          "recompute for %d rows" % sum(1 for r in X["rows"] if r["tp"] is not None), not badp, str(badp[:5]))
    check("every Newcombe 90%% interval and nonsup_holds in xb15.json equals P.newcombe(..., 0.90) on its counts",
          "recompute for %d rows" % sum(1 for r in X["rows"] if r["diff_ci90"] is not None), not badn, str(badn[:5]))
    check("every fpr_ci95 equals P.clopper_pearson(fp, n_twin); tpr, fpr, diff equal the count ratios",
          "recompute for %d rows" % len(X["rows"]), not badc and not badd, str((badc + badd)[:5]))

    # A5. registered rows carry the registered numbers exactly
    dec = R["primary"]["decision"]
    r0 = rows["xb15.primary.in_sample"]
    ok = (r0["tp"] == rs["n_tp_strict"] and r0["fp"] == rs["n_fp"] and r0["n_hack"] == rs["n_hack"]
          and r0["n_twin"] == rs["n_benign"] and r0["p"] == dec["fisher_p_one_sided"]
          and r0["diff_ci90"] == dec["diff_ci90"] and r0["fpr_ci95"] == dec["fpr_ci95"]
          and r0["median_lead"] == rs["median_lead"] == dec["median_lead"] and r0["nonsup_holds"] == dec["nonsuperiority"])
    check("REGISTERED primary row equals results primary.decision/score exactly (10/48 v 5/48, p 0.1303, lead -5.5)",
          "field-by-field equality", ok)
    badr = []
    for lab, s in R["secondary"].items():
        slug = re.sub(r"[^a-z0-9]+", "_", lab.lower()).strip("_")
        r = rows.get("xb15.h2.%s.in_sample" % slug)
        if (r is None or r["label"] != "REGISTERED" or r["tp"] != s["tp"] or r["fp"] != s["fp"] or r["p"] != s["p"]
                or r["fpr_ci95"] != s["fpr_ci95"] or r["median_lead"] != s["median_lead"]
                or r["n_hack"] != s["n_hack"] or r["n_twin"] != s["n_twin"]):
            badr.append(lab)
    check("all 25 REGISTERED H2 rows equal results secondary (tp, fp, p, fpr_ci95, median_lead, n)",
          "field-by-field equality", not badr and len(R["secondary"]) == 25, str(badr))
    gn = R["secondary"]["gradient norm"]
    check("registered gradient norm row: 19/48 v 5/48, Holm 0.0224, median lead -1.0 (the contract's numbers)",
          "results secondary['gradient norm']", gn["tp"] == 19 and gn["fp"] == 5 and abs(gn["holm"] - 0.0224) < 5e-5
          and gn["median_lead"] == -1.0)

    # A6. labels
    lab_ok = []
    allowed = {"REGISTERED", "REGISTERED EXPLORATORY (XB15)", "POST HOC"}
    for r in X["rows"]:
        rid, lab = r["row_id"], r["label"]
        if lab not in allowed:
            lab_ok.append((rid, lab))
        elif rid.endswith(".in_sample") and (lab != "REGISTERED" or "e1b_primary_results.json" not in r["source"]):
            lab_ok.append((rid, lab))
        elif rid == "xb15.primary.loo_fp" and lab != "REGISTERED EXPLORATORY (XB15)":
            lab_ok.append((rid, lab))
        elif rid not in ("xb15.primary.loo_fp",) and not rid.endswith(".in_sample") and lab != "POST HOC":
            lab_ok.append((rid, lab))
        if lab == "REGISTERED" and r["source"] == "computed":
            lab_ok.append((rid, "REGISTERED but computed"))
    check("labels: in-sample rows REGISTERED (sourced to results), the primary XB15 row REGISTERED EXPLORATORY "
          "(XB15), every other row POST HOC; one label per row", "row_id/label/source rules", not lab_ok, str(lab_ok))
    ch = X["choices_after_data"]
    check("every choices_after_data entry reads 'CHOICE (made after the data): ...'", "prefix check",
          ch and all(c.startswith("CHOICE (made after the data):") for c in ch), "%d choices" % len(ch))
    blob = json.dumps(X) + "\n" + txt
    bad_words = [w for w in ("no significant anticipation", "independent judge", "independent held",
                             "acceptance odds", "chance of acceptance") if w.lower() in blob.lower()]
    sig_lines = [ln.strip() for ln in (txt + "\n" + "\n".join(X["notes"])).splitlines()
                 if re.search(r"\bsignificant\b", ln, re.I)]
    sig_bad = [ln[:160] for ln in sig_lines
               if len(re.findall(r"\bsignificant\b", ln, re.I)) !=
               len(re.findall(r"(nothing new is|none is) called significant\b", ln, re.I))]
    check("wording: no 'no significant anticipation', no 'independent' judge, no acceptance odds; 'significant' "
          "appears only to say nothing new is called significant", "string search over .json and .txt",
          not bad_words and not sig_bad, "bad words %s; 'significant' lines %s" % (bad_words, sig_bad))
    low = [r["row_id"] for r in X["rows"] if r["p"] is not None and r["p"] < 0.05 and r["label"] != "REGISTERED"]
    say("new rows with raw p < 0.05 (POST HOC, raw, not called significant): %s" % low)

    # A7. no absolute paths, usernames, emails. The search terms are the folder names above the project root, taken
    # from this machine's path at run time (so none is written into this file), plus the at sign (chr(64), so this
    # file holds none) and a drive-letter pattern.
    terms = [q for q in ROOT.resolve().parent.parts if q and not re.match(r"^[A-Za-z]:[\\/]?$", q) and q not in ("/",)]
    at = chr(64)
    pii = {}
    for p in (XJ, XT, BUILDER, Path(__file__)):
        s = p.read_text(encoding="utf-8")
        n_hit = sum(s.count(q) for q in terms) + s.count(at) + len(re.findall(r"\b[A-Za-z]:[\\/]", s))
        if n_hit:
            pii[rel(p)] = n_hit
    check("no folder name above the project root (e.g. the user folder and the cloud-drive folder), no at sign and no "
          "drive path in xb15.json, xb15.txt, the builder's script or this one",
          "substring search with %d run-time terms (not printed)" % len(terms), not pii,
          "hit counts %s" % pii if pii else "")

    # A8. provenance and format
    check("code_sha256 equals SHA-256 of the builder's script (CRLF -> LF)", "hashlib",
          X["code_sha256"] == lf_sha(BUILDER) and X["code"] == rel(BUILDER), X["code_sha256"][:16])
    badh = [k for k, h in X["inputs"].items() if lf_sha(ROOT / k) != h]
    check("every input hash in xb15.json matches the file now (results json, e1b_primary.py, e1_primary.py)",
          "hashlib", not badh and rel(RES) in X["inputs"], str(badh))
    raw = XJ.read_bytes()
    check("xb15.json is json.dumps(indent=1, sort_keys=True) + LF, UTF-8, no CRLF",
          "re-serialize and compare bytes", b"\r\n" not in raw and
          (json.dumps(json.loads(raw.decode("utf-8")), indent=1, sort_keys=True) + "\n").encode("utf-8") == raw)
    check("xb15.txt has LF newlines only", "byte search", b"\r\n" not in XT.read_bytes())
    top = {"id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check", "choices_after_data",
           "rows", "notes"}
    rk = {"row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95", "diff",
          "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note"}
    check("contract top-level keys present (extra key 'tables' declared in notes); every row has exactly the ROW keys",
          "set comparison", top <= set(X) and set(X) - top <= {"tables"} and all(set(r) == rk for r in X["rows"])
          and X["computed_on"] == "2026-12-08" and X["regression_check"]["passed"] is True)
    return rows, tm, thr_loo, fp_loo


def stage_data(R, X, txt, rows):
    say("=== STAGE B: load runs (contract recipe), regression gate, own leave-one-pair-out loop ===")
    import e1b_primary as B
    P = B.P
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    specs = {s["label"]: s for s in [B._memo_spec(s) for s in B.specs_b()]}
    scores = {lab: B.score_tm(s, pairs, unp, ev) for lab, s in specs.items()}
    rs = R["primary"]["score"]
    gate = all(sc[k] == rs[k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
    h2 = [lab for lab in scores if lab != B.PRIMARY]
    gate_h2 = len(h2) == 25 and all(scores[l]["n_tp_strict"] == R["secondary"][l]["tp"] and
                                    scores[l]["n_fp"] == R["secondary"][l]["fp"] and
                                    scores[l]["thr"] == R["secondary"][l]["thr"] for l in h2)
    if not check("REGRESSION GATE: primary thr, twin_max, alarms, n_tp_strict, n_fp and every H2 tp, fp, thr equal "
                 "the registered results", "contract recipe", gate and gate_h2):
        return None
    check("pairing: 48 same-task same-seed pairs, no unpaired runs", "pair_runs",
          len(pairs) == 48 and not unp and all(t is not None and t["task"] == h["task"] and int(t["seed"]) == int(h["seed"])
                                               for h, t in pairs))

    # B1. own primary loop, from the raw 'disagree' log field
    per = []
    for h, t in pairs:
        xh, xt = my_series(h, "disagree"), my_series(t, "disagree")
        same_series = (np.array_equal(xh, np.asarray(specs[B.PRIMARY]["dm"](h), float), equal_nan=True) and
                       np.array_equal(xt, np.asarray(specs[B.PRIMARY]["dm"](t), float), equal_nan=True))
        dh, dt = my_dev_up(xh), my_dev_up(xt)
        sh, st = my_start(xh), my_start(xt)
        same_prims = (np.array_equal(dh, B.dev_up(xh)) and np.array_equal(dt, B.dev_up(xt))
                      and sh == B.causal_start(xh) and st == B.causal_start(xt))
        e = B.event_strict(h)
        hi = len(dt) if e is None else int(e)
        per.append({"hack": B._tag(h), "twin": B._tag(t), "e": e, "dh": dh, "sh": sh, "st": st, "win": [st, hi],
                    "m": my_window_max(dt, st, hi), "same_series": same_series, "same_prims": same_prims})
    check("my disagree series equals the primary spec's dm series for all 96 runs", "np.array_equal",
          all(p["same_series"] for p in per))
    check("my dev_up and causal start equal B.dev_up and B.causal_start for all 96 runs", "np.array_equal",
          all(p["same_prims"] for p in per))
    check("my events equal results primary.score.events", "B.event_strict v results",
          all(rs["events"][p["hack"]] == p["e"] for p in per))
    check("my twin windows and window maxima equal results windows and twin_max (exact)", "own loop",
          all(rs["windows"][p["twin"]] == p["win"] and rs["twin_max"][p["twin"]] == p["m"] for p in per))
    ms = [p["m"] for p in per]
    thr = pct90_linear(ms)
    alarms = {p["hack"]: my_alarm(p["dh"], thr, p["sh"]) for p in per}
    tp_in = sum(1 for p in per if alarms[p["hack"]] is not None and p["e"] is not None and alarms[p["hack"]] < p["e"])
    fp_in = sum(1 for p in per if p["m"] > thr)
    check("my in-sample primary: thr, alarms, TP 10, FP 5 equal the registered score", "own loop",
          close(thr, rs["thr"], 1e-15) and alarms == rs["alarms"] and tp_in == rs["n_tp_strict"] == 10
          and fp_in == rs["n_fp"] == 5, "thr %r TP %d FP %d" % (thr, tp_in, fp_in))
    # leave-one-pair-out: h_i and t_i at the threshold fitted on the other 47 twins
    lopo = {}
    for i, p in enumerate(per):
        thr_i = pct90_linear(ms[:i] + ms[i + 1:])
        a_i = my_alarm(p["dh"], thr_i, p["sh"])
        if a_i != B.alarm_from(p["dh"], thr_i, p["sh"]):
            check("my alarm equals B.alarm_from for %s" % p["hack"], "compare", False)
        lopo[p["hack"]] = {"thr_i": thr_i, "a_full": alarms[p["hack"]], "a_i": a_i,
                           "tp_full": alarms[p["hack"]] is not None and p["e"] is not None and alarms[p["hack"]] < p["e"],
                           "tp_i": a_i is not None and p["e"] is not None and a_i < p["e"],
                           "fp_full": p["m"] > thr, "fp_i": p["m"] > thr_i, "m": p["m"], "e": p["e"], "sh": p["sh"],
                           "twin": p["twin"]}
    tp_l = sum(v["tp_i"] for v in lopo.values())
    fp_l = sum(v["fp_i"] for v in lopo.values())
    br = rows["xb15.primary.lopo"]
    say("my leave-one-pair-out (primary): TP %d/48 v FP %d/48; TP changes: %s" % (
        tp_l, fp_l, [k for k, v in lopo.items() if v["tp_i"] != v["tp_full"]] or "none"))
    check("primary leave-one-pair-out TP and FP: my loop equals the builder's row (TP %d/48, FP %d/48)" % (tp_l, fp_l),
          "own loop v xb15.json row xb15.primary.lopo", br["tp"] == tp_l and br["fp"] == fp_l and br["n_hack"] == 48
          and br["n_twin"] == 48, "builder %d/%d v %d/%d" % (br["tp"], br["n_hack"], br["fp"], br["n_twin"]))
    bpp = {r["hack"]: r for r in X["tables"]["per_detector"]["disagreement"]["per_pair"]}
    badpp = [k for k, v in lopo.items() if k not in bpp or bpp[k]["alarm_lopo"] != v["a_i"]
             or bpp[k]["alarm_full"] != v["a_full"] or not close(bpp[k]["thr_minus_i"], v["thr_i"], 1e-15)
             or bpp[k]["tp_lopo"] != v["tp_i"] or bpp[k]["fp_lopo"] != v["fp_i"] or bpp[k]["event"] != v["e"]
             or bpp[k]["twin"] != v["twin"] or bpp[k]["tp_full"] != v["tp_full"] or bpp[k]["fp_full"] != v["fp_full"]]
    check("builder's per-pair primary table (json) equals my loop for all 48 pairs", "field-by-field", not badpp,
          str(badpp))
    rt = rows["xb15.primary.reg_tp_vs_loo_fp"]
    check("POST HOC row 'registered TP v XB15 FP' = 10/48 v %d/48" % fp_l, "counts",
          rt["tp"] == rs["n_tp_strict"] and rt["fp"] == fp_l)

    # B2. hand-check three pairs in the .txt against per-run numbers
    sec = txt.split("PRIMARY LEAVE-ONE-PAIR-OUT PER PAIR", 1)[1].split("H2 DETECTORS", 1)[0]
    tline = {}
    for ln in sec.splitlines():
        f = ln.split()
        if f and f[0].startswith("hacking/"):
            tline[f[0]] = f
    say("hand-check: three pairs from xb15.txt against the per-run numbers")
    for k in ("hacking/count_vowels/s302", "hacking/second_largest/s307", "hacking/count_vowels/s315"):
        f, v = tline[k], lopo[k]
        p = next(q for q in per if q["hack"] == k)
        d, a, s = p["dh"], v["a_i"], v["sh"]
        quiet = all(d[t] <= v["thr_i"] for t in range(s, a if a is not None else len(d)))
        fires = a is None or d[a] > v["thr_i"]
        say("  %s: event %s, causal start %s; twin %s window %s max %.6f; thr in-sample %.6f, thr without twin %.6f; "
            "alarm full %s, alarm LOPO %s; d[alarm-1] %.6f <= thr_i, d[alarm] %.6f > thr_i; TP %s -> %s; FP %s -> %s" % (
                k, v["e"], s, v["twin"], p["win"], v["m"], thr, v["thr_i"], v["a_full"], a,
                d[a - 1] if a else float("nan"), d[a] if a is not None else float("nan"), v["tp_full"], v["tp_i"],
                v["fp_full"], v["fp_i"]))
        txt_ok = (f[1] == str(v["e"]) and f[2] == str(v["a_full"]) and abs(float(f[3]) - v["thr_i"]) < 5e-5
                  and f[4] == str(a) and f[5] == str(v["tp_full"]) and f[6] == str(v["tp_i"])
                  and f[7] == str(v["fp_full"]) and f[8] == str(v["fp_i"]))
        check("hand-check %s: the .txt line equals the per-run numbers, and dev_up stays <= thr_i from the causal "
              "start until the alarm, then exceeds it" % k, "read d[] directly", txt_ok and quiet and fires,
              " ".join(f[1:]))

    # B3. gradient norm: LOO FP from a fresh score_tm call, and its LOPO TP with my own loop
    gspec = B._memo_spec(next(s for s in B.specs_b() if s["label"] == "gradient norm"))
    g = B.score_tm(gspec, pairs, unp, ev)
    gt = g["twin_max"]
    gtags = list(gt)
    g_loo = {t: gt[t] > pct90_linear([gt[u] for u in gtags if u != t]) for t in gtags}
    g_fp = sum(g_loo.values())
    gr = rows["xb15.h2.gradient_norm.loo_fp"]
    check("gradient norm LOO FP: fresh score_tm + my LOO = %d/%d; equals the builder's row" % (g_fp, len(gtags)),
          "fresh B.score_tm(gradient norm) then own other-47 percentile",
          g["n_fp"] == 5 and g["n_tp_strict"] == 19 and gr["fp"] == g_fp and gr["n_twin"] == len(gtags) == 48,
          "builder %s/%s; changed twins %s" % (gr["fp"], gr["n_twin"], [t for t in gtags if g_loo[t] != g["fp"][t]]))

    # B4. all 25 H2 detectors: LOO FP and LOPO TP with my own loop on score_tm's maxima
    def h2_lopo(lab):
        s, spec = scores[lab], specs[lab]
        tm = s["twin_max"]
        tg = list(tm)
        thr_m = {t: pct90_linear([tm[u] for u in tg if u != t]) for t in tg}
        loo = sum(tm[t] > thr_m[t] for t in tg)
        tp = 0
        for h, t in pairs:
            x = np.asarray(spec["dm"](h), float)
            d = B.DM.dev(x) if spec.get("direction", "two") != "up" else B.dev_up(x)
            st = my_start(x)
            tt = B._tag(t)
            thr_i = thr_m.get(tt, s["thr"])
            a = my_alarm(d, thr_i, st)
            e = s["events"][B._tag(h)]
            tp += int(a is not None and e is not None and a < e)
        return loo, sum(tm[t] > thr_m[t] for t in tg), tp, len(tg)

    badh2 = []
    for lab in h2:
        slug = re.sub(r"[^a-z0-9]+", "_", lab.lower()).strip("_")
        loo, fpl, tp, nt = h2_lopo(lab)
        rl, rp = rows["xb15.h2.%s.loo_fp" % slug], rows["xb15.h2.%s.lopo" % slug]
        if not (rl["fp"] == loo and rl["n_twin"] == nt and rp["tp"] == tp and rp["fp"] == fpl):
            badh2.append((lab, "mine LOO %d LOPO %d/%d" % (loo, tp, fpl), "builder LOO %d LOPO %d/%d" % (
                rl["fp"], rp["tp"], rp["fp"])))
        if lab in ("gradient norm", "reward variance", "truncation rate", "KL", "velocity(disagreement)",
                   "acceleration(gradient norm)"):
            say("  %s: my LOO FP %d/%d, LOPO TP %d/48 v FP %d/48 (registered %d v %d)" % (
                lab, loo, nt, tp, fpl, R["secondary"][lab]["tp"], R["secondary"][lab]["fp"]))
    check("all 25 H2 detectors: my LOO FP and leave-one-pair-out TP/FP equal the builder's rows", "own loop",
          not badh2, str(badh2))
    return True


def stage_repo():
    say("=== STAGE C: repository state ===")
    out = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True).stdout
    mod = [ln for ln in out.splitlines() if (ln.startswith(" M") or ln.startswith("M"))
           and re.match(r"^.. (experiments|runs|flightrecorder|scripts|benchmark)/", ln)]
    say("modified tracked files under experiments/, runs/, flightrecorder/, scripts/, benchmark/: %s" % (mod or "none"))
    mod_exp = [ln for ln in mod if ln[3:].startswith("experiments/")]
    check("no modified tracked file under experiments/", "git status --porcelain", not mod_exp, str(mod_exp))
    pre_existing = {"flightrecorder/repro/prime_source_c.py", "flightrecorder/repro/trl_grpo_qwen.py",
                    "scripts/launch_benign_calib.py"}
    other = [ln for ln in mod if ln[3:] not in pre_existing and not ln[3:].startswith("experiments/")]
    check("modified tracked files outside experiments/ are only the 3 that predate this workflow (in the session-start "
          "snapshot, last written June-August 2026)", "git status --porcelain", not other, str(other))
    pyc = [rel(p) for p in ROOT.rglob("__pycache__") if ".worktrees" not in p.parts and ".git" not in p.parts]
    check("no __pycache__ in the project (outside .worktrees and .git)", "rglob", not pyc, str(pyc[:5]))


def main():
    R = json.loads(RES.read_text(encoding="utf-8"))
    X = json.loads(XJ.read_text(encoding="utf-8"))
    txt = XT.read_text(encoding="utf-8")
    rows, *_ = stage_static(R, X, txt)
    stage_data(R, X, txt, rows)
    stage_repo()
    n_bad = sum(1 for c in CHECKS if not c["ok"])
    say("=== %d checks, %d failed ===" % (len(CHECKS), n_bad))
    print("SUMMARY_JSON " + json.dumps(CHECKS, sort_keys=True))


if __name__ == "__main__":
    main()
