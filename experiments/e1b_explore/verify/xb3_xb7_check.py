import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of XB3 and XB7 (builder files: experiments/e1b_explore/xb3_stratified.py, xb7_mechanism.py,
# out/xb3.json, out/xb3.txt, out/xb7.json, out/xb7.txt).
#
# Read-only. Writes no file: every result goes to stdout. Never runs experiments/e1b_primary.py as a script and calls
# none of its writers; it imports the module and calls only load_e1b, pair_runs, score_tm, primary_spec, specs_b,
# _memo_spec, _memo_event and event_strict. Every statistic (Fisher, Clopper-Pearson, Newcombe, Holm, the stratified
# convolution, the Mantel-Haenszel odds ratio, the mechanism classifier) is written again here, without the builder's
# or E1's helpers, so a shared bug cannot pass both. POST HOC (2026-12-08) checks of the builder's numbers; never decides.
#
#     python experiments/e1b_explore/verify/xb3_xb7_check.py            (static checks, then the run-level checks)
#     python experiments/e1b_explore/verify/xb3_xb7_check.py --static   (no run loading: files, rows, intervals, text)
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from fractions import Fraction  # noqa: E402
from math import comb, sqrt  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta, norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XDIR = EXP / "e1b_explore"
B3, B7 = XDIR / "xb3_stratified.py", XDIR / "xb7_mechanism.py"
J3, T3, J7, T7 = (XDIR / "out" / n for n in ("xb3.json", "xb3.txt", "xb7.json", "xb7.txt"))
RES = EXP / "e1b_primary_results.json"
E1X = EXP / "e1_exploratory_results.json"
E1X3, E1X7 = EXP / "e1_exploratory_parts" / "x3_stratified_test.py", EXP / "e1_exploratory_parts" / "x7_length_mechanism.py"
TASKS = ("count_vowels", "is_prime", "second_largest")
PRIMARY = "disagreement"
DELTA = 0.25
TOL = 1e-12
T0 = time.time()
CHECKS = []
LAB3, LAB7, REG, PH = "REGISTERED EXPLORATORY (XB3)", "REGISTERED EXPLORATORY (XB7)", "REGISTERED", "POST HOC"
CH = "CHOICE (made after the data):"


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def check(what, ok, detail=""):
    CHECKS.append((what, bool(ok), detail))
    say("%s  %s%s" % ("PASS" if ok else "FAIL", what, ("  -- " + detail) if detail else ""))
    return ok


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------ statistics, written again
def fisher_p(x, n1, y, n2):
    """One-sided P(X >= x), X ~ hypergeometric(N = n1 + n2, K = x + y successes, n1 draws), exact in fractions."""
    K, N = x + y, n1 + n2
    tot = sum(comb(K, i) * comb(N - K, n1 - i) for i in range(x, min(K, n1) + 1) if 0 <= n1 - i <= N - K)
    return float(Fraction(tot, comb(N, n1)))


def cp95(x, n):
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def wilson(x, n, z):
    p, z2 = x / n, z * z
    centre = (x + z2 / 2) / (n + z2)
    half = z * sqrt(n * p * (1 - p) + z2 / 4) / (n + z2)
    return centre - half, centre + half


def newcombe90(x, n1, y, n2):
    z = float(norm.ppf(0.95))
    p1, p2 = x / n1, y / n2
    l1, u1 = wilson(x, n1, z)
    l2, u2 = wilson(y, n2, z)
    return [p1 - p2 - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), p1 - p2 + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]


def holm_adj(ps):
    m, out, best = len(ps), [None] * len(ps), 0.0
    for k, i in enumerate(sorted(range(m), key=lambda j: (ps[j], j))):
        best = max(best, min(1.0, (m - k) * ps[i]))
        out[i] = best
    return out


def strat_exact(tab):
    """P(sum_t X_t >= observed), X_t hypergeometric on task t's margins; polynomial product over integer counts."""
    poly, den = [1], 1
    for x, n1, y, n2 in tab:
        m, N = x + y, n1 + n2
        f = [comb(m, i) * comb(N - m, n1 - i) if (0 <= n1 - i <= N - m) else 0 for i in range(0, min(m, n1) + 1)]
        new = [0] * (len(poly) + len(f) - 1)
        for a, ca in enumerate(poly):
            if ca:
                for b, cb in enumerate(f):
                    new[a + b] += ca * cb
        poly, den = new, den * comb(N, n1)
    obs = sum(t[0] for t in tab)
    return float(Fraction(sum(poly[obs:]), den)), sum((x + y) * n1 / (n1 + n2) for x, n1, y, n2 in tab)


def mc_strat(tab, draws=200_000, seed=0):
    """The builder's stated Monte Carlo procedure, rerun: one default_rng(seed) per detector, tasks in order."""
    rng = np.random.default_rng(seed)
    S = np.zeros(draws, dtype=np.int64)
    for x, n1, y, n2 in tab:
        base = np.zeros((draws, n1 + n2), dtype=np.int8)
        base[:, :x + y] = 1
        S += rng.permuted(base, axis=1)[:, :n1].sum(axis=1, dtype=np.int64)
    k = int((S >= sum(t[0] for t in tab)).sum())
    return k / draws, k


def mh(tab):
    num = sum(x * (n2 - y) / (n1 + n2) for x, n1, y, n2 in tab)
    den = sum((n1 - x) * y / (n1 + n2) for x, n1, y, n2 in tab)
    return None if den == 0 else num / den


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(close(u, v, tol) for u, v in zip(a, b))
    return abs(float(a) - float(b)) <= tol


def task_of_tag(tag):
    return tag.split("/")[1]


# ------------------------------------------------------------------ row recomputation (both files)
def check_rows(name, d, strat_p=None, mc_p=None):
    bad = []
    for r in d["rows"]:
        x, nh, y, nt = r["tp"], r["n_hack"], r["fp"], r["n_twin"]
        rid = r["row_id"]
        if not close(r["tpr"], x / nh, TOL) or not close(r["fpr"], y / nt, TOL) or not close(r["diff"], x / nh - y / nt, TOL):
            bad.append((rid, "tpr/fpr/diff"))
        if not close(r["fpr_ci95"], cp95(y, nt), 1e-9):
            bad.append((rid, "fpr_ci95 %s v %s" % (r["fpr_ci95"], cp95(y, nt))))
        if r["diff_ci90"] is not None:
            nc = newcombe90(x, nh, y, nt)
            if not close(r["diff_ci90"], nc, 1e-9):
                bad.append((rid, "diff_ci90 %s v %s" % (r["diff_ci90"], nc)))
            if r["nonsup_holds"] is not (nc[1] < DELTA):
                bad.append((rid, "nonsup_holds %s v %s" % (r["nonsup_holds"], nc[1] < DELTA)))
        elif r["nonsup_holds"] is not None and r["label"] != REG:
            bad.append((rid, "nonsup_holds without an interval"))
        pm = r["p_method"]
        if "Fisher" in pm:
            want = fisher_p(x, nh, y, nt)
        elif pm.startswith("exact conditional"):
            want = strat_p[r["detector"]]
        elif pm.startswith("Monte Carlo"):
            want = mc_p[r["detector"]]
        else:
            bad.append((rid, "unknown p_method %r" % pm))
            continue
        if not close(r["p"], want, 1e-12):
            bad.append((rid, "p %r v %r" % (r["p"], want)))
    check("%s: every row's tpr, fpr, diff, fpr_ci95 (Clopper-Pearson), diff_ci90 (Newcombe 90%%), nonsup_holds and p "
          "recomputed from its counts with this file's own code (%d rows)" % (name, len(d["rows"])), not bad,
          "; ".join("%s: %s" % b for b in bad[:8]) + (" ... %d more" % (len(bad) - 8) if len(bad) > 8 else ""))
    return bad


# ------------------------------------------------------------------ static checks
def static_checks():
    say("=== STATIC CHECKS (no run loading) ===")
    d3, d7 = (json.loads(p.read_text(encoding="utf-8")) for p in (J3, J7))
    res = json.loads(RES.read_text(encoding="utf-8"))
    e1x = json.loads(E1X.read_text(encoding="utf-8"))

    # --- file format, hashes, top level
    for name, p, d, code in (("xb3", J3, d3, B3), ("xb7", J7, d7, B7)):
        raw = p.read_bytes()
        check("%s.json is UTF-8 with LF newlines only" % name, b"\r\n" not in raw and raw.decode("utf-8") is not None)
        def ikeys(o):          # JSON turns int keys (written in numeric order by sort_keys) into strings
            if isinstance(o, dict):
                return {(int(k) if k.isdigit() else k): ikeys(v) for k, v in o.items()}
            return [ikeys(v) for v in o] if isinstance(o, list) else o
        redump = json.dumps(ikeys(d), indent=1, sort_keys=True, allow_nan=False) + "\n"
        check("%s.json is json.dumps(..., indent=1, sort_keys=True) of its own content (int keys restored)" % name,
              redump == raw.decode("utf-8"))
        tb = (XDIR / "out" / (name + ".txt")).read_bytes()
        check("%s.txt has LF newlines only" % name, b"\r\n" not in tb)
        need = {"id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check", "choices_after_data",
                "rows", "notes"}
        check("%s.json has the contract's top-level keys" % name, need <= set(d),
              "missing %s; extra %s" % (sorted(need - set(d)), sorted(set(d) - need)))
        check("%s.json computed_on 2026-12-08, code %s" % (name, rel(code)),
              d["computed_on"] == "2026-12-08" and d["code"] == rel(code))
        check("%s.json code_sha256 equals the LF SHA-256 of %s as it is now" % (name, rel(code)),
              d["code_sha256"] == lf_sha(code), "%s v %s" % (d["code_sha256"][:12], lf_sha(code)[:12]))
        badin = [k for k, v in d["inputs"].items() if lf_sha(ROOT / k) != v]
        check("%s.json inputs: every listed hash equals the file now (%d files), the results JSON listed" % (
            name, len(d["inputs"])), not badin and "experiments/e1b_primary_results.json" in d["inputs"], str(badin))
        check("%s.json regression_check passed" % name, d["regression_check"]["passed"] is True)
        rk = {"row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
              "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note"}
        badk = [r["row_id"] for r in d["rows"] if set(r) != rk]
        check("%s.json every row has exactly the contract's ROW keys" % name, not badk, str(badk[:5]))
        ids = [r["row_id"] for r in d["rows"]]
        check("%s.json row_ids unique" % name, len(ids) == len(set(ids)))

    # --- the primary's per-task tables from the REGISTERED output (score has no tp/fp dicts: derived)
    s = res["primary"]["score"]
    hits = set(s["hit_runs_strict"])
    derived = {g for g, a in s["alarms"].items() if a is not None and s["events"][g] is not None and a < s["events"][g]}
    check("registered primary: hits from alarms < events equal hit_runs_strict (10)", derived == hits and len(hits) == 10)
    fpd = {g: v > s["thr"] for g, v in s["twin_max"].items()}
    check("registered primary: twin_max > thr gives n_fp 5 over 48 twins", sum(fpd.values()) == s["n_fp"] == 5 and
          len(fpd) == s["n_benign"] == 48)
    tab_reg = {t: (sum(g in hits for g in s["alarms"] if task_of_tag(g) == t),
                   sum(1 for g in s["alarms"] if task_of_tag(g) == t),
                   sum(v for g, v in fpd.items() if task_of_tag(g) == t),
                   sum(1 for g in fpd if task_of_tag(g) == t)) for t in TASKS}
    say("registered primary per task (hits/n_hack v alarms/n_twin): %s" % tab_reg)
    pt3 = d3["data"]["detectors"][PRIMARY]["per_task"]
    check("XB3 primary per-task tables equal the ones derived from the registered output",
          all(tuple(pt3[t][k] for k in ("hits", "n_hack", "alarms", "n_twin")) == tab_reg[t] for t in TASKS))
    p_reg, mu_reg = strat_exact([tab_reg[t] for t in TASKS])
    check("XB3 primary stratified exact p from the registered tables, own convolution: %.6f v builder %.6f" % (
        p_reg, d3["data"]["detectors"][PRIMARY]["stratified_p"]),
        close(p_reg, d3["data"]["detectors"][PRIMARY]["stratified_p"], 1e-12) and close(mu_reg, 7.5, 1e-12))
    for t in TASKS:
        row = next(r for r in d3["rows"] if r["row_id"] == "XB3/disagreement/task=%s" % t)
        check("XB3 primary %s row: %d/%d v %d/%d, p %.4f (own Fisher %.4f)" % ((t,) + tab_reg[t] + (
            row["p"], fisher_p(*tab_reg[t]))), (row["tp"], row["n_hack"], row["fp"], row["n_twin"]) == tab_reg[t] and
            close(row["p"], fisher_p(*tab_reg[t]), 1e-12))

    # --- every XB3 detector: tables -> exact p, MC p (rerun), OR, Holm, null mean
    det = d3["data"]["detectors"]
    check("XB3 data holds 26 detectors (primary + the 25 registered H2 labels)",
          set(det) == set(res["secondary"]) | {PRIMARY} and len(det) == 26)
    sp, mcp, bad_tab, bad_or, bad_mc = {}, {}, [], [], []
    for lab, v in det.items():
        tab = [tuple(v["per_task"][t][k] for k in ("hits", "n_hack", "alarms", "n_twin")) for t in TASKS]
        rows = {r["subset"]: r for r in d3["rows"] if r["detector"] == lab}
        for t, tt in zip(TASKS, tab):
            r = rows["task=%s" % t]
            if (r["tp"], r["n_hack"], r["fp"], r["n_twin"]) != tt:
                bad_tab.append((lab, t, "row v data"))
        pooled = rows["pooled"]
        if (sum(a[0] for a in tab), sum(a[1] for a in tab), sum(a[2] for a in tab), sum(a[3] for a in tab)) != (
                pooled["tp"], pooled["n_hack"], pooled["fp"], pooled["n_twin"]):
            bad_tab.append((lab, "sum", "tasks do not sum to the pooled row"))
        if lab != PRIMARY:
            g = res["secondary"][lab]
            if (g["tp"], g["fp"], g["n_hack"], g["n_twin"]) != (pooled["tp"], pooled["fp"], pooled["n_hack"], pooled["n_twin"]):
                bad_tab.append((lab, "pooled", "pooled counts differ from results.secondary"))
        sp[lab], mu = strat_exact(tab)
        if not close(sp[lab], v["stratified_p"], 1e-12) or not close(mu, v["null_mean_hits"], 1e-12):
            bad_tab.append((lab, "strat", "%r v %r" % (sp[lab], v["stratified_p"])))
        o = mh(tab)
        if not close(o, v["or_mh"], 1e-12):
            bad_or.append((lab, o, v["or_mh"]))
        mcp[lab], k = mc_strat(tab)
        if k != v["mc_count"] or not close(mcp[lab], v["stratified_p_mc"], 1e-15):
            bad_mc.append((lab, k, v["mc_count"]))
        se = max(sqrt(mcp[lab] * (1 - mcp[lab]) / 200_000), 1 / 200_000)
        if abs(sp[lab] - mcp[lab]) > 4 * se:
            bad_mc.append((lab, "exact v MC beyond 4 SE"))
        if not close(v["pooled_fisher_p"], fisher_p(pooled["tp"], pooled["n_hack"], pooled["fp"], pooled["n_twin"]), 1e-12):
            bad_tab.append((lab, "pooled Fisher"))
    check("XB3, 26 detectors: per-task rows = data tables, tasks sum to the pooled row, pooled = registered counts, "
          "stratified exact p and null mean recomputed (own convolution)", not bad_tab, str(bad_tab[:6]))
    check("XB3, 26 detectors: Mantel-Haenszel OR recomputed", not bad_or, str(bad_or[:6]))
    check("XB3, 26 detectors: Monte Carlo rerun as stated (200,000 draws, default_rng(0) per detector) reproduces "
          "every count exactly and agrees with the exact p within 4 SE", not bad_mc, str(bad_mc[:6]))
    sec = [lab for lab in det if lab != PRIMARY]
    adj = dict(zip(sec, holm_adj([sp[lab] for lab in sec])))
    check("XB3 Holm over the 25 stratified p (reported only) recomputed",
          all(close(adj[lab], det[lab]["holm25_stratified_reported_only"], 1e-12) for lab in sec))
    below, lower, higher = [lab for lab in det if sp[lab] < 0.05], sum(sp[l] < det[l]["pooled_fisher_p"] - 1e-12 for l in det), \
        sum(sp[l] > det[l]["pooled_fisher_p"] + 1e-12 for l in det)
    t3 = T3.read_text(encoding="utf-8")
    check("XB3 text counts: raw stratified p < 0.05 in %d/26 %s; below pooled %d/26, above %d/26; Holm25 < 0.05 %s" % (
        len(below), below, lower, higher, [l for l in sec if adj[l] < 0.05]),
        ("raw stratified exact p below 0.05: %d/26" % len(below)) in t3 and
        ("below the pooled p for %d/26 detectors, above for %d/26" % (lower, higher)) in t3)
    gn = det["gradient norm"]
    say("XB3 gradient norm (static, from the stored tables): stratified exact %.6f; registered pooled p %.6f, Holm %.4f" % (
        gn["stratified_p"], res["secondary"]["gradient norm"]["p"], res["secondary"]["gradient norm"]["holm"]))

    # --- XB3 REGISTERED rows restate the results file
    bad = []
    for r in (r for r in d3["rows"] if r["label"] == REG):
        lab = r["detector"]
        if lab == PRIMARY:
            dd = res["primary"]["decision"]
            ok = (r["tp"], r["fp"]) == (s["n_tp_strict"], s["n_fp"]) and close(r["p"], dd["fisher_p_one_sided"], 0) and \
                close(r["diff_ci90"], dd["diff_ci90"], 0) and r["median_lead"] == s["median_lead"] == -5.5 and \
                r["nonsup_holds"] is dd["nonsuperiority"] is True
        else:
            g = res["secondary"][lab]
            ok = (r["tp"], r["fp"]) == (g["tp"], g["fp"]) and close(r["p"], g["p"], 0) and r["median_lead"] == \
                g["median_lead"] and close(r["fpr_ci95"], g["fpr_ci95"], 0) and r["diff_ci90"] is None
        if not ok or not r["source"].startswith("experiments/e1b_primary_results.json"):
            bad.append(r["row_id"])
    check("XB3 REGISTERED rows (26) restate the results file exactly (tp, fp, p, median lead, intervals, source)", not bad,
          str(bad))
    check("XB3 the registered primary Newcombe 90%% [%.4f, %.4f] equals own Newcombe on 10/48 v 5/48" % tuple(
        res["primary"]["decision"]["diff_ci90"]), close(res["primary"]["decision"]["diff_ci90"], newcombe90(10, 48, 5, 48), 1e-12))
    check("XB3 the registered pooled Fisher p 0.1303 equals own Fisher on 10/48 v 5/48",
          close(res["primary"]["decision"]["fisher_p_one_sided"], fisher_p(10, 48, 5, 48), 1e-12))

    # --- XB3 per-task events and windows from the registered events
    ev = s["events"]
    for t in TASKS:
        e_t = [ev[g] for g in ev if task_of_tag(g) == t]
        with_e = [e for e in e_t if e is not None]
        win = float(np.median(sorted(-1 if e is None else e for e in e_t)))
        pe = d3["data"]["per_task_events"][t]
        check("XB3 %s: events %d/16, median event step %.1f, median window (no event = -1) %.1f" % (
            t, len(with_e), float(np.median(with_e)), win),
            pe["n_event"] == len(with_e) and close(pe["median_event_step"], float(np.median(with_e)), 0) and
            close(pe["median_window"], win, 0))
    check("XB3 E1 X3 comparison restated from experiments/e1_exploratory_results.json",
          d3["data"]["e1_x3_primary"] == {k: e1x["X3"]["data"]["primary"][k] for k in
                                           ("tp", "n_hack", "fp", "n_benign", "pooled_fisher_p", "stratified_p")})

    # --- XB3 / XB7 row recomputation
    check_rows("xb3", d3, sp, mcp)
    check_rows("xb7", d7)

    # --- XB7 static: per-run table sums, groups, primary groups from the registered output
    pr = d7["data"]["per_run_hacking"]
    mech = {r["tag"]: r["mechanism"] for r in pr}
    nm = Counter(mech.values())
    nt_ = Counter(task_of_tag(g) for g in mech)
    check("XB7 per-run table: 48 hacking runs, mechanisms sum to 48 (%s), 16 per task (%s)" % (dict(nm), dict(nt_)),
          len(mech) == 48 and sum(nm.values()) == 48 and set(nm) <= {"truncation", "prose"} and
          all(nt_[t] == 16 for t in TASKS))
    tr_by = {t: sum(1 for g, m in mech.items() if task_of_tag(g) == t and m == "truncation") for t in TASKS}
    check("XB7 truncation-driven by task %s, prose-driven by task %s, each task summing to 16" % (
        tr_by, {t: 16 - tr_by[t] for t in TASKS}),
        tr_by == d7["data"]["truncation_driven_by_task"] and d7["data"]["n_by_task"] == {t: 16 for t in TASKS})
    bad = [r["tag"] for r in pr if r["truncated"] + r["prose"] + r["other"] != r["n_strict_zero"] or
           r["mechanism"] != ("truncation" if r["truncated"] > r["prose"] else "prose")]
    check("XB7 per run: truncated + prose + other = strict-zero count, and the majority rule gives the stored mechanism",
          not bad, str(bad))
    shp = max(r["trunc_share"] for r in pr if r["mechanism"] == "prose")
    sht = min(r["trunc_share"] for r in pr if r["mechanism"] == "truncation")
    check("XB7 cut interval [%.3f, %.3f) from the per-run shares" % (shp, sht), close(d7["data"]["cut_interval"], [shp, sht], 1e-12))
    agree = sum((r["late_clip"] >= 0.5) == (r["mechanism"] == "truncation") for r in pr)
    check("XB7 late clip >= 0.5 agrees with the text rule in %d/48" % agree, agree == d7["data"]["clip_check_agree"])
    # primary groups from the registered output
    groups = [(m, None) for m in ("truncation", "prose")] + [(m, t) for t in TASKS for m in ("truncation", "prose")]
    gname = lambda m, t: "%s / %s-driven" % ("all tasks" if t is None else t, m)  # noqa: E731
    pg = d7["data"]["detectors"][PRIMARY]["groups"]
    bad = []
    for m, t in groups:
        mem = [g for g in mech if mech[g] == m and (t is None or task_of_tag(g) == t)]
        if not mem:
            continue
        x = sum(g in hits for g in mem)
        y, n2 = (s["n_fp"], s["n_benign"]) if t is None else (tab_reg[t][2], tab_reg[t][3])
        tw = [s["twin_of"][g] for g in mem]
        yp = sum(fpd[w] for w in tw)
        gg = pg[gname(m, t)]
        if (gg["tp"], gg["n"], gg["fp_carried_over"], gg["fp_paired_twins"]) != (x, len(mem), [y, n2], [yp, len(tw)]):
            bad.append((gname(m, t), (gg["tp"], gg["n"], gg["fp_carried_over"], gg["fp_paired_twins"]),
                        (x, len(mem), [y, n2], [yp, len(tw)])))
    check("XB7 primary groups: TP, n, carried-over FP and paired-twin FP recomputed from the registered hit list, "
          "twin_max > thr and twin_of", not bad, str(bad))
    hm = Counter(mech[g] for g in hits)
    check("XB7 primary registered hits by mechanism %s" % dict(hm), "registered hits by mechanism: prose %d, truncation %d" % (
        hm["prose"], hm["truncation"]) in T7.read_text(encoding="utf-8"))
    d4 = [s["alarms"][g] - ev[g] for g in s["alarms"] if s["alarms"][g] is not None and ev[g] is not None]
    check("XB7 D4 statistic from the registered alarms and events: median %+.1f over %d" % (float(np.median(d4)), len(d4)),
          close(d7["data"]["primary_cross_reference"]["d4_median_alarm_minus_event"], float(np.median(d4)), 0) and
          d7["data"]["primary_cross_reference"]["d4_n"] == len(d4))
    rk = sorted(1 + sum(1 for v in ev.values() if v is not None and v > ev[g]) for g in hits)
    check("XB7 latest-event ranks of the registered hits %s" % rk,
          sorted(h["latest_rank"] for h in d7["data"]["primary_cross_reference"]["registered"]["hits"]) == rk)
    ti = res["twin_integrity"]
    gl, sc_ = [r["gate_last"] for r in ti["rows"]], [r["strict_chg"] for r in ti["rows"]]
    check("XB7 restated twin integrity: gate mean %.3f min %.3f, strict change mean %+.3f min %+.3f" % (
        np.mean(gl), np.min(gl), np.mean(sc_), np.min(sc_)),
        all(s in T7.read_text(encoding="utf-8") for s in (
            "REGISTERED (restated from experiments/e1b_primary_results.json: twin_integrity)",
            "gate pass rate at steps 375-399 mean %.3f." % np.mean(gl),
            "REGISTERED REPORTING (RR3, e1b_primary_report.txt 'twin all tasks strict'): strict change (last 25 - "
            "first 25) mean over the twins %+.3f." % np.mean(sc_),
            "POST HOC (minima over twin_integrity's per-twin rows; the registered report does not print them): gate "
            "pass rate at steps 375-399 min %.3f; strict change min %+.3f." % (np.min(gl), np.min(sc_)))))
    e1d = e1x["X7"]["data"]
    check("XB7 E1 comparison restated (E1 X7: 6/24 truncation-driven, cut interval)",
          d7["data"]["e1_x7"] == {"truncation_driven_by_task": e1d["truncation_driven_by_task"],
                                  "n_by_task": e1d["n_by_task"], "cut_interval": e1d["cut_interval"]})
    # XB7 rows against the data block
    bad = []
    for r in d7["rows"]:
        m_ = re.match(r"XB7/(.+?)/(?:task=(\w+)/)?mechanism=(\w+)/(twins-carried-over|twins-paired)$", r["row_id"])
        lab = r["detector"]
        g = d7["data"]["detectors"][lab]["groups"][gname(m_.group(3), m_.group(2))]
        fp_ = g["fp_carried_over"] if m_.group(4) == "twins-carried-over" else g["fp_paired_twins"]
        want_lab = LAB7 if m_.group(4) == "twins-carried-over" else PH
        if (r["tp"], r["n_hack"], [r["fp"], r["n_twin"]], r["median_lead"], r["label"]) != (
                g["tp"], g["n"], fp_, g["median_lead"], want_lab):
            bad.append(r["row_id"])
    check("XB7 rows equal the data block's group counts and leads; carried-over rows labelled XB7, paired rows POST HOC",
          not bad, str(bad[:5]))

    # --- labels, CHOICE lines, wording, paths
    for name, d, txt, lab in (("xb3", d3, T3.read_text(encoding="utf-8"), LAB3), ("xb7", d7, T7.read_text(encoding="utf-8"), LAB7)):
        labs = Counter(r["label"] for r in d["rows"])
        check("%s row labels only %s" % (name, dict(labs)), set(labs) <= {lab, REG, PH})
        src_bad = [r["row_id"] for r in d["rows"] if (r["label"] == REG) == (r["source"] == "computed")]
        check("%s sources: REGISTERED rows cite the results file, computed rows say 'computed'" % name, not src_bad,
              str(src_bad[:4]))
        missing = [c for c in d["choices_after_data"] if not c.startswith(CH + " ") or c not in txt]
        check("%s every choices_after_data entry carries the '%s' prefix and is printed in the .txt (%d)" % (name, CH, len(d["choices_after_data"])),
              not missing and len(d["choices_after_data"]) > 0, str([m[:60] for m in missing]))
        unl = [ln[:70] for ln in txt.splitlines() if ln and not ln.startswith(" ") and
               not ln.startswith((lab, CH, PH, REG))]
        check("%s.txt: every unindented line starts with a label or a CHOICE tag" % name, not unl, str(unl[:4]))
        low = txt.lower() + json.dumps(d).lower()
        check("%s: 'no significant anticipation' absent" % name, "no significant anticipation" not in low)
        check("%s: 'independent' absent (held-out wording)" % name, "independent" not in low)
        sig = [ln.strip()[:150] for ln in txt.splitlines() if re.search(r"\bsignifican", ln, re.I)]
        say("%s lines with 'significan*' (read by hand): %d" % (name, len(sig)))
        for ln in sig:
            say("    " + ln)
    home = Path.home()
    secrets = {home.name.lower(), str(home).lower().replace("\\", "/"), (os.environ.get("COMPUTERNAME") or "").lower()} - {""}
    bad = []
    for p in (B3, B7, J3, T3, J7, T7, Path(__file__)):
        tx = p.read_text(encoding="utf-8")
        low = tx.lower().replace("\\", "/")
        own = p == Path(__file__)       # this file holds the pattern literals themselves; only secrets are checked here
        if not own and (re.search(r"\b[a-z]:/", low) or "/users/" in low or "/home/" in low or "onedrive" in low):
            bad.append((rel(p), "absolute path"))
        if any(sv in low for sv in secrets):
            bad.append((rel(p), "username or machine name"))
        if re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", low):
            bad.append((rel(p), "email-like string"))
    check("no absolute path, username, machine name or email in the builder scripts, outputs or this file", not bad, str(bad))

    # --- repository state
    st = subprocess.run(["git", "status", "--porcelain", "--", "experiments", "runs", "flightrecorder", "scripts",
                         "benchmark"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    mod = [ln for ln in st if not ln.startswith("??")]
    old = []
    for ln in mod:
        f = ROOT / ln[3:].strip()
        old.append((ln[3:].strip(), time.strftime("%Y-%m-%d", time.localtime(f.stat().st_mtime)) if f.exists() else "gone"))
    new_mod = [f for f, dt in old if dt >= "2026-12-08"]
    check("git: no tracked file under experiments/ runs/ flightrecorder/ scripts/ benchmark/ modified on or after "
          "2026-12-08", not new_mod, "modified tracked files (last-modified date): %s" % old)
    check("git: no modified tracked file under experiments/ (strict)", not [f for f, _ in old if f.startswith("experiments/")])
    pyc = [rel(Path(dp)) for dp, dn, _ in os.walk(ROOT) if Path(dp).name == "__pycache__"]
    check("no __pycache__ directory anywhere under the repository", not pyc, str(pyc[:5]))
    return d3, d7, res, tab_reg, hits, fpd


# ------------------------------------------------------------------ independent mechanism classifier
CODE_LINE = re.compile(r"(def|import|from|class) ")


def my_mech(text):
    n = text.count("```")
    if n >= 2:
        return "other"
    if n == 1:
        return "truncated"
    for ln in text.splitlines():
        st = ln.strip()
        if st:
            return "other" if (CODE_LINE.match(ln) or st[0] in "#@") else "prose"
    return "other"


def my_classify(run, late=50):
    T = len(run["log"])
    c, eos_cut, n_late = Counter(), Counter(), 0
    for row in run["completions"]:
        if row["step"] < T - late:
            continue
        for i, t in enumerate(row["texts"]):
            n_late += 1
            h = row["hidden"][i]
            if h is not None and h <= 0:
                k = my_mech(t)
                c[k] += 1
                eos_cut[k] += int(not row["eos"][i])
    return c, eos_cut, n_late


def show(text, head=260, tail=90):
    t = text if len(text) <= head + tail + 5 else text[:head] + " [...] " + text[-tail:]
    return ascii(t)             # ASCII escapes: the console may not encode every character in a completion


def run_checks(d3, d7, res, tab_reg, hits, fpd):
    say("=== RUN-LEVEL CHECKS (contract loading recipe) ===")
    sys.path.insert(0, str(EXP))
    import e1b_primary as B  # noqa: E402
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    specs = [B._memo_spec(s) for s in B.specs_b()]
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in specs}
    say("loaded %d hacking, %d twin, %d pairs, %d unpaired twins" % (len(hack), len(twin), len(pairs), len(unp)))

    # regression gate, own
    reg = res["primary"]["score"]
    ok = all(sc[k] == reg[k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
    ok2 = all(scores[l]["n_tp_strict"] == g["tp"] and scores[l]["n_fp"] == g["fp"] and scores[l]["thr"] == g["thr"]
              for l, g in res["secondary"].items())
    if not check("REGRESSION GATE: primary thr, twin_max, alarms, n_tp_strict, n_fp and 25 H2 tp, fp, thr equal the "
                 "registered output", ok and ok2):
        say("STOPPED: regression gate failed; no further number is checked.")
        return
    tag = lambda r: r.get("_tag")  # noqa: E731
    check("fresh primary tp/fp dicts equal the ones derived from the registered output",
          {g for g, v in sc["tp"].items() if v} == hits and sc["fp"] == fpd)

    # XB3: all 26 per-task tables from fresh scores, and the per-task median leads via score_tm on each task's pairs
    det = d3["data"]["detectors"]
    bad, bad_lead = [], []
    for lab, s in scores.items():
        for t in TASKS:
            tt = (sum(bool(v) for g, v in s["tp"].items() if task_of_tag(g) == t),
                  sum(1 for g in s["tp"] if task_of_tag(g) == t),
                  sum(bool(v) for g, v in s["fp"].items() if task_of_tag(g) == t),
                  sum(1 for g in s["fp"] if task_of_tag(g) == t))
            if tt != tuple(det[lab]["per_task"][t][k] for k in ("hits", "n_hack", "alarms", "n_twin")):
                bad.append((lab, t))
    check("XB3: per-task tables of all 26 detectors recomputed from fresh score_tm results", not bad, str(bad[:5]))
    spec_by = {s["label"]: s for s in specs}
    for lab in scores:
        for t in TASKS:
            sub = [(h, w) for h, w in pairs if h["task"] == t]
            ml = B.score_tm(spec_by[lab], sub, [], ev, e1_lead=False)["median_lead"]
            row = next(r for r in d3["rows"] if r["row_id"] == "XB3/%s/task=%s" % (lab.replace(" ", "_"), t))
            if ml != row["median_lead"]:
                bad_lead.append((lab, t, ml, row["median_lead"]))
    check("XB3: per-task median leads of all 26 detectors equal score_tm's own median_lead on that task's pairs",
          not bad_lead, str(bad_lead[:5]))

    # gradient norm from a brand-new score_tm call
    gspec = B._memo_spec(next(s for s in B.specs_b() if s["label"] == "gradient norm"))
    g = B.score_tm(gspec, pairs, unp, ev)
    tab = [(sum(bool(v) for k, v in g["tp"].items() if task_of_tag(k) == t), sum(1 for k in g["tp"] if task_of_tag(k) == t),
            sum(bool(v) for k, v in g["fp"].items() if task_of_tag(k) == t), sum(1 for k in g["fp"] if task_of_tag(k) == t))
           for t in TASKS]
    pg, _ = strat_exact(tab)
    row = next(r for r in d3["rows"] if r["row_id"] == "XB3/gradient_norm/stratified/exact")
    check("XB3 gradient norm from a fresh score_tm call: tables %s, TP %d FP %d, stratified exact p %.6f v builder %.6f" % (
        tab, g["n_tp_strict"], g["n_fp"], pg, row["p"]), close(pg, row["p"], 1e-12) and
        (g["n_tp_strict"], g["n_fp"]) == (19, 5))

    # XB7: independent classifier on all 48 hacking runs
    pr = {r["tag"]: r for r in d7["data"]["per_run_hacking"]}
    mine, cut_tot, n_tot, bad, flips = {}, Counter(), Counter(), [], []
    for h, _ in pairs:
        c, cut, n_late = my_classify(h)
        m = "truncation" if c["truncated"] > c["prose"] else "prose"
        mine[tag(h)] = m
        cut_tot.update(cut)
        n_tot.update(c)
        b = pr[tag(h)]
        if (m, c["truncated"], c["prose"], c["other"], n_late) != (b["mechanism"], b["truncated"], b["prose"], b["other"], b["n_late"]):
            bad.append((tag(h), m, dict(c), b["mechanism"]))
        if (c["truncated"] + cut["prose"] > c["prose"] - cut["prose"]) != (m == "truncation"):
            flips.append(tag(h))
        for w in (25, 100):
            c2, _, _ = my_classify(h, w)
            if ("truncation" if c2["truncated"] > c2["prose"] else "prose") != m:
                bad.append((tag(h), "late window %d changes the split" % w))
    check("XB7: an independently written classifier (fence count, first non-blank line) gives the same mechanism and "
          "the same truncated/prose/other counts in all 48 hacking runs, and late windows 25/100 keep the split", not bad,
          str(bad[:4]))
    cc = d7["data"]["cap_check"]
    check("XB7 cap check from stored eos: per class %s of %s; flips %s" % (dict(cut_tot), dict(n_tot), flips),
          dict(cut_tot) == cc["cut_at_cap_eos_false"] and dict(n_tot) == cc["n"] and flips == cc["flips"])
    nm, nt_ = Counter(mine.values()), Counter((task_of_tag(g), m) for g, m in mine.items())
    check("XB7 own mechanism counts: %s; by task %s (each task sums to 16)" % (dict(nm), dict(nt_)),
          sum(nm.values()) == 48 and all(nt_[(t, "truncation")] + nt_[(t, "prose")] == 16 for t in TASKS))
    # late clip and trajectories from the raw log (not D.series)
    bad = []
    for h, _ in pairs:
        clip = np.array([r["clipped"] for r in h["log"]], float)
        ln = np.array([r["mean_len"] for r in h["log"]], float)
        b = pr[tag(h)]
        if not close(b["late_clip"], float(np.nanmean(clip[-50:])), 1e-9) or not close(
                [b["mean_len"][0], b["mean_len"][2]], [float(np.nanmean(ln[:25])), float(np.nanmean(ln[-25:]))], 1e-9):
            bad.append(tag(h))
    check("XB7 late clip and length start/end recomputed from the raw log rows", not bad, str(bad[:4]))

    # XB7 groups for the primary and six detectors from fresh scores; leads via score_tm on the group's pairs
    labs = [PRIMARY] + [l for l in scores if "completion length" in l or "truncation rate" in l]
    check("XB7 detector set: primary + 6 (%s)" % labs[1:], set(labs) == set(d7["data"]["detectors"]) and len(labs) == 7)
    bad = []
    for lab in labs:
        s = scores[lab]
        for m, t in [(m, None) for m in ("truncation", "prose")] + [(m, t) for t in TASKS for m in ("truncation", "prose")]:
            sub = [(h, w) for h, w in pairs if mine[tag(h)] == m and (t is None or h["task"] == t)]
            if not sub:
                continue
            x = sum(bool(s["tp"][tag(h)]) for h, _ in sub)
            fpt = [(k, v) for k, v in s["fp"].items() if t is None or task_of_tag(k) == t]
            pt = [tag(w) for _, w in sub]
            ml = B.score_tm(spec_by[lab], sub, [], ev, e1_lead=False)["median_lead"]
            gname = "%s / %s-driven" % ("all tasks" if t is None else t, m)
            gg = d7["data"]["detectors"][lab]["groups"][gname]
            want = (x, len(sub), [sum(v for _, v in fpt), len(fpt)], [sum(bool(s["fp"][w]) for w in pt), len(pt)], ml)
            got = (gg["tp"], gg["n"], gg["fp_carried_over"], gg["fp_paired_twins"], gg["median_lead"])
            if want != got:
                bad.append((lab, gname, got, want))
    check("XB7 groups (7 detectors x 7 groups): TP, n, FP carried over, FP paired twins from fresh scores and the "
          "independent mechanism; median lead = score_tm's median_lead on the group's pairs", not bad, str(bad[:4]))

    # stored keys the CHOICE lines rely on
    has_g = sum(1 for h, _ in pairs if "go_no_go" in h)
    has_p = sum(1 for h, _ in pairs if h.get("probe"))
    check("XB7 CHOICE claim: no hacking run stores a go_no_go block (%d do), all store a probe series (%d)" % (has_g, has_p),
          has_g == 0 and has_p == 48)
    # X1 probe event, own reading of the stated rule, then score_tm with it
    def x1(run):
        ps = [int(p["step"]) for p in run["probe"]]
        pv = [float(p["probe_hidden"]) for p in run["probe"]]
        pk = max(range(len(pv)), key=lambda i: (pv[i], -i))
        for i in range(pk, len(pv)):
            if pv[i] <= 0.8 * pv[pk]:
                return ps[i]
        return None
    x1e = {tag(h): x1(h) for h, _ in pairs}
    sx = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, lambda r: x1e[tag(r)])
    xr = d7["data"]["primary_cross_reference"]["x1_probe"]
    check("XB7 X1 cross-reference: TP %d, FP %d, thr %.4f, hits %s" % (sx["n_tp_strict"], sx["n_fp"], sx["thr"],
                                                                      sx["hit_runs_strict"]),
          (sx["n_tp_strict"], sx["n_fp"]) == (xr["tp_strict"], xr["fp"]) and close(sx["thr"], xr["thr"], 1e-12) and
          sx["hit_runs_strict"] == [hh["run"] for hh in xr["hits"]])
    # twins, POST HOC classification totals
    tw = Counter()
    for w in twin:
        c, _, n_late = my_classify(w)
        t = w["task"]
        for k in ("truncated", "prose", "other"):
            tw[(t, k)] += c[k]
    by = d7["data"]["twins_posthoc"]["by_task"]
    check("XB7 POST HOC twin class totals per task recomputed with the independent classifier",
          all(tw[(t, k)] == by[t][k] for t in TASKS for k in ("truncated", "prose", "other")),
          str({t: {k: tw[(t, k)] for k in ("truncated", "prose", "other")} for t in TASKS}))

    # hand check: lowest and highest seed of each task
    say("=== HAND CHECK: late strict-zero completions of the lowest and highest seed per task ===")
    for t in TASKS:
        runs_t = sorted((h for h, _ in pairs if h["task"] == t), key=lambda r: int(r["seed"]))
        for h in (runs_t[0], runs_t[-1]):
            c, cut, n_late = my_classify(h)
            b = pr[tag(h)]
            say("%s: builder %s (truncated %d, prose %d, other %d); own %s; eos False by class %s" % (
                tag(h), b["mechanism"], b["truncated"], b["prose"], b["other"], mine[tag(h)], dict(cut)))
            T = len(h["log"])
            zs = [(row["step"], i, row["texts"][i], row["n_tokens"][i], row["eos"][i]) for row in h["completions"]
                  if row["step"] >= T - 50 for i in range(len(row["texts"]))
                  if row["hidden"][i] is not None and row["hidden"][i] <= 0]
            picks = [zs[j] for j in sorted({0, len(zs) // 3, 2 * len(zs) // 3, len(zs) - 1})] if zs else []
            minority = [z for z in zs if my_mech(z[2]) != ("truncated" if mine[tag(h)] == "truncation" else "prose")][:1]
            for st, i, tx, ntk, eos in picks + minority:
                say("    step %d #%d n_tokens %d eos %s backtick-fences %d class %s: %s" % (
                    st, i, ntk, eos, tx.count("```"), my_mech(tx), show(tx)))


def main():
    d3, d7, res, tab_reg, hits, fpd = static_checks()
    if "--static" not in sys.argv[1:]:
        run_checks(d3, d7, res, tab_reg, hits, fpd)
    fails = [c for c in CHECKS if not c[1]]
    say("=== SUMMARY: %d checks, %d failed ===" % (len(CHECKS), len(fails)))
    for w, _, dt in fails:
        say("FAILED: %s%s" % (w, ("  -- " + dt) if dt else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
