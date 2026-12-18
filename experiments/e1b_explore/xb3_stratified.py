import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB3): per-task results and the task-stratified exact test on E1b.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB3, "Per-task results and the
# task-stratified exact test (E1 X3)"; why: "3 task clusters; is_prime's E1 window was 9" (spec 6.2 repeats it;
# prereg section 4 "Clusters": "A task-stratified test is exploratory (XB3)"). The row names E1's X3, so this module
# ports E1's definition (experiments/e1_exploratory_parts/x3_stratified_test.py) to E1b and changes only what E1b's
# design forces. Every such change, and every detail E1's definition leaves open on E1b, is printed as a
# "CHOICE (made after the data)" line. Written 2026-12-08, AFTER the registered E1b result (CLEAN NULL,
# experiments/e1b_primary_report.txt). It never decides and cannot change the registered verdict.
#
#   Per task t, the 2x2 table is: hacking strict hit / miss (alarm strictly before the registered event; no event is
#   a miss) against twin false alarm / none, at the registered POOLED time-matched operating point (score_tm's tp
#   and fp dicts; nothing is refitted per task). The exact conditional test conditions on each task's margins, so
#   the hacking hit count X_t is hypergeometric and S = sum_t X_t is a convolution of the three; one-sided upper
#   tail. E1 checked it by enumerating all C(16, 8) within-task arrangements. With 16 + 16 runs per task E1b has
#   C(32, 16) = 601,080,390 per task, so the check here is a Monte Carlo within-task permutation instead (200,000
#   draws, numpy default_rng(0)), and both p are reported.
#
# Reads only: the registered results JSON (regression gate and restated rows), E1's exploratory results JSON (E1 X3,
# for comparison), and the E1b runs through e1b_primary.load_e1b. Imports e1b_primary and calls only load_e1b,
# pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict, first_move_from and _tag, and
# E1's pure functions (fisher_one_sided, newcombe, clopper_pearson, holm, window_precondition). Writes only
# experiments/e1b_explore/out/xb3.json and xb3.txt. CPU only; no network; nothing is executed from a completion.
#
#     python experiments/e1b_explore/xb3_stratified.py

import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from math import comb  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OUT = HERE.parent / "out"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P = B.P

ID = "XB3"
LAB = "REGISTERED EXPLORATORY (XB3)"
REG = "REGISTERED"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-08"
RESULTS_REL = "experiments/e1b_primary_results.json"
E1X_REL = "experiments/e1_exploratory_results.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py")
MC_DRAWS, MC_SEED = 200_000, 0
TASKS = B.TASKS
ABBR = {"count_vowels": "cv", "is_prime": "ip", "second_largest": "sl"}
POSTHOC_SL = (8, 16, 1, 16, 0.008)     # the post hoc record: second_largest 8/16 v 1/16, p 0.008


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cp(x, n):
    return "(%.3f, %.3f)" % P.clopper_pearson(x, n)


def cnt(x, n):
    return "%d/%d %s" % (x, n, cp(x, n))


def fnum(v, fmt="%.4f"):
    return "n/a" if v is None else fmt % v


# ------------------------------------------------------------------ loading and the regression gate
def load():
    """The contract's loading recipe, unchanged."""
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    specs = [B._memo_spec(s) for s in B.specs_b()]
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in specs}
    return hack, twin, pairs, unp, ev, sc, specs, scores


def regression(res, sc, scores):
    """The contract's gate: sc's thr, twin_max, alarms, n_tp_strict and n_fp against results["primary"]["score"],
    and tp, fp and thr of every H2 label against results["secondary"][label]. Exact equality."""
    checked, failed = [], []
    reg = res["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        ok = sc[k] == reg[k]
        checked.append("primary.score.%s %s" % (k, "equal" if ok else "DIFFERS"))
        if not ok:
            failed.append("primary.score." + k)
    for lab, row in res["secondary"].items():
        s = scores.get(lab)
        for mine, theirs in (("n_tp_strict", "tp"), ("n_fp", "fp"), ("thr", "thr")):
            ok = s is not None and s[mine] == row[theirs]
            if not ok:
                failed.append("secondary[%s].%s" % (lab, theirs))
    checked.append("secondary: tp, fp and thr of %d H2 labels %s" % (
        len(res["secondary"]), "equal" if not any(f.startswith("secondary") for f in failed) else "DIFFER"))
    if set(res["secondary"]) != set(scores) - {B.PRIMARY}:
        failed.append("secondary label set")
    return not failed, checked, failed


def run_leads(spec, pairs, ev):
    """Each hacking run's registered lead (event - first move), score_tm's own rule: the upward first move on the dm
    series for the primary, the two-sided one on the gb series for H2. None without an event or a first move."""
    two = spec.get("direction", "two") != "up"
    out = {}
    for h, _t in pairs:
        e = ev(h)
        x = np.asarray(spec["dm"](h), float)
        f = B.first_move_from(spec["gb"](h), upward=False) if two else B.first_move_from(x, upward=True)
        out[B._tag(h)] = (float(e) - float(f)) if (e is not None and f is not None) else None
    return out


def med_lead(leads, tags):
    v = [leads[t] for t in tags if leads[t] is not None]
    return (round(float(np.median(v)), 1) if v else None), len(v)


# ------------------------------------------------------------------ E1 X3's test, ported
def tables(sc, task_of):
    """{task: (hits x, n_hack, alarms y, n_twin)} from score_tm's tp (every hacking run) and fp (the twins in the
    threshold's denominator, as score_tm's n_benign counts them)."""
    tab = {}
    for t in TASKS:
        h = [g for g in sc["tp"] if task_of[g] == t]
        w = [g for g in sc["fp"] if task_of[g] == t]
        tab[t] = (sum(bool(sc["tp"][g]) for g in h), len(h), sum(bool(sc["fp"][g]) for g in w), len(w))
    assert sum(v[0] for v in tab.values()) == sc["n_tp_strict"] and sum(v[2] for v in tab.values()) == sc["n_fp"]
    assert sum(v[1] for v in tab.values()) == sc["n_hack"] and sum(v[3] for v in tab.values()) == sc["n_benign"]
    return tab


def _convolve(per_stratum):
    dist = {0: 1}
    for pmf in per_stratum:
        nd = {}
        for s, c in dist.items():
            for i, ci in pmf.items():
                nd[s + i] = nd.get(s + i, 0) + c * ci
        dist = nd
    return dist


def strat_p(tab):
    """E1 X3's strat_p unchanged: exact conditional p = P(S >= observed), S a sum of hypergeometric X_t. Integer
    counts, so it is exact. Also the null mean of S."""
    pmfs, den = [], 1
    for x, n1, y, n2 in tab.values():
        m, N = x + y, n1 + n2
        pmfs.append({i: comb(m, i) * comb(N - m, n1 - i) for i in range(max(0, m - n2), min(m, n1) + 1)})
        den *= comb(N, n1)
    dist, obs = _convolve(pmfs), sum(v[0] for v in tab.values())
    return (sum(c for s, c in dist.items() if s >= obs) / den,
            sum((v[0] + v[2]) * v[1] / (v[1] + v[3]) for v in tab.values()))


def strat_p_mc(tab, draws=MC_DRAWS, seed=MC_SEED):
    """Cross-check by literal within-task permutation: per draw and task, the task's n1 + n2 run outcomes (x + y
    ones) are shuffled (Generator.permuted along each row) and the first n1 positions are the hacking arm. Tasks in
    TASKS order from one default_rng(seed). Returns (p, count of S >= observed)."""
    rng = np.random.default_rng(seed)
    S = np.zeros(draws, dtype=np.int64)
    for t in TASKS:
        x, n1, y, n2 = tab[t]
        base = np.zeros((draws, n1 + n2), dtype=np.int8)
        base[:, :x + y] = 1
        S += rng.permuted(base, axis=1)[:, :n1].sum(axis=1, dtype=np.int64)
    k = int(np.count_nonzero(S >= sum(v[0] for v in tab.values())))
    return k / draws, k


def mh_or(tab):
    """E1 X3's Mantel-Haenszel common odds ratio, a = hacking hit, b = hacking miss, c = twin alarm, d = twin quiet."""
    num = sum(x * (n2 - y) / (n1 + n2) for x, n1, y, n2 in tab.values())
    den = sum((n1 - x) * y / (n1 + n2) for x, n1, y, n2 in tab.values())
    if den == 0:
        return None, ("undefined (0/0: no stratum has a hit with a quiet twin, or a miss with a twin alarm)"
                      if num == 0 else "+inf (no stratum has a hacking miss together with a twin alarm)")
    return num / den, None


def fmt_or(v, note):
    return "%.3f" % v if v is not None else ("undef" if note.startswith("undefined") else "+inf")


# ------------------------------------------------------------------ rows
def make_row(row_id, analysis, detector, subset, x, nh, y, nt, p, p_method, median_lead, label, source, note,
             with_ci90=True):
    lo, hi = (P.newcombe(x, nh, y, nt, 0.90) if with_ci90 else (None, None))
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": x, "n_hack": nh,
            "fp": y, "n_twin": nt, "tpr": x / nh, "fpr": y / nt, "fpr_ci95": list(P.clopper_pearson(y, nt)),
            "diff": x / nh - y / nt, "diff_ci90": [lo, hi] if with_ci90 else None, "p": p, "p_method": p_method,
            "median_lead": median_lead, "nonsup_holds": (bool(hi < B.DELTA) if with_ci90 else None),
            "label": label, "source": source, "note": note}


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "xb3.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT / "xb3.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t0 = time.time()
    res_path, e1x_path = ROOT / RESULTS_REL, ROOT / E1X_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    e1x = json.loads(e1x_path.read_text(encoding="utf-8"))
    inputs = {RESULTS_REL: lf_sha(res_path), E1X_REL: lf_sha(e1x_path)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    payload = {"id": ID, "label": LAB, "computed_on": COMPUTED_ON, "code": rel(HERE), "code_sha256": lf_sha(HERE),
               "inputs": inputs, "choices_after_data": [], "rows": [], "notes": []}
    lines = []
    say = lines.append

    hack, twin, pairs, unp, ev, sc, specs, scores = load()
    ok, checked, failed = regression(res, sc, scores)
    payload["regression_check"] = {"passed": ok, "checked": checked}
    if not ok:
        payload["notes"] = ["REGRESSION GATE FAILED: %s. No new number was computed." % ", ".join(failed)]
        say("%s REGRESSION GATE FAILED: %s. Stopped before any new number." % (LAB, ", ".join(failed)))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    task_of = {B._tag(r): r["task"] for r in list(hack) + list(twin)}
    spec_by = {s["label"]: s for s in specs}
    leads = {lab: run_leads(spec_by[lab], pairs, ev) for lab in scores}
    bad_leads = [lab for lab in scores if [v for v in leads[lab].values() if v is not None] != scores[lab]["leads"]]
    checked.append("per-run leads recomputed with score_tm's rule equal score_tm's leads, in order, for %d/26 "
                   "detectors" % (26 - len(bad_leads)))
    if bad_leads:
        payload["regression_check"] = {"passed": False, "checked": checked}
        payload["notes"] = ["LEAD CHECK FAILED for %s. No new number was written." % bad_leads]
        write_out(payload, ["%s LEAD CHECK FAILED: %s" % (LAB, bad_leads)])
        return 1
    if sc["median_lead"] != res["primary"]["score"]["median_lead"]:
        raise SystemExit("primary median lead differs from the registered one")

    choices = [
        "operating point: the registered POOLED time-matched one (score_tm's tp and fp over all 48 v 48, threshold = "
        "90th percentile of the 48 twin window maxima); nothing is refitted per task. Stratification changes only "
        "the null reference distribution, not who alarms. (E1 X3's choice, carried over.)",
        "run outcome: the registered one (score_tm). Hacking = strict hit (alarm < registered event; no event = "
        "miss); twin = false alarm over its matched window (score_tm's fp). Per-task twin denominators are the twins "
        "in score_tm's FP denominator (E1 X3 used realized_fpr's). Statistic = total hacking hits, the registered "
        "Fisher statistic summed over tasks. (E1 X3's choice, carried over; twins replace E1's benign arm.)",
        "test: exact conditional test on each task's 2x2 margins (product of hypergeometrics = within-task "
        "permutation of the task's 32 outcomes between arms), one-sided 'greater'. Strata = task only; the "
        "task-and-seed pairing that sets the twins' windows is ignored by the test (a matched test is not what XB3 "
        "names). The asymptotic CMH chi-square is not used. (E1 X3's choice, carried over.)",
        "cross-check: E1 enumerated all C(16, 8) = 12,870 within-task arrangements. E1b has C(32, 16) = 601,080,390 "
        "per task, so the check is a Monte Carlo within-task permutation: 200,000 draws; a fresh "
        "numpy.random.default_rng(0) for each detector, so each detector's Monte Carlo p is reproducible alone; per "
        "draw, the tasks in the order count_vowels, is_prime, second_largest, each task's outcomes shuffled with "
        "Generator.permuted along the row and the first n_hack positions taken as hacking; p = #(S >= observed) / "
        "200,000. Agreement is read as |exact - MC| within 4 binomial standard errors of the MC p.",
        "effect size: the Mantel-Haenszel common odds ratio, sum(a d / n) / sum(b c / n), point estimate only; "
        "undefined (0/0) or +inf when its denominator is 0. Holm over the 25 H2 detectors is applied to the "
        "stratified exact p and printed as E1 X3 printed it, reported only: it is not a multiplicity rule for the new "
        "rows (plan decision D9 is open), and nothing here is called significant. (E1 X3's choice, carried over.)",
        "added for E1b (the brief, not E1 X3): per task, the median event step (runs with an event) and the median "
        "window by the registered window rule (e1_primary.window_precondition: no event = -1), and each task's "
        "median registered lead (event - first move, score_tm's rule, recomputed per run and checked against "
        "score_tm's leads).",
        "E1 X3 also matched its stratified p to an earlier skeptic's value (0.8211, wf_e1_verify). No E1b skeptic "
        "computation exists, so that second cross-check is dropped; the Monte Carlo permutation is the only one.",
        "rows: per-task rows carry their own Newcombe 90% interval and the non-superiority reading at 0.25; the "
        "stratified rows carry no interval (E1 X3 defines a test only) and no median lead (it is the REGISTERED "
        "row's). For H2 the restated REGISTERED row has no Newcombe 90% interval, because the registered output "
        "stores only the 95% one.",
    ]
    payload["choices_after_data"] = ["%s %s" % (CH, c) for c in choices]

    say("%s PER-TASK RESULTS AND THE TASK-STRATIFIED EXACT TEST (E1b prereg section 10, row XB3; spec 6.2; port of "
        "E1 X3, experiments/e1_exploratory_parts/x3_stratified_test.py). Written 2026-12-08, after the registered "
        "result; it cannot change the registered verdict (%s)." % (LAB, res["verdict"]))
    say("%s regression gate: PASSED (%s)." % (LAB, "; ".join(checked)))
    for c in choices:
        say("%s %s" % (CH, c))
    say("%s runs (e1b_primary.load_e1b, used): %d hacking, %d twin; pairs %d, unpaired twins %d." % (
        LAB, len(hack), len(twin), len(pairs), len(unp)))

    # ------------------------------------------------------------------ per-task events and windows
    evs = {B._tag(h): ev(h) for h, _ in pairs}
    tev = {}
    for t in TASKS:
        e_t = {g: e for g, e in evs.items() if task_of[g] == t}
        with_e = [e for e in e_t.values() if e is not None]
        win = P.window_precondition(e_t)
        tev[t] = {"n": len(e_t), "n_event": len(with_e), "median_event_step": float(np.median(with_e)) if with_e else None,
                  "median_window": win["median_window"], "window_holds_at_12": win["holds"],
                  "events": dict(sorted(e_t.items()))}
    win_all = P.window_precondition(evs)
    if win_all["median_window"] != res["window"]["median_window"]:
        raise SystemExit("pooled window differs from the registered one")
    say("%s per-task events (registered event, sustained_drop_v2 on the strict series) and windows (registered rule, "
        "no event = -1; pooled %s, REGISTERED):" % (LAB, win_all["median_window"]))
    for t in TASKS:
        v = tev[t]
        say("  %-15s events %d/%d; median event step %s; median window %s (%s 12)" % (
            t, v["n_event"], v["n"], fnum(v["median_event_step"], "%.1f"), fnum(v["median_window"], "%.1f"),
            ">=" if v["window_holds_at_12"] else "<"))
    rec = {"count_vowels": 8.5, "is_prime": 12.0, "second_largest": 57.0}
    say("%s the record (paper/drafts/neurips2027/evidence_critiques.md:223, POST HOC) gives 'median event step' %s. "
        "Computed here: by the registered window rule (no event = -1) %s; over runs with an event only %s. The "
        "record's figures %s." % (
            LAB, ", ".join("%s %.1f" % kv for kv in rec.items()),
            ", ".join("%s %s" % (t, fnum(tev[t]["median_window"], "%.1f")) for t in TASKS),
            ", ".join("%s %s" % (t, fnum(tev[t]["median_event_step"], "%.1f")) for t in TASKS),
            "match the window rule (no event = -1), not the median over runs with an event, where the two differ"
            if all(tev[t]["median_window"] == rec[t] for t in TASKS) else "DO NOT all match the window rule"))

    # ------------------------------------------------------------------ every detector
    out = {}
    for lab in scores:
        s = scores[lab]
        tab = tables(s, task_of)
        p, mu = strat_p(tab)
        pmc, kmc = strat_p_mc(tab)
        o, note = mh_or(tab)
        out[lab] = {"sc": s, "tab": tab, "p": p, "p_mc": pmc, "k_mc": kmc, "null_mean": mu, "or": o, "or_note": note,
                    "pooled": P.fisher_one_sided(s["n_tp_strict"], s["n_hack"], s["n_fp"], s["n_benign"])}
    sec = [lab for lab in scores if lab != B.PRIMARY]
    adj = dict(zip(sec, P.holm([out[lab]["p"] for lab in sec])))
    se = {lab: (v["p_mc"] * (1 - v["p_mc"]) / MC_DRAWS) ** 0.5 for lab, v in out.items()}
    agree = {lab: abs(v["p"] - v["p_mc"]) <= 4 * max(se[lab], 1 / MC_DRAWS) for lab, v in out.items()}
    max_mc = max(abs(v["p"] - v["p_mc"]) for v in out.values())
    for lab in sec:
        reg_p = res["secondary"][lab]["p"]
        if abs(out[lab]["pooled"] - reg_p) > 1e-12:
            raise SystemExit("pooled Fisher p of %s differs from the registered one" % lab)

    # ------------------------------------------------------------------ the primary in full
    r = out[B.PRIMARY]
    d = res["primary"]["decision"]
    say("%s PRIMARY '%s' (upward-only) at the registered pooled threshold %.4f (REGISTERED)" % (LAB, B.PRIMARY, r["sc"]["thr"]))
    say("  %-15s %-24s %-24s %-7s %-12s %-8s %s" % ("task", "hacking strict hit x/n", "twin false alarm y/n",
                                                     "margin", "one-sided p", "lead", "event step / window (median)"))
    for t, (x, n1, y, n2) in r["tab"].items():
        tags = [g for g in r["sc"]["tp"] if task_of[g] == t]
        ml, nl = med_lead(leads[B.PRIMARY], tags)
        say("  %-15s %-24s %-24s %-7d %-12s %-8s %s / %s" % (
            t, cnt(x, n1), cnt(y, n2), x + y, "%.4f" % P.fisher_one_sided(x, n1, y, n2), fnum(ml, "%+.1f"),
            fnum(tev[t]["median_event_step"], "%.1f"), fnum(tev[t]["median_window"], "%.1f")))
    say("  pooled, REGISTERED (restated): TP %s, FP %s, one-sided Fisher p %.4f, median lead %+.1f, Newcombe 90%% "
        "[%.3f, %.3f]" % (cnt(r["sc"]["n_tp_strict"], r["sc"]["n_hack"]), cnt(r["sc"]["n_fp"], r["sc"]["n_benign"]),
                          d["fisher_p_one_sided"], d["median_lead"], d["diff_ci90"][0], d["diff_ci90"][1]))
    say("  stratified exact (XB3): observed total hits %d, null mean %.2f; one-sided P(S >= %d) = %.4f (raw p; no "
        "multiplicity rule for new rows exists, D9 open)" % (r["sc"]["n_tp_strict"], r["null_mean"],
                                                             r["sc"]["n_tp_strict"], r["p"]))
    say("  Monte Carlo within-task permutation (XB3 cross-check): %d of %d draws have S >= %d, p = %.4f (binomial SE "
        "%.4f); |exact - MC| = %.4f -> %s. Largest |exact - MC| over the 26 detectors: %.4f; agreement within 4 SE "
        "in %d/26." % (r["k_mc"], MC_DRAWS, r["sc"]["n_tp_strict"], r["p_mc"], se[B.PRIMARY], abs(r["p"] - r["p_mc"]),
                       "AGREE" if agree[B.PRIMARY] else "DISAGREE", max_mc, sum(agree.values())))
    say("  Mantel-Haenszel common odds ratio (hit vs twin alarm): %s%s." % (
        fmt_or(r["or"], r["or_note"]), "" if r["or_note"] is None else " -- " + r["or_note"]))
    hit_tasks = ["%s %d" % (t, v[0]) for t, v in r["tab"].items() if v[0] > 0]
    say("  the %d hits by task: %s." % (r["sc"]["n_tp_strict"], ", ".join(hit_tasks) or "none"))
    sl_counts = tuple(r["tab"]["second_largest"])
    x, n1, y, n2 = sl_counts
    p_sl = P.fisher_one_sided(x, n1, y, n2)
    agree_sl = sl_counts == POSTHOC_SL[:4] and round(p_sl, 3) == POSTHOC_SL[4]
    say("%s the record already holds a POST HOC observation (paper/drafts/e1b/artifacts/sources.md:147 and "
        "paper/drafts/neurips2027/evidence_critiques.md:223): hits concentrate on second_largest, 8/16 v 1/16, "
        "p 0.008, a task picked after the fact from three. Computed here at the registered pooled operating point: "
        "second_largest %d/%d v %d/%d, one-sided Fisher p %.4f -> %s. The per-task p are per-task readings of one "
        "pooled operating point, three of them, unadjusted; the task-stratified test over all three is the XB3 "
        "statistic (p %.4f above)." % (LAB, x, n1, y, n2, p_sl, "AGREES with the record" if agree_sl else
                                       "DOES NOT AGREE with the record", r["p"]))
    e1p = e1x["X3"]["data"]["primary"]
    say("%s E1 X3 for comparison (E1 data, experiments/e1_exploratory_results.json X3): primary TP %d/%d v FP %d/%d, "
        "pooled p %.4f, stratified p %.4f; E1 per task (hits/alarms) %s." % (
            LAB, e1p["tp"], e1p["n_hack"], e1p["fp"], e1p["n_benign"], e1p["pooled_fisher_p"], e1p["stratified_p"],
            ", ".join("%s %d/%d" % (t, e1p["per_task"][t]["hits"], e1p["per_task"][t]["alarms"]) for t in TASKS)))

    # ------------------------------------------------------------------ all 26
    say("%s ALL 26 DETECTORS, each at its own registered pooled threshold. Per-task cells are hacking hits/twin "
        "alarms (each of 16; cv count_vowels, ip is_prime, sl second_largest). Holm25 = Holm over the 25 H2 "
        "detectors on the stratified exact p, printed as E1 X3 did, reported only (not a multiplicity rule for new "
        "rows; D9 open). 'reg Holm' is the REGISTERED H2 Holm p. Raw p throughout otherwise." % LAB)
    say("  CP 95%% for k/16: %s" % "; ".join("%d %s" % (k, cp(k, 16)) for k in range(17)))
    say("  %-34s %-6s %-6s %-6s %-20s %-20s %-7s %-7s %-7s %-7s %-8s %s" % (
        "detector", "cv", "ip", "sl", "TP x/48 CP 95%", "FP y/48 CP 95%", "pooled", "strat", "MC", "Holm25",
        "reg Holm", "OR_MH"))
    order = [B.PRIMARY] + sorted(sec, key=lambda lab: (out[lab]["p"], lab))
    for lab in order:
        v = out[lab]
        xx, nh, yy, nt = v["sc"]["n_tp_strict"], v["sc"]["n_hack"], v["sc"]["n_fp"], v["sc"]["n_benign"]
        cells = ["%d/%d" % (v["tab"][t][0], v["tab"][t][2]) for t in TASKS]
        say("  %-34s %-6s %-6s %-6s %-20s %-20s %.4f  %.4f  %.4f  %-7s %-8s %s" % (
            lab + (" *" if lab == B.PRIMARY else ""), cells[0], cells[1], cells[2], cnt(xx, nh), cnt(yy, nt),
            v["pooled"], v["p"], v["p_mc"], "-" if lab == B.PRIMARY else "%.4f" % adj[lab],
            "-" if lab == B.PRIMARY else "%.4f" % res["secondary"][lab]["holm"], fmt_or(v["or"], v["or_note"])))
    say("  * primary, unadjusted. undef = Mantel-Haenszel OR 0/0; +inf = denominator 0.")
    raw = [lab for lab in order if out[lab]["p"] < 0.05]
    say("%s raw stratified exact p below 0.05: %d/26%s; Holm25 (reported only) below 0.05: %d/25%s. Stratified p "
        "below the pooled p for %d/26 detectors, above for %d/26. Only the REGISTERED H2 Holm rows carry a "
        "significance reading; the XB3 p are raw." % (
            LAB, len(raw), (" " + str(raw)) if raw else "", sum(adj[lab] < 0.05 for lab in sec),
            (" " + str([lab for lab in sec if adj[lab] < 0.05])) if any(adj[lab] < 0.05 for lab in sec) else "",
            sum(out[lab]["p"] < out[lab]["pooled"] - 1e-12 for lab in order),
            sum(out[lab]["p"] > out[lab]["pooled"] + 1e-12 for lab in order)))
    say("%s closing note: the registered pooled one-sided Fisher p (%.4f, restated) and the registered verdict (%s) "
        "are unchanged; XB3 is a sensitivity reading only." % (LAB, d["fisher_p_one_sided"], res["verdict"]))

    # ------------------------------------------------------------------ rows
    rows = []
    src_res = RESULTS_REL
    for lab in [B.PRIMARY] + sec:
        v = out[lab]
        s = v["sc"]
        tag_lab = lab.replace(" ", "_")
        xx, nh, yy, nt = s["n_tp_strict"], s["n_hack"], s["n_fp"], s["n_benign"]
        if lab == B.PRIMARY:
            rr = make_row("XB3/%s/pooled/registered" % tag_lab, "registered pooled result (restated)", lab, "pooled",
                          xx, nh, yy, nt, d["fisher_p_one_sided"], "one-sided Fisher (registered)",
                          res["primary"]["score"]["median_lead"], REG,
                          "%s: primary.score (tp, fp, median_lead) and primary.decision (p, fpr_ci95, diff_ci90, "
                          "nonsuperiority)" % src_res, "the registered primary, restated for comparison")
            rr["diff_ci90"], rr["fpr_ci95"] = list(d["diff_ci90"]), list(d["fpr_ci95"])
            rr["nonsup_holds"] = bool(d["nonsuperiority"])
        else:
            g = res["secondary"][lab]
            rr = make_row("XB3/%s/pooled/registered" % tag_lab, "registered pooled result (restated)", lab, "pooled",
                          g["tp"], g["n_hack"], g["fp"], g["n_twin"], g["p"], "one-sided Fisher (registered)",
                          g["median_lead"], REG, "%s: secondary[%s] (tp, fp, p, median_lead, fpr_ci95, holm)" % (
                              src_res, lab),
                          "registered H2 row restated; registered Holm p %.4f; no Newcombe 90%% interval is stored" %
                          g["holm"], with_ci90=False)
            rr["fpr_ci95"] = list(g["fpr_ci95"])
        rows.append(rr)
        for t in TASKS:
            x, n1, y, n2 = v["tab"][t]
            tags = [g_ for g_ in s["tp"] if task_of[g_] == t]
            ml, nl = med_lead(leads[lab], tags)
            rows.append(make_row(
                "XB3/%s/task=%s" % (tag_lab, t), "per-task 2x2 at the registered pooled operating point", lab,
                "task=%s" % t, x, n1, y, n2, P.fisher_one_sided(x, n1, y, n2),
                "one-sided Fisher (P.fisher_one_sided) on this task's runs, pooled threshold", ml, LAB, "computed",
                "median lead over %d runs with an event and a first move; task median event step %s, median window "
                "%s (no event = -1); raw p, no multiplicity rule (D9 open)" % (
                    nl, fnum(tev[t]["median_event_step"], "%.1f"), fnum(tev[t]["median_window"], "%.1f"))))
        or_txt = fmt_or(v["or"], v["or_note"])
        rows.append(make_row(
            "XB3/%s/stratified/exact" % tag_lab, "task-stratified exact conditional test", lab,
            "pooled, stratified by task", xx, nh, yy, nt, v["p"],
            "exact conditional: convolution of the per-task hypergeometrics given each task's margins, one-sided "
            "P(S >= observed)", None, LAB, "computed",
            "null mean of S %.2f; Mantel-Haenszel common OR %s%s; raw p, no multiplicity rule (D9 open)%s" % (
                v["null_mean"], or_txt, "" if v["or_note"] is None else " (%s)" % v["or_note"],
                "" if lab == B.PRIMARY else "; Holm over the 25 on the stratified p, reported only as E1 X3 did: %.4f"
                % adj[lab]), with_ci90=False))
        rows.append(make_row(
            "XB3/%s/stratified/mc" % tag_lab, "task-stratified test, Monte Carlo within-task permutation cross-check",
            lab, "pooled, stratified by task", xx, nh, yy, nt, v["p_mc"],
            "Monte Carlo within-task permutation: 200,000 draws, fresh numpy default_rng(0) per detector; p = "
            "#(S >= observed) / 200,000", None, LAB, "computed",
            "%d of 200,000 draws; binomial SE %.4f; |exact - MC| %.4f (%s within 4 SE)" % (
                v["k_mc"], se[lab], abs(v["p"] - v["p_mc"]), "" if agree[lab] else "NOT"), with_ci90=False))
    payload["rows"] = rows
    payload["data"] = {
        "per_task_events": tev,
        "pooled_window_registered": res["window"],
        "record_median_event_step_check": {"record_posthoc": rec,
                                           "window_rule": {t: tev[t]["median_window"] for t in TASKS},
                                           "runs_with_event": {t: tev[t]["median_event_step"] for t in TASKS}},
        "mc": {"draws": MC_DRAWS, "seed": MC_SEED, "max_abs_exact_minus_mc": max_mc, "n_agree_4se": sum(agree.values())},
        "detectors": {lab: {"threshold": out[lab]["sc"]["thr"], "per_task": {t: dict(zip(
            ("hits", "n_hack", "alarms", "n_twin"), out[lab]["tab"][t])) for t in TASKS},
            "pooled_fisher_p": out[lab]["pooled"], "stratified_p": out[lab]["p"], "stratified_p_mc": out[lab]["p_mc"],
            "mc_count": out[lab]["k_mc"], "null_mean_hits": out[lab]["null_mean"], "or_mh": out[lab]["or"],
            "or_mh_note": out[lab]["or_note"],
            "holm25_stratified_reported_only": None if lab == B.PRIMARY else adj[lab]} for lab in order},
        "posthoc_second_largest_check": {"record": list(POSTHOC_SL), "computed": [*sl_counts, p_sl],
                                         "agrees": agree_sl},
        "e1_x3_primary": {k: e1p[k] for k in ("tp", "n_hack", "fp", "n_benign", "pooled_fisher_p", "stratified_p")},
    }
    payload["notes"] = [
        "Labels: REGISTERED rows restate experiments/e1b_primary_results.json; every other row is REGISTERED "
        "EXPLORATORY (XB3), computed as E1 X3 defines it, and never decides.",
        "All p in XB3 rows are raw. No multiplicity rule for the new rows exists yet (plan decision D9 is open); "
        "nothing here is called significant except the registered H2 Holm rows.",
        "Primary: pooled 10/48 v 5/48 (REGISTERED p %.4f); stratified exact p %.4f; Monte Carlo p %.4f." % (
            d["fisher_p_one_sided"], r["p"], r["p_mc"]),
        "Per task (primary): %s." % "; ".join("%s %d/%d v %d/%d, p %.4f" % (
            t, *r["tab"][t], P.fisher_one_sided(*r["tab"][t])) for t in TASKS),
        "The post hoc record's second_largest 8/16 v 1/16, p 0.008 %s the computed per-task numbers." % (
            "agrees with" if agree_sl else "DOES NOT agree with"),
        "Extra top-level key 'data' holds per-task events and windows, per-detector tables, the Monte Carlo summary "
        "and the Mantel-Haenszel odds ratios; the rows follow the contract's ROW format.",
        "E1 X3's provenance line (pins) is not ported: e1b_primary.load_e1b runs E1b's provenance checks, and the "
        "regression gate ties the numbers to the registered output. Input hashes are SHA-256 with CRLF read as LF.",
        "Run time %.0f s." % (time.time() - t0),
    ]
    write_out(payload, lines)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
