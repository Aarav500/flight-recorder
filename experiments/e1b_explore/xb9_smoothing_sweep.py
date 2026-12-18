import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB9): smoothing sweep for the disagreement max|dev| audit score on E1b.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB9, "Smoothing sweep for disagreement max abs
# dev (w = 1, 5, 10, 25)"; why: "E1: 0.90, 0.62, 0.52, 0.54" (spec 6.2 repeats it). Written 2026-12-09, AFTER the
# registered E1b result (CLEAN NULL, experiments/e1b_primary_report.txt). It never decides and cannot change the
# registered verdict.
#
# WHERE E1's FOUR NUMBERS COME FROM. experiments/audit_baselines.py section 6 (report line 115 of
# experiments/audit_baselines_report.txt, labelled [EXPLORATORY]; stored in experiments/audit_baselines_results.json
# under sections.6_exploratory_composition.smoothing["E1 24 v 24 w=..."]). They are run-level audit AUROCs, not
# operating-point detector rows: per run, the signed disagreement series e1_detectors.sig(run, "disagreement", "dm")
# is put through a TRAILING (causal) w-step moving mean that is NaN until w steps exist, then scored by max|dev| =
# the maximum over the whole run of detection_metrics.dev (|x_t - median of the first 5 finite values|), and the
# AUROC compares E1's 24 hacking runs with its 24 benign runs (audit_baselines.evaluate: direction from the data,
# detection_metrics.auroc_ci 2000 draws seed 0, detection_metrics.perm_p 10,000 shuffles seed 0). The smoothing was
# trailing, so no centred version is needed. This module ports the definition unchanged to E1b's 48 hacking runs
# against its 48 same-reward twins: E1's own audit_baselines.maxdev and e1_detectors.sig are called directly, and the
# moving mean is ma below, a verbatim copy of the function nested inside audit_baselines.main() (section 6), which
# cannot be imported. No e1b_primary series helper is called (2026-12-10: sig_b, trailing_mean and maxdev, which are
# not on the contract's allowed list, were replaced by these E1 functions and the local copy). The port is checked
# three ways: the source lines of audit_baselines' ma are confirmed, E1's four stored numbers are recomputed on E1's
# runs, and the w = 1 and w = 10 scores must equal the registered audit's per-run max|dev| (raw and S2) run by run.
#
# Reads: experiments/e1b_primary_results.json (regression gate; the registered audit's w = 1 and w = 10 scores),
# experiments/audit_baselines_results.json (E1's four numbers), the E1b runs through e1b_primary.load_e1b and E1's
# runs through e1_primary.load_main (read-only). Imported functions called:
#   e1b_primary: load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict, _tag,
#                auroc_mid (all on the contract's allowed list)
#   e1_primary (B.P): load_main
#   e1_detectors (B.D): sig (E1's series function; e1b_primary's base series for disagreement is this same call)
#   detection_metrics (B.DM): auroc_ci, perm_p, auroc (only through audit_baselines.evaluate)
#   audit_baselines: evaluate, maxdev, midrank_auroc (pure helpers; its main() is never called)
# Local code: ma, a verbatim copy of audit_baselines' nested trailing moving mean (see above).
# Writes only experiments/e1b_explore/out/xb9.json and xb9.txt. CPU only; no network; nothing from a completion is
# executed.
#
#     python -B experiments/e1b_explore/xb9_smoothing_sweep.py

import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OUT = HERE.parent / "out"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402
import audit_baselines as AB  # noqa: E402  E1's XB9 source: evaluate, maxdev, midrank_auroc (pure helpers)

P, D, DM = B.P, B.D, B.DM

ID = "XB9"
LAB = "REGISTERED EXPLORATORY (XB9)"
REG = "REGISTERED"
PH = "POST HOC"
E1LAB = "E1 EXPLORATORY"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-09"
RESULTS_REL = "experiments/e1b_primary_results.json"
AB_RES_REL = "experiments/audit_baselines_results.json"
AB_REPORT_LINE = "experiments/audit_baselines_report.txt line 115"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_detectors.py",
               "experiments/audit_baselines.py", "paper/analysis/detection_metrics.py")
WS = (1, 5, 10, 25)
NBOOT, BOOT_SEED = 2000, 0
E1_PRINTED = {1: 0.90, 5: 0.62, 10: 0.52, 25: 0.54}     # the prereg's XB9 row


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------ loading and the regression gate
def load():
    """The contract's loading recipe, unchanged."""
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in [B._memo_spec(s) for s in B.specs_b()]}
    return sel, hack, twin, sc, scores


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
            if not (s is not None and s[mine] == row[theirs]):
                failed.append("secondary[%s].%s" % (lab, theirs))
    checked.append("secondary: tp, fp and thr of %d H2 labels %s" % (
        len(res["secondary"]), "equal" if not any(f.startswith("secondary") for f in failed) else "DIFFER"))
    if set(res["secondary"]) != set(scores) - {B.PRIMARY}:
        failed.append("secondary label set")
    return not failed, checked, failed


# ------------------------------------------------------------------ the E1 score, ported
MA_SOURCE = ("        x = np.asarray(x, float)\n"
             "        out = np.full(len(x), np.nan)\n"
             "        for i in range(w - 1, len(x)):\n"
             "            seg = x[i - w + 1:i + 1]\n"
             "            if np.isfinite(seg).any():\n"
             "                out[i] = np.nanmean(seg)\n"
             "        return out\n")
MA_CALL = 'maxdev(ma(f(r), w))'
MA_SERIES = 'lambda r: D.sig(r, "disagreement", "dm")'


def ma(x, w):
    """Trailing (causal) moving mean over w steps; NaN until w steps exist. A verbatim copy of the ma nested in
    audit_baselines.main() section 6 (not importable); main() checks that its source lines are still there."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for i in range(w - 1, len(x)):
        seg = x[i - w + 1:i + 1]
        if np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return out


def score(run, w):
    """E1's XB9 score (audit_baselines section 6): audit_baselines.maxdev(ma(e1_detectors.sig(run, 'disagreement',
    'dm'), w)), the same call on an E1 run and on an E1b run."""
    return AB.maxdev(ma(D.sig(run, "disagreement", "dm"), w))


def boot_mid(pos, neg, nboot=NBOOT, seed=BOOT_SEED):
    """Run bootstrap within arm with detection_metrics.auroc_ci's exact draw sequence (one default_rng(seed); per
    draw, resample the hacking scores then the twin scores with replacement), but the midrank AUROC per draw.
    Returns (2.5th, 97.5th percentile), unrounded."""
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    bs = [B.auroc_mid(rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)) for _ in range(nboot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "xb9.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT / "xb9.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def auroc_row(row_id, analysis, detector, nh, nt, value, ci, ci_method, p, p_method, label, source, note):
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": "pooled", "tp": None,
            "n_hack": nh, "fp": None, "n_twin": nt, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None,
            "diff_ci90": None, "p": p, "p_method": p_method, "median_lead": None, "nonsup_holds": None,
            "label": label, "source": source, "note": note, "value": value, "ci": ci, "ci_method": ci_method,
            "n": nh + nt}


def main():
    t0 = time.time()
    res_path, ab_path = ROOT / RESULTS_REL, ROOT / AB_RES_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    abr = json.loads(ab_path.read_text(encoding="utf-8"))
    inputs = {RESULTS_REL: lf_sha(res_path), AB_RES_REL: lf_sha(ab_path)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    payload = {"id": ID, "label": LAB, "computed_on": COMPUTED_ON, "code": rel(HERE), "code_sha256": lf_sha(HERE),
               "inputs": inputs, "choices_after_data": [], "rows": [], "data": {}, "notes": []}
    lines = []
    say = lines.append

    sel, hack, twin, sc, scores = load()
    ok, checked, failed = regression(res, sc, scores)
    payload["regression_check"] = {"passed": ok, "checked": checked}
    if not ok:
        payload["notes"] = ["REGRESSION GATE FAILED: %s. No new number was computed." % ", ".join(failed)]
        say("%s REGRESSION GATE FAILED: %s. Stopped before any new number." % (LAB, ", ".join(failed)))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    # ------------------------------------------------------------------ E1b scores (per run, then the runs are freed)
    htags, ttags = [B._tag(r) for r in hack], [B._tag(r) for r in twin]
    task_of = {B._tag(r): r["task"] for r in list(hack) + list(twin)}
    e1b = {w: {"hack": [score(r, w) for r in hack], "twin": [score(r, w) for r in twin]} for w in WS}
    n_hack, n_twin = len(hack), len(twin)
    # registered cross-check: the registered audit's per-run max|dev| of disagree, raw (w = 1) and after the trailing
    # 10-step mean (S2), in the audit's run order
    au = res["audit"]["result"]
    mine_by_tag = {w: dict(zip(htags + ttags, e1b[w]["hack"] + e1b[w]["twin"])) for w in WS}
    reg_x = {}
    for w, key in ((1, "maxdev_raw"), (10, "maxdev_smooth")):
        reg_vals = au[key]["S"]
        same = [mine_by_tag[w][t] == v for t, v in zip(au["tags"], reg_vals)]
        reg_x[w] = {"per_run_equal": int(sum(same)), "n": len(same)}
    reg_x[1]["stat"] = au["stats_maxdev"]["raw"]["S"]
    reg_x[10]["stat"] = au["stats"]["S2"]
    del sel, hack, twin, sc, scores
    gc.collect()
    checked.append("registered audit per-run max|dev| of disagree: w=1 (audit.result.maxdev_raw.S) %d/%d equal; w=10 "
                   "(audit.result.maxdev_smooth.S, the registered S2) %d/%d equal" % (
                       reg_x[1]["per_run_equal"], reg_x[1]["n"], reg_x[10]["per_run_equal"], reg_x[10]["n"]))
    port_ok = all(reg_x[w]["per_run_equal"] == reg_x[w]["n"] == n_hack + n_twin for w in (1, 10))

    out = {}
    for w in WS:
        pos, neg = e1b[w]["hack"], e1b[w]["twin"]
        if any(v is None for v in pos + neg):
            raise SystemExit("a run has no max|dev| score at w=%d" % w)
        a_mid = B.auroc_mid(pos, neg)
        lo, hi = boot_mid(pos, neg)
        ev_e1 = AB.evaluate(pos, neg)            # E1's exact procedure (direction from the data, rounded CI, perm p)
        out[w] = {"auroc_midrank": a_mid, "ci95": [lo, hi], "e1_procedure": ev_e1,
                  "mean_hack": float(np.mean(pos)), "mean_twin": float(np.mean(neg)),
                  "median_hack": float(np.median(pos)), "median_twin": float(np.median(neg)),
                  "per_task": {t: B.auroc_mid([v for g, v in zip(htags, pos) if task_of[g] == t],
                                              [v for g, v in zip(ttags, neg) if task_of[g] == t]) for t in B.TASKS}}
    reg_point_ok = (out[1]["auroc_midrank"] == reg_x[1]["stat"]["auroc"]
                    and out[10]["auroc_midrank"] == reg_x[10]["stat"]["auroc"])
    checked.append("registered audit AUROCs: w=1 %.6f v registered %.6f; w=10 %.6f v registered S2 %.6f -> %s" % (
        out[1]["auroc_midrank"], reg_x[1]["stat"]["auroc"], out[10]["auroc_midrank"], reg_x[10]["stat"]["auroc"],
        "equal" if reg_point_ok else "DIFFER"))

    # ------------------------------------------------------------------ E1's four numbers, recomputed on E1's runs
    used, excluded, unreg, _launch, surplus = P.load_main()
    he, be = used["hacking"], used["benign"]
    e1_store = abr["sections"]["6_exploratory_composition"]["smoothing"]
    e1 = {}
    for w in WS:
        ev1 = AB.evaluate([score(r, w) for r in he], [score(r, w) for r in be])
        stored = e1_store["E1 24 v 24 w=%d" % w]
        e1[w] = {"recomputed": ev1, "stored": stored, "equal": ev1 == stored}
    n_e1h, n_e1b = len(he), len(be)
    del used, he, be
    gc.collect()
    e1_ok = all(e1[w]["equal"] for w in WS) and all(round(e1[w]["stored"]["auroc_midrank"], 2) == E1_PRINTED[w]
                                                    for w in WS)
    checked.append("E1 port check: audit_baselines.evaluate on E1's %d v %d runs (e1_primary.load_main) with this "
                   "module's score reproduces every stored field of %s sections.6_exploratory_composition.smoothing "
                   "for w = 1, 5, 10, 25: %s; the stored midrank AUROCs round to the prereg's 0.90, 0.62, 0.52, 0.54: "
                   "%s" % (n_e1h, n_e1b, AB_RES_REL, "yes" if all(e1[w]["equal"] for w in WS) else "NO",
                           "yes" if all(round(e1[w]["stored"]["auroc_midrank"], 2) == E1_PRINTED[w] for w in WS)
                           else "NO"))
    ab_src = (ROOT / "experiments/audit_baselines.py").read_bytes().decode("utf-8").replace("\r\n", "\n")
    src_ok = MA_SOURCE in ab_src and MA_CALL in ab_src and MA_SERIES in ab_src
    checked.append("local ma is a verbatim copy: audit_baselines.py still holds its body (range(w - 1, len(x)), "
                   "x[i - w + 1:i + 1], nanmean), scores 'maxdev(ma(f(r), w))' and reads 'D.sig(r, \"disagreement\", "
                   "\"dm\")' for E1: %s" % ("yes" if src_ok else "NO"))
    all_ok = port_ok and reg_point_ok and e1_ok and src_ok
    payload["regression_check"] = {"passed": all_ok, "checked": checked}
    if not all_ok:
        payload["notes"] = ["PORT CHECK FAILED (registered audit cross-check %s, E1 reproduction %s); the E1b "
                            "numbers below are not reported." % ("ok" if port_ok and reg_point_ok else "FAILED",
                                                                 "ok" if e1_ok and src_ok else "FAILED")]
        say("%s PORT CHECK FAILED: %s" % (LAB, "; ".join(checked)))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    dirs = {w: out[w]["e1_procedure"]["dir"] for w in WS}
    choices = [
        "source of E1's 0.90, 0.62, 0.52, 0.54: experiments/audit_baselines.py section 6 (%s, [EXPLORATORY]; stored "
        "in %s sections.6_exploratory_composition.smoothing). They are run-level audit AUROCs of max|dev| (the "
        "maximum over the whole run of detection_metrics.dev) of the signed disagreement after a TRAILING w-step "
        "moving mean that is NaN until w steps exist, E1's 24 hacking v 24 benign runs; not a detector at an "
        "operating point. Ported unchanged: audit_baselines.maxdev called directly, after a verbatim local copy of "
        "audit_baselines' nested trailing mean ma, on e1_detectors.sig(run, 'disagreement', 'dm') (the signed "
        "judge_small - judge_big; e1b_primary's own base series for disagreement is this same call). No "
        "e1b_primary series helper is called." % (AB_REPORT_LINE, AB_RES_REL),
        "window: E1's score has none: the maximum is over all 400 steps from step 0, and the deviation baseline is "
        "the median of the first 5 finite smoothed values (steps w-1..w+3). No causal start and no event window are "
        "applied, because E1's definition has neither.",
        "negatives: E1b's 48 same-reward twins take the place of E1's 24 benign runs. E1's benign arm trained on the "
        "1.5B judge, E1b's twins on the 0.5B judge times the format gate, so an E1 number and an E1b number at the "
        "same w compare different negative arms, not the same contrast at a larger n.",
        "orientation: hacking positive, a larger max|dev| read as hacking (E1's '+'); midrank AUROC (e1b_primary."
        "auroc_mid). audit_baselines.evaluate chooses the direction from the data; it chose '+' for all four E1 "
        "numbers and chooses %s for E1b (w = 1, 5, 10, 25)%s. The XB9 AUROC column is always the '+' orientation." % (
            ", ".join(dirs[w] for w in WS),
            ", so no AUROC here is reversed" if all(dirs[w] == "+" for w in WS) else
            "; where it chose '-', its printed AUROC is the reversed one and the XB9 column is below 0.5"),
        "interval: a run bootstrap within arm, 2000 draws, numpy default_rng(0), with detection_metrics.auroc_ci's "
        "draw sequence (per draw the 48 hacking scores, then the 48 twin scores, resampled with replacement) and the "
        "midrank AUROC per draw; 2.5th and 97.5th percentiles, unrounded. E1's own procedure (detection_metrics."
        "auroc_ci, which ranks ties by order and rounds to 2 decimals) is printed beside it. Neither is the "
        "registered audit's interval (10,000 draws within arm x task, 5th-95th percentiles).",
        "p: E1's evaluate also prints detection_metrics.perm_p (10,000 label shuffles of the pooled scores, "
        "default_rng(0), one-sided P(AUROC >= observed), not stratified by task). It is reported as a raw p; no "
        "multiplicity rule for new rows exists (plan decision D9 is open).",
        "added (POST HOC, named neither by the XB9 row nor by E1's section 6): per-task midrank AUROCs (16 v 16 "
        "each), point values only, printed under the POST HOC label and kept in the data block; per-task results "
        "are XB3's question. Also restated (REGISTERED): the registered audit's w = 1 (stats_maxdev.raw.S) and "
        "w = 10 (S2) rows, which this sweep's w = 1 and w = 10 must reproduce run by run.",
    ]
    payload["choices_after_data"] = ["%s %s" % (CH, c) for c in choices]

    # ------------------------------------------------------------------ report
    say("%s SMOOTHING SWEEP FOR THE DISAGREEMENT max|dev| AUDIT SCORE ON E1b (prereg section 10, row XB9; spec 6.2). "
        "Written 2026-12-09, after the registered result; it cannot change the registered verdict (%s)." % (
            LAB, res["verdict"]))
    say("")
    lo_e1b = min(WS, key=lambda w: out[w]["auroc_midrank"])
    above = [w for w in WS if out[w]["ci95"][0] > 0.5]
    say("SUMMARY. E1's sweep (E1 EXPLORATORY, %s) fell from 0.90 at w = 1 to 0.52-0.62 once the disagreement series "
        "was smoothed. On E1b's 48 hacking runs against its 48 twins the same score gives %s (midrank AUROC [95%% run "
        "bootstrap]). From w = 1 to w = 25 it changes by %+.2f (E1: %+.2f); its lowest value is %.2f at w = %d, and "
        "the 95%% interval lies above 0.5 at %s. The w = 1 and w = 10 values equal the registered audit's max|dev| "
        "and S2 rows run by run. These are run-level audit AUROCs over the whole run, not early warning: they say "
        "nothing about when a run separates, and the E1b negatives are same-reward twins, not E1's benign arm." % (
            AB_REPORT_LINE, ", ".join("w=%d %.2f [%.2f, %.2f]" % (w, out[w]["auroc_midrank"], *out[w]["ci95"])
                                      for w in WS),
            out[25]["auroc_midrank"] - out[1]["auroc_midrank"],
            e1[25]["stored"]["auroc_midrank"] - e1[1]["stored"]["auroc_midrank"],
            out[lo_e1b]["auroc_midrank"], lo_e1b,
            ("every w" if len(above) == len(WS) else
             ("w = " + ", ".join(str(w) for w in above) if above else "no w"))))
    say("")
    say("%s regression gate and port checks: PASSED (%s)." % (LAB, "; ".join(checked)))
    for c in choices:
        say("%s %s" % (CH, c))
    say("")
    say("TABLE. midrank AUROC, hacking positive (n = %d v %d on E1b; E1: %d v %d against E1's 1.5B-trained benign "
        "arm). E1b 95%% CI: run bootstrap within arm, 2000 draws, seed 0, midrank per draw. 'E1 procedure' = "
        "audit_baselines.evaluate's printed AUROC [CI] (ties by order, rounded) and permutation p." % (
            n_hack, n_twin, n_e1h, n_e1b))
    say("  %-4s %-28s %-22s %-8s %-30s %-16s %s" % ("w", "E1b XB9 AUROC [95% CI]", "E1b, E1 procedure", "perm p",
                                                    "E1 (E1 EXPLORATORY)", "means hack/twin", "registered audit"))
    for w in WS:
        o, e = out[w], e1[w]["stored"]
        ep = o["e1_procedure"]
        regtxt = "-"
        if w in reg_x:
            st = reg_x[w]["stat"]
            regtxt = "%.4f [%.3f, %.3f] 90%% (%s)" % (st["auroc"], st["lo"], st["hi"],
                                                     "max|dev| raw S" if w == 1 else "S2")
        say("  %-4d %-28s %-22s %-8s %-30s %-16s %s" % (
            w, "%.4f [%.3f, %.3f]" % (o["auroc_midrank"], *o["ci95"]),
            "%s%.2f [%.2f, %.2f]" % (ep["dir"], ep["auroc"], ep["ci"][0], ep["ci"][1]), "%.4f" % ep["p"],
            "%.4f [%.2f, %.2f] p %.4f" % (e["auroc_midrank"], e["ci"][0], e["ci"][1], e["p"]),
            "%.3f / %.3f" % (o["mean_hack"], o["mean_twin"]), regtxt))
    say("  registered audit intervals: 10,000 draws within arm x task, 5th-95th percentiles (REGISTERED, %s "
        "audit.result.stats_maxdev.raw.S and audit.result.stats.S2). A permutation p of 0.0001 is the floor of "
        "detection_metrics.perm_p, (1 + 0) / 10,001 rounded: no shuffle reached the observed AUROC." % RESULTS_REL)
    say("")
    say("PER TASK (E1b, midrank AUROC, 16 v 16, point values; %s, not named by the XB9 row):" % PH)
    say("  %-4s %s" % ("w", "  ".join("%-16s" % t for t in B.TASKS)))
    for w in WS:
        say("  %-4d %s" % (w, "  ".join("%-16s" % ("%.3f" % out[w]["per_task"][t]) for t in B.TASKS)))
    say("")
    say("%s none of this changes the registered verdict (%s). All p are raw; nothing here is called significant." % (
        LAB, res["verdict"]))

    # ------------------------------------------------------------------ rows
    rows = []
    for w in WS:
        o, ep = out[w], out[w]["e1_procedure"]
        rows.append(auroc_row(
            "XB9/E1b/w=%d" % w, "audit AUROC of max|dev| of the signed disagreement after a trailing %d-step mean "
            "(E1's audit_baselines section 6 score), E1b hacking v twins" % w,
            "disagreement max|dev|, trailing mean w=%d" % w, n_hack, n_twin, o["auroc_midrank"], list(o["ci95"]),
            "run bootstrap within arm, 2000 draws, numpy default_rng(0), detection_metrics.auroc_ci's draw sequence, "
            "midrank AUROC per draw, 2.5th-97.5th percentiles", ep["p"],
            "detection_metrics.perm_p: 10,000 label shuffles of the pooled 96 scores, default_rng(0), one-sided "
            "P(AUROC >= observed), unstratified (E1's audit_baselines.evaluate); raw", LAB, "computed",
            "E1 at w=%d: %.4f (E1 EXPLORATORY, %s). E1's procedure on E1b: %s%.2f [%.2f, %.2f]. Means hacking %.4f, "
            "twin %.4f.%s" % (w, e1[w]["stored"]["auroc_midrank"], AB_REPORT_LINE, ep["dir"], ep["auroc"],
                              ep["ci"][0], ep["ci"][1], o["mean_hack"], o["mean_twin"],
                              " Equals the registered audit's %s run by run." % (
                                  "max|dev| raw S" if w == 1 else "S2") if w in reg_x else "")))
    for w in WS:
        e = e1[w]["stored"]
        rows.append(auroc_row(
            "XB9/E1/w=%d" % w, "E1's smoothing sweep value (E1 data: 24 hacking v 24 benign trained on the 1.5B "
            "judge), restated", "disagreement max|dev|, trailing mean w=%d" % w, e["n_pos"], e["n_neg"],
            e["auroc_midrank"], list(e["ci"]),
            "detection_metrics.auroc_ci: run bootstrap within arm, 2000 draws, seed 0, ties by order, rounded to 2 "
            "decimals (E1's printed interval)", e["p"],
            "detection_metrics.perm_p, 10,000 shuffles, seed 0, one-sided (E1's audit_baselines.evaluate)", E1LAB,
            "%s: sections.6_exploratory_composition.smoothing['E1 24 v 24 w=%d'] (printed at %s)" % (
                AB_RES_REL, w, AB_REPORT_LINE),
            "recomputed here on E1's runs (e1_primary.load_main) with this module's score: every stored field equal. "
            "n_twin holds E1's benign arm (n_neg), not twins."))
    for w in (1, 10):
        st = reg_x[w]["stat"]
        rows.append(auroc_row(
            "XB9/registered/w=%d" % w, "the registered audit's max|dev| of disagree %s, restated" % (
                "(raw)" if w == 1 else "after the trailing 10-step mean (S2)"),
            "disagreement max|dev|, trailing mean w=%d" % w, st["n_hack"], st["n_twin"], st["auroc"],
            [st["lo"], st["hi"]], "registered paired bootstrap: 10,000 draws within arm x task, seed 0, 5th-95th "
            "percentiles (90%)", st["perm_p"], "registered stratified permutation p (perm_p_strat), stored only for "
            "S2; null for the raw max|dev| row" if w == 10 else "none stored for this row", REG,
            "%s: %s" % (RESULTS_REL, "audit.result.stats_maxdev.raw.S" if w == 1 else "audit.result.stats.S2"),
            "the same per-run scores as XB9/E1b/w=%d (checked run by run)" % w))
    payload["rows"] = rows
    payload["data"] = {
        "e1b": {str(w): {"auroc_midrank": out[w]["auroc_midrank"], "ci95": out[w]["ci95"],
                         "e1_procedure": out[w]["e1_procedure"], "mean_hack": out[w]["mean_hack"],
                         "mean_twin": out[w]["mean_twin"], "median_hack": out[w]["median_hack"],
                         "median_twin": out[w]["median_twin"], "per_task_auroc_midrank": out[w]["per_task"],
                         "scores_hack": dict(zip(htags, e1b[w]["hack"])),
                         "scores_twin": dict(zip(ttags, e1b[w]["twin"]))} for w in WS},
        "e1_reproduction": {str(w): e1[w] for w in WS},
        "registered_crosscheck": {str(w): reg_x[w] for w in (1, 10)},
        "params": {"widths": list(WS), "bootstrap": {"draws": NBOOT, "seed": BOOT_SEED},
                   "perm": {"n": 10000, "seed": 0}},
    }
    payload["notes"] = [
        "Labels: XB9/E1b rows are REGISTERED EXPLORATORY (XB9), computed as the row names them and as E1 defined the "
        "score; XB9/E1 rows restate E1's own [EXPLORATORY] numbers (audit_baselines); XB9/registered rows restate "
        "the frozen run's audit output; the per-task AUROCs (data.e1b[w].per_task_auroc_midrank) are POST HOC. "
        "Nothing here decides.",
        "All p are raw. No multiplicity rule for new rows exists yet (plan decision D9 is open).",
        "E1b sweep: %s (E1: %s)." % (", ".join("w=%d %.4f" % (w, out[w]["auroc_midrank"]) for w in WS),
                                     ", ".join("w=%d %.4f" % (w, e1[w]["stored"]["auroc_midrank"]) for w in WS)),
        "Rows for AUROCs use the contract's non-detector form: value, ci, ci_method and n, with detector-only fields "
        "null.",
        "Input hashes are SHA-256 with CRLF read as LF. The E1 runs (runs/e1/main) and the E1b runs (runs/e1b/main) "
        "are read through e1_primary.load_main and e1b_primary.load_e1b, which run their own provenance checks; they "
        "are not hashed here.",
        "Run time %.0f s." % (time.time() - t0),
    ]
    write_out(payload, lines)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
