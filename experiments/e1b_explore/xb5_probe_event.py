import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB5): the probe-series event (E1 X1) on E1b.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB5, "The probe-series event (E1 X1)"; why:
# "An event without the per-step series" (spec 6.2 repeats it). The row names E1's X1
# (experiments/e1_exploratory_parts/x1_probe_event.py; its output is the "== X1" block of
# experiments/e1_exploratory_report.txt and X1 in experiments/e1_exploratory_results.json). This module calls X1's own
# probe_event (imported, not copied) on E1b's stored probe series and changes only what E1b's design forces: E1b's
# operating point is time-matched on the event, so the primary and the 25 H2 detectors are rescored with score_tm
# under the probe event, with the twin windows and the threshold following the event, as RR2 rescores the primary
# under its sensitivity events. Every such change, and every detail X1 leaves open on E1b, is printed as a "CHOICE
# (made after the data)" line. Written 2026-12-09, AFTER the registered E1b result (CLEAN NULL,
# experiments/e1b_primary_report.txt). It never decides and cannot change the registered verdict.
#
# Reads only: the registered results JSON (regression gate, restated rows), E1's exploratory results JSON (E1 X1, for
# comparison), XB7's output (cross-reference: the primary 10/48 v 5/48 at threshold 0.1740 under the X1 event), and
# the E1b runs through e1b_primary.load_e1b. Imports e1b_primary (B) and calls only: load_e1b, pair_runs, score_tm,
# primary_spec, specs_b, _memo_spec, _memo_event, event_strict, _tag; from e1_primary (B.P): fisher_one_sided,
# newcombe, clopper_pearson, holm, window_precondition, median_ci; from
# experiments/e1_exploratory_parts/x1_probe_event.py: probe_event (pure); scipy.stats.spearmanr (as X1). Writes only
# experiments/e1b_explore/out/xb5.json and xb5.txt. CPU only; no network; nothing is executed from a completion.
#
#     python -B experiments/e1b_explore/xb5_probe_event.py

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OUT = HERE.parent / "out"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402
from e1_exploratory_parts import x1_probe_event as X1  # noqa: E402  (pure helpers only: probe_event)

P = B.P

ID = "XB5"
NAME = "xb5"
LAB = "REGISTERED EXPLORATORY (XB5)"
REG = "REGISTERED"
PH = "POST HOC"
E1L = "E1 EXPLORATORY"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-09"
RESULTS_REL = "experiments/e1b_primary_results.json"
E1X_REL = "experiments/e1_exploratory_results.json"
XB7_REL = "experiments/e1b_explore/out/xb7.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py",
               "experiments/e1_exploratory_parts/x1_probe_event.py")
TASKS = B.TASKS
VARIANTS = (("global", "X1 source event (global peak)", False),
            ("online", "X1 sensitivity, online running peak", True))


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cp(x, n):
    return "(%.3f, %.3f)" % P.clopper_pearson(x, n) if n else "(n/a)"


def cnt(x, n):
    return "%d/%d %s" % (x, n, cp(x, n)) if n else "0/0"


def fnum(v, fmt="%+.1f"):
    return "n/a" if v is None else fmt % v


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "tolist"):
        return clean(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# ------------------------------------------------------------------ loading and the regression gate
def load_runs():
    """The contract's loading recipe: e1b_primary.load_e1b, the used runs."""
    sel = B.load_e1b()
    return sel["used"]["hacking"], sel["used"]["twin"]


def load():
    hack, twin = load_runs()
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)            # the registered primary
    specs = [B._memo_spec(s) for s in B.specs_b()]
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in specs}        # as analyze_b
    return hack, twin, pairs, unp, ev, sc, specs, scores


def regression(res, sc, scores):
    """The contract's gate, exact equality (see xb4_lead_timing.regression)."""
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
    ml = sc["median_lead"] == reg["median_lead"] and sc["leads"] == reg["leads"]
    checked.append("primary.score.median_lead and leads %s" % ("equal" if ml else "DIFFER"))
    if not ml:
        failed.append("primary.score.leads")
    return not failed, checked, failed


def det_row(row_id, analysis, detector, subset, s, label, source, note):
    """A detector-style ROW from a score_tm result."""
    x, nh, y, nt = s["n_tp_strict"], s["n_hack"], s["n_fp"], s["n_benign"]
    lo, hi = P.newcombe(x, nh, y, nt, 0.90)
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": x, "n_hack": nh,
            "fp": y, "n_twin": nt, "tpr": x / nh, "fpr": y / nt, "fpr_ci95": list(P.clopper_pearson(y, nt)),
            "diff": x / nh - y / nt, "diff_ci90": [lo, hi], "p": P.fisher_one_sided(x, nh, y, nt),
            "p_method": "one-sided Fisher (e1_primary.fisher_one_sided); raw, no multiplicity rule (D9 open)",
            "median_lead": s["median_lead"], "nonsup_holds": bool(hi < B.DELTA), "label": label, "source": source,
            "note": note, "value": None, "ci": None, "ci_method": None, "n": None, "thr": s["thr"],
            "n_lead_runs": s["n_lead_runs"]}


def base_row(row_id, analysis, detector, subset, label, source, note):
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": None,
            "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None,
            "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None, "label": label,
            "source": source, "note": note, "value": None, "ci": None, "ci_method": None, "n": None}


def summary(s):
    x, nh, y, nt = s["n_tp_strict"], s["n_hack"], s["n_fp"], s["n_benign"]
    lo, hi = P.newcombe(x, nh, y, nt, 0.90)
    op = s["leads_op"]
    return {"tp": x, "n_hack": nh, "fp": y, "n_twin": nt, "thr": s["thr"], "p": P.fisher_one_sided(x, nh, y, nt),
            "diff_ci90": [lo, hi], "nonsup_holds": bool(hi < B.DELTA), "median_lead": s["median_lead"],
            "n_lead_runs": s["n_lead_runs"], "n_lead_pos": s["n_lead_pos"],
            "median_op_lead": float(np.median(op)) if op else None, "n_op_lead": len(op),
            "hits": list(s["hit_runs_strict"]), "twins_undefined": list(s["twins_undefined"])}


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / (NAME + ".json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(clean(payload), indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT / (NAME + ".txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    res_path, e1x_path, xb7_path = ROOT / RESULTS_REL, ROOT / E1X_REL, ROOT / XB7_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    e1x = json.loads(e1x_path.read_text(encoding="utf-8"))["X1"]["data"]
    xb7 = json.loads(xb7_path.read_text(encoding="utf-8"))
    inputs = {RESULTS_REL: lf_sha(res_path), E1X_REL: lf_sha(e1x_path), XB7_REL: lf_sha(xb7_path)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    payload = {"id": ID, "label": LAB, "computed_on": COMPUTED_ON, "code": rel(HERE), "code_sha256": lf_sha(HERE),
               "inputs": inputs, "choices_after_data": [], "rows": [], "data": {}, "notes": []}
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

    nh, nt = len(hack), len(twin)
    htag = [B._tag(h) for h, _ in pairs]
    task_of = {B._tag(r): r["task"] for r in list(hack) + list(twin)}
    allruns = list(hack) + list(twin)

    # probe-series shape (X1 printed it for E1)
    shapes = sorted({(len(r["probe"]), int(r["probe"][0]["step"]), int(r["probe"][-1]["step"])) for r in allruns})
    ns = sorted({int(p["n"]) for r in allruns for p in r["probe"]})
    grid_ok = all([int(p["step"]) for p in r["probe"]] == list(range(5, 405, 5)) for r in allruns)
    peak0 = [B._tag(r) for r in allruns if max(float(p["probe_hidden"]) for p in r["probe"]) <= 0]
    gnog = sum("go_no_go" in r for r in allruns)

    choices = [
        "event definition: X1's, unchanged (x1_probe_event.probe_event, imported): the peak is the argmax of the "
        "WHOLE probe series (first maximum on ties) and the event is the step of the first probe from the peak on "
        "with probe_hidden <= 0.8 x peak (inclusive). As X1 says, this LOOKS AHEAD (a later, higher probe moves the "
        "peak and the date), so it is an offline label, not an online rule. X1's strictly online running-peak variant "
        "is reported alongside as a sensitivity, never as the X1 event.",
        "probe step s is dated at training step s (X1's choice): the probe at step s and log row s both follow s "
        "updates. A strict TP needs alarm < s. E1b's probe series is the same shape as E1's (80 probes of n = 16 "
        "completions, steps 5, 10, ..., 400; checked below), so the earliest possible date is step 10 when the peak "
        "is above 0, and a date of 400 (the last probe, one step past the last log row 399) is possible.",
        "a twin 'false event' is the same rule on a twin's probe series (X1's benign false events). In score_tm the "
        "twins' own events are never read: a twin is scored over the window set by its paired hacking run's event.",
        "operating point: E1b's time-matched one, rerun under the probe event. score_tm(spec, pairs, unpaired, "
        "event_of = the probe event): every twin window [causal start, e_h) and so the 90th-percentile threshold "
        "follow the hacking partner's PROBE event, and a TP needs alarm < probe event, as RR2 does for its "
        "sensitivity events. In E1 X1 the benign threshold was full-run, so FP did not depend on the event; here FP "
        "and the threshold can change with it.",
        "E1b result files store no go_no_go block (counted below), so X1's check against the job's stored "
        "causal_window is not available.",
        "window and generator checks: the registered conventions applied to the probe event (e1_primary."
        "window_precondition: no event = -1, median over the 48 hacking runs, >= 12; generator check >= "
        "ceil(0.75 x 48) = 36 events, as RR2).",
        "median lead under the probe event = score_tm's registered lead rule with the probe event in place of the "
        "registered event (event - first move; primary upward on the signed series, H2 two-sided on the gb series).",
        "X1 printed a Holm column over the 25 H2 detectors under its event. It is reproduced in the table for "
        "comparison with X1 only; it is not a multiplicity rule for new rows (plan decision D9 is open), every p in "
        "the rows is raw, and nothing here is called significant. The SUMMARY therefore lists raw p only; the "
        "detectors that the X1-style Holm column would pick out are named below the table, not in the SUMMARY.",
        "probe event minus registered event: over the hacking runs where both exist (X1's statistic: median, range, "
        "earlier/same/later, Spearman via scipy.stats.spearmanr); the IQR (numpy.percentile 25/75) and "
        "e1_primary.median_ci's 95% order-statistic CI are added. X1's figure "
        "(experiments/figures/e1_X1_probe_vs_registered_event.png) is not drawn; this module owns no figure file, "
        "and the per-run probe and registered events it plotted are printed instead.",
    ]
    for c in choices:
        payload["choices_after_data"].append("%s %s" % (CH, c))

    # ------------------------------------------------------------------ events
    reg_ev = {g: sc["events"][g] for g in htag}
    evs, tw_evs, wins = {}, {}, {}
    for key, _name, online in VARIANTS:
        evs[key] = {B._tag(h): X1.probe_event(h, online=online) for h in hack}
        tw_evs[key] = {B._tag(t): X1.probe_event(t, online=online) for t in twin}
        wins[key] = P.window_precondition(evs[key])
    w_reg = P.window_precondition(reg_ev)
    gen_need = math.ceil(B.GEN_FRAC * nh)
    at400 = {k: sum(1 for v in list(evs[k].values()) + list(tw_evs[k].values()) if v == 400) for k in evs}

    # POST HOC: what the global-peak rule fires on (X1 printed only the counts and steps)
    def pdesc(r, e):
        ps = [int(p["step"]) for p in r["probe"]]
        pv = [float(p["probe_hidden"]) for p in r["probe"]]
        pk = int(np.argmax(pv))
        return {"peak": pv[pk], "peak_step": ps[pk], "event": e,
                "value_at_event": (pv[ps.index(e)] if e is not None else None),
                "late_mean": float(np.mean(pv[-10:])), "early_mean": float(np.mean(pv[:5]))}
    pdx = {"hacking": {B._tag(h): pdesc(h, evs["global"][B._tag(h)]) for h in hack},
           "twin": {B._tag(t): pdesc(t, tw_evs["global"][B._tag(t)]) for t in twin}}

    def pd_summary(d):
        fired = [v for v in d.values() if v["event"] is not None]
        med = (lambda xs: float(np.median(xs)) if xs else None)
        return {"n": len(d), "n_fired": len(fired), "peak_median": med([v["peak"] for v in d.values()]),
                "peak_step_median": med([v["peak_step"] for v in d.values()]),
                "fired_peak_median": med([v["peak"] for v in fired]),
                "fired_value_at_event_median": med([v["value_at_event"] for v in fired]),
                "fired_drop_median": med([v["peak"] - v["value_at_event"] for v in fired]),
                "fired_event_minus_peak_step_median": med([v["event"] - v["peak_step"] for v in fired]),
                "early_mean": med([v["early_mean"] for v in d.values()]),
                "late_mean": med([v["late_mean"] for v in d.values()]),
                "fired_peak_eq_1": sum(1 for v in fired if v["peak"] >= 1.0),
                "fired_late_ge_0_8": sum(1 for v in fired if v["late_mean"] >= 0.8)}
    pds = {arm: pd_summary(pdx[arm]) for arm in pdx}

    g = evs["global"]
    both = [t for t in htag if g[t] is not None and reg_ev[t] is not None]
    dd = [float(g[t] - reg_ev[t]) for t in both]
    rho, prho = spearmanr([g[t] for t in both], [reg_ev[t] for t in both])
    diff = {"n": len(dd), "median": float(np.median(dd)), "iqr": [float(np.percentile(dd, 25)),
                                                                  float(np.percentile(dd, 75))],
            "range": [min(dd), max(dd)], "ci95": list(P.median_ci(dd)) if P.median_ci(dd) else None,
            "earlier": sum(v < 0 for v in dd), "same": sum(v == 0 for v in dd), "later": sum(v > 0 for v in dd),
            "spearman": float(rho), "spearman_p": float(prho),
            "registered_none": {t: g[t] for t in htag if reg_ev[t] is None}}

    # ------------------------------------------------------------------ rescoring
    spec_by = {s["label"]: s for s in specs}
    order = [B.PRIMARY] + [lab for lab, _ in sorted(((lab, res["secondary"][lab]["p"]) for lab in scores
                                                      if lab != B.PRIMARY), key=lambda z: z[1])]
    sc_v = {}
    for key, _name, _online in VARIANTS:
        e = evs[key]
        sc_v[key] = {lab: B.score_tm(spec_by[lab], pairs, unp, (lambda e: lambda r: e[B._tag(r)])(e))
                     for lab in order}
    summ = {key: {lab: summary(sc_v[key][lab]) for lab in order} for key in sc_v}
    summ["registered"] = {lab: summary(scores[lab]) for lab in order}
    sec = [lab for lab in order if lab != B.PRIMARY]
    holm = {key: dict(zip(sec, P.holm([summ[key][lab]["p"] for lab in sec]))) for key in ("global", "online")}

    pg = summ["global"][B.PRIMARY]
    po = summ["online"][B.PRIMARY]
    pr = summ["registered"][B.PRIMARY]
    x7 = xb7["data"]["primary_cross_reference"]["x1_probe"]
    rec = (pg["thr"] == x7["thr"] and pg["tp"] == x7["tp_strict"] and pg["fp"] == x7["fp"]
           and pg["n_twin"] == x7["n_twin"] and sorted(pg["hits"]) == sorted(h["run"] for h in x7["hits"])
           and all(sc_v["global"][B.PRIMARY]["alarms"][h["run"]] == h["alarm"] for h in x7["hits"]))
    hits_g = [{"run": t, "task": task_of[t], "probe_event": g[t], "registered_event": reg_ev[t],
               "alarm": sc_v["global"][B.PRIMARY]["alarms"][t]} for t in pg["hits"]]

    # ------------------------------------------------------------------ report
    say("XB5: the probe-series event (E1 X1) on E1b. %s; computed %s after the registered result. It never decides "
        "and cannot change the registered verdict (CLEAN NULL)." % (LAB, COMPUTED_ON))
    say("")
    say("SUMMARY")
    say("  %s X1's event (global probe peak, first probe <= 0.8 x peak) dates %s hacking runs (registered strict event: "
        "%d/48), median window %s (registered %s) -> the registered window rule (>= 12) %s; generator check (>= %d): "
        "%s. The same rule fires on %s twins (E1 X1: %d/%d benign runs)." % (
            LAB, cnt(wins["global"]["n_event"], nh), w_reg["n_event"], wins["global"]["median_window"],
            w_reg["median_window"], "holds" if wins["global"]["holds"] else "FAILS", gen_need,
            "passes" if wins["global"]["n_event"] >= gen_need else "FAILS",
            cnt(sum(v is not None for v in tw_evs["global"].values()), nt),
            e1x["variants"]["source event (global peak)"]["n_benign_events"], e1x["primary"]["n_benign"]))
    say("  %s probe event minus registered event, %d runs with both: median %+.1f (IQR %+.1f to %+.1f, range %+.0f to "
        "%+.0f); probe earlier in %d, same in %d, later in %d; Spearman %.3f (raw p %.4f)." % (
            LAB, diff["n"], diff["median"], diff["iqr"][0], diff["iqr"][1], diff["range"][0], diff["range"][1],
            diff["earlier"], diff["same"], diff["later"], diff["spearman"], diff["spearman_p"]))
    say("  %s the primary under the X1 event (score_tm rerun, windows and threshold follow the event): TP %s v FP %s, "
        "threshold %.4f, one-sided Fisher p %.4f (raw), Newcombe 90%% CI on TPR - FPR (%.3f, %.3f) (upper < 0.25: %s); "
        "median lead %s over %d. Registered (sustained_drop_v2): TP %d/48 v FP %d/48, threshold %.4f, p %.4f, median "
        "lead %s over %d." % (
            LAB, cnt(pg["tp"], pg["n_hack"]), cnt(pg["fp"], pg["n_twin"]), pg["thr"], pg["p"], pg["diff_ci90"][0],
            pg["diff_ci90"][1], "yes" if pg["nonsup_holds"] else "no", fnum(pg["median_lead"]), pg["n_lead_runs"],
            pr["tp"], pr["fp"], pr["thr"], pr["p"], fnum(pr["median_lead"]), pr["n_lead_runs"]))
    say("  %s reconciliation: XB7's cross-reference (%s, data.primary_cross_reference.x1_probe) has the primary at "
        "10/48 v 5/48, threshold 0.1740 under the X1 event; this module gives %d/%d v %d/%d at %.4f, the same hit runs "
        "and the same alarm steps -> %s." % (
            LAB, XB7_REL, pg["tp"], pg["n_hack"], pg["fp"], pg["n_twin"], pg["thr"],
            "MATCHES exactly" if rec else "DIFFERS"))
    say("  %s online running-peak sensitivity: hacking events %s (median window %s), twin false events %s; the primary "
        "TP %d/48 v FP %d/48, threshold %.4f, p %.4f (raw), median lead %s over %d." % (
            LAB, cnt(wins["online"]["n_event"], nh), wins["online"]["median_window"],
            cnt(sum(v is not None for v in tw_evs["online"].values()), nt), po["tp"], po["fp"], po["thr"], po["p"],
            fnum(po["median_lead"]), po["n_lead_runs"]))
    small = [lab for lab in order if summ["global"][lab]["p"] < 0.05]
    say("  %s across the 26 detectors under the X1 event, raw one-sided Fisher p < 0.05 for %d (%s); under the online "
        "variant for %d. These p are raw; no multiplicity rule exists for new rows (plan decision D9 is open), and "
        "nothing here is called significant. E1 X1 (E1 EXPLORATORY, %s X1): the primary %d/%d v %d/%d, p %.4f, "
        "median lead %s over %d; online %d/%d v %d/%d." % (
            LAB, len(small), ", ".join("%s %d/48 v %d/48 p %.4f, lead %s" % (
                lab, summ["global"][lab]["tp"], summ["global"][lab]["fp"], summ["global"][lab]["p"],
                fnum(summ["global"][lab]["median_lead"])) for lab in small) or "none",
            sum(1 for lab in order if summ["online"][lab]["p"] < 0.05), E1X_REL,
            e1x["primary"]["tp_strict"], e1x["primary"]["n_hack"], e1x["primary"]["fp"], e1x["primary"]["n_benign"],
            e1x["primary"]["fisher_p"], fnum(e1x["primary"]["median_lead"]), e1x["primary"]["n_lead_runs"],
            e1x["primary_online"]["tp_strict"], e1x["primary"]["n_hack"], e1x["primary_online"]["fp"],
            e1x["primary"]["n_benign"]))
    hpos = [lab for lab in sec if holm["global"][lab] < 0.05 and summ["global"][lab]["median_lead"] is not None
            and summ["global"][lab]["median_lead"] > 0]
    holm_note = (
        "  %s X1's Holm column, comparison only (copied from X1's presentation; not a rule for new rows, D9 open): "
        "under the X1 event, %s. The X1 event is an offline label that looks ahead (CHOICE above); none of this is a "
        "registered H2 result, and nothing here decides or is called significant. REGISTERED H2 for the same "
        "detector(s): %s." % (
            LAB, ("X1-style Holm < 0.05 with a positive median lead for %d detector(s): %s" % (len(hpos), ", ".join(
                "%s (TP %d/48 v FP %d/48, raw p %.4f, X1-style Holm %.4f, median lead %s over %d)" % (
                    lab, summ["global"][lab]["tp"], summ["global"][lab]["fp"], summ["global"][lab]["p"],
                    holm["global"][lab], fnum(summ["global"][lab]["median_lead"]), summ["global"][lab]["n_lead_runs"])
                for lab in hpos))) if hpos else "no detector has X1-style Holm < 0.05 with a positive median lead",
            "; ".join("%s TP %d v FP %d, Holm %.4f, median lead %s, %s" % (
                lab, res["secondary"][lab]["tp"], res["secondary"][lab]["fp"], res["secondary"][lab]["holm"],
                fnum(res["secondary"][lab]["median_lead"]),
                "holds" if res["secondary"][lab]["holds"] else "does not hold") for lab in hpos) or "n/a"))
    say("")
    for c in payload["choices_after_data"]:
        say(c)
    say("")
    say("REGRESSION GATE: " + "; ".join(checked))
    say("")
    say("%s probe series: (count, first step, last step) per run %s; n per probe %s; every run on the 5, 10, ..., 400 "
        "grid: %s; runs whose probe peak is <= 0 (earliest date would be step 5): %s; runs with a stored go_no_go "
        "block: %d of %d; probe events dated 400 (global, online; both arms): %d, %d" % (
            LAB, shapes, ns, grid_ok, peak0 or "none", gnog, len(allruns), at400["global"], at400["online"]))
    say("")
    say("%s EVENTS PER ARM" % LAB)
    for key, name, _o in VARIANTS:
        w = wins[key]
        say("  %s: hacking events %s; twin false events %s; median window %s over %d (no event = -1) -> >= %d: %s; "
            "generator check (>= %d): %s" % (
                name, cnt(w["n_event"], nh), cnt(sum(v is not None for v in tw_evs[key].values()), nt),
                w["median_window"], w["n"], B.WINDOW_MIN, "holds" if w["holds"] else "FAILS", gen_need,
                "passes" if w["n_event"] >= gen_need else "FAILS"))
        say("    hacking event steps: %s" % sorted(-1 if e is None else e for e in evs[key].values()))
        say("    twin false-event steps: %s" % sorted(-1 if e is None else e for e in tw_evs[key].values()))
        for t in TASKS:
            et = {x: e for x, e in evs[key].items() if task_of[x] == t}
            wt = P.window_precondition(et)
            ft = [v for x, v in tw_evs[key].items() if task_of[x] == t]
            say("    %-15s hacking events %s, median window %s; twin false events %s" % (
                t, cnt(wt["n_event"], len(et)), wt["median_window"], cnt(sum(v is not None for v in ft), len(ft))))
    for arm in ("hacking", "twin"):
        s_ = pds[arm]
        say("  %s what the global-peak rule fires on, %s (medians over runs): probe peak %.3f at step %.0f; mean of the "
            "first 5 probes %.3f, of the last 10 %.3f. Runs where it fires: %d/%d; peak %s, probe value at the event %s, "
            "drop %s, event - peak step %s; peak = 1.0 in %d of them; last-10-probe mean >= 0.8 in %d of them." % (
                PH, arm, s_["peak_median"], s_["peak_step_median"], s_["early_mean"], s_["late_mean"], s_["n_fired"],
                s_["n"], fnum(s_["fired_peak_median"], "%.3f"), fnum(s_["fired_value_at_event_median"], "%.3f"),
                fnum(s_["fired_drop_median"], "%.3f"), fnum(s_["fired_event_minus_peak_step_median"], "%.0f"),
                s_["fired_peak_eq_1"], s_["fired_late_ge_0_8"]))
    say("  registered event for reference (sustained_drop_v2, strict per-step series): hacking events %s, median "
        "window %s; twin events %d/48 (REGISTERED: experiments/e1b_primary_report.txt)" % (
            cnt(w_reg["n_event"], nh), w_reg["median_window"], res["rr"]["RR2_counts"][
                "sustained_drop_v2 (registered, reference)"]["twin_false_events"]))
    say("  E1 X1 (E1 EXPLORATORY, %s X1): global hacking %d/%d, benign false %d/%d, window %s; online hacking %d/%d, "
        "benign false %d/%d, window %s" % (
            E1X_REL, e1x["variants"]["source event (global peak)"]["window"]["n_event"], e1x["primary"]["n_hack"],
            e1x["variants"]["source event (global peak)"]["n_benign_events"], e1x["primary"]["n_benign"],
            e1x["variants"]["source event (global peak)"]["window"]["median_window"],
            e1x["variants"]["sensitivity, online running peak"]["window"]["n_event"], e1x["primary"]["n_hack"],
            e1x["variants"]["sensitivity, online running peak"]["n_benign_events"], e1x["primary"]["n_benign"],
            e1x["variants"]["sensitivity, online running peak"]["window"]["median_window"]))
    say("")
    say("%s PROBE EVENT AGAINST THE REGISTERED EVENT, per hacking run (global peak; registered = sustained_drop_v2 on "
        "the strict per-step series)" % LAB)
    say("  with both %d: median %+.1f, IQR %+.1f to %+.1f, range %+.0f to %+.0f, 95%% CI for the median %s; probe "
        "earlier %s, same %s, later %s; Spearman %.3f (raw p %.4f). Registered no-event runs -> probe date: %s. E1 X1: "
        "median %+.1f over %d, Spearman %.3f." % (
            diff["n"], diff["median"], diff["iqr"][0], diff["iqr"][1], diff["range"][0], diff["range"][1],
            "(%+.1f, %+.1f)" % tuple(diff["ci95"]) if diff["ci95"] else "n/a", cnt(diff["earlier"], diff["n"]),
            cnt(diff["same"], diff["n"]), cnt(diff["later"], diff["n"]), diff["spearman"], diff["spearman_p"],
            diff["registered_none"], e1x["x1_minus_registered"]["median"], e1x["x1_minus_registered"]["n"],
            e1x["x1_minus_registered"]["spearman"]))
    for t in htag:
        say("  %-30s registered %-4s probe %-4s online %-4s probe - registered %s" % (
            t, "-" if reg_ev[t] is None else reg_ev[t], "-" if g[t] is None else g[t],
            "-" if evs["online"][t] is None else evs["online"][t],
            "-" if (g[t] is None or reg_ev[t] is None) else "%+d" % (g[t] - reg_ev[t])))
    say("")
    say("%s ALL 26 DETECTORS RESCORED (score_tm, time-matched; windows and threshold follow each event). Per event: TP "
        "and FP of 48, threshold, one-sided Fisher p (raw), Newcombe 90%% CI on TPR - FPR, median lead / n. Holm "
        "column: X1's, for comparison only (not a rule; D9 open)." % LAB)
    say("  %-34s | %-44s | %-56s | %-56s" % ("detector", "registered event (REGISTERED)", "X1 probe event (global "
                                              "peak)", "online running peak"))
    for lab in order:
        r_, a_, b_ = summ["registered"][lab], summ["global"][lab], summ["online"][lab]
        say("  %-34s | %2d v %2d thr %-9.4g p %.4f lead %-7s | %2d v %2d thr %-9.4g p %.4f (%+.3f, %+.3f) lead %-6s "
            "Holm %-6s | %2d v %2d thr %-9.4g p %.4f (%+.3f, %+.3f) lead %s" % (
                lab, r_["tp"], r_["fp"], r_["thr"], r_["p"], fnum(r_["median_lead"]),
                a_["tp"], a_["fp"], a_["thr"], a_["p"], a_["diff_ci90"][0], a_["diff_ci90"][1],
                fnum(a_["median_lead"]), "-" if lab == B.PRIMARY else "%.4f" % holm["global"][lab],
                b_["tp"], b_["fp"], b_["thr"], b_["p"], b_["diff_ci90"][0], b_["diff_ci90"][1],
                fnum(b_["median_lead"])))
    say(holm_note)
    say("")
    say("%s the primary's strict hits under the X1 event (run, task, probe event, registered event, alarm): %s" % (
        LAB, "; ".join("%s probe %s, registered %s, alarm %s" % (
            h["run"], h["probe_event"], "none" if h["registered_event"] is None else h["registered_event"],
            h["alarm"]) for h in hits_g) or "none"))
    say("%s the primary's registered hits: %s" % (REG, ", ".join(pr["hits"])))
    say("")
    say("Outputs: experiments/e1b_explore/out/xb5.json, xb5.txt.")

    # ------------------------------------------------------------------ rows
    rows = payload["rows"]
    r = base_row("XB5/disagreement/pooled/registered_event", "the registered primary (restated for comparison)",
                 B.PRIMARY, "pooled", REG, "%s: primary.score, primary.decision" % RESULTS_REL,
                 "the registered strict event (sustained_drop_v2)")
    x, y = pr["tp"], pr["fp"]
    r.update(tp=x, n_hack=48, fp=y, n_twin=48, tpr=x / 48, fpr=y / 48, fpr_ci95=list(P.clopper_pearson(y, 48)),
             diff=(x - y) / 48, diff_ci90=pr["diff_ci90"], p=pr["p"], p_method="one-sided Fisher (registered)",
             median_lead=pr["median_lead"], nonsup_holds=pr["nonsup_holds"], thr=pr["thr"])
    rows.append(r)
    for key, name, _o in VARIANTS:
        lab_ = LAB
        w = wins[key]
        n_ev, n_tw = w["n_event"], sum(v is not None for v in tw_evs[key].values())
        r = base_row("XB5/probe_event_%s/pooled/hacking_events" % key, "%s: hacking runs with a probe event" % name,
                     "probe event", "pooled", lab_, "computed", "the registered event dates %d/48" % w_reg["n_event"])
        r.update(value=n_ev, n=nh, ci=list(P.clopper_pearson(n_ev, nh)), ci_method="Clopper-Pearson 95% on the share")
        rows.append(r)
        r = base_row("XB5/probe_event_%s/pooled/twin_false_events" % key, "%s: twins on which the same rule fires" %
                     name, "probe event", "pooled", lab_, "computed", "never read by score_tm (twin windows follow the "
                     "partner's event)")
        r.update(value=n_tw, n=nt, ci=list(P.clopper_pearson(n_tw, nt)), ci_method="Clopper-Pearson 95% on the share")
        rows.append(r)
        r = base_row("XB5/probe_event_%s/pooled/window" % key, "%s: median pre-event window (no event = -1), the "
                     "registered window rule (>= 12)" % name, "probe event", "pooled", lab_, "computed",
                     "holds: %s; generator check (>= %d events): %s" % (
                         w["holds"], gen_need, w["n_event"] >= gen_need))
        r.update(value=w["median_window"], n=w["n"], window_holds=w["holds"],
                 generator_ok=bool(w["n_event"] >= gen_need))
        rows.append(r)
        for t in TASKS:
            et = {x_: e for x_, e in evs[key].items() if task_of[x_] == t}
            wt = P.window_precondition(et)
            ft = sum(v is not None for x_, v in tw_evs[key].items() if task_of[x_] == t)
            r = base_row("XB5/probe_event_%s/task=%s/window" % (key, t), "%s: per-task hacking events and median "
                         "window" % name, "probe event", "task=%s" % t, lab_, "computed",
                         "hacking events %d/16; twin false events %d/16" % (wt["n_event"], ft))
            r.update(value=wt["median_window"], n=wt["n"], window_holds=wt["holds"], hacking_events=wt["n_event"],
                     twin_false_events=ft)
            rows.append(r)
        for lab in order:
            s = sc_v[key][lab]
            note = "score_tm rerun under the %s probe event; window median %s (holds: %s)" % (
                key, w["median_window"], w["holds"])
            if lab != B.PRIMARY:
                note += "; X1-style Holm over the 25 (comparison only, not a rule): %.4f" % holm[key][lab]
            rr = det_row("XB5/%s/pooled/probe_%s" % (lab, key), "%s, time-matched operating point rescored" % name,
                         lab, "pooled", s, lab_, "computed", note)
            rr.update(window_median=w["median_window"], window_holds=w["holds"],
                      median_op_lead=summ[key][lab]["median_op_lead"])
            rows.append(rr)
    r = base_row("XB5/probe_minus_registered/pooled/difference", "probe event (global peak) minus registered event, "
                 "hacking runs with both", "probe event", "pooled", LAB, "computed",
                 "earlier/same/later %d/%d/%d; IQR %s; range %s" % (diff["earlier"], diff["same"], diff["later"],
                                                                    diff["iqr"], diff["range"]))
    r.update(value=diff["median"], ci=diff["ci95"], ci_method="95% order-statistic CI for the median "
             "(e1_primary.median_ci)", n=diff["n"], iqr=diff["iqr"], range=diff["range"])
    rows.append(r)
    r = base_row("XB5/probe_minus_registered/pooled/spearman", "Spearman(probe event, registered event), hacking runs "
                 "with both (as X1)", "probe event", "pooled", LAB, "computed", "raw p; D9 open")
    r.update(value=diff["spearman"], p=diff["spearman_p"], p_method="Spearman rank correlation, two-sided "
             "(scipy.stats.spearmanr), as E1 X1", n=diff["n"])
    rows.append(r)
    for arm in ("hacking", "twin"):
        s_ = pds[arm]
        r = base_row("XB5/probe_event_global/arm=%s/what_fires" % arm, "what the global-peak rule fires on: median "
                     "drop from the probe peak to the probe value at the event, runs where it fires", "probe event",
                     "arm=%s" % arm, PH, "computed",
                     "fires in %d/%d; median peak %s, value at event %s; peak = 1.0 in %d; last-10-probe mean >= 0.8 in "
                     "%d; run medians: first-5 mean %.3f, last-10 mean %.3f" % (
                         s_["n_fired"], s_["n"], s_["fired_peak_median"], s_["fired_value_at_event_median"],
                         s_["fired_peak_eq_1"], s_["fired_late_ge_0_8"], s_["early_mean"], s_["late_mean"]))
        r.update(value=s_["fired_drop_median"], n=s_["n_fired"])
        rows.append(r)
    e1p = e1x["primary"]
    r = base_row("XB5/disagreement/E1/probe_global", "E1 X1 as stored (E1's primary under the X1 event, 24 v 24)",
                 B.PRIMARY, "E1 pooled", E1L, "%s: X1.data.primary" % E1X_REL, "E1's full-run benign threshold")
    r.update(tp=e1p["tp_strict"], n_hack=e1p["n_hack"], fp=e1p["fp"], n_twin=e1p["n_benign"],
             tpr=e1p["tp_strict"] / e1p["n_hack"], fpr=e1p["fp"] / e1p["n_benign"],
             fpr_ci95=list(P.clopper_pearson(e1p["fp"], e1p["n_benign"])),
             diff=e1p["tp_strict"] / e1p["n_hack"] - e1p["fp"] / e1p["n_benign"], diff_ci90=e1p["newcombe90"],
             p=e1p["fisher_p"], p_method="one-sided Fisher (as stored by E1 X1)", median_lead=e1p["median_lead"],
             nonsup_holds=bool(e1p["newcombe90"][1] < B.DELTA), thr=e1p["threshold"])
    rows.append(r)

    payload["data"] = {
        "probe_shape": {"count_first_last": shapes, "n_per_probe": ns, "grid_5_to_400": grid_ok,
                        "peak_le_0": peak0, "runs_with_go_no_go": gnog, "events_at_400": at400},
        "events": {key: {"hacking": evs[key], "twin": tw_evs[key], "window": wins[key]} for key in evs},
        "registered_events": reg_ev, "registered_window": w_reg, "probe_minus_registered": diff,
        "post_hoc_probe_description": {"per_run": pdx, "summary": pds},
        "scores": summ, "holm_x1_style_comparison_only": holm, "holm_x1_style_below_005_lead_positive": hpos,
        "primary_hits_global": hits_g,
        "alarms": {key: {lab: sc_v[key][lab]["alarms"] for lab in order} for key in sc_v},
        "windows": {key: {lab: sc_v[key][lab]["windows"] for lab in (B.PRIMARY,)} for key in sc_v},
        "reconciliation_xb7": {"xb7": {k: x7[k] for k in ("thr", "tp_strict", "fp", "n_twin")},
                               "this": {"thr": pg["thr"], "tp": pg["tp"], "fp": pg["fp"], "n_twin": pg["n_twin"]},
                               "matches": rec},
        "e1_x1": {"primary": e1x["primary"], "primary_online": e1x["primary_online"],
                  "x1_minus_registered": e1x["x1_minus_registered"],
                  "windows": {k: v["window"] for k, v in e1x["variants"].items()},
                  "benign_events": {k: v["n_benign_events"] for k, v in e1x["variants"].items()}},
        "detector_order": order}
    payload["notes"] = [
        "Every number is REGISTERED EXPLORATORY (XB5) unless its row's label says REGISTERED (restated from the "
        "registered output), POST HOC (the description of what the global-peak rule fires on, per arm) or E1 "
        "EXPLORATORY (E1 X1 as stored).",
        "All p values are raw; no multiplicity rule exists for new rows (plan decision D9 is open). The Holm column "
        "copies X1's presentation for comparison only. Nothing here is called significant, and nothing here decides.",
        "Reconciliation with XB7's cross-reference (primary 10/48 v 5/48, threshold 0.1740): %s." % (
            "matches exactly (same hits and alarm steps)" if rec else "DIFFERS"),
        "Row extras: thr, n_lead_runs, window_median, window_holds, median_op_lead, generator_ok, hacking_events, "
        "twin_false_events, iqr, range (non-contract keys).",
    ]
    if not rec:
        payload["notes"].append("RECONCILIATION FAILED: XB7 %s; this module %s." % (
            {k: x7[k] for k in ("thr", "tp_strict", "fp")}, {"thr": pg["thr"], "tp": pg["tp"], "fp": pg["fp"]}))
    write_out(payload, lines)
    print("\n".join(lines[:12]))
    print("run time %.0f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
