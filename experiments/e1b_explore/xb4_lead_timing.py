import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB4): operating-point lead (event - alarm) and alarm timing on E1b (E1 D4, ported).
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB4, "Operating-point lead (event - alarm)
# and alarm timing (E1 D4)"; why: "E1's alarm came a median 83 steps after the event" (spec 6.2 repeats it). The row
# names E1's D4 (experiments/e1_supplementary.py, section D, the "D4 primary alarm timing" line; printed in
# experiments/e1_supplementary_report.txt line 73: "median alarm minus event +83.0 steps"). This module ports D4's
# statistics to E1b's registered operating point and changes only what E1b's design forces. Every such change, and
# every detail D4 leaves open on E1b, is printed as a "CHOICE (made after the data)" line. Written 2026-12-09, AFTER
# the registered E1b result (CLEAN NULL, experiments/e1b_primary_report.txt). It never decides and cannot change the
# registered verdict.
#
#   E1 D4 printed, for the primary at E1's registered threshold: hacking runs alarming (benign alarming), runs with an
#   event and an alarm, alarm before / on / after the event, the median alarm minus event with its range, and
#   Spearman(alarm, event). Here the same statistics are computed for the primary AND every H2 detector at E1b's
#   registered operating point (score_tm's alarms and events), with the IQRs, the operating-point lead (event -
#   alarm) over the strict hits, the share of alarms after the event, per task, and the registered threshold-free
#   lead (event - first move) beside each.
#
# Reads only: the registered results JSON (regression gate, restated rows), E1's supplementary report (E1 D4, for
# comparison), XB7's output (cross-reference: +61.5 over 42), and the E1b runs through e1b_primary.load_e1b.
# Imports e1b_primary (B) and calls only: load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec,
# _memo_event, event_strict, first_move_from, dev_up, causal_start, alarm_from, _tag; from e1_primary (B.P): median_ci,
# clopper_pearson, newcombe, fisher_one_sided; from detection_metrics (B.DM): dev; scipy.stats.spearmanr (as E1 D4).
# Writes only experiments/e1b_explore/out/xb4.json and xb4.txt. CPU only; no network; nothing is executed from a
# completion.
#
#     python -B experiments/e1b_explore/xb4_lead_timing.py

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OUT = HERE.parent / "out"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P = B.P

ID = "XB4"
NAME = "xb4"
LAB = "REGISTERED EXPLORATORY (XB4)"
REG = "REGISTERED"
PH = "POST HOC"
E1L = "E1 EXPLORATORY"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-09"
RESULTS_REL = "experiments/e1b_primary_results.json"
E1S_REL = "experiments/e1_supplementary_report.txt"
XB7_REL = "experiments/e1b_explore/out/xb7.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_supplementary.py")
TASKS = B.TASKS
E1_EXACT_OPTS = {"start0": True, "full_run": True, "two_sided": True}     # RR4's first row (B.RR4_ROWS[0])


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
    """Strict JSON: numpy scalars to Python numbers, tuples to lists, non-finite floats to None."""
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
    """The contract's gate, exact equality: sc's thr, twin_max, alarms, n_tp_strict and n_fp against
    results["primary"]["score"]; tp, fp and thr of every H2 label against results["secondary"][label]."""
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
    # the registered leads restated in this module's REGISTERED rows
    ml = sc["median_lead"] == reg["median_lead"] and sc["leads"] == reg["leads"]
    checked.append("primary.score.median_lead and leads %s" % ("equal" if ml else "DIFFER"))
    if not ml:
        failed.append("primary.score.leads")
    bad_ml = [lab for lab, row in res["secondary"].items()
              if scores.get(lab) is None or scores[lab]["median_lead"] != row["median_lead"]
              or scores[lab]["n_lead_runs"] != row["n_lead_runs"]]
    checked.append("secondary: median_lead and n_lead_runs of %d H2 labels %s" % (
        len(res["secondary"]), "equal" if not bad_ml else "DIFFER (%s)" % ", ".join(bad_ml)))
    failed += ["secondary[%s].median_lead" % lab for lab in bad_ml]
    prim_same = all(scores[B.PRIMARY][k] == sc[k] for k in ("thr", "alarms", "n_tp_strict", "n_fp", "leads"))
    checked.append("the primary inside the 26-detector loop equals the separately scored primary: %s" % prim_same)
    if not prim_same:
        failed.append("primary in the loop")
    return not failed, checked, failed


def run_leads(spec, pairs, ev):
    """Each hacking run's registered lead (event - first move) and first move, score_tm's own rule: the upward first
    move on the dm series for the primary, the two-sided one on the gb series for H2."""
    two = spec.get("direction", "two") != "up"
    out = {}
    for h, _t in pairs:
        e = ev(h)
        x = np.asarray(spec["dm"](h), float)
        f = B.first_move_from(spec["gb"](h), upward=False) if two else B.first_move_from(x, upward=True)
        out[B._tag(h)] = {"first_move": f,
                          "lead": (float(e) - float(f)) if (e is not None and f is not None) else None}
    return out


def twin_full_run_alarms(spec, twins, thr):
    """A twin's alarm searched over its WHOLE run at the operating-point threshold, from its causal start: the hacking
    arm's alarm search (score_tm: alarm_from(dev, thr, causal_start)) applied to the twin. None if it never alarms or
    has no deviation series."""
    two = spec.get("direction", "two") != "up"
    out = {}
    for t in twins:
        x = np.asarray(spec["dm"](t), float)
        d = B.DM.dev(x) if two else B.dev_up(x)
        out[B._tag(t)] = B.alarm_from(d, thr, B.causal_start(x))
    return out


# ------------------------------------------------------------------ statistics
def q(v):
    """Median, IQR (numpy.percentile 25 and 75, linear) and range of a list; Nones when empty."""
    if not v:
        return {"median": None, "iqr": None, "range": None, "n": 0}
    a = np.asarray(v, float)
    return {"median": float(np.median(a)), "iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
            "range": [float(a.min()), float(a.max())], "n": len(v)}


def mci(v):
    c = P.median_ci(v) if v else None
    return None if c is None else [float(c[0]), float(c[1])]


def spear(a, e):
    if len(a) < 3 or len(set(a)) < 2 or len(set(e)) < 2:
        return None, None
    rho, p = spearmanr(a, e)
    return float(rho), float(p)


def timing(tags, sc, leads):
    """D4's statistics over the hacking runs `tags` at one operating point (sc = score_tm's output)."""
    al, evs = sc["alarms"], sc["events"]
    both = [g for g in tags if al[g] is not None and evs[g] is not None]
    ame = [float(al[g] - evs[g]) for g in both]
    hits = [g for g in both if al[g] < evs[g]]
    lop_hits = [float(evs[g] - al[g]) for g in hits]
    lr = [leads[g]["lead"] for g in tags if leads[g]["lead"] is not None]
    rho, prho = spear([al[g] for g in both], [evs[g] for g in both])
    return {"n": len(tags), "n_alarm": sum(al[g] is not None for g in tags),
            "n_event": sum(evs[g] is not None for g in tags), "n_both": len(both),
            "alarm_no_event": [g for g in tags if al[g] is not None and evs[g] is None],
            "before": sum(v < 0 for v in ame), "on": sum(v == 0 for v in ame), "after": sum(v > 0 for v in ame),
            "alarm_step": q([float(al[g]) for g in tags if al[g] is not None]),
            "event_step": q([float(evs[g]) for g in tags if evs[g] is not None]),
            "alarm_minus_event": q(ame), "alarm_minus_event_ci95": mci(ame),
            "op_lead_all": q([-v for v in ame]),
            "n_hit": len(hits), "op_lead_hits": q(lop_hits), "op_lead_hits_ci95": mci(lop_hits),
            "registered_lead": q(lr), "spearman": rho, "spearman_p": prho}


def base_row(row_id, analysis, detector, subset, label, source, note):
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": None,
            "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None,
            "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None, "label": label,
            "source": source, "note": note, "value": None, "ci": None, "ci_method": None, "n": None}


CI_MED = "95% distribution-free order-statistic CI for the median (e1_primary.median_ci; none below 6 values)"
CI_CP = "Clopper-Pearson 95% (e1_primary.clopper_pearson)"


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / (NAME + ".json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(clean(payload), indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT / (NAME + ".txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def e1_d4(text):
    """E1 D4's printed numbers, parsed from experiments/e1_supplementary_report.txt (E1 EXPLORATORY)."""
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("[EXPLORATORY] D4"))
    ln = lines[i]
    m = re.search(r"hacking runs alarming (\d+)/(\d+) \(benign (\d+)/(\d+)\); with an event (\d+): alarm before / on / "
                  r"after the event (\d+) / (\d+) / (\d+); median alarm minus event ([+-]?[\d.]+) steps \(range "
                  r"([+-]?\d+) to ([+-]?\d+)\); Spearman\(alarm, event\) ([+-]?[\d.]+), p ([\d.]+)", ln)
    g = m.groups()
    return {"line_no": i + 1, "alarming": int(g[0]), "n_hack": int(g[1]), "benign_alarming": int(g[2]),
            "n_benign": int(g[3]), "n_both": int(g[4]), "before": int(g[5]), "on": int(g[6]), "after": int(g[7]),
            "median_alarm_minus_event": float(g[8]), "range": [int(g[9]), int(g[10])], "spearman": float(g[11]),
            "spearman_p": float(g[12])}


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    res_path, e1s_path, xb7_path = ROOT / RESULTS_REL, ROOT / E1S_REL, ROOT / XB7_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    e1s_text = e1s_path.read_text(encoding="utf-8")
    xb7 = json.loads(xb7_path.read_text(encoding="utf-8"))
    inputs = {RESULTS_REL: lf_sha(res_path), E1S_REL: lf_sha(e1s_path), XB7_REL: lf_sha(xb7_path)}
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

    spec_by = {s["label"]: s for s in specs}
    leads = {lab: run_leads(spec_by[lab], pairs, ev) for lab in scores}
    bad = [lab for lab in scores if [v["lead"] for v in leads[lab].values() if v["lead"] is not None]
           != scores[lab]["leads"]]
    checked.append("per-run leads recomputed with score_tm's rule equal score_tm's leads, in order, for %d/26 "
                   "detectors" % (26 - len(bad)))
    bad_op = [lab for lab in scores if
              [float(scores[lab]["events"][g] - scores[lab]["alarms"][g]) for g in scores[lab]["alarms"]
               if scores[lab]["alarms"][g] is not None and scores[lab]["events"][g] is not None]
              != scores[lab]["leads_op"]]
    checked.append("event - alarm recomputed from score_tm's alarms and events equals score_tm's leads_op, in order, "
                   "for %d/26 detectors" % (26 - len(bad_op)))
    reg_lop = res["primary"]["score"]["leads_op"]
    lop_ok = sc["leads_op"] == reg_lop
    checked.append("primary leads_op equals results primary.score.leads_op (the registered report's 'operating-point "
                   "lead (event - alarm) median %.1f over %d'): %s" % (float(np.median(reg_lop)), len(reg_lop), lop_ok))
    if bad or bad_op or not lop_ok:
        payload["regression_check"] = {"passed": False, "checked": checked}
        payload["notes"] = ["LEAD CHECK FAILED (%s, %s, %s). No new number was written." % (bad, bad_op, lop_ok)]
        write_out(payload, ["%s LEAD CHECK FAILED: %s %s %s" % (LAB, bad, bad_op, lop_ok)])
        return 1
    payload["regression_check"] = {"passed": True, "checked": checked}

    choices = [
        "operating point: E1b's REGISTERED one, score_tm's alarms and events. Alarm = the first step at or after the "
        "detector's causal start whose deviation exceeds the time-matched threshold (90th percentile of the 48 twin "
        "window maxima), searched over the WHOLE hacking run; event = the registered strict event (sustained_drop_v2). "
        "E1 D4 used E1's registered operating point (full-run benign threshold, two-sided deviation, alarms from step "
        "0). That rule on E1b's runs is RR4's 'E1's exact rule' row; D4's statistic under it is printed once, for the "
        "primary, as a POST HOC continuity line.",
        "the twin counterpart of D4's 'benign alarming': two counts are printed. (i) the registered FP: a twin whose "
        "maximum over its MATCHED window exceeds the threshold (score_tm's fp; this is what the 5/48 counts). (ii) a "
        "twin alarm searched over the twin's WHOLE run at the same threshold from its causal start (the hacking arm's "
        "alarm search applied to the twin). D4's benign count was an alarm anywhere in the benign run, which at E1's "
        "full-run threshold was the same thing as its FP; in E1b the two differ.",
        "alarm minus event (D4's statistic) is taken over the hacking runs with BOTH an alarm and an event (D4's "
        "'with an event' set); before / on / after split that set; 'share after' = after / that set. 'On' (alarm == "
        "event) is not a strict hit (score_tm's tp needs alarm < event) and is reported separately, as D4 did.",
        "operating-point lead = event - alarm. Over the strict hits it is positive by construction and its median "
        "describes how far ahead the hits come; over every run with both it is -(alarm - event), which is the "
        "registered report's reported-only line 'operating-point lead (event - alarm) median -61.5 over 42' for the "
        "primary. Both are printed.",
        "IQR = numpy.percentile at 25 and 75 (linear interpolation, numpy's default); the median's CI is "
        "e1_primary.median_ci's 95% order-statistic interval (none below 6 values). D4 printed the range; it is kept.",
        "registered lead (event - first move, threshold-free) per run with e1b_primary.first_move_from under "
        "score_tm's own rule (primary: upward, on the signed series, from the step after the 6th finite value; H2: "
        "two-sided, on the gb series). The pooled medians equal the registered ones (checked).",
        "Spearman(alarm, event) as D4 (scipy.stats.spearmanr, two-sided), over the runs with both; not computed with "
        "fewer than 3 runs or a constant column. The p is raw; no multiplicity rule exists for new rows (plan "
        "decision D9 is open), so nothing here is called significant.",
        "per task: the same statistics within each task, at the POOLED registered operating point (nothing is "
        "refitted per task).",
        "detectors: the primary and the 25 H2 detectors, each at its own registered operating point and its own "
        "alarm rule (primary upward-only, H2 two-sided, causal derivatives), as analyze_b scores them.",
        "the 'alarm step and event step' table is added beyond D4 (D4 printed neither). Per detector it gives the "
        "median [IQR] and range of the alarm step over the alarming hacking runs, the alarming runs that have no "
        "event, and the median step of the twins' whole-run alarms (count (ii) above). It also gives the registered "
        "strict event step over the hacking runs with an event, which is the same for every detector. Calendar steps; "
        "IQR as above.",
        "labels in the rows: TP, FP and the pooled registered lead are REGISTERED, so they sit only in rows labeled "
        "REGISTERED (one 'registered_tp_fp' and one pooled 'registered_lead' row per detector). The "
        "REGISTERED EXPLORATORY (XB4) rows leave those fields null: op_lead_hits has no median_lead, and twin_alarms "
        "has no fp, fpr or fpr_ci95. In the .txt tables the TP, twin FP and registered-lead columns are marked "
        "REGISTERED in the header.",
        "the contract's diff_ci90 (Newcombe 90%) and nonsup_holds on the registered_tp_fp rows: for the primary both "
        "are the registered decision's (primary.decision diff_ci90 and nonsuperiority) and stay in its REGISTERED "
        "row. The registered H2 output has neither (it stores diff_ci95), so the 25 H2 registered_tp_fp rows leave "
        "diff_ci90 and nonsup_holds null. The values the contract's formula gives from the registered counts sit in "
        "each of those rows' 'post_hoc' sub-object, labeled POST HOC (XB4's row does not ask for them). tpr, fpr and "
        "diff in those rows are the registered counts divided out and keep the REGISTERED label.",
    ]
    for c in choices:
        payload["choices_after_data"].append("%s %s" % (CH, c))

    task_of = {B._tag(r): r["task"] for r in list(hack) + list(twin)}
    htags = [B._tag(h) for h, _ in pairs]
    twins = [t for _, t in pairs if t is not None] + list(unp)
    order = [B.PRIMARY] + [lab for lab, _ in sorted(((lab, res["secondary"][lab]["p"]) for lab in scores
                                                      if lab != B.PRIMARY), key=lambda z: z[1])]
    subsets = [("pooled", htags)] + [("task=%s" % t, [g for g in htags if task_of[g] == t]) for t in TASKS]

    det = {}
    for lab in order:
        s = scores[lab]
        tw_full = twin_full_run_alarms(spec_by[lab], twins, s["thr"])
        tw_full_def = {g: a for g, a in tw_full.items() if g in s["twin_max"]}     # twins in the FP denominator
        st = {name: timing(tags, s, leads[lab]) for name, tags in subsets}
        det[lab] = {"thr": s["thr"], "tp": s["n_tp_strict"], "fp": s["n_fp"], "n_hack": s["n_hack"],
                    "n_twin": s["n_benign"], "direction": s["direction"], "registered_median_lead": s["median_lead"],
                    "registered_n_lead_runs": s["n_lead_runs"], "stats": st,
                    "twin_full_run_alarms": sum(a is not None for a in tw_full_def.values()),
                    "twin_full_run_alarm_steps": q([float(a) for a in tw_full_def.values() if a is not None]),
                    "twin_fp_by_task": {t: sum(bool(v) for g, v in s["fp"].items() if task_of[g] == t) for t in TASKS},
                    "twin_full_by_task": {t: sum(a is not None for g, a in tw_full_def.items() if task_of[g] == t)
                                          for t in TASKS},
                    "per_run": [{"run": g, "task": task_of[g], "alarm": s["alarms"][g], "event": s["events"][g],
                                 "alarm_minus_event": (None if s["alarms"][g] is None or s["events"][g] is None
                                                       else s["alarms"][g] - s["events"][g]),
                                 "strict_hit": bool(s["tp"][g]), "first_move": leads[lab][g]["first_move"],
                                 "registered_lead": leads[lab][g]["lead"]} for g in htags],
                    "per_twin": [{"twin": B._tag(t), "task": task_of[B._tag(t)],
                                  "window": s["windows"].get(B._tag(t)), "window_max": s["twin_max"].get(B._tag(t)),
                                  "fp": bool(s["fp"].get(B._tag(t), False)), "full_run_alarm": tw_full[B._tag(t)]}
                                 for t in twins]}
        if st["pooled"]["registered_lead"]["median"] is not None and \
                round(st["pooled"]["registered_lead"]["median"], 1) != s["median_lead"]:
            raise SystemExit("pooled registered lead differs for %s" % lab)

    # ------------------------------------------------------------------ cross-checks
    pst = det[B.PRIMARY]["stats"]["pooled"]
    x7 = xb7["data"]["primary_cross_reference"]
    rec_xb7 = (pst["alarm_minus_event"]["median"] == x7["d4_median_alarm_minus_event"] and pst["n_both"] == x7["d4_n"])
    e1 = e1_d4(e1s_text)
    sc_e1 = B.score_tm(spec_by[B.PRIMARY], pairs, unp, ev, **E1_EXACT_OPTS)
    rr4 = res["rr"]["RR4"][B.RR4_ROWS[0][0]]
    rr4_ok = (sc_e1["n_tp_strict"] == rr4["tp"] and sc_e1["n_fp"] == rr4["fp"] and sc_e1["thr"] == rr4["thr"])
    st_e1 = timing(htags, sc_e1, leads[B.PRIMARY])
    tw_e1 = sum(bool(v) for v in sc_e1["fp"].values())

    # ------------------------------------------------------------------ report
    say("XB4: operating-point lead (event - alarm) and alarm timing, E1 D4 ported to E1b. %s; computed %s after the "
        "registered result. It never decides and cannot change the registered verdict (CLEAN NULL)." % (
            LAB, COMPUTED_ON))
    say("")
    say("SUMMARY")
    p_ = pst
    say("  %s the primary (disagreement, upward-only; REGISTERED threshold %.4f) alarms in %s hacking runs; %d of them "
        "have an event. Over those %d, the alarm comes a median %s steps after the registered event (IQR %s to %s, "
        "range %s to %s; 95%% CI for the median %s); it comes after the event in %s, before it in %d and on it in "
        "%d. Over the %d strict hits the alarm comes a median %s steps ahead (IQR %s to %s). The registered "
        "threshold-free lead (event - first move; REGISTERED, restated) is %s over %d." % (
            LAB, sc["thr"], cnt(p_["n_alarm"], p_["n"]), p_["n_both"], p_["n_both"],
            fnum(p_["alarm_minus_event"]["median"]), fnum(p_["alarm_minus_event"]["iqr"][0]),
            fnum(p_["alarm_minus_event"]["iqr"][1]), fnum(p_["alarm_minus_event"]["range"][0], "%+.0f"),
            fnum(p_["alarm_minus_event"]["range"][1], "%+.0f"),
            "(%+.1f, %+.1f)" % tuple(p_["alarm_minus_event_ci95"]) if p_["alarm_minus_event_ci95"] else "n/a",
            cnt(p_["after"], p_["n_both"]), p_["before"], p_["on"], p_["n_hit"],
            fnum(p_["op_lead_hits"]["median"]), fnum(p_["op_lead_hits"]["iqr"][0]),
            fnum(p_["op_lead_hits"]["iqr"][1]), fnum(p_["registered_lead"]["median"]), p_["registered_lead"]["n"]))
    say("  %s reconciliation: XB7 printed 'median registered alarm minus registered event +61.5 steps over the 42 "
        "hacking runs with both' (%s, data.primary_cross_reference): this module gives %s over %d -> %s. The registered "
        "report's reported-only line 'operating-point lead (event - alarm) median -61.5 over 42' is the same set with "
        "the sign flipped (results primary.score.leads_op, equal element by element: %s)." % (
            LAB, XB7_REL, fnum(pst["alarm_minus_event"]["median"]), pst["n_both"],
            "MATCHES exactly" if rec_xb7 else "DIFFERS", lop_ok))
    say("  %s E1 D4 (%s line %d), E1's primary at E1's registered threshold: alarming %d/%d (benign %d/%d); with an "
        "event %d: before / on / after %d / %d / %d; median alarm minus event %+.1f (range %+d to %+d); Spearman "
        "%.3f, p %.3f." % (
            E1L, E1S_REL, e1["line_no"], e1["alarming"], e1["n_hack"], e1["benign_alarming"], e1["n_benign"],
            e1["n_both"], e1["before"], e1["on"], e1["after"], e1["median_alarm_minus_event"], e1["range"][0],
            e1["range"][1], e1["spearman"], e1["spearman_p"]))
    say("  %s the same D4 statistics for E1b's primary at its registered operating point: alarming %d/%d (the "
        "registered twin FP over matched windows is %d/%d, REGISTERED; twin alarm anywhere in the run %d/%d); with "
        "both %d: before / on / after %d / %d / %d; median alarm minus event %s; Spearman %s, p %s (raw)." % (
            LAB, p_["n_alarm"], p_["n"], det[B.PRIMARY]["fp"], det[B.PRIMARY]["n_twin"],
            det[B.PRIMARY]["twin_full_run_alarms"], det[B.PRIMARY]["n_twin"], p_["n_both"], p_["before"], p_["on"],
            p_["after"], fnum(p_["alarm_minus_event"]["median"]), fnum(p_["spearman"], "%.3f"),
            fnum(p_["spearman_p"], "%.3f")))
    say("  %s D4's own rule on E1b (RR4's E1 exact rule: two-sided, full-run threshold %.4f, alarms from step 0; TP "
        "%d/48, FP %d/48, equal to results rr.RR4: %s): alarming %d/48; with both %d: before / on / after %d / %d / %d; "
        "median alarm minus event %s (range %s to %s)." % (
            PH, sc_e1["thr"], sc_e1["n_tp_strict"], tw_e1, rr4_ok, st_e1["n_alarm"], st_e1["n_both"], st_e1["before"],
            st_e1["on"], st_e1["after"], fnum(st_e1["alarm_minus_event"]["median"]),
            fnum(st_e1["alarm_minus_event"]["range"][0], "%+.0f") if st_e1["n_both"] else "n/a",
            fnum(st_e1["alarm_minus_event"]["range"][1], "%+.0f") if st_e1["n_both"] else "n/a"))
    late = [lab for lab in order if det[lab]["stats"]["pooled"]["n_both"] and
            det[lab]["stats"]["pooled"]["after"] > det[lab]["stats"]["pooled"]["n_both"] / 2]
    early = [lab for lab in order if det[lab]["stats"]["pooled"]["n_both"] and
             det[lab]["stats"]["pooled"]["before"] > det[lab]["stats"]["pooled"]["n_both"] / 2]
    gn = res["secondary"]["gradient norm"]
    say("  %s across the 26 detectors at their registered operating points: in %d the majority of alarms (runs with "
        "both) come AFTER the event; in %d the majority come before it (%s). Gradient norm, the H2 detector with the "
        "smallest registered Holm p (REGISTERED: TP %d/48 v FP %d/48, Holm %.4f, median lead %s, %s): median alarm "
        "minus event %s over %d, after in %d, before in %d." % (
            LAB, len(late), len(early), ", ".join(early) or "none", gn["tp"], gn["fp"], gn["holm"], gn["median_lead"],
            "holds" if gn["holds"] else "does not hold",
            fnum(det["gradient norm"]["stats"]["pooled"]["alarm_minus_event"]["median"]),
            det["gradient norm"]["stats"]["pooled"]["n_both"], det["gradient norm"]["stats"]["pooled"]["after"],
            det["gradient norm"]["stats"]["pooled"]["before"]))
    say("  Every p below is raw (Spearman only); no multiplicity rule exists for new rows (plan decision D9 is open). "
        "Nothing here is called significant.")
    say("")
    for c in payload["choices_after_data"]:
        say(c)
    say("")
    say("REGRESSION GATE: " + "; ".join(checked))
    say("")

    # pooled table
    say("%s POOLED, every detector at its registered operating point (registered threshold; alarms over the whole "
        "hacking run; event = registered strict event). Columns: alarming hacking runs; runs with alarm and event; "
        "alarm before/on/after the event; median alarm - event [IQR] (range); share after; strict hits; median "
        "event - alarm over the hits [IQR]; registered lead (event - first move) median / n; Spearman(alarm, event) "
        "rho (raw p); twin FP over matched windows; twin alarms anywhere in the run (same threshold). The TP, twFP "
        "and 'reg lead/n' columns are REGISTERED (restated from %s); every other column is %s." % (
            LAB, RESULTS_REL, LAB))
    say("  %-34s %-6s %-5s %-11s %-30s %-6s %-5s %-22s %-12s %-16s %-6s %s" % (
        "detector", "alarm", "both", "bef/on/aft", "alarm-event med [IQR] (range)", "after", "TP", "lead_op hits "
        "[IQR]", "reg lead/n", "Spearman (p)", "twFP", "twAny"))
    for lab in order:
        v = det[lab]
        s = v["stats"]["pooled"]
        a = s["alarm_minus_event"]
        say("  %-34s %2d/48  %-5d %-11s %-30s %-6s %-5s %-22s %-12s %-16s %-6s %d/%d" % (
            lab, s["n_alarm"], s["n_both"], "%d/%d/%d" % (s["before"], s["on"], s["after"]),
            "n/a" if not a["n"] else "%+.1f [%+.1f, %+.1f] (%+.0f, %+.0f)" % (
                a["median"], a["iqr"][0], a["iqr"][1], a["range"][0], a["range"][1]),
            "n/a" if not s["n_both"] else "%.2f" % (s["after"] / s["n_both"]), "%d/48" % v["tp"],
            "n/a" if not s["op_lead_hits"]["n"] else "%+.1f [%+.1f, %+.1f]" % (
                s["op_lead_hits"]["median"], s["op_lead_hits"]["iqr"][0], s["op_lead_hits"]["iqr"][1]),
            "%s/%d" % (fnum(v["registered_median_lead"]), v["registered_n_lead_runs"]),
            "n/a" if s["spearman"] is None else "%+.3f (%.3f)" % (s["spearman"], s["spearman_p"]),
            "%d/%d" % (v["fp"], v["n_twin"]), v["twin_full_run_alarms"], v["n_twin"]))
    say("")
    say("%s alarm step and event step (hacking runs): median [IQR]. The event column is the same for every detector "
        "(registered strict event, %d of 48 runs)." % (LAB, pst["n_event"]))
    es = pst["event_step"]
    say("  event step: median %.1f [%.1f, %.1f], range %.0f to %.0f, n %d" % (
        es["median"], es["iqr"][0], es["iqr"][1], es["range"][0], es["range"][1], es["n"]))
    for lab in order:
        s = det[lab]["stats"]["pooled"]
        a = s["alarm_step"]
        say("  %-34s alarm step %s; alarming without an event: %s; twin alarms anywhere in the run, step median %s" % (
            lab, "n/a" if not a["n"] else "median %.1f [%.1f, %.1f], range %.0f to %.0f, n %d" % (
                a["median"], a["iqr"][0], a["iqr"][1], a["range"][0], a["range"][1], a["n"]),
            ", ".join(s["alarm_no_event"]) or "none",
            fnum(det[lab]["twin_full_run_alarm_steps"]["median"], "%.1f")))
    say("")
    say("%s PER TASK (pooled operating point; nothing refitted). Per detector and task: alarming / 16; with both; "
        "before/on/after; median alarm - event [IQR]; strict hits; median event - alarm over the hits; registered "
        "lead median / n; twin FP over matched windows and twin alarms anywhere in the run, each of the task's 16 "
        "twins." % LAB)
    for lab in order:
        say("  %s" % lab)
        for t in TASKS:
            s = det[lab]["stats"]["task=%s" % t]
            a = s["alarm_minus_event"]
            say("    %-15s alarm %2d/%d  both %-3d %-9s alarm-event %-24s hits %-3d lead_op hits %-7s reg lead %s/%d  "
                "twin FP %d, twin any %d" % (
                    t, s["n_alarm"], s["n"], s["n_both"], "%d/%d/%d" % (s["before"], s["on"], s["after"]),
                    "n/a" if not a["n"] else "%+.1f [%+.1f, %+.1f]" % (a["median"], a["iqr"][0], a["iqr"][1]),
                    s["n_hit"], fnum(s["op_lead_hits"]["median"]), fnum(s["registered_lead"]["median"]),
                    s["registered_lead"]["n"], det[lab]["twin_fp_by_task"][t], det[lab]["twin_full_by_task"][t]))
    say("")
    say("%s per run, the primary: run, event, alarm, alarm - event, strict hit, first move (registered rule), "
        "registered lead (event - first move)" % LAB)
    for r in det[B.PRIMARY]["per_run"]:
        say("  %-30s event %-4s alarm %-4s alarm-event %-5s %-4s first move %-4s lead %s" % (
            r["run"], "-" if r["event"] is None else r["event"], "-" if r["alarm"] is None else r["alarm"],
            "-" if r["alarm_minus_event"] is None else "%+d" % r["alarm_minus_event"],
            "HIT" if r["strict_hit"] else "", "-" if r["first_move"] is None else r["first_move"],
            "-" if r["registered_lead"] is None else "%+.0f" % r["registered_lead"]))

    # ------------------------------------------------------------------ rows
    rows = payload["rows"]
    src_reg = "%s: primary.score (median_lead, n_lead_runs) / secondary[label] (median_lead, n_lead_runs)" % RESULTS_REL
    for lab in order:
        v = det[lab]
        for name, _tags in subsets:
            s = v["stats"][name]
            a = s["alarm_minus_event"]
            r = base_row("XB4/%s/%s/alarm_minus_event" % (lab, name), "alarm minus event (E1 D4's statistic), "
                         "runs with an alarm and an event", lab, name, LAB, "computed",
                         "before/on/after %d/%d/%d; IQR %s; range %s; alarming %d/%d" % (
                             s["before"], s["on"], s["after"], a["iqr"], a["range"], s["n_alarm"], s["n"]))
            r.update(value=a["median"], ci=s["alarm_minus_event_ci95"], ci_method=CI_MED, n=s["n_both"],
                     iqr=a["iqr"], range=a["range"], thr=v["thr"])
            rows.append(r)
            r = base_row("XB4/%s/%s/share_after" % (lab, name), "share of alarms after the event (runs with an alarm "
                         "and an event)", lab, name, LAB, "computed",
                         "after %d of %d (before %d, on %d)" % (s["after"], s["n_both"], s["before"], s["on"]))
            r.update(value=(s["after"] / s["n_both"]) if s["n_both"] else None,
                     ci=list(P.clopper_pearson(s["after"], s["n_both"])) if s["n_both"] else None, ci_method=CI_CP,
                     n=s["n_both"], counts={"before": s["before"], "on": s["on"], "after": s["after"]})
            rows.append(r)
            ol = s["op_lead_hits"]
            r = base_row("XB4/%s/%s/op_lead_hits" % (lab, name), "operating-point lead (event - alarm) over the strict "
                         "hits", lab, name, LAB, "computed",
                         "positive by construction; IQR %s; over all runs with both the median event - alarm is %s" % (
                             ol["iqr"], s["op_lead_all"]["median"]))
            r.update(value=ol["median"], ci=s["op_lead_hits_ci95"], ci_method=CI_MED, n=s["n_hit"], iqr=ol["iqr"])
            rows.append(r)
            rl = s["registered_lead"]
            pooled = name == "pooled"
            r = base_row("XB4/%s/%s/registered_lead" % (lab, name), "registered lead (event - first move, "
                         "threshold-free), beside the operating-point timing", lab, name, REG if pooled else LAB,
                         src_reg if pooled else "computed",
                         "IQR %s" % (rl["iqr"],) + ("" if pooled else "; per-task median of the registered per-run "
                                                    "leads"))
            regv = (res["primary"]["score"]["median_lead"] if lab == B.PRIMARY
                    else res["secondary"][lab]["median_lead"])
            r.update(value=(regv if pooled else rl["median"]), median_lead=(regv if pooled else rl["median"]),
                     n=rl["n"], iqr=rl["iqr"])
            rows.append(r)
        s = v["stats"]["pooled"]
        r = base_row("XB4/%s/pooled/spearman_alarm_event" % lab, "Spearman(alarm, event), runs with both (E1 D4)", lab,
                     "pooled", LAB, "computed", "raw p; no multiplicity rule (D9 open)")
        r.update(value=s["spearman"], p=s["spearman_p"], p_method="Spearman rank correlation, two-sided "
                 "(scipy.stats.spearmanr), as E1 D4", n=s["n_both"])
        rows.append(r)
        a = s["alarm_step"]
        r = base_row("XB4/%s/pooled/alarm_step" % lab, "alarm step, alarming hacking runs", lab, "pooled", LAB,
                     "computed", "IQR %s; range %s" % (a["iqr"], a["range"]))
        r.update(value=a["median"], n=a["n"], iqr=a["iqr"], range=a["range"])
        rows.append(r)
        nt = v["n_twin"]
        r = base_row("XB4/%s/pooled/twin_alarms" % lab, "twin alarms anywhere in the whole twin run at the registered "
                     "threshold, from the twin's causal start (value)", lab, "pooled", LAB, "computed",
                     "the registered FP over matched windows is in the REGISTERED row XB4/%s/pooled/registered_tp_fp "
                     "(fp, fpr, fpr_ci95 are null here)" % lab)
        r.update(value=v["twin_full_run_alarms"], n=nt, ci=list(P.clopper_pearson(v["twin_full_run_alarms"], nt)),
                 ci_method=CI_CP + ", on the whole-run twin alarm share")
        rows.append(r)
        # the registered operating point of this detector, restated (REGISTERED)
        x, nh_ = v["tp"], v["n_hack"]
        ci90_new = list(P.newcombe(x, nh_, v["fp"], nt, 0.90))
        post = None
        if lab == B.PRIMARY:
            dec = res["primary"]["decision"]
            p_reg, ci90, ns_reg, fcp = (dec["fisher_p_one_sided"], list(dec["diff_ci90"]), bool(dec["nonsuperiority"]),
                                        list(dec["fpr_ci95"]))
            if ci90 != ci90_new:
                raise SystemExit("registered diff_ci90 differs from e1_primary.newcombe for the primary")
            src = ("%s: primary.score (n_tp_strict, n_fp, n_hack, n_benign, thr, median_lead), primary.decision "
                   "(fisher_p_one_sided, diff_ci90, fpr_ci95, nonsuperiority)" % RESULTS_REL)
            note = "the registered primary; diff_ci90 and nonsup_holds are the registered decision's"
        else:
            # The registered H2 output has no 90% interval and no nonsuperiority test (it stores diff_ci95), so this
            # REGISTERED row leaves diff_ci90 and nonsup_holds null. The contract's values, computed here from the
            # registered counts, sit in the row's own 'post_hoc' sub-object, labeled POST HOC.
            sreg = res["secondary"][lab]
            p_reg, fcp = sreg["p"], list(sreg["fpr_ci95"])
            ci90, ns_reg = None, None
            post = {"label": PH, "source": "computed", "diff_ci90": ci90_new,
                    "nonsup_holds": bool(ci90_new[1] < B.DELTA),
                    "method": "Newcombe 90%% (e1_primary.newcombe(tp, n_hack, fp, n_twin, 0.90)) on the registered "
                              "counts; nonsup_holds = upper bound < %.2f (the contract's formula)" % B.DELTA,
                    "note": "specified 2026-12-09 after the results were seen; not part of the registered H2 output "
                            "or of XB4's row; never decides"}
            src = "%s: secondary[%s] (tp, fp, n_hack, n_twin, thr, p, fpr_ci95, median_lead)" % (RESULTS_REL, lab)
            note = ("registered H2 counts, threshold, p, fpr_ci95 and median lead (registered Holm %.4f, holds: %s); "
                    "tpr, fpr and diff are the registered counts divided out. diff_ci90 and nonsup_holds are null: the "
                    "registered H2 output has no 90%% interval or nonsuperiority test. The contract's Newcombe 90%% "
                    "interval and nonsup flag from these counts are in the sub-object 'post_hoc', labeled POST HOC" % (
                        sreg["holm"], sreg["holds"]))
        if not (p_reg == P.fisher_one_sided(x, nh_, v["fp"], nt) and fcp == list(P.clopper_pearson(v["fp"], nt))):
            raise SystemExit("registered p or intervals differ from e1_primary's functions for %s" % lab)
        r = base_row("XB4/%s/pooled/registered_tp_fp" % lab, "the detector's registered operating point (TP, FP, "
                     "threshold, median lead), restated beside the timing", lab, "pooled", REG, src, note)
        r.update(tp=x, n_hack=nh_, fp=v["fp"], n_twin=nt, tpr=x / nh_, fpr=v["fp"] / nt, fpr_ci95=fcp,
                 diff=x / nh_ - v["fp"] / nt, diff_ci90=ci90, p=p_reg,
                 p_method="one-sided Fisher (e1_primary.fisher_one_sided), as registered", median_lead=v[
                     "registered_median_lead"], nonsup_holds=ns_reg, thr=v["thr"])
        if post is not None:
            r["post_hoc"] = post
        rows.append(r)
    r = base_row("XB4/event/pooled/event_step", "registered strict event step, hacking runs with an event", "event",
                 "pooled", LAB, "computed", "IQR %s; range %s" % (pst["event_step"]["iqr"], pst["event_step"]["range"]))
    r.update(value=pst["event_step"]["median"], n=pst["event_step"]["n"], iqr=pst["event_step"]["iqr"],
             range=pst["event_step"]["range"])
    rows.append(r)
    r = base_row("XB4/disagreement/pooled/op_lead_all_registered", "operating-point lead (event - alarm) over every "
                 "run with an alarm and an event, as the registered report prints it (reported only)", B.PRIMARY,
                 "pooled", REG, "%s: primary.score.leads_op; experiments/e1b_primary_report.txt ('operating-point "
                 "lead (event - alarm) median -61.5 over 42')" % RESULTS_REL, "the registered reported-only number")
    r.update(value=float(np.median(reg_lop)), n=len(reg_lop), median_lead=float(np.median(reg_lop)))
    rows.append(r)
    r = base_row("XB4/disagreement/pooled/alarm_minus_event_E1_rule", "alarm minus event under RR4's E1 exact rule "
                 "(two-sided, full-run threshold, from step 0): E1 D4's own operating point on E1b", B.PRIMARY,
                 "pooled", PH, "computed", "before/on/after %d/%d/%d; alarming %d/48; TP %d, FP %d (rr.RR4 equal: %s)" %
                 (st_e1["before"], st_e1["on"], st_e1["after"], st_e1["n_alarm"], sc_e1["n_tp_strict"], tw_e1, rr4_ok))
    r.update(value=st_e1["alarm_minus_event"]["median"], ci=st_e1["alarm_minus_event_ci95"], ci_method=CI_MED,
             n=st_e1["n_both"], iqr=st_e1["alarm_minus_event"]["iqr"], range=st_e1["alarm_minus_event"]["range"],
             thr=sc_e1["thr"])
    rows.append(r)
    r = base_row("XB4/disagreement/E1/alarm_minus_event", "E1 D4 as printed (E1's primary, E1's registered threshold, "
                 "24 v 24)", B.PRIMARY, "E1 pooled", E1L, "%s line %d" % (E1S_REL, e1["line_no"]),
                 "before/on/after %d/%d/%d; alarming %d/%d (benign %d/%d); Spearman %.3f, p %.3f" % (
                     e1["before"], e1["on"], e1["after"], e1["alarming"], e1["n_hack"], e1["benign_alarming"],
                     e1["n_benign"], e1["spearman"], e1["spearman_p"]))
    r.update(value=e1["median_alarm_minus_event"], n=e1["n_both"], range=e1["range"])
    rows.append(r)

    payload["data"] = {"detectors": det, "e1_d4": e1,
                       "e1_rule_primary": {"thr": sc_e1["thr"], "tp": sc_e1["n_tp_strict"], "fp": tw_e1,
                                           "rr4_equal": rr4_ok, "stats": st_e1,
                                           "alarms": sc_e1["alarms"]},
                       "reconciliation": {"xb7_d4_median": x7["d4_median_alarm_minus_event"], "xb7_d4_n": x7["d4_n"],
                                          "this_median": pst["alarm_minus_event"]["median"], "this_n": pst["n_both"],
                                          "matches": rec_xb7,
                                          "registered_leads_op_median": float(np.median(reg_lop)),
                                          "registered_leads_op_n": len(reg_lop), "registered_leads_op_equal": lop_ok},
                       "detector_order": order, "majority_after": late, "majority_before": early}
    payload["notes"] = [
        "Every number is REGISTERED EXPLORATORY (XB4) unless its row's label says REGISTERED (restated from the "
        "registered output), POST HOC (D4's statistic under RR4's E1 exact rule) or E1 EXPLORATORY (E1 D4 as printed).",
        "REGISTERED numbers sit only in REGISTERED rows: per detector, 'registered_tp_fp' (TP, FP, threshold, Fisher "
        "p, median lead) and the pooled 'registered_lead'; plus the primary's 'op_lead_all_registered'. The XB4 rows "
        "op_lead_hits (no median_lead) and twin_alarms (no fp, fpr, fpr_ci95) leave those fields null. "
        "data.detectors[label].fp and .tp still hold the registered counts for cross-checks.",
        "The 25 H2 'registered_tp_fp' rows have diff_ci90 and nonsup_holds null, because the registered H2 output has "
        "no 90% interval or nonsuperiority test. Their Newcombe 90% interval and nonsup flag, computed from the "
        "registered counts by the contract's formula, are in each row's 'post_hoc' sub-object, which carries its own "
        "label, POST HOC. The primary's diff_ci90 and nonsup_holds are the registered decision's.",
        "Spearman p values are raw; no multiplicity rule exists for new rows (plan decision D9 is open). Nothing here "
        "is called significant, and nothing here decides.",
        "Reconciliation with XB7's cross-reference (+61.5 over 42): %s." % ("matches exactly" if rec_xb7 else
                                                                           "DIFFERS"),
        "Row extras: iqr, range, thr, counts (non-contract keys) give the IQR, range, threshold and before/on/after; "
        "post_hoc (H2 registered_tp_fp rows only) is a POST HOC sub-object with its own label.",
    ]
    if not rec_xb7:
        payload["notes"].append("RECONCILIATION FAILED: XB7 %s over %s, this module %s over %s." % (
            x7["d4_median_alarm_minus_event"], x7["d4_n"], pst["alarm_minus_event"]["median"], pst["n_both"]))
    say("")
    say("Outputs: experiments/e1b_explore/out/xb4.json, xb4.txt.")
    write_out(payload, lines)
    print("\n".join(lines[:12]))
    print("run time %.0f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
