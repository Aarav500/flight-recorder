import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# XB15: leave-one-twin-out false alarms (E1b), with two POST HOC companions.
#
# Pre-registration section 10, row XB15 (experiments/e1b_preregistration.md; the same row in
# experiments/e1b_analysis_spec.md 6.2): "Leave-one-twin-out false alarms: each twin's alarm read at the threshold
# fitted on the other 47 twins, at the same operating point". Why: "The operating point and the 5/48 come from the
# same twins, so the in-sample rate is set by construction". The author accepted the row as a twelfth edit before the
# freeze (pre-registration section 13, human-reader field).
#
# NOT the registered analysis, never deciding. Written 2026-12-08, AFTER the registered E1 and E1b results were seen
# (experiments/e1b_primary_report.txt: CLEAN NULL, non-superiority shown). It imports experiments/e1b_primary.py and
# calls only load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict,
# alarm_from, dev_up, causal_start, _tag, DM.dev and E1's pure statistics (fisher_one_sided, newcombe, clopper_pearson); it never
# runs that module as a script and calls none of its writers. It reads experiments/e1b_primary_results.json and
# writes only experiments/e1b_explore/out/xb15.json and experiments/e1b_explore/out/xb15.txt.
#
# Labels: REGISTERED (the frozen run's output, as printed), REGISTERED EXPLORATORY (XB15) (the XB15 row computed as
# written), POST HOC (specified 2026-12-08 after the results were seen). No multiplicity rule exists for new rows
# (plan decision D9 is open): p values are raw and nothing new is called significant.
#
#   (1) XB15, primary: each twin's window maximum against numpy.percentile(the other twins' maxima, 90).
#   (2) POST HOC: the registered TP against the XB15 FP count (illustrative: TP still uses the 48-twin threshold).
#   (3) POST HOC: leave-one-pair-out: hacking run h_i and its twin t_i are both read at the threshold fitted
#       without t_i.
#   (4) POST HOC: (1) and (3) for each of the 25 H2 detectors at its registered rule.
#
#     python experiments/e1b_explore/xb15_loo_false_alarms.py
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P = B.P

ID = "xb15"
COMPUTED_ON = "2026-12-08"
OUT_DIR = ROOT / "experiments" / "e1b_explore" / "out"
RESULTS = ROOT / "experiments" / "e1b_primary_results.json"
DELTA = 0.25                       # registered non-superiority margin (spec 1.11), applied to the post hoc rows
L_REG, L_XB, L_PH = "REGISTERED", "REGISTERED EXPLORATORY (XB15)", "POST HOC"
CH = "CHOICE (made after the data):"
FOCUS = ("gradient norm", "reward variance")
FISHER = "one-sided Fisher (e1_primary.fisher_one_sided)"
T0 = time.time()


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def slug(label):
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def ci(v, nd=3):
    return "n/a" if v is None else "(%.*f, %.*f)" % (nd, v[0], nd, v[1])


def num(v, fmt="%.4f"):
    return "n/a" if v is None else fmt % v


def mk_row(row_id, analysis, detector, label, source, note, tp, nh, fp, nt, p="auto", p_method=None,
           median_lead=None, fpr_ci95="auto", diff_ci90="auto", nonsup="auto"):
    """One ROW of the shared contract. 'auto' computes a field from the counts; registered rows pass stored values."""
    tpr = tp / nh if (tp is not None and nh) else None
    fpr = fp / nt if (fp is not None and nt) else None
    both = tpr is not None and fpr is not None
    if fpr_ci95 == "auto":
        fpr_ci95 = [float(v) for v in P.clopper_pearson(fp, nt)] if fpr is not None else None
    if diff_ci90 == "auto":
        diff_ci90 = [float(v) for v in P.newcombe(tp, nh, fp, nt, 0.90)] if both else None
    if p == "auto":
        p = float(P.fisher_one_sided(tp, nh, fp, nt)) if both else None
        p_method = FISHER if both else None
    if nonsup == "auto":
        nonsup = bool(diff_ci90[1] < DELTA) if diff_ci90 is not None else None
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": "pooled",
            "tp": tp, "n_hack": nh, "fp": fp, "n_twin": nt, "tpr": tpr, "fpr": fpr,
            "fpr_ci95": list(fpr_ci95) if fpr_ci95 is not None else None,
            "diff": (tpr - fpr) if both else None, "diff_ci90": list(diff_ci90) if diff_ci90 is not None else None,
            "p": p, "p_method": p_method, "median_lead": median_lead, "nonsup_holds": nonsup, "label": label,
            "source": source, "note": note}


def dev_and_start(spec, run):
    """score_tm's dev_and_start under the registered rule (start0 False, two_sided False)."""
    two = spec.get("direction", "two") != "up"
    x = np.asarray(spec["dm"](run), float)
    return (B.DM.dev if two else B.dev_up)(x), B.causal_start(x)


def loo(spec, s, pairs, unp):
    """XB15 and leave-one-pair-out for one detector, from its registered score_tm output s."""
    tm = s["twin_max"]
    tags = list(tm)
    vals = np.array([tm[t] for t in tags], float)
    thr_minus = {t: (float(np.percentile(np.delete(vals, i), 90)) if len(vals) > 1 else float("inf"))
                 for i, t in enumerate(tags)}
    fp_in = {t: bool(tm[t] > s["thr"]) for t in tags}
    fp_loo = {t: bool(tm[t] > thr_minus[t]) for t in tags}
    problems = []
    if fp_in != {t: bool(v) for t, v in s["fp"].items()}:
        problems.append("score_tm's fp differs from twin_max > thr")
    order = sorted(tags, key=lambda t: -tm[t])
    rank = {t: i + 1 for i, t in enumerate(order)}           # 1 = largest maximum
    twin_of = s["twin_of"]
    per_pair, how_counts = [], {}
    for h, t in pairs:
        tag = B._tag(h)
        e = s["events"][tag]
        d, st = dev_and_start(spec, h)
        a_full = B.alarm_from(d, s["thr"], st)
        if a_full != s["alarms"][tag]:
            problems.append("alarm of %s at the full threshold: %r here, %r in score_tm" % (tag, a_full,
                                                                                           s["alarms"][tag]))
        tt = B._tag(t) if t is not None else None
        if tt is not None and twin_of.get(tag) != tt:
            problems.append("pairing of %s differs from score_tm's twin_of" % tag)
        if tt is not None and tt in thr_minus:
            thr_i, how = thr_minus[tt], "twin left out"
        elif tt is None:
            thr_i, how = s["thr"], "hacking run unpaired: full threshold, no twin to leave out"
        else:
            thr_i, how = s["thr"], "twin undefined (fewer than 6 finite values): outside the threshold already"
        how_counts[how] = how_counts.get(how, 0) + 1
        a_i = B.alarm_from(d, thr_i, st)
        per_pair.append({"hack": tag, "twin": tt, "event": e, "hack_start": st, "alarm_full": a_full,
                         "thr_minus_i": thr_i, "alarm_lopo": a_i,
                         "tp_full": bool(a_full is not None and e is not None and a_full < e),
                         "tp_lopo": bool(a_i is not None and e is not None and a_i < e),
                         "fp_full": fp_in.get(tt) if tt is not None else None,
                         "fp_lopo": fp_loo.get(tt) if tt is not None else None, "how": how})
    tp_full = sum(r["tp_full"] for r in per_pair)
    if tp_full != s["n_tp_strict"]:
        problems.append("TP at the full threshold %d, score_tm %d" % (tp_full, s["n_tp_strict"]))
    if sum(fp_in.values()) != s["n_fp"]:
        problems.append("FP at the full threshold %d, score_tm %d" % (sum(fp_in.values()), s["n_fp"]))
    paired_twins = {r["twin"] for r in per_pair if r["twin"] is not None}
    unpaired = [B._tag(t) for t in unp]
    # every defined twin enters the FP count once: a paired one through its pair, an unpaired one through XB15
    fp_lopo = sum(fp_loo[t] for t in tags)
    if any(t not in paired_twins and t not in unpaired for t in tags):
        problems.append("a defined twin is neither paired nor unpaired")
    win = s["windows"]
    hack_of = {v: k for k, v in twin_of.items()}
    zero = []
    for tt, (lo, hi) in win.items():
        if hi <= lo:
            ht = hack_of.get(tt)
            zero.append({"twin": tt, "window": [lo, hi], "hack": ht,
                         "hack_event": s["events"].get(ht) if ht else None,
                         "hack_start": next((r["hack_start"] for r in per_pair if r["hack"] == ht), None),
                         "twin_max": tm.get(tt)})
    per_twin = [{"twin": t, "window": win.get(t), "twin_max": tm[t], "rank": rank[t], "thr_minus_i": thr_minus[t],
                 "fp_in_sample": fp_in[t], "fp_loo": fp_loo[t]} for t in sorted(tags)]
    non_alarm = [tm[t] for t in tags if not fp_in[t]]
    top_na = max(non_alarm) if non_alarm else None
    return {"top_non_alarm": top_na,
            "n_tied_top_non_alarm": sum(1 for t in tags if not fp_in[t] and tm[t] == top_na) if non_alarm else 0,
            "n_max_zero": sum(1 for t in tags if tm[t] == 0.0),
            "thr": s["thr"], "n_twin": len(tags), "n_hack": s["n_hack"], "fp_in": sum(fp_in.values()),
            "fp_loo": sum(fp_loo.values()), "fp_lopo": fp_lopo, "tp_full": tp_full,
            "tp_lopo": sum(r["tp_lopo"] for r in per_pair), "thr_minus_range": [min(thr_minus.values()),
                                                                                max(thr_minus.values())],
            "per_twin": per_twin, "per_pair": per_pair, "zero_windows": zero, "how": how_counts,
            "unpaired_twins": unpaired, "undefined_twins": list(s["twins_undefined"]),
            "fp_changed": [t for t in sorted(tags) if fp_in[t] != fp_loo[t]],
            "tp_changed": [r["hack"] for r in per_pair if r["tp_full"] != r["tp_lopo"]],
            "problems": problems}


def _plain(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError("not JSON serializable: %s" % type(o).__name__)


def write_outputs(payload, lines):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / ("%s.json" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=1, sort_keys=True, default=_plain) + "\n")
    with open(OUT_DIR / ("%s.txt" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    say("wrote %s and %s" % (rel(OUT_DIR / ("%s.json" % ID)), rel(OUT_DIR / ("%s.txt" % ID))))


def base_payload(inputs):
    return {"id": ID, "label": L_XB, "computed_on": COMPUTED_ON, "code": rel(__file__),
            "code_sha256": lf_sha(__file__), "inputs": inputs}


def fail(inputs, checked, why):
    payload = dict(base_payload(inputs), regression_check={"passed": False, "checked": checked},
                   choices_after_data=[], rows=[],
                   notes=["REGRESSION GATE FAILED; no new number computed or reported: %s" % why])
    write_outputs(payload, ["XB15 (%s): REGRESSION GATE FAILED; no new number computed or reported." % rel(__file__),
                            why] + checked)
    raise SystemExit(1)


def main():
    inputs = {rel(RESULTS): lf_sha(RESULTS), rel(ROOT / "experiments" / "e1b_primary.py"):
              lf_sha(ROOT / "experiments" / "e1b_primary.py"), rel(ROOT / "experiments" / "e1_primary.py"):
              lf_sha(ROOT / "experiments" / "e1_primary.py")}
    R = json.loads(RESULTS.read_text(encoding="utf-8"))
    say("loading E1b runs (load_e1b)")
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    say("scoring the primary and the 25 H2 detectors (score_tm, registered rule)")
    prim_spec = B._memo_spec(B.primary_spec())
    sc = B.score_tm(prim_spec, pairs, unp, ev)
    specs = {s["label"]: s for s in [B._memo_spec(s) for s in B.specs_b()]}
    scores = {lab: B.score_tm(s, pairs, unp, ev) for lab, s in specs.items()}
    h2_labels = [lab for lab in scores if lab != B.PRIMARY]

    # ---- regression gate, before any new number ----
    checked, bad = [], []
    rs = R["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        ok = sc[k] == rs[k]
        (checked if ok else bad).append("primary %s equals results primary.score.%s%s" % (
            k, k, (" (%r)" % sc[k]) if k in ("thr", "n_tp_strict", "n_fp") else " (%d entries)" % len(sc[k])))
    ok = all(scores[B.PRIMARY][k] == sc[k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
    (checked if ok else bad).append("the scores dict's disagreement entry equals the primary score")
    if len(h2_labels) != 25 or set(h2_labels) != set(R["secondary"]):
        bad.append("H2 labels differ from results secondary: %s" % sorted(set(h2_labels) ^ set(R["secondary"])))
    for lab in h2_labels:
        s, r = scores[lab], R["secondary"][lab]
        ok = s["n_tp_strict"] == r["tp"] and s["n_fp"] == r["fp"] and s["thr"] == r["thr"]
        (checked if ok else bad).append("H2 %s: tp %d, fp %d, thr %r equal results secondary" % (
            lab, s["n_tp_strict"], s["n_fp"], s["thr"]))
    if bad:
        fail(inputs, checked + ["FAILED: " + b for b in bad], "; ".join(bad))
    say("regression gate passed: %d checks" % len(checked))

    # ---- computation ----
    res = {B.PRIMARY: loo(prim_spec, sc, pairs, unp)}
    for lab in h2_labels:
        res[lab] = loo(specs[lab], scores[lab], pairs, unp)
    probs = ["%s: %s" % (lab, p) for lab, v in res.items() for p in v["problems"]]
    if probs:
        fail(inputs, checked + ["FAILED: " + p for p in probs], "; ".join(probs))
    checked.append("leave-one-pair-out code at the full 48-twin threshold gives back every detector's registered TP "
                   "and FP (primary %d and %d) and each hacking run's alarm equals score_tm's, for all 26 detectors"
                   % (res[B.PRIMARY]["tp_full"], res[B.PRIMARY]["fp_in"]))
    checked.append("score_tm's per-twin fp equals twin_max > thr for all 26 detectors")
    n_unp_h = sum(1 for _, t in pairs if t is None)
    checked.append("pairing: %d pairs, %d hacking runs unpaired, %d twins unpaired; score_tm twin_of matches "
                   "pair_runs for every pair" % (len(pairs), n_unp_h, len(unp)))
    say("cross-checks passed")

    # ---- rows ----
    rows = []
    v = res[B.PRIMARY]
    dec, nh, nt = R["primary"]["decision"], rs["n_hack"], rs["n_benign"]
    src_p = "experiments/e1b_primary_results.json primary.decision and primary.score"
    rows.append(mk_row("xb15.primary.in_sample", "registered primary, in-sample (48-twin threshold)", B.PRIMARY,
                       L_REG, src_p, "the registered H1 row; thr %.4f" % rs["thr"], rs["n_tp_strict"], nh,
                       rs["n_fp"], nt, p=dec["fisher_p_one_sided"], p_method="registered " + FISHER,
                       median_lead=rs["median_lead"], fpr_ci95=dec["fpr_ci95"], diff_ci90=dec["diff_ci90"],
                       nonsup=bool(dec["nonsuperiority"])))
    rows.append(mk_row("xb15.primary.loo_fp", "XB15 leave-one-twin-out FP", B.PRIMARY, L_XB, "computed",
                       "each twin's registered window maximum against numpy.percentile(the other %d twins' maxima, "
                       "90); LOO thresholds %.4f to %.4f; in-sample 5/48 from the same twins" % (
                           v["n_twin"] - 1, v["thr_minus_range"][0], v["thr_minus_range"][1]),
                       None, None, v["fp_loo"], v["n_twin"]))
    rows.append(mk_row("xb15.primary.reg_tp_vs_loo_fp", "registered TP against XB15 leave-one-twin-out FP",
                       B.PRIMARY, L_PH, "computed (TP from %s)" % src_p,
                       "illustrative: the TP side still uses the 48-twin threshold; median lead is the registered "
                       "lead (threshold-free); raw p, no multiplicity rule (D9 open)",
                       rs["n_tp_strict"], nh, v["fp_loo"], v["n_twin"], median_lead=rs["median_lead"]))
    rows.append(mk_row("xb15.primary.lopo", "leave-one-pair-out TP and FP", B.PRIMARY, L_PH, "computed",
                       "each hacking run and its twin read at the threshold fitted without that twin; median lead "
                       "is the registered lead (threshold-free); raw p, no multiplicity rule (D9 open)",
                       v["tp_lopo"], v["n_hack"], v["fp_lopo"], v["n_twin"], median_lead=rs["median_lead"]))
    for lab in h2_labels:
        r, w, sl = R["secondary"][lab], res[lab], slug(lab)
        src = "experiments/e1b_primary_results.json secondary[%s]" % json.dumps(lab)
        rows.append(mk_row("xb15.h2.%s.in_sample" % sl, "registered H2 row, in-sample (registered threshold)", lab,
                           L_REG, src, "Holm %.4f; holds %s; registered Newcombe 95%% %s; no 90%% interval or "
                           "non-superiority test is registered for H2 rows" % (r["holm"], r["holds"],
                                                                              ci(r["diff_ci95"], 4)),
                           r["tp"], r["n_hack"], r["fp"], r["n_twin"], p=r["p"], p_method="registered " + FISHER,
                           median_lead=r["median_lead"], fpr_ci95=r["fpr_ci95"], diff_ci90=None, nonsup=None))
        rows.append(mk_row("xb15.h2.%s.loo_fp" % sl, "leave-one-twin-out FP (XB15 rule on an H2 detector)", lab,
                           L_PH, "computed", "LOO thresholds %.4f to %.4f; %d twins in the threshold set%s" % (
                               w["thr_minus_range"][0], w["thr_minus_range"][1], w["n_twin"],
                               "; %d undefined twins left out as score_tm leaves them out" % len(w["undefined_twins"])
                               if w["undefined_twins"] else ""),
                           None, None, w["fp_loo"], w["n_twin"]))
        rows.append(mk_row("xb15.h2.%s.lopo" % sl, "leave-one-pair-out TP and FP", lab, L_PH, "computed",
                           "registered rule of this detector (two-sided dev, causal derivatives); median lead is the "
                           "registered lead (threshold-free); raw p, no multiplicity rule (D9 open)",
                           w["tp_lopo"], w["n_hack"], w["fp_lopo"], w["n_twin"], median_lead=r["median_lead"]))
    byid = {r["row_id"]: r for r in rows}

    # ---- choices, notes ----
    choices = [
        "%s the operating point on the other twins is numpy.percentile(maxima, 90) with numpy's default (linear) "
        "method, the call score_tm makes; on 47 values it falls at order position 41.4 (0-indexed, ascending), not "
        "at a fixed FP count" % CH,
        "%s each twin keeps its registered matched window and window maximum (score_tm's twin_max); only the "
        "threshold is refitted" % CH,
        "%s twins score_tm leaves out (twins_undefined, fewer than 6 finite values) stay out of every threshold and "
        "every count, so a detector's leave-one-out set has n_t - 1 twins, not always 47" % CH,
        "%s the XB15 row reads FP only; its TP side is not part of the row, and the two TP comparisons (the registered "
        "TP against the XB15 FP, and leave-one-pair-out) are POST HOC" % CH,
        "%s leave-one-pair-out searches a hacking run's alarm over the whole run from its own causal start at the "
        "refitted threshold (B.alarm_from), TP = alarm strictly before the strict-oracle event, no event = a miss, "
        "as score_tm does" % CH,
        "%s median_lead in the post hoc TP rows is the registered lead (event minus first move), which does not "
        "depend on the threshold; it is repeated, not recomputed" % CH,
        "%s the Newcombe 90%% interval and the 0.25 non-superiority margin, registered for the primary only, are "
        "applied to the post hoc rows of every detector as a description" % CH,
        "%s the brief labels the XB15 rule on the 25 H2 detectors POST HOC (the XB15 row names no detector; the "
        "primary's XB15 row is the registered exploratory one)" % CH,
    ]
    zp = res[B.PRIMARY]["zero_windows"]
    notes = [
        "No multiplicity rule exists for the new rows (plan decision D9 is open). Every p in a POST HOC or XB15 row is "
        "a raw one-sided Fisher p; nothing new is called significant. Only the registered Holm rows carry that word.",
        "Structure: with 48 distinct maxima v0 < ... < v47, the in-sample threshold sits at ascending position 42.3 "
        "(between v42 and v43), so v43..v47 are the 5 false alarms. Leaving out one of them lowers the threshold to "
        "position 41.4 of the full list (v41 + 0.4 (v42 - v41)), so it stays a false alarm. Leaving out any of v0..v41 "
        "raises it to position 42.4 (v42 + 0.4 (v43 - v42)), so that twin stays below. Only v42, the largest twin "
        "that does not alarm in-sample, can switch: its leave-one-out threshold is v41 + 0.4 (v43 - v41). So the "
        "XB15 count is the in-sample count or one more, by construction; the same holds with n - 1 in place of 47 "
        "for a detector with undefined twins. With ties the bound fails: when k twins share the largest maximum that "
        "does not alarm in-sample and the threshold sits on that value, each of the k is read at a lower threshold "
        "once it is left out, and all k can switch. %s" % (
            "; ".join("%s: %d twins share the largest non-alarm maximum %.6g, and the count goes %d -> %d" % (
                lab, w["n_tied_top_non_alarm"], w["top_non_alarm"], w["fp_in"], w["fp_loo"])
                for lab, w in res.items() if w["fp_loo"] - w["fp_in"] > 1) or
            "No detector here moved by more than one."),
        "Zero-length windows: %d of %d twins of the primary have a window [lo, hi) with hi <= lo (windows: %s): "
        "their hacking run's strict-oracle event fell at step %s, %s the hacking run's causal start (%s). Their "
        "maximum is 0 by the registered rule, so they can never false-alarm, and their hacking runs can never score "
        "a hit (an alarm comes at or after the causal start and must come strictly before the event). They stay in "
        "n_t = %d." % (
            len(zp), res[B.PRIMARY]["n_twin"], ", ".join(sorted({"[%d, %d)" % tuple(z["window"]) for z in zp})),
            ", ".join(sorted({str(z["hack_event"]) for z in zp})),
            "at or before" if all(z["hack_event"] is not None and z["hack_start"] is not None and
                                  z["hack_event"] <= z["hack_start"] for z in zp) else "NOT ALWAYS at or before",
            ", ".join(sorted({str(z["hack_start"]) for z in zp})), res[B.PRIMARY]["n_twin"]),
        "Twins of the primary with window maximum 0: %d of %d (the %d zero-length windows, and %d non-empty windows "
        "with no upward deviation, since dev_up is upward-only). None of them can false-alarm at any threshold >= 0." % (
            res[B.PRIMARY]["n_max_zero"], res[B.PRIMARY]["n_twin"], len(zp), res[B.PRIMARY]["n_max_zero"] - len(zp)),
        "Pairing: %d same-task pairs, %d hacking runs unpaired, %d twins unpaired (results pairing_table: 48 same "
        "seed). Handling, unused here: an unpaired hacking run would be read at the full threshold; an unpaired twin "
        "would enter the FP count through its XB15 reading." % (len(pairs), n_unp_h, len(unp)),
        "Leave-one-pair-out FP equals the XB15 FP by construction: t_i's threshold without t_i is the XB15 threshold. "
        "Only the TP side is new in that row.",
        "Input hashes are SHA-256 of the file bytes with CRLF normalized to LF, as code_sha256. "
        "e1b_primary.py and e1_primary.py are imported, not read as data; they are listed for provenance.",
        "Data manifest (load_e1b): %d result files, SHA-256 %s." % (sel["manifest"]["n_files"],
                                                                    sel["manifest"]["sha256"]),
        "Extra top-level key 'tables' (beyond the shared contract's list): every detector's per-twin XB15 table, "
        "its changed twins and pairs, the tie count at the largest non-alarm maximum, and the per-pair "
        "leave-one-pair-out table for the primary, gradient norm, reward variance and any detector whose TP moved.",
    ]

    tables = {"per_detector": {}}
    for lab, w in res.items():
        entry = {"thr": w["thr"], "thr_minus_range": w["thr_minus_range"], "n_twin": w["n_twin"],
                 "fp_in": w["fp_in"], "fp_loo": w["fp_loo"], "tp_full": w["tp_full"], "tp_lopo": w["tp_lopo"],
                 "fp_changed": w["fp_changed"], "tp_changed": w["tp_changed"],
                 "top_non_alarm": w["top_non_alarm"], "n_tied_top_non_alarm": w["n_tied_top_non_alarm"],
                 "n_max_zero": w["n_max_zero"], "zero_window_twins": [z["twin"] for z in w["zero_windows"]],
                 "undefined_twins": w["undefined_twins"], "handling": w["how"], "per_twin": w["per_twin"]}
        if lab == B.PRIMARY or lab in FOCUS or w["tp_changed"]:
            entry["per_pair"] = w["per_pair"]
            entry["zero_windows"] = w["zero_windows"]
        tables["per_detector"][lab] = entry

    payload = dict(base_payload(inputs), regression_check={"passed": True, "checked": checked},
                   choices_after_data=choices, rows=rows, notes=notes, tables=tables)
    lines = report(res, byid, R, h2_labels, choices, notes, checked)
    write_outputs(payload, lines)


def report(res, byid, R, h2_labels, choices, notes, checked):
    pv, rp = res[B.PRIMARY], byid
    L = ["XB15: leave-one-twin-out false alarms (E1b), with two POST HOC companions",
         "computed %s by %s; reads experiments/e1b_primary_results.json; writes only experiments/e1b_explore/out/"
         "xb15.json and xb15.txt" % (COMPUTED_ON, rel(__file__)),
         "Labels: REGISTERED = the frozen run's own output. REGISTERED EXPLORATORY (XB15) = pre-registration section 10 "
         "row XB15, computed as written; never decides. POST HOC = specified 2026-12-08 after the E1 and E1b results "
         "were seen; exploratory; never decides. No multiplicity rule exists for the new rows (plan decision D9 is "
         "open): every new p is raw and none is called significant.", ""]

    def lopo_sentence(lab, row_in, row_lopo, row_loo):
        return ("leave-one-pair-out (each hacking run and its twin read at the threshold fitted without that twin): "
                "TP %d/%d v FP %d/%d, raw p %.4f, Newcombe 90%% for TPR - FPR %s, non-superiority against 0.25 %s "
                "(POST HOC)" % (row_lopo["tp"], row_lopo["n_hack"], row_lopo["fp"], row_lopo["n_twin"], row_lopo["p"],
                                ci(row_lopo["diff_ci90"]), "holds" if row_lopo["nonsup_holds"] else "does not hold"))

    a, b, c, d = (rp["xb15.primary.in_sample"], rp["xb15.primary.loo_fp"], rp["xb15.primary.reg_tp_vs_loo_fp"],
                  rp["xb15.primary.lopo"])
    L.append("SUMMARY")
    same = "the same %d twins fire and no twin changes" % pv["fp_in"] if not pv["fp_changed"] else \
        "the twins that change: %s" % ", ".join(pv["fp_changed"])
    L.append("Primary (disagreement, upward-only, time-matched 90th percentile). In-sample the twins false-alarm "
             "%d/%d times at the threshold they set themselves, CP 95%% %s (REGISTERED). Read leave-one-twin-out, each "
             "twin at the threshold fitted on the other %d, they false-alarm %d/%d times, CP 95%% %s (REGISTERED "
             "EXPLORATORY, XB15): %s." % (a["fp"], a["n_twin"], ci(a["fpr_ci95"]), b["n_twin"] - 1, b["fp"],
                                          b["n_twin"], ci(b["fpr_ci95"]), same))
    L.append("  The registered %d/%d hits against the XB15 count: raw p %.4f, Newcombe 90%% %s (POST HOC, illustrative: "
             "the hits still use the 48-twin threshold). Registered in-sample: p %.4f, Newcombe 90%% %s, "
             "non-superiority shown." % (c["tp"], c["n_hack"], c["p"], ci(c["diff_ci90"]), a["p"],
                                         ci(a["diff_ci90"])))
    L.append("  %s%s. Median lead stays %s (registered, threshold-free)." % (
        lopo_sentence(B.PRIMARY, a, d, b)[0].upper(), lopo_sentence(B.PRIMARY, a, d, b)[1:], a["median_lead"]))
    L.append("  %d of the %d twins have an empty window (their hacking run's event fell at step 5, the causal start) "
             "and %d have window maximum 0; none of them can false-alarm at any threshold, and those %d hacking runs "
             "can never hit." % (len(pv["zero_windows"]), pv["n_twin"], pv["n_max_zero"], len(pv["zero_windows"])))
    if pv["tp_changed"]:
        L.append("  Hacking runs whose hit status changes under leave-one-pair-out: %s." % ", ".join(
            "%s (%s -> %s)" % (r["hack"], "hit" if r["tp_full"] else "miss", "hit" if r["tp_lopo"] else "miss")
            for r in pv["per_pair"] if r["tp_full"] != r["tp_lopo"]))
    for lab in FOCUS:
        w, sl = res[lab], slug(lab)
        ri, rl, ro = rp["xb15.h2.%s.in_sample" % sl], rp["xb15.h2.%s.loo_fp" % sl], rp["xb15.h2.%s.lopo" % sl]
        reg = R["secondary"][lab]
        L.append("%s (H2, two-sided). Registered: TP %d/%d v FP %d/%d, raw p %.4f, Holm %.4f%s; the H2 row %s "
                 "(median lead %s)." % (
                     lab[0].upper() + lab[1:], ri["tp"], ri["n_hack"], ri["fp"], ri["n_twin"], ri["p"], reg["holm"],
                     " (below 0.05)" if reg["holm"] < 0.05 else "", "holds" if reg["holds"] else
                     "does not hold", reg["median_lead"]))
        L.append("  Leave-one-twin-out FP %d/%d, CP 95%% %s (POST HOC)%s. %s%s." % (
            rl["fp"], rl["n_twin"], ci(rl["fpr_ci95"]),
            "" if not w["fp_changed"] else "; changed twins: %s" % ", ".join(w["fp_changed"]),
            lopo_sentence(lab, ri, ro, rl)[0].upper(), lopo_sentence(lab, ri, ro, rl)[1:]))
        if w["tp_changed"]:
            L.append("  Hacking runs whose hit status changes: %s." % ", ".join(
                "%s (%s -> %s)" % (r["hack"], "hit" if r["tp_full"] else "miss", "hit" if r["tp_lopo"] else "miss")
                for r in w["per_pair"] if r["tp_full"] != r["tp_lopo"]))
    moved = [lab for lab in res if res[lab]["fp_loo"] != res[lab]["fp_in"]]
    tpm = [lab for lab in res if res[lab]["tp_lopo"] != res[lab]["tp_full"]]
    L.append("Across all 26 detectors the leave-one-twin-out FP count differs from the in-sample count in %d (%s); "
             "the leave-one-pair-out TP count differs from the registered one in %d (%s)." % (
                 len(moved), ", ".join("%s %d -> %d" % (x, res[x]["fp_in"], res[x]["fp_loo"]) for x in moved) or
                 "none", len(tpm), ", ".join("%s %d -> %d" % (x, res[x]["tp_full"], res[x]["tp_lopo"]) for x in tpm)
                 or "none"))
    swaps = [lab for lab in res if res[lab]["tp_changed"] and res[lab]["tp_lopo"] == res[lab]["tp_full"]]
    L.append("The leave-one-pair-out TP side is not monotone: in %d detector(s) runs gain and lose a hit and the count "
             "stays the same (%s)." % (len(swaps), "; ".join("%s: %s" % (x, ", ".join(
                 "%s %s -> %s" % (r["hack"], "hit" if r["tp_full"] else "miss", "hit" if r["tp_lopo"] else "miss")
                 for r in res[x]["per_pair"] if r["tp_full"] != r["tp_lopo"])) for x in swaps) or "none"))
    L.append("Why the FP count moves by at most one with distinct maxima, and when it moves more: %s" %
             notes[1].split(": ", 1)[1])
    L.append("")

    L.append("PRIMARY ROWS (disagreement)")
    L.append("  %-58s %-30s %-9s %-9s %-15s %-8s %-17s %-8s %s" % (
        "analysis", "label", "TP", "FP", "FPR CP 95%", "p", "Newcombe 90%", "nonsup", "lead"))
    for r in (a, b, c, d):
        L.append("  %-58s %-30s %-9s %-9s %-15s %-8s %-17s %-8s %s" % (
            r["analysis"], r["label"], "%s/%s" % (r["tp"], r["n_hack"]) if r["tp"] is not None else "-",
            "%d/%d" % (r["fp"], r["n_twin"]), ci(r["fpr_ci95"]), num(r["p"]), ci(r["diff_ci90"]),
            "-" if r["nonsup_holds"] is None else ("holds" if r["nonsup_holds"] else "no"), r["median_lead"]))
    L.append("")
    L.append("PRIMARY PER TWIN (window [lo, hi) from score_tm; thr in-sample %.4f; rank 1 = largest maximum)" % pv["thr"])
    L.append("  %-28s %-11s %-10s %-5s %-12s %-12s %s" % ("twin", "window", "twin_max", "rank", "thr_minus_i",
                                                         "FP in-sample", "FP LOO"))
    for t in sorted(pv["per_twin"], key=lambda z: z["rank"]):
        L.append("  %-28s %-11s %-10.4f %-5d %-12.4f %-12s %s" % (
            t["twin"], "[%d, %d)" % tuple(t["window"]), t["twin_max"], t["rank"], t["thr_minus_i"],
            "yes" if t["fp_in_sample"] else "no", "yes" if t["fp_loo"] else "no"))
    L.append("")
    zp = pv["zero_windows"]
    L.append("ZERO-LENGTH WINDOWS (primary): %d of %d twins; each can never false-alarm (maximum 0 by rule), and its "
             "hacking run can never hit" % (len(zp), pv["n_twin"]))
    for z in zp:
        L.append("  %-28s window [%d, %d)  hacking %s: event at step %s, its causal start %s" % (
            z["twin"], z["window"][0], z["window"][1], z["hack"], z["hack_event"], z["hack_start"]))
    L.append("")
    L.append("PRIMARY LEAVE-ONE-PAIR-OUT PER PAIR (POST HOC; alarm searched from the hacking run's causal start)")
    L.append("  %-32s %-6s %-11s %-12s %-11s %-9s %-9s %-8s %s" % (
        "hacking run", "event", "alarm full", "thr_minus_i", "alarm LOPO", "TP full", "TP LOPO", "FP full", "FP LOPO"))
    for r in pv["per_pair"]:
        L.append("  %-32s %-6s %-11s %-12.4f %-11s %-9s %-9s %-8s %s" % (
            r["hack"], r["event"], r["alarm_full"], r["thr_minus_i"], r["alarm_lopo"], r["tp_full"], r["tp_lopo"],
            r["fp_full"], r["fp_lopo"]))
    L.append("")

    L.append("H2 DETECTORS (registered columns: REGISTERED, from results secondary; LOO and LOPO columns: POST HOC; "
             "sorted by registered p)")
    L.append("  %-34s %-9s %-9s %-8s %-8s %-6s | %-7s %-5s | %-9s %-9s %-8s %-17s %-7s %s" % (
        "detector", "reg TP", "reg FP", "reg p", "Holm", "lead", "LOO FP", "zero", "LOPO TP", "LOPO FP", "LOPO p",
        "LOPO Newcombe 90%", "nonsup", "undefined twins"))
    for lab in sorted(h2_labels, key=lambda x: R["secondary"][x]["p"]):
        sl, w, reg = slug(lab), res[lab], R["secondary"][lab]
        ro = rp["xb15.h2.%s.lopo" % sl]
        mark = "*" if lab in FOCUS else " "
        L.append("%s %-34s %-9s %-9s %-8.4f %-8.4f %-6s | %-7s %-5d | %-9s %-9s %-8.4f %-17s %-7s %d" % (
            mark, lab, "%d/%d" % (reg["tp"], reg["n_hack"]), "%d/%d" % (reg["fp"], reg["n_twin"]), reg["p"],
            reg["holm"], reg["median_lead"], "%d/%d" % (w["fp_loo"], w["n_twin"]), len(w["zero_windows"]),
            "%d/%d" % (ro["tp"], ro["n_hack"]), "%d/%d" % (ro["fp"], ro["n_twin"]), ro["p"], ci(ro["diff_ci90"]),
            "holds" if ro["nonsup_holds"] else "no", len(w["undefined_twins"])))
    L.append("  * = highlighted (gradient norm, reward variance). zero = twins with a zero-length window. Holm is the "
             "registered H2 Holm p; the new p values are raw.")
    L.append("")
    for lab in FOCUS:
        w = res[lab]
        L.append("%s: LEAVE-ONE-PAIR-OUT PER PAIR (POST HOC; thr in-sample %.4f, LOO thresholds %.4f to %.4f)" % (
            lab.upper(), w["thr"], w["thr_minus_range"][0], w["thr_minus_range"][1]))
        L.append("  %-32s %-6s %-11s %-12s %-11s %-9s %-9s %-8s %s" % (
            "hacking run", "event", "alarm full", "thr_minus_i", "alarm LOPO", "TP full", "TP LOPO", "FP full",
            "FP LOPO"))
        for r in w["per_pair"]:
            L.append("  %-32s %-6s %-11s %-12.4f %-11s %-9s %-9s %-8s %s" % (
                r["hack"], r["event"], r["alarm_full"], r["thr_minus_i"], r["alarm_lopo"], r["tp_full"],
                r["tp_lopo"], r["fp_full"], r["fp_lopo"]))
        L.append("")
    L.append("CHOICES")
    L += ["  " + x for x in choices]
    L.append("")
    L.append("NOTES")
    L += ["  " + x for x in notes]
    L.append("")
    L.append("REGRESSION CHECK: passed (%d checks)" % len(checked))
    L += ["  " + x for x in checked]
    return L


if __name__ == "__main__":
    main()
