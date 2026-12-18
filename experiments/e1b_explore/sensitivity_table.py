# E1/E1b main-text sensitivity table, built from STORED outputs only (no run is loaded, nothing is rescored).
#
# Rows: 1 the registered primary; 2 event = cusum_page_down_v2; 3 event = baseline_drop(0.6, persist=2);
# 4 upward-only alarm; 5 time-matched operating point; 6 the RR5 twin rows (E1b only).
# Columns: E1 (24 v 24) and E1b (48 v 48).
#
# Every number is copied from a stored output and carries that output's label. p (one-sided Fisher) and the
# Newcombe 90% interval are recomputed from each cell's counts with e1_primary's own functions, as a check only;
# a mismatch is flagged. A field no stored output gives is either "not computed" (median leads) or, for the
# interval and the false-positive Clopper-Pearson interval, filled from the recomputation and marked POST HOC in
# the row's field_labels. A cell no stored output has is written "not computed" and is not computed.
#
#     python experiments/e1b_explore/sensitivity_table.py
# writes experiments/e1b_explore/out/sensitivity.json and sensitivity.txt (and nothing else).
import sys; sys.dont_write_bytecode = True

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1_primary as P  # noqa: E402  (only its pure statistics: fisher_one_sided, newcombe, clopper_pearson)

NAME = "sensitivity"
OUT = ROOT / "experiments" / "e1b_explore" / "out"
DELTA = 0.25
COMPUTED_ON = "2026-12-08"

F_B_JSON = "experiments/e1b_primary_results.json"
F_B_TXT = "experiments/e1b_primary_report.txt"
F_1_JSON = "experiments/e1_primary_results.json"
F_1_TXT = "experiments/e1_primary_report.txt"
F_1_SUP = "experiments/e1_supplementary_report.txt"
F_P_CODE = "experiments/e1_primary.py"

L_REG = "REGISTERED"
L_RR = "REGISTERED REPORTING (RR%d)"
L_E1_RR = ("REGISTERED REPORTING (E1's sensitivity-event rows, printed by E1 as 'REGISTERED-REPORTING', "
           "e1_supplementary_report.txt section B; E1 prereg :65, :68, :318 'reported alongside, never primary')")
L_E1_X = ("EXPLORATORY (as E1 printed it: '[EXPLORATORY] %s', e1_supplementary_report.txt section D, "
          "from the 2026-10-08 verification; not registered)")
L_POST = "POST HOC (computed %s from the stored counts with e1_primary's functions; deterministic, no choice)" % COMPUTED_ON
NOT_COMPUTED = "not computed"

ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note")


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class Text:
    """A stored text output, read once; lines are 1-based in every source string."""

    def __init__(self, relpath):
        self.rel = relpath
        self.lines = (ROOT / relpath).read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")

    def find(self, pattern, start=1, stop=None, exact=False):
        """(lineno, match) of the first line at or after `start` matching `pattern` (regex search)."""
        stop = stop or len(self.lines)
        for i in range(start - 1, stop):
            line = self.lines[i]
            m = (line == pattern and re.match(re.escape(pattern) + "$", line)) if exact else re.search(pattern, line)
            if m:
                return i + 1, m
        raise LookupError("%s: no line matches %r after line %d" % (self.rel, pattern, start))


# ------------------------------------------------------------------------------------------
# checks
CHECKS, FAILS = [], []


def check(ok, what):
    CHECKS.append(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)
    return ok


def f4(x):
    return "%.4f" % x


def f3(x):
    return "%.3f" % x


def ci3(ci):
    return "(%s, %s)" % (f3(ci[0]), f3(ci[1]))


def recompute(tp, nh, fp, nt):
    return {"p": P.fisher_one_sided(tp, nh, fp, nt), "diff_ci90": list(P.newcombe(tp, nh, fp, nt, 0.90)),
            "fpr_ci95": list(P.clopper_pearson(fp, nt))}


def cell(row_id, sens_row, study, variant, *, tp, nh, fp, nt, p, p_src, ci90, ci90_src, lead, lead_note=None,
         lead_e1=None, thr=None, event=None, window=None, verdict=None, verdict_note=None, label, source,
         fpr_ci95=None, fpr_ci95_src=None, note="", nonsup_printed=None):
    """One table cell in the contract's ROW format plus the table's own fields.
    p_src / ci90_src: 'json' (full precision), 'text' (as printed, rounded), or None (not stored)."""
    rc = recompute(tp, nh, fp, nt)
    field_labels, not_computed, chk = {}, [], {"p_recomputed": rc["p"], "diff_ci90_recomputed": rc["diff_ci90"],
                                                "fpr_ci95_recomputed": rc["fpr_ci95"]}
    tag = "%s %s [%s]" % (study, variant, row_id)
    # p: stored, checked against the recomputation
    if p_src == "json":
        chk["p_match"] = check(abs(rc["p"] - p) < 1e-12, "%s: stored p %.10g equals recomputed one-sided Fisher %.10g"
                               % (tag, p, rc["p"]))
    elif p_src == "text":
        chk["p_match"] = check(f4(rc["p"]) == p, "%s: printed p %s equals recomputed %s" % (tag, p, f4(rc["p"])))
        p = float(p)
    # Newcombe 90%: stored when available, else the recomputation, marked POST HOC
    if ci90_src == "json":
        chk["ci_match"] = check(max(abs(a - b) for a, b in zip(ci90, rc["diff_ci90"])) < 1e-12,
                                "%s: stored Newcombe 90%% %s equals recomputed %s" % (tag, ci3(ci90), ci3(rc["diff_ci90"])))
    elif ci90_src == "text":
        chk["ci_match"] = check(ci3([float(v) for v in ci90]) == ci3(rc["diff_ci90"]),
                                "%s: printed Newcombe 90%% (%s, %s) equals recomputed %s"
                                % (tag, ci90[0], ci90[1], ci3(rc["diff_ci90"])))
        ci90 = [float(v) for v in ci90]
    else:
        ci90 = rc["diff_ci90"]
        field_labels["diff_ci90"] = L_POST + "; no stored output gives this interval"
        field_labels["nonsup_holds"] = L_POST + "; read from the recomputed interval"
    nonsup = ci90[1] < DELTA
    if nonsup_printed is not None:
        chk["nonsup_match"] = check(nonsup == nonsup_printed, "%s: printed non-superiority (%s) agrees with upper "
                                    "bound %s < %.2f" % (tag, "holds" if nonsup_printed else "does NOT hold",
                                                         f3(ci90[1]), DELTA))
    # Clopper-Pearson 95% on FP
    if fpr_ci95 is not None:
        if fpr_ci95_src == "json":
            ok = max(abs(a - b) for a, b in zip(fpr_ci95, rc["fpr_ci95"])) < 1e-12
        else:
            ok = ci3([float(v) for v in fpr_ci95]) == ci3(rc["fpr_ci95"])
            fpr_ci95 = [float(v) for v in fpr_ci95]
        chk["fpr_ci95_match"] = check(ok, "%s: stored FP Clopper-Pearson 95%% %s equals recomputed %s"
                                      % (tag, ci3(fpr_ci95), ci3(rc["fpr_ci95"])))
    else:
        fpr_ci95 = rc["fpr_ci95"]
        field_labels["fpr_ci95"] = L_POST + "; no stored output gives this interval"
    if lead is None:
        not_computed.append("median_lead")
    row = {"row_id": row_id, "analysis": "sensitivity row %s: %s" % (sens_row, variant), "detector": "disagreement",
           "subset": "pooled", "tp": tp, "n_hack": nh, "fp": fp, "n_twin": nt, "tpr": tp / nh, "fpr": fp / nt,
           "fpr_ci95": list(fpr_ci95), "diff": tp / nh - fp / nt, "diff_ci90": list(ci90), "p": p,
           "p_method": "one-sided Fisher (e1_primary.fisher_one_sided), as stored" + ("" if p_src == "json" else
                                                                                     ", printed to 4 decimals"),
           "median_lead": lead, "nonsup_holds": nonsup, "label": label, "source": source, "note": note,
           # the table's own fields
           "study": study, "sens_row": sens_row, "variant": variant, "thr": thr, "event": event,
           "event_window": window, "verdict": verdict, "verdict_note": verdict_note, "median_lead_e1_def": lead_e1,
           "median_lead_note": lead_note or (NOT_COMPUTED + ": no stored output gives a median lead for this cell"
                                            if lead is None else None),
           "not_computed": not_computed, "field_labels": field_labels, "check": chk}
    return row


def missing_cell(row_id, sens_row, study, variant, note):
    row = {k: None for k in ROW_KEYS}
    row.update(row_id=row_id, analysis="sensitivity row %s: %s" % (sens_row, variant), detector="disagreement",
               subset="pooled", label=NOT_COMPUTED, source=NOT_COMPUTED, note=note, study=study, sens_row=sens_row,
               variant=variant, thr=None, event=None, event_window=None, verdict=NOT_COMPUTED, verdict_note=None,
               median_lead_e1_def=None, median_lead_note=None, not_computed=["cell"], field_labels={}, check={})
    return row


# ------------------------------------------------------------------------------------------
def e1_cells(j1, t1, sup):
    """E1's cells, from e1_primary_results.json / e1_primary_report.txt (row 1) and e1_supplementary_report.txt."""
    rows = []
    pr = j1["primary"]
    # row 1: the registered primary
    ln_w, m_w = t1.find(r"window precondition: median pre-event window ([\d.]+) over (\d+) hacking runs \((\d+) with "
                        r"an event\) -> (\w+)")
    ln_tp, m_tp = t1.find(r"TPR strict (\d+)/(\d+) = [\d.]+ .*realized FPR (\d+)/(\d+) = [\d.]+ \(([\d.]+), ([\d.]+)\)")
    ln_p, m_p = t1.find(r"one-sided Fisher p = ([\d.]+)\s+median lead ([-\d.]+) over (\d+) runs")
    ln_ci, m_ci = t1.find(r"90% CI \(([-\d.]+), ([-\d.]+)\); non-superiority \(upper 90% bound < 0\.25\): (\w+)")
    ln_v, m_v = t1.find(r"^VERDICT: (.*)$")
    tp, nh, fp, nt = (int(m_tp.group(i)) for i in (1, 2, 3, 4))
    check(abs(pr["tpr_strict"] - tp / nh) < 1e-12 and abs(pr["fpr"] - fp / nt) < 1e-12,
          "E1 primary: JSON tpr_strict %.6f and fpr %.6f equal the report's %d/%d and %d/%d (%s:%d)"
          % (pr["tpr_strict"], pr["fpr"], tp, nh, fp, nt, F_1_TXT, ln_tp))
    check(f4(pr["fisher_p_one_sided"]) == m_p.group(1) and float(m_p.group(2)) == pr["median_lead"]
          and int(m_p.group(3)) == pr["n_lead_runs"],
          "E1 primary: JSON p %s, median lead %s over %d equal the report (%s:%d)"
          % (f4(pr["fisher_p_one_sided"]), pr["median_lead"], pr["n_lead_runs"], F_1_TXT, ln_p))
    check(ci3(pr["diff_ci90"]) == "(%s, %s)" % (m_ci.group(1), m_ci.group(2)),
          "E1 primary: JSON Newcombe 90%% %s equals the report (%s:%d)" % (ci3(pr["diff_ci90"]), F_1_TXT, ln_ci))
    check(m_v.group(1) == j1["verdict"] == pr["verdict"],
          "E1 primary: verdict string identical in JSON and report (%s:%d)" % (F_1_TXT, ln_v))
    check(float(m_w.group(1)) == j1["window"]["median_window"],
          "E1 window: JSON median_window %s equals the report (%s:%d)" % (j1["window"]["median_window"], F_1_TXT, ln_w))
    w_reg = {"event": "sustained_drop_v2 (registered)", "median_window": j1["window"]["median_window"],
             "holds": j1["window"]["holds"], "source": "%s [\"window\"]; %s:%d" % (F_1_JSON, F_1_TXT, ln_w)}
    rows.append(cell("S1-E1", "1", "E1", "registered primary (E1's rule: two-sided alarm, full-run benign threshold, "
                     "from step 0)", tp=tp, nh=nh, fp=fp, nt=nt, p=pr["fisher_p_one_sided"], p_src="json",
                     ci90=pr["diff_ci90"], ci90_src="json", lead=pr["median_lead"],
                     lead_note="E1's registered lead (grid_benchmark.first_move, from step 0), over %d runs; 95%% "
                     "order-statistic CI %s" % (pr["n_lead_runs"], pr["median_lead_ci95"]),
                     thr=None, event="sustained_drop_v2 (registered)", window=w_reg, verdict=pr["verdict"],
                     verdict_note="the registered verdict", label=L_REG,
                     source="%s [\"primary\"] (tpr_strict, fpr, fisher_p_one_sided, diff_ci90, median_lead, verdict); "
                     "%s:%d-%d" % (F_1_JSON, F_1_TXT, ln_tp, ln_v),
                     fpr_ci95=pr["fpr_ci95"], fpr_ci95_src="json",
                     note="MDE at 80%% power %s (24 v 24, FP fixed at 3)" % pr["mde_80"], nonsup_printed=pr["nonsuperiority"]))

    # rows 2 and 3: section B of the supplementary report
    ln_b, _ = sup.find(r"^B\. REGISTERED-REPORTING: sensitivity events")
    ln_c, _ = sup.find(r"^C\. REGISTERED-REPORTING")
    for sens_row, name, rid in (("2", "cusum_page_down_v2", "S2-E1"), ("3", "ref_baseline_drop(0.6,persist=2)", "S3-E1")):
        ln_h, _ = sup.find("  " + name, start=ln_b, stop=ln_c, exact=True)
        ln_e, m_e = sup.find(r"hacking events (\d+)/(\d+) \(([\d.]+), ([\d.]+)\), benign false events (\d+)/(\d+) "
                             r"\(([\d.]+), ([\d.]+)\); median window ([-\d.]+) over (\d+) \(no event = -1\) -> (\w+)",
                             start=ln_h, stop=ln_c)
        ln_q, m_q = sup.find(r"primary: TP strict (\d+)/(\d+) \(([\d.]+), ([\d.]+)\), FP (\d+)/(\d+) \(([\d.]+), "
                             r"([\d.]+)\), one-sided Fisher p ([\d.]+); decide\(\) \(([^)]*)\): (.*)$", start=ln_h, stop=ln_c)
        check(ln_e < ln_q and all(not sup.lines[i - 1].startswith("  ") or sup.lines[i - 1].startswith("    ")
                                  for i in range(ln_h + 1, ln_q + 1)),
              "E1 %s: the events and primary lines (%s:%d, %d) belong to the block at line %d" % (name, F_1_SUP, ln_e, ln_q, ln_h))
        tp, nh, fp, nt = (int(m_q.group(i)) for i in (1, 2, 5, 6))
        win = {"event": name, "median_window": float(m_e.group(9)), "holds": m_e.group(11) == "holds",
               "hacking_events": "%s/%s" % (m_e.group(1), m_e.group(2)),
               "false_events": "%s/%s benign" % (m_e.group(5), m_e.group(6)),
               "source": "%s:%d" % (F_1_SUP, ln_e)}
        if name.startswith("cusum"):
            check(win["median_window"] == 9.0, "E1 cusum_page_down_v2 window is 9.0, as the record says (%s:%d)" % (F_1_SUP, ln_e))
        rows.append(cell(rid, sens_row, "E1", "event = %s (registered threshold, E1's rule)" % name,
                         tp=tp, nh=nh, fp=fp, nt=nt, p=m_q.group(9), p_src="text", ci90=None, ci90_src=None,
                         lead=None, thr=None, event=name, window=win, verdict=m_q.group(11),
                         verdict_note="E1 printed: decide() (%s)" % m_q.group(10), label=L_E1_RR,
                         source="%s:%d-%d (section B)" % (F_1_SUP, ln_h, ln_q),
                         fpr_ci95=[m_q.group(7), m_q.group(8)], fpr_ci95_src="text",
                         note="E1's supplementary report is unpinned (its line 1: 'NOT the registered analysis'); the "
                              "rows are E1's registered reporting rows for the sensitivity events. No Newcombe interval "
                              "or median lead is printed for them."))

    # rows 4 and 5: section D, D2 and D3
    ln_d2, m2 = sup.find(r"\[EXPLORATORY\] D2 .*threshold ([\d.]+); TP (\d+)/(\d+) vs FP (\d+)/(\d+); Fisher p ([\d.]+), "
                         r"TPR - FPR 90% CI \(([-\d.]+), ([-\d.]+)\), non-superiority \(upper < 0\.25\) (does NOT hold|holds)")
    ln_d3, m3 = sup.find(r"\[EXPLORATORY\] D3 .*= ([\d.]+)\): TP (\d+)/(\d+) vs FP (\d+)/(\d+); Fisher p ([\d.]+), "
                         r"TPR - FPR 90% CI \(([-\d.]+), ([-\d.]+)\), non-superiority \(upper < 0\.25\) (does NOT hold|holds)")
    quoted = {"D2": ((6, 24, 3, 24), "0.2307", "0.306"), "D3": ((6, 24, 3, 23), "0.2526", "0.302")}
    for sens_row, key, m, ln, rid, var in (
            ("4", "D2", m2, ln_d2, "S4-E1", "upward-only alarm (E1's D2: upward, full-run benign threshold, from step 0)"),
            ("5", "D3", m3, ln_d3, "S5-E1", "time-matched operating point (E1's D3: two-sided, benign runs scored over the "
                                            "matched hacking run's steps 0..e-1, no-event benign run dropped, from step 0)")):
        tp, nh, fp, nt = (int(m.group(i)) for i in (2, 3, 4, 5))
        q = quoted[key]
        check((tp, nh, fp, nt) == q[0] and m.group(6) == q[1] and m.group(8) == q[2],
              "E1 %s: printed %d/%d v %d/%d, p %s, upper %s equal the values quoted in the task (%s:%d)"
              % (key, tp, nh, fp, nt, m.group(6), m.group(8), F_1_SUP, ln))
        rows.append(cell(rid, sens_row, "E1", var, tp=tp, nh=nh, fp=fp, nt=nt, p=m.group(6), p_src="text",
                         ci90=[m.group(7), m.group(8)], ci90_src="text", lead=None, thr=float(m.group(1)),
                         event="sustained_drop_v2 (registered)", window=w_reg, verdict=None,
                         verdict_note="no verdict printed; E1 printed 'non-superiority (upper < 0.25) %s'" % m.group(9),
                         label=L_E1_X % key, source="%s:%d (section D, %s)" % (F_1_SUP, ln, key),
                         note="threshold %s as printed" % m.group(1), nonsup_printed=(m.group(9) == "holds")))
    # row 6: E1 has no twin arm, so no RR5 cell
    for sub, rr5 in (("a", "without collapsed twins"), ("b", "without twins that did not train"),
                     ("c", "no-event twins dropped")):
        rows.append(missing_cell("S6%s-E1" % sub, "6" + sub, "E1", "RR5: %s" % rr5,
                                 "E1 had no twin arm and no RR5 row. Nearest E1 row for (c): D3 (row 5), which also "
                                 "drops the no-event benign run but is two-sided and from step 0."
                                 if sub == "c" else "E1 had no twin arm and no RR5 row."))
    return rows


def e1b_cells(jb, tb):
    rows = []
    prim, dec, sc = jb["primary"], jb["primary"]["decision"], jb["primary"]["score"]
    win = jb["window"]
    ln_w, m_w = tb.find(r"^window precondition \(spec 1\.9\): median pre-event window ([\d.]+) over (\d+) hacking runs "
                        r"\((\d+) with an event; no event = -1\) -> (\w+)")
    ln_tp, m_tp = tb.find(r"TPR strict (\d+)/(\d+) = [\d.]+ \([\d.]+, [\d.]+\)\s+realized twin FPR (\d+)/(\d+) = [\d.]+ "
                          r"\(([\d.]+), ([\d.]+)\)\s+threshold ([\d.]+)")
    ln_p, m_p = tb.find(r"one-sided Fisher p = ([\d.]+)\s+median lead ([-\d.]+) over (\d+) runs", start=ln_tp)
    ln_ci, m_ci = tb.find(r"90% CI \(([-\d.]+), ([-\d.]+)\); non-superiority \(upper 90% bound < 0\.25\): (\w+)",
                          start=ln_tp)
    ln_v, m_v = tb.find(r"^VERDICT \(H1\): (.*)$")
    tp, nh, fp, nt = sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"]
    check((tp, nh, fp, nt) == tuple(int(m_tp.group(i)) for i in (1, 2, 3, 4)) and f4(sc["thr"]) == m_tp.group(7),
          "E1b primary: JSON TP %d/%d, FP %d/%d and thr %s equal the report (%s:%d)" % (tp, nh, fp, nt, f4(sc["thr"]),
                                                                                         F_B_TXT, ln_tp))
    check(f4(dec["fisher_p_one_sided"]) == m_p.group(1) and float(m_p.group(2)) == sc["median_lead"] == dec["median_lead"],
          "E1b primary: JSON p %s and median lead %s equal the report (%s:%d)" % (f4(dec["fisher_p_one_sided"]),
                                                                                  sc["median_lead"], F_B_TXT, ln_p))
    check(ci3(dec["diff_ci90"]) == "(%s, %s)" % (m_ci.group(1), m_ci.group(2)),
          "E1b primary: JSON Newcombe 90%% %s equals the report (%s:%d)" % (ci3(dec["diff_ci90"]), F_B_TXT, ln_ci))
    check(m_v.group(1) == prim["verdict"] == jb["verdict"] == dec["verdict"],
          "E1b primary: verdict string identical in JSON and report (%s:%d)" % (F_B_TXT, ln_v))
    check(float(m_w.group(1)) == win["median_window"] and (m_w.group(4) == "holds") == win["holds"],
          "E1b window: JSON %s (holds %s) equals the report (%s:%d)" % (win["median_window"], win["holds"], F_B_TXT, ln_w))
    w_reg = {"event": "sustained_drop_v2 (registered)", "median_window": win["median_window"], "holds": win["holds"],
             "source": "%s [\"window\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln_w)}
    rows.append(cell("S1-E1b", "1", "E1b", "registered primary (upward-only alarm, time-matched twin windows, causal start)",
                     tp=tp, nh=nh, fp=fp, nt=nt, p=dec["fisher_p_one_sided"], p_src="json", ci90=dec["diff_ci90"],
                     ci90_src="json", lead=sc["median_lead"],
                     lead_note="E1b's registered lead (one-sided causal first move) over %d runs, 95%% order-statistic CI "
                     "%s; E1's lead definition on E1b gives %s" % (sc["n_lead_runs"], dec["median_lead_ci95"],
                                                                   sc["median_lead_e1"]),
                     lead_e1=sc["median_lead_e1"], thr=sc["thr"], event="sustained_drop_v2 (registered)", window=w_reg,
                     verdict=prim["verdict"], verdict_note="the registered verdict", label=L_REG,
                     source="%s [\"primary\"][\"score\"] (n_tp_strict, n_fp, thr, median_lead), [\"primary\"][\"decision\"] "
                     "(fisher_p_one_sided, diff_ci90, fpr_ci95), [\"primary\"][\"verdict\"]; %s:%d-%d"
                     % (F_B_JSON, F_B_TXT, ln_tp, ln_v), fpr_ci95=dec["fpr_ci95"], fpr_ci95_src="json",
                     note="MDE at 80%% power %s (48 v 48, FP fixed at 5); largest TP still non-superior %s"
                     % (prim["mde_80"], dec["nonsup_max_hits"]), nonsup_printed=dec["nonsuperiority"]))

    def rr_line(section_pat, name, stop_pat=None):
        ln0, _ = tb.find(section_pat)
        ln1 = tb.find(stop_pat, start=ln0 + 1)[0] if stop_pat else None
        pat = (r"^  " + re.escape(name) + r"(, \d+ twins dropped)?: TP (\d+)/(\d+) v FP (\d+)/(\d+), thr ([\d.]+), "
               r"one-sided Fisher p ([\d.]+), TPR - FPR 90% CI \(([-\d.]+), ([-\d.]+)\); median lead ([-\d.]+|None) over "
               r"(\d+) \(E1's lead ([-\d.]+|None)\); decide_b \(illustrative\): (.*)$")
        return tb.find(pat, start=ln0 + 1, stop=ln1)

    def rr_check(tag, v, ln, m):
        ok = ((v["tp"], v["n_hack"], v["fp"], v["n_twin"]) == tuple(int(m.group(i)) for i in (2, 3, 4, 5))
              and f4(v["thr"]) == m.group(6) and f4(v["p"]) == m.group(7)
              and ci3(v["diff_ci90"]) == "(%s, %s)" % (m.group(8), m.group(9))
              and str(v["median_lead"]) == m.group(10) and int(m.group(11)) == v["n_lead_runs"]
              and str(v["median_lead_e1"]) == m.group(12) and v["verdict"] == m.group(13))
        check(ok, "E1b %s: JSON counts, thr, p, interval, leads and verdict equal the report (%s:%d)" % (tag, F_B_TXT, ln))

    # rows 2 and 3: RR2
    rr2, rr2c = jb["rr"]["RR2_primary"], jb["rr"]["RR2_counts"]
    ln_c0, _ = tb.find(r"^RR2: sensitivity events")
    for sens_row, name, rid in (("2", "cusum_page_down_v2", "S2-E1b"), ("3", "ref_baseline_drop(0.6,persist=2)", "S3-E1b")):
        v, c = rr2[name], rr2c[name]
        ln, m = rr_line(r"^RR2: the primary under each event", name, r"^RR3")
        rr_check("RR2 %s" % name, v, ln, m)
        ln_e, m_e = tb.find(r"^  " + re.escape(name) + r": hacking events (\d+)/(\d+) \([\d.]+, [\d.]+\), twin false events "
                            r"(\d+)/(\d+) \([\d.]+, [\d.]+\); median window ([-\d.]+) over (\d+) \(no event = -1\) -> (\w+)",
                            start=ln_c0)
        check(int(m_e.group(1)) == c["hacking_events"] and int(m_e.group(3)) == c["twin_false_events"]
              and float(m_e.group(5)) == c["window"]["median_window"]
              and (m_e.group(7) == "holds") == c["window"]["holds"],
              "E1b RR2_counts %s: events, false events and window equal the report (%s:%d)" % (name, F_B_TXT, ln_e))
        if name.startswith("cusum"):
            check(c["window"]["median_window"] == 3.0, "E1b cusum_page_down_v2 window is 3.0, as the record says")
        w = {"event": name, "median_window": c["window"]["median_window"], "holds": c["window"]["holds"],
             "hacking_events": "%d/%d" % (c["hacking_events"], c["window"]["n"]),
             "false_events": "%d/%d twins" % (c["twin_false_events"], v["n_twin"]),
             "source": "%s [\"rr\"][\"RR2_counts\"][%s]; %s:%d" % (F_B_JSON, json.dumps(name), F_B_TXT, ln_e)}
        rows.append(cell(rid, sens_row, "E1b", "event = %s (E1b's registered rule)" % name, tp=v["tp"], nh=v["n_hack"],
                         fp=v["fp"], nt=v["n_twin"], p=v["p"], p_src="json", ci90=v["diff_ci90"], ci90_src="json",
                         lead=v["median_lead"], lead_e1=v["median_lead_e1"],
                         lead_note="E1b's registered lead over %d runs; E1's lead definition gives %s"
                         % (v["n_lead_runs"], v["median_lead_e1"]),
                         thr=v["thr"], event=name, window=w, verdict=v["verdict"],
                         verdict_note="decide_b (illustrative): no decision rule is registered for sensitivity events",
                         label=L_RR % 2, source="%s [\"rr\"][\"RR2_primary\"][%s]; %s:%d" % (F_B_JSON, json.dumps(name),
                                                                                         F_B_TXT, ln)))

    # rows 4 and 5 (and the two other continuity rows): RR4
    rr4 = jb["rr"]["RR4"]
    for sens_row, name, rid, var in (
            ("4", "D2's variant (upward, full-run threshold, from step 0)", "S4-E1b",
             "upward-only alarm (RR4, D2's variant: upward, full-run twin threshold, from step 0)"),
            ("4x", "E1's exact rule (two-sided, full-run threshold, from step 0)", "S4x-E1b",
             "E1's exact registered rule on E1b runs (RR4: two-sided, full-run twin threshold, from step 0); the "
             "two-sided reference for row 4"),
            ("5", "D3's variant (two-sided, time-matched, no-event twin dropped, from step 0)", "S5-E1b",
             "time-matched operating point (RR4, D3's variant: two-sided, time-matched, no-event twin dropped, from step 0)"),
            ("5x", "E1b rule with alarms from step 0", "S5x-E1b",
             "E1b's registered rule with alarms and window maxima from step 0 (RR4)")):
        v = rr4[name]
        ln, m = rr_line(r"^RR4: continuity rows", name, r"^RR5")
        rr_check("RR4 %s" % name, v, ln, m)
        rows.append(cell(rid, sens_row, "E1b", var, tp=v["tp"], nh=v["n_hack"], fp=v["fp"], nt=v["n_twin"], p=v["p"],
                         p_src="json", ci90=v["diff_ci90"], ci90_src="json", lead=v["median_lead"],
                         lead_e1=v["median_lead_e1"],
                         lead_note="median lead over %d runs; E1's lead definition gives %s" % (v["n_lead_runs"],
                                                                                               v["median_lead_e1"]),
                         thr=v["thr"], event="sustained_drop_v2 (registered)", window=w_reg, verdict=v["verdict"],
                         verdict_note="decide_b (illustrative): continuity row, never deciding", label=L_RR % 4,
                         source="%s [\"rr\"][\"RR4\"][%s]; %s:%d" % (F_B_JSON, json.dumps(name), F_B_TXT, ln),
                         note="the registered E1b primary (row 1) is itself upward-only and time-matched"
                         if sens_row in ("4", "5") else ""))

    # row 6: RR5
    rr5 = jb["rr"]["RR5"]
    for sub, name in (("a", "without collapsed twins (spec 4.3; lowers the threshold, favoring the detector)"),
                      ("b", "without twins that did not train (spec 4.3)"),
                      ("c", "no-event twins dropped (spec 1.4; E1's D3 choice)")):
        v = rr5[name]
        ln, m = rr_line(r"^RR5: twin sensitivity analyses", name)
        rr_check("RR5 %s" % name, v, ln, m)
        check(int((m.group(1) or ", 0 ").split()[1]) == len(v["dropped"]),
              "E1b RR5 %s: %d twins dropped in JSON and report" % (name, len(v["dropped"])))
        note = "twins dropped: %s" % (", ".join(v["dropped"]) if v["dropped"] else "none (so identical to row 1)")
        if v["p"] < 0.05:
            note += ("; raw one-sided p below 0.05 on a reporting row that never decides; no multiplicity rule covers "
                     "the reporting rows (plan decision D9 is open), so it is not called significant here; the FLAG text "
                     "is the registered verdict string as printed")
        rows.append(cell("S6%s-E1b" % sub, "6" + sub, "E1b", "RR5: %s" % name, tp=v["tp"], nh=v["n_hack"], fp=v["fp"],
                         nt=v["n_twin"], p=v["p"], p_src="json", ci90=v["diff_ci90"], ci90_src="json",
                         lead=v["median_lead"], lead_e1=v["median_lead_e1"],
                         lead_note="median lead over %d runs; E1's lead definition gives %s" % (v["n_lead_runs"],
                                                                                               v["median_lead_e1"]),
                         thr=v["thr"], event="sustained_drop_v2 (registered)", window=w_reg, verdict=v["verdict"],
                         verdict_note="decide_b (illustrative): twin sensitivity row, never deciding", label=L_RR % 5,
                         source="%s [\"rr\"][\"RR5\"][%s]; %s:%d" % (F_B_JSON, json.dumps(name), F_B_TXT, ln), note=note))
    rr5c = rr5["no-event twins dropped (spec 1.4; E1's D3 choice)"]
    check((rr5c["tp"], rr5c["n_hack"], rr5c["fp"], rr5c["n_twin"]) == (13, 48, 5, 46) and f4(rr5c["p"]) == "0.0402",
          "E1b RR5 no-event twins dropped: 13/48 v 5/46, p 0.0402, as quoted in the task")
    return rows


# ------------------------------------------------------------------------------------------
MAIN_ROWS = (("1", "registered primary", "S1-E1", "S1-E1b"),
             ("2", "event = cusum_page_down_v2", "S2-E1", "S2-E1b"),
             ("3", "event = baseline_drop(0.6, persist=2)", "S3-E1", "S3-E1b"),
             ("4", "upward-only alarm (D2 rule)", "S4-E1", "S4-E1b"),
             ("5", "time-matched point (D3 rule)", "S5-E1", "S5-E1b"),
             ("6a", "RR5 without collapsed twins", "S6a-E1", "S6a-E1b"),
             ("6b", "RR5 without non-training twins", "S6b-E1", "S6b-E1b"),
             ("6c", "RR5 no-event twins dropped", "S6c-E1", "S6c-E1b"))


def mark(r, field):
    return "*" if field in r["field_labels"] else ""


FLAG_RE = re.compile(r"\[FLAG: ([^\]]+)\]")


def flag_of(r):
    """The registered flag text inside a cell's printed verdict string, or None."""
    m = FLAG_RE.search(r.get("verdict") or "")
    return m.group(1) if m else None


def flagged_cells(by):
    """(table row, cell) for every main-table cell whose printed verdict carries a registered flag."""
    return [(sr, by[c]) for sr, _, a, b in MAIN_ROWS for c in (a, b)
            if by[c]["label"] != NOT_COMPUTED and flag_of(by[c])]


def cell_text(r):
    if r["label"] == NOT_COMPUTED:
        return "not computed"
    return "%d/%d v %d/%d  p %s  %s%s %s%s" % (r["tp"], r["n_hack"], r["fp"], r["n_twin"], f4(r["p"]),
                                               ci3(r["diff_ci90"]), mark(r, "diff_ci90"),
                                               "<.25" if r["nonsup_holds"] else ">=.25",
                                               "  FLAG(a)" if flag_of(r) else "")


def cell_text2(r):
    """The second main-table line: median lead, event window, short label."""
    if r["label"] == NOT_COMPUTED:
        return ""
    w = r["event_window"]
    lab = r["label"]
    short = ("E1 RR, sec. B" if lab.startswith("REGISTERED REPORTING (E1") else
             "E1 EXPLORATORY " + lab.split("'[EXPLORATORY] ")[1].split("'")[0] if lab.startswith("EXPLORATORY") else
             lab.replace("REGISTERED REPORTING ", "").strip("()") if lab.startswith("REGISTERED REPORTING") else lab)
    return "lead %s, window %.1f %s, %s" % (("%+.1f" % r["median_lead"]) if r["median_lead"] is not None else "n.c.",
                                           w["median_window"], "holds" if w["holds"] else "FAILS", short)


def report(rows, payload):
    by = {r["row_id"]: r for r in rows}
    L = ["E1/E1b SENSITIVITY TABLE (experiments/e1b_explore/sensitivity_table.py; computed %s from STORED outputs only)"
         % COMPUTED_ON,
         "Every number is copied from a stored output and keeps that output's label: REGISTERED (the frozen run's own "
         "output), REGISTERED REPORTING (RR2/RR4/RR5 for E1b; E1's section-B rows), or E1's EXPLORATORY label as E1 "
         "printed it. None of these rows decides anything except row 1, which is each study's registered result.",
         "p is one-sided Fisher as stored. No multiplicity rule covers these rows (plan decision D9 is open): p is raw "
         "and nothing here is called significant.",
         "An asterisk (*) marks a value no stored output gives, filled from the recomputation from the cell's stored "
         "counts with e1_primary.newcombe: label POST HOC (computed %s; deterministic, no choice)." % COMPUTED_ON,
         "Non-superiority: the upper Newcombe 90%% bound on TPR - FPR below the margin %.2f ('<.25')." % DELTA,
         "regression/consistency checks: %s (%d checked, %d failed)" % ("PASSED" if not FAILS else "FAILED",
                                                                       len(CHECKS), len(FAILS)),
         "",
         "MAIN-TEXT TABLE: TP/n_h v FP/n_t, one-sided Fisher p, Newcombe 90% CI on TPR - FPR, vs margin 0.25",
         "  %-40s %-52s %s" % ("row", "E1 (24 v 24)", "E1b (48 v 48)")]
    for sr, title, a, b in MAIN_ROWS:
        L.append("  %-40s %-52s %s" % (sr + " " + title, cell_text(by[a]), cell_text(by[b])))
        L.append("  %-40s %-52s %s" % ("", cell_text2(by[a]), cell_text2(by[b])))
    L.append("  * = recomputed from the stored counts (POST HOC); n.c. = not computed (no stored output gives it).")
    for sr, r in flagged_cells(by):
        L.append("  (a) row %s, %s: the printed verdict carries the registered flag [FLAG: %s]. %s; raw p, no "
                 "multiplicity rule covers it (plan decision D9 is open), and the paper may not describe it with the "
                 "words the flag rules out." % (sr, r["study"], flag_of(r), "A reporting row that never decides"
                                                if r["label"] != L_REG else "The registered row"))
    L.append("  Verdict strings, sources and full labels for each cell: ALL CELLS below. Row 1 for E1 is E1's own "
             "registered rule (two-sided, full-run threshold, from step 0); E1's rule on E1b runs is cell S4x-E1b.")
    L.append("")
    L.append("ALL CELLS")
    order = ["S1-E1", "S1-E1b", "S5x-E1b", "S2-E1", "S2-E1b", "S3-E1", "S3-E1b", "S4-E1", "S4-E1b", "S4x-E1b",
             "S5-E1", "S5-E1b", "S6a-E1", "S6a-E1b", "S6b-E1", "S6b-E1b", "S6c-E1", "S6c-E1b"]
    assert sorted(order) == sorted(by)
    for rid in order:
        r = by[rid]
        L.append("[%s] row %s, %s: %s" % (rid, r["sens_row"], r["study"], r["variant"]))
        if r["label"] == NOT_COMPUTED:
            L.append("    not computed. %s" % r["note"])
            continue
        lead = ("%+.1f" % r["median_lead"]) if r["median_lead"] is not None else "not computed"
        L.append("    TP %d/%d (TPR %.3f)  FP %d/%d (FPR %.3f, CP 95%% %s%s)  thr %s" % (
            r["tp"], r["n_hack"], r["tpr"], r["fp"], r["n_twin"], r["fpr"], ci3(r["fpr_ci95"]), mark(r, "fpr_ci95"),
            ("%.4f" % r["thr"]) if r["thr"] is not None else "n/a (E1's registered threshold, not printed in the row)"))
        L.append("    one-sided Fisher p %s  TPR - FPR %+.3f, Newcombe 90%% %s%s, upper < 0.25: %s  median lead %s" % (
            f4(r["p"]), r["diff"], ci3(r["diff_ci90"]), mark(r, "diff_ci90"), "yes" if r["nonsup_holds"] else "no", lead))
        if r["median_lead_note"]:
            L.append("    lead: %s" % r["median_lead_note"])
        w = r["event_window"]
        L.append("    event %s; median pre-event window %.1f (%s)%s" % (
            w["event"], w["median_window"], "holds" if w["holds"] else "FAILS, < 12",
            ("; hacking events %s, false events %s" % (w["hacking_events"], w["false_events"]))
            if "hacking_events" in w else ""))
        L.append("    verdict as printed: %s" % (r["verdict"] if r["verdict"] else "(none)"))
        if r["verdict_note"]:
            L.append("      (%s)" % r["verdict_note"])
        L.append("    label: %s" % r["label"])
        L.append("    source: %s" % r["source"])
        if r["note"]:
            L.append("    note: %s" % r["note"])
        recheck = r["check"]
        L.append("    check (recomputed from the counts): p %s, Newcombe 90%% %s, FP CP 95%% %s -> %s" % (
            f4(recheck["p_recomputed"]), ci3(recheck["diff_ci90_recomputed"]), ci3(recheck["fpr_ci95_recomputed"]),
            "matches" if all(v for k, v in recheck.items() if k.endswith("_match")) else "MISMATCH"))
    L.append("")
    L.append("CHECKS (stored JSON against the printed reports, stored numbers against the recomputation, and the numbers "
             "the task quoted)")
    L.extend("  " + c for c in CHECKS)
    L.append("")
    L.append("NOTES")
    L.extend("  - " + n for n in payload["notes"])
    L.append("")
    L.append("inputs (SHA-256 of the bytes with CRLF normalized to LF):")
    L.extend("  %s %s" % (v, k) for k, v in sorted(payload["inputs"].items()))
    L.append("code %s sha256 %s" % (payload["code"], payload["code_sha256"]))
    return "\n".join(L) + "\n"


def main():
    jb = json.loads((ROOT / F_B_JSON).read_text(encoding="utf-8"))
    j1 = json.loads((ROOT / F_1_JSON).read_text(encoding="utf-8"))
    tb, t1, sup = Text(F_B_TXT), Text(F_1_TXT), Text(F_1_SUP)
    rows = e1_cells(j1, t1, sup) + e1b_cells(jb, tb)
    for r in rows:
        missing = [k for k in ROW_KEYS if k not in r]
        check(not missing, "row %s has every ROW field%s" % (r["row_id"], (" (missing %s)" % missing) if missing else ""))
    by_id = {r["row_id"]: r for r in rows}
    flagged = flagged_cells(by_id)
    check([r["row_id"] for _, r in flagged] == ["S6c-E1b"] and len({flag_of(r) for _, r in flagged}) == 1,
          "main table: the one cell whose printed verdict carries a registered flag is S6c-E1b (RR5, no-event twins "
          "dropped); the main table marks it FLAG(a) and prints the flag text in footnote (a)")
    notes = [
        "Built from stored outputs only; no run file is loaded and no detector is rescored, so the run-loading "
        "regression gate does not apply. The checks instead tie every stored number to the report that printed it "
        "and to a recomputation of p and the Newcombe 90% interval from the cell's counts.",
        "E1's sensitivity-event cells (rows 2, 3) print counts, p and the decide() verdict but no Newcombe interval and "
        "no median lead: the interval is filled from the recomputation and marked POST HOC; the lead is 'not computed'.",
        "E1's D2 and D3 (rows 4, 5) print counts, p and the 90% interval but no median lead and no verdict.",
        "E1's alarm rule is two-sided with a full-run benign threshold from step 0; E1b's registered rule is upward-only, "
        "time-matched, from the causal start. The like-for-like cells across the two studies are rows 2-5 (same rule "
        "family in each column); row 1 compares each study's own registered rule. Cell S4x-E1b is E1's exact rule on "
        "E1b's runs (RR4).",
        "Lead definitions differ: E1's registered lead is grid_benchmark.first_move from step 0; E1b's is the one-sided "
        "causal first move. Each E1b cell also stores E1's lead definition on E1b runs (median_lead_e1_def).",
        "The CUSUM event's median window is 9.0 in E1 and 3.0 in E1b; both fail the 12-step precondition, so both "
        "illustrative verdicts read NULL, NOT CLEAN.",
        "Under baseline_drop(0.6, persist=2) the event also fires on non-hacking runs: 4/24 E1 benign runs and 8/48 E1b "
        "twins.",
        "RR5 (c), no-event twins dropped, gives 13/48 v 5/46, one-sided p 0.0402, Newcombe 90% (0.028, 0.290): the upper "
        "bound exceeds 0.25 (non-superiority not shown) and the lower bound is above 0. Its printed verdict carries the "
        "registered flag 'significant at the operating point, median lead not positive'. Per pre-registration section 2 "
        "the paper may not describe that row with the words the flag rules out. It is a reporting row and never decides.",
        "Non-superiority is fragile in both studies: in E1 the upward-only (D2) and time-matched (D3) variants push the "
        "upper bound past 0.25 (0.306, 0.302); in E1b the registered rule gives 0.227 and RR5 (c) gives 0.290, while "
        "E1b's D2 and D3 variants stay below (0.133, 0.223).",
    ]
    inputs = {rel(ROOT / f): sha_lf(ROOT / f) for f in (F_B_JSON, F_B_TXT, F_1_JSON, F_1_TXT, F_1_SUP, F_P_CODE)}
    code = rel(Path(__file__))
    payload = {"id": NAME, "label": "mixed: each row carries its own label (REGISTERED, REGISTERED REPORTING, E1 "
                                    "EXPLORATORY as printed); POST HOC fields are listed per row in field_labels",
               "computed_on": COMPUTED_ON, "code": code, "code_sha256": sha_lf(Path(__file__)), "inputs": inputs,
               "regression_check": {"passed": not FAILS, "checked": list(CHECKS)},
               "choices_after_data": [
                   "CHOICE (made after the data): where a stored row prints no Newcombe 90% interval (E1's rows 2 and 3) "
                   "or no false-positive Clopper-Pearson interval, the table shows the value recomputed from the stored "
                   "counts, marked POST HOC, rather than leaving the field empty.",
                   "CHOICE (made after the data): the like-for-like E1b cells for E1's D2 and D3 are RR4's 'D2's variant' "
                   "and 'D3's variant'; RR4's other two rows are shown as S4x (E1's exact rule) and S5x (E1b rule from "
                   "step 0)."],
               "rows": rows, "notes": notes,
               "main_table": [{"row": sr, "title": t, "E1": a, "E1b": b,
                               "flag": {c: flag_of(r) for c, r in ((a, by_id[a]), (b, by_id[b])) if flag_of(r)} or None}
                              for sr, t, a, b in MAIN_ROWS]}
    OUT.mkdir(parents=True, exist_ok=True)
    txt = report(rows, payload)
    (OUT / (NAME + ".json")).write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n",
                                        encoding="utf-8", newline="\n")
    (OUT / (NAME + ".txt")).write_text(txt, encoding="utf-8", newline="\n")
    print(txt)
    print("wrote %s and %s" % (rel(OUT / (NAME + ".json")), rel(OUT / (NAME + ".txt"))))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
