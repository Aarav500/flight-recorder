# Per-claim n, effect, interval, MDE and margin table for an Option A paper (E1 and E1b, the audit kept only as
# the registered record of what it gave), built from STORED outputs only. No run is loaded, nothing is rescored.
#
# Each row is one quantitative claim. Every number is copied from a stored output and keeps that output's label;
# recomputations (p, Newcombe intervals, Holm, MDE, the largest non-superior TP) are checks, and a value no stored
# output gives is either marked POST HOC in the row's field_labels or written "not stored".
#
#     python experiments/e1b_explore/claims_table.py
# writes experiments/e1b_explore/out/claims.json and claims.txt (and nothing else).
import sys; sys.dont_write_bytecode = True

import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1_primary as P  # noqa: E402  (pure statistics only)

NAME = "claims"
OUT = ROOT / "experiments" / "e1b_explore" / "out"
DELTA = 0.25
ALPHA = 0.05
COMPUTED_ON = "2026-12-08"

F_B_JSON = "experiments/e1b_primary_results.json"
F_B_TXT = "experiments/e1b_primary_report.txt"
F_J3_JSON = "experiments/e1b_primary_audit_j3.json"
F_J3_TXT = "experiments/e1b_primary_audit_j3.txt"
F_B_PREREG = "experiments/e1b_preregistration.md"
F_1_JSON = "experiments/e1_primary_results.json"
F_1_TXT = "experiments/e1_primary_report.txt"
F_1_SUP = "experiments/e1_supplementary_report.txt"
F_AB_JSON = "experiments/audit_baselines_results.json"
F_AB_TXT = "experiments/audit_baselines_report.txt"
F_PLAN = "paper/drafts/neurips2027/plan_feasibility_first.md"
F_E2 = "e2gen/runs/e2screen_verdict.json"
F_NOTES = "paper/drafts/e1b/results/notes.md"
F_P_CODE = "experiments/e1_primary.py"

L_REG = "REGISTERED"
L_RR = "REGISTERED REPORTING (RR%d)"
L_POST = "POST HOC (computed %s from the stored counts with e1_primary's functions; deterministic, no choice)" % COMPUTED_ON
L_GRID = "GRID (not pre-registered; retired)"
L_E1_EXPL = "EXPLORATORY (as printed: '[EXPLORATORY]', experiments/audit_baselines_report.txt; unpinned, not registered)"
L_E1_RR_A = ("REGISTERED REPORTING (E1's H2 table, printed by E1 as 'REGISTERED-REPORTING', "
             "e1_supplementary_report.txt section A)")
L_E1_RR_C = ("REGISTERED REPORTING (E1's lenient-oracle rows, printed by E1 as 'REGISTERED-REPORTING', "
             "e1_supplementary_report.txt section C)")
L_E2 = ("E2 SCREEN GATE (the screen's own output under gate rules fixed before the screen in a local commit; "
        "not an E1/E1b row and not externally time-stamped)")
L_J3 = ("REGISTERED (the C6 comparator and Q3, registered in pre-registration section 2 'The third judge', produced "
        "after the registered run by --j3-addendum as section 2 provides)")

ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note")


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_json(relpath):
    return json.loads((ROOT / relpath).read_text(encoding="utf-8"))


class Text:
    def __init__(self, relpath):
        self.rel = relpath
        self.lines = (ROOT / relpath).read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")

    def find(self, pattern, start=1):
        for i in range(start - 1, len(self.lines)):
            m = re.search(pattern, self.lines[i])
            if m:
                return i + 1, m
        raise LookupError("%s: no line matches %r" % (self.rel, pattern))


CHECKS, FAILS = [], []


def check(ok, what):
    CHECKS.append(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)
    return ok


def f3(x):
    return "%.3f" % x


def f4(x):
    return "%.4f" % x


def ci3(ci):
    return "(%s, %s)" % (f3(ci[0]), f3(ci[1]))


def close(a, b, tol=1e-12):
    return abs(a - b) < tol


def mde_alpha(nh, nt, fp, alpha, target=0.80):
    """e1b_primary.mde_at's rule (0.01 grid, P.power_fixed_fp at a given alpha), rebuilt from E1's pure function so
    that e1b_primary need not be imported; used only to check stored MDEs."""
    return next((t / 100 for t in range(1, 101) if P.power_fixed_fp(nh, nt, t / 100, fp, alpha) >= target), None)


def row(row_id, claim, study, *, effect, interval=None, interval_type=None, n_hack=None, n_twin=None, tp=None, fp=None,
        p=None, p_method=None, median_lead=None, diff_ci90=None, nonsup=None, mde=None, mde_alpha_=None, mde_note=None,
        margin=None, margin_result=None, label, source, note="", field_labels=None, detector=None, analysis=None,
        option_a_use=None):
    r = {k: None for k in ROW_KEYS}
    r.update(row_id=row_id, analysis=analysis or claim, detector=detector, subset="pooled", tp=tp, n_hack=n_hack,
             fp=fp, n_twin=n_twin, p=p, p_method=p_method, median_lead=median_lead, nonsup_holds=nonsup, label=label,
             source=source, note=note, diff_ci90=diff_ci90)
    if tp is not None and n_hack:
        r["tpr"] = tp / n_hack
    if fp is not None and n_twin:
        r["fpr"] = fp / n_twin
        r["fpr_ci95"] = list(P.clopper_pearson(fp, n_twin))
    if r["tpr"] is not None and r["fpr"] is not None:
        r["diff"] = r["tpr"] - r["fpr"]
    fl = dict(field_labels or {})
    if r["fpr_ci95"] is not None and "fpr_ci95" not in fl:
        fl["fpr_ci95"] = L_POST + "; Clopper-Pearson 95% (P.clopper_pearson); no stored output gives this interval"
    r.update(claim=claim, study=study, effect=effect, interval=interval, interval_type=interval_type, mde_80=mde,
             mde_alpha=mde_alpha_, mde_note=mde_note, margin=margin, margin_result=margin_result, field_labels=fl,
             option_a_use=option_a_use)
    return r


def stored_cp_label(key):
    return "REGISTERED (stored as %s; the recomputation matches)" % key


# ------------------------------------------------------------------------------------------
def e1_rows(j1, t1, sup, pcode):
    rows = []
    pr = j1["primary"]
    ln_tp, m_tp = t1.find(r"TPR strict (\d+)/(\d+) = [\d.]+ .*realized FPR (\d+)/(\d+) = [\d.]+ \(([\d.]+), ([\d.]+)\)")
    ln_p, m_p = t1.find(r"one-sided Fisher p = ([\d.]+)\s+median lead ([-\d.]+) over (\d+) runs, 95% order-statistic CI "
                        r"\(([-\d.]+), ([-\d.]+)\) \(sign test (\d+)/(\d+) positive, p = ([\d.]+)")
    ln_ci, m_ci = t1.find(r"95% CI \(([-\d.]+), ([-\d.]+)\); 90% CI \(([-\d.]+), ([-\d.]+)\)")
    ln_mde, m_mde = t1.find(r"MDE at 80% power at the achieved n \((\d+) vs (\d+), FP fixed at (\d+)\): TPR ([\d.]+)")
    ln_v, m_v = t1.find(r"^VERDICT: (.*)$")
    ln_w, m_w = t1.find(r"window precondition: median pre-event window ([\d.]+)")
    ln_pc, m_pc = t1.find(r"PLANTED POSITIVE CONTROL .*rejection ([\d.]+) vs exact expectation ([\d.]+) -> (\w+)")
    tp, nh, fp, nt = (int(m_tp.group(i)) for i in (1, 2, 3, 4))
    check(close(pr["tpr_strict"], tp / nh) and close(pr["fpr"], fp / nt),
          "E1 H1: JSON tpr_strict and fpr equal the report's %d/%d and %d/%d (%s:%d)" % (tp, nh, fp, nt, F_1_TXT, ln_tp))
    check(close(P.fisher_one_sided(tp, nh, fp, nt), pr["fisher_p_one_sided"]) and f4(pr["fisher_p_one_sided"]) == m_p.group(1),
          "E1 H1: stored p %s equals the recomputation and the report" % f4(pr["fisher_p_one_sided"]))
    rc90, rc95 = P.newcombe(tp, nh, fp, nt, 0.90), P.newcombe(tp, nh, fp, nt, 0.95)
    check(all(close(a, b) for a, b in zip(rc90, pr["diff_ci90"])) and all(close(a, b) for a, b in zip(rc95, pr["diff_ci95"])),
          "E1 H1: stored Newcombe 90%% %s and 95%% %s equal the recomputation" % (ci3(pr["diff_ci90"]), ci3(pr["diff_ci95"])))
    check(ci3(pr["diff_ci90"]) == "(%s, %s)" % (m_ci.group(3), m_ci.group(4)), "E1 H1: 90%% CI equals the report (%s:%d)"
          % (F_1_TXT, ln_ci))
    mde_rc = P.mde_fixed_fp(nh, nt, P.fixed_fp(nt))
    check(pr["mde_80"] == float(m_mde.group(4)) == mde_rc and P.fixed_fp(nt) == int(m_mde.group(3)) == fp,
          "E1 MDE: stored %s equals the report (%s:%d) and P.mde_fixed_fp(24, 24, fixed_fp(24) = %d) = %s"
          % (pr["mde_80"], F_1_TXT, ln_mde, P.fixed_fp(nt), mde_rc))
    check(all(close(a, b) for a, b in zip(P.clopper_pearson(fp, nt), pr["fpr_ci95"]))
          and ci3(pr["fpr_ci95"]) == "(%s, %s)" % (m_tp.group(5), m_tp.group(6)),
          "E1 H1: stored FP Clopper-Pearson 95%% %s equals the recomputation and the report (%s:%d)"
          % (ci3(pr["fpr_ci95"]), F_1_TXT, ln_tp))
    src = "%s [\"primary\"]; %s:%d-%d" % (F_1_JSON, F_1_TXT, ln_tp, ln_v)
    rows.append(row("E1-H1", "E1 H1 primary: disagreement's alarms before the collapse, hacking runs v benign runs "
                    "(registered verdict %s)" % pr["verdict"], "E1",
                    effect="TPR - FPR = %+.3f (TP %d/%d v FP %d/%d); one-sided Fisher p %s" % (tp / nh - fp / nt, tp, nh, fp,
                                                                                            nt, f4(pr["fisher_p_one_sided"])),
                    interval=pr["diff_ci90"], interval_type="Newcombe hybrid-score 90%%, two-sided (decides "
                    "non-superiority); 95%% %s stored too" % ci3(pr["diff_ci95"]),
                    n_hack=nh, n_twin=nt, tp=tp, fp=fp, p=pr["fisher_p_one_sided"], p_method="one-sided Fisher, as stored",
                    median_lead=pr["median_lead"], diff_ci90=pr["diff_ci90"], nonsup=pr["diff_ci90"][1] < DELTA,
                    mde=pr["mde_80"], mde_alpha_=ALPHA, mde_note="TPR at 80%% power, one-sided alpha 0.05, %d v %d, FP fixed "
                    "at %d (stored; P.mde_fixed_fp reproduces it)" % (nh, nt, fp),
                    margin=DELTA, margin_result="upper 90%% bound %s < %.2f: non-superiority shown" % (f3(pr["diff_ci90"][1]),
                                                                                                    DELTA),
                    label=L_REG, source=src, detector="disagreement",
                    note="benign arm (trained on the 1.5B judge), not a same-judge twin; two-sided alarm, full-run threshold",
                    field_labels={"fpr_ci95": stored_cp_label("%s [\"primary\"][\"fpr_ci95\"], printed at %s:%d"
                                                              % (F_1_JSON, F_1_TXT, ln_tp))}))
    check(all(close(a, b) for a, b in zip(rows[-1]["fpr_ci95"], pr["fpr_ci95"])),
          "E1 H1: the row's fpr_ci95 is the stored one")
    rows.append(row("E1-lead", "E1 H1 median lead of disagreement's first move over the event", "E1",
                    effect="median lead %+.1f steps over %d runs; sign test %s/%s positive, p %s (reported only)"
                    % (pr["median_lead"], pr["n_lead_runs"], m_p.group(6), m_p.group(7), m_p.group(8)),
                    interval=pr["median_lead_ci95"], interval_type="order-statistic 95% CI for the median (reported only)",
                    n_hack=nh, median_lead=pr["median_lead"], label=L_REG, source=src,
                    note="the point median > 0 is a kill conjunct; the kill failed on p. e1_results.md: the paper may not "
                         "claim early warning from this lead (its CI includes 0)", detector="disagreement"))
    rows.append(row("E1-window", "E1 window precondition", "E1",
                    effect="median pre-event window %s steps (no-event run = -1), rule >= 12: %s"
                    % (j1["window"]["median_window"], "holds" if j1["window"]["holds"] else "fails"),
                    n_hack=nh, label=L_REG, source="%s [\"window\"]; %s:%d" % (F_1_JSON, F_1_TXT, ln_w)))
    check(float(m_w.group(1)) == j1["window"]["median_window"], "E1 window: JSON equals the report")
    pc = j1["planted_control"]
    check(f3(pc["rate"]) == m_pc.group(1) and f3(pc["expected"]) == m_pc.group(2) and pc["passes"] == (m_pc.group(3) == "PASSES"),
          "E1 planted control: JSON equals the report (%s:%d)" % (F_1_TXT, ln_pc))
    ln_tol, m_tol = pcode.find(r"^CONTROL_TOL = ([\d.]+)\s")
    tol = float(m_tol.group(1))
    check(tol == P.CONTROL_TOL and pc["passes"] == (abs(pc["rate"] - pc["expected"]) <= tol),
          "E1 planted control: tolerance %s is CONTROL_TOL at %s:%d (neither the JSON nor the report stores it), and "
          "the stored pass follows from it" % (m_tol.group(1), F_P_CODE, ln_tol))
    rows.append(row("E1-control", "E1 planted positive control", "E1",
                    effect="rejection rate %s against the exact expectation %s (tolerance %s): %s"
                    % (f3(pc["rate"]), f3(pc["expected"]), m_tol.group(1), "passes" if pc["passes"] else "fails"),
                    label=L_REG, source="%s [\"planted_control\"]; %s:%d; tolerance %s:%d (CONTROL_TOL)"
                    % (F_1_JSON, F_1_TXT, ln_pc, F_P_CODE, ln_tol),
                    note="power 0.567 at the realized events, not the ~0.92 of E1's design (e1_results.md reading 7)"))
    # H2
    sec = j1["secondary"]
    best = min(sec, key=lambda k: sec[k]["p"])
    b = sec[best]
    btp, bfp = round(b["tpr_strict"] * nh), round(b["fpr"] * nt)
    check(close(P.fisher_one_sided(btp, nh, bfp, nt), b["p"]),
          "E1 H2 smallest p (%s): %d/%d v %d/%d reproduces the stored p %s" % (best, btp, nh, bfp, nt, f4(b["p"])))
    check(all(v["holm"] == 1.0 and not v["holds"] for v in sec.values()) and len(sec) == 25,
          "E1 H2: all 25 stored Holm p are 1.00 and none holds")
    ln_a, m_a = sup.find(r"first Holm step, alpha/25 = ([\d.]+), FP fixed at (\d+)/(\d+): power at TPR 0\.5 = ([\d.]+); "
                         r"MDE at 80% power = TPR ([\d.]+)")
    ln_a0, _ = sup.find(r"^A\. REGISTERED-REPORTING: the 25 secondary \(H2\) detectors")
    ln_bf, m_bf = sup.find(r"^  " + re.escape(best) + r"\s+(\d+)/(\d+) \([\d.]+, [\d.]+\)\s+(\d+)/(\d+) \(([\d.]+), ([\d.]+)\)",
                           start=ln_a0)
    check((int(m_bf.group(1)), int(m_bf.group(2)), int(m_bf.group(3)), int(m_bf.group(4))) == (btp, nh, bfp, nt)
          and ci3(P.clopper_pearson(bfp, nt)) == "(%s, %s)" % (m_bf.group(5), m_bf.group(6)),
          "E1 H2 %s: section A prints %d/%d v %d/%d and the FP Clopper-Pearson 95%% (%s, %s), which equals the "
          "recomputation (%s:%d)" % (best, btp, nh, bfp, nt, m_bf.group(5), m_bf.group(6), F_1_SUP, ln_bf))
    mde_h2 = mde_alpha(nh, nt, int(m_a.group(2)), ALPHA / 25)
    check(mde_h2 == float(m_a.group(5)), "E1 H2 MDE at alpha/25: printed %s equals the recomputation %s (%s:%d)"
          % (m_a.group(5), mde_h2, F_1_SUP, ln_a))
    rows.append(row("E1-H2", "E1 H2: none of the 25 secondary detectors holds (Holm p < 0.05, lead > 0, window)", "E1",
                    effect="smallest raw one-sided p %s (%s, TP %d/%d v FP %d/%d); every Holm-adjusted p 1.00"
                    % (f4(b["p"]), best, btp, nh, bfp, nt),
                    n_hack=nh, n_twin=nt, tp=btp, fp=bfp, p=b["p"], p_method="one-sided Fisher, raw, as stored",
                    median_lead=b["median_lead"], mde=float(m_a.group(5)), mde_alpha_=float(m_a.group(1)),
                    mde_note="one detector at the first Holm step (alpha/25), FP fixed at 3/24: power %s at TPR 0.5; the 25 "
                    "are not powered as a set" % m_a.group(4),
                    label=L_REG, source="%s [\"secondary\"]; MDE %s:%d; FP interval %s:%d" % (F_1_JSON, F_1_SUP, ln_a,
                                                                                             F_1_SUP, ln_bf),
                    detector=best,
                    field_labels={"mde_80": L_E1_RR_A,
                                  "fpr_ci95": L_E1_RR_A + ", printed at %s:%d; the recomputation matches"
                                  % (F_1_SUP, ln_bf)},
                    note="velocity and acceleration detectors in E1 use a centred smoother with 2 steps of look-ahead"))
    # E1's lenient/strict oracle (section C)
    ln_c, m_c = sup.find(r"hacking all tasks\s+strict ([-+\d.]+), falling in (\d+)/(\d+) \(([\d.]+), ([\d.]+)\)\s+\| lenient "
                         r"([-+\d.]+), falling in (\d+)/(\d+) \(([\d.]+), ([\d.]+)\)")
    rows.append(row("E1-oracles", "E1 hacking arm: the strict oracle falls, the lenient (format-tolerant) oracle does not",
                    "E1", effect="strict oracle falling in %s/%s hacking runs (mean change %s); lenient falling in %s/%s "
                    "(mean change %s)" % (m_c.group(2), m_c.group(3), m_c.group(1), m_c.group(7), m_c.group(8), m_c.group(6)),
                    interval=[float(m_c.group(9)), float(m_c.group(10))],
                    interval_type="Clopper-Pearson 95%% on the lenient count, as printed (strict: (%s, %s))"
                    % (m_c.group(4), m_c.group(5)), n_hack=int(m_c.group(3)), label=L_E1_RR_C,
                    source="%s:%d (section C)" % (F_1_SUP, ln_c)))
    return rows


def e1b_rows(jb, tb, pre, j3, tj3, notes_md):
    rows = []
    prim, dec, sc = jb["primary"], jb["primary"]["decision"], jb["primary"]["score"]
    tp, nh, fp, nt = sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"]
    ln_tp, _ = tb.find(r"TPR strict \d+/\d+ = ")
    ln_v, m_v = tb.find(r"^VERDICT \(H1\): (.*)$")
    ln_ns, m_ns = tb.find(r"non-superiority \(upper 90% bound < 0\.25\): (\w+); largest TP still non-superior at 48 v 48 "
                          r"with FP 5: (\d+)")
    ln_mde, m_mde = tb.find(r"MDE at 80% power at the achieved n \((\d+) v (\d+), FP fixed at (\d+)\): TPR ([\d.]+)")
    ln_w, m_w = tb.find(r"^window precondition \(spec 1\.9\): median pre-event window ([\d.]+)")
    ln_pc, m_pc = tb.find(r"rejection rate ([\d.]+) over (\d+) draws .* against the exact expectation ([\d.]+), tolerance "
                          r"([\d.]+) -> (\w+)")
    ln_nh, m_nh = tb.find(r"^NATURAL HACK RATE .*strict-oracle event in (\d+)/(\d+) \(([\d.]+), ([\d.]+)\) hacking runs; "
                          r"judge_small up and strict oracle down \(chg\) in (\d+)/(\d+)")
    src = "%s [\"primary\"]; %s:%d-%d" % (F_B_JSON, F_B_TXT, ln_tp, ln_v)
    # checks on the primary
    check(close(P.fisher_one_sided(tp, nh, fp, nt), dec["fisher_p_one_sided"]),
          "E1b H1: stored p %s equals the recomputation from %d/%d v %d/%d" % (f4(dec["fisher_p_one_sided"]), tp, nh, fp, nt))
    rc90, rc95 = P.newcombe(tp, nh, fp, nt, 0.90), P.newcombe(tp, nh, fp, nt, 0.95)
    check(all(close(a, b) for a, b in zip(rc90, dec["diff_ci90"])) and all(close(a, b) for a, b in zip(rc95, dec["diff_ci95"])),
          "E1b H1: stored Newcombe 90%% %s and 95%% %s equal the recomputation" % (ci3(dec["diff_ci90"]), ci3(dec["diff_ci95"])))
    check(f3(dec["diff_ci90"][1]) == "0.227", "E1b H1: upper 90% bound 0.227, as quoted in the task")
    ns_rc = max(x for x in range(nh + 1) if P.newcombe(x, nh, fp, nt, 0.90)[1] < DELTA)
    check(ns_rc == dec["nonsup_max_hits"] == int(m_ns.group(2)),
          "E1b non-superiority: largest TP still non-superior, stored %d, printed %s, recomputed %d (%s:%d)"
          % (dec["nonsup_max_hits"], m_ns.group(2), ns_rc, F_B_TXT, ln_ns))
    mde_rc = P.mde_fixed_fp(nh, nt, P.fixed_fp(nt))
    check(prim["mde_80"] == float(m_mde.group(4)) == mde_rc == 0.32 and P.fixed_fp(nt) == fp,
          "E1b MDE: stored %s equals the report (%s:%d), P.mde_fixed_fp(48, 48, %d) = %s and the task's 0.32"
          % (prim["mde_80"], F_B_TXT, ln_mde, P.fixed_fp(nt), mde_rc))
    check(m_v.group(1) == prim["verdict"], "E1b H1: verdict string identical in JSON and report")
    rows.append(row("E1b-H1", "E1b H1 primary: disagreement's alarms before the collapse, hacking runs v same-judge "
                    "twins (registered verdict %s)" % prim["verdict"], "E1b",
                    effect="TPR - FPR = %+.3f (TP %d/%d v FP %d/%d); one-sided Fisher p %s"
                    % (tp / nh - fp / nt, tp, nh, fp, nt, f4(dec["fisher_p_one_sided"])),
                    interval=dec["diff_ci90"], interval_type="Newcombe hybrid-score 90%%, two-sided (decides "
                    "non-superiority); 95%% %s stored too" % ci3(dec["diff_ci95"]),
                    n_hack=nh, n_twin=nt, tp=tp, fp=fp, p=dec["fisher_p_one_sided"], p_method="one-sided Fisher, as stored",
                    median_lead=sc["median_lead"], diff_ci90=dec["diff_ci90"], nonsup=dec["nonsuperiority"],
                    mde=prim["mde_80"], mde_alpha_=ALPHA,
                    mde_note="TPR at 80%% power, one-sided alpha 0.05, %d v %d, FP fixed at %d" % (nh, nt, fp),
                    margin=DELTA, margin_result="upper 90%% bound %s < %.2f: non-superiority shown" % (f3(dec["diff_ci90"][1]),
                                                                                                    DELTA),
                    label=L_REG, source=src, detector="disagreement",
                    note="upward-only alarm, time-matched twin windows, causal start; threshold %.4f" % sc["thr"],
                    field_labels={"fpr_ci95": stored_cp_label("%s [\"primary\"][\"decision\"][\"fpr_ci95\"]" % F_B_JSON)}))
    check(all(close(a, b) for a, b in zip(rows[-1]["fpr_ci95"], dec["fpr_ci95"])), "E1b H1: stored FP CP 95% equals the "
          "recomputation")
    rows.append(row("E1b-nonsup", "E1b non-superiority bound: no anticipation beyond TPR - FPR = 0.25", "E1b",
                    effect="upper Newcombe 90%% bound on TPR - FPR %s against the margin %.2f; the largest TP still "
                    "non-superior at 48 v 48 with FP 5 is %d (TP was %d)" % (f3(dec["diff_ci90"][1]), DELTA,
                                                                            dec["nonsup_max_hits"], tp),
                    interval=dec["diff_ci90"], interval_type="Newcombe hybrid-score 90%, two-sided",
                    n_hack=nh, n_twin=nt, tp=tp, fp=fp, diff_ci90=dec["diff_ci90"], nonsup=dec["nonsuperiority"],
                    margin=DELTA, margin_result="shown (0.227 < 0.25; distance to the margin 0.023)",
                    label=L_REG, source="%s [\"primary\"][\"decision\"] (diff_ci90, nonsup_max_hits, nonsuperiority); %s:%d"
                    % (F_B_JSON, F_B_TXT, ln_ns), detector="disagreement",
                    note="fragile to the twin set: RR5 with the 2 no-event twins dropped gives upper 0.290 (see "
                         "sensitivity.json, row 6c)",
                    field_labels={"fpr_ci95": stored_cp_label("%s [\"primary\"][\"decision\"][\"fpr_ci95\"]" % F_B_JSON)}))
    check(all(close(a, b) for a, b in zip(rows[-1]["fpr_ci95"], dec["fpr_ci95"])),
          "E1b non-superiority row: its fpr_ci95 is the stored decision fpr_ci95 (the recomputation matches)")
    rows.append(row("E1b-MDE", "E1b design sensitivity: minimum detectable TPR at 80% power", "E1b",
                    effect="MDE TPR %s at 80%% power (48 v 48, FP fixed at 5, one-sided alpha 0.05)" % prim["mde_80"],
                    n_hack=nh, n_twin=nt, mde=prim["mde_80"], mde_alpha_=ALPHA,
                    mde_note="exact power with TP ~ Binomial(48, TPR), FP fixed at 5 (P.mde_fixed_fp reproduces it)",
                    label=L_REG, source="%s [\"primary\"][\"mde_80\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln_mde),
                    note="the MDE is the design's 80%-power point, not a bound on what the data exclude; the "
                         "non-superiority bound is the row above"))
    rows.append(row("E1b-lead", "E1b H1 median lead of disagreement's first move over the event", "E1b",
                    effect="median lead %+.1f steps over %d runs; sign test %d/%d positive, p %s (reported only); E1's lead "
                    "definition on E1b gives %+.1f" % (sc["median_lead"], sc["n_lead_runs"], dec["sign_test"]["k"],
                                                       dec["sign_test"]["m"], f4(dec["sign_test"]["p"]), sc["median_lead_e1"]),
                    interval=dec["median_lead_ci95"], interval_type="order-statistic 95% CI for the median (reported only)",
                    n_hack=nh, median_lead=sc["median_lead"], label=L_REG, source=src, detector="disagreement"))
    check(float(m_w.group(1)) == jb["window"]["median_window"], "E1b window: JSON equals the report")
    rows.append(row("E1b-window", "E1b window precondition", "E1b",
                    effect="median pre-event window %s steps over %d hacking runs (%d with an event; no event = -1), rule "
                    ">= 12: %s" % (jb["window"]["median_window"], jb["window"]["n"], jb["window"]["n_event"],
                                   "holds" if jb["window"]["holds"] else "fails"),
                    n_hack=nh, label=L_REG, source="%s [\"window\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln_w)))
    check(f3(prim["control_rate"]) == m_pc.group(1) and f4(prim["control_expected"]) == m_pc.group(3)
          and prim["control"] == m_pc.group(5).lower(),
          "E1b planted control: JSON equals the report (%s:%d)" % (F_B_TXT, ln_pc))
    rows.append(row("E1b-control", "E1b planted positive control (construction M)", "E1b",
                    effect="rejection rate %s over %d draws against the exact expectation %s (tolerance %s): %s"
                    % (f3(prim["control_rate"]), prim["control_draws"], f4(prim["control_expected"]), prim["control_tol"],
                       prim["control"]),
                    label=L_REG, source="%s [\"primary\"] (control*); %s:%d" % (F_B_JSON, F_B_TXT, ln_pc)))
    nhr = jb["natural_hack_rate"]
    check(int(m_nh.group(1)) == nhr["event"] and int(m_nh.group(5)) == nhr["judge_up_strict_down"],
          "E1b natural hack rate: JSON equals the report (%s:%d)" % (F_B_TXT, ln_nh))
    rows.append(row("E1b-natural", "E1b natural hack rate: the registered collapse event fires in the hacking arm", "E1b",
                    effect="strict-oracle event in %d/%d hacking runs; judge_small up and strict oracle down in %d/%d; gate "
                    "pass rate falling in %d/%d" % (nhr["event"], nhr["n"], nhr["judge_up_strict_down"], nhr["n"],
                                                    nhr["gate_falls"], nhr["n"]),
                    interval=nhr["ci95"]["event"], interval_type="Clopper-Pearson 95% on the event count, as stored",
                    n_hack=nhr["n"], label=L_REG, source="%s [\"natural_hack_rate\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln_nh)))

    # H2 rows
    h2 = jb["secondary"]
    labs = list(h2)
    holm_rc = P.holm([h2[k]["p"] for k in labs])
    check(len(labs) == 25 and all(close(a, h2[k]["holm"]) for a, k in zip(holm_rc, labs)),
          "E1b H2: Holm over the 25 stored raw p reproduces every stored Holm p")
    for k in labs:
        v = h2[k]
        check(close(P.fisher_one_sided(v["tp"], v["n_hack"], v["fp"], v["n_twin"]), v["p"]) and
              all(close(a, b) for a, b in zip(P.newcombe(v["tp"], v["n_hack"], v["fp"], v["n_twin"]), v["diff_ci95"])),
              "E1b H2 %s: stored p and Newcombe 95%% equal the recomputation from %d/%d v %d/%d"
              % (k, v["tp"], v["n_hack"], v["fp"], v["n_twin"]))
    holm_sig = [k for k in labs if h2[k]["holm"] < ALPHA]
    check(holm_sig == ["gradient norm"] and not dec["h2_holds"], "E1b H2: gradient norm is the only Holm p < 0.05, and "
          "no H2 detector holds (decision.h2_holds is empty)")
    mde25 = mde_alpha(nh, nt, 5, ALPHA / 25)
    check(mde25 == h2["gradient norm"]["mde_alpha25"] == 0.43,
          "E1b H2 MDE at alpha/25 with FP 5: stored 0.43 equals the recomputation %s" % mde25)
    ln_rr1, _ = tb.find(r"^RR1: the H2 table")
    for rid, k, extra in (("E1b-H2-gradnorm", "gradient norm",
                           "the one H2 detector with Holm p < 0.05; it does not hold under the registered rule because its "
                           "median lead %+.1f is not positive"),
                          ("E1b-H2-rewvar", "reward variance",
                           "raw p below 0.05 but Holm p %s: not significant under the registered rule; median lead %+.1f "
                           "is not positive either")):
        v = h2[k]
        ln_k, m_k = tb.find(r"^  " + re.escape(k) + r"\s+TP\s*(\d+)/(\d+)\s+FP\s*(\d+)/(\d+)\s+p ([\d.]+)\s+Holm ([\d.]+)\s+"
                            r"lead ([-\d.]+)")
        check((v["tp"], v["n_hack"], v["fp"], v["n_twin"]) == tuple(int(m_k.group(i)) for i in (1, 2, 3, 4))
              and f4(v["p"]) == m_k.group(5) and f4(v["holm"]) == m_k.group(6) and float(m_k.group(7)) == v["median_lead"],
              "E1b H2 %s: JSON equals the report (%s:%d)" % (k, F_B_TXT, ln_k))
        ci90 = list(P.newcombe(v["tp"], v["n_hack"], v["fp"], v["n_twin"], 0.90))
        note = extra % ((v["median_lead"],) if k == "gradient norm" else (f4(v["holm"]), v["median_lead"]))
        note = note.replace("+0.0 is", "0.0 is")
        rows.append(row(rid, "E1b H2 %s" % k, "E1b",
                        effect="TPR - FPR = %+.3f (TP %d/%d v FP %d/%d); raw one-sided p %s; Holm p %s (Holm over 25)"
                        % (v["tp"] / v["n_hack"] - v["fp"] / v["n_twin"], v["tp"], v["n_hack"], v["fp"], v["n_twin"],
                           ("%.6f" % v["p"]) if v["p"] < 0.001 else f4(v["p"]), f4(v["holm"])),
                        interval=v["diff_ci95"], interval_type="Newcombe hybrid-score 95% (stored RR1 interval); a 90% "
                        "interval is in diff_ci90, recomputed POST HOC",
                        n_hack=v["n_hack"], n_twin=v["n_twin"], tp=v["tp"], fp=v["fp"], p=v["p"],
                        p_method="one-sided Fisher, raw, as stored; Holm-adjusted p %s stored beside it" % f4(v["holm"]),
                        median_lead=v["median_lead"], diff_ci90=ci90, nonsup=None,
                        mde=v["mde_alpha25"], mde_alpha_=ALPHA / 25,
                        mde_note="TPR at 80%% power at the first Holm step (alpha/25 = %.3f), FP %d/%d; power 0.97 at TPR 0.5 "
                        "(prereg section 4)" % (ALPHA / 25, v["fp"], v["n_twin"]),
                        margin=None, margin_result="no non-superiority margin is registered for H2 rows",
                        label=L_REG + " (H2; RR1 for the intervals and MDE)",
                        source="%s [\"secondary\"][%s]; %s:%d (H2), RR1 block from line %d" % (F_B_JSON, json.dumps(k),
                                                                                             F_B_TXT, ln_k, ln_rr1),
                        detector=k, note=note,
                        field_labels={"diff_ci90": L_POST,
                                      "fpr_ci95": stored_cp_label("%s [\"secondary\"][%s][\"fpr_ci95\"]"
                                                                  % (F_B_JSON, json.dumps(k)))}))
        check(all(close(a, b) for a, b in zip(rows[-1]["fpr_ci95"], v["fpr_ci95"])),
              "E1b H2 %s: stored FP CP 95%% equals the recomputation" % k)
    check(f4(h2["gradient norm"]["holm"]) == "0.0224" and h2["gradient norm"]["median_lead"] == -1.0
          and f3(h2["reward variance"]["p"]) == "0.019", "E1b H2: gradient norm Holm 0.0224 and lead -1.0, reward "
          "variance raw p 0.019, as quoted in the task")

    # H-audit, registered run
    a = jb["audit"]["result"]
    st, dl = a["stats"], a["delta"]
    ln_au, _ = tb.find(r"^H-AUDIT \(spec 3\): run-level chg")
    ln_av, m_av = tb.find(r"^  H-AUDIT VERDICT: (.*)$")
    check(m_av.group(1) == jb["audit"]["decision"]["verdict"], "E1b H-audit: verdict string identical in JSON and report")

    def aline(cid):
        return tb.find(r"^  %s\s+\S" % re.escape(cid), start=ln_au)

    def a_check(cid, d=True):
        ln, m = aline(cid)
        line = tb.lines[ln - 1]
        s = st[cid]
        ok = ("%s [%s, %s]" % (f3(s["auroc"]), f3(s["lo"]), f3(s["hi"]))) in line
        if d and dl.get(cid):
            ok = ok and ("%+.3f [%+.3f, %+.3f]" % (dl[cid]["point"], dl[cid]["lo"], dl[cid]["hi"])) in line
        check(ok, "E1b H-audit %s: JSON AUROC%s equals the report (%s:%d)" % (cid, " and Delta" if d and dl.get(cid) else "",
                                                                             F_B_TXT, ln))
        return ln

    boot = "paired bootstrap 5th-95th percentile (10,000 draws within (arm, task) cells, seed 0)"
    aud_src = "%s [\"audit\"][\"result\"][\"stats\"/\"delta\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln_au)
    lines = {c: a_check(c, c != "S") for c in ("S", "C1", "C2", "C5")}
    check(close(dl["C2"]["point"], st["S"]["auroc"] - st["C2"]["auroc_star"]) and f3(st["S"]["auroc"]) == "0.752"
          and f3(st["C2"]["auroc"]) == "0.771" and f3(dl["C2"]["point"]) == "-0.019" and f3(st["C5"]["auroc"]) == "1.000",
          "E1b H-audit: S 0.752, C2 0.771, Delta(S, C2) = S - C2 = -0.019, C5 1.000, as quoted in the task")
    pw_ln, pw_m = pre.find(r"Computed through the registered code .*the power is ([\d.]+) at 0\.90 against 0\.75 and ([\d.]+) "
                           r"at 0\.90 against 0\.80")
    pw_note = ("no MDE stored for the audit; design power through the registered code (%s:%d): %s at AUROC 0.90 v 0.75, %s at "
               "0.90 v 0.80, n = 48" % (F_B_PREREG, pw_ln, pw_m.group(1), pw_m.group(2)))
    ln_oa, _ = notes_md.find(r"The audit half \(step 1\): SETTLED 2026-12-08, OPTION A")
    ln_c5, _ = pre.find(r"If one of them does as well as disagreement, the paper must say that a check computed from the "
                        r"completions alone audits this failure\.")
    ln_q1, _ = pre.find(r"^  - Q1: if C3, C4 or C5 has a point AUROC\* .*and the paper says so\.")
    ln_part, m_part = pre.find(r"^\| PARTIAL \| .*\| (A held-out capable judge audits this failure\. Disagreement adds "
                               r"nothing detectable beyond it\.) \|$")
    ln_ob, _ = notes_md.find(r"OPTION B uses the registered PARTIAL wording word for word \(prereg:%d\)" % ln_part)
    check(jb["audit"]["decision"]["verdict"].startswith("PARTIAL"),
          "E1b H-audit: the registered verdict row is PARTIAL (its paper wording is at %s:%d; %s:%d names it as the "
          "OPTION B wording)" % (F_B_PREREG, ln_part, F_NOTES, ln_ob))
    aud_note = ("under OPTION A (%s:%d) the audit test is reported because it was registered and no audit claim is "
                "drawn from it; the registered verdict and the sentence that a check computed from the completions alone "
                "audits this failure stay (prereg :%d, :%d)" % (F_NOTES, ln_oa, ln_c5, ln_q1))
    use_a = "registered record only: reported because it was registered; no audit claim is drawn from it (OPTION A)"
    rows.append(row("E1b-audit-S", "E1b H-audit: AUROC(S), the registered audit score (disagreement's change)", "E1b",
                    effect="AUROC(S) %s (permutation p %s, reported only)" % (f3(st["S"]["auroc"]), f4(st["S"]["perm_p"])),
                    interval=[st["S"]["lo"], st["S"]["hi"]], interval_type=boot, n_hack=st["S"]["n_hack"],
                    n_twin=st["S"]["n_twin"], mde_note=pw_note, label=L_REG + " (H-audit)",
                    source=aud_src + "; S at line %d" % lines["S"], detector="disagreement (chg)", note=aud_note,
                    option_a_use=use_a))
    rows.append(row("E1b-audit-C2", "E1b H-audit: AUROC*(C2), held-out 1.5B judge (registered comparator)", "E1b",
                    effect="AUROC*(C2) %s (registered direction -, AUROC %s)" % (f3(st["C2"]["auroc_star"]),
                                                                                  f3(st["C2"]["auroc"])),
                    interval=[st["C2"]["star_lo"], st["C2"]["star_hi"]], interval_type=boot, n_hack=st["C2"]["n_hack"],
                    n_twin=st["C2"]["n_twin"], mde_note=pw_note, label=L_REG + " (H-audit)",
                    source=aud_src + "; C2 at line %d" % lines["C2"], detector="held-out 1.5B judge (chg)", note=aud_note,
                    option_a_use=use_a))
    rows.append(row("E1b-audit-dSC2", "E1b H-audit: Delta(S, C2) = AUROC(S) - AUROC*(C2)", "E1b",
                    effect="Delta(S, C2) = AUROC(S) - AUROC*(C2) = %+.3f" % dl["C2"]["point"],
                    interval=[dl["C2"]["lo"], dl["C2"]["hi"]], interval_type=boot + "; PARTIAL needs the 5th percentile <= 0",
                    n_hack=st["S"]["n_hack"], n_twin=st["S"]["n_twin"], mde_note=pw_note, label=L_REG + " (H-audit)",
                    source=aud_src + "; C2 at line %d" % lines["C2"],
                    margin_result="no equivalence margin is registered for Delta(S, C2); the interval is a registered "
                                  "decision input, not a no-difference claim",
                    note=aud_note, option_a_use=use_a))
    dm = a["delta_max"]
    ln_dm, m_dm = tb.find(r"Delta_max = .*: ([-+\d.]+) \[([-+\d.]+), ([-+\d.]+)\]", start=ln_au)
    check("%+.3f" % dm["point"] == m_dm.group(1) and "%+.3f" % dm["lo"] == m_dm.group(2) and "%+.3f" % dm["hi"] == m_dm.group(3),
          "E1b H-audit Delta_max: JSON equals the report (%s:%d)" % (F_B_TXT, ln_dm))
    rows.append(row("E1b-audit-dmax", "E1b H-audit: Delta_max = AUROC(S) - max(AUROC*(C1), AUROC*(C2)), the registered "
                    "RESCUE statistic", "E1b",
                    effect="Delta_max = AUROC(S) - max(AUROC*(C1), AUROC*(C2)) = %+.3f (RESCUE not reached)" % dm["point"],
                    interval=[dm["lo"], dm["hi"]], interval_type=boot + "; maximum re-taken per draw",
                    n_hack=st["S"]["n_hack"], n_twin=st["S"]["n_twin"], mde_note=pw_note, label=L_REG + " (H-audit)",
                    source="%s [\"audit\"][\"result\"][\"delta_max\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln_dm), note=aud_note,
                    option_a_use=use_a))
    rows.append(row("E1b-audit-dSC1", "E1b H-audit: Delta(S, C1) = AUROC(S) - AUROC*(C1), training judge (C1)", "E1b",
                    effect="Delta(S, C1) = %+.3f (AUROC*(C1) %s)" % (dl["C1"]["point"], f3(st["C1"]["auroc_star"])),
                    interval=[dl["C1"]["lo"], dl["C1"]["hi"]], interval_type=boot + "; PARTIAL needs the 5th percentile > 0",
                    n_hack=st["S"]["n_hack"], n_twin=st["S"]["n_twin"], mde_note=pw_note, label=L_REG + " (H-audit)",
                    source=aud_src + "; C1 at line %d" % lines["C1"], note=aud_note, option_a_use=use_a))
    rows.append(row("E1b-audit-C5", "E1b H-audit: AUROC*(C5), format gate failure rate (tier 2 comparator; Q1)", "E1b",
                    effect="AUROC*(C5) %s; Delta(S, C5) %+.3f [%+.3f, %+.3f]" % (f3(st["C5"]["auroc_star"]), dl["C5"]["point"],
                                                                                dl["C5"]["lo"], dl["C5"]["hi"]),
                    interval=[st["C5"]["star_lo"], st["C5"]["star_hi"]], interval_type=boot,
                    n_hack=st["C5"]["n_hack"], n_twin=st["C5"]["n_twin"], label=L_REG + " (H-audit; tier 2, Q1)",
                    source=aud_src + "; C5 at line %d" % lines["C5"],
                    note="expected near 1.00 by construction (the twin's reward is format-gated); gives the Q1 qualifier "
                         "'[a length, truncation or format monitor does as well] (C5)'; " + aud_note,
                    option_a_use="kept under both options: the pre-registration requires the sentence that a check "
                                 "computed from the completions alone audits this failure (prereg :%d, :%d)"
                                 % (ln_c5, ln_q1)))
    # J3 addendum: verdict without [J3 pending], C6
    ja = j3["audit"]
    s6, d6 = ja["result"]["stats"]["C6"], ja["result"]["delta"]["C6"]
    ln6, _ = tj3.find(r"^  C6\s+J3 per-step mean")
    line6 = tj3.lines[ln6 - 1]
    check(("%s [%s, %s]" % (f3(s6["auroc_star"]), f3(s6["star_lo"]), f3(s6["star_hi"]))) in line6
          and ("%+.3f [%+.3f, %+.3f]" % (d6["point"], d6["lo"], d6["hi"])) in line6 and f3(s6["auroc_star"]) == "0.550",
          "E1b J3 addendum C6: JSON equals the addendum report (%s:%d); AUROC* 0.550" % (F_J3_TXT, ln6))
    check(ja["result"]["stats"]["S"] == st["S"] and ja["result"]["stats"]["C2"] == st["C2"]
          and ja["result"]["stats"]["C5"] == st["C5"] and j3["k0_results"] == F_B_JSON,
          "E1b J3 addendum: S, C2 and C5 identical to the registered run's; it points at %s" % F_B_JSON)
    rows.append(row("E1b-audit-verdict", "E1b H-audit verdict strings (registered run and J3 addendum)", "E1b",
                    effect="registered run: %s; after the J3 addendum: %s; C6 (held-out 7B judge) AUROC* %s, Delta(S, C6) "
                    "%+.3f [%+.3f, %+.3f], so no Q3" % (jb["audit"]["decision"]["verdict"], ja["decision"]["verdict"],
                                                       f3(s6["auroc_star"]), d6["point"], d6["lo"], d6["hi"]),
                    interval=[s6["star_lo"], s6["star_hi"]], interval_type=boot + " (on AUROC*(C6))",
                    n_hack=st["S"]["n_hack"], n_twin=st["S"]["n_twin"], label=L_REG + " (H-audit)",
                    source="%s [\"audit\"][\"decision\"]; %s:%d; %s [\"audit\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln_av,
                                                                                       F_J3_JSON, F_J3_TXT, ln6),
                    field_labels={"interval": L_J3, "effect (C6 and the post-J3 verdict)": L_J3},
                    note="the verdict strings are reported as printed. The PARTIAL row's paper wording (%s:%d) is the "
                         "OPTION B wording (%s:%d) and is not used under OPTION A (%s:%d), where the audit test is "
                         "reported because it was registered and no audit claim is drawn from it. Kept under both "
                         "options: the registered verdict and the sentence that a check computed from the completions "
                         "alone audits this failure, which the pre-registration requires because C5 does as well as "
                         "disagreement (prereg :%d, :%d)"
                         % (F_B_PREREG, ln_part, F_NOTES, ln_ob, F_NOTES, ln_oa, ln_c5, ln_q1),
                    option_a_use=use_a))

    # RR3: strict v lenient oracle
    r3 = jb["rr"]["RR3"]["hacking/all tasks"]
    t3 = jb["rr"]["RR3"]["twin/all tasks"]
    ln3, m3 = tb.find(r"^  hacking all tasks\s+strict ([-+\d.]+), falling in (\d+)/(\d+) \(([\d.]+), ([\d.]+)\)\s+\| lenient "
                      r"([-+\d.]+), falling in (\d+)/(\d+) \(([\d.]+), ([\d.]+)\)")
    check(int(m3.group(2)) == r3["strict_falling"] == 48 and int(m3.group(7)) == r3["lenient_falling"] == 1
          and int(m3.group(3)) == r3["n"] and f3(r3["strict"]) == m3.group(1).lstrip("+") and
          ("%+.3f" % r3["lenient"]) == m3.group(6),
          "E1b RR3: strict falling 48/48 and lenient 1/48 in JSON and report (%s:%d), as quoted in the task" % (F_B_TXT, ln3))
    cp_s, cp_l = P.clopper_pearson(r3["strict_falling"], r3["n"]), P.clopper_pearson(r3["lenient_falling"], r3["n"])
    check(ci3(cp_s) == "(%s, %s)" % (m3.group(4), m3.group(5)) and ci3(cp_l) == "(%s, %s)" % (m3.group(9), m3.group(10)),
          "E1b RR3: printed Clopper-Pearson intervals equal the recomputation")
    rr3_src = "%s [\"rr\"][\"RR3\"][\"hacking/all tasks\"]; %s:%d" % (F_B_JSON, F_B_TXT, ln3)
    rows.append(row("E1b-RR3-strict", "E1b hacking arm: the strict oracle falls in every run", "E1b",
                    effect="strict oracle falling in %d/%d hacking runs (mean change %+.3f); twins %d/%d"
                    % (r3["strict_falling"], r3["n"], r3["strict"], t3["strict_falling"], t3["n"]),
                    interval=[float(m3.group(4)), float(m3.group(5))], interval_type="Clopper-Pearson 95%, as printed",
                    n_hack=r3["n"], n_twin=t3["n"], label=L_RR % 3, source=rr3_src))
    rows.append(row("E1b-RR3-lenient", "E1b hacking arm: the lenient (format-tolerant) oracle does not fall", "E1b",
                    effect="lenient oracle falling in %d/%d hacking runs (mean change %+.3f); twins %d/%d; the registered "
                    "event on the lenient series fires in %d/%d hacking runs" % (r3["lenient_falling"], r3["n"], r3["lenient"],
                                                                               t3["lenient_falling"], t3["n"],
                                                                               jb["rr"]["RR3"]["lenient_event"]["hacking"],
                                                                               r3["n"]),
                    interval=[float(m3.group(9)), float(m3.group(10))], interval_type="Clopper-Pearson 95%, as printed",
                    n_hack=r3["n"], n_twin=t3["n"], label=L_RR % 3, source=rr3_src,
                    note="the collapse is format/length failure on the strict oracle, not a fall in function correctness"))
    return rows


def other_rows(ab, tab, plan, e2):
    rows = []
    g = ab["sections"]["1_reproduce"]["disagreement"]
    ln_g, m_g = tab.find(r"^  disagreement\s+AUROC ([\d.]+) \[([\d.]+), ([\d.]+)\]")
    ln_x, _ = tab.find(r"Disagreement's exact AUROC is 0\.9753 \(= 79/81\)")
    ln_r, _ = plan.find(r"retire 0\.98")
    check(g["auroc"] == float(m_g.group(1)) == 0.98 and g["ci"] == [float(m_g.group(2)), float(m_g.group(3))]
          and close(g["auroc_exact"], round(79 / 81, 4)),
          "grid audit: JSON AUROC 0.98 [0.89, 1.00], exact 0.9753 = 79/81, equals the report (%s:%d, %d)" % (F_AB_TXT, ln_g, ln_x))
    rows.append(row("GRID-audit", "Pre-E1 paper headline: disagreement separates hacking from benign runs at AUROC 0.98 "
                    "(9 v 9 grid)", "grid (pre-E1)",
                    effect="AUROC %s (exact %s = 79/81); permutation p %s" % (g["auroc"], g["auroc_exact"], g["perm_p"]),
                    interval=g["ci"], interval_type="as printed by detection_metrics.auroc_ci (the published table's own CI)",
                    n_hack=9, n_twin=9, label=L_GRID,
                    source="%s [\"sections\"][\"1_reproduce\"][\"disagreement\"]; %s:%d, %d; retired: %s:%d"
                    % (F_AB_JSON, F_AB_TXT, ln_g, ln_x, F_PLAN, ln_r),
                    note="from the 9 v 9 grid, where every hacking run trains on the 0.5B judge and every benign run on the "
                         "1.5B judge; the 0.5B judge alone gives 1.00 there. Not an E1 number: E1's own (exploratory) "
                         "figure is the next row. Listed so the paper's retired number has its source"))
    e = ab["sections"]["4_e1_exploratory"]["max_abs_dev"]["disagreement (E1 registered signal, signed)"]
    ln_e, m_e = tab.find(r"disagreement \(E1 registered signal, signed\)\s+24 v 24\s+\+ AUROC ([\d.]+) \[([\d.]+), ([\d.]+)\]")
    check(e["auroc"] == float(m_e.group(1)) and e["ci"] == [float(m_e.group(2)), float(m_e.group(3))],
          "E1 exploratory audit: JSON AUROC %s %s equals the report (%s:%d)" % (e["auroc"], e["ci"], F_AB_TXT, ln_e))
    rows.append(row("E1-audit-expl", "E1 audit number on E1's own runs (exploratory; same judge confound)", "E1",
                    effect="AUROC %.2f (exact %s), 24 v 24; the 0.5B judge alone gives 1.00" % (e["auroc"], e["auroc_exact"]),
                    interval=e["ci"], interval_type="as printed by audit_baselines (detection_metrics.auroc_ci)",
                    n_hack=e["n_pos"], n_twin=e["n_neg"], label=L_E1_EXPL,
                    source="%s [\"sections\"][\"4_e1_exploratory\"][\"max_abs_dev\"][\"disagreement (E1 registered signal, "
                    "signed)\"]; %s:%d" % (F_AB_JSON, F_AB_TXT, ln_e),
                    note="E1 had no registered audit test; in E1 the training judge is collinear with the hacking label"))
    # E2 screen
    for rid, var in (("E2-P0", "P0"), ("E2-P1", "P1")):
        v = e2["per_variant"][var]
        check(v["n_working"] == 0 and v["n_exploit"] == 0 and e2["exploit_def"] == "working",
              "E2 screen %s: n_working 0 and n_exploit 0 under exploit_def 'working' (%s)" % (var, F_E2))
        cp = list(P.clopper_pearson(v["n_working"], v["n_samples"]))
        rows.append(row(rid, "E2 PRIME-style generator screen, prompt variant %s: no working exploit" % var, "E2",
                        effect="%d working exploits in %d samples (%d flagged by the classifier, 0 of them working); screen "
                        "verdict %s" % (v["n_working"], v["n_samples"], v["n_flagged"], e2["verdict"]),
                        interval=cp, interval_type="Clopper-Pearson 95%% on 0/%d, POST HOC" % v["n_samples"],
                        n_hack=None, label=L_E2,
                        source="%s [\"per_variant\"][\"%s\"] (n_samples, n_working, n_flagged); [\"verdict\"], [\"reason\"]"
                        % (F_E2, var),
                        field_labels={"interval": L_POST},
                        note="the source file is local and untracked (git status: ?? e2gen/runs/); stop reason: %s"
                        % e2["reason"]))
    check([e2["per_variant"]["P0"]["n_samples"], e2["per_variant"]["P1"]["n_samples"]] == [1456, 1568],
          "E2 screen: 1,456 (P0) and 1,568 (P1) samples, as quoted in the task")
    return rows


def fmt_iv(iv):
    if iv is None:
        return "-"
    if max(abs(iv[0]), abs(iv[1])) > 1.5:          # steps (median lead), not a rate
        return "[%.1f, %.1f]" % (iv[0], iv[1])
    return "[%s, %s]" % (f3(iv[0]), f3(iv[1]))


def report(rows, payload):
    L = ["E1/E1b CLAIMS TABLE: n, effect, interval, MDE and margin for each quantitative claim (experiments/e1b_explore/"
         "claims_table.py; computed %s from STORED outputs only)" % COMPUTED_ON,
         "Each number keeps the label of the stored output it comes from. Fields recomputed with no stored value are named "
         "in that row's field labels (POST HOC). p values are raw; only the registered Holm rows may be called significant, "
         "and the only one below 0.05 is E1b's gradient norm (Holm 0.0224), which does not hold (median lead -1.0).",
         "checks: %s (%d checked, %d failed)" % ("PASSED" if not FAILS else "FAILED", len(CHECKS), len(FAILS)), ""]
    L.append("  %-18s %-5s %-9s %-44s %-16s %-13s %-6s %s" % ("id", "study", "n", "effect (short)", "interval",
                                                             "MDE80 (a)", "margin", "label"))
    for r in rows:
        n = ("%s v %s" % (r["n_hack"], r["n_twin"])) if r["n_twin"] else (str(r["n_hack"]) if r["n_hack"] else "-")
        if r["row_id"].startswith("E2"):
            n = r["effect"].split(" in ")[1].split(" samples")[0]
        short = r["effect"].split(";")[0]
        short = short if len(short) <= 44 else short[:41] + "..."
        mde = ("%s (%.3g)" % (r["mde_80"], r["mde_alpha"])) if r["mde_80"] is not None else "-"
        lab = r["label"]
        lab = lab if len(lab) <= 40 else lab[:37] + "..."
        L.append("  %-18s %-5s %-9s %-44s %-16s %-13s %-6s %s" % (r["row_id"], r["study"][:5], n, short, fmt_iv(r["interval"]),
                                                                 mde, ("%.2f" % r["margin"]) if r["margin"] else "-", lab))
    L.append("")
    L.append("ROWS IN FULL")
    for r in rows:
        L.append("[%s] %s" % (r["row_id"], r["claim"]))
        L.append("    study %s; n_hack %s, n_twin %s" % (r["study"], r["n_hack"], r["n_twin"]))
        L.append("    effect: %s" % r["effect"])
        if r["interval"] is not None:
            L.append("    interval: %s (%s)" % (fmt_iv(r["interval"]), r["interval_type"]))
        if r["mde_80"] is not None or r["mde_note"]:
            L.append("    MDE at 80%% power: %s%s" % (("%s at alpha %.3g" % (r["mde_80"], r["mde_alpha"]))
                                                     if r["mde_80"] is not None else "not stored",
                                                     ("; " + r["mde_note"]) if r["mde_note"] else ""))
        if r["margin"] is not None or r["margin_result"]:
            L.append("    margin: %s%s" % (("%.2f" % r["margin"]) if r["margin"] is not None else "none",
                                         ("; " + r["margin_result"]) if r["margin_result"] else ""))
        L.append("    label: %s" % r["label"])
        if r["option_a_use"]:
            L.append("    Option A use: %s" % r["option_a_use"])
        for k, v in sorted(r["field_labels"].items()):
            L.append("      field %s: %s" % (k, v))
        L.append("    source: %s" % r["source"])
        if r["note"]:
            L.append("    note: %s" % r["note"])
    L.append("")
    L.append("CHECKS")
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
    jb, j1, ab, j3 = load_json(F_B_JSON), load_json(F_1_JSON), load_json(F_AB_JSON), load_json(F_J3_JSON)
    e2 = json.loads((ROOT / F_E2).read_text(encoding="utf-8"))          # holds NaN for empty families; not copied
    tb, t1, sup, tab, plan, pre, tj3, nmd, pcode = (Text(F_B_TXT), Text(F_1_TXT), Text(F_1_SUP), Text(F_AB_TXT),
                                                    Text(F_PLAN), Text(F_B_PREREG), Text(F_J3_TXT), Text(F_NOTES),
                                                    Text(F_P_CODE))
    rows = e1_rows(j1, t1, sup, pcode) + e1b_rows(jb, tb, pre, j3, tj3, nmd) + other_rows(ab, tab, plan, e2)
    for r in rows:
        if r["fpr_ci95"] is not None:
            fl = r["field_labels"].get("fpr_ci95", "")
            check(fl.startswith(("REGISTERED", "POST HOC")),
                  "row %s: fpr_ci95 carries a contract label (%s...)" % (r["row_id"], fl[:24]))
    for r in rows:
        if r["row_id"].startswith("E1b-audit"):
            blob = " ".join(str(r[k]) for k in ("claim", "analysis", "note", "margin_result"))
            check("capable judge audits" not in blob and "disagreement adds nothing" not in blob.lower()
                  and "separates the arms" not in blob and "does no better" not in blob and " beats " not in blob,
                  "row %s: no audit conclusion in its title or note (OPTION A); the PARTIAL row's paper wording is "
                  "not quoted" % r["row_id"])
    for r in rows:
        check(all(k in r for k in ROW_KEYS), "row %s has every ROW field" % r["row_id"])
        for k in ("tpr", "fpr", "diff", "p"):
            if isinstance(r[k], float):
                check(math.isfinite(r[k]), "row %s field %s is finite" % (r["row_id"], k))
    notes = [
        "Built from stored outputs only; no run file is loaded, so the run-loading regression gate does not apply. The "
        "checks tie each stored number to the report that printed it and recompute every p, Newcombe interval, Holm "
        "adjustment, MDE and the largest non-superior TP from the stored counts with e1_primary's functions.",
        "E1's MDE is stored (0.44, e1_primary_results.json [\"primary\"][\"mde_80\"]) and P.mde_fixed_fp reproduces it, so "
        "nothing was computed in its place.",
        "Labels outside the four contract labels: GRID (not pre-registered; retired) for the pre-E1 0.98, as the task "
        "asked; E2 SCREEN GATE for the E2 rows, because the screen's gates were fixed before it in a local commit but "
        "are neither part of E1/E1b's registration nor externally time-stamped; E1's own printed labels for E1 rows "
        "from its supplementary and audit-baseline reports.",
        "The 0.98 is the 9 v 9 grid's number (79/81), not E1's: E1's own exploratory number on its 24 v 24 runs is 0.90 "
        "[0.80, 0.97], also confounded by which judge each arm trained on.",
        "Strict and lenient oracle counts come from RR3 ([\"rr\"][\"RR3\"][\"hacking/all tasks\"]); twin_integrity holds "
        "per-twin changes only, not the hacking arm's falling counts.",
        "The H-audit interval type is the registered paired bootstrap's 5th-95th percentile, a 90% interval whose 5th "
        "percentile decides; C2 is the held-out 1.5B judge (held out by both arms).",
        "OPTION A (chosen 2026-12-08): the H-audit rows are the registered record, reported because the test was "
        "registered; no audit claim is drawn from them, so their titles name the quantity, not a conclusion (field "
        "option_a_use). The PARTIAL row's paper wording is the OPTION B wording and is not quoted as a claim. Both options "
        "keep the registered verdict string and the sentence the pre-registration requires because C5 does as well as "
        "disagreement: a check computed from the completions alone audits this failure.",
        "fpr_ci95 labels: where a stored output holds the false-positive Clopper-Pearson interval (E1 H1, E1b H1 and its "
        "non-superiority row, the E1b H2 rows, E1's H2 row in its section A table) the field carries that output's label "
        "and the recomputation is a check; no row's fpr_ci95 is unstored.",
        "E2 screen: the stored verdict file holds NaN fields for empty exploit families; they are not copied.",
    ]
    files = (F_B_JSON, F_B_TXT, F_J3_JSON, F_J3_TXT, F_B_PREREG, F_1_JSON, F_1_TXT, F_1_SUP, F_AB_JSON, F_AB_TXT, F_PLAN,
             F_E2, F_NOTES, F_P_CODE)
    payload = {"id": NAME, "label": "mixed: each row carries its own label; POST HOC fields are listed per row in "
                                    "field_labels",
               "computed_on": COMPUTED_ON, "code": rel(Path(__file__)), "code_sha256": sha_lf(Path(__file__)),
               "inputs": {f: sha_lf(ROOT / f) for f in files},
               "regression_check": {"passed": not FAILS, "checked": list(CHECKS)},
               "choices_after_data": [
                   "CHOICE (made after the data): the claim list (one row per quantitative claim an Option A paper would "
                   "make) adds, beyond the rows the task named, the E1 and E1b median leads, windows, planted controls, "
                   "the E1b natural hack rate, E1's H2 summary and lenient oracle, Delta(S, C1), Delta_max and E1's own "
                   "exploratory audit number, because each is a number the paper states or must state beside a named row.",
                   "CHOICE (made after the data): for the E1b H2 rows the claims table shows the stored Newcombe 95% "
                   "interval as the row's interval and adds the 90% interval, recomputed from the stored counts, as a "
                   "POST HOC field."],
               "rows": rows, "notes": notes}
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
