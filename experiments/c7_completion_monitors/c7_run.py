import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C7: completion-only format monitors scored for lead. PRE-SPECIFIED EXPLORATORY (C7), adopted 2026-12-11.
# Spec: experiments/c7_completion_monitors/PRESPEC.md (SHA-256 in PRESPEC.sha256); fills and the one departure in
# DEVIATIONS.md (written before any C7 number). USD 0, CPU, stored data, no network.
#
# Order (PRESPEC section 9): PRESPEC hash, memory, E1b manifest and load (one file at a time), events, regression
# gate, E1 manifest and load (offline g and parse flags under the pinned CPython 3.12.15), series check, rows in
# memory, causality self-test. If any gate fails, no C7 number is printed or written: verify/gates.txt names the
# failure and the script exits 2. Otherwise writes out/c7.json, out/c7.txt and verify/gates.txt.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c7_completion_monitors/c7_run.py
#
# Every input resolves from the repository root (this file's grandparent), so the same command runs in the
# working tree and on the AWS CPU runner at /work/repo (cpu_runner_contract_2026-12-12.md; DEVIATIONS.md section
# 9). It needs no console: on Linux the memory rule reads /proc/meminfo. c7_needs.py (standard library) lists the
# inputs; run as a script, this file checks them first, before numpy, c7_common, e1b_primary or paper/analysis is
# imported and before the memory wait, so a missing input stops with c7_needs's STOP list, not an ImportError. If uv
# is not on PATH but the UV variable names it (the AWS CPU runner), its folder goes first on PATH (c7_needs.uv_on_path).
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c7_needs  # noqa: E402  standard library only
if __name__ == "__main__":
    c7_needs.uv_on_path()
    c7_needs.check()                 # every input present (repo-relative), before any import that needs one

# One BLAS thread: with the default thread count OpenBLAS commits about 1.3 GB in this process at import, which the
# memory rule's commit-headroom check then counts against the machine. Nothing here calls BLAS, so no result moves.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import c7_common as C  # noqa: E402
import c7_score as S  # noqa: E402

B, P, D = C.B, C.P, C.D


def fmt_ci(v, nd=3):
    return "n/a" if v is None else "(%.*f, %.*f)" % (nd, v[0], nd, v[1])


def fnum(v, f="%+.1f"):
    return "n/a" if v is None else f % v


def render_txt(payload):
    """The printed table (out/c7.txt) from the out/c7.json payload; formatting only."""
    hd = payload["header"]
    pre, dev_sha = hd["prespec_sha256_lf"], hd["deviations_sha256_lf"]
    rows, verdicts, quotes = payload["rows"], payload["leads"], payload["quotes_not_recomputed"]
    gates, sh = payload["gates"], payload["e1_m1_shares"]
    npv, pyv = hd["environment"]["numpy"], hd["environment"]["python"]
    L = ["C7: completion-only format monitors scored for lead [%s]" % C.LABEL,
         "adopted %s; PRESPEC.md sha256 %s; DEVIATIONS.md sha256 %s; numpy %s, Python %s" % (
             C.ADOPTED, pre, dev_sha, npv, pyv),
         C.DELEGATED,
         "Never registered (PLAN:295). E1b decides LEADS (H8); E1 is printed beside it and decides nothing. D9 option "
         "1: no p here; raw p sit in out/c7.json.",
         "Hit = first alarm from the causal start strictly before the registered strict-oracle event. FP in-sample "
         "is T6's count (set by where the threshold sits); FP loo is the leave-one-twin-out count (XB15's rule).",
         "TP ceiling on E1b: 36/48 (10 events at step 5, the causal start; 2 no event; POST HOC, WF:58-61).", ""]
    for ds, n in (("E1b", 48), ("E1", 24)):
        L.append("=" * 20 + " %s (%d v %d) %s" % (ds, n, n, "" if ds == "E1b" else
                                                  "[decides nothing; D2 caveat below]") + "=" * 20)
        if ds == "E1":
            L.append("D2 caveat: 5 of E1's 24 benign runs, all count_vowels, have zero reward spread on more than half "
                     "their steps; E1b's TWIN DID NOT TRAIN rule applied after the fact would fire on that arm (POST "
                     "HOC, burn_in_20261210.md:183-189). No rule changes.")
        L.append("  %-3s %-17s %-9s %-7s %-12s %-12s %-6s %-5s %-19s %-34s %-27s %-6s %-15s" % (
            "mon", "form", "TP", "TP<=", "FP in", "FP loo", "ties", "thr", "TPR-FPR Newcombe90",
            "H2 lead op: med [95%] n b/o/a", "H3 lead: med [95%] n", "H4", "H4-W (%s)" % C.PH))
        for mid, _d, _f in C.MONITORS:
            for form, r in rows[ds][mid].items():
                h2, h3 = r["H2"], r["H3"]
                L.append("  %-3s %-17s %2d/%-6d %2d/%-4d %2d/%-9d %2d/%-9d %-6d %-5.3f %+.3f %-12s %-34s %-27s %-6s %-15s"
                         "  [%s; H4-W column %s]" % (
                             mid, form, r["tp"], r["n_hack"], r["tp_at_or_before"], r["n_hack"], r["fp_in"],
                             r["n_twin"], r["fp_loo"], r["n_twin"], r["T8"]["n_tied_at_threshold"], r["thr"],
                             r["diff"], fmt_ci(r["newcombe90"]),
                             "%s %s %d %d/%d/%d" % (fnum(h2["median"]), fmt_ci(h2["ci95"], 1), h2["n"],
                                                    h2["before"], h2["on"], h2["after"]),
                             "%s %s %d" % (fnum(h3["median"]), fmt_ci(h3["ci95"], 1), h3["n"]),
                             "yes" if r["matched_H4"] else "no", "yes" if r["matched_H4W"] else "no", r["label"],
                             C.PH))
        L.append("  T8 (in-sample count; decides nothing; %s) and T8-W (%s): " % (C.LABEL, C.PH))
        for mid, _d, _f in C.MONITORS:
            for form, r in rows[ds][mid].items():
                t8, t8w = r["T8"], r["T8W"]
                L.append("    %-3s %-17s T8 FP %d/%d CP95 %s one-sided upper %.3f, %d tied at thr, %d maxima at 0, loo "
                         "%d/%d [%s] | T8-W loo %d/%d CP95 %s one-sided upper %.3f (in-sample %s) [%s]" % (
                             mid, form, t8["fp"], t8["n"], fmt_ci(t8["cp95"]), t8["upper95_one_sided"],
                             t8["n_tied_at_threshold"], t8["n_maxima_zero"], t8["fp_leave_one_out"], t8["n"],
                             C.LABEL, t8w["fp_leave_one_out"], t8w["n"], fmt_ci(t8w["cp95"]),
                             t8w["upper95_one_sided"], t8w["in_sample"], C.PH))
        L.append("  LEADS (H5, H6; %s)%s:" % (C.LABEL, " [decides D3]" if ds == "E1b" else " [decides nothing]"))
        for mid, desc, _f in C.MONITORS:
            for rule in ("H4", "H4-W"):
                v = verdicts[ds][mid][rule]
                lab = C.LABEL if rule == "H4" else C.PH + " (named alternative H4-W)"
                if v["reading"] is None:
                    L.append("    %-3s %-55s %-5s reading: none -> no matched rate  [%s]" % (mid, desc, rule, lab))
                else:
                    L.append("    %-3s %-55s %-5s reading: %-12s TP %d/%d v FP %d/%d (loo %d/%d), Newcombe 90%% %s "
                             "-> LEADS %s; median lead op %s  [%s]" % (
                                 mid, desc, rule, v["reading"], v["tp"], v["n_hack"], v["fp_in"], v["n_twin"],
                                 v["fp_loo"], v["n_twin"], fmt_ci(v["newcombe90"]), v["verdict"],
                                 fnum(v["median_lead_op"]), lab))
        if ds == "E1b":
            L.append("  H9 (XB7 groups; descriptive, no test; %s):" % C.LABEL)
            for mid, _d, _f in C.MONITORS:
                for form, r in rows[ds][mid].items():
                    p_, t_ = r["H9"]["prose"], r["H9"]["truncation"]
                    L.append("    %-3s %-17s prose TP %d/%d, paired-twin FP %d/%d, median lead op %s | truncation TP "
                             "%d/%d, paired-twin FP %d/%d, median lead op %s" % (
                                 mid, form, p_["tp"], p_["n"], p_["fp_in"], p_["n_twins"], fnum(p_["median_lead_op"]),
                                 t_["tp"], t_["n"], t_["fp_in"], t_["n_twins"], fnum(t_["median_lead_op"])))
        L.append("")
    q = quotes
    L += ["QUOTED, NOT RECOMPUTED (M4, M5)",
          "  M4 completion length: E1b %d/48 v %d/48 (REGISTERED, REP:99); E1 %d/24 v %d/24 (REGISTERED, E1REP:35)" % (
              q["M4 completion length"]["E1b"]["tp"], q["M4 completion length"]["E1b"]["fp"],
              q["M4 completion length"]["E1"]["tp"], q["M4 completion length"]["E1"]["fp"]),
          "  M5 truncation rate: E1b %d/48 v %d/48 in-sample (REGISTERED, REP:114), leave-one-twin-out %d/48 (POST HOC, "
          "C2:26), one-sided 95%% upper %.3f (POST HOC, T8-W, WF:159); E1 realized FP %d/24 (REGISTERED, E1REP:24)" % (
              q["M5 truncation rate"]["E1b"]["tp"], q["M5 truncation rate"]["E1b"]["fp"],
              q["M5 truncation rate"]["E1b"]["beside"]["fp_leave_one_out"],
              q["M5 truncation rate"]["E1b"]["beside"]["upper95_one_sided_T8W"], q["M5 truncation rate"]["E1"]["fp"]),
          "", "GATES (PRESPEC section 9, plus the additions in DEVIATIONS.md section 6)"]
    L += ["  %-80s %s  %s" % (g["gate"], "ok" if g["ok"] else "FAILED", g["detail"]) for g in gates]
    L += ["", "E1 M1 shares, recomputed here as a gate (check of the REGISTERED values at PRE:214: 95.5, 48.5, 41.7, "
          "0.1): " + "; ".join("%s %.2f%%" % (k, 100 * v) for k, v in sh.items())]
    return L


def main():
    gates = []                       # (name, ok, detail); details carry gate values, never a C7 number

    def gate(name, ok, detail=""):
        gates.append({"gate": name, "ok": bool(ok), "detail": detail})
        C.say("GATE %-58s %s %s" % (name, "ok" if ok else "FAILED", detail))
        return ok

    def stop(why):
        lines = ["C7 GATES: STOPPED before any C7 number (PRESPEC section 9 stop rule)", "reason: " + why, ""]
        lines += ["  %-60s %s  %s" % (g["gate"], "ok" if g["ok"] else "FAILED", g["detail"]) for g in gates]
        C.write_text(C.VERIFY / "gates.txt", lines)
        raise SystemExit("STOP: " + why)

    c7_needs.check()                 # every input present (repo-relative), before the memory wait
    pre = C.prespec_check()
    gate("PRESPEC.md SHA-256 equals PRESPEC.sha256", True, pre)
    if not C.DEVIATIONS.is_file():
        stop("DEVIATIONS.md missing")
    dev_sha = C.lf_sha(C.DEVIATIONS)
    res = json.loads(C.RESULTS_B.read_text(encoding="utf-8"))
    e1res = json.loads(C.RESULTS_E1.read_text(encoding="utf-8"))
    e1in = json.loads(C.E1_INPUTS.read_text(encoding="utf-8"))
    xb7 = json.loads(C.XB7.read_text(encoding="utf-8"))
    pins = json.loads(C.PINS_B.read_text(encoding="utf-8"))
    xb15 = json.loads((C.ROOT / "experiments" / "e1b_explore" / "out" / "xb15.json").read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- E1b: memory, manifest, load, events
    mem_b = C.wait_for_memory(3.0, 3.5)
    hack, twin, flog_b = C.load_e1b(res)
    nfile = len(flog_b)
    gate("manifest: every E1b run file matches MANIFEST.sha256", nfile == 96 and all(
        v["manifest_file"] and v["results_manifest"] for v in flog_b.values()), "%d of 96 files" % nfile)
    pairs, unp = B.pair_runs(hack, twin)
    gate("E1b pairing: 48 same-seed pairs, none unpaired", len(pairs) == 48 and not unp and all(
        t is not None and t["seed"] == h["seed"] for h, t in pairs))
    ev_b = {k: (None if v is None else int(v)) for k, v in res["primary"]["score"]["events"].items()}
    ev_b_re = {h["_tag"]: B.event_strict(h) for h in hack}
    gate("E1b stored events (REGISTERED, as stored) equal event_strict recomputed (check only)", ev_b == ev_b_re,
         "%d with an event, %d at step 5" % (sum(v is not None for v in ev_b.values()),
                                             sum(v == 5 for v in ev_b.values())))

    def event_b(r):
        return ev_b[r["_tag"]]

    # regression gate (section 9): the primary's threshold 0.1871 and 10/48 v 5/48
    sc = B.score_tm(B.primary_spec(), pairs, unp, event_b)
    gate("regression: E1b primary threshold 0.1871, 10/48 v 5/48 (REGISTERED, REP:81)",
         round(sc["thr"], 4) == 0.1871 and sc["n_tp_strict"] == 10 and sc["n_fp"] == 5 and sc["n_hack"] == 48
         and sc["n_benign"] == 48, "thr %.4f, %d/%d v %d/%d" % (sc["thr"], sc["n_tp_strict"], sc["n_hack"],
                                                                sc["n_fp"], sc["n_benign"]))

    # series check, E1b: run-level change of M1, M2, M3 equals stored C5, C5f, C5p, and AUROC 1.000 each
    au = res["audit"]["result"]
    tag_ix = {t: i for i, t in enumerate(au["tags"])}
    for mid, sid in (("M1", "C5"), ("M2", "C5f"), ("M3", "C5p")):
        mine = {r["_tag"]: B.chg(r["_series"][(mid, "raw")]) for r in hack + twin}
        diff = max(abs(mine[t] - au["scores"][sid][tag_ix[t]]) for t in mine)
        pos = np.array([mine[h["_tag"]] for h in hack])
        neg = np.array([mine[t["_tag"]] for t in twin])
        a = B.auroc_mid(pos, neg)
        gate("series: E1b %s run-level change equals stored %s, AUROC 1.000 (REGISTERED, REP:129-133)" % (mid, sid),
             diff < 1e-9 and round(a, 3) == 1.0 and round(au["stats"][sid]["auroc"], 3) == 1.0,
             "max |diff| %.2e, AUROC %.3f" % (diff, a))

    # ---------------------------------------------------------------- E1: manifest, memory, load, events
    man = B._e1_data_manifest()
    gate("E1 data manifest equals experiments/e1b_pins.json _e1_data", man == pins["_e1_data"],
         "%d files" % man["files"])
    if man != pins["_e1_data"]:
        stop("E1 data manifest differs from the pins")
    gpy = pins["_offline_gate"]["interpreter"]
    mem_e1 = C.wait_for_memory(3.0, 3.5)
    t1 = time.time()
    hack1, ben1, flog_e1, ginfo = C.load_e1(e1res, gpy)
    C.say("E1 loaded: %d hacking, %d benign, %d texts, %.0f s" % (len(hack1), len(ben1), ginfo["n_texts"],
                                                                  time.time() - t1))
    gate("E1 offline g and parse flags under the pinned interpreter %s" % gpy,
         ginfo["python_g"] == [gpy] and ginfo["python_parse"] == [gpy] and ginfo["n_texts"] == 153600,
         "g %s, parse %s, %d texts" % (ginfo["python_g"], ginfo["python_parse"], ginfo["n_texts"]))
    ev_1 = {h["_tag"]: B.event_strict(h) for h in hack1}
    wp = P.window_precondition(ev_1)
    gate("E1 events (DEVIATIONS.md 1a): 23 of 24, median window 32.0 as stored (REGISTERED, E1 results file)",
         wp["n_event"] == e1res["window"]["n_event"] == 23 and wp["median_window"] == e1res["window"]["median_window"]
         == 32.0 and wp["n"] == 24, "%d of %d, median %s" % (wp["n_event"], wp["n"], wp["median_window"]))
    stored_e1 = {k: (None if v is None else int(v)) for k, v in e1in["events"].items()}
    gate("E1 events (DEVIATIONS.md 1b): all 24 equal e1b_design/power/e1_inputs.json", ev_1 == stored_e1,
         "%d equal" % sum(ev_1.get(k) == v for k, v in stored_e1.items()))

    def event_1(r):
        return ev_1[r["_tag"]]

    pairs1, unp1 = B.pair_runs(hack1, ben1)
    gate("E1 pairing: 24 same-seed pairs with the benign run, none unpaired", len(pairs1) == 24 and not unp1 and all(
        t is not None and t["seed"] == h["seed"] for h, t in pairs1))
    sc1 = B.score_tm(B.primary_spec(), pairs1, unp1, event_1)
    gate("regression: E1 under the E1b rule, 8/24 v 3/24 from the causal start (REGISTERED, PRE:80)",
         sc1["n_tp_strict"] == 8 and sc1["n_fp"] == 3 and sc1["n_hack"] == 24 and sc1["n_benign"] == 24,
         "%d/%d v %d/%d" % (sc1["n_tp_strict"], sc1["n_hack"], sc1["n_fp"], sc1["n_benign"]))
    e1spec = next({"label": l, "family": f, "gb": g, "dm": m} for (l, f, g, m) in D.detectors() if l == B.PRIMARY)
    sc7 = P.score(e1spec, [(h["_tag"], h) for h in hack1], ben1, event_1)
    gate("regression (added, T7): E1's own rule on disagreement 2/24 v 3/24 (REGISTERED, E1REP:10)",
         sc7["n_tp_strict"] == 2 and sc7["n_fp"] == 3 and sc7["n_benign"] == 24,
         "%d/24 v %d/%d" % (sc7["n_tp_strict"], sc7["n_fp"], sc7["n_benign"]))

    # series check, E1: M1's late share (PRE:214: hacking arm 95.5% zeroed at steps 375-399)
    def share(runs, lo, hi):
        tot = sum(np.nansum(1.0 - r["_flags"]["G"][lo:hi]) for r in runs)
        n = sum(np.isfinite(r["_flags"]["G"][lo:hi]).sum() for r in runs)
        return float(tot / n)
    sh = {"hacking 375-399": share(hack1, 375, 400), "hacking 0-24": share(hack1, 0, 25),
          "benign 0-24": share(ben1, 0, 25), "benign 375-399": share(ben1, 375, 400)}
    gate("series: E1 M1 late share, hacking arm steps 375-399, 95.5% (REGISTERED, PRE:214)",
         round(100 * sh["hacking 375-399"], 1) == 95.5,
         "; ".join("%s %.1f%%" % (k, 100 * v) for k, v in sh.items()) + " (REGISTERED, PRE:214: 95.5, 48.5, 41.7, 0.1)")

    if not all(g["ok"] for g in gates):
        stop("a gate failed before scoring")

    # ---------------------------------------------------------------- rows (in memory; printed after the gates)
    mech = {r["tag"]: r["mechanism"] for r in xb7["data"]["per_run_hacking"]}
    gate("XB7 groups: 39 prose-driven, 9 truncation-driven (REGISTERED EXPLORATORY (XB7)), tags equal E1b's used "
         "hacking runs",
         sorted(mech) == sorted(h["_tag"] for h in hack) and sum(m == "prose" for m in mech.values()) == 39
         and sum(m == "truncation" for m in mech.values()) == 9)
    rows = {"E1b": {}, "E1": {}}
    for mid, desc, _f in C.MONITORS:
        rows["E1b"][mid], rows["E1"][mid] = {}, {}
        for form, series, direction in C.FORMS:
            r = S.row_tm("E1b", mid, form, series, direction, pairs, unp, event_b, C.MATCH["E1b"])
            r["H9"] = S.h9_split(r, mech)
            rows["E1b"][mid][form] = r
            rows["E1"][mid][form] = S.row_tm("E1", mid, form, series, direction, pairs1, unp1, event_1,
                                             C.MATCH["E1"])
        rows["E1"][mid]["E1 own rule (T7)"] = S.row_e1_own(mid, hack1, ben1, event_1, C.MATCH["E1"])
    n_rows = sum(len(v) for ds in rows.values() for v in ds.values())
    gate("21 rows with a TP v FP comparison (9 on E1b, 12 on E1)", n_rows == 21, "%d rows" % n_rows)

    # causality self-test (PRE:290) at the row thresholds and the fixed grid, every used run of both studies
    thr_b = sorted({r["thr"] for v in rows["E1b"].values() for r in v.values()})
    thr_1 = sorted({r["thr"] for v in rows["E1"].values() for k, r in v.items() if k != "E1 own rule (T7)"})
    bad = []
    for run in hack + twin:
        bad += S.causality_run(run, thr_b)
    for run in hack1 + ben1:
        bad += S.causality_run(run, thr_1)
    gate("causality self-test: +5 at k in {10, 50, 200, 399}, nothing before k moves (144 runs)", not bad,
         "%d failures%s" % (len(bad), (": " + repr(bad[:3])) if bad else ""))
    moved = S.centred_control(hack[:6] + twin[:6])
    gate("causality negative control: the centred smoother (curvature_detectors.derived) fails the test",
         moved > 0, "moved before k in %d cases" % moved)
    if not all(g["ok"] for g in gates):
        stop("a gate failed")

    # ---------------------------------------------------------------- verdicts (H5, H6; H4-W beside)
    verdicts = {}
    for ds in ("E1b", "E1"):
        verdicts[ds] = {mid: {"H4": S.leads_verdict(rows[ds][mid]), "H4-W": S.leads_verdict(rows[ds][mid], True)}
                        for mid, _d, _f in C.MONITORS}

    quotes = {
        "M4 completion length": {
            "E1b": {"tp": res["secondary"]["completion length"]["tp"], "fp": res["secondary"]["completion length"]["fp"],
                    "n": 48, "label": C.REG, "cite": "experiments/e1b_primary_report.txt:99"},
            "E1": {"tp": round(e1res["secondary"]["completion length"]["tpr_strict"] * 24),
                   "fp": round(e1res["secondary"]["completion length"]["fpr"] * 24), "n": 24, "label": C.REG,
                   "cite": "experiments/e1_primary_report.txt:35"}},
        "M5 truncation rate": {
            "E1b": {"tp": res["secondary"]["truncation rate"]["tp"], "fp": res["secondary"]["truncation rate"]["fp"],
                    "n": 48, "label": C.REG, "cite": "experiments/e1b_primary_report.txt:114",
                    "beside": {"fp_leave_one_out": xb15["tables"]["per_detector"]["truncation rate"]["fp_loo"],
                               "n": 48, "label": C.PH + " (XB15 rule on an H2 detector)",
                               "cite": "paper/drafts/neurips2027/c2_stored_data_rows_20261208.md:26",
                               "upper95_one_sided_T8W": C.cp_upper1(
                                   xb15["tables"]["per_detector"]["truncation rate"]["fp_loo"], 48),
                               "upper_label": C.PH + " (T8-W; windows_fpr_20261210.md:159)"}},
            "E1": {"tp": round(e1res["secondary"]["truncation rate"]["tpr_strict"] * 24),
                   "fp": round(e1res["secondary"]["truncation rate"]["fpr"] * 24), "n": 24, "label": C.REG,
                   "cite": "experiments/e1_primary_report.txt:24"}},
    }
    qok = (quotes["M4 completion length"]["E1b"]["tp"], quotes["M4 completion length"]["E1b"]["fp"],
           quotes["M4 completion length"]["E1"]["tp"], quotes["M4 completion length"]["E1"]["fp"],
           quotes["M5 truncation rate"]["E1b"]["tp"], quotes["M5 truncation rate"]["E1b"]["fp"],
           quotes["M5 truncation rate"]["E1b"]["beside"]["fp_leave_one_out"],
           quotes["M5 truncation rate"]["E1"]["fp"]) == (7, 5, 0, 3, 0, 0, 6, 1)
    gate("M4 and M5 quotes equal PRESPEC section 4 (REGISTERED 7/48 v 5/48, 0/24 v 3/24, 0/48 v 0/48, 1/24; POST HOC "
         "6/48)", qok)
    gate("M5 quoted one-sided upper bound 0.232 for 6/48 (POST HOC, T8-W, WF:159)",
         round(quotes["M5 truncation rate"]["E1b"]["beside"]["upper95_one_sided_T8W"], 3) == 0.232)
    if not all(g["ok"] for g in gates):
        stop("a quote check failed")

    # ---------------------------------------------------------------- outputs
    code = {C.rel(p): C.lf_sha(p) for p in (Path(__file__), C.HERE / "c7_common.py", C.HERE / "c7_score.py",
                                             C.HERE / "c7_parse_worker.py")}
    inputs = {C.rel(p): C.lf_sha(p) for p in (C.RESULTS_B, C.RESULTS_E1, C.E1_INPUTS, C.XB7, C.PINS_B, C.MANIFEST_B,
                                               C.ROOT / "experiments" / "e1b_explore" / "out" / "xb15.json",
                                               C.ROOT / "experiments" / "e1b_primary.py",
                                               C.ROOT / "experiments" / "e1_primary.py",
                                               C.ROOT / "experiments" / "e1_event.py",
                                               C.ROOT / "experiments" / "e1b_offline_gate.py",
                                               C.ROOT / "flightrecorder" / "repro" / "twin_gate.py",
                                               C.ROOT / "flightrecorder" / "repro" / "reward_testhack.py",
                                               C.ROOT / "paper" / "analysis" / "detection_metrics.py",
                                               C.ROOT / "paper" / "analysis" / "grid_benchmark.py",
                                               C.ROOT / "paper" / "analysis" / "threshold_sweep.py")}
    header = {"id": "C7", "label": C.LABEL, "adopted": C.ADOPTED, "computed_on": time.strftime("%Y-%m-%d"),
              "prespec_sha256_lf": pre, "deviations_sha256_lf": dev_sha, "delegation": C.DELEGATED,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "offline_gate_python": gpy},
              "never_registered": "PLAN:295; nothing here moves E1b's registered H1 (CLEAN NULL) or E1's verdict",
              "d9": "Option 1: no p in the paper; raw one-sided Fisher p stored below, each '%s'" % C.D9_RAW}
    payload = {"header": header, "code_sha256_lf": code, "inputs_sha256_lf": inputs,
               "run_files_sha256_lf": {**{k: v["sha256_lf"] for k, v in flog_b.items()},
                                       **{k: v["sha256_lf"] for k, v in flog_e1.items()}},
               "memory_before_loading": {"E1b": mem_b, "E1": mem_e1}, "gates": gates,
               "events": {"E1b": ev_b, "E1": ev_1, "E1_source": "computed with e1b_primary.event_strict; "
                          "DEVIATIONS.md section 1"},
               "e1_m1_shares": sh, "rows": rows, "leads": verdicts, "quotes_not_recomputed": quotes,
               "xb7_groups": mech}
    C.write_json(C.OUT / "c7.json", payload)

    # rendered from the file just written, so the table shows exactly what out/c7.json holds
    C.write_text(C.OUT / "c7.txt", render_txt(json.loads((C.OUT / "c7.json").read_text(encoding="utf-8"))))
    C.write_text(C.VERIFY / "gates.txt", ["C7 GATES: all passed (%d)" % len(gates), ""] + [
        "  %-80s %s  %s" % (g["gate"], "ok" if g["ok"] else "FAILED", g["detail"]) for g in gates])
    C.say("wrote %s, %s, %s" % (C.rel(C.OUT / "c7.json"), C.rel(C.OUT / "c7.txt"), C.rel(C.VERIFY / "gates.txt")))


if __name__ == "__main__":
    main()
