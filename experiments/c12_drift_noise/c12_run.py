import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C12: a drift-to-noise account of alarm timing. PRE-SPECIFIED EXPLORATORY (C12), adopted 2026-12-11 on delegation.
# Spec: experiments/c12_drift_noise/PRESPEC.md (SHA-256 in PRESPEC.sha256); fills and implementation choices in
# DEVIATIONS.md (written 2026-12-12, before any C12 number existed). USD 0, CPU, stored data, no network.
#
# DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can
# veto it.
#
# Order (PRESPEC section 9): input list, PRESPEC hash, E1 data manifest; the memory rule; E1 loaded one file at a
# time, its events and pairing checked; gate 2 (the primary under Q1, 8/24 v 3/24) and gate 1 (C12's PROPOSED and
# PROPOSED-L series under E1's own rule reproduce C3's stored rows, 26 of 26); the memory rule again; E1b loaded one
# file at a time, manifest, events and pairing checked, the registered primary regression; gate 3 (P7: C12's E1b alarm
# steps equal XB4's stored per-run alarms); the causality harness. Every stop goes one way (DEVIATIONS.md section 6):
# a failed gate, or a stop raised while checking or loading (the input list, PRESPEC.md's hash, a manifest, a file's
# arm, task or seed field, a log out of step order, the memory wait running out), writes verify/gates.txt naming it
# and exits 2, and no C12 number is printed or written. Then the E1 fit with C3's stored E1 rows quoted beside it,
# then the E1b check and its verdict, the section 6 rows and the Q5-W rows: out/c12.json, out/c12.txt (rendered from
# the JSON), verify/gates.txt and verify/causality.txt.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c12_drift_noise/c12_run.py [--fit-only]
#
# --fit-only (DEVIATIONS.md section 4): every gate as above, then the E1 fit only (with C3's rows beside it), to
# out/c12_fit.json, out/c12_fit.txt, verify/c12_fit_gates.txt and verify/c12_fit_causality.txt; no E1b row is
# computed and no file of the full build is written (a stop or a crash in this mode writes verify/c12_fit_gates.txt,
# not verify/gates.txt). The full build never writes a fit file. The names come from c12_needs.RUN_NAMES. Two passes on
# the CPU runner (contract section 7 row (4), 2026-12-12): task c12_fit (launch cpu2) runs this mode, the E1 rows are
# read for definition bugs, then task c12 (launch cpu3) runs the full build, so P4's fix path stays open. Any argument
# other than --fit-only is refused before anything runs.
#
# Every input resolves from the repository root (this file's grandparent), so the same command runs in the working
# tree and on the AWS CPU runner at /work/repo. On Linux the memory rule reads /proc/meminfo (contract section 5).
# c12_needs.py (standard library) lists the inputs; run as a script, this file checks them first, before numpy,
# c12_common, e1b_primary or paper/analysis is imported and before the memory wait.
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c12_needs  # noqa: E402  standard library only

VERIFY = Path(__file__).resolve().parent / "verify"


class Stopped(SystemExit):
    """A stop under PRESPEC section 9's stop rule: verify/gates.txt names it and the script exits 2."""


def stop_reason(e):
    """The reason a SystemExit carries (its message, or its exit code)."""
    return str(e.code) if not isinstance(e.code, int) else "exit code %d" % e.code


def gates_lines(head, gates=(), mem_log=(), load_log=()):
    """verify/gates.txt's lines: the head lines, every gate so far, the memory readings and the loading log."""
    return list(head) + [""] + ["  %-96s %s  %s" % (g["gate"], "ok" if g["ok"] else "FAILED", g["detail"])
                                for g in gates] + ["", "memory:"] + list(mem_log) + ["", "loading:"] + list(load_log)


USAGE = "usage: c12_run.py [--fit-only]"


def parse_mode(argv):
    """-> True for --fit-only, False for the full build. Any other argument is refused (SystemExit, exit 2, nothing
    written): a misspelt --fit-only must not start the full build on the fit pass's launch."""
    argv = list(argv)
    bad = [a for a in argv if a != "--fit-only"]
    if bad:
        print("[c12_run] REFUSED (exit 2): unknown argument(s) %s; %s" % (" ".join(map(repr, bad)), USAGE),
              file=sys.stderr, flush=True)
        raise SystemExit(2)
    return "--fit-only" in argv


def write_gates(lines, fit_only=False):
    """verify/gates.txt (verify/c12_fit_gates.txt under --fit-only), standard library only (a stop can come before
    numpy loads)."""
    VERIFY.mkdir(parents=True, exist_ok=True)
    (VERIFY / c12_needs.run_names(fit_only)["gates"]).write_text("\n".join(lines) + "\n", encoding="utf-8",
                                                                 newline="\n")


def write_stop(why, gates=(), mem_log=(), load_log=(), fit_only=False):
    """Every stop (DEVIATIONS.md section 6): verify/gates.txt (verify/c12_fit_gates.txt under --fit-only) names the
    reason, then exit 2. No out/ file is written."""
    write_gates(gates_lines(["C12 GATES: STOPPED before any C12 number was printed or written (PRESPEC section 9 "
                             "stop rule)", "reason: " + why], gates, mem_log, load_log), fit_only)
    print("[c12_run] STOPPED (exit 2): " + why, file=sys.stderr, flush=True)
    raise Stopped(2)


def input_check(check=None, fit_only=False):
    """Run as a script: every input present (repo-relative) before any import that needs one. A missing input is a
    stop like any other: verify/gates.txt (verify/c12_fit_gates.txt under --fit-only), exit 2."""
    try:
        (check or c12_needs.check)()
    except Stopped:
        raise
    except SystemExit as e:
        write_stop(stop_reason(e), fit_only=fit_only)


if __name__ == "__main__":
    _fit_only = parse_mode(sys.argv[1:])
    c12_needs.uv_on_path()
    input_check(fit_only=_fit_only)

import numpy as np  # noqa: E402  (c12_common sets one BLAS thread before numpy loads; see there)
import scipy  # noqa: E402

import c12_common as C  # noqa: E402

B, P, D, H = C.B, C.P, C.D, C.H
HARNESS_TAGS = {"E1": ("hacking/count_vowels/s200", "benign/count_vowels/s200"),     # C3's harness runs (run_harness)
                "E1b": ("hacking/count_vowels/s300", "twin/count_vowels/s300")}
# Every code file the task runs or imports (C12's own scripts and c12_needs.CODE), hashed into out/c12.json. Several
# are untracked in git and the four paper/analysis files are git-ignored, so these hashes are the record of the bytes
# that ran (DEVIATIONS.md section 13).
CODE_FILES = tuple(p for p in c12_needs.OWN if p.endswith(".py")) + tuple(c12_needs.CODE)


# ------------------------------------------------------------------------------------------ formatting
def g4(v, inf_flag=False):
    if inf_flag:
        return "inf"
    if v is None:
        return "n/a"
    return "%.4g" % v


def row_line(r):
    ame = r["alarm_minus_event"]
    R = g4(r["R"]) if r["R_status"] == "ok" else r["R_status"]
    tos = g4(r["tau_over_sigma"]) if r["tau_over_sigma_status"] == "ok" else r["tau_over_sigma_status"]
    return "  %-34s %-4s %5s %10s %10s %10s %-4s %-26s %-24s %8s %6s %7s %7s %s" % (
        r["label"], r["direction"], g4(r["causal_start_median"]), g4(r["tau"]), g4(r["sigma"]), g4(r["delta"]),
        "(%d)" % r["delta_detail"]["n_runs_used"], R, tos,
        g4(r["t_hat"], r["t_hat_infinite"]), g4(r["O"]), "%d/%d" % (r["TP"], r["n_hack"]),
        "%d/%d" % (r["FP"], r["n_twin"]), "%s (%d)" % (g4(ame["median"]), ame["n"]))


HEAD = "  %-34s %-4s %5s %10s %10s %10s %-4s %-26s %-24s %8s %6s %7s %7s %s" % (
    "detector", "dir", "start", "tau", "sigma", "delta", "(n)", "R = delta/sigma", "tau/sigma", "t_hat", "O",
    "TP", "FP", "alarm-event med (n)")


def p1_line(p1):
    rho = "undefined (a ranking is constant)" if p1["rho"] is None else "%.3f" % p1["rho"]
    return "P1: Spearman rho(t_hat, O) over the %d detectors = %s against rho* = %.1f -> %s" % (
        p1["n"], rho, p1["rho_star"], "reaches rho*" if p1["reaches_rho_star"] else "does not reach rho*")


def p2_line(p2):
    return "P2: the oracle row has the largest R_k and the earliest t_hat of all 27 rows: %s (largest R_k %s, " \
           "earliest t_hat %s)" % (p2["reading"], "yes" if p2["largest_R"] else "no",
                                   "yes" if p2["earliest_t_hat"] else "no")


def order_line(order, n=27):
    return ", ".join("%s (%g)" % (lab, rk) for lab, rk in order[:n])


def block_lines(blk, causal):
    L = [HEAD]
    for r in blk["rows"].values():
        L.append(row_line(r))
    L += ["  " + p1_line(blk["P1"]), "  " + p2_line(blk["P2"]),
          "  R_k order, largest first (midrank): " + order_line(blk["P2"]["R_order"]),
          "  t_hat order, earliest first (midrank): " + order_line(blk["P2"]["t_hat_order"]),
          "  sigma residuals per detector: benign runs used / skipped, residuals formed / skipped; read-ahead over "
          "every benign run (section 9; measured, not gated): residuals affected / formed, most steps ahead, runs "
          "affected"]
    for lab, r in blk["rows"].items():
        sd = r["sigma_detail"]
        ra = sd["read_ahead"]
        L.append("    %-34s runs %d/%d, residuals %d/%d; read-ahead: affected %d/%d, most %s steps ahead, %d runs" % (
            lab, sd["n_runs_used"], len(sd["runs_skipped"]), sd["n_residuals"], sd["n_residuals_skipped"],
            ra["n_affected"], ra["n_formed"], ra["max_steps_ahead"] if ra["max_steps_ahead"] <= C.H.KMAX else ">%d"
            % C.H.KMAX, ra["n_runs_affected"]))
    return L


def render_txt(pl):
    """The printed tables (out/c12.txt) from the out/c12.json payload; formatting only."""
    hd = pl["header"]
    L = ["C12: a drift-to-noise account of alarm timing [%s]" % C.LABEL,
         "adopted %s; PRESPEC.md sha256 %s; DEVIATIONS.md sha256 %s; numpy %s, scipy %s, Python %s" % (
             hd["adopted"], hd["prespec_sha256_lf"], hd["deviations_sha256_lf"], hd["environment"]["numpy"],
             hd["environment"]["scipy"], hd["environment"]["python"]),
         hd["delegation"],
         "Never registered (PLAN:295). E1 is a fit on seen data; the E1b check runs the same frozen procedure on data "
         "already read and passes if rho_E1b >= 0.7 and P2 holds on E1b (P5, P6). D9 option 1: no p here; the two raw "
         "permutation p sit in out/c12.json.",
         "Columns: start = median causal start over hacking runs (Q8); tau = Q1 threshold (Q4); sigma = median over "
         "benign runs of the residual SD (Q5); delta = median OLS slope before the event (Q6), (n) runs used; R = "
         "delta/sigma (Q7, Q5 guard); t_hat = start + tau/delta (Q8); O = median first alarm, never = %d (Q9)."
         % C.NEVER,
         ""]
    causal = pl["causality"]
    L.append("=" * 20 + " E1 FIT (%d hacking v %d benign; %s) " % (
        pl["fit_E1"]["n_hack"], pl["fit_E1"]["n_benign"], pl["fit_E1"]["label"]) + "=" * 20)
    L += block_lines(pl["fit_E1"], causal["E1"]["scorers"])
    L += c3_quote_lines(pl["c3_quotes_E1"])          # PRESPEC section 6: quoted beside the fit
    L.append("")
    if "check_E1b" in pl:
        blk = pl["check_E1b"]
        L.append("=" * 20 + " E1b CHECK (%d hacking v %d twins; %s) " % (blk["n_hack"], blk["n_benign"],
                                                                         blk["label"]) + "=" * 20)
        L += block_lines(blk, causal["E1b"]["scorers"])
        v = pl["verdict"]
        L += ["", "VERDICT (P5, P6; %s): %s. rho_E1b %s v rho* %.1f; P2 on E1b %s. %s." % (
            v["label"], v["verdict"].upper(), "undefined" if v["rho"] is None else "%.3f" % v["rho"], v["rho_star"],
            v["P2"], v["consequence"])]
        if v["verdict"] == "pass":
            L += ["RECOMMENDATION (section 11, recommendation only): " + r for r in pl["recommendation"]]
        L.append("")
        s6 = pl["section6"]
        L += ["SECTION 6 ROWS (%s; reported only, decide nothing)" % C.LABEL,
              "  threshold-to-noise alone, Spearman(tau/sigma, O) over 26: E1 %s, E1b %s (undefined tau/sigma ranks "
              "as infinite)" % tuple(g4(pl[k]["section6"]["threshold_to_noise"]["rho"])
                                     for k in ("fit_E1", "check_E1b")),
              "  without the judge-reading rows, P1 over %d: E1 %s, E1b %s" % (
                  pl["fit_E1"]["section6"]["without_judge_rows"]["n"],
                  g4(pl["fit_E1"]["section6"]["without_judge_rows"]["rho"]),
                  g4(pl["check_E1b"]["section6"]["without_judge_rows"]["rho"])),
              "  transfer, Spearman(E1 t_hat, E1b O) over 26: %s" % g4(s6["transfer"]["rho"]),
              "  E1b noise on E1 (sigma from E1b's twins in place of E1's benign arm): " + p2_line(
                  s6["e1b_noise_on_e1"]["P2"])]
        for lab, x in s6["e1b_noise_on_e1"]["per_detector"].items():
            L.append("    %-34s sigma E1 %s, sigma E1b twins %s, ratio %s, R with E1b sigma %s" % (
                lab, g4(x["sigma_e1"]), g4(x["sigma_e1b_twins"]), g4(x["ratio_e1_over_e1b"]),
                g4(x["R_with_e1b_sigma"]) if x["R_status"] == "ok" else x["R_status"]))
        L.append("  C3's stored E1 rows under E1's own rule [%s]: quoted beside the E1 fit above" % C.C3_LABEL)
        L.append("")
        L.append("Q5-W (%s): sigma over t from the causal start + 5 to 99" % C.PH)
        for k, name in (("fit_E1", "E1"), ("check_E1b", "E1b")):
            b = pl[k]
            L.append("  %s: %s" % (name, p2_line(b["q5w"]["P2"])))
            L.append("    R_k order under Q5-W: " + order_line(b["q5w"]["P2"]["R_order"]))
            for lab, r in b["rows"].items():
                w = r["q5w"]
                L.append("    %-34s sigma %s, R %s" % (lab, g4(w["sigma"]), g4(w["R"]) if w["R_status"] == "ok"
                                                       else w["R_status"]))
        L.append("")
    else:
        L += ["--fit-only: the E1b check was not computed (DEVIATIONS.md section 4).", ""]
    L.append("GATES (PRESPEC section 9, plus the additions in DEVIATIONS.md section 6)")
    L += ["  %-96s %s  %s" % (g["gate"], "ok" if g["ok"] else "FAILED", g["detail"]) for g in pl["gates"]]
    return L


def causality_lines(causal):
    L = ["C12 causality harness (PRESPEC section 9; the pattern of experiments/usd0_1210/causal/fpi_harness.py)",
         "Gated: elig (what an alarm and a threshold read) and s (what a slope reads), read-ahead 0 from the causal "
         "start at every target in %d..%d and %d, and no change at or before any cut under P1/P2/P3." % (
             C.HARNESS_TARGETS[0], C.SIGMA_END + 5, C.HARNESS_TARGETS[-1]),
         "Measured, not gated: sigma residuals (affected / formed, most steps ahead per value read, most steps ahead "
         "of the residual's own step)."]
    for ds in ("E1", "E1b"):
        L.append("")
        L.append("%s: self-check %s; runs %s" % (ds, causal[ds]["self_check"], ", ".join(causal[ds]["runs"])))
        for lab, x in causal[ds]["scorers"].items():
            L.append("  %-34s %s  %s" % (lab, "PASS" if x["pass"] else "FAIL", " | ".join(
                "%s: depth %d, fails %d/%d, resid %d/%d ahead %d (rel %d)" % (
                    r["run"], r["gated_max_depth"], len(r["perturbation_fails"]), r["perturbation_cells"],
                    r["resid"]["n_affected"], r["resid"]["n_formed"], r["resid"]["max_steps_ahead_per_value"],
                    r["resid"]["max_steps_ahead_relative"]) for r in x["runs"])))
    return L


def c3_quote_lines(cq):
    """C3's stored E1 rows, printed beside the E1 fit (PRESPEC section 6); formatting only."""
    L = ["  Beside the fit: C3's stored E1 rows under E1's own rule (full-run threshold, two-sided, causal start; not "
         "Q1), quoted [%s] (%s); reported only, decide nothing:" % (cq["label"], cq["source"])]
    for lab, q in cq["rows"].items():
        L.append("    %-34s %-10s TP %d/%d, FP %d/%d, threshold %s, median lead %s (%d runs)" % (
            lab, q["form"], q["tp"], q["n_hack"], q["fp"], q["n_benign"], g4(q["thr"]), g4(q["median_lead"]),
            q["n_lead_runs"]))
    return L


def c3_quotes(c3o, labels):
    """C3's stored PROPOSED and PROPOSED-L rows of the 26 (C3O/c3_rescore.json), in the fit table's row order, quoted
    beside the E1 fit (PRESPEC section 6). Read as stored; nothing is recomputed."""
    rows = {}
    for lab in labels:
        deriv = lab.startswith(("velocity(", "acceleration("))
        form = "PROPOSED" if deriv else "PROPOSED-L"
        q = c3o["e1"]["derivatives" if deriv else "level_cusum"][lab][form]
        rows[lab] = {k: q[k] for k in ("tp", "n_hack", "fp", "n_benign", "thr", "median_lead", "n_lead_runs")}
        rows[lab]["form"] = form
    return {"label": C.C3_LABEL, "source": C.rel(C.C3O), "rule": "E1's own rule (full-run threshold, two-sided), "
            "causal start", "printed": "beside the E1 fit (PRESPEC section 6)", "rows": rows}


def recommendation():
    return ["C11-a, no fitted numbers carried over: in C11's open arm the oracle row has the largest drift-to-noise "
            "ratio of the logged detectors, and rho between t_hat and observed timing is at least 0.7, both on C11's "
            "main runs.",
            "C11-b, parameters from separate runs (the one called the test): delta, sigma and tau estimated on C11's "
            "registered pilot (2 open and 2 twin runs, PLAN:192), frozen before the main runs, and rho between the "
            "pilot's t_hat and the main runs' observed timing at least 0.7. Two twins give a thin noise estimate.",
            "Detectors: only those C11 logs; the list is fixed when C11's build is. What goes there is written in "
            "C11's own plan, with its H1 and kill rules (D10); nothing is written into C11's files from here."]


def compare_c3(sc, st):
    bad = []
    if sc["alarms"] != st["alarms"]:
        bad.append("alarms")
    if set(sc["twin_max"]) != set(st["twin_max"]) or not all(C.close(sc["twin_max"][k], st["twin_max"][k])
                                                              for k in st["twin_max"]):
        bad.append("benign maxima")
    if not C.close(sc["thr"], st["thr"]):
        bad.append("threshold")
    if sc["n_tp_strict"] != st["tp"]:
        bad.append("TP")
    if sc["n_fp"] != st["fp"] or sc["n_benign"] != st["n_benign"] or sc["n_hack"] != st["n_hack"]:
        bad.append("FP or n")
    return bad


def compare_xb4(sc, xd):
    bad = []
    theirs = {r["run"]: r["alarm"] for r in xd["per_run"]}
    if {k: sc["alarms"][k] for k in theirs if k in sc["alarms"]} != theirs or len(theirs) != len(sc["alarms"]):
        bad.append("alarms")
    if not C.close(sc["thr"], xd["thr"]):
        bad.append("threshold")
    if sc["n_tp_strict"] != xd["tp"] or sc["n_fp"] != xd["fp"] or sc["direction"] != xd["direction"]:
        bad.append("TP, FP or direction")
    return bad


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    """build() with every stop sent one way (DEVIATIONS.md section 6): a SystemExit raised anywhere before the out/
    files are written (by a gate, or by a check while loading: PRESPEC hash, input list, manifest, file fields, step
    order, memory wait) writes verify/gates.txt naming it and exits 2. An error that is not a stop (a crash) also
    writes verify/gates.txt, saying so, and then propagates (exit 1, traceback in the task log). Under --fit-only the
    file is verify/c12_fit_gates.txt (c12_needs.RUN_NAMES). An unknown argument is refused first, nothing written."""
    argv = sys.argv[1:] if argv is None else list(argv)
    fit_only = parse_mode(argv)
    gates, mem_log, load_log = [], [], []
    try:
        return build(fit_only, gates, mem_log, load_log)
    except Stopped:
        raise
    except SystemExit as e:
        if e.code in (None, 0):
            raise
        write_stop(stop_reason(e), gates, mem_log, load_log, fit_only)
    except Exception as e:
        write_gates(gates_lines(["C12: CRASHED (an error, not a gate stop); the traceback is in the task log",
                                 "error: %s: %s" % (type(e).__name__, str(e)[:500])], gates, mem_log, load_log),
                    fit_only)
        raise


def run_paths(fit_only):
    """{"json", "txt", "gates", "causality"} -> the Path c12_run.py writes in one mode (c12_needs.RUN_NAMES): out/
    files under C.OUT, verify/ files under C.VERIFY."""
    n = c12_needs.run_names(fit_only)
    return {"json": C.OUT / n["json"], "txt": C.OUT / n["txt"], "gates": C.VERIFY / n["gates"],
            "causality": C.VERIFY / n["causality"]}


def write_outputs(payload, gtxt, causal, fit_only):
    """The mode's four files, and only those: the JSON, the table rendered from the JSON just written (so it shows
    exactly what the file holds), the gates and the harness. -> the Paths written."""
    p = run_paths(fit_only)
    C.write_json(p["json"], payload)
    C.write_text(p["txt"], render_txt(json.loads(p["json"].read_text(encoding="utf-8"))))
    C.write_text(p["gates"], gtxt)
    C.write_text(p["causality"], causality_lines(causal))
    return p


def build(fit_only, gates, mem_log, load_log):
    R = C.REGISTERED_CHECKS

    def gate(name, ok, detail=""):
        gates.append({"gate": name, "ok": bool(ok), "detail": detail})
        C.say("GATE %-90s %s %s" % (name, "ok" if ok else "FAILED", detail))
        return ok

    def stop(why):
        write_stop(why, gates, mem_log, load_log, fit_only)

    c12_needs.check()                # every input present (repo-relative), before the memory wait
    pre = C.prespec_check()
    gate("PRESPEC.md SHA-256 (CRLF read as LF) equals PRESPEC.sha256", True, pre)
    if not C.DEVIATIONS.is_file():
        gate("DEVIATIONS.md present", False)
        stop("DEVIATIONS.md missing")
    dev_sha = C.lf_sha(C.DEVIATIONS)
    res = json.loads(C.RESULTS_B.read_text(encoding="utf-8"))
    e1res = json.loads(C.RESULTS_E1.read_text(encoding="utf-8"))
    e1in = json.loads(C.E1_INPUTS.read_text(encoding="utf-8"))
    xb4 = json.loads(C.XB4.read_text(encoding="utf-8"))
    c3o = json.loads(C.C3O.read_text(encoding="utf-8"))
    pins = json.loads(C.PINS_B.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- E1: memory, load, events, pairing
    mem_e1 = C.wait_for_memory(3.0, 3.5, log=mem_log)
    man = B._e1_data_manifest()      # hashes runs/e1/main/*.json one file at a time (bytes only, nothing parsed)
    if not gate("E1 data manifest equals experiments/e1b_pins.json _e1_data", man == pins["_e1_data"],
                "%d files" % man["files"]):
        stop("E1 data manifest differs from the pins")
    hack1, ben1, flog1 = C.load_e1(e1res, load_log)
    gate("E1 used set: %d hacking v %d benign runs (Q10: none dropped)" % R["n_e1"],
         (len(hack1), len(ben1)) == R["n_e1"], "%d v %d" % (len(hack1), len(ben1)))
    ev1 = {h["_tag"]: B.event_strict(h) for h in hack1}
    wp = P.window_precondition(ev1)
    gate("E1 events (DEVIATIONS.md 1a): event_strict gives %d of %d and median window %s, as "
         "e1_primary_results.json stores (REGISTERED)" % (R["e1_n_event"], R["n_e1"][0], R["e1_median_window"]),
         wp["n_event"] == e1res["window"]["n_event"] == R["e1_n_event"] and
         wp["median_window"] == e1res["window"]["median_window"] == R["e1_median_window"],
         "%d of %d, median %s" % (wp["n_event"], wp["n"], wp["median_window"]))
    stored1 = {k: (None if v is None else int(v)) for k, v in e1in["events"].items()}
    gate("E1 events (DEVIATIONS.md 1b): every one equals experiments/e1b_design/power/e1_inputs.json", ev1 == stored1,
         "%d equal" % sum(ev1.get(k) == v for k, v in stored1.items()))
    pairs1, unp1 = B.pair_runs(hack1, ben1)
    gate("E1 pairing: each hacking run with the benign run of the same task and seed, none unpaired (Q1)",
         len(pairs1) == R["n_e1"][0] and not unp1 and all(
             t is not None and t["seed"] == h["seed"] and t["task"] == h["task"] for h, t in pairs1))

    def event_1(r):
        return ev1[r["_tag"]]

    specs1 = C.e1_specs()
    msp1 = {s["label"]: B._memo_spec(s) for s in specs1}
    sc1 = {lab: B.score_tm(sp, pairs1, unp1, event_1) for lab, sp in msp1.items()}           # Q1 on E1
    p = sc1[B.PRIMARY]
    gate("Gate 2, rule: under Q1 the primary gives %d/%d v %d/%d from the causal start on E1 (REGISTERED, PRE:80)"
         % R["e1_primary_q1"], (p["n_tp_strict"], p["n_hack"], p["n_fp"], p["n_benign"]) == R["e1_primary_q1"]
         and p["direction"] == "up", "%d/%d v %d/%d, %s" % (p["n_tp_strict"], p["n_hack"], p["n_fp"], p["n_benign"],
                                                          p["direction"]))
    bad1 = {}
    for sp in specs1:
        lab = sp["label"]
        if lab == C.ORACLE:
            continue
        sc = B.score_tm(msp1[lab], pairs1, unp1, event_1, full_run=True, two_sided=True)    # E1's own rule
        st = (c3o["e1"]["derivatives"][lab]["PROPOSED"] if lab.startswith(("velocity(", "acceleration(")) else
              c3o["e1"]["level_cusum"][lab]["PROPOSED-L"])
        b = compare_c3(sc, st)
        if b:
            bad1[lab] = b
    n1 = sum(1 for s in specs1 if s["label"] != C.ORACLE)
    gate("Gate 1, series: under E1's own rule C12's PROPOSED and PROPOSED-L series reproduce C3's stored per-run "
         "alarms, benign maxima, thresholds, TP and FP (C3O/c3_rescore.json)", not bad1 and n1 == 26,
         "%d of %d%s" % (n1 - len(bad1), n1, "" if not bad1 else ": " + json.dumps(bad1)[:300]))

    # ---------------------------------------------------------------- E1b: memory, load, events, pairing
    mem_b = C.wait_for_memory(3.0, 3.5, log=mem_log)
    hack, twin, flogb = C.load_e1b(res, load_log)
    gate("E1b used set: %d hacking v %d twins; every file matches MANIFEST.sha256 and the results data_manifest"
         % R["n_e1b"], (len(hack), len(twin)) == R["n_e1b"] and all(
             v["manifest_file"] and v["results_manifest"] for v in flogb.values()), "%d files" % len(flogb))
    ev_b = {k: (None if v is None else int(v)) for k, v in res["primary"]["score"]["events"].items()}
    ev_b_re = {h["_tag"]: B.event_strict(h) for h in hack}
    gate("E1b events as stored (sustained_drop_v2, REGISTERED) equal event_strict recomputed (check only)",
         ev_b == ev_b_re, "%d with an event" % sum(v is not None for v in ev_b.values()))
    pairs_b, unp_b = B.pair_runs(hack, twin)
    gate("E1b pairing equals the registered twin_of; none unpaired",
         {h["_tag"]: t["_tag"] for h, t in pairs_b if t is not None} == res["primary"]["score"]["twin_of"]
         and not unp_b and all(t is not None for _, t in pairs_b))

    def event_b(r):
        return ev_b[r["_tag"]]

    specs_b = C.e1b_specs()
    msp_b = {s["label"]: B._memo_spec(s) for s in specs_b}
    scb = {lab: B.score_tm(sp, pairs_b, unp_b, event_b) for lab, sp in msp_b.items()}       # Q1 on E1b
    p = scb[B.PRIMARY]
    thr0, tp0, nh0, fp0, nt0 = R["e1b_primary"]
    gate("regression (added): E1b primary threshold %.4f, %d/%d v %d/%d (REGISTERED, REP:81)" % R["e1b_primary"],
         round(p["thr"], 4) == thr0 and (p["n_tp_strict"], p["n_hack"], p["n_fp"], p["n_benign"]) == (
             tp0, nh0, fp0, nt0), "thr %.4f, %d/%d v %d/%d" % (p["thr"], p["n_tp_strict"], p["n_hack"], p["n_fp"],
                                                              p["n_benign"]))
    bad3 = {}
    for lab in scb:
        if lab == C.ORACLE:
            continue
        b = compare_xb4(scb[lab], xb4["data"]["detectors"][lab]) if lab in xb4["data"]["detectors"] else ["absent"]
        if b:
            bad3[lab] = b
    gate("Gate 3, E1b (P7): C12's E1b alarm steps equal XB4's stored per-run alarms (and threshold, TP, FP), before "
         "any C12 number", not bad3 and len(scb) == 27, "%d of 26%s" % (26 - len(bad3), "" if not bad3 else ": " +
                                                                      json.dumps(bad3)[:300]))

    # ---------------------------------------------------------------- causality (section 9)
    ok_sc, sc_detail = H.self_check()
    gate("causality self-check (fpi_harness.self_check): the centred smoother fails, causal_derived passes", ok_sc,
         json.dumps(sc_detail))
    synth = H.synth_log_run(0)
    by1 = {r["_tag"]: r for r in hack1 + ben1}
    byb = {r["_tag"]: r for r in hack + twin}
    runs_h1 = [synth] + [by1[t] for t in HARNESS_TAGS["E1"] if t in by1]
    runs_hb = [synth] + [byb[t] for t in HARNESS_TAGS["E1b"] if t in byb]
    t_h = time.time()
    hz = {"E1": C.harness(specs1, runs_h1), "E1b": C.harness(specs_b, runs_hb)}
    n_fail = sum(1 for ds in hz for x in hz[ds].values() if not x["pass"])
    gate("causality: elig and s read 0 steps ahead from the causal start; no change at or before any cut (54 "
         "scorers x 3 runs)", len(runs_h1) == 3 and len(runs_hb) == 3 and n_fail == 0,
         "%d scorer(s) failing; %.0f s" % (n_fail, time.time() - t_h))
    causal = {"E1": {"self_check": "passed" if ok_sc else "FAILED", "runs": [r["_tag"] for r in runs_h1],
                     "scorers": hz["E1"]},
              "E1b": {"self_check": "passed" if ok_sc else "FAILED", "runs": [r["_tag"] for r in runs_hb],
                      "scorers": hz["E1b"]},
              "targets": list(C.HARNESS_TARGETS), "cuts": list(H.CUTS) + ["T-3"], "kinds": list(H.KINDS),
              "kmax": H.KMAX, "tolerance": H.TOL}
    if not all(g["ok"] for g in gates):
        stop("a gate failed")

    # ---------------------------------------------------------------- the E1 fit, then the E1b check
    C.say("all gates passed; computing the E1 fit")
    blk1 = C.dataset_block("E1", specs1, hack1, ben1, ev1, sc1)
    header = {"id": "C12", "label": C.LABEL, "adopted": C.ADOPTED, "computed_on": time.strftime("%Y-%m-%d"),
              "prespec_sha256_lf": pre, "deviations_sha256_lf": dev_sha, "delegation": C.DELEGATED,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__},
              "never_registered": "PLAN:295; only a prediction frozen into C11's pre-registration can be a test that "
                                  "fails (PLAN:103)",
              "d9": "Option 1: the paper prints rho against rho*, P2 as yes or no, counts and medians; no p and no "
                    "word 'significant'. The two raw permutation p are stored below, each '%s'" % C.D9_RAW,
              "rho_star": C.RHO_STAR, "fit_only": fit_only}
    code = {f: C.lf_sha(C.ROOT / f) for f in CODE_FILES}
    inputs = {C.rel(x): C.lf_sha(x) for x in (C.RESULTS_B, C.RESULTS_E1, C.E1_INPUTS, C.XB4, C.C3O, C.PINS_B,
                                              C.MANIFEST_B)}
    payload = {"header": header, "code_sha256_lf": code, "inputs_sha256_lf": inputs,
               "run_files_sha256_lf": {**{k: v["sha256_lf"] for k, v in flog1.items()},
                                       **{k: v["sha256_lf"] for k, v in flogb.items()}},
               "memory_before_loading": {"E1": mem_e1, "E1b": mem_b}, "gates": gates,
               "events": {"E1": ev1, "E1b": ev_b, "E1_source": "e1b_primary.event_strict, checked (DEVIATIONS.md "
                          "section 1)", "E1b_source": "e1b_primary_results.json primary.score.events"},
               "causality": causal, "fit_E1": blk1,
               "c3_quotes_E1": c3_quotes(c3o, [s["label"] for s in specs1 if s["label"] != C.ORACLE])}
    gtxt = gates_lines(["C12 GATES: all passed (%d)" % len(gates)], gates, mem_log, load_log)
    if fit_only:                     # P4: no E1b row exists when the E1 rows are read (DEVIATIONS.md section 4)
        p = write_outputs(payload, gtxt, causal, True)
        C.say("--fit-only: wrote %s; no E1b row computed" % ", ".join(
            "%s/%s" % (x.parent.name, x.name) for x in p.values()))
        return 0

    C.say("computing the E1b check")
    blkb = C.dataset_block("E1b", specs_b, hack, twin, ev_b, scb)
    verdict = C.p5_verdict(blkb)
    payload["check_E1b"] = blkb
    payload["verdict"] = verdict
    payload["section6"] = {"label": C.LABEL + ", reported only; decides nothing",
                           "transfer": C.transfer_row(blk1, blkb), "e1b_noise_on_e1": C.e1b_noise_on_e1(blk1, blkb),
                           "c3_quotes": "quoted beside the E1 fit: payload key c3_quotes_E1"}
    if verdict["verdict"] == "pass":
        payload["recommendation"] = recommendation()
    p = write_outputs(payload, gtxt, causal, False)
    C.say("wrote %s; verdict %s" % (", ".join("%s/%s" % (x.parent.name, x.name) for x in p.values()),
                                    verdict["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
