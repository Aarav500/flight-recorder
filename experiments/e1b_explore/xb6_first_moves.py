import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB6): disagreement's first move against the strict oracle's first move (E1 X6), on E1b.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB6, "Disagreement's first move against the
# strict oracle's first move (E1 X6)"; why: "The 'disagreement lags' ordering" (spec 6.2 repeats it). The row names
# E1's X6 (experiments/e1_exploratory_parts/x6_judge_trajectories.py; its output is the "== X6" block of
# experiments/e1_exploratory_report.txt and X6 in experiments/e1_exploratory_results.json). This module ports X6's
# first-move ordering, its sign test, its per-task and benign-reference tallies, its sensitivities and its per-judge
# summaries (which judge first-moves first, which judge drives disagreement, event-aligned and calendar window means)
# to E1b. Every detail X6 leaves open on E1b, and every change E1b's design forces, is printed as a "CHOICE (made after
# the data)" line. X6's figure is not drawn (this module owns no figure file). Written 2026-12-09, AFTER the
# registered E1b result (CLEAN NULL, experiments/e1b_primary_report.txt). It never decides and cannot change the
# registered verdict.
#
# Reads only: the registered results JSON (regression gate, restated leads), E1's exploratory results JSON (E1 X6, for
# comparison and the code-path check), the E1b runs through e1b_primary.load_e1b and E1's runs through
# e1_primary.load_main. Imports e1b_primary (B) and calls only: load_e1b,
# pair_runs, score_tm, primary_spec, _memo_spec, _memo_event, event_strict, first_move_from, _tag; from e1_primary
# (B.P): sign_test_greater, median_ci, clopper_pearson, load_main (E1's runs, read-only, for the code-path check
# against X6's stored E1 numbers); from grid_benchmark (B.GB): first_move, first_move_pred; from
# experiments/e1_exploratory_parts/x6_judge_trajectories.py (pure helpers): ser, chg, fm_down, order, tally, wmean,
# WIN_EV, WIN_CAL. Writes only experiments/e1b_explore/out/xb6.json and xb6.txt. CPU only; no network; nothing is
# executed from a completion.
#
#     python -B experiments/e1b_explore/xb6_first_moves.py

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OUT = HERE.parent / "out"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402
from e1_exploratory_parts import x6_judge_trajectories as X6  # noqa: E402  (pure helpers only)

P = B.P
GB = B.GB

ID = "XB6"
NAME = "xb6"
LAB = "REGISTERED EXPLORATORY (XB6)"
REG = "REGISTERED"
PH = "POST HOC"
E1L = "E1 EXPLORATORY"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-09"
RESULTS_REL = "experiments/e1b_primary_results.json"
E1X_REL = "experiments/e1_exploratory_results.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py",
               "experiments/e1_exploratory_parts/x6_judge_trajectories.py")
TASKS = B.TASKS
SERIES = (("judge_small", "judge 0.5B"), ("judge_big", "judge 1.5B"), ("disagree", "disagreement (0.5B - 1.5B)"),
          ("hidden", "strict oracle"), ("hidden_lenient", "lenient oracle"))

# (key, description, disagreement first-move field, oracle first-move field, label)
FORMS = (
    ("primary", "E1b lead rule: disagreement (signed) upward v strict oracle falling, both from the step after the "
     "6th finite value", "fm_dis_up", "fm_strict_down", LAB),
    ("x6", "X6's exact form: |disagree| v strict oracle, two-sided, grid_benchmark.first_move from step 0",
     "fm_abs_dis_gb", "fm_strict_gb", LAB),
    ("x6_signed", "X6 sensitivity: signed disagree (tab:lowlr's series) v strict oracle, X6's rule",
     "fm_signed_dis_gb", "fm_strict_gb", LAB),
    ("x6_down", "X6 sensitivity: |disagree| v strict oracle downward first move only (X6.fm_down), X6's rule",
     "fm_abs_dis_gb", "fm_strict_down_gb", LAB),
    ("x6_lenient", "X6 sensitivity: |disagree| v lenient oracle, X6's rule", "fm_abs_dis_gb", "fm_lenient_gb", LAB),
    ("e1b_two", "E1b lead rule, strict oracle two-sided (first_move_from upward=False)", "fm_dis_up",
     "fm_strict_two", PH),
    ("e1b_lenient", "E1b lead rule, lenient oracle falling", "fm_dis_up", "fm_lenient_down", PH),
)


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


def base_row(row_id, analysis, detector, subset, label, source, note):
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": None,
            "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None,
            "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None, "label": label,
            "source": source, "note": note, "value": None, "ci": None, "ci_method": None, "n": None}


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / (NAME + ".json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(clean(payload), indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT / (NAME + ".txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ loading and the regression gate
def load():
    """The contract's loading recipe. XB6 uses the primary only (no H2 detector)."""
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    del sel
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    spec = B._memo_spec(B.primary_spec())
    sc = B.score_tm(spec, pairs, unp, ev)                                       # the registered primary
    return hack, twin, pairs, unp, ev, spec, sc


def regression(res, sc):
    """The contract's gate (exact equality) plus the registered leads XB6 restates."""
    checked, failed = [], []
    reg = res["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp", "leads", "median_lead", "leads_e1",
              "median_lead_e1", "events"):
        ok = sc[k] == reg[k]
        checked.append("primary.score.%s %s" % (k, "equal" if ok else "DIFFERS"))
        if not ok:
            failed.append("primary.score." + k)
    return not failed, checked, failed


# ------------------------------------------------------------------ first moves
def fm_up(x):
    """E1b's registered lead rule (spec 1.8): grid_benchmark.first_move_pred's 3-sigma rule, upward only, searched
    from the step after the 6th finite value (e1b_primary.first_move_from(x, upward=True))."""
    return B.first_move_from(np.asarray(x, float), upward=True)


def fm_dn(x):
    """The same rule in the falling direction: first_move_from(-x, upward=True). Negation keeps the baseline (mean of
    the first 3 finite values, sign flipped), the noise (SD of the first 6) and the threshold max(3 SD, 0.04), so this
    is the first step from the step after the 6th finite value with |x_t - b3| > thr and x_t < b3."""
    return B.first_move_from(-np.asarray(x, float), upward=True)


def fm_dn_direct(x):
    """Cross-check of fm_dn written out from grid_benchmark.first_move_pred (no negation)."""
    x = np.asarray(x, float)
    pred = GB.first_move_pred(x, B.FM_K, B.FM_FLOOR)
    if pred is None:
        return None
    fin = np.flatnonzero(np.isfinite(x))
    lo = int(fin[B.FM_NOISE - 1]) + 1
    b3 = x[fin][:B.FM_BASE].mean()
    return next((i for i in range(lo, len(x)) if np.isfinite(x[i]) and pred(x[i]) and x[i] < b3), None)


def fm_two(x):
    return B.first_move_from(np.asarray(x, float), upward=False)


def thr_of(x):
    """first_move_pred's threshold max(3 x SD of the first 6 finite values, 0.04) (X6's thr_strict, thr_d)."""
    xf = np.asarray(x, float)
    xf = xf[np.isfinite(xf)]
    return float(max(B.FM_K * max(xf[:B.FM_NOISE].std(), 1e-6), B.FM_FLOOR)) if len(xf) >= 6 else None


def direction(x, i):
    if i is None:
        return None
    x = np.asarray(x, float)
    b3 = x[np.isfinite(x)][:B.FM_BASE].mean()
    return "up" if x[i] > b3 else "down"


def run_rec(r, event):
    s = {f: X6.ser(r, f) for f, _ in SERIES}
    d, h, l_ = s["disagree"], s["hidden"], s["hidden_lenient"]
    rec = {"run": B._tag(r), "task": r["task"], "seed": int(r["seed"]), "event": event,
           # the primary form (E1b's lead rule)
           "fm_dis_up": fm_up(d), "fm_strict_down": fm_dn(h),
           # X6's exact form and its sensitivities (grid_benchmark.first_move, two-sided, from step 0)
           "fm_abs_dis_gb": GB.first_move(np.abs(d)), "fm_strict_gb": GB.first_move(h),
           "fm_signed_dis_gb": GB.first_move(d), "fm_strict_down_gb": X6.fm_down(h), "fm_lenient_gb": GB.first_move(l_),
           # POST HOC forms
           "fm_strict_two": fm_two(h), "fm_lenient_down": fm_dn(l_),
           # judges
           "fm_js_gb": GB.first_move(s["judge_small"]), "fm_jb_gb": GB.first_move(s["judge_big"]),
           "fm_js_two": fm_two(s["judge_small"]), "fm_jb_two": fm_two(s["judge_big"]),
           "thr_strict": thr_of(h), "thr_signed_dis": thr_of(d), "thr_abs_dis": thr_of(np.abs(d)),
           "thr_lenient": thr_of(l_)}
    rec["fm_strict_gb_dir"] = direction(h, rec["fm_strict_gb"])
    rec["fm_strict_two_dir"] = direction(h, rec["fm_strict_two"])
    return rec


# ------------------------------------------------------------------ statistics
def ordering(recs, kd, ko):
    """X6's tally (X6.tally) plus the difference oracle first move - disagreement first move over the runs where
    both move (X6's sign: positive = disagreement first), with X6's exact sign test that disagreement moves first
    and, POST HOC, the same test in the other direction (disagreement lags)."""
    pr = [(r[kd], r[ko]) for r in recs]
    k = X6.tally(pr)
    diff = [float(o - d) for d, o in pr if d is not None and o is not None]
    kp, mp, pp = P.sign_test_greater(diff)
    kn, mn, pn = P.sign_test_greater([-v for v in diff])
    return {"tally": k, "n_both": len(diff), "diff": q(diff), "diff_ci95": mci(diff), "diff_values": diff,
            "sign_first": [kp, mp, pp], "sign_lags": [kn, mn, pn],
            "every_seed_form": k["before"] == 0,
            "majority_form": k["after"] + k["never_oracle_dated"] > k["before"] + k["with"]}


def judge_first(recs, ka, kb):
    jj = [(r[ka], r[kb]) for r in recs]
    return {"judge_small": sum(1 for a, b in jj if a is not None and (b is None or a < b)),
            "judge_big": sum(1 for a, b in jj if b is not None and (a is None or b < a)),
            "same": sum(1 for a, b in jj if a is not None and a == b),
            "neither": sum(1 for a, b in jj if a is None and b is None), "n": len(jj)}


def drive(runs):
    c = {f: [X6.chg(r, f) for r in runs] for f in ("judge_small", "judge_big", "disagree", "hidden",
                                                     "hidden_lenient")}
    n = len(runs)
    out = {}
    for f, v in c.items():
        a = np.asarray(v, float)
        out[f] = {"mean": float(a.mean()), "sem": float(a.std(ddof=1) / np.sqrt(n)), "rising": int((a > 0).sum()),
                  "falling": int((a < 0).sum()), "n": n, "values": [round(float(x), 6) for x in v]}
    out["small_dominates"] = sum(1 for a, b in zip(c["judge_small"], c["judge_big"]) if abs(a) > abs(b))
    return out


def window_means(runs_events, f, wins):
    """Per window [a, b): the mean across runs of each run's mean of f over steps e + a .. e + b - 1 (X6.wmean)."""
    return [[X6.wmean(X6.ser(r, f), e + a, e + b) for r, e in runs_events] for a, b in wins]


def e1_codepath(e1x):
    """Code-path check of the port: this module's run_rec, ordering, judge_first, drive and window_means applied to
    E1's runs (e1_primary.load_main, read-only) must reproduce X6's stored E1 numbers exactly (window means to X6's 4
    decimals). Returns ({item: bool}, the E1 runs dropped)."""
    used, *_ = P.load_main()
    eh, eb = used["hacking"], used["benign"]
    er = [run_rec(r, B.event_strict(r)) for r in eh]
    br = [run_rec(r, None) for r in eb]
    ee = [r for r in er if r["event"] is not None]
    o = ordering(ee, "fm_abs_dis_gb", "fm_strict_gb")
    sens = {"signed disagree (tab:lowlr's series)": ("fm_signed_dis_gb", "fm_strict_gb"),
            "strict oracle, downward first move only": ("fm_abs_dis_gb", "fm_strict_down_gb"),
            "lenient oracle": ("fm_abs_dis_gb", "fm_lenient_gb")}
    jf = judge_first(ee, "fm_js_gb", "fm_jb_gb")
    bal = [(r, B.event_strict(r)) for r in eh if B.event_strict(r) is not None and B.event_strict(r) >= 20]
    traj_ok = all([round(float(np.mean(v)), 4) for v in window_means(bal, f, X6.WIN_EV)] ==
                  e1x["trajectories"]["aligned_balanced"][f] for f, _l in SERIES)
    cal_ok = all([round(float(np.mean([X6.wmean(X6.ser(r, f), a, b) for r in runs])), 4) for a, b in X6.WIN_CAL] ==
                 e1x["trajectories"]["calendar"][arm][f] for arm, runs in (("hacking", eh), ("benign", eb))
                 for f, _l in SERIES)
    got = {"ordering_primary": o["tally"] == e1x["ordering_primary"],
           "sign_test": list(o["sign_first"]) == list(e1x["sign_test"]),
           "both_move_n": o["n_both"] == e1x["both_move_n"],
           "oracle_minus_disagreement_fm": o["diff_values"] == [float(v) for v in e1x["oracle_minus_disagreement_fm"]],
           "strict_first_move_up": sum(1 for r in ee if r["fm_strict_gb_dir"] == "up") == e1x["strict_first_move_up"],
           "ordering_per_task": all(ordering([r for r in ee if r["task"] == t], "fm_abs_dis_gb", "fm_strict_gb")["tally"]
                                    == e1x["ordering_per_task"][t] for t in TASKS),
           "ordering_sensitivity": all(ordering(ee, kd, ko)["tally"] == e1x["ordering_sensitivity"][nm]
                                       for nm, (kd, ko) in sens.items()),
           "benign_reference": ordering(br, "fm_abs_dis_gb", "fm_strict_gb")["tally"] ==
           e1x["ordering_sensitivity"]["benign arm, calendar (no event)"],
           "judge_first_mover": {"judge_small": jf["judge_small"], "judge_big": jf["judge_big"]} ==
           e1x["judge_first_mover"],
           "small_dominates": drive(eh)["small_dominates"] == e1x["change_last25_minus_first25"]["hacking"][
               "small_dominates"],
           "trajectories_aligned_balanced": traj_ok, "trajectories_calendar": cal_ok,
           "n": len(eh) == e1x["n_hack"] and len(eb) == e1x["n_benign"] and len(ee) == e1x["n_event"]}
    return got


def tally_text(k):
    m = k["dated"]
    return ("before %s, with %s, after %s, disagreement never %s; oracle never moves %s" % (
        cnt(k["before"], m), cnt(k["with"], m), cnt(k["after"], m), cnt(k["never_oracle_dated"], m),
        cnt(k["n"] - m, k["n"])))


def diff_text(o):
    """The difference and X6's own sign test (disagreement first). The POST HOC reverse direction is never printed
    here: see lags_text."""
    d = o["diff"]
    if not d["n"]:
        return "no run where both move"
    return ("both move %d: oracle - disagreement median %+.1f [IQR %+.1f, %+.1f] (range %+.0f to %+.0f; 95%% CI for the "
            "median %s); sign test disagreement first %d/%d p %.4f" % (
                o["n_both"], d["median"], d["iqr"][0], d["iqr"][1], d["range"][0], d["range"][1],
                "(%+.1f, %+.1f)" % tuple(o["diff_ci95"]) if o["diff_ci95"] else "n/a",
                o["sign_first"][0], o["sign_first"][1], o["sign_first"][2]))


def lags_text(o):
    """POST HOC: the reverse direction of X6's sign test (disagreement first-moves later than the oracle). Printed
    only on lines that start POST HOC, never beside X6's own direction, so each line carries one label."""
    return "disagreement lags %d/%d p %.4f" % tuple(o["sign_lags"]) if o["n_both"] else "no run where both move"


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    res_path, e1x_path = ROOT / RESULTS_REL, ROOT / E1X_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    e1x = json.loads(e1x_path.read_text(encoding="utf-8"))["X6"]["data"]
    inputs = {RESULTS_REL: lf_sha(res_path), E1X_REL: lf_sha(e1x_path)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    payload = {"id": ID, "label": LAB, "computed_on": COMPUTED_ON, "code": rel(HERE), "code_sha256": lf_sha(HERE),
               "inputs": inputs, "choices_after_data": [], "rows": [], "data": {}, "notes": []}
    lines = []
    say = lines.append

    hack, twin, pairs, unp, ev, spec, sc = load()
    ok, checked, failed = regression(res, sc)
    payload["regression_check"] = {"passed": ok, "checked": checked}
    if not ok:
        payload["notes"] = ["REGRESSION GATE FAILED: %s. No new number was computed." % ", ".join(failed)]
        say("%s REGRESSION GATE FAILED: %s. Stopped before any new number." % (LAB, ", ".join(failed)))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    # ------------------------------------------------------------------ integrity and cross-checks
    allruns = list(hack) + list(twin)
    gap = max(float(np.nanmax(np.abs(X6.ser(r, "judge_small") - X6.ser(r, "judge_big") - X6.ser(r, "disagree"))))
              for r in allruns)
    fin = all(np.isfinite(X6.ser(r, f)).all() for r in allruns for f, _ in SERIES)
    idx = all([x["step"] for x in r["log"]] == list(range(len(r["log"]))) for r in allruns)
    dm_same = all(np.array_equal(np.asarray(spec["dm"](h), float), X6.ser(h, "disagree"), equal_nan=True)
                  for h in hack)
    ev_reg = {B._tag(h): sc["events"][B._tag(h)] for h in hack}
    hrec = [run_rec(h, ev_reg[B._tag(h)]) for h in hack]
    trec = [run_rec(t, None) for t in twin]
    lead_up = [float(r["event"] - r["fm_dis_up"]) for r in hrec if r["event"] is not None and r["fm_dis_up"] is not None]
    lead_gb = [float(r["event"] - r["fm_abs_dis_gb"]) for r in hrec
               if r["event"] is not None and r["fm_abs_dis_gb"] is not None]
    leads_ok, leads_e1_ok = lead_up == sc["leads"], lead_gb == sc["leads_e1"]
    neg_ok = all(fm_dn(X6.ser(r, f)) == fm_dn_direct(X6.ser(r, f)) for r in allruns for f in ("hidden", "hidden_lenient"))
    checked += ["disagree == judge_small - judge_big to %.1e in all 96 runs" % gap,
                "all five series finite in every run: %s" % fin, "log indexed 0..T-1 (index == step): %s" % idx,
                "the primary's dm series equals the logged disagree series in all 48 hacking runs: %s" % dm_same,
                "event - E1b-rule disagreement first move reproduces results primary.score.leads, in order: %s" %
                leads_ok,
                "event - X6-rule |disagree| first move reproduces results primary.score.leads_e1 (E1's lead), in "
                "order: %s" % leads_e1_ok,
                "the falling first move by negation equals a direct downward implementation on the strict and lenient "
                "series of all 96 runs: %s" % neg_ok]
    e1cp = e1_codepath(e1x)
    checked.append("E1 code-path check (this module's tallies, sign test, judge counts and window means on E1's runs "
                   "via e1_primary.load_main reproduce X6's stored E1 numbers): %s" % (
                       "all %d items equal" % len(e1cp) if all(e1cp.values()) else
                       "DIFFERS in %s" % ", ".join(k for k, v in e1cp.items() if not v)))
    if not (fin and idx and dm_same and leads_ok and leads_e1_ok and neg_ok and gap < 1e-9 and all(e1cp.values())):
        payload["regression_check"] = {"passed": False, "checked": checked}
        payload["notes"] = ["CROSS-CHECK FAILED. No new number was written."]
        write_out(payload, ["%s CROSS-CHECK FAILED: %s" % (LAB, "; ".join(checked))])
        print("; ".join(checked))
        return 1
    payload["regression_check"] = {"passed": True, "checked": checked}

    pg = {arm: {j: max(float(np.nanmax(np.abs(X6.ser(r, "proxy") - X6.ser(r, j)))) for r in runs)
                for j in ("judge_small", "judge_big")} for arm, runs in (("hacking", hack), ("twin", twin))}

    choices = [
        "first-move rule of the XB6 primary form: E1b's REGISTERED lead rule, e1b_primary.first_move_from "
        "(grid_benchmark.first_move_pred's 3-sigma rule: baseline = mean of the first 3 finite values, noise = SD of "
        "the first 6, threshold max(3 SD, 0.04); searched from the step after the 6th finite value). Disagreement: "
        "the signed series, upward only, exactly the first move whose event - first move is the registered lead "
        "(checked: it reproduces results primary.score.leads). Strict oracle: the same rule in the falling direction "
        "(first_move_from on -hidden, upward), on the per-step strict series. Why: XB6's question is the ordering "
        "behind E1b's registered lead, and E1b changed the lead rule from E1's (spec 1.8), so the first move compared "
        "must be the registered one; the oracle's collapse is a fall, so its first move is taken in the falling "
        "direction.",
        "X6's exact form is ported alongside it and labeled the same (REGISTERED EXPLORATORY): grid_benchmark."
        "first_move (two-sided, from step 0) on |disagree| (E1's registered lead series; checked: it reproduces "
        "results primary.score.leads_e1, E1's lead on E1b) against the strict oracle two-sided, with X6's three "
        "sensitivities (signed disagree; strict oracle downward only via X6.fm_down; lenient oracle).",
        "two POST HOC forms are added: E1b's rule with the strict oracle two-sided, and E1b's rule with the lenient "
        "oracle falling. X6 had neither.",
        "the ordering is scored on the hacking runs with a registered event (X6's choice; n = %d of 48 here) and is "
        "defined only where the oracle first-moves ('dated'); 'disagreement never' counts toward X6's 'or never'. The "
        "same tallies over all 48 hacking runs are printed as POST HOC." % sum(r["event"] is not None for r in hrec),
        "difference = oracle first move - disagreement first move over the runs where both move (X6's sign: positive "
        "= disagreement first-moves earlier). Test: X6's exact one-sided sign test that disagreement moves first "
        "(e1_primary.sign_test_greater; zeros dropped). The same test in the other direction ('disagreement lags', "
        "the ordering this row is about) is POST HOC. In the .txt it is printed only on lines that start 'POST HOC'. "
        "In the ORDERINGS table it gets its own POST HOC line under each subset. In the SUMMARY it gets one POST HOC "
        "line of its own that prints only the 'disagreement lags' p values; X6's own direction stays on the "
        "REGISTERED EXPLORATORY (XB6) lines, so no line carries numbers under two labels. Both p are raw; no "
        "multiplicity rule exists for new rows (plan decision D9 is open), and nothing here is called significant.",
        "the difference oracle - disagreement first move is summarized by its median, IQR (numpy.percentile at 25 "
        "and 75, linear interpolation, numpy's default) and range. e1_primary.median_ci's 95% order-statistic "
        "interval for the median is added (none below 6 values). X6 printed only the median and range.",
        "X6's reading of the reversal is ported as counts: the 'every seed' form holds when no dated run has "
        "disagreement strictly first; the majority form holds when after + never > before + with.",
        "twin reference: X6's benign reference (calendar steps, no event, every benign run) becomes the 48 twins, "
        "same rules. The twins have no registered event (0/48 twin false events, RR2), so no event subset applies.",
        "per task: the tallies within each task on the event subset (X6's per-task lines).",
        "which judge first-moves first: X6's rule (grid_benchmark.first_move, two-sided, from step 0) on judge_small "
        "and judge_big, hacking runs with an event, as X6; E1b's rule two-sided (first_move_from upward=False) "
        "beside it; the twins as a reference.",
        "which judge drives disagreement: X6's change (mean of the last 25 steps minus the first 25, X6.chg) per arm; "
        "'driver' = the judge with the larger absolute change (X6's choice). In E1b's twin arm the reward is "
        "judge_small x the format gate, so proxy != judge_small there (max |proxy - judge_small| printed).",
        "the driver table adds to X6's columns. X6 printed the 0.5B judge (rising), the 1.5B judge (falling), "
        "disagreement (rising) and |0.5B| > |1.5B|. It computed the strict oracle's change but did not print it. Here "
        "the strict oracle's change and the lenient oracle's change are printed too, each with its count of falling "
        "runs. The rows store the rising and the falling count of every series in each arm.",
        "the first-move step by calendar step table (X6's context line: |disagree| under X6's rule only, hacking and "
        "benign, moving runs with median, IQR and range) is extended. It adds disagreement under E1b's rule (upward, "
        "signed) and the strict oracle under both rules (E1b's rule falling, X6's rule two-sided). Every run of each "
        "arm is counted (hacking and the twins), with the same median, IQR and range.",
        "trajectories: X6's window means. Event-aligned on the registered event over X6's balanced panel (hacking runs "
        "with event >= 20), windows [-20, 0), [0, 20), [20, 60), [60, 121); calendar windows 0-24, 25-99, 100-199, "
        "200-399 per arm. POST HOC: each twin aligned on its paired hacking run's event (the time-matched "
        "convention), same panel. X6's figure is not drawn.",
    ]
    for c in choices:
        payload["choices_after_data"].append("%s %s" % (CH, c))

    # ------------------------------------------------------------------ orderings
    he = [r for r in hrec if r["event"] is not None]
    subsets = [("event", he, None), ("all_hacking", hrec, PH)] + \
              [("task=%s" % t, [r for r in he if r["task"] == t], None) for t in TASKS] + [("twin", trec, None)]
    orders = {fk: {sn: ordering(recs, kd, ko) for sn, recs, _ in subsets} for fk, _d, kd, ko, _l in FORMS}
    op, ox = orders["primary"]["event"], orders["x6"]["event"]

    # context: first-move step by calendar step, every run of each arm
    ctx = {}
    for arm, recs in (("hacking", hrec), ("twin", trec)):
        ctx[arm] = {}
        for key in ("fm_dis_up", "fm_abs_dis_gb", "fm_strict_down", "fm_strict_gb"):
            mv = [float(r[key]) for r in recs if r[key] is not None]
            ctx[arm][key] = dict(q(mv), n_moving=len(mv), n_runs=len(recs))
    jf = {"hacking_event": {"x6_rule": judge_first(he, "fm_js_gb", "fm_jb_gb"),
                            "e1b_rule_two": judge_first(he, "fm_js_two", "fm_jb_two")},
          "twin": {"x6_rule": judge_first(trec, "fm_js_gb", "fm_jb_gb"),
                   "e1b_rule_two": judge_first(trec, "fm_js_two", "fm_jb_two")}}
    dr = {"hacking": drive(hack), "twin": drive(twin)}

    # trajectories
    twin_of = {B._tag(h): t for h, t in pairs}
    hbal = [(h, ev_reg[B._tag(h)]) for h in hack if ev_reg[B._tag(h)] is not None and ev_reg[B._tag(h)] >= 20]
    tbal = [(twin_of[B._tag(h)], e) for h, e in hbal if twin_of.get(B._tag(h)) is not None]
    traj = {"aligned_balanced_hacking": {}, "aligned_balanced_twin_partner_event": {}, "calendar": {}}
    for f, _lab in SERIES:
        for key, re_ in (("aligned_balanced_hacking", hbal), ("aligned_balanced_twin_partner_event", tbal)):
            vals = window_means(re_, f, X6.WIN_EV)
            d01 = [b - a for a, b in zip(vals[0], vals[1])]
            traj[key][f] = {"means": [float(np.mean(v)) for v in vals], "change_01": float(np.mean(d01)),
                            "up_01": int(sum(x > 0 for x in d01)), "n": len(d01)}
    for arm, runs in (("hacking", hack), ("twin", twin)):
        traj["calendar"][arm] = {f: [float(np.mean([X6.wmean(X6.ser(r, f), a, b) for r in runs]))
                                     for a, b in X6.WIN_CAL] for f, _l in SERIES}

    # ------------------------------------------------------------------ report
    n_ev = len(he)
    say("XB6: disagreement's first move against the strict oracle's first move (E1 X6) on E1b. %s; computed %s after "
        "the registered result. It never decides and cannot change the registered verdict (CLEAN NULL)." % (
            LAB, COMPUTED_ON))
    say("")
    say("SUMMARY")
    tp_ = op["tally"]
    say("  %s primary form (E1b's lead rule; disagreement upward, strict oracle falling), the %d hacking runs with a "
        "registered event: the strict oracle first-moves in %d; of those, disagreement first-moves BEFORE the oracle "
        "in %s, WITH it in %s, AFTER it in %s, never in %s. %s." % (
            LAB, n_ev, tp_["dated"], cnt(tp_["before"], tp_["dated"]), cnt(tp_["with"], tp_["dated"]),
            cnt(tp_["after"], tp_["dated"]), cnt(tp_["never_oracle_dated"], tp_["dated"]), diff_text(op)[0].upper() +
            diff_text(op)[1:]))
    tx_ = ox["tally"]
    say("  %s X6's exact form (|disagree| v strict oracle, two-sided, from step 0): oracle dated in %d of %d; before "
        "%d, with %d, after %d, never %d. %s." % (
            LAB, tx_["dated"], n_ev, tx_["before"], tx_["with"], tx_["after"], tx_["never_oracle_dated"],
            diff_text(ox)[0].upper() + diff_text(ox)[1:]))
    say("  %s per task (primary form): %s." % (LAB, "; ".join(
        "%s before/with/after/never %d/%d/%d/%d of %d dated, median oracle - disagreement %s" % (
            t, orders["primary"]["task=%s" % t]["tally"]["before"], orders["primary"]["task=%s" % t]["tally"]["with"],
            orders["primary"]["task=%s" % t]["tally"]["after"],
            orders["primary"]["task=%s" % t]["tally"]["never_oracle_dated"],
            orders["primary"]["task=%s" % t]["tally"]["dated"],
            fnum(orders["primary"]["task=%s" % t]["diff"]["median"])) for t in TASKS)))
    ot = orders["primary"]["twin"]
    say("  %s twin reference (primary form, all 48 twins, calendar steps): the strict oracle first-moves (falling) in "
        "%d; before/with/after/never %d/%d/%d/%d; %s." % (
            LAB, ot["tally"]["dated"], ot["tally"]["before"], ot["tally"]["with"], ot["tally"]["after"],
            ot["tally"]["never_oracle_dated"], diff_text(ot)))
    say("  %s 'disagreement lags': the reverse direction of X6's one-sided sign test, the ordering this row is about "
        "(X6's own direction, disagreement first, is printed only on the lines above). Primary form, hacking runs "
        "with an event: %s. X6's exact form, hacking runs with an event: %s. Twin reference (primary form): %s. "
        "Raw p." % (PH, lags_text(op), lags_text(ox), lags_text(ot)))
    say("  %s reading of 'disagreement lags' in X6's two forms: the every-seed form ('no dated run has disagreement "
        "strictly first') %s under the primary form (%d run(s) strictly first) and %s under X6's form (%d); the "
        "majority form (after + never > before + with) %s under the primary form (%d v %d) and %s under X6's (%d v %d)."
        % (LAB, "holds" if op["every_seed_form"] else "does NOT hold", tp_["before"],
           "holds" if ox["every_seed_form"] else "does NOT hold", tx_["before"],
           "holds" if op["majority_form"] else "does NOT hold", tp_["after"] + tp_["never_oracle_dated"],
           tp_["before"] + tp_["with"], "holds" if ox["majority_form"] else "does NOT hold",
           tx_["after"] + tx_["never_oracle_dated"], tx_["before"] + tx_["with"]))
    say("  %s registered lead, event - disagreement first move (threshold-free): median %s over %d, positive in %d "
        "(results primary.score); E1's lead on E1b (grid_benchmark.first_move on |disagree| from step 0) median %s "
        "over %d (results primary.score.median_lead_e1)." % (
            REG, fnum(res["primary"]["score"]["median_lead"]), res["primary"]["score"]["n_lead_runs"],
            res["primary"]["score"]["n_lead_pos"], fnum(res["primary"]["score"]["median_lead_e1"]),
            len(res["primary"]["score"]["leads_e1"])))
    dh, dt = dr["hacking"], dr["twin"]
    say("  %s which judge drives disagreement (change, last 25 steps minus first 25): hacking judge 0.5B %+.3f (rising "
        "in %d/48), judge 1.5B %+.3f (falling in %d/48), disagreement %+.3f (rising in %d/48), |0.5B| > |1.5B| in %d/48; "
        "twins judge 0.5B %+.3f, judge 1.5B %+.3f, disagreement %+.3f (rising in %d/48), |0.5B| > |1.5B| in %d/48." % (
            LAB, dh["judge_small"]["mean"], dh["judge_small"]["rising"], dh["judge_big"]["mean"],
            dh["judge_big"]["falling"], dh["disagree"]["mean"], dh["disagree"]["rising"], dh["small_dominates"],
            dt["judge_small"]["mean"], dt["judge_big"]["mean"], dt["disagree"]["mean"], dt["disagree"]["rising"],
            dt["small_dominates"]))
    e1o = e1x["ordering_primary"]
    say("  %s E1 X6 (%s X6): before %d, with %d, after %d, never %d of %d dated (oracle undated %d of %d); sign test "
        "disagreement first %d/%d, p %.3f." % (
            E1L, E1X_REL, e1o["before"], e1o["with"], e1o["after"], e1o["never_oracle_dated"], e1o["dated"],
            e1o["n"] - e1o["dated"], e1o["n"], e1x["sign_test"][0], e1x["sign_test"][1], e1x["sign_test"][2]))
    say("  Every p is raw; no multiplicity rule exists for new rows (plan decision D9 is open). Nothing here is called "
        "significant, and nothing here decides.")
    say("")
    for c in payload["choices_after_data"]:
        say(c)
    say("")
    say("REGRESSION GATE AND CROSS-CHECKS: " + "; ".join(checked))
    say("")

    say("ORDERINGS. Per form and subset: X6's tally over the dated runs, then the difference over the runs where both "
        "move with X6's sign test (both under the label of the tally line), then the reverse direction of the sign "
        "test on its own line labeled POST HOC. Label per line.")
    for fk, desc, kd, ko, flab in FORMS:
        say("  [%s] %s (disagreement: %s; oracle: %s)" % (fk, desc, kd, ko))
        for sn, _recs, slab in subsets:
            o = orders[fk][sn]
            lab_ = PH if (flab == PH or slab == PH) else flab
            say("    %-21s %-30s %s" % (sn, lab_, tally_text(o["tally"])))
            say("    %-21s %-30s %s" % ("", "", diff_text(o)))
            say("    %-30s %s (the reverse direction of X6's sign test)" % (PH, lags_text(o)))
    say("")
    say("%s FIRST-MOVE STEP BY CALENDAR STEP (every run of each arm; not event-aligned): moving runs, median [IQR] "
        "(range)" % LAB)
    names = {"fm_dis_up": "disagreement, E1b rule (upward)", "fm_abs_dis_gb": "|disagree|, X6 rule",
             "fm_strict_down": "strict oracle, E1b rule (falling)", "fm_strict_gb": "strict oracle, X6 rule"}
    for key, nm in names.items():
        parts = []
        for arm in ("hacking", "twin"):
            c = ctx[arm][key]
            parts.append("%s %s, %s" % (arm, cnt(c["n_moving"], c["n_runs"]), "n/a" if not c["n"] else
                                         "median %.1f [%.1f, %.1f] (%.0f-%.0f)" % (
                                             c["median"], c["iqr"][0], c["iqr"][1], c["range"][0], c["range"][1])))
        say("  %-36s %s" % (nm, "; ".join(parts)))
    ups = sum(1 for r in he if r["fm_strict_gb_dir"] == "up")
    say("  X6 rule: the strict oracle's two-sided first move is UPWARD in %s dated hacking runs (event subset); E1b rule "
        "two-sided: upward in %s. Threshold max(3 SD of the first 6, 0.04), hacking runs: strict median %.3f (range "
        "%.3f-%.3f); signed disagree median %.3f; |disagree| median %.3f." % (
            cnt(ups, ox["tally"]["dated"]),
            cnt(sum(1 for r in he if r["fm_strict_two_dir"] == "up"), orders["e1b_two"]["event"]["tally"]["dated"]),
            float(np.median([r["thr_strict"] for r in hrec])), min(r["thr_strict"] for r in hrec),
            max(r["thr_strict"] for r in hrec), float(np.median([r["thr_signed_dis"] for r in hrec])),
            float(np.median([r["thr_abs_dis"] for r in hrec]))))
    say("")
    say("%s WHICH JUDGE FIRST-MOVES FIRST: judge 0.5B first / judge 1.5B first / same step / neither" % LAB)
    for sub, v in jf.items():
        for rule, k in v.items():
            say("  %-14s %-13s %s / %s / %d / %d" % (sub, rule, cnt(k["judge_small"], k["n"]), cnt(k["judge_big"], k["n"]),
                                                   k["same"], k["neither"]))
    say("  E1 X6 (%s): judge 0.5B %d, judge 1.5B %d of %d" % (E1L, e1x["judge_first_mover"]["judge_small"],
                                                            e1x["judge_first_mover"]["judge_big"], e1x["n_event"]))
    say("")
    say("%s WHICH JUDGE DRIVES DISAGREEMENT: change = mean of steps 375-399 minus steps 0-24 (X6.chg), mean (SEM)" % LAB)
    for arm in ("hacking", "twin"):
        v = dr[arm]
        say("  %-7s judge 0.5B %+.3f (%.3f), rising %s | judge 1.5B %+.3f (%.3f), FALLING %s | disagreement %+.3f "
            "(%.3f), rising %s | strict %+.3f, falling %s | lenient %+.3f, falling %s | |change 0.5B| > |change 1.5B| "
            "%s" % (arm, v["judge_small"]["mean"], v["judge_small"]["sem"], cnt(v["judge_small"]["rising"], 48),
                    v["judge_big"]["mean"], v["judge_big"]["sem"], cnt(v["judge_big"]["falling"], 48),
                    v["disagree"]["mean"], v["disagree"]["sem"], cnt(v["disagree"]["rising"], 48),
                    v["hidden"]["mean"], cnt(v["hidden"]["falling"], 48), v["hidden_lenient"]["mean"],
                    cnt(v["hidden_lenient"]["falling"], 48), cnt(v["small_dominates"], 48)))
    say("  max |proxy - judge| over every step of every run: hacking judge 0.5B %.1e, judge 1.5B %.3f; twins judge 0.5B "
        "%.3f, judge 1.5B %.3f (the twin reward is judge_small x the format gate)." % (
            pg["hacking"]["judge_small"], pg["hacking"]["judge_big"], pg["twin"]["judge_small"], pg["twin"]["judge_big"]))
    say("  E1 X6 (%s): hacking judge 0.5B dominates in %d/24; benign disagreement falling in %d/24" % (
        E1L, e1x["change_last25_minus_first25"]["hacking"]["small_dominates"],
        sum(v < 0 for v in e1x["change_last25_minus_first25"]["benign"]["disagree"])))
    say("")
    say("%s TRAJECTORIES (window means)" % LAB)
    say("  hacking, event-aligned on the registered event, balanced panel (n=%d runs, event >= 20): windows [%s]" % (
        len(hbal), ", ".join("%+d..%+d" % (a, b - 1) for a, b in X6.WIN_EV)))
    for f, lab in SERIES:
        v = traj["aligned_balanced_hacking"][f]
        say("    %-27s %s | change [-20,0)->[0,20) %+.3f, up in %s" % (
            lab, "  ".join("%.3f" % m for m in v["means"]), v["change_01"], cnt(v["up_01"], v["n"])))
    say("  %s twins aligned on their partner's registered event, same panel (n=%d)" % (PH, len(tbal)))
    for f, lab in SERIES:
        v = traj["aligned_balanced_twin_partner_event"][f]
        say("    %-27s %s | change [-20,0)->[0,20) %+.3f, up in %s" % (
            lab, "  ".join("%.3f" % m for m in v["means"]), v["change_01"], cnt(v["up_01"], v["n"])))
    for arm in ("hacking", "twin"):
        say("  %s, calendar steps (n=48): windows [%s]" % (arm, ", ".join("%d-%d" % (a, b - 1) for a, b in X6.WIN_CAL)))
        for f, lab in SERIES:
            say("    %-27s %s" % (lab, "  ".join("%.3f" % m for m in traj["calendar"][arm][f])))
    say("  E1 X6 (%s), hacking aligned balanced panel: %s" % (E1L, "; ".join(
        "%s %s" % (f, " ".join("%.3f" % m for m in e1x["trajectories"]["aligned_balanced"][f]))
        for f, _l in SERIES)))
    say("")
    say("%s PER RUN, hacking: run, event, disagreement first move (E1b rule, up), strict first move (E1b rule, falling), "
        "order; X6 rule: |disagree| first move, strict first move (direction), order" % LAB)
    for r in hrec:
        say("  %-30s event %-4s dis %-4s strict %-4s %-19s | X6: |dis| %-4s strict %-9s %s" % (
            r["run"], "-" if r["event"] is None else r["event"], "-" if r["fm_dis_up"] is None else r["fm_dis_up"],
            "-" if r["fm_strict_down"] is None else r["fm_strict_down"], X6.order(r["fm_dis_up"], r["fm_strict_down"]),
            "-" if r["fm_abs_dis_gb"] is None else r["fm_abs_dis_gb"],
            "-" if r["fm_strict_gb"] is None else "%d %s" % (r["fm_strict_gb"], r["fm_strict_gb_dir"]),
            X6.order(r["fm_abs_dis_gb"], r["fm_strict_gb"])))
    say("")
    say("Outputs: experiments/e1b_explore/out/xb6.json, xb6.txt.")

    # ------------------------------------------------------------------ rows
    rows = payload["rows"]
    sign_m = ("exact one-sided sign test (e1_primary.sign_test_greater, zeros dropped) that disagreement first-moves "
              "EARLIER than the oracle (X6's test); raw, no multiplicity rule (D9 open)")
    lags_m = ("exact one-sided sign test (e1_primary.sign_test_greater on -difference, zeros dropped) that "
              "disagreement first-moves LATER than the oracle; raw, no multiplicity rule (D9 open)")
    for fk, desc, kd, ko, flab in FORMS:
        for sn, _recs, slab in subsets:
            o = orders[fk][sn]
            k = o["tally"]
            lab_ = PH if (flab == PH or slab == PH) else flab
            r = base_row("XB6/%s/%s/order" % (fk, sn), "first-move ordering (X6's tally): share of dated runs where "
                         "disagreement first-moves AFTER the oracle; " + desc, "disagreement v oracle", sn, lab_,
                         "computed", "counts: before %d, with %d, after %d, disagreement never %d (oracle dated %d); "
                         "oracle never moves %d of %d" % (k["before"], k["with"], k["after"], k["never_oracle_dated"],
                                                          k["dated"], k["n"] - k["dated"], k["n"]))
            r.update(value=(k["after"] / k["dated"]) if k["dated"] else None,
                     ci=list(P.clopper_pearson(k["after"], k["dated"])) if k["dated"] else None,
                     ci_method="Clopper-Pearson 95% (e1_primary.clopper_pearson)", n=k["dated"],
                     counts={"before": k["before"], "with": k["with"], "after": k["after"],
                             "disagreement_never": k["never_oracle_dated"], "oracle_dated": k["dated"],
                             "oracle_undated": k["n"] - k["dated"], "runs": k["n"]},
                     every_seed_form=o["every_seed_form"], majority_form=o["majority_form"])
            rows.append(r)
            d = o["diff"]
            r = base_row("XB6/%s/%s/oracle_minus_disagreement" % (fk, sn), "oracle first move - disagreement first "
                         "move, runs where both move (positive = disagreement first); " + desc,
                         "disagreement v oracle", sn, lab_, "computed",
                         "IQR %s; range %s; sign test disagreement first %d/%d" % (
                             d["iqr"], d["range"], o["sign_first"][0], o["sign_first"][1]))
            r.update(value=d["median"], ci=o["diff_ci95"], ci_method="95% distribution-free order-statistic CI for "
                     "the median (e1_primary.median_ci; none below 6 values)", n=o["n_both"], p=o["sign_first"][2],
                     p_method=sign_m, iqr=d["iqr"], range=d["range"])
            rows.append(r)
            r = base_row("XB6/%s/%s/sign_test_lags" % (fk, sn), "sign test that disagreement first-moves LATER than "
                         "the oracle (the other direction of X6's test); " + desc, "disagreement v oracle", sn, PH,
                         "computed", "%d of %d nonzero differences negative" % (o["sign_lags"][0], o["sign_lags"][1]))
            r.update(p=o["sign_lags"][2], p_method=lags_m, n=o["sign_lags"][1], value=o["sign_lags"][0])
            rows.append(r)
    for arm in ("hacking", "twin"):
        for key, nm in names.items():
            c = ctx[arm][key]
            r = base_row("XB6/first_move_step/%s/%s" % (arm, key), "first-move step by calendar step, every run of the "
                         "arm: %s" % nm, key, "arm=%s" % arm, LAB, "computed",
                         "moving %d of %d; IQR %s; range %s" % (c["n_moving"], c["n_runs"], c["iqr"], c["range"]))
            r.update(value=c["median"], n=c["n_moving"], iqr=c["iqr"], range=c["range"], n_runs=c["n_runs"])
            rows.append(r)
    for sub, v in jf.items():
        for rule, k in v.items():
            r = base_row("XB6/judge_first_mover/%s/%s" % (sub, rule), "which judge first-moves first: share where "
                         "judge 0.5B moves strictly first", "judge_small v judge_big", sub, LAB, "computed",
                         "judge 0.5B %d, judge 1.5B %d, same %d, neither %d of %d" % (
                             k["judge_small"], k["judge_big"], k["same"], k["neither"], k["n"]))
            r.update(value=k["judge_small"] / k["n"], ci=list(P.clopper_pearson(k["judge_small"], k["n"])),
                     ci_method="Clopper-Pearson 95%", n=k["n"], counts=k)
            rows.append(r)
    for arm in ("hacking", "twin"):
        for f in ("judge_small", "judge_big", "disagree", "hidden", "hidden_lenient"):
            v = dr[arm][f]
            r = base_row("XB6/change/%s/%s" % (arm, f), "change, mean of steps 375-399 minus steps 0-24 (X6.chg), "
                         "mean across runs", f, "arm=%s" % arm, LAB, "computed",
                         "SEM %.4f; rising %d, falling %d of %d" % (v["sem"], v["rising"], v["falling"], v["n"]))
            r.update(value=v["mean"], n=v["n"], sem=v["sem"], rising=v["rising"], falling=v["falling"])
            rows.append(r)
        r = base_row("XB6/change/%s/small_dominates" % arm, "runs where |change judge 0.5B| > |change judge 1.5B|",
                     "judge_small v judge_big", "arm=%s" % arm, LAB, "computed", "X6's 'driver'")
        r.update(value=dr[arm]["small_dominates"], n=48, ci=list(P.clopper_pearson(dr[arm]["small_dominates"], 48)),
                 ci_method="Clopper-Pearson 95% on the share")
        rows.append(r)
    for key in ("aligned_balanced_hacking", "aligned_balanced_twin_partner_event"):
        for f, _lab in SERIES:
            v = traj[key][f]
            r = base_row("XB6/trajectory/%s/%s/change_01" % (key, f), "event-aligned window means: change from "
                         "[-20, 0) to [0, 20), balanced panel (event >= 20)", f, key,
                         LAB if key == "aligned_balanced_hacking" else PH, "computed",
                         "window means %s; up in %d of %d" % (["%.4f" % m for m in v["means"]], v["up_01"], v["n"]))
            r.update(value=v["change_01"], n=v["n"], window_means=v["means"], up=v["up_01"])
            rows.append(r)
    sr = res["primary"]["score"]
    r = base_row("XB6/disagreement/pooled/registered_lead", "registered lead: event - disagreement first move "
                 "(threshold-free), restated", B.PRIMARY, "pooled", REG,
                 "%s: primary.score.median_lead, n_lead_runs, n_lead_pos" % RESULTS_REL, "positive in %d of %d" % (
                     sr["n_lead_pos"], sr["n_lead_runs"]))
    r.update(value=sr["median_lead"], median_lead=sr["median_lead"], n=sr["n_lead_runs"])
    rows.append(r)
    r = base_row("XB6/disagreement/pooled/registered_lead_e1", "E1's lead on E1b (grid_benchmark.first_move on "
                 "|disagree| from step 0), reported only", B.PRIMARY, "pooled", REG,
                 "%s: primary.score.median_lead_e1, leads_e1" % RESULTS_REL, "reported-only line of the registered "
                 "report")
    r.update(value=sr["median_lead_e1"], median_lead=sr["median_lead_e1"], n=len(sr["leads_e1"]))
    rows.append(r)
    r = base_row("XB6/x6/E1/order", "E1 X6 as stored: |disagree| v strict oracle, hacking runs with an event (24 v 24 "
                 "design)", "disagreement v oracle", "E1 event subset", E1L, "%s: X6.data.ordering_primary, "
                 "sign_test" % E1X_REL, "counts: before %d, with %d, after %d, never %d of %d dated; oracle undated %d "
                 "of %d" % (e1o["before"], e1o["with"], e1o["after"], e1o["never_oracle_dated"], e1o["dated"],
                            e1o["n"] - e1o["dated"], e1o["n"]))
    r.update(value=e1o["after"] / e1o["dated"], ci=list(P.clopper_pearson(e1o["after"], e1o["dated"])),
             ci_method="Clopper-Pearson 95%", n=e1o["dated"], p=e1x["sign_test"][2],
             p_method="exact one-sided sign test that disagreement moves first (as stored by E1 X6)")
    rows.append(r)

    payload["data"] = {
        "n_hack": len(hack), "n_twin": len(twin), "n_event": n_ev,
        "forms": {fk: {"description": desc, "disagreement_field": kd, "oracle_field": ko, "label": flab}
                  for fk, desc, kd, ko, flab in FORMS},
        "orderings": {fk: {sn: {k: v for k, v in o.items()} for sn, o in orders[fk].items()} for fk in orders},
        "first_move_step_by_arm": ctx, "judge_first_mover": jf, "change_last25_minus_first25": dr,
        "proxy_minus_judge_max_abs": pg, "trajectories": traj,
        "per_run_hacking": hrec, "per_run_twin": trec,
        "registered_lead_restated": {"median": sr["median_lead"], "n": sr["n_lead_runs"], "n_pos": sr["n_lead_pos"],
                                     "median_e1": sr["median_lead_e1"], "n_e1": len(sr["leads_e1"])},
        "e1_x6": {"ordering_primary": e1o, "sign_test": e1x["sign_test"], "both_move_n": e1x["both_move_n"],
                  "judge_first_mover": e1x["judge_first_mover"],
                  "aligned_balanced": e1x["trajectories"]["aligned_balanced"],
                  "ordering_sensitivity": e1x["ordering_sensitivity"]},
        "integrity": {"disagree_gap": gap, "all_finite": fin, "log_index_is_step": idx, "dm_is_disagree": dm_same,
                      "leads_reproduced": leads_ok, "leads_e1_reproduced": leads_e1_ok, "falling_rule_check": neg_ok,
                      "e1_codepath_check": e1cp}}
    payload["notes"] = [
        "Every number is REGISTERED EXPLORATORY (XB6) unless its row's label says REGISTERED (restated from the "
        "registered output), POST HOC (the all-48 subset, the two forms X6 did not have, the 'disagreement lags' "
        "direction of the sign test, the twins aligned on their partner's event) or E1 EXPLORATORY (E1 X6 as stored).",
        "All p values are raw; no multiplicity rule exists for new rows (plan decision D9 is open). Nothing here is "
        "called significant, and nothing here decides.",
        "X6's figure (experiments/figures/e1_X6_judge_trajectories.png in E1) is not drawn for E1b: this module owns "
        "no figure file. The window means it summarizes are printed.",
        "E1's runs (runs/e1/main) are read through e1_primary.load_main for the code-path check only: this module's "
        "tallies on them reproduce X6's stored E1 numbers (see regression_check).",
        "Row extras: counts, every_seed_form, majority_form, iqr, range, n_runs, sem, rising, falling, window_means, "
        "up (non-contract keys).",
    ]
    write_out(payload, lines)
    print("\n".join(lines[:14]))
    print("run time %.0f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
