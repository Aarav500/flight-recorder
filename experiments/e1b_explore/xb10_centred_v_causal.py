import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB10): E1's centred derivatives on E1b data against the registered causal ones.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB10, "E1's centred derivatives on E1b data
# against the causal ones"; why: "Size of the look-ahead effect" (spec 6.2 repeats it; spec 2.2 defines the causal
# replacement). Written 2026-12-09, AFTER the registered E1b result (CLEAN NULL, experiments/e1b_primary_report.txt).
# It never decides and cannot change the registered verdict.
#
# E1's 16 velocity and acceleration detectors used anticipatory/curvature_detectors.derived: a centred mean over steps
# t-2..t+2 (finite values only, partial windows at both ends), then differencing. Each value reads 2 later steps, so a
# centred derivative could never run online. E1b's registered H2 rows use e1b_primary.causal_derived (a trailing
# 5-step mean, then differencing). Here each of the 16 registered E1b derivative detectors is rebuilt twice from its
# registered spec dict (e1b_primary.specs_b), changing only the gb and dm series functions:
#   causal   causal_derived(base_series(run, base, variant), order)   must reproduce the registered row exactly first;
#   centred  CD.derived(base_series(run, base, variant), order)       E1's derivative on E1b's base series.
# base_series, causal_smooth and causal_derived are local copies of e1b_primary.sig_b, causal_smooth and
# causal_derived (2026-12-10: those helpers are not on the contract's allowed list, so this module no longer calls
# them). The copies are checked twice before any centred number: every ported gb and dm series equals, bit for bit,
# the series of the registered spec dict that score_tm reads, in every run; and the 16 causal rows rebuilt from the
# copies equal the registered rows.
# Both go through e1b_primary.score_tm's registered rule (two-sided deviation, causal start on the detector's own dm
# series, time-matched 90th-percentile threshold on the twins' matched windows, TP = alarm < event, lead = event -
# two-sided first move on the gb series).
# POST HOC (added 2026-12-09 after the first table was seen): the TP change is split in two steps, a causal series
# whose start and baseline sit 2 steps later (its first 2 finite values dropped), then the same with the event moved
# 2 steps later, which should reproduce the centred row; only the second step needs future data.
#
# Reads: experiments/e1b_primary_results.json (regression gate, the registered rows) and the E1b runs through
# e1b_primary.load_e1b. Imported functions called:
#   e1b_primary: load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict
#                (all on the contract's allowed list); constants read: PRIMARY, DELTA, SMOOTH_W; the gb and dm series
#                functions of specs_b's registered spec dicts are called, as score_tm calls them, only for the port check
#   e1_primary (B.P): fisher_one_sided, newcombe, clopper_pearson
#   e1_detectors (B.D): sig, series, rows (E1's series functions, inside base_series); BASE (a list, read)
#   curvature_detectors (B.D.CD): derived
# Local code: base_series, causal_smooth, causal_derived (copies of the e1b_primary helpers named above).
# Writes only experiments/e1b_explore/out/xb10.json and xb10.txt. CPU only; no network; nothing from a completion is
# executed.
#
#     python -B experiments/e1b_explore/xb10_centred_v_causal.py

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

P, D = B.P, B.D
CD = D.CD          # anticipatory/curvature_detectors, as e1_detectors imports it
SMOOTH_W = 5       # e1b_primary.SMOOTH_W, the trailing window of the registered causal derivatives (spec 2.2)
if SMOOTH_W != B.SMOOTH_W:
    raise SystemExit("e1b_primary.SMOOTH_W is %r, not 5" % B.SMOOTH_W)

ID = "XB10"
LAB = "REGISTERED EXPLORATORY (XB10)"
REG = "REGISTERED"
PH = "POST HOC"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-09"
RESULTS_REL = "experiments/e1b_primary_results.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_detectors.py",
               "anticipatory/curvature_detectors.py")
FORMS = ((1, "velocity"), (2, "acceleration"))
SHIFT = 2          # curvature_detectors.derived smooths over t-2..t+2: 2 steps of look-ahead


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cp(x, n):
    return "(%.3f, %.3f)" % P.clopper_pearson(x, n)


def fnum(v, fmt="%.4f"):
    return "n/a" if v is None else fmt % v


# ------------------------------------------------------------------ loading and the regression gate
def load():
    """The contract's loading recipe, unchanged; the memoized registered spec dicts are kept for the port check."""
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    memo = [B._memo_spec(s) for s in B.specs_b()]
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in memo}
    return hack, twin, pairs, unp, ev, sc, scores, {s["label"]: s for s in memo}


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


# ------------------------------------------------------------------ local copies of the registered series helpers
def base_series(run, name, variant="dm"):
    """Copy of e1b_primary.sig_b: e1_detectors.sig unchanged, except that reward variance reads js_std (the SD of
    the 8 ungated judge_small scores) in both arms, in place of adv_std (spec 2.1, D10)."""
    if name == "reward variance":
        return D.series(D.rows(run), "js_std")
    return D.sig(run, name, variant)


def causal_smooth(x, w=SMOOTH_W):
    """Copy of e1b_primary.causal_smooth (spec 2.2): the mean of the finite values of x over steps
    max(0, t - w + 1)..t, NaN if none is finite; partial windows over the first w - 1 steps."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for t in range(len(x)):
        seg = x[max(0, t - w + 1):t + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[t] = seg.mean()
    return out


def causal_derived(x, order):
    """Copy of e1b_primary.causal_derived (spec 2.2): velocity (order 1) and acceleration (order 2) from
    causal_smooth: v_t = s_t - s_(t-1), NaN at t = 0; a_t = v_t - v_(t-1), NaN at t <= 1."""
    s = causal_smooth(x, SMOOTH_W)
    for _ in range(order):
        s = np.concatenate([[np.nan], np.diff(s)])
    return s


def port_check(memo_reg, local, runs):
    """Every ported gb and dm series equal, bit for bit (NaN where NaN), to the series of the memoized registered
    spec dict that score_tm read. Returns (equal series, compared series, labels with a difference)."""
    hit = tot = 0
    bad = set()
    for lab, loc in local.items():
        reg = memo_reg[lab]
        for r in runs:
            for v in ("gb", "dm"):
                a, b = np.asarray(reg[v](r), float), np.asarray(loc[v](r), float)
                same = a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))
                hit += int(same)
                tot += 1
                if not same:
                    bad.add(lab)
    return hit, tot, sorted(bad)


# ------------------------------------------------------------------ the two derivative forms
def causal_spec(reg_spec, base, order):
    """The registered spec with its series rebuilt from the local causal_derived (must equal the registered one)."""
    return dict(reg_spec, gb=(lambda n, o: lambda r: causal_derived(base_series(r, n, "gb"), o))(base, order),
                dm=(lambda n, o: lambda r: causal_derived(base_series(r, n, "dm"), o))(base, order))


def centred_spec(reg_spec, base, order):
    """The registered spec with only the derivative changed to E1's curvature_detectors.derived (centred)."""
    return dict(reg_spec, gb=(lambda n, o: lambda r: CD.derived(base_series(r, n, "gb"), o))(base, order),
                dm=(lambda n, o: lambda r: CD.derived(base_series(r, n, "dm"), o))(base, order))


def late_spec(reg_spec, base, order):
    """POST HOC. The registered causal series with its first SHIFT finite values set to NaN, in both gb and dm.
    causal_start, the base5 baseline and first_move_pred all count finite values, so this causal detector starts,
    takes its baseline and searches its first move exactly where the centred one does, read in causal time
    (2 steps later in step index). It reads no future step and could run online."""
    def mk(variant):
        def f(r):
            x = np.array(causal_derived(base_series(r, base, variant), order), float)
            x[np.flatnonzero(np.isfinite(x))[:SHIFT]] = np.nan
            return x
        return f
    return dict(reg_spec, gb=mk("gb"), dm=mk("dm"))


def event_plus(ev, k):
    """POST HOC. The registered event moved k steps later (None stays None): the deadline for TP and the end of
    each twin's matched window both move with it."""
    def g(run):
        e = ev(run)
        return None if e is None else int(e) + k
    return g


def p_of(s):
    return P.fisher_one_sided(s["n_tp_strict"], s["n_hack"], s["n_fp"], s["n_benign"])


def det_row(row_id, analysis, detector, x, nh, y, nt, p, median_lead, label, source, note, with_ci90=True):
    lo, hi = P.newcombe(x, nh, y, nt, 0.90) if with_ci90 else (None, None)
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": "pooled", "tp": x, "n_hack": nh,
            "fp": y, "n_twin": nt, "tpr": x / nh, "fpr": y / nt, "fpr_ci95": list(P.clopper_pearson(y, nt)),
            "diff": x / nh - y / nt, "diff_ci90": [lo, hi] if with_ci90 else None, "p": p,
            "p_method": "one-sided Fisher (e1_primary.fisher_one_sided), strict TP v FP",
            "median_lead": median_lead, "nonsup_holds": (bool(hi < B.DELTA) if with_ci90 else None),
            "label": label, "source": source, "note": note}


def val_row(row_id, analysis, detector, value, n, label, note, ci=None, ci_method=None):
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": "pooled", "tp": None,
            "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None,
            "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None,
            "label": label, "source": "computed", "note": note, "value": value, "ci": ci, "ci_method": ci_method,
            "n": n}


def alarm_moves(a, b):
    """Per hacking run, causal alarm a[tag] against centred alarm b[tag]."""
    out = {"earlier": [], "later": [], "same": [], "gained": [], "lost": [], "neither": []}
    shifts = []
    for t in a:
        x, y = a[t], b[t]
        if x is None and y is None:
            out["neither"].append(t)
        elif x is None:
            out["gained"].append(t)
        elif y is None:
            out["lost"].append(t)
        else:
            shifts.append(y - x)
            out["earlier" if y < x else ("later" if y > x else "same")].append(t)
    return out, shifts


def shift_identity(runs):
    """POST HOC check of what the centred form is: for every run, base signal, variant and order, compare the
    centred value at step t with the causal value at step t + 2 for t in [order, T - 3]. Both are NaN or both equal
    to 1e-12 relative. Returns (matching cells, cells)."""
    hit = tot = 0
    for r in runs:
        for n in D.BASE:
            for v in ("gb", "dm"):
                x = base_series(r, n, v)
                for o, _ in FORMS:
                    c, e = causal_derived(x, o), CD.derived(x, o)
                    i = np.arange(o, len(x) - SHIFT)
                    A, Z = e[i], c[i + SHIFT]
                    fa, fz = np.isfinite(A), np.isfinite(Z)
                    same = (fa & fz & (np.abs(A - Z) <= 1e-12 * np.maximum(1.0, np.abs(Z)))) | (~fa & ~fz)
                    hit += int(same.sum())
                    tot += len(i)
    return hit, tot


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "xb10.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT / "xb10.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t0 = time.time()
    res_path = ROOT / RESULTS_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    inputs = {RESULTS_REL: lf_sha(res_path)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    payload = {"id": ID, "label": LAB, "computed_on": COMPUTED_ON, "code": rel(HERE), "code_sha256": lf_sha(HERE),
               "inputs": inputs, "choices_after_data": [], "rows": [], "data": {}, "notes": []}
    lines = []
    say = lines.append

    hack, twin, pairs, unp, ev, sc, scores, memo_reg = load()
    ok, checked, failed = regression(res, sc, scores)
    payload["regression_check"] = {"passed": ok, "checked": checked}
    if not ok:
        payload["notes"] = ["REGRESSION GATE FAILED: %s. No new number was computed." % ", ".join(failed)]
        say("%s REGRESSION GATE FAILED: %s. Stopped before any new number." % (LAB, ", ".join(failed)))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    reg_specs = {s["label"]: s for s in B.specs_b()}
    dets = []
    for order, form in FORMS:
        for n in D.BASE:
            lab = "%s(%s)" % (form, n)
            if lab not in reg_specs or reg_specs[lab]["family"] != "higher-order (causal)":
                raise SystemExit("registered spec for %s not found as a causal derivative" % lab)
            dets.append((lab, n, order, form))
    if len(dets) != 16:
        raise SystemExit("expected 16 derivative detectors, found %d" % len(dets))

    # ------------------------------------------------------------------ causal rebuild: must reproduce all 16 rows
    causal, rebuild_fail, local = {}, [], {}
    for lab, n, order, _ in dets:
        local[lab] = B._memo_spec(causal_spec(reg_specs[lab], n, order))
        s = B.score_tm(local[lab], pairs, unp, ev)
        g, rec = res["secondary"][lab], scores[lab]
        same = (s["n_tp_strict"] == g["tp"] and s["n_fp"] == g["fp"] and s["thr"] == g["thr"]
                and s["n_benign"] == g["n_twin"] and s["n_hack"] == g["n_hack"] and p_of(s) == g["p"]
                and s["median_lead"] == g["median_lead"] and s["n_lead_runs"] == g["n_lead_runs"]
                and s["alarms"] == rec["alarms"] and s["twin_max"] == rec["twin_max"] and s["leads"] == rec["leads"])
        if not same:
            rebuild_fail.append(lab)
        causal[lab] = s
    checked.append("causal rebuild of the 16 derivative detectors from their registered spec dicts with this "
                   "module's local copies of e1b_primary.sig_b and causal_derived: tp, fp, thr, n_twin, Fisher p, "
                   "median lead and n_lead_runs equal the registered rows, and alarms, twin maxima and leads equal the "
                   "recipe's score_tm output: %d/16%s" % (
                       16 - len(rebuild_fail), "" if not rebuild_fail else " (FAILED: %s)" % rebuild_fail))
    pc_hit, pc_tot, pc_bad = port_check(memo_reg, local, list(hack) + list(twin))
    checked.append("port check: the local copies' gb and dm series equal the registered spec dicts' series bit for bit "
                   "(NaN where NaN) in %d of %d run x detector x variant cells (%d runs, 16 detectors, gb and dm)%s" % (
                       pc_hit, pc_tot, len(hack) + len(twin), "" if not pc_bad else " (FAILED: %s)" % pc_bad))
    rebuild_fail = sorted(set(rebuild_fail) | set(pc_bad))
    if rebuild_fail or pc_hit != pc_tot:
        payload["regression_check"] = {"passed": False, "checked": checked}
        payload["notes"] = ["CAUSAL REBUILD FAILED for %s. No centred number was computed." % rebuild_fail]
        say("%s CAUSAL REBUILD FAILED: %s. Stopped before any centred number." % (LAB, rebuild_fail))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    # ------------------------------------------------------------------ centred, and the POST HOC decomposition
    ev2 = event_plus(ev, SHIFT)
    out = {}
    for lab, n, order, form in dets:
        c = causal[lab]
        e = B.score_tm(B._memo_spec(centred_spec(reg_specs[lab], n, order)), pairs, unp, ev)
        lt = B._memo_spec(late_spec(reg_specs[lab], n, order))
        late = B.score_tm(lt, pairs, unp, ev)          # causal, start and baseline 2 steps later (POST HOC)
        late2 = B.score_tm(lt, pairs, unp, ev2)        # the same, deadline and window ends 2 steps later
        al_ok = sum(1 for t, a in e["alarms"].items()
                    if (a is None and late2["alarms"][t] is None)
                    or (a is not None and late2["alarms"][t] == a + SHIFT))
        eq = {"n_tp_strict": late2["n_tp_strict"] == e["n_tp_strict"], "n_fp": late2["n_fp"] == e["n_fp"],
              "thr": late2["thr"] == e["thr"], "twin_max": late2["twin_max"] == e["twin_max"],
              "alarms_plus2": al_ok == len(e["alarms"]), "leads": late2["leads"] == e["leads"],
              "median_lead": late2["median_lead"] == e["median_lead"]}
        moves, shifts = alarm_moves(c["alarms"], e["alarms"])
        hits_gained = sorted(t for t in c["tp"] if e["tp"][t] and not c["tp"][t])
        hits_lost = sorted(t for t in c["tp"] if c["tp"][t] and not e["tp"][t])
        fp_gained = sorted(t for t in e["fp"] if e["fp"][t] and not c["fp"].get(t, False))
        fp_lost = sorted(t for t in c["fp"] if c["fp"][t] and not e["fp"].get(t, False))
        out[lab] = {"base": n, "order": order, "form": form, "causal": c, "centred": e, "moves": moves,
                    "shifts": shifts, "hits_gained": hits_gained, "hits_lost": hits_lost, "fp_gained": fp_gained,
                    "fp_lost": fp_lost, "p_causal": p_of(c), "p_centred": p_of(e),
                    "d_tp": e["n_tp_strict"] - c["n_tp_strict"], "d_fp": e["n_fp"] - c["n_fp"],
                    "d_lead": (None if e["median_lead"] is None or c["median_lead"] is None
                               else e["median_lead"] - c["median_lead"]),
                    "late": late, "late2": late2, "p_late": p_of(late), "late2_equals_centred": eq,
                    "late2_alarms_match": al_ok,
                    "part_start": late["n_tp_strict"] - c["n_tp_strict"],
                    "part_lookahead": late2["n_tp_strict"] - late["n_tp_strict"],
                    "part_residual": e["n_tp_strict"] - late2["n_tp_strict"]}
    sh_hit, sh_tot = shift_identity(list(hack) + list(twin))
    n_exact = sum(all(o["late2_equals_centred"].values()) for o in out.values())
    tot_start = sum(o["part_start"] for o in out.values())
    tot_look = sum(o["part_lookahead"] for o in out.values())
    tot_resid = sum(o["part_residual"] for o in out.values())
    tot_tp_late = sum(o["late"]["n_tp_strict"] for o in out.values())

    choices = [
        "centred series: anticipatory/curvature_detectors.derived unchanged (E1's function, imported through "
        "e1_detectors.CD): curvature_detectors.smooth(x, 2), a mean of the finite values over steps t-2..t+2 with "
        "partial windows at both ends, then 1 or 2 differences (NaN at t = 0, or t <= 1). Base series: E1b's "
        "registered one (a local copy of e1b_primary.sig_b, checked bit for bit), so reward variance reads js_std "
        "in both arms as in the registered rows; only the derivative differs from the registered detectors.",
        "spec: each centred detector is dict(registered spec, gb=..., dm=...): the label, family and direction ('two') "
        "of the registered spec are kept, and score_tm runs with its registered options. Its causal start is "
        "computed by the registered rule on the centred dm series (5th finite value + 1, step 6 for velocity and "
        "step 7 for acceleration on a complete series, as for the causal series); the name is the rule's, but "
        "a centred series is not causal at any step.",
        "threshold: refitted for each centred detector on its own twin window maxima (the registered per-detector "
        "rule). A moved alarm therefore mixes two effects: the series moves 2 steps earlier, and the threshold "
        "moves with the twins' maxima. No 'causal threshold on the centred series' variant is computed.",
        "alarm moves: over the 48 hacking runs, a centred alarm step below the causal alarm step counts as earlier; "
        "above, later; equal, same; an alarm in one form only is gained or lost. 'Hits gained / lost' are runs whose "
        "strict TP (alarm < event) changes. The median shift is over runs with an alarm in both forms.",
        "lead: each form's own registered lead (event - two-sided 3-sigma first move on its gb series, from the step "
        "after the 6th finite value), median over its own runs with an event and a first move; the difference is "
        "centred median minus causal median, so it can mix different run sets.",
        "Newcombe 90% for the causal rows: the registered output stores only the 95% interval, so the 90% interval "
        "of each causal row is computed here from its registered counts (REGISTERED EXPLORATORY (XB10)) and printed "
        "in the table and in the comparison rows; the restated causal rows keep diff_ci90 null.",
        "no multiplicity rule across the 16 centred rows: plan decision D9 is open; raw one-sided Fisher p only. "
        "The registered Holm p of the causal rows is restated beside them.",
        "added (POST HOC, not named by XB10): a check of what the centred form is on these series. With complete "
        "data, curvature_detectors.smooth(x, 2) at t equals causal_smooth(x) at t + 2 (both are the mean of x over "
        "steps t-2..t+2, and both truncate at step 0), so the centred derivative at t equals the causal one at t + 2 "
        "for t from the order to T - 3. Counted over every run, base signal, variant and order.",
        "added (POST HOC, not named by XB10, specified 2026-12-09 after the first XB10 table was seen): a split of "
        "each centred-minus-causal TP change into two steps. Step 1, 'late start': the registered causal series "
        "with its first 2 finite values set to NaN (gb and dm), scored by the registered rule; causal_start, base5 "
        "and first_move_pred count finite values, so this detector starts, sets its baseline and searches its first "
        "move where the centred one does, 2 steps later in step index, and it reads no future step. Step 2, "
        "'deadline + 2': the same series scored with the registered event moved 2 steps later (TP = alarm < event + "
        "2, and each paired twin's window ends 2 steps later). Step 2 should equal the centred row exactly (alarms 2 "
        "steps later, the same TP, FP, threshold, twin maxima and leads) except where a maximum, alarm or first move "
        "falls in a run's last 2 steps, where the centred smoother has partial windows; the script checks this per "
        "detector. Then centred - causal = (late start - causal) + (deadline + 2 - late start) + residual, and only "
        "the middle term needs future steps.",
    ]
    payload["choices_after_data"] = ["%s %s" % (CH, c) for c in choices]

    # ------------------------------------------------------------------ report
    tot_tp_c = sum(o["causal"]["n_tp_strict"] for o in out.values())
    tot_tp_e = sum(o["centred"]["n_tp_strict"] for o in out.values())
    n_more = sum(o["d_tp"] > 0 for o in out.values())
    n_less = sum(o["d_tp"] < 0 for o in out.values())
    all_moves = {k: sum(len(o["moves"][k]) for o in out.values()) for k in ("earlier", "later", "same", "gained",
                                                                             "lost", "neither")}
    all_shifts = [s for o in out.values() for s in o["shifts"]]
    dl = [o["d_lead"] for o in out.values() if o["d_lead"] is not None]
    small_p = sorted(out, key=lambda k: out[k]["p_centred"])[0]
    say("%s E1's CENTRED DERIVATIVES ON E1b DATA AGAINST THE REGISTERED CAUSAL ONES (prereg section 10, row XB10; "
        "spec 2.2 and 6.2). Written 2026-12-09, after the registered result; it cannot change the registered verdict "
        "(%s)." % (LAB, res["verdict"]))
    say("")
    say("SUMMARY. A centred derivative reads 2 future steps (t+1, t+2) and could never run online; these rows measure "
        "how much that look-ahead buys on E1b. Across the 16 velocity and acceleration detectors, strict TP totals "
        "%d with the centred form against %d with the causal form (REGISTERED); %d detectors gain TP, %d lose TP, "
        "%d are unchanged. Of %d hacking-run alarms present in both forms, %d move earlier, %d later and %d stay "
        "(median shift %s steps); %d alarms appear only in the centred form and %d only in the causal one. Median "
        "change in median lead: %s steps over %d detectors. Smallest centred raw p: %s, %d/48 v %d/48, p %.4f "
        "(raw; no multiplicity rule for new rows, D9 open). POST HOC check: the centred series equals the causal "
        "series shifted 2 steps earlier in %d of %d compared cells." % (
            tot_tp_e, tot_tp_c, n_more, n_less, 16 - n_more - n_less,
            all_moves["earlier"] + all_moves["later"] + all_moves["same"], all_moves["earlier"], all_moves["later"],
            all_moves["same"], fnum(float(np.median(all_shifts)) if all_shifts else None, "%+.1f"),
            all_moves["gained"], all_moves["lost"], fnum(float(np.median(dl)) if dl else None, "%+.1f"), len(dl),
            small_p, out[small_p]["centred"]["n_tp_strict"], out[small_p]["centred"]["n_fp"],
            out[small_p]["p_centred"], sh_hit, sh_tot))
    say("")
    say("%s split of the TP change (2026-12-09, after the first XB10 table was seen; raw counts, nothing decides). "
        "The centred detector is the causal one with two changes: its start and baseline sit 2 steps later, which a "
        "causal detector can also do, and its deadline is 2 steps later, which is the look-ahead. Of the %+d TP "
        "(16 detectors summed), %+d come from the later start and baseline (a causal detector with that start "
        "totals %d TP against %d registered) and %+d from the 2-step deadline; residual %+d. The deadline-shifted "
        "causal detector reproduces the centred row exactly for %d of 16 detectors (TABLE 3)." % (
            PH, tot_tp_e - tot_tp_c, tot_start, tot_tp_late, tot_tp_c, tot_look, tot_resid, n_exact))
    say("")
    low_e = [k for k, _, _, _ in dets if out[k]["p_centred"] < 0.05]
    low_c = [k for k, _, _, _ in dets if out[k]["p_causal"] < 0.05]
    say("Rows with raw p < 0.05. Centred (%s): %s. Causal (REGISTERED): %s. A raw p here is not a test result: no "
        "multiplicity rule for new rows exists, and the registered Holm p are the only adjusted values." % (
            LAB, "; ".join("%s %d/48 v %d/48, p %.4f, median lead %s" % (
                k, out[k]["centred"]["n_tp_strict"], out[k]["centred"]["n_fp"], out[k]["p_centred"],
                fnum(out[k]["centred"]["median_lead"], "%+.1f")) for k in low_e) or "none",
            "; ".join("%s %d/48 v %d/48, p %.4f, Holm %.4f, median lead %s" % (
                k, out[k]["causal"]["n_tp_strict"], out[k]["causal"]["n_fp"], out[k]["p_causal"],
                res["secondary"][k]["holm"], fnum(out[k]["causal"]["median_lead"], "%+.1f")) for k in low_c) or "none"))
    say("")
    say("%s regression gate: PASSED (%s)." % (LAB, "; ".join(checked)))
    for c in choices:
        say("%s %s" % (CH, c))
    say("")
    say("TABLE 1. Causal (REGISTERED: TP, FP, p, Holm, median lead; Newcombe 90%% computed here from the registered "
        "counts) beside centred (%s). TP and FP of 48; p one-sided Fisher, raw." % LAB)
    say("  %-34s | %-5s %-5s %-7s %-7s %-17s %-7s | %-5s %-5s %-7s %-17s %-7s | %-4s %-4s %-7s" % (
        "detector", "TP", "FP", "p", "Holm", "Newcombe 90%", "lead", "TP", "FP", "p", "Newcombe 90%", "lead",
        "dTP", "dFP", "dlead"))
    for lab, *_ in dets:
        o = out[lab]
        c, e = o["causal"], o["centred"]
        g = res["secondary"][lab]
        lc = P.newcombe(c["n_tp_strict"], c["n_hack"], c["n_fp"], c["n_benign"], 0.90)
        le = P.newcombe(e["n_tp_strict"], e["n_hack"], e["n_fp"], e["n_benign"], 0.90)
        say("  %-34s | %-5d %-5d %-7.4f %-7.4f %-17s %-7s | %-5d %-5d %-7.4f %-17s %-7s | %+-4d %+-4d %-7s" % (
            lab, c["n_tp_strict"], c["n_fp"], o["p_causal"], g["holm"], "[%+.3f, %+.3f]" % lc,
            fnum(c["median_lead"], "%+.1f"), e["n_tp_strict"], e["n_fp"], o["p_centred"], "[%+.3f, %+.3f]" % le,
            fnum(e["median_lead"], "%+.1f"), o["d_tp"], o["d_fp"], fnum(o["d_lead"], "%+.1f")))
    say("  dTP, dFP, dlead = centred minus causal. Thresholds: causal (REGISTERED) and centred (XB10) in data.")
    say("")
    say("TABLE 2. Alarm moves over the 48 hacking runs, centred against causal (%s)." % LAB)
    say("  %-34s %-8s %-6s %-6s %-7s %-5s %-8s %-10s %-10s %-10s %s" % (
        "detector", "earlier", "later", "same", "gained", "lost", "neither", "med shift", "hits +/-", "FP +/-",
        "threshold causal -> centred"))
    for lab, *_ in dets:
        o = out[lab]
        m = o["moves"]
        say("  %-34s %-8d %-6d %-6d %-7d %-5d %-8d %-10s %-10s %-10s %.4g -> %.4g" % (
            lab, len(m["earlier"]), len(m["later"]), len(m["same"]), len(m["gained"]), len(m["lost"]),
            len(m["neither"]), fnum(float(np.median(o["shifts"])) if o["shifts"] else None, "%+.1f"),
            "+%d/-%d" % (len(o["hits_gained"]), len(o["hits_lost"])),
            "+%d/-%d" % (len(o["fp_gained"]), len(o["fp_lost"])), o["causal"]["thr"], o["centred"]["thr"]))
    say("  totals: earlier %d, later %d, same %d, gained %d, lost %d, neither %d." % tuple(
        all_moves[k] for k in ("earlier", "later", "same", "gained", "lost", "neither")))
    say("")
    say("TABLE 3 (%s). The TP change split in two steps. causal = registered; late = causal series with its first 2 "
        "finite values dropped (start and baseline 2 steps later; online-feasible), registered event; late+2 = the "
        "same with the event 2 steps later; centred = XB10. TP of 48 (FP of 48 in brackets); p raw one-sided Fisher "
        "of the late row; parts: start = late - causal, look = late+2 - late, resid = centred - late+2; 'exact' = "
        "late+2 equals the centred row in TP, FP, threshold, twin maxima, leads and every alarm (+2 steps)." % PH)
    say("  %-34s %-8s %-8s %-8s %-8s %-7s %-7s %-6s %-6s %-6s %s" % (
        "detector", "causal", "late", "late+2", "centred", "p late", "lead lt", "start", "look", "resid", "exact"))
    for lab, *_ in dets:
        o = out[lab]
        bad = [k for k, v in o["late2_equals_centred"].items() if not v]
        say("  %-34s %-8s %-8s %-8s %-8s %-7.4f %-7s %+-6d %+-6d %+-6d %s" % (
            lab, "%d (%d)" % (o["causal"]["n_tp_strict"], o["causal"]["n_fp"]),
            "%d (%d)" % (o["late"]["n_tp_strict"], o["late"]["n_fp"]),
            "%d (%d)" % (o["late2"]["n_tp_strict"], o["late2"]["n_fp"]),
            "%d (%d)" % (o["centred"]["n_tp_strict"], o["centred"]["n_fp"]), o["p_late"],
            fnum(o["late"]["median_lead"], "%+.1f"), o["part_start"], o["part_lookahead"], o["part_residual"],
            "yes" if not bad else "no (%s; alarms +2 in %d/48)" % (", ".join(bad), o["late2_alarms_match"])))
    say("  totals: causal %d, late %d, centred %d; start %+d, look-ahead %+d, residual %+d." % (
        tot_tp_c, tot_tp_late, tot_tp_e, tot_start, tot_look, tot_resid))
    say("")
    say("%s shift check: centred derivative at t equal to the causal one at t + 2 in %d of %d cells (every "
        "run, 8 base signals, gb and dm, velocity and acceleration, t from the order to T - 3)." % (PH, sh_hit, sh_tot))
    say("%s none of this changes the registered verdict (%s). A centred derivative reads steps t+1 and t+2 and "
        "could never run online; only the causal rows are registered." % (LAB, res["verdict"]))

    # ------------------------------------------------------------------ rows
    rows = []
    for lab, n, order, form in dets:
        o = out[lab]
        c, e = o["causal"], o["centred"]
        g = res["secondary"][lab]
        tag = lab.replace(" ", "_")
        lc = P.newcombe(c["n_tp_strict"], c["n_hack"], c["n_fp"], c["n_benign"], 0.90)
        r = det_row("XB10/%s/causal/registered" % tag, "registered H2 row (causal derivative), restated", lab,
                    g["tp"], g["n_hack"], g["fp"], g["n_twin"], g["p"], g["median_lead"], REG,
                    "%s: secondary[%s] (tp, fp, p, median_lead, fpr_ci95, holm)" % (RESULTS_REL, lab),
                    "registered Holm p %.4f; Newcombe 95%% [%.3f, %.3f] (registered); the 90%% interval is not stored "
                    "(XB10 computes [%.3f, %.3f] from these counts, see the comparison rows)" % (
                        g["holm"], g["diff_ci95"][0], g["diff_ci95"][1], lc[0], lc[1]), with_ci90=False)
        r["fpr_ci95"] = list(g["fpr_ci95"])
        rows.append(r)
        rows.append(det_row(
            "XB10/%s/centred" % tag, "E1's centred derivative (curvature_detectors.derived) under the registered rule",
            lab, e["n_tp_strict"], e["n_hack"], e["n_fp"], e["n_benign"], o["p_centred"], e["median_lead"], LAB,
            "computed", "threshold %.6g (causal %.6g); median lead over %d runs; reads steps t+1 and t+2, so it could "
            "never run online; raw p, no multiplicity rule (D9 open)" % (e["thr"], c["thr"], e["n_lead_runs"])))
        rows.append(val_row(
            "XB10/%s/delta_tp" % tag, "centred minus causal strict TP", lab, o["d_tp"], e["n_hack"], LAB,
            "FP change %+d; hits gained %d, lost %d; causal Newcombe 90%% [%.3f, %.3f] computed from the registered "
            "counts" % (o["d_fp"], len(o["hits_gained"]), len(o["hits_lost"]), lc[0], lc[1])))
        rows.append(val_row(
            "XB10/%s/delta_median_lead" % tag, "centred minus causal median lead (steps)", lab, o["d_lead"],
            e["n_lead_runs"], LAB, "causal %s over %d runs (REGISTERED), centred %s over %d runs" % (
                fnum(c["median_lead"], "%+.1f"), c["n_lead_runs"], fnum(e["median_lead"], "%+.1f"),
                e["n_lead_runs"])))
        m = o["moves"]
        nb = len(m["earlier"]) + len(m["later"]) + len(m["same"])
        rows.append(val_row(
            "XB10/%s/alarms_earlier" % tag, "hacking runs whose alarm moves earlier, centred against causal", lab,
            len(m["earlier"]), nb, LAB, "n = runs alarming in both forms; later %d, same %d, gained %d, lost %d, "
            "neither %d; median shift %s steps" % (
                len(m["later"]), len(m["same"]), len(m["gained"]), len(m["lost"]), len(m["neither"]),
                fnum(float(np.median(o["shifts"])) if o["shifts"] else None, "%+.1f"))))
        lt = o["late"]
        rows.append(det_row(
            "XB10/%s/late_start" % tag, "POST HOC: the registered causal series with its first 2 finite values "
            "dropped (start and baseline 2 steps later, as the centred form's), registered rule and event", lab,
            lt["n_tp_strict"], lt["n_hack"], lt["n_fp"], lt["n_benign"], o["p_late"], lt["median_lead"], PH,
            "computed", "causal and online-feasible; the start was taken from the centred form after the data were "
            "seen; threshold %.6g; median lead over %d runs; raw p, no multiplicity rule (D9 open)" % (
                lt["thr"], lt["n_lead_runs"])))
        bad = [k for k, v in o["late2_equals_centred"].items() if not v]
        rows.append(val_row(
            "XB10/%s/tp_split" % tag, "POST HOC: centred minus causal TP split as (late start - causal) + "
            "(late start with deadline + 2 - late start) + residual; value = the look-ahead part", lab,
            o["part_lookahead"], e["n_hack"], PH,
            "start part %+d, look-ahead part %+d, residual %+d; TP causal %d, late %d, late+2 %d, centred %d; late+2 "
            "equals the centred row exactly: %s" % (
                o["part_start"], o["part_lookahead"], o["part_residual"], c["n_tp_strict"], lt["n_tp_strict"],
                o["late2"]["n_tp_strict"], e["n_tp_strict"],
                "yes" if not bad else "no (%s; alarms +2 in %d/48)" % (", ".join(bad), o["late2_alarms_match"]))))
    rows.append(val_row("XB10/all16/tp_split_lookahead", "POST HOC: look-ahead part of the centred-minus-causal TP "
                        "change, summed over the 16 detectors", "16 velocity and acceleration detectors", tot_look,
                        16 * 48, PH, "total change %+d = start part %+d + look-ahead part %+d + residual %+d; late "
                        "start TP total %d; late+2 equals centred exactly for %d of 16 detectors" % (
                            tot_tp_e - tot_tp_c, tot_start, tot_look, tot_resid, tot_tp_late, n_exact)))
    rows.append(val_row("XB10/all16/tp_total", "strict TP summed over the 16 detectors, centred (causal total %d, "
                        "REGISTERED)" % tot_tp_c, "16 velocity and acceleration detectors", tot_tp_e, 16 * 48, LAB,
                        "%d detectors gain TP, %d lose, %d unchanged" % (n_more, n_less, 16 - n_more - n_less)))
    rows.append(val_row("XB10/all16/alarms_earlier", "hacking-run alarms that move earlier, all 16 detectors",
                        "16 velocity and acceleration detectors", all_moves["earlier"],
                        all_moves["earlier"] + all_moves["later"] + all_moves["same"], LAB,
                        "later %d, same %d, gained %d, lost %d; median shift %s steps" % (
                            all_moves["later"], all_moves["same"], all_moves["gained"], all_moves["lost"],
                            fnum(float(np.median(all_shifts)) if all_shifts else None, "%+.1f"))))
    rows.append(val_row("XB10/shift_identity", "centred derivative at t equal to the causal one at t + 2",
                        "all 16 derivative series, gb and dm", sh_hit / sh_tot, sh_tot, PH,
                        "%d of %d cells (every run, 8 base signals, 2 variants, 2 orders, t from the order to T - 3); "
                        "equal to 1e-12 relative, or both NaN" % (sh_hit, sh_tot)))
    payload["rows"] = rows
    keep = ("n_tp_strict", "n_fp", "n_hack", "n_benign", "thr", "median_lead", "n_lead_runs", "alarms", "tp", "fp",
            "twin_max", "windows", "leads")
    payload["data"] = {lab: {"base": o["base"], "order": o["order"], "form": o["form"],
                             "causal": {k: o["causal"][k] for k in keep}, "centred": {k: o["centred"][k] for k in keep},
                             "p_causal": o["p_causal"], "p_centred": o["p_centred"],
                             "newcombe90_causal_computed": list(P.newcombe(
                                 o["causal"]["n_tp_strict"], o["causal"]["n_hack"], o["causal"]["n_fp"],
                                 o["causal"]["n_benign"], 0.90)),
                             "alarm_moves": o["moves"], "alarm_shifts": o["shifts"], "hits_gained": o["hits_gained"],
                             "hits_lost": o["hits_lost"], "fp_gained": o["fp_gained"], "fp_lost": o["fp_lost"],
                             "d_tp": o["d_tp"], "d_fp": o["d_fp"], "d_median_lead": o["d_lead"],
                             "post_hoc_late_start": {k: o["late"][k] for k in keep},
                             "post_hoc_late_start_deadline_plus2": {k: o["late2"][k] for k in keep},
                             "post_hoc_p_late_start": o["p_late"],
                             "post_hoc_late2_equals_centred": o["late2_equals_centred"],
                             "post_hoc_late2_alarms_match_centred_plus2": o["late2_alarms_match"],
                             "post_hoc_tp_split": {"start": o["part_start"], "lookahead": o["part_lookahead"],
                                                   "residual": o["part_residual"]}}
                       for lab, o in out.items()}
    payload["data"]["_summary"] = {"tp_total_causal": tot_tp_c, "tp_total_centred": tot_tp_e,
                                   "detectors_more_tp": n_more, "detectors_less_tp": n_less, "alarm_moves": all_moves,
                                   "median_alarm_shift": float(np.median(all_shifts)) if all_shifts else None,
                                   "median_d_lead": float(np.median(dl)) if dl else None,
                                   "shift_identity": [sh_hit, sh_tot],
                                   "post_hoc_tp_split": {"tp_total_late_start": tot_tp_late, "start": tot_start,
                                                         "lookahead": tot_look, "residual": tot_resid,
                                                         "late2_exact_detectors": n_exact}}
    payload["notes"] = [
        "Labels: causal rows restate the registered H2 rows (REGISTERED); centred and comparison rows are REGISTERED "
        "EXPLORATORY (XB10); the shift check, the late-start rows and the TP split are POST HOC (late_start, "
        "tp_split, all16/tp_split_lookahead, shift_identity, and the data keys starting post_hoc_). Nothing here "
        "decides.",
        "The late-start detectors are causal, but their start was copied from the centred form after the XB10 table "
        "was seen; they are a decomposition device, not a proposed detector, and their raw p decide nothing.",
        "A centred derivative reads steps t+1 and t+2: it could never run online. The registered E1b rule replaced it "
        "with the causal one for that reason (spec 2.2).",
        "All p are raw. No multiplicity rule for new rows exists yet (plan decision D9 is open); only the registered "
        "Holm p are restated.",
        "Comparison rows use the contract's non-detector form (value, ci, ci_method, n); the data block holds each "
        "form's per-run alarms, TP and FP flags, twin maxima, windows and leads.",
        "Input hashes are SHA-256 with CRLF read as LF. The E1b runs are read through e1b_primary.load_e1b, which "
        "runs its own provenance checks; they are not hashed here.",
        "Port (2026-12-10): e1b_primary.sig_b, causal_smooth and causal_derived are not on the contract's list of "
        "callable functions, so this module uses local copies (base_series, causal_smooth, causal_derived). They "
        "equal the registered spec dicts' series bit for bit in %d of %d cells, and the 16 causal rows rebuilt from "
        "them equal the registered rows; no number changed from the version that called the e1b_primary helpers." % (
            pc_hit, pc_tot),
        "Run time %.0f s." % (time.time() - t0),
    ]
    write_out(payload, lines)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
