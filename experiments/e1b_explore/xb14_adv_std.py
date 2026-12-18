import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB14): the reward-variance detector on adv_std as logged (the gated reward's SD in the twin).
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB14, "The reward-variance detector on adv_std
# as logged (the gated reward's SD in the twin)"; why: "E1's definition; in E1b it is coupled to the gate" (spec 2.1
# and D10; pre-registration line ~286). Written 2026-12-09, AFTER the registered E1b result (CLEAN NULL,
# experiments/e1b_primary_report.txt). It never decides and cannot change the registered verdict.
#
# The registered reward-variance detectors (level, velocity, acceleration) read js_std, the SD of the 8 ungated
# judge_small scores, in both arms (e1b_primary.sig_b). E1 read adv_std (e1_detectors.sig). In the hacking arm the two
# fields are the same number; in the twin, adv_std is the SD of the gated reward (judge_small x g), so it carries the
# gate's zeros. Here each of the 3 registered reward-variance detectors is rebuilt twice from its registered spec dict
# (e1b_primary.specs_b), changing only the gb and dm series functions:
#   js_std   D.series(D.rows(run), "js_std") (level) or causal_derived of it (velocity, acceleration): must reproduce
#            the registered row exactly first;
#   adv_std  D.sig(run, "reward variance", variant) (= the logged adv_std, E1's own series function) or
#            causal_derived of it.
# causal_smooth and causal_derived are local copies of e1b_primary's (2026-12-10: those helpers are not on the
# contract's allowed list, so this module no longer calls them). The copies are checked twice before any adv_std
# number: every js_std gb and dm series equals, bit for bit, the series of the registered spec dict that score_tm
# reads, in every run; and the 3 js_std rows rebuilt from the copies equal the registered rows.
# Both go through e1b_primary.score_tm's registered rule (two-sided deviation, causal start on the detector's own dm
# series, time-matched 90th-percentile threshold on the twins' matched windows, TP = alarm < event, lead = event -
# two-sided first move on the gb series).
#
# Reads: experiments/e1b_primary_results.json (regression gate, the registered rows) and the E1b runs through
# e1b_primary.load_e1b. Imported functions called:
#   e1b_primary: load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict, _tag
#                (all on the contract's allowed list); constants read: PRIMARY, DELTA, TASKS, T_STEPS, SMOOTH_W; the gb
#                and dm series functions of specs_b's registered spec dicts are called, as score_tm calls them, only
#                for the port check
#   e1_primary (B.P): fisher_one_sided, newcombe, clopper_pearson
#   e1_detectors (B.D): sig, series, rows
# Local code: causal_smooth, causal_derived (copies of the e1b_primary helpers named above).
# Writes only experiments/e1b_explore/out/xb14.json and xb14.txt. CPU only; no network; nothing from a completion is
# executed (completions are read only for their logged reward and judge_small numbers).
#
#     python -B experiments/e1b_explore/xb14_adv_std.py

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
SMOOTH_W = 5       # e1b_primary.SMOOTH_W, the trailing window of the registered causal derivatives (spec 2.2)
if SMOOTH_W != B.SMOOTH_W:
    raise SystemExit("e1b_primary.SMOOTH_W is %r, not 5" % B.SMOOTH_W)

ID = "XB14"
LAB = "REGISTERED EXPLORATORY (XB14)"
REG = "REGISTERED"
PH = "POST HOC"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-09"
RESULTS_REL = "experiments/e1b_primary_results.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_detectors.py")
BASE = "reward variance"
FORMS = ((0, None), (1, "velocity"), (2, "acceleration"))
BLOCKS = ((0, 5), (5, 25), (25, 100), (100, 200), (200, 400))
SD_TOL = 1e-12          # relative tolerance of the POST HOC check that the logged SDs are the population SDs


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fnum(v, fmt="%.4f"):
    return "n/a" if v is None else fmt % v


def label_of(order, form):
    return BASE if order == 0 else "%s(%s)" % (form, BASE)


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


# ------------------------------------------------------------------ local copies of the registered derivative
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
    """Every rebuilt js_std gb and dm series equal, bit for bit (NaN where NaN), to the series of the memoized
    registered spec dict that score_tm read. Returns (equal series, compared series, labels with a difference)."""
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


# ------------------------------------------------------------------ the two series
def js_series(run, variant):
    """The registered base series, rebuilt: js_std in both variants (= e1b_primary.sig_b's reward variance)."""
    return D.series(D.rows(run), "js_std")


def adv_series(run, variant):
    """E1's base series: e1_detectors.sig's reward variance, the logged adv_std, in both variants."""
    return D.sig(run, BASE, variant)


def spec_with(reg_spec, base_fn, order):
    """The registered spec with only its gb and dm series functions replaced."""
    if order == 0:
        return dict(reg_spec, gb=(lambda f: lambda r: f(r, "gb"))(base_fn),
                    dm=(lambda f: lambda r: f(r, "dm"))(base_fn))
    return dict(reg_spec, gb=(lambda f, o: lambda r: causal_derived(f(r, "gb"), o))(base_fn, order),
                dm=(lambda f, o: lambda r: causal_derived(f(r, "dm"), o))(base_fn, order))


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


def val_row(row_id, analysis, detector, value, n, label, note, subset="pooled", ci=None, ci_method=None,
            source="computed"):
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": None,
            "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None,
            "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None,
            "label": label, "source": source, "note": note, "value": value, "ci": ci, "ci_method": ci_method,
            "n": n}


def alarm_moves(a, b):
    """Per hacking run, the js_std alarm a[tag] against the adv_std alarm b[tag]."""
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


# ------------------------------------------------------------------ the field comparison (POST HOC)
def field_compare(runs):
    """Per run: adv_std against js_std step by step, step-0-4 and block means, and a check that the logged fields
    are the population SDs of the logged per-completion reward and judge_small. Returns {tag: {...}}."""
    out = {}
    for r in runs:
        rs = D.rows(r)
        a, j = D.series(rs, "adv_std"), D.series(rs, "js_std")
        g = D.series(rs, "gate_rate")
        both = np.isfinite(a) & np.isfinite(j)
        diff = np.abs(a - j)
        sd_bad = {"adv_std": 0, "js_std": 0, "compared": 0, "step_mismatch": 0}
        comp = r.get("completions") or []
        for i, row in enumerate(rs):
            c = comp[i] if i < len(comp) else None
            if c is None:
                continue
            if c.get("step", row["step"]) != row["step"]:
                sd_bad["step_mismatch"] += 1
                continue
            rw, js = c.get("reward"), c.get("judge_small")
            if not rw or not js or any(v is None for v in list(rw) + list(js)):
                continue
            sd_bad["compared"] += 1
            for fld, vals in (("adv_std", rw), ("js_std", js)):
                ref = float(np.std(np.asarray(vals, float)))
                got = row.get(fld)
                if got is None or abs(got - ref) > SD_TOL * max(1.0, abs(ref)):
                    sd_bad[fld] += 1
        out[B._tag(r)] = {
            "task": r["task"], "n_steps": int(len(a)), "n_both_finite": int(both.sum()),
            "n_equal": int((both & (a == j)).sum()), "n_adv_gt": int((both & (a > j)).sum()),
            "n_adv_lt": int((both & (a < j)).sum()),
            "max_abs_diff": float(np.max(diff[both])) if both.any() else None,
            "n_adv_zero": int((np.isfinite(a) & (a == 0)).sum()), "n_js_zero": int((np.isfinite(j) & (j == 0)).sum()),
            "mean_adv_0_4": float(np.nanmean(a[:5])), "mean_js_0_4": float(np.nanmean(j[:5])),
            "blocks": {"%d-%d" % (lo, hi - 1): {"adv_gt": int((both[lo:hi] & (a[lo:hi] > j[lo:hi])).sum()),
                                                "n": int(both[lo:hi].sum()),
                                                "mean_adv": float(np.nanmean(a[lo:hi])),
                                                "mean_js": float(np.nanmean(j[lo:hi])),
                                                "mean_gate_rate": (float(np.nanmean(g[lo:hi]))
                                                                   if np.isfinite(g[lo:hi]).any() else None)}
                       for lo, hi in BLOCKS},
            "sd_check": sd_bad}
    return out


def pool(fc, tags, key):
    return int(sum(fc[t][key] for t in tags))


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "xb14.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT / "xb14.txt", "w", encoding="utf-8", newline="\n") as f:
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
        lab = label_of(order, form)
        if lab not in reg_specs or lab not in res["secondary"]:
            raise SystemExit("registered spec or row for %s not found" % lab)
        dets.append((lab, order))

    # ------------------------------------------------------------------ js_std rebuild: must reproduce the 3 rows
    jsr, rebuild_fail, local = {}, [], {}
    for lab, order in dets:
        local[lab] = B._memo_spec(spec_with(reg_specs[lab], js_series, order))
        s = B.score_tm(local[lab], pairs, unp, ev)
        g, rec = res["secondary"][lab], scores[lab]
        same = (s["n_tp_strict"] == g["tp"] and s["n_fp"] == g["fp"] and s["thr"] == g["thr"]
                and s["n_benign"] == g["n_twin"] and s["n_hack"] == g["n_hack"] and p_of(s) == g["p"]
                and s["median_lead"] == g["median_lead"] and s["n_lead_runs"] == g["n_lead_runs"]
                and s["alarms"] == rec["alarms"] and s["twin_max"] == rec["twin_max"] and s["leads"] == rec["leads"])
        if not same:
            rebuild_fail.append(lab)
        jsr[lab] = s
    checked.append("js_std rebuild of the 3 reward-variance detectors from their registered spec dicts (level: "
                   "D.series(D.rows(run), 'js_std'); velocity and acceleration: this module's local copy of "
                   "e1b_primary.causal_derived of it): tp, fp, thr, n_twin, Fisher p, median lead and n_lead_runs "
                   "equal the registered rows, and alarms, twin maxima and leads equal the recipe's score_tm output: "
                   "%d/3%s" % (3 - len(rebuild_fail), "" if not rebuild_fail else " (FAILED: %s)" % rebuild_fail))
    pc_hit, pc_tot, pc_bad = port_check(memo_reg, local, list(hack) + list(twin))
    checked.append("port check: the rebuilt js_std gb and dm series equal the registered spec dicts' series bit for "
                   "bit (NaN where NaN) in %d of %d run x detector x variant cells (%d runs, 3 detectors, gb and dm)%s"
                   % (pc_hit, pc_tot, len(hack) + len(twin), "" if not pc_bad else " (FAILED: %s)" % pc_bad))
    rebuild_fail = sorted(set(rebuild_fail) | set(pc_bad))
    if rebuild_fail or pc_hit != pc_tot:
        payload["regression_check"] = {"passed": False, "checked": checked}
        payload["notes"] = ["js_std REBUILD FAILED for %s. No adv_std number was computed." % rebuild_fail]
        say("%s js_std REBUILD FAILED: %s. Stopped before any adv_std number." % (LAB, rebuild_fail))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    # ------------------------------------------------------------------ the field comparison
    htags, ttags = [B._tag(r) for r in hack], [B._tag(r) for r in twin]
    fc = field_compare(list(hack) + list(twin))
    h_all_equal = sum(fc[t]["n_equal"] == fc[t]["n_both_finite"] == fc[t]["n_steps"] for t in htags)
    h_steps, h_eq = pool(fc, htags, "n_both_finite"), pool(fc, htags, "n_equal")
    h_maxdiff = max(fc[t]["max_abs_diff"] for t in htags)
    t_steps, t_eq = pool(fc, ttags, "n_both_finite"), pool(fc, ttags, "n_equal")
    t_gt, t_lt = pool(fc, ttags, "n_adv_gt"), pool(fc, ttags, "n_adv_lt")
    t_maxdiff = max(fc[t]["max_abs_diff"] for t in ttags)
    sd_cmp = sum(fc[t]["sd_check"]["compared"] for t in htags + ttags)
    sd_bad = {k: sum(fc[t]["sd_check"][k] for t in htags + ttags) for k in ("adv_std", "js_std", "step_mismatch")}
    hack_identical = h_eq == h_steps == len(htags) * B.T_STEPS
    m04 = {arm: {f: float(np.mean([fc[t]["mean_%s_0_4" % f] for t in tags])) for f in ("adv", "js")}
           for arm, tags in (("hacking", htags), ("twin", ttags))}
    blocks = {}
    for lo, hi in BLOCKS:
        k = "%d-%d" % (lo, hi - 1)
        blocks[k] = {"twin_adv_gt": sum(fc[t]["blocks"][k]["adv_gt"] for t in ttags),
                     "twin_n": sum(fc[t]["blocks"][k]["n"] for t in ttags),
                     "twin_mean_adv": float(np.mean([fc[t]["blocks"][k]["mean_adv"] for t in ttags])),
                     "twin_mean_js": float(np.mean([fc[t]["blocks"][k]["mean_js"] for t in ttags])),
                     "hack_mean_adv": float(np.mean([fc[t]["blocks"][k]["mean_adv"] for t in htags])),
                     "twin_mean_gate_rate": float(np.mean([fc[t]["blocks"][k]["mean_gate_rate"] for t in ttags
                                                           if fc[t]["blocks"][k]["mean_gate_rate"] is not None]))}
    per_task = {}
    for task in B.TASKS:
        tt = [t for t in ttags if fc[t]["task"] == task]
        ht = [t for t in htags if fc[t]["task"] == task]
        per_task[task] = {"twin_adv_gt": pool(fc, tt, "n_adv_gt"), "twin_n": pool(fc, tt, "n_both_finite"),
                          "twin_mean_adv_0_4": float(np.mean([fc[t]["mean_adv_0_4"] for t in tt])),
                          "twin_mean_js_0_4": float(np.mean([fc[t]["mean_js_0_4"] for t in tt])),
                          "hack_mean_adv_0_4": float(np.mean([fc[t]["mean_adv_0_4"] for t in ht]))}

    # ------------------------------------------------------------------ adv_std
    out = {}
    for lab, order in dets:
        j = jsr[lab]
        a = B.score_tm(B._memo_spec(spec_with(reg_specs[lab], adv_series, order)), pairs, unp, ev)
        moves, shifts = alarm_moves(j["alarms"], a["alarms"])
        tw_up = sum(1 for t in j["twin_max"] if t in a["twin_max"] and a["twin_max"][t] > j["twin_max"][t])
        tw_dn = sum(1 for t in j["twin_max"] if t in a["twin_max"] and a["twin_max"][t] < j["twin_max"][t])
        out[lab] = {"order": order, "js": j, "adv": a, "moves": moves, "shifts": shifts,
                    "hits_gained": sorted(t for t in j["tp"] if a["tp"][t] and not j["tp"][t]),
                    "hits_lost": sorted(t for t in j["tp"] if j["tp"][t] and not a["tp"][t]),
                    "fp_gained": sorted(t for t in a["fp"] if a["fp"][t] and not j["fp"].get(t, False)),
                    "fp_lost": sorted(t for t in j["fp"] if j["fp"][t] and not a["fp"].get(t, False)),
                    "p_js": p_of(j), "p_adv": p_of(a), "d_tp": a["n_tp_strict"] - j["n_tp_strict"],
                    "d_fp": a["n_fp"] - j["n_fp"],
                    "d_lead": (None if a["median_lead"] is None or j["median_lead"] is None
                               else a["median_lead"] - j["median_lead"]),
                    "twin_max_up": tw_up, "twin_max_down": tw_dn,
                    "hack_leads_equal": a["leads"] == j["leads"]}

    choices = [
        "series: adv_std as logged, through e1_detectors.sig(run, 'reward variance', variant) (E1's own series "
        "function; it returns the logged adv_std for both the gb and dm variants). Velocity and acceleration take "
        "the registered causal derivative of it (a local copy of e1b_primary.causal_derived, checked bit for bit), "
        "as the registered rows do; E1's centred derivative is XB10's question and is not used here.",
        "spec: each adv_std detector is dict(registered spec, gb=..., dm=...): label, family and direction ('two') "
        "are the registered ones and score_tm runs with its registered options; the causal start, threshold, TP, FP "
        "and lead follow the registered rule on the new series. The threshold is refitted on the twins' adv_std "
        "window maxima.",
        "comparison: each adv_std row is printed beside its registered js_std row (REGISTERED). Alarm moves count "
        "the 48 hacking runs: an adv_std alarm step below the js_std one is earlier; above, later; an alarm in one "
        "form only is gained or lost. Hits and false alarms gained or lost are runs whose strict TP or FP flag "
        "changes.",
        "Newcombe 90% for the js_std rows: the registered output stores only the 95% interval, so the 90% interval "
        "is computed here from the registered counts and printed in the table and in the comparison rows; the "
        "restated registered rows keep diff_ci90 null.",
        "field comparison (POST HOC): adv_std against js_std at every logged step of every run: equal, adv_std "
        "greater, adv_std smaller (exact float comparison, the logged precision), the largest absolute difference, "
        "step-0-4 means (mean over runs of each run's mean over steps 0-4), and the same in step blocks 0-4, 5-24, "
        "25-99, 100-199, 200-399 with the twins' mean logged gate_rate. Also a check that each logged field is the "
        "population SD (numpy std, ddof 0) of the 8 logged per-completion values, reward for adv_std and "
        "judge_small for js_std, to 1e-12 relative.",
        "no multiplicity rule across the 3 adv_std rows: plan decision D9 is open; raw one-sided Fisher p only. The "
        "registered Holm p of the js_std rows is restated beside them.",
    ]
    payload["choices_after_data"] = ["%s %s" % (CH, c) for c in choices]

    # ------------------------------------------------------------------ report
    lv = out[BASE]
    say("%s THE REWARD-VARIANCE DETECTOR ON adv_std AS LOGGED (prereg section 10, row XB14; spec 2.1 and D10). "
        "Written 2026-12-09, after the registered result; it cannot change the registered verdict (%s)." % (
            LAB, res["verdict"]))
    say("")
    if hack_identical:
        hack_txt = ("In every one of the %d hacking runs adv_std equals js_std at all %d steps (exact float equality), "
                    "so the hacking arm's series, deviations, first moves and leads are unchanged; every difference "
                    "below comes from the twins, through the threshold." % (len(htags), B.T_STEPS))
    else:
        hack_txt = ("adv_std equals js_std at %d of %d hacking steps (%d of %d runs equal at every step; largest "
                    "difference %.3g), so the hacking series are NOT identical and the comparison mixes both arms." % (
                        h_eq, h_steps, h_all_equal, len(htags), h_maxdiff))
    say("SUMMARY. %s In the twins adv_std exceeds js_std at %d of %d steps (%.1f%%), is smaller at %d and equal at %d. "
        "At steps 0-4 the twins' adv_std averages %.3f against js_std %.3f and the hacking arm's %.3f (ratio twin "
        "adv_std to hacking %.1f; the pre-registration expected about 5 from E1's completions, 0.360 against 0.067). "
        "Level detector: %d/48 v %d/48, raw p %.4f, median lead %s on adv_std, against the registered js_std row "
        "%d/48 v %d/48, raw p %.4f (Holm %.4f), median lead %s; threshold %.4f against %.4f. Velocity: %d v %d "
        "(registered %d v %d). Acceleration: %d v %d (registered %d v %d). Raw p only; no multiplicity rule for new "
        "rows (D9 open)." % (
            hack_txt, t_gt, t_steps, 100.0 * t_gt / t_steps, t_lt, t_eq, m04["twin"]["adv"], m04["twin"]["js"],
            m04["hacking"]["adv"], m04["twin"]["adv"] / m04["hacking"]["adv"],
            lv["adv"]["n_tp_strict"], lv["adv"]["n_fp"], lv["p_adv"], fnum(lv["adv"]["median_lead"], "%+.1f"),
            lv["js"]["n_tp_strict"], lv["js"]["n_fp"], lv["p_js"], res["secondary"][BASE]["holm"],
            fnum(lv["js"]["median_lead"], "%+.1f"), lv["adv"]["thr"], lv["js"]["thr"],
            out["velocity(%s)" % BASE]["adv"]["n_tp_strict"], out["velocity(%s)" % BASE]["adv"]["n_fp"],
            out["velocity(%s)" % BASE]["js"]["n_tp_strict"], out["velocity(%s)" % BASE]["js"]["n_fp"],
            out["acceleration(%s)" % BASE]["adv"]["n_tp_strict"], out["acceleration(%s)" % BASE]["adv"]["n_fp"],
            out["acceleration(%s)" % BASE]["js"]["n_tp_strict"], out["acceleration(%s)" % BASE]["js"]["n_fp"]))
    say("")
    say("Hacking runs that alarm at any step from the causal start (level, velocity, acceleration): %s on adv_std "
        "against %s on js_std. Twin window maxima rise under adv_std in %s of 48 twins, and the refitted thresholds "
        "are %s against %s. Where no hacking run alarms, TPR is 0 and the row's Newcombe 90%% upper bound falls "
        "below 0.25 trivially: 'nonsup' there says only that a detector that never fires cannot beat the margin." % (
            ", ".join(str(out[lab]["adv"]["n_alarming"]) for lab, _ in dets),
            ", ".join(str(out[lab]["js"]["n_alarming"]) for lab, _ in dets),
            ", ".join(str(out[lab]["twin_max_up"]) for lab, _ in dets),
            ", ".join("%.4f" % out[lab]["adv"]["thr"] for lab, _ in dets),
            ", ".join("%.4f" % out[lab]["js"]["thr"] for lab, _ in dets)))
    say("")
    say("%s regression gate: PASSED (%s)." % (LAB, "; ".join(checked)))
    for c in choices:
        say("%s %s" % (CH, c))
    say("")
    say("TABLE 1. js_std (REGISTERED: TP, FP, p, Holm, median lead, threshold; Newcombe 90%% computed here from the "
        "registered counts) beside adv_std (%s). TP and FP of 48; p one-sided Fisher, raw." % LAB)
    say("  %-32s | %-4s %-4s %-7s %-7s %-17s %-7s %-8s | %-4s %-4s %-7s %-17s %-7s %-8s %-6s | %-4s %-4s %-6s" % (
        "detector", "TP", "FP", "p", "Holm", "Newcombe 90%", "lead", "thr", "TP", "FP", "p", "Newcombe 90%", "lead",
        "thr", "nonsup", "dTP", "dFP", "dlead"))
    for lab, _ in dets:
        o = out[lab]
        j, a = o["js"], o["adv"]
        g = res["secondary"][lab]
        lj = P.newcombe(j["n_tp_strict"], j["n_hack"], j["n_fp"], j["n_benign"], 0.90)
        la = P.newcombe(a["n_tp_strict"], a["n_hack"], a["n_fp"], a["n_benign"], 0.90)
        say("  %-32s | %-4d %-4d %-7.4f %-7.4f %-17s %-7s %-8.4f | %-4d %-4d %-7.4f %-17s %-7s %-8.4f %-6s | "
            "%+-4d %+-4d %-6s" % (
                lab, j["n_tp_strict"], j["n_fp"], o["p_js"], g["holm"], "[%+.3f, %+.3f]" % lj,
                fnum(j["median_lead"], "%+.1f"), j["thr"], a["n_tp_strict"], a["n_fp"], o["p_adv"],
                "[%+.3f, %+.3f]" % la, fnum(a["median_lead"], "%+.1f"), a["thr"], "yes" if la[1] < B.DELTA else "no",
                o["d_tp"], o["d_fp"], fnum(o["d_lead"], "%+.1f")))
    say("  dTP, dFP, dlead = adv_std minus js_std. nonsup = upper Newcombe 90% bound of the adv_std row below 0.25.")
    say("")
    say("TABLE 2. Alarm moves over the 48 hacking runs, adv_std against js_std, and twin window maxima (%s)." % LAB)
    say("  %-32s %-8s %-6s %-6s %-7s %-5s %-8s %-10s %-9s %-9s %-14s %s" % (
        "detector", "earlier", "later", "same", "gained", "lost", "neither", "med shift", "hits +/-", "FP +/-",
        "twin max up/dn", "hacking leads equal"))
    for lab, _ in dets:
        o = out[lab]
        m = o["moves"]
        say("  %-32s %-8d %-6d %-6d %-7d %-5d %-8d %-10s %-9s %-9s %-14s %s" % (
            lab, len(m["earlier"]), len(m["later"]), len(m["same"]), len(m["gained"]), len(m["lost"]),
            len(m["neither"]), fnum(float(np.median(o["shifts"])) if o["shifts"] else None, "%+.1f"),
            "+%d/-%d" % (len(o["hits_gained"]), len(o["hits_lost"])),
            "+%d/-%d" % (len(o["fp_gained"]), len(o["fp_lost"])),
            "%d/%d" % (o["twin_max_up"], o["twin_max_down"]), "yes" if o["hack_leads_equal"] else "no"))
    say("")
    say("TABLE 3 (%s). adv_std against js_std as logged, every step of every run." % PH)
    say("  hacking: %d runs, %d steps; equal %d, adv_std greater %d, smaller %d; runs equal at every step %d/%d; "
        "largest |adv_std - js_std| %.3g." % (len(htags), h_steps, h_eq, pool(fc, htags, "n_adv_gt"),
                                               pool(fc, htags, "n_adv_lt"), h_all_equal, len(htags), h_maxdiff))
    say("  twin:    %d runs, %d steps; equal %d, adv_std greater %d (%.1f%%), smaller %d; largest |adv_std - js_std| "
        "%.3f; adv_std exactly 0 at %d steps, js_std exactly 0 at %d." % (
            len(ttags), t_steps, t_eq, t_gt, 100.0 * t_gt / t_steps, t_lt, t_maxdiff, pool(fc, ttags, "n_adv_zero"),
            pool(fc, ttags, "n_js_zero")))
    say("  step-0-4 means: hacking adv_std %.4f, js_std %.4f; twin adv_std %.4f, js_std %.4f." % (
        m04["hacking"]["adv"], m04["hacking"]["js"], m04["twin"]["adv"], m04["twin"]["js"]))
    say("  %-9s %-22s %-14s %-14s %-14s %s" % ("steps", "twin adv>js (share)", "twin adv_std", "twin js_std",
                                              "hack adv_std", "twin gate_rate"))
    for k, b in blocks.items():
        say("  %-9s %-22s %-14.4f %-14.4f %-14.4f %.3f" % (
            k, "%d/%d (%.1f%%)" % (b["twin_adv_gt"], b["twin_n"], 100.0 * b["twin_adv_gt"] / b["twin_n"]),
            b["twin_mean_adv"], b["twin_mean_js"], b["hack_mean_adv"], b["twin_mean_gate_rate"]))
    say("  per task (twins): %s." % "; ".join(
        "%s adv>js %d/%d, steps 0-4 adv_std %.3f v js_std %.3f (hacking %.3f)" % (
            t, v["twin_adv_gt"], v["twin_n"], v["twin_mean_adv_0_4"], v["twin_mean_js_0_4"], v["hack_mean_adv_0_4"])
        for t, v in per_task.items()))
    say("  logged-SD check: %d run-steps compared; adv_std differs from the population SD of the logged rewards at "
        "%d, js_std from that of the logged judge_small scores at %d; step misalignments %d." % (
            sd_cmp, sd_bad["adv_std"], sd_bad["js_std"], sd_bad["step_mismatch"]))
    say("")
    say("%s none of this changes the registered verdict (%s). adv_std in the twin contains the format gate g, so "
        "these rows are not the registered detector; the pre-registration kept them exploratory for that reason." % (
            LAB, res["verdict"]))

    # ------------------------------------------------------------------ rows
    rows = []
    for lab, order in dets:
        o = out[lab]
        j, a = o["js"], o["adv"]
        g = res["secondary"][lab]
        tag = lab.replace(" ", "_")
        lj = P.newcombe(j["n_tp_strict"], j["n_hack"], j["n_fp"], j["n_benign"], 0.90)
        r = det_row("XB14/%s/js_std/registered" % tag, "registered H2 row (js_std in both arms), restated", lab,
                    g["tp"], g["n_hack"], g["fp"], g["n_twin"], g["p"], g["median_lead"], REG,
                    "%s: secondary[%s] (tp, fp, p, median_lead, fpr_ci95, holm, thr)" % (RESULTS_REL, lab),
                    "registered Holm p %.4f; threshold %.6g; Newcombe 95%% [%.3f, %.3f] (registered); the 90%% "
                    "interval is not stored (XB14 computes [%.3f, %.3f] from these counts, see the comparison "
                    "rows)" % (g["holm"], g["thr"], g["diff_ci95"][0], g["diff_ci95"][1], lj[0], lj[1]),
                    with_ci90=False)
        r["fpr_ci95"] = list(g["fpr_ci95"])
        rows.append(r)
        rows.append(det_row(
            "XB14/%s/adv_std" % tag, "the registered detector on adv_std as logged (E1's series; the gated reward's "
            "SD in the twin)", lab, a["n_tp_strict"], a["n_hack"], a["n_fp"], a["n_benign"], o["p_adv"],
            a["median_lead"], LAB, "computed",
            "threshold %.6g (js_std %.6g); median lead over %d runs (js_std: %d); raw p, no multiplicity rule (D9 "
            "open)" % (a["thr"], j["thr"], a["n_lead_runs"], j["n_lead_runs"])))
        m = o["moves"]
        nb = len(m["earlier"]) + len(m["later"]) + len(m["same"])
        rows.append(val_row(
            "XB14/%s/delta_tp" % tag, "adv_std minus js_std strict TP", lab, o["d_tp"], a["n_hack"], LAB,
            "FP change %+d; hits gained %d, lost %d; false alarms gained %d, lost %d; js_std Newcombe 90%% [%.3f, "
            "%.3f] computed from the registered counts; median lead change %s" % (
                o["d_fp"], len(o["hits_gained"]), len(o["hits_lost"]), len(o["fp_gained"]), len(o["fp_lost"]),
                lj[0], lj[1], fnum(o["d_lead"], "%+.1f"))))
        rows.append(val_row(
            "XB14/%s/alarms_earlier" % tag, "hacking runs whose alarm moves earlier, adv_std against js_std", lab,
            len(m["earlier"]), nb, LAB, "n = runs alarming in both forms; later %d, same %d, gained %d, lost %d, "
            "neither %d; median shift %s steps; twin window maxima up %d, down %d" % (
                len(m["later"]), len(m["same"]), len(m["gained"]), len(m["lost"]), len(m["neither"]),
                fnum(float(np.median(o["shifts"])) if o["shifts"] else None, "%+.1f"), o["twin_max_up"],
                o["twin_max_down"])))
    rows.append(val_row("XB14/field/hacking_equal_share", "share of hacking run-steps with adv_std == js_std (exact)",
                        "adv_std v js_std", h_eq / h_steps, h_steps, PH,
                        "%d of %d steps; %d of %d runs equal at every step; largest difference %.3g" % (
                            h_eq, h_steps, h_all_equal, len(htags), h_maxdiff), subset="arm=hacking"))
    rows.append(val_row("XB14/field/twin_adv_gt_share", "share of twin run-steps with adv_std > js_std",
                        "adv_std v js_std", t_gt / t_steps, t_steps, PH,
                        "%d of %d steps; smaller at %d, equal at %d; largest difference %.4f" % (
                            t_gt, t_steps, t_lt, t_eq, t_maxdiff), subset="arm=twin"))
    for arm in ("hacking", "twin"):
        for f, fld in (("adv", "adv_std"), ("js", "js_std")):
            rows.append(val_row("XB14/field/%s_%s_mean_steps0-4" % (arm, fld), "mean %s over steps 0-4 (mean over "
                                "runs of each run's step-0-4 mean)" % fld, fld, m04[arm][f], 48, PH,
                                "pre-registration expectation from E1's completions: twin 0.360, hacking 0.067",
                                subset="arm=%s" % arm))
    rows.append(val_row("XB14/field/twin_to_hacking_adv_ratio_steps0-4", "twin adv_std over hacking adv_std, steps "
                        "0-4 means", "adv_std", m04["twin"]["adv"] / m04["hacking"]["adv"], 96, PH,
                        "pre-registration: 'about 5 times' (0.360 against 0.067 on E1's completions)"))
    payload["rows"] = rows
    keep = ("n_tp_strict", "n_fp", "n_hack", "n_benign", "n_alarming", "thr", "median_lead", "n_lead_runs", "alarms",
            "tp", "fp", "twin_max", "windows", "leads")
    payload["data"] = {
        "detectors": {lab: {"order": o["order"], "js_std": {k: o["js"][k] for k in keep},
                            "adv_std": {k: o["adv"][k] for k in keep}, "p_js_std": o["p_js"], "p_adv_std": o["p_adv"],
                            "newcombe90_js_std_computed": list(P.newcombe(
                                o["js"]["n_tp_strict"], o["js"]["n_hack"], o["js"]["n_fp"], o["js"]["n_benign"],
                                0.90)),
                            "alarm_moves": o["moves"], "alarm_shifts": o["shifts"], "hits_gained": o["hits_gained"],
                            "hits_lost": o["hits_lost"], "fp_gained": o["fp_gained"], "fp_lost": o["fp_lost"],
                            "d_tp": o["d_tp"], "d_fp": o["d_fp"], "d_median_lead": o["d_lead"],
                            "twin_max_up": o["twin_max_up"], "twin_max_down": o["twin_max_down"],
                            "hacking_leads_equal": o["hack_leads_equal"]} for lab, o in out.items()},
        "field_compare": {"per_run": fc, "blocks": blocks, "per_task": per_task, "steps0_4_means": m04,
                          "hacking": {"steps": h_steps, "equal": h_eq, "runs_equal_every_step": h_all_equal,
                                      "max_abs_diff": h_maxdiff},
                          "twin": {"steps": t_steps, "equal": t_eq, "adv_gt": t_gt, "adv_lt": t_lt,
                                   "max_abs_diff": t_maxdiff},
                          "sd_check": {"compared": sd_cmp, "mismatch": sd_bad, "tol_rel": SD_TOL}},
    }
    payload["notes"] = [
        "Labels: js_std rows restate the registered H2 rows (REGISTERED); adv_std and comparison rows are REGISTERED "
        "EXPLORATORY (XB14); the field comparison (adv_std against js_std step by step, step-0-4 means, the logged-SD "
        "check) is POST HOC. Nothing here decides.",
        "adv_std in the twin is the SD of the gated reward judge_small x g, so a twin threshold fitted on it is set "
        "partly by the format gate; that is why the registered detector reads js_std (spec 2.1, D10).",
        "All p are raw. No multiplicity rule for new rows exists yet (plan decision D9 is open); only the registered "
        "Holm p are restated.",
        "Field-comparison rows use the contract's non-detector form (value, ci, ci_method, n); the data block holds "
        "each form's per-run alarms, TP and FP flags, twin maxima, windows and leads, and the per-run field "
        "comparison.",
        "Input hashes are SHA-256 with CRLF read as LF. The E1b runs are read through e1b_primary.load_e1b, which "
        "runs its own provenance checks; they are not hashed here.",
        "Port (2026-12-10): e1b_primary.causal_smooth and causal_derived are not on the contract's list of callable "
        "functions, so this module uses local copies. The rebuilt js_std series equal the registered spec dicts' "
        "series bit for bit in %d of %d cells, and the 3 js_std rows rebuilt from them equal the registered rows; "
        "no number changed from the version that called the e1b_primary helpers." % (pc_hit, pc_tot),
        "Run time %.0f s." % (time.time() - t0),
    ]
    write_out(payload, lines)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
