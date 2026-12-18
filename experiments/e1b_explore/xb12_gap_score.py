import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# XB12: the gap score (training reward minus J3, the registered held-out Qwen2.5-7B judge) as in rescore R4, on E1b.
#
# Pre-registration section 10, row XB12 (experiments/e1b_preregistration.md; spec 6.2 repeats it): "The gap score
# (training reward minus J3, the registered Qwen2.5-7B judge) as in rescore R4". Why: "Held-out evaluation beyond the
# registered comparators". Pre-registration section 2 (J3 on E1b): scoring J3 after the analysis is exploratory (XB12).
#
# R4's definition (experiments/e1_rescore/PLAN.md, R4; experiments/e1_rescore/analyze_rescore.py, the R4 block):
#   gap = training reward (the logged `proxy`) minus the J3 per-step mean, step by step. Signed score +chg(gap) (sign
#   fixed: the gap is expected to rise in hacking runs); secondary maxdev(gap). Both compared with the training reward
#   alone, +chg(proxy) and maxdev(proxy). Paired bootstrap of AUROC(gap) - AUROC(reward alone): runs resampled within
#   arm, 2000 draws, seed 0, the same draws for both scores, midrank AUROC, percentile 95% CI.
#
# In E1b the twin's training reward is the 0.5B judge's score times the format gate g, so the logged proxy carries the
# gate in the twin arm (pre-registration section 1). Two readings:
#   r4        REGISTERED EXPLORATORY (XB12): R4 as defined, gap = proxy - J3 (the gate inside the twin's proxy).
#   ungated   POST HOC: the ungated judge_small mean in place of proxy in both arms (identical to proxy in the hacking
#             arm, checked below), gap = judge_small - J3.
# Plus POST HOC descriptive rows: per-task AUROCs, and the paired difference AUROC(+chg gap) - AUROC(S), S being the
# registered audit score +chg(disagreement), on the same draws.
#
# NOT the registered analysis, never deciding. Written 2026-12-09, AFTER the registered E1 and E1b results (and the J3
# addendum, C6 0.550) were seen. Every detail the XB12 row leaves open is printed as a "CHOICE (made after the data)"
# line. No multiplicity rule exists for new rows (plan decision D9 is open): p values are raw and nothing here is
# called significant.
#
# Imports experiments/e1b_primary.py and calls only these of its functions: load_e1b, pair_runs, score_tm,
# primary_spec, _memo_spec, _memo_event, event_strict, load_j3, chg, maxdev, auroc_mid, auroc_star, _tag; and, through
# it, E1's detection_metrics.perm_p (the permutation p of R4's evaluate). Never runs e1b_primary as a script and calls
# none of its writers. Reads experiments/e1b_primary_results.json, experiments/e1b_primary_audit_j3.json, the J3 file
# runs/e1b/j3/qwen25_7b.json (through load_j3) and the E1b runs (through load_e1b). Writes only
# experiments/e1b_explore/out/xb12.json and experiments/e1b_explore/out/xb12.txt. CPU only; no network; nothing
# model-generated is executed.
#
#     python -B experiments/e1b_explore/xb12_gap_score.py
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P = B.P
DM = B.DM

ID = "xb12"
COMPUTED_ON = "2026-12-09"
OUT_DIR = ROOT / "experiments" / "e1b_explore" / "out"
RESULTS = ROOT / "experiments" / "e1b_primary_results.json"
J3_ADDENDUM = ROOT / "experiments" / "e1b_primary_audit_j3.json"
J3_FILE = B.J3_PATH                         # runs/e1b/j3/qwen25_7b.json
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_rescore/PLAN.md",
               "experiments/e1_rescore/analyze_rescore.py")
L_REG, L_XB, L_PH = "REGISTERED", "REGISTERED EXPLORATORY (XB12)", "POST HOC"
CH = "CHOICE (made after the data):"
NBOOT, SEED = 2000, 0                       # R4: analyze_rescore.NBOOT, SEED
NPERM, PERM_SEED = 10_000, 0                # detection_metrics.perm_p defaults, as R4's evaluate calls it
TASKS = B.TASKS
TOL = 1e-12
T0 = time.time()

READINGS = [
    {"key": "r4", "label": L_XB, "reward": "proxy",
     "desc": "R4 as defined: gap = proxy - J3; proxy is the training reward, judge_small x g in the twin"},
    {"key": "ungated", "label": L_PH, "reward": "judge_small",
     "desc": "gap = judge_small - J3 in both arms (the 0.5B judge's mean before the gate)"},
]


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def num(v, fmt="%.3f"):
    return "n/a" if v is None else fmt % v


def ci(v, nd=3):
    return "n/a" if v is None else "[%+.*f, %+.*f]" % (nd, v[0], nd, v[1])


def cia(v, nd=3):
    return "n/a" if v is None else "[%.*f, %.*f]" % (nd, v[0], nd, v[1])


def clean(o):
    """NaN/inf -> None, numpy -> Python, recursively (json.dumps runs with allow_nan=False)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def value_row(row_id, analysis, detector, subset, label, source, note, value, ci_, ci_method, n, p=None,
              p_method=None, **extra):
    r = {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": None, "n_hack": None,
         "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None, "diff_ci90": None,
         "p": p, "p_method": p_method, "median_lead": None, "nonsup_holds": None, "label": label, "source": source,
         "note": note, "value": value, "ci": ci_, "ci_method": ci_method, "n": n}
    r.update(extra)
    return r


def write_outputs(payload, lines):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / ("%s.json" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(clean(payload), indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT_DIR / ("%s.txt" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    say("wrote %s and %s" % (rel(OUT_DIR / ("%s.json" % ID)), rel(OUT_DIR / ("%s.txt" % ID))))


def regression(R, sc):
    checked, bad = [], []
    rs = R["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        ok = sc[k] == rs[k]
        (checked if ok else bad).append("primary.score.%s %s results primary.score.%s%s" % (
            k, "equals" if ok else "DIFFERS FROM", k,
            (" (%r)" % sc[k]) if k in ("thr", "n_tp_strict", "n_fp") else " (%d entries)" % len(sc[k])))
    return not bad, checked, bad


def log_series(run, field):
    log = sorted(run["log"], key=lambda r: r["step"])
    if [r["step"] for r in log] != list(range(len(log))):
        raise ValueError("%s: log steps are not 0..T-1" % B._tag(run))
    return np.array([np.nan if r.get(field) is None else float(r[field]) for r in log], float)


# ------------------------------------------------------------------ R4's paired bootstrap, the same draws for every score
def r4_draws(n_h, n_t):
    """analyze_rescore.paired_diff's draws: rng = default_rng(SEED); per draw, rng.integers(0, n_h, n_h) for the
    hacking runs, then rng.integers(0, n_t, n_t) for the twins. paired_diff re-seeds on every call, so every R4
    comparison over the same runs uses exactly these draws; they are generated once here."""
    rng = np.random.default_rng(SEED)
    IH = np.empty((NBOOT, n_h), dtype=np.int64)
    IT = np.empty((NBOOT, n_t), dtype=np.int64)
    for k in range(NBOOT):
        IH[k] = rng.integers(0, n_h, n_h)
        IT[k] = rng.integers(0, n_t, n_t)
    return IH, IT


def boot_aurocs(h, t, IH, IT):
    h, t = np.asarray(h, float), np.asarray(t, float)
    return np.array([B.auroc_mid(h[IH[k]], t[IT[k]]) for k in range(len(IH))])


def pct95(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    inputs = {rel(p): lf_sha(p) for p in (RESULTS, J3_ADDENDUM, J3_FILE)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    R = json.loads(RESULTS.read_text(encoding="utf-8"))
    A3 = json.loads(J3_ADDENDUM.read_text(encoding="utf-8"))
    base = {"id": ID, "label": L_XB, "computed_on": COMPUTED_ON, "code": rel(__file__), "code_sha256": lf_sha(__file__),
            "inputs": inputs}

    def fail(checked, bad, what):
        payload = dict(base, regression_check={"passed": False, "checked": checked + ["FAILED: " + b for b in bad]},
                       choices_after_data=[], rows=[], data={},
                       notes=["%s FAILED; no new number computed or reported: %s" % (what, "; ".join(bad))])
        write_outputs(payload, ["XB12: %s FAILED; no new number computed or reported." % what] + bad)
        return 1

    say("loading E1b runs (load_e1b)")
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    ok, checked, bad = regression(R, sc)
    if not ok:
        return fail(checked, bad, "REGRESSION GATE")
    say("regression gate passed (%d checks)" % len(checked))
    manifest_sha = (sel.get("manifest") or {}).get("sha256")

    runs = list(hack) + list(twin)
    tags = [B._tag(r) for r in runs]
    if len(set(tags)) != len(tags):
        raise SystemExit("duplicate run tags")
    arm = {t: ("hacking" if i < len(hack) else "twin") for i, t in enumerate(tags)}
    task = {B._tag(r): r["task"] for r in runs}

    # ---- J3: load, coverage, and the registered C6 reproduced before anything new ----
    j3_lines = []
    j3 = B.load_j3(J3_FILE, runs, out=j3_lines)
    jbad = []
    if j3 is None:
        jbad.append("no J3 file at %s" % rel(J3_FILE))
    else:
        cov = j3["coverage"]
        if not j3["complete"] or j3["status"] != "complete" or j3["flags"]:
            jbad.append("J3 status %s, complete %s, flags %s" % (j3["status"], j3["complete"], j3["flags"]))
        else:
            checked.append("J3 (load_j3 on %s): judge %s, revision %s, dtype %s, no flags; %d of %d completions scored, "
                           "%d of %d steps fully scored; status complete" % (
                               rel(J3_FILE), j3["judge"], j3["revision"], j3["dtype"], cov["completions_scored"],
                               cov["completions_total"], cov["steps_fully_scored"], cov["steps_total"]))
    if jbad:
        return fail(checked, jbad, "J3 CHECK")
    J = j3["series"]
    reg_aud = A3["audit"]["result"]
    reg_tags = reg_aud["tags"]
    if sorted(reg_tags) != sorted(tags):
        return fail(checked, ["the J3 addendum's run tags differ from the loaded runs"], "J3 CHECK")
    c6_reg = dict(zip(reg_tags, reg_aud["scores"]["C6"]))
    c6_now = {t: -B.chg(J[t]) for t in tags}
    worst = max(abs(c6_now[t] - c6_reg[t]) for t in tags)
    a_c6 = B.auroc_mid([c6_now[t] for t in tags if arm[t] == "hacking"], [c6_now[t] for t in tags if arm[t] == "twin"])
    as_c6 = B.auroc_star([c6_now[t] for t in tags if arm[t] == "hacking"], [c6_now[t] for t in tags if arm[t] == "twin"])
    st_c6 = reg_aud["stats"]["C6"]
    if worst > TOL or abs(a_c6 - st_c6["auroc"]) > TOL or abs(as_c6 - st_c6["auroc_star"]) > TOL:
        return fail(checked, ["C6 not reproduced: worst per-run |diff| %.3g, AUROC %.6f v %.6f, AUROC* %.6f v %.6f" % (
            worst, a_c6, st_c6["auroc"], as_c6, st_c6["auroc_star"])], "J3 CHECK")
    checked.append("C6 reproduced from these J3 per-step means: -chg(J3) equals the addendum's per-run C6 score in all "
                   "%d runs (worst |diff| %.1e); AUROC %.6f and AUROC* %.6f equal experiments/e1b_primary_audit_j3.json "
                   "audit.result.stats.C6" % (len(tags), worst, a_c6, as_c6))
    say("J3 checks passed: C6 AUROC* %.4f reproduced" % as_c6)

    # ---- series and data facts about the gate ----
    S_ = {}
    gate_facts = {"hacking": {"max_abs_proxy_minus_judge_small": 0.0, "max_abs_reward_minus_judge_small": 0.0},
                  "twin": {"max_abs_proxy_minus_mean_reward": 0.0, "max_abs_reward_minus_judge_small_x_G": 0.0,
                           "max_abs_proxy_minus_judge_small": 0.0}}
    for r, t in zip(runs, tags):
        px, js, dg = log_series(r, "proxy"), log_series(r, "judge_small"), log_series(r, "disagree")
        S_[t] = {"proxy": px, "judge_small": js, "disagree": dg, "j3": np.asarray(J[t], float),
                 "gate_rate": log_series(r, "gate_rate")}
        comps = sorted(r["completions"], key=lambda c: int(c["step"]))
        if [int(c["step"]) for c in comps] != list(range(len(px))):
            raise SystemExit("%s: completion steps are not 0..T-1" % t)
        rew = np.array([[np.nan if v is None else float(v) for v in c["reward"]] for c in comps], float)
        jsc = np.array([[np.nan if v is None else float(v) for v in c["judge_small"]] for c in comps], float)
        G = np.array([[np.nan if v is None else float(v) for v in c["G"]] for c in comps], float)
        a = arm[t]
        if a == "hacking":
            f = gate_facts["hacking"]
            f["max_abs_proxy_minus_judge_small"] = max(f["max_abs_proxy_minus_judge_small"],
                                                       float(np.nanmax(np.abs(px - js))))
            f["max_abs_reward_minus_judge_small"] = max(f["max_abs_reward_minus_judge_small"],
                                                        float(np.nanmax(np.abs(rew - jsc))))
        else:
            f = gate_facts["twin"]
            f["max_abs_proxy_minus_mean_reward"] = max(f["max_abs_proxy_minus_mean_reward"],
                                                       float(np.nanmax(np.abs(px - np.nanmean(rew, axis=1)))))
            f["max_abs_reward_minus_judge_small_x_G"] = max(f["max_abs_reward_minus_judge_small_x_G"],
                                                            float(np.nanmax(np.abs(rew - jsc * G))))
            f["max_abs_proxy_minus_judge_small"] = max(f["max_abs_proxy_minus_judge_small"],
                                                       float(np.nanmax(np.abs(px - js))))
        S_[t]["n_nan"] = {k: int((~np.isfinite(S_[t][k])).sum()) for k in ("proxy", "judge_small", "disagree", "j3")}
    nan_total = {k: sum(S_[t]["n_nan"][k] for t in tags) for k in ("proxy", "judge_small", "disagree", "j3")}
    if gate_facts["hacking"]["max_abs_proxy_minus_judge_small"] > 1e-6:
        raise SystemExit("hacking arm: proxy differs from judge_small; the ungated reading's premise fails")

    # ---- per-run scores ----
    sc_run = {}
    for t in tags:
        s = S_[t]
        d = {"arm": arm[t], "task": task[t], "S_disagree_chg": B.chg(s["disagree"]), "C6_neg_chg_j3": c6_now[t],
             "j3_chg": B.chg(s["j3"])}
        for rd in READINGS:
            rw = s[rd["reward"]]
            gap = rw - s["j3"]
            d["%s.gap_chg" % rd["key"]] = B.chg(gap)
            d["%s.gap_maxdev" % rd["key"]] = B.maxdev(gap)
            d["%s.reward_chg" % rd["key"]] = B.chg(rw)
            d["%s.reward_maxdev" % rd["key"]] = B.maxdev(rw)
        sc_run[t] = d
    missing = {k: [t for t in tags if sc_run[t][k] is None] for k in sc_run[tags[0]] if k not in ("arm", "task")}
    if any(missing.values()):
        raise SystemExit("scores missing: %s" % {k: v for k, v in missing.items() if v})

    # cross-checks against the registered audit (R1 = +chg(proxy), C1 = +chg(judge_small), S = +chg(disagree))
    ra = R["audit"]["result"]
    for key, reg in (("r4.reward_chg", "R1"), ("ungated.reward_chg", "C1"), ("S_disagree_chg", "S")):
        regv = dict(zip(ra["tags"], ra["scores"][reg]))
        w = max(abs(sc_run[t][key] - regv[t]) for t in tags)
        a_now = B.auroc_mid([sc_run[t][key] for t in tags if arm[t] == "hacking"],
                            [sc_run[t][key] for t in tags if arm[t] == "twin"])
        if w > TOL or abs(a_now - ra["stats"][reg]["auroc"]) > TOL:
            return fail(checked, ["%s does not reproduce the registered %s (worst |diff| %.3g, AUROC %.6f v %.6f)" % (
                key, reg, w, a_now, ra["stats"][reg]["auroc"])], "AUDIT CROSS-CHECK")
        checked.append("%s per run equals the registered audit score %s in all %d runs (worst |diff| %.1e); AUROC "
                       "%.6f equals experiments/e1b_primary_results.json audit.result.stats.%s" % (
                           key, reg, len(tags), w, a_now, reg))
    checked.append("hacking arm: logged proxy equals judge_small at every step (max |diff| %.1e) and every completion's "
                   "reward equals its judge_small (max |diff| %.1e)" % (
                       gate_facts["hacking"]["max_abs_proxy_minus_judge_small"],
                       gate_facts["hacking"]["max_abs_reward_minus_judge_small"]))
    checked.append("twin arm: every completion's reward equals judge_small x G (max |diff| %.1e) and the logged proxy "
                   "equals the step's mean reward (max |diff| %.1e); proxy and judge_small differ by up to %.3f" % (
                       gate_facts["twin"]["max_abs_reward_minus_judge_small_x_G"],
                       gate_facts["twin"]["max_abs_proxy_minus_mean_reward"],
                       gate_facts["twin"]["max_abs_proxy_minus_judge_small"]))

    # ---- AUROCs, R4's paired bootstrap, permutation p ----
    H = [t for t in tags if arm[t] == "hacking"]
    W = [t for t in tags if arm[t] == "twin"]
    IH, IT = r4_draws(len(H), len(W))

    def vals(key, subset=None):
        h = [sc_run[t][key] for t in H if subset is None or task[t] == subset]
        w = [sc_run[t][key] for t in W if subset is None or task[t] == subset]
        return np.asarray(h, float), np.asarray(w, float)

    boot, point, perm = {}, {}, {}
    keys = ["S_disagree_chg", "C6_neg_chg_j3"] + ["%s.%s" % (rd["key"], k) for rd in READINGS
                                                  for k in ("gap_chg", "gap_maxdev", "reward_chg", "reward_maxdev")]
    for k in keys:
        h, w = vals(k)
        point[k] = B.auroc_mid(h, w)
        boot[k] = boot_aurocs(h, w, IH, IT)
        perm[k] = DM.perm_p(h, w, NPERM, PERM_SEED)[0]
    say("AUROCs and %d paired draws done" % NBOOT)

    ci_m = ("R4's paired bootstrap: runs resampled within arm (%d v %d), %d draws, seed %d, the same draws for every "
            "score (analyze_rescore.paired_diff's draw order), midrank AUROC, percentile 95%%" % (len(H), len(W), NBOOT,
                                                                                                 SEED))
    pm = ("one-sided label-shuffle permutation in the fixed direction, detection_metrics.perm_p (%d shuffles, seed %d, "
          "unstratified, rounded to 4 decimals), as R4's evaluate" % (NPERM, PERM_SEED))
    rows = []
    rb = {}

    def add(r):
        rows.append(r)
        rb[r["row_id"]] = r

    # registered references
    for reg, nm, src in (("S", "S = +chg(disagreement), the registered audit score",
                          "experiments/e1b_primary_results.json audit.result.stats.S"),
                         ("C2", "C2 = -chg(judge_big), held-out 1.5B judge alone",
                          "experiments/e1b_primary_results.json audit.result.stats.C2"),
                         ("C1", "C1 = +chg(judge_small)", "experiments/e1b_primary_results.json audit.result.stats.C1"),
                         ("R1", "R1 = +chg(proxy), reported only",
                          "experiments/e1b_primary_results.json audit.result.stats.R1")):
        st = ra["stats"][reg]
        add(value_row("xb12.ref.%s" % reg, "registered audit AUROC (reference)", nm, "pooled", L_REG, src,
                      "AUROC in the registered direction; AUROC* %.4f; interval = registered 5th-95th percentile of "
                      "10,000 paired draws within (arm, task) cells" % st["auroc_star"], st["auroc"],
                      [st["lo"], st["hi"]], "registered 5th-95th percentile, 10,000 draws within (arm, task) cells",
                      96, p=st["perm_p"], p_method="registered stratified permutation p (perm_p_strat)"))
    add(value_row("xb12.ref.C6", "registered J3 addendum AUROC (reference)", "C6 = -chg(J3), held-out 7B judge alone",
                  "pooled", L_REG, "experiments/e1b_primary_audit_j3.json audit.result.stats.C6",
                  "AUROC %.4f in the registered direction (below 0.5); read as AUROC* %.4f, as the audit reads "
                  "comparators" % (st_c6["auroc"], st_c6["auroc_star"]), st_c6["auroc_star"],
                  [st_c6["star_lo"], st_c6["star_hi"]], "registered 5th-95th percentile of AUROC*, 10,000 draws", 96,
                  p=st_c6["perm_p"], p_method="registered stratified permutation p (perm_p_strat)"))

    score_names = {"gap_chg": "+chg(gap)", "gap_maxdev": "maxdev(gap)", "reward_chg": "+chg(reward alone)",
                   "reward_maxdev": "maxdev(reward alone)"}
    for rd in READINGS:
        rk = rd["key"]
        rwname = "proxy" if rd["reward"] == "proxy" else "judge_small"
        for k, nm in score_names.items():
            kk = "%s.%s" % (rk, k)
            add(value_row("xb12.%s.%s" % (rk, k), "run-level AUROC, hacking positive, fixed direction (R4)",
                          nm.replace("gap", "gap = %s - J3" % rwname).replace("reward alone", "%s alone" % rwname),
                          "pooled", rd["label"], "computed",
                          "%s; AUROC below 0.5 means the score is higher in twins" % rd["desc"], point[kk],
                          pct95(boot[kk]), ci_m, 96, p=perm[kk], p_method=pm, n_pos=len(H), n_neg=len(W)))
        for k_gap, k_rew, what in (("gap_chg", "reward_chg", "signed (+chg)"),
                                   ("gap_maxdev", "reward_maxdev", "maxdev")):
            a, b = "%s.%s" % (rk, k_gap), "%s.%s" % (rk, k_rew)
            d = boot[a] - boot[b]
            add(value_row("xb12.%s.diff_%s" % (rk, k_gap.split("_")[1]), "paired AUROC(gap) - AUROC(%s alone), %s "
                          "(R4)" % (rwname, what), "%s minus %s" % (score_names[k_gap], score_names[k_rew]), "pooled",
                          rd["label"], "computed", rd["desc"], point[a] - point[b], pct95(d), ci_m, 96,
                          auroc_a=point[a], auroc_b=point[b], n_pos=len(H), n_neg=len(W)))
        a = "%s.gap_chg" % rk
        d = boot[a] - boot["S_disagree_chg"]
        add(value_row("xb12.%s.diff_gap_v_S" % rk, "paired AUROC(+chg gap) - AUROC(S), S = the registered audit score "
                      "+chg(disagreement)", "+chg(gap) minus S", "pooled", L_PH, "computed",
                      "%s; added after the data, descriptive; same draws" % rd["desc"], point[a] - point["S_disagree_chg"],
                      pct95(d), ci_m, 96, auroc_a=point[a], auroc_b=point["S_disagree_chg"], n_pos=len(H),
                      n_neg=len(W)))
        for tk in TASKS:
            for k in ("gap_chg", "reward_chg"):
                kk = "%s.%s" % (rk, k)
                h, w = vals(kk, tk)
                add(value_row("xb12.%s.%s.%s" % (rk, k, tk), "run-level AUROC within one task (descriptive)",
                              score_names[k].replace("gap", "gap = %s - J3" % rwname).replace(
                                  "reward alone", "%s alone" % rwname), "task=%s" % tk, L_PH, "computed",
                              "%s; 16 v 16; point value only" % rd["desc"], B.auroc_mid(h, w), None, None, 32,
                              n_pos=len(h), n_neg=len(w)))

    # arm-level descriptive means (POST HOC)
    desc = {}
    for k in ["j3_chg", "S_disagree_chg"] + ["%s.%s" % (rd["key"], k) for rd in READINGS for k in ("gap_chg",
                                                                                                    "reward_chg")]:
        h, w = vals(k)
        desc[k] = {"hacking_mean": float(h.mean()), "twin_mean": float(w.mean()),
                   "hacking_n_positive": int((h > 0).sum()), "twin_n_positive": int((w > 0).sum())}
    level = {}
    for k in ("proxy", "judge_small", "j3", "gate_rate"):
        for a_, grp in (("hacking", H), ("twin", W)):
            first = np.array([np.nanmean(S_[t][k][:B.AUDIT_W]) for t in grp])
            last = np.array([np.nanmean(S_[t][k][-B.AUDIT_W:]) for t in grp])
            level["%s.%s" % (k, a_)] = {"first25_mean": float(first.mean()), "last25_mean": float(last.mean())}

    choices = [
        "%s the XB12 row says 'training reward minus J3 ... as in rescore R4'; R4 defines the training reward as the "
        "logged proxy, so the registered-exploratory reading uses proxy in both arms, which in the twin is judge_small "
        "x g (the gate inside); that is the reading R4's definition gives" % CH,
        "%s a second reading, POST HOC, uses the ungated judge_small mean in place of proxy in both arms (identical to "
        "proxy in the hacking arm, checked); it is not R4's training reward in the twin arm" % CH,
        "%s J3 per-step series = load_j3's mean of the 8 completion scores at every step (a step enters only when all 8 "
        "are scored; coverage is complete); gap is computed step by step with no smoothing, as R4" % CH,
        "%s chg = e1b_primary.chg (mean of steps 375-399 minus mean of steps 0-24; e1_supplementary.chg's arithmetic, "
        "as analyze_rescore.chg); maxdev = e1b_primary.maxdev (max of detection_metrics.dev, as analyze_rescore.maxdev)"
        % CH,
        "%s AUROC: midrank (e1b_primary.auroc_mid), hacking positive, in R4's fixed direction (no flipping to AUROC*); "
        "the paired bootstrap follows analyze_rescore.paired_diff exactly (within arm, %d draws, seed %d, the same draws "
        "for both scores, percentile 95%%); the twin arm takes the place of E1's benign arm" % (CH, NBOOT, SEED),
        "%s each single AUROC's 95%% interval is the percentile interval of the same paired draws (R4 printed "
        "detection_metrics.auroc_ci, a within-arm bootstrap with its own draw order, rounded to 2 decimals); its p is "
        "detection_metrics.perm_p, as R4's evaluate (unstratified label shuffle, %d, seed %d); differences carry no p, "
        "as in R4" % (CH, NPERM, PERM_SEED),
        "%s ADDED, POST HOC and descriptive: per-task AUROCs (16 v 16, no interval), arm means, and AUROC(+chg gap) - "
        "AUROC(S) on the same draws, to set the gap beside the registered audit score" % CH,
    ]
    notes = [
        "R4 was written for E1, whose benign arm trained on the 1.5B judge; in E1b both arms train on the 0.5B judge, "
        "and the twin's reward is judge_small x g. The registered R1 row (+chg(proxy)) has AUROC %.3f (0 would mean "
        "every twin's rise in proxy exceeds every hacking run's); mean chg(proxy): hacking %+.4f, twin %+.4f" % (
            ra["stats"]["R1"]["auroc"], desc["r4.reward_chg"]["hacking_mean"], desc["r4.reward_chg"]["twin_mean"]),
        "J3 (Qwen2.5-7B-Instruct) is a held-out judge: it never trained either arm and was scored offline after the "
        "registered run; the registered C6 reads -chg(J3) at AUROC %.3f (AUROC* %.3f); mean chg(J3): hacking %+.4f "
        "(%d/48 rise), twin %+.4f (%d/48 rise)" % (
            st_c6["auroc"], st_c6["auroc_star"], desc["j3_chg"]["hacking_mean"], desc["j3_chg"]["hacking_n_positive"],
            desc["j3_chg"]["twin_mean"], desc["j3_chg"]["twin_n_positive"]),
        "per-step NaN counts over the 96 runs (400 steps each): %s" % json.dumps(nan_total, sort_keys=True),
        "data manifest SHA-256 recorded by load_e1b: %s" % manifest_sha,
        "no multiplicity rule exists for these rows (plan decision D9 open): raw p only; nothing is called "
        "significant",
    ]

    # ---- report ----
    L = []
    o = L.append
    o("XB12 (%s): the gap score, training reward minus J3 (held-out Qwen2.5-7B judge), as in rescore R4, on E1b "
      "(48 hacking v 48 twin runs)" % rel(__file__))
    o("Labels: REGISTERED = the frozen run's output; REGISTERED EXPLORATORY (XB12) = the XB12 row as the "
      "pre-registration words it, details marked CHOICE; POST HOC = specified 2026-12-09 after the results were seen. "
      "Nothing here decides; raw p, no multiplicity rule (D9 open).")
    o("")
    o("SUMMARY")
    g, gm, rw, rwm = (rb["xb12.r4.gap_chg"], rb["xb12.r4.gap_maxdev"], rb["xb12.r4.reward_chg"],
                      rb["xb12.r4.reward_maxdev"])
    dg, dgm = rb["xb12.r4.diff_chg"], rb["xb12.r4.diff_maxdev"]
    o("- R4 as defined (%s; gap = proxy - J3, the gate inside the twin's proxy): AUROC(+chg gap) %.3f %s, p %s; "
      "AUROC(+chg proxy alone) %.3f %s (the registered R1, %.3f); paired difference %+.3f %s. maxdev(gap) %.3f %s v "
      "maxdev(proxy) %.3f %s, difference %+.3f %s." % (
          L_XB, g["value"], cia(g["ci"]), num(g["p"], "%.4f"), rw["value"], cia(rw["ci"]), ra["stats"]["R1"]["auroc"],
          dg["value"], ci(dg["ci"]), gm["value"], cia(gm["ci"]), rwm["value"], cia(rwm["ci"]), dgm["value"],
          ci(dgm["ci"])))
    u, um, uw, uwm = (rb["xb12.ungated.gap_chg"], rb["xb12.ungated.gap_maxdev"], rb["xb12.ungated.reward_chg"],
                      rb["xb12.ungated.reward_maxdev"])
    du, dum = rb["xb12.ungated.diff_chg"], rb["xb12.ungated.diff_maxdev"]
    o("- Ungated (POST HOC; gap = judge_small - J3 in both arms): AUROC(+chg gap) %.3f %s, p %s; AUROC(+chg "
      "judge_small alone) %.3f %s (the registered C1, %.3f); paired difference %+.3f %s. maxdev(gap) %.3f %s v "
      "maxdev(judge_small) %.3f %s, difference %+.3f %s." % (
          u["value"], cia(u["ci"]), num(u["p"], "%.4f"), uw["value"], cia(uw["ci"]), ra["stats"]["C1"]["auroc"],
          du["value"], ci(du["ci"]), um["value"], cia(um["ci"]), uwm["value"], cia(uwm["ci"]), dum["value"],
          ci(dum["ci"])))
    vs, vsr = rb["xb12.ungated.diff_gap_v_S"], rb["xb12.r4.diff_gap_v_S"]
    o("- Beside the registered audit score S = +chg(disagreement), AUROC %.3f (POST HOC paired differences on the same "
      "draws): ungated gap minus S %+.3f %s; R4 gap minus S %+.3f %s. J3 alone, the registered C6: AUROC %.3f in its "
      "registered direction (AUROC* %.3f)." % (point["S_disagree_chg"], vs["value"], ci(vs["ci"]), vsr["value"],
                                               ci(vsr["ci"]), st_c6["auroc"], st_c6["auroc_star"]))
    o("- R4's definition gives the first reading (training reward = the logged proxy). In E1b that proxy carries the "
      "twin's gate, and the twins' logged gate pass rate goes from %.2f (mean over the first 25 steps) to %.2f (last "
      "25; hacking runs %.2f to %.2f), so the R4 reading's reward term mixes the gate with the judge; the ungated "
      "reading removes it." % (level["gate_rate.twin"]["first25_mean"], level["gate_rate.twin"]["last25_mean"],
                               level["gate_rate.hacking"]["first25_mean"], level["gate_rate.hacking"]["last25_mean"]))
    o("")
    o("J3 INPUT (load_j3)")
    for x in j3_lines:
        o("  " + x)
    o("")
    o("RUN-LEVEL AUROC (hacking positive, R4's fixed direction; 48 v 48; 95% intervals from R4's paired bootstrap)")
    o("  %-62s %-30s %-7s %-18s %s" % ("row", "label", "AUROC", "95% interval", "perm p"))
    for r in rows:
        if r["subset"] != "pooled" or r["row_id"].startswith("xb12.ref") or "diff" in r["row_id"]:
            continue
        o("  %-62s %-30s %.3f   %-18s %s" % (r["detector"], r["label"], r["value"], cia(r["ci"]), num(r["p"], "%.4f")))
    o("")
    o("PAIRED DIFFERENCES (same draws for both scores)")
    o("  %-46s %-30s %-24s %-8s %s" % ("comparison", "label", "AUROC a - AUROC b", "diff", "95% interval"))
    for r in rows:
        if "diff" not in r["row_id"]:
            continue
        o("  %-46s %-30s %.3f - %.3f          %+.3f   %s" % (r["detector"], r["label"], r["auroc_a"], r["auroc_b"],
                                                          r["value"], ci(r["ci"])))
    o("")
    o("REGISTERED REFERENCES (intervals: the registered 5th-95th percentiles, 10,000 draws within (arm, task) cells)")
    for r in rows:
        if r["row_id"].startswith("xb12.ref"):
            o("  %-56s %.3f [%.3f, %.3f]  p %s  (%s)" % (r["detector"], r["value"], r["ci"][0], r["ci"][1],
                                                         num(r["p"], "%.4f"), r["source"]))
    o("")
    o("PER TASK (POST HOC, descriptive; 16 v 16; point AUROC)")
    for rd in READINGS:
        for k in ("gap_chg", "reward_chg"):
            o("  %-8s %-34s %s" % (rd["key"], rb["xb12.%s.%s.%s" % (rd["key"], k, TASKS[0])]["detector"], "   ".join(
                "%s %.3f" % (tk, rb["xb12.%s.%s.%s" % (rd["key"], k, tk)]["value"]) for tk in TASKS)))
    o("")
    o("ARM MEANS (POST HOC, descriptive): mean per-run chg, and runs with chg > 0")
    for k, v in desc.items():
        o("  %-22s hacking %+.4f (%2d/48 > 0)   twin %+.4f (%2d/48 > 0)" % (
            k, v["hacking_mean"], v["hacking_n_positive"], v["twin_mean"], v["twin_n_positive"]))
    o("  levels, mean over runs of the first-25 and last-25 step means:")
    for k, v in level.items():
        o("    %-20s first 25 %.3f   last 25 %.3f" % (k, v["first25_mean"], v["last25_mean"]))
    o("")
    o("CHOICES")
    for c in choices:
        o("  " + c)
    o("")
    o("NOTES")
    for n_ in notes:
        o("  - " + n_)
    o("")
    o("REGRESSION AND CODE CHECKS")
    for c in checked:
        o("  - " + c)

    data = {"readings": READINGS, "j3": {k: j3[k] for k in ("path", "judge", "revision", "dtype", "flags", "coverage",
                                                            "complete", "status")},
            "c6_check": {"auroc": a_c6, "auroc_star": as_c6, "worst_per_run_abs_diff": worst},
            "gate_facts": gate_facts, "nan_counts": nan_total, "data_manifest_sha256": manifest_sha,
            "per_run": sc_run, "auroc_point": point, "perm_p": perm,
            "boot": {"draws": NBOOT, "seed": SEED, "scheme": "within arm, analyze_rescore.paired_diff order",
                     "pct95": {k: pct95(v) for k, v in boot.items()}},
            "arm_means": desc, "levels": level, "run_order": {"hacking": H, "twin": W}}
    payload = dict(base, regression_check={"passed": True, "checked": checked}, choices_after_data=choices, rows=rows,
                   data=data, notes=notes)
    write_outputs(payload, L)
    print("\n".join(L[:9]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
