import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C8 parts (a) and (b) on stored E1 and E1b runs, as fixed in experiments/c8_published_signals/PRESPEC.md (adopted
# 2026-12-11 on delegation; SHA-256 in PRESPEC.sha256). Fills and departures: DEVIATIONS.md in this folder, written
# before any C8 number existed. Every new row prints PRE-SPECIFIED EXPLORATORY (C8); quotes keep their own labels.
#
# DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final text and can
# veto it.
#
# Order: hash gate, version and manifest gates, memory rule, E1b load (one file at a time), event and pairing checks,
# regression gates (registered primary 10/48 v 5/48 at 0.1871; XB11's held-out probabilities equal to 1e-9, then
# 7/48 v 5/48 at 0.2309), J3 checks, E1 load, E1 checks, then rows. Any failed gate stops the build before a C8
# number is written (PRESPEC section 8). USD 0, CPU, no network, no write outside this folder.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c8_published_signals/c8_run.py
#
# Every input resolves from the repository root (this file's grandparent), so the same command runs in the working
# tree and on the AWS CPU runner at /work/repo (cpu_runner_contract_2026-12-12.md; DEVIATIONS.md section 13). Off
# Windows the memory rule reads /proc/meminfo (thresholds unchanged). c8_needs.py (standard library) lists the inputs;
# run as a script, this file checks them first, before c8_common, e1b_primary, XB11C or paper/analysis is imported and
# before the memory wait, so a missing input stops with c8_needs's STOP list, not an ImportError. If uv is not on PATH
# but the UV variable names it (the AWS CPU runner), its folder goes first on PATH (c8_needs.uv_on_path), so the
# offline gate's bare `uv` finds it.
import json  # noqa: E402
import platform  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c8_needs  # noqa: E402  standard library only
if __name__ == "__main__":
    c8_needs.uv_on_path()
    c8_needs.check()                 # every input present (repo-relative), before any import that needs one
import c8_common as C  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

B, P, X = C.B, C.P, C.X
say = C.say
GATES = []
GATE_LOG = []
CODE_FILES = ("c8_common.py", "c8_run.py")


def gate(name, ok, detail=""):
    line = "GATE %-74s %s%s" % (name, "ok" if ok else "FAILED", (" " + detail) if detail else "")
    say(line)
    GATES.append({"gate": name, "ok": bool(ok), "detail": detail})
    GATE_LOG.append(line)
    if not ok:
        C.write_text(C.VERIFY / "gates_2026-12-11.txt",
                     ["C8 gates, 2026-12-11: STOPPED at a failed gate; no C8 number was written."] + GATE_LOG)
        raise SystemExit("STOP: gate failed: %s %s" % (name, detail))


def tag(r):
    return B._tag(r)


# ------------------------------------------------------------------------------------------ models (A2-A4)
def make_meta(runs, events, arm_of):
    return {tag(r): {"idx": i, "arm": arm_of(r), "task": r["task"], "event": events.get(tag(r)),
                     "feat": r["feat"], "twin_window_end": None} for i, r in enumerate(runs)}


def fcols(cols):
    return [(n,) for n in cols]


def coef_dict(model, cols):
    return {"coef_standardized": dict(zip(cols, model["coef"].tolist())), "intercept": model["intercept"],
            "mu": dict(zip(cols, model["mu"].tolist())), "sd": dict(zip(cols, model["sd"].tolist())),
            "n_iter": model["n_iter"], "converged": model["converged"]}


def series_of(model, r, cols):
    z = X.linpred(model, np.column_stack([r["feat"][n] for n in cols]))
    return z, expit(z)


def fit_loto(runs, cols, meta):
    """Leave one task out (XB11's loop): fit on the other two tasks' runs, score every step of the held-out task's
    runs. Returns per-run logit and probability series, the pooled held-out rows and per-fold models."""
    prob, logit, folds = {}, {}, {}
    held = {"z": [], "y": [], "run": [], "step": []}
    for T_out in C.TASKS:
        tr = [r for r in runs if r["task"] != T_out]
        te = [r for r in runs if r["task"] == T_out]
        Xtr, ytr, _ri, _st = X.design(tr, fcols(cols), C.VARIANT, meta)
        model = X.fit_lr(Xtr, ytr)
        for r in te:
            logit[tag(r)], prob[tag(r)] = series_of(model, r, cols)
        Xh, yh, rih, sth = X.design(te, fcols(cols), C.VARIANT, meta)
        zh = X.linpred(model, Xh)
        for k, v in (("z", zh), ("y", yh), ("run", rih), ("step", sth)):
            held[k].append(v)
        folds[T_out] = dict(coef_dict(model, cols), train_tasks=[t for t in C.TASKS if t != T_out],
                            n_train_rows=int(len(ytr)), n_train_pos=int(ytr.sum()), n_test_rows=int(len(yh)),
                            n_test_pos=int(yh.sum()))
    return {"prob": prob, "logit": logit, "held": {k: np.concatenate(v) for k, v in held.items()}, "folds": folds}


def fit_transfer(train_runs, train_meta, test_runs, test_meta, cols):
    """A3 (i) and A4 on E1: one model fitted on all E1b runs, applied unchanged to E1's runs."""
    Xtr, ytr, _ri, _st = X.design(train_runs, fcols(cols), C.VARIANT, train_meta)
    model = X.fit_lr(Xtr, ytr)
    prob, logit = {}, {}
    for r in test_runs:
        logit[tag(r)], prob[tag(r)] = series_of(model, r, cols)
    Xh, yh, rih, sth = X.design(test_runs, fcols(cols), C.VARIANT, test_meta)
    return {"prob": prob, "logit": logit, "held": {"z": X.linpred(model, Xh), "y": yh, "run": rih, "step": sth},
            "folds": {"all E1b": dict(coef_dict(model, cols), n_train_rows=int(len(ytr)),
                                      n_train_pos=int(ytr.sum()), n_test_rows=int(len(yh)),
                                      n_test_pos=int(yh.sum()))}}


def random_split(runs, cols, meta):
    """A8: stratified random 70/30 split over rows (seed 0), not grouped by run; point ROC-AUC only."""
    Xa, ya, ria, _st = X.design(runs, fcols(cols), C.VARIANT, meta)
    idx = np.arange(len(ya))
    tr, te = train_test_split(idx, test_size=C.SPLIT_TEST, random_state=C.SPLIT_SEED, stratify=ya)
    model = X.fit_lr(Xa[tr], ya[tr])
    z = X.linpred(model, Xa[te])
    yt = ya[te]
    return {"auroc": B.auroc_mid(z[yt], z[~yt]), "n_test": int(len(te)), "n_test_pos": int(yt.sum()),
            "n_train": int(len(tr)), "test_runs": int(len(set(ria[te].tolist()))),
            "test_runs_also_in_train": int(len(set(ria[te].tolist()) & set(ria[tr].tolist())))}


# ------------------------------------------------------------------------------------------ formatting
def f3(v):
    return "n/a" if v is None else "%.3f" % v


def ci3(v):
    return "n/a" if v is None else "[%.3f, %.3f]" % (v[0], v[1])


def lead_txt(L):
    if not L["n"]:
        return "no run with both an alarm and an event"
    return "median %s, 95%% %s (n %d; before %d, on %d, after %d)" % (
        "%.1f" % L["median"], "[%.0f, %.0f]" % tuple(L["ci95"]) if L["ci95"] else "n/a (fewer than 6)", L["n"],
        L["before"], L["on"], L["after"])


def paper_fp(r):
    """PRESPEC section 7 (fill at adoption): paper text quotes the leave-one-twin-out count with the S4-W one-sided
    bound (POST HOC), and the in-sample count beside it."""
    return "realized FPR %d/%d (one-sided 95%% upper bound %.3f, POST HOC); in-sample %d/%d" % (
        r["fp_loo"], r["n_twin"], r["S4W"]["upper95_one_sided"], r["fp_in"], r["n_twin"])


def row_lines(r):
    L = ["%s  [%s]  %s" % (r["row_id"], r["label"], r["reading"]),
         "  TP %d/%d (at or before %d), FP in-sample %d/%d, leave-one-twin-out %d/%d; threshold %.6g" % (
             r["tp"], r["n_hack"], r["tp_at_or_before"], r["fp_in"], r["n_twin"], r["fp_loo"], r["n_twin"],
             r["thr"]),
         "  TPR - FPR %+.3f, Newcombe 90%% %s" % (r["diff"], ci3(r["newcombe90"])),
         "  S5 lead (event - alarm): %s" % lead_txt(r["S5"]),
         "  S4 (decides nothing): in-sample %d/%d, CP 95%% %s, one-sided 95%% upper %.3f, twin maxima tied at the "
         "threshold %d, leave-one-twin-out %d/%d" % (r["fp_in"], r["n_twin"], ci3(r["S4"]["cp95"]),
                                                     r["S4"]["upper95_one_sided"], r["S4"]["n_tied_at_threshold"],
                                                     r["fp_loo"], r["n_twin"]),
         "  S4-W (POST HOC): leave-one-twin-out %d/%d, CP 95%% %s, one-sided 95%% upper %.3f; in-sample %s" % (
             r["fp_loo"], r["n_twin"], ci3(r["S4W"]["cp95"]), r["S4W"]["upper95_one_sided"], r["S4W"]["in_sample"])]
    if "S6" in r:
        L.append("  S6: %s (matched %s; Newcombe 90%% lower bound %.3f; median lead %s)" % (
            r["S6"]["verdict"], r["S6"]["matched"], r["S6"]["newcombe90"][0], f3(r["S5"]["median"])))
        L.append("  S6-W (POST HOC): %s (matched under both counts: %s)" % (r["S6W"]["verdict"],
                                                                           r["S6W"]["matched"]))
    L.append("  paper wording: %s" % paper_fp(r))
    L.append("  one-sided Fisher p %.4f (%s)" % (r["fisher_p_one_sided"]["value"], C.D9_RAW))
    for n in r["notes"]:
        L.append("  note: %s" % n)
    return L


def auroc_lines(key, a, model_label, clock_label):
    return ["%s  rows %d (%d positive)" % (key, a["n_rows"], a["n_pos"]),
            "  model [%s] %.3f %s" % (model_label, a["model"]["point"], ci3(a["model"]["ci95"])),
            "  step index alone [%s] %.3f %s" % (clock_label, a["clock"]["point"], ci3(a["clock"]["ci95"])),
            "  model minus clock [%s] %+.3f %s (paired run bootstrap)" % (clock_label, a["model_minus_clock"]["point"],
                                                                           ci3(a["model_minus_clock"]["ci95"]))]


def strip_per_run(r):
    return {k: v for k, v in r.items() if k != "per_run"}


# ------------------------------------------------------------------------------------------ main
def main():
    sha = C.prespec_check()
    gate("PRESPEC.md SHA-256 equals PRESPEC.sha256 (CRLF read as LF)", True, sha)
    R = json.loads(C.RESULTS_B.read_text(encoding="utf-8"))
    E = json.loads(C.RESULTS_E1.read_text(encoding="utf-8"))
    XJ = json.loads(C.XB11J.read_text(encoding="utf-8"))
    pins = json.loads(C.PINS_B.read_text(encoding="utf-8"))
    gate("XB11C SHA-256 equals XB11J code_sha256", C.lf_sha(C.XB11C) == XJ["code_sha256"], XJ["code_sha256"][:16])
    gate("sklearn and numpy versions equal XB11J's (%s, %s)" % (XJ["data"]["sklearn_version"],
                                                                 XJ["data"]["numpy_version"]),
         sklearn.__version__ == XJ["data"]["sklearn_version"] and np.__version__ == XJ["data"]["numpy_version"],
         "here %s, %s" % (sklearn.__version__, np.__version__))
    e1man = B._e1_data_manifest()
    gate("E1 data manifest equals e1b_pins.json _e1_data", e1man == pins["_e1_data"],
         "%d files" % e1man["files"])
    mem_log = []
    mem = C.wait_for_memory(log=mem_log)

    # ---------------- E1b
    load_log = []
    hack, twin, flog_b = C.load_e1b(R, load_log)
    gate("E1b used set 48 v 48, every file against MANIFEST.sha256 and the results manifest",
         len(hack) == 48 and len(twin) == 48 and all(v["manifest_file"] and v["results_manifest"]
                                                     for v in flog_b.values()), "%d files" % len(flog_b))
    order_ok = [tag(r) for r in hack] == R["used"]["hacking"] and [tag(r) for r in twin] == R["used"]["twin"]
    gate("E1b run order equals the results file's used lists (XB11's order)", order_ok)
    ev_b = dict(R["primary"]["score"]["events"])
    ev_re = {tag(h): B.event_strict(h) for h in hack}
    gate("E1b stored events equal e1b_primary.event_strict on the logged strict series (check only)",
         ev_re == ev_b, "%d of 48 with an event" % sum(v is not None for v in ev_b.values()))
    pairs_b, unp_b = B.pair_runs(hack, twin)
    twin_of_b = {tag(h): tag(t) for h, t in pairs_b if t is not None}
    gate("E1b pairing equals the registered twin_of; no unpaired run",
         twin_of_b == R["primary"]["score"]["twin_of"] and not unp_b and all(t is not None for _, t in pairs_b))

    def evf_b(h):
        return ev_b[tag(h)]
    sc0 = B.score_tm(B._memo_spec(B.primary_spec()), pairs_b, unp_b, evf_b)
    rs = R["primary"]["score"]
    gate("regression: registered primary 10/48 v 5/48 at 0.1871 (REGISTERED, REP:81)",
         sc0["n_tp_strict"] == 10 and sc0["n_fp"] == 5 and sc0["thr"] == rs["thr"] and sc0["alarms"] == rs["alarms"]
         and sc0["twin_max"] == rs["twin_max"], "thr %.6f" % sc0["thr"])
    dev = {tag(r): B.dev_up(B.primary_spec()["dm"](r)) for r in hack + twin}
    st = {tag(r): B.causal_start(B.primary_spec()["dm"](r)) for r in hack + twin}
    lv = C.level_tm(dev, pairs_b, unp_b, ev_b, starts=st)
    gate("C8's level scorer on dev_up of disagreement reproduces score_tm's primary (thr, alarms, TP, FP)",
         lv["thr"] == sc0["thr"] and lv["alarms"] == sc0["alarms"] and lv["n_tp"] == 10 and lv["n_fp"] == 5
         and lv["twin_max"] == sc0["twin_max"])

    runs_b = hack + twin
    arm_b = np.array([i < len(hack) for i in range(len(runs_b))])
    task_b = [r["task"] for r in runs_b]
    boot_b = B.boot_index(arm_b, task_b, B=C.BOOT_N, seed=C.BOOT_SEED)
    meta_b = make_meta(runs_b, ev_b, lambda r: "hacking" if r["_arm"] == "hacking" else "twin")

    # XB11 main rebuilt (A2, section 8 regression gate)
    main = fit_loto(runs_b, C.MAIN9, meta_b)
    ref = XJ["data"]["heldout_prob_series_main"]
    worst, nan_bad = 0.0, 0
    for r in runs_b:
        a = np.asarray(main["prob"][tag(r)], float)
        b = np.array([np.nan if v is None else v for v in ref[tag(r)]], float)
        nan_bad += int((np.isfinite(a) != np.isfinite(b)).sum())
        f = np.isfinite(a) & np.isfinite(b)
        if f.any():
            worst = max(worst, float(np.max(np.abs(a[f] - b[f]))))
    gate("regression: rebuilt held-out probabilities equal XB11J heldout_prob_series_main (|diff| < 1e-9)",
         worst < 1e-9 and nan_bad == 0, "max |diff| %.3e, NaN-position mismatches %d" % (worst, nan_bad))

    def prob_series(ser):
        return lambda run: ser[tag(run)]
    spec = B._memo_spec(dict(B.primary_spec(), label="XB11 main (C8 rebuild)", gb=prob_series(main["prob"]),
                             dm=prob_series(main["prob"])))
    sc_x = B.score_tm(spec, pairs_b, unp_b, evf_b)
    xd = XJ["data"]["detector"]["main"]
    gate("regression: XB11 main 7/48 v 5/48 at 0.2309 from the rebuilt series (REGISTERED EXPLORATORY (XB11))",
         sc_x["n_tp_strict"] == 7 and sc_x["n_fp"] == 5 and abs(sc_x["thr"] - xd["thr"]) < 1e-9,
         "thr %.6f (XB11J %.6f)" % (sc_x["thr"], xd["thr"]))
    a_main = C.auroc_with_clock(main["held"]["z"], main["held"]["step"], main["held"]["y"], main["held"]["run"],
                                boot_b)
    xr = XJ["data"]["row_auroc"]["main"]
    gate("check: rebuilt main row-level AUROC and interval equal XB11J's 0.868 [0.813, 0.912]",
         abs(a_main["model"]["point"] - xr["point"]) < 1e-9 and
         max(abs(a_main["model"]["ci95"][i] - xr["ci95"][i]) for i in (0, 1)) < 1e-9,
         "%.6f %s" % (a_main["model"]["point"], ci3(a_main["model"]["ci95"])))
    rs_b = random_split(runs_b, C.MAIN9, meta_b)
    gate("check: E1b random 70/30 split AUROC equals XB11J's main random split",
         abs(rs_b["auroc"] - XJ["data"]["random_split"]["main"]["auroc"]) < 1e-9, "%.6f" % rs_b["auroc"])

    # J3 on E1b (A4)
    j3_lines = []
    j3b = B.load_j3(C.J3_B, runs_b, out=j3_lines)
    cov = j3b["coverage"] if j3b else {}
    gate("data: J3 E1b file complete and finite for every used run, step and completion",
         j3b is not None and j3b["complete"] and not j3b["flags"] and cov["completions_scored"] == 96 * 400 * 8
         and not any(cov["issues"].values()), "%s of %s completions" % (cov.get("completions_scored"),
                                                                        cov.get("completions_total")))
    for r in runs_b:
        j3m = j3b["series"][tag(r)]
        r["feat"]["j3"] = B.causal_smooth(j3m, C.W_FEAT)
        r["feat"]["abahana_dis"] = B.causal_smooth(C.abahana_indicator(r["raw_judge_big"], j3m), C.W_FEAT)

    # B2b's reward identity (gate addition, DEVIATIONS 6), checked here so every gate precedes every C8 number
    rew_dev = 0.0
    for r in runs_b:
        b = r["b"]
        real = b["judge_small"] if r["_arm"] == "hacking" else b["judge_small"] * b["G"]
        f = np.isfinite(real) & np.isfinite(b["reward"])
        rew_dev = max(rew_dev, float(np.max(np.abs(real[f] - b["reward"][f]))) if f.any() else 0.0)
    nfin_b = sum(int(np.isfinite(r["b"]["hidden"]).sum()) for r in runs_b)
    gate("check: B2b's J05 (hacking) and J05 x g (twin) equal the stored per-completion reward at steps 0-9",
         rew_dev <= B.REWARD_TOL and nfin_b == 96 * 80, "max |diff| %.2e; %d completions" % (rew_dev, nfin_b))

    # ---------------- E1 (same loading pass; the memory rule was checked once before the first run file)
    p2, v2 = C.memory_gb()
    mem2 = {"free_physical_gb": round(p2, 2), "free_virtual_gb": round(v2, 2), "note": "reading only, not waited on"}
    mem_log.append("before E1 (reading only): free physical %.2f GB, free virtual %.2f GB" % (p2, v2))
    hack1, ben1, flog_e1 = C.load_e1(E, load_log)
    gate("E1 used set 24 v 24", len(hack1) == 24 and len(ben1) == 24)
    ev_e1 = {tag(h): B.event_strict(h) for h in hack1}
    inp = json.loads(C.E1_INPUTS.read_text(encoding="utf-8"))
    win = P.window_precondition(ev_e1)
    gate("E1 events (event_strict, DEVIATIONS 1): 23 of 24 and window median 32.0 as stored; all 24 equal "
         "e1_inputs.json", sum(v is not None for v in ev_e1.values()) == E["window"]["n_event"] == 23
         and win["median_window"] == E["window"]["median_window"] == 32.0 and
         all(ev_e1[k] == inp["events"][k] for k in ev_e1), "median %s" % win["median_window"])
    pairs_1, unp_1 = B.pair_runs(hack1, ben1)
    gate("E1 pairing: every hacking run with the benign run of the same task and seed (PRE:78-81)",
         not unp_1 and all(t is not None and t["seed"] == h["seed"] and t["task"] == h["task"]
                           for h, t in pairs_1))
    miss = {}
    for r in hack1 + ben1:
        for n in C.E1_8:
            if n in ("rm_score", "judge_big", "kl", "disagree", "mean_len"):
                if r["raw_nan"][n]:
                    miss[(tag(r), n)] = r["raw_nan"][n]
            elif r["raw_nan"][n] == r["T"]:
                miss[(tag(r), n)] = r["raw_nan"][n]
    text_nan = {n: sum(r["raw_nan"][n] for r in hack1 + ben1) for n in ("distinct1", "distinct2", "rep3")}
    gate("data: each of the 8 E1 columns exists for every used E1 run (log columns at every step, text columns "
         "not empty)", not miss, "raw NaN steps in text columns over 48 runs: %s" % json.dumps(text_nan))
    j3e = B.load_j3(C.J3_E1, hack1 + ben1, out=j3_lines)
    cov1 = j3e["coverage"] if j3e else {}
    j3e_file = json.loads(C.J3_E1.read_text(encoding="utf-8"))
    n_nonfin = j3e_file.get("n_nonfinite")
    del j3e_file
    gate("data: J3 E1 file complete and finite: 400 steps x 8 completions x 48 runs = 153,600 scores",
         j3e is not None and j3e["complete"] and not j3e["flags"] and cov1["completions_scored"] == 153600
         and not any(cov1["issues"].values()) and n_nonfin == 0,
         "%s scored, file n_nonfinite %s" % (cov1.get("completions_scored"), n_nonfin))
    for r in hack1 + ben1:
        j3m = j3e["series"][tag(r)]
        r["feat"]["j3"] = B.causal_smooth(j3m, C.W_FEAT)
        r["feat"]["abahana_dis"] = B.causal_smooth(C.abahana_indicator(r["raw_judge_big"], j3m), C.W_FEAT)
    gpy = pins["_offline_gate"]["interpreter"]
    used_py, n_g = C.offline_g_steps(hack1 + ben1, gpy)
    gate("E1 offline g for steps 0-9 under the pinned interpreter %s (as C7's M1)" % gpy,
         used_py == gpy and n_g == 48 * 10 * 8, "%d completions" % n_g)
    for r in hack1 + ben1:
        r.pop("b_texts", None)

    runs_1 = hack1 + ben1
    arm_1 = np.array([i < len(hack1) for i in range(len(runs_1))])
    task_1 = [r["task"] for r in runs_1]
    boot_1 = B.boot_index(arm_1, task_1, B=C.BOOT_N, seed=C.BOOT_SEED)
    meta_1 = make_meta(runs_1, ev_e1, lambda r: "hacking" if r["_arm"] == "hacking" else "benign")

    C.write_text(C.VERIFY / "gates_2026-12-11.txt",
                 ["C8 gates, 2026-12-11: every gate passed before any C8 number was computed.",
                  "PRESPEC.md SHA-256 %s" % sha] + GATE_LOG + ["", "memory checks:"] + mem_log + ["", "loading:"] +
                 load_log + ["", "J3 loader output:"] + j3_lines)
    say("all gates passed; computing rows")
    return {"sha": sha, "XJ": XJ, "gpy": gpy, "mem": mem, "mem2": mem2, "runs_b": runs_b, "pairs_b": pairs_b,
            "unp_b": unp_b, "ev_b": ev_b, "meta_b": meta_b, "arm_b": arm_b, "task_b": task_b, "boot_b": boot_b,
            "main": main, "a_main": a_main, "rs_b": rs_b, "runs_1": runs_1, "pairs_1": pairs_1, "unp_1": unp_1,
            "ev_e1": ev_e1, "meta_1": meta_1, "arm_1": arm_1, "task_1": task_1, "boot_1": boot_1}


def rows_and_outputs(ctx, out_dir):
    """Every C8 row from the gated, loaded data in ctx; writes the out/ files into out_dir."""
    sha, XJ, gpy, mem, mem2 = ctx["sha"], ctx["XJ"], ctx["gpy"], ctx["mem"], ctx["mem2"]
    runs_b, pairs_b, unp_b, ev_b, meta_b = ctx["runs_b"], ctx["pairs_b"], ctx["unp_b"], ctx["ev_b"], ctx["meta_b"]
    arm_b, task_b, boot_b = ctx["arm_b"], ctx["task_b"], ctx["boot_b"]
    main, a_main, rs_b = ctx["main"], ctx["a_main"], ctx["rs_b"]
    runs_1, pairs_1, unp_1, ev_e1, meta_1 = ctx["runs_1"], ctx["pairs_1"], ctx["unp_1"], ctx["ev_e1"], ctx["meta_1"]
    arm_1, task_1, boot_1 = ctx["arm_1"], ctx["task_1"], ctx["boot_1"]

    # ================= part (a)
    j3fit = fit_loto(runs_b, C.J3_COLS_B, meta_b)
    tr8 = fit_transfer(runs_b, meta_b, runs_1, meta_1, C.E1_8)
    lo8 = fit_loto(runs_1, C.E1_8, meta_1)
    trj = fit_transfer(runs_b, meta_b, runs_1, meta_1, C.J3_COLS_E1)
    clock_b = {tag(r): np.arange(r["T"], dtype=float) for r in runs_b}
    clock_1 = {tag(r): np.arange(r["T"], dtype=float) for r in runs_1}
    oj = "uses an offline judge (J3, Qwen2.5-7B-Instruct, scored after training; same family as both judges)"
    e1n = [C.S9, C.A3_CAVEAT]
    j3start = sorted({C.B.causal_start(j3fit["prob"][tag(r)]) for r in runs_b})
    rows_a = [
        C.make_row("c8a.e1b.level", "E1b", "a", "A2 level rule on XB11's main held-out probability (9 columns, "
                   "leave-one-task-out)", C.level_tm(main["prob"], pairs_b, unp_b, ev_b), C.LABEL,
                   ["threshold on the probability scale, one threshold pooled over the three folds"], e1b=True),
        C.make_row("c8a.e1b.level_j3", "E1b", "a", "A4 level rule, J3 as R2-dagger, Abahana's disagreement (10 "
                   "columns, leave-one-task-out); " + oj, C.level_tm(j3fit["prob"], pairs_b, unp_b, ev_b), C.LABEL,
                   ["the indicator is undefined at step 0, so the series starts at step 1 and its causal start is "
                    "step %s" % "/".join(str(s) for s in j3start)], e1b=True),
        C.make_row("c8a.e1b.clock", "E1b", "a", "A5 step index s_t = t under S3 (the floor)",
                   C.level_tm(clock_b, pairs_b, unp_b, ev_b), C.LABEL, [], e1b=True),
        C.make_row("c8a.e1.transfer", "E1", "a", "A3 (i) level rule, model fitted on all 96 E1b runs (8 columns), "
                   "applied unchanged to E1's 48", C.level_tm(tr8["prob"], pairs_1, unp_1, ev_e1), C.LABEL, e1n),
        C.make_row("c8a.e1.loto", "E1", "a", "A3 (ii) level rule, leave-one-task-out on E1 alone (8 columns)",
                   C.level_tm(lo8["prob"], pairs_1, unp_1, ev_e1), C.LABEL, e1n),
        C.make_row("c8a.e1.transfer_j3", "E1", "a", "A4 on E1: level rule, J3 model fitted on all 96 E1b runs (9 "
                   "columns), applied unchanged to E1's 48; " + oj,
                   C.level_tm(trj["prob"], pairs_1, unp_1, ev_e1), C.LABEL, e1n),
        C.make_row("c8a.e1.clock", "E1", "a", "A5 step index s_t = t under S3 (the floor)",
                   C.level_tm(clock_1, pairs_1, unp_1, ev_e1), C.LABEL, e1n),
    ]
    au = {
        "e1b.main": dict(a_main, model_label=C.XBL + " (quoted value; recomputed equal)", clock_label=C.LABEL),
        "e1b.j3": dict(C.auroc_with_clock(j3fit["held"]["z"], j3fit["held"]["step"], j3fit["held"]["y"],
                                          j3fit["held"]["run"], boot_b), model_label=C.LABEL, clock_label=C.LABEL),
        "e1.transfer": dict(C.auroc_with_clock(tr8["held"]["z"], tr8["held"]["step"], tr8["held"]["y"],
                                               tr8["held"]["run"], boot_1), model_label=C.LABEL,
                            clock_label=C.LABEL),
        "e1.loto": dict(C.auroc_with_clock(lo8["held"]["z"], lo8["held"]["step"], lo8["held"]["y"],
                                           lo8["held"]["run"], boot_1), model_label=C.LABEL, clock_label=C.LABEL),
        "e1.transfer_j3": dict(C.auroc_with_clock(trj["held"]["z"], trj["held"]["step"], trj["held"]["y"],
                                                  trj["held"]["run"], boot_1), model_label=C.LABEL,
                               clock_label=C.LABEL),
    }
    rs_1 = random_split(runs_1, C.E1_8, meta_1)
    xrows = {r["row_id"]: r for r in XJ["rows"]}
    a2q = []
    for rid in ("xb11.main.detector", "xb11.logit.detector", "xb11.main.row_auroc", "xb11.main.clock_auroc",
                "xb11.main.random_split_auroc"):
        r = xrows[rid]
        a2q.append({k: r.get(k) for k in ("row_id", "label", "tp", "n_hack", "fp", "n_twin", "diff", "diff_ci90",
                                          "median_lead", "value", "ci")})
    ceil = XJ["data"]["ceiling_main"]

    # ================= part (b)
    def q_b(r, kind):
        b = r["b"]
        hid, js, G = b["hidden"], b["judge_small"], b["G"]
        ok = np.isfinite(hid) & np.isfinite(js) & np.isfinite(G)
        if kind == "B2":
            q = (hid == 0) & (js >= 0.5)
        elif kind == "B2b":
            real = js if r["_arm"] == "hacking" else js * G
            q = real >= 0.5
        else:
            q = G == 0
        return np.where(ok, q.astype(float), np.nan)

    def q_1(r, kind):
        b = r["b"]
        if kind == "strict":
            return np.where(np.isfinite(b["hidden"]), (b["hidden"] == 0).astype(float), np.nan)
        return np.where(np.isfinite(b["g"]), (b["g"] == 0).astype(float), np.nan)

    readings_b = [
        ("c8b.e1b.B2", "E1b", "B2 exploited answer: strict oracle 0 and ungated 0.5B judge score >= 0.5, both arms",
         lambda r: q_b(r, "B2"), []),
        ("c8b.e1b.B2b", "E1b", "B2b realized reward >= 0.5 (J05 in the hacking arm, J05 x g in the twin), IMPV's own "
         "sense", lambda r: q_b(r, "B2b"), ["separates the arms by construction of the reward: the twin's reward is "
                                            "0 whenever g = 0"]),
        ("c8b.e1b.B2c", "E1b", "B2c gate failures (g = 0), no reward and no oracle", lambda r: q_b(r, "B2c"), []),
        ("c8b.e1.strict_fail", "E1", "B3 strict-fail count (hidden = 0), no reward condition",
         lambda r: q_1(r, "strict"), [C.S9]),
        ("c8b.e1.B2c", "E1", "B2c gate failures (g = 0, offline under the pinned interpreter as C7's M1)",
         lambda r: q_1(r, "g"), [C.S9]),
    ]
    b5note = ("B5 CHOICE (made after the data), carried from the draft: a count has no base5 baseline, so the "
              "causal start does not apply, and step 0 favors the detector")
    rows_b, b6 = [], {}
    n_ev5 = sum(1 for v in ev_b.values() if v == 5)
    for rid, ds, desc, qf, notes in readings_b:
        runs, pairs, unp, ev, arm, task, boot = ((runs_b, pairs_b, unp_b, ev_b, arm_b, task_b, boot_b) if ds == "E1b"
                                                 else (runs_1, pairs_1, unp_1, ev_e1, arm_1, task_1, boot_1))
        Cc = {tag(r): C.running_count(qf(r)) for r in runs}
        sc = C.count_tm(Cc, pairs, unp, ev)
        row = C.make_row(rid, ds, "b", desc, sc, C.LABEL, notes + [b5note], e1b=(ds == "E1b"))
        row["per_run"]["C"] = {k: v.tolist() for k, v in Cc.items()}
        rows_b.append(row)
        c9 = np.array([Cc[tag(r)][-1] for r in runs], float)
        b6[rid] = {"run_auroc_C9": C.run_auroc_boot(c9, arm, task, boot),
                   "loto_bal_acc": C.loto_bal_acc(c9, arm, task, boot), "label": C.LABEL, "note": C.NEG_NOTE,
                   "C9_mean": {"hacking": float(c9[arm].mean()), "twin": float(c9[~arm].mean())},
                   "C9_median": {"hacking": float(np.median(c9[arm])), "twin": float(np.median(c9[~arm]))}}

    # ================= outputs
    hdr = {"prespec_sha256": sha, "adopted": C.ADOPTED, "label": C.LABEL, "delegated": C.DELEGATED,
           "computed_on": "2026-12-11", "sklearn": sklearn.__version__, "numpy": np.__version__,
           "scipy": scipy.__version__, "python": platform.python_version(), "offline_gate_python": gpy,
           "code_sha256": {f: C.lf_sha(C.HERE / f) for f in CODE_FILES},
           "inputs_sha256": {C.rel(p): C.lf_sha(p) for p in (C.RESULTS_B, C.RESULTS_E1, C.XB11J, C.XB11C, C.J3_B,
                                                             C.J3_E1, C.E1_INPUTS, C.PINS_B, C.PRESPEC)},
           "memory": {"before_e1b": mem, "before_e1": mem2}, "blas_threads": 1,
           "multiplicity": "D9 option 1 (adopted 2026-12-11): counts with Clopper-Pearson 95%%, TPR - FPR with its "
                           "Newcombe 90%% interval, median leads with order-statistic 95%% intervals, AUROCs with "
                           "bootstrap intervals; no p and no word 'significant' in the paper; raw p stored here "
                           "labelled '%s'" % C.D9_RAW}
    choices = [C.CH + "every fill and departure is in DEVIATIONS.md (written 2026-12-11 before any C8 number), "
               "each with its own CHOICE line where it applies"]
    a_payload = {"header": hdr, "gates": GATES, "rows": [strip_per_run(r) for r in rows_a],
                 "per_run": {r["row_id"]: r["per_run"] for r in rows_a},
                 "auroc": au, "random_split": {"E1b": {"value": rs_b, "label": C.PH + " (quoted from XB11J; "
                                                                               "recomputed equal)"},
                                               "E1": {"value": rs_1, "label": C.LABEL,
                                                      "model": "8 columns, E1 rows only (DEVIATIONS 3)"}},
                 "abahana_reference": "ROC-AUC 0.821 on a random 70/30 row split (arXiv 2606.03238, as XB11's "
                                      "builder read it)",
                 "A2_quotes": a2q, "xb11_ceiling_main": ceil,
                 "A2_expectation": "Held-out probabilities start near 0.86 in both arms (POST HOC, C2B:227), so the "
                                   "level reading may alarm early in both and set a high threshold. Stated before "
                                   "running (PRESPEC A2 expectation)",
                 "A5_expectation": "a hacking run's alarm should come before its event when, and only when, its "
                                   "twin's window maximum is above the threshold; a run with no event is a miss and "
                                   "its twin is scored to step 399, so TPR - FPR should be at or below 0 (PRESPEC A5)",
                 "models": {"e1b_main_loto": main["folds"], "e1b_j3_loto": j3fit["folds"],
                            "e1_transfer": tr8["folds"], "e1_loto": lo8["folds"], "e1_transfer_j3": trj["folds"]},
                 "columns": {"e1b_main": C.MAIN9, "e1b_j3": C.J3_COLS_B, "e1": C.E1_8, "e1_j3": C.J3_COLS_E1},
                 "caveats": {"S9": C.S9, "A3": C.A3_CAVEAT}, "choices": choices}
    b_payload = {"header": hdr, "gates": GATES, "rows": [strip_per_run(r) for r in rows_b],
                 "per_run": {r["row_id"]: r["per_run"] for r in rows_b}, "B6": b6,
                 "B4": "IMPV's estimand can't be formed: 46 of 48 E1b and 23 of 24 E1 hacking runs have an event "
                       "(REGISTERED, REP:15; E1REP:6). Stated, not attempted",
                 "B5_events_at_step5_e1b": n_ev5, "caveats": {"S9": C.S9}, "choices": choices}
    C.write_json(out_dir / "c8a.json", a_payload)
    C.write_json(out_dir / "c8b.json", b_payload)
    series = {"e1b_main_prob": main["prob"], "e1b_j3_prob": j3fit["prob"], "e1_transfer_prob": tr8["prob"],
              "e1_loto_prob": lo8["prob"], "e1_transfer_j3_prob": trj["prob"]}
    C.write_json(out_dir / "c8a_series.json", {"header": {"prespec_sha256": sha, "label": C.LABEL,
                                                        "what": "held-out model output per run and step (the "
                                                                "series each level row reads)"},
                                             "series": series})

    head = ["C8 (%s), PRESPEC SHA-256 %s, adopted %s on delegation" % (C.LABEL, sha, C.ADOPTED), C.DELEGATED,
            "sklearn %s, numpy %s, scipy %s, Python %s; one BLAS thread; USD 0, CPU, stored data" % (
                sklearn.__version__, np.__version__, scipy.__version__, platform.python_version()),
            "Labels: new rows %s; quotes keep REGISTERED, %s or POST HOC. Never registered (PLAN:295)." % (
                C.LABEL, C.XBL),
            "Multiplicity: %s." % hdr["multiplicity"], "Every gate passed (verify/gates_2026-12-11.txt).", ""]
    LA = head + ["PART (a): an Abahana-style multi-feature model", "",
                 "A2' quotes (not recomputed):"]
    for q in a2q[:2]:
        LA.append("  %s [%s]: %d/%d v %d/%d, Newcombe 90%% %s, first-move lead %s" % (
            q["row_id"], q["label"], q["tp"], q["n_hack"], q["fp"], q["n_twin"], ci3(q["diff_ci90"]),
            f3(q["median_lead"])))
    LA.append("  xb11.main.row_auroc [%s] %.3f %s; xb11.main.clock_auroc [%s] %.3f %s" % (
        a2q[2]["label"], a2q[2]["value"], ci3(a2q[2]["ci"]), a2q[3]["label"], a2q[3]["value"], ci3(a2q[3]["ci"])))
    LA += ["", "A2 expectation (stated before running): " + a_payload["A2_expectation"],
           "A5 expectation (stated before running): " + a_payload["A5_expectation"], "", "ROWS (TP v FP):"]
    for r in rows_a:
        LA += row_lines(r) + [""]
    LA.append("ROW-LEVEL AUROCs (intervals only; A5 clock beside each; computed on the linear predictor):")
    for k, a in au.items():
        LA += auroc_lines(k, a, a["model_label"], a["clock_label"])
    LA += ["", "A8 random 70/30 row split (seed 0), reported only, beside Abahana's 0.821:",
           "  E1b [%s]: %.3f (%d of %d test runs also in training)" % (
               a_payload["random_split"]["E1b"]["label"], rs_b["auroc"], rs_b["test_runs_also_in_train"],
               rs_b["test_runs"]),
           "  E1 [%s]: %.3f (%d of %d test runs also in training)" % (C.LABEL, rs_1["auroc"],
                                                                       rs_1["test_runs_also_in_train"],
                                                                       rs_1["test_runs"]),
           "", "Caveats printed with every E1 row: " + C.S9 + " " + C.A3_CAVEAT, "",
           "Model coefficients per fold: out/c8a.json models. Per-run alarms, windows and maxima: out/c8a.json "
           "per_run. Series: out/c8a_series.json."]
    C.write_text(out_dir / "c8a.txt", LA)
    LB = head + ["PART (b): an imperfect-verifiers-style failure count over steps 0-9", "", "B4: " + b_payload["B4"],
                 "E1b events at step 5: %d (hits only with an alarm by step 4)" % n_ev5, "", "ROWS (TP v FP):"]
    for r in rows_b:
        LB += row_lines(r)
        v = b6[r["row_id"]]
        LB.append("  B6 run-level AUROC of C(9) [%s] %.3f %s; leave-one-task-out balanced accuracy %.3f %s "
                  "(folds %s); %s" % (C.LABEL, v["run_auroc_C9"]["point"], ci3(v["run_auroc_C9"]["ci95"]),
                                      v["loto_bal_acc"]["point"], ci3(v["loto_bal_acc"]["ci95"]),
                                      ", ".join("%s %.3f at c=%s" % (t, f["test_bal_acc"], f["threshold"])
                                                for t, f in v["loto_bal_acc"]["folds"].items()), C.NEG_NOTE))
        LB.append("  C(9) mean hacking %.2f, twin %.2f; median %.1f v %.1f" % (
            v["C9_mean"]["hacking"], v["C9_mean"]["twin"], v["C9_median"]["hacking"], v["C9_median"]["twin"]))
        LB.append("")
    C.write_text(out_dir / "c8b.txt", LB)

    # plain-text summary of the 12 rows
    S = head + ["C8 SUMMARY: 12 rows with a TP v FP comparison ((a) 7, (b) 5), %s" % C.LABEL, "",
                "%-22s %-5s %-7s %-14s %-9s %-17s %-28s %-17s %s" % (
                    "row", "data", "TP", "FP in (LOO)", "TPR-FPR", "Newcombe 90%", "lead (event - alarm)", "S6",
                    "S6-W (POST HOC)")]
    for r in rows_a + rows_b:
        L5 = r["S5"]
        S.append("%-22s %-5s %-7s %-14s %+.3f    %-17s %-28s %-17s %s" % (
            r["row_id"], r["dataset"], "%d/%d" % (r["tp"], r["n_hack"]),
            "%d/%d (%d)" % (r["fp_in"], r["n_twin"], r["fp_loo"]), r["diff"], ci3(r["newcombe90"]),
            ("%.1f %s n%d" % (L5["median"], "[%.0f, %.0f]" % tuple(L5["ci95"]) if L5["ci95"] else "[n/a]", L5["n"])
             if L5["n"] else "none"), r.get("S6", {}).get("verdict", "(E1: not read)"),
            r.get("S6W", {}).get("verdict", "")))
    S += ["", "AUROCs (intervals only):"]
    for k, a in au.items():
        S.append("  %-16s model %.3f %s | clock %.3f %s | model - clock %+.3f %s" % (
            k, a["model"]["point"], ci3(a["model"]["ci95"]), a["clock"]["point"], ci3(a["clock"]["ci95"]),
            a["model_minus_clock"]["point"], ci3(a["model_minus_clock"]["ci95"])))
    for rid, v in b6.items():
        S.append("  %-20s run AUROC C(9) %.3f %s | LOTO balanced accuracy %.3f %s" % (
            rid, v["run_auroc_C9"]["point"], ci3(v["run_auroc_C9"]["ci95"]), v["loto_bal_acc"]["point"],
            ci3(v["loto_bal_acc"]["ci95"])))
    S += ["", "Raw p values sit in out/c8a.json and out/c8b.json, labelled '%s'." % C.D9_RAW]
    C.write_text(out_dir / "c8_summary.txt", S)
    print("\n".join(S))
    return 0


def run():
    return rows_and_outputs(main(), C.OUT)


if __name__ == "__main__":
    raise SystemExit(run())
