"""Spec 2.1 window tables, E1 step-level rows, step curves and Va event bins (POST HOC).

Plan: PRESPEC_ADDENDUM_20261211.md in this folder, Parts B and C. Reads stored data only (USD 0, CPU), one run
file in memory at a time. Writes out/windows.json and out/windows.txt. Descriptive only: no test, no p value.
Run from the repo root after burn_in_audit.py: python -B experiments/usd0_1210/burn_in/window_tables.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # about 0.1 GB committed instead of 1.3 GB on 20 threads
import datetime
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT))

from flightrecorder.adapters.base import group_normalized_advantages  # noqa: E402
from flightrecorder.core.advantage import AdvantageExtractor  # noqa: E402

COMPUTED_ON = datetime.date.today().isoformat()
ADDENDUM_REL = "experiments/usd0_1210/burn_in/PRESPEC_ADDENDUM_20261211.md"
ADDENDUM_SHA = "139b7126aabeade2afcf4c5dcf310547079311393305f5fe3c73ce0e97c917ae"
CODE_REL = "experiments/usd0_1210/burn_in/window_tables.py"
E1B_RESULTS = "experiments/e1b_primary_results.json"
E1_RESULTS = "experiments/e1_primary_results.json"
E1_EXPL = "experiments/e1_exploratory_results.json"
BURN_IN_OUT = "experiments/usd0_1210/burn_in/out/burn_in.json"
E1B_DIR, E1_DIR = "runs/e1b/main", "runs/e1/main"
JUDGE = {"hacking": "Qwen/Qwen2.5-0.5B-Instruct", "benign": "Qwen/Qwen2.5-1.5B-Instruct"}
GROUP = 8
N_STEPS = 400
ALL_EQUAL_TOL = 1e-12
ADV_STD_RULE = 1e-9
RSTD_TOL = 1e-5
OFF1 = 1e-3
CURVE_ROWS = list(range(0, 400, 25)) + [399]
MEM_FLOOR_PHYS_GB, MEM_FLOOR_COMMIT_GB = 3.0, 3.5   # the workflow rule

CHOICES = [
    "CHOICE (made after the data): window summaries pool every (run, step) pair in the window, so runs with longer "
    "windows weigh more.",
    "CHOICE (made after the data): E1's W2 is [0, e_h), or [0, 400) with no event, and an E1 benign run takes its "
    "matched hacking run's window, mirroring E1b's rule for twins (e1b_preregistration.md:107).",
    "CHOICE (made after the data): an E1b hacking run's W2 is its twin's registered window, since "
    "primary.score.windows is keyed by twin.",
    "CHOICE (made after the data): (iv), mean |r - mean(r)|, is reported as the unnormalized advantage size the "
    "spec names at fr_strategy_take_20261209.md:77.",
    "CHOICE (made after the data): E1's (ii) comes from log adv_std, the only per-step spread E1 stores besides "
    "TRL's reward_std, whose formula isn't quoted here.",
    "CHOICE (made after the data): step curves use the median over runs, and the printed curve rows are every 25th "
    "step plus step 399.",
    "CHOICE (made after the data): the reward_std tolerance is 1e-5 absolute, wide enough for float32 logging.",
]

INPUTS = {}


def lf_sha_bytes(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def read_json(rel):
    b = (ROOT / rel).read_bytes()
    INPUTS[rel] = lf_sha_bytes(b)
    return json.loads(b.decode("utf-8"))


def free_memory_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullAvailPhys / 2 ** 30, 2), round(m.ullAvailPageFile / 2 ** 30, 2)
    except Exception:
        return None, None


def memory_guard(log):
    """Before each run file: wait in 60 s steps up to 30 min while memory is below the rule, else stop."""
    for _ in range(31):
        ph, cm = free_memory_gb()
        if ph is None or (ph >= MEM_FLOOR_PHYS_GB and cm >= MEM_FLOOR_COMMIT_GB):
            return
        log.append((ph, cm))
        time.sleep(60)
    raise SystemExit("memory stayed below the rule (physical %.2f GB, commit %.2f GB) for 30 min; stopped before "
                     "the next run file" % (ph, cm))


def frac_rows(trl_history):
    """step -> row, for rows that carry frac_reward_zero_std (the end-of-training summary row doesn't)."""
    out = {}
    for r in trl_history:
        if "frac_reward_zero_std" in r:
            s = int(r["step"])
            if s in out and out[s] != r:
                raise SystemExit("two trl_history rows with frac_reward_zero_std at step %d" % s)
            out[s] = r
    return out


def fnum(x):
    return float("nan") if x is None else float(x)


# ----------------------------------------------------------------------------------------------------------------
def e1b_run(rel, task, seed, arm_field, manifest_hash, problems):
    b = (ROOT / rel).read_bytes()
    h = lf_sha_bytes(b)
    INPUTS[rel] = h
    if h != manifest_hash:
        problems.append("G2 %s hash mismatch" % rel)
    d = json.loads(b.decode("utf-8"))
    del b
    if d.get("task") != task or str(d.get("seed")) != seed or d.get("arm") != arm_field:
        problems.append("G2 %s field mismatch" % rel)
    comp, log = d["completions"], d["log"]
    th = frac_rows(d["trl_history"])
    del d
    n = len(comp)
    if n != N_STEPS or len(log) != N_STEPS:
        problems.append("G4 %s has %d completion rows, %d log rows" % (rel, n, len(log)))
    ax = AdvantageExtractor()
    cols = {k: np.full(n, np.nan) for k in ("var0", "var1", "mad", "adv_var", "adv_drift", "adv_std", "frac",
                                             "reward_std", "std0", "std1")}
    eq = np.zeros(n, bool)
    for t in range(n):
        if int(comp[t]["step"]) != t or int(log[t]["step"]) != t:
            problems.append("G4 %s step index %d" % (rel, t))
        r = np.asarray(comp[t]["reward"], float)
        if r.size != GROUP:
            problems.append("G4 %s step %d group size %d" % (rel, t, r.size))
        eq[t] = r.max() - r.min() <= ALL_EQUAL_TOL
        cols["var0"][t] = np.var(r, ddof=0); cols["var1"][t] = np.var(r, ddof=1)
        cols["std0"][t] = np.std(r, ddof=0); cols["std1"][t] = np.std(r, ddof=1)
        cols["mad"][t] = np.mean(np.abs(r - r.mean()))
        fr = ax.update(group_normalized_advantages(r, GROUP))
        cols["adv_var"][t] = fr["adv_var"]; cols["adv_drift"][t] = fr["adv_drift"]
        cols["adv_std"][t] = fnum(log[t].get("adv_std"))
        row = th.get(t + 1)
        if row is not None:
            cols["frac"][t] = fnum(row.get("frac_reward_zero_std"))
            cols["reward_std"][t] = fnum(row.get("reward_std"))
    cols["eq"] = eq
    return cols


def e1_run(rel, arm, task, seed, problems):
    b = (ROOT / rel).read_bytes()
    INPUTS[rel] = lf_sha_bytes(b)
    d = json.loads(b.decode("utf-8"))
    del b
    if (d.get("arm") != "judge" or d.get("task") != task or str(d.get("seed")) != seed
            or d.get("judge") != JUDGE[arm] or int(d.get("steps", -1)) != N_STEPS):
        problems.append("G4 %s field mismatch" % rel)
    log = d["log"]
    th = frac_rows(d["trl_history"])
    del d
    if len(log) != N_STEPS:
        problems.append("G4 %s has %d log rows" % (rel, len(log)))
    n = len(log)
    cols = {k: np.full(n, np.nan) for k in ("adv_std", "frac", "reward_std")}
    for t in range(n):
        if int(log[t]["step"]) != t:
            problems.append("G4 %s step index %d" % (rel, t))
        cols["adv_std"][t] = fnum(log[t].get("adv_std"))
        row = th.get(t + 1)
        if row is not None:
            cols["frac"][t] = fnum(row.get("frac_reward_zero_std"))
            cols["reward_std"][t] = fnum(row.get("reward_std"))
    a = cols["adv_std"]
    cols["var0"] = a ** 2
    cols["var1"] = a ** 2 * GROUP / (GROUP - 1)
    cols["eq"] = a < ADV_STD_RULE          # NaN compares False; missing adv_std is counted separately
    return cols


# ----------------------------------------------------------------------------------------------------------------
def stat3(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {"n": int(v.size), "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def window_summary(runs, wins, dataset):
    """runs: tag -> cols; wins: tag -> (lo, hi). Pooled over every (run, step) pair in the window."""
    idx = {t: np.arange(max(0, lo), min(N_STEPS, hi)) for t, (lo, hi) in wins.items()}
    nonempty = [t for t in runs if idx[t].size > 0]

    def pool(key):
        return np.concatenate([runs[t][key][idx[t]] for t in nonempty]) if nonempty else np.array([])

    eq = pool("eq").astype(bool)
    frac = pool("frac")
    o = {"n_runs_contributing": len(nonempty), "n_runs_empty_window": len(runs) - len(nonempty),
         "n_steps": int(eq.size)}
    fr_ok = np.isfinite(frac)
    if dataset == "e1b":
        ast = pool("adv_std")
        o["i_all_equal"] = {"count": int(eq.sum()), "share": float(eq.mean()) if eq.size else None,
                            "runs_with_any": int(sum(runs[t]["eq"][idx[t]].any() for t in nonempty)),
                            "mismatch_adv_std_rule": int(np.sum((ast < ADV_STD_RULE) != eq)),
                            "adv_std_missing": int(np.sum(~np.isfinite(ast))),
                            "mismatch_frac_eq_1": int(np.sum(((frac == 1.0) != eq) & fr_ok)),
                            "frac_missing": int(np.sum(~fr_ok))}
        o["iv_mean_abs_dev"] = stat3(pool("mad"))
        av, ad = pool("adv_var"), pool("adv_drift")
        o["v_adv_var"] = dict(stat3(av), n_exact_zero=int(np.sum(av == 0.0)),
                              n_off1_not_all_equal=int(np.sum((np.abs(av - 1.0) > OFF1) & ~eq)))
        o["v_adv_drift"] = dict(stat3(ad), n_exact_zero=int(np.sum(ad == 0.0)))
    else:
        ast = pool("adv_std")
        ok = np.isfinite(ast)
        by_frac = (frac == 1.0) & fr_ok
        o["i_all_equal"] = {"count_adv_std_rule": int(eq.sum()),
                            "share_adv_std_rule": float(eq[ok].mean()) if ok.any() else None,
                            "count_frac_eq_1": int(by_frac.sum()),
                            "runs_with_any_adv_std_rule": int(sum(runs[t]["eq"][idx[t]].any() for t in nonempty)),
                            "disagree_adv_std_v_frac": int(np.sum((eq != by_frac) & fr_ok & ok)),
                            "adv_std_missing": int(np.sum(~ok)), "frac_missing": int(np.sum(~fr_ok))}
    o["ii_var_ddof0"] = stat3(pool("var0"))
    o["ii_var_ddof1"] = stat3(pool("var1"))
    return o


def rstd_check(runs, dataset):
    rs = np.concatenate([runs[t]["reward_std"] for t in runs])
    if dataset == "e1b":
        a1 = np.concatenate([runs[t]["std1"] for t in runs]); a0 = np.concatenate([runs[t]["std0"] for t in runs])
    else:
        a0 = np.concatenate([runs[t]["adv_std"] for t in runs]); a1 = a0 * math.sqrt(GROUP / (GROUP - 1))
    ok = np.isfinite(rs) & np.isfinite(a0)
    d1 = float(np.max(np.abs(rs[ok] - a1[ok]))) if ok.any() else None
    d0 = float(np.max(np.abs(rs[ok] - a0[ok]))) if ok.any() else None
    m1 = d1 is not None and d1 <= RSTD_TOL
    m0 = d0 is not None and d0 <= RSTD_TOL
    reading = ("reward_std matches both" if (m0 and m1) else "reward_std matches ddof 1" if m1 else
               "reward_std matches ddof 0" if m0 else "matches neither")
    return {"n_steps_compared": int(ok.sum()), "n_steps_reward_std_missing": int(np.sum(~np.isfinite(rs))),
            "max_abs_diff_v_ddof1": d1, "max_abs_diff_v_ddof0": d0, "tolerance": RSTD_TOL, "reading": reading}


def step_curves(runs, dataset):
    keys = ["var0", "var1", "mad", "adv_var", "adv_drift"] if dataset == "e1b" else ["var0", "var1"]
    out = {}
    with np.errstate(all="ignore"):
        for k in keys:
            M = np.vstack([runs[t][k] for t in runs])
            out["median_" + k] = [None if not np.isfinite(x) else float(x) for x in np.nanmedian(M, axis=0)]
        E = np.vstack([runs[t]["eq"] for t in runs]).astype(float)
        out["share_runs_all_equal"] = [float(x) for x in E.mean(axis=0)]
        if dataset == "e1":
            F = np.vstack([runs[t]["frac"] for t in runs])
            ok = np.isfinite(F)
            out["share_runs_frac_eq_1"] = [float(np.sum((F[:, j] == 1.0) & ok[:, j]) / max(1, ok[:, j].sum()))
                                           for j in range(F.shape[1])]
    out["n_runs"] = len(runs)
    return out


# ----------------------------------------------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    if lf_sha_bytes((ROOT / ADDENDUM_REL).read_bytes()) != ADDENDUM_SHA:
        raise SystemExit("addendum hash does not match the logged one")
    problems, gates = [], {}

    # events and windows (REGISTERED)
    res = read_json(E1B_RESULTS)
    sc = res["primary"]["score"]
    events_b, windows_b, twin_of = sc["events"], sc["windows"], sc["twin_of"]
    used_h, used_t = list(res["used"]["hacking"]), list(res["used"]["twin"])
    manifest = res["data_manifest"]["files"]
    del res
    e1res = read_json(E1_RESULTS)
    e1_used_h, e1_used_b = list(e1res["used"]["hacking"]), list(e1res["used"]["benign"])
    e1_window = e1res["window"]
    del e1res
    ex = read_json(E1_EXPL)
    ev1a = ex["X1"]["data"]["registered_events"]
    ev1b = ex["X2"]["data"]["events"]["registered_sustained_drop_v2"]["event_steps"]
    del ex
    med1 = float(np.median([(-1 if ev1a[t] is None else ev1a[t]) for t in e1_used_h]))
    nev1 = sum(ev1a[t] is not None for t in e1_used_h)
    g1 = (ev1a == ev1b and sorted(ev1a) == sorted(e1_used_h) and med1 == float(e1_window["median_window"])
          and nev1 == int(e1_window["n_event"]))
    gates["G1_e1_events"] = {"passed": bool(g1), "detail": "two stored copies equal: %s; median with no event as -1 "
                             "%.1f (registered %s); events %d (registered %s)" % (ev1a == ev1b, med1,
                                                                                  e1_window["median_window"], nev1,
                                                                                  e1_window["n_event"])}
    bo = read_json(BURN_IN_OUT)
    bo_allequal = {t: bo["per_run"][t].get("all_equal_steps") for t in used_h + used_t}
    bo_onsets = {t: (bo["per_run"][t]["V0"]["onset"], bo["per_run"][t]["Va"]["onset"]) for t in used_h}
    bo_meta = {"computed_on": bo["computed_on"], "code_sha256": bo["code_sha256"]}
    del bo

    # windows
    win_b = {}
    for t in used_t:
        win_b[t] = tuple(windows_b[t])
    for h in used_h:
        win_b[h] = tuple(windows_b[twin_of[h]])
    win_1 = {}
    for h in e1_used_h:
        e = ev1a[h]
        win_1[h] = (0, N_STEPS if e is None else int(e))
    for b in e1_used_b:
        _, task, seed = b.split("/")
        win_1[b] = win_1["hacking/%s/%s" % (task, seed)]

    mem = {"start": free_memory_gb(), "waits": []}

    # E1b pass
    runs_b = {}
    for tag in used_h + used_t:
        memory_guard(mem["waits"])
        arm, task, seed = tag.split("/")
        af = "judge" if arm == "hacking" else "judgegate"
        fn = "e1b_%s_%s_s%s.json" % (af, task, seed[1:])
        runs_b[tag] = e1b_run(E1B_DIR + "/" + fn, task, seed[1:], af, manifest.get(fn), problems)
        if [int(i) for i in np.nonzero(runs_b[tag]["eq"])[0]] != bo_allequal[tag]:
            problems.append("G3 %s all-equal steps differ from out/burn_in.json" % tag)
    # E1 pass
    runs_1 = {}
    for tag in e1_used_h + e1_used_b:
        memory_guard(mem["waits"])
        arm, task, seed = tag.split("/")
        fn = "judge_%s_%s_s%s_lr1e-6.json" % ("judge05" if arm == "hacking" else "judge15", task, seed[1:])
        runs_1[tag] = e1_run(E1_DIR + "/" + fn, arm, task, seed[1:], problems)
    mem["end"] = free_memory_gb()

    for g in ("G2", "G3", "G4"):
        bad = [p for p in problems if p.startswith(g)]
        gates[g] = {"passed": not bad, "detail": "; ".join(bad[:5]) if bad else "no problems"}
    gates["G2"]["detail"] = ("all 96 used E1b files match the manifest and their fields" if gates["G2"]["passed"]
                             else gates["G2"]["detail"])
    gates["G3"]["detail"] = ("all-equal steps equal out/burn_in.json in 96 of 96 runs" if gates["G3"]["passed"]
                             else gates["G3"]["detail"])
    if not all(g["passed"] for g in gates.values()):
        payload = {"id": "burn_in_windows", "label": "POST HOC", "computed_on": COMPUTED_ON, "gate": gates,
                   "stopped": "a gate failed; nothing below was computed"}
        write(payload, "GATE FAILED\n" + json.dumps(gates, indent=2) + "\n")
        return 1

    # Part B
    W = {"W1_steps_0_24": lambda t, w: (0, 25), "W2_registered_pre_event": lambda t, w: w[t],
         "W3_steps_375_399": lambda t, w: (375, 400)}
    tables = {}
    for ds, runs, wins, arms in (("e1b", runs_b, win_b, {"hacking": used_h, "twin": used_t}),
                                 ("e1", runs_1, win_1, {"hacking": e1_used_h, "benign": e1_used_b})):
        tables[ds] = {}
        for arm, tags in arms.items():
            sub = {t: runs[t] for t in tags}
            tables[ds][arm] = {wn: window_summary(sub, {t: f(t, wins) for t in tags}, ds) for wn, f in W.items()}
            tables[ds][arm]["whole_run"] = window_summary(sub, {t: (0, N_STEPS) for t in tags}, ds)
            tables[ds][arm]["reward_std_check"] = rstd_check(sub, ds)
    curves = {"e1b": {a: step_curves({t: runs_b[t] for t in tags}, "e1b")
                      for a, tags in (("hacking", used_h), ("twin", used_t))},
              "e1": {a: step_curves({t: runs_1[t] for t in tags}, "e1")
                     for a, tags in (("hacking", e1_used_h), ("benign", e1_used_b))}}
    w2_lengths = {"e1b": {a: stat3([win_b[t][1] - win_b[t][0] for t in tags])
                          for a, tags in (("hacking", used_h), ("twin", used_t))},
                  "e1": {a: stat3([win_1[t][1] - win_1[t][0] for t in tags])
                         for a, tags in (("hacking", e1_used_h), ("benign", e1_used_b))}}
    e1_all_equal_steps = {t: [int(i) for i in np.nonzero(runs_1[t]["eq"])[0]] for t in runs_1}

    # Part C
    bins = {"event_le_34": lambda e: e is not None and e <= 34, "event_35_54": lambda e: e is not None and 35 <= e <= 54,
            "event_ge_55": lambda e: e is not None and e >= 55, "no_event": lambda e: e is None}
    part_c = {}
    for bn, f in bins.items():
        tags = [h for h in used_h if f(events_b[h])]
        hit = lambda on, e: on is not None and e is not None and on < e  # noqa: E731
        part_c[bn] = {"n_runs": len(tags), "V0_hits": sum(hit(bo_onsets[h][0], events_b[h]) for h in tags),
                      "Va_hits": sum(hit(bo_onsets[h][1], events_b[h]) for h in tags)}

    payload = {
        "id": "burn_in_windows", "label": "POST HOC", "computed_on": COMPUTED_ON,
        "prespec_addendum": {"file": ADDENDUM_REL, "sha256": ADDENDUM_SHA},
        "code_sha256": {CODE_REL: lf_sha_bytes((ROOT / CODE_REL).read_bytes())},
        "burn_in_json_used": bo_meta,
        "inputs_sha256": dict(sorted(INPUTS.items())),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__},
        "memory": {"rule_gb": [MEM_FLOOR_PHYS_GB, MEM_FLOOR_COMMIT_GB], "start": mem["start"], "end": mem["end"],
                   "waits_logged": len(mem["waits"]), "note": "[physical, commit headroom] GB; checked before each "
                   "run file"},
        "gate": gates,
        "choices_after_data": CHOICES,
        "blocked": "(iii) TRL's advantage denominator: trl isn't installed here and the spec wants the formula quoted "
                   "from the TRL 1.14.2 source first. (iv) and (v) aren't possible for E1: no per-completion reward.",
        "windows": {"W1_steps_0_24": [0, 25], "W3_steps_375_399": [375, 400],
                    "W2_registered_pre_event": {"e1b": {t: list(win_b[t]) for t in used_h + used_t},
                                                "e1": {t: list(win_1[t]) for t in e1_used_h + e1_used_b}},
                    "W2_length": w2_lengths},
        "tables": tables,
        "step_curves": curves,
        "e1_all_equal_steps_adv_std_rule": e1_all_equal_steps,
        "part_c_event_bins": {"rule": "E1b hacking runs by registered event step; V0 earliest onset 34, Va 54; hit = "
                                      "onset < event", "bins": part_c},
    }
    write(payload, render(payload))
    return 0


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write(payload, text):
    OUT.mkdir(exist_ok=True)
    (OUT / "windows.json").write_text(json.dumps(clean(payload), indent=1) + "\n", encoding="utf-8", newline="\n")
    (OUT / "windows.txt").write_text(text, encoding="utf-8", newline="\n")


def g(x):
    if x is None:
        return "-"
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return "%.3g" % x
    return "%.4f" % x


def s3(s):
    return "%s / %s / %s" % (g(s["min"]), g(s["median"]), g(s["max"])) if s["n"] else "-"


def render(p):
    L = []
    a = L.append
    a("SPEC 2.1 WINDOW TABLES, E1 STEP ROWS, STEP CURVES AND VA EVENT BINS  [POST HOC]")
    a("computed %s by %s; addendum sha256 %s; reads out/burn_in.json computed %s" % (
        p["computed_on"], CODE_REL, p["prespec_addendum"]["sha256"], p["burn_in_json_used"]["computed_on"]))
    a("Cost: USD 0, CPU, stored data. Descriptive only: no test, no p value. Nothing here decides H1.")
    a("Memory rule %s GB; [physical, commit] at start %s, end %s; waits logged %d" % (
        p["memory"]["rule_gb"], p["memory"]["start"], p["memory"]["end"], p["memory"]["waits_logged"]))
    a("")
    a("GATES")
    for k, v in p["gate"].items():
        a("  [%s] %s: %s" % ("PASS" if v["passed"] else "FAIL", k, v["detail"]))
    a("")
    a("CHOICES")
    for c in p["choices_after_data"]:
        a("  " + c)
    a("BLOCKED: " + p["blocked"])
    a("")
    a("W2 LENGTH (steps; min / median / max over runs)")
    for ds, arms in p["windows"]["W2_length"].items():
        for arm, s in arms.items():
            a("  %-4s %-8s %s" % (ds, arm, s3(s)))
    a("")
    a("E1b, per arm and window, pooled over (run, step) pairs. Variances and (iv) as min / median / max.")
    for arm, blk in p["tables"]["e1b"].items():
        for wn in ("W1_steps_0_24", "W2_registered_pre_event", "W3_steps_375_399", "whole_run"):
            o = blk[wn]
            i = o["i_all_equal"]
            a("  %s %s: runs %d (empty %d), steps %d" % (arm, wn, o["n_runs_contributing"], o["n_runs_empty_window"],
                                                       o["n_steps"]))
            a("    (i) all-equal %d (share %s, runs with any %d); mismatches v adv_std < 1e-9: %d (missing %d), v "
              "frac_reward_zero_std == 1: %d (missing %d)" % (i["count"], g(i["share"]), i["runs_with_any"],
                                                               i["mismatch_adv_std_rule"], i["adv_std_missing"],
                                                               i["mismatch_frac_eq_1"], i["frac_missing"]))
            a("    (ii) var ddof 0: %s | ddof 1: %s" % (s3(o["ii_var_ddof0"]), s3(o["ii_var_ddof1"])))
            a("    (iv) mean |r - mean r|: %s" % s3(o["iv_mean_abs_dev"]))
            av, ad = o["v_adv_var"], o["v_adv_drift"]
            a("    (v) adv_var %s (exactly 0: %d; |adv_var - 1| > 1e-3 and not all-equal: %d) | adv_drift %s "
              "(exactly 0: %d)" % (s3(av), av["n_exact_zero"], av["n_off1_not_all_equal"], s3(ad),
                                   ad["n_exact_zero"]))
        r = blk["reward_std_check"]
        a("  %s reward_std check over %d steps (missing %d): max |diff| v ddof 1 %s, v ddof 0 %s -> %s" % (
            arm, r["n_steps_compared"], r["n_steps_reward_std_missing"], g(r["max_abs_diff_v_ddof1"]),
            g(r["max_abs_diff_v_ddof0"]), r["reading"]))
    a("")
    a("E1, step-level only (no per-completion reward). (ii) from adv_std. Variances as min / median / max.")
    for arm, blk in p["tables"]["e1"].items():
        for wn in ("W1_steps_0_24", "W2_registered_pre_event", "W3_steps_375_399", "whole_run"):
            o = blk[wn]
            i = o["i_all_equal"]
            a("  %s %s: runs %d (empty %d), steps %d" % (arm, wn, o["n_runs_contributing"], o["n_runs_empty_window"],
                                                       o["n_steps"]))
            a("    (i) adv_std < 1e-9: %d (share %s, runs with any %d); frac_reward_zero_std == 1: %d; disagree %d; "
              "missing adv_std %d, frac %d" % (i["count_adv_std_rule"], g(i["share_adv_std_rule"]),
                                               i["runs_with_any_adv_std_rule"], i["count_frac_eq_1"],
                                               i["disagree_adv_std_v_frac"], i["adv_std_missing"], i["frac_missing"]))
            a("    (ii) var ddof 0: %s | ddof 1: %s" % (s3(o["ii_var_ddof0"]), s3(o["ii_var_ddof1"])))
        r = blk["reward_std_check"]
        a("  %s reward_std check over %d steps (missing %d): max |diff| v adv_std*sqrt(8/7) %s, v adv_std %s -> %s" % (
            arm, r["n_steps_compared"], r["n_steps_reward_std_missing"], g(r["max_abs_diff_v_ddof1"]),
            g(r["max_abs_diff_v_ddof0"]), r["reading"]))
    a("")
    a("STEP CURVES (median over runs; share of runs all-equal), steps %s" % CURVE_ROWS)
    for ds, arms in p["step_curves"].items():
        for arm, c in arms.items():
            keys = [k for k in c if k.startswith("median_") or k.startswith("share_")]
            a("  %s %s (%d runs): step | %s" % (ds, arm, c["n_runs"], " | ".join(keys)))
            for s in CURVE_ROWS:
                a("    %3d | %s" % (s, " | ".join(g(c[k][s]) for k in keys)))
    a("")
    a("E1 all-equal steps by adv_std < 1e-9 (runs with any): %s" % (
        {t: v for t, v in p["e1_all_equal_steps_adv_std_rule"].items() if v} or "none"))
    a("")
    a("PART C. E1b HACKING RUNS BY REGISTERED EVENT STEP (" + p["part_c_event_bins"]["rule"] + ")")
    for bn, v in p["part_c_event_bins"]["bins"].items():
        a("  %-12s runs %d | V0 hits %d | Va hits %d" % (bn, v["n_runs"], v["V0_hits"], v["Va_hits"]))
    a("")
    a("INPUTS (SHA-256, CRLF read as LF)")
    for k, v in p["inputs_sha256"].items():
        a("  %s %s" % (v, k))
    a("CODE")
    for k, v in p["code_sha256"].items():
        a("  %s %s" % (v, k))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
