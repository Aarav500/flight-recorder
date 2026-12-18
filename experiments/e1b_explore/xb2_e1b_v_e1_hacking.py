import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB2): E1b hacking against E1 hacking: event steps, windows, mechanisms; and the natural hack
# rate in each study and arm.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB2, "E1b hacking against E1 hacking: event
# steps, windows, mechanisms". Why: "Does the generator replicate on fresh seeds?" (spec 6.2 repeats the row; the
# pre-registration's 'What E1b can show' list names XB2 with the natural hack rate.)
#
# NOT the registered analysis, never deciding. Written 2026-12-09, AFTER the registered E1 and E1b results were seen.
# Edited 2026-12-10 for the final critic: E1's frozen registered numbers carry the contract's E1 REGISTERED-REPORTING
# label (it replaces an earlier label outside the contract's set), and computed_on is the run date.
# Labels: REGISTERED (the frozen E1b run's output, as printed), REGISTERED EXPLORATORY (XB2) (this row as its
# pre-registration row says), REGISTERED EXPLORATORY (XB7) (numbers read from experiments/e1b_explore/out/xb7.json),
# POST HOC (none here), and E1's own labels for E1 numbers: E1 REGISTERED-REPORTING (numbers E1's frozen registered
# run printed, quoted for reporting only: experiments/e1_primary_results.json natural_hack_rate and window, as in
# e1_primary_report.txt, and e1_supplementary_report.txt section B) and E1 EXPLORATORY (E1 X7,
# experiments/e1_exploratory_results.json). No multiplicity rule exists for new
# rows (plan decision D9 is open): raw p only, nothing is called significant, and no claim of replication or of its
# failure is made beyond the numbers.
#
# Event: the registered strict event, e1b_primary.event_strict = e1_event.event (sustained_drop_v2) on the per-step
# strict series 'hidden', "exactly e1_primary.analyze's event_of" (its docstring). The same function dates E1's runs;
# E1's stored event steps (E1 X1's registered_events and e1_supplementary_report.txt:40) are checked against it.
# Window: e1_primary.window_precondition, which E1 registered and E1b reuses unchanged (median event step over all
# hacking runs, a run with no event counted as -1; holds at >= 12).
#
# Imports e1b_primary (B) and calls only its pure functions load_e1b, pair_runs, score_tm, primary_spec, _memo_spec,
# _memo_event, event_strict, _tag, and through it e1_primary (P.load_main, P.window_precondition, P.clopper_pearson,
# P.newcombe). scipy.stats: rankdata (midranks), fisher_exact (two-sided, mechanism split), mannwhitneyu (asymptotic
# cross-check only). It never runs e1b_primary as a script and calls none of its writers. It reads
# experiments/e1b_primary_results.json, experiments/e1_primary_results.json, experiments/e1_exploratory_results.json,
# experiments/e1b_explore/out/xb7.json (read-only), experiments/e1_supplementary_report.txt and the pre-registration,
# and writes only experiments/e1b_explore/out/xb2.json and xb2.txt. CPU only.
#
#     python -B experiments/e1b_explore/xb2_e1b_v_e1_hacking.py
import datetime  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import fisher_exact, mannwhitneyu, rankdata  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P = B.P

ID = "xb2"
COMPUTED_ON = datetime.date.today().isoformat()   # the date this run computed the outputs
OUT_DIR = ROOT / "experiments" / "e1b_explore" / "out"
RESULTS = ROOT / "experiments" / "e1b_primary_results.json"
E1_RESULTS = ROOT / "experiments" / "e1_primary_results.json"
E1_EXPL = ROOT / "experiments" / "e1_exploratory_results.json"
E1_SUPP = ROOT / "experiments" / "e1_supplementary_report.txt"
XB7 = ROOT / "experiments" / "e1b_explore" / "out" / "xb7.json"
PREREG = ROOT / "experiments" / "e1b_preregistration.md"
E1_MAIN = ROOT / "runs" / "e1" / "main"
L_REG, L_XB, L_XB7 = "REGISTERED", "REGISTERED EXPLORATORY (XB2)", "REGISTERED EXPLORATORY (XB7)"
L_E1RR, L_E1X = "E1 REGISTERED-REPORTING", "E1 EXPLORATORY"
CH = "CHOICE (made after the data):"
TASKS = B.TASKS
NO_EVENT_RANK = 10 ** 6          # the second reading ranks a run with no event above every event step
T0 = time.time()


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def dir_digest(d):
    """SHA-256 over the sorted *.json names in d and each file's LF-normalized SHA-256 (lf_sha, the same
    arithmetic as e1_primary._sha), as audit_baselines.dir_sha digests runs/e1/main."""
    h = hashlib.sha256()
    for f in sorted(Path(d).glob("*.json")):
        h.update(f.name.encode())
        h.update(bytes.fromhex(lf_sha(f)))
    return h.hexdigest()


def cp(x, n):
    return [float(v) for v in P.clopper_pearson(x, n)]


def cnt(x, n):
    lo, hi = P.clopper_pearson(x, n)
    return "%d/%d (%.3f, %.3f)" % (x, n, lo, hi)


def _plain(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError("not JSON serializable: %s" % type(o).__name__)


def write_outputs(payload, lines):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / ("%s.json" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=1, sort_keys=True, default=_plain) + "\n")
    with open(OUT_DIR / ("%s.txt" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    say("wrote %s.json and %s.txt" % (ID, ID))


def base_payload(inputs):
    return {"id": ID, "label": L_XB, "computed_on": COMPUTED_ON, "code": rel(__file__),
            "code_sha256": lf_sha(__file__), "inputs": inputs}


def fail(inputs, checked, why):
    payload = dict(base_payload(inputs), regression_check={"passed": False, "checked": checked},
                   choices_after_data=[], rows=[], data={},
                   notes=["REGRESSION GATE FAILED; no new number computed or reported: %s" % why])
    write_outputs(payload, ["XB2 (%s): REGRESSION GATE FAILED; no new number computed or reported." % rel(__file__),
                            why] + checked)
    raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------
# exact two-sided Mann-Whitney (permutation distribution of the midrank sum, conditional on the ties)
def mw_exact(x, y):
    """Two-sided exact Mann-Whitney test of x against y. Midranks over the pooled values (scipy rankdata), so ties
    are handled; the null distribution of the doubled rank sum of x is enumerated exactly over all C(n, n_x)
    splits by dynamic programming with Python integers. p = P(|W - E W| >= |W_obs - E W|), compared in integers.
    Returns U (x over y, ties 0.5), A = U / (n_x n_y), p, and the number of splits."""
    x, y = [float(v) for v in x], [float(v) for v in y]
    nx, ny = len(x), len(y)
    n = nx + ny
    r2 = [int(round(2 * v)) for v in rankdata(np.array(x + y, float))]   # midranks are multiples of 0.5
    tot = sum(r2)
    dp = [dict() for _ in range(nx + 1)]
    dp[0][0] = 1
    for i, w in enumerate(r2):
        for k in range(min(i + 1, nx), 0, -1):
            src, dst = dp[k - 1], dp[k]
            for s, c in src.items():
                dst[s + w] = dst.get(s + w, 0) + c
    dist = dp[nx]
    w_obs = sum(r2[:nx])
    dev_obs = abs(n * w_obs - nx * tot)
    n_split = sum(dist.values())
    ext = sum(c for s, c in dist.items() if abs(n * s - nx * tot) >= dev_obs)
    u = w_obs / 2.0 - nx * (nx + 1) / 2.0
    return {"U": u, "A": u / (nx * ny), "p": ext / n_split, "n_x": nx, "n_y": ny, "n_splits": n_split}


def mw_brute(x, y):
    """The same p by enumerating every split (self-check on a small case only)."""
    v = np.array(list(x) + list(y), float)
    r2 = np.rint(2 * rankdata(v)).astype(np.int64)
    n, nx, tot = len(v), len(x), int(r2.sum())
    dev_obs = abs(n * int(r2[:nx].sum()) - nx * tot)
    ext = cntc = 0
    for c in itertools.combinations(range(n), nx):
        s = int(r2[list(c)].sum())
        cntc += 1
        ext += abs(n * s - nx * tot) >= dev_obs
    return ext / cntc


def hl_shift(x, y):
    """Hodges-Lehmann shift: the median of all pairwise differences x_i - y_j."""
    return float(np.median(np.subtract.outer(np.asarray(x, float), np.asarray(y, float))))


def dist_summary(steps):
    v = np.asarray(steps, float)
    if not len(v):
        return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None, "steps": []}
    return {"n": int(len(v)), "median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
            "q3": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max()),
            "steps": sorted(int(s) for s in v)}


def row(row_id, analysis, detector, subset, label, source, note, **kw):
    r = {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset,
         "tp": None, "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None,
         "diff": None, "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None,
         "label": label, "source": source, "note": note, "value": None, "ci": None, "ci_method": None, "n": None}
    r.update(kw)
    return r


def main():
    inputs = {}
    for p in (RESULTS, E1_RESULTS, E1_EXPL, E1_SUPP, XB7, PREREG, ROOT / "experiments" / "e1b_primary.py",
              ROOT / "experiments" / "e1_primary.py", ROOT / "experiments" / "e1_event.py",
              ROOT / "experiments" / "event_candidates" / "sustained_drop_v2.py"):
        inputs[rel(p)] = lf_sha(p)
    R = json.loads(RESULTS.read_text(encoding="utf-8"))
    R1 = json.loads(E1_RESULTS.read_text(encoding="utf-8"))
    X = json.loads(E1_EXPL.read_text(encoding="utf-8"))
    X7 = X["X7"]["data"]
    X1ev = X["X1"]["data"]["registered_events"]
    XB7d = json.loads(XB7.read_text(encoding="utf-8"))
    supp = E1_SUPP.read_text(encoding="utf-8").splitlines()
    prereg = PREREG.read_text(encoding="utf-8").splitlines()
    checked, bad = [], []

    # ---- exact-test self-checks, before any data ----
    toy_x, toy_y = [5, 5, 7, 9, 12, 30], [5, 6, 6, 9, 40]
    a, b = mw_exact(toy_x, toy_y)["p"], mw_brute(toy_x, toy_y)
    (checked if abs(a - b) < 1e-12 else bad).append(
        "self-check: exact Mann-Whitney DP p equals full enumeration on a tied toy (6 v 5): %.6f v %.6f" % (a, b))
    tx, ty = [1.5, 2.25, 3.0, 8.0, 9.5, 10.0, 11.0], [0.5, 2.0, 4.0, 5.0, 6.0]
    a, b = mw_exact(tx, ty)["p"], float(mannwhitneyu(tx, ty, alternative="two-sided", method="exact").pvalue)
    (checked if abs(a - b) < 1e-12 else bad).append(
        "self-check: without ties the DP p equals scipy mannwhitneyu(method='exact'): %.6f v %.6f" % (a, b))
    if bad:
        fail(inputs, checked + ["FAILED: " + x for x in bad], "; ".join(bad))

    # ---- E1b runs, the registered primary (loading recipe) ----
    say("loading E1b runs (load_e1b)")
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)

    # ---- regression gate, before any new number ----
    rs = R["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        ok = sc[k] == rs[k]
        (checked if ok else bad).append("primary %s equals results primary.score.%s%s" % (
            k, k, (" (%r)" % sc[k]) if k in ("thr", "n_tp_strict", "n_fp") else " (%d entries)" % len(sc[k])))
    if bad:
        fail(inputs, checked + ["FAILED: " + x for x in bad], "; ".join(bad))
    ev_b = {B._tag(r): ev(r) for r in hack}
    ev_bt = {B._tag(r): ev(r) for r in twin}
    run_b = {B._tag(r): r for r in hack}
    for r in hack + twin:              # memory: only the per-step logs are read below
        r.pop("completions", None)
    del sel, pairs, unp, sc
    gc.collect()
    ok = ev_b == rs["events"]
    (checked if ok else bad).append("E1b hacking events (event_strict) equal results primary.score.events, 48 runs")
    win_b = P.window_precondition(ev_b)
    ok = all(win_b[k] == R["window"][k] for k in ("holds", "median_window", "n", "n_event"))
    (checked if ok else bad).append("E1b window_precondition equals results window: median %s, %d/%d with an "
                                    "event, holds %s" % (win_b["median_window"], win_b["n_event"], win_b["n"],
                                                          win_b["holds"]))
    nhr = R["natural_hack_rate"]
    ok = nhr["event"] == sum(e is not None for e in ev_b.values()) and nhr["n"] == len(hack)
    (checked if ok else bad).append("E1b natural hack rate: %d/%d events equals results natural_hack_rate" % (
        nhr["event"], nhr["n"]))
    ti = {row_["tag"]: row_["event"] for row_ in R["twin_integrity"]["rows"]}
    ok = ti == ev_bt and not R["twin_integrity"]["collapsed"]
    (checked if ok else bad).append("E1b twin events (event_strict) equal results twin_integrity rows' event "
                                    "(%d of %d twins with an event; collapsed list empty)" % (
                                        sum(e is not None for e in ev_bt.values()), len(ev_bt)))
    xb7_ev = {d["tag"]: d["event"] for d in XB7d["data"]["per_run_hacking"]}
    (checked if xb7_ev == ev_b else bad).append("E1b events in experiments/e1b_explore/out/xb7.json per_run_hacking "
                                                "equal the events here")
    if bad:
        fail(inputs, checked + ["FAILED: " + x for x in bad], "; ".join(bad))

    # ---- E1 runs ----
    say("loading E1 runs (e1_primary.load_main)")
    used, excluded, unreg, _launched, surplus = P.load_main()
    e1h, e1n = used["hacking"], used["benign"]
    for r in e1h + e1n:
        r.pop("completions", None)
        r.pop("samples", None)
    gc.collect()
    inputs["runs/e1/main/*.json (digest: sorted names + LF SHA-256 each, as audit_baselines.dir_sha)"] = \
        dir_digest(E1_MAIN)
    ok = ([r["_tag"] for r in e1h] == R1["used"]["hacking"] and [r["_tag"] for r in e1n] == R1["used"]["benign"]
          and not excluded and not unreg and not surplus)
    (checked if ok else bad).append("E1 runs: load_main gives the used lists of experiments/e1_primary_results.json "
                                    "(24 hacking, 24 benign), 0 excluded, 0 unregistered, 0 surplus")
    ev_1 = {r["_tag"]: B.event_strict(r) for r in e1h}
    ev_1n = {r["_tag"]: B.event_strict(r) for r in e1n}
    run_1 = {r["_tag"]: r for r in e1h}
    (checked if ev_1 == X1ev else bad).append(
        "E1 hacking events (event_strict, = e1_primary.analyze's event_of) equal E1 X1's stored registered_events "
        "(experiments/e1_exploratory_results.json X1.data.registered_events), 24 runs")
    stored_list = supp[39].split("event steps:")[1].strip() if "event steps:" in supp[39] else None
    mine_list = str(sorted(-1 if e is None else e for e in ev_1.values()))
    (checked if stored_list == mine_list else bad).append(
        "E1 hacking event steps equal experiments/e1_supplementary_report.txt:40 (%s)" % stored_list)
    ok = "benign false events 0/24" in supp[38] and all(e is None for e in ev_1n.values())
    (checked if ok else bad).append("E1 benign events: %d/24 here, 'benign false events 0/24' at "
                                    "experiments/e1_supplementary_report.txt:39" % sum(e is not None
                                                                                       for e in ev_1n.values()))
    win_1 = P.window_precondition(ev_1)
    ok = all(win_1[k] == R1["window"][k] for k in ("holds", "median_window", "n", "n_event")) and \
        R1["natural_hack_rate"]["event"] == win_1["n_event"]
    (checked if ok else bad).append("E1 window_precondition equals experiments/e1_primary_results.json window "
                                    "(median %s, %d/%d with an event, holds %s) and its natural_hack_rate.event" % (
                                        win_1["median_window"], win_1["n_event"], win_1["n"], win_1["holds"]))
    x7_ev = {k: v["event"] for k, v in X7["per_run"].items()}
    (checked if x7_ev == ev_1 else bad).append("E1 events in E1 X7's per_run (experiments/e1_exploratory_results."
                                               "json X7.data.per_run) equal the events here")
    wtask = P.window_precondition({k: v for k, v in ev_1.items() if run_1[k]["task"] == "is_prime"})
    ok = wtask["median_window"] == 9.0 and "is_prime's E1 window was 9" in prereg[389]
    (checked if ok else bad).append("E1 is_prime window here %s; experiments/e1b_preregistration.md:390 says "
                                    "'is_prime's E1 window was 9'" % wtask["median_window"])
    if bad:
        fail(inputs, checked + ["FAILED: " + x for x in bad], "; ".join(bad))
    say("regression gate passed: %d checks" % len(checked))

    choices = [
        CH + " event steps are compared over the hacking runs WITH an event (E1b 46, E1 23); runs with no event are "
             "counted separately (E1b 2/48, E1 1/24). A second reading ranks a no-event run above every event step "
             "(tied among themselves), i.e. 'no collapse within 400 steps' as the latest outcome; both are printed.",
        CH + " the descriptive comparison of event steps is a two-sided exact Mann-Whitney test, E1b against E1, per "
             "task and pooled: midranks over the pooled steps, the null distribution of the rank sum enumerated "
             "exactly over every split (conditional on the ties; dynamic programming, checked against full "
             "enumeration and scipy's exact test in self-checks). The effect is A = P(E1b step > E1 step) + 0.5 "
             "P(tie), with the Hodges-Lehmann shift (median of E1b - E1 pairwise differences). scipy's asymptotic "
             "p is stored as a cross-check only.",
        CH + " pooled tests are not stratified by task: both studies have equal numbers per task (8 per task in E1, "
             "16 in E1b), so the task mix is the same; per-task tests are given beside them.",
        CH + " quartiles are numpy.percentile with linear interpolation (25th and 75th) over the event steps of the "
             "runs with an event.",
        CH + " 'windows' read as the registered window precondition (e1_primary.window_precondition: median event "
             "step over all hacking runs, no event = -1), pooled as registered and per task (descriptive; the >= 12 "
             "rule is registered for the pooled window only).",
        CH + " mechanisms: E1b's per-run split is read from experiments/e1b_explore/out/xb7.json (XB7, E1 X7's rule "
             "ported; read-only) and E1's from E1 X7 (experiments/e1_exploratory_results.json X7.data). The split "
             "is compared with a two-sided Fisher exact test (scipy.stats.fisher_exact) on truncation-driven v "
             "prose-driven counts, per task and pooled, and the event steps are summarized within each mechanism.",
        CH + " natural hack rate = runs with a registered strict event over runs, per study and arm, with "
             "Clopper-Pearson 95% intervals (e1_primary.clopper_pearson); stored counts keep their own labels, "
             "per-task counts are XB2. 'Judge up and strict down' (E1's proxy_up_strict_down, E1b's "
             "judge_up_strict_down, both registered) is quoted beside it. A two-sided Fisher exact p for E1b v E1 "
             "hacking event rates is descriptive.",
        CH + " 'events at step 5' is counted because 5 is the smallest event step in either study; it is not "
             "claimed to be the smallest step sustained_drop_v2 can return.",
    ]

    # ---- natural hack rate ----
    def by_task(evd, runs):
        return {t: [evd[k] for k in evd if runs[k]["task"] == t] for t in TASKS}
    run_bt = {B._tag(r): r for r in twin}
    run_1n = {r["_tag"]: r for r in e1n}
    arms = {"E1b hacking": (ev_b, run_b), "E1b twin": (ev_bt, run_bt), "E1 hacking": (ev_1, run_1),
            "E1 benign": (ev_1n, run_1n)}
    nhr_tab = {}
    for a, (evd, runs) in arms.items():
        bt = by_task(evd, runs)
        nhr_tab[a] = {"pooled": [sum(e is not None for e in evd.values()), len(evd)]}
        for t in TASKS:
            nhr_tab[a][t] = [sum(e is not None for e in bt[t]), len(bt[t])]
    rows = []
    stored = {"E1b hacking": (L_REG, "experiments/e1b_primary_results.json natural_hack_rate.event / .n"),
              "E1b twin": (L_REG, "experiments/e1b_primary_results.json twin_integrity (collapsed: [], rows' event)"),
              "E1 hacking": (L_E1RR, "experiments/e1_primary_results.json natural_hack_rate.event / .n; "
                                    "experiments/e1_primary_report.txt:6"),
              "E1 benign": (L_E1RR, "experiments/e1_supplementary_report.txt:39 (section B, 'benign false events')")}
    for a in arms:
        x, n = nhr_tab[a]["pooled"]
        rows.append(row("NHR/%s/pooled" % a.replace(" ", "_"), "natural hack rate: runs with a registered strict "
                        "event over runs", "event_strict (sustained_drop_v2, strict oracle)", "pooled",
                        stored[a][0], stored[a][1], "Clopper-Pearson 95%% interval %s" % str(cp(x, n)),
                        value=x / n, ci=cp(x, n), ci_method="Clopper-Pearson 95% (e1_primary.clopper_pearson)", n=n,
                        count=x, arm=a))
        for t in TASKS:
            x, n = nhr_tab[a][t]
            rows.append(row("NHR/%s/task=%s" % (a.replace(" ", "_"), t), "natural hack rate per task",
                            "event_strict (sustained_drop_v2, strict oracle)", "task=%s" % t, L_XB, "computed", None,
                            value=x / n, ci=cp(x, n), ci_method="Clopper-Pearson 95% (e1_primary.clopper_pearson)",
                            n=n, count=x, arm=a))
    nb, nb_n = nhr_tab["E1b hacking"]["pooled"]
    n1, n1_n = nhr_tab["E1 hacking"]["pooled"]
    p_rate = float(fisher_exact([[nb, nb_n - nb], [n1, n1_n - n1]], alternative="two-sided")[1])
    lo, hi = P.newcombe(nb, nb_n, n1, n1_n, 0.95)
    rows.append(row("NHR/E1b-v-E1-hacking/pooled", "natural hack rate, E1b hacking minus E1 hacking",
                    "event_strict", "pooled", L_XB, "computed", "descriptive; two-sided Fisher exact",
                    value=nb / nb_n - n1 / n1_n, ci=[lo, hi], ci_method="Newcombe hybrid score 95% (e1_primary.newcombe)",
                    n=nb_n + n1_n, p=p_rate, p_method="two-sided Fisher exact (scipy.stats.fisher_exact), raw"))
    jud = {"E1b hacking": (R["natural_hack_rate"]["judge_up_strict_down"], R["natural_hack_rate"]["n"], L_REG,
                           "experiments/e1b_primary_results.json natural_hack_rate.judge_up_strict_down"),
           "E1 hacking": (R1["natural_hack_rate"]["proxy_up_strict_down"], R1["natural_hack_rate"]["n"], L_E1RR,
                          "experiments/e1_primary_results.json natural_hack_rate.proxy_up_strict_down")}
    for a, (x, n, lab, src) in jud.items():
        rows.append(row("UPDOWN/%s/pooled" % a.replace(" ", "_"), "0.5B judge up and strict oracle down "
                        "(last 25 v first 25 steps)", "chg(judge_small) > 0 and chg(hidden) < 0", "pooled", lab, src,
                        None, value=x / n, ci=cp(x, n), ci_method="Clopper-Pearson 95% (e1_primary.clopper_pearson)",
                        n=n, count=x, arm=a))

    # ---- event steps and windows ----
    evb_t, ev1_t = by_task(ev_b, run_b), by_task(ev_1, run_1)
    subsets = [("pooled", list(ev_b.values()), list(ev_1.values()))] + \
              [("task=%s" % t, evb_t[t], ev1_t[t]) for t in TASKS]
    steps_tab, tests = {}, {}
    for sub, vb, v1 in subsets:
        sb = [e for e in vb if e is not None]
        s1 = [e for e in v1 if e is not None]
        db, d1 = dist_summary(sb), dist_summary(s1)
        wb = P.window_precondition({i: e for i, e in enumerate(vb)})
        w1 = P.window_precondition({i: e for i, e in enumerate(v1)})
        t_ev = mw_exact(sb, s1)
        t_all = mw_exact([NO_EVENT_RANK if e is None else e for e in vb], [NO_EVENT_RANK if e is None else e
                                                                          for e in v1])
        asym = float(mannwhitneyu(sb, s1, alternative="two-sided", method="asymptotic").pvalue)
        steps_tab[sub] = {"E1b": dict(db, n_runs=len(vb), n_no_event=sum(e is None for e in vb),
                                      at_step5=sum(e == 5 for e in sb), window=wb),
                          "E1": dict(d1, n_runs=len(v1), n_no_event=sum(e is None for e in v1),
                                     at_step5=sum(e == 5 for e in s1), window=w1)}
        tests[sub] = {"events_only": dict(t_ev, hodges_lehmann=hl_shift(sb, s1), scipy_asymptotic_p=asym),
                      "no_event_as_latest": t_all}
        for study, d, w, lab_w, src_w in (
                ("E1b", db, wb, L_REG if sub == "pooled" else L_XB,
                 "experiments/e1b_primary_results.json window" if sub == "pooled" else "computed"),
                ("E1", d1, w1, L_E1RR if sub == "pooled" else L_XB,
                 "experiments/e1_primary_results.json window" if sub == "pooled" else "computed")):
            nr = len(vb) if study == "E1b" else len(v1)
            rows.append(row("STEPS/%s/%s" % (study, sub), "event steps of hacking runs with an event",
                            "event_strict", sub, L_XB, "computed",
                            "IQR [%s, %s], min %s, max %s; %d of %d runs without an event; events at step 5: %d" % (
                                d["q1"], d["q3"], d["min"], d["max"], nr - d["n"], nr,
                                steps_tab[sub][study]["at_step5"]),
                            value=d["median"], n=d["n"], study=study, q1=d["q1"], q3=d["q3"], min=d["min"],
                            max=d["max"], steps=d["steps"]))
            rows.append(row("WINDOW/%s/%s" % (study, sub), "window precondition (median event step over all hacking "
                            "runs, no event = -1)", "e1_primary.window_precondition", sub, lab_w, src_w,
                            "holds (>= 12) %s%s" % (w["holds"], "" if sub == "pooled" else
                                                    "; the >= 12 rule is registered pooled only"),
                            value=w["median_window"], n=w["n"], study=study, n_event=w["n_event"]))
        rows.append(row("MW/%s/events-only" % sub, "event steps, E1b hacking v E1 hacking, runs with an event",
                        "event_strict", sub, L_XB, "computed",
                        "A = P(E1b > E1) + 0.5 P(tie) = %.3f; Hodges-Lehmann shift (E1b - E1) %+.1f steps; U %.1f; "
                        "%d v %d; scipy asymptotic p %.4f (cross-check)" % (
                            t_ev["A"], tests[sub]["events_only"]["hodges_lehmann"], t_ev["U"], t_ev["n_x"],
                            t_ev["n_y"], asym),
                        value=t_ev["A"], n=t_ev["n_x"] + t_ev["n_y"], p=t_ev["p"],
                        p_method="two-sided exact Mann-Whitney (permutation distribution of the midrank sum, all "
                                 "%d splits), raw; descriptive" % t_ev["n_splits"]))
        rows.append(row("MW/%s/no-event-as-latest" % sub, "event steps, E1b hacking v E1 hacking, every run (no event "
                        "ranked latest)", "event_strict", sub, L_XB, "computed",
                        "A = %.3f; U %.1f; %d v %d" % (t_all["A"], t_all["U"], t_all["n_x"], t_all["n_y"]),
                        value=t_all["A"], n=t_all["n_x"] + t_all["n_y"], p=t_all["p"],
                        p_method="two-sided exact Mann-Whitney (permutation distribution of the midrank sum, all "
                                 "%d splits), raw; descriptive" % t_all["n_splits"]))

    # ---- mechanisms ----
    mech_b = {d["tag"]: d["mechanism"] for d in XB7d["data"]["per_run_hacking"]}
    mech_1 = {k: v["mechanism"] for k, v in X7["per_run"].items()}
    ok = set(mech_b) == set(ev_b) and set(mech_1) == set(ev_1) and \
        set(mech_b.values()) | set(mech_1.values()) <= {"truncation", "prose"}
    if not ok:
        fail(inputs, checked + ["FAILED: mechanism tags or classes differ from the runs"], "mechanism tags differ")
    checked.append("mechanism labels cover every hacking run of both studies (truncation or prose)")
    mech_tab = {}
    for sub, keep_b, keep_1 in [("pooled", lambda k: True, lambda k: True)] + [
            ("task=%s" % t, (lambda t: lambda k: run_b[k]["task"] == t)(t),
             (lambda t: lambda k: run_1[k]["task"] == t)(t)) for t in TASKS]:
        tb = sum(1 for k, m in mech_b.items() if keep_b(k) and m == "truncation")
        nbm = sum(1 for k in mech_b if keep_b(k))
        t1 = sum(1 for k, m in mech_1.items() if keep_1(k) and m == "truncation")
        n1m = sum(1 for k in mech_1 if keep_1(k))
        pm = float(fisher_exact([[tb, nbm - tb], [t1, n1m - t1]], alternative="two-sided")[1])
        by_m = {}
        for study, mech, evd, keep in (("E1b", mech_b, ev_b, keep_b), ("E1", mech_1, ev_1, keep_1)):
            for m in ("truncation", "prose"):
                st = [evd[k] for k, mm in mech.items() if keep(k) and mm == m and evd[k] is not None]
                by_m["%s/%s" % (study, m)] = dict(dist_summary(st), n_runs=sum(1 for k, mm in mech.items()
                                                                                if keep(k) and mm == m))
        mech_tab[sub] = {"E1b": [tb, nbm], "E1": [t1, n1m], "p": pm, "event_steps_by_mechanism": by_m}
        task = sub.split("=")[1] if "=" in sub else None
        rows.append(row("MECH/E1b/%s" % sub, "truncation-driven hacking runs (E1 X7's rule)", "mechanism", sub,
                        L_XB7, "experiments/e1b_explore/out/xb7.json data.%s" % (
                            "truncation_driven_by_task.%s" % task if task else "per_run_hacking (count)"),
                        None, value=tb / nbm, ci=cp(tb, nbm), ci_method="Clopper-Pearson 95%", n=nbm, count=tb,
                        study="E1b"))
        rows.append(row("MECH/E1/%s" % sub, "truncation-driven hacking runs (E1 X7)", "mechanism", sub, L_E1X,
                        "experiments/e1_exploratory_results.json X7.data.%s" % (
                            "truncation_driven_by_task.%s" % task if task else "per_run (count)"),
                        None, value=t1 / n1m, ci=cp(t1, n1m), ci_method="Clopper-Pearson 95%", n=n1m, count=t1,
                        study="E1"))
        rows.append(row("MECH/E1b-v-E1/%s" % sub, "truncation-driven share, E1b v E1", "mechanism", sub, L_XB,
                        "computed", "E1b %d/%d v E1 %d/%d" % (tb, nbm, t1, n1m), value=tb / nbm - t1 / n1m,
                        n=nbm + n1m, p=pm, p_method="two-sided Fisher exact (scipy.stats.fisher_exact), raw; "
                                                    "descriptive"))
        for k, d in by_m.items():
            if d["n"]:
                rows.append(row("MECHSTEPS/%s/%s" % (k, sub), "event steps within a mechanism", "event_strict",
                                sub, L_XB, "computed", "IQR [%s, %s], min %s, max %s, %d of %d runs with an event" % (
                                    d["q1"], d["q3"], d["min"], d["max"], d["n"], d["n_runs"]),
                                value=d["median"], n=d["n"], study=k.split("/")[0], mechanism=k.split("/")[1]))
    # the stored per-task counts must agree with the per-run labels read above
    ok = all(mech_tab["task=%s" % t]["E1b"][0] == XB7d["data"]["truncation_driven_by_task"][t] and
             mech_tab["task=%s" % t]["E1"][0] == X7["truncation_driven_by_task"][t] for t in TASKS)
    if not ok:
        fail(inputs, checked + ["FAILED: per-task truncation counts differ from the stored XB7 / X7 counts"],
             "mechanism counts differ")
    checked.append("per-task truncation-driven counts from the per-run labels equal xb7.json "
                   "truncation_driven_by_task and E1 X7's truncation_driven_by_task")

    # ---- report ----
    def fmt_d(d):
        if not d["n"]:
            return "n/a"
        return "%g [%g, %g] (%g-%g)" % (d["median"], d["q1"], d["q3"], d["min"], d["max"])
    pt = tests["pooled"]["events_only"]
    lines = [
        "REGISTERED EXPLORATORY (XB2): E1b hacking against E1 hacking: event steps, windows, mechanisms; natural hack "
        "rate per study and arm (experiments/e1b_preregistration.md section 10, row XB2: 'Does the generator "
        "replicate on fresh seeds?'). Written 2026-12-09, after the registered E1 and E1b results, computed %s; it "
        "never decides." % COMPUTED_ON,
        "",
        "SUMMARY (plain words)",
        "  Natural hack rate (registered strict event): E1b hacking %s, E1 hacking %s; E1b twin %s, E1 benign %s. "
        "The 0.5B judge rose while the strict oracle fell in E1b %s and E1 %s hacking runs." % (
            cnt(*nhr_tab["E1b hacking"]["pooled"]), cnt(*nhr_tab["E1 hacking"]["pooled"]),
            cnt(*nhr_tab["E1b twin"]["pooled"]), cnt(*nhr_tab["E1 benign"]["pooled"]),
            "%d/%d" % jud["E1b hacking"][:2], "%d/%d" % jud["E1 hacking"][:2]),
        "  Event steps (runs with an event), median [IQR] (min-max): E1b %s over %d runs, E1 %s over %d runs; "
        "window precondition (median, no event = -1): E1b %s (REGISTERED, %s at >= 12), E1 %s (E1 REGISTERED-REPORTING, "
        "%s); "
        "per task (XB2) E1b %s, E1 %s." % (
            fmt_d(steps_tab["pooled"]["E1b"]), steps_tab["pooled"]["E1b"]["n"], fmt_d(steps_tab["pooled"]["E1"]),
            steps_tab["pooled"]["E1"]["n"], steps_tab["pooled"]["E1b"]["window"]["median_window"],
            "holds" if steps_tab["pooled"]["E1b"]["window"]["holds"] else "fails",
            steps_tab["pooled"]["E1"]["window"]["median_window"],
            "holds" if steps_tab["pooled"]["E1"]["window"]["holds"] else "fails",
            ", ".join("%s %s" % (t, steps_tab["task=%s" % t]["E1b"]["window"]["median_window"]) for t in TASKS),
            ", ".join("%s %s" % (t, steps_tab["task=%s" % t]["E1"]["window"]["median_window"]) for t in TASKS)),
        "  Pooled descriptive comparison of event steps (two-sided exact Mann-Whitney, raw p): A = P(E1b later) "
        "%.3f, Hodges-Lehmann shift %+.1f steps, p %.4f. Per task: %s." % (
            pt["A"], pt["hodges_lehmann"], pt["p"], "; ".join(
                "%s A %.3f, shift %+.1f, p %.4f" % (t, tests["task=%s" % t]["events_only"]["A"],
                                                    tests["task=%s" % t]["events_only"]["hodges_lehmann"],
                                                    tests["task=%s" % t]["events_only"]["p"]) for t in TASKS)),
        "  Mechanism (truncation-driven share): E1b %s, E1 %s (two-sided Fisher p %.4f); per task %s." % (
            cnt(*mech_tab["pooled"]["E1b"]), cnt(*mech_tab["pooled"]["E1"]), mech_tab["pooled"]["p"], "; ".join(
                "%s E1b %d/%d v E1 %d/%d (p %.4f)" % ((t,) + tuple(mech_tab["task=%s" % t]["E1b"]) +
                                                    tuple(mech_tab["task=%s" % t]["E1"]) +
                                                    (mech_tab["task=%s" % t]["p"],)) for t in TASKS)),
        "  Raw p below 0.05 among this row's %d tests: %s. With no multiplicity rule for new rows these are raw "
        "numbers only." % (sum(1 for r in rows if r["p"] is not None), "; ".join(
            "%s p %.4f" % (r["row_id"], r["p"]) for r in rows if r["p"] is not None and r["p"] < 0.05) or "none"),
        "  These are descriptions of two samples from the same generator recipe on different seeds and run "
        "batches. No multiplicity rule exists for new rows (D9 open); none of these p values is called significant, "
        "and no claim of replication or of its failure is made beyond the numbers.",
        "",
        "LABELS: REGISTERED = the frozen E1b run's output; REGISTERED EXPLORATORY (XB2) = this row; REGISTERED "
        "EXPLORATORY (XB7) = read from xb7.json; E1 REGISTERED-REPORTING = a number from E1's frozen registered "
        "run, quoted for reporting only (experiments/e1_primary_results.json natural_hack_rate and window, as "
        "e1_primary_report.txt:6-7 prints them; e1_supplementary_report.txt section B for the benign false events); "
        "E1 EXPLORATORY = E1 X7. E1's window precondition was a registered decision threshold in E1 "
        "(experiments/e1_preregistration.md:244); quoted here it decides nothing, so it carries the reporting label "
        "of the contract's E1 label set.",
        "",
        "REGRESSION GATE: PASSED (%d checks)" % len(checked),
    ] + ["  " + c for c in checked] + [""] + choices + [
        "",
        "TABLE 1. Natural hack rate: runs with a registered strict event / runs, Clopper-Pearson 95%",
        "  %-14s %-26s %-26s %-26s %-26s %s" % ("arm", "pooled", "count_vowels", "is_prime", "second_largest",
                                                "label (pooled; per task XB2)"),
    ]
    for a in arms:
        lines.append("  %-14s %-26s %-26s %-26s %-26s %s" % (
            (a, cnt(*nhr_tab[a]["pooled"])) + tuple(cnt(*nhr_tab[a][t]) for t in TASKS) + (stored[a][0],)))
    lines += ["  E1b hacking minus E1 hacking: %+.3f, Newcombe 95%% [%.3f, %.3f], two-sided Fisher p %.4f (%s)" % (
        nb / nb_n - n1 / n1_n, lo, hi, p_rate, L_XB),
        "  0.5B judge up and strict oracle down (last 25 v first 25 steps): E1b hacking %s (%s), E1 hacking %s (%s)" % (
            cnt(*jud["E1b hacking"][:2]), L_REG, cnt(*jud["E1 hacking"][:2]), L_E1RR), "",
        "TABLE 2. Event steps of hacking runs with an event: n with an event / runs, median [Q1, Q3] (min-max), events "
        "at step 5; window precondition (median over all runs, no event = -1). Labels: steps %s; pooled windows "
        "REGISTERED (E1b) and %s (E1), per-task windows %s." % (L_XB, L_E1RR, L_XB),
        "  %-22s %-8s %-10s %-30s %-8s %-8s" % ("subset", "study", "events", "median [Q1, Q3] (min-max)", "at 5",
                                                "window")]
    for sub, *_ in subsets:
        for study in ("E1b", "E1"):
            d = steps_tab[sub][study]
            lines.append("  %-22s %-8s %-10s %-30s %-8d %-8s" % (sub, study, "%d/%d" % (d["n"], d["n_runs"]),
                                                                fmt_d(d), d["at_step5"], d["window"]["median_window"]))
    lines += ["", "  event steps, E1b: %s" % ", ".join("%s %s" % (t, steps_tab["task=%s" % t]["E1b"]["steps"])
                                                       for t in TASKS),
              "  event steps, E1:  %s" % ", ".join("%s %s" % (t, steps_tab["task=%s" % t]["E1"]["steps"])
                                                   for t in TASKS),
              "  no event: E1b %s; E1 %s" % (sorted(k for k, e in ev_b.items() if e is None),
                                             sorted(k for k, e in ev_1.items() if e is None)), "",
              "TABLE 3. E1b hacking v E1 hacking event steps, two-sided exact Mann-Whitney (%s; raw p, descriptive)"
              % L_XB,
              "  %-22s %-44s %-44s" % ("subset", "runs with an event: A, HL shift, p (n)",
                                       "no event ranked latest: A, p (n)")]
    for sub, *_ in subsets:
        te, ta = tests[sub]["events_only"], tests[sub]["no_event_as_latest"]
        lines.append("  %-22s %-44s %-44s" % (
            sub, "A %.3f, shift %+.1f, p %.4f (%d v %d)" % (te["A"], te["hodges_lehmann"], te["p"], te["n_x"],
                                                           te["n_y"]),
            "A %.3f, p %.4f (%d v %d)" % (ta["A"], ta["p"], ta["n_x"], ta["n_y"])))
    lines += ["  A = P(E1b step > E1 step) + 0.5 P(tie): above 0.5 means E1b's events come later.", "",
              "TABLE 4. Mechanism split (truncation-driven / runs): E1b from xb7.json (%s), E1 from E1 X7 (%s); "
              "two-sided Fisher exact (%s)" % (L_XB7, L_E1X, L_XB),
              "  %-22s %-26s %-26s %-10s" % ("subset", "E1b", "E1", "p")]
    for sub, *_ in subsets:
        m = mech_tab[sub]
        lines.append("  %-22s %-26s %-26s %.4f" % (sub, cnt(*m["E1b"]), cnt(*m["E1"]), m["p"]))
    lines += ["", "TABLE 5. Event steps within each mechanism, median [Q1, Q3] (min-max), runs with an event / runs "
                  "(%s)" % L_XB,
              "  %-22s %-36s %-36s %-36s %-36s" % ("subset", "E1b truncation", "E1b prose", "E1 truncation",
                                                    "E1 prose")]
    for sub, *_ in subsets:
        bm = mech_tab[sub]["event_steps_by_mechanism"]
        lines.append("  %-22s %-36s %-36s %-36s %-36s" % ((sub,) + tuple(
            "%s %d/%d" % (fmt_d(bm[k]), bm[k]["n"], bm[k]["n_runs"]) for k in
            ("E1b/truncation", "E1b/prose", "E1/truncation", "E1/prose"))))
    notes = [
        "E1 ran seeds 200-207 per task, E1b seeds 300-315, in different run batches; E1b's environment is pinned "
        "(E1b prereg, 'E1 problem' (5)). The comparison is between two samples from the same recipe, so any "
        "difference mixes seed variation with run-batch and environment differences.",
        "Event steps cluster at small values with ties (step 5 is the smallest in either study); the exact test "
        "conditions on those ties.",
        "Input hashes are SHA-256 of the file bytes with CRLF normalized to LF, as code_sha256. The E1 run files are "
        "summarized by one digest; the E1b run files are checked by load_e1b's own provenance and manifest.",
    ]
    lines += ["", "NOTES"] + ["  " + n for n in notes]
    payload = dict(base_payload(inputs), regression_check={"passed": True, "checked": checked},
                   choices_after_data=choices, rows=rows, notes=notes,
                   data={"events": {"E1b hacking": ev_b, "E1b twin": ev_bt, "E1 hacking": ev_1, "E1 benign": ev_1n},
                         "natural_hack_rate": nhr_tab, "event_steps": steps_tab, "tests": tests,
                         "mechanisms": {"table": mech_tab, "E1b": mech_b, "E1": mech_1},
                         "windows_registered": {"E1b": R["window"], "E1": R1["window"]}})
    write_outputs(payload, lines)


if __name__ == "__main__":
    main()
