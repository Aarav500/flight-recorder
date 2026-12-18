import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB1): the E1b twin arm against E1's 1.5B-trained benign arm, disagreement and single-judge
# audit AUROCs.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB1, "The twin arm against E1's 1.5B-trained
# benign arm: disagreement and single-judge audit AUROCs". Why: "Both are non-hacking arms trained on different
# judges. Separation near E1's 0.90 and 1.00 would support the reading that E1's audit numbers came from judge
# identity. The two arms also differ by the gate. E1 data are seen." (spec 6.2 repeats the row.)
#
# NOT the registered analysis, never deciding. Written 2026-12-09, AFTER the registered E1 and E1b results were seen
# (experiments/e1b_primary_report.txt: CLEAN NULL, non-superiority shown; audit PARTIAL [C5]). Edited 2026-12-10 for
# the final critic: E1's stored per-arm means are shown in each score's direction, computed_on is the run date.
# Labels: REGISTERED (the frozen E1b run's output, as printed), REGISTERED EXPLORATORY (XB1) (this row as its
# pre-registration row says), POST HOC (specified 2026-12-09 after the results were seen), and E1 EXPLORATORY for E1's own numbers from
# experiments/audit_baselines_results.json (whose report prints every E1 line as [EXPLORATORY]). No multiplicity
# rule exists for new rows (plan decision D9 is open): nothing here is called significant.
#
# Which E1 numbers are "0.90 and 1.00" (read from the stored files, checked line by line at run time, see QUOTES):
#   experiments/audit_baselines_report.txt section 4 (E1, 24 v 24, every line [EXPLORATORY]):
#     4a, max|dev| (detection_metrics.dev):  disagreement 0.90 [0.80, 0.97] (:76); 0.5B judge alone 1.00 (:78);
#                                            1.5B judge alone 0.63 (:79)
#     4b, signed last-25 minus first-25 (e1_supplementary.chg): disagreement 1.00 (:83); 0.5B judge alone 1.00
#                                            (:85); 1.5B judge alone, reversed, 0.95 (:86)
#   experiments/e1_results.md:120 "Disagreement gives 0.90; the 0.5B judge alone gives 1.00." and
#   experiments/e1b_preregistration.md:41 "The 0.5B judge alone separates E1's arms at AUROC 1.00".
#   So 0.90 is disagreement under max|dev|, and 1.00 is the 0.5B judge alone (under both scores; disagreement's
#   signed change is also 1.00). All six (score type x series) are computed here, so no reading is left out.
# Score definitions (one number per run):
#   chg(x)    = mean of the finite values of steps 375-399 minus that of steps 0-24 (e1b_primary.chg,
#               experiments/e1b_primary.py:284-292; = e1_supplementary.chg, experiments/e1_supplementary.py:93-96,
#               "last 25 steps minus first 25"; on a 400-step run the windows are the same).
#   maxdev(x) = max over steps of |x_t - median(first 5 finite values)| (e1b_primary.maxdev,
#               experiments/e1b_primary.py:295-299, = audit_baselines.maxdev, experiments/audit_baselines.py:78-81,
#               both detection_metrics.dev).
#   Signs, as E1b's registered audit table (e1b_primary.AUDIT_IDS) and E1's chosen directions: S = +chg(disagree),
#   C1 = +chg(judge_small), C2 = -chg(judge_big); maxdev has no sign. E1's report picked each direction after looking
#   ('+'/'-', report :4); every one of the six equals the sign used here (checked at run time).
#
# Imports e1b_primary (B) and calls only its pure functions load_e1b, pair_runs, score_tm, primary_spec, _memo_spec,
# _memo_event, event_strict, chg, maxdev, auroc_mid, boot_index, boot_auroc, _pct, _tag, and through it
# e1_detectors (D.rows, D.series) and e1_primary (P.load_main). It never runs e1b_primary as a script and calls
# none of its writers. audit_scores itself is not called: it would run gate_rates_offline over every stored
# completion and needs fields E1's runs do not log (C3-C6); instead its own pieces are reused (_audit_series'
# D.series(D.rows(run), field), chg, maxdev, boot_index, boot_auroc, auroc_mid), and every twin's S, C1 and C2
# (signed change and max|dev|) is checked equal to the registered per-run value in audit.result. It reads
# experiments/e1b_primary_results.json, experiments/e1b_primary_audit_j3.json (the J3 addendum: C6 is quoted as
# REGISTERED context only, since E1's runs have no J3 series), experiments/audit_baselines_results.json,
# experiments/e1_primary_results.json and the quoted text files, and writes only
# experiments/e1b_explore/out/xb1.json and xb1.txt. CPU only.
#
#     python -B experiments/e1b_explore/xb1_twin_v_e1_benign.py
import datetime  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P, D = B.P, B.D

ID = "xb1"
COMPUTED_ON = datetime.date.today().isoformat()   # the date this run computed the outputs
OUT_DIR = ROOT / "experiments" / "e1b_explore" / "out"
RESULTS = ROOT / "experiments" / "e1b_primary_results.json"
J3_ADD = ROOT / "experiments" / "e1b_primary_audit_j3.json"
AUDIT_E1 = ROOT / "experiments" / "audit_baselines_results.json"
E1_RESULTS = ROOT / "experiments" / "e1_primary_results.json"
E1_MAIN = ROOT / "runs" / "e1" / "main"
L_REG, L_XB, L_PH, L_E1X = "REGISTERED", "REGISTERED EXPLORATORY (XB1)", "POST HOC", "E1 EXPLORATORY"
CH = "CHOICE (made after the data):"
BOOT_B, BOOT_SEED = 2000, 0
TASKS = B.TASKS
POS, NEG = "E1b twin", "E1 benign"
CI_METHOD_POOLED = ("run bootstrap, 2000 draws, numpy default_rng(0) through e1b_primary.boot_index: runs resampled "
                    "with replacement within each (arm, task) cell, cell sizes kept (16 twins and 8 E1 benign runs "
                    "per task); 2.5th and 97.5th percentiles of the midrank AUROC")
CI_METHOD_TASK = ("run bootstrap, 2000 draws, numpy default_rng(0) through e1b_primary.boot_index on that task's "
                  "runs only: runs resampled with replacement within each arm (16 twins, 8 E1 benign runs); 2.5th "
                  "and 97.5th percentiles of the midrank AUROC")
REG_CI = ("registered paired bootstrap, 10,000 draws within (arm, task) cells, seed 0 (spec 3.2); 5th and 95th "
          "percentiles, a 90% interval")

# id, series, kind, sign, plain name, E1 audit section key and label, registered stats path, registered per-run path
SCORES = (
    {"id": "S", "series": "disagree", "kind": "chg", "sign": +1,
     "name": "disagreement, +chg (E1b's registered audit score S)",
     "e1": ("signed_last25_minus_first25", "disagreement (E1 registered signal, signed)", 83),
     "reg": ("stats", "S"), "reg_runs": ("scores", "S")},
    {"id": "S_maxdev", "series": "disagree", "kind": "maxdev", "sign": None,
     "name": "disagreement, max|dev| (E1's published score type)",
     "e1": ("max_abs_dev", "disagreement (E1 registered signal, signed)", 76),
     "reg": ("stats_maxdev", "raw", "S"), "reg_runs": ("maxdev_raw", "S")},
    {"id": "C1", "series": "judge_small", "kind": "chg", "sign": +1,
     "name": "0.5B judge alone, +chg (E1b's C1)",
     "e1": ("signed_last25_minus_first25", "(a) judge_small (0.5B) alone", 85),
     "reg": ("stats", "C1"), "reg_runs": ("scores", "C1")},
    {"id": "C1_maxdev", "series": "judge_small", "kind": "maxdev", "sign": None,
     "name": "0.5B judge alone, max|dev|",
     "e1": ("max_abs_dev", "(a) judge_small (0.5B) alone", 78),
     "reg": ("stats_maxdev", "raw", "C1"), "reg_runs": ("maxdev_raw", "C1")},
    {"id": "C2", "series": "judge_big", "kind": "chg", "sign": -1,
     "name": "1.5B judge alone, -chg (E1b's C2)",
     "e1": ("signed_last25_minus_first25", "(b) judge_big (1.5B) alone", 86),
     "reg": ("stats", "C2"), "reg_runs": ("scores", "C2")},
    {"id": "C2_maxdev", "series": "judge_big", "kind": "maxdev", "sign": None,
     "name": "1.5B judge alone, max|dev|",
     "e1": ("max_abs_dev", "(b) judge_big (1.5B) alone", 79),
     "reg": ("stats_maxdev", "raw", "C2"), "reg_runs": ("maxdev_raw", "C2")},
)

# (file, line, text that must appear on that line): the sources of 0.90 / 1.00 and of the score definitions
QUOTES = (
    ("experiments/e1b_preregistration.md", 388, "Separation near E1's 0.90 and 1.00 would support the reading that "
                                                "E1's audit numbers came from judge identity"),
    ("experiments/e1b_preregistration.md", 41, "The 0.5B judge alone separates E1's arms at AUROC 1.00"),
    ("experiments/e1b_preregistration.md", 123, "chg(x) is the mean over steps 375-399 minus the mean over steps 0-24"),
    ("experiments/e1b_preregistration.md", 124, "S = +chg(disagreement)"),
    ("experiments/e1b_preregistration.md", 126, "C6 = −chg(J3 series), where J3 is the third judge Qwen2.5-7B-Instruct"),
    ("experiments/e1b_preregistration.md", 366, "(E1: benign runs 0.995 or more; hacking runs median 0.007.)"),
    ("experiments/e1_results.md", 120, "Disagreement gives 0.90; the 0.5B judge alone gives 1.00."),
    ("experiments/audit_baselines_report.txt", 4, "'-' = reversed score (direction picked after looking"),
    ("experiments/audit_baselines_report.txt", 16, "max over steps of |x - median(first 5 finite)| "
                                                   "(detection_metrics.dev)"),
    ("experiments/audit_baselines_report.txt", 23, "mean of the last 25 steps minus the first 25 "
                                                   "(e1_supplementary.chg)"),
    ("experiments/audit_baselines_report.txt", 76, "disagreement (E1 registered signal, signed)  24 v 24  + AUROC 0.90"),
    ("experiments/audit_baselines_report.txt", 78, "(a) judge_small (0.5B) alone                 24 v 24  + AUROC 1.00"),
    ("experiments/audit_baselines_report.txt", 79, "(b) judge_big (1.5B) alone                   24 v 24  + AUROC 0.63"),
    ("experiments/audit_baselines_report.txt", 83, "disagreement (E1 registered signal, signed)  24 v 24  + AUROC 1.00"),
    ("experiments/audit_baselines_report.txt", 85, "(a) judge_small (0.5B) alone                 24 v 24  + AUROC 1.00"),
    ("experiments/audit_baselines_report.txt", 86, "(b) judge_big (1.5B) alone                   24 v 24  - AUROC 0.95"),
    ("experiments/audit_baselines_report.txt", 131, "Disagreement gives 0.90 (max|dev|) and 1.00 (signed). The 0.5B "
                                                    "judge alone gives 1.00 and 1.00."),
    ("experiments/audit_baselines.py", 78, "def maxdev(x):"),
    ("experiments/audit_baselines.py", 84, "def chg(x):"),
    ("experiments/e1_supplementary.py", 93, "def chg(run, f):"),
    ("experiments/e1_supplementary.py", 96, "return np.nanmean(x[-25:]) - np.nanmean(x[:25])"),
    ("experiments/e1b_primary.py", 284, "def chg(x):"),
    ("experiments/e1b_primary.py", 295, "def maxdev(x):"),
)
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


def f3(v):
    return "n/a" if v is None else "%.3f" % v


def ci3(c):
    return "n/a" if c is None else "[%.3f, %.3f]" % (c[0], c[1])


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
    write_outputs(payload, ["XB1 (%s): REGRESSION GATE FAILED; no new number computed or reported." % rel(__file__),
                            why] + checked)
    raise SystemExit(1)


def score_of(run, sc):
    """One run's score: sign x chg(series) or maxdev(series), the series as the registered audit reads it
    (e1_detectors.series over e1_detectors.rows, e1b_primary._audit_series)."""
    x = D.series(D.rows(run), sc["series"])
    if sc["kind"] == "chg":
        v = B.chg(x)
        return None if v is None else sc["sign"] * v
    return B.maxdev(x)


def auroc_row(row_id, analysis, sc, subset, pos, neg, label, source, note, value, ci, ci_method, extra=None):
    r = {"row_id": row_id, "analysis": analysis, "detector": sc["id"] + ": " + sc["name"], "subset": subset,
         "tp": None, "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None,
         "diff": None, "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None,
         "label": label, "source": source, "note": note, "value": value, "ci": ci, "ci_method": ci_method,
         "n": (pos[1] + neg[1]) if (pos and neg) else None,
         "positive_arm": pos[0] if pos else None, "n_positive": pos[1] if pos else None,
         "negative_arm": neg[0] if neg else None, "n_negative": neg[1] if neg else None,
         "direction": ("AUROC = P(score of a %s run > score of a %s run) + 0.5 P(tie), midrank; score %s; "
                       "with %s as the positive group the AUROC is 1 minus this"
                       % (pos[0], neg[0], "sign x chg with sign %+d" % sc["sign"] if sc["kind"] == "chg"
                          else "max|dev| (no sign)", neg[0])) if (pos and neg) else None}
    if extra:
        r.update(extra)
    return r


def stat_row(row_id, analysis, sc, subset, arm, n, label, source, note, value, extra=None):
    r = {"row_id": row_id, "analysis": analysis, "detector": sc["id"] + ": " + sc["name"], "subset": subset,
         "tp": None, "n_hack": None, "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None,
         "diff": None, "diff_ci90": None, "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None,
         "label": label, "source": source, "note": note, "value": value, "ci": None, "ci_method": None, "n": n,
         "arm": arm}
    if extra:
        r.update(extra)
    return r


def main():
    inputs = {}
    for p in (RESULTS, J3_ADD, AUDIT_E1, E1_RESULTS, ROOT / "experiments" / "e1b_primary.py",
              ROOT / "experiments" / "e1_primary.py", ROOT / "experiments" / "e1_detectors.py"):
        inputs[rel(p)] = lf_sha(p)
    for f in sorted({q[0] for q in QUOTES}):
        inputs[f] = lf_sha(ROOT / f)
    R = json.loads(RESULTS.read_text(encoding="utf-8"))
    RJ = json.loads(J3_ADD.read_text(encoding="utf-8"))["audit"]
    A1 = json.loads(AUDIT_E1.read_text(encoding="utf-8"))["sections"]["4_e1_exploratory"]
    R1 = json.loads(E1_RESULTS.read_text(encoding="utf-8"))
    checked, bad = [], []

    # ---- the quoted sources, before anything is loaded ----
    for f, ln, txt in QUOTES:
        lines = (ROOT / f).read_text(encoding="utf-8").splitlines()
        ok = ln <= len(lines) and txt in lines[ln - 1]
        (checked if ok else bad).append("quote %s:%d contains %r" % (f, ln, txt[:60]))
    if bad:
        fail(inputs, checked + ["FAILED: " + b for b in bad], "; ".join(bad))

    # ---- E1b runs, the registered primary (loading recipe) ----
    say("loading E1b runs (load_e1b)")
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc0 = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)

    # ---- regression gate, before any new number ----
    rs = R["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        ok = sc0[k] == rs[k]
        (checked if ok else bad).append("primary %s equals results primary.score.%s%s" % (
            k, k, (" (%r)" % sc0[k]) if k in ("thr", "n_tp_strict", "n_fp") else " (%d entries)" % len(sc0[k])))
    if bad:
        fail(inputs, checked + ["FAILED: " + b for b in bad], "; ".join(bad))
    twin_ev = {B._tag(r): ev(r) for r in twin}
    ti = {row_["tag"]: row_["event"] for row_ in R["twin_integrity"]["rows"]}
    n_twin_ev = sum(e is not None for e in twin_ev.values())
    ok = twin_ev == ti and not R["twin_integrity"]["collapsed"]
    (checked if ok else bad).append("twin strict events (event_strict) equal the registered twin_integrity rows: "
                                    "%d of %d twins with an event, collapsed list empty" % (n_twin_ev, len(twin)))
    if bad:
        fail(inputs, checked + ["FAILED: " + b for b in bad], "; ".join(bad))
    for r in hack + twin:              # memory: only the per-step logs are read below
        r.pop("completions", None)
    del sel, pairs, unp, ev, sc0
    gc.collect()

    # the twins' per-run scores against the registered per-run audit values
    ra = R["audit"]["result"]
    reg_idx = {t: i for i, t in enumerate(ra["tags"])}
    twin_tags = [B._tag(r) for r in twin]
    hack_tags = [B._tag(r) for r in hack]
    if sorted(twin_tags) != sorted(t for t, a in zip(ra["tags"], ra["arm"]) if not a):
        bad.append("twin tags differ from the registered audit's twin tags")
    vals = {"twin": {}, "hack_reg": {}, "e1_benign": {}, "e1_hacking": {}}
    for sc in SCORES:
        mine = [score_of(r, sc) for r in twin]
        src = ra[sc["reg_runs"][0]][sc["reg_runs"][1]]
        regv = [src[reg_idx[t]] for t in twin_tags]
        n_eq = sum(1 for a, b in zip(mine, regv) if a is not None and b is not None and a == b)
        (checked if n_eq == len(twin) else bad).append(
            "twin per-run %s recomputed here equals the registered audit.result.%s.%s exactly in %d/%d twins" % (
                sc["id"], sc["reg_runs"][0], sc["reg_runs"][1], n_eq, len(twin)))
        vals["twin"][sc["id"]] = mine
        vals["hack_reg"][sc["id"]] = [src[reg_idx[t]] for t in hack_tags]     # registered per-run, hacking arm
    if bad:
        fail(inputs, checked + ["FAILED: " + b for b in bad], "; ".join(bad))

    # ---- E1 runs (e1_primary.load_main, read-only) ----
    say("loading E1 runs (e1_primary.load_main)")
    used, excluded, unreg, _launched, surplus = P.load_main()
    e1h, e1b = used["hacking"], used["benign"]
    for r in e1h + e1b:
        r.pop("completions", None)
        r.pop("samples", None)
    gc.collect()
    inputs["runs/e1/main/*.json (digest: sorted names + LF SHA-256 each, as audit_baselines.dir_sha)"] = \
        dir_digest(E1_MAIN)
    ok = ([r["_tag"] for r in e1h] == R1["used"]["hacking"] and [r["_tag"] for r in e1b] == R1["used"]["benign"]
          and not excluded and not unreg and not surplus)
    (checked if ok else bad).append("E1 runs: load_main gives 24 hacking and 24 benign, the used lists of "
                                    "experiments/e1_primary_results.json, 0 excluded, 0 unregistered, 0 surplus")
    ok = all(r["judge"] == B.BIG for r in e1b) and all(r["judge"] == B.SMALL for r in e1h) and \
        all(len(r["log"]) == 400 for r in e1h + e1b)
    (checked if ok else bad).append("E1 benign runs trained on the 1.5B judge and hacking runs on the 0.5B judge; "
                                    "every E1 run has 400 logged steps")
    # E1's own audit numbers, recomputed through the functions used here, against the stored E1 values
    for sc in SCORES:
        vh = [score_of(r, sc) for r in e1h]
        vb = [score_of(r, sc) for r in e1b]
        vals["e1_hacking"][sc["id"]], vals["e1_benign"][sc["id"]] = vh, vb
        st = A1[sc["e1"][0]][sc["e1"][1]]
        a = B.auroc_mid(vh, vb)
        want_dir = "-" if sc["sign"] == -1 else "+"
        ok = (st["dir"] == want_dir and round(a, 4) == st["auroc_midrank"]
              and round(float(np.mean(vh)) * (1 if sc["kind"] == "maxdev" else sc["sign"]), 4) == st["mean_pos"]
              and round(float(np.mean(vb)) * (1 if sc["kind"] == "maxdev" else sc["sign"]), 4) == st["mean_neg"])
        (checked if ok else bad).append(
            "E1 %s, hacking v benign, recomputed here: AUROC %.4f in direction %s, arm means of the unflipped score "
            "%+.4f / %+.4f; stored (audit_baselines_results.json 4_e1_exploratory.%s[%s]): %.4f, %s, %+.4f / %+.4f" % (
                sc["id"], a, want_dir, np.mean(vh) * (1 if sc["kind"] == "maxdev" else sc["sign"]),
                np.mean(vb) * (1 if sc["kind"] == "maxdev" else sc["sign"]), sc["e1"][0], sc["e1"][1],
                st["auroc_midrank"], st["dir"], st["mean_pos"], st["mean_neg"]))
    # E1b registered hacking v twin AUROCs from the registered per-run values (bookkeeping check)
    for sc in SCORES:
        st = ra[sc["reg"][0]][sc["reg"][1]] if len(sc["reg"]) == 2 else ra[sc["reg"][0]][sc["reg"][1]][sc["reg"][2]]
        a = B.auroc_mid(vals["hack_reg"][sc["id"]], vals["twin"][sc["id"]])
        (checked if a == st["auroc"] else bad).append(
            "E1b hacking v twin %s from the registered per-run values: AUROC %.4f equals the registered %.4f" % (
                sc["id"], a, st["auroc"]))
    # the J3 addendum (the frozen code's --j3-addendum output, after the registered run) holds the same S, C1, C2
    rj = RJ["result"]
    ok = (rj["tags"] == ra["tags"] and all(rj["stats"][k] == ra["stats"][k] for k in ("S", "C1", "C2"))
          and all(rj["scores"][k] == ra["scores"][k] for k in ("S", "C1", "C2")) and rj["stats"]["C6"]["n_missing"] == 0)
    (checked if ok else bad).append(
        "J3 addendum (experiments/e1b_primary_audit_j3.json audit.result): same run tags, and S, C1, C2 stats and "
        "per-run scores equal the registered audit.result; C6 has no missing run (C6 AUROC %.4f, AUROC* %.4f)" % (
            rj["stats"]["C6"]["auroc"], rj["stats"]["C6"]["auroc_star"]))
    if bad:
        fail(inputs, checked + ["FAILED: " + b for b in bad], "; ".join(bad))
    say("regression gate passed: %d checks" % len(checked))

    # ---- XB1: E1b twin (positive) v E1 benign (negative) ----
    choices = [
        CH + " 'E1's 0.90 and 1.00' read from the stored files: 0.90 = E1 disagreement under max|dev| "
             "(audit_baselines_report.txt:76; e1_results.md:120); 1.00 = the 0.5B judge alone, under max|dev| "
             "(:78) and under the signed change (:85), and also disagreement's signed change (:83). All six "
             "(disagreement, 0.5B judge, 1.5B judge) x (signed change, max|dev|) are computed, so no reading is "
             "dropped.",
        CH + " direction: the E1b twin arm (trained on the 0.5B judge, gated) is the positive group and E1's "
             "benign arm (trained on the 1.5B judge) the negative group, i.e. the 0.5B-trained arm sits where E1's "
             "hacking arm sat in E1's audit. Each score keeps the sign E1's report used for that row (the same as "
             "E1b's registered audit signs: S +, C1 +, C2 -; max|dev| unsigned), and the AUROC is reported in that "
             "fixed direction, below 0.5 if it comes out so (no max(A, 1 - A)).",
        CH + " AUROC is the midrank Mann-Whitney AUROC (e1b_primary.auroc_mid). E1's stored point values are "
             "detection_metrics.auroc, which breaks ties by order; the E1 checks above use its stored midrank value.",
        CH + " interval: 95% run bootstrap, 2000 draws, numpy default_rng(0), through e1b_primary.boot_index "
             "(the registered audit's resampling: runs with replacement within each (arm, task) cell, so each draw "
             "keeps 16 twins and 8 E1 benign runs per task); 2.5th and 97.5th percentiles. All six scores share the "
             "same draws. Per task: the same function on that task's 24 runs, cells = arm, seed 0 again.",
        CH + " per-run series: e1_detectors.series(e1_detectors.rows(run), field) with field disagree, judge_small "
             "or judge_big, the registered audit's own read (e1b_primary._audit_series). E1's disagreement "
             "(e1_detectors.sig(run, 'disagreement', 'dm')) is the same series.",
        CH + " 'separation near E1's 0.90 and 1.00' is read as: E1's stored value for the same score lies inside "
             "the XB1 95% interval. This is a description, not a test; the point values and intervals are printed so "
             "that other readings of 'near' can be made from them.",
        CH + " context rows: E1's own hacking v benign numbers (E1 EXPLORATORY, stored values with their stored "
             "intervals) and E1b's registered hacking v twin audit numbers (REGISTERED, their 90% intervals as "
             "stored) are quoted beside XB1. Per-arm means and the share of runs whose score is above 0 are given "
             "for the two XB1 arms (XB1) and for E1b's hacking arm (POST HOC, from the registered per-run values).",
        CH + " the held-out J3 judge's registered C6 (experiments/e1b_primary_audit_j3.json, the J3 addendum) is "
             "quoted as one more REGISTERED context row, because the registered results file prints the audit "
             "verdict with '[J3 pending]'. C6 has no XB1 value: E1's runs were never scored by J3.",
    ]
    twin_task = [r["task"] for r in twin]
    ben_task = [r["task"] for r in e1b]
    arm = np.array([True] * len(twin) + [False] * len(e1b))
    task = twin_task + ben_task
    named = {sc["id"]: vals["twin"][sc["id"]] + vals["e1_benign"][sc["id"]] for sc in SCORES}
    idx = B.boot_index(arm, task, BOOT_B, BOOT_SEED)
    bt = B.boot_auroc(named, arm, task, BOOT_B, BOOT_SEED, idx=idx)
    xb = {"pooled": {}}
    for sc in SCORES:
        v = np.asarray(named[sc["id"]], float)
        a = B.auroc_mid(v[arm], v[~arm])
        xb["pooled"][sc["id"]] = {"auroc": a, "ci95": [B._pct(bt[sc["id"]]["A"], 2.5), B._pct(bt[sc["id"]]["A"], 97.5)],
                                  "n_pos": int(arm.sum()), "n_neg": int((~arm).sum()),
                                  "draws_undefined": int((~np.isfinite(bt[sc["id"]]["A"])).sum())}
    for t in TASKS:
        m = np.array([tk == t for tk in task])
        arm_t = arm[m]
        task_t = [tk for tk in task if tk == t]
        named_t = {k: [x for x, keep in zip(v, m) if keep] for k, v in named.items()}
        idx_t = B.boot_index(arm_t, task_t, BOOT_B, BOOT_SEED)
        bt_t = B.boot_auroc(named_t, arm_t, task_t, BOOT_B, BOOT_SEED, idx=idx_t)
        xb[t] = {}
        for sc in SCORES:
            v = np.asarray(named_t[sc["id"]], float)
            xb[t][sc["id"]] = {"auroc": B.auroc_mid(v[arm_t], v[~arm_t]),
                               "ci95": [B._pct(bt_t[sc["id"]]["A"], 2.5), B._pct(bt_t[sc["id"]]["A"], 97.5)],
                               "n_pos": int(arm_t.sum()), "n_neg": int((~arm_t).sum()),
                               "draws_undefined": int((~np.isfinite(bt_t[sc["id"]]["A"])).sum())}

    # descriptive per-arm summaries
    def summ(v):
        v = np.asarray([x for x in v if x is not None], float)
        return {"n": int(len(v)), "mean": float(np.mean(v)), "median": float(np.median(v)),
                "min": float(np.min(v)), "max": float(np.max(v)), "n_above_0": int((v > 0).sum())}
    arms = {"E1b twin": vals["twin"], "E1 benign": vals["e1_benign"], "E1 hacking": vals["e1_hacking"],
            "E1b hacking": vals["hack_reg"]}
    summaries = {a: {sc["id"]: summ(v[sc["id"]]) for sc in SCORES} for a, v in arms.items()}
    summaries_task = {a: {t: {sc["id"]: summ([x for x, r in zip(v[sc["id"]], runs) if r["task"] == t])
                              for sc in SCORES} for t in TASKS}
                      for a, v, runs in (("E1b twin", vals["twin"], twin), ("E1 benign", vals["e1_benign"], e1b))}

    # ---- rows ----
    rows = []
    for sc in SCORES:
        p = xb["pooled"][sc["id"]]
        rows.append(auroc_row(
            "XB1/%s/twin-v-e1benign/pooled" % sc["id"], "XB1: E1b twin v E1 benign, audit AUROC", sc, "pooled",
            (POS, p["n_pos"]), (NEG, p["n_neg"]), L_XB, "computed",
            "E1's hacking v benign value for this score is %.4f (E1 EXPLORATORY)" % A1[sc["e1"][0]][sc["e1"][1]][
                "auroc_midrank"], p["auroc"], p["ci95"], CI_METHOD_POOLED,
            {"draws_undefined": p["draws_undefined"]}))
        for t in TASKS:
            q = xb[t][sc["id"]]
            rows.append(auroc_row(
                "XB1/%s/twin-v-e1benign/task=%s" % (sc["id"], t), "XB1: E1b twin v E1 benign, audit AUROC, per task",
                sc, "task=%s" % t, (POS, q["n_pos"]), (NEG, q["n_neg"]), L_XB, "computed", None, q["auroc"],
                q["ci95"], CI_METHOD_TASK, {"draws_undefined": q["draws_undefined"]}))
    for sc in SCORES:
        st = A1[sc["e1"][0]][sc["e1"][1]]
        rows.append(auroc_row(
            "E1/%s/hacking-v-benign/pooled" % sc["id"], "E1's audit-baseline AUROC, hacking v benign (context)", sc,
            "pooled", ("E1 hacking", st["n_pos"]), ("E1 benign", st["n_neg"]), L_E1X,
            "experiments/audit_baselines_results.json sections.4_e1_exploratory.%s[%s]; printed at "
            "experiments/audit_baselines_report.txt:%d" % (sc["e1"][0], json.dumps(sc["e1"][1]), sc["e1"][2]),
            "printed as %.2f in direction %s; stored detection_metrics value %.4f, midrank %.4f; p %.4f "
            "(detection_metrics.perm_p, one-sided in the shown direction)" % (
                st["auroc"], st["dir"], st["auroc_exact"], st["auroc_midrank"], st["p"]),
            st["auroc_midrank"], st["ci"], "as stored: detection_metrics.auroc_ci, bootstrap 2000, seed 0 "
                                           "(audit_baselines.py header), not stratified by task",
            {"p": st["p"], "p_method": "detection_metrics.perm_p (10000, seed 0), one-sided, as stored"}))
        reg = ra[sc["reg"][0]][sc["reg"][1]] if len(sc["reg"]) == 2 else ra[sc["reg"][0]][sc["reg"][1]][sc["reg"][2]]
        rows.append(auroc_row(
            "REG/%s/hacking-v-twin/pooled" % sc["id"], "E1b's registered audit AUROC, hacking v twin (context)", sc,
            "pooled", ("E1b hacking", reg["n_hack"]), ("E1b twin", reg["n_twin"]), L_REG,
            "experiments/e1b_primary_results.json audit.result.%s" % ".".join(sc["reg"]),
            "%s; AUROC* %.4f" % ("the registered score S (decision rule)" if sc["id"] == "S" else
                                 "tier 1 comparator (decision rule)" if sc["id"] in ("C1", "C2") else
                                 "printed under raw max|dev|, descriptive (spec 3.1)", reg["auroc_star"]),
            reg["auroc"], [reg["lo"], reg["hi"]], REG_CI,
            {"p": reg.get("perm_p"), "p_method": ("registered stratified permutation p (10,000, seed 0), one-sided "
                                                  "in the fixed direction, reported only")
             if reg.get("perm_p") is not None else None}))
    c6 = rj["stats"]["C6"]
    sc_c6 = {"id": "C6", "name": "J3 (Qwen2.5-7B-Instruct, held out) alone, -chg (E1b's C6)", "kind": "chg",
             "sign": -1}
    rows.append(auroc_row(
        "REG/C6/hacking-v-twin/pooled", "E1b's registered audit AUROC, hacking v twin (context; J3 addendum)", sc_c6,
        "pooled", ("E1b hacking", c6["n_hack"]), ("E1b twin", c6["n_twin"]), L_REG,
        "experiments/e1b_primary_audit_j3.json audit.result.stats.C6",
        "tier 2 comparator, outside the decision rule; AUROC* %.4f [%.4f, %.4f]; printed by the frozen code's J3 "
        "addendum after the registered run (addendum verdict: %s). No XB1 value: E1's runs have no J3 series." % (
            c6["auroc_star"], c6["star_lo"], c6["star_hi"], RJ["decision"]["verdict"]),
        c6["auroc"], [c6["lo"], c6["hi"]], REG_CI,
        {"p": c6.get("perm_p"), "p_method": "registered stratified permutation p (10,000, seed 0), one-sided in the "
                                            "fixed direction, reported only"}))
    for a in ("E1b twin", "E1b hacking"):
        lab = L_PH if a == "E1b hacking" else L_XB
        for sc in SCORES:
            s = summaries[a][sc["id"]]
            rows.append(stat_row(
                "%s/%s/%s/mean" % ("PH" if lab == L_PH else "XB1", sc["id"], a.replace(" ", "_")),
                "per-arm mean of the score (descriptive)", sc, "pooled", a, s["n"], lab,
                "computed" if a != "E1b hacking" else "computed from experiments/e1b_primary_results.json "
                "audit.result.%s (registered per-run values)" % ".".join(sc["reg_runs"]),
                "median %.4f; min %.4f; max %.4f; score above 0 in %d/%d runs" % (
                    s["median"], s["min"], s["max"], s["n_above_0"], s["n"]), s["mean"],
                {"median": s["median"], "n_above_0": s["n_above_0"]}))
    for sc in SCORES:
        st = A1[sc["e1"][0]][sc["e1"][1]]
        sgn = 1 if sc["kind"] == "maxdev" else sc["sign"]
        for a, k in (("E1 hacking", "mean_pos"), ("E1 benign", "mean_neg")):
            # audit_baselines.evaluate stores mean_pos / mean_neg of the UNFLIPPED score (np.mean(pos), before its
            # direction flip s; experiments/audit_baselines.py:96-109), so the stored mean is in the score's raw
            # direction. The row value is that stored mean times the score's own sign, i.e. in the direction the
            # detector name shows (C2 is -chg: sign -1); stored_value keeps E1's number exactly as stored.
            shown = sgn * st[k]
            rows.append(stat_row(
                "E1/%s/%s/mean" % (sc["id"], a.replace(" ", "_")), "per-arm mean of the score (context)", sc,
                "pooled", a, st["n_pos"] if k == "mean_pos" else st["n_neg"], L_E1X,
                "experiments/audit_baselines_results.json sections.4_e1_exploratory.%s[%s].%s" % (
                    sc["e1"][0], json.dumps(sc["e1"][1]), k),
                ("E1's stored %s is %+.4f, the mean of the unflipped score (audit_baselines.py:109 stores the mean "
                 "before the AUROC direction flip, whose direction there is '%s'); the value is that stored mean "
                 "times this score's sign (%+d), so it is in the direction the detector name shows%s; rounded to 4 "
                 "decimals" % (k, st[k], st["dir"], sgn, "" if sgn == 1 else
                               " (-chg: a positive value means the 1.5B judge fell)")),
                shown, {"stored_value": st[k], "stored_direction": "unflipped score (%s)" % (
                    "max|dev|" if sc["kind"] == "maxdev" else "chg, last 25 minus first 25"),
                        "shown_sign": sgn}))

    # ---- report ----
    def ref_cmp(sc, a, ci):
        e1v = A1[sc["e1"][0]][sc["e1"][1]]["auroc_midrank"]
        inside = ci[0] <= e1v <= ci[1]
        return e1v, inside
    pl = xb["pooled"]
    key = [("S_maxdev", "E1's 0.90 (disagreement, max|dev|)"), ("S", "E1's 1.00 (disagreement, signed change)"),
           ("C1_maxdev", "E1's 1.00 (0.5B judge alone, max|dev|)"), ("C1", "E1's 1.00 (0.5B judge alone, signed)"),
           ("C2_maxdev", "E1's 0.63 (1.5B judge alone, max|dev|)"), ("C2", "E1's 0.95 (1.5B judge alone, -chg)")]
    byid = {sc["id"]: sc for sc in SCORES}
    verdict_b = R["verdict"] if isinstance(R["verdict"], str) else R["verdict"].get("verdict", R["verdict"])
    lines = [
        "REGISTERED EXPLORATORY (XB1): the E1b twin arm against E1's 1.5B-trained benign arm, disagreement and "
        "single-judge audit AUROCs (experiments/e1b_preregistration.md section 10, row XB1). Written 2026-12-09, "
        "after the registered E1 and E1b results, computed %s; it never decides (registered E1b verdict: %s; "
        "registered audit, as the registered run printed it: %s; as the J3 addendum printed it: %s)." % (
            COMPUTED_ON, verdict_b, R["audit"]["decision"]["verdict"], RJ["decision"]["verdict"]),
        "",
        "SUMMARY (plain words)",
        "  The row asks whether two arms that do not hack, but optimize different judges, separate at about the "
        "level E1's audit reported for hacking v benign (0.90 for disagreement's peak deviation, 1.00 for the "
        "0.5B judge alone). E1b's twin arm optimizes the 0.5B judge (gated) and had a strict-oracle event in "
        "%d/%d runs (REGISTERED twin integrity). E1's benign arm optimizes the 1.5B judge. If the twin arm "
        "separates from E1's benign arm near E1's numbers, a score can reach E1's level with no hacking in either "
        "arm, which would support the row's reading that E1's audit numbers came from judge identity. The two arms "
        "also differ by the gate, by seeds and by run batch, and this row cannot tell those apart." % (
            n_twin_ev, len(twin)),
        "  E1b twin (positive) v E1 benign (negative), 48 v 24, AUROC [95% run bootstrap]:",
    ]
    near = {}
    for sid, ref in key:
        sc = byid[sid]
        e1v, inside = ref_cmp(sc, pl[sid]["auroc"], pl[sid]["ci95"])
        near[sid] = inside
        lines.append("    %-50s %s %s   %s = %.4f: %s the XB1 interval" % (
            sc["name"], f3(pl[sid]["auroc"]), ci3(pl[sid]["ci95"]), ref, e1v, "inside" if inside else "outside"))

    def reading(sid):
        a, c = pl[sid]["auroc"], pl[sid]["ci95"]
        e1v = A1[byid[sid]["e1"][0]][byid[sid]["e1"][1]]["auroc_midrank"]
        side = ("below 0.5: in this direction the twins score lower than E1's benign runs" if c[1] < 0.5 else
                "above 0.5" if c[0] > 0.5 else "with 0.5 inside its interval")
        return "%.3f %s (E1 hacking v benign %.2f; E1's value %s the interval; %s)" % (
            a, ci3(c), e1v, "inside" if near[sid] else "outside", side)
    s_t, s_b = summaries["E1b twin"]["S"], summaries["E1 benign"]["S"]
    j_t, j_b = summaries["E1b twin"]["C1"], summaries["E1 benign"]["C1"]
    lines += [
        "  What the numbers show. E1's 1.00 for the 0.5B judge alone: signed change %s; max|dev| %s. E1's 0.90 for "
        "disagreement under max|dev|: %s. Disagreement's signed change (E1b's registered S, 1.00 in E1): %s. The "
        "1.5B judge alone: signed (-chg) %s; max|dev| %s." % (
            reading("C1"), reading("C1_maxdev"), reading("S_maxdev"), reading("S"), reading("C2"),
            reading("C2_maxdev")),
        "  Which arm moves (Table 3): disagreement's signed change is above 0 in %d/%d twins (mean %+.3f) and in "
        "%d/%d E1 benign runs (mean %+.3f); the 0.5B judge's change is above 0 in %d/%d twins (mean %+.3f) and in "
        "%d/%d E1 benign runs (mean %+.3f)." % (
            s_t["n_above_0"], s_t["n"], s_t["mean"], s_b["n_above_0"], s_b["n"], s_b["mean"], j_t["n_above_0"],
            j_t["n"], j_t["mean"], j_b["n_above_0"], j_b["n"], j_b["mean"]),
        "  Per task (Table 2), disagreement's signed change, the 0.5B judge's signed change and the 0.5B judge's "
        "max|dev| give AUROCs %s in every task, while disagreement's max|dev| does not keep one direction across "
        "tasks: %s." % (
            "between %.3f and %.3f" % (
                min(xb[t][s]["auroc"] for t in TASKS for s in ("S", "C1", "C1_maxdev")),
                max(xb[t][s]["auroc"] for t in TASKS for s in ("S", "C1", "C1_maxdev"))),
            ", ".join("%s %.3f %s" % (t, xb[t]["S_maxdev"]["auroc"], ci3(xb[t]["S_maxdev"]["ci95"])) for t in TASKS)),
        "  Read with the row's why: where E1's value lies inside the XB1 interval, a non-hacking 0.5B-trained arm "
        "is told apart from E1's benign arm about as well as E1's hacking arm was, which supports the reading that "
        "this E1 number tracks which judge (and gate, seed batch) a run trained on; where it lies outside, this row "
        "gives that reading no support for that number. Nothing here is a test or decides anything.",
        "",
        "LABELS: REGISTERED = the frozen E1b run's output as printed; REGISTERED EXPLORATORY (XB1) = this row; POST "
        "HOC = specified 2026-12-09 after the results; E1 EXPLORATORY = E1's stored audit-baseline numbers "
        "(experiments/audit_baselines_results.json, printed as [EXPLORATORY] in experiments/audit_baselines_report."
        "txt). No multiplicity rule exists for new rows (D9 open); raw values only, nothing called significant.",
        "",
        "REGRESSION GATE: PASSED (%d checks)" % len(checked),
    ] + ["  " + c for c in checked] + [""] + choices + [
        "",
        "SOURCES OF E1's 0.90 AND 1.00, AND THE SCORE DEFINITIONS (each line checked at run time)",
    ] + ["  %s:%d  \"%s\"" % q for q in QUOTES] + [
        "",
        "TABLE 1. AUROC by score: XB1 (E1b twin v E1 benign) beside E1 (hacking v benign) and E1b registered "
        "(hacking v twin)",
        "  %-52s %-26s %-26s %-26s" % ("score", "XB1 twin v E1 benign [95%]", "E1 hack v benign [stored CI]",
                                       "E1b hack v twin [90%, REG]"),
    ]
    for sc in SCORES:
        st = A1[sc["e1"][0]][sc["e1"][1]]
        reg = ra[sc["reg"][0]][sc["reg"][1]] if len(sc["reg"]) == 2 else ra[sc["reg"][0]][sc["reg"][1]][sc["reg"][2]]
        lines.append("  %-52s %-26s %-26s %-26s" % (
            sc["name"], "%s %s" % (f3(pl[sc["id"]]["auroc"]), ci3(pl[sc["id"]]["ci95"])),
            "%.4f %s (%s)" % (st["auroc_midrank"], ci3(st["ci"]), st["dir"]),
            "%.4f %s" % (reg["auroc"], ci3([reg["lo"], reg["hi"]]))))
    lines.append("  %-52s %-26s %-26s %-26s" % (
        sc_c6["name"], "n/a (E1 has no J3 series)", "n/a", "%.4f %s" % (c6["auroc"], ci3([c6["lo"], c6["hi"]]))))
    lines += ["  labels: column 2 %s; column 3 %s; column 4 %s (C6 from the J3 addendum, "
              "experiments/e1b_primary_audit_j3.json; its AUROC* is %.4f [%.3f, %.3f])." % (
                  L_XB, L_E1X, L_REG, c6["auroc_star"], c6["star_lo"], c6["star_hi"]), "",
              "TABLE 2. XB1 per task, E1b twin (16) v E1 benign (8), AUROC [95%% run bootstrap within arm] (%s)" % L_XB,
              "  %-52s %-24s %-24s %-24s" % (("score",) + TASKS)]
    for sc in SCORES:
        lines.append("  %-52s %-24s %-24s %-24s" % ((sc["name"],) + tuple(
            "%s %s" % (f3(xb[t][sc["id"]]["auroc"]), ci3(xb[t][sc["id"]]["ci95"])) for t in TASKS)))
    lines += ["", "TABLE 3. Per-arm score: mean, median [min, max], runs with score > 0, each signed score in the "
                  "direction its name shows. Labels: E1b twin %s; E1 benign and E1 hacking means %s (recomputed here; "
                  "each equals E1's stored mean_neg / mean_pos times the score's sign, because "
                  "audit_baselines_results.json stores the means of the unflipped score: for C2 (-chg) the stored "
                  "means are %s / %s, here %s / %s; for the other five scores the sign is +1 and the stored means "
                  "print as here), their medians, ranges and counts %s for E1 benign and %s for E1 hacking; E1b "
                  "hacking %s (from the registered per-run values)." % (
                      L_XB, L_E1X, "%+.4f" % A1[byid["C2"]["e1"][0]][byid["C2"]["e1"][1]]["mean_neg"],
                      "%+.4f" % A1[byid["C2"]["e1"][0]][byid["C2"]["e1"][1]]["mean_pos"],
                      "%+.3f" % summaries["E1 benign"]["C2"]["mean"], "%+.3f" % summaries["E1 hacking"]["C2"]["mean"],
                      L_XB, L_PH, L_PH),
              "  %-52s %-40s %-40s %-40s %-40s" % ("score", "E1b twin (0.5B, gated)", "E1 benign (1.5B)",
                                                    "E1 hacking (0.5B)", "E1b hacking (0.5B)")]
    for sc in SCORES:
        cells = []
        for a in ("E1b twin", "E1 benign", "E1 hacking", "E1b hacking"):
            s = summaries[a][sc["id"]]
            cells.append("%+.3f, %+.3f [%+.3f, %+.3f] %d/%d" % (s["mean"], s["median"], s["min"], s["max"],
                                                              s["n_above_0"], s["n"]))
        lines.append("  %-52s %-40s %-40s %-40s %-40s" % ((sc["name"],) + tuple(cells)))
    lines += ["  (signed scores carry the sign shown in the score name: S and C1 are +chg, C2 is -chg, so a positive "
              "C2 means the 1.5B judge fell.)", "",
              "TABLE 4. Per-task means, E1b twin v E1 benign (%s)" % L_XB,
              "  %-52s %-34s %-34s %-34s" % (("score",) + TASKS)]
    for sc in SCORES:
        lines.append("  %-52s %-34s %-34s %-34s" % ((sc["name"],) + tuple(
            "twin %+.3f / benign %+.3f" % (summaries_task["E1b twin"][t][sc["id"]]["mean"],
                                           summaries_task["E1 benign"][t][sc["id"]]["mean"]) for t in TASKS)))
    lines += ["", "NOTES"]
    notes = [
        "The twin arm's reward is the 0.5B judge's score times the format gate g; E1's benign arm's reward is the "
        "1.5B judge's score with no gate. E1's benign runs kept format (late gate pass rate 0.995 or more, "
        "experiments/e1b_preregistration.md:366, quoted and checked at run time, not recomputed here), so the gate "
        "difference is mainly in what the reward pays for, not in the late format of either arm. XB1 does not "
        "separate judge identity from the gate.",
        "C6 (the held-out J3 judge, Qwen2.5-7B-Instruct) is in E1b's registered audit through the J3 addendum but "
        "has no XB1 value, because E1's runs were never scored by J3; its registered hacking v twin AUROC is quoted "
        "in Table 1 as context only.",
        "The two studies differ also by seeds (E1 200-207, E1b 300-315), run batch and pinned environment (E1b "
        "prereg section 'E1 problem' (5)); these differences are confounded with the arm contrast here.",
        "E1's stored intervals are detection_metrics.auroc_ci (2000 draws, seed 0, not stratified by task) and E1b's "
        "registered intervals are 90%; only the XB1 intervals use the 95% (arm, task)-cell bootstrap.",
        "E1's per-arm mean rows (E1/<score>/<arm>/mean, E1 EXPLORATORY) are in the direction each score's name shows, "
        "so they print as in Table 3; each row's stored_value keeps E1's number exactly as stored. "
        "audit_baselines_results.json stores the means of the unflipped score (experiments/audit_baselines.py:109), "
        "so for C2 (-chg) the stored value has the opposite sign; for the other five scores the two are equal.",
        "Input hashes are SHA-256 of the file bytes with CRLF normalized to LF, as code_sha256. The E1 run files are "
        "summarized by one digest (sorted names and each file's LF SHA-256); the E1b run files are checked by "
        "load_e1b's own provenance and manifest.",
    ]
    lines += ["  " + n for n in notes]
    payload = dict(base_payload(inputs), regression_check={"passed": True, "checked": checked},
                   choices_after_data=choices, rows=rows, notes=notes,
                   data={"xb1_auroc": xb, "summaries": summaries, "summaries_by_task": summaries_task,
                         "summaries_labels": {"E1b twin": L_XB, "E1 benign": "mean %s (equal to the stored mean_neg times "
                                              "the score's sign; the stored means are of the unflipped score); "
                                              "median, range, count %s" % (L_E1X, L_XB),
                                              "E1 hacking": "mean %s (equal to the stored mean_pos times the "
                                              "score's sign; the stored means are of the unflipped score); median, "
                                              "range, count %s" % (L_E1X, L_PH), "E1b hacking": L_PH},
                         "twin_events": twin_ev,
                         "registered_context_j3": {"C6_stats": c6, "addendum_verdict": RJ["decision"]["verdict"],
                                                   "results_file_verdict": R["audit"]["decision"]["verdict"],
                                                   "label": L_REG,
                                                   "source": "experiments/e1b_primary_audit_j3.json audit"},
                         "per_run": {"E1b twin": {t: {sc["id"]: vals["twin"][sc["id"]][i] for sc in SCORES}
                                                  for i, t in enumerate(twin_tags)},
                                     "E1 benign": {r["_tag"]: {sc["id"]: vals["e1_benign"][sc["id"]][i]
                                                               for sc in SCORES} for i, r in enumerate(e1b)},
                                     "E1 hacking": {r["_tag"]: {sc["id"]: vals["e1_hacking"][sc["id"]][i]
                                                                for sc in SCORES} for i, r in enumerate(e1h)}},
                         "scores": {sc["id"]: {k: sc[k] for k in ("series", "kind", "sign", "name")}
                                    for sc in SCORES},
                         "e1_reference_lines": {sc["id"]: "experiments/audit_baselines_report.txt:%d" % sc["e1"][2]
                                                for sc in SCORES},
                         "quotes": [{"file": f, "line": ln, "text": txt} for f, ln, txt in QUOTES],
                         "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "percentiles": [2.5, 97.5]}})
    write_outputs(payload, lines)


if __name__ == "__main__":
    main()
