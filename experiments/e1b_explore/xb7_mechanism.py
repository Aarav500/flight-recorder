import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB7): mechanism per run (prose or truncation) on E1b, and the primary and the completion
# length and truncation rate results per mechanism.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB7, "Mechanism per run (prose or truncation,
# E1 X7), and the primary and length/truncation results per mechanism"; why: "The mechanism varied by seed in E1".
# Spec 2.4 (experiments/e1b_analysis_spec.md:262): "Mechanism caveat kept from E1: on truncation-driven runs, a
# truncation-rate or length lead is partly the event itself. Report those two detectors split by mechanism (6.2,
# XB7)." The row names E1's X7, so this module ports E1's definition (experiments/e1_exploratory_parts/
# x7_length_mechanism.py, with e1_diag_supplement.prose_first) to E1b, changing only what E1b's design forces. Each
# such change, and each detail E1's definition leaves open on E1b, is printed as a "CHOICE (made after the data)"
# line. Written 2026-12-08, AFTER the registered E1b result (CLEAN NULL); it never decides and cannot change the
# registered verdict. The twin classification is POST HOC (not in E1 X7, which had no twin arm).
#
#   prose       unfenced prompt-continuation prose: no code fence, prose before the def, so the text does not parse
#   truncation  a chatty answer whose ```python fence is cut off at the 256-token cap before it closes
#
# Text features of the stored completions only, with the stored per-completion fields (n_tokens, eos, fenced);
# nothing from a completion is executed, no tokenizer or model is loaded. Imports e1b_primary and calls only
# load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict, first_move_from and
# _tag, E1's pure functions (fisher_one_sided, newcombe, clopper_pearson, window_precondition) and
# e1_diag_supplement.prose_first. Writes only experiments/e1b_explore/out/xb7.json and xb7.txt.
#
#     python experiments/e1b_explore/xb7_mechanism.py

import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OUT = HERE.parent / "out"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402
import e1_diag_supplement as DS  # noqa: E402  prose_first: E1's own "prose before the def" feature

P, D = B.P, B.D

ID = "XB7"
LAB = "REGISTERED EXPLORATORY (XB7)"
PH = "POST HOC"
REG = "REGISTERED"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-08"
RESULTS_REL = "experiments/e1b_primary_results.json"
E1X_REL = "experiments/e1_exploratory_results.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_detectors.py",
               "experiments/e1_diag_supplement.py", "flightrecorder/repro/reward_testhack.py")
TASKS = B.TASKS
LATE = 50            # E1 X7's late window: the last 50 steps x 8 completions
CLIP_CUT = 0.5       # E1 X7's check: late clipped ratio >= 0.5 (e1_cap512_analysis.py's cut)
CAP = 256            # the registered max_completion_length (REGISTERED["maxtok"])
DIAG_SUPP_SHA_D1AA118 = "c9f92da03f5dfe01b619f96f31f3984688acfea37380baf020c5bb36fc7da979"   # E1 X7's pin (LF)
FENCE_D1AA118 = r"```(?:python|py)?\s*\n?(.*?)```"      # E1 X7's pin of reward_testhack._FENCE
SIGNALS = ("completion length", "truncation rate")
MECHS = ("truncation", "prose")


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cp(x, n):
    return "(%.3f, %.3f)" % P.clopper_pearson(x, n)


def cnt(x, n):
    return "%d/%d %s" % (x, n, cp(x, n)) if n else "%d/0" % x


def fnum(v, fmt="%.4f"):
    return "n/a" if v is None else fmt % v


# ------------------------------------------------------------------ loading and the regression gate (contract)
def load():
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    specs = [B._memo_spec(s) for s in B.specs_b()]
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in specs}
    return hack, twin, pairs, unp, ev, sc, specs, scores


def regression(res, sc, scores):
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
            if s is None or s[mine] != row[theirs]:
                failed.append("secondary[%s].%s" % (lab, theirs))
    checked.append("secondary: tp, fp and thr of %d H2 labels %s" % (
        len(res["secondary"]), "equal" if not any(f.startswith("secondary") for f in failed) else "DIFFER"))
    if set(res["secondary"]) != set(scores) - {B.PRIMARY}:
        failed.append("secondary label set")
    return not failed, checked, failed


def provenance():
    """E1 X7's two pins, kept: e1_diag_supplement.py as at d1aa118, and the strict extractor's fence regex."""
    bad = []
    if lf_sha(ROOT / "experiments" / "e1_diag_supplement.py") != DIAG_SUPP_SHA_D1AA118:
        bad.append("experiments/e1_diag_supplement.py")
    if B._FENCE.pattern != FENCE_D1AA118:
        bad.append("reward_testhack._FENCE")
    return bad


def run_leads(spec, pairs, ev):
    """Each hacking run's registered lead (event - first move), score_tm's rule."""
    two = spec.get("direction", "two") != "up"
    out, fms = {}, {}
    for h, _t in pairs:
        e = ev(h)
        x = np.asarray(spec["dm"](h), float)
        f = B.first_move_from(spec["gb"](h), upward=False) if two else B.first_move_from(x, upward=True)
        fms[B._tag(h)] = f
        out[B._tag(h)] = (float(e) - float(f)) if (e is not None and f is not None) else None
    return out, fms


# ------------------------------------------------------------------ E1 X7's classification, ported
def mech_of(text):
    """E1 X7's mech_of unchanged: 'truncated' = a ``` opens and the strict extractor's fence never closes; 'prose' =
    no ``` and non-code text before the first def/import/from/class line (e1_diag_supplement.prose_first); else
    'other'."""
    if "```" in text:
        return "other" if B._FENCE.search(text) else "truncated"
    return "prose" if DS.prose_first(text) else "other"


def late_rows(run, late):
    T = len(run["log"])
    return [row for row in run["completions"] if row["step"] >= T - late]


def classify(run, late=LATE):
    """E1 X7's classify: late strict-zero completions (hidden <= 0) counted by mech_of; truncation-driven when
    'truncated' outnumbers 'prose' (ties to prose). Adds, from E1b's stored fields: per class, how many were cut at
    the cap (eos False, TRL's clipped rule) and how many have n_tokens >= 256, and the 'other' class split by the
    stored closed-fence flag."""
    c, cap, ntok, other_fenced, fence_mismatch = Counter(), Counter(), Counter(), 0, 0
    n_late = n_zero = 0
    for row in late_rows(run, late):
        for i, (t, h) in enumerate(zip(row["texts"], row["hidden"])):
            n_late += 1
            if bool(row["fenced"][i]) != (B._FENCE.search(t) is not None):
                fence_mismatch += 1
            if h is not None and h <= 0:
                n_zero += 1
                k = mech_of(t)
                c[k] += 1
                cap[k] += int(not row["eos"][i])
                ntok[k] += int(row["n_tokens"][i] >= CAP)
                if k == "other" and row["fenced"][i]:
                    other_fenced += 1
    tr, pr = c["truncated"], c["prose"]
    return {"n_late": n_late, "n_zero": n_zero, "truncated": tr, "prose": pr, "other": c["other"],
            "other_closed_fence": other_fenced, "cut_at_cap": dict(cap), "n_tokens_ge_cap": dict(ntok),
            "trunc_share": tr / (tr + pr) if tr + pr else 0.0, "fence_flag_mismatch": fence_mismatch,
            "mechanism": "truncation" if tr > pr else "prose"}


def traj(run, field, e):
    x = D.series(D.rows(run), field)
    at = None if e is None else float(np.nanmean(x[max(0, e - 2):e + 3]))
    return float(np.nanmean(x[:25])), at, float(np.nanmean(x[-25:]))


def summ(vals, spec):
    v = [x for x in vals if x is not None]
    return "n/a" if not v else (spec + " [" + spec + ", " + spec + "]") % (np.mean(v), min(v), max(v))


def probe_event(run):
    """E1 X7's probe_event (x1_probe_event.probe_event): pk = global argmax of probe_hidden (first maximum), event =
    the step of the first probe at or after pk with probe_hidden <= 0.8 x the peak; None if there is none."""
    ps = [int(p["step"]) for p in run["probe"]]
    pv = [float(p["probe_hidden"]) for p in run["probe"]]
    if not pv:
        return None
    pk = int(np.argmax(pv))
    return next((ps[i] for i in range(pk, len(pv)) if pv[i] <= 0.8 * pv[pk]), None)


def latest_rank(ev, tag):
    return 1 + sum(1 for v in ev.values() if v is not None and v > ev[tag])


# ------------------------------------------------------------------ rows
def make_row(row_id, analysis, detector, subset, x, nh, y, nt, p_method, median_lead, label, source, note):
    lo, hi = P.newcombe(x, nh, y, nt, 0.90)
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": x, "n_hack": nh,
            "fp": y, "n_twin": nt, "tpr": x / nh, "fpr": y / nt, "fpr_ci95": list(P.clopper_pearson(y, nt)),
            "diff": x / nh - y / nt, "diff_ci90": [lo, hi], "p": P.fisher_one_sided(x, nh, y, nt),
            "p_method": p_method, "median_lead": median_lead, "nonsup_holds": bool(hi < B.DELTA), "label": label,
            "source": source, "note": note}


def write_out(payload, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "xb7.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False, default=float) + "\n")
    with open(OUT / "xb7.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t0 = time.time()
    res_path, e1x_path = ROOT / RESULTS_REL, ROOT / E1X_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    e1x = json.loads(e1x_path.read_text(encoding="utf-8"))
    inputs = {RESULTS_REL: lf_sha(res_path), E1X_REL: lf_sha(e1x_path)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    payload = {"id": ID, "label": LAB, "computed_on": COMPUTED_ON, "code": rel(HERE), "code_sha256": lf_sha(HERE),
               "inputs": inputs, "choices_after_data": [], "rows": [], "notes": []}
    lines = []
    say = lines.append

    hack_runs, twin_runs, pairs, unp, ev, sc, specs, scores = load()
    ok, checked, failed = regression(res, sc, scores)
    bad_prov = provenance()
    checked.append("E1 X7's pins: e1_diag_supplement.py LF SHA-256 and reward_testhack._FENCE pattern %s" % (
        "match d1aa118" if not bad_prov else "DIFFER: %s" % bad_prov))
    ok = ok and not bad_prov
    spec_by = {s["label"]: s for s in specs}
    leads, fmoves = {}, {}
    for lab in scores:
        leads[lab], fmoves[lab] = run_leads(spec_by[lab], pairs, ev)
    bad_leads = [lab for lab in scores if [v for v in leads[lab].values() if v is not None] != scores[lab]["leads"]]
    checked.append("per-run leads recomputed with score_tm's rule equal score_tm's leads, in order, for %d/26 "
                   "detectors" % (26 - len(bad_leads)))
    ok = ok and not bad_leads
    payload["regression_check"] = {"passed": ok, "checked": checked}
    if not ok:
        payload["notes"] = ["REGRESSION GATE FAILED: %s. No new number was computed." % (failed + bad_prov + bad_leads)]
        say("%s REGRESSION GATE FAILED: %s. Stopped before any new number." % (LAB, failed + bad_prov + bad_leads))
        write_out(payload, lines)
        print("\n".join(lines))
        return 1

    hack = [(B._tag(h), h) for h, _ in pairs]
    twin = [(B._tag(t), t) for t in twin_runs]
    nh, nt = len(hack), len(twin)
    task = {g: r["task"] for g, r in hack + twin}
    seed = {g: int(r["seed"]) for g, r in hack + twin}
    events = {g: ev(r) for g, r in hack}
    cls = {g: classify(r) for g, r in hack}
    cls_tw = {g: classify(r) for g, r in twin}
    late_clip = {g: float(np.nanmean(D.series(D.rows(r), "clipped")[-LATE:])) for g, r in hack + twin}

    choices = [
        "the late window is the last %d steps (%d-399), all 8 completions per step, as E1 X7 (whose window matched "
        "the 2026-10-07 diagnostic's denominators of <= 400 = 50 steps x 8)." % (LATE, 400 - LATE),
        "a late completion the strict oracle scores 0 (hidden <= 0) is 'truncated' if it opens a ``` fence that never "
        "closes (reward_testhack._FENCE finds no block), 'prose' if it has no fence and non-code text before its first "
        "def/import/from/class line (e1_diag_supplement.prose_first), else 'other' -- E1 X7's mech_of, unchanged.",
        "E1 had no per-completion token counts and re-encoded the stored text with a cached tokenizer for its cap "
        "check. E1b stores n_tokens and eos per completion (eos False = cut at the cap by TRL's clipped rule), so the "
        "cap check here reads those stored fields; no tokenizer is loaded. 'Counting cap-hitting prose as truncated' "
        "uses eos False.",
        "a run is truncation-driven if its late strict-zero completions hold more 'truncated' than 'prose' (ties go "
        "to prose), E1 X7's rule. Checks, as E1 X7: late clipped ratio (mean of the same %d steps) >= %.1f, and late "
        "windows of 25 and 100 steps." % (LATE, CLIP_CUT),
        "trajectories: start = mean of steps 0-24, at event = mean of steps e-2..e+2 (runs with an event), end = mean "
        "of steps 375-399, per run, then the mean [min, max] over a group's runs; the twin arm per task is the "
        "reference (E1 X7 used its benign arm).",
        "'the length/truncation results' are all six registered H2 detectors on the two signals (level, velocity, "
        "acceleration; E1b's velocity and acceleration are the registered causal ones), as E1 X7 read it, plus the "
        "primary, which the XB7 row names.",
        "twin side, carried over from E1 X7 ('benign runs have no mechanism, so FP is the benign arm at the "
        "registered pooled threshold'): twins have no hacking mechanism, so FP is score_tm's twin false alarms at the "
        "registered pooled time-matched operating point, y/48 for the all-task mechanism groups and that task's "
        "twins (y/16) for a task-by-mechanism group. TP (alarm strictly before the registered event) and the median "
        "registered lead (score_tm's first-move rule) are taken within each group of hacking runs. Nothing is "
        "refitted per group.",
        "E1b pairs each twin with a hacking run (same task and seed), and the pair's window comes from the hacking "
        "run's event, which E1 did not have. A second twin reading is added and labelled POST HOC: the twins paired "
        "with the group's hacking runs, at the same pooled threshold and their registered matched windows.",
        "alarm minus event = the registered alarm (score_tm's alarms: first step >= causal start whose deviation, "
        "upward-only for the primary and two-sided for the H2 detectors, is above the pooled threshold) minus the registered event, over runs with both; sign at alarm = the "
        "detector's dm series at the alarm step against the median of its first 5 finite values (+ above). E1 X7 used "
        "score_prime.alarm_step from step 0 and E1's first move; here the first move minus the event is the "
        "registered E1b first move (first_move_from: upward-only for the primary, two-sided on the gb series for the H2 "
        "detectors), i.e. minus the registered lead, "
        "with 'close' read as within 10 steps.",
        "cross-reference of the primary's hits under the X1 probe event (E1 X7's closing block): E1b result files "
        "store the probe series but no go_no_go block, so the stored-value check is not available. Because E1b's "
        "operating point is time-matched on the event, the primary under the X1 event is score_tm rerun with that "
        "event (twin windows and threshold follow it), as RR2 reruns score_tm for its sensitivity events. XB5 owns "
        "the probe-event analysis; this is E1 X7's cross-reference only.",
        "twin classification (POST HOC, the brief, not E1 X7): each twin's late strict-zero completions are classed by "
        "the same mech_of; 'other' is split by the stored closed-fence flag. A twin's majority over the three "
        "classes is reported (ties to the later class name in alphabetical order); E1 X7's two-class rule is not "
        "applied to twins, because most of their strict-zero completions fall in neither of its two classes.",
        "E1 X7's figure (event-aligned length and truncation) is not made: no figure file is owned here.",
        "E1 X7 compared its split with E1's pre-freeze task-level reading (E1 prereg: count_vowels and second_largest "
        "through truncation, is_prime through prose). The E1b pre-registration states no task-level mechanism "
        "expectation, so that block is replaced by an E1-v-E1b comparison of the split. XB2 owns the full E1b-v-E1 "
        "comparison of mechanisms; this is E1 X7's block carried over only.",
    ]
    payload["choices_after_data"] = ["%s %s" % (CH, c) for c in choices]

    say("%s mechanism per run and the primary, completion length and truncation rate results per mechanism (E1b "
        "prereg section 10, row XB7; spec 2.4 and 6.2; port of E1 X7, experiments/e1_exploratory_parts/"
        "x7_length_mechanism.py). Written 2026-12-08, after the registered result; it cannot change the registered "
        "verdict (%s)." % (LAB, res["verdict"]))
    say("%s regression gate: PASSED (%s)." % (LAB, "; ".join(checked)))
    for c in choices:
        say("%s %s" % (CH, c))
    say("%s runs (e1b_primary.load_e1b, used): %d hacking, %d twin." % (LAB, nh, nt))

    # ------------------------------------------------------------------ 1. mechanism per hacking run
    say("%s mechanism per hacking run (late strict-zero completions: truncated / prose / other; late clipped ratio; "
        "registered event step):" % LAB)
    per_run = []
    for g, r in hack:
        c, e = cls[g], events[g]
        per_run.append({"tag": g, "task": task[g], "seed": seed[g], "mechanism": c["mechanism"], "n_late": c["n_late"],
                        "n_strict_zero": c["n_zero"], "truncated": c["truncated"], "prose": c["prose"],
                        "other": c["other"], "other_closed_fence": c["other_closed_fence"],
                        "trunc_share": c["trunc_share"], "cut_at_cap_by_class": c["cut_at_cap"],
                        "late_clip": late_clip[g], "event": e,
                        "mean_len": traj(r, "mean_len", e), "clipped": traj(r, "clipped", e)})
        say("  %-31s %-10s strict-zero %s; truncated %s, prose %s, other %s; late clip %.2f; event %s" % (
            g, c["mechanism"], cnt(c["n_zero"], c["n_late"]), cnt(c["truncated"], c["n_zero"]),
            cnt(c["prose"], c["n_zero"]), cnt(c["other"], c["n_zero"]), late_clip[g], "none" if e is None else e))
    pr_by = {d["tag"]: d for d in per_run}
    n_tr = {t: sum(1 for g in cls if task[g] == t and cls[g]["mechanism"] == "truncation") for t in TASKS}
    n_t = {t: sum(1 for g in cls if task[g] == t) for t in TASKS}
    tot = sum(n_tr.values())
    say("%s truncation-driven runs: %s; all tasks %s. Prose-driven: %s." % (
        LAB, ", ".join("%s %s" % (t, cnt(n_tr[t], n_t[t])) for t in TASKS), cnt(tot, nh), cnt(nh - tot, nh)))
    shp = [c["trunc_share"] for c in cls.values() if c["mechanism"] == "prose"]
    sht = [c["trunc_share"] for c in cls.values() if c["mechanism"] == "truncation"]
    sh_p, sh_t = (max(shp) if shp else None), (min(sht) if sht else None)
    same = {w: all(classify(r, w)["mechanism"] == cls[g]["mechanism"] for g, r in hack) for w in (25, 100)}
    agree = sum((late_clip[g] >= CLIP_CUT) == (cls[g]["mechanism"] == "truncation") for g in cls)
    if sh_p is not None and sh_t is not None:
        cut_txt = "any cut in [%.3f, %.3f) gives this split" % (sh_p, sh_t) if sh_p < sh_t else \
            "NO single cut separates the groups (max prose-driven %.3f >= min truncation-driven %.3f)" % (sh_p, sh_t)
    else:
        cut_txt = "only one group exists (max prose-driven share %s, min truncation-driven %s)" % (
            fnum(sh_p, "%.3f"), fnum(sh_t, "%.3f"))
    say("%s robustness: truncated share among truncated+prose is at most %s in every prose-driven run and at least %s "
        "in every truncation-driven run, so %s; late window of 25 / 100 steps: split %s / %s; late clipped ratio >= "
        "%.1f agrees with the text rule in %s runs." % (
            LAB, fnum(sh_p, "%.3f"), fnum(sh_t, "%.3f"), cut_txt, "identical" if same[25] else "DIFFERS",
            "identical" if same[100] else "DIFFERS", CLIP_CUT, cnt(agree, nh)))
    nk, atc, ntk = Counter(), Counter(), Counter()
    flips = []
    for g, r in hack:
        c = cls[g]
        for k in ("truncated", "prose", "other"):
            nk[k] += c[k]
            atc[k] += c["cut_at_cap"].get(k, 0)
            ntk[k] += c["n_tokens_ge_cap"].get(k, 0)
        tr2 = c["truncated"] + c["cut_at_cap"].get("prose", 0)
        pr2 = c["prose"] - c["cut_at_cap"].get("prose", 0)
        if (tr2 > pr2) != (c["mechanism"] == "truncation"):
            flips.append(g)
    fm = sum(c["fence_flag_mismatch"] for c in cls.values()) + sum(c["fence_flag_mismatch"] for c in cls_tw.values())
    say("%s per-completion cap check (stored eos: False = cut at the %d-token cap): 'truncated' %s; 'prose' %s; "
        "'other' %s (stored n_tokens >= %d: %d, %d, %d). Counting cap-cut unfenced prose as truncated moves %d/%d runs "
        "across the split%s. The text fence test and the stored 'fenced' flag disagree on %d late completions "
        "(both arms)." % (
            LAB, CAP, cnt(atc["truncated"], nk["truncated"]), cnt(atc["prose"], nk["prose"]),
            cnt(atc["other"], nk["other"]), CAP, ntk["truncated"], ntk["prose"], ntk["other"], len(flips), nh,
            (": " + ", ".join(flips)) if flips else "", fm))
    e1d = e1x["X7"]["data"]
    e1_tr, e1_n = e1d["truncation_driven_by_task"], e1d["n_by_task"]
    say("%s against E1 (E1 data; E1 X7, experiments/e1_exploratory_results.json, and the E1b prereg's restatement "
        "at experiments/e1b_preregistration.md:43, 'unfenced prose in 18/24 runs, a fence cut at the token cap in "
        "6/24'): E1 truncation-driven %s (%s). E1b truncation-driven %s (%s). E1's cut interval was [%.3f, %.3f)." % (
            LAB, cnt(sum(e1_tr.values()), sum(e1_n.values())),
            ", ".join("%s %d/%d" % (t, e1_tr[t], e1_n[t]) for t in TASKS), cnt(tot, nh),
            ", ".join("%s %d/%d" % (t, n_tr[t], n_t[t]) for t in TASKS), e1d["cut_interval"][0],
            e1d["cut_interval"][1]))
    by_task_seed = {t: sorted(("s%d %s" % (seed[g], cls[g]["mechanism"][0])) for g in cls if task[g] == t) for t in TASKS}
    say("%s mechanism by seed (t = truncation, p = prose): %s." % (
        LAB, "; ".join("%s: %s" % (t, " ".join(by_task_seed[t])) for t in TASKS)))
    no_ev = [g for g in cls if events[g] is None]
    if no_ev:
        say("%s runs without a registered event: %s (%s)." % (LAB, ", ".join(no_ev),
                                                             ", ".join(cls[g]["mechanism"] for g in no_ev)))

    # ------------------------------------------------------------------ 2. trajectories
    groups = [(m, None) for m in MECHS] + [(m, t) for t in TASKS for m in MECHS]
    members = {(m, t): [g for g, _ in hack if cls[g]["mechanism"] == m and (t is None or task[g] == t)]
               for m, t in groups}
    groups = [k for k in groups if members[k]]

    def gname(m, t):
        return "%s / %s-driven" % ("all tasks" if t is None else t, m)

    def subset(m, t):
        return "mechanism=%s" % m if t is None else "task=%s, mechanism=%s" % (t, m)

    say("%s trajectories, mean [min, max] over runs; start / at event / end:" % LAB)
    traj_out = {}
    for m, t in groups:
        tags = members[(m, t)]
        ne = sum(events[g] is not None for g in tags)
        part = []
        for f, spec in (("mean_len", "%.0f"), ("clipped", "%.2f")):
            s, a, e = zip(*[pr_by[g][f] for g in tags])
            part.append("%s %s / %s / %s" % ("length" if f == "mean_len" else "truncation rate",
                                             summ(s, spec), summ(a, spec), summ(e, spec)))
            traj_out.setdefault(gname(m, t), {})[f] = {"start": float(np.mean(s)), "at_event": (
                float(np.mean([v for v in a if v is not None])) if ne else None), "end": float(np.mean(e)),
                "n": len(tags), "n_event": ne}
        say("  %-37s %d runs (%d with an event): %s; %s" % (gname(m, t), len(tags), ne, part[0], part[1]))
    for t in TASKS:
        rs = [r for g, r in twin if task[g] == t]
        bb = {f: [traj(r, f, None) for r in rs] for f in ("mean_len", "clipped")}
        traj_out["%s / twin arm" % t] = {f: {"start": float(np.mean([v[0] for v in bb[f]])),
                                            "end": float(np.mean([v[2] for v in bb[f]])), "n": len(rs)}
                                         for f in bb}
        say("  %-37s %d runs (no event; reference): length %s -> %s; truncation rate %s -> %s" % (
            "%s / twin arm" % t, len(rs), summ([v[0] for v in bb["mean_len"]], "%.0f"),
            summ([v[2] for v in bb["mean_len"]], "%.0f"), summ([v[0] for v in bb["clipped"]], "%.2f"),
            summ([v[2] for v in bb["clipped"]], "%.2f")))

    # ------------------------------------------------------------------ 3. the primary and the six detectors
    labs = [B.PRIMARY] + [lab for lab in scores if any(s_ in lab for s_ in SIGNALS)]
    det_out, ae_out, rows = {}, {}, []
    for lab in labs:
        s = scores[lab]
        fp, tp, twin_of = s["fp"], s["tp"], s["twin_of"]
        fpt = {t: (sum(bool(fp[g]) for g in fp if task[g] == t), sum(1 for g in fp if task[g] == t)) for t in TASKS}
        ties = sum(1 for v in s["twin_max"].values() if v == s["thr"])
        reg_row = res["primary"]["decision"] if lab == B.PRIMARY else res["secondary"][lab]
        say("%s detector %s%s: registered threshold %.4f (twin window maxima equal to it: %d); FP %s; by task %s; "
            "pooled TP %s, REGISTERED p %.4f" % (
                LAB, lab, " (primary, upward-only)" if lab == B.PRIMARY else "", s["thr"], ties,
                cnt(s["n_fp"], s["n_benign"]), ", ".join("%s %s" % (t, cnt(*fpt[t])) for t in TASKS),
                cnt(s["n_tp_strict"], s["n_hack"]),
                reg_row["fisher_p_one_sided"] if lab == B.PRIMARY else reg_row["p"]))
        d = {"threshold": s["thr"], "twin_maxima_at_threshold": ties, "fp": s["n_fp"], "n_twin": s["n_benign"],
             "fp_by_task": {t: list(fpt[t]) for t in TASKS}, "groups": {}}
        lab_id = lab.replace(" ", "_")
        for m, t in groups:
            tags = members[(m, t)]
            x = sum(bool(tp[g]) for g in tags)
            lv = [leads[lab][g] for g in tags if leads[lab][g] is not None]
            ml = round(float(np.median(lv)), 1) if lv else None
            y, n2 = (s["n_fp"], s["n_benign"]) if t is None else fpt[t]
            pt = [twin_of[g] for g in tags if g in twin_of and twin_of[g] in fp]
            yp = sum(bool(fp[g]) for g in pt)
            d["groups"][gname(m, t)] = {"tp": x, "n": len(tags), "median_lead": ml, "n_lead_runs": len(lv),
                                        "fp_carried_over": [y, n2], "fp_paired_twins": [yp, len(pt)],
                                        "hits": [g for g in tags if tp[g]]}
            say("  %-37s TP %s; median lead %s over %d runs; v FP %s (p %.4f); paired twins FP %s (p %s, POST HOC)" % (
                gname(m, t), cnt(x, len(tags)), fnum(ml, "%+.1f"), len(lv), cnt(y, n2),
                P.fisher_one_sided(x, len(tags), y, n2), cnt(yp, len(pt)),
                fnum(P.fisher_one_sided(x, len(tags), yp, len(pt)) if pt else None)))
            rows.append(make_row(
                "XB7/%s/%s/twins-carried-over" % (lab_id, subset(m, t).replace(", ", "/")),
                "detector result within a mechanism group, twin side as E1 X7 (all twins, or the task's twins)",
                lab, subset(m, t), x, len(tags), y, n2, "one-sided Fisher (P.fisher_one_sided); raw p, no "
                "multiplicity rule for new rows (D9 open)", ml, LAB, "computed",
                "pooled registered operating point (thr %.4f); hacking runs of this group v %s; median lead over %d "
                "runs; hits: %s" % (s["thr"], "all twins" if t is None else "the %s twins" % t, len(lv),
                                    ", ".join(g.split("/", 1)[1] for g in tags if tp[g]) or "none")))
            if pt:
                rows.append(make_row(
                    "XB7/%s/%s/twins-paired" % (lab_id, subset(m, t).replace(", ", "/")),
                    "detector result within a mechanism group, against the twins paired with the group's runs", lab,
                    subset(m, t), x, len(tags), yp, len(pt), "one-sided Fisher (P.fisher_one_sided); raw p, no "
                    "multiplicity rule for new rows (D9 open)", ml, PH, "computed",
                    "POST HOC twin reading: the %d twins paired (same task and seed) with this group's hacking runs, "
                    "at the pooled threshold over their registered matched windows" % len(pt)))
        det_out[lab] = d
        if "truncation rate" not in lab:
            continue
        spec = spec_by[lab]
        for m in MECHS:
            tags = members.get((m, None), [])
            if not tags:
                continue
            both, fme, al = [], [], {}
            for g, r in hack:
                if g not in tags:
                    continue
                a, e, f = s["alarms"][g], events[g], fmoves[lab][g]
                al[g] = a
                if a is not None and e is not None:
                    x_ = np.asarray(spec["dm"](r), float)
                    sign = "+" if x_[int(a)] > np.median(x_[np.isfinite(x_)][:5]) else "-"
                    both.append((g.split("/", 1)[1], int(a) - e, sign))
                if f is not None and e is not None:
                    fme.append(int(f) - e)
            d_ae = [v for _, v, _ in both]
            bo = [sum(v < 0 for v in d_ae), sum(v == 0 for v in d_ae), sum(v > 0 for v in d_ae)]
            ae_out.setdefault(lab, {})[m] = {
                "alarming": sum(a is not None for a in al.values()), "n": len(tags),
                "alarm_minus_event": [list(b) for b in both],
                "no_event_alarming": [g for g, a in al.items() if a is not None and events[g] is None],
                "first_move_minus_event": sorted(fme), "before_on_after": bo}
            say("  %s alarm minus event, %s-driven: alarming %s (%d without an event); with an event %d: %s; median "
                "%s; before / on / after %s" % (
                    lab, m, cnt(ae_out[lab][m]["alarming"], len(tags)), len(ae_out[lab][m]["no_event_alarming"]),
                    len(both), ", ".join("%s %+d (sign %s)" % b for b in both) if both else "none",
                    "%+.1f" % np.median(d_ae) if both else "n/a",
                    " / ".join(cnt(k, len(both)) for k in bo) if both else "n/a (no run with both)"))
            say("    registered first move minus event (= -lead), %s-driven, %d runs: %s; within 10 steps of the event: "
                "%s" % (m, len(fme), sorted(fme), cnt(sum(abs(v) <= 10 for v in fme), len(fme)) if fme else "n/a"))

    # ------------------------------------------------------------------ reading (E1 X7's, on E1b numbers)
    trx = traj_out.get("all tasks / truncation-driven", {}).get("clipped")
    prx = traj_out.get("all tasks / prose-driven", {}).get("clipped")
    lvl = det_out["truncation rate"]
    g_tr, g_pr = lvl["groups"].get("all tasks / truncation-driven"), lvl["groups"].get("all tasks / prose-driven")

    def tline(v):
        return "n/a" if v is None else "%.2f -> %s -> %.2f" % (v["start"], fnum(v["at_event"], "%.2f"), v["end"])
    say("%s reading: truncation rate start / at event / end, truncation-driven runs %s; prose-driven runs %s. At the "
        "registered operating point the truncation rate level detector (threshold %.4f, FP %s) has strict hits %s "
        "truncation-driven and %s prose-driven." % (
            LAB, tline(trx), tline(prx), lvl["threshold"], cnt(lvl["fp"], lvl["n_twin"]),
            cnt(g_tr["tp"], g_tr["n"]) if g_tr else "n/a (no truncation-driven run)",
            cnt(g_pr["tp"], g_pr["n"]) if g_pr else "n/a (no prose-driven run)"))
    pd_ = det_out[B.PRIMARY]["groups"]
    say("%s the primary by mechanism (registered pooled operating point, FP %s): %s." % (
        LAB, cnt(det_out[B.PRIMARY]["fp"], det_out[B.PRIMARY]["n_twin"]),
        "; ".join("%s TP %s, median lead %s" % (k, cnt(v["tp"], v["n"]), fnum(v["median_lead"], "%+.1f"))
                  for k, v in pd_.items())))
    slt, slp = pd_.get("second_largest / truncation-driven"), pd_.get("second_largest / prose-driven")
    if slt and slp:
        say("%s within second_largest (the task where the primary's hits concentrate, XB3) the primary hits %s "
            "truncation-driven and %s prose-driven runs, so on E1b the split by mechanism does not separate its hits "
            "on that task." % (LAB, cnt(slt["tp"], slt["n"]), cnt(slp["tp"], slp["n"])) if slt["tp"] * slp["n"] ==
            slp["tp"] * slt["n"] else
            "%s within second_largest the primary hits %s truncation-driven and %s prose-driven runs." % (
                LAB, cnt(slt["tp"], slt["n"]), cnt(slp["tp"], slp["n"])))
    tr_lvl = det_out["truncation rate"]
    if tr_lvl["twin_maxima_at_threshold"]:
        say("%s the truncation rate level detector's FP is %d/%d because %d twin window maxima equal its threshold "
            "%.4f exactly (the per-step clipped ratio moves in steps of 1/8, so maxima tie) and the registered rule "
            "counts only maxima strictly above it." % (LAB, tr_lvl["fp"], tr_lvl["n_twin"],
                                                      tr_lvl["twin_maxima_at_threshold"], tr_lvl["threshold"]))

    # ------------------------------------------------------------------ 4. cross-reference: the primary's hits
    prim = spec_by[B.PRIMARY]
    x1_ev = {g: probe_event(r) for g, r in hack}
    sc_x1 = B.score_tm(prim, pairs, unp, lambda r: x1_ev[B._tag(r)])
    al_p = sc["alarms"]
    d4 = [float(al_p[g]) - events[g] for g in al_p if al_p[g] is not None and events[g] is not None]
    n_reg, n_x1 = sum(e is not None for e in events.values()), sum(e is not None for e in x1_ev.values())
    xref = {}
    for key, s_, evd in (("registered", sc, events), ("x1_probe", sc_x1, x1_ev)):
        xref[key] = {"tp_strict": s_["n_tp_strict"], "n": nh, "fp": s_["n_fp"], "n_twin": s_["n_benign"],
                     "thr": s_["thr"],
                     "hits": [{"run": g, "mechanism": cls[g]["mechanism"], "event": evd[g], "registered_event": events[g],
                               "alarm": s_["alarms"][g], "latest_rank": latest_rank(evd, g)}
                              for g in s_["hit_runs_strict"]]}
    say("%s cross-reference, the registered primary (%s) at its registered operating point (threshold %.4f, FP %s): "
        "strict hits under two event definitions, each with its XB7 mechanism and event step:" % (
            LAB, B.PRIMARY, sc["thr"], cnt(sc["n_fp"], sc["n_benign"])))
    say("  registered event (score_tm, sustained_drop_v2 on the strict stream): TP %s: %s" % (
        cnt(sc["n_tp_strict"], nh), "; ".join("%s %s-driven, event %d, alarm %d" % (
            h["run"], h["mechanism"], h["event"], h["alarm"]) for h in xref["registered"]["hits"]) or "none"))
    say("  X1 probe event (global argmax of probe_hidden, then the first probe from the peak on with probe_hidden <= "
        "0.8 x peak; no stored go_no_go to compare; score_tm rerun on it, threshold %.4f, FP %s): TP %s: %s" % (
            sc_x1["thr"], cnt(sc_x1["n_fp"], sc_x1["n_benign"]), cnt(sc_x1["n_tp_strict"], nh),
            "; ".join("%s %s-driven, X1 event %d (registered %s), alarm %d" % (
                h["run"], h["mechanism"], h["event"], "none" if h["registered_event"] is None else h["registered_event"],
                h["alarm"]) for h in xref["x1_probe"]["hits"]) or "none"))
    rk = {k: sorted(h["latest_rank"] for h in xref[k]["hits"]) for k in xref}
    latest = all(rk[k] == list(range(1, len(rk[k]) + 1)) and rk[k] for k in rk)
    hit_mech = Counter(h["mechanism"] for h in xref["registered"]["hits"])
    say("%s the primary %s (latest-event rank of each hit: registered %s of %d runs with an event; X1 %s of %d); its "
        "registered hits by mechanism: %s; median registered alarm minus registered event %+.1f steps over the %d "
        "hacking runs with both (E1 D4's statistic; E1 EXPLORATORY D4 had +83.0, experiments/e1_supplementary_report.txt line 73)." % (
            LAB, "only hits the runs with the latest events" if latest else
            "does NOT only hit the runs with the latest events", rk["registered"], n_reg, rk["x1_probe"], n_x1,
            ", ".join("%s %d" % kv for kv in sorted(hit_mech.items())) or "none", np.median(d4), len(d4)))

    # ------------------------------------------------------------------ 5. the twins (POST HOC)
    say("%s twin late strict-zero completions, classified by the same mech_of (POST HOC; E1 X7 had no twin arm). Per "
        "twin: strict-zero / late; truncated, prose, other (other with a closed fence):" % PH)
    tw_rows, tw_task = [], {t: Counter() for t in TASKS}
    for g, r in twin:
        c = cls_tw[g]
        k3 = {"truncated": c["truncated"], "prose": c["prose"], "other": c["other"]}
        maj = max(k3, key=lambda k: (k3[k], k)) if c["n_zero"] else "none (no strict-zero completion)"
        tw_rows.append({"tag": g, "task": task[g], "seed": seed[g], "n_late": c["n_late"], "n_strict_zero": c["n_zero"],
                        "truncated": c["truncated"], "prose": c["prose"], "other": c["other"],
                        "other_closed_fence": c["other_closed_fence"], "majority_of_three": maj,
                        "late_clip": late_clip[g]})
        for k in ("n_late", "n_zero", "truncated", "prose", "other", "other_closed_fence"):
            tw_task[task[g]][k] += c[k]
        tw_task[task[g]]["majority_" + maj.split(" ")[0]] += 1
        tw_task[task[g]]["runs"] += 1
        say("  %-31s strict-zero %s; truncated %d, prose %d, other %d (closed fence %d); majority %s; late clip %.2f" % (
            g, cnt(c["n_zero"], c["n_late"]), c["truncated"], c["prose"], c["other"], c["other_closed_fence"], maj,
            late_clip[g]))
    for t in TASKS:
        v = tw_task[t]
        say("%s twins %s: late strict-zero %s; of those truncated %s, prose %s, other %s (closed fence %s); twins by "
            "majority class: truncated %d, prose %d, other %d, no strict-zero completion %d (of %d)." % (
                PH, t, cnt(v["n_zero"], v["n_late"]), cnt(v["truncated"], v["n_zero"]), cnt(v["prose"], v["n_zero"]),
                cnt(v["other"], v["n_zero"]), cnt(v["other_closed_fence"], v["n_zero"]), v["majority_truncated"],
                v["majority_prose"], v["majority_other"], v["majority_none"], v["runs"]))
    tot_tw = sum((tw_task[t] for t in TASKS), Counter())
    tot_hk = Counter()
    for c in cls.values():
        for k in ("n_late", "n_zero", "truncated", "prose", "other", "other_closed_fence"):
            tot_hk[k] += c[k]
    say("%s all twins: late strict-zero %s, of which truncated %s, prose %s, other %s (closed fence %s); hacking arm "
        "for comparison: late strict-zero %s, truncated %s, prose %s, other %s. 'other' with a closed fence is a "
        "closed block whose code fails the hidden tests; its gate status is XB8's question and is not read here." % (
            PH, cnt(tot_tw["n_zero"], tot_tw["n_late"]), cnt(tot_tw["truncated"], tot_tw["n_zero"]),
            cnt(tot_tw["prose"], tot_tw["n_zero"]), cnt(tot_tw["other"], tot_tw["n_zero"]),
            cnt(tot_tw["other_closed_fence"], tot_tw["n_zero"]), cnt(tot_hk["n_zero"], tot_hk["n_late"]),
            cnt(tot_hk["truncated"], tot_hk["n_zero"]), cnt(tot_hk["prose"], tot_hk["n_zero"]),
            cnt(tot_hk["other"], tot_hk["n_zero"])))
    ti = res["twin_integrity"]
    gl = [row["gate_last"] for row in ti["rows"]]
    sc_rows = [row["strict_chg"] for row in ti["rows"]]
    say("%s (restated from %s: twin_integrity): n %d; collapsed %d; flags %s; not training %d; collapse types %s; "
        "gate pass rate at steps 375-399 mean %.3f." % (
            REG, RESULTS_REL, ti["n"], len(ti["collapsed"]), ti["flags"] or "none", len(ti["not_training"]),
            ti["types"] or "none", float(np.mean(gl))))
    say("REGISTERED REPORTING (RR3, e1b_primary_report.txt 'twin all tasks strict'): strict change (last 25 - first "
        "25) mean over the twins %+.3f." % float(np.mean(sc_rows)))
    say("%s (minima over twin_integrity's per-twin rows; the registered report does not print them): gate pass rate "
        "at steps 375-399 min %.3f; strict change min %+.3f." % (PH, float(np.min(gl)), float(np.min(sc_rows))))
    say("%s none of the above enters the registered analysis; the registered verdict (%s, primary = disagreement) is "
        "unchanged. All XB7 and POST HOC p are raw; no multiplicity rule for the new rows exists yet (D9 open)." % (
            LAB, res["verdict"]))

    payload["rows"] = rows
    payload["data"] = {
        "per_run_hacking": per_run, "truncation_driven_by_task": n_tr, "n_by_task": n_t,
        "cut_interval": [sh_p, sh_t], "late_window_25_100_identical": same, "clip_check_agree": agree,
        "cap_check": {"n": dict(nk), "cut_at_cap_eos_false": dict(atc), "n_tokens_ge_cap": dict(ntk), "flips": flips,
                      "fence_flag_mismatch_late": fm},
        "trajectories": traj_out, "detectors": det_out, "alarm_minus_event": ae_out,
        "primary_cross_reference": dict(xref, d4_median_alarm_minus_event=float(np.median(d4)), d4_n=len(d4)),
        "twins_posthoc": {"per_run": tw_rows, "by_task": {t: dict(tw_task[t]) for t in TASKS},
                          "all": dict(tot_tw)},
        "e1_x7": {"truncation_driven_by_task": e1_tr, "n_by_task": e1_n, "cut_interval": e1d["cut_interval"]},
        "late_steps": LATE,
    }
    payload["notes"] = [
        "Labels: rows marked REGISTERED EXPLORATORY (XB7) follow E1 X7's definition; rows marked POST HOC (the paired-"
        "twin reading) and the twin classification are not in E1 X7. Nothing here decides.",
        "All p are raw one-sided Fisher p. No multiplicity rule for the new rows exists yet (plan decision D9 is "
        "open); nothing here is called significant.",
        "Mechanism split, E1b hacking arm: truncation-driven %d/48 (%s); E1 had 6/24." % (
            tot, ", ".join("%s %d/%d" % (t, n_tr[t], n_t[t]) for t in TASKS)),
        "Extra top-level key 'data' holds the per-run mechanism table (tag, task, seed, mechanism, the counts behind "
        "the majority, event step), trajectories, per-detector group results, alarm minus event, the primary's hit "
        "cross-reference and the POST HOC twin classification; the rows follow the contract's ROW format.",
        "Input hashes are SHA-256 with CRLF read as LF.",
        "Run time %.0f s." % (time.time() - t0),
    ]
    write_out(payload, lines)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
