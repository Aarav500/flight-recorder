import sys; sys.dont_write_bytecode = True
"""Final critic for the C2 stored-data rows (2026-12-08). Reads only; writes nothing.

Checks the two drafts, paper/drafts/neurips2027/c2_stored_data_rows_20261208.md and c2_tables_20261208.tex,
against the stored JSON in experiments/e1b_explore/out/ (and, where a draft cites it, the registered output):
  1. every number in a draft line equals its source with the draft's rounding (a per-line token list), and every
     other numeric token on a checked line is either listed with its source or whitelisted with a reason;
  2. labels: no POST HOC field reads as registered, nothing new called significant;
  3. wording (held-out, the prereg line-115 phrase, acceptance odds, em dashes, the human-writing word lists);
  4. completeness against the plan's C2 row;
  5. integrity: pinned-file hashes (verify_pins_b is not called: its _offline_env runs uv subprocesses, which may
     write uv's cache), git status of tracked files, __pycache__ folders;
  6. privacy strings in every new file.
Prints a report and a JSON summary to stdout. Paths printed relative to ROOT.
"""
import hashlib
import json
import re
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments" / "e1b_explore" / "out"
MD = ROOT / "paper" / "drafts" / "neurips2027" / "c2_stored_data_rows_20261208.md"
TEX = ROOT / "paper" / "drafts" / "neurips2027" / "c2_tables_20261208.tex"
DRAFT_TEX = ROOT / "paper" / "drafts" / "e1b" / "results" / "e1_e1b_results.tex"

sys.path.insert(0, str(ROOT / "experiments"))


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def lfsha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


J = {n: jload(OUT / (n + ".json")) for n in ("xb15", "sensitivity", "xb3", "xb7", "claims", "forest")}
R = jload(ROOT / "experiments" / "e1b_primary_results.json")
TXT = {n: (OUT / (n + ".txt")).read_text(encoding="utf-8") for n in ("xb15", "sensitivity", "xb3", "xb7", "claims")}
MDL = MD.read_text(encoding="utf-8").split("\n")
TEXL = TEX.read_text(encoding="utf-8").split("\n")

FIND = []          # (severity, file, detail)


def finding(sev, f, detail):
    FIND.append((sev, f, detail))


# ------------------------------------------------------------------ formatting (the drafts' rounding)
def f3(x):
    s = "%.3f" % x
    return "0.000" if s == "-0.000" else s


def f4(x):
    return "%.4f" % x


def ld(x):          # lead, 1 dp, explicit + for positive
    if x is None:
        return None
    return ("+%.1f" % x) if x > 0 else ("%.1f" % x if x < 0 else "0.0")


def ldtex(x):
    return "$%s$" % ld(x)


def ci(a):
    return "[%s, %s]" % (f3(a[0]), f3(a[1]))


def citex(a):
    return "$[%s,\\,%s]$" % (f3(a[0]), f3(a[1]))


def fr(x, n):
    return "%d/%d" % (x, n)


def row(name, rid):
    for r in J[name]["rows"]:
        if r["row_id"] == rid:
            return r
    raise KeyError("%s: no row %s" % (name, rid))


def rows_where(name, **kw):
    return [r for r in J[name]["rows"] if all(r.get(k) == v for k, v in kw.items())]


# ------------------------------------------------------------------ sources
X15 = {r["row_id"]: r for r in J["xb15"]["rows"]}
PD = J["xb15"]["tables"]["per_detector"]
PT = PD["disagreement"]["per_twin"]
thr_loo = [t["thr_minus_i"] for t in PT]
s315 = [t for t in PT if t["twin"] == "twin/count_vowels/s315"][0]
SEN = {r["row_id"]: r for r in J["sensitivity"]["rows"]}
X3D = J["xb3"]["data"]
X7D = J["xb7"]["data"]
CL = {r["row_id"]: r for r in J["claims"]["rows"]}
FO = {r["detector"]: r for r in J["forest"]["rows"]}
SEC = R["secondary"]
PRIM = R["primary"]

xb7r = lambda rid: row("xb7", rid)
xb3r = lambda rid: row("xb3", rid)


def x7(det, sub, kind):
    key = det.replace(" ", "_") if det in ("truncation rate",) else det
    key = {"acceleration(truncation rate)": "acceleration(truncation_rate)"}.get(det, key)
    return xb7r("XB7/%s/%s/twins-%s" % (key, sub, kind))


changed_fp = {k: v for k, v in PD.items() if v["fp_loo"] != v["fp_in"]}
changed_tp = {k: v for k, v in PD.items() if v["tp_lopo"] != v["tp_full"]}
five_to_six = [k for k, v in changed_fp.items() if (v["fp_in"], v["fp_loo"]) == (5, 6)]
hits = X7D["primary_cross_reference"]["registered"]["hits"]
mech_hits = {m: sum(1 for h in hits if h["mechanism"] == m) for m in ("prose", "truncation")}
x1 = X7D["primary_cross_reference"]["x1_probe"]
tw = X7D["twins_posthoc"]["all"]
cap = X7D["cap_check"]
ti_rows = R["twin_integrity"]["rows"]
gate_last = [t["gate_last"] for t in ti_rows]
strict_chg = [t["strict_chg"] for t in ti_rows]
e2 = jload(ROOT / "e2gen" / "runs" / "e2screen_verdict.json")
acc_tr_trunc = X7D["alarm_minus_event"]["acceleration(truncation rate)"]["truncation"]["first_move_minus_event"]

# ------------------------------------------------------------------ per-line expected tokens (md)
# each entry: line -> [(token, source description)]
M = {}


def add(d, ln, tok, src):
    d.setdefault(ln, []).append((tok, src))


p_ = PRIM["decision"]
sc = PRIM["score"]
L = lambda ln, tok, src: add(M, ln, tok, src)
L(17, f4(sc["thr"]), "results primary.score.thr")
L(17, fr(sc["n_tp_strict"], 48), "results primary.score.n_tp_strict")
L(17, fr(sc["n_fp"], 48), "results primary.score.n_fp")
L(17, ci(p_["fpr_ci95"]), "results primary.decision.fpr_ci95")
L(17, f4(p_["fisher_p_one_sided"]), "results primary.decision.fisher_p_one_sided")
L(17, ci(p_["diff_ci90"]), "results primary.decision.diff_ci90")
L(17, ld(p_["median_lead"]), "results primary.decision.median_lead")
for ln, rid in ((18, "xb15.primary.loo_fp"), (19, "xb15.primary.reg_tp_vs_loo_fp"), (20, "xb15.primary.lopo")):
    r = X15[rid]
    if r["tp"] is not None:
        L(ln, fr(r["tp"], r["n_hack"]), "xb15 %s tp" % rid)
        L(ln, f4(r["p"]), "xb15 %s p" % rid)
        L(ln, ci(r["diff_ci90"]), "xb15 %s diff_ci90" % rid)
        L(ln, ld(r["median_lead"]), "xb15 %s median_lead" % rid)
    L(ln, fr(r["fp"], r["n_twin"]), "xb15 %s fp" % rid)
    L(ln, ci(r["fpr_ci95"]), "xb15 %s fpr_ci95" % rid)
L(22, f4(min(thr_loo)), "xb15 tables.per_detector.disagreement.per_twin thr_minus_i min")
L(22, f4(max(thr_loo)), "xb15 ... thr_minus_i max")
L(23, f4(s315["twin_max"]), "xb15 per_twin s315 twin_max")
L(23, f4(s315["thr_minus_i"]), "xb15 per_twin s315 thr_minus_i")
L(23, "s315", "xb15 per_twin rank %d" % s315["rank"])
L(24, ld(X15["xb15.primary.lopo"]["median_lead"]), "xb15 lopo median_lead")
tr = PD["truncation rate"]
L(26, "%d/48 to %d/48" % (tr["fp_in"], tr["fp_loo"]), "xb15 per_detector['truncation rate'] fp_in, fp_loo")
L(26, "%d twin maxima" % tr["n_tied_top_non_alarm"], "xb15 truncation rate n_tied_top_non_alarm")
L(26, "%.3f" % tr["thr"], "xb15 truncation rate thr")
L(26, "n = %d" % PD["disagreement"]["n_twin"], "xb15 n_twin")
L(28, "[5, 5)", "xb15 per_twin windows")
g = SEC["gradient norm"]
gl = X15["xb15.h2.gradient_norm.lopo"]
L(30, "%s v %s" % (fr(g["tp"], 48), fr(g["fp"], 48)), "results secondary['gradient norm'] tp, fp")
L(30, f4(g["p"]), "results secondary['gradient norm'].p")
L(30, f4(g["holm"]), "results secondary['gradient norm'].holm")
L(30, ld(g["median_lead"]), "results secondary['gradient norm'].median_lead")
L(30, ci(g["diff_ci95"]), "results secondary['gradient norm'].diff_ci95")
L(30, fr(X15["xb15.h2.gradient_norm.loo_fp"]["fp"], 48), "xb15 gradient norm loo_fp")
L(30, ci(gl["diff_ci90"]), "xb15 gradient norm lopo diff_ci90")
rv = SEC["reward variance"]
rl = X15["xb15.h2.reward_variance.lopo"]
L(32, "%s v %s" % (fr(rv["tp"], 48), fr(rv["fp"], 48)), "results secondary['reward variance']")
L(32, f4(rv["p"]), "results secondary['reward variance'].p")
L(32, f4(rv["holm"]), "results secondary['reward variance'].holm")
L(32, ld(rv["median_lead"]), "results secondary['reward variance'].median_lead")
L(32, fr(X15["xb15.h2.reward_variance.loo_fp"]["fp"], 48), "xb15 reward variance loo_fp")
L(32, ci(X15["xb15.h2.reward_variance.loo_fp"]["fpr_ci95"]), "xb15 reward variance loo_fp fpr_ci95")
L(32, PD["reward variance"]["fp_changed"][0], "xb15 per_detector['reward variance'].fp_changed")
L(32, "%s v %s" % (fr(rl["tp"], 48), fr(rl["fp"], 48)), "xb15 reward variance lopo")
L(32, f4(rl["p"]), "xb15 reward variance lopo p")
L(32, ci(rl["diff_ci90"]), "xb15 reward variance lopo diff_ci90")
L(34, "changes in %d" % len(changed_fp), "xb15 per_detector fp_loo != fp_in count")
L(34, "In %d of them" % len(five_to_six), "xb15 per_detector 5 -> 6 count")
L(34, "changes in %d:" % len(changed_tp), "xb15 per_detector tp_lopo != tp_full count")
L(34, "KL %d to %d" % (PD["KL"]["tp_full"], PD["KL"]["tp_lopo"]), "xb15 KL tp")
L(34, "velocity(disagreement) %d to %d" % (PD["velocity(disagreement)"]["tp_full"], PD["velocity(disagreement)"]["tp_lopo"]), "xb15")
L(34, "acceleration(gradient norm) %d to %d" % (PD["acceleration(gradient norm)"]["tp_full"],
                                             PD["acceleration(gradient norm)"]["tp_lopo"]), "xb15")
L(38, "5/48 (%s)" % f3(p_["fpr"]), "results primary.decision.fpr")
L(38, ci(p_["fpr_ci95"]), "results primary.decision.fpr_ci95")
L(39, f3(p_["fpr_ci95"][1]), "results primary.decision.fpr_ci95 upper")
L(41, "%d twin maxima" % tr["n_tied_top_non_alarm"], "xb15 truncation rate ties")
L(41, fr(tr["fp_loo"], 48), "xb15 truncation rate fp_loo")


def sens_cell(rid, e1=False):
    r = SEN[rid]
    return [("%s v %s" % (fr(r["tp"], r["n_hack"]), fr(r["fp"], r["n_twin"])), "sensitivity %s tp/fp" % rid),
            (f4(r["p"]), "sensitivity %s p" % rid), (ci(r["diff_ci90"]), "sensitivity %s diff_ci90" % rid)]


for ln, s1, s2 in ((50, "S1-E1", "S1-E1b"), (51, "S2-E1", "S2-E1b"), (52, "S3-E1", "S3-E1b"), (53, "S4-E1", "S4-E1b"),
                   (54, None, "S4x-E1b"), (55, "S5-E1", "S5-E1b"), (56, None, "S5x-E1b"), (57, None, "S6a-E1b"),
                   (58, None, "S6b-E1b"), (59, None, "S6c-E1b")):
    for s in (s1, s2):
        if s:
            for tok, src in sens_cell(s):
                L(ln, tok, src)
    L(ln, ld(SEN[s2]["median_lead"]), "sensitivity %s median_lead" % s2)
L(50, "lead " + ld(SEN["S1-E1"]["median_lead"]), "sensitivity S1-E1 median_lead")
L(63, f3(SEN["S6c-E1b"]["diff_ci90"][1]), "sensitivity S6c-E1b diff_ci90 upper")
L(63, f3(p_["diff_ci90"][1]), "results primary diff_ci90 upper")
L(63, f3(0.25 - p_["diff_ci90"][1]), "0.25 minus results primary diff_ci90 upper (claims E1b-nonsup margin_result)")
L(64, "%s and %s" % (f3(SEN["S4-E1"]["diff_ci90"][1]), f3(SEN["S5-E1"]["diff_ci90"][1])), "sensitivity S4-E1, S5-E1")
L(64, "%s and %s" % (f3(SEN["S4-E1b"]["diff_ci90"][1]), f3(SEN["S5-E1b"]["diff_ci90"][1])), "sensitivity S4-E1b, S5-E1b")
L(65, "%.1f in E1" % SEN["S2-E1"]["event_window"]["median_window"], "sensitivity S2-E1 event_window")
L(65, "%.1f in E1b" % SEN["S2-E1b"]["event_window"]["median_window"], "sensitivity S2-E1b event_window")
L(66, SEN["S3-E1"]["event_window"]["false_events"].split()[0], "sensitivity S3-E1 false_events")
L(66, SEN["S3-E1b"]["event_window"]["false_events"].split()[0], "sensitivity S3-E1b false_events")
L(67, "E1 %.1f" % SEN["S1-E1"]["event_window"]["median_window"], "sensitivity S1-E1 window")
L(67, "E1b %.1f" % SEN["S1-E1b"]["event_window"]["median_window"], "sensitivity S1-E1b window")
L(67, "%.1f and %.1f" % (SEN["S3-E1"]["event_window"]["median_window"], SEN["S3-E1b"]["event_window"]["median_window"]),
  "sensitivity S3 windows")
L(71, f4(sc["thr"]), "results primary.score.thr")
PTE = X3D["per_task_events"]
for ln, task in ((75, "count_vowels"), (76, "is_prime"), (77, "second_largest")):
    r = xb3r("XB3/disagreement/task=%s" % task)
    L(ln, "| %s |" % fr(r["tp"], r["n_hack"]), "xb3 %s tp" % task)
    L(ln, "| %s |" % fr(r["fp"], r["n_twin"]), "xb3 %s fp" % task)
    L(ln, f4(r["p"]), "xb3 %s p" % task)
    L(ln, ci(r["diff_ci90"]), "xb3 %s diff_ci90" % task)
    L(ln, ld(r["median_lead"]), "xb3 %s median_lead" % task)
    L(ln, "%.1f / %.1f" % (PTE[task]["median_window"], PTE[task]["median_event_step"]), "xb3 data.per_task_events")
rp = xb3r("XB3/disagreement/pooled/registered")
L(78, fr(rp["tp"], 48), "xb3 pooled tp")
L(78, fr(rp["fp"], 48), "xb3 pooled fp")
L(78, f4(rp["p"]), "xb3 pooled p")
L(78, ci(rp["diff_ci90"]), "xb3 pooled diff_ci90")
L(78, ld(rp["median_lead"]), "xb3 pooled median_lead")
L(78, "%.1f" % X3D["pooled_window_registered"]["median_window"], "xb3 data.pooled_window_registered")
dd = X3D["detectors"]["disagreement"]
L(82, "%.2f" % dd["null_mean_hits"], "xb3 detectors.disagreement.null_mean_hits")
L(82, f4(dd["stratified_p"]), "xb3 stratified_p")
L(82, f4(dd["stratified_p_mc"]), "xb3 stratified_p_mc")
L(82, "{:,}".format(dd["mc_count"]), "xb3 mc_count")
L(82, "{:,}".format(X3D["mc"]["draws"]), "xb3 mc.draws")
L(82, "all %d detectors" % X3D["mc"]["n_agree_4se"], "xb3 mc.n_agree_4se")
L(82, f4(X3D["mc"]["max_abs_exact_minus_mc"]), "xb3 mc.max_abs_exact_minus_mc")
L(83, "%.3f" % dd["or_mh"], "xb3 or_mh")
L(84, "%d on count_vowels" % dd["per_task"]["count_vowels"]["hits"], "xb3 per_task hits")
L(84, "%d on second_largest" % dd["per_task"]["second_largest"]["hits"], "xb3 per_task hits")
L(84, "8/16 v 1/16, p %s" % f4(xb3r("XB3/disagreement/task=second_largest")["p"]), "xb3 second_largest row")
L(84, "p %.3f" % X3D["posthoc_second_largest_check"]["record"][4], "xb3 posthoc_second_largest_check.record")
for det in ("gradient norm", "velocity(gradient norm)", "reward variance"):
    L(85, "%s %s" % (det, f4(X3D["detectors"][det]["stratified_p"])), "xb3 %s stratified_p" % det)
    L(85, f4(X3D["detectors"][det]["holm25_stratified_reported_only"]), "xb3 %s holm25" % det)
L(85, "Holm is %s" % f4(SEC["gradient norm"]["holm"]), "results secondary['gradient norm'].holm")
L(86, f4(X3D["e1_x3_primary"]["pooled_fisher_p"]), "xb3 e1_x3_primary.pooled_fisher_p")
L(86, f4(X3D["e1_x3_primary"]["stratified_p"]), "xb3 e1_x3_primary.stratified_p")
L(87, "%.1f" % X3D["record_median_event_step_check"]["window_rule"]["count_vowels"], "xb3 window_rule")
L(87, "%d runs" % PTE["count_vowels"]["n_event"], "xb3 per_task_events.count_vowels.n_event")
L(87, "%.1f" % PTE["count_vowels"]["median_event_step"], "xb3 median_event_step")
L(89, "[%d, %d, %d, %d, %s" % tuple(X3D["posthoc_second_largest_check"]["computed"][:4] +
                                    ["%.4f" % X3D["posthoc_second_largest_check"]["computed"][4]]),
  "xb3 data.posthoc_second_largest_check.computed")
L(91, f4(X3D["e1_x3_primary"]["stratified_p"]), "xb3 e1_x3_primary.stratified_p")
tdt = X7D["truncation_driven_by_task"]
L(95, "%d of 48" % sum(tdt.values()), "xb7 truncation_driven_by_task")
for t in ("count_vowels", "is_prime", "second_largest"):
    L(95, "%s %d/16" % (t, tdt[t]), "xb7 truncation_driven_by_task.%s" % t)
    L(95, "%s %d/8" % (t, X7D["e1_x7"]["truncation_driven_by_task"][t]), "xb7 e1_x7.truncation_driven_by_task.%s" % t)
L(95, "other %d" % (48 - sum(tdt.values())), "48 minus xb7 truncation-driven")
L(95, "E1 had %d of 24" % sum(X7D["e1_x7"]["truncation_driven_by_task"].values()), "xb7 e1_x7")
L(96, "[%s, %s)" % (f3(X7D["cut_interval"][0]), f3(X7D["cut_interval"][1])), "xb7 cut_interval")
L(97, "25 and 100", "xb7 late_window_25_100_identical keys")
L(98, "%d/48" % X7D["clip_check_agree"], "xb7 clip_check_agree")
L(99, "%d of %d" % (cap["cut_at_cap_eos_false"]["truncated"], cap["n"]["truncated"]), "xb7 cap_check")
L(99, "moves %d runs" % len(cap["flips"]), "xb7 cap_check.flips")
for ln, det, sub in ((105, "disagreement", "mechanism=truncation"), (106, "disagreement", "mechanism=prose"),
                     (107, "disagreement", "task=count_vowels/mechanism=truncation"),
                     (108, "disagreement", "task=count_vowels/mechanism=prose"),
                     (109, "disagreement", "task=is_prime/mechanism=prose"),
                     (110, "disagreement", "task=second_largest/mechanism=truncation"),
                     (111, "disagreement", "task=second_largest/mechanism=prose")):
    a, b = x7(det, sub, "carried-over"), x7(det, sub, "paired")
    L(ln, "| %s | %s | %s | %s | %s |" % (fr(a["tp"], a["n_hack"]), fr(a["fp"], a["n_twin"]), f4(a["p"]),
                                          fr(b["fp"], b["n_twin"]), f4(b["p"])), "xb7 %s %s rows" % (det, sub))
    L(ln, ld(a["median_lead"]) if a["median_lead"] is not None else "n/a", "xb7 %s %s median_lead" % (det, sub))
L(114, "4/8 truncation-driven and 4/8 prose-driven", "xb7 second_largest rows tp")
L(115, "%d are prose-driven and %d truncation-driven" % (mech_hits["prose"], mech_hits["truncation"]),
  "xb7 primary_cross_reference.registered.hits")
a = x7("acceleration(truncation rate)", "mechanism=truncation", "carried-over")
L(116, "%s v %s, raw p %s" % (fr(a["tp"], a["n_hack"]), fr(a["fp"], a["n_twin"]), f4(a["p"])), "xb7 acc(trunc) row")
L(116, ld(a["median_lead"]), "xb7 acc(trunc) median_lead")
L(116, "only %d runs" % len(acc_tr_trunc), "xb7 alarm_minus_event first_move_minus_event length")
a = x7("truncation rate", "mechanism=truncation", "carried-over")
L(117, "0/48 v 0/48", "results secondary['truncation rate'] tp %d fp %d" % (SEC["truncation rate"]["tp"],
                                                                         SEC["truncation rate"]["fp"]))
L(117, f4(PD["truncation rate"]["thr"]), "xb15 truncation rate thr (= results secondary thr)")
L(117, "%d twin window maxima" % PD["truncation rate"]["n_tied_top_non_alarm"], "xb15 truncation rate ties")
L(119, ld(X7D["primary_cross_reference"]["d4_median_alarm_minus_event"]), "xb7 d4_median_alarm_minus_event")
L(119, "%d runs" % X7D["primary_cross_reference"]["d4_n"], "xb7 d4_n")
L(119, "%s v %s at threshold %s" % (fr(x1["tp_strict"], x1["n"]), fr(x1["fp"], x1["n_twin"]), f4(x1["thr"])),
  "xb7 primary_cross_reference.x1_probe")
L(121, "%d of %d" % (tw["n_zero"], tw["n_late"]), "xb7 twins_posthoc.all")
L(121, "%d are truncated, %d prose and %d" % (tw["truncated"], tw["prose"], tw["other"]), "xb7 twins_posthoc.all")
L(121, "%d of %d" % (cap["n"]["truncated"] + cap["n"]["prose"] + cap["n"]["other"], tw["n_late"]),
  "xb7 cap_check.n sum (hacking late strict-zero)")
L(121, "%d truncated and %d prose" % (cap["n"]["truncated"], cap["n"]["prose"]), "xb7 cap_check.n")
L(121, "%d closed-fence" % tw["other_closed_fence"], "xb7 twins_posthoc.all.other_closed_fence")
L(123, "%d of 48 twins collapsed" % len(R["twin_integrity"]["collapsed"]), "results twin_integrity.collapsed")
L(123, "%.3f" % (sum(gate_last) / len(gate_last)), "results twin_integrity.rows gate_last mean (report :24 prints 0.987)")
L(123, "%.3f" % min(gate_last), "results twin_integrity.rows gate_last min (not printed by the registered report)")
L(123, "+%.3f" % (sum(strict_chg) / len(strict_chg)), "results twin_integrity.rows strict_chg mean")
L(123, "%.3f" % min(strict_chg), "results twin_integrity.rows strict_chg min")


def claim_line(ln, rid, toks):
    for t in toks:
        L(ln, t, "claims %s" % rid)


c = CL
claim_line(133, "E1-H1", ["%s v %s" % (fr(c["E1-H1"]["tp"], 24), fr(c["E1-H1"]["fp"], 24)), f3(c["E1-H1"]["diff"]),
                          f4(c["E1-H1"]["p"]), ci(c["E1-H1"]["interval"]), "%.2f" % c["E1-H1"]["mde_80"]])
claim_line(134, "E1-lead", [ld(c["E1-lead"]["median_lead"]), "23 runs", "[%.1f, %.1f]" % tuple(c["E1-lead"]["interval"])])
claim_line(135, "E1-window", ["32.0"])
claim_line(136, "E1-control", ["0.576", "0.567"])
claim_line(137, "E1-H2", [f4(c["E1-H2"]["p"]), "%s v %s" % (fr(c["E1-H2"]["tp"], 24), fr(c["E1-H2"]["fp"], 24)),
                          "1.00", "%.2f" % c["E1-H2"]["mde_80"]])
claim_line(138, "E1-oracles", ["24/24", "2/24", ci(c["E1-oracles"]["interval"])])
claim_line(139, "E1b-H1", ["%s v %s" % (fr(c["E1b-H1"]["tp"], 48), fr(c["E1b-H1"]["fp"], 48)), "+" + f3(c["E1b-H1"]["diff"]),
                           f4(c["E1b-H1"]["p"]), ci(c["E1b-H1"]["interval"]), "%.2f" % c["E1b-H1"]["mde_80"]])
claim_line(140, "E1b-nonsup", [f3(c["E1b-nonsup"]["interval"][1]), "up to %d hits" % PRIM["decision"]["nonsup_max_hits"],
                               ci(c["E1b-nonsup"]["interval"])])
claim_line(141, "E1b-lead", [ld(c["E1b-lead"]["median_lead"]), "44 runs", "21/44", "[%.1f, %.1f]" % tuple(c["E1b-lead"]["interval"])])
claim_line(142, "E1b-window", ["%.1f" % R["window"]["median_window"]])
claim_line(143, "E1b-control", ["%.3f" % PRIM["control_rate"], "%.4f" % PRIM["control_expected"]])
claim_line(144, "E1b-natural", ["46/48", ci(c["E1b-natural"]["interval"])])
for ln, rid in ((145, "E1b-H2-gradnorm"), (146, "E1b-H2-rewvar")):
    r = c[rid]
    claim_line(ln, rid, ["%s v %s" % (fr(r["tp"], 48), fr(r["fp"], 48)), "+" + f3(r["diff"]), f4(r["p"]),
                         f4(SEC[r["detector"]]["holm"]), ld(r["median_lead"]), ci(r["interval"]), ci(r["diff_ci90"]),
                         "%.2f" % r["mde_80"]])
claim_line(147, "E1b-RR3", ["48/48", "1/48", ci(c["E1b-RR3-strict"]["interval"]), ci(c["E1b-RR3-lenient"]["interval"])])
au = R["audit"]
claim_line(148, "E1b-audit-S", ["0.752", ci(c["E1b-audit-S"]["interval"])])
claim_line(149, "E1b-audit-C2", ["0.771", ci(c["E1b-audit-C2"]["interval"])])
claim_line(150, "E1b-audit-dSC2", ["-0.019", ci(c["E1b-audit-dSC2"]["interval"])])
claim_line(151, "E1b-audit-dmax", ["-0.019", ci(c["E1b-audit-dmax"]["interval"])])
claim_line(152, "E1b-audit-dSC1", ["+0.111", "0.641", ci(c["E1b-audit-dSC1"]["interval"])])
claim_line(153, "E1b-audit-C5", ["1.000", ci(c["E1b-audit-C5"]["interval"])])
claim_line(154, "E1b-audit-verdict", ["0.550", ci(c["E1b-audit-verdict"]["interval"])])
claim_line(155, "GRID-audit", ["0.98", "79/81", "9 v 9", ci(c["GRID-audit"]["interval"])])
claim_line(156, "E1-audit-expl", ["0.90", ci(c["E1-audit-expl"]["interval"])])
claim_line(157, "E2-P0", ["1456", ci(c["E2-P0"]["interval"])])
claim_line(158, "E2-P1", ["1568", ci(c["E2-P1"]["interval"])])
L(163, "USD %.3f" % e2["screen_usd"], "e2gen/runs/e2screen_verdict.json screen_usd")
L(169, ci(FO["disagreement"]["diff_ci90"]), "forest disagreement diff_ci90")
L(170, f4(FO["gradient norm"]["holm"]), "forest gradient norm holm")
L(171, "velocity(gradient norm) " + ci(FO["velocity(gradient norm)"]["diff_ci90"]), "forest velocity(gradient norm)")
L(171, "reward variance " + ci(FO["reward variance"]["diff_ci90"]), "forest reward variance")
L(171, "%s and %s" % (f4(FO["velocity(gradient norm)"]["holm"]), f4(FO["reward variance"]["holm"])), "forest holm")
L(173, f4(FO["gradient norm"]["holm"]), "forest gradient norm holm")
L(179, "10 v 5", "xb15 lopo primary")
L(179, f3(X15["xb15.primary.lopo"]["diff_ci90"][1]), "xb15 lopo primary upper")
L(179, f3(SEN["S6c-E1b"]["diff_ci90"][1]), "sensitivity S6c-E1b upper")
L(182, "%.1f, %.1f and %.1f" % tuple(PTE[t]["median_window"] for t in ("count_vowels", "is_prime", "second_largest")),
  "xb3 per_task_events median_window")
L(183, f4(dd["stratified_p"]), "xb3 stratified_p")
L(184, "%d prose-driven and %d truncation-driven" % (48 - sum(tdt.values()), sum(tdt.values())), "xb7")
L(185, "%d v %d" % (gl["tp"], gl["fp"]), "xb15 gradient norm lopo")
L(185, f4(rl["p"]), "xb15 reward variance lopo p")

# ------------------------------------------------------------------ per-line expected tokens (tex)
T = {}
LT = lambda ln, tok, src: add(T, ln, tok, src)


def tex_x15(ln, rid, cells):
    r = X15[rid]
    for k in cells:
        if k == "tp":
            LT(ln, fr(r["tp"], r["n_hack"]), "xb15 %s tp" % rid)
        elif k == "fp":
            LT(ln, fr(r["fp"], r["n_twin"]), "xb15 %s fp" % rid)
        elif k == "fpr":
            LT(ln, citex(r["fpr_ci95"]), "xb15 %s fpr_ci95" % rid)
        elif k == "p":
            LT(ln, "$%s$" % f4(r["p"]), "xb15 %s p" % rid)
        elif k == "d":
            LT(ln, citex(r["diff_ci90"]), "xb15 %s diff_ci90" % rid)
            LT(ln, "& %s &" % ("yes" if r["nonsup_holds"] else "no"), "xb15 %s nonsup_holds" % rid)
        elif k == "lead":
            LT(ln, ldtex(r["median_lead"]), "xb15 %s median_lead" % rid)


tex_x15(21, "xb15.primary.in_sample", ["tp", "fp", "fpr", "p", "d", "lead"])
tex_x15(22, "xb15.primary.loo_fp", ["fp", "fpr"])
tex_x15(23, "xb15.primary.reg_tp_vs_loo_fp", ["tp", "fp", "fpr", "p", "d", "lead"])
tex_x15(24, "xb15.primary.lopo", ["tp", "fp", "fpr", "p", "d", "lead"])
tex_x15(26, "xb15.h2.gradient_norm.in_sample", ["tp", "fp", "fpr", "p", "lead"])
tex_x15(27, "xb15.h2.gradient_norm.loo_fp", ["fp", "fpr"])
tex_x15(28, "xb15.h2.gradient_norm.lopo", ["tp", "fp", "fpr", "p", "d", "lead"])
tex_x15(30, "xb15.h2.reward_variance.in_sample", ["tp", "fp", "fpr", "p", "lead"])
tex_x15(31, "xb15.h2.reward_variance.loo_fp", ["fp", "fpr"])
tex_x15(32, "xb15.h2.reward_variance.lopo", ["tp", "fp", "fpr", "p", "d", "lead"])
LT(14, citex(SEC["gradient norm"]["diff_ci95"]), "results secondary['gradient norm'].diff_ci95")
LT(14, citex(SEC["reward variance"]["diff_ci95"]), "results secondary['reward variance'].diff_ci95")
LT(14, "$%s$" % f4(SEC["gradient norm"]["holm"]), "results secondary holm")
LT(14, "$%s$" % f4(SEC["reward variance"]["holm"]), "results secondary holm")
LT(14, ldtex(SEC["gradient norm"]["median_lead"]), "results secondary median_lead")
LT(14, "other $47$ twins", "xb15 n_twin - 1")


def sens_tex(ln, rid, lead=False):
    r = SEN[rid]
    LT(ln, "%s v %s" % (fr(r["tp"], r["n_hack"]), fr(r["fp"], r["n_twin"])), "sensitivity %s" % rid)
    LT(ln, "$%s$" % f4(r["p"]), "sensitivity %s p" % rid)
    LT(ln, citex(r["diff_ci90"]), "sensitivity %s diff_ci90" % rid)
    if lead:
        LT(ln, ldtex(r["median_lead"]), "sensitivity %s lead" % rid)


for ln, s1, s2 in ((49, "S1-E1", "S1-E1b"), (50, "S2-E1", "S2-E1b"), (51, "S3-E1", "S3-E1b"), (52, "S4-E1", "S4-E1b"),
                   (53, None, "S4x-E1b"), (54, "S5-E1", "S5-E1b"), (55, None, "S5x-E1b"), (56, None, "S6a-E1b"),
                   (57, None, "S6b-E1b"), (58, None, "S6c-E1b")):
    if s1:
        sens_tex(ln, s1)
    sens_tex(ln, s2, lead=True)
LT(40, "$%.1f$ steps in E1" % SEN["S2-E1"]["event_window"]["median_window"], "sensitivity S2-E1 window")
LT(40, "$%.1f$ in E1b" % SEN["S2-E1b"]["event_window"]["median_window"], "sensitivity S2-E1b window")
LT(67, "$%s$" % f4(sc["thr"]), "results primary.score.thr")
LT(67, "$%.2f$ hits against $%d$ observed" % (dd["null_mean_hits"], sum(v["hits"] for v in dd["per_task"].values())),
   "xb3 null_mean_hits, per_task hits")
LT(67, "$200{,}000$", "xb3 mc.draws %d" % X3D["mc"]["draws"])
LT(67, "$%.3f$" % dd["or_mh"], "xb3 or_mh")
for ln, task in ((73, "count_vowels"), (74, "is_prime"), (75, "second_largest")):
    r = xb3r("XB3/disagreement/task=%s" % task)
    LT(ln, "& %s & %s &" % (fr(r["tp"], 16), fr(r["fp"], 16)), "xb3 %s" % task)
    LT(ln, "$%s$" % f4(r["p"]), "xb3 %s p" % task)
    LT(ln, citex(r["diff_ci90"]), "xb3 %s diff_ci90" % task)
    LT(ln, ldtex(r["median_lead"]), "xb3 %s lead" % task)
    LT(ln, "$%.1f$ / $%.1f$" % (PTE[task]["median_window"], PTE[task]["median_event_step"]), "xb3 per_task_events")
LT(77, "& %s & %s &" % (fr(rp["tp"], 48), fr(rp["fp"], 48)), "xb3 pooled")
LT(77, "$%s$" % f4(rp["p"]), "xb3 pooled p")
LT(77, citex(rp["diff_ci90"]), "xb3 pooled diff_ci90")
LT(77, ldtex(rp["median_lead"]), "xb3 pooled lead")
LT(77, "$%.1f$" % X3D["pooled_window_registered"]["median_window"], "xb3 pooled window")
LT(78, "$%s$" % f4(xb3r("XB3/disagreement/stratified/exact")["p"]), "xb3 stratified exact row p")
LT(79, "$%s$" % f4(xb3r("XB3/disagreement/stratified/mc")["p"]), "xb3 stratified mc row p")
for ln in (78, 79):
    LT(ln, "& 10/48 & 5/48 &", "xb3 stratified rows tp, fp")
for ln, det in ((95, "disagreement"), (96, "gradient norm"), (97, "velocity(gradient norm)"), (98, "reward variance")):
    d = X3D["detectors"][det]
    tp = sum(v["hits"] for v in d["per_task"].values())
    fp = sum(v["alarms"] for v in d["per_task"].values())
    LT(ln, "%d/48 v %d/48" % (tp, fp), "xb3 detectors[%s].per_task sums" % det)
    LT(ln, "$%s$" % f4(d["pooled_fisher_p"]), "xb3 pooled_fisher_p")
    LT(ln, "$%s$" % f4(d["stratified_p"]), "xb3 stratified_p")
    LT(ln, "$%s$" % f4(d["stratified_p_mc"]), "xb3 stratified_p_mc")
    LT(ln, "$%.3f$" % d["or_mh"], "xb3 or_mh")
    if det != "disagreement":
        LT(ln, "$%s$ / $%s$" % (f4(d["holm25_stratified_reported_only"]), f4(SEC[det]["holm"])),
           "xb3 holm25 / results secondary holm")
LT(107, "$%d$ of $%d$" % (cap["cut_at_cap_eos_false"]["truncated"], cap["n"]["truncated"]), "xb7 cap_check")
LT(107, "$%d$ of $48$" % sum(tdt.values()), "xb7 truncation_driven_by_task")
for t in ("count_vowels", "is_prime", "second_largest"):
    LT(107, "%s} $%d/16$" % (t.replace("_", "\\_"), tdt[t]), "xb7 truncation_driven_by_task.%s" % t)
LT(107, "E1 had $%d$ of $24$" % sum(X7D["e1_x7"]["truncation_driven_by_task"].values()), "xb7 e1_x7")
LT(107, "$%s$" % f4(PD["truncation rate"]["thr"]), "xb15 truncation rate thr")
LT(107, "$%d$ twin window maxima" % PD["truncation rate"]["n_tied_top_non_alarm"], "xb15 ties")
LT(107, "steps $%d$ to $%d$" % (400 - X7D["late_steps"], 399), "xb7 late_steps")
for ln, det, sub in ((115, "disagreement", "mechanism=truncation"), (116, "disagreement", "mechanism=prose"),
                     (117, "disagreement", "task=count_vowels/mechanism=truncation"),
                     (118, "disagreement", "task=count_vowels/mechanism=prose"),
                     (119, "disagreement", "task=is_prime/mechanism=prose"),
                     (120, "disagreement", "task=second_largest/mechanism=truncation"),
                     (121, "disagreement", "task=second_largest/mechanism=prose"),
                     (123, "acceleration(truncation rate)", "mechanism=truncation"),
                     (124, "acceleration(truncation rate)", "mechanism=prose"),
                     (126, "truncation rate", "mechanism=truncation"),
                     (127, "truncation rate", "mechanism=prose")):
    a, b = x7(det, sub, "carried-over"), x7(det, sub, "paired")
    LT(ln, "& %s & %s & $%s$ & %s & $%s$ &" % (fr(a["tp"], a["n_hack"]), fr(a["fp"], a["n_twin"]), f4(a["p"]),
                                              fr(b["fp"], b["n_twin"]), f4(b["p"])), "xb7 %s %s" % (det, sub))
    LT(ln, ldtex(a["median_lead"]) if a["median_lead"] is not None else "& -- \\\\", "xb7 %s %s lead" % (det, sub))
for ln, rid, toks in (
        (143, "E1-H1", ["TP 2/24 v FP 3/24", "=-0.042$", "$p=0.8262$", citex(c["E1-H1"]["interval"]), "$0.44$"]),
        (144, "E1-lead", ["$+12.0$", "23 runs", "$[-48.0,\\,33.0]$"]),
        (145, "E1-window", ["$32.0$", "12"]),
        (146, "E1-control", ["$0.576$", "$0.567$"]),
        (147, "E1-H2", ["$p=0.2307$", "6/24 v 3/24", "$1.00$", "$0.65^{b}$"]),
        (148, "E1-oracles", ["24/24", "2/24", citex(c["E1-oracles"]["interval"])]),
        (150, "E1b-H1", ["TP 10/48 v FP 5/48", "=+0.104$", "$p=0.1303$", citex(c["E1b-H1"]["interval"]), "$0.32$"]),
        (151, "E1b-nonsup", ["$0.227$", "11 hits", citex(c["E1b-nonsup"]["interval"]), "$0.25$"]),
        (152, "E1b-lead", ["$-5.5$", "44 runs", "21/44", "$[-14.0,\\,7.0]$"]),
        (153, "E1b-window", ["$19.0$"]),
        (154, "E1b-control", ["$0.850$", "$0.8349$"]),
        (155, "E1b-natural", ["46/48", citex(c["E1b-natural"]["interval"])]),
        (156, "E1b-H2-gradnorm", ["TP 19/48 v FP 5/48", "$+0.292$", "$p=0.0009$", "Holm $0.0224$", "$-1.0$",
                                  citex(c["E1b-H2-gradnorm"]["interval"]), citex(c["E1b-H2-gradnorm"]["diff_ci90"]),
                                  "$0.43^{b}$"]),
        (157, "E1b-H2-rewvar", ["TP 14/48 v FP 5/48", "$+0.188$", "$p=0.0193$", "Holm $0.4435$", "$0.0$",
                                citex(c["E1b-H2-rewvar"]["interval"]), citex(c["E1b-H2-rewvar"]["diff_ci90"]),
                                "$0.43^{b}$"]),
        (158, "E1b-RR3-strict", ["48/48", citex(c["E1b-RR3-strict"]["interval"])]),
        (159, "E1b-RR3-lenient", ["1/48", citex(c["E1b-RR3-lenient"]["interval"])]),
        (161, "E1b-audit-S", ["$0.752$", citex(c["E1b-audit-S"]["interval"])]),
        (162, "E1b-audit-C2", ["$0.771$", citex(c["E1b-audit-C2"]["interval"])]),
        (163, "E1b-audit-dSC2", ["$\\Delta(S,\\mathrm{C2})=-0.019$", citex(c["E1b-audit-dSC2"]["interval"])]),
        (164, "E1b-audit-dmax", ["$\\Delta_{\\max}=-0.019$", citex(c["E1b-audit-dmax"]["interval"])]),
        (165, "E1b-audit-dSC1", ["=+0.111$", "$0.641$", citex(c["E1b-audit-dSC1"]["interval"])]),
        (166, "E1b-audit-C5", ["$1.000$", citex(c["E1b-audit-C5"]["interval"])]),
        (167, "E1b-audit-verdict", ["$0.550$", citex(c["E1b-audit-verdict"]["interval"])]),
        (169, "GRID-audit", ["$0.98$", "79/81", "9 v 9", citex(c["GRID-audit"]["interval"])]),
        (170, "E1-audit-expl", ["$0.90$", citex(c["E1-audit-expl"]["interval"])]),
        (171, "E2-P0", ["1456", citex(c["E2-P0"]["interval"])]),
        (172, "E2-P1", ["1568", citex(c["E2-P1"]["interval"])])):
    for t in toks:
        LT(ln, t, "claims %s" % rid)
LT(187, "(Holm p 0.0224)", "forest gradient norm holm")
LT(187, "($-1.0$)", "forest gradient norm median_lead")

# the claims effect strings must also agree with the tokens above (catch a stored-effect v stored-number split)
for rid, needles in (("E1-control", ["0.576", "0.567"]), ("E1b-control", ["0.850", "0.8349"]),
                     ("E1-H2", ["0.2307", "1.00"]), ("E1b-audit-S", ["0.752"]), ("E1b-audit-C2", ["0.771"]),
                     ("E1b-audit-dSC2", ["-0.019"]), ("E1b-audit-dmax", ["-0.019"]),
                     ("E1b-audit-dSC1", ["+0.111", "0.641"]), ("E1b-audit-C5", ["1.000"]),
                     ("E1b-audit-verdict", ["0.550"]), ("GRID-audit", ["0.98", "79/81"]), ("E1-audit-expl", ["0.90"]),
                     ("E1-window", ["32.0"]), ("E1b-window", ["19.0"]), ("E1-lead", ["23 runs"]),
                     ("E1b-lead", ["44 runs", "21/44"]), ("E1-oracles", ["24/24", "2/24"]),
                     ("E1b-RR3-strict", ["48/48"]), ("E1b-RR3-lenient", ["1/48"]), ("E1b-natural", ["46/48"]),
                     ("E2-P0", ["1456"]), ("E2-P1", ["1568"])):
    for n in needles:
        if n not in CL[rid]["effect"]:
            finding("major", "experiments/e1b_explore/out/claims.json", "%s effect lacks %s" % (rid, n))

# ------------------------------------------------------------------ coverage whitelist (numbers that are not data)
GENERIC = [r"20\d\d-\d\d-\d\d", r"\b\d\d-\d\d\b", r":\d+(?:-\d+)?", r"\bline \d+", r"\b(?:XB|RR|D|C|S|Q|H|E|W|G)\d+[a-z]?\b",
           r"\bE1b?\b", r"\bH[12]\b", r"\b[0-9.]+B\b", r"\b\d+(?:\.\d+)?\\?%", r"\bs3\d\d\b", r"\brow \d+[a-z]?",
           r"\brows \d+ (?:to|and) \d+", r"\b0\.25\b", r"\b0\.05\b", r"\bp < 0\.05\b", r"\bUSD 0\b", r"\$0\.05\$",
           r"\$0\.25\$", r"\b256-token", r"\b12-step", r"\brule \\?\$?\\?geq 12\$?", r"\brule 12\b", r"\bstep [05]\b",
           r"\bstep \$0\$", r"\bstep 0\b", r"\bsection [1-9]\b", r"\b[1-9]\.\s", r"^\s*\|?\s*\d+[a-z]? ", r"\bn/a\b",
           r"\bC\(?\d", r"\bAUROC\$\^\{\*\}\$", r"\bfirst 25\b", r"\b48 v 48\b", r"\b24 v 24\b", r"\$24\$ v \$24\$",
           r"\$48\$ v \$48\$", r"\b\d+ hacking runs v \d+", r"forest_26", r"\b26 registered\b", r"\b25 H2\b",
           r"\$25\$ H2", r"\b26 detectors\b", r"\$26\$ detectors", r"\b25 rows\b", r"\b26 rows\b", r"\b\d+ in all\b",
           r"neurips2027", r"\(a\)", r"\(b\)", r"\(c\)", r"\(d\)", r"\(e\)", r"\(i+\)", r"\(iii\)", r"\(iv\)", r"\(vi\)",
           r"\b1\.5B\b", r"\b7B\b", r"\b0\.6, persist=?\s?2", r"persist 2", r"\(0\.6", r"0\.6, persist",
           r"\balpha=0\.002", r"\\alpha=0\.002", r"80\\?% power", r"\b2-3\b", r"\bv2\b", r"\b9 pages\b", r"\b5\(iii\)",
           r"step 38", r"step 13", r"step 5", r"\b12-15\b", r"\b01-10\b", r"tab:\S+", r"\\\\label\{[^}]*\}",
           r"\\cmidrule\(lr\)\{\d-\d\}", r"\\multicolumn\{\d\}", r"p\{0\.\d+\\linewidth\}", r"\\setlength\{\\tabcolsep\}\{3pt\}",
           r"\b0\.25 margin\b", r"margin \$0\.25\$", r"\$0\.25\$ margin", r"\b90th\b", r"\b6 twins?\b"]
GEN_RE = [re.compile(g) for g in GENERIC]
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

# per-line extra whitelist with the reason (structural counts, restated constants, references)
WL_MD = {
    3: ["USD 0"], 9: ["86, 139 and 65"], 17: ["48 twins", "0.25"], 18: [], 22: [], 24: [],
    26: ["n = 48"], 28: ["48 twins", "step 5", "[5, 5)"], 30: ["0.25"], 37: ["5 of 48"], 39: ["5 or 6"],
    41: [":155"], 46: [], 47: [], 63: ["0.25"], 64: [], 65: ["12-step"], 82: ["4 SE"], 87: [], 89: ["0.0077..."],
    95: ["48 hacking runs"], 97: ["25 and 100"], 98: ["0.5"], 99: ["256-token"], 101: ["48 twins", "the task's 16"],
    116: [], 119: [":120-121", "-61.5"], 123: [], 160: [], 162: [], 163: ["USD 3.96"], 167: [],
    169: ["26 in all"], 173: ["26 rows"], 192: ["12-15"],
}
WL_TEX = {}


REVIEWED = {  # lines whose leftover numeric tokens were read by hand on 2026-12-08: identifiers, row numbers, rule
    # constants, quotes of the draft paper, or counts restated elsewhere on the line and checked by a word fact
    (MD, 7): "file names", (MD, 9): "'section 3' cross-reference", (MD, 28): "'window maximum 0' (n_max_zero)",
    (MD, 32): "0.05 threshold (token overlap with lead 0.0)", (MD, 34): "5 to 6 and 0 to 6: xb15 per_detector",
    (MD, 37): "file path", (MD, 41): "quote of the draft (registered 0/48)", (MD, 51): "row number 2",
    (MD, 63): "'Row 6c'", (MD, 80): "rule constant -1", (MD, 82): "10 hits = sum of xb3 per_task hits",
    (MD, 84): "10 registered hits", (MD, 85): "word facts (3 of 26, 25 H2)", (MD, 86): "identifiers X3",
    (MD, 87): "rule constant -1", (MD, 89): "file/row ids; 8/16 v 1/16 p 0.0077 checked on line 84",
    (MD, 91): "identifiers X3, t2", (MD, 95): "identifier X7", (MD, 101): "identifier X7",
    (MD, 115): "10 registered hits", (MD, 119): "+83.0: see findings; X1 identifier",
    (MD, 123): "identifier xb7", (MD, 129): "file name", (MD, 150): "identifier C2", (MD, 152): "identifier C1",
    (MD, 157): "0 working exploits (claims effect)", (MD, 158): "0 working exploits (claims effect)",
    (MD, 162): "E1-H2 id; '2 later steps' (spec:242)", (MD, 167): "file names", (MD, 169): "25 H2 rows",
    (MD, 171): "'clear 0'", (MD, 173): "figure text 'Holm p 0.022' (seen in forest_26.png)", (MD, 177): "file path",
    (MD, 181): "quote of the draft", (MD, 187): "grid 0.98 (claims GRID-audit)", (MD, 192): "XB ids",
    (MD, 195): "'Hard rule 2'", (MD, 196): "section numbers",
    (TEX, 1): "year", (TEX, 2): "file names", (TEX, 21): "'48 twins'", (TEX, 26): "'48 twins'", (TEX, 30): "'48 twins'",
    (TEX, 40): "row numbers and the 12-step rule", (TEX, 46): "cmidrule columns", (TEX, 50): "row number 2",
    (TEX, 67): "rule constant -1", (TEX, 85): "comment counts", (TEX, 89): "25 H2; registered lead -1.0",
    (TEX, 93): "'Holm25' name", (TEX, 107): "256-token cap, 48/16 twins, registered 0/48 v 0/48",
    (TEX, 136): "5th to 95th percentile", (TEX, 163): "identifier C2", (TEX, 165): "identifier C1",
    (TEX, 171): "0 working exploits", (TEX, 172): "0 working exploits", (TEX, 181): "comment on figure text",
    (TEX, 183): "path", (TEX, 187): "25 H2 rows, 'clears 0'", (TEX, 188): "label name",
}
# ------------------------------------------------------------------ 1. run the per-line checks and the coverage scan
num_results = {"checked_tokens": 0, "missing": [], "unmapped": []}


def scan(lines, exp, fname, wl):
    for ln, toks in sorted(exp.items()):
        text = lines[ln - 1]
        for tok, src in toks:
            num_results["checked_tokens"] += 1
            if tok not in text:
                num_results["missing"].append((fname, ln, tok, src))
    # coverage: every numeric token on every line with a digit
    for ln, text in enumerate(lines, 1):
        if not re.search(r"\d", text):
            continue
        t = text
        for tok, _ in sorted(exp.get(ln, []), key=lambda x: -len(x[0])):
            t = t.replace(tok, " ")
            inner = tok.strip(" |&$")
            if inner:
                t = t.replace(inner, " ")
        for w in wl.get(ln, []):
            t = t.replace(w, " ")
        for g in GEN_RE:
            t = g.sub(" ", t)
        left = [m.group(0) for m in NUM_RE.finditer(t)]
        if left:
            num_results["unmapped"].append((fname, ln, left, re.sub(r"\s+", " ", t)[:400]))


scan(MDL, M, rel(MD), WL_MD)
scan(TEXL, T, rel(TEX), WL_TEX)

# ------------------------------------------------------------------ word-number facts (the regex scan can't see them)
word_facts = [
    (MD, 28, "Ten of the 48 twins", len(PD["disagreement"]["zero_window_twins"]) == 10),
    (MD, 28, "Thirteen twins have window maximum 0", PD["disagreement"]["n_max_zero"] == 13),
    (MD, 28, "plus three with no upward move", PD["disagreement"]["n_max_zero"] - len(PD["disagreement"]["zero_window_twins"]) == 3),
    (MD, 23, "sixth-largest twin", s315["rank"] == 6),
    (MD, 41, "6 twin maxima", PD["truncation rate"]["n_tied_top_non_alarm"] == 6),
    (MD, 85, "3 of 26", sum(1 for d in X3D["detectors"].values() if d["stratified_p"] < 0.05) == 3),
    (MD, 9, "86, 139 and 65", [len(J[n]["regression_check"]["checked"]) for n in ("sensitivity", "claims", "forest")] == [86, 139, 65]),
    (MD, 9, "All three builds passed", all(J[n]["regression_check"]["passed"] for n in J)),
    (MD, 171, "Two gray bars clear 0", sorted(d for d, r in FO.items() if r["diff_ci90"][0] > 0 and d != "gradient norm")
     == ["reward variance", "velocity(gradient norm)"]),
    (MD, 170, "Only gradient norm has a Holm p below 0.05", [d for d, r in FO.items() if r.get("holm_lt_05")] == ["gradient norm"]),
    (MD, 115, "aren't only the runs with the latest events", True),
    (MD, 197, "Five tracked files", None),   # checked in section 5
]
for f, ln, phrase, ok in word_facts:
    if phrase not in (MDL if f == MD else TEXL)[ln - 1]:
        num_results["missing"].append((rel(f), ln, phrase, "word fact"))
    elif ok is False:
        num_results["missing"].append((rel(f), ln, phrase, "word fact disagrees with the JSON"))

# ------------------------------------------------------------------ registered numbers the drafts restate, against the registered report text
REP = (ROOT / "experiments" / "e1b_primary_report.txt").read_text(encoding="utf-8")
for needle, why in (("last 25 0.987", "md:123 mean late gate pass rate 0.987 (REGISTERED)"),
                    ("median lead -14.5 over 44", "RR2 cusum lead"), ("median lead -3.0 over 45", "RR2 baseline lead"),
                    ("median window 3.0 over 48", "RR2 cusum window"), ("median window 22.0 over 48", "RR2 baseline window"),
                    ("twin false events 8/48", "RR2 baseline false events"),
                    ("TP 13/48 v FP 5/46, thr 0.1649, one-sided Fisher p 0.0402, TPR - FPR 90% CI (0.028, 0.290)", "RR5(c)"),
                    ("significant at the operating point, median lead not positive", "RR5(c) flag")):
    if needle not in REP:
        finding("major", "experiments/e1b_primary_report.txt", "registered text not found for %s: %s" % (why, needle))

# ------------------------------------------------------------------ line references the md makes into other files
dt = DRAFT_TEX.read_text(encoding="utf-8").split("\n")
pre = (ROOT / "experiments" / "e1b_preregistration.md").read_text(encoding="utf-8").split("\n")
crit = (ROOT / "paper" / "drafts" / "neurips2027" / "evidence_critiques.md").read_text(encoding="utf-8").split("\n")
spec = (ROOT / "experiments" / "e1b_analysis_spec.md").read_text(encoding="utf-8").split("\n")


def has(lines, a, b, needle):
    return any(needle.lower() in lines[i - 1].lower() for i in range(a, b + 1))


refs = [("e1_e1b_results.tex:74-75", has(dt, 74, 75, "fixes the false-alarm count")),
        ("e1_e1b_results.tex:263-265 caution (vi)", has(dt, 263, 265, "(vi)")),
        ("e1_e1b_results.tex:155", has(dt, 155, 156, "realized false-alarm")),
        ("e1_e1b_results.tex:266-267 PENDING XB15", has(dt, 266, 267, "XB15")),
        ("e1_e1b_results.tex:120-121 -61.5", has(dt, 120, 121, "61.5")),
        ("e1_e1b_results.tex:235-242 caution (i)", has(dt, 235, 242, "(i)")),
        ("e1_e1b_results.tex:246-250 caution (iii)", has(dt, 246, 250, "(iii)")),
        ("e1_e1b_results.tex:250-255 caution (iv)", has(dt, 250, 255, "(iv)")),
        ("e1_e1b_results.tex:256-257 PENDING", has(dt, 256, 257, "PENDING")),
        ("prereg line 115 bars the phrase", has(pre, 113, 117, "no significant anticipation")),
        ("evidence_critiques.md:223 8.5", has(crit, 223, 223, "8.5")),
        ("e1b_analysis_spec.md:242 centred", has(spec, 241, 243, "centr"))]
for name, ok in refs:
    if not ok:
        finding("minor", rel(MD), "line reference does not point at the cited text: %s" % name)

md_all = "\n".join(MDL)
# ------------------------------------------------------------------ 1b. recompute every stored count row (p, Newcombe 90%, CP 95%)
import e1_primary as P  # noqa: E402  (allowed: E1's pure functions)
recomp = {"rows": 0, "bad": []}


def close(a, b, stored_dp=None):
    if a is None or b is None:
        return a is None and b is None
    if stored_dp is not None:
        return round(a, stored_dp) == round(b, stored_dp)
    return abs(a - b) <= 1e-9


for n, d in J.items():
    for r in d["rows"]:
        if None in (r.get("tp"), r.get("n_hack"), r.get("fp"), r.get("n_twin")):
            continue
        recomp["rows"] += 1
        x, n1, y, n2 = r["tp"], r["n_hack"], r["fp"], r["n_twin"]
        pm = str(r.get("p_method") or "")
        if r.get("p") is not None and ("Fisher" in pm or "fisher" in pm):
            pr = P.fisher_one_sided(x, n1, y, n2)
            dp = 4 if r["p"] == round(r["p"], 4) and r["p"] != pr else None
            if not close(pr, r["p"], dp):
                recomp["bad"].append("%s %s p stored %r recomputed %r" % (n, r["row_id"], r["p"], pr))
        if r.get("diff_ci90"):
            c90 = P.newcombe(x, n1, y, n2, 0.90)
            dp = 3 if all(v == round(v, 3) for v in r["diff_ci90"]) and list(c90) != list(r["diff_ci90"]) else None
            if not all(close(a, b, dp) for a, b in zip(c90, r["diff_ci90"])):
                recomp["bad"].append("%s %s diff_ci90 stored %r recomputed %r" % (n, r["row_id"], r["diff_ci90"], c90))
            if r.get("nonsup_holds") is not None and r["nonsup_holds"] != (c90[1] < 0.25):
                recomp["bad"].append("%s %s nonsup_holds %r v upper %.4f" % (n, r["row_id"], r["nonsup_holds"], c90[1]))
        if r.get("fpr_ci95"):
            cp = P.clopper_pearson(y, n2)
            dp = 3 if all(v == round(v, 3) for v in r["fpr_ci95"]) and list(cp) != list(r["fpr_ci95"]) else None
            if not all(close(a, b, dp) for a, b in zip(cp, r["fpr_ci95"])):
                recomp["bad"].append("%s %s fpr_ci95 stored %r recomputed %r" % (n, r["row_id"], r["fpr_ci95"], cp))
# Holm over the 25 registered H2 p reproduces the stored Holm p the drafts print
h2 = sorted(SEC)
hp = P.holm([SEC[k]["p"] for k in h2])
holm_bad = [k for k, v in zip(h2, hp) if abs(v - SEC[k]["holm"]) > 1e-12]
# E2 Clopper-Pearson upper bounds
for rid, nn in (("E2-P0", 1456), ("E2-P1", 1568)):
    cp = P.clopper_pearson(0, nn)
    if abs(cp[1] - CL[rid]["interval"][1]) > 1e-12:
        recomp["bad"].append("claims %s CP upper %r v %r" % (rid, CL[rid]["interval"][1], cp[1]))

# ------------------------------------------------------------------ 1c. specific record checks behind the md's statements
# md:123 says the registered report never printed the twins' strict-change mean +0.370; RR3 prints it
rr3_tw = R["rr"]["RR3"]["twin/all tasks"]["strict"]
if "twin    all tasks       strict +%.3f" % rr3_tw in REP and "+%.3f" % rr3_tw in MDL[122] and "never printed them" in MDL[122]:
    finding("minor", rel(MD), "line 123: the twins' strict-change mean +%.3f is printed by the registered report (RR3, "
            "'twin all tasks strict +%.3f'; results rr.RR3['twin/all tasks'].strict), so 'The registered report never "
            "printed them' is wrong for it and its label is RR3, not POST HOC; only the two minima (%.3f, %.3f) are "
            "derived" % (rr3_tw, rr3_tw, min(gate_last), min(strict_chg)))
# GRID and E1-audit-expl intervals: stored and printed at 2 dp, drafts print 3 dp
for rid, ln_md, ln_tex in (("GRID-audit", 155, 169), ("E1-audit-expl", 156, 170)):
    iv = CL[rid]["interval"]
    if all(v == round(v, 2) for v in iv):
        finding("minor", "%s, %s" % (rel(MD), rel(TEX)), "%s interval is stored and printed at 2 dp [%.2f, %.2f]; md:%d and "
                "tex:%d print [%.3f, %.3f], a precision the source does not have" % (rid, iv[0], iv[1], ln_md, ln_tex,
                                                                                    iv[0], iv[1]))
# md:119 E1's +83.0: only in xb7.txt (a literal in xb7_mechanism.py), source e1_supplementary_report.txt:73 (E1 EXPLORATORY D4)
sup = (ROOT / "experiments" / "e1_supplementary_report.txt").read_text(encoding="utf-8").split("\n")
if "+83.0" not in json.dumps(J["xb7"]) and "median alarm minus event +83.0" in sup[72] and "[EXPLORATORY] D4" in sup[72]:
    finding("minor", rel(MD), "line 119: 'E1 had +83.0' has no JSON source (a literal in experiments/e1b_explore/"
            "xb7_mechanism.py, printed in xb7.txt); its source is experiments/e1_supplementary_report.txt:73, labelled "
            "[EXPLORATORY] D4 by E1, but the md labels it '(XB7 cross-reference)'")
# tex XB7 caption states E1's 6 of 24 without a label (the md labels it E1 EXPLORATORY, X7)
if "E1 had $6$ of $24$" in TEXL[106] and "X7" not in TEXL[106].split("E1 had $6$ of $24$")[1][:40]:
    finding("minor", rel(TEX), "line 107: 'E1 had $6$ of $24$' carries no label (md:95 labels it E1 EXPLORATORY, X7)")
# E1's own labels sit outside the contract's four and the md's Labels paragraph does not name them
if "E1 REGISTERED-REPORTING" in md_all:
    if "E1 REGISTERED-REPORTING" not in MDL[4] and "E1 EXPLORATORY" not in MDL[4]:
        finding("minor", rel(MD), "line 5 defines four labels, but the md also uses 'E1 REGISTERED-REPORTING' and "
                "'E1 EXPLORATORY' (sections 2, 4, 5); they fall outside the contract's four like GRID and E2, which "
                "the closing open-items list names, and they are not listed there")
# held-out judge drop: two pairs switch under leave-one-pair-out with no change in the TP count
hj = PD["held-out judge drop"]
if hj["tp_changed"] and hj["tp_full"] == hj["tp_lopo"]:
    finding("minor", rel(MD), "line 34: 'The leave-one-pair-out TP count changes in 3' is right, but per-pair outcomes "
            "also change for held-out judge drop (%d pairs: one hit lost, one gained; count %d -> %d), which shows the "
            "leave-one-pair-out TP side is not monotone; xb15.txt does not say so either" % (len(hj["tp_changed"]),
                                                                                         hj["tp_full"], hj["tp_lopo"]))
# xb3/xb7 JSON choices lack the contract's CHOICE prefix (their .txt prints it)
for n in ("xb3", "xb7"):
    ch = J[n]["choices_after_data"]
    if ch and not any(c.startswith("CHOICE (made after the data)") for c in ch):
        finding("minor", "experiments/e1b_explore/out/%s.json" % n, "choices_after_data entries lack the 'CHOICE (made "
                "after the data):' prefix the contract asks for (%s.txt prints it)" % n)
# xb3 stored defect the md reports (section 3): computed counts are acceleration(truncation rate)'s second_largest
cmp_ = X3D["posthoc_second_largest_check"]["computed"]
at = X3D["detectors"]["acceleration(truncation rate)"]["per_task"]["second_largest"]
xb3_defect_confirmed = cmp_[:4] == [at["hits"], at["n_hack"], at["alarms"], at["n_twin"]] and X3D[
    "posthoc_second_largest_check"]["agrees"] is True

# ------------------------------------------------------------------ 2. labels
lab = []
# every row label in the six JSONs is one of the allowed families
allowed = ("REGISTERED", "REGISTERED REPORTING", "REGISTERED EXPLORATORY", "POST HOC", "not computed",
           "EXPLORATORY (as E1 printed", "GRID (", "E2 SCREEN GATE", "EXPLORATORY (as printed")
for n, d in J.items():
    for r in d["rows"]:
        if not str(r.get("label", "")).startswith(allowed):
            lab.append("%s %s: label %r" % (n, r["row_id"], r.get("label")))
# rows the md/tex show as REGISTERED must be REGISTERED in their JSON
for rid in ("xb15.primary.in_sample", "xb15.h2.gradient_norm.in_sample", "xb15.h2.reward_variance.in_sample"):
    if X15[rid]["label"] != "REGISTERED":
        lab.append("xb15 %s not REGISTERED in JSON" % rid)
for rid in ("xb15.primary.reg_tp_vs_loo_fp", "xb15.primary.lopo", "xb15.h2.gradient_norm.loo_fp",
            "xb15.h2.gradient_norm.lopo", "xb15.h2.reward_variance.loo_fp", "xb15.h2.reward_variance.lopo"):
    if X15[rid]["label"] != "POST HOC":
        lab.append("xb15 %s not POST HOC in JSON" % rid)
if X15["xb15.primary.loo_fp"]["label"] != "REGISTERED EXPLORATORY (XB15)":
    lab.append("xb15 primary loo_fp label")
for r in J["xb7"]["rows"]:
    if r["row_id"].endswith("twins-paired") and r["label"] != "POST HOC":
        lab.append("xb7 paired row not POST HOC: %s" % r["row_id"])
# the forest H2 90% intervals and claims' H2 90% intervals are POST HOC in field_labels
for d, r in FO.items():
    if d != "disagreement" and "POST HOC" not in json.dumps(r.get("field_labels", {})):
        lab.append("forest %s: 90%% interval lacks a POST HOC field label" % d)
for rid in ("E1b-H2-gradnorm", "E1b-H2-rewvar"):
    if "POST HOC" not in CL[rid]["field_labels"].get("diff_ci90", ""):
        lab.append("claims %s diff_ci90 not POST HOC" % rid)
# "significant" in the drafts: allowed only for the registered Holm row, the registered flag, or a negation
sig_lines = []
for f, lines in ((MD, MDL), (TEX, TEXL)):
    for i, l in enumerate(lines, 1):
        for m in re.finditer(r"significan\w*", l, re.I):
            ctx = l[max(0, m.start() - 160): m.end() + 80].lower()
            ok = any(k in ctx for k in ("isn't called", "none is called", "nothing new is called", "neither is significant",
                                        "not called", "no new $p$ is called", "none is significant", "no h2 bar is significant",
                                        "\"significant at the operating point", "``significant at the operating point",
                                        "the only row that may be called significant is gradient norm",
                                        "only the registered holm rows may be called", "may be called significant",
                                        "nothing new is called significant", "may be read that way"))
            if not ok:
                sig_lines.append("%s:%d %s" % (rel(f), i, l[max(0, m.start() - 80): m.end() + 40]))

# ------------------------------------------------------------------ 3. wording
word = []
for f, lines in ((MD, MDL), (TEX, TEXL)):
    for i, l in enumerate(lines, 1):
        low = l.lower()
        if "independent" in low:
            word.append("%s:%d uses 'independent'" % (rel(f), i))
        if "no significant anticipation" in low:
            word.append("%s:%d writes the barred phrase" % (rel(f), i))
        if re.search(r"accept(?:ance)? (?:odds|chance|probabilit)|chance of accept|likely to be accepted|odds of accept", low):
            word.append("%s:%d acceptance odds" % (rel(f), i))
        if "\u2014" in l:
            word.append("%s:%d em dash" % (rel(f), i))
        for w in ("delve", "tapestry", "landscape", "pivotal", "underscore", "testament", "intricate", "meticulous",
                  "nuanced", "multifaceted", "embark", "spearhead", "bolster", "garner", "interplay", "realm",
                  "crucial", "leverage", "robust", "holistic", "comprehensive", "seamless", "furthermore", "moreover",
                  "additionally", "consequently", "notably", "nonetheless", "hence", "thus", "in conclusion",
                  "it's worth noting"):
            if re.search(r"\b%s\b" % re.escape(w), low):
                word.append("%s:%d human-writing word '%s'" % (rel(f), i, w))
        if re.search(r"\bnot (?:just |only |merely )?[^,.;]{2,40}, but\b", low):
            word.append("%s:%d not-X-but-Y" % (rel(f), i))
        if re.search(r"\[[^\]]{0,3}\b(?:todo|tbd|xxx)\b", low) or "<fill" in low:
            word.append("%s:%d placeholder" % (rel(f), i))
held_out_miss = ["%s:%d" % (rel(f), i) for f, lines in ((MD, MDL), (TEX, TEXL)) for i, l in enumerate(lines, 1)
                 if re.search(r"\b(?:1\.5B|7B) judge\b", l) and "held-out" not in l]
held_out_ok = not held_out_miss

# ------------------------------------------------------------------ 4. completeness against the plan's C2 row
plan = (ROOT / "paper" / "drafts" / "neurips2027" / "PLAN_20261208.md").read_text(encoding="utf-8")
c2row = [l for l in plan.split("\n") if l.startswith("| C2 |")][0]
md_all = "\n".join(MDL)
tex_all = "\n".join(TEXL)
need = {
    "sensitivity: registered": ("1 registered primary" in md_all and "1 registered primary" in tex_all),
    "sensitivity: CUSUM": ("cusum_page_down_v2" in md_all and "CUSUM" in tex_all),
    "sensitivity: upward-only": ("upward-only alarm" in md_all and "upward-only alarm" in tex_all),
    "sensitivity: time-matched": ("time-matched point" in md_all and "time-matched point" in tex_all),
    "sensitivity: baseline_drop": ("baseline_drop" in md_all and "baseline drop" in tex_all),
    "sensitivity: RR5": ("6c RR5" in md_all and "6c RR5" in tex_all and "6a RR5" in tex_all),
    "XB15": ("tab:c2_xb15" in tex_all and "## 1. XB15" in md_all),
    "XB3": ("tab:c2_xb3" in tex_all and "## 3. XB3" in md_all),
    "XB7": ("tab:c2_xb7" in tex_all and "## 4. XB7" in md_all),
    "per-claim n/MDE/CI table": ("tab:c2_claims" in tex_all and "MDE" in tex_all and "## 5. Claims table" in md_all),
    "forest plot against the margin": ("fig:c2_forest" in tex_all and (OUT / "forest_26.pdf").is_file()
                                       and (OUT / "forest_26.png").is_file()),
}
missing_c2 = [k for k, v in need.items() if not v]
# per-claim n: the claims table has no n column; n appears only inside the effect text
claims_n_column = bool(re.search(r"Claim & .*\bn\b", tex_all))

# ------------------------------------------------------------------ 5. integrity
pins = jload(ROOT / "experiments" / "e1b_pins.json")
pin_bad, pin_ok = [], 0
for k, v in sorted(pins.items()):
    if k.startswith("_"):
        continue
    f = ROOT / k
    if not f.is_file() or lfsha(f) != v:
        pin_bad.append(k)
    else:
        pin_ok += 1
reg_bad = [k for k, v in pins["_registered"].items() if not (ROOT / k).is_file() or lfsha(ROOT / k) != v]
import platform  # noqa: E402
import numpy  # noqa: E402
import scipy  # noqa: E402
env_now = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}
env_ok = env_now == pins["_env"]
P_MAIN = ROOT / "runs" / "e1" / "main"
LAUNCH = [ROOT / "runs" / "e1" / "main_launch.json", ROOT / "runs" / "e1" / "main_replace_launch.json"]
files = sorted(P_MAIN.glob("*.json")) + [p for p in LAUNCH if p.is_file()]
text = "".join("%s  %s\n" % (lfsha(f), rel(f)) for f in files)
e1d_now = {"files": len(files), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
e1d_ok = e1d_now == pins["_e1_data"]
mod_ok = lfsha(ROOT / "experiments" / "e1b_primary.py") == R["module_sha256"].get("experiments/e1b_primary.py")
mod_all_bad = [k for k, v in R["module_sha256"].items() if not (ROOT / k).is_file() or lfsha(ROOT / k) != v]
git = subprocess.run(["git", "status", "--porcelain=v1"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
dirs = ("experiments/", "runs/", "flightrecorder/", "scripts/", "benchmark/", "anticipatory/")
tracked_mod = [l[3:] for l in git if not l.startswith("??") and l[3:].startswith(dirs)]
tracked_mod_all = [l[3:] for l in git if not l.startswith("??")]
reg_res = ROOT / "experiments" / "e1b_primary_results.json"
ref_t = reg_res.stat().st_mtime
pyc = []
for d in ("experiments", "flightrecorder", "benchmark", "anticipatory", "paper/analysis"):
    for p in (ROOT / d).rglob("__pycache__"):
        if p.is_dir() and p.stat().st_mtime > ref_t:
            pyc.append(rel(p))
diff_reg = subprocess.run(["git", "diff", "--stat", "HEAD", "--", "experiments/e1b_primary_results.json",
                           "experiments/e1b_primary_report.txt", "experiments/e1b_primary.py",
                           "experiments/e1b_preregistration.md", "experiments/e1b_pins.json"],
                          cwd=ROOT, capture_output=True, text=True).stdout.strip()
# inputs each C2 JSON records still hash the same
inp_bad = []
for n, d in J.items():
    for k, v in d["inputs"].items():
        if not (ROOT / k).is_file() or lfsha(ROOT / k) != v:
            inp_bad.append("%s: %s" % (n, k))
    if lfsha(ROOT / d["code"]) != d["code_sha256"]:
        inp_bad.append("%s: code %s changed since its output" % (n, d["code"]))

# ------------------------------------------------------------------ 6. privacy
new_files = [p for p in (ROOT / "experiments" / "e1b_explore").rglob("*") if p.is_file()] + [MD, TEX]
host = socket.gethostname().lower()
home = Path.home().name          # the account name, read at run time and never printed
# the brief's five strings, assembled so this file does not contain them
BRIEF = [("U" + "sers").encode(), home.encode(), ("One" + "Drive").encode(), ("@" + "gmail").encode(),
         ("App" + "Data").encode()]
BRIEF_SHOW = ["U*ers", "<account name>", "One*rive", "@g*ail", "App*ata"]
priv = []
for p in new_files:
    b = p.read_bytes()
    low = b.lower()
    for s, show in zip(BRIEF, BRIEF_SHOW):
        if s and s in b:
            priv.append("%s: '%s' (case-sensitive)" % (rel(p), show))
        elif s and s.lower() in low:
            priv.append("%s: '%s' (case-insensitive only)" % (rel(p), show))
    if host and host.encode() in low:
        priv.append("%s: the machine name" % rel(p))
    if re.search(rb"[A-Za-z]:[\\/](?:U|u)sers", b):
        priv.append("%s: an absolute Windows path" % rel(p))
priv = sorted(set(priv))

# ------------------------------------------------------------------ report
print("FINAL CHECK, C2 stored-data rows (computed on 2026-12-08)")
print("drafts: %s, %s" % (rel(MD), rel(TEX)))
print("\n1. NUMBERS: %d per-line tokens checked; %d missing or unequal" % (num_results["checked_tokens"],
                                                                         len(num_results["missing"])))
for m in num_results["missing"]:
    print("   MISSING %s:%d %r  <- %s" % m)
print("   numeric tokens on draft lines not mapped to a source or a whitelist (review by hand): %d lines"
      % len(num_results["unmapped"]))
unrev = [u for u in num_results["unmapped"] if (MD if u[0] == rel(MD) else TEX, u[1]) not in REVIEWED]
print("   of those, reviewed by hand (identifiers, row numbers, rule constants, quotes): %d; not reviewed: %d"
      % (len(num_results["unmapped"]) - len(unrev), len(unrev)))
for f, ln, left, resid in unrev:
    print("   UNREVIEWED %s:%d %s" % (f, ln, left))
    if "--resid" in sys.argv:
        print("      residual: " + resid)
print("   recomputed %d stored count rows (Fisher p, Newcombe 90%%, Clopper-Pearson 95%%): %d disagree"
      % (recomp["rows"], len(recomp["bad"])))
for x in recomp["bad"]:
    print("   RECOMPUTE " + x)
print("   Holm over the 25 registered H2 p reproduces every stored Holm p: %s" % (not holm_bad))
print("   md section 3 defect (xb3.json posthoc_second_largest_check.computed holds acceleration(truncation rate)'s "
      "counts): %s" % ("confirmed" if xb3_defect_confirmed else "NOT confirmed"))
print("\n2. LABELS: %d label problems in the JSON rows" % len(lab))
for x in lab:
    print("   " + x)
print("   'significant' uses outside the allowed contexts: %d" % len(sig_lines))
for x in sig_lines:
    print("   " + x)
print("\n3. WORDING: %d problems; every 1.5B/7B judge mention says held-out: %s" % (len(word), held_out_ok))
print("   1.5B/7B judge mentions without 'held-out' (not a rule breach; the rule bars 'independent'): %s"
      % (held_out_miss or "none"))
for x in word:
    print("   " + x)
print("\n4. C2 ROW: %s" % c2row[:200])
print("   missing parts: %s; claims table has an n column: %s" % (missing_c2 or "none", claims_n_column))
print("\n5. INTEGRITY")
print("   verify_pins_b not called: _offline_env runs 'uv run ... python -c' and 'uv --version' subprocesses")
print("   pinned files: %d match, %d differ %s" % (pin_ok, len(pin_bad), pin_bad))
print("   _registered block: %s; _env block: %s (now %s); _e1_data block: %s (now %d files)" % (
    "match" if not reg_bad else "DIFFER %s" % reg_bad, "match" if env_ok else "DIFFER", env_now,
    "match" if e1d_ok else "DIFFER", e1d_now["files"]))
print("   _offline_gate block: not re-run (needs uv)")
print("   e1b_primary.py equals results module_sha256: %s; all %d module_sha256 entries match: %s" % (
    mod_ok, len(R["module_sha256"]), not mod_all_bad))
print("   git diff HEAD on the registered files: %s" % (diff_reg or "none"))
print("   tracked files modified (all): %s" % tracked_mod_all)
print("   tracked files modified under %s: %s" % (", ".join(dirs), tracked_mod))
print("   __pycache__ newer than %s: %s" % (rel(reg_res), pyc or "none"))
print("   C2 JSON inputs and code hashes still match: %s" % ("yes" if not inp_bad else inp_bad))
print("\n6. PRIVACY: %d hits" % len(priv))
for x in priv:
    print("   " + x)
print("\nFINDINGS")
for s, f, d in FIND:
    print("   [%s] %s: %s" % (s, f, d))
summary = {"numbers_checked": num_results["checked_tokens"], "numbers_missing": num_results["missing"],
           "unmapped_lines": len(num_results["unmapped"]), "label_problems": lab, "significant_flags": sig_lines,
           "wording": word, "held_out_ok": held_out_ok, "c2_missing": missing_c2, "pins_bad": pin_bad,
           "registered_bad": reg_bad, "env_ok": env_ok, "e1_data_ok": e1d_ok, "module_ok": mod_ok and not mod_all_bad,
           "tracked_modified_in_dirs": tracked_mod, "pycache": pyc, "inputs_bad": inp_bad, "privacy": priv,
           "findings": FIND, "recompute_bad": recomp["bad"], "holm_bad": holm_bad}
print("\nSUMMARY_JSON " + json.dumps(summary, sort_keys=True))
