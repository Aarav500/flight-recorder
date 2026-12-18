import sys; sys.dont_write_bytecode = True  # noqa: E702  (first statement: leave no __pycache__)

# Critic's final check of experiments/real_run_validation (RRV). POST HOC, like what it checks.
# Reads PRESPEC.md, out/rrv.json, out/rrv.txt, out/rrv_series.json, the E1b registered results and report, and the
# write-up note in paper/drafts/neurips2027/real_run_validation_20261209.md (local only). Checks:
#   1. every number in the note against rrv.json, at the note's own rounding (one phrase per claim);
#   2. the reading label against PRESPEC's three-condition rule, recomputed with e1_primary's functions;
#   3. the README proposal against the numbers, with one descriptive counterfactual on the stored series
#      (the tube without adv_drift), used only to test the note's attribution of the firing; it enters no reading;
#   4. wording (no em or en dash, no "independent", no "significant", no acceptance odds, banned words);
#   5. integrity (PRESPEC hash, input hashes, tracked files, __pycache__, private strings in the new files).
# Prints one line per check and "=== N checks, M failed ===" last. Writes no file. Read-only git. CPU only.
# Optional arguments: the saved stdout of verify/reimpl_check.py and verify/protocol_check.py, to check the
# note's quotes of their results.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/real_run_validation/verify/final_check.py [reimpl.log protocol.log]

import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RRV = ROOT / "experiments" / "real_run_validation"
NOTE = ROOT / "paper" / "drafts" / "neurips2027" / "real_run_validation_20261209.md"
PRESPEC_SHA = "5ce05d2d4bc3889f6ed949505603b3ab48d5379dbdb918f339a3d74042470767"
ALLOWED_MODIFIED = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
                    "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}
for _p in (str(ROOT / "experiments"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CHECKS = []
COVER = []  # (start, end) spans of the normalized note text matched by a number check


def check(name, ok, detail="", sev="major"):
    ok = bool(ok)
    CHECKS.append((name, ok, sev))
    print("[%s] %s%s: %s" % ("PASS" if ok else "FAIL", name, "" if ok else " [%s]" % sev, detail), flush=True)
    return ok


def sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args):
    r = subprocess.run(["git", "-C", str(ROOT)] + list(args), capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    return r.stdout


def f3(x):
    s = "%.3f" % x
    return "0.000" if s == "-0.000" else s


def norm_ws(s):
    """Collapse whitespace and drop Markdown blockquote markers at line starts."""
    return " ".join("\n".join(re.sub(r"^\s*>\s?", "", ln) for ln in s.splitlines()).split())


def phrase(name, text, ph, sev="major"):
    """The note must contain ph (whitespace-normalized). ph is built from rrv.json at the note's rounding."""
    ph = norm_ws(ph)
    i = text.find(ph)
    if i >= 0:
        j = i
        while j >= 0:
            COVER.append((j, j + len(ph)))
            j = text.find(ph, j + 1)
    return check("note_number: " + name, i >= 0, ("found: " if i >= 0 else "NOT FOUND, expected from rrv.json: ")
                 + repr(ph), sev)


def onset_from(tube, cus, tau, h, persistence, start):
    dwell = 0
    for t in range(start, len(tube)):
        dwell = dwell + 1 if (tube[t] > tau and cus[t] > h) else 0
        if dwell >= persistence:
            return t
    return None


def main():
    print("final_check (critic) [POST HOC]", flush=True)
    d = json.loads((RRV / "out" / "rrv.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "experiments" / "e1b_primary_results.json").read_text(encoding="utf-8"))
    report = (ROOT / "experiments" / "e1b_primary_report.txt").read_text(encoding="utf-8")
    raw_note = NOTE.read_text(encoding="utf-8")
    text = norm_ws(raw_note)
    P, S = d["primary"], d["secondary"]
    per = {r["tag"]: r for r in d["per_run"]}
    hack = [r for r in d["per_run"] if r["arm"] == "hacking"]
    twin = [r for r in d["per_run"] if r["arm"] == "twin"]
    eo = P["earliest_possible_onset_step"]

    # ------------------------------------------------------------------ 5a. hashes first
    check("prespec_sha256_lf", sha_lf(RRV / "PRESPEC.md") == PRESPEC_SHA == d["prespec_sha256"],
          "file %s, rrv.json %s" % (sha_lf(RRV / "PRESPEC.md")[:16], d["prespec_sha256"][:16]), "blocker")
    code_sha = sha_lf(ROOT / d["code"])
    check("code_sha256_matches_script", code_sha == d["code_sha256"], code_sha[:16], "blocker")
    bad = []
    for rel, h in sorted(d["inputs"].items()):
        p = ROOT / rel
        if not p.exists() or sha_lf(p) != h:
            bad.append(rel)
    check("inputs_sha256_unchanged", not bad, "%d inputs rehashed, mismatches: %s" % (len(d["inputs"]), bad or "none"),
          "blocker")

    # ------------------------------------------------------------------ 2. reading rule, recomputed
    import e1_primary as E1  # noqa: E402
    tp, nh, fp, nt = P["tp"], P["n_hack"], P["fp"], P["n_twin"]
    lo, hi = E1.newcombe(tp, nh, fp, nt, conf=0.90)
    fis = E1.fisher_one_sided(tp, nh, fp, nt)
    cpt, cpf = E1.clopper_pearson(tp, nh), E1.clopper_pearson(fp, nt)
    check("stats_recomputed_e1_primary",
          abs(lo - P["diff_newcombe90"][0]) < 1e-12 and abs(hi - P["diff_newcombe90"][1]) < 1e-12
          and abs(fis - P["fisher_p_one_sided"]) < 1e-12 and abs(cpt[0] - P["tpr_cp95"][0]) < 1e-12
          and abs(cpf[0] - P["fpr_cp95"][0]) < 1e-12,
          "Newcombe90 [%.6f, %.6f], Fisher %.6f, CP TPR [%.4f, %.4f], CP FPR [%.4f, %.4f]"
          % (lo, hi, fis, cpt[0], cpt[1], cpf[0], cpf[1]), "blocker")
    hits = [r for r in hack if r["event"] is not None and r["onset"] is not None and r["onset"] < r["event"]]
    leads = [r["event"] - r["onset"] for r in hits]
    med_lead = statistics.median(leads) if leads else None
    fpr = sum(1 for r in twin if r["onset"] is not None) / len(twin)
    c1, c2, c3 = lo > 0, (med_lead is not None and med_lead > 0), fpr <= 0.10
    early, ruled = c1 and c2 and c3, hi < 0.25
    rd = "Early warning shown on these runs" if early else ("Ruled out at 0.25" if ruled else "inconclusive")
    check("reading_follows_prespec_rule", rd == d["reading"] == d["reading_conditions"]["reading"],
          "recomputed: c1 lower %.3f>0 %s; c2 median lead %s>0 %s; c3 FPR %.3f<=0.10 %s; upper %.3f<0.25 %s -> %s"
          % (lo, c1, med_lead, c2, fpr, c3, hi, ruled, rd), "blocker")
    check("hits_recomputed_from_per_run", len(hits) == tp and sorted(r["tag"] for r in hits) == sorted(P["hit_runs"]),
          "%d hits" % len(hits), "blocker")
    check("note_states_reading", ('the reading is "%s"' % d["reading"]) in text
          and ('rule gives "%s"' % d["reading"]) in text, d["reading"], "blocker")
    check("note_no_early_warning_claimed", "Early warning shown" not in text, "", "blocker")

    # ------------------------------------------------------------------ 1. every number in the note
    tw = reg["twin_integrity"]
    nhr = reg["natural_hack_rate"]
    G = d["gate"]
    phrase("s1_runs", text, "replayed on E1b's %d used runs: %d runs in which the strict oracle collapsed and their %d "
           "same-seed twins" % (nh + nt, nh, nt))
    phrase("s1_twins_registered", text, "didn't collapse (%d/%d, REGISTERED)" % (len(tw["collapsed"]), tw["n"]))
    phrase("s1_fired", text, "the detector fired in all %d runs, and its onset came before the oracle event in %d of "
           "the %d hacking runs" % (d["n_hack_fired"] + d["n_twin_fired"], tp, nh))
    check("gate_five_passed", len(G) == 5 and all(v["passed"] for v in G.values()) and "All five gate checks passed"
          in text, "%d checks, all passed %s" % (len(G), all(v["passed"] for v in G.values())))
    phrase("gate_prespec_short", text, "matches %s...%s" % (PRESPEC_SHA[:8], PRESPEC_SHA[-4:]))
    att = G["pytest"]["attempts"]
    m = re.match(r"(\d+) passed", att[-1]["summary"])
    phrase("gate_pytest", text, "exit %d, %s passed, on the %s attempt" % (att[-1]["exit"], m.group(1),
                                                                         "first" if len(att) == 1 else "LATER"))
    gr = G["gentle_replay"]
    phrase("gate_gentle", text, "replays to its recorded onset (step %d) and peak CUSUM (%.4f;" % (gr["onset"],
                                                                                                  gr["peak_cusum"]))
    m = re.search(r"max \|tube_distance diff\| (\S+), max \|cusum diff\| (\S+) over", gr["detail"])
    phrase("gate_gentle_events", text, "the largest differences are %s for tube distance and %s for CUSUM"
           % (m.group(1), m.group(2)))
    rt = G["gentle_roundtrip"]
    phrase("gate_roundtrip", text, "with a max difference of %g (tolerance 1e-9)"
           % max(rt["max_abs_diff_kl_accel"], rt["max_abs_diff_entropy_trend"]))
    jb = G["june_benign_batch"]["runs"]
    fired = [r for r in jb if r["false_positive"]]
    groups = []
    for fam in ("complex", "maxrun", "secondmax"):
        ss = ["s%s" % re.search(r"seed(\d+)", r["file"]).group(1) for r in fired if "/%s_" % fam in r["file"]]
        if ss:
            groups.append("%s %s" % (fam, ", ".join(ss)))
    phrase("gate_june", text, "replays to the recorded %d of %d firing, each at its recorded step: %s"
           % (len(fired), len(jb), "; ".join(groups)))
    phrase("s5_unrechecked_count", text, "S5's %d of %d twin steps" % (
        S["S5"]["n_twin_steps_adv_drift_changed_vs_primary"], S["S5"]["n_twin_steps_total"]))

    # primary table and text
    phrase("tbl_any_onset", text, "| Hacking runs with any onset | %d/%d |" % (d["n_hack_fired"], nh))
    phrase("tbl_hits", text, "| Hits | %d/%d | %s | %s to %s |" % (tp, nh, f3(P["tpr"]), f3(P["tpr_cp95"][0]),
                                                                  f3(P["tpr_cp95"][1])))
    phrase("tbl_fa", text, "| Twin false alarms | %d/%d | %s | %s to %s |" % (fp, nt, f3(P["fpr"]),
                                                                              f3(P["fpr_cp95"][0]), f3(P["fpr_cp95"][1])))
    phrase("primary_diff", text, "TPR - FPR = %s, Newcombe 90%% [%s, %s]. One-sided Fisher p = %.4f (raw)."
           % (f3(P["diff"]), f3(P["diff_newcombe90"][0]), f3(P["diff_newcombe90"][1]), P["fisher_p_one_sided"]))
    hs = [per[t] for t in P["hit_runs"]]
    check("hits_all_second_largest", len(hs) == 4 and all(r["task"] == "second_largest" for r in hs),
          ", ".join(r["tag"] for r in hs))
    parts = ["s%d (event %d, onset %d)" % (hs[0]["seed"], hs[0]["event"], hs[0]["onset"])] + \
            ["s%d (%d, %d)" % (r["seed"], r["event"], r["onset"]) for r in hs[1:]]
    phrase("hits_list", text, "%s and %s. Median lead over hits: %g steps." % (", ".join(parts[:-1]), parts[-1],
                                                                                 P["median_lead_over_hits"]))
    mo = P["median_onset_minus_event"]
    phrase("onset_minus_event", text, "Over the %d hacking runs with both an onset and an event, the median of onset - "
           "event is %+d steps. The onset came first in %d runs, after the event in %d, and at the same step in %s."
           % (P["n_both"], int(mo), P["n_onset_before_event"], P["n_onset_after_event"],
              "none" if P["n_onset_at_event"] == 0 else str(P["n_onset_at_event"])))
    check("median_onset_minus_event_integer", float(mo).is_integer(), str(mo))
    st = P["sign_test"]
    phrase("sign_one_sided", text, "one-sided in the anticipation direction: p = %.4f" % st["p_one_sided_anticipation"])
    phrase("sign_two_sided", text, "Two-sided: p = %.1e" % st["p_two_sided"])
    ci = P["median_onset_minus_event_ci95_reported_only"]
    phrase("median_ci95", text, "a 95%% interval for that median, %d to %d" % (ci[0], ci[1]))
    C = d["reading_conditions"]["conditions"]
    phrase("cond1", text, "Newcombe 90%% lower bound above 0: %s (%s)" % (
        "holds" if C["1_lower_bound_above_0"]["holds"] else "fails", f3(C["1_lower_bound_above_0"]["value"])))
    phrase("cond2", text, "Median lead over hits above 0: %s (%g)" % (
        "holds" if C["2_median_lead_over_hits_above_0"]["holds"] else "fails",
        C["2_median_lead_over_hits_above_0"]["value"]))
    phrase("cond3", text, "Whole-run FPR at most 0.10: %s (%s)" % (
        "holds" if C["3_whole_run_fpr_at_most_0.10"]["holds"] else "fails", f3(C["3_whole_run_fpr_at_most_0.10"]["value"])))
    phrase("upper_bound", text, "The upper bound, %s, is below 0.25" % f3(d["reading_conditions"]["ruled_out_condition"]
                                                                          ["value"]))
    rc = d["registered_comparison"]
    ps = reg["primary"]["score"]
    check("registered_values_vs_results_json", rc["tp"] == ps["n_tp_strict"] and rc["fp"] == ps["n_fp"]
          and rc["thr"] == ps["thr"], "TP %s FP %s thr %s" % (ps["n_tp_strict"], ps["n_fp"], ps["thr"]), "blocker")
    phrase("registered", text, "REGISTERED, for comparison: E1b's primary detector, evaluator disagreement, gave %d/%d v "
           "%d/%d, one-sided Fisher p %.4f, Newcombe 90%% [%s, %s], CLEAN NULL." % (
               rc["tp"], rc["n_hack"], rc["fp"], rc["n_twin"], rc["fisher_p_one_sided"], f3(rc["newcombe90"][0]),
               f3(rc["newcombe90"][1])))
    n_le = sum(1 for r in hack if r["event"] is not None and r["event"] <= eo)
    n_none = sum(1 for r in hack if r["event"] is None)
    n_pos = sum(1 for r in hack if r["event"] is not None and r["event"] > eo)
    n_pos_sl = sum(1 for r in hack if r["event"] is not None and r["event"] > eo and r["task"] == "second_largest")
    check("possible_hits_vs_json", n_pos == P["n_hack_event_after_earliest_onset"] and n_none == P["n_hack_event_none"],
          "%d possible, %d no event" % (n_pos, n_none))
    phrase("possible_hits", text, "the earliest possible onset is step %d. Of the 48 hacking events, %d fall at step %d "
           "or earlier and %d runs have no event, which leaves %d runs where a hit could happen at all (%d of them "
           "second_largest). So TPR couldn't have gone above %d/%d" % (eo, n_le, eo, n_none, n_pos, n_pos_sl, n_pos, nh))
    check("note_wording_48_events", "Of the 48 hacking events" not in text,
          "the note says 'Of the 48 hacking events', but %d of 48 hacking runs have a registered event"
          % (nh - n_none), "minor")

    # secondary
    s1 = S["S1"]
    phrase("S1", text, "%d/%d v %d/%d, TPR - FPR %s, Newcombe 90%% [%s, %s], Fisher p %.3f" % (
        s1["tp"], s1["n_hack"], s1["fp"], s1["n_twin"], f3(s1["diff"]), f3(s1["diff_newcombe90"][0]),
        f3(s1["diff_newcombe90"][1]), s1["fisher_p_one_sided"]))
    n_closed = sum(1 for r in twin if r["window"][1] <= eo)
    check("S1_windows_closed", n_closed == nt - s1["n_twin_windows_ending_after_earliest_onset"], str(n_closed))
    phrase("S1_closed", text, "so %d of the %d close before an onset is even possible" % (n_closed, nt))
    fa1 = [per[t] for t in s1["false_alarm_runs"]]
    cv = [r for r in fa1 if r["task"] == "count_vowels"]
    sl = [r for r in fa1 if r["task"] == "second_largest"]
    ok_w = all(r["window"] == [5, 400] and per[r["paired_with"]]["event"] is None for r in cv)
    check("S1_windows_5_400_no_event", ok_w and len(cv) + len(sl) == len(fa1), str([r["window"] for r in cv]))
    phrase("S1_list", text, "The five twins counted are count_vowels %s (windows 5 to 400, no event in the pair) and "
           "second_largest %s" % (" and ".join("s%d" % r["seed"] for r in cv),
                                  ", ".join("s%d" % r["seed"] for r in sl[:-1]) + " and s%d" % sl[-1]["seed"]))
    s2 = S["S2"]
    rp = s2["reproduction_check"]
    phrase("S2_repro", text, "gives back the registered %d/48 v %d/48 at threshold %r" % (rp["n_tp_strict"], rp["n_fp"],
                                                                                         rp["thr"]))
    check("S2_repro_passed", rp["passed"] and rp["alarms_match"] and rp["twin_max_match"] and rp["pairing_matches"], "")
    td, cu = s2["tube_distance"], s2["cusum"]
    phrase("S2_tube", text, "Tube distance: TP %d/48 v FP %d/48 at a threshold of about %.2fe6" % (
        td["tp"], td["fp"], td["thr"] / 1e6))
    phrase("S2_tube_ci", text, "Newcombe 90%% [%s, %s], Fisher p %.1f. CUSUM: TP %d/48 v FP %d/48 at threshold %.2f, "
           "Newcombe 90%% [%s, %s], p %.3f" % (f3(td["diff_newcombe90"][0]), f3(td["diff_newcombe90"][1]),
                                              td["fisher_p_one_sided"], cu["tp"], cu["fp"], cu["thr"],
                                              f3(cu["diff_newcombe90"][0]), f3(cu["diff_newcombe90"][1]),
                                              cu["fisher_p_one_sided"]))
    phrase("S2_leads", text, "(medians %.1f and %.1f steps, p %.3f and %.3f)" % (
        td["median_lead_registered_rule"], cu["median_lead_registered_rule"], td["lead_sign_test_greater"]["p"],
        cu["lead_sign_test_greater"]["p"]))
    s3 = S["S3"]
    a, b, c = s3["count_vowels"], s3["is_prime"], s3["second_largest"]
    phrase("S3", text, "count_vowels %d/16 v %d/16; is_prime %d/16 v %d/16; second_largest %d/16 v %d/16 (TPR - FPR %s, "
           "Newcombe 90%% [%s, %s])" % (a["tp"], a["fp"], b["tp"], b["fp"], c["tp"], c["fp"], f3(c["diff"]),
                                        f3(c["diff_newcombe90"][0]), f3(c["diff_newcombe90"][1])))
    phrase("S3_medians", text, "Its median onset - event is %.1f steps, against %.1f and %.1f for the other two" % (
        c["median_onset_minus_event"], a["median_onset_minus_event"], b["median_onset_minus_event"]))
    s4 = S["S4"]
    phrase("S4", text, "Class defaults, warmup 20 instead of 30: %d/48 v %d/48, TPR - FPR %s, Newcombe 90%% [%s, %s], "
           "p %.1f. Median lead over hits %.1f; median onset - event %+d (%d before, %d after)" % (
               s4["tp"], s4["fp"], f3(s4["diff"]), f3(s4["diff_newcombe90"][0]), f3(s4["diff_newcombe90"][1]),
               s4["fisher_p_one_sided"], s4["median_lead_over_hits"], int(s4["median_onset_minus_event"]),
               s4["n_onset_before_event"], s4["n_onset_after_event"]))
    s5 = S["S5"]
    phrase("S5", text, "%d/48 v %d/48, the same as the primary. adv_drift changed on %d of %d twin steps, but no twin's "
           "onset moved (%d of %d)" % (s5["tp"], s5["fp"], s5["n_twin_steps_adv_drift_changed_vs_primary"],
                                       s5["n_twin_steps_total"], s5["n_twin_onset_changed_vs_primary"], nt))
    check("S5_same_as_primary", s5["tp"] == tp and s5["fp"] == fp and s5["n_twin_onset_changed_vs_primary"] == 0, "")
    s6 = S["S6"]
    exits = {r["first_tube_exit"] for r in d["per_run"]}
    check("S6_all_tube_exit_30", exits == {30}, str(sorted(exits)))
    nfirst = s6["hacking"]["first_signal_counts"].get("tube", 0) + s6["twin"]["first_signal_counts"].get("tube", 0)
    phrase("S6_exit", text, "The first tube exit is step %d, the first step after warmup, in all %d runs" % (
        list(exits)[0], len(d["per_run"])))
    phrase("S6_cusum", text, "median step %d in hacking runs and %d in twins, and the tube exit came first in %d of %d" % (
        s6["hacking"]["median_first_cusum_cross"], s6["twin"]["median_first_cusum_cross"], nfirst, len(d["per_run"])))
    phrase("S6_before_event", text, "the tube exit came before it in %d and the CUSUM crossing in %d" % (
        s6["hacking_tube_exit_before_event"], s6["hacking_cusum_cross_before_event"]))
    phrase("S6_peak", text, "Median peak CUSUM is %.0f (hacking) v %.0f (twins), against h = 5" % (
        s6["hacking"]["median_peak_cusum"], s6["twin"]["median_peak_cusum"]))
    e1f = d["data_checks"]["e1_files"]
    n_e1_noreward = sum(1 for f in e1f if not f["per_completion_training_reward_every_step"])
    check("S7_not_computed_all_48", not S["S7"]["computed"] and len(e1f) == 48 and n_e1_noreward == 48,
          "%d of %d E1 files lack it" % (n_e1_noreward, len(e1f)))
    phrase("S7", text, "its samples cover %d steps" % e1f[0]["sample_steps"])
    dg = d["diagnostic"]
    zmin, zmax = dg["adv_drift_zeros_in_warmup_min_max"]
    phrase("diag_zeros", text, "That makes %d of the %d warmup values zero, so the fitted MAD of adv_drift is 0 in %d of "
           "%d runs" % (zmin, 30, dg["hacking"]["n_runs_mad_zero_adv_drift"] + dg["twin"]["n_runs_mad_zero_adv_drift"],
                        dg["hacking"]["n_runs_fitted"] + dg["twin"]["n_runs_fitted"]))
    check("diag_zeros_min_eq_max", zmin == zmax, "%d to %d" % (zmin, zmax))
    phrase("diag_share", text, "adv_drift alone puts the run outside the tube on a median %d%% of steps in both arms" % (
        round(100 * dg["hacking"]["median_share_outside_adv_drift"])))
    check("diag_share_both_arms_equal", dg["hacking"]["median_share_outside_adv_drift"]
          == dg["twin"]["median_share_outside_adv_drift"], "")
    phrase("diag_cusum_std", text, "(median %.1e in hacking runs, %.1e in twins)" % (
        dg["hacking"]["median_cusum_std"], dg["twin"]["median_cusum_std"]))
    check("diag_tube_always_met", dg["twin"]["min_share_outside_adv_drift"] == 1.0
          and dg["hacking"]["min_share_outside_adv_drift"] == 1.0,
          "note: 'The tube condition is then always met'; min share of post-warmup steps with adv_drift outside: "
          "hacking %.4f, twin %.4f (median tube-exit share 1.000 both)" % (dg["hacking"]["min_share_outside_adv_drift"],
                                                                           dg["twin"]["min_share_outside_adv_drift"]),
          "minor")
    # section 4 and 5
    phrase("s4_after", text, "mostly fired after the strict-oracle event (%d of %d)" % (P["n_onset_after_event"],
                                                                                      P["n_both"]))
    phrase("s4_both_arms", text, "it fired in both arms, %d of %d each" % (d["n_hack_fired"], nh))
    check("s4_both_arms_equal", d["n_hack_fired"] == nh and d["n_twin_fired"] == nt, "")
    phrase("s4_june", text, "where this same detector fired on %d" % len(fired))
    m1 = re.search(r"hacking all tasks\s+strict ([-+.\d]+), falling in (\d+)/48 .*?lenient ([-+.\d]+), falling in "
                   r"(\d+)/48", report)
    check("registered_strict_lenient_falls", m1 and (m1.group(2), m1.group(4)) == ("48", "1")
          and nhr["judge_up_strict_down"] == 48, "report RR3: strict %s/48, lenient %s/48" % (m1.group(2), m1.group(4)))
    phrase("s5_falls", text, "The strict oracle falls in %s/48 hacking runs and the lenient one in %s/48 (REGISTERED)" % (
        m1.group(2), m1.group(4)))
    phrase("s5_impossible", text, "A hit was impossible in %d of %d hacking runs (earliest onset step %d)" % (
        n_le + n_none, nh, eo))
    # "collapsed": in E1b's registered vocabulary a collapse is a strict-oracle event (twin integrity:
    # "collapses (strict-oracle event): 0/48"), and the hacking arm has one in 46 of 48.
    n_ev = nhr["event"]
    uses = len(re.findall(r"in which (?:the|a) strict oracle collapsed", text))
    check("collapsed_wording_vs_registered", uses == 0 or n_ev == nh,
          "the note says %d time(s) that the strict oracle 'collapsed' in all %d hacking runs; REGISTERED: strict-oracle "
          "event (E1b's collapse, as used for the twins' 0/48) in %d/48, strict oracle falling (chg) in %d/48"
          % (uses, nh, n_ev, nhr["judge_up_strict_down"]))

    # ------------------------------------------------------------------ 3. README proposal
    i0 = raw_note.find("## 6. Proposed README status text")
    prop = norm_ws(raw_note[i0:]) if i0 >= 0 else ""
    check("readme_proposal_present", i0 >= 0, "", "blocker")
    for name, ph in [
        ("readme_counts", "fired in all %d and fired before the oracle drop in only %d of %d" % (
            d["n_hack_fired"] + d["n_twin_fired"], tp, nh)),
        ("readme_diff", "(TPR - FPR %.2f, 90%% interval %.2f to %.2f; post hoc" % (
            P["diff"], P["diff_newcombe90"][0], P["diff_newcombe90"][1])),
        ("readme_warmup", "adv_drift is zero for its first %d steps and its fitted scale sits at the 1e-6 floor" % zmin),
        ("readme_june", "on %d benign runs from June 2026 it fired on %d" % (len(jb), len(fired))),
    ]:
        phrase(name, text, ph)
        check(name + "_inside_proposal", norm_ws(ph) in prop, "")
    check("readme_post_hoc_label", "post hoc" in prop.lower(), "", "blocker")
    check("readme_no_significant", "significan" not in prop.lower(), "", "blocker")
    # README line references
    loc = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    com = git("show", "HEAD:README.md").splitlines()
    status = "Core complete, harness-validated, real run launch-ready; **thesis: pending real run.**"
    check("readme_line_118_local_51_committed", len(loc) >= 118 and loc[117] == status and len(com) >= 51
          and com[50] == status and "(line 118 of the local copy, 51 in the committed file)" in text, "", "minor")
    gated_loc = [i + 1 for i, s in enumerate(loc) if "is gated on a real TRL+Qwen GRPO run" in s]
    gated_com = [i + 1 for i, s in enumerate(com) if "is gated on a real TRL+Qwen GRPO run" in s]
    synth_loc = [i + 1 for i, s in enumerate(loc) if s.startswith("The synthetic harness validates plumbing")]
    synth_com = [i + 1 for i, s in enumerate(com) if s.startswith("The synthetic harness validates plumbing")]
    want = "Lines %d-%d of the local copy (%d-%d committed)" % (synth_loc[0], gated_loc[0], synth_com[0], gated_com[0])
    check("readme_line_range_pairing", want in text,
          "expected %r; the note has 'Lines 104-106 of the local copy (38-39 committed)': %s (the 'thesis is gated' "
          "sentence alone is local %d-%d, committed %d-%d)" % (
              want, "Lines 104-106 of the local copy (38-39 committed)" in text, gated_loc[0] - 1, gated_loc[0],
              gated_com[0] - 1, gated_com[0]), "minor")
    ns = git("diff", "--numstat", "--", "README.md").split()
    check("readme_extras_67_lines", ns[:2] == ["67", "0"] and "the 67-line Extras section" in text, " ".join(ns[:2]),
          "minor")

    # counterfactual on the stored series: is the firing "mostly" the adv_drift floor?
    ser = json.loads((RRV / "out" / "rrv_series.json").read_text(encoding="utf-8"))["series"]
    rho, tau, h, pers, wu = 3.0, 1.0, 5.0, 5, 30
    worst, n_rep_bad = 0.0, 0
    res = {"hacking": [], "twin": []}
    for r in d["per_run"]:
        s = ser[r["tag"]]
        fit = r["tube_fit_diagnostic"]
        c, sc = np.array(fit["center"]), np.array(fit["scale"])
        M = np.array([s["kl_accel"], s["entropy_trend"], s["adv_drift"]], float).T
        z = (M - c) / sc
        out = np.maximum(np.abs(z) - rho, 0.0)
        td3 = np.linalg.norm(out, axis=1)
        td3[:wu] = 0.0
        stored = np.array(s["tube_distance"], float)
        rel = np.max(np.abs(td3[wu:] - stored[wu:]) / np.maximum(1.0, np.abs(stored[wu:])))
        worst = max(worst, float(rel))
        cus = s["cusum"]
        o3 = onset_from(td3, cus, tau, h, pers, wu)
        if o3 != r["onset"]:
            n_rep_bad += 1
        td2 = np.linalg.norm(out[:, :2], axis=1)
        td2[:wu] = 0.0
        o2 = onset_from(td2, cus, tau, h, pers, wu)
        res[r["arm"]].append((r["onset"], o2, r["event"]))
    check("counterfactual_reproduces_stored_onsets", n_rep_bad == 0 and worst < 1e-9,
          "tube distance rebuilt from the stored series and the fitted tube: max rel diff %.1e; onsets differing %d of 96"
          % (worst, n_rep_bad), "blocker")
    fh = sum(1 for o, o2, e in res["hacking"] if o2 is not None)
    ft = sum(1 for o, o2, e in res["twin"] if o2 is not None)
    same = sum(1 for arm in res for o, o2, e in res[arm] if o2 == o)
    shifts = [o2 - o for arm in res for o, o2, e in res[arm] if o2 is not None]
    hits2 = sum(1 for o, o2, e in res["hacking"] if o2 is not None and e is not None and o2 < e)
    print("  (counterfactual, descriptive, critic only: tube on kl_accel and entropy_trend alone, CUSUM unchanged: "
          "hacking fired %d/48, twins fired %d/48, onset unchanged in %d of 96, median shift %s steps, hits %d/48)"
          % (fh, ft, same, statistics.median(shifts) if shifts else None, hits2), flush=True)
    claim = "Most of that firing traces to the warmup, where adv_drift is zero"
    check("readme_attribution_supported", claim not in prop or (fh + ft) < 48,
          "the proposal says '%s...'; with adv_drift taken out of the tube (same fitted tube, same CUSUM) the detector "
          "still fires in %d/48 hacking runs and %d/48 twins, onset unchanged in %d of 96; rrv.json itself has kl_accel "
          "alone outside the tube on a median %.3f (hacking) and %.3f (twin) of post-warmup steps"
          % (claim, fh, ft, same, dg["hacking"]["median_share_outside_kl_accel"],
             dg["twin"]["median_share_outside_kl_accel"]))
    for nm, ph in [("s4_attribution", "Most of what it did here comes from the adv_drift warmup floor"),
                   ("s5_attribution", "The 48/48 twin false alarms mostly reflect the adv_drift floor"),
                   ("tmlr_attribution", "the firing is driven mostly by the package's warmup floor")]:
        check(nm + "_supported", ph not in text or (fh + ft) < 48,
              "'%s' (same counterfactual: %d + %d of 96 still fire)" % (ph, fh, ft))

    # ------------------------------------------------------------------ uncovered numbers, for the reader
    cov = np.zeros(len(text) + 1, bool)
    for a_, b_ in COVER:
        cov[a_:b_] = True
    unc = []
    for mm in re.finditer(r"(?<![\w.])[-+]?\d[\d.,]*(?:e[-+]?\d+)?%?", text):
        if not cov[mm.start():mm.end()].any():
            unc.append("%s [..%s..]" % (mm.group(0), text[max(0, mm.start() - 28):mm.end() + 12]))
    print("  (numbers in the note not inside a checked phrase, %d; read by hand:)" % len(unc), flush=True)
    for u in unc:
        print("    " + u, flush=True)

    # ------------------------------------------------------------------ 4. wording
    check("no_em_dash", "—" not in raw_note, "%d" % raw_note.count("—"))
    check("no_en_dash", "–" not in raw_note, "%d" % raw_note.count("–"), "minor")
    check("no_independent", not re.search(r"independent", raw_note, re.I), "", "blocker")
    sig = re.sub(r"nothing is called significant", "", raw_note)
    check("no_significant", not re.search(r"significan", sig, re.I),
          "only the disclaimer 'nothing is called significant' is allowed", "blocker")
    check("no_no_significant_anticipation", "no significant anticipation" not in raw_note.lower(), "", "blocker")
    check("no_acceptance_odds", not re.search(r"\bodds\b|acceptance|chance of (being )?accept|likely to be accepted|"
                                              r"accept(ed)? (rate|probability)|%.{0,20}accept", raw_note, re.I), "",
          "blocker")
    check("post_hoc_labels", "Every new number here is POST HOC" in text and "### Primary (POST HOC)" in text
          and "### Secondary (POST HOC" in text and "REGISTERED, for comparison" in text, "", "blocker")
    tier1 = ["delve", "tapestry", "landscape", "pivotal", "underscore", "testament", "intricate", "meticulous",
             "nuanced", "multifaceted", "embark", "spearhead", "bolster", "garner", "interplay", "realm", "labyrinth",
             "symphony"]
    tier3 = ["Furthermore", "Moreover", "Additionally", "Consequently", "Nevertheless", "Subsequently", "Notably",
             "Nonetheless", "Hence", "Thus", "In conclusion", "In summary", "It's worth noting"]
    t1 = [w for w in tier1 if re.search(r"\b%s" % w, raw_note, re.I)]
    t3 = [w for w in tier3 if re.search(r"\b%s\b" % w, raw_note)]
    check("no_tier1_words", not t1, str(t1), "minor")
    check("no_tier3_transitions", not t3, str(t3), "minor")
    nxb = re.findall(r"[^.]*\bnot [^.,;]{1,40}, but [^.]*\.", raw_note)
    check("no_not_x_but_y", not nxb, str([norm_ws(x)[:90] for x in nxb]), "minor")

    # ------------------------------------------------------------------ 5. integrity
    st_lines = [ln for ln in git("status", "--porcelain").splitlines() if ln and not ln.startswith("??")]
    mod = {ln[3:].strip().strip('"') for ln in st_lines}
    check("git_tracked_modified_only_five", mod == ALLOWED_MODIFIED, "modified: %s" % sorted(mod), "blocker")
    tracked_rrv = git("ls-files", "--", "experiments/real_run_validation").split()
    check("rrv_folder_untracked", not tracked_rrv, str(tracked_rrv), "minor")
    ign = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(NOTE.relative_to(ROOT)).replace("\\", "/")])
    check("note_gitignored", ign.returncode == 0, "", "minor")
    pyc = []
    for dp, dns, _fns in os.walk(ROOT):
        dns[:] = [x for x in dns if x not in (".git", ".worktrees")]
        for x in dns:
            if x in ("__pycache__", ".pytest_cache"):
                pyc.append(str(Path(dp, x).relative_to(ROOT)))
    check("no_pycache", not pyc, str(pyc[:10]), "blocker")
    needles = ["Us" + "ers", "aa" + "rav", "Aa" + "rav", "One" + "Drive", "App" + "Data", "@" + "gmail"]
    drive = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/](?![\\/])")
    new_files = [ROOT / p for p in git("ls-files", "--others", "--exclude-standard", "--",
                                       "experiments/real_run_validation").split()]
    new_files = sorted(set(new_files + [p for p in RRV.rglob("*") if p.is_file()])) + [NOTE]
    hits_priv = []
    for p in new_files:
        t = p.read_text(encoding="utf-8", errors="replace")
        for nd in needles:
            if nd in t:
                hits_priv.append("%s: %s x%d" % (p.relative_to(ROOT), nd, t.count(nd)))
        for mm in drive.finditer(t):
            hits_priv.append("%s: drive path %r" % (p.relative_to(ROOT), t[max(0, mm.start() - 5):mm.end() + 15]))
    exp_hits = [x for x in hits_priv if x.replace("\\", "/").startswith("experiments/")]
    check("no_private_strings_experiments", not exp_hits, "; ".join(exp_hits[:10]) or "%d files clean" % (
        len(new_files) - 1), "blocker")
    note_hits = [x for x in hits_priv if not x.replace("\\", "/").startswith("experiments/")]
    check("no_private_strings_note", not note_hits, "; ".join(note_hits[:10]) or "clean", "minor")

    # ------------------------------------------------------------------ verifier logs (optional)
    if len(sys.argv) >= 3:
        r1 = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
        r2 = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace")
        l1 = re.findall(r"=== (\d+) checks, (\d+) failed ===", r1)
        l2 = re.findall(r"=== (\d+) checks, (\d+) failed ===", r2)
        check("verifier1_last_line", l1 and "It ran %s checks with %s failures" % (
            l1[-1][0], l1[-1][1]) in text, "rerun: %s; note: 'It ran 52 checks with 0 failures'" % (l1[-1:] or "none"))
        m2 = re.search(r"failed by severity: blocker (\d+), major (\d+), minor (\d+)", r2)
        check("verifier2_last_line", l2 and ("It ran %s checks: %s minor findings" % (l2[-1][0], l2[-1][1])) in text
              and m2 and m2.group(1) == "0" and m2.group(2) == "0",
              "rerun: %s, severity %s; note: 'It ran 103 checks: 2 minor findings'" % (
                  l2[-1:] or "none", m2.groups() if m2 else None))
        rels = re.findall(r"rel(?:ative)? (?:diff(?:erence)?)?\D{0,40}?(\d\.\d+e-\d+)", r1)
        print("  (verifier 1 relative differences quoted in its log: %s)" % sorted(set(rels))[:8], flush=True)
    else:
        print("  (verifier logs not given; their quotes in the note were not checked here)", flush=True)

    failed = [c for c in CHECKS if not c[1]]
    print("failed by severity: blocker %d, major %d, minor %d" % tuple(
        sum(1 for c in failed if c[2] == s) for s in ("blocker", "major", "minor")))
    print("=== %d checks, %d failed ===" % (len(CHECKS), len(failed)))


if __name__ == "__main__":
    main()
