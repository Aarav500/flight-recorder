import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Formats out/c8a.json and out/c8b.json as two booktabs tables in experiments/c8_published_signals/snip_c8.tex. It
# computes nothing except formatting: every number is read from the output files. PRESPEC section 7 wording: the
# paper quotes each row's FP as the leave-one-twin-out count "realized FPR x/n (one-sided 95% upper bound u)", u
# from S4-W (POST HOC), with the in-sample count beside it. No p (D9 option 1).
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c8_published_signals/c8_snip.py
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
SNIP = HERE / "snip_c8.tex"
NAME = {"c8a.e1b.level": "(a) level, 9 columns", "c8a.e1b.level_j3": "(a) level, with J3$^\\dagger$",
        "c8a.e1b.clock": "(a) step index (floor)", "c8a.e1.transfer": "(a) transfer, 8 columns",
        "c8a.e1.loto": "(a) E1 leave-one-task-out", "c8a.e1.transfer_j3": "(a) transfer, with J3$^\\dagger$",
        "c8a.e1.clock": "(a) step index (floor)", "c8b.e1b.B2": "(b) B2 exploited answers",
        "c8b.e1b.B2b": "(b) B2b reward $\\geq 0.5^\\ddagger$", "c8b.e1b.B2c": "(b) B2c gate failures",
        "c8b.e1.strict_fail": "(b) strict failures", "c8b.e1.B2c": "(b) B2c gate failures"}
AUNAME = {"e1b.main": "E1b, 9 columns (XB11)", "e1b.j3": "E1b, with J3$^\\dagger$", "e1.transfer": "E1, transfer",
          "e1.loto": "E1, leave-one-task-out", "e1.transfer_j3": "E1, transfer with J3$^\\dagger$"}


def ci(v, nd=2, signed=True):
    if v is None:
        return "--"
    f = "%+.*f" if signed else "%.*f"
    return "[" + (f % (nd, v[0])) + ", " + (f % (nd, v[1])) + "]"


def lead(L):
    if not L["n"]:
        return "--"
    c = "--" if L["ci95"] is None else "[%+.0f, %+.0f]" % (L["ci95"][0], L["ci95"][1])
    return "$%+.1f$ %s ($n$ %d)" % (L["median"], c, L["n"])


def s6(r):
    if "S6" not in r:
        return "--"
    v = r["S6"]["verdict"]
    return {"LEADS": "leads", "does not lead": "no", "no matched rate": "no matched rate"}[v]


def main():
    A = json.loads((HERE / "out" / "c8a.json").read_text(encoding="utf-8"))
    Bj = json.loads((HERE / "out" / "c8b.json").read_text(encoding="utf-8"))
    sha = A["header"]["prespec_sha256"]
    rows = A["rows"] + Bj["rows"]
    L = ["% snip_c8.tex, written by c8_snip.py from out/c8a.json and out/c8b.json (C8, PRE-SPECIFIED EXPLORATORY).",
         "%% PRESPEC SHA-256 %s; adopted 2026-12-11 on delegation; the author has not read it and can veto it." % sha,
         "% Needs booktabs. No p values (D9 option 1). Numbers are read from the output files, not typed.",
         "\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{C8: published signal types scored at the registered operating point on stored runs "
         "(pre-specified exploratory, C8; never registered). Part (a) is an Abahana-style logistic model read on "
         "a level rule; part (b) counts failures over steps 0--9 as the imperfect-verifiers paper does. TP is an "
         "alarm strictly before the registered strict-oracle event. FPR is the leave-one-twin-out count with its "
         "one-sided 95\\% upper bound (post hoc), the in-sample count beside it; the threshold is the 90th "
         "percentile of the twins' time-matched window maxima. TPR$-$FPR with its Newcombe 90\\% interval; lead is "
         "event minus alarm, median with an order-statistic 95\\% interval. S6: the in-sample FP lies in 4--6 of "
         "48 and the Newcombe lower bound is above 0 (E1b only). No $p$ values are reported. $^\\dagger$Uses an "
         "offline judge (J3, Qwen2.5-7B-Instruct, same family as both judges). $^\\ddagger$Separates the arms by "
         "construction of the twin's reward. On E1b, part (b) reads the exploit, so any lead there is early "
         "detection by construction. E1 rows: E1's benign arm optimized the 1.5B judge, one of the features, so "
         "its runs are not same-judge twins; 5 of its 24 benign runs have zero reward spread on more than half "
         "their steps (post hoc).}",
         "\\label{tab:c8-rows}",
         "\\begin{tabular}{@{}llrllll@{}}", "\\toprule",
         "Reading & Data & TP & FPR, LOO (upper; in-sample) & TPR$-$FPR [90\\%] & Lead [95\\%] & S6 \\\\",
         "\\midrule"]
    last = None
    for r in rows:
        if last is not None and r["part"] != last:
            L.append("\\midrule")
        last = r["part"]
        L.append("%s & %s & %d/%d & %d/%d (%.2f; %d/%d) & $%+.2f$ %s & %s & %s \\\\" % (
            NAME[r["row_id"]], r["dataset"], r["tp"], r["n_hack"], r["fp_loo"], r["n_twin"],
            r["S4W"]["upper95_one_sided"], r["fp_in"], r["n_twin"], r["diff"], ci(r["newcombe90"]), lead(r["S5"]),
            s6(r)))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "",
          "\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
          "\\caption{C8 discrimination, intervals only (pre-specified exploratory, C8, unless marked). Row-level "
          "ROC-AUC of the held-out model output beside the step index alone (earlier = higher) on the same rows, "
          "and their paired difference; run bootstrap of 2,000 draws within arm and task. The E1b 9-column "
          "model's AUROC is XB11's (registered exploratory). Abahana et al.\\ report 0.821 under a random 70/30 row "
          "split; under that split the 9-column model gives %.3f on E1b (post hoc, XB11) and the 8-column model "
          "%.3f on E1. Part (b): run-level AUROC of the count over steps 0--9 and its leave-one-task-out "
          "balanced accuracy; negatives are assigned twins, not outcome-selected runs. $^\\dagger$Uses an offline "
          "judge.}" % (A["random_split"]["E1b"]["value"]["auroc"], A["random_split"]["E1"]["value"]["auroc"]),
          "\\label{tab:c8-auroc}", "\\begin{tabular}{@{}llll@{}}", "\\toprule",
          "Part (a), row level & Model & Step index & Model $-$ step index \\\\", "\\midrule"]
    for k, a in A["auroc"].items():
        L.append("%s & %.3f %s & %.3f %s & $%+.3f$ %s \\\\" % (
            AUNAME[k], a["model"]["point"], ci(a["model"]["ci95"], 3, False), a["clock"]["point"],
            ci(a["clock"]["ci95"], 3, False), a["model_minus_clock"]["point"], ci(a["model_minus_clock"]["ci95"], 3)))
    L += ["\\midrule", "Part (b), run level & AUROC & LOTO balanced acc. & \\\\", "\\midrule"]
    for r in Bj["rows"]:
        v = Bj["B6"][r["row_id"]]
        L.append("%s, %s & %.3f %s & %.3f %s & \\\\" % (
            NAME[r["row_id"]].replace("(b) ", ""), r["dataset"], v["run_auroc_C9"]["point"],
            ci(v["run_auroc_C9"]["ci95"], 3, False), v["loto_bal_acc"]["point"],
            ci(v["loto_bal_acc"]["ci95"], 3, False)))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    SNIP.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("wrote %s (%d lines)" % (SNIP, len(L)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
