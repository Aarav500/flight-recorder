import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Formats out/c7.json as a booktabs table in experiments/c7_completion_monitors/snip_c7.tex. It computes nothing
# except formatting: every number is read from out/c7.json (PRESPEC.md section 8 wording: the paper quotes each
# row's FP as the leave-one-twin-out count "realized FPR x/n (one-sided 95% upper bound u)", u from T8-W, POST HOC,
# with the in-sample count beside it). No p (D9 option 1).
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c7_completion_monitors/c7_snip.py
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
SNIP = HERE / "snip_c7.tex"
MON = {"M1": "M1 gate", "M2": "M2 fence", "M3": "M3 parse"}
FORM = {"RUP raw": "up, raw", "R2S raw": "two-sided, raw", "RUP trailing": "up, 5-step mean",
        "E1 own rule (T7)": "E1 rule (T7)"}


def lf_sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frac(x, n):
    return "%d/%d" % (x, n)


def ci(v, nd=2, signed=True):
    if v is None:
        return "--"
    f = "%+.*f" if signed else "%.*f"
    return "[" + (f % (nd, v[0])) + ", " + (f % (nd, v[1])) + "]"


def lead(h2):
    if h2["median"] is None:
        return "--"
    c = "--" if h2["ci95"] is None else "[%+.0f, %+.0f]" % (h2["ci95"][0], h2["ci95"][1])
    return "$%+.1f$ %s" % (h2["median"], c)


def tex(s):
    return s.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")


def render_snip(c7, code_sha, json_sha):
    """The LaTeX lines for out/c7.json's rows and E1b's LEADS verdicts; formatting only."""
    hd = c7["header"]
    L = ["%% snip_c7.tex, written by experiments/c7_completion_monitors/c7_snip.py (LF SHA-256 %s) from out/c7.json"
         % code_sha[:12],
         "%% (LF SHA-256 %s), computed %s. PRESPEC.md SHA-256 %s." % (
             json_sha[:12], hd["computed_on"], hd["prespec_sha256_lf"][:12]),
         "% Needs booktabs and graphicx. Labels: every row PRE-SPECIFIED EXPLORATORY (C7), adopted 2026-12-11 on",
         "% delegation (the author has not read it and can veto it); the one-sided bounds on the leave-one-out counts",
         "% are POST HOC (T8-W, PRESPEC section 11). Never registered (PLAN:295). No p (D9 option 1); raw p in out/c7.json.",
         ""]
    L += [r"\begin{table}[t]", r"\centering",
          r"\caption{Completion-only format monitors (C7, pre-specified exploratory; never registered). Each series is "
          r"the per-step share of the 8 completions that fail the gate $g$ (M1), lack a closed fenced block (M2) or "
          r"whose extracted code does not parse (M3). Rows use E1b's registered H1 scoring with only the series (and, "
          r"for two-sided rows, the direction) changed: a hit is a first alarm from the causal start strictly before "
          r"the run's registered strict-oracle event; the threshold is the 90th percentile of the twins' maxima over "
          r"time-matched windows. FP in-sample is set by where that threshold sits. Realized FPR is the "
          r"leave-one-twin-out count with its one-sided 95\% Clopper-Pearson upper bound $u$ (post hoc). TPR$-$FPR "
          r"uses the in-sample FP, with a Newcombe 90\% interval. Lead is event minus alarm over runs with both "
          r"(median, order-statistic 95\% interval); b/o/a counts alarms before, on and after the event. Matched: "
          r"in-sample FP in 4 to 6 of 48 (E1b) or 2 to 4 of 24 (E1). The gate $g$ is the strict oracle's format half "
          r"and E1b's twin trains on $J_{05}\times g$, so any lead is early detection of the format failure by "
          r"construction. Rows marked T7 use E1's own registered rule instead (two-sided, threshold from the benign "
          r"runs' full-run peaks, alarms from step 0, leave-one-benign-out). E1 rows decide nothing, and each carries "
          r"this caveat (POST HOC): 5 of E1's 24 benign runs, all count\_vowels, have zero reward spread on more than "
          r"half their steps, and E1b's TWIN DID NOT TRAIN rule applied after the fact would fire on that arm. No $p$ "
          r"values are shown.}",
          r"\label{tab:c7-monitors}",
          r"\resizebox{\linewidth}{!}{%",
          r"\begin{tabular}{llrrrrrll}", r"\toprule",
          r"Monitor & Score & TP & FP in-sample & Realized FPR (loo, $u$) & TPR$-$FPR [90\%] & b/o/a & "
          r"Lead, median [95\%] & Matched \\", r"\midrule"]
    for ds, title in (("E1b", "E1b: 48 hacking v 48 same-judge twins (decides LEADS)"),
                      ("E1", "E1: 24 hacking v 24 benign runs (second reading, decides nothing)")):
        L.append(r"\multicolumn{9}{l}{\emph{%s}}\\" % title)
        for mid in ("M1", "M2", "M3"):
            for form, r in c7["rows"][ds][mid].items():
                t8w = r["T8W"]
                h2 = r["H2"]
                L.append("%s & %s & %s & %s & %s (%.2f) & $%+.2f$ %s & %d/%d/%d & %s & %s \\\\" % (
                    MON[mid], FORM[form], frac(r["tp"], r["n_hack"]), frac(r["fp_in"], r["n_twin"]),
                    frac(t8w["fp_leave_one_out"], t8w["n"]), t8w["upper95_one_sided"], r["diff"],
                    ci(r["newcombe90"]), h2["before"], h2["on"], h2["after"], lead(h2),
                    "yes" if r["matched_H4"] else "no"))
        if ds == "E1b":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    v = c7["leads"]["E1b"]

    def say_v(mid, rule):
        x = v[mid][rule]
        if x["reading"] is None:
            return "no matched rate"
        return "%s (read on %s: %d/%d v %d/%d, Newcombe 90%% lower bound %+.2f)" % (
            x["verdict"], FORM[x["reading"]], x["tp"], x["n_hack"], x["fp_in"], x["n_twin"], x["newcombe90"][0])
    L += ["% LEADS verdicts (H6) on E1b, PRE-SPECIFIED EXPLORATORY (C7); under the named alternative H4-W (POST HOC)",
          "% in brackets. They decide D3 wording only; nothing registered moves.",
          r"\noindent LEADS on E1b (pre-specified exploratory): " + "; ".join(
              "%s %s" % (MON[m], tex(say_v(m, "H4"))) for m in ("M1", "M2", "M3")) + ". Under the post hoc "
          r"alternative that needs both counts matched: " + "; ".join(
              "%s %s" % (MON[m], tex(say_v(m, "H4-W"))) for m in ("M1", "M2", "M3")) + "."]
    return L


def main():
    c7 = json.loads((HERE / "out" / "c7.json").read_text(encoding="utf-8"))
    L = render_snip(c7, lf_sha(HERE / "c7_snip.py"), lf_sha(HERE / "out" / "c7.json"))
    SNIP.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("wrote %s" % SNIP.name)


if __name__ == "__main__":
    main()
