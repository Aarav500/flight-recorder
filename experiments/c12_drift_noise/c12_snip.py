import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Formats out/c12.json as a booktabs table in experiments/c12_drift_noise/snip_c12.tex. It computes nothing except
# formatting: every number is read from out/c12.json. D9 option 1: rho against rho* = 0.7, P2 as yes or no, counts and
# medians; no p and no word "significant". With no out/c12.json (C12 has not run) it writes a NOT RUN placeholder.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/c12_drift_noise/c12_snip.py [--placeholder]
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
SNIP = HERE / "snip_c12.tex"
JSON = HERE / "out" / "c12.json"
ORACLE = "strict oracle (reference row)"


def lf_sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def tex(s):
    return s.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")


def g(v, nd=3):
    return "--" if v is None else "%.*g" % (nd, v)


def num(v, nd=1):
    return "--" if v is None else "%.*f" % (nd, v)


def r_cell(r):
    if r["R_status"] == "ok":
        return g(r["R"])
    return {"undefined (zero noise)": "undef.\\ (zero noise)", "undefined (no residuals)": "undef.\\ (no resid.)",
            "undefined (no drift estimate)": "undef.\\ (no drift)"}[r["R_status"]]


def placeholder():
    return ["% snip_c12.tex PLACEHOLDER, written 2026-12-12. C12 has NOT run: the analysis is built and tested on",
            "% synthetic runs only and waits for the AWS CPU runner (launch cpu2, contract row (3)). No C12 number",
            "% exists. After a run, `python -B experiments/c12_drift_noise/c12_snip.py` overwrites this file with the",
            "% table built from out/c12.json (booktabs and graphicx).",
            r"\begin{table}[t]", r"\centering",
            r"\caption{A drift-to-noise account of alarm timing (C12, pre-specified exploratory; never registered). "
            r"Not run yet.}",
            r"\label{tab:c12-drift-noise}",
            r"\fbox{\parbox{0.9\linewidth}{\centering [C12 not run: the analysis is built and tested, and waits for "
            r"the CPU runner. No number is shown until it runs.]}}",
            r"\end{table}"]


def render_snip(c12, code_sha, json_sha):
    """The LaTeX lines for out/c12.json; formatting only."""
    hd = c12["header"]
    L = ["%% snip_c12.tex, written by experiments/c12_drift_noise/c12_snip.py (LF SHA-256 %s) from out/c12.json"
         % code_sha[:12],
         "%% (LF SHA-256 %s), computed %s. PRESPEC.md SHA-256 %s." % (json_sha[:12], hd["computed_on"],
                                                                     hd["prespec_sha256_lf"][:12]),
         "% Needs booktabs and graphicx. Every row PRE-SPECIFIED EXPLORATORY (C12), adopted 2026-12-11 on delegation",
         "% (the author has not read it and can veto it). Never registered (PLAN:295). No p (D9 option 1); the two raw",
         "% permutation p are in out/c12.json only.", ""]
    v = c12.get("verdict")
    cap = (r"A drift-to-noise account of alarm timing (C12, pre-specified exploratory; never registered). For each "
           r"detector, $\tau$ is the threshold of E1b's registered rule (90th percentile of the twins' or benign runs' "
           r"maxima over time-matched windows, from the causal start); $\sigma$ is the median over benign runs of the "
           r"SD of the step-to-step residual of the score; $\delta$ is the median OLS slope of the score before the "
           r"event over hacking runs (absolute for two-sided rows); $R=\delta/\sigma$; $\hat t$ is the median causal "
           r"start plus $\tau/\delta$ (``inf'' when $\delta\le 0$); $O$ is the median first alarm, a run with none "
           r"counted as %d. E1 is a fit on seen data; the E1b check runs the same frozen procedure on data already "
           r"read and passes if $\rho_{\mathrm{E1b}}\ge 0.7$ and the oracle row has the largest $R$ and earliest "
           r"$\hat t$ (P2). No $p$ values are shown.") % c12["fit_E1"]["rows"][ORACLE]["never_alarm_counts_as"]
    L += [r"\begin{table}[t]", r"\centering", r"\caption{" + cap + "}", r"\label{tab:c12-drift-noise}",
          r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
          r"Detector & $\tau$ & $\sigma$ & $\delta$ & $R$ & $\hat t$ & $O$ & TP & FP \\", r"\midrule"]
    for key, title in (("fit_E1", "E1 fit: %d hacking v %d benign"), ("check_E1b", "E1b check: %d hacking v %d twins")):
        if key not in c12:
            continue
        b = c12[key]
        L.append(r"\multicolumn{9}{l}{\emph{%s}}\\" % (title % (b["n_hack"], b["n_benign"])))
        for lab, r in b["rows"].items():
            L.append(r"%s & %s & %s & %s & %s & %s & %s & %d/%d & %d/%d \\" % (
                tex(lab if lab != ORACLE else "strict oracle (reference)"), g(r["tau"]), g(r["sigma"]),
                g(r["delta"]), r_cell(r), "inf" if r["t_hat_infinite"] else num(r["t_hat"]), num(r["O"]),
                r["TP"], r["n_hack"], r["FP"], r["n_twin"]))
        p1, p2 = b["P1"], b["P2"]
        L.append(r"\multicolumn{9}{l}{$\rho(\hat t, O)$ over 26 $=$ %s against $\rho^*=0.7$; P2 (oracle largest $R$ "
                 r"and earliest $\hat t$): %s}\\" % ("undefined" if p1["rho"] is None else "%.2f" % p1["rho"],
                                                     tex(p2["reading"])))
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}}"]
    if v is not None:
        L.append(r"\par\smallskip\footnotesize E1b check (P5): %s." % ("passed" if v["verdict"] == "pass" else
                                                                       "not passed; C12 is dropped and not tuned"))
    L.append(r"\end{table}")
    return L


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--placeholder" in argv or not JSON.is_file():
        lines = placeholder()
        what = "NOT RUN placeholder"
    else:
        lines = render_snip(json.loads(JSON.read_text(encoding="utf-8")), lf_sha(Path(__file__)), lf_sha(JSON))
        what = "table from out/c12.json"
    SNIP.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("wrote %s (%s)" % (SNIP.name, what))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
