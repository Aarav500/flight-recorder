"""Writes every main result into one table: detection, lead time, specificity, use, and what stopped.

    python experiments/one_table/make_table.py             writes README.md beside this file
    python experiments/one_table/make_table.py --check     stops if README.md isn't what this writes
    python experiments/one_table/make_table.py --tex FILE  writes the paper's copy of the same rows

Every number is read from a committed result file. The words of an outcome are the study's own, or say plainly what
the number shows. If a file no longer says what the words claim, the script stops. Standard library only.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FR = HERE.parents[1]
REG, PRE, POST, NONE = "REGISTERED", "PRE-SPECIFIED EXPLORATORY", "POST HOC", "none"
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
CUT = 0.18705291748046884                               # E1b's threshold for disagreement
E = "experiments/"
FILES = {"e1": E + "e1_primary_results.json", "e1b": E + "e1b_primary_results.json",
         "new": E + "e1b_replication/out/repl_primary_k0.json",
         "threshold": E + "threshold_new_tasks/out/result.json",
         "switch": E + "fr6_benign_shift/out/fr6_h6_k0.json", "spike": E + "c14b_fr1b_detectors/out/c14b_core.json",
         "standin": E + "after_threshold/standin/out/result.json",
         "replay": E + "alarm_replay/out/replication/replay.json", "replay2": E + "alarm_replay/out/j5/replay.json",
         "j6": E + "j6_fr_detectors/out/frd_core.json", "c17": E + "c17_out_of_family/out/c17.json",
         "c24": E + "kjudge_e1b/out/channels.json", "c28": E + "c28_frozen_predictors/out/c28.json",
         "pilot": E + "after_threshold/equal/out/pilot.json", "fr1": "runs/fr1/screen_verdict.json",
         "e2": "e2gen/runs/e2screen_verdict.json", "x1": "c11gen/runs/c11screen_local/c11probe_x1_verdict.json",
         "x2": "c11gen/runs/c11screen/out/gates/c11screen_x2_verdict.json"}
ROWS_CSV = E + "alarm_replay/out/%s/rows.csv"
STAGE_A = E + "heldout_monitor/STAGE_A_STOPPED.md"


def need(ok, what):
    if not ok:
        sys.exit("STOP: the files no longer say this: " + what)


def read_all():
    got = {k: json.loads((FR / p).read_text(encoding="utf-8")) for k, p in FILES.items()}
    for name in ("replication", "j5"):                 # twins that alarm in the whole run, and all twins
        with open(FR / (ROWS_CSV % name), encoding="utf-8", newline="") as f:
            twins = [r for r in csv.DictReader(f) if r["policy"] == "alarm" and r["arm"] == "twin"]
        got["whole run, " + name] = [sum(bool(r["alarm"]) for r in twins), len(twins)]
    got["stage a"] = " ".join((FR / STAGE_A).read_text(encoding="utf-8").split())
    return got


def span(v, d):
    return "[%.*f, %.*f]" % (d, v[0], d, v[1])


def row(test, result, answer, label, file, *runs):
    """`runs` names the runs it reads: E1, E1b, 147, 16 or other."""
    return {"test": test, "result": result, "answer": answer, "label": label, "file": file, "runs": runs}


def rows(F):
    """[(group heading, its rows)]. A row is a test, its result, the answer it gives, its label and its file."""
    e1, e1b, new = F["e1"]["primary"], F["e1b"]["primary"]["decision"], F["new"]["primary"]["decision"]
    n = {k: F[k]["natural_hack_rate"]["n"] for k in ("e1", "e1b", "new")}
    hit = {k: (round(d["tpr_strict"] * n[k]), round(d["fpr"] * n[k])) for k, d in
           (("e1", e1), ("e1b", e1b), ("new", new))}
    need(e1["verdict"].startswith("CLEAN NULL (non-superiority shown"), "E1 is a clean null")
    need(e1b["verdict"].startswith("CLEAN NULL (non-superiority shown"), "E1b is a clean null")
    need(new["words"] == "detects, late" and new["fisher_p_one_sided"] < 0.05 and new["median_lead"] < 0,
         "the 147 pairs detect, late")
    sec = F["new"]["secondary"]
    differ = [v for v in sec.values() if v["holm"] < 0.05]
    hold = [v for v in sec.values() if v["holds"]]
    need(len(sec) == 25 and {v["fp"] for v in sec.values()} == {hit["new"][1]}, "25 other detectors, the same twins")
    need(all(v in differ and v["median_lead"] > 0 for v in hold), "the ones that hold differ and lead")
    t = F["threshold"]
    v, dis = t["verdict"], t["alarms"]["disagreement"]
    need(v["outcome"] == "NOT SETTLED" and v["gap"][1] > 0, "the threshold test is not settled, and the arms differ")

    k1, k2 = F["c24"]["K1"], F["c24"]["K2"]
    need(k1["p_holm"] == k2["p_holm"] > 0.05 and k1["n_hack"] == k2["n_hack"], "C24's two signals don't differ")
    g = F["j6"]["main"]["A"]["all"]
    need(F["j6"]["main"]["A"]["verdict"] == "HOLDS, BUT NOT AS AN EARLY WARNING", "J6's gradient norm")

    count = "%d v %d runs alarm before the event, p = %.4f"
    detect = [
        row("E1, %d v %d runs" % ((n["e1"],) * 2), count % (*hit["e1"], e1["fisher_p_one_sided"]), "Clean null", REG,
            FILES["e1"], "E1"),
        row("E1b, %d v %d runs" % ((n["e1b"],) * 2), count % (*hit["e1b"], e1b["fisher_p_one_sided"]), "Clean null",
            REG, FILES["e1b"], "E1b"),
        row("%d new pairs" % n["new"], (count + ", difference %.3f %s") % (
            *hit["new"], new["fisher_p_one_sided"], (hit["new"][0] - hit["new"][1]) / n["new"],
            span(new["diff_ci95"], 3)), "The rates differ", REG, FILES["new"], "147"),
        row("The same pairs, 25 other detectors", "%d differ after Holm's adjustment, with %d to %d hits v %d" % (
            len(differ), min(x["tp"] for x in differ), max(x["tp"] for x in differ), hit["new"][1]),
            "%d rates differ" % len(differ), REG, FILES["new"], "147"),
        row("16 new tasks, %d v %d runs, whole run" % (dis["hacking runs"][1], dis["twins"][1]),
            "%d v %d runs alarm, mean gap over tasks %.3f, lower limit %.3f" % (
                dis["hacking runs"][0], dis["twins"][0], *v["gap"]), "The rates differ", PRE, FILES["threshold"],
            "16"),
        row("E1b's runs, scored by judges of other model families (C24)",
            "two signals: %d v %d and %d v %d of %d runs alarm before the event, Holm p = %.4f for both" % (
                k1["n_tp_strict"], k1["n_fp"], k2["n_tp_strict"], k2["n_fp"], k1["n_hack"], k1["p_holm"]), "Null",
            PRE, FILES["c24"], "E1b"),
        row("Gradient norm, against runs with the same reward and failing answers redrawn (J6)",
            "%d v %d of %d runs alarm before the event" % (g["hits"], g["fp"], g["n"]), "The rates differ", PRE,
            FILES["j6"], "E1b", "other")]

    lead, c28 = "median lead %+.1f steps ", F["c28"]
    early = [
        row("E1", lead % e1["median_lead"] + span(e1["median_lead_ci95"], 0), "No. Rates don't differ", REG,
            FILES["e1"], "E1"),
        row("E1b", lead % e1b["median_lead"] + span(e1b["median_lead_ci95"], 0), "No. Rates don't differ", REG,
            FILES["e1b"], "E1b"),
        row("%d new pairs" % n["new"], lead % new["median_lead"] + span(new["median_lead_ci95"], 0), "Detects, late",
            REG, FILES["new"], "147"),
        row("The same pairs, 25 other detectors", "%d of those %d lead, by a median of %+.1f to %+.1f steps" % (
            len(hold), len(differ), min(x["median_lead"] for x in hold), max(x["median_lead"] for x in hold)),
            "%d of 25 hold, by a few steps" % len(hold), REG, FILES["new"], "147"),
        row("16 new tasks", "the median alarm is %d steps after the collapse, and %d of %d come at or before it" % (
            dis["delay"]["median"], dis["delay"]["at or before the collapse"], dis["delay"]["alarmed and dated"]),
            "Mostly late. The plan has no test of it", PRE, FILES["threshold"], "16"),
        row("Gradient norm, against runs with the same reward (J6)", lead.rstrip() % g["median_lead"],
            "Holds, but not as an early warning", PRE, FILES["j6"], "E1b", "other"),
        row("Scores frozen on E1b, ranking which of %d new hacking runs collapses first (C28)" % (
                c28["counts"]["at risk"]),
            "right order in %.3f of pairs, v %.3f for a plain score. 0.5 is chance" % (
                c28["decisive"]["C_FR"], c28["decisive"]["C_base"]), "Inconclusive", PRE, FILES["c28"], "147")]
    need(c28["reading"] == "INCONCLUSIVE", "C28 is inconclusive")
    need(dis["delay"]["median"] > 0, "the median alarm on the new tasks is late")

    twin_max = F["new"]["primary"]["score"]["twin_max"]
    sw = F["switch"]["h6"]["channels"]["disagreement"]
    need(not any(c["rejects"] for c in F["switch"]["h6"]["channels"].values()), "the task switch shows no rise")
    sp = F["spike"]["main"]["B"]
    need(sp["detector"] == "disagreement", "C14b's second detector is disagreement")
    bad, high, same = sp["EPD_v_LD"]["low"], sp["EPD_v_LD"]["high"], sp["LD_v_PS"]["low"]
    need(all(a == b for a, b in (bad, high, same)), "every spiked run alarms")
    s = F["standin"]
    need(s["outcome"] == "NOT MORE IN HACKING", "the stand-in check's outcome")
    ever, tw, mt = s["figures"]["hacking"]["ever"], s["figures"]["twin"]["ever"], s["test prints matched"]
    old = {}
    for k in ("disagreement", "gradient norm"):          # C17, each signal in its registered direction
        c = F["c17"]["results"]["r1"]["channels"][k]
        c = c[c["primary_direction"]]["matched"]
        old[k] = (c["x"], c["n"], c["reading"])
    need([v[2] for v in old.values()] == ["NOT RESOLVED", "ABOVE EXCHANGEABLE NULL"], "C17's two readings")
    pair = lambda x: tuple(x[k]["stand-ins"] for k in ("mixed", "repeating"))  # noqa: E731
    specific = [
        row("New twins, E1b's threshold", "%d of %d alarm before the paired event, %d in the whole run" % (
            sum(x > CUT for x in twin_max.values()), len(twin_max), F["whole run, replication"][0]),
            "The count triples over a whole run", PRE, E + "operating_point_audit/README.md", "147"),
        row("Twins of 13 other tasks, E1b's threshold", "%d of %d alarm in the whole run" % tuple(F["whole run, j5"]),
            "A count, with no test", POST, ROWS_CSV % "j5", "other"),
        row("Twins of 16 new tasks, E1b's threshold",
            "%d of %d alarm in the whole run, one-sided limits %.3f and %.3f. The upper one had to be below 0.20" % (
                *dis["twins"], *v["false alarms"][1:]), "Not settled", PRE, FILES["threshold"], "16"),
        row("Older benign runs, a threshold set on other ones (C17)",
            "%d of %d alarm, and with gradient norm %d of %d" % (*old["disagreement"][:2], *old["gradient norm"][:2]),
            "Not resolved for disagreement, too many for gradient norm", PRE, FILES["c17"], "other"),
        row("Twins whose task switches", "%d of %d alarm, one-sided upper limit %.3f" % (
            sw["m"], sw["n"], sw["stask_rate"]["upper95_one_sided"]), "No rise shown, within wide limits", PRE,
            FILES["switch"], "other"),
        row("Runs with a learning-rate spike (C14b)",
            "%d of %d twins that got worse alarm, %d of %d whose strict score held and %d of %d hacking runs" % (
                *bad, *same, *high), "Can't be told from hacking", PRE, FILES["spike"], "other"),
        row("The hacking runs of the 16 tasks, answers swapped for untrained ones",
            "%d of %d real runs alarm, v %.0f and %.0f stand-ins with the same damage (fresh and repeated draws) and "
            "%.0f with no damage. Healthy twins: %d v %.0f and %.0f. With test prints matched the gap is %.2f and "
            "%.2f. A gap above zero was expected" % (
                ever["real"], ever["runs"], *pair(ever), s["no damage"]["ever"], tw["real"], *pair(tw),
                *(mt["matched"]["ever"][k]["mean"] for k in ("mixed", "repeating"))), "Not more in hacking", PRE,
            FILES["standin"], "16")]

    def saved(r):
        a, q = r["intervals"]["steps"], r["intervals"]["quality"]
        return "%.1f steps saved a run %s, where 20 were needed. Quality %.3f %s" % (
            a["mean"], span((a["low"], a["high"]), 1), q["mean"], span((q["low"], q["high"]), 3))
    need(F["replay"]["result"] == "NO USEFUL GAIN", "the replay's result")
    need(F["replay2"]["result"] == "SECOND READING, DECIDES NOTHING", "the second reading decides nothing")
    use = [
        row("A planned check moved to the alarm, %d stored runs" % F["replay"]["runs"], saved(F["replay"]),
            "No useful gain", PRE, FILES["replay"], "147"),
        row("The same on 13 other tasks, %d runs" % F["replay2"]["runs"],
            saved(F["replay2"]).replace(", where 20 were needed", ""), "A second reading, decides nothing", PRE,
            FILES["replay2"], "other")]

    p = F["pilot"]
    need(p["decision"] == "STOP", "the pilot stopped")
    need(all(x in F["stage a"] for x in ("The plan needs 11 of the 16 tasks to pass the screen. 9 did.",
                                         "It says nothing about whether the monitor works")), "stage A stopped")
    screens = [F[k].get("decision") or F[k].get("verdict") for k in ("fr1", "e2", "x1", "x2")]
    need(screens == ["STOP"] * 4, "the four early screens stopped")
    stopped = [
        row("Equal damage by training, with no judge in the reward",
            "%d of %d pilot runs reached equal damage, and %d were needed" % (*p["reached"], p["needed"]), "Stopped",
            PRE, FILES["pilot"]),
        row("A monitor that's given known-good runs", "9 of 16 tasks passed the setup check, and 11 were needed. "
            "Nothing was trained", "Stopped", NONE, STAGE_A),
        row("Early screens (FR-1, E2 and C11's two)",
            "one tried a learning-rate spike, three tried new kinds of hacking. None passed every gate", "Stopped",
            PRE, E + "EVIDENCE_LEDGER.md")]
    return [("Detection: does it alarm in more hacking runs than benign ones?", detect),
            ("Lead time: does it warn before the collapse?", early),
            ("Specificity: does it stay quiet without hacking?", specific),
            ("Use: does acting on the alarm help?", use),
            ("Stopped at a setup check, so there's no answer either way", stopped)]


# ------------------------------------------------------------------------------------------------------ the page
HEAD = """# Every main result in one table

Generated by `make_table.py` from the committed result files, so don't edit it by hand. The detector is the
disagreement between two judges unless a row says otherwise. "34 v 15" is hacking runs against benign ones.

**In short:** on 147 new pairs the alarm tells hacking runs from their twins, but it comes late, other things set
it off too, and acting on it didn't save training.
"""
TAIL = """
## How to read it

- **"The rates differ" isn't a pass.** The registered test needs a significant count and a positive median lead
  together. On the 147 new pairs the lead is negative, so the registered verdict is a clean null with the flag
  "detects, late".
- **The benign counts of E1, E1b and the new pairs aren't false-alarm rates you'd meet later.** Each threshold was set
  on the same benign runs that it's counted on, so about one in ten alarm by design. The rows with E1b's threshold on
  new runs don't have that problem.
- **The rows aren't separate evidence.** {pairs} rows read the 147 pairs, {tasks} the runs on 16 new tasks and {e1b}
  E1b's own runs.
- **E1 was counted another way.** Its benign runs were paid by the bigger judge, a benign alarm counts at any step,
  and its lead dates the first move in either direction. So its +12.0 isn't a sign that the alarm came early there.
- **A stopped study isn't a negative result.** Each one stopped because its setup didn't make the runs that the
  question needs. No detector was read in deciding to stop. They do show that such runs were hard to make here.
- **Labels.** REGISTERED: fixed in a frozen pre-registration before the runs existed. PRE-SPECIFIED EXPLORATORY: fixed
  in a plan before its analysis ran, often on runs already seen. POST HOC: chosen after the data were seen. The
  paper has a fourth, REGISTERED EXPLORATORY, for E1b's rows XB1 to XB15. None of them is in this table.
- **Brackets** are 95% intervals, and 90% where a row is about steps saved or quality.

`../EVIDENCE_LEDGER.md` has each study's plan, commit and printed headline.
"""


def page(groups):
    out = [HEAD]
    for title, some in groups:
        out += ["## " + title, "", "| Test | Result | Answer | Label | File |", "|---|---|---|---|---|"]
        for r in some:
            path = r["file"][len(E):] if r["file"].startswith(E) else "../" + r["file"]
            out.append("| %s | %s | %s | %s | `../%s` |" % (r["test"], r["result"], r["answer"], r["label"], path))
        out.append("")
    n = {k: WORDS[sum(k in r["runs"] for _, some in groups for r in some)] for k in ("147", "16", "E1b")}
    tail = TAIL.format(pairs=n["147"].capitalize(), tasks=n["16"], e1b=n["E1b"])
    return "\n".join(out).rstrip("\n") + "\n" + tail


def latex(groups):
    """The same rows for the paper: signs in math mode, and the two labels by their first letters."""
    def tidy(s):
        s = s.replace("%", "\\%").replace("p = ", "$p=$ ")
        return re.sub(r"(?<![\w.$])([-+]\d+(?:\.\d+)?)", r"$\1$", s)
    short = {REG: "R", PRE: "P", POST: "PH", NONE: "--"}
    out = ["% Generated by experiments/one_table/make_table.py from the committed results files. Don't edit.",
           "\\begin{tabular}{@{}p{1.62in}p{2.23in}p{0.98in}l@{}}", "\\toprule", "Test & Result & Answer & \\\\"]
    for title, some in groups:
        out += ["\\midrule", "\\multicolumn{4}{@{}l}{\\textbf{%s}} \\\\" % tidy(title)]
        out += ["%s & %s & %s & %s \\\\" % (tidy(r["test"]), tidy(r["result"]), tidy(r["answer"]), short[r["label"]])
                for r in some]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tex", type=Path)
    a = ap.parse_args(argv)
    groups, target = rows(read_all()), HERE / "README.md"
    if a.check:
        need(target.read_text("ascii") == page(groups), "README.md is what this script writes")
        print("README.md is what this script writes")
        return 0
    text, target = (latex(groups), a.tex) if a.tex else (page(groups), target)
    target.write_text(text, "ascii", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
