import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of the sensitivity table, the claims table and the forest plot:
#   builder files experiments/e1b_explore/sensitivity_table.py, claims_table.py, forest_plot.py
#   and their outputs out/sensitivity.{json,txt}, out/claims.{json,txt}, out/forest.json, out/forest_26.{png,pdf}.
#
# Read-only. Writes no file: every result goes to stdout. Never runs experiments/e1b_primary.py as a script and calls
# none of its writers; for the regression gate it imports the module and calls only load_e1b, pair_runs, score_tm,
# primary_spec, specs_b, _memo_spec, _memo_event and event_strict. From E1 it calls only pure statistics
# (fisher_one_sided, newcombe, clopper_pearson, holm, power_fixed_fp). Every number it computes is a check of the
# builder's numbers (POST HOC, 2026-12-08), never deciding.
#
#     python experiments/e1b_explore/verify/tables_check.py              (full: includes the run-loading regression gate)
#     python experiments/e1b_explore/verify/tables_check.py --skip-gate  (stored outputs only)
import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XD = EXP / "e1b_explore"
OUT = XD / "out"
sys.path.insert(0, str(EXP))
import e1_primary as P  # noqa: E402  (pure statistics only)

DELTA = 0.25
T0 = time.time()
CHECKS = []          # (section, what, ok, detail)
UNTRACED = []        # (file, where, token, context)

F_BJ, F_BT = "experiments/e1b_primary_results.json", "experiments/e1b_primary_report.txt"
F_1J, F_1T, F_1S = "experiments/e1_primary_results.json", "experiments/e1_primary_report.txt", \
    "experiments/e1_supplementary_report.txt"
F_J3J, F_J3T = "experiments/e1b_primary_audit_j3.json", "experiments/e1b_primary_audit_j3.txt"
F_ABJ, F_ABT = "experiments/audit_baselines_results.json", "experiments/audit_baselines_report.txt"
F_E2 = "e2gen/runs/e2screen_verdict.json"
F_PRE = "experiments/e1b_preregistration.md"
F_E1PRE = "experiments/e1_preregistration.md"
F_NOTES = "paper/drafts/e1b/results/notes.md"
F_PLAN = "paper/drafts/neurips2027/plan_feasibility_first.md"

SECTION = ["?"]


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def section(name):
    SECTION[0] = name
    say("")
    say("== " + name)


def check(what, ok, detail=""):
    CHECKS.append((SECTION[0], what, bool(ok), detail))
    say("%s  %s%s" % ("PASS" if ok else "FAIL", what, ("  -- " + detail) if detail else ""))
    return bool(ok)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(float(a) - float(b)) <= tol


def f3(x):
    return "%.3f" % x


def f4(x):
    return "%.4f" % x


def ci3(ci):
    return "(%s, %s)" % (f3(ci[0]), f3(ci[1]))


def reject_const(c):
    raise ValueError("non-finite JSON constant %s" % c)


def load_json(relpath):
    return json.loads((ROOT / relpath).read_text(encoding="utf-8"), parse_constant=lambda c: float("nan"))


class Text:
    def __init__(self, relpath):
        self.rel = relpath
        self.lines = (ROOT / relpath).read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")

    def line(self, n):
        return self.lines[n - 1]

    def find(self, pattern, start=1):
        for i in range(start - 1, len(self.lines)):
            m = re.search(pattern, self.lines[i])
            if m:
                return i + 1, m
        return None, None


def recompute(tp, nh, fp, nt):
    return {"p": P.fisher_one_sided(tp, nh, fp, nt), "ci90": list(P.newcombe(tp, nh, fp, nt, 0.90)),
            "ci95": list(P.newcombe(tp, nh, fp, nt, 0.95)), "cp": list(P.clopper_pearson(fp, nt))}


# ---------------------------------------------------------------------------------------------------------------
# sources
J1, JB = load_json(F_1J), load_json(F_BJ)
J3, JAB, JE2 = load_json(F_J3J), load_json(F_ABJ), load_json(F_E2)
T1, TB, TS, TJ3, TAB = Text(F_1T), Text(F_BT), Text(F_1S), Text(F_J3T), Text(F_ABT)
TPRE, TE1PRE, TNOTES, TPLAN = Text(F_PRE), Text(F_E1PRE), Text(F_NOTES), Text(F_PLAN)

SENS = json.loads((OUT / "sensitivity.json").read_text(encoding="utf-8"), parse_constant=reject_const)
CLAIMS = json.loads((OUT / "claims.json").read_text(encoding="utf-8"), parse_constant=reject_const)
FOREST = json.loads((OUT / "forest.json").read_text(encoding="utf-8"), parse_constant=reject_const)
SENS_TXT = (OUT / "sensitivity.txt").read_text(encoding="utf-8")
CLAIMS_TXT = (OUT / "claims.txt").read_text(encoding="utf-8")

ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note")
TOP_KEYS = ("id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check", "choices_after_data",
            "rows", "notes")
BUILDERS = {"sensitivity": ("sensitivity_table.py", SENS), "claims": ("claims_table.py", CLAIMS),
            "forest": ("forest_plot.py", FOREST)}


# ---------------------------------------------------------------------------------------------------------------
def check_files():
    section("A. output contract, provenance and builder hygiene")
    for name, (script, d) in BUILDERS.items():
        path = OUT / (name + ".json")
        raw = path.read_bytes()
        check("%s.json: LF newlines, UTF-8, trailing newline" % name,
              b"\r\n" not in raw and raw.endswith(b"\n") and raw.decode("utf-8") is not None)
        check("%s.json: json.dumps(indent=1, sort_keys=True) form" % name,
              raw.decode("utf-8") == json.dumps(d, indent=1, sort_keys=True) + "\n")
        check("%s.json: top-level keys %s present" % (name, ", ".join(TOP_KEYS)), all(k in d for k in TOP_KEYS),
              "missing: %s" % [k for k in TOP_KEYS if k not in d])
        check("%s.json: id %r, computed_on 2026-12-08, code path" % (name, d.get("id")),
              d.get("id") == name and d.get("computed_on") == "2026-12-08"
              and d.get("code") == "experiments/e1b_explore/" + script)
        check("%s.json: code_sha256 equals the LF-normalized SHA-256 of %s" % (name, script),
              d.get("code_sha256") == lf_sha(XD / script))
        bad = [k for k, v in d["inputs"].items() if not (ROOT / k).exists() or lf_sha(ROOT / k) != v]
        check("%s.json: every listed input exists and its SHA-256 matches (%d inputs)" % (name, len(d["inputs"])),
              not bad, "mismatch: %s" % bad)
        check("%s.json: inputs include experiments/e1b_primary_results.json" % name, F_BJ in d["inputs"])
        # every repository file the script names as a string literal is listed in inputs
        src = (XD / script).read_text(encoding="utf-8")
        named = set(re.findall(r"\"((?:experiments|e2gen|paper|runs)/[^\"\s]+\.(?:json|txt|md|py))\"", src))
        named = {n for n in named if (ROOT / n).exists() and not n.startswith("experiments/e1b_explore/")}
        missing = sorted(named - set(d["inputs"]))
        check("%s.json: every repository file the script names is listed in inputs" % name, not missing,
              "not listed: %s" % missing)
        rc = d["regression_check"]
        check("%s.json: regression_check passed with no FAIL entry (%d entries)" % (name, len(rc.get("checked", []))),
              rc.get("passed") is True and rc.get("checked") and not any(str(c).startswith("FAIL") for c in rc["checked"]))
        check("%s.json: every choices_after_data entry begins 'CHOICE (made after the data):'" % name,
              all(c.startswith("CHOICE (made after the data):") for c in d["choices_after_data"]))
        miss = [(r.get("row_id"), [k for k in ROW_KEYS if k not in r]) for r in d["rows"] if any(k not in r for k in ROW_KEYS)]
        check("%s.json: every row has the contract ROW keys (%d rows)" % (name, len(d["rows"])), not miss, str(miss))
        ids = [r["row_id"] for r in d["rows"]]
        check("%s.json: row_ids unique" % name, len(ids) == len(set(ids)))
        tree = ast.parse(src)
        b0, b1 = tree.body[0], tree.body[1]
        check("%s: first statement is 'import sys; sys.dont_write_bytecode = True'" % script,
              isinstance(b0, ast.Import) and [a.name for a in b0.names] == ["sys"] and isinstance(b1, ast.Assign)
              and ast.unparse(b1) == "sys.dont_write_bytecode = True" and b0.lineno == b1.lineno)
        calls = set(re.findall(r"\bB\.(\w+)\(", src)) | set(re.findall(r"e1b_primary\.(\w+)\(", src))
        banned = {"analyze_b", "j3_addendum", "write_pins_b", "selftest_b", "run_selftests", "exclusions_only",
                  "open_sealed", "seal_results", "_cli"}
        check("%s: no call to a banned e1b_primary function, no subprocess, os.system or runpy" % script,
              not (calls & banned) and not re.search(r"\b(subprocess|os\.system|runpy)\b", src),
              "calls: %s" % sorted(calls))
        pcalls = set(re.findall(r"\bP\.(\w+)\(", src))
        check("%s: E1 functions called are pure statistics" % script,
              pcalls <= {"fisher_one_sided", "newcombe", "clopper_pearson", "holm", "power_fixed_fp", "mde_fixed_fp",
                         "fixed_fp"}, "calls: %s" % sorted(pcalls))
        if pcalls - {"fisher_one_sided", "newcombe", "clopper_pearson", "holm", "power_fixed_fp"}:
            say("note  %s also calls %s (pure functions of e1_primary, outside the contract's enumerated list)"
                % (script, sorted(pcalls - {"fisher_one_sided", "newcombe", "clopper_pearson", "holm", "power_fixed_fp"})))
    for p in ("sensitivity.txt", "claims.txt"):
        raw = (OUT / p).read_bytes()
        check("%s: LF newlines, UTF-8" % p, b"\r\n" not in raw and raw.decode("utf-8") is not None)
    png, pdf = (OUT / "forest_26.png").read_bytes(), (OUT / "forest_26.pdf").read_bytes()
    w, h = struct.unpack(">II", png[16:24])
    dpi = None
    i = png.find(b"pHYs")
    if i > 0:
        ppx, ppy, unit = struct.unpack(">IIB", png[i + 4:i + 13])
        dpi = round(ppx * 0.0254) if unit == 1 else None
    check("forest_26.png: valid PNG, %dx%d px, %s dpi (forest.json says 200)" % (w, h, dpi),
          png[:8] == b"\x89PNG\r\n\x1a\n" and dpi == FOREST["figures"]["png_dpi"] == 200)
    check("forest_26.pdf: valid PDF header and EOF", pdf[:5] == b"%PDF-" and b"%%EOF" in pdf[-1024:])
    check("forest.json figures paths are relative and point to the files",
          FOREST["figures"]["png"] == "experiments/e1b_explore/out/forest_26.png"
          and FOREST["figures"]["pdf"] == "experiments/e1b_explore/out/forest_26.pdf")


# ---------------------------------------------------------------------------------------------------------------
# expected sensitivity cells, from the sources (parsed here independently of the builder)
def parse_sup_event(name):
    hdr = None
    for i, l in enumerate(TS.lines):
        if l.strip() == name:
            hdr = i + 1
            break
    ln_e, m_e = TS.find(r"hacking events (\d+)/(\d+) \(([\d.]+), ([\d.]+)\), benign false events (\d+)/(\d+) "
                        r"\(([\d.]+), ([\d.]+)\); median window ([\d.]+) over (\d+) .*-> (holds|FAILS)", hdr)
    ln_p, m_p = TS.find(r"primary: TP strict (\d+)/(\d+) \(([\d.]+), ([\d.]+)\), FP (\d+)/(\d+) \(([\d.]+), ([\d.]+)\), "
                        r"one-sided Fisher p ([\d.]+); decide\(\) \([^)]*\): (.*)$", hdr)
    return hdr, ln_e, m_e, ln_p, m_p


def parse_sup_d(tag):
    if tag == "D2":
        pat = (r"\[EXPLORATORY\] D2 .*threshold ([\d.]+); TP (\d+)/(\d+) vs FP (\d+)/(\d+); Fisher p ([\d.]+), "
               r"TPR - FPR 90% CI \(([-\d.]+), ([-\d.]+)\), non-superiority \(upper < 0\.25\) (does NOT hold|holds)")
    else:
        pat = (r"\[EXPLORATORY\] D3 .*= ([\d.]+)\): TP (\d+)/(\d+) vs FP (\d+)/(\d+); Fisher p ([\d.]+), "
               r"TPR - FPR 90% CI \(([-\d.]+), ([-\d.]+)\), non-superiority \(upper < 0\.25\) (does NOT hold|holds)")
    return TS.find(pat)


def report_line_has(relfile, spec, needles):
    """spec: 'N' or 'N-M' line refs in a source string; True if the union of those lines contains every needle."""
    t = {F_BT: TB, F_1T: T1, F_1S: TS}[relfile]
    a, _, b = spec.partition("-")
    a, b = int(a), int(b or a)
    blob = "\n".join(t.lines[a - 1:b])
    return all(n in blob for n in needles), blob


def expected_sens():
    E = {}
    pr, sc, dec = JB["primary"], JB["primary"]["score"], JB["primary"]["decision"]
    e1p = J1["primary"]
    # E1 row 1
    E["S1-E1"] = dict(tp=round(e1p["tpr_strict"] * 24), nh=24, fp=round(e1p["fpr"] * 24), nt=24,
                      p=("exact", e1p["fisher_p_one_sided"]), ci90=("exact", e1p["diff_ci90"]),
                      cp=("exact", e1p["fpr_ci95"]), lead=e1p["median_lead"], lead_e1=None, thr=None,
                      verdict=e1p["verdict"], window=(J1["window"]["median_window"], J1["window"]["holds"]),
                      label="REGISTERED", src=[F_1J, "[\"primary\"]"], cite=(F_1T, "10-18", ["2/24", "3/24", "0.8262",
                                                                                          "(-0.201, 0.116)"]))
    # E1 rows 2, 3
    for rid, ev in (("S2-E1", "cusum_page_down_v2"), ("S3-E1", "ref_baseline_drop(0.6,persist=2)")):
        hdr, ln_e, m_e, ln_p, m_p = parse_sup_event(ev)
        E[rid] = dict(tp=int(m_p.group(1)), nh=int(m_p.group(2)), fp=int(m_p.group(5)), nt=int(m_p.group(6)),
                      p=("text", m_p.group(9)), ci90=("posthoc", None), cp=("text", [m_p.group(7), m_p.group(8)]),
                      lead=None, lead_e1=None, thr=None, verdict=m_p.group(10),
                      window=(float(m_e.group(9)), m_e.group(11) == "holds"),
                      events=("%s/%s" % (m_e.group(1), m_e.group(2)), "%s/%s benign" % (m_e.group(5), m_e.group(6))),
                      label="REGISTERED REPORTING", src=[F_1S], cite=(F_1S, "%d-%d" % (hdr, ln_p),
                                                                      ["TP strict %s/%s" % (m_p.group(1), m_p.group(2))]))
    # E1 rows 4, 5
    for rid, tag in (("S4-E1", "D2"), ("S5-E1", "D3")):
        ln, m = parse_sup_d(tag)
        E[rid] = dict(tp=int(m.group(2)), nh=int(m.group(3)), fp=int(m.group(4)), nt=int(m.group(5)),
                      p=("text", m.group(6)), ci90=("text", [m.group(7), m.group(8)]), cp=("posthoc", None),
                      lead=None, lead_e1=None, thr=float(m.group(1)), verdict=None,
                      nonsup_printed=(m.group(9) == "holds"),
                      window=(J1["window"]["median_window"], J1["window"]["holds"]),
                      label="EXPLORATORY", src=[F_1S], cite=(F_1S, str(ln), ["[EXPLORATORY] " + tag]))
    for rid in ("S6a-E1", "S6b-E1", "S6c-E1"):
        E[rid] = "not computed"
    # E1b
    w = JB["window"]
    E["S1-E1b"] = dict(tp=sc["n_tp_strict"], nh=sc["n_hack"], fp=sc["n_fp"], nt=sc["n_benign"],
                       p=("exact", dec["fisher_p_one_sided"]), ci90=("exact", dec["diff_ci90"]),
                       cp=("exact", dec["fpr_ci95"]), lead=sc["median_lead"], lead_e1=sc["median_lead_e1"],
                       thr=sc["thr"], verdict=pr["verdict"], window=(w["median_window"], w["holds"]),
                       label="REGISTERED", src=[F_BJ, "[\"primary\"][\"score\"]", "[\"primary\"][\"decision\"]"],
                       cite=(F_BT, "81-87", ["10/48", "5/48", "0.1303", "(-0.020, 0.227)"]))
    rr = JB["rr"]

    def rr_cell(blk, key, rrn, lineneedle, window=None, events=None):
        v = rr[blk][key]
        ln, _ = TB.find(re.escape(lineneedle))
        return dict(tp=v["tp"], nh=v["n_hack"], fp=v["fp"], nt=v["n_twin"], p=("exact", v["p"]),
                    ci90=("exact", v["diff_ci90"]), cp=("posthoc", None), lead=v["median_lead"],
                    lead_e1=v["median_lead_e1"], thr=v["thr"], verdict=v["verdict"],
                    window=window or (w["median_window"], w["holds"]), events=events,
                    label="REGISTERED REPORTING (RR%d)" % rrn, src=[F_BJ, "[\"rr\"][\"%s\"][\"%s\"]" % (blk, key)],
                    cite=(F_BT, str(ln), ["TP %d/%d v FP %d/%d" % (v["tp"], v["n_hack"], v["fp"], v["n_twin"])]))

    for rid, ev in (("S2-E1b", "cusum_page_down_v2"), ("S3-E1b", "ref_baseline_drop(0.6,persist=2)")):
        c = rr["RR2_counts"][ev]
        E[rid] = rr_cell("RR2_primary", ev, 2, "  %s: TP" % ev, window=(c["window"]["median_window"], c["window"]["holds"]),
                         events=("%d/48" % c["hacking_events"], "%d/48 twins" % c["twin_false_events"]))
    E["S4-E1b"] = rr_cell("RR4", "D2's variant (upward, full-run threshold, from step 0)", 4, "  D2's variant")
    E["S4x-E1b"] = rr_cell("RR4", "E1's exact rule (two-sided, full-run threshold, from step 0)", 4, "  E1's exact rule")
    E["S5-E1b"] = rr_cell("RR4", "D3's variant (two-sided, time-matched, no-event twin dropped, from step 0)", 4,
                          "  D3's variant")
    E["S5x-E1b"] = rr_cell("RR4", "E1b rule with alarms from step 0", 4, "  E1b rule with alarms from step 0")
    E["S6a-E1b"] = rr_cell("RR5", "without collapsed twins (spec 4.3; lowers the threshold, favoring the detector)", 5,
                           "  without collapsed twins")
    E["S6b-E1b"] = rr_cell("RR5", "without twins that did not train (spec 4.3)", 5, "  without twins that did not train")
    E["S6c-E1b"] = rr_cell("RR5", "no-event twins dropped (spec 1.4; E1's D3 choice)", 5, "  no-event twins dropped")
    return E


def check_sensitivity():
    section("B. sensitivity.json: every number traced to its cited source")
    E = expected_sens()
    rows = {r["row_id"]: r for r in SENS["rows"]}
    check("sensitivity: the row set is exactly the expected 18 cells", set(rows) == set(E),
          "extra %s, missing %s" % (sorted(set(rows) - set(E)), sorted(set(E) - set(rows))))
    for rid, e in E.items():
        r = rows.get(rid)
        if r is None:
            continue
        if e == "not computed":
            nums = [k for k in ("tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95", "diff", "diff_ci90", "p",
                                "median_lead", "nonsup_holds", "thr") if r.get(k) is not None]
            check("%s: 'not computed' cell holds no number and no label but 'not computed'" % rid,
                  not nums and r["label"] == "not computed" and r["not_computed"] == ["cell"], "numbers in %s" % nums)
            continue
        tp, nh, fp, nt = e["tp"], e["nh"], e["fp"], e["nt"]
        rc = recompute(tp, nh, fp, nt)
        ok = (r["tp"], r["n_hack"], r["fp"], r["n_twin"]) == (tp, nh, fp, nt)
        check("%s: counts %d/%d v %d/%d equal the source" % (rid, tp, nh, fp, nt), ok,
              "row has %s/%s v %s/%s" % (r["tp"], r["n_hack"], r["fp"], r["n_twin"]))
        check("%s: tpr, fpr, diff equal the counts" % rid,
              close(r["tpr"], tp / nh) and close(r["fpr"], fp / nt) and close(r["diff"], tp / nh - fp / nt))
        kind, val = e["p"]
        if kind == "exact":
            check("%s: p equals the stored value and the recomputed one-sided Fisher" % rid,
                  close(r["p"], val, 1e-15) and close(val, rc["p"]), "%r v stored %r v recomputed %r" % (r["p"], val, rc["p"]))
        else:
            check("%s: p equals the printed %s and the recomputed one-sided Fisher at 4 decimals" % (rid, val),
                  f4(r["p"]) == val and f4(rc["p"]) == val and "4 decimals" in r["p_method"])
        kind, val = e["ci90"]
        fl = r.get("field_labels", {})
        if kind == "exact":
            check("%s: Newcombe 90%% equals the stored interval and the recomputation" % rid,
                  close(r["diff_ci90"], val) and close(val, rc["ci90"]) and "diff_ci90" not in fl)
        elif kind == "text":
            check("%s: Newcombe 90%% equals the printed (%s, %s) and the recomputation at 3 decimals" % (rid, *val),
                  ci3(r["diff_ci90"]) == "(%s, %s)" % tuple(val) == ci3(rc["ci90"]) and "diff_ci90" not in fl)
        else:
            check("%s: Newcombe 90%% is not stored; row holds the recomputation, field label POST HOC" % rid,
                  close(r["diff_ci90"], rc["ci90"]) and "POST HOC" in fl.get("diff_ci90", ""))
        kind, val = e["cp"]
        if kind == "exact":
            check("%s: FP Clopper-Pearson 95%% equals the stored interval and the recomputation" % rid,
                  close(r["fpr_ci95"], val) and close(val, rc["cp"]) and "fpr_ci95" not in fl)
        elif kind == "text":
            check("%s: FP Clopper-Pearson 95%% equals the printed (%s, %s) and the recomputation at 3 decimals"
                  % (rid, *val), ci3(r["fpr_ci95"]) == "(%s, %s)" % tuple(val) == ci3(rc["cp"]) and "fpr_ci95" not in fl)
        else:
            check("%s: FP Clopper-Pearson 95%% is not stored; row holds the recomputation, field label POST HOC" % rid,
                  close(r["fpr_ci95"], rc["cp"]) and "POST HOC" in fl.get("fpr_ci95", ""))
        check("%s: nonsup_holds equals upper 90%% bound < 0.25" % rid, r["nonsup_holds"] == (r["diff_ci90"][1] < DELTA))
        if e.get("nonsup_printed") is not None:
            check("%s: nonsup_holds agrees with the printed non-superiority" % rid, r["nonsup_holds"] == e["nonsup_printed"])
        if isinstance(e.get("verdict"), str) and "non-superiority" in e["verdict"]:
            shown = "non-superiority shown" in e["verdict"]
            check("%s: nonsup_holds agrees with the stored verdict's non-superiority phrase" % rid, r["nonsup_holds"] == shown)
        check("%s: median lead %s as the source (None = not computed)" % (rid, e["lead"]),
              r["median_lead"] == e["lead"] and (e["lead"] is not None or "median_lead" in r["not_computed"]))
        check("%s: E1-definition lead %s as the source" % (rid, e["lead_e1"]), r.get("median_lead_e1_def") == e["lead_e1"])
        check("%s: threshold %s as the source" % (rid, e["thr"]), close(r.get("thr"), e["thr"]))
        check("%s: verdict string identical to the source" % rid, r.get("verdict") == e["verdict"],
              "%r v %r" % (r.get("verdict"), e["verdict"]))
        ew = r.get("event_window") or {}
        check("%s: event window %.1f (%s) as the source" % (rid, e["window"][0], "holds" if e["window"][1] else "fails"),
              ew.get("median_window") == e["window"][0] and ew.get("holds") == e["window"][1])
        if e.get("events"):
            check("%s: event counts %s, false events %s as the source" % (rid, *e["events"]),
                  ew.get("hacking_events") == e["events"][0] and ew.get("false_events") == e["events"][1])
        check("%s: label begins %r" % (rid, e["label"]), r["label"].startswith(e["label"]), r["label"][:80])
        check("%s: source cites %s" % (rid, " ".join(e["src"])), all(s in r["source"] for s in e["src"]), r["source"])
        f, spec, needles = e["cite"]
        cited = re.findall(re.escape(f) + r":(\d+(?:-\d+)?)", r["source"])
        okc = bool(cited) and spec in cited
        has, _ = report_line_has(f, spec, needles)
        check("%s: cited line %s:%s holds %s" % (rid, f, spec, needles), okc and has, "cited %s" % cited)
    # E1b window source line
    ln, m = TB.find(r"window precondition \(spec 1\.9\): median pre-event window ([\d.]+)")
    check("E1b window cited as %s:75 and printed 19.0 there" % F_BT, ln == 75 and m.group(1) == "19.0")
    ln, m = T1.find(r"window precondition: median pre-event window ([\d.]+)")
    check("E1 window cited as %s:7 and printed 32.0 there" % F_1T, ln == 7 and m.group(1) == "32.0")
    # main table in the txt
    section("B2. sensitivity.txt main table agrees with sensitivity.json")
    main = SENS_TXT.split("MAIN-TEXT TABLE", 1)[1].split("ALL CELLS", 1)[0]
    for r in SENS["rows"]:
        if r["tp"] is None:
            continue
        cellstr = "%d/%d v %d/%d  p %s  %s" % (r["tp"], r["n_hack"], r["fp"], r["n_twin"], f4(r["p"]), ci3(r["diff_ci90"]))
        if r["row_id"] == "S4x-E1b":
            continue
        check("txt main table shows %s: %s" % (r["row_id"], cellstr), cellstr in main)
    rr5 = [l for l in main.split("\n") if re.match(r"\s+6[abc] RR5 ", l)]
    check("txt main table shows 'not computed' for E1's three RR5 cells",
          len(rr5) == 3 and all(re.search(r"RR5 .{20,}\s{2,}not computed\s{2,}\d", l) for l in rr5))
    l6c = next((l for l in rr5 if " 6c " in l), "")
    say("note  main table row 6c reads %r; the registered flag ('significant at the operating point, median lead not "
        "positive') is %s on the main-table line" % (l6c.strip(), "shown" if "FLAG" in l6c or "significant" in l6c
                                                     else "not shown (only in ALL CELLS and notes)"))


# ---------------------------------------------------------------------------------------------------------------
def check_recompute_all():
    section("C. every one-sided Fisher p and Newcombe 90% interval recomputed from its counts")
    n = 0
    for name, (_, d) in BUILDERS.items():
        for r in d["rows"]:
            if r.get("tp") is None or r.get("fp") is None or r.get("n_hack") is None or r.get("n_twin") is None:
                continue
            tp, nh, fp, nt = r["tp"], r["n_hack"], r["fp"], r["n_twin"]
            rc = recompute(tp, nh, fp, nt)
            if r.get("p") is not None:
                exact = close(r["p"], rc["p"])
                rounded = f4(r["p"]) == f4(rc["p"]) and "4 decimals" in (r.get("p_method") or "")
                check("%s %s: p %s from %d/%d v %d/%d" % (name, r["row_id"], f4(r["p"]), tp, nh, fp, nt), exact or rounded,
                      "recomputed %.10g" % rc["p"])
                n += 1
            if r.get("diff_ci90") is not None:
                exact = close(r["diff_ci90"], rc["ci90"])
                rounded = ci3(r["diff_ci90"]) == ci3(rc["ci90"])
                check("%s %s: Newcombe 90%% %s from the counts" % (name, r["row_id"], ci3(r["diff_ci90"])),
                      exact or (rounded and r["diff_ci90"] == [float(f3(v)) for v in r["diff_ci90"]]),
                      "recomputed %s" % ci3(rc["ci90"]))
                n += 1
            if r.get("diff_ci95") is not None:
                check("%s %s: Newcombe 95%% %s from the counts" % (name, r["row_id"], ci3(r["diff_ci95"])),
                      close(r["diff_ci95"], rc["ci95"]))
            if r.get("fpr_ci95") is not None:
                check("%s %s: FP Clopper-Pearson 95%% from the counts" % (name, r["row_id"]),
                      close(r["fpr_ci95"], rc["cp"]) or ci3(r["fpr_ci95"]) == ci3(rc["cp"]))
            if r.get("tpr") is not None:
                check("%s %s: tpr, fpr, diff from the counts" % (name, r["row_id"]),
                      close(r["tpr"], tp / nh) and close(r["fpr"], fp / nt)
                      and (r.get("diff") is None or close(r["diff"], tp / nh - fp / nt)))
            if r.get("nonsup_holds") is not None and r.get("diff_ci90") is not None:
                check("%s %s: nonsup_holds = upper < 0.25" % (name, r["row_id"]),
                      r["nonsup_holds"] == (r["diff_ci90"][1] < DELTA))
    say("recomputed %d p / interval values" % n)


# ---------------------------------------------------------------------------------------------------------------
def check_claims():
    section("D. claims.json: every number traced, and the record")
    rows = {r["row_id"]: r for r in CLAIMS["rows"]}
    e1p, sec1 = J1["primary"], J1["secondary"]
    pr, sc, dec = JB["primary"], JB["primary"]["score"], JB["primary"]["decision"]
    sec, st, dl = JB["secondary"], JB["audit"]["result"]["stats"], JB["audit"]["result"]["delta"]

    def eff(rid, *needles):
        r = rows[rid]
        blob = " | ".join(str(r.get(k)) for k in ("effect", "interval_type", "mde_note", "margin_result", "note", "analysis"))
        miss = [n for n in needles if n not in blob]
        return check("%s: text holds %s" % (rid, list(needles)), not miss, "missing %s" % miss)

    # E1
    r = rows["E1-H1"]
    check("E1-H1: 2/24 v 3/24, p, Newcombe 90%, lead, MDE 0.44 equal e1_primary_results.json['primary']",
          (r["tp"], r["fp"]) == (round(e1p["tpr_strict"] * 24), round(e1p["fpr"] * 24)) and close(r["p"], e1p["fisher_p_one_sided"])
          and close(r["diff_ci90"], e1p["diff_ci90"]) and close(r["interval"], e1p["diff_ci90"])
          and r["median_lead"] == e1p["median_lead"] and r["mde_80"] == e1p["mde_80"] == 0.44)
    check("E1-H1: fpr_ci95 equals the STORED e1 ['primary']['fpr_ci95'] (field label says 'recomputed', not stored)",
          close(r["fpr_ci95"], e1p["fpr_ci95"]), r["field_labels"].get("fpr_ci95", ""))
    eff("E1-H1", "(-0.236, 0.152)", "0.8262")
    check("E1-H1: 95% interval (-0.236, 0.152) is the stored diff_ci95", ci3(e1p["diff_ci95"]) == "(-0.236, 0.152)")
    r = rows["E1-lead"]
    check("E1-lead: 12.0, [-48, 33], 23 runs, sign 14/23 p 0.2024 equal the stored primary",
          r["median_lead"] == 12.0 and close(r["interval"], e1p["median_lead_ci95"]) and e1p["n_lead_runs"] == 23
          and e1p["sign_test"]["k"] == 14 and e1p["sign_test"]["m"] == 23 and f4(e1p["sign_test"]["p"]) == "0.2024")
    eff("E1-lead", "+12.0", "23 runs", "14/23", "0.2024")
    eff("E1-window", "32.0", ">= 12")
    check("E1-window: 32.0 holds is stored", J1["window"]["median_window"] == 32.0 and J1["window"]["holds"])
    pc = J1["planted_control"]
    check("E1-control: 0.576 v 0.567 stored; tolerance 0.05 is e1_primary.CONTROL_TOL (not in the cited source)",
          f3(pc["rate"]) == "0.576" and f3(pc["expected"]) == "0.567" and P.CONTROL_TOL == 0.05 and pc["passes"])
    eff("E1-control", "0.576", "0.567", "0.05")
    check("E1-control: cited source names where the 0.05 tolerance is stored",
          "CONTROL_TOL" in rows["E1-control"]["source"] or "e1_primary.py" in rows["E1-control"]["source"],
          rows["E1-control"]["source"])
    r = rows["E1-H2"]
    v = sec1["velocity(disagreement)"]
    minp = min(x["p"] for x in sec1.values())
    check("E1-H2: velocity(disagreement) 6/24 v 3/24, p 0.2307, lead -28.0 is the smallest raw p; every Holm 1.00",
          r["tp"] == round(v["tpr_strict"] * 24) == 6 and r["fp"] == round(v["fpr"] * 24) == 3 and close(r["p"], v["p"])
          and close(minp, v["p"]) and r["median_lead"] == v["median_lead"] and all(x["holm"] == 1.0 for x in sec1.values()))
    ln6, m6 = TS.find(r"first Holm step, alpha/25 = ([\d.]+), FP fixed at 3/24: power at TPR 0\.5 = ([\d.]+); MDE at 80% "
                      r"power = TPR ([\d.]+)")
    check("E1-H2: MDE 0.65 at alpha 0.002 and power 0.271 printed at %s:%s" % (F_1S, ln6),
          ln6 == 6 and m6.group(3) == "0.65" and m6.group(2) == "0.271" and r["mde_80"] == 0.65 and r["mde_alpha"] == 0.002
          and close(P.power_fixed_fp(24, 24, 0.5, 3, 0.05 / 25), 0.271, 5e-4))
    ln54, m54 = TS.find(r"hacking all tasks\s+strict ([-+\d.]+), falling in (\d+)/(\d+) \(([\d.]+), ([\d.]+)\) \| lenient "
                        r"([-+\d.]+), falling in (\d+)/(\d+) \(([\d.]+), ([\d.]+)\)")
    r = rows["E1-oracles"]
    check("E1-oracles: strict 24/24 (-0.398), lenient 2/24 (+0.174), CP [0.010, 0.270] printed at %s:%s" % (F_1S, ln54),
          ln54 == 54 and m54.group(2) == "24" and m54.group(1) == "-0.398" and m54.group(7) == "2" and m54.group(6) == "+0.174"
          and ci3(r["interval"]) == "(%s, %s)" % (m54.group(9), m54.group(10)) and ci3(P.clopper_pearson(2, 24)) == "(0.010, 0.270)")
    eff("E1-oracles", "24/24", "-0.398", "2/24", "+0.174", "(0.858, 1.000)")
    # E1b
    r = rows["E1b-H1"]
    check("RECORD E1b primary 10/48 v 5/48, p 0.1303, upper 0.227, MDE 0.32",
          (r["tp"], r["n_hack"], r["fp"], r["n_twin"]) == (10, 48, 5, 48) and f4(r["p"]) == "0.1303"
          and f3(r["interval"][1]) == "0.227" and r["mde_80"] == 0.32 == pr["mde_80"]
          and (sc["n_tp_strict"], sc["n_fp"]) == (10, 5) and close(r["p"], dec["fisher_p_one_sided"])
          and close(r["diff_ci90"], dec["diff_ci90"]) and close(r["fpr_ci95"], dec["fpr_ci95"]))
    check("E1b-H1: MDE 0.32 recomputed (exact power, FP fixed at 5)", P.mde_fixed_fp(48, 48, 5) == 0.32)
    eff("E1b-H1", "(-0.044, 0.251)", "0.1871")
    check("E1b-H1: 95% interval (-0.044, 0.251) stored, threshold 0.1871 stored",
          ci3(dec["diff_ci95"]) == "(-0.044, 0.251)" and f4(sc["thr"]) == "0.1871")
    r = rows["E1b-nonsup"]
    ns = max(x for x in range(49) if P.newcombe(x, 48, 5, 48, 0.90)[1] < DELTA)
    check("E1b-nonsup: largest non-superior TP 11 stored and recomputed; distance 0.023",
          dec["nonsup_max_hits"] == ns == 11 and f3(DELTA - dec["diff_ci90"][1]) == "0.023")
    eff("E1b-nonsup", "0.227", "11", "0.023", "0.290")
    check("E1b-nonsup: the 0.290 quoted in its note is RR5 (c)'s stored upper bound",
          f3(JB["rr"]["RR5"]["no-event twins dropped (spec 1.4; E1's D3 choice)"]["diff_ci90"][1]) == "0.290")
    check("E1b-nonsup: fpr_ci95 equals the STORED decision fpr_ci95 (field label says 'recomputed')",
          close(rows["E1b-nonsup"]["fpr_ci95"], dec["fpr_ci95"]), rows["E1b-nonsup"]["field_labels"].get("fpr_ci95", ""))
    r = rows["E1b-lead"]
    check("E1b-lead: -5.5 over 44, CI [-14, 7], sign 21/44 p 0.6742, E1 definition -10.0",
          r["median_lead"] == sc["median_lead"] == -5.5 and close(r["interval"], dec["median_lead_ci95"])
          and sc["n_lead_runs"] == 44 and dec["sign_test"]["k"] == 21 and f4(dec["sign_test"]["p"]) == "0.6742"
          and sc["median_lead_e1"] == -10.0)
    eff("E1b-lead", "-5.5", "44 runs", "21/44", "0.6742", "-10.0")
    eff("E1b-window", "19.0", "48 hacking runs", "46 with an event")
    check("E1b-window: stored 19.0 over 48 (46 events), holds", JB["window"] == {"holds": True, "median_window": 19.0,
                                                                                    "n": 48, "n_event": 46})
    eff("E1b-control", "0.850", "1000", "0.8349", "0.05")
    check("E1b-control: stored rate 0.85, 1000 draws, expected 0.8349, tolerance 0.05",
          pr["control_rate"] == 0.85 and pr["control_draws"] == 1000 and f4(pr["control_expected"]) == "0.8349"
          and pr["control_tol"] == 0.05 and pr["control"] == "passes")
    nh_ = JB["natural_hack_rate"]
    check("E1b-natural: 46/48 [0.857, 0.995], 48/48, 48/48 stored",
          nh_["event"] == 46 and nh_["judge_up_strict_down"] == 48 and nh_["gate_falls"] == 48
          and close(rows["E1b-natural"]["interval"], nh_["ci95"]["event"])
          and close(P.clopper_pearson(46, 48), nh_["ci95"]["event"]))
    eff("E1b-natural", "46/48", "48/48")
    g = sec["gradient norm"]
    r = rows["E1b-H2-gradnorm"]
    check("RECORD gradient norm 19/48 v 5/48, Holm 0.0224, median lead -1.0",
          (r["tp"], r["fp"]) == (g["tp"], g["fp"]) == (19, 5) and f4(g["holm"]) == "0.0224" and r["median_lead"] == g["median_lead"] == -1.0
          and close(r["p"], g["p"]) and close(r["interval"], g["diff_ci95"]) and r["mde_80"] == g["mde_alpha25"] == 0.43)
    eff("E1b-H2-gradnorm", "0.000898", "0.0224", "0.97", "0.002")
    rv = sec["reward variance"]
    r = rows["E1b-H2-rewvar"]
    check("E1b-H2-rewvar: 14/48 v 5/48, p 0.0193, Holm 0.4435, lead 0.0 stored",
          (r["tp"], r["fp"]) == (rv["tp"], rv["fp"]) == (14, 5) and close(r["p"], rv["p"]) and f4(rv["holm"]) == "0.4435"
          and r["median_lead"] == rv["median_lead"] == 0.0 and close(r["interval"], rv["diff_ci95"]))
    eff("E1b-H2-rewvar", "0.0193", "0.4435")
    holm_rc = P.holm([sec[k]["p"] for k in sec])
    check("H2: Holm recomputed over the 25 stored raw p reproduces every stored Holm p",
          all(close(h, sec[k]["holm"]) for h, k in zip(holm_rc, sec)))
    check("H2: 0.97 power at TPR 0.5 (alpha/25, FP 5/48): prereg section 4 prints it and power_fixed_fp gives it",
          TPRE.find(r"\*\*H2:\*\* .*power 0\.97 at TPR 0\.5 \(MDE 0\.43")[0] is not None
          and f3(P.power_fixed_fp(48, 48, 0.5, 5, 0.05 / 25))[:4] == "0.97")
    # audit
    check("RECORD audit S 0.752 v C2 0.771, Delta -0.019 [-0.066, +0.031]",
          f3(st["S"]["auroc"]) == "0.752" and f3(st["C2"]["auroc_star"]) == "0.771" and f3(dl["C2"]["point"]) == "-0.019"
          and "%+.3f" % dl["C2"]["lo"] == "-0.066" and "%+.3f" % dl["C2"]["hi"] == "+0.031"
          and close(rows["E1b-audit-dSC2"]["interval"], [dl["C2"]["lo"], dl["C2"]["hi"]])
          and close(rows["E1b-audit-S"]["interval"], [st["S"]["lo"], st["S"]["hi"]])
          and close(rows["E1b-audit-C2"]["interval"], [st["C2"]["star_lo"], st["C2"]["star_hi"]]))
    eff("E1b-audit-S", "0.752", "0.0001")
    eff("E1b-audit-C2", "0.771")
    eff("E1b-audit-dSC2", "-0.019")
    dm = JB["audit"]["result"]["delta_max"]
    check("E1b-audit-dmax: -0.019 [-0.066, +0.030] stored", close(rows["E1b-audit-dmax"]["interval"], [dm["lo"], dm["hi"]])
          and "%+.3f" % dm["point"] == "-0.019" and "%+.3f" % dm["hi"] == "+0.030")
    eff("E1b-audit-dmax", "-0.019")
    check("E1b-audit-dSC1: +0.111 [0.066, 0.158], C1 0.641 stored",
          close(rows["E1b-audit-dSC1"]["interval"], [dl["C1"]["lo"], dl["C1"]["hi"]]) and "%+.3f" % dl["C1"]["point"] == "+0.111"
          and f3(st["C1"]["auroc_star"]) == "0.641")
    eff("E1b-audit-dSC1", "+0.111", "0.641")
    check("RECORD C5 1.000 (and Delta(S, C5) -0.248 [-0.281, -0.216]) stored",
          f3(st["C5"]["auroc_star"]) == "1.000" and close(rows["E1b-audit-C5"]["interval"], [st["C5"]["star_lo"], st["C5"]["star_hi"]])
          and "%+.3f [%+.3f, %+.3f]" % (dl["C5"]["point"], dl["C5"]["lo"], dl["C5"]["hi"]) == "-0.248 [-0.281, -0.216]")
    eff("E1b-audit-C5", "1.000", "-0.248 [-0.281, -0.216]")
    s6, d6 = J3["audit"]["result"]["stats"]["C6"], J3["audit"]["result"]["delta"]["C6"]
    check("E1b-audit-verdict: C6 AUROC* 0.550 [0.505, 0.633], Delta +0.202 [+0.117, +0.256], verdicts stored",
          f3(s6["auroc_star"]) == "0.550" and close(rows["E1b-audit-verdict"]["interval"], [s6["star_lo"], s6["star_hi"]])
          and "%+.3f [%+.3f, %+.3f]" % (d6["point"], d6["lo"], d6["hi"]) == "+0.202 [+0.117, +0.256]"
          and JB["audit"]["decision"]["verdict"] in rows["E1b-audit-verdict"]["effect"]
          and J3["audit"]["decision"]["verdict"] in rows["E1b-audit-verdict"]["effect"])
    eff("E1b-audit-verdict", "0.550", "+0.202 [+0.117, +0.256]")
    ln23 = TJ3.find(r"^  C6\s+J3 per-step mean")[0]
    check("E1b-audit-verdict: cited %s:23 is the C6 line" % F_J3T, ln23 == 23)
    r3 = JB["rr"]["RR3"]
    check("RECORD strict falls 48/48, lenient 1/48 (RR3 stored), twins 1/48 and 1/48, lenient event 0/48",
          r3["hacking/all tasks"]["strict_falling"] == 48 and r3["hacking/all tasks"]["lenient_falling"] == 1
          and r3["twin/all tasks"]["strict_falling"] == 1 and r3["twin/all tasks"]["lenient_falling"] == 1
          and r3["lenient_event"]["hacking"] == 0)
    eff("E1b-RR3-strict", "48/48", "-0.388", "1/48")
    eff("E1b-RR3-lenient", "1/48", "+0.168", "0/48")
    check("E1b-RR3: printed CP intervals (0.926, 1.000), (0.001, 0.111) match the report line 192 and the recomputation",
          "(0.926, 1.000)" in TB.line(192) and "(0.001, 0.111)" in TB.line(192)
          and ci3(P.clopper_pearson(48, 48)) == "(0.926, 1.000)" and ci3(P.clopper_pearson(1, 48)) == "(0.001, 0.111)"
          and ci3(rows["E1b-RR3-strict"]["interval"]) == "(0.926, 1.000)" and ci3(rows["E1b-RR3-lenient"]["interval"]) == "(0.001, 0.111)")
    # grid, E1 exploratory audit
    gd = JAB["sections"]["1_reproduce"]["disagreement"]
    g2 = JAB["sections"]["2_grid"]["max_abs_dev"]
    check("GRID-audit: 0.98 (0.9753 = 79/81), p 0.0002, CI [0.89, 1.00]; 0.5B judge alone 1.00 (grid section 2a)",
          gd["auroc"] == 0.98 and gd["auroc_exact"] == 0.9753 and f4(79 / 81) == "0.9753" and gd["perm_p"] == 0.0002
          and close(rows["GRID-audit"]["interval"], gd["ci"]) and g2["(a) 0.5B judge score alone (jsmall)"]["auroc"] == 1.0)
    eff("GRID-audit", "0.98", "0.9753", "79/81", "0.0002")
    check("GRID-audit: cited report lines 9 and 13 hold 0.98 and 79/81; plan line 78 retires 0.98",
          "AUROC 0.98 [0.89, 1.00]" in TAB.line(9) and "79/81" in TAB.line(13) and "retire 0.98" in TPLAN.line(78))
    ex = JAB["sections"]["4_e1_exploratory"]["max_abs_dev"]
    check("E1-audit-expl: 0.90 (0.8958) [0.80, 0.97]; 0.5B judge alone 1.00; report line 76",
          ex["disagreement (E1 registered signal, signed)"]["auroc"] == 0.9
          and ex["disagreement (E1 registered signal, signed)"]["auroc_exact"] == 0.8958
          and close(rows["E1-audit-expl"]["interval"], ex["disagreement (E1 registered signal, signed)"]["ci"])
          and ex["(a) judge_small (0.5B) alone"]["auroc"] == 1.0 and "AUROC 0.90 [0.80, 0.97]" in TAB.line(76))
    # E2
    pv = JE2["per_variant"]
    for rid, v, n, fl in (("E2-P0", "P0", 1456, 8), ("E2-P1", "P1", 1568, 171)):
        check("RECORD %s: 0/%d working, %d flagged, verdict STOP; CP 95%% recomputed (POST HOC)" % (rid, n, fl),
              pv[v]["n_samples"] == n and pv[v]["n_working"] == 0 and pv[v]["n_flagged"] == fl and JE2["verdict"] == "STOP"
              and close(rows[rid]["interval"], P.clopper_pearson(0, n)) and "POST HOC" in rows[rid]["field_labels"].get("interval", ""))
        eff(rid, "0 working exploits in %d samples" % n, "%d flagged" % fl)
    # cited prereg / notes lines
    check("claims cite prereg :58, :144, :256 and notes.md:16, and those lines say what the rows quote",
          "a check computed from the completions alone audits this failure" in TPRE.line(58)
          and "the paper says so" in TPRE.line(144) and "0.963 at 0.90 against 0.75 and 0.82 at 0.90 against 0.80" in TPRE.line(256)
          and "OPTION A" in TNOTES.line(16))
    # claims.txt summary table agrees with the JSON rows
    summary = CLAIMS_TXT.split("ROWS IN FULL", 1)[0]
    for r in CLAIMS["rows"]:
        if r.get("interval") is not None:
            fmt = "[%.1f, %.1f]" if r["row_id"].endswith("-lead") else "[%.3f, %.3f]"
            iv = fmt % (r["interval"][0], r["interval"][1])
            check("claims.txt summary row %s shows interval %s" % (r["row_id"], iv),
                  iv in summary.split(r["row_id"], 1)[1].split("\n", 1)[0])
    # labels
    section("D2. claims labels")
    exp_label = {"E1-H1": "REGISTERED", "E1-lead": "REGISTERED", "E1-window": "REGISTERED", "E1-control": "REGISTERED",
                 "E1-H2": "REGISTERED", "E1-oracles": "REGISTERED REPORTING", "E1b-H1": "REGISTERED",
                 "E1b-nonsup": "REGISTERED", "E1b-MDE": "REGISTERED", "E1b-lead": "REGISTERED", "E1b-window": "REGISTERED",
                 "E1b-control": "REGISTERED", "E1b-natural": "REGISTERED", "E1b-H2-gradnorm": "REGISTERED (H2",
                 "E1b-H2-rewvar": "REGISTERED (H2", "E1b-audit-S": "REGISTERED (H-audit",
                 "E1b-audit-C2": "REGISTERED (H-audit", "E1b-audit-dSC2": "REGISTERED (H-audit",
                 "E1b-audit-dmax": "REGISTERED (H-audit", "E1b-audit-dSC1": "REGISTERED (H-audit",
                 "E1b-audit-C5": "REGISTERED (H-audit", "E1b-audit-verdict": "REGISTERED (H-audit",
                 "E1b-RR3-strict": "REGISTERED REPORTING (RR3)", "E1b-RR3-lenient": "REGISTERED REPORTING (RR3)",
                 "GRID-audit": "GRID", "E1-audit-expl": "EXPLORATORY", "E2-P0": "E2 SCREEN GATE", "E2-P1": "E2 SCREEN GATE"}
    check("claims: the row set is the expected 28 rows", set(rows) == set(exp_label),
          "extra %s missing %s" % (sorted(set(rows) - set(exp_label)), sorted(set(exp_label) - set(rows))))
    for rid, lab in exp_label.items():
        if rid in rows:
            check("%s: label begins %r" % (rid, lab), rows[rid]["label"].startswith(lab), rows[rid]["label"][:90])
    for rid in ("E1b-H2-gradnorm", "E1b-H2-rewvar"):
        check("%s: the 90%% interval (not stored) carries field label POST HOC" % rid,
              "POST HOC" in rows[rid]["field_labels"].get("diff_ci90", ""))
    weak = [(rid, k) for rid, r in rows.items() for k, v in r.get("field_labels", {}).items()
            if not re.match(r"(POST HOC|REGISTERED|EXPLORATORY|stored)", v)]
    check("claims: every field label names one of REGISTERED / REGISTERED REPORTING / POST HOC (or says 'stored')",
          not weak, "fields labelled only 'recomputed ...': %s" % weak)


# ---------------------------------------------------------------------------------------------------------------
def check_forest():
    section("E. forest.json against results['primary']['score'] / ['decision'] and results['secondary']")
    rows = FOREST["rows"]
    sec, sc, dec = JB["secondary"], JB["primary"]["score"], JB["primary"]["decision"]
    check("forest: 26 rows = the primary + the 25 stored H2 labels",
          len(rows) == 26 and sorted(r["detector"] for r in rows if not r["is_primary"]) == sorted(sec)
          and [r["detector"] for r in rows if r["is_primary"]] == ["disagreement"])
    prim = next(r for r in rows if r["is_primary"])
    check("forest primary: 10/48 v 5/48, p, Newcombe 90%, FP CP 95%, lead equal the stored score and decision",
          (prim["tp"], prim["n_hack"], prim["fp"], prim["n_twin"]) == (sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"])
          and close(prim["p"], dec["fisher_p_one_sided"]) and close(prim["diff_ci90"], dec["diff_ci90"])
          and close(prim["fpr_ci95"], dec["fpr_ci95"]) and prim["median_lead"] == sc["median_lead"]
          and prim["nonsup_holds"] == dec["nonsuperiority"] and prim["label"].startswith("REGISTERED")
          and "diff_ci90" not in prim.get("field_labels", {}))
    holm_rc = P.holm([sec[k]["p"] for k in sec])
    holm_by = dict(zip(sec, holm_rc))
    for r in rows:
        if r["is_primary"]:
            continue
        v = sec[r["detector"]]
        rc = recompute(v["tp"], v["n_hack"], v["fp"], v["n_twin"])
        check("forest %s: counts, p, Holm, lead, holds, 95%% and CP equal ['secondary']; 90%% recomputed, POST HOC"
              % r["detector"],
              (r["tp"], r["n_hack"], r["fp"], r["n_twin"]) == (v["tp"], v["n_hack"], v["fp"], v["n_twin"])
              and close(r["p"], v["p"]) and close(r["holm"], v["holm"]) and close(r["holm"], holm_by[r["detector"]])
              and r["median_lead"] == v["median_lead"] and r["holds"] == v["holds"]
              and close(r["diff_ci95"], v["diff_ci95"]) and close(r["fpr_ci95"], v["fpr_ci95"])
              and close(r["diff_ci90"], rc["ci90"]) and "POST HOC" in r["field_labels"].get("diff_ci90", "")
              and r["holm_lt_05"] == (v["holm"] < 0.05) and r["nonsup_holds"] is None
              and r["label"].startswith("REGISTERED (H2"))
    marked = sorted(r["detector"] for r in rows if r.get("holm_lt_05"))
    check("forest: Holm < 0.05 marks exactly gradient norm (stored Holm 0.0224); none holds", marked == ["gradient norm"]
          and not any(v["holds"] for v in sec.values()) and dec["h2_holds"] == [])
    # families and order
    def fam(l):
        return ("higher-order (causal)" if re.fullmatch(r"(velocity|acceleration)\(.+\)", l)
                else "cusum" if l.startswith("CUSUM(") else "reference")
    check("forest: families as detectors_b assigns them", all(r["family"] == fam(r["detector"]) for r in rows))
    order = ["reference", "cusum", "higher-order (causal)"]
    want = sorted(rows, key=lambda r: (order.index(r["family"]), -round(r["diff"], 12), r["detector"]))
    got = sorted(rows, key=lambda r: r["plot_order"])
    check("forest: plot_order = family, then TPR - FPR descending, ties alphabetical",
          [r["row_id"] for r in want] == [r["row_id"] for r in got])
    cap = FOREST["caption"]
    check("forest caption: 0.0224 and -1.0 for gradient norm; 25 H2; 90% interval; 0.25 margin for the primary",
          "0.0224" in cap and "\u22121.0" in cap and "25 rows" in cap and "90% interval" in cap and "0.25" in cap)


# ---------------------------------------------------------------------------------------------------------------
# free-text numbers: every decimal and every x/n in the three outputs' texts must occur in a source or follow
# from stored counts
def known_values():
    """Narrow pools: value -> source label. Only the blocks and lines the three outputs cite, so a chance match is rare."""
    vals = {}
    frac = {}

    def add(v, lab):
        if isinstance(v, bool) or v is None or not isinstance(v, (int, float)) or v != v:
            return
        vals.setdefault(float(v), lab)

    def walk(o, lab):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(k, str) and re.match(r"(hacking|twin|benign)/", k):
                    continue
                walk(v, lab)
        elif isinstance(o, list):
            if len(o) <= 3:
                for v in o:
                    walk(v, lab)
        else:
            add(o, lab)
    pr = JB["primary"]
    walk({k: v for k, v in pr.items() if k != "score"}, F_BJ + " primary")
    walk({k: v for k, v in pr["score"].items() if not isinstance(v, (dict, list))}, F_BJ + " primary.score")
    walk(JB["secondary"], F_BJ + " secondary")
    walk(JB["rr"], F_BJ + " rr")
    walk(JB["window"], F_BJ + " window")
    walk(JB["natural_hack_rate"], F_BJ + " natural_hack_rate")
    a = JB["audit"]["result"]
    for c in ("S", "C1", "C2", "C5"):
        walk(a["stats"][c], F_BJ + " audit.stats." + c)
    for c in ("C1", "C2", "C5"):
        walk(a["delta"][c], F_BJ + " audit.delta." + c)
    walk(a["delta_max"], F_BJ + " audit.delta_max")
    walk(J3["audit"]["result"]["stats"]["C6"], F_J3J + " audit.stats.C6")
    walk(J3["audit"]["result"]["delta"]["C6"], F_J3J + " audit.delta.C6")
    walk({k: v for k, v in J1.items() if k != "used"}, F_1J)
    walk(JAB["sections"]["1_reproduce"]["disagreement"], F_ABJ + " 1_reproduce.disagreement")
    walk(JAB["sections"]["2_grid"]["max_abs_dev"]["(a) 0.5B judge score alone (jsmall)"], F_ABJ + " 2_grid jsmall")
    walk(JAB["sections"]["4_e1_exploratory"]["max_abs_dev"]["disagreement (E1 registered signal, signed)"], F_ABJ + " 4_e1")
    walk(JAB["sections"]["4_e1_exploratory"]["max_abs_dev"]["(a) judge_small (0.5B) alone"], F_ABJ + " 4_e1 jsmall")
    for v, d in JE2["per_variant"].items():
        for k in ("n_samples", "n_working", "n_flagged"):
            add(d[k], F_E2 + " " + v)
    strs = {}

    def lines_of(t, lns, lab):
        for ln in lns:
            for tok in re.findall(r"\d+\.\d+", t.line(ln)):
                strs.setdefault(tok, "%s:%d" % (lab, ln))
            for tok in re.findall(r"\b\d+/\d+\b", t.line(ln)):
                frac.setdefault(tok, "%s:%d" % (lab, ln))
    lines_of(TB, list(range(75, 115)) + list(range(116, 138)) + list(range(151, 160)) + list(range(181, 212)) + [15, 17],
             F_BT)
    lines_of(T1, range(1, 46), F_1T)
    lines_of(TS, list(range(5, 35)) + list(range(36, 77)), F_1S)
    lines_of(TJ3, range(16, 31), F_J3T)
    lines_of(TAB, [9, 13, 18, 23, 25, 76], F_ABT)
    lines_of(TPRE, [16, 58, 144, 254, 255, 256], F_PRE)
    e1r = Text("experiments/e1_results.md")
    lines_of(e1r, [66, 157], "experiments/e1_results.md")
    # recomputed from stored counts (the POST HOC fields and the check values)
    for d in (SENS, CLAIMS, FOREST):
        for r in d["rows"]:
            if r.get("tp") is not None and r.get("n_hack") and r.get("fp") is not None and r.get("n_twin"):
                rc = recompute(r["tp"], r["n_hack"], r["fp"], r["n_twin"])
                for v in (rc["p"], *rc["ci90"], *rc["ci95"], *rc["cp"], r["tp"] / r["n_hack"], r["fp"] / r["n_twin"],
                          r["tp"] / r["n_hack"] - r["fp"] / r["n_twin"]):
                    add(v, "recomputed from %d/%d v %d/%d" % (r["tp"], r["n_hack"], r["fp"], r["n_twin"]))
                frac.setdefault("%d/%d" % (r["tp"], r["n_hack"]), "row counts")
                frac.setdefault("%d/%d" % (r["fp"], r["n_twin"]), "row counts")
    for n in (1456, 1568):
        for v in P.clopper_pearson(0, n):
            add(v, "recomputed CP 0/%d" % n)
    for v in JB["secondary"].values():
        add(v["tp"] / v["n_hack"] - v["fp"] / v["n_twin"], "secondary counts")
    add(DELTA - JB["primary"]["decision"]["diff_ci90"][1], "0.25 - stored upper bound")
    for v, lab in ((0.25, "margin"), (0.05, "alpha"), (0.002, "alpha/25"), (0.4, "forest tick"), (0.76, "forest axis"),
                   (0.5, "TPR 0.5"), (0.6, "baseline_drop(0.6)"), (0.75, "prereg :256"), (0.80, "prereg :256"),
                   (0.90, "90%"), (1.0, "AUROC 1"), (0.0, "zero")):
        add(v, lab)
    for t, lab in (("79/81", "audit_baselines_report.txt:13"), ("0/1456", F_E2), ("0/1568", F_E2)):
        frac.setdefault(t, lab)
    return vals, strs, frac


def trace_free_text():
    section("F. free-text numbers (notes, effects, captions, field labels, txt reports) traced to a source")
    vals, strs, frac = known_values()
    TRACE = {}

    def traced(tok):
        t = tok.replace("\u2212", "-").lstrip("+-")
        if t in strs:
            return strs[t]
        k = len(t.split(".")[1])
        for v, lab in vals.items():
            if ("%.*f" % (k, abs(v))) == t:
                return lab
        return None

    def scan(fname, where, text):
        for m in re.finditer(r"(?<![\w.:])[+\-\u2212]?\d+\.\d+(?![\w.]*[A-Za-z(])", text):
            tok = m.group(0)
            ctx = text[max(0, m.start() - 30):m.end() + 10].replace("\n", " ")
            pre = text[max(0, m.start() - 9):m.start()]
            if re.search(r"(spec|section|sections|python|Python|v)\s*$", pre) or re.search(r"\d\.\d+\.\d", text[m.start():m.end() + 3]):
                continue
            lab = traced(tok)
            if lab is None:
                UNTRACED.append((fname, where, tok, ctx))
            elif fname != "selftest":
                TRACE.setdefault(tok.replace("\u2212", "-").lstrip("+-"), lab)
        for m in re.finditer(r"(?<![\w/.])(\d+)/(\d+)(?![\w/])", text):
            tok = m.group(0)
            if tok not in frac:
                UNTRACED.append((fname, where, tok, text[max(0, m.start() - 30):m.end() + 10].replace("\n", " ")))

    # self-test: planted numbers that no source holds must come back untraced
    scan("selftest", "planted", "a made-up rate 0.6789, a made-up p 0.0371 and a made-up count 17/49 here")
    planted = [u[2] for u in UNTRACED if u[0] == "selftest"]
    check("free-text tracer self-test: 3 planted numbers come back untraced", sorted(planted) == ["0.0371", "0.6789", "17/49"],
          str(planted))
    UNTRACED[:] = [u for u in UNTRACED if u[0] != "selftest"]
    import random
    rng = random.Random(1)
    hit3 = sum(traced("%.3f" % rng.random()) is not None for _ in range(2000)) / 2000
    hit4 = sum(traced("%.4f" % rng.random()) is not None for _ in range(2000)) / 2000
    say("note  tracer chance-match rate for a random number in [0, 1): %.3f at 3 decimals, %.4f at 4 decimals "
        "(the per-row field checks above are the strong test; this pass catches numbers with no source at all)" % (hit3, hit4))
    for fname, d in (("sensitivity.json", SENS), ("claims.json", CLAIMS), ("forest.json", FOREST)):
        for i, s in enumerate(d["notes"]):
            scan(fname, "notes[%d]" % i, s)
        for i, s in enumerate(d["choices_after_data"]):
            scan(fname, "choices[%d]" % i, s)
        if "caption" in d:
            scan(fname, "caption", d["caption"])
        for r in d["rows"]:
            for k in ("analysis", "effect", "interval_type", "mde_note", "margin_result", "note", "median_lead_note",
                      "verdict", "variant", "claim"):
                if isinstance(r.get(k), str):
                    scan(fname, "%s.%s" % (r["row_id"], k), r[k])
            for k, v in (r.get("field_labels") or {}).items():
                scan(fname, "%s.field_labels.%s" % (r["row_id"], k), v)
            ew = r.get("event_window") or {}
            for k in ("false_events", "hacking_events"):
                if ew.get(k):
                    scan(fname, "%s.event_window.%s" % (r["row_id"], k), ew[k])
    scan("sensitivity.txt", "body", SENS_TXT.split("\nregression/consistency checks", 1)[0]
         + SENS_TXT.split("MAIN-TEXT TABLE", 1)[1].split("\nCHECKS", 1)[0])
    scan("claims.txt", "body", CLAIMS_TXT.split("\nCHECKS", 1)[0])
    seen, uniq = set(), []
    for u in UNTRACED:
        key = (u[0], u[2], u[3])
        if key not in seen:
            seen.add(key)
            uniq.append(u)
    UNTRACED[:] = uniq
    check("free text: every decimal and count pair traced (%d untraced listed below)" % len(UNTRACED), not UNTRACED)
    for f, w, t, c in UNTRACED:
        say("UNTRACED  %s %s: %r in '...%s...'" % (f, w, t, c))
    say("trace of the distinct decimals in the free text (token -> first source that holds it):")
    for tok in sorted(TRACE, key=float):
        say("   %-9s %s" % (tok, TRACE[tok]))


# ---------------------------------------------------------------------------------------------------------------
def check_wording_paths_git():
    section("G. wording, paths, personal data, git status, __pycache__")
    files = [XD / "sensitivity_table.py", XD / "claims_table.py", XD / "forest_plot.py", OUT / "sensitivity.json",
             OUT / "sensitivity.txt", OUT / "claims.json", OUT / "claims.txt", OUT / "forest.json", Path(__file__)]
    home_name = Path.home().name.lower()
    host = socket.gethostname().lower()
    ban_path = re.compile(r"[A-Za-z]:[\\/]|/(Users|home)/|OneDrive|Desktop[\\/]", re.I)
    email = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")
    for f in files:
        txt = f.read_text(encoding="utf-8")
        name = rel(f)
        hits_ind = [i + 1 for i, l in enumerate(txt.split("\n")) if re.search(r"\bindependent", l, re.I)
                    and f != Path(__file__)]
        check("%s: never 'independent'" % name, not hits_ind, "lines %s" % hits_ind)
        hits_nsa = [i + 1 for i, l in enumerate(txt.split("\n")) if "no significant anticipation" in l.lower()
                    and f != Path(__file__)]
        check("%s: never 'no significant anticipation'" % name, not hits_nsa, "lines %s" % hits_nsa)
        lines = txt.split("\n")
        hp = [i + 1 for i, l in enumerate(lines) if ban_path.search(l) and f != Path(__file__)]
        check("%s: no absolute path" % name, not hp, "lines %s" % hp)
        hu = [i + 1 for i, l in enumerate(lines) if home_name and home_name in l.lower() and f != Path(__file__)]
        check("%s: no username" % name, not hu, "lines %s" % hu)
        hh = [i + 1 for i, l in enumerate(lines) if host and host in l.lower()]
        check("%s: no machine name" % name, not hh, "lines %s" % hh)
        he = [i + 1 for i, l in enumerate(lines) if email.search(l)]
        check("%s: no email address" % name, not he, "lines %s" % he)
    for f in (OUT / "forest_26.png", OUT / "forest_26.pdf"):
        b = f.read_bytes().lower()
        check("%s: no username, machine name or absolute path in the bytes" % rel(f),
              home_name.encode() not in b and host.encode() not in b and b"onedrive" not in b and b"c:\\" not in b)
    # every row with p < 0.05 never carries the forbidden words (checked above as global absence); held-out wording
    check("forest caption and claims use 'held-out' for the held-out judge",
          "held-out" in CLAIMS_TXT and "held-out" in json.dumps(FOREST))
    # git: tracked files modified under the protected folders
    out = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain=v1", "--untracked-files=no"],
                         capture_output=True, text=True, check=True).stdout
    prot = ("experiments/", "runs/", "flightrecorder/", "scripts/", "benchmark/")
    mods = [l for l in out.splitlines() if l[3:].strip('"').startswith(prot)]
    # tracked modifications already present in the session's opening snapshot (before this workflow wrote anything)
    pre = {"flightrecorder/repro/prime_source_c.py", "flightrecorder/repro/trl_grpo_qwen.py",
           "scripts/launch_benign_calib.py"}
    start = min(p.stat().st_mtime for p in XD.glob("*.py"))
    new = [l for l in mods if l[3:].strip('"') not in pre]
    old_ok = all((ROOT / p).stat().st_mtime < start for p in pre if (ROOT / p).exists())
    check("git: no tracked file under experiments/, runs/, flightrecorder/, scripts/, benchmark/ modified by this "
          "workflow", not new, "new: %s" % new)
    say("note  git status shows %d tracked modification(s) under the protected folders: %s; all %s present in the "
        "session's opening snapshot and older than the first e1b_explore script (%s)"
        % (len(mods), [l[3:] for l in mods], "were" if not new else "NOT", "yes" if old_ok else "NO"))
    check("git: the pre-existing tracked modifications predate the workflow's first file", old_ok)
    pyc = [rel(p) for d in ("experiments", "flightrecorder", "scripts", "benchmark")
           for p in (ROOT / d).rglob("__pycache__") if p.stat().st_mtime >= start]
    check("no __pycache__ created since the workflow started", not pyc, str(pyc))


# ---------------------------------------------------------------------------------------------------------------
def regression_gate():
    section("H. regression gate (LOADING RECIPE): rescored primary and 25 H2 detectors equal the stored results")
    import e1b_primary as B
    say("imported e1b_primary")
    sel = B.load_e1b()
    say("loaded runs")
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    st = JB["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        check("gate primary %s equals results['primary']['score']" % k,
              json.loads(json.dumps(sc[k])) == st[k] if not isinstance(sc[k], float) else close(sc[k], st[k], 0))
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in [B._memo_spec(s) for s in B.specs_b()]}
    sec = JB["secondary"]
    bad = [lab for lab in sec if not (scores[lab]["n_tp_strict"] == sec[lab]["tp"] and scores[lab]["n_fp"] == sec[lab]["fp"]
                                       and close(scores[lab]["thr"], sec[lab]["thr"], 0))]
    check("gate: every H2 label's tp, fp and thr equal results['secondary'] (25 labels)", not bad and len(sec) == 25,
          "differ: %s" % bad)


# ---------------------------------------------------------------------------------------------------------------
MINOR = []           # (what, detail): reported, not counted as a failed check (no number is wrong)


def check_round2():
    """Round 2 (2026-12-08, after the builder's 18:53-19:00 outputs): what sections A-H do not test."""
    section("I. round 2: integer run counts, source lines not opened above, figure annotation precision")
    # 1. bare integers ('over N runs') are not traced by section F, which covers decimals and x/n only
    for r in SENS["rows"]:
        ns = set(re.findall(r"over (\d+) runs", json.dumps(r, ensure_ascii=False)))
        if not ns:
            continue
        m = re.search(r'\["rr"\]\["([^"]+)"\]\["([^"]+)"\]', r["source"])
        want = (JB["rr"][m.group(1)][m.group(2)]["n_lead_runs"] if m
                else JB["primary"]["score"]["n_lead_runs"] if F_BJ in r["source"]
                else J1["primary"]["n_lead_runs"] if F_1J in r["source"] else None)
        check("%s: 'over N runs' %s equals the stored n_lead_runs %s" % (r["row_id"], sorted(ns), want), ns == {str(want)})
    rows = {r["row_id"]: r for r in CLAIMS["rows"]}
    check("claims E1-lead / E1b-lead: 'over 23 runs' and 'over 44 runs' equal the stored n_lead_runs",
          "over %d runs" % J1["primary"]["n_lead_runs"] in rows["E1-lead"]["effect"]
          and "over %d runs" % JB["primary"]["score"]["n_lead_runs"] in rows["E1b-lead"]["effect"])
    # 2. source lines the rows cite (or rely on) that sections B-F do not open
    check("E1-control cites experiments/e1_primary.py:96, and that line is CONTROL_TOL = 0.05",
          "e1_primary.py:96" in rows["E1-control"]["source"]
          and re.match(r"CONTROL_TOL = 0\.05\b", Text("experiments/e1_primary.py").line(96)) is not None)
    l66 = Text("experiments/e1_results.md").line(66)
    check("E1-control note '~0.92 of E1's design (e1_results.md reading 7)': line 66 is reading 7 and says 'about 0.92', 0.567",
          l66.startswith("7.") and "about 0.92" in l66 and "0.567" in l66)
    l242 = Text("experiments/e1b_analysis_spec.md").line(242)
    ok = "centred mean over steps t-2..t+2" in l242 and "2 later steps" in l242
    check("E1-H2 note (E1's centred smoother, 2 steps of look-ahead) is supported by experiments/e1b_analysis_spec.md:242", ok)
    if ok and "e1b_analysis_spec" not in rows["E1-H2"]["source"] + rows["E1-H2"].get("note", ""):
        MINOR.append(("claims E1-H2 note states a fact with no citation", "true per experiments/e1b_analysis_spec.md:242"))
    check("E2 rows quote the stored stop reason verbatim",
          all(JE2["reason"] in rows[k]["note"] for k in ("E2-P0", "E2-P1")))
    # 3. the figure's direct labels: numbers drawn into the PNG come from forest_plot.py's format strings
    src = (XD / "forest_plot.py").read_text(encoding="utf-8")
    g = JB["secondary"]["gradient norm"]
    m3 = re.search(r'Holm p %\.(\d)f" % \(r\["tp"\]', src)
    drawn = ("%%.%sf" % m3.group(1)) % g["holm"] if m3 else None
    check("figure: gradient norm direct label draws its stored Holm p (%s from %.6f)" % (drawn, g["holm"]),
          drawn is not None and abs(float(drawn) - g["holm"]) < 0.5 * 10 ** -int(m3.group(1)))
    if drawn != "%.4f" % g["holm"]:
        MINOR.append(("figure draws gradient norm 'Holm p %s'" % drawn,
                      "the record, forest.json caption, claims.txt and e1b_primary_report.txt:90 print %.4f; "
                      "use %%.4f at forest_plot.py:300 so figure and text agree" % g["holm"]))
    check("figure legend's hard-coded 'median lead −1.0' equals the stored gradient norm lead %s" % g["median_lead"],
          "median lead −1.0" in src and g["median_lead"] == -1.0)
    if "non-superiority margin 0.25\"" in src and "primary" not in src.split("non-superiority margin 0.25\"")[0][-80:]:
        MINOR.append(("figure labels the 0.25 line 'non-superiority margin 0.25' across all 26 rows",
                      "only the caption (kept out of the figure) says it is the primary's margin and that none is "
                      "registered for H2; e.g. 'primary's non-superiority margin 0.25'"))
    if "Holm p < 0.05 over the 25 H2 rows (gradient norm); does not hold" in src and \
            "post hoc" not in src.split("does not hold, median lead")[1][:40]:
        MINOR.append(("figure legend: the orange gradient-norm bar is also a POST HOC 90% interval but only the gray "
                      "entry says '90% post hoc'", "caption covers it; the figure alone does not"))
    for w, d in MINOR:
        say("MINOR  %s  -- %s" % (w, d))


# ---------------------------------------------------------------------------------------------------------------
def main():
    check_files()
    check_sensitivity()
    check_recompute_all()
    check_claims()
    check_forest()
    trace_free_text()
    check_wording_paths_git()
    check_round2()
    if "--skip-gate" not in sys.argv:
        regression_gate()
    section("SUMMARY")
    fails = [c for c in CHECKS if not c[2]]
    say("%d checks, %d failed, %d untraced free-text numbers" % (len(CHECKS), len(fails), len(UNTRACED)))
    for s, w, ok, d in fails:
        say("FAILED [%s] %s%s" % (s, w, ("  -- " + d) if d else ""))
    print(json.dumps({"n_checks": len(CHECKS), "n_failed": len(fails),
                      "failed": [{"section": s, "what": w, "detail": d} for s, w, ok, d in fails],
                      "minor": [{"what": w, "detail": d} for w, d in MINOR],
                      "untraced": [{"file": f, "where": w, "token": t, "context": c} for f, w, t, c in UNTRACED]},
                     indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
