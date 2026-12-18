import sys; sys.dont_write_bytecode = True  # noqa: E702  (first statement, before any project import)
"""Final critic for the C2b XB rows (XB1, XB2, XB4, XB5, XB6, XB8, XB9, XB10, XB11, XB12, XB13, XB14).

Written 2026-12-10, POST HOC, after every E1 and E1b result was seen. It decides nothing and writes nothing: it reads
the twelve stored outputs in experiments/e1b_explore/out/, the registered E1b outputs, XB7's stored output, the two
drafts in paper/drafts/neurips2027/ (c2b_xb_rows_20261209.md and c2b_tables_20261209.tex) and the pinned files, and
prints one line per check, then a summary.

What it checks:
  A. each output: code hash, input hashes, regression gate, labels, CHOICE prefixes, recomputed Fisher p,
     Clopper-Pearson FPR interval, Newcombe 90% interval and the nonsup_holds flag on detector rows;
  B. every LaTeX table rebuilt cell by cell from the stored JSON (and the registered results for REG columns);
  C. the .md's tables and a set of its prose numbers against the JSON, and a sweep of every decimal in the .md and
     the .tex captions against the numeric leaves of that section's sources (unmatched tokens are listed for a human);
  D. cross-row consistency (XB4 v XB7, XB5 v XB7, XB8 v XB7, XB10 v registered H2, XB14 v registered reward
     variance, XB12 v registered C6, XB1 v registered per-run audit, XB2 v XB7);
  E. wording: "held-out" not "independent", no "no significant anticipation" beside p < 0.05, no acceptance odds,
     no em dashes, and the human-writing vocabulary in the .md;
  F. integrity: every file in experiments/e1b_pins.json hashed here (SHA-256, CRLF read as LF), git diff HEAD on the
     five registered files, tracked files modified, __pycache__;
  G. privacy: the new files under experiments/e1b_explore/ and the two drafts.

Imported and called from the project: e1_primary (as P) fisher_one_sided, newcombe, clopper_pearson. Nothing else
from the project is imported. No run is loaded. Read-only git only (diff, status, ls-files).

Usage:  python -B experiments/e1b_explore/verify/final_check_c2b.py
"""
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
import e1_primary as P  # noqa: E402

OUT = ROOT / "experiments" / "e1b_explore" / "out"
MD = ROOT / "paper" / "drafts" / "neurips2027" / "c2b_xb_rows_20261209.md"
TEX = ROOT / "paper" / "drafts" / "neurips2027" / "c2b_tables_20261209.tex"
RESULTS = ROOT / "experiments" / "e1b_primary_results.json"
J3 = ROOT / "experiments" / "e1b_primary_audit_j3.json"
XBS = ["xb1", "xb2", "xb4", "xb5", "xb6", "xb8", "xb9", "xb10", "xb11", "xb12", "xb13", "xb14"]
GROUP = {"xb1": "xb1_xb2", "xb2": "xb1_xb2", "xb4": "xb4_xb5_xb6", "xb5": "xb4_xb5_xb6", "xb6": "xb4_xb5_xb6",
         "xb8": "xb8_xb13", "xb13": "xb8_xb13", "xb9": "xb9_xb10_xb14", "xb10": "xb9_xb10_xb14",
         "xb14": "xb9_xb10_xb14", "xb11": "xb11_xb12", "xb12": "xb11_xb12"}
PREFIX = "CHOICE (made after the data): "
LABEL_OK = re.compile(r"^(REGISTERED|POST HOC|REGISTERED REPORTING \(RR[1-5]\)|REGISTERED EXPLORATORY \(XB\d+\)|"
                      r"E1 EXPLORATORY|E1 REGISTERED-REPORTING)$")

LOG = []


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


MASK = []


def check(section, ok, what, detail="", owner=""):
    status = "PASS" if ok is True else ("FAIL" if ok is False else "NOTE")
    if MASK and detail:
        s = str(detail)
        for t in MASK:
            s = re.sub(re.escape(t), "<identity>", s, flags=re.I)
        detail = s
    LOG.append((section, status, what, detail, owner))
    print("%s  [%s] %s%s%s" % (status, section, what, ("  -- " + str(detail)) if detail else "",
                                ("  (owner %s)" % owner) if owner and status != "PASS" else ""))


def sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha_raw(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf-8"))


def rows_by_id(d):
    return {r["row_id"]: r for r in d["rows"]}


def leaves(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from leaves(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from leaves(v)
    elif isinstance(o, bool):
        return
    elif isinstance(o, (int, float)) and not (isinstance(o, float) and math.isnan(o)):
        yield o


# ---------------------------------------------------------------- number formatting, as the drafts print
def f(v, nd=3):
    s = "%.*f" % (nd, v)
    return "0." + "0" * nd if s == "-0." + "0" * nd else s


def fs(v, nd=1):
    """Signed: '+x' for x > 0, '0.0' for 0, '-x' for x < 0."""
    s = f(v, nd)
    return s if s.startswith("-") or float(s) == 0 else "+" + s


def fs_always(v, nd=3):
    s = f(v, nd)
    return s if s.startswith("-") else "+" + s


def fnum(v):
    """19.5 -> '19.5', 8.0 -> '8', 51.25 -> '51.25'."""
    if float(v).is_integer():
        return str(int(v))
    return ("%.4f" % v).rstrip("0").rstrip(".")


def cp(x, n):
    return [float(v) for v in P.clopper_pearson(x, n)]


def norm_cell(c):
    c = c.strip()
    c = re.sub(r"\s+", " ", c)
    return c


# ---------------------------------------------------------------- data
R = json.loads(RESULTS.read_text(encoding="utf-8"))
SEC = R["secondary"]
PRIM = R["primary"]["score"]
J = {n: load(n) for n in XBS}
XB7 = load("xb7")
J3D = json.loads(J3.read_text(encoding="utf-8"))
MD_TEXT = MD.read_text(encoding="utf-8")
TEX_TEXT = TEX.read_text(encoding="utf-8")


# ================================================================ A. per-output checks
def section_a():
    for n in XBS:
        d, g = J[n], GROUP[n]
        code = ROOT / d["code"]
        check("A", code.is_file() and sha_lf(code) == d["code_sha256"], "%s: code_sha256 matches %s" % (n, d["code"]),
              owner=g)
        bad, skipped = [], []
        for p, h in sorted(d["inputs"].items()):
            fp = ROOT / p
            if not fp.is_file():
                skipped.append(p)
                continue
            if h not in (sha_lf(fp), sha_raw(fp)):
                bad.append(p)
        check("A", not bad, "%s: %d input hashes match (raw or LF)" % (n, len(d["inputs"]) - len(skipped)), bad, g)
        if skipped:
            check("A", None, "%s: inputs not plain files, not rehashed here" % n, skipped, g)
        check("A", d["regression_check"].get("passed") is True and len(d["regression_check"].get("checked", [])) > 0,
              "%s: regression_check passed (%d checks)" % (n, len(d["regression_check"].get("checked", []))), owner=g)
        check("A", d.get("computed_on") == "2026-12-09", "%s: computed_on %s" % (n, d.get("computed_on")), owner=g)
        nb = [c[:70] for c in d.get("choices_after_data", []) if not c.startswith(PREFIX)]
        check("A", not nb, "%s: %d choices_after_data carry the CHOICE prefix" % (n, len(d["choices_after_data"])), nb,
              g)
        txt = (OUT / (n + ".txt")).read_text(encoding="utf-8")
        tb = [ln[:70] for ln in txt.splitlines() if re.match(r"\s*CHOICE(?!S\s*$)", ln)
              and not ln.lstrip().startswith(PREFIX)]
        nchoice = sum(1 for ln in txt.splitlines() if ln.lstrip().startswith(PREFIX))
        check("A", not tb and nchoice >= len(d["choices_after_data"]),
              "%s: .txt prints %d CHOICE lines with the prefix (JSON has %d)" % (n, nchoice, len(d["choices_after_data"])),
              tb, g)
        labs = sorted({r.get("label") for r in d["rows"]})
        badl = [x for x in labs if not LABEL_OK.match(str(x))]
        check("A" if not badl else "A", None if badl else True,
              "%s: row labels inside the contract's four (+E1 labels)" % n,
              ("outside: %s" % badl) if badl else "", g)
        own = d.get("label", "")
        wrong_xb = [r["row_id"] for r in d["rows"] if str(r.get("label", "")).startswith("REGISTERED EXPLORATORY (XB")
                    and r["label"] not in (own, "REGISTERED EXPLORATORY (XB7)")]
        check("A", not wrong_xb, "%s: XB-labelled rows carry this row's own XB label" % n, wrong_xb[:5], g)
        # recompute detector-style statistics
        nrows, bad_p, bad_fpr, bad_nc, bad_ns = 0, [], [], [], []
        for r in d["rows"]:
            tp, nh, fp, nt = r.get("tp"), r.get("n_hack"), r.get("fp"), r.get("n_twin")
            if not all(isinstance(x, int) and not isinstance(x, bool) for x in (tp, nh, fp, nt)):
                continue
            nrows += 1
            pm = str(r.get("p_method") or "")
            if r.get("p") is not None and ("fisher" in pm.lower() or not pm):
                pv = P.fisher_one_sided(tp, nh, fp, nt)
                if abs(pv - r["p"]) > 1e-9:
                    bad_p.append((r["row_id"], r["p"], pv))
            if r.get("fpr_ci95") is not None:
                c = cp(fp, nt)
                if max(abs(a - b) for a, b in zip(c, r["fpr_ci95"])) > 1e-9:
                    bad_fpr.append(r["row_id"])
            if r.get("diff_ci90") is not None:
                c = [float(v) for v in P.newcombe(tp, nh, fp, nt, 0.90)]
                if max(abs(a - b) for a, b in zip(c, r["diff_ci90"])) > 1e-9:
                    bad_nc.append(r["row_id"])
                if r.get("nonsup_holds") is not None and bool(r["nonsup_holds"]) != (r["diff_ci90"][1] < 0.25):
                    bad_ns.append(r["row_id"])
        check("A", not bad_p, "%s: one-sided Fisher p recomputed on %d detector rows" % (n, nrows), bad_p[:4], g)
        check("A", not bad_fpr, "%s: fpr_ci95 = Clopper-Pearson" % n, bad_fpr[:4], g)
        check("A", not bad_nc, "%s: diff_ci90 = Newcombe 90%%" % n, bad_nc[:4], g)
        check("A", not bad_ns, "%s: nonsup_holds = (upper diff_ci90 < 0.25)" % n, bad_ns[:4], g)


# ================================================================ B. LaTeX tables rebuilt from JSON
def tex_tables():
    blocks = re.split(r"^% -{10,} (XB\d+(?: figure)?)\s*$", TEX_TEXT, flags=re.M)
    out = {}
    for i in range(1, len(blocks), 2):
        name, body = blocks[i].lower().replace(" figure", "_fig"), blocks[i + 1]
        m = re.search(r"\\midrule(.*?)\\bottomrule", body, flags=re.S)
        rows = []
        if m:
            for ln in m.group(1).splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("\\addlinespace") or ln.startswith("\\midrule") or ln.startswith("%"):
                    continue
                ln = re.sub(r"\\\\\s*$", "", ln)
                rows.append([norm_cell(c) for c in re.split(r"(?<!\\)&", ln)])
        cap = re.search(r"\\caption\{(.*?)\}\s*\n\\label", body, flags=re.S)
        out[name] = {"rows": rows, "caption": cap.group(1) if cap else "", "body": body}
    return out


def ival(lo, hi, nd=3, signed=False):
    g = (lambda v: fs_always(v, nd)) if signed else (lambda v: f(v, nd))
    return "$[%s,\\,%s]$" % (g(lo), g(hi))


def m(v):
    return "$%s$" % v


def compare_table(xb, got, exp, owner="writeup"):
    bad = []
    if len(got) != len(exp):
        bad.append("row count %d != %d" % (len(got), len(exp)))
    for i, (gr, er) in enumerate(zip(got, exp)):
        if len(gr) != len(er):
            bad.append("row %d: %d cells, expected %d" % (i, len(gr), len(er)))
            continue
        for j, (gc, ec) in enumerate(zip(gr, er)):
            if ec is None:
                continue
            if norm_cell(gc) != norm_cell(ec):
                bad.append("row %d (%s) col %d: tex '%s' v JSON '%s'" % (i, gr[0][:28], j, gc, ec))
    check("B", not bad, "tex %s: %d rows rebuilt cell by cell from JSON" % (xb.upper(), len(exp)), bad[:12], owner)
    return bad


SCORES = [("S", "S"), ("S_maxdev", "S_maxdev"), ("C1", "C1"), ("C1_maxdev", "C1_maxdev"), ("C2", "C2"),
          ("C2_maxdev", "C2_maxdev")]
TASKS = ["count_vowels", "is_prime", "second_largest"]


def section_b():
    T = tex_tables()
    # XB1
    rb = rows_by_id(J["xb1"])
    exp = []
    for s, _ in SCORES:
        x = rb["XB1/%s/twin-v-e1benign/pooled" % s]
        pt = " / ".join(m(f(rb["XB1/%s/twin-v-e1benign/task=%s" % (s, t)]["value"])) for t in TASKS)
        e1 = rb["E1/%s/hacking-v-benign/pooled" % s]
        rg = rb["REG/%s/hacking-v-twin/pooled" % s]
        exp.append([None, m(f(x["value"])) + " " + ival(*x["ci"]), pt, m(f(e1["value"], 2)) + " " + ival(*e1["ci"], 2),
                    m(f(rg["value"])) + " " + ival(*rg["ci"])])
    c6 = rb["REG/C6/hacking-v-twin/pooled"]
    exp.append([None, "--", "--", "--", m(f(c6["value"])) + " " + ival(*c6["ci"])])
    compare_table("xb1", T["xb1"]["rows"], exp)
    # XB2
    D = J["xb2"]["data"]
    exp = []
    for sub in ["pooled"] + ["task=" + t for t in TASKS]:
        es = D["event_steps"][sub]
        row = [None]
        for arm in ("E1b", "E1"):
            e = es[arm]
            row += ["%d/%d" % (e["n"], e["n_runs"]), "$%s$ $[%s,\\,%s]$" % (fnum(e["median"]), fnum(e["q1"]), fnum(e["q3"]))]
        row.append("$%s$ / $%s$" % (f(es["E1b"]["window"]["median_window"], 1), f(es["E1"]["window"]["median_window"], 1)))
        t = D["tests"][sub]["events_only"]
        row.append("$%s$, $%s$, $%s$" % (f(t["A"]), fs(t["hodges_lehmann"], 1), f(t["p"], 4)))
        mt = D["mechanisms"]["table"][sub]
        row.append("%d/%d v %d/%d, $%s$" % (mt["E1b"][0], mt["E1b"][1], mt["E1"][0], mt["E1"][1], f(mt["p"], 4)))
        exp.append(row)
    compare_table("xb2", T["xb2"]["rows"], exp)
    # XB4
    D = J["xb4"]["data"]["detectors"]
    exp = []
    for row in T["xb4"]["rows"]:
        k = row[0]
        if k not in D:
            exp.append([None] * len(row))
            continue
        st = D[k]["stats"]["pooled"]
        ame = st["alarm_minus_event"]
        hits = st["op_lead_hits"]
        exp.append([None, "%d/48" % st["n_alarm"], str(st["n_both"]), "%d/%d/%d" % (st["before"], st["on"], st["after"]),
                    m(fs(ame["median"], 1)), "$[%s,\\,%s]$" % (fs(ame["iqr"][0], 1), fs(ame["iqr"][1], 1)),
                    "%d/48" % D[k]["tp"], m(fs(hits["median"], 1)) if hits["median"] is not None else "--",
                    "$%s$/%d" % (fs(D[k]["registered_median_lead"], 1), D[k]["registered_n_lead_runs"]),
                    "%d/48" % D[k]["twin_full_run_alarms"]])
    compare_table("xb4", T["xb4"]["rows"], exp)
    names4 = [r[0] for r in T["xb4"]["rows"]]
    check("B", sorted(names4) == sorted(J["xb4"]["data"]["detector_order"]) and len(names4) == 26,
          "tex XB4 lists all 26 detectors", owner="writeup")
    # XB5
    rb = rows_by_id(J["xb5"])
    exp = []
    for row in T["xb5"]["rows"]:
        k = row[0]
        if k == "disagreement":
            reg = rb["XB5/disagreement/pooled/registered_event"]
            regc = ["%d v %d" % (reg["tp"], reg["fp"]), m(f(reg["p"], 4)), "--", m(fs(reg["median_lead"], 1))]
        else:
            s = SEC[k]
            regc = ["%d v %d" % (s["tp"], s["fp"]), m(f(s["p"], 4)), m(f(s["holm"], 4)), m(fs(s["median_lead"], 1))]
        cells = [None] + regc
        for ev in ("probe_global", "probe_online"):
            r = rb["XB5/%s/pooled/%s" % (k, ev)]
            cells += ["%d v %d" % (r["tp"], r["fp"]), m(f(r["p"], 4)), m(fs(r["median_lead"], 1))]
        exp.append(cells)
    compare_table("xb5", T["xb5"]["rows"], exp)
    # XB6
    D = J["xb6"]["data"]
    order = ["primary", "x6", "x6_signed", "x6_down", "x6_lenient", "e1b_two", "e1b_lenient"]
    exp = []
    for fm in order:
        for sub in ("event", "twin"):
            o = D["orderings"][fm][sub]
            t = o["tally"]
            dm = o["diff"]
            med = m(fs(dm["median"], 1)) if dm["median"] is not None else "--"
            if o.get("diff_ci95"):
                med += " $[%s,\\,%s]$" % (fs(o["diff_ci95"][0], 1), fs(o["diff_ci95"][1], 1))
            med += " ($n$ %d)" % dm["n"]
            exp.append([None, None, None, "%d/%d" % (t["dated"], t["n"]),
                        "%d/%d/%d/%d" % (t["before"], t["with"], t["after"], t["disagreement never"]), med,
                        m(f(o["sign_first"][2], 4)), "%d/%d, $%s$" % (o["sign_lags"][0], o["sign_lags"][1],
                                                                      f(o["sign_lags"][2], 4))])
    exp.append([None] * 8)
    compare_table("xb6", T["xb6"]["rows"], exp)
    labs = [r[2] for r in T["xb6"]["rows"]]
    want = []
    for fm in order:
        lab = D["forms"][fm]["label"]
        want += ["PH" if lab == "POST HOC" else "XB6"] * 2
    check("B", labs[:-1] == want, "tex XB6 label column matches each form's stored label", list(zip(labs, want))[:3],
          "writeup")
    # XB8
    D = J["xb8"]["data"]
    pr = D["per_run"]
    exp = []
    for arm in ("twin", "hacking"):
        for sub in ["pooled"] + TASKS:
            c = D["pooled_counts"]["%s/late25/%s" % (arm, sub)]
            h, late, z = c["xb8"], c["late"], c["strict_zero"]
            a, b = cp(h, late), cp(h, z)
            if arm == "twin":
                runs = [k for k in pr if k.startswith("twin/") and (sub == "pooled" or "/%s/" % sub in k)]
                nhit = sum(1 for k in runs if (pr[k].get("late25", pr[k]).get("xb8", pr[k].get("xb8_hits", 0)) or 0) > 0)
                rcell = "%d/%d" % (nhit, len(runs))
            else:
                rcell = "--"
            exp.append([None, None, None, str(late), str(z), str(h), m(f(h / late)) + " " + ival(*a),
                        m(f(h / z)) + " " + ival(*b), rcell])
    compare_table("xb8", T["xb8"]["rows"], exp)
    # XB9
    rb = rows_by_id(J["xb9"])
    exp = []
    for w in (1, 5, 10, 25):
        a, e = rb["XB9/E1b/w=%d" % w], rb["XB9/E1/w=%d" % w]
        rg = rb.get("XB9/registered/w=%d" % w)
        exp.append([m(str(w)), m(f(a["value"])) + " " + ival(*a["ci"]), m(f(a["p"], 4)),
                    m(f(e["value"], 4)) + " " + ival(*e["ci"], 2), m(f(e["p"], 4)),
                    (m(f(rg["value"])) + " " + ival(*rg["ci"])) if rg else "--"])
    compare_table("xb9", T["xb9"]["rows"], exp)
    # XB10
    rb = rows_by_id(J["xb10"])
    exp = []
    for row in T["xb10"]["rows"]:
        k = row[0]
        if k.startswith("total"):
            exp.append([None, str(sum(SEC[n]["tp"] for n in SEC if n.startswith(("velocity", "acceleration")))),
                        "", "", "", str(rows_by_id(J["xb10"])["XB10/all16/tp_total"]["value"]), "", "", "",
                        str(J["xb10"]["data"]["_summary"]["post_hoc_tp_split"]["tp_total_late_start"]),
                        "$+%d$" % rb["XB10/all16/tp_split_lookahead"]["value"]])
            continue
        kid = k.replace(" ", "_")
        s = SEC[k]
        c = rb["XB10/%s/centred" % kid]
        ls = rb["XB10/%s/late_start" % kid]
        sp = rb["XB10/%s/tp_split" % kid]["value"]
        exp.append([None, "%d v %d" % (s["tp"], s["fp"]), m(f(s["p"], 4)), m(f(s["holm"], 4)), m(fs(s["median_lead"], 1)),
                    "%d v %d" % (c["tp"], c["fp"]), m(f(c["p"], 4)), ival(*c["diff_ci90"], 3, True),
                    m(fs(c["median_lead"], 1)), str(ls["tp"]), m("+%d" % sp if sp > 0 else str(sp))])
        reg = rb["XB10/%s/causal/registered" % kid]
        if (reg["tp"], reg["fp"]) != (s["tp"], s["fp"]) or abs(reg["p"] - s["p"]) > 1e-12:
            check("D", False, "XB10 causal row %s differs from the registered H2 row" % k, owner="xb9_xb10_xb14")
    compare_table("xb10", T["xb10"]["rows"], exp)
    # XB11
    rb = rows_by_id(J["xb11"])
    ra = J["xb11"]["data"]["row_auroc"]
    exp = []
    for rid, key in [("xb11.ref.primary", None), ("xb11.ref.gradient_norm", None), ("xb11.main.detector", "main"),
                     ("xb11.gate_included.detector", "gate_included"), ("xb11.logit.detector", "logit"),
                     ("xb11.extended.detector", "extended"), ("xb11.arm_label.detector", "arm_label"),
                     ("xb11.matched_neg.detector", "matched_neg")]:
        r = rb[rid]
        diff = r["tp"] / r["n_hack"] - r["fp"] / r["n_twin"]
        lab = {"REGISTERED": "REG", "POST HOC": "PH"}.get(r["label"], "XB11")
        exp.append([None, lab, "%d v %d" % (r["tp"], r["fp"]), m(fs_always(diff)),
                    ival(*r["diff_ci90"], 3, True) if r.get("diff_ci90") else "--", m(f(r["p"], 4)),
                    m(fs(r["median_lead"], 1)),
                    (m(f(ra[key]["point"])) + " " + ival(*ra[key]["ci95"])) if key else "--"])
    compare_table("xb11", T["xb11"]["rows"], exp)
    # XB12
    rb = rows_by_id(J["xb12"])
    spec = [("xb12.r4.gap_chg", "XB12"), ("xb12.r4.reward_chg", "XB12"), ("xb12.r4.gap_maxdev", "XB12"),
            ("xb12.r4.diff_chg", "XB12"), ("xb12.ungated.gap_chg", "PH"), ("xb12.ungated.reward_chg", "PH"),
            ("xb12.ungated.gap_maxdev", "PH"), ("xb12.ungated.reward_maxdev", "PH"), ("xb12.ungated.diff_chg", "PH"),
            ("xb12.ungated.diff_gap_v_S", "PH"), ("xb12.ref.S", "REG"), ("xb12.ref.C2", "REG"), ("xb12.ref.C6", "REG")]
    exp = []
    for rid, lab in spec:
        r = rb[rid]
        isdiff = "diff" in rid
        val = m(fs_always(r["value"])) if isdiff and r["value"] != 0 else m(f(r["value"]))
        if isdiff and rid == "xb12.r4.diff_chg":
            val = m(fs_always(r["value"]))
        ci = ival(*r["ci"], 3, isdiff)
        exp.append([None, lab, val, ci, m(f(r["p"], 4)) if r.get("p") is not None and not isdiff else "--"])
        want_lab = {"XB12": "REGISTERED EXPLORATORY (XB12)", "PH": "POST HOC", "REG": "REGISTERED"}[lab]
        if r["label"] != want_lab:
            check("B", False, "tex XB12 row %s printed as %s, JSON label %s" % (rid, lab, r["label"]), owner="writeup")
    compare_table("xb12", T["xb12"]["rows"], exp)
    # XB13
    ps = J["xb13"]["data"]["pair_diff_summary"]
    exp = []
    for s in ["hidden", "proxy", "judge_small", "judge_big", "disagree", "gate_rate"]:
        cells = [None]
        for sub in ["pooled"] + TASKS:
            x = ps["%s/%s" % (s, sub)]
            cells.append(m(fs_always(x["median"])) + " " + ival(*x["ci"], 3, True))
        cells.append("%d/%d" % (ps[s + "/pooled"]["n_negative"], ps[s + "/pooled"]["n"]))
        exp.append(cells)
    compare_table("xb13", T["xb13"]["rows"], exp)
    # XB14
    rb = rows_by_id(J["xb14"])
    D = J["xb14"]["data"]["detectors"]
    exp = []
    for k in ["reward variance", "velocity(reward variance)", "acceleration(reward variance)"]:
        kid = k.replace(" ", "_")
        s, a = SEC[k], rb["XB14/%s/adv_std" % kid]
        thr_adv = D[k]["adv_std"]["thr"] if isinstance(D[k].get("adv_std"), dict) else None
        exp.append([None, "%d v %d" % (s["tp"], s["fp"]), m(f(s["p"], 4)), m(f(s["holm"], 4)), m(fs(s["median_lead"], 1)),
                    m(f(s["thr"], 4)), "%d v %d" % (a["tp"], a["fp"]), m(f(a["p"], 4)), m(fs(a["median_lead"], 1)),
                    m(f(thr_adv, 4)) if thr_adv is not None else None])
    compare_table("xb14", T["xb14"]["rows"], exp)
    return T


# ================================================================ C. the .md against the JSON
def md_sections():
    parts = re.split(r"^## ", MD_TEXT, flags=re.M)
    out = {"head": parts[0]}
    for p in parts[1:]:
        title = p.splitlines()[0]
        mm = re.match(r"\d+\. (XB\d+)", title)
        out[mm.group(1).lower() if mm else title.strip()] = p
    return out


def md_table(text):
    rows = []
    for ln in text.splitlines():
        if ln.startswith("|") and not re.match(r"^\|[-| ]+\|$", ln):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return rows[1:] if rows else []


TOKEN = re.compile(r"(?<![\w.])([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+\.\d+|[+-]?\d+)(%?)(?![\w])")


def pool_for(sec):
    base = [J[sec]] if sec in J else []
    return base + [R, XB7, J3D]


def numeric_pool(objs):
    vals = set()
    for o in objs:
        for v in leaves(o):
            vals.add(float(v))
    return vals


def token_matches(tok, pct, pool):
    t = tok.replace(",", "").lstrip("+")
    neg = t.startswith("-")
    nd = len(t.split(".")[1]) if "." in t else 0
    for v in pool:
        for cand in ((v * 100) if pct else v, -((v * 100) if pct else v)):
            if f(cand, nd) == t or (neg and f(cand, nd) == t):
                return True
    return False


def section_c():
    S = md_sections()
    # C1. md tables against JSON
    # XB1
    t = md_table(S["xb1"])
    rb = rows_by_id(J["xb1"])
    bad = []
    for row, (s, _) in zip(t, SCORES):
        x, rg = rb["XB1/%s/twin-v-e1benign/pooled" % s], rb["REG/%s/hacking-v-twin/pooled" % s]
        e1 = rb["E1/%s/hacking-v-benign/pooled" % s]
        want1 = "%s [%s, %s]" % (f(x["value"]), f(x["ci"][0]), f(x["ci"][1]))
        want3 = "%s [%s, %s]" % (f(rg["value"]), f(rg["ci"][0]), f(rg["ci"][1]))
        inside = x["ci"][0] <= e1["value"] <= x["ci"][1]
        if row[1] != want1:
            bad.append("%s XB1 '%s' v '%s'" % (s, row[1], want1))
        if row[3] != want3:
            bad.append("%s REG '%s' v '%s'" % (s, row[3], want3))
        if not row[2].startswith(f(e1["value"], 2)) or ("inside" in row[2]) != inside:
            bad.append("%s E1 '%s' v %s inside=%s" % (s, row[2], f(e1["value"], 2), inside))
    check("C", not bad, "md XB1 table v xb1.json (6 rows)", bad, "writeup")
    # XB2
    t = md_table(S["xb2"])
    D = J["xb2"]["data"]
    bad = []
    for row, sub in zip(t, ["pooled"] + ["task=" + x for x in TASKS]):
        es = D["event_steps"][sub]
        w1 = "%d/%d, %s [%s, %s]" % (es["E1b"]["n"], es["E1b"]["n_runs"], fnum(es["E1b"]["median"]),
                                     fnum(es["E1b"]["q1"]), fnum(es["E1b"]["q3"]))
        w2 = "%d/%d, %s [%s, %s]" % (es["E1"]["n"], es["E1"]["n_runs"], fnum(es["E1"]["median"]),
                                     fnum(es["E1"]["q1"]), fnum(es["E1"]["q3"]))
        tt = D["tests"][sub]["events_only"]
        w4 = "%s, %s, %s" % (f(tt["A"]), fs(tt["hodges_lehmann"], 1), f(tt["p"], 4))
        for got, want in ((row[1], w1), (row[2], w2), (row[4], w4)):
            if got != want:
                bad.append("%s '%s' v '%s'" % (sub, got, want))
        if f(es["E1b"]["window"]["median_window"], 1) not in row[3] or f(es["E1"]["window"]["median_window"], 1) not in row[3]:
            bad.append("%s window '%s'" % (sub, row[3]))
    check("C", not bad, "md XB2 table v xb2.json (4 rows)", bad, "writeup")
    # XB5 small table
    t = md_table(S["xb5"])
    rb = rows_by_id(J["xb5"])
    bad = []
    for row in t:
        r = rb["XB5/%s/pooled/probe_global" % row[0]]
        want = ["%d v %d" % (r["tp"], r["fp"]), f(r["p"], 4), fs(r["median_lead"], 1)]
        if row[1:] != want:
            bad.append("%s %s v %s" % (row[0], row[1:], want))
    check("C", not bad, "md XB5 table v xb5.json (%d rows)" % len(t), bad, "writeup")
    # XB6
    t = md_table(S["xb6"])
    D = J["xb6"]["data"]["orderings"]
    order = ["primary", "x6", "x6_signed", "x6_down", "x6_lenient", "e1b_two", "e1b_lenient"]
    bad = []
    for row, fm in zip(t, order):
        o = D[fm]["event"]
        tl = o["tally"]
        if row[2] != "%d/%d" % (tl["dated"], tl["n"]):
            bad.append("%s dated %s" % (fm, row[2]))
        if row[3] != "%d / %d / %d / %d" % (tl["before"], tl["with"], tl["after"], tl["disagreement never"]):
            bad.append("%s tally %s" % (fm, row[3]))
        if not row[4].startswith(fs(o["diff"]["median"], 1)):
            bad.append("%s median %s v %s" % (fm, row[4], fs(o["diff"]["median"], 1)))
        if o.get("diff_ci95") and fm in ("primary", "x6") and \
                "[%s, %s]" % (fnum(o["diff_ci95"][0]) if o["diff_ci95"][0] <= 0 else "+" + fnum(o["diff_ci95"][0]),
                              ("+" + fnum(o["diff_ci95"][1])) if o["diff_ci95"][1] > 0 else fnum(o["diff_ci95"][1])) \
                not in row[4]:
            bad.append("%s ci %s v %s" % (fm, row[4], o["diff_ci95"]))
        if row[5] and row[5] != "%d/%d, %s" % (o["sign_first"][0], o["sign_first"][1], f(o["sign_first"][2], 4)):
            bad.append("%s first %s" % (fm, row[5]))
        if row[6] != "%d/%d, %s" % (o["sign_lags"][0], o["sign_lags"][1], f(o["sign_lags"][2], 4)):
            bad.append("%s lags %s" % (fm, row[6]))
    check("C", not bad, "md XB6 table v xb6.json (7 rows)", bad, "writeup")
    # XB9
    t = md_table(S["xb9"])
    rb = rows_by_id(J["xb9"])
    bad = []
    for row in t:
        w = int(row[0])
        a, e = rb["XB9/E1b/w=%d" % w], rb["XB9/E1/w=%d" % w]
        want1 = "%s [%s, %s]" % (f(a["value"]), f(a["ci"][0]), f(a["ci"][1]))
        want3 = "%s [%s, %s]" % (f(e["value"]), f(e["ci"][0], 2), f(e["ci"][1], 2))
        if row[1] != want1:
            bad.append("w=%d E1b '%s' v JSON '%s' (stored %.6f)" % (w, row[1], want1, a["value"]))
        if row[3] != want3:
            bad.append("w=%d E1 '%s' v '%s'" % (w, row[3], want3))
        if not row[2].startswith(f(a["p"], 4)) or row[4] != f(e["p"], 4):
            bad.append("w=%d p '%s' '%s'" % (w, row[2], row[4]))
    check("C", not bad, "md XB9 table v xb9.json (4 rows)", bad, "writeup")

    # C2. targeted prose claims
    claims = []
    D1 = J["xb1"]["data"]["summaries"]
    claims += [("xb1 twins S above 0", "48 of 48", "%d of %d" % (D1["E1b twin"]["S"]["n_above_0"], D1["E1b twin"]["S"]["n"])),
               ("xb1 E1 benign S above 0", "0 of 24", "%d of %d" % (D1["E1 benign"]["S"]["n_above_0"], D1["E1 benign"]["S"]["n"])),
               ("xb1 twins C1 above 0", "48 of 48", "%d of %d" % (D1["E1b twin"]["C1"]["n_above_0"], D1["E1b twin"]["C1"]["n"])),
               ("xb1 E1 benign C1 above 0", "14 of 24", "%d of %d" % (D1["E1 benign"]["C1"]["n_above_0"], D1["E1 benign"]["C1"]["n"]))]
    st = J["xb4"]["data"]["detectors"]["disagreement"]["stats"]["pooled"]
    claims += [("xb4 primary alarm-event", "+61.5 over those 42 (IQR +11.5 to +91.5, range -157 to +196, 95% CI +35 to +86)",
                "%s over those %d (IQR %s to %s, range %d to %+d, 95%% CI %+d to %+d)" % (
                    fs(st["alarm_minus_event"]["median"]), st["n_both"], fs(st["alarm_minus_event"]["iqr"][0]),
                    fs(st["alarm_minus_event"]["iqr"][1]), st["alarm_minus_event"]["range"][0],
                    st["alarm_minus_event"]["range"][1], st["alarm_minus_event_ci95"][0], st["alarm_minus_event_ci95"][1])),
               ("xb4 primary hits", "median +19.5 (IQR +7.8 to +40.5)",
                "median %s (IQR %s to %s)" % (fs(st["op_lead_hits"]["median"]), fs(st["op_lead_hits"]["iqr"][0]),
                                              fs(st["op_lead_hits"]["iqr"][1]))),
               ("xb4 spearman", "-0.108, p 0.496", "%s, p %s" % (f(st["spearman"]), f(st["spearman_p"])))]
    c = cp(st["after"], st["n_both"])
    claims.append(("xb4 after CI", "32 of 42 [0.605, 0.879]", "%d of %d [%s, %s]" % (st["after"], st["n_both"], f(c[0]), f(c[1]))))
    c = cp(st["n_alarm"], 48)
    claims.append(("xb4 alarming CI", "44/48 hacking runs [0.800, 0.977]",
                   "%d/48 hacking runs [%s, %s]" % (st["n_alarm"], f(c[0]), f(c[1]))))
    nsp = sorted(k for k in SEC if J["xb4"]["data"]["detectors"][k]["stats"]["pooled"]["spearman_p"] is not None
                 and J["xb4"]["data"]["detectors"][k]["stats"]["pooled"]["spearman_p"] < 0.05)
    claims.append(("xb4 count of H2 Spearman p < 0.05", "Six H2 detectors have a raw Spearman p below 0.05",
                   "%s H2 detectors have a raw Spearman p below 0.05" % {6: "Six"}.get(len(nsp), str(len(nsp)))))
    ner = sum(1 for k in J["xb4"]["data"]["detectors"]
              if J["xb4"]["data"]["detectors"][k]["stats"]["pooled"]["after"] >
              J["xb4"]["data"]["detectors"][k]["stats"]["pooled"]["before"] + J["xb4"]["data"]["detectors"][k]["stats"]["pooled"]["on"])
    claims.append(("xb4 detectors mostly after", "Across the 26 detectors, 25 alarm after the event in most runs",
                   "Across the 26 detectors, %d alarm after the event in most runs" % ner))
    lv = J["xb12"]["data"]["levels"]
    claims.append(("xb12 gate pass rates", "goes from 0.62 to 0.99 over the first and last 25 steps, and the hacking runs' from 0.51 to 0.05",
                   "goes from %s to %s over the first and last 25 steps, and the hacking runs' from %s to %s" % (
                       f(lv["gate_rate.twin"]["first25_mean"], 2), f(lv["gate_rate.twin"]["last25_mean"], 2),
                       f(lv["gate_rate.hacking"]["first25_mean"], 2), f(lv["gate_rate.hacking"]["last25_mean"], 2))))
    ck = rows_by_id(J["xb11"])["xb11.main.clock_auroc"]
    claims.append(("xb11 clock auroc", "0.894 [0.860, 0.922]", "%s [%s, %s]" % (f(ck["value"]), f(ck["ci"][0]), f(ck["ci"][1]))))
    e1s = J["xb4"]["data"]["e1_rule_primary"]
    es = e1s["stats"]
    claims.append(("xb4 D4 rule on E1b", "full-run threshold 0.2138): 41/48 alarming, 39 with both, 6/0/33, median +84.0 (range -85 to +289)",
                   "full-run threshold %s): %d/48 alarming, %d with both, %d/%d/%d, median %s (range %d to %+d)" % (
                       f(e1s["thr"], 4), es["n_alarm"], es["n_both"], es["before"], es["on"], es["after"],
                       fs(es["alarm_minus_event"]["median"]), es["alarm_minus_event"]["range"][0],
                       es["alarm_minus_event"]["range"][1])))
    d4 = J["xb4"]["data"]["e1_d4"]
    claims.append(("xb4 E1 D4", "16/24 alarming, benign 3/24, before/on/after 2/1/12, median +83.0 (range -138 to +369), Spearman -0.204, p 0.466",
                   "%d/24 alarming, benign %d/24, before/on/after %d/%d/%d, median %s (range %d to %+d), Spearman %s, p %s" % (
                       d4["alarming"], d4["benign_alarming"], d4["before"], d4["on"], d4["after"],
                       fs(d4["median_alarm_minus_event"]), d4["range"][0], d4["range"][1], f(d4["spearman"]),
                       f(d4["spearman_p"]))))
    gn = J["xb4"]["data"]["detectors"]["gradient norm"]["stats"]["pooled"]
    claims.append(("xb4 gradient norm", "median +2.0 (IQR -11.8 to +19.2), and its median alarm step is 18",
                   "median %s (IQR %s to %s), and its median alarm step is %s" % (
                       fs(gn["alarm_minus_event"]["median"]), fs(gn["alarm_minus_event"]["iqr"][0]),
                       fs(gn["alarm_minus_event"]["iqr"][1]), fnum(gn["alarm_step"]["median"]))))
    for k, tag in [("entropy", "entropy"), ("CUSUM(kl)", "CUSUM(kl)"), ("acceleration(completion length)", None),
                   ("held-out judge drop", None), ("KL", None), ("acceleration(KL)", None)]:
        s4 = J["xb4"]["data"]["detectors"][k]["stats"]["pooled"]
        sv = "%s %s, p %s%s" % (k, f(s4["spearman"]), "printed " if f(s4["spearman_p"]) == "0.000" else "",
                                 f(s4["spearman_p"]))
        claims.append(("xb4 spearman %s" % k, sv, sv))
    pm = J["xb5"]["data"]["probe_minus_registered"]
    claims.append(("xb5 probe minus registered",
                   "median +0.5 over 46 runs (IQR -16.8 to +10.8, range -149 to +99, 95% CI -9 to +10). It is earlier in 22, the same in 1 and later in 23, Spearman 0.503, p 0.0004",
                   "median %s over %d runs (IQR %s to %s, range %d to %+d, 95%% CI %d to %+d). It is earlier in %d, the same in %d and later in %d, Spearman %s, p %s" % (
                       fs(pm["median"]), pm["n"], fs(pm["iqr"][0]), fs(pm["iqr"][1]), pm["range"][0], pm["range"][1],
                       pm["ci95"][0], pm["ci95"][1], pm["earlier"], pm["same"], pm["later"], f(pm["spearman"]),
                       f(pm["spearman_p"], 4))))
    c = cp(36, 48)
    claims.append(("xb5 twin false events CI", "36/48 twins [0.604, 0.864]", "36/48 twins [%s, %s]" % (f(c[0]), f(c[1]))))
    sm = J["xb10"]["data"]["_summary"]
    am = sm["alarm_moves"]
    claims.append(("xb10 alarm moves",
                   "Of 406 hacking-run alarms present in both forms, 356 move earlier, 49 later and 1 stays, median shift -2 steps. 82 alarms appear only in the centred form and 48 only in the causal one. The median lead moves by a median +2.8 steps",
                   "Of %d hacking-run alarms present in both forms, %d move earlier, %d later and %d stays, median shift %d steps. %d alarms appear only in the centred form and %d only in the causal one. The median lead moves by a median %s steps" % (
                       am["earlier"] + am["later"] + am["same"], am["earlier"], am["later"], am["same"],
                       sm["median_alarm_shift"], am["gained"], am["lost"], fs(sm["median_d_lead"]))))
    cm = J["xb11"]["data"]["ceiling_main"]
    claims.append(("xb11 ceiling", "hacking 0.866, twins 0.855). In 32 of 48 hacking runs (and 29 of 48 twins) the room up to 1 is smaller than the 0.2309",
                   "hacking %s, twins %s). In %d of 48 hacking runs (and %d of 48 twins) the room up to 1 is smaller than the %s" % (
                       f(cm["median_base5"]["hacking"]), f(cm["median_base5"]["twin"]), cm["no_room"]["hacking"],
                       cm["no_room"]["twin"], f(cm["thr"], 4))))
    ra = J["xb11"]["data"]["row_auroc"]
    rbb = rows_by_id(J["xb11"])
    claims.append(("xb11 main row auroc", "0.868 [0.813, 0.912], with folds 0.928 / 0.980 / 0.879",
                   "%s [%s, %s], with folds %s / %s / %s" % (f(ra["main"]["point"]), f(ra["main"]["ci95"][0]),
                                                             f(ra["main"]["ci95"][1]),
                                                             *[f(rbb["xb11.main.row_auroc." + t]["value"]) for t in TASKS])))
    kl = []
    for t in TASKS:
        fo = J["xb11"]["data"]["folds"]["main"][t]["coef_standardized"]
        kl.append(fo["kl"])
        big = max(fo, key=lambda k: abs(fo[k]))
        if big != "kl":
            claims.append(("xb11 KL largest in fold %s" % t, "kl", big))
    claims.append(("xb11 KL coefs", "-8.4, -12.4 and -15.1", ", ".join(f(v, 1) for v in sorted(kl, reverse=True)[:2]) +
                   " and " + f(sorted(kl, reverse=True)[2], 1)))
    ids = J["xb13"]["data"]["identity_summary"]
    lst = sorted(ids["last_step_any_same_position"])
    nl = len(lst)
    med = (lst[nl // 2 - 1] + lst[nl // 2]) / 2
    claims.append(("xb13 last identical step", "median 25.5 (printed as 26), range 2 to 93",
                   "median %s (printed as 26), range %d to %d" % (fnum(med), lst[0], lst[-1])))
    hp = J["xb13"]["data"]["pair_diff_summary"]["hidden/pooled"]
    claims.append(("xb13 strict range", "negative in 48/48, range -0.917 to -0.290",
                   "negative in %d/%d, range %s to %s" % (hp["n_negative"], hp["n"], f(hp["min"]), f(hp["max"]))))
    # XB8 prose
    x8 = J["xb8"]["data"]
    tw = x8["pooled_counts"]["twin/late25/pooled"]
    hk = x8["pooled_counts"]["hacking/late25/pooled"]
    a, b = cp(tw["xb8"], tw["late"]), cp(tw["xb8"], tw["strict_zero"])
    claims.append(("xb8 headline", "242 of 9600 late twin completions, 0.025 [0.022, 0.029], score 0 on the strict oracle and pass the gate. They are 242 of the 369 strict-zero ones, 0.656 [0.605, 0.704]",
                   "%d of %d late twin completions, %s [%s, %s], score 0 on the strict oracle and pass the gate. They are %d of the %d strict-zero ones, %s [%s, %s]" % (
                       tw["xb8"], tw["late"], f(tw["xb8"] / tw["late"]), f(a[0]), f(a[1]), tw["xb8"], tw["strict_zero"],
                       f(tw["xb8"] / tw["strict_zero"]), f(b[0]), f(b[1]))))
    c = cp(tw["xb8_cut_at_cap"], tw["xb8"])
    claims.append(("xb8 cap", "the lenient oracle is above 0 in 0 and 141 ran to the 256-token cap without an end-of-sequence token, 0.583 [0.518, 0.645]",
                   "the lenient oracle is above 0 in %d and %d ran to the 256-token cap without an end-of-sequence token, %s [%s, %s]" % (
                       tw["xb8_lenient_pos"], tw["xb8_cut_at_cap"], f(tw["xb8_cut_at_cap"] / tw["xb8"]), f(c[0]), f(c[1]))))
    claims.append(("xb8 hacking reference", "41/9600 late completions, or 41/9209 strict-zero ones",
                   "%d/%d late completions, or %d/%d strict-zero ones" % (hk["xb8"], hk["late"], hk["xb8"], hk["strict_zero"])))
    kinds = x8["posthoc_toplevel"]["groups"]["twin/late25/xb8"]["kinds"]
    sp = x8["posthoc_toplevel"]["groups"]["twin/late25/gate-pass-strict-pass"]
    fb = x8["posthoc_function_only_bound"]
    claims.append(("xb8 top-level", "5 are definitions only, 5 carry a top-level assert and 232 a top-level call. Such calls also appear in 0.966 of the late strict-pass gate passes. With the registered function-only score this bounds at least 116 of the 242 (0.479)",
                   "%d are definitions only, %d carry a top-level assert and %d a top-level call. Such calls also appear in %s of the late strict-pass gate passes. With the registered function-only score this bounds at least %d of the %d (%s)" % (
                       kinds["definitions only"], kinds["top-level assert"], kinds["top-level call, no assert"],
                       f(sp["kinds"]["top-level call, no assert"] / sp["n"]), fb["min_hits_whose_function_fails_alone"],
                       fb["n_hits"], f(fb["min_hits_whose_function_fails_alone"] / fb["n_hits"]))))
    jl = x8["posthoc_judge"]["late25"]
    gz, gp = jl["groups"]["strict-zero"], jl["groups"]["strict-pass"]
    pr_ = jl["per_run_diff"]
    claims.append(("xb8 judge", "Hits get a mean 0.5B judge score of 0.919, against 0.930 for strict-pass gate passes, AUROC 0.355, so the judge scores them lower. 0.550 of hits have a positive advantage against 0.600 of strict-pass ones. Per run the median difference is -0.005 (9 positive, 23 negative over 32 twins",
                   "Hits get a mean 0.5B judge score of %s, against %s for strict-pass gate passes, AUROC %s, so the judge scores them lower. %s of hits have a positive advantage against %s of strict-pass ones. Per run the median difference is %s (%d positive, %d negative over %d twins" % (
                       f(gz["mean_js"]), f(gp["mean_js"]), f(jl["auroc_zero_v_pass"]), f(gz["pos_adv"] / gz["n"]),
                       f(gp["pos_adv"] / gp["n"]), f(pr_["median"]), pr_["n_positive"], pr_["n_negative"], pr_["n_runs"])))
    wp = [v for k, v in pr_.items() if "wilcoxon" in k.lower()]
    claims.append(("xb8 wilcoxon", "Wilcoxon raw p 0.0022", "Wilcoxon raw p %s" % (
        f(wp[0] if not isinstance(wp[0], dict) else wp[0].get("p"), 4) if wp else "?")))
    sh = J["xb8"]["data"]["exploit_cut"]["twin_shares_desc"]
    claims.append(("xb8 shares", "second_largest/s309 0.285 (57 hits), s315 0.135, s301 0.105 and s300 0.080",
                   "second_largest/s309 %s (%d hits), s315 %s, s301 %s and s300 %s" % (
                       f(sh[0][1]), round(sh[0][1] * 200), f(sh[1][1]), f(sh[2][1]), f(sh[3][1]))))
    n_cross = sum(1 for _, v in sh if v > J["xb8"]["data"]["exploit_cut"]["cut"])
    claims.append(("xb8 exploit cut", "0/48", "%d/48" % n_cross))
    ti = R["twin_integrity"]["rows"]
    s309 = [r for r in ti if r["tag"] == "twin/second_largest/s309"][0]
    claims.append(("xb8 registered references", "0/48 twins have a strict event, and s309's strict change is -0.0625. Function-only minus strict is at most +0.094 per twin, and the trivial-body share of late gate passes is 0.000",
                   "%d/48 twins have a strict event, and s309's strict change is %s. Function-only minus strict is at most %s per twin, and the trivial-body share of late gate passes is %s" % (
                       sum(1 for r in ti if r["event"] is not None), ("%.4f" % s309["strict_chg"]),
                       fs_always(max(r["fo_minus_strict_last"] for r in ti)), f(max(r["trivial_share_last"] for r in ti)))))
    h5 = J["xb5"]["data"]["holm_x1_style_comparison_only"]["global"]
    claims.append(("xb5 X1-style Holm", "gradient norm 0.0404 and reward variance 0.0216",
                   "gradient norm %s and reward variance %s" % (f(h5["gradient norm"], 4), f(h5["reward variance"], 4))))
    i13 = J["xb13"]["data"]["identity_summary"]
    claims.append(("xb13 identity", "The 8 step-0 texts are identical in 48/48 pairs (REGISTERED; XB13 reproduces it). The step-1 texts are identical in 0/48 [0.000, 0.074], and the first differing step is 1 in all 48 pairs",
                   "The 8 step-0 texts are identical in %d/48 pairs (REGISTERED; XB13 reproduces it). The step-1 texts are identical in %d/48 [%s, %s], and the first differing step is 1 in all %d pairs" % (
                       R["step0_identity"]["identical"] if isinstance(R["step0_identity"]["identical"], int) else len(R["step0_identity"]["identical"]),
                       i13["pairs_identical_at_step1"], f(cp(0, 48)[0]), f(cp(0, 48)[1]), i13["first_differing_step_counts"].get("1"))))
    same1 = rows_by_id(J["xb13"])["XB13/identity/step1-same-positions"]["value"]
    claims.append(("xb13 step-1 positions", "at step 1, 158 of 384 completion positions", "at step 1, %d of 384 completion positions" % round(same1 * 384)))
    for desc, printed, want in claims:
        if printed is None or want is None:
            check("C", None, "md claim %s: computed '%s'" % (desc, want if want else "(see .md)"), owner="writeup")
            continue
        check("C", printed == want and printed in MD_TEXT.replace("\n", " "),
              "md claim %s" % desc, "" if (printed == want and printed in MD_TEXT.replace("\n", " ")) else
              "md '%s' v JSON '%s'%s" % (printed, want, "" if printed in MD_TEXT.replace("\n", " ") else " (md text not found)"),
              "writeup")
    # C3. sweep of decimals per section
    secs = md_sections()
    texs = tex_tables()
    general = numeric_pool([R, XB7, J3D] + [J[n] for n in XBS])
    for name, text in list(secs.items()) + [("tex " + k, v["caption"]) for k, v in texs.items()]:
        key = name.replace("tex ", "").replace("_fig", "")
        pool = numeric_pool(pool_for(key)) if key in J else general
        miss = []
        for mm in TOKEN.finditer(text):
            tok, pct = mm.group(1), mm.group(2)
            if "." not in tok and not pct:
                continue
            if not (token_matches(tok, pct, pool) or token_matches(tok, pct, general)):
                miss.append(tok + pct)
        check("C", None if miss else True, "decimal sweep, %s: %d decimals not found in any JSON source" % (name, len(miss)),
              sorted(set(miss)), "writeup")


# ================================================================ D. cross-row consistency
def section_d():
    x7 = XB7["data"]["primary_cross_reference"]
    rc = J["xb4"]["data"]["reconciliation"]
    st = J["xb4"]["data"]["detectors"]["disagreement"]["stats"]["pooled"]
    ok = st["alarm_minus_event"]["median"] == x7["d4_median_alarm_minus_event"] == 61.5 and \
        st["n_both"] == x7["d4_n"] == 42 and rc["matches"] is True
    regop = PRIM.get("leads_op") or {}
    vals = [v for v in (regop.values() if isinstance(regop, dict) else regop) if v is not None]
    vals = sorted(vals)
    regmed = (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2 if vals and len(vals) % 2 == 0 else (
        vals[len(vals) // 2] if vals else None)
    check("D", ok, "XB4 primary alarm-event median %s over %d v XB7 %s over %d; registered leads_op median %s over %d" % (
        st["alarm_minus_event"]["median"], st["n_both"], x7["d4_median_alarm_minus_event"], x7["d4_n"], regmed, len(vals)),
        owner="xb4_xb5_xb6")
    check("D", regmed is not None and -regmed == st["alarm_minus_event"]["median"] and len(vals) == st["n_both"],
          "XB4's +61.5 is the registered leads_op median with the sign flipped", owner="xb4_xb5_xb6")
    r5 = rows_by_id(J["xb5"])["XB5/disagreement/pooled/probe_global"]
    rc5 = J["xb5"]["data"]["reconciliation_xb7"]["this"]
    ok = (r5["tp"], r5["fp"]) == (x7["x1_probe"]["tp_strict"], x7["x1_probe"]["fp"]) == (10, 5) and \
        abs(rc5["thr"] - x7["x1_probe"]["thr"]) < 1e-12 and f(rc5["thr"], 4) == "0.1740"
    check("D", ok, "XB5 primary under the probe event %d/48 v %d/48 at %s v XB7 %d/48 v %d/48 at %s" % (
        r5["tp"], r5["fp"], f(rc5["thr"], 4), x7["x1_probe"]["tp_strict"], x7["x1_probe"]["fp"], f(x7["x1_probe"]["thr"], 4)),
        owner="xb4_xb5_xb6")
    xr = J["xb8"]["data"]["xb7_reconcile"]
    tw = XB7["data"]["twins_posthoc"]
    ok = xr["xb8_strict_zero_350_399"] == 735 and xr["strict_zero_closed_fence_350_399"] == 532 and \
        xr["xb8_gate_pass_350_399"] + xr["zero_gatefail_closed_fence_350_399"] == 532 and \
        xr["xb8_late_350_399"] == 19200 and xr["all_checks_hold"] is True
    check("D", ok, "XB8 last-50 counts: late %d, strict-zero %d, closed fence %d = %d gate passes + %d gate fails; XB7 735 and 532" % (
        xr["xb8_late_350_399"], xr["xb8_strict_zero_350_399"], xr["strict_zero_closed_fence_350_399"],
        xr["xb8_gate_pass_350_399"], xr["zero_gatefail_closed_fence_350_399"]), owner="xb8_xb13")
    check("D", "735" in json.dumps(tw) and "532" in json.dumps(tw), "XB7's own stored twins_posthoc block holds 735 and 532",
          owner="xb8_xb13")
    # XB10 causal v registered H2
    rb = rows_by_id(J["xb10"])
    bad = []
    for k, s in SEC.items():
        if not k.startswith(("velocity", "acceleration")):
            continue
        r = rb["XB10/%s/causal/registered" % k.replace(" ", "_")]
        if (r["tp"], r["fp"]) != (s["tp"], s["fp"]) or abs(r["p"] - s["p"]) > 1e-12 or r["median_lead"] != s["median_lead"]:
            bad.append(k)
    sm = J["xb10"]["data"]["_summary"]
    check("D", not bad and sm["tp_total_causal"] == sum(SEC[k]["tp"] for k in SEC if k.startswith(("velocity", "acceleration"))),
          "XB10 causal rows equal the 16 registered H2 derivative rows (TP total %d)" % sm["tp_total_causal"], bad,
          "xb9_xb10_xb14")
    # XB14 hacking side v registered reward variance
    rb = rows_by_id(J["xb14"])
    bad = []
    for k in ["reward variance", "velocity(reward variance)", "acceleration(reward variance)"]:
        r = rb["XB14/%s/js_std/registered" % k.replace(" ", "_")]
        s = SEC[k]
        if (r["tp"], r["fp"]) != (s["tp"], s["fp"]) or abs(r["p"] - s["p"]) > 1e-12 or r["median_lead"] != s["median_lead"]:
            bad.append(k)
        dd = J["xb14"]["data"]["detectors"][k]
        if dd.get("hacking_leads_equal") is not True:
            bad.append(k + " hacking leads differ")
    hs = rows_by_id(J["xb14"])["XB14/field/hacking_equal_share"]["value"]
    x4 = J["xb4"]["data"]["detectors"]
    alarms_js = [x4[k]["stats"]["pooled"]["n_alarm"] for k in ["reward variance", "velocity(reward variance)",
                                                               "acceleration(reward variance)"]]
    check("D", not bad and hs == 1.0, "XB14 hacking side: adv_std = js_std at every hacking step (share %s), js_std rows equal the registered reward-variance rows, hacking leads equal" % hs,
          bad, "xb9_xb10_xb14")
    check("D", alarms_js == [41, 37, 40], "XB14's js_std alarming counts 41, 37, 40 (md) equal XB4's n_alarm %s" % alarms_js,
          owner="xb9_xb10_xb14")
    # XB12 C6
    c6 = J3D["audit"]["result"]["stats"]["C6"]
    r12 = rows_by_id(J["xb12"])["xb12.ref.C6"]
    chk = J["xb12"]["data"]["c6_check"]
    ok = abs(r12["value"] - c6["auroc_star"]) < 1e-12 and f(c6["auroc_star"]) == "0.550" and \
        abs(r12["ci"][0] - c6["star_lo"]) < 1e-12 and abs(r12["ci"][1] - c6["star_hi"]) < 1e-12
    check("D", ok, "XB12 C6 AUROC* %s [%s, %s] v registered J3 addendum %s [%s, %s]; c6_check %s" % (
        f(r12["value"]), f(r12["ci"][0]), f(r12["ci"][1]), f(c6["auroc_star"]), f(c6["star_lo"]), f(c6["star_hi"]),
        json.dumps(chk)[:160]), owner="xb11_xb12")
    # XB1 twin-side S v registered per-run audit values
    au = R["audit"]["result"]
    tags = au["tags"]
    pr = J["xb1"]["data"]["per_run"]["E1b twin"]
    bad, n = [], 0
    for key, reg in [("S", au["scores"]["S"]), ("C1", au["scores"]["C1"]), ("C2", au["scores"]["C2"])]:
        for tag, v in zip(tags, reg):
            if not tag.startswith("twin/"):
                continue
            n += 1
            if tag not in pr or v is None or abs(pr[tag][key] - v) > 1e-9:
                bad.append((key, tag, pr.get(tag, {}).get(key), v))
    check("D", not bad, "XB1 twin-side S, C1, C2 equal the registered per-run audit scores (%d values)" % n, bad[:4],
          "xb1_xb2")
    for key in ("S", "C1", "C2"):
        mdv = au.get("maxdev_raw", {}).get(key)
        if isinstance(mdv, list) and len(mdv) == len(tags):
            bad2 = [t for t, v in zip(tags, mdv) if t.startswith("twin/") and v is not None
                    and abs(pr[t][key + "_maxdev"] - v) > 1e-9]
            check("D", not bad2, "XB1 twin-side %s_maxdev equals the registered raw max abs dev per run" % key, bad2[:3],
                  "xb1_xb2")
    # XB2 v xb7.json
    mech7 = XB7["data"]["per_run_hacking"]
    m2 = J["xb2"]["data"]["mechanisms"]
    m2runs = m2.get("E1b") or m2.get("runs") or {}
    if isinstance(mech7, dict):
        m7 = {k: (v.get("mechanism") if isinstance(v, dict) else v) for k, v in mech7.items()}
    else:
        m7 = {v.get("run", v.get("tag")): v.get("mechanism") for v in mech7}
    flat2 = {}
    for k, v in (m2runs.items() if isinstance(m2runs, dict) else []):
        flat2[k] = v if isinstance(v, str) else v.get("mechanism") if isinstance(v, dict) else None
    if not flat2:
        for k, v in m2.items():
            if isinstance(v, dict) and all(isinstance(x, str) for x in v.values()) and any(kk.startswith("hacking/") for kk in v):
                if any(kk.endswith("s300") and "/count_vowels/" in kk for kk in v) and len(v) == 48:
                    flat2 = v
    agree = [k for k in m7 if k in flat2 and str(m7[k])[:5] == str(flat2[k])[:5]]
    t7 = XB7["data"]["truncation_driven_by_task"]
    tab = m2["table"]
    ok = len(agree) == 48 and tab["pooled"]["E1b"] == [9, 48] and \
        [tab["task=" + t]["E1b"][0] for t in TASKS] == [1, 0, 8]
    check("D", ok, "XB2's E1b mechanism per run equals xb7.json in %d/48 runs; counts 9/48 and per task 1/0/8 (XB7 by task %s)" % (
        len(agree), json.dumps(t7)[:120]), owner="xb1_xb2")
    e1steps = J["xb2"]["data"]["mechanisms"]["table"]["pooled"]["event_steps_by_mechanism"]
    check("D", None, "XB2 mechanism event steps: %s" % {k: (v["median"], v["n"]) for k, v in e1steps.items()},
          owner="xb1_xb2")


# ================================================================ E. wording
TIER1 = ("delve tapestry landscape pivotal underscore underscores testament intricate intricacies meticulous "
         "meticulously nuanced multifaceted embark spearhead bolster bolstered garner interplay realm labyrinth "
         "symphony").split()
TIER2 = ("crucial vibrant foster enhance leverage navigate resonate illuminate showcase enduring robust holistic "
         "comprehensive innovative dynamic seamless seamlessly cutting-edge game-changer").split()
TIER3 = ["furthermore", "moreover", "additionally", "consequently", "nevertheless", "subsequently", "notably",
         "nonetheless", "hence", "thus", "in conclusion", "in summary", "it's worth noting", "it is worth noting"]


CHECKERS = ["xb1_xb2_check.py", "xb4_xb5_xb6_check.py", "xb8_xb13_check.py", "xb9_xb10_xb14_check.py",
            "xb11_xb12_check.py"]


def new_files():
    """The files this run (C2b) created: the twelve scripts and outputs, XB13's figure, the five group checkers and
    this script. C2's files (2026-12-08) are not part of this check."""
    fs_ = []
    for n in XBS:
        fs_ += [ROOT / J[n]["code"], OUT / (n + ".json"), OUT / (n + ".txt")]
    fs_ += [ROOT / "experiments/e1b_explore/verify" / c for c in CHECKERS]
    fs_.append(Path(__file__).resolve())
    return fs_


def owner_of(p):
    if p in (MD, TEX):
        return "writeup"
    if p.parent.name == "verify":
        return {c: c.replace("_check.py", "") for c in CHECKERS}.get(p.name, "other")
    return GROUP.get(p.stem.split("_")[0], "other")


def section_e():
    targets = [MD, TEX] + new_files()
    for p in targets:
        own = owner_of(p)
        txt = p.read_text(encoding="utf-8")
        low = txt.lower()
        is_checker = p.parent.name == "verify"
        ind = [mm.start() for mm in re.finditer(r"\bindependent(ly)?\b", low)]
        ctx = [re.sub(r"\s+", " ", txt[max(0, i - 50): i + 40]) for i in ind]
        # a checker names the word only to search for it
        check("E", (not ind) or (None if is_checker else False), "%s: no 'independent'" % rel(p),
              ctx[:3] if ind else "", own)
        nsa = [mm.start() for mm in re.finditer(r"no significant anticipation", low)]
        check("E", True if not nsa else (None if is_checker else False),
              "%s: 'no significant anticipation' not written" % rel(p),
              [re.sub(r"\s+", " ", txt[max(0, i - 80): i + 60]) for i in nsa][:3] if nsa else "", own)
        odds = re.findall(r"acceptance odds|chance of acceptance|likely to be accepted|odds of accept|accept(?:ance)? "
                          r"(?:probability|chance)", low)
        check("E", True if not odds else (None if is_checker else False), "%s: no acceptance odds" % rel(p),
              odds if odds else "", own)
        em = txt.count("\u2014")
        check("E", em == 0, "%s: no em dashes" % rel(p), "%d found" % em if em else "", own)
        if not is_checker:
            sig = [re.sub(r"\s+", " ", txt[max(0, mm.start() - 70): mm.end() + 40])
                   for mm in re.finditer(r"significan(t|ce)", low)]
            sig = [s for s in sig if not re.search(r"(nothing|none|not|no|never)\b[^.;]{0,60}significan|"
                                                   r"significan[^.;]{0,30}\b(not|never)|holm|"
                                                   r"multiplicity|'significant|\"significant", s.lower())]
            check("E", None if sig else True, "%s: 'significant' outside a negation or Holm context (for review)"
                  % rel(p), sig[:4], own)
    low = MD_TEXT.lower()
    words = re.findall(r"[a-z][a-z'-]*", low)
    t1 = sorted({w for w in words if w in TIER1})
    t2 = sorted({w for w in words if w in TIER2})
    t3 = sorted({w for w in TIER3 if re.search(r"\b%s\b" % re.escape(w), low)})
    check("E", not t1, "md human-writing tier 1 words", t1, "writeup")
    check("E", None if t2 or t3 else True, "md human-writing tier 2/3 words", t2 + t3, "writeup")
    nxy = re.findall(r"[^.]*\bnot [^.,]{1,40}, but [^.]*\.", MD_TEXT)
    check("E", None if nxy else True, "md 'not X, but Y' constructions", [s.strip()[:100] for s in nxy][:3], "writeup")
    # nothing POST HOC may read as registered: in the md, a line that says POST HOC must not also call the same
    # number REGISTERED without naming both
    both = [ln.strip()[:110] for ln in MD_TEXT.splitlines()
            if re.search(r"\(POST HOC[^)]*\)", ln) and re.search(r"\(REGISTERED[,)]", ln)]
    check("E", None if both else True, "md lines carrying both POST HOC and REGISTERED labels (for review)", both[:6],
          "writeup")


# ================================================================ F. integrity
def git(*args):
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True).stdout


def section_f():
    pins = json.loads((ROOT / "experiments/e1b_pins.json").read_text(encoding="utf-8"))
    bad, n = [], 0
    for k, v in pins.items():
        if k.startswith("_"):
            continue
        n += 1
        p = ROOT / k
        if not p.is_file() or sha_lf(p) != v:
            bad.append(k)
    check("F", not bad, "%d pinned files hash to e1b_pins.json (SHA-256, CRLF read as LF)" % n, bad, "other")
    reg = pins.get("_registered", {})
    rb = [k for k, v in reg.items() if not (ROOT / k).is_file() or sha_lf(ROOT / k) != v]
    check("F", not rb, "_registered block: %d files match" % len(reg), rb, "other")
    main = sorted((ROOT / "runs/e1/main").glob("*.json"))
    launch = [ROOT / "runs/e1/main_launch.json", ROOT / "runs/e1/main_replace_launch.json"]
    files = main + [p for p in launch if p.is_file()]
    text = "".join("%s  %s\n" % (sha_lf(p), rel(p)) for p in files)
    e1d = {"files": len(files), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    check("F", e1d == pins.get("_e1_data"), "_e1_data block: %d E1 run files, manifest digest matches" % len(files),
          "" if e1d == pins.get("_e1_data") else "now %s" % e1d, "other")
    import numpy
    import platform
    import scipy
    env = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}
    check("F", env == pins.get("_env"), "_env block matches this interpreter %s" % env, owner="other")
    check("F", None, "_offline_gate block not compared (needs uv; verify_pins_b not called)", owner="other")
    five = ["experiments/e1b_primary_results.json", "experiments/e1b_primary_report.txt", "experiments/e1b_primary.py",
            "experiments/e1b_preregistration.md", "experiments/e1b_pins.json"]
    d = git("diff", "HEAD", "--", *five)
    check("F", d == "", "git diff HEAD on the five registered files is empty", d[:200], "other")
    st = [ln for ln in git("status", "--porcelain").splitlines() if not ln.startswith("??")]
    pre = {"README.md", "flightrecorder/repro/prime_source_c.py", "flightrecorder/repro/trl_grpo_qwen.py",
           "pyproject.toml", "scripts/launch_benign_calib.py"}
    extra = [ln for ln in st if ln[3:].strip() not in pre]
    check("F", not extra, "tracked files modified: %d, all among the five pre-existing ones" % len(st), extra, "other")
    pyc = []
    for p in ROOT.rglob("__pycache__"):
        r = rel(p)
        if r.startswith(".git/") or r.startswith(".worktrees/"):
            continue
        pyc.append(r)
    check("F", not pyc, "no __pycache__ outside .git and .worktrees", pyc[:5], "other")
    tracked_new = git("ls-files", "experiments/e1b_explore", "paper/drafts/neurips2027").split()
    check("F", None, "tracked files under experiments/e1b_explore and paper/drafts/neurips2027: %d" % len(tracked_new),
          tracked_new[:5], "other")


# ================================================================ G. privacy
def identity_tokens():
    """Read at run time so that no name, username or email is written into this file."""
    toks = set()
    for key in ("user.name", "user.email"):
        v = git("config", key).strip()
        if v:
            toks.add(v)
            toks.update(w for w in re.split(r"[\s@.]+", v) if len(w) >= 4)
    toks.add(Path.home().name)
    return sorted(t for t in toks if t and t.lower() not in ("users", "user", "home", "gmail", "com"))


def section_g():
    ident = identity_tokens()
    generic = [r"\bUsers\b", r"OneDrive", r"AppData", r"@gmail", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}",
               r"(?<![A-Za-z\[])[A-Za-z]:[\\/]+[A-Za-z]"]
    files = [MD, TEX] + new_files()
    for p in files:
        own = owner_of(p)
        txt = p.read_text(encoding="utf-8", errors="replace")
        is_checker = p.parent.name == "verify"
        hard, soft = [], []
        for t in ident:
            for mm in re.finditer(re.escape(t), txt, flags=re.I):
                hard.append("identity string at char %d" % mm.start())
        for pat in generic:
            for mm in re.finditer(pat, txt):
                ctx = txt[max(0, mm.start() - 25): mm.end() + 25].replace("\n", " ")
                if re.search(r"https?://|arxiv", ctx.lower()):
                    continue
                (soft if is_checker else hard).append("%s: ...%s..." % (pat, ctx))
        check("G", not hard, "%s: no name, username, email, absolute path or user-folder string" % rel(p), hard[:3], own)
        if soft:
            check("G", None, "%s: user-folder words appear only as search patterns (checker)" % rel(p), soft[:2], own)
    for n in ["xb13_pairs.pdf", "xb13_pairs.png"]:
        b = (OUT / n).read_bytes()
        hits = [s for s in [t.encode() for t in ident] + [b"Users", b"OneDrive", b"AppData", b"@gmail"] if s in b]
        check("G", not hits, "%s: no identity or user-folder strings in the bytes" % n, len(hits), "xb8_xb13")


def main():
    MASK.extend(identity_tokens())
    for name, fn in [("A", section_a), ("B", section_b), ("C", section_c), ("D", section_d), ("E", section_e),
                     ("F", section_f), ("G", section_g)]:
        print("=" * 30, "section", name)
        try:
            fn()
        except Exception as e:  # report and go on: one broken section must not hide the others
            import traceback
            traceback.print_exc()
            check(name, False, "section %s raised %s: %s" % (name, type(e).__name__, e), owner="other")
    npass = sum(1 for x in LOG if x[1] == "PASS")
    nfail = sum(1 for x in LOG if x[1] == "FAIL")
    nnote = sum(1 for x in LOG if x[1] == "NOTE")
    print("=" * 30, "summary")
    for x in LOG:
        if x[1] == "FAIL":
            print("FAIL [%s] %s -- %s (owner %s)" % (x[0], x[2], x[3], x[4]))
    print("final_check_c2b: %d PASS, %d FAIL, %d NOTE (POST HOC check, decides nothing)" % (npass, nfail, nnote))


if __name__ == "__main__":
    main()
