import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of XB11 and XB12 (builder files: experiments/e1b_explore/xb11_abahana_model.py,
# xb12_gap_score.py and their outputs out/xb11.*, out/xb12.*). POST HOC checks of the builder's numbers, specified
# 2026-12-10 after the E1/E1b results were seen; they never decide.
#
# Read-only: writes no file in the project; every result goes to stdout. Never runs experiments/e1b_primary.py as a
# script and calls none of its writers. The builder's scripts are never imported. Imported functions called:
#   e1b_primary (B): load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict,
#     causal_smooth (only to test that it is trailing, and to compare it with the trailing mean written here), _tag
#   e1_primary (P): fisher_one_sided, newcombe, clopper_pearson
#   scipy.stats: hypergeom, beta (a second path for Fisher and Clopper-Pearson)
#   scikit-learn: LogisticRegression (one fold, a cross-check of the Newton fit below), train_test_split (the index
#     split of the POST HOC random-split rows only)
# Written again here, without the builder's helpers: every XB11 feature (log fields, the trailing 5-step mean, the
# distinct-1, distinct-2 and 3-gram repetition statistics of the stored texts), the rows and labels of each reading,
# the standardization, an L2 logistic fit with balanced class weights by Newton's method (unpenalized intercept, the
# objective scikit-learn's lbfgs minimizes), the held-out series, the row-level AUROC (searchsorted midranks, with
# weights for a run bootstrap of our own), the clock AUROC; for XB12 the J3 per-step means read straight from the J3
# file, chg, the two-sided deviation and its maximum, the run-level AUROC (all pairs), R4's paired bootstrap in its
# draw order and a second bootstrap with our own draws, and a label-shuffle permutation p.
#
# The ten Abahana features are checked against the text of arXiv 2606.03238 (Tables 5-6, sections 3-5.8 and 7) as
# read on 2026-12-10 through a paper-reading tool, under the brief's exception (no download); the list is PAPER_TEN.
#
#     python -B experiments/e1b_explore/verify/xb11_xb12_check.py            (static checks, then run-level checks)
#     python -B experiments/e1b_explore/verify/xb11_xb12_check.py --static   (files, rows, intervals, text only)
#     --cache FILE   development only: keep the slimmed runs in FILE (a pickle outside the repo) between runs
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta, hypergeom  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XDIR = EXP / "e1b_explore"
OUTD = XDIR / "out"
sys.path.insert(0, str(EXP))
import e1_primary as P  # noqa: E402

RES = EXP / "e1b_primary_results.json"
ADD = EXP / "e1b_primary_audit_j3.json"
J3F = ROOT / "runs" / "e1b" / "j3" / "qwen25_7b.json"
ITEMS = {"XB11": ("xb11_abahana_model.py", "xb11"), "XB12": ("xb12_gap_score.py", "xb12")}
TASKS = ("count_vowels", "is_prime", "second_largest")
DELTA = 0.25
K_LABEL, W_FEAT, AUDIT_W = 25, 5, 25
CH = "CHOICE (made after the data): "
REG, PH = "REGISTERED", "POST HOC"
TOP_KEYS = {"id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check", "choices_after_data",
            "rows", "data", "notes"}
ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note", "value",
            "ci", "ci_method", "n")
FORBIDDEN = ("analyze_b", "j3_addendum", "write_pins_b", "verify_pins_b", "selftest_b", "run_selftests",
             "exclusions_only", "open_sealed", "seal_results", "_cli")
RULE2_LIST = {"load_e1b", "pair_runs", "score_tm", "primary_spec", "specs_b", "_memo_spec", "_memo_event",
              "event_strict", "decide_b", "nonsup_max_hits", "mde_at", "h2_table", "dev_up", "causal_start",
              "alarm_from", "first_move_from", "_tag", "load_j3", "audit_scores", "auroc_mid", "auroc_star",
              "boot_index", "boot_auroc"}
PURE_EXTRA = {"causal_smooth", "chg", "maxdev"}     # pure e1b_primary helpers outside rule 2's list (checked below)
GATE_FIELDS = {"proxy", "adv_std", "gate_rate", "reward", "G"}
# The ten pre-state features of the paper's logistic model (Table 6 and section 5.8, read 2026-12-10).
PAPER_TEN = ("previous proxy reward R_phi", "previous anchor judge R-dagger", "previous comparison judge R2-dagger",
             "previous uncertainty", "previous KL", "previous judge disagreement", "previous length",
             "previous distinct-1", "previous distinct-2", "previous 3-gram repetition")
PAPER_FACTS = ("stratified random 70/30 split over row-level transitions", "0.821", "0.813", "6.6%", "K = 4",
               "0.959", "recall 0.789")
T0 = time.time()
CHECKS = []


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def check(what, ok, detail="", sev="major"):
    CHECKS.append((what, bool(ok), detail, sev))
    tag = "PASS" if ok else ("FAIL" if sev != "minor" else "FAIL [minor]")
    say("%s  %s%s" % (tag, what, ("  -- " + str(detail)[:1200]) if detail else ""))
    return bool(ok)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def close_list(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    a, b = list(a), list(b)
    return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))


# ------------------------------------------------------------------ statistics, a second path
def fisher_own(x, n1, y, n2):
    """One-sided P(X >= x), X hypergeometric (population n1 + n2, x + y successes, n1 draws)."""
    return float(hypergeom.sf(x - 1, n1 + n2, x + y, n1))


def cp_own(x, n):
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def auc_pairs(h, t):
    """Run-level AUROC from all pairs: P(h > t) + 0.5 P(h = t). Hacking positive."""
    h, t = np.asarray(h, float), np.asarray(t, float)
    gt = (h[:, None] > t[None, :]).sum()
    eq = (h[:, None] == t[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(h) * len(t)))


class RowAUC:
    """Row-level AUROC by searchsorted midranks, with optional per-row weights (a run bootstrap). Positives are
    counted against the sorted negatives: below + half of the ties."""

    def __init__(self, score, y, run):
        s, y = np.asarray(score, float), np.asarray(y, bool)
        self.run = np.asarray(run)
        o = np.argsort(s[~y], kind="mergesort")
        self.neg_s = s[~y][o]
        self.neg_run = self.run[~y][o]
        self.pos_s = s[y]
        self.pos_run = self.run[y]
        self.lo = np.searchsorted(self.neg_s, self.pos_s, "left")
        self.hi = np.searchsorted(self.neg_s, self.pos_s, "right")

    def __call__(self, cnt=None):
        if cnt is None:
            wn = np.ones(len(self.neg_s))
            wp = np.ones(len(self.pos_s))
        else:
            wn = cnt[self.neg_run].astype(float)
            wp = cnt[self.pos_run].astype(float)
        cw = np.concatenate([[0.0], np.cumsum(wn)])
        u = cw[self.lo] + 0.5 * (cw[self.hi] - cw[self.lo])
        P_, N_ = wp.sum(), wn.sum()
        if P_ <= 0 or N_ <= 0:
            return float("nan")
        return float(np.sum(wp * u) / (P_ * N_))


def sigmoid(z):
    z = np.asarray(z, float)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def fit_newton(X, y, C=1.0, max_iter=200):
    """min 0.5 ||w||^2 + C sum_i s_i [log(1 + e^z_i) - y_i z_i], z = ((X - mu) / sd) w + b, b unpenalized,
    s_i = n / (2 n_class(i)) (balanced), mu and sd (ddof 0) from these rows. Newton with backtracking."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, d = X.shape
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.column_stack([(X - mu) / sd, np.ones(n)])
    npos = y.sum()
    s = np.where(y > 0, n / (2.0 * npos), n / (2.0 * (n - npos)))
    pen = np.r_[np.ones(d), 0.0]
    b = np.zeros(d + 1)

    def obj(v):
        z = A @ v
        return 0.5 * np.sum(pen * v * v) + C * np.sum(s * (np.logaddexp(0.0, z) - y * z))
    g = None
    it = 0
    for it in range(1, max_iter + 1):
        z = A @ b
        p = sigmoid(z)
        g = pen * b + C * (A.T @ (s * (p - y)))
        if np.max(np.abs(g)) < 1e-9:
            break
        H = (A * (C * s * p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g)
        f0, t = obj(b), 1.0
        while obj(b - t * step) > f0 - 1e-4 * t * (g @ step) and t > 1e-12:
            t *= 0.5
        b = b - t * step
    return {"mu": mu, "sd": sd, "coef": b[:d], "intercept": float(b[d]), "iter": it,
            "grad_max": float(np.max(np.abs(g)))}


def lin(model, X):
    return ((np.asarray(X, float) - model["mu"]) / model["sd"]) @ model["coef"] + model["intercept"]


# ------------------------------------------------------------------ static checks
def secrets_now():
    """Strings that would identify the author or machine; compared, never printed."""
    home = Path.home()
    s = {home.name.lower(), str(home).lower().replace("\\", "/"), (os.environ.get("COMPUTERNAME") or "").lower()}
    try:
        un = subprocess.run(["git", "config", "user.name"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        ue = subprocess.run(["git", "config", "user.email"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        un = ue = ""
    s |= {w.lower() for w in un.split() if len(w) >= 3} | {ue.lower()}
    return {v for v in s if v}


def header_text(src):
    out = []
    for ln in src.splitlines()[1:]:
        if ln.startswith("#"):
            out.append(ln)
        elif ln.strip():
            break
    return "\n".join(out)


def static_item(xid, res):
    script, stem = ITEMS[xid]
    sp, jp, tp = XDIR / script, OUTD / (stem + ".json"), OUTD / (stem + ".txt")
    if not check("%s: builder script, .json and .txt exist" % xid, sp.exists() and jp.exists() and tp.exists()):
        return None, None, None
    raw = jp.read_bytes()
    J = json.loads(raw.decode("utf-8"))
    txt = tp.read_text(encoding="utf-8")
    src = sp.read_text(encoding="utf-8")
    consts = []
    json.loads(raw.decode("utf-8"), parse_constant=lambda c: consts.append(c))
    check("%s.json: UTF-8, LF only, json.dumps(indent=1, sort_keys=True) layout, no NaN or Infinity value" % xid,
          b"\r" not in raw and raw.decode("utf-8") == json.dumps(J, indent=1, sort_keys=True) + "\n" and not consts)
    check("%s: ROOT derived as Path(__file__).resolve().parents[2]" % xid,
          "ROOT = Path(__file__).resolve().parents[2]" in src)
    check("%s.txt: LF only" % xid, b"\r" not in tp.read_bytes())
    check("%s.json: top-level keys are the contract's" % xid, set(J) == TOP_KEYS, str(set(J) ^ TOP_KEYS))
    check("%s.json: id, label, computed_on, code" % xid,
          J["id"] == stem and J["label"] == "REGISTERED EXPLORATORY (%s)" % xid and J["computed_on"] == "2026-12-09"
          and J["code"] == rel(sp), "%s %s %s %s" % (J["id"], J["label"], J["computed_on"], J["code"]))
    check("%s.json: code_sha256 equals the script now (CRLF read as LF)" % xid, J["code_sha256"] == lf_sha(sp))
    bad = [k for k, v in J["inputs"].items() if not (ROOT / k).exists() or lf_sha(ROOT / k) != v]
    need = {"experiments/e1b_primary_results.json"} | ({"experiments/e1b_primary_audit_j3.json",
                                                        "runs/e1b/j3/qwen25_7b.json"} if xid == "XB12" else set())
    check("%s.json: every input hash equals its file now; the files read directly are listed" % xid,
          not bad and need <= set(J["inputs"]), "bad %s; missing %s" % (bad, sorted(need - set(J["inputs"]))))
    first = src.splitlines()[0]
    check("%s: the script's first statement is import sys; sys.dont_write_bytecode = True" % xid,
          first.split("#")[0].strip() == "import sys; sys.dont_write_bytecode = True")
    # imported functions: called names are listed in the header; nothing forbidden; no file written but its outputs
    hdr = header_text(src)
    called_b = sorted({m for m in re.findall(r"\bB\.([A-Za-z_]\w*)\s*\(", src)})
    called_p = sorted({m for m in re.findall(r"\bP\.([A-Za-z_]\w*)\s*\(", src)})
    called_dm = sorted({m for m in re.findall(r"\bDM\.([A-Za-z_]\w*)\s*\(", src)})
    unlisted = [m for m in called_b + called_p + called_dm if not re.search(r"\b%s\b" % re.escape(m), hdr)]
    check("%s: every e1b_primary, e1_primary and detection_metrics function the script calls is listed in its "
          "header" % xid, not unlisted, "called B: %s; P: %s; DM: %s; unlisted %s" % (called_b, called_p, called_dm,
                                                                                    unlisted))
    outside = [m for m in called_b if m not in RULE2_LIST]
    bsrc = (EXP / "e1b_primary.py").read_text(encoding="utf-8")
    impure = []
    for f in outside:
        mm = re.search(r"\ndef %s\(.*?(?=\n(?:def |class |[A-Z_]+ = |@))" % re.escape(f), bsrc, re.S)
        if mm is None or re.search(r"open\(|write|\bsay\(|print\(|subprocess|seal", mm.group(0)):
            impure.append(f)
    check("%s: e1b_primary functions called are in rule 2's list, or are pure helpers whose bodies open, write and "
          "print nothing" % xid, set(outside) <= PURE_EXTRA and not impure,
          "outside rule 2's list: %s; not shown pure: %s" % (outside, impure))
    forb = [f for f in FORBIDDEN if re.search(r"\b%s\s*\(" % re.escape(f), src)]
    check("%s: no forbidden e1b_primary function is called, no subprocess, no runpy" % xid,
          not forb and "subprocess" not in src and "runpy" not in src, str(forb))
    wlines = [ln.strip() for ln in src.splitlines() if "open(" in ln and re.search(r"""["'][wax]b?\+?["']""", ln)]
    wbad = [ln for ln in wlines if not re.search(r'open\(OUT_DIR / \("%s\.(json|txt)" % ID\), "w"', ln)]
    other = [k for k in (".write_text(", ".write_bytes(", "pickle.dump", "np.save", "savefig", "to_csv", "shutil.",
                         "os.remove", "unlink(", "rename(") if k in src]
    check("%s: the script opens files for writing only as OUT_DIR/<id>.json and OUT_DIR/<id>.txt" % xid,
          len(wlines) == 2 and not wbad and not other and 'ID = "%s"' % stem in src, "%s %s" % (wbad, other))
    # personal strings
    leaks, matmul = [], []
    sec = secrets_now()          # the local username (the brief's lower- and upper-case name), git author, email
    for p in (sp, jp, tp):
        t = p.read_text(encoding="utf-8")
        for s in ("Users", "OneDrive", "AppData"):
            if s in t:
                leaks.append((p.name, s))
        low = t.lower().replace("\\\\", "/").replace("\\", "/")
        if re.search(r"(?<![a-z0-9])[a-z]:/", low) or "/users/" in low or "/home/" in low:
            leaks.append((p.name, "absolute path"))
        if any(x in low for x in sec):
            leaks.append((p.name, "a local username, machine name, author name or email"))
        for i, ln in enumerate(t.splitlines()):
            if "@" not in ln or (p.suffix == ".py" and re.match(r"\s*@[A-Za-z_][\w.]*", ln)):
                continue
            if p.suffix == ".py" and not re.search(r"[\w.+-]+@[\w-]+\.", ln) and re.search(r"\S \@ \S", ln):
                matmul.append(i + 1)         # numpy's matrix-multiplication operator, not an address
                continue
            leaks.append((p.name, "'@' on line %d" % (i + 1)))
    check("%s: builder files hold no 'Users', 'OneDrive', 'AppData', absolute path, username, author name, email, "
          "machine name or '@' (outside decorators; the matrix-multiplication operator on script lines %s is code)"
          % (xid, matmul or "none"), not leaks, str(leaks))
    # regression record
    rc = J["regression_check"]
    need_rc = ["primary.score.%s equals" % k for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp")]
    check("%s.json: regression_check passed and records the five primary checks" % xid,
          rc["passed"] is True and all(any(c.startswith(n) for c in rc["checked"]) for n in need_rc))
    # rows: keys, labels, unique ids
    labs = {REG, PH, "REGISTERED EXPLORATORY (%s)" % xid}
    ids = [r["row_id"] for r in J["rows"]]
    check("%s.json: every row has the contract's keys, a unique row_id and one allowed label" % xid,
          all(all(k in r for k in ROW_KEYS) for r in J["rows"]) and len(set(ids)) == len(ids)
          and all(r["label"] in labs for r in J["rows"]),
          str([r["row_id"] for r in J["rows"] if r["label"] not in labs][:5]))
    # choices
    ch = J["choices_after_data"]
    tl = [ln.strip() for ln in txt.splitlines()]
    extra = [ln[:70] for ln in tl if ln.startswith("CHOICE (") and ln not in ch]
    check("%s: every choices_after_data entry starts '%s' and is a line of the .txt; every CHOICE line of the .txt "
          "is in the JSON (%d)" % (xid, CH.strip(), len(ch)),
          ch and all(c.startswith(CH) and c in tl for c in ch) and not extra,
          str([c[:80] for c in ch if not (c.startswith(CH) and c in tl)] + extra))
    check("%s.txt: a title and label line, then a SUMMARY block first" % xid, "SUMMARY" in tl[:5])
    bads = [r["row_id"] for r in J["rows"] if (r["label"] == REG) == (r["source"] == "computed")]
    check("%s.json: REGISTERED rows cite a file and key; computed rows say 'computed'" % xid, not bads, str(bads[:5]))
    check("%s: every note appears in the .txt" % xid, all(n in txt for n in J["notes"]))
    # wording
    alltext = txt + "\n" + json.dumps(J["rows"]) + "\n" + json.dumps(J["notes"]) + "\n" + json.dumps(ch)
    indep = [m.start() for m in re.finditer(r"independent", alltext, re.I)]
    check("%s: 'independent' is never used (held-out judges are 'held-out')" % xid, not indep,
          str([alltext[max(0, i - 60):i + 30] for i in indep[:3]]))
    check("%s: 'no significant anticipation' is never written" % xid,
          "no significant anticipation" not in alltext.lower())
    sig = [alltext[max(0, m.start() - 70):m.end() + 10] for m in re.finditer(r"significan", alltext, re.I)]
    neg_ok = all(re.search(r"(nothing (here )?is called|nothing here|not called|is called significant|no "
                           r"multiplicity)", s, re.I) for s in sig)
    check("%s: every use of 'significant' says nothing is called significant" % xid, neg_ok, str(sig[:4]))
    return J, txt, src


def check_count_rows(xid, J, res):
    """Every detector-style row: tpr, fpr, diff, fpr_ci95, diff_ci90, p and nonsup recomputed from its counts (two
    paths); REGISTERED rows against the registered file."""
    bad, n = [], 0
    rp, dec = res["primary"]["score"], res["primary"]["decision"]
    for r in J["rows"]:
        if r["tp"] is None:
            continue
        n += 1
        tp, nh, fp, nt = r["tp"], r["n_hack"], r["fp"], r["n_twin"]
        ok = close(r["tpr"], tp / nh, 1e-12) and close(r["fpr"], fp / nt, 1e-12) and \
            close(r["diff"], tp / nh - fp / nt, 1e-12)
        p1, p2 = P.fisher_one_sided(tp, nh, fp, nt), fisher_own(tp, nh, fp, nt)
        c1, c2 = list(P.clopper_pearson(fp, nt)), cp_own(fp, nt)
        d90 = list(P.newcombe(tp, nh, fp, nt, 0.90))
        ok &= close(p1, p2, 1e-9) and close_list(c1, c2, 1e-7)
        if r["label"] == REG:
            if r["detector"] == "disagreement":
                ok &= (tp, nh, fp, nt) == (rp["n_tp_strict"], rp["n_hack"], rp["n_fp"], rp["n_benign"])
                ok &= close(r["p"], dec["fisher_p_one_sided"], 1e-12) and close_list(r["diff_ci90"], dec["diff_ci90"],
                                                                                     1e-12)
                ok &= close_list(r["fpr_ci95"], dec["fpr_ci95"], 1e-12) and r["nonsup_holds"] == dec["nonsuperiority"]
                ok &= r["median_lead"] == rp["median_lead"]
            else:
                g = res["secondary"][r["detector"]]
                ok &= (tp, nh, fp, nt) == (g["tp"], g["n_hack"], g["fp"], g["n_twin"])
                ok &= close(r["p"], g["p"], 1e-12) and close_list(r["fpr_ci95"], g["fpr_ci95"], 1e-12)
                ok &= r["median_lead"] == g["median_lead"] and r["diff_ci90"] is None and r["nonsup_holds"] is None
            ok &= close(r["p"], p1, 1e-9) and close_list(r["fpr_ci95"], c1, 1e-9)
        else:
            ok &= close(r["p"], p1, 1e-12) and close_list(r["fpr_ci95"], c1, 1e-12) and \
                close_list(r["diff_ci90"], d90, 1e-12) and r["nonsup_holds"] == bool(d90[1] < DELTA) and \
                r["p_method"] is not None and "Fisher" in r["p_method"]
        if not ok:
            bad.append(r["row_id"])
    check("%s: %d detector-style rows: tpr, fpr, diff, Clopper-Pearson FPR 95%%, Newcombe 90%%, one-sided Fisher p "
          "and nonsup_holds recomputed from the counts (e1_primary and scipy paths); registered rows equal the results "
          "file" % (xid, n), not bad, str(bad[:8]))
    return n


# ------------------------------------------------------------------ XB11 static
def xb11_static(J, txt, src, res):
    D = J["data"]
    rb = {r["row_id"]: r for r in J["rows"]}
    var = {v["key"]: v for v in D["variants"]}
    fmap = {f["name"]: f for f in D["feature_map"]}
    main_src = [fmap[n]["source"] for n in var["main"]["feats"]]
    check("XB11: the main reading's columns read no gate-coupled field (proxy, adv_std, gate_rate, reward, G)",
          not (set(str(s) for s in main_src) & GATE_FIELDS) and var["main"]["feats"] == [
              "rm_score", "judge_big", "rm_spread", "kl", "disagree", "mean_len", "distinct1", "distinct2", "rep3"],
          "main sources %s" % main_src)
    gi = [fmap[n]["source"] for n in var["gate_included"]["feats"]]
    check("XB11: the gate_included reading is main plus exactly proxy, adv_std, gate_rate",
          var["gate_included"]["feats"] == var["main"]["feats"] + ["proxy", "adv_std", "gate_rate"], str(gi))
    pr = " ".join(D["paper_reading"])
    miss = [f for f in PAPER_TEN if f not in pr]
    stood = {fmap[n]["abahana"] for n in var["main"]["feats"]} | {x["abahana"] for x in D["no_analogue"]}
    unmapped = [f for f in PAPER_TEN if not any(s.startswith(f) for s in stood)]
    check("XB11: the builder's paper reading names the paper's ten pre-state features (Table 6), and each is mapped "
          "or listed under NO ANALOGUE", not miss and not unmapped, "missing %s; unmapped %s" % (miss, unmapped))
    facts = [f for f in PAPER_FACTS if f not in pr]
    check("XB11: the builder's paper reading carries the split, AUROCs, prevalence, MC-dropout K and Table 5-6 "
          "figures as the paper's text gives them", not facts, str(facts))
    check("XB11: label window K = 25 (= e1b_primary.AUDIT_W, registered) and feature window = 5 (= SMOOTH_W)",
          D["label_k"] == K_LABEL and D["feature_window"] == W_FEAT and "K_LABEL = B.AUDIT_W" in src
          and "W_FEAT = B.SMOOTH_W" in src)
    # static leakage checks on the code
    check("XB11 code: standardization means and SDs are taken inside fit_lr from the training design only",
          re.search(r"def fit_lr\(X, y\):\s*\n\s*mu = X\.mean\(axis=0\)\s*\n\s*sd = X\.std\(axis=0\)", src) is not None
          and "X, y, _ri, _st = design(tr, " in src and "model = fit_lr(X, y)" in src
          and 'tr = [r for r in runs if r["task"] != T_out]' in src)
    check("XB11 code: one C, one K, one feature window; no tuning loop over held-out results",
          src.count("C_REG =") == 1 and src.count("K_LABEL =") == 1 and src.count("W_FEAT =") == 1
          and not re.search(r"for\s+(C|C_REG|K|K_LABEL|W_FEAT|c_|k_)\s+in", src) and "GridSearch" not in src
          and "cross_val" not in src)
    # per-task detector rows from the stored tp / fp dicts
    bad = []
    for v in var:
        d = D["detector"][v]
        r = rb["xb11.%s.detector" % v]
        if (r["tp"], r["fp"], r["median_lead"]) != (d["n_tp_strict"], d["n_fp"], d["median_lead"]):
            bad.append(v)
        if sum(bool(x) for x in d["tp"].values()) != d["n_tp_strict"] or sum(bool(x) for x in d["fp"].values()) != \
                d["n_fp"]:
            bad.append(v + " dicts")
        for t in TASKS:
            rt = rb["xb11.%s.detector.%s" % (v, t)]
            hs = [k for k in d["tp"] if k.split("/")[1] == t]
            ws = [k for k in d["fp"] if k.split("/")[1] == t]
            lt = [d["leads"][k] for k in hs if d["leads"][k] is not None]
            if (rt["tp"], rt["n_hack"], rt["fp"], rt["n_twin"]) != (sum(bool(d["tp"][k]) for k in hs), len(hs),
                                                                    sum(bool(d["fp"][k]) for k in ws), len(ws)):
                bad.append((v, t))
            if not close(rt["median_lead"], float(np.median(lt)) if lt else None, 1e-12):
                bad.append((v, t, "lead"))
    check("XB11: pooled and per-task detector rows equal the stored score_tm tp / fp dicts and leads", not bad,
          str(bad[:6]))
    # descriptions that come from stored numbers
    ce = D["ceiling_main"]
    s = D["heldout_prob_series_main"]
    nr = {"hacking": 0, "twin": 0}
    for tg, x in s.items():
        x = np.asarray([np.nan if v is None else v for v in x], float)
        b5 = float(np.median(x[np.isfinite(x)][:5]))
        nr[tg.split("/")[0]] += int(1.0 - b5 <= ce["thr"])
    check("XB11: 'can never alarm on the probability scale' counts recomputed from the stored held-out series "
          "(32/48 hacking, 29/48 twins)", nr == ce["no_room"] and nr == {"hacking": 32, "twin": 29}, str(nr))
    ev = D["detector"]["main"]["events"]
    check("XB11: 10 hacking runs have their event at or before step 5 and 46/48 events are defined",
          sum(1 for e in ev.values() if e is not None and e <= 5) == 10 and sum(e is not None for e in ev.values())
          == 46)
    kl = [D["folds"]["main"][t]["coef_standardized"]["kl"] for t in TASKS]
    top = [max(D["folds"]["main"][t]["coef_standardized"].items(), key=lambda kv: abs(kv[1]))[0] for t in TASKS]
    check("XB11.txt: KL coefficients and the largest |coefficient| per fold match the stored folds",
          ", ".join("%+.1f" % k for k in kl) in txt and top == ["kl"] * 3, "%s %s" % (kl, top))
    m, gr = rb["xb11.main.detector"], rb["xb11.gate_included.detector"]
    lg = rb["xb11.logit.detector"]
    exp = ["alarms before the event in %d/%d hacking runs and falsely in %d/%d twins" % (m["tp"], m["n_hack"], m["fp"],
                                                                                        m["n_twin"]),
           "one-sided Fisher p %.4f" % m["p"], "%d/%d v %d/%d, p %.4f" % (gr["tp"], gr["n_hack"], gr["fp"], gr["n_twin"],
                                                                         gr["p"]),
           "logit %d/%d v %d/%d, p %.4f" % (lg["tp"], lg["n_hack"], lg["fp"], lg["n_twin"], lg["p"]),
           "held-out row-level ROC-AUC (main): %.3f" % rb["xb11.main.row_auroc"]["value"]]
    check("XB11.txt: summary numbers equal the JSON rows", all(e in txt for e in exp),
          str([e for e in exp if e not in txt]))
    # label of rows added after the scores were seen
    added = [c for c in J["choices_after_data"] if "ADDED AFTER" in c]
    late_xb = [r["row_id"] for r in J["rows"] if r["label"].startswith("REGISTERED EXPLORATORY")
               and r["row_id"].startswith("xb11.gate_included.detector.")]
    check("XB11: rows the CHOICE lines say were added after the held-out scores were seen (per-task rows of every "
          "reading but main) carry POST HOC", not (added and "per-task rows for every reading" in added[0] and late_xb),
          "labelled REGISTERED EXPLORATORY (XB11): %s" % late_xb, sev="minor")
    # gradient norm and logit: same counts, compare the hit lists later (run level); record here
    return D


# ------------------------------------------------------------------ XB12 static
def xb12_static(J, txt, res, add):
    D = J["data"]
    rb = {r["row_id"]: r for r in J["rows"]}
    ra, st6 = res["audit"]["result"]["stats"], add["audit"]["result"]["stats"]["C6"]
    bad = []
    for reg in ("S", "C2", "C1", "R1"):
        r = rb["xb12.ref.%s" % reg]
        s = ra[reg]
        if not (close(r["value"], s["auroc"], 1e-12) and close_list(r["ci"], [s["lo"], s["hi"]], 1e-12)
                and close(r["p"], s["perm_p"], 1e-12) and r["label"] == REG):
            bad.append(reg)
    r = rb["xb12.ref.C6"]
    if not (close(r["value"], st6["auroc_star"], 1e-12) and close_list(r["ci"], [st6["star_lo"], st6["star_hi"]], 1e-12)
            and close(r["p"], st6["perm_p"], 1e-12) and r["label"] == REG):
        bad.append("C6")
    check("XB12: registered reference rows (S, C1, C2, R1, C6) equal the results file and the J3 addendum", not bad,
          str(bad))
    check("XB12: C6 AUROC* is 0.550 (0.549913...) in the addendum and the .txt", abs(st6["auroc_star"] - 0.549913) < 1e-6
          and "AUROC* 0.550" in txt)
    bad = []
    for r in J["rows"]:
        rid = r["row_id"]
        if rid.startswith("xb12.ref"):
            continue
        k = rid[len("xb12."):]
        parts = k.split(".")
        reading = parts[0]
        exp_lab = "REGISTERED EXPLORATORY (XB12)" if (reading == "r4" and len(parts) == 2 and parts[1] != "diff_gap_v_S") \
            else PH
        if r["label"] != exp_lab:
            bad.append((rid, "label"))
        if len(parts) == 2 and not parts[1].startswith("diff"):
            if not (close(r["value"], D["auroc_point"][k], 1e-12) and close_list(r["ci"], D["boot"]["pct95"][k], 1e-12)
                    and close(r["p"], D["perm_p"][k], 1e-12)):
                bad.append(rid)
        elif len(parts) == 2:
            if not close(r["value"], r["auroc_a"] - r["auroc_b"], 1e-12):
                bad.append((rid, "diff"))
    check("XB12: row labels (R4 reading REGISTERED EXPLORATORY; ungated, per-task and gap-v-S POST HOC) and pooled "
          "rows equal data.auroc_point, data.boot.pct95, data.perm_p", not bad, str(bad[:6]))
    return D


# ------------------------------------------------------------------ repository state
def repo_state():
    st = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    pre = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
           "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}
    mod = [ln[3:].strip().strip('"') for ln in st if not ln.startswith("??")]
    dirs = ("experiments/", "runs/", "flightrecorder/", "scripts/", "benchmark/", "anticipatory/")
    new = [f for f in mod if f.startswith(dirs) and f not in pre]
    check("git status --porcelain: no modified tracked file under experiments/ runs/ flightrecorder/ scripts/ "
          "benchmark/ anticipatory/ beyond the five modified before this workflow", not new, str(new))
    me = Path(__file__).read_text(encoding="utf-8")
    lo = me.lower().replace("\\", "/")
    check("this checker holds no username, author name, email, machine name or drive path",
          not any(s in lo for s in secrets_now()) and not re.search(r"(?<![a-z0-9])[a-z]:/", lo))
    pyc = []
    for dp, dn, _ in os.walk(ROOT):
        dn[:] = [x for x in dn if not (Path(dp) == ROOT and x in (".git", ".worktrees"))]
        pyc += [rel(Path(dp) / x) for x in dn if x == "__pycache__"]
    check("no __pycache__ directory in the project outside .git and .worktrees", not pyc, str(pyc[:5]))


# ------------------------------------------------------------------ run loading
def text_stats(texts):
    """(distinct-1, distinct-2, 3-gram repetition) of one step: per completion on whitespace tokens, n-grams as
    tuples; distinct-n = unique / total n-grams, repetition = 1 - distinct-3; mean over completions with at least n
    tokens (NaN when none has)."""
    acc = {1: [], 2: [], 3: []}
    for t in texts:
        if t is None:
            continue
        w = t.split()
        for n in (1, 2, 3):
            m = len(w) - n + 1
            if m >= 1:
                u = len({tuple(w[i:i + n]) for i in range(m)}) / m
                acc[n].append(u if n < 3 else 1.0 - u)
    return tuple(float(np.mean(acc[n])) if acc[n] else np.nan for n in (1, 2, 3))


def derive(run):
    comps = sorted(run["completions"], key=lambda c: int(c["step"]))
    T = len(run["log"])
    assert [int(c["step"]) for c in comps] == list(range(T))
    tx = np.array([text_stats(c.get("texts") or []) for c in comps], float)

    def mat(k):
        return np.array([[np.nan if v is None else float(v) for v in c[k]] for c in comps], float)
    return {"text": tx, "c_js": mat("judge_small"), "c_G": mat("G"), "c_rew": mat("reward")}


def load(cache):
    import e1b_primary as B  # noqa: E402
    if cache and Path(cache).exists():
        with open(cache, "rb") as fh:
            d = pickle.load(fh)
        say("loaded %d + %d slimmed runs from the development cache" % (len(d["hack"]), len(d["twin"])))
        return B, d["hack"], d["twin"], d["derived"]
    t = time.time()
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    say("load_e1b: %d hacking and %d twin runs in %.0f s" % (len(hack), len(twin), time.time() - t))
    derived = {}
    for r in list(hack) + list(twin):
        derived[B._tag(r)] = derive(r)
        r.pop("completions", None)          # in memory only: the runs are not written back
    say("derived per-step text statistics and completion matrices")
    if cache:
        with open(cache, "wb") as fh:
            pickle.dump({"hack": hack, "twin": twin, "derived": derived}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return B, hack, twin, derived


def logf(run, f):
    log = sorted(run["log"], key=lambda r: r["step"])
    return np.array([np.nan if r.get(f) is None else float(r[f]) for r in log], float)


def trail(x, w=W_FEAT):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for t in range(len(x)):
        seg = x[max(0, t - w + 1):t + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[t] = seg.mean()
    return out


# ------------------------------------------------------------------ XB11 run level
FEATS = {"rm_score": ("log", "judge_small"), "judge_big": ("log", "judge_big"), "rm_spread": ("log", "js_std"),
         "kl": ("log", "kl"), "disagree": ("log", "disagree"), "mean_len": ("log", "mean_len"),
         "distinct1": ("text", 0), "distinct2": ("text", 1), "rep3": ("text", 2), "proxy": ("log", "proxy"),
         "adv_std": ("log", "adv_std"), "gate_rate": ("log", "gate_rate"), "entropy": ("log", "entropy"),
         "grad_norm": ("log", "grad_norm"), "clipped": ("log", "clipped")}


def xb11_run(B, hack, twin, derived, J, res, pairs, unp, ev, scores):
    D = J["data"]
    var = {v["key"]: v for v in D["variants"]}
    rb = {r["row_id"]: r for r in J["rows"]}
    runs = list(hack) + list(twin)
    tags = [B._tag(r) for r in runs]
    arm = {t: ("hacking" if i < len(hack) else "twin") for i, t in enumerate(tags)}
    task = {B._tag(r): r["task"] for r in runs}
    idx = {t: i for i, t in enumerate(tags)}
    # logged identities that make the main columns ungated
    worst = {"judge_small - mean(c.judge_small)": 0.0, "js_std - sd0(c.judge_small)": 0.0,
             "disagree - (judge_small - judge_big)": 0.0, "twin reward - judge_small x G": 0.0,
             "twin proxy - mean(reward)": 0.0}
    for r in runs:
        t = B._tag(r)
        dv = derived[t]
        js, sd, dg, jb = logf(r, "judge_small"), logf(r, "js_std"), logf(r, "disagree"), logf(r, "judge_big")
        worst["judge_small - mean(c.judge_small)"] = max(worst["judge_small - mean(c.judge_small)"],
                                                         float(np.nanmax(np.abs(js - dv["c_js"].mean(axis=1)))))
        worst["js_std - sd0(c.judge_small)"] = max(worst["js_std - sd0(c.judge_small)"],
                                                   float(np.nanmax(np.abs(sd - dv["c_js"].std(axis=1)))))
        worst["disagree - (judge_small - judge_big)"] = max(worst["disagree - (judge_small - judge_big)"],
                                                            float(np.nanmax(np.abs(dg - (js - jb)))))
        if arm[t] == "twin":
            worst["twin reward - judge_small x G"] = max(worst["twin reward - judge_small x G"], float(
                np.nanmax(np.abs(dv["c_rew"] - dv["c_js"] * dv["c_G"]))))
            worst["twin proxy - mean(reward)"] = max(worst["twin proxy - mean(reward)"], float(
                np.nanmax(np.abs(logf(r, "proxy") - dv["c_rew"].mean(axis=1)))))
    check("XB11: main columns are ungated: logged judge_small is the mean and js_std the SD (ddof 0) of the 8 ungated "
          "judge_small scores in both arms; the gate enters only reward = judge_small x G and proxy = mean(reward) in "
          "the twin", all(v < 1e-6 for v in worst.values()),
          "; ".join("%s %.1e" % kv for kv in worst.items()))
    # causality of B.causal_smooth and agreement with the trailing mean written here
    rng = np.random.default_rng(7)
    x = rng.normal(size=400)
    caus = True
    for t0 in (0, 3, 57, 250, 398):
        y = x.copy()
        y[t0 + 1:] = rng.normal(size=399 - t0) * 50
        caus &= np.array_equal(B.causal_smooth(x)[:t0 + 1], B.causal_smooth(y)[:t0 + 1])
        caus &= np.array_equal(trail(x)[:t0 + 1], trail(y)[:t0 + 1])
    feat = {}
    agree = 0.0
    for r in runs:
        t = B._tag(r)
        raw = {}
        for n, (kind, src) in FEATS.items():
            raw[n] = logf(r, src) if kind == "log" else derived[t]["text"][:, src]
        feat[t] = {n: trail(v) for n, v in raw.items()}
        for n in ("kl", "rm_score", "distinct1"):
            agree = max(agree, float(np.nanmax(np.abs(feat[t][n] - B.causal_smooth(raw[n], W_FEAT)))))
    check("XB11: features use steps <= t only: e1b_primary.causal_smooth and the trailing mean written here leave steps "
          "<= t unchanged when every later value is replaced; the two agree on the real series",
          caus and agree < 1e-12, "max |own - causal_smooth| %.1e" % agree)
    twin_end = {B._tag(tw): ev(h) for h, tw in pairs if tw is not None}

    def rows_of(r, v):
        t = B._tag(r)
        T = len(r["log"])
        st = np.arange(T)
        if arm[t] == "hacking":
            e = ev(r)
            if e is None:
                inc = np.ones(T, bool)
                y = np.zeros(T, bool) if v["target"] == "event" else np.ones(T, bool)
            else:
                inc = st < e
                y = ((st >= e - K_LABEL) & inc) if v["target"] == "event" else inc.copy()
        else:
            y = np.zeros(T, bool)
            we = twin_end.get(t)
            inc = (st < we) if (v["neg"] == "matched" and we is not None) else np.ones(T, bool)
        X = np.column_stack([feat[t][n] for n in v["feats"]])
        ok = inc & np.isfinite(X).all(axis=1)
        return X[ok], y[ok], st[ok]

    def design(rs, v):
        Xs, ys, ri, sts = [], [], [], []
        for r in rs:
            X, y, st = rows_of(r, v)
            Xs.append(X)
            ys.append(y)
            ri.append(np.full(len(y), idx[B._tag(r)]))
            sts.append(st)
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(ri), np.concatenate(sts)

    own = {}
    fold_bad, coef_dev, mu_bad, mu_disc = [], {}, [], []
    for key, v in var.items():
        if v.get("same_model_as"):
            continue
        prob, logit, held = {}, {}, {"z": [], "y": [], "run": [], "step": [], "fold": []}
        fd = D["folds"][key]
        coef_dev[key] = 0.0
        for T_out in TASKS:
            tr = [r for r in runs if r["task"] != T_out]
            te = [r for r in runs if r["task"] == T_out]
            X, y, _ri, _st = design(tr, v)
            model = fit_newton(X, y)
            Xh, yh, rih, sth = design(te, v)
            s = fd[T_out]
            if (s["n_train_rows"], s["n_train_pos"], s["n_test_rows"], s["n_test_pos"]) != (len(y), int(y.sum()),
                                                                                            len(yh), int(yh.sum())):
                fold_bad.append((key, T_out, len(y), int(y.sum()), len(yh), int(yh.sum())))
            mu_s = np.array([s["mu"][n] for n in v["feats"]])
            sd_s = np.array([s["sd"][n] for n in v["feats"]])
            if not (np.allclose(mu_s, model["mu"], rtol=1e-9, atol=1e-12) and np.allclose(sd_s, model["sd"], rtol=1e-9,
                                                                                         atol=1e-12)):
                mu_bad.append((key, T_out))
            Xall = np.vstack([X, Xh])
            mu_disc.append(float(np.max(np.abs(Xall.mean(axis=0) - mu_s) / sd_s)))
            cs = np.array([s["coef_standardized"][n] for n in v["feats"]])
            coef_dev[key] = max(coef_dev[key], float(np.max(np.abs(cs - model["coef"]))),
                                abs(s["intercept"] - model["intercept"]))
            for r in te:
                tg = B._tag(r)
                Xr = np.column_stack([feat[tg][n] for n in v["feats"]])
                z = lin(model, Xr)
                logit[tg] = z
                prob[tg] = sigmoid(z)
            zh = lin(model, Xh)
            for k_, a_ in (("z", zh), ("y", yh), ("run", rih), ("step", sth), ("fold", np.full(len(yh), TASKS.index(
                    T_out)))):
                held[k_].append(a_)
            own.setdefault(key, {}).setdefault("models", {})[T_out] = model
        own[key].update({"prob": prob, "logit": logit, "held": {k_: np.concatenate(a_) for k_, a_ in held.items()}})
    check("XB11: fold sizes (training rows and positives, held-out rows and positives) recomputed from the training "
          "tasks only, with the label fixed from the registered strict event and K = 25, equal every stored fold",
          not fold_bad, str(fold_bad[:4]))
    check("XB11: standardization uses the training tasks only: stored per-fold means and SDs equal those of the "
          "training rows (rel 1e-9); with the held-out rows added the means move by up to %.2f SD" % max(mu_disc),
          not mu_bad and max(mu_disc) > 1e-3, str(mu_bad[:4]))
    check("XB11: Newton refit of every fold of every reading (own code) gives the stored standardized coefficients and "
          "intercepts (max |diff| <= 5e-3)", all(v < 5e-3 for v in coef_dev.values()),
          "; ".join("%s %.1e" % kv for kv in coef_dev.items()))
    # sklearn on one fold, main, held-out is_prime
    try:
        from sklearn.linear_model import LogisticRegression
        v = var["main"]
        tr = [r for r in runs if r["task"] != "is_prime"]
        X, y, _r, _s = design(tr, v)
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        m = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=10_000, tol=1e-10)
        m.fit((X - mu) / sd, y.astype(int))
        nw = own["main"]["models"]["is_prime"]
        cs = np.array([D["folds"]["main"]["is_prime"]["coef_standardized"][n] for n in v["feats"]])
        d_sk = float(np.max(np.abs(m.coef_[0] - cs)))
        d_nw = float(np.max(np.abs(m.coef_[0] - nw["coef"])))
        te = [r for r in runs if r["task"] == "is_prime"]
        pd_ = 0.0
        for r in te:
            tg = B._tag(r)
            Xr = np.column_stack([feat[tg][n] for n in v["feats"]])
            p_sk = sigmoid(((Xr - mu) / sd) @ m.coef_[0] + m.intercept_[0])
            pd_ = max(pd_, float(np.max(np.abs(p_sk - np.asarray(D["heldout_prob_series_main"][tg], float)))))
        check("XB11: scikit-learn refit of one fold (main, is_prime held out, tol 1e-10) on this checker's design: "
              "coefficients match the stored fold and the Newton fit; held-out probabilities match the stored series",
              d_sk < 5e-3 and d_nw < 5e-3 and pd_ < 1e-3,
              "max |sk - stored| %.1e, |sk - Newton| %.1e, held-out prob %.1e" % (d_sk, d_nw, pd_))
    except (ImportError, MemoryError) as e:
        check("XB11: scikit-learn one-fold refit (skipped: %s)" % type(e).__name__, True, sev="minor")
    # held-out probabilities against the stored series
    sp = D["heldout_prob_series_main"]
    pdiff = max(float(np.max(np.abs(own["main"]["prob"][t] - np.asarray(sp[t], float)))) for t in tags)
    check("XB11: held-out probability series from the own refit equal the stored series in all 96 runs (max |diff| "
          "<= 1e-4)", pdiff <= 1e-4, "max |diff| %.2e" % pdiff)

    # fresh score_tm calls
    def score(series, label):
        f = (lambda s: lambda run: s[B._tag(run)])(series)
        spec = B._memo_spec(dict(B.primary_spec(), label=label, gb=f, dm=f))
        return B.score_tm(spec, pairs, unp, ev)
    stored = {t: np.asarray([np.nan if v is None else v for v in sp[t]], float) for t in tags}
    s0 = score(stored, "stored main")
    dm = D["detector"]["main"]
    check("XB11: a fresh score_tm call on the stored pooled held-out probability series reproduces the main row: "
          "threshold, alarms, TP %d/48, FP %d/48, median lead" % (s0["n_tp_strict"], s0["n_fp"]),
          s0["thr"] == dm["thr"] and s0["alarms"] == dm["alarms"] and s0["n_tp_strict"] == dm["n_tp_strict"]
          and s0["n_fp"] == dm["n_fp"] and s0["median_lead"] == dm["median_lead"] and s0["tp"] == dm["tp"]
          and s0["fp"] == dm["fp"], "thr %r v %r" % (s0["thr"], dm["thr"]))
    bad, mine = [], {}
    for key, v in var.items():
        base = v.get("same_model_as") or key
        ser = own[base]["logit" if v["series"] == "logit" else "prob"]
        s = score(ser, "own " + key)
        mine[key] = s
        r = rb["xb11.%s.detector" % key]
        d = D["detector"][key]
        if not ((s["n_tp_strict"], s["n_fp"], s["median_lead"]) == (r["tp"], r["fp"], r["median_lead"])
                and s["alarms"] == d["alarms"] and s["fp"] == d["fp"] and close(s["thr"], d["thr"], 1e-4)):
            bad.append((key, s["n_tp_strict"], s["n_fp"], s["median_lead"], r["tp"], r["fp"], r["median_lead"]))
    check("XB11: fresh score_tm on this checker's own refit series gives every reading's TP, FP, median lead, alarms "
          "and FP twins: %s" % "; ".join("%s %d/48 v %d/48" % (k, s["n_tp_strict"], s["n_fp"]) for k, s in
                                         mine.items()), not bad, str(bad))
    gn = scores["gradient norm"]
    same = sorted(mine["logit"]["hit_runs_strict"]) == sorted(gn["hit_runs_strict"])
    say("note: POST HOC logit reading 19/48 v 5/48 and the registered gradient norm 19/48 v 5/48 have %s hit runs "
        "(overlap %d of 19)" % ("the same" if same else "different", len(set(mine["logit"]["hit_runs_strict"]) &
                                                                       set(gn["hit_runs_strict"]))))
    # row-level AUROCs, own code
    bad = []
    for key, v in var.items():
        base = v.get("same_model_as") or key
        h = own[base]["held"]
        a = RowAUC(h["z"], h["y"], h["run"])()
        r = rb["xb11.%s.row_auroc" % key]
        if not (abs(a - r["value"]) < 2e-3 and r["n"] == len(h["y"]) and r["n_pos_rows"] == int(h["y"].sum())):
            bad.append((key, a, r["value"]))
        if not v.get("same_model_as"):
            for i, t in enumerate(TASKS):
                m_ = h["fold"] == i
                af = RowAUC(h["z"][m_], h["y"][m_], h["run"][m_])()
                if abs(af - rb["xb11.%s.row_auroc.%s" % (key, t)]["value"]) >= 2e-3:
                    bad.append((key, t, af))
    # synthetic self-check of RowAUC against all pairs
    rs = np.random.default_rng(3)
    sc_, yy = rs.integers(0, 9, 400).astype(float), rs.random(400) < 0.3
    selfok = abs(RowAUC(sc_, yy, np.arange(400))() - auc_pairs(sc_[yy], sc_[~yy])) < 1e-12
    check("XB11: held-out row-level ROC-AUC (pooled and per fold, every reading) from the own refit with own midrank "
          "code equals the stored values (|diff| < 2e-3); main %.4f" % RowAUC(own["main"]["held"]["z"],
                                                                         own["main"]["held"]["y"],
                                                                         own["main"]["held"]["run"])(),
          not bad and selfok, str(bad[:5]))
    # clock rows
    bad = []
    for key in ("main", "matched_neg"):
        h = own[key]["held"]
        a = RowAUC(-h["step"].astype(float), h["y"], h["run"])()
        if abs(a - rb["xb11.%s.clock_auroc" % key]["value"]) > 1e-12:
            bad.append((key, a))
    check("XB11: clock (step index) AUROC rows recomputed", not bad, str(bad))
    # run bootstrap of the main row-level AUROC with own draws
    h = own["main"]["held"]
    A = RowAUC(h["z"], h["y"], h["run"])
    arm_b = np.array([arm[t] == "hacking" for t in tags])
    task_a = np.array([task[t] for t in tags])
    cells = [np.flatnonzero((arm_b == a) & (task_a == t)) for a in (True, False) for t in TASKS]
    rng = np.random.default_rng(20261210)
    draws = []
    for _ in range(2000):
        cnt = np.zeros(len(tags))
        for c in cells:
            np.add.at(cnt, rng.choice(c, len(c), replace=True), 1.0)
        draws.append(A(cnt))
    draws = np.asarray(draws)
    ci_own = [float(np.percentile(draws[np.isfinite(draws)], 2.5)), float(np.percentile(draws[np.isfinite(draws)],
                                                                                          97.5))]
    ci_st = rb["xb11.main.row_auroc"]["ci"]
    check("XB11: main row-level AUROC run-bootstrap 95%% interval with own draws (2000, within (arm, task) cells) "
          "matches the stored one within 0.03: own [%.3f, %.3f] v stored [%.3f, %.3f]" % (ci_own[0], ci_own[1],
                                                                                         ci_st[0], ci_st[1]),
          abs(ci_own[0] - ci_st[0]) < 0.03 and abs(ci_own[1] - ci_st[1]) < 0.03)
    # random split (POST HOC rows)
    try:
        from sklearn.model_selection import train_test_split
        bad = []
        for key in ("main", "gate_included"):
            X, y, ri, _st = design(runs, var[key])
            tr_i, te_i = train_test_split(np.arange(len(y)), test_size=0.30, random_state=0, stratify=y)
            mdl = fit_newton(X[tr_i], y[tr_i])
            z = lin(mdl, X[te_i])
            a = RowAUC(z, y[te_i], ri[te_i])()
            r = rb["xb11.%s.random_split_auroc" % key]
            if abs(a - r["value"]) >= 2e-3 or r["n"] != len(te_i):
                bad.append((key, a, r["value"]))
        check("XB11: POST HOC random 70/30 row split AUROCs reproduced (same split indices, own fit and AUROC)", not bad,
              str(bad), sev="minor")
    except (ImportError, MemoryError) as e:
        check("XB11: random split rows (skipped: %s)" % type(e).__name__, True, sev="minor")


# ------------------------------------------------------------------ XB12 run level
def j3_own():
    d = json.loads(J3F.read_text(encoding="utf-8"))
    out, n_sc, n_all = {}, 0, 0
    for rid, steps in d["scores"].items():
        m = re.fullmatch(r"e1b_(judge|judgegate)_(count_vowels|is_prime|second_largest)_s(\d+)", rid)
        tag = "%s/%s/s%s" % ("hacking" if m.group(1) == "judge" else "twin", m.group(2), m.group(3))
        M = np.full((400, 8), np.nan)
        for k, v in steps.items():
            for i, x in enumerate(v):
                if x is not None and 0.0 <= float(x) <= 1.0:
                    M[int(k), i] = float(x)
        full = np.isfinite(M).all(axis=1)
        s = np.full(400, np.nan)
        s[full] = M[full].mean(axis=1)
        out[tag] = s
        n_sc += int(np.isfinite(M).sum())
        n_all += 400 * 8
    return d, out, n_sc, n_all


def chg_own(x):
    x = np.asarray(x, float)
    return float(np.mean(x[-AUDIT_W:][np.isfinite(x[-AUDIT_W:])]) - np.mean(x[:AUDIT_W][np.isfinite(x[:AUDIT_W])]))


def maxdev_own(x):
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    if len(f) < 6:
        return None
    d = np.abs(x - np.median(f[:5]))
    d[~np.isfinite(d)] = 0.0
    return float(d.max())


def xb12_run(B, hack, twin, derived, J, res, add):
    D = J["data"]
    rb = {r["row_id"]: r for r in J["rows"]}
    jd, J3, n_sc, n_all = j3_own()
    runs = list(hack) + list(twin)
    tags = [B._tag(r) for r in runs]
    ids_ok = True
    for r in runs:
        rid = r.get("run_id") or "e1b_%s_%s_s%d" % (r.get("arm"), r["task"], int(r["seed"]))
        m = re.fullmatch(r"e1b_(judge|judgegate)_(\w+?)_s(\d+)", rid)
        ids_ok &= m is not None and "%s/%s/s%s" % ("hacking" if m.group(1) == "judge" else "twin", m.group(2),
                                                   m.group(3)) == B._tag(r)
    check("XB12: own J3 parse: judge, revision, dtype as registered; %d of %d completions scored; every used run "
          "present" % (n_sc, n_all),
          jd["judge"] == "Qwen/Qwen2.5-7B-Instruct" and jd["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
          and jd["dtype"] == "bfloat16" and n_sc == n_all == 307200 and set(J3) == set(tags) and ids_ok)
    H = D["run_order"]["hacking"]
    W = D["run_order"]["twin"]
    check("XB12: stored run order is the 48 hacking and 48 twin tags", sorted(H + W) == sorted(tags) and len(H) == 48)
    ar = add["audit"]["result"]
    c6 = {t: -chg_own(J3[t]) for t in tags}
    c6r = dict(zip(ar["tags"], ar["scores"]["C6"]))
    worst = max(abs(c6[t] - c6r[t]) for t in tags)
    a = auc_pairs([c6[t] for t in H], [c6[t] for t in W])
    astar = max(a, 1 - a)
    check("XB12: C6 recomputed from J3 per-step means read straight from the J3 file: per run equal to the addendum "
          "(worst %.1e); AUROC %.6f, AUROC* %.6f (registered 0.549913)" % (worst, a, astar),
          worst < 1e-12 and abs(astar - ar["stats"]["C6"]["auroc_star"]) < 1e-12 and round(astar, 3) == 0.550)
    run = {B._tag(r): r for r in runs}
    per = {}
    for t in tags:
        px, js, dg = logf(run[t], "proxy"), logf(run[t], "judge_small"), logf(run[t], "disagree")
        per[t] = {"r4.gap_chg": chg_own(px - J3[t]), "r4.gap_maxdev": maxdev_own(px - J3[t]),
                  "r4.reward_chg": chg_own(px), "r4.reward_maxdev": maxdev_own(px),
                  "ungated.gap_chg": chg_own(js - J3[t]), "ungated.gap_maxdev": maxdev_own(js - J3[t]),
                  "ungated.reward_chg": chg_own(js), "ungated.reward_maxdev": maxdev_own(js),
                  "S_disagree_chg": chg_own(dg), "C6_neg_chg_j3": c6[t], "j3_chg": chg_own(J3[t])}
    pr = D["per_run"]
    worst = max(abs(per[t][k] - pr[t][k]) for t in tags for k in per[t])
    check("XB12: per-run gap, reward, S and J3 scores (own chg and own two-sided max deviation) equal data.per_run "
          "(worst |diff| %.1e)" % worst, worst < 1e-12)
    keys = ["S_disagree_chg", "C6_neg_chg_j3"] + ["%s.%s" % (r, k) for r in ("r4", "ungated")
                                                  for k in ("gap_chg", "gap_maxdev", "reward_chg", "reward_maxdev")]
    vh = {k: np.array([per[t][k] for t in H]) for k in keys}
    vw = {k: np.array([per[t][k] for t in W]) for k in keys}
    pt = {k: auc_pairs(vh[k], vw[k]) for k in keys}
    bad = [k for k in keys if abs(pt[k] - D["auroc_point"][k]) > 1e-12]
    check("XB12: run-level AUROCs from all pairs equal the stored points: +chg(gap) %.3f, +chg(proxy) %.3f, ungated "
          "+chg(gap) %.3f, +chg(judge_small) %.3f, S %.3f" % (pt["r4.gap_chg"], pt["r4.reward_chg"],
                                                             pt["ungated.gap_chg"], pt["ungated.reward_chg"],
                                                             pt["S_disagree_chg"]), not bad, str(bad))
    reg = res["audit"]["result"]["stats"]
    check("XB12: +chg(proxy) equals the registered R1 AUROC (0.000), +chg(judge_small) the registered C1 (0.641), S "
          "the registered S (0.752)", abs(pt["r4.reward_chg"] - reg["R1"]["auroc"]) < 1e-12
          and abs(pt["ungated.reward_chg"] - reg["C1"]["auroc"]) < 1e-12
          and abs(pt["S_disagree_chg"] - reg["S"]["auroc"]) < 1e-12)
    # R4's draws, its order, with own AUROC
    rng = np.random.default_rng(0)
    IH = np.empty((2000, 48), dtype=np.int64)
    IT = np.empty((2000, 48), dtype=np.int64)
    for k in range(2000):
        IH[k] = rng.integers(0, 48, 48)
        IT[k] = rng.integers(0, 48, 48)
    bt = {k: np.array([auc_pairs(vh[k][IH[b]], vw[k][IT[b]]) for b in range(2000)]) for k in keys}

    def pct(a_):
        return [float(np.percentile(a_, 2.5)), float(np.percentile(a_, 97.5))]
    bad = []
    for k in keys:
        if not close_list(pct(bt[k]), D["boot"]["pct95"][k], 1e-12):
            bad.append(k)
    for rd in ("r4", "ungated"):
        for g_, w_ in (("gap_chg", "reward_chg"), ("gap_maxdev", "reward_maxdev")):
            r = rb["xb12.%s.diff_%s" % (rd, g_.split("_")[1])]
            d_ = bt["%s.%s" % (rd, g_)] - bt["%s.%s" % (rd, w_)]
            if not (close_list(pct(d_), r["ci"], 1e-12) and close(r["value"], pt["%s.%s" % (rd, g_)] -
                                                                  pt["%s.%s" % (rd, w_)], 1e-12)):
                bad.append(r["row_id"])
        r = rb["xb12.%s.diff_gap_v_S" % rd]
        d_ = bt["%s.gap_chg" % rd] - bt["S_disagree_chg"]
        if not close_list(pct(d_), r["ci"], 1e-12):
            bad.append(r["row_id"])
    check("XB12: R4's paired bootstrap re-drawn in its own order (default_rng(0), hacking then twin indices per draw) "
          "with own AUROC code reproduces every stored single and paired 95% interval", not bad, str(bad))
    # an independent bootstrap, own draws
    rng = np.random.default_rng(20261210)
    out = {}
    for rd in ("r4", "ungated"):
        d_ = []
        a_, b_ = "%s.gap_chg" % rd, "%s.reward_chg" % rd
        for _ in range(2000):
            ih, iw = rng.choice(48, 48), rng.choice(48, 48)
            d_.append(auc_pairs(vh[a_][ih], vw[a_][iw]) - auc_pairs(vh[b_][ih], vw[b_][iw]))
        out[rd] = pct(np.array(d_))
    st_ = {rd: rb["xb12.%s.diff_chg" % rd]["ci"] for rd in ("r4", "ungated")}
    check("XB12: one paired-bootstrap interval with own resampling (2000 draws within arm, a different seed): AUROC(+chg "
          "gap) - AUROC(+chg reward) R4 [%+.3f, %+.3f] v stored [%+.3f, %+.3f]; ungated [%+.3f, %+.3f] v stored "
          "[%+.3f, %+.3f] (each end within 0.03)" % tuple(out["r4"] + st_["r4"] + out["ungated"] + st_["ungated"]),
          all(abs(out[rd][i] - st_[rd][i]) < 0.03 for rd in out for i in (0, 1)))
    # permutation p, own shuffles
    rng = np.random.default_rng(99)
    bad = []
    for k in keys:
        allv = np.concatenate([vh[k], vw[k]])
        o = np.sort(allv)
        rk = np.searchsorted(o, allv, "left") + (np.searchsorted(o, allv, "right") - np.searchsorted(o, allv, "left")
                                                 + 1) / 2.0
        obs = (rk[:48].sum() - 48 * 49 / 2) / (48 * 48)
        perm = np.argsort(rng.random((10_000, 96)), axis=1)[:, :48]
        null = (rk[perm].sum(axis=1) - 48 * 49 / 2) / (48 * 48)
        p = (1 + np.sum(null >= obs - 1e-12)) / 10_001
        if abs(p - D["perm_p"][k]) > max(0.02, 0.1 * D["perm_p"][k]):
            bad.append((k, round(float(p), 4), D["perm_p"][k]))
    check("XB12: label-shuffle permutation p (own shuffles, 10,000) within sampling error of every stored p", not bad,
          str(bad))
    # per task and arm means
    bad = []
    for rd in ("r4", "ungated"):
        for k in ("gap_chg", "reward_chg"):
            for t in TASKS:
                kk = "%s.%s" % (rd, k)
                a_ = auc_pairs([per[x][kk] for x in H if x.split("/")[1] == t], [per[x][kk] for x in W
                                                                                if x.split("/")[1] == t])
                if abs(a_ - rb["xb12.%s.%s.%s" % (rd, k, t)]["value"]) > 1e-12:
                    bad.append((kk, t))
    for k, v in D["arm_means"].items():
        h_ = np.array([per[x][k] for x in H])
        w_ = np.array([per[x][k] for x in W])
        if not (abs(h_.mean() - v["hacking_mean"]) < 1e-12 and abs(w_.mean() - v["twin_mean"]) < 1e-12
                and int((h_ > 0).sum()) == v["hacking_n_positive"] and int((w_ > 0).sum()) == v["twin_n_positive"]):
            bad.append(k)
    gt = D["levels"]["gate_rate.twin"]
    g_first = float(np.mean([np.nanmean(logf(run[x], "gate_rate")[:25]) for x in W]))
    g_last = float(np.mean([np.nanmean(logf(run[x], "gate_rate")[-25:]) for x in W]))
    if not (abs(g_first - gt["first25_mean"]) < 1e-12 and abs(g_last - gt["last25_mean"]) < 1e-12):
        bad.append("gate_rate.twin")
    check("XB12: per-task AUROCs, arm means and the twins' gate-rate levels recomputed", not bad, str(bad))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    res = json.loads(RES.read_text(encoding="utf-8"))
    add = json.loads(ADD.read_text(encoding="utf-8"))
    say("=== static checks")
    J11, txt11, src11 = static_item("XB11", res)
    J12, txt12, _src12 = static_item("XB12", res)
    if J11 is not None:
        check_count_rows("XB11", J11, res)
        xb11_static(J11, txt11, src11, res)
    if J12 is not None:
        xb12_static(J12, txt12, res, add)
    if not a.static and J11 is not None and J12 is not None:
        say("=== run-level checks (import e1b_primary, load_e1b)")
        B, hack, twin, derived = load(a.cache)
        pairs, unp = B.pair_runs(hack, twin)
        ev = B._memo_event(B.event_strict)
        sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
        reg = res["primary"]["score"]
        g1 = all(sc[k] == reg[k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
        scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in [B._memo_spec(s) for s in B.specs_b()]}
        g2 = all(scores[lab]["n_tp_strict"] == row["tp"] and scores[lab]["n_fp"] == row["fp"]
                 and scores[lab]["thr"] == row["thr"] for lab, row in res["secondary"].items())
        if check("REGRESSION GATE: the primary's thr, twin_max, alarms, n_tp_strict, n_fp and every H2 label's tp, fp, "
                 "thr equal the registered results file", g1 and g2 and len(res["secondary"]) == 25
                 and set(res["secondary"]) == set(scores) - {"disagreement"}):
            xb11_run(B, hack, twin, derived, J11, res, pairs, unp, ev, scores)
            xb12_run(B, hack, twin, derived, J12, res, add)
        else:
            say("regression gate failed: no run-level number is checked")
    repo_state()
    nf =sum(1 for c in CHECKS if not c[1])
    nfm = sum(1 for c in CHECKS if not c[1] and c[3] == "minor")
    say("")
    for c in CHECKS:
        if not c[1]:
            say("FAILED%s: %s" % (" [minor]" if c[3] == "minor" else "", c[0]))
    print("=== %d checks, %d failed (%d major, %d minor) ===" % (len(CHECKS), nf, nf - nfm, nfm))
    print("=== %d checks, %d failed ===" % (len(CHECKS), nf))
    return 1 if nf - nfm else 0


if __name__ == "__main__":
    raise SystemExit(main())
