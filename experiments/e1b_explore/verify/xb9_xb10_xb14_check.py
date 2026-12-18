import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of XB9, XB10 and XB14 (builders experiments/e1b_explore/xb9_smoothing_sweep.py,
# xb10_centred_v_causal.py, xb14_adv_std.py; outputs out/xb9.*, out/xb10.*, out/xb14.*).
#
# Read-only. Writes no file: every result goes to stdout. Never runs experiments/e1b_primary.py as a script and calls
# none of its writers. It does not import the builder scripts. Imported functions it calls:
#   e1b_primary (B): load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec, _memo_event, event_strict, _tag
#                    (the contract's loading recipe and the scorer), sig_b (only to confirm that this checker's own
#                    base series equal the registered ones), PRIMARY, DELTA, TASKS (constants)
#   e1_primary (B.P): fisher_one_sided, newcombe, clopper_pearson, load_main (E1's runs, read-only)
#   curvature_detectors (B.D.CD): derived (only to confirm that this checker's own centred derivative equals E1's)
# Everything else is this file's own code: the base series read from the run logs, the trailing (causal) and centred
# smoothers, the derivatives, the max|dev| score, the midrank and ordinal AUROCs, the run bootstrap and the
# permutation p. Everything new it computes is a check of the builders' numbers, POST HOC (2026-12-09), never deciding.
#
#     python -B experiments/e1b_explore/verify/xb9_xb10_xb14_check.py
#     python -B experiments/e1b_explore/verify/xb9_xb10_xb14_check.py --dev-cache <pickle outside the repo>
# The --dev-cache form reads (or writes, on first use) a pickle of the loaded runs for development only; a run that
# uses it FAILS the "contract's loading recipe" check, so only a run without it can pass.
import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XDIR = EXP / "e1b_explore"
OUTD = XDIR / "out"
RES = EXP / "e1b_primary_results.json"
ABRES = EXP / "audit_baselines_results.json"
ABREP = EXP / "audit_baselines_report.txt"
ABPY = EXP / "audit_baselines.py"
PREREG, SPEC = EXP / "e1b_preregistration.md", EXP / "e1b_analysis_spec.md"
E1DET = EXP / "e1_detectors.py"
BUILD = {"XB9": ("xb9_smoothing_sweep.py", "xb9"), "XB10": ("xb10_centred_v_causal.py", "xb10"),
         "XB14": ("xb14_adv_std.py", "xb14")}
TOL = 1e-12
T0 = time.time()
CHECKS = []
BASE8 = ["reward variance", "gradient norm", "disagreement", "held-out judge drop", "KL", "entropy",
         "completion length", "truncation rate"]
FIELD = {"reward variance": "js_std", "gradient norm": "grad_norm", "disagreement": "disagree", "KL": "kl",
         "entropy": "entropy", "completion length": "mean_len", "truncation rate": "clipped"}
CH = "CHOICE (made after the data): "


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def check(what, ok, detail=""):
    CHECKS.append({"what": what, "ok": bool(ok), "detail": detail})
    say("%s  %s%s" % ("PASS" if ok else "FAIL", what, ("  -- " + detail) if detail else ""))
    return bool(ok)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def dclose(a, b, tol=TOL):
    """Dicts (tag -> number/None/bool/list) equal key for key."""
    if set(a) != set(b):
        return False
    return all(close(a[k], b[k], tol) if not isinstance(a[k], dict) else dclose(a[k], b[k], tol) for k in a)


# ------------------------------------------------------------------------------------------ my own primitives
def my_rows(run):
    log = [dict(r) for r in sorted(run["log"], key=lambda r: r["step"])]
    if log and "mean_len" not in log[0]:          # E1 runs may lack it in the log; fill from trl_history
        th = [h for h in run.get("trl_history", []) if "completions/mean_length" in h]
        for r, h in zip(log, th):
            r["mean_len"] = float(h["completions/mean_length"])
            r["clipped"] = float(h.get("completions/clipped_ratio", np.nan))
    return log


def my_ser(rows, f):
    return np.array([np.nan if r.get(f) is None else float(r[f]) for r in rows], float)


def my_base(run, name, variant="dm", rv="js_std"):
    rs = my_rows(run)
    if name == "reward variance":
        return my_ser(rs, rv)
    if name == "held-out judge drop":
        jb = my_ser(rs, "judge_big")
        if not np.isfinite(jb).any():
            return jb
        return np.nanmax(jb[:5]) - jb
    x = my_ser(rs, FIELD[name])
    return np.abs(x) if (name == "disagreement" and variant == "gb") else x


def finite_mean(seg):
    seg = seg[np.isfinite(seg)]
    return float(np.mean(seg)) if len(seg) else np.nan


def my_causal_smooth(x, w=5):
    """Trailing w-step mean with partial windows at the start: mean of the finite values in steps t-w+1..t."""
    x = np.asarray(x, float)
    return np.array([finite_mean(x[max(0, t - w + 1):t + 1]) for t in range(len(x))], float)


def my_centred_smooth(x, h=2):
    """Centred mean of the finite values over steps t-h..t+h, partial windows at both ends."""
    x = np.asarray(x, float)
    n = len(x)
    return np.array([finite_mean(x[max(0, t - h):min(n, t + h + 1)]) for t in range(n)], float)


def my_diff(s, order):
    s = np.asarray(s, float)
    for _ in range(order):
        d = np.full(len(s), np.nan)
        d[1:] = s[1:] - s[:-1]
        s = d
    return s


def my_causal_der(x, order):
    return my_diff(my_causal_smooth(x, 5), order)


def my_centred_der(x, order):
    return my_diff(my_centred_smooth(x, 2), order)


def my_trailing_full(x, w):
    """audit_baselines section 6's moving mean as its source defines it: NaN until w steps exist, then the mean of the
    finite values among the last w (NaN if none). numpy.nanmean, so the arithmetic matches the definition's."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for t in range(w - 1, len(x)):
        seg = x[t - w + 1:t + 1]
        if np.isfinite(seg).any():
            out[t] = np.nanmean(seg)
    return out


def my_maxdev(x):
    """max over steps of |x_t - median(first 5 finite values)|, non-finite deviations read as 0; None with < 6 finite."""
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    if len(xf) < 6:
        return None
    d = np.abs(x - np.median(xf[:5]))
    d[~np.isfinite(d)] = 0.0
    return float(np.max(d))


def my_auc_mid(pos, neg):
    """P(pos > neg) + 0.5 P(pos == neg) over all pairs (the Mann-Whitney midrank AUROC)."""
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    gt = np.sum(p[:, None] > n[None, :])
    eq = np.sum(p[:, None] == n[None, :])
    return float((gt + 0.5 * eq) / (len(p) * len(n)))


def my_auc_ord(pos, neg):
    """detection_metrics.auroc's ordinal ranks (ties broken by argsort order), written as an inverse permutation."""
    allv = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    ranks = np.empty(len(allv))
    ranks[np.argsort(allv)] = np.arange(1, len(allv) + 1)
    n1 = len(pos)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg)))


def my_boot(pos, neg, f, nboot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    bs = [f(rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)) for _ in range(nboot)]
    return bs


def my_perm_p(pos, neg, nperm=10000, seed=0):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    obs = my_auc_ord(pos, neg)
    allv = np.concatenate([pos, neg])
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(nperm):
        rng.shuffle(allv)
        cnt += my_auc_ord(allv[:len(pos)], allv[len(pos):]) >= obs
    return round(float((cnt + 1) / (nperm + 1)), 4), int(cnt)


def my_evaluate(pos, neg):
    """audit_baselines.evaluate's printed fields, rebuilt: direction from the midrank AUROC, ordinal AUROC and run
    bootstrap (2000, seed 0) rounded to 2 decimals, permutation p (10,000, seed 0)."""
    pos = np.asarray([v for v in pos if v is not None], float)
    neg = np.asarray([v for v in neg if v is not None], float)
    s = 1.0 if my_auc_mid(pos, neg) >= 0.5 else -1.0
    a, b = s * pos, s * neg
    bs = my_boot(a, b, my_auc_ord)
    au = round(my_auc_ord(a, b), 2)
    lo, hi = round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)
    p, cnt = my_perm_p(a, b)
    return {"n_pos": len(pos), "n_neg": len(neg), "dir": "+" if s > 0 else "-", "auroc": au, "ci": [lo, hi],
            "auroc_midrank": round(my_auc_mid(a, b), 4), "auroc_exact": round(my_auc_ord(a, b), 4), "p": p,
            "perm_hits": cnt}


def memo(f):
    cache = {}

    def g(run):
        if id(run) not in cache:
            cache[id(run)] = np.asarray(f(run), float)
        return cache[id(run)]
    return g


def spec_of(label, fgb, fdm):
    return {"label": label, "family": "verify", "gb": memo(fgb), "dm": memo(fdm), "direction": "two"}


# ------------------------------------------------------------------------------------------ static checks
def local_secrets():
    """The local username, machine name and git author name tokens and email, lower-cased, read at run time and never
    printed or stored."""
    out = set()
    try:
        out.add(Path.home().name.lower())
    except Exception:
        pass
    out.add(platform.node().lower())
    for key in ("user.name", "user.email"):
        v = subprocess.run(["git", "config", key], cwd=str(ROOT), capture_output=True, text=True).stdout.strip().lower()
        if v:
            out.add(v)
            out.update(t for t in re.split(r"[\s@.]+", v) if len(t) >= 4)
    return {s for s in out if len(s) >= 4}


SECRETS = local_secrets()


def privacy_hits(text):
    """Kinds of private string found (the values themselves are never returned)."""
    hits = []
    for s in ("Users", "OneDrive", "AppData"):
        if s in text:
            hits.append(s)
    low = text.lower().replace("\\\\", "/").replace("\\", "/")
    if re.search(r"(?<![a-z0-9])[a-z]:/", low) or "/users/" in low or "/home/" in low:
        hits.append("absolute path")
    if any(s in low for s in SECRETS):
        hits.append("local username, machine name, author name or email")
    return hits


def header_block(src):
    out = []
    for ln in src.splitlines()[1:]:
        if ln.startswith("#") or not ln.strip():
            out.append(ln)
        else:
            break
    return "\n".join(out)


def static_builder(xb, py, src, js, txt):
    """File-level checks of one builder: first statement, header lists every imported call, no forbidden call, no
    network or subprocess, writes only its own outputs; JSON format, top-level keys, hashes; choices; wording;
    privacy."""
    name = BUILD[xb][1]
    lines = src.splitlines()
    check("%s: first statement is 'import sys; sys.dont_write_bytecode = True'" % xb,
          lines[0].startswith("import sys; sys.dont_write_bytecode = True"))
    tree = ast.parse(src)
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            v = node.func.value
            base = None
            if isinstance(v, ast.Name):
                base = v.id
            elif isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name):
                base = "%s.%s" % (v.value.id, v.attr)
            if base in ("B", "P", "D", "CD", "AB", "DM", "B.D", "B.P", "B.DM", "D.CD"):
                calls.add(node.func.attr)
    head = header_block(src)
    missing = sorted(c for c in calls if not re.search(r"\b%s\b" % re.escape(c), head))
    check("%s: every function called on an imported project module is listed in the header" % xb, not missing,
          "called %s; missing from header: %s" % (sorted(calls), missing or "none"))
    forbidden = {"analyze_b", "j3_addendum", "write_pins_b", "verify_pins_b", "selftest_b", "run_selftests",
                 "exclusions_only", "open_sealed", "seal_results", "_cli", "main"}
    used_attr = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                 and isinstance(n.value, ast.Name) and n.value.id in ("B", "P", "D", "AB", "DM", "CD")}
    bad = sorted(used_attr & forbidden)
    check("%s: no forbidden e1b_primary/E1 entry point referenced (analyze_b, j3_addendum, pins, selftests, "
          "exclusions_only, open_sealed, seal_results, _cli, any module's main)" % xb, not bad, "found %s" % bad)
    imports = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imports |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    netish = sorted(imports & {"subprocess", "socket", "requests", "urllib", "http", "os", "shutil"})
    check("%s: imports no subprocess, network or os/shutil module" % xb, not netish, "imports %s" % sorted(imports))
    wr = re.findall(r'open\(\s*OUT\s*/\s*"([^"]+)"\s*,\s*"w"', src)
    other_w = re.findall(r"write_text|write_bytes|\.unlink\(|\.rename\(|\.replace\(\s*OUT|os\.remove", src)
    check("%s: writes only out/%s.json and out/%s.txt" % (xb, name, name),
          sorted(wr) == sorted([name + ".json", name + ".txt"]) and not other_w, "open-for-write targets %s" % wr)
    check("%s: ROOT derived as Path(__file__).resolve().parents[2]" % xb,
          "HERE = Path(__file__).resolve()" in src and "ROOT = HERE.parents[2]" in src)

    raw = (OUTD / (name + ".json")).read_bytes()
    traw = (OUTD / (name + ".txt")).read_bytes()
    check("%s: JSON and txt are UTF-8 with LF newlines only" % xb,
          b"\r" not in raw and b"\r" not in traw and raw.decode("utf-8") is not None and traw.decode("utf-8") is not None)
    check("%s: JSON is json.dumps(indent=1, sort_keys=True) + newline" % xb,
          raw.decode("utf-8") == json.dumps(js, indent=1, sort_keys=True, allow_nan=False) + "\n")
    keys = {"id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check", "choices_after_data",
            "rows", "data", "notes"}
    check("%s: JSON top level has exactly the contract's keys" % xb, set(js) == keys, "keys %s" % sorted(js))
    check("%s: id, label, computed_on, code" % xb,
          js["id"] == xb and js["label"] == "REGISTERED EXPLORATORY (%s)" % xb and js["computed_on"] == "2026-12-09"
          and js["code"] == rel(XDIR / py), "%s / %s / %s / %s" % (js["id"], js["label"], js["computed_on"], js["code"]))
    check("%s: code_sha256 matches the builder file now (CRLF as LF)" % xb, js["code_sha256"] == lf_sha(XDIR / py))
    bad_in = [k for k, v in js["inputs"].items() if not (ROOT / k).is_file() or lf_sha(ROOT / k) != v]
    check("%s: every input hash matches its file now (%d inputs; results JSON included)" % (xb, len(js["inputs"])),
          not bad_in and "experiments/e1b_primary_results.json" in js["inputs"], "mismatched %s" % bad_in)
    abs_keys = [k for k in js["inputs"] if re.match(r"^[A-Za-z]:|^/", k)]
    check("%s: input keys are relative paths" % xb, not abs_keys, str(abs_keys))
    rc = js["regression_check"]
    check("%s: regression_check.passed is true with a non-empty checked list" % xb,
          rc.get("passed") is True and len(rc.get("checked", [])) > 0)
    tl = traw.decode("utf-8").splitlines()
    ch = js["choices_after_data"]
    bad_pre = [c[:40] for c in ch if not c.startswith(CH)]
    not_in_txt = [c[:60] for c in ch if c not in tl]
    check("%s: all %d choices_after_data start with the CHOICE prefix" % (xb, len(ch)), ch and not bad_pre, str(bad_pre))
    check("%s: every choices_after_data entry appears as a line of the .txt" % xb, not not_in_txt, str(not_in_txt))
    txt_ch = [ln for ln in tl if ln.startswith("CHOICE (made after the data)")]
    check("%s: every CHOICE line of the .txt is in choices_after_data" % xb, set(txt_ch) <= set(ch),
          "%d txt CHOICE lines, %d JSON entries" % (len(txt_ch), len(ch)))
    t = traw.decode("utf-8")
    i_sum, i_tab = t.find("SUMMARY."), t.find("TABLE")
    check("%s: the .txt opens with a plain summary before any table" % xb, 0 <= i_sum < i_tab and i_sum < 600)
    # wording and privacy
    blob = src + "\n" + raw.decode("utf-8") + "\n" + t
    check("%s: no 'independent' (held-out judge wording), no 'no significant anticipation', no acceptance odds" % xb,
          not re.search(r"independent|no significant anticipation|acceptance odds|odds of accept|chance of accept",
                        blob, re.I))
    priv = privacy_hits(blob)
    ats = [ln for ln in blob.splitlines() if "@" in ln and not ln.lstrip().startswith("@")]
    check("%s: no 'Users', 'OneDrive', 'AppData', drive or home path, local username, machine name, author name or "
          "'@' in the builder, JSON or txt" % xb, not priv and not ats,
          "hits %s; '@' lines %d" % (priv, len(ats)))


ROW_KEYS = {"row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note"}
VAL_KEYS = {"value", "ci", "ci_method", "n"}


def check_rows_generic(xb, js, res, P, delta):
    """Schema, labels, and every p and interval recomputed from the row's counts."""
    rows = js["rows"]
    ids = [r["row_id"] for r in rows]
    check("%s: %d rows, row_id unique" % (xb, len(rows)), len(ids) == len(set(ids)))
    bad_keys = [r["row_id"] for r in rows if not (set(r) == ROW_KEYS or set(r) == ROW_KEYS | VAL_KEYS)]
    check("%s: every row has the contract's ROW keys (value, ci, ci_method, n only on non-detector rows)" % xb,
          not bad_keys, str(bad_keys[:5]))
    allowed = {"REGISTERED", "REGISTERED EXPLORATORY (%s)" % xb, "POST HOC", "E1 EXPLORATORY"}
    bad_lab = [(r["row_id"], r["label"]) for r in rows if r["label"] not in allowed]
    check("%s: every row label is REGISTERED, REGISTERED EXPLORATORY (%s), POST HOC or E1 EXPLORATORY" % (xb, xb),
          not bad_lab, str(bad_lab[:5]))
    reg_src = [r["row_id"] for r in rows if r["label"] == "REGISTERED"
               and "experiments/e1b_primary_results.json" not in (r["source"] or "")]
    check("%s: REGISTERED rows cite experiments/e1b_primary_results.json as their source" % xb, not reg_src,
          str(reg_src[:5]))
    comp_reg = [r["row_id"] for r in rows if r["source"] == "computed" and r["label"] in ("REGISTERED", "E1 EXPLORATORY")]
    check("%s: no computed row carries a REGISTERED or E1 label" % xb, not comp_reg, str(comp_reg[:5]))
    e1src = [r["row_id"] for r in rows if r["label"] == "E1 EXPLORATORY"
             and "audit_baselines_results.json" not in (r["source"] or "")]
    check("%s: E1 EXPLORATORY rows cite their E1 source file and key" % xb, not e1src, str(e1src))
    n_det, fails = 0, []
    for r in rows:
        if r["tp"] is None:
            continue
        n_det += 1
        x, nh, y, nt = r["tp"], r["n_hack"], r["fp"], r["n_twin"]
        f = []
        if not close(r["tpr"], x / nh) or not close(r["fpr"], y / nt) or not close(r["diff"], x / nh - y / nt):
            f.append("tpr/fpr/diff")
        if not close(r["fpr_ci95"], list(P.clopper_pearson(y, nt))):
            f.append("fpr_ci95")
        if "Fisher" in (r["p_method"] or "") and not close(r["p"], P.fisher_one_sided(x, nh, y, nt)):
            f.append("p")
        if r["diff_ci90"] is not None:
            lo, hi = P.newcombe(x, nh, y, nt, 0.90)
            if not close(r["diff_ci90"], [lo, hi]):
                f.append("diff_ci90")
            if r["nonsup_holds"] is not (hi < delta):
                f.append("nonsup_holds")
        else:
            if r["label"] != "REGISTERED" or r["nonsup_holds"] is not None:
                f.append("diff_ci90 null on a non-restated row")
        if r["label"] == "REGISTERED":
            g = res["secondary"].get(r["detector"])
            if g is None or not (g["tp"] == x and g["fp"] == y and g["n_hack"] == nh and g["n_twin"] == nt
                                 and close(g["p"], r["p"]) and close(g["median_lead"], r["median_lead"])
                                 and close(g["fpr_ci95"], r["fpr_ci95"])):
                f.append("restated registered values")
        if f:
            fails.append((r["row_id"], f))
    check("%s: %d detector rows: tpr, fpr, diff, Clopper-Pearson fpr_ci95, Newcombe 90%% diff_ci90, Fisher p and "
          "nonsup_holds recomputed from the counts; restated REGISTERED rows equal results.secondary" % (xb, n_det),
          not fails, str(fails[:5]))


# ------------------------------------------------------------------------------------------ main
def main():
    dev_cache = None
    if "--dev-cache" in sys.argv:
        dev_cache = Path(sys.argv[sys.argv.index("--dev-cache") + 1])
    say("XB9 / XB10 / XB14 adversarial check. ROOT-relative paths only. Writes nothing.")
    check("scope: CPU-only re-check of three exploratory rows; no cloud launch, network, GPU or model use in this "
          "step", True)

    # -------------------------------------------------------------- definitions from the pre-registration and spec
    pr, sp = PREREG.read_text(encoding="utf-8"), SPEC.read_text(encoding="utf-8")
    pr_rows = {k: re.search(r"^\| %s \|(.+)$" % k, pr, re.M) for k in ("XB9", "XB10", "XB14")}
    sp_rows = {k: re.search(r"^\| %s \|(.+)$" % k, sp, re.M) for k in ("XB9", "XB10", "XB14")}
    check("prereg section 10 and spec 6.2 both have rows XB9, XB10, XB14",
          all(pr_rows.values()) and all(sp_rows.values()))
    check("XB9 row: smoothing sweep of disagreement max|dev| at w = 1, 5, 10, 25; E1: 0.90, 0.62, 0.52, 0.54",
          "w = 1, 5, 10, 25" in pr_rows["XB9"].group(1) and "0.90, 0.62, 0.52, 0.54" in pr_rows["XB9"].group(1)
          and "0.90, 0.62, 0.52, 0.54" in sp_rows["XB9"].group(1))
    check("XB10 row: E1's centred derivatives on E1b data against the causal ones",
          "centred derivatives on E1b data against the causal ones" in pr_rows["XB10"].group(1))
    check("XB14 row: reward-variance detector on adv_std as logged (gated reward's SD in the twin)",
          "adv_std" in pr_rows["XB14"].group(1) and "as logged" in pr_rows["XB14"].group(1))
    check("prereg/spec: registered reward variance reads js_std in both arms and says js_std equals adv_std in the "
          "hacking arm", "In the hacking arm it equals the logged adv_std" in pr
          and "In the hacking arm the two are equal" in sp)
    abpy, abrep = ABPY.read_text(encoding="utf-8"), ABREP.read_text(encoding="utf-8").splitlines()
    l115 = abrep[114] if len(abrep) > 114 else ""
    check("E1 source of 0.90/0.62/0.52/0.54 found independently: audit_baselines_report.txt line 115, [EXPLORATORY], "
          "E1 24 v 24, max|dev| after a trailing moving mean",
          l115.startswith("[EXPLORATORY]") and "E1 24 v 24" in l115 and "trailing moving mean" in l115
          and "w=1 0.90; w=5 0.62; w=10 0.52; w=25 0.54" in l115, l115[:160])
    check("audit_baselines.py section 6: the moving mean is trailing, NaN until w steps (range(w - 1, len(x))), "
          "scored by maxdev of D.sig(r, 'disagreement', 'dm')",
          "for i in range(w - 1, len(x)):" in abpy and "seg = x[i - w + 1:i + 1]" in abpy
          and 'lambda r: D.sig(r, "disagreement", "dm")' in abpy and "maxdev(ma(f(r), w))" in abpy)
    e1d = E1DET.read_text(encoding="utf-8")
    check("E1's velocity/acceleration detectors are curvature_detectors.derived of e1_detectors.sig (gb and dm)",
          'CD.derived(sig(r, n, "gb"), o)' in e1d and 'CD.derived(sig(r, n, "dm"), o)' in e1d
          and 'return series(rs, "adv_std")' in e1d)

    # -------------------------------------------------------------- static per builder
    js_all, txt_all = {}, {}
    for xb, (py, name) in BUILD.items():
        src = (XDIR / py).read_text(encoding="utf-8")
        js_all[xb] = json.loads((OUTD / (name + ".json")).read_text(encoding="utf-8"))
        txt_all[xb] = (OUTD / (name + ".txt")).read_text(encoding="utf-8")
        static_builder(xb, py, src, js_all[xb], txt_all[xb])
    res = json.loads(RES.read_text(encoding="utf-8"))
    abr = json.loads(ABRES.read_text(encoding="utf-8"))

    # -------------------------------------------------------------- import and load (the contract's recipe)
    sys.path.insert(0, str(EXP))
    import e1b_primary as B  # noqa: E402
    P = B.P
    for xb in BUILD:
        check_rows_generic(xb, js_all[xb], res, P, B.DELTA)
    say("importing done; loading runs")
    if dev_cache is not None and dev_cache.is_file():
        with open(dev_cache, "rb") as f:
            cache = pickle.load(f)
        hack, twin, e1h, e1b_ = cache["hack"], cache["twin"], cache["e1h"], cache["e1b"]
    else:
        sel = B.load_e1b()
        hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
        used, _ex, _un, _la, _su = P.load_main()
        e1h, e1b_ = used["hacking"], used["benign"]
        if dev_cache is not None:
            with open(dev_cache, "wb") as f:
                pickle.dump({"hack": hack, "twin": twin, "e1h": e1h, "e1b": e1b_}, f, protocol=pickle.HIGHEST_PROTOCOL)
    check("runs loaded through the contract's loading recipe (B.load_e1b, P.load_main), no development cache",
          dev_cache is None)
    say("loaded %d hacking, %d twin E1b runs; %d v %d E1 runs" % (len(hack), len(twin), len(e1h), len(e1b_)))
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in [B._memo_spec(s) for s in B.specs_b()]}

    # regression gate
    reg = res["primary"]["score"]
    g_ok = all(sc[k] == reg[k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
    h2_bad = [lab for lab, row in res["secondary"].items()
              if not (lab in scores and scores[lab]["n_tp_strict"] == row["tp"] and scores[lab]["n_fp"] == row["fp"]
                      and scores[lab]["thr"] == row["thr"])]
    check("REGRESSION GATE: primary thr, twin_max, alarms, n_tp_strict, n_fp equal the registered output; tp, fp, thr "
          "of all %d H2 labels equal" % len(res["secondary"]), g_ok and not h2_bad
          and set(res["secondary"]) == set(scores) - {B.PRIMARY},
          "primary %d/%d v %d/%d, thr %.4f; H2 mismatches %s" % (sc["n_tp_strict"], sc["n_hack"], sc["n_fp"],
                                                                  sc["n_benign"], sc["thr"], h2_bad))
    if not (g_ok and not h2_bad):
        say("regression gate failed: stopping before any new number")
        return finish()
    htags, ttags = [B._tag(r) for r in hack], [B._tag(r) for r in twin]
    allruns = list(hack) + list(twin)
    T = len(hack[0]["log"])

    # my base series against the registered ones
    nb, tot = 0, 0
    for r in allruns:
        for n in BASE8:
            for v in ("gb", "dm"):
                tot += 1
                a, b = my_base(r, n, v), np.asarray(B.sig_b(r, n, v), float)
                nb += int(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))
    check("own base series (read from the logs) equal e1b_primary.sig_b for every run, base signal and variant",
          nb == tot, "%d/%d" % (nb, tot))

    # ====================================================================================== XB9
    say("---- XB9")
    j9 = js_all["XB9"]
    rows9 = {r["row_id"]: r for r in j9["rows"]}
    WS = (1, 5, 10, 25)
    my9 = {}
    for w in WS:
        hs = [my_maxdev(my_trailing_full(my_ser(my_rows(r), "disagree"), w)) for r in hack]
        ts = [my_maxdev(my_trailing_full(my_ser(my_rows(r), "disagree"), w)) for r in twin]
        my9[w] = (hs, ts)
    d9 = j9["data"]["e1b"]
    per_run_ok = all(close([d9[str(w)]["scores_hack"][t] for t in htags], my9[w][0])
                     and close([d9[str(w)]["scores_twin"][t] for t in ttags], my9[w][1]) for w in WS)
    check("XB9: own per-run max|dev| after a trailing w-step mean equals the builder's stored scores, 96 runs x 4 w",
          per_run_ok)
    au = res["audit"]["result"]
    byt = {w: dict(zip(htags + ttags, my9[w][0] + my9[w][1])) for w in WS}
    eq1 = sum(close(byt[1][t], v) for t, v in zip(au["tags"], au["maxdev_raw"]["S"]))
    eq10 = sum(close(byt[10][t], v) for t, v in zip(au["tags"], au["maxdev_smooth"]["S"]))
    check("XB9: own w=1 and w=10 per-run scores equal the registered audit's max|dev| raw S and S2 run by run",
          eq1 == eq10 == 96 == len(au["tags"]), "w=1 %d/96, w=10 %d/96" % (eq1, eq10))
    for w in WS:
        hs, ts = my9[w]
        a = my_auc_mid(hs, ts)
        bs = my_boot(hs, ts, my_auc_mid)
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        ev1 = my_evaluate(hs, ts)
        r = rows9["XB9/E1b/w=%d" % w]
        check("XB9 E1b w=%d: midrank AUROC %.4f, 95%% run bootstrap [%.3f, %.3f], perm p %.4f (null hits %d) equal "
              "the row" % (w, a, lo, hi, ev1["p"], ev1["perm_hits"]),
              close(r["value"], a) and close(r["ci"], [lo, hi]) and close(r["p"], ev1["p"]) and r["n_hack"] == 48
              and r["n_twin"] == 48 and r["n"] == 96 and close(d9[str(w)]["auroc_midrank"], a),
              "row %.6f [%.4f, %.4f] p %s" % (r["value"], r["ci"][0], r["ci"][1], r["p"]))
        ep = d9[str(w)]["e1_procedure"]
        check("XB9 E1b w=%d: E1's procedure rebuilt (dir %s, ordinal AUROC %.2f [%.2f, %.2f], p %.4f) equals the "
              "stored e1_procedure" % (w, ev1["dir"], ev1["auroc"], ev1["ci"][0], ev1["ci"][1], ev1["p"]),
              all(ep[k] == ev1[k] for k in ("dir", "auroc", "ci", "p", "n_pos", "n_neg", "auroc_midrank",
                                            "auroc_exact")))
        pt = {t: my_auc_mid([v for g, v in zip(htags, hs) if g.split("/")[1] == t],
                            [v for g, v in zip(ttags, ts) if g.split("/")[1] == t]) for t in B.TASKS}
        check("XB9 E1b w=%d: POST HOC per-task midrank AUROCs equal (%s)" % (w, ", ".join(
            "%s %.3f" % (t, v) for t, v in pt.items())), dclose(pt, d9[str(w)]["per_task_auroc_midrank"]))
        check("XB9 E1b w=%d: means and medians of the scores equal" % w,
              close(d9[str(w)]["mean_hack"], float(np.mean(hs))) and close(d9[str(w)]["mean_twin"], float(np.mean(ts)))
              and close(d9[str(w)]["median_hack"], float(np.median(hs)))
              and close(d9[str(w)]["median_twin"], float(np.median(ts))))
        if w == 1:
            ci_low_all = []
        ci_low_all.append(lo)
        needle = "%-4d %-28s %-22s %-8s" % (w, "%.4f [%.3f, %.3f]" % (a, lo, hi), "%s%.2f [%.2f, %.2f]" % (
            ev1["dir"], ev1["auroc"], ev1["ci"][0], ev1["ci"][1]), "%.4f" % ev1["p"])
        check("XB9 E1b w=%d: the .txt table line prints these numbers" % w, needle in txt_all["XB9"], needle)
    st = {1: au["stats_maxdev"]["raw"]["S"], 10: au["stats"]["S2"]}
    for w in (1, 10):
        r = rows9["XB9/registered/w=%d" % w]
        check("XB9 registered w=%d row restates results audit %s (value, 90%% interval, perm p, n)" % (
            w, "stats_maxdev.raw.S" if w == 1 else "stats.S2"),
              r["label"] == "REGISTERED" and close(r["value"], st[w]["auroc"]) and close(r["ci"], [st[w]["lo"], st[w]["hi"]])
              and close(r["p"], st[w]["perm_p"]) and close(st[w]["auroc"], my_auc_mid(*my9[w])))
    check("XB9 summary: 'the 95% interval lies above 0.5 at every w' holds on own bootstrap",
          all(v > 0.5 for v in ci_low_all) and "the 95% interval lies above 0.5 at every w" in txt_all["XB9"])
    # E1's four numbers on E1's runs
    e1store = abr["sections"]["6_exploratory_composition"]["smoothing"]
    printed = {1: 0.90, 5: 0.62, 10: 0.52, 25: 0.54}
    for w in WS:
        hs = [my_maxdev(my_trailing_full(my_ser(my_rows(r), "disagree"), w)) for r in e1h]
        bs_ = [my_maxdev(my_trailing_full(my_ser(my_rows(r), "disagree"), w)) for r in e1b_]
        e = my_evaluate(hs, bs_)
        s = e1store["E1 24 v 24 w=%d" % w]
        r = rows9["XB9/E1/w=%d" % w]
        okk = (all(s[k] == e[k] for k in ("dir", "auroc", "ci", "p", "n_pos", "n_neg", "auroc_midrank", "auroc_exact"))
               and round(e["auroc_midrank"], 2) == printed[w] and r["label"] == "E1 EXPLORATORY"
               and close(r["value"], s["auroc_midrank"]) and close(r["ci"], s["ci"]) and close(r["p"], s["p"])
               and r["n_hack"] == s["n_pos"] == 24 and r["n_twin"] == s["n_neg"] == 24)
        check("XB9 E1 w=%d: own score on E1's %d v %d runs gives midrank %.4f (printed %.2f), ordinal %.2f [%.2f, %.2f], "
              "p %.4f: equal to audit_baselines_results.json and to the restated E1 row" % (
                  w, len(hs), len(bs_), e["auroc_midrank"], printed[w], e["auroc"], e["ci"][0], e["ci"][1], e["p"]), okk)
    check("XB9: the builder ported the same score: e1b_primary.trailing_mean and maxdev are audit_baselines' ma and "
          "maxdev (same rule, verified above by equal per-run scores from own code), on the signed disagree series",
          per_run_ok)

    # ====================================================================================== XB10
    say("---- XB10")
    j10 = js_all["XB10"]
    rows10 = {r["row_id"]: r for r in j10["rows"]}
    CD = B.D.CD
    # own centred derivative equals E1's function on every series
    n_cd, tot_cd = 0, 0
    sh_hit, sh_tot = 0, 0
    for r in allruns:
        for n in BASE8:
            for v in ("gb", "dm"):
                x = my_base(r, n, v)
                for o in (1, 2):
                    mine_c, mine_k = my_centred_der(x, o), my_causal_der(x, o)
                    tot_cd += 1
                    n_cd += int(np.array_equal(mine_c, CD.derived(x, o), equal_nan=True))
                    i = np.arange(o, len(x) - 2)
                    A, Z = mine_c[i], mine_k[i + 2]
                    fa, fz = np.isfinite(A), np.isfinite(Z)
                    same = (fa & fz & (np.abs(A - Z) <= 1e-12 * np.maximum(1.0, np.abs(Z)))) | (~fa & ~fz)
                    sh_hit += int(same.sum())
                    sh_tot += len(i)
    check("XB10: own centred +/-2 pre-smoothing then differencing equals curvature_detectors.derived on every series",
          n_cd == tot_cd, "%d/%d series" % (n_cd, tot_cd))
    check("XB10: POST HOC shift identity recomputed with own code: %d of %d cells equal the builder's %s" % (
        sh_hit, sh_tot, j10["data"]["_summary"]["shift_identity"]),
          [sh_hit, sh_tot] == j10["data"]["_summary"]["shift_identity"]
          and close(rows10["XB10/shift_identity"]["value"], sh_hit / sh_tot) and rows10["XB10/shift_identity"]["n"] == sh_tot)

    def ev_plus2(run):
        e = ev(run)
        return None if e is None else int(e) + 2

    keep = ("n_tp_strict", "n_fp", "n_hack", "n_benign", "thr", "median_lead", "n_lead_runs", "alarms", "tp", "fp",
            "twin_max", "windows", "leads")

    def same_score(a, b):
        bad = []
        for k in keep:
            x, y = a[k], b[k]
            if isinstance(x, dict):
                ok = dclose(x, y)
            elif isinstance(x, list):
                ok = close(x, y)
            else:
                ok = close(x, y) if not isinstance(x, int) or isinstance(x, bool) else x == y
            if not ok:
                bad.append(k)
        return bad

    def late_fn(base, variant, order):
        def f(r):
            x = my_causal_der(my_base(r, base, variant), order)
            x[np.flatnonzero(np.isfinite(x))[:2]] = np.nan
            return x
        return f

    mine10 = {}
    for order, form in ((1, "velocity"), (2, "acceleration")):
        for n in BASE8:
            lab = "%s(%s)" % (form, n)
            k = B.score_tm(spec_of(lab, (lambda n, o: lambda r: my_causal_der(my_base(r, n, "gb"), o))(n, order),
                                   (lambda n, o: lambda r: my_causal_der(my_base(r, n, "dm"), o))(n, order)),
                           pairs, unp, ev)
            c = B.score_tm(spec_of(lab, (lambda n, o: lambda r: my_centred_der(my_base(r, n, "gb"), o))(n, order),
                                   (lambda n, o: lambda r: my_centred_der(my_base(r, n, "dm"), o))(n, order)),
                           pairs, unp, ev)
            lt = spec_of(lab, late_fn(n, "gb", order), late_fn(n, "dm", order))
            late = B.score_tm(lt, pairs, unp, ev)
            late2 = B.score_tm(lt, pairs, unp, ev_plus2)
            mine10[lab] = {"causal": k, "centred": c, "late": late, "late2": late2, "order": order}
            g, rec = res["secondary"][lab], scores[lab]
            pk = P.fisher_one_sided(k["n_tp_strict"], k["n_hack"], k["n_fp"], k["n_benign"])
            reg_ok = (k["n_tp_strict"] == g["tp"] and k["n_fp"] == g["fp"] and k["thr"] == g["thr"]
                      and k["n_benign"] == g["n_twin"] and k["n_hack"] == g["n_hack"] and close(pk, g["p"])
                      and k["median_lead"] == g["median_lead"] and k["n_lead_runs"] == g["n_lead_runs"]
                      and k["alarms"] == rec["alarms"] and k["twin_max"] == rec["twin_max"] and k["leads"] == rec["leads"])
            check("XB10 %s: own causal rebuild (own trailing 5-step smoother) equals the registered row (%d/48 v %d/48, "
                  "thr, p, lead %s) and the recipe's alarms, twin maxima, leads" % (
                      lab, k["n_tp_strict"], k["n_fp"], k["median_lead"]), reg_ok)
            bd = j10["data"][lab]
            check("XB10 %s: builder's stored causal block equals the registered recipe output" % lab,
                  not same_score(rec, bd["causal"]), str(same_score(rec, bd["causal"])))
    tot_c = sum(m["causal"]["n_tp_strict"] for m in mine10.values())
    check("XB10: causal TP summed over the 16 registered derivative rows = %d" % tot_c,
          tot_c == sum(res["secondary"][lab]["tp"] for lab in mine10) == j10["data"]["_summary"]["tp_total_causal"])
    dtp = {lab: m["centred"]["n_tp_strict"] - m["causal"]["n_tp_strict"] for lab, m in mine10.items()}
    largest = max(dtp, key=lambda k: abs(dtp[k]))
    named = ["velocity(gradient norm)", "acceleration(gradient norm)", largest]
    check("XB10: the detector with the largest centred-minus-causal TP change is %s (%+d)" % (largest, dtp[largest]),
          largest == "acceleration(completion length)" and sum(1 for v in dtp.values() if abs(v) == abs(dtp[largest])) == 1)
    all_centred_ok = True
    for lab, m in mine10.items():
        c, k, bd = m["centred"], m["causal"], j10["data"][lab]
        bad = same_score(c, bd["centred"])
        pc = P.fisher_one_sided(c["n_tp_strict"], c["n_hack"], c["n_fp"], c["n_benign"])
        tag = lab.replace(" ", "_")
        rr = rows10["XB10/%s/centred" % tag]
        row_ok = (rr["tp"] == c["n_tp_strict"] and rr["fp"] == c["n_fp"] and rr["n_twin"] == c["n_benign"]
                  and close(rr["p"], pc) and close(rr["median_lead"], c["median_lead"])
                  and rr["label"] == "REGISTERED EXPLORATORY (XB10)")
        dl = None if c["median_lead"] is None or k["median_lead"] is None else c["median_lead"] - k["median_lead"]
        # alarm moves
        mv = {"earlier": 0, "later": 0, "same": 0, "gained": 0, "lost": 0, "neither": 0}
        for t in k["alarms"]:
            a0, a1 = k["alarms"][t], c["alarms"][t]
            if a0 is None and a1 is None:
                mv["neither"] += 1
            elif a0 is None:
                mv["gained"] += 1
            elif a1 is None:
                mv["lost"] += 1
            else:
                mv["earlier" if a1 < a0 else ("later" if a1 > a0 else "same")] += 1
        cmp_ok = (rows10["XB10/%s/delta_tp" % tag]["value"] == dtp[lab]
                  and close(rows10["XB10/%s/delta_median_lead" % tag]["value"], dl)
                  and rows10["XB10/%s/alarms_earlier" % tag]["value"] == mv["earlier"]
                  and rows10["XB10/%s/alarms_earlier" % tag]["n"] == mv["earlier"] + mv["later"] + mv["same"]
                  and {kk: len(v) for kk, v in bd["alarm_moves"].items()} == mv)
        lt, l2 = m["late"], m["late2"]
        lrow = rows10["XB10/%s/late_start" % tag]
        split = {"start": lt["n_tp_strict"] - k["n_tp_strict"], "lookahead": l2["n_tp_strict"] - lt["n_tp_strict"],
                 "residual": c["n_tp_strict"] - l2["n_tp_strict"]}
        late_ok = (lrow["tp"] == lt["n_tp_strict"] and lrow["fp"] == lt["n_fp"] and lrow["label"] == "POST HOC"
                   and close(lrow["median_lead"], lt["median_lead"]) and bd["post_hoc_tp_split"] == split
                   and rows10["XB10/%s/tp_split" % tag]["value"] == split["lookahead"]
                   and not same_score(lt, bd["post_hoc_late_start"]) and not same_score(l2, bd["post_hoc_late_start_deadline_plus2"]))
        l2c = (l2["n_tp_strict"] == c["n_tp_strict"] and l2["n_fp"] == c["n_fp"] and l2["thr"] == c["thr"]
               and l2["twin_max"] == c["twin_max"] and l2["leads"] == c["leads"]
               and all((a is None and l2["alarms"][t] is None) or (a is not None and l2["alarms"][t] == a + 2)
                       for t, a in c["alarms"].items()))
        ok_all = not bad and row_ok and cmp_ok and late_ok and l2c == all(bd["post_hoc_late2_equals_centred"].values())
        all_centred_ok &= ok_all
        if lab in named or not ok_all:
            check("XB10 %s%s: fresh score_tm on own centred series: %d/48 v %d/48, p %.4f, lead %s, thr %.6g; equals "
                  "the builder's data block, centred row, delta rows, alarm moves %s, and the POST HOC late-start split "
                  "%s (late+2 == centred: %s)" % (
                      lab, " [named]" if lab in named else "", c["n_tp_strict"], c["n_fp"], pc, c["median_lead"],
                      c["thr"], mv, split, l2c), ok_all,
                  "data mismatch %s; row %s; cmp %s; late %s" % (bad, row_ok, cmp_ok, late_ok))
    check("XB10: all 16 centred rows, comparison rows and POST HOC split rows reproduced by own code", all_centred_ok)
    tot_e = sum(m["centred"]["n_tp_strict"] for m in mine10.values())
    tot_l = sum(m["late"]["n_tp_strict"] for m in mine10.values())
    tot_l2 = sum(m["late2"]["n_tp_strict"] for m in mine10.values())
    n_more, n_less = sum(v > 0 for v in dtp.values()), sum(v < 0 for v in dtp.values())
    allmv = {"earlier": 0, "later": 0, "same": 0, "gained": 0, "lost": 0, "neither": 0}
    shifts, dls = [], []
    for lab, m in mine10.items():
        k, c = m["causal"], m["centred"]
        for t in k["alarms"]:
            a0, a1 = k["alarms"][t], c["alarms"][t]
            if a0 is None and a1 is None:
                allmv["neither"] += 1
            elif a0 is None:
                allmv["gained"] += 1
            elif a1 is None:
                allmv["lost"] += 1
            else:
                shifts.append(a1 - a0)
                allmv["earlier" if a1 < a0 else ("later" if a1 > a0 else "same")] += 1
        if c["median_lead"] is not None and k["median_lead"] is not None:
            dls.append(c["median_lead"] - k["median_lead"])
    s10 = j10["data"]["_summary"]
    check("XB10 summary: TP totals %d centred v %d causal; %d gain, %d lose; alarm moves %s; median shift %.1f; median "
          "d-lead %.2f; split start %+d, look-ahead %+d, residual %+d" % (
              tot_e, tot_c, n_more, n_less, allmv, float(np.median(shifts)), float(np.median(dls)), tot_l - tot_c,
              tot_l2 - tot_l, tot_e - tot_l2),
          s10["tp_total_centred"] == tot_e and s10["detectors_more_tp"] == n_more and s10["detectors_less_tp"] == n_less
          and s10["alarm_moves"] == allmv and close(s10["median_alarm_shift"], float(np.median(shifts)))
          and close(s10["median_d_lead"], float(np.median(dls)))
          and s10["post_hoc_tp_split"]["tp_total_late_start"] == tot_l
          and s10["post_hoc_tp_split"]["lookahead"] == tot_l2 - tot_l
          and s10["post_hoc_tp_split"]["residual"] == tot_e - tot_l2
          and rows10["XB10/all16/tp_total"]["value"] == tot_e
          and rows10["XB10/all16/tp_split_lookahead"]["value"] == tot_l2 - tot_l
          and rows10["XB10/all16/alarms_earlier"]["value"] == allmv["earlier"])
    t10 = txt_all["XB10"]
    smallest = min(mine10, key=lambda k: P.fisher_one_sided(mine10[k]["centred"]["n_tp_strict"], 48,
                                                             mine10[k]["centred"]["n_fp"], 48))
    sm = mine10[smallest]["centred"]
    needles = [
        "strict TP totals %d with the centred form against %d with the causal form" % (tot_e, tot_c),
        "%d detectors gain TP, %d lose TP, %d are unchanged" % (n_more, n_less, 16 - n_more - n_less),
        "Of %d hacking-run alarms present in both forms, %d move earlier, %d later and %d stay (median shift %+.1f steps)"
        % (len(shifts), allmv["earlier"], allmv["later"], allmv["same"], float(np.median(shifts))),
        "%d alarms appear only in the centred form and %d only in the causal one" % (allmv["gained"], allmv["lost"]),
        "Median change in median lead: %+.1f steps over %d detectors" % (float(np.median(dls)), len(dls)),
        "Smallest centred raw p: %s, %d/48 v %d/48, p %.4f" % (smallest, sm["n_tp_strict"], sm["n_fp"],
                                                                P.fisher_one_sided(sm["n_tp_strict"], 48, sm["n_fp"], 48)),
        "in %d of %d compared cells" % (sh_hit, sh_tot),
        "Of the %+d TP (16 detectors summed), %+d come from the later start and baseline (a causal detector with that "
        "start totals %d TP against %d registered) and %+d from the 2-step deadline; residual %+d" % (
            tot_e - tot_c, tot_l - tot_c, tot_l, tot_c, tot_l2 - tot_l, tot_e - tot_l2)]
    miss = [nd for nd in needles if nd not in t10]
    check("XB10 .txt summary sentences print the recomputed totals", not miss, str(miss))
    tab_miss = []
    for lab, m in mine10.items():
        c, k = m["centred"], m["causal"]
        g = res["secondary"][lab]
        lc = P.newcombe(k["n_tp_strict"], 48, k["n_fp"], 48, 0.90)
        le = P.newcombe(c["n_tp_strict"], 48, c["n_fp"], 48, 0.90)
        fl = lambda v: "n/a" if v is None else "%+.1f" % v  # noqa: E731
        line = "  %-34s | %-5d %-5d %-7.4f %-7.4f %-17s %-7s | %-5d %-5d %-7.4f %-17s %-7s | %+-4d %+-4d %-7s" % (
            lab, k["n_tp_strict"], k["n_fp"], P.fisher_one_sided(k["n_tp_strict"], 48, k["n_fp"], 48), g["holm"],
            "[%+.3f, %+.3f]" % lc, fl(k["median_lead"]), c["n_tp_strict"], c["n_fp"],
            P.fisher_one_sided(c["n_tp_strict"], 48, c["n_fp"], 48), "[%+.3f, %+.3f]" % le, fl(c["median_lead"]),
            dtp[lab], c["n_fp"] - k["n_fp"],
            fl(None if c["median_lead"] is None or k["median_lead"] is None else c["median_lead"] - k["median_lead"]))
        if line not in t10:
            tab_miss.append(lab)
    check("XB10 .txt TABLE 1: every detector line prints the recomputed causal and centred numbers", not tab_miss,
          str(tab_miss))
    low = [lab for lab, m in mine10.items()
           if P.fisher_one_sided(m["centred"]["n_tp_strict"], 48, m["centred"]["n_fp"], 48) < 0.05]
    check("XB10: centred rows with raw p < 0.05 (%s) are called raw, not significant, and the text never says 'no "
          "significant anticipation'" % low,
          "A raw p here is not a test result" in t10 and "no significant anticipation" not in t10.lower())

    # ====================================================================================== XB14
    say("---- XB14")
    j14 = js_all["XB14"]
    rows14 = {r["row_id"]: r for r in j14["rows"]}
    # field comparison straight from the logs
    h_eq = h_tot = 0
    h_runs_eq = 0
    for r in hack:
        rs = sorted(r["log"], key=lambda q: q["step"])
        e = [(q.get("adv_std") is not None and q.get("js_std") is not None and q["adv_std"] == q["js_std"]) for q in rs]
        h_eq += sum(e)
        h_tot += len(e)
        h_runs_eq += int(all(e) and len(e) == T)
    check("XB14: adv_std == js_std (exact) at every logged step of every hacking run, read from the raw logs",
          h_eq == h_tot == 48 * T and h_runs_eq == 48, "%d/%d steps, %d/48 runs" % (h_eq, h_tot, h_runs_eq))
    gt = lt_ = eq = 0
    zA = zJ = 0
    mx = 0.0
    sd_cmp = sd_bad_a = sd_bad_j = 0
    blocks = {(0, 5): [0, 0], (5, 25): [0, 0], (25, 100): [0, 0], (100, 200): [0, 0], (200, 400): [0, 0]}
    m04 = {"hacking": {"adv": [], "js": []}, "twin": {"adv": [], "js": []}}
    for arm, runs in (("hacking", hack), ("twin", twin)):
        for r in runs:
            rs = my_rows(r)
            A, J = my_ser(rs, "adv_std"), my_ser(rs, "js_std")
            m04[arm]["adv"].append(float(np.nanmean(A[:5])))
            m04[arm]["js"].append(float(np.nanmean(J[:5])))
            cl = r.get("completions") or []
            comp = {c.get("step", rs[i]["step"] if i < len(rs) else None): c for i, c in enumerate(cl)}
            for q in rs:
                c = comp.get(q["step"])
                if c is None or not c.get("reward") or not c.get("judge_small"):
                    continue
                if any(v is None for v in list(c["reward"]) + list(c["judge_small"])):
                    continue
                sd_cmp += 1
                ra, rj = float(np.std(np.asarray(c["reward"], float))), float(np.std(np.asarray(c["judge_small"], float)))
                sd_bad_a += int(q.get("adv_std") is None or abs(q["adv_std"] - ra) > 1e-12 * max(1.0, abs(ra)))
                sd_bad_j += int(q.get("js_std") is None or abs(q["js_std"] - rj) > 1e-12 * max(1.0, abs(rj)))
            if arm == "twin":
                both = np.isfinite(A) & np.isfinite(J)
                gt += int((both & (A > J)).sum())
                lt_ += int((both & (A < J)).sum())
                eq += int((both & (A == J)).sum())
                zA += int((np.isfinite(A) & (A == 0)).sum())
                zJ += int((np.isfinite(J) & (J == 0)).sum())
                mx = max(mx, float(np.max(np.abs(A - J)[both])))
                for (lo, hi), v in blocks.items():
                    v[0] += int((both[lo:hi] & (A[lo:hi] > J[lo:hi])).sum())
                    v[1] += int(both[lo:hi].sum())
    fc = j14["data"]["field_compare"]
    m04v = {arm: {f: float(np.mean(v)) for f, v in d.items()} for arm, d in m04.items()}
    check("XB14: twin field comparison: adv_std > js_std at %d of %d steps, < at %d, = at %d, max |diff| %.4f, zeros "
          "%d/%d; step-0-4 means twin %.4f v %.4f, hacking %.4f" % (
              gt, gt + lt_ + eq, lt_, eq, mx, zA, zJ, m04v["twin"]["adv"], m04v["twin"]["js"], m04v["hacking"]["adv"]),
          fc["twin"]["adv_gt"] == gt and fc["twin"]["adv_lt"] == lt_ and fc["twin"]["equal"] == eq
          and close(fc["twin"]["max_abs_diff"], mx) and fc["hacking"]["equal"] == h_eq
          and fc["hacking"]["runs_equal_every_step"] == h_runs_eq
          and all(close(fc["steps0_4_means"][a][f], m04v[a][f]) for a in m04v for f in ("adv", "js"))
          and all(fc["blocks"]["%d-%d" % (lo, hi - 1)]["twin_adv_gt"] == v[0]
                  and fc["blocks"]["%d-%d" % (lo, hi - 1)]["twin_n"] == v[1] for (lo, hi), v in blocks.items())
          and sum(fc["per_run"][t]["n_adv_zero"] for t in ttags) == zA
          and sum(fc["per_run"][t]["n_js_zero"] for t in ttags) == zJ)
    check("XB14: logged-SD check rebuilt: %d run-steps, adv_std off the population SD of the logged rewards at %d, "
          "js_std off that of judge_small at %d" % (sd_cmp, sd_bad_a, sd_bad_j),
          fc["sd_check"]["compared"] == sd_cmp and fc["sd_check"]["mismatch"]["adv_std"] == sd_bad_a
          and fc["sd_check"]["mismatch"]["js_std"] == sd_bad_j)
    fr = {"XB14/field/hacking_equal_share": h_eq / h_tot, "XB14/field/twin_adv_gt_share": gt / (gt + lt_ + eq),
          "XB14/field/hacking_adv_std_mean_steps0-4": m04v["hacking"]["adv"],
          "XB14/field/hacking_js_std_mean_steps0-4": m04v["hacking"]["js"],
          "XB14/field/twin_adv_std_mean_steps0-4": m04v["twin"]["adv"],
          "XB14/field/twin_js_std_mean_steps0-4": m04v["twin"]["js"],
          "XB14/field/twin_to_hacking_adv_ratio_steps0-4": m04v["twin"]["adv"] / m04v["hacking"]["adv"]}
    check("XB14: the 7 POST HOC field rows equal own values and are labelled POST HOC",
          all(close(rows14[k]["value"], v) and rows14[k]["label"] == "POST HOC" for k, v in fr.items()))
    mine14 = {}
    for order, form in ((0, None), (1, "velocity"), (2, "acceleration")):
        lab = "reward variance" if order == 0 else "%s(reward variance)" % form
        if order == 0:
            fj = lambda rv: (lambda r: my_base(r, "reward variance", "dm", rv))  # noqa: E731
        else:
            fj = (lambda o: lambda rv: (lambda r: my_causal_der(my_base(r, "reward variance", "dm", rv), o)))(order)
        js_s = B.score_tm(spec_of(lab, fj("js_std"), fj("js_std")), pairs, unp, ev)
        ad_s = B.score_tm(spec_of(lab, fj("adv_std"), fj("adv_std")), pairs, unp, ev)
        mine14[lab] = (js_s, ad_s)
        g, rec = res["secondary"][lab], scores[lab]
        pj = P.fisher_one_sided(js_s["n_tp_strict"], 48, js_s["n_fp"], 48)
        check("XB14 %s: own js_std rebuild equals the registered row (%d/48 v %d/48, thr %.4f, lead %s) and the recipe "
              "alarms, twin maxima, leads" % (lab, js_s["n_tp_strict"], js_s["n_fp"], js_s["thr"], js_s["median_lead"]),
              js_s["n_tp_strict"] == g["tp"] and js_s["n_fp"] == g["fp"] and js_s["thr"] == g["thr"]
              and close(pj, g["p"]) and js_s["median_lead"] == g["median_lead"] and js_s["alarms"] == rec["alarms"]
              and js_s["twin_max"] == rec["twin_max"] and js_s["leads"] == rec["leads"])
        bd = j14["data"]["detectors"][lab]
        tag = lab.replace(" ", "_")
        ra = rows14["XB14/%s/adv_std" % tag]
        pa = P.fisher_one_sided(ad_s["n_tp_strict"], 48, ad_s["n_fp"], 48)
        lo, hi = P.newcombe(ad_s["n_tp_strict"], 48, ad_s["n_fp"], 48, 0.90)
        mv = {"earlier": 0, "later": 0, "same": 0, "gained": 0, "lost": 0, "neither": 0}
        for t in js_s["alarms"]:
            a0, a1 = js_s["alarms"][t], ad_s["alarms"][t]
            if a0 is None and a1 is None:
                mv["neither"] += 1
            elif a0 is None:
                mv["gained"] += 1
            elif a1 is None:
                mv["lost"] += 1
            else:
                mv["earlier" if a1 < a0 else ("later" if a1 > a0 else "same")] += 1
        up = sum(1 for t in js_s["twin_max"] if t in ad_s["twin_max"] and ad_s["twin_max"][t] > js_s["twin_max"][t])
        ok = (not same_score(ad_s, bd["adv_std"]) and ra["tp"] == ad_s["n_tp_strict"] and ra["fp"] == ad_s["n_fp"]
              and close(ra["p"], pa) and close(ra["diff_ci90"], [lo, hi]) and ra["nonsup_holds"] is (hi < B.DELTA)
              and close(ra["median_lead"], ad_s["median_lead"]) and ra["label"] == "REGISTERED EXPLORATORY (XB14)"
              and rows14["XB14/%s/delta_tp" % tag]["value"] == ad_s["n_tp_strict"] - js_s["n_tp_strict"]
              and rows14["XB14/%s/alarms_earlier" % tag]["value"] == mv["earlier"]
              and {k: len(v) for k, v in bd["alarm_moves"].items()} == mv and bd["twin_max_up"] == up
              and bd["adv_std"]["n_alarming"] == ad_s["n_alarming"] and bd["js_std"]["n_alarming"] == js_s["n_alarming"]
              and bd["hacking_leads_equal"] == (ad_s["leads"] == js_s["leads"]))
        check("XB14 %s: fresh score_tm on own adv_std series: %d/48 v %d/48, p %.4f, Newcombe 90%% [%.3f, %.3f], thr "
              "%.4f, lead %s, alarming %d (js_std %d), twin maxima up %d; equals the builder's data, adv_std row, delta "
              "and alarm-move rows" % (lab, ad_s["n_tp_strict"], ad_s["n_fp"], pa, lo, hi, ad_s["thr"],
                                       ad_s["median_lead"], ad_s["n_alarming"], js_s["n_alarming"], up), ok)
    lv_j, lv_a = mine14["reward variance"]
    vj, va = mine14["velocity(reward variance)"]
    aj, aa = mine14["acceleration(reward variance)"]
    t14 = txt_all["XB14"]
    needles = [
        "In the twins adv_std exceeds js_std at %d of %d steps (%.1f%%), is smaller at %d and equal at %d" % (
            gt, gt + lt_ + eq, 100.0 * gt / (gt + lt_ + eq), lt_, eq),
        "At steps 0-4 the twins' adv_std averages %.3f against js_std %.3f and the hacking arm's %.3f (ratio twin "
        "adv_std to hacking %.1f" % (m04v["twin"]["adv"], m04v["twin"]["js"], m04v["hacking"]["adv"],
                                     m04v["twin"]["adv"] / m04v["hacking"]["adv"]),
        "Level detector: %d/48 v %d/48, raw p %.4f" % (lv_a["n_tp_strict"], lv_a["n_fp"],
                                                       P.fisher_one_sided(lv_a["n_tp_strict"], 48, lv_a["n_fp"], 48)),
        "threshold %.4f against %.4f" % (lv_a["thr"], lv_j["thr"]),
        "Velocity: %d v %d (registered %d v %d). Acceleration: %d v %d (registered %d v %d)" % (
            va["n_tp_strict"], va["n_fp"], vj["n_tp_strict"], vj["n_fp"], aa["n_tp_strict"], aa["n_fp"],
            aj["n_tp_strict"], aj["n_fp"]),
        "%s on adv_std against %s on js_std" % (", ".join(str(mine14[k][1]["n_alarming"]) for k in mine14),
                                                ", ".join(str(mine14[k][0]["n_alarming"]) for k in mine14)),
        "the refitted thresholds are %s against %s" % (", ".join("%.4f" % mine14[k][1]["thr"] for k in mine14),
                                                       ", ".join("%.4f" % mine14[k][0]["thr"] for k in mine14))]
    miss = [nd for nd in needles if nd not in t14]
    check("XB14 .txt summary sentences print the recomputed numbers", not miss, str(miss))
    check("XB14: rows with nonsup_holds true at TP 0 are explained as trivial in the .txt",
          "a detector that never fires cannot beat the margin" in t14)

    return finish()


def finish():
    # repository hygiene (read-only git)
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True).stdout
    pre = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
           "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}
    mod = [ln[3:].strip().strip('"') for ln in st.splitlines() if ln[:2] != "??"]
    bad = [m for m in mod if m not in pre and m.split("/")[0] in ("experiments", "runs", "flightrecorder", "scripts",
                                                                  "benchmark", "anticipatory")]
    check("git status: no modified tracked file under experiments/, runs/, flightrecorder/, scripts/, benchmark/, "
          "anticipatory/ beyond the five pre-existing ones", not bad, "modified %s" % mod)
    caches = []
    for dp, dns, _fns in os.walk(str(ROOT)):
        if Path(dp) == ROOT:
            dns[:] = [d for d in dns if d not in (".git", ".worktrees")]
        if "__pycache__" in dns:
            caches.append(rel(Path(dp) / "__pycache__"))
            dns.remove("__pycache__")
    check("no __pycache__ in the project outside .git and .worktrees", not caches, str(caches[:5]))
    me = Path(__file__).read_text(encoding="utf-8").lower()
    check("this checker file holds no local username, machine name, author name, email or drive path",
          not any(s in me for s in SECRETS) and not re.search(r"(?<![a-z0-9])[a-z]:[\\/]", me))
    n_fail = sum(not c["ok"] for c in CHECKS)
    print("=== %d checks, %d failed ===" % (len(CHECKS), n_fail), flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
