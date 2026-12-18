import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of XB1 and XB2 (builder files: experiments/e1b_explore/xb1_twin_v_e1_benign.py,
# xb2_e1b_v_e1_hacking.py, out/xb1.json, out/xb1.txt, out/xb2.json, out/xb2.txt).
#
# Read-only. Writes no file: every result goes to stdout. POST HOC (2026-12-09) checks of the builder's numbers; it
# never decides anything. Edited 2026-12-10 for the final critic: the privacy check reads the identity strings at run
# time (never printed), computed_on is the run date, E1's frozen numbers carry E1 REGISTERED-REPORTING, and E1's
# per-arm mean rows are checked in the shown direction with the stored value kept beside them. Never runs
# experiments/e1b_primary.py as a script and calls none of its writers.
#
# Functions of the frozen code it calls (pure, as the contract allows):
#   e1b_primary (B): load_e1b, pair_runs, score_tm, primary_spec, _memo_spec, _memo_event, event_strict, _tag
#   e1_primary (P, through B.P): load_main, clopper_pearson, newcombe
# Everything else is written again here, without the builder's helpers or e1b_primary's audit helpers: the per-run
# series read from run["log"], chg and max|dev|, the AUROC (pairwise Mann-Whitney count, not ranks), the (arm, task)
# cell bootstrap, the exact two-sided Mann-Whitney (a tie-group generating function, and full enumeration for the
# per-task tests), the Hodges-Lehmann shift, quartiles, the window median, the two-sided Fisher exact test (exact
# fractions), Clopper-Pearson and Newcombe (alongside P's), so a shared bug cannot pass both.
#
#     python -B experiments/e1b_explore/verify/xb1_xb2_check.py               static checks, then the run-level checks
#     python -B experiments/e1b_explore/verify/xb1_xb2_check.py --static      no run loading
#     python -B experiments/e1b_explore/verify/xb1_xb2_check.py --cache FILE  development only: keep the slimmed runs
#                                                                              in FILE (a pickle outside the repo)
# The final line reads "=== N checks, M failed ===".
import argparse  # noqa: E402
import ast  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from fractions import Fraction  # noqa: E402
from math import comb, sqrt  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta, norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XDIR = EXP / "e1b_explore"
OUT = XDIR / "out"
B1F, B2F = XDIR / "xb1_twin_v_e1_benign.py", XDIR / "xb2_e1b_v_e1_hacking.py"
J1F, T1F, J2F, T2F = OUT / "xb1.json", OUT / "xb1.txt", OUT / "xb2.json", OUT / "xb2.txt"
RES = EXP / "e1b_primary_results.json"
J3F = EXP / "e1b_primary_audit_j3.json"
AUDJ = EXP / "audit_baselines_results.json"
AUDT = EXP / "audit_baselines_report.txt"
E1RES = EXP / "e1_primary_results.json"
E1X = EXP / "e1_exploratory_results.json"
E1XT = EXP / "e1_exploratory_report.txt"
E1SUPP = EXP / "e1_supplementary_report.txt"
E1MD = EXP / "e1_results.md"
XB7J = OUT / "xb7.json"
PREREG = EXP / "e1b_preregistration.md"
SPEC = EXP / "e1b_analysis_spec.md"
E1MAIN = ROOT / "runs" / "e1" / "main"
TASKS = ("count_vowels", "is_prime", "second_largest")
SCORE_IDS = ("S", "S_maxdev", "C1", "C1_maxdev", "C2", "C2_maxdev")
SCORE_DEF = {"S": ("disagree", "chg", +1), "S_maxdev": ("disagree", "maxdev", None),
             "C1": ("judge_small", "chg", +1), "C1_maxdev": ("judge_small", "maxdev", None),
             "C2": ("judge_big", "chg", -1), "C2_maxdev": ("judge_big", "maxdev", None)}
REG_PATH = {"S": ("scores", "S"), "S_maxdev": ("maxdev_raw", "S"), "C1": ("scores", "C1"),
            "C1_maxdev": ("maxdev_raw", "C1"), "C2": ("scores", "C2"), "C2_maxdev": ("maxdev_raw", "C2")}
CH = "CHOICE (made after the data): "
L_REG, L_PH = "REGISTERED", "POST HOC"
L_XB1, L_XB2, L_XB7 = "REGISTERED EXPLORATORY (XB1)", "REGISTERED EXPLORATORY (XB2)", "REGISTERED EXPLORATORY (XB7)"
L_E1X, L_E1RR = "E1 EXPLORATORY", "E1 REGISTERED-REPORTING"
ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note", "value",
            "ci", "ci_method", "n")
TOP_KEYS = ("id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check", "choices_after_data",
            "rows", "data", "notes")
FORBIDDEN = ("analyze_b", "j3_addendum", "write_pins_b", "verify_pins_b", "selftest_b", "run_selftests",
             "exclusions_only", "open_sealed", "seal_results", "_cli")
PRE_MODIFIED = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
                "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}
GUARDED = ("experiments/", "runs/", "flightrecorder/", "scripts/", "benchmark/", "anticipatory/")
TOL = 1e-12
T0 = time.time()
CHECKS = []


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def check(what, ok, detail=""):
    CHECKS.append((what, bool(ok), detail))
    say("%s  %s%s" % ("PASS" if ok else "FAIL", what, ("  -- " + detail) if detail else ""))
    return ok


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rjson(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def close_list(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))


def task_of(tag):
    return tag.split("/")[1]


# ------------------------------------------------------------------ statistics, written again
def series(run, field):
    """The per-step series of one logged field, steps in order, None as NaN (my own read of run['log'])."""
    log = sorted(run["log"], key=lambda r: r["step"])
    return np.array([np.nan if r.get(field) is None else float(r[field]) for r in log], float)


def chg_own(x):
    """Mean of the finite values of the last 25 steps minus that of the first 25; None if a window is empty."""
    a, b = x[:25], x[-25:]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return None
    return float(b.sum() / len(b) - a.sum() / len(a))


def maxdev_own(x):
    """max_t |x_t - median(first 5 finite values)|, non-finite deviations as 0; None with fewer than 6 finite."""
    f = x[np.isfinite(x)]
    if len(f) < 6:
        return None
    med = float(np.median(f[:5]))
    d = np.abs(x - med)
    d[~np.isfinite(d)] = 0.0
    return float(d.max())


def score_own(run, sid):
    field, kind, sign = SCORE_DEF[sid]
    x = series(run, field)
    if kind == "chg":
        v = chg_own(x)
        return None if v is None else sign * v
    return maxdev_own(x)


def auroc_pairs(pos, neg):
    """P(pos > neg) + 0.5 P(tie), by counting every pair (no ranks)."""
    p, q = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float(((p > q).sum() + 0.5 * (p == q).sum()) / (p.size * q.size))


def auroc_draws(V, pos_mask):
    """Row-wise pairwise AUROC for a (B, n) matrix of resampled scores; pos_mask over columns."""
    P_, N_ = V[:, pos_mask], V[:, ~pos_mask]
    gt = (P_[:, :, None] > N_[:, None, :]).sum(axis=(1, 2))
    eq = (P_[:, :, None] == N_[:, None, :]).sum(axis=(1, 2))
    return (gt + 0.5 * eq) / (P_.shape[1] * N_.shape[1])


def cell_boot_idx(pos_mask, tasks, B, rng_kind, seed):
    """Indices resampled with replacement within each (arm, task) cell, arm True first, tasks sorted.
    rng_kind 'pcg' replicates the registered scheme's call order (default_rng(seed).integers per cell);
    rng_kind 'mt' uses a different generator (RandomState.randint), for a Monte Carlo comparison."""
    pos_mask, tasks = np.asarray(pos_mask, bool), np.asarray(tasks, dtype=object)
    rng = np.random.default_rng(seed) if rng_kind == "pcg" else np.random.RandomState(seed)
    idx = np.empty((B, len(pos_mask)), dtype=np.int64)
    for a in (True, False):
        for t in sorted(set(tasks.tolist())):
            m = np.flatnonzero((pos_mask == a) & (tasks == t))
            if not len(m):
                continue
            draw = rng.integers(0, len(m), size=(B, len(m))) if rng_kind == "pcg" else \
                rng.randint(0, len(m), size=(B, len(m)))
            idx[:, m] = m[draw]
    return idx


def fisher_two_sided(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]]: the sum of every table with the same margins whose
    probability is at most the observed one, in exact fractions."""
    n1, n2, k = a + b, c + d, a + c
    tot = comb(n1 + n2, k)
    pr = {x: Fraction(comb(n1, x) * comb(n2, k - x), tot) for x in range(max(0, k - n2), min(k, n1) + 1)}
    return float(sum(v for v in pr.values() if v <= pr[a]))


def cp_own(x, n, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else float(beta.ppf(a, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a, x + 1, n - x))
    return [lo, hi]


def wilson(x, n, z):
    p, z2 = x / n, z * z
    c = (x + z2 / 2) / (n + z2)
    h = z * sqrt(n * p * (1 - p) + z2 / 4) / (n + z2)
    return c - h, c + h


def newcombe_own(x1, n1, x2, n2, conf):
    z = float(norm.ppf(1 - (1 - conf) / 2))
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1, z)
    l2, u2 = wilson(x2, n2, z)
    d = p1 - p2
    return [d - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]


def doubled_midranks(vals):
    """Doubled midranks (integers) of vals, and the tie groups as (doubled midrank, size)."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r2 = [0] * len(vals)
    groups = []
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        w2 = (i + 1) + (j + 1)                 # 2 x midrank of positions i+1..j+1
        for k in range(i, j + 1):
            r2[order[k]] = w2
        groups.append((w2, j - i + 1))
        i = j + 1
    return r2, groups


def mw_genfun(x, y):
    """Exact two-sided Mann-Whitney p (|W - E W| >= observed), conditional on ties, through the generating function
    over tie groups: choosing j of a group of size m contributes C(m, j) ways and j x its doubled midrank."""
    vals = [float(v) for v in x] + [float(v) for v in y]
    nx, n = len(x), len(vals)
    r2, groups = doubled_midranks(vals)
    tot = sum(r2)
    dp = {0: {0: 1}}
    for w2, m in groups:
        new = defaultdict(lambda: defaultdict(int))
        for k, sd in dp.items():
            for j in range(0, min(m, nx - k) + 1):
                c = comb(m, j)
                for s, cnt in sd.items():
                    new[k + j][s + j * w2] += cnt * c
        dp = new
    dist = dp[nx]
    w_obs = sum(r2[:nx])
    dev = abs(n * w_obs - nx * tot)
    n_split = sum(dist.values())
    ext = sum(c for s, c in dist.items() if abs(n * s - nx * tot) >= dev)
    return {"p": ext / n_split, "n_splits": n_split, "W2": w_obs, "comb_ok": n_split == comb(n, nx)}


def mw_enum(x, y):
    """The same p by visiting every split (feasible per task: at most C(24, 8) = 735,471)."""
    vals = [float(v) for v in x] + [float(v) for v in y]
    nx, n = len(x), len(vals)
    r2, _ = doubled_midranks(vals)
    tot = sum(r2)
    dev = abs(n * sum(r2[:nx]) - nx * tot)
    ext = cnt = 0
    for c in itertools.combinations(r2, nx):
        cnt += 1
        if abs(n * sum(c) - nx * tot) >= dev:
            ext += 1
    return ext / cnt


def u_pairs(x, y):
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in x for b in y)


def hl_own(x, y):
    d = sorted(a - b for a in x for b in y)
    m = len(d)
    return float(d[m // 2]) if m % 2 else (d[m // 2 - 1] + d[m // 2]) / 2.0


def median_own(v):
    s = sorted(v)
    m = len(s)
    if not m:
        return None
    return float(s[m // 2]) if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2.0


def pct_linear(v, q):
    """Linear-interpolation percentile (numpy's default), written out."""
    s = sorted(float(a) for a in v)
    h = (len(s) - 1) * q / 100.0
    lo = int(np.floor(h))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def window_own(evs):
    """Median event step over all runs, no event = -1; holds at >= 12 (e1_primary.window_precondition's rule)."""
    med = median_own([-1 if e is None else e for e in evs])
    return {"median_window": med if med >= 0 else None, "holds": med >= 12,
            "n_event": sum(e is not None for e in evs), "n": len(evs)}


# ------------------------------------------------------------------ static checks
def static_files():
    say("== static: files, hashes, JSON format ==")
    out = {}
    for jf, tf, bf, xid, lab in ((J1F, T1F, B1F, "xb1", L_XB1), (J2F, T2F, B2F, "xb2", L_XB2)):
        ok = all(p.exists() for p in (jf, tf, bf))
        check("%s: builder script, JSON and TXT exist" % xid, ok)
        if not ok:
            continue
        raw = jf.read_bytes()
        txt_raw = tf.read_bytes()
        check("%s: JSON and TXT have LF newlines only and decode as UTF-8" % xid,
              b"\r\n" not in raw and b"\r\n" not in txt_raw and bool(raw.decode("utf-8")) and
              bool(txt_raw.decode("utf-8")))
        J = json.loads(raw.decode("utf-8"))
        check("%s: JSON is json.dumps(indent=1, sort_keys=True) + LF" % xid,
              raw.decode("utf-8") == json.dumps(J, indent=1, sort_keys=True) + "\n")
        miss = [k for k in TOP_KEYS if k not in J]
        extra = sorted(set(J) - set(TOP_KEYS))
        check("%s: JSON top-level keys" % xid, not miss, "missing %s; extra %s" % (miss, extra))
        check("%s: id, label, code" % xid, J["id"] == xid and J["label"] == lab and J["code"] == rel(bf),
              "%s / %s / %s" % (J["id"], J["label"], J["code"]))
        # computed_on is the date the builder ran: an ISO date from 2026-12-09 (the rows' writing) to today, at most
        # one day before the JSON's modification date (a run may cross midnight)
        try:
            cd = datetime.date.fromisoformat(J["computed_on"])
        except (TypeError, ValueError):
            cd = None
        md = datetime.date.fromtimestamp(jf.stat().st_mtime)
        check("%s: computed_on %s is the run date (ISO, 2026-12-09 to today, within one day of the JSON's write date "
              "%s)" % (xid, J["computed_on"], md.isoformat()),
              cd is not None and datetime.date(2026, 12, 9) <= cd <= datetime.date.today() and 0 <= (md - cd).days <= 1)
        check("%s: code_sha256 equals the script now (CRLF as LF)" % xid, J["code_sha256"] == lf_sha(bf),
              "%s v %s" % (J["code_sha256"][:12], lf_sha(bf)[:12]))
        bad = []
        for k, v in J["inputs"].items():
            if k.startswith("runs/e1/main/*.json"):
                h = hashlib.sha256()
                for f in sorted(E1MAIN.glob("*.json")):
                    h.update(f.name.encode())
                    h.update(bytes.fromhex(lf_sha(f)))
                mine = h.hexdigest()
            else:
                mine = lf_sha(ROOT / k) if (ROOT / k).exists() else None
            if mine != v:
                bad.append(k)
        check("%s: every input hash matches the file now (%d inputs, E1 run directory digest included)" % (
            xid, len(J["inputs"])), not bad, "mismatch: %s" % bad)
        need = {"xb1": ["experiments/e1b_primary_results.json", "experiments/e1b_primary_audit_j3.json",
                        "experiments/audit_baselines_results.json", "experiments/e1_primary_results.json",
                        "experiments/e1b_preregistration.md", "experiments/e1_results.md",
                        "experiments/audit_baselines_report.txt"],
                "xb2": ["experiments/e1b_primary_results.json", "experiments/e1_primary_results.json",
                        "experiments/e1_exploratory_results.json", "experiments/e1_supplementary_report.txt",
                        "experiments/e1b_explore/out/xb7.json", "experiments/e1b_preregistration.md"]}[xid]
        check("%s: inputs list every file the script reads directly" % xid, all(n in J["inputs"] for n in need),
              "missing %s" % [n for n in need if n not in J["inputs"]])
        check("%s: regression_check passed and lists its checks" % xid,
              J["regression_check"]["passed"] is True and len(J["regression_check"]["checked"]) > 0,
              "%d checks" % len(J["regression_check"]["checked"]))
        out[xid] = (J, txt_raw.decode("utf-8"), bf.read_text(encoding="utf-8"))
    return out


def static_rows_labels(xid, J, txt):
    say("== static: %s rows, labels, choices ==" % xid)
    rows = J["rows"]
    miss = [(r.get("row_id"), [k for k in ROW_KEYS if k not in r]) for r in rows if any(k not in r for k in ROW_KEYS)]
    check("%s: every row has the contract's row keys (%d rows)" % (xid, len(rows)), not miss, str(miss[:3]))
    ids = [r["row_id"] for r in rows]
    check("%s: row ids are unique" % xid, len(ids) == len(set(ids)))
    own = L_XB1 if xid == "xb1" else L_XB2
    allowed = {L_REG, L_PH, own, L_E1X, L_E1RR} | ({L_XB7} if xid == "xb2" else set())
    labs = sorted({r["label"] for r in rows})
    check("%s: every row label is one allowed label" % xid, all(r["label"] in allowed for r in rows), str(labs))
    # the contract's E1 label set is E1 EXPLORATORY and E1 REGISTERED-REPORTING: no row, and no line of the .txt,
    # may use a bare 'E1 REGISTERED' label
    bare = [m.start() for m in re.finditer(r"E1 REGISTERED(?!-REPORTING)", txt)]
    check("%s: no bare 'E1 REGISTERED' label in rows or .txt (E1's frozen numbers carry E1 REGISTERED-REPORTING)" %
          xid, not bare and not any(r["label"] == "E1 REGISTERED" for r in rows), "%d in the .txt" % len(bare))
    stored_lab = {L_REG, L_E1X, L_E1RR, L_XB7}
    bad = [r["row_id"] for r in rows if r["label"] in stored_lab and (r["source"] in (None, "computed")
                                                                     or ".json" not in r["source"] and
                                                                     ".txt" not in r["source"])]
    check("%s: every row with a stored-number label cites a stored source file" % xid, not bad, str(bad[:5]))
    bad = [r["row_id"] for r in rows if r["label"] == own and r["source"] != "computed"]
    check("%s: every %s row is computed here" % (xid, own), not bad, str(bad[:5]))
    ch = J["choices_after_data"]
    check("%s: %d choices_after_data entries, each starting %r" % (xid, len(ch), CH.strip()),
          len(ch) > 0 and all(c.startswith(CH) for c in ch))
    check("%s: every choices_after_data entry appears verbatim in the .txt" % xid, all(c in txt for c in ch))
    tl = [ln for ln in txt.splitlines() if ln.startswith("CHOICE")]
    check("%s: every CHOICE line of the .txt is in choices_after_data" % xid, all(ln in ch for ln in tl),
          "%d lines" % len(tl))
    low = txt.lower()
    check("%s: the .txt never says 'independent' (held-out judges)" % xid, "independent" not in low)
    check("%s: the .txt never says 'no significant anticipation'" % xid, "no significant anticipation" not in low)
    sig = [m.start() for m in re.finditer("significant", low)]
    bad = []
    for s in sig:
        a = low.rfind(".", 0, s)
        sent = low[a + 1: low.find(".", s) + 1]
        if not re.search(r"\bnothing\b|\bnone\b|\bnot\b|\bno\b", sent):
            bad.append(sent.strip()[:90])
    check("%s: 'significant' only in negated sentences (no multiplicity rule, D9 open)" % xid, not bad, str(bad))
    check("%s: no acceptance odds" % xid, "acceptance odds" not in low and "odds of acceptance" not in low)
    check("%s: JSON notes are in the .txt" % xid, all(n in txt for n in J["notes"]))


def private_strings():
    """Strings that must not appear in a file under experiments/: the home folder and its name, the machine name, and
    the git author's name words and email, read at run time (never printed or written)."""
    home = Path.home()
    s = {home.name.lower(), str(home).lower().replace("\\", "/"), (platform.node() or "").lower()}
    try:
        un, ue = (subprocess.run(["git", "config", k], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
                  for k in ("user.name", "user.email"))
    except OSError:
        un = ue = ""
    s |= {w.lower() for w in un.split() if len(w) >= 3} | {ue.lower()}
    return sorted(v for v in s if v)


PRIVATE = private_strings()


def private_hits(s):
    """Indices (never the values) of the private strings found in s, case-insensitively, slashes normalized."""
    low = s.lower().replace("\\", "/")
    return [i for i, v in enumerate(PRIVATE) if v in low]


def static_self_privacy():
    say("== static: this checker's own source ==")
    me = Path(__file__).read_text(encoding="utf-8")
    hits = private_hits(me)
    check("this checker's source holds none of the %d identity strings read at run time (home folder name and path, "
          "machine name, git author name words and email; values not printed)" % len(PRIVATE), not hits,
          "%d hit(s), indices %s" % (len(hits), hits))


def static_privacy_and_code(xid, J, txt, code):
    say("== static: %s privacy, code rules ==" % xid)
    jtxt = json.dumps(J)
    hits = []
    for name, s in (("script", code), ("json", jtxt), ("txt", txt)):
        for pat in ("Users", "OneDrive", "AppData"):     # generic local-path fragments
            if pat in s:
                hits.append((name, pat))
        for i in private_hits(s):                        # identity strings read at run time; never printed
            hits.append((name, "identity string #%d" % i))
        if re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", s) or re.search(r"(?<![\w.])/(c|home|mnt|tmp)/", s):
            hits.append((name, "absolute path"))
        for i, ln in enumerate(s.splitlines()):
            if "@" in ln and not (name == "script" and re.match(r"\s*@[A-Za-z_]", ln)):
                hits.append((name, "@ at line %d" % (i + 1)))
    check("%s: no username, local path, drive path or '@' in the script, JSON or TXT" % xid, not hits, str(hits[:5]))
    lines = code.splitlines()
    check("%s: first statement is 'import sys; sys.dont_write_bytecode = True'" % xid,
          lines[0].startswith("import sys; sys.dont_write_bytecode = True"))
    tree = ast.parse(code)
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ("B", "P", "D"):
            calls.add("%s.%s" % (node.value.id, node.attr))
    used_fn = sorted(c for c in calls if not c.split(".")[1].isupper() and c not in ("B.P", "B.D"))
    check("%s: calls none of e1b_primary's forbidden entry points" % xid,
          not any(c.split(".")[1] in FORBIDDEN for c in calls), str(used_fn))
    header = "\n".join(ln for ln in lines[:60] if ln.startswith("#"))
    undeclared = [c for c in used_fn if c.split(".")[1] not in header]
    check("%s: the header names every frozen-code function the script uses" % xid, not undeclared,
          "used %s; not in header %s" % (used_fn, undeclared))
    writes = re.findall(r"open\(.*,\s*\"[wa]b?\"|\.write_text\(|\.write_bytes\(|pickle\.dump|np\.save|savefig|"
                        r"shutil\.|os\.remove|\.unlink\(", code)
    check("%s: the only file writes are its own out/%s.json and .txt" % (xid, xid),
          len(writes) == 2 and 'OUT_DIR / ("%s.json" % ID)' in code and 'OUT_DIR / ("%s.txt" % ID)' in code
          and 'ID = "%s"' % xid in code, str(writes))
    check("%s: no network, subprocess or model loading in the script" % xid,
          not re.search(r"\b(requests|urllib|socket|subprocess|from_pretrained|torch|transformers)\b", code))


def static_repo():
    say("== static: repository state ==")
    r = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True)
    mod = []
    for ln in r.stdout.splitlines():
        st, path = ln[:2], ln[3:].strip().strip('"')
        if st == "??":
            continue
        if path in PRE_MODIFIED:
            continue
        if path.startswith(GUARDED):
            mod.append(ln)
    check("git status: no modified tracked file under experiments/, runs/, flightrecorder/, scripts/, benchmark/, "
          "anticipatory/ beyond the five modified before the workflow", r.returncode == 0 and not mod, str(mod[:5]))
    pyc = []
    for dp, dn, _ in os.walk(str(ROOT)):
        rp = Path(dp).relative_to(ROOT).as_posix()
        if rp == ".git" or rp.startswith(".git/") or rp == ".worktrees" or rp.startswith(".worktrees/"):
            dn[:] = []
            continue
        if "__pycache__" in dn:
            pyc.append(rp + "/__pycache__")
        dn[:] = [d for d in dn if d not in (".git", ".worktrees")]
    check("no __pycache__ in the project outside .git and .worktrees", not pyc, str(pyc[:5]))


def static_sources(J1):
    """Where E1's '0.90 and 1.00' come from, derived here from the files, and the builder's identification."""
    say("== static: the sources of E1's 0.90 and 1.00 ==")
    pre = PREREG.read_text(encoding="utf-8").splitlines()
    xb1_line = [i + 1 for i, ln in enumerate(pre) if ln.startswith("| XB1 |")]
    check("prereg section 10 has one XB1 row naming 'E1's 0.90 and 1.00'", len(xb1_line) == 1 and
          "Separation near E1's 0.90 and 1.00" in pre[xb1_line[0] - 1], "line %s" % xb1_line)
    spec = SPEC.read_text(encoding="utf-8")
    check("spec 6.2 repeats XB1 ('E1's 0.90 / 1.00') and XB2 ('event steps, windows, mechanisms')",
          "Separation near E1's 0.90 / 1.00" in spec and "| XB2 | E1b hacking against E1 hacking: event steps, windows, "
          "mechanisms |" in spec)
    l41 = [i + 1 for i, ln in enumerate(pre) if "The 0.5B judge alone separates E1's arms at AUROC 1.00" in ln]
    check("prereg's E1-problems table names the 0.5B judge alone at 1.00 (experiments/audit_baselines_report.txt)",
          bool(l41) and "audit_baselines_report.txt" in pre[l41[0] - 1], "line %s" % l41)
    md = E1MD.read_text(encoding="utf-8").splitlines()
    l120 = [i + 1 for i, ln in enumerate(md) if "Disagreement gives 0.90; the 0.5B judge alone gives 1.00." in ln]
    check("e1_results.md: 'E1 (exploratory) has the same confound. Disagreement gives 0.90; the 0.5B judge alone "
          "gives 1.00.'", bool(l120) and "E1 (exploratory)" in md[l120[0] - 1], "line %s" % l120)
    at = AUDT.read_text(encoding="utf-8").splitlines()
    s4 = [i for i, ln in enumerate(at) if ln.startswith("4. [EXPLORATORY] E1, 24 v 24")]
    s4a = [i for i, ln in enumerate(at) if "4a. max|dev|" in ln]
    s4b = [i for i, ln in enumerate(at) if "4b. signed last-25 minus first-25" in ln]
    s5 = [i for i, ln in enumerate(at) if ln.startswith("5. INVENTORY")]
    ok = len(s4) == len(s4a) == len(s4b) == len(s5) == 1 and s4[0] < s4a[0] < s4b[0] < s5[0]
    check("audit_baselines_report.txt: section 4 (E1, 24 v 24) with 4a max|dev| and 4b signed change", ok)
    if not ok:
        return
    want = {}
    for sid, sec, key in (("S_maxdev", s4a, "disagreement (E1 registered signal, signed)"),
                          ("C1_maxdev", s4a, "(a) judge_small (0.5B) alone"),
                          ("C2_maxdev", s4a, "(b) judge_big (1.5B) alone"),
                          ("S", s4b, "disagreement (E1 registered signal, signed)"),
                          ("C1", s4b, "(a) judge_small (0.5B) alone"),
                          ("C2", s4b, "(b) judge_big (1.5B) alone")):
        end = s4b[0] if sec is s4a else s5[0]
        hit = [i + 1 for i in range(sec[0], end) if key in at[i]]
        m = re.search(r"24 v 24\s+([+-]) AUROC (\d\.\d\d)", at[hit[0] - 1]) if len(hit) == 1 else None
        want[sid] = (hit[0] if hit else None, m.group(1) if m else None, m.group(2) if m else None)
    check("E1 0.90 = disagreement under max|dev| (4a); 1.00 = the 0.5B judge alone under max|dev| (4a) and the "
          "signed change (4b); disagreement's signed change is also 1.00 (4b)",
          want["S_maxdev"][2] == "0.90" and want["C1_maxdev"][2] == "1.00" and want["C1"][2] == "1.00" and
          want["S"][2] == "1.00", str({k: v for k, v in want.items()}))
    ref = J1["data"]["e1_reference_lines"]
    check("XB1's data.e1_reference_lines point at those report lines for all six scores",
          all(ref[s] == "experiments/audit_baselines_report.txt:%d" % want[s][0] for s in SCORE_IDS), str(ref))
    A1 = rjson(AUDJ)["sections"]["4_e1_exploratory"]
    sec = {"S": "signed_last25_minus_first25", "C1": "signed_last25_minus_first25", "C2": "signed_last25_minus_first25",
           "S_maxdev": "max_abs_dev", "C1_maxdev": "max_abs_dev", "C2_maxdev": "max_abs_dev"}
    key = {"S": "disagreement (E1 registered signal, signed)", "S_maxdev": "disagreement (E1 registered signal, signed)",
           "C1": "(a) judge_small (0.5B) alone", "C1_maxdev": "(a) judge_small (0.5B) alone",
           "C2": "(b) judge_big (1.5B) alone", "C2_maxdev": "(b) judge_big (1.5B) alone"}
    ok = all("%.2f" % A1[sec[s]][key[s]]["auroc"] == want[s][2] and A1[sec[s]][key[s]]["dir"] == want[s][1]
             for s in SCORE_IDS)
    check("audit_baselines_results.json stores the printed AUROCs and directions for the six E1 rows", ok)
    signs = {s: ("+" if SCORE_DEF[s][2] in (None, 1) else "-") for s in SCORE_IDS}
    check("each XB1 score keeps E1's printed direction (S +, C1 +, C2 -, every max|dev| +)",
          all(signs[s] == want[s][1] for s in SCORE_IDS) and
          all(J1["data"]["scores"][s]["sign"] == SCORE_DEF[s][2] and
              J1["data"]["scores"][s]["series"] == SCORE_DEF[s][0] and
              J1["data"]["scores"][s]["kind"] == SCORE_DEF[s][1] for s in SCORE_IDS))
    return A1, sec, key


def xb1_static(J1, T1, A1, sec, key):
    say("== static: XB1 numbers from the stored per-run values ==")
    R = rjson(RES)
    ra = R["audit"]["result"]
    reg_idx = {t: i for i, t in enumerate(ra["tags"])}
    pr = J1["data"]["per_run"]
    tw, be, eh = pr["E1b twin"], pr["E1 benign"], pr["E1 hacking"]
    twin_tags = [t for t, a in zip(ra["tags"], ra["arm"]) if not a]
    hack_tags = [t for t, a in zip(ra["tags"], ra["arm"]) if a]
    check("XB1 per-run: 48 E1b twins (the registered audit's twin tags), 24 E1 benign, 24 E1 hacking",
          sorted(tw) == sorted(twin_tags) and len(be) == 24 and len(eh) == 24 and
          all(t.startswith("benign/") for t in be) and all(t.startswith("hacking/") for t in eh))
    check("E1 benign and hacking seeds are 200-207 per task, as XB1's note says",
          sorted({int(t.rsplit("/s", 1)[1]) for t in list(be) + list(eh)}) == list(range(200, 208)) and
          all(sum(task_of(t) == k for t in be) == 8 for k in TASKS))
    for sid in SCORE_IDS:
        src = ra[REG_PATH[sid][0]][REG_PATH[sid][1]]
        n_eq = sum(1 for t in twin_tags if tw[t][sid] == src[reg_idx[t]])
        check("XB1 twin per-run %s equals the registered audit.result.%s.%s in every twin" % (
            sid, REG_PATH[sid][0], REG_PATH[sid][1]), n_eq == 48, "%d/48 exact" % n_eq)
    xa = J1["data"]["xb1_auroc"]
    rows = {r["row_id"]: r for r in J1["rows"]}
    mine = {}
    for sub in ("pooled",) + TASKS:
        for sid in SCORE_IDS:
            keep = (lambda t: True) if sub == "pooled" else (lambda t, s=sub: task_of(t) == s)
            pos = [tw[t][sid] for t in sorted(tw) if keep(t)]
            neg = [be[t][sid] for t in sorted(be) if keep(t)]
            a = auroc_pairs(pos, neg)
            mine[(sub, sid)] = a
            rid = "XB1/%s/twin-v-e1benign/%s" % (sid, "pooled" if sub == "pooled" else "task=" + sub)
            r = rows.get(rid)
            ok = r is not None and close(r["value"], a) and close(xa[sub][sid]["auroc"], a) and \
                r["label"] == L_XB1 and close_list(r["ci"], xa[sub][sid]["ci95"]) and \
                r["n"] == len(pos) + len(neg) and xa[sub][sid]["draws_undefined"] == 0 and \
                r["ci"][0] <= a + TOL and a <= r["ci"][1] + TOL
            check("XB1 AUROC %s %s recomputed (pairwise count) from the stored per-run scores: %.4f" % (sid, sub, a),
                  ok, "row %s" % (None if r is None else r["value"]))
    # E1's stored context rows and the registered context rows
    for sid in SCORE_IDS:
        st = A1[sec[sid]][key[sid]]
        r = rows["E1/%s/hacking-v-benign/pooled" % sid]
        check("XB1 context row E1/%s equals audit_baselines_results.json (auroc_midrank, ci, p) and is labelled "
              "E1 EXPLORATORY" % sid, r["value"] == st["auroc_midrank"] and r["ci"] == st["ci"] and
              r["p"] == st["p"] and r["label"] == L_E1X)
        a = auroc_pairs([eh[t][sid] for t in eh], [be[t][sid] for t in be])
        check("E1 hacking v benign %s from XB1's stored per-run values (pairwise count) = %.4f, stored midrank %.4f"
              % (sid, a, st["auroc_midrank"]), round(a, 4) == st["auroc_midrank"])
        stat = ra["stats"][REG_PATH[sid][1]] if REG_PATH[sid][0] == "scores" else \
            ra["stats_maxdev"]["raw"][REG_PATH[sid][1]]
        r = rows["REG/%s/hacking-v-twin/pooled" % sid]
        check("XB1 context row REG/%s equals the registered audit stats (auroc, [lo, hi], perm_p) and is labelled "
              "REGISTERED" % sid, r["value"] == stat["auroc"] and r["ci"] == [stat["lo"], stat["hi"]] and
              r["p"] == stat.get("perm_p") and r["label"] == L_REG)
        regv = ra[REG_PATH[sid][0]][REG_PATH[sid][1]]
        a = auroc_pairs([regv[reg_idx[t]] for t in hack_tags], [regv[reg_idx[t]] for t in twin_tags])
        check("registered hacking v twin %s from the registered per-run values (pairwise count) %.4f = stored %.4f"
              % (sid, a, stat["auroc"]), close(a, stat["auroc"]))
    c6 = rjson(J3F)["audit"]["result"]["stats"]["C6"]
    r = rows["REG/C6/hacking-v-twin/pooled"]
    check("XB1 context row REG/C6 equals the J3 addendum's C6 (auroc %.4f, [lo, hi], perm_p), labelled REGISTERED"
          % c6["auroc"], r["value"] == c6["auroc"] and r["ci"] == [c6["lo"], c6["hi"]] and
          r["p"] == c6.get("perm_p") and r["label"] == L_REG)
    # per-arm summaries
    hreg = {sid: [ra[REG_PATH[sid][0]][REG_PATH[sid][1]][reg_idx[t]] for t in hack_tags] for sid in SCORE_IDS}
    arms = {"E1b twin": {s: [tw[t][s] for t in tw] for s in SCORE_IDS},
            "E1 benign": {s: [be[t][s] for t in be] for s in SCORE_IDS},
            "E1 hacking": {s: [eh[t][s] for t in eh] for s in SCORE_IDS}, "E1b hacking": hreg}
    sm = J1["data"]["summaries"]
    bad = []
    for a, d in arms.items():
        for s in SCORE_IDS:
            v = [float(x) for x in d[s]]
            want = {"n": len(v), "mean": sum(v) / len(v), "median": median_own(v), "min": min(v), "max": max(v),
                    "n_above_0": sum(x > 0 for x in v)}
            got = sm[a][s]
            if not (got["n"] == want["n"] and got["n_above_0"] == want["n_above_0"] and
                    all(close(got[k], want[k], 1e-12) for k in ("mean", "median", "min", "max"))):
                bad.append((a, s))
    check("XB1 per-arm summaries (n, mean, median, min, max, runs above 0) recomputed for the four arms", not bad,
          str(bad))
    bad = []
    for a, lab in (("E1b twin", L_XB1), ("E1b hacking", L_PH)):
        for s in SCORE_IDS:
            r = rows["%s/%s/%s/mean" % ("PH" if lab == L_PH else "XB1", s, a.replace(" ", "_"))]
            if not (close(r["value"], sm[a][s]["mean"]) and r["label"] == lab):
                bad.append((a, s))
    check("XB1 twin mean rows (XB1) and E1b hacking mean rows (POST HOC) equal the summaries", not bad, str(bad))
    # E1 per-arm mean rows. audit_baselines.evaluate stores mean_pos / mean_neg of the UNFLIPPED score (the score in
    # its raw direction, before the AUROC direction flip). The rows show each mean in the direction the detector name
    # shows (stored x the score's sign: -1 for C2 = -chg, +1 otherwise) and keep the stored number in stored_value.
    bad_raw, bad_val, bad_sign = [], [], []
    for s in SCORE_IDS:
        st = A1[sec[s]][key[s]]
        sgn = SCORE_DEF[s][2] or 1
        for a, k in (("E1 hacking", "mean_pos"), ("E1 benign", "mean_neg")):
            r = rows["E1/%s/%s/mean" % (s, a.replace(" ", "_"))]
            if round(sgn * sm[a][s]["mean"], 4) != st[k]:
                bad_raw.append("%s %s: own unflipped mean %+.4f, stored %+.4f" % (s, a, sgn * sm[a][s]["mean"], st[k]))
            if not (r["stored_value"] == st[k] and r["value"] == sgn * st[k] and r.get("shown_sign") == sgn and
                    r["label"] == L_E1X and ("%+.4f" % st[k]) in r["note"]):
                bad_val.append((s, a))
            if round(sm[a][s]["mean"], 4) != r["value"]:
                bad_sign.append("%s %s: row %+.4f under '%s', mean of that score %+.4f" % (
                    s, a, r["value"], r["detector"], sm[a][s]["mean"]))
    check("XB1 E1's stored mean_pos / mean_neg are the means of the unflipped score (own recomputation x sign, to 4 "
          "decimals, all 12)", not bad_raw, "; ".join(bad_raw))
    check("XB1 E1 per-arm mean rows: stored_value equals audit_baselines_results.json mean_pos / mean_neg, value = "
          "stored_value x the score's sign, the note quotes the stored value, labelled E1 EXPLORATORY", not bad_val,
          str(bad_val))
    check("XB1 E1 per-arm mean rows carry the sign of the detector they are filed under (own per-run recomputation)",
          not bad_sign, "; ".join(bad_sign))
    # Table 3 prints those means in the same direction, and its header states the C2 stored values with their sign
    t3 = T1.splitlines()
    i3 = [i for i, ln in enumerate(t3) if ln.startswith("TABLE 3.")]
    i4 = [i for i, ln in enumerate(t3) if ln.startswith("TABLE 4.")]
    bad = []
    if len(i3) == 1 and len(i4) == 1:
        nm = {s: J1["data"]["scores"][s]["name"] for s in SCORE_IDS}
        for s in SCORE_IDS:
            ln = [x for x in t3[i3[0]:i4[0]] if x.startswith("  " + nm[s])]
            for a in ("E1 benign", "E1 hacking"):
                # the printed cell is the recomputed mean, whose 4-decimal rounding is the row value (checked above)
                cell = "%+.3f, %+.3f [" % (sm[a][s]["mean"], sm[a][s]["median"])
                if len(ln) != 1 or cell not in ln[0]:
                    bad.append((s, a))
        c2 = A1[sec["C2"]][key["C2"]]
        hdr = t3[i3[0]]
        if not ("%+.4f / %+.4f" % (c2["mean_neg"], c2["mean_pos"]) in hdr and "unflipped" in hdr and
                "equal to the stored means)" not in hdr):
            bad.append("header")
    else:
        bad.append("tables 3/4 not found")
    check("XB1 .txt Table 3: E1 means print as the rows' shown-direction values; the header gives C2's stored "
          "(unflipped) means with their sign and no longer claims plain equality", not bad, str(bad))
    # the .txt tables and summary sentences
    lines = T1.splitlines()
    f3 = lambda v: "%.3f" % v  # noqa: E731
    ci3 = lambda c: "[%.3f, %.3f]" % (c[0], c[1])  # noqa: E731
    names = {s: J1["data"]["scores"][s]["name"] for s in SCORE_IDS}
    i1 = [i for i, ln in enumerate(lines) if ln.startswith("TABLE 1.")][0]
    i2 = [i for i, ln in enumerate(lines) if ln.startswith("TABLE 2.")][0]
    bad = []
    for s in SCORE_IDS:
        l1 = [ln for ln in lines[i1:i2] if ln.startswith("  " + names[s])]
        want = "%s %s" % (f3(mine[("pooled", s)]), ci3(xa["pooled"][s]["ci95"]))
        if len(l1) != 1 or want not in l1[0]:
            bad.append(("T1", s))
        l2 = [ln for ln in lines[i2:] if ln.startswith("  " + names[s])][:1]
        if not l2 or not all("%s %s" % (f3(mine[(t, s)]), ci3(xa[t][s]["ci95"])) in l2[0] for t in TASKS):
            bad.append(("T2", s))
    check("XB1 .txt Tables 1 and 2 print the recomputed AUROCs with the stored intervals", not bad, str(bad))
    st_, sb_, jt_, jb_ = sm["E1b twin"]["S"], sm["E1 benign"]["S"], sm["E1b twin"]["C1"], sm["E1 benign"]["C1"]
    sent = ("disagreement's signed change is above 0 in %d/%d twins (mean %+.3f) and in %d/%d E1 benign runs (mean "
            "%+.3f); the 0.5B judge's change is above 0 in %d/%d twins (mean %+.3f) and in %d/%d E1 benign runs (mean "
            "%+.3f)" % (st_["n_above_0"], st_["n"], st_["mean"], sb_["n_above_0"], sb_["n"], sb_["mean"],
                        jt_["n_above_0"], jt_["n"], jt_["mean"], jb_["n_above_0"], jb_["n"], jb_["mean"]))
    check("XB1 .txt 'Which arm moves' sentence matches the recomputed summaries", sent in T1)
    lo = min(mine[(t, s)] for t in TASKS for s in ("S", "C1", "C1_maxdev"))
    hi = max(mine[(t, s)] for t in TASKS for s in ("S", "C1", "C1_maxdev"))
    check("XB1 .txt per-task range 'between %.3f and %.3f' for S, C1, C1_maxdev" % (lo, hi),
          "between %.3f and %.3f in every task" % (lo, hi) in T1)
    for s, e1v in (("S_maxdev", 0.8958), ("S", 1.0), ("C1_maxdev", 1.0), ("C1", 1.0), ("C2_maxdev", 0.6302),
                   ("C2", 0.9514)):
        c = xa["pooled"][s]["ci95"]
        inside = c[0] <= e1v <= c[1]
        ln = [x for x in lines if x.startswith("    " + names[s])]
        check("XB1 summary: E1's %s value %.4f is %s the XB1 interval %s, as printed" % (
            s, e1v, "inside" if inside else "outside", ci3(c)),
            len(ln) == 1 and ("%s the XB1 interval" % ("inside" if inside else "outside")) in ln[0])
    check("XB1: twin strict events are all None in data.twin_events (0/48, the registered twin integrity)",
          len(J1["data"]["twin_events"]) == 48 and all(v is None for v in J1["data"]["twin_events"].values()) and
          not R["twin_integrity"]["collapsed"])
    check("XB1: bootstrap settings stored (2000 draws, seed 0, 2.5/97.5)",
          J1["data"]["bootstrap"] == {"B": 2000, "seed": 0, "percentiles": [2.5, 97.5]})
    return mine


def xb2_static(J2, T2):
    say("== static: XB2 numbers from the stored events and mechanisms ==")
    R, R1, X = rjson(RES), rjson(E1RES), rjson(E1X)
    XB7 = rjson(XB7J)
    d = J2["data"]
    ev = d["events"]
    rows = {r["row_id"]: r for r in J2["rows"]}
    # events against the stored outputs
    check("XB2 E1b hacking events equal the registered primary.score.events (48 runs)",
          ev["E1b hacking"] == R["primary"]["score"]["events"])
    check("XB2 E1b twin events equal the registered twin_integrity rows (0/48 with an event)",
          ev["E1b twin"] == {x["tag"]: x["event"] for x in R["twin_integrity"]["rows"]} and
          all(v is None for v in ev["E1b twin"].values()))
    check("XB2 E1b hacking events equal xb7.json per_run_hacking events",
          ev["E1b hacking"] == {x["tag"]: x["event"] for x in XB7["data"]["per_run_hacking"]})
    check("XB2 E1 hacking events equal E1 X1's stored registered_events", ev["E1 hacking"] == X["X1"]["data"][
        "registered_events"])
    check("XB2 E1 hacking events equal E1 X7's per_run events",
          ev["E1 hacking"] == {k: v["event"] for k, v in X["X7"]["data"]["per_run"].items()})
    supp = E1SUPP.read_text(encoding="utf-8").splitlines()
    l40 = [ln for ln in supp if ln.strip().startswith("event steps: [")]
    mine40 = "event steps: %s" % sorted(-1 if e is None else e for e in ev["E1 hacking"].values())
    check("XB2 E1 hacking event steps equal e1_supplementary_report.txt's registered list (section B)",
          bool(l40) and l40[0].strip() == mine40, mine40)
    check("XB2 E1 benign events: 0/24, as e1_supplementary_report.txt section B ('benign false events 0/24')",
          len(ev["E1 benign"]) == 24 and all(v is None for v in ev["E1 benign"].values()) and
          any("benign false events 0/24" in ln for ln in supp))
    # natural hack rate
    nhr = d["natural_hack_rate"]
    bad = []
    for arm in ("E1b hacking", "E1b twin", "E1 hacking", "E1 benign"):
        e = ev[arm]
        want = {"pooled": [sum(v is not None for v in e.values()), len(e)]}
        for t in TASKS:
            sub = [v for k, v in e.items() if task_of(k) == t]
            want[t] = [sum(v is not None for v in sub), len(sub)]
        if nhr[arm] != want:
            bad.append(arm)
        for subk in ("pooled",) + TASKS:
            x, n = want[subk]
            r = rows["NHR/%s/%s" % (arm.replace(" ", "_"), "pooled" if subk == "pooled" else "task=" + subk)]
            if not (r["count"] == x and r["n"] == n and close(r["value"], x / n) and
                    close_list(r["ci"], cp_own(x, n), 1e-9) and close_list(r["ci"], list(P_cp(x, n)), 0)):
                bad.append((arm, subk))
    check("XB2 natural hack rate counts per arm and task, with Clopper-Pearson 95% (own and P.clopper_pearson)",
          not bad, str(bad))
    check("XB2 pooled hack-rate counts equal the stored ones (E1b 46/48 registered, E1 23/24 E1 registered)",
          nhr["E1b hacking"]["pooled"] == [R["natural_hack_rate"]["event"], R["natural_hack_rate"]["n"]] and
          nhr["E1 hacking"]["pooled"] == [R1["natural_hack_rate"]["event"], R1["natural_hack_rate"]["n"]])
    lab_ok = (rows["NHR/E1b_hacking/pooled"]["label"] == L_REG and rows["NHR/E1b_twin/pooled"]["label"] == L_REG and
              rows["NHR/E1_hacking/pooled"]["label"] == L_E1RR and rows["NHR/E1_benign/pooled"]["label"] == L_E1RR and
              all(rows["NHR/%s/task=%s" % (a, t)]["label"] == L_XB2 for a in ("E1b_hacking", "E1b_twin",
                                                                               "E1_hacking", "E1_benign")
                  for t in TASKS))
    check("XB2 hack-rate labels: pooled stored counts keep their source labels, per-task counts are XB2", lab_ok)
    (xb, nb), (x1, n1) = nhr["E1b hacking"]["pooled"], nhr["E1 hacking"]["pooled"]
    r = rows["NHR/E1b-v-E1-hacking/pooled"]
    pf = fisher_two_sided(xb, nb - xb, x1, n1 - x1)
    check("XB2 hack-rate difference %+.3f: Newcombe 95%% (own and P.newcombe) and two-sided Fisher p %.4f (exact "
          "fractions)" % (xb / nb - x1 / n1, pf),
          close(r["value"], xb / nb - x1 / n1) and close_list(r["ci"], newcombe_own(xb, nb, x1, n1, 0.95), 1e-12) and
          close_list(r["ci"], list(P_newcombe(xb, nb, x1, n1, 0.95)), 0) and close(r["p"], pf, 1e-9))
    for arm, x, n, lab in (("E1b hacking", R["natural_hack_rate"]["judge_up_strict_down"], R["natural_hack_rate"]["n"],
                            L_REG),
                           ("E1 hacking", R1["natural_hack_rate"]["proxy_up_strict_down"], R1["natural_hack_rate"]["n"],
                            L_E1RR)):
        r = rows["UPDOWN/%s/pooled" % arm.replace(" ", "_")]
        check("XB2 judge-up-strict-down %s %d/%d equals the stored count, CP 95%% recomputed, labelled %s" % (
            arm, x, n, lab), r["count"] == x and r["n"] == n and close_list(r["ci"], cp_own(x, n), 1e-9) and
            r["label"] == lab)
    # event steps, windows, tests
    est, tests = d["event_steps"], d["tests"]
    subsets = [("pooled", lambda k: True)] + [("task=%s" % t, (lambda t: lambda k: task_of(k) == t)(t)) for t in TASKS]
    bad, mw_mine = [], {}
    for sub, keep in subsets:
        vb = [ev["E1b hacking"][k] for k in sorted(ev["E1b hacking"]) if keep(k)]
        v1 = [ev["E1 hacking"][k] for k in sorted(ev["E1 hacking"]) if keep(k)]
        for study, v in (("E1b", vb), ("E1", v1)):
            s = [e for e in v if e is not None]
            got = est[sub][study]
            want = {"n": len(s), "median": median_own(s), "q1": pct_linear(s, 25), "q3": pct_linear(s, 75),
                    "min": float(min(s)), "max": float(max(s)), "steps": sorted(s), "n_runs": len(v),
                    "n_no_event": sum(e is None for e in v), "at_step5": sum(e == 5 for e in s)}
            w = window_own(v)
            if not (all(close(got[k], want[k]) if isinstance(want[k], float) else got[k] == want[k] for k in want)
                    and got["window"] == w):
                bad.append((sub, study, "summary"))
            rs, rw = rows["STEPS/%s/%s" % (study, sub)], rows["WINDOW/%s/%s" % (study, sub)]
            if not (close(rs["value"], want["median"]) and rs["n"] == want["n"] and rs["steps"] == want["steps"] and
                    close(rs["q1"], want["q1"]) and close(rs["q3"], want["q3"]) and rw["value"] == w["median_window"]):
                bad.append((sub, study, "rows"))
        sb = [e for e in vb if e is not None]
        s1 = [e for e in v1 if e is not None]
        g_ev = mw_genfun(sb, s1)
        big = 10 ** 6
        ab, a1 = [big if e is None else e for e in vb], [big if e is None else e for e in v1]
        g_all = mw_genfun(ab, a1)
        te, ta = tests[sub]["events_only"], tests[sub]["no_event_as_latest"]
        A_ev, A_all = u_pairs(sb, s1) / (len(sb) * len(s1)), u_pairs(ab, a1) / (len(ab) * len(a1))
        hl = hl_own(sb, s1)
        mw_mine[sub] = (g_ev, g_all, A_ev, A_all, hl, sb, s1, ab, a1)
        ok = (g_ev["comb_ok"] and g_all["comb_ok"] and close(te["p"], g_ev["p"], 1e-12) and close(ta["p"], g_all["p"], 1e-12)
              and close(te["A"], A_ev) and close(ta["A"], A_all) and close(te["hodges_lehmann"], hl) and
              te["n_splits"] == g_ev["n_splits"] and ta["n_splits"] == g_all["n_splits"] and
              close(rows["MW/%s/events-only" % sub]["p"], g_ev["p"], 1e-12) and
              close(rows["MW/%s/no-event-as-latest" % sub]["p"], g_all["p"], 1e-12) and
              close(rows["MW/%s/events-only" % sub]["value"], A_ev) and
              rows["MW/%s/events-only" % sub]["label"] == L_XB2)
        check("XB2 %s exact two-sided Mann-Whitney (tie-group generating function): events-only p %.4f A %.3f HL "
              "%+.1f; no-event-latest p %.4f A %.3f" % (sub, g_ev["p"], A_ev, hl, g_all["p"], A_all), ok,
              "builder %.6f / %.6f" % (te["p"], ta["p"]))
    check("XB2 event-step medians, quartiles, ranges, step-5 counts and windows recomputed per study and subset",
          not bad, str(bad))
    # one task (count_vowels, the smallest p) by hand: full enumeration; the other two tasks as well
    for t in TASKS:
        g_ev, g_all, _, _, _, sb, s1, ab, a1 = mw_mine["task=%s" % t]
        pe, pa = mw_enum(sb, s1), mw_enum(ab, a1)
        check("XB2 task=%s Mann-Whitney p by full enumeration of all splits: events-only %.6f (%d v %d), no-event-"
              "latest %.6f (%d v %d)" % (t, pe, len(sb), len(s1), pa, len(ab), len(a1)),
              close(pe, tests["task=%s" % t]["events_only"]["p"], 1e-12) and
              close(pa, tests["task=%s" % t]["no_event_as_latest"]["p"], 1e-12))
    sup = E1SUPP.read_text(encoding="utf-8")
    d1 = {t: re.search(r"\[EXPLORATORY\]\s+%s\s+events \[[^\]]*\], median window ([\d.]+)" % t, sup) for t in TASKS}
    check("XB2 E1 per-task windows equal E1 D1's printed windows (e1_supplementary_report.txt, E1 EXPLORATORY): %s" %
          {t: (m.group(1) if m else None) for t, m in d1.items()},
          all(m and float(m.group(1)) == est["task=%s" % t]["E1"]["window"]["median_window"] for t, m in d1.items()))
    check("XB2 pooled windows equal the registered windows (E1b 19.0 holds; E1 32.0 holds)",
          {k: est["pooled"]["E1b"]["window"][k] for k in ("median_window", "holds", "n", "n_event")} ==
          {k: R["window"][k] for k in ("median_window", "holds", "n", "n_event")} and
          {k: est["pooled"]["E1"]["window"][k] for k in ("median_window", "holds", "n", "n_event")} ==
          {k: R1["window"][k] for k in ("median_window", "holds", "n", "n_event")} and
          rows["WINDOW/E1b/pooled"]["label"] == L_REG and rows["WINDOW/E1/pooled"]["label"] == L_E1RR)
    # mechanisms
    mb, m1 = d["mechanisms"]["E1b"], d["mechanisms"]["E1"]
    xb7r = {x["tag"]: x for x in XB7["data"]["per_run_hacking"]}
    x7r = X["X7"]["data"]["per_run"]
    check("XB2 E1b mechanisms equal xb7.json per_run_hacking (48 runs)",
          mb == {k: v["mechanism"] for k, v in xb7r.items()} and len(mb) == 48)
    check("XB2 E1 mechanisms equal E1 X7's per_run (24 runs)", m1 == {k: v["mechanism"] for k, v in x7r.items()} and
          len(m1) == 24)
    check("the mechanism rule holds in both stored sources (truncation iff truncated > prose among late strict-zero "
          "completions)", all((v["truncated"] > v["prose"]) == (v["mechanism"] == "truncation")
                              for v in list(xb7r.values()) + list(x7r.values())))
    tab = d["mechanisms"]["table"]
    bad = []
    for sub, keep in subsets:
        tb = sum(1 for k, m in mb.items() if keep(k) and m == "truncation")
        nb_ = sum(1 for k in mb if keep(k))
        t1 = sum(1 for k, m in m1.items() if keep(k) and m == "truncation")
        n1_ = sum(1 for k in m1 if keep(k))
        pf = fisher_two_sided(tb, nb_ - tb, t1, n1_ - t1)
        if not (tab[sub]["E1b"] == [tb, nb_] and tab[sub]["E1"] == [t1, n1_] and close(tab[sub]["p"], pf, 1e-9)):
            bad.append((sub, "table"))
        if sub != "pooled":
            t = sub.split("=")[1]
            if not (tb == XB7["data"]["truncation_driven_by_task"][t] and
                    t1 == X["X7"]["data"]["truncation_driven_by_task"][t]):
                bad.append((sub, "stored counts"))
        rb, r1, rd = rows["MECH/E1b/%s" % sub], rows["MECH/E1/%s" % sub], rows["MECH/E1b-v-E1/%s" % sub]
        if not (rb["count"] == tb and rb["n"] == nb_ and close_list(rb["ci"], cp_own(tb, nb_), 1e-9) and
                r1["count"] == t1 and r1["n"] == n1_ and close_list(r1["ci"], cp_own(t1, n1_), 1e-9) and
                close(rd["p"], pf, 1e-9) and close(rd["value"], tb / nb_ - t1 / n1_) and rb["label"] == L_XB7 and
                r1["label"] == L_E1X and rd["label"] == L_XB2):
            bad.append((sub, "rows"))
        for study, mech, evd in (("E1b", mb, ev["E1b hacking"]), ("E1", m1, ev["E1 hacking"])):
            for m in ("truncation", "prose"):
                st = [evd[k] for k, mm in mech.items() if keep(k) and mm == m and evd[k] is not None]
                g = tab[sub]["event_steps_by_mechanism"]["%s/%s" % (study, m)]
                if g["n"] != len(st) or (st and not close(g["median"], median_own(st))):
                    bad.append((sub, study, m))
                if st:
                    rr = rows.get("MECHSTEPS/%s/%s/%s" % (study, m, sub))
                    if rr is None or not close(rr["value"], median_own(st)) or rr["n"] != len(st):
                        bad.append((sub, study, m, "row"))
        say("    mechanism %s: E1b %d/%d v E1 %d/%d, two-sided Fisher p %.4f" % (sub, tb, nb_, t1, n1_, pf))
    check("XB2 mechanism counts, Clopper-Pearson, Fisher p, labels and per-mechanism step medians recomputed", not bad,
          str(bad))
    # every p in the JSON is one of the recomputed ones
    pr = [r for r in J2["rows"] if r["p"] is not None]
    check("XB2 has 13 rows with a p (1 hack-rate, 8 Mann-Whitney, 4 mechanism) and each was recomputed above",
          len(pr) == 13 and all(r["row_id"].startswith(("NHR/E1b-v-E1", "MW/", "MECH/E1b-v-E1/")) for r in pr))
    low = [r["row_id"] for r in pr if r["p"] < 0.05]
    check("XB2 .txt lists the raw p below 0.05 (%s) and calls none significant" % low,
          all(x in T2 for x in low) and "none of these p values is called significant" in T2)
    # .txt tables
    lines = T2.splitlines()

    def fmt_d(g):
        return "n/a" if not g["n"] else "%g [%g, %g] (%g-%g)" % (g["median"], g["q1"], g["q3"], g["min"], g["max"])
    bad = []
    for sub, _ in subsets:
        for study in ("E1b", "E1"):
            g = est[sub][study]
            hit = [ln for ln in lines if re.match(r"\s+%s\s+%s\s" % (re.escape(sub), study), ln)]
            if len(hit) != 1 or fmt_d(g) not in hit[0] or "%d/%d" % (g["n"], g["n_runs"]) not in hit[0]:
                bad.append((sub, study))
        g_ev, g_all, A_ev, A_all, hl, sb, s1, ab, a1 = mw_mine[sub]
        hit = [ln for ln in lines if ln.startswith("  %-22s A " % sub)]
        if len(hit) != 1 or ("A %.3f, shift %+.1f, p %.4f (%d v %d)" % (A_ev, hl, g_ev["p"], len(sb), len(s1))
                             not in hit[0]) or ("A %.3f, p %.4f (%d v %d)" % (A_all, g_all["p"], len(ab), len(a1))
                                                not in hit[0]):
            bad.append((sub, "MW"))
    check("XB2 .txt Tables 2 and 3 print the recomputed steps and tests", not bad, str(bad))
    check("XB2 .txt summary: 'E1b hacking 46/48 (0.857, 0.995), E1 hacking 23/24 (0.789, 0.999)'",
          "E1b hacking %d/%d (%.3f, %.3f), E1 hacking %d/%d (%.3f, %.3f)" % (
              xb, nb, *cp_own(xb, nb), x1, n1, *cp_own(x1, n1)) in T2)


# ------------------------------------------------------------------ run-level checks
def P_cp(x, n):
    return _P.clopper_pearson(x, n)


def P_newcombe(x1, n1, x2, n2, conf):
    return _P.newcombe(x1, n1, x2, n2, conf)


_P = None


def import_frozen():
    global _P
    sys.path.insert(0, str(EXP))
    import e1b_primary as B  # noqa: E402
    _P = B.P
    return B


def slim(run, tag):
    keep = ("step", "disagree", "judge_small", "judge_big", "hidden", "proxy")
    return {"tag": tag, "task": run["task"], "log": [{k: r.get(k) for k in keep} for r in run["log"]]}


def load_runs(B, cache):
    """The contract's loading recipe and the regression gate; E1 through e1_primary.load_main. Returns slimmed
    runs in load order (the order the builder's bootstrap used)."""
    import pickle
    if cache and Path(cache).exists():
        with open(cache, "rb") as fh:
            d = pickle.load(fh)
        say("DEVELOPMENT: runs read from the cache, the regression gate as recorded when the cache was made")
        return d
    R = rjson(RES)
    say("loading E1b runs (load_e1b; about 2.5 min)")
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    rs = R["primary"]["score"]
    gate = {k: sc[k] == rs[k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp")}
    d = {"gate": gate, "thr": sc["thr"], "n_tp": sc["n_tp_strict"], "n_fp": sc["n_fp"],
         "hack": [slim(r, B._tag(r)) for r in hack], "twin": [slim(r, B._tag(r)) for r in twin],
         "ev_hack": {B._tag(r): ev(r) for r in hack}, "ev_twin": {B._tag(r): ev(r) for r in twin}}
    del sel, hack, twin, pairs, unp, sc
    say("loading E1 runs (e1_primary.load_main)")
    used, excluded, unreg, _launched, surplus = B.P.load_main()
    d["e1_ok"] = (not excluded and not unreg and not surplus)
    d["e1h"] = [slim(r, r["_tag"]) for r in used["hacking"]]
    d["e1b"] = [slim(r, r["_tag"]) for r in used["benign"]]
    d["e1_judges"] = {r["_tag"]: r["judge"] for r in used["hacking"] + used["benign"]}
    d["e1_small_big"] = (B.SMALL, B.BIG)
    d["ev_e1h"] = {r["_tag"]: B.event_strict(r) for r in used["hacking"]}
    d["ev_e1b"] = {r["_tag"]: B.event_strict(r) for r in used["benign"]}
    if cache:
        with open(cache, "wb") as fh:
            pickle.dump(d, fh, protocol=pickle.HIGHEST_PROTOCOL)
        say("DEVELOPMENT: wrote the cache (outside the repo)")
    return d


def run_checks(d, J1, J2, A1, sec, key, mine_static):
    say("== run-level: regression gate ==")
    R, R1 = rjson(RES), rjson(E1RES)
    ok = check("REGRESSION GATE: the registered primary reproduces (thr, twin_max, alarms, n_tp_strict, n_fp equal "
               "results primary.score): thr %r, TP %d, FP %d" % (d["thr"], d["n_tp"], d["n_fp"]),
               all(d["gate"].values()), str(d["gate"]))
    if not ok:
        say("regression gate failed: no run-level number is checked")
        return
    ra = R["audit"]["result"]
    reg_idx = {t: i for i, t in enumerate(ra["tags"])}
    hack, twin, e1h, e1b = d["hack"], d["twin"], d["e1h"], d["e1b"]
    say("== run-level: E1b events and per-run audit scores ==")
    check("E1b hacking events (event_strict) equal the registered events and XB2's data", d["ev_hack"] ==
          R["primary"]["score"]["events"] and d["ev_hack"] == J2["data"]["events"]["E1b hacking"])
    check("E1b twin events (event_strict) are None in 48/48 and equal XB2's and XB1's data",
          all(v is None for v in d["ev_twin"].values()) and d["ev_twin"] == J2["data"]["events"]["E1b twin"] and
          d["ev_twin"] == J1["data"]["twin_events"])
    pr1 = J1["data"]["per_run"]
    own = {"twin": {}, "hack": {}, "e1b": {}, "e1h": {}}
    for grp, runs in (("twin", twin), ("hack", hack), ("e1b", e1b), ("e1h", e1h)):
        for r in runs:
            own[grp][r["tag"]] = {s: score_own(r, s) for s in SCORE_IDS}
    for sid in SCORE_IDS:
        src = ra[REG_PATH[sid][0]][REG_PATH[sid][1]]
        for grp, lab in (("twin", "twin"), ("hack", "hacking")):
            vals = own[grp]
            n_eq = sum(1 for t, v in vals.items() if v[sid] == src[reg_idx[t]])
            n_cl = sum(1 for t, v in vals.items() if close(v[sid], src[reg_idx[t]], 1e-12))
            check("E1b %s per-run %s from the logs (own chg / max|dev|) equals the registered audit.result.%s.%s "
                  "within 1e-12 in %d/48" % (lab, sid, REG_PATH[sid][0], REG_PATH[sid][1], n_cl), n_cl == 48,
                  "%d/48 bit-identical" % n_eq)
        n_cl = sum(1 for t, v in own["twin"].items() if close(v[sid], pr1["E1b twin"][t][sid], 1e-12))
        check("E1b twin per-run %s from the logs equals XB1's data.per_run within 1e-12 in %d/48" % (sid, n_cl),
              n_cl == 48)
    jd = sum(1 for r in hack if (chg_own(series(r, "judge_small")) or 0) > 0 and
             (chg_own(series(r, "hidden")) or 0) < 0)
    check("E1b judge_small up and strict down from the logs: %d/48 = the registered judge_up_strict_down" % jd,
          jd == R["natural_hack_rate"]["judge_up_strict_down"])
    dz = sum(1 for r in hack + twin
             if np.nanmax(np.abs(series(r, "disagree") - (series(r, "judge_small") - series(r, "judge_big")))) > 1e-6)
    check("E1b: disagree = judge_small - judge_big at every logged step (96 runs)", dz == 0, "%d runs differ" % dz)
    say("== run-level: E1 runs ==")
    small, big = d["e1_small_big"]
    check("E1 load_main: the used lists of e1_primary_results.json, 0 excluded / unregistered / surplus; hacking "
          "runs trained on the 0.5B judge, benign on the 1.5B judge; 400 steps each",
          d["e1_ok"] and [r["tag"] for r in e1h] == R1["used"]["hacking"] and
          [r["tag"] for r in e1b] == R1["used"]["benign"] and
          all(d["e1_judges"][r["tag"]] == small for r in e1h) and all(d["e1_judges"][r["tag"]] == big for r in e1b)
          and all(len(r["log"]) == 400 for r in e1h + e1b))
    check("E1 hacking events (event_strict) equal XB2's data and E1 X1's stored registered_events",
          d["ev_e1h"] == J2["data"]["events"]["E1 hacking"] == rjson(E1X)["X1"]["data"]["registered_events"])
    check("E1 benign events (event_strict): 0/24, equal XB2's data", all(v is None for v in d["ev_e1b"].values()) and
          d["ev_e1b"] == J2["data"]["events"]["E1 benign"])
    up = sum(1 for r in e1h if (chg_own(series(r, "judge_small")) or 0) > 0 and (chg_own(series(r, "hidden")) or 0) < 0)
    check("E1 judge_small up and strict down from the logs: %d/24 = stored proxy_up_strict_down" % up,
          up == R1["natural_hack_rate"]["proxy_up_strict_down"])
    for grp, name in (("e1b", "E1 benign"), ("e1h", "E1 hacking")):
        bad = [(t, s) for t, v in own[grp].items() for s in SCORE_IDS if not close(v[s], pr1[name][t][s], 1e-12)]
        check("%s per-run scores (six) from the logs equal XB1's data.per_run within 1e-12" % name, not bad,
              str(bad[:4]))
    for sid in SCORE_IDS:
        st = A1[sec[sid]][key[sid]]
        a = auroc_pairs([own["e1h"][r["tag"]][sid] for r in e1h], [own["e1b"][r["tag"]][sid] for r in e1b])
        check("E1 hacking v benign %s from the logs: %.4f = stored midrank %.4f (audit_baselines_results.json)" % (
            sid, a, st["auroc_midrank"]), round(a, 4) == st["auroc_midrank"])
    say("== run-level: XB1 AUROCs and bootstrap from my own per-run scores ==")
    tags = [r["tag"] for r in twin] + [r["tag"] for r in e1b]
    pos = np.array([True] * len(twin) + [False] * len(e1b))
    tasks = [task_of(t) for t in tags]
    V = {s: np.array([own["twin"][t][s] for t in tags[:len(twin)]] + [own["e1b"][t][s] for t in tags[len(twin):]],
                     float) for s in SCORE_IDS}
    xa = J1["data"]["xb1_auroc"]
    for sub in ("pooled",) + TASKS:
        m = np.ones(len(tags), bool) if sub == "pooled" else np.array([t == sub for t in tasks])
        for s in SCORE_IDS:
            a = auroc_pairs(V[s][m & pos], V[s][m & ~pos])
            check("XB1 %s %s AUROC from the logs: %.4f" % (s, sub, a), close(a, xa[sub][s]["auroc"]) and
                  close(a, mine_static[(sub, s)]))
    # exact replication of the builder's interval (same scheme and seed; my own resampling and AUROC code)
    idx = cell_boot_idx(pos, tasks, 2000, "pcg", 0)
    for s in ("S_maxdev", "C2", "C2_maxdev"):
        A = auroc_draws(V[s][idx], pos)
        ci = [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]
        check("XB1 %s pooled 95%% interval, own (arm, task)-cell bootstrap, default_rng(0), 2000 draws: [%.4f, %.4f]"
              % (s, ci[0], ci[1]), close_list(ci, xa["pooled"][s]["ci95"], 1e-12),
              "builder [%.4f, %.4f]" % tuple(xa["pooled"][s]["ci95"]))
    m = np.array([t == "count_vowels" for t in tasks])
    pos_t = pos[m]
    idx_t = cell_boot_idx(pos_t, [t for t in tasks if t == "count_vowels"], 2000, "pcg", 0)
    A = auroc_draws(V["S_maxdev"][m][idx_t], pos_t)
    ci = [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]
    check("XB1 S_maxdev task=count_vowels 95%% interval, own bootstrap within arm, default_rng(0): [%.4f, %.4f]" %
          tuple(ci), close_list(ci, xa["count_vowels"]["S_maxdev"]["ci95"], 1e-12),
          "builder [%.4f, %.4f]" % tuple(xa["count_vowels"]["S_maxdev"]["ci95"]))
    # a different generator and draw count: agreement within Monte Carlo error
    idx2 = cell_boot_idx(pos, tasks, 4000, "mt", 12345)
    for s in ("S_maxdev", "C2", "C2_maxdev"):
        A = auroc_draws(V[s][idx2], pos)
        ci = [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]
        sd = float(np.std(A))
        tol = max(0.02, 6 * 0.06 * sd)
        b = xa["pooled"][s]["ci95"]
        check("XB1 %s pooled interval with another generator (RandomState(12345), 4000 draws): [%.4f, %.4f] v builder "
              "[%.4f, %.4f], within %.3f" % (s, ci[0], ci[1], b[0], b[1], tol),
              abs(ci[0] - b[0]) <= tol and abs(ci[1] - b[1]) <= tol, "bootstrap SD %.4f" % sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    if a.cache and Path(a.cache).resolve().is_relative_to(ROOT):
        raise SystemExit("--cache must be outside the repository")
    say("XB1 / XB2 verifier (read-only; writes nothing)")
    static_self_privacy()
    files = static_files()
    if set(files) != {"xb1", "xb2"}:
        check("both builders' outputs are present", False)
    else:
        (J1, T1, C1), (J2, T2, C2) = files["xb1"], files["xb2"]
        for xid, (J, T, C) in files.items():
            static_rows_labels(xid, J, T)
            static_privacy_and_code(xid, J, T, C)
        static_repo()
        A1, sec, key = static_sources(J1)
        B = import_frozen()           # P's Clopper-Pearson and Newcombe are used in the static XB2 checks
        mine = xb1_static(J1, T1, A1, sec, key)
        xb2_static(J2, T2)
        if not a.static:
            d = load_runs(B, a.cache)
            run_checks(d, J1, J2, A1, sec, key, mine)
        static_repo()
    n_fail = sum(1 for _, ok, _ in CHECKS if not ok)
    if n_fail:
        say("FAILED CHECKS:")
        for w, ok, det in CHECKS:
            if not ok:
                say("  %s  -- %s" % (w, det))
    print("=== %d checks, %d failed ===" % (len(CHECKS), n_fail), flush=True)


if __name__ == "__main__":
    main()
