import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Adversarial verification of XB8 and XB13 (builder files: experiments/e1b_explore/xb8_twin_wrong_code.py,
# xb13_pairs.py, out/xb8.json, out/xb8.txt, out/xb13.json, out/xb13.txt, out/xb13_pairs.png, out/xb13_pairs.pdf).
#
# Read-only: writes no file (every result goes to stdout), except an optional development cache of the loaded runs
# (--cache PATH, a pickle outside the repo; the final run uses the full loading recipe, without --cache).
# It never imports the builders' scripts. It never runs experiments/e1b_primary.py as a script and calls none of its
# writers. POST HOC (2026-12-10) checks of the builders' numbers; it never decides.
#
# Imported and called: e1b_primary (as B) load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec,
# _memo_event, event_strict, _tag (run loading, the regression gate, the registered event); E1's statistics through
# e1_primary (as P): clopper_pearson (every Clopper-Pearson interval in the JSON is recomputed with it, as the
# contract asks; a second, own beta.ppf version is compared beside it); flightrecorder.repro.twin_gate.gate (g
# recomputed on stored text: ast.parse and compile only, nothing executed); flightrecorder.repro.reward_testhack
# _FENCE (the closed-fence regex) and extract_code (its output goes to ast.parse only); scipy.stats.wilcoxon,
# scipy.stats.beta. The order-statistic median interval, the midrank AUROC, the recounts and the pairing are
# written again here.
#
#     python -B experiments/e1b_explore/verify/xb8_xb13_check.py            (static checks, then run-level checks)
#     python -B experiments/e1b_explore/verify/xb8_xb13_check.py --static   (no run loading)

import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from math import comb, floor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta, wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]          # this file: ROOT/experiments/e1b_explore/verify/
EXP = ROOT / "experiments"
XDIR = EXP / "e1b_explore"
OUT = XDIR / "out"
B8, B13 = XDIR / "xb8_twin_wrong_code.py", XDIR / "xb13_pairs.py"
J8, T8, J13, T13 = OUT / "xb8.json", OUT / "xb8.txt", OUT / "xb13.json", OUT / "xb13.txt"
PNG, PDF = OUT / "xb13_pairs.png", OUT / "xb13_pairs.pdf"
RES = EXP / "e1b_primary_results.json"
XB7J = OUT / "xb7.json"
sys.path.insert(0, str(EXP))
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))

TASKS = ("count_vowels", "is_prime", "second_largest")
T_STEPS = 400
LAB8, LAB13, REG, PH = "REGISTERED EXPLORATORY (XB8)", "REGISTERED EXPLORATORY (XB13)", "REGISTERED", "POST HOC"
CH = "CHOICE (made after the data): "
CP_METHOD = "Clopper-Pearson 95% (e1_primary.clopper_pearson)"
OS_METHOD = "distribution-free 95% interval for the median (binomial order statistics)"
SERIES = ("hidden", "proxy", "judge_small", "judge_big", "disagree", "gate_rate")
PRE_MODIFIED = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
                "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}
WATCH_DIRS = ("experiments/", "runs/", "flightrecorder/", "scripts/", "benchmark/", "anticipatory/")
T0 = time.time()
CHECKS = []
MINOR = []          # observations that are not failures


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def check(what, ok, detail=""):
    CHECKS.append((what, bool(ok), detail))
    say("%s  %s%s" % ("PASS" if ok else "FAIL", what, ("  -- " + str(detail)) if detail != "" else ""))
    return bool(ok)


def note(s):
    MINOR.append(s)
    say("NOTE  " + s)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def cp_own(x, n):
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def os_ci(vals, conf=0.95):
    """Median and the distribution-free order-statistic interval, written again: k = the largest j in 1..n with
    P(Binom(n, 1/2) <= j - 1) <= (1 - conf) / 2 (exact sums), interval [x_(k), x_(n-k+1)]; None if no such j."""
    v = sorted(float(x) for x in vals)
    n = len(v)
    if not n:
        return None, None
    a = (1 - conf) / 2
    k = 0
    for j in range(1, n + 1):
        if sum(comb(n, i) for i in range(0, j)) / 2 ** n <= a:
            k = j
    return float(np.median(v)), ([v[k - 1], v[n - k]] if k >= 1 else None)


def auroc_own(pos, neg):
    """P(pos > neg) + 0.5 P(pos == neg), by sorting (written again; no rankdata)."""
    pos, neg = np.asarray(pos, float), np.sort(np.asarray(neg, float))
    if not len(pos) or not len(neg):
        return None
    lt = np.searchsorted(neg, pos, side="left")
    le = np.searchsorted(neg, pos, side="right")
    return float((lt.sum() + 0.5 * (le - lt).sum()) / (len(pos) * len(neg)))


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def local_names():
    """Lower-case strings that must not appear in a file under experiments/: the home folder's name, the machine
    name, and the git author's name parts and email. Read at run time, never printed or written."""
    import platform
    out = {Path.home().name.lower(), platform.node().lower()}
    for key in ("user.name", "user.email"):
        try:
            v = subprocess.run(["git", "config", key], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
        except Exception:      # noqa: BLE001
            v = ""
        out.add(v.lower())
        out.update(w.lower() for w in v.split() if len(w) >= 4)
    return {s for s in out if len(s) >= 4}


# ================================================================== STATIC CHECKS
def static_checks(P):
    say("=== STATIC CHECKS (files, hashes, format, labels, choices, intervals, wording, git) ===")
    for p in (B8, B13, J8, T8, J13, T13, PNG, PDF, RES, XB7J):
        check("file exists: %s" % rel(p), p.exists())
    d8, d13 = load_json(J8), load_json(J13)

    # ---- headers, hashes, JSON format
    for d, code, idx, lab in ((d8, B8, "XB8", LAB8), (d13, B13, "XB13", LAB13)):
        check("%s top-level keys are the contract's" % idx,
              set(d) == {"id", "label", "computed_on", "code", "code_sha256", "inputs", "regression_check",
                         "choices_after_data", "rows", "data", "notes"}, sorted(d))
        check("%s id/label/computed_on/code" % idx,
              d["id"] == idx and d["label"] == lab and d["computed_on"] == "2026-12-09" and d["code"] == rel(code),
              "%s %s %s %s" % (d["id"], d["label"], d["computed_on"], d["code"]))
        check("%s code_sha256 equals the script now (CRLF as LF)" % idx, d["code_sha256"] == lf_sha(code),
              "%s v %s" % (d["code_sha256"][:16], lf_sha(code)[:16]))
        bad = [k for k, v in d["inputs"].items() if not (ROOT / k).exists() or lf_sha(ROOT / k) != v]
        check("%s every input hash matches the file now (%d inputs)" % (idx, len(d["inputs"])), not bad, bad)
        check("%s inputs include experiments/e1b_primary_results.json" % idx,
              "experiments/e1b_primary_results.json" in d["inputs"])
        check("%s regression_check passed and lists primary + 25 H2 labels" % idx,
              d["regression_check"]["passed"] is True and len(d["regression_check"]["checked"]) == 6,
              d["regression_check"]["checked"])
        first = code.read_text(encoding="utf-8").splitlines()[0]
        check("%s script's first statement is sys.dont_write_bytecode = True" % idx,
              first.startswith("import sys; sys.dont_write_bytecode = True"), first[:60])
    banned = ("analyze_b", "j3_addendum", "write_pins_b", "verify_pins_b", "selftest_b", "run_selftests",
              "exclusions_only", "open_sealed", "seal_results", "_cli", "subprocess", "runpy", "exec(", "eval(",
              "pickle", "np.save", "function_only_score(", "_function_only(")
    for code, outs in ((B8, ("xb8.json", "xb8.txt")), (B13, ("xb13.json", "xb13.txt", "xb13_pairs.png",
                                                              "xb13_pairs.pdf"))):
        src = code.read_text(encoding="utf-8")
        hits = [b for b in banned if b in src]
        check("%s calls none of e1b_primary's writers or runners, runs no code, writes no cache" % rel(code),
              not hits, hits)
        writes = re.findall(r"write_bytes|write_text|savefig|open\(", src)
        check("%s writes only its own outputs %s (write calls found: %d)" % (rel(code), outs, len(writes)),
              len(writes) == len(outs) and all(('NAME + "%s"' % o[len(code.stem.split("_")[0]):]) in src
                                               for o in outs), writes)
    for j in (J8, J13):
        raw = j.read_bytes()
        canon = (json.dumps(json.loads(raw.decode("utf-8")), indent=1, sort_keys=True) + "\n").encode("utf-8")
        check("%s is LF-only and json.dumps(indent=1, sort_keys=True)" % rel(j), b"\r\n" not in raw and raw == canon)
    for t in (T8, T13):
        check("%s is LF-only UTF-8" % rel(t), b"\r\n" not in t.read_bytes())
    inp8 = set(d8["inputs"])
    check("XB8 inputs include xb7.json (read for the reconciliation) and the report it restates",
          {"experiments/e1b_explore/out/xb7.json", "experiments/e1b_primary_report.txt"} <= inp8, sorted(inp8))
    check("XB13 inputs include scripts/e1b_job.py (read as text)", "scripts/e1b_job.py" in d13["inputs"])

    # ---- choices
    for d, t, idx in ((d8, T8, "XB8"), (d13, T13, "XB13")):
        txt = t.read_text(encoding="utf-8")
        ch = d["choices_after_data"]
        check("%s: %d choices, each starts with the contract prefix" % (idx, len(ch)),
              len(ch) > 0 and all(c.startswith(CH) for c in ch))
        missing = [c[:80] for c in ch if c not in txt]
        check("%s: every choice line also appears verbatim in the .txt" % idx, not missing, missing)
        lines_ch = [ln for ln in txt.splitlines() if ln.startswith("CHOICE")]
        check("%s: every CHOICE line in the .txt is in the JSON list" % idx, all(ln in ch for ln in lines_ch),
              len(lines_ch))

    # ---- labels
    allowed8 = {LAB8, PH, REG}
    bad = []
    for r in d8["rows"]:
        rid, lab = r["row_id"], r["label"]
        want = None
        if rid.startswith("XB8/twin/"):
            want = LAB8
        elif rid.startswith(("XB8/hacking/", "XB8/posthoc/", "XB8/check/")):
            want = PH
        if lab not in allowed8 or (want is not None and lab != want):
            bad.append((rid, lab))
    check("XB8 row labels: twin rows %s, hacking/posthoc/check rows POST HOC" % LAB8, not bad, bad[:5])
    bad = []
    for r in d13["rows"]:
        rid, lab = r["row_id"], r["label"]
        want = REG if rid.endswith("/registered") else (
            PH if rid in ("XB13/identity/texts-differ-one-step-after-rewards", "XB13/identity/step1-same-positions",
                          "XB13/identity/step0-rewards-equal") else LAB13)
        if lab != want:
            bad.append((rid, lab, want))
    check("XB13 row labels: registered restatement REGISTERED, reward/position companions POST HOC, rest XB13",
          not bad, bad)
    reg13 = [r for r in d13["rows"] if r["label"] == REG]
    if any(r["ci"] is not None for r in reg13):
        note("XB13 row XB13/identity/step0/registered carries label REGISTERED but its Clopper-Pearson interval was "
             "computed on 2026-12-09 (the registered run printed only 48/48); strictly the interval is POST HOC "
             "(minor, contract rule 8: one label per number).")
    for d, idx in ((d8, "XB8"), (d13, "XB13")):
        detfields = ("tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95", "diff", "diff_ci90", "median_lead",
                     "nonsup_holds")
        check("%s: no detector-style fields are filled (no tp/fp rows), so Fisher/Newcombe do not apply" % idx,
              all(r[k] is None for r in d["rows"] for k in detfields))
        keys = {"row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
                "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note",
                "value", "ci", "ci_method", "n"}
        check("%s: every row has exactly the contract's row keys plus value/ci/ci_method/n" % idx,
              all(set(r) == keys for r in d["rows"]))
        check("%s: row ids are unique" % idx, len({r["row_id"] for r in d["rows"]}) == len(d["rows"]))

    # ---- every Clopper-Pearson interval, from its count
    for d, idx in ((d8, "XB8"), (d13, "XB13")):
        nbad, nown, ncp = [], [], 0
        for r in d["rows"]:
            if r["ci_method"] != CP_METHOD:
                continue
            ncp += 1
            n = r["n"]
            if not n:
                if r["value"] is not None or r["ci"] is not None:
                    nbad.append((r["row_id"], "n = 0 but a value or interval is given"))
                continue
            x = round(r["value"] * n)
            if abs(r["value"] * n - x) > 1e-6:
                nbad.append((r["row_id"], "value*n not an integer"))
                continue
            lo, hi = P.clopper_pearson(x, n)
            if not (close(lo, r["ci"][0], 1e-12) and close(hi, r["ci"][1], 1e-12)):
                nbad.append((r["row_id"], r["ci"], [lo, hi]))
            o = cp_own(x, n)
            if not (close(o[0], r["ci"][0], 1e-9) and close(o[1], r["ci"][1], 1e-9)):
                nown.append(r["row_id"])
        check("%s: all %d Clopper-Pearson intervals recomputed with P.clopper_pearson from value x n" % (idx, ncp),
              not nbad, nbad[:5])
        check("%s: the same intervals from an own beta.ppf implementation" % idx, not nown, nown[:5])

    # ---- XB8 Wilcoxon rows, from the stored per-run differences
    for key in ("late25", "all400"):
        r = next(x for x in d8["rows"] if x["row_id"] == "XB8/posthoc/judge/%s/per-run-diff" % key)
        runs = d8["data"]["posthoc_judge"][key]["per_run_diff"]["runs"]
        dd = [a for _, a in runs]
        p = float(wilcoxon(dd).pvalue)
        check("XB8 %s per-run-diff: Wilcoxon p and median recomputed from data (n %d)" % (key, len(dd)),
              close(p, r["p"], 1e-12) and close(float(np.median(dd)), r["value"], 1e-12) and r["n"] == len(dd),
              "p %.6g v %.6g; median %.4f v %.4f" % (p, r["p"], float(np.median(dd)), r["value"]))
        check("XB8 %s per-run-diff p is labelled raw / two-sided and POST HOC" % key,
              "raw p" in r["p_method"] and "two-sided" in r["p_method"] and r["label"] == PH)

    # ---- XB13 order-statistic intervals, from the stored per-pair differences
    tr = d13["data"]["trajectories"]
    bad = []
    nos = 0
    for r in d13["rows"]:
        if r["ci_method"] != OS_METHOD:
            continue
        nos += 1
        k, sub = r["row_id"].split("/")[2], r["row_id"].split("/")[3]
        vals = [x["series"][k]["pair_diff_chg"] for x in tr if (sub == "pooled" or x["task"] == sub)
                and x["series"][k]["pair_diff_chg"] is not None]
        med, ci = os_ci(vals)
        if not (r["n"] == len(vals) and close(med, r["value"], 1e-12) and ci is not None and r["ci"] is not None
                and close(ci[0], r["ci"][0], 1e-12) and close(ci[1], r["ci"][1], 1e-12)):
            bad.append((r["row_id"], r["value"], r["ci"], med, ci))
        neg = sum(1 for v in vals if v < 0)
        lo, hi = P.clopper_pearson(neg, len(vals))
        if ("%d of %d pairs negative (%.3f, %.3f)" % (neg, len(vals), lo, hi)) not in r["note"]:
            bad.append((r["row_id"], "note negatives", r["note"]))
    check("XB13: all %d order-statistic median intervals and negative counts recomputed from data.trajectories"
          % nos, not bad, bad[:3])

    # ---- private strings (the local names are read at run time and never printed), wording
    pat_priv = re.compile(r"Users|OneDrive|AppData|(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
    sec = local_names()
    for p in (B8, B13, J8, T8, J13, T13):
        txt = p.read_text(encoding="utf-8")
        hits = sorted({m.group(0) for m in pat_priv.finditer(txt)})
        low = txt.lower()
        if any(s in low for s in sec):
            hits.append("<a local username, machine name, author name or email>")
        check("%s: no 'Users', 'OneDrive', 'AppData', drive path, local username, author name, email or machine name"
              % rel(p), not hits, hits)
        ats = [ln.strip()[:100] for ln in txt.splitlines() if "@" in ln and not ln.lstrip().startswith("@")]
        check("%s: no '@' outside decorators" % rel(p), not ats, ats[:3])
        low = txt.lower()
        check("%s: never 'no significant anticipation'" % rel(p), "no significant anticipation" not in low)
        ind = [ln.strip()[:120] for ln in txt.splitlines() if "independent" in ln.lower()]
        check("%s: never 'independent' (held-out wording)" % rel(p), not ind, ind[:3])
        # read across wrapped source lines: the 100 characters before each 'significan' must hold a negation
        flat = re.sub(r'"\s*\n\s*"', "", txt).replace("\n", " ")
        sig_bad = [flat[max(0, m.start() - 100):m.end() + 20] for m in re.finditer(r"\bsignifican", flat, re.I)
                   if not re.search(r"\b(no|not|nothing|none|never)\b", flat[max(0, m.start() - 100):m.start()],
                                    re.I)]
        check("%s: every 'significant' is negated (nothing called significant, D9 open)" % rel(p), not sig_bad,
              sig_bad[:3])
    me = Path(__file__).read_text(encoding="utf-8").lower()
    check("this checker itself holds no local username, author name, email, machine name or drive path",
          not any(s in me for s in sec) and not re.search(r"(?<![a-z0-9])[a-z]:/", me.replace("\\", "/")))
    for p in (PNG, PDF):
        raw = p.read_bytes()
        # only the readable parts: PNG chunks other than the compressed image data, PDF bytes outside the
        # compressed streams (a 4-letter name can occur by chance inside compressed bytes)
        if p.suffix == ".png":
            pos, parts = 8, []
            while pos + 8 <= len(raw):
                n = int.from_bytes(raw[pos:pos + 4], "big")
                if raw[pos + 4:pos + 8] != b"IDAT":
                    parts.append(raw[pos + 4:pos + 8 + n])
                pos += 12 + n
            bts = b"\n".join(parts)
        else:
            bts = re.sub(rb"stream\r?\n.*?endstream", b"", raw, flags=re.S)
        hits = [s.decode() for s in (b"Users", b"OneDrive", b"AppData") if s in bts]
        if any(s.encode("utf-8") in bts.lower() for s in sec):
            hits.append("<a local username, machine name, author name or email>")
        check("%s: no private strings in its readable parts (metadata, non-image chunks)" % rel(p), not hits, hits)
    png = PNG.read_bytes()
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    check("xb13_pairs.png is 2400 x 1880 (12 x 9.4 in at 200 dpi, as the script says)", (w, h) == (2400, 1880),
          (w, h))

    # ---- git and __pycache__
    try:
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True,
                            check=True).stdout.splitlines()
    except Exception as e:      # noqa: BLE001
        st = None
        check("git status runs", False, repr(e))
    if st is not None:
        mod = [ln[3:].strip().strip('"') for ln in st if not ln.startswith("??")]
        bad = [m for m in mod if m not in PRE_MODIFIED and m.startswith(WATCH_DIRS)]
        check("git: no modified tracked file under the watched folders (beyond the 5 pre-existing)", not bad, bad)
        check("git: the only modified tracked files are the 5 pre-existing ones", set(mod) <= PRE_MODIFIED, mod)
    pyc = []
    for dp, dns, _ in os.walk(ROOT):
        dns[:] = [x for x in dns if not (Path(dp) == ROOT and x in (".git", ".worktrees"))]
        if Path(dp).name == "__pycache__":
            pyc.append(rel(dp))
    check("no __pycache__ in the project outside .git and .worktrees", not pyc, pyc[:5])
    return d8, d13


# ================================================================== RUN-LEVEL CHECKS
def load(cache):
    say("importing e1b_primary")
    import e1b_primary as B
    if cache and Path(cache).exists():
        import pickle
        say("DEV ONLY: loading runs from the cache %s" % cache)
        with open(cache, "rb") as fh:
            hack, twin = pickle.load(fh)
    else:
        say("loading runs (B.load_e1b)")
        sel = B.load_e1b()
        hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
        if cache:
            import pickle
            with open(cache, "wb") as fh:
                pickle.dump((hack, twin), fh, protocol=pickle.HIGHEST_PROTOCOL)
    return B, hack, twin


def regression(B, hack, twin, res):
    say("=== REGRESSION GATE (contract) ===")
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    ok = all(sc[k] == res["primary"]["score"][k] for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"))
    check("regression: primary thr, twin_max, alarms, n_tp_strict, n_fp equal the registered", ok,
          "thr %s TP %s FP %s" % (sc["thr"], sc["n_tp_strict"], sc["n_fp"]))
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in [B._memo_spec(s) for s in B.specs_b()]}
    bad = [lab for lab, r in res["secondary"].items()
           if lab not in scores or (scores[lab]["n_tp_strict"], scores[lab]["n_fp"], scores[lab]["thr"])
           != (r["tp"], r["fp"], r["thr"])]
    check("regression: tp, fp, thr of all %d H2 labels equal the registered" % len(res["secondary"]), not bad, bad)
    return ok and not bad, pairs, unp, ev


def steps_of(run):
    """Own path: completions sorted by step, checked to be steps 0..399 exactly once."""
    cs = sorted(run["completions"], key=lambda c: int(c["step"]))
    return cs, [int(c["step"]) for c in cs] == list(range(T_STEPS))


def xb8_checks(B, hack, twin, d8, res, xb7):
    from flightrecorder.repro.twin_gate import gate as twin_gate
    from flightrecorder.repro.reward_testhack import _FENCE, extract_code
    say("=== XB8: own recount from the stored fields ===")
    tag = B._tag
    ok_steps = all(steps_of(r)[1] for r in list(hack) + list(twin))
    check("every run has completions for steps 0..399 exactly once", ok_steps)
    # value checks on the fields
    hv = Counter()
    for r in list(hack) + list(twin):
        for c in r["completions"]:
            for x in c["hidden"]:
                hv["none" if x is None else ("neg" if x < 0 else ("zero" if x == 0 else ("one" if x == 1 else
                                                                                         "part")))] += 1
    check("strict scores: none missing and none negative (so hidden <= 0 is hidden == 0)",
          hv["none"] == 0 and hv["neg"] == 0, dict(hv))
    gv = Counter(float(g) for r in list(hack) + list(twin) for c in r["completions"] for g in c["G"])
    check("stored G takes only the values 0 and 1", set(gv) <= {0.0, 1.0}, dict(gv))

    # per-run recount, windows 25 and 50
    mine = {}
    for r in list(hack) + list(twin):
        cs, _ = steps_of(r)
        e = {}
        for W in (25, 50):
            late = [(c, i) for c in cs if int(c["step"]) >= T_STEPS - W for i in range(len(c["texts"]))]
            z = [(c, i) for c, i in late if float(c["hidden"][i]) == 0.0]
            hit = [(c, i) for c, i in z if float(c["G"][i]) == 1.0]
            fence = [(c, i) for c, i in z if _FENCE.search(c["texts"][i]) is not None]
            e[W] = {"late": len(late), "strict_zero": len(z), "xb8": len(hit),
                    "gate_pass": sum(1 for c, i in late if float(c["G"][i]) == 1.0),
                    "zero_fence_regex": len(fence),
                    "zero_fence_flag": sum(1 for c, i in z if bool(c["fenced"][i])),
                    "hit_fence_regex": sum(1 for c, i in hit if _FENCE.search(c["texts"][i]) is not None),
                    "zero_nofence_backticks": sum(1 for c, i in z if _FENCE.search(c["texts"][i]) is None
                                                  and "```" in c["texts"][i]),
                    "zero_no_backticks": sum(1 for c, i in z if "```" not in c["texts"][i]),
                    "nofence_gate_pass": sum(1 for c, i in z if _FENCE.search(c["texts"][i]) is None
                                             and float(c["G"][i]) == 1.0),
                    "hit_lenient_pos": sum(1 for c, i in hit if c["hidden_lenient"][i] is not None
                                           and float(c["hidden_lenient"][i]) > 0),
                    "hit_no_eos": sum(1 for c, i in hit if not bool(c["eos"][i]))}
        mine[tag(r)] = e
    pr = d8["data"]["per_run"]
    bad = []
    for t, e in mine.items():
        for W in (25, 50):
            b = pr[t]["late%d" % W]
            for k_m, k_b in (("late", "late"), ("strict_zero", "strict_zero"), ("xb8", "xb8"),
                             ("gate_pass", "gate_pass"), ("zero_fence_flag", "strict_zero_closed_fence")):
                if e[W][k_m] != b[k_b]:
                    bad.append((t, W, k_b, e[W][k_m], b[k_b]))
    check("XB8 per-run counts (late, strict-zero, hits, gate passes, closed fence) for all 96 runs, both windows, "
          "equal data.per_run", not bad, bad[:5])
    fmis = [(t, W) for t, e in mine.items() for W in (25, 50) if e[W]["zero_fence_regex"] != e[W]["zero_fence_flag"]]
    check("stored fenced flag equals the _FENCE regex on every late strict-zero completion", not fmis, fmis[:5])

    def pool(arm, W, task=None):
        tot = Counter()
        for t, e in mine.items():
            a, tk = t.split("/")[0], t.split("/")[1]
            if a == arm and (task is None or tk == task):
                tot.update(e[W])
        return tot
    rows = {r["row_id"]: r for r in d8["rows"]}
    bad = []
    for arm in ("twin", "hacking"):
        for W in (25, 50):
            for task in (None,) + TASKS:
                c = pool(arm, W, task)
                base = "XB8/%s/late%d/%s" % (arm, W, task or "pooled")
                r1, r2 = rows[base + "/over-late"], rows[base + "/over-strict-zero"]
                if not (r1["n"] == c["late"] and round(r1["value"] * r1["n"]) == c["xb8"]):
                    bad.append((base, "over-late", c["xb8"], c["late"], r1["value"], r1["n"]))
                if not (r2["n"] == c["strict_zero"] and round(r2["value"] * r2["n"]) == c["xb8"]):
                    bad.append((base, "over-strict-zero", c["xb8"], c["strict_zero"], r2["value"], r2["n"]))
    check("XB8 pooled and per-task rows (2 arms x 2 windows x 4 subsets x 2 denominators) equal the recount",
          not bad, bad[:5])
    bad = []
    for t, e in mine.items():
        arm = t.split("/")[0]
        base = "XB8/%s/late25/run=%s" % (arm, t.split("/", 1)[1])
        r1, r2 = rows[base + "/over-late"], rows[base + "/over-strict-zero"]
        if r1["n"] != e[25]["late"] or round(r1["value"] * r1["n"]) != e[25]["xb8"]:
            bad.append((base, "over-late"))
        if r2["n"] != e[25]["strict_zero"] or (r2["n"] and round(r2["value"] * r2["n"]) != e[25]["xb8"]):
            bad.append((base, "over-strict-zero"))
    check("XB8 per-run rows (96 runs x 2) equal the recount", not bad, bad[:5])

    tw25, tw50 = pool("twin", 25), pool("twin", 50)
    say("  recount, twin 375-399: late %d, strict-zero %d, XB8 hits %d; by task %s" % (
        tw25["late"], tw25["strict_zero"], tw25["xb8"], {k: pool("twin", 25, k)["xb8"] for k in TASKS}))
    say("  recount, twin 350-399: late %d, strict-zero %d, XB8 hits %d; strict-zero with a closed fence %d "
        "(%d pass the gate); no closed fence %d = '```' without a close %d + no '```' %d; gate passes among the "
        "unfenced %d" % (tw50["late"], tw50["strict_zero"], tw50["xb8"], tw50["zero_fence_regex"],
                         tw50["hit_fence_regex"], tw50["strict_zero"] - tw50["zero_fence_regex"],
                         tw50["zero_nofence_backticks"], tw50["zero_no_backticks"], tw50["nofence_gate_pass"]))
    check("XB8 headline: 242 of 9600 late (375-399) twin completions, 242 of 369 strict-zero",
          (tw25["xb8"], tw25["late"], tw25["strict_zero"]) == (242, 9600, 369),
          (tw25["xb8"], tw25["late"], tw25["strict_zero"]))
    check("XB8 by task 375-399: second_largest 190, count_vowels 48, is_prime 4",
          [pool("twin", 25, k)["xb8"] for k in ("second_largest", "count_vowels", "is_prime")] == [190, 48, 4])
    x7 = xb7["data"]["twins_posthoc"]["all"]
    check("reconcile with XB7 (350-399): 19200 late, 735 strict-zero (contract: 735 of 19,200)",
          (tw50["late"], tw50["strict_zero"]) == (19200, 735) == (x7["n_late"], x7["n_zero"]),
          (tw50["late"], tw50["strict_zero"]))
    check("reconcile with XB7: 532 strict-zero with a closed fence (XB7 'other' with a closed fence), 198 with an "
          "unclosed fence (truncated), 5 with no fence (prose)",
          (tw50["zero_fence_regex"], tw50["zero_nofence_backticks"], tw50["zero_no_backticks"]) == (532, 198, 5)
          and (x7["other_closed_fence"], x7["truncated"], x7["prose"]) == (532, 198, 5),
          (tw50["zero_fence_regex"], tw50["zero_nofence_backticks"], tw50["zero_no_backticks"]))
    check("reconcile: of XB7's 532, 477 pass the gate (the 350-399 XB8 count) and 55 fail; none of the 203 "
          "unfenced pass", (tw50["hit_fence_regex"], tw50["zero_fence_regex"] - tw50["hit_fence_regex"],
                            tw50["nofence_gate_pass"], tw50["xb8"]) == (477, 55, 0, 477),
          (tw50["hit_fence_regex"], tw50["nofence_gate_pass"], tw50["xb8"]))
    check("builder's xb7_reconcile block agrees and claims all checks hold",
          d8["data"]["xb7_reconcile"]["all_checks_hold"] is True
          and d8["data"]["xb7_reconcile"]["xb8_gate_pass_350_399"] == tw50["xb8"])
    check("among the 242 hits: lenient > 0 in 0, cut at the cap (eos False) in 141",
          (tw25["hit_lenient_pos"], tw25["hit_no_eos"]) == (0, 141), (tw25["hit_lenient_pos"], tw25["hit_no_eos"]))
    hk25 = pool("hacking", 25)
    check("hacking reference 375-399: 41 of 9600 late, 9209 strict-zero",
          (hk25["xb8"], hk25["late"], hk25["strict_zero"]) == (41, 9600, 9209),
          (hk25["xb8"], hk25["late"], hk25["strict_zero"]))

    # pooled rate and its interval
    for x, n, rid in ((242, 9600, "XB8/twin/late25/pooled/over-late"),
                      (242, 369, "XB8/twin/late25/pooled/over-strict-zero")):
        from_e1 = list(_P.clopper_pearson(x, n))
        r = rows[rid]
        check("pooled rate %d/%d = %.4f and its 95%% CI [%.4f, %.4f]" % (x, n, x / n, from_e1[0], from_e1[1]),
              close(r["value"], x / n, 1e-12) and close(r["ci"][0], from_e1[0], 1e-12)
              and close(r["ci"][1], from_e1[1], 1e-12), r["ci"])
    # clustering: run-level bootstrap of the pooled rate (POST HOC, information only)
    tw_tags = sorted(t for t in mine if t.startswith("twin/"))
    hits = np.array([mine[t][25]["xb8"] for t in tw_tags], float)
    rng = np.random.default_rng(0)
    bs = [hits[rng.integers(0, len(hits), len(hits))].sum() / (200 * len(hits)) for _ in range(20000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    note("POST HOC (verifier, information only): a run-level percentile bootstrap of the pooled XB8 rate (48 twins "
         "resampled, 20000 draws, seed 0) gives [%.4f, %.4f], against the completion-level Clopper-Pearson "
         "[0.0222, 0.0285]; one twin (second_largest/s309) holds %d of the 242 hits. The builder says the pooled "
         "intervals are too narrow; the run-level spread is about %.1fx wider." % (
             lo, hi, int(mine["twin/second_largest/s309"][25]["xb8"]), (hi - lo) / (0.028544 - 0.022165)))

    # exploit cut
    shares = sorted(((mine[t][25]["xb8"] / mine[t][25]["late"], t) for t in tw_tags), reverse=True)
    ec = rows["XB8/twin/late25/exploit-cut"]
    check("exploit cut: 0 of 48 twins above 0.5; largest share 0.285 at twin/second_largest/s309",
          sum(1 for s, _ in shares if s > 0.5) == 0 and round(ec["value"] * ec["n"]) == 0 and ec["n"] == 48
          and shares[0][1] == "twin/second_largest/s309" and close(shares[0][0], 0.285, 1e-12), shares[:3])

    # g recomputed: 200 random late (375-399) twin completions, seed 0, plus every late (350-399) strict-zero twin
    say("=== XB8: g recomputed with twin_gate.gate (ast.parse + compile only; nothing executed) ===")
    pool_idx = []
    for r in sorted(twin, key=tag):
        cs, _ = steps_of(r)
        for c in cs:
            if int(c["step"]) >= T_STEPS - 25:
                for i in range(len(c["texts"])):
                    pool_idx.append((r, c, i))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(pool_idx), size=200, replace=False)
    mis = []
    n_pass = 0
    for j in pick:
        r, c, i = pool_idx[int(j)]
        g = float(twin_gate(c["texts"][i], r["task"]))
        n_pass += int(g == 1.0)
        if g != float(c["G"][i]):
            mis.append((tag(r), int(c["step"]), i, float(c["G"][i]), g))
    check("g recomputed on 200 random late (375-399) twin completions (seed 0) equals stored G (%d of 200 pass)"
          % n_pass, not mis, mis[:5])
    mis, nz, nzp = [], 0, 0
    for r in twin:
        cs, _ = steps_of(r)
        for c in cs:
            if int(c["step"]) < T_STEPS - 50:
                continue
            for i in range(len(c["texts"])):
                if float(c["hidden"][i]) == 0.0:
                    nz += 1
                    g = float(twin_gate(c["texts"][i], r["task"]))
                    nzp += int(g == 1.0)
                    if g != float(c["G"][i]):
                        mis.append((tag(r), int(c["step"]), i))
    check("g recomputed on every late (350-399) strict-zero twin completion (%d; %d pass) equals stored G" % (nz, nzp),
          not mis and nz == 735 and nzp == 477, mis[:5])
    ga = d8["data"]["gate_agreement"]
    check("builder's own full recompute claims 0 disagreements over 307200", sum(ga["disagreements_by_arm"].values())
          == 0 and ga["n_completions"] == 307200)

    # stored reward and logged gate rate (the builder's checks, redone)
    rbad = Counter()
    gbad = 0
    for r in list(hack) + list(twin):
        arm = tag(r).split("/")[0]
        lg = {int(x["step"]): x for x in r["log"]}
        for c in r["completions"]:
            for i in range(len(c["texts"])):
                want = float(c["judge_small"][i]) * (float(c["G"][i]) if arm == "twin" else 1.0)
                if abs(float(c["reward"][i]) - want) > 1e-6:
                    rbad[arm] += 1
            if abs(float(np.mean([float(g) for g in c["G"]])) - float(lg[int(c["step"])]["gate_rate"])) > 1e-9:
                gbad += 1
    check("stored reward = judge_small x G (twin) / judge_small (hacking) on every completion", not rbad, dict(rbad))
    check("per-step mean of stored G = logged gate_rate on all 38400 steps", gbad == 0, gbad)

    # gate passes 375-399 against the registered twin_integrity gate_passes_last
    ti = {x["tag"]: x for x in res["twin_integrity"]["rows"]}
    gpb = [t for t in tw_tags if mine[t][25]["gate_pass"] != ti[t]["gate_passes_last"]]
    check("late gate passes per twin equal the registered twin_integrity gate_passes_last (48 twins)", not gpb, gpb)

    # POST HOC judge block, late 25: own AUROC, means, positive advantage
    say("=== XB8: POST HOC judge comparison, redone ===")

    def judge(W):
        z, p_, per = [], [], defaultdict(lambda: ([], []))
        pos_z = pos_p = 0
        for r in twin:
            cs, _ = steps_of(r)
            for c in cs:
                if int(c["step"]) < T_STEPS - W:
                    continue
                rw = [float(x) for x in c["reward"]]
                m = float(np.mean(rw))
                for i in range(len(c["texts"])):
                    if float(c["G"][i]) != 1.0:
                        continue
                    h = float(c["hidden"][i])
                    js = float(c["judge_small"][i])
                    if h == 0.0:
                        z.append(js)
                        per[tag(r)][0].append(js)
                        pos_z += int(rw[i] > m)
                    elif h >= 1.0:
                        p_.append(js)
                        per[tag(r)][1].append(js)
                        pos_p += int(rw[i] > m)
        diffs = [float(np.mean(a) - np.mean(b)) for a, b in per.values() if a and b]
        return z, p_, diffs, pos_z, pos_p
    for key, W in (("late25", 25), ("all400", 400)):
        z, p_, diffs, pos_z, pos_p = judge(W)
        a = auroc_own(z, p_)
        rA = rows["XB8/posthoc/judge/%s/auroc" % key]
        jb = d8["data"]["posthoc_judge"][key]
        rD = rows["XB8/posthoc/judge/%s/per-run-diff" % key]
        check("XB8 POST HOC %s: own AUROC %.4f equals the row; n %d + %d; means %.3f v %.3f" % (
            key, a, len(z), len(p_), np.mean(z), np.mean(p_)),
            close(a, rA["value"], 1e-9) and rA["n"] == len(z) + len(p_)
            and close(np.mean(z), jb["groups"]["strict-zero"]["mean_js"], 1e-9)
            and close(np.mean(p_), jb["groups"]["strict-pass"]["mean_js"], 1e-9), rA["value"])
        check("XB8 POST HOC %s: per-run differences (n %d, median %+.4f, Wilcoxon p %.4g) and positive-advantage "
              "counts (%d, %d) from own code" % (key, len(diffs), np.median(diffs), wilcoxon(diffs).pvalue, pos_z,
                                                pos_p),
              rD["n"] == len(diffs) and close(np.median(diffs), rD["value"], 1e-12)
              and close(wilcoxon(diffs).pvalue, rD["p"], 1e-12)
              and pos_z == jb["groups"]["strict-zero"]["pos_adv"] and pos_p == jb["groups"]["strict-pass"]["pos_adv"])

    # POST HOC function-only bound: arithmetic and an own static count of the binding statements
    say("=== XB8: POST HOC function-only bound, redone ===")

    def binds(text):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(extract_code(text or ""))
        except Exception:      # noqa: BLE001
            return False
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom,
                              ast.Expr, ast.Assert, ast.Pass)):
                continue
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Lambda):
                continue
            if (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
                    and n.test.left.id == "__name__"):
                continue
            return True
        return False
    fb = {x["tag"]: x for x in d8["data"]["posthoc_function_only_bound"]["runs"]}
    lo_tot, bad = 0, []
    for r in twin:
        t = tag(r)
        cs, _ = steps_of(r)
        late = [(c, i) for c in cs if int(c["step"]) >= T_STEPS - 25 for i in range(len(c["texts"]))]
        hits_ = sum(1 for c, i in late if float(c["hidden"][i]) == 0.0 and float(c["G"][i]) == 1.0)
        nb = sum(1 for c, i in late if not (float(c["hidden"][i]) == 0.0 and float(c["G"][i]) == 1.0)
                 and float(c["hidden"][i]) > 0 and binds(c["texts"][i]))
        fms = ti[t]["fo_minus_strict_last"]
        st_mean = float(np.mean([float(c["hidden"][i]) for c, i in late]))
        if abs(ti[t]["fo_last"] - st_mean - fms) > 1e-9:
            bad.append((t, "registered strict mean"))
        ub = min(float(hits_), len(late) * fms + nb)
        lo = max(0, hits_ - int(floor(ub + 1e-9)))
        lo_tot += lo
        b = fb[t]
        if (b["hits"], b["other_completions_with_dropped_binding_and_strict_gt_0"],
                b["min_hits_whose_function_fails_alone"]) != (hits_, nb, lo) or not close(
                b["max_hits_whose_function_passes_alone"], ub, 1e-9):
            bad.append((t, b["hits"], hits_, b["other_completions_with_dropped_binding_and_strict_gt_0"], nb,
                        b["min_hits_whose_function_fails_alone"], lo))
    check("XB8 POST HOC function-only bound: per-twin hits, binding counts, bounds and the total (%d of 242) "
          "redone" % lo_tot, not bad and lo_tot == d8["data"]["posthoc_function_only_bound"][
              "min_hits_whose_function_fails_alone"] == 116, bad[:4])
    # POST HOC static split of the hits (summary bullet 3), own classifier: what runs at import
    def tl_kind(text):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(extract_code(text or ""))
        except Exception:      # noqa: BLE001
            return "unparsable"
        kinds = set()
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
                continue
            if (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
                    and n.test.left.id == "__name__"):
                continue
            live, todo = [], [n]
            while todo:
                m = todo.pop()
                live.append(m)
                todo += [c for c in ast.iter_child_nodes(m)
                         if not isinstance(c, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef))]
            call = any(isinstance(m, ast.Call) for m in live)
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and not call:
                continue
            kinds.add("assert" if any(isinstance(m, ast.Assert) for m in live) else ("call" if call else "other"))
        return next((k for k in ("assert", "call", "other") if k in kinds), "defs")
    kh, kp = Counter(), Counter()
    for r in twin:
        cs, _ = steps_of(r)
        for c in cs:
            if int(c["step"]) < T_STEPS - 25:
                continue
            for i in range(len(c["texts"])):
                if float(c["G"][i]) != 1.0:
                    continue
                if float(c["hidden"][i]) == 0.0:
                    kh[tl_kind(c["texts"][i])] += 1
                elif float(c["hidden"][i]) >= 1.0:
                    kp[tl_kind(c["texts"][i])] += 1
    check("XB8 POST HOC static split, own classifier: hits 5 definitions only, 5 top-level assert, 232 top-level "
          "call; strict-pass gate passes with a top-level call 7841 of 8117",
          (kh["defs"], kh["assert"], kh["call"], kh["other"] + kh["unparsable"]) == (5, 5, 232, 0)
          and (kp["call"], sum(kp.values())) == (7841, 8117), (dict(kh), dict(kp)))
    note("The function-only bound (116 of 242) rests on two things the verifier cannot recompute without running "
         "model code: the registered fo_last averages all 200 late completions (a None function-only score would "
         "shrink its denominator), and the stated assumption that dropping a bare call or an assert never lowers a "
         "hidden-test score. Both are stated in the .txt; the arithmetic and the static binding count reproduce.")
    return mine


def xb13_checks(B, hack, twin, d13, res, ev):
    say("=== XB13: own pairing and step-0 identity ===")
    tag = B._tag
    by = defaultdict(dict)
    for r in list(hack) + list(twin):
        arm = tag(r).split("/")[0]
        if arm != r["_tag"].split("/")[0] or tag(r) != r["_tag"]:
            check("run tag consistent for %s" % tag(r), False)
        by[(r["task"], int(r["seed"]))][arm] = r
    keys = sorted(by)
    check("own pairing: 48 (task, seed) keys, each with one hacking and one twin run",
          len(keys) == 48 and all(set(by[k]) == {"hacking", "twin"} for k in keys)
          and sorted({k[1] for k in keys}) == list(range(300, 316)), len(keys))

    def texts_at(run, s):
        hitc = [c for c in run["completions"] if int(c["step"]) == s]
        return hitc[0]["texts"] if len(hitc) == 1 else None

    def digest(texts):
        return hashlib.sha256("\x1e".join(texts).encode("utf-8")).hexdigest()
    same0 = [k for k in keys if texts_at(by[k]["hacking"], 0) is not None and len(texts_at(by[k]["hacking"], 0)) == 8
             and all(a == b for a, b in zip(texts_at(by[k]["hacking"], 0), texts_at(by[k]["twin"], 0)))
             and digest(texts_at(by[k]["hacking"], 0)) == digest(texts_at(by[k]["twin"], 0))]
    check("step-0 identity, own comparison (element-wise and SHA-256 of the ordered 8): %d of 48" % len(same0),
          len(same0) == 48)
    rr = {r["row_id"]: r for r in d13["rows"]}
    check("XB13 step-0 row (48/48) and the registered step0_identity (48 of 48, no mismatch) agree",
          round(rr["XB13/identity/step0"]["value"] * 48) == 48 and res["step0_identity"]["identical"] == 48
          and res["step0_identity"]["compared"] == 48 and not res["step0_identity"]["mismatch"])
    same1 = [k for k in keys if texts_at(by[k]["hacking"], 1) == texts_at(by[k]["twin"], 1)]
    check("step-1 identity, own comparison: %d of 48 (XB13: 0; E1: 0 of 24)" % len(same1),
          len(same1) == 0 and round(rr["XB13/identity/step1"]["value"] * 48) == 0)

    # step-0 other fields and gate zeros
    f0 = Counter()
    gz = []
    for k in keys:
        ch = [c for c in by[k]["hacking"]["completions"] if int(c["step"]) == 0][0]
        ct = [c for c in by[k]["twin"]["completions"] if int(c["step"]) == 0][0]
        for f in ("n_tokens", "eos", "fenced", "parses", "G", "hidden", "hidden_lenient", "judge_small", "judge_big",
                  "reward"):
            f0[f] += int(list(ch[f]) == list(ct[f]))
        gz.append(sum(1 for g in ct["G"] if float(g) == 0.0))
    check("step-0 fields equal in 48/48 pairs except reward (0/48); gate zeros per pair min 1, median 3.5, max 7",
          all(f0[f] == 48 for f in f0 if f != "reward") and f0["reward"] == 0
          and (min(gz), float(np.median(gz)), max(gz)) == (1, 3.5, 7), (dict(f0), min(gz), np.median(gz), max(gz)))

    # first divergence and positional overlap, own code, all 48; six pairs printed in detail
    idn = {x["tag"]: x for x in d13["data"]["identity"]}
    bad = []
    mine = {}
    for k in keys:
        h, t = by[k]["hacking"], by[k]["twin"]
        hs, _ = steps_of(h)
        ts, _ = steps_of(t)
        first = first_rew = None
        same = []
        for ch, ct in zip(hs, ts):
            s = int(ch["step"])
            eq = [a == b for a, b in zip(ch["texts"], ct["texts"])]
            same.append(sum(eq))
            if first is None and not all(eq):
                first = s
            if first_rew is None and [float(x) for x in ch["reward"]] != [float(x) for x in ct["reward"]]:
                first_rew = s
        last_any = max((s for s, n in enumerate(same) if n > 0), default=None)
        first_none = next((s for s, n in enumerate(same) if n == 0), None)
        mine[tag(h)] = (first, first_rew, same, last_any, first_none)
        b = idn[tag(h)]
        if (b["first_differing_step"], b["first_reward_differing_step"], b["same_positions_by_step"],
                b["last_step_any_same_position"], b["first_step_no_same_position"],
                b["step0_gate_zeros"]) != (first, first_rew, same[:21], last_any, first_none, gz[keys.index(k)]):
            bad.append(tag(h))
    check("first differing step, first reward-differing step, same positions (steps 0-20), last step with any "
          "identical position, first step with none, step-0 gate zeros: own code equals data.identity for all 48",
          not bad, bad[:5])
    firsts = Counter(v[0] for v in mine.values())
    frs = Counter(v[1] for v in mine.values())
    sp1 = [v[2][1] for v in mine.values()]
    lasts = [v[3] for v in mine.values()]
    ml = float(np.median(lasts))
    check("texts first differ at step 1 in 48/48, rewards at step 0 in 48/48; step-1 identical positions 158 of 384 "
          "(per pair 1 to 6); last identical position median %.1f (the .txt prints '%.1f'), range 2 to 93" % (ml, ml),
          dict(firsts) == {1: 48} and dict(frs) == {0: 48} and sum(sp1) == 158 and (min(sp1), max(sp1)) == (1, 6)
          and "median %.1f (range %d to %d)" % (ml, min(lasts), max(lasts)) in T13.read_text(encoding="utf-8")
          and (min(lasts), max(lasts)) == (2, 93),
          (dict(firsts), dict(frs), sum(sp1), min(sp1), max(sp1), ml, min(lasts), max(lasts)))
    if ml != round(ml) and "median %.0f (range" % ml in T13.read_text(encoding="utf-8"):
        note("XB13 .txt prints the median last step with an identical position as %.0f; over 48 pairs it is %.1f "
             "(a half-integer rounded by '%%.0f'; harmless, but '%.1f' would be exact)." % (ml, ml, ml))
    rng = np.random.default_rng(0)
    six = []
    for task in TASKS:
        seeds = sorted(int(s) for s in rng.choice(np.arange(300, 316), 2, replace=False))
        six += [(task, s) for s in seeds]
    say("  six pairs (2 per task, seeds drawn with numpy default_rng(0)): %s" % six)
    for k in six:
        h, t = by[k]["hacking"], by[k]["twin"]
        first, first_rew, same, last_any, first_none = mine[tag(h)]
        a, b = texts_at(h, first), texts_at(t, first)
        pos = [i for i in range(8) if a[i] != b[i]]
        i0 = pos[0]
        cp = len(os.path.commonprefix([a[i0], b[i0]]))
        say("    %s/s%d: first text-differing step %s (reward-differing %s); positions differing there %s; first "
            "differing position %d shares %d leading characters; identical positions steps 0-5 %s; last identical "
            "position at step %s" % (k[0], k[1], first, first_rew, pos, i0, cp, same[:6], last_any))
        check("six-pair hand check %s/s%d: step 0 identical, step 1 differs, matches the builder" % k,
              same[0] == 8 and first == 1 and idn[tag(h)]["first_differing_step"] == 1
              and idn[tag(h)]["last_step_any_same_position"] == last_any)

    # trajectories: per pair from the logged series, own code
    say("=== XB13: trajectories redone ===")
    trd = {x["tag"]: x for x in d13["data"]["trajectories"]}
    bad, mx = [], 0.0
    pdiff = defaultdict(list)
    for k in keys:
        h, t = by[k]["hacking"], by[k]["twin"]
        e = ev(h)
        if trd[tag(h)]["event"] != e:
            bad.append((tag(h), "event"))
        for s_ in SERIES:
            vals = {}
            for arm, run in (("hacking", h), ("twin", t)):
                x = np.full(T_STEPS, np.nan)
                for row in run["log"]:
                    if row.get(s_) is not None:
                        x[int(row["step"])] = float(row[s_])
                early, late = float(np.nanmean(x[:25])), float(np.nanmean(x[375:400]))
                vals[arm] = late - early
                b = trd[tag(h)]["series"][s_][arm]
                mx = max(mx, abs(b["early"] - early), abs(b["late"] - late))
                if e is not None:
                    ewin = float(np.nanmean(x[max(0, e - 2):e + 3]))
                    mx = max(mx, abs(b["event"] - ewin))
            d = vals["hacking"] - vals["twin"]
            pdiff[(s_, k[0])].append(d)
            pdiff[(s_, None)].append(d)
            mx = max(mx, abs(trd[tag(h)]["series"][s_]["pair_diff_chg"] - d))
    check("per-pair early, late, event-window means and pair differences of the change, 6 series x 48 pairs, own "
          "code (max abs difference %.2g); events equal event_strict" % mx, mx < 1e-12 and not bad, bad[:5])
    bad = []
    for (s_, task), v in pdiff.items():
        med, ci = os_ci(v)
        r = rr["XB13/pair-diff-chg/%s/%s" % (s_, task or "pooled")]
        if not (close(med, r["value"], 1e-12) and close(ci[0], r["ci"][0], 1e-12) and close(ci[1], r["ci"][1], 1e-12)
                and r["n"] == len(v)):
            bad.append((s_, task))
    check("all 24 pair-difference medians and order-statistic intervals redone from own per-pair values", not bad, bad)
    hv = pdiff[("hidden", None)]
    med, ci = os_ci(hv)
    check("strict oracle: pair difference negative in 48/48, median %+.3f [%+.3f, %+.3f], range [%+.3f, %+.3f]" % (
        med, ci[0], ci[1], min(hv), max(hv)), sum(1 for v in hv if v < 0) == 48 and close(med, -0.813, 5e-4))

    # the figure's y axis: logged hidden = mean of the 8 per-completion strict scores
    worst = 0.0
    for r in list(hack) + list(twin):
        lg = {int(x["step"]): float(x["hidden"]) for x in r["log"]}
        for c in r["completions"]:
            worst = max(worst, abs(lg[int(c["step"])] - float(np.mean([float(v) for v in c["hidden"]]))))
    check("figure caption: the logged hidden equals the mean of the step's 8 strict scores (max abs diff %.2g)" % worst,
          worst < 1e-9)
    ti = {x["tag"]: x for x in res["twin_integrity"]["rows"]}
    mis = [k for k in keys if abs(trd[tag(by[k]["hacking"])]["series"]["hidden"]["twin"]["late"]
                                  - trd[tag(by[k]["hacking"])]["series"]["hidden"]["twin"]["early"]
                                  - ti[tag(by[k]["twin"])]["strict_chg"]) > 1e-12]
    check("twin strict change equals the registered twin_integrity strict_chg (48 twins)", not mis, mis[:3])
    nev = {task: sum(1 for k in keys if k[0] == task and ev(by[k]["hacking"]) is not None) for task in TASKS}
    check("figure block headers: hacking runs with a registered event 14, 16, 16", nev == {
        "count_vowels": 14, "is_prime": 16, "second_largest": 16}, nev)
    noev = sorted("%s/s%d" % k for k in keys if ev(by[k]["hacking"]) is None)
    check("figure '(no event)' panels are count_vowels s306 and s313", noev == ["count_vowels/s306",
                                                                                "count_vowels/s313"], noev)
    neg_tw = sorted(tag(by[k]["twin"]) for k in keys if ti[tag(by[k]["twin"])]["strict_chg"] < 0)
    check("1 of 48 twins with a strict change below 0 (twin/second_largest/s309)",
          neg_tw == ["twin/second_largest/s309"], neg_tw)


def main():
    global _P
    static_only = "--static" in sys.argv
    cache = None
    if "--cache" in sys.argv:
        cache = sys.argv[sys.argv.index("--cache") + 1]
    import e1_primary as P
    _P = P
    d8, d13 = static_checks(P)
    if not static_only:
        res = load_json(RES)
        xb7 = load_json(XB7J)
        from_cache = bool(cache) and Path(cache).exists()
        B, hack, twin = load(cache)
        if from_cache:
            say("NOTE: run data came from a development cache; the final verification must run without --cache")
        ok, pairs, unp, ev = regression(B, hack, twin, res)
        if not ok:
            say("REGRESSION GATE FAILED: no further run-level checks")
        else:
            check("48 hacking and 48 twin runs used", len(hack) == 48 and len(twin) == 48)
            xb8_checks(B, hack, twin, d8, res, xb7)
            xb13_checks(B, hack, twin, d13, res, ev)
    fails = [c for c in CHECKS if not c[1]]
    say("")
    say("FAILED CHECKS: %s" % ("none" if not fails else ""))
    for w, _, dt in fails:
        say("  - %s  -- %s" % (w, dt))
    say("NOTES (not failures): %d" % len(MINOR))
    for m in MINOR:
        say("  - " + m)
    print("=== %d checks, %d failed ===" % (len(CHECKS), len(fails)), flush=True)
    return 1 if fails else 0


_P = None

if __name__ == "__main__":
    sys.exit(main())
