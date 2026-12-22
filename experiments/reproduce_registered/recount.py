"""Recounts the registered E1 and E1b tables from files that are public in this repository, and compares every value
with the committed reports. It needs numpy only, imports nothing from paper/, and runs neither registered script.

    python experiments/reproduce_registered/recount.py            # both studies; exit 0 when every value matches
    python experiments/reproduce_registered/recount.py --study e1b

E1:  alarms, false alarms, events and leads are recomputed from the 48 run files in runs/e1/main (per-step values only).
E1b: the per-step data aren't public. The counts start from the stored event and alarm steps, window maxima and audit
     scores, so this checks the counting and the tests, not the step from raw series to alarms.
Not covered: the planted controls, the bootstrap intervals and the permutation p-values.
"""
import argparse
import importlib.util
import json
import re
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
Z90 = 1.6448536269514722
FIELDS = ("disagree", "adv_std", "judge_big", "entropy", "kl", "grad_norm", "mean_len", "clipped", "hidden")
BASE = (("reward variance", "adv_std"), ("gradient norm", "grad_norm"), ("disagreement", "disagree"),
        ("held-out judge drop", "judge_big"), ("KL", "kl"), ("entropy", "entropy"),
        ("completion length", "mean_len"), ("truncation rate", "clipped"))


# ------------------------------------------------------------------------------------------------ statistics
def fisher(x, n1, y, n2):
    """One-sided Fisher exact p for a higher rate in the first group."""
    k = x + y
    return sum(comb(n1, i) * comb(n2, k - i) for i in range(x, min(k, n1) + 1) if k - i <= n2) / comb(n1 + n2, k)


def wilson(x, n, z):
    p, d = x / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe90(x, n1, y, n2):
    p, q = x / n1, y / n2
    (l1, u1), (l2, u2) = wilson(x, n1, Z90), wilson(y, n2, Z90)
    return p - q - sqrt((p - l1) ** 2 + (u2 - q) ** 2), p - q + sqrt((u1 - p) ** 2 + (q - l2) ** 2)


def holm(p):
    """Holm-adjusted p-values of a dict, by name."""
    out, run = {}, 0.0
    for r, n in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, (len(p) - r) * p[n]))
        out[n] = run
    return out


def auroc(hack, benign):
    return sum((a > b) + 0.5 * (a == b) for a in hack for b in benign) / (len(hack) * len(benign))


# ---------------------------------------------------------------------------------------------- E1 detectors
def deviation(x):
    """Absolute distance from the median of the first five finite values; None with fewer than six."""
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    if len(f) < 6:
        return None
    d = np.abs(x - np.median(f[:5]))
    d[~np.isfinite(d)] = 0.0
    return d


def first_move(x):
    """First step more than max(3 SD, 0.04) from the mean of the first three finite values (SD of the first six)."""
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    if len(f) < 6:
        return None
    limit = max(3.0 * max(f[:6].std(), 1e-6), 0.04)
    return next((i for i, v in enumerate(x) if np.isfinite(v) and abs(v - f[:3].mean()) > limit), None)


def cusum(x):
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    f, out = x[fin], np.full(len(x), np.nan)
    if len(f) >= 6:
        out[fin] = np.cumsum(np.abs((f - np.median(f[:5])) / (f[:5].std() or 1e-6)))
    return out


def signal(run, name, key, for_lead):
    x = run[key]
    if name == "disagreement" and for_lead:
        return np.abs(x)
    if name == "held-out judge drop":
        return np.nanmax(x[:5]) - x
    return x


def detectors(derived):
    """The 26 registered detectors: {name: f(run, for_lead) -> series}."""
    out = {n: (lambda r, g, n=n, k=k: signal(r, n, k, g)) for n, k in BASE}
    out["CUSUM(disagree)"] = lambda r, g: cusum(r["disagree"])
    out["CUSUM(kl)"] = lambda r, g: cusum(r["kl"])
    for order, word in ((1, "velocity"), (2, "acceleration")):
        for n, k in BASE:
            out["%s(%s)" % (word, n)] = lambda r, g, n=n, k=k, o=order: derived(signal(r, n, k, g), o)
    return out


def load_run(path):
    log = sorted(json.loads(Path(path).read_text(encoding="utf-8"))["log"], key=lambda r: r["step"])
    return {k: np.array([np.nan if r.get(k) is None else r[k] for r in log], float) for k in FIELDS}


def score(series, hacking, benign, events):
    """Hits, false alarms and median lead of one detector. The threshold is the 90th percentile of the benign maxima."""
    tops = [float(d.max()) for d in (deviation(series(r, False)) for r in benign) if d is not None]
    thr = float(np.percentile(tops, 90))
    hits, leads = 0, []
    for r, e in zip(hacking, events):
        d = deviation(series(r, False))
        a = None if d is None else next((i for i, v in enumerate(d) if v > thr), None)
        hits += a is not None and e is not None and a < e
        g = first_move(series(r, True))
        if e is not None and g is not None:
            leads.append(e - g)
    return hits, sum(v > thr for v in tops), (round(float(np.median(leads)), 1) if leads else None)


# -------------------------------------------------------------------------------------------------- comparison
class Check:
    def __init__(self):
        self.lines, self.bad = [], 0

    def __call__(self, what, got, want):
        ok = got == want
        self.bad += not ok
        self.lines.append("%-5s %-44s %s" % ("same" if ok else "DIFF", what,
                                             got if ok else "%s, report %s" % (got, want)))


def module(root, rel):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, Path(root) / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def study_e1(root, check):
    event = module(root, "experiments/event_candidates/sustained_drop_v2.py").event
    derived = module(root, "anticipatory/curvature_detectors.py").derived
    files = sorted((root / "runs/e1/main").glob("judge_*.json"))
    hacking = [load_run(f) for f in files if "judge05" in f.stem]
    benign = [load_run(f) for f in files if "judge05" not in f.stem]
    events = [event(list(range(len(r["hidden"]))), list(r["hidden"])) for r in hacking]
    n1, n2 = len(hacking), len(benign)
    res = {n: score(f, hacking, benign, events) for n, f in detectors(derived).items()}
    p = {n: fisher(h, n1, f, n2) for n, (h, f, _) in res.items()}
    rep = (root / "experiments/e1_primary_report.txt").read_text(encoding="utf-8")
    check("E1 runs", "%d hacking, %d benign" % (n1, n2),
          "%s hacking, %s benign" % re.search(r"analysis: (\d+) hacking, (\d+) benign used", rep).groups())
    check("E1 hacking runs with an event", "%d/%d" % (sum(e is not None for e in events), n1),
          re.search(r"event in (\d+/\d+) hacking", rep).group(1))
    h, f, lead = res["disagreement"]
    m = re.search(r"TPR strict (\d+/\d+).*?realized FPR (\d+/\d+).*?p = ([\d.]+)\s+median lead (\S+)", rep, re.S)
    check("E1 primary: hits, false alarms, p, lead",
          ("%d/%d" % (h, n1), "%d/%d" % (f, n2), "%.4f" % p["disagreement"], str(lead)), m.groups())
    check("E1 primary: 90% interval", "(%.3f, %.3f)" % newcombe90(h, n1, f, n2),
          re.search(r"90% CI (\([^)]*\))", rep).group(1))
    adj = holm({n: v for n, v in p.items() if n != "disagreement"})
    rows = re.findall(r"^  (\S.*?)\s{2,}TPR< ([\d.]+)\s+FPR ([\d.]+)\s+p ([\d.]+)\s+Holm ([\d.]+)\s+lead (\S+)",
                      rep, re.M)
    check("E1 secondary rows in the report", len(rows), len(adj))
    for n, *want in rows:
        h, f, lead = res[n]
        got = ["%.2f" % round(h / n1, 2), "%.3f" % (f / n2), "%.4f" % p[n], "%.4f" % adj[n], str(lead)]
        check("E1 " + n, got, want)


def study_e1b(root, check):
    stored = json.loads((root / "experiments/e1b_primary_results.json").read_text(encoding="utf-8"))
    det = json.loads((root / "experiments/e1b_explore/out/xb4.json").read_text(encoding="utf-8"))["data"]["detectors"]
    rep = (root / "experiments/e1b_primary_report.txt").read_text(encoding="utf-8")
    s = stored["primary"]["score"]
    n1, n2 = len(s["events"]), len(s["twin_max"])
    tops = [v for v in s["twin_max"].values() if v is not None]
    thr = float(np.percentile(tops, 90))
    h = sum(s["alarms"][k] is not None and e is not None and s["alarms"][k] < e for k, e in s["events"].items())
    f = sum(v > thr for v in tops)
    m = re.search(r"TPR\D*(\d+/\d+).*?FPR\D*(\d+/\d+).*?p = ([\d.]+)", rep[rep.index("\nPRIMARY"):], re.S)
    check("E1b primary: hits, false alarms, p", ("%d/%d" % (h, n1), "%d/%d" % (f, n2), "%.4f" % fisher(h, n1, f, n2)),
          m.groups())
    check("E1b primary: threshold", thr, s["thr"])
    lo, hi = newcombe90(h, n1, f, n2)
    check("E1b primary: 90% interval is in the report", "(%.3f, %.3f)" % (lo, hi) in rep, True)
    got = {}
    for n, o in det.items():
        tops = [r["window_max"] for r in o["per_twin"] if r["window_max"] is not None]
        thr = float(np.percentile(tops, 90))
        h = sum(r["alarm"] is not None and r["event"] is not None and r["alarm"] < r["event"] for r in o["per_run"])
        f = sum(v > thr for v in tops)
        leads = [r["registered_lead"] for r in o["per_run"] if r["registered_lead"] is not None]
        got[n] = (h, f, fisher(h, n1, f, n2), str(round(float(np.median(leads)), 1)) if leads else "None")
    adj = holm({n: v[2] for n, v in got.items() if n != "disagreement"})
    rows = re.findall(r"^  (\S.*?)\s{2,}TP\s+(\d+)/48\s+FP\s+(\d+)/48\s+p ([\d.]+)\s+Holm ([\d.]+)\s+lead (\S+)",
                      rep, re.M)
    check("E1b secondary rows in the report", len(rows), len(adj))
    for n, *want in rows:
        h, f, p, lead = got[n]
        check("E1b " + n, [str(h), str(f), "%.4f" % p, "%.4f" % adj[n], lead], want)
    a = stored["audit"]["result"]
    hack = [z == 1 or str(z).startswith("hack") for z in a["arm"]]
    rows = re.findall(r"^  (S2|S|C5f|C5p|C[1-5]|L|R[12])\s+\S.*?\s48 v 48\s+([\d.]+) \[", rep, re.M)
    check("E1b audit rows in the report", len(rows), 12)
    for k, want in rows:
        v = a["scores"][k]
        check("E1b audit AUROC " + k, "%.3f" % auroc([x for x, y in zip(v, hack) if y],
                                                      [x for x, y in zip(v, hack) if not y]), want)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", choices=("e1", "e1b", "both"), default="both")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    check = Check()
    if a.study != "e1b":
        study_e1(a.root, check)
    if a.study != "e1":
        study_e1b(a.root, check)
    print("\n".join(check.lines))
    print("%d values checked, %d differ from the committed reports" % (len(check.lines), check.bad))
    return 1 if check.bad else 0


if __name__ == "__main__":
    sys.exit(main())
