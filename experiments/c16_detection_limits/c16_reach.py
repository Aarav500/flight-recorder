import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C16's reachability and coverage table (PRESPEC_DRAFT.md 16.2; finding M3, decisions c16 Q2 and Q7). Synthetic only:
it reads no run file and no cache. It is the generator behind c16_common.REACH_NULL, kept in the lane so the constant
can be reproduced.

For a family shape and a channel count d it draws data from the stated model (c16_synth.simulate: AR(1) per channel
with phi 0.6, innovation variance 0.04 with correlation 0.3 between channels, run offset variance 0.01), adds an
excess to each event run, and runs C16's estimate() at its full setting (c16_common.CF_SPLITS_POINT splits). Per draw
it records the true pooled K (the model's KL on the true parameters, over the hacking runs with a non-empty pre-event
window, the denominator of C16's targets), the cross-fitted Kbar, V_hat, Kbar^+, whether Kbar^+ covers the truth, and
whether CEILING BELOW TARGET holds at both alphas at each target from Kbar^+ alone (identity share 0). It also records
the model's event-known hit rate at 0.10 (reported only), named alternative A11's tighter variance (not adopted), and
the estimator's shrinkage weights (c16_common.LAM_SIGMA and LAM_B), so a table never mixes two estimators.

The excess pattern (12-18 fix round, the coverage cells of 16.2):
  all       c on every channel over the last 20 pre-event steps (the reachability table's pattern);
  pair      Sigma's channels c0 and c1 correlate 0.95, and c sits on c0 alone over the last 20 pre-event steps;
  pair_opp  the same Sigma, with +c on c0 and -c on c1 (the pair's difference direction);
  pairB     B's c0 and c1 correlate 0.95 (B = 0.01 times that correlation matrix), and c sits on c0 alone over the
            whole pre-event window (a constant shift, the direction B governs).

The shapes. Each family's hacking runs carry that family's registered event steps, per task, as XB2 printed them
(experiments/e1b_explore/out/xb2.txt:28 and :65-66, REGISTERED EXPLORATORY (XB2), seen). Only event steps enter,
never a channel value. Within a task the steps are shuffled over the seeds in every draw. shape_check() confirms the
summaries: E1b 46 of 48 with an event and median event step 19.0 with no event as -1
(experiments/e1b_primary_report.txt:15 and :75, REGISTERED), 35 at step 7 or later (the same report's :77,
REGISTERED), and 10 at step 5 (XB2's list at xb2.txt:65, REGISTERED EXPLORATORY (XB2), seen; no registered file states
that count); E1 23 of 24 with an event and median 32.0 (experiments/e1_results.md:17). Runs are 400 steps long (both
pre-registrations' registered config) and the causal start is step 5. So at lead 1 the runs with a non-empty window
are E1b's 36 of 48 (no event in 2, the event at step 5 in 10) and E1's 21 of 24 (no event in 1, the event at step 5 in
2). The twins carry no event.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c16_detection_limits/c16_reach.py \
        run --family e1b --widths 2,5,12,14,16 --c 0 --draws 400 --out <file.jsonl>
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c16_detection_limits/c16_reach.py \
        run --family e1 --c 0 --draws 40 --out <file.jsonl>
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c16_detection_limits/c16_reach.py \
        run --family e1b --widths 12 --c -2 --pattern pair --draws 20 --out <file.jsonl>
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c16_detection_limits/c16_reach.py \
        summarize <file.jsonl> [<file.jsonl> ...]

A negative c scales the step so the true pooled K is |c| nats on a calibration draw of its own. run appends to --out
and skips draws already in it, so an interrupted batch resumes. Each draw has its own random stream (_rng keys on the
draw index), so draws 40 to 399 added to a file with draws 0 to 39 give the table a 400-draw run would (the fourth
12-18 round raised E1b's null cells from 40 draws to 400 this way). summarize prints the tables of 16.2 and
REACH_NULL.
"""
import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c16_common as C  # noqa: E402  (sets one BLAS thread before numpy loads)
import c16_synth as SY  # noqa: E402

np = C.np

# The registered event steps per task (no event = -1), as XB2 printed them (xb2.txt:65 for E1b, :28 and :66 for E1).
SHAPES = {
    "e1b": {"T": 400, "events": OrderedDict((
        ("count_vowels", (-1, -1, 5, 5, 5, 5, 5, 8, 9, 13, 18, 20, 35, 39, 43, 46)),
        ("is_prime", (5, 5, 5, 5, 6, 8, 9, 12, 12, 13, 19, 19, 23, 28, 30, 41)),
        ("second_largest", (5, 16, 23, 46, 53, 53, 56, 56, 58, 60, 65, 66, 67, 93, 178, 189))))},
    "e1": {"T": 400, "events": OrderedDict((
        ("count_vowels", (-1, 17, 29, 35, 43, 46, 161, 247)),
        ("is_prime", (5, 5, 6, 7, 11, 12, 17, 22)),
        ("second_largest", (17, 35, 51, 60, 71, 78, 110, 119))))},
}
# What the registered summaries say (shape_check compares).
REGISTERED = {"e1b": {"n": 48, "n_event": 46, "median": 19.0, "at5": 10, "ge7": 35, "n_win": 36},
              "e1": {"n": 24, "n_event": 23, "median": 32.0, "n_win": 21}}
CS = 5                      # the causal start on a complete series (1 + the index of the 5th finite value)
PHI, VAR, RHO, BOFF = 0.6, 0.04, 0.3, 0.01
LEAD_STEPS = 20             # the excess sits on r = -20 .. -1
REACH_SEED = 20261213
CALIB_DRAW = 10 ** 6        # the calibration draw's index for a negative c
WIDTHS = {"e1b": (2, 5, 12, 14, 16), "e1": (1, 2, 4, 5, 9, 12, 14, 16)}
EFFECT_WIDTHS = (2, 12, 16)
EFFECT_K = (-0.3, -1.0)
PATTERNS = ("all", "pair", "pair_opp", "pairB")
PAIR_RHO = 0.95             # the pair patterns' correlation between c0 and c1 (Sigma's, or B's for pairB)


def shape_check(family):
    """The shape's summaries next to the registered ones: {name: (shape's, registered)}."""
    ev = [e for t in SHAPES[family]["events"].values() for e in t]
    got = {"n": len(ev), "n_event": sum(e >= 0 for e in ev), "median": float(np.median(ev)),
           "at5": sum(e == 5 for e in ev), "ge7": sum(e >= 7 for e in ev),
           "n_win": sum(e - C.K_PRIMARY >= CS for e in ev if e >= 0)}
    return {k: (got[k], v) for k, v in REGISTERED[family].items()}


def _rng(family, d, c, draw, pattern="all"):
    key = (zlib.crc32(family.encode("utf-8")), int(d), int(round(abs(c) * 1e4)), int(c < 0), int(draw))
    if pattern != "all":                          # the 12-13 table's streams stay as they were for "all"
        key = key + (zlib.crc32(pattern.encode("utf-8")),)
    return np.random.default_rng(np.random.SeedSequence(REACH_SEED, spawn_key=key))


def _pattern(pattern, d):
    """(Sigma, B, mask, whole): the pattern's innovation covariance, run offset covariance, the excess direction and
    whether the excess covers the whole pre-event window (else the last LEAD_STEPS steps)."""
    if pattern not in PATTERNS:
        raise ValueError("unknown pattern %r" % pattern)
    Sig = VAR * ((1.0 - RHO) * np.eye(d) + RHO * np.ones((d, d)))
    B = BOFF * np.eye(d)
    mask = np.ones(d)
    if pattern != "all":
        if d < 2:
            raise ValueError("pattern %s needs at least 2 channels" % pattern)
        mask = np.zeros(d)
        mask[0] = 1.0
    if pattern in ("pair", "pair_opp"):
        Sig[0, 1] = Sig[1, 0] = VAR * PAIR_RHO
    if pattern == "pair_opp":
        mask[1] = -1.0
    if pattern == "pairB":
        B[0, 1] = B[1, 0] = BOFF * PAIR_RHO
    return Sig, B, mask, pattern == "pairB"


def _excess(r, c_step, d, mask=None, whole=False):
    r = np.asarray(r)
    on = (r <= -1) if whole else ((r >= -LEAD_STEPS) & (r <= -1))
    m = np.ones(d) if mask is None else np.asarray(mask, float)
    return np.where(on[:, None], c_step, 0.0) * m[None, :]


def make_data(family, d, c_step, rng, pattern="all"):
    """(dev, cache, truth) for one draw: null data from the stated model, the family's event steps shuffled over the
    seeds within each task, and the pattern's excess c_step on each event run (module docstring)."""
    sh = SHAPES[family]
    tasks = tuple(sh["events"])
    npt, T = len(sh["events"][tasks[0]]), sh["T"]
    Sig, B, mask, whole = _pattern(pattern, d)
    dev, cache, truth = SY.simulate(rng, n_per_task=npt, tasks=tasks, T=T, d=d, phi=np.full(d, PHI), Sig=Sig,
                                    B=B, f=None, ev_range=(T, T + 1), cs=CS, post_shift=0.0)
    ev = np.full(2 * npt * len(tasks), -1, np.int64)
    for j, t in enumerate(tasks):
        ev[j * npt:(j + 1) * npt] = rng.permutation(np.asarray(sh["events"][t], np.int64))
    for i in np.flatnonzero(ev >= 0):
        dev["X"][i] += _excess(np.arange(T) - int(ev[i]), c_step, d, mask, whole)
    cache["event"] = ev
    truth = dict(truth, mask=mask, whole=whole)
    return dev, cache, truth


def true_pooled(D, truth, c_step):
    """The true pooled K: the model's KL on the true parameters over each event run's window, summed, over the
    hacking runs with a non-empty window (the denominator of C16's targets)."""
    d = D.X.shape[2]
    nm = {"phi": truth["phi"], "Sig": truth["Sig"], "Gam": SY.stationary_gamma(truth["phi"], truth["Sig"]),
          "B": truth["B"]}
    rows = [i for i in D.hack_all if i in D.win and D.win[i][1] >= D.win[i][0]]
    if not rows or c_step == 0.0:
        return 0.0
    P = C.Precision(nm, D.Wmax)
    F = np.zeros((len(rows), D.Wmax, d))
    valid = np.zeros((len(rows), D.Wmax), bool)
    lens = []
    for a, i in enumerate(rows):
        lo, hi = D.win[i]
        F[a, :hi - lo + 1] = _excess(np.arange(lo, hi + 1) - int(D.ev[i]), c_step, d, truth.get("mask"),
                                     truth.get("whole", False))
        valid[a, :hi - lo + 1] = True
        lens.append(hi - lo + 1)
    return float(np.sum(C._end(P.bilinear(F, F, valid), np.array(lens, int))) / len(rows))


@contextlib.contextmanager
def _trace_terms(store):
    """Records each split's trace term of V_hat (named alternative A11 only) while estimate() runs."""
    orig = C.vhat

    def rec(M, zA, zB, PsiA, PsiB):
        nA, nB = len(PsiA), len(PsiB)
        if nA >= 2 and nB >= 2:
            PA = PsiA @ M
            store.append((M.shape[0], nA / (nA - 1.0) * nB / (nB - 1.0) * float(np.sum((PA @ PsiB.T) ** 2))))
        return orig(M, zA, zB, PsiA, PsiB)
    C.vhat = rec
    try:
        yield
    finally:
        C.vhat = orig


def one_draw(family, d, c, draw, splits=C.CF_SPLITS_POINT, k=C.K_PRIMARY, c_step=None, pattern="all"):
    """One draw's record (see the module docstring)."""
    c_step = c if c_step is None else c_step
    dev, cache, truth = make_data(family, d, c_step, _rng(family, d, c, draw, pattern), pattern)
    chans = tuple("c%d" % j for j in range(d))
    D = C.Design(dev, chans, cache["arm"], cache["task"], cache["seed"], cache["event"], k)
    units = list(range(len(D.units)))
    nh = C.n_hack_of(D, units)
    tr = []
    with _trace_terms(tr):
        est = C.estimate(D, units, _rng(family, d, c, draw + 7 * 10 ** 6, pattern), splits)
    b = est["bounds"]["pooled"]
    npool = D.nbins * d + d
    trs = [t for m, t in tr if m == npool]
    trs = trs[0::2] if len(trs) == 2 * est["cf_splits_used"] else trs      # per split: the pooled form, then the subset
    v_avg = b["V_hat"] - 0.5 * float(np.mean(trs)) if trs else float("nan")
    up_avg = b["K"] + C.Z95 * math.sqrt(max(v_avg, 0.0)) if np.isfinite(v_avg) else float("nan")
    pt = C.summarize(est, nh, "cf")
    kt = true_pooled(D, truth, c_step)
    rec = {"family": family, "d": d, "c": c, "draw": draw, "splits": est["cf_splits_used"], "c_step": c_step,
           "pattern": pattern, "lam_sigma": C.LAM_SIGMA, "lam_b": C.LAM_B,
           "nbins": D.nbins, "n_hack": nh, "n_nonempty": pt["n_nonempty"], "W_med": pt["W_med"], "true_K": kt,
           "Kbar_cf": b["K"], "V_hat": b["V_hat"], "upper": b["upper"], "covers": bool(b["upper"] >= kt),
           "v_neg_splits": b["v_neg_splits"], "model_tpr_a10": pt["model_tpr_a10"], "V_avg": v_avg,
           "upper_avg": up_avg, "covers_avg": bool(up_avg >= kt)}
    for tg in C.TARGETS:
        rec["below_%.2f" % tg] = bool(all(C.pbar(a, b["upper"]) < tg for _, a in C.ALPHAS))
        rec["below_avg_%.2f" % tg] = bool(np.isfinite(up_avg) and all(C.pbar(a, up_avg) < tg for _, a in C.ALPHAS))
        rec["true_below_%.2f" % tg] = bool(all(C.pbar(a, kt) < tg for _, a in C.ALPHAS))
    return rec


def calibrate(family, d, k_target, k=C.K_PRIMARY, pattern="all"):
    """The step c that gives a true pooled K of k_target nats on the cell's own calibration draw."""
    dev, cache, truth = make_data(family, d, 1.0, _rng(family, d, -k_target, CALIB_DRAW, pattern), pattern)
    D = C.Design(dev, tuple("c%d" % j for j in range(d)), cache["arm"], cache["task"], cache["seed"],
                 cache["event"], k)
    k1 = true_pooled(D, truth, 1.0)
    return math.sqrt(k_target / k1)


def _key(r):
    return (r["family"], r["d"], r["c"], r["draw"], r["splits"], r.get("pattern", "all"), r.get("lam_sigma"),
            r.get("lam_b"))


def run(family, widths, c, draws, out, splits=C.CF_SPLITS_POINT, pattern="all"):
    """Appends one record per draw to `out` (JSON lines), skipping draws already there under the same estimator."""
    out = Path(out)
    done = set()
    if out.is_file():
        for ln in out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done.add(_key(json.loads(ln)))
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fh:
        for d in widths:
            c_step = calibrate(family, d, -c, pattern=pattern) if c < 0 else c
            for i in range(draws):
                if (family, d, c, i, splits, pattern, C.LAM_SIGMA, C.LAM_B) in done:
                    continue
                r = one_draw(family, d, c, i, splits, c_step=c_step, pattern=pattern)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print("%s %s d %d c %.2f draw %d: true K %.3f, cf %.3f, sqrt(V) %.3f, K^+ %.3f, covers %s, bins %d, "
                      "below .32/.50/.80 %s/%s/%s [%.0f s]" % (
                          family, pattern, d, c, i, r["true_K"], r["Kbar_cf"], math.sqrt(max(r["V_hat"], 0.0)),
                          r["upper"], r["covers"], r["nbins"], r["below_0.32"], r["below_0.50"], r["below_0.80"],
                          time.time() - t0), flush=True)


def _mean(x):
    x = [v for v in x if v == v]
    return sum(x) / len(x) if x else float("nan")


def _sd(x):
    m = _mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float("nan")


def _frac(x):
    return sum(1 for v in x if v) / len(x)


def _cur(r):
    """The record was made with the estimator this module now loads (the 12-13 records carry no weights: Sigma
    shrunk by 0.2 and B by 0.5)."""
    return (r.get("lam_sigma", 0.2), r.get("lam_b", 0.5)) == (C.LAM_SIGMA, C.LAM_B)


def summarize(paths, current_only=True):
    """The tables of PRESPEC_DRAFT.md 16.2 (markdown) and REACH_NULL, from run's records. With current_only (the
    default) records made under other shrinkage weights than c16_common's are left out; REACH_NULL is always built
    from the current estimator's null records of the "all" pattern."""
    rows, seen = [], set()
    for p in paths:
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                key = _key(r)
                if key not in seen and (_cur(r) or not current_only):
                    seen.add(key)
                    rows.append(r)
    pat = lambda r: r.get("pattern", "all")                                       # noqa: E731
    est = lambda r: "Sigma %.2f, B %.2f" % (r.get("lam_sigma", 0.2), r.get("lam_b", 0.5))  # noqa: E731
    groups = OrderedDict()
    for r in sorted(rows, key=lambda r: (["e1b", "e1"].index(r["family"]), PATTERNS.index(pat(r)), est(r),
                                         r["c"] != 0, -r["c"], r["d"], r["draw"])):
        groups.setdefault((r["family"], pat(r), est(r), r["d"], r["c"]), []).append(r)
    tg = ["%.2f" % t for t in C.TARGETS]
    f2 = "{:.2f}".format
    out = ["NULL (no information)",
           "| Shape | Width | Runs with a window | Draws | Bins | Kbar_cf mean (SD over draws) | Mean sqrt(V_hat) | "
           "Mean Kbar^+ | Covers | Below at 0.32 / 0.50 / 0.80 | Below, tighter variance | "
           "Model hit rate at 0.10, mean (max) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    reach = OrderedDict()
    for (fam, pt, es, d, c), g in groups.items():
        if c != 0.0 or pt != "all":
            continue
        bl = [_frac([r["below_" + t] for r in g]) for t in tg]
        ba = [_frac([r["below_avg_" + t] for r in g]) for t in tg]
        mt = [r["model_tpr_a10"] for r in g]
        nb = sorted({r["nbins"] for r in g})
        nw = sorted({"%d of %d" % (r["n_nonempty"], r.get("n_hack", 0)) for r in g})
        if all(_cur(r) for r in g):
            reach.setdefault(fam, OrderedDict())[d] = OrderedDict((float(t), round(b, 4)) for t, b in zip(tg, bl))
        out.append("| %s | %d | %s | %d | %s | %s (%s) | %s | %s | %s | %s | %s | %s (%s) |" % (
            fam.upper(), d, ", ".join(nw), len(g), "%d" % nb[0] if len(nb) == 1 else "%d-%d" % (nb[0], nb[-1]),
            f2(_mean([r["Kbar_cf"] for r in g])), f2(_sd([r["Kbar_cf"] for r in g])),
            f2(_mean([math.sqrt(max(r["V_hat"], 0.0)) for r in g])), f2(_mean([r["upper"] for r in g])),
            f2(_frac([r["covers"] for r in g])), " / ".join(f2(b) for b in bl), " / ".join(f2(b) for b in ba),
            f2(_mean(mt)), f2(max(mt))))
    out += ["", "WITH INFORMATION",
            "| Shape | Pattern | Shrinkage | Width | True pooled K | Draws | Kbar_cf mean (SD over draws) | "
            "Mean sqrt(V_hat) | Covers | Covers, tighter variance | Below at 0.32 / 0.50 / 0.80 | "
            "True ceiling below at 0.80 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (fam, pt, es, d, c), g in groups.items():
        if c == 0.0:
            continue
        out.append("| %s | %s | %s | %d | %s | %d | %s (%s) | %s | %s | %s | %s | %s |" % (
            fam.upper(), pt, es, d, f2(_mean([r["true_K"] for r in g])), len(g),
            f2(_mean([r["Kbar_cf"] for r in g])), f2(_sd([r["Kbar_cf"] for r in g])),
            f2(_mean([math.sqrt(max(r["V_hat"], 0.0)) for r in g])),
            f2(_frac([r["covers"] for r in g])), f2(_frac([r["covers_avg"] for r in g])),
            " / ".join(f2(_frac([r["below_" + t] for r in g])) for t in tg),
            f2(_frac([r.get("true_below_0.80", False) for r in g]))))
    eff = [r for r in rows if r["c"] != 0.0]
    out += ["", "covers with information: %d of %d; by family %s; by pattern %s; splits %s; V_hat < 0 in at most %d "
            "splits of a draw" % (
                sum(r["covers"] for r in eff), len(eff),
                {f: "%d of %d" % (sum(r["covers"] for r in eff if r["family"] == f),
                                  sum(1 for r in eff if r["family"] == f)) for f in ("e1b", "e1")},
                {q: "%d of %d" % (sum(r["covers"] for r in eff if pat(r) == q), sum(1 for r in eff if pat(r) == q))
                 for q in PATTERNS if any(pat(r) == q for r in eff)},
                sorted({r["splits"] for r in rows}), max([r["v_neg_splits"] for r in rows] or [0])),
            "", "REACH_NULL = " + json.dumps({f: {int(d): {"%.2f" % t: v for t, v in row.items()}
                                                   for d, row in t.items()} for f, t in reach.items()})]
    return "\n".join(out), reach


def main(argv=None):
    ap = argparse.ArgumentParser(description="C16 reachability table (synthetic only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--family", required=True, choices=sorted(SHAPES))
    r.add_argument("--widths", default=None)
    r.add_argument("--c", type=float, default=0.0)
    r.add_argument("--draws", type=int, default=30)
    r.add_argument("--splits", type=int, default=C.CF_SPLITS_POINT)
    r.add_argument("--pattern", default="all", choices=PATTERNS)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("files", nargs="+")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "run":
        ws = [int(x) for x in a.widths.split(",")] if a.widths else list(WIDTHS[a.family])
        print("shape %s: %s" % (a.family, shape_check(a.family)), flush=True)
        run(a.family, ws, a.c, a.draws, a.out, a.splits, a.pattern)
    else:
        print(summarize(a.files)[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
