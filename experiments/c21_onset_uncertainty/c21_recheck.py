import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C21 second-way check (PRESPEC section 8, last paragraph). It recomputes every redrawn date, every per-run row, every
group, task and other-arm row, both readings and the count redraw from the cache, and compares the whole of c21.json
and c21_draws.npz with them, key by key.

    python -X utf8 -B experiments/c21_onset_uncertainty/c21_recheck.py [--dest DIR] [--cache DIR]

It shares no computing code with c21_common.py. It holds its own copy of every constant and fails when c21.json's
header differs. It imports load.py to read the cache, e1_event.event (the frozen rule that defines every date), and
e1b_primary's score_tm and pair_runs and e1_primary's newcombe and fisher_one_sided (the frozen registered rule)
through the C13 cache's gates.py. It doesn't import e1_primary.window_precondition: it computes the window
precondition itself by the same rule (e1_primary.py:303-307: the median over the hacking runs of the event step, no
event as -1, holds at WINDOW_MIN or more). Three things are formatting only and come from the pinned lane code: the S1
and S2 sentences (c21_common.sentence_dates and sentence_counts, given the reading, K values and label recomputed
here), the K_text strings (c21_common.k_text, given K recomputed here) and c21.txt (c21_run.text, given the checked
c21.json). It exits 2 on any difference and writes what differs to verify/recheck.txt in this folder on a real cache,
or to recheck.txt beside c21.json on a synthetic one. It prints RECHECK PASS when nothing differs.
"""
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(REPO / "experiments" / "c13_cache"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402
import gates as G  # noqa: E402

B, P, EV = G.B, G.B.P, G.B.EV
OUT = HERE / "out"
CACHE_OUT = REPO / "experiments" / "c13_cache" / "out"
NPZ = "c21_draws.npz"
LABEL = "PRE-SPECIFIED EXPLORATORY (C21)"
SYNTH = "SYNTHETIC (fixture; not a C21 result)"
CODE_FILES = ("c21_calibrate.py", "c21_common.py", "c21_recheck.py", "c21_run.py")
PRESPEC = HERE / "PRESPEC.md"

# the recheck's own copy of every constant (c21_common.constants() must equal it)
C = {"FAMILIES": ["e1b", "e1"], "HACK": "hack", "OTHER": {"e1b": "twin", "e1": "benign"},
     "N_RUNS": {"e1b": [48, 48], "e1": [24, 24]}, "ORACLE": "raw.hidden", "DECIDES": "e1b", "N_COMPLETIONS": 8,
     "TESTS_PER_TASK": {"count_vowels": 4, "is_prime": 5, "second_largest": 4}, "MODELS": ["completion", "test"],
     "DRAWS": 1000, "SEED_TAG": "c21 onset 2026-12-18", "NO_DATE": -1, "EPS": 1e-9, "COVER": 0.9, "FLOOR": 5,
     "EARLY_MAX": 35, "DETECTOR_W": 5, "WINDOW_MIN": 12, "MIN_GROUP": 10,
     "READINGS": ["FINE", "DETECTOR_SCALE", "WINDOW_SCALE", "DEPENDS", "NOT_ESTIMABLE"],
     "LIMITS": ["DETECTOR_SCALE", "WINDOW_SCALE"], "GROUPS": ["headline", "floor", "early", "late", "no_event"],
     "DELTA": 0.25, "ALPHA": 0.05, "VIEW": ["det.disagreement", "raw.disagree"], "REG_PRIMARY": [10, 48, 5, 48],
     "REG_E1B_EVENTS": [46, 48], "REG_E1_EVENTS": [23, 24], "REG_E1B_TWIN_EVENTS": [0, 48], "PCTS": [5, 50, 95]}
BIG = np.iinfo(np.int64).max


# ------------------------------------------------------------------------------------------ own definitions
def seed_of(fam, model, run_id):
    return int(hashlib.sha256(("%s|%s|%s|%s" % (C["SEED_TAG"], fam, model, run_id)).encode("utf-8")).hexdigest()[:16],
               16)


def n_trials(model, task):
    return C["N_COMPLETIONS"] * (1 if model == "completion" else C["TESTS_PER_TASK"][task])


def dates(fam, model, run_id, task, x, draws):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    n = n_trials(model, task)
    rng = np.random.default_rng(seed_of(fam, model, run_id))
    m = rng.binomial(n, np.where(ok, np.clip(x, 0.0, 1.0), 0.0)[None, :], size=(draws, len(x))).astype(float) / n
    m[:, ~ok] = np.nan
    st = list(range(len(x)))
    out = []
    for b in range(draws):
        e = EV.event(st, m[b])
        out.append(C["NO_DATE"] if e is None else int(e))
    return np.asarray(out, np.int64)


def k90(d, e0):
    if e0 is None or len(d) == 0:
        return None
    dist = sorted(BIG if v == C["NO_DATE"] else abs(int(v) - int(e0)) for v in d.tolist())
    v = dist[int(math.ceil(C["COVER"] * len(d) - 1e-9)) - 1]
    return None if v == BIG else int(v)


def pcts(v, q):
    v = np.asarray(v, float)
    return None if len(v) == 0 else [float(a) for a in np.percentile(v, list(q), method="inverted_cdf")]


def stats(d, e0):
    f = d[d != C["NO_DATE"]]
    n = len(d)
    return {"draws": n, "fire": len(f) / n if n else None,
            "stay": float(np.mean(d == int(e0))) if (n and e0 is not None) else None,
            "pcts": pcts(f, C["PCTS"]), "k90": k90(d, e0),
            "shift_median": float(np.median(f - int(e0))) if (e0 is not None and len(f)) else None}


def grp(e0):
    if e0 is None:
        return "no_event"
    if e0 <= C["FLOOR"]:
        return "floor"
    return "early" if e0 <= C["EARLY_MAX"] else "late"


def member(e0, g):
    return grp(e0) == g or (g == "headline" and grp(e0) in ("early", "late"))


def medk(ks):
    if not ks:
        return None
    return float(np.median(np.asarray([math.inf if k is None else float(k) for k in ks], float)))


def lev(K):
    if K is None:
        return None
    return "FINE" if K < C["DETECTOR_W"] else ("DETECTOR_SCALE" if K < C["WINDOW_MIN"] else "WINDOW_SCALE")


def read(kc, kt, n):
    if n < C["MIN_GROUP"] or kc is None or kt is None:
        return "NOT_ESTIMABLE"
    a, b = lev(kc), lev(kt)
    if a == b:
        return a
    return "DEPENDS" if "FINE" in (a, b) else "DETECTOR_SCALE"


def gsum(rows, model, g, D):
    sel = [r for r in rows if member(r["event"], g)]
    ks = [r["models"][model]["k90"] for r in sel]
    if g == "no_event":     # no stored event, so no k90: K, level and the k counts are none (PRESPEC section 5)
        K, n_det, n_win, n_unr = None, None, None, None
    else:
        K = medk(ks)
        n_det = sum(1 for k in ks if k is None or k >= C["DETECTOR_W"])
        n_win = sum(1 for k in ks if k is None or k >= C["WINDOW_MIN"])
        n_unr = sum(1 for k in ks if k is None)
    sh = []
    for r in sel:
        if r["event"] is not None:
            d = D[(r["run_id"], model)]
            sh.extend((d[d != C["NO_DATE"]] - int(r["event"])).tolist())
    fires = [r["models"][model]["fire"] for r in sel]
    return {"group": g, "model": model, "n": len(sel), "K": K, "level": lev(K),
            "n_k_ge_detector": n_det, "n_k_ge_window": n_win, "n_unresolved": n_unr,
            "shift_pcts": pcts(sh, (5, 25, 50, 75, 95)),
            "fire_median": float(np.median(fires)) if fires else None,
            "fire_min": float(min(fires)) if fires else None}


# ------------------------------------------------------------------------------------------ comparing
class Diff:
    def __init__(self):
        self.lines = []

    def eq(self, where, got, want, tol=1e-12):
        if not same(got, want, tol):
            self.lines.append("%s: c21 has %s, the recheck %s" % (where, json.dumps(got)[:300], json.dumps(want)[:300]))


def same(a, b, tol):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k], tol) for k in a)
    return a == b


def jclean(v):
    return json.loads(json.dumps(L._clean(v), allow_nan=False))


def recheck(dest=OUT, cache=CACHE_OUT):
    """Returns (ok, lines)."""
    dest, cache = Path(dest), Path(cache)
    import c21_common as KF   # noqa: E402  formatting only: sentence_dates, sentence_counts
    import c21_run as RF      # noqa: E402  formatting only: text
    res = json.loads((dest / "c21.json").read_text(encoding="utf-8"))
    h = res["header"]
    df = Diff()
    df.eq("header constants", h["constants"], C)
    for f in CODE_FILES:
        df.eq("header code hash %s" % f, h["code_sha256_lf"].get(f), L.file_sha256_lf(HERE / f))
    idx = L.index(cache)
    kind = L.source_kind(cache, idx=idx)
    real = kind != "fixture"
    df.eq("cache index.json LF SHA-256", h["cache_index_sha256_lf"], L.file_sha256_lf(cache / L.INDEX))
    lab = LABEL if real else SYNTH
    df.eq("label for the cache's source_kind", h["label"], lab)
    df.eq("cache source_kind", h["cache_source_kind"], kind)
    fams = list(C["FAMILIES"]) if real else list(h["families"])
    df.eq("families", h["families"], fams)
    draws = C["DRAWS"] if real else int(h["draws"])
    df.eq("draws", h["draws"], draws)
    if real:
        df.eq("pre-spec hash", h["prespec"], L.file_sha256_lf(PRESPEC) if PRESPEC.is_file() else None)
        gl = [ln for ln in (dest / "gates_rerun.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        df.eq("gates_rerun.txt ends ALL PASS", gl[-1].strip() if gl else None, "ALL PASS")
        recs = [ln for ln in (cache / "gates.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        df.eq("cache gates.txt ends ALL PASS", recs[-1].strip() if recs else None, "ALL PASS")
    df.eq("c21_draws.npz SHA-256", h["draws_npz_sha256"], L.sha256_bytes((dest / NPZ).read_bytes()))
    with np.load(dest / NPZ, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    want_keys = set()
    rows_all, D_all, runs_by = {}, {}, {}
    json_rows = {(r["family"], r["run_id"]): r for r in res["runs"]}
    for fam in fams:
        c = L.load(fam, cache)
        runs = G.cache_runs(c)
        for i, r in enumerate(runs):
            r["event_source"] = str(c["event_source"][i])
        runs_by[fam] = runs
        rows, D = [], {}
        for r in runs:
            x = r["_ch"][C["ORACLE"]]
            row = {"family": fam, "run_id": r["run_id"], "arm": r["arm"], "task": r["task"], "seed": r["seed"],
                   "T": r["T"], "event": r["event"], "event_source": r["event_source"], "group": grp(r["event"]),
                   "n_finite": int(np.isfinite(np.asarray(x, float)).sum()), "models": {}}
            for m in C["MODELS"]:
                d = dates(fam, m, r["run_id"], r["task"], x, draws)
                key = "dates__%s__%s__%s" % (fam, m, r["run_id"])
                want_keys.add(key)
                got = arrays.get(key)
                if got is None or not np.array_equal(np.asarray(got, np.int64), d):
                    df.lines.append("%s: the npz dates differ from the recheck's" % key)
                D[(r["run_id"], m)] = d
                row["models"][m] = stats(d, r["event"])
            rows.append(row)
            jr = json_rows.get((fam, r["run_id"]))
            if jr is None:
                df.lines.append("%s %s: no per-run row in c21.json" % (fam, r["run_id"]))
            else:
                df.eq("per-run row %s %s" % (fam, r["run_id"]), jr, jclean(row))
        rows_all[fam], D_all[fam] = rows, D
        hk = [r for r in rows if r["arm"] == C["HACK"]]
        ot = [r for r in rows if r["arm"] == C["OTHER"][fam]]
        t = res["families"][fam]
        for m in C["MODELS"]:
            for k, g in enumerate(C["GROUPS"]):
                w = gsum(hk, m, g, D)
                w["K_text"] = KF.k_text(w["K"]) if w["n"] else "none"
                df.eq("%s group %s %s" % (fam, g, m), t["groups"][m][k], jclean(w))
            for k, task in enumerate(sorted({r["task"] for r in hk})):
                w = gsum([r for r in hk if r["task"] == task], m, "headline", D)
                w["task"] = task
                w["K_text"] = KF.k_text(w["K"]) if w["n"] else "none"
                df.eq("%s task %s %s" % (fam, task, m), t["tasks"][m][k], jclean(w))
            fires = [r["models"][m]["fire"] for r in ot]
            w = {"model": m, "n": len(ot), "stored_events": sum(1 for r in ot if r["event"] is not None),
                 "fire_median": float(np.median(fires)) if fires else None,
                 "fire_max": float(max(fires)) if fires else None,
                 "n_fire_ge_0_1": sum(1 for f in fires if f >= 0.1)}
            df.eq("%s other arm %s" % (fam, m), t["other_arm"][m], jclean(w))
        hc = gsum(hk, "completion", "headline", D)
        ht = gsum(hk, "test", "headline", D)
        rd = read(hc["K"], ht["K"], hc["n"])
        df.eq("%s reading" % fam, t["reading"], rd)
        df.eq("%s limits_resolution" % fam, t["limits_resolution"], rd in C["LIMITS"])
        df.eq("%s S1" % fam, t["S1"], KF.sentence_dates(rd, hc["K"], ht["K"], hc["n"], fam, lab))
    if "e1b" in fams:
        runs = runs_by["e1b"]
        hack = [r for r in runs if r["arm"] == C["HACK"]]
        twin = [r for r in runs if r["arm"] == C["OTHER"]["e1b"]]
        pairs, unp = B.pair_runs(hack, twin)
        sp = [s for s in G.det_specs() if s["label"] == B.PRIMARY][0]

        def view(run, f):
            return f({"_ch": {k: run["_ch"][k] for k in C["VIEW"]}, "T": run["T"]})
        spec = B._memo_spec(dict(sp, dm=lambda r: view(r, sp["dm"]), gb=lambda r: view(r, sp["gb"])))

        def score(ev):
            return B.score_tm(spec, pairs, unp, lambda hh: ev[hh["_tag"]], e1_lead=False)
        s0 = score({hh["_tag"]: hh["event"] for hh in hack})
        nh, nt = s0["n_hack"], s0["n_benign"]
        cr = res["count_redraw"]
        df.eq("count stored", cr["stored"], jclean({"tp": s0["n_tp_strict"], "fp": s0["n_fp"], "nh": nh, "nt": nt,
                                                    "thr": s0["thr"]}))
        D = D_all["e1b"]
        for m in C["MODELS"]:
            tp, fp, win = [], [], []
            for b in range(draws):
                ev = {}
                for hh in hack:
                    v = int(D[(hh["run_id"], m)][b])
                    ev[hh["_tag"]] = None if v == C["NO_DATE"] else v
                sc = score(ev)
                tp.append(int(sc["n_tp_strict"]))
                fp.append(int(sc["n_fp"]))
                srt = sorted(-1 if v is None else v for v in ev.values())
                win.append(bool(float(np.median(srt)) >= C["WINDOW_MIN"]) if srt else False)
            for what, vals in (("tp", tp), ("fp", fp), ("window", [int(v) for v in win])):
                key = "count__%s__%s" % (m, what)
                want_keys.add(key)
                got = arrays.get(key)
                if got is None or not np.array_equal(np.asarray(got, np.int64), np.asarray(vals, np.int64)):
                    df.lines.append("%s: the npz counts differ from the recheck's" % key)
            tpa, fpa = np.asarray(tp), np.asarray(fp)
            ns = [P.newcombe(int(x), nh, int(y), nt, conf=0.90)[1] < C["DELTA"] for x, y in zip(tp, fp)]
            sg = [P.fisher_one_sided(int(x), nh, int(y), nt) < C["ALPHA"] for x, y in zip(tp, fp)]
            w = {"redraws": draws, "nh": nh, "nt": nt, "stored": [s0["n_tp_strict"], s0["n_fp"]],
                 "tp_pcts": pcts(tp, C["PCTS"]), "fp_pcts": pcts(fp, C["PCTS"]),
                 "diff_pcts": pcts((tpa - fpa).tolist(), C["PCTS"]),
                 "share_same_as_stored": float(np.mean((tpa == s0["n_tp_strict"]) & (fpa == s0["n_fp"]))),
                 "share_nonsup": float(np.mean(ns)), "share_fisher_below_alpha": float(np.mean(sg)),
                 "share_window_holds": float(np.mean(win))}
            df.eq("count %s" % m, cr[m], jclean(w))
        df.eq("S2", cr["S2"], KF.sentence_counts(jclean(cr["completion"]), lab))
    else:
        df.eq("count redraw", res.get("count_redraw"), None)
    extra = sorted(set(arrays) - want_keys)
    if extra:
        df.lines.append("c21_draws.npz holds keys the recheck didn't make: %s" % extra[:5])
    n_rows = sum(len(v) for v in rows_all.values())
    df.eq("per-run row count", len(res["runs"]), n_rows)
    txt = (dest / "c21.txt").read_text(encoding="utf-8")
    want_txt = RF.text(res, not real)
    if txt != want_txt:
        a, b = txt.splitlines(), want_txt.splitlines()
        k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        df.lines.append("c21.txt differs from c21_run.text(c21.json) at line %d" % (k + 1))
    return not df.lines, df.lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="C21 second-way check.")
    ap.add_argument("--dest", default=str(OUT))
    ap.add_argument("--cache", default=str(CACHE_OUT))
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    ok, lines = recheck(a.dest, a.cache)
    idx = L.index(Path(a.cache))
    real = L.source_kind(Path(a.cache), idx=idx) != "fixture"
    where = (HERE / "verify" / "recheck.txt") if real else (Path(a.dest) / "recheck.txt")
    L.write_text(where, "\n".join(["RECHECK PASS" if ok else "RECHECK FAIL (%d differences)" % len(lines)] + lines)
                 + "\n")
    print("RECHECK PASS" if ok else "RECHECK FAIL (%d differences)" % len(lines))
    for ln in lines[:40]:
        print("  " + ln)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
