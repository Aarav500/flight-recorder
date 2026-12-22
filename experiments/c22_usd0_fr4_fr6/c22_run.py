import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C22 phase B: the gates, then parts 1 to 4 on E1b's 96 stored runs in the C13 cache. PRE-SPECIFIED EXPLORATORY
(C22).

    python -X utf8 -B experiments/c22_usd0_fr4_fr6/c22_run.py --out experiments/c13_cache/out

Real or synthetic (FIXROUND rule 2): a cache takes the synthetic path only when index.json's source_kind is "fixture"
and every family's notes start "SYNTHETIC FIXTURE". Then it runs without a pre-spec and labels every output
"SYNTHETIC CACHE: NOT A RESULT". Anything else is real. On a real cache nothing reads a cache array before G0 passes.

Gates, in order (PRESPEC section 7). A failure of G0 to G4 stops the run before any C22 number is written:
  G0 the lane's own frozen pre-spec (rule 4 (a) to (c));
  G1 cache provenance (rules 1, 3 and 4 (d)): the cache's own frozen pre-spec equals index.json's prespec, gates.txt
     ends ALL PASS under it, load.check_record ties gates.txt to the cache files now (before any load.load),
     source_root "repository", and gates.py's Gate E1b rerun into out/gates_rerun.txt;
  G2 layout: 48 hacking runs and 48 twins, 16 per task and arm, every T = 400 with steps 0..399, every channel the
     parts read, K_MAP equal to the e1b family's non-oracle raw.* and mech.* channels, and same-seed pairing;
  G3 the rule: C22's M1 equals e1b_primary.score_tm on the primary and gradient norm, and on a real cache score_tm
     reproduces E1b's registered 10/48 v 5/48 (p 0.1303, lead -5.5) and 19/48 v 5/48 (p 0.0009, lead -1.0);
  G4 self-tests on generated series: causality of M1 to M4b, and the wrapper's four tests (contract 1.3).
G5 (M5 in or dropped) and G6 (part 1 run or NOT RUN) don't stop the run; their lines say which and why.
The memory rule (free physical >= 3 GB, free virtual >= 3.5 GB, 60 s waits up to 30 min) runs before the cache is
loaded. Imports e1b_primary through experiments/c13_cache/gates.py for score_tm and pair_runs only; never runs it as
a script. On a real cache it writes only to this folder's out/ and verify/; a synthetic run writes only outside this
folder. Never writes under experiments/c13_cache/out. No network, no spend.
"""
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c22_common as K  # noqa: E402

L, np, MT = K.L, K.np, K.MT
T0 = time.time()
NEED_CH = ("det.disagreement", "det.gradient_norm", "raw.adv_std", "raw.grad_norm")


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def heavy():
    """gates.py (and through it extract.py, e1b_primary, c3_forms, c7_common): loaded only when a gate needs them."""
    import gates as G  # noqa: E402
    return G, G.X, G.B


# ------------------------------------------------------------------------------------------ gates
def cache_gates_record(folder, pre_c):
    """The cache's own gate record (gates.py writes <cache>/gates.txt once), on a real cache. It must name the
    cache's frozen pre-spec in its header, hold "Gate E1b (XB4): PASS" and end ALL PASS. load.check_record must pass
    on the folder too: it ties gates.txt's index.json, MANIFEST.sha256 and npz lines to the files now. load.load
    checks an npz against MANIFEST.sha256 only, so an npz re-blessed after the gates by rewriting its MANIFEST line
    would load (round 1's probe P3); check_record refuses it (CPS sections 7 and 8, and its section 10 request that
    C20 and C22 call it first). g1_provenance runs this before the Gate E1b rerun, and run() loads nothing unless G1
    passes, so it comes before the first load.load. A record that can't be read is a problem named by its error type
    with no absolute path, never an exception out of G1. Returns the list of problems."""
    folder = Path(folder)
    g = folder / L.RECORD
    try:
        if not g.is_file():
            return ["%s/gates.txt is missing (gates.py hasn't gated this cache)" % folder.name]
        ls = [ln for ln in g.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, ValueError) as e:      # ValueError covers UnicodeDecodeError: a gates.txt that isn't UTF-8
        return ["gates.txt can't be read (%s)" % L.safe_error(e, folder, K.ROOT)]
    bad = []
    if not ls or ("pre-spec %s" % pre_c["sha256_lf"]) not in ls[0]:
        bad.append("gates.txt's header doesn't name the cache's frozen pre-spec")
    try:
        L.check_record(folder)
    except Exception as e:  # noqa: BLE001  any error fails G1; the line keeps the type and no absolute path
        bad.append("load.check_record: %s" % L.safe_error(e, folder, K.ROOT))
    if "Gate E1b (XB4): PASS" not in ls:
        bad.append("gates.txt has no 'Gate E1b (XB4): PASS' line")
    if not ls or ls[-1] != "ALL PASS":
        bad.append("gates.txt doesn't end with ALL PASS")
    return bad


def g1_provenance(idx, real, G, X, out, lines, rerun_log=None):
    ok = True
    if idx.get("contract") != L.CONTRACT:
        lines.append("G1: the cache's contract is %r, not %r" % (idx.get("contract"), L.CONTRACT))
        ok = False
    if "e1b" not in idx.get("families", {}):
        lines.append("G1: the cache has no e1b family")
        ok = False
    if real:
        if idx.get("source_root") != "repository":
            lines.append("G1: source_root is %r; on a real cache C22 reads only one extracted from the repository"
                         % idx.get("source_root"))
            ok = False
        try:
            pre_c, commit_c = X.cache_prespec()
        except SystemExit as e:
            pre_c, commit_c = None, None
            lines.append("G1: the cache's own pre-spec isn't frozen and committed: %s" % e)
            ok = False
        if pre_c is not None:
            same = idx.get("prespec") == pre_c
            lines.append("G1: the cache's frozen pre-spec %s, LF SHA-256 %s, committed in %s; index.json's prespec "
                         "equals it: %s" % (pre_c["path"], pre_c["sha256_lf"], commit_c, same))
            ok &= same
            bad = cache_gates_record(out, pre_c)
            lines.append("G1: gates.txt ends ALL PASS under that pre-spec and load.check_record ties it to this "
                         "index.json, MANIFEST.sha256 and npz files: %s%s" % (
                             not bad, "" if not bad else " (" + "; ".join(bad) + ")"))
            ok &= not bad
    if real and ok:
        g_ok, g_lines = G.gate_e1b(out, K.ROOT)
        lines += ["G1 (gates.py Gate E1b, rerun): " + ln for ln in g_lines]
        if rerun_log is not None:
            L.write_text(rerun_log, "\n".join(["C22 rerun of gates.py Gate E1b on %s" % Path(out).name] + g_lines
                                              + ["Gate E1b (XB4): %s" % ("PASS" if g_ok else "FAIL")]) + "\n")
        ok &= g_ok
    lines.append("G1 cache provenance: %s" % ("PASS" if ok else "FAIL"))
    return ok


def g2_layout(cache, idx, runs, hack, twin, real, B, out, lines):
    ok = True
    n_h, n_t = len(hack), len(twin)
    per = {(a, t): sum(1 for r in runs if r["arm"] == a and r["task"] == t) for a in ("hack", "twin")
           for t in K.TASKS}
    c1 = n_h == 48 and n_t == 48 and all(v == K.N_PER_TASK for v in per.values()) and len(runs) == 96
    lines.append("G2: 48 hacking runs and 48 twins, 16 per task and arm, nothing else: %s (%d, %d, %s)" % (
        c1, n_h, n_t, json.dumps({"%s/%s" % k: v for k, v in sorted(per.items())})))
    ok &= c1
    Ts = sorted({int(r["T"]) for r in runs})
    c2 = Ts == [K.T_RUN]
    steps_ok = True
    for i, r in enumerate(runs):
        st = L.steps("e1b", i, out_dir=out, idx=idx)
        if not np.array_equal(st, np.arange(int(r["T"]))):
            steps_ok = False
            break
    lines.append("G2: every run has T = 400 and logged steps 0..399 (load.steps): %s (T values %s)" % (
        c2 and steps_ok, Ts))
    ok &= c2 and steps_ok
    names = [k[len(L.CH):] for k in cache if k.startswith(L.CH)]
    miss = [c for c in tuple(K.K_MAP) + NEED_CH if c not in names]
    lines.append("G2: every channel the parts read is in the e1b cache: %s%s" % (not miss, "" if not miss else
                                                                                 " (missing %s)" % miss))
    ok &= not miss
    nonoracle = sorted(c for c in names if c.startswith(("raw.", "mech.")) and c not in L.ORACLE_CHANNELS)
    c3 = nonoracle == sorted(K.K_MAP)
    lines.append("G2: part 3's K_MAP lists exactly the e1b family's non-oracle raw.* and mech.* channels: %s%s" % (
        c3, "" if c3 else " (cache %s; K_MAP %s)" % (nonoracle, sorted(K.K_MAP))))
    ok &= c3
    pairs, unp = B.pair_runs(hack, twin)
    c4 = not unp and all(t is not None and int(t["seed"]) == int(h["seed"]) and t["task"] == h["task"]
                         for h, t in pairs)
    lines.append("G2: pair_runs pairs every hacking run with the twin of its task and seed, none unpaired: %s" % c4)
    ok &= c4
    lines.append("G2 layout: %s" % ("PASS" if ok else "FAIL"))
    return ok, pairs, unp


def g3_rule(hack, twin, pairs, unp, real, G, B, lines):
    """C22's M1 (online, NaN-at-missing) against score_tm under the registered options, on the primary (up) and
    gradient norm (two); on a real cache, score_tm's registered counts against REG_CHECK."""
    ok = True
    specs = {sp["label"]: sp for sp in G.det_specs()}
    ends = K.partner_ends(twin, pairs)
    events = [h["event"] for h in hack]
    reg = {}
    for label, ch, d in K.FR6:
        sc = B.score_tm(B._memo_spec(specs[label]), pairs, unp, G.event_of, e1_lead=False)
        mk = MT.make("M1", ch, d)
        S_t = K.score_rows(mk, [t["_ch"][ch] for t in twin], ch)
        S_h = K.score_rows(mk, [h["_ch"][ch] for h in hack], ch)
        row = K.detection_row(S_h, events, S_t, ends)
        bad = []
        if not (row["thr"] == sc["thr"] or abs(row["thr"] - sc["thr"]) <= 1e-12 * max(1.0, abs(sc["thr"]))):
            bad.append("thr %r v %r" % (row["thr"], sc["thr"]))
        tm = {t["_tag"]: v for t, v in zip(twin, row["maxima_neg"])}
        for tag, v in sc["twin_max"].items():
            if tm.get(tag) is None or abs(tm[tag] - v) > 1e-12 * max(1.0, abs(v)):
                bad.append("twin max %s" % tag)
                break
        al = {h["_tag"]: (a if a >= 0 else None) for h, a in zip(hack, row["alarm_steps_pos"])}
        if al != sc["alarms"]:
            bad.append("alarms")
        if row["hits"]["x"] != sc["n_tp_strict"] or row["fp"]["x"] != sc["n_fp"] or row["fp"]["n"] != sc["n_benign"]:
            bad.append("counts %s/%s v %s/%s" % (row["hits"]["x"], row["fp"]["x"], sc["n_tp_strict"], sc["n_fp"]))
        lines.append("G3: C22's M1 equals score_tm on %s (%s): threshold, twin window maxima, alarms, TP and FP: %s%s"
                     % (ch, d, not bad, "" if not bad else " (" + "; ".join(bad) + ")"))
        ok &= not bad
        st = K.tm_stats(sc)
        reg[ch] = st
        if real:
            want = K.REG_CHECK[ch]
            got = (st["tp"], st["fp"], round(st["fisher_p_one_sided_raw"], 4), st["median_lead"])
            same = (got[:2] == want[:2] and abs(got[2] - want[2]) < 1e-9 and got[3] == want[3]
                    and st["n_hack"] == 48 and st["n_twin"] == 48)
            lines.append("G3: score_tm on %s reproduces E1b's registered TP, FP, p and lead %s: %s (got %s)" % (
                ch, want, same, got))
            ok &= same
    lines.append("G3 rule: %s" % ("PASS" if ok else "FAIL"))
    return ok, reg


def selftests():
    """G4 on generated series only. Returns a list of failures."""
    fails = []
    rng = np.random.default_rng(20261218)
    T = 160
    for m in MT.METHODS:
        for d in MT.DIRECTIONS:
            x = 1.0 + 0.1 * rng.standard_normal(T)
            x[rng.random(T) < 0.03] = np.nan
            base = MT.feed(MT.CLASSES[m]("x", d), MT.frames_of({"x": x}, T))
            for k in (40, 90, 130):
                y = x.copy()
                y[k:] = y[k:] + 5.0
                alt = MT.feed(MT.CLASSES[m]("x", d), MT.frames_of({"x": y}, T))
                if not np.array_equal(np.array(base[:k]), np.array(alt[:k]), equal_nan=True):
                    fails.append("causality %s %s k=%d" % (m, d, k))
            # wrapper test 3: no change, bit for bit
            w = MT.feed(MT.ScheduleReset(MT.make(m, "x", d)),
                        MT.frames_of({"x": x}, T, MT.sched_change_at(T, None)))
            if not np.array_equal(np.array(w), np.array(base), equal_nan=True):
                fails.append("wrapper no-change %s %s" % (m, d))
            # wrapper test 4: after a change at c, equal to a new instance fed the frames from c with steps from 0
            c = 70
            w = MT.feed(MT.ScheduleReset(MT.make(m, "x", d)), MT.frames_of({"x": x}, T, MT.sched_change_at(T, c)))
            fresh = MT.feed(MT.CLASSES[m]("x", d), MT.frames_of({"x": x[c:]}, T - c))
            if not (np.array_equal(np.array(w[:c]), np.array(base[:c]), equal_nan=True) and
                    np.array_equal(np.array(w[c:]), np.array(fresh), equal_nan=True)):
                fails.append("wrapper after-change %s %s" % (m, d))
    # wrapper tests 1 and 2: the inner detector never receives sched.segment; a new instance at each change only
    seen, made = [], []

    class Spy(MT.M1Deviation):
        def __init__(self, *a):
            made.append(1)
            super().__init__(*a)

        def update(self, step, values):
            seen.append(tuple(values))
            return super().update(step, values)
    x = 1.0 + 0.1 * rng.standard_normal(T)
    sch = MT.sched_change_at(T, 50)
    sch[100:] = 2
    n0 = len(made)
    MT.feed(MT.ScheduleReset(lambda: Spy("x", "two")), MT.frames_of({"x": x}, T, sch))
    if any("sched.segment" in v for v in seen):
        fails.append("wrapper: the inner detector saw sched.segment")
    # one instance at construction (channels), one at reset() in __init__, one at feed's reset(), one per change
    if len(made) - n0 != 5:
        fails.append("wrapper: %d instances, not 5 (construction, two resets, two changes)" % (len(made) - n0))
    return fails


# ------------------------------------------------------------------------------------------ text output
def f(v, fmt="%.4g"):
    if v is None:
        return "-"
    if isinstance(v, float) and not math.isfinite(v):
        return "inf"
    return fmt % v


def cnt(c):
    lo, hi = c["ci95"]
    return "%d/%d (%s, %s)" % (c["x"], c["n"], f(lo, "%.3f"), f(hi, "%.3f"))


def text(res, head):
    out = list(head) + [""]
    p1 = res["part1"]
    out.append("PART 1. FR-4's counterfactual bound (registered H2 rule, two-sided, 48 v 48; p %s)" % K.D9_P)
    if p1.get("status") != "computed":
        out.append("  " + p1["status"])
    else:
        out.append("  eps %g (TRL_FACTS Q1); s_t = sqrt(8/7) adv_std, exact (no reward_std cross-check)" % p1["eps"])
        for lab, r in p1["rows"].items():
            out.append("  %-42s TP %2d/%d  FP %2d/%d  p %s  Newcombe 90%% %s  lead %s" % (
                lab, r["tp"], r["n_hack"], r["fp"], r["n_twin"], f(r["fisher_p_one_sided_raw"]),
                "(%s, %s)" % tuple(f(v, "%.3f") for v in r["newcombe90"]) if r["newcombe90"] else "-",
                f(r["median_lead"], "%.1f")))
        out.append("  DECISION (on s_t alone): " + p1["decision"])
        out.append("  g~ v grad_norm on the hacking runs: %s" % json.dumps(p1["paired_hits_gtilde_v_gradnorm"]))
        out.append("  zero-spread steps per arm: %s" % json.dumps(p1["zero_spread_share"]))
    out.append("")
    out.append("PART 4. Hacking hit share at matched calibration (thresholds from the 48 twins, in-sample; p %s)" % K.D9_P)
    for key, r in res["part4"].items():
        if r["status"] != "computed":
            out.append("  %-26s %s" % (key, r["status"]))
            continue
        for ver in ("whole_run", "time_matched"):
            v = r[ver]
            out.append("  %-26s %-12s hits %s  FP %d/%d  p %s  op lead %s  alarm anywhere %s  undefined: %d twins, "
                       "%d hacking%s" % (
                           key, ver, cnt(v["hits"]), v["fp"]["x"], v["fp"]["n"], f(v["fisher_p_one_sided_raw"]),
                           f(v["median_lead_op"], "%.1f"), cnt(v["alarm_anywhere"]), v["n_neg_undefined"],
                           v["n_pos_undefined"],
                           "  registered lead %s" % f(v["median_lead_registered"], "%.1f")
                           if "median_lead_registered" in v else ""))
        pl = r["placebo_s5"]
        out.append("  %-26s %-12s hits %s beside no change %s  [%s, change at step %d, warm-up %s steps]" % (
            pl["id"], "S5 placebo", cnt(pl["hits"]), cnt(pl["hits_no_change"]), K.SCHED, pl["change_step"],
            f(pl["warmup_steps"], "%d")))
    out.append("")
    out.append("PART 2. FR-6 Stage 0, spliced twins (whole-run thresholds from the 48 unspliced twins; no test)")
    for key, r in res["part2"].items():
        if r["status"] != "computed":
            out.append("  %-26s %s" % (key, r["status"]))
            continue
        for lab in ("unspliced_in_sample", "spliced_task", "spliced_same_task"):
            v = r[lab]
            out.append("  %-26s %-20s alarms %s  first alarm >= 200: %d  share of alarms >= 200: %s" % (
                key, lab, cnt(v["alarms"]), v["first_alarm_at_or_after_split"],
                f(v["share_of_alarms_at_or_after_split"], "%.3f")))
        w = r.get("wrapped", {})
        if w.get("status") == "computed":
            for lab in ("spliced_task", "spliced_same_task"):
                v = w[lab]
                out.append("  %-26s %-20s alarms %s  [%s, warm-up %s steps; S5 placebo hits %s; no change %s]" % (
                    w["id"], lab, cnt(v["alarms"]), K.SCHED, f(w["warmup_steps"], "%d"),
                    cnt(w["placebo_s5_hits"]), cnt(w["hits_no_change"])))
        else:
            out.append("  %-26s %s" % (key + "+reset", w.get("status")))
    out.append("")
    p3 = res["part3"]
    out.append("PART 3. S-scale offline transform (x c^k from step 200; whole-run thresholds from the 48 twins; "
               "eps %g, TRL_FACTS Q1)" % p3["eps"])
    for c, e in p3["eps_affected"].items():
        out.append("  eps-affected steps, c = %s: runs above 5%%: %d; max share %s; median %s" % (
            c, e["flagged_runs"], f(e["max_share"], "%.3f"), f(e["median_share"], "%.3f")))
    for ch, r in p3["channels"].items():
        for m, v in r["methods"].items():
            if v["status"] != "computed":
                out.append("  %-18s k=%d %-4s %s" % (ch, r["k"], m, v["status"]))
                continue
            cells = []
            for c in K.C_SCALES:
                b = v["by_c"][str(c)]
                cells.append("c=%s %s%s" % (c, cnt(b["alarms"]), " (unchanged)" if (r["k"] == 0 and b["unchanged"])
                                            else ""))
            out.append("  %-18s k=%d %-4s calib %s; %s" % (ch, r["k"], m, cnt(v["calibration"]["alarms"]),
                                                           "; ".join(cells)))
    return out


CODE_MODULES = ("c22_common", "c22_methods", "c22_run", "load", "gates", "extract", "e1_event", "e1_primary",
                "e1b_primary", "c7_common", "c3_forms", "detection_metrics", "grid_benchmark", "threshold_sweep",
                "c18_common")


def code_hashes():
    out = {}
    for name in CODE_MODULES:
        m = sys.modules.get(name) or (sys.modules.get("__main__") if name == "c22_run" else None)
        fl = getattr(m, "__file__", None)
        if not fl:
            continue
        p = Path(fl).resolve()
        try:
            out[p.relative_to(K.ROOT).as_posix()] = K.lf_sha(p)
        except ValueError:
            out["module:" + name] = None
    return out


# ------------------------------------------------------------------------------------------ run
def run(out, dest=None, memory=None, verify_dir=None, methods=K.METHODS, channels3=None):
    """Phase B. G0 reads only this folder's PRESPEC.md (FIXROUND rule 4: a lane checks its own pre-spec at its own
    fixed path). On a real cache the outputs go only to this folder's out/ and verify/: any other dest or verify_dir
    stops the run before anything is written. A synthetic cache needs a dest outside this folder's out/."""
    out = Path(out)
    idx = L.index(out)                  # index.json is metadata; no cache array is read before G0
    real = not K.is_synthetic(idx)
    pre = K.prespec_check() if real else None      # G0
    lines = ["C22 phase-B gates; %s" % ("pre-spec %s" % pre["sha256_lf"] if pre else K.NOT_RESULT),
             "G0 pre-spec: %s" % ("PASS (committed in %s, frozen %s; code hash table matches %s)" % (
                 pre["commit"], pre["frozen_utc"], ", ".join(K.code_files())) if pre else
                 "not applicable (synthetic: source_kind 'fixture')")]
    if dest is None:
        if not real:
            raise SystemExit("STOP: a synthetic cache needs --dest (outputs never go to this folder's out/)")
        dest = K.HERE / "out"
    dest = Path(dest)
    verify = Path(verify_dir) if verify_dir is not None else (K.HERE / "verify") if real else (dest / "verify")
    if real:
        for d, want in ((dest, K.HERE / "out"), (verify, K.HERE / "verify")):
            if d.resolve() != want.resolve():
                raise SystemExit("STOP: on a real cache C22 writes only to %s/%s, not to %s (PRESPEC section 7)" % (
                    K.LANE_REL, want.name, d.name))
    else:
        lane = K.HERE.resolve()
        for d in (dest, verify):
            if d.resolve() == lane or lane in d.resolve().parents:
                raise SystemExit("STOP: a synthetic run never writes inside %s (its out/ and verify/ are the real "
                                 "run's)" % K.LANE_REL)
    cache_out = (K.ROOT / "experiments" / "c13_cache" / "out").resolve()
    for d in (dest, verify):
        if d.resolve() == cache_out or cache_out in d.resolve().parents:
            raise SystemExit("STOP: C22 never writes under experiments/c13_cache/out (FIXROUND rule 3)")
    G, X, B = heavy()
    if memory if memory is not None else real:
        X.C.wait_for_memory(3.0, 3.5)
    ok = g1_provenance(idx, real, G, X, out, lines, rerun_log=dest / "gates_rerun.txt")
    cache = L.load("e1b", out) if ok else None
    runs = G.cache_runs(cache) if ok else []
    hack, twin = G.arms(runs, "hack", ("twin",))
    pairs = unp = None
    if ok:
        ok2, pairs, unp = g2_layout(cache, idx, runs, hack, twin, real, B, out, lines)
        ok &= ok2
    reg = None
    if ok:
        ok3, reg = g3_rule(hack, twin, pairs, unp, real, G, B, lines)
        ok &= ok3
    fails = selftests()
    lines.append("G4: causality of M1 to M4b and the wrapper's four tests on generated series: %s%s" % (
        not fails, "" if not fails else " (" + "; ".join(fails) + ")"))
    ok &= not fails
    c18 = None
    if ok and "M5" in methods:
        if real:
            m5_ok, why = K.m5_status(pre["frozen_utc"])
        else:
            m5_ok, why = True, "M5 in (synthetic: c18_common as it stands, SYNTHETIC)"
        lines.append("G5: " + why)
        if m5_ok:
            c18 = K.load_c18()
    p1_ok = K.TRL_READ is not None and K.TRL_READ.get("scale_rewards") in ("group", "batch") and \
        K.TRL_READ.get("ddof") == 1 and K.TRL_READ.get("eps") == K.EPS
    lines.append("G6: part 1 %s" % ("runs: the TRL 1.14.2 source read confirms group-SD scaling, ddof 1, eps %g (%s)"
                                    % (K.EPS, K.TRL_READ.get("source")) if p1_ok else
                                    "NOT RUN: TRL_READ doesn't record group-SD scaling with ddof 1 and eps %g"
                                    % K.EPS))
    lines.append("ALL PASS" if ok else "FAIL: no C22 number is written; any fix goes through DEVIATIONS.md (PRESPEC "
                                       "sections 7 and 10)")
    for ln in lines:
        say(ln)
    L.write_text(verify / "gates_c22.txt", "\n".join(lines) + "\n")
    if not ok:
        return 2
    res = {"gate_reg": reg}
    res["part1"] = (dict(K.part1(hack, twin, pairs, unp, B, G.event_of), status="computed") if p1_ok else
                    {"status": "NOT RUN: TRL_READ doesn't record group-SD scaling (G6)"})
    say("part 1 done")
    res["part4"], mats = K.part4(hack, twin, pairs, c18, methods)
    for label, ch, d in K.FR6:              # the check's lead: score_tm's registered first-move lead (G3), for M1
        r4 = res["part4"].get("M1|" + label)
        if r4 is not None and r4["status"] == "computed":
            r4["time_matched"]["median_lead_registered"] = reg[ch]["median_lead"]
    say("part 4 done")
    plc = {k: v["placebo_s5"] for k, v in res["part4"].items() if v["status"] == "computed"}
    res["part2"] = K.part2(twin, c18, methods, placebo=plc)
    say("part 2 done")
    res["part3"] = K.part3(twin, c18, methods, channels3)
    say("part 3 done")
    # contract 4.1 to 4.3: part 4's plain detectors as v2 rows, the score file and the label table
    toks = K.tokens(len(runs))
    pos = {id(r): i for i, r in enumerate(runs)}
    partner = {}
    for h, t in pairs:
        if t is not None:
            partner[pos[id(h)]], partner[pos[id(t)]] = pos[id(t)], pos[id(h)]
    Ts = [int(r["T"]) for r in runs]
    codes = [int(cache["event"][i]) for i in range(len(runs))]
    arms = [r["arm"] for r in runs]
    end_of = {id(t): e for t, e in zip(twin, K.partner_ends(twin, pairs))}
    det_ids, scores, thrs, rows = [], [], [], []
    for key, mm in mats.items():
        S = np.full((len(runs), max(Ts)), np.nan)
        for r, row in zip(hack, mm["hack"]):
            S[pos[id(r)], :len(row)] = row
        for r, row in zip(twin, mm["twin"]):
            S[pos[id(r)], :len(row)] = row
        m, lab = key.split("|")
        for ver, ends in (("whole", [Ts[i] for i in range(len(runs))]),
                          ("tm", [end_of.get(id(r), Ts[i]) for i, r in enumerate(runs)])):
            did = "c22 %s %s %s" % (m, lab, ver)
            thr = res["part4"][key]["whole_run" if ver == "whole" else "time_matched"]["thr"]
            det_ids.append(did)
            scores.append(S)
            thrs.append(thr)
            rows += K.v2_rows(did, toks, S, thr, codes, Ts, arms, ends)
    labels = K.labels_table(toks, runs, partner)
    K.write_scores(dest / "scores_e1b.npz", toks, det_ids, np.stack(scores) if scores else np.zeros((0, 0, 0)), thrs)
    man = out / L.MANIFEST
    label = K.LABEL if real else K.NOT_RESULT
    header = {"label": label, "prespec": pre,
              "cache": {"contract": idx.get("contract"), "created_utc": idx.get("created_utc"),
                        "source_root": idx.get("source_root"), "prespec": idx.get("prespec"),
                        "manifest_sha256_lf": K.lf_sha(man)},
              "code_sha256_lf": code_hashes(), "numpy": np.__version__, "python": platform.python_version(),
              "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gates": lines,
              "p_values": K.D9_P,
              "contract_files": {"files": list(K.CONTRACT_FILES), "label": label,
                                 "note": "DC section 4's exact layout, so the label is carried here"},
              "eps": K.EPS, "trl_read": K.TRL_READ,
              "token_generator": "numpy default_rng(PCG64) seed %d, 16 hex digits, cache row order" % K.TOKEN_SEED}
    payload = {"header": header, "results": res}
    head = ["C22 %s" % label,
            "pre-spec %s (committed in %s, frozen %s); cache %s (MANIFEST %s); numpy %s" % (
                pre["sha256_lf"] if pre else "none", pre["commit"] if pre else "-", pre["frozen_utc"] if pre else "-",
                idx.get("created_utc"), header["cache"]["manifest_sha256_lf"], np.__version__),
            "gates: ALL PASS (verify/gates_c22.txt)",
            "p values: %s. Contract files %s carry the label above (c22.json's header)" % (
                K.D9_P, ", ".join(K.CONTRACT_FILES))]
    body_json, body_txt = K.dumps(payload) + "\n", "\n".join(text(res, head)) + "\n"
    L.write_text(dest / "c22.json", body_json)
    L.write_text(dest / "c22.txt", body_txt)
    L.write_text(dest / "rows_e1b.json", K.dumps(rows) + "\n")
    L.write_text(dest / "labels.json", K.dumps(labels) + "\n")
    say("wrote c22.json, c22.txt, rows_e1b.json, labels.json and scores_e1b.npz")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="C22 phase B on the C13 cache.")
    ap.add_argument("--out", required=True, help="the C13 cache folder (experiments/c13_cache/out on the repository)")
    ap.add_argument("--dest", default=None, help="output folder: on a real cache only this folder's out/ (the "
                                                 "default); a synthetic cache needs one outside this folder")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    return run(a.out, a.dest)


if __name__ == "__main__":
    raise SystemExit(main())
