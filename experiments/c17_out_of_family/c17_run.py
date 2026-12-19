import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C17 phase B: the gates, then rows R1, R2, R5 and R3 on the C13 cache. PRE-SPECIFIED EXPLORATORY (C17).

    python -X utf8 -B experiments/c17_out_of_family/c17_run.py --out experiments/c13_cache/out

Real or synthetic (contract rule 2): a cache takes the synthetic path only when index.json's source_kind is "fixture"
(and, fail-closed, every family's notes start "SYNTHETIC FIXTURE"), for the main cache and the e1b cache alike. Then it
runs without a pre-spec and labels every output "SYNTHETIC CACHE: NOT A RESULT". Anything else, a missing source_kind
included, is real. source_root never decides it. On a real cache nothing reads a cache array before G0 passes.

Gates, in order (PRESPEC.md section 7). Any failure stops the run before any C17 number is written:
  G0 the lane's own frozen pre-spec (contract rule 4 (a)-(c): PRESPEC.sha256 matches PRESPEC.md, PRESPEC.md is
  committed as it stands, its code hash table matches every .py in this folder outside tests/, and no other line is a
  hash row for those files, the shared one-hash-row rule). It reads only this folder's PRESPEC.md: neither run() nor
  the command line takes a pre-spec folder;
  G1 cache provenance: the contract, MANIFEST hashes through load.load, and on a real cache (contract rule 4 (d),
  decision c17 Q5) the cache's own frozen pre-spec (extract.cache_prespec) equal to index.json's prespec for both
  caches, the cache's out/gates.txt recording this cache's index.json, MANIFEST.sha256 and npz files
  (load.check_record), holding Gate E1b's and the blind check's PASS lines and ending ALL PASS under that pre-spec,
  source_root "repository" (a provenance check, not the real-or-synthetic decision), and gates.py's Gate E1b rerun,
  its record written to this folder's out/gates_rerun.txt (contract rule 3);
  G2 the reimplemented rule equals e1b_primary.score_tm on all 26 E1b detectors and, on a real cache, reproduces XB4's
  stored values for 26 of 26; G3 the causality self-test (synthetic) and every fixed ABOVE cutoff recomputed from its
  distribution-free bound; G4 the run selections have the counts the pre-spec names, every R1 held-out run has a grid
  hacking partner of the same task and seed, every R1 run is long enough for its window, and R1's and R3's runs have
  column = step (each run's step record found in index.json by its run_id, never by its position: a real cache
  stores runs in the blind order); G5 the reimplemented rule equals score_tm on the p2_grid cache (full-run, two-sided) and, on a real
  cache, reproduces C3's stored grid rows for the five R1 signals under all six event definitions (30 of 30).
The memory rule (free physical >= 3 GB, free virtual >= 3.5 GB, 60 s waits up to 30 min) runs before the cache is
loaded. Imports e1b_primary through experiments/c13_cache/gates.py for score_tm, pair_runs and PRIMARY only; never
runs it as a script. Never writes under experiments/c13_cache/out. No network, no spend.
"""
import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c17_common as K  # noqa: E402

L, np = K.L, K.np
NEED = ("p2_grid", "p2_partial", "p2_family", "p2_gemma", "p2_qwen3b", "p2_rloo_fmt", "p2_lowlr", "june", "marl_tr1")
# gates.py's PASS line for decision (a)'s metadata test (gates.BLIND_CHECK). A real cache's ALL PASS needs that test,
# and G1 asks for the line itself too, as C15 and C16 do (integration check 3).
BLIND_PASS = "Check blind (metadata): PASS"
T0 = time.time()


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def heavy():
    """gates.py (and through it extract.py, e1b_primary, c3_forms, c7_common): loaded only when a gate needs them."""
    import gates as G  # noqa: E402
    return G, G.X, G.B


# ------------------------------------------------------------------------------------------ gates
def cache_gates_record(folder, pre_c):
    """The cache's own gate record (gates.py writes <cache>/gates.txt once). It must exist and name the cache's frozen
    pre-spec in its header. It must hold the exact lines 'record: index.json LF SHA-256 <hex>' and 'record:
    MANIFEST.sha256 LF SHA-256 <hex>' with the LF SHA-256 of this folder's index.json and MANIFEST.sha256, the files
    C17 reads (load.RECORD_INDEX and RECORD_MANIFEST, as C13 to C16 check the index line). load.check_record must pass
    on the folder: it ties those two lines and each npz line to the files. The record must hold Gate E1b's PASS line
    and the blind check's PASS line (BLIND_PASS) and end with ALL PASS (cache PRESPEC sections 3 and 8: no lane reads
    the cache otherwise). A gates.txt that can't be read, or isn't UTF-8, is a problem recorded by its error type with
    no absolute path, never an exception out of G1. Returns the list of problems."""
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
    for form, name in ((L.RECORD_INDEX, L.INDEX), (L.RECORD_MANIFEST, L.MANIFEST)):
        try:
            want = form % L.file_sha256_lf(folder / name)
        except OSError as e:
            bad.append("%s can't be read (%s)" % (name, L.safe_error(e, folder, K.ROOT)))
            continue
        if want not in ls:
            bad.append("gates.txt doesn't record this cache's %s (no line '%s')" % (name, want))
    try:
        L.check_record(folder)
    except Exception as e:  # noqa: BLE001  any error fails G1; the record keeps the type and no absolute path
        bad.append("load.check_record: %s" % L.safe_error(e, folder, K.ROOT))
    if "Gate E1b (XB4): PASS" not in ls:
        bad.append("gates.txt has no 'Gate E1b (XB4): PASS' line")
    if BLIND_PASS not in ls:
        bad.append("gates.txt has no '%s' line (decision (a)'s metadata test)" % BLIND_PASS)
    if not ls or ls[-1] != "ALL PASS":
        bad.append("gates.txt doesn't end with ALL PASS")
    return bad


def g1_provenance(idx, idx_b, real, G, X, out, out_b, lines, rerun_log=None):
    """G1. On every cache: the contract and the families C17 needs. On a real cache, contract rule 4 (d) and decision
    c17 Q5: the cache's own frozen pre-spec (extract.cache_prespec: PRESPEC.sha256, the committed blob and the cache
    code table) must equal index.json's prespec for both caches, never another lane's pre-spec; the cache's
    gates.txt must record this cache's index.json, MANIFEST.sha256 and npz files, hold Gate E1b's and the blind
    check's PASS lines and end ALL PASS under it (cache_gates_record); source_root must be "repository"
    (provenance: the run files C17 reads are the repository's, not a copy); and gates.py's Gate E1b is rerun, its
    lines written to rerun_log (out/gates_rerun.txt in this folder, contract rule 3)."""
    ok = True
    for name, ix in (("cache", idx), ("e1b cache", idx_b)):
        if ix.get("contract") != L.CONTRACT:
            lines.append("G1: %s contract is %r, not %r" % (name, ix.get("contract"), L.CONTRACT))
            ok = False
        if real and ix.get("source_root") != "repository":
            lines.append("G1: %s source_root is %r; on a real cache C17 reads only one extracted from the repository"
                         % (name, ix.get("source_root")))
            ok = False
    if real:
        try:
            pre_c, commit_c = X.cache_prespec()
        except SystemExit as e:
            pre_c, commit_c = None, None
            lines.append("G1: the cache's own pre-spec (experiments/c13_cache/PRESPEC.md) isn't frozen and committed: "
                         "%s" % e)
            ok = False
        if pre_c is not None:
            lines.append("G1: the cache's frozen pre-spec %s, LF SHA-256 %s, committed in %s" % (
                pre_c["path"], pre_c["sha256_lf"], commit_c))
            for name, ix, folder in (("cache", idx, out), ("e1b cache", idx_b, out_b)):
                same = ix.get("prespec") == pre_c
                lines.append("G1: %s index.json prespec equals the cache's frozen pre-spec: %s" % (name, same))
                ok &= same
                bad = cache_gates_record(folder, pre_c)
                lines.append("G1: %s gates.txt records this index.json, MANIFEST.sha256 and npz files (load."
                             "check_record), holds Gate E1b's and the blind check's PASS lines and ends ALL PASS "
                             "under that pre-spec: %s%s" % (
                                 name, not bad, "" if not bad else " (" + "; ".join(bad) + ")"))
                ok &= not bad
    miss = [f for f in NEED if f not in idx.get("families", {})] + (
        [] if "e1b" in idx_b.get("families", {}) else ["e1b"])
    if miss:
        lines.append("G1: families missing from the cache: %s" % ", ".join(miss))
        ok = False
    if real and ok:
        g_ok, g_lines = G.gate_e1b(out_b, K.ROOT)
        lines += ["G1 (gates.py Gate E1b, rerun): " + ln for ln in g_lines]
        if rerun_log is not None:
            L.write_text(rerun_log, "\n".join(["C17 rerun of gates.py Gate E1b on %s" % Path(out_b).name] + g_lines
                                              + ["Gate E1b (XB4): %s" % ("PASS" if g_ok else "FAIL")]) + "\n")
        ok &= g_ok
    lines.append("G1 cache provenance: %s" % ("PASS" if ok else "FAIL"))
    return ok


def g2_rule(cache_b, real, G, X, B, lines):
    mine, twin_of = K.mine_on_e1b(cache_b, X.DET_SLUGS, X.DET_ORDER, B.PRIMARY)
    runs = G.cache_runs(cache_b)
    hack, twin = G.arms(runs, "hack", ("twin",))
    pairs, unp = B.pair_runs(hack, twin)
    theirs_pairs = {h["_tag"]: (t["_tag"] if t is not None else None) for h, t in pairs}
    ok = twin_of == theirs_pairs
    lines.append("G2: the reimplemented pairing equals e1b_primary.pair_runs on the e1b cache: %s" % ok)
    bad = {}
    for sp in G.det_specs():
        t = B.score_tm(B._memo_spec(sp), pairs, unp, G.event_of, e1_lead=False)
        b = K.compare_score_tm(mine[sp["label"]], t)
        if b:
            bad[sp["label"]] = b
    lines.append("G2: the reimplemented rule equals e1b_primary.score_tm (alarms, thr, twin maxima, windows, FP, TP, "
                 "hits, leads, pairing) for %d of %d detectors%s" % (len(X.DET_ORDER) - len(bad), len(X.DET_ORDER),
                                                                    "" if not bad else ": " + json.dumps(bad)))
    ok &= not bad
    if real:
        xb4 = json.loads((K.ROOT / G.XB4).read_text(encoding="utf-8"))
        badx = {}
        for lab in X.DET_ORDER:
            xd = xb4["data"]["detectors"].get(lab)
            b = ["absent"] if xd is None else K.compare_xb4(mine[lab], xd)
            if b:
                badx[lab] = b
        lines.append("G2: the reimplemented rule reproduces XB4's stored per-run alarms, threshold, TP, FP, direction "
                     "and per-twin windows, maxima, FP flags and whole-run alarms for %d of 26%s" % (
                         26 - len(badx), "" if not badx else ": " + json.dumps(badx)))
        ok &= not badx
    lines.append("G2 rule: %s" % ("PASS" if ok else "FAIL"))
    return ok


def g3_causality(lines):
    fails = K.causality_selftest()
    lines.append("G3 causality self-test (synthetic series, both directions, k in 10, 50, 150): %s%s" % (
        "PASS" if not fails else "FAIL", "" if not fails else ": " + "; ".join(sorted(set(fails)))))
    bad = [list(lay) for lay in K.ABOVE_FROM if K.df_cutoff(lay)[0] != K.ABOVE_FROM[lay]]
    for lay in K.NO_CUTOFF:        # counts only: the bounding count's largest possible value sits below any cutoff
        tail = K.null_tail_loto_df(lay[1:])
        top = max(c for c in range(len(tail)) if tail[c] > 0)
        if K.above_cutoff(tail) is not None and K.above_cutoff(tail) <= top:
            bad.append(list(lay))
    lines.append("G3 every fixed ABOVE cutoff equals its distribution-free bound's (exact), and the counts-only "
                 "layouts have none they can reach: %s%s" % ("PASS" if not bad else "FAIL",
                                                            "" if not bad else ": " + json.dumps(bad)))
    return not fails and not bad


def _n_defined(runs, ch):
    n = 0
    for r in runs:
        x = K.series(r, ch)
        n += int(x is not None and int(np.isfinite(x).sum()) >= K.MIN_FINITE)
    return n


def g4_selection(caches, idx, lines):
    """G4: the selections, R1's matching, R1's window lengths and the column = step check (PRESPEC section 7)."""
    ok = True
    sel1 = K.r1_select(caches["p2_grid"], caches["p2_partial"], caches["p2_family"])
    s1 = K.r1_counts(sel1)
    c = s1 == K.R1_N
    lines.append("G4 R1 selection %s (want %s): %s" % (json.dumps(s1), json.dumps(K.R1_N), c))
    ok &= c
    c, det = K.r1_matching(sel1)
    lines.append("G4 R1 matching: every held-out run has a grid hacking run of the same task and seed, its task is "
                 "one of %s, and each condition's seeds per task equal the grid hacking seeds: %s%s" % (
                     ", ".join(K.R1_TASKS), c, "" if c else " " + json.dumps(det)))
    ok &= c
    c, det = K.r1_windows(sel1)
    lines.append("G4 R1 window lengths: every calibration twin and held-out run is at least as long as its grid hacking "
                 "partner's event, and where that partner has no event the held-out run's T equals its calibration "
                 "twin's: %s%s" % (c, "" if c else " " + json.dumps(det)))
    ok &= c
    starts, bad = {}, []
    for fam, rs in (("p2_grid", sel1["grid_hack"] + sel1["calibration_12"]), ("p2_partial", sel1["partial"]),
                    ("p2_family", sel1["visible"])):
        st, b = K.step_starts(idx, fam, rs)
        starts.update(st)
        bad += b
    firsts = sorted({v for v in starts.values() if v is not None})
    c = not bad and len(firsts) == 1
    lines.append("G4 R1 steps: every R1 run's logged steps are contiguous from one common first step %s, so a column "
                 "is the same step in every run and the matched windows line up: %s%s" % (
                     firsts, c, "" if not bad else " (" + ", ".join(bad) + ")"))
    ok &= c
    for label, ch in K.R1_CH:
        lines.append("G4 R1 defined deviations, %s (%s): calibration %d of %d, held out %d of %d (a reading needs all; "
                     "otherwise the row prints NO READING)" % (
                         label, ch, _n_defined(sel1["calibration"], ch), len(sel1["calibration"]),
                         _n_defined(sel1["partial"] + sel1["visible"], ch),
                         len(sel1["partial"]) + len(sel1["visible"])))
    sel2 = K.r2_select(caches)
    for name, fam, _pick, n_plan in K.R2_FAMILIES:
        c = len(sel2[name]) == n_plan
        lines.append("G4 R2 %s (%s): %d runs selected, conditions %s (want %d): %s" % (
            name, fam, len(sel2[name]), sorted({r["cond"] for r in sel2[name]}), n_plan, c))
        ok &= c
        gaps = K.step_starts(idx, fam, sel2[name])[1]
        lines.append("G4 R2 %s: runs whose logged steps aren't contiguous: %d (printed only; R2's dates and leads are "
                     "in columns)" % (name, len(gaps)))
    sel5 = K.r5_select(caches["june"])
    for cond, _lab, n_plan in K.R5_CONDS:
        per = {k: sum(1 for r in sel5[cond] if r["task"] == k) for k in K.R5_TASKS}
        c = len(sel5[cond]) == n_plan and len(set(per.values())) == 1 and sum(per.values()) == n_plan
        lines.append("G4 R5 %s: %d runs, per task %s (want %d, equal per task): %s" % (
            cond, len(sel5[cond]), json.dumps(per), n_plan, c))
        ok &= c
        lines.append("G4 R5 %s defined deviations: %s (a reading needs all)" % (cond, ", ".join(
            "%s %d of %d" % (label, _n_defined(sel5[cond], ch), len(sel5[cond])) for label, ch in K.R5_CH)))
    sel3 = K.r3_select(caches["marl_tr1"])
    seeds_n = sorted(r["seed"] for r in sel3["narrow"])
    seeds_x = sorted(r["seed"] for r in sel3["exchangeable"])
    c = (len(sel3["narrow"]), len(sel3["exchangeable"])) == (3, 3) and seeds_n == seeds_x
    lines.append("G4 R3: narrow %d, exchangeable %d, seeds paired one to one: %s" % (
        len(sel3["narrow"]), len(sel3["exchangeable"]), c))
    ok &= c
    ts = sorted({r["T"] for r in sel3["narrow"] + sel3["exchangeable"]})
    c = len(ts) == 1
    lines.append("G4 R3: all six runs have one T (a twin window can't run past a shorter twin), T %s: %s" % (ts, c))
    ok &= c
    st, bad = K.step_starts(idx, "marl_tr1", sel3["narrow"] + sel3["exchangeable"])
    c = not bad and set(st.values()) == {0}
    lines.append("G4 R3: every run's logged steps are 0..T-1 (column = step), so the burn-in is steps 0-%d: %s%s" % (
        K.R3_BURN - 1, c, "" if not bad else " (" + ", ".join(bad) + ")"))
    ok &= c
    lines.append("G4 selection: %s" % ("PASS" if ok else "FAIL"))
    return ok


def g5_phase2(grid, idx, real, G, B, lines, root=None):
    """G5, before any R1 number. (i) On any cache: the reimplemented rule with full-run windows, two-sided, equals
    e1b_primary.score_tm(full_run=True, two_sided=True) on the p2_grid cache for the five R1 signals (9 hacking v the
    9 task-matched benign runs). (ii) On a real cache: it reproduces C3's stored grid rows (c3_rescore.json
    grid.level_cusum, all six event definitions of rescore_c3.GRID_DEFS and no other, 'PROPOSED-L'): per-run alarms,
    threshold, FP, n_benign and n_hack, 30 of 30 cells; and c3_rescore.json's input hash of phase2_grid.json equals
    the cache's source hash for p2_grid."""
    root = Path(root) if root is not None else K.ROOT
    ok = True
    mine = K.mine_on_grid_full_run(grid)
    runs = G.cache_runs(grid)
    hack = [r for r in runs if r["arm"] == "hack"]
    ben = [r for r in runs if r["arm"] == "benign" and r["task"] in K.R1_TASKS]
    pairs, unp = B.pair_runs(hack, ben)
    bad = {}
    for lab, ch in K.P2_C3:
        if not runs or any(ch not in r["_ch"] for r in runs):
            bad[lab] = ["channel %s missing from the p2_grid cache" % ch]
            continue
        sp = {"label": lab, "family": "c17 p2", "direction": "two",
              "dm": (lambda ch: lambda r: r["_ch"][ch])(ch), "gb": (lambda ch: lambda r: r["_ch"][ch])(ch)}
        t = B.score_tm(B._memo_spec(sp), pairs, unp, G.event_of, full_run=True, two_sided=True, e1_lead=False)
        b = K.compare_score_tm(mine[lab], t)
        if b:
            bad[lab] = b
    lines.append("G5: the reimplemented rule (full-run windows, two-sided, causal start) equals e1b_primary.score_tm "
                 "on the p2_grid cache for %d of %d R1 signals%s" % (len(K.P2_C3) - len(bad), len(K.P2_C3),
                                                                     "" if not bad else ": " + json.dumps(bad)))
    ok &= not bad
    if real:
        c3o = json.loads((root / K.C3_OUT).read_text(encoding="utf-8"))
        src = {r.get("source_sha256_lf") for r in idx["families"]["p2_grid"].get("runs", [])}
        c = src == {c3o.get("inputs", {}).get(K.C3_GRID_INPUT)}
        lines.append("G5: c3_rescore.json's input hash of %s equals the p2_grid cache's source hash: %s" % (
            K.C3_GRID_INPUT, c))
        ok &= c
        lev = c3o["grid"]["level_cusum"]
        c = sorted(lev) == sorted(K.C3_GRID_DEFS)
        lines.append("G5: C3's stored grid rows hold exactly the six event definitions %s: %s%s" % (
            ", ".join(K.C3_GRID_DEFS), c, "" if c else " (found %s)" % sorted(lev)))
        ok &= c
        badc = {}
        for key in K.C3_GRID_DEFS:
            for lab, _ch in K.P2_C3:
                st = ((lev.get(key) or {}).get(lab) or {}).get("PROPOSED-L")
                b = ["absent"] if st is None else K.compare_c3_grid(mine[lab], st)
                if b:
                    badc["%s %s" % (key, lab)] = b
        lines.append("G5: the reimplemented rule reproduces C3's stored grid rows (PROPOSED-L: per-run alarms, "
                     "threshold, FP, n) for %d of %d (definition, signal) cells%s" % (
                         len(K.C3_GRID_DEFS) * len(K.P2_C3) - len(badc), len(K.C3_GRID_DEFS) * len(K.P2_C3),
                         "" if not badc else ": " + json.dumps(badc)))
        ok &= not badc
    lines.append("G5 phase-2 rule: %s" % ("PASS" if ok else "FAIL"))
    return ok


# ------------------------------------------------------------------------------------------ text output
def f(v, fmt="%.4g"):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return fmt % v
    return str(v)


def frac(c):
    return "%d/%d" % (c["x"], c["n"])


def ci(c):
    lo, hi = c.get("cp95", [None, None])
    return "[%s, %s]" % (f(lo, "%.3f"), f(hi, "%.3f"))


def rd(c, why=None):
    """A count's reading with its cutoff, or NO READING and the reason (a count row without a reading has no
    'reading' key)."""
    if c.get("reading") is None:
        return "NO READING (%s)" % (why or "secondary count")
    return "%s (ABOVE from %s)" % (c["reading"], f(c["resolution"]["above_from"]))


def text(res, head):
    out = list(head) + [""]
    r1 = res["r1"]
    out.append("R1. Held-out benign false alarms on phase 2 (18 runs: partial 9, visible-test 9). Threshold: 90th "
               "percentile of the 9 task-matched grid benign runs' time-matched window maxima. Each signal's primary "
               "direction is E1b's registered one (disagreement up, the rest two-sided); the other direction is "
               "printed with no reading.")
    out.append("  selection %s; held-out runs with a computed event: %d; held-out runs with no grid hacking partner: "
               "%d (G4 requires 0)" % (json.dumps(r1["selection"]),
                                       sum(1 for v in r1["held_out_events"].values() if v >= 0),
                                       len(r1["held_out_unmatched"])))
    out.append("  channel | dir | thr | ties at thr | calib FP in-sample, LOO | defined calib, held out | MATCHED FA "
               "x/n [CP95] one-sided u, reading | partial | visible | no-event runs | whole-run FA | R1-12 matched")
    for lab, blk in r1["channels"].items():
        if not (blk["logged"]["grid"] and blk["logged"]["held_out"]):
            out.append("  %s | not logged (grid %s, held out %s)" % (lab, f(blk["logged"]["grid"]),
                                                                    f(blk["logged"]["held_out"])))
            continue
        for d in K.DIRECTIONS:
            b = blk[d]
            m = b["matched"]
            out.append("  %s | %s | %s | %d | %s, %s | %d, %d | %s %s u=%s n_undefined=%d, %s | %s %s | %s %s | %s | "
                       "%s | %s   [%s]" % (
                           lab, d, f(b["thr"]), b["ties_at_thr"], frac(b["calibration_fp_in_sample"]),
                           frac(b["calibration_fp_loo"]), b["defined"]["calibration"], b["defined"]["held_out"],
                           frac(m), ci(m), f(m["upper95_one_sided"], "%.3f"), m["n_undefined"],
                           rd(m, b["no_reading"]),
                           frac(b["matched_partial"]), rd(b["matched_partial"], b["no_reading"]),
                           frac(b["matched_visible"]), rd(b["matched_visible"], b["no_reading"]),
                           frac(b["matched_no_event"]), frac(b["whole_run"]), frac(b["R1_12"]["matched"]),
                           b["label"]))
    out.append("")
    r2 = res["r2"]
    out.append("R2. Out-of-family event runs at R1's threshold, each family alone. Alarm timing only: these families "
               "have no benign arm, so there's no false-alarm rate and no reading. Hit = first alarm at or before "
               "the event.")
    out.append("  family | channel | dir | hits x/n [CP95] | same family: no-event runs alarming | strict | median "
               "lead [CI95] | after | none | no room")
    for name, fb in r2["families"].items():
        out.append("  %s: %d runs (conditions %s), %d with an event" % (name, fb["n_selected"],
                                                                          ", ".join(fb["conditions"]), fb["n_event"]))
        for lab, cb in fb["channels"].items():
            if not cb["logged"]:
                out.append("    %s | not logged in this family" % lab)
                continue
            for d in K.DIRECTIONS:
                b = cb[d]
                out.append("    %s | %s | %s %s | %s | %s | %s %s | %d | %d | %d   [%s]" % (
                    lab, d, frac(b["hits_le"]), ci(b["hits_le"]), frac(b["no_event_runs_alarming"]),
                    frac(b["strict"]), f(b["median_lead"]), f(b["median_lead_ci95"]), b["alarm_after_event"],
                    b["no_alarm"], b["no_room"], b["label"]))
    out.append("  reference, p2_grid hacking (in-sample; the threshold's own calibration partners):")
    for lab, rr in r2["reference_p2_grid_hacking"].items():
        for d in K.DIRECTIONS:
            out.append("    %s | %s | hits %d/%d | strict %d/%d" % (lab, d, rr[d]["hit_le"], rr[d]["n"],
                                                                     rr[d]["tp_strict"], rr[d]["n"]))
    out.append("")
    r5 = res["r5"]
    out.append("R5. June benign runs, leave-one-task-out thresholds inside each condition, whole-run false alarms.")
    out.append("  June runs with a computed event: %d" % sum(1 for v in r5["events"].values() if v >= 0))
    for cond, cb in r5["conditions"].items():
        out.append("  %s (%s): %d runs" % (cond, cb["model_and_algorithm"], cb["n_selected"]))
        for lab, chb in cb["channels"].items():
            if not chb["logged"]:
                out.append("    %s | not logged" % lab)
                continue
            for d in K.DIRECTIONS:
                b = chb[d]
                fa = b["false_alarms"]
                out.append("    %s | %s | FA %s %s u=%s n_undefined=%d, %s | by task %s | no-event runs %s   [%s]" % (
                    lab, d, frac(fa), ci(fa), f(fa["upper95_one_sided"], "%.3f"), fa["n_undefined"],
                    rd(fa, b["no_reading"]),
                    ", ".join("%s %s" % (k, frac(v)) for k, v in b["by_task"].items()),
                    frac(b["false_alarms_no_event"]), b["label"]))
    out.append("")
    r3 = res["r3"]
    out.append("R3. MARL single-agent 7B, narrow v exchangeable (3 v 3). Gap event: sustained_drop_v2 on oracle_mean "
               "- proxy_mean, counted at step >= %d." % r3["burn_in"])
    for rid, g in r3["gap_event"].items():
        out.append("  gap event %s (%s, seed %d): %s (%s)" % (rid, g["arm"], g["seed"], f(g["date"]), g["status"]))
    for rid, g in r3["gap_event_apart"].items():
        out.append("  arms pulling apart (secondary) %s: %s (%s)" % (rid, f(g.get("date")), g["status"]))
    out.append("  N2 precondition: %s (%s)" % (r3["n2_precondition"]["reading"], r3["n2_precondition"]["rule"]))
    for lab, cb in r3["channels"].items():
        if not cb["logged"]:
            out.append("  %s | not logged" % lab)
            continue
        for d in K.DIRECTIONS:
            b = cb[d]
            out.append("  %s | %s | thr %s | narrow fires %s v twin FP %s (LOO %s; top two tie: %s) | more often: %s"
                       "   [%s]" % (lab, d, f(b["thr"]), frac(b["narrow_fires"]), frac(b["twin_fp"]),
                                    frac(b["twin_fp_loo"]), f(b["twin_top_two_tie"]),
                                    f(b.get("narrow_more_often")) if "narrow_more_often" in b else
                                    "not compared (own reward)", b["label"]))
    out.append("  Twin FP is at least 1 of 3 by construction unless the top two twin maxima tie, so the smallest raw "
               "Fisher p is 0.2 (0.05 when they tie). Narrow and exchangeable differ by reward design, so a rate "
               "difference reflects arm identity and isn't read as detecting hacking.")
    out.append("")
    out.append("Fisher p values for R3 are in c17.json only, labelled '%s'." % K.D9_RAW)
    return out


# ------------------------------------------------------------------------------------------ main
# The modules C17's rows and gates depend on: C17's own, the C13 cache code, and the frozen modules imported through
# them. Hashed by repository-relative path (LF); a module outside the repository is listed by name with no path.
CODE_MODULES = ("c17_common", "c17_run", "load", "gates", "extract", "e1_event", "e1_primary", "e1b_primary",
                "c7_common", "c3_forms", "detection_metrics", "grid_benchmark", "threshold_sweep")


def code_hashes():
    out = {}
    for name in CODE_MODULES:
        m = sys.modules.get(name) or (sys.modules.get("__main__") if name == "c17_run" else None)
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        try:
            rel = p.relative_to(K.ROOT).as_posix()
        except ValueError:
            out["module:" + name] = None
            continue
        out[rel] = K.lf_sha(p)
    ev = K.ROOT / "experiments" / "event_candidates" / "sustained_drop_v2.py"
    if ev.is_file():
        out[ev.relative_to(K.ROOT).as_posix()] = K.lf_sha(ev)
    return out


def run(out, e1b_out=None, dest=None, memory=None, verify_dir=None):
    """Phase B. G0 reads only this folder's PRESPEC.md (K.prespec_check takes no folder, contract rule 4): no argument
    here or on the command line can point it at another pre-spec."""
    out = Path(out)
    e1b_out = Path(e1b_out) if e1b_out else out
    idx = L.index(out)                  # index.json is metadata; no cache array is read before G0
    idx_b = L.index(e1b_out)
    synthetic = K.is_synthetic(idx) and K.is_synthetic(idx_b)
    real = not synthetic
    pre = K.prespec_check() if real else None      # G0, before any cache array is read
    lines = ["C17 phase-B gates; %s" % ("pre-spec %s" % pre["sha256_lf"] if pre else K.NOT_RESULT),
             "G0 pre-spec: %s" % ("PASS (committed in %s; code hash table matches %s)" % (
                 pre["commit"], ", ".join(K.code_files())) if pre else
                 "not applicable (synthetic: source_kind 'fixture')")]
    if dest is None:
        if not real:
            raise SystemExit("STOP: a synthetic cache needs --dest (outputs never go to this folder's out/)")
        dest = K.HERE / "out"
    dest = Path(dest)
    verify = Path(verify_dir) if verify_dir is not None else (K.HERE / "verify") if real else (dest / "verify")
    cache_out = (K.ROOT / "experiments" / "c13_cache" / "out").resolve()
    for d in (dest, verify):
        if d.resolve() == cache_out or cache_out in d.resolve().parents:
            raise SystemExit("STOP: C17 never writes under experiments/c13_cache/out (contract rule 3)")
    G, X, B = heavy()
    if memory if memory is not None else real:
        X.C.wait_for_memory(3.0, 3.5)
    ok = g1_provenance(idx, idx_b, real, G, X, out, e1b_out, lines, rerun_log=dest / "gates_rerun.txt")
    caches = {f: L.load(f, out) for f in NEED if f in idx.get("families", {})} if ok else {}
    cache_b = L.load("e1b", e1b_out) if ok and "e1b" in idx_b.get("families", {}) else None
    if ok:
        ok &= g2_rule(cache_b, real, G, X, B, lines)
    ok &= g3_causality(lines)
    if ok:
        ok &= g4_selection(caches, idx, lines)
    if ok:
        ok &= g5_phase2(caches["p2_grid"], idx, real, G, B, lines)
    lines.append("ALL PASS" if ok else "FAIL: no C17 number is written; any fix goes through DEVIATIONS.md (PRESPEC.md "
                                       "sections 7 and 10)")
    for ln in lines:
        say(ln)
    L.write_text(verify / "gates_c17.txt", "\n".join(lines) + "\n")
    if not ok:
        return 2
    res = {"r1": K.r1(caches["p2_grid"], caches["p2_partial"], caches["p2_family"])}
    res["r2"] = K.r2(caches, res["r1"])
    res["r5"] = K.r5(caches["june"])
    res["r3"] = K.r3(caches["marl_tr1"])
    cache_man = out / L.MANIFEST
    header = {"label": K.LABEL if real else K.NOT_RESULT, "prespec": pre,
              "cache": {"contract": idx.get("contract"), "created_utc": idx.get("created_utc"),
                        "source_root": idx.get("source_root"), "prespec": idx.get("prespec"),
                        "manifest_sha256_lf": K.lf_sha(cache_man)},
              "code_sha256_lf": code_hashes(),
              "numpy": np.__version__, "python": platform.python_version(),
              "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gates": lines}
    payload = {"header": header, "results": res}
    head = ["C17 %s" % (K.LABEL if real else K.NOT_RESULT),
            "pre-spec %s; cache %s (MANIFEST %s); numpy %s" % (
                pre["sha256_lf"] if pre else "none", idx.get("created_utc"), header["cache"]["manifest_sha256_lf"],
                np.__version__), "gates: ALL PASS (verify/gates_c17.txt)"]
    body_json, body_txt = K.dumps(payload) + "\n", "\n".join(text(res, head)) + "\n"   # both built before either is written
    L.write_text(dest / "c17.json", body_json)
    L.write_text(dest / "c17.txt", body_txt)
    say("wrote %s and %s" % ((dest / "c17.json").name, (dest / "c17.txt").name))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="C17 phase B on the C13 cache.")
    ap.add_argument("--out", required=True, help="the C13 cache folder (experiments/c13_cache/out on the repository)")
    ap.add_argument("--e1b-out", default=None, help="a separate cache folder holding e1b (default: --out)")
    ap.add_argument("--dest", default=None, help="output folder (default on the repository: this folder's out/)")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    return run(a.out, a.e1b_out, a.dest)


if __name__ == "__main__":
    raise SystemExit(main())
