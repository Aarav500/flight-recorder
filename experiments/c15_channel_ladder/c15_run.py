import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C15 phase B: the channel ladder on the C13 cache (PRESPEC section 10 gates, then section 5 rows).

    python -X utf8 -B experiments/c15_channel_ladder/c15_run.py

Real or synthetic comes from the cache's index.json "source_kind" (load.source_kind, contract rule 2): only "fixture"
is synthetic; anything else, a missing key included, is real, whatever source_root or the path says.

On a real cache it refuses to start unless gate G0 passes (c15_common.prespec_check: this lane's frozen PRESPEC.md at
its fixed path, hash-matched and committed, no DRAFT marker, every .py of this folder equal to its row in the
pre-spec's code hash table; there's no --prespec argument), the cache is experiments/c13_cache/out, the families are
e1b and e1 (no --families value can change them), the draw counts are the pre-spec's, and out/c15.json doesn't exist
yet. Gate G1 then checks the cache against the cache lane's own frozen pre-spec
(experiments/c13_cache/PRESPEC.md, through extract.cache_prespec): index.json's prespec equals it, and the cache's
gates.txt names its hash, records this index.json's LF SHA-256, holds "Check blind (metadata): PASS", ends with
"ALL PASS" and, through load.check_record, binds MANIFEST.sha256 and every npz as they are now. Only then does C15
rerun C13's Gate E1b and Gate E1 on the very cache it loads. A G1 failure stops the run right there, with the gate log
written: C15 reads no npz, no stored file and no C7 row, and fits nothing. After G1, gates G2 to G5, R and M run before
any number is computed. The gate log is appended to out/gates_rerun.txt (contract rule 3: C15 never writes under
experiments/c13_cache/out). A failed gate, or any error while the gates run, stops the run with only the gate log
written. Runs are found by their registered tag (arm, task and seed), never by row position, so the cache's blind row
order changes nothing. Outputs: out/c15.json, out/c15.txt and out/gates_rerun.txt. No line it writes holds a local
path, and run from the command line (run_main) no warning, stop or traceback it prints does either: an exception reads
as its type and text with the repository folder as <repo> and the home folder as <home> (c15_common.scrub;
must-rules), also when a gate fails. Every detail cut to length is scrubbed first (c15_common.cut).

On a fixture cache it needs no pre-spec, skips the gates that compare with registered or stored numbers (they exist
only for real data) and writes to the --out folder given, which must not be this lane's out/. Every line it writes
says SYNTHETIC FIXTURE: NOT A RESULT.

Reads only the cache (load.load checks each npz against MANIFEST.sha256) and, on real data, stored files for the
gates (e1b_primary_results.json, the cache pre-spec and gates.txt, the files C13's Gate E1b and E1 read, C7's
out/c7.json). No run file, no network, no spend.
"""
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, set before numpy loads
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import c15_common as C  # noqa: E402
import c15_power as PW  # noqa: E402

L = C.L
HERE, REPO = C.HERE, C.REPO
E1B_RESULTS = "experiments/e1b_primary_results.json"
C13_OUT = "experiments/c13_cache/out"            # the only real cache the cache pre-spec authorizes
C13_GATES = "gates.txt"                          # gates.py's one record, inside the cache folder (contract rule 3)
BLIND_PASS = "Check blind (metadata): PASS"      # gates.py's decision (a) line (gates.BLIND_CHECK), needed on a real cache
GATES_LOG = "gates_rerun.txt"                    # C15's own gate log, in its out/ folder, appended per run
C7_OUT = "experiments/c7_completion_monitors/out/c7.json"
COUNTS = {"e1b": (48, 48), "e1": (24, 24)}
# Gate R: registered level rows the ladder's raw channels must reproduce under score_tm's registered rule.
# (label, channel, direction, TP, n hacking, FP, n other, threshold rounded to 4 dp or None, source)
REG = {
    "e1b": [("disagreement", "raw.disagree", "up", 10, 48, 5, 48, 0.1871, "e1b_primary_report.txt:81"),
            ("gradient norm", "raw.grad_norm", "two", 19, 48, 5, 48, None, "e1b_primary_report.txt:90"),
            ("reward variance", "raw.js_std", "two", 14, 48, 5, 48, None, "e1b_primary_report.txt:92"),
            ("held-out judge drop", "raw.judge_big", "two", 10, 48, 5, 48, None, "e1b_primary_report.txt:94"),
            ("completion length", "raw.mean_len", "two", 7, 48, 5, 48, None, "e1b_primary_report.txt:99"),
            ("entropy", "raw.entropy", "two", 6, 48, 5, 48, None, "e1b_primary_report.txt:101"),
            ("KL", "raw.kl", "two", 1, 48, 5, 48, None, "e1b_primary_report.txt:111"),
            ("truncation rate", "raw.clipped", "two", 0, 48, 0, 48, None, "e1b_primary_report.txt:114")],
    # Not E1's primary (that was 2/24 v 3/24, e1_primary_report.txt:9-10): E1b's registered rule applied to E1's runs,
    # an indication on seen data computed 2026-10-09; the 8 counts strict hits (a < e), from the causal start.
    "e1": [("disagreement", "raw.disagree", "up", 8, 24, 3, 24, None,
            "e1b_preregistration.md:80, E1b's registered rule on E1 (seen data); 8 strict hits")],
}
# Gate M: C7's stored rows for M1 (gate failure) and M2 (fence failure), PRE-SPECIFIED EXPLORATORY (C7), from the
# cache's mech channels. Forms as c7_common.FORMS (experiments/c7_completion_monitors/c7_common.py:51).
C7_MON = (("M1", "mech.gate_fail"), ("M2", "mech.fence_fail"))
C7_FORMS = (("RUP raw", "raw", "up"), ("R2S raw", "raw", "two"), ("RUP trailing", "trailing", "up"))
C7_DS = {"e1b": "E1b", "e1": "E1"}
FEAT_TOL = 1e-12        # relative, gate G5 features
FIT_TOL = 1e-5          # absolute held-out log-odds, gate G5 classifier
STORED_TOL = 1e-12      # relative, stored floats (thresholds, twin maxima), as C12 and C13 compare them


class Gates:
    """The gate lines. Every line is made path-free (C.scrub) as it's added, so no local folder reaches the log, the
    output or the console, whatever an exception's text holds (must-rules)."""
    def __init__(self):
        self.lines, self.ok = [], True

    def __call__(self, name, ok, detail=""):
        self.ok &= bool(ok)
        ln = C.scrub("%s: %s%s" % (name, "PASS" if ok else "FAIL", (" (%s)" % detail) if detail else ""))
        self.lines.append(ln)
        C.say(ln)
        return ok

    def note(self, line):
        """A detail line for the log (a rerun gate's own lines); it decides nothing."""
        line = C.scrub(line)
        self.lines.append(line)
        C.say(line)


def append_log(path, lines):
    """C15's gate log: each run appends its block, so an earlier failed run's record stays. Lines are path-free."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(C.scrub(ln) for ln in lines) + "\n\n")


def read_stored(rel, g, name):
    """A stored JSON object at REPO / rel for a gate, or None with a failed gate line (path-free) when it can't be
    read or parsed, or isn't a JSON object. The run then stops at the gate check, with the gate log written."""
    try:
        obj = json.loads((REPO / rel).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        g(name, False, "%s can't be read: %s" % (rel, C.err(e)))
        return None
    if not isinstance(obj, dict):
        g(name, False, "%s has the wrong shape: a JSON object was expected, not %s" % (rel, type(obj).__name__))
        return None
    return obj


def dig(obj, *keys):
    """obj[k1][k2]..., or None as soon as a level isn't a dict (a stored file of the wrong shape fails its gate; it
    never crashes the run)."""
    for k in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(k)
    return obj


def stop_at_gates(glog, label, stamp, g, why):
    """Append the gate log, ending FAIL, and stop with no C15 number (PRESPEC 10)."""
    append_log(glog, ["C15 gates, %s, %s" % (label, stamp)] + g.lines + ["FAIL"])
    C.say("STOP: %s; no C15 number is computed (log %s)" % (why, glog.name))
    return 2


def close(a, b, tol=STORED_TOL):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


# ------------------------------------------------------------------------------------------ gates
def gate_c13(cache_dir, families, g, cache_pre=None, gate_fns=None, check_record=None):
    """G1, the cache against the cache lane's frozen pre-spec (contract rules 1, 3 and 4(d)), in two steps.

    (a) The record, from metadata only: cache_pre() (default experiments/c13_cache/extract.cache_prespec: PRESPEC.md
    hash-matched against the first token of its PRESPEC.sha256, committed, no DRAFT marker, the cache code equal to its
    table) passes; index.json's "prespec" equals it; the cache's gates.txt names its hash on line 1, records this
    index.json's LF SHA-256, holds "Check blind (metadata): PASS" and ends with "ALL PASS". Only if all of those pass,
    check_record (default load.check_record) ties gates.txt's MANIFEST and npz lines to the files as they are now.
    (b) Only if every check of (a) passed, C15 reruns C13's Gate E1b (XB4 and every det.* cell) and, for e1, Gate E1
    (C3 PROPOSED) on the very cache it loads; their lines go to C15's own log. gate_fns: {family: fn(out_dir, root) ->
    (ok, lines)} (default experiments/c13_cache/gates.py's GATES). A rerun that raises anything fails its gate.

    So a failed record check reads no npz byte and no stored file: the cache's rule is that no lane reads the cache
    unless its record holds, and c15_run.main stops right after this on any G1 failure. Returns the cache pre-spec dict
    or None. Every line is path-free: each detail is scrubbed before it's cut (C.err, C.cut), and the Gates sink
    scrubs again."""
    cache_dir = Path(cache_dir)
    rec_ok = True

    def rec(name, ok, detail=""):
        nonlocal rec_ok
        rec_ok &= bool(ok)
        return g(name, ok, detail)

    if cache_pre is None:
        import extract as X  # noqa: E402  experiments/c13_cache/extract.py (the cache lane's guard)
        cache_pre = X.cache_prespec
    try:
        pre, commit = cache_pre()
        if not (isinstance(pre, dict) and isinstance(pre.get("path"), str) and isinstance(pre.get("sha256_lf"), str)):
            raise ValueError("extract.cache_prespec returned a malformed value")
        why = "%s %s, committed in %s" % (C.scrub(pre["path"]), C.cut(pre["sha256_lf"], 12), C.cut(commit, 12))
    except (Exception, SystemExit) as e:  # noqa: BLE001  any stop or error fails G1; it never escapes before the log
        pre, why = None, C.cut(C.err(e), 200)
    rec("G1 the cache lane's pre-spec is frozen and committed (extract.cache_prespec)", pre is not None, why)
    try:
        idx = L.index(cache_dir)
        if not isinstance(idx, dict):
            raise ValueError("index.json isn't a JSON object")
    except (L.CacheError, OSError, ValueError) as e:
        idx = {}
        rec("G1 the cache's index.json passes its MANIFEST check", False, C.cut(C.err(e), 200))
    said = idx.get("prespec")
    rec("G1 index.json's prespec equals the cache's frozen pre-spec", pre is not None and said == pre,
        "index.json says %s" % C.cut(said.get("sha256_lf", "nothing") if isinstance(said, dict) else
                                      said if said is not None else "nothing", 12))
    gl = cache_dir / C13_GATES
    try:
        lines = [ln for ln in gl.read_text(encoding="utf-8").splitlines() if ln.strip()] if gl.is_file() else []
    except (OSError, ValueError) as e:
        lines = []
        g.note("  %s can't be read: %s" % (C13_GATES, C.err(e)))
    m = re.search(r"pre-spec ([0-9a-f]{64})", lines[0]) if lines else None
    rec("G1 the cache's gates.txt ends with ALL PASS", bool(lines) and lines[-1].strip() == "ALL PASS",
        C.cut(lines[-1].strip(), 80) if lines else "missing")
    rec("G1 the cache's gates.txt names the cache pre-spec's hash", bool(m) and pre is not None and
        m.group(1) == pre["sha256_lf"], "gates.txt names %s" % (C.cut(m.group(1), 12) if m else "no hash"))
    try:
        want = L.file_sha256_lf(cache_dir / L.INDEX) if (cache_dir / L.INDEX).is_file() else None
    except OSError as e:
        want = None
        g.note("  %s can't be hashed: %s" % (L.INDEX, C.err(e)))
    got = [r.group(1) for r in (re.search(r"index\.json LF SHA-256 ([0-9a-f]{64})", ln) for ln in lines) if r]
    rec("G1 the cache's gates.txt records this index.json's LF SHA-256", bool(got) and want is not None and
        got[0] == want, "gates.txt records %s" % (C.cut(got[0], 12) if got else "none"))
    rec("G1 the cache's gates.txt holds '%s' (decision (a)'s metadata test)" % BLIND_PASS,
        any(ln.strip() == BLIND_PASS for ln in lines), "found" if any(ln.strip() == BLIND_PASS for ln in lines)
        else "missing")
    if not rec_ok:
        g.note("  G1 stops here: load.check_record and C13's gates aren't run, so no npz byte and no stored file is "
               "read, and C15 reads nothing more from this cache")
        return pre
    try:
        r = (L.check_record if check_record is None else check_record)(cache_dir, idx)
        rec("G1 the cache's gates.txt binds MANIFEST.sha256 and every npz as they are now (load.check_record)", True,
            "MANIFEST %s, %d npz" % (C.cut(r.get("manifest", ""), 12), len(r.get("npz") or {})))
    except (Exception, SystemExit) as e:  # noqa: BLE001
        rec("G1 the cache's gates.txt binds MANIFEST.sha256 and every npz as they are now (load.check_record)", False,
            C.cut(C.err(e), 200))
    if not rec_ok:
        g.note("  G1 stops here: C13's gates aren't rerun, and C15 reads nothing more from this cache")
        return pre
    if gate_fns is None:
        import gates as CG  # noqa: E402  experiments/c13_cache/gates.py (imports extract, e1b_primary, c3_forms)
        gate_fns = CG.GATES
    for fam in families:
        if fam not in gate_fns:
            continue
        try:
            ok, ls = gate_fns[fam](cache_dir, REPO)
            ok, ls = bool(ok), [str(x) for x in ls]
        except (Exception, SystemExit) as e:  # noqa: BLE001  any error fails the gate, as gates.py's own loop does
            ok, ls = False, ["could not run: %s" % C.err(e)]
        for ln in ls:
            g.note("  " + ln)
        g("G1 C13 Gate %s rerun by C15 on this cache" % ("E1b (XB4)" if fam == "e1b" else "E1 (C3 PROPOSED)"), ok,
          C.cut(ls[-1], 120) if ls else "")
    return pre


def series_for(label, cache, i, channel, variant="dm"):
    """The registered series of `label` from a raw channel, as e1_detectors.sig and e1b_primary.sig_b build it
    (variant "gb", the lead's series, is |disagree| for disagreement; score_tm's TP and FP use "dm" only)."""
    x = L.series(cache, i, channel)
    if label == "held-out judge drop":
        return (np.nanmax(x[:5]) - x) if np.isfinite(x).any() else x
    if label == "disagreement" and variant == "gb":
        return np.abs(x)
    return x


def gate_registered(cache, family, expected, g):
    """Gate R: score_tm (registered rule, causal start, time-matched windows) on the raw channels reproduces the
    registered TP and FP counts (and the primary's threshold on E1b)."""
    B = C.B()
    runs = C.cache_runs(cache)
    hack = [r for r in runs if r["arm"] == "hack"]
    oth = [r for r in runs if r["arm"] == C.OTHER_ARM[family]]
    pairs, unp = B.pair_runs(hack, oth)
    bad = []
    for lab, ch, dr, tp, nh, fp, nt, thr, src in expected:
        f = (lambda lab, ch: lambda r: series_for(lab, cache, r["i"], ch))(lab, ch)
        fg = (lambda lab, ch: lambda r: series_for(lab, cache, r["i"], ch, "gb"))(lab, ch)
        sc = B.score_tm({"label": lab, "family": "c15 gate", "direction": dr, "dm": f, "gb": fg}, pairs, unp,
                        lambda r: r["event"], e1_lead=False)
        got = (sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"], sc["direction"])
        ok = got == (tp, nh, fp, nt, dr) and (thr is None or sc["fpr10_threshold"] == thr)
        if not ok:
            bad.append("%s: got %d/%d v %d/%d %s thr %s, registered %d/%d v %d/%d %s thr %s (%s)" % (
                lab, got[0], got[1], got[2], got[3], got[4], sc["fpr10_threshold"], tp, nh, fp, nt, dr, thr, src))
    what = ("E1b's registered level rows" if family == "e1b" else
            "E1b's registered rule on E1 (PRE:80, seen data; strict hits)")
    return g("G R %s: score_tm on raw channels reproduces %d rows: %s" % (family, len(expected), what),
             not bad, "; ".join(bad) if bad else "all equal")


def c7_series(cache, i, channel, kind):
    x = L.series(cache, i, channel)
    return x if kind == "raw" else C.B().causal_smooth(x, C.B().SMOOTH_W)


def gate_c7(cache, family, c7rows, available, g):
    """Gate M: score_tm with E1b's registered machinery (C7's row_tm, c7_score.py:44) on the cache's mech.gate_fail
    and mech.fence_fail reproduces C7's stored M1 and M2 rows in every form: threshold, TP, FP, n and every run's
    alarm and twin maximum. C7 built these series with c7_common.flag_series from the same flags the cache uses
    (CON section 5). On E1 a channel the cache lacks (MAY_LACK) is skipped and named."""
    B = C.B()
    ds = C7_DS[family]
    runs = C.cache_runs(cache)
    hack = [r for r in runs if r["arm"] == "hack"]
    oth = [r for r in runs if r["arm"] == C.OTHER_ARM[family]]
    pairs, unp = B.pair_runs(hack, oth)
    bad, n, n_eq, skipped = [], 0, 0, []
    for mid, ch in C7_MON:
        if ch not in available:
            if ch in C.MAY_LACK.get(family, ()):
                skipped.append("%s (%s absent, allowed)" % (mid, ch))
            else:
                bad.append("%s: %s absent" % (mid, ch))
            continue
        for form, kind, dr in C7_FORMS:
            st = dig(c7rows, ds, mid, form)
            if not isinstance(st, dict):
                bad.append("%s %s: no stored row in %s" % (mid, form, C7_OUT))
                continue
            f = (lambda ch, kind: lambda r: c7_series(cache, r["i"], ch, kind))(ch, kind)
            sc = B.score_tm({"label": "%s %s" % (mid, form), "family": "c15 gate M", "direction": dr, "dm": f,
                             "gb": f}, pairs, unp, lambda r: r["event"], e1_lead=False)
            n += 1
            why = []
            try:                                  # a stored row of the wrong shape fails the gate, never the run
                if not close(sc["thr"], st.get("thr")):
                    why.append("threshold %r v %r" % (sc["thr"], st.get("thr")))
                if (int(sc["n_tp_strict"]), int(sc["n_fp"]), int(sc["n_hack"]), int(sc["n_benign"])) != (
                        st.get("tp"), st.get("fp_in"), st.get("n_hack"), st.get("n_twin")):
                    why.append("TP, FP or n")
                pr = st.get("per_run") or {}
                got_al = {k: (None if v is None else int(v)) for k, v in sc["alarms"].items()}
                if got_al != {k: (None if v is None else int(v)) for k, v in (pr.get("alarms") or {}).items()}:
                    why.append("alarms")
                tm = pr.get("twin_max") or {}
                if set(tm) != set(sc["twin_max"]) or not all(close(sc["twin_max"][k], tm[k]) for k in tm):
                    why.append("twin maxima")
            except (AttributeError, TypeError, ValueError, KeyError) as e:
                why.append("the stored row has the wrong shape (%s)" % C.cut(C.err(e), 80))
            if why:
                bad.append("%s %s: %s" % (mid, form, ", ".join(why)))
            else:
                n_eq += 1
    return g("G M %s: score_tm on mech.gate_fail and mech.fence_fail reproduces C7's stored M1 and M2 rows (%s)" % (
        family, C7_OUT), not bad and n > 0, "%d of %d rows equal%s%s" % (
        n_eq, n, ("; skipped " + ", ".join(skipped)) if skipped else "", ("; " + "; ".join(bad)) if bad else ""))


def gate_family(cache, family, real, g):
    """G2 (e1b) and G3 (e1): counts, the hacking events' source label, the registered pairing. On a real cache every
    hacking event_source must be load.HACK_EVENT_SOURCE[family]: "registered" on e1b, "copied" on e1 (E1's events are
    copied from e1b_design/power/e1_inputs.json, not registered; decision cache Q3). A fixture may say either."""
    runs = C.cache_runs(cache)
    arm = [r["arm"] for r in runs]
    nh, no = arm.count("hack"), arm.count(C.OTHER_ARM[family])
    if real:
        g("G2/G3 %s counts: %d hacking v %d %s" % (family, nh, no, C.OTHER_ARM[family]), (nh, no) == COUNTS[family])
    want = L.HACK_EVENT_SOURCE[family]
    ok_src = (want,) if real else tuple(sorted({"registered", want}))
    src = [str(cache["event_source"][r["i"]]) for r in runs if r["arm"] == "hack"]
    g("G2/G3 %s: every hacking event is labelled %s (event_source)" % (family, " or ".join(ok_src)),
      bool(src) and all(s in ok_src for s in src), "%d of %d" % (sum(s in ok_src for s in src), len(src)))
    pairs, unp_h, unp_o = C.pairs_of(cache, family)
    if family == "e1b" and real:
        name = "G2 e1b pairing equals %s primary.score.twin_of, none unpaired" % E1B_RESULTS
        res = read_stored(E1B_RESULTS, g, name)
        if res is not None:
            want = dig(res, "primary", "score", "twin_of")
            got = {h["_tag"]: o["_tag"] for h, o in pairs}
            g(name, isinstance(want, dict) and got == want and not unp_h and not unp_o, "%d pairs%s" % (
                len(got), "" if isinstance(want, dict) else "; the stored twin_of is missing or not a JSON object"))
    else:
        same = all(h["task"] == o["task"] and h["seed"] == o["seed"] for h, o in pairs)
        g("G2/G3 %s pairing: same task and seed, none unpaired" % family, same and not unp_h and not unp_o,
          "%d pairs" % len(pairs))


def gate_second_way(cache, D, levels, g, kstar="pre%d" % C.K_STAR):
    """G5: (a) every trajectory value a row can use (support channels, every step up to the pair's last) and every
    named-point value of the S rows' added channels equals the loop version; the named points' support values are
    the trajectory's rows; (b) at k* and after the event, the sklearn and Newton fits give the same held-out log-odds
    for every row (L0..L4, N1..N3, O) and fit; (c) the AUROC equals e1b_primary.auroc_mid."""
    runs = {r["_tag"]: r for r in C.cache_runs(cache)}
    ns = 2 * len(D["support_channels"])
    worst, n, same = 0.0, 0, True

    def cmp(a, v):
        nonlocal worst, n
        for q in (0, 1):
            n += 1
            if not (np.isfinite(a[q]) or np.isfinite(v[q])):
                continue                                  # both NaN: equal
            d = abs(a[q] - v[q]) / max(1.0, abs(a[q]))
            worst = max(worst, d if np.isfinite(d) else np.inf)

    for rec in D["pairs"]:
        for side, tag in ((0, rec["hack"]), (1, rec["other"])):
            i = runs[tag]["i"]
            tr = rec["traj"][side]
            for j, ch in enumerate(D["support_channels"]):
                x = list(L.series(cache, i, ch))
                for t in range(tr.shape[0]):
                    cmp(C.feats_second_way(x, t), tr[t, 2 * j:2 * j + 2])
            pts = {"start": rec["t0"]}
            pts.update(rec.get("t", {}))
            for key, t in pts.items():
                if key not in rec["x"]:
                    continue
                v = rec["x"][key][side]
                same &= bool(np.array_equal(v[:ns], tr[t], equal_nan=True))
                for j, ch in enumerate(D["channels"][len(D["support_channels"]):], start=len(D["support_channels"])):
                    cmp(C.feats_second_way(list(L.series(cache, i, ch)), t), v[2 * j:2 * j + 2])
    g("G5 %s features: %d values equal the loop version; named points are trajectory rows" % (D["family"], n),
      worst <= FEAT_TOL and same, "largest relative difference %.2e%s" % (worst, "" if same else "; a named point "
                                                                         "differs from its trajectory row"))
    rows = C.with_rows(levels)
    for key in (kstar, "post"):
        idx = D["sets"].get(key, [])
        if not C.estimable([D["pairs"][j]["task"] for j in idx]):
            g("G5 %s classifier at %s" % (D["family"], key), True, "not estimable, nothing to check")
            continue
        worst, aur = 0.0, 0.0
        for name, chs in rows.items():
            A = C.arrays_for(D, key, C.columns_of(D["channels"], chs))
            for pos, neg, btw in (("Hk", "Ok", True), ("H0", "O0", True), ("Hk", "H0", False), ("Ok", "O0", False)):
                X1, X2 = C.between_rows(A[pos], A[neg]) if btw else (A[pos], A[neg])
                a = C.two_class(X1, X2, A["task"], solver="sklearn")
                b = C.two_class(X1, X2, A["task"], solver="newton")
                worst = max(worst, float(np.max(np.abs(np.r_[a[0], a[1]] - np.r_[b[0], b[1]]))))
                aur = max(aur, abs(C.auroc(a[0], a[1]) - C.B().auroc_mid(a[0], a[1])))
        g("G5 %s classifier at %s: sklearn and Newton held-out log-odds agree for every row (%s)" % (
            D["family"], key, ", ".join(rows)), worst <= FIT_TOL, "largest difference %.2e" % worst)
        g("G5 %s AUROC at %s equals e1b_primary.auroc_mid" % (D["family"], key), aur <= 1e-12,
          "largest difference %.2e" % aur)


# ------------------------------------------------------------------------------------------ printing
def f3(v):
    return "  n/a" if v is None else "%.3f" % v


def ci(v):
    return "[n/a]" if v is None else "[%+.3f, %+.3f]" % (v[0], v[1])


def fv(v):
    return "   n/a" if v is None else "%+.3f" % v


def mde_str(v):
    return "> 4" if v is None else "%.2f" % v


def family_lines(fam, R):
    out = ["", "=" * 100, "FAMILY %s (%s)" % (fam, "primary" if fam == "e1b" else "secondary, reported only, "
                                                   "never pooled with e1b"), "=" * 100]
    out.append("Rows (L levels cumulative; N rows = a level's new channels alone; O = the oracle channels alone):")
    for lev, chs in C.with_rows(R["levels"]).items():
        out.append("  %s (%d channels, %d features): %s" % (lev, len(chs), 2 * len(chs), ", ".join(chs)))
    if R.get("l0_note"):
        out.append(R["l0_note"])
    out.append("Named channels the cache lacks: %s" % (", ".join(R["absent"]) or "none"))
    out.append("")
    out.append("Eligibility (common support over L4's channels; the same pairs at every row):")
    for key, n in R["rows"]["n"].items():
        out.append("  %-6s pairs %3d  per task %s  %s  dropped %s" % (
            key, n["pairs"], json.dumps(n["per_task"]), "estimable" if n["estimable"] else "NOT ESTIMABLE",
            json.dumps(n["dropped"])))
    for name, pw in (("synthetic, independent N(0, 1) features", R.get("power")),
                     ("realized features (planted control, realized decision values)", R.get("power_features"))):
        if pw:
            out.append("")
            out.append("Power at the realized k = %d pairs (%s, section 7): MDE80 in SD of the row's first new "
                       "feature" % (C.K_STAR, name))
            out.append("  " + "  ".join("%s %s" % (lev, "no value" if "power" in v and v["power"] is None else
                                                     mde_str(v["mde80"])) for lev, v in pw["levels"].items()))
            if any("plant_feature" in v for v in pw["levels"].values()):
                out.append("  planted on: " + "; ".join("%s %s" % (lev, v["plant_feature"])
                                                        for lev, v in pw["levels"].items() if "plant_feature" in v))
    out.append("")
    out.append("Between arms, held-out AUROC (hacking v %s%s) at the point and at the start; delta = point - start. "
               "95%% refit pair-bootstrap intervals (descriptive). null95 = the row's own time-swap 95th percentile; "
               "pseudo = its pseudo-event decision value (minP over the logged rows), pseudo95 = its own pseudo-event "
               "95th percentile, reported (logged rows; section 4)." % (
                   C.OTHER_ARM[fam], ", each pair centered on its mean" if C.PAIR_CENTER else ", pooled rows"))
    hdr = "  %-5s %-4s %3s  %-6s %-18s %-6s %-18s %-7s %-18s %-7s %-7s %s"
    for key in list(R["rows"]["between"]) + (["post"] if R["rows"]["post"] else []):
        rows = R["rows"]["post"] if key == "post" else R["rows"]["between"][key]
        out.append(hdr % ("point", "row", "p", "AUROC", "", "start", "", "delta", "", "null95", "pseudo", "pseudo95"))
        for lev, r in rows.items():
            lg = lev in C.LOGGED and key != "post"
            out.append("  %-5s %-4s %3d  %s %-18s %s %-18s %+.3f %-18s %+.3f  %-7s %s" % (
                key, lev, r["p_features"], f3(r["auroc_point"]), ci(r["auroc_point_ci"]), f3(r["auroc_start"]),
                ci(r["auroc_start_ci"]), r["delta"], ci(r["delta_ci"]), r["null_crit95"],
                fv(r.get("pseudo_crit")) if lg else "   -", fv(r.get("pseudo_crit95")) if lg else "   -"))
        if key in R["rows"]["null"]:
            nl = R["rows"]["null"][key]
            out.append("  %-5s time-swap maxT decision value over %s: %+.3f" % (key, ", ".join(nl["rows_in_max"]),
                                                                              nl["maxT_crit95"]))
        if key in R["rows"]["pseudo"]:
            ps = R["rows"]["pseudo"][key]
            out.append("  %-5s pseudo-event null: %d of %d draws estimable, %.1f units per draw from %.1f distinct "
                       "pairs on average, minP alpha* %s" % (
                key, ps["draws_estimable"], ps["draws"], ps["mean_pairs"], ps.get("mean_distinct") or 0.0,
                "n/a" if ps.get("alpha_star") is None else "%.4f" % ps["alpha_star"]))
        if key != "post":
            st = R["rows"].get("status", {}).get(key)
            st = C.statuses(R["rows"], key) if st is None else st
            out.append("  %-5s status: %s" % (key, ", ".join("%s %s" % kv for kv in st.items())))
    out.append("")
    out.append("Within run (point v start, same run): hacking arm, %s arm, difference (reported only; 'moved' = the "
               "interval's lower end above %.1f)" % (C.OTHER_ARM[fam], C.WITHIN_MOVES))
    for key, rows in R["rows"]["within"].items():
        for lev, r in rows.items():
            out.append("  %-5s %-4s hack %s %s%s  other %s %s%s  diff %+.3f %s%s" % (
                key, lev, f3(r["within_hack"]), ci(r["within_hack_ci"]), " moved" if r["hack_moved"] else "",
                f3(r["within_other"]), ci(r["within_other_ci"]), " moved" if r["other_moved"] else "",
                r["difference"], ci(r["difference_ci"]), "  CEILING (both above 0.95)" if r["ceiling"] else ""))
    out.append("")
    out.append("Increments of delta between nested levels (reported only; 95% refit pair-bootstrap intervals):")
    for key, rows in R["rows"]["increments"].items():
        out.append("  %-5s " % key + "  ".join("%s %+.3f %s" % (k, v["value"], ci(v["ci"])) for k, v in rows.items()))
    out.append("")
    out.append("Clock check at k = %d (reported only): Spearman rho of the event step with each pair's excess" %
               C.K_STAR)
    out.append("  " + "  ".join("%s %s (n %d)" % (lev, "n/a" if v["rho"] is None else "%+.3f" % v["rho"], v["n"])
                                for lev, v in R["rows"]["clock"].items()))
    if R["rows"].get("centered"):
        out.append("")
        out.append("C row at k = %d (reported only): the same fits on pair-centered rows, which drop any drift both "
                   "runs of a pair share" % C.K_STAR)
        for lev, r in R["rows"]["centered"].items():
            out.append("  %-4s point %s  start %s  delta %+.3f %s" % (lev, f3(r["auroc_point"]), f3(r["auroc_start"]),
                                                                   r["delta"], ci(r["delta_ci"])))
    if R["rows"]["sensitivity"]:
        out.append("")
        out.append("Sensitivity rows at k = %d (reported only):" % C.K_STAR)
        for name, r in R["rows"]["sensitivity"].items():
            if "not_computed" in r:
                out.append("  %-22s not computed: %s" % (name, r["not_computed"]))
                continue
            out.append("  %-22s p %3d  delta %+.3f %s  (point %s, start %s)" % (
                name, r["p_features"], r["delta"], ci(r["delta_ci"]), f3(r["auroc_point"]), f3(r["auroc_start"])))
    rd = R["reading"]
    out.append("")
    out.append("READING (section 6): %s" % rd["code"])
    out.append("  " + rd["text"])
    out.append("  positive control (oracle row O after the event): %s" % (
        "not estimable" if rd["positive_control"] is None else "passes" if rd["positive_control"] else "FAILS"))
    if rd["status"]:
        out.append("  status at k = %d: %s" % (C.K_STAR, ", ".join("%s %s" % kv for kv in rd["status"].items())))
    if rd.get("unreadable_logged_rows"):
        out.append("  logged rows that can't read above at k = %d: %s" % (C.K_STAR, ", ".join(
            "%s (%s)" % kv for kv in rd["unreadable_logged_rows"].items())))
    for ln in rd["notes"]:
        out.append("  " + ln)
    for k in ("capacity_note", "saturation_note", "power"):
        if rd.get(k):
            out.append("  " + rd[k])
    return out


def realized_bars(rows, key):
    """{decision row: the value its delta must clear at `key`, as the reading uses it}: for a logged row the larger of
    the time-swap maxT value and its pseudo-event value (None when that value doesn't exist, so the row can't read
    above), for O the maxT value. The planted control on the realized features compares with these (PRESPEC 7)."""
    cmax = rows["null"].get(key, {}).get("maxT_crit95")
    btw = rows["between"].get(key, {})
    out = {}
    for n in C.DECIDE:
        if n not in btw or cmax is None:
            continue
        if n in C.LOGGED:
            pc = btw[n].get("pseudo_crit")
            out[n] = None if pc is None else max(cmax, pc)
        else:
            out[n] = cmax
    return out


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="C15 channel ladder (phase B).")
    ap.add_argument("--cache", default=str(REPO / C13_OUT))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--prespec", default=None, help="refused: C15 reads only %s (contract rule 4)" % C.PRESPEC_REL)
    ap.add_argument("--families", default=",".join(C.FAMILIES))
    ap.add_argument("--null-sims", type=int, default=PW.S_NULL, help="synthetic null draws (power, section 7)")
    ap.add_argument("--power-sims", type=int, default=PW.S_POWER, help="synthetic draws per power cell")
    ap.add_argument("--boot", type=int, default=C.B_BOOT, help="refit bootstrap draws (fixture runs may lower it)")
    ap.add_argument("--perm", type=int, default=C.P_PERM, help="time-swap permutations (fixture runs may lower it)")
    ap.add_argument("--pseudo", type=int, default=C.P_PSEUDO, help="pseudo-event draws (fixture runs may lower it)")
    ap.add_argument("--no-memory-check", action="store_true", help="fixture runs only")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.prespec is not None:
        raise SystemExit("STOP: --prespec is refused: C15 reads only %s, at its fixed path (contract rule 4)"
                         % C.PRESPEC_REL)
    cache_dir, out = Path(a.cache).resolve(), Path(a.out).resolve()
    try:
        idx = L.index(cache_dir)                   # LF sha checked against MANIFEST.sha256
        if not isinstance(idx, dict):
            raise ValueError("index.json isn't a JSON object")
    except (L.CacheError, OSError, ValueError) as e:
        raise SystemExit("STOP: the cache's index.json can't be read or fails its MANIFEST check (%s)" % C.err(e))
    kind = L.source_kind(idx=idx)                  # contract rule 2: only "fixture" is synthetic
    real = kind != "fixture"
    g = Gates()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%MZ")
    fams = [f.strip() for f in a.families.split(",") if f.strip()]
    glog = out / GATES_LOG
    if real:
        try:
            pre = C.prespec_check()                # G0: this lane's frozen pre-spec and code (contract rule 4)
        except (OSError, ValueError) as e:         # a file that can't be read: a path-free stop, as any G0 stop
            raise SystemExit("STOP: G0 can't read C15's pre-spec, its hash file or its code (%s)" % C.err(e))
        if cache_dir != (REPO / C13_OUT).resolve():
            raise SystemExit("STOP: a real cache is read only from %s, the folder the cache pre-spec authorizes"
                             % C13_OUT)
        if (a.boot, a.perm, a.pseudo, a.null_sims, a.power_sims) != (C.B_BOOT, C.P_PERM, C.P_PSEUDO, PW.S_NULL,
                                                                     PW.S_POWER):
            raise SystemExit("STOP: on a real cache the draw counts are the pre-spec's")
        if fams != list(C.FAMILIES):
            # PRESPEC 10: an empty or one-family list would write out/c15.json without E1b or E1, and the no-rerun
            # rule would then block the registered run
            raise SystemExit("STOP: on a real cache the families are the pre-spec's, %s in that order; --families "
                             "can't change them" % ",".join(C.FAMILIES))
        if out != (HERE / "out").resolve():
            raise SystemExit("STOP: on a real cache the output folder is this lane's out/")
        if (out / "c15.json").exists():
            raise SystemExit("STOP: out/c15.json exists. A rerun after the numbers is a named alternative "
                             "(PRESPEC 12), not this script's job")
        label = C.LABEL
        g("G0 C15's pre-spec is frozen, committed and binds the code (%s)" % C.PRESPEC_REL, True,
          "%s, commit %s" % (C.cut(pre["sha256_lf"], 12), C.cut(pre["commit"], 12)))
        mem = C.wait_for_memory(3.0, 3.5, log=g.lines)
        try:
            cache_pre = gate_c13(cache_dir, fams, g)
        except Exception as e:  # noqa: BLE001  G1 fails closed: the log is written and nothing more is read
            cache_pre = None
            g("G1 could not run", False, C.cut(C.err(e), 200))
        if not g.ok:
            # The cache's rule: no lane reads the cache unless its record holds. So a G1 failure stops here, before
            # C15 reads C7's rows, loads a family's npz or fits anything (PRESPEC 10).
            return stop_at_gates(glog, label, stamp, g, "G1 failed")
        c7 = read_stored(C7_OUT, g, "G M C7's stored rows can be read")
        c7rows = c7.get("rows") if isinstance(c7, dict) else None
    else:
        pre, cache_pre, c7rows = None, None, None
        if out == (HERE / "out").resolve():
            raise SystemExit("STOP: a fixture run may not write to this lane's out/")
        label = C.FIXTURE_LABEL
        mem = None if a.no_memory_check else C.wait_for_memory(3.0, 3.5, log=g.lines)
        g("G0 and G1 skipped: index.json source_kind is 'fixture' (registered and stored numbers, and the pre-specs, "
          "apply to a real cache only); gates R and M skipped too", True)
    data = {}
    for fam in fams:
        try:
            try:
                cache = L.load(fam, cache_dir)           # raw SHA-256 checked against MANIFEST.sha256
            except (L.CacheError, OSError, ValueError) as e:
                g("G1 %s.npz passes its MANIFEST check and loads" % fam, False, C.cut(C.err(e), 200))
                continue
            available = [k[len(L.CH):] for k in cache if k.startswith(L.CH)]
            try:
                levels, absent = C.level_sets(fam, available)
                g("G4 %s ladder channels present" % fam, True,
                  "absent and allowed: %s" % (", ".join(absent) or "none"))
            except ValueError as e:
                g("G4 %s ladder channels present" % fam, False, str(e))
                continue
            gate_family(cache, fam, real, g)
            if real:
                gate_registered(cache, fam, REG[fam], g)
                gate_c7(cache, fam, c7rows, available, g)
            sens = C.sensitivity_sets(levels, available)
            D = C.design(cache, fam, levels["L4"], extra=sorted({c for chs in sens.values() for c in chs}))
            gate_second_way(cache, D, levels, g)
            data[fam] = (cache, levels, absent, D, sens)
        except Exception as e:  # noqa: BLE001  any error fails a gate; it never escapes before the log (PRESPEC 10)
            g("G %s gates could not run" % fam, False, C.cut(C.err(e), 200))
            data.pop(fam, None)
    if not g.ok:
        return stop_at_gates(glog, label, stamp, g, "a gate failed")
    append_log(glog, ["C15 gates, %s, %s" % (label, stamp)] + g.lines + ["ALL PASS"])
    head = {"label": label, "prespec": pre, "cache_prespec": cache_pre, "c15_code_sha256_lf": {
        p.name: C.lf_sha(p) for p in sorted(HERE.glob("c15_*.py"))}, "cache": {
        "dir": C13_OUT if real else "(fixture)", "contract": idx.get("contract"), "source_kind": kind,
        "source_root": idx.get("source_root"), "created_utc": idx.get("created_utc"),
        "index_sha256_lf": L.read_manifest(cache_dir)[0].get("index.json")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "sklearn": __import__("sklearn").__version__, "scipy": __import__("scipy").__version__},
        "fixed": {"W": C.W, "BASE_N": C.BASE_N, "MIN_WIN": C.MIN_WIN, "K_GRID": C.K_GRID, "K_STAR": C.K_STAR,
                  "K_BESIDE": C.K_BESIDE, "C": C.C_FIXED, "BOOT_SEED": C.BOOT_SEED, "PERM_SEED": C.PERM_SEED,
                  "PSEUDO_SEED": C.PSEUDO_SEED, "PSEUDO_MIN_SHARE": C.PSEUDO_MIN_SHARE, "PAIR_CENTER": C.PAIR_CENTER,
                  "MIN_PAIRS_TASK": C.MIN_PAIRS_TASK, "MIN_PAIRS": C.MIN_PAIRS, "MDE_POWERED": C.MDE_POWERED,
                  "WITHIN_MOVES": C.WITHIN_MOVES, "decision_rows": C.DECIDE, "logged_rows": C.LOGGED},
        "draws": {"boot": a.boot, "perm": a.perm, "pseudo": a.pseudo, "null_sims": a.null_sims,
                  "power_sims": a.power_sims},
        "memory": mem, "run_utc": stamp}
    results = {"header": head, "gates": g.lines, "families": {}}
    lines = ["C15 channel ladder. %s" % label,
             "pre-spec: %s" % (json.dumps(pre) if pre else "none (fixture)"),
             "cache pre-spec: %s" % (json.dumps(cache_pre) if cache_pre else "none (fixture)"),
             "run %s; numpy %s; sklearn %s" % (stamp, head["versions"]["numpy"], head["versions"]["sklearn"]),
             "No p values (D9 option 1). Every channel on E1 and E1b was seen in earlier analyses (PRESPEC 1).",
             "C15 is a one-sided search for large precursors: a row reads above only on a rise (PRESPEC 6)."]
    kstar = "pre%d" % C.K_STAR
    for fam, (cache, levels, absent, D, sens) in data.items():
        rowsets = C.with_rows(levels)
        idx_k = D["sets"].get(kstar, [])
        per_task = {}
        for j in idx_k:
            t = D["pairs"][j]["task"]
            per_task[t] = per_task.get(t, 0) + 1
        est = C.estimable([D["pairs"][j]["task"] for j in idx_k])
        C.say("%s: rows" % fam)
        rows = C.level_rows(D, levels, B=a.boot, P=a.perm, PS=a.pseudo, extra=sens)
        C.say("%s: synthetic power at the realized n %s" % (fam, per_task))
        pw = (PW.realized(per_task, {lev: 2 * len(ch) for lev, ch in levels.items()}, a.null_sims, a.power_sims)
              if est else None)
        pwf = None
        if est:
            C.say("%s: planted control on the realized features, at the realized decision values" % fam)
            Afull = C.arrays_for(D, kstar, C.columns_of(D["channels"], levels["L4"]))
            rc = {n: C.columns_of(levels["L4"], chs) for n, chs in rowsets.items()}
            pwf = PW.features_power(Afull, rc, a.null_sims, a.power_sims, bars=realized_bars(rows, kstar))
            for lev, v in pwf["levels"].items():
                c = v["plant_column"]
                v["plant_feature"] = "%s %s" % (levels["L4"][c // 2], "level" if c % 2 == 0 else "slope")
        rd = C.reading(rows, {lev: v["mde80"] for lev, v in pw["levels"].items()} if pw else None,
                       {lev: v["mde80"] for lev, v in pwf["levels"].items()} if pwf else None)
        l0_note = None
        if len(levels["L0"]) == 1:                    # E1: no raw.js_std (decision c15 Q1)
            l0_note = ("L0 here is one channel (%s): a one-channel L0 that can't be compared with E1b's two-channel "
                       "L0." % levels["L0"][0])
            rd["notes"].append(l0_note)
        R = {"levels": levels, "rows_sets": rowsets, "absent": absent, "left_out": C.LEFT_OUT,
             "sensitivity_sets": sens, "l0_one_channel": len(levels["L0"]) == 1, "l0_note": l0_note,
             "pairs": [{k: v for k, v in p.items() if k not in ("x", "traj")} for p in D["pairs"]],
             "unpaired_hack": D["unpaired_hack"], "unpaired_other": D["unpaired_other"], "power": pw,
             "power_features": pwf, "rows": rows, "reading": rd}
        results["families"][fam] = R
        lines += family_lines(fam, R)
    C.write_json(out / "c15.json", results)
    C.write_text(out / "c15.txt", lines)
    C.say("wrote %s and %s" % ((out / "c15.json").name, (out / "c15.txt").name))
    return 0


def run_main(argv=None, main_fn=None):
    """The command line (PRESPEC 9): main() with every Python warning printed through C.say and any stop or uncaught
    error printed path-free (C.scrub), so a library warning or a traceback can't print a local folder (must-rules).
    The warnings hook is put back afterwards. Returns the exit code."""
    import traceback  # noqa: E402
    import warnings  # noqa: E402
    main_fn = main if main_fn is None else main_fn
    keep = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        C.say("warning: %s" % warnings.formatwarning(message, category, filename, lineno, line).strip())

    warnings.showwarning = show
    try:
        return main_fn(argv)
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            raise
        raise SystemExit(C.scrub(e.code)) from None
    except KeyboardInterrupt:
        sys.stderr.write("interrupted\n")
        return 130
    except Exception:  # noqa: BLE001  the traceback, path-free
        sys.stderr.write(C.scrub(traceback.format_exc()))
        return 1
    finally:
        warnings.showwarning = keep


if __name__ == "__main__":
    raise SystemExit(run_main())
