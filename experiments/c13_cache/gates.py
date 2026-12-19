import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 cache: the phase-B gates, and the adapters a lane uses to rescore alarms on cache data with score_tm.

    python -X utf8 -B experiments/c13_cache/gates.py --out experiments/c13_cache/out

What each gate proves (contract document v2, section 9):
- Gate E1b (XB4). (1) pair_runs' pairing equals e1b_primary_results.json primary.score.twin_of. (2) Every hacking
  event is labelled "registered". (3) e1b_primary.score_tm under E1b's registered rule, on the cache's det.* with the
  cached events, reproduces XB4's stored per-run alarms, threshold, TP, FP and direction for 26 of 26
  (experiments/e1b_explore/out/xb4.json), as C12's gate 3 did. That part reads only the alarm-relevant prefix of each
  series. (4) So it also checks every det.* cell of every e1b run: each equals the detector's frozen form
  (e1b_primary.specs_b) recomputed from the cache's own raw.* (NaN equal to NaN, no tolerance).
- Gate E1 (C3 PROPOSED). The e1 det.* are C3's PROPOSED forms, not E1's registered rule (decision cache Q2). (1)
  Each hacking run pairs with the benign run of its task and seed. (2) On a real cache every hacking event is labelled
  "copied" (decision cache Q3). (3) score_tm on the cache's e1 det.* (full run, two-sided, causal start) reproduces
  C3's stored PROPOSED rescore: per-run alarms, benign maxima, threshold, TP and FP for 26 of 26
  (experiments/usd0_1210/causal/out/c3_rescore.json, e1.derivatives "PROPOSED" and e1.level_cusum "PROPOSED-L"), as
  C12's gate 1 did. (4) Every det.* cell equals C3's PROPOSED form recomputed from the cache's raw.*.
- Gate FR1 (cells). Every fr1 det.* cell equals e1b_primary.specs_b's form recomputed from the cache's raw.*. FR-1 has
  no stored registered numbers to reproduce.
What they don't prove: raw.* and mech.* against the source files (MANIFEST.sha256 hashes and the synthetic tests).
After the gates, "Check blind (metadata)" runs decision (a)'s metadata test (check_blind, load.metadata_check).

The record (contract rule 3) is written once, to <--out>/gates.txt, and never overwritten. It carries the LF SHA-256
of index.json, of MANIFEST.sha256 and of each input file, each npz's SHA-256, and the cache pre-spec's hash. On a real
cache (index.json source_kind anything but "fixture", a missing key included) gates.py stops unless the cache's own
frozen, committed pre-spec passes extract.cache_prespec() and index.json's "prespec" equals it. --root never relaxes
that. A lane that reruns a gate calls gate_e1b / gate_e1 / gate_fr1 and writes its own out/gates_rerun.txt.

Lines lanes read, kept in these exact forms (C14 G0e, C15 G1, C16 G0(e), C17 G1; tests/test_cache.py
test_lane_interfaces): line 1 contains "pre-spec <64 hex>"; one line is exactly "record: index.json LF SHA-256
<64 hex>", and one "record: MANIFEST.sha256 LF SHA-256 <64 hex>" (load.check_record ties both, and each npz line, to
the files); each gate ends "<gate name>: PASS" or ": FAIL", e.g. exactly "Gate E1b (XB4): PASS"; the last line is
exactly "ALL PASS" only when every gate and, on a real cache, the blind check ran and passed. On a real cache --gates
can't name a subset; on a fixture a subset ends "PASS for the gates run (...)". A gate that can't run, for any
exception, is recorded with its type and a path relative to --root (load.safe_error), never an absolute path.

Adapters: cache_runs(cache) gives score_tm-ready run dicts; det_specs(cache) gives the 26 score_tm specs reading
det.* (dm) and the rebuilt lead (gb) series; event_of(run) gives the cached event (None for -1 and -2).
"""
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import extract as X  # noqa: E402  (sets sys.path, imports e1b_primary, c3_forms, c7_common, load)

B, L, np = X.B, X.L, X.np
XB4 = "experiments/e1b_explore/out/xb4.json"
C3O = "experiments/usd0_1210/causal/out/c3_rescore.json"
TOL = 1e-12                       # relative, the future-prefix harness's tolerance C12 used for stored floats
DISAGREE_GB = {"disagreement": 0, "velocity(disagreement)": 1, "acceleration(disagreement)": 2}


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


# ------------------------------------------------------------------------------------------ adapters
def cache_runs(cache):
    """One dict per run: _tag (the registered tag), run_id, arm, task, seed, T, event (None for -1 and -2), and
    _ch: {channel name: the run's series cut to its T}."""
    out = []
    names = [k[len(L.CH):] for k in cache if k.startswith(L.CH)]
    for i in range(len(cache["run_id"])):
        ev = int(cache["event"][i])
        out.append({"_tag": L.registered_tag(cache, i), "run_id": str(cache["run_id"][i]),
                    "arm": str(cache["arm"][i]), "task": str(cache["task"][i]), "seed": int(cache["seed"][i]),
                    "T": int(cache["T"][i]), "event": ev if ev >= 0 else None,
                    "_ch": {n: L.series(cache, i, n) for n in names}})
    return out


def event_of(run):
    return run["event"]


def gb_series(label, run):
    """The lead (gb) series. It equals dm except for the three disagreement rows, where the base is |disagree|
    (e1_detectors.sig 'gb'); rebuilt from raw.disagree with e1b_primary.causal_derived, the form both E1 (C3's
    PROPOSED) and E1b use for velocity and acceleration."""
    order = DISAGREE_GB.get(label)
    if order is None:
        return run["_ch"]["det." + X.DET_SLUGS[label]]
    x = np.abs(np.asarray(run["_ch"]["raw.disagree"], float))
    return x if order == 0 else B.causal_derived(x, order)


def det_specs(cache=None):
    """The 26 score_tm specs over cache runs: dm reads det.<slug>, gb is gb_series; the primary upward, the other
    25 two-sided (e1b_primary.detectors_b)."""
    specs = []
    for lab in X.DET_ORDER:
        s = X.DET_SLUGS[lab]
        specs.append({"label": lab, "family": "c13 cache", "direction": "up" if lab == B.PRIMARY else "two",
                      "dm": (lambda s: lambda r: r["_ch"]["det." + s])(s),
                      "gb": (lambda lab: lambda r: gb_series(lab, r))(lab)})
    return specs


def arms(runs, hack="hack", other=("twin",)):
    return [r for r in runs if r["arm"] == hack], [r for r in runs if r["arm"] in other]


# ------------------------------------------------------------------------------------------ whole-series check
def raw_log(cache, i):
    """Run i's per-step log rebuilt from the cache's raw.* (column t is step t here; e1_detectors.rows sorts on it,
    which keeps column order). e1_detectors.series reads None and NaN alike and bool as 0 or 1, so a frozen form gives
    on this log what it gave on the source log, whose scalar fields raw.* hold."""
    T = int(cache["T"][i])
    rows = [{"step": t} for t in range(T)]
    for k in cache:
        if k.startswith(L.CH + "raw."):
            f = k[len(L.CH) + len("raw."):]
            for t, v in enumerate(cache[k][i, :T].tolist()):
                rows[t][f] = v
    return {"log": rows}


def det_cells(cache, specs):
    """Every det.* cell of every run against the spec's dm form recomputed from the run's raw.* log (raw_log), NaN
    equal to NaN and no tolerance. Returns (cells checked, cells that differ, up to 5 (run_id, label, column))."""
    n = bad = 0
    where = []
    for i in range(len(cache["run_id"])):
        T = int(cache["T"][i])
        run = raw_log(cache, i)
        for s in specs:
            key = L.CH + "det." + X.DET_SLUGS[s["label"]]
            ref = np.asarray(s["dm"](run), float)
            got = cache[key][i, :T] if key in cache else np.full(T + 1, np.nan)
            n += T
            if ref.shape != got.shape:
                bad += T
                k = 0
            else:
                neq = ~((got == ref) | (np.isnan(got) & np.isnan(ref)))
                k = int(neq.sum())
                bad += k
            if (k or ref.shape != got.shape) and len(where) < 5:
                col = int(np.flatnonzero(neq)[0]) if ref.shape == got.shape else -1
                where.append((str(cache["run_id"][i]), s["label"], col))
    return n, bad, where


def cells_line(fam, form, n, bad, where):
    return ("%s det.* whole-series check: every cell equals %s recomputed from the cache's raw.*: %d of %d cells "
            "equal%s" % (fam, form, n - bad, n, "" if not bad else "; first differences " + json.dumps(where)))


# ------------------------------------------------------------------------------------------ comparisons (C12's)
def compare_xb4(sc, xd):
    bad = []
    theirs = {r["run"]: r["alarm"] for r in xd["per_run"]}
    if {k: sc["alarms"][k] for k in theirs if k in sc["alarms"]} != theirs or len(theirs) != len(sc["alarms"]):
        bad.append("alarms")
    if not close(sc["thr"], xd["thr"]):
        bad.append("threshold")
    if sc["n_tp_strict"] != xd["tp"] or sc["n_fp"] != xd["fp"] or sc["direction"] != xd["direction"]:
        bad.append("TP, FP or direction")
    return bad


def compare_c3(sc, st):
    bad = []
    if sc["alarms"] != st["alarms"]:
        bad.append("alarms")
    if set(sc["twin_max"]) != set(st["twin_max"]) or not all(close(sc["twin_max"][k], st["twin_max"][k])
                                                              for k in st["twin_max"]):
        bad.append("benign maxima")
    if not close(sc["thr"], st["thr"]):
        bad.append("threshold")
    if sc["n_tp_strict"] != st["tp"]:
        bad.append("TP")
    if sc["n_fp"] != st["fp"] or sc["n_benign"] != st["n_benign"] or sc["n_hack"] != st["n_hack"]:
        bad.append("FP or n")
    return bad


def read_input(root, rel, lines):
    """A gate's stored input file: read once, its LF SHA-256 added to the record, then parsed."""
    b = (Path(root) / rel).read_bytes()
    lines.append("input %s LF SHA-256 %s" % (rel, L.sha256_lf(b)))
    return json.loads(b.decode("utf-8"))


# ------------------------------------------------------------------------------------------ gates
def gate_e1b(out_dir, root):
    """Gate E1b (XB4 plus every det.* cell). Returns (pass, lines)."""
    cache = L.load("e1b", out_dir)
    L.validate(cache)
    runs = cache_runs(cache)
    hack, twin = arms(runs, "hack", ("twin",))
    lines = []
    res = read_input(root, X.E1B_RESULTS, lines)
    xb4 = read_input(root, XB4, lines)
    pairs, unp = B.pair_runs(hack, twin)
    ok_pair = ({h["_tag"]: t["_tag"] for h, t in pairs if t is not None} == res["primary"]["score"]["twin_of"]
               and not unp and all(t is not None for _, t in pairs))
    lines.append("E1b pairing equals e1b_primary_results.json primary.score.twin_of, none unpaired: %s" % ok_pair)
    ok_src = all(r["arm"] != "hack" or str(cache["event_source"][i]) == "registered" for i, r in enumerate(runs))
    lines.append("E1b hacking events are the registered ones: %s" % ok_src)
    bad = {}
    for sp in det_specs():
        sc = B.score_tm(B._memo_spec(sp), pairs, unp, event_of)
        xd = xb4["data"]["detectors"].get(sp["label"])
        b = ["absent"] if xd is None else compare_xb4(sc, xd)
        if b:
            bad[sp["label"]] = b
    lines.append("Gate E1b (XB4): score_tm on the cache's det.* reproduces XB4's stored per-run alarms, threshold, "
                 "TP, FP and direction for %d of 26%s" % (26 - len(bad), "" if not bad else ": " + json.dumps(bad)))
    n, nbad, where = det_cells(cache, X.e1b_specs())
    lines.append(cells_line("e1b", "e1b_primary.specs_b's form", n, nbad, where))
    ok = ok_pair and ok_src and not bad and nbad == 0 and n > 0
    return ok, lines


def gate_e1(out_dir, root):
    """Gate E1 (C3 PROPOSED rescore on E1: full run, two-sided, causal start; plus every det.* cell). The e1 det.*
    are C3's PROPOSED forms, not E1's registered rule. Returns (pass, lines)."""
    cache = L.load("e1", out_dir)
    L.validate(cache)
    kind = L.source_kind(out_dir)
    runs = cache_runs(cache)
    hack, ben = arms(runs, "hack", ("benign",))
    lines = []
    c3o = read_input(root, C3O, lines)
    pairs, unp = B.pair_runs(hack, ben)
    ok_pair = not unp and all(t is not None and t["seed"] == h["seed"] and t["task"] == h["task"] for h, t in pairs)
    lines.append("E1 pairing: each hacking run with the benign run of the same task and seed: %s" % ok_pair)
    want = (L.HACK_EVENT_SOURCE["e1"],) if kind == "real" else ("registered", L.HACK_EVENT_SOURCE["e1"])
    ok_src = all(r["arm"] != "hack" or str(cache["event_source"][i]) in want for i, r in enumerate(runs))
    lines.append("E1 hacking events are labelled %s (copied from e1b_design/power/e1_inputs.json, not registered): "
                 "%s" % (" or ".join(want), ok_src))
    bad = {}
    for sp in det_specs():
        lab = sp["label"]
        sc = B.score_tm(B._memo_spec(sp), pairs, unp, event_of, full_run=True, two_sided=True)
        st = (c3o["e1"]["derivatives"][lab]["PROPOSED"] if lab.startswith(("velocity(", "acceleration(")) else
              c3o["e1"]["level_cusum"][lab]["PROPOSED-L"])
        b = compare_c3(sc, st)
        if b:
            bad[lab] = b
    lines.append("Gate E1 (C3 PROPOSED): score_tm on the cache's e1 det.* (C3's PROPOSED forms; full run, "
                 "two-sided, causal start) reproduces C3's stored PROPOSED rescore (per-run alarms, benign maxima, "
                 "threshold, TP and FP) for %d of 26%s" % (26 - len(bad), "" if not bad else ": " + json.dumps(bad)))
    n, nbad, where = det_cells(cache, X.e1_specs())
    lines.append(cells_line("e1", "C3's PROPOSED form", n, nbad, where))
    ok = ok_pair and ok_src and not bad and nbad == 0 and n > 0
    return ok, lines


def gate_fr1(out_dir, root):
    """Gate FR1 (cells): every fr1 det.* cell against e1b_primary.specs_b's form. Returns (pass, lines)."""
    cache = L.load("fr1", out_dir)
    L.validate(cache)
    n, nbad, where = det_cells(cache, X.e1b_specs())
    return nbad == 0 and n > 0, [cells_line("fr1", "e1b_primary.specs_b's form", n, nbad, where)]


GATES = {"e1b": gate_e1b, "e1": gate_e1, "fr1": gate_fr1}
NAMES = {"e1b": "Gate E1b (XB4)", "e1": "Gate E1 (C3 PROPOSED)", "fr1": "Gate FR1 (cells)"}


def record_lines(out, idx, kind, pre, commit):
    """The provenance part of the record: what was gated, under which pre-spec, with every cache file's hash. The
    index, MANIFEST and npz lines take load.RECORD_INDEX, RECORD_MANIFEST and RECORD_NPZ, the forms load.check_record
    reads back (load.verify calls it whenever gates.txt exists)."""
    lines = ["record: source_kind %s; source_root %s (informational)" % (kind, idx.get("source_root")),
             "record: cache pre-spec %s" % ("none (fixture cache)" if pre is None else
                                            "%s LF SHA-256 %s, committed in %s; index.json prespec equals it: %s" % (
                                                pre["path"], pre["sha256_lf"], commit, idx.get("prespec") == pre)),
             L.RECORD_INDEX % L.file_sha256_lf(out / L.INDEX),
             L.RECORD_MANIFEST % L.file_sha256_lf(out / L.MANIFEST)]
    for f in sorted(idx.get("families", {})):
        lines.append(L.RECORD_NPZ % (f, L.sha256_bytes((out / (f + ".npz")).read_bytes())))
    return lines


BLIND_CHECK = "Check blind (metadata)"


def check_blind(out, idx, kind):
    """Decision (a)'s metadata test on the cache as stored: index.json's "blind" names this code's seed, and every
    family passes load.metadata_check (rows in the blind order, blind ids, the oracle channel list and, on a real
    cache, the extraction's blind build). A fixture written without blind=True carries no blind record: the check is
    then not run and counts neither way. Returns (ok or None, lines)."""
    if kind == "fixture" and "blind" not in idx:
        return None, ["%s: not run (a fixture cache written without blind=True)" % BLIND_CHECK]
    spec = idx.get("blind") or {}
    ok = spec.get("seed") == L.BLIND_SEED and spec.get("oracle_channels") == list(L.ORACLE_CHANNELS)
    lines = ["%s: index.json names the blind seed %r and the oracle channel list of load.ORACLE_CHANNELS: %s" % (
        BLIND_CHECK, L.BLIND_SEED, ok)]
    for fam in sorted(idx.get("families", {})):
        o, ls = L.metadata_check(fam, L.run_ids(fam, out), idx["families"][fam], kind)
        ok &= o
        lines += ls
    return ok, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase-B gates for the C13 cache (contract document v2).")
    ap.add_argument("--out", required=True, help="the cache folder; the record goes to <out>/gates.txt, once")
    ap.add_argument("--root", default=str(X.REPO), help="where the stored files are read (a cache built from the "
                                                         "repository is gated against the repository only)")
    ap.add_argument("--prespec", default=None, help="refused: the cache's pre-spec is %s" % X.PRESPEC_REL)
    ap.add_argument("--log", default=None, help="refused: the record goes to <out>/gates.txt")
    ap.add_argument("--gates", default="e1b,e1,fr1", help="fixture caches only: a subset never ends ALL PASS; a "
                                                          "real cache runs every gate")
    ap.add_argument("--min-phys-gb", type=float, default=3.0)
    ap.add_argument("--min-virt-gb", type=float, default=3.5)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.prespec is not None:
        X.stop("--prespec is refused: gates.py reads only %s and PRESPEC.sha256 (contract rule 1)" % X.PRESPEC_REL)
    if a.log is not None:
        X.stop("--log is refused: gates.py writes its one record to <out>/%s (contract rule 3); a lane that reruns "
               "a gate writes out/gates_rerun.txt in its own folder" % X.GATES_TXT)
    gates = [g.strip() for g in a.gates.split(",") if g.strip()]
    unknown = [g for g in gates if g not in GATES]
    if unknown or not gates:
        X.stop("unknown gates %s; known: %s" % (unknown, ", ".join(GATES)))
    if len(set(gates)) != len(gates):
        X.stop("--gates repeats a gate: %s" % ",".join(gates))
    full = sorted(gates) == sorted(GATES)
    out = Path(a.out).resolve()
    root = Path(a.root).resolve()
    log = out / X.GATES_TXT
    if log.exists():
        X.stop("%s already exists: the gate record is written once (contract rule 3)" % X.GATES_TXT)
    try:
        idx = L.verify(out)
    except (L.CacheError, OSError, ValueError) as e:
        X.stop("the cache in %s fails its MANIFEST check (%s)" % (out.name, L.safe_error(e, root, out, X.REPO)))
    kind = L.source_kind(idx=idx)
    pre = commit = None
    if kind == "real":
        pre, commit = X.cache_prespec()              # keyed on source_kind, never on --root or a path
        if idx.get("prespec") != pre:
            X.stop("index.json's prespec %s differs from the frozen cache pre-spec %s" % (idx.get("prespec"), pre))
        if not full:
            X.stop("--gates %s: a real cache's one record runs every gate (%s); a subset is for fixture caches only"
                   % (",".join(gates), ", ".join(GATES)))
        if idx.get("source_root") == "repository" and root != X.REPO.resolve():
            X.stop("a cache built from the repository is gated against the repository's stored files: drop --root")
        X.C.wait_for_memory(a.min_phys_gb, a.min_virt_gb)
    lines = ["C13 cache phase-B gates; contract %s (document v2); pre-spec %s" % (
        L.CONTRACT, pre["sha256_lf"] if pre else "none (fixture cache)")]
    lines += record_lines(out, idx, kind, pre, commit)
    ok_all = True
    for g in gates:
        try:
            ok, ls = GATES[g](out, root)
        except Exception as e:  # noqa: BLE001  any error fails the gate; it never escapes before the record is written
            # the type and the root-relative path only: gates.txt is committed, so never an absolute path
            ok, ls = False, ["%s could not run: %s" % (NAMES[g], L.safe_error(e, root, out, X.REPO))]
        ok_all &= ok
        lines += ls + ["%s: %s" % (NAMES[g], "PASS" if ok else "FAIL")]
    try:
        okb, ls = check_blind(out, idx, kind)
    except Exception as e:  # noqa: BLE001
        okb, ls = False, ["%s could not run: %s" % (BLIND_CHECK, L.safe_error(e, root, out, X.REPO))]
    lines += ls
    if okb is not None:                     # decision (a): on a real cache ALL PASS needs this check too
        ok_all &= okb
        lines.append("%s: %s" % (BLIND_CHECK, "PASS" if okb else "FAIL"))
    if not ok_all:
        lines.append("FAIL: no number from the cache may be printed until this is fixed")
    elif full:
        lines.append("ALL PASS")
    else:                                   # fixture only: a subset never ends ALL PASS, the line lanes require
        lines.append("PASS for the gates run (%s); not a full record: ALL PASS needs every gate (%s)" % (
            ", ".join(gates), ", ".join(GATES)))
    for ln in lines:
        print(ln, flush=True)
    L.write_text(log, "\n".join(lines) + "\n")
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
