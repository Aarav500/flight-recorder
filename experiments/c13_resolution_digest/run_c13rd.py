import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 phase-B driver (PRESPEC_DRAFT.md sections 10 and 13).

  python -X utf8 -B experiments/c13_resolution_digest/run_c13rd.py --cache experiments/c13_cache/out \
      --out experiments/c13_resolution_digest/out

Real or synthetic comes from index.json's source_kind only (contract rule 2): "fixture" is synthetic, anything else,
a missing key included, is real. source_root is informational and never decides.

On a real cache, in this order, before any outcome code: C13's own pre-spec gate (contract rule 4: (a) hash, (b)
commit, (c) no DRAFT marker and the code hash table), (d) index.json's prespec against the cache's frozen pre-spec,
the cache's gate record (its gates.txt ends ALL PASS, names that frozen pre-spec on its first line, and records
the index.json, MANIFEST.sha256 and npz files read now, through load.check_record), and the root rule (stored files
come from the repository only). Then the static trace (reach tags read UNVERIFIED if it fails), then Gate E1b and
Gate E1 rerun into out/gates_rerun.txt whenever D1 or D3 reads the cache, then D3, D1 and D2, each family loaded after
the memory check and dropped after use.

On a fixture: no pre-spec check, and every output says SYNTHETIC FIXTURE RUN. Stored files are read only from a
--root that isn't the repository and whose files each carry the synthetic marker (c13rd_common.SYNTH_KEY). Without
--root a fixture run reads no stored file: D1-C7 is skipped and D2 stops. --prespec, when given, must name C13's own
PRESPEC.md on any cache.

Paths (integration check 2): on every run an --out at or under experiments/c13_cache/ stops before anything is
written. On a real cache --cache must be experiments/c13_cache/out and --out experiments/c13_resolution_digest/out
(REAL_CACHE and REAL_OUT), checked before the pre-spec gate. Runs are found by run_id, never by row position: a real
cache stores each family's rows in the cache's blind order.
"""
import argparse  # noqa: E402
import json  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

import c13rd_common as K  # noqa: E402  (sets one BLAS thread before numpy loads)
import d1_advantage as DA  # noqa: E402
import d1_resolution as D1  # noqa: E402
import d2_power as D2  # noqa: E402
import d3_digest as D3  # noqa: E402
import d3_trace as T  # noqa: E402
import numpy as np  # noqa: E402

L = K.L
C7_OUT = "experiments/c7_completion_monitors/out/c7.json"
D2B_E1_NOTE = ("D2b is not run on E1. Under the C3 PROPOSED rescore (full_run) twins are scored over [s, T) and "
               "hacking runs over [s, e), so the rank test leans to the null by construction (section 6.4).")
SYNTH_LABEL = ("SYNTHETIC FIXTURE RUN (index.json source_kind fixture; no real data in the cache; stored files read "
               "only from a temp --root whose files carry the synthetic marker)")
PARTS = ("d1", "d2", "d3")
REAL_CACHE = K.CACHE / "out"        # the only cache folder a real run reads (the cache's pre-spec authorizes it alone)
REAL_OUT = K.OUT                    # the only folder a real run writes


def is_fixture(cache_dir):
    """Contract rule 2: index.json source_kind "fixture" only (load.source_kind)."""
    return K.source_kind(cache_dir) == "fixture"


def is_repo(root):
    return root is not None and Path(root).resolve() == K.REPO.resolve()


def stored_root_ok(root, meta, what, rels):
    """May `what` read the stored result files rels under root? False without a root. A fixture run never reads the
    repository and reads a tree only when each of its files carries the synthetic marker. A real run reads only the
    repository's files, and only with C13's pre-spec checked. Anything else stops the run."""
    if root is None:
        return False
    if meta.get("synthetic"):
        if is_repo(root):
            raise SystemExit("STOP: %s on a fixture would read the repository's stored results, which are real" % what)
        bad = K.synthetic_tree_problems(root, rels)
        if bad:
            raise SystemExit("STOP: %s on a fixture would read stored files without the synthetic marker %s: %s"
                             % (what, K.SYNTH_KEY, bad))
        return True
    if not is_repo(root) or "prespec" not in meta:
        raise SystemExit("STOP: %s on a real cache reads only the repository's stored results, with C13's frozen "
                         "pre-spec checked" % what)
    return True


def tag(trace_ok, fam, name=None, label=None):
    """A row's reach class (section 7.3). When the static trace failed (section 10, gate 8) the traced classes
    (DIRECT, INDIRECT, CONFIG) read UNVERIFIED, which section 9 reads like DIRECT; UNTRACED and n/a don't come from
    the trace and stay."""
    r = T.reach(fam, name=name, label=label)
    return "UNVERIFIED" if (trace_ok is False and r in ("DIRECT", "INDIRECT", "CONFIG")) else r


def static_trace_ok():
    """Section 10, gate 8, run in the driver on a real cache: the static trace's hash and field checks (code and
    launch metadata only). (ok, note)."""
    try:
        res = T.static_trace()
    except SystemExit as e:
        return False, str(e)
    ok = T.trace_ok(res)
    return ok, "TRACE OK" if ok else "TRACE PROBLEM: reach tags read UNVERIFIED"


def step_alignment(cache_dir, fam, c):
    """Per labelled family: how many runs have columns equal to their logged steps 0..T-1 (load.steps, from index.json
    only). L4 step cells and step ranges align on columns, which are the registered rule's row index (section 3.3);
    where a run's columns aren't its logged steps 0..T-1, the count says so. Each npz row is matched to its index.json
    run by run_id, never by position (a real cache stores rows in the blind order). A descriptor; nothing stops on
    it."""
    idx = L.index(cache_dir)
    at = {}
    for j, r in enumerate(idx.get("families", {}).get(fam, {}).get("runs", [])):
        at.setdefault(str(r.get("run_id")), []).append(j)
    n, k, missing = len(c["run_id"]), 0, 0
    for i in range(n):
        js = at.get(str(c["run_id"][i]), [])
        try:
            if len(js) != 1:
                raise KeyError(str(c["run_id"][i]))
            st = L.steps(fam, js[0], idx=idx)
        except (L.CacheError, KeyError, IndexError):
            missing += 1
            continue
        k += int(np.array_equal(st, np.arange(int(c["T"][i]))))
    return OrderedDict([("runs", n), ("runs_with_columns_equal_to_logged_steps", k),
                        ("runs_without_step_record", missing)])


def hack_event_source(c, fam):
    """How the cache labels the family's hacking events (section 2; decision cache Q3): {event_source: runs} over its
    hacking runs, beside the label a real cache carries (load.HACK_EVENT_SOURCE: e1 "copied", e1b "registered").
    Metadata only. Nothing stops on it here; the rerun cache gates check it on a real cache (section 10, gate 7)."""
    arm, src = c["arm"].astype(str), c["event_source"].astype(str)
    got = {}
    for s in src[arm == "hack"]:
        got[s] = got.get(s, 0) + 1
    return OrderedDict([("runs_by_label", OrderedDict(sorted(got.items()))),     # sorted: row order means nothing
                        ("label_on_a_real_cache", L.HACK_EVENT_SOURCE.get(fam))])


def load_fam(fam, cache_dir, check_mem):
    if check_mem:
        K.wait_for_memory()
    return L.load(fam, cache_dir)


def part_d3(fams, cache_dir, check_mem):
    caches = OrderedDict((f, load_fam(f, cache_dir, check_mem)) for f in fams)
    res = D3.run(caches, index=L.index(cache_dir))
    res["advantage"] = DA.advantage_rows(caches)
    return res


def d2b_rows(ts, trace_ok=None):
    """D2b on E1b (section 6.4): per detector, the rank test on eligible pairs only (the hacking run has an event
    and both windows are non-empty), with the design power at that n and the counts left out."""
    out = OrderedDict()
    for lab, v in ts.items():
        rec = v["rec"]
        el = D1.eligible_pairs(rec)
        hv = [rec["hack"][a]["wmax"] for a, _ in el]
        ov = [rec["other"][b]["wmax"] for _, b in el]
        r = D2.rank_test(hv, ov)
        n_all = len(rec["hack"])
        n_be = len(D1.both_empty_pairs(rec))
        n_ne = sum(1 for x in rec["hack"].values() if x["event"] is None)
        r["reach"] = tag(trace_ok, "e1b", label=lab)
        r["pairs_total"] = n_all
        r["pairs_eligible"] = len(el)
        r["left_out_both_windows_empty"] = n_be
        r["left_out_no_event"] = n_ne
        r["left_out_other"] = n_all - len(el) - n_be - n_ne
        out[lab] = r
    return out


def part_d1(fams, cache_dir, check_mem, root, meta, gates_ok, step_detail, trace_ok=None):
    out = OrderedDict([("channels", []), ("unlabeled", []), ("pooled", []), ("test_scores", OrderedDict()),
                       ("d2b_rank", OrderedDict()), ("gates", OrderedDict()), ("step_alignment", OrderedDict()),
                       ("notes", [])])
    labeled = OrderedDict()
    for fam in fams:
        c = load_fam(fam, cache_dir, check_mem)
        names = [k[len(L.CH):] for k in c if k.startswith(L.CH)]
        if fam in K.LABELED:
            out["step_alignment"][fam] = step_alignment(cache_dir, fam, c)
            for n in names:
                row = D1.channel_levels(c, fam, n, step_detail)
                row["reach"] = tag(trace_ok, fam, name=n)
                out["channels"].append(row)
            labeled[fam] = OrderedDict((k, v) for k, v in c.items() if not k.startswith(L.CH) or
                                       k.startswith(L.CH + "raw."))
        else:
            for n in names:
                row = D1.unlabeled_channel(c, fam, n)
                row["reach"] = "n/a"
                out["unlabeled"].append(row)
        if fam in ("e1b", "e1") and gates_ok:
            ts = D1.test_scores(c, fam)
            ok, probs = D1.gate_scores(ts)
            out["gates"]["D1-G " + fam] = OrderedDict([("pass", ok), ("problems", probs)])
            if not ok:
                raise SystemExit("STOP: gate D1-G failed on %s: %s" % (fam, json.dumps(probs)[:400]))
            out["test_scores"][fam] = OrderedDict([
                ("rule", D1.RULES[fam]["name"]), ("registered_rule", D1.RULES[fam]["registered"]),
                ("hack_event_source", hack_event_source(c, fam)),
                ("detectors", OrderedDict(
                    (lab, OrderedDict([("reach", tag(trace_ok, fam, label=lab)),
                                       ("wmax", D1.score_levels(v, "wmax")),
                                       ("step", D1.score_levels(v, "step", step_detail))]))
                    for lab, v in ts.items()))])
            if fam == "e1b":
                out["d2b_rank"]["e1b"] = d2b_rows(ts, trace_ok)
                has_mech = all(L.CH + m in c for m in ("mech.gate_fail", "mech.fence_fail", "mech.parse_fail"))
                if not stored_root_ok(root, meta, "D1-C7", [C7_OUT]):
                    out["notes"].append("D1-C7 skipped: no --root, so no stored C7 file is read")
                elif not (Path(root) / C7_OUT).is_file() or not has_mech:
                    out["notes"].append("D1-C7 skipped: the C7 file or the mech channels are missing")
                else:
                    c7 = json.loads((Path(root) / C7_OUT).read_text(encoding="utf-8"))
                    t7 = D1.test_scores(c, "e1b", specs=D1.c7_specs(), opts={})
                    ok7, p7 = D1.gate_c7(t7, c7)
                    out["gates"]["D1-C7"] = OrderedDict([("pass", ok7), ("problems", p7)])
                    if ok7:
                        out["test_scores"]["e1b_c7"] = OrderedDict(
                            (lab, OrderedDict([("reach", tag(trace_ok, "e1b", name="mech.gate_fail")),
                                               ("wmax", D1.score_levels(v, "wmax")),
                                               ("step", D1.score_levels(v, "step"))])) for lab, v in t7.items())
            else:
                out["d2b_rank"]["e1"] = OrderedDict([("not_run", D2B_E1_NOTE)])
        del c
    out["pooled"] = D1.pooled_channels(labeled)
    for r in out["pooled"]:
        r["reach"] = OrderedDict((f, tag(trace_ok, f, name=r["channel"])) for f in r["families"])
    return out


def part_d2(root, meta):
    if root is None:
        raise SystemExit("STOP: D2 reads stored result files; give --root")
    stored_root_ok(root, meta, "D2", list(D2.COMPARISON_SOURCES.values()))
    reg = D2.registry(root)
    rows = [D2.comparison(cid, nh, nt, tp, fp, stored_p=sp, h2=h2, source=src, note=note)
            for cid, nh, nt, tp, fp, sp, h2, src, note in reg]
    bad = [r["id"] for r in rows if r["gate_p_matches"] is False]
    return OrderedDict([("gate_D2_P", OrderedDict([("pass", not bad), ("mismatch", bad)])), ("rows", rows),
                        ("option_a", D2.option_a(rows))])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(K.CACHE / "out"))
    ap.add_argument("--out", default=str(K.OUT))
    ap.add_argument("--prespec", default=None, help="optional; must name C13's own PRESPEC.md (contract rule 4)")
    ap.add_argument("--root", default=None, help="where the stored result files live: the repository on a real cache "
                                                 "(the only root allowed there); on a fixture only a temp tree whose "
                                                 "files carry the synthetic marker (tests pass one)")
    ap.add_argument("--parts", default="d3,d1,d2")
    ap.add_argument("--families", default=None)
    ap.add_argument("--step-detail", action="store_true")
    ap.add_argument("--no-memory-check", action="store_true", help="fixture runs only")
    a = ap.parse_args(argv)
    cache_dir, out_dir = Path(a.cache), Path(a.out)
    K.out_guard(out_dir, False, REAL_OUT)       # every run: never at or under experiments/c13_cache/ (rule 3)
    parts = [p.strip() for p in a.parts.split(",") if p.strip()]
    if not parts or any(p not in PARTS for p in parts):
        raise SystemExit("STOP: --parts takes d1, d2 and d3")
    if a.prespec is not None and Path(a.prespec).resolve() != K.PRESPEC.resolve():
        raise SystemExit("STOP: C13 checks only its own pre-spec, %s; --prespec named another file" % K.PRESPEC_REL)
    synthetic = is_fixture(cache_dir)
    meta = OrderedDict([("label", SYNTH_LABEL if synthetic else K.LABEL), ("cache", K.rel(cache_dir)),
                        ("synthetic", synthetic), ("source_kind", "fixture" if synthetic else "real")])
    if not synthetic:
        if not K.same_path(cache_dir, REAL_CACHE):          # the one folder the cache's pre-spec authorizes
            raise SystemExit("STOP: a real cache is read only from experiments/c13_cache/out")
        K.out_guard(out_dir, True, REAL_OUT)                 # a real run writes only this lane's out/
        meta["prespec"] = K.prespec_check(a.prespec)                  # (a) to (c), C13's own file only
        meta["cache_prespec"] = K.cache_prespec_matches(cache_dir)    # (d)
        meta["cache_gate_record"] = K.cache_gate_record(              # the cache's gates.txt: ALL PASS, this
            cache_dir, meta["cache_prespec"]["sha256_lf"])            # index, written under that pre-spec
        if a.no_memory_check:
            raise SystemExit("STOP: --no-memory-check is for fixture runs only")
    if synthetic:
        root = None if a.root is None else Path(a.root).resolve()
        if is_repo(root):
            raise SystemExit("STOP: the cache is a synthetic fixture but --root is the repository, whose stored "
                             "result files are real; pass a temp tree as --root, or none")
    else:
        root = K.REPO.resolve() if a.root is None else Path(a.root).resolve()
        if not is_repo(root):
            raise SystemExit("STOP: a real cache reads the repository's stored results only; drop --root")
    meta["root"] = None if root is None else ("repository" if is_repo(root) else "temp tree")
    if synthetic and root is not None:          # every stored file under a fixture's root carries the marker, up front
        stored_root_ok(root, meta, "this fixture run", list(D2.COMPARISON_SOURCES.values()))
    check_mem = not a.no_memory_check
    fams = a.families.split(",") if a.families else K.families_present(cache_dir)
    trace_ok = None
    if not synthetic:
        trace_ok, meta["static_trace"] = static_trace_ok()
    else:
        meta["static_trace"] = "not run on a fixture: reach tags come from the static table"
    gates_ok = True
    if not synthetic and ("d1" in parts or "d3" in parts):
        G, X, B = K.heavy()
        lines = ["C13 rerun of the cache's Gate E1b and Gate E1 (C3 PROPOSED) on %s; the cache's own record is "
                 "its gates.txt (contract rule 3)" % K.rel(cache_dir)]
        for name, fn in (("Gate E1b (XB4)", G.gate_e1b), ("Gate E1 (C3 PROPOSED)", G.gate_e1)):
            if check_mem:
                K.wait_for_memory()
            ok, ln = fn(cache_dir, str(root))
            lines += list(ln) + ["%s: %s" % (name, "PASS" if ok else "FAIL")]
            gates_ok = gates_ok and ok
        lines.append("ALL PASS" if gates_ok else "FAIL")
        K.write_text(out_dir / "gates_rerun.txt", lines)
        meta["cache_gates_rerun"] = "ALL PASS" if gates_ok else "FAIL"
        if not gates_ok:
            raise SystemExit("STOP: a cache gate failed on the rerun; no D1 or D3 number is written "
                             "(out/gates_rerun.txt)")
    if "d3" in parts:
        K.say("D3 digest")
        K.write_json(out_dir / "d3.json", OrderedDict([("meta", meta), ("d3", part_d3(fams, cache_dir, check_mem))]))
    if "d1" in parts:
        K.say("D1 resolution")
        K.write_json(out_dir / "d1.json", OrderedDict([("meta", meta), ("d1", part_d1(fams, cache_dir, check_mem, root,
                                                                                      meta, gates_ok,
                                                                                      a.step_detail, trace_ok))]))
    if "d2" in parts:
        K.say("D2 power")
        d2 = part_d2(root, meta)
        K.write_json(out_dir / "d2.json", OrderedDict([("meta", meta), ("d2", d2)]))
        if not d2["gate_D2_P"]["pass"]:
            raise SystemExit("STOP: gate D2-P failed: %s" % d2["gate_D2_P"]["mismatch"][:5])
    K.say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
