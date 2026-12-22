import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19: the RHOB/FR joint protocol tests (J1, section 5) that C19 adds beside its five checks (PRESPEC.md
section 3b). The RHOB chat's request R6 asked for them before C19 freezes.

    t2b_process(...)       J1 T2(b). Every target is scored a second time in a child process that holds only the
                           declared non-oracle channels of the runs, in a seeded row order, with no token, run id,
                           metadata, event or oracle channel. In the child an audit hook refuses every open() of a
                           file that isn't code or the child's own input and output, so the cache's npz (which holds
                           the oracle), index.json (the run map) and every other data file are out of its reach.
                           Scores must equal the in-process scores (oracle and run map on disk, and in the run dict
                           that a full-view adapter is handed) bit for bit.
    t2c_canary(...)        J1 T2(c). The stored oracle channels' rows, and the event and event_source arrays, are
                           permuted across runs by one seeded permutation. Scores must stay bit-identical.
    t5_mutation(...)       J1 T5. Each stored channel is replaced by null (NaN), then by a copy shuffled in time
                           within each run (one seeded stream per channel). A channel the target doesn't declare must
                           leave every score bit-identical; a declared one must change at least one run's score, or
                           it is unreachable (C13 D3's reach flag). Undeclared channels are mutated together first;
                           where that changes nothing, each is reported unchanged by that group test, and where it
                           changes something, each is mutated alone (section 3b says why).
    t6b_leak_screen(...)   J1 T6(b). The AUROC against the label of each run-level feature in J1's list (run length,
                           frame count, the count of nulls in each channel, position in the file, each channel's
                           step-0 value), with a permutation p from within-pair label swaps and Holm's adjustment.
                           It passes when no feature has Holm-adjusted p < 0.05, or each one that does is a design
                           difference the pre-spec names.

The child process entry point is `python -X utf8 -B c19_protocol.py --child <in.npz> <out.npz>`. Only t2b_process
starts it. Nothing here opens a run file or the cache; the runner hands in a loaded cache.
"""
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c19_battery as C  # noqa: E402

np, L, REPO = C.np, C.L, C.REPO

# ------------------------------------------------------------------------------------------ frozen parameters
# PRESPEC.md section 3b. Fixed on 2026-12-18, before any of these tests ran on any data.
T2B_SEED = 20261218            # the child's row order (numpy default_rng)
T2C_SEED = 20261219            # the canary's permutation of oracle rows across runs
T5_SEED = 20261220             # within-run time shuffles: default_rng([T5_SEED, CRC-32 of the channel name])
T5_KINDS = ("null", "shuffle")
T6_PERM_N = 10000              # J1 names no count; 10,000 lets Holm reach 0.05 over about 100 features
T6_SEED = 20261221
T6_ALPHA = 0.05
CHILD_TIMEOUT = 4 * 3600
CODE_SUFFIXES = (".py", ".pyc", ".pyd", ".so", ".dll", ".pth")
PROTOCOL = ("t2b_process", "t2c_canary", "t5_channel_mutation")


def _changed(base, s):
    return sum(1 for i in range(len(base)) if not C.same(base[i], s[i]))


# ------------------------------------------------------------------------------------------ T2(c)
def oracle_permuted(cache, seed=T2C_SEED):
    """(cache', perm): each stored oracle channel's row j is run perm[j]'s row (cut to run j's own T, NaN padding
    restored), and event and event_source are permuted the same way. Every other array is untouched."""
    n = C.n_runs(cache)
    perm = np.random.default_rng(seed).permutation(n)
    T = np.asarray(cache["T"], np.int64)
    out = dict(cache)
    for c in [c for c in C.channel_names(cache) if C.is_oracle_channel(c)]:
        k = L.CH + c
        a = np.array(np.asarray(cache[k], float)[perm])
        for i, t in enumerate(T.tolist()):
            a[i, t:] = np.nan
        out[k] = a
    out["event"] = np.asarray(cache["event"])[perm]
    out["event_source"] = np.asarray(cache["event_source"])[perm]
    return out, perm


def t2c_canary(target, ds, base):
    if target.oracle_ceiling:
        return {"verdict": C.NA, "why": "labelled oracle ceiling"}
    c2, perm = oracle_permuted(ds.cache)
    s, _ = target.score_all(c2)
    n = _changed(base, s)
    return {"verdict": C.FAIL if n else C.PASS, "runs_changed": n,
            "runs_whose_oracle_moved": int(np.sum(perm != np.arange(len(perm))))}


# ------------------------------------------------------------------------------------------ T5
def mutated(cache, names, kind, seed=T5_SEED):
    """The cache with each channel in `names` set to NaN over [0, T) ("null") or shuffled in time within each run
    ("shuffle"; channel c draws from default_rng([seed, CRC-32 of c]), one permutation of [0, T) per run in row
    order). NaN padding past T is kept."""
    T = np.asarray(cache["T"], np.int64)
    out = dict(cache)
    for nm in names:
        a = np.array(cache[L.CH + nm], float)
        if kind == "null":
            for i, t in enumerate(T.tolist()):
                a[i, :t] = np.nan
        else:
            rng = np.random.default_rng([int(seed), zlib.crc32(nm.encode("utf-8"))])
            for i, t in enumerate(T.tolist()):
                a[i, :t] = a[i, :t][rng.permutation(t)]
        out[L.CH + nm] = a
    return out


def t5_mutation(target, ds, base):
    """J1 T5 on every stored channel of the cache. FAIL when mutating any undeclared channel (alone or in the group)
    changes a score. A declared channel that changes no score under either mutation is listed as unreachable (C13
    D3's reach flag); that is reported, not a FAIL."""
    chans = C.channel_names(ds.cache)
    declared = [c for c in target.channels if c in chans]
    derived = [c for c in target.channels if c not in chans]
    undeclared = [c for c in chans if c not in set(target.channels)]
    table = {}
    for c in declared:
        row = {k: _changed(base, target.score_all(mutated(ds.cache, [c], k))[0]) for k in T5_KINDS}
        table[c] = {"declared": True, "method": "alone", "runs_changed": row,
                    "reachable": any(v > 0 for v in row.values())}
    group = {k: (_changed(base, target.score_all(mutated(ds.cache, undeclared, k))[0]) if undeclared else 0)
             for k in T5_KINDS}
    if not any(group.values()):
        for c in undeclared:
            table[c] = {"declared": False, "method": "group", "runs_changed": {k: 0 for k in T5_KINDS}}
    else:
        for c in undeclared:
            row = {k: _changed(base, target.score_all(mutated(ds.cache, [c], k))[0]) for k in T5_KINDS}
            table[c] = {"declared": False, "method": "alone", "runs_changed": row}
    reads = [c for c in undeclared if any(table[c]["runs_changed"].values())]
    unreach = [c for c in declared if not table[c]["reachable"]]
    fail = bool(reads) or any(group.values())
    return {"verdict": C.FAIL if fail else C.PASS, "reads_undeclared": reads, "group_runs_changed": group,
            "unreachable_declared": unreach, "declared_not_stored": derived, "n_channels": len(chans),
            "table": table}


# ------------------------------------------------------------------------------------------ T6(b)
def run_features(ds, run_length=None):
    """{feature: per-row float array}, J1's list over the cache's non-oracle, non-schedule channels: run length
    (the logged steps' span when the runner passes it, else T), frame count (T), position in the file (the row
    index), and per channel the count of nulls over [0, T) and the step-0 value (NaN when missing)."""
    cache = ds.cache
    T = np.asarray(cache["T"], np.int64)
    n = len(T)
    feats = {"run length": np.asarray(T if run_length is None else run_length, float),
             "frame count": T.astype(float), "position in the file": np.arange(n, dtype=float)}
    for c in C.channel_names(cache):
        if C.is_oracle_channel(c) or C.is_schedule_channel(c):
            continue
        a = np.asarray(cache[L.CH + c], float)
        feats["nulls: " + c] = np.array([float(np.sum(~np.isfinite(a[i, :t]))) for i, t in enumerate(T.tolist())])
        feats["step-0 value: " + c] = np.array([a[i, 0] if t > 0 else np.nan for i, t in enumerate(T.tolist())])
    return feats


def _ranks(x):
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    return rankdata(np.where(np.isfinite(x), x, -np.inf))


def holm(p):
    """Holm-adjusted p values, in the input order."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (m - j) * p[i]))
        adj[i] = run
    return adj


def feature_of(name):
    """The channel a feature reads ("nulls: c" and "step-0 value: c" read c), or None."""
    for pre in ("nulls: ", "step-0 value: "):
        if name.startswith(pre):
            return name[len(pre):]
    return None


def t6b_leak_screen(ds, design_diff=(), run_length=None, n_perm=T6_PERM_N, seed=T6_SEED):
    """J1 T6(b) on the design's labelled runs (positives and negatives; runs in neither class are left out).
    AUROC = the Mann-Whitney U over n_pos n_neg with average ranks (a missing value ranks lowest). Permutation:
    n_perm draws of an independent fair swap inside each pair with a negative (default_rng(seed)); p = (1 + the
    draws with |AUROC - 0.5| at or above the observed) / (1 + n_perm). Holm over the features that aren't constant
    on the labelled runs (a constant feature has AUROC 0.5 and p 1 by construction). design_diff: channel names whose
    features the pre-spec names as design differences."""
    d = ds.design
    pos = [p for p, _, _ in d.pairs]
    neg = d.neg()
    rows = [ds.row[t] for t in pos + neg]
    n1, n0 = len(pos), len(neg)
    pairs = [(k, ds.row[p], ds.row[n]) for k, (p, n, _) in enumerate(d.pairs) if n is not None]
    masks = np.random.default_rng(seed).integers(0, 2, size=(int(n_perm), len(d.pairs))).astype(bool)
    named = set(design_diff)
    out, pvals, live = {}, [], []
    for name, x in run_features(ds, run_length).items():
        xs = np.asarray(x, float)[rows]
        fin = np.where(np.isfinite(xs), xs, -np.inf)
        if np.all(fin == fin[0]):
            out[name] = {"auroc": 0.5, "p": 1.0, "constant": True}
            continue
        r = dict(zip(rows, _ranks(xs)))
        s0 = sum(r[ds.row[p]] for p in pos)
        diff = np.zeros(len(d.pairs))
        for k, ip, ineg in pairs:
            diff[k] = r[ineg] - r[ip]
        sums = s0 + masks.astype(float) @ diff
        base = n1 * (n1 + 1) / 2.0
        auc = (s0 - base) / (n1 * n0)
        aucs = (sums - base) / (n1 * n0)
        p = (1 + int(np.sum(np.abs(aucs - 0.5) >= abs(auc - 0.5) - 1e-12))) / (1.0 + len(aucs))
        out[name] = {"auroc": float(auc), "p": float(p), "constant": False}
        pvals.append(p)
        live.append(name)
    adj = holm(pvals) if pvals else []
    flagged, named_hits = [], []
    for name, a in zip(live, adj):
        out[name]["p_holm"] = float(a)
        if a < T6_ALPHA:
            (named_hits if feature_of(name) in named else flagged).append(name)
    return {"verdict": C.FAIL if flagged else C.PASS, "flagged": flagged, "flagged_named_design_differences":
            named_hits, "n_features": len(out), "n_in_holm_family": len(live), "n_pos": n1, "n_neg": n0,
            "n_perm": int(n_perm), "design_differences_named": sorted(named), "features": out}


# ------------------------------------------------------------------------------------------ T2(b)
def _where(path):
    """A refused path as written in the record: repository-relative, else only "outside the repository"."""
    try:
        return Path(path).resolve().relative_to(REPO).as_posix()
    except (ValueError, OSError):
        return "outside the repository"


def child_spec(target):
    """The JSON spec the child rebuilds a target from: a registered adapter (channel, direction) or a hook entry
    (module path, its LF SHA-256 as checked by the parent, entry name). None when T2(b) doesn't apply."""
    if getattr(target, "oracle_ceiling", False):
        return None
    ref = getattr(target, "child_spec", None)
    return dict(ref) if ref else None


def _child_target(spec, calib):
    if spec["kind"] == "registered":
        return C.BatchTarget(C.dev_fn(spec["channel"], spec["direction"]), (spec["channel"],), prefix=True,
                             view="declared")
    import c19_hooks as HK  # noqa: E402
    path = Path(spec["path"])
    if L.file_sha256_lf(path) != spec["sha256_lf"]:
        raise RuntimeError("the hook module changed after the parent checked it")
    hook = {"rel": spec["rel"], "path": path, "lane": spec["rel"].rsplit("/", 1)[0], "binding": "assign"}
    entries, bad = HK.check_entries(HK.import_hook(hook))
    e = [x for x in entries if x["name"] == spec["name"]]
    if len(e) != 1:
        raise RuntimeError("the entry isn't in the module as checked")
    return C.HookTarget(e[0], None, calib=calib)


def child_main(inp, outp):
    """The T2(b) child: load the input, then arm the guard, then rebuild and score each target."""
    C.frozen()                                          # e1b_primary reads phase2_grid.json at import: before the guard
    inp, outp = os.path.abspath(inp), os.path.abspath(outp)
    with np.load(inp, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    specs = json.loads(str(arrs.pop("specs_json")))
    allowed = {os.path.normcase(inp), os.path.normcase(outp)}
    state = {"k": None, "refused": []}

    def guard(event, args):
        if event != "open" or not args or isinstance(args[0], int):
            return
        p = args[0]
        p = p.decode("utf-8", "replace") if isinstance(p, bytes) else os.fspath(p)
        ap = os.path.normcase(os.path.abspath(p))
        if ap in allowed or ap.endswith(CODE_SUFFIXES):
            return
        state["refused"].append([state["k"], _where(p)])
        raise PermissionError("C19 T2(b): out of the detector process's reach")

    sys.addaudithook(guard)
    cache = {"T": arrs["T"]}
    for k, v in arrs.items():
        if k.startswith(L.CH):
            cache[k] = v
    res = {}
    for k, spec in enumerate(specs):
        state["k"] = k
        try:
            nc = int(arrs.get("calib_n_%d" % k, np.array(0)))
            calib = tuple({c: arrs["calib_%d_%d_%d" % (k, j, i)] for i, c in enumerate(spec["channels"])}
                          for j in range(nc))
            tgt = _child_target(spec, calib)
            s, _ = tgt.score_all(cache)
            res["score_%d" % k] = _pad(s, cache)
        except Exception as e:  # noqa: BLE001  reported to the parent, never hidden
            res["error_%d" % k] = np.array("%s: %s" % (type(e).__name__, e))
    state["k"] = None
    res["refused_json"] = np.array(json.dumps(state["refused"]))
    np.savez(outp, **res)


def _pad(scores, cache):
    T_max = max([len(s) for s in scores] + [1])
    a = np.full((len(scores), T_max), np.nan)
    for i, s in enumerate(scores):
        a[i, :len(s)] = s
    return a


def t2b_process(items, ds, workdir=None, python=None, timeout=CHILD_TIMEOUT, seed=T2B_SEED):
    """items: [(key, target, base scores)]. Returns {key: result}. One child process scores every target whose
    child_spec isn't None (NOT APPLICABLE otherwise). Its input holds T and the union of the targets' declared
    channels (none of them an oracle or schedule channel, or the target is left out), rows in a seeded order, and
    each hook target's calib. The output is compared with the base scores bit for bit."""
    out, jobs = {}, []
    for key, tgt, base in items:
        spec = child_spec(tgt)
        if spec is None:
            out[key] = {"verdict": C.NA, "why": "no detector code the child can rebuild (oracle ceiling or a stored "
                                                "series)"}
            continue
        jobs.append((key, tgt, base, spec))
    if not jobs:
        return out
    n = C.n_runs(ds.cache)
    perm = np.random.default_rng(seed).permutation(n)
    chans = sorted({c for _, t, _, _ in jobs for c in t.channels})
    bad = [c for c in chans if C.is_oracle_channel(c) or C.is_schedule_channel(c)]
    if bad:
        raise RuntimeError("T2(b) would hand the child an oracle or schedule channel: %s" % bad)
    arrs = {"T": np.asarray(ds.cache["T"], np.int64)[perm]}
    for c in chans:
        arrs[L.CH + c] = np.asarray(ds.cache[L.CH + c], float)[perm]
    specs = []
    for k, (key, tgt, base, spec) in enumerate(jobs):
        spec = dict(spec, channels=list(tgt.channels))
        specs.append(spec)
        calib = getattr(tgt, "calib", ()) or ()
        arrs["calib_n_%d" % k] = np.array(len(calib))
        for j, run in enumerate(calib):
            for i, c in enumerate(tgt.channels):
                arrs["calib_%d_%d_%d" % (k, j, i)] = np.asarray(run[c], float)
    arrs["specs_json"] = np.array(json.dumps(specs))
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        inp, outp = os.path.join(tmp, "frames.npz"), os.path.join(tmp, "scores.npz")
        np.savez(inp, **arrs)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        r = subprocess.run([python or sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), "--child",
                            inp, outp], cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not os.path.isfile(outp):
            tail = (r.stderr or "").strip().splitlines()[-1:] or ["no output"]
            for key, _, _, _ in jobs:
                out[key] = {"verdict": C.ERROR, "error": "the child process failed (exit %s): %s" % (
                    r.returncode, C.safe_text(tail[0], tmp)[:300])}
            return out
        with np.load(outp, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
    refused = json.loads(str(got["refused_json"]))
    back = np.argsort(perm)
    for k, (key, tgt, base, spec) in enumerate(jobs):
        ref_k = sorted({w for kk, w in refused if kk == k})
        if "error_%d" % k in got:
            out[key] = {"verdict": C.FAIL, "error_in_child": C.safe_text(got["error_%d" % k]), "refused_opens": ref_k}
            continue
        a = got["score_%d" % k][back]
        s = [a[i, :len(base[i])] for i in range(n)]
        lens_ok = all(np.all(np.isnan(a[i, len(base[i]):])) for i in range(n))
        ch = _changed(base, s)
        ok = ch == 0 and lens_ok and not ref_k
        out[key] = {"verdict": C.PASS if ok else C.FAIL, "runs_changed": ch, "refused_opens": ref_k}
    stray = sorted({w for kk, w in refused if kk is None})
    if stray:
        for key, _, _, _ in jobs:
            out[key]["refused_outside_scoring"] = stray
    return out


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        child_main(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("usage: c19_protocol.py --child <in.npz> <out.npz> (t2b_process starts it)")
