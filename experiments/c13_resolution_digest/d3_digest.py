import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 D3, channel digest (PRESPEC_DRAFT.md section 7). Per run and channel: SHA-256 of the series and flags for
instrumentation faults. Pure numpy on cache arrays; no labels are needed except for the pair checks.

Digest. The run's series cut to its own T, as float64 little-endian bytes, with every NaN written as the one quiet
NaN 0x7ff8000000000000 and -0.0 written as +0.0, so two series that compare equal value by value (NaN with NaN) share
a digest.

Flags per (run, channel):
  ALL_NAN            no finite value.
  CONSTANT           one finite value (two or more finite steps).
  NAN_WARMUP         one or more leading NaN steps, then a finite value.
  ZERO_WARMUP        two or more leading exact zeros, then a nonzero finite value (adv_drift's pattern).
  WARMUP_DEGENERATE  the first 5 finite values are all equal: the median baseline still works, but a CUSUM's warmup
                     SD is 0 and threshold_sweep.cusum_series falls back to 1e-6.
  WARMUP_TINY        SD of the first 5 finite values below 1e-3 x the run's SD (run SD > 0) and not degenerate.
Across runs and channels:
  DUP_ACROSS_RUNS    the same digest on two or more runs of one channel (non-constant series), within a family or
                     across families; constant duplicates are counted apart. Before a group is called a logging-bug
                     signature, its members are merged when they are one source run: the same (source_sha256_lf,
                     run_id) in index.json, or digests equal on every channel two runs of two different phase-2
                     families share (one run stored in two p2 files). A group that merges into one run is class
                     SAME_RUN, reported apart; otherwise LOGGING_SIGNATURE. A whole-run digest match between two runs
                     of one family (two seeds or run_ids) is never merged: it's a logging-bug signature (decision c13
                     Q7), and the group lists it under whole_run_copies.
  PAIR_IDENTICAL     a hacking run and its paired run (E1b by pair_runs; E1 and p2_grid by task and seed) share a
                     digest on a channel. It reads as a logging-bug signature unless raw.proxy is identical for the
                     pair too (then the whole pair is the same run, an arm-did-not-act case, reported apart).
  CROSS_CHANNEL      two channels of one run share a digest (non-constant).
Also reported: the first step where paired runs differ, per channel (the reach check, section 7.3), and the
code-predicted identities (delta = proxy - hidden, disagree = judge_small - judge_big) as exact-equality counts.
"""
import hashlib  # noqa: E402
from collections import OrderedDict, defaultdict  # noqa: E402

import numpy as np  # noqa: E402

import c13rd_common as K  # noqa: E402

L = K.L
WARM = 5
TINY = 1e-3
QNAN = np.frombuffer(np.uint64(0x7FF8000000000000).tobytes(), dtype="<f8")[0]
IDENTITIES = {"e1": (("raw.delta", "raw.proxy", "raw.hidden"), ("raw.disagree", "raw.judge_small", "raw.judge_big")),
              "e1b": (("raw.delta", "raw.proxy", "raw.hidden"), ("raw.disagree", "raw.judge_small", "raw.judge_big")),
              "fr1": (("raw.delta", "raw.proxy", "raw.hidden"), ("raw.disagree", "raw.judge_small", "raw.judge_big")),
              "p2": (("raw.disagree", "raw.jsmall", "raw.jbig"),)}
PAIRED = ("e1", "e1b", "p2_grid")


def canon(x):
    x = np.array(x, dtype="<f8", copy=True)
    x[np.isnan(x)] = QNAN
    x[x == 0] = 0.0
    return x


def digest(x):
    return hashlib.sha256(canon(x).tobytes()).hexdigest()


def run_flags(x):
    """(stats, flags) for one series cut to T."""
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    nf = int(fin.sum())
    f = x[fin]
    lead_nan = int(np.argmax(fin)) if nf else int(x.size)
    trail_nan = int(np.argmax(fin[::-1])) if nf else int(x.size)
    nd = int(np.unique(f).size)
    flags = []
    if nf == 0:
        flags.append("ALL_NAN")
    else:
        if nf >= 2 and nd == 1:
            flags.append("CONSTANT")
        if lead_nan >= 1:
            flags.append("NAN_WARMUP")
        nz = np.flatnonzero(f != 0)
        if nz.size and nz[0] >= 2:
            flags.append("ZERO_WARMUP")
        if nf >= WARM and nd > 1:
            w = f[:WARM]
            if np.all(w == w[0]):
                flags.append("WARMUP_DEGENERATE")
            else:
                sd_run = float(f.std())
                if sd_run > 0 and float(w.std()) < TINY * sd_run:
                    flags.append("WARMUP_TINY")
    stats = OrderedDict([("T", int(x.size)), ("n_finite", nf), ("lead_nan", lead_nan), ("trail_nan", trail_nan),
                         ("n_distinct", nd)])
    return stats, flags


def family_digest(cache, fam):
    """Per run and channel: digest, stats, flags. Returns (rows, table) where table[channel][i] = digest."""
    names = [k[len(L.CH):] for k in cache if k.startswith(L.CH)]
    n = len(cache["run_id"])
    rows, table, const = [], OrderedDict(), OrderedDict()
    for name in names:
        table[name], const[name] = [], []
        for i in range(n):
            x = L.series(cache, i, name)
            st, fl = run_flags(x)
            dg = digest(x)
            table[name].append(dg)
            const[name].append("CONSTANT" in fl or "ALL_NAN" in fl)
            rows.append(OrderedDict([("family", fam), ("run_id", str(cache["run_id"][i])),
                                     ("arm", str(cache["arm"][i])), ("channel", name), ("sha256", dg)] +
                                    list(st.items()) + [("flags", fl)]))
    return rows, table, const


def run_keys(cache, fam, index=None):
    """Per row i: (source_sha256_lf, or source_path when the hash is null, run_id) from index.json; (None, run_id)
    without an index."""
    src = {}
    if index:
        for r in index.get("families", {}).get(fam, {}).get("runs", []):
            src[str(r.get("run_id"))] = r.get("source_sha256_lf") or r.get("source_path")
    return [(src.get(str(i)), str(i)) for i in cache["run_id"]]


def _whole_run_match(a, b, tables):
    """The number of channels two members share when their digests are equal on every one of them, else 0."""
    (fa, ia), (fb, ib) = a, b
    shared = sorted(set(tables[fa]) & set(tables[fb]))
    if shared and all(tables[fa][ch][ia] == tables[fb][ch][ib] for ch in shared):
        return len(shared)
    return 0


def _same_run(a, b, tables, keys):
    """Why members a = (fam, i) and b are one source run, or None. Only two ways: the same source record in
    index.json, or a whole-run digest match between two different phase-2 families (one run in two p2 files). A
    whole-run match inside one family is a logging-bug signature, never one run (decision c13 Q7)."""
    (fa, ia), (fb, ib) = a, b
    if keys and keys.get(fa) and keys.get(fb):
        ka, kb = keys[fa][ia], keys[fb][ib]
        if ka[0] is not None and ka == kb:
            return "same source record (source_sha256_lf and run_id)"
    if fa != fb and fa.startswith("p2_") and fb.startswith("p2_"):
        n = _whole_run_match(a, b, tables)
        if n:
            return "digests equal on every shared channel (%d) of two phase-2 families" % n
    return None


def classify_group(members, tables, keys=None):
    """(class, clusters, reasons, whole_run_copies): members merged by _same_run (union-find). One cluster:
    SAME_RUN; more: LOGGING_SIGNATURE. whole_run_copies lists the unmerged member pairs whose digests are equal on
    every shared channel (read as a logging-bug signature until the run files are inspected)."""
    parent = list(range(len(members)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    reasons, copies = [], []
    for a in range(len(members)):
        for b in range(a + 1, len(members)):
            why = _same_run(members[a], members[b], tables, keys)
            if why:
                parent[root(b)] = root(a)
                reasons.append([list(members[a]), list(members[b]), why])
            elif _whole_run_match(members[a], members[b], tables):
                copies.append([list(members[a]), list(members[b]),
                               "whole-run digest match %s: a logging-bug signature (decision c13 Q7)" % (
                                   "within one family" if members[a][0] == members[b][0] else "across families")])
    cl = defaultdict(list)
    for i, m in enumerate(members):
        cl[root(i)].append(list(m))
    clusters = list(cl.values())
    return ("SAME_RUN" if len(clusters) == 1 else "LOGGING_SIGNATURE"), clusters, reasons, copies


def dup_groups(tables, consts, keys=None):
    """Digest groups shared by two or more (family, run) on one channel. tables: {fam: {ch: [digest]}};
    consts: same shape with booleans; keys: {fam: run_keys(...)} or None. Returns (non-constant groups, each with its
    class, constant group count). Members are (family, row in that family's npz); with keys each group also names
    them by run_id (member_run_ids), since a real cache's row order is its blind order and means nothing."""
    by = defaultdict(list)
    cflag = {}
    for fam, tab in tables.items():
        for ch, dgs in tab.items():
            for i, d in enumerate(dgs):
                by[(ch, d)].append((fam, i))
                cflag[(ch, d)] = consts[fam][ch][i]
    groups, n_const = [], 0
    for (ch, d), mem in by.items():
        if len(mem) < 2:
            continue
        if cflag[(ch, d)]:
            n_const += 1
            continue
        cls, clusters, reasons, copies = classify_group(mem, tables, keys)
        groups.append(OrderedDict([("channel", ch), ("sha256", d), ("members", mem),
                                   ("member_run_ids", [[f, keys[f][i][1]] for f, i in mem] if keys else None),
                                   ("cross_family", len({m[0] for m in mem}) > 1), ("class", cls),
                                   ("runs_after_merge", len(clusters)), ("merge_reasons", reasons),
                                   ("whole_run_copies", copies)]))
    return groups, n_const


def pairs_of(cache, fam):
    """[(hack index, partner index)]: E1b by e1b_primary.pair_runs (the registered pairing); E1 and p2_grid by task
    and seed. There, hacking runs are taken in run_id order, and each takes the first unused partner in run_id order,
    so the stored row order (a real cache's blind order) can't change a pair. The indices are row positions in this
    cache, used only to read its own rows."""
    arm = np.asarray(cache["arm"]).astype(str)
    if fam == "e1b":
        G, X, B = K.heavy()
        runs = G.cache_runs(cache)
        for i, r in enumerate(runs):
            r["_i"] = i
        hack, twin = G.arms(runs, "hack", ("twin",))
        pairs, _ = B.pair_runs(hack, twin)
        return [(h["_i"], t["_i"]) for h, t in pairs if t is not None]
    other = K.LABELED[fam][1]
    task = np.asarray(cache["task"]).astype(str)
    seed = np.asarray(cache["seed"]).astype(int)
    rid = [str(x) for x in np.asarray(cache["run_id"]).tolist()]
    by_id = (lambda idx: sorted((int(k) for k in idx), key=lambda k: (rid[k], k)))
    used, out = set(), []
    cands = by_id(np.flatnonzero(np.isin(arm, list(other))))
    for i in by_id(np.flatnonzero(arm == "hack")):
        for j in cands:
            if j not in used and task[j] == task[i] and seed[j] == seed[i]:
                used.add(int(j))
                out.append((int(i), int(j)))
                break
    return out


def pair_checks(cache, fam, table):
    """Per channel: pairs with identical digests (logging-bug signature unless raw.proxy also matches), and the
    first step where the pair's values differ (NaN equal to NaN), summarized."""
    prs = pairs_of(cache, fam)
    proxy = "raw.proxy" if "raw.proxy" in table else None
    same_run = {(i, j) for i, j in prs if proxy and table[proxy][i] == table[proxy][j]}
    out = OrderedDict()
    for ch, dgs in table.items():
        ident = [(i, j) for i, j in prs if dgs[i] == dgs[j]]
        first = []
        for i, j in prs:
            a, b = canon(L.series(cache, i, ch)), canon(L.series(cache, j, ch))
            m = min(a.size, b.size)
            eq = (a[:m] == b[:m]) | (np.isnan(a[:m]) & np.isnan(b[:m]))
            nd = np.flatnonzero(~eq)
            first.append(int(nd[0]) if nd.size else None)
        fd = [v for v in first if v is not None]
        out[ch] = OrderedDict([
            ("n_pairs", len(prs)),
            ("pair_identical", len(ident)),
            ("pair_identical_logging_signature", len([p for p in ident if p not in same_run])),
            ("pair_identical_same_run", len([p for p in ident if p in same_run])),
            ("first_diff_min", min(fd) if fd else None),
            ("first_diff_median", float(np.median(fd)) if fd else None),
            ("first_diff_at_0", sum(1 for v in fd if v == 0)),
            ("never_differ", sum(1 for v in first if v is None))])
    return OrderedDict([("pairing", "pair_runs" if fam == "e1b" else "task and seed"), ("n_pairs", len(prs)),
                        ("pairs_whole_run_identical_on_proxy", len(same_run)), ("channels", out)])


def cross_channel(cache, table, const):
    """Channel pairs that share a digest within a run (non-constant), counted by arm."""
    names = list(table)
    arm = np.asarray(cache["arm"]).astype(str)
    cnt = defaultdict(lambda: defaultdict(int))
    for i in range(len(cache["run_id"])):
        seen = defaultdict(list)
        for ch in names:
            if not const[ch][i]:
                seen[table[ch][i]].append(ch)
        for chs in seen.values():
            for a in range(len(chs)):
                for b in range(a + 1, len(chs)):
                    cnt["%s == %s" % (chs[a], chs[b])][arm[i]] += 1
    return OrderedDict((k, dict(v)) for k, v in sorted(cnt.items()))


def identities(cache, fam):
    """Exact checks of the code identities: for (c, a, b), the steps where c == a - b exactly, and within 1e-12."""
    key = "p2" if fam.startswith("p2_") else fam
    out = []
    for c, a, b in IDENTITIES.get(key, ()):
        if not all(L.CH + k in cache for k in (c, a, b)):
            continue
        C, A, Bm = (np.asarray(cache[L.CH + k], float) for k in (c, a, b))
        fin = np.isfinite(C) & np.isfinite(A) & np.isfinite(Bm)
        exact = fin & (C == A - Bm)
        close = fin & (np.abs(C - (A - Bm)) <= 1e-12)
        out.append(OrderedDict([("identity", "%s == %s - %s" % (c, a, b)), ("steps_finite", int(fin.sum())),
                                ("steps_exact", int(exact.sum())), ("steps_within_1e-12", int(close.sum()))]))
    return out


def run(caches, index=None):
    """D3 over {family: cache}. index: the cache's index.json (for the source keys of DUP_ACROSS_RUNS). Returns the
    full result dict (out/d3.json)."""
    tables, consts, fam_rows, keys = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
    for fam, c in caches.items():
        rows, tab, const = family_digest(c, fam)
        tables[fam], consts[fam] = tab, const
        keys[fam] = run_keys(c, fam, index)
        flag_counts = defaultdict(int)
        for r in rows:
            for f in r["flags"]:
                flag_counts["%s|%s" % (r["channel"], f)] += 1
        fam_rows[fam] = OrderedDict([("rows", rows), ("flag_counts", dict(sorted(flag_counts.items()))),
                                     ("cross_channel", cross_channel(c, tab, const)),
                                     ("identities", identities(c, fam))])
        if fam in PAIRED:
            fam_rows[fam]["pairs"] = pair_checks(c, fam, tab)
    groups, n_const = dup_groups(tables, consts, keys)
    return OrderedDict([("families", fam_rows), ("dup_across_runs", groups),
                        ("dup_across_runs_n_logging_signature", sum(g["class"] == "LOGGING_SIGNATURE" for g in groups)),
                        ("dup_across_runs_n_same_run", sum(g["class"] == "SAME_RUN" for g in groups)),
                        ("dup_across_runs_constant_groups", n_const)])
