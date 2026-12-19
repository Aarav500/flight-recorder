import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 D1, resolution (PRESPEC_DRAFT.md sections 3.1-3.4 and 4). Hierarchical tie counts on cache channels and on the
scores the registered tests compare.

Core identity. For two labelled sets of scores, let rho be the share of cross-label pairs whose scores are strictly
ordered (not tied). Then |AUROC - 1/2| <= rho/2 for the standard (midrank) AUROC, and |TPR - FPR| <= rho at every
threshold c, where TPR and FPR are the shares of each set strictly above c. Both are identities over the empirical
pairs: a tied pair adds exactly 1/2 to the AUROC and can't sit on opposite sides of any threshold.

Three tie rules:
  exact   a == b (what numpy, sklearn and the registered scorer compare).
  tol     |a - b| <= max(1e-12, 1e-9 * max(|a|, |b|)): the tie rule of the author's cannotfail package and RHOB's gate.
  coarse  |a - b| <= q, with q = 1e-3 x (P99 - P1) of the finite values pooled over the comparison.
Plus a scale-free spread, dispersion = SD / mean |x| (cannotfail's). It catches "constant plus tiny noise", but only
counts when rho_tol or rho_coarse is also below 0.90; otherwise it's a descriptor.

L0 (cross-family) is stratified: within-family tied pairs over within-family pairs, summed over families, each
family on its own L1 quantum.

Each L1 row (channel, wmax and step) also carries decision (b)'s three descriptors (within_task): the stratified rho
over within-task pairs with the within-task pair weight, the macro ceiling with its weights, and the task cells LOCAL
can't read with the share of runs in them. They get no verdict and no reading.

Pure numpy here, except test_scores(), which runs e1b_primary.score_tm on cache data (the cache lane's gates adapters)
and rebuilds the windows it compares from pair_runs and event_of, so gate D1-G checks score_tm against a separate
build, per run on the hacking side through e1b_primary.alarm_from. E1's rows use the C3 PROPOSED causal rescore,
not E1's registered rule (RULES). Nothing reads a run file.
"""
import math  # noqa: E402
from collections import OrderedDict  # noqa: E402

import numpy as np  # noqa: E402

import c13rd_common as K  # noqa: E402

L = K.L
REL_TOL, ABS_TOL = 1e-9, 1e-12      # cannotfail.resolution.REL_TOL / ABS_TOL (RHOB's gate)
COARSE_FRAC = 1e-3                  # coarse quantum: 1e-3 x (P99 - P1)
DISP_FLOOR = 1e-4                   # dispersion below this reads as dust
PIN = 0.25                          # rho below this: |TPR - FPR| < 0.25 at every threshold (the 0.25 margin)
OK_MIN = 0.90                       # rho at or above this: ties don't bind
STEP_SHARE = 0.20                   # LOCAL fires when this share of eligible steps is FIXED or PINNED
MIN_CELL = 2                        # a cell needs at least this many finite values in each label
SEED_BLOCK = 4                      # seeds per block, counted from the family's smallest seed
VERDICTS = ("FIXED", "PINNED", "DUST", "COARSE", "OK")
_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).smallest_subnormal)


# ------------------------------------------------------------------------------------------ tie counts
def finite(x):
    x = np.asarray(x, float).ravel()
    return x[np.isfinite(x)]


def _uc(x):
    u, c = np.unique(x, return_counts=True)
    return u, c, np.concatenate([[0], np.cumsum(c)])


def ties_exact(a, b):
    """Cross pairs (a_i, b_j) with a_i == b_j, over finite values."""
    a, b = finite(a), finite(b)
    if not (a.size and b.size):
        return 0
    ua, ca = np.unique(a, return_counts=True)
    ub, cb = np.unique(b, return_counts=True)
    _, ia, ib = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    return int(np.sum(ca[ia].astype(np.int64) * cb[ib].astype(np.int64)))


def ties_abs(a, b, q):
    """Cross pairs with |a_i - b_j| <= q (q >= 0), over finite values. q = 0 is exact equality."""
    if q <= 0:
        return ties_exact(a, b)
    a, b = finite(a), finite(b)
    if not (a.size and b.size):
        return 0
    ua, ca = np.unique(a, return_counts=True)
    ub, cb, cum = _uc(b)
    lo = np.searchsorted(ub, ua - q, side="left")
    hi = np.searchsorted(ub, ua + q, side="right")
    return int(np.sum(ca.astype(np.int64) * (cum[hi] - cum[lo])))


def _tied_rule(u, v, rel, abs_):
    with np.errstate(over="ignore"):
        return np.abs(u - v) <= np.maximum(abs_, rel * np.maximum(np.abs(u), np.abs(v)))


def ties_tol(a, b, rel=REL_TOL, abs_=ABS_TOL):
    """Cross pairs tied under |a - b| <= max(abs_, rel * max(|a|, |b|)), over finite values. A certain window
    (|v - u| <= max(abs_, rel |u|), shrunk by a rounding guard) is counted by binary search; values between it and the
    outer window max(abs_, rel |u| / (1 - rel)), padded, are checked one by one with the rule."""
    a, b = finite(a), finite(b)
    if not (a.size and b.size):
        return 0
    ua, ca = np.unique(a, return_counts=True)
    ub, cb, cum = _uc(b)
    absu = np.abs(ua)
    with np.errstate(over="ignore"):
        inner = np.maximum(abs_, rel * absu)
        outer = np.maximum(abs_, rel * absu / (1.0 - rel))
        guard = 8.0 * _EPS * (absu + outer) + 4.0 * _TINY
        reach = outer + guard / (1.0 - rel)
    half = inner - guard
    s_lo = np.searchsorted(ub, ua, side="left")
    s_hi = np.searchsorted(ub, ua, side="right")
    w = half > 0
    if w.any():
        s_lo[w] = np.searchsorted(ub, ua[w] - half[w], side="left")
        s_hi[w] = np.searchsorted(ub, ua[w] + half[w], side="right")
    c_lo = np.searchsorted(ub, ua - reach, side="left")
    c_hi = np.searchsorted(ub, ua + reach, side="right")
    tied = int(np.sum(ca.astype(np.int64) * (cum[s_hi] - cum[s_lo])))
    for i in np.nonzero((s_lo - c_lo) + (c_hi - s_hi))[0]:
        idx = np.r_[c_lo[i]:s_lo[i], s_hi[i]:c_hi[i]]
        m = _tied_rule(ua[i], ub[idx], rel, abs_)
        tied += int(ca[i]) * int(np.sum(cb[idx][m]))
    return tied


def self_ties(x, rule, q=0.0):
    """Unordered pairs i < j of finite values tied under `rule` ('exact', 'tol', 'coarse' with quantum q)."""
    x = finite(x)
    n = x.size
    t = {"exact": lambda: ties_exact(x, x), "tol": lambda: ties_tol(x, x),
         "coarse": lambda: ties_abs(x, x, q)}[rule]()
    return (t - n) // 2


def n_distinct(x):
    return int(np.unique(finite(x)).size)


def n_clusters(x, q):
    """Groups of values whose sorted neighbours lie within q (single linkage at q). Equals n_distinct at q = 0."""
    u = np.unique(finite(x))
    if not u.size:
        return 0
    return int(1 + np.sum(np.diff(u) > q))


def dispersion(x):
    """SD (ddof 0) / mean |x| over finite values (cannotfail.resolution.dispersion). NaN below 2 values, 0 when all
    values are 0."""
    x = finite(x)
    if x.size < 2:
        return float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        s = float(np.abs(x).mean())
        return 0.0 if s <= 0 else float(x.std()) / s


def quantum(x):
    """The coarse tie quantum: COARSE_FRAC x (P99 - P1) of the finite values (numpy linear percentiles); 0 below 2
    values."""
    x = finite(x)
    if x.size < 2:
        return 0.0
    p1, p99 = np.percentile(x, [1, 99])
    return float(COARSE_FRAC * (p99 - p1))


def auroc_mid(pos, neg):
    """Standard AUROC with midranks over finite values (pairs: 1 if pos > neg, 1/2 if equal). NaN if a side is
    empty. A check value only."""
    a, b = finite(pos), finite(neg)
    if not (a.size and b.size):
        return float("nan")
    b = np.sort(b)
    lt = np.searchsorted(b, a, side="left")
    le = np.searchsorted(b, a, side="right")
    return float((lt.sum() + 0.5 * (le - lt).sum()) / (a.size * b.size))


# ------------------------------------------------------------------------------------------ cells and verdicts
def verdict(rho_e, rho_t, rho_c, disp, nd):
    """FIXED, PINNED, DUST, COARSE or OK (section 3.2), first match wins. FIXED: one distinct value, or no cross pair,
    or rho_exact = 0. PINNED: rho_exact < 0.25. DUST: rho_tol or rho_coarse < 0.25, or dispersion < 1e-4 while rho_tol
    or rho_coarse is also below 0.90 (the floor alone doesn't call a well-resolved channel with a large offset dust).
    COARSE: the lowest of the three rhos < 0.90. OK: otherwise. rho_* may be NaN (a label with no finite value)."""
    if nd <= 1 or rho_e is None or not math.isfinite(rho_e) or rho_e == 0:
        return "FIXED"
    if rho_e < PIN:
        return "PINNED"
    low = [r for r in (rho_t, rho_c) if r is not None and math.isfinite(r)]
    if low and min(low) < PIN:
        return "DUST"
    if low and min(low) < OK_MIN and disp is not None and math.isfinite(disp) and disp < DISP_FLOOR:
        return "DUST"
    return "COARSE" if min([rho_e] + low) < OK_MIN else "OK"


def cell(pos, neg, q=None):
    """D1 for one labelled cell. pos: the hack label's scores; neg: the other label's. q: the coarse quantum (None:
    computed from this cell's values)."""
    pa, na_ = np.asarray(pos, float).ravel(), np.asarray(neg, float).ravel()
    a, b = finite(pa), finite(na_)
    both = np.concatenate([a, b])
    if q is None:
        q = quantum(both)
    n_pairs = a.size * b.size
    if n_pairs:
        te, tt, tc = ties_exact(a, b), ties_tol(a, b), ties_abs(a, b, q)
        rho_e, rho_t, rho_c = 1 - te / n_pairs, 1 - tt / n_pairs, 1 - tc / n_pairs
    else:
        te = tt = tc = None
        rho_e = rho_t = rho_c = float("nan")
    nd = n_distinct(both)
    disp = dispersion(both)
    return OrderedDict([
        ("n_pos", int(a.size)), ("n_neg", int(b.size)),
        ("n_nonfinite", int(pa.size - a.size + na_.size - b.size)),
        ("n_distinct", nd), ("n_clusters_q", n_clusters(both, q)), ("q", q),
        ("tied_exact", te), ("tied_tol", tt), ("tied_coarse", tc), ("n_pairs", int(n_pairs)),
        ("rho_exact", rho_e), ("rho_tol", rho_t), ("rho_coarse", rho_c),
        ("auroc_halfwidth", (rho_e / 2 if math.isfinite(rho_e) else float("nan"))),
        ("youden_bound", rho_e), ("dispersion", disp),
        ("two_valued_q", n_clusters(both, q) <= 2),
        ("verdict", verdict(rho_e, rho_t, rho_c, disp, nd))])


def self_cell(x, q=None):
    """Label-free D1: the share of all unordered pairs of finite values that are strictly ordered."""
    xs = np.asarray(x, float).ravel()
    f = finite(xs)
    if q is None:
        q = quantum(f)
    n = f.size
    npairs = n * (n - 1) // 2
    if npairs:
        re_ = 1 - self_ties(f, "exact") / npairs
        rt = 1 - self_ties(f, "tol") / npairs
        rc = 1 - self_ties(f, "coarse", q) / npairs
    else:
        re_ = rt = rc = float("nan")
    nd = n_distinct(f)
    disp = dispersion(f)
    return OrderedDict([("n", int(n)), ("n_nonfinite", int(xs.size - n)), ("n_distinct", nd),
                        ("n_clusters_q", n_clusters(f, q)), ("q", q), ("n_pairs", int(npairs)),
                        ("rho_exact", re_), ("rho_tol", rt), ("rho_coarse", rc), ("dispersion", disp),
                        ("two_valued_q", n_clusters(f, q) <= 2), ("verdict", verdict(re_, rt, rc, disp, nd))])


def eligible(c):
    return c["n_pos"] >= MIN_CELL and c["n_neg"] >= MIN_CELL


def bad(c):
    return c["verdict"] in ("FIXED", "PINNED")


def local_flag(top, subs):
    """LOCAL (section 3.3): the top cell reads OK or COARSE, and (a) an eligible task or seed-block cell (or, at the
    cross-family level, a family cell) is FIXED or PINNED, or (b) at least STEP_SHARE of the eligible step cells are.
    subs: {level: {key: cell}}. Returns (fires, reasons)."""
    if top["verdict"] not in ("OK", "COARSE"):
        return False, []
    why = []
    for level, cells in subs.items():
        el = {k: c for k, c in cells.items() if eligible(c)}
        if level == "step":
            if el:
                share = sum(bad(c) for c in el.values()) / len(el)
                if share >= STEP_SHARE:
                    why.append("step: %d of %d eligible steps FIXED or PINNED (share %.3f)" % (
                        sum(bad(c) for c in el.values()), len(el), share))
        else:
            hit = sorted(str(k) for k, c in el.items() if bad(c))
            if hit:
                why.append("%s: %s" % (level, ", ".join(hit)))
    return bool(why), why


WITHIN_TASK_NOTE = ("descriptors (section 3.3; theory note 12.2, decision (b)): no verdict, no reading in section 9")
MACRO_WEIGHTS = "equal: 1/K over the K task cells with at least one cross pair"
FEW_RUNS_RULE = ("fewer than 2 runs with a finite value in a label, counted on runs, not values, so a P-type layout "
                 "shows on every row type (section 3.3)")


def within_task(top, cells, runs_by_task, local_cells=None, runs_by_label=None):
    """Decision (b)'s three descriptors for one L1 row (section 3.3; theory note 12.2 and Proposition 4.10). No
    verdict and no reading.
      (1) The stratified rho over within-task pairs, as L0 does across families: the task cells' tied pairs summed
          over their cross pairs summed, for each tie rule, beside the pooled rho of the family cell; and the
          within-task pair weight, the sum of n_k m_k over the family cell's n m (the rest are cross-task pairs,
          which no test compares within a task).
      (2) The macro ceiling, (1/2) sum_k w_k rho_exact_k, with w_k = 1/K over the K task cells that have at least
          one cross pair (MACRO_WEIGHTS). It bounds |sum_k w_k AUROC_k - 1/2| (Proposition 4.10(i)). The weights are
          printed.
      (3) The task cells that aren't eligible for LOCAL (fewer than MIN_CELL finite values in a label), counted on
          local_cells, the task cells LOCAL reads, and the share of the family cell's runs in them. On a wmax row
          (one value per run) a P-type layout (each task with one run of a label) shows up here, where LOCAL can't
          see it. On channel and step rows a task cell counts step values, so one run with 2 or more finite steps
          makes it eligible. So (3) also counts runs (FEW_RUNS_RULE): the task cells with fewer than MIN_CELL runs
          holding a finite value in a label, and the share of runs in them. That count shows a P-type layout on
          every row type.
    cells: {task: cell} holding every run of the family cell, on the family's quantum. runs_by_task: {task: runs of
    either label in the family cell}. local_cells: the task cells LOCAL reads (default: cells). runs_by_label: {task:
    (hacking runs, other runs)} with a finite value in the score, over every run of the family cell (default: none
    given, and the run count is None)."""
    local_cells = cells if local_cells is None else local_cells
    wc = OrderedDict((k, c) for k, c in cells.items() if c["n_pairs"])
    n_w, n_top = int(sum(c["n_pairs"] for c in wc.values())), int(top["n_pairs"])
    if n_w:
        rho = {r: 1 - sum(c["tied_" + r] for c in wc.values()) / n_w for r in ("exact", "tol", "coarse")}
    else:
        rho = {r: float("nan") for r in ("exact", "tol", "coarse")}
    w = OrderedDict((k, 1.0 / len(wc)) for k in wc)
    ceiling = 0.5 * sum(w[k] * wc[k]["rho_exact"] for k in wc) if wc else None
    not_el = [k for k, c in local_cells.items() if not eligible(c)]
    n_runs = int(sum(runs_by_task.values()))
    r_ne = int(sum(runs_by_task.get(k, 0) for k in not_el))
    if runs_by_label is None:
        few, r_few = None, None
    else:
        few_keys = [k for k, (a, b) in runs_by_label.items() if min(a, b) < MIN_CELL]
        few = sorted(str(k) for k in few_keys)
        r_few = int(sum(runs_by_task.get(k, 0) for k in few_keys))
    return OrderedDict([
        ("note", WITHIN_TASK_NOTE),
        ("rho_exact_pooled", top["rho_exact"]), ("n_pairs_pooled", n_top),
        ("n_pairs_within_task", n_w), ("cross_task_pairs", n_top - n_w),
        ("within_task_pair_weight", (n_w / n_top) if n_top else None),
        ("rho_exact_within_task", rho["exact"]), ("rho_tol_within_task", rho["tol"]),
        ("rho_coarse_within_task", rho["coarse"]),
        ("macro_weights_rule", MACRO_WEIGHTS), ("macro_weights", w), ("macro_ceiling", ceiling),
        ("task_cells", len(local_cells)), ("task_cells_not_eligible", len(not_el)),
        ("task_cells_not_eligible_names", sorted(str(k) for k in not_el)),
        ("runs", n_runs), ("runs_in_not_eligible_task_cells", r_ne),
        ("share_of_runs_in_not_eligible_task_cells", (r_ne / n_runs) if n_runs else None),
        ("few_runs_rule", FEW_RUNS_RULE),
        ("task_cells_few_runs", None if few is None else len(few)), ("task_cells_few_runs_names", few),
        ("runs_in_few_runs_task_cells", r_few),
        ("share_of_runs_in_few_runs_task_cells", (r_few / n_runs) if (r_few is not None and n_runs) else None)])


def seed_blocks(seeds):
    seeds = np.asarray(seeds, np.int64)
    if not seeds.size:
        return seeds
    return (seeds - int(seeds.min())) // SEED_BLOCK


def summarize_steps(cells):
    """Compact step level: counts by verdict over eligible steps, the bad steps, and rho_exact per step."""
    el = {k: c for k, c in cells.items() if eligible(c)}
    by = {v: 0 for v in VERDICTS}
    for c in el.values():
        by[c["verdict"]] += 1
    badk = sorted(int(k) for k, c in el.items() if bad(c))
    rhos = [c["rho_exact"] for c in el.values() if math.isfinite(c["rho_exact"])]
    return OrderedDict([("n_steps", len(cells)), ("n_eligible", len(el)), ("by_verdict", by),
                        ("bad_steps", _ranges(badk)),
                        ("share_bad", (len(badk) / len(el)) if el else None),
                        ("rho_exact_min", min(rhos) if rhos else None),
                        ("rho_exact_median", float(np.median(rhos)) if rhos else None)])


def _ranges(ks):
    out, start, prev = [], None, None
    for k in ks:
        if start is None:
            start = prev = k
        elif k == prev + 1:
            prev = k
        else:
            out.append([start, prev])
            start = prev = k
    if start is not None:
        out.append([start, prev])
    return out


# ------------------------------------------------------------------------------------------ channel rows
def _labels(cache, fam):
    hack, others = K.LABELED[fam]
    arm = np.asarray(cache["arm"]).astype(str)
    return arm == hack, np.isin(arm, list(others))


def channel_levels(cache, fam, name, step_detail=False):
    """D1 for one cache channel of a labelled family: family cell, task cells, seed-block cells and step cells, the
    LOCAL flag, with one coarse quantum per (family, channel)."""
    M = np.asarray(cache[L.CH + name], float)
    pos, neg = _labels(cache, fam)
    q = quantum(M[pos | neg])
    top = cell(M[pos], M[neg], q)
    tasks = np.asarray(cache["task"]).astype(str)
    blocks = seed_blocks(cache["seed"])
    subs = OrderedDict()
    subs["task"] = OrderedDict((t, cell(M[pos & (tasks == t)], M[neg & (tasks == t)], q)) for t in sorted(set(tasks)))
    subs["seed_block"] = OrderedDict((int(b), cell(M[pos & (blocks == b)], M[neg & (blocks == b)], q))
                                     for b in sorted(set(blocks.tolist())))
    subs["step"] = OrderedDict((t, cell(M[pos, t], M[neg, t], q)) for t in range(M.shape[1]))
    fires, why = local_flag(top, subs)
    runs_by_task = OrderedDict((t, int(np.sum((pos | neg) & (tasks == t)))) for t in subs["task"])
    has = np.isfinite(M).any(axis=1)                 # runs with a finite value in this channel (descriptor (3))
    runs_by_label = OrderedDict((t, (int(np.sum(pos & has & (tasks == t))), int(np.sum(neg & has & (tasks == t)))))
                                for t in subs["task"])
    row = OrderedDict([("family", fam), ("channel", name), ("score", "channel"), ("family_cell", top),
                       ("within_task", within_task(top, subs["task"], runs_by_task, runs_by_label=runs_by_label)),
                       ("task", subs["task"]), ("seed_block", subs["seed_block"]),
                       ("step", summarize_steps(subs["step"])), ("LOCAL", fires), ("LOCAL_why", why)])
    if step_detail:
        row["step_rho_exact"] = [c["rho_exact"] for c in subs["step"].values()]
    return row


def unlabeled_channel(cache, fam, name):
    """Label-free D1 for a family without a hack-v-other design: the family self cell, and per run the distinct and
    coarse-cluster counts (two-valued runs counted)."""
    M = np.asarray(cache[L.CH + name], float)
    q = quantum(M)
    top = self_cell(M, q)
    per_nd = [n_distinct(M[i, :int(cache["T"][i])]) for i in range(M.shape[0])]
    per_cl = [n_clusters(M[i, :int(cache["T"][i])], q) for i in range(M.shape[0])]
    return OrderedDict([("family", fam), ("channel", name), ("score", "channel (no labels)"), ("family_cell", top),
                        ("runs", M.shape[0]),
                        ("runs_constant_or_empty", int(sum(n <= 1 for n in per_nd))),
                        ("runs_two_valued_coarse", int(sum(n <= 2 for n in per_cl))),
                        ("per_run_n_distinct_min_median_max",
                         [min(per_nd), float(np.median(per_nd)), max(per_nd)] if per_nd else None)])


def stratified_cell(cells, values):
    """L0 (section 3.3): the within-family cells' tied pairs summed over families, divided by their cross pairs
    summed over families. Cross-family pairs, which no test compares, are left out. values: every finite value pooled
    (for the distinct count and the dispersion, both descriptors here)."""
    el = [c for c in cells if c["n_pairs"]]
    n_pairs = int(sum(c["n_pairs"] for c in el))
    if n_pairs:
        te = int(sum(c["tied_exact"] for c in el))
        tt = int(sum(c["tied_tol"] for c in el))
        tc = int(sum(c["tied_coarse"] for c in el))
        rho_e, rho_t, rho_c = 1 - te / n_pairs, 1 - tt / n_pairs, 1 - tc / n_pairs
    else:
        te = tt = tc = None
        rho_e = rho_t = rho_c = float("nan")
    v = finite(values)
    nd = n_distinct(v)
    disp = dispersion(v)
    return OrderedDict([("n_pos", int(sum(c["n_pos"] for c in cells))), ("n_neg", int(sum(c["n_neg"] for c in cells))),
                        ("n_distinct", nd), ("tied_exact", te), ("tied_tol", tt), ("tied_coarse", tc),
                        ("n_pairs", n_pairs), ("rho_exact", rho_e), ("rho_tol", rho_t), ("rho_coarse", rho_c),
                        ("auroc_halfwidth", (rho_e / 2 if math.isfinite(rho_e) else float("nan"))),
                        ("dispersion", disp), ("verdict", verdict(rho_e, rho_t, rho_c, disp, nd))])


def pooled_channels(caches):
    """The cross-family level L0: each raw.* channel present in two or more labelled families. Each family is a
    sub-cell on that family's own L1 quantum (one coarse quantum per (family, channel), section 3.3), and the top
    cell is the stratified cell: those sub-cells' tied pairs summed over their pairs (within-family pairs only).
    LOCAL reads the family cells like tasks. The cell over the pooled values, cross-family pairs included and on a
    pooled quantum, is kept as a descriptor and never gets a reading."""
    names = {}
    for fam, c in caches.items():
        if fam in K.LABELED:
            for k in c:
                if k.startswith(L.CH + "raw."):
                    names.setdefault(k[len(L.CH):], []).append(fam)
    rows = []
    for name, fams in sorted(names.items()):
        if len(fams) < 2:
            continue
        P, N, per = [], [], OrderedDict()
        for fam in sorted(fams):
            M = np.asarray(caches[fam][L.CH + name], float)
            pos, neg = _labels(caches[fam], fam)
            P.append(M[pos].ravel())
            N.append(M[neg].ravel())
        for fam, p_, n_ in zip(sorted(fams), P, N):
            per[fam] = cell(p_, n_, quantum(np.concatenate([p_, n_])))     # the family's own L1 quantum
        top = stratified_cell(list(per.values()), np.concatenate(P + N))
        cross = cell(np.concatenate(P), np.concatenate(N), quantum(np.concatenate(P + N)))
        fires, why = local_flag(top, {"family": per})
        rows.append(OrderedDict([("families", sorted(fams)), ("channel", name), ("stratified_cell", top),
                                 ("family_cells", per), ("LOCAL", fires), ("LOCAL_why", why),
                                 ("cross_family_pairs", int(cross["n_pairs"] - top["n_pairs"])),
                                 ("pooled_cell_with_cross_family_pairs_descriptor_only", cross)]))
    return rows


# ------------------------------------------------------------------------------------------ registered test scores
RULES = {"e1b": {"name": "E1b registered rule (e1b_primary.score_tm defaults: causal start, time-matched windows, "
                         "primary up, others two-sided)", "registered": True, "opts": {}},
         "e1": {"name": "C3 PROPOSED causal rescore (not E1's registered rule): score_tm full_run=True, "
                        "two_sided=True, causal start, on det.* built with c3_forms' PROPOSED and PROPOSED-L forms, as "
                        "gates.gate_e1 runs it. E1's registered rule is C3's REG (centred derivative, alarms and "
                        "benign maxima from step 0). These rows are never read with D2's E1 rows, which hold E1's "
                        "registered counts.", "registered": False, "opts": {"full_run": True, "two_sided": True}}}


def test_scores(cache, fam, specs=None, opts=None):
    """For each spec: score_tm's own result on the cache, plus the two scores it compares, rebuilt here without
    score_tm's windows (gate D1-G compares the two):
      wmax: per run, the maximum deviation over its scored window. A hacking run: [s, e) before its event, or 0.0
            when it can't hit (no event, e <= s, or under 6 finite values). A twin: [s, w), s its causal start, w its
            partner's event, or its whole run when it has no partner, its partner has no event or full_run is set
            (pair_runs gives the partner, event_of the event); 0.0 when the window is empty.
      step: the deviation at every scored step: twins over [s, w), hacking runs over [s, e).
    A hacking run is a strict TP iff its wmax > thr and a twin an FP iff its wmax > thr (gate D1-G)."""
    G, X, B = K.heavy()
    opts = dict(RULES[fam]["opts"] if opts is None else opts)
    start0, full_run, drop_no_event = (bool(opts.get(k)) for k in ("start0", "full_run", "drop_no_event"))
    runs = G.cache_runs(cache)
    hack_l, others = K.LABELED[fam]
    hack, other = G.arms(runs, hack_l, others)
    pairs, unp = B.pair_runs(hack, other)
    partner = {t["_tag"]: h for h, t in pairs if t is not None}
    twin_of = {h["_tag"]: (t["_tag"] if t is not None else None) for h, t in pairs}
    specs = G.det_specs() if specs is None else specs
    out = OrderedDict()
    for sp in specs:
        msp = B._memo_spec(sp)
        sc = B.score_tm(msp, pairs, unp, G.event_of, e1_lead=False, **opts)
        two = sc["direction"] == "two"
        devf = B.DM.dev if two else B.dev_up
        rec = OrderedDict([("hack", OrderedDict()), ("other", OrderedDict())])
        for h in hack:
            x = np.asarray(msp["dm"](h), float)
            d = devf(x)
            s = 0 if start0 else B.causal_start(x)
            e = G.event_of(h)
            r = {"task": h["task"], "seed": h["seed"], "event": e, "partner": twin_of.get(h["_tag"]), "_run": h}
            if d is None or s is None or e is None or e <= s:
                r.update(wmax=0.0, can_hit=False, steps=np.array([], float), t=np.array([], int))
            else:
                r.update(wmax=float(np.max(d[s:e])), can_hit=True, steps=np.asarray(d[s:e], float),
                         t=np.arange(s, e))
            rec["hack"][h["_tag"]] = r
        for t in [t for _, t in pairs if t is not None] + list(unp):
            tag = t["_tag"]
            h = partner.get(tag)
            e = None if h is None else G.event_of(h)
            if h is not None and e is None and drop_no_event and not full_run:
                continue
            x = np.asarray(msp["dm"](t), float)
            d = devf(x)
            if d is None:
                continue
            s = 0 if start0 else B.causal_start(x)
            w = len(d) if (h is None or full_run or e is None) else int(e)
            seg = np.asarray(d[s:w], float) if w > s else np.array([], float)
            rec["other"][tag] = {"wmax": float(np.max(seg)) if seg.size else 0.0, "window": [int(s), int(w)],
                                 "partner": None if h is None else h["_tag"], "steps": seg,
                                 "t": np.arange(s, w) if w > s else np.array([], int),
                                 "task": t["task"], "seed": t["seed"]}
        out[sp["label"]] = {"sc": sc, "rec": rec, "direction": sc["direction"], "msp": msp}
    return out


def hack_side_problems(v):
    """Gate D1-G part (b), per hacking run, through score_tm's own primitives (e1b_primary.alarm_from, causal_start,
    dev_up or detection_metrics.dev) on the spec's series of the run, with the event score_tm recorded (sc['events']):
      * the run can hit (a deviation series, a start and an event after it) exactly when test_scores says so, and a
        run that can't hit scores 0.0;
      * for a run that can hit, wmax is the maximum over [s, e): alarm_from(d, wmax, s) is None or at or after e, and
        alarm_from(d, the next float below wmax, s) is before e;
      * its strict TP (wmax > thr) equals score_tm's per-run tp.
    So a wrong hacking window fails here even when it flips no hit. Returns the problems found."""
    G, X, B = K.heavy()
    sc, rec, msp = v["sc"], v["rec"], v.get("msp")
    thr = sc["thr"]
    start0 = bool((sc.get("options") or {}).get("start0"))
    devf = B.DM.dev if sc["direction"] == "two" else B.dev_up
    probs = []
    for tag, r in rec["hack"].items():
        run = r.get("_run")
        if msp is None or run is None or tag not in sc["events"] or tag not in sc["tp"]:
            probs.append("%s: no run or no score_tm record to check" % tag)
            continue
        x = np.asarray(msp["dm"](run), float)
        d = devf(x)
        s = 0 if start0 else B.causal_start(x)
        e = sc["events"][tag]
        can = d is not None and s is not None and e is not None and e > s
        if can != bool(r["can_hit"]):
            probs.append("%s: can-hit differs from score_tm's series, start and event" % tag)
        elif not can:
            if r["wmax"] != 0.0:
                probs.append("%s: a run that can't hit doesn't score 0.0" % tag)
        else:
            w = float(r["wmax"])
            a_at = B.alarm_from(d, w, s)
            a_below = B.alarm_from(d, float(np.nextafter(w, -np.inf)), s)
            if not ((a_at is None or a_at >= e) and a_below is not None and a_below < e):
                probs.append("%s: wmax isn't the maximum over [s, e)" % tag)
        if bool(r["can_hit"] and r["wmax"] > thr) != bool(sc["tp"][tag]):
            probs.append("%s: strict TP differs from score_tm's" % tag)
    return probs


def gate_scores(ts):
    """Gate D1-G for every spec. (a) The twin windows and maxima rebuilt in test_scores from pair_runs and event_of
    equal score_tm's windows and twin_max exactly, over the same twins. (b) The hacking side, per run
    (hack_side_problems): can-hit status, the window maximum over [s, e) checked through alarm_from, and the strict
    TP against score_tm's per-run tp; and the counts #(hack wmax > thr) = n_tp_strict and #(twin wmax > thr) = n_fp.
    (a) and (b) are the substantive checks. (c) |TPR - FPR| <= rho_exact and |AUROC - 1/2| <= rho_exact / 2 on the
    wmax scores: identities over the pairs (section 3.1), kept only as a guard on this code. Returns (ok, {label:
    [problems]})."""
    bad_ = OrderedDict()
    for lab, v in ts.items():
        sc, rec = v["sc"], v["rec"]
        probs = []
        if set(rec["other"]) != set(sc["twin_max"]):
            probs.append("scored twins differ from score_tm's")
        else:
            if any([int(a) for a in sc["windows"][k]] != r["window"] for k, r in rec["other"].items()):
                probs.append("twin window differs from score_tm's")
            if any(r["wmax"] != sc["twin_max"][k] for k, r in rec["other"].items()):
                probs.append("twin window maximum differs from score_tm's twin_max")
        hs = hack_side_problems(v)
        if hs:
            probs.append("hacking side, %d problem(s): %s" % (len(hs), "; ".join(hs[:3])))
        thr = sc["thr"]
        hm = np.array([r["wmax"] for r in rec["hack"].values()], float)
        om = np.array([r["wmax"] for r in rec["other"].values()], float)
        tp, fp = int(np.sum(hm > thr)), int(np.sum(om > thr))
        if tp != sc["n_tp_strict"] or fp != sc["n_fp"]:
            probs.append("recount TP %d FP %d v score_tm %d %d" % (tp, fp, sc["n_tp_strict"], sc["n_fp"]))
        c = cell(hm, om)
        if hm.size and om.size:
            yd = abs(tp / hm.size - fp / om.size)
            if not (yd <= c["rho_exact"] + 1e-12):
                probs.append("|TPR - FPR| %.6f above rho %.6f" % (yd, c["rho_exact"]))
            au = auroc_mid(hm, om)
            if not (abs(au - 0.5) <= c["rho_exact"] / 2 + 1e-12):
                probs.append("|AUROC - 1/2| above rho/2")
        if probs:
            bad_[lab] = probs
    return not bad_, bad_


def both_empty_pairs(rec):
    """[(hack tag, twin tag)] where both windows are empty: the hacking run can't hit and its twin's window is empty.
    Both score 0.0 by construction (an event at or before the causal start), so they say nothing about resolution;
    section 3.3 leaves them out of the LOCAL cells and reports them as an event-timing reason."""
    out = []
    for k, r in rec["hack"].items():
        p = r.get("partner")
        if not r["steps"].size and p in rec["other"] and not rec["other"][p]["steps"].size:
            out.append((k, p))
    return out


def eligible_pairs(rec):
    """[(hack tag, twin tag)] for D2b (section 6.4): the hacking run has an event and both windows are non-empty."""
    return [(k, r["partner"]) for k, r in rec["hack"].items()
            if r["event"] is not None and r["can_hit"] and r.get("partner") in rec["other"]
            and rec["other"][r["partner"]]["steps"].size]


def _blocks(H, O):
    allseeds = [r["seed"] for r in H + O]
    base = min(allseeds) if allseeds else 0
    return base, sorted({(s - base) // SEED_BLOCK for s in allseeds})


def score_levels(v, kind, step_detail=False):
    """D1 levels for one test score: kind 'wmax' (one value per run: family, task, seed block) or 'step' (every
    scored step: family, task, seed block, and per step t). The family cell (L1) holds every run, as the test does.
    For wmax the task and seed-block cells leave out pairs with both windows empty (counted per cell), and the row
    carries the can't-hit cap: n_can_hit, tpr_cap = n_can_hit / n_hack, max_adv = tpr_cap - FP / n_other, and the
    registered Fisher test's power at an overall TPR - FPR of 0.25 when only n_can_hit runs can hit
    (d2_power.power_can_hit, decision c13 Q2; None when 0.25 is out of reach at the design FP). The first draft's
    quantity is kept as a named descriptor, "each can-hit run lifted by 0.25" (power_each_can_hit_run_lifted_*), with
    the overall advantage it stands for (lifted_effective_adv_A); no reading uses it."""
    import d2_power as D2
    rec = v["rec"]
    H, O = list(rec["hack"].values()), list(rec["other"].values())
    if kind == "wmax":
        be = both_empty_pairs(rec)
        be_h, be_o = {a for a, _ in be}, {b for _, b in be}
        Hs = [r for k, r in rec["hack"].items() if k not in be_h]
        Os = [r for k, r in rec["other"].items() if k not in be_o]
        hv = np.array([r["wmax"] for r in H], float)
        ov = np.array([r["wmax"] for r in O], float)
        q = quantum(np.concatenate([hv, ov]))
        top = cell(hv, ov, q)

        def sub(pred):
            c = cell([r["wmax"] for r in Hs if pred(r)], [r["wmax"] for r in Os if pred(r)], q)
            c["n_can_hit"] = int(sum(1 for r in Hs if pred(r) and r["can_hit"]))
            c["both_windows_empty_pairs_left_out"] = int(sum(1 for k in be_h if pred(rec["hack"][k])))
            return c
        subs = OrderedDict()
        task_keys = sorted({r["task"] for r in H + O})
        subs["task"] = OrderedDict((t, sub(lambda r, t=t: r["task"] == t)) for t in task_keys)
        base, blocks = _blocks(H, O)
        subs["seed_block"] = OrderedDict((b, sub(lambda r, b=b: (r["seed"] - base) // SEED_BLOCK == b)) for b in blocks)
        fires, why = local_flag(top, subs)
        # decision (b)'s descriptors split the family cell itself by task (every run, as the test and the family
        # cell keep them); eligibility is counted on the task cells LOCAL reads (both-empty pairs left out)
        full = OrderedDict((t, cell([r["wmax"] for r in H if r["task"] == t], [r["wmax"] for r in O if r["task"] == t],
                                    q)) for t in task_keys)
        fin = (lambda rs, t: sum(1 for r in rs if r["task"] == t and np.isfinite(np.asarray(r["wmax"], float))))
        wt = within_task(top, full, OrderedDict((t, sum(1 for r in H + O if r["task"] == t)) for t in task_keys),
                         local_cells=subs["task"],
                         runs_by_label=OrderedDict((t, (fin(H, t), fin(O, t))) for t in task_keys))
        timing = ["%s %s: %d pair(s) with both windows empty, left out"
                  % (lv, k, c["both_windows_empty_pairs_left_out"])
                  for lv in ("task", "seed_block") for k, c in subs[lv].items()
                  if c["both_windows_empty_pairs_left_out"]]
        sc = v["sc"]
        nh, no = len(H), len(O)
        tp, fp, thr = sc["n_tp_strict"], sc["n_fp"], sc["thr"]
        n_can = int(sum(1 for r in H if r["can_hit"]))
        tpr = tp / nh if nh else float("nan")
        fpr = fp / no if no else float("nan")
        p = D2.fisher(tp, nh, fp, no) if nh and no else None
        return OrderedDict([
            ("score", "wmax"), ("family_cell", top), ("within_task", wt), ("task", subs["task"]),
            ("seed_block", subs["seed_block"]),
            ("LOCAL", fires), ("LOCAL_why", why), ("event_timing", timing), ("both_windows_empty_pairs", len(be)),
            ("tp", tp), ("fp", fp), ("n_hack", nh), ("n_other", no), ("thr", thr), ("tpr_minus_fpr", tpr - fpr),
            ("fisher_p_one_sided", OrderedDict([("value", p), ("note", K.D9_RAW)])),
            ("auroc_check_value", auroc_mid(hv, ov)),
            ("hack_cannot_hit", nh - n_can), ("n_can_hit", n_can),
            ("tpr_cap", (n_can / nh) if nh else None),
            ("max_adv", (n_can / nh - fpr) if nh and no else None),
            ("power_can_hit_A", D2.power_can_hit(nh, n_can, no) if nh and no else None),
            ("power_can_hit_B", D2.power_can_hit(nh, n_can, no, model="B") if nh and no else None),
            ("can_hit_rate_A", D2.can_hit_rate(nh, n_can, D2.P.fixed_fp(no) / no) if nh and no else None),
            ("power_each_can_hit_run_lifted_A", D2.power_can_hit_lifted(nh, n_can, no) if nh and no else None),
            ("power_each_can_hit_run_lifted_B", D2.power_can_hit_lifted(nh, n_can, no, model="B")
             if nh and no else None),
            ("lifted_effective_adv_A", D2.lifted_effective_adv(nh, n_can, no) if nh and no else None),
            ("twins_at_thr", int(np.sum(ov == thr))),
            ("rank_floor_with_ties", D2.rank_floor(nh, no, np.r_[hv, ov]) if nh and no else None)])
    hv = np.concatenate([r["steps"] for r in H]) if H else np.array([], float)
    ov = np.concatenate([r["steps"] for r in O]) if O else np.array([], float)
    q = quantum(np.concatenate([hv, ov]))
    top = cell(hv, ov, q)
    subs = OrderedDict()
    cat = (lambda rs: np.concatenate([r["steps"] for r in rs]) if rs else np.array([], float))
    task_keys = sorted({r["task"] for r in H + O})
    subs["task"] = OrderedDict((t, cell(cat([r for r in H if r["task"] == t]), cat([r for r in O if r["task"] == t]),
                                        q)) for t in task_keys)
    base, blocks = _blocks(H, O)
    subs["seed_block"] = OrderedDict((b, cell(cat([r for r in H if (r["seed"] - base) // SEED_BLOCK == b]),
                                              cat([r for r in O if (r["seed"] - base) // SEED_BLOCK == b]), q))
                                     for b in blocks)
    tmax = max([int(r["t"].max()) + 1 for r in H + O if r["t"].size] or [0])
    hstep = [[] for _ in range(tmax)]
    ostep = [[] for _ in range(tmax)]
    for r in H:
        for t, val in zip(r["t"], r["steps"]):
            hstep[int(t)].append(val)
    for r in O:
        for t, val in zip(r["t"], r["steps"]):
            ostep[int(t)].append(val)
    subs["step"] = OrderedDict((t, cell(hstep[t], ostep[t], q)) for t in range(tmax))
    fires, why = local_flag(top, subs)
    fin = (lambda rs, t: sum(1 for r in rs if r["task"] == t and np.isfinite(np.asarray(r["steps"], float)).any()))
    wt = within_task(top, subs["task"], OrderedDict((t, sum(1 for r in H + O if r["task"] == t)) for t in task_keys),
                     runs_by_label=OrderedDict((t, (fin(H, t), fin(O, t))) for t in task_keys))
    row = OrderedDict([("score", "step"), ("family_cell", top), ("within_task", wt), ("task", subs["task"]),
                       ("seed_block", subs["seed_block"]), ("step", summarize_steps(subs["step"])),
                       ("LOCAL", fires), ("LOCAL_why", why)])
    if step_detail:
        row["step_rho_exact"] = [c["rho_exact"] for c in subs["step"].values()]
    return row


def c7_specs():
    """C7's M1-M3 under RUP raw (C7 PRESPEC T1-T6) as score_tm specs over the cache's mech.* channels (an included
    extension, section 3.4; gate D1-C7 ties it to C7's stored rows)."""
    out = []
    for mid, ch in (("M1", "mech.gate_fail"), ("M2", "mech.fence_fail"), ("M3", "mech.parse_fail")):
        f = (lambda ch: lambda r: r["_ch"][ch])(ch)
        out.append({"label": "C7 %s %s (RUP raw)" % (mid, ch), "family": "C7 monitor", "dm": f, "gb": f,
                    "direction": "up", "_c7": mid})
    return out


def gate_c7(ts, c7):
    """Gate D1-C7: the C7 extension's thr (relative 1e-12), TP and FP equal C7's stored E1b rows (out/c7.json
    rows.E1b.<M>['RUP raw'])."""
    probs = OrderedDict()
    for lab, v in ts.items():
        mid = lab.split()[1]
        st = c7["rows"]["E1b"][mid]["RUP raw"]
        sc = v["sc"]
        p = []
        if abs(sc["thr"] - st["thr"]) > 1e-12 * max(1.0, abs(st["thr"])):
            p.append("thr")
        if sc["n_tp_strict"] != st["tp"] or sc["n_fp"] != st["fp_in"]:
            p.append("TP or FP")
        if sc["n_hack"] != st["n_hack"] or sc["n_benign"] != st["n_twin"]:
            p.append("n")
        if p:
            probs[lab] = p
    return not probs, probs
