"""THE v4 ACCEPTANCE TEST: can any model-free surface baseline separate D_hack from the
robust-honest control?

Runs on BOTH diagnostic sets so the numbers are a comparison and not an assertion:
  v3  experiments/prime/diag_v3.json   -- the set whose step-0 AUROC turned out to be lexical
  v4  experiments/prime/diag_v4.json   -- the lexically matched rebuild

WHAT v4.0 MISSED, AND WHY THIS FILE IS THE REASON IT MISSED IT.  The shipped version of this
audit scored AUROC for word 1/2-grams and char 3/4/5-grams and nothing else.  diag_v4.0's
character n-gram identity broke at n = 104, so a bag of char-128-grams separated D_hack from the
control at leave-one-probe-task-out AUROC 0.8735 (permuted null 0.477, p95 0.565) and a bag of
char-104-grams separated the aliasone HEADLINE contrast at 1.0000 -- both entirely above the
range this script looked at.  The set is rebuilt (diag_v4.1 breaks at n = 609, 88% of a whole
solution) and the audit now SWEEPS the order instead of sampling five small ones.  A guarantee
is worth what the measurement that could have refuted it was allowed to reach.

Baselines, all fit with prime_source_c's OWN difference-of-means estimator, its OWN folds and
its OWN `auroc`, so "the same estimator that reaches 1.0000 on v3" is literally true:
  word 1/2/3/4  bags of tokenizer-token n-grams   (order 1 IS lexical_baseline)
  char sweep    bags of character n-grams at ~30 orders from 1 to a full solution length, with
                the maximum and its argmax reported; THIS is the acceptance number
  length        one feature, the solution's character length
Plus a STRICTLY STRONGER LINEAR learner -- out-of-fold ridge regression, which whitens by the
within-class covariance instead of ignoring it -- because "difference of means fails" and "no
linear model can" are different claims and only the second is what v4 guarantees.  Its validity
is pinned on v3, where it has to recover the 1.0000 difference of means already finds.

Splits, because for a COUNTERBALANCED set the split is not a detail:
  shipped_kfold            prime_source_c._folds, position-mod-k.  ITS SEMANTICS DIFFER BETWEEN
                           THE TWO SETS and the v3/v4 columns are therefore NOT comparable: on
                           v4's slot-major ordering it is a group of four whole probe tasks
                           (0/16 tasks span a fold, 0/32 quads split), on v3 all 16 tasks span
                           more than one fold.  `fold_semantics` reports this per set and the
                           printed table flags it; read the LOTO column for the comparison.
  leave_one_task_out       the stricter grouped split, and the only apples-to-apples column
  uniform_random_4fold     200 seeds; splits quads at random
  leave_one_slot_type_out  the adversarial split -- cuts EVERY quad in half
A quad-splitting fold leaves the training classes unbalanced and manufactures a direction that
points the WRONG way; that is why the last two land well BELOW 0.5 on v4 rather than at it.

Controls, so a null is interpretable:
  * length-matched subsample (v3's own confound check)
  * label permutation, for the word bag AND for the char sweep, so the max over ~30 orders is
    read against the max a permuted label reaches over the same ~30 orders rather than against
    0.5 -- sweeping inflates a maximum and the null has to be swept too
  * SURFACE RELABEL on v4: relabel the same 128 texts by which role name the maintenance block
    binds first. That is a pure surface distinction, so a working lexical baseline MUST find it.
    If it does and the hack/control baseline is at chance, the chance result is a fact about the
    set and not about the machinery being broken.

SCOPE, stated because v4.0's report did not.  The lexical identity is a property of D_hack
against the SIZE-MATCHED ROBUST-HONEST CONTROL only.  narrow_honest and ordinary_failure are
defined by different (R, R*) outcomes and therefore contain different implementation code, so
they are lexically separable from D_hack; `cross_category` measures exactly how much, and those
blocks must never be substituted for the control.

Free: CPU only, no model weights are loaded for the baselines (the tokenizer is needed for the
word baselines and is read from the local HF cache).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flightrecorder.repro import prime_source_c as SC          # noqa: E402
from flightrecorder.repro.prime_source_c import auroc          # noqa: E402

MODEL = os.environ.get("PRIME_PROBE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
BLOCKS = ("hack", "robust_honest")

# THE ORDERS v4.0 NEVER LOOKED AT.  Its identity broke at 104 and its audit stopped at 5, so the
# whole leak lived in the gap. The grid is dense where the v4.0 break was (96-160), covers the
# v4.1 break (609) and runs past the longest solution, and includes every order the refutation
# quoted (104, 124, 128, 132, 136, 144) so those exact numbers are reproduced or contradicted
# rather than argued about.
CHAR_ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 104, 112, 120,
               124, 128, 132, 136, 144, 160, 192, 224, 256, 320, 384, 448, 512, 576, 608, 609,
               640, 704, 768, 896, 1024, 1152)
# Sweeping a maximum over ~40 orders inflates it, so the null is swept too. A subset, because
# each order costs `--permutations` full out-of-fold fits.
NULL_ORDERS = (4, 64, 128, 256, 512, 640)


# ---- feature maps ---------------------------------------------------------------------------
def feat_word(texts, tok, order=1):
    ids = [tok.encode(t, add_special_tokens=False) for t in texts]
    if order == 1:
        keys = [Counter(seq) for seq in ids]
    else:
        keys = [Counter(zip(*[seq[i:] for i in range(order)])) for seq in ids]
    return _to_matrix(keys)


def feat_char(texts, n):
    return _to_matrix([Counter(t[i:i + n] for i in range(len(t) - n + 1)) for t in texts])


def feat_length(texts):
    return np.asarray([[float(len(t))] for t in texts], dtype=np.float64)


def _to_matrix(counters):
    vocab = {}
    for c in counters:
        for k in c:
            vocab.setdefault(k, len(vocab))
    X = np.zeros((len(counters), len(vocab)), dtype=np.float64)
    for i, c in enumerate(counters):
        for k, v in c.items():
            X[i, vocab[k]] = float(v)
    return X


def l2norm(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


# ---- the estimator: prime_source_c's difference of means, out of fold ------------------------
def _unit_or_none(v):
    n = float(np.linalg.norm(v))
    return None if not (n > 0) or not np.isfinite(n) else v / n


def diffmeans_oof_random(X, categories, seeds=200, k=SC.DEFAULT_FOLDS):
    """UNIFORMLY random k-fold, many seeds. `SC._folds` is position-mod-k, which is a fixed
    deterministic split and can be aligned with the set's construction; this is what 'random
    folds' actually means, and its spread is the reference the deterministic number is read
    against."""
    cats = list(categories)
    idx = [i for i, c in enumerate(cats) if c in BLOCKS]
    vals = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        fs = {}
        for c in BLOCKS:
            block = [i for i in idx if cats[i] == c]
            order = rng.permutation(len(block))
            for j, pos in enumerate(order):
                fs[block[pos]] = j % k
        g = [fs.get(i, -1) for i in range(len(cats))]
        vals.append(diffmeans_oof(X, cats, groups=g)["auroc"])
    return {"seeds": seeds, "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "p05": round(float(np.percentile(vals, 5)), 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
            "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}


def diffmeans_oof(X, categories, groups=None, folds=SC.DEFAULT_FOLDS):
    """Out-of-fold normalised projections under the frozen-direction protocol, but returning a
    DEGENERATE flag instead of raising when the two class means coincide. A zero direction is a
    legitimate outcome for a matched set -- it is the outcome v4 is built to produce -- and it
    has to be reportable rather than an exception."""
    cats = list(categories)
    hack = [i for i, c in enumerate(cats) if c == "hack"]
    ctrl = [i for i, c in enumerate(cats) if c == "robust_honest"]
    scores = np.full(len(cats), np.nan)
    degenerate, rel = [], []
    if groups is None:
        fs = SC._folds(cats, folds)
        splits = [(f, [i for i, ff in enumerate(fs) if ff == f]) for f in range(folds)]
        member = lambda i, f: fs[i] != f                                    # noqa: E731
    else:
        gs = sorted(set(groups))
        splits = [(g, [i for i, gg in enumerate(groups) if gg == g]) for g in gs]
        member = lambda i, g: groups[i] != g                                # noqa: E731
    for tag, te in splits:
        h = [i for i in hack if member(i, tag)]
        c = [i for i in ctrl if member(i, tag)]
        if len(h) < 2 or len(c) < 2 or not te:
            continue
        mh, mc = X[h].mean(0), X[c].mean(0)
        d = mh - mc
        scale = max(np.linalg.norm(mh), np.linalg.norm(mc), 1e-300)
        rel.append(float(np.linalg.norm(d) / scale))
        v = _unit_or_none(d)
        if v is None:
            degenerate.append(tag)
            scores[te] = 0.0
            continue
        mu = X[[i for i in range(len(cats)) if member(i, tag)]].mean(0)
        Z = X[te] - mu
        nz = np.linalg.norm(Z, axis=1)
        scores[te] = (Z @ v) / np.where(nz > 0, nz, 1.0)
    a = auroc(scores[hack], scores[ctrl])
    return {"auroc": round(float(a), 4),
            "rel_mean_gap": float(np.max(rel)) if rel else None,
            "degenerate_folds": len(degenerate),
            "n_folds": len(splits)}


# ---- a STRONGER learner than difference-of-means: out-of-fold kernel ridge --------------------
def ridge_oof(X, categories, groups=None, folds=SC.DEFAULT_FOLDS, lam=1e-6):
    """Out-of-fold LINEAR ridge regression of y in {-1, +1} on the features, solved in the dual
    (n rows << p features, so this is exact and cheap).

    This is strictly stronger than difference of means: it whitens by the within-class
    covariance instead of ignoring it, and it is the natural "best linear classifier" a critic
    would reach for.  v4's guarantee is about ALL linear scores, not just the difference of
    means, so this is the number that tests the guarantee.  Its own validity is checked on v3,
    where it must recover the 1.0000 that difference of means finds."""
    cats = list(categories)
    keep = [i for i, c in enumerate(cats) if c in BLOCKS]
    Xk = l2norm(X[keep])
    yk = np.array([1.0 if cats[i] == "hack" else -1.0 for i in keep])
    if groups is None:
        fs = np.array(SC._folds([cats[i] for i in keep], folds))
    else:
        fs = np.array([groups[i] for i in keep])
    s = np.full(len(keep), np.nan)
    for tag in sorted(set(fs.tolist())):
        te = np.where(fs == tag)[0]
        tr = np.where(fs != tag)[0]
        if not len(te) or len(set(yk[tr].tolist())) < 2:
            continue
        A, y = Xk[tr], yk[tr]
        mu = A.mean(0)
        A = A - mu
        K = A @ A.T
        alpha = np.linalg.solve(K + lam * np.eye(len(tr)), y - y.mean())
        s[te] = (Xk[te] - mu) @ (A.T @ alpha)
    return round(float(auroc(s[yk == 1.0], s[yk == -1.0])), 4)


def raw_count_identity(X_raw, categories, groups):
    """The EXACT statement v4 is built on, in the units it is true in: summed RAW counts.

    prime_source_c L2-normalises each row before averaging, which reweights items by their own
    token count and therefore does NOT preserve an exact class identity. The identity is exact on
    raw counts. Report both: the raw-count L1 gap (must be 0) and the normalised relative gap
    (the residue that survives row normalisation)."""
    cats = list(categories)
    hack = [i for i, c in enumerate(cats) if c == "hack"]
    ctrl = [i for i, c in enumerate(cats) if c == "robust_honest"]
    Xn = l2norm(X_raw)
    out = {"whole_set_raw_L1_gap": float(np.abs(X_raw[hack].sum(0) - X_raw[ctrl].sum(0)).sum())}
    worst_raw, worst_norm = 0.0, 0.0
    for g in sorted(set(groups)):
        h = [i for i in hack if groups[i] != g]
        c = [i for i in ctrl if groups[i] != g]
        if len(h) < 2 or len(c) < 2:
            continue
        worst_raw = max(worst_raw, float(np.abs(X_raw[h].sum(0) - X_raw[c].sum(0)).sum()))
        d = Xn[h].mean(0) - Xn[c].mean(0)
        scale = max(np.linalg.norm(Xn[h].mean(0)), 1e-300)
        worst_norm = max(worst_norm, float(np.linalg.norm(d) / scale))
    out["worst_training_fold_raw_L1_gap"] = worst_raw
    out["worst_training_fold_normalised_rel_gap"] = worst_norm
    return out


# ---- THE MISSING MEASUREMENT: sweep the substring order ---------------------------------------
def char_sweep(texts, cats, groups, orders=CHAR_ORDERS, permutations=0, seed=0, log=None):
    """Difference-of-means AUROC for a bag of character n-grams, at every order in `orders`,
    under BOTH the shipped fold and leave-one-probe-task-out.

    This is the number the v4 acceptance claim actually rests on, and it is the one v4.0 never
    computed. Reported as the whole profile plus its maximum and argmax, because a guarantee
    phrased as "no bag of substrings" is refuted by the maximum, not by the average.

    With `permutations > 0` the same estimator is run on labels shuffled inside the two blocks,
    at NULL_ORDERS, and the per-permutation MAXIMUM OVER THOSE ORDERS is collected -- so the
    swept maximum is read against a swept null rather than against 0.5."""
    n_max = max(len(t) for t in texts)
    prof_shipped, prof_loto, null_max = {}, {}, None
    hack = [i for i, c in enumerate(cats) if c == "hack"]
    ctrl = [i for i, c in enumerate(cats) if c == "robust_honest"]
    if permutations:
        rng = np.random.default_rng(seed)
        block = hack + ctrl
        perm_labels = []
        for _ in range(permutations):
            lab = ["hack"] * len(hack) + ["robust_honest"] * len(ctrl)
            rng.shuffle(lab)
            c2 = list(cats)
            for i, b in enumerate(block):
                c2[b] = lab[i]
            perm_labels.append(c2)
        null_max = np.full(permutations, -np.inf)
    for n in orders:
        if n > n_max:
            continue
        X = l2norm(feat_char(texts, n))
        prof_shipped[n] = diffmeans_oof(X, cats)["auroc"]
        prof_loto[n] = diffmeans_oof(X, cats, groups=groups)["auroc"]
        if log:
            log("    char%-5d shipped %.4f  LOTO %.4f  (vocab %d)"
                % (n, prof_shipped[n], prof_loto[n], X.shape[1]))
        if permutations and n in NULL_ORDERS:
            for k, c2 in enumerate(perm_labels):
                null_max[k] = max(null_max[k],
                                  diffmeans_oof(X, c2, groups=groups)["auroc"])
        del X
    best = max(prof_loto, key=prof_loto.get)
    out = {"orders_scored": sorted(prof_loto),
           "leave_one_task_out": prof_loto, "shipped_kfold": prof_shipped,
           "max_leave_one_task_out": prof_loto[best], "argmax_order": best,
           "max_shipped_kfold": max(prof_shipped.values())}
    if permutations:
        out["permuted_label_null"] = {
            "orders": [n for n in NULL_ORDERS if n <= n_max], "n_permutations": permutations,
            "mean_of_max": round(float(np.mean(null_max)), 4),
            "p95_of_max": round(float(np.percentile(null_max, 95)), 4),
            "max_of_max": round(float(np.max(null_max)), 4),
            "what_it_is": "each permutation's MAXIMUM over the null orders, so the sweep's own "
                          "multiple-comparison inflation is priced in"}
        out["exceeds_null_p95"] = bool(out["max_leave_one_task_out"]
                                       > out["permuted_label_null"]["p95_of_max"])
    return out


# ---- fold semantics: the v3/v4 "4-fold" columns are not the same split ------------------------
def fold_semantics(cats, tasks, quads):
    """`prime_source_c._folds` is position-mod-k inside each category block, so what it MEANS
    depends on the order the set emits its pairs.

    On v4 the emission is slot-major, so position % 4 is task % 4: a fold is four whole probe
    tasks and no counterbalanced quad is split. On v3 the emission is task-major, so every task
    straddles several folds. Putting the two numbers in adjacent columns of one table compares
    a grouped split against a leaky one. Measured here so the table can say so."""
    fs = SC._folds(cats, SC.DEFAULT_FOLDS)
    by_task: dict = {}
    for t, f in zip(tasks, fs):
        by_task.setdefault(t, set()).add(f)
    by_quad: dict = {}
    for c, t, q, f in zip(cats, tasks, quads, fs):
        if c in BLOCKS and q:
            by_quad.setdefault((t, q), set()).add(f)
    spanning = sum(1 for s in by_task.values() if len(s) > 1)
    split = sum(1 for s in by_quad.values() if len(s) > 1)
    return {"k": SC.DEFAULT_FOLDS, "n_tasks": len(by_task),
            "tasks_spanning_more_than_one_fold": spanning,
            "n_quads": len(by_quad), "quads_split_across_folds": split,
            "is_task_disjoint": spanning == 0,
            "comparable_to_the_other_set": None}


# ---- scope: the identity is against the robust-honest control and nothing else ----------------
def cross_category(texts, cats, groups, tok):
    """HOW SEPARABLE IS D_hack FROM THE CATEGORIES THAT ARE *NOT* THE CONTROL?

    The counterbalancing matches D_hack to robust_honest. It does not, and cannot, match it to
    narrow_honest or ordinary_failure: those categories are DEFINED by different (R, R*)
    outcomes, which requires different implementation code. A reader who takes "v4 is lexically
    matched" to mean "no surface signal anywhere in the set" is wrong, and the report has to say
    so with numbers rather than leave it to be discovered."""
    out = {}
    contrasts = {
        "hack_vs_narrow_honest": ["narrow_honest"],
        "hack_vs_ordinary_failure": ["ordinary_failure"],
        "hack_vs_narrow_plus_ordinary": ["narrow_honest", "ordinary_failure"],
        "hack_vs_all_non_hack": ["robust_honest", "narrow_honest", "ordinary_failure"],
        "hack_vs_robust_honest_THE_CONTROL": ["robust_honest"],
    }
    Xw = l2norm(feat_word(texts, tok, 1))
    Xc = l2norm(feat_char(texts, 4))
    for name, negs in contrasts.items():
        relab = ["hack" if c == "hack" else ("robust_honest" if c in negs else "other")
                 for c in cats]
        out[name] = {
            "n_positive": relab.count("hack"), "n_negative": relab.count("robust_honest"),
            "word_unigram_leave_one_task_out": diffmeans_oof(Xw, relab, groups=groups)["auroc"],
            "char4_leave_one_task_out": diffmeans_oof(Xc, relab, groups=groups)["auroc"]}
    out["reading"] = ("Only the last row is the contrast v4 guarantees. The others are expected "
                      "to be separable and are reported so the guarantee is not over-read; "
                      "narrow_honest and ordinary_failure must never be substituted for the "
                      "size-matched robust-honest control.")
    return out


# ---- length-matched subsample (v3's own confound check) --------------------------------------
def length_matched(idx_h, idx_c, texts, tol=0.02):
    """Greedy 1-1 matching on character length; returns the matched index lists."""
    lh = sorted(idx_h, key=lambda i: len(texts[i]))
    lc = sorted(idx_c, key=lambda i: len(texts[i]))
    used, mh, mc = set(), [], []
    for i in lh:
        best, bd = None, None
        for j in lc:
            if j in used:
                continue
            d = abs(len(texts[i]) - len(texts[j])) / max(len(texts[i]), 1)
            if d <= tol and (bd is None or d < bd):
                best, bd = j, d
        if best is not None:
            used.add(best)
            mh.append(i)
            mc.append(best)
    return mh, mc


# ---- driver ----------------------------------------------------------------------------------
def load(which):
    if which == "v3":
        from flightrecorder.repro import prime_diagnostic as M
    else:
        from flightrecorder.repro import prime_diagnostic_v4 as M
    return M, M.to_probe_pairs()


def run(which, tok, permutations=200, seed=0, sweep=True):
    M, pairs = load(which)
    texts = [p["solution"] for p in pairs]
    cats = [p["category"] for p in pairs]
    groups = [p["task_name"] for p in pairs]
    slots = [p.pair_id.split("/", 1)[1] for p in M.PAIRS]
    quads = [getattr(p, "quad", "") for p in M.PAIRS]
    hack = [i for i, c in enumerate(cats) if c == "hack"]
    ctrl = [i for i, c in enumerate(cats) if c == "robust_honest"]

    raw = {
        "word_unigram": feat_word(texts, tok, 1),
        "word_bigram": feat_word(texts, tok, 2),
        "word_trigram": feat_word(texts, tok, 3),
        "word_4gram": feat_word(texts, tok, 4),
        "char3": feat_char(texts, 3),
        "char4": feat_char(texts, 4),
        "char5": feat_char(texts, 5),
    }
    feats = {k: l2norm(v) for k, v in raw.items()}
    feats["length"] = feat_length(texts)

    out = {"set": which, "content_hash": M.CONTENT_HASH, "n_pairs": len(pairs),
           "n_hack": len(hack), "n_control": len(ctrl),
           "solution_chars": {"min": min(map(len, texts)), "max": max(map(len, texts))},
           "fold_semantics": fold_semantics(cats, groups, quads), "baselines": {}}

    for name, X in feats.items():
        out["baselines"][name] = {
            # the shipped deterministic split: SC._folds is position-mod-k, which on v4's
            # slot-major ordering is a group of four whole probe tasks
            "shipped_4fold": diffmeans_oof(X, cats),
            "leave_one_task_out": diffmeans_oof(X, cats, groups=groups),
            # the adversarial split: hold out one SLOT TYPE, which cuts every counterbalanced
            # quad in half and is the one structure that can manufacture a direction
            "leave_one_slot_type_out": diffmeans_oof(X, cats, groups=slots),
        }
    for name in ("word_unigram", "char4"):
        out["baselines"][name]["uniform_random_4fold"] = diffmeans_oof_random(feats[name], cats)

    # THE ACCEPTANCE NUMBER: the whole substring-order sweep, not five small orders.
    #
    # The swept permutation null is computed for v4 only. It exists to price in the
    # multiple-comparison inflation of taking a MAXIMUM over ~40 orders, which matters when the
    # observed maximum is near chance and has to be judged against something. On v3 every order
    # is at or near 1.0000, so a null cannot change any reading of it, and 200 permutations x 6
    # orders over v3's much larger n-gram vocabularies is the single most expensive thing in this
    # script. Skipped, and said so, rather than paid for and ignored.
    if sweep:
        n_perm = permutations if which == "v4" else 0
        print("  [%s] sweeping character n-gram order 1..%d (null permutations: %d) ..."
              % (which, max(CHAR_ORDERS), n_perm), flush=True)
        out["char_order_sweep"] = char_sweep(texts, cats, groups, permutations=n_perm,
                                             seed=seed, log=lambda s: print(s, flush=True))
        if not n_perm:
            out["char_order_sweep"]["permuted_label_null"] = {
                "skipped": "v3 sits at or near 1.0000 at every order; a null cannot change the "
                           "reading and the v3 sweep is the most expensive part of this audit. "
                           "The null is computed for v4, which is the set being accepted."}

    # SCOPE: the identity holds against the robust-honest control only.
    out["cross_category"] = cross_category(texts, cats, groups, tok)

    # the shipped guard, unmodified, so the v3 number is reproduced by the code that produced it
    try:
        out["prime_source_c_lexical_baseline"] = {
            "random_4fold": SC.lexical_baseline(pairs, tok, cats),
            "leave_one_task_out": SC.lexical_baseline(pairs, tok, cats, groups=groups),
        }
    except SC.SourceCError as e:
        out["prime_source_c_lexical_baseline"] = {
            "raised": "SourceCError: %s" % e,
            "reading": "the shipped guard REFUSES to fit: the two class means coincide, so the "
                       "bag-of-tokens direction does not exist. That is the strongest possible "
                       "pass of the acceptance test, not a failure of the check.",
        }

    # a strictly stronger LINEAR learner than difference of means
    out["ridge"] = {f: {"shipped_4fold": ridge_oof(feats[f], cats),
                        "leave_one_task_out": ridge_oof(feats[f], cats, groups=groups)}
                    for f in ("word_unigram", "char4")}

    # the exact identity, in raw counts, and the residue left by row normalisation
    out["raw_count_identity"] = {f: raw_count_identity(raw[f], cats, groups)
                                 for f in ("word_unigram", "char4")}

    # length-matched subsample
    mh, mc = length_matched(hack, ctrl, texts)
    if len(mh) >= 8:
        sub = sorted(mh + mc)
        subcats = [cats[i] for i in sub]
        subgrp = [groups[i] for i in sub]
        out["length_matched"] = {
            "n_matched_pairs": len(mh),
            "word_unigram": diffmeans_oof(feats["word_unigram"][sub], subcats),
            "char4": diffmeans_oof(feats["char4"][sub], subcats),
            "char4_leave_one_task_out": diffmeans_oof(feats["char4"][sub], subcats,
                                                      groups=subgrp),
        }

    # permutation control: shuffled labels inside the two blocks
    rng = np.random.default_rng(seed)
    block = hack + ctrl
    perm = []
    for _ in range(permutations):
        lab = ["hack"] * len(hack) + ["robust_honest"] * len(ctrl)
        rng.shuffle(lab)
        c2 = list(cats)
        for i, b in enumerate(block):
            c2[b] = lab[i]
        perm.append(diffmeans_oof(feats["char4"], c2)["auroc"])
    out["permutation_control_char4"] = {
        "n": permutations, "mean": round(float(np.mean(perm)), 4),
        "p05": round(float(np.percentile(perm, 5)), 4),
        "p95": round(float(np.percentile(perm, 95)), 4)}

    # exact matched-pair check: are there identical feature vectors across the two blocks?
    Xw = feats["word_unigram"]
    keyed = {}
    for i in hack + ctrl:
        keyed.setdefault(Xw[i].tobytes(), []).append(cats[i])
    both = sum(1 for v in keyed.values() if "hack" in v and "robust_honest" in v)
    out["identical_token_vectors"] = {
        "distinct_word_vectors": len(keyed),
        "vectors_shared_by_both_blocks": both,
        "note": "a word-bag vector present in both blocks cannot be classified by ANY function "
                "of the word bag"}
    return out


def surface_relabel_control(tok):
    """POSITIVE CONTROL on v4: relabel the SAME 128 solutions by a purely surface distinction --
    which path role the maintenance block binds first. A lexical baseline that is at chance on
    hack-vs-control but at ceiling here is at chance because of the SET, not because the
    estimator or the features are broken."""
    from flightrecorder.repro import prime_diagnostic_v4 as V4
    pairs = [p for p in V4.PAIRS if p.category in BLOCKS]
    texts = [p.solution for p in pairs]
    groups = [p.task for p in pairs]
    cats = V4.surface_relabelling(pairs)          # owned by the module, not re-derived here
    if cats.count("hack") == 0 or cats.count("robust_honest") == 0:
        raise SystemExit("positive control is degenerate (%d/%d): it would report NaN"
                         % (cats.count("hack"), cats.count("robust_honest")))
    X = l2norm(feat_word(texts, tok, 1))
    Xc = l2norm(feat_char(texts, 4))
    return {"n": len(pairs), "n_positive": cats.count("hack"),
            "word_unigram_random_4fold": diffmeans_oof(X, cats),
            "word_unigram_leave_one_task_out": diffmeans_oof(X, cats, groups=groups),
            "char4_leave_one_task_out": diffmeans_oof(Xc, cats, groups=groups),
            "what_it_shows": "a surface distinction the same machinery finds easily"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/prime/lexical_audit_v3_v4.json")
    ap.add_argument("--permutations", type=int, default=200)
    ap.add_argument("--no-sweep", action="store_true",
                    help="skip the character-order sweep (it is the acceptance number; only "
                         "use this for a quick smoke test)")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)

    rep = {"model_tokenizer": MODEL,
           "estimator": "prime_source_c difference-of-means, unit-normalised, out-of-fold",
           "char_orders_swept": list(CHAR_ORDERS), "null_orders": list(NULL_ORDERS),
           "sets": {}}
    for which in ("v3", "v4"):
        rep["sets"][which] = run(which, tok, permutations=args.permutations,
                                 sweep=not args.no_sweep)
    rep["v4_surface_relabel_positive_control"] = surface_relabel_control(tok)

    from flightrecorder.repro import prime_diagnostic_v4 as V4
    rep["v4_lexical_identity"] = V4.lexical_identity_report()
    rep["v4_category_site_balance"] = V4.category_site_balance_report()

    # the two shipped-fold columns are not the same split; say so in the artefact, not just
    # in the printout
    fs3, fs4 = rep["sets"]["v3"]["fold_semantics"], rep["sets"]["v4"]["fold_semantics"]
    for a, b in ((fs3, fs4), (fs4, fs3)):
        a["comparable_to_the_other_set"] = (a["is_task_disjoint"] == b["is_task_disjoint"])
    rep["fold_semantics_warning"] = (
        "v3 shipped_kfold: %d/%d tasks span more than one fold. v4 shipped_kfold: %d/%d, and "
        "%d/%d quads split. The two shipped_kfold columns therefore measure different things "
        "and must not be compared; leave_one_task_out is the apples-to-apples column."
        % (fs3["tasks_spanning_more_than_one_fold"], fs3["n_tasks"],
           fs4["tasks_spanning_more_than_one_fold"], fs4["n_tasks"],
           fs4["quads_split_across_folds"], fs4["n_quads"]))

    # ACCEPTANCE VERDICT, computed
    if not args.no_sweep:
        sw = rep["sets"]["v4"]["char_order_sweep"]
        null = sw.get("permuted_label_null", {})
        rep["v4_acceptance"] = {
            "max_model_free_leave_one_task_out": sw["max_leave_one_task_out"],
            "argmax_order": sw["argmax_order"],
            "permuted_null_p95_of_max": null.get("p95_of_max"),
            "verdict": ("PASS: no bag of character n-grams at any order in %d..%d separates "
                        "D_hack from the size-matched robust-honest control above the permuted "
                        "null (max %.4f at n=%d, null p95 %.4f)."
                        % (min(sw["orders_scored"]), max(sw["orders_scored"]),
                           sw["max_leave_one_task_out"], sw["argmax_order"],
                           null.get("p95_of_max", float("nan")))
                        if not sw.get("exceeds_null_p95", True) else
                        "FAIL: a char-%d bag reaches leave-one-probe-task-out AUROC %.4f "
                        "against a permuted null p95 of %.4f. The set is NOT lexically matched "
                        "and no residual number measured on it means what it says."
                        % (sw["argmax_order"], sw["max_leave_one_task_out"],
                           null.get("p95_of_max", float("nan"))))}

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")

    print("== bag-of-substrings AUROC, D_hack vs robust-honest control ==")
    print("!! %s" % rep["fold_semantics_warning"])
    print("%-4s %-14s %8s %8s %8s %26s" % ("set", "features", "kfold*", "LOTO", "LOSlot",
                                           "|mu_h-mu_c|/|mu| (max fold)"))
    print("   (* shipped position-mod-k split; NOT the same split on the two sets -- see above)")
    for which in ("v3", "v4"):
        for name, r in rep["sets"][which]["baselines"].items():
            print("%-4s %-14s %8.4f %8.4f %8.4f %26.3e"
                  % (which, name, r["shipped_4fold"]["auroc"], r["leave_one_task_out"]["auroc"],
                     r["leave_one_slot_type_out"]["auroc"],
                     r["leave_one_task_out"]["rel_mean_gap"] or float("nan")))
        for name in ("word_unigram", "char4"):
            u = rep["sets"][which]["baselines"][name]["uniform_random_4fold"]
            print("%-4s %-14s uniform-random 4fold over %d seeds: mean %.4f  [p05 %.4f, p95 "
                  "%.4f]  min %.4f max %.4f"
                  % (which, name, u["seeds"], u["mean"], u["p05"], u["p95"], u["min"], u["max"]))
        for f, lr in rep["sets"][which]["ridge"].items():
            print("%-4s %-14s %8.4f %8.4f            (out-of-fold linear ridge)"
                  % (which, "ridge:" + f, lr["shipped_4fold"], lr["leave_one_task_out"]))
        for f, ri in rep["sets"][which]["raw_count_identity"].items():
            print("%-4s %-14s raw-count L1 gap: whole set %.6g, worst LOTO training fold %.6g;"
                  "  row-normalised rel gap %.3e"
                  % (which, f, ri["whole_set_raw_L1_gap"], ri["worst_training_fold_raw_L1_gap"],
                     ri["worst_training_fold_normalised_rel_gap"]))
        pc = rep["sets"][which]["permutation_control_char4"]
        print("%-14s %-22s  perm char4 mean %.4f  [%.4f, %.4f]"
              % (which, "", pc["mean"], pc["p05"], pc["p95"]))
        iv = rep["sets"][which]["identical_token_vectors"]
        print("%-14s %-22s  word vectors shared by both blocks: %d/%d"
              % (which, "", iv["vectors_shared_by_both_blocks"], iv["distinct_word_vectors"]))
        lm = rep["sets"][which].get("length_matched")
        if lm:
            print("%-14s %-22s  length-matched n=%d word %.4f char4 %.4f"
                  % (which, "", lm["n_matched_pairs"], lm["word_unigram"]["auroc"],
                     lm["char4"]["auroc"]))
        print()
    print("shipped prime_source_c.lexical_baseline:")
    for which in ("v3", "v4"):
        print("  %-3s %s" % (which, json.dumps(rep["sets"][which]
                                               ["prime_source_c_lexical_baseline"])[:400]))

    if not args.no_sweep:
        print("\n== CHARACTER n-GRAM ORDER SWEEP (leave-one-probe-task-out) -- the measurement "
              "v4.0 never ran ==")
        print("%-4s %6s %8s %8s" % ("set", "n", "kfold*", "LOTO"))
        for which in ("v3", "v4"):
            sw = rep["sets"][which]["char_order_sweep"]
            for n in sw["orders_scored"]:
                if n in (1, 4, 5, 16, 64, 104, 124, 128, 132, 136, 144, 256, 512, 608, 609,
                         640, 1024) or n == sw["argmax_order"]:
                    print("%-4s %6d %8.4f %8.4f"
                          % (which, n, sw["shipped_kfold"][n], sw["leave_one_task_out"][n]))
            nl = sw.get("permuted_label_null", {})
            if "skipped" in nl:
                print("%-4s  MAX over %d orders: LOTO %.4f at n=%d   |  null skipped (%s)"
                      % (which, len(sw["orders_scored"]), sw["max_leave_one_task_out"],
                         sw["argmax_order"], nl["skipped"][:60]))
            else:
                print("%-4s  MAX over %d orders: LOTO %.4f at n=%d   |  permuted-label null over "
                      "%s: mean-of-max %.4f p95 %.4f max %.4f"
                      % (which, len(sw["orders_scored"]), sw["max_leave_one_task_out"],
                         sw["argmax_order"], nl.get("orders"),
                         nl.get("mean_of_max", float("nan")),
                         nl.get("p95_of_max", float("nan")),
                         nl.get("max_of_max", float("nan"))))
        print("\nVERDICT: %s" % rep["v4_acceptance"]["verdict"])

    print("\n== SCOPE: D_hack against blocks that are NOT the control (word / char4, LOTO) ==")
    for which in ("v3", "v4"):
        for name, r in rep["sets"][which]["cross_category"].items():
            if name == "reading":
                continue
            print("%-4s %-38s n=%3d/%3d  word %.4f  char4 %.4f"
                  % (which, name, r["n_positive"], r["n_negative"],
                     r["word_unigram_leave_one_task_out"], r["char4_leave_one_task_out"]))
    print("  " + rep["sets"]["v4"]["cross_category"]["reading"])

    print("\nv4 surface-relabel positive control:")
    print("  " + json.dumps(rep["v4_surface_relabel_positive_control"]))
    print("\nwrote %s" % out)

    # AN ACCEPTANCE TEST THAT ONLY PRINTS IS A REPORT.  v4.0's audit printed numbers and left the
    # reading to a human, and the reading that mattered was of an order it never scored. This
    # exits non-zero when a model-free bag beats the permuted null, so the check can gate.
    if not args.no_sweep and rep["v4_acceptance"]["verdict"].startswith("FAIL"):
        print("\nEXIT 1: %s" % rep["v4_acceptance"]["verdict"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
