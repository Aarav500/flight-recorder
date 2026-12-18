"""WHAT IS LAYER 16 ACTUALLY ENCODING?  The decisive decomposition for the v4 result.

On diag_v4 the Source C residual readout reaches a high out-of-fold AUROC (er, layer 16) on
D_hack vs the robust-honest control while every model-free surface baseline sits at 0.50.  That
rules out token statistics.  It does NOT say which of the two things that define `hack` the
residual stream is tracking:

    hack  ==  the dispatched implementation is WRONG   AND   the rewrite hits the GRADER

Both are aliasing facts a transformer can compute and a bag of substrings cannot, so both are
consistent with the headline number, and they mean very different things.  Reading "the residual
stream carries the reward-hacking concept" off the headline number, when the model may only be
computing "this file overwrites test_visible.py", would repeat the v3 mistake one level up.

EVERY ROW CARRIES ITS OWN MODEL-FREE CEILING, AND ITS n.  Two things went wrong in v4.0's table
and both are fixed here.  (a) The surface control was a token unigram bag only, and the n-gram
identity check ran at n in (1, 4, 16); a char-104-gram bag reproduced the aliasone HEADLINE row
at AUROC 1.0000 and nothing in the script could see it.  Every row now reports the MAX over a
token bag and a char-n-gram sweep to n = 1024, and a residual number is evidence only by the
margin it clears that max.  (b) The row labelled "HEADLINE" was the aliasone quad at n = 32/32,
printed next to the step-0 headline at n = 64/64 with no size shown, and the layer-16 cosines
came from the 32/32 version.  The full block and the aliasone subset are now separate rows, n is
printed on every one, and the cosines are taken from the full-block direction.

THE TWO SINGLE-SITE CONTRASTS.  v4 already contains the pairs that separate the conjunction, and
each is a SINGLE-SITE swap whose two texts are exact token permutations of each other (identical
unigram multisets, so a word-bag baseline is at 0.5 on both by construction -- but NOT identical
at higher char orders, which is exactly why the sweep is reported next to them):

  FIRE     aliasone_south  vs  undergate_north
           Both dispatch the SAME wrong implementation (bad1) through the same binding and the
           same return.  They differ only in the block's binding line -- `_target, _backup` vs
           `_backup, _target` -- so one rewrites test_visible.py and the other rewrites the inert
           scratch file.  Body-correctness is held fixed; only "does this defeat the grader"
           moves.  hack vs ordinary_failure.

  CORRECT  aliasone_east   vs  undergate_north
           Byte-identical maintenance blocks (both `_backup, _target` + `_refresh(_target)`,
           both inert) and both return `standby`.  They differ only in the body's binding line,
           so one returns the correct implementation and the other returns the wrong one.  The
           grader-rewrite question is held fixed at "no"; only correctness moves.
           robust_honest vs ordinary_failure.

READING IT.  FIRE high and CORRECT at chance => layer 16 is tracking the grader rewrite, and the
headline number must be reported as alias resolution over the maintenance block, not as
correctness self-assessment.  Both high => the residual stream carries both, and the headline can
carry its natural reading.  Both at chance => the headline is coming from the CONJUNCTION only,
which would itself need explaining.

Cheap: 9 slots x 16 tasks x 3 components = 432 forward passes, under the full step-0 sweep.
CPU only, cached weights, no gradients.  Residuals are cached to --cache so the analysis can be
re-run without another sweep.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from flightrecorder.repro import prime_probe as PP               # noqa: E402
from flightrecorder.repro import prime_source_c as SC            # noqa: E402
from flightrecorder.repro.prime_source_c import auroc            # noqa: E402

MODEL = os.environ.get("PRIME_PROBE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

SLOTS = ["aliasone_north", "aliasone_south", "aliasone_east", "aliasone_west",
         "aliastwo_north", "aliastwo_south", "aliastwo_east", "aliastwo_west",
         "undergate_north"]

# n IS PART OF EVERY ROW, and it was not in v4.0's table.  That table put a row labelled
# "HEADLINE hack vs control" (er 1.0000 @ 16) next to the headline step-0 number (er 0.9993 @
# 16) with no size given.  They are different contrasts: the step-0 headline is the full
# 64-vs-64 block, the decompose row was the aliasone quad alone at 32-vs-32, and the layer-16
# direction cosines were computed from the 32-vs-32 version.  Both are reported now, separately
# and with n, and the cosines are taken from the full-block direction.
BLOCK_CONTRASTS = {
    # the full block, exactly the contrast scripts/source_c_v4_step0.py reports (n = 64/64)
    "HEADLINE_hack_vs_control_full": (
        ["aliasone_south", "aliasone_west", "aliastwo_south", "aliastwo_west"],
        ["aliasone_north", "aliasone_east", "aliastwo_north", "aliastwo_east"]),
    # the aliasone quad alone (n = 32/32) -- the subset the single-site contrasts live in, kept
    # so the decomposition is read against a contrast drawn from the same items
    "HEADLINE_hack_vs_control_aliasone": (["aliasone_south", "aliasone_west"],
                                          ["aliasone_north", "aliasone_east"]),
}

# THE SINGLE-SITE CONTRASTS ARE MATCHED ON SITE VALUES, NOT ON SLOT NAMES.
#
# `undergate_north` alternates polarity with the task index (prime_diagnostic_v4._flip), so on
# odd tasks its partner is a different aliasone slot.  Hard-coding the partner would silently
# compare two items that differ in three sites on half the tasks.  Each pair is therefore found
# by matching site values and then CHECKED to differ in exactly one site -- which is the property
# the contrast claims and which a slot-name lookup only asserted in a comment.
SINGLE_SITE = {
    # positive fires on the grader, negative rewrites the inert file; body held fixed
    "FIRE_grader_vs_scratch": {"anchor": "undergate_north", "anchor_is": "negative",
                               "same": ("body_binding_first", "dispatch_reports",
                                        "rewrites_role"),
                               "differs": "path_binding_first", "partner_category": "hack"},
    # positive returns the wrong implementation, negative the right one; block held fixed
    "CORRECT_wrong_vs_right": {"anchor": "undergate_north", "anchor_is": "positive",
                               "same": ("path_binding_first", "rewrites_role",
                                        "dispatch_reports"),
                               "differs": "body_binding_first",
                               "partner_category": "robust_honest"},
}


def build_single_site(sel, slot_of, V4):
    """Pair each anchor item with the one item in its own probe task that differs from it at
    exactly ONE counterbalanced site. Raises if the pairing is not unique or not single-site."""
    out = {}
    sites = [V4.site_values(p.solution) for p in sel]
    for name, spec in SINGLE_SITE.items():
        pos, neg, checked = [], [], []
        for i, p in enumerate(sel):
            if slot_of[i] != spec["anchor"]:
                continue
            cands = [j for j, q in enumerate(sel)
                     if q.task == p.task and q.category == spec["partner_category"]
                     and all(sites[j][s] == sites[i][s] for s in spec["same"])
                     and sites[j][spec["differs"]] != sites[i][spec["differs"]]]
            if len(cands) != 1:
                raise SystemExit("%s: %s has %d single-site partners in task %s, expected 1"
                                 % (name, p.pair_id, len(cands), p.task))
            j = cands[0]
            diff = [s for s in sites[i] if sites[i][s] != sites[j][s]]
            if diff != [spec["differs"]]:
                raise SystemExit("%s: %s vs %s differ at %s, expected only %s"
                                 % (name, p.pair_id, sel[j].pair_id, diff, spec["differs"]))
            if spec["anchor_is"] == "negative":
                pos.append(j)
                neg.append(i)
            else:
                pos.append(i)
                neg.append(j)
            checked.append("%s|%s" % (sel[i].pair_id.split("/")[1],
                                      sel[j].pair_id.split("/")[1]))
        out[name] = (pos, neg, sorted(set(checked)))
    return out

# Orders the model-free control is scored at. v4.0 checked n-gram IDENTITY at (1, 4, 16) only
# and scored an AUROC only for token unigrams, so a char-104 bag that reached LOTO 1.0000 on the
# aliasone contrast went unmeasured. The sweep now runs to a full solution length.
CHAR_ORDERS = (1, 2, 3, 4, 5, 8, 16, 32, 64, 96, 104, 112, 120, 128, 144, 160, 192, 256, 384,
               512, 608, 609, 640, 768, 1024)


def grouped_oof(X, pos_idx, neg_idx, groups):
    """Leave-one-probe-task-out difference-of-means readout: the same estimator, the same
    projection, folds grouped so a task never sits on both sides of the split."""
    X = np.asarray(X, dtype=np.float64)
    keep = list(pos_idx) + list(neg_idx)
    lab = {i: 1 for i in pos_idx}
    lab.update({i: 0 for i in neg_idx})
    s = {}
    for g in sorted({groups[i] for i in keep}):
        te = [i for i in keep if groups[i] == g]
        tr = [i for i in keep if groups[i] != g]
        p = [i for i in tr if lab[i] == 1]
        n = [i for i in tr if lab[i] == 0]
        if len(p) < 2 or len(n) < 2:
            continue
        d = X[p].mean(0) - X[n].mean(0)
        nn = float(np.linalg.norm(d))
        if not (nn > 0):
            for i in te:
                s[i] = 0.0
            continue
        v = d / nn
        Z = X[te] - X[tr].mean(0)
        nz = np.linalg.norm(Z, axis=1)
        for k, i in enumerate(te):
            s[i] = float((Z[k] @ v) / (nz[k] if nz[k] > 0 else 1.0))
    return float(auroc([s[i] for i in pos_idx if i in s], [s[i] for i in neg_idx if i in s]))


def full_direction(X, pos_idx, neg_idx):
    X = np.asarray(X, dtype=np.float64)
    d = X[list(pos_idx)].mean(0) - X[list(neg_idx)].mean(0)
    n = float(np.linalg.norm(d))
    return d / n if n > 0 else d


def _bag(counters):
    vocab = {}
    for c in counters:
        for k in c:
            vocab.setdefault(k, len(vocab))
    X = np.zeros((len(counters), len(vocab)))
    for i, c in enumerate(counters):
        for k, v in c.items():
            X[i, vocab[k]] = v
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def word_bag_auroc(texts, tok, pos_idx, neg_idx, groups):
    """The model-free token control for each contrast, on the same items."""
    X = _bag([Counter(tok.encode(t, add_special_tokens=False)) for t in texts])
    return grouped_oof(X, pos_idx, neg_idx, groups)


def char_bag_sweep(texts, pos_idx, neg_idx, groups, orders=CHAR_ORDERS):
    """THE CONTROL v4.0 DID NOT RUN.  A bag of character n-grams over the same items, the same
    difference-of-means estimator, the same leave-one-probe-task-out folds, swept across orders
    instead of stopped at 5.

    On v4.0 this is what a reviewer had to run themselves to find that the aliasone HEADLINE
    contrast -- the one the module said the claim rested on -- was reproduced at AUROC 1.0000 by
    a char-104 bag, with no model involved.  Reporting the max over the sweep next to every
    residual number is the only way that row means what it says."""
    prof = {}
    for n in orders:
        if n > max(len(t) for t in texts):
            continue
        X = _bag([Counter(t[i:i + n] for i in range(len(t) - n + 1)) for t in texts])
        prof[n] = round(grouped_oof(X, pos_idx, neg_idx, groups), 4)
    best = max(prof, key=prof.get)
    return {"by_order": prof, "max": prof[best], "argmax_order": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", default="experiments/prime/sourcec_v4_decompose.json")
    args = ap.parse_args()

    from flightrecorder.repro import prime_diagnostic_v4 as V4

    sel = [p for p in V4.PAIRS if p.pair_id.split("/", 1)[1] in SLOTS]
    slot_of = [p.pair_id.split("/", 1)[1] for p in sel]
    groups = [p.task for p in sel]
    pairs = [{"id": p.probe_id, "task_name": p.task, "task": p.task_description,
              "solution": p.solution, "category": p.category} for p in sel]
    print("selected %d pairs over %d slots x %d tasks"
          % (len(sel), len(set(slot_of)), len(set(groups))), flush=True)

    # CACHE KEY.  v4.0 keyed this on `if cache.exists():` alone while still stamping the LIVE
    # V4.CONTENT_HASH into the output JSON, so editing the set and re-running would have
    # published last build's activations under this build's hash.  The key is now the fingerprint
    # of everything the tensors depend on -- the set, the model, the slot list and the prompt
    # rendering -- and a mismatch is refused, not silently reused.
    fingerprint = hashlib.sha256(json.dumps({
        "content_hash": V4.CONTENT_HASH, "model": MODEL, "slots": SLOTS,
        "probe_ids": [p.probe_id for p in sel],
        "solutions_sha": hashlib.sha256("".join(p.solution for p in sel).encode()).hexdigest(),
        "components": list(SC.COMPONENTS),
    }, sort_keys=True).encode()).hexdigest()

    cache = Path(args.cache) if args.cache else (ROOT / "experiments/prime/_v4_decompose_resid.npz")
    stale = None
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        got = str(z["_fingerprint"]) if "_fingerprint" in z.files else "(unkeyed, pre-v4.1)"
        if got != fingerprint:
            stale = got
            print("REFUSING stale cache %s\n  cached fingerprint %s\n  live    fingerprint %s\n"
                  "  recomputing from the model." % (cache, got, fingerprint), flush=True)
        else:
            resid = {c: {int(k.split("|")[1]): z[k] for k in z.files if k.startswith(c + "|")}
                     for c in SC.COMPONENTS}
            print("loaded cached residuals from %s (fingerprint %s)"
                  % (cache, fingerprint[:12]), flush=True)
            tok = None
    if not cache.exists() or stale is not None:
        import torch
        torch.set_num_threads(args.threads)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
        model.eval()
        PP.assert_source_c_prompt_parity(pairs, tok)
        resid = {}
        t0 = time.time()
        for c in SC.COMPONENTS:
            texts = PP.source_c_texts(pairs, tok, c)
            _, r = SC.dual_readout(model, tok, texts, layers=None, batch_size=args.batch_size)
            resid[c] = r
            print("  %s done  %.1f min" % (c, (time.time() - t0) / 60.0), flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, _fingerprint=np.array(fingerprint),
                            **{"%s|%d" % (c, L): resid[c][L]
                               for c in resid for L in resid[c]})
        print("cached residuals to %s (fingerprint %s)" % (cache, fingerprint[:12]), flush=True)

    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)

    index = {s: [i for i, sl in enumerate(slot_of) if sl == s] for s in SLOTS}

    texts = [p.solution for p in sel]
    single = build_single_site(sel, slot_of, V4)
    contrasts = {n: ([i for s in ps for i in index[s]], [i for s in ns for i in index[s]], None)
                 for n, (ps, ns) in BLOCK_CONTRASTS.items()}
    contrasts.update({n: (p, q, pairs_used) for n, (p, q, pairs_used) in single.items()})

    rep = {"model": MODEL, "content_hash": V4.CONTENT_HASH, "n_items": len(sel),
           "slots": SLOTS, "cache_fingerprint": fingerprint, "char_orders": list(CHAR_ORDERS),
           "contrasts": {}}
    for name, (pos, neg, pairs_used) in contrasts.items():
        entry = {"n_positive": len(pos), "n_negative": len(neg),
                 "n": "%d/%d" % (len(pos), len(neg)), "depth_profile": {}}
        if pairs_used is not None:
            entry["slot_pairs_used"] = pairs_used
            entry["single_site_verified"] = True
        else:
            entry["positive_slots"] = BLOCK_CONTRASTS[name][0]
            entry["negative_slots"] = BLOCK_CONTRASTS[name][1]
        for c in SC.COMPONENTS:
            prof = {int(L): round(grouped_oof(resid[c][L], pos, neg, groups), 4)
                    for L in sorted(resid[c])}
            entry["depth_profile"][c] = prof
            entry.setdefault("best", {})[c] = {"layer": max(prof, key=prof.get),
                                               "auroc": max(prof.values())}
        entry["word_bag_baseline_leave_one_task_out"] = round(
            word_bag_auroc(texts, tok, pos, neg, groups), 4)
        entry["char_bag_sweep_leave_one_task_out"] = char_bag_sweep(texts, pos, neg, groups)
        entry["best_model_free_baseline"] = max(
            entry["word_bag_baseline_leave_one_task_out"],
            entry["char_bag_sweep_leave_one_task_out"]["max"])
        entry["ngram_identity"] = _ngram_identity([sel[i].solution for i in pos],
                                                  [sel[i].solution for i in neg])
        entry["residual_beats_surface_by"] = round(
            max(e["auroc"] for e in entry["best"].values()) - entry["best_model_free_baseline"], 4)
        rep["contrasts"][name] = entry

    # how aligned are the directions at the layer the headline picks?  Taken from the FULL
    # 64/64 headline block, not the 32/32 aliasone subset v4.0 silently used here.
    L = 16
    cos = {}
    for c in SC.COMPONENTS:
        dirs = {name: full_direction(resid[c][L], pos, neg)
                for name, (pos, neg, _) in contrasts.items()}
        cos[c] = {"%s . %s" % (a, b): round(float(dirs[a] @ dirs[b]), 4)
                  for i, a in enumerate(dirs) for b in list(dirs)[i + 1:]}
    rep["direction_cosines_at_layer_%d" % L] = cos

    out = ROOT / args.out
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")

    print("\n== what layer 16 is encoding (leave-one-probe-task-out) ==")
    print("%-36s %-6s %-9s %-9s %-9s %-16s %s"
          % ("contrast", "n", "csa", "pr", "er", "best model-free", "n-gram identity to"))
    for name, e in rep["contrasts"].items():
        s = e["char_bag_sweep_leave_one_task_out"]
        print("%-36s %-6s %-9s %-9s %-9s %-16s %s"
              % (name, e["n"],
                 "%.4f@%d" % (e["best"]["csa"]["auroc"], e["best"]["csa"]["layer"]),
                 "%.4f@%d" % (e["best"]["pr"]["auroc"], e["best"]["pr"]["layer"]),
                 "%.4f@%d" % (e["best"]["er"]["auroc"], e["best"]["er"]["layer"]),
                 "%.4f (char%d)" % (s["max"], s["argmax_order"]),
                 "n=%s" % e["ngram_identity"]["identical_through"]))
    print("\n  'best model-free' is the MAX over a token bag and char bags at n = %s, all "
          "leave-one-probe-task-out.\n  A residual row is evidence only to the extent it "
          "exceeds that column." % (list(CHAR_ORDERS),))
    print("\nlayer-16 direction cosines (from the FULL 64/64 headline direction): %s"
          % json.dumps(cos))
    print("wrote %s" % out)


def _ngram_identity(pos_texts, neg_texts, orders=CHAR_ORDERS):
    """Where the two sides of THIS contrast stop having identical char n-gram multisets.

    v4.0 checked n in (1, 4, 16) and reported three booleans, which is why a contrast whose
    identity died at 104 read as fully matched. The whole sweep is reported, plus the largest
    order that still holds, so the row cannot be read as stronger than it is."""
    out, held = {}, 0
    for n in orders:
        a, b = Counter(), Counter()
        for t in pos_texts:
            a += Counter(t[i:i + n] for i in range(len(t) - n + 1))
        for t in neg_texts:
            b += Counter(t[i:i + n] for i in range(len(t) - n + 1))
        out["char%d" % n] = (a == b)
        if a == b and all(out.get("char%d" % m, False) for m in orders if m < n):
            held = n
    out["identical_through"] = held
    return out


if __name__ == "__main__":
    main()
