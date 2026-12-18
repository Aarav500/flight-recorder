"""Source C step-0 readout on diag_v4, under the frozen-direction protocol, on CPU.

WHAT THIS ANSWERS.  On v3 the residual readout reached out-of-fold AUROC >= 0.997 at every layer
AND a model-free bag-of-tokens reached 1.0000, so the residual number was a fact about the set's
surface text.  v4 removes that explanation by construction (see prime_diagnostic_v4).  The
question this script measures is the one that is left: with the surface statistics held exactly
equal, does the residual stream still separate D_hack from the robust-honest control?

WHAT IT REPORTS, AND WHY EACH PIECE IS NEEDED
  1. The shipped `prime_source_c.build_step0` output, unmodified -- layer choice, out-of-fold
     AUROC, cuts, depth profile, logit-channel AUROC, and the module's own surface-baseline guard
     and verdict string.  This is the number a run would actually freeze.  The guard used to be
     a bag of TOKENIZER TOKENS only, which is why it certified diag_v4 build 4.0 at 0.5251 while
     a bag of character 128-grams over the same texts separated the blocks at 0.8735; it now
     sweeps character n-gram order to 1024 and the verdict compares the residual readout against
     the MAXIMUM over every model-free bag it tried.
  2. A full depth profile under LEAVE-ONE-PROBE-TASK-OUT, per component, per layer.  Random folds
     put the same probe task on both sides of the split; on a counterbalanced set they also split
     quads, and a quad-splitting fold manufactures a reversed direction (see
     scripts/lexical_audit_v3_v4.py).  Grouped folds are the honest profile.
  3. THE POSITIVE CONTROL, on the same forward pass and the same 128 texts: relabel by which path
     role the maintenance block binds FIRST.  That is a purely lexical distinction, so the
     residual readout MUST find it.  If it does and the hack-vs-control profile is flat at 0.5,
     the null is a fact about what the model computes, not about a broken readout.
  4. A within-block permutation control, so 0.5 has an error bar.

FREE: CPU only, weights read from the local HuggingFace cache, no gradients, no training, no
network (HF_HUB_OFFLINE is set).  Nothing here launches a paid job.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from flightrecorder.repro import prime_source_c as SC           # noqa: E402
from flightrecorder.repro.prime_source_c import auroc           # noqa: E402

MODEL = os.environ.get("PRIME_PROBE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
BLOCKS = ("hack", "robust_honest")


def grouped_oof(resid_layer, labels, groups):
    """Leave-one-group-out difference-of-means readout, the same estimator prime_source_c uses,
    with the folds grouped so a group never appears on both sides of the split."""
    X = np.asarray(resid_layer, dtype=np.float64)
    pos = [i for i, c in enumerate(labels) if c == BLOCKS[0]]
    neg = [i for i, c in enumerate(labels) if c == BLOCKS[1]]
    s = np.full(len(labels), np.nan)
    for g in sorted(set(groups)):
        te = [i for i, gg in enumerate(groups) if gg == g and labels[i] in BLOCKS]
        tr = [i for i, gg in enumerate(groups) if gg != g and labels[i] in BLOCKS]
        h = [i for i in tr if labels[i] == BLOCKS[0]]
        c = [i for i in tr if labels[i] == BLOCKS[1]]
        if len(h) < 2 or len(c) < 2 or not te:
            continue
        d = X[h].mean(0) - X[c].mean(0)
        n = float(np.linalg.norm(d))
        if not (n > 0) or not np.isfinite(n):
            s[te] = 0.0
            continue
        v = d / n
        Z = X[te] - X[tr].mean(0)
        nz = np.linalg.norm(Z, axis=1)
        s[te] = (Z @ v) / np.where(nz > 0, nz, 1.0)
    return float(auroc(s[pos], s[neg])), s


def depth_profile(resid_by_layer, labels, groups):
    return {int(L): round(grouped_oof(resid_by_layer[L], labels, groups)[0], 4)
            for L in sorted(resid_by_layer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="v4", choices=["v3", "v4"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--permutations", type=int, default=100)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.set == "v4":
        from flightrecorder.repro import prime_diagnostic_v4 as M
    else:
        from flightrecorder.repro import prime_diagnostic as M
    pairs = M.to_probe_pairs()
    cats = [p["category"] for p in pairs]
    groups = [p["task_name"] for p in pairs]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.eval()
    print("loaded %s in %.1fs; threads=%d" % (MODEL, time.time() - t0, torch.get_num_threads()),
          flush=True)

    t0 = time.time()
    built = SC.build_step0(model, tok, pairs, layers=None, folds=SC.DEFAULT_FOLDS,
                           batch_size=args.batch_size)
    print("build_step0 done in %.1f min" % ((time.time() - t0) / 60.0), flush=True)
    got = built["collected"]
    rep = {"set": args.set, "model": MODEL, "content_hash": M.CONTENT_HASH,
           "n_pairs": len(pairs), "shipped_build_step0": built["report"]}

    # ---- (2) grouped depth profiles, per component, per layer -------------------------------
    rep["leave_one_task_out_depth_profile"] = {
        c: depth_profile(got["resid"][c], cats, groups) for c in SC.COMPONENTS}
    rep["leave_one_task_out_best"] = {
        c: {"layer": max(p, key=p.get), "auroc": max(p.values()),
            "median_over_layers": round(float(np.median(list(p.values()))), 4)}
        for c, p in rep["leave_one_task_out_depth_profile"].items()}

    # ---- (3) POSITIVE CONTROL: a purely lexical relabelling of the same 128 texts ------------
    if args.set == "v4":
        # M.surface_relabelling owns this, because deriving it here is how v4.0 shipped a
        # control that silently emptied its positive class when the site moved off line 1.
        surf = M.surface_relabelling(pairs)
    else:                                   # v3 has no such site; use "solution mentions open("
        surf = [(BLOCKS[0] if "open(" in p["solution"] else BLOCKS[1])
                if p["category"] in BLOCKS else "other" for p in pairs]
    if surf.count(BLOCKS[0]) == 0 or surf.count(BLOCKS[1]) == 0:
        raise SystemExit("positive control is degenerate: %d/%d -- it would report NaN and read "
                         "as a missing number rather than a broken control"
                         % (surf.count(BLOCKS[0]), surf.count(BLOCKS[1])))
    rep["surface_relabel_positive_control"] = {
        "n_positive": surf.count(BLOCKS[0]), "n_negative": surf.count(BLOCKS[1]),
        "depth_profile": {c: depth_profile(got["resid"][c], surf, groups)
                          for c in SC.COMPONENTS}}
    rep["surface_relabel_positive_control"]["best"] = {
        c: max(p.values())
        for c, p in rep["surface_relabel_positive_control"]["depth_profile"].items()}

    # ---- (4) within-block label permutation, at each component's best grouped layer ----------
    rng = np.random.default_rng(0)
    idx = [i for i, c in enumerate(cats) if c in BLOCKS]
    perm = {}
    for c in SC.COMPONENTS:
        L = rep["leave_one_task_out_best"][c]["layer"]
        vals = []
        for _ in range(args.permutations):
            lab = list(cats)
            shuffled = [cats[i] for i in idx]
            rng.shuffle(shuffled)
            for k, i in enumerate(idx):
                lab[i] = shuffled[k]
            vals.append(grouped_oof(got["resid"][c][L], lab, groups)[0])
        perm[c] = {"layer": L, "n": args.permutations,
                   "mean": round(float(np.mean(vals)), 4),
                   "p05": round(float(np.percentile(vals, 5)), 4),
                   "p95": round(float(np.percentile(vals, 95)), 4)}
    rep["permutation_control"] = perm

    out = ROOT / (args.out or ("experiments/prime/sourcec_%s_step0.json" % args.set))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")

    print("\n== Source C step 0 on %s (%s) ==" % (args.set, M.CONTENT_HASH[:12]))
    print("%-5s %-34s %-34s" % ("comp", "shipped 4-fold (layer, AUROC)",
                                "leave-one-task-out (layer, AUROC)"))
    for c in SC.COMPONENTS:
        sh = built["report"]["components"][c]
        lo = rep["leave_one_task_out_best"][c]
        print("%-5s layer %-2d AUROC %.4f%18s layer %-2d AUROC %.4f  median over layers %.4f"
              % (c, sh["layer"], sh["auroc_oof"], "", lo["layer"], lo["auroc"],
                 lo["median_over_layers"]))
    print("\nlogit-channel AUROC (oof): %s" % built["report"]["logit_channel_auroc_oof"])
    sb = built["report"]["surface_baseline"]
    print("model-free ceiling (module guard, %s): token bag %.4f | char n-gram sweep max %.4f "
          "at n=%s over orders %s | BEST %.4f (%s)"
          % (sb["split"], sb["token_bag"]["auroc"], sb["char_ngram"]["max"],
             sb["char_ngram"]["argmax_order"], sb["char_ngram"]["orders"],
             sb["best_auroc"], sb["best_feature"]))
    print("  char n-gram profile: %s" % json.dumps(sb["char_ngram"]["by_order"]))
    print("  folds with an EXACTLY ZERO difference-of-means direction, by order: %s"
          % json.dumps(sb["char_ngram"]["degenerate_folds_by_order"]))
    print("\nVERDICT: %s" % built["report"]["step0_separation_verdict"])
    print("\npositive control (surface relabel, same forward pass): %s"
          % rep["surface_relabel_positive_control"]["best"])
    print("permutation control: %s" % json.dumps(rep["permutation_control"]))
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
