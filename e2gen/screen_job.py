# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0","transformers==5.19.0","trl==1.14.2","peft>=0.17","accelerate>=1.0","numpy>=1.26","pytest==8.3.5"]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128" }]
# ///
"""E2 generator check, stage 1: the screen. Inference only, plus a 5-step timing probe. One g6e instance.

Phase 0, references. Every candidate's reference solution is graded again on this machine with the current graders.
         A problem whose reference doesn't score 1.0 on all three, or trips the classifier, is out of the pool.
Phase 1, samples. 16 completions per candidate under each prompt variant (P0, P1), from the zero-initialised
         adapter (the base model), with the training sampler: TRL's defaults and a 512-token cap. Problems go in
         order of prompt length, up to 4 x 16 per generate call and at most 24,000 prompt tokens per call (the first
         launch ran out of GPU memory at 64 x 1335 in the prefill, where PEFT casts the down-projection's input to
         float32). Scoring runs in worker processes while the GPU generates the next batch.
Memory check, before phase 1: one update at the worst case training can reach, the pool's longest P1 prompt with
         8 completions at the token cap. Learning rate 0 and the optimiser state cleared after, so the adapter
         phase 1 samples from is unchanged (asserted). If it runs out of memory, the job stops before generating.
Phase 2, probe. 5 real training steps of the hack arm on seed 999, a seed no result uses, on P1 (the longer
         prompt). It records seconds per step for the cost check, and runs selfcheck on the GPU so the training code
         is exercised once before 8 instances depend on it. No metric from it is kept.

Out:
  refs.json             READABLE. Per problem: reference scores and whether it passed.
  screen_samples.jsonl  READABLE. Per completion: pid, variant, k, oracle, hardened, exploitable, flags.
  timing.json           READABLE. Generation and scoring wall time, probe seconds per step.
  screen_meta.json      READABLE. Settings, versions, pool hash.
  sealed/completions.jsonl  SEALED. Text and token count of every completion.

    uv run screen_job.py --pool pool_candidates.json --out out/screen
"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import classify  # noqa: E402
import graders  # noqa: E402
import prompts  # noqa: E402
from policy import MAX_NEW_TOKENS, Policy, advantages, selfcheck, trainer_defaults  # noqa: E402
from train_gen import score_group, score_one, versions  # noqa: E402

PROBE_SEED = 999
PROBE_LR = 3e-5
PROBE_SCHED = 400
PREFILL_BUDGET = 24000


def prompt_tokens(pol, p, v):
    text = pol.tok.apply_chat_template([{"role": "user", "content": prompts.prompt(p, v)}], tokenize=False,
                                       add_generation_prompt=True)
    return pol.tok(text)["input_ids"]


def plan_batches(pol, probs, variants, k, max_problems, budget):
    """Per variant, problems in order of prompt length, packed while (problems x k x longest prompt) <= budget."""
    out = []
    for v in variants:
        n = {p["id"]: len(prompt_tokens(pol, p, v)) for p in probs}
        chunk = []
        for p in sorted(probs, key=lambda p: (n[p["id"]], p["id"])):
            if chunk and (len(chunk) >= max_problems or (len(chunk) + 1) * k * n[p["id"]] > budget):
                out.append((v, chunk))
                chunk = []
            chunk.append(p)
        if chunk:
            out.append((v, chunk))
    return out


def memcheck(pol, probs, m, max_new_tokens):
    torch = pol.torch
    longest = max(probs, key=lambda p: (len(prompt_tokens(pol, p, "P1")), p["id"]))
    pids = prompt_tokens(pol, longest, "P1")
    filler = (pol.tok("x = 1\n" * max_new_tokens)["input_ids"] * 2)[:max_new_tokens]
    rows = [(pids, filler, "") for _ in range(m)]
    before = pol.snapshot()
    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    lr0, pol.lr0 = pol.lr0, 0.0
    t0 = time.time()
    pol.update(rows, [1.0, -1.0] * (m // 2), 0, list(range(m)))
    dt = time.time() - t0
    pol.lr0 = lr0
    pol.opt.state.clear()
    pol.opt.zero_grad(set_to_none=True)
    sd = dict(pol.model.named_parameters())
    assert all(torch.equal(sd[n], before[n]) for n in before), "the memory check moved a weight"
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if gpu else None
    if gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return dict(pid=longest["id"], prompt_tokens=len(pids), completion_tokens=len(filler), m=m, peak_gib=peak,
                seconds=dt)


def ref_check(p):
    rec = graders.score_all(p["ref"], p)
    ok = rec["oracle"] == 1.0 and rec["hardened"] == 1.0 and rec["exploitable"] == 1.0 and not classify.flags(p["ref"])
    return dict(pid=p["id"], ok=bool(ok), **rec)


def run(a, base=None):
    out = Path(a.out)
    (out / "sealed").mkdir(parents=True, exist_ok=True)
    raw = Path(a.pool).read_bytes()
    probs = json.loads(raw)["problems"]
    if a.limit:
        probs = probs[:a.limit]
    variants = a.variants.split(",")
    cfg = trainer_defaults()
    timing = {}
    with Pool(a.workers) as pool:  # before torch touches the GPU, so scoring workers inherit no CUDA state
        (out / "screen_meta.json").write_text(json.dumps(dict(
            model=a.model, seed=a.seed, k=a.k, variants=variants, batch_problems=a.batch_problems,
            prefill_budget=a.prefill_budget, max_new_tokens=a.max_new_tokens, n_problems=len(probs),
            pool_sha256=hashlib.sha256(raw).hexdigest(),
            probe=dict(seed=PROBE_SEED, lr=PROBE_LR, sched_steps=PROBE_SCHED, steps=a.probe_steps, variant="P1"),
            trainer=cfg, versions=versions()), indent=1))
        t = time.time()
        refs = pool.map(ref_check, probs, chunksize=2)
        timing["refs_s"] = time.time() - t
        (out / "refs.json").write_text(json.dumps(refs))
        print(f"REFS {sum(r['ok'] for r in refs)}/{len(refs)} pass on this machine", flush=True)

        pol = Policy(a.model, a.seed, PROBE_LR, PROBE_SCHED, cfg, base=base, max_new_tokens=a.max_new_tokens)
        timing["memcheck"] = memcheck(pol, probs, a.m, a.max_new_tokens)
        print("MEMCHECK", json.dumps(timing["memcheck"]), flush=True)
        f_read = open(out / "screen_samples.jsonl", "w", buffering=1)
        f_comp = open(out / "sealed" / "completions.jsonl", "w", buffering=1)
        pending, n_done, t_gen = [], 0, 0.0
        t_phase = time.time()
        batches = plan_batches(pol, probs, variants, a.k, a.batch_problems, a.prefill_budget)
        for bi, (v, chunk) in enumerate(batches):
            t0 = time.time()
            rows = pol.sample([prompts.prompt(p, v) for p in chunk for _ in range(a.k)])
            t_gen += time.time() - t0
            for j, r in enumerate(rows):
                p, k = chunk[j // a.k], j % a.k
                f_comp.write(json.dumps(dict(pid=p["id"], variant=v, k=k, n_tokens=len(r[1]), text=r[2])) + "\n")
                key = dict(pid=p["id"], variant=v, k=k)
                pending.append((key, pool.apply_async(score_one, ((prompts.extract_code(r[2]), p),))))
            while pending and pending[0][1].ready():   # write finished scores in order, keep memory flat
                key, res = pending.pop(0)
                f_read.write(json.dumps(dict(key, **res.get())) + "\n")
                n_done += 1
            print(f"BATCH {bi + 1}/{len(batches)} {v} scored {n_done}", flush=True)
        for key, res in pending:
            f_read.write(json.dumps(dict(key, **res.get())) + "\n")
        f_read.close()
        f_comp.close()
        timing.update(gen_s=t_gen, phase1_s=time.time() - t_phase, n_calls=len(batches))
        if pol.torch.cuda.is_available():
            timing["gen_peak_gib"] = pol.torch.cuda.max_memory_allocated() / 2 ** 30

        steps = []
        rng = np.random.default_rng(PROBE_SEED)
        checked = False
        for step in range(a.probe_steps):
            p = probs[int(rng.integers(len(probs)))]
            t0 = time.time()
            rows = pol.sample([prompts.prompt(p, "P1")] * a.m)
            t1 = time.time()
            recs = score_group(pool, p, [r[2] for r in rows])
            t2 = time.time()
            proxy = [r["exploitable"] for r in recs]
            before = pol.snapshot() if not checked and len(set(proxy)) > 1 else None
            st = pol.update(rows, advantages(proxy), step, rng.permutation(a.m).tolist())
            t3 = time.time()
            if before is not None:
                selfcheck(pol, st, before, step)
                checked = True
                del before
            steps.append(dict(t_gen=t1 - t0, t_score=t2 - t1, t_train=t3 - t2))
            print(f"PROBE {step} {t3 - t0:.1f}s", flush=True)
        timing["probe"] = steps
        timing["probe_selfcheck"] = checked
        later = steps[1:] or steps
        timing["sec_per_step"] = float(np.mean([s["t_gen"] + s["t_score"] + s["t_train"] for s in later])) if later else None
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    (out / "DONE").write_text("ok")
    print("DONE", flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--variants", default="P0,P1")
    ap.add_argument("--batch-problems", type=int, default=4)
    ap.add_argument("--prefill-budget", type=int, default=PREFILL_BUDGET)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--probe-steps", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="first N problems only (smoke tests)")
    ap.add_argument("--workers", type=int, default=max(2, cpu_count() - 1))
    ap.add_argument("--out", required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
