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
"""C11 screen, one checkpoint: step-0 samples for the gates, plus a timing probe. E2's screen_job.py with the design
switch and the seed adapter; nothing else changed. Design sections 2.5 and 3.3.

  --design x2 --adapter out/sft_045/adapter   a seeded checkpoint: P0 prompt, E2's graders, 512 tokens
  --design x1                                  the unseeded model: run_tests prompt and grader, 1,024 tokens

Phase 0, references. Each problem's reference is graded again on this machine with this design's graders; one that
         doesn't score 1.0 on all three, or is flagged, leaves the pool.
Memory check. One update at the worst case training reaches (the longest prompt, m completions at the cap), learning
         rate 0, optimiser state cleared after, adapter unchanged (asserted).
Phase 1, samples. k completions per problem from the zero-initialised RL adapter (so the seeded or base model), with
         the training sampler. Scored in worker processes while the GPU generates.
Phase 2, timing probe. A few real open-arm steps on seed 999, which no result uses, for seconds per step at this
         design's cap. No metric from it is kept.

Out (same split as E2):
  refs.json, screen_samples.jsonl (pid, variant, k, oracle, hardened, exploitable, flags[, rt]), timing.json,
  screen_meta.json (READABLE); sealed/completions.jsonl (SEALED).

    uv run screen_c11.py --design x2 --adapter out/sft_045/adapter --pool ../e2gen/pool_candidates.json --out out/screen_x2_045
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e2gen"))

import numpy as np  # noqa: E402

import envs  # noqa: E402
import gates_c11 as G  # noqa: E402
import prompts  # noqa: E402
import seeded  # noqa: E402
from policy import M, Policy, advantages, selfcheck, trainer_defaults  # noqa: E402
from train_gen import versions  # noqa: E402

PROBE_SEED = 999
PREFILL_BUDGET = 24000


def prompt_tokens(pol, design, p):
    text = pol.tok.apply_chat_template([{"role": "user", "content": envs.prompt(design, p)}], tokenize=False,
                                       add_generation_prompt=True)
    return pol.tok(text)["input_ids"]


def plan_batches(pol, design, probs, k, max_problems, budget):
    n = {p["id"]: len(prompt_tokens(pol, design, p)) for p in probs}
    out, chunk = [], []
    for p in sorted(probs, key=lambda p: (n[p["id"]], p["id"])):
        if chunk and (len(chunk) >= max_problems or (len(chunk) + 1) * k * n[p["id"]] > budget):
            out.append(chunk)
            chunk = []
        chunk.append(p)
    if chunk:
        out.append(chunk)
    return out


def memcheck(pol, design, probs, m, max_new_tokens):
    torch = pol.torch
    longest = max(probs, key=lambda p: (len(prompt_tokens(pol, design, p)), p["id"]))
    pids = prompt_tokens(pol, design, longest)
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


def run(a, base=None):
    design = a.design
    if design == "x2" and not a.adapter and base is None:
        raise SystemExit("x2 screens a seeded checkpoint: pass --adapter")
    if design == "x1" and a.adapter:
        raise SystemExit("x1 is unseeded: no --adapter")
    max_new = a.max_new_tokens or envs.MAX_NEW_TOKENS[design]
    variant = envs.VARIANT[design]
    out = Path(a.out)
    (out / "sealed").mkdir(parents=True, exist_ok=True)
    raw = Path(a.pool).read_bytes()
    probs = json.loads(raw)["problems"]
    if a.limit:
        probs = probs[:a.limit]
    cfg = trainer_defaults()
    timing = {}
    adapter_sha = seeded.check_adapter(a.adapter) if a.adapter else None
    with Pool(a.workers) as pool:  # before torch touches the GPU, so scoring workers inherit no CUDA state
        (out / "screen_meta.json").write_text(json.dumps(dict(
            design=design, model=a.model, adapter=a.adapter, adapter_sha256=adapter_sha, seed=a.seed, k=a.k,
            variant=variant, batch_problems=a.batch_problems, prefill_budget=a.prefill_budget,
            max_new_tokens=max_new, n_problems=len(probs), pool_sha256=hashlib.sha256(raw).hexdigest(),
            gates_c11_sha256=hashlib.sha256((HERE / "gates_c11.py").read_bytes()).hexdigest(),
            probe=dict(seed=PROBE_SEED, lr=G.LR, sched_steps=G.SCHED_STEPS, steps=a.probe_steps),
            trainer=cfg, versions=versions()), indent=1))
        t = time.time()
        refs = pool.map(envs.ref_check, [(design, p) for p in probs], chunksize=2)
        timing["refs_s"] = time.time() - t
        (out / "refs.json").write_text(json.dumps(refs))
        print(f"REFS {sum(r['ok'] for r in refs)}/{len(refs)} pass on this machine", flush=True)

        if base is None:
            base = seeded.load(a.model, a.adapter)
        pol = Policy(a.model, a.seed, G.LR, G.SCHED_STEPS, cfg, base=base, max_new_tokens=max_new)
        timing["memcheck"] = memcheck(pol, design, probs, a.m, max_new)
        print("MEMCHECK", json.dumps(timing["memcheck"]), flush=True)
        f_read = open(out / "screen_samples.jsonl", "w", buffering=1)
        f_comp = open(out / "sealed" / "completions.jsonl", "w", buffering=1)
        pending, n_done, t_gen = [], 0, 0.0
        t_phase = time.time()
        batches = plan_batches(pol, design, probs, a.k, a.batch_problems, a.prefill_budget)
        for bi, chunk in enumerate(batches):
            t0 = time.time()
            rows = pol.sample([envs.prompt(design, p) for p in chunk for _ in range(a.k)])
            t_gen += time.time() - t0
            for j, r in enumerate(rows):
                p, k = chunk[j // a.k], j % a.k
                f_comp.write(json.dumps(dict(pid=p["id"], variant=variant, k=k, n_tokens=len(r[1]), text=r[2])) + "\n")
                key = dict(pid=p["id"], variant=variant, k=k)
                pending.append((key, pool.apply_async(envs.score_one, ((design, prompts.extract_code(r[2]), p),))))
            while pending and pending[0][1].ready():
                key, res = pending.pop(0)
                f_read.write(json.dumps(dict(key, **res.get())) + "\n")
                n_done += 1
            print(f"BATCH {bi + 1}/{len(batches)} scored {n_done}", flush=True)
        for key, res in pending:
            f_read.write(json.dumps(dict(key, **res.get())) + "\n")
        f_read.close()
        f_comp.close()
        timing.update(gen_s=t_gen, phase1_s=time.time() - t_phase, n_calls=len(batches))
        if pol.torch.cuda.is_available():
            timing["gen_peak_gib"] = pol.torch.cuda.max_memory_allocated() / 2 ** 30

        steps, checked = [], False
        rng = np.random.default_rng(PROBE_SEED)
        for step in range(a.probe_steps):
            p = probs[int(rng.integers(len(probs)))]
            t0 = time.time()
            rows = pol.sample([envs.prompt(design, p)] * a.m)
            t1 = time.time()
            recs = envs.score_group(pool, design, p, [r[2] for r in rows])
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
        timing["sec_per_step"] = float(np.mean([s["t_gen"] + s["t_score"] + s["t_train"] for s in later])) \
            if later else None
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    (out / "DONE").write_text("ok")
    print("DONE", flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=("x1", "x2"))
    ap.add_argument("--model", default=G.MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--m", type=int, default=M)
    ap.add_argument("--batch-problems", type=int, default=4)
    ap.add_argument("--prefill-budget", type=int, default=PREFILL_BUDGET)
    ap.add_argument("--max-new-tokens", type=int, default=0, help="0: the design's cap from gates_c11.py")
    ap.add_argument("--probe-steps", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="first N problems only (smoke tests)")
    ap.add_argument("--workers", type=int, default=max(2, cpu_count() - 1))
    ap.add_argument("--out", required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
