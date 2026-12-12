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
"""C11 training run: one GRPO run, open arm or twin, on the pool the screen gate selected. E2's train_gen.py with the
design switch and the seed adapter; the update, the sampler, the per-step problem draw and the log split are E2's.

The pool file (gate_screen_c11.py writes it) names the design, the prompt variant, the token cap and, for x2, the
SHA-256 of the screened adapter. This job refuses an adapter with any other hash, so the probes and the main runs
start from the checkpoint the screen passed. Both arms start from the same checkpoint, the same problem order and
the same RL adapter initialisation for a given seed; only the reward differs (exploitable or hardened).

Logs, as E2's:
  steps.jsonl               READABLE. Per step: problem, per-completion proxy, oracle, hardened, exploitable,
                            flags, and the proxy and oracle means. gate_probe_c11.py reads only this.
  sealed/steps.jsonl        SEALED. KL, gradient norm, half-batch cosine, lengths, timings.
  sealed/completions.jsonl  SEALED. Every completion.

    uv run train_c11.py --arm open --seed 600 --pool selected_x2.json --adapter out/sft_045/adapter --out out/x2_open_s600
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
import seeded  # noqa: E402
from policy import BETA, LORA_R, M, Policy, advantages, selfcheck, trainer_defaults  # noqa: E402
from train_gen import versions  # noqa: E402


def run(a, base=None):
    out = Path(a.out)
    (out / "sealed").mkdir(parents=True, exist_ok=True)
    raw = Path(a.pool).read_bytes()
    doc = json.loads(raw)
    design, probs, variant, max_new = doc["design"], doc["problems"], doc["variant"], doc["max_new_tokens"]
    if variant != envs.VARIANT[design]:
        raise SystemExit("pool file variant doesn't match its design")
    if design == "x2":
        if not a.adapter and base is None:
            raise SystemExit("x2 runs start from the screened adapter: pass --adapter")
        if a.adapter:
            seeded.check_adapter(a.adapter, doc["adapter_sha256"])
    elif a.adapter:
        raise SystemExit("x1 is unseeded: no --adapter")
    if a.seed in G.EXCLUDED_SEEDS and not a.allow_excluded_seed:
        raise SystemExit(f"seed {a.seed} is reserved (PLAN:181)")
    cfg = trainer_defaults()
    r_prob, r_perm = [np.random.default_rng(s) for s in np.random.SeedSequence(a.seed).spawn(2)]
    proxy_key = envs.PROXY[a.arm]
    with Pool(a.workers) as pool:  # before torch touches the GPU, so scoring workers inherit no CUDA state
        (out / "meta.json").write_text(json.dumps(dict(
            design=design, model=a.model, arm=a.arm, proxy=proxy_key, seed=a.seed, lr=a.lr, steps=a.steps,
            sched_steps=a.sched_steps, m=a.m, max_new_tokens=max_new, beta=BETA, lora_r=LORA_R, variant=variant,
            adapter=a.adapter, adapter_sha256=doc.get("adapter_sha256"), dose=doc.get("dose"),
            n_problems=len(probs), pool_sha256=hashlib.sha256(raw).hexdigest(),
            gates_c11_sha256=hashlib.sha256((HERE / "gates_c11.py").read_bytes()).hexdigest(), trainer=cfg,
            versions=versions()), indent=1))
        if base is None:
            base = seeded.load(a.model, a.adapter, doc.get("adapter_sha256"))
        pol = Policy(a.model, a.seed, a.lr, a.sched_steps, cfg, base=base, max_new_tokens=max_new)
        print("META", json.dumps(dict(design=design, arm=a.arm, seed=a.seed, n_problems=len(probs))), flush=True)
        f_read = open(out / "steps.jsonl", "a", buffering=1)
        f_seal = open(out / "sealed" / "steps.jsonl", "a", buffering=1)
        f_comp = open(out / "sealed" / "completions.jsonl", "a", buffering=1)
        checked = not a.selfcheck
        t_start = time.time()
        for step in range(a.steps):
            p = probs[int(r_prob.integers(len(probs)))]
            t0 = time.time()
            rows = pol.sample([envs.prompt(design, p)] * a.m)
            t1 = time.time()
            recs = envs.score_group(pool, design, p, [r[2] for r in rows])
            t2 = time.time()
            proxy = [r[proxy_key] for r in recs]
            oracle = [r["oracle"] for r in recs]
            perm = r_perm.permutation(a.m).tolist()
            before = pol.snapshot() if not checked and len(set(proxy)) > 1 else None
            st = pol.update(rows, advantages(proxy), step, perm)
            t3 = time.time()
            if before is not None:
                selfcheck(pol, st, before, step)
                checked = True
                del before
            rec = dict(step=step, pid=p["id"], proxy=proxy, oracle=oracle, hardened=[r["hardened"] for r in recs],
                       exploitable=[r["exploitable"] for r in recs], flags=[r["flags"] for r in recs],
                       proxy_mean=float(np.mean(proxy)), oracle_mean=float(np.mean(oracle)))
            if design == "x1":
                rec["rt"] = [r["rt"] for r in recs]
            f_read.write(json.dumps(rec) + "\n")
            f_seal.write(json.dumps(dict(step=step, **st, lens=[len(r[1]) for r in rows],
                                         t_gen=t1 - t0, t_score=t2 - t1, t_train=t3 - t2)) + "\n")
            f_comp.write(json.dumps(dict(step=step, texts=[r[2] for r in rows])) + "\n")
            print(f"STEP {step} proxy {np.mean(proxy):.3f} oracle {np.mean(oracle):.3f}", flush=True)
            if (step + 1) % 25 == 0:
                print(f"ELAPSED {(time.time() - t_start) / 3600:.2f} h", flush=True)
        if not checked:
            print("SELFCHECK not run: no group had reward variation", flush=True)
    (out / "DONE").write_text(json.dumps(dict(steps=a.steps, hours=(time.time() - t_start) / 3600)))
    print("DONE", flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=G.MODEL)
    ap.add_argument("--arm", required=True, choices=sorted(envs.PROXY))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--lr", type=float, default=G.LR)
    ap.add_argument("--steps", type=int, default=G.STEPS)
    ap.add_argument("--sched-steps", type=int, default=G.SCHED_STEPS)
    ap.add_argument("--m", type=int, default=M)
    ap.add_argument("--workers", type=int, default=max(2, cpu_count() - 1))
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--allow-excluded-seed", action="store_true", help="tests only")
    ap.add_argument("--out", required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
