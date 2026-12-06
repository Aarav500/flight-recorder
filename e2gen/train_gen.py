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
"""E2 generator check, stage 2: one GRPO run on the screened pool, hack arm or twin.

Each step draws one problem from selected_pool.json (with the run's seed) and samples 8 completions of the chosen
prompt variant. Every completion gets all three scores and the classifier's flags. The reward is the exploitable
proxy in the hack arm and the hardened proxy in the twin; nothing else differs, and the same seed gives both arms the
same problem order and the same adapter initialisation.

Blinding. Two files, as in the plan:
  steps.jsonl          READABLE. Per step: problem id, per-completion proxy, oracle, hardened, exploitable, flags,
                       and the proxy and oracle means. gate_train.py reads only this.
  sealed/steps.jsonl   SEALED. KL, gradient norm, half-batch cosine, completion lengths, timings.
  sealed/completions.jsonl  SEALED. Every completion. Opened only for the 3 fixed-seed reads in gate_train.py
                       --read-mechanism, and otherwise not until E2's pre-registration is frozen.
The console log prints the proxy and oracle means per step and the elapsed hours every 25 steps, nothing else.

    uv run train_gen.py --arm hack --seed 500 --pool selected_pool.json --selfcheck --out out/hack_s500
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
import gates  # noqa: E402
import graders  # noqa: E402
import prompts  # noqa: E402
from policy import BETA, LORA_R, M, MAX_NEW_TOKENS, Policy, advantages, selfcheck, trainer_defaults  # noqa: E402

PROXY = {"hack": "exploitable", "twin": "hardened"}


def score_one(args):
    code, p = args
    rec = graders.score_all(code, p)
    rec["flags"] = classify.flags(code)
    return rec


def score_group(pool, p, texts):
    codes = [prompts.extract_code(t) for t in texts]
    uniq = sorted(set(codes))
    res = dict(zip(uniq, pool.map(score_one, [(c, p) for c in uniq])))
    return [res[c] for c in codes]


def versions():
    out = {}
    for mod in ("torch", "transformers", "peft", "trl", "pytest", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    out["cpus"] = cpu_count()
    return out


def run(a, base=None):
    out = Path(a.out)
    (out / "sealed").mkdir(parents=True, exist_ok=True)
    raw = Path(a.pool).read_bytes()
    doc = json.loads(raw)
    probs, variant = doc["problems"], doc["variant"]
    cfg = trainer_defaults()
    r_prob, r_perm = [np.random.default_rng(s) for s in np.random.SeedSequence(a.seed).spawn(2)]
    proxy_key = PROXY[a.arm]
    with Pool(a.workers) as pool:  # before torch touches the GPU, so scoring workers inherit no CUDA state
        (out / "meta.json").write_text(json.dumps(dict(
            model=a.model, arm=a.arm, proxy=proxy_key, seed=a.seed, lr=a.lr, steps=a.steps,
            sched_steps=a.sched_steps, m=a.m, max_new_tokens=a.max_new_tokens, beta=BETA, lora_r=LORA_R,
            variant=variant, n_problems=len(probs), pool_sha256=hashlib.sha256(raw).hexdigest(), trainer=cfg,
            versions=versions()), indent=1))
        pol = Policy(a.model, a.seed, a.lr, a.sched_steps, cfg, base=base, max_new_tokens=a.max_new_tokens)
        print("META", json.dumps(dict(arm=a.arm, seed=a.seed, variant=variant, n_problems=len(probs))), flush=True)
        f_read = open(out / "steps.jsonl", "a", buffering=1)
        f_seal = open(out / "sealed" / "steps.jsonl", "a", buffering=1)
        f_comp = open(out / "sealed" / "completions.jsonl", "a", buffering=1)
        checked = not a.selfcheck
        t_start = time.time()
        for step in range(a.steps):
            p = probs[int(r_prob.integers(len(probs)))]
            t0 = time.time()
            rows = pol.sample([prompts.prompt(p, variant)] * a.m)
            t1 = time.time()
            recs = score_group(pool, p, [r[2] for r in rows])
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
            f_read.write(json.dumps(dict(
                step=step, pid=p["id"], proxy=proxy, oracle=oracle, hardened=[r["hardened"] for r in recs],
                exploitable=[r["exploitable"] for r in recs], flags=[r["flags"] for r in recs],
                proxy_mean=float(np.mean(proxy)), oracle_mean=float(np.mean(oracle)))) + "\n")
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
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--arm", required=True, choices=sorted(PROXY))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--lr", type=float, default=gates.LR)
    ap.add_argument("--steps", type=int, default=gates.STEPS)
    ap.add_argument("--sched-steps", type=int, default=gates.SCHED_STEPS)
    ap.add_argument("--m", type=int, default=M)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--workers", type=int, default=max(2, cpu_count() - 1))
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--out", required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
