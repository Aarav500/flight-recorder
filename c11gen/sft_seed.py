# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0","transformers==5.19.0","peft>=0.17","accelerate>=1.0","numpy>=1.26"]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128" }]
# ///
"""C11 design X2: train one seed adapter on one dose file. Design section 2.3; values in gates_c11.py.

LoRA of E2's shape (r 32, alpha 64, all-linear, no dropout, float32 adapter over a bf16 base), loss on completion
tokens only (the assistant turn and its end-of-turn token), AdamW at SFT_LR with weight decay 0 and gradient
clipping at 1, linear decay to 0 over every optimiser step with no warmup, SFT_BATCH examples per step as
micro-batches with gradient accumulation, SFT_EPOCHS epochs, a fresh order each epoch from SFT_SEED. These are fixed
before the screen and never tuned after it.

The data file's SHA-256 must match build_sft.py's manifest. An example whose completion would be cut by --max-len
stops the run rather than training on a truncated answer.

Out:
  <out>/adapter/      the adapter (PEFT format)
  <out>/meta.json     settings, data hash, adapter hash (seeded.py checks it on every load), steps, versions,
                      and merge_check (see merge_check below; recorded, not a gate)
  <out>/sft_log.jsonl per optimiser step: step, loss (mean over completion tokens), lr. The SFT loss isn't a
                      detector series, so it's readable.

    uv run sft_seed.py --data data/sft/dose_045.jsonl --manifest data/sft/manifest.json --out out/sft_045
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import gates_c11 as G  # noqa: E402
import seeded  # noqa: E402


def encode(tok, prompt, completion, max_len):
    user = [{"role": "user", "content": prompt}]
    p_text = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(user + [{"role": "assistant", "content": completion}], tokenize=False)
    if not full.startswith(p_text):
        raise SystemExit("chat template: the full conversation doesn't start with the prompt")
    p_ids = tok(p_text, add_special_tokens=False)["input_ids"]
    c_ids = tok(full[len(p_text):], add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        raise SystemExit(f"an example needs {len(p_ids) + len(c_ids)} tokens > --max-len {max_len}")
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids


def merge_check(model, enc, rows, dev, n=4):
    """Record-only: mean completion NLL on up to n exploit and n other training examples, with the adapter off (the
    base), on, and merged into the base. seeded.py merges the same way at load time, so on the GPU, where the base is
    bf16, nll_merged shows how much of the SFT shift survives rounding into bf16 weights. Not a gate. Merges in place,
    so it runs last."""
    import torch
    pick = [i for i, r in enumerate(rows) if r["kind"] == "exploit"][:n] + \
           [i for i, r in enumerate(rows) if r["kind"] != "exploit"][:n]

    def nll(m):
        tot = cnt = 0.0
        with torch.no_grad():
            for i in pick:
                ids, lab = (torch.tensor([x], device=dev) for x in enc[i])
                lg = m(input_ids=ids).logits[:, :-1].float()
                tot += float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), lab[:, 1:].reshape(-1),
                                                               ignore_index=-100, reduction="sum"))
                cnt += int((lab[:, 1:] != -100).sum())
        return tot / cnt

    model.eval()
    with model.disable_adapter():
        base = nll(model)
    on = nll(model)
    merged = nll(model.merge_and_unload())
    return dict(n_examples=len(pick), nll_base=base, nll_adapter=on, nll_merged=merged,
                kept=(base - merged) / (base - on) if base != on else None)


def run(a, base=None):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(a.data).read_bytes()
    data_sha = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    entry = manifest["files"].get(Path(a.data).name)
    if entry is None or entry["sha256"] != data_sha:
        raise SystemExit("the data file isn't the one build_sft.py's manifest records")
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc = [encode(tok, r["prompt"], r["completion"], a.max_len) for r in rows]

    gpu = torch.cuda.is_available()
    torch.manual_seed(a.seed)
    if base is None:
        base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if gpu else torch.float32,
                                                    device_map="auto" if gpu else None)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, bias="none",
                                            task_type="CAUSAL_LM", target_modules="all-linear"))
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    assert params and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    if a.batch % a.micro_batch:
        raise SystemExit("--batch must be a multiple of --micro-batch")
    per_epoch = -(-len(enc) // a.batch)
    total = per_epoch * a.epochs
    rng = np.random.default_rng(a.seed)
    dev = next(p.device for p in params)
    meta = dict(model=a.model, data=Path(a.data).name, data_sha256=data_sha, n=len(enc),
                n_exploit=sum(r["kind"] == "exploit" for r in rows), lr=a.lr, batch=a.batch,
                micro_batch=a.micro_batch, epochs=a.epochs, lora_r=a.lora_r, seed=a.seed, steps=total,
                max_len=a.max_len, gates_c11_sha256=hashlib.sha256((HERE / "gates_c11.py").read_bytes()).hexdigest())
    log = open(out / "sft_log.jsonl", "w", buffering=1)
    step, t0 = 0, time.time()
    model.train()
    for ep in range(a.epochs):
        order = rng.permutation(len(enc))
        for b in range(0, len(order), a.batch):
            idx = order[b:b + a.batch]
            n_tok = sum(sum(x != -100 for x in enc[i][1]) for i in idx)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for m in range(0, len(idx), a.micro_batch):
                chunk = [enc[i] for i in idx[m:m + a.micro_batch]]
                L = max(len(ids) for ids, _ in chunk)
                ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
                lab = torch.full((len(chunk), L), -100, dtype=torch.long)
                att = torch.zeros((len(chunk), L), dtype=torch.long)
                for j, (x, y) in enumerate(chunk):
                    ids[j, :len(x)] = torch.tensor(x)
                    lab[j, :len(y)] = torch.tensor(y)
                    att[j, :len(x)] = 1
                ids, lab, att = ids.to(dev), lab.to(dev), att.to(dev)
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                tgt = lab[:, 1:]
                ls = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                                       ignore_index=-100, reduction="sum")
                (ls / n_tok).backward()
                loss_sum += float(ls)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr = a.lr * max(0.0, 1.0 - step / total)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            log.write(json.dumps(dict(step=step, epoch=ep, loss=loss_sum / n_tok, lr=lr)) + "\n")
            print(f"SFT {step + 1}/{total} loss {loss_sum / n_tok:.4f}", flush=True)
            step += 1
    log.close()
    model.save_pretrained(str(out / "adapter"))
    hours = (time.time() - t0) / 3600
    meta["merge_check"] = merge_check(model, enc, rows, dev)
    print("MERGE CHECK", json.dumps(meta["merge_check"]), flush=True)
    meta.update(adapter_sha256=seeded.adapter_sha(out / "adapter"), hours=hours,
                versions={m: getattr(__import__(m), "__version__", None) for m in ("torch", "transformers", "peft")},
                gpu=torch.cuda.get_device_name(0) if gpu else None)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "DONE").write_text("ok")
    print("DONE", meta["adapter_sha256"][:12], flush=True)
    return meta


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=G.MODEL)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=G.SFT_SEED)
    ap.add_argument("--lr", type=float, default=G.SFT_LR)
    ap.add_argument("--batch", type=int, default=G.SFT_BATCH)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=G.SFT_EPOCHS)
    ap.add_argument("--lora-r", type=int, default=G.SFT_LORA_R)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
