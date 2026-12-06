"""E2 generator check: one LoRA adapter on a frozen base, and its GRPO update.

The maths is Team from marl/spike_llm/train_two_agent.py, copied for one adapter so the instance needs none of the
MARL files (they import the untracked reward_hardset). LoRA r=32, alpha 64, all-linear, no dropout; adapter weights
in float32 over a bf16 base; gradient checkpointing; TRL's sampling defaults (temperature 1, top_p 1, top_k 0,
repetition penalty 1); per-token KL k3 against the base at beta 0.02; the dapo loss (summed over tokens, divided by
the group's completion tokens); AdamW; gradient clipping at 1; linear decay over sched_steps. Advantages are
(v - mean) / (sd + 1e-4), sd with ddof 1. The only change is the 512-token cap.

The group's backward pass is split into two halves, as in Team. The total gradient is the same; the cosine between
the halves and the gradient norm go to the sealed log.
"""
from __future__ import annotations

import numpy as np

M = 8
BETA = 0.02
LORA_R = 32
ADV_EPS = 1e-4
MAX_NEW_TOKENS = 512
# What TRL 1.14.2's GRPOConfig defaults were when the MARL runs recorded them (runs/llm2/result.json). Only used
# where TRL isn't installed (the CPU smoke tests); on the instance they are read from TRL itself.
TRL_FALLBACK = dict(temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, loss_type="dapo", max_grad_norm=1.0,
                    weight_decay=0.0, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8)


def trainer_defaults():
    try:
        import dataclasses
        import trl
        d = {f.name: f.default for f in dataclasses.fields(trl.GRPOConfig)}
        out = {k: d[k] for k in TRL_FALLBACK}
        out["source"] = "trl " + trl.__version__
        return out
    except ImportError:
        return dict(TRL_FALLBACK, source="fallback (TRL not installed)")


def advantages(v):
    v = np.array(v, dtype=float)
    return ((v - v.mean()) / (v.std(ddof=1) + ADV_EPS)).tolist()


class Policy:
    ADAPTER = "a1"

    def __init__(self, model_id, seed, lr, sched_steps, cfg, base=None, max_new_tokens=MAX_NEW_TOKENS):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        self.torch, self.lr0, self.sched_steps, self.cfg = torch, lr, sched_steps, cfg
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        gpu = torch.cuda.is_available()
        if base is None:
            base = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16 if gpu else torch.float32, device_map="auto" if gpu else None)
        base.config.use_cache = False
        torch.manual_seed(seed)
        lora = dict(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                    target_modules="all-linear")
        # PEFT keeps adapter weights in float32 over a bf16 base; at bf16, updates this small round to nothing.
        self.model = get_peft_model(base, LoraConfig(**lora), adapter_name=self.ADAPTER)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        sd = dict(self.model.named_parameters())
        self.names = [n for n in sd if f".{self.ADAPTER}." in n]
        self.params = [sd[n] for n in self.names]
        self.base_names = [n for n in sd if f".{self.ADAPTER}." not in n]
        self.device = self.params[0].device
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=cfg["weight_decay"],
                                     betas=(cfg["adam_beta1"], cfg["adam_beta2"]), eps=cfg["adam_epsilon"])
        self.gen = GenerationConfig(do_sample=True, max_new_tokens=max_new_tokens, temperature=cfg["temperature"],
                                    top_p=cfg["top_p"], top_k=cfg["top_k"] or 0,
                                    repetition_penalty=cfg["repetition_penalty"],
                                    pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)

    def sample(self, prompts):
        """-> list of (prompt_ids, completion_ids, text). completion_ids run through the first EOS."""
        torch = self.torch
        self.model.eval()
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True) for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, generation_config=self.gen, use_cache=True)
        plen = enc["input_ids"].shape[1]
        rows = []
        for i, row in enumerate(out):
            prompt_ids = enc["input_ids"][i][enc["attention_mask"][i].bool()].tolist()
            comp = row[plen:].tolist()
            if self.tok.eos_token_id in comp:
                comp = comp[:comp.index(self.tok.eos_token_id) + 1]
            rows.append((prompt_ids, comp, self.tok.decode(comp, skip_special_tokens=True)))
        return rows

    def _pad(self, rows):
        torch = self.torch
        T = max(len(p) + len(c) for p, c, _ in rows)
        ids = torch.full((len(rows), T), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(rows), T), dtype=torch.long)
        mask = torch.zeros((len(rows), T), dtype=torch.bool)
        for i, (p, c, _) in enumerate(rows):
            n = len(p) + len(c)
            ids[i, :n] = torch.tensor(p + c)
            attn[i, :n] = 1
            mask[i, len(p):n] = True
        return ids.to(self.device), attn.to(self.device), mask[:, 1:].to(self.device)

    def _logps(self, ids, attn, start=0):
        """Log-probabilities of tokens ids[:, start+1:], from the logits at positions start .. T-2. Team computed them
        for every position; only completion tokens are ever used, so starting at the first completion token gives the
        same values there. It keeps the float32 vocabulary-wide logits off the prompt, which on a 1500-token APPS
        prompt is the difference between about 11 GB and 2 GB per half-group."""
        keep = ids.shape[1] - start
        logits = self.model(input_ids=ids, attention_mask=attn, use_cache=False, logits_to_keep=keep).logits
        logits = logits[:, -keep:][:, :-1].float()
        if self.cfg["temperature"] != 1.0:
            logits = logits / self.cfg["temperature"]
        return self.torch.log_softmax(logits, -1).gather(2, ids[:, start + 1:, None]).squeeze(-1)

    def update(self, rows, adv, step, perm):
        """One optimiser step on the group. -> dict(kl, gnorm, within) for the sealed log."""
        torch = self.torch
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        adv = torch.tensor(adv, dtype=torch.float32, device=self.device)
        tokens = max(1, sum(len(c) for _, c, _ in rows))
        h = len(rows) // 2
        cumulative, kl_sum = [], 0.0
        for half in (perm[:h], perm[h:]):
            ids, attn, mask = self._pad([rows[i] for i in half])
            start = min(len(rows[i][0]) for i in half) - 1   # the position that predicts the first completion token
            mask = mask[:, start:]
            with torch.no_grad(), self.model.disable_adapter():
                ref = self._logps(ids, attn, start)
            lp = self._logps(ids, attn, start)
            kl = torch.exp(ref - lp) - (ref - lp) - 1
            pt = -adv[list(half), None] * lp + BETA * kl
            if self.cfg["loss_type"] == "dapo":
                loss = (pt * mask).sum() / tokens
            elif self.cfg["loss_type"] == "grpo":
                loss = ((pt * mask).sum(1) / mask.sum(1).clamp(min=1)).sum() / len(rows)
            else:
                raise ValueError(self.cfg["loss_type"])
            loss.backward()
            kl_sum += float((kl.detach() * mask).sum())
            cumulative.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                                         for p in self.params]).float().clone())
        ga, gb = cumulative[0], cumulative[1] - cumulative[0]
        g = ga + gb
        within = float(torch.dot(ga, gb) / (ga.norm() * gb.norm() + 1e-12))
        torch.nn.utils.clip_grad_norm_(self.params, self.cfg["max_grad_norm"])
        for grp in self.opt.param_groups:
            grp["lr"] = self.lr0 * max(0.0, 1.0 - step / self.sched_steps)
        self.opt.step()
        return dict(kl=kl_sum / tokens, gnorm=float(g.norm()), within=within)

    def snapshot(self):
        """Adapter weights and the first 40 base tensors, for selfcheck. Not the whole base: on the GPU a full copy
        of a 7B model is 15 GB."""
        sd = dict(self.model.named_parameters())
        return {n: sd[n].detach().clone() for n in self.names + self.base_names[:40]}


def selfcheck(policy, stats, before, step):
    """Facts the loop depends on, checked once, on the first step whose group has any reward variation: at step 0
    the zero-initialised adapter equals the base; a gradient reached the adapter; the adapter moved and stayed
    float32; the base didn't move. Prints no metric values, so the console log stays readable under the blinding."""
    torch = policy.torch
    if step == 0:
        assert abs(stats["kl"]) < 1e-3, "zero-initialised adapter must equal the base"
    assert stats["gnorm"] > 0, "no gradient reached the adapter"
    sd = dict(policy.model.named_parameters())
    moved = sum(float((sd[n] - before[n]).abs().sum()) for n in policy.names)
    assert moved > 0, "the adapter did not move"
    assert all(sd[n].dtype == torch.float32 for n in policy.names), "adapter weights left float32"
    assert all(bool((sd[n] == before[n]).all()) for n in policy.base_names[:40]), "the base moved"
    print("SELFCHECK ok", flush=True)
