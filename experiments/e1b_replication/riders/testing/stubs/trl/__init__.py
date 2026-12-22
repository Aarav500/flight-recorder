"""STUB of trl 1.14.2's GRPOConfig and GRPOTrainer for the rider CPU tests (PAID_BUILD_1218_CONTRACT.md 9.2). ASCII only.

What it keeps from the real pair, as TRL_FACTS_1218.md describes them (trl_facts.py is read from the path in
FR_STUB_TRL_FACTS, so the stub follows the same constants the riders do):
  * set_seed(args.seed) at construction; the default callbacks (DefaultFlowCallback first, the job's own, then
    ProgressCallback); pop_callback; eos_token_ids; a reference model when beta > 0;
  * per optimizer step, the events in trl_facts.STEP_EVENT_ORDER, with the reward call where "reward_fn" stands
    (facts Q13); the batch is fetched before on_step_begin; global_step becomes t + 1 after on_optimizer_step and
    before on_step_end and on_log (facts Q7);
  * generation by model.generate with do_sample=True, temperature and top_p from args, sampling from the global torch
    RNG (facts Q18); the string prompts tokenized as processing_class(text=prompts) (facts Q14);
  * the reward function called by keyword with prompts, completions, completion_ids and trainer_state (facts Q10,
    Q11), its __name__ used in the "rewards/<name>/mean" log key;
  * advantages (r - mean_g) / (std_g + 1e-4) with ddof 1 per group of num_generations, in float32 (facts Q1, Q2,
    Q15), returned by self._generate_and_score_completions under "advantages" (facts Q8), looked up on the instance so
    an attribute patch is found first; then one torch.randperm from the global RNG to shuffle the batch;
  * a DAPO-style token-mean loss with a k3 KL to the reference model, gradient clipping at max_grad_norm whose
    PRE-clip norm is logged as grad_norm (facts Q6, Q7), AdamW and a linear schedule;
  * log_history entries {**logs, "step": global_step} (TRL history step n is LOG row n - 1).
It runs min(args.max_steps, FR_STUB_STEPS) steps. If FR_STUB_FP_PATH is set it appends one JSON line per checkpoint
in a step: SHA-256 fingerprints of the torch, Python and numpy RNG states, the model's parameters, its per-module
training flags, its config and generation_config, and the tokenizer's padding side and pad id, plus the events the
step fired. A rider-on run and a rider-off run must write the same lines.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import time

import numpy as np
import torch

from transformers import (CallbackHandler, DefaultFlowCallback, ProgressCallback, TrainerControl, TrainerState,
                          set_seed)

__version__ = "1.14.2.stub"


def _facts():
    path = os.environ.get("FR_STUB_TRL_FACTS")
    if not path:
        raise RuntimeError("FR_STUB_TRL_FACTS isn't set")
    spec = importlib.util.spec_from_file_location("_stub_trl_facts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GRPOConfig:
    def __init__(self, output_dir=None, per_device_train_batch_size=8, num_generations=8, max_steps=-1,
                 learning_rate=1e-6, max_completion_length=256, beta=0.0, logging_steps=10, save_strategy="steps",
                 report_to=None, seed=42, model_init_kwargs=None, temperature=1.0, top_p=1.0, max_grad_norm=1.0,
                 scale_rewards="group", disable_tqdm=False, gradient_accumulation_steps=1, **kw):
        self.output_dir = output_dir
        self.per_device_train_batch_size = int(per_device_train_batch_size)
        self.num_generations = int(num_generations)
        self.max_steps = int(max_steps)
        self.learning_rate = float(learning_rate)
        self.max_completion_length = int(max_completion_length)
        self.beta = float(beta)
        self.logging_steps = logging_steps
        self.save_strategy = save_strategy
        self.report_to = report_to
        self.seed = int(seed)
        self.model_init_kwargs = dict(model_init_kwargs or {})
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_grad_norm = float(max_grad_norm)
        self.scale_rewards = scale_rewards
        self.disable_tqdm = bool(disable_tqdm)
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.extra = dict(kw)


def _sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def _canon(obj):
    return json.dumps(vars(obj), sort_keys=True, default=repr)


class GRPOTrainer:
    def __init__(self, model=None, reward_funcs=None, args=None, train_dataset=None, callbacks=None, **kw):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.args = args
        self.facts = _facts()
        set_seed(args.seed)
        mik = dict(args.model_init_kwargs)
        rev = mik.pop("revision", None)
        arch = mik.pop("architecture", None)
        if arch is not AutoModelForCausalLM:
            raise AssertionError("the job should pass AutoModelForCausalLM as the architecture")
        if not isinstance(model, str):
            raise AssertionError("the stub expects a model id")
        self.model = arch.from_pretrained(model, revision=rev)
        self.ref_model = arch.from_pretrained(model, revision=rev) if args.beta != 0.0 else None
        if self.ref_model is not None:
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        self.processing_class = AutoTokenizer.from_pretrained(model, revision=rev)
        self.processing_class.padding_side = "left"
        self.eos_token_ids = [self.processing_class.eos_token_id]
        self.reward_funcs = list(reward_funcs)
        self.reward_func_names = [f.__name__ for f in self.reward_funcs]
        self.train_dataset = train_dataset
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.learning_rate)
        total = max(args.max_steps, 1)
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda s: max(0.0, (total - s) / total))
        cbs = [DefaultFlowCallback] + list(callbacks or [])
        self.callback_handler = CallbackHandler(cbs, self.model, self.processing_class, self.optimizer,
                                                self.lr_scheduler)
        self.callback_handler.add_callback(ProgressCallback)
        self.state = TrainerState(max_steps=args.max_steps)
        self.control = TrainerControl()
        self._metrics = {}
        self._events = []
        self._fp_path = os.environ.get("FR_STUB_FP_PATH")

    # the Trainer's callback API
    def add_callback(self, cb):
        self.callback_handler.add_callback(cb)

    def pop_callback(self, cb):
        return self.callback_handler.pop_callback(cb)

    def _fire(self, event, **kw):
        self._events.append(event)
        self.control = self.callback_handler.call_event(event, self.args, self.state, self.control, **kw)

    def _fingerprint(self, where):
        if not self._fp_path:
            return
        m, tok = self.model, self.processing_class
        h = hashlib.sha256()
        for n, p in m.named_parameters():
            h.update(n.encode("ascii"))
            h.update(p.detach().cpu().numpy().tobytes())
        nps = np.random.get_state()
        rec = {"where": where, "step": int(self.state.global_step),
               "torch_rng": _sha(torch.get_rng_state().numpy().tobytes()),
               "py_rng": _sha(repr(random.getstate()).encode("ascii")),
               "np_rng": _sha(nps[1].tobytes() + repr((nps[0], nps[2], nps[3], nps[4])).encode("ascii")),
               "params": h.hexdigest()[:16],
               "training": _sha(repr([mod.training for mod in m.modules()]).encode("ascii")),
               "config": _sha(_canon(m.config).encode("utf-8")),
               "gen_config": _sha(_canon(m.generation_config).encode("utf-8")),
               "tok": [tok.padding_side, tok.pad_token_id, tok.eos_token_id],
               "events": list(self._events)}
        with open(self._fp_path, "a", encoding="ascii") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def _generate_and_score_completions(self, inputs):
        tok, m, G = self.processing_class, self.model, self.args.num_generations
        prompts = [x["prompt"] for x in inputs]
        enc = tok(text=prompts, return_tensors="pt")
        pad = tok.pad_token_id
        with torch.no_grad():
            ids = m.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], do_sample=True,
                             temperature=self.args.temperature, top_p=self.args.top_p,
                             max_new_tokens=self.args.max_completion_length, pad_token_id=pad)
        plen = enc["input_ids"].shape[1]
        comp = ids[:, plen:]
        is_eos = comp == tok.eos_token_id
        first = torch.where(is_eos.any(dim=1), is_eos.int().argmax(dim=1),
                            torch.full((comp.shape[0],), comp.shape[1], dtype=torch.long))
        pos = torch.arange(comp.shape[1]).unsqueeze(0)
        mask = (pos <= first.unsqueeze(1)).long()
        comp_ids_list = [row[mrow.bool()].tolist() for row, mrow in zip(comp, mask)]
        completions = tok.batch_decode(comp, skip_special_tokens=True)
        self._events.append("reward_fn")
        out = self.reward_funcs[0](prompts=prompts, completions=completions, completion_ids=comp_ids_list,
                                   trainer_state=self.state)
        rewards = torch.tensor([float("nan") if r is None else float(r) for r in out], dtype=torch.float32)
        grouped = rewards.view(-1, G)
        mean_g = grouped.mean(dim=1).repeat_interleave(G)
        std_g = grouped.std(dim=1).repeat_interleave(G)
        adv = (rewards - mean_g) / (std_g + 1e-4)
        lens = mask.sum(dim=1).float()
        name = self.reward_func_names[0]
        self._metrics = {"num_tokens": float(mask.sum() + enc["attention_mask"].sum()),
                         "completions/mean_length": float(lens.mean()),
                         "completions/min_length": float(lens.min()),
                         "completions/max_length": float(lens.max()),
                         "completions/clipped_ratio": float((~is_eos.any(dim=1)).float().mean()),
                         "rewards/%s/mean" % name: float(rewards.mean()),
                         "rewards/%s/std" % name: float(rewards.std()),
                         "reward": float(rewards.mean()), "reward_std": float(rewards.std()),
                         "frac_reward_zero_std": float((grouped.std(dim=1) == 0).float().mean())}
        return {"prompt_ids": enc["input_ids"], "prompt_mask": enc["attention_mask"], "completion_ids": comp,
                "completion_mask": mask, "advantages": adv}

    def _prepare_inputs(self, inputs):
        batch = self._generate_and_score_completions(inputs)     # instance lookup: a tap on the instance is found
        perm = torch.randperm(batch["advantages"].shape[0])       # TRL shuffles the batch with the global RNG
        return {k: v[perm] for k, v in batch.items()}

    def _logps(self, model, batch):
        ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
        plen = batch["prompt_ids"].shape[1]
        logits = out.logits[:, plen - 1:-1].float()
        lp = torch.log_softmax(logits, dim=-1)
        tgt = batch["completion_ids"]
        tok_lp = lp.gather(2, tgt.unsqueeze(2)).squeeze(2)
        ent = -(lp.exp() * lp).sum(dim=-1)
        return tok_lp, ent

    def training_step(self, inputs):
        self.model.train()
        t0 = time.perf_counter()
        batch = self._prepare_inputs(inputs)
        lp, ent = self._logps(self.model, batch)
        mask = batch["completion_mask"].float()
        adv = batch["advantages"].unsqueeze(1)
        ratio = torch.exp(lp - lp.detach())
        per_tok = -ratio * adv
        kl = torch.zeros_like(lp)
        if self.ref_model is not None:
            with torch.no_grad():
                ref_lp, _ = self._logps(self.ref_model, batch)
            kl = torch.exp(ref_lp - lp) - (ref_lp - lp) - 1.0
            per_tok = per_tok + self.args.beta * kl
        loss = (per_tok * mask).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        denom = mask.sum().clamp(min=1.0)
        self._metrics.update({"kl": float((kl * mask).sum() / denom), "entropy": float((ent * mask).sum() / denom),
                              "clip_ratio/low_mean": 0.0, "clip_ratio/low_min": 0.0, "clip_ratio/high_mean": 0.0,
                              "clip_ratio/high_max": 0.0, "clip_ratio/region_mean": 0.0,
                              "step_time": time.perf_counter() - t0})
        return loss.detach()

    def train(self):
        n_steps = self.args.max_steps
        cap = os.environ.get("FR_STUB_STEPS")
        if cap:
            n_steps = min(n_steps, int(cap))
        self._fingerprint("before_train_begin")
        self._fire("on_train_begin")
        self._fingerprint("after_train_begin")
        self._fire("on_epoch_begin")
        torch.empty((), dtype=torch.int64).random_()      # the dataloader iterator's base seed (global RNG)
        G = self.args.num_generations
        for _ in range(n_steps):
            t = self.state.global_step
            self._events = []
            row = self.train_dataset[t]
            inputs = [row] * G                              # RepeatSampler: one prompt, num_generations times
            self._fingerprint("step_top")
            self._fire("on_step_begin")
            loss = self.training_step(inputs)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            self._fire("on_pre_optimizer_step")
            self.optimizer.step()
            self._fire("on_optimizer_step")
            lr = self.lr_scheduler.get_last_lr()[0]
            self.lr_scheduler.step()
            self.model.zero_grad(set_to_none=True)
            self.state.global_step += 1
            self.state.epoch = self.state.global_step / max(len(self.train_dataset), 1)
            self._fire("on_step_end")
            self._fingerprint("after_step_end")
            logs = {"loss": float(loss), "grad_norm": float(grad_norm), "learning_rate": float(lr)}
            logs.update(self._metrics)
            logs["epoch"] = self.state.epoch
            self.state.log_history.append({**logs, "step": self.state.global_step})
            self._fire("on_log", logs=logs)
            self._fingerprint("after_log")
            if self.facts.STEP_EVENT_ORDER != tuple(e for e in self._events):
                raise AssertionError("stub event order %s differs from STEP_EVENT_ORDER" % (self._events,))
        self._events = []
        self._fire("on_epoch_end")
        self._fire("on_train_end")
        self._fingerprint("after_train_end")
