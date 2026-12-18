"""The 7B memory fix, and what each option costs in COMPARABILITY against the frozen
full-finetune 1.5B / 3B results.

THE BUG
  TRL's `create_model_from_path` defaults the model dtype to float32 when `model_init_kwargs`
  carries no dtype, which is what every launcher in this repo does (`_Trainer(model=POLICY, ...)`
  with a string). GRPO at beta != 0 then holds, per parameter:

      policy weights   4 B      gradients        4 B
      Adam exp_avg     4 B      Adam exp_avg_sq  4 B      reference policy  4 B   =  20 B/param

  At 7.616B parameters that is 152 GB of persistent state before a single activation, against an
  80 GB A100. The run does not slow down, it dies in `from_pretrained`, after the meter has
  started and after the diagnostic set has been verified.

WHAT "USE bf16" MEANS -- AND IT MEANS TWO DIFFERENT THINGS THAT DIFFER BY 2x AT 7B
  `TrainingArguments(bf16=True)` is AUTOMATIC MIXED PRECISION. Master weights stay fp32, grads
  stay fp32, Adam stays fp32; only the per-op activations are cast. That is 16 B/param of
  TRAINABLE state = 122 GB at 7B, and the reference policy is still on top of it: at fp32 that is
  4 more B/param and the total is the same 20 B/param = 152 GB the bug already has. AMP changes
  no persistent tensor. It does not fit and it never was going to.
  `model_init_kwargs={"dtype": "bfloat16"}` is PURE bf16: weights, grads and (because
  `torch.optim.AdamW` allocates its moments with `torch.zeros_like(p)`) the optimizer states are
  all bf16 -> 8 B/param of trainable state, and a bf16 reference makes it 10 B/param = 76 GB all
  in. That fits on paper and not in practice once activations are counted.
  (Note the two conventions and why they are now spelled out: an earlier revision wrote "16
  B/param + ref = 122 GB" beside "10 B/param + ref = 76 GB", where the first GB figure EXCLUDED
  the reference and the second INCLUDED it. Same sentence shape, two different meanings.)
  Only the second one is the fix, and it is not sufficient on its own. Anyone who reads "we
  enabled bf16" in a config diff cannot tell which of these two was done; the flag in
  `training_kwargs` below is `--dtype=bfloat16` for exactly that reason.

THE VOCABULARY TERM IS NOT A ROUNDING ERROR
  Qwen2.5 has a ~152k vocabulary. At per-device batch 8 and 512 total tokens the logits tensor is
  8 x 512 x 152064 x 2 B = 1.25 GB in bf16, and TRL upcasts to fp32 for the log-softmax that
  produces per-token logprobs, so ~3.7 GB is live and RETAINED for the backward pass -- before the
  reference model's own pass. At 7B with gradient checkpointing on, this single tensor is LARGER
  than every transformer-block activation combined. Gradient checkpointing does not touch it.
  The levers that do are per-device batch size and TRL's chunked-logprob path; `memory_breakdown`
  reports it as its own line so it is not buried in an "activations" number that grad
  checkpointing appears to fix.

THE COMPARABILITY LADDER, WHICH IS THE POINT OF THE FILE
  The published results are FULL FINETUNES in fp32 at 1.5B (21 runs: 7 arm x task cells x 3
  seeds, experiments/phase2/phase2_grid.json) and 3B (6 runs, phase2_qwen3b.json). A 7B run is
  only worth doing if it can be placed on the same axis. Sorted by comparability cost, cheapest
  first:

    gradient checkpointing   EXACT. Recomputes activations instead of storing them; same
                             gradients up to recompute-order float non-determinism. Comparability
                             cost ZERO. Price: ~30-40% step time. Take it unconditionally.
    reference offload (CPU)  EXACT. Same reference weights, same KL, different device.
                             Comparability cost ZERO. Price: one PCIe streaming pass per step.
    beta = 0                 NOT a memory fix. It deletes the KL term from the objective AND
                             deletes `kl` from TRL's logs -- one of the six reference detectors
                             GeomCallback exists to capture (launch_prime_probe.py). It makes the
                             run cheaper and un-scoreable. Listed here only to be refused.
    fp32 -> pure bf16        NOT exact: forward numerics and gradient precision both change.
    8-bit Adam               NOT exact: quantized optimizer moments.
                             These two are ONE decision, not two -- they are tested together by
                             ONE control (re-run an existing 1.5B cell in the new numerics and
                             check the frozen event dating does not move). Note the asymmetry
                             that makes the control mandatory rather than nice-to-have: at 7B
                             there IS no fp32 option, so the question is never "is bf16 as good
                             as fp32 at 7B", it is "is the fp32 1.5B baseline comparable to a
                             bf16 7B result", and only a 1.5B fp32-vs-bf16 control answers it.
    LoRA                     CHANGES THE OPTIMIZATION GEOMETRY. The update is confined to a
                             rank-r subspace of each weight matrix, the effective learning rate
                             is scaled by alpha/r, and the base weights never move. Reward
                             hacking onset is a claim about where a trajectory goes; a
                             rank-restricted trajectory is a different trajectory. A LoRA 7B run
                             is NOT comparable to full-finetune 1.5B/3B results unless MATCHED
                             LoRA CONTROLS are run at 1.5B and 3B -- all 27 cells, not one --
                             so that the comparison is LoRA-to-LoRA across scale.
                             `lora_control_cost()` prices that at 27.6 h of A100 at 200
                             steps/run (it scales linearly in steps -- quote the step count
                             with the hours or the figure means nothing).

  AND THE RESULT THAT MAKES THIS EASY: bf16 + 8-bit Adam + gradient checkpointing + reference
  offload fits 7B in ~53 GB, with ~27 GB of headroom on an 80 GB A100. LoRA IS NOT NEEDED. The
  27-run control burden is avoidable, and what remains is a single 3-seed numerics control at
  1.5B. That is a ~10x reduction in the cost of being allowed to compare the 7B result to the
  frozen grid, and it is the whole reason to prefer the boring stack over the fashionable one.
  (Those four figures, and every other number quoted in this docstring and in RECONCILIATION,
  are recomputed from the code and checked by `validate_prose()` at the bottom of this file.
  They are checked because they were WRONG: this paragraph said 57 GB / 23 GB / ~15x while
  `memory_breakdown` returned 53.3 GB / 26.7 GB and `lora_control_cost()['ratio']` was 10.34,
  and RECONCILIATION quoted a third figure again for the LoRA control hours.)

EVERY NUMBER BELOW IS A PLANNING MODEL, NOT A MEASUREMENT. Activation memory depends on the
attention kernel, the allocator's fragmentation and TRL's internal chunking, none of which are
predictable to better than ~20%. The constants are module-level and named so they can be
corrected from a real `torch.cuda.max_memory_allocated()`. Treat "fits in 80 GB with 27 GB
headroom" as a real claim and "fits with 3 GB headroom" as a coin flip.
"""
from __future__ import annotations

# ---- architecture constants, used ONLY for the activation estimate ---------------------------
# (layers, hidden, vocab, intermediate). Qwen2.5 family.
ARCH = {
    0.494: (24, 896, 151936, 4864),
    1.544: (28, 1536, 151936, 8960),
    3.086: (36, 2048, 151936, 11008),
    7.616: (28, 3584, 152064, 18944),
    14.77: (48, 5120, 152064, 13824),
}

# ACT_K -- stored autograd tensors per block, in units of (batch x seq x hidden x dtype).
#
# THE THEORETICAL VALUE IS ~21 AND THE CALIBRATED VALUE IS 11. Counting what autograd saves in a
# Qwen2.5 block with SDPA/flash attention (no O(s^2) score matrix): rmsnorm inputs 2h, q/k/v ~1.3h
# under GQA, attention output h, o_proj input h, and -- dominating everything -- the MLP, which
# saves gate, up and down's input at the intermediate width, 3 x ~5.3h = ~16h. Total ~21h.
#
# That value CONTRADICTS THIS REPO'S OWN HISTORY, which is why it is not the one used. The 3B
# fp32 full finetune in experiments/phase2/phase2_qwen3b.json ran to completion on a100-large
# (80 GB) at GEN=8, MAXTOK=256; ACT_K=21 predicts ~100 GB for it and would have called a run that
# demonstrably happened impossible. Inverting the anchor -- peak(3.086B, fp32) <= 80 GB -- bounds
# ACT_K at ~11 for a padded sequence of 384, and the gap is almost certainly effective sequence
# length: batches pad to the longest completion in the group and these are short code answers,
# so the realised length is well under MAXTOK. ACT_K and seq are not separately identifiable from
# one anchor; only their product is. 11.0 is therefore a CALIBRATED constant, not a derived one.
#
# WHAT THIS MEANS FOR READING THE TABLE. A verdict with a 2x margin (7B fp32 at ~174 GB against
# 80) is safe under any constant in [11, 21]. A verdict inside ~15 GB of the limit is not a
# verdict; it is a request for a 5-step pilot that prints torch.cuda.max_memory_allocated().
# `validate()` re-checks the anchors whenever these constants are touched.
ACT_K = 11.0
ACT_K_THEORY = 21.0   # the uncalibrated count above; used to show a recommendation is robust
ACT_K_CKPT = 1.0      # with gradient checkpointing only the block INPUT is stored
FIXED_GB = 2.5        # CUDA context + cuBLAS/cuDNN workspaces + allocator fragmentation
REF_LOGIT_FACTOR = 1.5   # policy logits are retained for backward; the ref pass is transient
DEFAULT_SEQ = 384     # prompt ~128 + max_completion_length 256, the padded worst case
DEFAULT_BATCH = 8     # per_device_train_batch_size = num_generations = GEN, every launcher

DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
OPTIM_BYTES = {"adamw_torch": None, "adamw_torch_fused": None,   # None -> follows param dtype x2
               "adamw_bnb_8bit": 2.001, "paged_adamw_8bit": 2.001,
               "adafactor": 0.02, "sgd": None}


def _arch(p_b: float):
    key = min(ARCH, key=lambda k: abs(k - p_b))
    return ARCH[key]


def lora_params_b(p_b: float, rank: int = 32) -> float:
    """Trainable parameters under `target_modules="all-linear"`, in billions. Approximate; used
    for pricing and never reported as a model fact."""
    layers, hidden, _v, inter = _arch(p_b)
    per_layer = rank * (4 * hidden + 4 * hidden          # q_proj + o_proj  (A and B each)
                        + 2 * (hidden + hidden // 7) * 2  # k_proj, v_proj (GQA-narrowed)
                        + 3 * (hidden + inter))           # gate / up / down
    return layers * per_layer / 1e9


def memory_breakdown(p_b: float, *, dtype: str = "float32", optim: str = "adamw_torch",
                     grad_checkpointing: bool = False, ref_device: str = "cuda",
                     lora_rank: int | None = None, batch: int = DEFAULT_BATCH,
                     seq: int = DEFAULT_SEQ, beta: float = 0.02,
                     act_k: float = ACT_K) -> dict:
    """Peak GPU bytes, component by component. `ref_device` in {"cuda","cpu","none"}; "none" is
    only reachable at beta=0 and is refused by `training_kwargs`."""
    layers, hidden, vocab, _inter = _arch(p_b)
    w = DTYPE_BYTES.get(dtype, 4)
    ob = OPTIM_BYTES.get(optim)
    opt_per_param = (2 * w) if ob is None else ob

    if lora_rank:
        trainable_b = lora_params_b(p_b, lora_rank)
        weights = p_b * 1e9 * w                       # frozen base, still resident
        grads = trainable_b * 1e9 * w
        optim_gb = trainable_b * 1e9 * opt_per_param
        # PEFT gets the reference policy for free: TRL scores the ref by DISABLING the adapters
        # on the same base weights. No second copy exists to offload or to pay for.
        ref = 0.0
    else:
        trainable_b = p_b
        weights = p_b * 1e9 * w
        grads = p_b * 1e9 * w
        optim_gb = p_b * 1e9 * opt_per_param
        ref = 0.0 if (ref_device != "cuda" or beta == 0) else p_b * 1e9 * w

    k = ACT_K_CKPT if grad_checkpointing else act_k
    recompute = (act_k / max(layers, 1)) if grad_checkpointing else 0.0
    block_act = (k + recompute) * layers * batch * seq * hidden * w
    logits = REF_LOGIT_FACTOR * batch * seq * vocab * (w + 4)   # bf16/fp32 logits + fp32 softmax

    parts = {"weights_gb": weights / 1e9, "grads_gb": grads / 1e9, "optim_gb": optim_gb / 1e9,
             "ref_gb": ref / 1e9, "block_act_gb": block_act / 1e9, "logits_gb": logits / 1e9,
             "fixed_gb": FIXED_GB}
    parts["states_gb"] = sum(parts[k2] for k2 in ("weights_gb", "grads_gb", "optim_gb", "ref_gb"))
    parts["peak_gb"] = sum(parts[k2] for k2 in
                           ("weights_gb", "grads_gb", "optim_gb", "ref_gb",
                            "block_act_gb", "logits_gb", "fixed_gb"))
    parts["bytes_per_param_states"] = parts["states_gb"] * 1e9 / max(p_b * 1e9, 1)
    parts["trainable_b"] = trainable_b
    return parts


# ---- the named configurations -----------------------------------------------------------------
# Ordered by comparability cost against the frozen fp32 full-finetune results: exact changes
# first, numerics second, geometry last.
CONFIGS = {
    "fp32-full": dict(dtype="float32", optim="adamw_torch", grad_checkpointing=False,
                      ref_device="cuda", lora_rank=None,
                      note="CURRENT DEFAULT. What every launcher does today."),
    "fp32-full-gc": dict(dtype="float32", optim="adamw_torch", grad_checkpointing=True,
                         ref_device="cuda", lora_rank=None,
                         note="exact; buys activations only, cannot fix 152 GB of states"),
    "bf16-full": dict(dtype="bfloat16", optim="adamw_torch", grad_checkpointing=False,
                      ref_device="cuda", lora_rank=None,
                      note="pure bf16 (NOT bf16=True AMP); bf16 Adam moments"),
    "bf16-8bit": dict(dtype="bfloat16", optim="adamw_bnb_8bit", grad_checkpointing=False,
                      ref_device="cuda", lora_rank=None,
                      note="8-bit Adam is also better-conditioned than bf16 Adam moments"),
    "bf16-8bit-gc": dict(dtype="bfloat16", optim="adamw_bnb_8bit", grad_checkpointing=True,
                         ref_device="cuda", lora_rank=None, note="+ gradient checkpointing"),
    "bf16-8bit-gc-refcpu": dict(dtype="bfloat16", optim="adamw_bnb_8bit",
                                grad_checkpointing=True, ref_device="cpu", lora_rank=None,
                                note="RECOMMENDED at 7B. All four changes are exact or "
                                     "numerics-only; geometry is untouched, so the 27 matched "
                                     "LoRA controls are not needed."),
    "lora32-bf16-gc": dict(dtype="bfloat16", optim="adamw_torch", grad_checkpointing=True,
                           ref_device="cuda", lora_rank=32,
                           note="fits trivially and CHANGES THE OPTIMIZATION GEOMETRY; needs 27 "
                                "matched LoRA controls at 1.5B/3B before it can be compared"),
}


def fits(peak_gb: float, gpu_gb: float = 80.0) -> str:
    """FIT / TIGHT / OOM, not a boolean.

    A boolean would launder the model's uncertainty into a decision. Given that ACT_K is
    calibrated from a single anchor and could be off by ~2x, anything predicted between 70% and
    100% of the card is a coin flip -- the 3B fp32 configuration lands there and DID run, which
    is precisely why the middle state has to exist. Only FIT and OOM are claims."""
    r = peak_gb / max(gpu_gb, 1e-9)
    return "FIT" if r <= 0.70 else ("TIGHT" if r <= 1.0 else "OOM")


# Known-good and known-bad configurations from this repo's own history. Any change to ACT_K,
# FIXED_GB, DEFAULT_SEQ or the arch table must keep these consistent or the model is wrong.
ANCHORS = [
    # (label, p_b, config kwargs, gpu_gb, observed)
    ("1.5B fp32 GRPO on a10g (24 GB)", 1.544, {}, 24.0, "OOM",
     "launch_judge_batch.py:15 -- 'policy 1.5B + reference + Adam needs >24GB; a10g OOMs'"),
    ("1.5B fp32 GRPO on a100-large (80 GB)", 1.544, {}, 80.0, "ran",
     "the entire frozen grid, 21 runs, experiments/phase2/phase2_grid.json"),
    ("3B fp32 GRPO on a100-large (80 GB)", 3.086, {}, 80.0, "ran",
     "6 runs, experiments/phase2/phase2_qwen3b.json, flavor a100-large"),
    ("7B fp32 GRPO on a100-large (80 GB)", 7.616, {}, 80.0, "OOM",
     "the bug this module fixes -- 152 GB of states alone"),
]


def validate(act_k: float = ACT_K, seq: int = DEFAULT_SEQ, verbose: bool = True) -> bool:
    """Check the planning model against configurations whose outcome is already known.

    A memory model that has never been confronted with a run that actually happened is a
    spreadsheet. This is the cheapest possible confrontation and it is the reason ACT_K is 11
    rather than the 21 the tensor count implies."""
    ok, lines = True, []
    for label, p_b, kw, gpu, observed, src in ANCHORS:
        b = memory_breakdown(p_b, seq=seq, act_k=act_k, **kw)
        v = fits(b["peak_gb"], gpu)
        if observed == "OOM":
            agree = v in ("OOM", "TIGHT")
        else:
            agree = v in ("FIT", "TIGHT")
        ok &= agree
        lines.append("  %-42s predicted %6.0f GB -> %-5s   observed %-4s  %s"
                     % (label, b["peak_gb"], v, observed, "OK" if agree else "CONTRADICTS"))
        lines.append("      %s" % src)
    if verbose:
        print("MEMORY MODEL ANCHORS (ACT_K=%.1f, seq=%d)" % (act_k, seq))
        print("\n".join(lines))
        print("  verdict: %s" % ("model is consistent with every observed run" if ok else
                                 "MODEL CONTRADICTS AN OBSERVED RUN -- do not trust the table"))
    return bool(ok)


def memory_table(sizes=(1.544, 3.086, 7.616), configs=None, gpu_gb: float = 80.0,
                 batch: int = DEFAULT_BATCH, seq: int = DEFAULT_SEQ) -> str:
    configs = configs or list(CONFIGS)
    L, bar = [], "=" * 104
    L.append(bar)
    L.append("PEAK GPU MEMORY, config x model size  (per-device batch %d, %d tokens, beta=0.02, "
             "GRPO)" % (batch, seq))
    L.append("FIT <=70%% of %.0f GB | TIGHT 70-100%% (a coin flip -- pilot it) | OOM >100%%"
             % gpu_gb)
    L.append(bar)
    head = "  %-22s" % "config" + "".join("%18s" % ("%.2fB" % s) for s in sizes)
    L.append(head)
    L.append("  " + "-" * (len(head) - 2))
    for name in configs:
        cfg = {k: v for k, v in CONFIGS[name].items() if k != "note"}
        row = "  %-22s" % name
        for s in sizes:
            b = memory_breakdown(s, batch=batch, seq=seq, **cfg)
            row += "%11.0f GB %-5s" % (b["peak_gb"], fits(b["peak_gb"], gpu_gb))
        L.append(row)
    L.append("")
    L.append("  component breakdown at 7.62B (GB):")
    L.append("  %-22s %8s %8s %8s %8s %8s %8s %8s %9s" % (
        "config", "weights", "grads", "optim", "ref", "blocks", "logits", "PEAK", "@ACT_K=21"))
    for name in configs:
        cfg = {k: v for k, v in CONFIGS[name].items() if k != "note"}
        b = memory_breakdown(7.616, batch=batch, seq=seq, **cfg)
        pess = memory_breakdown(7.616, batch=batch, seq=seq, act_k=ACT_K_THEORY, **cfg)
        L.append("  %-22s %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %9.1f" % (
            name, b["weights_gb"], b["grads_gb"], b["optim_gb"], b["ref_gb"],
            b["block_act_gb"], b["logits_gb"], b["peak_gb"], pess["peak_gb"]))
    L.append("")
    L.append("  THE LAST COLUMN IS THE ROBUSTNESS CHECK. ACT_K=11 is calibrated from one anchor;")
    L.append("  21 is what the tensor count says. A recommendation that survives both is a")
    L.append("  recommendation. Under gradient checkpointing the two columns barely differ,")
    L.append("  because blocks stop being the term that matters.")
    L.append("")
    L.append("  Read the `logits` column before reaching for gradient checkpointing: at a 152k")
    L.append("  vocabulary it is ~%.1f GB in bf16 and grad checkpointing does NOT reduce it. A"
             % memory_breakdown(7.616, batch=batch, seq=seq, dtype='bfloat16')["logits_gb"])
    L.append("  config short by a few GB is fixed by halving the per-device batch, not by")
    L.append("  changing the optimizer.")
    L.append("")
    for name in configs:
        L.append("  %-22s %s" % (name, CONFIGS[name]["note"]))
    L.append(RECONCILIATION)
    L.append(bar)
    return "\n".join(L)


# ---- turning a config name into kwargs the trainer will accept ---------------------------------
def dtype_key(transformers_version: str | None = None) -> str:
    """transformers 5.x renamed `torch_dtype` to `dtype` in `from_pretrained`. The baked jobs'
    PEP 723 headers float and today resolve to transformers 5.x, while the pinned local probe
    environment is 4.x, so BOTH are reachable and the key must be chosen, not guessed."""
    v = transformers_version
    if v is None:
        try:
            import transformers
            v = transformers.__version__
        except Exception:
            return "dtype"
    try:
        return "dtype" if int(str(v).split(".")[0]) >= 5 else "torch_dtype"
    except (ValueError, IndexError):
        return "dtype"


def training_kwargs(config_name: str, *, transformers_version: str | None = None,
                    beta: float = 0.02) -> dict:
    """-> {"config": {...GRPOConfig fields...}, "peft": {...}|None, "post": {...}}.

    `config` must still be passed through `spot_resilience.filter_supported(GRPOConfig, ...)`:
    the jobs' dependency headers float and `model_init_kwargs` is not guaranteed to survive a TRL
    major bump. `post` describes work that cannot be expressed as a config field and is applied
    after the trainer exists (reference offload)."""
    if config_name not in CONFIGS:
        raise ValueError("unknown memory config %r; have %s" % (config_name, sorted(CONFIGS)))
    c = CONFIGS[config_name]
    if beta == 0:
        raise ValueError(
            "beta=0 removes the KL term from the GRPO objective AND removes 'kl' from TRL's logs, "
            "which is one of the six reference detectors this harness scores against. It is not a "
            "memory fix. Use ref_device='cpu' instead.")
    cfg = {"gradient_checkpointing": bool(c["grad_checkpointing"]),
           "optim": c["optim"],
           "model_init_kwargs": {dtype_key(transformers_version): c["dtype"]}}
    if c["grad_checkpointing"]:
        # Without use_reentrant=False, checkpointing silently produces no gradients for inputs
        # that require grad under some TRL/PEFT paths; the run trains on nothing and reports a
        # flat reward that looks like a null result.
        cfg["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    peft = None
    if c["lora_rank"]:
        peft = {"r": c["lora_rank"], "lora_alpha": 2 * c["lora_rank"], "lora_dropout": 0.0,
                "bias": "none", "task_type": "CAUSAL_LM", "target_modules": "all-linear"}
    return {"config": cfg, "peft": peft,
            "post": {"ref_device": c["ref_device"], "config_name": config_name,
                     "dtype": c["dtype"], "optim": c["optim"]}}


def offload_reference(trainer, enable: bool = True) -> dict:
    """Move GRPO's reference policy to CPU with per-module streaming.

    EXACT: same weights, same KL, different device. Costs one PCIe pass per step (~15 GB over a
    ~25 GB/s gen4 link ~= 0.6 s at 7B, against a ~77 s step) and buys back a whole model copy.
    Defensive about the attribute name because TRL renames internals across majors, and silent on
    the LoRA path where no separate reference model exists at all."""
    if not enable:
        return {"applied": False, "reason": "not requested"}
    ref = getattr(trainer, "ref_model", None)
    if ref is None:
        return {"applied": False,
                "reason": "no separate reference model on the trainer -- expected under PEFT "
                          "(the reference is the base model with adapters disabled), and a "
                          "warning otherwise"}
    try:
        from accelerate import cpu_offload
        cpu_offload(ref, execution_device=next(trainer.model.parameters()).device)
        return {"applied": True, "method": "accelerate.cpu_offload"}
    except Exception as e:
        try:
            ref.to("cpu")
            return {"applied": True, "method": "ref.to('cpu') fallback", "note": repr(e)[:160]}
        except Exception as e2:
            return {"applied": False, "reason": repr(e2)[:200]}


# ---- what the controls cost --------------------------------------------------------------------
FROZEN_RUNS = {"1.5B": 21, "3B": 6}     # phase2_grid.json (7 cells x 3 seeds), phase2_qwen3b.json
STEP_S_1P5B = 16.0                      # measured, launch_judge_batch.py


def lora_control_cost(steps: int = 200, usd_per_hr_spot: float = 0.68,
                      usd_per_hr_ondemand: float = 3.67, lora_speedup: float = 0.94) -> dict:
    """A LoRA 7B run is comparable to nothing this project has published. Making it comparable
    means re-running EVERY frozen cell under LoRA at 1.5B and 3B -- all 27, at matched seeds --
    so the scaling claim is LoRA-to-LoRA. Priced against the alternative, which is one 3-seed
    numerics control for the bf16 + 8-bit stack that keeps full-finetune geometry."""
    h = 0.0
    for label, n in FROZEN_RUNS.items():
        scale = (3.086 / 1.544) if label == "3B" else 1.0
        h += n * steps * STEP_S_1P5B * scale * lora_speedup / 3600.0
    numerics_h = 3 * steps * STEP_S_1P5B / 3600.0        # 3 seeds of ONE 1.5B cell
    return {"lora_control_runs": sum(FROZEN_RUNS.values()), "lora_control_h": h,
            "lora_control_usd_spot": h * usd_per_hr_spot,
            "lora_control_usd_ondemand": h * usd_per_hr_ondemand,
            "numerics_control_runs": 3, "numerics_control_h": numerics_h,
            "numerics_control_usd_spot": numerics_h * usd_per_hr_spot,
            "ratio": h / max(numerics_h, 1e-9), "steps": steps}


RECONCILIATION = """
  THIS TABLE CONTRADICTS scripts/azureml_backend.py's MEMORY_FITS NOTE, ON PURPOSE.

  That note concludes:
      7B full FT, bf16, Adam fp32 states          ~112 GB + 14 GB ref  -> DOES NOT FIT
      7B full FT + 8-bit Adam + grad checkpointing ~70 GB + 14 GB ref  -> STILL DOES NOT FIT
      7B LoRA (r=16), frozen base                  ~14 GB + 14 GB ref  -> FITS
      7B full FT, ZeRO-3 across 2x A100-80         ~63 GB/GPU          -> FITS
  and therefore routes 7B to LoRA (which it correctly says breaks comparability with the frozen
  grid's grad-norm and KL series) or to a 2-GPU NC48ads SKU.

  Both of its "does not fit" rows are right about their own configuration and wrong about the
  best available one, for two separable reasons:

  1. IT PRICES AMP, NOT PURE bf16. "bf16, Adam fp32 states" is `TrainingArguments(bf16=True)`:
     fp32 master weights and fp32 gradients, with bf16 only inside the ops. That is 30.5 + 30.5
     GB at 7B where `model_init_kwargs={"dtype": "bfloat16"}` is 15.2 + 15.2. The difference is
     ~30 GB and it is the entire gap between its 70 GB row and this module's 68.5 GB row once the
     reference is counted the same way. Both files say "bf16"; they mean different things.
  2. IT TREATS THE 14 GB REFERENCE AS IMMOVABLE. It is not. `accelerate.cpu_offload` streams the
     frozen reference from host memory -- same weights, same KL, same units for the `kl` series,
     ~0.6 s per step at 7B over a gen4 link. It is an EXACT change and it is the single cheapest
     15 GB in the table.

  Applying both gives 53 GB peak for a FULL FINETUNE at 7B on ONE A100-80, which changes the
  recommendation the note makes:
      * LoRA is not required, so the 27 matched LoRA controls (27.6 h A100 at 200 steps/run,
        against 2.7 h for the numerics control the recommended stack owes instead) are not owed.
      * ZeRO-3 on 2x A100 is not required, so the NC48ads SKU and its quota request are not
        needed either.
      * The grad-norm and KL series stay over the full parameter set, in the same units as
        experiments/phase2/phase2_grid.json -- which is the property the note itself identifies
        as the one LoRA destroys.

  WHICH FILE TO BELIEVE. Neither, at the margin: both are planning models. But the disagreement
  is not a matter of taste -- it is two specific, checkable modelling choices, and this module's
  choices are the ones anchored to runs that actually happened (`validate()`). The 53 GB figure
  has 27 GB of headroom and survives the pessimistic activation constant (53.5 GB at ACT_K=21),
  so it is a claim. Settle it for good with a 5-step pilot that prints
  torch.cuda.max_memory_allocated() -- ~$0.10 of spot A100 -- before committing to the 7B protocol.
"""


def comparability_report(config_name: str, steps: int = 200) -> str:
    c = CONFIGS[config_name]
    k = lora_control_cost(steps=steps)
    L, bar = [], "=" * 104
    L.append(bar)
    L.append("COMPARABILITY COST OF %s AGAINST THE FROZEN fp32 FULL-FINETUNE 1.5B/3B RESULTS"
             % config_name)
    L.append(bar)
    exact, numerics, geometry = [], [], []
    if c["grad_checkpointing"]:
        exact.append("gradient checkpointing (recompute; identical gradients)")
    if c["ref_device"] == "cpu":
        exact.append("reference offload to CPU (same weights, same KL, different device)")
    if c["dtype"] != "float32":
        numerics.append("pure %s weights/grads (fp32 -> %s)" % (c["dtype"], c["dtype"]))
    if c["optim"] not in ("adamw_torch", "adamw_torch_fused"):
        numerics.append("optimizer %s (quantized moments)" % c["optim"])
    if c["lora_rank"]:
        geometry.append("LoRA r=%d: the update is confined to a rank-%d subspace and the base "
                        "weights never move" % (c["lora_rank"], c["lora_rank"]))
    L.append("  EXACT (comparability cost ZERO, price is time only):")
    L.append("    " + ("\n    ".join(exact) if exact else "(none)"))
    L.append("  NUMERICS (not exact; ONE control tests them together):")
    L.append("    " + ("\n    ".join(numerics) if numerics else "(none)"))
    L.append("  GEOMETRY (not comparable without matched controls at every scale):")
    L.append("    " + ("\n    ".join(geometry) if geometry else "(none)"))
    L.append("")
    if geometry:
        L.append("  REQUIRED CONTROLS: %d matched LoRA runs (21 x 1.5B + 6 x 3B, same seeds, same"
                 % k["lora_control_runs"])
        L.append("    cells as phase2_grid.json / phase2_qwen3b.json) = %.1f h A100 = $%.0f spot "
                 "/ $%.0f on-demand, AT %d STEPS/RUN." % (
                     k["lora_control_h"], k["lora_control_usd_spot"],
                     k["lora_control_usd_ondemand"], k["steps"]))
        L.append("    Without them the 7B LoRA number cannot be plotted on the same axis as the")
        L.append("    frozen results, and a scale claim is exactly what the 7B run is for.")
    else:
        L.append("  REQUIRED CONTROLS: %d runs -- re-run ONE frozen 1.5B cell (3 seeds) under this"
                 % k["numerics_control_runs"])
        L.append("    stack and check the event dating does not move. %.1f h A100 = $%.2f spot, "
                 "AT %d STEPS/RUN." % (k["numerics_control_h"], k["numerics_control_usd_spot"],
                                       k["steps"]))
        L.append("    Full-finetune geometry is preserved, so no matched LoRA grid is owed.")
    L.append("")
    # Hours and dollars are BOTH linear in `steps`, so an (h, $) pair quoted without its step
    # count is quotable in halves: (2.7 h, $1.81) at 200 steps and (2.0 h, $1.36) at 150 are the
    # only two pairs this project has printed, and a writeup already crossed them into a
    # (2.7 h, $1.36) that no step count produces. The step count now rides with the numbers.
    L.append("  For contrast: the LoRA path would owe %.0fx more control compute (%.1f h vs %.1f h "
             "at %d steps/run)."
             % (k["ratio"], k["lora_control_h"], k["numerics_control_h"], k["steps"]))
    L.append("  This is the argument for the boring stack. LoRA is the cheaper RUN and by far the")
    L.append("  more expensive RESULT.")
    L.append(bar)
    return "\n".join(L)


# ---- the docstrings are part of the model, so they are checked like the rest of it -------------
def validate_prose(verbose: bool = True) -> bool:
    """Recompute every quantitative claim in this module's docstring and in RECONCILIATION FROM
    THE CODE, and compare.

    This exists because three of them were wrong at once, in the same file, about the same two
    quantities: the docstring said the recommended stack "fits 7B in ~57 GB, with ~23 GB of
    headroom" and was "a ~15x reduction" while `memory_breakdown` returned 53.3 GB / 26.7 GB and
    `lora_control_cost()['ratio']` was 10.34; and RECONCILIATION said "the 27 matched LoRA
    controls (~21 h A100)" while `comparability_report` printed 27.6 h for the same 27 runs.
    A reader gets the prose. `validate()` checked the model against observed runs and nothing
    checked the prose against the model.

    Every claim is pulled OUT OF the docstring text by regex rather than restated as a literal
    here, which would only move the drift one function down."""
    import re as _re
    doc = _re.sub(r"\s+", " ", (__doc__ or "") + " " + RECONCILIATION)
    checks, ok = [], True

    def _num(pattern, label):
        m = _re.search(pattern, doc)
        if not m:
            raise AssertionError("prose claim %r no longer parses -- validate_prose is checking "
                                 "a sentence that has been rewritten" % label)
        return float(m.group(1))

    def _chk(label, claimed, actual, tol, unit=""):
        nonlocal ok
        good = abs(claimed - actual) <= tol
        ok &= good
        checks.append("  %-44s prose %8.4g%-5s model %8.4g%-5s  %s"
                      % (label, claimed, unit, actual, unit, "OK" if good else "CONTRADICTS"))

    def _bd(name, **over):
        return memory_breakdown(7.616, **dict({k: v for k, v in CONFIGS[name].items()
                                               if k != "note"}, **over))

    rec, pess = _bd("bf16-8bit-gc-refcpu"), _bd("bf16-8bit-gc-refcpu", act_k=ACT_K_THEORY)
    gpu_ref, fp32 = _bd("bf16-8bit-gc"), _bd("fp32-full")
    k = lora_control_cost()

    # -- the headline recommendation ------------------------------------------------------------
    _chk("recommended stack peak",
         _num(r"fits 7B in ~(\d+) GB", "57"), rec["peak_gb"], 0.6, " GB")
    _chk("headroom on an 80 GB A100",
         _num(r"with ~(\d+) GB of headroom", "23"), 80.0 - rec["peak_gb"], 0.6, " GB")
    _chk("control-compute reduction",
         _num(r"a ~(\d+)x reduction", "15"), k["ratio"], 0.5, "x")
    _chk("LoRA control hours (docstring)",
         _num(r"prices that at ([\d.]+) h of A100", "27"), k["lora_control_h"], 0.06, " h")
    _chk("steps the LoRA hours are quoted at",
         _num(r"h of A100 at (\d+) steps/run", "steps"), k["steps"], 0.0)

    # -- the fp32 bug this module exists to fix -------------------------------------------------
    _chk("fp32 GRPO bytes/param", _num(r"= (\d+) B/param", "20"),
         fp32["bytes_per_param_states"], 0.01, " B")
    _chk("fp32 7B persistent state",
         _num(r"that is (\d+) GB of persistent state", "152"), fp32["states_gb"], 1.0, " GB")
    # AMP is not a CONFIGS entry (it is never the right answer), so its two numbers are checked
    # against the definition: fp32 master weights + fp32 grads + fp32 Adam, reference on top.
    amp_bpp = _num(r"That is (\d+) B/param of TRAINABLE state", "16")
    _chk("AMP trainable B/param", amp_bpp, 4 + 4 + 8, 0.01, " B")
    _chk("AMP trainable state at 7B",
         _num(r"of TRAINABLE state = (\d+) GB at 7B", "122"), amp_bpp * 7.616, 0.6, " GB")
    _chk("AMP + fp32 ref == the fp32 bug", _num(r"the same (\d+) B/param = \d+ GB the bug", "20"),
         fp32["bytes_per_param_states"], 0.01, " B")
    bf16_full = _bd("bf16-full")
    _chk("pure bf16 trainable B/param",
         _num(r"all bf16 -> (\d+) B/param of trainable state", "8"),
         (bf16_full["states_gb"] - bf16_full["ref_gb"]) * 1e9 / (7.616 * 1e9), 0.01, " B")
    _chk("pure bf16 with bf16 ref, B/param",
         _num(r"reference makes it (\d+) B/param", "10"), bf16_full["bytes_per_param_states"],
         0.01, " B")
    _chk("pure bf16 with bf16 ref, GB at 7B",
         _num(r"B/param = (\d+) GB all in", "76"), bf16_full["states_gb"], 0.6, " GB")
    _chk("headroom in the closing caveat",
         _num(r"fits in 80 GB with (\d+) GB headroom", "27"), 80.0 - rec["peak_gb"], 0.6, " GB")

    # -- RECONCILIATION's own arithmetic --------------------------------------------------------
    _chk("bf16 weights at 7B", _num(r"where `model_init_kwargs=\{\"dtype\": \"bfloat16\"\}` is "
                                    r"([\d.]+) \+", "15.2"), 7.616 * 2, 0.05, " GB")
    _chk("AMP master weights at 7B", _num(r"That is ([\d.]+) \+ [\d.]+ GB at 7B", "30.5"),
         7.616 * 4, 0.05, " GB")
    _chk("this module's row with ref on GPU",
         _num(r"this module's ([\d.]+) GB row", "68.5"), gpu_ref["peak_gb"], 0.1, " GB")
    _chk("the 15 GB the reference offload buys",
         _num(r"single cheapest (\d+) GB in the table", "15"), gpu_ref["ref_gb"], 0.3, " GB")
    _chk("full-finetune 7B peak on one A100",
         _num(r"gives (\d+) GB peak for a FULL FINETUNE", "53"), rec["peak_gb"], 0.6, " GB")
    _chk("LoRA control hours (RECONCILIATION)",
         _num(r"27 matched LoRA controls \(([\d.]+) h A100", "27.6"), k["lora_control_h"],
         0.06, " h")
    _chk("numerics control hours (RECONCILIATION)",
         _num(r"against ([\d.]+) h for the numerics control", "2.7"), k["numerics_control_h"],
         0.06, " h")
    _chk("headroom quoted in RECONCILIATION",
         _num(r"figure has (\d+) GB of headroom", "27"), 80.0 - rec["peak_gb"], 0.6, " GB")
    _chk("pessimistic ACT_K peak",
         _num(r"activation constant \(([\d.]+) GB at ACT_K=21\)", "53.5"), pess["peak_gb"],
         0.06, " GB")

    if verbose:
        print("MODEL_MEMORY PROSE vs MODEL")
        print("\n".join(checks))
        print("  verdict: %s" % ("every quoted figure is the one the code produces" if ok else
                                 "THE PROSE CONTRADICTS THE MODEL -- fix the prose or the model"))
    return bool(ok)


if __name__ == "__main__":                                                  # pragma: no cover
    import sys as _sys
    print(memory_table())
    _ok = validate(verbose=True) & validate_prose(verbose=True)
    _sys.exit(0 if _ok else 1)
