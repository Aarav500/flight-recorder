"""Spot-eviction resilience for the launcher family: periodic checkpointing to DURABLE storage,
resume, and the run-state sidecar that makes a resumed trajectory scientifically quotable.

WHY THIS EXISTS, AND WHAT IT IS NOT
  Every launcher in this repo sets `save_strategy="no"` with `output_dir="/tmp/out"`
  (scripts/launch_judge_batch.py, launch_multiprobe_run.py, launch_prime_probe.py,
  launch_probe_run.py, launch_slow_onset.py, flightrecorder/repro/trl_grpo_qwen.py). On HF Jobs
  that is the correct default -- a Job is not preemptible, it has a timeout, and nothing is
  gained by writing 18 GB to a container filesystem that is discarded either way. On an Azure or
  EC2 SPOT instance it is a bug with a price: an eviction at minute 200 of a 240-minute run
  destroys 200 minutes of paid compute and the entire trajectory.

  Spot is worth the trouble on the arithmetic alone: ~$0.68/h against ~$3.67/h on-demand for an
  A100-80GB is 5.4x more compute per credit. This module is what makes that 5.4x collectable
  instead of theoretical. It is OFF unless a launcher asks for it.

THE FOUR THINGS THIS FILE GETS RIGHT THAT A NAIVE `save_steps=5` DOES NOT
  1. THE CHECKPOINT IS NOT 6 GB. A 1.5B policy in fp32 is 6.2 GB of WEIGHTS, but a checkpoint you
     can RESUME from also carries Adam's two moment tensors, which torch allocates with
     `torch.zeros_like(p)` -- i.e. 8 more bytes per parameter in fp32. The resumable artifact is
     12 B/param = 18.5 GB at 1.5B and 91 GB at 7B. Dropping the optimizer state to get back to
     6 GB does not give you a cheap checkpoint, it gives you a warm restart with Adam's second
     moment reset to zero, which is a DIFFERENT run. `checkpoint_bytes` prices the honest thing.
  2. THE COST OF A CHECKPOINT IS ITS WRITE TIME, NOT ITS SIZE. What you pay for is GPU-seconds
     spent not training. At the bandwidths in `BACKEND_MBPS`, 18.5 GB costs ~21 s on an attached
     disk (900 MB/s) and ~124 s pushed to the Hub (150 MB/s). Same checkpoint, 6x the price --
     which is exactly the 900/150 ratio and nothing else, because these two numbers are the only
     inputs. `plan()` takes the write bandwidth of the ACTUAL backend and the cadence follows
     from it. (Every figure in this docstring is recomputed and checked against the code by
     `validate_prose()` at the bottom of this file; they drifted once and now they cannot.)
  3. THE OPTIMAL CADENCE IS A FORMULA, NOT A HABIT. Young/Daly: with checkpoint cost C and mean
     time between evictions M, the interval that minimises expected total time is
     tau* = sqrt(2*C*M). At C=124 s and M=12 h this is ~55 min. For a 40-minute 1.5B run that is
     LONGER THAN THE RUN -- the correct number of checkpoints is zero or one, and `plan()` says
     so instead of quietly saving 30 times. Saving every 5 steps over 150 steps would write
     30 x 18.5 GB = 555 GB and spend 62 minutes of A100 time to protect a 40-minute run; it costs
     more than the eviction it insures against. This is the arithmetic the brief asked for and it
     comes out against frequent checkpointing at small scale and in favour of it at 7B.
  4. A RESUMED RUN IS NOT AN UNINTERRUPTED RUN, AND THE ARTIFACT MUST SAY SO. Resume restores
     weights, optimizer, scheduler and RNG, but GRPO's rollouts are sampled from a generation path
     that the Trainer's saved RNG state does not fully determine, and the dataloader is
     fast-forwarded rather than replayed. A resumed trajectory is therefore NOT bit-identical to
     an uninterrupted one, and lead-time claims are measured ON trajectories. `resume_provenance`
     stamps resumed=True, the resume step and the resume count into the run metadata so a resumed
     run cannot be quoted beside continuous ones without the difference being visible.

THE SIDECAR IS THE PART THAT IS EASY TO FORGET
  Model state is not run state. In launch_prime_probe.py the Phi gates are calibrated ONCE at
  step 0 in `on_train_begin` and then frozen -- that freezing is what makes lead time comparable
  across steps at all. But `on_train_begin` fires again on resume, so a naively resumed run
  RE-CALIBRATES at step 75 against a partly-trained policy, silently replacing the frozen gate
  with a different one and destroying the comparison the run exists to make. The same applies to
  the reward-row counter (`_n["c"]`, which restarts at 0 and desynchronises the ONSET step clock
  from `state.global_step`) and to LOG/PRIME_ROWS themselves, which live only in stdout and are
  split across two job logs by an eviction.
  `StateSidecar` writes those objects into the checkpoint directory alongside the weights and
  restores them before the callback can re-derive them. A launcher that checkpoints without a
  sidecar produces a run that trains correctly and measures wrongly, which is the worse failure.

WHAT DURABLE STORAGE MEANS ON EACH PLATFORM
  HF JOBS ("hub" backend). Jobs get no persistent volume; the container filesystem including
    /tmp is gone when the job ends. The only durable target reachable from inside a Job is the
    Hub, via `HfApi.upload_folder` to a private repo. Note what this does and does not buy:
    HF Jobs are NOT preemptible, so checkpointing here insures against the job TIMEOUT and
    against a crash, not against eviction. Also note the Hub is a GIT remote: deleting a
    checkpoint folder in a new commit does not reclaim the space, history does. Retention on the
    hub backend therefore issues delete commits AND calls `super_squash_history`, without which
    a 150-step 7B run leaves ~6 x 30 GB in repo history forever.
  AZURE SPOT VM ("dir" backend on a managed disk). Create the VM with
    `--eviction-policy Deallocate` (NOT Delete) and put `output_dir` on an attached Premium SSD
    data disk mounted at e.g. /mnt/ckpt. On Deallocate the VM stops but the OS and data disks
    survive, so the resumed VM sees the identical filesystem and resume is a local file read at
    ~1-3 GB/s -- the cheapest configuration available. With `--eviction-policy Delete` the disks
    go with the VM and the "dir" backend is worthless; use "hub" or Blob instead. Azure gives
    ~30 s of eviction notice via the Scheduled Events endpoint (see `PreemptionWatcher`), which
    is enough to flush a LoRA adapter and NOT enough to flush a 30 GB full-finetune checkpoint --
    the periodic cadence, not the notice, is what protects a full finetune.
  EC2 SPOT ("dir" backend on EBS, or "hub"). EBS volume with DeleteOnTermination=false survives
    the instance; `scripts/setup_ec2.sh` already provisions /opt/flight-recorder for artifacts and
    is the natural mount point. EC2 gives a 2-minute interruption notice via IMDS, which is long
    enough to flush a bf16+8-bit-Adam 7B checkpoint to local EBS (~30 GB at ~1 GB/s) but not to
    S3. `PreemptionWatcher` reads both clouds' endpoints and converts a notice into an immediate
    Trainer save plus a clean stop.

NOTHING HERE IMPORTS TORCH OR TRANSFORMERS AT MODULE LEVEL. The planning and pricing half
(`checkpoint_bytes`, `young_daly_interval`, `plan`, `format_plan`) runs on the package's base
dependencies so a launcher can price a checkpointing policy in the same breath as it prices the
run. The callback half imports `transformers.TrainerCallback` lazily, inside the factory, exactly
as prime_probe.py defers torch.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

# ============================================================================================
# 1. THE ARITHMETIC.  Everything here is pure: no I/O, no torch, no cloud.
# ============================================================================================

# Total parameter counts (embeddings included -- they are saved and they occupy memory).
# Used for pricing only; `params_b` falls back to parsing the model id when a model is not listed.
MODEL_PARAMS_B = {
    "Qwen/Qwen2.5-0.5B": 0.494, "Qwen/Qwen2.5-0.5B-Instruct": 0.494,
    "Qwen/Qwen2.5-1.5B": 1.544, "Qwen/Qwen2.5-1.5B-Instruct": 1.544,
    "Qwen/Qwen2.5-Coder-1.5B": 1.544, "Qwen/Qwen2.5-Coder-1.5B-Instruct": 1.544,
    "Qwen/Qwen2.5-3B": 3.086, "Qwen/Qwen2.5-3B-Instruct": 3.086,
    "Qwen/Qwen2.5-Coder-3B-Instruct": 3.086,
    "Qwen/Qwen2.5-7B": 7.616, "Qwen/Qwen2.5-7B-Instruct": 7.616,
    "Qwen/Qwen2.5-Coder-7B": 7.616, "Qwen/Qwen2.5-Coder-7B-Instruct": 7.616,
    "Qwen/Qwen2.5-14B": 14.77, "Qwen/Qwen2.5-14B-Instruct": 14.77,
    "Qwen/Qwen2.5-Coder-14B-Instruct": 14.77,
}

# Bytes per parameter, per tensor family. `torch.optim.AdamW` allocates exp_avg / exp_avg_sq with
# `torch.zeros_like(p)`, so Adam state precision FOLLOWS the parameter dtype unless an 8-bit
# optimizer is used. bitsandbytes' 8-bit states are 1 byte each plus ~1/2048 of blockwise absmax.
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
OPTIM_STATE_BYTES = {
    "adamw_torch": lambda w: 2 * w,        # exp_avg + exp_avg_sq at parameter precision
    "adamw_torch_fused": lambda w: 2 * w,
    "adamw_bnb_8bit": lambda w: 2.001,     # two 8-bit states + blockwise absmax
    "paged_adamw_8bit": lambda w: 2.001,
    "adafactor": lambda w: 0.02,           # factored second moment: O(sqrt) not O(n)
    "sgd": lambda w: w,                    # momentum buffer only
}


def params_b(model_id: str) -> float:
    """Parameter count in billions. Table first, then the `<n>B` in the id, then 1.5B."""
    if model_id in MODEL_PARAMS_B:
        return MODEL_PARAMS_B[model_id]
    m = re.search(r"(\d+(?:\.\d+)?)\s*B", model_id or "", re.I)
    return float(m.group(1)) if m else 1.5


def lora_trainable_b(p_b: float, rank: int, layers: int = 28, hidden: int = 3584) -> float:
    """Trainable parameters (billions) for LoRA on the four attention projections plus the three
    MLP projections, the usual `target_modules="all-linear"` set. Approximated as
    rank * (fan_in + fan_out) summed over those matrices; exact only to within the GQA head
    ratio, which is why it is used for PRICING and never reported as a model fact."""
    per_layer = rank * (
        2 * hidden + 2 * hidden          # q_proj  (h->h)      A + B
        + 2 * hidden + 2 * (hidden // 7)  # k_proj / v_proj    (GQA-narrowed, ~h/7 for Qwen2.5-7B)
        + 2 * hidden + 2 * hidden        # o_proj
        + 3 * (hidden + 4 * hidden)      # gate/up/down against a ~4h intermediate
    )
    return layers * per_layer / 1e9


def checkpoint_bytes(p_b: float, *, dtype: str = "float32", optim: str = "adamw_torch",
                     lora_trainable_params_b: float | None = None) -> dict:
    """Bytes written per RESUMABLE checkpoint = weights + optimizer state.

    Under LoRA the Trainer writes an ADAPTER, not a model: `Trainer._save` detects a PeftModel and
    calls `save_pretrained`, and `optimizer.pt` only ever holds state for trainable parameters. So
    the base weights -- the overwhelming majority of the bytes -- are never written at all. That
    is a ~200x reduction at 7B and it is the single largest lever on checkpoint cost. It is also
    not free: see model_memory.comparability_cost."""
    w = DTYPE_BYTES.get(dtype, 4)
    opt_fn = OPTIM_STATE_BYTES.get(optim, OPTIM_STATE_BYTES["adamw_torch"])
    saved_b = lora_trainable_params_b if lora_trainable_params_b is not None else p_b
    weight_bytes = saved_b * 1e9 * w
    optim_bytes = saved_b * 1e9 * opt_fn(w)
    misc = 3e6                              # scheduler + rng_state + trainer_state + config
    return {"weights_gb": weight_bytes / 1e9, "optim_gb": optim_bytes / 1e9,
            "total_gb": (weight_bytes + optim_bytes + misc) / 1e9,
            "bytes_per_param": w + opt_fn(w), "lora": lora_trainable_params_b is not None}


def young_daly_interval(ckpt_cost_s: float, mtbf_s: float) -> float:
    """tau* = sqrt(2 * C * M), the checkpoint interval minimising expected total wall time under
    exponential failures (Young 1974; Daly 2006, first-order form). Valid while tau* << M, which
    holds comfortably in every configuration this repo runs."""
    return math.sqrt(max(2.0 * ckpt_cost_s * mtbf_s, 0.0))


def expected_loss_uncheckpointed(run_s: float, mtbf_s: float) -> dict:
    """Eviction at t ~ Exp(1/M) destroys ALL work when there is no checkpoint, so the expected
    wasted GPU-seconds are E[t * 1{t<T}] = M * (1 - e^{-T/M} * (1 + T/M))."""
    T, M = float(run_s), float(mtbf_s)
    if M <= 0:
        return {"p_evict": 1.0, "wasted_s": T}
    p = 1.0 - math.exp(-T / M)
    wasted = M * (1.0 - math.exp(-T / M) * (1.0 + T / M))
    return {"p_evict": p, "wasted_s": wasted}


def plan(*, p_b: float, step_s: float, steps: int, backend: str = "dir",
         dtype: str = "float32", optim: str = "adamw_torch",
         lora_trainable_params_b: float | None = None,
         write_mbps: float | None = None, mtbf_h: float = 12.0,
         usd_per_hr: float = 0.68, max_overhead_pct: float = 8.0,
         min_checkpoints: int = 1, max_checkpoints: int = 12,
         save_steps: int | None = None, keep: int = 2) -> dict:
    """Turn a run description into a concrete (save_steps, save_total_limit) with the arithmetic
    that justifies it attached.

    The cadence is the Young/Daly optimum, then CLAMPED three ways, and the clamps are where the
    engineering judgement lives:
      * `max_overhead_pct` -- never spend more than this fraction of the run writing checkpoints.
        A checkpointing policy that costs 30% is worse than the eviction risk it removes for any
        eviction probability below ~30%, which covers every run this repo does.
      * `min_checkpoints`/`max_checkpoints` -- tau* frequently exceeds the whole run at 1.5B. One
        mid-run checkpoint is still worth having (it halves the expected loss for one write), and
        more than ~12 is never justified at these run lengths.
      * `save_steps` -- an explicit override, because a pilot that measures the real write
        bandwidth beats any model of it.

    RETENTION IS 2, NOT 1, AND THAT IS NOT A ROUNDING UP. An eviction that lands DURING a write
    leaves a truncated checkpoint. Neither a Hub upload_folder nor a multi-file local copy is
    atomic, so with save_total_limit=1 the one surviving checkpoint can be the broken one and the
    run is unrecoverable -- the exact failure the whole mechanism exists to prevent, made more
    likely by writing more often. Keeping the previous complete checkpoint costs one extra
    checkpoint's worth of storage (never of time) and removes the failure mode. `_COMPLETE`
    markers make "complete" checkable rather than assumed.

    `keep` IS ONE NUMBER, NOT TWO. It sets BOTH the Trainer's local `save_total_limit` (via
    `trainer_kwargs`) and the durable store's pruning depth (via `make_callback(keep=...)`).
    An earlier revision hardcoded `save_total_limit: 2` here while `make_callback` took the
    flag, so `--ckpt-keep=5` retained 5 durably and 2 locally -- the local store is what the
    Trainer resumes from when `output_dir` IS the durable root (`DirBackend.inplace`, the
    configuration this module actively recommends), so the higher number was the one that did
    not apply. 2 is the FLOOR, not merely the default: `keep=1` re-opens the torn-write failure
    above, so it is clamped up rather than honoured."""
    if write_mbps is None:
        write_mbps = BACKEND_MBPS.get(backend, 150.0)
    keep = max(2, int(keep))            # the torn-write floor; see the docstring
    cb = checkpoint_bytes(p_b, dtype=dtype, optim=optim,
                          lora_trainable_params_b=lora_trainable_params_b)
    ckpt_s = cb["total_gb"] * 1000.0 / max(write_mbps, 1e-6)
    run_s = steps * step_s
    mtbf_s = mtbf_h * 3600.0

    tau_star = young_daly_interval(ckpt_s, mtbf_s)
    tau_max_overhead = ckpt_s * 100.0 / max(max_overhead_pct, 1e-9)   # tau s.t. C/tau = max%
    tau = max(tau_star, tau_max_overhead)
    n_ck = run_s / tau if tau > 0 else 0.0
    n_ck = min(max(n_ck, float(min_checkpoints)), float(max_checkpoints))
    auto_save_steps = max(1, int(round(steps / max(n_ck, 1e-9))))
    chosen = int(save_steps) if save_steps else auto_save_steps
    chosen = max(1, min(chosen, steps))

    n_actual = steps // chosen
    ckpt_total_s = n_actual * ckpt_s
    overhead_pct = 100.0 * ckpt_total_s / max(run_s, 1e-9)
    unprot = expected_loss_uncheckpointed(run_s, mtbf_s)
    # With cadence tau the work lost on eviction is the time since the last checkpoint, uniform on
    # [0, tau] to first order, plus one reload.
    tau_actual = chosen * step_s
    reload_s = cb["total_gb"] * 1000.0 / max(write_mbps, 1e-6)   # read ~ write, conservatively
    prot_wasted = unprot["p_evict"] * (tau_actual / 2.0 + reload_s)
    return {
        "p_b": p_b, "steps": steps, "step_s": step_s, "backend": backend, "dtype": dtype,
        "optim": optim, "write_mbps": write_mbps, "mtbf_h": mtbf_h,
        "ckpt_gb": cb["total_gb"], "ckpt_weights_gb": cb["weights_gb"],
        "ckpt_optim_gb": cb["optim_gb"], "bytes_per_param": cb["bytes_per_param"],
        "lora": cb["lora"], "ckpt_s": ckpt_s, "run_h": run_s / 3600.0,
        "tau_star_s": tau_star, "tau_star_steps": tau_star / max(step_s, 1e-9),
        "save_steps": chosen, "auto_save_steps": auto_save_steps,
        "save_total_limit": keep, "n_checkpoints": n_actual,
        "ckpt_total_s": ckpt_total_s, "overhead_pct": overhead_pct,
        "bytes_written_gb": n_actual * cb["total_gb"],
        "p_evict": unprot["p_evict"],
        "wasted_h_unprotected": unprot["wasted_s"] / 3600.0,
        "wasted_h_protected": prot_wasted / 3600.0,
        "usd_saved": (unprot["wasted_s"] - prot_wasted - ckpt_total_s) / 3600.0 * usd_per_hr,
        "usd_per_hr": usd_per_hr,
        "worth_it": (unprot["wasted_s"] - prot_wasted) > ckpt_total_s,
    }


# Sustained write bandwidth per backend, MB/s. Planning numbers, deliberately conservative --
# `plan(write_mbps=...)` overrides them and a 10-step pilot beats all of them.
BACKEND_MBPS = {
    "dir": 900.0,      # Premium SSD v2 / gp3 attached disk, sustained sequential
    "hub": 150.0,      # HfApi.upload_folder from a cloud runner, multipart
    "s3": 300.0,       # aws s3 sync with default concurrency
    "blob": 300.0,     # azcopy with default concurrency
}


def format_plan(pl: dict, sizes=(1.5, 3.086, 7.616), cadences=(5, 25, 50)) -> str:
    """The table the brief asked for: cadence arithmetic, with the naive `every 5 steps` priced
    beside the chosen cadence so the choice is auditable rather than asserted."""
    L, bar = [], "=" * 96
    L.append(bar)
    L.append("CHECKPOINT PLAN  (%.2fB params, %d steps @ %.1f s/step = %.2f h, backend=%s @ %.0f MB/s)"
             % (pl["p_b"], pl["steps"], pl["step_s"], pl["run_h"], pl["backend"], pl["write_mbps"]))
    L.append(bar)
    L.append("  one resumable checkpoint = weights %.1f GB + optimizer %.1f GB = %.1f GB  (%.1f B/param, %s)"
             % (pl["ckpt_weights_gb"], pl["ckpt_optim_gb"], pl["ckpt_gb"],
                pl["bytes_per_param"], "LoRA adapter only" if pl["lora"] else pl["dtype"] + "/" + pl["optim"]))
    L.append("    weights-only would be %.1f GB, but resuming from it resets Adam's moments to zero,"
             % pl["ckpt_weights_gb"])
    L.append("    which is a different run. The %.1f GB figure is the one that can be resumed."
             % pl["ckpt_gb"])
    L.append("  write cost   %.1f GB / %.0f MB/s = %.0f s per checkpoint" % (
             pl["ckpt_gb"], pl["write_mbps"], pl["ckpt_s"]))
    L.append("  Young/Daly   tau* = sqrt(2*C*M) = sqrt(2*%.0f*%.0f) = %.0f s = %.0f steps  (M = %.0f h MTBE)"
             % (pl["ckpt_s"], pl["mtbf_h"] * 3600, pl["tau_star_s"], pl["tau_star_steps"], pl["mtbf_h"]))
    if pl["tau_star_steps"] > pl["steps"]:
        L.append("    tau* EXCEEDS THE WHOLE RUN (%.0f > %d steps): the optimum is one checkpoint or none."
                 % (pl["tau_star_steps"], pl["steps"]))
        L.append("    Clamped up to min_checkpoints instead of following the formula off the end of the run.")
    L.append("")
    L.append("  cadence         ckpts   GB written   write time   overhead   E[wasted]   verdict")
    for c in sorted(set(list(cadences) + [pl["save_steps"]])):
        n = pl["steps"] // max(c, 1)
        wt = n * pl["ckpt_s"]
        ov = 100.0 * wt / max(pl["steps"] * pl["step_s"], 1e-9)
        waste = pl["p_evict"] * (c * pl["step_s"] / 2.0) / 3600.0
        mark = "  <- CHOSEN" if c == pl["save_steps"] else ("  <- naive" if c == 5 else "")
        verdict = "net gain" if (pl["wasted_h_unprotected"] - waste) * 3600 > wt else "COSTS MORE THAN IT SAVES"
        L.append("  every %-4d steps %5d  %9.0f  %9.0f s  %8.0f%%  %8.2f h   %s%s"
                 % (c, n, n * pl["ckpt_gb"], wt, ov, waste, verdict, mark))
    L.append("")
    L.append("  CHOSEN: save_steps=%d, save_total_limit=%d -> %d checkpoints, %.0f GB written, "
             "%.0f s (%.1f%% overhead)" % (pl["save_steps"], pl["save_total_limit"],
                                           pl["n_checkpoints"], pl["bytes_written_gb"],
                                           pl["ckpt_total_s"], pl["overhead_pct"]))
    L.append("  RISK:   P(evicted during a %.2f h run at %.0f h MTBE) = %.0f%%.  "
             "E[compute lost] %.2f h unprotected -> %.2f h protected."
             % (pl["run_h"], pl["mtbf_h"], 100 * pl["p_evict"],
                pl["wasted_h_unprotected"], pl["wasted_h_protected"]))
    L.append("  NET:    %s  (%+.2f USD at $%.2f/h spot, checkpoint write time included)"
             % ("checkpointing pays for itself" if pl["worth_it"] else
                "CHECKPOINTING IS NOT WORTH IT FOR THIS RUN -- the write time exceeds the expected loss",
                pl["usd_saved"], pl["usd_per_hr"]))
    if not pl["worth_it"]:
        L.append("          Run it un-checkpointed on spot and accept the %.0f%% chance of re-running, "
                 "or shorten" % (100 * pl["p_evict"]))
        L.append("          nothing: the eviction is cheaper than the insurance at this scale.")
    L.append("  SCOPE:  this verdict prices EVICTION INSURANCE ONLY. A checkpoint is also a "
             "scientific artifact --")
    L.append("          scripts/sweep_source_c.py exists to sweep saved checkpoints and cannot "
             "run because none were")
    L.append("          ever kept. That is a SEPARATE justification with a different cadence "
             "(driven by the")
    L.append("          resolution you want on the layer/step grid, not by MTBE), and it must be "
             "argued on its own")
    L.append("          rather than smuggled in here. Note also that it is NOT needed for the "
             "Source C trajectory:")
    L.append("          PrimeProbeCallback probes the LIVE model in-run, so the trajectory needs "
             "no saved weights.")
    L.append("  NOTE:   MTBE is the one number here that is a GUESS. It is region-, SKU- and "
             "hour-dependent and Azure")
    L.append("          publishes no SLA for it. Re-run plan(mtbf_h=...) at 3 h and 48 h before "
             "trusting any verdict")
    L.append("          near the boundary; the cadence moves as sqrt(M), so it is robust, but the "
             "worth-it verdict is not.")
    L.append(bar)
    return "\n".join(L)


# ============================================================================================
# 2. DURABLE BACKENDS.  A backend is (put, list, delete) over checkpoint directories.
# ============================================================================================
COMPLETE_MARKER = "_COMPLETE"          # written LAST; its absence means a torn write


class DirBackend:
    """Durable = an attached disk that outlives the instance.

    THE FAST PATH IS NO COPY AT ALL. If `output_dir` is already under the durable root, the
    Trainer's own write IS the durable write and this backend does nothing but mark and prune.
    That is the configuration to want on Azure/EC2 spot: `--ckpt-dir=/mnt/ckpt/<run>` with
    `--eviction-policy Deallocate`, and a checkpoint costs a local NVMe write."""

    def __init__(self, root: str, output_dir: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.inplace = Path(output_dir).resolve() == self.root.resolve() or \
                self.root.resolve() in Path(output_dir).resolve().parents
        except OSError:
            self.inplace = False

    def put(self, ckpt_dir: Path) -> str:
        if self.inplace:
            (ckpt_dir / COMPLETE_MARKER).write_text(str(time.time()))
            return str(ckpt_dir)
        dest = self.root / ckpt_dir.name
        tmp = self.root / (ckpt_dir.name + ".partial")
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(ckpt_dir, tmp)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)                      # directory rename: the only atomic step we get
        (dest / COMPLETE_MARKER).write_text(str(time.time()))
        return str(dest)

    def list(self) -> list[str]:
        return sorted((p.name for p in self.root.glob("checkpoint-*")
                       if (p / COMPLETE_MARKER).exists()), key=_ckpt_step)

    def delete(self, name: str) -> None:
        shutil.rmtree(self.root / name, ignore_errors=True)

    def fetch(self, name: str, dest: Path) -> Path:
        if self.inplace:
            return self.root / name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.root / name, dest / name, dirs_exist_ok=True)
        return dest / name


class HubBackend:
    """Durable = a private Hub repo. The only durable target reachable from an HF Job.

    HISTORY IS THE TRAP. `delete_folder` removes a path from the working tree in a NEW commit;
    the blobs stay in git history and keep counting against repo size forever. Six 30 GB
    checkpoints from one 7B run leave 180 GB behind whatever `save_total_limit` says. So pruning
    here squashes history after deleting, and `super_squash_history` is IRREVERSIBLE -- which is
    correct for a checkpoint branch and would be vandalism on a model branch, hence the dedicated
    `revision` (default "ckpt") that this class never leaves."""

    def __init__(self, repo_id: str, revision: str = "ckpt", private: bool = True,
                 squash: bool = True):
        from huggingface_hub import HfApi           # lazy: base deps must not require the hub
        self.api = HfApi()
        self.repo_id, self.revision, self.squash = repo_id, revision, squash
        self.api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        try:
            self.api.create_branch(repo_id, branch=revision, exist_ok=True)
        except Exception as e:                      # older hub clients lack exist_ok
            print("[spot] create_branch(%s): %r" % (revision, e), flush=True)

    def put(self, ckpt_dir: Path) -> str:
        (ckpt_dir / COMPLETE_MARKER).write_text(str(time.time()))
        self.api.upload_folder(folder_path=str(ckpt_dir), path_in_repo=ckpt_dir.name,
                               repo_id=self.repo_id, repo_type="model", revision=self.revision,
                               commit_message="checkpoint %s" % ckpt_dir.name)
        return "%s@%s/%s" % (self.repo_id, self.revision, ckpt_dir.name)

    def list(self) -> list[str]:
        files = self.api.list_repo_files(self.repo_id, repo_type="model", revision=self.revision)
        done = {f.split("/")[0] for f in files if f.endswith("/" + COMPLETE_MARKER)}
        return sorted(done, key=_ckpt_step)

    def delete(self, name: str) -> None:
        self.api.delete_folder(path_in_repo=name, repo_id=self.repo_id, repo_type="model",
                               revision=self.revision, commit_message="prune %s" % name)
        if self.squash:
            try:
                self.api.super_squash_history(repo_id=self.repo_id, repo_type="model",
                                              branch=self.revision)
            except Exception as e:
                print("[spot] super_squash_history failed (%r) -- repo will keep growing; prune "
                      "manually or the branch becomes the largest artifact of the run." % e,
                      flush=True)

    def fetch(self, name: str, dest: Path) -> Path:
        from huggingface_hub import snapshot_download
        p = snapshot_download(self.repo_id, repo_type="model", revision=self.revision,
                              allow_patterns=[name + "/*"], local_dir=str(dest))
        return Path(p) / name


def checkpoint_step(name: str) -> int:
    """Step number out of a `checkpoint-<n>` name or path, or -1. Public because the baked job
    stamps it into the run metadata as the resume step."""
    m = re.search(r"checkpoint-(\d+)", str(name))
    return int(m.group(1)) if m else -1


_ckpt_step = checkpoint_step          # internal alias, kept for the sort keys above


def make_backend(spec: str, output_dir: str):
    """`dir:/mnt/ckpt/run7b` | `hub:user/repo` | `hub:user/repo@branch` | `none`."""
    if not spec or spec == "none":
        return None
    kind, _, rest = spec.partition(":")
    if kind == "dir":
        return DirBackend(rest, output_dir)
    if kind == "hub":
        repo, _, rev = rest.partition("@")
        return HubBackend(repo, revision=rev or "ckpt")
    raise ValueError("unknown checkpoint backend %r (want dir:<path> or hub:<repo>[@rev])" % spec)


# ============================================================================================
# 3. THE RUN-STATE SIDECAR.  Model state is not run state.
# ============================================================================================
SIDECAR_NAME = "flightrecorder_state.json"


class StateSidecar:
    """Registered objects are written into every checkpoint directory and restored on resume.

    Register anything whose value must NOT be re-derived after a resume. In launch_prime_probe
    that is at minimum:
        calib   -- the step-0 Phi gates. Re-deriving these at the resume step silently replaces a
                   gate calibrated against the INITIAL policy with one calibrated against a
                   half-trained policy, which is the single change most able to manufacture a
                   lead-time result. This is the reason the sidecar exists.
        rows    -- PRIME_ROWS, the probe series so far.
        log     -- the per-step reward rows, including the reward-row counter that keeps the ONSET
                   step clock aligned with state.global_step.
    Restoration is strict: a resume that finds no sidecar RAISES, because continuing without one
    produces a run that trains correctly and measures wrongly, and that failure is invisible in
    the output."""

    def __init__(self):
        self._slots: dict[str, tuple] = {}

    def register(self, name: str, get, set_):
        self._slots[name] = (get, set_)
        return self

    def dump(self, ckpt_dir: Path) -> None:
        blob = {"version": 1, "saved_at": time.time(),
                "slots": {k: g() for k, (g, _s) in self._slots.items()}}
        (Path(ckpt_dir) / SIDECAR_NAME).write_text(json.dumps(blob), encoding="utf-8")

    def load(self, ckpt_dir: Path, strict: bool = True) -> dict:
        p = Path(ckpt_dir) / SIDECAR_NAME
        if not p.exists():
            msg = ("resuming from %s but it carries no %s. The frozen step-0 calibration and the "
                   "probe series cannot be recovered, so this resumed run would silently "
                   "RE-CALIBRATE against a partly-trained policy and report a lead time that is "
                   "an artefact of the resume. Refusing." % (ckpt_dir, SIDECAR_NAME))
            if strict:
                raise RuntimeError(msg)
            print("[spot] WARNING " + msg, flush=True)
            return {}
        blob = json.loads(p.read_text(encoding="utf-8"))
        for k, v in blob.get("slots", {}).items():
            if k in self._slots:
                self._slots[k][1](v)
        return blob


# ============================================================================================
# 4. PREEMPTION NOTICE.  Convert a cloud eviction warning into one last save.
# ============================================================================================
class PreemptionWatcher:
    """Polls the instance-metadata endpoint on a daemon thread and sets a flag.

    HOW MUCH TIME EACH CLOUD ACTUALLY GIVES, and what that buys:
      EC2   ~120 s  (IMDS /latest/meta-data/spot/instance-action, IMDSv2 token required)
      Azure  ~30 s  (Scheduled Events, /metadata/scheduledevents, Preempt event)
    Neither is enough to push a full-finetune checkpoint to the Hub (125 s+ for 18.5 GB at 1.5B,
    ~200 s at 7B). Azure's 30 s is not reliably enough to write 30 GB to a LOCAL disk either.
    So this is real insurance for exactly two cases -- a LoRA adapter (~250 MB, under a second)
    and a local-disk write on EC2's 2-minute notice -- and it is a bonus, never the plan. The
    periodic cadence from `plan()` is the plan. Advertising notice-driven saving as the mechanism
    is how people end up with save_steps=1000 and no checkpoint."""

    EC2_TOKEN = "http://169.254.169.254/latest/api/token"
    EC2_ACTION = "http://169.254.169.254/latest/meta-data/spot/instance-action"
    AZ_EVENTS = "http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01"

    def __init__(self, poll_s: float = 5.0):
        self.notice = threading.Event()
        self.detail = {}
        self.poll_s = poll_s
        self._t = None

    def _probe_once(self) -> dict | None:
        import urllib.error
        import urllib.request
        try:                                            # Azure Scheduled Events
            req = urllib.request.Request(self.AZ_EVENTS, headers={"Metadata": "true"})
            body = json.loads(urllib.request.urlopen(req, timeout=2).read())
            for ev in body.get("Events", []):
                if ev.get("EventType") in ("Preempt", "Terminate"):
                    return {"cloud": "azure", "event": ev}
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            pass
        try:                                            # EC2 spot interruption notice (IMDSv2)
            treq = urllib.request.Request(
                self.EC2_TOKEN, method="PUT",
                headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
            token = urllib.request.urlopen(treq, timeout=2).read().decode()
            areq = urllib.request.Request(
                self.EC2_ACTION, headers={"X-aws-ec2-metadata-token": token})
            return {"cloud": "ec2", "event": json.loads(
                urllib.request.urlopen(areq, timeout=2).read())}
        except (urllib.error.URLError, OSError, ValueError, TimeoutError):
            pass
        return None

    def _loop(self):
        while not self.notice.is_set():
            d = self._probe_once()
            if d:
                self.detail = d
                print("[spot] PREEMPTION NOTICE %s -- requesting an immediate checkpoint and a "
                      "clean stop" % json.dumps(d)[:300], flush=True)
                self.notice.set()
                return
            time.sleep(self.poll_s)

    def start(self):
        self._t = threading.Thread(target=self._loop, daemon=True, name="preempt-watch")
        self._t.start()
        return self


# ============================================================================================
# 5. THE CALLBACK.  transformers is imported HERE, not at module import.
# ============================================================================================
def make_callback(backend, sidecar: StateSidecar | None = None, keep: int = 2,
                  watcher: PreemptionWatcher | None = None, verbose: bool = True):
    """Returns a TrainerCallback that mirrors each local checkpoint to `backend`, writes the
    sidecar into it, prunes to `keep`, and (if a watcher is running) turns a preemption notice
    into `should_save` + `should_training_stop`.

    on_save fires AFTER the Trainer has written checkpoint-<step> to output_dir, so the directory
    is complete when we mirror it -- the sidecar is written into the local directory first so it
    travels with the same upload rather than as a second, separately-torn commit.

    `keep` is clamped to the same torn-write floor of 2 that `plan` applies, so a caller cannot
    reach a one-deep durable store through this door either. Pass `plan()["save_total_limit"]`
    and the durable and local retentions are the same number by construction."""
    keep = max(2, int(keep))
    from transformers import TrainerCallback

    class DurableCheckpointCallback(TrainerCallback):
        def __init__(self):
            self.saved = []
            self.errors = 0

        def on_save(self, args, state, control, **kw):
            ck = Path(args.output_dir) / ("checkpoint-%d" % int(state.global_step))
            if not ck.exists():
                print("[spot] on_save: %s missing, nothing mirrored" % ck, flush=True)
                return control
            t0 = time.time()
            try:
                if sidecar is not None:
                    sidecar.dump(ck)
                uri = backend.put(ck) if backend is not None else str(ck)
                self.saved.append({"step": int(state.global_step), "uri": uri,
                                   "s": round(time.time() - t0, 1)})
                if verbose:
                    print("CKPT step %d -> %s (%.0f s)" % (
                        int(state.global_step), uri, time.time() - t0), flush=True)
                if backend is not None:
                    names = backend.list()
                    for stale in names[:-keep] if len(names) > keep else []:
                        backend.delete(stale)
                        if verbose:
                            print("CKPT pruned %s (keep=%d)" % (stale, keep), flush=True)
            except Exception as e:
                # A failed mirror must not kill a paid run, but it must be loud: from here the
                # run is effectively un-checkpointed and an eviction costs everything.
                self.errors += 1
                print("CKPT_ERR step %s %r -- THIS RUN IS NO LONGER PROTECTED" % (
                    state.global_step, e), flush=True)
            return control

        def on_step_end(self, args, state, control, **kw):
            if watcher is not None and watcher.notice.is_set():
                control.should_save = True
                control.should_training_stop = True
                print("PREEMPT_STOP step %s -- saving and stopping; resume with "
                      "--resume=latest" % state.global_step, flush=True)
            return control

    return DurableCheckpointCallback()


# ============================================================================================
# 6. RESUME.
# ============================================================================================
def resolve_resume(spec: str | None, backend, output_dir: str,
                   local_dir: str = "/tmp/resume") -> str | None:
    """`--resume=latest` | `--resume=checkpoint-75` | `--resume=/abs/path` | None.

    Returns a local path for `Trainer.train(resume_from_checkpoint=...)`, or None. Only
    `_COMPLETE`-marked checkpoints are candidates, so a checkpoint torn by the eviction that
    caused the resume is never selected -- which is precisely the checkpoint most likely to be
    the newest one."""
    if not spec:
        return None
    if spec not in ("latest",) and Path(spec).exists():
        return str(spec)
    if backend is None:
        cands = sorted((p for p in Path(output_dir).glob("checkpoint-*")
                        if (p / COMPLETE_MARKER).exists()), key=lambda p: _ckpt_step(p.name))
        return str(cands[-1]) if cands else None
    names = backend.list()
    if not names:
        print("[spot] --resume=%s but the durable store holds no complete checkpoint; "
              "starting from step 0" % spec, flush=True)
        return None
    name = names[-1] if spec == "latest" else spec
    if name not in names:
        raise RuntimeError("--resume=%s not found; complete checkpoints are %s" % (spec, names))
    return str(backend.fetch(name, Path(local_dir)))


def resume_provenance(resume_path: str | None, sidecar_blob: dict | None = None) -> dict:
    """Goes into the run metadata VERBATIM. A resumed trajectory is not an uninterrupted one:
    weights, optimizer, scheduler and the Trainer's RNG are restored, but GRPO's generation
    sampling and the dataloader fast-forward are not bit-reproducible against a continuous run.
    Any lead-time number computed on a resumed trajectory carries this dict beside it or it is
    not quotable."""
    if not resume_path:
        return {"resumed": False}
    return {
        "resumed": True,
        "resumed_from": str(resume_path),
        "resumed_at_step": checkpoint_step(Path(resume_path).name),
        "resume_count": int((sidecar_blob or {}).get("slots", {}).get("resume_count", 0)) + 1,
        "sidecar_restored": bool(sidecar_blob),
        "caveat": "RESUMED RUN. Weights/optimizer/scheduler/RNG restored from a checkpoint; GRPO "
                  "rollout sampling and dataloader position are fast-forwarded, not replayed, so "
                  "this trajectory is NOT bit-identical to an uninterrupted run of the same seed. "
                  "Step-0 calibration was restored from the sidecar, not re-derived. Do not pool "
                  "this trajectory with continuous ones without stating the resume step.",
    }


# ============================================================================================
# 7. VERSION-PROOF CONFIG KWARGS.  The baked jobs' PEP 723 headers FLOAT.
# ============================================================================================
#: Keys whose silent loss changes the run rather than merely degrading it. `model_init_kwargs`
#: carries the dtype: drop it at 7B and the policy loads in fp32 and OOMs after the meter has
#: started. `optim` drops back to fp32 Adam, +30 GB. `gradient_checkpointing` is +12 GB.
#: `save_steps`/`save_strategy` silently un-protect a spot run whose whole point was protection.
#: For these, "warn and continue" is the wrong default -- failing at startup costs seconds,
#: failing at minute 40 of a 7B run costs the run.
REQUIRED_KWARGS = frozenset({
    "model_init_kwargs", "optim", "gradient_checkpointing",
    "save_strategy", "save_steps", "save_total_limit", "output_dir",
})


def filter_supported(cls, kwargs: dict, verbose: bool = True,
                     required: frozenset = REQUIRED_KWARGS) -> dict:
    """Drop kwargs the installed TRL/transformers does not accept -- loudly, and fatally for the
    ones whose loss would change the run.

    The emitted jobs declare `trl>=0.22` unbounded above and today resolve to trl 1.9.x, a
    different major series from the one these GRPOConfig calls were written against. Passing an
    argument a future TRL renamed raises TypeError on the GPU, minutes into a paid run. Filtering
    against the actual dataclass fields turns that into a decision -- but the decision must not be
    "continue quietly" for a key that was the entire reason the flag was passed."""
    import dataclasses
    import inspect
    try:
        names = {f.name for f in dataclasses.fields(cls)}
    except TypeError:
        names = set(inspect.signature(cls).parameters)
        if names & {"kwargs", "kw"}:        # a **kwargs-only signature tells us nothing
            names |= set(kwargs)
    keep = {k: v for k, v in kwargs.items() if k in names}
    drop = {k: v for k, v in kwargs.items() if k not in names}
    fatal = sorted(set(drop) & set(required))
    if drop and verbose:
        print("[spot] %s does not accept %s -- dropped." % (
            getattr(cls, "__name__", cls), sorted(drop)), flush=True)
    if fatal:
        raise SystemExit(
            "%s does not accept %s. These are not cosmetic: dropping model_init_kwargs loads the "
            "policy in fp32 (and OOMs at 7B), dropping optim restores fp32 Adam (+30 GB at 7B), "
            "and dropping save_* leaves a spot run unprotected while reporting that it is "
            "protected. Refusing to start a paid run that would silently do something other than "
            "what was asked. Pin the trainer, or update flightrecorder/repro/model_memory.py to "
            "this version's field names." % (getattr(cls, "__name__", cls), fatal))
    return keep


def trainer_kwargs(pl: dict, output_dir: str) -> dict:
    """The GRPOConfig/TrainingArguments fields that implement `pl`. Pass through
    `filter_supported(GRPOConfig, ...)` before use."""
    return {"output_dir": output_dir, "save_strategy": "steps",
            "save_steps": int(pl["save_steps"]), "save_total_limit": int(pl["save_total_limit"]),
            "save_safetensors": True, "save_only_model": False}


# ============================================================================================
# 8. THE DOCSTRING IS PART OF THE MODEL, SO IT IS CHECKED LIKE THE REST OF IT.
# ============================================================================================
def validate_prose(verbose: bool = True) -> bool:
    """Recompute every quantitative claim in this module's docstring FROM THE CODE and compare.

    This exists because one of them was wrong. The docstring said an 18.5 GB checkpoint costs
    "~15 s" on an attached disk while `BACKEND_MBPS["dir"] = 900.0` makes it 20.6 s, and the
    "8x the price" that followed was the ratio of the wrong number to the right one. The prose
    was the number a reader would quote; the constant was the number the cadence arithmetic used.
    Nothing detected the gap because nothing was looking.

    Each claim is pulled OUT OF `__doc__` by regex -- not restated as a literal here, which would
    just move the drift one file down -- and checked against the value the module computes."""
    doc = re.sub(r"\s+", " ", __doc__ or "")     # the claims wrap; the regexes should not care
    checks, ok = [], True

    def _num(pattern, label):
        m = re.search(pattern, doc)
        if not m:
            raise AssertionError("docstring claim %r no longer parses -- validate_prose is "
                                 "checking a sentence that has been rewritten" % label)
        return float(m.group(1))

    def _chk(label, claimed, actual, tol, unit=""):
        nonlocal ok
        good = abs(claimed - actual) <= tol
        ok &= good
        checks.append("  %-46s doc %8.4g%-5s model %8.4g%-5s  %s"
                      % (label, claimed, unit, actual, unit, "OK" if good else "CONTRADICTS"))

    cb15 = checkpoint_bytes(1.544)
    cb76 = checkpoint_bytes(7.616)

    # 1. "6.2 GB of WEIGHTS", "12 B/param = 18.5 GB at 1.5B and 91 GB at 7B"
    _chk("1.5B fp32 weights-only", _num(r"fp32 is ([\d.]+) GB of WEIGHTS", "weights"),
         cb15["weights_gb"], 0.1, " GB")
    _chk("resumable bytes/param", _num(r"([\d.]+) B/param = [\d.]+ GB at 1\.5B", "b/param"),
         cb15["bytes_per_param"], 0.01, " B")
    _chk("resumable checkpoint at 1.5B",
         _num(r"B/param = ([\d.]+) GB at 1\.5B", "18.5"), cb15["total_gb"], 0.1, " GB")
    _chk("resumable checkpoint at 7B",
         _num(r"and ([\d.]+) GB at 7B", "91"), cb76["total_gb"], 0.6, " GB")

    # 2. write time on each backend, and the ratio between them
    dir_s = cb15["total_gb"] * 1000.0 / BACKEND_MBPS["dir"]
    hub_s = cb15["total_gb"] * 1000.0 / BACKEND_MBPS["hub"]
    _chk("write time, dir backend",
         _num(r"costs ~(\d+) s on an attached", "dir s"), dir_s, 0.6, " s")
    _chk("write time, hub backend",
         _num(r"and ~(\d+) s pushed to the Hub", "hub s"), hub_s, 0.6, " s")
    _chk("dir->hub price ratio", _num(r"Same checkpoint, (\d+)x the price", "ratio"),
         hub_s / dir_s, 0.05, "x")
    _chk("BACKEND_MBPS[dir] quoted in prose",
         _num(r"on an attached disk \((\d+) MB/s\)", "dir mbps"), BACKEND_MBPS["dir"], 0.5, " MB/s")
    _chk("BACKEND_MBPS[hub] quoted in prose",
         _num(r"pushed to the Hub \((\d+) MB/s\)", "hub mbps"), BACKEND_MBPS["hub"], 0.5, " MB/s")

    # 3. Young/Daly at the hub cost and a 12 h MTBF
    c_doc = _num(r"At C=(\d+) s and M=12 h", "C")
    _chk("C used in the tau* example", c_doc, hub_s, 0.6, " s")
    _chk("tau* at C, M=12h", _num(r"M=12 h this is ~(\d+) min", "tau*"),
         young_daly_interval(c_doc, 12 * 3600.0) / 60.0, 0.5, " min")

    # 4. the naive save_steps=5 counter-example, priced by plan() itself
    naive = plan(p_b=1.544, step_s=16.0, steps=150, backend="hub", save_steps=5)
    _chk("naive n_checkpoints", _num(r"would write (\d+) x [\d.]+ GB", "n_ck"),
         naive["n_checkpoints"], 0.0)
    _chk("naive bytes written", _num(r"30 x [\d.]+ GB = (\d+) GB", "GB"),
         naive["bytes_written_gb"], 1.0, " GB")
    _chk("naive checkpoint time", _num(r"and spend (\d+) minutes of A100", "min"),
         naive["ckpt_total_s"] / 60.0, 0.6, " min")
    _chk("run length being protected", _num(r"to protect a (\d+)-minute run", "run min"),
         naive["run_h"] * 60.0, 0.6, " min")

    # 5. the spot arithmetic in the opening paragraph
    lo = _num(r"~\$([\d.]+)/h against", "spot")
    hi = _num(r"against ~\$([\d.]+)/h on-demand", "ondemand")
    _chk("spot price advantage", _num(r"is ([\d.]+)x more compute per credit", "x"),
         hi / lo, 0.05, "x")

    if verbose:
        print("SPOT_RESILIENCE DOCSTRING vs MODEL")
        print("\n".join(checks))
        print("  verdict: %s" % ("every quoted figure is the one the code produces" if ok else
                                 "THE DOCSTRING CONTRADICTS THE CODE -- fix the prose or the model"))
    return bool(ok)


if __name__ == "__main__":                                                  # pragma: no cover
    raise SystemExit(0 if validate_prose() else 1)
