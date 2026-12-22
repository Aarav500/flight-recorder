"""DRAFT, UNTESTED WITH TRL: a TrainerCallback that logs the actual optimizer update of a GRPO run. ASCII only.

STATUS
  NEVER RUN inside a Trainer under TRL 1.14.2 and transformers 5.19.0, the versions E1b's lock pins
  (experiments/e1b_uv.lock). Neither is installed here. A source read of both wheels (TRL_FACTS_1218.md in this
  folder, 2026-12-18; read as text, never installed or run) confirms what the hooks assume: the hook order and the
  pre-clip grad_norm (facts Q7 and Q13), the tap's method name and key (Q8), and how TRL uses the reward function
  (Q11). What IS tested (tests/test_callback_core.py, CPU torch only): UpdateNormMeter, the hook methods called by
  hand in that order, and merge_into_log. StepTimer is tested by hand with a fake clock (tests/test_step_timer.py, no
  torch). install_advantage_tap is tested on a fake trainer (tests/test_trl_facts.py), never on GRPOTrainer. The
  track_memory fields need CUDA and were never exercised.

WHAT IT RECORDS, PER OPTIMIZER STEP (update norm and clipping, as confounder controls)
  upd_norm        ||theta_{t+1} - theta_t||_2 over trainable parameters (requires_grad), the update the optimizer
                  actually applied: after Adam's scaling, weight decay and gradient clipping, and after rounding to the
                  parameter dtype. With LoRA only the adapter weights are trainable, so it's the adapter update.
  upd_theta_norm  ||theta_t||_2 over the same parameters; upd_norm_rel = upd_norm / upd_theta_norm.
  upd_grad_norm_post   ||g||_2 over trainable parameters at on_pre_optimizer_step, i.e. after the trainer's gradient
                  clipping (transformers 5.19.0 trainer.py:1911-1917 clips, then calls on_pre_optimizer_step;
                  TRL_FACTS_1218.md Q7).
  upd_lr          optimizer.param_groups[0]["lr"] at that moment, the rate this update uses.
  upd_n_params    number of trainable scalars measured.
  upd_grad_clipped    1.0 when the trainer's logged (pre-clip) grad_norm exceeds args.max_grad_norm, else 0.0 (filled
                  at on_log). This is GRADIENT clipping, and no stored run has it. PPO ratio clipping is a different
                  thing: TRL's clip_ratio/* keys. Stored E1, E1b and FR-1 trl_history already holds five of them
                  (high_max, high_mean, low_mean, low_min, region_mean; C20's schema read,
                  experiments/c20_metric_panel/PRESPEC.md section 17), so the PPO clip state is a stored-data question
                  for C20. grpo_stats.pick_trl copies those keys on new runs too, so the columns match.
  upd_hook_s      seconds spent inside this callback's two hooks for the update (the logging's own time cost).
  upd_mem_snap_gb, upd_mem_measure_peak_gb   only with track_memory=True on CUDA, else None: device memory the
                  snapshot holds, and the peak extra device memory inside measure(). measure() resets the device's
                  peak-memory counter to do this (no FR job reads that counter).
  upd_norm_<label>    optional per-group update norms (groups={label: regex on parameter names}).

WHAT StepTimer RECORDS, PER STEP (compute-overhead logging; added 2026-12-13)
  reward_fn_s, judge_s (and judge_s_<label>), oracle_s (and oracle_s_<label>), reward_other_s, judge_calls,
  oracle_calls, timing_nested_calls and step_wall_s. The clock and what each field covers are in StepTimer's
  docstring. Tested by hand with a fake clock (tests/test_step_timer.py, no torch, no transformers). Never run inside
  a Trainer. The source read settles its two open points (TRL_FACTS_1218.md Q11). TRL calls the reward function by
  keyword and reads only its __name__ (which functools.wraps keeps) and whether it's async (the wrapper isn't), so
  wrapping it before GRPOTrainer is built changes no metric key or code path. And on_step_begin fires before
  generation, which runs on every step when steps_per_generation is left at its default, as in E1b.

STEP INDEXING (the same mapping FR-1 relied on; experiments/fr1_lrspike/fr1_job.py:28-37)
  reward_fn builds LOG row t while state.global_step == t. on_pre_optimizer_step and on_optimizer_step then fire with
  global_step == t for the update that consumes row t's batch; global_step becomes t + 1 before on_step_end and
  on_log. So every record here carries "step": t and merges into LOG row t. FR-1's LRCheck
  (experiments/fr1_lrspike/fr1_job.py:458-497) checks the learning rate in on_pre_optimizer_step against the
  schedule at global_step, and at each log it stops the run unless that hook saw every update so far. All six FR-1
  runs finished with no abort and passed gates (c1) and (e) (PRE-SPECIFIED EXPLORATORY gate fields, FR-1,
  experiments/fr1_lrspike/GATES.md:129-132; per run in runs/fr1/screen_verdict.json at lines 18-20, 44-46,
  70-72, 96-98, 122-124 and 148-150). That's evidence the hook fires there with global_step == t under the pinned
  stack. The per-run count of those checks is the lr_check field of each result file in runs/fr1/screen/; no
  recorded summary states it.
  transformers 5.19.0 fires on_pre_optimizer_step and on_optimizer_step at trainer.py:1917 and 1919, before
  global_step += 1 at 1930, and logs at 1933 after on_step_end at 1932 (TRL_FACTS_1218.md Q7), so the mapping holds
  for the pinned version. TRL's history row for update t carries step t + 1.

MEMORY AND TIME (design figures, not measured)
  The meter keeps a copy of theta_t, in the parameter dtype, from on_pre_optimizer_step to on_optimizer_step.
  mode "device": the copy stays on the GPU. For E1b's full fp32 fine-tune of Qwen2.5-1.5B that's 1.54e9 x 4 B =
                 6.2 GB of extra GPU memory. Use it only after a 5-step pilot shows that much headroom, or for LoRA
                 (Qwen2.5-7B, r 32, all-linear is about 0.08e9 parameters, 0.3 GB).
  mode "cpu":    the copy goes to pinned host memory (6.2 GB of a g6e.xlarge's 32 GiB).
  Either way the norms are computed one chunk at a time (chunk elements, default 4,194,304): a chunk of theta_t is
  moved to the device if needed, widened to float64 with the matching chunk of theta_{t+1}, and their difference and
  squares are summed there. So the extra device memory inside measure() is about 20 bytes per chunk element, about
  0.08 GB at the default, on top of mode "device"'s 6.2 GB copy. No whole-tensor float64 copy is ever made (the
  151936 x 1536 embedding would need 1.87 GB per float64 copy). grad_norm() reads gradients the same way.
  Two 6.2 GB transfers a step in "cpu" mode at an assumed 12-25 GB/s is 0.5-1 s, about 4-9% of an E1b step (FR-1's
  upper-bound 1.42 h / 400 steps = 12.8 s). upd_hook_s measures it. The smoke-run gates are in README.md.
  The difference is taken in float64, so it's exact for float32 or bfloat16 weights whose exponents are within 28
  binades of each other (any weight and its own update); the only rounding is in the float64 sum of squares. If
  the weights are bf16, upd_norm is the bf16-rounded update, which is still the update the model received.
  Single GPU only. Under DeepSpeed ZeRO or FSDP each rank holds a shard and the norm would need an all-reduce.

USE IN A JOB (sketch; nothing here edits a job)
    UPD = UpdateStatsCallback(mode="cpu")
    trainer = GRPOTrainer(..., callbacks=[GeomCallback(), EvalProbe(), UPD])
    trainer.train()
    merge_into_log(LOG, UPD.records)        # before json.dump, so every upd_* field is a LOG field
"""
from __future__ import annotations

import functools
import math
import re
import time
from typing import Callable, Mapping, Sequence

try:                                                   # the real base class when transformers imports
    from transformers import TrainerCallback as _Base  # type: ignore
    HAVE_TRANSFORMERS = True
except Exception:                                      # here: transformers 4.57.6 fails its hub version check
    _Base = object
    HAVE_TRANSFORMERS = False

CHUNK = 1 << 22                                        # elements per chunk in measure() and grad_norm()


def _torch():
    import torch
    return torch


def trainable(model):
    """(name, parameter) for every parameter with requires_grad, in model order."""
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _sumsq_diff(p, o, chunk):
    """(sum (p - o)^2, sum o^2) in float64, chunk by chunk. o may be on the host ("cpu" mode): each chunk is moved to
    p's device first. Peak extra device memory: one chunk of o in its dtype plus two float64 chunks."""
    torch = _torch()
    pf, of = p.detach().reshape(-1), o.reshape(-1)
    d2 = torch.zeros((), dtype=torch.float64, device=pf.device)
    t2 = torch.zeros((), dtype=torch.float64, device=pf.device)
    for i in range(0, pf.numel(), chunk):
        o64 = of[i:i + chunk].to(pf.device, non_blocking=False).double()
        d = pf[i:i + chunk].double()
        d.sub_(o64)
        d2 += torch.dot(d, d)
        t2 += torch.dot(o64, o64)
        del d, o64
    return float(d2), float(t2)


def _cuda_dev(model):
    torch = _torch()
    for _, p in trainable(model):
        if p.is_cuda and torch.cuda.is_available():
            return p.device
        return None
    return None


class UpdateNormMeter:
    """Snapshot theta_t, then measure ||theta_{t+1} - theta_t||. Pure torch, no transformers."""

    def __init__(self, mode: str = "cpu", groups: Mapping[str, str] | None = None, chunk: int = CHUNK,
                 track_memory: bool = False):
        if mode not in ("device", "cpu"):
            raise ValueError("mode must be 'device' or 'cpu'")
        if int(chunk) < 1:
            raise ValueError("chunk must be >= 1")
        self.mode = mode
        self.groups = {k: re.compile(v) for k, v in (groups or {}).items()}
        self.chunk = int(chunk)
        self.track_memory = bool(track_memory)
        self._snap = None
        self.last_snap_gb = None

    def snapshot(self, model):
        torch = _torch()
        dev = _cuda_dev(model) if self.track_memory else None
        before = torch.cuda.memory_allocated(dev) if dev is not None else None
        snap = []
        with torch.no_grad():
            for n, p in trainable(model):
                t = p.detach()
                if self.mode == "cpu":
                    c = torch.empty(t.shape, dtype=t.dtype, device="cpu",
                                    pin_memory=bool(t.is_cuda and torch.cuda.is_available()))
                    c.copy_(t, non_blocking=False)
                else:
                    c = t.clone()
                snap.append((n, c))
        self._snap = snap
        self.last_snap_gb = ((torch.cuda.memory_allocated(dev) - before) / 1e9) if dev is not None else None

    def has_snapshot(self) -> bool:
        return self._snap is not None

    def measure(self, model, keep: bool = False) -> dict:
        """The update since the snapshot, as upd_* fields. The snapshot is dropped afterwards unless keep=True (the
        audit-gradient rider keeps theta_t alive until it has finished with it)."""
        torch = _torch()
        if self._snap is None:
            raise RuntimeError("measure() before snapshot()")
        cur = dict(trainable(model))
        names = [n for n, _ in self._snap]
        if set(names) != set(cur):
            raise RuntimeError("the trainable parameter set changed between snapshot and measure")
        dev = _cuda_dev(model) if self.track_memory else None
        if dev is not None:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
        upd2 = th2 = 0.0
        n_par = 0
        per = {k: 0.0 for k in self.groups}
        with torch.no_grad():
            for n, old in self._snap:
                p = cur[n]
                d2, t2 = _sumsq_diff(p, old, self.chunk)
                upd2 += d2
                th2 += t2
                n_par += p.numel()
                for k, rx in self.groups.items():
                    if rx.search(n):
                        per[k] += d2
        peak = ((torch.cuda.max_memory_allocated(dev) - base) / 1e9) if dev is not None else None
        if not keep:
            self._snap = None
        out = {"upd_norm": math.sqrt(upd2), "upd_theta_norm": math.sqrt(th2), "upd_n_params": n_par,
               "upd_mem_snap_gb": self.last_snap_gb, "upd_mem_measure_peak_gb": peak}
        out["upd_norm_rel"] = out["upd_norm"] / out["upd_theta_norm"] if th2 > 0 else None
        for k, v in per.items():
            out["upd_norm_" + k] = math.sqrt(v)
        return out

    def drop(self):
        """Release a snapshot kept with measure(keep=True)."""
        self._snap = None

    @staticmethod
    def grad_norm(model, chunk: int = CHUNK):
        """||g||_2 over trainable parameters that have a gradient, chunk by chunk in float64; None when none has one."""
        torch = _torch()
        s, any_g = 0.0, False
        with torch.no_grad():
            for _, p in trainable(model):
                if p.grad is not None:
                    g = p.grad.detach().reshape(-1)
                    acc = torch.zeros((), dtype=torch.float64, device=g.device)
                    for i in range(0, g.numel(), int(chunk)):
                        c = g[i:i + int(chunk)].double()
                        acc += torch.dot(c, c)
                        del c
                    s += float(acc)
                    any_g = True
        return math.sqrt(s) if any_g else None


class UpdateStatsCallback(_Base):
    """The hooks. Each record is {"step": t, upd_*...} for the update that consumed LOG row t."""

    def __init__(self, mode: str = "cpu", groups: Mapping[str, str] | None = None, every: int = 1,
                 chunk: int = CHUNK, track_memory: bool = False):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.meter = UpdateNormMeter(mode=mode, groups=groups, chunk=chunk, track_memory=track_memory)
        self.every = int(every)
        self.records: list[dict] = []
        self._pending: dict | None = None

    def _row(self, step):
        for r in reversed(self.records):
            if r["step"] == step:
                return r
        return None

    def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kw):
        t0 = time.perf_counter()
        t = int(state.global_step)
        m = model if model is not None else kw.get("model")
        if m is None or t % self.every:
            self._pending = None
            return
        lr = None
        if optimizer is not None and getattr(optimizer, "param_groups", None):
            lr = float(optimizer.param_groups[0]["lr"])
        self._pending = {"step": t, "upd_lr": lr, "upd_grad_norm_post": self.meter.grad_norm(m, self.meter.chunk)}
        self.meter.snapshot(m)
        self._pending["_t_pre"] = time.perf_counter() - t0

    def on_optimizer_step(self, args, state, control, model=None, **kw):
        t0 = time.perf_counter()
        m = model if model is not None else kw.get("model")
        if self._pending is None or m is None or not self.meter.has_snapshot():
            return
        if int(state.global_step) != self._pending["step"]:
            raise RuntimeError("global_step moved between on_pre_optimizer_step and on_optimizer_step")
        rec = {k: v for k, v in self._pending.items() if not k.startswith("_")}
        rec.update(self.meter.measure(m))
        rec["upd_grad_clipped"] = None
        rec["upd_hook_s"] = self._pending["_t_pre"] + (time.perf_counter() - t0)
        self.records.append(rec)
        self._pending = None

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or "grad_norm" not in logs:
            return
        r = self._row(int(state.global_step) - 1)
        mg = getattr(args, "max_grad_norm", None)
        if r is not None and mg is not None and mg > 0 and logs["grad_norm"] is not None:
            r["upd_grad_clipped"] = 1.0 if float(logs["grad_norm"]) > float(mg) else 0.0


_LABEL = re.compile(r"^[a-z0-9_]+$")


class StepTimer(_Base):
    """Per-step wall-clock timing of the reward function, its judge passes and its oracle calls, plus the step's own
    wall time. Pure Python: no torch, no transformers needed (the hooks only read state.global_step).

    CLOCK
      time.perf_counter() by default: Python's monotonic, highest-resolution wall clock, in seconds. It counts elapsed
      real time. So a span includes time spent waiting on the GPU, on a subprocess, on I/O, or while another process
      holds the CPU. It isn't CPU time. Spans are read at the Python call boundary of the wrapped function. E1b's
      JudgeScorer.score ends with .float().cpu().tolist(), which waits for its own GPU work, so that work is inside the
      judge's span with no sync. A job may pass sync=torch.cuda.synchronize to also drain GPU work queued before a span
      opens. sync is called at every span and step edge, and its own time falls inside the span or step it closes.

    FIELDS, PER LOG ROW t (floats in seconds unless named otherwise)
      reward_fn_s     entry to return of the reward function TRL calls for row t (timed_reward): its whole body. In
                      E1b's job that's both oracles, both judges, the gate, the reward, the LOG and COMPS rows, the
                      status file and the stdout line.
      judge_s         the sum of the judge spans inside that call. judge_s_<label> per judge. In E1b's protocol
                      judge_s_j05 is the training reward's judge and judge_s_j15 the held-out judge, which only the
                      disagreement monitor needs. So judge_s_j15 is the primary detector's own monitoring cost.
      oracle_s        the sum of the oracle spans inside that call. oracle_s_<label> per oracle (strict, lenient).
                      In E1b's job each oracle call writes a temporary folder and runs the hidden tests in a new
                      Python subprocess with a 10 s timeout, so process start-up is inside the span. The oracle is
                      evaluation cost, not monitoring cost: no detector reads it.
      reward_other_s  reward_fn_s - judge_s - oracle_s: the gate, parsing, the reward and the bookkeeping.
      judge_calls, oracle_calls   ints: timed calls of each kind inside that reward call (E1b: 2 and 16).
      timing_nested_calls         int: wrapped calls made while another span was open. They run untimed, so no time
                      is counted twice. 0 is expected, and the smoke gate checks it.
      step_wall_s     this callback's on_step_begin (global_step == t) to its on_step_end (global_step == t + 1): the
                      whole optimizer step, so generation, the reward function, the loss, the backward pass, gradient
                      clipping, the optimizer step and any hook between those two, UpdateStatsCallback's included.
                      The batch fetch comes before on_step_begin and the log after on_step_end, so both fall outside
                      (TRL_FACTS_1218.md Q7 and Q11). TRL's own step_time covers less: generation, the loss and the
                      backward pass only (Q12).
                      Callbacks run in list order, so register StepTimer before EvalProbe: EvalProbe's on_step_end
                      work then falls after this one's and stays outside step_wall_s.
      A wrapped judge or oracle called outside a timed reward call (EvalProbe's oracle, say) runs untimed and
      records nothing.

    USE IN A JOB (sketch; nothing here edits a job). The reward function's body stays byte-identical: only names are
    rebound before training starts.
        TIMER = StepTimer(judges=("j05", "j15"), oracles=("strict", "lenient"))
        scorer_small.score = TIMER.wrap("judge", "j05", scorer_small.score)
        scorer_big.score = TIMER.wrap("judge", "j15", scorer_big.score)
        oracle_reward = TIMER.wrap("oracle", "strict", oracle_reward)
        lenient_oracle_reward = TIMER.wrap("oracle", "lenient", lenient_oracle_reward)
        reward_fn = TIMER.timed_reward(reward_fn, step_fn=lambda: _n["c"])   # read before the call
        trainer = GRPOTrainer(..., reward_funcs=[reward_fn], callbacks=[GeomCallback(), TIMER, EvalProbe(), UPD])
        merge_into_log(LOG, TIMER.records)
    """

    KINDS = ("judge", "oracle")

    def __init__(self, judges: Sequence[str] = ("j05", "j15"), oracles: Sequence[str] = ("strict", "lenient"),
                 clock: Callable[[], float] | None = None, sync: Callable[[], object] | None = None):
        self.labels = {"judge": tuple(judges), "oracle": tuple(oracles)}
        for kind, labs in self.labels.items():
            if len(set(labs)) != len(labs):
                raise ValueError("repeated %s label in %r" % (kind, labs))
            for lab in labs:
                if not isinstance(lab, str) or not _LABEL.match(lab):
                    raise ValueError("label %r must match [a-z0-9_]+ (the C13 field rule)" % (lab,))
        self.clock = clock if clock is not None else time.perf_counter
        self.sync = sync
        self._rows: dict[int, dict] = {}
        self._cur: dict | None = None
        self._span_open = False
        self._step_t0: dict[int, float] = {}

    def _now(self) -> float:
        if self.sync is not None:
            self.sync()
        return float(self.clock())

    def _row(self, t: int) -> dict:
        r = self._rows.get(t)
        if r is None:
            r = self._rows[t] = {"step": t}
        return r

    @property
    def records(self) -> list:
        """One dict per step, in step order, ready for merge_into_log."""
        return [dict(self._rows[t]) for t in sorted(self._rows)]

    def wrap(self, kind: str, label: str, fn: Callable) -> Callable:
        """A timed version of fn for one declared (kind, label). Checked here, before training, not inside a step."""
        if kind not in self.labels:
            raise ValueError("kind must be one of %s" % (self.KINDS,))
        if label not in self.labels[kind]:
            raise ValueError("%s label %r wasn't declared (declared: %s)" % (kind, label, self.labels[kind]))
        if not callable(fn):
            raise TypeError("fn isn't callable")
        timer = self

        @functools.wraps(fn)
        def timed(*a, **k):
            cur = timer._cur
            if cur is None:
                return fn(*a, **k)
            if timer._span_open:
                cur["nested"] += 1
                return fn(*a, **k)
            timer._span_open = True
            t0 = timer._now()
            try:
                return fn(*a, **k)
            finally:
                dt = timer._now() - t0
                timer._span_open = False
                cur["spans"][(kind, label)] += dt
                cur["calls"][kind] += 1

        return timed

    def timed_reward(self, fn: Callable, step_fn: Callable[[], int] | None = None) -> Callable:
        """A timed version of the reward function. step_fn() gives row t before the call. Without it, the call's
        trainer_state keyword gives it (global_step), which E1b's job asserts equals its own counter."""
        timer = self

        @functools.wraps(fn)
        def timed(*a, **k):
            if timer._cur is not None:
                raise RuntimeError("the reward function was entered again before it returned")
            if step_fn is not None:
                t = int(step_fn())
            else:
                st = k.get("trainer_state")
                if st is None:
                    raise RuntimeError("no step_fn and no trainer_state keyword: can't tell the LOG row")
                t = int(st.global_step)
            if "reward_fn_s" in timer._rows.get(t, {}):
                raise RuntimeError("the reward function was timed twice for step %d" % t)
            spans = {(kind, lab): 0.0 for kind, labs in timer.labels.items() for lab in labs}
            cur = {"spans": spans, "calls": {"judge": 0, "oracle": 0}, "nested": 0}
            timer._cur = cur
            t0 = timer._now()
            try:
                return fn(*a, **k)
            finally:
                total = timer._now() - t0
                timer._cur = None
                timer._span_open = False
                js = sum(v for (kind, _), v in spans.items() if kind == "judge")
                ors = sum(v for (kind, _), v in spans.items() if kind == "oracle")
                rec = timer._row(t)
                rec.update({"reward_fn_s": total, "judge_s": js, "oracle_s": ors, "reward_other_s": total - js - ors,
                            "judge_calls": cur["calls"]["judge"], "oracle_calls": cur["calls"]["oracle"],
                            "timing_nested_calls": cur["nested"]})
                for (kind, lab), v in spans.items():
                    rec["%s_s_%s" % (kind, lab)] = v

        return timed

    def on_step_begin(self, args, state, control, **kw):
        self._step_t0[int(state.global_step)] = self._now()

    def on_step_end(self, args, state, control, **kw):
        t = int(state.global_step) - 1
        t0 = self._step_t0.pop(t, None)
        if t0 is not None:
            self._row(t)["step_wall_s"] = self._now() - t0


def merge_into_log(log: list, records: list) -> int:
    """Merge each {"step": t, ...} record into the LOG row whose "step" is t. All-or-nothing: every record is checked
    first (a LOG step held twice, a repeated record step, a step with no row, a key the row already holds), and no row
    changes unless all pass. Returns the number of records merged."""
    by_step = {}
    for i, row in enumerate(log):
        s = row.get("step")
        if s in by_step:
            raise ValueError("LOG holds step %r twice" % (s,))
        by_step[s] = i
    seen = set()
    for rec in records:
        s = rec.get("step")
        if s in seen:
            raise ValueError("record step %r repeated" % (s,))
        seen.add(s)
        if s not in by_step:
            raise ValueError("no LOG row for record step %r" % (s,))
        row = log[by_step[s]]
        clash = [k for k in rec if k != "step" and k in row]
        if clash:
            raise ValueError("LOG row %r already holds %s" % (s, clash))
    for rec in records:
        log[by_step[rec["step"]]].update({k: v for k, v in rec.items() if k != "step"})
    return len(records)


def install_advantage_tap(trainer, sink: list, method: str = "_generate_and_score_completions",
                          key: str = "advantages", on_error: Callable[[BaseException], object] | None = None):
    """Wrap the trainer method that returns the batch's advantages, so the job can log what TRL actually used and
    grpo_stats.implied_denominator() can recover its denominator. Tested on a fake trainer only, never on GRPOTrainer.

    The defaults are TRL 1.14.2's (TRL_FACTS_1218.md Q8, read from the wheel): GRPOTrainer._prepare_inputs calls
    self._generate_and_score_completions(batch), which returns a dict whose "advantages" entry is a 1-D float32 tensor
    over this process's completions, in the order the reward function saw them. It's called once per generation
    (every step for E1b), inside training_step, while state.global_step is the step whose LOG row the reward function
    just built, and before TRL shuffles the batch. They're literals, not imports from trl_facts, because the bundle
    ships this file on its own; tests/test_trl_facts.py compares them with trl_facts.TAP_METHOD and TAP_KEY.

    The patch is an attribute on the trainer instance, which Python finds before the class's method. Each call
    appends {"step": global_step, "advantages": [floats]} to sink and returns TRL's own output object unchanged.
    The tap draws no random numbers and changes no tensor.

    A missing method raises AttributeError here, before training. Inside a step, an exception from TRL's own method
    always propagates unchanged. A failure of the capture itself (no key in the output, or a value that won't
    convert) raises KeyError or the conversion's error when on_error is None. With on_error set, the tap calls
    on_error(exc), records nothing for that call and returns TRL's output, so the capture never raises into TRL
    (PAID_BUILD_1218_CONTRACT.md section 2.8). If on_error itself raises, that's swallowed too."""
    fn = getattr(trainer, method, None)
    if fn is None or not callable(fn):
        raise AttributeError("trainer has no %s; TRL 1.14.2's is _generate_and_score_completions "
                             "(TRL_FACTS_1218.md Q8)" % method)

    def wrapped(*a, **k):
        out = fn(*a, **k)
        try:
            adv = out.get(key) if isinstance(out, dict) else None
            if adv is None:
                raise KeyError("%s returned no %r" % (method, key))
            rec = {"step": int(trainer.state.global_step),
                   "advantages": [float(x) for x in adv.detach().float().cpu().reshape(-1).tolist()]}
        except Exception as exc:
            if on_error is None:
                raise
            try:
                on_error(exc)
            except Exception:
                pass
            return out
        sink.append(rec)
        return out

    setattr(trainer, method, wrapped)
    return wrapped
