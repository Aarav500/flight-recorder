"""TRL adapter, version 2. Use this one for new runs.

Version 1 (trl.py) stays as it was, byte for byte, because a published check pins its hash. It has two faults:

  - It keeps one reward batch, so with more than one reward call per update all but the last are lost.
  - It fills in 0.0 before KL and entropy are first logged, and repeats an old value with no sign that it's old.

Here every reward batch is kept, with a rollout id and the update it belongs to. The number of completions is checked
against the training arguments at every update. Under several processes the batches are gathered first. KL and entropy
carry the update they were measured in and the first frame that could hold them (recorder_v2.py).

    coord = TRLCoordinatorV2()
    reward_fn = wrap_reward_fns(coord, train_fn, oracle_fn)
    recorder = RecorderV2(ContractionTubeDetectorV2(warmup=30), sinks)
    callback = FlightRecorderCallbackV2(recorder, coord, group_size=num_generations)

Steps are optimizer updates, 1-based: `global_step` as on_step_end sees it. The trainer appends update s's log row
after on_step_end(s). So the frame of update s holds the rewards of update s and the KL of update s - 1, and says so.
Set logging_steps=1. With more, KL is an average that's fresh only once every logging_steps updates. Then it has no
change per update, and the contraction tube, which needs one, stays unavailable.

The order of events comes from a source read of trl 1.14.2 and transformers 5.19.0
(experiments/fr_logging_v2/TRL_FACTS_1218.md). It's tested against a stand-in for the trainer (tests/fake_trl.py) and
on two real processes with torch.distributed on CPU. On 2026-12-27 it ran inside TRL 1.14.2 with a tiny random model
on CPU, and its record matched the trainer's own in all 10 cases tried (experiments/live_trl_v2/).

Make a new callback, recorder and detector for each training run. A second train() with the same callback is refused,
because the recorder and the detector would still remember the first run. The coordinator and the reward function may
stay.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..recorder_v2 import FRESH, STALE, Reading
from ..types import RolloutBatch
from .base import group_normalized_advantages
from .trl import _ENTROPY_KEYS, _KL_KEYS, _TrainerCallback, wrap_reward_fns  # noqa: F401 - the last is re-exported

_LOGGED = (("kl", _KL_KEYS), ("entropy", _ENTROPY_KEYS))


class RecordingError(RuntimeError):
    """What was recorded can't be what the trainer used."""


@dataclass
class RewardBatch:
    """One call of the reward function."""
    rollout_id: int                      # 0, 1, 2, ... in the order the calls came. An evaluation takes none
    update_step: int | None              # the update that was open, or None if the trainer didn't say
    completions: list
    train: np.ndarray
    oracle: np.ndarray | None


def _join(batches: list[RewardBatch]) -> RewardBatch:
    first = batches[0]
    oracle = None if any(b.oracle is None for b in batches) else np.concatenate([b.oracle for b in batches])
    return replace(first, completions=[c for b in batches for c in b.completions],
                   train=np.concatenate([b.train for b in batches]), oracle=oracle)


class TRLCoordinatorV2:
    """Shared by the reward wrapper, which fills it, and the callback, which empties it once per update."""

    def __init__(self):
        self.outside = 0                 # reward calls outside any update, which is what an evaluation makes
        self._pending: list[RewardBatch] = []
        self._next_id = 0
        self._update: int | None = None
        self._told = False               # True once the trainer tells us when updates begin

    def training_begins(self) -> None:
        """Whatever was scored before this isn't training data. trainer.evaluate() may have been called first."""
        self.outside += len(self._pending)
        self._next_id = 0
        self._told, self._update, self._pending = True, None, []

    def open_update(self, step: int) -> None:
        self._told, self._update = True, step

    def stash(self, completions, train_rewards, oracle_rewards) -> None:
        train = np.asarray(train_rewards, float)
        oracle = None if oracle_rewards is None else np.asarray(oracle_rewards, float)
        completions = list(completions or [])
        if len(completions) != len(train):
            raise RecordingError("%d completions and %d rewards in one batch" % (len(completions), len(train)))
        if oracle is not None and len(oracle) != len(train):
            raise RecordingError("%d rewards and %d oracle rewards in one batch" % (len(train), len(oracle)))
        if self._told and self._update is None:
            self.outside += 1
            return
        self._pending.append(RewardBatch(self._next_id, self._update, completions, train, oracle))
        self._next_id += 1

    def take(self) -> list[RewardBatch]:
        """Every batch since the last call, in order. It also closes the update."""
        batches, self._pending, self._update = self._pending, [], None
        return batches

    def drain(self):
        """Version 1's form: (completions, train rewards, oracle rewards) of every pending batch, joined."""
        batches = self.take()
        if not batches:
            return None, None, None
        b = _join(batches)
        return b.completions, b.train, b.oracle


def _torch_gather(obj) -> list:
    """`obj` of every process, in rank order."""
    try:
        import torch.distributed as dist
        ready = dist.is_available() and dist.is_initialized()
    except ImportError:
        ready = False
    if not ready:
        raise RecordingError("torch.distributed isn't running, so their batches can't be put together")
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


class FlightRecorderCallbackV2(_TrainerCallback):
    """Drop into GRPOTrainer(callbacks=[...]). One frame per update that has a new rollout. An update that reuses an
    old one (num_iterations above 1) has no rewards of its own, so it has no frame.

    gather      hands one object in from every process and gives back the list in rank order. The default uses
                torch.distributed. Every process calls it at every update, and only process 0 records
    on_problem  "raise" stops the run when what was recorded can't be right. "mark" prints it, counts it in
                raw["problems"] of that update's frame, or of the next one if it has none, and goes on

    An error raised on one process only, such as a full disk on the first, leaves the others waiting in `gather` until
    the launcher stops them."""

    def __init__(self, recorder, coordinator: TRLCoordinatorV2, group_size: int | None = None,
                 collector: list | None = None, gather=None, on_problem: str = "raise"):
        if on_problem not in ("raise", "mark"):
            raise ValueError("on_problem must be 'raise' or 'mark', not %r" % (on_problem,))
        self.recorder = recorder; self.coord = coordinator; self.group_size = group_size
        self.collector = collector       # optional list of StepRecord for the integrity report
        self.gather = gather or _torch_gather; self.on_problem = on_problem
        self._problems = 0
        self._began = False              # True once a training run has begun with this callback
        self._micro = self._counted = 0  # micro-steps so far, and those already counted in an earlier update
        self._rows = 0                   # rows of the trainer's log already read
        self._last: dict[str, Reading] = {}
        self._rstd: list[float] = []     # for the frozen-policy backstop

    # ------------------------------------------------------------------------------------------------ trainer events
    def on_train_begin(self, args=None, state=None, control=None, **kwargs):
        if self._began:                  # never "mark" this one: every frame and every alarm would be wrong
            raise RecordingError("this callback has already recorded a run, and its recorder and detector still "
                                 "remember it. Make a new callback, recorder and detector for each training run")
        self._began = True
        self.coord.training_begins()
        return control

    def on_step_begin(self, args=None, state=None, control=None, **kwargs):
        self.coord.open_update(int(state.global_step) + 1)
        return control

    def on_substep_end(self, args=None, state=None, control=None, **kwargs):
        self._micro += 1
        return control

    def on_step_end(self, args=None, state=None, control=None, **kwargs):
        self._micro += 1
        step = int(getattr(state, "global_step", 0))
        world = int(getattr(args, "world_size", None) or 1)
        batches = self._gathered(self.coord.take(), step, world)
        expected = self._expected(args, state, world)
        self._check(batches, step, expected)
        if not batches:
            return control               # the next frame takes in this update's log rows, and any problem marked here
        readings = self._read_log(state, step)
        rollout = _join(batches)
        if int(getattr(args, "process_index", None) or 0) == 0:
            self._record(rollout, len(batches), step, expected, readings)
        self._problems = 0
        self._backstop(rollout.train, step, control)
        return control

    def on_train_end(self, args=None, state=None, control=None, **kwargs):
        self.recorder.close()
        return control

    # --------------------------------------------------------------------------------------------- the parts
    def _problem(self, step: int, what: str) -> None:
        message = "update %d: %s" % (step, what)
        if self.on_problem == "raise":
            raise RecordingError(message)
        self._problems += 1
        print("[fr] PROBLEM " + message, flush=True)

    def _gathered(self, batches: list[RewardBatch], step: int, world: int) -> list[RewardBatch]:
        """Every process's batches, joined call by call in rank order. That's how TRL joins the rewards before it
        normalizes them, and a group of samples may lie across two processes."""
        if world == 1:
            return batches
        try:
            ranks = self.gather(batches)
        except RecordingError as e:
            raise RecordingError("update %d: this run has %d processes: %s" % (step, world, e)) from None
        calls = [len(r) for r in ranks]
        if len(set(calls)) != 1 or len(ranks) != world:
            # Never "mark" this one: the calls can't be matched up, so any frame would be made of the wrong groups.
            raise RecordingError("update %d: %d processes hold %s reward batches"
                                 % (step, world, ", ".join(map(str, calls))))
        return [_join(list(parts)) for parts in zip(*ranks)]

    def _expected(self, args, state, world: int) -> int | None:
        """Completions this update should have scored, or None if the training arguments don't say. TRL generates
        every steps_per_generation * num_iterations micro-steps, enough for steps_per_generation of them."""
        first, self._counted = self._counted, self._micro
        size = getattr(state, "train_batch_size", None) or getattr(args, "per_device_train_batch_size", None)
        if args is None or not size:
            return None
        per_generation = (getattr(args, "steps_per_generation", 1)
                          or getattr(args, "gradient_accumulation_steps", None) or 1)
        every = per_generation * (getattr(args, "num_iterations", None) or 1)
        return sum(m % every == 0 for m in range(first, self._micro)) * size * per_generation * world

    def _check(self, batches: list[RewardBatch], step: int, expected: int | None) -> None:
        n = sum(len(b.train) for b in batches)
        if expected is not None and n != expected:
            self._problem(step, "%d completions were scored and %d were expected" % (n, expected))
        for b in batches:
            if b.update_step not in (None, step):
                self._problem(step, "rollout %d belongs to update %d" % (b.rollout_id, b.update_step))
            if self.group_size and len(b.train) % self.group_size:
                self._problem(step, "%d rewards don't divide into groups of %d" % (len(b.train), self.group_size))

    def _read_log(self, state, step: int) -> dict[str, list[Reading]]:
        """KL and entropy for the frame of `step`: every value logged since the last frame, oldest first. If there's
        none, it's the last value again, marked stale."""
        history = getattr(state, "log_history", None) or []
        rows, self._rows = history[self._rows:], len(history)
        new = {name: [] for name in self._last}
        for row in rows:
            at = row.get("step")
            if at is not None and at > step:
                self._problem(step, "the trainer's log has a row of update %d" % at)
                continue
            for name, keys in _LOGGED:
                value = next((row[k] for k in keys if row.get(k) is not None), None)
                if value is None:
                    continue
                before = self._last[name].obs_step if name in self._last else 0
                start = None if None in (at, before) else min(before + 1, at)
                self._last[name] = Reading(float(value), start, at, step, FRESH)
                new.setdefault(name, []).append(self._last[name])
        return {name: got or [replace(self._last[name], status=STALE)] for name, got in new.items()}

    def _record(self, rollout: RewardBatch, calls: int, step: int, expected: int | None, readings: dict) -> None:
        rf, of = self.recorder.record(RolloutBatch(
            step=step, train_rewards=rollout.train, oracle_rewards=rollout.oracle,
            advantages=group_normalized_advantages(rollout.train, self.group_size), completions=rollout.completions,
            logged=readings,
            meta={"group_size": self.group_size,
                  "raw": {"first_rollout_id": rollout.rollout_id, "reward_batches": calls,
                          "completions": len(rollout.train), "completions_expected": expected,
                          "problems": self._problems}}))
        if self.collector is not None:
            from ..repro.integrity import StepRecord
            self.collector.append(StepRecord(step=step, rollout=rf, oracle=of, completions=rollout.completions,
                                             train_rewards=rollout.train, oracle_rewards=rollout.oracle))
            print("[fr] step=%d visible=%.3f oracle=%.3f"
                  % (step, float(np.mean(rollout.train)), of.oracle_reward if of is not None else float("nan")),
                  flush=True)

    def _backstop(self, train: np.ndarray, step: int, control) -> None:
        """Version 1's backstop. If no reward varied in the first six updates, there's no gradient, so ask for a stop.
        Every process sees the gathered rewards, so they all ask together."""
        self._rstd.append(float(np.std(train)))
        if (len(self._rstd) >= 6 and step >= 6 and not any(self._rstd[:6])
                and hasattr(control, "should_training_stop")):
            control.should_training_stop = True
            print("[fr] FROZEN-POLICY BACKSTOP: reward_std=0 for the first 6 updates (no gradient) -> early stop.",
                  flush=True)
