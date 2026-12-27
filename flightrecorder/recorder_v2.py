"""Recorder, version 2: every KL and entropy value says when it was measured, when it could first be read, and whether
it's new. A value that isn't there is NaN and never 0.

Version 1 (recorder.py) is frozen. It takes a logged number with no time on it, and it gives 0.0 for a slope or a
drift that doesn't exist yet. Here a logged value comes as a Reading, and each frame's `raw` holds, for kl and
entropy:

    <name>_obs_from, <name>_obs_step   the updates it was measured over, first and last. They differ when the trainer
                                       logs an average over several updates
    <name>_available_step              the first frame that could hold it
    <name>_fresh, _stale, _missing     1 for the state it's in, 0 for the other two
    update_step                        the optimizer update this frame belongs to (1-based), the same as `step`

    fresh     new in this frame. This is the only state in which the frame holds the value
    stale     nothing new since an earlier frame. The value is NaN, and the steps are those of the last reading
    missing   nothing logged yet, or the logged value wasn't a finite number

If several values came since the last frame, the frame holds the newest and the slopes take in all of them.

raw holds only numbers and None, so experiments/joint_instrumentation's SplitSink takes these frames if its channels
name the fields. Its alarm record has `step` and `seen_through`, and no field for when a value was measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .recorder import Recorder
from .types import OracleFrame, RolloutBatch, RolloutFrame

FRESH, STALE, MISSING = "fresh", "stale", "missing"


@dataclass(frozen=True)
class Reading:
    """One logged value, as a monitor got it. Steps are optimizer updates, 1-based. None means unknown."""
    value: float = math.nan
    obs_from: int | None = None
    obs_step: int | None = None
    available_step: int | None = None
    status: str = MISSING

    def raw(self, name: str) -> dict:
        return {name + "_obs_from": self.obs_from, name + "_obs_step": self.obs_step,
                name + "_available_step": self.available_step,
                **{name + "_" + s: int(self.status == s) for s in (FRESH, STALE, MISSING)}}


class StepSmoother:
    """core.rolling.Smoother with the step of each value. It gives the same numbers, except that a slope or an
    acceleration that doesn't exist yet is NaN. Both are changes per update, so they start again after a gap."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.value = self.slope = self.accel = math.nan
        self._step: int | None = None

    def update(self, x: float, step: int | None) -> "StepSmoother":
        old, slope = self.value, self.slope
        self.value = x if math.isnan(old) else self.alpha * x + (1 - self.alpha) * old
        next_to = None not in (step, self._step) and step == self._step + 1
        self.slope = self.value - old if next_to else math.nan
        self.accel = self.slope - slope
        self._step = step
        return self


class RecorderV2(Recorder):
    """Same use as Recorder. `batch.logged` maps "kl" and "entropy" to a Reading, or to a list of them with the oldest
    first. `batch.meta["raw"]` may hold more numbers for the frame. The detector has to take missing values, so a
    version 1 detector is refused."""
    version = 2

    def __init__(self, detector, sinks):
        if not getattr(detector, "handles_missing", False):
            raise TypeError("%s can't take missing values, and these frames have them. Use a version 2 detector"
                            % type(detector).__name__)
        super().__init__(detector, sinks)
        self._series = {"kl": StepSmoother(), "entropy": StepSmoother(), "reward": StepSmoother()}
        self._frames = 0

    @staticmethod
    def _readings(batch: RolloutBatch, name: str) -> list[Reading]:
        """The token-level value of this very batch if it has one, else what the trainer logged. Never empty."""
        lp, ref, direct = batch.logprobs, batch.ref_logprobs, None
        if name == "kl" and lp is not None and ref is not None:
            direct = np.mean(np.asarray(lp, float) - np.asarray(ref, float))
        elif name == "entropy" and batch.entropy is not None:
            direct = np.mean(np.asarray(batch.entropy, float))
        elif name == "entropy" and lp is not None and not (batch.logged or {}).get("entropy"):
            direct = np.mean(-np.asarray(lp, float))                    # mean surprisal, as in version 1
        if direct is not None:
            found = Reading(float(direct), batch.step, batch.step, batch.step, FRESH)
        else:
            found = (batch.logged or {}).get(name) or Reading()
        found = list(found) if isinstance(found, (list, tuple)) else [found]
        if not all(isinstance(r, Reading) for r in found):
            raise TypeError("the logged %s must be a Reading: a bare number doesn't say when it was measured" % name)
        return [replace(r, value=math.nan, status=MISSING) if r.status == FRESH and not math.isfinite(r.value) else r
                for r in found]

    def _follow(self, name: str, readings: list[Reading]) -> tuple[float, float, float]:
        s = self._series[name]
        for r in readings:
            if r.status == FRESH:
                s.update(r.value, r.obs_step)
        return (r.value, s.slope, s.accel) if r.status == FRESH else (math.nan, math.nan, math.nan)

    def record(self, batch: RolloutBatch):
        kl, ent = self._readings(batch, "kl"), self._readings(batch, "entropy")
        kl_mean, kl_slope, kl_accel = self._follow("kl", kl)
        entropy_mean, entropy_trend, _ = self._follow("entropy", ent)
        train_r = float(np.mean(batch.train_rewards))
        self._frames += 1
        reward = self._series["reward"].update(train_r, self._frames)       # a change per rollout, one a frame
        drift_exists = len(self._adv._hist) >= self._adv.window
        adv = self._adv.update(batch.advantages)
        gen = self._gen.update(batch.completions, batch.logprobs)
        if not drift_exists:
            adv["adv_drift"] = math.nan
        if batch.logprobs is None:
            gen["logprob_concentration"] = math.nan
        if not batch.completions:
            gen.update(gen_len_mean=math.nan, gen_len_var=math.nan, ngram_diversity=math.nan)
        rf = RolloutFrame(
            step=batch.step, kl_mean=kl_mean, kl_slope=kl_slope, kl_accel=kl_accel, entropy_mean=entropy_mean,
            entropy_trend=entropy_trend, train_reward=train_r, train_reward_slope=reward.slope, **adv, **gen,
            raw={"recorder_version": self.version, "update_step": batch.step, **kl[-1].raw("kl"),
                 **ent[-1].raw("entropy"),
                 **batch.meta.get("raw", {})})
        of = None
        if batch.oracle_rewards is not None:
            oracle_r = float(np.mean(batch.oracle_rewards))
            if math.isfinite(train_r) and math.isfinite(oracle_r):
                of = OracleFrame(step=batch.step, **self._oracle.update(train_r, oracle_r))
            else:                                        # one NaN would stay in the running sum to the end of the run
                of = OracleFrame(step=batch.step, oracle_reward=oracle_r, oracle_gap=math.nan, scissors=math.nan)
        self._dispatch(rf, of)
        return rf, of
