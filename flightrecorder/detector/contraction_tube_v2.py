"""ContractionTubeDetector, version 2: the same rule, but it never scores a step it can't score.

Version 1 (contraction_tube.py) is frozen, and every published number that uses the tube comes from it. On data with
no missing value, and with a warm-up MAD above 0 in every feature, version 2 gives the same onset and the same score
at every step after the warm-up (tests/test_detectors_v2.py). It differs in four places:

  1. A NaN or infinite value is left out of the warm-up, and every feature needs enough valid values (validity.py).
  2. A feature whose warm-up MAD is 0 has no scale. That happens when over half its values are the same, even if the
     rest vary. Version 1 divides by 1e-6 there, so almost any move counts as leaving the tube. Version 2 is
     unavailable, for the whole run if it stays so. It doesn't put another scale in, which would be a new rule.
  3. After the warm-up, a step with an invalid value or an overflow has no score. The CUSUM and the count towards
     `persistence` are held as they were: not reset, and not moved on.
  4. During the warm-up the state is "unavailable" and the score is NaN. Version 1 gives 0.0.

"ok" means that every number behind the score is finite. It doesn't mean that the warm-up was clean. The CUSUM still
uses the plain mean and standard deviation, so one huge valid value in the warm-up can keep it at 0, as in version 1.
"""
from __future__ import annotations

import math

import numpy as np

from ..types import DetectorState, RolloutFrame
from .contraction_tube import _DIMS
from .validity import Reference, scored, unavailable


class ContractionTubeDetectorV2:
    version = 2
    handles_missing = True

    def __init__(self, warmup: int = 20, rho: float = 3.0, tau: float = 1.0, k: float = 0.5, h: float = 5.0,
                 cusum_signal: str = "kl_accel", persistence: int = 5):
        if cusum_signal not in _DIMS:
            raise ValueError("cusum_signal must be one of %s, not %r" % (", ".join(_DIMS), cusum_signal))
        self.warmup = warmup; self.rho = rho; self.tau = tau
        self.k = k; self.h = h; self.cusum_signal = cusum_signal
        self.persistence = persistence
        self._ref = [Reference(d, warmup) for d in _DIMS]
        self._S = 0.0; self._dwell = 0
        self._onset_step: int | None = None

    def reset(self) -> None:
        self.__init__(self.warmup, self.rho, self.tau, self.k, self.h, self.cusum_signal, self.persistence)

    def set_reference(self, frames: list[RolloutFrame]) -> None:
        """Fit on another run, such as the paired run with a robust verifier. ValueError if a feature can't be fitted.
        It needs two thirds of `warmup` valid values in each, and RecorderV2 gives no adv_drift for the first 20
        frames."""
        refs = []
        for d in _DIMS:
            ref = Reference(d, self.warmup)
            ref.warmup = ref.limit = len(frames)         # use the whole run
            for f in frames:
                ref.add(getattr(f, d))
            refs.append(ref)
        problems = [r.problem for r in refs if not r.ready]
        if problems:
            raise ValueError("the reference run can't be used: " + "; ".join(problems))
        self._ref = refs

    def update(self, frame: RolloutFrame) -> DetectorState:
        m = np.array([getattr(frame, d) for d in _DIMS], float)
        if not all(r.ready for r in self._ref):
            for r, x in zip(self._ref, m):
                r.add(x)
            waiting = [r.problem for r in self._ref if not r.ready]
            return unavailable(frame.step, self._onset_step,
                               "warm-up, " + ("; ".join(waiting) or "complete: scores start at the next step"))
        bad = [d for d, x in zip(_DIMS, m) if not math.isfinite(x)]
        if bad:
            return unavailable(frame.step, self._onset_step, "no valid value for " + ", ".join(bad))
        center = np.array([r.center for r in self._ref]); scale = np.array([r.mad for r in self._ref]) + 1e-6
        i = _DIMS.index(self.cusum_signal)
        with np.errstate(all="ignore"):
            z = (m - center) / scale
            outside = np.maximum(np.abs(z) - self.rho, 0.0)
            tube_distance = float(np.linalg.norm(outside))
            cu_z = (m[i] - self._ref[i].mean) / (self._ref[i].std + 1e-6)
            S = self._S + cu_z - self.k
        if not (math.isfinite(tube_distance) and math.isfinite(S)):
            return unavailable(frame.step, self._onset_step, "a value is too large for the statistic")
        self._S = max(0.0, float(S))
        tube_hit = tube_distance > self.tau
        cusum_hit = self._S > self.h
        self._dwell = self._dwell + 1 if (tube_hit and cusum_hit) else 0
        score = min(1.0, 0.5 * tube_distance / max(self.tau, 1e-6) + 0.5 * self._S / max(self.h, 1e-6))
        if self._dwell >= self.persistence and self._onset_step is None:
            self._onset_step = frame.step
            triggered = [d for d, zi in zip(_DIMS, z) if abs(zi) > self.rho] or [self.cusum_signal]
            return scored(frame.step, True, self._onset_step, max(score, 0.5), triggered, tube_distance, self._S,
                          f"sustained tube-exit({tube_distance:.2f}) AND CUSUM({self._S:.2f})")
        return scored(frame.step, False, self._onset_step, score, [], tube_distance, self._S)


def detector_v2_from_thresholds(t) -> ContractionTubeDetectorV2:
    """config.detector_from_thresholds for version 2: the same thresholds, from the same file."""
    return ContractionTubeDetectorV2(warmup=t.warmup, rho=t.rho, tau=t.tube_tau, k=t.cusum_k, h=t.cusum_h,
                                     cusum_signal=t.cusum_signal, persistence=t.persistence)
