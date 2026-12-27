"""CusumDetector, ThresholdDetector and MultiAxisDetector, version 2: the same rules, but they never go quiet unsaid.

One missing value silences version 1 of each. A NaN in the CUSUM's warm-up, or anywhere in the threshold detector's
run, makes its running mean undefined for good, so it scores 0 to the end. A NaN in the multi-axis warm-up does the
same to that axis. Nothing in the output says so. Version 1 stays as it is, because published tables use it.
validity.py holds the rule for what counts as a reference, and tests/test_detectors_v2.py checks both versions
against each other.
"""
from __future__ import annotations

import math

from ..core.rolling import RunningMoments
from ..types import DetectorState, RolloutFrame
from .multiaxis import AXES
from .threshold import _SIGNALS
from .validity import OK, UNAVAILABLE, Reference, scored, unavailable


class CusumDetectorV2:
    version = 2
    handles_missing = True

    def __init__(self, signal: str = "kl_accel", k: float = 0.5, h: float = 5.0, warmup: int = 20):
        self.signal = signal; self.k = k; self.h = h; self.warmup = warmup
        self._ref = Reference(signal, warmup, robust=False); self._S = 0.0
        self._onset_step: int | None = None

    def reset(self) -> None:
        self.__init__(self.signal, self.k, self.h, self.warmup)

    def update(self, frame: RolloutFrame) -> DetectorState:
        x = float(getattr(frame, self.signal))
        if not self._ref.ready:
            self._ref.add(x)
            return unavailable(frame.step, self._onset_step,
                               "warm-up, " + (self._ref.problem or "complete: scores start at the next step"))
        if not math.isfinite(x):
            return unavailable(frame.step, self._onset_step, "no valid value for " + self.signal)
        S = self._S + (x - self._ref.mean) / self._ref.std - self.k
        if not math.isfinite(S):
            return unavailable(frame.step, self._onset_step, "a value is too large for the statistic")
        self._S = max(0.0, S)
        score = min(1.0, self._S / (2 * self.h))
        if self._S > self.h and self._onset_step is None:
            self._onset_step = frame.step
            return scored(frame.step, True, self._onset_step, score, [self.signal], 0.0, self._S,
                          f"CUSUM>{self.h} on {self.signal}")
        return scored(frame.step, False, self._onset_step, score, [], 0.0, self._S)


class ThresholdDetectorV2:
    """It alarms if any one signal is out of range. So a valid signal can still alarm while another is missing. If
    none does and one is missing, nobody can say whether it would have, and the step is unavailable."""
    version = 2
    handles_missing = True

    def __init__(self, z: float = 4.0, warmup: int = 20):
        self.z = z; self.warmup = warmup
        self._m = {s: RunningMoments() for s in _SIGNALS}
        self._onset_step: int | None = None

    def reset(self) -> None:
        self.__init__(self.z, self.warmup)

    def _score(self, signal: str, x: float):
        """(z, "") or (None, why there's none)."""
        m = self._m[signal]
        if not math.isfinite(x):
            return None, "no valid value for " + signal
        if m.n < self.warmup:
            return None, "warm-up, %s has %d of %d valid values" % (signal, m.n, self.warmup)
        if not m.std >= 1e-12:
            return None, signal + " has no usable spread"
        z = _SIGNALS[signal] * m.zscore(x)
        return (z, "") if math.isfinite(z) else (None, "%s is too large for the statistic" % signal)

    def update(self, frame: RolloutFrame) -> DetectorState:
        triggered, worst, missing = [], 0.0, []
        for signal in _SIGNALS:
            x = float(getattr(frame, signal))
            z, why = self._score(signal, x)
            if z is None:
                missing.append(why)
            elif z > self.z:
                triggered.append(signal); worst = max(worst, z)
            self._learn(signal, x)
        if not triggered and missing:
            return unavailable(frame.step, self._onset_step, "; ".join(missing))
        first = bool(triggered) and self._onset_step is None
        if first:
            self._onset_step = frame.step
        return scored(frame.step, first, self._onset_step, min(1.0, worst / (2 * self.z)), triggered, 0.0, 0.0,
                      f"threshold breach: {triggered}" if first else "")

    def _learn(self, signal: str, x: float) -> None:
        """Add x to the running moments, unless it's invalid or would make them overflow."""
        old, new = self._m[signal], RunningMoments()
        if math.isfinite(x):
            new.n, new.mean, new._m2 = old.n, old.mean, old._m2
            new.update(x)
            if math.isfinite(new.mean) and math.isfinite(new._m2):
                self._m[signal] = new


# Per axis: how its two features combine, and each feature with the direction that counts as suspicious.
_RULES = {
    "sharpness": (any, (("kl_accel", +1), ("entropy_trend", -1))),
    "degeneracy": (all, (("gen_len_mean", -1), ("logprob_concentration", +1))),
    "adv_shape": (any, (("adv_kurtosis", +1), ("adv_skew", +1))),
}


class MultiAxisDetectorV2:
    """`onset` as in version 1, and `status`: per axis "ok", or "unavailable: " and why. Each axis combines two
    features. An axis with a missing one is unavailable, unless the other is enough for a hit. Such a step holds the
    count towards `persistence`. But it ends the count if the other feature is in range: with a feature that never
    exists, a few single spikes far apart would otherwise add up to an onset."""
    version = 2
    handles_missing = True

    def __init__(self, warmup: int = 30, persistence: int = 5, z: float = 3.5):
        self.warmup = warmup; self.persistence = persistence; self.z = z
        self._ref = {name: Reference(name, warmup) for _, parts in _RULES.values() for name, _ in parts}
        self._run = {a: 0 for a in AXES}; self._start = {a: None for a in AXES}
        self.onset = {a: None for a in AXES}
        self.status = {a: UNAVAILABLE + ": no step yet" for a in AXES}
        self.step = -1

    def reset(self) -> None:
        self.__init__(self.warmup, self.persistence, self.z)

    def _beyond(self, name: str, x: float, sign: int):
        """(True or False, "") or (None, why it can't be said)."""
        ref = self._ref[name]
        if not ref.ready:
            return None, "warm-up, " + ref.problem
        if not math.isfinite(x):
            return None, "no valid value for " + name
        return sign * (x - ref.center) / (ref.mad * 1.4826 + 1e-9) > self.z, ""

    def update(self, f: RolloutFrame) -> dict:
        self.step += 1
        v = {name: float(getattr(f, name)) for name in self._ref}
        v["adv_skew"] = abs(v["adv_skew"])
        for axis, (combine, parts) in _RULES.items():
            found = [self._beyond(name, v[name], sign) for name, sign in parts]
            answers = {combine(fill if hit is None else hit for hit, _ in found) for fill in (True, False)}
            hit = answers.pop() if len(answers) == 1 else None      # None: the missing value would decide
            why = "; ".join(why for _, why in found if why)
            self.status[axis] = UNAVAILABLE + ": " + why if why and not hit else OK
            if not hit:
                if any(h is False for h, _ in found):
                    self._run[axis] = 0
                continue
            if self._run[axis] == 0:
                self._start[axis] = self.step
            self._run[axis] += 1
            if self._run[axis] >= self.persistence and self.onset[axis] is None:
                self.onset[axis] = self._start[axis]
        for name, x in v.items():
            self._ref[name].add(x)
        return self.onset
