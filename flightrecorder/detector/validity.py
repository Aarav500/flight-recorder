"""What the version 2 detectors share: a reference fitted on valid values only, and a state that says "unavailable".

Version 1 of each detector takes any float. One missing value in its warm-up then makes the fitted centre undefined,
and Python's min and max turn that into a score of 1.0 or a CUSUM of 0.0, with no alarm and no message. Version 2
never scores a step it can't score. A state is either

    ok             every statistic behind the score is finite
    unavailable    there's no score. `score`, `tube_distance` and `cusum` are NaN, and `explanation` says why
"""
from __future__ import annotations

import math

import numpy as np

from ..types import DetectorState
from .base import make_state

OK, UNAVAILABLE = "ok", "unavailable"


class DetectorStateV2(DetectorState):
    """DetectorState plus `status`. It's an attribute and not a dataclass field, so asdict() still gives the eight
    fields that a sink may check for. In a written event, an explanation that starts "unavailable: " is the status."""
    status = OK


def scored(step, onset, onset_step, score, triggered, tube_distance, cusum, why=""):
    return DetectorStateV2(**vars(make_state(step, onset, onset_step, score, triggered, tube_distance, cusum, why)))


def unavailable(step, onset_step, why):
    nan = math.nan
    state = scored(step, False, onset_step, nan, [], nan, nan, UNAVAILABLE + ": " + why)
    state.status = UNAVAILABLE
    return state


class Reference:
    """Centre and spread of one feature over the warm-up, from its valid values only.

    It closes at step `warmup` if at least two thirds of `warmup` values are valid and they aren't all the same. If
    not, it stays open until they are, but for `limit` steps at most (twice the warm-up): a reference fitted late
    could take the change it should catch as normal. Both numbers were set by hand on 2026-12-26 and tuned on no
    run."""

    def __init__(self, name: str, warmup: int, robust: bool = True):
        self.name = name; self.warmup = warmup; self.robust = robust
        self.min_valid = max(2, -(-2 * warmup // 3)); self.limit = 2 * warmup
        self.ready = False
        self.center = self.mad = self.mean = self.std = math.nan
        self._x: list[float] = []; self._steps = 0

    def add(self, x: float) -> None:
        if self.ready or self._steps >= self.limit:
            return
        self._steps += 1
        if math.isfinite(x):
            self._x.append(float(x))
        if self._steps >= self.warmup and len(self._x) >= self.min_valid:
            self._fit()

    def _fit(self) -> None:
        x = np.array(self._x)
        with np.errstate(all="ignore"):                  # a huge value may overflow here. Then it isn't a reference
            self.center = float(np.median(x)); self.mad = float(np.median(np.abs(x - self.center)))
            self.mean = float(np.mean(x)); self.std = float(np.std(x))
        finite = all(map(math.isfinite, (self.center, self.mad, self.mean, self.std)))
        self.ready = finite and self.std > 1e-12 and (self.mad > 0 or not self.robust)

    @property
    def problem(self) -> str:
        if self.ready:
            return ""
        n = len(self._x)
        why = ("%s has %d of %d valid values" % (self.name, n, self.min_valid) if n < self.min_valid
               else "%s has no usable spread" % self.name if self._steps >= self.warmup
               else "%s is at step %d of %d" % (self.name, self._steps, self.warmup))
        return why + (", and the warm-up is over after %d steps" % self.limit if self._steps >= self.limit else "")
