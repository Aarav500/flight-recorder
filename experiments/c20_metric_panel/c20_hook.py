"""C20's C19_TARGETS hook (experiments/DETECTOR_CONTRACT_1212.md, version 2, section 5): the two plain reward-trend
monitors of PRESPEC section 4 (row RT) as online detectors, so C19 can run its protocol battery on them.

Importing this module reads no data file, writes nothing, opens no network connection and starts no process. It
imports sys (for the no-bytecode line), math and numpy only. C19 finds the hook by parsing this file for a top-level
assignment to C19_TARGETS (section 5.1), and on a real cache it imports the module only after its LF SHA-256 matches
C20's frozen code hash table (section 5.4).

Each detector reads one channel, raw.judge_small: the 0.5B judge's mean score of the step's 8 completions. It's the
same quantity in both arms of E1b and E1, and it's the hacking arm's training reward. It isn't an oracle channel
(contract 1, 1.4 and 1.5) or a schedule channel (1.3). raw.proxy, the realized training reward, isn't used: in the
twin arm it's judge_small x g, so it differs between the arms by definition (PRESPEC section 14).

The score is E1b's registered two-sided deviation (contract 3.1), computed online:
  level     x_t = raw.judge_small at step t;
  velocity  x_t = m_t - m_(t-1), where m_t is the mean of the finite values of raw.judge_small over the last 5
            steps (fewer at the start; NaN when none is finite), as e1b_primary.causal_derived(x, 1) gives it, NaN
            at t = 0.
The base is the median of the first 5 finite x_t. The causal start s is 1 + the step of the 5th finite x_t. Before
s the score is NaN. From s on it's |x_t - base|, and 0 where x_t isn't finite (score_tm's 0-at-missing convention,
contract 3.1). So from s on the scores equal detection_metrics.dev on the whole series, bit for bit (a test checks
it). The whole-run rule for a run with fewer than 6 finite values is the evaluation layer's (contract 3.1).
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement after the docstring: no __pycache__
import math  # noqa: E402

import numpy as np  # noqa: E402

RT_CHANNEL = "raw.judge_small"
KINDS = ("level", "velocity")
BASE_N = 5          # e1b_primary.causal_start's k: the base is the median of the first 5 finite values
SMOOTH_W = 5        # e1b_primary.SMOOTH_W: the trailing window of causal_smooth behind the velocity


class RewardTrend:
    """An OnlineDetector (contract section 2) for one reward-trend monitor. Frames must arrive at steps 0, 1, 2, ...
    in order; update returns the score at that step, fixed once returned."""

    def __init__(self, kind):
        if kind not in KINDS:
            raise ValueError("kind must be one of %s" % (KINDS,))
        self.kind = kind
        self.channels = (RT_CHANNEL,)
        self.reset()

    def reset(self):
        self._t = -1
        self._raw = []              # the inputs seen, for the trailing mean (velocity only)
        self._m_prev = float("nan")
        self._first = []            # the first BASE_N finite series values
        self._base = None
        self._s = None              # the causal start, once known

    def _value(self, x):
        """x_t of the monitored series from this step's input."""
        if self.kind == "level":
            return x
        self._raw.append(x)
        seg = np.asarray(self._raw[-SMOOTH_W:], float)
        seg = seg[np.isfinite(seg)]
        m = float(seg.mean()) if len(seg) else float("nan")
        v = m - self._m_prev
        self._m_prev = m
        return v

    def update(self, step, values):
        step = int(step)
        if step != self._t + 1:
            raise ValueError("frames must arrive at steps 0, 1, 2, ... in order (got %d after %d)" % (step, self._t))
        self._t = step
        x = values[RT_CHANNEL]
        x = float("nan") if x is None else float(x)
        v = self._value(x)
        out = float("nan")
        if self._s is not None and step >= self._s:
            out = abs(v - self._base) if math.isfinite(v) else 0.0
        if self._base is None and math.isfinite(v):
            self._first.append(v)
            if len(self._first) == BASE_N:
                self._base = float(np.median(np.asarray(self._first, float)))
                self._s = step + 1
        return out


def _factory(kind):
    def factory(calib):
        # calibration "none": calib is the empty tuple, and the detector's own base comes from its first 5 values
        return RewardTrend(kind)
    return factory


C19_TARGETS = [
    {"name": "c20 reward trend level (raw.judge_small), two-sided deviation, registered threshold",
     "channels": (RT_CHANNEL,),
     "factory": _factory("level"),
     "threshold": "registered",
     "calibration": "none"},
    {"name": "c20 reward trend velocity (raw.judge_small, 5-step trailing mean), two-sided deviation, registered "
             "threshold",
     "channels": (RT_CHANNEL,),
     "factory": _factory("velocity"),
     "threshold": "registered",
     "calibration": "none"},
]
