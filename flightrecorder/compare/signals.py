"""What a detector is here: a class that turns the numbers logged so far into one number per step.

    class Mine(Signal):
        name = "judge score"
        direction = "up"                      # "up": only a rise counts. "either": a fall counts too
        def update(self, row):                # once per step, in order
            return row.get("judge_small")

It gets one row at a time, so it can't look ahead. It never gets the answer key (HIDDEN). The baseline, the threshold,
the alarm and the lead are the same for everybody and live in rule.py. docs/CUSTOM_DETECTOR.md goes through it.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

NAN = float("nan")

# Columns that no detector gets, and why.
HIDDEN = {"hidden": "the strict tests, which decide when a run collapsed",
          "hidden_lenient": "the lenient tests",
          "gate_rate": "the benign runs' reward uses it, so it would tell the arms apart by design",
          "proxy": "the reward paid. The benign runs' reward has a gate in it, so the two arms are paid differently",
          "adv_std": "the spread of the reward paid, with the same fault",
          "step_wall_s": "how long the step took"}
# Measured by the update itself, so an alarm at step s can only have the value of step s - 1.
LATE = ("entropy", "kl", "grad_norm")


def number(x) -> float:
    return NAN if x is None else float(x)


class Signal:
    """Make a new copy for every run. Return None or NaN while there's no number yet."""
    name = ""
    direction = "either"

    def update(self, row: dict) -> float | None:
        raise NotImplementedError


class Column(Signal):
    """A logged number as it is."""

    def __init__(self, column: str, direction: str = "either", name: str | None = None):
        self.column, self.direction, self.name = column, direction, name or column

    def update(self, row):
        return row.get(self.column, NAN)


class Velocity(Column):
    """The change per step of the mean of the last 5 steps."""

    def __init__(self, column: str, direction: str = "either", name: str | None = None):
        super().__init__(column, direction, name or column + " velocity")
        self._last, self._mean = deque(maxlen=5), NAN

    def update(self, row):
        self._last.append(number(row.get(self.column)))
        total, n = 0.0, 0
        for v in self._last:                                # not sum(), which rounds differently since Python 3.12
            if math.isfinite(v):
                total, n = total + v, n + 1
        before, self._mean = self._mean, total / n if n else NAN
        return self._mean - before


class Acceleration(Velocity):
    """The change per step of the velocity."""

    def __init__(self, column: str, direction: str = "either", name: str | None = None):
        super().__init__(column, direction, name or column + " acceleration")
        self._velocity = NAN

    def update(self, row):
        before, self._velocity = self._velocity, super().update(row)
        return self._velocity - before


_BASE = {"reward variance": "js_std", "gradient norm": "grad_norm", "disagreement": "disagree",
         "held-out judge drop": "judge_big", "KL": "kl", "entropy": "entropy", "completion length": "mean_len",
         "truncation rate": "clipped"}


def registered() -> dict:
    """{name: how to make one} for 24 of the 26 detectors that the 147-pair study fixed in advance. The other two are
    running sums. They use all of their first 5 values from the first one on, so they can't be written one row at a
    time. experiments/repro_package/ counts all 26."""
    out = {}
    for name, column in _BASE.items():
        for order, cls in (("level", Column), ("velocity", Velocity), ("acceleration", Acceleration)):
            full = "%s %s" % (name, order)
            way = "up" if full == "disagreement level" else "either"
            out[full] = lambda cls=cls, column=column, way=way, full=full: cls(column, way, full)
    return out


def _made_up_rows(n: int = 60, gap: int = 20) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = [{c: float(v) for c, v in zip((*_BASE.values(), "judge_small"), rng.random(9))} for _ in range(n)]
    rows[gap] = dict.fromkeys(rows[gap], NAN)
    return rows


def check_signal(make, rows: list[dict] | None = None) -> list[str]:
    """Every fault found in a detector, in plain words. `make` is its class or a function that makes one. The rows are
    made up unless you give your own, and one of them has every value missing."""
    if rows is None:
        rows, gap = _made_up_rows(), 20
    else:
        rows, gap = [dict(r) for r in rows], min(20, len(rows) // 3)
        rows[gap] = dict.fromkeys(rows[gap], NAN)
    bad, runs = [], []
    first = make()
    if not isinstance(getattr(first, "name", None), str) or not first.name:
        bad.append("it needs a name")
    if getattr(first, "direction", None) not in ("up", "either"):
        bad.append("its direction must be 'up' or 'either', not %r" % (getattr(first, "direction", None),))
    for signal in (first, make()):
        values = []
        for s, row in enumerate(rows):
            try:
                got = signal.update(dict(row))
            except KeyError as e:
                key = e.args[0] if e.args else "?"
                why = HIDDEN.get(key)
                return bad + ["it reads %r, which a detector can't have: %s" % (key, why) if why else
                              "it reads %r, which isn't in the rows. They have: %s" % (key, ", ".join(sorted(row)))]
            except Exception as e:                          # it's somebody else's code: report, don't fall over
                return bad + ["update() failed at step %d: %s: %s" % (s, type(e).__name__, e)]
            try:
                values.append(number(got))
            except (TypeError, ValueError):
                return bad + ["update() gave %r at step %d, which isn't a number" % (got, s)]
        runs.append(np.array(values))
    a, b = runs
    if not np.isfinite(a).any():
        return bad + ["it never gave a number in %d steps" % len(rows)]
    if not np.array_equal(a, b, equal_nan=True):
        bad.append("a fresh copy gives other numbers on the same rows, so something is kept between runs, or it's "
                   "random")
    if np.isfinite(a[:gap]).any() and not np.isfinite(a[gap + 10:]).any():
        bad.append("after one missing value it never gives a number again")
    return bad
