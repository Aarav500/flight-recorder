"""A detector of your own, in one class. docs/CUSTOM_DETECTOR.md goes through it line by line.

    python -m flightrecorder.compare examples/logs --detector examples/custom_detector.py:CutOffVelocity

This one watches how fast the share of cut-off answers changes. It isn't a new idea: it's one of the 26 detectors that
the 147-pair study fixed in advance, and there it told the arms apart no better than chance (19 hits against 15 false
alarms, p = 0.29). It's here to show the form.
"""
import math

from flightrecorder.compare import Signal


class CutOffVelocity(Signal):
    name = "cut-off answers, change per step"
    direction = "either"                        # a fall counts as much as a rise

    def __init__(self):                         # a new copy is made for every run, so start empty
        self.last_five = []
        self.mean = math.nan

    def update(self, row):                      # called once per step, with that step's numbers only
        self.last_five = (self.last_five + [row.get("clipped", math.nan)])[-5:]
        there = [v for v in self.last_five if math.isfinite(v)]
        before, self.mean = self.mean, sum(there) / len(there) if there else math.nan
        return self.mean - before               # NaN until there are two means, and that's fine
