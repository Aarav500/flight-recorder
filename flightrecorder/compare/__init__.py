"""Compare detectors against matched benign runs, all by one rule.

    from flightrecorder import compare as fc
    pairs = fc.load_pairs("examples/logs")
    print(fc.render(fc.compare(MyDetector, pairs)))

signals.py says what a detector is, logs.py what the runs look like on disk, rule.py what the rule is and card.py how
to report it. docs/CUSTOM_DETECTOR.md and docs/REPORTING_PROTOCOL.md are the guides.
"""
from . import event_rule
from .logs import Pair, load_pairs, rows_of
from .rule import (LiveAlarm, compare, compare_many, fisher_one_sided, frame_row, holm, median_interval, newcombe,
                   render, render_many, set_threshold)
from .signals import HIDDEN, LATE, Acceleration, Column, Signal, Velocity, check_signal, registered

__all__ = ["HIDDEN", "LATE", "Acceleration", "Column", "LiveAlarm", "Pair", "Signal", "Velocity", "check_signal",
           "compare", "compare_many", "event_rule", "fisher_one_sided", "frame_row", "holm", "load_pairs",
           "median_interval", "newcombe", "registered", "render", "render_many", "rows_of", "set_threshold"]
