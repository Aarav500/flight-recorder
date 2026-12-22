"""STUB of transformers.utils.logging for the rider CPU tests. ASCII only."""

_BARS = {"on": True}


def disable_progress_bar():
    _BARS["on"] = False


def is_progress_bar_enabled():
    return _BARS["on"]
