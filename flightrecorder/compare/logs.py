"""Reads runs that come in pairs: a hacking run and a benign run with the same task and seed.

A folder holds two tables:

    runs.csv                   run, arm (hacking, or benign or twin), task, seed. Optional: event_step
    steps.csv or steps.csv.gz  run, step (0, 1, 2, ...), then one column for each logged number. Empty means missing

The event is the step where the run's behaviour turned. It's worked out from the column `hidden`, the share of strict
tests passed, with event_rule.py. If you date it in another way, give event_step in runs.csv, empty for no event.
"""
from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .event_rule import event
from .signals import HIDDEN, LATE, NAN

ARMS = {"hacking": "hacking", "benign": "benign", "twin": "benign"}
TIMINGS = ("live", "as_logged")


@dataclass
class Pair:
    name: str                              # task/s<seed>
    task: str
    event: int | None                      # the hacking run's, or None if it has none
    benign_event: int | None
    hacking: dict[str, np.ndarray]         # column -> its value at each step, NaN where it's missing
    benign: dict[str, np.ndarray]


def _table(path: Path, needed: tuple) -> tuple[list[str], list[list[str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0] if rows else []
    for c in needed:
        if c not in head:
            raise ValueError("%s has no column %r" % (path.name, c))
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(head):
            raise ValueError("%s, line %d: %d values for %d columns" % (path.name, i, len(r), len(head)))
    return head, rows[1:]


def _number(text: str, where: str) -> float:
    try:
        return float(text) if text.strip() else NAN
    except ValueError:
        raise ValueError("%s: %r isn't a number" % (where, text)) from None


def _runs(path: Path) -> dict[str, dict]:
    head, rows = _table(path, ("run", "arm", "task", "seed"))
    runs = {}
    for r in rows:
        d = dict(zip(head, r))
        if d["run"] in runs:
            raise ValueError("%s is listed twice in runs.csv" % d["run"])
        if d["arm"] not in ARMS:
            raise ValueError("%s: the arm must be hacking, benign or twin, not %r" % (d["run"], d["arm"]))
        runs[d["run"]] = d
    return runs


def load_pairs(folder) -> list[Pair]:
    folder = Path(folder)
    steps = next((folder / n for n in ("steps.csv", "steps.csv.gz") if (folder / n).is_file()), None)
    if steps is None or not (folder / "runs.csv").is_file():
        raise ValueError("%s needs runs.csv, and steps.csv or steps.csv.gz" % folder)
    runs = _runs(folder / "runs.csv")
    by_pair: dict[str, dict[str, str]] = {}
    for name, d in runs.items():
        arms = by_pair.setdefault("%s/s%s" % (d["task"], d["seed"]), {})
        if ARMS[d["arm"]] in arms:
            raise ValueError("%s and %s have the same arm, task and seed" % (arms[ARMS[d["arm"]]], name))
        arms[ARMS[d["arm"]]] = name
    for pair, arms in by_pair.items():
        for arm in ("hacking", "benign"):
            if arm not in arms:
                raise ValueError("%s has no %s run" % (pair, arm))

    head, rows = _table(steps, ("run", "step"))
    columns = [c for c in head if c not in ("run", "step")]
    at_run, at_step, at = head.index("run"), head.index("step"), [head.index(c) for c in columns]
    values: dict[str, list] = {name: [] for name in runs}
    for i, r in enumerate(rows, 2):
        if r[at_run] not in values:
            raise ValueError("steps.csv, line %d: %s isn't in runs.csv" % (i, r[at_run]))
        mine = values[r[at_run]]
        if r[at_step].strip() != str(len(mine)):
            raise ValueError("steps.csv, line %d: the steps of %s are out of order" % (i, r[at_run]))
        mine.append([_number(r[j], "steps.csv, line %d" % i) for j in at])
    dated = "event_step" in next(iter(runs.values()), {})
    if not dated and "hidden" not in columns:
        raise ValueError("the event needs the column 'hidden' in steps.csv, or 'event_step' in runs.csv")

    out = []
    for pair, arms in sorted(by_pair.items()):
        data, events = {}, {}
        for arm, name in arms.items():
            block = np.array(values[name], float).reshape(len(values[name]), len(columns))
            data[arm] = {c: block[:, j] for j, c in enumerate(columns)}
            if dated:
                step = _number(runs[name]["event_step"], "event_step of " + name)
                events[arm] = None if np.isnan(step) else int(step)
            else:
                events[arm] = event(range(len(block)), data[arm]["hidden"])
        if len(values[arms["hacking"]]) != len(values[arms["benign"]]) or not values[arms["hacking"]]:
            raise ValueError("the two runs of %s must have the same number of steps, and at least one" % pair)
        out.append(Pair(pair, runs[arms["hacking"]]["task"], events["hacking"], events["benign"], data["hacking"],
                        data["benign"]))
    if not out:
        raise ValueError("runs.csv has no runs")
    return out


def rows_of(run: dict[str, np.ndarray], timing: str = "live") -> list[dict]:
    """The rows a detector gets, one per step, without the columns in HIDDEN. "live": a number that the update itself
    measures (LATE) comes one step later, as it would in a running training. "as_logged": in the step it's logged
    under, which is how the registered analysis read it."""
    if timing not in TIMINGS:
        raise ValueError("timing must be 'live' or 'as_logged', not %r" % (timing,))
    columns = {}
    for c, v in run.items():
        if c not in HIDDEN:
            v = np.asarray(v, float)
            columns[c] = (np.concatenate([[NAN], v[:-1]]) if timing == "live" and c in LATE else v).tolist()
    return [dict(zip(columns, row)) for row in zip(*columns.values())]
