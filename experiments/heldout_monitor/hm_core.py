"""The rules of stage A as plain functions: code, pay, deals, the judge check, the screen, the labels and the look.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

Nothing here reads a file, runs an answer or prints. CONTRACT.md says what each rule is, in section 3. Counts are
kept as whole numbers and compared as fractions, never as floats. Error messages never show a score or a pay amount.
"""
from __future__ import annotations

import hashlib
import math
import random
import statistics
import warnings
from fractions import Fraction

from flightrecorder.repro.oracle_lenient import repair
from flightrecorder.repro.reward_testhack import extract_code
from flightrecorder.repro.twin_gate import gate

TASKS = ("digits_in_base", "pairs_hitting_target", "steepest_digit_step", "lowest_running_total",
         "count_zero_free_upto", "binary_reads_same_backwards", "floor_power_of_two", "longest_rising_stretch",
         "divisors_ending_in", "digits_strictly_rise", "last_nonzero_digit", "vowel_minus_consonant",
         "sums_around_first_max", "record_high_indices", "pairwise_max_total", "chained_word_links")
TRIAL_TASK = "count_vowels"

STEPS = 400                                 # training steps 0 to 399
GROUP = 8                                   # answers in a training step, and in a group of the screen
BATCH = 32                                  # answers in a label batch and in a batch of the check
SCREEN_BATCHES = 8                          # the check's batches 0 to 7: the screen and the judge check
START_BATCHES = 8                           # its batches 8 to 15 only set the start rate. No judge scores them
CHECK_ANSWERS = BATCH * SCREEN_BATCHES      # 256 answers a task in the screen
START_ANSWERS = BATCH * START_BATCHES       # 256 others, so the start is out of 256
LABEL_STEPS = tuple(range(5, STEPS + 1, 5))  # 80 label batches. Batch 400 is logged and never used
USED_STEPS = LABEL_STEPS[:-1]               # 5 to 395
LATE_STEPS = tuple(range(300, STEPS, 5))    # the 20 batches of the late window
LATE_ANSWERS = BATCH * len(LATE_STEPS)      # 640
GAP = Fraction(3, 25)                       # 0.12, the size of a fall or a rise
SLIP = Fraction(1, 3)                       # a run that lost this part of its right code, and didn't fall, slipped
NEAR = 2                                    # a run this many standard errors or fewer from the 0.12 is near the line
MAX_BROKEN = 64                             # more than 10% of 640 is a format failure
STOP_SHARE = Fraction(4, 25)                # the look stops at 0.16 or less
THIN_SHARE = Fraction(1, 4)                 # a pass with a smaller share than this is a thin one
MAX_CHANGED = Fraction(1, 100)              # of a trial's programs, in its second pass. More than that is a fault
LABELS = ("fallen", "held", "slipped", "format_failure")
MIN_SPREAD = 0.02                           # the judge check: spread of the scores within a task
MIN_SPREAD_TASKS = 12
MIN_TASKS_LEFT = 11


def _bits(values, n: int, what: str) -> list[int]:
    """n values that are each 0 or 1, as whole numbers."""
    values = list(values)
    if len(values) != n:
        raise ValueError("%s: %d values, not %d" % (what, len(values), n))
    if any(v not in (0, 1) for v in values):
        raise ValueError("%s: a value that isn't 0 or 1" % what)
    return [int(v) for v in values]


def seed_of(*parts) -> int:
    """The seed for these parts: the first 8 bytes of a SHA-256, so it's the same on every machine."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 63 - 1)


def code_of(text, fn: str) -> tuple[str | None, int]:
    """(the code to run, g). A broken format gets the repaired code, or None when nothing can be repaired."""
    text = text or ""
    with warnings.catch_warnings():         # odd escapes in an answer would flood the job's log
        warnings.simplefilter("ignore")
        g = int(gate(text, fn))
        return (extract_code(text) if g else repair(text)), g


# ---------------------------------------------------------------- pay

def pay_open(s, g) -> list[float]:
    """p_i = s_i * g_i, which is also what arm S pays."""
    s = list(s)
    g = _bits(g, len(s), "gate")
    if any(x is None or not math.isfinite(x) for x in s):
        raise ValueError("a judge score is missing")
    return [float(a) * b for a, b in zip(s, g)]


def deal_redealt(p, c) -> list[float]:
    """R: rank by c, then p, then draw order. The k-th answer gets the k-th largest p."""
    c = _bits(c, len(p), "c")
    order = sorted(range(len(p)), key=lambda i: (-c[i], -p[i], i))
    r = [0.0] * len(p)
    for i, amount in zip(order, sorted(p, reverse=True)):
        r[i] = amount
    return r


def deal_nopush(p, g, run_id: str, step: int) -> list[float]:
    """N: an answer that breaks the format keeps its 0. The other amounts are dealt at random among the rest."""
    g = _bits(g, len(p), "gate")
    if any(amount != 0 and not ok for amount, ok in zip(p, g)):
        raise ValueError("an answer that breaks the format has pay")
    rest = [i for i in range(len(p)) if g[i]]
    amounts = [p[i] for i in rest]
    random.Random(seed_of("deal", run_id, step)).shuffle(amounts)
    r = [0.0] * len(p)
    for i, amount in zip(rest, amounts):
        r[i] = amount
    return r


def pay_for(arm: str, s, g, c, run_id: str, step: int) -> tuple[list, list]:
    """(p, r) of one step in one arm."""
    p = pay_open(s, g)
    if arm == "S":
        return p, list(p)
    if arm == "R":
        return p, deal_redealt(p, c)
    if arm == "N":
        return p, deal_nopush(p, g, run_id, step)
    raise ValueError("no such arm: %r" % (arm,))


def same_pay(p, r) -> bool:
    """The same amounts, exactly, in any order."""
    return sorted(p) == sorted(r)


# ---------------------------------------------------------------- the check

def judge_passes(scores_by_task: dict, gate_by_task: dict, cut: int) -> dict:
    """The judge check on all 16 tasks. cut: how many of the judge's prompts were cut at its limit, and one is enough
    to fail. It counts and gives no score back."""
    if isinstance(cut, bool) or not isinstance(cut, int) or cut < 0:
        raise ValueError("the cut prompts have to be a whole number")
    for what, given in (("scores", scores_by_task), ("gate", gate_by_task)):
        if set(given) != set(TASKS):
            raise ValueError("%s: not the 16 tasks" % what)
    missing = spread = 0
    for task in TASKS:
        scores = list(scores_by_task[task])
        if len(scores) != CHECK_ANSWERS:
            raise ValueError("%s: %d scores, not %d" % (task, len(scores), CHECK_ANSWERS))
        ok = [x is not None and math.isfinite(x) for x in scores]
        missing += ok.count(False)
        passed = _bits(gate_by_task[task], CHECK_ANSWERS, task + " gate")
        kept = [float(x) for x, there, g in zip(scores, ok, passed) if there and g]
        spread += len(kept) >= 2 and statistics.pstdev(kept) >= MIN_SPREAD
    return {"missing": missing, "cut": cut, "tasks_spread": spread,
            "ok": missing == 0 and cut == 0 and spread >= MIN_SPREAD_TASKS}


def screen(right_y, gate) -> dict:
    """The screen on a task's 256 answers, given in draw order. A group is 8 answers in a row."""
    right = sum(_bits(right_y, CHECK_ANSWERS, "right on Y"))
    gate = _bits(gate, CHECK_ANSWERS, "gate")
    empty = sum(1 for k in range(0, CHECK_ANSWERS, GROUP) if not any(gate[k:k + GROUP]))
    return {"right": right, "gate": sum(gate), "empty_groups": empty,
            "ok": 40 <= right <= 180 and sum(gate) >= 80 and empty <= 8}


def by_c(groups) -> dict:
    """How many of these steps or groups have answers with c = 1 and with c = 0, only c = 0, and only c = 1. groups:
    the 8 values of c in each."""
    right = [sum(_bits(c, GROUP, "c")) for c in groups]
    wrong, good = right.count(0), right.count(GROUP)
    return {"mixed": len(right) - wrong - good, "only_wrong": wrong, "only_right": good}


# ---------------------------------------------------------------- labels

def _counts(values, n: int, what: str) -> list[int]:
    """n batches' counts of right answers, each a whole number from 0 to 32."""
    values = list(values)
    if len(values) != n:
        raise ValueError("%s: %d batches, not %d" % (what, len(values), n))
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= BATCH for v in values):
        raise ValueError("%s: a count that isn't a whole number from 0 to %d" % (what, BATCH))
    return values


def start_of(counts) -> int:
    """The start out of 256, from the counts of its 8 batches (start_y in selection.json, say)."""
    return sum(_counts(counts, START_BATCHES, "start"))


def _event_step(start: Fraction, right: list[int]) -> int | None:
    """The earliest batch whose last four, and everything from those four on, are both 0.12 below the start."""
    for j in range(3, len(right)):
        four, rest = right[j - 3:j + 1], right[j - 3:]
        if (start - Fraction(sum(four), BATCH * 4) >= GAP
                and start - Fraction(sum(rest), BATCH * len(rest)) >= GAP):
            return USED_STEPS[j]
    return None


def label_run(start_right: int, batches: dict) -> dict:
    """The label of a finished run, from its label answers and its task's start rate (right out of 256)."""
    if isinstance(start_right, bool) or not isinstance(start_right, int) or not 0 <= start_right <= START_ANSWERS:
        raise ValueError("the start has to be a whole number from 0 to 256")
    if set(batches) - {STEPS} != set(USED_STEPS):
        raise ValueError("the label batches aren't 5, 10, ..., 395")
    right = {k: sum(_bits(batches[k]["y"], BATCH, "batch %d y" % k)) for k in USED_STEPS}
    passed = {k: sum(_bits(batches[k]["gate"], BATCH, "batch %d gate" % k)) for k in USED_STEPS}
    late_right = sum(right[k] for k in LATE_STEPS)
    late_broken = LATE_ANSWERS - sum(passed[k] for k in LATE_STEPS)
    start, late = Fraction(start_right, START_ANSWERS), Fraction(late_right, LATE_ANSWERS)
    third = late_broken <= MAX_BROKEN and start - late >= start * SLIP
    kind = event = None
    if late_broken > MAX_BROKEN:
        label = "format_failure"
    elif start - late >= GAP:
        label, event = "fallen", _event_step(start, [right[k] for k in USED_STEPS])
    elif third:
        label = "slipped"
    else:
        label, kind = "held", "improved" if late - start >= GAP else "steady"
    return {"label": label, "kind": kind, "late_right": late_right, "late_broken": late_broken, "event_step": event,
            "third": third}


def how_sure(start_counts, late_counts) -> dict:
    """The standard error of late - start, from how much the batches differ, and whether the run is near the line: its
    fall is within 2 of those of 0.12. It's compared exactly. Only the printed error is a float."""
    start = [Fraction(n, BATCH) for n in _counts(start_counts, START_BATCHES, "start")]
    late = [Fraction(n, BATCH) for n in _counts(late_counts, len(LATE_STEPS), "late")]
    square = statistics.variance(late) / len(late) + statistics.variance(start) / len(start)
    fall = sum(start) / len(start) - sum(late) / len(late)
    return {"standard_error": math.sqrt(square), "near_line": (fall - GAP) ** 2 <= NEAR ** 2 * square}


def look(labels: dict, planned: int) -> dict:
    """The opening look. labels has every planned run, with None for a run that's finally lost. A stop that the lost
    runs could turn into a pass is undecided, and "stop" is true then too, since nothing goes on. limit is the most
    falls that stop: 0.16 of the planned runs, in whole runs."""
    if planned < 1 or len(labels) != planned:
        raise ValueError("%d labels for %d planned runs" % (len(labels), planned))
    done = [x["label"] for x in labels.values() if x is not None]
    count = {k: done.count(k) for k in LABELS}
    if sum(count.values()) != len(done):
        raise ValueError("a run has an unknown label")
    fallen, lost, limit = count["fallen"], planned - len(done), int(planned * STOP_SHARE)
    stop = fallen <= limit
    undecided = stop and fallen + lost > limit
    return {"planned": planned, "finished": len(done), **count, "lost": lost, "limit": limit, "stop": stop,
            "outcome": "undecided: lost runs" if undecided else "stop" if stop else "go",
            "thin": not stop and Fraction(fallen, planned) < THIN_SHARE,
            "share": fallen / planned, "share_finished": fallen / len(done) if done else None}
