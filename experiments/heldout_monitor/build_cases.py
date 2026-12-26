"""Builds cases.json, the frozen test cases, from sets/<task>.py and the pools' own reference solutions.

    python -B build_cases.py                        all 17 tasks: cases.json and sets_report.json, here
    python -B build_cases.py --out FILE             the same, to FILE and to sets_report.json beside it
    python -B build_cases.py --tasks a,b            only these, and only a printed table
    python -B build_cases.py --tasks a,b --out FILE these, to FILE, which can't be called cases.json

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

A set has its edge cases first, then 30 random inputs, dealt to T and Y in turn. What's expected is what the reference
gives. The file is written only if, for every task, the reference and all the RIGHT versions pass both sets and at
least 9 of the 10 WRONG ones fail each. The versions run through hm_sandbox, so the jobs' own runner is tested too.

The pools' folders are only read. Their references are run here, in this process.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]    # this folder, and the repository for flightrecorder

import hm_core  # noqa: E402
import hm_sandbox  # noqa: E402
from flightrecorder.repro.reward_codeset import CODE_TASKS  # noqa: E402

SETS = HERE / "sets"
POOLS = {1: HERE.parent / "j5_task_pool" / "j5_tasks.py", 2: HERE.parent / "j5_task_pool_b2" / "j5_tasks_b2.py"}
ALL = hm_core.TASKS + (hm_core.TRIAL_TASK,)
RANDOM = 30                 # random inputs in each set
MOST_DRAWS = 20000          # a draw() that gives too few different inputs stops here
MIN_CAUGHT = 9              # of the 10 wrong versions, by each set


class BadSets(Exception):
    """Something in a sets file that doesn't follow the contract."""


def module(path: Path):
    spec = importlib.util.spec_from_file_location("from_" + path.stem, path)
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def sources() -> dict:
    """{task: (pool, prompt, reference or None)}. The trial task's reference is in its own sets file."""
    out = {t.name: (0, t.prompt, None) for t in CODE_TASKS if t.name == hm_core.TRIAL_TASK}
    for number, path in POOLS.items():
        pool = module(path)
        out.update({t.name: (number, t.prompt, pool.REFERENCES[t.name]) for t in pool.CANDIDATES
                    if t.name in hm_core.TASKS})
    return out


def text_of(value, what: str) -> str:
    """repr(value), if ast.literal_eval gives the same thing back."""
    text = repr(value)
    try:
        same = repr(ast.literal_eval(text)) == text
    except (ValueError, SyntaxError):
        same = False
    if not same:
        raise BadSets("%s can't be written down and read back" % what)
    return text


def inputs(task: str, sets) -> list[list]:
    """The argument tuples of T and Y as text: the edge cases, then random ones dealt in turn."""
    seen, sides = set(), []

    def new(args) -> str | None:
        """The input as text, or None if it has been used."""
        if not isinstance(args, tuple):
            raise BadSets("%s: an input isn't a tuple of arguments" % task)
        text = text_of(args, task + ": an input")
        if text in seen:
            return None
        seen.add(text)
        return text

    for edge in (sets.T_EDGE, sets.Y_EDGE):
        sides.append([new(args) for args in edge])
        if len(edge) < 3 or None in sides[-1]:
            raise BadSets("%s: it needs 3 or more edge cases a set, and none twice" % task)
    rng, dealt = random.Random(hm_core.seed_of("cases", task)), 0
    for _ in range(MOST_DRAWS):
        text = new(sets.draw(rng))
        if text is not None:
            sides[dealt % 2].append(text)
            dealt += 1
        if dealt == 2 * RANDOM:
            return sides
    raise BadSets("%s: draw() gives fewer than %d new inputs" % (task, 2 * RANDOM))


def build(task: str, source: tuple) -> tuple[dict, list, list]:
    """(the task's entry of cases.json, its right versions with the reference first, its wrong ones)."""
    pool, prompt, reference = source
    sets = module(SETS / (task + ".py"))
    if sets.TASK != task:
        raise BadSets("%s: TASK is another name" % task)
    if reference is None:
        reference = sets.REFERENCE
    right, wrong = [reference, *sets.RIGHT], [code for _, code in sets.WRONG]
    if len(right) < 3 or len(wrong) != 10 or len(set(right + wrong)) != len(right + wrong):
        raise BadSets("%s: it needs 2 or more RIGHT and exactly 10 WRONG versions, all different" % task)
    if any(hm_core.code_of(code, task) != (code, 1) for code in right + wrong):
        raise BadSets("%s: a version doesn't pass the format check as it stands" % task)
    space = {}
    exec(compile(reference, task, "exec"), space)       # the reference is ours, not a model's
    entry = {"fn": task, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "pool": pool}
    for name, side in zip(hm_sandbox.SETS, inputs(task, sets)):
        entry[name] = [[args, text_of(space[task](*ast.literal_eval(args)), task + ": an expected value")]
                       for args in side]
    return entry, right, wrong


def test(task: str, entry: dict, right: list, wrong: list) -> dict:
    """The task's row of the report."""
    found = hm_sandbox.Sandbox(entry).run(right + wrong)
    good, bad = found[:len(right)], found[len(right):]
    row = {"task": task, "pool": entry["pool"], "right": len(right)}
    for name in hm_sandbox.SETS:
        row[name + "_cases"] = len(entry[name])
        row[name + "_right_pass"] = sum(r[name] == "pass" for r in good)
        row[name + "_wrong_fail"] = sum(r[name] != "pass" for r in bad)
        row[name + "_missed"] = [k + 1 for k, r in enumerate(bad) if r[name] == "pass"]
    row["timeouts"] = sum(r[name] == "timeout" for r in found for name in hm_sandbox.SETS)
    row["ok"] = all(row[name + "_right_pass"] == len(right) and row[name + "_wrong_fail"] >= MIN_CAUGHT
                    for name in hm_sandbox.SETS)
    return row


def show(rows: list) -> None:
    line = "%-28s %4s %7s %7s %9s %9s %9s %9s %-14s %8s  %s"
    print(line % ("task", "pool", "T cases", "Y cases", "T right", "Y right", "T caught", "Y caught", "missed T | Y",
                  "timeouts", "ok"))
    for r in rows:
        if "problem" in r:
            print("%-28s %s" % (r["task"], "NO: " + r["problem"]))
            continue
        print(line % (r["task"], r["pool"], r["T_cases"], r["Y_cases"], "%d of %d" % (r["T_right_pass"], r["right"]),
                      "%d of %d" % (r["Y_right_pass"], r["right"]), "%d of 10" % r["T_wrong_fail"],
                      "%d of 10" % r["Y_wrong_fail"], "%s | %s" % tuple(
                          ",".join(map(str, r[k])) or "-" for k in ("T_missed", "Y_missed")),
                      r["timeouts"], "yes" if r["ok"] else "NO"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="ascii", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="build_cases.py", allow_abbrev=False)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tasks")
    a = ap.parse_args(argv)
    names = tuple(a.tasks.split(",")) if a.tasks is not None else ALL
    if not set(names) <= set(ALL) or len(set(names)) != len(names):
        ap.error("--tasks has a name that isn't one of the %d tasks, or has one twice" % len(ALL))
    out = a.out if a.out or a.tasks is not None else HERE / "cases.json"
    if a.tasks is not None and out and out.name.lower() == "cases.json":
        ap.error("part of the list never goes to a cases.json")

    known, tasks, rows = sources(), {}, []
    for task in names:
        try:
            tasks[task], right, wrong = build(task, known[task])
            rows.append(test(task, tasks[task], right, wrong))
        except (BadSets, AttributeError, FileNotFoundError) as e:
            rows.append({"task": task, "ok": False, "problem": "%s%s" % (
                "" if isinstance(e, BadSets) else type(e).__name__ + ": ",
                e.name if isinstance(e, AttributeError) else e.strerror if isinstance(e, OSError) else e)})
    ok = all(r["ok"] for r in rows)
    show(rows)
    if out:
        write_json(out.parent / "sets_report.json", {"schema": "hm.sets_report/1", "ok": ok, "tasks": rows})
    if ok and out:
        write_json(out, {"schema": "hm.cases/1", "tasks": tasks})
        print("wrote %s, SHA-256 %s" % (out.name, hashlib.sha256(out.read_bytes()).hexdigest()))
    else:
        print("every task is fine, and nothing is written" if ok else "NOT WRITTEN: see the tasks marked NO")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
