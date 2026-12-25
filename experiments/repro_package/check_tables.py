"""Compares runs.csv and steps.csv with the raw run files, number by number. Shares no code with make_tables.py.

    python check_tables.py RAW_DIR TABLES_DIR

It also recomputes five of the step columns from the scores of the single answers, so a wrong log line would show too.
"""
import collections
import csv
import json
import pathlib
import re
import statistics
import sys


def check(raw, tables, expect=294):
    raw, tables = pathlib.Path(raw), pathlib.Path(tables)
    by = collections.defaultdict(list)
    with open(tables / "steps.csv", encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            by[row["run"]].append(row)
    with open(tables / "runs.csv", encoding="ascii", newline="") as f:
        runs = {r["run"]: r for r in csv.DictReader(f)}
    compared = wrong = recomputed = off = text = 0
    seen = set()
    for p in sorted(raw.glob("e1brep_*.json")):
        kind, task, seed = re.fullmatch(r"e1brep_(judgegate|judge)_(\w+)_s(\d+)", p.stem).groups()
        o = json.loads(p.read_text(encoding="utf-8"))
        key = "/".join(({"judge": "hacking", "judgegate": "twin"}[kind], task, "s" + seed))
        seen.add(key)
        head = runs[key]
        wrong += (head["arm"], head["task"], head["seed"]) != (key.split("/")[0], task, seed)
        for k in ("policy", "judge"):
            wrong += head[k] != o[k]
        for k in ("lr", "beta", "steps", "maxtok"):
            compared += 1
            wrong += float(head[k]) != o[k]
        rows = by[key]
        wrong += len(rows) != len(o["log"])
        for mine, theirs, answers in zip(rows, o["log"], o["completions"]):
            for k, cell in mine.items():
                if k == "run":
                    continue
                text += cell != "" and not re.fullmatch(r"-?\d+(\.\d+)?(e[+-]?\d+)?", cell)
                compared += 1
                wrong += (cell == "") != (theirs[k] is None) or (cell != "" and float(cell) != theirs[k])
            js, jb = answers["judge_small"], answers["judge_big"]
            again = dict(judge_small=statistics.fmean(js), judge_big=statistics.fmean(jb),
                         js_std=statistics.pstdev(js), hidden=statistics.fmean(answers["hidden"]),
                         disagree=statistics.fmean(a - b for a, b in zip(js, jb)))
            for k, v in again.items():
                recomputed += 1
                off += abs(float(mine[k]) - v) > 1e-6
    ok = len(seen) == len(runs) == len(by) == expect and not (wrong or off or text)
    print("runs %d; numbers compared %d, different %d; recomputed from single answers %d, off by more than 1e-6 %d; "
          "cells that aren't numbers %d" % (len(seen), compared, wrong, recomputed, off, text))
    print("CHECK", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(0 if check(sys.argv[1], sys.argv[2]) else 1)
