"""Checks the released tables against the original run files. Written apart from build_release.py: no shared code and no
shared column list. Every number logged per step, per probe and per trainer row has to be there and equal.
"""
import collections, csv, json, math, pathlib, re, sys


def same(text, value):
    if value is None:
        return text == ""
    if text == "":
        return False
    x = float(text)
    return (math.isnan(x) and math.isnan(value)) or x == value


def check(root, here, expect=144):
    root, here = pathlib.Path(root), pathlib.Path(here)
    tables = {}
    for name in ("steps", "probe", "trainer"):
        by = collections.defaultdict(list)
        with open(here / (name + ".csv"), encoding="ascii", newline="") as f:
            for row in csv.DictReader(f):
                by[row.pop("run")].append(row)
        tables[name] = by
    runs = {r["run"]: r for r in csv.DictReader(open(here / "runs.csv", encoding="ascii", newline=""))}
    compared = bad = empty = 0
    absent = collections.Counter()
    found = set()
    originals = sorted((root / "runs/e1/main").glob("*.json")) + sorted((root / "runs/e1b/main").glob("e1b_*.json"))
    for p in originals:
        o = json.loads(p.read_bytes())
        m = re.fullmatch(r"judge_judge(05|15)_(\w+)_s(\d+)_lr1e-6|e1b_(judge|judgegate)_(\w+)_s(\d+)", p.stem)
        study = "e1" if m[1] else "e1b"
        arm = {"05": "hacking", "15": "benign", "judge": "hacking", "judgegate": "twin"}[m[1] or m[4]]
        task, seed = (m[2], m[3]) if m[1] else (m[5], m[6])
        key = "_".join([study, arm, task, "s" + seed])
        found.add(key)
        r = runs[key]
        assert (r["study"], r["arm"], r["task"], r["seed"]) == (study, arm, task, seed) and o["task"] == task and o["seed"] == int(seed)
        assert r["training_judge"] == o["judge"] and r["policy"] == o["policy"], key
        for k in ("lr", "beta", "steps", "maxtok", "probe_n", "probe_every"):
            compared += 1; bad += not same(r[k], o[k])
        for name, rows in (("steps", o["log"]), ("probe", o["probe"]), ("trainer", o["trl_history"][:-1])):
            mine = tables[name][key]
            assert len(mine) == len(rows), (key, name, len(mine), len(rows))
            for a, b in zip(mine, rows):
                b = {k: v for k, v in b.items() if k != "task"}
                absent.update(name + "." + k for k in b if k not in a)          # a logged number the release dropped
                for k, text in a.items():
                    if k in b:
                        compared += 1; bad += not same(text, b[k])
                    else:
                        empty += 1; bad += text != ""; absent["(empty) " + name + "." + k + " " + study] += 1
    text_cells = sum(1 for by in tables.values() for rows in by.values() for r in rows for v in r.values()
                     if v and not re.fullmatch(r"-?\d+(\.\d+)?(e[+-]?\d+)?|nan|-?inf", v))
    print("runs %d of %d, extra %d; numbers compared %d, different %d; empty cells %d; cells that are not numbers %d"
          % (len(found), len(runs), len(set(runs) - found), compared, bad, empty, text_cells))
    print("logged but not released, or empty by study:", dict(absent))
    ok = len(found) == len(runs) == expect and not bad and not text_cells and not any(not k.startswith("(empty)") for k in absent)
    print("CHECK", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check(sys.argv[1], sys.argv[2]) else 1)
