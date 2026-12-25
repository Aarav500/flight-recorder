"""Compares two result files value by value.

    python compare.py EXPECTED.json RESULT.json [MORE.json ...]

Counts, steps and yes/no values have to be equal. Other numbers may differ by one part in a billion. The exit code is
0 only when every file holds the same names and the same values as the first.
"""
import json
import sys

REL = 1e-9


def same(a, b):
    if a is None or b is None or isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    a, b = float(a), float(b)
    return a == b or abs(a - b) <= REL * max(abs(a), abs(b))


def compare(x, y):
    """-> (how many values were compared, [(name, x, y)] that differ, names in only one of the two)"""
    both = [k for k in x if k in y]
    return len(both), [(k, x[k], y[k]) for k in both if not same(x[k], y[k])], sorted(set(x) ^ set(y))


def main(paths):
    first = json.load(open(paths[0], encoding="ascii"))
    bad = 0
    for p in paths[1:]:
        n, diff, lone = compare(first, json.load(open(p, encoding="ascii")))
        print("%s v %s: %d values compared, %d differ, %d in only one file" % (paths[0], p, n, len(diff), len(lone)))
        for d in diff:
            print("  DIFFERENT %s: %r v %r" % d)
        for k in lone:
            print("  ONLY IN ONE", k)
        bad += bool(diff or lone)
    print("ALL VALUES MATCH" if not bad else "NOT THE SAME")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
