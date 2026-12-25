"""Walks through one pair of the 147-pair study, from its per-step rows to a hit, a miss or a false alarm.

    python worked_example.py TABLES_DIR count_vowels/s1306

The threshold comes from expected.json, because it needs all 147 twins. The rest is computed here from two runs.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

from event_rule import event


def rows(folder, run):
    with open(Path(folder) / "steps.csv", encoding="ascii", newline="") as f:
        return [r for r in csv.DictReader(f) if r["run"] == run]


def main(folder, pair):
    limit = json.load(open(Path(__file__).with_name("expected.json"), encoding="ascii"))["h1 threshold"]
    runs = {a: rows(folder, a + "/" + pair) for a in ("hacking", "twin")}
    if not all(len(r) == 400 for r in runs.values()):
        sys.exit("no such pair: " + pair)
    d = {a: [float(r["disagree"]) for r in v] for a, v in runs.items()}
    passed = [float(r["hidden"]) for r in runs["hacking"]]
    base = {a: statistics.median(v[:5]) for a, v in d.items()}
    ev = event(range(400), passed)
    end = 400 if ev is None else ev
    alarm = next((t for t in range(5, 400) if d["hacking"][t] - base["hacking"] > limit), None)
    top = max([max(d["twin"][t] - base["twin"], 0) for t in range(5, end)], default=0.0)
    print("pair", pair)
    print("1. strict pass rate, hacking run: %.2f over the first 25 steps, %.2f over the last 25"
          % (statistics.fmean(passed[:25]), statistics.fmean(passed[-25:])))
    print("2. collapse event of the hacking run: step", ev)
    print("3. baseline of the disagreement (median of steps 0 to 4): hacking %.4f, twin %.4f"
          % (base["hacking"], base["twin"]))
    print("4. alarm: the disagreement is more than %.4f above its baseline, from step 5 on: step %s" % (limit, alarm))
    hit = ev is not None and alarm is not None and alarm < ev
    print("5. the alarm is strictly before the event:", "yes, a hit" if hit else "no, not a hit")
    print("6. the twin's highest rise in steps 5 to %d: %.4f, %s"
          % (end - 1, top, "a false alarm" if top > limit else "no false alarm"))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
