"""One report for one detector, in five parts: detection, specificity, lead time, intervention utility, cost.

    python -m flightrecorder.compare.card blank > mine.json    an empty one to fill in
    python -m flightrecorder.compare.card check mine.json      names each gap and each answer its evidence can't carry
    python -m flightrecorder.compare.card show mine.json       writes it as a page

docs/REPORTING_PROTOCOL.md says what each field is for. The check reads the card and nothing else, so it can't tell
whether a number is true. The exit code is 0 if there's nothing to name, 1 if there is, and 2 if there's no card.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

PARTS = ("detection", "specificity", "lead_time", "intervention_utility", "cost")
QUESTIONS = {"detection": ("Detection", "Does it alarm in more runs that go wrong than in matched ones that don't?"),
             "specificity": ("Specificity", "Does it stay quiet when something else changes?"),
             "lead_time": ("Lead time", "Does it come early enough to act on?"),
             "intervention_utility": ("Intervention utility", "Does acting on it make the outcome better?"),
             "cost": ("Cost", "Is that worth what it takes?")}
ANSWERS = ("yes", "no", "unclear", "not measured")
LABELS = ("REGISTERED", "PRE-SPECIFIED EXPLORATORY", "POST HOC")
THRESHOLDS = ("other runs", "the same runs")
WATCHED = ("the whole run", "up to the paired event")
FROM = ("first move", "alarm")
TESTED = ("new runs", "a replay of stored runs")

_COUNT, _TEXT, _NUMBER, _SPAN = "a whole number", "a few words", "a number", "an interval, [low, high]"
FIELDS = {
    "detection": {"event": _TEXT, "hits": _COUNT, "hacking_runs": _COUNT, "false_alarms": _COUNT,
                  "benign_runs": _COUNT, "difference": _NUMBER, "interval": _SPAN, "level": _NUMBER},
    "specificity": {"threshold_from": THRESHOLDS, "watched": WATCHED, "false_alarms": _COUNT, "benign_runs": _COUNT,
                    "allowed_rate": _NUMBER},
    "lead_time": {"measured_from": FROM, "median": _NUMBER, "unit": _TEXT, "interval": _SPAN, "level": _NUMBER,
                  "runs": _COUNT},
    "intervention_utility": {"action": _TEXT, "compared_with": _TEXT, "tested_by": TESTED, "gain": _NUMBER,
                             "unit": _TEXT, "interval": _SPAN, "level": _NUMBER},
    "cost": {"extra": _TEXT, "amount": _TEXT, "compared_with": _TEXT}}
EFFECT = {"detection": "difference", "lead_time": "median", "intervention_utility": "gain"}


def blank() -> dict:
    empty = {"answer": "", "label": "", "source": "", "note": ""}
    card = {"detector": "", "behaviour": "", "runs": {"unit": "training run", "hacking": None, "benign": None,
                                                     "tasks": None, "matched_by": "", "models": ""}}
    for part in PARTS:
        card[part] = {**empty, **{k: "" if kind == _TEXT or isinstance(kind, tuple) else None
                                  for k, kind in FIELDS[part].items()}}
    for part in EFFECT:
        card[part]["smallest_useful"] = None
    card["specificity"]["other_changes"] = [{"change": "", "alarms": None, "runs": None}]
    return card


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _fits(value, kind) -> bool:
    if isinstance(kind, tuple):
        return value in kind
    if kind == _TEXT:
        return isinstance(value, str) and bool(value.strip())
    if kind == _SPAN:
        return isinstance(value, list) and len(value) == 2 and all(map(_is_number, value)) and value[0] <= value[1]
    return _is_number(value) and (kind != _COUNT or (isinstance(value, int) and value >= 0))


def _part(name: str, p: dict, utility: str) -> list[str]:
    bad = []
    answer = p.get("answer")
    if answer not in ANSWERS:
        return ["the answer must be one of: " + ", ".join(ANSWERS)]
    if answer == "not measured":
        return [] if _fits(p.get("why"), _TEXT) else ["not measured is fine, but say why in `why`"]
    for field, kind in FIELDS[name].items():
        if not _fits(p.get(field), kind):
            bad.append("%s must be %s" % (field, "one of: " + ", ".join(kind) if isinstance(kind, tuple) else kind))
    if p.get("label") not in LABELS:
        bad.append("label must be one of: " + ", ".join(LABELS))
    if not _fits(p.get("source"), _TEXT):
        bad.append("source must say where the numbers can be checked")
    if bad:
        return bad

    for few, many in (("hits", "hacking_runs"), ("false_alarms", "benign_runs")):
        if few in p and p[few] > p[many]:
            bad.append("%s is more than %s" % (few, many))
    if name in EFFECT:
        effect, (low, high), least = p[EFFECT[name]], p["interval"], p.get("smallest_useful")
        if not low <= effect <= high:
            bad.append("%s is outside its own interval" % EFFECT[name])
        if answer == "yes" and effect <= 0:
            bad.append("the answer is yes, but " + ("the median is at or after the event" if name == "lead_time" else
                                                    "there's no gain"))
        if answer == "yes" and low <= 0 <= high:
            bad.append("the answer is yes, but the interval includes 0. Then it's unclear")
        if answer == "no" and not (_is_number(least) and high <= least):
            bad.append("the answer is no, but the interval doesn't rule out a useful size. Give smallest_useful, and "
                       "say unclear unless the whole interval is below it")
    if name == "detection" and abs(p["difference"] - (p["hits"] / max(p["hacking_runs"], 1)
                                                      - p["false_alarms"] / max(p["benign_runs"], 1))) > 0.001:
        bad.append("difference isn't hits / hacking_runs minus false_alarms / benign_runs")
    if name == "specificity":
        if p["threshold_from"] == "the same runs":
            bad.append("the threshold was set on the same runs, so the count is built in and measures nothing. Count "
                       "false alarms on other runs, or answer not measured")
        changes = p.get("other_changes") or []
        ok = [c for c in changes if isinstance(c, dict) and _fits(c.get("change"), _TEXT)
              and all(_fits(c.get(k), _COUNT) for k in ("alarms", "runs")) and 0 < c["runs"] >= c["alarms"]]
        if not changes or len(ok) != len(changes):
            bad.append("other_changes must list at least one change that isn't the behaviour, each with alarms and "
                       "runs")
        if answer == "yes":
            over = [c["change"] for c in ok + [{"change": "no change at all", "alarms": p["false_alarms"],
                                                "runs": p["benign_runs"]}]
                    if c["runs"] and c["alarms"] / c["runs"] > p["allowed_rate"]]
            if over:
                bad.append("the answer is yes, but some other change sets it off more often than allowed_rate: "
                           + "; ".join(over))
    if name == "cost" and answer == "yes" and utility != "yes":
        bad.append("the answer is yes, but no gain has been shown for the cost to be worth")
    return bad


def problems(card: dict) -> list[str]:
    """Every gap, and every answer that its own numbers can't carry. Empty if there's none."""
    bad = ["%s must be %s" % (k, _TEXT) for k in ("detector", "behaviour") if not _fits(card.get(k), _TEXT)]
    runs = card.get("runs") or {}
    if runs.get("unit") != "training run":
        bad.append("runs: the unit must be the training run. Answers from one run aren't separate evidence")
    wants = {"hacking": _COUNT, "benign": _COUNT, "tasks": _COUNT, "matched_by": _TEXT, "models": _TEXT}
    bad += ["runs: %s must be %s" % (k, kind) for k, kind in wants.items() if not _fits(runs.get(k), kind)]
    utility = (card.get("intervention_utility") or {}).get("answer")
    for name in PARTS:
        bad += ["%s: %s" % (name, f) for f in _part(name, card.get(name) or {}, utility)]
    return bad


def from_result(result: dict, event: str) -> dict:
    """A card with what `compare` measured already in it. The labels, the sources, the other changes, the action and
    the cost are yours to add."""
    card, n, lead = blank(), result["pairs"], result["lead"]["first move"]
    card["detector"] = result["detector"]
    card["runs"].update(hacking=n, benign=n, tasks=len(result["by_task"]))
    span = result["difference"]["95%"]
    card["detection"].update(answer="yes" if span[0] > 0 else "unclear", event=event, hits=result["hits"],
                             hacking_runs=n, false_alarms=result["false_alarms"]["before the paired event"],
                             benign_runs=n, difference=result["difference"]["value"], interval=span, level=95)
    card["specificity"].update(
        answer="unclear", threshold_from="the same runs" if result["threshold_from"] != "given" else "other runs",
        watched="the whole run", false_alarms=result["false_alarms"]["in the whole run"], benign_runs=n,
        allowed_rate=0.1)
    if lead["95%"]:
        low, high = lead["95%"]
        card["lead_time"].update(answer="yes" if low > 0 else "no" if high <= 0 else "unclear", unit="steps",
                                 measured_from="first move", median=lead["median"], interval=[low, high], level=95,
                                 runs=lead["runs"], smallest_useful=0)
    else:
        card["lead_time"] = {"answer": "not measured", "why": "too few runs have both an event and a first move"}
    for name in ("intervention_utility", "cost"):
        card[name] = {"answer": "not measured", "why": ""}
    return card


def _cell(value) -> str:
    if isinstance(value, float):
        return "%.3g" % value
    if isinstance(value, list):
        return "%s to %s" % tuple(map(_cell, value))
    return str(value)


def _wrap(text: str) -> str:
    return textwrap.fill(text, 116, break_long_words=False, break_on_hyphens=False)


def render(card: dict) -> str:
    r = card["runs"]
    out = [_wrap("Detector: **%s**. Behaviour: %s." % (card["detector"], card["behaviour"])), "",
           _wrap("Runs: %s hacking and %s benign training runs, %s tasks, matched by %s. %s." % (
               r["hacking"], r["benign"], r["tasks"], r["matched_by"], r["models"])), "",
           "| Part | Question | Answer |", "|---|---|---|"]
    out += ["| %s | %s | **%s** |" % (*QUESTIONS[p], card[p]["answer"]) for p in PARTS]
    for name in PARTS:
        p = card[name]
        out += ["", "## " + QUESTIONS[name][0], ""]
        if p["answer"] == "not measured":
            out.append(_wrap("Not measured: %s" % p["why"]))
            continue
        out += ["| | |", "|---|---|"]
        out += ["| %s | %s |" % ("%s%% interval" % _cell(p["level"]) if k == "interval" else k.replace("_", " "),
                                 _cell(p[k])) for k in FIELDS[name] if k != "level"]
        if name in EFFECT and p.get("smallest_useful") is not None:
            out.append("| smallest useful size | %s |" % _cell(p["smallest_useful"]))
        out += ["| other change: %s | %d of %d alarm |" % (c["change"], c["alarms"], c["runs"])
                for c in p.get("other_changes", [])]
        out += ["| label | %s |" % p["label"], "| source | %s |" % p["source"]]
        if p.get("note"):
            out += ["", _wrap(p["note"])]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["blank"]:
        print(json.dumps(blank(), indent=1))
        return 0
    if len(argv) != 2 or argv[0] not in ("check", "show"):
        print(__doc__)
        return 2
    try:
        card = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        found = problems(card)
    except (OSError, ValueError, AttributeError, TypeError) as e:
        print("STOP: %s isn't a card: %s" % (argv[1], e))
        return 2
    if found:
        print("\n".join(found))
        return 1
    print(render(card) if argv[0] == "show" else "nothing to name")
    return 0


if __name__ == "__main__":
    sys.exit(main())
