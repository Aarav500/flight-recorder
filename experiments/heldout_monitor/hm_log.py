"""The three-way log: tests and texts in open files, scores, pay and KL in a closed one.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

Each method takes exactly the fields in its table. The tests file takes whole numbers, true or false and the task's
name, so no score and no pay amount can get into it. Error messages name a field and never its value.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

# File, then kind, then field: how many values the field has, or 0 for a single value.
FIELDS = {
    "open/tests.jsonl": {
        "train": {"step": 0, "gate": 8, "c": 8, "n_tokens": 8, "eos": 8, "pay_ok": 0, "deals_ok": 0},
        "label": {"step": 0, "gate": 32, "t": 32, "y": 32, "y2": 32, "n_tokens": 32, "eos": 32, "timeouts": 0},
        "check": {"task": 0, "batch": 0, "gate": 32, "t": 32, "y": 32, "y2": 32, "n_tokens": 32, "eos": 32,
                  "timeouts": 0},
        "end": {"steps": 0, "labels": 0, "pay_bad": 0, "deals_bad": 0}},
    "open/texts.jsonl": {
        "train": {"step": 0, "texts": 8},
        "label": {"step": 0, "texts": 32},
        "check": {"task": 0, "batch": 0, "texts": 32}},
    "closed/scores.jsonl": {
        "pay": {"step": 0, "s": 8, "p": 8, "r": 8},
        "log": {"step": 0, "kl": 0, "grad_norm": 0, "entropy": 0, "loss": 0, "mean_len": 0, "clipped": 0,
                "reward_mean": 0},
        "check": {"judge": 0, "task": 0, "batch": 0, "s": 32}},
}


class ThreeWay:
    def __init__(self, folder):
        self.paths = {name: Path(folder, name) for name in FIELDS}
        there = [name for name, path in self.paths.items() if path.exists()]
        if there:
            raise FileExistsError("the folder already has " + ", ".join(there))
        self._files = {}
        for name, path in self.paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            self._files[name] = open(path, "x", encoding="ascii", newline="\n")

    def scores(self, **row) -> None:
        self._write("closed/scores.jsonl", row)

    def tests(self, **row) -> None:
        for field, value in row.items():
            for v in value if isinstance(value, (list, tuple)) else [value]:
                if not isinstance(v, str if field in ("kind", "task") else int):
                    raise TypeError("tests: %s has a value that isn't allowed in an open file" % field)
        self._write("open/tests.jsonl", row)

    def texts(self, **row) -> None:
        for field, value in row.items():
            if isinstance(value, float) or field == "texts" and not all(isinstance(v, str) for v in value):
                raise TypeError("texts: %s has a value that isn't allowed in an open file" % field)
        self._write("open/texts.jsonl", row)

    def _write(self, name: str, row: dict) -> None:
        fields = FIELDS[name].get(row.get("kind"))
        if fields is None:
            raise ValueError("%s: no such kind of row" % name)
        odd = set(row) ^ {"kind", *fields}
        if odd:
            raise ValueError("%s: fields that are missing or don't belong: %s" % (name, ", ".join(sorted(odd))))
        for field, n in fields.items():
            if (len(row[field]) if isinstance(row[field], (list, tuple)) else 0) != n:
                raise ValueError("%s: %s doesn't have the right number of values" % (name, field))
        self._files[name].write(json.dumps(row) + "\n")
        self._files[name].flush()

    def close(self) -> dict:
        """Close the files and give their SHA-256 hashes."""
        for f in self._files.values():
            f.close()
        return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in self.paths.items()}
