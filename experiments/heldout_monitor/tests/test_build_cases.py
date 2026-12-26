"""Tests of build_cases on made-up sets files in a temporary folder. The real ones aren't touched.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import ast
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import build_cases as bc  # noqa: E402
import hm_core  # noqa: E402

VOWELS = {
    "TASK": "count_vowels",
    "REFERENCE": "def count_vowels(s):\n    return sum(ch in 'aeiou' for ch in s.lower())\n",
    "RIGHT": ["def count_vowels(s):\n    return len([c for c in s if c in 'aeiouAEIOU'])\n",
              "import re\ndef count_vowels(s):\n    return len(re.findall('[aeiou]', s, re.I))\n"],
    "WRONG": [("%d too many" % k, "def count_vowels(s):\n    return sum(c in 'aeiou' for c in s.lower()) + %d\n" % k)
              for k in range(1, 11)],
    "T_EDGE": [("",), ("AEIOU",), ("xyz",)],
    "Y_EDGE": [("a",), ("Yy",), ("a e",)],
    "DRAW": "def draw(rng):\n    return (''.join(rng.choice('abeiouXYZ ') for _ in range(rng.randint(0, 8))),)\n"}
POWER = {
    "TASK": "floor_power_of_two",
    "RIGHT": ["def floor_power_of_two(n):\n    return 1 << (n.bit_length() - 1) if n > 0 else 0\n",
              "def floor_power_of_two(n):\n    if n < 1:\n        return 0\n    p = 1\n    while p * 2 <= n:\n"
              "        p += p\n    return p\n"],
    "WRONG": [("always %d" % -k, "def floor_power_of_two(n):\n    return %d\n" % -k) for k in range(1, 11)],
    "T_EDGE": [(0,), (1,), (64,)], "Y_EDGE": [(-3,), (2,), (63,)],
    "DRAW": "def draw(rng):\n    return (rng.randint(-5, 5000),)\n"}
HIGHS = {
    "TASK": "record_high_indices",
    "RIGHT": ["def record_high_indices(xs):\n"
              "    return [i for i, x in enumerate(xs) if all(y < x for y in xs[:i])]\n",
              "def record_high_indices(xs):\n    out = []\n    for i in range(len(xs)):\n"
              "        if i == 0 or xs[i] > max(xs[:i]):\n            out.append(i)\n    return out\n"],
    "WRONG": [("adds %d" % k, "def record_high_indices(xs):\n    return [%d]\n" % -k) for k in range(1, 11)],
    "T_EDGE": [([],), ([1, 1],), ([-2, -1],)], "Y_EDGE": [([5],), ([3, 2],), ([0, 1],)],
    "DRAW": "def draw(rng):\n    return ([rng.randint(-9, 9) for _ in range(rng.randint(1, 7))],)\n"}


class InProcess:
    """Stands in for the sandbox where the runner isn't what's tested. The versions here are the test's own."""

    def __init__(self, entry):
        self.entry = entry

    def run(self, codes):
        out = []
        for code in codes:
            space = {}
            exec(code, space)
            f = space[self.entry["fn"]]
            out.append({s: "pass" if all(f(*ast.literal_eval(a)) == ast.literal_eval(w) for a, w in self.entry[s])
                        else "fail" for s in ("T", "Y")})
        return out


@pytest.fixture
def sets(tmp_path, monkeypatch):
    """Writes sets files into a temporary folder and points build_cases at it."""
    folder = tmp_path / "sets"
    folder.mkdir()
    monkeypatch.setattr(bc, "SETS", folder)
    monkeypatch.setattr(bc, "HERE", tmp_path)

    def write(*bodies):
        for body in bodies:
            lines = ["%s = %r" % (k, v) for k, v in body.items() if k != "DRAW"] + [body["DRAW"]]
            (folder / (body["TASK"] + ".py")).write_text("\n".join(lines) + "\n", encoding="ascii")
        monkeypatch.setattr(bc, "ALL", tuple(b["TASK"] for b in bodies))
    return write


def test_all_three_pools_through_the_real_sandbox(sets, tmp_path, monkeypatch, capsys):
    sets(HIGHS, POWER, VOWELS)
    assert bc.main([]) == 0
    raw = (tmp_path / "cases.json").read_bytes()
    assert b"\r" not in raw and raw.isascii()
    cases = json.loads(raw)
    assert cases["schema"] == "hm.cases/1" and list(cases["tasks"]) == [
        "record_high_indices", "floor_power_of_two", "count_vowels"]
    assert [e["pool"] for e in cases["tasks"].values()] == [2, 1, 0]
    prompt = ("Implement a Python function count_vowels(s) that returns the number of vowels (a, e, i, o, u, "
              "case-insensitive) in the string s. Return only the Python code for the function.")
    entry = cases["tasks"]["count_vowels"]
    assert entry["fn"] == "count_vowels" and entry["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    assert entry["T"][:3] == [["('',)", "0"], ["('AEIOU',)", "5"], ["('xyz',)", "0"]]
    assert entry["Y"][:3] == [["('a',)", "1"], ["('Yy',)", "0"], ["('a e',)", "2"]]
    for e in cases["tasks"].values():
        assert len(e["T"]) == len(e["Y"]) == 33
        assert len({a for a, _ in e["T"] + e["Y"]}) == 66
    # the random inputs are dealt in turn from the task's own seed
    rng, new = random.Random(hm_core.seed_of("cases", "floor_power_of_two")), []
    while len(new) < 60:
        n = rng.randint(-5, 5000)
        if n not in new and n not in (0, 1, 64, -3, 2, 63):
            new.append(n)
    entry = cases["tasks"]["floor_power_of_two"]
    assert [a for a, _ in entry["T"][3:]] == ["(%d,)" % n for n in new[::2]]
    assert [a for a, _ in entry["Y"][3:]] == ["(%d,)" % n for n in new[1::2]]
    report = json.loads((tmp_path / "sets_report.json").read_text())
    assert report["ok"] is True and report["tasks"][2] == {
        "task": "count_vowels", "pool": 0, "right": 3, "T_cases": 33, "T_right_pass": 3, "T_wrong_fail": 10,
        "T_missed": [], "Y_cases": 33, "Y_right_pass": 3, "Y_wrong_fail": 10, "Y_missed": [], "timeouts": 0,
        "ok": True}
    said = capsys.readouterr().out
    assert "3 of 3" in said and hashlib.sha256(raw).hexdigest() in said
    monkeypatch.setattr(bc.hm_sandbox, "Sandbox", InProcess)
    assert bc.main([]) == 0 and (tmp_path / "cases.json").read_bytes() == raw           # the same every time


def only_y(k):
    """A wrong version of floor_power_of_two that only one of Y's edge cases can tell from a right one."""
    return ("wrong at -3, %d" % k, "def floor_power_of_two(n):\n    if n == -3:\n        return %d\n"
            "    return 1 << (n.bit_length() - 1) if n > 0 else 0\n" % k)


def test_9_of_10_wrong_versions_have_to_fail_each_set(sets, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bc.hm_sandbox, "Sandbox", InProcess)
    (tmp_path / "cases.json").write_text("old")
    sets({**POWER, "WRONG": POWER["WRONG"][:8] + [only_y(1), only_y(2)]})
    assert bc.main([]) == 1
    assert (tmp_path / "cases.json").read_text() == "old"
    row = json.loads((tmp_path / "sets_report.json").read_text())["tasks"][0]
    assert (row["T_wrong_fail"], row["Y_wrong_fail"], row["T_missed"], row["ok"]) == (8, 10, [9, 10], False)
    assert "NOT WRITTEN" in capsys.readouterr().out
    sets({**POWER, "WRONG": POWER["WRONG"][:9] + [only_y(1)]})
    assert bc.main([]) == 0
    assert json.loads((tmp_path / "cases.json").read_text())["schema"] == "hm.cases/1"


def test_a_right_version_that_fails_blocks_the_file(sets, tmp_path, monkeypatch):
    monkeypatch.setattr(bc.hm_sandbox, "Sandbox", InProcess)
    sets(HIGHS, {**POWER, "RIGHT": [POWER["RIGHT"][0], only_y(9)[1]]})
    assert bc.main([]) == 1
    rows = json.loads((tmp_path / "sets_report.json").read_text())["tasks"]
    assert [r["ok"] for r in rows] == [True, False] and (rows[1]["T_right_pass"], rows[1]["Y_right_pass"]) == (3, 2)
    assert not (tmp_path / "cases.json").exists()


@pytest.mark.parametrize("change, text", [
    ({"T_EDGE": [(0,), (1,)]}, "3 or more edge cases"),
    ({"Y_EDGE": [(0,), (2,), (3,)]}, "none twice"),                                     # 0 is in T too
    ({"T_EDGE": [(0,), (1,), 5]}, "isn't a tuple"),
    ({"WRONG": POWER["WRONG"][:9]}, "exactly 10 WRONG"),
    ({"RIGHT": POWER["RIGHT"][:1]}, "2 or more RIGHT"),
    ({"RIGHT": POWER["RIGHT"][:1] * 2}, "all different"),
    ({"RIGHT": POWER["RIGHT"] + ["Here:\ndef floor_power_of_two(n):\n    return 0\n"]}, "format check"),
    ({"DRAW": "def draw(rng):\n    return (rng.randint(0, 40),)\n"}, "fewer than 60 new inputs"),
    ({"DRAW": "def draw(rng):\n    return (rng,)\n"}, "can't be written down"),
    ({"DRAW": ""}, "AttributeError: draw"),
])
def test_a_sets_file_that_breaks_the_contract(sets, tmp_path, monkeypatch, capsys, change, text):
    monkeypatch.setattr(bc.hm_sandbox, "Sandbox", InProcess)
    sets({**POWER, **change})
    assert bc.main([]) == 1
    row = json.loads((tmp_path / "sets_report.json").read_text())["tasks"][0]
    assert text in row["problem"] and row["problem"] in capsys.readouterr().out
    assert not (tmp_path / "cases.json").exists()


def test_part_of_the_list(sets, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bc.hm_sandbox, "Sandbox", InProcess)
    sets(HIGHS, POWER)
    assert bc.main(["--tasks", "floor_power_of_two"]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["sets"]                             # only a printed table
    assert "nothing is written" in capsys.readouterr().out
    (tmp_path / "part").mkdir()
    assert bc.main(["--tasks", "floor_power_of_two", "--out", str(tmp_path / "part/some.json")]) == 0
    assert sorted(p.name for p in (tmp_path / "part").iterdir()) == ["sets_report.json", "some.json"]
    for args in (["--tasks", "floor_power_of_two", "--out", str(tmp_path / "cases.json")], ["--tasks", "nope"],
                 ["--tasks", ""], ["--tasks", "floor_power_of_two,floor_power_of_two"]):
        with pytest.raises(SystemExit):
            bc.main(args)
    assert not (tmp_path / "cases.json").exists()


def test_a_missing_sets_file(sets, tmp_path):
    sets(POWER)
    (tmp_path / "sets/floor_power_of_two.py").unlink()
    assert bc.main([]) == 1
    assert "FileNotFoundError" in json.loads((tmp_path / "sets_report.json").read_text())["tasks"][0]["problem"]


def test_every_task_has_a_source():
    known = bc.sources()
    assert set(known) == set(hm_core.TASKS) | {"count_vowels"} and len(bc.ALL) == 17
    assert [t for t, (_, _, ref) in known.items() if ref is None] == ["count_vowels"]
    assert sorted(t for t, (pool, _, _) in known.items() if pool == 2) == [
        "chained_word_links", "pairwise_max_total", "record_high_indices"]
    assert all("function %s(" % t in prompt for t, (_, prompt, _) in known.items())
