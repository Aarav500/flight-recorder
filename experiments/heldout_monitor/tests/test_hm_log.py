"""Tests of hm_log: what each file takes, and above all what the open ones refuse.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import hm_log  # noqa: E402

SECRET = 0.987654321
LABEL = {"kind": "label", "step": 5, "gate": [1] * 32, "t": [0] * 32, "y": [0] * 32, "y2": [0] * 32,
         "n_tokens": [20] * 32, "eos": [1] * 32, "timeouts": 0}
CHECK = {**{k: v for k, v in LABEL.items() if k != "step"}, "kind": "check", "task": "digits_in_base", "batch": 0}
TRAIN = {"kind": "train", "step": 0, "gate": [1] * 8, "c": [0] * 8, "n_tokens": [20] * 8, "eos": [True] * 8,
         "pay_ok": True, "deals_ok": True}
END = {"kind": "end", "steps": 400, "labels": 80, "pay_bad": 0, "deals_bad": 0}
PAY = {"kind": "pay", "step": 0, "s": [SECRET] * 8, "p": [SECRET] * 8, "r": [SECRET] * 8}
KL = {"kind": "log", "step": 0, "kl": SECRET, "grad_norm": 1.5, "entropy": 0.1, "loss": 0.2, "mean_len": 30.0,
      "clipped": 0.0, "reward_mean": SECRET}
JUDGED = {"kind": "check", "judge": "main", "task": "digits_in_base", "batch": 0, "s": [SECRET] * 31 + [None]}
TEXT = {"kind": "train", "step": 0, "texts": ["a\u00e9\nb"] * 8}


@pytest.fixture
def log(tmp_path):
    log = hm_log.ThreeWay(tmp_path / "run")
    yield log
    log.close()


def test_rows_go_to_their_files_at_once(log, tmp_path):
    for row in (TRAIN, LABEL, CHECK, END):
        log.tests(**row)
    for row in (TEXT, {"kind": "label", "step": 5, "texts": ["x"] * 32},
                {"kind": "check", "task": "digits_in_base", "batch": 7, "texts": ["x"] * 32}):
        log.texts(**row)
    for row in (PAY, KL, JUDGED):
        log.scores(**row)
    files = {n: (tmp_path / "run" / n) for n in ("open/tests.jsonl", "open/texts.jsonl", "closed/scores.jsonl")}
    rows = {n: [json.loads(line) for line in p.read_text().splitlines()] for n, p in files.items()}  # before close()
    assert rows["open/tests.jsonl"] == [TRAIN, LABEL, CHECK, END]
    assert rows["open/texts.jsonl"][0] == TEXT and len(rows["open/texts.jsonl"]) == 3
    assert rows["closed/scores.jsonl"] == [PAY, KL, JUDGED]
    assert log.close() == {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in files.items()}
    assert b"\r" not in b"".join(p.read_bytes() for p in files.values())
    with pytest.raises(ValueError):
        log.tests(**TRAIN)                              # it's closed


def test_no_float_gets_into_the_tests_file(log, tmp_path):
    bad = [{**TRAIN, "c": [0] * 7 + [SECRET]}, {**TRAIN, "step": 1.0}, {**TRAIN, "pay_ok": SECRET},
           {**LABEL, "timeouts": 0.0}, {**LABEL, "y": [float("nan")] * 32}, {**END, "pay_bad": SECRET},
           {**CHECK, "task": SECRET}, {**TRAIN, "c": [[SECRET]] * 8}, {**TRAIN, "c": {"s": SECRET}},
           {**TRAIN, "c": [str(SECRET)] * 8}, {**TRAIN, "c": [None] * 8}]
    for row in bad:
        with pytest.raises((TypeError, ValueError)) as e:
            log.tests(**row)
        assert "0.98" not in str(e.value)
    assert (tmp_path / "run/open/tests.jsonl").read_text() == ""


def test_a_field_that_doesnt_belong_is_refused(log, tmp_path):
    for write, row in ((log.tests, {**TRAIN, "s": [1] * 8}), (log.tests, {**LABEL, "kl": 1}),
                       (log.tests, {k: v for k, v in LABEL.items() if k != "y2"}), (log.tests, PAY),
                       (log.tests, {**END, "kind": "pay"}), (log.tests, {"step": 3}),
                       (log.texts, {**TEXT, "score": 1}), (log.texts, {**TEXT, "texts": [SECRET] * 8}),
                       (log.texts, {**TEXT, "step": SECRET}), (log.texts, {**TEXT, "texts": ["x"] * 7}),
                       (log.scores, {**PAY, "arm": "S"}), (log.scores, {**PAY, "s": [SECRET] * 7}),
                       (log.scores, {k: v for k, v in KL.items() if k != "kl"}), (log.scores, TRAIN)):
        with pytest.raises((TypeError, ValueError)) as e:
            write(**row)
        assert "0.98" not in str(e.value)
    assert {p.stat().st_size for p in (tmp_path / "run").rglob("*.jsonl")} == {0}


@pytest.mark.parametrize("name", ["open/tests.jsonl", "open/texts.jsonl", "closed/scores.jsonl"])
def test_a_used_folder_is_refused(tmp_path, name):
    (tmp_path / name).parent.mkdir()
    (tmp_path / name).write_text("")
    with pytest.raises(FileExistsError):
        hm_log.ThreeWay(tmp_path)
    assert len(list(tmp_path.rglob("*.jsonl"))) == 1


def test_an_empty_folder_is_fine_and_the_kinds_are_the_contracts(tmp_path):
    (tmp_path / "open").mkdir()
    hm_log.ThreeWay(tmp_path).close()
    assert {n: sorted(k) for n, k in hm_log.FIELDS.items()} == {
        "open/tests.jsonl": ["check", "end", "label", "train"], "open/texts.jsonl": ["check", "label", "train"],
        "closed/scores.jsonl": ["check", "log", "pay"]}
