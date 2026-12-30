"""Tests of the one table. They read the committed results and nothing else."""
import copy
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import make_table as M  # noqa: E402

LABELS = {"REGISTERED", "PRE-SPECIFIED EXPLORATORY", "POST HOC", "none"}


@pytest.fixture(scope="module")
def files():
    return M.read_all()


def test_the_page_on_disk_is_what_the_script_writes(files):
    assert (HERE / "README.md").read_text("ascii") == M.page(M.rows(files))


def test_all_four_questions_and_the_stopped_studies_are_there(files):
    groups = [g for g, _ in M.rows(files)]
    assert len(groups) == 5 and all(rows for _, rows in M.rows(files))
    assert groups[-1].startswith("Stopped") and "no answer either way" in groups[-1]


def test_every_row_has_a_label_and_a_file_that_exists(files):
    for _, rows in M.rows(files):
        for r in rows:
            assert r["label"] in LABELS, r
            assert (M.FR / r["file"]).exists(), r["file"]


def test_a_stopped_study_is_never_called_a_null_or_a_result(files):
    for r in M.rows(files)[-1][1]:
        assert r["answer"] == "Stopped" and "null" not in r["result"].lower() and "alarm" not in r["result"].lower()


def test_every_study_that_the_front_page_reports_has_a_row(files):
    page = M.page(M.rows(files))
    for name in ("E1,", "E1b,", "147 new pairs", "C17", "J6", "C24", "C28", "C14b", "task switches", "stand-ins",
                 "294 stored", "16 new tasks", "13 other tasks", "Equal damage", "known-good", "FR-1", "C11"):
        assert name in page, name


def test_the_count_of_rows_that_share_runs_is_worked_out(files):
    rows = [r for _, g in M.rows(files) for r in g]
    n = {k: sum(k in r["runs"] for r in rows) for k in ("147", "16", "E1b")}
    page = M.page(M.rows(files))
    assert "%s rows read the 147 pairs" % M.WORDS[n["147"]].capitalize() in page
    assert "%s the runs on 16 new tasks" % M.WORDS[n["16"]] in page
    assert "%s\n  E1b's own runs" % M.WORDS[n["E1b"]] in page
    assert all(r["runs"] for r in rows if r["answer"] != "Stopped")


def test_the_stand_in_row_keeps_what_its_plan_says_must_stay(files):
    row = next(r for _, rows in M.rows(files) for r in rows if "stand-ins" in r["result"])
    for part in ("49", "47", "39 with no damage", "4 and 4", "-0.13", "-0.09", "expected"):
        assert part in row["result"], part


@pytest.mark.parametrize("name, path", [
    ("new", ("primary", "decision", "median_lead")), ("e1", ("primary", "fisher_p_one_sided")),
    ("e1b", ("primary", "decision", "median_lead")), ("threshold", ("verdict", "false alarms", 2)),
    ("replay", ("intervals", "steps", "mean")), ("pilot", ("reached", 0)),
    ("standin", ("no damage", "ever")), ("switch", ("h6", "channels", "disagreement", "m"))])
def test_every_study_s_numbers_come_from_its_file(files, name, path):
    changed = copy.deepcopy(files)
    at = changed[name]
    for p in path[:-1]:
        at = at[p]
    at[path[-1]] += 3
    try:
        assert M.rows(changed) != M.rows(files)
    except SystemExit:                                 # or the script refuses, because the words no longer fit
        pass


def test_the_paper_s_copy_has_the_same_numbers(files):
    rows = M.rows(files)
    tex = M.latex(rows)

    def numbers(text):
        return re.findall(r"-?\d+(?:\.\d+)?", text)
    plain = re.sub(r"[$\\{},]", "", tex.split("\\midrule", 1)[1])
    for _, group in rows:
        for r in group:
            for v in numbers(r["result"]):
                assert v in numbers(plain), (v, r["test"])
    assert all(ord(c) < 128 for c in tex)
