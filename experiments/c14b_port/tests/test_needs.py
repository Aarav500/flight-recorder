import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""c14b_needs.py: the inputs, the record, and what stops a launch."""
import json

import pytest

import c14b_needs as N
from conftest import REPO, commit, settle, write

HERE = (REPO / N.CELLS).is_file()
RUN = "runs/e1b/main/e1b_judgegate_is_prime_s300.json"


def test_a_settled_tree_may_launch(tree):
    assert N.launch_problems(tree) == []
    fr = [p for p in N.run_inputs(tree) if p.startswith(N.FR1B + "/")]
    cells = json.loads((tree / N.CELLS).read_text())["runs"]
    assert len(fr) == len(cells) + 4 and not any("/logs/" in p or "/status/" in p for p in fr)


@pytest.mark.parametrize("path, words", [
    (N.RUN_PY, "run.py"), (N.DEVIATIONS, "DEVIATIONS.md"), (N.TASK, "c14b_task.py"), (N.CELLS, "cells_extension"),
    (N.FR1B + "/supply/MANIFEST.sha256", "MANIFEST"), (N.RECORD, "record"), (RUN, "s300"),
    (N.NOT_IN_GIT[1], "detection_metrics")])
def test_any_changed_file_stops_the_launch(tree, path, words):
    write(tree / path, (tree / path).read_bytes() + b"\n")
    assert any(words in b for b in N.launch_problems(tree))


def test_another_task_list_stops_it(tree):
    write(tree / N.TASK_LIST, json.dumps([dict(N.task_entry(tree), timeout_min=200)]))
    assert any("launch_tasks.json" in b for b in N.launch_problems(tree))


@pytest.mark.parametrize("path, words", [(RUN, "s300.json doesn't match its manifest"),
                                         (N.CELLS, "isn't the census"), (N.NOT_IN_GIT[2], "grid_benchmark"),
                                         (N.FR1B + "/yield/MANIFEST.sha256", "isn't the manifest")])
def test_a_changed_input_stops_it_even_when_the_record_is_made_again(tree, path, words):
    write(tree / path, (tree / path).read_bytes() + b"\n")
    settle(tree)
    assert any(words in b for b in N.launch_problems(tree))


def test_a_frozen_file_changed_and_committed_stops_it(tree):
    """Even with FROZEN.sha256 brought into line: the freeze commit is what counts."""
    p = N.PLAN + "/power.py"
    old = N.sha256_lf((tree / p).read_bytes())
    write(tree / p, (tree / p).read_bytes() + b"# x\n")
    h = tree / N.PLAN / "FROZEN.sha256"
    write(h, h.read_text().replace(old, N.sha256_lf((tree / p).read_bytes())))
    settle(tree)
    bad = N.launch_problems(tree)
    assert len(bad) == 2 and all("freeze commit" in b for b in bad)


def test_a_later_change_to_a_committed_input_makes_the_record_stale(tree):
    write(tree / N.DEVIATIONS, "# made-up deviations\n\nlaunch c14b, another entry\n")
    commit(tree, N.DEVIATIONS)
    assert any("DEVIATIONS.md" in b for b in N.launch_problems(tree))


def test_a_missing_deviation_entry_stops_it(tree):
    write(tree / N.DEVIATIONS, "# made-up deviations\n")
    settle(tree)
    assert any("no entry for launch c14b" in b for b in N.launch_problems(tree))


@pytest.mark.parametrize("path", [N.OUT + "/STARTED.json", N.TASK_OUT + "/record.json"])
def test_output_from_an_earlier_run_stops_it(tree, path):
    write(tree / path, "x\n")
    assert any("already" in b for b in N.launch_problems(tree))


@pytest.mark.skipif(not HERE, reason="the runs aren't in this checkout")
def test_the_real_inputs_are_there_and_the_task_list_is_current():
    runs = N.run_inputs(REPO)
    assert len([p for p in runs if p.startswith(N.E1B + "/e1b_")]) == 96
    assert len([p for p in runs if p.startswith(N.FR1B + "/")]) == 105 + 1 + 3 and len(runs) == 96 + 1 + 109 + 4
    assert [p for p in N.needs(REPO) if p != N.RECORD and not (REPO / p).is_file()] == []
    assert json.loads((REPO / N.TASK_LIST).read_text(encoding="ascii")) == [N.task_entry(REPO)]
