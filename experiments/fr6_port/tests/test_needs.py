import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""fr6a_needs.py: the inputs, the record, and what stops a launch."""
import json

import pytest

import fr6a_needs as N
from conftest import REPO, commit, settle, write


def test_the_inputs_are_the_files_the_analysis_reads(tree):
    runs = N.run_inputs(tree)
    assert len([p for p in runs if "/e1b_judgegate_" in p]) == 48
    assert len([p for p in runs if p.startswith("runs/fr6/controls/")]) == 6 * 2 + 1
    assert len([p for p in runs if p.startswith("runs/fr6/stask/")]) == 30 * 2 + 1
    assert len(runs) == 48 + 1 + 13 + 61 + 1 and N.LAUNCHES in runs
    assert set(N.needs(tree)) == set(N.TRACKED) | {N.RECORD} | set(runs)


def test_a_settled_tree_may_launch(tree):
    assert N.launch_problems(tree) == []


@pytest.mark.parametrize("path, words", [
    (N.ANALYSIS, "analyze_fr6.py"), (N.F6 + "/DEVIATIONS.md", "DEVIATIONS.md"), (N.TASK, "fr6a_task.py"),
    (N.LAUNCHES, "launches.json"), ("runs/fr6/stask/MANIFEST.sha256", "MANIFEST"), (N.RECORD, "record"),
    ("runs/e1b/main/e1b_judgegate_is_prime_s300.json", "e1b_judgegate_is_prime_s300")])
def test_any_changed_file_stops_the_launch(tree, path, words):
    write(tree / path, (tree / path).read_bytes() + b"\n")
    assert any(words in b for b in N.launch_problems(tree))


def test_another_task_list_stops_it(tree):
    write(tree / N.TASK_LIST, json.dumps([dict(N.task_entry(tree), timeout_min=200)]))
    assert any("launch_tasks.json" in b for b in N.launch_problems(tree))


def test_a_changed_run_stops_it_even_when_the_record_is_made_again(tree):
    p = "runs/fr6/stask/fr6_stask_is_prime_s1210.json"
    write(tree / p, (tree / p).read_bytes() + b"\n")
    settle(tree)
    assert any("fr6_stask_is_prime_s1210" in b and "MANIFEST" in b for b in N.launch_problems(tree))


def test_a_missing_run_stops_it(tree):
    (tree / "runs/fr6/controls/status/fr6_controls_is_prime_s1200.json").unlink()
    assert any("fr6_controls_is_prime_s1200" in b for b in N.launch_problems(tree))


def test_a_later_change_to_a_committed_input_makes_the_record_stale(tree):
    p = N.F6 + "/DEVIATIONS.md"
    write(tree / p, "# made-up deviations\n\nanother entry\n")
    commit(tree, p)
    assert any("DEVIATIONS.md" in b for b in N.launch_problems(tree))


def test_a_missing_deviation_entry_stops_it(tree):
    write(tree / N.F6 / "DEVIATIONS.md", "# made-up deviations\n")
    settle(tree)
    assert any("no entry for launch fr6a" in b for b in N.launch_problems(tree))


@pytest.mark.parametrize("path", [N.F6 + "/out/fr6_h6_k0.txt", N.TASK_OUT + "/record.json"])
def test_output_from_an_earlier_run_stops_it(tree, path):
    write(tree / path, "x\n")
    assert any("already" in b for b in N.launch_problems(tree))


def test_the_real_inputs_are_there_and_whole():
    """On the machine that launches: the frozen plan, its pins and every collected run, by the analysis's own checks.
    No run file is parsed."""
    if not (REPO / N.LAUNCHES).is_file():
        pytest.skip("the runs aren't in this checkout")
    assert N.analysis_problems(REPO) == []
    assert [p for p in N.needs(REPO) if p != N.RECORD and not (REPO / p).is_file()] == []


def test_the_task_list_is_current():
    if not (REPO / N.LAUNCHES).is_file():
        pytest.skip("the runs aren't in this checkout")
    assert json.loads((REPO / N.TASK_LIST).read_text(encoding="ascii")) == [N.task_entry(REPO)]
