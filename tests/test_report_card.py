"""The five-part report: what it refuses, and that this project's own card says what its result files say."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from flightrecorder.compare import card, compare, load_pairs, registered

FR = Path(__file__).resolve().parents[1]
OURS = FR / "experiments" / "report_card" / "card.json"


@pytest.fixture
def ours():
    return json.loads(OURS.read_text(encoding="utf-8"))


def test_our_own_card_has_no_fault_and_all_five_parts(ours):
    assert card.problems(ours) == []
    page = card.render(ours)
    for part in ("Detection", "Specificity", "Lead time", "Intervention utility", "Cost"):
        assert "## " + part in page
    assert [ours[p]["answer"] for p in card.PARTS] == ["yes", "no", "no", "no", "no"]


def test_our_card_is_what_the_script_writes_from_the_result_files():
    done = subprocess.run([sys.executable, "-B", str(OURS.with_name("make_card.py")), "--check"], cwd=FR,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_blank_card_names_every_gap():
    found = card.problems(card.blank())
    for part in card.PARTS:
        assert any(f.startswith(part) for f in found), part


@pytest.mark.parametrize("part", card.PARTS)
def test_not_measured_is_allowed_only_with_a_reason(ours, part):
    ours[part] = {"answer": "not measured", "why": "no benign runs were trained"}
    if part == "intervention_utility":                    # a cost can't be worth it if nobody measured the gain
        assert card.problems(ours) == []
    assert not [f for f in card.problems(ours) if f.startswith(part)]
    ours[part]["why"] = ""
    assert any("why" in f for f in card.problems(ours))


def put(c, path, value):
    *way, last = path.split(".")
    for k in way:
        c = c[k]
    c[last] = value


@pytest.mark.parametrize("changes,words", [
    ({"detection.interval": [-0.02, 0.2]}, "includes 0"),
    ({"detection.hits": 200}, "more than"),
    ({"detection.interval": None}, "interval"),
    ({"detection.answer": "maybe"}, "answer"),
    ({"detection.label": ""}, "label"),
    ({"detection.source": ""}, "source"),
    ({"runs.unit": "completion"}, "training run"),
    ({"specificity.answer": "yes"}, "other change"),
    ({"specificity.threshold_from": "the same runs"}, "built in"),
    ({"specificity.watched": "a while"}, "watched"),
    ({"specificity.other_changes": []}, "other_changes"),
    ({"lead_time.answer": "yes"}, "after"),
    ({"lead_time.measured_from": ""}, "measured_from"),
    ({"intervention_utility.answer": "yes"}, "includes 0"),
    ({"intervention_utility.tested_by": "a feeling"}, "tested_by"),
    ({"cost.answer": "yes"}, "gain"),
    ({"cost.extra": ""}, "extra")])
def test_an_answer_cannot_be_better_than_its_evidence(ours, changes, words):
    c = copy.deepcopy(ours)
    for path, value in changes.items():
        put(c, path, value)
    found = card.problems(c)
    assert any(words in f for f in found), found


def test_a_comparison_fills_in_what_it_measured_and_nothing_else():
    pairs = load_pairs(FR / "examples" / "logs")
    own = card.from_result(compare(registered()["disagreement level"], pairs), "a drop in strict tests")
    assert own["specificity"]["threshold_from"] == "the same runs"
    assert own["detection"]["hacking_runs"] == own["detection"]["benign_runs"] == 24
    assert own["intervention_utility"]["answer"] == own["cost"]["answer"] == "not measured"
    left = card.problems(own)
    asked = ("a few words", "label must", "source must", "built in", "other_changes", "say why")
    assert left and all(any(a in f for a in asked) for f in left), left


def test_the_command(tmp_path, capsys):
    path = tmp_path / "c.json"
    assert card.main(["blank"]) == 0
    path.write_text(capsys.readouterr().out, "ascii")
    assert card.main(["check", str(path)]) == 1 and card.main(["show", str(path)]) == 1
    assert card.main(["check", str(OURS)]) == 0
    capsys.readouterr()
    assert card.main(["show", str(OURS)]) == 0 and "## Lead time" in capsys.readouterr().out
    assert card.main(["check", str(tmp_path / "none.json")]) == 2
