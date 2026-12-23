"""The second rider leg, smoke_b2 (DEVIATIONS.md: the faster held-out step): its own stage, budget line, approval
cell and verdict file, with the three finished legs' records and the frozen section 12 left alone. ASCII only."""
import json

import pytest

from conftest import LANE, REPO, lf_sha, plan_bytes

LEG = [("judge", "count_vowels", 1399)]
WORDS = '2026-12-22 "synthetic yes, test only"'
RID = "e1brep_judge_count_vowels_s1399_leg_b2"
DONE_H = {"smoke_a": 1.2053, "smoke_b": 2.1225, "smoke_c": 1.2331}       # the finished legs' final hours


def _launcher():
    import launch_repl_aws as L
    return L


def _done():
    recs = [{"stage": st, "run_id": "r-" + st, "arm": "judge", "task": "count_vowels", "seed": 1399,
             "instance_id": "i-" + st, "instance_type": "g6e.xlarge"} for st in DONE_H]
    return recs, {"i-" + st: {"hours": h, "final": True} for st, h in DONE_H.items()}


def _b2_rec():
    return {"stage": "smoke_b2", "run_id": RID, "arm": "judge", "task": "count_vowels", "seed": 1399,
            "instance_id": "i-b2", "instance_type": "g6e.xlarge"}


def _text(clone):
    return clone.path(LANE + "/PRESPEC.md").read_text(encoding="ascii")


def _appr(clone, **cell):
    a = json.loads(clone.path(LANE + "/approvals.json").read_text(encoding="ascii"))
    if cell:
        a["smoke_rerun"] = cell
    return a


def test_the_leg_is_smoke_b_again_under_its_own_name(clone):
    import e1b_repl_job as J
    L = _launcher()
    assert "smoke_b2" in L.STAGES and L.plan("smoke_b2") == LEG and L.RUNS_PER_INSTANCE["smoke_b2"] == 1
    assert J.STAGE_SEEDS["smoke_b2"] == (1399,) and J.RIDER_STAGES["smoke_b2"] == J.RIDER_STAGES["smoke_b"]
    assert J.run_id(*LEG[0], "smoke_b2") == RID


def test_its_money_is_its_own_line_and_admits_one_leg(clone):
    L = _launcher()
    recs, hours = _done()
    note = []
    assert L.budget_guard("smoke_b2", LEG, recs, note, hours) == []
    assert L.worst_guard("smoke_b2", [LEG], recs, hours, note) == []
    assert "Smoke rerun ceiling USD 5 / 5 GPU-h: committed USD 0.00" in note[0], note
    assert "this launch's 1 instance(s) to their backstops 3.75 h (USD 7.04)" in note[1], note
    again = recs + [_b2_rec()]
    assert any(f.startswith("Smoke rerun ceiling") for f in L.budget_guard("smoke_b2", LEG, again, [], hours))
    assert L.worst_guard("smoke_b2", [LEG], again, hours) != []
    # the frozen smoke line still refuses a fourth leg, and the new leg isn't counted in it
    assert any(f.startswith("Smoke ceiling") for f in L.budget_guard("smoke_a", LEG, recs, [], hours))
    assert L.R.committed(again, "smoke", hours) == L.R.committed(recs, "smoke", hours)


def test_it_needs_its_own_words_and_the_frozen_rows_still_hold(clone):
    L = _launcher()
    text = _text(clone)
    fail, _ = L.section12_problems(text, "smoke_b2", _appr(clone))
    assert len(fail) == 1 and "has no 'smoke_rerun' cell" in fail[0], fail
    fail, _ = L.section12_problems(text, "smoke_b2", _appr(clone, usd=5.0, words=""))
    assert len(fail) == 1 and "is empty" in fail[0], fail
    fail, _ = L.section12_problems(text, "smoke_b2", _appr(clone, usd=10.0, words=WORDS))
    assert len(fail) == 1 and "usd is not the Smoke rerun ceiling, USD 5.0" in fail[0], fail
    fail, note = L.section12_problems(text, "smoke_b2", _appr(clone, usd=5.0, words=WORDS))
    assert fail == [] and any("Smoke rerun approval" in n and "DEVIATIONS.md" in n for n in note), (fail, note)
    bad = text.replace("| 10 | 10 |", "| 10 | 11 |", 1)
    fail, _ = L.section12_problems(bad, "smoke_b2", _appr(clone, usd=5.0, words=WORDS))
    assert len(fail) == 1 and "Smoke ceilings" in fail[0], fail


@pytest.mark.parametrize("stage", ["smoke_a", "main", "main_replace"])
def test_the_other_stages_need_no_rerun_cell(clone, stage):
    assert _launcher().section12_problems(_text(clone), stage, _appr(clone))[0] == []


def test_the_launcher_waits_for_the_new_verdict_file(clone):
    L = _launcher()
    assert L.NEUTRALITY.name == "neutrality_b2.json"
    import importlib.util
    spec = importlib.util.spec_from_file_location("b2_gate", str(clone.path(LANE + "/riders/neutrality_gate.py"))
                                                  if clone.path(LANE + "/riders/neutrality_gate.py").is_file() else
                                                  str(REPO / LANE / "riders" / "neutrality_gate.py"))
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    assert G.OUT_NAME + ".json" == L.NEUTRALITY.name
    assert G.LEGS == {"a": ("smoke_a", "e1brep_judge_count_vowels_s1399_leg_a", False), "b": ("smoke_b2", RID, True),
                      "c": ("smoke_c", "e1brep_judge_count_vowels_s1399_leg_c", False)}


def test_the_dated_rows_lead_from_the_frozen_pins_to_the_files(clone):
    """The real PRESPEC.md files and the real DEVIATIONS.md: each PIN row starts from the hash in force, and after the
    rows every pinned file on disk has its pin. A clone's copy of the note keeps its text and loses the rows."""
    L = _launcher()
    raw = (REPO / LANE / "DEVIATIONS.md").read_bytes().replace(b"\r\n", b"\n")
    rows = L.R.pin_deviations(raw.decode("ascii"))
    for prespec in ("/PRESPEC.md", "/riders/PRESPEC.md"):
        text = (REPO / LANE / prespec[1:]).read_bytes().replace(b"\r\n", b"\n").decode("ascii")
        body = L.R.fenced_blocks(text, "pins")[0]
        pins = {ln.split("  ")[1].strip(): ln.split("  ")[0] for ln in body if ln.strip()}
        assert len(pins) > 10
        for path, old, new, _date, _why in rows:
            if path in pins:
                assert pins[path] == old, path
                pins[path] = new
        for path, want in pins.items():
            assert lf_sha((REPO / path).read_bytes()) == want, path
    assert b"PIN " in raw and b"PIN " not in plan_bytes(LANE + "/DEVIATIONS.md")


def test_the_old_verdict_under_the_new_name_releases_nothing(clone):
    """The PASS on the old rider leg, copied to neutrality_b2.json: refused for its bundle, its gate and its ratio."""
    from datetime import datetime, timezone
    old = {"verdict": "PASS", "riders_healthy": True, "bundle_sha256": "a" * 64, "gate_sha256": "b" * 64,
           "riders_prespec_sha256": "d" * 64, "b_over_a_hours": 1.761}
    now = {"gate_pin": "c" * 64, "gate_at_commit": "c" * 64, "riders_prespec_sha256": "d" * 64}
    for stage in ("main", "main_replace"):
        fail = _launcher().submit_rules(stage, "e" * 64, _appr(clone), now=datetime(2027, 2, 1, tzinfo=timezone.utc),
                                        neutrality=old, riders=now)
        assert len(fail) == 3, fail
        assert all(any(w in f for f in fail) for w in ("bundle_sha256 is not", "isn't the pinned one", "1.7610")), fail
