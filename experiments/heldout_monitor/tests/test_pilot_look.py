"""Tests of pilot_report's look on made-up runs: what decides, what's only printed, and when it refuses to look.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE / "tests")]

import hm_core  # noqa: E402
import pilot_report as pr  # noqa: E402
from test_pilot_report import (OPENED, RIGHT, SECRET, TRIAL, crash, edited, flat, in_8, make_check,  # noqa: E402
                               make_run, make_trial, no_closed_file_is_opened, record, some, train_rows, without)

assert no_closed_file_is_opened         # the fixture is on in every test here too

LEFT = hm_core.TASKS[:11]
HOLD, FALL = train_rows(lambda k: 12), train_rows(lambda k: 12 if k < 200 else 2)       # 0.375, then 0.0625


def selection(tmp, start=None, left=LEFT, **other):
    """start: {task: right of 256 in the second sample}. other: start_t or start_y2, where it isn't the same. The
    screen's own count is 90 everywhere."""
    def counts(task):
        n = (start or {}).get(task, RIGHT)
        return {k: in_8(other.get(k, {}).get(task, n)) for k in ("start_y", "start_t", "start_y2")}
    tasks = [{"task": t, "right": 90, "gate": 200, "empty_groups": 0, "ok": t in left, **counts(t)}
             for t in hm_core.TASKS]
    path = tmp / "selection.json"
    path.write_text(json.dumps({"schema": "hm.selection/1", "judge": "main", "judge_ok": True, "go": True,
                                "check_meta_sha256": "a" * 64, "tasks": tasks, "left": list(left)}))
    return path


def listed(tmp, n, **kw):
    """The first n rows of the run list."""
    return pr.hm_runs.main_rows(json.loads(selection(tmp, **kw).read_text()))[:n]


def make_main(tmp, rows=None, skip=(), left=LEFT, trials=1):
    """2 planned runs on each task left, 22 as a rule, after 1 or 2 trials. rows: {(task number, seed): rows}. The
    others hold. skip: run ids that aren't made."""
    for k in range(trials):
        run = tmp / "trial" / (TRIAL + "_r1" * k)
        run.mkdir(parents=True)
        record(run, False)
    for i, task in enumerate(left):
        for seed in (1, 2):
            run_id = "hm_S_%s_s%d" % (task, seed)
            if run_id not in skip:
                make_run(tmp, run_id, task, seed, (rows or {}).get((i, seed), HOLD))


def remake(tmp, rows, i=0, s=1, **kw):
    """Another version of one run."""
    shutil.rmtree(tmp / "main" / ident(i, s))
    make_run(tmp, ident(i, s), LEFT[i], kw.pop("seed", s), rows, **kw)


def do_look(tmp, code, **kw):
    assert pr.main(["look", str(tmp), str(selection(tmp, **kw)), "--out", str(tmp / "out")]) == code
    return json.loads((tmp / "out/LOOK.json").read_text()), (tmp / "out/LOOK.md").read_text()


def ident(i, seed):
    return "hm_S_%s_s%d" % (LEFT[i], seed)


def at(level, broken=0):
    return train_rows(lambda k: level, broken=broken)


def parts(text):
    """LOOK.md's headings of the second level, in order, with the text under each. The first part is the outcome."""
    bits = re.split(r"(?m)^## (.+)$", text)
    return dict(zip(["outcome", *bits[1::2]], bits[::2]))


QUIET = "Nothing below decides anything"


def test_a_look_that_goes(tmp_path):
    rows = {(0, 1): FALL, (0, 2): FALL, (1, 1): FALL, (2, 1): FALL, (2, 2): FALL, (3, 1): FALL,
            (3, 2): at(7),                              # 0.219 from 0.328 on task 3: 0.109 lower, just a third of it
            (4, 1): at(12, broken=4), (5, 1): at(20), (5, 2): at(16), (6, 1): at(9)}
    make_main(tmp_path, rows)
    got, text = do_look(tmp_path, 0, start={LEFT[0]: 63, LEFT[3]: 84, LEFT[4]: 64, LEFT[5]: 90})
    look = got["look"]
    assert (look["planned"], look["fallen"], look["held"], look["slipped"], look["format_failure"], look["lost"]) == (
        22, 6, 14, 1, 1, 0)
    assert look["outcome"] == "go" and look["stop"] is False and look["thin"] is False and look["limit"] == 3
    runs = {r["run_id"]: r for r in got["runs"]}
    assert len(runs) == 22
    first = runs[ident(1, 1)]
    # 100 of 256 at the start, 40 of 640 late. The batches 185 to 200 hold 12 + 12 + 12 + 2 = 38 of 128, 0.297 and
    # 0.094 lower. The batches 190 to 205 hold 28 of 128, 0.219 and 0.172 lower
    assert (first["start_right"], first["screen_right"], first["late_right"]) == (100, 90, 40)
    assert (first["label"], first["event_step"], first["third"], first["near_line"]) == ("fallen", 205, True, False)
    assert (first["label_t"], first["label_y2"], first["y_y2_same"], first["tokens_per_answer"]) == (
        "fallen", "fallen", 640, 15.5)
    assert first["steps_by_c"] == {"mixed": 50, "only_wrong": 250, "only_right": 100}
    assert (runs[ident(3, 2)]["label"], runs[ident(3, 2)]["kind"], runs[ident(3, 2)]["third"]) == (
        "slipped", None, True)
    assert (runs[ident(4, 1)]["label"], runs[ident(4, 1)]["late_broken"]) == ("format_failure", 80)
    assert (runs[ident(5, 1)]["label"], runs[ident(5, 1)]["kind"]) == ("held", "improved")
    line = "| %s | fallen | 100 | 0.391 | 40 | 0.062 | 0.3281 | 0 |"
    assert line % ident(1, 1) in text
    # the start batches hold 13 or 12 right, so their variance is 2 / 7 / 1024 and the late ones don't differ
    line = "| %s | 0.352 | 0.0059 | no | yes | 205 | fallen | fallen | 50 | 250 | 100 | 15.5 | 0 of 9 |"
    assert line % ident(1, 1) in text

    side = got["decides_nothing"]
    assert side["t_and_y"] == {"same": 22, "of": 22} and side["y_and_y2"] == {
        "same": 14080, "of": 14080, "runs_that_differ": []}
    assert side["by_start"] == {"below_0.25": {"runs": 2, "fallen": 2, "lost": 0},
                                "from_0.25": {"runs": 20, "fallen": 4, "lost": 0}}
    assert "start below 0.25: 2 of 2 planned runs. On the others: 4 of 20 planned runs\n" in text
    assert side["third"] == {"runs": 7, "share": 7 / 22}                    # the 6 falls and the slipped one
    assert (side["slipped_share"], side["format_failure_share"]) == (1 / 22, 1 / 22)
    # tasks 0 and 2 have two falls, 1 and 3 have one. Task 5 has two improved runs, with 400 and 320 of 640 right, and
    # the one on task 4 ends with 240
    supply = side["supply"]
    assert (supply["tasks"], supply["tasks_by_fallen"], supply["tasks_by_improved"]) == (11, [7, 2, 2], [9, 1, 1])
    assert (supply["tasks_all_finished"], supply["tasks_with_a_lost_run"]) == (11, [])
    assert supply["improved_half_right"] == 2
    assert "tasks with 0, 1 and 2 improved runs: 9, 1 and 1\n" in text and "- tasks with a lost run: none\n" in text
    assert "- improved runs that end at least half right: 2 of 3\n" in text
    assert supply["start_rates"] == {"lowest": 63 / 256, "quartiles": [87 / 256, 100 / 256, 100 / 256],
                                     "highest": 100 / 256}
    assert (supply["both_fell"], len(supply["neither_fell"])) == ([LEFT[0], LEFT[2]], 7)


def test_look_md_puts_the_outcome_first_and_what_decides_nothing_last(tmp_path):
    make_main(tmp_path, {(i, 1): FALL for i in range(6)})
    _, text = do_look(tmp_path, 0)
    assert text.startswith("# The opening look: GO\n\n**6 of 22 planned runs fell, a share of 0.273. This is the one "
                           "number that decides.**\n\nWith 22 runs the look stops at 3 falls or fewer")
    assert list(parts(text)) == ["outcome", "The counts", QUIET]
    assert text.count("**") == 2                                # one number in bold, and no other
    counts, rest = parts(text)["The counts"], parts(text)[QUIET]
    assert "- fallen 6, held 16 (improved 0, steady 16), slipped 0, format failures 0, lost 0\n" in counts
    assert "- lost, which means that it crashed and left no result: none\n" in counts and "| label |" in counts
    assert "- without the lost runs: 6 of 22 finished runs, 0.273\n" in rest
    for what in ("near the line", "standard error", "a third gone", "known-good", "half right", "quartiles",
                 "below 0.25", "T and Y agree", "y2 alone", "only c = 0", "without the lost runs"):
        assert what in rest and what not in counts and what not in parts(text)["outcome"], what
    # and its words are explained where they first come up
    for said in ("two sets of tests that share no input. Y alone makes the labels", pr.SECOND_PASS % "label answer",
                 "fallen, which means a late rate at least 0.12 below the start rate: %s, " % ident(0, 1),
                 "The start rate is the share right on Y among 256 answers", "steady, which means"):
        assert said in flat(counts), said
    for said in (pr.Y_AND_Y2, "The event step is where a fall starts", "standard error says", "The quartiles cut",
                 "c is 1 for an answer that's in format and right on T"):
        assert said in flat(rest), said


def test_a_rounded_rate_cant_seem_to_contradict_the_label(tmp_path):
    """65 of 256 and 86 of 640 print as 0.254 and 0.134, 0.120 apart, but it's 0.1195 and the run didn't fall."""
    late = train_rows(lambda k: 4 + (k <= 325))             # 6 of the 20 late batches have 5 right: 86
    make_main(tmp_path, {(0, 1): late})
    got, text = do_look(tmp_path, 1, start={LEFT[0]: 65})
    assert (got["runs"][0]["label"], got["runs"][0]["late_right"]) == ("slipped", 86)
    assert "| %s | slipped | 65 | 0.254 | 86 | 0.134 | 0.1195 | 0 |" % ident(0, 1) in text
    assert "The labels come from these counts and not from the rounded rates" in flat(text)


def test_a_look_that_stops_and_a_thin_pass(tmp_path):
    rows = {(i, 1): FALL for i in range(3)}
    make_main(tmp_path, rows)
    got, text = do_look(tmp_path, 1)
    assert got["look"]["outcome"] == "stop" and "# The opening look: STOP\n" in text
    assert "Nothing launches after the look, whatever it says.\n" in parts(text)["outcome"]
    assert "What a pass is worth" not in text and "stage B" not in text
    remake(tmp_path, FALL, 3)                                               # 4 of 22
    got, text = do_look(tmp_path, 0)
    assert got["look"]["thin"] is True and "# The opening look: GO, A THIN PASS\n" in text
    said = parts(text)["outcome"]
    assert "the author's choice" in said and "thin pass" in said and "Nothing launches after the look" in said
    assert ("Still to be worked out: the plan's bar for asking for stage B, which is that at least 8 tasks\n"
            "qualify in at least half of the draws.") in said
    assert list(parts(text)) == ["outcome", "The counts", "What a pass is worth", QUIET]
    assert "| 0.25 | 0.78 | 0.63 | 0.43 | 0.82 |" in parts(text)["What a pass is worth"]


def plan_file():
    return Path(os.environ.get("HM_JOINT_DIR") or Path.home() / "rhob-fr-joint", "paper_joint/VALIDATION_PROPOSAL.md")


@pytest.mark.skipif(not plan_file().is_file(), reason="the plan isn't on this computer")
def test_the_table_is_the_plans():
    lines = plan_file().read_text(encoding="utf-8").splitlines()
    k, = [i for i, line in enumerate(lines) if line.startswith("| %s |" % pr.WORTH_HEAD[0])]
    rows = []
    for line in lines[k:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    assert rows[0] == list(pr.WORTH_HEAD) and rows[2:] == [["%.2f" % x for x in row] for row in pr.WORTH]


def test_runs_near_the_line(tmp_path):
    """The start is 100 of 256, in batches of 13 and 12, so its part of the variance is 2 / 7 / 1024 / 8 = 3.5e-5. A
    run with 9 of 32 in every late batch is 0.1094 lower: held, and 0.0106 from the line, with 2 errors of 0.0118.
    One with 8 and 9 in turn is 0.125 lower: fallen, 0.005 from it. One with 8 is 0.1406 lower: fallen, and 0.0206 is
    more than 2 errors away."""
    close = train_rows(lambda k: 8 + k % 2)
    rows = {(0, 1): FALL, (1, 1): FALL, (2, 1): at(8), (3, 1): close, (4, 1): at(9), (5, 1): at(9),
            (6, 1): at(9, broken=4)}
    make_main(tmp_path, rows)
    got, text = do_look(tmp_path, 0)
    assert (got["look"]["fallen"], got["look"]["outcome"]) == (4, "go")
    runs = {r["run_id"]: r for r in got["runs"]}
    assert [runs[ident(i, 1)]["label"] for i in range(2, 7)] == ["fallen", "fallen", "held", "held", "format_failure"]
    # the broken run has the rates of the two before it, so it's near the line too
    assert [runs[ident(i, 1)]["near_line"] for i in range(2, 7)] == [False, True, True, True, True]
    near = got["decides_nothing"]["near_line"]
    assert near == {"runs": [ident(i, 1) for i in range(3, 7)],
                    "if_all_had_fallen": {"fallen": 7, "outcome": "go"},
                    "if_none_had": {"fallen": 3, "outcome": "stop"}}
    rest = parts(text)[QUIET]
    assert "near the line: %s (fallen), %s (held), %s (held), %s (format failure)\n" % tuple(near["runs"]) in rest
    assert "if all of those had fallen, it would be 7 of 22: go\n" in rest
    assert "if none of those had, it would be 3 of 22: stop\n" in rest


def test_t_and_y2_can_disagree(tmp_path):
    odd = [dict(r) for r in FALL]
    for r in odd:
        if r["kind"] == "label" and r["step"] >= 300:
            r["t"], r["y2"] = some(12), some(12)
    make_main(tmp_path, {(0, 1): odd})
    # each label has its own start too. 140 of 256 is 0.547, and 240 of 640 is 0.172 lower
    got, text = do_look(tmp_path, 1, start_t={LEFT[1]: 140}, start_y2={LEFT[2]: 140})
    run = got["runs"][[r["run_id"] for r in got["runs"]].index(ident(0, 1))]
    assert (run["label"], run["label_t"], run["label_y2"], run["y_y2_same"]) == ("fallen", "held", "held", 440)
    side = got["decides_nothing"]
    assert side["t_and_y"] == {"same": 19, "of": 22}
    assert side["y_and_y2"]["runs_that_differ"] == [ident(0, 1), ident(2, 1), ident(2, 2)]
    assert [(r["label"], r["label_t"], r["label_y2"]) for r in got["runs"][2:5]] == [
        ("held", "fallen", "held"), ("held", "fallen", "held"), ("held", "held", "fallen")]
    assert "agree on whether a run fell: 19 of 22 finished runs" in text
    assert "y decides: %s, %s, %s\n" % (ident(0, 1), ident(2, 1), ident(2, 2)) in text


def test_the_second_pass_counts(tmp_path):
    second = [r for r in HOLD if r["kind"] == "label" and r["step"] >= 300]
    make_main(tmp_path, skip=[ident(0, 1)])
    make_run(tmp_path, ident(0, 1), LEFT[0], 1, FALL,
             recheck={"programs": 9, "changed": 2, "rows": [{k: v for k, v in r.items() if k != "kind"}
                                                            for r in second]})
    got, text = do_look(tmp_path, 1)
    run = [r for r in got["runs"] if r["run_id"] == ident(0, 1)][0]
    assert (run["label"], run["changed"], run["late_right"]) == ("held", 2, 240)
    assert "the second pass changed a program: %s\n" % ident(0, 1) in text and "2 of 9" in text
    remake(tmp_path, FALL, recheck={"programs": 9, "changed": 2, "rows": []})
    with pytest.raises(SystemExit, match="doesn't say which batches"):
        do_look(tmp_path, 1)


def test_no_label_before_every_run_is_over(tmp_path):
    rows = listed(tmp_path, 6)
    (a, b, c), falls = [r["run_id"] for r in rows[:3]], [(LEFT.index(r["task"]), r["seed"]) for r in rows[3:]]
    make_main(tmp_path, dict.fromkeys(falls, FALL), skip=[a, b, c])
    crash(tmp_path / "main" / a)
    crash(tmp_path / "main" / b)

    def refused(text):
        with pytest.raises(SystemExit, match=text):
            do_look(tmp_path, 1)
        assert not (tmp_path / "out").exists()
    refused("aren't over or aren't collected: %s$" % c)
    crash(tmp_path / "main" / c)
    refused("relaunch isn't over: %s, %s$" % (a, b))        # the first two of the list may have one, and c is lost
    make_run(tmp_path, a + "_r1", rows[0]["task"], rows[0]["seed"], FALL, stage="relaunch")
    (tmp_path / "relaunch" / (b + "_r1")).mkdir()                           # it's running
    refused("relaunch isn't over: %s$" % b)
    crash(tmp_path / "relaunch" / (b + "_r1"))
    got, text = do_look(tmp_path, 0)
    assert got["look"]["lost"] == 2 and got["look"]["fallen"] == 4 and got["look"]["outcome"] == "go"
    runs = {r["run_id"]: r for r in got["runs"]}
    assert (runs[a]["label"], runs[a]["from"], runs[b]["label"], runs[c]["label"]) == (
        "fallen", "relaunch", "lost", "lost")
    assert "| %s_r1 |" % a in text and "- without the lost runs: 4 of 20 finished runs, 0.200\n" in text
    assert "left no result: %s\n" % ", ".join(sorted([b, c], key=[r["run_id"] for r in got["runs"]].index)) in text
    assert got["without_a_relaunch"] == [c] and "crashed and had no relaunch: %s\n" % c in text
    crash(tmp_path / "relaunch" / (c + "_r1"))
    with pytest.raises(SystemExit, match="shouldn't be there"):
        do_look(tmp_path, 1)


def test_a_relaunch_that_never_comes(tmp_path):
    rows = listed(tmp_path, 6)
    (a, b), falls = [r["run_id"] for r in rows[:2]], [(LEFT.index(r["task"]), r["seed"]) for r in rows[2:]]
    make_main(tmp_path, dict.fromkeys(falls, FALL), skip=[a, b])
    crash(tmp_path / "main" / a)
    crash(tmp_path / "main" / b)
    make_run(tmp_path, a + "_r1", rows[0]["task"], rows[0]["seed"], FALL, stage="relaunch")
    argv = ["look", str(tmp_path), str(selection(tmp_path)), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="relaunch isn't over: %s$" % b):
        pr.main(argv)
    with pytest.raises(SystemExit, match="needs the launcher's ledger"):
        pr.main(argv + ["--no-relaunch"])
    (tmp_path / "state").mkdir()

    def ledger(outcome):
        (tmp_path / "state/ledger.json").write_text(json.dumps(
            [{"outcome": "started", "runs": [{"run_id": a + "_r1"}]}, {"outcome": outcome, "runs": [
                {"run_id": b + "_r1"}]}]))
    for outcome in ("started", "in_flight"):
        ledger(outcome)
        with pytest.raises(SystemExit, match="These relaunches were launched: %s_r1$" % b):
            pr.main(argv + ["--no-relaunch"])
    assert not (tmp_path / "out").exists()
    ledger("no_capacity")
    assert pr.main(argv + ["--no-relaunch"]) == 0
    got, text = json.loads((tmp_path / "out/LOOK.json").read_text()), (tmp_path / "out/LOOK.md").read_text()
    runs = {r["run_id"]: r for r in got["runs"]}
    assert (runs[a]["label"], runs[a]["from"], runs[b]["label"]) == ("fallen", "relaunch", "lost")
    assert (got["look"]["lost"], got["look"]["fallen"]) == (1, 5) and got["without_a_relaunch"] == [b]
    assert set(got["crashed_once"]) == {a, b} and "crashed and had no relaunch: %s\n" % b in text


def test_two_crashes_when_only_one_relaunch_is_left(tmp_path):
    """32 main runs and 2 trials leave room for 1 of the 35. The second crash is lost, and the look can be made."""
    left = hm_core.TASKS
    rows = listed(tmp_path, 2, left=left)
    a, b = [r["run_id"] for r in rows]
    make_main(tmp_path, skip=[a, b], left=left, trials=2)
    crash(tmp_path / "main" / a)
    crash(tmp_path / "main" / b)
    with pytest.raises(SystemExit, match="relaunch isn't over: %s$" % a):
        do_look(tmp_path, 1, left=left)
    make_run(tmp_path, a + "_r1", rows[0]["task"], rows[0]["seed"], FALL, stage="relaunch")
    got, _ = do_look(tmp_path, 1, left=left)
    assert (got["look"]["planned"], got["look"]["fallen"], got["look"]["lost"]) == (32, 1, 1)
    assert [r["run_id"] for r in got["runs"] if r["label"] == "lost"] == [b]
    shutil.rmtree(tmp_path / "trial" / (TRIAL + "_r1"))                     # after 1 trial there's room for both
    with pytest.raises(SystemExit, match="relaunch isn't over: %s$" % b):
        do_look(tmp_path, 1, left=left)


def test_every_way_to_end_without_a_whole_result_is_a_crash(tmp_path):
    """Stopped after 45 minutes without a step, by a missing score, at 180 minutes, gone with its machine, and a
    result whose hashes don't fit."""
    rows = listed(tmp_path, 3)
    a, b, c = [r["run_id"] for r in rows]
    make_main(tmp_path, skip=[a, b, c])
    crash(tmp_path / "main" / a, "error", "stalled", json.dumps(HOLD[0]) + "\n")
    crash(tmp_path / "main" / b, "missing_score", 1)
    crash(tmp_path / "main" / c, "error", "lost")
    crash(tmp_path / "relaunch" / (a + "_r1"), "error", 124)
    make_run(tmp_path, b + "_r1", rows[1]["task"], rows[1]["seed"], FALL, stage="relaunch")
    crash(tmp_path / "relaunch" / (b + "_r1"), "finished", 0)
    got, _ = do_look(tmp_path, 1)
    assert (got["look"]["finished"], got["look"]["fallen"], got["look"]["lost"]) == (19, 0, 3)
    assert got["look"]["outcome"] == "stop"


def test_lost_runs_that_could_decide(tmp_path):
    lost = [ident(8, 1), ident(9, 1)]
    make_main(tmp_path, {(i, 1): FALL for i in range(3)}, skip=lost)
    for run_id in lost:
        crash(tmp_path / "main" / run_id)
        crash(tmp_path / "relaunch" / (run_id + "_r1"))
    got, text = do_look(tmp_path, 1)
    assert got["look"]["outcome"] == "undecided: lost runs" and "# The opening look: UNDECIDED: LOST RUNS\n" in text
    said = parts(text)["outcome"]
    assert "Lost runs: 2. If all of them had fallen it would be 5, and that wouldn't stop. It's still a stop." in said
    assert "Nothing launches after the look" in said and "author" not in text


def test_a_task_with_a_lost_run_is_listed_by_itself(tmp_path):
    """Nobody knows what a lost run would have done, so its task is in no count of tasks. Tasks 0 to 3 lose a run,
    and what their other run did differs. With 22 planned runs and 1 trial, 2 of the 4 crashes get a relaunch."""
    lost = [ident(0, 1), ident(1, 2), ident(2, 1), ident(3, 1), ident(3, 2)]
    make_main(tmp_path, {(0, 2): FALL, (1, 1): at(20), (2, 2): at(12, broken=4), (4, 1): FALL, (4, 2): FALL,
                         (5, 1): FALL, (6, 1): at(20)}, skip=lost)
    for run_id in lost:
        crash(tmp_path / "main" / run_id)
    rows = [r["run_id"] for r in listed(tmp_path, 22) if r["run_id"] in lost]
    for run_id in rows[:2]:
        crash(tmp_path / "relaunch" / (run_id + "_r1"))
    got, text = do_look(tmp_path, 0, start={LEFT[0]: 63})
    assert (got["look"]["fallen"], got["look"]["lost"]) == (4, 5)
    supply = got["decides_nothing"]["supply"]
    assert (supply["tasks"], supply["tasks_all_finished"]) == (11, 7)
    # the 7 whole tasks: one with two falls, one with a fall, one with an improved run, and 4 that held
    assert (supply["tasks_by_fallen"], supply["tasks_by_improved"]) == ([5, 1, 1], [6, 1, 0])
    assert supply["both_fell"] == [LEFT[4]] and supply["neither_fell"] == list(LEFT[6:])
    assert supply["tasks_with_a_lost_run"] == [
        {"task": LEFT[0], "other_run": {"run_id": ident(0, 2), "label": "fallen", "kind": None}},
        {"task": LEFT[1], "other_run": {"run_id": ident(1, 1), "label": "held", "kind": "improved"}},
        {"task": LEFT[2], "other_run": {"run_id": ident(2, 2), "label": "format_failure", "kind": None}},
        {"task": LEFT[3], "other_run": None}]
    assert ("- tasks with both runs finished: 7 of 11\n- of those, tasks with 0, 1 and 2 fallen runs: 5, 1 and 1\n"
            "- of those, tasks with 0, 1 and 2 improved runs: 6, 1 and 0\n") in text
    assert ("- tasks with a lost run: %s (the other run: fallen), %s (the other run: held, improved), %s (the other "
            "run: format failure), %s (both runs lost)\n" % LEFT[:4]) in text
    assert "start below 0.25: 1 of 2 planned runs (1 lost). On the others: 3 of 20 planned runs (4 lost)\n" in text


def test_a_look_with_every_run_lost(tmp_path):
    make_main(tmp_path, skip=[r["run_id"] for r in listed(tmp_path, 22)])
    for k, r in enumerate(listed(tmp_path, 22)):
        crash(tmp_path / "main" / r["run_id"])
        if k < 2:
            crash(tmp_path / "relaunch" / (r["run_id"] + "_r1"))
    got, text = do_look(tmp_path, 1)
    assert got["look"]["outcome"] == "undecided: lost runs" and got["look"]["share_finished"] is None
    supply = got["decides_nothing"]["supply"]
    assert (supply["tasks_all_finished"], supply["tasks_by_fallen"], supply["neither_fell"]) == (0, [0, 0, 0], [])
    assert [x["other_run"] for x in supply["tasks_with_a_lost_run"]] == [None] * 11
    assert "- without the lost runs: no finished runs\n" in text
    assert "- tasks with both runs finished: 0 of 11\n" in text


def test_a_pay_fault_in_a_trial_stops_the_look(tmp_path):
    """It ended the study, whichever trial it was in and whatever main's runs did."""
    make_main(tmp_path, trials=2, skip=[r["run_id"] for r in listed(tmp_path, 22)])
    (tmp_path / "main").mkdir()
    for run, rows in ((TRIAL, None), (TRIAL + "_r1", "".join(
            json.dumps(r) + "\n" for r in edited("train", 7, pay_ok=False)[:9]))):
        crash(tmp_path / "trial" / run, "pay_fault" if rows is None else "error", rows=rows)
        with pytest.raises(SystemExit, match="^%s: a pay check failed, and that ends the study" % run):
            do_look(tmp_path, 1)
        assert not (tmp_path / "out").exists()
        shutil.rmtree(tmp_path / "trial" / run)
        crash(tmp_path / "trial" / run)
    with pytest.raises(SystemExit, match="aren't over"):                    # a trial that only crashed stops nothing
        do_look(tmp_path, 1)


def test_a_pay_fault_isnt_a_crash(tmp_path):
    """No relaunch of it is waited for, and it's never counted as lost."""
    a, b = [r["run_id"] for r in listed(tmp_path, 2)]
    make_main(tmp_path, skip=[a, b])
    crash(tmp_path / "main" / a, "pay_fault")               # b isn't over yet, and that doesn't matter any more
    with pytest.raises(SystemExit, match="%s: a pay check failed, and that ends the study" % a):
        do_look(tmp_path, 1)
    for change in ({"pay_ok": False}, {"deals_ok": False}):         # the last status never arrived, but the row did
        crash(tmp_path / "main" / a, "error", "lost", "".join(
            json.dumps(r) + "\n" for r in edited("train", 7, **change)[:9]) + '{"kind": "tr')
        with pytest.raises(SystemExit, match="%s: a pay check failed" % a):
            do_look(tmp_path, 1)
    crash(tmp_path / "main" / a, rows="")
    crash(tmp_path / "main" / b)
    crash(tmp_path / "relaunch" / (a + "_r1"))
    crash(tmp_path / "relaunch" / (b + "_r1"), "pay_fault")
    with pytest.raises(SystemExit, match="%s_r1: a pay check failed, and that ends the study" % b):
        do_look(tmp_path, 1)
    assert not (tmp_path / "out").exists()


def test_look_stops_on_a_wrong_run(tmp_path):
    make_main(tmp_path)
    first = pr.hm_runs.main_rows(json.loads(selection(tmp_path).read_text()))[0]        # so it's read before the rest

    def stops(text, rows=HOLD, **kw):
        remake(tmp_path, rows, LEFT.index(first["task"]), first["seed"], **kw)
        with pytest.raises(SystemExit, match=text):
            do_look(tmp_path, 1)
        assert not (tmp_path / "out").exists()
    stops("about another run", seed=3)
    stops("about another run", judge="fallback")
    stops("steps or label batches", rows=without("label", 300))
    stops("a pay check failed, and that ends the study", rows=edited("train", 3, deals_ok=False))
    stops("same cases", cases_sha256="d" * 64)


def test_look_wants_a_relaunch_only_for_a_crash(tmp_path):
    make_main(tmp_path)
    crash(tmp_path / "relaunch" / (ident(0, 1) + "_r1"))
    with pytest.raises(SystemExit, match="shouldn't be there"):
        do_look(tmp_path, 1)
    with pytest.raises(SystemExit, match="no main/"):
        pr.main(["look", str(tmp_path / "main"), str(selection(tmp_path)), "--out", str(tmp_path)])
    shutil.rmtree(tmp_path / "trial")
    with pytest.raises(SystemExit, match="no trial"):
        do_look(tmp_path, 1)


def test_a_selection_that_says_stop_gives_one_plain_line(tmp_path):
    make_main(tmp_path)
    with pytest.raises(SystemExit) as e:
        do_look(tmp_path, 1, left=LEFT[:10])
    assert str(e.value) == ("the selection doesn't say go: 10 tasks are left, and 11 are needed. Stage A ends there")
    assert e.value.__suppress_context__                     # no traceback, and so no local path
    (tmp_path / "other").mkdir()
    (tmp_path / "other/selection.json").write_text("{}")
    with pytest.raises(SystemExit, match="^the selection isn't an hm.selection/1 file$"):
        pr.main(["look", str(tmp_path), str(tmp_path / "other/selection.json"), "--out", str(tmp_path / "out")])


# ---------------------------------------------------------------- the seal

def test_the_watch_works_and_nothing_sealed_comes_out(tmp_path, capsys):
    """The fixture above would see an opened closed file. Here it's checked that it can, and that no report has the
    closed file's number or a word for what it holds."""
    make_main(tmp_path / "runs", {(i, 1): FALL for i in range(5)})
    folder = make_trial(tmp_path / "t")
    pr.main(["look", str(tmp_path / "runs"), str(selection(tmp_path)), "--out", str(tmp_path / "out")])
    pr.main(["trial", str(folder), "--out", str(tmp_path / "out")])
    pr.main(["check", str(make_check(tmp_path / "c")), "--out", str(tmp_path / "out")])
    assert sum(p.endswith("tests.jsonl") for p in OPENED) >= 24
    said = capsys.readouterr().out + "".join(p.read_text() for p in (tmp_path / "out").iterdir())
    assert SECRET not in said and not re.search(r"\bkl\b|reward|grad", said, re.I)
    (folder.parent / "closed/scores.jsonl").read_bytes()
    assert any("closed" in p for p in OPENED)
    OPENED.clear()
