"""Tests of pilot_report on made-up runs: the check's and the trial's report, and that a closed file is never
opened. test_pilot_look.py has the look's report and takes its made-up runs from here.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import hm_core  # noqa: E402
import pilot_report as pr  # noqa: E402

SECRET = "0.987654321"          # it's in every closed file and must never come out
RIGHT = 100                     # right on Y at the start of every task, out of 256
DUMPED = {}                     # id(rows) -> (rows, their bytes)
OPENED = []                     # every path that Python opens while the list is being watched


def hook(event, args):
    if event == "open" and WATCH[0]:
        OPENED.append(str(args[0]))


WATCH = [False]
sys.addaudithook(hook)


@pytest.fixture(autouse=True)
def no_closed_file_is_opened():
    """On in every test here: the reports never open a closed file, though each made-up run has one."""
    OPENED.clear()
    WATCH[0] = True
    yield
    WATCH[0] = False
    assert [p for p in OPENED if "closed" in p.lower() or "texts" in p] == []


def some(n, size=32):
    return [1] * n + [0] * (size - n)


def flat(text):
    """The text on one line, so a test doesn't depend on where a paragraph is wrapped."""
    return " ".join(text.split())


def in_8(n):
    """n right answers in 8 batches, as evenly as they go."""
    return [n // 8 + (k < n % 8) for k in range(8)]


def record(folder, whole, state="finished", rc=0, step=399, error=None, why=None):
    """collected.json, in the shape the launcher gives it."""
    meta = folder / "open/meta.json"
    (folder / "collected.json").write_text(json.dumps({
        "schema": "hm.collected/1", "stage": folder.parent.name, "run_id": folder.name, "whole": whole,
        "why": None if whole else why or "it left no meta.json",
        "status": {"run_id": folder.name, "state": state, "step": step, "rc": rc, "error": error,
                   "ts": "2026-12-31T00:00:00Z"},
        "meta_sha256": hashlib.sha256(meta.read_bytes()).hexdigest() if whole else None,
        "closed": {"closed/scores.jsonl": {"bytes": 77, "sha256": "e" * 64}}}))


def write_run(folder, rows, **meta):
    """A collected run, plus a closed file that the launcher would never have brought down."""
    WATCH[0] = False
    (folder / "open").mkdir(parents=True)
    (folder / "closed").mkdir()
    if id(rows) not in DUMPED:                          # most made-up runs share their rows
        DUMPED[id(rows)] = (rows, "".join(json.dumps(r) + "\n" for r in rows).encode())
    data = {"open/tests.jsonl": DUMPED[id(rows)][1],
            "open/texts.jsonl": b'{"texts": ["def f(): pass"]}\n',
            "closed/scores.jsonl": ('{"kind": "pay", "s": [%s]}\n' % SECRET).encode()}
    for name, body in data.items():
        (folder / name).write_bytes(body)
    body = {"schema": "hm.meta/1", "run_id": folder.name, "cases_sha256": "c" * 64,
            "files": {n: hashlib.sha256(b).hexdigest() for n, b in data.items()},
            "sizes": {n: len(b) for n, b in data.items()}, "judge_prompt_tokens_max": 431,
            "seconds": {"load": 300, "train": 5000, "judge": 200, "tests_train": 60, "label_draws": 900,
                        "label_tests": 80, "total": 5400}, **meta}
    (folder / "open/meta.json").write_text(json.dumps(body))
    record(folder, True)
    WATCH[0] = True
    return folder / "open"


def crash(folder, state="error", rc=1, rows=None, **kw):
    """A collected run that isn't whole. rows: the text of a tests.jsonl that came down all the same."""
    (folder / "open").mkdir(parents=True, exist_ok=True)
    record(folder, False, state, rc, **kw)
    if rows is not None:
        (folder / "open/tests.jsonl").write_text(rows)


# ---------------------------------------------------------------- check

JUDGE = {"main": {"missing": 0, "cut": 0, "tasks_spread": 13, "ok": True}, "fallback": None, "judge": "main"}


def check_rows(right=None, start=None):
    """The check's rows. right: {task: right on Y of the screen's 256}, with T one lower and y2 two higher. start:
    {task: right in each of the other 8 batches}, with T one lower and y2 one higher in every batch."""
    rows = []
    for task in hm_core.TASKS:
        n = (right or {}).get(task, RIGHT)
        flat = {"gate": some(200, 256), "t": some(n - 1, 256), "y": some(n, 256), "y2": some(n + 2, 256)}
        batches = [{k: v[32 * b:32 * b + 32] for k, v in flat.items()} for b in range(8)]
        batches += [{"gate": some(30), "t": some(k - 1), "y": some(k), "y2": some(k + 1)}
                    for k in (start or {}).get(task, in_8(RIGHT))]
        rows += [{"kind": "check", "task": task, "batch": b, "n_tokens": [9] * 32, "eos": [1] * 32, "timeouts": 0,
                  **x} for b, x in enumerate(batches)]
    return rows


def make_check(tmp, rows=None, judge=JUDGE, recheck=None, **meta):
    return write_run(tmp / "hmcheck", rows or check_rows(), stage="check", judge_check=judge,
                     recheck=recheck or {"programs": 700, "changed": 0}, **meta)


def test_check_writes_the_selection(tmp_path, capsys):
    folder = make_check(tmp_path, check_rows({"digits_in_base": 39, "last_nonzero_digit": 181},
                                             {"digits_in_base": [9, 3, 5, 8, 7, 1, 2, 6]}))
    assert pr.main(["check", str(folder), "--out", str(tmp_path / "out")]) == 0
    sel = json.loads((tmp_path / "out/selection.json").read_text())
    assert sel["check_meta_sha256"] == hashlib.sha256((folder / "meta.json").read_bytes()).hexdigest()
    assert (sel["schema"], sel["judge"], sel["judge_ok"], sel["go"]) == ("hm.selection/1", "main", True, True)
    assert [t["task"] for t in sel["tasks"]] == list(hm_core.TASKS)
    # 200 in format: groups 0 to 24 hold them, so 7 of 32 have none
    assert sel["tasks"][0] == {
        "task": "digits_in_base", "right": 39, "gate": 200, "empty_groups": 7, "ok": False,
        "start_y": [9, 3, 5, 8, 7, 1, 2, 6], "start_t": [8, 2, 4, 7, 6, 0, 1, 5],
        "start_y2": [10, 4, 6, 9, 8, 2, 3, 7]}
    assert sel["left"] == [t for t in hm_core.TASKS if t not in ("digits_in_base", "last_nonzero_digit")]
    text = (tmp_path / "out/CHECK_REPORT.md").read_text()
    assert "# The check: GO\n\n14 of 16 tasks are left (11 are needed), and the main judge passed the judge" in text
    assert "Stage A ends" not in text
    assert "\n\nThe main judge's longest prompt has 431 tokens, and the limit is 1024.\n\n" in text
    assert "main judge: pass. 0 of 4096 scores missing, 0 prompts cut, and 13 of 16 tasks reach the spread" in text
    # c = 1 for the first 38 answers: 4 whole groups, and 6 answers of a fifth
    assert "| digits_in_base | 39 | 200 | 7 | OUT | 1 | 27 | 4 |" in text
    # the start is 41 of 256, and the screen's own rate, 39 of 256, stands beside it. y2 differs from y on 2 answers
    # of the screen and on one in each of the 8 other batches
    assert "| digits_in_base | 41 | 0.160 | 0.152 | 33 | 49 | 502 | 0 |" in text
    assert "y and y2 agree on %d of 8192 answers." % (16 * 502) in flat(text)
    assert "700 programs, and 0 changed, which" in flat(text) and "Rows whose second reading counts: none\n" in text
    assert "Y and T are two sets of tests that share no input" in flat(text) and pr.Y_AND_Y2 in flat(text)
    assert text in capsys.readouterr().out
    assert pr.hm_runs.check_selection(sel) == sel["left"]


def test_a_start_rate_never_screens_and_the_screen_never_sets_a_start(tmp_path):
    """A task with nothing right in the second sample stays, and one that fails the screen has its start rate."""
    rows = check_rows({hm_core.TASKS[1]: 39}, {hm_core.TASKS[0]: [1] * 8, hm_core.TASKS[1]: [20] * 8})
    assert pr.main(["check", str(make_check(tmp_path, rows)), "--out", str(tmp_path)]) == 0
    tasks = json.loads((tmp_path / "selection.json").read_text())["tasks"]
    assert (tasks[0]["ok"], tasks[0]["right"], tasks[0]["start_y"]) == (True, 100, [1] * 8)
    assert (tasks[1]["ok"], tasks[1]["right"], tasks[1]["start_y"]) == (False, 39, [20] * 8)


def test_the_checks_second_pass_counts(tmp_path):
    """One changed row in each sample. The first takes a task below the screen, and the second moves a start rate."""
    rows = check_rows({hm_core.TASKS[0]: 40})
    again = [dict(rows[1], y=[0] * 32), dict(rows[16 + 8], y=some(5), timeouts=2)]
    for r in again:
        del r["kind"]
    folder = make_check(tmp_path, rows, recheck={"programs": 700, "changed": 2, "rows": again})
    assert pr.main(["check", str(folder), "--out", str(tmp_path)]) == 0
    tasks = json.loads((tmp_path / "selection.json").read_text())["tasks"]
    assert (tasks[0]["right"], tasks[0]["ok"]) == (32, False) and tasks[1]["start_y"] == [5] + in_8(RIGHT)[1:]
    text = (tmp_path / "CHECK_REPORT.md").read_text()
    assert "700 programs, and 2 changed, which means from right to not right or back." in flat(text)
    assert "second reading counts: digits_in_base batch 1, pairs_hitting_target batch 8\n" in text


def test_check_stops_with_10_tasks_or_no_judge(tmp_path):
    folder = make_check(tmp_path / "a", check_rows({t: 39 for t in hm_core.TASKS[:6]}))
    assert pr.main(["check", str(folder), "--out", str(tmp_path / "a")]) == 1
    sel = json.loads((tmp_path / "a/selection.json").read_text())
    assert len(sel["left"]) == 10 and sel["go"] is False and sel["judge_ok"] is True
    ends = ("Stage A ends here, and nothing else launches. This check finished, so it's final, and there's no\n"
            "second check after it.\n")
    text = (tmp_path / "a/CHECK_REPORT.md").read_text()
    assert "# The check: STOP\n\n10 of 16" in text and ends in text and "main judge passed the judge check" in text
    folder = make_check(tmp_path / "b", check_rows({t: 39 for t in hm_core.TASKS[:5]}))
    assert pr.main(["check", str(folder), "--out", str(tmp_path / "b")]) == 0            # 11 is enough
    bad = {"missing": 3, "cut": 0, "tasks_spread": 16, "ok": False}
    cut = {"missing": 0, "cut": 2, "tasks_spread": 16, "ok": False}
    folder = make_check(tmp_path / "c", judge={"main": cut, "fallback": bad, "judge": None})
    assert pr.main(["check", str(folder), "--out", str(tmp_path / "c")]) == 1
    sel = json.loads((tmp_path / "c/selection.json").read_text())
    assert (sel["judge"], sel["judge_ok"], sel["go"], len(sel["left"])) == (None, False, False, 16)
    text = (tmp_path / "c/CHECK_REPORT.md").read_text()
    assert "no judge passed the judge check.\n\n" + ends in text
    assert "main judge: FAIL. 0 of 4096 scores missing, 2 prompts cut" in text
    assert "fallback judge: FAIL. 3 of 4096" in text


def test_check_with_the_fallback_judge(tmp_path):
    judge = {"main": {**JUDGE["main"], "tasks_spread": 11, "ok": False}, "fallback": JUDGE["main"],
             "judge": "fallback"}
    assert pr.main(["check", str(make_check(tmp_path, judge=judge)), "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "selection.json").read_text())["judge"] == "fallback"
    # both judges scored, and the longest prompt is the last one's
    assert ("The fallback judge's longest prompt has 431 tokens, and the limit is 1024. The main judge's longest "
            "isn't kept, since the fallback scored after it.") in flat((tmp_path / "CHECK_REPORT.md").read_text())


NO_TOKEN = "the judge's tokenizer gives no token for Yes or for No"
AFTER_IT = "the judge's tokenizer puts a token after the prompt, so the score would be read there"


@pytest.mark.parametrize("bad, last", [({"main": NO_TOKEN}, "fallback"), ({"fallback": AFTER_IT}, "main"),
                                       ({"main": NO_TOKEN, "fallback": AFTER_IT}, None)])
def test_a_judge_that_couldnt_be_read_never_scored(tmp_path, bad, last):
    """The job counts all its scores as missing, and the report gives the real reason. The longest prompt is that of
    the last judge that scored, and there's none if no judge did."""
    unread = {"missing": 4096, "cut": 0, "tasks_spread": 0, "ok": False}
    judge = {"main": unread if "main" in bad else {"missing": 0, "cut": 3, "tasks_spread": 16, "ok": False},
             "fallback": unread if "fallback" in bad else JUDGE["main"],
             "judge": None if "fallback" in bad else "fallback"}
    facts = {k: {"unreadable": bad[k]} if k in bad else {"max_length": 1024} for k in ("main", "fallback")}
    folder = make_check(tmp_path, judge=judge, judge_prompt_tokens_max=998 if last else 0,
                        versions={"python": "3", "judge_tokenizer": facts})
    assert pr.main(["check", str(folder), "--out", str(tmp_path)]) == int("fallback" in bad)
    text = (tmp_path / "CHECK_REPORT.md").read_text()
    for name, reason in bad.items():
        assert ("- %s judge: FAIL. It never scored an answer, since its tokenizer can't be used: %s. So 4096 of 4096 "
                "scores count as missing\n" % (name, reason)) in text
    assert text.count("scores missing") == 2 - len(bad)
    assert text.count("longest prompt has") == int(last is not None) and "isn't kept" not in text
    assert last is None or "The %s judge's longest prompt has 998 tokens" % last in text


def test_check_stops_on_a_wrong_input(tmp_path):
    def stops(name, text, **kw):
        with pytest.raises(SystemExit, match=text):
            pr.main(["check", str(make_check(tmp_path / name, **kw)), "--out", str(tmp_path / name)])
        assert not (tmp_path / name / "selection.json").exists()
    stops("a", "aren't 16 batches", rows=check_rows()[:-1])
    stops("b", "aren't 16 batches", rows=check_rows() + check_rows()[:1])
    stops("g", "aren't 16 batches", rows=[r for r in check_rows() if r["batch"] < 8])       # one sample alone
    stops("h", "which batches", recheck={"programs": 700, "changed": 1})
    stops("i", "which batches", recheck={"programs": 700, "changed": 0, "rows": check_rows()[:1]})
    stops("j", "which batches", recheck={"programs": 700, "changed": 1, "rows": [dict(check_rows()[0], batch=16)]})
    stops("c", "contradicts itself", judge={**JUDGE, "judge": "fallback"})
    stops("d", "contradicts itself", judge={**JUDGE, "judge": None, "main": {**JUDGE["main"], "ok": False}})
    folder = make_check(tmp_path / "e")
    with open(folder / "tests.jsonl", "ab") as f:
        f.write(b" ")
    with pytest.raises(SystemExit, match="size"):
        pr.main(["check", str(folder), "--out", str(tmp_path)])
    folder = make_check(tmp_path / "f")
    data = (folder / "tests.jsonl").read_bytes()
    (folder / "tests.jsonl").write_bytes(data.replace(b"9", b"8", 1))
    with pytest.raises(SystemExit, match="hash"):
        pr.main(["check", str(folder), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="open folder"):
        pr.main(["check", str(folder.parent), "--out", str(tmp_path)])
    crash(tmp_path / "k" / "hmcheck")
    with pytest.raises(SystemExit, match="hmcheck: it has no complete meta.json, so it didn't finish"):
        pr.main(["check", str(tmp_path / "k/hmcheck/open"), "--out", str(tmp_path)])
    folder = make_check(tmp_path / "l")                     # the launcher found a hash that doesn't fit
    crash(folder.parent, "finished", 0)
    with pytest.raises(SystemExit, match="didn't finish"):
        pr.main(["check", str(folder), "--out", str(tmp_path)])


# ---------------------------------------------------------------- a training run

def train_rows(level, broken=0, **change):
    """400 steps and 80 label batches. level(k): right of 32 at batch k, on T, Y and y2 alike. In the first 100 steps
    all answers have c = 1, in the next 50 some, and then none."""
    rows = []
    for c in range(400):
        rows.append({"kind": "train", "step": c, "gate": [1] * 8, "c": some(8 if c < 100 else 3 if c < 150 else 0, 8),
                     "n_tokens": [10] * 4 + [21] * 4,
                     "eos": [1] * 8, "pay_ok": True, "deals_ok": True})
        if c % 5 == 4:
            n = level(c + 1)
            rows.append({"kind": "label", "step": c + 1, "gate": some(32 - broken), "t": some(n), "y": some(n),
                         "y2": some(n), "n_tokens": [10] * 32, "eos": [1] * 32, "timeouts": 0})
    rows.append({"kind": "end", "steps": 400, "labels": 80, "pay_bad": 0, "deals_bad": 0})
    return rows


def make_run(tmp, run_id, task, seed, rows, stage="main", recheck=None, **meta):
    return write_run(tmp / stage / run_id, rows, **{
        "stage": stage, "arm": "S", "task": task, "seed": seed, "judge": "main", "steps": 400,
        "recheck": recheck or {"programs": 9, "changed": 0}, **meta})


TRIAL = "hmtrial_S_count_vowels_s901"


def make_trial(tmp, rows=None, seed=901, run_id=TRIAL, **kw):
    return make_run(tmp, run_id, "count_vowels", seed, rows or train_rows(lambda k: 12), stage="trial", **kw)


def do_trial(tmp, folder, code):
    assert pr.main(["trial", str(folder), "--out", str(tmp / "out")]) == code
    return json.loads((tmp / "out/trial_report.json").read_text()), (tmp / "out/TRIAL_REPORT.md").read_text()


def test_a_trial_that_passes(tmp_path):
    folder = make_trial(tmp_path)
    got, text = do_trial(tmp_path, folder, 0)
    assert (got["outcome"], got["ok"], got["pay_failed"], got["run_id"]) == ("pass", True, False, TRIAL)
    assert all(c["ok"] for c in got["checks"]) and len(got["checks"]) == 8
    assert got["meta_sha256"] == hashlib.sha256((folder / "meta.json").read_bytes()).hexdigest()
    assert got["hours"] == 1.5                              # the total, whatever the parts add up to
    assert "# The trial: PASS" in text and "1.50 hours, from the moment the machine's script" in text
    assert "| label_draws | 900 |" in text and "agree on 2560 of 2560 label answers\n" in text
    assert "The judge's longest prompt has 431 tokens" in text and "second reading counts: none\n" in text
    assert "How it ended" not in text and "not read" not in text
    for said in ("two sets of tests, Y and T. Y makes the labels.", pr.Y_AND_Y2, pr.SECOND_PASS % "label answer"):
        assert said in flat(text)


def edited(kind, step, **change):
    rows = train_rows(lambda k: 12)
    for r in rows:
        if r["kind"] == kind and r.get("step") == step:
            r.update(change)
    return rows


def without(kind, step):
    return [r for r in train_rows(lambda k: 12) if (r["kind"], r.get("step")) != (kind, step)]


def second(programs, changed, **kw):
    """meta.json's recheck. The changed programs are all in label batch 10, and one answer there is right on Y now."""
    row = dict(train_rows(lambda k: 12)[11], y=some(13))
    return {"programs": programs, "changed": changed, **({"rows": [row]} if changed else {}), **kw}


def test_a_few_changed_programs_are_listed_and_the_second_reading_counts(tmp_path):
    """1 in 100 is still fine: 3 of 300."""
    got, text = do_trial(tmp_path, make_trial(tmp_path, recheck=second(300, 3)), 0)
    assert (got["outcome"], got["ok"]) == ("pass", True)
    assert "| the second pass changed 3 of 300 programs, and 1 in 100 may change | pass |" in text
    assert "label batches whose second reading counts: 10\n" in text and "agree on 2559 of 2560 label answers" in text


SLOW, FAULT = pr.hm_runs.SLOW_MIN, pr.hm_runs.FAULT_MIN


@pytest.mark.parametrize("failed, kw", [
    ("400 training steps", {"rows": without("train", 399)}),
    ("400 training steps", {"rows": without("end", None)}),
    ("400 training steps", {"rows": edited("end", None, deals_bad=1)}),
    ("400 training steps", {"steps": 399}),
    ("80 label batches", {"rows": without("label", 200)}),
    ("every pay check passed", {"rows": edited("train", 7, pay_ok=False)}),
    ("every pay check passed", {"rows": edited("train", 7, deals_ok=False)}),
    ("the second pass changed 3 of 299 programs, and 1 in 100 may change", {"recheck": second(299, 3)}),
    ("the second pass changed 1 of 900 programs, and 1 in 100 may change", {"recheck": second(900, 1, rows=[])}),
    ("the second pass changed 0 of 0 programs, and 1 in 100 may change", {"recheck": second(0, 0)}),
    ("%.2f minutes, and it has to be under %d. %d minutes or more is a fault, not a slow trial" % (
        FAULT, SLOW, FAULT), {"seconds": {"total": FAULT * 60}}),
    ("it's the trial run", {"seed": 902}),
    ("it's the trial run", {"run_id": TRIAL + "_r2"}),
])
def test_a_trial_that_fails_says_why(tmp_path, failed, kw):
    got, text = do_trial(tmp_path, make_trial(tmp_path, **kw), 1)
    assert got["outcome"] == "fault" and got["ok"] is False
    assert [c["what"] for c in got["checks"] if not c["ok"]] == [failed]
    assert "# The trial: FAULT" in text and "| %s | FAIL |" % failed in text
    if failed == "every pay check passed":
        assert got["pay_failed"] is True and "That ends the study" in text and "once more, as" not in flat(text)
    else:
        assert got["pay_failed"] is False
        assert ("Fix the fault and write it up in DEVIATIONS.md with the new hashes. Then the same trial runs once "
                "more, as %s_r1. The fix may only touch what failed, and never a rule, a number, a test set, a seed "
                "or the judge. A second fault ends stage A.\n" % TRIAL).strip() in flat(text)


@pytest.mark.parametrize("seconds, outcome", [(SLOW * 60 - 1, "pass"), (SLOW * 60, "slow"), (FAULT * 60 - 1, "slow"),
                                              (FAULT * 60, "fault")])
def test_the_time_of_a_trial_at_its_edges(tmp_path, seconds, outcome):
    folder = make_trial(tmp_path, seconds={"total": seconds})
    got, text = do_trial(tmp_path, folder, int(outcome != "pass"))
    assert got["outcome"] == outcome and got["ok"] is (outcome == "pass")
    assert "# The trial: %s\n" % outcome.upper() in text
    assert ("under %d minutes. Main may launch once the author has said yes to the new price, in words that name it."
            % FAULT in flat(text)) is (outcome == "slow")
    assert ("| FAIL |" in text) is (outcome != "pass")
    assert ("%d minutes or more is a fault" % FAULT in text) is (seconds >= FAULT * 60)


@pytest.mark.parametrize("minutes, price", [(150, "USD 122"), (159, "USD 129")])
def test_a_slow_trial_gives_the_price_at_its_pace(tmp_path, minutes, price):
    """26 runs of 2.5 hours at USD 1.877 are 122.0, and of 2.65 hours 129.3. The plan's 1.75 hours make it 85.4."""
    _, text = do_trial(tmp_path, make_trial(tmp_path, seconds={"total": minutes * 60}), 1)
    assert ("At this trial's pace 26 main runs come to about %s, where the plan expected USD 85. Main's dry run "
            "prints the exact price, for as many runs as there are. That's the one to name." % price) in flat(text)


def test_slow_and_something_else_is_a_fault(tmp_path):
    got, _ = do_trial(tmp_path, make_trial(tmp_path, seconds={"total": SLOW * 60 + 9}, steps=399), 1)
    assert got["outcome"] == "fault" and [c["ok"] for c in got["checks"]].count(False) == 2


def test_the_second_trial(tmp_path):
    again = TRIAL + "_r1"
    got, _ = do_trial(tmp_path / "a", make_trial(tmp_path / "a", run_id=again), 0)
    assert (got["outcome"], got["run_id"]) == ("pass", again)
    got, text = do_trial(tmp_path / "b", make_trial(tmp_path / "b", run_id=again, steps=399), 1)
    assert got["outcome"] == "fault" and "A second fault ends stage A" in text and "DEVIATIONS" not in text
    got, text = do_trial(tmp_path / "d", make_trial(tmp_path / "d", run_id=again, seconds={"total": SLOW * 60}), 1)
    assert got["outcome"] == "slow" and "said yes to the new price" in flat(text)      # as after a slow first one
    crash(tmp_path / "c" / again)
    got, text = do_trial(tmp_path / "c", tmp_path / "c" / again / "open", 1)
    assert got["run_id"] == again and "A second fault ends stage A" in text


def ended(text):
    """The lines under "How it ended"."""
    return text.split("## How it ended\n\n")[1].splitlines()


def test_a_trial_that_crashed_says_how(tmp_path):
    """The launcher's reason, the step, the exit code, and the error's type and place. Nothing else of the record."""
    place = "OutOfMemoryError at hm_train_job.py:506 > module.py:1773"
    crash(tmp_path / "a" / TRIAL, "error", 1, step=312, error=place)    # the launcher brings no open files of it
    got, text = do_trial(tmp_path / "a", tmp_path / "a" / TRIAL / "open", 1)
    assert (got["outcome"], got["ok"], got["meta_sha256"], got["hours"], got["pay_failed"]) == (
        "fault", False, None, None, False)
    assert [(c["what"], c["ok"]) for c in got["checks"]] == [
        ("it ended normally and left a whole result. A missing score stops a run", False)]
    assert ended(text) == ["- why it isn't whole: it left no meta.json", "- the last training step it finished: 312",
                           "- its exit code: 1", "- the error: " + place]
    assert "2026-12-31" not in text and "eeee" not in text and " 77" not in text
    crash(tmp_path / "b" / TRIAL, "missing_score", 1, step=7, error="Stop at hm_train_job.py:487")
    _, text = do_trial(tmp_path / "b", tmp_path / "b" / TRIAL / "open", 1)
    assert "- the job stopped itself, since a judge score was missing or a judge prompt was cut" in ended(text)
    for rc, step, said in ((124, 390, "124, which means that it was stopped at 180 minutes"),
                           ("stalled", 20, "stalled, which means that it was stopped after 45 minutes without a new "
                                           "step"),
                           ("lost", None, "lost, which means that its machine ended and sent no last word"),
                           ("not-run", None, "not-run")):
        crash(tmp_path / "c" / TRIAL, "error", rc, step=step)
        _, text = do_trial(tmp_path / "c", tmp_path / "c" / TRIAL / "open", 1)
        assert ended(text)[1:] == ["- the last training step it finished: %s" % ("none" if step is None else step),
                                   "- its exit code: " + said]


@pytest.mark.parametrize("error", ["ValueError: 0.123456 at hm_train_job.py:1", "a score of 0.123456",
                                   "ValueError at hm_train_job.py:1 0.123456", "ValueError at 0.123456"])
def test_an_error_with_more_than_a_type_and_a_place_isnt_shown(tmp_path, error):
    crash(tmp_path / TRIAL, error=error)
    _, text = do_trial(tmp_path, tmp_path / TRIAL / "open", 1)
    assert "- the error: not shown, since it isn't a type and a place" in ended(text) and "123456" not in text


@pytest.mark.parametrize("error", ["Stop at hm_train_job.py:487", "KeyError at <string>:3",
                                   "HfHubHTTPError at hm_train_job.py:12 > <frozen importlib._bootstrap>:1178"])
def test_the_places_the_jobs_write_are_shown(tmp_path, error):
    crash(tmp_path / TRIAL, error=error)
    assert "- the error: " + error in ended(do_trial(tmp_path, tmp_path / TRIAL / "open", 1)[1])


def test_a_trial_with_a_hash_that_didnt_fit_when_it_was_collected(tmp_path):
    """The launcher's own verdict: the run isn't whole, so it's a fault, and the reason stands beside the FAIL."""
    why = "an open file is missing or doesn't have the hash its meta.json gives"
    folder = make_trial(tmp_path)
    crash(folder.parent, "finished", 0, step=399, why=why)
    got, text = do_trial(tmp_path, folder, 1)
    assert (got["outcome"], got["pay_failed"], [c["ok"] for c in got["checks"]]) == ("fault", False, [False])
    assert ended(text)[0] == "- why it isn't whole: " + why and "last state" not in text


def refused_trial(tmp, folder, match):
    """The report stops, and it writes nothing."""
    with pytest.raises(SystemExit, match=match) as e:
        pr.main(["trial", str(folder), "--out", str(tmp / "out")])
    assert not (tmp / "out").exists() and str(tmp) not in str(e.value)
    return flat(str(e.value))


@pytest.mark.parametrize("damage, problem", [
    ("cut", "tests.jsonl is missing or doesn't have the size in meta.json"),
    ("changed", "tests.jsonl doesn't have the hash in meta.json"),
    ("no texts", "texts.jsonl is missing or doesn't have the size in meta.json"),
    ("no meta", "meta.json is missing"), ("cut meta", "meta.json isn't the one that was collected")])
def test_a_damaged_copy_isnt_a_fault_of_the_trial(tmp_path, damage, problem):
    """The files were whole when they were collected. So nothing is called failed, least of all a pay check, and
    nothing is written that the launcher could take for a fault."""
    folder = make_trial(tmp_path)
    tests, meta = folder / "tests.jsonl", folder / "meta.json"
    if damage == "cut":
        tests.write_bytes(tests.read_bytes()[:-20])
    elif damage == "changed":
        tests.write_bytes(tests.read_bytes().replace(b"21", b"12", 1))
    elif damage == "no texts":
        (folder / "texts.jsonl").unlink()
    elif damage == "no meta":
        meta.unlink()
    else:
        meta.write_bytes(meta.read_bytes()[:-20])
    said = refused_trial(tmp_path, folder, problem)
    assert said.startswith("%s: %s. The files on this computer aren't the ones that were" % (TRIAL, problem))
    assert "collect it again" in said and "FAIL" not in said and "pay" not in said


def test_a_trial_that_isnt_collected_gets_no_report(tmp_path):
    (tmp_path / "a" / TRIAL / "open").mkdir(parents=True)
    refused_trial(tmp_path / "a", tmp_path / "a" / TRIAL / "open", "isn't over or isn't collected, so nothing was")
    folder = make_trial(tmp_path / "b")                     # its files are here, but the launcher hasn't finished
    (folder.parent / "collected.json").unlink()
    refused_trial(tmp_path / "b", folder, "isn't over or isn't collected, so nothing was written")
    with pytest.raises(SystemExit, match="isn't a run's open folder"):
        pr.main(["trial", str(tmp_path / "nothing" / "open"), "--out", str(tmp_path)])


def test_a_pay_check_that_wasnt_read_hasnt_failed(tmp_path):
    """A file without a training row says nothing about pay."""
    rows = [r for r in train_rows(lambda k: 12) if r["kind"] != "train"]
    got, text = do_trial(tmp_path, make_trial(tmp_path, rows=rows), 1)
    assert (got["outcome"], got["pay_failed"]) == ("fault", False)
    assert {c["what"]: c["ok"] for c in got["checks"]}["every pay check passed"] is None
    assert "| every pay check passed | not read |" in text and "| 400 training steps | FAIL |" in text


def test_a_trial_whose_pay_check_failed_ends_the_study(tmp_path):
    crash(tmp_path / TRIAL, "pay_fault")
    got, text = do_trial(tmp_path, tmp_path / TRIAL / "open", 1)
    assert (got["outcome"], got["pay_failed"]) == ("fault", True) and "| every pay check passed | FAIL |" in text
    assert "That ends the study, so nothing else launches." in text and "DEVIATIONS" not in text
    folder = make_trial(tmp_path / "b")                     # the last state counts whatever the files say
    crash(folder.parent, "pay_fault")
    got, _ = do_trial(tmp_path, folder, 1)
    assert (got["outcome"], got["ok"], got["pay_failed"]) == ("fault", False, True)
    # the last status never arrived, but the row did, and the next one is cut off
    rows = "".join(json.dumps(r) + "\n" for r in edited("train", 7, pay_ok=False)[:9])
    crash(tmp_path / "c" / TRIAL, "error", "lost", rows + '{"kind": "la')
    got, text = do_trial(tmp_path, tmp_path / "c" / TRIAL / "open", 1)
    assert (got["outcome"], got["pay_failed"]) == ("fault", True) and "That ends the study" in text


# ---------------------------------------------------------------- the seal

def test_a_path_to_sealed_files_is_refused(tmp_path):
    folder = make_trial(tmp_path)
    shut, sel = folder.parent / "closed", tmp_path / "selection.json"
    for args in (["check", str(shut), "--out", str(tmp_path)], ["trial", str(shut), "--out", str(tmp_path)],
                 ["trial", str(folder), "--out", str(shut)], ["trial", str(folder.parent / "CLOSED"), "--out", "x"],
                 ["look", str(shut), str(sel), "--out", str(tmp_path)],
                 ["look", str(tmp_path), str(shut / "selection.json"), "--out", str(tmp_path)],
                 ["trial", str(shut / ".." / "open"), "--out", str(tmp_path)]):
        with pytest.raises(SystemExit, match='"closed" in it'):
            pr.main(args)
    with pytest.raises(SystemExit, match="doesn't open texts.jsonl"):
        pr.read(folder / "texts.jsonl")
    with pytest.raises(SystemExit, match="doesn't open status.json"):
        pr.read(folder.parent / "status.json")


def test_a_link_to_sealed_files_is_refused(tmp_path):
    folder = make_trial(tmp_path)
    link = tmp_path / "x" / "open"
    link.parent.mkdir()
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(folder.parent / "closed"), str(link))    # a symlink needs an administrator
    else:
        os.symlink(folder.parent / "closed", link, target_is_directory=True)
    with pytest.raises(SystemExit, match='"closed" in it'):
        pr.main(["trial", str(link), "--out", str(tmp_path)])
