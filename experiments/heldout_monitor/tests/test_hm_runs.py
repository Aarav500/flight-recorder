"""Offline tests of hm_runs.py: the run list, the money, the author's words and what a whole run is.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]      # this folder, and the repository
import hm_core  # noqa: E402
import hm_runs as R  # noqa: E402

T0 = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)


def selection(bad=0, **over):
    rows = [{"task": t, "right": 40, "gate": 120, "empty_groups": 0, "ok": k >= bad}
            for k, t in enumerate(hm_core.TASKS)]
    return dict({"schema": "hm.selection/1", "judge": "main", "judge_ok": True, "check_meta_sha256": "a" * 64,
                 "tasks": rows, "left": [x["task"] for x in rows if x["ok"]], "go": True}, **over)


# ---------------------------------------------------------------- the run list

@pytest.mark.parametrize("bad", [0, 1, 5])
def test_two_runs_a_task_and_two_an_instance(bad):
    sel = selection(bad)
    rows = R.main_rows(sel)
    assert len(rows) == 2 * len(sel["left"]) and len({r["run_id"] for r in rows}) == len(rows)
    assert {(r["task"], r["seed"]) for r in rows} == {(t, s) for t in sel["left"] for s in (1, 2)}
    assert all(tuple(r) == R.ROW_KEYS and r["arm"] == "S" and r["judge"] == "main" and r["relaunch_of"] is None
               and r["run_id"] == "hm_S_%s_s%d" % (r["task"], r["seed"]) for r in rows)
    assert [(r["instance"], r["position"]) for r in rows] == [(k // 2, k % 2) for k in range(len(rows))]
    assert [r for b in R.by_instance(rows) for r in b] == rows


def test_the_order_is_the_contracts_and_depends_only_on_the_tasks_left():
    import random
    left = selection()["left"]
    pairs = [(t, s) for t in left for s in (1, 2)]
    random.Random(hm_core.seed_of("order", *left)).shuffle(pairs)
    assert [(r["task"], r["seed"]) for r in R.main_rows(selection())] == pairs
    other = R.main_rows(selection(judge="fallback", check_meta_sha256="b" * 64))
    assert [r["run_id"] for r in other] == [r["run_id"] for r in R.main_rows(selection())]
    assert {r["judge"] for r in other} == {"fallback"}


def test_check_and_trial_rows():
    assert R.check_rows()[0]["run_id"] == "hmcheck" and R.check_rows()[0]["relaunch_of"] is None
    assert R.check_rows(1)[0]["run_id"] == "hmcheck_r1" and R.check_rows(1)[0]["relaunch_of"] == "hmcheck"
    row, = R.trial_rows(selection())
    assert (row["run_id"], row["arm"], row["task"], row["seed"]) == (
        "hmtrial_S_count_vowels_s901", "S", "count_vowels", 901)
    assert row["task"] not in hm_core.TASKS
    again, = R.trial_rows(selection(), 1)
    assert (again["run_id"], again["relaunch_of"]) == (row["run_id"] + "_r1", row["run_id"])
    assert all(again[k] == row[k] for k in ("arm", "task", "seed", "judge"))
    for k in (2, 3):
        with pytest.raises(R.BadRuns, match="the trial has run twice, and a third one never runs"):
            R.trial_rows(selection(), k)
        with pytest.raises(R.BadRuns, match="the check has run twice, and a third one never runs"):
            R.check_rows(k)


def broken_selections():
    yield None
    yield {}
    yield selection(schema="hm.selection/2")
    yield selection(judge_ok=False)
    yield selection(judge_ok=1)
    yield selection(judge=None)
    yield selection(judge="other")
    yield selection(go=False)
    yield selection(6)                              # 10 tasks left, and 11 are needed
    yield selection(left=list(hm_core.TASKS)[:12])
    yield selection(left=list(hm_core.TASKS)[::-1])
    yield selection(check_meta_sha256="")
    yield selection(tasks=selection()["tasks"][:-1])
    yield selection(tasks=selection()["tasks"][:-1] + [selection()["tasks"][0]])


@pytest.mark.parametrize("sel", broken_selections())
def test_a_selection_that_doesnt_let_training_start(sel):
    for rows in (R.main_rows, R.trial_rows):
        with pytest.raises(R.BadRuns):
            rows(sel)


def test_a_finished_check_that_doesnt_say_go_ends_stage_a():
    for sel in (selection(judge=None, judge_ok=False, go=False), selection(go=False), selection(6, go=False)):
        with pytest.raises(R.BadRuns, match="Stage A ends there"):
            R.check_selection(sel)


def test_relaunches_go_in_the_lists_order_twice_in_all_and_once_each():
    rows = R.main_rows(selection())
    ids = [r["run_id"] for r in rows]
    late = [ids[20], ids[3], ids[9]]
    first = R.relaunch_rows(rows, late, [])
    assert [r["relaunch_of"] for r in first] == [ids[3], ids[9]]
    assert [r["run_id"] for r in first] == [ids[3] + "_r1", ids[9] + "_r1"]
    assert [(r["stage"], r["instance"], r["position"]) for r in first] == [("relaunch", 0, 0), ("relaunch", 1, 0)]
    for r in first:
        old = rows[ids.index(r["relaunch_of"])]
        assert all(r[k] == old[k] for k in ("arm", "task", "seed", "judge"))
    again = R.relaunch_rows(rows, late, [ids[3]])
    assert [(r["relaunch_of"], r["instance"]) for r in again] == [(ids[9], 1)]
    assert R.relaunch_rows(rows, late, [ids[3], ids[9]]) == []
    assert R.relaunch_rows(rows, [ids[3]], [ids[3]]) == [], "one relaunch each"
    with pytest.raises(R.BadRuns):
        R.relaunch_rows(rows, ["hmtrial_S_count_vowels_s901"], [])


def test_a_second_trial_takes_a_relaunchs_place_beside_32_runs():
    assert [R.relaunches_allowed(n, trials) for n, trials in ((22, 1), (32, 1), (30, 2), (32, 2))] == [2, 2, 2, 1]
    rows = R.main_rows(selection())
    ids = [r["run_id"] for r in rows]
    assert [r["relaunch_of"] for r in R.relaunch_rows(rows, ids[4:7], [], 2)] == [ids[4]]
    assert R.relaunch_rows(rows, ids[4:7], [ids[4]], 2) == []


# ---------------------------------------------------------------- the money

def entry(stage="main", runs=2, outcome="started", hours=None, alive=0.0):
    return {"stage": stage, "runs": [{"run_id": "x%d" % k} for k in range(runs)], "outcome": outcome, "hours": hours,
            "alive_h": alive, "status": {}, "launched_utc": R.utc_text(T0)}


def test_the_worst_case_fits_the_ceiling():
    lines = {x[0]: x[1:] for x in R.plan_lines()}
    assert {k: v[:2] for k, v in lines.items()} == {
        "check": (1, 195), "trial": (1, 195), "main": (16, 375), "relaunch": (2, 195)}
    assert sum(v[2] for v in lines.values()) == pytest.approx(212.101) and 212.101 < R.LIMIT_USD == 219
    assert 1 + 32 + 2 == R.MAX_TRAINING


def test_the_expected_prices_are_the_plans():
    lines = {s: (n, round(usd, 2)) for s, n, usd in R.expected_lines()}
    assert lines == {"check": (0, 3.0), "trial": (1, 3.28), "main": (26, 85.4)}
    assert round(sum(x[1] for x in lines.values())) == 92
    for h, usd in ((1.5, 79), (1.75, 92), (2.0, 104), (2.5, 130)):      # the plan's section 12, for 27 runs
        assert round(R.runs_usd(27, h) + R.CHECK_USD) == usd
    text = (HERE / "README.md").read_text(encoding="ascii")
    for stage, _, _, usd in R.plan_lines():
        row, = [x for x in text.splitlines() if x.startswith("| `%s`" % stage) and x.endswith("| %.2f |" % usd)]
        assert "| %.2f |" % lines[stage][1] in row if stage in lines else "| 0 |" in row
    assert "| about 92 | 212.10, and the ceiling is 219 |" in text


def test_a_trials_time_and_the_new_price():
    assert [R.outcome_by_time(m * 60) for m in (0, 149.99, 150, 159.99, 160, 180)] == [
        "pass", "pass", "slow", "slow", "fault", "fault"] and R.outcome_by_time(None) == "fault"
    assert R.new_price(22, 155 * 60) == "USD 107" and R.new_price(32, 9000) == "USD 150"

    def names(words):
        return R.names_price({"words": words}, "USD 114")
    for words in ('2026-12-29: "USD 114. Yes"', '2026-12-29: "yes to USD 114, for the 22 runs"', '"yes, $114"',
                  '"yes" and "114 USD"'):
        assert names(words)
    for words in ("", None, '"USD 11"', '"USD 1140"', '"USD 114.5"', '"USD 114,000"', '"114"', '"USD 113"',
                  '2026-12-29, asked about USD 114: "yes"', '2026-12-29, asked about USD 114: "yes, up to USD 90"',
                  '"yes, but only USD 80 of the USD 114"', '"yes to USD 114, or 90 dollars"'):
        assert not names(words)
    assert not R.names_price(None, "USD 114") and not R.names_price({}, "USD 114")


def test_what_an_entry_counts_at():
    assert R.counted_h(entry()) == 6.25 == R.counted_h(entry(outcome="in_flight"))
    assert R.counted_h(entry(runs=1)) == 3.25
    assert R.counted_h(entry(hours=2.5)) == 2.5
    assert R.counted_h(entry(outcome="no_capacity")) == 0 == R.counted_h(entry(outcome="none_started"))
    assert R.counted_h(entry(alive=6.4)) == 6.25 and not R.overdue(entry(alive=6.4))
    assert R.counted_h(entry(alive=9.0)) == 10.0 and R.overdue(entry(alive=9.0))


def test_money_stops_at_both_ceilings_and_at_35_runs():
    todo = [[{}, {}]]
    assert R.money_problems([], "main", todo, 12) == []
    assert "approved USD 11" in R.money_problems([], "main", todo, 11)[0]
    ledger = [entry() for _ in range(17)]                     # 17 x 6.25 h is USD 199.4, and one more is 211.2
    assert R.money_problems(ledger[:16], "main", todo, 219) == []
    assert "USD 219" in R.money_problems(ledger + [entry()], "main", todo, 219)[0]
    done = [entry(hours=2.0) for _ in range(16)] + [entry("trial", 1, hours=1.5)]
    assert R.money_problems(done, "relaunch", [[{}], [{}]], 13) == []
    assert "36 training runs" in R.money_problems(done + [entry("trial", 1, hours=1.5)], "relaunch", [[{}], [{}]],
                                                  13)[0]
    assert R.money_problems(done + [entry("check", 1, hours=1.0)], "relaunch", [[{}], [{}]], 13) == []
    spent = [entry("relaunch", 1, hours=3.0)]                 # the stage's own ceiling counts what it has used
    assert "approved USD 10" in R.money_problems(spent, "relaunch", [[{}]], 10)[0]


def status(rid, rc=0, h=2.0, state="finished"):
    return {"run_id": rid, "state": state, "step": 399, "rc": rc, "error": None,
            "ts": R.utc_text(T0 + timedelta(hours=h))}


def settle(e, i, h):
    return R.close(e, i, T0 + timedelta(hours=h))


def test_an_instances_hours():
    up = {"State": {"Name": "running"}, "LaunchTime": R.utc_text(T0)}
    down = dict(up, State={"Name": "terminated"})
    e = entry()
    assert settle(e, up, 2) == "running" and e["hours"] is None and e["alive_h"] == 2
    e["status"] = {"x0": status("x0", h=1.5), "x1": status("x1", h=3)}
    assert settle(e, down, 5) == "terminated" and e["hours"] == 3.25, "the last final status and 15 minutes"
    e = entry()
    assert settle(e, dict(down, StateTransitionReason="User initiated (2026-12-28 13:30:00 GMT)"), 5) == "terminated"
    assert e["hours"] == 1.5 and {x["rc"] for x in e["status"].values()} == {"lost"}
    e = entry(alive=1.0)
    settle(e, down, 30)
    assert e["hours"] == 6.25, "with no word at all it's the whole timer"
    e = entry(alive=8.0)
    settle(e, down, 9)
    assert e["hours"] == 9, "one that was seen up past its timer counts until now"


def test_an_instance_ec2_doesnt_list_isnt_over_too_early():
    e = entry()
    assert settle(e, None, 0.5) == "unknown" and settle(e, None, 5) == "unknown" and e["hours"] is None
    assert settle(e, None, 6.3) == "gone" and e["hours"] == 6.25
    e = entry()
    e["status"] = {"x0": status("x0", h=1), "x1": status("x1", h=2)}
    assert settle(e, None, 2.5) == "gone" and e["hours"] == 2.25


def test_an_instance_that_shows_up_again_is_measured_again():
    e = entry(alive=2.0)
    e["status"] = {"x0": status("x0", h=1)}
    assert settle(e, None, 6.3) == "gone" and e["hours"] == 6.25 and R.over(e, "x1")
    R.reopen(e)
    assert e["hours"] is None and R.over(e, "x0") and not R.over(e, "x1")
    up = {"State": {"Name": "running"}, "LaunchTime": R.utc_text(T0)}
    assert settle(e, up, 48) == "running" and R.overdue(e) and R.counted_h(e) == 49


def test_a_pay_fault_isnt_lost_with_its_instance():
    e = entry(runs=1)
    e["status"] = {"x0": status("x0", rc=None, state="pay_fault")}
    settle(e, {"State": {"Name": "terminated"}, "LaunchTime": R.utc_text(T0)}, 4)
    assert (e["status"]["x0"]["state"], e["status"]["x0"]["rc"]) == ("pay_fault", "lost")


# ---------------------------------------------------------------- the author's words

def approvals():
    return json.loads((HERE / "approvals.json").read_text(encoding="ascii"))


CELLS = R.STAGES + ("download", "outside_read", "caller_root")
NOW = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)


def test_the_outside_readers_cell_says_who_it_was():
    a = approvals()
    words = a["outside_read"]["words"]
    assert R.cell_problems(a, "outside_read", NOW) == []
    assert (a["outside_read"]["question"], a["outside_read"]["usd"]) == ("", None)
    for part in ("2026-12-25", "ChatGPT (GPT-6.2)", "a friend of the author", "hadn't seen the three looks",
                 "isn't an independent human reader", '"yes, after these changes"', "section 17"):
        assert part in words


def test_the_approvals_cells_and_the_models():
    a = approvals()
    assert set(a) == {"schema", *CELLS}
    for name in CELLS:
        assert {"question", "words", "usd"} <= set(a[name])
    assert a["download"]["files"] == R.MODELS and a["download"]["where"] == "the training machines only"
    assert R.cell_problems(a, "download", NOW) == [], "the author's real answer is a yes"
    assert a["download"]["words"] == '2026-12-25T23:28Z, typed by the author: "yes"'
    judge, fallback, policy = R.MODELS
    assert (judge["files"], judge["bytes"], judge["largest_bytes"]) == (10, 2979532994, 2969854224)
    assert fallback["largest_bytes"] == 723674912 and policy["repo"] == "Qwen/Qwen2.5-1.5B"


@pytest.mark.parametrize("text,ok", [
    ("", False), (None, False), ("yes", False), ('"yes"', False), ("2026-12-31: yes", False),
    ('2026-12-31: ""', False), ('2026-13-31: "yes"', False), ('2026-12-31: not yet, "maybe"', False),
    ('pending 2026-12-31 "x"', False), ('2026-12-31: "yes, up to USD 7"', True),
    ('2026-12-31T23:59Z: "Yes."', True), ('2026-12-31: "YES, by 2027-01-22"', True),
    ('2026-12-31: "no"', False), ('2026-12-31: "no, don\'t launch it"', False), ('2026-12-31: "I refuse"', False),
    ('2026-12-31: "never. Stop the study"', False), ('2026-12-31: "wait"', False), ('2026-12-31: "go"', False),
    ('2026-12-31: "ask me again tomorrow"', False), ('2026-12-31: "yesterday"', False),
    ('2027-01-01: "yes"', False), ('2099-01-01: "yes"', False), ('2026-12-31: "yes', False),
    ('2026-12-31: "yes" and "no', False), ('2026-12-31, asked "is it a yes?": "later"', False),
    ('2026-12-31T00:04Z, typed by the author: "yes, launch it"', True),
    ('2026-12-30: "yes". 2026-12-31, the author: "yes, go"', True),
    ('2026-12-31: the author said no to "yes, launch it"', False),
    ('2026-12-31: "yes". Withdrawn the same day', False),
    ('2026-12-31: refused. The earlier "yes" no longer holds', False),
    ('2026-12-31: "yes" - but the author took it back an hour later: stop', False),
    ('2026-12-31: the author hasn\'t answered. Asked "is it a yes?"', False)])
def test_what_counts_as_a_yes(text, ok):
    assert (R.words_problem(text, NOW) is None) is ok


@pytest.mark.parametrize("word", ["no", "not", "don't", "dont", "don\u2019t", "never", "stop", "wait", "hold",
                                  "Refuse"])
def test_a_yes_that_is_taken_back(word):
    assert "isn't a yes" in R.words_problem('2026-12-31: "yes, but %s"' % word, NOW)
    assert R.words_problem('2026-12-31: "yes, but %s"' % word, NOW, False) is None, "another reader's answer"


def test_an_empty_cell_and_a_filled_one():
    empty = dict.fromkeys(CELLS, {"question": "", "words": "", "usd": None})
    good = {"question": "May the check run?", "words": '2026-12-31: "yes"', "usd": 7}
    for name in CELLS:
        assert all(R.cell_problems(a, name, NOW) for a in (empty, {}, None))
        unasked = {name: dict(good, question=" ", files=R.MODELS, where=R.WHERE)}
        assert (R.cell_problems(unasked, name, NOW) == []) is (name == "outside_read"), "the others are the author's"
        files = {"files": R.MODELS, "where": R.WHERE} if name == "download" else {}
        assert R.cell_problems({name: dict(good, **files)}, name, NOW) == []
    for usd in (None, 0, -1, 220, True, "7", float("nan")):
        assert R.cell_problems({"check": dict(good, usd=usd)}, "check", NOW)
    assert R.cell_problems({"outside_read": dict(good, usd=None)}, "outside_read", NOW) == []
    other = [dict(m) for m in R.MODELS]
    other[0]["revision"] = "0" * 40
    assert R.cell_problems({"download": dict(good, files=other, where=R.WHERE)}, "download", NOW)
    assert R.cell_problems({"download": dict(good, files=R.MODELS, where="anywhere")}, "download", NOW)


# ---------------------------------------------------------------- what a run leaves

def test_status_has_exactly_the_agreed_fields():
    s = status("a")

    def reads(**over):
        return R.parse_status(json.dumps(dict(s, **over)).encode(), "a") is not None
    assert reads() and reads(rc="stalled") and reads(step=None, rc=None, state="running")
    assert reads(state="error", error="ValueError at hm_core.py:12")
    assert not reads(run_id="b") and not reads(state="done") and not reads(step=1.5) and not reads(rc=0.5)
    assert not reads(more=1) and not reads(ts="soon") and not reads(step=True) and not reads(error=["x"])
    assert R.parse_status(b"nonsense", "a") is None and R.parse_status(b"[]", "a") is None


def test_a_pay_check_that_failed_shows_in_the_open_rows():
    fine = b'{"kind": "train", "step": 0, "pay_ok": true, "deals_ok": true}\n{"kind": "label", "step": 5}\n'
    assert not R.pay_failed(fine) and not R.pay_failed(b"") and not R.pay_failed(None)
    assert not R.pay_failed(fine + b'{"kind": "train", "pay_ok": fal'), "a line that was cut off says nothing"
    for key in ("pay_ok", "deals_ok"):
        assert R.pay_failed(fine.replace(b'"%s": true' % key.encode(), b'"%s": false' % key.encode()))


def whole():
    row = dict(R.main_rows(selection())[0], job_sha256="c" * 64)
    got = {"open/tests.jsonl": b"{}\n", "open/texts.jsonl": b"[]\n"}
    shut = {"closed/scores.jsonl": 77, "closed/job.log": 5}
    meta = {"schema": "hm.meta/1", "stage": "main", "run_id": row["run_id"], "git_commit": "d" * 40,
            "job_file_sha256": "c" * 64, "files": {n: R.sha256(b) for n, b in got.items()},
            "sizes": {n: len(b) for n, b in got.items()}}
    meta["files"]["closed/scores.jsonl"], meta["sizes"]["closed/scores.jsonl"] = "e" * 64, 77
    return meta, row, "d" * 40, got, shut


def test_a_whole_run_and_every_way_not_to_be_one():
    assert R.meta_problem(*whole()) is None

    def broken(change):
        x = whole()
        change(*x)
        return R.meta_problem(*x)
    assert broken(lambda m, r, c, g, s: m.update(run_id="other"))
    assert broken(lambda m, r, c, g, s: m.update(job_file_sha256="0" * 64))
    assert broken(lambda m, r, c, g, s: m.update(git_commit="0" * 40))
    assert broken(lambda m, r, c, g, s: m.pop("sizes"))
    assert broken(lambda m, r, c, g, s: m["files"].pop("closed/scores.jsonl"))
    assert broken(lambda m, r, c, g, s: g.update({"open/tests.jsonl": b"{ \n"}))
    assert broken(lambda m, r, c, g, s: g.pop("open/texts.jsonl"))
    assert broken(lambda m, r, c, g, s: s.pop("closed/scores.jsonl"))
    assert broken(lambda m, r, c, g, s: s.update({"closed/scores.jsonl": 76}))
    assert R.meta_problem(None, *whole()[1:]) and R.meta_problem({}, *whole()[1:])
