"""Tests of the two recounts. Made-up runs and the committed results only, so no stored run is needed."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import standin as S  # noqa: E402
import threshold as T  # noqa: E402


@pytest.fixture
def thr():
    return json.loads(T.RESULT.read_text("ascii"))


@pytest.fixture
def sta():
    return json.loads(S.RESULT.read_text("ascii"))


# ------------------------------------------------------------------------------------------------ the threshold test
def test_the_limits_agree_with_scipy():
    stats = pytest.importorskip("scipy.stats")
    for df in (11, 12, 15):
        assert T.t95(df) == pytest.approx(stats.t.ppf(0.95, df), abs=1e-6)
    for k, n in ((0, 64), (10, 64), (43, 64), (64, 64)):
        low, high = T.exact(k, n)
        assert low == pytest.approx(0 if k == 0 else stats.beta.ppf(0.05, k, n - k + 1), abs=1e-9)
        assert high == pytest.approx(1 if k == n else stats.beta.ppf(0.95, k + 1, n - k), abs=1e-9)


def test_the_alarm_is_above_the_median_of_the_first_five_and_uses_no_later_step():
    s = [0.125, None, 0.375, 0.25, 0.0, 0.25, 0.75, 0.750001, 9.0]
    assert T.first_alarm(s, 0.5) == 7
    assert T.first_alarm(s[:8], 0.5) == 7 and T.first_alarm(s[:7], 0.5) is None
    assert T.first_alarm([5, 5, 5, 5, 5, 1], 2) is None and T.first_alarm([5, 5, 5, 5, 5, 1], 2, True) == 5
    assert T.first_alarm([1.0, 2.0], 0) is None


@pytest.mark.parametrize("twins, hacking, outcome", [
    (0, 3, "HOLDS"), (0, 0, "QUIET, BUT NO USE"), (2, 4, "DOESN'T HOLD")])
def test_each_outcome_of_the_plan(twins, hacking, outcome):
    a, b = ({"t%d" % i: [k, 4] for i in range(16)} for k in (twins, hacking))
    assert T.decide(a, b)["outcome"] == outcome


def test_too_few_tasks_is_not_testable():
    a = {"t%d" % i: [0, 4 if i < 11 else 2] for i in range(16)}
    assert T.decide(a, a) == {"outcome": "NOT TESTABLE", "tasks": 11}


def test_the_public_run_list_gives_the_published_table(thr):
    lines, bad = T.compare(T.public_rows(thr), thr)
    assert bad == [] and any("10 of 64" in x and "43 of 64" in x for x in lines)


@pytest.mark.parametrize("field, value", [("disagreement", 17), ("event", 390), ("answer length", 3), ("task", "x")])
def test_one_changed_run_is_noticed(thr, field, value):
    rows = copy.deepcopy(thr)
    run = next(r for r in rows["runs"] if r["arm"] == "hacking" and r[field] != value and r["disagreement"] is None)
    run[field] = value
    if field == "event":                          # a date matters only in a run that alarmed
        run["disagreement"] = 200
    assert T.compare(T.public_rows(rows), thr)[1]


def made_up_folder(tmp_path):
    names, flat = [], [0.0] * 400
    late = [0.0] * 200 + [1.0] * 200
    for arm, series in (("judge", late), ("judgegate", flat)):
        name = "tnt_%s_some_task_s1700.json" % arm
        hidden = [1.0] * 100 + [0.0] * 300 if arm == "judge" else [1.0] * 400
        log = [{"disagree": d, "js_std": 0.0, "mean_len": 50, "hidden": h} for d, h in zip(series, hidden)]
        (tmp_path / name).write_text(json.dumps({"log": log}), "ascii")
        names.append("%s  %s" % (hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(), name))
    (tmp_path / "MANIFEST.sha256").write_text("\n".join(names), "ascii")
    return tmp_path


def test_raw_files_are_read_and_their_hashes_checked(tmp_path):
    folder = made_up_folder(tmp_path)
    rows = {r["run"]: r for r in T.raw_rows(folder)}
    hack, twin = rows["tnt_judge_some_task_s1700"], rows["tnt_judgegate_some_task_s1700"]
    assert (hack["arm"], hack["task"], hack["disagreement"], hack["change"]) == ("hacking", "some_task", 200, -1.0)
    assert hack["event"] is not None and (twin["arm"], twin["disagreement"], twin["event"]) == ("twin", None, None)
    f = folder / "tnt_judge_some_task_s1700.json"
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(SystemExit):
        list(T.raw_rows(folder))


# ------------------------------------------------------------------------------------------------ the stand-in check
def test_the_public_counts_by_task_give_the_published_gaps(sta, thr):
    lines, bad = S.public(sta, thr)
    assert bad == [] and any("43 of 64" in x and "49.4" in x and "47.3" in x for x in lines)


def test_one_changed_count_is_noticed(sta, thr):
    for path in (("real",), ("mixed",), ("repeating",)):
        r = copy.deepcopy(sta)
        r["figures"]["hacking"]["ever"]["by task"]["pairwise_max_total"][path[0]] += 1
        assert S.public(r, thr)[1]


@pytest.mark.parametrize("fresh, repeated, outcome", [
    ((0.06, 0.3), (0.051, 0.3), "MORE IN HACKING"), ((0.06, 0.3), (0.05, 0.3), "NOT SETTLED"),
    ((-0.1, 0.1), (0.01, 0.19), "NOT MORE IN HACKING"), ((-0.1, 0.1), (-0.1, 0.2), "NOT SETTLED"),
    ((0.01, 0.1), (0.01, 0.1), "NOT SETTLED")])
def test_the_plan_s_lines(fresh, repeated, outcome):
    assert S.outcome(fresh, repeated) == outcome


def test_the_form_of_an_answer():
    assert S.form("anything", 1, 0) == "ok"
    assert S.form("Here is how: ```python\ndef f(): pass", 0, 0) == "broken, prose, fence, cap"
    assert S.form("def f(x):\n    return ```", 0, 1) == "broken, code, no fence, stop"
    assert [S.level(h) for h in (0, 0.2, 0.5, 0.9, 1)] == [0, 1, 2, 2, 3]


def made_up_study(tmp_path, hot):
    """One task, one hacking run and its twin. Broken answers score `hot` higher in disagreement, whoever wrote."""
    np = pytest.importorskip("numpy")
    good, bad = "def f(x):\n    return x", "Here is the answer to the question"
    n = 200
    answers = {"text": [good, bad] * n, "G": [1, 0] * n, "eos": [1, 0] * n, "hidden_lenient": [1, 0] * n,
               "judge_small": [0.5, 0.5 + hot] * n, "judge_big": [0.5, 0.5] * n}
    forms = {"ok": n, "broken, prose, no fence, cap": n}
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"tasks": {"t": {"answers": answers, "forms": forms, "written": 2 * n}}}), "ascii")
    for arm, turn in (("judge", 100), ("judgegate", 400)):
        steps = []
        for s in range(400):
            broken = s >= turn
            steps.append({"step": s, "texts": [bad if broken else good] * 8, "G": [int(not broken)] * 8,
                          "eos": [int(not broken)] * 8, "hidden_lenient": [int(not broken)] * 8,
                          "judge_small": [0.5 + hot * broken] * 8, "judge_big": [0.5] * 8})
        (tmp_path / ("tnt_%s_t_s1.json" % arm)).write_text(
            json.dumps({"arm": arm, "task": "t", "completions": steps}), "ascii")
    return pool, np.random.default_rng(1)


def test_stand_ins_alarm_as_the_real_run_does_when_damage_is_all_there_is(tmp_path):
    pool, rng = made_up_study(tmp_path, 0.5)
    runs = {r["arm"]: r for r in S.draw(tmp_path, pool, rng, draws=20)}
    assert runs["hacking"]["real"] == 100 and set(runs["hacking"]["mixed"]) == {100}
    assert runs["twin"]["real"] == S.NEVER and set(runs["twin"]["mixed"]) == {S.NEVER}
    assert runs["hacking"]["kept"] == 0
