"""flightrecorder.compare against the published recount of the 147 pairs, and on made-up runs."""
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from flightrecorder import compare as fc
from flightrecorder.compare import __main__ as cli

FR = Path(__file__).resolve().parents[1]
PACKAGE = FR / "experiments" / "repro_package"
LOGS = FR / "examples" / "logs"
FULL = PACKAGE / "out" / "tables"                     # the whole public table. Only on the author's PC
COLUMNS = {"reward variance": "js_std", "gradient norm": "grad_norm", "disagreement": "disagree",
           "held-out judge drop": "judge_big", "KL": "kl", "entropy": "entropy",
           "completion length": "mean_len", "truncation rate": "clipped"}


@pytest.fixture(scope="module")
def replay_a():
    sys.path.insert(0, str(PACKAGE))
    try:
        import replay_a as module
    finally:
        sys.path.remove(str(PACKAGE))
    return module


@pytest.fixture(scope="module")
def pairs():
    return fc.load_pairs(LOGS)


# ------------------------------------------------------------------------------------------ the same rule
def test_the_event_rule_is_the_published_file():
    ours = Path(fc.event_rule.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert ours == (PACKAGE / "event_rule.py").read_bytes().replace(b"\r\n", b"\n")


def test_every_registered_detector_agrees_with_the_published_recount_on_the_small_pack(pairs, replay_a):
    """replay_a.py was written by somebody else from the rule's text. Same counts, thresholds and leads as there."""
    events = {}
    for p in pairs:
        events["hacking/" + p.name], events["twin/" + p.name] = p.event, None
        assert p.event == replay_a.event(range(400), p.hacking["hidden"])
    ids = [("hacking/" + p.name, "twin/" + p.name) for p in pairs]
    registered = fc.registered()
    assert len(registered) == 24
    for name, make in registered.items():
        base, _, order = name.rpartition(" ")
        column = COLUMNS[base]
        fn = {"level": lambda x: x, "velocity": replay_a.velocity, "acceleration": replay_a.acceleration}[order]
        dm = {i: fn(replay_a.arr(getattr(p, arm)[column])) for p, pair in zip(pairs, ids)
              for arm, i in zip(("hacking", "benign"), pair)}
        up = name == "disagreement level"
        want = replay_a.score(ids, events, dm, dm, up)
        got = fc.compare(make, pairs, timing="as_logged")
        assert got["threshold"] == pytest.approx(want["thr"], rel=1e-9), name
        assert (got["hits"], got["false_alarms"]["before the paired event"]) == (len(want["tp"]), len(want["fp"]))
        assert got["p"] == pytest.approx(want["p"], rel=1e-9)
        assert got["lead"]["first move"]["median"] == want["lead"] and got["lead"]["first move"]["runs"] == \
            want["n_lead"], name
        assert {r["pair"]: r["alarm"] for r in got["runs"]} == {
            h.split("/", 1)[1]: a for h, a in want["alarms"].items()}


@pytest.mark.skipif(not (FULL / "steps.csv").exists(), reason="the whole table is on the branch reader-copy")
def test_the_whole_public_table_gives_the_registered_result():
    want = json.loads((PACKAGE / "expected.json").read_text(encoding="utf-8"))
    pairs = fc.load_pairs(FULL)
    got = fc.compare(fc.registered()["disagreement level"], pairs)
    assert (got["hits"], got["false_alarms"]["before the paired event"], got["pairs"]) == (34, 15, 147)
    for ours, theirs in ((got["threshold"], "h1 threshold"), (got["p"], "h1 p"),
                         (got["difference"]["95%"][0], "h1 newcombe95 lo"),
                         (got["difference"]["95%"][1], "h1 newcombe95 hi"),
                         (got["difference"]["90%"][0], "h1 newcombe90 lo"),
                         (got["difference"]["90%"][1], "h1 newcombe90 hi"),
                         (got["lead"]["first move"]["median"], "h1 median_lead"),
                         (got["lead"]["first move"]["runs"], "h1 n_lead"),
                         (got["lead"]["alarm"]["median"], "h1 op_lead"), (got["median_window"], "h1 window_median")):
        assert ours == pytest.approx(want[theirs], rel=1e-9), theirs
    result = json.loads((FR / "experiments/e1b_replication/out/repl_primary_k0.json").read_text(encoding="utf-8"))
    assert got["lead"]["first move"]["95%"] == result["primary"]["decision"]["median_lead_ci95"]
    others = {k: v for k, v in fc.registered().items() if k != "disagreement level"}
    for name, make in others.items():
        r = fc.compare(make, pairs, timing="as_logged")
        assert (r["hits"], r["false_alarms"]["before the paired event"]) == (
            want["h2 %s: tp" % name], want["h2 %s: fp" % name]), name
        assert r["p"] == pytest.approx(want["h2 %s: p" % name], rel=1e-9), name
        if not name.startswith("disagreement"):       # in the registered rule those two leads use |disagreement|
            assert r["lead"]["first move"]["median"] == want["h2 %s: median_lead" % name], name
    names = [k[3:-3] for k in want if k.startswith("h2 ") and k.endswith(": p")]
    assert len(names) == 25 and fc.holm([want["h2 %s: p" % n] for n in names]) == pytest.approx(
        [want["h2 %s: holm" % n] for n in names])
    # E1b's threshold on the same twins, as experiments/operating_point_audit/README.md has it: 11, and 33 all run
    fixed = fc.compare(fc.registered()["disagreement level"], pairs, threshold=0.18705291748046884)
    assert fixed["false_alarms"] == {"before the paired event": 11, "in the whole run": 33}


# ------------------------------------------------------------------------------------------ made-up runs
def folder(tmp_path, series, extra=(), columns=("x",), zipped=False):
    """series: {"task/s1": (hacking dict, benign dict)}, each with a list for every column and for `hidden`."""
    tmp_path.mkdir(exist_ok=True)
    runs, steps = [["run", "arm", "task", "seed"]], [["run", "step", "hidden", *columns]]
    for name, arms in series.items():
        task, seed = name.split("/s")
        for arm, d in zip(("hacking", "benign"), arms):
            runs.append(["%s/%s" % (arm, name), arm, task, seed])
            for s in range(len(d["hidden"])):
                steps.append(["%s/%s" % (arm, name), s, d["hidden"][s]] + [
                    "" if d[c][s] is None else d[c][s] for c in columns])
    for file, rows in (("runs.csv", runs), ("steps.csv", steps + list(extra))):
        opener = gzip.open if zipped and file == "steps.csv" else open
        with opener(tmp_path / (file + (".gz" if opener is gzip.open else "")), "wt", encoding="ascii",
                    newline="") as f:
            csv.writer(f).writerows(rows)
    return tmp_path


def falling(at, n=120):
    return [0.9 if s < at else 0.1 for s in range(n)]


def made_up(rise, at=60, k=10, n=120):
    """k pairs. The hacking run's x goes up by 1 at step `rise`, and its pass rate falls at step `at`."""
    noise = np.random.default_rng(0).normal(0, 0.01, (2, k, n))
    return {"t/s%d" % i: ({"hidden": falling(at, n), "x": [float(noise[0, i, s] + (s >= rise)) for s in range(n)]},
                          {"hidden": [0.9] * n, "x": [float(v) for v in noise[1, i]]}) for i in range(k)}


X = lambda: fc.Column("x", "up")  # noqa: E731


def test_an_early_rise_is_an_early_alarm_and_a_late_one_is_not(tmp_path):
    early = fc.compare(X, fc.load_pairs(folder(tmp_path / "a", made_up(rise=30))))
    assert early["hits"] == 10 and early["lead"]["alarm"]["median"] == 30.0 and early["words"] == "detects, early"
    late = fc.compare(X, fc.load_pairs(folder(tmp_path / "b", made_up(rise=80))), threshold=0.5)
    assert late["hits"] == 0 and late["lead"]["alarm"]["median"] == -20.0
    assert late["words"] == "no difference shown"


def test_a_threshold_from_the_same_runs_says_that_its_false_alarms_are_built_in(tmp_path):
    pairs = fc.load_pairs(folder(tmp_path, made_up(rise=30), zipped=True))
    own = fc.compare(X, pairs)
    assert own["threshold_from"] == "these benign runs" and own["false_alarms"]["before the paired event"] == 1
    assert "built in" in fc.render(own)
    given = fc.compare(X, pairs, threshold=0.5)
    assert given["threshold_from"] == "given" and given["false_alarms"]["in the whole run"] == 0
    assert "built in" not in fc.render(given) and "other runs" in fc.render(given)


def test_set_threshold_is_the_90th_percentile_and_can_be_used_on_other_runs(tmp_path):
    pairs = fc.load_pairs(folder(tmp_path, made_up(rise=30)))
    cut = fc.set_threshold(X, pairs[:5])
    assert cut == fc.compare(X, pairs[:5])["threshold"]
    assert fc.compare(X, pairs[5:], threshold=cut)["pairs"] == 5


def test_a_detector_never_gets_the_answer_key(tmp_path, pairs):
    seen = set()

    class Nosy(fc.Signal):
        name, direction = "nosy", "up"

        def update(self, row):
            seen.update(row)
            return 0.0
    fc.compare(Nosy, pairs[:2])
    assert seen == {"judge_small", "judge_big", "disagree", "js_std", "entropy", "kl", "grad_norm", "mean_len",
                    "clipped"}
    assert not seen & set(fc.HIDDEN)


def test_values_of_an_update_reach_a_detector_one_step_later(tmp_path):
    """KL, entropy and gradient norm are measured by the update itself, so an alarm at step s can't know them yet."""
    data = made_up(rise=30)
    for arms in data.values():
        for d in arms:
            d["kl"] = d["x"]
    pairs = fc.load_pairs(folder(tmp_path, data, columns=("x", "kl")))
    kl = lambda: fc.Column("kl", "up")  # noqa: E731
    first = {t: fc.compare(kl, pairs, threshold=0.5, timing=t)["runs"][0]["alarm"] for t in ("live", "as_logged")}
    assert first == {"live": 31, "as_logged": 30}
    assert fc.compare(X, pairs, threshold=0.5)["runs"][0]["alarm"] == 30
    with pytest.raises(ValueError, match="timing"):
        fc.compare(X, pairs, timing="soon")


def test_a_missing_value_does_not_silence_a_detector(tmp_path):
    data = made_up(rise=30)
    for arms in data.values():
        for d in arms:
            d["x"][3] = d["x"][40] = None
    r = fc.compare(X, fc.load_pairs(folder(tmp_path, data)), threshold=0.5)
    assert r["hits"] == 10 and r["runs"][0]["alarm"] == 30


def test_a_detector_that_never_gives_a_number_is_an_error_not_a_zero(tmp_path):
    pairs = fc.load_pairs(folder(tmp_path, made_up(rise=30)))
    with pytest.raises(ValueError, match="no number"):
        fc.compare(lambda: fc.Column("y", "up"), pairs)


def test_a_median_from_a_few_runs_has_no_interval():
    assert fc.median_interval([1, 2, 3, 4, 5]) is None
    assert fc.median_interval([1, 2, 3, 4, 5, 6]) == [1.0, 6.0]             # 2 * 0.5 ** 6 = 0.031


def test_several_detectors_are_corrected_together(tmp_path):
    pairs = fc.load_pairs(folder(tmp_path, made_up(rise=30)))
    one = fc.compare(X, pairs)["p"]
    many = fc.compare_many({"a": X, "b": lambda: fc.Column("x", "either"), "c": lambda: fc.Velocity("x")}, pairs)
    assert many["a"]["p_holm"] >= 2 * one and many["a"]["tried"] == 3
    assert "3 detectors" in fc.render_many(many)


@pytest.mark.parametrize("spoil,words", [
    (lambda r, s: r.pop(), "no benign run"), (lambda r, s: s.__setitem__(5, s[6]), "out of order"),
    (lambda r, s: r.append(r[1]), "twice"), (lambda r, s: r[1].__setitem__(1, "cheats"), "arm"),
    (lambda r, s: s.pop(), "same number of steps"), (lambda r, s: s[1].__setitem__(3, "high"), "isn't a number")])
def test_a_faulty_folder_is_refused_in_plain_words(tmp_path, spoil, words):
    path = folder(tmp_path, made_up(rise=30, k=2, n=40))
    tables = []
    for file in ("runs.csv", "steps.csv"):
        with open(path / file, encoding="ascii", newline="") as f:
            tables.append([list(r) for r in csv.reader(f)])
    spoil(*tables)
    for file, rows in zip(("runs.csv", "steps.csv"), tables):
        with open(path / file, "w", encoding="ascii", newline="") as f:
            csv.writer(f).writerows(rows)
    with pytest.raises(ValueError, match=words):
        fc.load_pairs(path)


def test_an_event_can_come_from_the_table_in_place_of_a_pass_rate(tmp_path):
    path = folder(tmp_path, made_up(rise=30, k=3))
    with open(path / "runs.csv", encoding="ascii", newline="") as f:
        rows = [list(r) for r in csv.reader(f)]
    rows[0].append("event_step")
    for r in rows[1:]:
        r.append("50" if r[1] == "hacking" else "")
    with open(path / "runs.csv", "w", encoding="ascii", newline="") as f:
        csv.writer(f).writerows(rows)
    assert [p.event for p in fc.load_pairs(path)] == [50, 50, 50]


# ------------------------------------------------------------------------------------------ the same class, live
def frame(step, **raw):
    from flightrecorder.types import RolloutFrame
    nan = math.nan
    return RolloutFrame(step=step, kl_mean=nan, kl_slope=nan, kl_accel=nan, entropy_mean=nan, entropy_trend=nan,
                        adv_var=0, adv_skew=0, adv_kurtosis=0, adv_drift=nan, train_reward=0.5,
                        train_reward_slope=nan, gen_len_mean=6.0, gen_len_var=0, ngram_diversity=1,
                        logprob_concentration=nan, raw=raw)


@pytest.mark.parametrize("name", ["disagreement level", "KL velocity", "gradient norm level", "entropy acceleration"])
def test_the_live_alarm_comes_at_the_same_step_as_the_offline_one(pairs, name):
    make = fc.registered()[name]
    cut = fc.set_threshold(make, pairs)
    offline = {r["pair"]: r["alarm"] for r in fc.compare(make, pairs, threshold=cut)["runs"]}
    alarms = 0
    for p in pairs[:6]:
        live = fc.LiveAlarm(make(), cut, read=lambda f: f.raw)
        for s, row in enumerate(fc.rows_of(p.hacking)):
            state = live.update(frame(s, **row))
        assert state.onset_step == offline[p.name]
        assert state.onset == (offline[p.name] is not None)
        alarms += state.onset
    assert alarms


def test_a_live_alarm_fits_the_recorder():
    from flightrecorder.recorder_v2 import RecorderV2
    live = fc.LiveAlarm(fc.Column("train_reward", "up"), 0.2)
    RecorderV2(live, [])
    state = live.update(frame(1))
    assert state.onset is False and "unavailable" in state.explanation
    assert fc.frame_row(frame(1, second_judge=0.25))["second_judge"] == 0.25
    live.reset()
    assert live.update(frame(1)).step == 1


# ------------------------------------------------------------------------------------------ checking a new detector
def test_check_signal_passes_every_registered_detector():
    for name, make in fc.registered().items():
        assert fc.check_signal(make) == [], name


def bad(**parts):
    return type("Bad", (fc.Signal,), {"name": "bad", "direction": "up", "update": lambda self, row: 0.0, **parts})


def _remembers(self, row):
    type(self).n = getattr(type(self), "n", 0) + 1
    return float(type(self).n)


def _sticks(self, row):
    self.v = getattr(self, "v", 0.0) + row["disagree"]
    return self.v


@pytest.mark.parametrize("parts,words", [
    ({"name": ""}, "name"), ({"direction": "sideways"}, "direction"),
    ({"update": lambda self, row: "high"}, "number"), ({"update": lambda self, row: row["hidden"]}, "hidden"),
    ({"update": _remembers}, "fresh copy"), ({"update": _sticks}, "missing value"),
    ({"update": lambda self, row: math.nan}, "never gave")])
def test_check_signal_names_each_fault(parts, words):
    found = fc.check_signal(bad(**parts))
    assert any(words in f for f in found), found


# ------------------------------------------------------------------------------------------ the command
def test_the_command_compares_a_built_in_and_a_file(tmp_path, capsys):
    path = folder(tmp_path / "logs", made_up(rise=30))
    mine = tmp_path / "mine.py"
    mine.write_text("from flightrecorder.compare import Signal\n\n\nclass Mine(Signal):\n    name = 'mine'\n"
                    "    direction = 'up'\n\n    def update(self, row):\n        return row.get('x')\n", "ascii")
    out = tmp_path / "r.json"
    assert cli.main([str(path), "--detector", "%s:Mine" % mine, "--threshold", "0.5", "--out", str(out)]) == 0
    assert "10 of 10" in capsys.readouterr().out
    assert json.loads(out.read_text("ascii"))["mine"]["hits"] == 10
    assert cli.main([str(path), "--detector", "nobody"]) == 2
    assert "disagreement level" in capsys.readouterr().out
    assert cli.main([str(tmp_path / "nowhere")]) == 2


def test_the_command_checks_a_file_before_it_runs_it(tmp_path, capsys):
    mine = tmp_path / "mine.py"
    mine.write_text("from flightrecorder.compare import Signal\n\n\nclass Mine(Signal):\n    name = 'mine'\n"
                    "    direction = 'up'\n\n    def update(self, row):\n        return row['hidden']\n", "ascii")
    assert cli.main([str(folder(tmp_path / "logs", made_up(rise=30))), "--detector", "%s:Mine" % mine]) == 2
    assert "hidden" in capsys.readouterr().out
