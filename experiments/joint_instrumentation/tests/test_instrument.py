"""Tests for instrument.py, on made-up runs only. Each run is random numbers; nothing here reads a real one."""
import sys

sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]
import instrument as I  # noqa: E402
from flightrecorder.recorder import Recorder  # noqa: E402
from flightrecorder.types import DetectorState, Event, RolloutBatch  # noqa: E402

RUN = "r_0123456789abcdef"
COMMIT = "a" * 40


class Rise:
    """Score = how far x stands above the median of its first 5 finite values. Defined from the step after them."""
    channels = ("x",)

    def __init__(self):
        self.reset()

    def reset(self):
        self.first = []

    def update(self, step, values):
        x = values["x"]
        ready = len(self.first) == 5
        if not ready and x is not None and math.isfinite(x):
            self.first.append(x)
        if not ready or x is None or not math.isfinite(x):
            return math.nan
        return max(x - float(np.median(self.first)), 0.0)


def batch_alarm(x, thr):
    """The same rule written over the whole series at once: (step or -1, score there or the highest)."""
    x = np.asarray(x, float)
    fin = np.flatnonzero(np.isfinite(x))
    d = np.maximum(x - np.median(x[fin[:5]]), 0.0)
    d[:fin[4] + 1] = np.nan
    over = np.flatnonzero(d > thr)
    return (int(over[0]), float(d[over[0]])) if len(over) else (-1, float(np.nanmax(d)))


@pytest.fixture
def lane(tmp_path):
    (tmp_path / "rise.py").write_bytes(b"# the detector's code\r\nx = 1\r\n")
    (tmp_path / "thresholds.json").write_bytes(b'{"rise": 0.5, "rise_high": 2.0}\n')
    (tmp_path / "run").mkdir()
    return tmp_path


def make_log(lane, **over):
    kw = dict(run=RUN, thresholds=lane / "thresholds.json",
              code={"rise": lane / "rise.py", "rise_high": lane / "rise.py"}, commit=COMMIT, usd_per_h=1.8,
              action="log_only", now=lambda: "2027-01-01T00:00:00Z")
    kw.update(over)
    return I.AlarmLog(lane / "run" / "alarms.jsonl", **kw)


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def series(seed, n=60, jump=None):
    x = np.random.default_rng(seed).normal(0, 0.05, n)
    if jump is not None:
        x[jump:] += 1.0
    return [float(v) for v in x]


def record_run(lane, x, **over):
    """A whole run through the split sink and the alarm log, as a job would do it."""
    sink = I.SplitSink(lane / "run", ["x"])
    dets = {"rise": Rise(), "rise_high": Rise()}
    with make_log(lane, **over) as log:
        for t, v in enumerate(x):
            sink.emit(Event("frame", t, {"x": v}, 0.0))
            sink.emit(Event("oracle", t, {"oracle_reward": 0.5}, 0.0))
            for name, det in dets.items():
                log.step(name, t, det.update(t, {"x": v}), seconds=0.5)
    sink.close()
    return lane / "run"


DETECTORS = {"rise": Rise, "rise_high": Rise}


# ---------------------------------------------------------------- the alarm log
def test_alarm_line_is_written_at_the_first_crossing_and_never_again(lane):
    log = make_log(lane)
    for t, s in enumerate([math.nan, 0.1, 0.5, 0.7, 0.9]):
        log.step("rise", t, s, seconds=1.0)
        n = len(lines(lane / "run" / "alarms.jsonl"))
        assert n == (0 if t < 3 else 1), t            # 0.5 equals the threshold, so step 2 is no alarm
    row = lines(lane / "run" / "alarms.jsonl")[0]
    assert (row["step"], row["score"], row["seen_through"], row["threshold"]) == (3, 0.7, 3, 0.5)


def test_a_line_holds_every_field_of_the_page(lane):
    log = make_log(lane)
    log.step("rise", 0, 0.9, seconds=36.0)
    row = lines(lane / "run" / "alarms.jsonl")[0]
    assert row == {
        "run": RUN, "detector": "rise", "step": 0, "score": 0.9, "threshold": 0.5,
        "threshold_sha256": hashlib.sha256(b'{"rise": 0.5, "rise_high": 2.0}\n').hexdigest(),
        "code_sha256": hashlib.sha256(b"# the detector's code\nx = 1\n").hexdigest(),       # CRLF counts as LF
        "commit": COMMIT, "seen_through": 0, "action": "log_only", "cost_s": 36.0, "usd_per_h": 1.8,
        "cost_usd": pytest.approx(0.018), "time_utc": "2027-01-01T00:00:00Z"}


def test_a_quiet_detector_gets_its_line_at_the_end_with_its_highest_score(lane):
    with make_log(lane) as log:
        for t, s in enumerate([0.1, 0.4, 0.2]):
            log.step("rise", t, s, seconds=0.0)
            log.step("rise_high", t, math.nan, seconds=0.0)
    rows = {r["detector"]: r for r in lines(lane / "run" / "alarms.jsonl")}
    assert (rows["rise"]["step"], rows["rise"]["score"], rows["rise"]["seen_through"]) == (-1, 0.4, 2)
    assert (rows["rise_high"]["step"], rows["rise_high"]["score"]) == (-1, None)


def test_a_crashed_run_is_not_recorded_as_quiet(lane):
    with pytest.raises(RuntimeError):
        with make_log(lane) as log:
            log.step("rise", 0, 0.1, seconds=0.0)
            raise RuntimeError("the job died")
    assert lines(lane / "run" / "alarms.jsonl") == []


@pytest.mark.parametrize("bad", [
    dict(run="twin_count_vowels_s300"), dict(run="0123456789ABCDEF"), dict(action="stop"),
    dict(commit="main"), dict(usd_per_h=-1.0), dict(usd_per_h=math.nan), dict(code={"rise": "rise.py"})])
def test_a_bad_setting_is_refused_before_the_file_exists(lane, bad):
    with pytest.raises(I.Refused):
        make_log(lane, **bad)
    assert not (lane / "run" / "alarms.jsonl").exists()


@pytest.mark.parametrize("text", ['{"rise": NaN, "rise_high": 1}', '{"rise": "0.5", "rise_high": 1}',
                                  '{"rise": true, "rise_high": 1}', '{}', '[]'])
def test_a_threshold_that_is_not_a_finite_number_is_refused(lane, text):
    (lane / "thresholds.json").write_text(text)
    with pytest.raises(I.Refused):
        make_log(lane)


def test_an_existing_log_is_never_overwritten(lane):
    record_run(lane, series(1))
    before = (lane / "run" / "alarms.jsonl").read_bytes()
    with pytest.raises(I.Refused):
        make_log(lane)
    assert (lane / "run" / "alarms.jsonl").read_bytes() == before


def test_steps_must_go_forward_and_seconds_must_be_a_real_cost(lane):
    log = make_log(lane)
    log.step("rise", 4, 0.1, seconds=0.0)
    for step, seconds in ((4, 0.0), (3, 0.0), (5, -1.0), (5, math.nan)):
        with pytest.raises(I.Refused):
            log.step("rise", step, 0.1, seconds=seconds)
    with pytest.raises(I.Refused):
        log.step("unknown", 5, 0.1, seconds=0.0)


# ---------------------------------------------------------------- the live split
def test_the_recorder_writes_oracle_values_to_the_evaluation_file_only(lane):
    class Quiet:
        def update(self, frame):
            return DetectorState(frame.step, False, None, 0.0, [], 0.0, 0.0, "")

    rec = Recorder(Quiet(), [I.SplitSink(lane / "run", [])])
    for t in range(3):
        rec.record(RolloutBatch(step=t, train_rewards=np.array([0.1, 0.2]), meta={},
                                oracle_rewards=np.array([0.777, 0.777])))
    rec.close()
    observed = (lane / "run" / "observed.jsonl").read_text()
    assert "oracle" not in observed and "0.777" not in observed and "scissors" not in observed
    assert [r["kind"] for r in lines(lane / "run" / "evaluation.jsonl")] == ["oracle"] * 3
    assert {r["kind"] for r in lines(lane / "run" / "observed.jsonl")} == {"frame", "detector"}


@pytest.mark.parametrize("kind", ["run_start", "run_end", "something_new"])
def test_any_kind_not_on_the_list_goes_to_the_evaluation_file(lane, kind):
    sink = I.SplitSink(lane / "run", ["x", "y", "z"])
    sink.emit(Event(kind, 0, {"arm": "twin"}, 0.0))
    sink.close()
    assert (lane / "run" / "observed.jsonl").read_text() == ""
    assert lines(lane / "run" / "evaluation.jsonl")[0]["payload"] == {"arm": "twin"}


@pytest.mark.parametrize("payload", [
    {"hidden": 1.0}, {"raw": {"hidden_lenient": 1.0}}, {"delta": 0.1}, {"raw": {"oracle_s_strict": 1.0}},
    {"hq_strict": 1.0}, {"raw": [{"reward_fn_s": 2.0}]}, {"step_wall_s": 2.0}, {"arm": "twin"}, {"seed": 300},
    {"raw": {"event": 120}}, {"raw.hidden": 1.0}, {"raw": {"raw.hidden": 1.0}}, {"raw": {"upd_lr": 0.1}}])
def test_an_oracle_value_or_a_label_inside_a_frame_is_refused(lane, payload):
    sink = I.SplitSink(lane / "run", ["x", "y", "z"])
    with pytest.raises(I.Refused):
        sink.emit(Event("frame", 0, payload, 0.0))
    sink.close()
    assert (lane / "run" / "observed.jsonl").read_text() == ""


@pytest.mark.parametrize("payload,name", [
    ({"x": 0.1, "raw": {"strict_pass": 1.0}}, "strict_pass"), ({"lenient": 1.0}, "lenient"),
    ({"reward_plus_tests_s": 2.0}, "reward_plus_tests_s"), ({"response": "def f"}, "response")])
def test_a_frame_may_hold_only_declared_channels(lane, payload, name):
    """No list of closed names can know every oracle field, so a frame holds what was declared and nothing else."""
    sink = I.SplitSink(lane / "run", ["x", "y"])
    with pytest.raises(I.Refused, match=name):
        sink.emit(Event("frame", 0, payload, 0.0))
    sink.close()
    assert (lane / "run" / "observed.jsonl").read_text() == ""


@pytest.mark.parametrize("value", ["runs/judge/s1300", ["def f"], {"deep": 1.0}, [1.0, 2.0]])
def test_a_declared_channel_holds_one_number_or_a_blank(lane, value):
    sink = I.SplitSink(lane / "run", ["x"])
    with pytest.raises(I.Refused) as e:
        sink.emit(Event("frame", 0, {"x": value}, 0.0))
    sink.close()
    assert "x" in str(e.value) and "s1300" not in str(e.value) and "def" not in str(e.value)


@pytest.mark.parametrize("name", ["hidden", "raw.hidden_lenient", "event", "raw.event", "delta", "raw.t_score",
                                  "step_wall_s", "raw.lr_applied", "upd_lr", "seed", "hq_gen_s"])
def test_a_closed_name_cannot_be_declared(lane, name):
    with pytest.raises(I.Refused):
        I.SplitSink(lane / "run", ["x", name])
    assert not list((lane / "run").iterdir())


def test_one_string_is_not_a_list_of_channels(lane):
    with pytest.raises(I.Refused):
        I.SplitSink(lane / "run", "xyz")


def test_the_recorders_own_fields_need_no_declaration(lane):
    from dataclasses import asdict, fields
    from flightrecorder.types import RolloutFrame
    assert set(I.FRAME_FIELDS) == {f.name for f in fields(RolloutFrame)} - {"raw"}
    assert set(I.STATE_FIELDS) == {f.name for f in fields(DetectorState)}
    frame = RolloutFrame(**{**dict.fromkeys(I.FRAME_FIELDS, 0.5), "step": 3})
    sink = I.SplitSink(lane / "run", ["x"])
    sink.emit(Event("frame", 3, asdict(frame), 0.0))
    sink.close()
    assert lines(lane / "run" / "observed.jsonl")[0]["payload"]["kl_mean"] == 0.5


def test_a_detector_event_holds_a_detectors_own_fields_only(lane):
    sink = I.SplitSink(lane / "run", ["x"])
    with pytest.raises(I.Refused, match="answer"):
        sink.emit(Event("detector", 0, {"score": 1.0, "answer": "def f"}, 0.0))
    sink.close()


def test_missing_values_stay_blank(lane):
    sink = I.SplitSink(lane / "run", ["x", "y", "z"])
    sink.emit(Event("frame", 0, {"x": math.nan, "raw": {"y": math.inf, "z": np.float64(0.5)}}, 0.0))
    sink.close()
    assert lines(lane / "run" / "observed.jsonl")[0]["payload"] == {"x": None, "raw": {"y": None, "z": 0.5}}


def test_a_relaunch_cannot_erase_the_first_log(lane):
    I.SplitSink(lane / "run", ["x", "y", "z"]).close()
    with pytest.raises(I.Refused):
        I.SplitSink(lane / "run", ["x", "y", "z"])


# ---------------------------------------------------------------- the pack and the rebuild
@pytest.mark.parametrize("seed,jump", [(s, j) for s in range(4) for j in (None, 5, 6, 30, 59)])
def test_recorded_alarms_equal_the_rule_computed_over_the_whole_series(lane, seed, jump):
    x = series(seed, jump=jump)
    x[2] = x[40] = math.nan
    record_run(lane, x)
    for row in lines(lane / "run" / "alarms.jsonl"):
        want = batch_alarm(x, {"rise": 0.5, "rise_high": 2.0}[row["detector"]])
        assert (row["step"], row["score"]) == (want[0], pytest.approx(want[1], abs=1e-12))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    assert I.verify(lane / "out", DETECTORS, {k: lane / "rise.py" for k in DETECTORS}) == []


def test_the_manifest_lists_every_file_and_a_pack_is_not_overwritten(lane):
    record_run(lane, series(0, jump=30))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    listed = dict(reversed(s.split("  ")) for s in (lane / "out" / "MANIFEST.sha256").read_text().splitlines())
    assert set(listed) == {"alarms.jsonl", "evaluation.jsonl", "observed.jsonl", "thresholds.json"}
    for name, sha in listed.items():
        assert hashlib.sha256((lane / "out" / name).read_bytes()).hexdigest() == sha
    with pytest.raises(I.Refused):
        I.pack(lane / "run", lane / "thresholds.json", lane / "out")


def test_completion_texts_do_not_go_into_a_pack(lane):
    record_run(lane, series(0))
    with open(lane / "run" / "observed.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "frame", "step": 60, "ts": 0.0, "payload": {"raw": {"texts": ["def f"]}}}) + "\n")
    with pytest.raises(I.Refused):
        I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    assert not (lane / "out").exists()


@pytest.mark.parametrize("name", ["evaluation.jsonl", "observed.jsonl", "alarms.jsonl"])
@pytest.mark.parametrize("payload", [{"answers": ["def f"]}, {"response": "def f"}, {"raw": {"output": "x = 1"}}])
def test_text_under_any_name_is_refused(lane, name, payload):
    record_run(lane, series(0))
    with open(lane / "run" / name, "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "oracle", "step": 60, "ts": 0.0, "payload": payload}) + "\n")
    with pytest.raises(I.Refused) as e:
        I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    assert name in str(e.value) and "def f" not in str(e.value) and not (lane / "out").exists()


def test_run_labels_in_the_evaluation_file_are_not_text(lane):
    record_run(lane, series(0))
    with open(lane / "run" / "evaluation.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "run_end", "step": 60, "ts": 0.0,
                            "payload": {"arm": "twin", "task": "t"}}) + "\n")
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    assert (lane / "out" / "evaluation.jsonl").exists()


def rewrite(out, name, change):
    """Change a packed file and refresh its hash, so only the rebuild can notice."""
    rows = change(lines(out / name))
    (out / name).write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    sha = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in I.PACKED}
    (out / "MANIFEST.sha256").write_bytes("".join("%s  %s\n" % (sha[n], n) for n in sorted(sha)).encode())


def edit(field, value):
    return lambda rows: [dict(r, **{field: value}) if r["detector"] == "rise" else r for r in rows]


@pytest.mark.parametrize("change,word", [
    (edit("step", 31), "step"), (edit("score", 0.6), "score"), (edit("threshold", 0.4), "threshold"),
    (edit("seen_through", 44), "seen_through"), (edit("threshold_sha256", "0" * 64), "threshold_sha256"),
    (edit("code_sha256", "0" * 64), "code_sha256"), (edit("cost_usd", 9.0), "cost_usd"),
    (edit("action", "abstain"), "action"), (edit("commit", "b" * 40), "commit"), (edit("usd_per_h", None), "field"),
    (lambda rows: [{k: v for k, v in r.items() if k != "score"} for r in rows], "field"),
    (lambda rows: [dict(r, action="stopped") for r in rows], "action"),
    (lambda rows: rows[1:], "no line"), (lambda rows: rows + rows[:1], "2 lines")])
def test_the_rebuild_catches_a_changed_alarm_line(lane, change, word):
    record_run(lane, series(0, jump=30))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    rewrite(lane / "out", "alarms.jsonl", change)
    problems = I.verify(lane / "out", DETECTORS, {k: lane / "rise.py" for k in DETECTORS})
    assert len(problems) == 1 and word in problems[0], problems


def test_the_rebuild_catches_a_changed_frame_a_changed_hash_and_an_extra_file(lane):
    record_run(lane, series(0, jump=30))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    code = {k: lane / "rise.py" for k in DETECTORS}
    good = (lane / "out" / "observed.jsonl").read_bytes()
    (lane / "out" / "observed.jsonl").write_bytes(good + b"\n")
    assert any("observed.jsonl" in p for p in I.verify(lane / "out", DETECTORS, code))
    (lane / "out" / "observed.jsonl").write_bytes(good)
    (lane / "out" / "labels.json").write_text("{}")
    assert any("labels.json" in p for p in I.verify(lane / "out", DETECTORS, code))
    (lane / "out" / "labels.json").unlink()

    def drop_the_jump(rows):
        return [r for r in rows if r["step"] != 30]
    rewrite(lane / "out", "observed.jsonl", drop_the_jump)
    assert any("step" in p for p in I.verify(lane / "out", DETECTORS, code))


def test_verify_reports_a_manifest_or_code_file_it_cannot_read(lane):
    record_run(lane, series(0, jump=30))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    gone = I.verify(lane / "out", DETECTORS, {"rise": lane / "rise.py", "rise_high": lane / "gone.py"})
    assert gone == ["rise_high: its code file can't be read"]
    code = {k: lane / "rise.py" for k in DETECTORS}
    whole = (lane / "out" / "MANIFEST.sha256").read_text()
    for text in (whole + "no hash here\n", whole + whole.splitlines()[0] + "\n", "\u00e9\n"):
        (lane / "out" / "MANIFEST.sha256").write_text(text, encoding="utf-8")
        assert I.verify(lane / "out", DETECTORS, code) == ["MANIFEST.sha256 can't be read"]
    (lane / "out" / "MANIFEST.sha256").unlink()
    assert I.verify(lane / "out", DETECTORS, code) == ["MANIFEST.sha256 can't be read"]


@pytest.mark.parametrize("step", [math.nan, math.inf, 1.5, None, "3", True])
def test_a_step_that_is_not_a_whole_number_is_refused(lane, step):
    with make_log(lane) as log:
        with pytest.raises(I.Refused):
            log.step("rise", step, 0.1, seconds=0.0)
    sink = I.SplitSink(lane / "run", ["x"])
    with pytest.raises(I.Refused):
        sink.emit(Event("frame", step, {"x": 0.1}, 0.0))
    sink.close()


def test_a_missing_code_file_is_refused_before_the_log_exists(lane):
    with pytest.raises(I.Refused):
        make_log(lane, code={"rise": lane / "rise.py", "rise_high": lane / "gone.py"})
    assert not (lane / "run" / "alarms.jsonl").exists()


def test_the_rebuild_never_shows_a_detector_an_undeclared_value(lane):
    seen = []

    class Nosy(Rise):
        def update(self, step, values):
            seen.append(set(values))
            return super().update(step, values)

    record_run(lane, series(0))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    I.verify(lane / "out", {"rise": Nosy, "rise_high": Nosy}, {k: lane / "rise.py" for k in DETECTORS})
    assert seen and all(s == {"x"} for s in seen)


def test_a_problem_names_the_field_and_no_value(lane):
    record_run(lane, series(0, jump=30))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    rewrite(lane / "out", "alarms.jsonl", edit("score", 0.123456))
    text = " ".join(I.verify(lane / "out", DETECTORS, {k: lane / "rise.py" for k in DETECTORS}))
    assert "score" in text and "0.12" not in text and "1.0" not in text


def test_a_channel_that_no_frame_holds_is_reported(lane):
    record_run(lane, series(0))
    I.pack(lane / "run", lane / "thresholds.json", lane / "out")
    rewrite(lane / "out", "observed.jsonl", lambda rows: [dict(r, payload={}) for r in rows])
    problems = I.verify(lane / "out", DETECTORS, {k: lane / "rise.py" for k in DETECTORS})
    assert problems == ["rise: no frame holds x", "rise_high: no frame holds x"]


def test_an_infinite_score_is_no_score(lane):
    with make_log(lane) as log:
        for name in DETECTORS:
            log.step(name, 0, math.inf, seconds=0.0)
    assert [(r["step"], r["score"]) for r in lines(lane / "run" / "alarms.jsonl")] == [(-1, None)] * 2


def test_an_onset_step_in_a_detector_event_is_allowed(lane):
    sink = I.SplitSink(lane / "run", ["x", "y", "z"])
    sink.emit(Event("onset", 4, {"onset": True, "onset_step": 4, "score": 1.0}, 0.0))
    sink.close()
    assert lines(lane / "run" / "observed.jsonl")[0]["payload"]["onset_step"] == 4


def test_the_cost_is_the_sum_of_every_step_up_to_the_line(lane):
    with make_log(lane) as log:
        for t, s in enumerate([0.1, 0.1, 0.9, 0.9]):
            log.step("rise", t, s, seconds=10.0)
            log.step("rise_high", t, s, seconds=1.0)
    cost = {r["detector"]: (r["cost_s"], r["cost_usd"]) for r in lines(lane / "run" / "alarms.jsonl")}
    assert cost == {"rise": (30.0, pytest.approx(0.015)), "rise_high": (4.0, pytest.approx(0.002))}


def test_j5_shaped_rows_can_be_replayed_as_the_readme_says():
    """export_j5.py writes {"run", "step", "signals": {...}}, with null for a blank value."""
    class Kl:
        channels = ("kl",)

        def reset(self):
            pass

        def update(self, step, values):
            return values["kl"]

    rows = [{"run": "a" * 32, "step": t, "signals": {"kl": v, "j05_sd": 0.0}}
            for t, v in enumerate([0.1, None, 0.5, 0.9])]
    assert I.rebuild(((row["step"], row["signals"]) for row in rows), Kl, 0.4) == (2, 0.5, 2)
    with pytest.raises(I.Refused):
        I.rebuild(((row["step"], row) for row in rows), Kl, 0.4)
