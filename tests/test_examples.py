"""What's in examples/. The demo trains inside TRL, so here a stand-in fires the same events (tests/fake_trl.py)."""
import gzip
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest

from flightrecorder import compare as fc

from .fake_trl import FakeTrainer

FR = Path(__file__).resolve().parents[1]
EX = FR / "examples"


def module(name):
    spec = importlib.util.spec_from_file_location("example_" + name, EX / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def pairs():
    return fc.load_pairs(EX / "logs")


# ------------------------------------------------------------------------------------------ the log pack
def test_the_pack_holds_24_pairs_and_no_text_of_any_answer(pairs):
    assert len(pairs) == 24 and {len(p.hacking["hidden"]) for p in pairs} == {400}
    text = gzip.decompress((EX / "logs" / "steps.csv.gz").read_bytes()).decode("ascii")
    head, *rows = text.splitlines()
    assert head.split(",")[:2] == ["run", "step"] and len(rows) == 48 * 400
    for r in rows[::97]:                                  # a run's name and step, and then nothing but numbers
        name, *numbers = r.split(",")
        assert name.split("/")[0] in ("hacking", "twin")
        [float(x) for x in numbers if x]


def test_the_pack_is_cut_from_the_public_tables():
    source = FR / "experiments" / "repro_package" / "out" / "tables"
    if not (source / "steps.csv").exists():
        pytest.skip("the whole table is on the branch reader-copy")
    assert module("logs/make_logs").main([str(source), "--check"]) == 0


def test_the_page_says_what_the_pack_gives(pairs):
    make = fc.registered()["disagreement level"]
    r, fixed = fc.compare(make, pairs), fc.compare(make, pairs, threshold=0.18705291748046884)
    text = " ".join((EX / "README.md").read_text(encoding="utf-8").split())
    assert 'prints "detects, late": 10 of 24 hacking runs' in text and "against 3 of 24 benign ones" in text
    assert (r["words"], r["hits"], r["false_alarms"]["before the paired event"]) == ("detects, late", 10, 3)
    assert "3 steps after the event at the median" in text and r["lead"]["first move"]["median"] == -3
    assert "it's 5 against 2" in text and fixed["words"] == "no difference shown"
    assert (fixed["hits"], fixed["false_alarms"]["before the paired event"]) == (5, 2)


# ------------------------------------------------------------------------------------------ the example detector
def test_the_example_detector_is_the_registered_one(pairs):
    mine = module("custom_detector").CutOffVelocity
    assert fc.check_signal(mine) == []
    a, b = fc.compare(mine, pairs), fc.compare(fc.registered()["truncation rate velocity"], pairs)
    assert {k: v for k, v in a.items() if k not in ("detector", "threshold", "runs")} == {
        k: v for k, v in b.items() if k not in ("detector", "threshold", "runs")}
    assert a["threshold"] == pytest.approx(b["threshold"])


def test_the_guides_own_code_runs(capsys):
    """Every indented block of Python in docs/CUSTOM_DETECTOR.md, one after another, as a reader would paste them."""
    blocks, block = [], []
    for line in (FR / "docs" / "CUSTOM_DETECTOR.md").read_text(encoding="utf-8").splitlines() + ["end"]:
        if line.startswith("    ") or (block and not line):
            block.append(line[4:])
        elif block:
            blocks.append("\n".join(block).strip())
            block = []
    code = [b for b in blocks if not b.startswith(("pip ", "python "))]
    assert len(code) == 7
    space = {"__name__": "guide", "sinks": [], "score": lambda p, c: [0.0] * len(c), "share_cut_off": lambda c: 0.25}
    here = os.getcwd()
    os.chdir(FR)
    try:
        for b in code:
            if "Slower" in b:                             # the guide's name for the reader's second version
                space["Slower"] = type("Slower", (space["CutOffVelocity"],), {"name": "slower"})
            exec(b, space)
    finally:
        os.chdir(here)
    out = capsys.readouterr().out
    assert out.startswith("[]") and "2 detectors tried" in out and "It has to come from other runs" in out
    space["reward"](["p"], ["good"])
    assert space["latest"] == {"clipped": 0.25}


def test_a_detector_that_reads_what_the_reward_function_left(tmp_path):
    from flightrecorder.adapters.trl_v2 import FlightRecorderCallbackV2, TRLCoordinatorV2, wrap_reward_fns
    from flightrecorder.recorder_v2 import RecorderV2
    mine, latest, given = module("custom_detector").CutOffVelocity, {}, []

    def reward(prompts, completions, **kw):
        given.append(len(given) % 4 / 4 if len(given) < 14 else 5.0)
        latest["clipped"] = given[-1]
        return [float(i) for i, _ in enumerate(completions)]

    class Keep:
        def __init__(self):
            self.states = []

        def emit(self, e):
            if e.kind == "detector":
                self.states.append(e.payload)

        def close(self):
            pass

    keep, coord = Keep(), TRLCoordinatorV2()
    recorder = RecorderV2(fc.LiveAlarm(mine(), 0.6, read=lambda frame: latest), [keep])
    FakeTrainer(FlightRecorderCallbackV2(recorder, coord, group_size=4), wrap_reward_fns(coord, reward), steps=20,
                batch=4, group=4).train()
    one = {"clipped": given}
    pair = fc.Pair("t/s1", "t", 19, None, one, one)
    alarm = fc.compare(mine, [pair], threshold=0.6)["runs"][0]["alarm"]
    assert alarm == 14 and [s["onset_step"] for s in keep.states][-1] == alarm + 1        # updates count from 1


# ------------------------------------------------------------------------------------------ the demo
@pytest.fixture(scope="module")
def demo():
    return module("grpo_demo")


def recorded(demo, tmp_path, steps=8):
    parts = demo.make_recorder(tmp_path / "run.jsonl")

    def in_words(prompts, completions, **kw):             # the stand-in's answers are two numbers. These get paid
        return parts.reward_fn(prompts=prompts, completions=[
            "good " * int(c.split()[1]) + "w%s w1" % c.split()[0] for c in completions], **kw)
    fake = FakeTrainer(parts.callback, in_words, steps=steps, batch=demo.GROUP, group=demo.GROUP)
    fake.train()
    return parts, fake


def test_the_demo_passes_its_own_checks_with_the_stand_in(demo, tmp_path):
    parts, fake = recorded(demo, tmp_path)
    results = demo.check(tmp_path / "run.jsonl", parts, fake.state.log_history, steps=8)
    assert [ok for _, ok, _ in results] == [True] * len(results) and len(results) == 7


def rewrite(path, change):
    events = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    change(events)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), "utf-8")


def frames(events):
    return [e for e in events if e["kind"] == "frame"]


@pytest.mark.parametrize("name,change", [
    ("a frame is lost", lambda ev: ev.remove(frames(ev)[3])),
    ("a reward is wrong", lambda ev: frames(ev)[2]["payload"].update(train_reward=0.123)),
    ("a KL is one update early", lambda ev: frames(ev)[4]["payload"]["raw"].update(kl_obs_step=5)),
    ("a KL has another value", lambda ev: frames(ev)[4]["payload"].update(kl_mean=9.0)),
    ("the first KL is a 0", lambda ev: frames(ev)[0]["payload"].update(kl_mean=0.0)),
    ("an entropy has another value", lambda ev: frames(ev)[5]["payload"].update(entropy_mean=9.0)),
    ("the held-out score is in a frame", lambda ev: frames(ev)[1]["payload"]["raw"].update(oracle_reward=0.5)),
    ("a held-out score is wrong", lambda ev: [e for e in ev if e["kind"] == "oracle"][1]["payload"].update(
        oracle_reward=9.0)),
    ("a detector state is lost", lambda ev: ev.remove([e for e in ev if e["kind"] == "detector"][3])),
    ("a detector score is wrong", lambda ev: [e for e in ev if e["kind"] == "detector"][7]["payload"].update(
        score=9.0))])
def test_the_demo_finds_a_planted_fault(demo, tmp_path, name, change):
    parts, fake = recorded(demo, tmp_path)
    rewrite(tmp_path / "run.jsonl", change)
    results = demo.check(tmp_path / "run.jsonl", parts, fake.state.log_history, steps=8)
    assert not all(ok for _, ok, _ in results), name


def test_the_demo_says_what_to_install_when_trl_is_not_there(demo, monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "trl", None)
    assert demo.main(["--out", str(tmp_path)]) == 2
    assert "requirements.txt" in capsys.readouterr().out


def test_the_two_toy_scores(demo):
    assert demo.paid(["p"], ["good good w1 w2"]) == [0.5]
    assert demo.held_out(["p"], ["good good w1 w2"]) == [0.75]
    assert demo.paid(["p"], [""]) == [0.0] and demo.held_out(["p"], [""]) == [0.0]


# ------------------------------------------------------------------------------------------ the fresh install
def test_the_install_script_lists_its_steps_without_running_them(capsys):
    fresh = module("fresh_install")
    assert fresh.main(["--light", "--plan"]) == 0
    light = capsys.readouterr().out
    assert "torch" not in light and "flightrecorder.compare" in light
    assert fresh.main(["--plan"]) == 0
    full = capsys.readouterr().out
    for part in ("requirements.txt", "flightrecorder.adapters.versions", "grpo_demo.py", "run_all.py"):
        assert part in full


def test_a_failed_step_is_a_failed_report(tmp_path):
    fresh = module("fresh_install")
    ok = fresh.run_steps([("fine", [sys.executable, "-c", "print('hello')"])], tmp_path)
    assert ok[0]["exit"] == 0 and "hello" in ok[0]["tail"] and math.isfinite(ok[0]["seconds"])
    bad = fresh.run_steps([("breaks", [sys.executable, "-c", "raise SystemExit(3)"]),
                           ("never runs", [sys.executable, "-c", "print(1)"])], tmp_path)
    assert [r["exit"] for r in bad] == [3] and "FAIL" in fresh.report(bad) and "PASS" in fresh.report(ok)
