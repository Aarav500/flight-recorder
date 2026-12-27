"""The launcher records with version 2, and version 1 is still there for repeating the June 2026 runs."""
import dataclasses
import json
import os

import pytest

from .test_trl_adapter_v2 import train
from flightrecorder.adapters.trl import FlightRecorderCallback
from flightrecorder.adapters.trl_v2 import FlightRecorderCallbackV2
from flightrecorder.detector.contraction_tube import ContractionTubeDetector
from flightrecorder.detector.contraction_tube_v2 import ContractionTubeDetectorV2
from flightrecorder.repro.integrity import check1_callback_captures
from flightrecorder.repro.trl_grpo_qwen import build_config, emit_integrity_report, main, make_components


def components(tmp_path, **kw):
    comp = make_components(dataclasses.replace(build_config("shakeout", out_dir=str(tmp_path)), **kw))
    comp["recorder"].close()
    return comp


def test_version_2_is_the_default_and_version_1_can_be_asked_for(tmp_path):
    new, old = components(tmp_path), components(tmp_path, recording="v1")
    assert type(new["callback"]) is FlightRecorderCallbackV2
    assert type(new["recorder"].detector) is ContractionTubeDetectorV2
    assert type(old["callback"]) is FlightRecorderCallback
    assert type(old["recorder"].detector) is ContractionTubeDetector
    assert vars(new["recorder"].detector)["warmup"] == vars(old["recorder"].detector)["warmup"] == 30
    with pytest.raises(ValueError, match="v3"):
        components(tmp_path, recording="v3")


def test_the_command_line_takes_the_version(tmp_path, capsys):
    assert main(["--dry-run", "--out", str(tmp_path)]) == 0
    assert "recording=v2" in capsys.readouterr().out
    assert main(["--dry-run", "--out", str(tmp_path), "--recording", "v1"]) == 0
    assert "recording=v1" in capsys.readouterr().out


def test_only_the_first_process_opens_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    assert not os.path.exists(components(tmp_path)["artifact"])
    monkeypatch.setenv("RANK", "0")
    assert os.path.exists(components(tmp_path)["artifact"])


def test_the_first_step_may_lack_kl_and_no_other_may():
    records = train(steps=12).records
    assert check1_callback_captures(records).passed
    gap = train(steps=12, row=lambda ups: {"kl": float("nan") if 5 in ups else 0.1 * ups[0],
                                           "entropy": ups[0]}).records
    assert not check1_callback_captures(gap).passed


def test_the_report_replays_the_version_that_recorded(tmp_path, capsys):
    config = dataclasses.replace(build_config("benign", out_dir=str(tmp_path)), steps=60)
    emit_integrity_report(train(steps=60).records, config, "none")
    out = capsys.readouterr().out
    assert "first step with a score:  41" in out         # drift exists from step 21, and it needs 20 values of it
    emit_integrity_report(train(steps=12).records, config, "none")
    assert "no step had a score: unavailable: warm-up" in capsys.readouterr().out


def test_the_dashboard_opens_a_file_with_missing_values(tmp_path):
    """JSON has no NaN. The page reads the text "NaN" as a gap, and it would read null as 0."""
    client = pytest.importorskip("fastapi.testclient").TestClient
    from flightrecorder.server.app import create_app

    def strict(text):
        return json.loads(text, parse_constant=lambda name: pytest.fail(name + " isn't JSON"))
    row = {"step": 1, "kl_accel": float("nan"), "adv_var": float("inf"), "kl_mean": 0.5, "raw": {"kl_missing": 1.0}}
    (tmp_path / "r.jsonl").write_text(json.dumps({"kind": "frame", "step": 1, "payload": row, "ts": 0.0}) + "\n",
                                      encoding="utf-8")
    want = {"step": 1, "kl_accel": "NaN", "adv_var": "Infinity", "kl_mean": 0.5, "raw": {"kl_missing": 1.0}}
    c = client(create_app(str(tmp_path)), raise_server_exceptions=False)
    page = c.get("/api/runs/r")
    assert page.status_code == 200 and strict(page.text)[0]["payload"] == want
    with c.websocket_connect("/api/runs/r/live?speed=1000") as live:
        assert strict(live.receive_text())["payload"] == want
