"""Cases 10 and 11 of the live trainer test (README.md), and one extra test that isn't one of the 11."""
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import live


def test_case_10_the_trainer_refuses_auto_find_batch_size(tmp_path, capsys):
    """The restart can't happen: this version of the trainer won't take the setting (README.md, "Case 10")."""
    with pytest.raises(ValueError, match="auto_find_batch_size") as e:
        live.make_trainer(tmp_path, live.score, [], auto_find_batch_size=True)
    with capsys.disabled():
        print("\n[live] case 10: CAN'T HAPPEN HERE. The trainer says: %s" % str(e.value)[:300])


def test_case_11_two_processes(tmp_path, capsys):
    live.make_model(tmp_path / "model")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ps, logs = [], []
    for rank in range(2):
        env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
                   MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), PYTHONPATH=os.getcwd(), ACCELERATE_USE_CPU="true")
        if sys.platform == "linux":
            env["GLOO_SOCKET_IFNAME"] = "lo"
        logs.append(open(tmp_path / ("rank%d.log" % rank), "w+", encoding="utf-8"))
        ps.append(subprocess.Popen([sys.executable, "-B", str(Path(live.__file__)), str(tmp_path)], env=env,
                                   stdout=logs[-1], stderr=subprocess.STDOUT))
    try:
        rcs = [p.wait(timeout=300) for p in ps]
    finally:
        for p in ps:
            if p.poll() is None:
                p.kill()
                p.wait()
        for rank, f in enumerate(logs):
            f.seek(0)
            print("---- process %d\n%s" % (rank, f.read()[-6000:]))
            f.close()
    assert rcs == [0, 0]
    ranks = [json.loads((tmp_path / ("rank%d.json" % r)).read_text(encoding="ascii")) for r in range(2)]
    assert [r["world"] for r in ranks] == [2, 2]
    truth = live.merge([r["truth"] for r in ranks])
    bad, n = live.check(ranks[0]["frames"], ranks[0]["records"], truth)
    with capsys.disabled():
        print("\n[live] case 11: %s; compared %s; each process scored %d, and each joined batch holds %d" % (
            "SAME AS THE TRAINER" if not bad else "%d DIFFERENCES" % len(bad), json.dumps(n),
            len(ranks[0]["truth"]["calls"][0]["completions"]), len(truth["calls"][0]["rewards"])))
    assert bad + live.power(truth) == []
    assert ranks[1]["frames"] == ranks[1]["records"] == [], "only the first process records"
    assert {len(c["rewards"]) for c in truth["calls"]} == {4} and n["frames"] == 5


def test_extra_a_second_training_with_one_trainer(tmp_path, capsys):
    """Not one of the 11. The used callback is refused, and a new one on the old coordinator records run 2."""
    from flightrecorder.adapters.trl_v2 import FlightRecorderCallbackV2, RecordingError
    a, b = live.run(tmp_path, max_steps=4), live.Recorded()
    frames, calls, used = len(a.frames()), len(a.truth.calls), len(a.truth.used)
    with pytest.raises(RecordingError, match="already recorded a run") as e:
        a.trainer.train()
    assert (len(a.frames()), len(a.truth.calls)) == (frames, calls), "the refused run trained or recorded something"
    a.trainer.remove_callback(a.callbacks[-1])
    a.trainer.add_callback(FlightRecorderCallbackV2(b.callbacks[-1].recorder, a.coord, group_size=live.GROUP,
                                                    collector=b.raw))
    a.trainer.train()
    truth = {"calls": a.truth.calls[calls:], "used": a.truth.used[used:]}
    bad, n = live.check(b.frames(), b.records(), truth)
    with capsys.disabled():
        print("\n[live] EXTRA, train() again with the same callback: refused with %r" % str(e.value))
        print("[live] EXTRA, then with a new callback: %s; compared %s" % (
            "SAME AS THE TRAINER" if not bad else "%d DIFFERENCES" % len(bad), json.dumps(n)))
    assert bad + live.power(truth) == [] and len(a.frames()) == frames
