"""The second programs against the first ones on made-up data, and that they notice a changed number."""
import json, os, subprocess, sys  # noqa: E401
import pytest

import made_up as M
import reduce_runs as D
import replay as R


def run(name, *args):
    env = {k: v for k, v in os.environ.items() if k != "ALARM_REPLAY_ON_AWS"}
    return subprocess.run([sys.executable, "-X", "utf8", "-B", str(R.HERE / name), *map(str, args)], capture_output=True, text=True, env=env)


def scored(tmp_path, data):
    (tmp_path / "inputs.json").write_text(json.dumps(data), encoding="ascii")
    R.main(["score", str(tmp_path / "inputs.json"), str(tmp_path / "out")])
    return tmp_path / "inputs.json", tmp_path / "out"


@pytest.mark.parametrize("how, result", [
    (dict(seed=41, pairs=33, saves=True, falls=(140, 181)), "HELPS"), (dict(seed=43, pairs=33), "NO USEFUL GAIN"), (dict(seed=44, pairs=20), "COUNTS ONLY"),
    (dict(seed=45, name="j5", tasks=13, pairs=4), "SECOND READING"), (dict(seed=46, name="j5", tasks=12, pairs=4), "COUNTS ONLY")])
def test_the_two_scorers_agree(tmp_path, how, result):
    a, out = scored(tmp_path, M.dataset(**how))
    r = run("check_replay.py", a, out)
    assert r.returncode == 0 and r.stdout.startswith("AGREE") and result in r.stdout


def test_a_changed_number_is_noticed(tmp_path):
    a, out = scored(tmp_path, M.dataset(45, "j5", tasks=13, pairs=4))
    o = json.loads((out / "replay.json").read_text())
    o["intervals"]["steps"]["low"] += 1e-6
    (out / "replay.json").write_text(json.dumps(o))
    assert run("check_replay.py", a, out).returncode == 1


@pytest.mark.parametrize("what", ["replication", "j5"])
def test_the_two_readers_agree(tmp_path, what):
    M.tree(tmp_path)
    D.main([what, str(tmp_path / "o")], tmp_path)
    assert run("check_inputs.py", what, tmp_path / "o", tmp_path).returncode == 0
    f = tmp_path / "o/inputs.json"
    d = json.loads(f.read_text())
    d["runs"][3]["disagree"][200] += 1e-9
    f.write_text(json.dumps(d))
    assert run("check_inputs.py", what, tmp_path / "o", tmp_path).returncode == 1


def test_neither_reader_opens_the_real_runs_here(tmp_path, monkeypatch):
    monkeypatch.delenv("ALARM_REPLAY_ON_AWS", raising=False)
    with pytest.raises(SystemExit, match="REFUSED"):
        D.main(["j5", str(tmp_path / "o")])
    r = run("check_inputs.py", "j5", tmp_path)
    assert r.returncode == 2 and "REFUSED" in r.stdout + r.stderr
