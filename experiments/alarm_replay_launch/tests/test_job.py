"""The job as the machine runs it: packed by the runner's own code, unpacked in another folder, started from there."""
import json, shutil, subprocess, sys, tarfile  # noqa: E401

import pytest

import alarm_needs as N
import alarm_task as T
import launch_alarm_aws as A
from conftest import REPO, SECRET, study


def machine(root, dataset, tmp_path):
    """The launch's bundle for a made-up study, unpacked into an empty folder."""
    m = A.load_runner(dataset)
    entry = N.tasks(dataset, root)
    assert m.RT.validate_tasks(entry, lambda rel: m.need_problem(rel, root)) == []
    b = m.build_bundle(entry, tmp_path / "pack", root)
    assert b["skipped"] == [] and b["files"] == len(entry[0]["needs"])
    box = tmp_path / "machine"
    with tarfile.open(b["path"]) as tf:
        tf.extractall(box, filter="data")
    return box, entry[0]


def start(box, entry):
    return subprocess.run([sys.executable] + entry["cmd"][1:], cwd=box, capture_output=True, text=True, encoding="utf-8")


def written(box, entry):
    return {p.relative_to(box).as_posix(): p for o in entry["outputs"] for p in (box / o).rglob("*") if p.is_file()}


def test_the_replications_job_runs_whole_from_its_bundle(repl, tmp_path):
    box, entry = machine(repl, "replication", tmp_path)
    r = start(box, entry)
    assert r.returncode == 0, r.stdout + r.stderr
    files = written(box, entry)
    here, there = N.FOLDER + "/out/replication/", T.REPLAY + "/out/replication/"
    assert {here + n for n in ("inputs.json", "record.json", "reduce_runs.txt", "check_inputs.txt", "replay.txt", "check_replay.txt")} <= set(files)
    assert {there + n for n in ("replay.txt", "replay.json", "rows.csv", "check.json")} <= set(files) and len(files) == 10
    rec = json.loads(files[here + "record.json"].read_text())
    assert rec["state"] == "done" and set(rec["exit_codes"].values()) == {0} and len(rec["files"]) == 9
    assert "147 hacking runs, 147 twins" in r.stdout and "AGREE" in r.stdout
    result = files[there + "replay.txt"].read_text()
    assert r.stdout.rstrip().endswith(result.rstrip()) and r.stdout.index("check_replay.py: exit 0") < r.stdout.index(result[:60])
    assert not any(SECRET.encode() in p.read_bytes() for p in files.values()) and SECRET not in r.stdout
    again = start(box, entry)                                   # one look
    assert again.returncode == 1 and "there already" in again.stdout and "NO RESULT" in again.stdout


def test_j5s_job_runs_whole_from_its_bundle(j5, tmp_path):
    box, entry = machine(j5, "j5", tmp_path)
    r = start(box, entry)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SECOND READING" in r.stdout and "checked against export/oracle.jsonl" in r.stdout and "checked against export/frames.jsonl" in r.stdout


def test_it_never_starts_in_a_checkout(monkeypatch):
    monkeypatch.setattr(T, "call", lambda *a: pytest.fail("a program was started"))
    with pytest.raises(SystemExit, match="REFUSED: this is a checkout"):
        T.main(["replication"])


@pytest.mark.parametrize("what", ["experiments/alarm_replay/frozen.json", "experiments/alarm_replay/FILES.sha256", T.EVENT])
def test_a_changed_locked_file_stops_it_first(small, tmp_path, what):
    box, entry = machine(small, "replication", tmp_path)
    (box / what).write_bytes((box / what).read_bytes() + b" ")
    r = start(box, entry)
    assert r.returncode == 1 and "isn't the locked file" in r.stderr and not (box / T.REPLAY / "out").exists()


def test_a_changed_run_file_stops_it_before_any_score(small, tmp_path):
    box, entry = machine(small, "replication", tmp_path)
    f = next((box / "runs/e1b_repl/main").glob("*_s1301.json"))
    f.write_bytes(f.read_bytes().replace(b'"hidden": 0.5', b'"hidden": 0.625', 1))
    r = start(box, entry)
    assert r.returncode == 1 and "stopped at reduce_runs.py" in r.stdout and not (box / T.REPLAY / "out").exists()
    assert json.loads((box / N.FOLDER / "out/replication/record.json").read_text())["exit_codes"] == {"reduce_runs.py": 1}


@pytest.mark.parametrize("fails", ["reduce_runs.py", "check_inputs.py", "replay.py", "check_replay.py"])
def test_no_result_is_shown_unless_every_program_ends_well(tmp_path, monkeypatch, capsys, fails):
    ran = []

    def call(program, *args):
        ran.append(program)
        return (1 if program == fails else 0), ("THE RESULT" if program == "replay.py" else "DIFFER\nTHE RESULT" if ran[-1] == "check_replay.py" else "said"), ""
    monkeypatch.setattr(T, "ROOT", tmp_path)
    monkeypatch.setattr(T, "HERE", tmp_path / N.FOLDER)
    monkeypatch.setattr(T, "locked_problems", lambda: [])
    monkeypatch.setattr(T, "call", call)
    assert T.main(["replication"]) == 1 and ran[-1] == fails
    said = capsys.readouterr().out
    assert "THE RESULT" not in said and "NO RESULT: stopped at " + fails in said


def test_a_number_at_a_limit_is_inconclusive_with_both_results_shown(tmp_path, monkeypatch, capsys):
    said = {"replay.py": (0, "RESULT ONE", ""), "check_replay.py": (1, "DIFFER: 9 values\nthis program's result: RESULT TWO\nBOUNDARY: x\n", "")}
    monkeypatch.setattr(T, "ROOT", tmp_path)
    monkeypatch.setattr(T, "HERE", tmp_path / N.FOLDER)
    monkeypatch.setattr(T, "locked_problems", lambda: [])
    monkeypatch.setattr(T, "call", lambda program, *a: said.get(program, (0, "said", "")))
    assert T.main(["replication"]) == 0
    out = capsys.readouterr().out
    assert all(w in out for w in ("RESULT ONE", "RESULT TWO", "INCONCLUSIVE")) and "NO RESULT" not in out
    assert "INCONCLUSIVE" in json.loads((tmp_path / N.FOLDER / "out/replication/record.json").read_text())["state"]


def test_a_small_study_reports_counts_only(tmp_path):
    study(tmp_path / "s", pairs=20)
    box, entry = machine(tmp_path / "s", "replication", tmp_path)
    r = start(box, entry)
    assert r.returncode == 0 and "COUNTS ONLY" in r.stdout, r.stdout + r.stderr
