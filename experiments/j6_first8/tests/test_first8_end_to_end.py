"""The whole way on made-up raw files of all 48 runs, which C's own logging code wrote: the launch, the job with a
made-up judge, the instance's files, the collection, and then the joint j6_analysis.py's own reader, beside a C.jsonl
that its own j6_reduce.py cut from the same files. Skipped only when J6_RHOB_DIR names no copy of that code."""
import importlib
import json
import sys

import pytest

import first8_job as Q
import j6_safety as S
import launch_first8_aws as L
import synth_j6
from first8_world import MAIN, SUBMIT, World


@pytest.fixture(scope="module")
def raws(raw_files):
    """{run id: bytes} of the 48. One run a task is made whole, and the other seeds are that file under their own name
    and seed, so every file has its own hash. Runs that differ in their texts are in test_first8_job.py."""
    out = {}
    for k in (0, 16, 32):
        path, first = raw_files(k)
        text = path.read_text()
        assert text.count(first.run_id) == 1 and text.count('"seed": 300,') == 1
        for run in MAIN[k:k + 16]:
            out[run.run_id] = text.replace(first.run_id, run.run_id).replace(
                '"seed": 300,', '"seed": %d,' % run.seed).encode()
    assert len({S.sha256(b) for b in out.values()}) == 48
    return out


@pytest.fixture(scope="module")
def joint(rhob_dir):
    sys.path.insert(0, str(rhob_dir))
    try:
        return tuple(importlib.import_module(n) for n in ("j6_analysis", "j6_reduce", "test_j6"))
    finally:
        sys.path.remove(str(rhob_dir))


def scored(world, judge):
    """What the job leaves for the runs the launcher baked in, with a made-up judge."""
    data, runs = world.job()
    out = world.state / "made_up_result.json"
    Q.rescore(runs, S.s3_uri("").rstrip("/"), dict.fromkeys(Q.RAW_TASKS, "p"), judge.score, lambda n: None, str(out),
              {"judge": "made up", "job_sha256": S.sha256(data)},
              get=lambda uri: world.cloud.objects[uri.split("/", 3)[3]])
    result = out.read_bytes()
    out.unlink()
    return result


def lived(world, judge):
    """Launch, job, instance's end, collection."""
    assert world.run(*SUBMIT)[0] == 0
    world.ends(scored(world, judge))
    world.later(3)
    rc, text = world.run("--collect")
    assert rc == 0
    return text


def test_the_analysis_takes_the_file(tmp_path, monkeypatch, capsys, raws, joint):
    an, reduce_, theirs = joint
    gone = {MAIN[40].run_id: "failed twice"}
    world = World(tmp_path, monkeypatch, capsys, files=raws, missing=gone)
    assert lived(world, synth_j6.Judge(11)) == "first8: finished\n"
    c_file = tmp_path / "C.jsonl"
    with open(c_file, "w", encoding="ascii", newline="\n") as f:
        for run in MAIN:
            if run.run_id not in gone:
                raw = tmp_path / "raw.json"
                raw.write_bytes(raws[run.run_id])
                f.write(json.dumps(reduce_.reduce_run(*reduce_.load(raw)), sort_keys=True) + "\n")
    rows, c = an.read(world.state / "FIRST8.jsonl"), an.read(c_file)
    base = theirs.world(0.0)[0]
    an.check_rows(base, c, rows)
    C = an.by_unit(c, "C")
    got = an.unfiltered(rows, an.by_unit(base, "H"), an.by_unit(base, "G"), C)
    assert got["runs_not_scored"] == [] and len(rows) == len(C) == 47
    n = sum(s == 8 for r in c for s in r["steps"]["n_draws"])
    assert n > 47 and got["rescoring_check"] == {"steps_with_the_same_8_rows": n, "equal": n, "largest_gap": 0}

    # what README.md says of a run without a line and of a line without a run
    less = an.unfiltered(rows[1:], an.by_unit(base, "H"), an.by_unit(base, "G"), C)
    assert less["runs_not_scored"] == [(rows[0]["task"], rows[0]["seed"])]
    with pytest.raises(an.NotThisAnalysis):
        an.unfiltered(rows, an.by_unit(base, "H"), an.by_unit(base, "G"),
                      {u: r for u, r in C.items() if u != (rows[0]["task"], rows[0]["seed"])})
    float16 = json.loads((world.state / "FLOAT16.json").read_bytes())
    assert float16["rewards"] + float16["none_fill_rows"] == 47 * 3200 and float16["runs"] == 47
    assert float16["none_fill_rows"] == sum(x is None for r in raws if r not in gone for d in json.loads(
        raws[r])["completions"] for x in d["reward"])


def test_a_judge_that_gives_other_scores_at_step_0(tmp_path, monkeypatch, capsys, raws):
    world = World(tmp_path, monkeypatch, capsys, files=raws)
    assert lived(world, synth_j6.Judge(12)) == "first8: finished\n%s\n" % L.LOOK_TEXT
    checks = json.loads((world.state / "CHECKS.json").read_bytes())
    assert checks["step0"] == {"compared": 48, "differ": [r.run_id for r in MAIN]}
    assert (world.state / "FIRST8.jsonl").read_bytes().count(b"\n") == 48
