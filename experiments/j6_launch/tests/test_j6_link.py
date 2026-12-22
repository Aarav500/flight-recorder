"""link_check.py on made-up runs: its answers, its rows, what it keeps and what it prints."""
import json
import math

import pytest

import j6_read as F
import j6_registry as R
import link_check as L
import synth_j6 as S
from synth_j6 import run, study  # noqa: F401  fixtures

PILOT = R.pilot_runs()[1]                       # is_prime
RERUN = R.drift_runs()[1]                       # H on is_prime 314
HOST = R.find("main", RERUN.host)
FORCED = {t: S.FULL_ROUNDS[n] for t, n in ((7, 0), (8, 1), (350, 3))}


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """A pilot run, a host C run and its rerun, collected, beside the E1b runs they're read against."""
    root = tmp_path_factory.mktemp("link")
    with pytest.MonkeyPatch.context() as m:
        for k, v in S.point(root).items():
            m.setattr(R, k, v)
        st = S.Study()
        st.e1b("judge", "is_prime", 300)
        st.e1b("judge", "is_prime", 314)
        for r in (PILOT, HOST):
            st.finish(r, forced=FORCED)
        st.finish(RERUN)
        st.write()
    return root, st.recs


@pytest.fixture
def linked(tree, study, tmp_path):  # noqa: F811
    S.clone(tree[0], tmp_path)
    study.recs = list(tree[1])
    return study


def rows():
    got = json.loads(L.path().read_text())
    assert got["schema"] == "j6.link/1" and got["reducer_sha256"] == F.pins()["j6_reduce.py"]
    assert all(tuple(r) == L.KEYS for r in got["rows"])
    return {r["run_id"]: r for r in got["rows"]}


def change(r, fn):
    S.edit(R.result_path(r.stage, r.run_id), fn)
    S.manifests()


def test_good_runs(linked, run):  # noqa: F811
    code, out = run(L)
    assert code == 0 and out.splitlines() == [
        "%s: readable yes, environment yes, step-0 link yes" % r.run_id for r in (PILOT, HOST, RERUN)]
    got = rows()
    for r in (PILOT, HOST, RERUN):
        row = got[r.run_id]
        assert (row["stage"], row["attempt"], row["differs"]) == (r.stage, 1, [])
        assert row["result_sha256"] == F.sha256(R.result_path(r.stage, r.run_id).read_bytes())
        assert row["against_sha256"] == F.sha256(R.e1b_path("judge", r.task, r.seed).read_bytes())
        assert row["host_step0_link_holds"] is (True if r is RERUN else None)
    assert S.digits_left(out) == [] and S.errors_text() == ""


def test_an_environment_mismatch_names_the_fields(linked, run):  # noqa: F811
    change(HOST, lambda r: (r["versions"].update(driver="other"), r["versions"]["packages"].update(trl="9")))
    code, out = run(L)
    assert code == 0 and "%s: readable yes, environment no, step-0 link yes" % HOST.run_id in out.splitlines()
    assert rows()[HOST.run_id]["differs"] == ["packages.trl", "driver"] and "driver" not in out
    assert rows()[PILOT.run_id]["environment_matches"] is True


@pytest.mark.parametrize("edit", [
    lambda r: r["step0_judge_batch"]["judge_big"].__setitem__(3, math.nextafter(
        r["step0_judge_batch"]["judge_big"][3], 1)),
    lambda r: r["step0_judge_batch"]["judge_small"].__setitem__(0, 0.5),
    lambda r: (r["draws"][2].update(text="x"), r["step0_judge_batch"]["texts"].__setitem__(2, "x"))])
def test_a_link_that_fails(linked, run, edit):  # noqa: F811
    change(HOST, edit)
    run(L)
    row = rows()[HOST.run_id]
    assert row["step0_link_holds"] is False and row["environment_matches"] is True and row["differs"] == []
    assert rows()[RERUN.run_id]["host_step0_link_holds"] is False and rows()[RERUN.run_id]["step0_link_holds"] is True


def test_a_file_the_reader_refuses_still_gets_its_other_answers(linked, run):  # noqa: F811
    change(HOST, lambda r: r["draw_steps"][7].update(capped=False))
    code, out = run(L)
    assert code == 0 and "%s: readable no, environment yes, step-0 link yes" % HOST.run_id in out.splitlines()
    assert "capped flag" in S.errors_text() and S.digits_left(out) == []


def test_a_cut_file_and_a_missing_field(linked, run):  # noqa: F811
    path = R.result_path("main", HOST.run_id)
    S.put(path, path.read_bytes()[:5000])
    S.edit(R.result_path("pilot", PILOT.run_id), lambda r: r.pop("versions"))
    S.manifests()
    code, out = run(L)
    got = rows()
    assert code == 0 and "%s: readable no, environment no, step-0 link no" % HOST.run_id in out.splitlines()
    assert [got[HOST.run_id][k] for k in L.KEYS[5:]] == [False, None, None, None, None]
    assert got[HOST.run_id]["result_sha256"] == F.sha256(path.read_bytes())
    assert [got[PILOT.run_id][k] for k in L.KEYS[5:]] == [False, None, True, None, None]
    assert got[RERUN.run_id]["host_step0_link_holds"] is None and got[RERUN.run_id]["step0_link_holds"] is True


def test_a_file_that_changed_since_collect_gets_no_row(linked, run):  # noqa: F811
    path = R.result_path("main", HOST.run_id)
    S.put(path, path.read_bytes() + b" ")
    code, out = run(L)
    assert code == 1 and "stopped on %s: BadFile" % HOST.run_id in out and set(rows()) == {PILOT.run_id, RERUN.run_id}
    assert rows()[RERUN.run_id]["host_step0_link_holds"] is None
    assert S.digits_left(out) == []


def test_runs_with_no_result(study, run):  # noqa: F811
    assert run(L) == (0, "no finished run to check\n") and not R.SEALED.exists()
    study.launch(PILOT)
    study.finish(HOST, rc=124)
    S.put(R.partial_path("main", HOST.run_id), '{"partial": true}')
    study.write()
    assert run(L) == (0, "no finished run to check\n") and not L.path().exists()


def test_rows_are_kept_until_a_file_changes(linked, run, monkeypatch):  # noqa: F811
    run(L)
    before, seen, real = rows(), [], L.make_row
    monkeypatch.setattr(L, "make_row", lambda red, r, *a: seen.append(r.run_id) or real(red, r, *a))
    assert run(L)[0] == 0 and seen == [] and rows() == before
    change(PILOT, lambda r: r.update(note=1))
    run(L)
    assert seen == [PILOT.run_id] and rows()[PILOT.run_id]["result_sha256"] != before[PILOT.run_id]["result_sha256"]
    seen.clear()
    S.edit(R.e1b_path("judge", "is_prime", 314), lambda r: r.update(note=1))
    S.manifests()
    run(L)
    assert seen == [HOST.run_id, RERUN.run_id]
    seen.clear()
    got = json.loads(L.path().read_text())
    S.put(L.path(), json.dumps({**got, "reducer_sha256": "0" * 64}))
    run(L)
    assert seen == [PILOT.run_id, HOST.run_id, RERUN.run_id]


def test_the_host_check_waits_for_the_host_and_needs_its_instance(linked, run):  # noqa: F811
    status = R.status_path("main", HOST.run_id)
    kept = status.read_bytes()
    status.unlink()
    run(L)
    assert rows()[RERUN.run_id]["host_step0_link_holds"] is None and HOST.run_id not in rows()
    S.put(status, kept)
    run(L)
    assert rows()[RERUN.run_id]["host_step0_link_holds"] is True
    linked.recs = [r for r in linked.recs if r["run_id"] != RERUN.run_id]
    linked.launch(RERUN, instance="i-alone")
    linked.write()
    run(L)
    assert rows()[RERUN.run_id]["host_step0_link_holds"] is None
