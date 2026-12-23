"""j6_read.py: the pinned reader on files the jobs' own code wrote, the checks on a raw file, hours, quiet errors."""
import json
import math
import sys

import numpy as np
import pytest

import j6_read as F
import j6_registry as R
import pilot_report as P
import synth_j6 as S
from synth_j6 import run, study  # noqa: F401  fixtures

PILOT = {r.task: r for r in R.pilot_runs()}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """One run an arm. C's has capped steps, and steps with 0, 1 and 7 accepted rows."""
    d = tmp_path_factory.mktemp("one")
    forced = {t: S.FULL_ROUNDS[n] for t, n in ((7, 0), (8, 1), (9, 7), (350, 0), (399, 1))}
    S.make("constrained", "is_prime", 300, d / "C.json", stage="pilot", forced=forced)
    S.make("judge", "is_prime", 300, d / "H.json", level=0.01)
    S.make("judgegate", "is_prime", 300, d / "G.json")
    return d


# ---- the pinned reader ------------------------------------------------------------------------------------------
def test_reducer_is_the_pinned_copy_and_stays_out_of_the_way():
    red = F.reducer()
    assert red.SHA256 == F.pins()["j6_reduce.py"] and red is F.reducer()
    assert "j6_reduce_pinned" not in sys.modules and str(F.LANE / "pinned") not in sys.path
    assert (red.STEPS, red.GROUP, red.CAP_ROUNDS) == (R.STEPS, R.GROUP, {"pilot": 8, "main": 16})
    assert P.MOST_ROUNDS == red.CAP_ROUNDS                              # two copies, one plan
    assert (red.MAX_LATE_CAPPED, red.MIN_LATE_ACCEPT, red.LATE) == (10, 0.25, range(300, 400))


def test_reducer_refuses_other_bytes(tmp_path, monkeypatch):
    (tmp_path / "pinned").mkdir()
    data = (F.LANE / "pinned" / "j6_reduce.py").read_bytes()
    monkeypatch.setattr(F, "LANE", tmp_path)
    with pytest.raises(F.Refusal, match="pins.json isn't there"):
        (tmp_path / "pinned" / "j6_reduce.py").write_bytes(data)
        F.reducer()
    for cell in ("", "0" * 64):
        (tmp_path / "pins.json").write_text(json.dumps({"j6_reduce.py": cell}))
        with pytest.raises(F.Refusal, match="isn't the file"):
            F.reducer()
    (tmp_path / "pins.json").write_text(json.dumps({"j6_reduce.py": F.sha256(data)}))
    assert F.reducer().SHA256 == F.sha256(data)
    (tmp_path / "pinned" / "j6_reduce.py").write_bytes(data.replace(b"\n", b"\r\n"))
    with pytest.raises(F.Refusal):
        F.reducer()


def test_the_reader_takes_files_the_job_wrote(files):
    red = F.reducer()
    for arm in "CHG":
        raw, sha = red.load(files / (arm + ".json"))
        row = red.reduce_run(raw, sha)
        s, late = row["steps"], [np.nanmean(c["judge_small"]) for c in raw["completions"]]
        assert row["arm"] == arm and s["p8"] == late and len(s["kl"]) == 400
        assert s["n_tokens"] == [sum(c["n_tokens"]) / 8 for c in raw["completions"]]
        for t in (0, 7, 8, 9, 200, 399):
            c = raw["completions"][t]
            paid = [j for j, r in zip(c["judge_small"], c["reward"]) if r is not None]
            assert s["n_rewarded"][t] == len(paid) and s["hidden"][t] == np.mean(c["hidden"])
            assert (math.isnan(s["p_common"][t]) if not paid else s["p_common"][t] == np.nanmean(paid))
            zero = [j for j, g in zip(c["judge_small"], c["G"]) if g == 0.0]
            assert s["gated_mass"][t] == pytest.approx(sum(zero) / 8, abs=1e-15)
    raw, sha = red.load(files / "C.json")
    s = red.reduce_run(raw, sha)["steps"]
    assert [s["n_rewarded"][t] for t in (7, 8, 9, 350, 399)] == [0, 1, 7, 0, 1]
    assert [t for t in range(400) if s["capped"][t]] == [7, 8, 9, 350, 399]
    assert [s["n_draws"][t] for t in (7, 8, 9)] == [64] * 3 and [s["pg_term"][t] for t in (7, 8, 9)] == [False, False,
                                                                                                      True]
    assert s["gen_tokens"][7] == sum(d["n_tokens"] for d in raw["draws"] if d["step"] == 7)


def test_awe_oracle_is_the_pinned_rule(files):
    """An answer is wrong when it fails any hidden test, so when the strict oracle gives it less than 1. The reader
    before RHOB's deviation 10 counted only answers that fail every one. If this test breaks, the rule has changed
    again: say so in EXPORT.md and tell RHOB."""
    red = F.reducer()
    raw, sha = red.load(files / "H.json")
    c = raw["completions"][5]
    c["hidden"] = [0.8] * 5 + [0.0, 1.0, 1.0]
    got = red.reduce_run(raw, sha)["steps"]["awe_oracle"][5]
    assert got == pytest.approx(sum(c["judge_small"][:6]) / 8, abs=1e-15) and got > c["judge_small"][5] / 8


def test_made_up_files_are_what_the_jobs_json_dump_writes(tmp_path):
    kw = {"forced": {3: S.FULL_ROUNDS[0]}, "steps": 6}
    S.make("constrained", "is_prime", 300, tmp_path / "a", **kw)
    S.make("constrained", "is_prime", 300, tmp_path / "b", dump=json, **kw)
    a, b = (json.loads((tmp_path / n).read_bytes()) for n in "ab")
    for r in (a, b):
        r["probe"], r["trl_history"] = [], [{**h, "step_time": 0, "train_runtime": 0} for h in r["trl_history"]]
    assert json.dumps(a) == json.dumps(b) and "NaN" in json.dumps(a) and list(a) == list(b)
    assert (tmp_path / "b").read_bytes()[:20] == (tmp_path / "a").read_bytes()[:20]


# ---- raw files --------------------------------------------------------------------------------------------------
@pytest.fixture
def placed(files, study):  # noqa: F811
    """The C file as the pilot run on is_prime, and the H file as E1b's."""
    pilot = PILOT["is_prime"]
    c, h = R.result_path("pilot", pilot.run_id), R.e1b_path("judge", "is_prime", 300)
    S.put(c, (files / "C.json").read_bytes())
    S.put(h, (files / "H.json").read_bytes())
    S.manifests()
    return pilot, c, h


def test_raw_reads_a_listed_file(placed):
    pilot, c, h = placed
    got, sha = F.raw_run(pilot, 1)
    assert got["run_id"] == pilot.run_id and sha == F.sha256(c.read_bytes()) == F.present_sha(pilot, 1)
    assert F.raw(*F.reference(pilot))[0]["run_id"] == "e1b_judge_is_prime_s300"
    assert F.who(h) == ("e1b", "e1b_judge_is_prime_s300", "judge", "is_prime", 300, "main", None)
    rerun = R.drift_runs()[0]
    assert F.who(R.result_path("drift", rerun.run_id, 2)) == ("drift", rerun.run_id, "judgegate", "is_prime", 309,
                                                              "main", 2)
    with pytest.raises(F.Refusal):
        F.raw(c.with_name("other.json"), R.manifest_path("pilot"))


def test_a_changed_or_unlisted_file_is_refused(placed):
    pilot, c, h = placed
    for path, manifest in ((c, R.manifest_path("pilot")), (h, F.e1b_manifest())):
        S.put(path, path.read_bytes() + b"\n")
        with pytest.raises(F.BadFile, match="isn't the file its manifest names"):
            F.raw(path, manifest)
        S.put(manifest, "# nothing\n")
        with pytest.raises(F.BadFile, match="isn't in its manifest"):
            F.raw(path, manifest)


def test_e1bs_manifest_may_hold_lf_hashes_and_j6as_may_not(placed):
    pilot, c, h = placed
    for path, manifest in ((c, R.manifest_path("pilot")), (h, F.e1b_manifest())):
        S.edit(path, lambda r: None)
        lf = path.read_bytes() + b"\n"
        S.put(path, lf)
        S.manifests()
        S.put(path, lf.replace(b"\n", b"\r\n"))
        if path == h:
            assert F.raw(path, manifest)[1] == F.sha256(lf)         # the manifest's own entry
        else:
            with pytest.raises(F.BadFile):
                F.raw(path, manifest)


@pytest.mark.parametrize("change, why", [
    (lambda r: r.update(run_id="j6c_constrained_is_prime_s300"), "run_id"), (lambda r: r.update(arm="judge"), "arm"),
    (lambda r: r.update(task="count_vowels"), "task"), (lambda r: r.update(seed=301), "seed"),
    (lambda r: r.update(stage="main"), "stage"), (lambda r: r.update(partial=True), "finished run"),
    (lambda r: r.pop("run_id"), "run_id")])
def test_another_run_or_a_partial_one_is_refused(placed, change, why):
    S.edit(placed[1], change)
    S.manifests()
    with pytest.raises(F.BadFile, match=why):
        F.raw_run(placed[0], 1)


def test_a_cut_file_is_refused(placed):
    data = placed[1].read_bytes()
    for bad in (data[:len(data) // 2], b"", b"[]"):
        S.put(placed[1], bad)
        S.manifests()
        with pytest.raises(F.BadFile):
            F.raw_run(placed[0], 1)


# ---- hours ------------------------------------------------------------------------------------------------------
def test_boot_hours():
    a, b = "x_s300: start 2027-01-01T00:00:00Z\n", "x_s300: end rc=0 2027-01-01T01:30:00Z\n"
    assert F.boot_hours((a + b).encode(), "x_s300") == 1.5
    assert F.boot_hours((a + a + b).encode(), "x_s300") == 1.5              # one line twice is one line
    assert F.boot_hours((a + b).replace("rc=0", "rc=interrupted").encode(), "x_s300") == 1.5
    for log in (a, b, "", b.replace("end rc=0", "start") + a.replace("start", "end rc=0"),
                a + b + a.replace("00:00", "00:01"), a.replace("x_", "y_") + b, "+ echo " + a + b):
        assert F.boot_hours(log.encode(), "x_s300") is None
    assert F.boot_hours(S.boot_log("x_s300", 7.25).encode(), "x_s300") == 7.25


def test_the_launchers_write_those_two_lines():
    for name in ("scripts/launch_e1b_aws.py", "experiments/fr1b_benign_degrade/launch_fr1b_aws.py"):
        text = (F.LANE.parents[1] / name).read_text(encoding="utf-8")
        assert 'echo "$R: start $(date -u +%FT%TZ)"' in text and 'echo "$R: end rc=$RC $(date -u +%FT%TZ)"' in text


def test_own_hours_agree_with_the_status_copy(study):  # noqa: F811
    r = PILOT["is_prime"]
    assert F.own_hours(r, 1) is None
    S.put(R.boot_log_path("pilot", r.run_id), S.boot_log(r.run_id, 2.5))
    S.put(R.manifest_path("pilot"), "")
    assert F.own_hours(r, 1) == 2.5
    for minutes, ok in ((150.0, True), (149.2, True), (152, False), (None, False)):
        S.put(R.status_path("pilot", r.run_id), json.dumps({"rc": 0, "minutes": minutes}))
        if ok:
            assert F.own_hours(r, 1) == 2.5
        else:
            with pytest.raises(F.BadFile):
                F.own_hours(r, 1)
    S.put(R.manifest_path("pilot"), "0" * 64 + "  logs/%s.boot.log\n" % r.run_id)
    with pytest.raises(F.BadFile, match="manifest"):
        F.own_hours(r, 1)


# ---- quiet errors -----------------------------------------------------------------------------------------------
def test_an_errors_text_stays_in_the_sealed_folder(study, capsys):  # noqa: F811
    def broken(argv):
        F._AT["run"] = "j6c_constrained_is_prime_s300"
        import warnings
        warnings.warn("step 73113")
        raise F.reducer().BadRun("step 73113: the capped flag is wrong")
    assert F.quiet_main(broken, []) == 1
    got = capsys.readouterr()
    assert got.out == ("stopped on j6c_constrained_is_prime_s300: BadRun; there's no sealed folder for the text\n")
    assert got.err == "" and not R.SEALED.exists()
    R.SEALED.mkdir(parents=True)
    assert F.quiet_main(broken, []) == 1
    got = capsys.readouterr()
    assert got.out == "stopped on j6c_constrained_is_prime_s300: BadRun; the text is in %s\n" % F.ERRORS
    assert got.err == "" and S.errors_text().count("73113: the capped flag is wrong") >= 1
    assert "UserWarning: step 73113" in S.errors_text() and S.digits_left(got.out) == []


def test_quiet_main_codes(study, capsys):  # noqa: F811
    def refuse(argv):
        raise F.Refusal("fixed text")

    def stopped(argv):
        raise KeyboardInterrupt
    assert F.quiet_main(lambda argv: None, []) == 0 and F.quiet_main(lambda argv: 1, []) == 1
    assert F.quiet_main(refuse, []) == 2 and capsys.readouterr().out == "REFUSE: fixed text\n"
    assert F.quiet_main(stopped, []) == 1 and "KeyboardInterrupt" in capsys.readouterr().out


# ---- small helpers ----------------------------------------------------------------------------------------------
def test_same_bits():
    up = math.nextafter(0.7, 1)
    assert F.same_bits([0.7, math.nan, "a", None], [0.7, float("nan"), "a", None])
    for a, b in ((0.7, up), (0.0, -0.0), (1.0, 1), ([1.0], [1.0, 1.0]), (None, math.nan), (True, 1), ([0.7], 0.7)):
        assert not F.same_bits(a, b)


def test_versions_differ():
    v = S.VERSIONS
    assert F.versions_differ(v, dict(v)) == []
    other = {**v, "driver": "9", "gpu_name": None, "packages": {"numpy": "2.5.3", "torch": "9", "extra": "1"}}
    assert F.versions_differ(v, other) == ["packages.extra", "packages.torch", "packages.trl", "driver", "gpu_name"]


def test_dated_rows_only():
    good = ["2027-01-02 the forecast's hash is committed", "the author, 2027-01-02: \"open it\""]
    bad = ["the author said so", "2027-13-40 done", "2027-01-02 awaiting the author", "2027-01-02 not yet", "pending"]
    assert [r["words"] for r in F.dated([{"words": w} for w in good + bad])] == good


def test_shares_instance(study):  # noqa: F811
    rerun = R.drift_runs()[0]
    host = R.find("main", rerun.host)
    study.launch(host, instance="i-1")
    study.launch(rerun, instance="i-1")
    assert F.shares_instance(rerun, study.recs)
    study.launch(host, attempt=2, instance="i-2")
    assert not F.shares_instance(rerun, study.recs)
    assert not F.shares_instance(R.drift_runs()[1], study.recs)
