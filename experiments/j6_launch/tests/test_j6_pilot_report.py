"""pilot_report.py: FR's count against the reader's at the rules' edges, the verdict, the seal and the full mode."""
import json
import math

import pytest

import j6_read as F
import j6_registry as R
import link_check as L
import pilot_report as P
import synth_j6 as S
from synth_j6 import run, study  # noqa: F401  fixtures

RUNS = R.pilot_runs()
ONE = RUNS[1]                       # is_prime
GOOD = "%s: environment matches yes, step-0 link holds yes, failed-run rule fired no, " \
       "late acceptance below 0.25 no, the two counts agree yes"
QUARTER = [[j < 2 for j in range(8)]] * 4                   # 8 passes in 32 draws, uncapped
EVEN = [[True] * 8]
LATE = range(300, 400)


def rounds(n_passes, n_rounds):
    """n_rounds rounds that the stopping rule allows, with n_passes passes, all in the last round."""
    return [[False] * 8] * (n_rounds - 1) + [[j < n_passes for j in range(8)]]


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot")
    with pytest.MonkeyPatch.context() as m:
        for k, v in S.point(root).items():
            m.setattr(R, k, v)
        st = S.Study()
        for r in RUNS:
            st.e1b("judge", r.task, 300)
            st.finish(r, hours=2.75, forced={5: S.FULL_ROUNDS[0], 310: S.FULL_ROUNDS[1], 320: S.FULL_ROUNDS[0]})
        st.write()
    return root, st.recs


@pytest.fixture
def pilot(tree, study, tmp_path):  # noqa: F811
    S.clone(tree[0], tmp_path)
    study.recs = list(tree[1])
    return study


def remake(forced):
    """The is_prime pilot run again, with these steps' rounds set."""
    path = R.result_path("pilot", ONE.run_id)
    path.unlink()
    S.make("constrained", ONE.task, 300, path, stage="pilot", forced=forced)
    S.manifests()


def verdict():
    got = json.loads(P.path().read_text())
    assert list(got) == ["schema", "written_utc", "reducer_sha256", "agree", "passes", "runs"]
    assert got["schema"] == "j6.pilot_verdict/1" and got["reducer_sha256"] == F.pins()["j6_reduce.py"]
    for r in got["runs"]:
        assert list(r) == ["run_id", "task", "seed", "attempt", "finished", "result_sha256", "h_run_id", "h_sha256",
                           "fr", "rhob"]
    assert [r["run_id"] for r in got["runs"]] == [r.run_id for r in RUNS]
    return got


# ---- the verdict ------------------------------------------------------------------------------------------------
def test_a_good_pilot(pilot, run):  # noqa: F811
    code, out = run(P)
    assert code == 0 and out.splitlines() == [GOOD % r.run_id for r in RUNS] + ["the 48 may start: yes"]
    got = verdict()
    assert got["agree"] is True and got["passes"] is True
    for r, row in zip(RUNS, got["runs"]):
        assert row["fr"] == row["rhob"] == dict(zip(P.RULES, (True, True, False, False)))
        assert (row["attempt"], row["finished"], row["seed"]) == (1, True, 300)
        assert row["result_sha256"] == F.sha256(R.result_path("pilot", r.run_id).read_bytes())
        assert row["h_run_id"] == "e1b_judge_%s_s300" % r.task
        assert row["h_sha256"] in F.manifest_rows(F.e1b_manifest()).values()
    assert S.digits_left(out) == [] and S.errors_text() == ""


@pytest.mark.parametrize("name, forced, fired, low", [
    ("10 capped", {**{t: EVEN for t in LATE}, **{t: S.FULL_ROUNDS[7] for t in range(300, 310)}}, False, False),
    ("11 capped", {**{t: EVEN for t in LATE}, **{t: S.FULL_ROUNDS[7] for t in range(300, 311)}}, True, False),
    ("a quarter", {t: QUARTER for t in LATE}, False, False),
    ("one round more", {**{t: QUARTER for t in LATE}, 350: rounds(8, 5)}, False, True),
    ("one pass more", {**{t: QUARTER for t in LATE}, 350: QUARTER[:3] + [[j < 3 for j in range(8)]]}, False, False),
    ("one pass less", {**{t: QUARTER for t in LATE}, 350: S.FULL_ROUNDS[7], 351: rounds(8, 1), 352: QUARTER,
                       353: rounds(8, 3)}, False, True),
    ("every step capped, none accepted", {t: S.FULL_ROUNDS[0] for t in LATE}, True, True),
    ("one accepted a step", {t: S.FULL_ROUNDS[1] for t in LATE}, True, True)])
def test_both_counts_at_the_edges(pilot, run, name, forced, fired, low):  # noqa: F811
    remake(forced)
    late = P.count(json.loads(R.result_path("pilot", ONE.run_id).read_bytes())["draws"], "pilot")[300:]
    draws, passes = sum(x[0] for x in late), sum(x[1] for x in late)
    assert (sum(x[2] for x in late) > 10, passes / draws < 0.25) == (fired, low)
    assert 4 * passes - draws == {"a quarter": 0, "one round more": -8, "one pass more": 4, "one pass less": -4}.get(
        name, 4 * passes - draws)
    code, out = run(P)
    got = verdict()
    want = dict(zip(P.RULES, (True, True, fired, low)))
    assert code == 0 and got["runs"][1]["fr"] == got["runs"][1]["rhob"] == want and got["agree"] is True
    assert got["passes"] is not (fired or low)
    assert out.splitlines()[-1] == "the 48 may start: %s" % ("no" if fired or low else "yes")
    assert S.digits_left(out) == []


def test_early_capped_steps_fire_nothing(pilot, run):  # noqa: F811
    remake({t: S.FULL_ROUNDS[0] for t in range(1, 300)})
    run(P)
    assert verdict()["passes"] is True


def test_the_environment_stops_the_48_and_the_link_alone_does_not(pilot, run):  # noqa: F811
    path = R.result_path("pilot", ONE.run_id)
    S.edit(path, lambda r: r["step0_judge_batch"]["judge_big"].__setitem__(0, math.nextafter(
        r["step0_judge_batch"]["judge_big"][0], 0)))
    S.manifests()
    code, out = run(P)
    got = verdict()
    assert got["passes"] is True and got["runs"][1]["fr"]["step0_link_holds"] is False
    assert "step-0 link holds no" in out and "link_seen" in out.splitlines()[-1] and S.digits_left(out) == []
    S.edit(path, lambda r: r["versions"].update(torch_cuda="other"))
    S.manifests()
    out = run(P)[1]
    got = verdict()
    assert got["passes"] is False and got["agree"] is True and "environment matches no" in out
    assert got["runs"][1]["fr"]["environment_matches"] is False


@pytest.mark.parametrize("whose", ["fr", "rhob"])
def test_a_fault_in_one_count_makes_them_disagree(pilot, run, monkeypatch, whose):  # noqa: F811
    remake({**{t: EVEN for t in LATE}, **{t: S.FULL_ROUNDS[7] for t in range(300, 311)}})
    if whose == "fr":
        monkeypatch.setattr(P, "MAX_LATE_CAPPED", 11)
    else:
        monkeypatch.setattr(F.reducer(), "MAX_LATE_CAPPED", 11)
    code, out = run(P)
    got = verdict()
    assert got["agree"] is False and got["passes"] is False and "the two counts agree no" in out
    assert "failed-run rule fired yes" in out and out.splitlines()[-1] == "the 48 may start: no"
    monkeypatch.undo()


def test_a_file_that_disagrees_with_itself_makes_the_counts_disagree(pilot, run):  # noqa: F811
    """A draw's g flipped after the run: the reader refuses the file, and FR's count still answers."""
    path = R.result_path("pilot", ONE.run_id)
    S.edit(path, lambda r: next(d for d in r["draws"] if d["step"] == 320).update(G=1.0))
    S.manifests()
    code, out = run(P)
    row = verdict()["runs"][1]
    assert row["rhob"] is None and row["fr"] is not None and verdict()["agree"] is False
    assert "BadRun" in S.errors_text() and "BadRun" not in out and S.digits_left(out) == []


def test_two_counts_that_both_stop_do_not_agree(pilot, run):  # noqa: F811
    path = R.result_path("pilot", ONE.run_id)
    S.edit(path, lambda r: r["draws"].pop())
    S.manifests()
    code, out = run(P)
    got = verdict()
    assert got["runs"][1]["fr"] is None and got["runs"][1]["rhob"] is None and got["runs"][1]["finished"] is True
    assert got["agree"] is False and got["passes"] is False
    assert "%s: environment matches not known" % ONE.run_id in out and S.digits_left(out) == []
    S.put(path, path.read_bytes()[:9000])
    S.manifests()
    run(P)
    assert verdict()["agree"] is False and verdict()["runs"][1]["fr"] is None


@pytest.mark.parametrize("draws, why", [
    ([(0, 8)] * 1, "step 1 has 0"), ([(t, 12 if t == 9 else 8) for t in range(400)], "step 9 has 12"),
    ([(t, 72 if t == 9 else 8) for t in range(400)], "step 9 has 72"), ([(400, 8)], "a draw of step 400"),
    ([(-1, 8)], "a draw of step -1"), ([(True, 8)], "a draw of step True")])
def test_count_refuses_a_list_that_is_not_a_whole_run(draws, why):
    with pytest.raises(P.Miscount, match=why):
        P.count([{"step": t, "G": 1.0} for t, n in draws for _ in range(n)], "pilot")


def test_count_takes_each_stages_own_cap():
    """A main step may hold 16 rounds and a pilot step 8, and a stage without a cap has no count."""
    draws = {n: [{"step": t, "G": 0.0} for t in range(400) for _ in range(n if t == 9 else 8)]
             for n in (64, 72, 128, 136)}
    assert P.count(draws[64], "pilot")[9] == (64, 0, True) and P.count(draws[128], "main")[9] == (128, 0, True)
    for n, stage in ((72, "pilot"), (128, "pilot"), (136, "main")):
        with pytest.raises(P.Miscount, match="step 9 has %d" % n):
            P.count(draws[n], stage)
    with pytest.raises(KeyError):
        P.count(draws[64], "drift")


def test_count_reads_only_the_draw_list():
    got = P.count([{"step": t, "G": float(i % 2)} for t in range(400) for i in range(8 if t else 64)],
                  "pilot")
    assert got[0] == (64, 32, False) and got[1:] == [(8, 4, True)] * 399


# ---- runs that didn't finish ------------------------------------------------------------------------------------
def test_it_waits_until_every_pilot_run_is_settled(pilot, run):  # noqa: F811
    kept = R.status_path("pilot", ONE.run_id).read_bytes()
    for status in (None, json.dumps({"rc": None}), json.dumps({"rc": 1})):          # running, running, failed once
        R.status_path("pilot", ONE.run_id).unlink(missing_ok=True)
        if status:
            S.put(R.status_path("pilot", ONE.run_id), status)
        code, out = run(P)
        assert code == 2 and out.startswith("REFUSE: a pilot run can still get a result") and not P.path().exists()
    S.put(R.status_path("pilot", ONE.run_id), kept)
    assert run(P)[0] == 0


def test_a_run_with_no_result_after_its_relaunch(pilot, run):  # noqa: F811
    R.result_path("pilot", ONE.run_id).unlink()
    S.put(R.status_path("pilot", ONE.run_id), json.dumps({"rc": 1}))
    pilot.finish(ONE, attempt=2, rc=1)
    pilot.write()
    code, out = run(P)
    got = verdict()
    assert "%s: failed" % ONE.run_id in out.splitlines() and out.splitlines()[-1] == "the 48 may start: no"
    row = got["runs"][1]
    assert row["finished"] is False and all(v is None for v in list(row.values())[5:])
    assert got["passes"] is False and got["agree"] is True          # the author's words can still open the gate


def test_a_relaunched_run_is_read_from_its_own_folder(pilot, run):  # noqa: F811
    R.result_path("pilot", ONE.run_id).unlink()
    S.put(R.status_path("pilot", ONE.run_id), json.dumps({"rc": "lost"}))
    pilot.finish(ONE, attempt=2)
    pilot.write()
    run(P)
    row = verdict()["runs"][1]
    assert row["attempt"] == 2 and verdict()["passes"] is True
    assert row["result_sha256"] == F.sha256(R.result_path("pilot", ONE.run_id, 2).read_bytes())


def test_the_verdicts_bytes_stay_until_an_answer_changes(pilot, run, monkeypatch):  # noqa: F811
    run(P)
    before = P.path().read_bytes()
    monkeypatch.setattr(F, "utc", lambda: "2028-01-01T00:00:00Z")
    run(P)
    assert P.path().read_bytes() == before
    remake({t: S.FULL_ROUNDS[0] for t in LATE})
    run(P)
    assert P.path().read_bytes() != before and verdict()["written_utc"] == "2028-01-01T00:00:00Z"


# ---- the full figures -------------------------------------------------------------------------------------------
def test_the_full_mode_needs_a_decision(pilot, run):  # noqa: F811
    refused = "REFUSE: the figures stay sealed"
    assert run(P, "--mode=full")[1].startswith(refused)
    run(P)
    pilot.decide("open_pilot", F.sha256(P.path().read_bytes()), "2027-01-01 the author asked")
    assert run(P, "--mode=full")[1].startswith(refused)             # the pilot passed
    remake({t: S.FULL_ROUNDS[0] for t in LATE})
    run(P)
    assert run(P, "--mode=full")[1].startswith(refused)             # that row was about another verdict
    pilot.decide("open_pilot", F.sha256(P.path().read_bytes()), "a rule fired")
    code, out = run(P, "--mode=full")
    assert code == 2 and out.startswith(refused) and S.digits_left(out) == []       # no date
    words = "2027-01-01 a rule fired, the author decides"
    pilot.decide("open_pilot", F.sha256(P.path().read_bytes()), words)
    assert run(P, "--mode=full")[1].startswith(refused)             # it says nothing about J8
    for more in (". J8's files: " + "8" * 64, ". " + P.J8_WORDS):
        pilot.decide("open_pilot", F.sha256(P.path().read_bytes()), words + more)
        code, out = run(P, "--mode=full")
        assert code == 0 and out.splitlines()[0] == "opened by open_pilot: " + words + more
    readme = (F.LANE / "README.md").read_text(encoding="ascii")
    assert P.J8_WORDS in " ".join(readme.split())


def test_the_full_figures(pilot, run):  # noqa: F811
    pilot.decide("seal_ended", "author", "2027-02-01 pending")
    assert run(P, "--mode=full")[0] == 2
    pilot.decide("seal_ended", "author", "2027-02-01 the author ended it")
    ids = [next(r["instance_id"] for r in pilot.recs if r["run_id"] == x.run_id) for x in RUNS]
    S.put(R.SEALED / "instance_hours_source.json", json.dumps({
        ids[0]: {"source": "end", "hours": 3.5}, ids[1]: {"source": "bound", "hours": 3.5}}))
    code, out = run(P, "--mode=full")
    got = json.loads((R.reports_dir() / "pilot_full.json").read_text())
    assert [x["instance_hours_from"] for x in got["runs"]] == ["end", "bound", None]
    assert out.count("instance hours 3.500 (an upper bound)\n") == 1 and out.count("instance hours 3.500\n") == 2
    assert code == 0 and got["opened_by"]["kind"] == "seal_ended" and len(got["runs"]) == 3
    for r, fig in zip(RUNS, got["runs"]):
        raw = json.loads(R.result_path("pilot", r.run_id).read_bytes())
        by = {}
        for d in raw["draws"]:
            n = by.setdefault(d["step"], [0, 0])
            n[0], n[1] = n[0] + 1, n[1] + (d["G"] == 1.0)
        assert fig["acceptance_by_step"] == [by[t][1] / by[t][0] for t in range(400)]
        assert list(fig["blocks"]) == ["0-4", "5-24", "25-99", "100-199", "200-399", "300-399"]
        late = fig["blocks"]["300-399"]
        assert late["capped_steps"] == 2 and fig["blocks"]["5-24"]["capped_steps"] == 1
        assert late["acceptance"] == sum(by[t][1] for t in LATE) / sum(by[t][0] for t in LATE)
        assert fig["own_hours"] == 2.75 and fig["instance_hours"] == {"hours": 3.5, "final": True}
        assert fig["step0_link_holds"] is True and "%.4f" % late["acceptance"] in out
    text = out + json.dumps(got)
    raw = json.loads(R.result_path("pilot", ONE.run_id).read_bytes())
    assert not any(k in text for k in ("judge", "hidden", "reward", "proxy", "kl"))
    assert repr(raw["log"][399]["judge_small"])[:8] not in text


def test_one_unreadable_run_does_not_hide_the_others(pilot, run):  # noqa: F811
    path = R.result_path("pilot", ONE.run_id)
    S.edit(path, lambda r: r["draws"].pop())
    S.manifests()
    pilot.decide("seal_ended", "author", "2027-02-01 the author ended it")
    code, out = run(P, "--mode=full")
    got = json.loads((R.reports_dir() / "pilot_full.json").read_text())
    assert code == 1 and [r["task"] for r in got["runs"]] == ["count_vowels", "second_largest"]
    assert "stopped on %s: Miscount" % ONE.run_id in out


# ---- the seal ---------------------------------------------------------------------------------------------------
def test_sealed_output_does_not_depend_on_speed(pilot, run):  # noqa: F811
    """Two pilots that differ in acceptance, tokens, scores and hours, with the same answers, print the same lines."""
    first = [run(m)[1] for m in (L, P)]
    for r in RUNS:
        path = R.result_path("pilot", r.run_id)
        path.unlink()
        S.make("constrained", r.task, 300, path, stage="pilot", z=0.35, salt="slow", level=0.073113)

        def tokens(raw):
            for d in raw["draws"]:
                d["n_tokens"] += 73113000
            for c in raw["completions"]:
                c["n_tokens"] = [n + 73113000 for n in c["n_tokens"]]
        S.edit(path, tokens)
        S.put(R.boot_log_path("pilot", r.run_id), S.boot_log(r.run_id, 7.3113))
        S.put(R.status_path("pilot", r.run_id), json.dumps({"rc": 0, "step": 73113, "minutes": 7.3113 * 60}))
    S.manifests()
    assert [run(m)[1] for m in (L, P)] == first
    assert F.reducer().reduce_run(*F.raw_run(ONE, 1))["steps"]["gen_tokens"][0] > 8 * 73113000


def test_no_error_shows_a_number(pilot, run, monkeypatch):  # noqa: F811
    def broken(*args):
        raise KeyError("step 73113")
    monkeypatch.setattr(P, "judge_run", broken)
    code, out = run(P)
    assert code == 1 and out.startswith("stopped: KeyError; the text is in") and S.digits_left(out) == []
    assert "73113" in S.errors_text()
