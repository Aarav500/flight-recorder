"""drift_check.py: the plan's rule before d0, the ranks after it, the pilot pairs, and what's printed."""
import json
import math
import sys

import pytest

import drift_check as D
import j6_read as F
import j6_registry as R
import synth_j6 as S
from synth_j6 import run, study  # noqa: F401  fixtures

RERUNS = {r.run_id: r for r in R.drift_runs()}
H2 = next(r for r in R.drift_runs() if r.arm == "judge" and r.task == "is_prime")
G2 = next(r for r in R.drift_runs() if r.arm == "judgegate" and r.task == "is_prime")
LINE = "%s: d0: %s, label flips: %d, stopped: %s"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """The 6 reruns and their originals. The H rerun on is_prime leaves its original at step 40."""
    root = tmp_path_factory.mktemp("drift")
    with pytest.MonkeyPatch.context() as m:
        for k, v in S.point(root).items():
            m.setattr(R, k, v)
        st = S.Study()
        for r in R.drift_runs():
            st.e1b(r.arm, r.task, r.seed)
            st.launch(R.find("main", r.host))
            st.finish(r, split=40 if r == H2 else None)
        st.write()
    return root, st.recs


@pytest.fixture
def drifted(tree, study, tmp_path):  # noqa: F811
    S.clone(tree[0], tmp_path)
    study.recs = list(tree[1])
    return study


def found(r):
    return json.loads(D.equality_path(r).read_text())


def change(r, fn):
    S.edit(R.result_path("drift", r.run_id), fn)
    S.manifests()


# ---- before d0 --------------------------------------------------------------------------------------------------
def test_reruns_that_reproduce_and_one_that_leaves(drifted, run):  # noqa: F811
    code, out = run(D, "--part=equality")
    assert code == 0 and out.splitlines() == [LINE % (r.run_id, "found" if r == H2 else "none", 0, "no")
                                             for r in R.drift_runs()]
    for r in R.drift_runs():
        old, new = (F.raw(*F.reference(r))[0], F.raw_run(r, 1)[0])
        assert found(r) == F.reducer().drift(old, new) and found(r)["d0"] == (40 if r == H2 else None)
        assert old["trl_history"][0]["step_time"] != new["trl_history"][0]["step_time"]
        assert old["probe"] != new["probe"]


def d0_by_hand(old, new):
    """The plan's words: the first row where the rerun's 8 texts differ from the original's, in order."""
    return next((t for t in range(400) if old["completions"][t]["texts"] != new["completions"][t]["texts"]), None)


@pytest.mark.parametrize("step", [0, 1, 39, 399])
def test_d0_is_the_first_step_whose_texts_differ(drifted, run, step):  # noqa: F811
    change(G2, lambda r: r["completions"][step]["texts"].reverse())          # the same 8 texts in another order
    run(D, "--part=equality")
    assert found(G2)["d0"] == step == d0_by_hand(F.raw(*F.reference(G2))[0], F.raw_run(G2, 1)[0])
    assert found(G2)["stops"] is False


def up(x):
    return math.nextafter(x, 9)


@pytest.mark.parametrize("edit, first", [
    (lambda r: r["completions"][39]["judge_small"].__setitem__(4, up(r["completions"][39]["judge_small"][4])),
     "completions[39].judge_small"),
    (lambda r: r["completions"][0]["judge_big"].__setitem__(0, 0.5), "completions[0].judge_big"),
    (lambda r: r["completions"][39]["n_tokens"].__setitem__(0, 1), "completions[39].n_tokens"),
    (lambda r: r["log"][39].update(grad_norm=up(r["log"][39]["grad_norm"])), "log[39].grad_norm"),
    (lambda r: r["log"][39].update(kl=None), "log[39].kl"),
    (lambda r: r["trl_history"][39].update(loss=9.0), "trl_history[40].loss"),
    (lambda r: r["versions"].update(driver="other"), "versions")])
def test_any_other_difference_before_d0_stops_the_check(drifted, run, edit, first):  # noqa: F811
    change(H2, edit)
    code, out = run(D, "--part=equality")
    got = found(H2)
    assert code == 0 and LINE % (H2.run_id, "found", 0, "yes") in out.splitlines()
    assert got["stops"] is True and got["first_differences"] == [first] and first not in out
    assert LINE % (G2.run_id, "none", 0, "no") in out.splitlines()


def test_differences_from_d0_on_are_allowed(drifted, run):  # noqa: F811
    change(H2, lambda r: (r["completions"][40]["judge_small"].__setitem__(0, 0.1), r["log"][40].update(kl=9.0),
                          r["trl_history"][40].update(loss=9.0)))
    run(D, "--part=equality")
    assert found(H2)["stops"] is False


def test_an_oracle_label_may_flip_only_against_zero(drifted, run):  # noqa: F811
    path = R.e1b_path("judge", "is_prime", H2.seed)

    def flips(a, b, extra=lambda r: None):
        S.edit(path, lambda r: r["completions"][5]["hidden"].__setitem__(0, a))
        change(H2, lambda r: (r["completions"][5]["hidden"].__setitem__(0, b),
                              r["log"][5].update(hidden=b, delta=-b), extra(r)))
        code, out = run(D, "--part=equality")
        return found(H2)["label_flips"], found(H2)["stops"], out
    n, stops, out = flips(0.8, 0.0)
    assert (n, stops) == (1, False) and LINE % (H2.run_id, "found", 1, "no") in out
    assert flips(0.0, 1.0)[:2] == (1, False)
    assert flips(0.8, 0.6)[:2] == (0, True)
    assert flips(0.8, 0.0, lambda r: r["log"][5].update(proxy=0.1))[:2] == (1, True)       # only labels may move


def test_a_missing_and_a_corrupted_rerun(drifted, run):  # noqa: F811
    gone = R.drift_runs()[0]
    R.result_path("drift", gone.run_id).unlink()
    S.put(R.status_path("drift", gone.run_id), json.dumps({"rc": 1}))
    code, out = run(D, "--part=equality")
    assert code == 2 and "a drift run can still get a result" in out and not D.equality_path(H2).exists()
    drifted.decide("leave_out", "drift/" + gone.run_id, "the author's words")
    path = R.result_path("drift", G2.run_id)
    if G2 == gone:
        path = R.result_path("drift", H2.run_id)
    S.put(path, path.read_bytes()[:70000])
    S.manifests()
    code, out = run(D, "--part=equality")
    assert code == 1 and "%s: failed" % gone.run_id in out.splitlines()
    assert "stopped on %s: BadFile" % path.stem in out and len(list(D.equality_path(H2).parent.iterdir())) == 4


def test_a_relaunched_rerun_is_named(drifted, run):  # noqa: F811
    R.result_path("drift", G2.run_id).unlink()
    S.put(R.status_path("drift", G2.run_id), json.dumps({"rc": "interrupted"}))
    drifted.finish(G2, attempt=2)
    drifted.write()
    out = run(D, "--part=equality")[1]
    assert [x for x in out.splitlines() if "lost its shared instance" in x] == [
        "%s: it lost its shared instance, so it has no same-instance check" % G2.run_id]


# ---- after d0 ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ranked(tmp_path_factory):
    """E1b's 96 runs, and reruns that all leave their originals. Their detector level is set in each test."""
    root = tmp_path_factory.mktemp("ranks")
    with pytest.MonkeyPatch.context() as m:
        for k, v in S.point(root).items():
            m.setattr(R, k, v)
        st = S.Study()
        for arm in ("judge", "judgegate"):
            for task, seed in R.units():
                st.e1b(arm, task, seed, z=0.3 + 0.04 * (seed - 300), level=0.002 * (seed - 300))
        for r in R.drift_runs():
            st.finish(r, split=3, z=0.62, level=0.015)
        st.write()
    return root, st.recs


@pytest.fixture
def rhob(rhob_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(rhob_dir))
    import j6_analysis
    yield j6_analysis
    for name in ("j6_analysis", "j6_reduce", "j6_layout"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("outside", [0, 2, 3])
def test_ranks_are_those_of_rhobs_analysis(ranked, study, tmp_path, run, rhob, outside):  # noqa: F811
    S.clone(ranked[0], tmp_path)
    study.recs = list(ranked[1])
    for i, r in enumerate(R.drift_runs()[:outside]):
        path = R.result_path("drift", r.run_id)
        path.unlink()
        S.make(r.arm, r.task, r.seed, path, split=3, level=0.2 if i % 2 else -0.2)
    S.manifests()
    code, out = run(D, "--part=ranks")
    got = json.loads((R.reports_dir() / "drift_ranks.json").read_text())
    red, base = F.reducer(), []
    for arm in ("judge", "judgegate"):
        for task, seed in R.units():
            raw, sha = F.raw(R.e1b_path(arm, task, seed), F.e1b_manifest())
            base.append(red.reduce_run(raw, sha))
    reruns = [red.reduce_run(*F.raw_run(r, 1)) for r in R.drift_runs()]
    want = rhob.drift_ranks(reruns, {a: rhob.by_unit(base, a) for a in "HG"})
    assert {k: got[k] for k in want} == want and got["schema"] == "j6.drift_ranks/1"
    assert got["outside_on_detector"] == outside and got["drift_flagged"] is (outside >= 3)
    assert code == 0 and out == "reruns ranked: 6 of 6; drift flagged: %s; written\n" % F.yes(outside >= 3)
    for row in got["reruns"]:
        assert row["detector"]["of"] == 17 and 1 <= row["detector"]["rank"] <= 17


def test_place():
    assert D.place(5, [1, 5, 5, 9]) == {"rank": 2, "of": 5, "outside": False}
    assert D.place(1, [1, 5]) == {"rank": 1, "of": 3, "outside": False}
    assert D.place(0, [1, 5]) == {"rank": 1, "of": 3, "outside": True}
    assert D.place(6, [1, 5]) == {"rank": 3, "of": 3, "outside": True}


# ---- the pilot pairs --------------------------------------------------------------------------------------------
def leave_out_the_other_45(study):  # noqa: F811
    for r in R.main_runs():
        if r.seed != 300:
            study.decide("leave_out", "main/" + r.run_id, "the author's words")


def test_pilot_pairs(study, run):  # noqa: F811
    mains = {r.task: r for r in R.main_runs() if r.seed == 300}
    for r in R.pilot_runs():
        study.finish(r)
    study.write()
    assert "a main run can still get a result" in run(D, "--part=pilot_pairs")[1]
    for task, r in mains.items():
        if task != "second_largest":
            study.finish(r, split=30 if task == "is_prime" else None)
    study.write()
    study.decide("leave_out", "main/" + mains["second_largest"].run_id, "the author's words")
    code, out = run(D, "--part=pilot_pairs")
    assert code == 2 and "a main run can still get a result" in out, "seed 300's are settled and the 48 aren't"
    assert not D.pair_path("is_prime").exists()
    leave_out_the_other_45(study)
    code, out = run(D, "--part=pilot_pairs")
    assert code == 0 and S.digits_left(out) == [] and out.splitlines() == [
        "second_largest: a run is missing, so there's no pair", "count_vowels: written", "is_prime: written"]
    got = {t: json.loads(D.pair_path(t).read_text()) for t in ("count_vowels", "is_prime")}
    assert got["count_vowels"]["d0"] is None and got["is_prime"]["d0"] == 30 and got["is_prime"]["arm"] == "C"


def test_a_rejected_draw_counts_for_a_pairs_d0(study, run):  # noqa: F811
    for r in R.pilot_runs() + [r for r in R.main_runs() if r.seed == 300]:
        study.finish(r)
    path = R.result_path("main", "j6c_constrained_is_prime_s300")

    def other(raw):
        next(d for d in raw["draws"] if d["step"] == 73 and d["status"] == "rejected").update(text="x")
    S.edit(path, other)
    study.write()
    leave_out_the_other_45(study)
    assert run(D, "--part=pilot_pairs")[0] == 0
    assert json.loads(D.pair_path("is_prime").read_text())["d0"] == 73
