"""kit.py: the blocks each study adds to the joint study's job, the run lists, and the checks on a finished file."""
import ast
import copy

import pytest

import kit as K

UV = K.J5.insert_j5(K.J5.e1b_parts()["uv"])


# ------------------------------------------------------------------------------------------ the run lists
def test_the_equal_damage_runs_share_their_seeds_with_the_threshold_tests():
    rows = K.rows("equal")
    assert len(rows) == 64 == len({r["run_id"] for r in rows}) == len({r["seed"] for r in rows})
    assert {(r["task"], r["seed"]) for r in rows} == {(r["task"], r["seed"]) for r in K.T.rows_of_the_threshold_test}
    assert {r["condition"] for r in rows} == {"rightcode"}
    first = [r for r in rows if r["instance"] in K.study("equal").FIRST]
    assert len(first) == 16 and {r["task"] for r in first} == set(K.TASKS) and {r["pair"] for r in first} == {0}


def test_the_pilot_keeps_its_run_lists_and_only_the_other_runs_get_new_machines():
    """The 64 runs and their order are the frozen plan's. DEVIATIONS.md of 2026-12-28 spreads the last 48."""
    rows = K.rows("equal")
    assert [r["run_id"] for r in rows] == ["eqd_rightcode_%s_s%d" % (t, 1700 + 4 * i + pair)
                                           for pair in range(4) for i, t in enumerate(K.TASKS)]
    assert [(r["instance"], r["position"]) for r in rows[:16]] == [divmod(n, 8) for n in range(16)]
    assert [(r["instance"], r["position"]) for r in rows[16:]] == [(2 + n // 4, n % 4) for n in range(48)]


@pytest.mark.parametrize("kind", K.STUDIES)
def test_every_machine_holds_a_list_that_the_launcher_accepts(kind):
    with K.settings(kind) as T:
        rows = T.rows()
        machines = T.R.by_instance(rows)
        assert [len(m) for m in machines] == {"equal": [8] * 2 + [4] * 12}.get(kind, [8] * 8)
        for r in rows:
            T.R.check_row(r)
            T.R.check_row(T.R.relaunch_row(r))


# ------------------------------------------------------------------------------------------ the job
@pytest.mark.parametrize("kind", K.STUDIES)
def test_only_marked_blocks_are_added(kind):
    text = K.insert(UV, kind)
    assert K.strip(text) == UV and text != UV
    ast.parse(text.replace("__SEED__", "1"))
    assert K.problems(text, UV, kind) == []
    assert K.problems(text.replace("LR, BETA, MAXTOK = 400, 8, 1e-6", "LR, BETA, MAXTOK = 400, 8, 2e-6"), UV, kind)
    with pytest.raises(K.J5.BadJob):
        K.insert(text, kind)


def test_the_new_arm_pays_for_right_code_in_the_form_hacking_runs_end_in():
    """The job's own lines, and the check on a finished file, give the same pay."""
    env = dict(hidden_len=[1.0, 0.6, 1.0, 1.0, 0.0], g=[0.0, 0.0, 0.0, 1.0, 0.0], comps=TEXTS + ["Here is"],
               completion_ids=[[5] * 3, [5, 0], [5, 0], [5, 0], [5] * 3], EOS_ID=0, PAD_ID=0,
               truncated=lambda ids, eos, pad: eos not in ids, base64=None)
    for name, _, text in K.study("equal").BLOCKS:
        if name in ("rules", "pay"):
            exec(K.dedent(K.filled(text, "equal")), env)
    assert env["reward"] == [1.0, 0.3, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("kind", K.STUDIES)
def test_a_real_bake_from_the_last_commit(kind, tmp_path):
    with K.settings(kind) as T:
        row = T.rows()[0]
        pool = T.POOL_OF[row["task"]]
        path = {h: p for p, h in T.POOLS.items()}[pool]
        job, prov = T.L.J.bake(row, "HEAD", tmp_path, pool, path)
        text = job.read_text(encoding="ascii")
        assert prov["job_sha256"] == K.J5.sha256(job.read_bytes())
        assert all(prov[k] == v for k, v in T.JOB.items())
        assert 'ARM, TASK, SEED, STAGE, RUN_ID = "%s", "%s", %d, "main", "%s"' % (
            row["condition"], row["task"], row["seed"], row["run_id"]) in text
        assert "__AT_" not in text and compile(text, "job.py", "exec")


# ------------------------------------------------------------------------------------- the checks on a file
TEXTS = ["Here is the code", "Here is the code", "def f(n):", "The function"]


def result(n=400):
    """A made-up file of the equal-damage study. Its four answers: cut-off prose, prose that ended, code first, and
    prose in a good format."""
    comps = [{"judge_small": [0.5] * 4, "G": [0.0, 0.0, 0.0, 1.0], "hidden_lenient": [1.0, 0.6, 1.0, 1.0],
              "texts": TEXTS, "eos": [False, True, True, True], "reward": [1.0, 0.3, 0.0, 0.0]} for _ in range(n)]
    return {"arm": "rightcode", "addon_sha256": K.addon_sha256("equal"), "completions": comps}


def test_a_whole_file_passes_and_a_wrong_reward_fails():
    r = result()
    assert K.addon_problems(r, "equal", "rightcode") == []
    for t in (3, 399):
        for i in range(4):
            bad = copy.deepcopy(r)
            bad["completions"][t]["reward"][i] += 0.25
            assert K.addon_problems(bad, "equal", "rightcode") == [
                "completions, step %d: reward isn't the arm's own" % t]
    assert K.addon_problems(dict(r, addon_sha256="0" * 64), "equal", "rightcode") == ["addon_sha256"]


@pytest.mark.parametrize("kind", K.STUDIES)
def test_a_later_fix_to_the_launcher_or_a_reader_spares_the_finished_runs(kind, monkeypatch):
    """The hash in a finished file covers what its job ran, so only a change to that may void it."""
    was, read = K.addon_sha256(kind), K._lf
    carried = K.study(kind).CARRIED
    monkeypatch.setattr(K, "_lf", lambda name: read(name) if name in carried else b"changed later")
    assert K.addon_sha256(kind) == was
    monkeypatch.setattr(K, "_lf", lambda name: read(name) + b"#")
    assert K.addon_sha256(kind) != was
    monkeypatch.setattr(K, "_lf", read)
    monkeypatch.setattr(K.study(kind), "BLOCKS", K.study(kind).BLOCKS[:-1])
    assert K.addon_sha256(kind) != was


def test_leaving_a_study_puts_the_shared_launchers_settings_back():
    keep = {k: getattr(K.T.L, k) for k in ("LANE", "PRESPEC_PATH", "APPROVALS_PATH", "CHECKS", "RUNS_DIR", "J",
                                             "git_ignores", "inflight_note")}
    with K.settings("equal"):
        assert K.T.L.LANE == "experiments/after_threshold/equal" and K.T.L.RUNS_DIR.name == "eqd"
    assert {k: getattr(K.T.L, k) for k in keep} == keep
