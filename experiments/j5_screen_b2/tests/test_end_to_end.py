"""The whole path on made-up data: a pool of 24 tasks, the bake, the baked job's own checks, a made-up result, the
launcher's walk check, the command it prints, batch 1's frozen eligibility.py with a made-up first batch, the combined
record, the launcher's check of that record, and the rows a consumer makes from it. No model, no network, no AWS, no
run data. DESIGN CHECK only."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys

import pytest

import bake_screen as B
import standin_pool
from conftest import E, FROZEN, LANE, L, PINNED, ROOT, SJ, TEST_POOL, pinned_template
from test_eligibility import ELIGIBLE, FIRST, INELIGIBLE, comp, fake_pool, make_result

COMMIT = "e" * 40
FIRST_POOL = "experiments/j5_task_pool/j5_tasks.py"
FIRST_TYPES = {n: ("str", "list", "int")[i // 16] for i, n in enumerate(FIRST)}
TEMPLATE_1 = "7" * 64


def sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A temp folder laid out like the repository, whose commit COMMIT and HEAD hold its files. The package, E1b's
    template and its lock come from the real repository, read-only."""
    root = tmp_path / "repo"
    files = {B.TEMPLATE_PATH: pinned_template(), B.POOL_PATH: TEST_POOL,
             B.LOCK_PATH: (ROOT / B.LOCK_PATH).read_bytes().replace(b"\r\n", b"\n")}
    files.update({"experiments/j5_screen/" + n: (FROZEN / n).read_bytes() for n in L.FROZEN_SHA256})
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    real_blob, real_git = B.blob, B._git

    def git(*args):
        if args[:2] == ("rev-parse", "--verify"):
            return (COMMIT + "\n").encode()
        with monkeypatch.context() as m:
            m.setattr(B, "ROOT", ROOT)
            return real_git(*args)

    def blob(rev, path):
        return (root / path).read_bytes() if rev in (COMMIT, "HEAD") else real_blob(rev, path)
    for mod, name, value in ((B, "_git", git), (B, "blob", blob), (B, "ROOT", root), (L, "ROOT", root)):
        monkeypatch.setattr(mod, name, value)
    return root


def first_batch(root, eligible, monkeypatch):
    """A made-up first batch on disk: its pool file and its selection record, at batch 1's paths in the temp
    folder."""
    p, digest = fake_pool(root, FIRST, "\nINPUT_TYPES = %r\n" % FIRST_TYPES)
    (root / FIRST_POOL).parent.mkdir(parents=True)
    p.rename(root / FIRST_POOL)
    res = make_result({n: ELIGIBLE for n in eligible}, names=FIRST, pool_sha256=digest)
    rec = E.evaluate(res, E.proposed_order_seed(digest), pool_sha256=digest, names=FIRST, template_sha256=TEMPLATE_1)
    sel = root / L.SELECTION_PATH
    sel.parent.mkdir(parents=True)
    sel.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    monkeypatch.setattr(L, "SELECTION_SHA256", sha(sel.read_bytes()))
    return rec


def plan_file(root, walk_block):
    """The two places of the plan that a combined record is checked against: 2.6's table and 2.11's row."""
    text = ("### 2.6 The walk order\n\n%s\n### 2.11 Freeze record\n\n| field | value |\n|---|---|\n"
            "| the first batch's selection record, SHA-256 | %s |\n\n## 5. Next\n" % (walk_block, L.SELECTION_SHA256))
    (root / L.PRESPEC_PATH).write_text(text, encoding="ascii", newline="\n")


def readme_code():
    (code,) = re.findall(r"(?s)```python\n(.*?)```", (LANE / "README.md").read_text(encoding="ascii"))
    ns = {}
    exec(compile(code, "README.md", "exec"), ns)
    return ns


def job_result(prov, pool, eligible):
    """What screen_job.py writes: its own build_result() over its own run_screen(), with made-up labels."""
    cands = SJ.candidate_list(pool)

    def sample(task, seed):
        kinds = (ELIGIBLE if task.name in eligible else INELIGIBLE)[SJ.SEEDS.index(seed)]
        return kinds, [[SJ.EOS_ID]] * 8
    groups = SJ.run_screen(cands, SJ.SEEDS, sample, lambda text, ids, task: comp(text))
    check_v = [{"name": t.name, "n_alone": 9, "n_after_prompt": 9, "n": 9, "pass": True, "room_for_eos": True}
               for t in cands]
    meta = {k: prov[k] for k in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256")}
    res = SJ.build_result(groups, check_v, cands, dict(meta, job_file_sha256=prov["job_sha256"]))
    return dict(res, run_id=prov["run_id"], stage=prov["stage"])       # filled in by the bake, not in the template


@pytest.mark.parametrize("k1,k2,n", [(14, 9, 20), (4, 7, 11), (3, 5, 8)])
def test_from_the_pool_to_the_combined_record(repo, tmp_path, monkeypatch, capsys, pool, k1, k2, n):
    # 1. the bake, and the baked job's own checks in a process of its own
    job, prov = B.bake("screen_b2", "HEAD", tmp_path / "bake")
    assert (prov["run_id"], prov["pool_sha256"], prov["git_commit"]) == (L.RUN_ID, sha(TEST_POOL), COMMIT)
    assert prov["template_sha256"] == sha(pinned_template())
    env = dict(os.environ, TMP=str(tmp_path), TEMP=str(tmp_path), TMPDIR=str(tmp_path), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-I", "-B", "job.py", "--provenance-only"], cwd=str(job.parent), env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "J5 SCREEN PROVENANCE OK: 24 candidates" in r.stderr, r.stderr[-2000:]
    # 2. the walk table, from the launcher's own --walk, as it goes into the plan
    with pytest.raises(SystemExit, match="no plan is in"):
        L.main(["--walk"])
    out = capsys.readouterr().out
    walk = E.plan_walk(out)
    assert sorted(walk) == sorted(t.name for t in pool.CANDIDATES) and walk != [t.name for t in pool.CANDIDATES]
    first = first_batch(repo, FIRST[5:5 + k1], monkeypatch)
    plan_file(repo, out[out.index("```walk"):])
    assert L.main(["--walk"]) == 0 and "selection_combined" not in capsys.readouterr().out
    # 3. a result, checked as --collect checks it
    names = [t.name for t in pool.CANDIDATES]
    data = json.dumps(job_result(prov, pool, names[:k2])).encode()
    rec = dict(prov)
    kind, bad, _ = L.result_problems(data, dict(rec, snapshot_files={}))
    assert (kind, bad) == ("j5_screen", [])
    run = repo / L.LOCAL
    run.mkdir(parents=True)
    (run / (L.RUN_ID + ".json")).write_bytes(data)
    # 4. the frozen script, by the command line the launcher prints, as a real process in the temp folder
    argv = shlex.split(L.combine_cmd(rec))
    r = subprocess.run([sys.executable] + argv[1:], cwd=str(repo), env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "eligible %d of 24 in this batch; J5 has %d of 20 tasks" % (k2, n) in r.stdout
    both = json.loads((repo / L.COMBINED).read_text(encoding="utf-8"))
    mine = [x for x in walk if x in names[:k2]]
    assert both["eligible_walk"] == first["eligible_walk"] + mine and both["primaries"] == both["eligible_walk"][:20]
    assert both["second"]["walk_order"] == walk and both["second"]["job_file_sha256"] == prov["job_sha256"]
    assert both["first_selection_sha256"] == L.SELECTION_SHA256 and both["short_by"] == 20 - n
    assert both["pools"] == [first["pool_sha256"], prov["pool_sha256"]] and both["below_minimum"] is (n < 10)
    # 5. --walk again, on the record. eligibility.py itself says it didn't compare this batch's walk with a table
    assert both["second"]["walk_checked_against_plan"] is False
    assert L.main(["--walk"]) == 0 and "is in this walk and starts from batch 1's" in capsys.readouterr().out
    # 6. the rows a consumer needs, by the README's own code
    ns = readme_code()
    monkeypatch.chdir(repo)
    if n < 10:
        with pytest.raises(ValueError, match="not a combined record that J5 can run on"):
            ns["rows"]()
        return
    got = ns["rows"]()
    types = dict(FIRST_TYPES, **pool.INPUT_TYPES)
    assert got == [{"task": x, "input_type": types[x], "order": i, "role": "primary"}
                   for i, x in enumerate(both["primaries"])]
    assert [g["order"] for g in got] == list(range(n)) and ns["POOLS"] == (FIRST_POOL, B.POOL_PATH)
    (repo / FIRST_POOL).write_bytes(b"INPUT_TYPES = {}\n")
    with pytest.raises(ValueError, match="isn't the pool that was screened"):
        ns["rows"]()


@pytest.mark.parametrize("off,why,words", [
    ("walk", "Not what the plan fixes: second.walk_order", "the record's walk isn't the plan's table"),
    ("first", "Not what the plan fixes: first_selection_sha256", "starts from another first batch's record")],
    ids=["other_walk", "other_first_record"])
def test_a_record_off_the_plan_is_written_then_refused(repo, tmp_path, monkeypatch, capsys, pool, off, why, words):
    """The frozen script exits 0 and writes a combined record under another numpy's walk, or from a first record that
    changed after the launch. --walk and the README's rows() both refuse it."""
    _, prov = B.bake("screen_b2", "HEAD", tmp_path / "bake")
    first_batch(repo, FIRST[:14], monkeypatch)
    with pytest.raises(SystemExit, match="no plan is in"):
        L.main(["--walk"])
    out = capsys.readouterr().out
    plan_file(repo, out[out.index("```walk"):])
    (repo / L.LOCAL).mkdir(parents=True)
    res = job_result(prov, pool, [t.name for t in pool.CANDIDATES])
    (repo / L.LOCAL / (L.RUN_ID + ".json")).write_text(json.dumps(res), encoding="utf-8")
    monkeypatch.chdir(repo)
    with monkeypatch.context() as m:
        if off == "walk":
            real = E.walk_order
            m.setattr(E, "walk_order", lambda names, seed: real(names, seed)[::-1])
        else:
            sel = repo / L.SELECTION_PATH
            sel.write_bytes(sel.read_bytes() + b"\n")
        assert E.main(shlex.split(L.combine_cmd(prov))[3:]) == 0 and (repo / L.COMBINED).exists()
    with pytest.raises(SystemExit) as e:
        L.main(["--walk"])
    assert why in str(e.value.code) and "nothing is selected from it" in str(e.value.code)
    with pytest.raises(ValueError, match=words):
        readme_code()["rows"]()


def test_the_frozen_script_refuses_a_result_of_another_pool_or_job(repo, tmp_path, monkeypatch, pool):
    """The hashes in the printed command come from the launch record, so a result from another launch is refused."""
    _, prov = B.bake("screen_b2", "HEAD", tmp_path / "bake")
    first_batch(repo, FIRST[:3], monkeypatch)
    res = job_result(prov, pool, [])
    out = repo / L.COMBINED
    monkeypatch.chdir(repo)
    (repo / L.LOCAL).mkdir(parents=True)
    argv = shlex.split(L.combine_cmd(prov))[3:]
    for over in ({"template_sha256": "0" * 64}, {"pool_sha256": "0" * 64}, {"candidates": res["candidates"][::-1]}):
        (repo / L.LOCAL / (L.RUN_ID + ".json")).write_text(json.dumps(dict(res, **over)), encoding="utf-8")
        assert E.main(argv) == 1 and not out.exists(), over
    (repo / L.LOCAL / (L.RUN_ID + ".json")).write_text(json.dumps(res), encoding="utf-8")
    assert E.main(argv) == 0 and out.exists()


def test_the_committed_selection_has_the_pinned_hash_and_a_receipt():
    """Real git, read-only, on this checkout's HEAD. The record's bytes are hashed and nothing else is done with
    them."""
    assert sha(B._git("cat-file", "blob", "HEAD:" + L.SELECTION_PATH)) == L.SELECTION_SHA256
    receipt = B._git("cat-file", "blob", "HEAD:%s.ots" % L.SELECTION_PATH)
    assert L.ots_problem(receipt, bytes.fromhex(L.SELECTION_SHA256)) is None


def test_the_stand_in_pool_is_marked_and_is_no_pool_of_ours(pool):
    """Its names can't be taken for candidates, and another tag gives another walk over the same names."""
    a, b = standin_pool.source(), standin_pool.source("x")
    assert b"STAND-IN POOL, made up for the tests" in a and a != b
    names = re.findall(rb'(?m)^        name="(\w+)",$', a)
    assert len(names) == 24 and all(n.startswith(b"standin_") for n in names)
    assert PINNED or [t.name.encode() for t in pool.CANDIDATES] == names
    assert E.walk_order(names, int(sha(a)[:8], 16)) != E.walk_order(names, int(sha(b)[:8], 16))
    first = {n for n in re.findall(rb'(?m)^        name="(\w+)",$', (ROOT / FIRST_POOL).read_bytes())}
    assert len(first) == 48 and not first & set(names)


def test_the_pool_under_test_shares_no_name_with_batch_1s(pool):
    """The committed pool, once the pin is set. The launcher makes the same check before it spends anything."""
    first = E.pool_names(ROOT / FIRST_POOL, E.SJ.POOL_SHA256)
    assert E.DEFAULT_POOL_FILE == ROOT / FIRST_POOL and len(first) == 48
    assert not set(first) & {t.name for t in pool.CANDIDATES}
