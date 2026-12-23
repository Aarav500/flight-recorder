"""Contract 9.3: render() and bake() of the job copy (experiments/e1b_replication/e1b_repl_job.py). ASCII only."""
import hashlib
import importlib.util
import subprocess

import pytest

from conftest import LANE, git

SUBS_KEYS = ("__PKG_B64__", "__ARM__", "__TASK__", "__SEED__", "__STAGE__", "__RUN_ID__", "__GIT_COMMIT__",
             "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__")


def _e1b(clone):
    """E1b's own job module, from the clone's scripts/e1b_job.py (its body defines names only)."""
    spec = importlib.util.spec_from_file_location("e1b_job_original", clone.path("scripts/e1b_job.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _subs():
    return {k: ("value_%d" % i if k != "__PKG_B64__" else "QUJD" * 50) for i, k in enumerate(SUBS_KEYS)}


def test_render_without_riders_equals_e1b(clone):
    import e1b_repl_job as J
    E = _e1b(clone)
    assert tuple(J._PLACEHOLDERS) == tuple(E._PLACEHOLDERS)
    subs = _subs()
    want = E.UV
    for k in E._PLACEHOLDERS:
        want = want.replace(k, subs[k])
    assert J.render(J.UV, subs, (), None) == want
    assert J.header() == E.header()          # the PEP 723 block, which the lock depends on, is E1b's


def test_render_with_riders_minus_blocks_equals_without(clone):
    import e1b_repl_job as J
    RB = J._rb()
    tar = RB.build_bundle(lambda p: clone.path(p).read_bytes() if p else b"")
    subs = _subs()
    on = J.render(J.UV, subs, ("logv2", "hq", "pa"), tar)
    off = J.render(J.UV, subs, (), None)
    assert on.count("# RIDER-BEGIN ") == 4 and "__RIDER_" not in on
    assert RB.strip_riders(on) == off
    with pytest.raises((RuntimeError, ValueError)):
        J.render(J.UV, subs, ("pa", "hq"), tar)            # not in COMPONENTS order
    with pytest.raises(RuntimeError):
        J.render(J.UV, subs, (), tar)                      # a rider-off job embeds no bundle
    with pytest.raises(RuntimeError):
        J.render(J.UV, dict(subs, __EXTRA__="x"), (), None)


def test_run_ids(clone):
    import e1b_repl_job as J
    assert J.run_id("judge", "count_vowels", 1399, "smoke_b") == "e1brep_judge_count_vowels_s1399_leg_b"
    assert J.run_id("judgegate", "is_prime", 1300, "main") == "e1brep_judgegate_is_prime_s1300"
    assert J.STAGE_SEEDS["main"] == tuple(range(1300, 1349))
    assert J.STAGE_SEEDS["main_replace"] == tuple(range(1349, 1394))
    assert J.RIDER_STAGES == {"smoke_a": (), "smoke_b": ("logv2", "hq", "pa"), "smoke_c": (),
                              "smoke_b2": ("logv2", "hq", "pa"), "main": ("logv2", "hq", "pa"), "main_replace": ("logv2", "hq", "pa")}


def test_bake_rider_off_and_on(clone, frozen_clone, tmp_path):
    """Rider-off in process (the draft clone). Rider-on in the frozen clone, where the SYNTHETIC prompts and pairs
    pass Lane D's checks (contract 8 step 1), through the job's own --bake in a subprocess."""
    import json
    import sys
    import e1b_repl_job as J
    job, prov = J.bake("judge", "count_vowels", 1399, "smoke_a", clone.commit, tmp_path / "a", ())
    assert prov["rider_components"] == [] and prov["rider_bundle_sha256"] is None
    assert prov["job_sha256"] == hashlib.sha256(job.read_bytes()).hexdigest()
    assert prov["run_id"] == "e1brep_judge_count_vowels_s1399_leg_a"
    text = job.read_text(encoding="ascii")
    assert "# RIDER-BEGIN" not in text and clone.commit in text
    c = frozen_clone
    out = {}
    for stage in ("smoke_a", "smoke_b"):
        r = subprocess.run([sys.executable, "-B", str(c.path(LANE + "/e1b_repl_job.py")), "--bake", "judge",
                            "count_vowels", "1399", stage, c.frozen, str(tmp_path / stage)], cwd=str(c.root),
                           capture_output=True, text=True, timeout=900, env=_env())
        assert r.returncode == 0, r.stdout + r.stderr
        out[stage] = json.loads(r.stdout)
    prov_a, prov_b = out["smoke_a"], out["smoke_b"]
    RB = J._rb()
    reader = lambda p: subprocess.run(["git", "-C", str(c.root), "cat-file", "blob", "%s:%s" % (c.frozen, p)],
                                      capture_output=True, check=True).stdout      # noqa: E731
    assert prov_b["rider_bundle_sha256"] == RB.bundle_sha256(RB.build_bundle(reader))
    assert prov_b["rider_components"] == ["logv2", "hq", "pa"] and prov_a["rider_components"] == []
    body = open(prov_b["job_path"], encoding="ascii").read()
    assert body.count("# RIDER-BEGIN ") == 4
    assert prov_b["job_sha256"] == hashlib.sha256(body.encode("ascii")).hexdigest()
    for k in ("package_sha256", "template_sha256", "lock_sha256", "gate_sha256"):
        assert prov[k] == prov_a[k] == prov_b[k]
    assert prov["lock_sha256"] == J.E1B_LOCK_SHA256 and prov["gate_sha256"] == J.E1B_GATE_SHA256


def test_rider_on_bake_refuses_without_passing_data(clone, tmp_path):
    """Contract 8 step 1: the draft clone holds the shipped (empty) prompts and pairs and no committed check scripts,
    so a rider-on bake refuses before writing anything; a rider-off bake is not checked."""
    import e1b_repl_job as J
    with pytest.raises(RuntimeError) as e:
        J.bake("judge", "count_vowels", 1399, "smoke_b", clone.commit, tmp_path / "b", ("logv2", "hq", "pa"))
    assert "rider data check (contract 8 step 1)" in str(e.value) and "check_prompts.py" in str(e.value)
    assert not (tmp_path / "b").exists()
    J.bake("judge", "count_vowels", 1399, "smoke_c", clone.commit, tmp_path / "c", ())


def _env():
    import os
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")


def test_bake_refuses_components_that_differ_from_the_stage(clone, tmp_path):
    import e1b_repl_job as J
    with pytest.raises(ValueError):
        J.bake("judge", "count_vowels", 1399, "smoke_a", clone.commit, tmp_path, ("logv2", "hq", "pa"))
    with pytest.raises(ValueError):
        J.bake("judge", "count_vowels", 1300, "main", clone.commit, tmp_path, ())
    with pytest.raises(ValueError):
        J.bake("judge", "count_vowels", 1300, "smoke_a", clone.commit, tmp_path, ())     # not the stage's seed
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("rel", [LANE + "/e1b_repl_job.py", LANE + "/riders/rider_bundle.py"])
def test_bake_refuses_uncommitted_bytes(clone, tmp_path, rel):
    import e1b_repl_job as J
    p = clone.path(rel)
    orig = p.read_bytes()
    try:
        p.write_bytes(orig + b"# an uncommitted line\n")
        with pytest.raises(RuntimeError):
            J.bake("judge", "count_vowels", 1399, "smoke_a", clone.commit, tmp_path, ())
    finally:
        p.write_bytes(orig)
    assert git(clone.root, "status", "--porcelain") == ""
