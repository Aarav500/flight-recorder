"""bake_screen.py with read-only git only. bake() runs against a stand-in commit whose blobs are the working-tree
files, so no commit is made. DESIGN CHECK only."""
from __future__ import annotations

import io
import json
import re
import tarfile

import pytest

import bake_screen as B
import screen_job as SJ
from conftest import LANE, ROOT, pool_dir

FAKE = "f" * 40


@pytest.fixture(scope="module")
def e1b_template():
    return B.blob(B.E1B_PACKAGE_COMMIT, B.E1B_TEMPLATE_PATH)


def test_e1b_pins_hold_at_the_package_commit(e1b_template):
    assert B.sha256(e1b_template) == B.E1B_TEMPLATE_SHA256
    assert B._git("rev-parse", "%s:%s" % (B.E1B_PACKAGE_COMMIT, B.PACKAGE_DIR)).decode().strip() == B.E1B_PACKAGE_TREE
    assert B.sha256(B.blob(B.E1B_PACKAGE_COMMIT, B.LOCK_PATH)) == B.E1B_LOCK_SHA256
    assert B.sha256(B.blob(B.E1B_PACKAGE_COMMIT, B.GATE_PATH)) == B.E1B_GATE_SHA256


def test_header_is_e1bs_pep723_block(e1b_template):
    h = B.e1b_header(e1b_template)
    assert h.startswith("# /// script\n") and h.endswith("# ///\n")
    assert 'requires-python = "==3.12.*"' in h and '"trl==1.14.2"' in h and '"transformers==5.19.0"' in h
    assert ("UV = r'''" + h) in e1b_template.decode("ascii")


def test_package_tar_is_e1bs_package():
    tar = B.package_tar(B.E1B_PACKAGE_COMMIT)
    B.check_package(tar, B.blob(B.E1B_PACKAGE_COMMIT, B.GATE_PATH))
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        names = t.getnames()
    assert all(n.startswith("flightrecorder") for n in names)
    assert B.package_tar(B.E1B_PACKAGE_COMMIT) == tar                  # byte-stable


def test_check_package_refuses_a_changed_gate():
    tar = B.package_tar(B.E1B_PACKAGE_COMMIT)
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as src, tarfile.open(fileobj=out, mode="w") as dst:
        for m in src.getmembers():
            data = src.extractfile(m).read() if m.isfile() else None
            if m.name == B.GATE_PATH:
                data += b"# changed\n"
                m.size = len(data)
            dst.addfile(m, io.BytesIO(data) if data is not None else None)
    with pytest.raises(RuntimeError, match="not E1b's"):
        B.check_package(out.getvalue())


def _subs(**over):
    s = {k: "v_" + k.strip("_").lower() for k in B.PLACEHOLDERS}
    s.update(over)
    return s


def test_render_refusals(e1b_template):
    h = B.e1b_header(e1b_template)
    t = (LANE / "screen_job.py").read_text(encoding="ascii")
    out = B.render(h, t, _subs())
    assert out.startswith(h) and "__RUN_ID__" not in out and "v_run_id" in out
    with pytest.raises(RuntimeError, match="PEP 723"):
        B.render("# x\n", t, _subs())
    with pytest.raises(RuntimeError, match="already carries"):
        B.render(h, h + t, _subs())
    with pytest.raises(RuntimeError, match="are not the placeholders"):
        B.render(h, t, {k: v for k, v in _subs().items() if k != "__STAGE__"})
    with pytest.raises(RuntimeError, match="appears 2 times"):
        B.render(h, t + "\n# __STAGE__\n", _subs())
    with pytest.raises(RuntimeError, match="unsubstituted"):
        B.render(h, t, _subs(__STAGE__="__LEFT_OVER__"))


def test_template_and_builder_agree():
    assert B.pinned_pool_sha((LANE / "screen_job.py").read_bytes()) == SJ.POOL_SHA256
    assert not hasattr(B, "POOL_SHA256")                               # the job's pin is the only one
    assert B.STAGES == ("screen",) and B.run_id("screen") == "j5screen_screen"


def test_bake_refuses_a_commit_without_the_screen_files(tmp_path):
    """At HEAD today the template and the pool aren't committed, so bake refuses before writing anything."""
    have = B._git("ls-tree", "--name-only", "HEAD", B.TEMPLATE_PATH, B.POOL_PATH).decode().split()
    if len(have) == 2:
        pytest.skip("both files are committed at HEAD")
    with pytest.raises(RuntimeError):
        B.bake("screen", "HEAD", tmp_path)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="stage"):
        B.bake("main", "HEAD", tmp_path)


@pytest.fixture
def fake_commit(monkeypatch, pool_bytes):
    """A stand-in commit whose template, pool and lock blobs are the working-tree bytes (CR stripped)."""
    files = {B.TEMPLATE_PATH: (LANE / "screen_job.py").read_bytes(), B.POOL_PATH: pool_bytes,
             B.LOCK_PATH: (ROOT / B.LOCK_PATH).read_bytes()}
    real_blob, real_git = B.blob, B._git

    def blob(commit, path):
        if commit == FAKE:
            data = files[path].replace(b"\r\n", b"\n")
            return data
        return real_blob(commit, path)

    def git(*args):
        if args[:2] == ("rev-parse", "--verify") and args[2].startswith(FAKE):
            return (FAKE + "\n").encode()
        return real_git(*args)
    monkeypatch.setattr(B, "blob", blob)
    monkeypatch.setattr(B, "_git", git)
    return files


def test_bake_end_to_end_on_a_stand_in_commit(fake_commit, tmp_path):
    job, prov = B.bake("screen", FAKE, tmp_path)
    assert job == tmp_path / "j5screen_screen" / "job.py"
    src = job.read_bytes()
    assert b"\r" not in src and src.startswith(b"# /// script\n")
    assert (job.parent / "job.py.lock").read_bytes() == fake_commit[B.LOCK_PATH].replace(b"\r\n", b"\n")
    assert prov["pool_sha256"] == SJ.POOL_SHA256 and prov["gate_sha256"] == B.E1B_GATE_SHA256
    assert prov["lock_sha256"] == B.E1B_LOCK_SHA256 and prov["package_commit"] == B.E1B_PACKAGE_COMMIT
    assert prov["job_sha256"] == B.sha256(src)
    text = src.decode("ascii")
    for k, v in (("RUN_ID", "j5screen_screen"), ("STAGE", "screen"), ("GIT_COMMIT", FAKE),
                 ("PACKAGE_SHA256", prov["package_sha256"]), ("TEMPLATE_SHA256", prov["template_sha256"])):
        assert re.search(r'%s = "%s"|"%s"' % (k, v, v), text), k
    json.dumps(prov)


def test_bake_refuses_a_changed_pool(fake_commit, tmp_path):
    fake_commit[B.POOL_PATH] = fake_commit[B.POOL_PATH] + b"# changed\n"
    with pytest.raises(RuntimeError, match="not the template's pin"):
        B.bake("screen", FAKE, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_bake_refuses_a_changed_lock(fake_commit, tmp_path):
    fake_commit[B.LOCK_PATH] = fake_commit[B.LOCK_PATH] + b"#\n"
    with pytest.raises(RuntimeError, match="E1b's lock"):
        B.bake("screen", FAKE, tmp_path)


def test_bake_refuses_a_template_that_differs_from_its_commit(fake_commit, tmp_path):
    fake_commit[B.TEMPLATE_PATH] = fake_commit[B.TEMPLATE_PATH] + b"# changed\n"
    with pytest.raises(RuntimeError, match="differs from its committed version"):
        B.bake("screen", FAKE, tmp_path)


def test_pool_dir_is_found():
    assert pool_dir() is not None, "set J5_POOL_DIR or commit the pool"
