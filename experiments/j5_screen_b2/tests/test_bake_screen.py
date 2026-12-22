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
from conftest import FILE_PIN, LANE, PINNED, ROOT, pinned_template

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
    assert B.pinned_pool_sha(pinned_template()) == SJ.POOL_SHA256
    assert not hasattr(B, "POOL_SHA256")                               # the job's pin is the only one
    assert B.STAGES == ("screen_b2",) and B.run_id("screen_b2") == "j5screen_screen_b2"


def test_an_unset_pin_reads_as_no_pin():
    for bad in ("UNSET", "", "0" * 63, "A" * 64):
        with pytest.raises(RuntimeError, match="pins POOL_SHA256 0 times.*UNSET until"):
            B.pinned_pool_sha(pinned_template(bad))
    assert PINNED or FILE_PIN == "UNSET"


def test_git_ignores_the_run_folder():
    """Real git, on this checkout: a completion can't be committed from there by accident."""
    B._git("check-ignore", "-q", "runs/j5/screen_b2/j5screen_screen_b2.json")            # raises when it isn't


def test_bake_refuses_a_commit_without_the_screen_files(tmp_path):
    """A commit from before this folder existed has no template and no pool, so bake writes nothing."""
    with pytest.raises(RuntimeError):
        B.bake("screen_b2", B.E1B_PACKAGE_COMMIT, tmp_path)
    assert list(tmp_path.iterdir()) == []
    for stage in ("main", "screen"):                                 # "screen" is batch 1's
        with pytest.raises(ValueError, match="stage"):
            B.bake(stage, "HEAD", tmp_path)


class Files(dict):
    """{path: bytes} at the stand-in commit and at HEAD. head holds what differs at HEAD."""
    def __init__(self, *a):
        super().__init__(*a)
        self.head = {}


@pytest.fixture
def fake_commit(monkeypatch, pool_bytes, tmp_path_factory):
    """A stand-in commit whose pool and lock blobs are the working-tree bytes (CR stripped). Its template is this
    folder's with the pin filled, and so is the one in the working tree, a temp folder."""
    files = Files({B.TEMPLATE_PATH: pinned_template(), B.POOL_PATH: pool_bytes,
                   B.LOCK_PATH: (ROOT / B.LOCK_PATH).read_bytes()})
    real_blob, real_git, root = B.blob, B._git, tmp_path_factory.mktemp("root")
    (root / B.TEMPLATE_PATH).parent.mkdir(parents=True)
    (root / B.TEMPLATE_PATH).write_bytes(pinned_template())

    def blob(commit, path):
        if commit == FAKE:
            data = files[path].replace(b"\r\n", b"\n")
            return data
        if commit == "HEAD":
            return files.head.get(path, files[path])
        return real_blob(commit, path)

    def git(*args):
        if args[:2] == ("rev-parse", "--verify") and args[2].startswith(FAKE):
            return (FAKE + "\n").encode()
        with monkeypatch.context() as m:                               # the package comes from the real repository
            m.setattr(B, "ROOT", ROOT)
            return real_git(*args)
    monkeypatch.setattr(B, "blob", blob)
    monkeypatch.setattr(B, "_git", git)
    monkeypatch.setattr(B, "ROOT", root)
    return files


def test_bake_end_to_end_on_a_stand_in_commit(fake_commit, tmp_path):
    job, prov = B.bake("screen_b2", FAKE, tmp_path)
    assert job == tmp_path / "j5screen_screen_b2" / "job.py"
    src = job.read_bytes()
    assert b"\r" not in src and src.startswith(b"# /// script\n")
    assert (job.parent / "job.py.lock").read_bytes() == fake_commit[B.LOCK_PATH].replace(b"\r\n", b"\n")
    assert prov["pool_sha256"] == SJ.POOL_SHA256 and prov["gate_sha256"] == B.E1B_GATE_SHA256
    assert prov["lock_sha256"] == B.E1B_LOCK_SHA256 and prov["package_commit"] == B.E1B_PACKAGE_COMMIT
    assert prov["job_sha256"] == B.sha256(src)
    text = src.decode("ascii")
    for k, v in (("RUN_ID", "j5screen_screen_b2"), ("STAGE", "screen_b2"), ("GIT_COMMIT", FAKE),
                 ("PACKAGE_SHA256", prov["package_sha256"]), ("TEMPLATE_SHA256", prov["template_sha256"])):
        assert re.search(r'%s = "%s"|"%s"' % (k, v, v), text), k
    json.dumps(prov)


def test_bake_refuses_while_the_pin_is_unset(fake_commit, tmp_path):
    """Committed and unset, in the working tree and at the commit alike: nothing is written."""
    fake_commit[B.TEMPLATE_PATH] = pinned_template("UNSET")
    (B.ROOT / B.TEMPLATE_PATH).write_bytes(pinned_template("UNSET"))
    with pytest.raises(RuntimeError, match="UNSET until the pool is committed"):
        B.bake("screen_b2", FAKE, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_bake_refuses_a_pool_that_changed_at_head(fake_commit, tmp_path):
    fake_commit.head[B.POOL_PATH] = fake_commit[B.POOL_PATH] + b"# changed\n"
    with pytest.raises(RuntimeError, match="the pool at HEAD has SHA-256"):
        B.bake("screen_b2", FAKE, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_bake_refuses_a_changed_pool(fake_commit, tmp_path):
    fake_commit[B.POOL_PATH] = fake_commit[B.POOL_PATH] + b"# changed\n"
    with pytest.raises(RuntimeError, match="not the template's pin"):
        B.bake("screen_b2", FAKE, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_bake_refuses_a_changed_lock(fake_commit, tmp_path):
    fake_commit[B.LOCK_PATH] = fake_commit[B.LOCK_PATH] + b"#\n"
    with pytest.raises(RuntimeError, match="E1b's lock"):
        B.bake("screen_b2", FAKE, tmp_path)


def test_bake_refuses_a_template_that_differs_from_its_commit(fake_commit, tmp_path):
    fake_commit[B.TEMPLATE_PATH] = fake_commit[B.TEMPLATE_PATH] + b"# changed\n"
    with pytest.raises(RuntimeError, match="differs from its committed version"):
        B.bake("screen_b2", FAKE, tmp_path)

