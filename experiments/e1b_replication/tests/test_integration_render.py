"""Integration tests 9.5(a) and 9.5(b) of experiments/PAID_BUILD_1218_CONTRACT.md: both hosts' templates against
E1b's, and both hosts' rider blocks against contract 2.3. ASCII only. In-process and fast: render() is pure.

E1b's template is read from git (read-only cat-file of scripts/e1b_job.py at E1b's package commit) and cut with ast,
not with the hosts' own slicing, so the comparison doesn't share code with what it checks. The replication's modules
come from Lane R's draft clone (conftest puts it first on sys.path); FR-6's fr6_job.py is loaded by path from the
working tree under a private name, and is always given the clone's rider_bundle module (rb=, strip_riders=), so it
never imports a second copy. No file is written and no AWS is touched.
"""
import ast
import base64
import gzip
import hashlib
import importlib.util
import re
import subprocess
import sys

import pytest

from conftest import LANE, REPO

E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"
CONTRACT = REPO / "experiments" / "PAID_BUILD_1218_CONTRACT.md"
FR6_JOB = REPO / "experiments" / "fr6_benign_shift" / "fr6_job.py"
NAMES = ("unpack", "setup", "attach", "result")
REPL_COMPONENTS = ("logv2", "hq", "pa")
FR6_COMPONENTS = ("logv2", "pa")


def _git_bytes(*args):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-400:]
    return r.stdout


def _uv_by_ast(src_bytes):
    """The UV string of a template file, cut with ast (not with the hosts' "\\nUV = r'''" slicing)."""
    for node in ast.parse(src_bytes.decode("ascii")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "UV" for t in node.targets):
            return node.value.value
    raise AssertionError("no UV assignment")


def _contract_blocks():
    """The four ```python blocks of contract section 2.3, in order."""
    text = CONTRACT.read_text(encoding="utf-8").replace("\r\n", "\n")
    i = text.index("### 2.3 ")
    j = text.index("### 2.4 ", i)
    return re.findall(r"^```python\n(.*?)\n```$", text[i:j], flags=re.S | re.M)


@pytest.fixture(scope="module")
def J(clone):
    import e1b_repl_job
    assert str(e1b_repl_job.__file__).startswith(str(clone.root)), e1b_repl_job.__file__
    return e1b_repl_job


@pytest.fixture(scope="module")
def RB(J):
    rb = J._rb()
    assert str(rb.__file__).startswith(str(J.ROOT)), rb.__file__
    return rb


@pytest.fixture(scope="module")
def J6():
    spec = importlib.util.spec_from_file_location("integ_fr6_job", str(FR6_JOB))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def e1b_uv():
    raw = _git_bytes("cat-file", "blob", "%s:scripts/e1b_job.py" % E1B_COMMIT)
    assert hashlib.sha256(raw).hexdigest() == E1B_TEMPLATE_SHA256
    return _uv_by_ast(raw)


@pytest.fixture(scope="module")
def subs(J):
    """E1b's 11 substitutions with production-shaped values: the package is E1b's, archived as bake() archives it."""
    tar = J.package_tar(J.E1B_PACKAGE_COMMIT)
    return {"__PKG_B64__": base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii"),
            "__ARM__": "judge", "__TASK__": "count_vowels", "__SEED__": "1399", "__STAGE__": "smoke_b",
            "__RUN_ID__": J.run_id("judge", "count_vowels", 1399, "smoke_b"), "__GIT_COMMIT__": "c" * 40,
            "__PACKAGE_SHA256__": hashlib.sha256(tar).hexdigest(), "__TEMPLATE_SHA256__": "2" * 64,
            "__LOCK_SHA256__": J.E1B_LOCK_SHA256, "__GATE_SHA256__": J.E1B_GATE_SHA256}


@pytest.fixture(scope="module")
def tar(RB):
    return RB.build_bundle(RB.worktree_reader(REPO))


def _render_e1b(e1b_uv, subs, keys):
    out = e1b_uv
    for k in keys:
        assert out.count(k) == 1, k
        out = out.replace(k, subs[k])
    return out


def _with_rider_subs(text, components, RB, tar):
    return (text.replace("__RIDER_COMPONENTS__", ",".join(components))
            .replace("__RIDER_B64__", RB.bundle_b64(tar)).replace("__RIDER_SHA256__", RB.bundle_sha256(tar)))


# ------------------------------------------------------------------------------------------ 9.5(a)
def test_a_rider_off_render_is_e1b_rendered_with_the_same_subs(J, e1b_uv, subs):
    off = J.render(J.UV, subs, (), None)
    assert off == _render_e1b(e1b_uv, subs, J._PLACEHOLDERS)
    assert "RIDER-" not in off and "__RIDER_" not in off


def test_a_rider_on_minus_blocks_and_rider_subs_is_rider_off(J, J6, RB, subs, tar):
    off = J.render(J.UV, subs, (), None)
    on = J.render(J.UV, subs, REPL_COMPONENTS, tar)
    assert RB.strip_riders(on) == off
    assert J6.strip_rider_blocks(on) == off             # FR-6's restatement of the strip agrees with Lane D's
    for name in NAMES:                                 # what was removed: the 2.3 blocks with the three rider subs
        assert J6.rider_block(name, on) == _with_rider_subs(RB.RIDER_BLOCK_TEXT[name], REPL_COMPONENTS, RB, tar)
    assert on.count(RB.bundle_sha256(tar)) == 1 and on.count(RB.bundle_b64(tar)) == 1


def test_a_fr6_strip_all_gives_e1b_rendered(J6, RB, e1b_uv, subs, tar):
    plan = J6.stage_plan("smoke")[0]
    s6 = dict(subs, __ARM__=J6.ARM, __STAGE__=plan["stage"], __RUN_ID__=plan["run_id"])
    s6.update(J6.fr6_subs(plan))
    want = _render_e1b(e1b_uv, s6, J6._PLACEHOLDERS)
    on = J6.render(J6.UV, s6, FR6_COMPONENTS, tar, rb=RB)
    off = J6.render(J6.UV, s6, (), None, rb=RB)
    assert J6.strip_all(on, RB.strip_riders) == want
    assert J6.strip_fr6(off) == want
    assert RB.strip_riders(J6.strip_fr6(on)) == J6.strip_fr6(off)


# ------------------------------------------------------------------------------------------ 9.5(b)
def test_b_blocks_equal_contract_2_3_at_their_anchors_in_both_hosts(J, J6, RB, e1b_uv):
    blocks = _contract_blocks()
    assert blocks == [RB.RIDER_BLOCK_TEXT[n] for n in NAMES]
    assert RB.check_host_blocks(J.UV) == []
    assert RB.check_host_blocks(J6.UV) == []
    for name in NAMES:
        assert J6.rider_block(name, J.UV) == RB.RIDER_BLOCK_TEXT[name]
        assert J6.rider_block(name, J6.UV) == RB.RIDER_BLOCK_TEXT[name]
    # the replication's template is E1b's with the blocks put at the anchors, and FR-6's is too once its FR6 parts go
    assert RB.insert_riders(e1b_uv) == J.UV
    assert RB.insert_riders(e1b_uv) == J6.strip_fr6(J6.UV)


def test_b_one_reader_gives_one_bundle(RB, J6):
    read = RB.worktree_reader(REPO)
    t1, t2 = RB.build_bundle(read), RB.build_bundle(read)
    assert t1 == t2 and RB.bundle_sha256(t1) == RB.bundle_sha256(t2)
    assert RB.bundle_b64(t1) == RB.bundle_b64(t2)
    members = RB.bundle_members(t1)
    for src, dest in RB.BUNDLE_FILES:
        assert members[dest] == (b"" if src is None else read(src)), dest
    # FR-6 names the same sources for its pins, so a freeze of either host pins the bytes the other embeds
    srcs = tuple(s for s, _ in RB.BUNDLE_FILES if s is not None)
    f6_sources = _fr6_bundle_sources()
    assert sorted(srcs) == sorted(f6_sources)


def _fr6_bundle_sources():
    """launch_fr6_aws.BUNDLE_SOURCES, read with ast (importing that launcher would parse the real bucket)."""
    src = (REPO / "experiments" / "fr6_benign_shift" / "launch_fr6_aws.py").read_bytes().decode("ascii")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "BUNDLE_SOURCES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("no BUNDLE_SOURCES")


def test_b_both_hosts_embed_the_same_bundle_text(J, J6, RB, subs, tar):
    """With one bundle, the two hosts' rider-on jobs carry the same unpack, setup, attach and result text but for
    the components string."""
    plan = J6.stage_plan("smoke")[0]
    s6 = dict(subs)
    s6.update(J6.fr6_subs(plan))
    on_r = J.render(J.UV, subs, REPL_COMPONENTS, tar)
    on_f = J6.render(J6.UV, s6, FR6_COMPONENTS, tar, rb=RB)
    for name in NAMES:
        a, b = J6.rider_block(name, on_r), J6.rider_block(name, on_f)
        assert a.replace(",".join(REPL_COMPONENTS), "<C>") == b.replace(",".join(FR6_COMPONENTS), "<C>"), name
    assert sys.modules.get("rider_bundle") is RB
