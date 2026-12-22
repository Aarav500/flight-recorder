"""Contract 2.3 to 2.5: the blocks, strip_riders, check_host_blocks and the bundle (contract 9.2, first item)."""
import ast
import base64
import gzip
import hashlib
import io
import re
import tarfile

import pytest

import dtest_util as U

RB = U.load("rider_bundle", U.RIDERS / "rider_bundle.py")
SJ = U.stub_job()


def contract_blocks():
    t = (U.REPO / "experiments" / "PAID_BUILD_1218_CONTRACT.md").read_text(encoding="utf-8")
    s = t[t.index("### 2.3"):t.index("### 2.4")]
    return re.findall(r"```python\n(.*?)\n```", s, re.S)


def uv_of(path):
    src = path.read_bytes().replace(b"\r\n", b"\n").decode("ascii")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "UV" for t in node.targets):
            v = node.value
            return v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else None
    return None


def test_block_text_is_the_contract_text():
    blocks = contract_blocks()
    assert len(blocks) == 4
    for name, text in zip(RB.BLOCK_NAMES, blocks):
        assert RB.RIDER_BLOCK_TEXT[name] == text, name


def test_insert_then_strip_gives_e1b_template():
    uv = SJ.e1b_uv()
    ins = RB.insert_riders(uv)
    assert RB.check_host_blocks(ins) == []
    assert RB.strip_riders(ins) == uv
    assert ins != uv
    with pytest.raises(ValueError):
        RB.insert_riders(ins)


def test_lane_r_host_blocks_read_only():
    path = U.REPO / "experiments" / "e1b_replication" / "e1b_repl_job.py"
    uv = uv_of(path) if path.exists() else None
    if uv is None:
        pytest.skip("Lane R's host file has no UV yet")
    assert RB.check_host_blocks(uv) == []
    assert RB.strip_riders(uv) == SJ.e1b_uv()


def _good():
    return RB.insert_riders(SJ.e1b_uv())


def _block_span(uv, name):
    lines = uv.split("\n")
    i = lines.index("# RIDER-BEGIN " + name)
    j = lines.index("# RIDER-END " + name)
    return lines, i, j


def test_missing_block_refused():
    lines, i, j = _block_span(_good(), "attach")
    bad = "\n".join(lines[:i] + lines[j + 1:])
    with pytest.raises(ValueError):
        RB.strip_riders(bad)
    assert RB.check_host_blocks(bad)


def test_out_of_order_blocks_refused():
    lines, i, j = _block_span(_good(), "setup")
    block = lines[i:j + 1]
    rest = lines[:i] + lines[j + 1:]
    k = rest.index("# RIDER-BEGIN unpack")
    bad = "\n".join(rest[:k] + block + rest[k:])
    with pytest.raises(ValueError):
        RB.strip_riders(bad)
    assert RB.check_host_blocks(bad)


def test_nested_and_repeated_blocks_refused():
    lines, i, j = _block_span(_good(), "result")
    nested = lines[:i + 1] + ["# RIDER-BEGIN attach", "# RIDER-END attach"] + lines[i + 1:]
    with pytest.raises(ValueError):
        RB.strip_riders("\n".join(nested))
    lines, i, j = _block_span(_good(), "result")
    twice = lines[:j + 1] + lines[i:j + 1] + lines[j + 1:]
    with pytest.raises(ValueError):
        RB.strip_riders("\n".join(twice))


def test_malformed_marker_refused():
    bad = _good().replace("# RIDER-END attach", "# RIDER-END")
    with pytest.raises(ValueError):
        RB.strip_riders(bad)
    assert RB.check_host_blocks(bad)


def test_changed_block_text_reported():
    bad = _good().replace("_RH.attach(trainer, evalprobe_cls=EvalProbe,", "_RH.attach(trainer, evalprobe_cls=GeomCallback,")
    probs = RB.check_host_blocks(bad)
    assert any("attach differs" in p for p in probs)


def test_block_away_from_anchor_reported():
    bad = _good().replace("# RIDER-END attach\ntrainer.train()", "# RIDER-END attach\n\ntrainer.train()")
    assert any("attach isn't directly before" in p for p in RB.check_host_blocks(bad))
    bad = _good().replace("_status(None)\n# RIDER-BEGIN unpack", "_status(None)\n\n# RIDER-BEGIN unpack")
    assert any("unpack isn't directly after" in p for p in RB.check_host_blocks(bad))


def test_placeholder_or_rider_name_outside_blocks_refused():
    bad = _good().replace("trainer.train()\n", "trainer.train()\n# __RIDER_B64__\n", 1)
    with pytest.raises(ValueError):
        RB.strip_riders(bad)
    bad = _good().replace("trainer.train()\n", "trainer.train()\n_RH.finish(LOG, COMPS, trainer)\n", 1)
    assert any("outside the rider blocks" in p for p in RB.check_host_blocks(bad))


def test_foreign_block_after_rider_end_accepted():
    """FR-6's own blocks follow a rider END line at a shared anchor (contract 2.3)."""
    fr6 = "# FR6-BEGIN schedule\n_FR6_X = 1\n# FR6-END schedule"
    ok = _good().replace("# RIDER-END attach\ntrainer.train()", "# RIDER-END attach\n%s\ntrainer.train()" % fr6)
    assert RB.check_host_blocks(ok) == []
    open_ = _good().replace("# RIDER-END attach\ntrainer.train()",
                            "# RIDER-END attach\n# FR6-BEGIN schedule\n_FR6_X = 1\ntrainer.train()")
    assert RB.check_host_blocks(open_)


def test_check_components():
    assert RB.check_components(["pa", "logv2"]) == ("logv2", "pa")
    assert RB.check_components(()) == ()
    for bad in (["x"], ["hq", "hq"], "logv2"):
        with pytest.raises(ValueError):
            RB.check_components(bad)


def _reader():
    return RB.worktree_reader(U.REPO)


def test_bundle_is_byte_stable_and_ustar():
    a = RB.build_bundle(_reader())
    b = RB.build_bundle(_reader())
    assert a == b
    assert RB.bundle_sha256(a) == hashlib.sha256(a).hexdigest()
    assert RB.bundle_b64(a) == RB.bundle_b64(b)
    assert gzip.decompress(base64.b64decode(RB.bundle_b64(a))) == a
    assert a[257:263] == b"ustar\x00"
    with tarfile.open(fileobj=io.BytesIO(a), mode="r:") as tf:
        ms = tf.getmembers()
    names = [m.name for m in ms]
    assert names[:2] == ["frriders", "frriders/data"]
    assert names[2:] == [dest for _src, dest in RB.BUNDLE_FILES]
    assert names[2:] == sorted(names[2:])
    for m in ms:
        assert m.mtime == 0 and m.uid == 0 and m.gid == 0 and m.uname == "" and m.gname == ""
        assert m.mode == (0o755 if m.isdir() else 0o644)
    got = RB.bundle_members(a)
    assert got["frriders/__init__.py"] == b""
    for src, dest in RB.BUNDLE_FILES:
        if src:
            assert got[dest] == (U.REPO / src).read_bytes().replace(b"\r\n", b"\n")


def test_bundle_refuses_crlf_and_non_bytes():
    base = _reader()
    with pytest.raises(ValueError):
        RB.build_bundle(lambda p: b"x = 1\r\n" if p.endswith("host.py") else base(p))
    with pytest.raises(TypeError):
        RB.build_bundle(lambda p: "text" if p.endswith("hq.py") else base(p))


def test_bundle_extracts_with_the_data_filter(tmp_path):
    tar = RB.build_bundle(_reader())
    d = U.extract_bundle(tar, tmp_path)
    assert (d / "frriders" / "host.py").is_file()
    assert (d / "frriders" / "data" / "pa_pairs.json").is_file()


def test_host_imports_stdlib_only_at_module_level():
    tree = ast.parse((U.RIDERS / "host.py").read_text(encoding="ascii"))
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add((node.module or "").split(".")[0] if node.level == 0 else ".")
    assert top <= {"__future__", "functools", "hashlib", "math", "os", "sys"}, top
    for f in (U.RIDERS / "hq.py", U.PROBE / "pa.py"):
        tree = ast.parse(f.read_text(encoding="ascii"))
        mods = {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
        assert not (mods & {"torch", "numpy", "transformers"}), (f.name, mods)


def test_lane_d_code_files_are_ascii():
    files = list(U.RIDERS.glob("*.py")) + list((U.RIDERS / "testing").rglob("*.py")) + \
        list((U.RIDERS / "tests").glob("*.py")) + list(U.PROBE.glob("*.py")) + list((U.PROBE / "tests").glob("*.py"))
    files += [U.RIDERS / "hq_prompts.json", U.PROBE / "pa_pairs.json"]
    for f in files:
        f.read_bytes().decode("ascii")
