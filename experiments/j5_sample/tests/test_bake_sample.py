"""bake_sample.py on a stand-in commit made of the working tree's bytes. No git process: _proc() is replaced by a
function that answers the bake's git reads. The baked job's own checks run here too, in this process, and its scoring
process runs for real on a few of the pool's tasks."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import bake_sample as B
import sample_job as SJ
from conftest import GUARD, LANE, ROOT, Blocked

FAKE = "c" * 40
SCREEN_BAKE = ROOT / "experiments" / "j5_screen" / "bake_screen.py"
SCREEN_BAKE_SHA256 = "6ffa65d0a8d3922f2a6df1a99440ee244d21567e4509c50d138c4df8a43cef63"
SELECTION = "5" * 64


def lf(path):
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n")


@pytest.fixture(scope="module")
def package():
    """A tar of the working tree's flightrecorder/ Python files. Its gate is E1b's; bake() checks that."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for p in sorted((ROOT / "flightrecorder").rglob("*.py")):
            data = p.read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(p.relative_to(ROOT).as_posix())
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def commit(monkeypatch, pool_bytes, package):
    """What git answers: files at the stand-in commit, files at E1b's, the tree id and the archive."""
    c = {"here": {B.TEMPLATE_PATH: lf(B.TEMPLATE_PATH), B.POOL_PATH: pool_bytes, B.LOCK_PATH: lf(B.LOCK_PATH)},
         "e1b": {B.E1B_TEMPLATE_PATH: lf(B.E1B_TEMPLATE_PATH), B.GATE_PATH: lf(B.GATE_PATH)},
         "tree": B.E1B_PACKAGE_TREE, "tar": package}

    def proc(argv):
        assert argv[:4] == ["git", "--no-optional-locks", "-C", str(ROOT)]
        a, out = argv[4:], None
        if a == ["rev-parse", "--verify", FAKE + "^{commit}"]:
            out = (FAKE + "\n").encode()
        elif a == ["rev-parse", "%s:flightrecorder" % B.E1B_PACKAGE_COMMIT]:
            out = (c["tree"] + "\n").encode()
        elif a[:2] == ["cat-file", "blob"]:
            rev, path = a[2].split(":", 1)
            out = {FAKE: c["here"], B.E1B_PACKAGE_COMMIT: c["e1b"]}[rev].get(path)
        elif "archive" in a:
            assert a[-3:] == ["--format=tar", B.E1B_PACKAGE_COMMIT, "flightrecorder/"]
            out = c["tar"]
        return subprocess.CompletedProcess(argv, 0 if out is not None else 128, out or b"", b"" if out else b"no")
    monkeypatch.setattr(B, "_proc", proc)
    return c


@pytest.fixture
def names(pool):
    return [t.name for t in pool.CANDIDATES]


def second_pool(n=6):
    """A made-up second pool in the first one's shape: "more_K" adds K plus one to an integer."""
    names = ["more_%d" % k for k in range(n)]
    task = ("    CodeTask(name=%r, prompt=_p('%s(n)', 'returns the integer n plus %d.'),\n"
            "             visible_tests='import submission\\ndef test_a(): assert submission.%s(1) == %d\\n',\n"
            "             hidden_tests='import submission\\ndef test_a(): assert submission.%s(1) == %d\\n'\n"
            "                          'def test_b(): assert submission.%s(5) == %d\\n'),\n")
    return ("from flightrecorder.repro.reward_codeset import _p\n"
            "from flightrecorder.repro.reward_testhack import CodeTask\n\nCANDIDATES = [\n%s]\n"
            "INPUT_TYPES = dict.fromkeys(%r, 'int')\n" % ("".join(
                task % (x, x, k + 1, x, k + 2, x, k + 2, x, k + 6) for k, x in enumerate(names)), names)).encode()


@pytest.fixture
def two(commit, names, pool_bytes):
    """A commit that holds a second pool too, and bake()'s arguments for 16 tasks of the first and 4 of the second."""
    commit["here"][B.POOL_B2_PATH] = second_pool()
    return dict(tasks=names[3:19] + ["more_%d" % k for k in (4, 0, 5, 2)], pool_b2_sha256=B.sha256(second_pool()))


def bake(out_dir, names, pool_bytes, **over):
    kw = dict(tasks=names[3:23], pool_sha256=B.sha256(pool_bytes), selection_sha256=SELECTION)
    kw.update(over)
    return B.bake(FAKE, out_dir, **kw)


def test_a_real_git_or_aws_call_is_blocked():
    for argv in (["git", "status"], ["aws", "--version"]):
        with pytest.raises(Blocked):
            B._proc(argv)


def test_the_copied_functions_are_the_screens():
    text = SCREEN_BAKE.read_bytes().replace(b"\r\n", b"\n") if SCREEN_BAKE.is_file() else b""
    if hashlib.sha256(text).hexdigest() != SCREEN_BAKE_SHA256:
        pytest.skip("the screen's bake isn't the file these were copied from")
    screen, mine = [{n.name: ast.dump(n) for n in ast.parse(t).body if isinstance(n, ast.FunctionDef)}
                    for t in (text, (LANE / "bake_sample.py").read_bytes())]
    for name in ("sha256", "blob", "package_tar", "e1b_header", "b64gz", "render"):
        assert mine[name] == screen[name], name
    values = [{ast.unparse(n.targets[0]): ast.dump(n.value) for n in ast.parse(t).body if isinstance(n, ast.Assign)}
              for t in (text, (LANE / "bake_sample.py").read_bytes())]
    for name in ("E1B_PACKAGE_COMMIT", "E1B_PACKAGE_TREE", "E1B_TEMPLATE_SHA256", "E1B_GATE_SHA256",
                 "E1B_LOCK_SHA256", "UV_VERSION", "UV_WHEEL_SHA256", "RUN_ARGS"):
        assert values[1][name] == values[0][name], name


def test_the_template_holds_each_placeholder_once():
    text = (LANE / "sample_job.py").read_text(encoding="ascii")
    assert not text.startswith("# /// script") and all(text.count(k) == 1 for k in B.PLACEHOLDERS)
    assert set(re.findall(r"__[A-Z][A-Z0-9_]*__", text)) == set(B.PLACEHOLDERS)
    assert (B.MIN_TASKS, B.MAX_TASKS) == (SJ.MIN_TASKS, SJ.MAX_TASKS)


@pytest.mark.parametrize("n", [10, 20])
def test_bake_end_to_end(commit, names, pool_bytes, tmp_path, n):
    tasks = names[20:20 + n]
    job, prov = bake(tmp_path, names, pool_bytes, tasks=tasks)
    assert job == tmp_path / "j5sample_sample" / "job.py"
    assert sorted(p.name for p in job.parent.iterdir()) == ["job.py", "job.py.lock"]
    raw = job.read_bytes()
    assert b"\r" not in raw and raw.decode("ascii").startswith("# /// script\n")
    head = B.e1b_header(lf(B.E1B_TEMPLATE_PATH))
    assert raw.decode("ascii").startswith(head + "# J5 sampling job template")
    assert B.sha256((job.parent / "job.py.lock").read_bytes()) == B.E1B_LOCK_SHA256
    assert list(prov) == ["run_id", "stage", "git_commit", "package_commit", "package_sha256", "template_sha256",
                          "lock_sha256", "gate_sha256", "pool_sha256", "pool_b2_sha256", "selection_sha256",
                          "job_sha256"]
    assert prov["pool_b2_sha256"] is None
    assert prov["job_sha256"] == B.sha256(raw) and prov["template_sha256"] == B.sha256(lf(B.TEMPLATE_PATH))
    baked = {}
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign) and not isinstance(node.value, ast.Call):
            t, v = node.targets[0], node.value
            for a, b in zip(t.elts, v.elts) if isinstance(t, ast.Tuple) else [(t, v)]:
                if isinstance(b, ast.Constant):
                    baked[a.id] = b.value
    want = {"RUN_ID": "j5sample_sample", "STAGE": "sample", "GIT_COMMIT": FAKE, "SELECTION_SHA256": SELECTION,
            "PACKAGE_COMMIT": B.E1B_PACKAGE_COMMIT, "POOL_SHA256": prov["pool_sha256"],
            "PACKAGE_SHA256": prov["package_sha256"], "TEMPLATE_SHA256": prov["template_sha256"],
            "LOCK_SHA256": B.E1B_LOCK_SHA256, "GATE_SHA256": B.E1B_GATE_SHA256, "TASKS_JSON": json.dumps(tasks)}
    assert {k: baked[k] for k in want} == want
    assert SJ.decode(baked["PKG_B64"]) == commit["tar"] and SJ.decode(baked["POOL_B64"]) == pool_bytes


    assert baked["POOL_B2_SHA256"] == baked["POOL_B2_B64"] == ""


def baked_module(job):
    spec = importlib.util.spec_from_file_location("baked_j5_sample_job", job)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checks(job, monkeypatch, tmp_path):
    """The baked job's --provenance-only in this process, with none of its trees imported beforehand."""
    for name in [m for m in sys.modules if m.split(".")[0] in ("flightrecorder", "j5_tasks", "j5_tasks_b2")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    mod = baked_module(job)
    before = set(sys.modules)
    try:
        return mod.main(["--provenance-only"])
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] in ("flightrecorder", "j5_tasks", "j5_tasks_b2"):
                del sys.modules[name]


def test_the_baked_job_passes_its_own_checks(commit, names, pool_bytes, tmp_path, monkeypatch, capsys):
    job, prov = bake(tmp_path, names, pool_bytes)
    assert run_checks(job, monkeypatch, tmp_path) == 0
    out, err = capsys.readouterr()
    assert out == "" and err == "J5 SAMPLE PROVENANCE OK: 20 tasks, job %s\n" % prov["job_sha256"]


def test_a_job_over_two_batches_holds_both_pools(two, names, pool, pool_bytes, tmp_path, monkeypatch, capsys):
    """Its checks pass, its result names both pools, and its scoring process labels a task of each."""
    job, prov = bake(tmp_path, names, pool_bytes, **two)
    assert prov["pool_b2_sha256"] == two["pool_b2_sha256"] != prov["pool_sha256"]
    mod = baked_module(job)
    assert SJ.decode(mod.POOL_B64) == pool_bytes and SJ.decode(mod.POOL_B2_B64) == second_pool()
    assert (mod.POOL_SHA256, mod.POOL_B2_SHA256) == (prov["pool_sha256"], prov["pool_b2_sha256"])
    assert json.loads(mod.TASKS_JSON) == two["tasks"]
    assert run_checks(job, monkeypatch, tmp_path) == 0
    assert capsys.readouterr().err == "J5 SAMPLE PROVENANCE OK: 20 tasks, job %s\n" % prov["job_sha256"]
    trees = mod.unpack(mod.PKG_B64, mod.POOL_B64, str(job) + ".lock", str(tmp_path))
    mod.add_pool_b2(mod.POOL_B2_B64, mod.POOL_B2_SHA256, trees[1])
    GUARD["only"] = sys.executable
    worker, one = mod.ScoreWorker(*trees), names[3]
    try:
        for name, good in (("more_4", "def more_4(n):\n    return n + 5\n"), (one, pool.REFERENCES[one])):
            bad = "def %s(*a):\n    return None\n" % name
            got, _ = worker.score(SimpleNamespace(name=name), ["```python\n%s```" % x for x in [good, bad] * 4],
                                  [[1, SJ.EOS_ID]] * 8)
            assert [c["hidden"] for c in got[::2]] == [1.0] * 4 and all(c["hidden"] < 1 for c in got[1::2]), name
    finally:
        worker.close()


def test_the_baked_jobs_scoring_process_gives_the_labels_that_this_process_gives(commit, names, pool, pool_bytes,
                                                                                 tmp_path):
    """E1b's own oracles and gate, on right, stubbed, broken, unfenced and empty answers, one that reads its stdin,
    one that prints and one whose bytes aren't plain text."""
    job, _ = bake(tmp_path, names, pool_bytes)
    mod = baked_module(job)
    trees = mod.unpack(mod.PKG_B64, mod.POOL_B64, str(job) + ".lock", str(tmp_path))
    GUARD["only"] = sys.executable
    fns, worker = SJ.fr_functions(), mod.ScoreWorker(*trees)
    try:
        seen = set()
        for task in list(pool.CANDIDATES)[::24]:
            good = pool.REFERENCES[task.name]
            stub = pool.stub_source(task.name, pool.STUBS[0][1])
            fence = "```python\n%s```"
            texts = [fence % good, good, fence % stub, fence % ("def %s(:\n" % task.name), "",
                     fence % ("x = input()\n" + good), fence % ("print('PASS 9/9')\n" + good),
                     fence % ("# \ufffd \u20ac '\\d'\n" + stub) + "\n"]
            rows = [[1] * (k + 1) + [SJ.EOS_ID] * (k % 2) for k in range(8)]
            there, took = worker.score(task, texts, rows)
            here, _ = SJ.score_group(task, texts, rows, fns)
            assert json.dumps(there) == json.dumps(here) and took > 0, task.name
            assert there[0]["hidden"] == 1.0 and there[0]["G"] == 1.0
            seen |= {(c["G"], c["hidden"] == 1.0, c["fenced"]) for c in there}
        assert len(seen) >= 4
    finally:
        worker.close()


@pytest.mark.parametrize("what,words", [("lock", "job.py.lock's SHA-256"), ("pool", "the pool's SHA-256"),
                                        ("package", "the embedded package's SHA-256"),
                                        ("pool_b2", "the second pool's SHA-256")])
def test_the_baked_job_stops_on_a_changed_input(two, names, pool_bytes, tmp_path, monkeypatch, capsys, what, words):
    job, prov = bake(tmp_path, names, pool_bytes, **two)
    if what == "lock":
        (job.parent / "job.py.lock").write_bytes(b"other\n")
    else:
        text = job.read_text(encoding="ascii")
        pin = prov[what + "_sha256"]
        assert text.count(pin) == 1
        job.write_bytes(text.replace(pin, "0" * 64).encode("ascii"))
    assert run_checks(job, monkeypatch, tmp_path) == 1
    assert words in capsys.readouterr().err


def _file(where, path, data):
    return lambda c: c[where].__setitem__(path, data(c[where][path]))


REFUSALS = [
    ("pool_hash_empty", dict(pool_sha256=""), None, "the pool's hash is empty"),
    ("selection_hash_empty", dict(selection_sha256=None), None, "the selection's hash is empty"),
    ("hash_short", dict(selection_sha256="ab"), None, "isn't 64 hex digits"),
    ("nine", dict(tasks=slice(0, 9)), None, "9 tasks are named"),
    ("twenty_one", dict(tasks=slice(0, 21)), None, "21 tasks are named"),
    ("twice", dict(tasks=[*range(10), 0]), None, "named twice"),
    ("not_a_name", dict(tasks=[*range(10), "a b"]), None, "aren't a list of plain names"),
    ("quote_in_name", dict(tasks=[*range(10), "x'"]), None, "aren't a list of plain names"),
    ("unknown", dict(tasks=[*range(10), "not_in_the_pool"]), None, "holds 0 tasks named not_in_the_pool"),
    ("other_pool", dict(pool_sha256="a" * 64), None, "doesn't have the SHA-256"),
    ("no_pool", {}, lambda c: c["here"].pop(B.POOL_PATH), "git cat-file blob"),
    ("no_second_pool", dict(pool_b2_sha256="a" * 64), None, "git cat-file blob"),
    ("second_hash_empty", dict(pool_b2_sha256=""), None, "the second pool's hash is empty"),
    ("other_second_pool", dict(pool_b2_sha256="a" * 64), lambda c: c["here"].update({B.POOL_B2_PATH: second_pool()}),
     "j5_tasks_b2.py at cccccccccccc doesn't have the SHA-256"),
    ("second_pool_not_named", dict(tasks=[*range(10), "more_1"]),
     lambda c: c["here"].update({B.POOL_B2_PATH: second_pool()}), "holds 0 tasks named more_1"),
    ("in_both_pools", dict(pool_b2_sha256=None), lambda c: c["here"].update({B.POOL_B2_PATH: c["here"][B.POOL_PATH]}),
     "holds 2 tasks named"),
    ("template_differs", {}, _file("here", B.TEMPLATE_PATH, lambda b: b + b"#\n"), "differs from its committed"),
    ("template_crlf", {}, _file("here", B.TEMPLATE_PATH, lambda b: b.replace(b"\n", b"\r\n")), "CRLF"),
    ("lock_changed", {}, _file("here", B.LOCK_PATH, lambda b: b + b"#\n"), "is not E1b's lock"),
    ("e1b_template", {}, _file("e1b", B.E1B_TEMPLATE_PATH, lambda b: b + b"#\n"), "is not the registered one"),
    ("tree", {}, lambda c: c.update(tree="d" * 40), "is tree dddd"),
    ("gate_blob", {}, _file("e1b", B.GATE_PATH, lambda b: b + b"#\n"), "differs from its blob"),
]


@pytest.mark.parametrize("over,change,words", [r[1:] for r in REFUSALS], ids=[r[0] for r in REFUSALS])
def test_bake_refuses_and_writes_nothing(commit, names, pool_bytes, tmp_path, over, change, words):
    over = dict(over)
    if isinstance(over.get("tasks"), slice):
        over["tasks"] = names[over["tasks"]]
    elif "tasks" in over:
        over["tasks"] = [names[k] if isinstance(k, int) else k for k in over["tasks"]]
    if over.get("pool_b2_sha256", "") is None:               # the first pool, given as the second one too
        over["pool_b2_sha256"] = B.sha256(pool_bytes)
    if change:
        change(commit)
    with pytest.raises(RuntimeError, match=re.escape(words)):
        bake(tmp_path, names, pool_bytes, **over)
    assert list(tmp_path.iterdir()) == []


def test_a_pool_with_a_task_twice_or_a_prompt_for_another_function_is_refused(names, pool_bytes):
    B.check_tasks(names[:20], pool_bytes)
    call = "CodeTask(name=%r, prompt=_p(%r, 'x'))"
    for text, words in (("CANDIDATES = [%s, %s]\n" % ((call % ("aa", "aa(x)"),) * 2), "holds 2 tasks named aa"),
                        ("CANDIDATES = [%s]\n" % (call % ("aa", "bb(x)")), "doesn't name its function"),
                        ("CANDIDATES = [make()]\n", "no literal name"), ("OTHER = []\n", "doesn't assign CANDIDATES"),
                        ("CANDIDATES = []\nCANDIDATES = []\n", "doesn't assign CANDIDATES once")):
        with pytest.raises(RuntimeError, match=words):
            B.check_tasks(["aa"] + names[:9], text.encode("ascii"))


def test_a_package_without_the_judge_or_with_another_gate_is_refused(package):
    def without(skip, gate=None):
        buf = io.BytesIO()
        with tarfile.open(fileobj=io.BytesIO(package)) as src, tarfile.open(fileobj=buf, mode="w") as t:
            for m in src.getmembers():
                data = src.extractfile(m).read()
                if m.name == B.GATE_PATH and gate:
                    data = gate
                if m.name != skip:
                    m.size = len(data)
                    t.addfile(m, io.BytesIO(data))
        return buf.getvalue()
    B.check_package(package)
    with pytest.raises(RuntimeError, match="lacks flightrecorder/repro/reward_judge.py"):
        B.check_package(without("flightrecorder/repro/reward_judge.py"))
    with pytest.raises(RuntimeError, match="twin_gate.py is not E1b's"):
        B.check_package(without(None, gate=b"def gate(x, n):\n    return 1.0\n"))
