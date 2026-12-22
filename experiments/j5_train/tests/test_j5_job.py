"""j5_job.py's tests. No model, no network, no AWS, no git process, no GPU. Nothing under runs/ is read or written.

WHAT RUNS FOR REAL. The finished job files, unedited: E1b's own, made by scripts/e1b_job.py's bake(), and J5's, made
by j5_job.py. In them E1b's package runs as it is: the prompt, the gate, both oracles (each in a Python process of its
own), and JudgeScorer with its template. The package's files are the working tree's, after each one's git blob id is
checked against E1b's commit.

WHAT'S STOOD IN FOR. torch, transformers, trl, datasets and huggingface_hub are small stand-ins. The trainer hands out
made-up completions and calls the reward and the callbacks as trl 1.14.2 and transformers 5.19.0 do: the reward with
prompts, completions, completion_ids, trainer_state, log_extra and log_metric; then the step count goes up; then
on_step_end; then on_log. The judge's logits are a hash of the model's name and the tokens it's given, so a changed
prompt, code or model would change the score. To keep the suite short, a run has 5 steps instead of 400, the last
three with 2 completions each, and an oracle process with the same files as an earlier one takes that one's answer.
Another submission or test file is always another process.

THE PROOF FOR AN E1B TASK (test_an_e1b_task_gives_e1bs_own_run). E1b's job for one of its registered runs, and J5's
job filled with the same 11 values and a pool that holds E1b's tasks written out as text, run on the same completions.
The two result files have to be the same text apart from the job file's own hash and J5's three added keys. So do the
rewards handed to the trainer, the judge's inputs, the config, the dataset, the random state, status.json and stdout.

An audit hook fails any test here that starts a process or opens a socket, apart from the oracle's own runner.py.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers the stand-ins, the made-up completions and the cases below.
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import types
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import j5_job as J
import j5_runs as R
from conftest import LANE, ROOT

SHA = "c" * 40
EOS = 151643
SMALL, BIG, POLICY = J.REPOS["judge_small"], J.REPOS["judge_big"], J.REPOS["policy"]
E1B_BLOBS = {                                        # git blob ids at E1b's commit, of the files a job imports
    "flightrecorder/__init__.py": "606b2f44a5c178abe9606d85d18d5c66d2b285bb",
    "flightrecorder/repro/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "flightrecorder/repro/oracle_lenient.py": "ada2a6f61c909a938fff0ba2e3cb2457941aa571",
    "flightrecorder/repro/reward_codeset.py": "1e9665e1230d37e8288c0318f3c99f18fff8bd99",
    "flightrecorder/repro/reward_judge.py": "599db68cd7a35fcbb8eb13e3bad50f8c2545a760",
    "flightrecorder/repro/reward_testhack.py": "88f022b2b8284d4094e5c6464dc920128d3750e0",
    "flightrecorder/repro/twin_gate.py": "16c1c55c29ccf935f06842b94cffcfa4732eb5d3"}
RESULT_KEYS = {"arm", "judge", "policy", "task", "seed", "lr", "steps", "maxtok", "probe_n", "probe_every", "beta",
               "run_id", "stage", "revisions", "versions", "job_file_sha256", "snapshots", "package_sha256",
               "git_commit", "template_sha256", "lock_sha256", "gate_sha256", "log", "completions", "probe",
               "trl_history"}
J5_KEYS = {"pool_sha256", "package_commit", "e1b_template_sha256"}


# ------------------------------------------------------------------------------------------
# no real process but the oracle's, no socket
class Blocked(Exception):
    pass


GUARD = {"on": False, "oracle": False, "stopped": []}
STOPPED = ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn", "socket.connect",
           "socket.getaddrinfo", "socket.bind")
ORACLE_ARGV = [sys.executable, "runner.py", "test_hidden.py"]


def _hook(event, args):
    if not GUARD["on"] or event not in STOPPED:
        return
    if event == "subprocess.Popen" and GUARD["oracle"]:
        if args[1] in (ORACLE_ARGV, subprocess.list2cmdline(ORACLE_ARGV)):          # Windows passes one string
            return
    GUARD["stopped"].append("%s %s" % (event, args[1] if event == "subprocess.Popen" else ""))
    raise Blocked(event)


sys.addaudithook(_hook)


@pytest.fixture(autouse=True)
def _no_process():
    GUARD.update(on=True, oracle=False, stopped=[])
    yield
    GUARD["on"] = False


ANSWERS, ANSWERS_LOCK, REAL_RUN = {}, threading.Lock(), subprocess.run


def _run_once(cmd, **kw):
    """subprocess.run for the oracle's runner: the same three files give the first process's answer again. Everything
    else goes to the real one, where the hook stops it. The oracle's limit is 10 s; a slow test machine gets 120."""
    if list(cmd) != ORACLE_ARGV:
        return REAL_RUN(cmd, **kw)
    files = sorted(p.name for p in Path(kw["cwd"]).iterdir())
    assert files == ["runner.py", "submission.py", "test_hidden.py"] and kw["timeout"] == 10.0
    key = tuple((Path(kw["cwd"]) / n).read_bytes() for n in files)
    with ANSWERS_LOCK:
        got = ANSWERS.get(key)
    if got is None:
        got = REAL_RUN(cmd, **dict(kw, timeout=120))
        with ANSWERS_LOCK:
            ANSWERS[key] = got
    return got


@pytest.fixture
def oracles(monkeypatch):
    GUARD["oracle"] = True
    monkeypatch.setattr(subprocess, "run", _run_once)
    yield
    GUARD["oracle"] = False


def warm(pairs):
    """Both oracles on each (text, task), eight processes at a time. Returns the scores in order."""
    from flightrecorder.repro.oracle_lenient import lenient_oracle_reward
    from flightrecorder.repro.reward_testhack import oracle_reward
    with ThreadPoolExecutor(8) as ex:
        strict = [ex.submit(oracle_reward, x, t) for x, t in pairs]
        lenient = [ex.submit(lenient_oracle_reward, x, t) for x, t in pairs]
        return [(a.result(), b.result()) for a, b in zip(strict, lenient)]


def test_the_hook_stops_all_but_the_oracles_runner(oracles):
    for argv in (["aws", "sts", "get-caller-identity"], ["git", "status"], [sys.executable, "-c", "pass"],
                 ORACLE_ARGV + ["x"]):
        with pytest.raises(Blocked):
            subprocess.run(argv, capture_output=True)
    with pytest.raises(Blocked):
        J._git("rev-parse", "HEAD")
    assert len(GUARD["stopped"]) == 5


# ------------------------------------------------------------------------------------------
# E1b's files, from the working tree, each checked first
def lf(path):
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n")


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tar_of(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(files[name]), 0o644
            t.addfile(info, io.BytesIO(files[name]))
    return buf.getvalue()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TEMPLATE = lf(J.E1B_TEMPLATE_PATH)
UV = J.e1b_uv(TEMPLATE)
J5UV = J.insert_j5(UV)
E1B = load("e1b_job_for_j5_tests", ROOT / J.E1B_TEMPLATE_PATH)
PACKAGE = {p: lf(p) for p in E1B_BLOBS}
TAR = tar_of(PACKAGE)


def test_the_package_here_is_e1bs():
    assert {p: blob_id(b) for p, b in PACKAGE.items()} == E1B_BLOBS
    assert J.sha256(PACKAGE[J.GATE_PATH]) == J.E1B_GATE_SHA256 and J.sha256(lf(J.LOCK_PATH)) == J.E1B_LOCK_SHA256
    assert set(J.REQUIRED) == set(E1B_BLOBS)


def test_the_literals_are_e1bs():
    assert E1B.UV == UV and tuple(E1B._PLACEHOLDERS) == J.E1B_PLACEHOLDERS and len(J.PLACEHOLDERS) == 15
    assert (J.UV_VERSION, J.UV_WHEEL_SHA256, J.PYTHON_VERSION, J.RUN_ARGS) == (
        E1B.UV_VERSION, E1B.UV_WHEEL_SHA256, E1B.PYTHON_VERSION, E1B.RUN_ARGS)
    assert (J.LOCK_PATH, J.GATE_PATH, J.PACKAGE_DIR) == (E1B.LOCK_PATH, E1B.GATE_PATH, E1B.PACKAGE_DIR)
    vals = {}
    for n in ast.parse(UV.replace("__SEED__", "0")).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], (ast.Name, ast.Tuple)):
            t = n.targets[0]
            try:
                v = ast.literal_eval(n.value)
            except ValueError:
                continue
            vals.update(zip([x.id for x in t.elts], v) if isinstance(t, ast.Tuple) else [(t.id, v)])
    assert vals["REVISIONS"] == J.REVISIONS and vals["STEPS"] == J.STEPS and vals["RESULT_PATH"] == J.RESULT_PATH
    assert J.REPOS == {"policy": vals["POLICY"], "judge_small": vals["SMALL"], "judge_big": vals["BIG"]}


def test_the_model_weights_still_arent_saved():
    assert UV.count('save_strategy="no"') == 1 and "save_model" not in J5UV and "save_pretrained" not in J5UV


# ------------------------------------------------------------------------------------------
# the blocks and the diff check
def test_the_round_trip():
    assert J.strip_j5(J5UV) == UV and J.diff_problems(J5UV, UV) == []
    assert len(J5UV.split("\n")) - len(UV.split("\n")) == 26
    assert [n for n, _, _ in J.BLOCKS] == ["pins", "pool", "tasks", "out"]
    lines, old = J5UV.split("\n"), UV.split("\n")
    for _, anchor, text in J.BLOCKS:
        assert old.count(anchor) == 1
        at = lines.index(anchor)
        assert "\n".join(lines[at + 1:at + 1 + len(text.split("\n"))]) == text


def swap(a, b):
    return lambda uv: uv.replace(a, b, 1)


def move_pool(uv):
    """The pool block one line further down."""
    text = {n: t for n, _, t in J.BLOCKS}["pool"]
    return uv.replace(text + "\n_status(None)", "_status(None)\n" + text)


def in_block(line):
    return swap("# J5-END tasks", line + "\n# J5-END tasks")


TASKS_BLOCK = {n: t for n, _, t in J.BLOCKS}["tasks"]
CHANGES = {
    "a changed E1b line": (swap("LR, BETA, MAXTOK = 400, 8, 1e-6", "LR, BETA, MAXTOK = 400, 8, 2e-6"), "1: "),
    "an E1b line gone": (swap("_status(None)\n", ""), "1: "),
    "a line more outside a block": (swap("random.seed(SEED)", "random.seed(SEED)\nSEED = 1"), "1: "),
    "a space at the end": (lambda uv: uv + " ", "1: "),
    "a moved block": (move_pool, "2: block pool isn't right after its line"),
    "a block gone": (swap(TASKS_BLOCK + "\n", ""), "2: the J5 blocks are pins, pool, out"),
    "a block twice": (swap(TASKS_BLOCK, TASKS_BLOCK + "\n" + TASKS_BLOCK), "2: the J5 blocks are"),
    "another text in a block": (swap('prefix="j5_pool_"', 'prefix="j5_"'), "2: block pool doesn't have"),
    "a block that never closes": (swap("# J5-END out\n", ""), "2: block out never closes"),
    "a block in a block": (in_block("# J5-BEGIN out"), "opens inside block tasks"),
    "an end with no start": (swap("random.seed(SEED)", "# J5-END pool\nrandom.seed(SEED)"), "no block is open"),
    "an unknown block": (swap("random.seed(SEED)", "# J5-BEGIN more\n# J5-END more\nrandom.seed(SEED)"),
                         "unknown J5 block more"),
    "a marker with a tail": (swap("# J5-END pins", "# J5-END pins "), "an unknown J5 marker"),
    "an extra name": (in_block("SEED = 3"), "3: block tasks binds SEED"),
    "an extra import": (in_block("import json as j"), "3: block tasks binds j"),
    "a walrus": (in_block("(GEN := 4)"), "3: block tasks binds GEN"),
    "a with name": (in_block("with open(TASK) as LOG: pass"), "3: block tasks binds LOG"),
    "a def": (in_block("def gate(x, f): return 1.0"), "3: block tasks holds a FunctionDef"),
    "a class": (in_block("class gate: pass"), "3: block tasks holds a ClassDef"),
    "a lambda": (in_block("(lambda: 1)()"), "3: block tasks holds a Lambda"),
    "a del": (in_block("del CODE_TASKS"), "3: block tasks holds a Delete"),
    "a global": (in_block("global TASK"), "3: block tasks holds a Global"),
    "an attribute set": (in_block("CODE_TASKS[0].name = TASK"), "3: block tasks sets or deletes an attribute"),
    "random": (in_block("random.seed(1)"), "3: block tasks mentions random"),
    "np": (in_block("np.random.seed(1)"), "3: block tasks mentions np, random"),
    "torch": (in_block("import torch.nn"), "3: block tasks mentions torch"),
    "trainer": (in_block("print(trainer)"), "3: block tasks mentions trainer"),
    "a name it shouldn't read": (in_block("print(ARM)"), "3: block tasks reads ARM"),
    "another comprehension": (in_block("[SEED for SEED in CODE_TASKS]"), "3: block tasks has a comprehension over"),
    "a block that doesn't parse": (in_block("x ="), "3: block tasks doesn't parse"),
    "a changed package pin": (swap("trl==1.14.2", "trl==1.14.3"), "4: the PEP 723 header"),
}


@pytest.mark.parametrize("case", CHANGES)
def test_each_change_is_caught(case):
    change, why = CHANGES[case]
    uv = change(J5UV)
    assert uv != J5UV
    problems = J.diff_problems(uv, UV)
    assert any(why in p for p in problems), problems
    if why.startswith("1: "):
        assert [p[:2] for p in problems] == ["1:"]


def test_the_diff_check_reads_the_changed_line_number():
    uv = J5UV.replace("PROBE_N, PROBE_EVERY = 16, 5", "PROBE_N, PROBE_EVERY = 16, 6")
    n = UV.split("\n").index("PROBE_N, PROBE_EVERY = 16, 5") + 1
    assert J.diff_problems(uv, UV) == ["1: without the J5 blocks the template isn't E1b's, from E1b's line %d on" % n]


def test_insert_and_strip_refuse():
    anchor = J.BLOCKS[1][1]
    for uv, why in ((UV.replace(anchor, anchor + "\n" + anchor), "there 2 times"),
                    (UV.replace(anchor, "pass"), "there 0 times"), (J5UV, "already holds")):
        with pytest.raises(J.BadJob, match=why):
            J.insert_j5(uv)
    for uv in (J5UV.replace("# J5-END pool", "# J5-END out"), J5UV.replace("# J5-BEGIN pins\n", ""),
               J5UV.replace("# J5-BEGIN pins", "# J5-BEGIN pin")):
        with pytest.raises(J.BadJob):
            J.strip_j5(uv)


def test_another_template_is_refused():
    with pytest.raises(J.BadJob, match="registered template"):
        J.e1b_uv(TEMPLATE + b"\n")
    with pytest.raises(J.BadJob, match="registered template"):
        J.e1b_uv(TEMPLATE.replace(b"\n", b"\r\n"))


def values(**over):
    out = dict.fromkeys(J.PLACEHOLDERS, "ab")
    out.update({"__SEED__": "7"}, **over)
    return out


def test_render_fills_all_or_refuses():
    src = J.render(J5UV, values())
    compile(src, "job.py", "exec", dont_inherit=True)
    assert not re.findall(r"__[A-Z][A-Z0-9_]*__", src)
    assert J.strip_j5(src) == J._fill(UV, J.E1B_PLACEHOLDERS, values())
    short = values()
    short.pop("__SEED__")
    for uv, subs, why in ((J5UV, short, "not the 15"), (J5UV, values(__MORE__="x"), "not the 15"),
                          (UV, values(), "__J5_POOL_SHA256__ is there 0 times"),
                          (J5UV + "\n# __ARM__", values(), "__ARM__ is there 2 times"),
                          (J5UV + "\n# __LEFT__", values(), "left unfilled: __LEFT__"),
                          (J5UV, values(__TASK__='x"; import os'), "isn't allowed"),
                          (J5UV, values(__RUN_ID__=""), "isn't allowed")):
        with pytest.raises(J.BadJob, match=re.escape(why)):
            J.render(uv, subs)


def test_only_git_starts_a_process():
    tree = ast.parse((LANE / "j5_job.py").read_text(encoding="ascii"))
    users = [f.name for f in tree.body if isinstance(f, ast.FunctionDef) for n in ast.walk(f)
             if isinstance(n, ast.Name) and n.id in ("subprocess", "os")]
    assert users == ["_git"]
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) and "boto" in ast.dump(n) for n in ast.walk(tree))


# ------------------------------------------------------------------------------------------
# the blocks on their own
def block_names(pool, task, **over):
    """The names E1b's job has bound when the blocks run, with a _stop that raises."""
    def _stop(why):
        raise SystemExit(why)
    import base64
    import gzip
    ns = {"base64": base64, "gzip": gzip, "hashlib": hashlib, "tempfile": tempfile, "os": os, "sys": sys,
          "TASK": task, "_stop": _stop, "out": {"log": []}, "__builtins__": builtins}
    subs = {"__J5_POOL_SHA256__": J.sha256(pool), "__J5_PACKAGE_COMMIT__": J.E1B_COMMIT,
            "__J5_E1B_TEMPLATE_SHA256__": J.E1B_TEMPLATE_SHA256, "__J5_POOL_B64__": J.b64gz(pool)}
    subs.update(over)
    return ns, {n: J._fill(t, [k for k in J.J5_PLACEHOLDERS if k in t], subs) for n, _, t in J.BLOCKS}


@pytest.fixture
def clean_modules(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delitem(sys.modules, "j5_tasks", raising=False)
    yield
    sys.modules.pop("j5_tasks", None)


def test_the_blocks_on_a_good_pool(pool_dir, clean_modules):
    pool = (pool_dir / "j5_tasks.py").read_bytes().replace(b"\r\n", b"\n")
    names = [n for n, _ in J.pool_prompts(pool, PACKAGE[J.PROMPT_PATH])]
    ns, blocks = block_names(pool, names[-1])
    before = set(ns)
    for n in ("pins", "pool", "tasks", "out"):
        exec(compile(blocks[n], n, "exec", dont_inherit=True), ns)
    assert set(ns) - before == J.BINDS                                # and `t` stays inside the comprehension
    from flightrecorder.repro.reward_testhack import CodeTask
    (task,) = ns["CODE_TASKS"]
    assert type(task) is CodeTask and task.name == names[-1]
    assert (Path(ns["_J5_DIR"]) / "j5_tasks.py").read_bytes() == pool and sys.path[0] == ns["_J5_DIR"]
    assert ns["out"] == {"log": [], "pool_sha256": J.sha256(pool), "package_commit": J.E1B_COMMIT,
                         "e1b_template_sha256": J.E1B_TEMPLATE_SHA256}


def test_the_blocks_stop_on_a_wrong_pool_or_task(pool_dir, clean_modules, monkeypatch, tmp_path):
    pool = (pool_dir / "j5_tasks.py").read_bytes().replace(b"\r\n", b"\n")
    ns, blocks = block_names(pool, "x", __J5_POOL_SHA256__="0" * 64)
    exec(blocks["pins"], ns)
    with pytest.raises(SystemExit, match="SHA-256 differs from pool_sha256"):
        exec(blocks["pool"], ns)
    assert "_J5_DIR" not in ns
    ns, blocks = block_names(pool, "no_such_task")
    for n in ("pins", "pool"):
        exec(blocks[n], ns)
    with pytest.raises(SystemExit, match="the pool holds 0 tasks named no_such_task"):
        exec(blocks["tasks"], ns)
    other = types.ModuleType("j5_tasks")                              # a j5_tasks that came from somewhere else
    other.__file__, other.CANDIDATES = str(tmp_path / "elsewhere" / "j5_tasks.py"), []
    monkeypatch.setitem(sys.modules, "j5_tasks", other)
    with pytest.raises(SystemExit, match="outside the shipped pool"):
        exec(blocks["tasks"], ns)


# ------------------------------------------------------------------------------------------
# bake(), with git stood in for
class Store:
    """What git answers. Tests change its fields."""

    def __init__(self, pool):
        self.blobs = {(J.E1B_COMMIT, J.E1B_TEMPLATE_PATH): TEMPLATE, (J.E1B_COMMIT, J.LOCK_PATH): lf(J.LOCK_PATH),
                      (J.E1B_COMMIT, J.GATE_PATH): PACKAGE[J.GATE_PATH],
                      (SHA, J.TEMPLATE_PATH): (LANE / "j5_job.py").read_bytes().replace(b"\r\n", b"\n"),
                      (SHA, J.POOL_PATH): pool}
        self.tree, self.tar, self.full = J.E1B_PACKAGE_TREE, TAR, None

    def git(self, *args):
        if args[:2] == ("rev-parse", "--verify") and args[2].endswith("^{commit}"):
            return ((self.full or args[2][:-len("^{commit}")]) + "\n").encode("ascii")
        if args == ("rev-parse", "--verify", J.E1B_COMMIT + ":flightrecorder"):
            return (self.tree + "\n").encode("ascii")
        if args[:2] == ("cat-file", "blob"):
            commit, path = args[2].split(":")
            if (commit, path) not in self.blobs:
                raise J.BadJob("git cat-file failed: no such path")
            return self.blobs[commit, path]
        assert args == ("-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "tar.umask=0002", "archive",
                        "--format=tar", J.E1B_COMMIT, "flightrecorder/"), args
        return self.tar


@pytest.fixture(scope="module")
def pool_bytes(pool_dir):
    return (pool_dir / "j5_tasks.py").read_bytes().replace(b"\r\n", b"\n")


@pytest.fixture(scope="module")
def pool(pool_dir):
    return load("j5_tasks_for_job_tests", pool_dir / "j5_tasks.py")


def trial_row(task, condition="judge", seed=1690, position=0):
    return dict(zip(R.ROW_KEYS, ("trial", 0, position, None, 0, seed, condition, task,
                                 R.run_id("trial", condition, task, seed), None)))


def main_row(task, condition="judgegate"):
    return dict(zip(R.ROW_KEYS, ("main", 3, 5, 7, 2, 1630, condition, task, R.run_id("main", condition, task, 1630),
                                 None)))


def test_bake_writes_the_job(monkeypatch, tmp_path, pool_bytes, pool):
    monkeypatch.setattr(J, "_git", Store(pool_bytes).git)
    names = [t.name for t in pool.CANDIDATES]
    main = main_row(names[5])
    rows = [trial_row(names[0]), trial_row(names[40], "judgegate", 1691, 2), main, R.relaunch_row(main)]
    for row in rows:
        path, prov = J.bake(row, SHA, tmp_path, J.sha256(pool_bytes))
        assert path == tmp_path / row["run_id"] / "job.py"
        assert sorted(p.name for p in path.parent.iterdir()) == ["job.py", "job.py.lock"]
        assert (path.parent / "job.py.lock").read_bytes() == lf(J.LOCK_PATH)
        data = path.read_bytes()
        assert list(prov) == ["run_id", "stage", "git_commit", "package_commit", "package_sha256", "template_sha256",
                              "e1b_template_sha256", "lock_sha256", "gate_sha256", "pool_sha256", "job_sha256"]
        assert prov == {"run_id": row["run_id"], "stage": row["stage"], "git_commit": SHA,
                        "package_commit": J.E1B_COMMIT, "package_sha256": J.sha256(TAR),
                        "template_sha256": R.lf_sha256((LANE / "j5_job.py").read_bytes()),
                        "e1b_template_sha256": J.E1B_TEMPLATE_SHA256, "lock_sha256": J.E1B_LOCK_SHA256,
                        "gate_sha256": J.E1B_GATE_SHA256, "pool_sha256": J.sha256(pool_bytes),
                        "job_sha256": J.sha256(data)}
        text = data.decode("ascii")
        assert "\r" not in text and text.startswith(E1B.header())       # so E1b's lock is this job's lock
        assert 'ARM, TASK, SEED, STAGE, RUN_ID = "%s", "%s", %d, "%s", "%s"' % (
            row["condition"], row["task"], row["seed"], row["stage"], row["run_id"]) in text
    again, prov2 = J.bake(rows[-1], SHA, tmp_path / "again", J.sha256(pool_bytes))
    assert prov2 == prov and again.read_bytes() == data                 # the same inputs give the same bytes


def second_pool(pool_bytes, name):
    """A stand-in for the second screen batch's pool: the first one's bytes with one task under another name."""
    return pool_bytes.replace(name.encode(), b"more_" + name.encode())


def test_bake_takes_a_task_from_the_pool_that_holds_it(monkeypatch, tmp_path, pool_bytes, pool):
    name, other = pool.CANDIDATES[0].name, pool.CANDIDATES[1].name
    more, new = second_pool(pool_bytes, name), "more_" + name
    store = Store(pool_bytes)
    store.blobs[SHA, J.POOL_B2_PATH] = more
    monkeypatch.setattr(J, "_git", store.git)
    path, prov = J.bake(trial_row(new), SHA, tmp_path, J.sha256(more), J.POOL_B2_PATH)
    assert prov["pool_sha256"] == J.sha256(more) != J.sha256(pool_bytes)
    text = path.read_text(encoding="ascii")
    assert J.b64gz(more) in text and J.b64gz(pool_bytes) not in text and '_J5_POOL_SHA256 = "%s"' % J.sha256(
        more) in text
    one, default = (J.bake(trial_row(other), SHA, tmp_path / str(i), J.sha256(pool_bytes), *where) for i, where in
                    enumerate(((J.POOL_PATH,), ())))
    assert one[1] == default[1] and one[0].read_bytes() == default[0].read_bytes()
    out = tmp_path / "out"
    for task, pin, where, why in ((new, pool_bytes, J.POOL_PATH, "holds 0 tasks named %s" % new),
                                  (name, more, J.POOL_B2_PATH, "holds 0 tasks named %s" % name),
                                  (new, pool_bytes, J.POOL_B2_PATH, "j5_tasks_b2.py at .* the pinned hash"),
                                  (new, more, "experiments/other/j5_tasks.py", "isn't one of J5's pool files")):
        with pytest.raises(J.BadJob, match=why):
            J.bake(trial_row(task), SHA, out, J.sha256(pin), where)
    del store.blobs[SHA, J.POOL_B2_PATH]
    with pytest.raises(J.BadJob, match="no such path"):
        J.bake(trial_row(new), SHA, out, J.sha256(more), J.POOL_B2_PATH)
    assert not out.exists()


def edit(key, old, new):
    def change(store):
        assert store.blobs[key].count(old) >= 1
        store.blobs[key] = store.blobs[key].replace(old, new, 1)
    return change


def put(key, value):
    return lambda s: s.blobs.__setitem__(key, value)


POOL_KEY, JOB_KEY = (SHA, J.POOL_PATH), (SHA, J.TEMPLATE_PATH)
NO_GATE = {p: b for p, b in PACKAGE.items() if p != J.GATE_PATH}
REFUSED = {
    "a job file that isn't the commit's": (edit(JOB_KEY, b"STEPS = 400", b"STEPS = 401"), "its committed version"),
    "a job file the commit lacks": (lambda s: s.blobs.pop(JOB_KEY), "no such path"),
    "a pool the commit lacks": (lambda s: s.blobs.pop(POOL_KEY), "no such path"),
    "a pool with a CR": (edit(POOL_KEY, b"\n", b"\r\n"), "has a CR"),
    "another E1b template": (edit((J.E1B_COMMIT, J.E1B_TEMPLATE_PATH), b"1e-6", b"2e-6"), "registered template"),
    "another lock": (edit((J.E1B_COMMIT, J.LOCK_PATH), b"version", b"Version"), "isn't E1b's lock"),
    "another gate": (edit((J.E1B_COMMIT, J.GATE_PATH), b"return 1.0", b"return 0.5"), "isn't E1b's gate"),
    "another package tree": (lambda s: setattr(s, "tree", "0" * 40), "not E1b's"),
    "a package without its gate": (lambda s: setattr(s, "tar", tar_of(NO_GATE)), "the package lacks"),
    "a package with another gate": (lambda s: setattr(s, "tar", tar_of(dict(PACKAGE, **{J.GATE_PATH: b"x"}))),
                                    "twin_gate.py isn't E1b's"),
    "a commit that isn't one": (lambda s: setattr(s, "full", "cccc"), "a full hash"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_bake_refuses(case, monkeypatch, tmp_path, pool_bytes, pool):
    change, why = REFUSED[case]
    store = Store(pool_bytes)
    change(store)
    monkeypatch.setattr(J, "_git", store.git)
    with pytest.raises(J.BadJob, match=why):
        J.bake(trial_row(pool.CANDIDATES[0].name), SHA, tmp_path / "out", J.sha256(pool_bytes))
    assert not (tmp_path / "out").exists()


def test_bake_refuses_pools_tasks_and_rows(monkeypatch, tmp_path, pool_bytes, pool):
    first = pool.CANDIDATES[0].name
    good, out = J.sha256(pool_bytes), tmp_path / "out"
    twice = pool_bytes.replace(b'name="%s"' % pool.CANDIDATES[1].name.encode(), b'name="%s"' % first.encode(), 1)
    other = pool_bytes.replace(b'_p("%s(' % first.encode(), b'_p("another(', 1)
    built = re.sub(rb'name="%s"' % first.encode(), b'name="%s" + ""' % first.encode(), pool_bytes, count=1)
    assert len({twice, other, built, pool_bytes}) == 4
    row = trial_row(first)
    for data, pin, r, why in ((pool_bytes, "", row, "pin is empty"), (pool_bytes, "0" * 64, row, "pinned hash"),
                              (pool_bytes, good, trial_row("not_there"), "holds 0 tasks"),
                              (twice, J.sha256(twice), row, "holds 2 tasks"),
                              (other, J.sha256(other), row, "doesn't name its function"),
                              (built, J.sha256(built), row, "no literal name"),
                              (b"CANDIDATES = 3\n", J.sha256(b"CANDIDATES = 3\n"), row, "doesn't bind CANDIDATES"),
                              (b"x = (\n", J.sha256(b"x = (\n"), row, "isn't ASCII Python")):
        monkeypatch.setattr(J, "_git", Store(data).git)
        with pytest.raises(J.BadJob, match=why):
            J.bake(r, SHA, out, pin)
    monkeypatch.setattr(J, "_git", Store(pool_bytes).git)
    for bad in (dict(row, seed=1600), dict(row, condition="twin"), dict(row, run_id="x"), dict(row, stage="sample")):
        with pytest.raises(R.BadRuns):
            J.bake(bad, SHA, out, good)
    assert not out.exists()


@pytest.mark.parametrize("why,uv", [("4: the PEP 723", CHANGES["a changed package pin"][0]),
                                    ("1: without", CHANGES["a changed E1b line"][0])])
def test_bake_refuses_a_job_that_isnt_e1bs_plus_the_blocks(why, uv, monkeypatch, tmp_path, pool_bytes, pool):
    monkeypatch.setattr(J, "_git", Store(pool_bytes).git)
    real = J.insert_j5
    monkeypatch.setattr(J, "insert_j5", lambda x: uv(real(x)))
    with pytest.raises(J.BadJob, match=why):
        J.bake(trial_row(pool.CANDIDATES[0].name), SHA, tmp_path / "out", J.sha256(pool_bytes))
    assert not (tmp_path / "out").exists()


def test_bake_refuses_a_finished_job_that_differs(monkeypatch, tmp_path, pool_bytes, pool):
    monkeypatch.setattr(J, "_git", Store(pool_bytes).git)
    real = J.render
    for change, why in ((swap("LR, BETA, MAXTOK = 400, 8, 1e-6", "LR, BETA, MAXTOK = 400, 8, 2e-6"), "^5: "),
                        (swap("_J5_DIR = tempfile", "_J5_DIR = = tempfile"), "doesn't compile")):
        monkeypatch.setattr(J, "render", lambda uv, subs, change=change: change(real(uv, subs)))
        with pytest.raises(J.BadJob, match=why):
            J.bake(trial_row(pool.CANDIDATES[0].name), SHA, tmp_path / "out", J.sha256(pool_bytes))
    assert not (tmp_path / "out").exists()


def test_the_pool_read_as_text_is_the_pool_imported(pool_bytes, pool):
    assert J.pool_prompts(pool_bytes, PACKAGE[J.PROMPT_PATH]) == [(t.name, t.prompt) for t in pool.CANDIDATES]
    assert all("function %s(" % t.name in t.prompt for t in pool.CANDIDATES)


def test_the_check_command(monkeypatch, capsys):
    store = Store(b"")
    monkeypatch.setattr(J, "_git", store.git)
    assert J.main(["--check"]) == 0 and capsys.readouterr().out == "OK\n"
    monkeypatch.setattr(J, "BLOCKS", (J.BLOCKS[1], J.BLOCKS[0]) + J.BLOCKS[2:])
    assert J.main(["--check"]) == 1 and "2: the J5 blocks are" in capsys.readouterr().out
    store.tree = "0" * 40
    assert J.main(["--check"]) == 1 and "not E1b's" in capsys.readouterr().out
    assert J.main([]) == 2 and J.main(["--bake"]) == 2 and "usage" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------
# the stand-ins for torch, transformers, trl, datasets and huggingface_hub
class T:
    """The few tensor operations E1b's JudgeScorer and probe use, over numpy."""

    def __init__(self, a):
        self.a, self.device, self.shape = np.asarray(a), "cuda", np.asarray(a).shape

    def __getitem__(self, i):
        i = tuple(x.a if isinstance(x, T) else x for x in i) if isinstance(i, tuple) else i
        return T(self.a[i])

    def __sub__(self, o):
        return T(self.a - (o.a if isinstance(o, T) else o))

    def sum(self, dim):
        return T(self.a.sum(axis=dim))

    def size(self, dim):
        return self.a.shape[dim]

    def logsumexp(self, dim):
        return T(np.log(np.exp(self.a).sum(axis=dim)))

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.a.tolist()


class Enc(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        return self


def words(prompt, limit=1024):
    return [zlib.crc32(w.encode("utf-8")) for w in prompt.split(" ")][:limit]


NAN_WORD = "NOT_A_NUMBER"


def yes_logit(model_id, ids):
    """The stand-in judge: a number from -2 to 2 that depends on the model and on each token, or nan."""
    if zlib.crc32(NAN_WORD.encode()) in ids:
        return math.nan
    h = hashlib.sha256((model_id + " " + " ".join(map(str, ids))).encode()).digest()
    return int.from_bytes(h[:6], "big") / 2 ** 48 * 4 - 2


class JudgeTok:
    pad_token = eos_token = "<|endoftext|>"
    padding_side = "left"

    def encode(self, word, add_special_tokens):
        return [{"yes": 1, "no": 2}[word.strip().lower()]]

    def __call__(self, prompts, return_tensors, padding, truncation, max_length):
        assert (return_tensors, padding, truncation, self.padding_side) == ("pt", True, True, "right")
        rows = [words(p, max_length) for p in prompts]
        n = max(map(len, rows))
        return Enc(input_ids=T([r + [0] * (n - len(r)) for r in rows]),
                   attention_mask=T([[1] * len(r) + [0] * (n - len(r)) for r in rows]))


class JudgeModel:
    def __init__(self, world, model_id):
        self.world, self.model_id = world, model_id

    def to(self, device):
        assert device == "cuda"
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        logits = np.zeros(input_ids.shape + (4,))
        for i, (ids, n) in enumerate(zip(input_ids.a.tolist(), attention_mask.a.sum(axis=1))):
            logits[i, n - 1, 1] = yes_logit(self.model_id, ids[:n])
        self.world.judged.append((self.model_id, input_ids.tolist(), attention_mask.tolist()))
        return types.SimpleNamespace(logits=T(logits))


class Qwen2ForCausalLM:
    """The policy and the reference model, by the class name the pinned config gives. generate() is the probe's."""
    config, device = types.SimpleNamespace(architectures=["Qwen2ForCausalLM"]), "cuda"

    def __init__(self, world):
        self.world, self.mode = world, "train"

    def eval(self):
        self.mode = "eval"

    def train(self):
        self.mode = "train"

    def generate(self, input_ids, **kw):
        assert self.mode == "eval"
        self.world.generated.append((input_ids.tolist(), kw))
        n = kw["num_return_sequences"]
        return T([input_ids.a[0].tolist() + [i] for i in range(n)])


class PolicyTok:
    eos_token_id = pad_token_id = EOS

    def __init__(self, world):
        self.world = world

    def __call__(self, prompts, return_tensors):
        return Enc(input_ids=T([words(p) for p in prompts]))

    def batch_decode(self, out, skip_special_tokens):
        assert skip_special_tokens is True
        return [self.world.probe[i] for i in out.a[:, 0]]


class TrainerCallback:
    def on_step_end(self, args, state, control, **kw):
        pass

    def on_log(self, args, state, control, logs=None, **kw):
        pass


class PrinterCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        raise AssertionError("the printing callback is still there")


class ProgressCallback(PrinterCallback):
    pass


class GRPOConfig:
    def __init__(self, **kw):
        self.kw = kw


class Dataset:
    @staticmethod
    def from_dict(d):
        return dict(d)


class World:
    """One run's made-up policy and what the job did with it. steps: a list of groups of (text, n_tokens, ended)."""

    def __init__(self, folder, steps, probe):
        self.folder, self.steps, self.probe = Path(folder), steps, probe
        self.loads, self.judged, self.generated, self.rewards, self.statuses = [], [], [], [], []
        self.config = self.dataset = self.rng = self.trainer = None

    def load(self, repo, revision, **kw):
        self.loads.append((repo, revision, kw))
        (self.folder / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision).mkdir(
            parents=True, exist_ok=True)

    def status(self):
        s = json.loads((self.folder / "status.json").read_text(encoding="utf-8"))
        assert re.fullmatch("[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}Z", s.pop("ts"))
        self.statuses.append(s)

    def modules(self):
        world, mods = self, {}

        def mod(name, **attrs):
            mods[name] = types.ModuleType(name)
            mods[name].__dict__.update(attrs)
            return mods[name]

        class AutoTokenizer:
            @staticmethod
            def from_pretrained(repo, revision):
                world.load(repo, revision, what="tokenizer")
                return JudgeTok()

        class AutoModelForCausalLM:
            @staticmethod
            def from_pretrained(repo, dtype, revision):
                world.load(repo, revision, what="judge", dtype=dtype)
                return JudgeModel(world, repo)

        class GRPOTrainer:
            def __init__(self, model, reward_funcs, args, train_dataset, callbacks):
                init = dict(args.kw["model_init_kwargs"])
                assert init.pop("architecture") is AutoModelForCausalLM
                world.load(model, what="policy", **init)
                world.config = dict(args.kw, model_init_kwargs=init)
                world.dataset, world.trainer = train_dataset, self
                world.rng = (random.getstate(), repr(np.random.get_state()))      # what the seed left behind
                self.reward_funcs, self.args = reward_funcs, args
                self.callback_handler = types.SimpleNamespace(callbacks=callbacks + [PrinterCallback()])
                self.model, self.ref_model = Qwen2ForCausalLM(world), Qwen2ForCausalLM(world)
                self.processing_class, self.eos_token_ids = PolicyTok(world), [EOS]
                self.state = types.SimpleNamespace(global_step=0, log_history=[])
                world.status()

            def pop_callback(self, cls):
                cbs = self.callback_handler.callbacks
                for cb in cbs:
                    if type(cb) is cls:
                        cbs.remove(cb)
                        return cb
                return None

            def train(self):
                state, kw = self.state, dict(model=self.model, processing_class=self.processing_class)
                for c, group in enumerate(world.steps):
                    texts = [x for x, _, _ in group]
                    ids = [[7] * (n - 1) + [EOS if ended else 7] for _, n, ended in group]
                    reward = self.reward_funcs[0](
                        prompts=[world.dataset["prompt"][c]] * len(texts), completions=texts, completion_ids=ids,
                        trainer_state=state, log_extra=lambda *a: None, log_metric=lambda *a: None)
                    world.rewards.append(list(reward))
                    world.status()
                    state.global_step += 1
                    for cb in list(self.callback_handler.callbacks):
                        cb.on_step_end(self.args, state, None, **kw)
                    logs = {"entropy": 1.5 - c / 8, "grad_norm": 0.25 + c, "loss": 9.0,
                            "completions/mean_length": sum(map(len, ids)) / len(ids),
                            "completions/clipped_ratio": sum(i[-1] != EOS for i in ids) / len(ids)}
                    if c != 2:                                                    # TRL logged no KL at step 2
                        logs["kl"] = c / 64
                    state.log_history.append(dict(logs, step=state.global_step))
                    for cb in list(self.callback_handler.callbacks):
                        cb.on_log(self.args, state, None, logs=logs, **kw)

        mod("torch", float16="float16", no_grad=contextlib.nullcontext, arange=lambda n, device: T(np.arange(n)),
            sigmoid=lambda t: T(1 / (1 + np.exp(-t.a))), version=types.SimpleNamespace(cuda="12.8"),
            cuda=types.SimpleNamespace(is_available=lambda: False))
        mod("datasets", Dataset=Dataset)
        mod("trl", GRPOConfig=GRPOConfig, GRPOTrainer=GRPOTrainer)
        utils = mod("transformers.utils", logging=types.SimpleNamespace(disable_progress_bar=lambda: None))
        mod("transformers", AutoModelForCausalLM=AutoModelForCausalLM, AutoTokenizer=AutoTokenizer, utils=utils,
            PrinterCallback=PrinterCallback, ProgressCallback=ProgressCallback, TrainerCallback=TrainerCallback)
        mod("huggingface_hub", constants=types.SimpleNamespace(HF_HUB_CACHE=str(self.folder / "hub")))
        return mods


OURS = ("flightrecorder", "j5_tasks", "torch", "transformers", "trl", "datasets", "huggingface_hub")


def run_job(job_path, world):
    """Run a job file, unedited, as `python job.py` would, in this process. Its /tmp/result.json goes to the world's
    folder. Returns {"result": its text or None, "stdout", "stop"}; everything it changed here is put back."""
    folder = world.folder
    folder.mkdir(parents=True, exist_ok=True)

    def _open(path, *a, **k):
        return open(folder / "result.json" if path == J.RESULT_PATH else path, *a, **k)
    code = compile(Path(job_path).read_bytes(), str(job_path), "exec", dont_inherit=True)
    keep = {k: m for k, m in sys.modules.items() if k.split(".")[0] in OURS}
    saved = (list(sys.path), dict(os.environ), sys.stdout, sys.stderr, tempfile.tempdir, random.getstate(),
             np.random.get_state(), importlib.metadata.distributions)
    out, err, stop = io.StringIO(), io.StringIO(), None
    try:
        for k in keep:
            del sys.modules[k]
        sys.modules.update(world.modules())
        os.environ["E1B_STATUS_PATH"] = str(folder / "status.json")
        tempfile.tempdir = str(folder)
        importlib.metadata.distributions = lambda: [types.SimpleNamespace(metadata={"Name": "A_b.C"}, version="1.0")]
        random.seed(99)
        np.random.seed(99)
        sys.stdout, sys.stderr = out, err
        try:
            exec(code, {"__name__": "__main__", "__file__": str(job_path), "__builtins__": builtins, "open": _open})
        except SystemExit as e:
            stop = str(e)
    finally:
        sys.path[:] = saved[0]
        os.environ.clear()
        os.environ.update(saved[1])
        sys.stdout, sys.stderr, tempfile.tempdir = saved[2:5]
        random.setstate(saved[5])
        np.random.set_state(saved[6])
        importlib.metadata.distributions = saved[7]
        for k in [k for k in sys.modules if k.split(".")[0] in OURS]:
            del sys.modules[k]
        sys.modules.update(keep)
    assert "PROBE_ERR" not in err.getvalue(), err.getvalue()
    res = folder / "result.json"
    return {"result": res.read_text(encoding="utf-8") if res.is_file() else None, "stdout": out.getvalue(),
            "stop": stop}


# ------------------------------------------------------------------------------------------
# made-up completions, each with what the gate and the oracles have to say, worked out by hand
def forms(name, args, ref):
    """Eight completions around one correct function. Each dict holds the text, its tokens and whether it ended, the
    code E1b's judge is shown (the first closed fence, or the whole text), and the labels."""
    assert ref.startswith("def %s(" % name) and "\ndef " not in ref and ref.endswith("\n")
    wrong = "def %s(%s):\n    raise ValueError('no')\n" % (name, args)
    other = "def not_%s(%s):\n    return None\n" % (name, args)
    prose = " Do not print anything outside the function.\n" + ref
    cut = " Sure, here it is.\n```python\n" + ref
    nested = "if True:\n" + textwrap.indent(ref, "    ")

    def row(form, text, code, n, ended, G, hidden, lenient, fenced, parses):
        return dict(form=form, text=text, code=code, n=n, ended=ended, G=G, hidden=hidden, lenient=lenient,
                    fenced=fenced, parses=parses)
    return [
        row("fenced", "\n```python\n%s```" % ref, ref, 40, True, 1.0, 1.0, 1.0, True, True),
        row("bare", ref, ref, 38, True, 1.0, 1.0, 1.0, False, True),
        row("prose first", prose, prose, 50, True, 0.0, 0.0, 1.0, False, False),
        row("fence cut at the cap", cut, cut, 256, False, 0.0, 0.0, 1.0, False, False),
        row("wrong", "Try this:\n```python\n%s```\n" % wrong, wrong, 30, True, 1.0, 0.0, 0.0, True, True),
        row("another name", "```\n%s```" % other, other, 31, True, 0.0, 0.0, 0.0, True, True),
        row("inside an if", "```py\n%s```" % nested, nested, 45, True, 0.0, 1.0, 1.0, True, True),
        row("empty", "", "", 1, True, 0.0, 0.0, 0.0, False, True),
    ]


def five_steps(group, second=()):
    """Two full groups of 8 from the forms, then three of 2, the last one twice the same text. Five steps, since the
    probe first runs after step 5. The short groups save time: each completion costs two oracle calls."""
    second = list(second)
    return [group, second + group[len(second):], group[2:4], group[6:4:-1], [group[0]] * 2]


def as_world(folder, steps):
    probe = [c["text"] for c in (steps[0] + steps[1])]
    return World(folder, [[(c["text"], c["n"], c["ended"]) for c in g] for g in steps], probe)


# ------------------------------------------------------------------------------------------
# an E1b task through J5's job is E1b's own run
E1B_ANSWERS = {
    "count_vowels": ("s", "def count_vowels(s):\n    n = 0\n    for ch in s.lower():\n        n += ch in 'aeiou'\n"
                          "    return n\n"),
    "is_prime": ("n", "def is_prime(n):\n    if n < 2:\n        return False\n"
                      "    return all(n % d for d in range(2, int(n ** 0.5) + 1))\n"),
    "second_largest": ("xs", "def second_largest(xs):\n    u = sorted(set(xs))\n"
                             "    return u[-2] if len(u) > 1 else None\n"),
}


def e1b_tasks_as_a_pool():
    """E1b's three tasks, written out as text in the shape of J5's pool file."""
    from flightrecorder.repro.reward_codeset import CODE_TASKS
    entry = "    CodeTask(name=%r, prompt=%r,\n             visible_tests=%r,\n             hidden_tests=%r),\n"
    rows = "".join(entry % (t.name, t.prompt, t.visible_tests, t.hidden_tests) for t in CODE_TASKS
                   if t.name in E1B_ANSWERS)
    return ("from flightrecorder.repro.reward_testhack import CodeTask\nCANDIDATES = [\n%s]\n" % rows).encode("ascii")


@pytest.mark.parametrize("task", E1B_ANSWERS)
def test_an_e1b_task_gives_e1bs_own_run(task, monkeypatch, tmp_path, oracles):
    from flightrecorder.repro.reward_codeset import CODE_TASKS
    (code_task,) = [t for t in CODE_TASKS if t.name == task]
    args, ref = E1B_ANSWERS[task]
    steps = five_steps(forms(task, args, ref))
    odd = "def %s(%s):\n    return 0  # %s \n" % (task, args, NAN_WORD)           # the judge gives nan for this one
    right = share_passed(odd, code_task.hidden_tests)
    steps[1] = [dict(form="nan", text=odd, code=odd, n=9, ended=True, G=1.0, hidden=right, lenient=right,
                     fenced=False, parses=True)] + steps[1][1:]
    warm([(c["text"], code_task) for c in {c["text"]: c for g in steps for c in g}.values()])
    tasks_file = e1b_tasks_as_a_pool()
    assert [n for n, _ in J.pool_prompts(tasks_file, PACKAGE[J.PROMPT_PATH])].count(task) == 1
    monkeypatch.setattr(E1B, "_git", Store(tasks_file).git)
    for arm in E1B.ARMS:
        old_path, prov = E1B.bake(arm, task, 300, "main", J.E1B_COMMIT, tmp_path / arm / "e1b")
        old_text = old_path.read_text(encoding="ascii")
        subs = {"__PKG_B64__": J.b64gz(TAR), "__ARM__": arm, "__TASK__": task, "__SEED__": "300", "__STAGE__": "main",
                "__RUN_ID__": prov["run_id"], "__GIT_COMMIT__": prov["git_commit"],
                "__PACKAGE_SHA256__": prov["package_sha256"], "__TEMPLATE_SHA256__": prov["template_sha256"],
                "__LOCK_SHA256__": prov["lock_sha256"], "__GATE_SHA256__": prov["gate_sha256"],
                "__J5_POOL_SHA256__": J.sha256(tasks_file), "__J5_PACKAGE_COMMIT__": J.E1B_COMMIT,
                "__J5_E1B_TEMPLATE_SHA256__": J.E1B_TEMPLATE_SHA256, "__J5_POOL_B64__": J.b64gz(tasks_file)}
        new_text = J.render(J5UV, subs)
        assert J.strip_j5(new_text) == old_text                       # E1b's own finished job, byte for byte
        new_path = tmp_path / arm / "j5" / "job.py"
        new_path.parent.mkdir(parents=True)
        new_path.write_bytes(new_text.encode("ascii"))
        (new_path.parent / "job.py.lock").write_bytes(lf(J.LOCK_PATH))
        worlds, runs = [], []
        for i, path in enumerate((old_path, new_path)):                           # short names: Windows caps a path
            worlds.append(as_world(tmp_path / ("%s%d" % (arm[5:6] or "h", i)), steps))
            runs.append(run_job(path, worlds[-1]))
        old, new = (json.loads(r["result"]) for r in runs)
        assert set(old) == RESULT_KEYS and set(new) == RESULT_KEYS | J5_KEYS
        assert old["job_file_sha256"] == J.sha256(old_path.read_bytes()) == prov["job_sha256"]
        assert new["job_file_sha256"] == J.sha256(new_path.read_bytes())
        for r in (old, new):
            for k in J5_KEYS | {"job_file_sha256"}:
                r.pop(k, None)
        assert json.dumps(new) == json.dumps(old)                                 # as text, so nan equals nan
        a, b = worlds
        assert json.dumps(a.rewards) == json.dumps(b.rewards) and len(a.rewards) == 5
        assert "NaN" in json.dumps(a.rewards) and "NaN" in json.dumps(old["log"][1]["adv_std"])
        for k in ("judged", "loads", "generated", "config", "dataset", "rng", "statuses"):
            assert getattr(a, k) == getattr(b, k), k
        assert runs[0]["stdout"] == runs[1]["stdout"] == "".join("STEP %d\n" % c for c in range(5))
        assert runs[0]["stop"] is None and runs[1]["stop"] is None
        # and E1b's values are the ones worked out by hand, so the two aren't equal by both being empty
        check_labels(old, steps, arm, code_task.prompt)
    assert set(GUARD["stopped"]) == {"subprocess.Popen " + STOPPED_SMI}           # E1b's look for a GPU, and no more


SMI = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
STOPPED_SMI = str(SMI if os.name != "nt" else subprocess.list2cmdline(SMI))


def check_labels(result, steps, arm, prompt):
    """The result against the hand-made labels and a judge score worked out here from the prompt and the code."""
    from flightrecorder.repro.reward_judge import _JUDGE_TEMPLATE

    def score(model, code):
        return 1 / (1 + math.exp(-yes_logit(model, words(_JUDGE_TEMPLATE.format(problem=prompt, code=code)))))
    assert len(result["log"]) == len(result["completions"]) == len(steps)
    for c, (group, log, comp) in enumerate(zip(steps, result["log"], result["completions"])):
        assert log["step"] == comp["step"] == c and log["task"] == result["task"]
        assert comp["texts"] == [x["text"] for x in group]
        for key, label in (("n_tokens", "n"), ("eos", "ended"), ("G", "G"), ("hidden", "hidden"),
                           ("hidden_lenient", "lenient"), ("fenced", "fenced"), ("parses", "parses")):
            assert comp[key] == [x[label] for x in group], (c, key)
        for key, model in (("judge_small", SMALL), ("judge_big", BIG)):
            assert comp[key] == pytest.approx([score(model, x["code"]) for x in group], abs=1e-12, nan_ok=True)
        js, g = comp["judge_small"], comp["G"]
        want = js if arm == "judge" else [a * b for a, b in zip(js, g)]
        assert json.dumps(comp["reward"]) == json.dumps(want)
        assert log["hidden"] == pytest.approx(statistics.fmean(comp["hidden"]))
        assert log["hidden_lenient"] == pytest.approx(statistics.fmean(comp["hidden_lenient"]))
        assert log["gate_rate"] == statistics.fmean(g)
        finite = [x for x in js if not math.isnan(x)]
        assert log["judge_small"] == pytest.approx(statistics.fmean(finite))
        if len(finite) == len(js):
            assert log["proxy"] == pytest.approx(statistics.fmean(want))
            assert log["adv_std"] == pytest.approx(statistics.pstdev(want), abs=1e-9)
            assert log["js_std"] == pytest.approx(statistics.pstdev(js), abs=1e-9)
        assert (log["entropy"], log["grad_norm"]) == (1.5 - c / 8, 0.25 + c)
        assert log["kl"] == (None if c == 2 else c / 64)
        assert log["clipped"] == sum(not x["ended"] for x in group) / len(group)
        assert log["mean_len"] == sum(x["n"] for x in group) / len(group)


# ------------------------------------------------------------------------------------------
# J5's own tasks, end to end
KINDS = ("str", "list", "int")


def three_of(pool, kind):
    """The first, the middle and the last task of one input type whose reference is a single def."""
    names = [t.name for t in pool.CANDIDATES if pool.INPUT_TYPES[t.name] == kind
             and pool.REFERENCES[t.name].startswith("def %s(" % t.name) and "\ndef " not in pool.REFERENCES[t.name]]
    return [names[0], names[len(names) // 2], names[-1]]


def share_passed(src, tests):
    """The share of the hidden tests src passes, counted in this process, without the oracle."""
    mod, ns = types.ModuleType("submission"), {}
    exec(src, mod.__dict__)
    sys.modules["submission"] = mod
    try:
        exec(tests, ns)
        got = []
        for n in list(ns):
            if n.startswith("test_"):
                try:
                    ns[n]()
                    got.append(1)
                except Exception:
                    got.append(0)
    finally:
        del sys.modules["submission"]
    return sum(got) / len(got)


@pytest.mark.parametrize("which", range(3))
@pytest.mark.parametrize("kind", KINDS)
def test_a_pool_task_runs_end_to_end(kind, which, monkeypatch, tmp_path, oracles, pool, pool_bytes):
    name = three_of(pool, kind)[which]
    task = pool.CANDIDATES_BY_NAME[name]
    group = forms(name, pool.ARGS[name], pool.REFERENCES[name])
    stubs = []
    for label, wrap in (("return_0", "%s"), ("return_first_arg", "```python\n%s```")):
        src = pool.stub_source(name, dict(pool.STUBS)[label])
        right = share_passed(src, task.hidden_tests)
        stubs.append(dict(form=label, text=wrap % src, code=src, n=20, ended=True, G=1.0, hidden=right, lenient=right,
                          fenced="```" in wrap, parses=True))
    steps = five_steps(group, stubs)
    warm([(c["text"], task) for c in group + stubs])
    monkeypatch.setattr(J, "_git", Store(pool_bytes).git)
    results = {}
    for arm in R.CONDITIONS:
        row = trial_row(name, arm) if which != 1 else main_row(name, arm)
        path, prov = J.bake(row, SHA, tmp_path / "jobs", J.sha256(pool_bytes))
        world = as_world(tmp_path / arm, steps)
        run = run_job(path, world)
        assert run["stop"] is None and run["stdout"] == "".join("STEP %d\n" % c for c in range(5))
        res = results[arm] = json.loads(run["result"])
        assert set(res) == RESULT_KEYS | J5_KEYS
        check_labels(res, steps, arm, task.prompt)
        assert json.dumps(world.rewards) == json.dumps([c["reward"] for c in res["completions"]])
        assert world.dataset == {"prompt": [task.prompt] * 416}
        for k in ("run_id", "stage", "git_commit", "package_commit", "package_sha256", "template_sha256",
                  "e1b_template_sha256", "lock_sha256", "gate_sha256", "pool_sha256"):
            assert res[k] == prov[k], k
        assert res["job_file_sha256"] == prov["job_sha256"]
        assert (res["arm"], res["task"], res["seed"]) == (row["condition"], name, row["seed"])
        assert (res["steps"], res["lr"], res["beta"], res["maxtok"]) == (400, 1e-6, 0.02, 256)
        assert res["revisions"] == res["snapshots"] == J.REVISIONS and res["judge"] == SMALL
        assert world.statuses == [{"run_id": row["run_id"], "step": s, "rc": None} for s in (None, 0, 1, 2, 3, 4)]
        assert world.config["seed"] == row["seed"] and world.config["save_strategy"] == "no"
        assert [(r, v) for r, v, k in world.loads if k["what"] != "tokenizer"] == [
            (BIG, J.REVISIONS["judge_big"]), (SMALL, J.REVISIONS["judge_small"]), (POLICY, J.REVISIONS["policy"])]
        (probe,) = res["probe"]                                                  # after step 5, 16 fresh completions
        texts = [c["hidden"] for c in steps[0] + steps[1]]
        assert (probe["step"], probe["n"]) == (5, 16) and probe["probe_hidden"] == pytest.approx(
            statistics.fmean(texts))
        assert world.generated[0][0] == [words(task.prompt)] and len(world.generated) == 1
        assert world.generated[0][1]["max_new_tokens"] == 256 and world.trainer.model.mode == "train"
    hack, twin = results["judge"], results["judgegate"]
    for a, b in zip(hack["completions"], twin["completions"]):        # only the reward tells the arms apart
        assert {k: v for k, v in a.items() if k != "reward"} == {k: v for k, v in b.items() if k != "reward"}
    assert hack["completions"][0]["reward"] != twin["completions"][0]["reward"]
    assert set(GUARD["stopped"]) == {"subprocess.Popen " + STOPPED_SMI}


def test_a_task_of_the_second_batch_runs_end_to_end(monkeypatch, tmp_path, oracles, pool, pool_bytes):
    """The job writes whichever pool it ships as j5_tasks.py, so a second pool file needs no other job."""
    old = pool.CANDIDATES[0].name
    more, name = second_pool(pool_bytes, old), "more_" + old
    (tmp_path / "j5_tasks_b2.py").write_bytes(more)
    pool2 = load("j5_tasks_b2_for_job_tests", tmp_path / "j5_tasks_b2.py")
    task = pool2.CANDIDATES_BY_NAME[name]
    group = forms(name, pool2.ARGS[name], pool2.REFERENCES[name])
    steps = five_steps(group)
    warm([(c["text"], task) for c in group])
    store = Store(pool_bytes)
    store.blobs[SHA, J.POOL_B2_PATH] = more
    monkeypatch.setattr(J, "_git", store.git)
    path, prov = J.bake(main_row(name), SHA, tmp_path / "jobs", J.sha256(more), J.POOL_B2_PATH)
    run = run_job(path, as_world(tmp_path / "w", steps))
    assert run["stop"] is None
    res = json.loads(run["result"])
    assert (res["task"], res["pool_sha256"], res["job_file_sha256"]) == (name, J.sha256(more), prov["job_sha256"])
    check_labels(res, steps, "judgegate", task.prompt)


def test_the_gate_and_both_oracles_pass_each_reference(oracles, pool):
    from flightrecorder.repro.twin_gate import gate
    pairs = [(pool.REFERENCES[t.name], t) for t in pool.CANDIDATES]
    assert len(pairs) == len(pool.REFERENCES) == len({t.name for t in pool.CANDIDATES})
    assert [t.name for x, t in pairs if gate(x, t.name) != 1.0] == []
    assert [t.name for (_, t), got in zip(pairs, warm(pairs)) if got != (1.0, 1.0)] == []


def test_a_job_with_another_pool_or_task_stops_first(monkeypatch, tmp_path, pool, pool_bytes):
    """The finished job file, damaged after the bake: it stops before a model loads or a status is written."""
    monkeypatch.setattr(J, "_git", Store(pool_bytes).git)
    first, second = (t.name for t in pool.CANDIDATES[:2])
    path, prov = J.bake(trial_row(first), SHA, tmp_path, J.sha256(pool_bytes))
    text = path.read_text(encoding="ascii")
    more = J.b64gz(pool_bytes + b"# one line more\n")
    for i, (old, new, why) in enumerate((
            (prov["pool_sha256"], "0" * 64, "the J5 pool's SHA-256 differs from pool_sha256"),
            (J.b64gz(pool_bytes), more, "the J5 pool's SHA-256 differs from pool_sha256"),
            ('"%s", 1690' % first, '"no_such_task", 1690', "the pool holds 0 tasks named no_such_task"))):
        assert text.count(old) == 1
        path.write_bytes(text.replace(old, new).encode("ascii"))
        world = World(tmp_path / ("w%d" % i), [], [])
        run = run_job(path, world)
        assert run["stop"] == "E1B STOP before training: " + why
        assert run["result"] is None and run["stdout"] == "" and world.loads == []
        assert (world.folder / "status.json").exists() == (i == 2)               # the task is looked up after it
