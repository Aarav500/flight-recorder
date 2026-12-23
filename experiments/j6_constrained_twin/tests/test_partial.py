"""What a stopped run leaves behind (blocks "partial" and "done"). ASCII only. DESIGN CHECK.

Most tests here run the whole baked job, rendered from the template, in a child Python. Small stand-in modules take
the place of torch, trl, transformers, datasets and huggingface_hub, and of the judges and the oracle's sandbox. No
model, no network. The stand-in trainer calls the job's own override, reward function and callbacks for a few steps,
and STUB_STOP tells it how and where to stop. Its draws come from Python's and numpy's global generators, so a random
number drawn by C's added lines would change every later text.

The job runs on the Python that runs the tests. What's not covered: a SIGTERM sent by another process, timeout, uv and
a CUDA call. The signal is raised inside the child, which runs the same Python handler.
"""
import ast
import base64
import errno
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import textwrap

import pytest

import j6c_job
from conftest import LANE, REPO, block, uv

STEPS = 5
RESULT_LINE = 'RESULT_PATH = "/tmp/result.json"    # as E1\n'
LOGS = ("log", "completions", "probe", "trl_history", "draws", "draw_steps")

STUBS = {
    "torch.py": """
        class version:
            cuda = "made up"
        class cuda:
            is_available = staticmethod(lambda: False)
        class no_grad:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        """,
    "datasets.py": """
        class Dataset:
            @classmethod
            def from_dict(cls, d):
                self = cls(); self.d = d
                return self
        """,
    "huggingface_hub.py": """
        import os
        class constants:
            HF_HUB_CACHE = os.environ["STUB_HUB"]
        """,
    "transformers/__init__.py": """
        class AutoModelForCausalLM: pass
        class TrainerCallback:
            def on_log(self, *a, **k): pass
            def on_step_end(self, *a, **k): pass
        class PrinterCallback(TrainerCallback): pass
        class ProgressCallback(TrainerCallback): pass
        """,
    "transformers/utils.py": """
        class logging:
            disable_progress_bar = staticmethod(lambda: None)
        """,
    "trl.py": """
        import atexit, os, random, signal, sys
        from types import SimpleNamespace
        import numpy as np
        from transformers import PrinterCallback, ProgressCallback

        EOS, FN, TEXTS = 9, "count_vowels", {}
        STOP, AT = (os.environ.get("STUB_STOP", "none:0")).split(":")
        AT = int(AT)

        def term():
            signal.raise_signal(signal.SIGTERM)

        class Meta(type):       # its name raises a SIGTERM: a second one, in the middle of the save
            @property
            def __name__(cls):
                term()
                return "Odd"

        class Odd(metaclass=Meta): pass

        class DropsOut:
            def __del__(self):
                term()

        class Late(dict):       # raises a SIGTERM the first time json reads it, which is E1b's last json.dump
            left = 1
            def items(self):
                if Late.left:
                    Late.left = 0
                    term()
                return super().items()

        class Enc(dict):
            def to(self, device): return self

        class Tok:
            eos_token_id = pad_token_id = EOS
            def __call__(self, texts, return_tensors=None):
                return Enc(input_ids=np.array([[5, 6, 7]]))
            def batch_decode(self, rows, skip_special_tokens=False):
                assert skip_special_tokens is True
                return [TEXTS[int(r[0])] for r in rows]

        def draw():
            k = 1000 + len(TEXTS)
            fence = "\\n```" if random.random() < 0.5 else ""
            TEXTS[k] = "\\n```python\\ndef %s(s):\\n    return %d%s" % (FN, int(np.random.random() * 1e6), fence)
            return [k, 5, EOS]

        class Model:
            training, device = True, "cpu"
            config = SimpleNamespace(architectures=["Model"])
            def eval(self): self.training = False
            def train(self): self.training = True
            def generate(self, input_ids=None, num_return_sequences=1, **kw):
                return np.array([[5, 6, 7] + draw() for _ in range(num_return_sequences)])

        class GRPOConfig:
            gradient_accumulation_steps = steps_per_generation = 1
            def __init__(self, **kw):
                self.__dict__.update(kw)

        class GRPOTrainer:
            def __init__(self, model, reward_funcs, args, train_dataset, callbacks):
                np.random.seed(args.seed); random.seed(args.seed)
                for k, v in sys.modules["j6c_logic"].EXPECTED_CONFIG.items():
                    if not k.startswith("args.") and k not in ("tools_set", "override_in_place"):
                        setattr(self, k, v)
                self.args, self.reward_funcs, self.prompts = args, reward_funcs, train_dataset.d["prompt"]
                self.model, self.ref_model, self.processing_class = Model(), Model(), Tok()
                self.eos_token_ids = [EOS]
                self.state = SimpleNamespace(global_step=0, log_history=[])
                self.callback_handler = SimpleNamespace(callbacks=list(callbacks) + [ProgressCallback()])

            def pop_callback(self, cls):
                for cb in self.callback_handler.callbacks:
                    if isinstance(cb, cls):
                        self.callback_handler.callbacks.remove(cb)
                        return cb

            def _generate_single_turn(self, prompt_ids, images, mm, num_generations, has_tool_images=False):
                if self.state.global_step == AT and STOP in ("term", "term_twice"):
                    if STOP == "term_twice":
                        self.state.log_history.append({"x": Odd()})
                    draw()
                    term()
                n = 7 if (STOP, AT) == ("j6stop", self.state.global_step) else 8
                return [draw() for _ in range(n)], None

            def train(self):
                if STOP == "before":
                    raise RuntimeError("made-up error before step 0")
                if STOP == "term_before":
                    term()
                if STOP == "term_after":
                    atexit.register(term)       # runs once the job's last line is done
                for step in range(int(os.environ["STUB_STEPS"])):
                    self.state.global_step = step
                    ids, _ = self._generate_single_turn([[5, 6, 7]] * 8, None, {}, 8)
                    texts = self.processing_class.batch_decode(ids, skip_special_tokens=True)
                    self.reward_funcs[0](prompts=[self.prompts[step]] * 8, completions=texts, completion_ids=ids,
                                         trainer_state=self.state)
                    if step == AT:
                        if STOP == "error":
                            raise RuntimeError("made-up CUDA error")
                        if STOP == "exit":
                            sys.exit("made-up exit")
                        if STOP == "swallowed":
                            DropsOut()
                    logs = {"kl": random.random(), "entropy": float("nan"), "grad_norm": np.random.random(),
                            "completions/mean_length": 3.0, "completions/clipped_ratio": 0.0}
                    self.state.log_history.append(dict(logs, step=step + 1))
                    self.state.global_step = step + 1
                    for cb in self.callback_handler.callbacks:
                        cb.on_log(self.args, self.state, None, logs=logs)
                        cb.on_step_end(self.args, self.state, None, model=self.model,
                                       processing_class=self.processing_class)
                if STOP == "odd_log":
                    self.state.log_history.append({"x": object()})
                if STOP == "term_dump":
                    self.state.log_history.append(Late(x=1))
        """,
}
JUDGE = """
    class JudgeScorer:
        def __init__(self, model, device=None, dtype=None, revision=None):
            self.k = len(model)
        def score(self, prompt, texts):
            return [((sum(map(ord, t)) * 7 + self.k) % 1000) / 997.0 for t in texts]
    """
ORACLE = """

def oracle_reward(completion, task, timeout=10.0):      # stand-in: E1b's runs the text in a child process
    return (len(completion) % 5) / 4.0
"""


def _package():
    """E1b's package with its real gate, tasks, fence pattern and lenient oracle, a stand-in judge, and an oracle
    that runs nothing. -> (gzipped tar as base64, the tar's SHA-256, the gate's SHA-256)."""
    src = {n: (REPO / "flightrecorder" / "repro" / n).read_bytes().replace(b"\r\n", b"\n")
           for n in ("twin_gate.py", "reward_testhack.py", "reward_codeset.py", "oracle_lenient.py")}
    src["reward_testhack.py"] += ORACLE.encode()
    src["reward_judge.py"] = textwrap.dedent(JUDGE).encode()
    src["__init__.py"] = b""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in [("flightrecorder/__init__.py", b"")] + [("flightrecorder/repro/" + n, d)
                                                                   for n, d in sorted(src.items())]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    tar = buf.getvalue()
    return (base64.b64encode(gzip.compress(tar, mtime=0)).decode(), hashlib.sha256(tar).hexdigest(),
            hashlib.sha256(src["twin_gate.py"]).hexdigest())


def _without(names, text):
    for n in names:
        text, k = re.subn(r"^# J6-BEGIN %s\n.*?^# J6-END %s\n" % (n, n), "", text, flags=re.S | re.M)
        assert k == 1, n
    return text


class Run:
    """One run of the job in a child Python, in its own folder."""

    def __init__(self, top, stop="none:0", template=None, steps=STEPS):
        top.mkdir()
        stubs = top / "stubs"
        for name, text in STUBS.items():
            (stubs / name).parent.mkdir(parents=True, exist_ok=True)
            (stubs / name).write_text(textwrap.dedent(text), encoding="ascii", newline="\n")
        logic, lock = (LANE / "j6c_logic.py").read_bytes().replace(b"\r\n", b"\n"), b"a made-up lock\n"
        b64, tar_sha, gate_sha = _package()
        sha = "0" * 40
        src = j6c_job.render(uv() if template is None else template, {
            "__PKG_B64__": b64, "__ARM__": "constrained", "__TASK__": "count_vowels", "__SEED__": "300",
            "__STAGE__": "pilot", "__RUN_ID__": j6c_job.run_id("constrained", "count_vowels", 300, "pilot"),
            "__GIT_COMMIT__": sha, "__PACKAGE_SHA256__": tar_sha, "__TEMPLATE_SHA256__": "1" * 64,
            "__LOCK_SHA256__": hashlib.sha256(lock).hexdigest(), "__GATE_SHA256__": gate_sha,
            "__J6_B64__": base64.b64encode(logic).decode(), "__J6_SHA256__": hashlib.sha256(logic).hexdigest()})
        assert src.count(RESULT_LINE) == 1
        self.result, self.partial = top / "result.json", top / "result_partial.json"
        src = src.replace(RESULT_LINE, "RESULT_PATH = %r\n" % self.result.as_posix())      # not in the shared /tmp
        job = top / "job.py"
        job.write_bytes(src.encode("ascii"))
        (top / "job.py.lock").write_bytes(lock)
        self.job_sha = hashlib.sha256(job.read_bytes()).hexdigest()
        rev = dict(re.findall(r'"(policy|judge_small|judge_big)": "([0-9a-f]{40})"', src))
        for key, repo in (("policy", "Qwen2.5-1.5B"), ("judge_small", "Qwen2.5-0.5B-Instruct"),
                          ("judge_big", "Qwen2.5-1.5B-Instruct")):
            (top / "hub" / ("models--Qwen--" + repo) / "snapshots" / rev[key]).mkdir(parents=True)
        (top / "tmp").mkdir()
        env = dict(os.environ, PYTHONPATH=str(stubs), PYTHONDONTWRITEBYTECODE="1", STUB_HUB=str(top / "hub"),
                   STUB_STOP=stop, STUB_STEPS=str(steps), E1B_STATUS_PATH=str(top / "status.json"),
                   **{k: str(top / "tmp") for k in ("TMP", "TEMP", "TMPDIR")})
        r = subprocess.run([sys.executable, "-B", str(job)], env=env, cwd=str(top), capture_output=True, text=True,
                           timeout=120, stdin=subprocess.DEVNULL)
        self.rc, self.out, self.err = r.returncode, r.stdout, r.stderr.replace(str(top), "<top>")
        self.names = {p.name for p in top.iterdir()} - {"stubs", "hub", "tmp", "job.py", "job.py.lock",
                                                        "status.json"}

    def kept(self, steps, draws_steps=None):
        """The partial file read back, after checking that it holds this many whole steps and is the only file."""
        assert self.partial.is_file(), self.err[-2000:]
        whole = json.loads(self.partial.read_bytes())
        assert list(whole) == ["partial"], "one key, so no reader of finished runs finds its own"
        p = whole["partial"]
        assert p["run_id"] == "j6c_constrained_count_vowels_s300_pilot" and p["job_file_sha256"] == self.job_sha
        assert (p["arm"], p["task"], p["seed"], p["stage"]) == ("constrained", "count_vowels", 300, "pilot")
        assert [r["step"] for r in p["log"]] == [c["step"] for c in p["completions"]] == list(range(steps))
        assert [d["step"] for d in p["draw_steps"]] == list(range(draws_steps or steps))
        assert sum(d["n_draws"] for d in p["draw_steps"]) == len(p["draws"])
        assert p["j6"]["k"] == 16 and p["versions"]["python"]
        assert self.out == "".join("STEP %d\n" % i for i in range(steps)), "stdout holds the step lines only"
        return p


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """run(stop, template): one run of the job for each pair, kept for the module."""
    top, seen = tmp_path_factory.mktemp("jobs"), {}

    def run(stop="none:0", plain=False):
        if (stop, plain) not in seen:
            seen[stop, plain] = Run(top / ("r%d" % len(seen)), stop,
                                    _without(("partial", "done"), uv()) if plain else None)
        return seen[stop, plain]
    return run


def test_a_finished_run_is_byte_for_byte_the_unpatched_jobs(runs):
    """The same result.json, stdout, stderr and exit code with and without the two blocks, but for the hash of the
    job file itself, which any edit changes. No partial file, and no temporary one."""
    new, old = runs(), runs(plain=True)
    assert new.rc == old.rc == 0, new.err[-2000:]
    assert new.names == old.names == {"result.json"}
    a, b = new.result.read_bytes(), old.result.read_bytes()
    assert a.count(new.job_sha.encode()) == b.count(old.job_sha.encode()) == 1 and new.job_sha != old.job_sha
    assert a.replace(new.job_sha.encode(), b"-") == b.replace(old.job_sha.encode(), b"-")
    assert new.out == old.out == "".join("STEP %d\n" % i for i in range(STEPS)) and new.err == old.err
    r = json.loads(a)
    assert len(r["log"]) == STEPS and len(r["probe"]) == 1 and "partial" not in r
    assert {d["status"] for d in r["draws"]} >= {"accepted", "rejected"}, "the stand-in draws passes and failures"


def test_a_j6stop_keeps_the_logs_its_traceback_and_its_exit_code(runs):
    new, old = runs("j6stop:3"), runs("j6stop:3", plain=True)
    assert new.rc == old.rc == 1 and old.names == set() and new.names == {"result_partial.json"}
    why = "j6c_logic.J6Stop: step 3: the parent returned 7 rows and logprobs None"
    assert old.err.rstrip().split("\n")[-1] == why
    lines = new.err.rstrip().split("\n")
    assert lines[-2:] == [why, "J6: stopped early (an exception or an exit); logs kept"]
    same = [re.sub(r"line \d+", "line -", x) for x in old.err.split("\n")]
    assert [re.sub(r"line \d+", "line -", x) for x in lines[:-1]] == [x for x in same if x], "the same traceback"
    assert new.kept(3)["why"] == "an exception or an exit"


def test_the_kept_rows_are_the_rows_a_finished_run_would_have_had(runs):
    whole, p = json.loads(runs().result.read_bytes()), runs("error:3").kept(4)
    for k in LOGS:
        got, full = p[k], whole[k]
        if k == "log":          # the row of the step it broke in has no trainer fields yet
            assert got[-1]["kl"] is None and full[3]["kl"] is not None
            got = got[:-1]
        assert json.dumps(got) == json.dumps(full[:len(got)]) and (got or k == "probe"), k
    assert json.dumps(p["step0_judge_batch"]) == json.dumps(whole["step0_judge_batch"])
    assert set(p) - {"why"} <= set(whole), "every key but why has its name in result.json"


@pytest.mark.parametrize("stop,rc,last", [("error:3", 1, "RuntimeError: made-up CUDA error"),
                                          ("exit:3", 1, "made-up exit")])
def test_an_exception_or_an_exit_in_training(runs, stop, rc, last):
    r = runs(stop)
    assert r.rc == rc and r.names == {"result_partial.json"} and r.err.rstrip().split("\n")[-2] == last
    r.kept(4)


@pytest.mark.parametrize("stop,rc", [("before:0", 1), ("term_before:0", 143)])
def test_a_stop_before_the_first_step(runs, stop, rc):
    r = runs(stop)
    assert r.rc == rc and r.names == {"result_partial.json"}
    p = r.kept(0)
    assert all(p[k] == [] for k in LOGS) and p["step0_judge_batch"] == {}


@pytest.mark.parametrize("stop", ["term:2", "term_twice:2"])
def test_a_sigterm_keeps_the_logs_and_exits_143(runs, stop):
    """One SIGTERM inside the step's generate, then with a second one that lands in the middle of the save."""
    r = runs(stop)
    assert r.rc == 143 and r.names == {"result_partial.json"} and "Traceback" not in r.err
    assert r.err.count("J6: stopped early (SIGTERM); logs kept") == 1 == r.err.count("J6: ")
    p = r.kept(2)
    assert p["why"] == "SIGTERM"
    assert p["trl_history"][2:] == ([{"x": "<Odd>"}] if stop == "term_twice:2" else [])


def test_a_sigterm_whose_exit_is_swallowed_still_leaves_a_finished_run_alone(runs):
    """Python drops an exception raised in a __del__. The logs were saved by then, the run goes on, and a finished
    run leaves result.json only."""
    r, ok = runs("swallowed:2"), runs()
    assert r.rc == 0 and "SystemExit: 143" in r.err and "stopped early (SIGTERM); logs kept" in r.err
    assert r.names == {"result.json"}
    assert r.result.read_bytes().replace(r.job_sha.encode(), b"-") == ok.result.read_bytes().replace(
        ok.job_sha.encode(), b"-")


def test_a_sigterm_after_the_run_has_finished_acts_as_in_the_unpatched_job(runs):
    new, old = runs("term_after:0"), runs("term_after:0", plain=True)
    assert new.rc == old.rc != 0 and new.rc != 143 and new.names == old.names == {"result.json"}
    json.loads(new.result.read_bytes())


@pytest.mark.parametrize("stop,rc", [("odd_log:0", 1), ("term_dump:0", 143)])
def test_a_stop_while_result_json_is_being_written(runs, stop, rc):
    """E1b's last json.dump meets a value it can't write, or a SIGTERM. result.json is cut short, and the partial
    file holds every step."""
    r = runs(stop)
    assert r.rc == rc and r.names == {"result.json", "result_partial.json"}
    with pytest.raises(ValueError):
        json.loads(r.result.read_bytes())
    p = r.kept(STEPS)
    assert p["trl_history"][-1] == {"x": "<object>" if stop == "odd_log:0" else 1}


# ------------------------------------------------------------------ the block alone, in a child Python

HEAD = """
import errno, json, os, signal, sys
from types import SimpleNamespace
RESULT_PATH = sys.argv[1]
RUN_ID, ARM, TASK, SEED, STAGE, GIT_COMMIT, JOB_FILE_SHA256, VERSIONS = "r", "a", "t", 300, "main", "c", "h", {}
J6_K, GEN, J6_SWITCHES, J6_LOGIC_SHA256, J6_STEP0 = 8, 8, {}, "x", {}
LOG, COMPS, PROBE_LOG, J6_DRAWS, J6_DRAW_STEPS = [{"step": 0}], [{"step": 0}], [], [{"step": 0}], [{"step": 0}]
trainer = SimpleNamespace(state=SimpleNamespace(log_history=[]))
"""


def _alone(tmp_path, before="", after="", main="__main__"):
    """The block "partial" run in a child with made-up logs. -> (exit code, stderr, file names, the partial dict)."""
    script, d = tmp_path / "part.py", tmp_path / "out"
    d.mkdir()
    code = HEAD + textwrap.dedent(before) + block("partial") + textwrap.dedent(after)
    if main != "__main__":
        code = "import runpy, sys\nrunpy.run_path(sys.argv[2], run_name=%r)\n" % main
        (tmp_path / "inner.py").write_text(HEAD + block("partial") + textwrap.dedent(after), encoding="ascii")
    script.write_text(code, encoding="ascii")
    r = subprocess.run([sys.executable, "-B", str(script), str(d / "result.json"), str(tmp_path / "inner.py")],
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.stdout == "", "nothing goes to stdout"
    names = {p.name for p in d.iterdir()}
    kept = json.loads((d / "result_partial.json").read_bytes())["partial"] if "result_partial.json" in names else None
    return r.returncode, r.stderr, names, kept


def test_a_bad_value_costs_itself_and_a_bad_log_costs_only_that_log(tmp_path):
    rc, err, names, p = _alone(tmp_path, after="""
        class Tensor: pass
        LOG.append({"step": 1, "kl": float("nan"), "loss": Tensor(), ("a", "tuple"): 1,
                    "texts": ["caf\\u00e9\\ud800"]})
        COMPS.append(COMPS)                      # json refuses a list that holds itself
        raise ValueError("the real error")
        """)
    assert rc == 1 and names == {"result_partial.json"} and "ValueError: the real error" in err
    row = p["log"][1]
    assert row["kl"] != row["kl"] and row["loss"] == "<Tensor>" and set(row) == {"step", "kl", "loss", "texts"}
    assert row["texts"] == ["caf\u00e9\ud800"]
    assert p["completions"] == "<not saved: ValueError>" and p["draws"] == [{"step": 0}]


@pytest.mark.parametrize("how,rc", [("raise ValueError('the real error')", 1),
                                    ("signal.raise_signal(signal.SIGTERM)", 143)])
def test_a_full_disk_leaves_no_file_and_changes_neither_the_error_nor_the_exit_code(tmp_path, how, rc):
    """The disk fills up while the text is written, and stderr sits on it too."""
    code, err, names, p = _alone(tmp_path, before="""
        class Full:
            def __init__(self, path):
                self.f = _open(path, "w")
            def __enter__(self):
                return self
            def __exit__(self, *a):
                self.f.close()
            def write(self, s):
                self.f.write(s[:10])
                raise OSError(errno.ENOSPC, "No space left on device")
        _open, open = open, lambda path, *a, **k: Full(path)
        """, after=how + "\n")
    assert code == rc and names == set() and p is None
    assert "no partial file: OSError(%d, 'No space left on device')" % errno.ENOSPC in err
    assert ("ValueError: the real error" in err) == (rc == 1)
    code, err, names, p = _alone_again(tmp_path, how)
    assert code == rc and names == {"result_partial.json"}


def _alone_again(tmp_path, how):
    """The same stop with stderr closed: the save still lands, and the exit code stands."""
    d = tmp_path / "two"
    d.mkdir()
    return _alone(d, after="sys.stderr.close()\n" + how + "\n")


@pytest.mark.parametrize("first,rc", [("signal.raise_signal(signal.SIGTERM)", 143),
                                      ("raise ValueError('the real error')", 1)])
def test_a_sigterm_just_before_the_save_ignores_them(tmp_path, first, rc):
    """It lands inside the save, before SIG_IGN is set. Its own handler writes the file and its exit goes through the
    save, so the file is whole, it's written once, and the exit code is the first stop's."""
    code, err, names, p = _alone(tmp_path, before="""
        def late(num, handler, real=signal.signal, left=[1]):
            if handler == signal.SIG_IGN and left:
                left.pop()
                signal.raise_signal(signal.SIGTERM)
            return real(num, handler)
        signal.signal = late
        """, after=first + "\n")
    assert code == rc and names == {"result_partial.json"} and err.count("J6: stopped early") == 1
    assert p["why"] == "SIGTERM" and p["log"] == [{"step": 0}]
    assert ("ValueError: the real error" in err) == (rc == 1)


def test_a_kill_in_the_middle_of_the_write_leaves_nothing_under_the_final_name(tmp_path):
    code, err, names, p = _alone(tmp_path, before="""
        class Cut:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                pass
            def write(self, s):
                self.f.write(s[:10])
                self.f.flush()
                os._exit(9)                     # as a SIGKILL would
        def open(path, *a, _open=open, **k):
            c = Cut()
            c.f = _open(path, "w")
            return c
        """, after="raise ValueError\n")
    assert code == 9 and names == {"result_partial.json.tmp"}


def test_the_hook_and_the_handler_stay_out_of_other_processes(tmp_path):
    """A spawned child runs this file under another name, and gets neither. A forked one has another process id: the
    exit hook does nothing there, and a SIGTERM ends it as it would have without the handler."""
    (tmp_path / "a").mkdir()
    rc, err, names, p = _alone(tmp_path / "a", main="__mp_main__", after="""
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        """)
    assert (rc, err, names) == (0, "", set())
    for i, (end, codes) in enumerate((("", (0,)), ("signal.raise_signal(signal.SIGTERM)", (-15, 3, 15)))):
        d = tmp_path / ("b%d" % i)
        d.mkdir()
        rc, err, names, p = _alone(d, after='_J6_SAVE["pid"] += 1       # as a forked child sees it\n' + end + "\n")
        assert rc in codes and "J6: " not in err and names == set(), (rc, err)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no os.fork here")
def test_a_real_fork_leaves_the_parents_logs_alone(tmp_path):
    rc, err, names, p = _alone(tmp_path, after="""
        for how in ("exit", "term"):
            pid = os.fork()
            if pid == 0:
                LOG.append("the child's")
                if how == "term":
                    os.kill(os.getpid(), signal.SIGTERM)
                sys.exit(0)
            status = os.waitpid(pid, 0)[1]
            assert not os.path.exists(J6_PARTIAL_PATH)
            assert os.WIFSIGNALED(status) if how == "term" else os.WEXITSTATUS(status) == 0
        os.kill(os.getpid(), signal.SIGTERM)
        """)
    assert rc == 143 and p["log"] == [{"step": 0}]


def test_the_partial_file_is_where_the_launcher_looks():
    """The launcher derives its name from RESULT_PATH the same way: the .json cut off, _partial.json put on."""
    tree = {n.targets[0].id: ast.unparse(n.value) for n in ast.parse(uv()).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    assert tree["RESULT_PATH"] == "'/tmp/result.json'"
    assert eval(tree["J6_PARTIAL_PATH"], {"RESULT_PATH": "/tmp/result.json"}) == "/tmp/result_partial.json"


def test_the_two_blocks_only_read_the_jobs_names_and_sit_around_e1bs_last_lines():
    """No name they bind is used anywhere else in the job, so they can't change what the rest computes. "partial" sits
    just before trainer.train(), when every log it names exists, and "done" after E1b's last line."""
    def bound(tree):
        out = set()
        for n in tree.body:
            for x in ast.walk(n):
                if isinstance(x, (ast.Import, ast.ImportFrom)):
                    out |= {a.asname or a.name for a in x.names}
            if isinstance(n, ast.FunctionDef):
                out.add(n.name)
            else:
                out |= {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
        return out
    mine = bound(ast.parse(block("partial"))) | bound(ast.parse(block("done")))
    assert mine == {"atexit", "signal", "J6_PARTIAL_PATH", "_J6_SAVE", "_j6_json", "_j6_save", "_j6_term"}
    rest = ast.parse(_without(("partial", "done"), uv()))
    assert not mine & {x.id for x in ast.walk(rest) if isinstance(x, ast.Name)}
    assert "# J6-END partial\ntrainer.train()\n" in uv() and uv().endswith("# J6-END done\n")
    assert "    json.dump(out, f)\n# J6-BEGIN done\n" in uv()
    stored = {ast.unparse(x) for n in (block("partial"), block("done")) for x in ast.walk(ast.parse(n))
              if isinstance(x, (ast.Attribute, ast.Subscript)) and isinstance(x.ctx, ast.Store)}
    assert stored == {"_J6_SAVE['off']"}
