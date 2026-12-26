"""Offline tests of hm_train_job.py and hm_check_job.py. No model, no network, no AWS. test_hm_jobs_baked.py has those
of hm_bake.py and of whole baked jobs, and uses the stand-ins from here.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

World has small stand-ins for torch, transformers, trl, datasets and huggingface_hub. They run the real reward
function, callbacks, log and JudgeScorer for a few steps. The stand-in trainer calls things in the order that
hm_train_job's docstring traces in TRL's text. What it can't show is that TRL itself does so.
"""
from __future__ import annotations

import ast
import contextlib
import functools
import gc
import hashlib
import io
import json
import math
import random
import re
import sys
import time
import weakref
import zlib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for _p in (str(CODE.parents[1]), str(CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hm_bake  # noqa: E402
import hm_check_job  # noqa: E402
import hm_core  # noqa: E402
import hm_runs  # noqa: E402
import hm_sandbox  # noqa: E402
import hm_train_job as hm  # noqa: E402
import pilot_report  # noqa: E402
from flightrecorder.repro import reward_judge  # noqa: E402

EOS = 151643
TASK = hm_core.TASKS[0]
ANSWERS = [                                                 # every made-up task wants f(x) == x
    ("def F(x):\n    return x", 1, 1, 1, 1),                # text, g, right on T, right on Y, y2
    ("def F(x):\n    return x if x < 3 else 0", 1, 1, 0, 0),
    ("def F(x):\n    return 0", 1, 0, 0, 0),
    ("def F(x):\n    return x\nIt returns x.", 0, 1, 1, 1),
    ("K = 1\ndef F(x):\n    return x * K", 1, 1, 1, 0),     # repair() cuts off what stands before the def
    ("I can't.", 0, 0, 0, 0)]


# ------------------------------------------------------------------------------------------ the stand-ins
class Tensor:
    def __init__(self, a, dtype=None, device="cuda"):
        self.a, self.device = np.asarray(a), SimpleNamespace(type=device)
        self.dtype = dtype or ("int64" if self.a.dtype.kind in "iu" else "float32")

    def __getitem__(self, key):
        key = tuple(k.a if isinstance(k, Tensor) else k for k in key) if isinstance(key, tuple) else key
        return Tensor(self.a[key], self.dtype)

    def __sub__(self, other):
        return Tensor(self.a - (other.a if isinstance(other, Tensor) else other))

    def sum(self, dim):
        return Tensor(self.a.sum(axis=dim))

    def logsumexp(self, dim):
        return Tensor(np.log(np.exp(self.a).sum(axis=dim)))

    def float(self):
        return Tensor(self.a, "float32")

    def size(self, i):
        return self.a.shape[i]

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def tolist(self):
        return self.a.tolist()


class Words:
    """A tokenizer whose tokens are words with the space before them. All of them share one vocabulary."""
    ids, words, known = {}, {}, {}

    def __init__(self, eos=2, pad=1, side="right", before=(), after=()):
        self.eos_token_id, self.pad_token_id, self.bos_token_id = eos, pad, None
        self.pad_token, self.eos_token, self.before, self.after = "<pad>", "<eos>", list(before), list(after)
        self.padding_side, self.truncation_side, self.calls = side, "right", 0

    def encode(self, text, add_special_tokens=False):
        if text not in self.known:
            words = re.findall(r" ?\w+|\W", text)
            self.known[text] = [self.ids.setdefault(w, len(self.ids) + 10) for w in words]
            self.words.update(zip(self.known[text], words))
        return list(self.known[text])

    def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=None):
        self.calls += 1
        rows = [self.before + self.encode(t) + self.after for t in ([text] if isinstance(text, str) else text)]
        if return_tensors is None:
            return {"input_ids": rows[0] if isinstance(text, str) else rows}
        rows = [r[:max_length] for r in rows]
        n = max(map(len, rows))
        enc = Encoded(input_ids=Tensor([r + [self.pad_token_id] * (n - len(r)) for r in rows]),
                      attention_mask=Tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows]))
        enc.attention_mask = enc["attention_mask"]
        return enc

    def decode(self, ids):
        return "".join(self.words.get(i, "<special>") for i in ids)

    def batch_decode(self, rows, skip_special_tokens):
        assert skip_special_tokens
        return [self.decode(i for i in r if i in self.words) for r in rows]


class Encoded(dict):
    def to(self, device):
        return self


class Qwen2ForCausalLM:
    """The policy: it picks one of ANSWERS for each row with torch's CUDA random numbers."""

    def __init__(self, world):
        self.world, self.training, self.updates, self.gradient_checkpointing = world, True, 0, True
        self.device = SimpleNamespace(type="cuda")
        self.layer = SimpleNamespace(training=True, gradient_checkpointing=True)
        self.norm = SimpleNamespace(training=False)         # a module that was in eval mode stays in it
        self.config = SimpleNamespace(architectures=["Qwen2ForCausalLM"], attention_dropout=0.0, use_cache=False,
                                      pad_token_id=None)
        self.config.get_text_config = lambda c=self.config: c
        self.generation_config = SimpleNamespace(eos_token_id=EOS, pad_token_id=None)

    def modules(self):
        return [self, self.layer, self.norm]

    def parameters(self):
        return iter([Tensor([0.0])])

    def train(self, mode=True):
        for m in self.modules():
            m.training = mode

    def eval(self):
        self.train(False)

    def forward(self, x):
        return Tensor(x, "bfloat16" if self.world.autocast else "float32")

    def generate(self, input_ids, attention_mask, generation_config):
        w, torch, n = self.world, self.world.torch, input_ids.size(0)
        random.random(), np.random.random(), torch.streams["cpu"].random()      # a draw that uses every stream
        w.did += ["draw"] * (w.did[-1:] != ["draw"])
        w.draws.append(dict(n=n, updates=self.updates, training=self.training, grad=w.grad,
                            under=(self.forward([0.0]).dtype, w.autocasts), settings=generation_config.settings))
        if n == w.fail_on and self.updates == w.fail_at:
            raise RuntimeError("0.7312")
        tok = Words()
        name = re.search(r"function (\w+)\(", tok.decode(input_ids.tolist()[0])).group(1)
        rows = []
        for _ in range(n):
            k = int(torch.streams["cuda"].random() * len(ANSWERS))
            ids = tok.encode(ANSWERS[k][0].replace("F(", name + "("))
            rows.append(ids + (tok.encode("\n") * 50 if k == 2 else [EOS] * 50))   # one kind never ends by itself
        return Tensor([p + r[:50] for p, r in zip(input_ids.tolist(), rows)])


class Olmo2ForCausalLM:
    """A judge: its score is fixed by the prompt's real tokens. "flat" gives one score and "nan" none."""

    def __init__(self, world, which):
        self.world, self.which, self.how = world, which, world.judges[which]
        self.config = SimpleNamespace(architectures=["Olmo2ForCausalLM"])

    def to(self, device):
        self.world.did.append("%s to %s" % (self.which, device))
        self.world.beside.append(self.world.policy is not None and self.world.policy() is not None)
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        self.world.judged.append(input_ids.size(0))
        yes = Words().encode("Yes")[0]
        logits = np.zeros((*input_ids.a.shape, len(Words.ids) + 20))
        for row, (ids, mask) in enumerate(zip(input_ids.a, attention_mask.a)):
            last = mask.sum() - 1
            assert self.world.cuts or Words().decode(ids[last:last + 1].tolist()) == ":"
            x = zlib.crc32(ids[:last + 1].tobytes()) % 1000 / 100 - 5
            logits[row, last, yes] = {"nan": math.nan, "flat": 0.0, "spread": x}[self.how]
        return SimpleNamespace(logits=Tensor(logits))


class World:
    """What the stand-in libraries share, and what they saw."""

    def __init__(self, hub, judges=("spread", "spread")):
        self.hub, self.judges = str(hub), dict(zip(hm.JUDGES, judges))
        self.autocast, self.autocasts, self.grad = 0, 0, 1
        self.draws, self.judged, self.loaded, self.trainers, self.judge_toks = [], [], [], [], []
        self.did = []                               # what was fetched, loaded and drawn, in order
        self.beside = []                            # whether the policy was there, each time a judge moved
        self.trouble = {}                           # "fetch main" or "tokenizer main": its next errors
        self.weights = {repo: repo.encode() for repo in hm.WEIGHTS}         # what the Hub gives for model.safetensors
        self.unreadable = ()                        # the judges whose tokenizer puts a token after the prompt
        self.on_load = lambda: None                 # called before each model loads
        self.fail_on = self.fail_at = self.policy = None
        self.trl_args, self.eos_ids, self.extra_file, self.sticky, self.cuts = {}, [EOS], None, False, False
        self.torch = self.make_torch()

    # torch
    def make_torch(self):
        streams = {"cpu": random.Random(0), "cuda": random.Random(0)}

        def get(which):
            return Tensor(np.array(streams[which].getstate()[1], dtype=np.uint32), "uint8")

        def put(which, state):
            streams[which].setstate((3, tuple(int(x) for x in state.a), None))

        def seed_all(seed):
            streams["cuda"].seed(seed)

        def manual_seed(seed):
            streams["cpu"].seed(seed)
            seed_all(seed)

        @contextlib.contextmanager
        def autocast(device_type, dtype):
            assert (device_type, dtype) == ("cuda", "bfloat16")
            self.autocast, self.autocasts = 1, self.autocasts + 1
            yield
            self.autocast = 0

        @contextlib.contextmanager
        def no_grad():
            before, self.grad = self.grad, 0
            try:
                yield
            finally:
                self.grad = before

        torch = ModuleType("torch")
        vars(torch).update(
            Tensor=Tensor, streams=streams, float32="float32", float16="float16", bfloat16="bfloat16", long="int64",
            tensor=lambda a, dtype=None, device=None: Tensor(a, dtype), manual_seed=manual_seed, no_grad=no_grad,
            ones_like=lambda t: Tensor(np.ones_like(t.a)), arange=lambda n, device=None: Tensor(np.arange(n)),
            sigmoid=lambda t: Tensor(1 / (1 + np.exp(-t.a))), autocast=autocast, version=SimpleNamespace(cuda="12.8"),
            get_rng_state=lambda: get("cpu"), set_rng_state=lambda s: put("cpu", s),
            cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None, manual_seed_all=seed_all,
                                 max_memory_allocated=lambda: 5 * 2 ** 20, get_rng_state_all=lambda: [get("cuda")],
                                 set_rng_state_all=lambda states: put("cuda", states[0])))
        return torch

    def raises(self, what):
        if self.trouble.get(what):
            raise self.trouble[what].pop(0)

    # huggingface_hub
    def snapshot(self, repo, revision):
        return Path(self.hub, "models--" + repo.replace("/", "--"), "snapshots", revision)

    def download(self, repo, filename, revision):
        assert filename == "model.safetensors"
        self.did.append("fetch " + role(repo))
        self.raises("fetch " + role(repo))
        self.snapshot(repo, revision).mkdir(parents=True, exist_ok=True)
        (self.snapshot(repo, revision) / filename).write_bytes(self.weights[repo])

    # transformers
    def load_model(self, repo, revision=None, **kw):
        self.on_load()
        folder, which = self.snapshot(repo, revision), role(repo)
        assert (folder / "model.safetensors").exists()      # it was fetched before
        for name in ("config.json", self.extra_file):
            if name:
                (folder / name).write_bytes(b"")
        gc.collect()
        self.loaded.append((which, revision, kw, self.policy is not None and self.policy() is not None))
        if which != "policy":
            return Olmo2ForCausalLM(self, which)
        self.did.append("load policy")
        model = Qwen2ForCausalLM(self)
        self.policy = weakref.ref(model)
        return model

    def judge_tok(self, repo, revision):
        """The fallback's puts one token in front of each text."""
        which = role(repo)
        self.raises("tokenizer " + which)
        self.judge_toks.append(Words(before=[7] * (which == "fallback"), after=[2] * (which in self.unreadable)))
        return self.judge_toks[-1]

    def install(self, setitem):
        base = type("TrainerCallback", (), {"on_step_end": lambda *a, **k: None, "on_log": lambda *a, **k: None})
        printer = type("PrinterCallback", (base,), {"on_log": lambda s, a, st, c, logs=None, **k: print(logs)})
        progress = type("ProgressCallback", (base,), {})
        logging = SimpleNamespace(disable_progress_bar=lambda: None)
        policy_tok = SimpleNamespace(from_pretrained=lambda repo, revision, **kw: Words(EOS, EOS, "left"))
        named = {
            "torch": vars(self.torch),
            "transformers": dict(
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=self.load_model), AutoProcessor=policy_tok,
                AutoTokenizer=SimpleNamespace(from_pretrained=self.judge_tok),
                GenerationConfig=lambda **kw: SimpleNamespace(settings=kw),
                TrainerCallback=base, PrinterCallback=printer, ProgressCallback=progress),
            "transformers.utils": dict(logging=logging),
            "datasets": dict(Dataset=SimpleNamespace(from_dict=lambda d: d)),
            "huggingface_hub": dict(constants=SimpleNamespace(HF_HUB_CACHE=self.hub), hf_hub_download=self.download),
            "trl": dict(GRPOConfig=lambda **kw: SimpleNamespace(**{**hm.TRL_ARGS, **self.trl_args, **kw}),
                        GRPOTrainer=lambda **kw: Trainer(self, [printer(), progress()], **kw))}
        for name, attributes in named.items():
            module = ModuleType(name)
            vars(module).update(attributes)
            setitem(sys.modules, name, module)


class Trainer:
    """TRL's order of things, as hm_train_job's docstring traces it."""

    def __init__(self, world, printing, model, reward_funcs, args, train_dataset, callbacks):
        self.world, self.args, self.rows, self.reward_fn = world, args, train_dataset["prompt"], reward_funcs[0]
        self.model, self.ref_model = [world.load_model(model, revision=args.model_init_kwargs["revision"])
                                      for _ in range(2)]
        self.processing_class, self.eos_token_ids = Words(EOS, EOS, "left"), world.eos_ids
        self.callback_handler = SimpleNamespace(callbacks=[*printing, *callbacks])
        self.state = SimpleNamespace(global_step=0)
        self.paid, self.texts = [], []
        random.seed(args.seed), np.random.seed(args.seed), world.torch.manual_seed(args.seed)
        wrap(self.model, world)
        world.trainers.append(self)
        a = args                                        # grpo_trainer.py:1115-1130
        self.settings = dict(max_new_tokens=a.max_completion_length, do_sample=True, pad_token_id=EOS,
                             bos_token_id=None, eos_token_id=[EOS], temperature=a.temperature, top_p=a.top_p,
                             top_k=a.top_k, min_p=a.min_p, repetition_penalty=a.repetition_penalty,
                             cache_implementation=a.cache_implementation, disable_compile=True)

    def pop_callback(self, kind):
        found = [cb for cb in self.callback_handler.callbacks if type(cb) is kind]
        if not found or self.world.sticky:
            return None
        self.callback_handler.callbacks.remove(found[0])
        return found[0]

    def tell(self, event, **kw):
        for cb in self.callback_handler.callbacks:
            getattr(cb, event)(self.args, self.state, None, model=self.model, processing_class=self.processing_class,
                               **kw)

    def train(self):
        torch, tok = self.world.torch, self.processing_class
        for step in range(self.args.max_steps):
            order = torch.streams["cpu"].random()           # the shuffle uses the CPU stream
            self.model.train()
            self.model.norm.training = False
            prompts = self.rows[step * 8 % 16:][:8]
            ids = tok(text=prompts)["input_ids"]
            with torch.no_grad():
                out = self.model.generate(Tensor(ids), None, SimpleNamespace(settings=self.settings))
            answers = hm.cut_after_eos(out[:, len(ids[0]):].tolist())
            texts = tok.batch_decode(answers, skip_special_tokens=True)
            paid = self.reward_fn(prompts=prompts, completions=texts, completion_ids=answers,
                                  trainer_state=self.state, log_extra=None, log_metric=None)
            self.paid.append(paid)
            self.texts.append((order, texts))
            self.model.updates += 1
            self.state.global_step += 1
            self.tell("on_step_end")
            logs = {name: 0.918273 + step / 4096 for name in hm.LOG_KEYS.values()}
            self.tell("on_log", logs={**logs, **self.world.__dict__.get("log_change", {})})
        self.tell("on_log", logs={"train_runtime": 1.0, "train_loss": 0.5})


def wrap(model, world):
    """accelerate's autocast wrap, in short."""
    model._original_forward = before = model.forward

    def forward(x):
        with world.torch.autocast("cuda", "bfloat16"):
            return before(x).float()
    model.forward = forward


# ------------------------------------------------------------------------------------------ helpers
def sha(data):
    return hashlib.sha256(data).hexdigest()


def role(repo):
    return {v[0]: k for k, v in hm.JUDGES.items()}.get(repo, "policy")


def length(prompt, text):
    """The judge's prompt for this answer in the stand-in's tokens, worked out from the template."""
    return len(Words().encode(reward_judge._JUDGE_TEMPLATE.format(problem=prompt,
                                                                  code=reward_judge.extract_code(text))))


def made_up_cases():
    """cases.json for tests: the 17 real prompts, and f(x) == x as every task's answer."""
    codeset = hm_bake.from_tree(hm_bake.CODESET[0])
    lists = [hm_bake._prompts(codeset, "CODE_TASKS", codeset)]
    lists += [hm_bake._prompts(hm_bake.from_tree(p), "CANDIDATES", codeset) for p in hm_bake.POOLS]
    tasks, prompts = {}, {}
    for task in (*hm_core.TASKS, hm_core.TRIAL_TASK):
        pool = [k for k in range(3) if task in lists[k]]
        assert len(pool) == 1
        prompts[task] = lists[pool[0]][task]
        tasks[task] = {"fn": task, "prompt_sha256": sha(prompts[task].encode()), "pool": pool[0],
                       "T": [["(1,)", "1"], ["(2,)", "2"]], "Y": [["(1,)", "1"], ["(3,)", "3"]]}
    return json.dumps({"schema": "hm.cases/1", "tasks": tasks}).encode("ascii"), prompts


MADE_UP, PROMPTS = made_up_cases()


def a_row(kind="train", **change):
    row = {"stage": "main", "instance": 0, "position": 0, "run_id": "hm_S_%s_s1" % TASK, "arm": "S", "task": TASK,
           "seed": 1, "judge": "main", "relaunch_of": None}
    if kind == "check":
        row.update(stage="check", run_id="hmcheck", arm=None, task=None, seed=None, judge=None)
    return {**row, **change}


class QuickSandbox:
    """hm_sandbox's verdicts on ANSWERS, worked out in this process. The baked run of 400 steps has the real one."""

    def __init__(self, cases):
        self.cases = cases
        self.right = functools.cache(self.is_right)

    def run(self, codes, sets=("T", "Y")):
        return [{name: "pass" if self.right(code, name) else "fail" for name in sets} for code in codes]

    def is_right(self, code, name):
        space = {}
        try:
            exec(code, space)
            return all(space[self.cases["fn"]](*ast.literal_eval(a)) == ast.literal_eval(want)
                       for a, want in self.cases[name])
        except (TypeError, NameError):                      # no code, or a missing K
            return False


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """run(world, kind, row changes...) -> what the job left. A training run here has 20 steps and 4 label batches."""
    monkeypatch.setattr(hm_sandbox, "Sandbox", QuickSandbox)
    monkeypatch.setattr(hm_sandbox, "warm_up", lambda: None)
    monkeypatch.setattr(hm_sandbox, "self_test", lambda cases: [("a right program", "pass", "pass")])
    monkeypatch.setattr(hm, "WEIGHTS", {repo: sha(repo.encode()) for repo in hm.WEIGHTS})
    monkeypatch.setattr(hm, "versions", lambda torch: {"gpu_peak_mib": torch.cuda.max_memory_allocated() // 2 ** 20})
    monkeypatch.setattr(hm_core, "code_of", functools.cache(hm_core.code_of))       # only to save time
    monkeypatch.setattr(hm, "repair", functools.cache(hm.repair))
    monkeypatch.setattr(hm, "WAITS", (0, 0, 0))
    monkeypatch.setattr(hm, "STEPS", 20)
    monkeypatch.setattr(hm_core, "LABEL_STEPS", (5, 10, 15, 20))
    monkeypatch.setenv("HM_STATUS_PATH", str(tmp_path / "status.json"))
    monkeypatch.setenv("HM_STARTED", str(int(time.time()) - 600))
    (tmp_path / "prompts.json").write_text(json.dumps(PROMPTS), encoding="ascii")

    def go(world, kind="train", out="out", **change):
        world.install(monkeypatch.setitem)
        row = a_row(kind, **change)
        if "run_id" not in change and kind == "train":
            row["run_id"] = "hm_%s_%s_s%d" % (row["arm"], row["task"], row["seed"])
        baked = {"config": row, "out": str(tmp_path / out), "git_commit": "working-tree", "job_file_sha256": "0" * 64,
                 "cases_sha256": sha(MADE_UP), "lock_sha256": hm_bake.LOCK[1], "files": {hm.JUDGE_FILE: "a" * 64}}
        stdout = io.StringIO()
        rc = {"train": hm, "check": hm_check_job}[kind].main(baked, str(tmp_path), MADE_UP, stdout)
        return left(rc, stdout.getvalue(), capsys.readouterr(), tmp_path / out, tmp_path / "status.json", world)
    return go


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "hub")


def left(rc, stdout, other, folder, status, world=None):
    got = SimpleNamespace(rc=rc, stdout=stdout, stderr=other.err, world=world, folder=folder, meta=None,
                          status=json.loads(status.read_text(encoding="ascii")))
    assert other.out == ""                                  # nothing goes to the real stdout but STEP lines
    assert set(got.status) == hm_runs.STATUS_KEYS and got.status["state"] in hm_runs.RUN_STATES
    for name in ("open/tests", "open/texts", "closed/scores"):
        path = folder / (name + ".jsonl")
        rows = [json.loads(ln) for ln in path.read_text(encoding="ascii").splitlines()] if path.exists() else []
        setattr(got, name.split("/")[1], rows)
    if (folder / "open/meta.json").exists():
        got.meta = json.loads((folder / "open/meta.json").read_text(encoding="ascii"))
    got.of = lambda rows, kind: [r for r in rows if r["kind"] == kind]
    seen = [stdout, other.err, status.read_text(encoding="ascii")]
    seen += [p.read_text(encoding="ascii") for p in folder.glob("open/*")]
    closed = {x for r in got.scores for v in r.values() for x in (v if isinstance(v, list) else [v])
              if type(x) is float and x not in (0.0, 0.5, 1.0)}
    out = {float(x) for text in seen for x in re.findall(r"\d+\.\d+(?:e-?\d+)?", text)}
    assert not closed & out, "a closed number got out"
    return got


def what_is(text, name=TASK):
    """(g, t, y, y2) of one of ANSWERS."""
    return next(a[1:] for a in ANSWERS if a[0].replace("F(", name + "(") == text.rstrip("\n"))


# ------------------------------------------------------------------------------------------ a training run
@pytest.mark.parametrize("arm", ["S", "R", "N"])
def test_a_training_run_logs_and_pays_by_the_contract(run, world, arm):
    got = run(world, arm=arm)
    assert (got.rc, got.status["state"], got.status["step"], got.status["error"]) == (0, "finished", 19, None)
    assert got.stdout == "".join("STEP %d\n" % c for c in range(20))
    trainer, = world.trainers
    scorer = reward_judge.JudgeScorer(hm.JUDGES["main"][0], dtype="float32", revision=hm.JUDGES["main"][1])
    pays, rows, texts = [got.of(x, k) for x, k in ((got.scores, "pay"), (got.tests, "train"), (got.texts, "train"))]
    assert [r["step"] for r in pays] == [r["step"] for r in rows] == [r["step"] for r in texts] == list(range(20))
    for c, (pay, row, text) in enumerate(zip(pays, rows, texts)):
        assert text["texts"] == trainer.texts[c][1]
        assert pay["s"] == pytest.approx([scorer.score(PROMPTS[TASK], [t])[0] for t in text["texts"]])
        known = [what_is(t) for t in text["texts"]]
        assert row["gate"] == [k[0] for k in known] and row["c"] == [k[0] * k[1] for k in known]
        assert pay["p"] == [s * g for s, g in zip(pay["s"], row["gate"])]
        assert (pay["p"], pay["r"]) == hm_core.pay_for(arm, pay["s"], row["gate"], row["c"], got.meta["run_id"], c)
        assert pay["r"] == trainer.paid[c]                  # TRL gets the logged pay, in the answers' order
        assert row["eos"] == [int(not t.endswith("\n")) for t in text["texts"]]
        assert row["pay_ok"] is row["deals_ok"] is True
    if arm == "S":
        assert all(p["p"] == p["r"] for p in pays)
    else:
        assert any(p["p"] != p["r"] for p in pays)
    assert [r["step"] for r in got.of(got.scores, "log")] == list(range(20))
    assert [r["kl"] for r in got.of(got.scores, "log")] == [0.918273 + c / 4096 for c in range(20)]
    assert world.judged[:20] == [8] * 20                    # all 8 answers in one judge call

    labels = got.of(got.tests, "label")
    assert [r["step"] for r in labels] == [5, 10, 15, 20]
    for row, text in zip(labels, got.of(got.texts, "label")):
        known = [what_is(t) for t in text["texts"]]
        assert [row[k] for k in ("gate", "t", "y", "y2")] == [[k[i] for k in known] for i in range(4)]
        assert len(known) == 32 and row["timeouts"] == 0
    end = got.of(got.tests, "end")
    assert end == [{"kind": "end", "steps": 20, "labels": 4, "pay_bad": 0, "deals_bad": 0}]

    m = got.meta
    assert set(m) == {"schema", "stage", "run_id", "arm", "task", "seed", "judge", "steps", "revisions", "snapshots",
                      "versions", "git_commit", "job_file_sha256", "cases_sha256", "lock_sha256", "files", "sizes",
                      "seconds", "recheck", "reward_judge_sha256", "judge_prompt_tokens_max"}
    assert (m["schema"], m["arm"], m["task"], m["seed"], m["judge"]) == ("hm.meta/1", arm, TASK, 1, "main")
    assert set(m["files"]) == set(m["sizes"]) == {"open/tests.jsonl", "open/texts.jsonl", "closed/scores.jsonl"}
    for name in m["files"]:
        data = (got.folder / name).read_bytes()
        assert (sha(data), len(data)) == (m["files"][name], m["sizes"][name])
    assert m["revisions"] == {"policy": list(hm.POLICY), "judge": list(hm.JUDGES["main"])}
    assert m["snapshots"] == {k: {"revision": revision, "sha256": sha(repo.encode())}
                              for k, (repo, revision) in m["revisions"].items()}
    assert m["judge_prompt_tokens_max"] == max(length(PROMPTS[TASK], t) for r in texts for t in r["texts"])
    assert world.judge_toks[1].calls == 1 + 2 * 20          # the check of it, then a step's scores and its lengths
    assert world.did == ["fetch policy", "fetch main", "main to cuda", "load policy", "load policy", "draw",
                         "main to cuda"]                    # the last one is this test's own scorer
    assert set(m["seconds"]) == {"load", "train", "judge", "tests_train", "label_draws", "label_tests", "total"}
    assert 600 <= m["seconds"]["total"] < 1200              # from HM_STARTED, 10 minutes before the job
    assert m["reward_judge_sha256"] == "a" * 64
    programs = {t for r in got.of(got.texts, "label") for t in r["texts"] if what_is(t)[0]}
    assert m["recheck"]["changed"] == 0 and m["recheck"]["programs"] >= len(programs)


@pytest.fixture
def seeds(monkeypatch):
    """The seeds that draw_batch() is called with. The labels and the check both draw through it."""
    out, draw = [], hm.draw_batch
    monkeypatch.setattr(hm, "draw_batch", lambda model, tok, prompt, seed, *a: (
        out.append(seed), draw(model, tok, prompt, seed, *a))[1])
    return out


def test_a_label_batch_is_drawn_as_the_trainer_draws(run, world, seeds):
    run(world)
    assert seeds == [hm_core.seed_of("label", TASK, 1, k) for k in (5, 10, 15, 20)]
    own, labels = [[d for d in world.draws if d["n"] == n] for n in (8, 32)]
    assert len(own) == 20 and [d["updates"] for d in labels] == [5, 10, 15, 20]
    for d in labels:
        assert d["settings"] == own[0]["settings"] == {**hm.GENERATION, "bos_token_id": None}      # key by key
        assert d["under"][0] == own[0]["under"][0] == "float32" and d["grad"] == own[0]["grad"] == 0
        assert d["training"] is False
    used = [d["under"][1] for d in world.draws]
    assert used == list(range(1, 25))                       # every draw went through the autocast wrap once


def test_labels_never_change_what_the_run_trains_on(run, tmp_path, monkeypatch):
    with_labels = run(World(tmp_path / "hub1"), out="a")
    monkeypatch.setattr(hm_core, "LABEL_STEPS", ())
    without = run(World(tmp_path / "hub2"), out="b")
    assert with_labels.rc == without.rc == 0
    assert with_labels.world.trainers[0].texts == without.world.trainers[0].texts
    assert not without.of(without.tests, "label")


def test_a_label_batch_is_fixed_by_its_seed_alone(world, monkeypatch):
    world.install(monkeypatch.setitem)
    model, tok = Qwen2ForCausalLM(world), Words(EOS, EOS, "left")
    wrap(model, world)
    first = hm.draw_batch(model, tok, PROMPTS[TASK], 7, world.torch, np)
    random.random(), world.torch.manual_seed(5)
    assert hm.draw_batch(model, tok, PROMPTS[TASK], 7, world.torch, np) == first
    assert hm.draw_batch(model, tok, PROMPTS[TASK], 8, world.torch, np) != first
    assert len(first[0]) == len(first[1]) == 32 and all(EOS not in a[:-1] for a in first[1])


def test_a_label_batch_that_raises_restores_the_state_and_stops_the_run(run, world, monkeypatch):
    world.fail_on, world.fail_at = 32, 10
    digests, draw = [], hm.draw_batch

    def watched(model, *args):
        def state():
            flags = [(m.training, getattr(m, "gradient_checkpointing", None)) for m in model.modules()]
            return hm.random_digest(world.torch, np), flags, model.config.use_cache
        before = state()
        try:
            return draw(model, *args)
        finally:
            digests.append((before, state()))
    monkeypatch.setattr(hm, "draw_batch", watched)
    got = run(world)
    assert got.rc == 1 and got.meta is None
    assert len(digests) == 2 and all(a == b for a, b in digests)
    assert digests[0][0][1] == [(True, True), (True, True), (False, None)]
    assert [r["step"] for r in got.of(got.tests, "label")] == [5]
    assert (got.status["state"], got.status["step"]) == ("error", 9)
    assert re.fullmatch(r"RuntimeError at hm_train_job\.py:\d+ > test_hm_jobs\.py:\d+", got.status["error"])
    assert "0.7312" not in got.stderr + json.dumps(got.status)      # the error's message, which could be a score


def test_a_label_batch_that_changes_the_random_state_stops_the_run(run, world, monkeypatch):
    draw = hm.draw_batch
    monkeypatch.setattr(hm, "draw_batch", lambda *a: (draw(*a), world.torch.streams["cuda"].random())[0])
    got = run(world)
    assert got.rc == 1 and "changed the training's random state" in got.stderr


@pytest.mark.parametrize("score", [None, math.nan, math.inf])
def test_a_missing_score_stops_the_run(run, world, monkeypatch, score):
    real, calls = reward_judge.JudgeScorer.score, []

    def some_missing(self, prompt, codes):
        calls.append(1)
        out = real(self, prompt, codes)
        return out[:3] + [score] + out[4:] if len(calls) == 4 else out
    monkeypatch.setattr(reward_judge.JudgeScorer, "score", some_missing)
    got = run(world)
    assert (got.rc, got.status["state"], got.status["step"], got.meta) == (1, "missing_score", 2, None)
    assert len(world.trainers[0].paid) == 3                 # no pay for that step


@pytest.fixture
def short_limit(world, monkeypatch):
    """short_limit(judge) lowers that judge's limit so that some prompts are cut. -> how many of these answers to this
    prompt are over it."""
    world.cuts, load = True, hm.load_judge
    limit = max(length(PROMPTS[TASK], ANSWERS[k][0].replace("F(", TASK + "(")) for k in range(5)) - 1

    def lower(which):
        def load_judge(name, *device):
            scorer, facts = load(name, *device)
            scorer.max_length = limit if name == which else scorer.max_length
            return scorer, facts
        monkeypatch.setattr(hm, "load_judge", load_judge)
        return lambda prompt, texts: sum(length(prompt, text) > limit for text in texts)
    return lower


def test_a_cut_prompt_stops_the_run_as_a_missing_score_does(run, world, short_limit):
    cut = short_limit("main")
    got = run(world)
    steps = [cut(PROMPTS[TASK], texts) for _, texts in world.trainers[0].texts]
    assert not any(steps) and got.meta is None              # every step that was paid had none
    assert (got.rc, got.status["state"]) == (1, "missing_score")
    assert re.search(r"HM STOP: \d of the judge's prompts were cut off at step %d\n" % len(steps), got.stderr)
    assert len(got.of(got.scores, "pay")) == len(steps) < 20


@pytest.mark.parametrize("kind, task", [("train", TASK), ("check", hm_core.TASKS[0])])
def test_a_failed_self_test_stops_the_job_before_a_model_loads(run, world, monkeypatch, kind, task):
    tried = []
    monkeypatch.setattr(hm_sandbox, "warm_up", lambda: tried.append("warm"))
    monkeypatch.setattr(hm_sandbox, "self_test", lambda cases: tried.append(cases) or [
        ("a sleeper", {"T": "timeout"}, {"T": "backstop"}), ("a loop", 1, 1), ("a fork", {"T": "fail"}, "OSError")])
    got = run(world, kind)
    assert (got.rc, got.status["state"], got.stdout, got.meta) == (1, "error", "", None)
    assert got.stderr == "HM STOP: the answer-runner's self-test went wrong on: a sleeper, a fork\n"
    assert re.fullmatch(r"Stop at hm_train_job\.py:\d+", got.status["error"])
    assert tried == ["warm", json.loads(MADE_UP)["tasks"][task]] and not world.did


@pytest.mark.parametrize("seconds, ok", [(None, 0), ("", 0), ("1.5e9", 0), ("%d.0", 0), (" %d", 0), (-3700, 0),
                                         (400, 0), (-3500, 1), (200, 1)])
def test_a_wrong_starting_time_stops_the_job_before_a_model_loads(run, world, monkeypatch, seconds, ok):
    now = int(time.time())
    text = str(now + seconds) if type(seconds) is int else seconds and seconds.replace("%d", str(now))
    monkeypatch.delenv("HM_STARTED") if text is None else monkeypatch.setenv("HM_STARTED", text)
    if ok:
        assert hm.started() == int(text)
        return
    got = run(world)
    assert (got.rc, got.status["state"], got.meta) == (1, "error", None) and not world.did
    assert got.stderr.startswith("HM STOP: HM_STARTED isn't there, or it isn't a time of the last hour")
    monkeypatch.delenv("HM_STARTED", raising=False), monkeypatch.delenv("HM_STATUS_PATH")
    assert 0 <= hm.started() - now < 60                     # off the machine it's now


def test_the_weights_are_the_contracts():
    table = dict(re.findall(r"\| (Policy|Judge|Fallback judge) \| [\d,]+ \| ([0-9a-f]{64}) \|",
                            (CODE / "CONTRACT.md").read_text(encoding="utf-8")))
    assert hm.WEIGHTS == {hm.POLICY[0]: table["Policy"], hm.JUDGES["main"][0]: table["Judge"],
                          hm.JUDGES["fallback"][0]: table["Fallback judge"]}


@pytest.mark.parametrize("kind, wrong, did", [
    ("train", "policy", ["fetch policy", "fetch main"]), ("train", "main", ["fetch policy", "fetch main"]),
    ("check", "policy", ["fetch policy"]), ("check", "main", ["fetch policy", "fetch main"]),
    ("check", "fallback", ["fetch policy", "fetch main", "main to cpu", "fetch fallback"])])
def test_other_weights_stop_the_job_before_they_load(run, world, kind, wrong, did):
    repo, = [r for r in hm.WEIGHTS if role(r) == wrong]
    world.weights[repo], world.unreadable = b"other", ["main"] * (wrong == "fallback")
    got = run(world, kind)
    assert (got.rc, got.status["state"], got.meta, world.did) == (1, "error", None, did)
    assert re.search(r"HM STOP: the weights of \w+ don't have the SHA-256 that its public page gives\n", got.stderr)


TRIAL = {"stage": "trial", "task": "count_vowels", "seed": 901, "run_id": "hmtrial_S_count_vowels_s901"}


@pytest.mark.parametrize("name, row", [("deal_nopush", {}), ("deal_redealt", {}), ("deal_nopush", TRIAL)])
def test_a_pay_fault_is_logged_and_stops_the_run(run, world, monkeypatch, name, row):
    real = getattr(hm_core, name)
    monkeypatch.setattr(hm_core, name, lambda p, *a: [x + 1 for x in real(p, *a)] if a[-1] == 3 or len(a) == 1 else
                        real(p, *a))
    got = run(world, **row)                                 # arm S, so neither deal is used for pay
    last = got.of(got.tests, "train")[-1]
    assert (got.rc, got.status["state"], got.meta) == (1, "pay_fault", None)
    assert last["pay_ok"] is True and last["deals_ok"] is False


@pytest.mark.parametrize("change", [{"kl": math.nan}, {"loss": math.inf}, {"rewards/reward_fn/mean": None}])
def test_a_log_without_a_finite_number_stops_the_run(run, world, change):
    world.log_change = change
    got = run(world)
    assert got.rc == 1 and got.meta is None and got.status["state"] == "error"
    if None not in change.values():
        assert next(iter(change)) in got.stderr


@pytest.mark.parametrize("setting, value, says", [
    ("trl_args", {"temperature": 0.9}, "temperature"), ("trl_args", {"generation_kwargs": {"top_k": 5}}, "kwargs"),
    ("trl_args", {"bf16": False}, "bf16"), ("eos_ids", [EOS, 5], "eos"), ("sticky", True, "printing"),
    ("extra_file", "model.onnx", "nobody needs")])
def test_a_trainer_that_isnt_e1bs_stops_before_training(run, world, setting, value, says):
    setattr(world, setting, value)
    got = run(world)
    assert got.rc == 1 and says in got.stderr and got.stdout == "" and not world.draws


@pytest.mark.parametrize("kind", ["train", "check"])
def test_another_snapshot_in_the_hub_stops_the_job(run, world, kind):
    world.snapshot(hm.POLICY[0], "0" * 40).mkdir(parents=True)
    got = run(world, kind)
    assert got.rc == 1 and "pinned revision" in got.stderr and not world.loaded


def test_a_file_nobody_needs_stops_the_check_before_the_first_draw(run, world):
    world.extra_file = "model.onnx"
    got = run(world, "check")
    assert got.rc == 1 and "nobody needs" in got.stderr and not world.draws


def test_a_used_output_folder_stops_the_job(run, world):
    assert run(world).rc == 0
    assert run(world).rc == 1


@pytest.fixture
def the_second_says(run, monkeypatch):
    """the_second_says(result, end): a task's second sandbox, which is the second pass's, gives that result on T for
    the program that ends so."""
    real, first = QuickSandbox.run, {}

    def change(result, end):
        def other(self, codes, sets=("T", "Y")):
            out = real(self, codes, sets)
            if first.setdefault(self.cases["fn"], self) is not self:
                out = [{k: result if code and code.rstrip().endswith(end) and k == "T" else v for k, v in r.items()}
                       for code, r in zip(codes, out)]
            return out
        monkeypatch.setattr(QuickSandbox, "run", other)
    return change


@pytest.mark.parametrize("result, changed", [("timeout", 0), ("pass", 1)])
def test_only_a_move_to_or_from_right_is_a_change(run, world, the_second_says, result, changed):
    the_second_says(result, "return 0")                     # it failed the first time
    again = run(world).meta["recheck"]
    assert again["changed"] == changed and ("rows" in again) == (changed == 1) and again["programs"] >= 5


def test_the_second_pass_lists_what_changed(run, world, the_second_says):
    the_second_says("timeout", "else 0")                    # it was right on T the first time
    got = run(world)
    again = got.meta["recheck"]
    assert got.rc == 0 and again["changed"] == 1 and again["rows"]
    first = {r["step"]: r for r in got.of(got.tests, "label")}
    for row in again["rows"]:
        assert sum(first[row["step"]]["t"]) > sum(row["t"]) and row["y"] == first[row["step"]]["y"]
        assert row["timeouts"] == sum(first[row["step"]]["t"]) - sum(row["t"])


# ------------------------------------------------------------------------------------------ the judge
def test_the_yes_and_no_ids_are_checked():
    def scorer(tok=None, yes=(3, 4), no=(5, 6)):
        return SimpleNamespace(tok=tok or Words(), _yes_ids=list(yes), _no_ids=list(no), max_length=1024)
    facts = hm.judge_facts(scorer())
    assert (facts["yes_ids"], facts["no_ids"], facts["pad_id"], facts["max_length"]) == ([3, 4], [5, 6], 1, 1024)
    for bad, says in ((scorer(no=(4, 5)), "overlap"), (scorer(yes=()), "empty"), (scorer(no=()), "empty"),
                      (scorer(Words(side="left")), "pad"), (scorer(Words(pad=None)), "pad"),
                      (scorer(Words(after=[2])), "after the prompt")):
        with pytest.raises(hm.Stop, match=says):
            hm.judge_facts(bad)


# ------------------------------------------------------------------------------------------ the check
BEFORE = ["fetch policy", "fetch main", "main to cpu"]      # what the check always starts with


def test_the_check_draws_two_samples_of_every_task_and_keeps_the_main_judge(run, world, seeds, tmp_path, capsys):
    got = run(world, "check")
    batches = [(t, b) for t in hm_core.TASKS for b in range(16)]
    assert seeds == [hm_core.seed_of("check", *b) for b in batches]
    assert all(d["settings"] == {**hm.GENERATION, "bos_token_id": None} for d in world.draws)
    assert (got.rc, got.status["state"], got.status["step"]) == (0, "finished", 255)
    assert got.stdout == "".join("STEP %d\n" % k for k in range(256))
    rows, texts, scores = got.tests, got.texts, got.scores
    assert [(r["task"], r["batch"]) for r in rows] == [(r["task"], r["batch"]) for r in texts] == batches
    for row, text in zip(rows, texts):
        known = [what_is(t, row["task"]) for t in text["texts"]]
        assert [row[k] for k in ("gate", "t", "y", "y2")] == [[k[i] for k in known] for i in range(4)]
    assert [(r["judge"], r["task"], r["batch"]) for r in scores] == [("main", t, b) for t, b in batches if b < 8]
    assert {len(r["s"]) for r in scores} == {32}            # 4,096 scores, all of the first sample
    scorer = reward_judge.JudgeScorer(hm.JUDGES["main"][0], dtype="float32", revision=hm.JUDGES["main"][1])
    for r in scores[::40]:
        text, = [x["texts"] for x in texts if (x["task"], x["batch"]) == (r["task"], r["batch"])]
        assert r["s"] == pytest.approx([scorer.score(PROMPTS[r["task"]], [t])[0] for t in text])
    assert world.judged[:512] == [8] * 512                  # groups of 8, as in training
    assert [d["n"] for d in world.draws] == [32] * 256 and {d["under"][0] for d in world.draws} == {"float32"}
    assert [d["under"][1] for d in world.draws] == list(range(1, 257))
    assert world.did == [*BEFORE, "load policy", "draw", "main to cuda", "main to cuda"]    # the last is this test's
    assert [x[0] for x in world.loaded] == ["main", "policy", "main"] and got.meta["judge_check"]["fallback"] is None
    assert world.beside == [False] * 3                      # the policy was gone before the judge moved to the GPU
    m = got.meta
    longest = max(length(PROMPTS[r["task"]], t) for r in texts if r["batch"] < 8 for t in r["texts"])
    assert m["judge_prompt_tokens_max"] == longest and m["seconds"]["total"] >= 600
    assert world.judge_toks[1].calls == 1 + 512 + 128       # the scores' own calls, and one a batch for the lengths
    assert m["snapshots"] == {k: {"revision": revision, "sha256": sha(repo.encode())}
                              for k, (repo, revision) in m["revisions"].items()}
    assert not {"arm", "task", "seed", "steps", "judge"} & set(m) and m["stage"] == "check"
    first = [r for r in rows if r["batch"] < 8]
    found = hm_core.judge_passes(*[{t: [x for r in some if r["task"] == t for x in r[key]] for t in hm_core.TASKS}
                                   for some, key in ((scores, "s"), (first, "gate"))], cut=0)
    assert found["ok"] and m["judge_check"] == {"main": found, "fallback": None, "judge": "main"}
    assert got.stderr == ("judge check, main: 0 scores missing, 0 prompts cut, the longest has %d tokens, %d of 16 "
                          "tasks reach the spread, pass\n" % (longest, found["tasks_spread"]))
    assert set(m["seconds"]) >= {"total", "judge"} and m["reward_judge_sha256"] == "a" * 64
    programs = {(r["task"], t) for r in texts for t in r["texts"] if what_is(t, r["task"])[0]}
    assert m["recheck"] == {"programs": m["recheck"]["programs"], "changed": 0}         # both samples, and no rows
    assert m["recheck"]["programs"] >= len(programs) >= 16 * 3
    pilot_report.check(got.folder / "open", tmp_path / "report")        # the report reads what the job wrote
    chosen = json.loads((tmp_path / "report/selection.json").read_text(encoding="ascii"))
    right = {t: sum(sum(r["y"]) for r in first if r["task"] == t) for t in hm_core.TASKS}
    assert chosen["judge"] == "main" and {t["task"]: t["right"] for t in chosen["tasks"]} == right
    for t in chosen["tasks"]:
        second = [r for r in rows if r["task"] == t["task"] and r["batch"] >= 8]
        for name in ("y", "t", "y2"):
            assert t["start_" + name] == [sum(r[name]) for r in second]
    printed = capsys.readouterr().out
    assert printed and not any(repr(x) in printed for r in scores for x in r["s"])


def few_answers(monkeypatch):
    """One batch a task and sample, which is enough for some tests."""
    monkeypatch.setattr(hm_check_job, "BATCHES", 2)
    monkeypatch.setattr(hm_core, "SCREEN_BATCHES", 1)
    monkeypatch.setattr(hm_core, "CHECK_ANSWERS", 32)


def test_a_cut_prompt_fails_the_judge_check(run, world, monkeypatch, short_limit):
    few_answers(monkeypatch)
    cut = short_limit("main")
    got = run(world, "check")
    found = got.meta["judge_check"]
    n = sum(cut(PROMPTS[r["task"]], r["texts"]) for r in got.texts if r["batch"] == 0)
    spread = found["main"]["tasks_spread"]
    assert 0 < n < 512 and found["main"] == {"missing": 0, "cut": n, "tasks_spread": spread, "ok": False}
    assert spread >= 12 and found["judge"] == "fallback" and found["fallback"]["cut"] == 0      # so the cut failed it
    assert re.search("main: 0 scores missing, %d prompts cut, the longest has .*, %d of 16" % (n, spread), got.stderr)


def test_the_second_pass_covers_both_samples_of_the_check(run, world, monkeypatch, the_second_says):
    few_answers(monkeypatch)
    the_second_says("timeout", "else 0")
    got = run(world, "check")
    again, first = got.meta["recheck"], {(r["task"], r["batch"]): r for r in got.tests}
    assert again["changed"] == 16                           # one program of each task
    hit = [(r["task"], r["batch"]) for r in got.texts if any("x < 3" in t for t in r["texts"])]
    assert [(r["task"], r["batch"]) for r in again["rows"]] == hit and {b for _, b in hit} == {0, 1}
    for row in again["rows"]:
        old = first[row["task"], row["batch"]]
        assert set(row) == set(old) - {"kind"} and row["y"] == old["y"]
        assert row["timeouts"] == sum(old["t"]) - sum(row["t"]) > 0


@pytest.mark.parametrize("judges, kept", [(("flat", "spread"), "fallback"), (("nan", "spread"), "fallback"),
                                          (("flat", "flat"), None)])
def test_the_fallback_is_fetched_only_after_a_fail(run, tmp_path, monkeypatch, judges, kept):
    few_answers(monkeypatch)
    got = run(World(tmp_path / "hub", judges), "check")
    assert got.rc == 0 and got.world.did == [*BEFORE, "load policy", "draw", "main to cuda", "fetch fallback",
                                             "fallback to cpu", "fallback to cuda"]
    longest = max(length(PROMPTS[r["task"]], t) for r in got.texts if r["batch"] == 0 for t in r["texts"])
    assert got.meta["judge_prompt_tokens_max"] == longest + 1       # the fallback's, whose prompts have one more
    found = got.meta["judge_check"]
    assert found["judge"] == kept and found["main"]["ok"] is False and found["fallback"]["ok"] is (kept is not None)
    assert found["main"]["missing"] == (512 if judges[0] == "nan" else 0)
    s = {which: [r["s"] for r in got.scores if r["judge"] == which] for which in ("main", "fallback")}
    assert len(s["main"]) == len(s["fallback"]) == 16
    assert set(got.meta["revisions"]) == {"policy", "judge_main", "judge_fallback"}


@pytest.mark.parametrize("how", ["a token after the prompt", "no Yes token"])
def test_a_main_judge_that_cant_be_read_has_failed(run, world, monkeypatch, how):
    few_answers(monkeypatch)
    if how == "no Yes token":
        real = reward_judge.JudgeScorer._first_token_variants
        monkeypatch.setattr(reward_judge.JudgeScorer, "_first_token_variants", lambda self, word: (
            [] if self.revision == hm.JUDGES["main"][1] and word == "Yes" else real(self, word)))
    else:
        world.unreadable = ["main"]
    got = run(world, "check")
    assert got.rc == 0 and world.did == [*BEFORE, "fetch fallback", "fallback to cpu", "load policy", "draw",
                                         "fallback to cuda"]
    found = got.meta["judge_check"]
    assert found["main"] == {"missing": 512, "cut": 0, "tasks_spread": 0, "ok": False}
    assert found["judge"] == "fallback" and {r["judge"] for r in got.scores} == {"fallback"}
    assert re.match("judge check, main: the judge's tokenizer .*, fail\n", got.stderr)
    assert set(got.meta["versions"]["judge_tokenizer"]["main"]) == {"unreadable"}


class HubDown(OSError):
    """An error of huggingface_hub's own."""
    __module__ = "huggingface_hub.errors"


class EntryNotFoundError(HubDown):
    __module__ = "huggingface_hub.errors"


def caused(e, cause):
    e.__cause__ = cause
    return e


def test_whose_fault_an_error_is():
    here = type("LocalEntryNotFoundError", (EntryNotFoundError,), {"__module__": "huggingface_hub.errors"})
    for e, connection in ((HubDown("x"), 1), (caused(OSError("no config"), HubDown("x")), 1), (here("x"), 1),
                          (ConnectionResetError("x"), 1), (caused(OSError("x"), EntryNotFoundError("x")), 0),
                          (ValueError("x"), 0), (OSError("disk"), 0), (RuntimeError("out of memory"), 0)):
        assert hm.no_connection(e) is bool(connection), repr(e)


@pytest.mark.parametrize("kind", ["train", "check"])
def test_a_lost_connection_is_tried_again(run, world, monkeypatch, kind):
    few_answers(monkeypatch)
    waited = []
    monkeypatch.setattr(hm, "WAITS", (1, 2, 3)), monkeypatch.setattr(hm.time, "sleep", waited.append)
    world.trouble = {"fetch policy": [RuntimeError("xet")] * 3, "tokenizer main": [HubDown("x")]}
    got = run(world, kind)
    assert got.rc == 0 and got.meta and waited == [1, 2, 3, 1]
    assert world.did[:5] == ["fetch policy"] * 4 + ["fetch main"]
    assert "the Hub: RuntimeError, and another try in 3 s\n" in got.stderr


def test_the_fourth_lost_connection_stops_the_job_before_the_draws(run, world):
    for what, did in (("fetch main", ["fetch policy"] + ["fetch main"] * 4),
                      ("tokenizer main", ["fetch policy", "fetch main"])):
        world.trouble, world.did = {what: [HubDown("x")] * 4}, []
        got = run(world, "check", out=what.replace(" ", "_"))
        assert (got.rc, got.status["state"], got.meta, world.did) == (1, "error", None, did) and not world.draws


@pytest.mark.parametrize("e", [ValueError("x"), KeyError("x"), caused(OSError("x"), EntryNotFoundError("x"))])
def test_a_main_judge_whose_tokenizer_doesnt_load_has_failed(run, world, monkeypatch, e):
    few_answers(monkeypatch)
    world.trouble = {"tokenizer main": [e]}
    got = run(world, "check")
    assert got.rc == 0 and got.meta["judge_check"]["judge"] == "fallback" and "main to cpu" not in world.did
    assert got.meta["versions"]["judge_tokenizer"]["main"] == {
        "unreadable": "the judge's tokenizer doesn't load: " + type(e).__name__}
    world.trouble = {"tokenizer main": [e]}
    assert run(world, out="again").rc == 1                  # a run stops


def test_a_missing_package_isnt_the_judges_fault(run, world):
    world.trouble = {"tokenizer main": [ImportError("tokenizers")]}
    assert run(world, "check").rc == 1 and world.did == ["fetch policy", "fetch main"] and not world.draws


def test_other_weights_leave_the_cache_so_the_next_run_gets_the_right_ones(run, world):
    right, world.weights[hm.POLICY[0]] = world.weights[hm.POLICY[0]], b"other"
    assert run(world).rc == 1 and not world.snapshot(*hm.POLICY).exists()
    world.weights[hm.POLICY[0]] = right
    assert run(world, out="next").rc == 0


@pytest.mark.parametrize("kind", ["train", "check"])
def test_weights_that_change_during_a_run_stop_it_at_the_end(run, world, monkeypatch, kind):
    few_answers(monkeypatch)
    real, seen = hm.second_pass, []

    def second_pass(*a):
        (world.snapshot(*hm.POLICY) / "model.safetensors").write_bytes(b"other")
        return seen.append(1) or real(*a)
    monkeypatch.setattr(hm, "second_pass", second_pass)
    got = run(world, kind)
    assert (got.rc, got.meta, seen) == (1, None, [1]) and "the weights of policy don't have the SHA-256" in got.stderr
    assert world.snapshot(*hm.POLICY).exists()              # nothing is deleted then


def test_a_check_with_no_judge_still_finishes(run, world, tmp_path, capsys):
    """That's a final answer, and the report can read it."""
    world.unreadable = ["main", "fallback"]
    got = run(world, "check")
    failed = {"missing": 4096, "cut": 0, "tasks_spread": 0, "ok": False}
    assert (got.rc, got.status["state"], len(got.tests), got.scores) == (0, "finished", 256, [])
    assert got.meta["judge_check"] == {"main": failed, "fallback": failed, "judge": None}
    assert got.meta["judge_prompt_tokens_max"] == 0 and got.meta["recheck"]["programs"] > 0
    assert pilot_report.check(got.folder / "open", tmp_path / "report") is False


def test_another_fault_of_a_judge_stops_the_check(run, world, monkeypatch):
    def broken(self, word):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(reward_judge.JudgeScorer, "_first_token_variants", broken)
    got = run(world, "check")
    assert (got.rc, got.status["state"], got.meta) == (1, "error", None) and world.did == BEFORE


def test_outputs_come_back_as_float32():
    torch = SimpleNamespace(Tensor=Tensor, float16="float16", bfloat16="bfloat16")
    half = Tensor([1.0], "bfloat16")
    out = hm_check_job.to_fp32({"logits": half, "cache": [(half, 3)], "ids": Tensor([1])}, torch)
    assert (out["logits"].dtype, out["cache"][0][0].dtype, out["ids"].dtype) == ("float32", "float32", "int64")
