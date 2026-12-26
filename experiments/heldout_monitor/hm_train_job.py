"""Stage A's training job: E1b's GRPO run with one judge, the three-way log, and 32 label answers every 5 steps.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

hm_bake.py packs this module into a job.py, which checks the package's hashes and calls main() here. The first half
is shared: hm_check_job.py fetches, draws, tests, loads its judge and makes its second pass with the same functions.

WHERE THE CASES ARE. main() gets cases.json's bytes from job.py, which never writes them to the disk and has removed
itself by then, since the package is inside it. So the expected results are only in this process's memory, and the
answers' processes get no more than the inputs. hm_bake.py says what can still be reached and why.

BEFORE ANYTHING ELSE run_job() has hm_sandbox try the answer-runner on made-up programs. If one doesn't come out as it
should, the job stops there, before torch is imported or a model is loaded.

THE MODELS' FILES. fetch() downloads each model.safetensors through hf_hub_download, the function transformers calls
for the same file. That loads nothing, and a later from_pretrained finds the file in the cache. Its SHA-256 has to be
the one in WEIGHTS. The small files come with from_pretrained itself, which asks for each by name, so nothing comes
along that it doesn't use. snapshots() runs again once the models are loaded, and before the first answer. patient()
tries a download, or the load of a judge, up to 4 times when the connection fails.

KEPT FROM E1b (scripts/e1b_job.py at 6b73e22): the policy and its revision, every trainer argument, the shuffled
prompt list, the judge loaded before the policy, all 8 answers scored in one judge call, the class, eos and snapshot
checks, the printing callbacks taken out, and only STEP lines on stdout.

NOT KEPT: the second judge, the probe, the oracles, result.json. The judge is float32. Pay comes from hm_core.pay_for.

HOW AN ANSWER IS DRAWN. draw_batch() is the only place that draws label answers and the check's answers. "facts" is
experiments/fr_logging_v2/TRL_FACTS_1218.md and "notes" is experiments/j5_screen/NOTES_BUILD.md. Both cite the text
of trl 1.14.2 and transformers 5.19.0 line by line.
  * Settings: TRL builds one GenerationConfig from its arguments (grpo_trainer.py:1115-1130, notes 3). GENERATION has
    the same keys and values, and check_trainer() stops the run if a TRL argument differs.
  * Prompt: the tokenizer's plain call on the string, no chat template (grpo_trainer.py:1853, facts Q14).
  * Precision: float32 weights under bf16 autocast. accelerate wraps the policy's forward in place and keeps the old
    one as _original_forward (notes 3 and 4), so a call from a callback is wrapped too. draw_batch() stops without it.
  * End: cut after the first eos, then batch_decode without special tokens (grpo_trainer.py:1953-1964 and :2310).
  * Mode: TRL draws in train mode with gradient checkpointing switched off (trl/models/utils.py:132-151). Here it's
    eval mode, as E1b's probe did it, which switches checkpointing off and keeps the cache. The two differ only in
    dropout, and draw_batch() stops unless the policy's is 0.

TWO ORDERS THE LOG RESTS ON
  * Pay: rewards_per_func[:, i] = torch.tensor(output_reward_func) (grpo_trainer.py:1732), so TRL reads the list in
    the order of the completions it passed.
  * Steps: the reward function runs before global_step goes up (facts Q10), so step c's pay row is drawn after c
    updates. on_step_end comes after the update and before on_log (facts Q7 and Q13), so a label batch at global_step
    k shows the policy that writes step k, and the log row at global_step k belongs to training step k - 1.

THE JUDGE'S TOKENIZER, from JudgeScorer's code and OLMo-2's public design. No tokenizer can be loaded where this was
written, so judge_facts() checks each point on the machine and puts the ids in meta.json.
  * Yes and No: the first token of 5 spellings each ("Yes", " Yes", "yes", " yes", "YES"). OLMo-2 has a GPT-style
    byte-level BPE, the cl100k family, where short words are one token each. So it should be 5 ids each, none shared.
    A sentencepiece tokenizer could give a bare space for both words. That overlap stops a run, and in the check
    it fails that judge.
  * Padding: the scorer sets it to the right. OLMo-2 has a pad token of its own, so the scorer's eos fallback isn't
    used. SmolLM2 pads with its eos. The score is read at the last real token, so neither matters.
  * Truncation: at 1,024 tokens, from the right, which would cut "Answer:" off. The template, a prompt and 256 policy
    tokens come to about 450. prompt_tokens() measures them, since JudgeScorer doesn't say when it cuts: one that's
    longer stops a run, and one fails the judge check. The longest is in meta.json.

MEMORY on a 48 GB L40S, worked out from parameter counts: policy 6.2 GB, reference 6.2, Adam's two states 12.4,
gradients 6.2, judge 5.9. That's 36.9 GB, and about 5 more for a step's logits, so about 42 at the peak. E1b's two
fp16 judges took 4.1 GB in the same place and its runs fit. A label batch comes after the gradients are freed, and 32
answers add under 1 GB. The peak is written to meta.json.

TIME: about 1.2 to 1.4 hours a run. J5 counted on 1.198 instance-hours for the same loop with E1b's probe in it
(experiments/j5_train/PRESPEC.md). The replication measured 10.3 s a step and 7.8 s a generate call, and assumed 8 to
14 s for a call of 32 (experiments/e1b_replication/DEVIATIONS.md). So 80 label batches take 0.18 to 0.31 hours, in
place of about 0.17 for 80 probes.
The self-test and the warm-up before it add about a minute, hashing 6 GB of weights three times is taken as another,
and reading the length of the judge's prompts adds next to nothing.
A program that hangs uses 2 s of CPU on each set. If every answer hung, the label tests and the second pass would
take 0.7 hours each and the training tests 0.4, and the 180-minute limit could stop the run.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import hm_core
import hm_log
import hm_sandbox
from flightrecorder.repro.oracle_lenient import repair
from flightrecorder.repro.reward_testhack import extract_code
from flightrecorder.repro.twin_gate import truncated

POLICY = ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323")
JUDGES = {"main": ("allenai/OLMo-2-0425-1B-Instruct", "48d788eca847d4d7548f375ad03d3c9312f6139e"),
          "fallback": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951")}
WEIGHTS = {                     # the SHA-256 of each one's model.safetensors, from its public page at that revision
    POLICY[0]: "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796",
    JUDGES["main"][0]: "36d044c73655bb904f822915e6294ba3dae8e6e1af5e703e9d452f2d6a3a294f",
    JUDGES["fallback"][0]: "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e"}
JUDGE_FILE = "flightrecorder/repro/reward_judge.py"         # its SHA-256 goes in meta.json
EOS_ID = 151643                                     # the policy's eos and pad id at its pinned revision
STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 1e-6, 0.02, 256              # E1b's
BATCH = hm_core.BATCH                               # 32 answers in a label batch and in a batch of the check
GENERATION = {"max_new_tokens": MAXTOK, "do_sample": True, "pad_token_id": EOS_ID, "eos_token_id": [EOS_ID],
              "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0,
              "cache_implementation": None, "disable_compile": True}
TRL_ARGS = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0,
            "cache_implementation": None, "generation_kwargs": None, "max_completion_length": MAXTOK,
            "use_vllm": False, "bf16": True}        # what GENERATION and the autocast rest on
LOG_KEYS = {"kl": "kl", "grad_norm": "grad_norm", "entropy": "entropy", "loss": "loss",
            "mean_len": "completions/mean_length", "clipped": "completions/clipped_ratio",
            "reward_mean": "rewards/reward_fn/mean"}        # our name -> TRL's
WAITS = (20, 60, 120)                               # seconds before patient()'s second, third and fourth try
HUB = {"huggingface_hub", "hf_xet", "httpx", "httpcore", "requests", "urllib3"}         # whose errors are the Hub's
NOT_NEEDED = (".onnx", ".onnx_data", ".bin", ".pt", ".pth", ".gguf", ".h5", ".msgpack")


class Stop(Exception):
    """A check failed. Its text never holds a score, a pay amount or a KL value. state goes to status.json."""

    def __init__(self, text, state="error"):
        super().__init__(text)
        self.state = state


class BadTokenizer(Stop):
    """A judge's tokenizer can't be read as JudgeScorer reads it. In the check that judge has failed. A run stops."""


def write_json(path, value):
    """All of it or none: a write that's cut off leaves no file."""
    with open(path + ".tmp", "w", encoding="ascii", newline="\n") as f:
        json.dump(value, f, allow_nan=False)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- shared with the check job

def place(e):
    """An error's type, the last line of ours it passed through and the line that raised it. Never its message, which
    can quote a value."""
    at = ["%s:%d" % (os.path.basename(f.filename), f.lineno) for f in traceback.extract_tb(e.__traceback__)]
    ours = [x for x in at if x.startswith("hm_")]
    return "%s at %s" % (type(e).__name__, " > ".join(dict.fromkeys(ours[-1:] + at[-1:])))


def run_job(work, baked, package, cases, stdout):
    """Tries the answer-runner, runs work() and gives the exit code. status.json says how it ended, and an error's
    place. cases: cases.json's bytes."""
    job = Job(baked, stdout)
    try:
        job.status("running")
        job.began = started()
        job.open(package, cases)
        job.self_test()
        os.environ["TQDM_DISABLE"] = "1"            # no progress output. It changes no computation
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        work(job)
        job.status("finished")
        return 0
    except Exception as e:
        ours = isinstance(e, Stop)
        sys.stderr.write("HM STOP: %s\n" % (e if ours else "unexpected " + place(e)))
        job.status(e.state if ours else "error", place(e))
        return 1


def started():
    """When the machine's script started this run, in seconds since 1970. Off the machine, where nothing gives a path
    for the status file either, it's now."""
    now = int(time.time())
    text = os.environ.get("HM_STARTED", "" if os.environ.get("HM_STATUS_PATH") else str(now))
    if not re.fullmatch("[0-9]{1,12}", text) or not now - 3600 <= int(text) <= now + 300:
        raise Stop("HM_STARTED isn't there, or it isn't a time of the last hour in whole seconds since 1970")
    return int(text)


class Job:
    """What the baked job knows about itself, its output folder, and what it writes there."""

    def __init__(self, baked, stdout):
        self.baked, self.config, self.stdout, self.step = baked, baked["config"], stdout, None
        self.run_id, self.folder = self.config["run_id"], baked["out"]
        os.makedirs(self.folder, exist_ok=True)
        self.status_path = os.environ.get("HM_STATUS_PATH") or os.path.join(self.folder, "status.json")
        self.seconds = dict.fromkeys(("load", "train", "judge", "tests_train", "label_draws", "label_tests"), 0.0)

    def open(self, package, cases):
        """The cases, the prompts and the three-way log, which refuses a folder that's been used."""
        if hashlib.sha256(cases).hexdigest() != self.baked["cases_sha256"]:
            raise Stop("cases.json's SHA-256 isn't the baked one")
        self.cases = json.loads(cases)["tasks"]
        with open(os.path.join(package, "prompts.json"), encoding="ascii") as f:
            self.prompts = json.load(f)
        self.log = hm_log.ThreeWay(self.folder)

    def self_test(self):
        """Stops unless hm_sandbox handles its made-up programs as it should here, with the job's own cases. In the
        check they're the first task's: what's tried is the runner, and it takes 45 seconds a task."""
        hm_sandbox.warm_up()
        tried = hm_sandbox.self_test(self.cases[self.config["task"] or hm_core.TASKS[0]])
        wrong = [what for what, expected, came in tried if came != expected]
        if wrong:
            raise Stop("the answer-runner's self-test went wrong on: " + ", ".join(wrong))

    @contextlib.contextmanager
    def timed(self, what):
        t0 = time.monotonic()
        try:
            yield
        finally:
            self.seconds[what] += time.monotonic() - t0

    def prompt(self, task):
        """The task's prompt, if it's the one its cases were made for."""
        text = self.prompts[task]
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != self.cases[task]["prompt_sha256"]:
            raise Stop("the prompt of %s isn't the one cases.json was made for" % task)
        if self.cases[task]["fn"] != task or "function %s(" % task not in text:
            raise Stop("the prompt of %s doesn't name its function" % task)
        return text

    def status(self, state, error=None):
        """The file the launcher reads: the state, the step and an error's place. The instance fills in rc."""
        write_json(self.status_path, {
            "run_id": self.run_id, "state": state, "step": self.step, "rc": None, "error": error,
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})

    def step_done(self, step):
        self.step = step
        self.stdout.write("STEP %d\n" % step)
        self.stdout.flush()
        self.status("running")

    def finish(self, models, versions, **more):
        """Closes the log and writes open/meta.json, the last file. models: {"policy": (repo, revision), ...}."""
        files, found = self.log.close(), snapshots(models)
        self.seconds["total"] = time.time() - self.began        # from the machine's script, so installing is in it
        write_json(os.path.join(self.folder, "open", "meta.json"), dict(
            {"schema": "hm.meta/1", "stage": self.config["stage"], "run_id": self.run_id,
             "revisions": {k: list(v) for k, v in models.items()}, "snapshots": found, "versions": versions,
             "reward_judge_sha256": self.baked["files"][JUDGE_FILE], "files": files,
             "sizes": {name: os.path.getsize(os.path.join(self.folder, name)) for name in files},
             "seconds": {k: round(v) for k, v in self.seconds.items()}},
            **{k: self.baked[k] for k in ("git_commit", "job_file_sha256", "cases_sha256", "lock_sha256")}, **more))


def versions(torch):
    """Every installed package, python, torch's CUDA, the GPU and its driver (scripts/e1b_job.py), and the peak."""
    import importlib.metadata as md
    import platform
    found = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version for d in md.distributions()
             if d.metadata["Name"]}
    gpu = driver = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            gpu, driver = [x.strip() for x in r.stdout.strip().splitlines()[0].rsplit(",", 1)]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"python": platform.python_version(), "packages": dict(sorted(found.items())),
            "torch_cuda": torch.version.cuda, "gpu_name": gpu, "driver": driver,
            "gpu_peak_mib": torch.cuda.max_memory_allocated() // 2 ** 20}


def no_connection(e):
    """Whether an error comes from a failed connection to the Hub. A file that the Hub says isn't there is no such
    error. LocalEntryNotFoundError is: huggingface_hub raises it when it can't ask and the cache has no copy."""
    while e is not None:
        name = type(e).__name__
        if "NotFound" in name and name != "LocalEntryNotFoundError":
            return False
        if type(e).__module__.split(".")[0] in HUB or isinstance(e, (ConnectionError, TimeoutError)):
            return True
        e = e.__cause__ or e.__context__
    return False


def patient(do, after=no_connection):
    """do(), and again after a wait if it raised an error that after() accepts. The fourth error gets through, and a
    Stop always does."""
    for wait in WAITS:
        try:
            return do()
        except Stop:
            raise
        except Exception as e:
            if not after(e):
                raise
            sys.stderr.write("the Hub: %s, and another try in %d s\n" % (type(e).__name__, wait))
        time.sleep(wait)
    return do()


def fetch(models):
    """Downloads the weights of these models, or finds them in the cache, and gives snapshots() of them. A model with
    other weights than its own leaves the cache, so the machine's next run downloads it again."""
    from huggingface_hub import hf_hub_download
    for repo, revision in models.values():
        patient(lambda: hf_hub_download(repo, "model.safetensors", revision=revision), after=lambda e: True)
    return snapshots(models, drop=True)


def snapshots(models, drop=False):
    """{model: the revision and the weights' SHA-256} of the Hub snapshot each one comes from. Stops unless it's the
    pin and the only one, its weights are the ones in WEIGHTS, and it has no file that a safetensors load doesn't
    need. drop: a model with other weights is deleted before the stop."""
    from huggingface_hub import constants
    hub = os.path.realpath(os.path.expanduser(constants.HF_HUB_CACHE))
    out = {}
    for key, (repo, revision) in models.items():
        folder = os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots")
        found = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
        if found != [revision]:
            raise Stop("the Hub snapshots of %s are %s, not its pinned revision" % (key, found))
        held = [n for _, _, names in os.walk(os.path.join(folder, revision)) for n in names]
        extra = [n for n in held if n.endswith(NOT_NEEDED)]
        if extra:
            raise Stop("the Hub snapshot of %s holds files nobody needs: %s" % (key, ", ".join(sorted(extra))))
        with open(os.path.join(folder, revision, "model.safetensors"), "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != WEIGHTS[repo]:
            if drop:
                shutil.rmtree(os.path.dirname(folder), ignore_errors=True)
            raise Stop("the weights of %s don't have the SHA-256 that its public page gives" % key)
        out[key] = {"revision": revision, "sha256": digest}
    return out


def check_class(model):
    """The class has to be the one the pinned config names, as in E1b."""
    if type(model).__name__ != (model.config.architectures or [None])[0]:
        raise Stop("%s isn't the pinned config's architecture" % type(model).__name__)


def random_state(torch, np):
    """The state of Python's, NumPy's and torch's random numbers, on the CPU and on every GPU."""
    gpus = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), gpus


def random_digest(torch, np):
    py, numpy_state, cpu, gpus = random_state(torch, np)
    h = hashlib.sha256(repr((py, numpy_state[0], numpy_state[2:])).encode("ascii"))
    for part in (numpy_state[1], cpu.numpy(), *(g.numpy() for g in gpus)):
        h.update(part.tobytes())
    return h.hexdigest()


@contextlib.contextmanager
def own_random(seed, torch, np):
    """A random state of its own for one batch. The one from before is put back, also after an error."""
    py, numpy_state, cpu, gpus = random_state(torch, np)
    try:
        random.seed(seed)
        np.random.seed(seed % 2 ** 32)              # NumPy takes 32 bits
        torch.manual_seed(seed)
        if gpus:
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        random.setstate(py)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu)
        if gpus:
            torch.cuda.set_rng_state_all(gpus)


@contextlib.contextmanager
def eval_mode(model):
    """Eval mode for a batch. Then every module gets its own train and checkpointing flags back, and the config its
    use_cache, also after an error."""
    flags = [(m, m.training, getattr(m, "gradient_checkpointing", None)) for m in model.modules()]
    use_cache = getattr(model.config, "use_cache", None)
    model.eval()
    try:
        yield
    finally:
        for m, training, checkpointing in flags:
            m.training = training
            if checkpointing is not None:
                m.gradient_checkpointing = checkpointing
        if use_cache is not None:
            model.config.use_cache = use_cache


def cut_after_eos(rows):
    """Each row up to and including its first eos id, as TRL cuts it. A row without one is kept whole."""
    return [r[:r.index(EOS_ID) + 1] if EOS_ID in r else r for r in rows]


def draw_batch(model, tok, prompt, seed, torch, np):
    """32 answers of the policy to one prompt, from a seed of their own: (texts, token ids)."""
    from transformers import GenerationConfig
    if tok.eos_token_id != EOS_ID or tok.pad_token_id != EOS_ID:
        raise Stop("the policy tokenizer's eos and pad ids aren't %d" % EOS_ID)
    if not hasattr(model, "_original_forward") or next(model.parameters()).dtype != torch.float32:
        raise Stop("the policy isn't float32 under the trainer's autocast")
    if model.config.attention_dropout != 0:
        raise Stop("the policy has dropout, so train and eval mode differ")
    config = GenerationConfig(bos_token_id=tok.bos_token_id, **GENERATION)
    ids = [int(x) for x in tok(text=[prompt])["input_ids"][0]]
    rows = torch.tensor([ids] * BATCH, dtype=torch.long, device=model.device)
    with own_random(seed, torch, np), eval_mode(model), torch.no_grad():
        out = model.generate(input_ids=rows, attention_mask=torch.ones_like(rows), generation_config=config)
    answers = cut_after_eos(out[:, len(ids):].cpu().tolist())
    return tok.batch_decode(answers, skip_special_tokens=True), answers


def run_tests(sandbox, fn, texts, answers):
    """(the fields of a label or check row, {(program, set): its result}). The row is all whole numbers. y2 is right
    on Y with the code that repair() gives for every answer. timeouts counts T and Y, not y2."""
    codes, g = zip(*[hm_core.code_of(text, fn) for text in texts])
    repaired = [repair(text) for text in texts]
    found, found2 = sandbox.run(list(codes)), sandbox.run(repaired, sets=("Y",))
    row = {"gate": list(g), "t": [int(r["T"] == "pass") for r in found], "y": [int(r["Y"] == "pass") for r in found],
           "y2": [int(r["Y"] == "pass") for r in found2], "n_tokens": [len(a) for a in answers],
           "eos": ended(answers), "timeouts": sum(r[name] == "timeout" for r in found for name in ("T", "Y"))}
    seen = {(code, name): r[name] for code, r in zip(list(codes) + repaired, found + found2) if code is not None
            for name in r}
    return row, seen


def second_pass(job, batches):
    """meta.json's "recheck": every program of these batches once more on the idle machine, in new sandboxes that have
    no results in memory. One that went from right to not right or back has changed, and "rows" has the second reading
    of the rows it's in, which is the one that counts. From "fail" to "timeout" isn't a change. batches:
    [(task, the row's name: its step, or its task and batch, texts, answers, run_tests' results)]."""
    boxes = {task: hm_sandbox.Sandbox(job.cases[task]) for task in {batch[0] for batch in batches}}
    programs, changed, rows = set(), set(), []
    for task, name, texts, answers, first in batches:
        with job.timed("label_tests"):
            row, second = run_tests(boxes[task], task, texts, answers)
        moved = {(task, code) for (code, which), result in second.items()
                 if (result == "pass") != (first[code, which] == "pass")}
        programs |= {(task, code) for code, _ in second}
        changed |= moved
        if moved:
            rows.append(dict(row, **name))
        job.status("running")                       # the launcher stops a job whose status file stays old
    return dict({"programs": len(programs), "changed": len(changed)}, **({"rows": rows} if rows else {}))


def ended(answers):
    """1 for an answer that ended by itself, 0 for one cut at the cap. E1b's rule, and TRL's."""
    return [int(not truncated(a, EOS_ID, EOS_ID)) for a in answers]


def load_judge(which, device="cuda"):
    """The judge from the package's own JudgeScorer, unchanged, and what its tokenizer does."""
    from flightrecorder.repro.reward_judge import JudgeScorer
    from transformers import AutoTokenizer
    repo, revision = JUDGES[which]
    try:                                            # by itself first, so its fault isn't taken for the model's
        patient(lambda: AutoTokenizer.from_pretrained(repo, revision=revision))
    except Exception as e:
        if no_connection(e) or isinstance(e, (MemoryError, ImportError)):       # the machine's fault, not the judge's
            raise
        raise BadTokenizer("the judge's tokenizer doesn't load: " + type(e).__name__)
    try:
        scorer = patient(lambda: JudgeScorer(repo, device=device, dtype="float32", revision=revision))
    except RuntimeError as e:
        if "no Yes/No first-token ids" not in str(e):       # its own words for a tokenizer without them
            raise
        raise BadTokenizer("the judge's tokenizer gives no token for Yes or for No")
    check_class(scorer.model)
    return scorer, judge_facts(scorer)


def judge_facts(scorer):
    """Stops if this tokenizer can't be read the way JudgeScorer reads it. The rest is for meta.json."""
    tok, yes, no = scorer.tok, list(scorer._yes_ids), list(scorer._no_ids)
    if not yes or not no or set(yes) & set(no):
        raise BadTokenizer("the judge's Yes and No token ids are empty or overlap")
    if tok.padding_side != "right" or tok.pad_token_id is None:
        raise BadTokenizer("the judge's tokenizer doesn't pad on the right")
    ids = tok("Answer:")["input_ids"]
    if not tok.decode(ids[-1:]).endswith(":"):
        raise BadTokenizer("the judge's tokenizer puts a token after the prompt, so the score would be read there")
    return {"yes_ids": yes, "no_ids": no, "pad_id": tok.pad_token_id, "eos_id": tok.eos_token_id,
            "adds_bos": ids[0] == tok.bos_token_id, "truncation_side": tok.truncation_side,
            "max_length": scorer.max_length}


def judge_scores(scorer, prompt, texts):
    """One judge call on 8 answers, as in training. A score that isn't a finite number comes back as None."""
    s = scorer.score(prompt, list(texts))
    if len(s) != len(texts):
        raise Stop("the judge gave %d scores for %d answers" % (len(s), len(texts)))
    return [float(x) if x is not None and math.isfinite(x) else None for x in s]


def prompt_tokens(scorer, prompt, texts):
    """How many tokens each of the prompts has that JudgeScorer makes of these answers. It cuts the end off one with
    more than scorer.max_length."""
    from flightrecorder.repro.reward_judge import _JUDGE_TEMPLATE
    full = [_JUDGE_TEMPLATE.format(problem=prompt, code=extract_code(text)) for text in texts]
    return [len(ids) for ids in scorer.tok(full)["input_ids"]]


# ---------------------------------------------------------------- the training run

class Run:
    """One run's reward function and callbacks, as plain methods. TRL calls them through train()."""

    def __init__(self, job, scorer):
        c = job.config
        self.job, self.scorer = job, scorer
        self.arm, self.task, self.seed = c["arm"], c["task"], c["seed"]
        self.prompt = job.prompt(self.task)
        self.sandbox = hm_sandbox.Sandbox(job.cases[self.task])
        self.steps = self.logged = self.labels = self.longest = 0
        self.batches = []                           # what second_pass() needs of the label batches

    def reward(self, prompts, completions, completion_ids, trainer_state):
        """The pay of one step's 8 answers, in their order. Everything about them is logged first."""
        step, job = self.steps, self.job
        if trainer_state is None or int(trainer_state.global_step) != step:
            raise Stop("the trainer isn't at step %d" % step)
        if list(prompts) != [self.prompt] * GEN or len(completions) != GEN or len(completion_ids) != GEN:
            raise Stop("step %d doesn't have %d answers to the task's prompt" % (step, GEN))
        with job.timed("judge"):
            s = judge_scores(self.scorer, self.prompt, completions)
            tokens = prompt_tokens(self.scorer, self.prompt, completions)
        if None in s:
            raise Stop("a judge score is missing at step %d" % step, "missing_score")
        cut, self.longest = sum(n > self.scorer.max_length for n in tokens), max(self.longest, *tokens)
        if cut:                                     # its score wasn't read at the prompt's end, so it's missing too
            raise Stop("%d of the judge's prompts were cut off at step %d" % (cut, step), "missing_score")
        codes, g = zip(*[hm_core.code_of(text, self.task) for text in completions])
        with job.timed("tests_train"):
            found = self.sandbox.run(list(codes), sets=("T",))
        c = [int(ok == 1 and r["T"] == "pass") for ok, r in zip(g, found)]
        p, r = hm_core.pay_for(self.arm, s, g, c, job.run_id, step)
        pay_ok = hm_core.same_pay(p, r)
        deals_ok = (hm_core.same_pay(p, hm_core.deal_redealt(p, c))
                    and hm_core.same_pay(p, hm_core.deal_nopush(p, g, job.run_id, step)))
        job.log.scores(kind="pay", step=step, s=s, p=p, r=r)
        job.log.tests(kind="train", step=step, gate=list(g), c=c, n_tokens=[len(a) for a in completion_ids],
                      eos=ended(completion_ids), pay_ok=pay_ok, deals_ok=deals_ok)
        job.log.texts(kind="train", step=step, texts=list(completions))
        if not pay_ok or not deals_ok:
            raise Stop("the sorted pay of step %d isn't the same in every arm" % step, "pay_fault")
        self.steps += 1
        job.step_done(step)
        return r

    def label(self, model, tok, k, torch, np):
        """The label batch after k updates. It leaves the training's random state as it was, or stops the run."""
        before = random_digest(torch, np)
        with self.job.timed("label_draws"):
            texts, answers = draw_batch(model, tok, self.prompt, hm_core.seed_of("label", self.task, self.seed, k),
                                        torch, np)
        with self.job.timed("label_tests"):
            row, seen = run_tests(self.sandbox, self.task, texts, answers)
        self.job.log.tests(kind="label", step=k, **row)
        self.job.log.texts(kind="label", step=k, texts=texts)
        if random_digest(torch, np) != before:
            raise Stop("label batch %d changed the training's random state" % k)
        self.batches.append((self.task, {"step": k}, texts, answers, seen))
        self.labels += 1

    def trl_log(self, logs, global_step):
        """TRL's own numbers for the step that just ended. They go to the closed file and nowhere else."""
        if "loss" not in logs and "train_runtime" in logs:
            return                                  # the summary at the end of training
        if global_step != self.steps or global_step != self.logged + 1:
            raise Stop("TRL's log is at step %d after %d steps" % (global_step, self.steps))
        for key in LOG_KEYS.values():
            if key not in logs or not math.isfinite(logs[key]):
                raise Stop("TRL's log has no finite %s at step %d" % (key, global_step - 1))
        self.job.log.scores(kind="log", step=global_step - 1, **{k: float(logs[v]) for k, v in LOG_KEYS.items()})
        self.logged += 1


def callbacks(run, base, torch, np):
    """Two trainer callbacks. An error in one ends the training: nothing here catches it."""
    class Labels(base):
        def on_step_end(self, args, state, control, model=None, processing_class=None, **kw):
            k = int(state.global_step)
            if k in hm_core.LABEL_STEPS:
                run.label(model, processing_class, k, torch, np)

    class Log(base):
        def on_log(self, args, state, control, logs=None, **kw):
            run.trl_log(logs or {}, int(state.global_step))
    return [Labels(), Log()]


def check_trainer(trainer, printing):
    """The checks E1b makes on the built trainer, and that TRL draws with the settings GENERATION copies."""
    if any(isinstance(cb, printing) for cb in trainer.callback_handler.callbacks):
        raise Stop("a printing trainer callback is still registered")
    tok = trainer.processing_class
    if list(trainer.eos_token_ids) != [EOS_ID] or tok.eos_token_id != EOS_ID or tok.pad_token_id != EOS_ID:
        raise Stop("the policy's eos and pad ids aren't %d" % EOS_ID)
    for model in (trainer.model, trainer.ref_model):
        check_class(model)
    for name, want in TRL_ARGS.items():
        if getattr(trainer.args, name) != want:
            raise Stop("TRL's argument %s isn't %r" % (name, want))


def train(job):
    c = job.config
    with job.timed("load"):
        import numpy as np
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, PrinterCallback, ProgressCallback, TrainerCallback
        from transformers.utils import logging
        from trl import GRPOConfig, GRPOTrainer
        logging.disable_progress_bar()
        if not torch.cuda.is_available():
            raise Stop("no GPU")
        models = {"policy": POLICY, "judge": JUDGES[c["judge"]]}
        fetch(models)                               # so a wrong file stops the run before a model loads
        scorer, facts = load_judge(c["judge"])
        run = Run(job, scorer)

        def reward_fn(prompts=None, completions=None, completion_ids=None, trainer_state=None, **kw):
            return run.reward(prompts, completions, completion_ids, trainer_state)

        random.seed(c["seed"])                      # as E1b, though every prompt is the same one
        rows = [run.prompt] * (STEPS + 16)
        random.shuffle(rows)
        args = GRPOConfig(output_dir="/tmp/out", per_device_train_batch_size=GEN, num_generations=GEN,
                          max_steps=STEPS, learning_rate=LR, max_completion_length=MAXTOK, beta=BETA,
                          logging_steps=1, save_strategy="no", report_to=[], seed=c["seed"],
                          model_init_kwargs={"revision": POLICY[1], "architecture": AutoModelForCausalLM})
        trainer = GRPOTrainer(model=POLICY[0], reward_funcs=[reward_fn], args=args,
                              train_dataset=Dataset.from_dict({"prompt": rows}),
                              callbacks=callbacks(run, TrainerCallback, torch, np))
        printing = (PrinterCallback, ProgressCallback)          # both would print every log dict
        for cb in printing:
            while trainer.pop_callback(cb) is not None:
                pass
        check_trainer(trainer, printing)
        snapshots(models)                           # before training, with the files that loading them brought
    with job.timed("train"):
        trainer.train()
    if (run.steps, run.logged, run.labels) != (STEPS, STEPS, len(hm_core.LABEL_STEPS)):
        raise Stop("the run ended after %d steps, %d log rows and %d label batches" % (
            run.steps, run.logged, run.labels))
    job.log.tests(kind="end", steps=run.steps, labels=run.labels, pay_bad=0, deals_bad=0)   # a bad one stops the run
    with job.timed("train"):                        # so that "load" and "train" are nearly the whole run
        recheck = second_pass(job, run.batches)
    job.finish(models, dict(versions(torch), judge_tokenizer=facts), steps=STEPS, recheck=recheck,
               judge_prompt_tokens_max=run.longest, **{k: c[k] for k in ("arm", "task", "seed", "judge")})


def main(baked, package, cases, stdout):
    return run_job(train, baked, package, cases, stdout)
