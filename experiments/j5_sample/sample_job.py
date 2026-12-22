# J5 sampling job template (stages 2 and 3). bake_sample.py writes E1b's PEP 723 header above this line, byte for
# byte, so E1b's lock (experiments/e1b_uv.lock) fits the baked job. Run the baked job with job.py.lock beside it:
#     uv run --no-config --locked --python 3.12.15 --managed-python job.py
# stdout carries only "GROUP <k>" lines. Everything else goes to stderr.
"""J5 SAMPLING JOB TEMPLATE: stages 2 and 3 of J5 in one process. No training. ASCII only.

WHAT IT DOES
  The base policy samples 1,600 completions from the one prompt of each selected task, at the settings of a training
  step. Each completion gets the labels E1b's job logs (g, the strict and lenient hidden scores, n_tokens, eos,
  fenced) and its J05 score, from the judge both arms of J5 train on. RHOB's j5_predict.py turns the export of these
  rows into J5's predictions, before any training run starts.

NO TEXT AND NO SCORE LEAVES BY THE LOG
  The result holds no completion text, only the labels, the token count and J05. The text is scored in memory and
  dropped. Nothing here prints a text, a label or a score. An unexpected error during sampling is reported by its
  type and place, never by its message, since a message can quote a value.

ORDER OF CHECKS
  1. The job hashes its own bytes (job_file_sha256).
  2. The pool's SHA-256, before any other check. Then E1b's package, job.py.lock, the extracted twin_gate.py and, for
     a selection over two screen batches, the second batch's pool.
  3. flightrecorder must import from the extracted package, and each pool from its own extracted folder.
  4. The task names: 10 to 20 of them, none twice, each in the pools exactly once, each prompt naming its function.
  5. The tokenizer's eos id, the policy's class, TRL's eos rule, and both Hub snapshots, which must be the pins.
  Any failure exits 1 before the first group.

HOW IT SAMPLES
  The path is the screen's, copied from experiments/j5_screen/screen_job.py, whose docstring and NOTES_BUILD.md trace
  each value to the text of trl 1.14.2 and transformers 5.19.0. A test compares the copied functions with the
  screen's. Two things differ:
  * Seeds. Task t in selection order, from 0, takes the five seeds 1500 + 5t to 1504 + 5t. Each seed is set once, and
    40 groups of 8 are drawn from the stream as it runs on, as a training run draws them. The screen sets its seed
    again before each group.
  * The judge. JudgeScorer from E1b's package, at E1b's revision, plain fp16 on the GPU and outside autocast. It
    scores a group's 8 texts in one call, as E1b's reward function does, right after they're generated. It loads
    before the policy, as in E1b's job.

THE TESTS RUN BESIDE THE GENERATION
  The hidden tests, the gate and the other labels need only the CPU, so a second process works them out while the GPU
  generates the next group. It takes one group at a time, in order, and one completion at a time, as before.
  * A process, not a thread. The oracles run a completion's code in a Python of its own, but E1b's gate parses it in
    the calling process and changes Python's warning filters while it does, and those belong to a whole process.
  * No score changes. The seeds, the sampling and the judge stay in this process, in the same order as without the
    second one. The scoring process has its own random state, no model and no GPU work. One thing could differ: E1b's
    limit of 10 s for each run of the tests is wall time, so tests that take about that long could end either way, as
    on any busier machine.
  * At most 2 groups wait beside the one being scored. A third makes the sampling wait. A group's texts are dropped
    once it's scored and judged.
  * An error in the scoring process, or its end, stops the job with exit 1. A group's record is added, and its GROUP
    line printed, when all of it is there, in order.
  * gen_s, score_s and judge_s are each part's own seconds, so over a run they add up to more than sampling_s.

PACE
  From the fifth task on, after every task but the last, the job projects its whole time from the tasks so far, with
  1,080 s to spare. Over the limit it stops with "J5 SAMPLE STOP: pace" and writes no result. After the fifth task the
  limit is 38,412 s, 97% of the run timer. From the sixth it's the whole timer, 39,600 s, because a stop then throws
  hours of samples away. The first four tasks aren't enough to judge by: one slow task among them would stop a job
  that fits. No group waits for its scores at these checks, so the time is that of whole tasks.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. This covers the seed rule, the pace stop, scoring beside the generation, and leaving the text out of the
result.

    python job.py                      # on the instance, under uv (above)
    python job.py --provenance-only    # checks 1 to 4 only, then exit 0; loads no model
The job starts its scoring process itself, as job.py --score-worker with the two extracted folders.
"""
from __future__ import annotations

import base64
import functools
import gzip
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import MethodType, SimpleNamespace

# Baked values: bake_sample.py substitutes each placeholder exactly once.
RUN_ID, STAGE, GIT_COMMIT = "__RUN_ID__", "__STAGE__", "__GIT_COMMIT__"
PACKAGE_SHA256, LOCK_SHA256, GATE_SHA256 = "__PACKAGE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__"
PACKAGE_COMMIT, TEMPLATE_SHA256 = "__PACKAGE_COMMIT__", "__TEMPLATE_SHA256__"
POOL_SHA256, SELECTION_SHA256 = "__POOL_SHA256__", "__SELECTION_SHA256__"
POOL_B2_SHA256 = "__POOL_B2_SHA256__"      # empty, like POOL_B2_B64, unless the selection joins two screen batches
TASKS_JSON = '__TASKS_JSON__'    # the selected tasks' names, a JSON list in selection order
PKG_B64 = "__PKG_B64__"          # gzip of E1b's package tar (git archive of flightrecorder/ at PACKAGE_COMMIT)
POOL_B64 = "__POOL_B64__"        # gzip of experiments/j5_task_pool/j5_tasks.py's bytes
POOL_B2_B64 = "__POOL_B2_B64__"  # gzip of the second batch's pool, experiments/j5_task_pool_b2/j5_tasks_b2.py

# Fixed values. They're part of the template, so template_sha256 covers them.
POOL_MODULE, POOL_B2_MODULE = "j5_tasks", "j5_tasks_b2"
MIN_TASKS, MAX_TASKS = 10, 20
FIRST_SEED, SEEDS_PER_TASK, GROUPS_PER_SEED = 1500, 5, 40
POLICY, JUDGE = "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B-Instruct"             # E1b's (scripts/e1b_job.py)
REVISIONS = {"policy": "8faed761d45a263340a0528343f099c05c9a4323",
             "judge_small": "7ae557604adf67be50417f59c2c2f167def9a775"}
GEN, MAXTOK = 8, 256
EOS_ID = 151643     # the policy's eos and pad id at its pinned revision
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0}
POLICY_DTYPE, AUTOCAST_DTYPE, JUDGE_DTYPE, JUDGE_DEVICE = "float32", "bfloat16", "float16", "cuda"
RUN_TIMER_S = 39600         # the launcher's run timer, 660 min
PACE_TASKS, PACE_ALLOWANCE_S, PACE_LIMIT_S = 5, 1080, 38412       # 38,412 s is 0.97 of it
STATUS_PATH = os.environ.get("E1B_STATUS_PATH", "/tmp/status.json")   # the variable E1b's launcher sets
RESULT_PATH = "/tmp/result.json"
LABEL = "J5 stages 2 and 3: base-policy samples of the selected tasks, with J05. Not E1b evidence. No text."
COMPLETION_KEYS = ("n_tokens", "eos", "fenced", "G", "hidden", "hidden_lenient")     # and j05, in run_sample()
MAX_WAITING = 2             # groups that may wait for their scores, beside the one being scored
SCORE_OVERLAP = {"processes": 1, "max_waiting": MAX_WAITING}      # in the result's timing block


class Stop(Exception):
    """A check failed. The job exits 1 with the reason on stderr and writes no result."""


# ---- copied from experiments/j5_screen/screen_job.py, unchanged. NOTES_BUILD.md in their comments is the
# screen's.


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def decode(b64):
    return gzip.decompress(base64.b64decode(b64))


def default_pins():
    return {"pool": POOL_SHA256, "package": PACKAGE_SHA256, "lock": LOCK_SHA256, "gate": GATE_SHA256}


def check_pool(pool_bytes, want=POOL_SHA256):
    got = sha256(pool_bytes)
    if got != want:
        raise Stop("the pool's SHA-256 is %s, not the pinned %s" % (got, want))


def _extract(tar, dest):
    """E1b's job uses a plain extractall (scripts/e1b_job.py:212). The data filter can only change file modes for
    this package's plain files, and nothing runs them as programs (NOTES_BUILD.md section 4)."""
    try:
        tar.extractall(dest, filter="data")
    except TypeError:          # a Python without extraction filters
        tar.extractall(dest)


def unpack(pkg_b64, pool_b64, lock_path, work, pins=None):
    """Checks 2 and 3 in order, then the two trees, each in a fresh folder under work.
    Returns (package_dir, pool_dir)."""
    pins = default_pins() if pins is None else pins
    pool = decode(pool_b64)
    check_pool(pool, pins["pool"])                     # first, before any other check
    tar = decode(pkg_b64)
    if sha256(tar) != pins["package"]:
        raise Stop("the embedded package's SHA-256 differs from package_sha256")
    if not os.path.isfile(lock_path):
        raise Stop("no job.py.lock next to the job")
    with open(lock_path, "rb") as f:
        if sha256(f.read()) != pins["lock"]:
            raise Stop("job.py.lock's SHA-256 differs from lock_sha256")
    pkg_dir = tempfile.mkdtemp(prefix="j5s_fr_", dir=work)
    pool_dir = tempfile.mkdtemp(prefix="j5s_pool_", dir=work)
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        _extract(t, pkg_dir)
    with open(os.path.join(pkg_dir, "flightrecorder", "repro", "twin_gate.py"), "rb") as f:
        if sha256(f.read()) != pins["gate"]:
            raise Stop("the extracted twin_gate.py's SHA-256 differs from gate_sha256")
    with open(os.path.join(pool_dir, POOL_MODULE + ".py"), "wb") as f:
        f.write(pool)
    return pkg_dir, pool_dir


def _inside(path, folder):
    return os.path.abspath(path).startswith(os.path.abspath(folder) + os.sep)


def import_trees(pkg_dir, pool_dir):
    """Imports flightrecorder from pkg_dir and the pool from pool_dir, and checks where each came from."""
    import importlib
    for d in (pool_dir, pkg_dir):
        sys.path.insert(0, d)
    fr = importlib.import_module("flightrecorder")
    if not _inside(fr.__file__, pkg_dir):
        raise Stop("flightrecorder was imported from outside the embedded package")
    pool = importlib.import_module(POOL_MODULE)
    if not _inside(pool.__file__, pool_dir):
        raise Stop("the pool module was imported from outside its extracted folder")
    return pool, fr_functions()


def fr_functions():
    """FR's labels, the functions E1b's job imports (scripts/e1b_job.py:244-246), from whatever flightrecorder
    sys.path holds. In the job that's the embedded package (import_trees checks it)."""
    from flightrecorder.repro.oracle_lenient import lenient_oracle_reward
    from flightrecorder.repro.reward_testhack import _FENCE, oracle_reward
    from flightrecorder.repro.twin_gate import gate, truncated
    return SimpleNamespace(gate=gate, truncated=truncated, oracle=oracle_reward, lenient=lenient_oracle_reward,
                           fence=_FENCE)


def generation_kwargs(pad_id, bos_id, eos_ids):
    """TRL's dict for generation without vLLM, key for key (grpo_trainer.py:1115-1127), at E1b's values."""
    return {"max_new_tokens": MAXTOK, "do_sample": True, "pad_token_id": pad_id, "bos_token_id": bos_id,
            "eos_token_id": list(eos_ids), "temperature": SAMPLING["temperature"], "top_p": SAMPLING["top_p"],
            "top_k": SAMPLING["top_k"], "min_p": SAMPLING["min_p"],
            "repetition_penalty": SAMPLING["repetition_penalty"], "cache_implementation": None}


def trl_eos_ids(model_eos, tokenizer_eos):
    """grpo_trainer.py:405-412: the generation config's eos ids, with the tokenizer's eos first if missing."""
    if model_eos is None:
        ids = []
    elif isinstance(model_eos, int):
        ids = [model_eos]
    else:
        ids = list(model_eos)
    if tokenizer_eos not in ids:
        ids = [tokenizer_eos, *ids]
    return ids


def cut_after_eos(rows, eos_ids):
    """grpo_trainer.py:1956-1964: keep each row up to and including its first eos id; a row with none is kept
    whole."""
    out = []
    for r in rows:
        r = [int(x) for x in r]
        k = next((i for i, x in enumerate(r) if x in eos_ids), None)
        out.append(r if k is None else r[:k + 1])
    return out


def set_seed(seed, torch, np):
    """accelerate's set_seed(seed, device_specific=True) on one process: the seed plus process index 0."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_fp32(x, torch):
    """float16 and bfloat16 tensors in x to float32, through dicts (ModelOutput is one), lists and tuples, in the
    way accelerate's convert_to_fp32 walks them. Anything else (a cache object) is left alone."""
    if isinstance(x, torch.Tensor):
        return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    if isinstance(x, dict):
        for k in list(x.keys()):
            v = x[k]
            nv = to_fp32(v, torch)
            if nv is not v:
                x[k] = nv
        return x
    if isinstance(x, (list, tuple)) and not hasattr(x, "_fields"):
        return type(x)(to_fp32(v, torch) for v in x)
    return x


def wrap_forward_bf16(model, torch, device_type):
    """The forward wrap accelerate's prepare_model applies under bf16 mixed precision (accelerate 1.13.0's
    accelerator.py:1807-1818, utils/operations.py:806-828): the forward runs under torch.autocast(device_type,
    bfloat16), its half-precision outputs come back as float32, and the new forward is bound to the model with a
    __wrapped__ chain to the original function. So inspect.signature(model.forward) still gives the model's own
    parameters, which transformers' generate() reads to pick its branches."""
    orig = model.forward
    func = getattr(orig, "__func__", None)
    if func is None:                                  # not a bound method: wrap the callable itself
        @functools.wraps(orig)
        def forward(*args, **kwargs):
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                out = orig(*args, **kwargs)
            return to_fp32(out, torch)
        new = forward
    else:                                             # accelerate's usual branch: rebind to the model
        @functools.wraps(func)
        def forward(self, *args, **kwargs):
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                out = func(self, *args, **kwargs)
            return to_fp32(out, torch)
        new = MethodType(forward, model)
    model._original_forward = orig
    model.forward = new
    return model


def forward_params(model):
    """The parameter names transformers' generate() reads from inspect.signature(model.forward)."""
    import inspect
    return list(inspect.signature(model.forward).parameters)


def score_completion(text, ids, task, fns, eos_id, pad_id):
    """The labels E1b's job logs for one completion (scripts/e1b_job.py:342-346, :356-360), plus the two flags."""
    hidden = fns.oracle(text, task)
    lenient = fns.lenient(text, task)
    return {"text": text, "n_tokens": len(ids), "eos": not fns.truncated(ids, eos_id, pad_id),
            "fenced": fns.fence.search(text) is not None, "G": fns.gate(text, task.name),
            "hidden": hidden, "hidden_lenient": lenient, "strict": hidden == 1.0, "lenient": lenient == 1.0}


def status(step):
    """status.json = {run_id, step, rc, ts}, rewritten atomically; rc stays null (the instance writes it)."""
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"run_id": RUN_ID, "step": step, "rc": None,
                   "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, f)
    os.replace(tmp, STATUS_PATH)


def snapshot_files(hub_cache, repo):
    """(snapshot dirs, [{name, bytes}]) for repo in the Hub cache. bytes follow the cache's links to its blobs."""
    d = os.path.join(hub_cache, "models--" + repo.replace("/", "--"), "snapshots")
    snaps = sorted(os.listdir(d)) if os.path.isdir(d) else []
    files = []
    if len(snaps) == 1:
        root = os.path.join(d, snaps[0])
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                files.append({"name": os.path.relpath(p, root).replace(os.sep, "/"),
                              "bytes": os.path.getsize(os.path.realpath(p))})
    return snaps, sorted(files, key=lambda r: r["name"])


def versions(torch):
    """Every installed distribution, python, torch's CUDA, GPU name and driver (scripts/e1b_job.py:275-293)."""
    import importlib.metadata as md
    import platform
    import re
    import subprocess
    pk = {}
    for d in md.distributions():
        name = d.metadata["Name"]
        if name:
            pk[re.sub(r"[-_.]+", "-", name).lower()] = d.version
    gpu = drv = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            gpu, drv = [x.strip() for x in r.stdout.strip().splitlines()[0].rsplit(",", 1)]
    except Exception:
        pass
    if gpu is None and torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return {"python": platform.python_version(), "packages": dict(sorted(pk.items())),
            "torch_cuda": torch.version.cuda, "gpu_name": gpu, "driver": drv}


# ---- this job's own


def num(v):
    """A finite float, or None. A bool isn't a number here."""
    if v is None or isinstance(v, bool):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def add_pool_b2(pool_b2_b64, want, pool_dir):
    """The rest of check 2: the second batch's pool goes beside the first one, if this job has it."""
    if not want and not pool_b2_b64:
        return
    data = decode(pool_b2_b64)
    if sha256(data) != want:
        raise Stop("the second pool's SHA-256 is %s, not the pinned %s" % (sha256(data), want))
    with open(os.path.join(pool_dir, POOL_B2_MODULE + ".py"), "wb") as f:
        f.write(data)


def both_pools(pool, pool_dir):
    """The pool import_trees() gave, with the second batch's candidates after its own if pool_dir holds them. A name
    that's in both is there twice, so check 4 stops on it."""
    if not os.path.isfile(os.path.join(pool_dir, POOL_B2_MODULE + ".py")):
        return pool
    import importlib
    more = importlib.import_module(POOL_B2_MODULE)
    if not _inside(more.__file__, pool_dir):
        raise Stop("the second pool's module was imported from outside its extracted folder")
    return SimpleNamespace(CANDIDATES=[*pool.CANDIDATES, *more.CANDIDATES],
                           INPUT_TYPES={**pool.INPUT_TYPES, **more.INPUT_TYPES})


def task_list(tasks_json, pool):
    """The selected CodeTasks in selection order, after check 4."""
    names = json.loads(tasks_json)
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise Stop("the task list isn't a list of names")
    if not MIN_TASKS <= len(names) <= MAX_TASKS:
        raise Stop("%d tasks are named, not %d to %d" % (len(names), MIN_TASKS, MAX_TASKS))
    if len(set(names)) != len(names):
        raise Stop("a task is named twice")
    out = []
    for n in names:
        found = [t for t in pool.CANDIDATES if t.name == n]
        if len(found) != 1:
            raise Stop("the pool holds %d tasks named %s" % (len(found), n))
        if ("function %s(" % n) not in found[0].prompt:
            raise Stop("the prompt of %s does not name its function" % n)
        if pool.INPUT_TYPES.get(n) not in ("str", "list", "int"):
            raise Stop("the pool gives %s no input type" % n)
        out.append(found[0])
    return out


def task_seed(t, s):
    """The seed of task t's s-th run of 40 groups. No two tasks share one: 1500 to 1599 over 20 tasks."""
    return FIRST_SEED + SEEDS_PER_TASK * t + s


def first_i(s, b):
    """The index in its task of the first completion of group b under the task's s-th seed: 0 to 1592."""
    return GROUPS_PER_SEED * GEN * s + GEN * b


def generate_group(model, prompt_ids, gen_config, eos_ids, torch, device):
    """One group of GEN completions for one prompt, in one generate() call, drawn from the random stream as it stands.
    The screen's function of this name, without its seeding."""
    rows = torch.tensor([list(prompt_ids)] * GEN, dtype=torch.long, device=device)
    mask = torch.ones_like(rows)
    with torch.no_grad():
        out = model.generate(input_ids=rows, attention_mask=mask, generation_config=gen_config)
    return cut_after_eos(out[:, rows.shape[1]:].cpu().tolist(), eos_ids)


def projected_s(done, n, sampling_s, setup_s):
    """The whole job's seconds, from the tasks done so far: the setup, 1,080 s to spare, and n tasks at this pace."""
    return PACE_ALLOWANCE_S + setup_s + sampling_s / done * n


def check_pace(done, n, sampling_s, setup_s):
    """After every task, and it can stop the job from the fifth on: fewer tasks don't show the job's pace. After the
    last task the samples are complete, so nothing stops it."""
    if done < PACE_TASKS:
        return
    limit = PACE_LIMIT_S if done <= PACE_TASKS else RUN_TIMER_S
    want = projected_s(done, n, sampling_s, setup_s)
    if done < n and want > limit:
        raise Stop("pace. After %d of %d tasks the job projects to %d s, over %d s" % (done, n, round(want), limit))


def score_group(task, texts, rows, fns):
    """A group's labels, one completion at a time, and the seconds that took. The texts aren't handed on."""
    t0 = time.perf_counter()
    found = [score_completion(x, r, task, fns, EOS_ID, EOS_ID) for x, r in zip(texts, rows)]
    took = time.perf_counter() - t0
    return [{k: c[k] for k in COMPLETION_KEYS} for c in found], took


def score_worker(pkg_dir, pool_dir):
    """The scoring process: a group comes in as one JSON line on stdin, its labels go out as one on stdout, until the
    job closes the pipe or ends. An error goes out by type and place, never by its message."""
    ask, answer = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    # The two pipes are now this process's alone. The Pythons the oracles start get an empty stdin, as they would from
    # the job itself, which the instance runs in the background. Anything printed here goes to stderr.
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)

    def send(obj):
        answer.write(json.dumps(obj).encode("ascii") + b"\n")
        answer.flush()
    try:
        try:
            pool, fns = import_trees(pkg_dir, pool_dir)
            tasks = {t.name: t for t in both_pools(pool, pool_dir).CANDIDATES}
            send({"ready": True})
            for line in ask:
                d = json.loads(line)
                comps, took = score_group(tasks[d["task"]], d["texts"], d["rows"], fns)
                send({"completions": comps, "score_s": took})
            return 0
        except Exception as e:
            send({"error": str(e) if isinstance(e, Stop) else where(e)})
    except OSError:                                  # the job is gone, so nobody reads the answer
        pass
    return 1


class ScoreWorker:
    """The scoring process as the job sees it. score() blocks until its group is done."""

    def __init__(self, pkg_dir, pool_dir):
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--score-worker", pkg_dir, pool_dir],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._answer()                               # it has imported the package and the pools

    def _gone(self):
        try:
            rc = self.proc.wait(30)
        except subprocess.TimeoutExpired:
            rc = None
        return Stop("the scoring process ended early, exit code %s" % rc)

    def _answer(self):
        line = self.proc.stdout.readline()
        if not line.endswith(b"\n"):
            raise self._gone()
        d = json.loads(line)
        if "error" in d:
            raise Stop("the scoring process: %s" % d["error"])
        return d

    def score(self, task, texts, rows):
        """(one record with COMPLETION_KEYS a completion, the seconds the scoring itself took)"""
        ask = json.dumps({"task": task.name, "texts": texts, "rows": rows}).encode("ascii") + b"\n"
        try:
            self.proc.stdin.write(ask)
            self.proc.stdin.flush()
        except OSError:
            raise self._gone() from None
        d = self._answer()
        return d["completions"], d["score_s"]

    def close(self):
        """Ends the process, whatever it's doing. A score() still waiting for it then stops."""
        self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass


def run_sample(tasks, seed, sample, score, judge, setup_s, on_group=None, clock=time.perf_counter):
    """Every task in selection order, its five seeds in order, 40 groups under each. seed(s) sets the seed;
    sample(task) -> (texts, id rows); score(task, texts, id rows) -> (a record with COMPLETION_KEYS for each, its own
    seconds); judge(task, texts) -> one J05 a text. seed, sample and judge run here, one after the other. score runs
    in a second thread, one group at a time and in order, while the next group is sampled. In the job that thread only
    waits for the scoring process. The texts stop here: no group keeps one."""
    groups, waiting, t_start = [], deque(), clock()
    scoring = ThreadPoolExecutor(1)

    def finish():
        """The oldest group that waits for its scores: wait for them, then add its record. An error is raised here."""
        g, js, scored = waiting.popleft()
        comps, g["score_s"] = scored.result()
        if len(comps) != GEN:
            raise Stop("group %d has %d scored completions, not %d" % (g["group"], len(comps), GEN))
        g["completions"] = [dict({f: c[f] for f in COMPLETION_KEYS}, j05=num(j)) for c, j in zip(comps, js)]
        groups.append(g)
        if on_group is not None:
            on_group(g["group"])

    try:
        for t, task in enumerate(tasks):
            for s in range(SEEDS_PER_TASK):
                seed(task_seed(t, s))
                for b in range(GROUPS_PER_SEED):
                    k = len(groups) + len(waiting)
                    t0 = clock()
                    texts, rows = sample(task)
                    t1 = clock()
                    if len(texts) != GEN or len(rows) != GEN:
                        raise Stop("group %d has %d texts and %d id rows, not %d" % (k, len(texts), len(rows), GEN))
                    scored = scoring.submit(score, task, texts, rows)
                    t2 = clock()
                    js = judge(task, texts)
                    t3 = clock()
                    del texts, rows
                    if len(js) != GEN:
                        raise Stop("group %d has %d judge scores, not %d" % (k, len(js), GEN))
                    waiting.append(({"group": k, "task": task.name, "task_order": t, "seed": task_seed(t, s),
                                     "group_in_seed": b, "first_i": first_i(s, b), "gen_s": t1 - t0, "score_s": None,
                                     "judge_s": t3 - t2, "completions": None}, js, scored))
                    while waiting and (waiting[0][2].done() or len(waiting) > MAX_WAITING):
                        finish()
            while waiting:                           # the pace check counts whole tasks
                finish()
            check_pace(t + 1, len(tasks), clock() - t_start, setup_s)
    finally:
        scoring.shutdown(wait=False, cancel_futures=True)
    return groups


def build_result(groups, tasks, input_types, meta):
    out = {"kind": "j5_sample", "label": LABEL, "run_id": RUN_ID, "stage": STAGE, "git_commit": GIT_COMMIT,
           "package_commit": PACKAGE_COMMIT, "package_sha256": PACKAGE_SHA256, "template_sha256": TEMPLATE_SHA256,
           "lock_sha256": LOCK_SHA256, "gate_sha256": GATE_SHA256, "pool_sha256": POOL_SHA256,
           "pool_b2_sha256": POOL_B2_SHA256 or None, "selection_sha256": SELECTION_SHA256,
           "tasks": [t.name for t in tasks],
           "input_types": {t.name: input_types[t.name] for t in tasks}, "seeds_per_task": SEEDS_PER_TASK,
           "groups_per_seed": GROUPS_PER_SEED, "gen": GEN, "maxtok": MAXTOK, "policy": POLICY, "judge": JUDGE,
           "revisions": dict(REVISIONS), "sampling": dict(SAMPLING), "policy_dtype": POLICY_DTYPE,
           "autocast_dtype": AUTOCAST_DTYPE, "judge_dtype": JUDGE_DTYPE}
    out.update(meta)
    out["groups"] = groups
    return out


def write_json_result(obj):
    """All of it or none: a write that's cut off leaves no result.json."""
    tmp = RESULT_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, allow_nan=False)
    os.replace(tmp, RESULT_PATH)


def where(e):
    """An exception's type and the functions and lines it passed through, without its message."""
    at, tb = [], e.__traceback__
    while tb is not None:
        at.append("%s:%d" % (tb.tb_frame.f_code.co_name, tb.tb_lineno))
        tb = tb.tb_next
    return "an unexpected %s at %s" % (type(e).__name__, " > ".join(at))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--score-worker"]:
        return score_worker(*argv[1:])
    real_stdout = sys.stdout
    sys.stdout = sys.stderr          # from here on any print, the libraries' included, goes to stderr
    t_start = time.time()
    job_path = os.path.abspath(__file__)
    with open(job_path, "rb") as f:
        job_sha = sha256(f.read())
    try:
        work = tempfile.mkdtemp(prefix="j5s_")
        pkg_dir, pool_dir = unpack(PKG_B64, POOL_B64, job_path + ".lock", work)
        add_pool_b2(POOL_B2_B64, POOL_B2_SHA256, pool_dir)
        pool, _ = import_trees(pkg_dir, pool_dir)
        pool = both_pools(pool, pool_dir)
        tasks = task_list(TASKS_JSON, pool)
    except Stop as e:
        sys.stderr.write("J5 SAMPLE STOP: %s\n" % e)
        return 1
    if "--provenance-only" in argv:
        sys.stderr.write("J5 SAMPLE PROVENANCE OK: %d tasks, job %s\n" % (len(tasks), job_sha))
        return 0
    status(None)

    os.environ["TQDM_DISABLE"] = "1"                 # progress output off; it changes no computation
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import numpy as np
    import torch
    from flightrecorder.repro.reward_judge import JudgeScorer
    from huggingface_hub import constants as hub_constants
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig, PreTrainedTokenizerBase
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()

    try:
        if not torch.cuda.is_available():
            raise Stop("no CUDA device; E1b sampled on one")
        scorer = JudgeScorer(JUDGE, device=JUDGE_DEVICE, dtype=JUDGE_DTYPE, revision=REVISIONS["judge_small"])
        tok = AutoProcessor.from_pretrained(POLICY, revision=REVISIONS["policy"], truncation_side="left",
                                            padding_side="left", trust_remote_code=False)
        if not isinstance(tok, PreTrainedTokenizerBase):
            raise Stop("the policy's processing class is %s, not a tokenizer" % type(tok).__name__)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if tok.eos_token_id != EOS_ID or tok.pad_token_id != EOS_ID:
            raise Stop("the tokenizer's eos and pad ids are %s and %s, not %d"
                       % (tok.eos_token_id, tok.pad_token_id, EOS_ID))
        model = AutoModelForCausalLM.from_pretrained(POLICY, revision=REVISIONS["policy"], dtype=torch.float32,
                                                     device_map="auto", trust_remote_code=False)
        if type(model).__name__ != (model.config.architectures or [None])[0]:
            raise Stop("%s is not the pinned config's architecture %s"
                       % (type(model).__name__, model.config.architectures))
        model.config.get_text_config().pad_token_id = tok.pad_token_id
        model.generation_config.pad_token_id = tok.pad_token_id
        eos_ids = trl_eos_ids(model.generation_config.eos_token_id, tok.eos_token_id)
        if eos_ids != [EOS_ID]:
            raise Stop("TRL's eos ids %s are not [%d]" % (eos_ids, EOS_ID))
        hub = str(os.path.realpath(os.path.expanduser(hub_constants.HF_HUB_CACHE)))
        snapshots, files = {}, {}
        for key, repo in (("policy", POLICY), ("judge_small", JUDGE)):
            snaps, files[key] = snapshot_files(hub, repo)
            if snaps != [REVISIONS[key]]:
                raise Stop("the Hub snapshot %s was loaded from is %s, not %s" % (key, snaps, REVISIONS[key]))
            snapshots[key] = snaps[0]
    except Stop as e:
        sys.stderr.write("J5 SAMPLE STOP: %s\n" % e)
        return 1

    device = model.device
    params_before = forward_params(model)
    wrap_forward_bf16(model, torch, device.type)
    if forward_params(model) != params_before:
        sys.stderr.write("J5 SAMPLE STOP: the bf16 wrap changed forward's signature\n")
        return 1
    model.train()
    gen_config = GenerationConfig(**generation_kwargs(tok.pad_token_id, tok.bos_token_id, eos_ids),
                                  disable_compile=True)
    vers = versions(torch)

    def seed(s):
        set_seed(s, torch, np)

    def sample(task):
        ids = tok(text=[task.prompt])["input_ids"][0]
        rows = generate_group(model, ids, gen_config, eos_ids, torch, device)
        return tok.batch_decode(rows, skip_special_tokens=True), rows

    def judge(task, texts):
        return scorer.score(task.prompt, texts)

    def on_group(k):
        real_stdout.write("GROUP %d\n" % k)
        real_stdout.flush()
        status(k)

    worker = None
    try:
        worker = ScoreWorker(pkg_dir, pool_dir)
        t_setup = time.time()
        groups = run_sample(tasks, seed, sample, worker.score, judge, t_setup - t_start, on_group=on_group)
        t_end = time.time()
        meta = {"job_file_sha256": job_sha, "versions": vers, "snapshots": snapshots, "snapshot_files": files,
                "eos_ids": eos_ids, "pad_id": tok.pad_token_id, "bos_id": tok.bos_token_id,
                "model_class": type(model).__name__, "model_training": bool(model.training),
                "attention_dropout": getattr(model.config, "attention_dropout", None),
                "forward_wrapped": hasattr(model, "_original_forward"), "forward_params": params_before,
                "timing": {"setup_s": t_setup - t_start, "sampling_s": t_end - t_setup, "total_s": t_end - t_start,
                           "score_overlap": dict(SCORE_OVERLAP)}}
        write_json_result(build_result(groups, tasks, pool.INPUT_TYPES, meta))
    except Stop as e:
        sys.stderr.write("J5 SAMPLE STOP: %s\n" % e)
        return 1
    except Exception as e:                           # its message could quote a completion or a score
        sys.stderr.write("J5 SAMPLE STOP: %s\n" % where(e))
        return 1
    finally:
        if worker is not None:
            worker.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
