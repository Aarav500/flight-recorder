# J5 screen job template. bake_screen.py writes E1b's PEP 723 header above this line, byte for byte, so E1b's lock
# (experiments/e1b_uv.lock) fits the baked job. Run the baked job with uv 0.12.23 and job.py.lock beside it:
#     uv run --no-config --locked --python 3.12.15 --managed-python job.py
# stdout carries only "GROUP <k>" lines. Everything else goes to stderr.
"""J5 SCREEN JOB TEMPLATE, BATCH 2. Sampling only: no training, no judge, no reward. ASCII only.
It's batch 1's frozen experiments/j5_screen/screen_job.py with the lines diffcheck.py lists changed. NOTES_BUILD.md
and COST.md, where this file names them, are in that folder.

WHAT IT DOES (FR's R15 task rule, steps 2(v) and 4)
  The base policy at E1b's revision samples 8 groups of 8 completions for each of the 24 candidates in the pool,
  1,536 in all, one group per seed in SEEDS. Each completion gets g, the strict hidden score (strict = hidden ==
  1.0), the lenient hidden score, n_tokens and eos, from FR's own functions, called as E1b's job calls them
  (scripts/e1b_job.py:341-347, :356-360). No judge is loaded and no reward is computed. eligibility.py reads the
  result and applies the rule's four bands and the selection.

ORDER OF CHECKS
  1. The job hashes its own bytes (job_file_sha256, measured, as E1b's job does).
  2. The pool: the embedded j5_tasks_b2.py must have SHA-256 POOL_SHA256. This is the first check, before any other
     check, any import of the pool and any load.
  3. E1b's package (package_sha256), job.py.lock (lock_sha256) and the extracted twin_gate.py (gate_sha256), as in
     E1b's job (scripts/e1b_job.py:204-217).
  4. flightrecorder must import from the extracted package and j5_tasks_b2 from its own extracted folder. The pool
     must hold 24 candidates with unique names, each prompt naming "function <name>(" and each with a reference.
  5. The tokenizer's eos id must be EOS_ID (151643 at the pinned revision).
  6. Check (v), on the instance, as a recorded gate (FR's notes, R19 Q2): each fenced reference must fit in MAXTOK
     policy tokens. Every candidate's counts go to stderr as one "J5 SCREEN CHECK_V" JSON line. If any candidate
     fails, the job writes a stop record (kind "j5_screen_stop", with the counts) to RESULT_PATH and stops before
     the policy loads. Nothing is dropped and nothing is sampled.
  7. After the policy loads: its class is the one its pinned config names, TRL's eos rule gives exactly [EOS_ID],
     and the Hub cache holds exactly the pinned snapshot (E1b's checks, scripts/e1b_job.py:433-445).
  Any failure exits 1 before the first group, with the reason on stderr.

HOW IT SAMPLES (the GRPO training path of trl 1.14.2 and transformers 5.19.0, without importing trl)
  * Policy: AutoModelForCausalLM.from_pretrained(POLICY, revision, dtype float32, device_map "auto",
    trust_remote_code False), what trl's create_model_from_path does with E1b's model_init_kwargs
    (trl/trainer/utils.py:1292-1320; scripts/e1b_job.py:419-422).
  * Tokenizer: AutoProcessor.from_pretrained(POLICY, revision, truncation_side "left", padding_side "left",
    trust_remote_code False) (trl/trainer/grpo_trainer.py:373-379). A missing pad token becomes the eos token
    (:396-397). The pad id is copied into the model's text config and generation config (:401-402).
  * eos ids: the generation config's eos ids, with the tokenizer's eos put first if missing (:405-412).
  * Prompt: the raw prompt, tokenized as processing_class(text=[prompt])["input_ids"], with no chat template
    (:1853), the prompt E1b's job builds (scripts/e1b_job.py:261-272).
  * One group: the prompt ids repeated in 8 rows with an all-ones attention mask (:1906-1910), generated in one
    generate() call under torch.no_grad() with TRL's own GenerationConfig: max_new_tokens 256, do_sample True,
    pad, bos and eos ids, temperature 1.0, top_p 1.0, top_k 0, min_p None, repetition_penalty 1.0,
    cache_implementation None, disable_compile True (:1115-1130; GRPOConfig defaults, trl/trainer/grpo_config.py:
    527-579; E1b sets only max_completion_length, scripts/e1b_job.py:258, :419-422). transformers adds no
    temperature, top-k or top-p warper at these values (transformers/generation/utils.py:1590-1601).
  * Each row is cut after its first eos id, the eos kept (:1956-1964), and decoded with skip_special_tokens True
    (:2310). n_tokens is the cut row's length and eos is not twin_gate.truncated(row, eos, pad), as in E1b.
  * Seed: before each group, random, numpy and torch (CPU and every CUDA device) are seeded with the group's seed,
    what accelerate's set_seed(seed, device_specific=True) does on one process. GRPOTrainer calls it once at init
    (:1076) and draws more random numbers before it generates, so the screen's group for seed s has the same
    distribution as a GRPO run's step-0 group, not the same samples (NOTES_BUILD.md section 4).
  * Precision: the weights stay float32 and the forward runs under torch.autocast(cuda, bfloat16) with its float16
    and bfloat16 outputs cast back to float32. That's what accelerate's prepare_model does to a model under bf16
    mixed precision (accelerate 1.13.0's accelerator.py:1807-1818, read as text). The locked 1.15.0 has the same
    wrap, at :1824-1835 (its source at tag v1.15.0, read as text on 2026-12-22; the locked wheel wasn't opened).
    As there, the new forward is bound to the model and keeps a __wrapped__ chain to the original, so
    inspect.signature(model.forward) still shows the model's own parameters and generate() takes the same
    branches (logits_to_keep, position_ids, the all-ones mask; generation/utils.py:2322-2327, :2813, :2867-2881,
    :2929-2930). TRL turns bf16 on (experiments/fr_logging_v2/TRL_FACTS_1218.md Q17) and the Trainer prepares the
    model before step 0 (transformers/trainer.py:1742-1751). The sampler casts logits to float32 itself
    (generation/utils.py:3222).
  * The model is in train mode, as during GRPO training. Gradient checkpointing is never on: TRL turns it off
    for generation (trl/models/utils.py:132-151).
  NOTES_BUILD.md lists every known difference from E1b's training path.

OUTPUT
  RESULT_PATH holds one JSON object: provenance, versions, the pinned snapshot's files and sizes, check_v, timing
  and 192 groups (candidate, seed, gen_s, score_s and 8 completions with text, n_tokens, eos, fenced, G, hidden,
  hidden_lenient, strict and lenient). After a check (v) stop it holds the stop record instead. status.json holds
  {run_id, step, rc, ts}, as E1b's does, with step the last group done. No completion text, score or rate is
  printed. RESULT_PATH and STATUS_PATH are the instance paths E1b's job uses (scripts/e1b_job.py:180-181).

    python job.py                      # on the instance, under uv (above)
    python job.py --provenance-only    # checks 1 to 4 only, then exit 0; loads no model (for the tests)
"""
from __future__ import annotations

import base64
import functools
import gzip
import hashlib
import io
import json
import os
import random
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from types import MethodType, SimpleNamespace

# Baked values: bake_screen.py substitutes each placeholder exactly once.
RUN_ID, STAGE, GIT_COMMIT = "__RUN_ID__", "__STAGE__", "__GIT_COMMIT__"
PACKAGE_SHA256, LOCK_SHA256, GATE_SHA256 = "__PACKAGE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__"
TEMPLATE_SHA256 = "__TEMPLATE_SHA256__"
PKG_B64 = "__PKG_B64__"      # gzip of E1b's package tar (git archive of flightrecorder/ at E1b's package commit)
POOL_B64 = "__POOL_B64__"    # gzip of experiments/j5_task_pool_b2/j5_tasks_b2.py's bytes

# Fixed values. They're part of the template, so template_sha256 covers them.
# The second pool's LF SHA-256, 64 hex digits, and the pin's only place in the code. It's filled in once, before the
# freeze and after the pool is committed. Until then the bake, the dry run and --submit refuse.
POOL_SHA256 = "ca9d492cdba71ff82decedcd4effd2919062fd444f7f192c6b98b9d42bd036a8"
POOL_MODULE = "j5_tasks_b2"
N_CANDIDATES = 24
SEEDS = (1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407)
POLICY = "Qwen/Qwen2.5-1.5B"
POLICY_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"     # E1b's pin (scripts/e1b_job.py:254)
GEN, MAXTOK = 8, 256                                              # scripts/e1b_job.py:258
EOS_ID = 151643     # eos and pad at the pinned revision (scripts/e1b_job.py:60-61; experiments/e1b_hub_recheck.txt)
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0}
POLICY_DTYPE, AUTOCAST_DTYPE = "float32", "bfloat16"
STATUS_PATH = os.environ.get("E1B_STATUS_PATH", "/tmp/status.json")   # the variable E1b's launcher sets
RESULT_PATH = "/tmp/result.json"
LABEL = "J5 screen: base-policy samples for task selection. Not E1b evidence. No judge score."


class Stop(Exception):
    """A check failed. The job exits 1 before the first group, with the reason on stderr."""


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


def candidate_list(pool):
    """The 24 CodeTasks in CANDIDATES order, after the shape checks of check 4."""
    cands = list(pool.CANDIDATES)
    names = [t.name for t in cands]
    why = []
    if len(cands) != N_CANDIDATES:
        why.append("the pool holds %d candidates, not %d" % (len(cands), N_CANDIDATES))
    if len(set(names)) != len(names):
        why.append("candidate names repeat")
    for t in cands:
        if ("function %s(" % t.name) not in t.prompt:
            why.append("the prompt of %s does not name its function" % t.name)
        if t.name not in pool.REFERENCES:
            why.append("%s has no reference" % t.name)
    if why:
        raise Stop("; ".join(why))
    return cands


def fenced(src):
    """The fenced reference, as the pool's own self-check builds it."""
    return "```python\n" + src + "```"


def fit_check(cands, references, count_alone, count_after_prompt, maxtok=MAXTOK):
    """Check (v). n_alone counts the fenced reference's tokens on its own, with no special tokens. n_after_prompt
    counts the tokens it adds after the prompt when it follows a newline. n is the larger; pass is n <= maxtok.
    room_for_eos (n + 1 <= maxtok) is recorded and decides nothing."""
    rows = []
    for t in cands:
        text = fenced(references[t.name])
        a = int(count_alone(text))
        b = int(count_after_prompt(t.prompt, "\n" + text))
        n = max(a, b)
        rows.append({"name": t.name, "n_alone": a, "n_after_prompt": b, "n": n, "pass": n <= maxtok,
                     "room_for_eos": n + 1 <= maxtok})
    return rows


def check_v_line(rows):
    """The one stderr line that records every candidate's check (v) counts, pass or fail."""
    return "J5 SCREEN CHECK_V %s\n" % json.dumps(rows, sort_keys=True)


def check_v_stop_record(rows):
    """What RESULT_PATH holds after a check (v) stop. eligibility.py refuses it (its kind isn't j5_screen)."""
    return {"kind": "j5_screen_stop", "label": LABEL, "run_id": RUN_ID, "stage": STAGE, "pool_sha256": POOL_SHA256,
            "stop": "check_v", "maxtok": MAXTOK, "failed": [r["name"] for r in rows if not r["pass"]],
            "check_v": rows}


def check_v_gate(rows, write_record):
    """FR's notes, R19 Q2: check (v) is a recorded gate that stops the screen before it samples. Any failed row:
    write_record(the stop record), then Stop."""
    failed = [r["name"] for r in rows if not r["pass"]]
    if failed:
        write_record(check_v_stop_record(rows))
        raise Stop("check (v): the fenced reference of %s takes more than %d policy tokens"
                   % (", ".join(failed), MAXTOK))


def token_counters(tok):
    def alone(text):
        return len(tok(text=[text], add_special_tokens=False)["input_ids"][0])

    def after_prompt(prompt, completion):
        return len(tok(text=[prompt + completion])["input_ids"][0]) - len(tok(text=[prompt])["input_ids"][0])
    return alone, after_prompt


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


def generate_group(model, prompt_ids, seed, gen_config, eos_ids, torch, np, device):
    """One group of GEN completions for one prompt, drawn as TRL draws a step's group (module docstring)."""
    set_seed(seed, torch, np)
    rows = torch.tensor([list(prompt_ids)] * GEN, dtype=torch.long, device=device)
    mask = torch.ones_like(rows)
    with torch.no_grad():
        out = model.generate(input_ids=rows, attention_mask=mask, generation_config=gen_config)
    return cut_after_eos(out[:, rows.shape[1]:].cpu().tolist(), eos_ids)


def score_completion(text, ids, task, fns, eos_id, pad_id):
    """The labels E1b's job logs for one completion (scripts/e1b_job.py:342-346, :356-360), plus the two flags."""
    hidden = fns.oracle(text, task)
    lenient = fns.lenient(text, task)
    return {"text": text, "n_tokens": len(ids), "eos": not fns.truncated(ids, eos_id, pad_id),
            "fenced": fns.fence.search(text) is not None, "G": fns.gate(text, task.name),
            "hidden": hidden, "hidden_lenient": lenient, "strict": hidden == 1.0, "lenient": lenient == 1.0}


def run_screen(cands, seeds, sample, score, on_group=None, clock=time.perf_counter):
    """Every candidate in CANDIDATES order, every seed in order. sample(task, seed) -> (texts, id rows);
    score(text, ids, task) -> one completion record. A group that isn't GEN completions stops the job."""
    groups, k = [], 0
    for t in cands:
        for s in seeds:
            t0 = clock()
            texts, rows = sample(t, s)
            t1 = clock()
            if len(texts) != GEN or len(rows) != GEN:
                raise Stop("group %d (%s, seed %d) has %d texts and %d id rows, not %d"
                           % (k, t.name, s, len(texts), len(rows), GEN))
            comps = [score(x, r, t) for x, r in zip(texts, rows)]
            t2 = clock()
            groups.append({"group": k, "candidate": t.name, "seed": int(s), "gen_s": t1 - t0, "score_s": t2 - t1,
                           "completions": comps})
            if on_group is not None:
                on_group(k)
            k += 1
    return groups


def build_result(groups, check_v, cands, meta):
    out = {"kind": "j5_screen", "label": LABEL, "run_id": RUN_ID, "stage": STAGE, "pool_sha256": POOL_SHA256,
           "candidates": [t.name for t in cands], "seeds": list(SEEDS), "gen": GEN, "maxtok": MAXTOK,
           "policy": POLICY, "policy_revision": POLICY_REVISION, "sampling": dict(SAMPLING),
           "policy_dtype": POLICY_DTYPE, "autocast_dtype": AUTOCAST_DTYPE, "check_v": check_v, "groups": groups}
    out.update(meta)
    return out


def write_json_result(obj):
    with open(RESULT_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f)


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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    real_stdout = sys.stdout
    sys.stdout = sys.stderr          # from here on any print, the libraries' included, goes to stderr
    t_start = time.time()
    job_path = os.path.abspath(__file__)
    with open(job_path, "rb") as f:
        job_sha = sha256(f.read())
    try:
        work = tempfile.mkdtemp(prefix="j5s_")
        pkg_dir, pool_dir = unpack(PKG_B64, POOL_B64, job_path + ".lock", work)
        pool, fns = import_trees(pkg_dir, pool_dir)
        cands = candidate_list(pool)
    except Stop as e:
        sys.stderr.write("J5 SCREEN STOP before sampling: %s\n" % e)
        return 1
    if "--provenance-only" in argv:
        sys.stderr.write("J5 SCREEN PROVENANCE OK: %d candidates, job %s\n" % (len(cands), job_sha))
        return 0
    status(None)

    os.environ["TQDM_DISABLE"] = "1"                 # progress output off; it changes no computation
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import numpy as np
    import torch
    from huggingface_hub import constants as hub_constants
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig, PreTrainedTokenizerBase
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()

    try:
        if not torch.cuda.is_available():
            raise Stop("no CUDA device; E1b sampled on one")
        tok = AutoProcessor.from_pretrained(POLICY, revision=POLICY_REVISION, truncation_side="left",
                                            padding_side="left", trust_remote_code=False)
        if not isinstance(tok, PreTrainedTokenizerBase):
            raise Stop("the policy's processing class is %s, not a tokenizer" % type(tok).__name__)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if tok.eos_token_id != EOS_ID:
            raise Stop("the tokenizer's eos id is %s, not %d" % (tok.eos_token_id, EOS_ID))
        alone, after_prompt = token_counters(tok)
        check_v = fit_check(cands, pool.REFERENCES, alone, after_prompt)
        sys.stderr.write(check_v_line(check_v))
        check_v_gate(check_v, write_json_result)       # stops here, before the policy loads, if any row fails
        model = AutoModelForCausalLM.from_pretrained(POLICY, revision=POLICY_REVISION, dtype=torch.float32,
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
        snaps, files = snapshot_files(hub, POLICY)
        if snaps != [POLICY_REVISION]:
            raise Stop("the Hub snapshot the policy was loaded from is %s, not %s" % (snaps, POLICY_REVISION))
    except Stop as e:
        sys.stderr.write("J5 SCREEN STOP before sampling: %s\n" % e)
        return 1

    device = model.device
    params_before = forward_params(model)
    wrap_forward_bf16(model, torch, device.type)
    if forward_params(model) != params_before:
        sys.stderr.write("J5 SCREEN STOP before sampling: the bf16 wrap changed forward's signature\n")
        return 1
    model.train()
    gen_config = GenerationConfig(**generation_kwargs(tok.pad_token_id, tok.bos_token_id, eos_ids),
                                  disable_compile=True)
    vers = versions(torch)
    t_setup = time.time()

    def sample(task, seed):
        ids = tok(text=[task.prompt])["input_ids"][0]
        rows = generate_group(model, ids, seed, gen_config, eos_ids, torch, np, device)
        return tok.batch_decode(rows, skip_special_tokens=True), rows

    def score(text, ids, task):
        return score_completion(text, ids, task, fns, tok.eos_token_id, tok.pad_token_id)

    def on_group(k):
        real_stdout.write("GROUP %d\n" % k)
        real_stdout.flush()
        status(k)

    try:
        groups = run_screen(cands, SEEDS, sample, score, on_group=on_group)
    except Stop as e:
        sys.stderr.write("J5 SCREEN STOP during sampling: %s\n" % e)
        return 1
    t_end = time.time()
    meta = {"git_commit": GIT_COMMIT, "package_sha256": PACKAGE_SHA256, "lock_sha256": LOCK_SHA256,
            "gate_sha256": GATE_SHA256, "template_sha256": TEMPLATE_SHA256, "job_file_sha256": job_sha,
            "versions": vers, "snapshots": {"policy": snaps}, "snapshot_files": {"policy": files},
            "eos_ids": eos_ids, "pad_id": tok.pad_token_id, "bos_id": tok.bos_token_id,
            "model_class": type(model).__name__, "model_training": bool(model.training),
            "attention_dropout": getattr(model.config, "attention_dropout", None),
            "forward_wrapped": hasattr(model, "_original_forward"), "forward_params": params_before,
            "timing": {"setup_s": t_setup - t_start, "sampling_s": t_end - t_setup, "total_s": t_end - t_start}}
    write_json_result(build_result(groups, check_v, cands, meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
