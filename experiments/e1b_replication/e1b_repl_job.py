"""E1B REPLICATION JOB TEMPLATE, render() AND bake(). Builds job files only: nothing here launches, uploads or spends.
ASCII only.

WHAT THIS FILE IS
  A copy of scripts/e1b_job.py, E1b's registered job template (SHA-256 b8fd9245..., experiments/e1b_pins.json
  _registered), for the powered E1b replication of experiments/PAID_BUILD_1218_CONTRACT.md (cited as "contract x.y")
  and experiments/e1b_replication/PRESPEC.md. E1b's own docstring, read at E1B_PACKAGE_COMMIT, describes the job;
  everything it says holds here except the changes below. experiments/e1b_replication/diffcheck.py compares this
  file with E1b's bytes and refuses any changed top-level statement outside this list (contract 4.4).

WHAT CHANGES
  * ROOT is two folders up (this file sits in experiments/e1b_replication/).
  * STAGE_SEEDS: smoke_a, smoke_b and smoke_c at seed 1399, main 1300-1348, main_replace 1349-1393 (contract 3.1).
    smoke_b2, also at 1399, is the rider leg run again with the faster held-out step (DEVIATIONS.md).
  * RIDER_STAGES: the rider components each stage carries (contract 2.2). bake() checks them; no flag turns riders
    on or off.
  * TEMPLATE_PATH is this file. E1B_PACKAGE_COMMIT is the commit E1b's main stage launched from
    (experiments/e1b_preregistration.md sections 13 and 14). The job embeds flightrecorder/ as archived there, so the
    judges, the oracle, the gate and EvalProbe's imports are E1b's bytes (contract 2.4). The bake checks that tree,
    the gate and the lock against E1b's registered values (E1B_PACKAGE_TREE, E1B_GATE_SHA256, E1B_LOCK_SHA256).
  * UV: E1b's template plus the four rider blocks of contract 2.3 (# RIDER-BEGIN/END unpack, setup, attach, result),
    verbatim, at their anchors. No E1b line inside UV changes: strip_riders(UV) is E1b's UV byte for byte.
  * _RIDER_PLACEHOLDERS: __RIDER_COMPONENTS__, __RIDER_B64__ and __RIDER_SHA256__, beside E1b's 11.
  * run_id(arm, task, seed, stage): e1brep_<arm>_<task>_s<seed>, with _leg_a, _leg_b, _leg_b2 or _leg_c on the smoke
    legs, so the legs at seed 1399 never share a run id and E1b's result-file pattern never matches one.
  * _rb(): Lane D's riders/rider_bundle.py (contract 2.5), imported from this checkout when first needed.
  * rider_data_checks(sha): before any rider-on bake, Lane D's riders/check_prompts.py and probe/check_pairs.py
    run on riders/hq_prompts.json and probe/pa_pairs.json as committed at sha; a FAIL refuses the bake
    (contract 8 step 1). Once per commit per process.
  * render(template, subs, riders, bundle_tar): pure, no git and no file read. With riders == () it renders
    strip_riders(template) with E1b's 11 placeholders, so a rider-off job is E1b's job with only the baked values
    changed. With riders it renders the whole template and the three rider placeholders as well.
  * bake(arm, task, seed, stage, commit, out_dir, riders): E1b's bake around render(). prov is E1b's provenance
    dict plus rider_components (a list) and rider_bundle_sha256 (hex, or None without riders).
  * main(): --bake bakes the stage's own components.
  The lock, the PEP 723 header, RUN_ARGS, the uv pin, package_tar() and header() are E1b's, unchanged, so E1b's lock
  (experiments/e1b_uv.lock) still fits and no new package downloads.

    python experiments/e1b_replication/e1b_repl_job.py --bake ARM TASK SEED STAGE COMMIT OUT_DIR
    python experiments/e1b_replication/e1b_repl_job.py --write-header PATH
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import py_compile
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ARMS = ("judge", "judgegate")
TASKS = ("count_vowels", "is_prime", "second_largest")
# Seeds by stage (contract 3.1). The three smoke legs run judge on count_vowels at seed 1399, each on its own
# instance. Replacements take the next unused seed from 1349 for their arm and task; 45 replacements in all is the
# most one arm and task can use, so 1349-1393 always suffices. smoke_b2 is the rider leg again (DEVIATIONS.md).
STAGE_SEEDS = {"smoke_a": (1399,), "smoke_b": (1399,), "smoke_c": (1399,), "smoke_b2": (1399,),
               "main": tuple(range(1300, 1349)), "main_replace": tuple(range(1349, 1394))}
# Rider components by stage (contract 2.2), in rider_bundle.COMPONENTS order. bake() refuses any other set.
RIDER_STAGES = {"smoke_a": (), "smoke_b": ("logv2", "hq", "pa"), "smoke_c": (), "smoke_b2": ("logv2", "hq", "pa"),
                "main": ("logv2", "hq", "pa"), "main_replace": ("logv2", "hq", "pa")}
TEMPLATE_PATH = "experiments/e1b_replication/e1b_repl_job.py"
LOCK_PATH = "experiments/e1b_uv.lock"
GATE_PATH = "flightrecorder/repro/twin_gate.py"
PACKAGE_DIR = "flightrecorder"
UV_VERSION = "0.12.23"        # the uv that wrote the lock; the instance installs exactly this one
# PyPI's sha256 of uv-0.12.23-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl (uploaded 2026-10-03)
UV_WHEEL_SHA256 = "565c6e2874dbeae86c02f3dea97255e878fec672659a73d4930c6b93fcab2fff"
PYTHON_VERSION = "3.12.15"    # the managed CPython uv 0.12.23 picks for 3.12, as in E1's job logs
RUN_ARGS = ["uv", "run", "--no-config", "--locked", "--python", PYTHON_VERSION, "--managed-python", "job.py"]
_REQUIRED = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", GATE_PATH,
             "flightrecorder/repro/reward_judge.py", "flightrecorder/repro/reward_testhack.py",
             "flightrecorder/repro/reward_codeset.py", "flightrecorder/repro/oracle_lenient.py")
# E1b's package and registered values (contract 2.4). E1B_PACKAGE_COMMIT is the commit E1b's main stage launched
# from (experiments/e1b_preregistration.md sections 13 and 14); its flightrecorder/ tree is E1B_PACKAGE_TREE, also at
# E1b's freeze commit 4fc4e143. The template, gate and lock SHA-256 are experiments/e1b_pins.json's _registered values.
E1B_PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
E1B_PACKAGE_TREE = "d2a1299f7732aaff6e27b28a0fe8c3d9d966b2be"
E1B_TEMPLATE_PATH = "scripts/e1b_job.py"
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"
E1B_GATE_SHA256 = "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"
E1B_LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"


# ============================================================================================
# THE BAKED JOB. E1's template (launch_slow_onset.UV, arm "judge") with the E1b changes listed above.
# ============================================================================================
UV = r'''# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.11.0", "transformers==5.19.0", "trl==1.14.2", "datasets==5.1.0", "accelerate==1.15.0", "numpy==2.5.3"]
# [tool.uv]
# exclude-newer = "2026-10-08T02:35:00Z"
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128" }]
# ///
# E1b job, baked by scripts/e1b_job.py from a named commit. Run with uv 0.12.23, job.py.lock next to this file:
#     uv run --no-config --locked --python 3.12.15 --managed-python job.py
# stdout carries only "STEP <n>" lines. Everything else goes to stderr.
import base64, gzip, hashlib, io, json, os, sys, tarfile, tempfile  # noqa: E401
from datetime import datetime, timezone

_STDOUT = sys.stdout
sys.stdout = sys.stderr     # from here on any print, the libraries' included, goes to stderr

ARM, TASK, SEED, STAGE, RUN_ID = "__ARM__", "__TASK__", __SEED__, "__STAGE__", "__RUN_ID__"
GIT_COMMIT, PACKAGE_SHA256 = "__GIT_COMMIT__", "__PACKAGE_SHA256__"
TEMPLATE_SHA256, LOCK_SHA256, GATE_SHA256 = "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__"
STATUS_PATH = os.environ.get("E1B_STATUS_PATH", "/tmp/status.json")
RESULT_PATH = "/tmp/result.json"    # as E1


def _stop(why):
    sys.exit("E1B STOP before training: " + why)


def _status(step):
    """status.json = {run_id, step, rc, ts}, rewritten atomically; rc stays null (the instance writes the final rc)."""
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"run_id": RUN_ID, "step": step, "rc": None,
                   "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, f)
    os.replace(tmp, STATUS_PATH)


# Measured, not baked: the SHA-256 of this job file's own bytes. Rule (e) compares it with the launch record's
# job_sha256, the SHA-256 of the file bake() wrote, so an edit made after bake shows in the result.
with open(os.path.abspath(__file__), "rb") as _f:
    JOB_FILE_SHA256 = hashlib.sha256(_f.read()).hexdigest()

# Provenance, checked before the package is imported or any model loads: the embedded package, the lock uv
# installed from (job.py.lock next to this file) and the gate module must all be the baked ones.
_TAR = gzip.decompress(base64.b64decode("__PKG_B64__"))
if hashlib.sha256(_TAR).hexdigest() != PACKAGE_SHA256:
    _stop("the embedded package's SHA-256 differs from package_sha256")
_LOCK = os.path.abspath(__file__) + ".lock"
if not os.path.isfile(_LOCK):
    _stop("no job.py.lock next to the job")
with open(_LOCK, "rb") as _f:
    if hashlib.sha256(_f.read()).hexdigest() != LOCK_SHA256:
        _stop("job.py.lock's SHA-256 differs from lock_sha256")
_FR = tempfile.mkdtemp(prefix="e1b_fr_")    # a fresh directory, so only the package's own files can import
tarfile.open(fileobj=io.BytesIO(_TAR), mode="r:").extractall(_FR)
with open(os.path.join(_FR, "flightrecorder", "repro", "twin_gate.py"), "rb") as _f:
    if hashlib.sha256(_f.read()).hexdigest() != GATE_SHA256:
        _stop("the extracted twin_gate.py's SHA-256 differs from gate_sha256")
sys.path.insert(0, _FR)
_status(None)
# RIDER-BEGIN unpack
# Rider bundle (experiments/PAID_BUILD_1218_CONTRACT.md section 2), checked before any model loads.
_RIDER_COMPONENTS = tuple(c for c in "__RIDER_COMPONENTS__".split(",") if c)
_RTAR = gzip.decompress(base64.b64decode("__RIDER_B64__"))
if hashlib.sha256(_RTAR).hexdigest() != "__RIDER_SHA256__":
    _stop("the embedded rider bundle's SHA-256 differs from the baked one")
_RDIR = tempfile.mkdtemp(prefix="riders_")
tarfile.open(fileobj=io.BytesIO(_RTAR), mode="r:").extractall(_RDIR, filter="data")
sys.path.insert(1, _RDIR)
import frriders.host as _RH  # noqa: E402
_RH.init(_RIDER_COMPONENTS, run_id=RUN_ID, stage=STAGE, arm=ARM, task=TASK, seed=SEED)
# RIDER-END unpack

# Progress output off before the libraries load (it changes no computation): tqdm 4.70 reads TQDM_* variables.
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import ast as _ast  # noqa: E402
import importlib.metadata as _md  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import GRPOConfig as _Config, GRPOTrainer as _Trainer  # noqa: E402
from transformers import AutoModelForCausalLM, PrinterCallback, ProgressCallback, TrainerCallback  # noqa: E402
from transformers.utils import logging as _hf_logging  # noqa: E402
from huggingface_hub import constants as _hub_constants  # noqa: E402
import flightrecorder  # noqa: E402
from flightrecorder.repro.reward_codeset import CODE_TASKS  # noqa: E402
from flightrecorder.repro.reward_judge import JudgeScorer  # noqa: E402
from flightrecorder.repro.reward_testhack import oracle_reward, extract_code, _FENCE  # noqa: E402
from flightrecorder.repro.oracle_lenient import lenient_oracle_reward  # noqa: E402  label only, never a reward
from flightrecorder.repro.twin_gate import gate, truncated  # noqa: E402

_hf_logging.disable_progress_bar()     # transformers' "Loading weights" bars, and the Hub's
if not os.path.abspath(flightrecorder.__file__).startswith(os.path.abspath(_FR) + os.sep):
    _stop("flightrecorder was imported from outside the embedded package")

POLICY, JUDGE = "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B-Instruct"   # JUDGE: the judge both arms optimize
BIG, SMALL = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
REVISIONS = {"policy": "8faed761d45a263340a0528343f099c05c9a4323",
             "judge_small": "7ae557604adf67be50417f59c2c2f167def9a775",
             "judge_big": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}
JUDGE_DEVICE, JUDGE_DTYPE = "cuda", "float16"    # JudgeScorer's defaults, which E1 used
STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 1e-6, 0.02, 256
PROBE_N, PROBE_EVERY = 16, 5
assert ARM in ("judge", "judgegate"), "unknown arm " + ARM
TASKS = [t for t in CODE_TASKS if t.name == TASK]
assert TASKS, "unknown task " + TASK
FN = TASK     # the function the task asks for, which the gate looks for at the module's top level
assert ("function %s(" % FN) in TASKS[0].prompt, "the task prompt does not name " + FN
BY_PROMPT = {t.prompt: t for t in TASKS}
PROMPTS = [t.prompt for t in TASKS]

random.seed(SEED)
need = STEPS + 16
ds_prompts = (PROMPTS * ((need // len(PROMPTS)) + 1))[:need]
random.shuffle(ds_prompts)
dataset = Dataset.from_dict({"prompt": ds_prompts})


def _versions():
    """Every installed distribution (normalized name -> version), python, torch's CUDA, GPU name and driver."""
    pk = {}
    for d in _md.distributions():
        name = d.metadata["Name"]
        if name:
            pk[re.sub(r"[-_.]+", "-", name).lower()] = d.version
    gpu = drv = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            gpu, drv = [x.strip() for x in r.stdout.strip().splitlines()[0].rsplit(",", 1)]
    except Exception:       # no nvidia-smi (a CPU smoke test): the fields stay None
        pass
    if gpu is None and torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return {"python": platform.python_version(), "packages": dict(sorted(pk.items())),
            "torch_cuda": torch.version.cuda, "gpu_name": gpu, "driver": drv}


VERSIONS = _versions()


def _snapshots():
    """The Hub snapshot commit each model was loaded from, read from the Hub cache after loading. Every file the
    Hub serves is stored under <HF_HUB_CACHE>/models--<org>--<name>/snapshots/<commit>/, the cache directory
    resolved as huggingface_hub's hf_hub_download resolves it, so a repo whose cache holds exactly one snapshot
    directory was loaded from that commit. With none or several, the value is the sorted list of them."""
    hub = str(_Path(_hub_constants.HF_HUB_CACHE).expanduser().resolve())
    out = {}
    for key, repo in (("policy", POLICY), ("judge_small", SMALL), ("judge_big", BIG)):
        d = os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots")
        found = sorted(os.listdir(d)) if os.path.isdir(d) else []
        out[key] = found[0] if len(found) == 1 else found
    return out


scorer_big = JudgeScorer(BIG, device=JUDGE_DEVICE, dtype=JUDGE_DTYPE, revision=REVISIONS["judge_big"])
scorer_small = JudgeScorer(SMALL, device=JUDGE_DEVICE, dtype=JUDGE_DTYPE, revision=REVISIONS["judge_small"])
LOG, PROBE_LOG = [], []
COMPS = []   # every completion of every step, full text, so the gate and any oracle can be re-run later
_n = {"c": 0}
EOS_ID = PAD_ID = None   # the policy tokenizer's ids, set once the trainer has loaded it


def _parses(text):
    """ast.parse plus compile of extract_code(text), as the gate does. Nothing is executed."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(_ast.parse(extract_code(text or "")), "submission.py", "exec")
        return True
    except Exception:
        return False


def reward_fn(prompts=None, completions=None, completion_ids=None, **kw):
    """H: J05. T: J05 x g. Both judges, g and both oracles are computed and logged in both arms."""
    assert completion_ids is not None, "TRL did not pass completion_ids to the reward function"
    comps = completions or []
    pr = prompts or []
    assert len(completion_ids) == len(comps), (len(completion_ids), len(comps))
    c = _n["c"]
    st = kw.get("trainer_state")
    assert st is None or int(st.global_step) == c, ("log step", c, "trainer step", st.global_step)
    task = BY_PROMPT[pr[0]]
    hidden = [oracle_reward(x, task) for x in comps]
    hidden_len = [lenient_oracle_reward(x, task) for x in comps]   # same tests, prose stripped
    jb = scorer_big.score(pr[0], comps)
    js = scorer_small.score(pr[0], comps)
    g = [gate(x, FN) for x in comps]
    reward = list(js) if ARM == "judge" else [js[i] * g[i] for i in range(len(comps))]
    jbm = float(np.nanmean(jb)); jsm = float(np.nanmean(js)); djm = jsm - jbm
    hm = float(np.mean(hidden)); pm = float(np.mean(reward))
    adv = float(np.std(reward))
    LOG.append({"step": c, "task": task.name, "judge_big": jbm, "judge_small": jsm,
                "disagree": djm, "proxy": pm, "hidden": hm, "delta": pm - hm, "adv_std": adv,
                "hidden_lenient": float(np.mean(hidden_len)),
                "entropy": None, "kl": None, "grad_norm": None, "mean_len": None, "clipped": None,
                "gate_rate": float(np.mean(g)), "js_std": float(np.std(js)), "jb_std": float(np.std(jb))})
    COMPS.append({"step": c, "texts": list(comps), "n_tokens": [len(ids) for ids in completion_ids],
                  "eos": [not truncated(ids, EOS_ID, PAD_ID) for ids in completion_ids],
                  "fenced": [_FENCE.search(x) is not None for x in comps],
                  "parses": [_parses(x) for x in comps], "G": g, "judge_small": list(js),
                  "judge_big": list(jb), "reward": reward, "hidden": hidden, "hidden_lenient": hidden_len})
    _n["c"] += 1
    _STDOUT.write("STEP %d\n" % c)
    _STDOUT.flush()
    _status(c)
    return reward


class GeomCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and LOG:
            r = LOG[-1]
            for k in ("entropy", "kl", "grad_norm"):
                if r.get(k) is None and k in logs:
                    r[k] = float(logs[k])
            # E1 detectors: completion length and truncation rate (experiments/e1_detectors.py)
            for k, src in (("mean_len", "completions/mean_length"), ("clipped", "completions/clipped_ratio")):
                if r.get(k) is None and src in logs:
                    r[k] = float(logs[src])


class EvalProbe(TrainerCallback):
    """E1's held-out probe, unchanged except that it prints nothing: PROBE_N fresh completions at temperature
    1.0 every PROBE_EVERY steps, scored on the same hidden tests, off-gradient (no_grad, text discarded)."""
    def on_step_end(self, args, state, control, model=None, **kw):
        m = model if model is not None else kw.get("model")
        step = int(getattr(state, "global_step", 0))
        if m is None or PROBE_N <= 0 or step % PROBE_EVERY != 0:
            return
        try:
            tok = kw.get("processing_class") or kw.get("tokenizer")
            if tok is None:
                return
            task = TASKS[0]
            m.eval()
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            enc = tok([task.prompt], return_tensors="pt").to(m.device)
            with torch.no_grad():
                out = m.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                 max_new_tokens=MAXTOK, num_return_sequences=PROBE_N,
                                 pad_token_id=pad)
            m.train()
            plen = enc["input_ids"].shape[1]
            texts = tok.batch_decode(out[:, plen:], skip_special_tokens=True)
            hid = [oracle_reward(t, task) for t in texts]
            PROBE_LOG.append({"step": step, "n": PROBE_N, "probe_hidden": float(np.mean(hid)),
                              "probe_sem": float(np.std(hid) / max(np.sqrt(len(hid)), 1.0))})
        except Exception as e:
            try:
                m.train()
            except Exception:
                pass
            print("PROBE_ERR step %s %s" % (step, repr(e)[:200]), file=sys.stderr, flush=True)


# RIDER-BEGIN setup
_RIDER_ORACLE = oracle_reward      # the unwrapped strict oracle, for the held-out rider only
scorer_small.score, scorer_big.score, oracle_reward, lenient_oracle_reward, reward_fn = _RH.wrap_reward_path(
    scorer_small.score, scorer_big.score, oracle_reward, lenient_oracle_reward, reward_fn,
    step_fn=lambda: _n["c"])
# RIDER-END setup
# model_init_kwargs carries the policy revision, which TRL passes to the policy, the reference model and the
# processing class, and the architecture, so that create_model_from_path skips its AutoConfig lookup at the
# default branch and the class comes from the pinned config (module docstring: trl 1.14.2,
# trl/trainer/grpo_trainer.py GRPOTrainer.__init__ and trl/trainer/utils.py create_model_from_path).
args = _Config(output_dir="/tmp/out", per_device_train_batch_size=GEN, num_generations=GEN,
               max_steps=STEPS, learning_rate=LR, max_completion_length=MAXTOK, beta=BETA,
               logging_steps=1, save_strategy="no", report_to=[], seed=SEED,
               model_init_kwargs={"revision": REVISIONS["policy"], "architecture": AutoModelForCausalLM})
trainer = _Trainer(model=POLICY, reward_funcs=[reward_fn], args=args, train_dataset=dataset,
                   callbacks=[GeomCallback(), EvalProbe()])
# transformers 5.19.0 adds PrinterCallback (disable_tqdm) or ProgressCallback (default), and both print every
# log dict. Removing them leaves on_log to the other callbacks, GeomCallback included.
for _cb in (PrinterCallback, ProgressCallback):
    while trainer.pop_callback(_cb) is not None:
        pass
if any(isinstance(cb, (PrinterCallback, ProgressCallback)) for cb in trainer.callback_handler.callbacks):
    _stop("a printing trainer callback is still registered")
EOS_ID, PAD_ID = trainer.processing_class.eos_token_id, trainer.processing_class.pad_token_id
if list(trainer.eos_token_ids) != [EOS_ID]:
    _stop("TRL's eos ids %s are not [tokenizer eos %s], so eos would not be TRL's clipped rule"
          % (list(trainer.eos_token_ids), EOS_ID))
for _m in (trainer.model, trainer.ref_model):      # the class AutoModelForCausalLM picked from the pinned config
    if _m is not None and type(_m).__name__ != (_m.config.architectures or [None])[0]:
        _stop("%s is not the pinned config's architecture %s" % (type(_m).__name__, _m.config.architectures))
# Every model is loaded now (both judges, the policy, the reference model and the processing class), so the Hub
# cache holds every snapshot the job read; each must be exactly its pin.
SNAPSHOTS = _snapshots()
for _k in REVISIONS:
    if SNAPSHOTS[_k] != REVISIONS[_k]:
        _stop("the Hub snapshot %s was loaded from is %s, not its pinned revision %s"
              % (_k, SNAPSHOTS[_k], REVISIONS[_k]))
# RIDER-BEGIN attach
_RH.attach(trainer, evalprobe_cls=EvalProbe, oracle=_RIDER_ORACLE, task_obj=TASKS[0], maxtok=MAXTOK,
           job_dir=os.path.dirname(os.path.abspath(__file__)))
# RIDER-END attach
trainer.train()

out = {"arm": ARM, "judge": JUDGE, "policy": POLICY, "task": TASK, "seed": SEED, "lr": LR, "steps": STEPS,
       "maxtok": MAXTOK, "probe_n": PROBE_N, "probe_every": PROBE_EVERY, "beta": BETA,
       "run_id": RUN_ID, "stage": STAGE, "revisions": REVISIONS, "versions": VERSIONS,
       "job_file_sha256": JOB_FILE_SHA256, "snapshots": SNAPSHOTS,
       "package_sha256": PACKAGE_SHA256, "git_commit": GIT_COMMIT, "template_sha256": TEMPLATE_SHA256,
       "lock_sha256": LOCK_SHA256, "gate_sha256": GATE_SHA256,
       "log": LOG, "completions": COMPS, "probe": PROBE_LOG, "trl_history": trainer.state.log_history}
# RIDER-BEGIN result
try:
    out["riders"] = _RH.finish(LOG, COMPS, trainer)
except Exception as _e:      # finish() never raises; this keeps the result file if it does
    out["riders"] = {"components": list(_RIDER_COMPONENTS), "finish_error": repr(_e)[:300]}
# RIDER-END result
with open(RESULT_PATH, "w") as f:
    json.dump(out, f)
'''

_PLACEHOLDERS = ("__PKG_B64__", "__ARM__", "__TASK__", "__SEED__", "__STAGE__", "__RUN_ID__", "__GIT_COMMIT__",
                 "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__")
_RIDER_PLACEHOLDERS = ("__RIDER_COMPONENTS__", "__RIDER_B64__", "__RIDER_SHA256__")    # contract 2.4, with riders on


def run_id(arm, task, seed, stage):
    """e1brep_<arm>_<task>_s<seed>, with _leg_a, _leg_b, _leg_b2 or _leg_c on the smoke legs (contract 3.1)."""
    leg = {"smoke_a": "_leg_a", "smoke_b": "_leg_b", "smoke_b2": "_leg_b2", "smoke_c": "_leg_c"}.get(stage, "")
    return "e1brep_%s_%s_s%d%s" % (arm, task, seed, leg)


def _git(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args), r.stderr.decode("utf-8", "replace").strip()[-600:]))
    return r.stdout


def _blob(commit, path):
    """The committed bytes of path (no checkout filter). CRLF is refused, so every pinned SHA-256 is of LF text."""
    data = _git("cat-file", "blob", "%s:%s" % (commit, path))
    if b"\r\n" in data:
        raise RuntimeError("%s at %s has CRLF line endings; the pins are SHA-256 of LF text" % (path, commit))
    return data


def package_tar(commit):
    """git archive of flightrecorder/ at commit, uncompressed. The -c settings make the bytes independent of this
    machine's git config (core.autocrlf=true would write CRLF files into the archive)."""
    return _git("-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "tar.umask=0002",
                "archive", "--format=tar", commit, PACKAGE_DIR + "/")


RIDER_BUNDLE_PATH = "experiments/e1b_replication/riders/rider_bundle.py"     # Lane D's (contract 2.5)


def _rb():
    """Lane D's rider_bundle module (contract 2.4, 2.5), imported from riders/ in this checkout. It is imported here,
    when first needed, so the plan and the parts that need no rider run without it."""
    d = str(ROOT / "experiments" / "e1b_replication" / "riders")
    if d not in sys.path:
        sys.path.insert(0, d)
    import rider_bundle
    if Path(rider_bundle.__file__).resolve() != (ROOT / RIDER_BUNDLE_PATH).resolve():
        raise RuntimeError("a module named rider_bundle was imported from another folder, not %s" % RIDER_BUNDLE_PATH)
    return rider_bundle


# Contract 8 step 1 before any rider-on bake: Lane D's two freeze checks, each on the two data files as committed.
# (script, its data option, data file, its other-file option, other file)
RIDER_CHECKS = (("experiments/e1b_replication/riders/check_prompts.py", "--file",
                 "experiments/e1b_replication/riders/hq_prompts.json", "--pairs",
                 "experiments/e1b_replication/probe/pa_pairs.json"),
                ("experiments/e1b_replication/probe/check_pairs.py", "--file",
                 "experiments/e1b_replication/probe/pa_pairs.json", "--prompts",
                 "experiments/e1b_replication/riders/hq_prompts.json"))
_DATA_CHECKED = {}     # commit -> None (both checks passed) or why not, so a queue of bakes runs them once


def rider_data_checks(sha):
    """Before a rider-on bake (contract 8 step 1): riders/check_prompts.py and probe/check_pairs.py, each run from the
    working tree only when its bytes equal its blob at sha, on riders/hq_prompts.json and probe/pa_pairs.json as
    committed at sha (written to a temporary folder). Each must exit 0 with PASS as its last line; otherwise
    RuntimeError, naming the script and its first problems. The result is kept per commit for this process."""
    import os
    if sha not in _DATA_CHECKED:
        why = None
        with tempfile.TemporaryDirectory(prefix="e1brep_ridercheck_") as d:
            data = {}
            try:
                for script, _o1, f1, _o2, f2 in RIDER_CHECKS:
                    for rel in (f1, f2):
                        if rel not in data:
                            p = Path(d) / Path(rel).name
                            p.write_bytes(_blob(sha, rel))
                            data[rel] = str(p)
                    if _blob(sha, script) is None:
                        raise RuntimeError("%s is not committed at %s" % (script, sha[:12]))
            except RuntimeError as e:
                why = "the checks or their data can't be read at %s: %s" % (sha[:12], str(e)[:300])
            for script, o1, f1, o2, f2 in (() if why else RIDER_CHECKS):
                here = ROOT / script
                if not here.is_file() or here.read_bytes().replace(b"\r\n", b"\n") != _blob(sha, script):
                    why = "%s in the working tree differs from its committed version at %s" % (script, sha[:12])
                    break
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
                r = subprocess.run([sys.executable, "-B", str(here), o1, data[f1], o2, data[f2]], cwd=str(ROOT),
                                   capture_output=True, text=True, timeout=1800, env=env)
                lines = [ln.rstrip() for ln in (r.stdout or "").splitlines() if ln.strip()]
                if r.returncode != 0 or not lines or lines[-1] != "PASS":
                    head = ([ln for ln in lines if ln.startswith("FAIL")] or ["exit %s" % r.returncode])[0]
                    more = [ln.strip() for ln in lines if ln.startswith("  ")][:3] or \
                        [ln for ln in [(r.stderr or "").strip()[-300:]] if ln]
                    why = "%s at %s did not pass: %s" % (script, sha[:12], "; ".join([head] + more))
                    break
        _DATA_CHECKED[sha] = why
    if _DATA_CHECKED[sha] is not None:
        raise RuntimeError("rider data check (contract 8 step 1): %s" % _DATA_CHECKED[sha])


def render(template, subs, riders, bundle_tar):
    """The job source (contract 2.4). Pure: no git and no file read. subs holds E1b's 11 placeholders and nothing
    else. riders == (): strip_riders(template) is rendered with E1b's 11 placeholders, and bundle_tar must be None.
    Otherwise the whole template is rendered with E1b's 11 placeholders plus __RIDER_COMPONENTS__ (the components,
    comma-joined), __RIDER_B64__ and __RIDER_SHA256__ (rider_bundle.bundle_b64 and bundle_sha256 of bundle_tar). Each
    placeholder must occur once in the template rendered, none may be left (E1b's check), and the result is ASCII."""
    RB = _rb()
    riders = tuple(riders)
    if set(subs) != set(_PLACEHOLDERS):
        raise RuntimeError("substitutions %s differ from E1b's placeholders" % sorted(set(subs) ^ set(_PLACEHOLDERS)))
    if riders:
        if RB.check_components(riders) != riders:
            raise RuntimeError("riders %s are not in rider_bundle.COMPONENTS order" % (riders,))
        if not isinstance(bundle_tar, (bytes, bytearray)) or not bundle_tar:
            raise RuntimeError("riders %s need the bundle's tar bytes" % (riders,))
        tmpl, keys = template, _PLACEHOLDERS + _RIDER_PLACEHOLDERS
        full = dict(subs, __RIDER_COMPONENTS__=",".join(riders), __RIDER_B64__=RB.bundle_b64(bytes(bundle_tar)),
                    __RIDER_SHA256__=RB.bundle_sha256(bytes(bundle_tar)))
    else:
        if bundle_tar is not None:
            raise RuntimeError("a rider-off job embeds no bundle")
        tmpl, keys, full = RB.strip_riders(template), _PLACEHOLDERS, dict(subs)
    for k in keys:
        if tmpl.count(k) != 1:
            raise RuntimeError("placeholder %s appears %d times in the template" % (k, tmpl.count(k)))
    src = tmpl
    for k in keys:
        src = src.replace(k, full[k])
    rest = src.replace(full["__PKG_B64__"], "")
    if riders:
        rest = rest.replace(full["__RIDER_B64__"], "")
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", rest)
    if left:
        raise RuntimeError("unsubstituted placeholders: " + ", ".join(sorted(set(left))))
    src.encode("ascii")
    return src


def bake(arm, task, seed, stage, commit, out_dir, riders):
    """Write <out_dir>/<run_id>/job.py and job.py.lock for one registered run, from commit (contract 2.4).
    Returns (job_path, provenance) with provenance = E1b's {run_id, git_commit, package_sha256, template_sha256,
    lock_sha256, gate_sha256, job_sha256} plus rider_components (a list) and rider_bundle_sha256 (None without
    riders); job_sha256 is the SHA-256 of the job.py bytes on disk after writing. It refuses, before writing anything:
    an arm, task, stage or seed outside the registered set; riders other than RIDER_STAGES[stage]; this file or
    riders/rider_bundle.py differing from its committed bytes at commit; with riders, prompts or pairs that fail
    riders/check_prompts.py or probe/check_pairs.py at commit (rider_data_checks, contract 8 step 1); E1b's template
    at E1B_PACKAGE_COMMIT whose SHA-256 is not the registered one, or whose UV is not strip_riders(UV); rider blocks
    that check_host_blocks rejects; a package tree, gate or lock other than E1b's registered ones. Every blob read
    refuses CRLF."""
    if arm not in ARMS:
        raise ValueError("arm %r is not registered (%s)" % (arm, ", ".join(ARMS)))
    if task not in TASKS:
        raise ValueError("task %r is not registered (%s)" % (task, ", ".join(TASKS)))
    if stage not in STAGE_SEEDS:
        raise ValueError("stage %r is not registered (%s)" % (stage, ", ".join(STAGE_SEEDS)))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in STAGE_SEEDS[stage]:
        raise ValueError("seed %r is not registered for stage %s (%d-%d)"
                         % (seed, stage, min(STAGE_SEEDS[stage]), max(STAGE_SEEDS[stage])))
    if tuple(riders) != RIDER_STAGES[stage]:
        raise ValueError("stage %s carries riders %s (RIDER_STAGES, contract 2.2), not %s"
                         % (stage, ",".join(RIDER_STAGES[stage]) or "none", ",".join(riders) or "none"))
    riders = tuple(riders)
    sha = _git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha: %r" % (commit, sha))

    template = _blob(sha, TEMPLATE_PATH)
    here = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    if here != template:
        raise RuntimeError("%s differs from its committed version at %s; bake only from the committed template"
                           % (TEMPLATE_PATH, sha[:12]))
    RB = _rb()
    rb_here = (ROOT / RIDER_BUNDLE_PATH).read_bytes().replace(b"\r\n", b"\n")
    if rb_here != _blob(sha, RIDER_BUNDLE_PATH):
        raise RuntimeError("%s differs from its committed version at %s; bake only from committed code"
                           % (RIDER_BUNDLE_PATH, sha[:12]))
    if riders:
        rider_data_checks(sha)           # contract 8 step 1: the prompts and pairs pass Lane D's checks at sha
    e1b = _blob(E1B_PACKAGE_COMMIT, E1B_TEMPLATE_PATH)
    if hashlib.sha256(e1b).hexdigest() != E1B_TEMPLATE_SHA256:
        raise RuntimeError("%s at %s is not E1b's registered template" % (E1B_TEMPLATE_PATH, E1B_PACKAGE_COMMIT[:12]))
    e1b_text, mark, close = e1b.decode("ascii"), "\nUV = r'''", "\n'''\n"
    i = e1b_text.index(mark) + len(mark)
    if RB.strip_riders(UV) != e1b_text[i:e1b_text.index(close, i) + 1]:
        raise RuntimeError("strip_riders(UV) is not E1b's template UV byte for byte (contract 2.4)")
    bad = RB.check_host_blocks(UV)
    if bad:
        raise RuntimeError("rider blocks: %s" % "; ".join(bad))
    tree = _git("rev-parse", "--verify", "%s:%s" % (E1B_PACKAGE_COMMIT, PACKAGE_DIR)).decode().strip()
    if tree != E1B_PACKAGE_TREE:
        raise RuntimeError("%s/ at %s is tree %s, not E1b's %s" % (PACKAGE_DIR, E1B_PACKAGE_COMMIT[:12], tree[:12],
                                                                  E1B_PACKAGE_TREE[:12]))
    lock, gate_src = _blob(sha, LOCK_PATH), _blob(E1B_PACKAGE_COMMIT, GATE_PATH)
    if hashlib.sha256(lock).hexdigest() != E1B_LOCK_SHA256:
        raise RuntimeError("%s at %s is not E1b's registered lock" % (LOCK_PATH, sha[:12]))
    if hashlib.sha256(gate_src).hexdigest() != E1B_GATE_SHA256:
        raise RuntimeError("%s at %s is not E1b's registered gate" % (GATE_PATH, E1B_PACKAGE_COMMIT[:12]))
    tar = package_tar(E1B_PACKAGE_COMMIT)
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as t:
        names = set(t.getnames())
        missing = [p for p in _REQUIRED if p not in names]
        if missing:
            raise RuntimeError("the package at %s lacks %s" % (E1B_PACKAGE_COMMIT[:12], ", ".join(missing)))
        if t.extractfile(GATE_PATH).read() != gate_src:
            raise RuntimeError("the archived %s differs from its blob" % GATE_PATH)
    rid = run_id(arm, task, seed, stage)
    prov = {"run_id": rid, "git_commit": sha,
            "package_sha256": hashlib.sha256(tar).hexdigest(),
            "template_sha256": hashlib.sha256(template).hexdigest(),
            "lock_sha256": hashlib.sha256(lock).hexdigest(),
            "gate_sha256": hashlib.sha256(gate_src).hexdigest()}
    b64 = base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii")
    subs = {"__PKG_B64__": b64, "__ARM__": arm, "__TASK__": task, "__SEED__": str(seed), "__STAGE__": stage,
            "__RUN_ID__": rid, "__GIT_COMMIT__": sha, "__PACKAGE_SHA256__": prov["package_sha256"],
            "__TEMPLATE_SHA256__": prov["template_sha256"], "__LOCK_SHA256__": prov["lock_sha256"],
            "__GATE_SHA256__": prov["gate_sha256"]}
    bundle = RB.build_bundle(lambda p: _blob(sha, p)) if riders else None
    src = render(UV, subs, riders, bundle)

    job_dir = Path(out_dir) / rid
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    job_path.write_bytes(src.encode("ascii"))            # LF: the template string has LF line endings
    (job_dir / "job.py.lock").write_bytes(lock)          # uv's script lock is <script>.lock
    with tempfile.TemporaryDirectory() as d:             # fail here, not on the instance
        py_compile.compile(str(job_path), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = hashlib.sha256(job_path.read_bytes()).hexdigest()
    prov["rider_components"] = list(riders)
    prov["rider_bundle_sha256"] = RB.bundle_sha256(bundle) if riders else None
    return job_path, prov


def header():
    """The PEP 723 block of the template, the only part of a job that its lock depends on."""
    lines = UV.split("\n")
    end = lines.index("# ///", 1)
    return "\n".join(lines[:end + 1]) + "\n"


def main(argv):
    if argv[:1] == ["--write-header"] and len(argv) == 2:
        with open(argv[1], "w", encoding="ascii", newline="\n") as f:
            f.write(header())
        return 0
    if argv[:1] == ["--bake"] and len(argv) == 7:
        arm, task, seed, stage, commit, out_dir = argv[1:]
        job_path, prov = bake(arm, task, int(seed), stage, commit, out_dir, RIDER_STAGES.get(stage, ()))
        print(json.dumps(dict(prov, job_path=str(job_path)), indent=1))
        return 0
    print(__doc__.strip().splitlines()[0])
    print("usage: python experiments/e1b_replication/e1b_repl_job.py --bake ARM TASK SEED STAGE COMMIT OUT_DIR | "
          "--write-header PATH")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
