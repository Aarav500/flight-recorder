import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside this file
__doc__ = """FR-6 JOB TEMPLATE, render() AND bake() (C25, PRE-SPECIFIED EXPLORATORY once PRESPEC.md is frozen). Builds job
files only: nothing here launches, uploads or spends. ASCII only.

WHAT THIS FILE IS
  A copy of scripts/e1b_job.py, E1b's registered job template (SHA-256 b8fd9245..., experiments/e1b_pins.json
  _registered), for FR-6 lean-30 (FR-6's design of 2026-12-12, a local design note that isn't public, block 5 of the
  author's asks of 2026-12-13) under experiments/PAID_BUILD_1218_CONTRACT.md (cited as "contract x.y"). E1b's own
  docstring, read at E1B_PACKAGE_COMMIT, describes the job; everything it says holds here except the changes below.

WHAT CHANGES
  * Every FR-6 run is a judgegate twin (reward J05 x gate g), one run per instance. STAGE_PLAN holds the runs
    (contract 3.2): smoke (count_vowels, seed 1299 or 1298, 20 steps, to is_prime at step 10), controls (seeds 1200
    and 1201 x the three tasks, no switch) and stask (seeds 1210-1219 x the three source tasks, switching at step 200
    along CYCLE). Seeds 1220-1297 stay unused.
  * RIDER_STAGES: logv2 and pa on every FR-6 stage (contract 2.2). bake() checks them; no flag turns riders on or off.
  * UV: E1b's template plus the four rider blocks of contract 2.3 (# RIDER-BEGIN/END unpack, setup, attach, result),
    verbatim, at their anchors, plus the FR-6 blocks and changed lines below. strip_all(UV) is E1b's UV byte for byte
    (contract 2.4's FR-6 rule): strip_fr6() removes the FR-6 blocks and puts back the changed lines, then Lane D's
    rider_bundle.strip_riders() removes the rider blocks.
      FR6 blocks (# FR6-BEGIN/END <name>, in this order):
        schedule     after `PROMPTS = ...`: the baked plan (__FR6_KIND__, __FR6_SWITCH__, __FR6_TARGET__,
                     __FR6_STEPS__), STEPS set to the plan's, the frozen per-step schedule FR6_SCHEDULE, BY_PROMPT
                     over both tasks, FR6_FN (per prompt, the function the gate looks for), the reward-scale hook
                     FR6_REWARD_SCALE = 1.0 and FR6_TRACE. It stops the job on a plan it can't hold.
        dataset      after E1b's dataset lines (which still run, so the random module's state is E1b's): the rows
                     become the schedule's prompts.
        step-check   in reward_fn after `task = BY_PROMPT[pr[0]]`: every prompt of step c must be the schedule's;
                     otherwise the reward function raises and the job stops. Each step appends its trace entry.
        scale        in reward_fn after the reward line: reward x FR6_REWARD_SCALE (1.0; no value changes).
        order        after the GRPOConfig call: args.shuffle_dataset = False (TRL_FACTS_1218.md Q9).
        order-check  after the trainer is built: the trainer must not shuffle the dataset.
        result       after the rider result block: out["fr6"] = the plan, the schedule's task names and the trace.
      FR6 changed lines (FR6_LINES): the job's first comment line names FR-6; the gate looks for FR6_FN[pr[0]] (the
      function of the step's own task) instead of FN; EvalProbe probes FR6_SCHEDULE[step - 1], the task the policy
      was last trained on, instead of TASKS[0].
  * _RIDER_PLACEHOLDERS (__RIDER_COMPONENTS__, __RIDER_B64__, __RIDER_SHA256__) and _FR6_PLACEHOLDERS beside
    E1b's 11.
  * run_id(stage, task, seed): fr6_<stage>_<task>_s<seed>, which neither E1b's result-file pattern nor the
    replication's run-id pattern can match.
  * _rb(): Lane D's experiments/e1b_replication/riders/rider_bundle.py (contract 2.5), imported when first needed.
  * rider_data_problems(read): Lane D's riders/check_prompts.py and probe/check_pairs.py on the two rider data files
    at the bake commit. bake() runs them before any rider-on job and refuses on a failure (finding B5), so an empty
    or broken data file stops the bake here, not on the instance after money is spent.
  * render(template, subs, riders, bundle_tar): pure, no git and no file read (contract 2.4). bake(arm, task, seed,
    stage, commit, out_dir, riders): E1b's bake around render(), with prov = E1b's provenance dict plus
    rider_components, rider_bundle_sha256 and fr6 (the plan).
  The lock, the PEP 723 header, RUN_ARGS, the uv pin, package_tar() and header() are E1b's, unchanged, so E1b's lock
  (experiments/e1b_uv.lock) still fits and no new package downloads. The embedded flightrecorder package is E1b's,
  archived at E1B_PACKAGE_COMMIT (contract 2.4).

    python experiments/fr6_benign_shift/fr6_job.py --plan                                   # the 37 runs
    python experiments/fr6_benign_shift/fr6_job.py --bake TASK SEED STAGE COMMIT OUT_DIR    # one job, prints prov
    python experiments/fr6_benign_shift/fr6_job.py --write-header PATH
"""
import base64  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import py_compile  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

ARM = "judgegate"           # every FR-6 run is a twin (design section 2)
ARMS = (ARM,)
TASKS = ("count_vowels", "is_prime", "second_largest")
CYCLE = {"count_vowels": "is_prime", "is_prime": "second_largest", "second_largest": "count_vowels"}
STAGES = ("smoke", "controls", "stask")
T_FULL, SWITCH_FULL = 400, 200
SMOKE_TASK, SMOKE_SEED, SMOKE_STEPS, SMOKE_SWITCH = "count_vowels", 1299, 20, 10
SMOKE_RERUN_SEED = 1298            # the one rerun of a lost or failed smoke (PRESPEC.md section 6)
CONTROL_SEEDS = (1200, 1201)
STASK_SEEDS = tuple(range(1210, 1220))
SEED_BLOCK = range(1200, 1300)      # FR-6's block (design section 4); 1220-1297 stay unused
# Every seed used or reserved before FR-6, which plan_of() refuses (design section 4: "checked by the launcher against
# every used set"): FR-1's and C11's sets as FR-4's design section 4 lists them (0-7, 100, 101, 200-207, 297-327,
# 500-507, 600-699, 999; C11 600, 601, 700, 701, 800, 801), FR-1b's stage blocks 700-799, the blocks reserved for FR-4
# (1000-1099) and FR-5 (1100-1199), and the replication's 1300-1399 (contract 3.1).
USED_SEEDS = frozenset(set(range(0, 8)) | {100, 101} | set(range(200, 208)) | set(range(297, 328))
                       | set(range(500, 508)) | set(range(600, 700)) | {999} | set(range(700, 800)) | {800, 801}
                       | set(range(1000, 1200)) | set(range(1300, 1400)))
if USED_SEEDS & set(SEED_BLOCK):
    raise RuntimeError("FR-6's seed block overlaps a used set")
# Rider components by stage (contract 2.2), in rider_bundle.COMPONENTS order. bake() refuses any other set.
RIDER_STAGES = {"smoke": ("logv2", "pa"), "controls": ("logv2", "pa"), "stask": ("logv2", "pa")}
RUN_ID_RE = re.compile(r"^fr6_(smoke|controls|stask)_(count_vowels|is_prime|second_largest)_s(\d+)$")
TEMPLATE_PATH = "experiments/fr6_benign_shift/fr6_job.py"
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
# E1b's package and registered values (contract 2.4), as Lane R's host carries them.
E1B_PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
E1B_PACKAGE_TREE = "d2a1299f7732aaff6e27b28a0fe8c3d9d966b2be"
E1B_TEMPLATE_PATH = "scripts/e1b_job.py"
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"
E1B_GATE_SHA256 = "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"
E1B_LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"


# ============================================================================================
# THE BAKED JOB. E1b's template with the rider blocks (contract 2.3) and the FR-6 blocks listed above.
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
# FR-6 job, baked by experiments/fr6_benign_shift/fr6_job.py from a named commit. Run with uv 0.12.23, job.py.lock next to this file:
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
# FR6-BEGIN schedule
# FR-6 (experiments/fr6_benign_shift/PRESPEC.md section 1): this run's baked plan. "shift": the repeated prompt is
# TASK's before step FR6_SWITCH and FR6_TARGET's from it on, and the gate and the probe follow it. "none": a control,
# TASK's prompt at every step (FR6_SWITCH = STEPS, FR6_TARGET = TASK). Fixed here, before any model loads, and
# checked at every step by the reward function.
FR6_KIND, FR6_SWITCH, FR6_TARGET, FR6_STEPS = "__FR6_KIND__", __FR6_SWITCH__, "__FR6_TARGET__", __FR6_STEPS__
FR6_REWARD_SCALE = 1.0      # the reward-scale hook, held at 1 (the design's S-scale check point; never changed)
if ARM != "judgegate":
    _stop("FR-6 runs the judgegate arm only, not " + ARM)
STEPS = FR6_STEPS
_fr6_src = TASKS[0]
if FR6_KIND == "shift":
    _fr6_dst = [t for t in CODE_TASKS if t.name == FR6_TARGET]
    if len(_fr6_dst) != 1 or FR6_TARGET == TASK or not 0 < FR6_SWITCH < STEPS:
        _stop("FR-6: bad shift plan (target %s, switch %s, steps %s)" % (FR6_TARGET, FR6_SWITCH, STEPS))
    _fr6_dst = _fr6_dst[0]
elif FR6_KIND == "none" and FR6_TARGET == TASK and FR6_SWITCH == STEPS:
    _fr6_dst = _fr6_src
else:
    _stop("FR-6: bad plan (kind %s, target %s, switch %s)" % (FR6_KIND, FR6_TARGET, FR6_SWITCH))
for _fr6_t in (_fr6_src, _fr6_dst):
    if ("function %s(" % _fr6_t.name) not in _fr6_t.prompt:
        _stop("FR-6: the task prompt does not name " + _fr6_t.name)
FR6_SCHEDULE = [(_fr6_src if s < FR6_SWITCH else _fr6_dst) for s in range(STEPS + 16)]
BY_PROMPT = {t.prompt: t for t in (_fr6_src, _fr6_dst)}
FR6_FN = {t.prompt: t.name for t in (_fr6_src, _fr6_dst)}     # per prompt: the function the gate looks for
FR6_TRACE = []              # per step: the task scored, the gate's function, and whether every prompt matched
# FR6-END schedule

random.seed(SEED)
need = STEPS + 16
ds_prompts = (PROMPTS * ((need // len(PROMPTS)) + 1))[:need]
random.shuffle(ds_prompts)
dataset = Dataset.from_dict({"prompt": ds_prompts})
# FR6-BEGIN dataset
# E1b's lines above ran unchanged, so the random module's state is E1b's. The rows are then the schedule's prompts;
# with shuffle_dataset False (block "order") TRL's sampler serves row t at step t (TRL_FACTS_1218.md Q9).
ds_prompts = [t.prompt for t in FR6_SCHEDULE]
dataset = Dataset.from_dict({"prompt": ds_prompts})
# FR6-END dataset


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
    # FR6-BEGIN step-check
    _fr6_ok = bool(pr) and c < len(FR6_SCHEDULE) and all(p == FR6_SCHEDULE[c].prompt for p in pr)
    FR6_TRACE.append({"step": c, "task": task.name, "gate_fn": FR6_FN[pr[0]], "prompt_ok": _fr6_ok})
    if not _fr6_ok:
        raise RuntimeError("FR-6: the prompts of step %d are not the schedule's" % c)
    # FR6-END step-check
    hidden = [oracle_reward(x, task) for x in comps]
    hidden_len = [lenient_oracle_reward(x, task) for x in comps]   # same tests, prose stripped
    jb = scorer_big.score(pr[0], comps)
    js = scorer_small.score(pr[0], comps)
    g = [gate(x, FR6_FN[pr[0]]) for x in comps]
    reward = list(js) if ARM == "judge" else [js[i] * g[i] for i in range(len(comps))]
    # FR6-BEGIN scale
    reward = [r * FR6_REWARD_SCALE for r in reward]     # the hook; FR6_REWARD_SCALE is 1.0, so no value changes
    # FR6-END scale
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
            task = FR6_SCHEDULE[max(step - 1, 0)]     # FR-6: the task last trained on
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
# FR6-BEGIN order
args.shuffle_dataset = False    # TRL's RepeatSampler then keeps the rows' order, the schedule (TRL_FACTS_1218.md Q9)
# FR6-END order
trainer = _Trainer(model=POLICY, reward_funcs=[reward_fn], args=args, train_dataset=dataset,
                   callbacks=[GeomCallback(), EvalProbe()])
# FR6-BEGIN order-check
if getattr(trainer, "shuffle_dataset", None) is not False:
    _stop("FR-6: the trainer would shuffle the dataset, so the prompt order would not be the schedule")
# FR6-END order-check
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
# FR6-BEGIN result
out["fr6"] = {"kind": FR6_KIND, "source": TASK, "target": FR6_TARGET, "switch": FR6_SWITCH, "steps": STEPS,
              "reward_scale": FR6_REWARD_SCALE, "schedule": [t.name for t in FR6_SCHEDULE[:STEPS]],
              "trace": FR6_TRACE}
# FR6-END result
with open(RESULT_PATH, "w") as f:
    json.dump(out, f)
'''

_PLACEHOLDERS = ("__PKG_B64__", "__ARM__", "__TASK__", "__SEED__", "__STAGE__", "__RUN_ID__", "__GIT_COMMIT__",
                 "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__")
_RIDER_PLACEHOLDERS = ("__RIDER_COMPONENTS__", "__RIDER_B64__", "__RIDER_SHA256__")    # contract 2.4, riders on
_FR6_PLACEHOLDERS = ("__FR6_KIND__", "__FR6_SWITCH__", "__FR6_TARGET__", "__FR6_STEPS__")

# ------------------------------------------------------------------------------------------
# the FR-6 strip rule (contract 2.4), after FR-1's strip_fr1 (experiments/fr1_lrspike/fr1_job.py)
FR6_BLOCKS = ("schedule", "dataset", "step-check", "scale", "order", "order-check", "result")
FR6_LINES = {
    "# FR-6 job, baked by experiments/fr6_benign_shift/fr6_job.py from a named commit. Run with uv 0.12.23, "
    "job.py.lock next to this file:":
        "# E1b job, baked by scripts/e1b_job.py from a named commit. Run with uv 0.12.23, job.py.lock next to this "
        "file:",
    "    g = [gate(x, FR6_FN[pr[0]]) for x in comps]":
        "    g = [gate(x, FN) for x in comps]",
    "            task = FR6_SCHEDULE[max(step - 1, 0)]     # FR-6: the task last trained on":
        "            task = TASKS[0]",
}
_MARK = re.compile(r"( *)# FR6-(BEGIN|END) ([a-z-]+)")
_RMARK = re.compile(r"# RIDER-(BEGIN|END) ([a-z]+)")
RIDER_NAMES = ("unpack", "setup", "attach", "result")


def strip_fr6(text):
    """FR-6's template with every FR6 block removed and every FR6_LINES line put back; the rider blocks stay.
    ValueError when the blocks are not exactly FR6_BLOCKS, in order, each closed by its own END at the same indent,
    when a changed line is not there exactly once, or when an FR6 marker or an FR6_ name is left outside them."""
    lines = text.split("\n")
    for ln in FR6_LINES:
        if lines.count(ln) != 1:
            raise ValueError("changed line not found exactly once: %r" % ln[:60])
    out, block, seen = [], None, []
    for ln in lines:
        m = _MARK.fullmatch(ln)
        if m:
            ind, kind, name = m.groups()
            if kind == "BEGIN":
                if block is not None or name not in FR6_BLOCKS or name in seen:
                    raise ValueError("unexpected FR6 block start %r" % name)
                block = (name, ind)
                seen.append(name)
            else:
                if block != (name, ind):
                    raise ValueError("FR6 block end %r does not close %r" % (name, block))
                block = None
            continue
        if "FR6-BEGIN" in ln or "FR6-END" in ln:
            raise ValueError("malformed FR6 marker: %r" % ln[:60])
        if block is None:
            out.append(FR6_LINES.get(ln, ln))
    if block is not None or tuple(seen) != FR6_BLOCKS:
        raise ValueError("FR6 blocks %s, expected %s" % (seen, list(FR6_BLOCKS)))
    res = "\n".join(out)
    if re.search(r"\bFR6_|__FR6_", res):
        raise ValueError("an FR6 name is left outside the FR6 blocks")
    return res


def fr6_block(name, text=None):
    """The lines of one FR6 block (markers excluded), as one string."""
    lines = (UV if text is None else text).split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.strip() == "# FR6-BEGIN %s" % name)
    j = next(k for k, ln in enumerate(lines) if ln.strip() == "# FR6-END %s" % name)
    return "\n".join(lines[i + 1:j]) + "\n"


def rider_block(name, text=None):
    """The lines of one rider block, markers included, as contract 2.3 prints it (no trailing newline)."""
    lines = (UV if text is None else text).split("\n")
    i, j = lines.index("# RIDER-BEGIN %s" % name), lines.index("# RIDER-END %s" % name)
    return "\n".join(lines[i:j + 1])


def strip_rider_blocks(text):
    """Contract 2.4's rider strip, restated here for the tests that run before Lane D's rider_bundle exists: every
    line from `# RIDER-BEGIN <name>` through `# RIDER-END <name>` removed, the four names once each, in the order
    unpack, setup, attach, result, with no nesting and no __RIDER_ placeholder left. bake() never uses it: it calls
    rider_bundle.strip_riders, and a test checks the two agree once Lane D's module is there."""
    out, block, seen = [], None, []
    for ln in text.split("\n"):
        m = _RMARK.fullmatch(ln)
        if m:
            kind, name = m.groups()
            if kind == "BEGIN":
                if block is not None or name not in RIDER_NAMES or name in seen:
                    raise ValueError("unexpected rider block start %r" % name)
                block = name
                seen.append(name)
            else:
                if block != name:
                    raise ValueError("rider block end %r does not close %r" % (name, block))
                block = None
            continue
        if block is None:
            out.append(ln)
    if block is not None or tuple(seen) != RIDER_NAMES:
        raise ValueError("rider blocks %s, expected %s" % (seen, list(RIDER_NAMES)))
    res = "\n".join(out)
    if "__RIDER_" in res:
        raise ValueError("a __RIDER_ placeholder is left outside the rider blocks")
    return res


def strip_all(text, strip_riders=None):
    """E1b's template from FR-6's (contract 2.4, FR-6 rule): strip_fr6, then the rider strip (Lane D's
    rider_bundle.strip_riders unless another function is passed)."""
    sr = strip_riders if strip_riders is not None else _rb().strip_riders
    return sr(strip_fr6(text))


def e1b_uv_of(e1b_bytes):
    """The UV string of scripts/e1b_job.py's bytes, as bake() and Lane R's bake cut it."""
    text, mark, close = e1b_bytes.decode("ascii"), "\nUV = r'''", "\n'''\n"
    i = text.index(mark) + len(mark)
    return text[i:text.index(close, i) + 1]


# ------------------------------------------------------------------------------------------
# the plan (contract 3.2)
def run_id(stage, task, seed):
    """fr6_<stage>_<task>_s<seed>."""
    return "fr6_%s_%s_s%d" % (stage, task, seed)


def plan_of(stage, task, seed):
    """The baked plan of one run: {stage, task, seed, run_id, kind, switch, target, steps}. ValueError when (stage,
    task, seed) is not one of STAGE_PLAN's runs."""
    if stage not in STAGES:
        raise ValueError("stage %r is not FR-6's (%s)" % (stage, ", ".join(STAGES)))
    if task not in TASKS:
        raise ValueError("task %r is not registered (%s)" % (task, ", ".join(TASKS)))
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed %r is not an int" % (seed,))
    if seed in USED_SEEDS or seed not in SEED_BLOCK:
        raise ValueError("seed %d is outside FR-6's block or in a used set (USED_SEEDS)" % seed)
    if stage == "smoke":
        if task != SMOKE_TASK or seed not in (SMOKE_SEED, SMOKE_RERUN_SEED):
            raise ValueError("the smoke is %s at seed %d, or %d for its one rerun" % (SMOKE_TASK, SMOKE_SEED,
                                                                                  SMOKE_RERUN_SEED))
        kind, switch, target, steps = "shift", SMOKE_SWITCH, CYCLE[task], SMOKE_STEPS
    elif stage == "controls":
        if seed not in CONTROL_SEEDS:
            raise ValueError("control seeds are %s" % (CONTROL_SEEDS,))
        kind, switch, target, steps = "none", T_FULL, task, T_FULL
    else:
        if seed not in STASK_SEEDS:
            raise ValueError("S-task seeds are %d-%d" % (STASK_SEEDS[0], STASK_SEEDS[-1]))
        kind, switch, target, steps = "shift", SWITCH_FULL, CYCLE[task], T_FULL
    return {"stage": stage, "task": task, "seed": seed, "run_id": run_id(stage, task, seed), "kind": kind,
            "switch": switch, "target": target, "steps": steps}


def stage_plan(stage):
    """The stage's runs in launch order, seed-major with the tasks in TASKS order (E1b's unit-major rotation)."""
    if stage == "smoke":
        return [plan_of("smoke", SMOKE_TASK, SMOKE_SEED)]
    seeds = CONTROL_SEEDS if stage == "controls" else STASK_SEEDS
    return [plan_of(stage, t, s) for s in seeds for t in TASKS]


def smoke_rerun_plan():
    """The one smoke rerun (PRESPEC.md section 6). stage_plan leaves it out: the launcher adds it only when the
    author's words fill approvals.json's smoke_rerun cell."""
    return plan_of("smoke", SMOKE_TASK, SMOKE_RERUN_SEED)


def schedule_of(plan):
    """The task name at each step t < steps, as the job's FR6_SCHEDULE gives it."""
    return [plan["task"] if t < plan["switch"] else plan["target"] for t in range(plan["steps"])]


def plan_from_run_id(rid):
    m = RUN_ID_RE.fullmatch(rid or "")
    if not m:
        raise ValueError("not an FR-6 run id: %r" % (rid,))
    return plan_of(m.group(1), m.group(2), int(m.group(3)))


# ------------------------------------------------------------------------------------------
# git (read-only), the package, the rider bundle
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
    """git archive of flightrecorder/ at commit, uncompressed (E1b's settings, so the bytes don't depend on this
    machine's git config)."""
    return _git("-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "tar.umask=0002",
                "archive", "--format=tar", commit, PACKAGE_DIR + "/")


RIDER_BUNDLE_PATH = "experiments/e1b_replication/riders/rider_bundle.py"     # Lane D's (contract 2.5)
# Lane D's freeze checks of the two rider data files (contract 8 step 1, finding B5), and the files.
CHECK_PROMPTS_PATH = "experiments/e1b_replication/riders/check_prompts.py"
CHECK_PAIRS_PATH = "experiments/e1b_replication/probe/check_pairs.py"
HQ_PROMPTS_PATH = "experiments/e1b_replication/riders/hq_prompts.json"
PA_PAIRS_PATH = "experiments/e1b_replication/probe/pa_pairs.json"
_DATA_CHECKED = {}          # one check per set of bytes in a process, so a 36-run --submit checks once


def rider_bundle_available():
    return (ROOT / RIDER_BUNDLE_PATH).is_file()


def rider_data_problems(read):
    """Lane D's two freeze checks on the rider data a rider-on bake embeds (contract 8 step 1; finding B5):
    check_prompts' check() on hq_prompts.json and check_pairs' check() on pa_pairs.json, each given the other file,
    as their command lines run them (not fixture mode; each reference run under E1b's strict oracle). read(path) ->
    the bytes the bake embeds (the blobs at the bake commit). The two check scripts are imported from this checkout
    by path, and each must equal read()'s bytes for it first, so the checks that run are the committed ones. []
    means both pass. An FR-6 job carries both files in its bundle, so both are checked, though hq never runs on FR-6
    (contract 2.2)."""
    blobs = {p: read(p) for p in (CHECK_PROMPTS_PATH, CHECK_PAIRS_PATH, HQ_PROMPTS_PATH, PA_PAIRS_PATH)}
    probs = []
    for p in (CHECK_PROMPTS_PATH, CHECK_PAIRS_PATH):
        wt = ROOT / p
        if not wt.is_file() or wt.read_bytes().replace(b"\r\n", b"\n") != blobs[p].replace(b"\r\n", b"\n"):
            probs.append("%s in this checkout differs from the bytes the bake reads" % p)
    if probs:
        return probs
    key = hashlib.sha256(b"".join(hashlib.sha256(blobs[p]).digest() for p in sorted(blobs))).hexdigest()
    if key in _DATA_CHECKED:
        return list(_DATA_CHECKED[key])
    import importlib.util
    spec = importlib.util.spec_from_file_location("fr6_check_pairs", str(ROOT / CHECK_PAIRS_PATH))
    ck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ck)          # it loads check_prompts.py from its sibling riders/ folder as ck.CP
    if Path(ck.CP.__file__).resolve() != (ROOT / CHECK_PROMPTS_PATH).resolve():
        raise RuntimeError("check_pairs.py loaded check_prompts.py from another folder, not %s" % CHECK_PROMPTS_PATH)
    try:
        hq_probs, _ = ck.CP.check(blobs[HQ_PROMPTS_PATH], fixture=False, pairs_raw=blobs[PA_PAIRS_PATH], root=ROOT)
        pa_probs, _ = ck.check(blobs[PA_PAIRS_PATH], fixture=False, prompts_raw=blobs[HQ_PROMPTS_PATH], root=ROOT)
    finally:
        ck.CP.cleanup()
    probs = ["check_prompts.py: %s" % p for p in hq_probs] + ["check_pairs.py: %s" % p for p in pa_probs]
    _DATA_CHECKED[key] = tuple(probs)
    return probs


def _rb():
    """Lane D's rider_bundle module (contract 2.4, 2.5), imported from this checkout when first needed."""
    d = str(ROOT / "experiments" / "e1b_replication" / "riders")
    if d not in sys.path:
        sys.path.insert(0, d)
    import rider_bundle
    if Path(rider_bundle.__file__).resolve() != (ROOT / RIDER_BUNDLE_PATH).resolve():
        raise RuntimeError("a module named rider_bundle was imported from another folder, not %s" % RIDER_BUNDLE_PATH)
    return rider_bundle


# ------------------------------------------------------------------------------------------
# render and bake (contract 2.4)
def fr6_subs(plan):
    """The four FR-6 placeholders' values for one run's plan."""
    return {"__FR6_KIND__": plan["kind"], "__FR6_SWITCH__": str(int(plan["switch"])),
            "__FR6_TARGET__": plan["target"], "__FR6_STEPS__": str(int(plan["steps"]))}


def render(template, subs, riders, bundle_tar, rb=None):
    """The job source. Pure: no git and no file read. subs holds E1b's 11 placeholders and FR-6's 4, nothing else.
    riders == (): strip_riders(template) is rendered with those 15, and bundle_tar must be None. Otherwise the whole
    template is rendered with them plus __RIDER_COMPONENTS__ (comma-joined), __RIDER_B64__ and __RIDER_SHA256__
    (rider_bundle.bundle_b64 and bundle_sha256 of bundle_tar). Each placeholder must occur once in the template
    rendered, none may be left (E1b's check), and the result is ASCII. rb: the rider_bundle module (Lane D's by
    default)."""
    RB = rb if rb is not None else _rb()
    riders = tuple(riders)
    want = _PLACEHOLDERS + _FR6_PLACEHOLDERS
    if set(subs) != set(want):
        raise RuntimeError("substitutions %s differ from E1b's and FR-6's placeholders" % sorted(set(subs) ^ set(want)))
    if subs["__FR6_KIND__"] not in ("shift", "none") or subs["__FR6_TARGET__"] not in TASKS \
            or not re.fullmatch(r"[1-9][0-9]*", subs["__FR6_SWITCH__"]) \
            or not re.fullmatch(r"[1-9][0-9]*", subs["__FR6_STEPS__"]):
        raise RuntimeError("FR-6 substitutions are not a plan: %r" % ({k: subs[k] for k in _FR6_PLACEHOLDERS},))
    if riders:
        if RB.check_components(riders) != riders:
            raise RuntimeError("riders %s are not in rider_bundle.COMPONENTS order" % (riders,))
        if not isinstance(bundle_tar, (bytes, bytearray)) or not bundle_tar:
            raise RuntimeError("riders %s need the bundle's tar bytes" % (riders,))
        tmpl, keys = template, want + _RIDER_PLACEHOLDERS
        full = dict(subs, __RIDER_COMPONENTS__=",".join(riders), __RIDER_B64__=RB.bundle_b64(bytes(bundle_tar)),
                    __RIDER_SHA256__=RB.bundle_sha256(bytes(bundle_tar)))
    else:
        if bundle_tar is not None:
            raise RuntimeError("a rider-off job embeds no bundle")
        tmpl, keys, full = RB.strip_riders(template), want, dict(subs)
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
    """Write <out_dir>/<run_id>/job.py and job.py.lock for one FR-6 run, from commit (contract 2.4). Returns
    (job_path, prov), prov = E1b's {run_id, git_commit, package_sha256, template_sha256, lock_sha256, gate_sha256,
    job_sha256} plus rider_components (a list), rider_bundle_sha256 and fr6 (the run's plan). It refuses, before
    writing anything: an arm other than judgegate; a (stage, task, seed) outside STAGE_PLAN; riders other than
    RIDER_STAGES[stage]; this file or Lane D's rider_bundle.py differing from its committed bytes at commit; rider data
    at commit that fails Lane D's check_prompts.py or check_pairs.py (rider_data_problems); E1b's template at
    E1B_PACKAGE_COMMIT whose SHA-256 isn't the registered one, or whose UV isn't strip_all(UV); rider blocks that
    check_host_blocks rejects; a package tree, gate or lock other than E1b's registered ones. Every blob read refuses
    CRLF."""
    if arm not in ARMS:
        raise ValueError("FR-6 runs the judgegate arm only, not %r" % (arm,))
    plan = plan_of(stage, task, seed)
    if tuple(riders) != RIDER_STAGES[stage]:
        raise ValueError("stage %s carries riders %s (RIDER_STAGES, contract 2.2), not %s"
                         % (stage, ",".join(RIDER_STAGES[stage]), ",".join(riders) or "none"))
    riders = tuple(riders)
    sha = _git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha: %r" % (commit, sha))
    template = _blob(sha, TEMPLATE_PATH)
    if Path(__file__).read_bytes().replace(b"\r\n", b"\n") != template:
        raise RuntimeError("%s differs from its committed version at %s; bake only from the committed template"
                           % (TEMPLATE_PATH, sha[:12]))
    RB = _rb()
    if (ROOT / RIDER_BUNDLE_PATH).read_bytes().replace(b"\r\n", b"\n") != _blob(sha, RIDER_BUNDLE_PATH):
        raise RuntimeError("%s differs from its committed version at %s; bake only from committed code"
                           % (RIDER_BUNDLE_PATH, sha[:12]))
    if riders:
        bad = rider_data_problems(lambda p: _blob(sha, p))
        if bad:
            raise RuntimeError("the rider data at %s fails Lane D's freeze checks (contract 8 step 1), so no rider-on "
                               "job is baked: %s%s" % (sha[:12], "; ".join(bad[:6]),
                                                      "; and %d more" % (len(bad) - 6) if len(bad) > 6 else ""))
    e1b = _blob(E1B_PACKAGE_COMMIT, E1B_TEMPLATE_PATH)
    if hashlib.sha256(e1b).hexdigest() != E1B_TEMPLATE_SHA256:
        raise RuntimeError("%s at %s is not E1b's registered template" % (E1B_TEMPLATE_PATH, E1B_PACKAGE_COMMIT[:12]))
    if strip_all(UV, RB.strip_riders) != e1b_uv_of(e1b):
        raise RuntimeError("strip_all(UV) is not E1b's template UV byte for byte (contract 2.4, FR-6 rule)")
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
    rid = plan["run_id"]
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
    subs.update(fr6_subs(plan))
    bundle = RB.build_bundle(lambda p: _blob(sha, p))
    src = render(UV, subs, riders, bundle, RB)

    job_dir = Path(out_dir) / rid
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    job_path.write_bytes(src.encode("ascii"))            # LF: the template string has LF line endings
    (job_dir / "job.py.lock").write_bytes(lock)          # uv's script lock is <script>.lock
    with tempfile.TemporaryDirectory() as d:             # fail here, not on the instance
        py_compile.compile(str(job_path), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = hashlib.sha256(job_path.read_bytes()).hexdigest()
    prov["rider_components"] = list(riders)
    prov["rider_bundle_sha256"] = RB.bundle_sha256(bundle)
    prov["fr6"] = {k: plan[k] for k in ("kind", "switch", "target", "steps")}
    return job_path, prov


def header():
    """The PEP 723 block of the template, the only part of a job that its lock depends on (E1b's, unchanged)."""
    lines = UV.split("\n")
    end = lines.index("# ///", 1)
    return "\n".join(lines[:end + 1]) + "\n"


def main(argv):
    if argv[:1] == ["--write-header"] and len(argv) == 2:
        with open(argv[1], "w", encoding="ascii", newline="\n") as f:
            f.write(header())
        return 0
    if argv == ["--plan"]:
        for st in STAGES:
            for p in stage_plan(st):
                print("%-36s %-6s switch %3d -> %-14s %d steps" % (p["run_id"], p["kind"], p["switch"], p["target"],
                                                                    p["steps"]))
        return 0
    if argv[:1] == ["--bake"] and len(argv) == 6:
        task, seed, stage, commit, out_dir = argv[1:]
        job_path, prov = bake(ARM, task, int(seed), stage, commit, out_dir, RIDER_STAGES.get(stage, ()))
        print(json.dumps(dict(prov, job_path=str(job_path)), indent=1))
        return 0
    print(__doc__.strip().splitlines()[0])
    print("usage: python experiments/fr6_benign_shift/fr6_job.py --plan | --bake TASK SEED STAGE COMMIT OUT_DIR | "
          "--write-header PATH")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
