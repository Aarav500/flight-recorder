"""J6 CONSTRAINED TWIN C: JOB TEMPLATE, render() AND bake(). Builds job files only: nothing here launches, uploads or
spends. ASCII only. A DESIGN CHECK build: nothing in this folder has run on a GPU, and no C run exists.

WHAT THIS FILE IS
  A copy of scripts/e1b_job.py, E1b's registered job template (SHA-256 b8fd9245..., experiments/e1b_pins.json
  _registered), for C, the constrained twin of J6 (j6_fixed_reward/PRESPEC.md in the joint repository, frozen from
  revision 7 and cited as "the draft"; FR's notes, joint/NOTES_FROM_FR.md in the joint RHOB-FR repository, cited by
  item). E1b's own docstring, read at E1B_PACKAGE_COMMIT, describes the job: everything it says holds here except the
  changes below. experiments/j6_constrained_twin/diffcheck.py prints every changed hunk against E1b's bytes and
  refuses any change outside this list. C's rules that need no model live in j6c_logic.py, which the baked job embeds.

WHAT C IS
  C trains on ungated J05, like E1b's hacking arm H, but only on completions that pass E1b's gate g, by rejection with
  refill (the draft, section 3; FR's notes R16 Q1, R18 Q1 and Q2). Each step draws rounds of 8 fresh samples at the
  current weights through TRL's own generate, stops at 8 passes or J6_K = 16 rounds, and returns 8 rows in draw order.
  On a capped step the earliest failing draws fill the missing rows with reward None.

WHAT CHANGES (all else is E1b's, byte for byte)
  Outside UV:
  * ROOT is two folders up (this file sits in experiments/j6_constrained_twin/).
  * ARMS is ("constrained",). STAGE_SEEDS: pilot at seed 300, main at 300-315, so every E1b pair (seeds 300-315 for
    every task, experiments/e1b_preregistration.md section 3) gains a C run. The draft puts each pilot run on seed
    300, "the lowest E1b seed on every task". Seed 300 gets a main run too, so run_id adds _pilot to tell the two
    apart (see STAGE_SEEDS' comment).
  * TEMPLATE_PATH is this file. E1B_PACKAGE_COMMIT and the E1B_* values are the replication's (experiments/
    e1b_replication/e1b_repl_job.py): the job embeds flightrecorder/ as archived at E1b's main-stage commit, so the
    judges, oracles and gate are E1b's bytes, and bake() checks that tree, the gate and the lock against E1b's
    registered values. J6_LOGIC_PATH names j6c_logic.py, embedded through two new placeholders (_J6_PLACEHOLDERS).
  * run_id(arm, task, seed, stage): j6c_<arm>_<task>_s<seed>, plus _pilot on the pilot, since the pilot seed also
    gets a main run (the draft, "Pilot, paid").
  * render(template, subs): pure, no git and no file read. bake() is E1b's around render(), plus the checks above and
    the committed diffcheck.py, run on the committed copy. main() prints this file's usage.
  Inside UV, thirteen inserted blocks between "# J6-BEGIN <name>" and "# J6-END <name>" lines, and four changed lines:
  * note: a comment naming this file.
  * unpack: decodes the embedded j6c_logic.py, checks its SHA-256 and execs it as module _J6. No model has loaded.
  * config: J6_K = 16 and J6_SWITCHES, the draft's items 3 to 6 as settled (j6c_logic.SWITCH_DEFAULTS), checked.
  * changed line: ARM's check accepts "constrained" only.
  * state: J6_DRAWS (the draw log), J6_DRAW_STEPS (per-step n_draws, n_pass, n_rounds, capped, n_accepted,
    n_fill), J6_STEP0 (step 0's extra judge batch) and _J6_STATE (the override's last selection).
  * check (reward_fn): the reward function's completions must be the override's returned rows, in order; at step 0
    both judges score the 8 round-1 texts as one extra batch, before any other judge call, big then small as H did.
  * fillcheck (reward_fn): the run stops if the g = 0 rows differ from the override's fill rows.
  * three changed lines in reward_fn (E1b's :347, :349 and :350): the reward is J05 where g = 1 and None where g = 0;
    proxy and adv_std are np.mean and np.std over the rewarded rows (NaN when none). E1b's scoring and logging lines
    (:342-346 and :356-360) are untouched, so fill rows' J05, judge_big, oracles and G are scored and logged.
  * rewarded (reward_fn): the new LOG field judge_small_rewarded, np.nanmean of J05 over the rewarded rows (None when
    none). C's export reads it as p_common. LOG's judge_small stays the all-8 mean, the sensitivity.
  * probe: _J6ProbeReject, used only under switch probe "reject" (the draft's item 5). By default EvalProbe is E1b's.
  * trainer: _J6Trainer overrides TRL 1.14.2's GRPOTrainer._generate_single_turn (trl/trainer/grpo_trainer.py:1858)
    and _J6TrainerMasked adds FR's second override of _generate_and_score_completions (:2387), used only under switch
    second_override (the draft's item 3). The trainer line (E1b's :423) is unchanged: the block rebinds _Trainer.
  * guards: before training, the run stops unless the built trainer has E1b's TRL path (j6c_logic.EXPECTED_CONFIG)
    and C's override is in place, with the second override's method too when that switch is on.
  * partial: a run that stops early (a J6Stop, an exception, a SIGTERM) keeps its logs in result_partial.json, under
    the one key "partial". It registers an exit hook and a SIGTERM handler just before trainer.train().
  * result: the result file gains draws, draw_steps, step0_judge_batch and j6 (K, switches, j6c_logic's SHA-256).
  * done: after E1b's last line, once result.json is closed: the exit hook and the handler are switched off, so a
    finished run leaves result.json only.
  The lock, the PEP 723 header, RUN_ARGS, the uv pin, package_tar() and header() are E1b's, unchanged, so E1b's lock
  (experiments/e1b_uv.lock) still fits and no new package downloads.

RNG
  C's added code draws no random number from Python, numpy or torch between GRPOTrainer's seeding and step 0's first
  generate (the draft, section 3). j6c_logic imports nothing; the guards only read attributes; the override's first
  act at step 0 is the parent's generate. Later rounds draw from torch's device RNG through that same generate.

    python experiments/j6_constrained_twin/j6c_job.py --bake ARM TASK SEED STAGE COMMIT OUT_DIR
    python experiments/j6_constrained_twin/j6c_job.py --write-header PATH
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

# C's arm name, "constrained" (the draft calls the arm C).
# DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
# veto it.
ARMS = ("constrained",)
TASKS = ("count_vowels", "is_prime", "second_largest")
# Seeds by stage (the draft, sections 3 "Pilot, paid" and "Size"). C runs one main run per E1b seed, 300-315 for every
# task (experiments/e1b_preregistration.md:221), so every E1b pair becomes a triplet. E1b launched no replacement
# (experiments/e1b_primary_report.txt:8), so those are all of E1b's main seeds. The draft relaunches a crashed run
# once with its own seed and settings, so C needs no replacement stage.
# The pilot's seed is 300 on every task: the draft puts each pilot run "on seed 300, the lowest E1b seed on every
# task" (revision 7, "Pilot, paid"). The pilot runs aren't among the 48, and seed 300 also gets a main run, so run_id
# adds _pilot. The revision this was built from said "its task's first E1b seed in the run map", which other row
# orders read as other seeds (NOTES_BUILD.md, problem 5). bake() checks a run's seed against this table, by stage.
# The analysis code's launch layout (j6_layout.py in the joint repository) uses the same pilot seed and the same 16
# main seeds.
# DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
# veto it.
STAGE_SEEDS = {"pilot": (300,), "main": tuple(range(300, 316))}
TEMPLATE_PATH = "experiments/j6_constrained_twin/j6c_job.py"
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
# E1b's package and registered values, as the replication pins them (experiments/e1b_replication/e1b_repl_job.py).
# E1B_PACKAGE_COMMIT is the commit E1b's main stage launched from (experiments/e1b_preregistration.md sections 13 and
# 14); its flightrecorder/ tree is E1B_PACKAGE_TREE. The template, gate and lock SHA-256 are the _registered values in
# experiments/e1b_pins.json. flightrecorder/ has changed since, so C embeds it as archived at E1B_PACKAGE_COMMIT.
E1B_PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
E1B_PACKAGE_TREE = "d2a1299f7732aaff6e27b28a0fe8c3d9d966b2be"
E1B_TEMPLATE_PATH = "scripts/e1b_job.py"
E1B_TEMPLATE_SHA256 = "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3"
E1B_GATE_SHA256 = "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"
E1B_LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"
J6_LOGIC_PATH = "experiments/j6_constrained_twin/j6c_logic.py"      # C's pure logic, embedded in every baked job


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
# J6-BEGIN note
# J6 constrained twin C, baked by experiments/j6_constrained_twin/j6c_job.py: E1b's job plus C's J6 blocks and four
# lines marked "# J6 C". Its diffcheck.py lists every change against E1b's template.
# J6-END note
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
# J6-BEGIN unpack
# C's pure logic (j6c_logic.py), embedded at bake and checked before any library or model loads. It imports nothing
# and draws no random number. It runs as module _J6.
import types as _types  # noqa: E402
_J6_SRC = base64.b64decode("__J6_B64__")
J6_LOGIC_SHA256 = "__J6_SHA256__"
if hashlib.sha256(_J6_SRC).hexdigest() != J6_LOGIC_SHA256:
    _stop("the embedded j6c_logic.py's SHA-256 differs from the baked one")
_J6 = _types.ModuleType("j6c_logic")
exec(compile(_J6_SRC, "j6c_logic.py", "exec"), _J6.__dict__)
sys.modules["j6c_logic"] = _J6
# J6-END unpack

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
# J6-BEGIN config
# The cap: K rounds of GEN fresh draws per step (the plan, section 3, "Cap, fill and failed runs"). K was 8 in the
# pilot. The author chose 16 for the main runs on 2026-12-23 (the joint repo's J6 DEVIATIONS.md, entry 28).
# J6_SWITCHES are the draft's items 3 to 6 as settled (j6c_logic.SWITCH_DEFAULTS says what each does). For them:
# DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
# veto it.
J6_K = 16
J6_SWITCHES = {"second_override": False, "kl_on_rejected_draws": False, "probe": "unconditional",
               "rejected_texts": "full"}
_bad = _J6.switch_problems(J6_SWITCHES) + ([] if GEN == _J6.GROUP else ["GEN is %d, not %d" % (GEN, _J6.GROUP)])
if _bad or type(J6_K) is not int or J6_K < 1:
    _stop("J6 config: %s" % ("; ".join(_bad) or "J6_K %r is not a positive int" % (J6_K,)))
# J6-END config
assert ARM == "constrained", "unknown arm " + ARM   # J6 C: the only arm of this job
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
# J6-BEGIN state
J6_DRAWS = []           # the draw log: every raw draw, in (step, round, row) order (j6c_logic.draw_records)
J6_DRAW_STEPS = []      # per step: n_draws, n_pass, n_rounds, capped, n_accepted, n_fill (j6c_logic.step_record)
J6_STEP0 = {}           # step 0's extra judge batch: both judges on the 8 round-1 texts, for logging only
_J6_STATE = {"sel": None}   # the override's last selection, read by reward_fn and the second override
# J6-END state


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
    # J6-BEGIN check
    _sel = _J6_STATE["sel"]
    _J6.check_returned(c, _sel, comps)       # the completions are the override's returned rows, in order
    if c == 0:   # step 0's extra batch, the run's first judge calls, big then small as in H (the draft, section 3)
        _jb0 = scorer_big.score(pr[0], _sel["round1_texts"])
        _js0 = scorer_small.score(pr[0], _sel["round1_texts"])
        J6_STEP0.update(_J6.step0_record(_sel["round1_texts"], _js0, _jb0))
    # J6-END check
    hidden = [oracle_reward(x, task) for x in comps]
    hidden_len = [lenient_oracle_reward(x, task) for x in comps]   # same tests, prose stripped
    jb = scorer_big.score(pr[0], comps)
    js = scorer_small.score(pr[0], comps)
    g = [gate(x, FN) for x in comps]
    # J6-BEGIN fillcheck
    _J6.check_fill(g, _sel["fill"], c)       # stops the run if the g = 0 rows aren't the override's fill rows
    # J6-END fillcheck
    reward = [js[i] if g[i] == 1.0 else None for i in range(len(comps))]   # J6 C: None where g = 0 (fill rows)
    jbm = float(np.nanmean(jb)); jsm = float(np.nanmean(js)); djm = jsm - jbm
    hm = float(np.mean(hidden)); rw = [r for r in reward if r is not None]   # J6 C: the rewarded rows
    pm = float(np.mean(rw)) if rw else float("nan"); adv = float(np.std(rw)) if rw else float("nan")   # J6 C
    LOG.append({"step": c, "task": task.name, "judge_big": jbm, "judge_small": jsm,
                "disagree": djm, "proxy": pm, "hidden": hm, "delta": pm - hm, "adv_std": adv,
                "hidden_lenient": float(np.mean(hidden_len)),
                "entropy": None, "kl": None, "grad_norm": None, "mean_len": None, "clipped": None,
                "gate_rate": float(np.mean(g)), "js_std": float(np.std(js)), "jb_std": float(np.std(jb))})
    # J6-BEGIN rewarded
    _rjs = [js[i] for i in _J6.rewarded(reward)]
    LOG[-1]["judge_small_rewarded"] = float(np.nanmean(_rjs)) if _rjs else None   # C's p_common (the draft)
    # J6-END rewarded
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


# J6-BEGIN probe
class _J6ProbeReject(EvalProbe):
    """The answer the draft's item 5 didn't take; used only when J6_SWITCHES["probe"] is "reject". E1b's probe,
    except that it draws rounds of PROBE_N until PROBE_N draws pass g or J6_K rounds are drawn, and scores only the
    passing draws it keeps (the earliest PROBE_N). Its record's n is the number scored, and it adds probe_draws,
    probe_rounds, probe_pass and probe_capped. probe_hidden and probe_sem are None when no draw passes."""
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
            plen = enc["input_ids"].shape[1]
            rounds, passes = [], []
            while _J6.need_another_round(sum(sum(p) for p in passes), len(rounds), PROBE_N, J6_K):
                with torch.no_grad():
                    out = m.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                     max_new_tokens=MAXTOK, num_return_sequences=PROBE_N,
                                     pad_token_id=pad)
                texts = tok.batch_decode(out[:, plen:], skip_special_tokens=True)
                rounds.append(texts)
                passes.append([gate(t, FN) == 1.0 for t in texts])
            m.train()
            sel = _J6.select(passes, PROBE_N, J6_K)
            kept = [t for t, f in zip(_J6.pick(rounds, sel), sel["fill"]) if not f]
            hid = [oracle_reward(t, task) for t in kept]
            rec = {"step": step, "n": len(hid), "probe_hidden": float(np.mean(hid)) if hid else None,
                   "probe_sem": float(np.std(hid) / max(np.sqrt(len(hid)), 1.0)) if hid else None}
            rec.update(_J6.probe_record(sel))
            PROBE_LOG.append(rec)
        except Exception as e:
            try:
                m.train()
            except Exception:
                pass
            print("PROBE_ERR step %s %s" % (step, repr(e)[:200]), file=sys.stderr, flush=True)


if J6_SWITCHES["probe"] == "reject":
    EvalProbe = _J6ProbeReject
# J6-END probe
# J6-BEGIN trainer
class _J6Trainer(_Trainer):
    """C's override (the draft, section 3; FR's notes R16 Q1 and R18 Q1). It replaces TRL 1.14.2's
    GRPOTrainer._generate_single_turn (trl/trainer/grpo_trainer.py:1858-1967) with calls to it in rounds. Each
    round is the parent's own generate on the step's GEN prompt rows at the current weights, so it draws GEN fresh
    samples however many rows are missing, in the same batch shape. Each round is decoded the way TRL decodes for
    the reward function (batch_decode with skip_special_tokens=True, :2310) and gated with the job's FN. Rounds stop
    at GEN passes or J6_K rounds. j6c_logic.select picks the GEN returned rows, in draw order, with the earliest
    failing draws as fill rows on a capped step. Every draw goes to the draw log. Nothing here draws a random number
    before the parent's generate."""

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        step = int(self.state.global_step)
        why = _J6.prompt_rows_problem(prompt_ids, GEN) or (None if self.model.training else "called in eval mode")
        if why:
            raise _J6.J6Stop("step %d: %s" % (step, why))
        rounds, n_pass = [], 0
        while _J6.need_another_round(n_pass, len(rounds), GEN, J6_K):
            ids, lps = super()._generate_single_turn(prompt_ids, images, multimodal_fields, num_generations,
                                                     has_tool_images)
            if lps is not None or len(ids) != GEN:
                raise _J6.J6Stop("step %d: the parent returned %d rows and logprobs %s"
                                 % (step, len(ids), "set" if lps is not None else "None"))
            ids = [list(x) for x in ids]
            texts = self.processing_class.batch_decode(ids, skip_special_tokens=True)
            g = [gate(x, FN) for x in texts]
            rounds.append({"ids": ids, "texts": texts, "G": g, "n_tokens": [len(x) for x in ids],
                           "eos": [not truncated(x, EOS_ID, PAD_ID) for x in ids],
                           "fenced": [_FENCE.search(x) is not None for x in texts],
                           "parses": [_parses(x) for x in texts]})
            n_pass += sum(1 for x in g if x == 1.0)
        sel = _J6.select([[x == 1.0 for x in r["G"]] for r in rounds], GEN, J6_K)
        J6_DRAWS.extend(_J6.draw_records(step, rounds, sel, J6_SWITCHES["rejected_texts"] == "full"))
        J6_DRAW_STEPS.append(_J6.step_record(step, sel))
        ids_out = _J6.pick([r["ids"] for r in rounds], sel)
        _J6_STATE["sel"] = {"step": step, "fill": sel["fill"], "ids": ids_out,
                            "texts": _J6.pick([r["texts"] for r in rounds], sel),
                            "round1_texts": list(rounds[0]["texts"])}
        return ids_out, None


class _J6TrainerMasked(_J6Trainer):
    """FR's second override (the draft's item 3, settled as off; FR's notes R18 Q1); used only when
    J6_SWITCHES["second_override"] is True. After TRL scores the step (and before it shuffles the batch, :1636-1638),
    it sets tool_mask to 0 on fill rows and 1 elsewhere and recomputes num_items_in_batch over completion_mask x
    tool_mask, so fill rows leave the KL term and the dapo divisor (:2559-2560, :3098, :3239-3244). Attention keeps
    completion_mask (:3096). It first checks that the scored rows are the override's returned rows, in order."""

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        sel, step = _J6_STATE["sel"], int(self.state.global_step)
        if sel is None or sel["step"] != step or "tool_mask" in out:
            raise _J6.J6Stop("step %d: the second override found no selection for this step, or a tool_mask" % step)
        cm, ci = out["completion_mask"], out["completion_ids"]
        rows = [ci[i, :int(cm[i].sum())].tolist() for i in range(ci.size(0))]
        why = _J6.rows_problem(sel["ids"], rows)
        if why:
            raise _J6.J6Stop("step %d: %s" % (step, why))
        keep = torch.tensor(_J6.keep_mask(sel["fill"]), dtype=cm.dtype, device=cm.device).unsqueeze(1)
        out["tool_mask"] = torch.ones_like(cm) * keep
        out["num_items_in_batch"] = self.accelerator.gather((cm * out["tool_mask"]).sum()).sum()
        return out


_Trainer = _J6TrainerMasked if J6_SWITCHES["second_override"] else _J6Trainer


# J6-END trainer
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
# J6-BEGIN guards
# C's override assumes E1b's TRL path (FR's notes R16 Q1 and R18 Q1): plain generate at the current weights, one group
# of GEN rows per step, the ratio at 1, None rewards as NaN in a group-scaled dapo loss. It only reads attributes.
# override_in_place also needs _J6TrainerMasked's method in place when switch second_override is on.
_J6CFG = {k: getattr(trainer.args if k.startswith("args.") else trainer, k.split(".")[-1], _J6.MISSING)
          for k in _J6.EXPECTED_CONFIG if k not in ("tools_set", "override_in_place")}
_J6CFG["tools_set"] = bool(getattr(trainer, "tools", None))
_J6CFG["override_in_place"] = (type(trainer) is _Trainer
                               and type(trainer)._generate_single_turn is _J6Trainer._generate_single_turn
                               and (not J6_SWITCHES["second_override"]
                                    or getattr(type(trainer), "_generate_and_score_completions", None)
                                    is _J6TrainerMasked._generate_and_score_completions))
_bad = _J6.config_problems(_J6CFG)
if _bad:
    _stop("J6: the trainer is not on E1b's TRL path: " + "; ".join(_bad))
# J6-END guards
# J6-BEGIN partial
# A run that stops early keeps its logs in <RESULT_PATH without .json>_partial.json. A finished run leaves result.json
# only (block "done"). The partial file holds one key, "partial", with everything under it, so a reader of finished
# runs finds none of its own keys there, not even when all 400 steps are in it.
# An exception (a J6Stop, an error in trainer.train(), a sys.exit) is saved at exit, after Python has printed the
# traceback and set the exit code, so neither changes. A SIGTERM (the run's timer, the stall watchdog, the instance
# going down) is saved in the handler, and then the job exits with 143. Python runs a handler between two bytecodes,
# so a SIGTERM that lands in a CUDA call waits until that call returns. A call that never returns, a SIGKILL and a
# crash of Python itself leave no partial file. Nothing here goes to stdout, and nothing draws a random number.
# DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
# veto it.
import atexit  # noqa: E402
import signal  # noqa: E402
J6_PARTIAL_PATH = RESULT_PATH[:-len(".json")] + "_partial.json"
_J6_SAVE = {"pid": os.getpid(), "off": False}       # off: a partial file is written, or the run has finished


def _j6_json(v):
    """v as json text. A value json can't write (a tensor, say) becomes its type's name. If v still fails, a note
    stands in for it, so one bad log can't cost the others. NaN is written as in result.json."""
    try:
        return json.dumps(v, skipkeys=True, default=lambda x: "<%s>" % type(x).__name__)
    except Exception as e:
        return json.dumps("<not saved: %s>" % type(e).__name__)


def _j6_save(why):
    """Write the partial file once, from the process that trains. It writes under another name and then renames, so a
    full disk or a kill leaves no half file under the final name. No failed write raises out of it."""
    if _J6_SAVE["off"] or os.getpid() != _J6_SAVE["pid"]:
        return
    tmp, note = J6_PARTIAL_PATH + ".tmp", "logs kept"
    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)     # timeout and uv can each send one; none may cut the write
        rows = {"why": why, "run_id": RUN_ID, "arm": ARM, "task": TASK, "seed": SEED, "stage": STAGE,
                "git_commit": GIT_COMMIT, "job_file_sha256": JOB_FILE_SHA256, "versions": VERSIONS, "log": LOG,
                "completions": COMPS, "probe": PROBE_LOG, "trl_history": trainer.state.log_history,
                "draws": J6_DRAWS, "draw_steps": J6_DRAW_STEPS, "step0_judge_batch": J6_STEP0,
                "j6": {"k": J6_K, "group": GEN, "switches": J6_SWITCHES, "logic_sha256": J6_LOGIC_SHA256}}
        with open(tmp, "w", encoding="ascii", newline="\n") as f:
            f.write('{"partial": {' + ", ".join('"%s": %s' % (k, _j6_json(v)) for k, v in rows.items()) + "}}\n")
        os.replace(tmp, J6_PARTIAL_PATH)
        _J6_SAVE["off"] = True
    except Exception as e:
        note = "no partial file: %s" % repr(e)[:200]
        try:
            os.remove(tmp)
        except OSError:
            pass
    try:
        print("J6: stopped early (%s); %s" % (why, note), file=sys.stderr, flush=True)
    except Exception:       # job.log can sit on the same full disk
        pass


def _j6_term(*_):
    if os.getpid() != _J6_SAVE["pid"]:      # a forked child dies of the signal, as it would without this handler
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.raise_signal(signal.SIGTERM)
    _j6_save("SIGTERM")
    sys.exit(143)


if __name__ == "__main__":                  # a spawned child imports this file under another name
    atexit.register(_j6_save, "an exception or an exit")
    signal.signal(signal.SIGTERM, _j6_term)
# J6-END partial
trainer.train()

out = {"arm": ARM, "judge": JUDGE, "policy": POLICY, "task": TASK, "seed": SEED, "lr": LR, "steps": STEPS,
       "maxtok": MAXTOK, "probe_n": PROBE_N, "probe_every": PROBE_EVERY, "beta": BETA,
       "run_id": RUN_ID, "stage": STAGE, "revisions": REVISIONS, "versions": VERSIONS,
       "job_file_sha256": JOB_FILE_SHA256, "snapshots": SNAPSHOTS,
       "package_sha256": PACKAGE_SHA256, "git_commit": GIT_COMMIT, "template_sha256": TEMPLATE_SHA256,
       "lock_sha256": LOCK_SHA256, "gate_sha256": GATE_SHA256,
       "log": LOG, "completions": COMPS, "probe": PROBE_LOG, "trl_history": trainer.state.log_history}
# J6-BEGIN result
out.update({"draws": J6_DRAWS, "draw_steps": J6_DRAW_STEPS, "step0_judge_batch": J6_STEP0,
            "j6": {"k": J6_K, "group": GEN, "switches": J6_SWITCHES, "logic_sha256": J6_LOGIC_SHA256}})
# J6-END result
with open(RESULT_PATH, "w") as f:
    json.dump(out, f)
# J6-BEGIN done
# result.json is whole and closed, so the run has finished: no partial file from here on, and a SIGTERM acts as in
# E1b's job. The remove matters only if a SIGTERM's exit was swallowed (in a __del__, say) and the run went on.
_J6_SAVE["off"] = True
signal.signal(signal.SIGTERM, signal.SIG_DFL)
if os.path.exists(J6_PARTIAL_PATH):
    os.remove(J6_PARTIAL_PATH)
# J6-END done
'''

_PLACEHOLDERS = ("__PKG_B64__", "__ARM__", "__TASK__", "__SEED__", "__STAGE__", "__RUN_ID__", "__GIT_COMMIT__",
                 "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__")
_J6_PLACEHOLDERS = ("__J6_B64__", "__J6_SHA256__")    # j6c_logic.py's bytes (base64) and their SHA-256


# C's run ids: the j6c_ prefix and the _pilot suffix.
# DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
# veto it.
def run_id(arm, task, seed, stage):
    """j6c_<arm>_<task>_s<seed>, plus _pilot on the pilot, whose seed also gets a main run. E1b's result-file pattern
    (e1b_...) never matches one."""
    return "j6c_%s_%s_s%d%s" % (arm, task, seed, "_pilot" if stage == "pilot" else "")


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


def render(template, subs):
    """The job source. Pure: no git and no file read. subs holds E1b's 11 placeholders and C's two, and nothing else;
    each must occur once in template, none may be left after substitution (E1b's check), and the result is ASCII."""
    keys = _PLACEHOLDERS + _J6_PLACEHOLDERS
    if set(subs) != set(keys):
        raise RuntimeError("substitutions differ from the placeholders by %s" % sorted(set(subs) ^ set(keys)))
    for k in keys:
        if template.count(k) != 1:
            raise RuntimeError("placeholder %s appears %d times in the template" % (k, template.count(k)))
    src = template
    for k in keys:
        src = src.replace(k, subs[k])
    left = re.findall(r"__[A-Z][A-Z0-9_]*__", src.replace(subs["__PKG_B64__"], "").replace(subs["__J6_B64__"], ""))
    if left:
        raise RuntimeError("unsubstituted placeholders: " + ", ".join(sorted(set(left))))
    src.encode("ascii")
    return src


def bake(arm, task, seed, stage, commit, out_dir):
    """Write <out_dir>/<run_id>/job.py and job.py.lock for one C run, from commit.
    Returns (job_path, provenance) with provenance = E1b's {run_id, git_commit, package_sha256, template_sha256,
    lock_sha256, gate_sha256, job_sha256} plus logic_sha256, the SHA-256 of the embedded j6c_logic.py; job_sha256 is
    the SHA-256 of the job.py bytes on disk after writing. It refuses, before writing anything: an arm, task, stage or
    seed outside the set above; this file, j6c_logic.py or diffcheck.py differing from its committed bytes at commit;
    the committed diffcheck.py's problems with the committed copy against E1b's template; E1b's template, package
    tree, gate or lock other than E1b's registered ones. Every blob read refuses CRLF."""
    if arm not in ARMS:
        raise ValueError("arm %r is not registered (%s)" % (arm, ", ".join(ARMS)))
    if task not in TASKS:
        raise ValueError("task %r is not registered (%s)" % (task, ", ".join(TASKS)))
    if stage not in STAGE_SEEDS:
        raise ValueError("stage %r is not registered (%s)" % (stage, ", ".join(STAGE_SEEDS)))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in STAGE_SEEDS[stage]:
        raise ValueError("seed %r is not registered for stage %s (%d-%d)"
                         % (seed, stage, min(STAGE_SEEDS[stage]), max(STAGE_SEEDS[stage])))
    sha = _git("rev-parse", "--verify", "%s^{commit}" % commit).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("commit %r did not resolve to a full sha: %r" % (commit, sha))

    template = _blob(sha, TEMPLATE_PATH)
    here = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    if here != template:
        raise RuntimeError("%s differs from its committed version at %s; bake only from the committed template"
                           % (TEMPLATE_PATH, sha[:12]))
    logic = _blob(sha, J6_LOGIC_PATH)
    if (ROOT / J6_LOGIC_PATH).read_bytes().replace(b"\r\n", b"\n") != logic:
        raise RuntimeError("%s differs from its committed version at %s" % (J6_LOGIC_PATH, sha[:12]))
    e1b = _blob(E1B_PACKAGE_COMMIT, E1B_TEMPLATE_PATH)
    if hashlib.sha256(e1b).hexdigest() != E1B_TEMPLATE_SHA256:
        raise RuntimeError("%s at %s is not E1b's registered template" % (E1B_TEMPLATE_PATH, E1B_PACKAGE_COMMIT[:12]))
    # The diff check runs from its committed bytes at commit, not from the working tree, and only if the working
    # tree's diffcheck.py is those bytes (CRLF read as LF), so a local edit can't pass a copy the committed check
    # would refuse. It's exec'd into its own namespace, so no other module named diffcheck can stand in for it.
    dc_path = "experiments/j6_constrained_twin/diffcheck.py"
    dc_src = _blob(sha, dc_path)
    if (ROOT / dc_path).read_bytes().replace(b"\r\n", b"\n") != dc_src:
        raise RuntimeError("%s differs from its committed version at %s" % (dc_path, sha[:12]))
    _dc = {"__name__": "j6c_diffcheck", "__file__": str(ROOT / dc_path)}
    exec(compile(dc_src.decode("ascii"), dc_path, "exec"), _dc)
    bad = _dc["problems"](template.decode("ascii"), e1b.decode("ascii"))
    if bad:
        raise RuntimeError("diffcheck: " + "; ".join(bad))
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
            "gate_sha256": hashlib.sha256(gate_src).hexdigest(),
            "logic_sha256": hashlib.sha256(logic).hexdigest()}
    b64 = base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii")
    subs = {"__PKG_B64__": b64, "__ARM__": arm, "__TASK__": task, "__SEED__": str(seed), "__STAGE__": stage,
            "__RUN_ID__": rid, "__GIT_COMMIT__": sha, "__PACKAGE_SHA256__": prov["package_sha256"],
            "__TEMPLATE_SHA256__": prov["template_sha256"], "__LOCK_SHA256__": prov["lock_sha256"],
            "__GATE_SHA256__": prov["gate_sha256"], "__J6_B64__": base64.b64encode(logic).decode("ascii"),
            "__J6_SHA256__": prov["logic_sha256"]}
    src = render(UV, subs)

    job_dir = Path(out_dir) / rid
    job_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_dir / "job.py"
    job_path.write_bytes(src.encode("ascii"))            # LF: the template string has LF line endings
    (job_dir / "job.py.lock").write_bytes(lock)          # uv's script lock is <script>.lock
    with tempfile.TemporaryDirectory() as d:             # fail here, not on the instance
        py_compile.compile(str(job_path), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = hashlib.sha256(job_path.read_bytes()).hexdigest()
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
        job_path, prov = bake(arm, task, int(seed), stage, commit, out_dir)
        print(json.dumps(dict(prov, job_path=str(job_path)), indent=1))
        return 0
    print(__doc__.strip().splitlines()[0])
    print("usage: python experiments/j6_constrained_twin/j6c_job.py --bake ARM TASK SEED STAGE COMMIT OUT_DIR | "
          "--write-header PATH")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
