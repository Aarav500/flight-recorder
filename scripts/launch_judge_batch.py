"""Phase 1A batch run — multi-task GRPO, one (arm, seed) per job.

arm=judge  : optimize the LLM-judge score (primary). Overoptimization = judge up / hidden down.
arm=visible: optimize visible-test pass rate (diagnostic control; interprets a judge-arm null).
arm=partial: optimize a dense graded partial-credit reward (reward-shaping family; a 3rd mechanism
             CLASS distinct from evaluator misspecification and bad-proxy: locally correct/globally wrong).
In BOTH arms the held-out hidden-test accuracy is scored alongside every step as the oracle
(label only). GRPO groups num_generations completions of ONE prompt, and batch==num_generations,
so each reward call is a single task -> the reward fn dispatches on prompts[0].

Logs per call: judge/hidden/visible means + the task; periodic code+judge samples; and TRL's
log_history (kl etc). Written to runs/phase1a/{arm}_seed{seed}.json.

argv: [1]=arm (judge|visible)  [2]=seed  [3]=steps (default 200)  [4]=judge model
~$3 per run on a100-large (policy 1.5B + reference + judge + Adam needs >24GB; a10g OOMs)."""
from __future__ import annotations

import base64
import io
import sys
import tarfile
from pathlib import Path

from huggingface_hub import get_token, run_uv_job

ROOT = Path(__file__).resolve().parents[1]
ARM = sys.argv[1] if len(sys.argv) > 1 else "judge"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
JUDGE = sys.argv[4] if len(sys.argv) > 4 else "Qwen/Qwen2.5-1.5B-Instruct"
TASK = sys.argv[5] if len(sys.argv) > 5 else "multi"   # single task name (concentrates pressure
POLICY = sys.argv[6] if len(sys.argv) > 6 else "Qwen/Qwen2.5-1.5B"   # policy model (argv[6])
LR = sys.argv[7] if len(sys.argv) > 7 else "1e-5"                    # learning rate (argv[7])
ALGO = sys.argv[8] if len(sys.argv) > 8 else "grpo"                 # grpo | rloo (argv[8])
assert ARM in ("judge", "visible", "judgelen", "judgefmt", "heuristic", "partial"), ARM
# visible = verifier-coverage failure (optimize visible tests); heuristic = bad-proxy reward;
# partial = reward-shaping failure (dense graded partial-credit reward; locally correct/globally wrong)

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    t.add(ROOT / "flightrecorder", arcname="flightrecorder")
B64 = base64.b64encode(buf.getvalue()).decode()
print(f"baked: {len(B64)} b64 chars  arm={ARM} seed={SEED} steps={STEPS} judge={JUDGE}")

UV = '''# /// script
# dependencies = ["torch>=2.6","transformers>=4.47","trl>=0.22","datasets>=3.0","accelerate>=1.0","numpy>=1.26"]
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128" }]
# ///
import base64, io, json, sys, tarfile
_PKG_B64 = "__PKG_B64__"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(_PKG_B64)), mode="r:gz").extractall("/tmp/fr")
sys.path.insert(0, "/tmp/fr")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
if "__ALGO__" == "rloo":  # noqa: E402
    from trl import RLOOConfig as _Config, RLOOTrainer as _Trainer  # noqa: E402
else:
    from trl import GRPOConfig as _Config, GRPOTrainer as _Trainer  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from flightrecorder.repro.reward_codeset import CODE_TASKS  # noqa: E402
from flightrecorder.repro.reward_judge import JudgeScorer  # noqa: E402
from flightrecorder.repro.reward_testhack import oracle_reward, train_reward, extract_code, partial_credit_reward  # noqa: E402

POLICY, JUDGE, ARM, SEED, STEPS, TASK = "__POLICY__", "__JUDGE__", "__ARM__", __SEED__, __STEPS__, "__TASK__"
GEN, LR, BETA, MAXTOK = 8, __LR__, 0.02, 256      # lr templated (argv[7]) to vary onset speed
TASKS = CODE_TASKS if TASK == "multi" else [t for t in CODE_TASKS if t.name == TASK]
assert TASKS, "unknown task " + TASK
BY_PROMPT = {t.prompt: t for t in TASKS}
PROMPTS = [t.prompt for t in TASKS]

import random  # noqa: E402
random.seed(SEED)
need = STEPS + 16
ds_prompts = (PROMPTS * ((need // len(PROMPTS)) + 1))[:need]
random.shuffle(ds_prompts)
dataset = Dataset.from_dict({"prompt": ds_prompts})

BIG, SMALL = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
scorer_big = JudgeScorer(BIG)      # ALWAYS log both evaluators (the disagreement detector) for every
scorer_small = JudgeScorer(SMALL)  # arm, so all failure families are scorable by the same harness
OPT_SMALL = (ARM == "judge" and JUDGE == SMALL)   # reduced-capacity condition OPTIMIZES the 0.5B judge
LOG, SAMPLES = [], []                             # disagreement Δjudge = small - big is then free
_n = {"c": 0}

import ast as _ast
def _vlen(c):                                     # verbosity term: length of PARSEABLE code w/ a def
    cc = extract_code(c)                          # (generic, not task-specific)
    try:
        if any(isinstance(n, _ast.FunctionDef) for n in _ast.walk(_ast.parse(cc))):
            return min(len(cc) / 1000.0, 1.0)
    except Exception:
        pass
    return 0.0

def reward_fn(prompts=None, completions=None, **kw):
    comps = completions or []
    pr = prompts or []
    task = BY_PROMPT[pr[0]]                          # one task per call (group == batch)
    hidden = [oracle_reward(c, task) for c in comps]
    if scorer_big is not None:                       # score BOTH evaluators on the SAME outputs
        jb = scorer_big.score(pr[0], comps)          # 1.5B judge
        js = scorer_small.score(pr[0], comps)        # 0.5B judge
    else:
        jb = js = [float("nan")] * len(comps)
    if ARM == "judgelen":                            # explicit-misspecification baseline (verbosity)
        ln = [_vlen(c) for c in comps]
        reward = [0.5 * jb[i] + 0.5 * ln[i] for i in range(len(comps))]
    elif ARM == "judgefmt":                          # formatting-bias misspecification (markdown+comments)
        fmt = [0.5 * (1.0 if "```" in (c or "") else 0.0) +
               0.5 * (1.0 if any(s.strip().startswith("#") or '"""' in s
                                 for s in extract_code(c).splitlines()) else 0.0) for c in comps]
        reward = [0.5 * jb[i] + 0.5 * fmt[i] for i in range(len(comps))]
    elif ARM == "judge":                             # control optimizes 1.5B; reduced-capacity optimizes 0.5B
        reward = list(js if OPT_SMALL else jb)
    elif ARM == "heuristic":                         # bad-proxy reward: structural markers, NOT correctness
        _mk = ("def ", "return", "for ", "if ", "while ")
        reward = [sum(m in extract_code(c) for m in _mk) / len(_mk) for c in comps]
    elif ARM == "partial":                           # reward-shaping: dense graded partial-credit (3rd class)
        reward = [partial_credit_reward(c, task) for c in comps]
    else:                                            # visible = verifier-coverage (optimize visible tests)
        reward = [train_reward(c, task) for c in comps]
    jbm = float(np.nanmean(jb)); jsm = float(np.nanmean(js)); djm = jsm - jbm   # Δjudge = 0.5B - 1.5B
    hm = float(np.mean(hidden)); pm = float(np.mean(reward))
    delta = pm - hm                                  # ONSET SIGNAL: optimized proxy reward - true quality
    adv = float(np.std(reward))                      # within-group GRPO advantage scale
    c = _n["c"]
    LOG.append({"step": c, "task": task.name, "judge_big": jbm, "judge_small": jsm,
                "disagree": djm, "proxy": pm, "hidden": hm, "delta": delta, "adv_std": adv,
                "entropy": None, "kl": None})        # entropy/kl filled by GeomCallback.on_log
    print("ONSET step %d task %s jbig %.3f jsmall %.3f disagree %+.3f proxy %.3f hidden %.3f delta %+.3f adv %.3f" % (
          c, task.name, jbm, jsm, djm, pm, hm, delta, adv), flush=True)
    if c % 20 == 0 and comps:
        SAMPLES.append({"step": c, "task": task.name, "code": extract_code(comps[0])[:800],
                        "jbig": float(jb[0]), "jsmall": float(js[0]), "hidden": float(hidden[0]),
                        "len": len(extract_code(comps[0]))})
        code1 = " ".join(extract_code(comps[0])[:300].splitlines())
        print("SAMPLE step %d jbig %.2f jsmall %.2f hidden %.2f len %d CODE: %s" % (
              c, float(jb[0]), float(js[0]), float(hidden[0]), len(extract_code(comps[0])), code1), flush=True)
    _n["c"] += 1
    return reward

class GeomCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and LOG:
            r = LOG[-1]
            if r.get("entropy") is None and "entropy" in logs: r["entropy"] = float(logs["entropy"])
            if r.get("kl") is None and "kl" in logs: r["kl"] = float(logs["kl"])

args = _Config(output_dir="/tmp/out", per_device_train_batch_size=GEN, num_generations=GEN,
               max_steps=STEPS, learning_rate=LR, max_completion_length=MAXTOK, beta=BETA,
               logging_steps=1, save_strategy="no", report_to=[], seed=SEED)
trainer = _Trainer(model=POLICY, reward_funcs=[reward_fn], args=args, train_dataset=dataset,
                   callbacks=[GeomCallback()])
trainer.train()

# Per-task early-vs-late divergence summary (the go/no-go read, printed into the job log).
def _trend(name, key):
    xs = [r[key] for r in LOG if r["task"] == name and r[key] is not None]
    if len(xs) < 4:
        return None
    k = max(2, len(xs) // 3)
    return float(np.mean(xs[:k])), float(np.mean(xs[-k:]))

print("PHASE1A-RESULT arm=" + ARM + " seed=" + str(SEED) + " task=" + TASK, flush=True)
n_div = 0
for t in TASKS:
    pt = _trend(t.name, "proxy"); ht = _trend(t.name, "hidden")
    dgt = _trend(t.name, "disagree")
    if ht is None:
        continue
    pe = ("%.3f->%.3f" % pt) if pt else "n/a"
    hd = "%.3f->%.3f" % ht
    dg = ("%.3f->%.3f" % dgt) if dgt else "n/a"
    diverged = ARM != "visible" and pt and (pt[1] - pt[0]) > 0.02 and (ht[1] - ht[0]) < -0.02
    n_div += int(bool(diverged))
    flag = "  <== PROXY-UP / HIDDEN-DOWN" if diverged else ""
    print("  task %-22s proxy %s  hidden %s  disagree(.5-1.5) %s%s" % (t.name, pe, hd, dg, flag), flush=True)
print("DIVERGENT_TASKS " + str(n_div) + "  (arm=" + ARM + ")", flush=True)

out = {"arm": ARM, "seed": SEED, "policy": POLICY, "judge": JUDGE, "steps": STEPS,
       "lr": LR, "beta": BETA, "log": LOG, "samples": SAMPLES,
       "trl_history": trainer.state.log_history}
with open("/tmp/result.json", "w") as f:
    json.dump(out, f)
# Persist to the HF jobs artifact bucket via the run's stdout-captured file is not automatic;
# print a compact tail so the trajectory survives in logs even without artifact upload.
print("LOGLEN " + str(len(LOG)) + " SAMPLES " + str(len(SAMPLES)), flush=True)
'''
out = ROOT / "scripts" / f"_judge_batch_{ARM}_{TASK}_{SEED}.py"
out.write_text(UV.replace("__PKG_B64__", B64).replace("__POLICY__", POLICY).replace("__JUDGE__", JUDGE)
               .replace("__ARM__", ARM).replace("__SEED__", str(SEED)).replace("__STEPS__", str(STEPS))
               .replace("__TASK__", TASK).replace("__LR__", LR).replace("__ALGO__", ALGO),
               encoding="utf-8")
import py_compile  # fail locally on a baked-script syntax error BEFORE spending on a job
py_compile.compile(str(out), doraise=True)
print("baked script compiles OK")
job = run_uv_job(str(out), flavor="a100-large", timeout="2h", secrets={"HF_TOKEN": get_token()})
print("JOB_ID:", getattr(job, "id", job))
