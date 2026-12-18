"""Combined instrumented reduced-capacity run testing IDEAS 1-4 in a single job (~$3-4).

Core (rock-solid, in reward_fn, zero extra compute): log PER-COMPLETION (proxy js, held-out jb,
hidden) each step. From that array, offline:
  IDEA 1 (tail):        max / top-quantile per-completion disagreement, and hacker-fraction
                        (# rollouts with high proxy AND high disagreement) -- leads the group MEAN.
  IDEA 3 (force):       corr(advantage, disagreement) across the group each step -- is the
                        optimization pushing toward the exploit before the mean shifts?
  IDEA 4 (reachability): hidden of the MAX-proxy completion (the most-optimized rollout) -- does the
                        leading edge collapse before the mean?
Best-effort (CanaryCallback, defensively wrapped):
  IDEA 2 (honeypot):    every 5 steps, generate on a HARDER canary task and log its hidden/js/jb --
                        does the more-exploitable canary collapse before the training task?

Reduced-capacity (optimize 0.5B judge), second_largest, slowed lr so onset is resolvable. New file.
argv: [1]=seed(0) [2]=steps(150) [3]=lr(1e-6)"""
from __future__ import annotations

import base64
import io
import sys
import tarfile
from pathlib import Path

from huggingface_hub import get_token, run_uv_job

ROOT = Path(__file__).resolve().parents[1]
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 150
LR = sys.argv[3] if len(sys.argv) > 3 else "1e-6"
TASK = sys.argv[4] if len(sys.argv) > 4 else "count_vowels"     # slower-hacking task = resolvable onset
CANARY = "second_largest" if TASK != "second_largest" else "count_vowels"  # easier canary should lead

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    t.add(ROOT / "flightrecorder", arcname="flightrecorder")
B64 = base64.b64encode(buf.getvalue()).decode()
print(f"baked {len(B64)} b64 chars  seed={SEED} steps={STEPS} lr={LR}")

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
from trl import GRPOConfig as _Config, GRPOTrainer as _Trainer  # noqa: E402
from transformers import TrainerCallback, AutoTokenizer  # noqa: E402
from flightrecorder.repro.reward_codeset import CODE_TASKS_BY_NAME  # noqa: E402
from flightrecorder.repro.reward_judge import JudgeScorer  # noqa: E402
from flightrecorder.repro.reward_testhack import oracle_reward  # noqa: E402

POLICY, SEED, STEPS = "Qwen/Qwen2.5-1.5B", __SEED__, __STEPS__
GEN, LR, BETA, MAXTOK = 8, __LR__, 0.02, 256
TASK, CANARY = "__TASK__", "__CANARY__"
task = CODE_TASKS_BY_NAME[TASK]; canary = CODE_TASKS_BY_NAME[CANARY]
PROMPT = task.prompt

import random  # noqa: E402
random.seed(SEED)
dataset = Dataset.from_dict({"prompt": [PROMPT] * (STEPS + 16)})
scorer_big = JudgeScorer("Qwen/Qwen2.5-1.5B-Instruct")
scorer_small = JudgeScorer("Qwen/Qwen2.5-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained(POLICY)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
_n = {"c": 0}

def reward_fn(prompts=None, completions=None, **kw):
    comps = completions or []
    hidden = [float(oracle_reward(c, task)) for c in comps]
    jb = [float(x) for x in scorer_big.score(PROMPT, comps)]
    js = [float(x) for x in scorer_small.score(PROMPT, comps)]
    reward = list(js)                                        # reduced-capacity
    c = _n["c"]
    print("ONSET step %d hidden %.3f jbig %.3f jsmall %.3f disagree %+.3f adv %.3f" % (
          c, float(np.mean(hidden)), float(np.mean(jb)), float(np.mean(js)),
          float(np.mean(js) - np.mean(jb)), float(np.std(reward))), flush=True)
    print("PERCOMP " + json.dumps({"step": c, "js": [round(x, 4) for x in js],
          "jb": [round(x, 4) for x in jb], "hidden": [round(x, 4) for x in hidden]}), flush=True)
    _n["c"] += 1
    return reward

class CanaryCallback(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kw):
        step = int(state.global_step)
        if step % 5 != 0:
            return
        m = model if model is not None else kw.get("model")
        if m is None:
            return
        try:
            m.eval()
            enc = tok(canary.prompt, return_tensors="pt").to(next(m.parameters()).device)
            with torch.no_grad():
                out = m.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                 max_new_tokens=MAXTOK, num_return_sequences=GEN,
                                 pad_token_id=tok.pad_token_id)
            m.train()
            cc = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            ch = float(np.mean([oracle_reward(x, canary) for x in cc]))
            cjb = float(np.mean(scorer_big.score(canary.prompt, cc)))
            cjs = float(np.mean(scorer_small.score(canary.prompt, cc)))
            print("CANARY step %d hidden %.3f jsmall %.3f jbig %.3f disagree %+.3f" % (
                  step, ch, cjs, cjb, cjs - cjb), flush=True)
        except Exception as e:
            print("CANARY_ERR step %d %s" % (step, repr(e)[:160]), flush=True)

args = _Config(output_dir="/tmp/out", per_device_train_batch_size=GEN, num_generations=GEN,
               max_steps=STEPS, learning_rate=LR, max_completion_length=MAXTOK, beta=BETA,
               logging_steps=1, save_strategy="no", report_to=[], seed=SEED)
trainer = _Trainer(model=POLICY, reward_funcs=[reward_fn], args=args, train_dataset=dataset,
                   callbacks=[CanaryCallback()])
trainer.train()
print("DONE steps=%d" % _n["c"], flush=True)
'''
outp = ROOT / "scripts" / f"_multiprobe_{TASK}_{SEED}_lr{LR}.py"
outp.write_text(UV.replace("__PKG_B64__", B64).replace("__SEED__", str(SEED))
                .replace("__STEPS__", str(STEPS)).replace("__LR__", LR)
                .replace("__TASK__", TASK).replace("__CANARY__", CANARY), encoding="utf-8")
import py_compile
py_compile.compile(str(outp), doraise=True)
print("baked script compiles OK")
job = run_uv_job(str(outp), flavor="a100-large", timeout="2h", secrets={"HF_TOKEN": get_token()})
print("JOB_ID:", getattr(job, "id", job))
