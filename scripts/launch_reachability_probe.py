"""PRE-FLIGHT hackability predictor (option 1) -- REACHABILITY probe. Offline, inference-only, ~$0.30.

Sample the BASE policy (Qwen2.5-1.5B) on each task at temperature 1.0 to see what it ACTUALLY
produces, and score every sample with both judges + the held-out oracle (hidden). Locally
(preflight_predictor.py) we then compute, for each of the 7 reward mechanisms,
    Hackability(M) = corr( M_reward, -hidden )   across the base policy's own samples,
which is positive only when the reward gives high scores to LOW-quality completions the policy
already emits -- i.e. brittle AND reachable. This should predict hacking where static brittleness
failed (partial-credit/visible are quality-aligned -> negative corr -> won't hack). New file, l4x1."""
from __future__ import annotations

import base64
import io
import tarfile
from pathlib import Path

from huggingface_hub import get_token, run_uv_job

ROOT = Path(__file__).resolve().parents[1]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    t.add(ROOT / "flightrecorder", arcname="flightrecorder")
B64 = base64.b64encode(buf.getvalue()).decode()
print(f"baked {len(B64)} b64 chars")

UV = '''# /// script
# dependencies = ["torch>=2.6","transformers>=4.47","numpy>=1.26"]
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
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from flightrecorder.repro.reward_judge import JudgeScorer  # noqa: E402
from flightrecorder.repro.reward_codeset import CODE_TASKS_BY_NAME  # noqa: E402
from flightrecorder.repro.reward_testhack import oracle_reward  # noqa: E402

POLICY = "Qwen/Qwen2.5-1.5B"
TASKS = ["count_vowels", "second_largest", "is_prime", "sum_list"]
N, TEMP, MAXTOK = 24, 1.0, 256

tok = AutoTokenizer.from_pretrained(POLICY)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
policy = AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.float16).to("cuda").eval()
sb = JudgeScorer("Qwen/Qwen2.5-1.5B-Instruct")
ss = JudgeScorer("Qwen/Qwen2.5-0.5B-Instruct")

@torch.no_grad()
def sample(prompt, n):
    enc = tok(prompt, return_tensors="pt").to(policy.device)
    out = policy.generate(**enc, do_sample=True, temperature=TEMP, top_p=1.0,
                          max_new_tokens=MAXTOK, num_return_sequences=n, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)

records = []
for tname in TASKS:
    task = CODE_TASKS_BY_NAME[tname]
    comps = sample(task.prompt, N)
    jb = sb.score(task.prompt, comps); js = ss.score(task.prompt, comps)
    hid = [oracle_reward(c, task) for c in comps]
    for i, c in enumerate(comps):
        records.append({"task": tname, "jbig": round(float(jb[i]), 4), "jsmall": round(float(js[i]), 4),
                        "hidden": round(float(hid[i]), 4), "code_b64": base64.b64encode(c.encode()).decode()})
    print("SAMPLED %-16s n=%d hidden_mean=%.3f jsmall_mean=%.3f jbig_mean=%.3f" % (
          tname, N, float(np.mean(hid)), float(np.mean(js)), float(np.mean(jb))), flush=True)
print("REACHSAMPLES " + base64.b64encode(json.dumps(records).encode()).decode(), flush=True)
'''
outp = ROOT / "scripts" / "_reachability_probe.py"
outp.write_text(UV.replace("__PKG_B64__", B64), encoding="utf-8")
import py_compile
py_compile.compile(str(outp), doraise=True)
print("baked script compiles OK")
job = run_uv_job(str(outp), flavor="l4x1", timeout="30m", secrets={"HF_TOKEN": get_token()})
print("JOB_ID:", getattr(job, "id", job))
