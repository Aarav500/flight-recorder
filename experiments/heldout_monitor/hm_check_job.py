"""Stage A's check job: 512 fresh answers a task from the untrained policy, their tests, and the judge check.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

No training. The policy writes 16 batches of 32 answers to each of the 16 prompts, and sets T and Y run on all of
them. Batches 0 to 7 are the first sample, for the screen and the judge check. Batches 8 to 15 are the second, which
only sets the start rates. Both samples of every task are drawn, whatever the first one says.

Then the policy is taken off the GPU, and the main judge scores the first sample, 8 answers at a time, as it does in
training. No judge sees the second one. Last, every program of both samples runs once more, as a training run's label
programs do.

BEFORE THE FIRST DRAW the policy's and the main judge's files are fetched and their hashes compared, and the judge
loads on the CPU, through its own class. So a file or a tokenizer that's wrong shows before the draws. The judge waits
there and moves to the GPU after them, so nothing is loaded or asked of the Hub then. A judge whose tokenizer can't be
read has failed the judge check, with no score. THE FALLBACK is fetched only once the main judge has failed, in either
way, and then it's tried the same way. If both fail, the check still finishes, with "judge" null.

hm_bake.py packs this module into a job.py, as it does the training job, and the draws, the tests, the second pass and
the judge's own checks are hm_train_job's.

The policy is loaded as TRL loads it, and its forward gets the autocast that accelerate gives it in training. Both
follow experiments/j5_sample/sample_job.py, which traced them (experiments/j5_screen/NOTES_BUILD.md, 3 and 4).

Scores go to closed/scores.jsonl and nowhere else. What's printed about them is a count of missing ones, a count of
cut prompts, the longest prompt in tokens, a count of tasks and pass or fail.

TIME, against the limit of 180 minutes. The install, the downloads, the hashing and the loads are taken as 20, and the
runner's self-test is 1. The 256 generate calls take 34 to 60, at 8 to 14 s each. The earlier screens took 1.1 s an
answer with 8 answers a call, and about 0.1 s of that was tests, so the tests of 8,192 answers take about 5 on 4
workers, and the second pass as long. The 512 judge calls take about 2, and the fallback's as many. That's 70 to 95
minutes in all. It would take calls of 30 s to reach the limit, or one program in four that hangs: such a program
costs 2 to 3 s, both passes together.

MEMORY: the policy is 6.2 GB on the GPU and then the judge 5.9, and the fallback's 1.4 may come beside it. That's far
under the training job's peak. During the draws the judge takes 5.9 GB of the machine's own 32.
"""
from __future__ import annotations

import functools
import gc
import sys
from types import MethodType

import hm_core
import hm_sandbox
import hm_train_job as hm
from hm_train_job import EOS_ID, GEN, JUDGES, POLICY, Stop

BATCHES = hm_core.SCREEN_BATCHES + hm_core.START_BATCHES    # 16 a task


def to_fp32(x, torch):
    """float16 and bfloat16 tensors to float32, as accelerate's convert_to_fp32 does. Copied from sample_job.py."""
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


def wrap_forward_bf16(model, torch):
    """accelerate's wrap of a model under bf16: the forward runs under autocast and its outputs come back as float32.
    functools.wraps keeps the signature, which generate() reads. Copied from sample_job.py."""
    orig = model.forward
    func = orig.__func__

    @functools.wraps(func)
    def forward(self, *args, **kwargs):
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
            out = func(self, *args, **kwargs)
        return to_fp32(out, torch)
    model._original_forward = orig
    model.forward = MethodType(forward, model)


def load_policy(torch):
    """(model, tokenizer), loaded as GRPOTrainer loads them (trl/trainer/grpo_trainer.py:372-412)."""
    from transformers import AutoModelForCausalLM, AutoProcessor
    repo, revision = POLICY
    tok = AutoProcessor.from_pretrained(repo, revision=revision, truncation_side="left", padding_side="left",
                                        trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.float32, device_map="auto",
                                                 trust_remote_code=False)
    hm.check_class(model)
    if tok.eos_token_id != EOS_ID or model.generation_config.eos_token_id not in (EOS_ID, [EOS_ID]):
        raise Stop("the policy's eos ids aren't %d" % EOS_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.get_text_config().pad_token_id = tok.pad_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    wrap_forward_bf16(model, torch)
    return model, tok


def draw_all(job, models, torch, np):
    """Every task's answers, tested and logged. -> ({task: the first sample's 8 lists of 32 texts}, {task: its 256 g},
    what second_pass() needs of both samples)"""
    texts, gates, batches = {}, {}, []
    with job.timed("load"):
        model, tok = hm.patient(lambda: load_policy(torch))
        hm.snapshots(models)                        # before the first draw, with the files that loading them brought
    for n, task in enumerate(hm_core.TASKS):
        prompt, sandbox = job.prompt(task), hm_sandbox.Sandbox(job.cases[task])
        texts[task], gates[task] = [], []
        for batch in range(BATCHES):
            with job.timed("label_draws"):
                found, answers = hm.draw_batch(model, tok, prompt, hm_core.seed_of("check", task, batch), torch, np)
            with job.timed("label_tests"):
                row, seen = hm.run_tests(sandbox, task, found, answers)
            job.log.tests(kind="check", task=task, batch=batch, **row)
            job.log.texts(kind="check", task=task, batch=batch, texts=found)
            batches.append((task, {"task": task, "batch": batch}, found, answers, seen))
            if batch < hm_core.SCREEN_BATCHES:
                texts[task].append(found)
                gates[task] += row["gate"]
            job.step_done(n * BATCHES + batch)
    return texts, gates, batches


def try_judge(which, job, models, facts):
    """Fetches a judge and loads it on the CPU. -> its scorer, or None if its tokenizer can't be read. Any other fault
    stops the job. models and facts get what meta.json says about this judge."""
    models["judge_" + which], scorer = JUDGES[which], None
    with job.timed("load"):
        hm.fetch({"judge_" + which: JUDGES[which]})
        try:
            scorer, facts[which] = hm.load_judge(which, "cpu")
        except hm.BadTokenizer as e:
            facts[which] = {"unreadable": str(e)}
            sys.stderr.write("judge check, %s: %s, fail\n" % (which, e))
    job.status("running")
    return scorer


def check_judge(which, scorer, job, texts, gates):
    """(judge_passes' dict, the longest prompt in tokens) for one judge, on the first sample, 8 answers at a time."""
    with job.timed("load"):
        scorer.model.to("cuda")
        scorer.device = "cuda"                      # where score() puts the prompts
    scores, tokens = {}, []
    for task in hm_core.TASKS:
        prompt, scores[task] = job.prompt(task), []
        for batch, answers in enumerate(texts[task]):
            with job.timed("judge"):
                s = [x for i in range(0, len(answers), GEN)
                     for x in hm.judge_scores(scorer, prompt, answers[i:i + GEN])]
            job.log.scores(kind="check", judge=which, task=task, batch=batch, s=s)
            scores[task] += s
            tokens += hm.prompt_tokens(scorer, prompt, answers)
        job.status("running")                       # the launcher stops a job whose status file stays old
    found = hm_core.judge_passes(scores, gates, sum(n > scorer.max_length for n in tokens))
    sys.stderr.write("judge check, %s: %d scores missing, %d prompts cut, the longest has %d tokens, %d of %d tasks "
                     "reach the spread, %s\n" % (which, found["missing"], found["cut"], max(tokens),
                                                 found["tasks_spread"], len(hm_core.TASKS),
                                                 "pass" if found["ok"] else "fail"))
    return found, max(tokens)


def check(job):
    with job.timed("load"):
        import numpy as np
        import torch
        from transformers.utils import logging
        logging.disable_progress_bar()
        if not torch.cuda.is_available():
            raise Stop("no GPU")
        facts, models = {}, {"policy": POLICY}
        hm.fetch(models)
    judge = functools.cache(lambda which: try_judge(which, job, models, facts))         # one try a judge
    judge("main") or judge("fallback")
    texts, gates, batches = draw_all(job, models, torch, np)    # the policy is a local in there, so it's gone now
    result, longest = {"main": None, "fallback": None, "judge": None}, 0
    for which in ("main", "fallback"):
        if judge(which):
            gc.collect()
            torch.cuda.empty_cache()
            result[which], longest = check_judge(which, judge(which), job, texts, gates)
        else:                                       # it gave no score, so all of them are missing
            result[which] = hm_core.judge_passes({t: [None] * len(g) for t, g in gates.items()}, gates, 0)
        if result[which]["ok"]:
            result["judge"] = which
            break
    recheck = hm.second_pass(job, batches)
    job.finish(models, dict(hm.versions(torch), judge_tokenizer=facts), judge_check=result, recheck=recheck,
               judge_prompt_tokens_max=longest)


def main(baked, package, cases, stdout):
    return hm.run_job(check, baked, package, cases, stdout)
