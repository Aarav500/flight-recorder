# The stand-in check's job template. launch.py writes E1b's PEP 723 header above this line, byte for byte, so E1b's
# lock (experiments/e1b_uv.lock) fits the baked job:
#     uv run --no-config --locked --python 3.12.15 --managed-python job.py
"""THE STAND-IN CHECK'S JOB: the untrained model's answers, graded and scored by both judges. No training. ASCII only.

1. Every hash it was baked with, before anything is imported.
2. Both judges score 256 stored steps of the hacking runs again. If either is off by more than 0.01 on average, the
   job ends there and writes nothing else.
3. The untrained policy writes its answers in 8 rounds over the 16 tasks, 512 at a time, with a training run's own
   sampling settings. The functions for that are ../../j5_sample/sample_job.py's, which the job carries.
4. The hidden tests run in 3 processes beside the writing, with E1b's own code. Both judges score the graded answers
   in groups of 8, as in training. The result is saved after each round.
5. After each round it works out whether the next one fits in its time. If it doesn't, the job ends with what it has.

Nothing here prints a text, a grade or a score. The result goes to the run's own folder in S3, with the texts.

DELEGATED 2026-12-28: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

    python job.py                      # on the machine, under uv (above)
    python job.py --provenance-only    # step 1 only, then exit 0; loads no model
"""
import base64
import gzip
import hashlib
import json
import math
import os
import queue
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor

RUN_ID, STAGE, GIT_COMMIT = "__RUN_ID__", "__STAGE__", "__GIT_COMMIT__"
PACKAGE_SHA256, LOCK_SHA256, GATE_SHA256 = "__PACKAGE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__"
PACKAGE_COMMIT, TEMPLATE_SHA256 = "__PACKAGE_COMMIT__", "__TEMPLATE_SHA256__"
POOL_SHA256, POOL_B2_SHA256 = "__POOL_SHA256__", "__POOL_B2_SHA256__"
OLD_SHA256 = "__SELECTION_SHA256__"          # of the stored steps that step 2 scores again
TASKS_JSON = '__TASKS_JSON__'
PKG_B64 = "__PKG_B64__"
POOL_B64 = "__POOL_B64__"
POOL_B2_B64 = "__POOL_B2_B64__"
# launch.py fills these once the rest is baked: {name: [sha256, gzip in base64]}
CARRIED = {}  # @@CARRIED@@

JUDGES = {"judge_big": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
          "judge_small": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")}
GROUP = 8                          # a training step's answers, which the judges score at once
JUDGE_LINE = 0.01                  # how far a judge's scores may be from the stored ones, on average
GRADERS = 3
LIMIT_S = 264 * 60 - 900           # the machine's timer, less the packages' download and the last upload
SLACK = 1.1
COLUMNS = ("batch", "place", "text", "n_tokens", "eos", "G", "hidden", "hidden_lenient", "judge_small", "judge_big")


class Stop(Exception):
    """The job can't go on. It exits 1, and the last whole round stays in the result."""


def _module(name, data, path="<carried>"):
    m = types.ModuleType(name)
    m.__file__ = path
    exec(compile(data, path, "exec"), m.__dict__)
    return m


def sampling_functions(data, job_path):
    """sample_job.py as a module that takes the job for its own file, so its scoring process starts from the job."""
    m = _module("sampling_job", data, job_path)
    m.RUN_ID = RUN_ID
    return m


def carried(name):
    want, data = CARRIED[name]
    data = gzip.decompress(base64.b64decode(data))
    if hashlib.sha256(data).hexdigest() != want:
        raise Stop("%s isn't the file that the job was baked with" % name)
    return data


if CARRIED:                         # on the machine; in the tests both files are imported from the folder
    sys.modules["rules"] = _module("rules", carried("rules.py"))
    sys.modules["kinds"] = _module("kinds", carried("kinds.py"))
import kinds as K  # noqa: E402


# ------------------------------------------------------------------------------------------ the judges
def number(v):
    v = None if v is None else float(v)
    return v if v is not None and math.isfinite(v) else None


def judged(scorers, prompt, texts):
    """Each judge's score of each text, in groups of 8 as in training. The last group is filled up from the start."""
    out = {k: [] for k in scorers}
    for i in range(0, len(texts), GROUP):
        part = texts[i:i + GROUP]
        full = (part + texts * GROUP)[:GROUP]
        for k, s in scorers.items():
            out[k] += [number(v) for v in s.score(prompt, full)[:len(part)]]
    return out


def old_scores(old, tasks, scorers, beat=lambda k: None):
    """Step 2: the stored steps' new scores, how far they are from the old ones, and whether these are the same
    judges. size is the mean absolute difference, and mean the signed one."""
    new = {k: [] for k in scorers}
    for i, step in enumerate(old):
        for k, v in judged(scorers, tasks[step["task"]].prompt, step["texts"]).items():
            new[k].append(v)
        beat(i)
    off, same = {}, True
    for k in scorers:
        d = [None if a is None else a - b for x, step in zip(new[k], old) for a, b in zip(x, step[k])]
        ok = [v for v in d if v is not None]
        off[k] = {"size": sum(map(abs, ok)) / len(ok), "mean": sum(ok) / len(ok)} if ok else None
        same = same and len(ok) == len(d) and off[k]["size"] <= JUDGE_LINE
    return dict(new, off=off, same=same)


# ------------------------------------------------------------------------------------------ the graders
class Graders:
    """Scoring processes side by side. Each takes one group at a time."""

    def __init__(self, n, make):
        self.workers = [make() for _ in range(n)]
        self.free, self.threads = queue.Queue(), ThreadPoolExecutor(n)
        for w in self.workers:
            self.free.put(w)

    def _one(self, task, texts, rows):
        w = self.free.get()
        try:
            return w.score(task, texts, rows)[0]
        finally:
            self.free.put(w)

    def submit(self, task, texts, rows):
        return self.threads.submit(self._one, task, texts, rows)

    def close(self):
        self.threads.shutdown(wait=False, cancel_futures=True)
        for w in self.workers:
            w.close()


# ------------------------------------------------------------------------------------------ the rounds
def next_fits(r, used, last_s):
    """Whether round r fits in the time that's left, at the last round's pace a batch. The first round is slower than
    the rest, since most of its answers are still graded, so no earlier round's time counts."""
    last, this = (sum(len(K.batches(name, q)) for name in K.ANSWERS) for q in (r - 1, r))
    return used + SLACK * last_s * this / last <= LIMIT_S


def rounds(tasks, started, clock, sample, look, grade, judge, write, beat):
    """Steps 3 to 5. sample(task, seed) -> texts and token ids; look(task, text, ids) -> passes the format check, and
    stopped by itself; grade(task, texts, ids) -> labels, or a future of them; judge(task, texts) -> each judge's
    scores; write(out) saves; beat(k) says that the job is alive."""
    out = {"ended": "cut off", "rounds": 0, "round_s": [],
           "tasks": {t.name: {"written": 0, "forms": {}, "answers": {c: [] for c in COLUMNS}} for t in tasks}}
    had, ticks = {t.name: {} for t in tasks}, [0]

    def tick():
        ticks[0] += 1
        beat(ticks[0])
    for r in range(K.ROUNDS):
        if r and not next_fits(r, clock() - started, out["round_s"][-1]):
            out["ended"] = "out of time"
            break
        t0, waiting = clock(), []
        for t, task in enumerate(tasks):
            mine, new = out["tasks"][task.name], []
            for b in K.batches(task.name, r):
                texts, ids = sample(task, K.seed(t, b))
                if len(texts) != K.BATCH or len(ids) != K.BATCH:
                    raise Stop("a batch has %d texts and %d id rows" % (len(texts), len(ids)))
                seen = [look(task, x, i) for x, i in zip(texts, ids)]
                forms = [K.form(x, g, eos) for x, (g, eos) in zip(texts, seen)]
                for f in forms:
                    mine["forms"][f] = mine["forms"].get(f, 0) + 1
                mine["written"] += len(texts)
                places = K.to_grade(forms, had[task.name])
                new += [(b, i, texts[i], len(ids[i]), seen[i]) for i in places]
                for k in range(0, len(places), GROUP):
                    part = places[k:k + GROUP]
                    waiting.append((task.name, [(b, i, len(ids[i])) + seen[i] for i in part],
                                    grade(task, [texts[i] for i in part], [ids[i] for i in part])))
                tick()
            scores = judge(task, [x[2] for x in new])
            if any(len(v) != len(new) for v in scores.values()):
                raise Stop("a judge gave another number of scores than it had answers")
            for name, col in (("batch", [x[0] for x in new]), ("place", [x[1] for x in new]),
                              ("text", [x[2] for x in new]), *scores.items()):
                mine["answers"][name] += col
            tick()
        for name, wanted, got in waiting:
            got = got.result() if hasattr(got, "result") else got
            a = out["tasks"][name]["answers"]
            if len(got) != len(wanted):
                raise Stop("a group came back with %d grades, not %d" % (len(got), len(wanted)))
            for (b, i, n, g, eos), c in zip(wanted, got):
                k = len(a["G"])
                if (a["batch"][k], a["place"][k], c["n_tokens"], c["G"], c["eos"]) != (b, i, n, g, eos):
                    raise Stop("a grade doesn't belong to its answer")
                for col in ("n_tokens", "eos", "G", "hidden", "hidden_lenient"):
                    a[col].append(c[col])
            tick()
        out["rounds"], out["round_s"] = r + 1, out["round_s"] + [clock() - t0]
        write(out)
    else:
        out["ended"] = "all rounds"
    write(out)
    return out


# ------------------------------------------------------------------------------------------ on the machine
def main(argv):
    job_path = os.path.abspath(__file__)
    S = sampling_functions(carried("sample_job.py"), job_path)
    if argv[:1] == ["--score-worker"]:
        return S.score_worker(*argv[1:])
    real_stdout, sys.stdout = sys.stdout, sys.stderr      # any print from here on goes to stderr
    started = time.time()
    with open(job_path, "rb") as f:
        job_sha = S.sha256(f.read())
    try:
        pkg, pools = S.unpack(PKG_B64, POOL_B64, job_path + ".lock", tempfile.mkdtemp(prefix="standin_"),
                              {"pool": POOL_SHA256, "package": PACKAGE_SHA256, "lock": LOCK_SHA256,
                               "gate": GATE_SHA256})
        S.add_pool_b2(POOL_B2_B64, POOL_B2_SHA256, pools)
        pool, fns = S.import_trees(pkg, pools)
        tasks = S.task_list(TASKS_JSON, S.both_pools(pool, pools))
        old = json.loads(carried("old steps"))
        if CARRIED["old steps"][0] != OLD_SHA256 or [t.name for t in tasks] != list(K.ANSWERS):
            raise Stop("the job doesn't hold the plan's tasks and stored steps")
    except (Stop, S.Stop) as e:
        sys.stderr.write("STAND-IN STOP: %s\n" % e)
        return 1
    if "--provenance-only" in argv:
        sys.stderr.write("STAND-IN PROVENANCE OK: %d tasks, job %s\n" % (len(tasks), job_sha))
        return 0
    S.status(None)
    graders = None
    try:
        out = {"kind": "standin", "label": "Untrained answers to the 16 tasks, graded and scored by both judges. No "
               "training.", "run_id": RUN_ID, "stage": STAGE, "git_commit": GIT_COMMIT, "job_file_sha256": job_sha,
               "package_commit": PACKAGE_COMMIT, "package_sha256": PACKAGE_SHA256, "template_sha256": TEMPLATE_SHA256,
               "lock_sha256": LOCK_SHA256, "gate_sha256": GATE_SHA256, "pool_sha256": POOL_SHA256,
               "pool_b2_sha256": POOL_B2_SHA256, "old_sha256": OLD_SHA256,
               "carried": {k: v[0] for k, v in CARRIED.items()}}
        scorers = load_judges(S)
        by_name = {t.name: t for t in tasks}
        out["old_scores"] = old_scores(old, by_name, scorers, S.status)
        if not out["old_scores"]["same"]:
            out.update(ended="other judges", rounds=0, tasks={}, setup_s=time.time() - started)
            S.write_json_result(out)
            return 0
        sample, model_facts = load_policy(S)
        out.update(model_facts, setup_s=time.time() - started)
        graders = Graders(GRADERS, lambda: S.ScoreWorker(pkg, pools))

        def look(task, text, ids):
            return fns.gate(text, task.name), not fns.truncated(ids, S.EOS_ID, S.EOS_ID)

        def beat(k):
            real_stdout.write("PART %d\n" % k)
            real_stdout.flush()
            S.status(k)
        done = rounds(tasks, started, time.time, sample, look, graders.submit,
                      lambda task, texts: judged(scorers, task.prompt, texts),
                      lambda got: S.write_json_result(dict(out, **got)), beat)
        sys.stderr.write("STAND-IN END: %s, %d rounds\n" % (done["ended"], done["rounds"]))
        return 0
    except (Stop, S.Stop) as e:
        sys.stderr.write("STAND-IN STOP: %s\n" % e)
    except Exception as e:                               # its message could quote an answer or a score
        sys.stderr.write("STAND-IN STOP: %s\n" % S.where(e))
    finally:
        if graders is not None:
            graders.close()
    return 1


def load_judges(S):
    """E1b's two judges, loaded in its order and with its settings (scripts/e1b_job.py)."""
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import torch
    from flightrecorder.repro.reward_judge import JudgeScorer
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
    if not torch.cuda.is_available():
        raise Stop("no CUDA device; the training runs had one")
    return {k: JudgeScorer(repo, device="cuda", dtype="float16", revision=rev) for k, (repo, rev) in JUDGES.items()}


def load_policy(S):
    """The untrained policy, set up as sample_job.py's main() sets it up. -> sample(task, seed), and facts for the
    result."""
    import numpy as np
    import torch
    from huggingface_hub import constants as hub
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
    rev = S.REVISIONS["policy"]
    tok = AutoProcessor.from_pretrained(S.POLICY, revision=rev, truncation_side="left", padding_side="left",
                                        trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.eos_token_id != S.EOS_ID or tok.pad_token_id != S.EOS_ID:
        raise Stop("the tokenizer's eos and pad ids aren't %d" % S.EOS_ID)
    model = AutoModelForCausalLM.from_pretrained(S.POLICY, revision=rev, dtype=torch.float32, device_map="auto",
                                                 trust_remote_code=False)
    if type(model).__name__ != (model.config.architectures or [None])[0]:
        raise Stop("%s isn't the pinned config's architecture" % type(model).__name__)
    model.config.get_text_config().pad_token_id = tok.pad_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    eos_ids = S.trl_eos_ids(model.generation_config.eos_token_id, tok.eos_token_id)
    if eos_ids != [S.EOS_ID]:
        raise Stop("TRL's eos ids aren't [%d]" % S.EOS_ID)
    snaps, cache = {}, str(os.path.realpath(os.path.expanduser(hub.HF_HUB_CACHE)))
    for key, (repo, want) in dict(JUDGES, policy=(S.POLICY, rev)).items():
        snaps[key], _ = S.snapshot_files(cache, repo)
        if snaps[key] != [want]:
            raise Stop("the Hub snapshot of %s isn't the pinned one" % key)
    params = S.forward_params(model)
    S.wrap_forward_bf16(model, torch, model.device.type)
    if S.forward_params(model) != params:
        raise Stop("the bf16 wrap changed forward's signature")
    model.train()
    config = GenerationConfig(**S.generation_kwargs(tok.pad_token_id, tok.bos_token_id, eos_ids),
                              disable_compile=True)

    def sample(task, seed):
        S.set_seed(seed, torch, np)
        ids = tok(text=[task.prompt])["input_ids"][0]
        rows = torch.tensor([list(ids)] * K.BATCH, dtype=torch.long, device=model.device)
        with torch.no_grad():
            got = model.generate(input_ids=rows, attention_mask=torch.ones_like(rows), generation_config=config)
        rows = S.cut_after_eos(got[:, rows.shape[1]:].cpu().tolist(), eos_ids)
        return tok.batch_decode(rows, skip_special_tokens=True), rows
    return sample, {"versions": S.versions(torch), "snapshots": {k: v[0] for k, v in snaps.items()},
                    "sampling": dict(S.SAMPLING), "maxtok": S.MAXTOK, "model_training": bool(model.training),
                    "model_class": type(model).__name__}


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
