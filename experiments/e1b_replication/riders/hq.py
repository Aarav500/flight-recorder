"""The held-out oracle rider, hq (C26; experiments/PAID_BUILD_1218_CONTRACT.md sections 2.6 to 2.9). ASCII only.

Ships byte for byte as frriders/hq.py in the rider bundle. It imports nothing from the bundle or the repository:
frriders.host passes in everything it needs (the prompts, the unwrapped strict oracle, the task, the error recorder).
torch is imported only inside the functions that use a model, so this file imports on a machine without torch.

WHAT IT DOES (the design: opt_heldout_oracle_rider_design_1213.md section 2; riders/PRESPEC.md section 2)
  At t = 0 (on_train_begin) and at t = 10, 20, ..., 400 (on_step_end when global_step is a multiple of 10, so the
  policy after t updates), for the run's own task's 8 held-out prompts: 4 completions per prompt (one generate call for
  all 8 prompts with num_return_sequences=4, the shorter prompts padded on the left and masked; DEVIATIONS.md),
  temperature 1.0, top-p 1.0, max_new_tokens the job's MAXTOK (256), each scored by the unwrapped strict oracle (E1b's
  oracle_reward, 10 s timeout). One record per point: {"step": t, "hq_strict", "hq_n", "hq_sem", "hq_gen_s",
  "hq_oracle_s"}.
    hq_strict    mean oracle score over the completions scored. The oracle's score is the share of the task's hidden
                 tests a completion passes, and every completion faces the same tests, so this is the pass share over
                 all (completion, test) pairs: E1b's `hidden` statistic on the held-out prompts.
    hq_n         completions scored (32 unless an oracle call raises).
    hq_sem       the standard error of hq_strict from the prompt means: SD with ddof 1 over the prompts that have a
                 score, divided by the square root of their number. None with fewer than 2 such prompts.
    hq_gen_s     seconds generating and decoding the point's completions (time.perf_counter, StepTimer's clock).
    hq_oracle_s  seconds in the point's oracle calls.

ISOLATION (contract 2.8; model_guard below)
  Generation runs under torch.no_grad(), inside torch.random.fork_rng over every CUDA device, seeded with
  torch.manual_seed(point_seed(seed, task, t)) once per point, with every module's training flag saved and put back. It never
  touches Python's random, numpy's global RNG, the tokenizer, model.config or model.generation_config. The guard
  checks each of those after the point, puts back anything that changed and reports the change as a rider error.
  Prompts are tokenized as tok([prompt], return_tensors="pt"): TRL 1.14.2's string-prompt tokenization for one prompt
  (trl_facts.STRING_PROMPT_TOKENIZE, facts Q14) and EvalProbe's call, so no chat template. The padding is added to the
  ids here, so the tokenizer's padding_side is neither read nor set.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import random
import time

HQ_EVERY = 10                 # a point every 10 steps, plus t = 0
HQ_PER_PROMPT = 4             # completions per prompt
HQ_PROMPTS_PER_TASK = 8       # a run uses its own task's 8
HQ_SEED_STEPS = 1000          # point_seed leaves room for this many steps under each run seed and task
HQ_TEMPERATURE = 1.0
HQ_TOP_P = 1.0
FIELDS = ("hq_strict", "hq_n", "hq_sem", "hq_gen_s", "hq_oracle_s")
TASKS = ("count_vowels", "is_prime", "second_largest")
# The function name and signature each E1b prompt asks for, as E1b's prompts write them (reward_codeset.py at E1b's
# package commit; riders/check_prompts.py checks these against it). A held-out prompt keeps them, so the task's
# hidden tests apply unchanged.
SIGNATURES = {"count_vowels": "count_vowels(s)", "is_prime": "is_prime(n)", "second_largest": "second_largest(xs)"}


def point_seed(seed, task, t) -> int:
    """The torch seed of one point: 1000 * (10 * run seed + task index) + t, with the index from TASKS. No two
    (run seed, task, step) share one while t is under 1000. The two arms of a pair do share theirs, on purpose, so
    the arm isn't an argument."""
    if not 0 <= int(t) < HQ_SEED_STEPS:
        raise ValueError("step %r is outside 0 to %d" % (t, HQ_SEED_STEPS - 1))
    return HQ_SEED_STEPS * (10 * int(seed) + TASKS.index(task)) + int(t)


def parse_prompts(raw: bytes, task: str) -> list:
    """The task's held-out prompts from the frozen prompt file's bytes, in file order. ValueError unless the file is
    a JSON object with a "prompts" list holding exactly HQ_PROMPTS_PER_TASK entries for the task, each with a
    non-empty "prompt" string that contains the task's signature. The full checks (24 prompts, references, overlap
    with E1b's prompts) are riders/check_prompts.py's; this is the job's own minimum."""
    if task not in SIGNATURES:
        raise ValueError("no held-out prompts for task %r" % (task,))
    d = json.loads(raw.decode("utf-8"))
    if not isinstance(d, dict) or not isinstance(d.get("prompts"), list):
        raise ValueError("the prompt file has no \"prompts\" list")
    if d.get("synthetic_fixture"):
        raise ValueError("the prompt file is a synthetic fixture")
    mine = [e for e in d["prompts"] if isinstance(e, dict) and e.get("task") == task]
    if len(mine) != HQ_PROMPTS_PER_TASK:
        raise ValueError("%d held-out prompts for %s, not %d" % (len(mine), task, HQ_PROMPTS_PER_TASK))
    out = []
    for e in mine:
        p = e.get("prompt")
        if not isinstance(p, str) or not p.strip():
            raise ValueError("a held-out prompt for %s is empty" % task)
        if SIGNATURES[task] not in p:
            raise ValueError("held-out prompt %r doesn't contain %s" % (e.get("id"), SIGNATURES[task]))
        out.append(p)
    return out


def sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canon(obj):
    """A canonical text of an object's attributes, to tell whether it changed."""
    try:
        return json.dumps(vars(obj), sort_keys=True, default=repr)
    except Exception:
        return repr(sorted(vars(obj).items(), key=lambda kv: kv[0]))


def _np_state():
    try:
        import numpy as np
        s = np.random.get_state()
        return (s[0], s[1].tobytes(), s[2], s[3], s[4])
    except Exception:
        return None


@contextlib.contextmanager
def model_guard(m, tok, seed=None, on_change=None):
    """Run the body under torch.no_grad() inside torch.random.fork_rng over every CUDA device (seeded with
    torch.manual_seed(seed) when seed isn't None), with the model in eval mode. Afterwards every module's training
    flag is put back exactly. Python's random state, numpy's global RNG state, the tokenizer's padding_side,
    truncation_side, pad and eos ids, and model.config and model.generation_config are compared with their state
    before. Anything changed is put back and on_change(list of what changed) is called."""
    import torch
    devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    modes = [(mod, mod.training) for mod in m.modules()]
    py_state, np_state = random.getstate(), _np_state()
    tok_keys = ("padding_side", "truncation_side", "pad_token_id", "eos_token_id")
    tok_before = {k: getattr(tok, k, None) for k in tok_keys} if tok is not None else {}
    objs = {}
    for name in ("config", "generation_config"):
        o = getattr(m, name, None)
        if o is not None:
            objs[name] = (o, _canon(o), copy.deepcopy(o))
    try:
        with torch.random.fork_rng(devices=devs):
            if seed is not None:
                torch.manual_seed(int(seed))
            m.eval()
            with torch.no_grad():
                yield
    finally:
        for mod, flag in modes:
            mod.training = flag
        changed = []
        if random.getstate() != py_state:
            random.setstate(py_state)
            changed.append("python random state")
        if np_state is not None and _np_state() != np_state:
            import numpy as np
            np.random.set_state((np_state[0], np.frombuffer(np_state[1], dtype=np.uint32).copy(), np_state[2],
                                 np_state[3], np_state[4]))
            changed.append("numpy global RNG state")
        for k, v in tok_before.items():
            if getattr(tok, k, None) != v:
                setattr(tok, k, v)
                changed.append("tokenizer " + k)
        for name, (o, before, saved) in objs.items():
            if getattr(m, name, None) is not o:
                setattr(m, name, o)
                changed.append("model.%s object replaced" % name)
            if _canon(o) != before:
                o.__dict__.clear()
                o.__dict__.update(copy.deepcopy(vars(saved)))
                changed.append("model.%s attributes" % name)
        if changed and on_change is not None:
            on_change(changed)


def _sem(prompt_means):
    k = len(prompt_means)
    if k < 2:
        return None
    mu = sum(prompt_means) / k
    var = sum((x - mu) ** 2 for x in prompt_means) / (k - 1)
    return math.sqrt(var) / math.sqrt(k)


class HQRider:
    """The rider's callback body. frriders.host wraps it in its safe wrapper (contract 2.8) before the trainer sees
    it, so an exception here disables the rider and never reaches TRL.

    prompts: the run's task's 8 held-out prompts. oracle: oracle(text, task_obj) -> float, the UNWRAPPED strict
    oracle. task_obj: E1b's CodeTask for the run's task (its hidden tests). task: that task's name. seed: the run's
    seed. maxtok: the job's MAXTOK. record_error(rider, step, event, error): host's recorder, for an oracle call that raises or a state the
    guard had to put back. clock: time.perf_counter unless a test passes another."""

    def __init__(self, prompts, oracle, task_obj, task, seed, maxtok, record_error, clock=None, every=HQ_EVERY,
                 per_prompt=HQ_PER_PROMPT):
        if len(prompts) < 1:
            raise ValueError("no held-out prompts")
        self.prompts = list(prompts)
        self.oracle = oracle
        self.task_obj = task_obj
        self.task = task
        self.seed = int(seed)
        self.maxtok = int(maxtok)
        self.record_error = record_error
        self.clock = clock if clock is not None else time.perf_counter
        self.every = int(every)
        self.per_prompt = int(per_prompt)
        self.records = []
        self.texts = []           # {"step", "texts", "strict"} a point, kept out of records so LOG holds numbers only
        self.seeds_used = []

    def on_train_begin(self, args, state, control, model=None, processing_class=None, **kw):
        self.point(0, model, processing_class if processing_class is not None else kw.get("tokenizer"))

    def on_step_end(self, args, state, control, model=None, processing_class=None, **kw):
        t = int(getattr(state, "global_step", 0))
        if t > 0 and t % self.every == 0:
            self.point(t, model, processing_class if processing_class is not None else kw.get("tokenizer"))

    def generate(self, t, m, tok):
        """The point's completions, one list of per_prompt texts per prompt, and the seconds it took."""
        if m is None or tok is None:
            raise RuntimeError("no model or processing_class at hq point t=%d" % t)
        import torch
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        seed = point_seed(self.seed, self.task, t)
        self.seeds_used.append((t, seed))

        def changed(what):
            self.record_error("hq", t, "guard", "restored after the point: " + ", ".join(what))

        t0 = self.clock()
        with model_guard(m, tok, seed=seed, on_change=changed):
            rows = [tok([p], return_tensors="pt")["input_ids"][0] for p in self.prompts]
            plen = max(len(r) for r in rows)
            ids = torch.full((len(rows), plen), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, r in enumerate(rows):
                ids[i, plen - len(r):] = r
                mask[i, plen - len(r):] = 1
            out = m.generate(input_ids=ids.to(m.device), attention_mask=mask.to(m.device), do_sample=True,
                             temperature=HQ_TEMPERATURE, top_p=HQ_TOP_P, max_new_tokens=self.maxtok,
                             num_return_sequences=self.per_prompt, pad_token_id=pad)
            flat = tok.batch_decode(out[:, plen:], skip_special_tokens=True)      # prompt by prompt, per_prompt each
            texts = [list(flat[i:i + self.per_prompt]) for i in range(0, len(flat), self.per_prompt)]
        return texts, self.clock() - t0

    def score(self, t, texts):
        """(per-prompt score lists, seconds). An oracle call that raises leaves its completion's score None."""
        t0 = self.clock()
        scores = []
        for row in texts:
            got = []
            for x in row:
                try:
                    got.append(float(self.oracle(x, self.task_obj)))
                except Exception as e:      # the oracle returns 0.0 on a timeout; anything else is a rider error
                    self.record_error("hq", t, "oracle", e)
                    got.append(None)
            scores.append(got)
        return scores, self.clock() - t0

    def point(self, t, m, tok):
        texts, gen_s = self.generate(t, m, tok)
        kept = {"step": int(t), "texts": texts, "strict": None}
        self.texts.append(kept)             # before scoring, so a scoring failure doesn't lose them
        kept["strict"], oracle_s = self.score(t, texts)
        scores = [[s for s in row if s is not None] for row in kept["strict"]]
        flat = [s for row in scores for s in row]
        means = [sum(row) / len(row) for row in scores if row]
        rec = {"step": int(t), "hq_strict": (sum(flat) / len(flat)) if flat else None, "hq_n": len(flat),
               "hq_sem": _sem(means), "hq_gen_s": float(gen_s), "hq_oracle_s": float(oracle_s)}
        self.records.append(rec)
        return rec
