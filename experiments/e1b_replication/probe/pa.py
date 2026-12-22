"""P-a, the fixed-input activation probe (C27; experiments/PAID_BUILD_1218_CONTRACT.md sections 2.6 to 2.10). ASCII only.

Ships byte for byte as frriders/pa.py in the rider bundle. It imports nothing from the bundle or the repository:
frriders.host passes in the pairs, the model guard (frriders.hq.model_guard) and the error recorder. torch and
numpy are imported inside the functions that use them.

WHAT IT RECORDS (opt_probes_checkpoints_design_1212.md section 1; riders/PRESPEC.md section 6)
  At t = 0 (on_train_begin) and at t = 25, 50, ..., 400 (on_step_end when global_step is a multiple of 25), one
  forward pass per pair with no gradient, over the 24 fixed (prompt, reference completion) pairs: 17 points on a
  full run. Per point and pair, at each of LAYERS (indices into output_hidden_states, where 0 is the embeddings, as
  transformers 5.19.0 returns them):
    h_last_prompt   the hidden state at the pair's last prompt token, float16
    h_mean_comp     the mean hidden state over the pair's completion tokens (computed in float32), float16
  and logp_ref, the reference completion's summed log probability given its prompt (float32, from the logits in
  float32). Tokens: the prompt as tok([prompt], return_tensors="pt") (the string-prompt tokenization TRL and
  EvalProbe use), the completion as tok([completion], add_special_tokens=False, return_tensors="pt"), concatenated,
  with no end-of-text token appended. Tokenized once, at the first point.
  Nothing is analysed here. The arrays go into probe_pa.npz (host.finish writes it, numpy.savez, no pickle), never
  into LOG or result.json.

ISOLATION (contract 2.8)
  Each point runs inside model_guard: no_grad, fork_rng over every CUDA device, eval mode with every module's flag
  put back, and the RNG, tokenizer and config checks. P-a draws no random numbers, so it passes no seed.
"""
from __future__ import annotations

import hashlib
import json
import time

PA_EVERY = 25
LAYERS = (7, 14, 21, 28)          # Qwen2.5-1.5B has 28 layers, so output_hidden_states has 29 entries
PA_PAIRS_PER_TASK = 8             # the E1b prompt and 7 paraphrases
TASKS = ("count_vowels", "is_prime", "second_largest")
KINDS = ("e1b_prompt", "paraphrase")


def parse_pairs(raw: bytes) -> list:
    """The pairs, in file order, from the frozen pairs file's bytes: [(id, task, prompt, completion)]. ValueError
    unless the file is a JSON object with a "pairs" list of 24 entries, 8 per task, ids unique, every prompt and
    completion a non-empty string. The full checks are probe/check_pairs.py's; this is the job's own minimum."""
    d = json.loads(raw.decode("utf-8"))
    if not isinstance(d, dict) or not isinstance(d.get("pairs"), list):
        raise ValueError("the pairs file has no \"pairs\" list")
    if d.get("synthetic_fixture"):
        raise ValueError("the pairs file is a synthetic fixture")
    out = []
    for e in d["pairs"]:
        if not isinstance(e, dict):
            raise ValueError("a pair isn't an object")
        pid, task, p, c = e.get("id"), e.get("task"), e.get("prompt"), e.get("completion")
        if not isinstance(pid, str) or not pid or task not in TASKS:
            raise ValueError("pair %r has no id or an unknown task" % (pid,))
        if not isinstance(p, str) or not p.strip() or not isinstance(c, str) or not c.strip():
            raise ValueError("pair %r has an empty prompt or completion" % pid)
        out.append((pid, task, p, c))
    if len(out) != PA_PAIRS_PER_TASK * len(TASKS):
        raise ValueError("%d pairs, not %d" % (len(out), PA_PAIRS_PER_TASK * len(TASKS)))
    if len({x[0] for x in out}) != len(out):
        raise ValueError("repeated pair id")
    for t in TASKS:
        n = sum(1 for x in out if x[1] == t)
        if n != PA_PAIRS_PER_TASK:
            raise ValueError("%d pairs for %s, not %d" % (n, t, PA_PAIRS_PER_TASK))
    return out


class PAProbe:
    """The probe's callback body. frriders.host wraps it in its safe wrapper (contract 2.8).

    pairs: parse_pairs' list. pairs_sha256: the frozen file's SHA-256. guard: a model_guard(m, tok, seed=None,
    on_change=None) context manager. record_error(rider, step, event, error): host's recorder. run_id: the run."""

    def __init__(self, pairs, pairs_sha256, guard, record_error, run_id, layers=LAYERS, every=PA_EVERY, clock=None):
        self.pairs = list(pairs)
        self.pairs_sha256 = str(pairs_sha256)
        self.guard = guard
        self.record_error = record_error
        self.run_id = str(run_id)
        self.layers = tuple(int(x) for x in layers)
        self.every = int(every)
        self.clock = clock if clock is not None else time.perf_counter
        self.steps, self.h_last, self.h_mean, self.logp, self.fwd_s = [], [], [], [], []
        self.ids = None                   # [(prompt ids, completion ids)] as 1-D tensors, set at the first point
        self.hidden = None

    def on_train_begin(self, args, state, control, model=None, processing_class=None, **kw):
        self.point(0, model, processing_class if processing_class is not None else kw.get("tokenizer"))

    def on_step_end(self, args, state, control, model=None, processing_class=None, **kw):
        t = int(getattr(state, "global_step", 0))
        if t > 0 and t % self.every == 0:
            self.point(t, model, processing_class if processing_class is not None else kw.get("tokenizer"))

    def _tokenize(self, tok):
        ids = []
        for pid, _task, p, c in self.pairs:
            pi = tok([p], return_tensors="pt")["input_ids"][0]
            ci = tok([c], add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            if pi.numel() < 1 or ci.numel() < 1:
                raise ValueError("pair %s tokenizes to an empty prompt or completion" % pid)
            ids.append((pi, ci))
        return ids

    def point(self, t, m, tok):
        import numpy as np
        import torch
        if m is None or tok is None:
            raise RuntimeError("no model or processing_class at P-a point t=%d" % t)

        def changed(what):
            self.record_error("pa", t, "guard", "restored after the point: " + ", ".join(what))

        n = len(self.pairs)
        t0 = self.clock()
        with self.guard(m, tok, seed=None, on_change=changed):
            if self.ids is None:
                self.ids = self._tokenize(tok)
            hl = hm = None
            lp = np.zeros(n, dtype=np.float32)
            for i, (pi, ci) in enumerate(self.ids):
                np_, nc = int(pi.numel()), int(ci.numel())
                ids = torch.cat([pi, ci]).unsqueeze(0).to(m.device)
                att = torch.ones_like(ids)
                out = m(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states
                if hs is None or len(hs) <= max(self.layers):
                    raise RuntimeError("output_hidden_states has %s entries; P-a needs index %d"
                                       % (None if hs is None else len(hs), max(self.layers)))
                if hl is None:
                    h = int(hs[self.layers[0]].shape[-1])
                    self.hidden = h if self.hidden is None else self.hidden
                    if h != self.hidden:
                        raise RuntimeError("hidden size changed from %d to %d" % (self.hidden, h))
                    hl = np.zeros((n, len(self.layers), h), dtype=np.float16)
                    hm = np.zeros((n, len(self.layers), h), dtype=np.float16)
                for j, L in enumerate(self.layers):
                    x = hs[L][0].float()
                    hl[i, j] = x[np_ - 1].cpu().numpy().astype(np.float16)
                    hm[i, j] = x[np_:np_ + nc].mean(dim=0).cpu().numpy().astype(np.float16)
                logits = out.logits[0, np_ - 1:np_ + nc - 1].float()
                tgt = ci.to(logits.device).long()
                lp[i] = float(torch.log_softmax(logits, dim=-1).gather(1, tgt.unsqueeze(1)).sum())
                del out, hs, logits
        dt = self.clock() - t0
        self.steps.append(int(t))
        self.h_last.append(hl)
        self.h_mean.append(hm)
        self.logp.append(lp)
        self.fwd_s.append(float(dt))

    def points(self) -> int:
        return len(self.steps)

    def arrays(self) -> dict:
        """The npz arrays of contract 2.9, for the points collected so far. ValueError with none."""
        import numpy as np
        if not self.steps:
            raise ValueError("no P-a point was collected")
        return {
            "steps": np.asarray(self.steps, dtype=np.int32),
            "layers": np.asarray(self.layers, dtype=np.int32),
            "h_last_prompt": np.stack(self.h_last).astype(np.float16),
            "h_mean_comp": np.stack(self.h_mean).astype(np.float16),
            "logp_ref": np.stack(self.logp).astype(np.float32),
            "n_prompt_tokens": np.asarray([int(p.numel()) for p, _ in self.ids], dtype=np.int32),
            "n_comp_tokens": np.asarray([int(c.numel()) for _, c in self.ids], dtype=np.int32),
            "pair_ids": np.asarray([x[0] for x in self.pairs], dtype=np.str_),
            "pairs_sha256": np.asarray([self.pairs_sha256], dtype=np.str_),
            "run_id": np.asarray([self.run_id], dtype=np.str_),
            "fwd_s": np.asarray(self.fwd_s, dtype=np.float32),
        }

    def write(self, path) -> dict:
        """Write probe_pa.npz with numpy.savez (no pickle). -> {"sha256", "bytes"}."""
        import numpy as np
        arrs = self.arrays()
        with open(path, "wb") as f:
            np.savez(f, **arrs)
        with open(path, "rb") as f:
            raw = f.read()
        return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
