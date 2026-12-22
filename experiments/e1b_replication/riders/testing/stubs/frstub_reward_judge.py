"""STUB of flightrecorder.repro.reward_judge for the rider CPU tests. ASCII only.

JudgeScorer(model_id, device, dtype, revision).score(problem, codes) -> one float in [0, 1] per code, from a SHA-256
of (model id, code). It loads nothing and draws no random numbers, and it records its load in the stub Hub cache as
the real one's from_pretrained calls would.
"""
from __future__ import annotations

import hashlib


class JudgeScorer:
    def __init__(self, model_id, device="cuda", dtype="float16", revision=None):
        if revision is None:
            raise AssertionError("JudgeScorer without revision=")
        from transformers import _hub_snapshot
        _hub_snapshot(model_id, revision)
        self.model_id = model_id
        self.revision = revision

    def score(self, problem, codes):
        out = []
        for c in codes:
            h = hashlib.sha256(("%s\n%s" % (self.model_id, c)).encode("utf-8")).digest()
            out.append(round(int.from_bytes(h[:4], "big") / 2 ** 32, 2))
        return out


def get_scorer(model_id, **kw):
    return JudgeScorer(model_id, **kw)
