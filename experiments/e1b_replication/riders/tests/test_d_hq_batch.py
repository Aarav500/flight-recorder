"""hq generates a point's 32 completions in one call (DEVIATIONS.md, the faster held-out step). ASCII only."""
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

import dtest_util as U

T = U.tiny()
SJ = U.stub_job()
HERE = Path(__file__).resolve().parent


def rider(hq, errs=None, prompts=None):
    prompts = prompts if prompts is not None else hq.parse_prompts(SJ.synthetic_hq_prompts(False), "count_vowels")
    return hq.HQRider(prompts, None, None, "count_vowels", 1399, 16, lambda *a: (errs if errs is not None else
                                                                                []).append(a))


def spy(m):
    """m.generate, recording every call's arguments."""
    calls, real = [], m.generate

    def generate(**kw):
        calls.append(kw)
        return real(**kw)

    m.generate = generate
    return calls


@pytest.mark.parametrize("side", ["left", "right"])
def test_one_left_padded_call_a_point(frr, side):
    hq = frr[1]
    m, tok, errs = T.Qwen2ForCausalLM(seed=1), T.TinyTokenizer(), []
    tok.padding_side = side
    prompts = ["count_vowels(s) " + "x" * k for k in (5, 0, 9, 2, 7, 1, 3, 4)]
    calls = spy(m)
    texts, _ = rider(hq, errs, prompts).generate(10, m, tok)
    assert len(calls) == 1
    kw = calls[0]
    assert (kw["do_sample"], kw["temperature"], kw["top_p"], kw["max_new_tokens"], kw["num_return_sequences"],
            kw["pad_token_id"]) == (True, 1.0, 1.0, 16, 4, tok.pad_token_id)
    ids, mask = kw["input_ids"], kw["attention_mask"]
    n = max(len(p) for p in prompts)
    assert tuple(ids.shape) == tuple(mask.shape) == (8, n)
    for i, p in enumerate(prompts):
        k = len(p)
        assert mask[i].tolist() == [0] * (n - k) + [1] * k
        assert ids[i].tolist() == [tok.pad_token_id] * (n - k) + tok.encode(p)
    assert [len(row) for row in texts] == [4] * 8
    assert tok.padding_side == side and errs == []


def test_each_prompt_gets_its_own_completions(frr):
    hq = frr[1]
    m, tok = T.Qwen2ForCausalLM(seed=1), T.TinyTokenizer()
    prompts = ["count_vowels(s) " + "x" * k + c for k, c in zip((5, 0, 9, 2, 7, 1, 3, 4), "abcdefgh")]

    def echo(input_ids=None, num_return_sequences=1, **kw):
        rows = input_ids.repeat_interleave(num_return_sequences, dim=0)
        return torch.cat([rows, rows[:, -1:]], dim=1)          # the completion is the prompt's own last letter

    m.generate = echo
    texts, _ = rider(hq, prompts=prompts).generate(0, m, tok)
    assert texts == [[c] * 4 for c in "abcdefgh"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_real_transformers_padding_changes_no_completion(side):
    """A real Qwen2 (tiny, random): with sampling made deterministic, the padded batch gives each prompt what the
    prompt gives on its own. It runs whichever transformers is installed here, and warns when that isn't the job's
    (trl_facts' lock), which this test then doesn't cover."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-B", str(HERE / "hq_real_model.py"), str(U.RIDERS / "hq.py"), side],
                       capture_output=True, text=True, timeout=240, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    if "skip" in d:
        pytest.skip(d["skip"])
    if d["version"] != "5.19.0":
        warnings.warn("tested on transformers %s, not the job's 5.19.0" % d["version"])
    assert d["calls"] == [[[8, max(d["lengths"])], 4]] and len(set(d["lengths"])) > 4
    assert d["got"] == [[w] * 4 for w in d["want"]] and len(set(d["want"])) > 1
    assert d["errors"] == [] and d["side"] == side
