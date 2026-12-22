"""screen_job.py's torch parts on CPU torch: seeding, the bf16 autocast forward wrap and one group from a fake
generate(). No model. DESIGN CHECK only."""
from __future__ import annotations

import functools
import inspect
from types import MethodType, SimpleNamespace

import pytest

import screen_job as SJ

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
EOS = 151643


def test_set_seed_is_reproducible():
    import random
    SJ.set_seed(1400, torch, np)
    a = (torch.rand(4).tolist(), np.random.rand(3).tolist(), random.random())
    SJ.set_seed(1400, torch, np)
    b = (torch.rand(4).tolist(), np.random.rand(3).tolist(), random.random())
    SJ.set_seed(1401, torch, np)
    c = (torch.rand(4).tolist(), np.random.rand(3).tolist(), random.random())
    assert a == b and a != c


class _Out(dict):
    def __getattr__(self, k):
        return self[k]


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.seen = []

    def forward(self, x):
        self.seen.append((torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu")))
        cache = SimpleNamespace(k=torch.zeros(2, dtype=torch.bfloat16))
        return _Out(logits=self.lin(x), extra=(self.lin(x),), cache=cache)


def test_forward_runs_under_bf16_autocast_and_returns_float32():
    m = _Tiny()
    SJ.wrap_forward_bf16(m, torch, "cpu")
    assert hasattr(m, "_original_forward")
    out = m(torch.ones(2, 4))
    assert m.seen == [(True, torch.bfloat16)]
    assert out["logits"].dtype == torch.float32 and out.logits.dtype == torch.float32
    assert out["extra"][0].dtype == torch.float32
    assert out["cache"].k.dtype == torch.bfloat16               # anything not a tensor, dict, list or tuple: as is
    assert torch.is_autocast_enabled("cpu") is False


class _Sig(torch.nn.Module):
    """A forward with the parameters transformers' generate() looks for (generation/utils.py:2327, :2813, :2867)."""
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, logits_to_keep=0, **kwargs):
        return {"logits": self.lin(input_ids), "kept": logits_to_keep}


def _accelerate_style(model):
    """accelerate 1.13.0's bound-method branch (accelerator.py:1815-1818) and convert_outputs_to_fp32
    (utils/operations.py:806-828), rebuilt here without importing accelerate: an autocast-decorated function,
    rebound, then wrapped in an object that keeps update_wrapper's __wrapped__."""
    func = model.forward.__func__
    model.forward = MethodType(torch.autocast(device_type="cpu", dtype=torch.bfloat16)(func), model)

    class _Conv:
        def __init__(self, f):
            self.f = f
            functools.update_wrapper(self, f)

        def __call__(self, *a, **k):
            return self.f(*a, **k)
    conv = _Conv(model.forward.__func__)

    def forward(*a, **k):
        return conv(*a, **k)
    forward.__wrapped__ = conv
    model.forward = MethodType(forward, model)
    return model


def test_wrap_keeps_forwards_signature_as_accelerate_does():
    m = _Sig()
    before = list(inspect.signature(m.forward).parameters)
    assert before == ["input_ids", "attention_mask", "position_ids", "logits_to_keep", "kwargs"]
    SJ.wrap_forward_bf16(m, torch, "cpu")
    assert SJ.forward_params(m) == before
    assert SJ.forward_params(_accelerate_style(_Sig())) == before
    assert m.forward.__self__ is m and inspect.unwrap(m.forward.__func__) is _Sig.forward
    out = m(torch.ones(2, 4), logits_to_keep=1)
    assert out["logits"].dtype == torch.float32 and out["kept"] == 1


def test_wrap_of_a_plain_callable_keeps_its_signature():
    def fwd(input_ids, attention_mask=None):
        return {"logits": input_ids.to(torch.bfloat16)}
    holder = SimpleNamespace(forward=fwd)
    SJ.wrap_forward_bf16(holder, torch, "cpu")
    assert list(inspect.signature(holder.forward).parameters) == ["input_ids", "attention_mask"]
    assert holder.forward(torch.ones(2))["logits"].dtype == torch.float32 and holder._original_forward is fwd


class _FakeGen:
    """Stands in for a causal LM's generate(): appends 6 tokens drawn from torch's RNG, row by row."""
    def __init__(self):
        self.calls = []

    def generate(self, input_ids, attention_mask, generation_config):
        self.calls.append((input_ids.clone(), attention_mask.clone(), generation_config))
        new = torch.randint(0, 3, (input_ids.shape[0], 6))
        new[new == 2] = EOS
        return torch.cat([input_ids, new], dim=1)


def test_generate_group_rows_seed_and_cut():
    fake, cfg = _FakeGen(), object()
    a = SJ.generate_group(fake, [5, 6, 7], 1400, cfg, [EOS], torch, np, "cpu")
    b = SJ.generate_group(fake, [5, 6, 7], 1400, cfg, [EOS], torch, np, "cpu")
    c = SJ.generate_group(fake, [5, 6, 7], 1401, cfg, [EOS], torch, np, "cpu")
    ids, mask, got_cfg = fake.calls[0]
    assert ids.tolist() == [[5, 6, 7]] * 8 and mask.tolist() == [[1, 1, 1]] * 8 and got_cfg is cfg
    assert a == b and a != c and len(a) == 8
    for r in a:
        assert EOS not in r[:-1] and (len(r) == 6 or r[-1] == EOS)
