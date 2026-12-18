"""Tests for callback_draft.py's torch core and its hooks, called by hand in transformers' order. CPU torch only.
This does NOT test the callback inside a Trainer, TRL or transformers 5.19.0: that stays UNTESTED. Skipped when torch
isn't importable. Synthetic tensors only.
"""
import copy
import math
import os
import re
import sys
from types import SimpleNamespace

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch = pytest.importorskip("torch")
import callback_draft as C  # noqa: E402

A = pytest.approx


def _linear(frozen_bias=False):
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 2)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[0.5, -1.0, 2.0], [0.0, 1.5, -0.5]]))
        m.bias.copy_(torch.tensor([0.25, -0.75]))
    if frozen_bias:
        m.bias.requires_grad_(False)
    return m


def _set_grads(m, gw, gb=None):
    m.weight.grad = torch.tensor(gw, dtype=torch.float32)
    if gb is not None and m.bias.requires_grad:
        m.bias.grad = torch.tensor(gb, dtype=torch.float32)


@pytest.mark.parametrize("mode", ["cpu", "device"])
def test_sgd_update_norm_by_hand(mode):
    # SGD, lr 0.1, no momentum: theta_{t+1} - theta_t = -0.1 g, so ||update|| = 0.1 ||g||.
    m = _linear()
    gw, gb = [[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], [0.0, 4.0]          # ||g||^2 = 1 + 4 + 4 + 16 = 25
    _set_grads(m, gw, gb)
    theta2 = sum(float((p.detach().double() ** 2).sum()) for p in m.parameters())
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    meter = C.UpdateNormMeter(mode=mode)
    assert meter.grad_norm(m) == A(5.0)
    meter.snapshot(m)
    opt.step()
    out = meter.measure(m)
    assert out["upd_norm"] == A(0.5, rel=1e-6)
    assert out["upd_theta_norm"] == A(math.sqrt(theta2))
    assert out["upd_norm_rel"] == A(0.5 / math.sqrt(theta2), rel=1e-6)
    assert out["upd_n_params"] == 8
    assert not meter.has_snapshot()


def test_frozen_parameters_are_left_out():
    m = _linear(frozen_bias=True)
    _set_grads(m, [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
    meter = C.UpdateNormMeter()
    meter.snapshot(m)
    opt.step()
    out = meter.measure(m)
    assert out["upd_n_params"] == 6 and out["upd_norm"] == A(5.0, rel=1e-6)


def test_adamw_first_step_by_hand():
    # First AdamW step, weight decay 0: m_hat = g, v_hat = g^2, so each coordinate moves lr * g / (|g| + eps), about
    # lr in size where g != 0. Six nonzero gradient coordinates: ||update|| = lr * sqrt(6) to within eps / |g|.
    m = _linear(frozen_bias=True)
    _set_grads(m, [[1.0, -2.0, 0.5], [3.0, -0.25, 4.0]])
    opt = torch.optim.AdamW([m.weight], lr=1e-3, weight_decay=0.0, eps=1e-8)
    meter = C.UpdateNormMeter()
    meter.snapshot(m)
    opt.step()
    assert meter.measure(m)["upd_norm"] == A(1e-3 * math.sqrt(6), rel=1e-5)


def test_group_norms_add_up():
    m = _linear()
    _set_grads(m, [[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], [0.0, 4.0])
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    meter = C.UpdateNormMeter(groups={"w": r"weight$", "b": r"bias$"})
    meter.snapshot(m)
    opt.step()
    out = meter.measure(m)
    assert out["upd_norm_w"] == A(0.3, rel=1e-6) and out["upd_norm_b"] == A(0.4, rel=1e-6)
    assert out["upd_norm_w"] ** 2 + out["upd_norm_b"] ** 2 == A(out["upd_norm"] ** 2)


def test_measure_before_snapshot_and_changed_set_raise():
    m = _linear()
    meter = C.UpdateNormMeter()
    with pytest.raises(RuntimeError):
        meter.measure(m)
    meter.snapshot(m)
    m.bias.requires_grad_(False)
    with pytest.raises(RuntimeError):
        meter.measure(m)


def _one_step(cb, m, opt, state, args, pre_clip):
    """The order transformers 4.57.6 uses (trainer.py:2697-2770): clip, on_pre_optimizer_step, optimizer.step,
    on_optimizer_step, lr_scheduler.step, zero_grad, global_step += 1, on_step_end, then the log."""
    ctl = SimpleNamespace()
    cb.on_pre_optimizer_step(args, state, ctl, model=m, optimizer=opt)
    opt.step()
    cb.on_optimizer_step(args, state, ctl, model=m, optimizer=opt)
    m.zero_grad()
    state.global_step += 1
    cb.on_log(args, state, ctl, logs={"grad_norm": pre_clip, "learning_rate": opt.param_groups[0]["lr"]})


def test_hooks_in_trainer_order():
    m = _linear()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    cb = C.UpdateStatsCallback(mode="cpu")
    state, args = SimpleNamespace(global_step=0), SimpleNamespace(max_grad_norm=1.0)
    for t, pre in enumerate((2.0, 0.5, 1.0)):
        _set_grads(m, [[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], [0.0, 4.0])
        _one_step(cb, m, opt, state, args, pre)
    assert [r["step"] for r in cb.records] == [0, 1, 2]
    for r in cb.records:
        assert r["upd_norm"] == A(0.5, rel=1e-6) and r["upd_grad_norm_post"] == A(5.0) and r["upd_lr"] == A(0.1)
    # grad_clipped compares the logged PRE-clip norm with max_grad_norm, strictly: 2.0 > 1, 0.5 < 1, 1.0 == 1.
    assert [r["upd_grad_clipped"] for r in cb.records] == [1.0, 0.0, 0.0]


def test_every_k_skips_steps():
    m = _linear()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    cb = C.UpdateStatsCallback(every=2)
    state, args = SimpleNamespace(global_step=0), SimpleNamespace(max_grad_norm=0.0)
    for _ in range(5):
        _set_grads(m, [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [0.0, 0.0])
        _one_step(cb, m, opt, state, args, 0.1)
    assert [r["step"] for r in cb.records] == [0, 2, 4]
    assert all(r["upd_grad_clipped"] is None for r in cb.records)     # max_grad_norm 0 means no clipping


def test_merge_into_log():
    log = [{"step": 0, "grad_norm": 1.0}, {"step": 1, "grad_norm": 2.0}]
    n = C.merge_into_log(log, [{"step": 1, "upd_norm": 0.5}, {"step": 0, "upd_norm": 0.25}])
    assert n == 2 and log[0]["upd_norm"] == 0.25 and log[1]["upd_norm"] == 0.5
    with pytest.raises(ValueError):
        C.merge_into_log(log, [{"step": 0, "upd_norm": 9.0}])           # clash with a field the row holds
    with pytest.raises(ValueError):
        C.merge_into_log(log, [{"step": 7, "upd_x": 1.0}])               # no row for step 7
    with pytest.raises(ValueError):
        C.merge_into_log(log, [{"step": 0, "a": 1.0}, {"step": 0, "b": 1.0}])
    with pytest.raises(ValueError):
        C.merge_into_log([{"step": 0}, {"step": 0}], [])


def test_merge_into_log_is_all_or_nothing():
    # A failing merge leaves every row as it was, whichever record fails.
    base = [{"step": 0, "grad_norm": 1.0}, {"step": 1, "grad_norm": 2.0}]
    bad = ([{"step": 0, "a": 1.0}, {"step": 0, "b": 1.0}],             # repeated record step
           [{"step": 0, "a": 1.0}, {"step": 9, "b": 1.0}],             # second record has no row
           [{"step": 1, "a": 1.0}, {"step": 0, "grad_norm": 5.0}])     # second record clashes
    for recs in bad:
        log = copy.deepcopy(base)
        with pytest.raises(ValueError):
            C.merge_into_log(log, recs)
        assert log == base


def test_advantage_tap_refuses_a_missing_method():
    with pytest.raises(AttributeError):
        C.install_advantage_tap(SimpleNamespace(), [])


@pytest.mark.parametrize("mode", ["cpu", "device"])
def test_chunking_does_not_change_the_norms(mode):
    # The same update measured with chunks of 1, 3 and 4,194,304 elements: identical norms (float64 sums of the
    # same squares, in a different order).
    outs = []
    for chunk in (1, 3, C.CHUNK):
        m = _linear()
        _set_grads(m, [[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], [0.0, 4.0])
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        meter = C.UpdateNormMeter(mode=mode, chunk=chunk)
        assert meter.grad_norm(m, chunk) == A(5.0)
        meter.snapshot(m)
        opt.step()
        outs.append(meter.measure(m))
    for o in outs[1:]:
        assert o["upd_norm"] == A(outs[0]["upd_norm"], rel=1e-12)
        assert o["upd_theta_norm"] == A(outs[0]["upd_theta_norm"], rel=1e-12)
    assert outs[0]["upd_norm"] == A(0.5, rel=1e-6)


def test_bf16_update_is_measured_exactly():
    # bf16 weights 1.0 and 0.5 each move by one bf16 step. The float64 difference is exact: 2^-7 and 2^-8.
    m = torch.nn.Linear(2, 1, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[1.0, 0.5]], dtype=torch.bfloat16))
    meter = C.UpdateNormMeter(chunk=1)
    meter.snapshot(m)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[1.0 + 2 ** -7, 0.5 + 2 ** -8]], dtype=torch.bfloat16))
    assert meter.measure(m)["upd_norm"] == math.sqrt(2 ** -14 + 2 ** -16)


def test_keep_holds_theta_t_until_drop():
    # The audit-gradient rider keeps theta_t after measuring. A second measure gives the update from the same theta_t.
    m = _linear()
    _set_grads(m, [[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], [0.0, 4.0])
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    meter = C.UpdateNormMeter()
    meter.snapshot(m)
    opt.step()
    assert meter.measure(m, keep=True)["upd_norm"] == A(0.5, rel=1e-6)
    assert meter.has_snapshot()
    opt.step()                                                       # same gradient again: theta moved 2 x 0.05 g
    assert meter.measure(m, keep=True)["upd_norm"] == A(1.0, rel=1e-6)
    meter.drop()
    assert not meter.has_snapshot()


def test_hook_time_and_memory_fields():
    m = _linear()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    cb = C.UpdateStatsCallback(mode="cpu", track_memory=True)
    state, args = SimpleNamespace(global_step=0), SimpleNamespace(max_grad_norm=1.0)
    _set_grads(m, [[1.0, 2.0, 2.0], [0.0, 0.0, 0.0]], [0.0, 4.0])
    _one_step(cb, m, opt, state, args, 2.0)
    r = cb.records[0]
    assert r["upd_hook_s"] >= 0.0 and math.isfinite(r["upd_hook_s"])
    assert r["upd_mem_snap_gb"] is None and r["upd_mem_measure_peak_gb"] is None      # CPU: no CUDA counters
    assert not any(k.startswith("_") for k in r)
    assert all(re.match(r"^[a-z0-9_]+$", k) for k in r)


def test_bad_chunk_refused():
    with pytest.raises(ValueError):
        C.UpdateNormMeter(chunk=0)
