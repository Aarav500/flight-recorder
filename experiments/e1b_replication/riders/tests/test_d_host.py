"""frriders.host on a fake trainer (contract 2.6, 2.8, 2.9; 9.2's rider items). In-process, no stub packages."""
import hashlib
import json
import math

import pytest

import dtest_util as U


class EvalProbe:
    def on_step_end(self, args, state, control, **kw):
        return None


class Geom:
    pass


class Handler:
    def __init__(self, cbs):
        self.callbacks = cbs


class FakeTrainer:
    def __init__(self, with_probe=True, adv=None):
        self.callback_handler = Handler([Geom(), EvalProbe()] if with_probe else [Geom()])
        self.state = U.State(0)
        self._adv = adv

    def _generate_and_score_completions(self, inputs):
        import torch
        return {"advantages": torch.tensor(self._adv, dtype=torch.float32)} if self._adv is not None else {}


def _init(host, comps=("logv2", "hq", "pa"), task="count_vowels"):
    host.init(comps, run_id="r_test", stage="smoke_b", arm="judge", task=task, seed=1399)


def test_init_validates_components(frr):
    host = frr[0]
    for bad in (("hq", "logv2"), ("x",), "logv2", ("pa", "pa")):
        with pytest.raises(ValueError):
            _init(host, bad)
    _init(host, ())
    _init(host, ("logv2",))


def test_init_reads_the_bundle_sha_from_the_unpack_block(frr):
    host = frr[0]
    ns = {"_RTAR": b"bundle bytes", "H": host}
    exec("H.init(('logv2',), run_id='r', stage='s', arm='judge', task='is_prime', seed=1)", ns)
    assert host._S["bundle_sha256"] == hashlib.sha256(b"bundle bytes").hexdigest()


def test_wrap_without_logv2_returns_the_inputs(frr):
    host = frr[0]
    _init(host, ("hq",))
    fns = (len, abs, max, min, sorted)
    assert host.wrap_reward_path(*fns, step_fn=lambda: 0) == fns


def test_wrap_times_and_the_guard_never_raises(frr):
    host = frr[0]
    _init(host, ("logv2",))
    step = {"c": 0}
    calls = []

    def reward_fn(prompts=None, completions=None, **kw):
        calls.append(step["c"])
        return [1.0, 0.0]

    out = host.wrap_reward_path(lambda p, c: [0.5], lambda p, c: [0.5], lambda x, t: 1.0, lambda x, t: 1.0,
                                reward_fn, step_fn=lambda: step["c"])
    w = out[4]
    assert w.__name__ == "reward_fn"
    assert w(prompts=["p"], completions=["a", "b"]) == [1.0, 0.0]
    assert host._S["n_errors"] == 0
    assert w(prompts=["p"], completions=["a", "b"]) == [1.0, 0.0]     # row 0 again: untimed, recorded
    assert host._S["n_errors"] == 1 and "timed twice" in host._S["errors"][0]["error"]
    rec = host._S["timer"].records
    assert [r["step"] for r in rec] == [0] and rec[0]["reward_fn_s"] >= 0
    assert calls == [0, 0]


def test_guard_on_reentry_and_e1b_exceptions_propagate(frr):
    host = frr[0]
    _init(host, ("logv2",))
    step = {"c": 0}
    holder = {}

    def reward_fn(prompts=None, completions=None, **kw):
        if kw.get("inner"):
            return [2.0]
        if kw.get("boom"):
            raise ZeroDivisionError("E1b's own error")
        return holder["w"](prompts=prompts, completions=completions, inner=True)

    out = host.wrap_reward_path(len, len, len, len, reward_fn, step_fn=lambda: step["c"])
    holder["w"] = out[4]
    assert holder["w"](prompts=["p"], completions=["a"]) == [2.0]
    assert any("entered again" in e["error"] for e in host._S["errors"])
    step["c"] = 1
    with pytest.raises(ZeroDivisionError):
        holder["w"](prompts=["p"], completions=["a"], boom=True)
    step["c"] = 2
    assert holder["w"](prompts=["p"], completions=["a"]) == [2.0]


def test_attach_order_and_a_failed_rider_setup(frr, tmp_path):
    host, _hq, _pa, d = frr
    _init(host)
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    data = d / "frriders" / "data" / "hq_prompts.json"
    keep = data.read_bytes()
    data.write_bytes(b'{"version": 1, "prompts": []}')
    try:
        tr = FakeTrainer()
        host.attach(tr, evalprobe_cls=EvalProbe, oracle=lambda x, t: 1.0, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    finally:
        data.write_bytes(keep)
    order = host._S["callback_order"]
    assert order == ["Geom", "SafeStepTimer", "EvalProbe", "SafeUpdateStats", "SafePA"]
    assert "hq" in host._S["disabled"]
    assert any(e["rider"] == "hq" and e["event"] == "attach" for e in host._S["errors"])
    assert host._S["tap_installed"] is True


def test_attach_never_raises(frr, tmp_path):
    host = frr[0]
    _init(host)
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    host.attach(FakeTrainer(with_probe=False), evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16,
                job_dir=str(tmp_path))
    assert "timer" in host._S["disabled"]
    _init(host)
    host.attach(None, evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    assert host._S["n_errors"] >= 1


def test_safe_wrapper_records_disables_and_returns_none(frr, tmp_path):
    host = frr[0]
    _init(host, ("hq",))
    tr = FakeTrainer()
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=lambda x, t: 1.0, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    safe = [cb for cb in tr.callback_handler.callbacks if type(cb).__name__ == "SafeHQ"][0]
    assert safe.on_train_begin(None, U.State(0), "control", model=None, processing_class=None) is None
    assert "hq" in host._S["disabled"] and host._S["n_errors"] == 1
    assert safe.on_step_end(None, U.State(10), "control", model=None) is None
    assert host._S["n_errors"] == 1                                      # disabled: nothing more runs
    assert safe.on_log(None, U.State(10), "control", logs={}) is None    # every event exists and returns None


def _log_rows(n):
    return [{"step": t, "hidden": 0.0, "grad_norm": 1.0} for t in range(n)]


def _comps(n):
    return [{"step": t, "reward": [0.1 * k for k in range(8)], "texts": ["x"] * 8} for t in range(n)]


def test_finish_survives_a_merge_clash_and_reports_unmerged(frr, tmp_path):
    host, hq, _pa, _d = frr
    _init(host, ("hq",))
    tr = FakeTrainer()
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=lambda x, t: 1.0, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    rider = host._S["hq"]
    rider.records += [{"step": 0, "hq_strict": 0.5, "hq_n": 32, "hq_sem": 0.1, "hq_gen_s": 1.0, "hq_oracle_s": 2.0},
                      {"step": 400, "hq_strict": 0.25, "hq_n": 32, "hq_sem": 0.1, "hq_gen_s": 1.0,
                       "hq_oracle_s": 2.0}]
    log = _log_rows(3)
    log[0]["hq_strict"] = 0.9                                             # the clash
    out = host.finish(log, _comps(3), tr)
    assert out["merged"]["hq"] is None
    assert out["unmerged"]["hq"][0]["step"] == 0
    assert out["enabled"]["hq"] is False
    assert out["hq_t400"] == {"hq_strict": 0.25, "hq_n": 32, "hq_sem": 0.1, "hq_gen_s": 1.0, "hq_oracle_s": 2.0}
    assert log[0]["hq_strict"] == 0.9 and "hq_n" not in log[0]          # all-or-nothing: the row is untouched
    assert any(e["event"] == "merge" for e in out["errors"])
    json.dumps(out, allow_nan=False)


def test_finish_returns_the_held_out_completions(frr, tmp_path):
    host = frr[0]
    _init(host, ("hq",))
    tr = FakeTrainer()
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=lambda x, t: 1.0, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    rider = host._S["hq"]
    assert rider.task == host._S["run"]["task"] and rider.seed == host._S["run"]["seed"]
    rider.texts += [{"step": 0, "texts": [["a", "b"]], "strict": [[1.0, None]]}]
    log = _log_rows(3)
    out = host.finish(log, _comps(3), tr)
    assert out["hq_texts"] == [{"step": 0, "texts": [["a", "b"]], "strict": [[1.0, None]]}]
    assert all("texts" not in row for row in log)
    json.dumps(out, allow_nan=False)


def test_finish_without_the_held_out_rider_has_no_completions(frr, tmp_path):
    host = frr[0]
    _init(host, ("logv2",))
    assert host.finish(_log_rows(2), _comps(2), FakeTrainer())["hq_texts"] is None


def test_finish_never_raises(frr):
    host = frr[0]
    _init(host)
    out = host.finish(None, None, None)
    assert isinstance(out, dict)
    json.dumps(out, allow_nan=False)


def test_finish_logv2_fields_and_tap(frr, tmp_path):
    host = frr[0]
    _init(host, ("logv2",))
    rewards = [0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.25, 0.0]
    import numpy as np
    r = np.asarray(rewards, dtype=np.float32)
    adv = ((r - r.mean()) / (r.std(ddof=1) + 1e-4)).tolist()
    tr = FakeTrainer(adv=adv)
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    tr._generate_and_score_completions([])                                # the tap captures step 0
    tr.state.log_history = [{"grad_norm": 2.0, "reward_std": float(r.std(ddof=1)), "frac_reward_zero_std": 0.0,
                             "clip_ratio/low_mean": 0.0, "step": 1}]
    log = _log_rows(1)
    comps = [{"step": 0, "reward": rewards, "texts": ["x"] * 8}]
    out = host.finish(log, comps, tr)
    row = log[0]
    assert out["merged"]["grpo"] == 1 and out["merged"]["tap"] == 1
    assert row["trl_grad_norm"] == 2.0 and row["grpo_group_size"] == 8
    assert row["check_reward_std_ok"] is True
    assert abs(row["tap_adv_denom_implied"] - (float(r.std(ddof=1)) + 1e-4)) < 1e-5
    assert row["tap_adv_denom_absdiff"] < 1e-5 and row["tap_n"] == 8
    assert out["tap"] == {"installed": True, "method": "_generate_and_score_completions", "steps": 1}
    assert len(out["tap_advantages"]["0"]) == 8
    assert out["enabled"]["tap"] is True and out["enabled"]["grpo"] is True


def test_tap_fields_ignore_a_member_at_the_group_mean(frr, tmp_path):
    """A reward equal to its group's mean gets an advantage of float32 noise in TRL; the implied denominator must
    still match s_g + eps (a stub run's step 23 had exactly this)."""
    host = frr[0]
    import torch
    _init(host, ("logv2",))
    rewards = [0.61, 0.46, 0.95, 0.91, 0.60, 0.74, 0.94, 0.71]
    r = torch.tensor(rewards, dtype=torch.float32)
    adv = ((r - r.mean()) / (r.std() + 1e-4)).tolist()             # TRL's float32 arithmetic (facts Q1, Q15)
    tr = FakeTrainer(adv=adv)
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    tr._generate_and_score_completions([])
    log = _log_rows(1)
    host.finish(log, [{"step": 0, "reward": rewards, "texts": ["x"] * 8}], tr)
    assert log[0]["tap_adv_denom_absdiff"] < 1e-5
    assert log[0]["tap_adv_denom_implied"] == pytest.approx(log[0]["grpo_adv_denom"], abs=1e-5)


def test_tap_capture_error_restores_trl_method(frr, tmp_path):
    host = frr[0]
    _init(host, ("logv2",))
    tr = FakeTrainer(adv=None)                                            # returns no "advantages"
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    assert "_generate_and_score_completions" in vars(tr)
    assert tr._generate_and_score_completions([]) == {}
    assert "tap" in host._S["disabled"]
    assert "_generate_and_score_completions" not in vars(tr)


def test_clean_values(frr):
    host = frr[0]
    import numpy as np
    got = host._clean({"a": float("nan"), "b": np.float32(1.5), "c": [np.int64(3), True], "d": (1, None)})
    assert got == {"a": None, "b": 1.5, "c": [3, True], "d": [1, None]}
    assert not math.isnan(got["b"])


# ------------------------------------------------------------------------------------------ fix round 2026-12-19
# The tap fields follow Lane T's least-squares fit at its default tol, and the update meter measures device memory
# (riders/NOTES_D.md, fix round 2026-12-19).
def _trl_adv(rewards):
    """TRL 1.14.2's group advantage in torch float32 (facts Q1, Q15): (r - mean) / (std + 1e-4), std with ddof 1."""
    import torch
    r = torch.tensor(rewards, dtype=torch.float32)
    return ((r - r.mean()) / (r.std() + 1e-4)).tolist()


def _tap_row(host, rewards, tmp_path):
    _init(host, ("logv2",))
    tr = FakeTrainer(adv=_trl_adv(rewards))
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    tr._generate_and_score_completions([])
    log = _log_rows(1)
    out = host.finish(log, [{"step": 0, "reward": rewards, "texts": ["x"] * 8}], tr)
    return log[0], out


def test_tap_fields_on_lane_t_regression_input(frr, tmp_path):
    """Lane T's float32 case (review R3-4): the 7th reward is its group's exact mean, so TRL gives it an advantage
    of rounding noise. The fit at the default tol still gives s_g + eps."""
    rewards = [0.12446033, 0.73359048, 0.18782474, 0.39249179, 0.23189987, 0.84122801, 0.39007455, 0.21902663]
    row, out = _tap_row(frr[0], rewards, tmp_path)
    assert out["merged"]["tap"] == 1 and row["tap_n"] == 8 and out["n_errors"] == 0
    assert row["tap_adv_denom_absdiff"] < 1e-6
    assert row["tap_adv_denom_implied"] == pytest.approx(0.26394, abs=1e-5)


def test_tap_fields_keep_an_untied_group_saturated_near_one(frr, tmp_path):
    """float16 rewards saturated near 1: every member lies within 1e-3 of the mean, but the group isn't tied. The old
    host tol (1e-3) gave None here. The default tol gives the denominator TRL used."""
    import numpy as np
    import frriders.grpo_stats as GS
    rewards = [float(np.float16(x)) for x in (1.0, 0.9995, 1.0, 0.9995, 0.999, 1.0, 0.9995, 1.0)]
    r32 = [float(np.float32(x)) for x in rewards]
    assert len(set(r32)) > 1 and max(abs(x - sum(r32) / 8) for x in r32) < 1e-3
    assert GS.implied_denominator(r32, _trl_adv(rewards), group_size=8, tol=1e-3) == [None]    # the old tol
    row, out = _tap_row(frr[0], rewards, tmp_path)
    assert out["merged"]["tap"] == 1 and isinstance(row["tap_adv_denom_implied"], float)
    assert row["tap_adv_denom_absdiff"] < 1e-8
    assert row["tap_adv_denom_implied"] == pytest.approx(row["grpo_adv_denom"], rel=1e-5)


def test_host_calls_the_fit_at_its_default_tol():
    import ast
    src = (U.RIDERS / "host.py").read_text(encoding="ascii")
    calls = [n for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "implied_denominator"]
    assert len(calls) == 1 and [k.arg for k in calls[0].keywords] == ["group_size"]
    assert "TAP_TOL" not in src


def test_the_meter_runs_in_cpu_mode_with_memory_tracked(frr, tmp_path):
    host = frr[0]
    assert host.UPD_KWARGS == {"mode": "cpu", "track_memory": True}
    _init(host, ("logv2",))
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    host.attach(FakeTrainer(), evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    meter = host._S["upd"].meter
    assert meter.mode == "cpu" and meter.track_memory is True


# What track_memory adds to the meter's path: these four torch.cuda calls and nothing else (callback_draft.py's
# UpdateNormMeter). The neutrality argument in riders/NOTES_D.md rests on that set; if fr_logging_v2 changes it, the
# argument has to be made again.
MEM_CALLS = {"memory_allocated", "max_memory_allocated", "reset_peak_memory_stats", "synchronize"}


def _torch_cuda_attrs(node):
    import ast
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)
            and n.value.attr == "cuda" and isinstance(n.value.value, ast.Name) and n.value.value.id == "torch"}


def test_track_memory_adds_only_the_allocator_counter_calls(frr):
    import ast
    src = (frr[3] / "frriders" / "callback_draft.py").read_text(encoding="ascii")
    assert src == (U.REPO / "experiments" / "fr_logging_v2" / "callback_draft.py").read_bytes() \
        .replace(b"\r\n", b"\n").decode("ascii")
    tree = ast.parse(src)
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    assert _torch_cuda_attrs(defs["UpdateNormMeter"]) == MEM_CALLS | {"is_available"}
    # is_available there is mode "cpu"'s pinned snapshot copy (pin_memory=...), with or without track_memory
    avail = [k for k in ast.walk(defs["UpdateNormMeter"]) if isinstance(k, ast.keyword)
             and "is_available" in _torch_cuda_attrs(k.value)]
    assert [k.arg for k in avail] == ["pin_memory"] and ast.unparse(avail[0].value).count("is_available") == 1
    assert _torch_cuda_attrs(defs["_cuda_dev"]) == {"is_available"}
    assert not _torch_cuda_attrs(defs["_sumsq_diff"]) and not _torch_cuda_attrs(defs["UpdateStatsCallback"])
    # _cuda_dev is called only under self.track_memory
    uses = [n for n in ast.walk(defs["UpdateNormMeter"]) if isinstance(n, ast.IfExp)
            and isinstance(n.body, ast.Call) and getattr(n.body.func, "id", None) == "_cuda_dev"]
    assert len(uses) == 2 and all(ast.unparse(n.test) == "self.track_memory" for n in uses)
    assert src.count("_cuda_dev(") == 3                      # the def and those two calls


def test_the_four_counter_calls_are_stat_operations_in_the_locked_torch():
    """torch 2.11.0's Python layer of the four calls (the lock pins 2.11.0+cu128; the Python files are the same in
    every build of a version). Each reaches only an allocator-statistics entry point or the device sync."""
    import ast
    import inspect
    import re
    import textwrap
    import torch
    lock = (U.REPO / "experiments" / "e1b_uv.lock").read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.search(r'name = "torch"\nversion = "([0-9.]+)\+cu128"', lock)
    assert m, "the lock no longer pins a cu128 torch"
    if torch.__version__.split("+")[0] != m.group(1):
        pytest.skip("local torch %s isn't the locked %s, so its source isn't the one the argument read"
                    % (torch.__version__, m.group(1)))

    def calls(fn):
        f = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        body = f.body[1:] if isinstance(f.body[0], ast.Expr) and isinstance(f.body[0].value, ast.Constant) else f.body
        out = set()
        for st in body:
            for n in ast.walk(st):
                if isinstance(n, ast.Call):
                    g, parts = n.func, []
                    while isinstance(g, ast.Attribute):
                        parts.append(g.attr)
                        g = g.value
                    parts.append(g.id if isinstance(g, ast.Name) else "<call>")
                    out.add(".".join(reversed(parts)))
        return out

    import torch.cuda.memory as TM
    assert calls(torch.cuda.memory_allocated) == calls(torch.cuda.max_memory_allocated) == {"memory_stats",
                                                                                           "<call>.get"}
    assert calls(TM.memory_stats) == {"memory_stats_as_nested_dict", "_recurse_add_to_result", "isinstance", "len",
                                      "obj.items", "result.append", "result.sort", "collections.OrderedDict"}
    assert calls(TM.memory_stats_as_nested_dict) == {"is_initialized", "_get_device_index",
                                                     "torch._C._cuda_memoryStats"}
    assert calls(torch.cuda.reset_peak_memory_stats) == {"_get_device_index", "torch._C._cuda_resetPeakMemoryStats"}
    assert calls(torch.cuda.synchronize) == {"_lazy_init", "torch.cuda.device", "torch._C._cuda_synchronize"}


def _meter_run(host, monkeypatch, track, tmp_path):
    """Three real AdamW updates of a tiny model through the host's SafeUpdateStats on a faked CUDA device:
    callback_draft's device lookup and torch.cuda's four counter calls are fakes that log each call, so the meter
    takes its CUDA path exactly when track is True. -> (records, the state after, the calls, n_errors, the device)."""
    import types
    import torch
    import frriders.callback_draft as CD
    calls = []
    dev = torch.device("cuda", 0)
    alloc, extra = 2_000_000_000, 40_000_000           # fake bytes: 2 GB held, 0.04 GB more at the measure peak

    def log(name, value=None):
        def f(device=None):
            calls.append((name, device))
            return value
        return f

    monkeypatch.setattr(CD, "_cuda_dev", lambda model: dev)
    monkeypatch.setattr(torch.cuda, "synchronize", log("synchronize"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", log("reset_peak_memory_stats"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", log("memory_allocated", alloc))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", log("max_memory_allocated", alloc + extra))
    monkeypatch.setattr(host, "UPD_KWARGS", {"mode": "cpu", "track_memory": track})
    _init(host, ("logv2",))
    host.wrap_reward_path(len, len, len, len, len, step_fn=lambda: 0)
    tr = FakeTrainer()
    host.attach(tr, evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=str(tmp_path))
    safe = [cb for cb in tr.callback_handler.callbacks if type(cb).__name__ == "SafeUpdateStats"]
    assert len(safe) == 1 and host._S["upd"].meter.track_memory is track
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.Tanh(), torch.nn.Linear(6, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    args = types.SimpleNamespace(max_grad_norm=1.0)
    for t in range(3):
        st = U.State(t)
        model(torch.randn(5, 4)).pow(2).sum().backward()      # global RNG draws: a meter that drew would shift them
        safe[0].on_pre_optimizer_step(args, st, None, model=model, optimizer=opt)
        opt.step()
        safe[0].on_optimizer_step(args, st, None, model=model)
        opt.zero_grad()
    after = {"params": [p.detach().clone() for p in model.parameters()],
             "adam": [{k: v.clone() for k, v in s.items() if torch.is_tensor(v)} for s in opt.state.values()],
             "rng": torch.get_rng_state().clone(), "next": torch.randn(3)}
    return [dict(r) for r in host._S["upd"].records], after, calls, host._S["n_errors"], dev


def test_track_memory_changes_no_state_and_reads_only_the_counters(frr, monkeypatch, tmp_path):
    """The meter with and without track_memory, on the same seeded updates: parameters, Adam's state, the global RNG
    and every upd_* field but the two memory fields and the hook time are bit for bit the same. With it on, the only
    CUDA calls are the four counter calls, each given the training device."""
    import torch
    host = frr[0]
    off, s_off, c_off, e_off, _ = _meter_run(host, monkeypatch, False, tmp_path / "off")
    on, s_on, c_on, e_on, dev = _meter_run(host, monkeypatch, True, tmp_path / "on")
    assert e_off == e_on == 0 and len(off) == len(on) == 3
    assert all(torch.equal(a, b) for a, b in zip(s_off["params"], s_on["params"]))
    assert len(s_off["adam"]) == len(s_on["adam"]) > 0
    for a, b in zip(s_off["adam"], s_on["adam"]):
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert torch.equal(s_off["rng"], s_on["rng"]) and torch.equal(s_off["next"], s_on["next"])
    skip = {"upd_mem_snap_gb", "upd_mem_measure_peak_gb", "upd_hook_s"}
    for a, b in zip(off, on):
        assert {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}
        assert a["upd_norm"] > 0
    assert c_off == [] and all(r["upd_mem_snap_gb"] is None and r["upd_mem_measure_peak_gb"] is None for r in off)
    assert {n for n, _ in c_on} == MEM_CALLS and all(d == dev for _, d in c_on)
    assert [n for n, _ in c_on].count("reset_peak_memory_stats") == 3            # once per measure()
    assert all(r["upd_mem_snap_gb"] == 0.0 and r["upd_mem_measure_peak_gb"] == pytest.approx(0.04) for r in on)
