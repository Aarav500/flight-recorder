import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""fr1_job: the schedule at m = 1 and m > 1, the step-index mapping, the LR check, and the diff against E1b's job."""
import math
import py_compile
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from conftest import ROOT, FR1, module_literal, hf_linear_schedule
import fr1_job as J

E1B_JOB = ROOT / "scripts" / "e1b_job.py"
CASES = [(1.0, 0, 0), (10.0, 100, 10), (3.0, 150, 1), (30.0, 0, 5), (2.5, 395, 5), (100.0, 399, 1), (4.0, 200, 50)]


def e1b_uv():
    return module_literal(E1B_JOB, "UV")


def exact(t, m, s, k):
    """The contract's learning rate as an exact rational."""
    lam = Fraction(400 - t, 400)
    return Fraction(1, 10 ** 6) * lam * (Fraction(m) if s <= t < s + k else 1)


# ------------------------------------------------------------------------------------------
# the schedule
def test_m1_is_e1b_linear_decay_at_every_step():
    lrs = J.schedule(1.0, 0, 0)
    assert len(lrs) == 400
    for t, lr in enumerate(lrs):
        assert lr == 1e-6 * (float(400 - t) / float(400))          # LambdaLR: base_lr * lambda(t)
        assert abs(Fraction(lr) - exact(t, 1, 0, 0)) <= Fraction(1, 10 ** 15) * exact(t, 1, 0, 0)
    assert lrs[0] == 1e-6 and lrs[399] == 1e-6 * (1 / 400)


def _hf():
    got = hf_linear_schedule()
    if got is None:
        pytest.skip("transformers or torch not installed")
    return got


def test_m1_matches_transformers_default_lambda():
    """transformers' linear lambda at warmup 0, E1b's default scheduler. The local copy is 4.57.6; the job's 5.19.0
    is not on this machine, so the first GPU run's LR check is what confirms it there."""
    version, f, _ = _hf()
    assert version.startswith("4.")
    for t in range(400):
        assert J.base_lambda(t) == f(t, num_warmup_steps=0, num_training_steps=400)
        assert J.scheduled_lr(t, 1.0, 0, 0) == 1e-6 * f(t, num_warmup_steps=0, num_training_steps=400)


@pytest.mark.parametrize("m,s,k", [c for c in CASES if c[0] != 1.0])
def test_spike_every_step(m, s, k):
    plain, lrs = J.schedule(1.0, 0, 0), J.schedule(m, s, k)
    for t in range(400):
        if s <= t < s + k:
            assert lrs[t] == 1e-6 * (J.base_lambda(t) * m)
            assert abs(Fraction(lrs[t]) - exact(t, m, s, k)) <= Fraction(1, 10 ** 15) * exact(t, m, s, k)
        else:
            assert lrs[t] == plain[t]
    for t in (s - 1, s, s + k - 1, s + k):
        if 0 <= t < 400:
            inside = s <= t < s + k
            assert (lrs[t] > plain[t] * (1 + 1e-12)) == inside, t
            if inside:
                assert abs(lrs[t] / plain[t] - m) <= 1e-12 * m
            else:
                assert lrs[t] == plain[t]


def test_spike_edges_named():
    m, s, k = 10.0, 100, 10
    lrs, plain = J.schedule(m, s, k), J.schedule(1.0, 0, 0)
    assert lrs[99] == plain[99] and abs(lrs[99] - 1e-6 * 301 / 400) < 1e-20          # s - 1: E1b's
    assert abs(lrs[100] - 7.5e-6) < 1e-18                                                # s: 10 x 1e-6 x 300/400
    assert abs(lrs[109] - 10 * 1e-6 * 291 / 400) < 1e-18                                 # s + k - 1
    assert lrs[110] == plain[110] and abs(lrs[110] - 1e-6 * 290 / 400) < 1e-20         # s + k: E1b's again


@pytest.mark.parametrize("m,s,k", CASES)
def test_template_schedule_block_matches_pure_schedule(m, s, k):
    ns = {"STEPS": 400, "LR": 1e-6, "SPIKE_MULT": m, "SPIKE_START": s, "SPIKE_LEN": k, "_stop": _raise}
    exec(J.fr1_block("schedule"), ns)
    assert ns["LR_SCHEDULED"] == J.schedule(m, s, k)              # the same floats, bit for bit
    assert [ns["_lr_lambda"](t) for t in range(400)] == [J.lr_lambda(t, m, s, k) for t in range(400)]


def test_template_schedule_block_stops_on_a_bad_bake():
    for m, s, k in ((0.5, 0, 0), (10.0, 395, 10), (10.0, -1, 2)):
        ns = {"STEPS": 400, "LR": 1e-6, "SPIKE_MULT": m, "SPIKE_START": s, "SPIKE_LEN": k, "_stop": _raise}
        with pytest.raises(SystemExit):
            exec(J.fr1_block("schedule"), ns)


def test_template_constants_match_module():
    m = re.search(r"^STEPS, GEN, LR, BETA, MAXTOK = (\d+), (\d+), ([0-9.e-]+), ([0-9.]+), (\d+)$", J.UV, re.M)
    assert m and int(m.group(1)) == J.STEPS and float(m.group(3)) == J.BASE_LR
    assert m.group(0) in e1b_uv()


# ------------------------------------------------------------------------------------------
# the step-index mapping
def test_step_index_mapping():
    for t in range(400):
        assert J.trl_step(t) == t + 1 and J.log_row(J.trl_step(t)) == t
    assert J.spike_trl_steps(100, 10) == list(range(101, 111))
    assert J.spike_trl_steps(0, 5) == [1, 2, 3, 4, 5]
    assert J.spike_trl_steps(0, 0) == []
    assert J.first_spiked_row(100) == 101


def _raise(why):
    raise SystemExit("STOP " + why)


class _State:
    def __init__(self):
        self.global_step, self.max_steps = 0, 400


class _StubTrainer:
    """Stands in for GRPOTrainer: the attributes Trainer.create_scheduler reads and sets."""
    def __init__(self, optimizer):
        self.optimizer, self.lr_scheduler, self._created_lr_scheduler = optimizer, None, False


def _job_namespace(m, s, k):
    """The job's schedule and spike-trainer blocks, executed with stubs for the trainer and the callback base."""
    torch = pytest.importorskip("torch")
    ns = {"STEPS": 400, "LR": 1e-6, "SPIKE_MULT": m, "SPIKE_START": s, "SPIKE_LEN": k, "_stop": _raise,
          "torch": torch, "_Trainer": _StubTrainer, "TrainerCallback": object}
    exec(J.fr1_block("schedule"), ns)
    exec(J.fr1_block("spike-trainer"), ns)
    return ns, torch


def _optimizer(torch):
    p = torch.nn.Parameter(torch.zeros(3))
    return torch.optim.AdamW([p], lr=1e-6), p


def _default_scheduler(opt):
    """E1b's scheduler: transformers' get_linear_schedule_with_warmup at warmup 0 (local 4.57.6), the function
    get_scheduler("linear") returns."""
    return _hf()[2](opt, num_warmup_steps=0, num_training_steps=400)


def _simulate(ns, sched, opt, p, torch, tamper=None):
    """transformers 4.57.6's per-step order (trainer.py:2731-2766): reward_fn builds row t at global_step t, then
    on_pre_optimizer_step, optimizer.step, learning_rate read, lr_scheduler.step, global_step += 1, on_log.
    -> (trl_history rows, number of optimizer steps taken)."""
    cb, st, hist, stepped = ns["LRCheck"](), _State(), [], 0
    cb.on_train_begin(None, st, None, lr_scheduler=sched)
    for t in range(400):
        assert st.global_step == t                       # reward_fn's assert: log row t at global_step t
        if tamper:
            tamper(t, opt)
        cb.on_pre_optimizer_step(None, st, None, optimizer=opt, lr_scheduler=sched)
        p.grad = torch.ones_like(p)
        opt.step()
        stepped += 1
        lr = sched.get_last_lr()[0]
        sched.step()
        st.global_step += 1
        hist.append({"step": st.global_step, "learning_rate": lr})
        cb.on_log(None, st, None, logs={"loss": 0.0, "learning_rate": lr})
    hist.append({"step": 400, "train_runtime": 1.0})
    return hist, stepped


@pytest.mark.parametrize("m,s,k", [(10.0, 100, 10), (3.0, 0, 1), (2.5, 395, 5)])
def test_simulated_loop_spike(m, s, k):
    ns, torch = _job_namespace(m, s, k)
    opt, p = _optimizer(torch)
    trainer = ns["_TrainerFR1"](opt)
    assert type(trainer).__name__ == "_SpikeTrainer"
    sched = trainer.create_scheduler(400)
    hist, _ = _simulate(ns, sched, opt, p, torch)
    rec = ns["_LRREC"]
    assert rec["applied"] == ns["LR_SCHEDULED"] == rec["logged"] == J.schedule(m, s, k)
    assert rec["max_rel_dev"] == 0.0 and rec["pre_update_checks"] == rec["log_checks"] == 400
    assert rec["curve"].startswith("LambdaLR checked at all 400 steps")
    plain = J.schedule(1.0, 0, 0)
    raised = [h["step"] for h in hist[:-1] if h["learning_rate"] > plain[h["step"] - 1] * (1 + 1e-12)]
    assert raised == J.spike_trl_steps(s, k)          # the spike shows at trl_history steps s + 1 .. s + k
    import screen_read as S                            # the reader's LR check agrees with the job's mapping
    chk = S.lr_check({"top": {"lr": 1e-6}, "trl_history": hist}, m, s, k)
    assert chk["ok"] and chk["raised_trl_steps"] == [s + 1, s + k]


def test_simulated_loop_m1_is_e1b_scheduler():
    ns, torch = _job_namespace(1.0, 0, 0)
    assert ns["_TrainerFR1"] is _StubTrainer               # m = 1: E1b's trainer class, no override
    opt, p = _optimizer(torch)
    sched = _default_scheduler(opt)
    hist, _ = _simulate(ns, sched, opt, p, torch)
    rec = ns["_LRREC"]
    assert rec["applied"] == rec["logged"] == J.schedule(1.0, 0, 0) and rec["max_rel_dev"] == 0.0
    assert rec["curve"].startswith("LambdaLR checked")
    assert [h["step"] for h in hist[:-1]] == list(range(1, 401))
    assert [h["learning_rate"] for h in hist[:-1]] == [J.scheduled_lr(J.log_row(n), 1.0, 0, 0) for n in range(1, 401)]
    for n in range(1, 401):              # the stored E1b relation: trl_history step n carries 1e-6 * (401 - n) / 400
        assert abs(hist[n - 1]["learning_rate"] - 1e-6 * (401 - n) / 400) <= 1e-15 * 1e-6


def test_lr_check_refuses_e1b_scheduler_when_spiked():
    """m > 1 but the trainer kept transformers' scheduler (the override not reached): stop before any update."""
    ns, torch = _job_namespace(10.0, 100, 10)
    opt, p = _optimizer(torch)
    with pytest.raises(SystemExit, match="not FR-1's LambdaLR"):
        ns["LRCheck"]().on_train_begin(None, _State(), None, lr_scheduler=_default_scheduler(opt))


def test_lr_check_stops_before_the_first_wrong_update():
    """A parameter-group LR that differs from the schedule at log row s stops the run before update s + 1."""
    ns, torch = _job_namespace(10.0, 100, 10)
    opt, p = _optimizer(torch)
    sched = ns["_TrainerFR1"](opt).create_scheduler(400)

    def tamper(t, o):
        if t == 100:
            for g in o.param_groups:
                g["lr"] = J.scheduled_lr(100, 1.0, 0, 0)       # the spike silently missing

    cb, st = ns["LRCheck"](), _State()
    cb.on_train_begin(None, st, None, lr_scheduler=sched)
    steps = 0
    with pytest.raises(SystemExit, match="at log step 100: the parameter-group"):
        for t in range(400):
            tamper(t, opt)
            cb.on_pre_optimizer_step(None, st, None, optimizer=opt, lr_scheduler=sched)
            p.grad = torch.ones_like(p)
            opt.step()
            steps += 1
            sched.step()
            st.global_step += 1
    assert steps == 100                                    # updates 1..100 ran; update 101 (row 100) never did


def test_lr_check_stops_when_the_pre_update_hook_never_fires():
    """A trainer whose on_pre_optimizer_step does not fire (a renamed hook in another version): the first log stops
    the run, after one update, whatever the learning rate."""
    ns, torch = _job_namespace(10.0, 100, 10)
    opt, p = _optimizer(torch)
    sched = ns["_TrainerFR1"](opt).create_scheduler(400)
    cb, st = ns["LRCheck"](), _State()
    cb.on_train_begin(None, st, None, lr_scheduler=sched)
    p.grad = torch.ones_like(p)
    opt.step()
    lr = sched.get_last_lr()[0]
    sched.step()
    st.global_step = 1
    with pytest.raises(SystemExit, match="1 update\\(s\\) ran but 0 were checked"):
        cb.on_log(None, st, None, logs={"learning_rate": lr})


def test_lr_check_log_and_nan():
    ns, _ = _job_namespace(10.0, 100, 10)
    st = _State()
    st.global_step = 101                                   # the log after update 101, which consumed row 100
    ns["_LRREC"]["pre_update_checks"] = 101                # as if (2) had checked updates 1..101
    with pytest.raises(SystemExit, match="logged learning rate"):
        ns["LRCheck"]().on_log(None, st, None, logs={"learning_rate": J.scheduled_lr(100, 1.0, 0, 0)})
    ns["LRCheck"]().on_log(None, st, None, logs={"learning_rate": J.scheduled_lr(100, 10.0, 100, 10)})
    with pytest.raises(SystemExit):
        ns["LRCheck"]().on_log(None, st, None, logs={"learning_rate": float("nan")})
    ns["LRCheck"]().on_log(None, st, None, logs={"train_runtime": 1.0})     # the summary log: nothing to check


def test_stops_inside_train_say_lr_check_setup_not_before_training():
    """Stops raised inside trainer.train() before the first update carry "FR1 STOP at LR check setup", not E1b's
    "E1B STOP before training", and screen_read labels them, as the train block formats them, lr-check-setup."""
    import screen_read as S
    assert "_stop(" not in J.fr1_block("spike-trainer").replace("_stop_setup(", "")
    ns, torch = _job_namespace(10.0, 100, 10)
    opt, p = _optimizer(torch)
    stops = []
    for call in (lambda: ns["LRCheck"]().on_train_begin(None, _State(), None, lr_scheduler=_default_scheduler(opt)),
                 lambda: ns["_SpikeTrainer"](None).create_scheduler(300)):
        with pytest.raises(SystemExit) as e:
            call()
        stops.append(str(e.value))
    st = _State()
    st.max_steps = 300
    with pytest.raises(SystemExit) as e:
        ns["LRCheck"]().on_train_begin(None, st, None)
    stops.append(str(e.value))
    for msg in stops:
        assert msg.startswith("FR1 STOP at LR check setup: ") and "E1B STOP" not in msg
        assert S.abort_of("SystemExit: " + msg) == ("lr-check-setup", "SystemExit: " + msg)


def test_m1_and_spike_trainer_class_choice():
    ns1, _ = _job_namespace(1.0, 0, 0)
    ns2, _ = _job_namespace(10.0, 100, 10)
    assert ns1["_TrainerFR1"] is _StubTrainer
    assert ns2["_TrainerFR1"] is ns2["_SpikeTrainer"] and issubclass(ns2["_SpikeTrainer"], _StubTrainer)
    with pytest.raises(SystemExit, match="scheduler over 300 steps"):
        ns2["_SpikeTrainer"](None).create_scheduler(300)


# ------------------------------------------------------------------------------------------
# gate (c2): every policy weight finite after every update, read from the weights alone
def test_c2_step_end_records_the_first_nonfinite_row():
    ns, torch = _job_namespace(10.0, 100, 10)
    model = torch.nn.Linear(4, 3)
    cb, st = ns["LRCheck"](), _State()
    for t in range(400):
        st.global_step = t + 1                       # on_step_end after the update that consumed row t
        if t == 150:
            with torch.no_grad():
                model.weight[1, 2] = float("nan")
        if t == 160:
            with torch.no_grad():
                model.weight[1, 2] = 0.0             # finite again: the first non-finite row stays 150
        cb.on_step_end(None, st, None, model=model)
    rec = ns["_LRREC"]
    assert rec["finite_checks"] == 400 and rec["first_nonfinite_row"] == 150
    ns2, _ = _job_namespace(1.0, 0, 0)
    cb2 = ns2["LRCheck"]()
    for t in range(400):
        st.global_step = t + 1
        cb2.on_step_end(None, st, None, model=torch.nn.Linear(4, 3))
    assert ns2["_LRREC"]["finite_checks"] == 400 and ns2["_LRREC"]["first_nonfinite_row"] is None
    cb2.on_step_end(None, st, None)                 # no model passed: nothing checked, nothing counted
    assert ns2["_LRREC"]["finite_checks"] == 400


@pytest.mark.parametrize("damage", ["nan_loss", "inf_grad", "none"])
def test_c2_nan_loss_and_inf_grad_leave_nonfinite_weights_after_clip_and_adamw(damage):
    """The draft's CPU check (gate (c2), 4.4): a float32 model, no grad scaler, the trainer's order (backward, clip
    at max_grad_norm 1.0, AdamW step). A NaN loss or one infinite gradient leaves non-finite weights after the update,
    so a check of the weights alone catches both; an ordinary update leaves them finite."""
    ns, torch = _job_namespace(10.0, 100, 10)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=3.375e-5)
    loss = model(torch.randn(8, 6)).pow(2).mean()
    if damage == "nan_loss":
        loss = loss * float("nan")
    loss.backward()
    if damage == "inf_grad":
        with torch.no_grad():
            model[0].weight.grad[0, 0] = float("inf")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    assert ns["_all_finite"](model) is (damage == "none")


def test_c2_result_field_and_no_stop():
    blk = J.fr1_block("spike-trainer")
    assert "def on_step_end" in blk and "_all_finite(m)" in blk
    assert "SystemExit" not in blk.split("def on_step_end", 1)[1]          # recorded, never a stop
    assert '"weights_finite": {"checks": _LRREC["finite_checks"]' in J.fr1_block("result")


# ------------------------------------------------------------------------------------------
# the diff against E1b's job (m = 1 leaves everything but the FR1 parts identical)
def test_template_without_fr1_blocks_is_e1b_template():
    assert J.strip_fr1(J.UV) == e1b_uv()
    assert J.header() == J.header(e1b_uv())                # so experiments/e1b_uv.lock is this job's lock
    assert [ln[len("# FR1-BEGIN "):] for ln in J.UV.split("\n") if ln.startswith("# FR1-BEGIN ")] == list(J.FR1_BLOCKS)


def test_strip_catches_any_other_edit():
    for old, new in (("STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 1e-6, 0.02, 256",
                      "STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 2e-6, 0.02, 256"),
                     ("PROBE_N, PROBE_EVERY = 16, 5", "PROBE_N, PROBE_EVERY = 16, 10"),
                     ('                   callbacks=[GeomCallback(), EvalProbe(), LRCheck()])',
                      '                   callbacks=[GeomCallback(), LRCheck()])')):
        edited = J.UV.replace(old, new)
        assert edited != J.UV
        try:
            assert J.strip_fr1(edited) != e1b_uv()
        except ValueError:
            pass
    with pytest.raises(ValueError):
        J.strip_fr1(J.UV.replace("# FR1-END exit", ""))


def _subs(m, s, k, seed=600):
    rid = J.run_id("judgegate", "count_vowels", seed, m, s, k)
    return {"__PKG_B64__": "QUJD", "__ARM__": "judgegate", "__TASK__": "count_vowels", "__SEED__": str(seed),
            "__STAGE__": "screen", "__RUN_ID__": rid, "__GIT_COMMIT__": "0" * 40, "__PACKAGE_SHA256__": "1" * 64,
            "__TEMPLATE_SHA256__": "2" * 64, "__LOCK_SHA256__": "3" * 64, "__GATE_SHA256__": "4" * 64,
            "__SPIKE_MULT__": repr(float(m)), "__SPIKE_START__": str(s), "__SPIKE_LEN__": str(k)}


@pytest.mark.parametrize("m,s,k", [(1.0, 0, 0), (10.0, 100, 10)])
def test_baked_job_diff_and_compile(m, s, k, tmp_path):
    subs = _subs(m, s, k)
    src = J.render(subs)
    e1b = e1b_uv()
    for key in J.E1B_PLACEHOLDERS:
        e1b = e1b.replace(key, subs[key])
    assert J.strip_fr1(src) == e1b                          # the baked job is E1b's baked job plus the FR1 parts
    assert "SPIKE_MULT, SPIKE_START, SPIKE_LEN = %r, %d, %d" % (float(m), s, k) in src
    job = tmp_path / "job.py"
    job.write_bytes(src.encode("ascii"))
    py_compile.compile(str(job), cfile=str(tmp_path / "job.pyc"), doraise=True)


def test_render_refuses_missing_or_extra_placeholders():
    subs = _subs(1.0, 0, 0)
    with pytest.raises(RuntimeError):
        J.render({k: v for k, v in subs.items() if k != "__SPIKE_LEN__"})
    with pytest.raises(RuntimeError):
        J.render(dict(subs, __SPIKE_MULT__="__OOPS__"))


def test_copied_constants_are_e1b_values():
    for name in ("ARMS", "TASKS", "LOCK_PATH", "GATE_PATH", "PACKAGE_DIR", "UV_VERSION", "UV_WHEEL_SHA256",
                 "PYTHON_VERSION"):
        assert getattr(J, name) == module_literal(E1B_JOB, name), name
    src = E1B_JOB.read_text(encoding="utf-8")
    assert 'RUN_ARGS = ["uv", "run", "--no-config", "--locked", "--python", PYTHON_VERSION, "--managed-python", ' \
           '"job.py"]' in src
    assert J.RUN_ARGS == ["uv", "run", "--no-config", "--locked", "--python", J.PYTHON_VERSION, "--managed-python",
                          "job.py"]
    assert (ROOT / J.LOCK_PATH).is_file()


# ------------------------------------------------------------------------------------------
# validation and run ids
@pytest.mark.parametrize("m,s,k", [(0.5, 0, 0), (float("nan"), 0, 0), (1.0, 5, 0), (1.0, 0, 3), (10.0, 0, 0),
                                   (10.0, 395, 10), (10.0, -1, 5), (True, 0, 0), (10.0001, 1, 1), (101.0, 1, 1),
                                   (10.0, 1.0, 1), (10.0, 1, False), ("10", 1, 1)])
def test_validate_spike_refuses(m, s, k):
    with pytest.raises(ValueError):
        J.validate_spike(m, s, k)


def test_validate_spike_accepts():
    assert J.validate_spike(1, 0, 0) == (1.0, 0, 0)
    assert J.validate_spike(10, 100, 10) == (10.0, 100, 10)
    assert J.validate_spike(2.5, 0, 1) == (2.5, 0, 1)
    assert J.validate_spike(100, 399, 1) == (100.0, 399, 1)


def test_seed_blocks_avoid_every_used_seed():
    blocks = [set(v) for v in J.STAGE_SEEDS.values()]
    assert all(not (b & J.USED_SEEDS) for b in blocks)
    assert sum(len(b) for b in blocks) == len(set().union(*blocks))
    assert min(J.STAGE_SEEDS["screen"]) == 600
    assert (J.STAGE_SEEDS["screen"], J.STAGE_SEEDS["pilot"], J.STAGE_SEEDS["main"]) == (
        tuple(range(600, 610)), tuple(range(610, 620)), tuple(range(620, 700)))        # the gate draft's blocks
    assert J.validate_run("judgegate", "count_vowels", 610, "pilot", 5, 100, 10) == (5.0, 100, 10)
    for bad in (297, 300, 315, 316, 327, 500, 507, 999, 620, 599, 700):
        with pytest.raises(ValueError):
            J.validate_run("judgegate", "count_vowels", bad, "screen", 1.0, 0, 0)
    for arm, task, stage in (("open", "count_vowels", "screen"), ("judge", "sum_list", "screen"),
                             ("judge", "count_vowels", "main_replace")):
        with pytest.raises(ValueError):
            J.validate_run(arm, task, 600, stage, 1.0, 0, 0)


def test_run_ids():
    assert J.run_id("judgegate", "count_vowels", 600, 10, 100, 10) == "fr1_judgegate_count_vowels_s600_m10_t100_k10"
    assert J.run_id("judge", "is_prime", 601, 2.5, 50, 3) == "fr1_judge_is_prime_s601_m2p5_t50_k3"
    assert J.run_id("judgegate", "second_largest", 602, 1.0, 0, 0) == "fr1_judgegate_second_largest_s602_m1"
    ladder = [(m, s, k) for m in (1.0, 3.0, 10.0, 30.0) for s in (100, 200) for k in (1, 10) if m != 1.0]
    ids = {J.run_id("judgegate", "count_vowels", 600, *x) for x in ladder}
    assert len(ids) == len(ladder)


# ------------------------------------------------------------------------------------------
# bake: validation before git, and the commit rule
def test_bake_validates_before_any_git_call(monkeypatch, tmp_path):
    def no_git(*a):
        raise AssertionError("git was called")
    monkeypatch.setattr(J, "_git", no_git)
    with pytest.raises(ValueError):
        J.bake("judgegate", "count_vowels", 300, "screen", "HEAD", tmp_path, 1.0, 0, 0)
    with pytest.raises(ValueError):
        J.bake("judgegate", "count_vowels", 600, "screen", "HEAD", tmp_path, 10.0, 395, 10)


def _git_ok(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    return r.returncode == 0, r.stdout


def test_bake_from_the_committed_template_only(tmp_path):
    ok, _ = _git_ok("rev-parse", "--verify", "HEAD")
    if not ok:
        pytest.skip("no git repository")
    committed, blob = _git_ok("cat-file", "blob", "HEAD:" + J.TEMPLATE_PATH)
    here = Path(J.__file__).read_bytes().replace(b"\r\n", b"\n")
    if not committed or blob != here:
        with pytest.raises(RuntimeError):         # not committed (or edited since): bake refuses
            J.bake("judgegate", "count_vowels", 600, "screen", "HEAD", tmp_path, 10.0, 100, 10)
        return
    job, prov = J.bake("judgegate", "count_vowels", 600, "screen", "HEAD", tmp_path, 10.0, 100, 10)
    src = Path(job).read_text(encoding="ascii")
    assert prov["run_id"] == "fr1_judgegate_count_vowels_s600_m10_t100_k10"
    assert "SPIKE_MULT, SPIKE_START, SPIKE_LEN = 10.0, 100, 10" in src
    import hashlib
    assert prov["lock_sha256"] == hashlib.sha256((ROOT / J.LOCK_PATH).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert (prov["spike_mult"], prov["spike_start"], prov["spike_len"]) == (10.0, 100, 10)


# ------------------------------------------------------------------------------------------
def test_files_carry_no_names_or_local_paths():
    bad = ["".join(x) for x in (("Aa", "rav"), ("aa", "rav"), (":/", "Users"), (":\\", "Users"), ("/c/", "Users"),
                                ("One", "Drive"))]
    for f in sorted(FR1.rglob("*")):
        if f.is_file() and f.suffix in (".py", ".md", ".json"):
            text = f.read_text(encoding="utf-8", errors="replace")
            for b in bad:
                assert b not in text, (f.name, b)
            text.encode("ascii")
