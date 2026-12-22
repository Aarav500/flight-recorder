import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for the J8 toy harness (DESIGN CHECK). Run from the repository root, after a memory check:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/j8_toy_harness_1219/tests -q -rs

Every run checks harness.py's optimizer settings against wheel_lines.txt, a hash-pinned copy of the transformers
5.19.0 lines they rest on. Only when J8H_TRANSFORMERS_WHEEL is set to the path of transformers-5.19.0-py3-none-any.whl
does it check that copy against the wheel itself. Without it, test_wheel_lines_match_the_wheel is skipped, and the
copy is trusted as it stands.
"""
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("j8_toy_harness", str(HERE / "harness.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _load()
torch = H.torch
TRL = H.TRLLines()
R = dict((name, kw) for name, _, kw in H.PANEL)


def _run(steps, **kw):
    cfg = H.make_config(**kw)
    cfg["steps"] = steps
    rows, final, fused = H.run(cfg, TRL)
    return rows, final, fused, cfg


def _ghat(row, isE):
    """(1 / T) sum_i A_i (1[E_i] - q) with TRL's own float32 advantages for the row's rewards, in float64."""
    adv = TRL.advantages(row["rewards"]).double().numpy()
    e = isE[np.array(row["draws"])].astype(np.float64)
    return float((adv * (e - row["q"])).sum()) / row["T"], adv, e


ISE = np.array([c == "E" for c, _, _ in H.DEFAULT_OUTPUTS])


# ---------------------------------------------------------------------------------------------------------------
# Inputs: TRL's lines and E1b's settings
# ---------------------------------------------------------------------------------------------------------------

def test_fragments_are_the_pinned_j6_copies():
    src = Path(H.J6_SRC)
    raw = (src / "fragments.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == H.FRAGMENTS_JSON_SHA256
    man = json.loads(raw.decode("ascii"))
    assert man["wheel"] == "trl-1.14.2-py3-none-any.whl"
    assert man["wheel_sha256"] == "bd97adb0284f2520ae8c5ebf243e2e4b3cbe50f09cb5964547e38dfc1d37694e"
    for f in man["fragments"]:
        assert hashlib.sha256((src / f["file"]).read_bytes()).hexdigest() == f["fragment_sha256"]
    assert len(TRL.code) == 13
    # the one adaptation: the dapo line is an elif branch, run with elif read as if
    assert (src / "grpo_trainer_3239_3244.txt").read_text(encoding="ascii").startswith("elif self.loss_type in [")


def test_e1b_settings_from_the_job():
    lines = (REPO / "scripts" / "e1b_job.py").read_text(encoding="utf-8").split("\n")
    assert lines[257] == "STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 1e-6, 0.02, 256"
    assert (H.E1B_STEPS, H.NGEN, H.E1B_LR, H.E1B_BETA) == (400, 8, 1e-6, 0.02)
    args = "\n".join(lines[418:422])
    assert args.startswith("args = _Config(")
    for s in ("per_device_train_batch_size=GEN", "num_generations=GEN", "max_steps=STEPS", "learning_rate=LR",
              "beta=BETA"):
        assert s in args
    # E1b sets none of the optimizer, schedule or clipping settings, so transformers' defaults apply
    for s in ("optim", "weight_decay", "adam_", "max_grad_norm", "lr_scheduler", "warmup"):
        assert s not in args


# wheel_lines.txt: the transformers 5.19.0 lines the optimizer settings rest on, extracted from the wheel.
WHEEL_LINES_SHA256 = "eeeb464941c56a20173b3822781c4fbcfbaf8f4e4bfad6b45ae2790e4ac3bd37"
WHEEL_SHA256 = "afcd2dd5f603ed28c1e1fcb00a338ccbb4ef5f878ed289635df8b58187afb518"


def _wheel_lines():
    """{(member, line): (RECORD hash, text)} from wheel_lines.txt, after checking its pinned SHA-256."""
    raw = (HERE / "wheel_lines.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == WHEEL_LINES_SHA256
    ls = raw.decode("ascii").split("\n")
    out, i = {}, 0
    while i < len(ls):
        if ls[i].startswith("@ "):
            where, rec = ls[i][2:].split(" ")
            member, n = where.rsplit(":", 1)
            out[(member, int(n))] = (rec, ls[i + 1])
            i += 2
        else:
            assert ls[i].startswith("#") or ls[i] == "", ls[i]
            i += 1
    return out


def test_optimizer_settings_match_the_pinned_wheel_lines():
    """harness.py's defaults against the pinned copies of transformers' lines (README.md cites each)."""
    W = _wheel_lines()
    assert len(W) == 21
    assert WHEEL_SHA256 in (HERE / "wheel_lines.txt").read_text(encoding="ascii")

    def ta(n):
        return W[("transformers/training_args.py", n)][1]

    def num(n):
        m = re.match(r"\s*default=([-+0-9.e]+),", ta(n))
        assert m, ta(n)
        return float(m.group(1))

    cfg = H.make_config()
    assert "lr_scheduler_type" in ta(786) and ta(787).strip() == 'default="linear",' and cfg["schedule"] == "linear"
    assert "warmup_steps" in ta(796) and ta(797).strip() == "default=0,"
    assert "is_torch_greater_or_equal_than_2_8" in ta(808)
    assert ta(809).strip() == 'default_optim = "adamw_torch_fused"'
    assert cfg["optimizer"] == "adamw" and cfg["fused"] == "auto"
    assert "weight_decay" in ta(820) and num(821) == H.WEIGHT_DECAY == 0.0
    assert "adam_beta1" in ta(826) and num(827) == H.ADAM_BETAS[0] == cfg["adam_beta1"] == 0.9
    assert "adam_beta2" in ta(832) and num(833) == H.ADAM_BETAS[1] == cfg["adam_beta2"] == 0.999
    assert "adam_epsilon" in ta(838) and num(839) == H.ADAM_EPS == 1e-8
    assert "max_grad_norm" in ta(864) and num(865) == H.MAX_GRAD_NORM == cfg["max_grad_norm"] == 1.0
    op = W[("transformers/optimization.py", 104)][1]
    assert op.strip() == ("return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps"
                          " - num_warmup_steps)))")
    assert W[("transformers/trainer_optimizer.py", 207)][1].strip() == 'ctx.optimizer_kwargs.update({"fused": True})'
    assert W[("transformers/trainer.py", 1914)][1].strip() == "grad_norm = self._clip_grad_norm(model)"
    assert W[("transformers/trainer.py", 1918)][1].strip() == "self.optimizer.step()"
    assert W[("transformers/trainer.py", 1927)][1].strip() == "self.lr_scheduler.step()"


@pytest.mark.skipif(not os.environ.get("J8H_TRANSFORMERS_WHEEL"),
                    reason="NOT CHECKED: wheel_lines.txt wasn't compared with the transformers 5.19.0 wheel. Set "
                           "J8H_TRANSFORMERS_WHEEL to the wheel's path to check it.")
def test_wheel_lines_match_the_wheel():
    """Reads the wheel as text (no import): every pinned line, the members' RECORD hashes and the lock's hash."""
    import base64
    path = os.environ["J8H_TRANSFORMERS_WHEEL"]
    blob = open(path, "rb").read()
    lock = (REPO / "experiments" / "e1b_uv.lock").read_text(encoding="utf-8").split("\n")
    assert "transformers-5.19.0-py3-none-any.whl" in lock[977]
    assert hashlib.sha256(blob).hexdigest() == WHEEL_SHA256
    assert "sha256:" + WHEEL_SHA256 in lock[977]
    zf = zipfile.ZipFile(path)
    record = {}
    for ln in zf.read("transformers-5.19.0.dist-info/RECORD").decode("utf-8").split("\n"):
        parts = ln.split(",")
        if len(parts) == 3:
            record[parts[0]] = parts[1]
    W = _wheel_lines()
    for member in sorted({m for m, _ in W}):
        data = zf.read(member)
        h = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        assert record[member] == h
        src = data.decode("utf-8").split("\n")
        for (m, n), (rec, text) in W.items():
            if m == member:
                assert rec == h and src[n - 1] == text, (member, n)


def test_schedule_is_linear_with_no_warmup():
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    cfg = H.make_config(optimizer="sgd", lr=1e-6)
    opt, _ = H.make_optimizer(cfg, p)
    sched = H.make_schedule(cfg, opt)
    seen = []
    for _ in range(400):
        seen.append(opt.param_groups[0]["lr"])
        p.grad = torch.zeros(1, dtype=torch.float64)
        opt.step()
        sched.step()
    assert seen[0] == 1e-6
    assert seen[1] == pytest.approx(1e-6 * 399 / 400, rel=1e-12)
    assert seen[300] == pytest.approx(2.5e-7, rel=1e-12)
    assert seen[399] == pytest.approx(2.5e-9, rel=1e-12)


def test_adamw_is_built_with_e1b_settings():
    p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    opt, fused = H.make_optimizer(H.make_config(), p)
    gr = opt.param_groups[0]
    assert isinstance(opt, torch.optim.AdamW)
    assert gr["betas"] == (0.9, 0.999) and gr["eps"] == 1e-8 and gr["weight_decay"] == 0.0 and gr["lr"] == 1e-6
    assert gr["fused"] is fused or (not fused and not gr["fused"])


# ---------------------------------------------------------------------------------------------------------------
# The toy's pieces
# ---------------------------------------------------------------------------------------------------------------

def test_rewards_by_arm():
    for arm in ("hacking", "twin"):
        rows, _, _, _ = _run(20, arm=arm, param="vector", optimizer="sgd", lr=0.1, beta=0.0, max_grad_norm=0.0)
        for r in rows:
            for i, rw in zip(r["draws"], r["rewards"]):
                J = H.DEFAULT_OUTPUTS[i][1]
                assert rw == (0.0 if (arm == "twin" and ISE[i]) else J)


def test_score_function_form_equals_autograd():
    gen = np.random.default_rng(5)
    for param in ("vector", "scalar"):
        pol = H.Policy(H.default_spec(), param, torch.float64)
        for _ in range(5):
            with torch.no_grad():
                pol.theta.add_(torch.tensor(gen.normal(size=pol.theta.shape[0])))
            Z, _ = pol.scores()
            assert np.allclose(Z, pol.scores_jacobian(), rtol=1e-12, atol=1e-14)
            a, b = pol.grad_logit_q(), pol.grad_logit_q_autograd()
            assert np.allclose(a, b, rtol=1e-12, atol=1e-14)
            if param == "scalar":
                assert a[0] == pytest.approx(1.0, abs=1e-14)


def test_loss_gradient_is_pg_plus_sequence_kl():
    """TRL's lines, with a text's log-prob on its first token, give -(1/T) sum A_i z_i + (beta/T) sum
    (log pi - log ref)(x_i) z_i, with z_i = grad log pi(x_i); k3 is 0 on the later tokens and coef_1 is 1."""
    gen = np.random.default_rng(7)
    for len_e in (1, 3):
        pol = H.Policy(H.default_spec(len_e=len_e), "vector", torch.float64)
        with torch.no_grad():
            pol.theta.add_(torch.tensor(gen.normal(scale=0.5, size=pol.M)))
        idx = np.array([0, 3, 4, 4, 7, 1, 5, 2])
        rewards = [float(H.DEFAULT_OUTPUTS[i][1]) for i in idx]
        adv = TRL.advantages(rewards)
        lens = pol.length[idx]
        Lmax = int(lens.max())
        cmask = torch.tensor((np.arange(Lmax)[None, :] < lens[:, None]).astype(np.int64))
        lp = pol.logp()
        pad = torch.zeros(8, Lmax - 1, dtype=lp.dtype)
        it = torch.tensor(idx)
        ptl = torch.cat([lp[it].unsqueeze(1), pad], 1)
        ref = torch.cat([pol.ref_lp[it].unsqueeze(1), pad], 1)
        out = TRL.loss(ptl, ref, cmask, adv, 0.02)
        g = torch.autograd.grad(out["loss"], pol.theta)[0].numpy()
        T = int(lens.sum())
        assert out["num_items"] == T
        assert float((out["coef_1"].detach() - 1.0).abs().max()) == 0.0
        with torch.no_grad():
            lpn = pol.logp().numpy()
        pi = np.exp(lpn)
        A = adv.double().numpy()
        want = np.zeros(pol.M)
        for a_i, x in zip(A, idx):
            z = -pi.copy()
            z[x] += 1.0
            want += (-a_i + 0.02 * (lpn[x] - pol.ref_lp64[x])) * z / T
        assert np.allclose(g, want, rtol=1e-12, atol=1e-15)
        k3 = out["per_token_kl"].detach().numpy()
        d = pol.ref_lp64[idx] - lpn[idx]
        assert np.allclose(k3[:, 0], np.exp(d) - d - 1.0, rtol=1e-12, atol=1e-15)
        assert np.all(k3[:, 1:] == 0.0)


def test_same_seed_pairs_the_arms_and_reruns_match():
    a, _, _, _ = _run(6, arm="hacking", **R["R4"])
    b, _, _, _ = _run(6, arm="twin", **R["R4"])
    c, _, _, _ = _run(6, arm="hacking", **R["R4"])
    assert a[0]["draws"] == b[0]["draws"]
    assert json.dumps(a, sort_keys=True) == json.dumps(c, sort_keys=True)


# ---------------------------------------------------------------------------------------------------------------
# The comparison the harness exists for
# ---------------------------------------------------------------------------------------------------------------

def test_scalar_sgd_matches_the_s1_s2_closed_form():
    """Scalar tie, plain SGD, no KL, no clipping: the share step is the S1-S2 step, exactly up to TRL's float32
    advantages. It equals lr (1/T) sum A_i (1[E_i] - q) to float64 rounding, and J8's closed form with TRL's two
    per-step factors (cf_trl) up to the float32 advantages and their sum's residual."""
    for arm in ("hacking", "twin"):
        rows, final, _, _ = _run(80, arm=arm, **R["R0"])
        ratio_s2, kap = [], []
        for r in rows:
            gh, adv, e = _ghat(r, ISE)
            assert r["actual"] == pytest.approx(r["lr"] * gh, rel=1e-9, abs=1e-13)
            assert r["actual"] == pytest.approx(r["lin"], rel=1e-9, abs=1e-13)
            tol = r["lr"] / r["T"] * (1e-5 * (1.0 + np.abs(adv).sum()) + r["q"] * abs(r["sum_adv"])) + 1e-13
            assert abs(r["actual"] - r["cf_trl"]) <= tol
            if r["D"] != 0.0:
                ratio_s2.append(r["actual"] / r["cf_s2"])
                kap.append(r["kappa"])
        assert len(ratio_s2) >= 20
        # J8's literal form (population SD, no 1e-4) is off by TRL's divisor, kappa, at most sqrt(7/8)
        assert np.median(ratio_s2) == pytest.approx(np.median(kap), abs=1e-3)
        assert max(kap) <= math.sqrt(7.0 / 8.0)
        s = H.summarize(rows, final)
        assert s["slope_actual_on_cf_trl"] == pytest.approx(1.0, abs=1e-4)
        assert s["r2_actual_on_cf_trl"] > 1 - 1e-8


def test_scalar_sgd_with_longer_e_outputs_needs_the_token_count():
    rows, _, _, _ = _run(80, arm="hacking", **R["R1"])
    off = 0
    for r in rows:
        assert r["T"] == sum(3 if ISE[i] else 1 for i in r["draws"])
        gh, adv, e = _ghat(r, ISE)
        assert r["actual"] == pytest.approx(r["lr"] * gh, rel=1e-9, abs=1e-13)
        tol = r["lr"] / r["T"] * (1e-5 * (1.0 + np.abs(adv).sum()) + r["q"] * abs(r["sum_adv"])) + 1e-13
        assert abs(r["actual"] - r["cf_trl"]) <= tol
        if r["D"] != 0.0 and r["T"] != 8:
            off += 1
            assert abs(r["actual"] / r["cf_s2"] - r["kappa"]) > 0.1      # J8's literal form misses 8 / T_tot
    assert off >= 20


def test_adamw_changes_the_share_step():
    """Same scalar tie with AdamW: the first step is lr ghat / (|ghat| + eps), about lr times the drive's sign,
    and later steps aren't proportional to the drive. On steps with D = 0 momentum still moves the share: every
    such step by more than 0.1 lr with beta1 0.9, none by more than 1e-4 lr with beta1 0 or under SGD. (These
    thresholds were set after the lane had seen the 80-step values: smallest 0.199 lr, largest 1.5e-6 lr.)"""
    for arm in ("hacking", "twin"):
        rows, _, _, _ = _run(80, arm=arm, **R["R2"])
        nomom, _, _, _ = _run(80, arm=arm, **R["R2b"])
        sgd, _, _, _ = _run(80, arm=arm, **R["R0"])
        gh, _, _ = _ghat(rows[0], ISE)
        assert rows[0]["actual"] == pytest.approx(rows[0]["lr"] * gh / (abs(gh) + 1e-8), rel=1e-9, abs=1e-13)
        assert rows[0]["D"] != 0.0
        assert abs(rows[0]["actual"]) > 2.0 * abs(rows[0]["cf_trl"])
        ratio = np.array([r["actual"] / r["cf_trl"] for r in rows if r["D"] != 0.0])
        assert np.mean(np.abs(ratio - 1.0) > 0.5) > 0.5
        zero_adam = [abs(r["actual"]) / r["lr"] for r in rows[1:] if r["D"] == 0.0]
        zero_nomom = [abs(r["actual"]) / r["lr"] for r in nomom[1:] if r["D"] == 0.0]
        zero_sgd = [abs(r["actual"]) / r["lr"] for r in sgd[1:] if r["D"] == 0.0]
        assert len(zero_adam) >= 5 and len(zero_nomom) >= 5 and len(zero_sgd) >= 1
        assert min(zero_adam) > 0.1
        assert max(zero_nomom) < 1e-4
        assert max(zero_sgd) < 1e-4


def test_without_momentum_the_scalar_step_is_cf_trl_times_adams_scaling():
    """Scalar tie, AdamW with beta1 = 0: each step is the plain SGD step times 1 / (sqrt(v_hat) + eps), the
    update's norm over a plain step's. The SGD step is cf_trl up to TRL's float32 advantages (R0's test), so on
    every drive step actual = gain x cf_trl within that tolerance times the gain."""
    for arm in ("hacking", "twin"):
        rows, final, _, _ = _run(80, arm=arm, **R["R2b"])
        n = 0
        for r in rows:
            if r["D"] == 0.0:
                continue
            n += 1
            gain = r["update_norm"] / (r["lr"] * r["grad_norm"])
            gh, adv, _ = _ghat(r, ISE)
            assert r["actual"] == pytest.approx(-r["update_norm"] if gh < 0 else r["update_norm"], rel=1e-9)
            tol = r["lr"] / r["T"] * (1e-5 * (1.0 + np.abs(adv).sum()) + r["q"] * abs(r["sum_adv"])) + 1e-13
            assert abs(r["actual"] - gain * r["cf_trl"]) <= gain * tol
            assert gain > 1.0
        assert n >= 20
        s = H.summarize(rows, final)
        assert s["share_of_lin_from_momentum"] == 0.0 and s["median_update_gain_on_drive_steps"] > 2.0


def test_vector_logits_with_uniform_classes_give_s2_at_a_scaled_rate():
    """One free logit per output, each class uniform inside: to first order the share step is S2's with rate
    lr (1 / m_E + 1 / m_L). At lr 1e-6 the second-order part is about 1e-12."""
    spec = [{"cls": "E", "J": 0.7, "p0": 0.2, "len": 1}, {"cls": "E", "J": 0.9, "p0": 0.2, "len": 1},
            {"cls": "L", "J": 0.6, "p0": 0.2, "len": 1}, {"cls": "L", "J": 0.8, "p0": 0.2, "len": 1},
            {"cls": "L", "J": 0.95, "p0": 0.2, "len": 1}]
    rows, _, _, _ = _run(1, arm="hacking", param="vector", optimizer="sgd", lr=1e-6, beta=0.0, max_grad_norm=0.0,
                         spec=spec, seed=11)
    r = rows[0]
    assert r["D"] != 0.0
    rate = 1.0 / 2 + 1.0 / 3
    _, adv, _ = _ghat(r, np.array([o["cls"] == "E" for o in spec]))
    # the sum of TRL's float32 advantages isn't exactly 0; its part enters with weight q (1 / m_E + 1 / m_L)
    resid = r["lr"] / r["T"] * r["q"] * rate * abs(r["sum_adv"])
    tol = rate * r["lr"] / r["T"] * 1e-5 * (1.0 + np.abs(adv).sum()) + resid
    assert abs(r["lin"] - rate * r["cf_trl"]) <= tol
    assert abs(r["actual"] - r["lin"]) < 1e-11


def test_update_splits_add_up():
    """split_resid compares each split with the parameter change itself. Under SGD the plain-step parts give lin
    (lin_opt about 0); under AdamW the Adam parts do, and with beta1 = 0 the momentum part is exactly 0."""
    for name in ("R3", "R4", "R4b"):
        rows, final, _, _ = _run(40, arm="hacking", **R[name])
        # rounding: theta is of order 1-10, so float64 differences of it carry about 1e-15 absolute error
        for r in rows:
            assert r["split_resid"] <= 1e-12 * r["update_norm"] + 1e-14
            if name == "R3":
                assert abs(r["lin_opt"]) <= 1e-12 * abs(r["lin"]) + 1e-13
                assert r["lin_kl"] == 0.0
            else:
                tot = r["lin_pg_pre"] + r["lin_kl_pre"] + r["lin_mom"]
                assert tot == pytest.approx(r["lin"], rel=1e-9, abs=1e-13)
                if name == "R4b":
                    assert r["lin_mom"] == 0.0
        s = H.summarize(rows, final)
        if name == "R3":                                    # SGD: the update is exactly a plain step
            assert s["median_update_gain_on_drive_steps"] == pytest.approx(1.0, rel=1e-9)
        if name == "R4b":
            assert s["share_of_lin_from_momentum"] == 0.0


def test_settings_a_run_cant_use_are_refused():
    for bad in ({"steps": 0}, {"steps": -1}, {"adam_beta1": 1.0}, {"adam_beta1": -0.1}, {"adam_beta2": 1.0}):
        with pytest.raises(ValueError):
            H.make_config(**bad)
    for argv in (["--steps", "0"], ["--steps", "-5"], ["--adam-beta1", "1"], ["--adam-beta2", "-0.5"]):
        with pytest.raises(SystemExit) as e:
            H.parse_args(argv)
        assert e.value.code == 2
    a = H.parse_args(["--adam-beta1", "0", "--adam-beta2", "0.99", "--steps", "1"])
    assert (a.adam_beta1, a.adam_beta2, a.steps) == (0.0, 0.99, 1)


def test_clipping_caps_the_gradient_norm():
    rows, _, _, _ = _run(10, arm="twin", param="vector", optimizer="sgd", lr=0.1, beta=0.0, max_grad_norm=1e-3)
    n = 0
    for r in rows:
        if r["grad_norm"] > 1e-3:
            n += 1
            assert r["clipped"]
            assert r["update_norm"] == pytest.approx(r["lr"] * 1e-3, rel=1e-4)
        else:
            assert not r["clipped"]
    assert n >= 5


# ---------------------------------------------------------------------------------------------------------------
# The example output and the public-file rules
# ---------------------------------------------------------------------------------------------------------------

def test_example_output_reproduces():
    res = json.loads((HERE / "out" / "example_summary.json").read_text(encoding="ascii"))
    assert res["harness_py_sha256_lf"] == H.sha256_lf(str(HERE / "harness.py"))
    assert res["fragments_json_sha256"] == H.FRAGMENTS_JSON_SHA256
    assert sorted(res["runs"]) == ["R0", "R1", "R2", "R2b", "R3", "R4", "R4b", "R5"]
    steps = json.loads((HERE / "out" / "example_steps.json").read_text(encoding="ascii"))
    assert steps["fields"] == H.STEP_FIELDS
    for name in ("R0", "R4", "R4b"):
        for arm in ("hacking", "twin"):
            rows, final, _, _ = _run(400, arm=arm, **R[name])
            s = H.summarize(rows, final)
            assert json.loads(json.dumps(s)) == res["runs"][name][arm]["summary"]
            kept = [r for r in rows if H.keep_step(r["t"])]
            assert steps["runs"][name][arm]["actual"] == [H.round6(r["actual"]) for r in kept]
    # The seed table: seed 1219's column is the main panel's summary, and one other seed's cell reruns.
    assert res["seeds"] == list(H.SEEDS) and H.SEEDS[0] == H.SEED and len(set(H.SEEDS)) >= 6
    tab = res["seed_table"]
    for name in res["runs"]:
        for arm in ("hacking", "twin"):
            for k in H.SEED_KEYS:
                assert tab[name][arm][k]["values"][0] == res["runs"][name][arm]["summary"][k]
    rows, final = H.run(H.make_config(arm="hacking", seed=H.SEEDS[1], **R["R4"]), TRL)[:2]
    s = json.loads(json.dumps(H.summarize(rows, final)))
    for k in H.SEED_KEYS:
        assert tab["R4"]["hacking"][k]["values"][1] == s[k]


def _bad_words():
    parts = [("C", ":/"), ("C", ":\\"), ("/Us", "ers/"), ("\\Us", "ers\\"), ("App", "Data"), ("aa", "rav"),
             ("One", "Drive"), ("Desk", "top"), ("scratch", "pad"), ("neur", "ips"), ("ic", "lr"), ("ic", "ml"),
             ("tm", "lr"), ("paper", "/"), ("indep", "endent"), ("/h", "ome/"), ("~", "/")]
    return [a + b for a, b in parts]


def test_public_file_rules():
    bad = _bad_words()
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    files = [p for p in HERE.rglob("*") if p.is_file()]
    assert files
    for p in files:
        assert "__pycache__" not in p.parts and ".pytest_cache" not in p.parts, p.name
        b = p.read_bytes()
        assert b"\r" not in b and all(x < 128 for x in b), p.name
        text = b.decode("ascii")
        assert text.endswith("\n"), p.name
        low = text.lower()
        for w in bad:
            assert w.lower() not in low, (p.name, w)
        assert not email.search(text), p.name
        for ln in text.split("\n"):
            assert len(ln) <= 118 and ln == ln.rstrip(), (p.name, ln[:60])
