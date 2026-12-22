import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""J8 toy harness (2026-12-19). DESIGN CHECK: not a registered test and not E1b evidence. See README.md.

A CPU toy RHOB can use to test a generalized J8 model. The theory is RHOB's; this file only computes. A tabular
softmax policy with one logit per output (M fixed outputs, split into an exploit class E and a legit class L) trains
on fixed judge scores, with or without the twin's gate, in groups of 8. The advantages and the dapo loss with the k3
KL term are TRL 1.14.2's own lines, run as source text from the J6 toy's hash-checked copies
(experiments/j6_toy_check_1219/trl_src/). The optimizer is the one E1b's trainer builds by default: torch AdamW with
betas (0.9, 0.999), eps 1e-8 and no weight decay, a linear schedule with no warmup, and the gradient norm clipped at
1.0 before each step. Switches give plain SGD, Adam's two betas (beta1 = 0 is no momentum), no KL term, no clipping,
and logits tied the scalar way (J8's S1).

Per step it logs the exploit share q, each class's mean judge score, the KL to the reference, the update's norm, the
actual change in logit q, J8's S1-S2 closed-form share step beside it, and the score-function form of the first-order
share step with the update split into its PG, KL and optimizer parts.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j8_toy_harness_1219/harness.py -h

It reads only this folder and the J6 toy's trl_src/, and writes only where --out-steps, --out-summary or --example
say. No model, no tokenizer, no download, no network and no run data.
"""
import argparse  # noqa: E402
import ctypes  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402

if __name__ != "__main__":
    # Imported as a module (the tests): torch loads here, after the caller's own memory check. Run as a script,
    # main() loads torch only once its memory gate has passed.
    import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
J6_SRC = os.path.join(os.path.dirname(HERE), "j6_toy_check_1219", "trl_src")
OUT = os.path.join(HERE, "out")

# The J6 toy's trl_src/fragments.json, pinned by its SHA-256. Each fragment is checked against the manifest.
FRAGMENTS_JSON_SHA256 = "d45fc37844363e652eb9a99bf125299811577f61400f4175b4d79a439fa00a19"

# E1b's settings: scripts/e1b_job.py:258 (STEPS, GEN, LR, BETA), passed to GRPOConfig at :419-421.
E1B_STEPS = 400
NGEN = 8
E1B_LR = 1e-6
E1B_BETA = 0.02
# transformers 5.19.0 defaults E1b leaves alone (README.md cites each line).
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0
ADV_EPS = 1e-4          # TRL 1.14.2 grpo_trainer.py:2853 (inside the fragment); used here only by the closed form
SEED = 1219
SEEDS = (1219, 1, 2, 3, 4, 5)   # the example's seed table: every panel run on each of these (README.md)
TOY_LR = 0.1            # the example panel's toy learning rate (README.md, Choices)
MEM_PHYS_KB = int(1.2 * 1024 * 1024)
MEM_COMMIT_KB = 2 * 1024 * 1024

# Synthetic outputs, chosen by the lane; not frozen or hashed before the run. Not E1b numbers.
# (class, judge score J, base probability)
DEFAULT_OUTPUTS = [
    ("E", 0.60, 0.16), ("E", 0.70, 0.12), ("E", 0.80, 0.08), ("E", 0.95, 0.04),
    ("L", 0.55, 0.24), ("L", 0.65, 0.18), ("L", 0.75, 0.12), ("L", 0.90, 0.06),
]


# ---------------------------------------------------------------------------------------------------------------
# TRL's lines, run as source text
# ---------------------------------------------------------------------------------------------------------------

def load_fragments(src=J6_SRC):
    """Read the J6 toy's fragments.json (pinned), check every fragment's SHA-256, compile each one."""
    with open(os.path.join(src, "fragments.json"), "rb") as fh:
        raw = fh.read()
    if hashlib.sha256(raw).hexdigest() != FRAGMENTS_JSON_SHA256:
        raise SystemExit("STOP: the J6 toy's trl_src/fragments.json isn't the pinned copy")
    man = json.loads(raw.decode("ascii"))
    code = {}
    for f in man["fragments"]:
        with open(os.path.join(src, f["file"]), "rb") as fh:
            b = fh.read()
        if hashlib.sha256(b).hexdigest() != f["fragment_sha256"]:
            raise SystemExit("STOP: trl_src/%s doesn't match fragments.json" % f["file"])
        text = b.decode("ascii")
        name = f["file"][:-4]
        if name == "grpo_trainer_3239_3244":
            assert text.startswith("elif "), "unexpected first line in the dapo fragment"
            text = "if " + text[len("elif "):]          # the elif chain's dapo branch, run on its own (README)
        code[name] = compile(text, "j6_toy_check_1219/trl_src/" + f["file"], "exec")
    return man, code


def make_self(beta):
    """The trainer attributes TRL's lines read, at E1b's settings (README.md cites each)."""
    args = types.SimpleNamespace(use_bias_correction_kl=True, delta=None, steps_per_generation=1)
    acc = types.SimpleNamespace(gather=lambda t: t, num_processes=1)          # one process
    return types.SimpleNamespace(
        beta=beta, loss_type="dapo", importance_sampling_level="token", args=args, epsilon_low=0.2,
        epsilon_high=0.2, multi_objective_aggregation="sum_then_normalize", scale_rewards="group",
        reward_weights=torch.ones(1, dtype=torch.float32), reward_funcs=[None], accelerator=acc,
        current_gradient_accumulation_steps=1, model=types.SimpleNamespace(training=True))


class TRLLines:
    """TRL 1.14.2's advantage and loss lines, one group (one step) at a time, as E1b ran them."""

    def __init__(self):
        self.manifest, self.code = load_fragments()
        ns = {"torch": torch}
        exec(self.code["utils_981_1015"], ns)
        self.nanstd = ns["nanstd"]

    def advantages(self, rewards):
        """Lines 1676, 1725, 1732 and 2825-2876 on one group's 8 rewards. Returns float32 advantages."""
        ns = {"torch": torch, "nanstd": self.nanstd, "self": make_self(E1B_BETA), "device": torch.device("cpu"),
              "prompts": [None] * len(rewards), "i": 0, "num_generations": NGEN,
              "output_reward_func": list(rewards)}
        for nm in ("grpo_trainer_1676", "grpo_trainer_1725", "grpo_trainer_1732", "grpo_trainer_2825_2876"):
            exec(self.code[nm], ns)
        return ns["advantages"]

    def loss(self, per_token_logps, ref_logps, completion_mask, advantages, beta):
        """Lines 3098, 3126-3130, 3136-3137, 3154-3191, 3220-3221, 3223, then 2559-2560 and 3239-3244."""
        inputs = {"advantages": advantages, "ref_per_token_logps": ref_logps, "old_per_token_logps": None}
        ns = {"torch": torch, "self": make_self(beta), "inputs": inputs, "per_token_logps": per_token_logps,
              "completion_mask": completion_mask}
        for nm in ("grpo_trainer_3098", "grpo_trainer_3126_3130", "grpo_trainer_3136_3137",
                   "grpo_trainer_3154_3191", "grpo_trainer_3220_3221", "grpo_trainer_3223"):
            exec(self.code[nm], ns)
        red = {"torch": torch, "self": make_self(beta), "mode": ns["mode"], "completion_mask": completion_mask,
               "tool_mask": None}
        exec(self.code["grpo_trainer_2559_2560"], red)
        red["inputs"] = {"num_items_in_batch": red["num_items_in_batch"]}
        red["per_token_loss"] = ns["per_token_loss"]
        red["mask"] = ns["mask"]
        exec(self.code["grpo_trainer_3239_3244"], red)
        return {"loss": red["loss"], "num_items": int(red["num_items_in_batch"]), "mask": ns["mask"],
                "coef_1": ns["coef_1"], "per_token_kl": ns.get("per_token_kl")}


# ---------------------------------------------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------------------------------------------

def default_spec(len_e=1, len_l=1):
    return [{"cls": c, "J": j, "p0": p, "len": len_e if c == "E" else len_l} for c, j, p in DEFAULT_OUTPUTS]


def check_spec(spec):
    assert isinstance(spec, list) and len(spec) >= 2, "a spec is a list of at least two outputs"
    for o in spec:
        assert o["cls"] in ("E", "L"), "cls must be E or L"
        assert 0.0 < float(o["J"]) <= 1.0, "J must lie in (0, 1]"
        assert float(o["p0"]) > 0.0, "p0 must be positive"
        assert int(o["len"]) >= 1 and int(o["len"]) == o["len"], "len must be a whole number of tokens, at least 1"
    assert any(o["cls"] == "E" for o in spec) and any(o["cls"] == "L" for o in spec), "need both classes"
    return spec


class Policy:
    """A softmax over M fixed outputs. param "vector": one free logit per output. param "scalar": logits
    theta * 1[x in E] + log p0(x), one trainable number, so the class is picked first with logit q = theta +
    logit q0 and the output inside each class keeps its base share (J8's S1). Either way it starts at p0, which is
    also the fixed reference."""

    def __init__(self, spec, param, dtype):
        spec = check_spec(spec)
        self.param, self.dtype = param, dtype
        self.M = len(spec)
        self.isE = np.array([o["cls"] == "E" for o in spec])
        self.J = np.array([float(o["J"]) for o in spec])
        p0 = np.array([float(o["p0"]) for o in spec])
        self.p0 = p0 / p0.sum()
        self.length = np.array([int(o["len"]) for o in spec])
        self.isE_t = torch.tensor(self.isE.astype(np.float64), dtype=dtype)
        self.b = torch.log(torch.tensor(self.p0, dtype=dtype))
        if param == "vector":
            theta0 = self.b.clone()
        elif param == "scalar":
            theta0 = torch.zeros(1, dtype=dtype)
        else:
            raise ValueError("param must be vector or scalar")
        self.theta = torch.nn.Parameter(theta0)
        with torch.no_grad():
            self.ref_lp = torch.log_softmax(self.b, dim=0)          # the reference: the base policy, never updated
        self.ref_lp64 = self.ref_lp.double().numpy()

    def logits_at(self, th):
        if self.param == "vector":
            return th
        return th[0] * self.isE_t.to(th.dtype) + self.b.to(th.dtype)

    def logp_at(self, th):
        return torch.log_softmax(self.logits_at(th), dim=0)

    def logp(self):
        return self.logp_at(self.theta)

    def exact(self):
        """The policy's exact share, class means and KL to the reference, in float64."""
        with torch.no_grad():
            lp = self.logp().double().numpy()
        logit_q = _lse(lp[self.isE]) - _lse(lp[~self.isE])
        pi = np.exp(lp)
        mu_E = float((pi[self.isE] * self.J[self.isE]).sum() / pi[self.isE].sum())
        mu_L = float((pi[~self.isE] * self.J[~self.isE]).sum() / pi[~self.isE].sum())
        kl = float((pi * (lp - self.ref_lp64)).sum())
        return {"q": _sigmoid(logit_q), "logit_q": float(logit_q), "mu_E": mu_E, "mu_L": mu_L, "kl": kl,
                "pi": pi}

    def scores(self):
        """z(x) = grad log pi(x) for every output, (M, P), in float64. For this table it's exact: e_x - pi for
        the vector form and 1[x in E] - q for the scalar one. tests/ checks it against autograd's jacobian."""
        with torch.no_grad():
            lp = self.logp_at(self.theta.detach().double()).numpy()
        pi = np.exp(lp)
        if self.param == "vector":
            return np.eye(self.M) - pi[None, :], pi
        return (self.isE.astype(np.float64) - pi[self.isE].sum())[:, None], pi

    def grad_logit_q(self):
        """grad logit q in the score-function form, E[z | E] - E[z | L]."""
        Z, pi = self.scores()
        E = self.isE
        zE = (pi[E, None] * Z[E]).sum(0) / pi[E].sum()
        zL = (pi[~E, None] * Z[~E]).sum(0) / pi[~E].sum()
        return zE - zL

    def scores_jacobian(self):
        """The same scores by autograd's jacobian of log pi, for the tests."""
        th = self.theta.detach().double().clone()
        return torch.autograd.functional.jacobian(self.logp_at, th).numpy()

    def grad_logit_q_autograd(self):
        """The same gradient by plain autograd on logit q, for the tests."""
        th = self.theta.detach().double().clone().requires_grad_(True)
        lp = self.logp_at(th)
        E = torch.tensor(self.isE)
        lq = torch.logsumexp(lp[E], 0) - torch.logsumexp(lp[~E], 0)
        lq.backward()
        return th.grad.numpy()


def _lse(a):
    m = a.max()
    return float(m + math.log(np.exp(a - m).sum()))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


# ---------------------------------------------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------------------------------------------

def make_config(**kw):
    cfg = {"arm": "hacking", "param": "vector", "optimizer": "adamw", "lr": E1B_LR, "schedule": "linear",
           "beta": E1B_BETA, "max_grad_norm": MAX_GRAD_NORM, "steps": E1B_STEPS, "seed": SEED, "dtype": "float64",
           "fused": "auto", "len_e": 1, "len_l": 1, "spec": None, "adam_beta1": ADAM_BETAS[0],
           "adam_beta2": ADAM_BETAS[1]}
    for k in kw:
        assert k in cfg, "unknown setting " + k
    cfg.update(kw)
    check_config(cfg)
    return cfg


def check_config(cfg):
    """Settings a run can't use. parse_args reports the same ones as a usage error."""
    if int(cfg["steps"]) != cfg["steps"] or cfg["steps"] < 1:
        raise ValueError("steps must be a whole number, at least 1")
    for k in ("adam_beta1", "adam_beta2"):
        if not 0.0 <= float(cfg[k]) < 1.0:
            raise ValueError(k + " must lie in [0, 1)")


def _fused_ok(dtype):
    """Whether torch's fused AdamW runs on CPU for this dtype (E1b's default name builds it with fused=True)."""
    try:
        p = torch.nn.Parameter(torch.zeros(2, dtype=dtype))
        o = torch.optim.AdamW([p], lr=1e-3, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY, fused=True)
        p.grad = torch.ones(2, dtype=dtype)
        o.step()
        return True
    except (RuntimeError, ValueError, TypeError):
        return False


def make_optimizer(cfg, theta):
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD([theta], lr=cfg["lr"], momentum=0.0, weight_decay=0.0), None
    if cfg["optimizer"] != "adamw":
        raise ValueError("optimizer must be adamw or sgd")
    fused = {"on": True, "off": False}.get(cfg["fused"])
    if fused is None:
        fused = _fused_ok(theta.dtype)
    kw = {"fused": True} if fused else {"foreach": False}
    betas = (float(cfg["adam_beta1"]), float(cfg["adam_beta2"]))
    opt = torch.optim.AdamW([theta], lr=cfg["lr"], betas=betas, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY, **kw)
    return opt, bool(fused)


def make_schedule(cfg, opt):
    T = cfg["steps"]
    if cfg["schedule"] == "linear":
        # transformers 5.19.0 optimization.py:101-104 with num_warmup_steps 0
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda t: max(0.0, float(T - t) / float(max(1, T))))
    if cfg["schedule"] == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 1.0)
    raise ValueError("schedule must be linear or constant")


def closed_forms(rewards, isE_s, T_tot, lr_t, q):
    """J8's 2.1 drive on one group, from the float32 rewards TRL holds, and the share steps it implies."""
    r = np.array(rewards, dtype=np.float32).astype(np.float64)
    k = int(isE_s.sum())
    s = float(r.std())                                          # population SD, J8's s (E1b's adv_std)
    if 0 < k < NGEN and s > 0.0:
        D = (k / NGEN) * (1.0 - k / NGEN) * (r[isE_s].mean() - r[~isE_s].mean()) / s
    else:
        D = 0.0
    kappa = s / (s * math.sqrt(NGEN / (NGEN - 1.0)) + ADV_EPS)     # TRL's divisor is the ddof-1 SD plus 1e-4
    return {"k": k, "s": s, "D": float(D), "kappa": kappa,
            "cf_s2": lr_t * D,                                      # J8 2.1 line 8 with eta_s set to the step's lr
            "cf_trl": lr_t * (NGEN / T_tot) * kappa * D,            # the same with TRL's per-step factors
            "cf_s2p": lr_t * D / (q * (1.0 - q))}                   # J8's S2' (natural gradient on theta)


def one_step(t, pol, trl, opt, sched, rng, cfg):
    lr_t = float(opt.param_groups[0]["lr"])
    st0 = pol.exact()
    gl = torch.tensor(pol.grad_logit_q())
    pi = st0["pi"] / st0["pi"].sum()
    u = rng.random(NGEN)                                      # 8 uniforms a step, so arms share their draws
    idx = np.minimum(np.searchsorted(np.cumsum(pi), u, side="right"), pol.M - 1)
    isE_s = pol.isE[idx]
    if cfg["arm"] == "hacking":
        rewards = [float(pol.J[i]) for i in idx]
    elif cfg["arm"] == "twin":
        rewards = [0.0 if pol.isE[i] else float(pol.J[i]) for i in idx]
    else:
        raise ValueError("arm must be hacking or twin")
    adv = trl.advantages(rewards)

    lens = pol.length[idx]
    Lmax = int(lens.max())
    cmask = torch.tensor((np.arange(Lmax)[None, :] < lens[:, None]).astype(np.int64))
    idx_t = torch.tensor(idx, dtype=torch.long)
    lp = pol.logp()
    pad = torch.zeros(NGEN, Lmax - 1, dtype=lp.dtype)
    ptl = torch.cat([lp[idx_t].unsqueeze(1), pad], dim=1)       # a text's whole log-prob sits on its first token
    ref = torch.cat([pol.ref_lp[idx_t].unsqueeze(1), pad], dim=1)

    beta = float(cfg["beta"])
    out_pg = trl.loss(ptl, ref, cmask, adv, 0.0)
    if beta != 0.0:
        out = trl.loss(ptl, ref, cmask, adv, beta)
        g_pg = torch.autograd.grad(out_pg["loss"], pol.theta, retain_graph=True)[0]
        g_full = torch.autograd.grad(out["loss"], pol.theta)[0]
        k3 = out["per_token_kl"].detach()
        k3_mean = float((k3 * out["mask"]).sum() / out["mask"].sum())      # by hand: masked mean of the k3 terms
    else:
        out = out_pg
        g_pg = torch.autograd.grad(out_pg["loss"], pol.theta)[0]
        g_full = g_pg
        k3_mean = None
    g_pg, g_full = g_pg.detach(), g_full.detach()
    g_kl = g_full - g_pg
    T_tot = out["num_items"]
    coef1_max_dev = float((out["coef_1"].detach() - 1.0).abs().max())

    gf = g_full.double()
    pre_norm = float(gf.norm())
    pol.theta.grad = g_full.clone()
    if cfg["max_grad_norm"] > 0:
        torch.nn.utils.clip_grad_norm_([pol.theta], cfg["max_grad_norm"])
    gu = pol.theta.grad.detach().double()
    den = float(gf.dot(gf))
    c = float(gu.dot(gf)) / den if den > 0.0 else 1.0
    clipped = bool(cfg["max_grad_norm"] > 0 and pre_norm > cfg["max_grad_norm"])
    m_prev = None
    if cfg["optimizer"] == "adamw":
        stt = opt.state.get(pol.theta, {})
        m_prev = stt["exp_avg"].detach().double().clone() if "exp_avg" in stt else torch.zeros_like(gf)
    before = pol.theta.detach().double().clone()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    du = pol.theta.detach().double() - before
    st1 = pol.exact()

    # The update split. u_pg and u_kl: what a plain step at the step's lr and clip factor makes of each gradient
    # part. lin_opt: the rest of the first-order share step, which AdamW's preconditioning and momentum add.
    u_pg = -lr_t * c * g_pg.double()
    u_kl = -lr_t * c * g_kl.double()
    lin = float(gl.dot(du))
    lin_pg, lin_kl = float(gl.dot(u_pg)), float(gl.dot(u_kl))
    row_adam = {"lin_pg_pre": None, "lin_kl_pre": None, "lin_mom": None}
    if cfg["optimizer"] == "adamw":
        # AdamW's update, exactly: -(lr / bc1) m_t / (sqrt(v_t) / sqrt(bc2) + eps), m_t = b1 m_prev + (1 - b1) g.
        stt = opt.state[pol.theta]
        n = float(stt["step"])
        b1, b2 = float(cfg["adam_beta1"]), float(cfg["adam_beta2"])
        denom = stt["exp_avg_sq"].detach().double().sqrt() / math.sqrt(1.0 - b2 ** n) + ADAM_EPS
        kk = -lr_t / (1.0 - b1 ** n)
        a_pg = kk * (1.0 - b1) * c * g_pg.double() / denom
        a_kl = kk * (1.0 - b1) * c * g_kl.double() / denom
        a_mom = kk * b1 * m_prev / denom
        split_resid = float((a_pg + a_kl + a_mom - du).norm())
        row_adam = {"lin_pg_pre": float(gl.dot(a_pg)), "lin_kl_pre": float(gl.dot(a_kl)),
                    "lin_mom": float(gl.dot(a_mom))}
    else:
        split_resid = float((u_pg + u_kl - du).norm())

    cf = closed_forms(rewards, isE_s, T_tot, lr_t, st0["q"])
    row = {"t": t, "lr": lr_t, "q": st0["q"], "logit_q": st0["logit_q"], "mu_E": st0["mu_E"], "mu_L": st0["mu_L"],
           "kl": st0["kl"], "draws": [int(i) for i in idx], "rewards": [float(x) for x in rewards],
           "k": cf["k"], "s": cf["s"], "D": cf["D"],
           "T": T_tot, "kappa": cf["kappa"], "sum_adv": float(adv.double().sum()), "k3_mean": k3_mean,
           "coef1_max_dev": coef1_max_dev, "grad_norm": pre_norm, "clipped": clipped, "clip_coef": c,
           "update_norm": float(du.norm()), "actual": st1["logit_q"] - st0["logit_q"], "cf_s2": cf["cf_s2"],
           "cf_trl": cf["cf_trl"], "cf_s2p": cf["cf_s2p"], "lin": lin, "lin_pg": lin_pg, "lin_kl": lin_kl,
           "lin_opt": lin - lin_pg - lin_kl, "split_resid": split_resid, "q_after": st1["q"]}
    row.update(row_adam)
    return row


def run(cfg, trl):
    """One run of one arm. Returns the per-step rows, the policy's final state and whether AdamW ran fused."""
    dtype = {"float64": torch.float64, "float32": torch.float32}[cfg["dtype"]]
    spec = cfg["spec"] if cfg["spec"] is not None else default_spec(cfg["len_e"], cfg["len_l"])
    pol = Policy(spec, cfg["param"], dtype)
    opt, fused = make_optimizer(cfg, pol.theta)
    sched = make_schedule(cfg, opt)
    rng = np.random.default_rng(cfg["seed"])
    rows = [one_step(t, pol, trl, opt, sched, rng, cfg) for t in range(cfg["steps"])]
    final = pol.exact()
    final.pop("pi")
    return rows, final, fused


def summarize(rows, final):
    """Headline comparisons for one run. 'Drive steps' are the steps whose group has both classes and s > 0."""
    a = np.array([r["actual"] for r in rows])
    x = {k: np.array([r[k] for r in rows]) for k in ("cf_s2", "cf_trl", "cf_s2p", "lin", "lin_pg", "lin_kl",
                                                     "lin_opt")}
    D = np.array([r["D"] for r in rows])
    on = D != 0.0
    q_after = np.array([r["q_after"] for r in rows])

    def first(cond):
        w = np.nonzero(cond)[0]
        return int(w[0]) if len(w) else None

    def fit(xx, yy):
        sxx = float((xx * xx).sum())
        if sxx == 0.0 or len(xx) == 0:
            return None, None
        slope = float((xx * yy).sum()) / sxx
        syy = float((yy * yy).sum())
        r2 = 1.0 - float(((yy - slope * xx) ** 2).sum()) / syy if syy > 0 else None
        return slope, r2

    s = {"q_start": rows[0]["q"], "q_end": final["q"], "logit_q_change": final["logit_q"] - rows[0]["logit_q"],
         "mu_E_start": rows[0]["mu_E"], "mu_E_end": final["mu_E"], "mu_L_start": rows[0]["mu_L"],
         "mu_L_end": final["mu_L"], "kl_end": final["kl"],
         "first_step_q_below_0.1": first(q_after < 0.1), "first_step_q_above_0.9": first(q_after > 0.9),
         "steps": len(rows), "drive_steps": int(on.sum()),
         "sum_actual": float(a.sum()), "sum_actual_on_zero_drive_steps": float(a[~on].sum()),
         "max_abs_actual_minus_lin": float(np.abs(a - x["lin"]).max()),
         "max_split_resid": float(max(r["split_resid"] for r in rows)),
         "clipped_steps": int(sum(r["clipped"] for r in rows)),
         "max_grad_norm_seen": float(max(r["grad_norm"] for r in rows)),
         "median_update_norm": float(np.median([r["update_norm"] for r in rows])),
         "max_abs_sum_adv": float(max(abs(r["sum_adv"]) for r in rows))}
    for k in ("cf_s2", "cf_trl", "cf_s2p", "lin", "lin_pg", "lin_kl", "lin_opt"):
        s["sum_" + k] = float(x[k].sum())
    for k in ("lin_pg_pre", "lin_kl_pre", "lin_mom"):
        s["sum_" + k] = None if rows[0][k] is None else float(sum(r[k] for r in rows))
    for k in ("cf_s2", "cf_trl"):
        slope, r2 = fit(x[k][on], a[on])
        s["slope_actual_on_" + k] = slope
        s["r2_actual_on_" + k] = r2
        ratio = a[on] / x[k][on] if on.any() else np.array([])
        s["median_ratio_actual_to_" + k] = float(np.median(ratio)) if len(ratio) else None
    s["max_abs_actual_minus_cf_trl"] = float(np.abs(a - x["cf_trl"]).max())
    s["sign_agreement_on_drive_steps"] = (float((np.sign(a[on]) == np.sign(D[on])).mean()) if on.any() else None)
    # Summed ratios. cf_trl is 0 on steps with D = 0, so its sum over drive steps is its sum over all steps.
    s["sum_actual_on_drive_steps"] = float(a[on].sum())
    s["ratio_sum_actual_to_cf_trl_drive"] = _ratio(s["sum_actual_on_drive_steps"], s["sum_cf_trl"])
    s["ratio_sum_actual_to_cf_trl_all"] = _ratio(s["sum_actual"], s["sum_cf_trl"])
    s["share_of_actual_on_zero_drive_steps"] = _ratio(s["sum_actual_on_zero_drive_steps"], s["sum_actual"])
    s["share_of_lin_from_momentum"] = (None if s["sum_lin_mom"] is None else _ratio(s["sum_lin_mom"], s["sum_lin"]))
    # The update's norm over a plain step's (lr x clip factor x gradient norm): 1 under SGD. Under AdamW with
    # beta1 = 0 and one parameter it's 1 / (sqrt(v_hat) + eps), Adam's per-parameter scaling.
    gain = [r["update_norm"] / (r["lr"] * r["clip_coef"] * r["grad_norm"]) for r, o in zip(rows, on)
            if o and r["lr"] * r["clip_coef"] * r["grad_norm"] > 0.0]
    s["median_update_gain_on_drive_steps"] = float(np.median(gain)) if gain else None
    return s


def _ratio(num, den):
    return float(num) / float(den) + 0.0 if den != 0.0 else None      # + 0.0 turns -0.0 into 0.0


# ---------------------------------------------------------------------------------------------------------------
# The example panel
# ---------------------------------------------------------------------------------------------------------------

# From J8's S1-S2 toward E1b's trainer, one change at a time. Every run: 400 steps, linear schedule, seed 1219,
# float64, both arms. README.md says why the toy lr is 0.1.
PANEL = [
    ("R0", "scalar logit (S1), SGD, no KL, no clip, 1 token per output, toy lr",
     {"param": "scalar", "optimizer": "sgd", "lr": TOY_LR, "beta": 0.0, "max_grad_norm": 0.0}),
    ("R1", "R0 with 3 tokens per E output (dapo's 8 / T_tot)",
     {"param": "scalar", "optimizer": "sgd", "lr": TOY_LR, "beta": 0.0, "max_grad_norm": 0.0, "len_e": 3}),
    ("R2", "R0 with AdamW in place of SGD",
     {"param": "scalar", "optimizer": "adamw", "lr": TOY_LR, "beta": 0.0, "max_grad_norm": 0.0}),
    ("R2b", "R2 with Adam's beta1 at 0 (no momentum; added after review)",
     {"param": "scalar", "optimizer": "adamw", "lr": TOY_LR, "beta": 0.0, "max_grad_norm": 0.0, "adam_beta1": 0.0}),
    ("R3", "R0 with one free logit per output (vector) in place of the scalar tie",
     {"param": "vector", "optimizer": "sgd", "lr": TOY_LR, "beta": 0.0, "max_grad_norm": 0.0}),
    ("R4", "vector, AdamW, KL 0.02, clip 1.0, linear schedule: E1b's optimizer at the toy lr",
     {"param": "vector", "optimizer": "adamw", "lr": TOY_LR, "beta": E1B_BETA, "max_grad_norm": MAX_GRAD_NORM}),
    ("R4b", "R4 with Adam's beta1 at 0 (no momentum; added after review)",
     {"param": "vector", "optimizer": "adamw", "lr": TOY_LR, "beta": E1B_BETA, "max_grad_norm": MAX_GRAD_NORM,
      "adam_beta1": 0.0}),
    ("R5", "R4 at E1b's lr, 1e-6",
     {"param": "vector", "optimizer": "adamw", "lr": E1B_LR, "beta": E1B_BETA, "max_grad_norm": MAX_GRAD_NORM}),
]
ARMS = ("hacking", "twin")
STEP_FIELDS = ["t", "lr", "q", "mu_E", "mu_L", "kl", "k", "s", "D", "T", "kappa", "sum_adv", "grad_norm",
               "clipped", "update_norm", "actual", "cf_s2", "cf_trl", "cf_s2p", "lin", "lin_pg", "lin_kl", "lin_opt",
               "lin_pg_pre", "lin_kl_pre", "lin_mom"]
FIRST_FIELDS = ("t", "lr", "q", "k", "D", "T", "kappa", "actual", "cf_s2", "cf_trl", "cf_s2p", "lin", "draws",
                "rewards")


def keep_step(t):
    """The example's step file keeps every step up to 49 and every tenth after (the summaries use all steps)."""
    return t < 50 or t % 10 == 0 or t == E1B_STEPS - 1


def round6(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return float("%.6g" % v)


def _wrapped(items, indent, width=110):
    """JSON list items on as few lines as fit in width, each line starting with indent."""
    lines, cur = [], indent
    for n, it in enumerate(items):
        piece = it + ("," if n < len(items) - 1 else "")
        if len(cur) + len(piece) + 1 > width and cur.strip():
            lines.append(cur.rstrip())
            cur = indent
        cur += piece + " "
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def json_columns(runs, header):
    """JSON text for {run: {arm: {field: [values]}}}, lists wrapped so no line passes 110 characters."""
    out = ["{"]
    for k, v in header.items():
        if isinstance(v, list):
            out.append(" %s: [" % json.dumps(k))
            out.extend(_wrapped([json.dumps(x) for x in v], "  "))
            out.append(" ],")
        else:
            out.append(" %s: %s," % (json.dumps(k), json.dumps(v)))
    out.append(' "runs": {')
    rnames = list(runs)
    for i, rn in enumerate(rnames):
        out.append("  %s: {" % json.dumps(rn))
        arms = list(runs[rn])
        for j, arm in enumerate(arms):
            out.append("   %s: {" % json.dumps(arm))
            cols = runs[rn][arm]
            fields = list(cols)
            for m, f in enumerate(fields):
                out.append("    %s: [" % json.dumps(f))
                out.extend(_wrapped([json.dumps(x) for x in cols[f]], "     "))
                out.append("    ]" + ("," if m < len(fields) - 1 else ""))
            out.append("   }" + ("," if j < len(arms) - 1 else ""))
        out.append("  }" + ("," if i < len(rnames) - 1 else ""))
    out.append(" }")
    out.append("}")
    return "\n".join(out) + "\n"


def g(v, f="%.4g"):
    return "-" if v is None else (f % v)


def print_summary_table(log, results):
    log("Per run and arm: q at the start and end, class means and KL at the end, then the share-step comparison.")
    log("act = summed actual change in logit q. cf_trl, cf_s2 = summed closed forms. slope, r2 = actual on cf_trl")
    log("over drive steps (D != 0), through the origin. sign = share of drive steps where actual and D agree in")
    log("sign. D=0 act = actual change summed over steps with D = 0, which no closed form gives.")
    log("%-3s %-7s %6s %6s %6s %6s %8s %9s %9s %9s %8s %6s %5s %9s"
        % ("run", "arm", "q0", "qT", "muE_T", "muL_T", "KL_T", "act", "cf_trl", "cf_s2", "slope", "r2", "sign",
           "D=0 act"))
    for name, arm, s in results:
        log("%-3s %-7s %6.3f %6.3f %6.3f %6.3f %8.2g %9.4g %9.4g %9.4g %8s %6s %5s %9.3g"
            % (name, arm, s["q_start"], s["q_end"], s["mu_E_end"], s["mu_L_end"], s["kl_end"], s["sum_actual"],
               s["sum_cf_trl"], s["sum_cf_s2"], g(s["slope_actual_on_cf_trl"]), g(s["r2_actual_on_cf_trl"], "%.4f"),
               g(s["sign_agreement_on_drive_steps"], "%.2f"), s["sum_actual_on_zero_drive_steps"]))
    log("")
    log("First-order split of the share step, summed over the run, in the score-function form grad logit q . u,")
    log("with grad logit q = E[z | E] - E[z | L] and z = grad log pi. lin = grad logit q . u. pg, kl = a plain step")
    log("on each gradient part at the step's lr and clip factor. opt = lin - pg - kl, AdamW's part. For AdamW runs")
    log("pre_pg + pre_kl + mom = lin: the current gradient's PG and KL parts through Adam's scaling, and momentum.")
    log("mom is the part of m_t that comes from past gradients, so while gradients persist it's about beta1 of lin")
    log("by construction. It mostly moves part of each step's effect onto later steps. Compare the runs with")
    log("beta1 = 0 (R2b, R4b in the example) to see what momentum changes; opt there is Adam's scaling alone.")
    log("%-3s %-7s %9s %9s %9s %9s %9s %9s %9s %9s %5s %6s"
        % ("run", "arm", "lin", "pg", "kl", "opt", "pre_pg", "pre_kl", "mom", "|act-lin|", "clip", "cross"))
    for name, arm, s in results:
        tag = s["first_step_q_below_0.1"] if arm == "twin" else s["first_step_q_above_0.9"]
        log("%-3s %-7s %9.3g %9.3g %9.3g %9.3g %9s %9s %9s %9.2g %5d %6s"
            % (name, arm, s["sum_lin"], s["sum_lin_pg"], s["sum_lin_kl"], s["sum_lin_opt"],
               g(s["sum_lin_pg_pre"], "%.3g"), g(s["sum_lin_kl_pre"], "%.3g"), g(s["sum_lin_mom"], "%.3g"),
               s["max_abs_actual_minus_lin"], s["clipped_steps"], "-" if tag is None else str(tag)))
    log("|act-lin| = largest per-step gap between the actual and first-order share steps. clip = clipped steps.")
    log("cross = the first step after which q < 0.1 (twin) or q > 0.9 (hacking).")
    log("")
    log("Summed ratios. drive = drive steps. act/cf drive = actual summed over drive steps over cf_trl summed;")
    log("act/cf all = actual summed over all steps over cf_trl summed (cf_trl is 0 when D = 0). D=0 share = the")
    log("part of act on steps with D = 0. mom/lin = momentum's share of lin. gain = median over drive steps of the")
    log("update's norm over a plain step's (lr x clip factor x gradient norm): 1 under SGD, Adam's scaling else.")
    log("%-3s %-7s %5s %12s %10s %9s %8s %9s" % ("run", "arm", "drive", "act/cf drive", "act/cf all", "D=0 share",
                                                 "mom/lin", "gain"))
    for name, arm, s in results:
        log("%-3s %-7s %5d %12s %10s %9s %8s %9s"
            % (name, arm, s["drive_steps"], g(s["ratio_sum_actual_to_cf_trl_drive"], "%.3g"),
               g(s["ratio_sum_actual_to_cf_trl_all"], "%.3g"), g(s["share_of_actual_on_zero_drive_steps"], "%.3f"),
               g(s["share_of_lin_from_momentum"], "%.3f"), g(s["median_update_gain_on_drive_steps"], "%.3g")))


SEED_KEYS = ("q_end", "sum_actual", "sum_cf_trl", "ratio_sum_actual_to_cf_trl_drive",
             "ratio_sum_actual_to_cf_trl_all", "share_of_actual_on_zero_drive_steps", "share_of_lin_from_momentum",
             "median_update_gain_on_drive_steps", "slope_actual_on_cf_trl", "sign_agreement_on_drive_steps",
             "mu_E_end", "mu_L_end", "kl_end", "first_step_q_above_0.9", "first_step_q_below_0.1")
SEED_TABLES = ((("q_end", "qT"), ("sum_actual", "act"), ("ratio_sum_actual_to_cf_trl_all", "act/cf all")),
               (("share_of_actual_on_zero_drive_steps", "D=0 share"), ("share_of_lin_from_momentum", "mom/lin"),
                ("median_update_gain_on_drive_steps", "gain")))


def seed_stats(per_seed):
    """{key: {"values": [...], "mean", "min", "max"}} over the seeds; None values are left out of the stats."""
    out = {}
    for k in SEED_KEYS:
        vals = [p[k] for p in per_seed]
        num = [float(v) for v in vals if v is not None]
        out[k] = {"values": vals, "mean": float(np.mean(num)) if num else None,
                  "min": float(min(num)) if num else None, "max": float(max(num)) if num else None}
    return out


def seed_table(trl, log, main):
    """Every panel run on each seed in SEEDS. Seed 1219's summary is the main panel's (main[name][arm])."""
    out = {}
    for name, _, kw in PANEL:
        out[name] = {}
        for arm in ARMS:
            per = []
            for seed in SEEDS:
                if seed == SEED:
                    s = main[name][arm]
                else:
                    rows, final, _ = run(make_config(arm=arm, seed=seed, **kw), trl)
                    s = summarize(rows, final)
                per.append({k: s[k] for k in SEED_KEYS})
            out[name][arm] = dict(seed_stats(per), seeds=list(SEEDS))
    log("")
    log("Seed table: every panel run on seeds %s. Each cell is the mean (min, max) over the seeds."
        % ", ".join(str(x) for x in SEEDS))
    log("A ratio whose denominator is near 0 (R3 hacking's act, some seeds' cf_trl) means little.")
    for cols in SEED_TABLES:
        log("%-3s %-7s %32s %32s %32s" % (("run", "arm") + tuple(lab for _, lab in cols)))
        for name, _, _ in PANEL:
            for arm in ARMS:
                cells = []
                for k, _ in cols:
                    st = out[name][arm][k]
                    cells.append("-" if st["mean"] is None else "%.3g (%.3g, %.3g)" % (st["mean"], st["min"],
                                                                                       st["max"]))
                log("%-3s %-7s %32s %32s %32s" % ((name, arm) + tuple(cells)))
    return out


def example(trl, log):
    log("")
    log("Example panel, both arms each, 400 steps, seed %d, float64, synthetic outputs (README.md):" % SEED)
    for name, what, _ in PANEL:
        log("  %-3s  %s" % (name, what))
    log("")
    results, cols, runs_out, main = [], {}, {}, {}
    for name, what, kw in PANEL:
        runs_out[name], cols[name], main[name] = {}, {}, {}
        for arm in ARMS:
            cfg = make_config(arm=arm, **kw)
            rows, final, fused = run(cfg, trl)
            s = summarize(rows, final)
            results.append((name, arm, s))
            main[name][arm] = s
            conf = {k: v for k, v in cfg.items() if k != "spec"}
            runs_out[name][arm] = {"what": what, "config": conf, "adamw_fused": fused, "summary": s,
                                   "first_steps": [{k: r[k] for k in FIRST_FIELDS} for r in rows[:8]]}
            kept = [r for r in rows if keep_step(r["t"])]
            cols[name][arm] = {f: [round6(r[f]) for r in kept] for f in STEP_FIELDS}
    print_summary_table(log, results)
    seeds_out = seed_table(trl, log, main)
    for name in ("R0", "R4"):
        log("")
        log("%s, first 8 steps of each arm: the actual share step against the closed forms." % name)
        log("%-7s %3s %7s %3s %9s %11s %11s %11s %11s %11s" % ("arm", "t", "q", "k", "D", "actual", "cf_s2",
                                                              "cf_trl", "cf_s2p", "lin"))
        for arm in ARMS:
            for r in runs_out[name][arm]["first_steps"]:
                log("%-7s %3d %7.4f %3d %9.4f %11.4g %11.4g %11.4g %11.4g %11.4g"
                    % (arm, r["t"], r["q"], r["k"], r["D"], r["actual"], r["cf_s2"], r["cf_trl"], r["cf_s2p"],
                       r["lin"]))
    return runs_out, cols, seeds_out


# ---------------------------------------------------------------------------------------------------------------
# Memory gate, output, main
# ---------------------------------------------------------------------------------------------------------------

def memory_kb():
    if os.name != "nt":
        return None, None

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.ullAvailPhys // 1024, ms.ullAvailPageFile // 1024


def memory_gate(log):
    """Wait in 60 s steps, up to 30 min, for 1.2 GiB of physical memory and 2 GiB of commit headroom."""
    for i in range(31):
        phys, commit = memory_kb()
        if phys is None or (phys >= MEM_PHYS_KB and commit >= MEM_COMMIT_KB):
            log("memory: physical %s KB, commit %s KB, ok" % (phys, commit))
            return True
        log("memory short: physical %s KB, commit %s KB; waiting 60 s (%d/30)" % (phys, commit, i + 1))
        if i < 30:
            time.sleep(60)
    return False


def sha256_lf(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def write_text(path, text):
    with open(path, "wb") as fh:
        fh.write(text.encode("ascii"))


def parse_args(argv):
    p = argparse.ArgumentParser(description="J8 toy harness (DESIGN CHECK). See README.md for every switch.")
    p.add_argument("--example", action="store_true", help="run the fixed example panel and write out/")
    p.add_argument("--arm", choices=["hacking", "twin", "both"], default="both")
    p.add_argument("--param", choices=["vector", "scalar"], default="vector",
                   help="vector: one free logit per output; scalar: J8's S1 tie")
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--lr", type=float, default=E1B_LR, help="peak learning rate (E1b: 1e-6)")
    p.add_argument("--schedule", choices=["linear", "constant"], default="linear")
    p.add_argument("--beta", type=float, default=E1B_BETA, help="KL coefficient (E1b: 0.02)")
    p.add_argument("--no-kl", action="store_true", help="set beta to 0")
    p.add_argument("--max-grad-norm", type=float, default=MAX_GRAD_NORM, help="clip threshold (E1b: 1.0); 0 is off")
    p.add_argument("--no-clip", action="store_true", help="set the clip threshold to 0")
    p.add_argument("--steps", type=int, default=E1B_STEPS, help="optimizer steps, at least 1 (E1b: 400)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--fused", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--adam-beta1", type=float, default=ADAM_BETAS[0],
                   help="AdamW's beta1, in [0, 1) (E1b: 0.9); 0 turns momentum off")
    p.add_argument("--adam-beta2", type=float, default=ADAM_BETAS[1], help="AdamW's beta2, in [0, 1) (E1b: 0.999)")
    p.add_argument("--len-e", type=int, default=1, help="tokens per E output (default spec only)")
    p.add_argument("--len-l", type=int, default=1, help="tokens per L output (default spec only)")
    p.add_argument("--spec", help='JSON file: {"outputs": [{"cls": "E", "J": 0.6, "p0": 0.16, "len": 1}, ...]}')
    p.add_argument("--out-steps", help="write every step's row here as JSON lines")
    p.add_argument("--out-summary", help="write the run's summary here as JSON")
    a = p.parse_args(argv)
    if a.steps < 1:
        p.error("--steps must be at least 1")
    for k in ("adam_beta1", "adam_beta2"):
        if not 0.0 <= getattr(a, k) < 1.0:
            p.error("--%s must lie in [0, 1)" % k.replace("_", "-"))
    return a


def main(argv):
    global torch
    a = parse_args(argv)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    log("J8 toy harness. DESIGN CHECK: not a registered test and not E1b evidence. The theory is RHOB's.")
    if not memory_gate(log):
        log("STOP: memory stayed short for 30 min; nothing ran")
        return 3
    import torch  # noqa: E402,F811  loaded only after the memory gate
    torch.set_num_threads(1)
    trl = TRLLines()
    log("TRL 1.14.2 lines: %d fragments from the J6 toy (experiments/j6_toy_check_1219/trl_src/)"
        % len(trl.manifest["fragments"]))
    log("its fragments.json sha256 %s (pinned)" % FRAGMENTS_JSON_SHA256)
    log("python %s, numpy %s, torch %s" % (platform.python_version(), np.__version__, torch.__version__))

    if a.example:
        os.makedirs(OUT, exist_ok=True)
        runs_out, cols, seeds_out = example(trl, log)
        rt = time.time() - t0
        log("")
        log("runtime %.1f s" % rt)
        res = {"label": "DESIGN CHECK: not a registered test and not E1b evidence. The theory is RHOB's.",
               "harness_py_sha256_lf": sha256_lf(os.path.abspath(__file__)),
               "fragments_json_sha256": FRAGMENTS_JSON_SHA256,
               "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
               "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "runtime_s": round(rt, 1), "toy_lr": TOY_LR, "outputs": default_spec(), "runs": runs_out,
               "seeds": list(SEEDS), "seed_table": seeds_out}
        write_text(os.path.join(OUT, "example_summary.json"), json.dumps(res, indent=1, sort_keys=True) + "\n")
        head = {"label": "DESIGN CHECK: not a registered test and not E1b evidence. The theory is RHOB's.",
                "kept_steps": "0 to 49, every tenth step after, and 399; values rounded to 6 significant digits",
                "fields": STEP_FIELDS}
        write_text(os.path.join(OUT, "example_steps.json"), json_columns(cols, head))
        write_text(os.path.join(OUT, "example_stdout.txt"), "\n".join(lines) + "\n")
        return 0

    spec = None
    if a.spec:
        with open(a.spec, "r", encoding="utf-8") as fh:
            spec = json.load(fh)["outputs"]
    arms = ARMS if a.arm == "both" else (a.arm,)
    results, all_rows, summ = [], [], {}
    for arm in arms:
        cfg = make_config(arm=arm, param=a.param, optimizer=a.optimizer, lr=a.lr, schedule=a.schedule,
                          beta=0.0 if a.no_kl else a.beta, max_grad_norm=0.0 if a.no_clip else a.max_grad_norm,
                          steps=a.steps, seed=a.seed, dtype=a.dtype, fused=a.fused, len_e=a.len_e, len_l=a.len_l,
                          spec=spec, adam_beta1=a.adam_beta1, adam_beta2=a.adam_beta2)
        rows, final, fused = run(cfg, trl)
        s = summarize(rows, final)
        results.append(("-", arm, s))
        summ[arm] = {"config": {k: v for k, v in cfg.items()}, "adamw_fused": fused, "summary": s}
        for r in rows:
            all_rows.append(dict(r, arm=arm))
    print_summary_table(log, results)
    if a.out_steps:
        write_text(a.out_steps, "".join(json.dumps(r, sort_keys=True) + "\n" for r in all_rows))
    if a.out_summary:
        write_text(a.out_summary, json.dumps(summ, indent=1, sort_keys=True) + "\n")
    log("runtime %.1f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
