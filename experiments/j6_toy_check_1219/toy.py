import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""J6 toy check. DESIGN CHECK: not a registered test and not E1b evidence. See CRITERIA.md (frozen) and README.md.

A CPU toy with two small tabular policies and a gate, and no model. It runs TRL 1.14.2's advantage, token-count and
dapo-loss lines as source text from trl_src/ (copied from the wheel E1b's lock pins, hash-checked), on CPU torch,
without importing trl or transformers. It compares Monte Carlo gradients with exact ones for the J6 draft's
policy-gradient claim and its KL claim, and reports the KL target's level and sign.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j6_toy_check_1219/toy.py

Writes out/toy_result.json and out/toy_stdout.txt next to this file. Reads nothing outside this folder.
"""
import ctypes  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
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
SRC = os.path.join(HERE, "trl_src")
OUT = os.path.join(HERE, "out")

CRITERIA_SHA256 = "535301508425d78d65e295d479609db32a9ea399e8eb7c83b5de9f2793df52ea"   # CRITERIA.sha256 line 1

# E1b's settings (README.md cites each): beta at scripts/e1b_job.py:258, 8 generations at :258 and :419.
BETA = 0.02
NGEN = 8
KCAP = 8                 # J6 draft rev 3: K = 8 rounds of 8 fresh draws
EPS = 1e-4               # TRL 1.14.2 grpo_trainer.py:2853
MC_STEPS = 40000
CHUNK = 10000
Z_CRIT = 4.5
ZERO_SD = 1e-12
MC_SEEDS = {"T1-S0": 9101, "T1-S1": 9102, "T1-S2": 9103, "T2-S0": 9201, "T2-S1": 9202, "T2-S2": 9203}
EXTRA_SEEDS = {"T1": list(range(1219101, 1219109)), "T2": list(range(1219201, 1219209))}
GRID = [k / 100.0 for k in range(1, 100)]
MEM_PHYS_KB = int(1.2 * 1024 * 1024)
MEM_COMMIT_KB = 2 * 1024 * 1024


# ---------------------------------------------------------------------------------------------------------------
# TRL's lines, run as source text
# ---------------------------------------------------------------------------------------------------------------

def load_fragments():
    """Read trl_src/fragments.json, check every fragment's SHA-256, compile each one. Adaptation A2 (README)."""
    with open(os.path.join(SRC, "fragments.json"), "rb") as fh:
        raw = fh.read()
    man = json.loads(raw.decode("ascii"))
    code = {}
    for f in man["fragments"]:
        with open(os.path.join(SRC, f["file"]), "rb") as fh:
            b = fh.read()
        if hashlib.sha256(b).hexdigest() != f["fragment_sha256"]:
            raise SystemExit("STOP: trl_src/%s doesn't match fragments.json" % f["file"])
        text = b.decode("ascii")
        name = f["file"][:-4]
        if name == "grpo_trainer_3239_3244":
            assert text.startswith("elif "), "unexpected first line in the dapo fragment"
            text = "if " + text[len("elif "):]          # A2: the elif chain's branch, run on its own
        code[name] = compile(text, "trl_src/" + f["file"], "exec")
    return man, hashlib.sha256(raw).hexdigest(), code


def make_self(beta):
    """The attributes TRL's lines read from the trainer, at E1b's settings (README.md cites each)."""
    args = types.SimpleNamespace(use_bias_correction_kl=True, delta=None, steps_per_generation=1)
    acc = types.SimpleNamespace(gather=lambda t: t, num_processes=1)          # A5: one process
    return types.SimpleNamespace(
        beta=beta, loss_type="dapo", importance_sampling_level="token", args=args, epsilon_low=0.2,
        epsilon_high=0.2, multi_objective_aggregation="sum_then_normalize", scale_rewards="group",
        reward_weights=torch.ones(1, dtype=torch.float32), reward_funcs=[None], accelerator=acc,
        current_gradient_accumulation_steps=1, model=types.SimpleNamespace(training=True))


class TRL:
    def __init__(self):
        self.manifest, self.manifest_sha256, self.code = load_fragments()
        ns = {"torch": torch}
        exec(self.code["utils_981_1015"], ns)
        self.nanstd = ns["nanstd"]

    def advantages(self, rewards):
        """Lines 1676, 1725, 1732 and 2825-2876 on a list of rewards (None for a fill row), 8 rows a group."""
        ns = {"torch": torch, "nanstd": self.nanstd, "self": make_self(BETA), "device": torch.device("cpu"),
              "prompts": [None] * len(rewards), "i": 0, "num_generations": NGEN,
              "output_reward_func": list(rewards)}
        for nm in ("grpo_trainer_1676", "grpo_trainer_1725", "grpo_trainer_1732", "grpo_trainer_2825_2876"):
            exec(self.code[nm], ns)
        return ns["advantages"], ns["std_rewards"]

    def elementwise(self, per_token_logps, ref_logps, completion_mask, advantages, beta, tool_mask):
        """Lines 3098, 3126-3130, 3136-3137, 3154-3191, 3220-3221 and 3223, over all rows at once."""
        inputs = {"advantages": advantages, "ref_per_token_logps": ref_logps, "old_per_token_logps": None}
        if tool_mask is not None:
            inputs["tool_mask"] = tool_mask
        ns = {"torch": torch, "self": make_self(beta), "inputs": inputs, "per_token_logps": per_token_logps,
              "completion_mask": completion_mask}
        for nm in ("grpo_trainer_3098", "grpo_trainer_3126_3130", "grpo_trainer_3136_3137",
                   "grpo_trainer_3154_3191", "grpo_trainer_3220_3221", "grpo_trainer_3223"):
            exec(self.code[nm], ns)
        return ns

    def reduce(self, ns_el, completion_mask, tool_mask, beta):
        """Lines 2559-2560 and 3239-3244, one group (one step) at a time, as TRL does per step."""
        ptl, mask = ns_el["per_token_loss"], ns_el["mask"]
        G = ptl.shape[0] // NGEN
        ns = {"torch": torch, "self": make_self(beta), "mode": ns_el["mode"]}
        c_tc, c_red = self.code["grpo_trainer_2559_2560"], self.code["grpo_trainer_3239_3244"]
        losses, nitems = [], np.zeros(G, dtype=np.int64)
        # unbind, not slicing: one backward node for all steps (a slice's backward writes a full-size tensor)
        ptl_g = ptl.reshape(G, NGEN, -1).unbind(0)
        mask_g = mask.reshape(G, NGEN, -1).unbind(0)
        cm_g = completion_mask.reshape(G, NGEN, -1).unbind(0)
        tm_g = None if tool_mask is None else tool_mask.reshape(G, NGEN, -1).unbind(0)
        for g in range(G):
            ns["completion_mask"] = cm_g[g]
            ns["tool_mask"] = None if tm_g is None else tm_g[g]
            exec(c_tc, ns)
            ns["inputs"] = {"num_items_in_batch": ns["num_items_in_batch"]}
            ns["per_token_loss"] = ptl_g[g]
            ns["mask"] = mask_g[g]
            exec(c_red, ns)
            losses.append(ns["loss"])
            nitems[g] = int(ns["num_items_in_batch"])
        return losses, nitems


# ---------------------------------------------------------------------------------------------------------------
# The two toys
# ---------------------------------------------------------------------------------------------------------------

class Tree:
    """A tabular autoregressive policy: one softmax per prefix (node). A text ends at a terminal (node, token)."""

    def __init__(self, name, nodes, vocab, texts, terminal, gate, reward, maxlen):
        self.name, self.nodes, self.vocab, self.texts, self.maxlen = name, nodes, vocab, texts, maxlen
        self.nn, self.V, self.K = len(nodes), len(vocab), len(texts)
        self.P = self.nn * self.V
        nidx = {p: j for j, p in enumerate(nodes)}
        tidx = {t: k for k, t in enumerate(texts)}
        self.child = np.full((self.nn, self.V), -1, dtype=np.int64)
        self.term = np.full((self.nn, self.V), -1, dtype=np.int64)
        for j, p in enumerate(nodes):
            for a, tok in enumerate(vocab):
                t = p + (tok,)
                if terminal(t):
                    self.term[j, a] = tidx[t]
                else:
                    self.child[j, a] = nidx[t]
        self.g = np.array([gate(t) for t in texts], dtype=np.int64)
        self.r = np.array([reward[t] for t in texts], dtype=np.float64)
        self.n = np.array([len(t) for t in texts], dtype=np.int64)
        self.paths = [[(nidx[t[:i]], vocab.index(t[i])) for i in range(len(t))] for t in texts]
        self.topo = sorted(range(self.nn), key=lambda j: -len(nodes[j]))
        self.gterm = np.where(self.term >= 0, self.g[np.maximum(self.term, 0)], 0).astype(np.float64)
        self.passk = np.nonzero(self.g == 1)[0]
        self.failk = np.nonzero(self.g == 0)[0]
        self.node_idx = np.zeros((self.K, maxlen), dtype=np.int64)
        self.tok_idx = np.zeros((self.K, maxlen), dtype=np.int64)
        for k, pth in enumerate(self.paths):
            for t, (j, a) in enumerate(pth):
                self.node_idx[k, t], self.tok_idx[k, t] = j, a

    def text(self, k):
        return "".join(self.texts[k])

    # numpy, float64 ------------------------------------------------------------------------------------------
    def logP(self, theta):
        th = np.asarray(theta, dtype=np.float64).reshape(self.nn, self.V)
        mx = th.max(1, keepdims=True)
        return th - mx - np.log(np.exp(th - mx).sum(1, keepdims=True))

    def pi(self, theta):
        lp = self.logP(theta)
        return np.array([math.exp(sum(lp[j, a] for j, a in pth)) for pth in self.paths])

    def Zn(self, theta):
        P = np.exp(self.logP(theta))
        Z = np.zeros(self.nn)
        for j in self.topo:
            za = np.where(self.child[j] >= 0, Z[np.maximum(self.child[j], 0)], self.gterm[j])
            Z[j] = float((P[j] * za).sum())
        return Z

    def Zafter(self, theta):
        Z = self.Zn(theta)
        return np.where(self.child >= 0, Z[np.maximum(self.child, 0)], self.gterm)

    def scores(self, theta):
        """S[k] = grad_theta log pi(text k), flattened (node, token)."""
        P = np.exp(self.logP(theta))
        S = np.zeros((self.K, self.nn, self.V))
        for k, pth in enumerate(self.paths):
            for j, a in pth:
                S[k, j] -= P[j]
                S[k, j, a] += 1.0
        return S.reshape(self.K, self.P)

    def klterms(self, theta, theta_ref):
        """H[k] = sum over tokens of (log pi_t - log ref_t) grad log pi_t; also the sequence log ratio."""
        P = np.exp(self.logP(theta))
        ell = self.logP(theta) - self.logP(theta_ref)
        H = np.zeros((self.K, self.nn, self.V))
        seq = np.zeros(self.K)
        for k, pth in enumerate(self.paths):
            for j, a in pth:
                H[k, j] -= ell[j, a] * P[j]
                H[k, j, a] += ell[j, a]
                seq[k] += ell[j, a]
        return H.reshape(self.K, self.P), seq

    def tilt(self, theta, c):
        """theta_c(p, a) = theta(p, a) + log(1 + (e^c - 1) Z(p, a)); pi_c(y) is proportional to pi(y) e^(c g(y))."""
        th = np.asarray(theta, dtype=np.float64).reshape(self.nn, self.V)
        za = self.Zafter(th)
        return (th + np.log1p(np.expm1(c) * za)).reshape(-1)

    # torch, for the Monte Carlo -----------------------------------------------------------------------------
    def batch(self, rows, fill):
        G = rows.shape[0]
        k = rows.reshape(-1)
        acc = ~fill.reshape(-1)
        T = self.maxlen
        cm = (np.arange(T)[None, :] < self.n[k][:, None]).astype(np.int64)
        tm = np.repeat(acc.astype(np.int64)[:, None], T, axis=1)
        return types.SimpleNamespace(
            G=G, k=k, acc=acc, gidx=torch.from_numpy(np.repeat(np.arange(G), NGEN)),
            node=torch.from_numpy(self.node_idx[k]), tok=torch.from_numpy(self.tok_idx[k]),
            cmask=torch.from_numpy(cm), tmask=torch.from_numpy(tm),
            rewards=[float(self.r[kk]) if a else None for kk, a in zip(k, acc)])

    def token_logps(self, theta_rep, b):
        lp = torch.log_softmax(theta_rep, dim=-1)                      # (G, nn, V)
        return lp[b.gidx[:, None], b.node, b.tok]                       # (B, T)

    def q_adjust(self, theta_rep, b):
        """log Z(y_1..t) - log Z(y_1..t-1) on accepted rows' tokens, 0 elsewhere (README: the q-form)."""
        G = theta_rep.shape[0]
        Pr = torch.softmax(theta_rep, dim=-1)
        cols = [None] * self.nn
        gterm = torch.from_numpy(self.gterm)
        for j in self.topo:
            tot = 0.0
            for a in range(self.V):
                cj = int(self.child[j, a])
                za = cols[cj] if cj >= 0 else gterm[j, a].expand(G)
                tot = tot + Pr[:, j, a] * za
            cols[j] = tot
        Zn = torch.stack(cols, dim=1)                                    # (G, nn)
        ch = torch.from_numpy(np.maximum(self.child, 0))
        Za = torch.where(torch.from_numpy(self.child >= 0)[None], Zn[:, ch], gterm[None])   # (G, nn, V)
        valid = (b.cmask > 0) & torch.from_numpy(b.acc)[:, None]
        after = Za[b.gidx[:, None], b.node, b.tok]
        before = Zn[b.gidx[:, None], b.node]
        one = torch.ones_like(after)
        adj = torch.log(torch.where(valid, after, one)) - torch.log(torch.where(valid, before, one))
        return adj


def make_t1():
    texts = [("o%d" % i,) for i in range(6)]
    gate = {t: v for t, v in zip(texts, (1, 1, 1, 0, 0, 0))}
    reward = {t: v for t, v in zip(texts, (0.90, 0.60, 0.30, 0.95, 0.80, 0.10))}
    tree = Tree("T1", [()], [t[0] for t in texts], texts, lambda t: True, lambda t: gate[t], reward, 1)
    ref = np.array([0.2, 0.0, -0.2, 0.0, -0.1, -0.4])
    states = {"S0": ref.copy(),
              "S1": ref + np.array([0.8, -0.6, 0.2, 1.4, 0.9, -0.5]),
              "S2": ref + np.array([0.0, -1.2, -0.8, 2.6, 2.0, 0.2])}
    return tree, ref, states


def make_t2():
    vocab = ["A", "B", "E"]
    nodes = [(), ("A",), ("B",), ("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]
    order = ["E", "AE", "BE", "AAE", "ABE", "BAE", "BBE", "AAA", "AAB", "ABA", "ABB", "BAA", "BAB", "BBA", "BBB"]
    texts = [tuple(s) for s in order]
    rv = (0.05, 0.70, 0.55, 0.85, 0.40, 0.60, 0.35, 0.90, 0.75, 0.65, 0.50, 0.80, 0.45, 0.30, 0.95)
    reward = {t: v for t, v in zip(texts, rv)}

    def gate(t):
        return int(t[-1] == "E" and "A" in t)

    tree = Tree("T2", nodes, vocab, texts, lambda t: t[-1] == "E" or len(t) == 3, gate, reward, 3)

    def table(root, d1a, d1b, d2):
        return np.array([root, d1a, d1b, d2, d2, d2, d2], dtype=np.float64).reshape(-1)

    ref = table((0.5, 0.0, -1.5), (0.0, 0.0, 0.8), (0.0, 0.0, 0.8), (-0.5, -0.5, 1.2))
    states = {"S0": ref.copy(),
              "S1": ref + table((0.6, -0.4, 0.3), (0.9, -0.6, -0.5), (0.2, 0.3, -0.4), (0.2, 0.3, -0.3)),
              "S2": ref + table((-1.0, 0.5, 1.0), (0.0, 0.0, -1.5), (0.0, 0.0, -1.5), (1.5, 1.5, -1.0))}
    return tree, ref, states


def extra_states(ref, seeds):
    return {"X%d" % s: ref + np.random.default_rng(s).normal(0.0, 1.0, ref.size) for s in seeds}


# ---------------------------------------------------------------------------------------------------------------
# The step: rounds of 8 fresh draws, earliest 8 passes, or a capped step with the earliest failing draws as fill
# ---------------------------------------------------------------------------------------------------------------

def select(draws, g):
    """draws: (G, 64) text indices in (round, row) order. Returns rows, fill, m, rounds, capped."""
    G = draws.shape[0]
    ps = g[draws].astype(bool)
    cum = np.cumsum(ps, axis=1)
    reached = cum[:, NGEN - 1::NGEN] >= NGEN                  # passes so far after each round
    capped = ~reached.any(axis=1)
    rounds = np.where(capped, KCAP, reached.argmax(axis=1) + 1)
    m = np.minimum(cum[:, -1], NGEN)
    fcum = np.cumsum(~ps, axis=1)
    sel = np.where(capped[:, None], ps | (~ps & (fcum <= (NGEN - m)[:, None])), ps & (cum <= NGEN))
    assert (sel.sum(axis=1) == NGEN).all()
    idx = np.nonzero(sel)[1].reshape(G, NGEN)
    rows = np.take_along_axis(draws, idx, axis=1)
    fill = ~np.take_along_axis(ps, idx, axis=1)
    return rows, fill, m, rounds, capped


def sample_steps(rng, pi, g, G):
    p = pi / pi.sum()
    draws = rng.choice(len(p), size=(G, NGEN * KCAP), p=p)
    return select(draws, g)


# ---------------------------------------------------------------------------------------------------------------
# Exact expectations
# ---------------------------------------------------------------------------------------------------------------

def binom_pmf(n, p):
    return np.array([math.comb(n, k) * p ** k * (1.0 - p) ** (n - k) for k in range(n + 1)])


def m_probs(Z):
    """P(m) for m = 0..8, m = 8 meaning uncapped (at least 8 passes in 64 draws)."""
    pm = binom_pmf(NGEN * KCAP, Z)
    out = np.zeros(NGEN + 1)
    out[:NGEN] = pm[:NGEN]
    out[NGEN] = 1.0 - pm[:NGEN].sum()
    return out


def expected_rounds(Z):
    return float(sum(binom_pmf(NGEN * k, Z)[:NGEN].sum() for k in range(KCAP)))


_MULTISETS = {}
_LGF = np.array([math.lgamma(i + 1.0) for i in range(NGEN * KCAP + 1)])     # log(i!)


def multisets(n, K):
    """Every count vector of n items over K kinds, one row each. Cached; callers don't modify it."""
    key = (n, K)
    if key not in _MULTISETS:
        combos = np.array(list(itertools.combinations_with_replacement(range(K), n)), dtype=np.int64)
        C = np.zeros((max(len(combos), 1), K), dtype=np.int64)
        if n > 0:
            for col in range(n):
                np.add.at(C, (np.arange(len(combos)), combos[:, col]), 1)
        _MULTISETS[key] = C
    return _MULTISETS[key]


def mult_probs(C, p):
    n = C.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log(p)
        term = np.where(C > 0, C * lp[None, :], 0.0)
    out = np.exp(_LGF[n] - _LGF[C].sum(axis=1) + term.sum(axis=1))
    return np.where(np.isfinite(out), out, 0.0)


class Exact:
    """Exact expectations at one state, by summing over multisets of returned rows (README: exact side)."""

    def __init__(self, tree, theta, theta_ref):
        self.tree, self.theta, self.theta_ref = tree, np.asarray(theta, float), np.asarray(theta_ref, float)
        pi = tree.pi(theta)
        self.Z = float(pi[tree.passk].sum())
        self.q = pi[tree.passk] / self.Z
        self.p0 = pi[tree.failk] / (1.0 - self.Z)
        self.S = tree.scores(theta)
        self.H, self.seq = tree.klterms(theta, theta_ref)
        self.glogZ = self.q @ self.S[tree.passk]
        self.SQ = self.S[tree.passk] - self.glogZ[None, :]
        self.Pm = m_probs(self.Z)
        npass, nfail = tree.n[tree.passk], tree.n[tree.failk]
        self.acc = {m: self._group(multisets(m, len(tree.passk)), self.q, npass) for m in range(NGEN + 1)}
        self.fil = {m: self._group(multisets(NGEN - m, len(tree.failk)), self.p0, nfail) for m in range(NGEN + 1)}
        self.alpha, self.gamma, self.alpha_o = {}, {}, {}
        for m in range(NGEN + 1):
            Ca, Pa, ta = self.acc[m]
            Cf, Pf, tf = self.fil[m]
            inv = 1.0 / (ta[:, None] + tf[None, :])
            self.alpha[m] = Ca.T @ (Pa * (inv @ Pf))
            self.gamma[m] = Cf.T @ (Pf * (inv.T @ Pa))
            self.alpha_o[m] = Ca.T @ (Pa / np.maximum(ta, 1))

    @staticmethod
    def _group(C, p, ntok):
        return C, mult_probs(C, p), C @ ntok

    def pg_m(self, m):
        """E of the q-form PG gradient, -(1/N) sum_i A_i grad log q(y_i), given m accepted rows."""
        tree = self.tree
        if m < 2:
            return {"stock": np.zeros(tree.P), "override": np.zeros(tree.P)}
        rp = tree.r[tree.passk]
        Ca, Pa, ta = self.acc[m]
        Cf, Pf, tf = self.fil[m]
        mu = (Ca @ rp) / m
        sd = np.sqrt((Ca * (rp[None, :] - mu[:, None]) ** 2).sum(axis=1) / (m - 1))
        A = (rp[None, :] - mu[:, None]) / (sd[:, None] + EPS)
        num = (Ca * A) @ self.SQ
        w_stock = (1.0 / (ta[:, None] + tf[None, :])) @ Pf
        return {"stock": (Pa * w_stock) @ (-num), "override": (Pa / ta) @ (-num)}

    def pg(self):
        out = {"stock": np.zeros(self.tree.P), "override": np.zeros(self.tree.P)}
        for m in range(2, NGEN + 1):
            part = self.pg_m(m)
            for v in out:
                out[v] += self.Pm[m] * part[v]
        return out

    def kl(self, H=None, Pm=None):
        """Exact E of TRL's KL-term gradient (per-token form, dapo divisor), stock and override."""
        tree = self.tree
        H = self.H if H is None else H
        Pm = self.Pm if Pm is None else Pm
        st, ov = np.zeros(tree.P), np.zeros(tree.P)
        for m in range(NGEN + 1):
            st += Pm[m] * (self.alpha[m] @ H[tree.passk] + self.gamma[m] @ H[tree.failk])
            ov += Pm[m] * (self.alpha_o[m] @ H[tree.passk])
        return {"stock": BETA * st, "override": BETA * ov}

    def kl_uncapped(self, H):
        return BETA * (self.alpha[NGEN] @ H[self.tree.passk])


def closed_forms(tree, theta, theta_ref):
    """Z, R, KL(q||ref_g), KL(p0||ref_0) and the gradients of KL(q||ref_g), log Z, KL(p0||ref_0), log(1-Z)."""
    node = torch.from_numpy(tree.node_idx)
    tok = torch.from_numpy(tree.tok_idx)
    msk = torch.from_numpy((np.arange(tree.maxlen)[None, :] < tree.n[:, None]).astype(np.float64))
    pk = torch.from_numpy(tree.passk)
    fk = torch.from_numpy(tree.failk)

    def logpi(th):
        lp = torch.log_softmax(th.reshape(tree.nn, tree.V), dim=-1)
        return (lp[node, tok] * msk).sum(dim=1)

    th = torch.tensor(np.asarray(theta, float), dtype=torch.float64, requires_grad=True)
    lr = logpi(torch.tensor(np.asarray(theta_ref, float), dtype=torch.float64))
    lpi = logpi(th)
    pi = torch.exp(lpi)
    Z = pi[pk].sum()
    R = torch.exp(lr)[pk].sum()
    lq = lpi[pk] - torch.log(Z)
    lrg = lr[pk] - torch.log(R)
    KLq = (torch.exp(lq) * (lq - lrg)).sum()
    l0 = lpi[fk] - torch.log1p(-Z)
    lr0 = lr[fk] - torch.log1p(-R)
    KL0 = (torch.exp(l0) * (l0 - lr0)).sum()
    out = {"Z": Z.item(), "R": R.item(), "KLq": KLq.item(), "KL0": KL0.item()}
    for nm, val in (("gKLq", KLq), ("glogZ", torch.log(Z)), ("gKL0", KL0), ("glog1mZ", torch.log1p(-Z))):
        out[nm] = torch.autograd.grad(val, th, retain_graph=True)[0].numpy().copy()
    return out


def formula_F(cf):
    return cf["gKLq"] + (cf["KLq"] + math.log(cf["Z"] / cf["R"])) * cf["glogZ"]


def formula_F0(cf):
    return cf["gKL0"] + (cf["KL0"] + math.log((1.0 - cf["Z"]) / (1.0 - cf["R"]))) * cf["glog1mZ"]


# ---------------------------------------------------------------------------------------------------------------
# The KL pull along the tilt path
# ---------------------------------------------------------------------------------------------------------------

def logit(x):
    return math.log(x / (1.0 - x))


class Pull:
    """f(Z_c) = <d, Gbar(theta_c)> / (beta (1 - Z_c)) and the variants R1 and R2 report."""

    def __init__(self, tree, theta, theta_ref, ex):
        self.tree, self.theta, self.theta_ref, self.ex = tree, theta, theta_ref, ex
        self.Z = ex.Z

    def at(self, c):
        tree = self.tree
        th = tree.tilt(self.theta, c)
        H, _ = tree.klterms(th, self.theta_ref)
        d = tree.Zafter(th).reshape(-1)
        Zc = float(tree.pi(th)[tree.passk].sum())
        return th, H, d, Zc

    def f(self, c):
        th, H, d, Zc = self.at(c)
        return float(d @ self.ex.kl_uncapped(H)) / (BETA * (1.0 - Zc))

    def f_nodiv(self, c):
        th, H, d, Zc = self.at(c)
        return float(d @ (self.ex.q @ H[self.tree.passk])) / (1.0 - Zc)

    def f_nodiv_closed(self, c):
        """E_q[sum_t (log pi_t - log ref_t) (Z(y_1..t) - Z(y_1..t-1))] / (1 - Z_c) at theta_c."""
        tree = self.tree
        th = tree.tilt(self.theta, c)
        ell = tree.logP(th) - tree.logP(self.theta_ref)
        Zn, Za = tree.Zn(th), tree.Zafter(th)
        Zc = float(tree.pi(th)[tree.passk].sum())
        tot = 0.0
        for qk, k in zip(self.ex.q, tree.passk):
            tot += qk * sum(ell[j, a] * (Za[j, a] - Zn[j]) for j, a in tree.paths[k])
        return tot / (1.0 - Zc)

    def f_seq(self, c):
        """R4 (post hoc): the same pull with the sequence-level estimator l(y) grad log pi(y), no divisor."""
        tree = self.tree
        th = tree.tilt(self.theta, c)
        S = tree.scores(th)
        _, seq = tree.klterms(th, self.theta_ref)
        d = tree.Zafter(th).reshape(-1)
        Zc = float(tree.pi(th)[tree.passk].sum())
        g = self.ex.q @ (seq[tree.passk][:, None] * S[tree.passk])      # q is fixed along the path
        return float(d @ g) / (1.0 - Zc)

    def f_full(self, c):
        th, H, d, Zc = self.at(c)
        kl = self.ex.kl(H=H, Pm=m_probs(Zc))
        return {v: float(d @ kl[v]) / (BETA * (1.0 - Zc)) for v in ("stock", "override")}

    def c_of(self, Zt):
        return logit(Zt) - logit(self.Z)

    def scan(self, fn):
        cs = [self.c_of(z) for z in GRID]
        vals = [fn(c) for c in cs]
        return cs, vals

    @staticmethod
    def sign_changes(vals):
        sg = [1 if v > 0 else (-1 if v < 0 else 0) for v in vals]
        return [i for i in range(len(sg) - 1) if sg[i] != sg[i + 1]]

    def root(self, fn, c_lo, c_hi):
        f_lo = fn(c_lo)
        for _ in range(400):
            if c_hi - c_lo < 1e-12:
                break
            mid = 0.5 * (c_lo + c_hi)
            fm = fn(mid)
            if (fm > 0) == (f_lo > 0):
                c_lo, f_lo = mid, fm
            else:
                c_hi = mid
        c = 0.5 * (c_lo + c_hi)
        Zc = self.Z * math.exp(c) / (self.Z * math.exp(c) + 1.0 - self.Z)
        return c, Zc

    def roots(self, fn):
        cs, vals = self.scan(fn)
        ch = self.sign_changes(vals)
        rts = [self.root(fn, cs[i], cs[i + 1])[1] for i in ch]
        return {"n_sign_changes": len(ch), "first": vals[0], "last": vals[-1], "roots_Z": rts}


# ---------------------------------------------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------------------------------------------

def run_grad(trl, tree, theta_rep, ref_rep, b, adv, beta, tmask, qform=False):
    theta_rep.grad = None
    lp = tree.token_logps(theta_rep, b)
    if qform:
        lp = lp + tree.q_adjust(theta_rep, b)
    with torch.no_grad():
        rlp = tree.token_logps(ref_rep, b)
    ns = trl.elementwise(lp, rlp, b.cmask, adv, beta, tmask)
    losses, nitems = trl.reduce(ns, b.cmask, tmask, beta)
    torch.stack(losses).sum().backward()
    return theta_rep.grad.detach().reshape(b.G, -1).numpy().copy(), ns, nitems


class Acc:
    def __init__(self, P):
        self.n, self.s, self.ss = 0, np.zeros(P), np.zeros(P)

    def add(self, X):
        self.n += X.shape[0]
        self.s += X.sum(axis=0)
        self.ss += (X * X).sum(axis=0)

    def mean_sd(self):
        mu = self.s / self.n
        var = np.maximum(self.ss - self.n * mu * mu, 0.0) / (self.n - 1)
        return mu, np.sqrt(var)


def zcompare(acc, exact):
    mu, sd = acc.mean_sd()
    se = sd / math.sqrt(acc.n)
    worst_z, worst_abs, n_fail, n_zero_var, failing = 0.0, 0.0, 0, 0, []
    for j in range(mu.size):
        if sd[j] < ZERO_SD:
            n_zero_var += 1
            dev = abs(mu[j] - exact[j])
            worst_abs = max(worst_abs, dev)
            if dev > 1e-10:
                n_fail += 1
                failing.append({"coord": j, "mc_mean": mu[j], "exact": exact[j], "mc_sd": sd[j], "z": None})
        else:
            z = (mu[j] - exact[j]) / se[j]
            worst_z = max(worst_z, abs(z))
            if abs(z) > Z_CRIT:
                n_fail += 1
                failing.append({"coord": j, "mc_mean": mu[j], "exact": exact[j], "mc_sd": sd[j], "z": z})
    big = float(np.abs(exact).max())
    res = float(Z_CRIT * se.max() / big) if big > 0 else None
    return {"max_abs_z": worst_z, "zero_var_coords": n_zero_var, "zero_var_max_abs_dev": worst_abs,
            "n_coords": int(mu.size), "n_fail": n_fail, "pass": n_fail == 0, "resolution_rel": res,
            "max_abs_exact": big, "failing": failing}


def mc_state(trl, tree, label, theta, theta_ref, ex, cf, log):
    rng = np.random.default_rng(MC_SEEDS[label])
    pi = tree.pi(theta)
    S = tree.scores(theta)
    H, _ = tree.klterms(theta, theta_ref)
    glogZ = cf["glogZ"]
    acc = {(v, t): Acc(tree.P) for v in ("stock", "override") for t in ("PG", "KL", "PGq")}   # PGq: D1, post hoc
    chk = {"C1a_max": 0.0, "C1b_max": 0.0, "C1b_groups": 0, "C2a_max": 0.0, "C3_groups": 0, "C3_ok": True,
           "C4_coef1_all_one": True, "C4_ptl_equal": True, "C4_pg_analytic_max": 0.0, "C4_additivity_max_rel": 0.0,
           "C1d_median": {}, "C1d_groups": 0}
    n_capped, rounds_s, rounds_ss, m_hist = 0, 0.0, 0.0, np.zeros(NGEN + 1, dtype=np.int64)
    theta_t = torch.tensor(theta, dtype=torch.float64).reshape(1, tree.nn, tree.V)
    ref_t = torch.tensor(theta_ref, dtype=torch.float64).reshape(1, tree.nn, tree.V)
    for ci in range(MC_STEPS // CHUNK):
        rows, fill, m, rounds, capped = sample_steps(rng, pi, tree.g, CHUNK)
        n_capped += int(capped.sum())
        rounds_s += float(rounds.sum())
        rounds_ss += float((rounds.astype(float) ** 2).sum())
        m_hist += np.bincount(m, minlength=NGEN + 1)
        b = tree.batch(rows, fill)
        adv, std = trl.advantages(b.rewards)
        adv64 = adv.double().numpy().reshape(CHUNK, NGEN)
        s_grp = std.numpy().reshape(CHUNK, NGEN)[:, 0].astype(np.float64)
        zero_adv = torch.zeros_like(adv)
        theta_rep = theta_t.expand(CHUNK, -1, -1).clone().requires_grad_(True)
        ref_rep = ref_t.expand(CHUNK, -1, -1).clone()
        Srows, Hrows = S[rows], H[rows]
        accm = ~fill
        sumA = adv64.sum(axis=1)
        rabs = (np.abs(tree.r[rows]) * accm).sum(axis=1)
        ge2 = m >= 2
        rho = np.abs(sumA[ge2]) * (s_grp[ge2] + EPS) / rabs[ge2]
        chk["C1b_max"] = max(chk["C1b_max"], float(rho.max()) if rho.size else 0.0)
        chk["C1b_groups"] += int(ge2.sum())
        le1 = m <= 1
        chk["C3_groups"] += int(le1.sum())
        if le1.any() and not (adv64[le1] == 0.0).all():
            chk["C3_ok"] = False
        if ci == 0:
            unc = np.where(accm, tree.r[rows] / (s_grp[:, None] + EPS), 0.0)
            unc = np.where(np.isnan(unc), 0.0, unc)
            unc_t = torch.from_numpy(unc.reshape(-1).astype(np.float32))
        for v in ("stock", "override"):
            tm = None if v == "stock" else b.tmask
            g_pg, ns_pg, N = run_grad(trl, tree, theta_rep, ref_rep, b, adv, 0.0, tm)
            g_kl, ns_kl, _ = run_grad(trl, tree, theta_rep, ref_rep, b, zero_adv, BETA, tm)
            g_full, ns_full, _ = run_grad(trl, tree, theta_rep, ref_rep, b, adv, BETA, tm)
            g_q, _, _ = run_grad(trl, tree, theta_rep, ref_rep, b, adv, 0.0, tm, qform=True)
            Nd = np.maximum(N, 1).astype(np.float64)
            w = np.ones((CHUNK, NGEN)) if v == "stock" else accm.astype(np.float64)
            # C1a
            dev = g_pg - g_q + (sumA / Nd)[:, None] * glogZ[None, :]
            chk["C1a_max"] = max(chk["C1a_max"], float(np.abs(dev).max()))
            # C2a
            kl_an = BETA * (w[:, :, None] * Hrows).sum(axis=1) / Nd[:, None]
            chk["C2a_max"] = max(chk["C2a_max"], float(np.abs(g_kl - kl_an).max()))
            # C3 (PG exactly 0 when m <= 1)
            if le1.any() and not (g_pg[le1] == 0.0).all():
                chk["C3_ok"] = False
            # C4
            for ns in (ns_pg, ns_kl, ns_full):
                if not bool((ns["coef_1"] == 1.0).all()):
                    chk["C4_coef1_all_one"] = False
                if not bool((ns["per_token_loss1"] == ns["per_token_loss2"]).all()):
                    chk["C4_ptl_equal"] = False
            pg_an = -(adv64[:, :, None] * Srows).sum(axis=1) / Nd[:, None]
            chk["C4_pg_analytic_max"] = max(chk["C4_pg_analytic_max"], float(np.abs(g_pg - pg_an).max()))
            scale = np.maximum(1.0, np.abs(g_full).max(axis=1))
            rel = (np.abs(g_full - g_pg - g_kl).max(axis=1) / scale).max()
            chk["C4_additivity_max_rel"] = max(chk["C4_additivity_max_rel"], float(rel))
            acc[(v, "PG")].add(g_pg)
            acc[(v, "KL")].add(g_kl)
            acc[(v, "PGq")].add(g_q)
            if ci == 0:
                gu, _, _ = run_grad(trl, tree, theta_rep, ref_rep, b, unc_t, 0.0, tm)
                gq, _, _ = run_grad(trl, tree, theta_rep, ref_rep, b, unc_t, 0.0, tm, qform=True)
                dmax = np.abs(gu - gq).max(axis=1)[ge2]
                chk["C1d_median"][v] = float(np.median(dmax)) if dmax.size else None
                chk["C1d_groups"] = int(ge2.sum())
        log("  %s chunk %d/%d done" % (label, ci + 1, MC_STEPS // CHUNK))
    M = MC_STEPS
    pg_ex, kl_ex = ex.pg(), ex.kl()
    comp, d1 = {}, {}
    for v in ("stock", "override"):
        comp[v] = {"PG": zcompare(acc[(v, "PG")], pg_ex[v]), "KL": zcompare(acc[(v, "KL")], kl_ex[v])}
        # D1 (post hoc, README "Deviations"): the q-form's MC mean by the same z rule, and the MC mean of
        # PG - q-form, which C1a ties to -(sum A / N) grad log Z, the float32 residual of the centring
        gap = acc[(v, "PG")].mean_sd()[0] - acc[(v, "PGq")].mean_sd()[0]
        d1[v] = {"q_form": zcompare(acc[(v, "PGq")], pg_ex[v]), "pg_minus_q_mean_max_abs": float(np.abs(gap).max()),
                 "pg_minus_q_mean_at_failing": [{"coord": f["coord"], "gap": float(gap[f["coord"]])}
                                                for f in comp[v]["PG"]["failing"]]}
    p_cap = float(ex.Pm[:NGEN].sum())
    share = n_capped / M
    se_share = math.sqrt(p_cap * (1.0 - p_cap) / M) if 0.0 < p_cap < 1.0 else 0.0
    z_share = (share - p_cap) / se_share if se_share > 0 else (0.0 if share == p_cap else float("inf"))
    er = expected_rounds(ex.Z)
    mr = rounds_s / M
    sdr = math.sqrt(max(rounds_ss - M * mr * mr, 0.0) / (M - 1))
    z_r = (mr - er) / (sdr / math.sqrt(M)) if sdr > 0 else (0.0 if mr == er else float("inf"))
    c6 = {"capped_share": share, "capped_exact": p_cap, "z_capped": z_share, "mean_rounds": mr,
          "rounds_exact": er, "z_rounds": z_r, "pass": abs(z_share) <= Z_CRIT and abs(z_r) <= Z_CRIT}
    return {"checks": chk, "compare": comp, "C6": c6, "m_hist": [int(x) for x in m_hist], "D1": d1}


# ---------------------------------------------------------------------------------------------------------------
# Built steps (C3, C5) on T2-S2
# ---------------------------------------------------------------------------------------------------------------

def t2_draws(tree, names):
    idx = {tree.text(k): k for k in range(tree.K)}
    assert len(names) == NGEN * KCAP
    return np.array([[idx[s] for s in names]], dtype=np.int64)


def c5_draws():
    r1 = ["AAA", "AE", "E", "BBB", "ABA", "BE", "AAB", "BAA"]
    r2 = ["BBE", "ABE"] + ["BBB"] * 6
    r3 = ["BAB"] * 7 + ["BAE"]
    return r1 + r2 + r3 + ["BBB"] * 40


def built_step(trl, tree, theta, theta_ref, names):
    rows, fill, m, rounds, capped = select(t2_draws(tree, names), tree.g)
    b = tree.batch(rows, fill)
    adv, std = trl.advantages(b.rewards)
    th = torch.tensor(theta, dtype=torch.float64).reshape(1, tree.nn, tree.V).clone().requires_grad_(True)
    rf = torch.tensor(theta_ref, dtype=torch.float64).reshape(1, tree.nn, tree.V)
    out = {"rows": [tree.text(k) for k in rows[0]], "fill": [int(x) for x in fill[0]], "m": int(m[0]),
           "rounds": int(rounds[0]), "capped": bool(capped[0]), "adv": [float(x) for x in adv],
           "rewards": b.rewards}
    for v in ("stock", "override"):
        tm = None if v == "stock" else b.tmask
        g_pg, _, N = run_grad(trl, tree, th, rf, b, adv, 0.0, tm)
        g_kl, _, _ = run_grad(trl, tree, th, rf, b, torch.zeros_like(adv), BETA, tm)
        out[v] = {"N": int(N[0]), "g_pg": g_pg[0], "g_kl": g_kl[0]}
    return out, rows[0], fill[0]


def check_c3(trl, tree, theta, theta_ref):
    res = {}
    for m_want, names in ((0, ["BBB"] * 64), (1, ["AE"] + ["BBB"] * 63)):
        o, _, _ = built_step(trl, tree, theta, theta_ref, names)
        res["m%d" % m_want] = {
            "m": o["m"], "adv_all_zero": all(a == 0.0 for a in o["adv"]),
            "pg_all_zero_stock": bool((o["stock"]["g_pg"] == 0.0).all()),
            "pg_all_zero_override": bool((o["override"]["g_pg"] == 0.0).all()),
            "kl_max_abs_stock": float(np.abs(o["stock"]["g_kl"]).max()),
            "kl_max_abs_override": float(np.abs(o["override"]["g_kl"]).max())}
    ok = all(r["adv_all_zero"] and r["pg_all_zero_stock"] and r["pg_all_zero_override"]
             and r["kl_max_abs_stock"] > 0.0 for r in res.values())
    p01 = 0.9 ** 64 + 64 * 0.1 * 0.9 ** 63
    res["p_m_le_1_at_Z_0.1"] = p01
    res["p_rounds_to_0.0096"] = round(p01, 4) == 0.0096
    res["pass_built_steps"] = ok
    return res


def check_c5(trl, tree, theta, theta_ref):
    o, rows, fill = built_step(trl, tree, theta, theta_ref, c5_draws())
    H, _ = tree.klterms(theta, theta_ref)
    a = {"rows": o["rows"], "fill": o["fill"], "m": o["m"], "rounds": o["rounds"], "capped": o["capped"]}
    a_ok = (o["rows"] == ["AAA", "AE", "E", "BBB", "ABA", "BE", "ABE", "BAE"]
            and o["fill"] == [1, 0, 1, 1, 1, 1, 0, 0] and o["m"] == 3 and o["rounds"] == 8 and o["capped"])
    adv = np.array(o["adv"])
    acc = np.array([x is not None for x in o["rewards"]])
    r32 = np.array([np.float32(x) for x in o["rewards"] if x is not None], dtype=np.float64)
    mu = r32.mean()
    sd = math.sqrt(((r32 - mu) ** 2).sum() / (len(r32) - 1))
    a64 = (r32 - mu) / (sd + EPS)
    b_dev = float(np.abs(adv[acc] - a64).max())
    b_ok = bool((adv[~acc] == 0.0).all()) and b_dev <= 1e-5 * max(1.0, float(np.abs(a64).max()))
    c_ok = o["stock"]["N"] == 20 and o["override"]["N"] == 8
    gs, go = o["stock"]["g_pg"], o["override"]["g_pg"]
    d_dev = float(np.abs(gs - (8.0 / 20.0) * go).max())
    d_ok = d_dev <= 1e-12 * max(1.0, float(np.abs(gs).max()))
    kl_st = BETA * H[rows].sum(axis=0) / 20.0
    kl_ov = BETA * H[rows[~fill]].sum(axis=0) / 8.0
    fill_part = BETA * H[rows[fill]].sum(axis=0) / 20.0
    e_st = float(np.abs(o["stock"]["g_kl"] - kl_st).max())
    e_ov = float(np.abs(o["override"]["g_kl"] - kl_ov).max())
    e_ok = e_st <= 1e-10 and e_ov <= 1e-10 and float(np.abs(fill_part).max()) > 0.0
    return {"a": dict(a, ok=bool(a_ok)),
            "b": {"fill_adv": [float(x) for x in adv[~acc]], "acc_adv_max_dev": b_dev, "ok": bool(b_ok)},
            "c": {"N_stock": o["stock"]["N"], "N_override": o["override"]["N"], "ok": bool(c_ok)},
            "d": {"max_dev": d_dev, "ok": bool(d_ok)},
            "e": {"stock_max_dev": e_st, "override_max_dev": e_ov,
                  "fill_part_max_abs": float(np.abs(fill_part).max()), "ok": bool(e_ok)},
            "pass": bool(a_ok and b_ok and c_ok and d_ok and e_ok)}


# ---------------------------------------------------------------------------------------------------------------
# Memory gate, output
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
    for i in range(31):
        phys, commit = memory_kb()
        if phys is None or (phys >= MEM_PHYS_KB and commit >= MEM_COMMIT_KB):
            log("memory: physical %s KB, commit %s KB, ok" % (phys, commit))
            return True
        log("memory short: physical %s KB, commit %s KB; waiting 60 s (%d/30)" % (phys, commit, i + 1))
        if i < 30:
            time.sleep(60)
    return False


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else str(f)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def sha256_lf(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def main():
    global torch
    lines = []
    t0 = time.time()

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("J6 toy check. DESIGN CHECK: not a registered test and not E1b evidence.")
    crit = sha256_lf(os.path.join(HERE, "CRITERIA.md"))
    with open(os.path.join(HERE, "CRITERIA.sha256"), "r", encoding="ascii") as fh:
        frozen = fh.read().split()
    if crit != CRITERIA_SHA256 or frozen[0] != CRITERIA_SHA256:
        log("STOP: CRITERIA.md doesn't match its frozen SHA-256")
        return 1
    log("CRITERIA.md sha256 %s, frozen %s" % (crit, frozen[1]))
    if not memory_gate(log):
        log("STOP: memory stayed short for 30 min; nothing ran")
        return 3
    import torch  # noqa: E402,F811  run as a script, torch loads only here, after the memory gate
    torch.set_num_threads(1)
    trl = TRL()
    log("trl_src: %d fragments, fragments.json sha256 %s" % (len(trl.manifest["fragments"]), trl.manifest_sha256))
    log("python %s, numpy %s, torch %s" % (platform.python_version(), np.__version__, torch.__version__))
    result = {"label": "DESIGN CHECK: not a registered test and not E1b evidence",
              "criteria_sha256": crit, "criteria_frozen_utc": frozen[1],
              "toy_py_sha256_lf": sha256_lf(os.path.abspath(__file__)),
              "fragments_json_sha256": trl.manifest_sha256,
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
              "settings": {"beta": BETA, "num_generations": NGEN, "K": KCAP, "mc_steps": MC_STEPS, "chunk": CHUNK,
                           "z_crit": Z_CRIT, "mc_seeds": MC_SEEDS, "extra_seeds": EXTRA_SEEDS},
              "states": {}, "mc": {}, "level": {}, "algebra": {}}

    # C7 arithmetic
    c7 = {"rounds_Z_0.625": expected_rounds(0.625), "rounds_Z_0.445": expected_rounds(0.445),
          "log_0.445_over_0.1": math.log(0.445 / 0.1), "log_0.625_over_0.1": math.log(0.625 / 0.1)}
    c7["pass"] = (round(c7["rounds_Z_0.625"], 2) == 2.08 and round(c7["rounds_Z_0.445"], 2) == 2.68
                  and round(c7["log_0.445_over_0.1"], 1) == 1.5 and round(c7["log_0.625_over_0.1"], 1) == 1.8)
    log("C7: rounds %.4f at 0.625, %.4f at 0.445; log ratios %.4f, %.4f" % (
        c7["rounds_Z_0.625"], c7["rounds_Z_0.445"], c7["log_0.445_over_0.1"], c7["log_0.625_over_0.1"]))

    toys = {"T1": make_t1(), "T2": make_t2()}
    c2c_i, c2c_ii, c2d, c2e, r1, r2 = [], [], [], [], [], []
    for tname, (tree, ref, states) in toys.items():
        allstates = dict(states)
        allstates.update(extra_states(ref, EXTRA_SEEDS[tname]))
        for sname, theta in allstates.items():
            label = tname + "-" + sname
            ex = Exact(tree, theta, ref)
            cf = closed_forms(tree, theta, ref)
            F = formula_F(cf)
            zstar = cf["R"] * math.exp(-cf["KLq"])
            info = {"Z": cf["Z"], "R": cf["R"], "KL_q_refg": cf["KLq"], "Zstar_formula": zstar,
                    "glogZ_analytic_vs_autograd": float(np.abs(ex.glogZ - cf["glogZ"]).max())}
            # C2c (i): E_q[(log pi - log ref) grad log pi] = F
            lhs = ex.q @ (ex.seq[tree.passk][:, None] * ex.S[tree.passk])
            dev = float(np.abs(lhs - F).max())
            tol = 1e-10 * max(1.0, float(np.abs(F).max()))
            c2c_i.append({"state": label, "max_dev": dev, "tol": tol, "pass": dev <= tol})
            # C2c (ii), T1 main states
            if tname == "T1" and sname in states:
                F0 = formula_F0(cf)
                kl = ex.kl()
                Em = float(sum(ex.Pm[m] * m / NGEN for m in range(NGEN + 1)))
                pred_st = BETA * (Em * F + (1.0 - Em) * F0)
                pred_ov = BETA * (1.0 - ex.Pm[0]) * F
                for v, pr in (("stock", pred_st), ("override", pred_ov)):
                    dv = float(np.abs(kl[v] - pr).max())
                    tl = 1e-10 * max(1.0, float(np.abs(pr).max()))
                    c2c_ii.append({"state": label, "variant": v, "max_dev": dv, "tol": tl, "pass": dv <= tl})
            pull = Pull(tree, theta, ref, ex)
            f_here = pull.f(0.0)
            info["pull_at_own_Z"] = f_here
            info["pull_formula_at_own_Z"] = cf["KLq"] + math.log(cf["Z"] / cf["R"])
            info["pull_direction"] = "down" if f_here > 0 else ("up" if f_here < 0 else "none")
            if sname == "S0":
                c2d.append({"state": label, "kind": "step0", "f_at_R": f_here, "pass": abs(f_here) <= 1e-12})
            else:
                inside = 0.01 <= zstar <= 0.99
                if not inside:
                    c2d.append({"state": label, "kind": "excluded", "Zstar_formula": zstar, "pass": None})
                else:
                    rt = pull.roots(pull.f)
                    sgn_ok = rt["n_sign_changes"] == 1 and rt["first"] < 0 and rt["last"] > 0
                    c2d.append({"state": label, "kind": "path", "n_sign_changes": rt["n_sign_changes"],
                                "f_first": rt["first"], "f_last": rt["last"], "pass": bool(sgn_ok)})
                    if rt["roots_Z"]:
                        zt = rt["roots_Z"][0]
                        kle = math.log(cf["R"] / zt)
                        lv_ok = abs(kle - cf["KLq"]) <= 0.1 * cf["KLq"] + 0.01
                        c2e.append({"state": label, "Zstar_toy": zt, "Zstar_formula": zstar, "KL_eff": kle,
                                    "KL_q_refg": cf["KLq"], "ratio_KL_eff_over_KL": kle / cf["KLq"],
                                    "n_roots": len(rt["roots_Z"]), "all_roots_Z": rt["roots_Z"],
                                    "pass": bool(lv_ok)})
                        info["Zstar_toy"] = zt
                    else:
                        c2e.append({"state": label, "Zstar_toy": None, "Zstar_formula": zstar,
                                    "KL_q_refg": cf["KLq"], "n_roots": 0, "pass": False})
                    if tname == "T2":
                        rr = pull.roots(pull.f_nodiv)
                        cdev = max(abs(pull.f_nodiv(c) - pull.f_nodiv_closed(c)) for c in (0.0, pull.c_of(0.2),
                                                                                           pull.c_of(0.8)))
                        rs = pull.roots(pull.f_seq)
                        r1.append({"state": label, "roots_Z_nodiv": rr["roots_Z"], "closed_form_max_dev": cdev,
                                   "R4_roots_Z_sequence_level": rs["roots_Z"], "Zstar_formula": zstar})
                    if sname in ("S1", "S2"):
                        fr = {}
                        for v in ("stock", "override"):
                            rt2 = pull.roots(lambda c, v=v: pull.f_full(c)[v])
                            fr[v] = {"at_own_Z": pull.f_full(0.0)[v], "roots_Z": rt2["roots_Z"],
                                     "n_sign_changes": rt2["n_sign_changes"]}
                        fr["uncapped_at_own_Z"] = f_here
                        r2.append(dict(state=label, **fr))
            result["states"][label] = info
            log("%s: Z %.4f R %.4f KL(q||ref_g) %.4f Z*formula %.4f Z*toy %s pull %s" % (
                label, cf["Z"], cf["R"], cf["KLq"], zstar,
                ("%.4f" % info["Zstar_toy"]) if "Zstar_toy" in info else "-", info["pull_direction"]))

    # Monte Carlo and built steps
    mc_out = {}
    for tname, (tree, ref, states) in toys.items():
        for sname, theta in states.items():
            label = tname + "-" + sname
            ex = Exact(tree, theta, ref)
            cf = closed_forms(tree, theta, ref)
            ts = time.time()
            mc_out[label] = mc_state(trl, tree, label, theta, ref, ex, cf, log)
            log("%s Monte Carlo in %.1f s" % (label, time.time() - ts))
    tree2, ref2, states2 = toys["T2"]
    c3_built = check_c3(trl, tree2, states2["S2"], ref2)
    c5 = check_c5(trl, tree2, states2["S2"], ref2)

    # Criteria
    crit_out = {}
    allchk = {lab: o["checks"] for lab, o in mc_out.items()}
    crit_out["C1a"] = {"max_dev": max(c["C1a_max"] for c in allchk.values()), "tol": 1e-10}
    crit_out["C1a"]["pass"] = crit_out["C1a"]["max_dev"] <= 1e-10
    crit_out["C1b"] = {"max_rho": max(c["C1b_max"] for c in allchk.values()),
                       "groups": sum(c["C1b_groups"] for c in allchk.values()), "tol": 1e-5}
    crit_out["C1b"]["pass"] = crit_out["C1b"]["max_rho"] <= 1e-5
    pg_cmp = {lab: {v: o["compare"][v]["PG"] for v in o["compare"]} for lab, o in mc_out.items()}
    kl_cmp = {lab: {v: o["compare"][v]["KL"] for v in o["compare"]} for lab, o in mc_out.items()}
    crit_out["C1c"] = {"by_state": pg_cmp, "max_abs_z": max(x["max_abs_z"] for d in pg_cmp.values()
                                                             for x in d.values()),
                       "pass": all(x["pass"] for d in pg_cmp.values() for x in d.values())}
    c1d = {lab: c["C1d_median"] for lab, c in allchk.items()}
    crit_out["C1d"] = {"median_by_state": c1d, "threshold": 1e-3,
                       "pass": all(v is not None and v >= 1e-3 for d in c1d.values() for v in d.values())}
    crit_out["C2a"] = {"max_dev": max(c["C2a_max"] for c in allchk.values()), "tol": 1e-10}
    crit_out["C2a"]["pass"] = crit_out["C2a"]["max_dev"] <= 1e-10
    crit_out["C2b"] = {"by_state": kl_cmp, "max_abs_z": max(x["max_abs_z"] for d in kl_cmp.values()
                                                             for x in d.values()),
                       "pass": all(x["pass"] for d in kl_cmp.values() for x in d.values())}
    crit_out["C2c"] = {"i": c2c_i, "ii": c2c_ii, "pass": all(x["pass"] for x in c2c_i + c2c_ii)}
    crit_out["C2d"] = {"states": c2d, "pass": all(x["pass"] for x in c2d if x["pass"] is not None)}
    crit_out["C2e"] = {"states": c2e, "pass": all(x["pass"] for x in c2e),
                       "n_pass": sum(1 for x in c2e if x["pass"]), "n": len(c2e)}
    c3_mc_ok = all(c["C3_ok"] for c in allchk.values())
    crit_out["C3"] = {"built": c3_built, "mc_groups_m_le_1": sum(c["C3_groups"] for c in allchk.values()),
                      "mc_ok": c3_mc_ok,
                      "pass": bool(c3_built["pass_built_steps"] and c3_built["p_rounds_to_0.0096"] and c3_mc_ok)}
    crit_out["C4"] = {"coef_1_all_one": all(c["C4_coef1_all_one"] for c in allchk.values()),
                      "ptl1_eq_ptl2": all(c["C4_ptl_equal"] for c in allchk.values()),
                      "pg_analytic_max_dev": max(c["C4_pg_analytic_max"] for c in allchk.values()),
                      "additivity_max_rel": max(c["C4_additivity_max_rel"] for c in allchk.values())}
    crit_out["C4"]["pass"] = bool(crit_out["C4"]["coef_1_all_one"] and crit_out["C4"]["ptl1_eq_ptl2"]
                                  and crit_out["C4"]["pg_analytic_max_dev"] <= 1e-10
                                  and crit_out["C4"]["additivity_max_rel"] <= 1e-12)
    crit_out["C5"] = c5
    crit_out["C6"] = {"by_state": {lab: o["C6"] for lab, o in mc_out.items()},
                      "pass": all(o["C6"]["pass"] for o in mc_out.values())}
    crit_out["C7"] = c7
    result["criteria"] = crit_out
    d1 = {lab: o["D1"] for lab, o in mc_out.items()}
    result["deviations"] = {"D1": {
        "what": "post hoc: C1c's z rule on the q-form PG gradient's MC mean, plus the MC mean of PG - q-form",
        "by_state": d1,
        "max_abs_z": max(x["q_form"]["max_abs_z"] for d in d1.values() for x in d.values()),
        "max_pg_minus_q": max(x["pg_minus_q_mean_max_abs"] for d in d1.values() for x in d.values()),
        "pass": all(x["q_form"]["pass"] for d in d1.values() for x in d.values())}}
    result["mc"] = {lab: {"m_hist": o["m_hist"]} for lab, o in mc_out.items()}
    result["reported"] = {"R1": r1, "R2": r2}
    groups = {"C1": ["C1a", "C1b", "C1c", "C1d"], "C2": ["C2a", "C2b", "C2c", "C2d", "C2e"], "C3": ["C3"],
              "C4": ["C4"], "C5": ["C5"], "C6": ["C6"], "C7": ["C7"]}
    result["summary"] = {k: {s: bool(crit_out[s]["pass"]) for s in v} for k, v in groups.items()}
    result["runtime_s"] = round(time.time() - t0, 1)
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    log("")
    log("Criteria (DESIGN CHECK):")
    for k, v in groups.items():
        for s in v:
            log("  %-4s %s" % (s, "PASS" if crit_out[s]["pass"] else "FAIL"))
    log("  C1a max dev %.3e; C1b max share %.3e over %d groups; C1c max |z| %.3f" % (
        crit_out["C1a"]["max_dev"], crit_out["C1b"]["max_rho"], crit_out["C1b"]["groups"],
        crit_out["C1c"]["max_abs_z"]))
    for lab, d in c1d.items():
        log("  C1d %s: median control deviation stock %.4g, override %.4g" % (lab, d["stock"], d["override"]))
    log("  C2a max dev %.3e; C2b max |z| %.3f; C2e %d of %d states within tolerance" % (
        crit_out["C2a"]["max_dev"], crit_out["C2b"]["max_abs_z"], crit_out["C2e"]["n_pass"], crit_out["C2e"]["n"]))
    for x in c2e:
        log("  level %s: Z*toy %s Z*formula %.4f KL_eff %s KL %.4f %s" % (
            x["state"], ("%.4f" % x["Zstar_toy"]) if x["Zstar_toy"] is not None else "-", x["Zstar_formula"],
            ("%.4f" % x["KL_eff"]) if "KL_eff" in x else "-", x.get("KL_q_refg", float("nan")),
            "PASS" if x["pass"] else "FAIL"))
    for x in c2d:
        if x["kind"] == "path":
            log("  sign %s: %d sign change(s), f %.4f at Z 0.01, %.4f at Z 0.99 %s" % (
                x["state"], x["n_sign_changes"], x["f_first"], x["f_last"], "PASS" if x["pass"] else "FAIL"))
        elif x["kind"] == "excluded":
            log("  sign %s: excluded, formula level %.4g" % (x["state"], x["Zstar_formula"]))
    for lab, o in mc_out.items():
        c = o["C6"]
        log("  C6 %s: capped %.5f vs %.5f (z %.2f), rounds %.4f vs %.4f (z %.2f)" % (
            lab, c["capped_share"], c["capped_exact"], c["z_capped"], c["mean_rounds"], c["rounds_exact"],
            c["z_rounds"]))
    for x in r2:
        log("  R2 %s: pull at own Z, full steps: stock %.4f, override %.4f; uncapped steps %.4f" % (
            x["state"], x["stock"]["at_own_Z"], x["override"]["at_own_Z"], x["uncapped_at_own_Z"]))
        log("  R2 %s: roots stock %s, override %s" % (
            x["state"], " ".join("%.4f" % z for z in x["stock"]["roots_Z"]) or "none",
            " ".join("%.4f" % z for z in x["override"]["roots_Z"]) or "none"))
    for x in r1:
        log("  R1 %s: roots without the divisor %s; closed form max dev %.3e" % (
            x["state"], " ".join("%.4f" % z for z in x["roots_Z_nodiv"]) or "none", x["closed_form_max_dev"]))
    log("")
    log("Post hoc (README, Deviations):")
    dv = result["deviations"]["D1"]
    log("  D1 q-form MC mean vs exact, C1c's z rule: %s, max |z| %.3f; max |MC mean of PG - q-form| %.3e" % (
        "PASS" if dv["pass"] else "FAIL", dv["max_abs_z"], dv["max_pg_minus_q"]))
    for lab, o in mc_out.items():
        for v in ("stock", "override"):
            for f, g in zip(o["compare"][v]["PG"]["failing"], o["D1"][v]["pg_minus_q_mean_at_failing"]):
                log("  D1 %s %s coord %d: mean %.3e, exact %.3e, SD %.2e, z %s; PG - q-form mean %.3e" % (
                    lab, v, f["coord"], f["mc_mean"], f["exact"], f["mc_sd"],
                    "%.2f" % f["z"] if f["z"] is not None else "-", g["gap"]))
    for x in r1:
        log("  R4 %s: sequence-level roots %s; formula level %.4f" % (
            x["state"], " ".join("%.4f" % z for z in x["R4_roots_Z_sequence_level"]) or "none", x["Zstar_formula"]))
    log("runtime %.1f s" % result["runtime_s"])
    for nm, txt in (("toy_stdout.txt", "\n".join(lines) + "\n"),
                    ("toy_result.json", json.dumps(clean(result), indent=1, sort_keys=True) + "\n")):
        bad = [i + 1 for i, ln in enumerate(txt.split("\n")) if len(ln) > 118 or ln != ln.rstrip()
               or any(ord(ch) > 127 for ch in ln)]
        if bad:
            log("PROBLEM: %s has %d line(s) breaking the public-file rules, first at line %d" % (
                nm, len(bad), bad[0]))

    os.makedirs(OUT, exist_ok=True)
    body = json.dumps(clean(result), indent=1, sort_keys=True) + "\n"
    with open(os.path.join(OUT, "toy_result.json"), "wb") as fh:
        fh.write(body.encode("ascii"))
    with open(os.path.join(OUT, "toy_stdout.txt"), "wb") as fh:
        fh.write(("\n".join(lines) + "\n").encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
