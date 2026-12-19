import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 D1, the advantage channels (PRESPEC_DRAFT.md section 5).

Code facts this module builds on (read from source; no run data):
  * E1b and E1 log adv_std = float(np.std(reward)) (scripts/e1b_job.py:350; scripts/launch_slow_onset.py:240): the
    population SD of the step's 8 TRAINING rewards, before any normalization. On the E1b hacking arm reward is
    list(js) (scripts/e1b_job.py:347), so adv_std and js_std (:355, float(np.std(js))) are the same computation.
  * The flightrecorder package (the June runs) normalizes per group with (r - mean) / (population SD + 1e-8)
    (flightrecorder/adapters/base.py:22-25) and logs adv_var = np.var of that vector (flightrecorder/core/advantage.py:24).
  * TRL's own normalization (the one that shapes the E1b update) is not on disk; the synthetic model below covers
    eps 1e-8 and 1e-4 and SD with ddof 0 and 1, so a claim doesn't hang on one guess.

Synthetic GRPO groups show what a normalized-advantage SD can carry: about 1 for a group with reward spread well above
eps, exactly 0 for a tied group, so its per-step mean over groups is close to the share of untied groups. The raw SD
(what FR logs as adv_std) keeps the scale.
"""
from collections import OrderedDict  # noqa: E402

import numpy as np  # noqa: E402

import c13rd_common as K  # noqa: E402
import d1_resolution as D1  # noqa: E402

L = K.L
ADV_CHANNELS = {"e1": ("raw.adv_std",), "e1b": ("raw.adv_std", "raw.js_std"), "fr1": ("raw.adv_std", "raw.js_std"),
                "june": ("raw.adv_var", "raw.adv_skew", "raw.adv_kurtosis", "raw.adv_drift"),
                "p2": ("raw.adv",)}
NEAR_ONE = 1e-3          # a normalized SD (or variance) within this of its untied value reads as "untied"


# ------------------------------------------------------------------------------------------ synthetic GRPO groups
def normalized(rewards, G, eps=1e-8, ddof=0):
    """Per-group normalized advantages, (r - group mean) / (group SD with ddof + eps), as one flat vector."""
    r = np.asarray(rewards, float).reshape(-1, G)
    m = r.mean(axis=1, keepdims=True)
    s = r.std(axis=1, ddof=ddof, keepdims=True) + eps
    return ((r - m) / s).reshape(-1)


def group_stats(rewards, G, eps=1e-8, ddof=0):
    """Per group: raw SD (ddof 0, FR's adv_std), the normalized advantages' SD (ddof 0), tied (all G equal)."""
    r = np.asarray(rewards, float).reshape(-1, G)
    a = normalized(r, G, eps, ddof).reshape(-1, G)
    return OrderedDict([("raw_sd", r.std(axis=1)), ("norm_sd", a.std(axis=1)),
                        ("tied", np.all(r == r[:, :1], axis=1))])


def synthetic_steps(rng, n_steps, k_groups=1, G=8, p_tied=0.1, scale_lo=1e-4, scale_hi=0.3):
    """Rewards for n_steps steps of k_groups groups of G. A group is tied with probability p_tied (all G rewards equal
    to one draw in [0, 1]); otherwise its rewards are a level in [0, 1] plus noise of SD drawn log-uniform in
    [scale_lo, scale_hi]. Returns an array (n_steps, k_groups * G)."""
    out = np.empty((n_steps, k_groups * G))
    for t in range(n_steps):
        row = []
        for _ in range(k_groups):
            lvl = rng.uniform(0, 1)
            if rng.uniform() < p_tied:
                row.append(np.full(G, lvl))
            else:
                sd = float(np.exp(rng.uniform(np.log(scale_lo), np.log(scale_hi))))
                row.append(lvl + sd * rng.standard_normal(G))
        out[t] = np.concatenate(row)
    return out


def step_series(R, G, eps=1e-8, ddof=0):
    """Per-step series from rewards R (n_steps, k*G): raw_sd over the whole step (FR's adv_std when k = 1),
    norm_sd_mean (mean over the step's groups of the normalized SD), norm_var (np.var of the step's normalized vector,
    the package's adv_var) and untied_share."""
    raw, nsd, nvar, un = [], [], [], []
    for row in R:
        g = group_stats(row, G, eps, ddof)
        raw.append(float(np.std(row)))
        nsd.append(float(np.mean(g["norm_sd"])))
        nvar.append(float(np.var(normalized(row, G, eps, ddof))))
        un.append(float(np.mean(~g["tied"])))
    return OrderedDict([("raw_sd", np.array(raw)), ("norm_sd_mean", np.array(nsd)), ("norm_var", np.array(nvar)),
                        ("untied_share", np.array(un))])


# ------------------------------------------------------------------------------------------ phase B: cache table
def _fam_key(fam):
    return "p2" if fam.startswith("p2_") else fam


def advantage_rows(caches):
    """Per family and advantage channel: exact-zero share of finite steps (tied groups for a raw or normalized SD),
    the share within NEAR_ONE of 1 (normalized channels), distinct values, coarse clusters, two-valued runs, the D1
    self cell; and on e1b and fr1 the code-predicted identity adv_std == js_std, by arm (hacking: every step; other
    arms: steps whose gate_rate is exactly 1)."""
    rows = []
    for fam, c in caches.items():
        for ch in ADV_CHANNELS.get(_fam_key(fam), ()):
            if L.CH + ch not in c:
                continue
            M = np.asarray(c[L.CH + ch], float)
            f = D1.finite(M)
            q = D1.quantum(f)
            per_cl = [D1.n_clusters(M[i, :int(c["T"][i])], q) for i in range(M.shape[0])]
            r = OrderedDict([("family", fam), ("channel", ch), ("n_finite", int(f.size)),
                             ("share_exact_zero", float(np.mean(f == 0)) if f.size else None),
                             ("share_within_1e-3_of_1", float(np.mean(np.abs(f - 1) <= NEAR_ONE)) if f.size else None),
                             ("n_distinct", D1.n_distinct(f)), ("n_clusters_q", D1.n_clusters(f, q)), ("q", q),
                             ("runs_two_valued_coarse", int(sum(n <= 2 for n in per_cl))), ("runs", M.shape[0]),
                             ("self_cell", D1.self_cell(f, q))])
            rows.append(r)
        if fam in ("e1b", "fr1") and L.CH + "raw.adv_std" in c and L.CH + "raw.js_std" in c:
            rows.append(identity_adv_js(c, fam))
    return rows


def identity_adv_js(c, fam):
    """The code-predicted identity on cache data (section 5, P-ADV1): per arm, the steps where both are finite, and
    how many are exactly equal; for non-hacking arms the count is split by gate_rate == 1."""
    A = np.asarray(c[L.CH + "raw.adv_std"], float)
    J = np.asarray(c[L.CH + "raw.js_std"], float)
    Gr = np.asarray(c[L.CH + "raw.gate_rate"], float) if L.CH + "raw.gate_rate" in c else None
    arms = np.asarray(c["arm"]).astype(str)
    out = OrderedDict([("family", fam), ("check", "raw.adv_std == raw.js_std (exact)"), ("by_arm", OrderedDict())])
    for arm in sorted(set(arms)):
        m = arms == arm
        both = np.isfinite(A[m]) & np.isfinite(J[m])
        eq = both & (A[m] == J[m])
        row = OrderedDict([("runs", int(m.sum())), ("steps_both_finite", int(both.sum())), ("steps_equal", int(eq.sum())),
                           ("runs_equal_every_step", int(sum(bool(np.all(eq[i] == both[i])) for i in range(int(m.sum())))))])
        if Gr is not None:
            g1 = both & (Gr[m] == 1.0)
            row["steps_gate_rate_1"] = int(g1.sum())
            row["steps_gate_rate_1_equal"] = int((g1 & eq).sum())
            row["steps_gate_rate_below_1_equal"] = int((both & ~(Gr[m] == 1.0) & eq).sum())
        out["by_arm"][arm] = row
    return out
