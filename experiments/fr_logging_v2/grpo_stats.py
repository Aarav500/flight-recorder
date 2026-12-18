"""Per-step GRPO group statistics for new Flight Recorder runs (fr_logging_v2). numpy only. ASCII only.

WHAT THIS IS
  Raw group reward and update statistics: the numbers a new job should log at every step, from that step's raw
  rewards and, optionally, the trainer's log dict. This file never touches a run file. It's the reward side of the
  package. callback_draft.py is the update side.

  step_stats(rewards, group_size, ...) -> one flat dict per training step. Every key is lower case with [a-z0-9_]
  only, and every value is a float, an int, a bool or None (NaN is written as None, as E1b's LOG does). So the dict
  can be merged into a LOG row of scripts/e1b_job.py's shape, and experiments/c13_cache/extract.py turns every field
  into a raw.<field> channel with no change (CONTRACT.md section 7: numbers, bools or None).

FIELDS (prefix grpo_ for reward-side fields, trl_ for fields copied from the trainer's log dict)
  grpo_n_groups, grpo_group_size          layout. TRL lays a batch out group-major: rewards.view(-1, G).
  grpo_n_finite                           finite rewards in the step (a NaN reward is left out of its group).
  grpo_raw_mean                           mean of the raw rewards over the step.
  grpo_raw_std_pop                        mean over groups of np.std(r_g) (ddof 0). With one group per step this is
                                          exactly E1b's log field adv_std (scripts/e1b_job.py:350, np.std of the 8
                                          raw rewards). It's a reward statistic, not an advantage statistic.
  grpo_raw_std_samp                       mean over groups of the ddof-1 SD. An earlier stored-data check (U0,
                                          POST HOC) found TRL 1.14.2's logged reward_std equal to the ddof-1 SD of a
                                          step's rewards within 3.7e-08 on E1 and E1b, one group per step.
  grpo_raw_range                          mean over groups of max - min.
  grpo_n_distinct                         mean over groups of the number of distinct reward values (resolution).
  grpo_tied_frac                          share of groups with max - min <= tie_tol (default 1e-12, an all-equal rule):
                                          the fraction of equal-reward groups. TRL's own frac_reward_zero_std is
                                          the cross-check.
  grpo_adv_unnorm_mean_abs, _max_abs      |r_i - mean_g| over the step, mean and max.
  grpo_adv_denom, grpo_adv_denom_min      the normalization denominator. scale "group": s_g + eps per group (mean
                                          over groups, and the smallest). scale "batch": s_batch + eps. scale "none":
                                          1.0. s is the SD with ddof `ddof`.
  grpo_adv_norm_var, grpo_adv_norm_max_abs   population variance and max |.| of the normalized advantages
                                          A_i = (r_i - mean_g) / denominator.
                                          For scale "group" with full groups the variance is fixed by the
                                          denominators alone: it equals the mean over groups of
                                          norm_var_by_construction(G, s_g, eps, ddof) = ((G - ddof) / G) *
                                          (s_g / (s_g + eps))^2, so it carries no reward information beyond
                                          s_g / (s_g + eps) (a normalized statistic that's nearly fixed by
                                          the optimizer's construction). A test checks the identity.
  grpo_adv_rloo_mean_abs, _max_abs, _var  RLOO advantages r_i - mean_{j != i} r_j = G/(G-1) (r_i - mean_g),
                                          computed from the RAW rewards for every run whatever the optimizer, so GRPO
                                          and RLOO runs log the same columns (FR-4). Under FR-4's port P1 (TRL gets
                                          G/(G-1) x raw with std scaling off) they equal TRL's centred advantage of
                                          the returned rewards exactly (a test checks it).
  trl_<key>                               copied from the trainer's log dict when present: every clip_ratio/* key,
                                          grad_norm, reward_std, frac_reward_zero_std (pick_trl()). "/" becomes "_".
                                          The PPO clip_ratio/* keys aren't new: stored E1, E1b and FR-1 trl_history
                                          already holds five of them (C20's schema read,
                                          experiments/c20_metric_panel/PRESPEC_DRAFT.md:297). They're copied so new
                                          runs carry the same columns in LOG.

WHAT IS NOT VERIFIED (read before using any denominator field)
  TRL 1.14.2's exact advantage code isn't on this machine (trl isn't installed, and reading its wheel is a
  download the author approves separately). The defaults here, eps 1e-4, ddof 1, scale "group", are the TRL 0.x
  GRPOTrainer behaviour as remembered, not read from 1.14.2. The earlier stored-data check (U0, POST HOC) pins the
  logged reward_std to ddof 1, not the denominator itself. Until the source read, a new job should pass these three
  as constants it states, and implied_denominator() can recover the denominator TRL actually used from TRL's own
  advantages, if the job captures them (callback_draft.AdvantageTap, UNTESTED).

USE IN A JOB (sketch; nothing here edits a job)
    row.update(grpo_stats.step_stats(raw_reward, group_size=GEN, eps=EPS, ddof=DDOF, scale=SCALE))   # in reward_fn
    LOG[-1].update(grpo_stats.pick_trl(logs))                                                       # in on_log
  Pass the RAW rewards in every arm, never a rescaled list the job returns to the trainer. Then grpo_raw_* mean the
  same thing in GRPO and RLOO runs, and the grpo_adv_rloo_* columns from the raw rewards already equal what FR-4's
  RLOO port (a paid design, P1: return G/(G-1) x raw, std scaling off) makes TRL use.
  If a job wants the returned list too, it logs it under its own field name. For the port's step-0 gate,
  implied_denominator(raw, tapped advantages) is (G-1)/G = 7/8, and implied_denominator(returned, tapped) is 1.

Tests: tests/test_grpo_stats.py (hand-computed cases).
"""
from __future__ import annotations

import math
import re
from typing import Mapping, Sequence

import numpy as np

SCALES = ("group", "batch", "none")
TRL_KEYS = ("grad_norm", "reward_std", "frac_reward_zero_std")   # plus every key starting with TRL_PREFIXES
TRL_PREFIXES = ("clip_ratio/",)
_KEY_OK = re.compile(r"^[a-z0-9_]+$")


def _f(x):
    """A JSON-safe float: None for NaN or inf, as E1b's LOG writes missing values."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _groups(rewards, group_size):
    r = np.asarray(rewards, dtype=float).ravel()
    if r.size == 0:
        raise ValueError("no rewards")
    g = r.size if group_size is None else int(group_size)
    if g < 1 or r.size % g:
        raise ValueError("%d rewards don't split into groups of %s" % (r.size, group_size))
    return r.reshape(-1, g)


def _sd(x, ddof):
    """SD of the finite values, NaN when fewer than ddof + 1 of them."""
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=ddof)) if x.size > ddof else float("nan")


def norm_var_by_construction(g, s, eps, ddof):
    """Population variance of A_i = (r_i - mean) / (s + eps) over one group of g values whose ddof-`ddof` SD is s.
    Since sum (r_i - mean)^2 = (g - ddof) s^2, the variance is ((g - ddof) / g) s^2 / (s + eps)^2. It depends on the
    rewards only through s / (s + eps): with eps -> 0 it's (g - 1) / g for ddof 1 and 1 for ddof 0, whatever the
    rewards are, unless the group is tied (s = 0, variance 0)."""
    if not (s >= 0) or g < 1:
        return float("nan")
    return ((g - ddof) / g) * (s / (s + eps)) ** 2 if s + eps > 0 else 0.0


def step_stats(rewards: Sequence[float], group_size: int | None = None, *, eps: float = 1e-4, ddof: int = 1,
               scale: str = "group", tie_tol: float = 1e-12, trl_log: Mapping | None = None) -> dict:
    """One step's statistics as a flat dict (see the module docstring for every field).

    rewards: the step's rewards, group-major (the first group_size values are one prompt's completions).
    group_size: completions per prompt (GRPO's G). None means the whole step is one group, as in E1b.
    eps, ddof, scale: the advantage normalization assumed for the denominator fields. NOT VERIFIED for TRL 1.14.2.
    trl_log: the trainer's log dict for the same step, if the caller has it; its picks are added (pick_trl)."""
    if scale not in SCALES:
        raise ValueError("scale must be one of %s" % (SCALES,))
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    R = _groups(rewards, group_size)
    n_groups, g = R.shape
    fin = np.isfinite(R)
    means = np.array([np.mean(row[ok]) if ok.any() else np.nan for row, ok in zip(R, fin)])
    s_pop = np.array([_sd(row, 0) for row in R])
    s_dd = np.array([_sd(row, ddof) for row in R])
    s_samp = np.array([_sd(row, 1) for row in R])
    rng = np.array([np.ptp(row[ok]) if ok.any() else np.nan for row, ok in zip(R, fin)])
    distinct = np.array([len(np.unique(row[ok])) if ok.any() else np.nan for row, ok in zip(R, fin)])
    tied = np.array([bool(ok.any()) and np.ptp(row[ok]) <= tie_tol for row, ok in zip(R, fin)])

    centred = R - means[:, None]                          # NaN where the reward is NaN
    if scale == "group":
        denom = s_dd + eps
    elif scale == "batch":
        sb = _sd(R.ravel(), ddof)
        denom = np.full(n_groups, sb + eps)
    else:
        denom = np.ones(n_groups)
    # A tied group's centred values are exactly 0, so its normalized advantages are 0 whatever the denominator
    # (also when eps = 0 makes the denominator 0).
    den = np.broadcast_to(denom[:, None], R.shape)
    norm = np.where(centred == 0, 0.0, centred / np.where(den == 0, np.nan, den))
    norm = np.where(np.isfinite(R), norm, np.nan)
    n_fin = fin.sum(axis=1)
    k = np.where(n_fin > 1, n_fin / np.maximum(n_fin - 1, 1), np.nan)   # RLOO's G/(G-1), over finite members
    rloo = k[:, None] * centred

    def _flat(a):
        a = a[np.isfinite(a)]
        return a

    u, nv, rl = _flat(np.abs(centred)), _flat(norm), _flat(rloo)
    out = {
        "grpo_n_groups": int(n_groups),
        "grpo_group_size": int(g),
        "grpo_n_finite": int(fin.sum()),
        "grpo_raw_mean": _f(np.mean(R[fin])) if fin.any() else None,
        "grpo_raw_std_pop": _f(np.nanmean(s_pop)) if np.isfinite(s_pop).any() else None,
        "grpo_raw_std_samp": _f(np.nanmean(s_samp)) if np.isfinite(s_samp).any() else None,
        "grpo_raw_range": _f(np.nanmean(rng)) if np.isfinite(rng).any() else None,
        "grpo_n_distinct": _f(np.nanmean(distinct)) if np.isfinite(distinct).any() else None,
        "grpo_tied_frac": _f(np.mean(tied)),
        "grpo_adv_unnorm_mean_abs": _f(np.mean(u)) if u.size else None,
        "grpo_adv_unnorm_max_abs": _f(np.max(u)) if u.size else None,
        "grpo_adv_denom": _f(np.nanmean(denom)) if np.isfinite(denom).any() else None,
        "grpo_adv_denom_min": _f(np.nanmin(denom)) if np.isfinite(denom).any() else None,
        "grpo_adv_norm_var": _f(np.var(nv)) if nv.size else None,
        "grpo_adv_norm_max_abs": _f(np.max(np.abs(nv))) if nv.size else None,
        "grpo_adv_rloo_mean_abs": _f(np.mean(np.abs(rl))) if rl.size else None,
        "grpo_adv_rloo_max_abs": _f(np.max(np.abs(rl))) if rl.size else None,
        "grpo_adv_rloo_var": _f(np.var(rl)) if rl.size else None,
    }
    if trl_log is not None:
        out.update(pick_trl(trl_log))
    return out


def trl_key(k: str) -> str:
    """The LOG field name for a trainer log key: 'clip_ratio/low_mean' -> 'trl_clip_ratio_low_mean'."""
    return "trl_" + re.sub(r"[^a-z0-9]+", "_", k.lower()).strip("_")


def pick_trl(logs: Mapping) -> dict:
    """The trainer log entries this package keeps: every clip_ratio/* key, grad_norm, reward_std and
    frac_reward_zero_std, when present and numeric. Key names follow TRL 1.14.2's history as FR-1's sealed-field
    list records them (experiments/fr1_lrspike/screen_read.py:73-77); the prefix match keeps any clip_ratio/* name.
    C20's schema read found five clip_ratio keys in stored E1, E1b and FR-1 trl_history (high_max, high_mean,
    low_mean, low_min, region_mean; experiments/c20_metric_panel/PRESPEC_DRAFT.md:297).
    grad_norm here is the trainer's PRE-clip total norm (transformers 4.57.6 trainer.py:2715-2729 returns the norm
    clip_grad_norm_ measured before clipping; 5.19.0 not read)."""
    out = {}
    for k, v in logs.items():
        if not isinstance(k, str):
            continue
        if k in TRL_KEYS or k.startswith(TRL_PREFIXES):
            if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
                continue
            out[trl_key(k)] = _f(v)
    return out


def implied_denominator(rewards: Sequence[float], advantages: Sequence[float], group_size: int | None = None,
                        tol: float = 1e-12) -> list:
    """The denominator the trainer actually used, per group, from its own advantages: (r_i - mean_g) / A_i over the
    group's members with |r_i - mean_g| > tol and A_i != 0, averaged (they agree if the normalization is one divisor
    per group). None for a tied group. For a job that captures TRL's advantages (callback_draft.AdvantageTap), this
    settles the eps and ddof question for that run without reading TRL's source: compare with s_g + eps."""
    R = _groups(rewards, group_size)
    A = np.asarray(advantages, dtype=float).ravel().reshape(R.shape)
    out = []
    for r, a in zip(R, A):
        ok = np.isfinite(r) & np.isfinite(a)
        if not ok.any():
            out.append(None)
            continue
        c = r[ok] - np.mean(r[ok])
        use = (np.abs(c) > tol) & (a[ok] != 0)
        out.append(_f(np.mean(c[use] / a[ok][use])) if use.any() else None)
    return out


def crosscheck(stats: Mapping, rel_tol: float = 1e-5) -> dict:
    """Runtime checks a job can print at step 0 and store (not outcome quantities): our ddof-1 SD against TRL's
    reward_std, and our tied share against TRL's frac_reward_zero_std. A value is None when either side is missing."""
    out = {}
    a, b = stats.get("grpo_raw_std_samp"), stats.get("trl_reward_std")
    if a is not None and b is not None:
        out["check_reward_std_absdiff"] = abs(a - b)
        out["check_reward_std_ok"] = abs(a - b) <= rel_tol * max(abs(b), 1e-12) or abs(a - b) <= 1e-7
    a, b = stats.get("grpo_tied_frac"), stats.get("trl_frac_reward_zero_std")
    if a is not None and b is not None:
        out["check_tied_frac_absdiff"] = abs(a - b)
    return out


def keys_ok(d: Mapping) -> bool:
    """True when every key is a safe LOG field name ([a-z0-9_]+), so it can become a c13 raw.<field> channel."""
    return all(isinstance(k, str) and _KEY_OK.match(k) for k in d)
