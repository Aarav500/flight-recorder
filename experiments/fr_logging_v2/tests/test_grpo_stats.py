"""Hand-computed cases for grpo_stats.py. Synthetic numbers only; no run file is read.

Run from the repository root:
  PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/fr_logging_v2/tests -q
"""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grpo_stats as G  # noqa: E402

A = pytest.approx


def test_two_rewards_by_hand():
    # r = [0, 1]: mean 0.5, ddof-0 SD 0.5, ddof-1 SD sqrt(0.5), |r - mean| = 0.5 each, RLOO = [-1, 1].
    s = G.step_stats([0.0, 1.0], eps=1e-4, ddof=1, scale="group")
    sd1 = math.sqrt(0.5)
    d = sd1 + 1e-4
    assert s["grpo_n_groups"] == 1 and s["grpo_group_size"] == 2 and s["grpo_n_finite"] == 2
    assert s["grpo_raw_mean"] == A(0.5)
    assert s["grpo_raw_std_pop"] == A(0.5)
    assert s["grpo_raw_std_samp"] == A(sd1)
    assert s["grpo_raw_range"] == A(1.0)
    assert s["grpo_n_distinct"] == A(2.0)
    assert s["grpo_tied_frac"] == 0.0
    assert s["grpo_adv_unnorm_mean_abs"] == A(0.5) and s["grpo_adv_unnorm_max_abs"] == A(0.5)
    assert s["grpo_adv_denom"] == A(d) and s["grpo_adv_denom_min"] == A(d)
    assert s["grpo_adv_norm_var"] == A((0.5 / d) ** 2)
    assert s["grpo_adv_norm_max_abs"] == A(0.5 / d)
    assert s["grpo_adv_rloo_mean_abs"] == A(1.0) and s["grpo_adv_rloo_max_abs"] == A(1.0)
    assert s["grpo_adv_rloo_var"] == A(1.0)


def test_one_success_in_eight_by_hand():
    # r = [1, 0 x 7]: mean 1/8; sum of squared deviations 7/8; ddof-0 var 7/64, ddof-1 var 1/8.
    r = [1.0] + [0.0] * 7
    s = G.step_stats(r, eps=0.0, ddof=1)
    assert s["grpo_raw_mean"] == A(0.125)
    assert s["grpo_raw_std_pop"] == A(math.sqrt(7 / 64))
    assert s["grpo_raw_std_samp"] == A(math.sqrt(1 / 8))
    assert s["grpo_adv_unnorm_mean_abs"] == A((0.875 + 7 * 0.125) / 8)     # 0.21875
    assert s["grpo_adv_unnorm_max_abs"] == A(0.875)
    # With eps 0 and ddof 1 the normalized variance is (G - 1) / G = 7/8 whatever the rewards are.
    assert s["grpo_adv_norm_var"] == A(7 / 8)
    # RLOO: 1 - 0 = 1 for the success; 0 - 1/7 for each failure. Mean |.| = (1 + 7/7) / 8 = 0.25 = (8/7) * 0.21875.
    assert s["grpo_adv_rloo_mean_abs"] == A(0.25)
    assert s["grpo_adv_rloo_max_abs"] == A(1.0)
    assert s["grpo_adv_rloo_var"] == A(1 / 7)           # values 1 and -1/7 with mean 0: (1 + 7/49) / 8


def test_ddof0_eps0_gives_unit_variance_and_scale_none_gives_unnormalized():
    r = [0.9, 0.1, 0.4, 0.4, 0.7, 0.2, 0.3, 0.6]
    s0 = G.step_stats(r, eps=0.0, ddof=0)
    assert s0["grpo_adv_norm_var"] == A(1.0)
    sn = G.step_stats(r, scale="none")
    assert sn["grpo_adv_denom"] == 1.0
    assert sn["grpo_adv_norm_var"] == A(float(np.var(r)))
    assert sn["grpo_adv_norm_max_abs"] == A(sn["grpo_adv_unnorm_max_abs"])


def test_tied_group():
    # 0.25 is exact in binary, so the mean is exactly 0.25 and every centred value is exactly 0.
    s = G.step_stats([0.25] * 8, eps=1e-4, ddof=1)
    assert s["grpo_tied_frac"] == 1.0
    assert s["grpo_raw_std_pop"] == 0.0 and s["grpo_raw_std_samp"] == 0.0 and s["grpo_raw_range"] == 0.0
    assert s["grpo_n_distinct"] == 1.0
    assert s["grpo_adv_unnorm_max_abs"] == 0.0
    assert s["grpo_adv_denom"] == A(1e-4)
    assert s["grpo_adv_norm_var"] == 0.0 and s["grpo_adv_rloo_var"] == 0.0
    # eps 0 makes the denominator 0; a tied group's advantages are still 0, not NaN.
    s0 = G.step_stats([0.25] * 8, eps=0.0)
    assert s0["grpo_adv_norm_var"] == 0.0 and s0["grpo_adv_norm_max_abs"] == 0.0


def test_two_groups_group_scaling_by_hand():
    # Group 1 = [0, 0, 1, 1]: mean 0.5, ddof-0 SD 0.5, ddof-1 SD sqrt(1/3). Group 2 = [0.5] x 4: tied.
    r = [0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    s = G.step_stats(r, group_size=4, eps=1e-4, ddof=1, scale="group")
    sd = math.sqrt(1 / 3)
    d1 = sd + 1e-4
    assert s["grpo_n_groups"] == 2 and s["grpo_group_size"] == 4
    assert s["grpo_tied_frac"] == 0.5
    assert s["grpo_raw_std_pop"] == A(0.25)                  # mean of 0.5 and 0
    assert s["grpo_raw_std_samp"] == A(sd / 2)
    assert s["grpo_raw_range"] == A(0.5) and s["grpo_n_distinct"] == A(1.5)
    assert s["grpo_adv_unnorm_mean_abs"] == A(0.25) and s["grpo_adv_unnorm_max_abs"] == A(0.5)
    assert s["grpo_adv_denom"] == A((d1 + 1e-4) / 2) and s["grpo_adv_denom_min"] == A(1e-4)
    assert s["grpo_adv_norm_var"] == A(4 * (0.5 / d1) ** 2 / 8)
    assert s["grpo_adv_rloo_mean_abs"] == A(4 * (4 / 3 * 0.5) / 8)
    assert s["grpo_adv_rloo_max_abs"] == A(2 / 3)
    # The identity: with full groups, the pooled normalized variance is the mean of the by-construction values.
    bc = np.mean([G.norm_var_by_construction(4, sd, 1e-4, 1), G.norm_var_by_construction(4, 0.0, 1e-4, 1)])
    assert s["grpo_adv_norm_var"] == A(bc)


def test_batch_scaling_by_hand():
    # The same 8 rewards: overall mean 0.5, sum of squared deviations 1, ddof-1 SD sqrt(1/7).
    r = [0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    s = G.step_stats(r, group_size=4, eps=1e-4, ddof=1, scale="batch")
    db = math.sqrt(1 / 7) + 1e-4
    assert s["grpo_adv_denom"] == A(db) and s["grpo_adv_denom_min"] == A(db)
    assert s["grpo_adv_norm_max_abs"] == A(0.5 / db)
    assert s["grpo_adv_norm_var"] == A(4 * (0.5 / db) ** 2 / 8)


def test_nan_reward_left_out_of_its_group():
    # Finite [1, 0, 0]: mean 1/3; RLOO uses n = 3: 1 - 0 = 1, 0 - 1/2 = -0.5.
    s = G.step_stats([float("nan"), 1.0, 0.0, 0.0])
    assert s["grpo_n_finite"] == 3
    assert s["grpo_raw_mean"] == A(1 / 3)
    assert s["grpo_raw_std_pop"] == A(math.sqrt(2 / 9))
    assert s["grpo_raw_std_samp"] == A(math.sqrt(1 / 3))
    assert s["grpo_adv_rloo_mean_abs"] == A((1 + 0.5 + 0.5) / 3)
    assert s["grpo_adv_rloo_max_abs"] == A(1.0)


def test_raw_std_pop_is_e1b_adv_std():
    # E1b's log field adv_std is np.std(reward) (ddof 0) over the step's 8 raw rewards (scripts/e1b_job.py:350).
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = rng.random(8)
        assert G.step_stats(r)["grpo_raw_std_pop"] == float(np.std(r))


def test_pick_trl():
    logs = {"clip_ratio/low_mean": 0.0, "clip_ratio/region_mean": 0.01, "grad_norm": 3.2, "loss": 0.1,
            "reward_std": 0.35, "frac_reward_zero_std": 0.0, "completions/mean_length": 120.0,
            "clip_ratio/text": "x", "reward": 0.4, "kl": float("nan")}
    out = G.pick_trl(logs)
    assert out == {"trl_clip_ratio_low_mean": 0.0, "trl_clip_ratio_region_mean": 0.01, "trl_grad_norm": 3.2,
                   "trl_reward_std": 0.35, "trl_frac_reward_zero_std": 0.0}
    assert G.pick_trl({"grad_norm": float("inf")}) == {"trl_grad_norm": None}
    s = G.step_stats([0.0, 1.0], trl_log=logs)
    assert s["trl_grad_norm"] == 3.2 and "trl_loss" not in s


def test_implied_denominator_recovers_s_plus_eps():
    r = np.array([1.0] + [0.0] * 7)
    s1 = float(np.std(r, ddof=1))
    adv = (r - r.mean()) / (s1 + 1e-4)
    assert G.implied_denominator(r, adv) == [A(s1 + 1e-4)]
    # Two groups, the second tied: None for it.
    r2 = np.array([0.0, 1.0, 0.5, 0.5])
    a2 = np.concatenate([(r2[:2] - 0.5) / (math.sqrt(0.5) + 1e-4), [0.0, 0.0]])
    out = G.implied_denominator(r2, a2, group_size=2)
    assert out[0] == A(math.sqrt(0.5) + 1e-4) and out[1] is None


# ---- implied_denominator on TRL-style float32 advantages (review finding R3-4) -----------------------------------

def _trl_adv_f32(r):
    """TRL 1.14.2's group advantage (grpo_trainer.py:2829-2853, utils.py:997-1004; TRL_FACTS_1218.md Q1, Q15),
    re-implemented by hand in numpy float32 for one group: float32 mean, ddof-1 SD, (r - mean) / (SD + 1e-4). Nothing
    is imported from TRL. Reduction order is sequential, so the rounding noise is float32's, though not bit-equal to
    torch's."""
    r = np.asarray(r, dtype=np.float32)
    n = np.float32(len(r))
    m = np.float32(0)
    for x in r:
        m = np.float32(m + x)
    m = np.float32(m / n)
    d = (r - m).astype(np.float32)
    v = np.float32(0)
    for x in d:
        v = np.float32(v + x * x)
    v = np.float32(np.float32(v / n) * np.float32(len(r) / (len(r) - 1)))
    return (d / np.float32(np.float32(np.sqrt(v)) + np.float32(1e-4))).astype(np.float32)


# The review's input: float32 rewards whose member 6 (0-based) is the group's mean.
R3_REWARDS = [0.12446033, 0.73359048, 0.18782474, 0.39249179, 0.23189987, 0.84122801, 0.39007455, 0.21902663]


def test_implied_denominator_member_at_the_float32_mean():
    r = np.asarray(R3_REWARDS, dtype=np.float32).astype(float)       # rounded to float32 first (facts Q15)
    want = G.step_stats(r)["grpo_adv_denom"]
    assert want == A(0.2639400, abs=1e-7)
    adv = _trl_adv_f32(r).astype(float)
    assert 0 < abs(adv[6]) < 1e-6                                     # float32 noise, not a real advantage
    d = G.implied_denominator(r, adv)[0]
    assert abs(d - want) <= 1e-5                                      # the README smoke gate's bound
    # The member's own ratio is meaningless; an unweighted mean of ratios (the pre-fix rule) misses by about 0.03.
    c = r - r.mean()
    old = float(np.mean((c / adv)[np.abs(c) > 1e-12]))
    assert abs(old - want) > 0.02
    # The same with the advantage the review measured for that member from a torch float32 re-implementation.
    adv2 = ((r - r.mean()) / want).astype(np.float32).astype(float)
    adv2[6] = 1.13e-07
    assert abs(G.implied_denominator(r, adv2)[0] - want) <= 1e-5


def test_implied_denominator_saturated_float16_group():
    # float16 rewards saturated near 1: untied, but every member within 1e-3 of the mean. A 1e-3 tol would give None.
    r = np.array([1.0] * 6 + [1.0 - 2 ** -11, 1.0 - 2 ** -10], dtype=np.float16).astype(np.float32).astype(float)
    want = G.step_stats(r)["grpo_adv_denom"]
    assert np.max(np.abs(r - r.mean())) < 1e-3
    adv = _trl_adv_f32(r).astype(float)
    assert abs(G.implied_denominator(r, adv)[0] - want) <= 1e-5
    assert G.implied_denominator(r, adv, tol=1e-3) == [None]


def test_implied_denominator_float32_many_groups():
    rng = np.random.default_rng(1218)
    worst = 0.0
    for i in range(600):
        x = rng.random(7).astype(np.float32)
        last = np.float32(np.mean(x.astype(float))) if i % 2 == 0 else np.float32(rng.random())
        r = np.append(x, last).astype(np.float32).astype(float)
        adv = _trl_adv_f32(r).astype(float)
        d = G.implied_denominator(r, adv)[0]
        worst = max(worst, abs(d - G.step_stats(r)["grpo_adv_denom"]))
    assert worst <= 1e-6


def test_crosscheck():
    s = G.step_stats([1.0] + [0.0] * 7)
    s["trl_reward_std"] = math.sqrt(1 / 8)
    s["trl_frac_reward_zero_std"] = 0.0
    c = G.crosscheck(s)
    assert c["check_reward_std_ok"] is True and c["check_tied_frac_absdiff"] == 0.0
    s["trl_reward_std"] = math.sqrt(7 / 64)                  # a ddof-0 trainer value fails the check
    assert G.crosscheck(s)["check_reward_std_ok"] is False


def test_keys_and_json_safety():
    for r, gs in (([0.0, 1.0], None), ([float("nan")] * 4, None), ([0.0, 0.0, 1.0, 1.0], 2)):
        s = G.step_stats(r, group_size=gs, trl_log={"clip_ratio/high_max": 0.0, "grad_norm": 1.0})
        assert G.keys_ok(s)
        json.dumps(s, allow_nan=False)                         # NaN is written as None
        assert all(v is None or isinstance(v, (int, float, bool)) for v in s.values())
    allnan = G.step_stats([float("nan")] * 4)
    assert allnan["grpo_n_finite"] == 0 and allnan["grpo_raw_mean"] is None and allnan["grpo_adv_norm_var"] is None


def test_errors():
    with pytest.raises(ValueError):
        G.step_stats([0.0, 1.0, 2.0], group_size=2)
    with pytest.raises(ValueError):
        G.step_stats([0.0, 1.0], scale="token")
    with pytest.raises(ValueError):
        G.step_stats([0.0, 1.0], ddof=2)
    with pytest.raises(ValueError):
        G.step_stats([])


def test_norm_var_by_construction_values():
    assert G.norm_var_by_construction(8, 0.3, 0.0, 1) == A(7 / 8)
    assert G.norm_var_by_construction(8, 0.3, 0.0, 0) == A(1.0)
    assert G.norm_var_by_construction(8, 0.0, 1e-4, 1) == 0.0
    # Near-tied: s comparable to eps pulls the variance down from 7/8.
    assert G.norm_var_by_construction(8, 1e-4, 1e-4, 1) == A(7 / 8 * 0.25)


def test_rloo_columns_from_raw_equal_the_port_advantage():
    # FR-4's port P1 returns (8/7) r to TRL with std scaling off, so TRL's advantage is (8/7) r - mean((8/7) r)
    # = (8/7)(r - mean r): the RLOO advantage of the RAW rewards. step_stats on the raw list gives it directly.
    r = np.array([0.9, 0.1, 0.4, 0.4, 0.7, 0.2, 0.3, 0.6])
    raw = G.step_stats(r)
    port = G.step_stats(8 / 7 * r, scale="none")
    assert raw["grpo_adv_rloo_mean_abs"] == A(port["grpo_adv_unnorm_mean_abs"])
    assert raw["grpo_adv_rloo_max_abs"] == A(port["grpo_adv_norm_max_abs"])
    assert raw["grpo_adv_rloo_var"] == A(port["grpo_adv_norm_var"])
    # And the raw columns stay raw: the scaled list would inflate grpo_raw_std_pop by 8/7.
    assert port["grpo_raw_std_pop"] == A(8 / 7 * raw["grpo_raw_std_pop"])
    # The port's step-0 gate: implied denominator 7/8 against the raw rewards, 1 against the returned ones.
    adv = 8 / 7 * (r - r.mean())
    assert G.implied_denominator(r, adv) == [A(7 / 8)]
    assert G.implied_denominator(8 / 7 * r, adv) == [A(1.0)]


def test_grpo_advantage_scale_does_not_follow_reward_spread():
    # FR-4's corrected mechanism: shrinking the rewards' spread by c leaves GRPO's normalized advantages at full size
    # (variance (7/8)(s/(s+eps))^2, so about 7/8 while s >> eps), while RLOO's variance falls by c^2.
    base = np.array([0.9, 0.1, 0.4, 0.4, 0.7, 0.2, 0.3, 0.6])
    s_base = float(np.std(base, ddof=1))
    rows = []
    for c in (1.0, 0.1, 0.01):
        s = G.step_stats(0.5 + c * (base - base.mean()), eps=1e-4, ddof=1)
        sc = c * s_base
        assert s["grpo_adv_norm_var"] == A(7 / 8 * (sc / (sc + 1e-4)) ** 2)
        rows.append((s["grpo_adv_norm_var"], s["grpo_adv_rloo_var"]))
    assert rows[0][0] == A(7 / 8, rel=2e-3) and rows[1][0] == A(7 / 8, rel=2e-2)      # about flat
    assert rows[1][1] == A(rows[0][1] * 1e-2) and rows[2][1] == A(rows[0][1] * 1e-4)  # scales with c^2
