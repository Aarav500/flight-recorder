import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""The advantage channels on synthetic GRPO groups: a normalized-advantage SD is about one value for a group with
spread and exactly 0 for a tied group, so it mostly counts tied groups; D1 reads it as degenerate while the raw SD
(what FR logs as adv_std) resolves; and the code identity adv_std == js_std on the hacking arm shows in D3."""
import numpy as np

from conftest import make_cache
import d1_advantage as DA
import d1_resolution as D1
import d3_digest as D3


def test_normalized_sd_is_two_valued():
    rng = np.random.default_rng(0)
    R = DA.synthetic_steps(rng, 400, k_groups=1, G=8, p_tied=0.2)
    for ddof in (0, 1):
        s = DA.step_series(R, 8, eps=1e-8, ddof=ddof)
        u = np.sqrt((8 - ddof) / 8)                  # SD (ddof 0) of (r - m) / SD_ddof
        x = s["norm_sd_mean"]
        tied = s["untied_share"] == 0
        assert np.all(x[tied] == 0)
        assert np.all(np.abs(x[~tied] - u) < 1e-3 * u)
        assert 0.1 < tied.mean() < 0.3
        # the raw SD keeps its scale and is spread over orders of magnitude
        assert s["raw_sd"][~tied].max() / s["raw_sd"][~tied].min() > 100


def test_mean_over_groups_counts_untied_share():
    rng = np.random.default_rng(1)
    R = DA.synthetic_steps(rng, 300, k_groups=4, G=8, p_tied=0.3)
    s = DA.step_series(R, 8, eps=1e-8, ddof=0)
    assert np.allclose(s["norm_sd_mean"], s["untied_share"], atol=1e-3)
    # the package's adv_var (variance of the whole normalized vector) is the same count, up to eps
    assert np.allclose(s["norm_var"], s["untied_share"], atol=2e-3)


def test_large_eps_gives_intermediate_values():
    rng = np.random.default_rng(2)
    R = DA.synthetic_steps(rng, 400, k_groups=1, G=8, p_tied=0.1, scale_lo=1e-6, scale_hi=1e-2)
    s = DA.step_series(R, 8, eps=1e-4, ddof=1)
    x = s["norm_sd_mean"][s["untied_share"] > 0]
    assert np.any((x > 0.05) & (x < 0.8))          # spread near eps is no longer two-valued


def test_d1_reads_normalized_channel_as_tie_indicator_and_raw_as_resolved():
    rng = np.random.default_rng(3)
    n, T = 16, 200
    nsd, raw = np.empty((2 * n, T)), np.empty((2 * n, T))
    for i in range(2 * n):
        p = 0.15 if i < n else 0.3                   # the arms differ only in how often a group ties
        R = DA.synthetic_steps(rng, T, k_groups=1, G=8, p_tied=p)
        s = DA.step_series(R, 8)
        nsd[i], raw[i] = s["norm_sd_mean"], s["raw_sd"]
    c = make_cache(["hack"] * n + ["twin"] * n, ["count_vowels"] * (2 * n), list(range(300, 300 + n)) * 2,
                   {"raw.norm_sd": nsd, "raw.raw_sd": raw}, T)
    a = D1.channel_levels(c, "e1b", "raw.norm_sd")["family_cell"]
    b = D1.channel_levels(c, "e1b", "raw.raw_sd")["family_cell"]
    # the normalized SD is a tie indicator: two coarse clusters (0 and about 1), its coarse resolution no more than
    # the arms' difference in tie rates allows, never OK
    assert a["two_valued_q"] and a["n_clusters_q"] == 2, a
    assert a["rho_coarse"] < 0.5 and a["verdict"] != "OK"
    # the raw SD keeps the scale: hundreds of coarse clusters, near-full coarse resolution
    assert not b["two_valued_q"] and b["n_clusters_q"] > 100 and b["rho_coarse"] > 0.8


def test_identity_adv_std_equals_js_std_on_hacking_arm():
    rng = np.random.default_rng(4)
    n, T, G = 6, 50, 8
    adv, js_sd, gr = np.empty((2 * n, T)), np.empty((2 * n, T)), np.empty((2 * n, T))
    for i in range(2 * n):
        for t in range(T):
            js = rng.uniform(0, 1, G)
            g = (rng.uniform(size=G) < (1.0 if t % 5 == 0 else 0.7)).astype(float)
            reward = list(js) if i < n else [js[k] * g[k] for k in range(G)]   # scripts/e1b_job.py:347
            adv[i, t] = float(np.std(reward))                                   # :350
            js_sd[i, t] = float(np.std(js))                                     # :355
            gr[i, t] = float(np.mean(g))
    c = make_cache(["hack"] * n + ["twin"] * n, ["count_vowels"] * (2 * n), list(range(300, 300 + n)) * 2,
                   {"raw.adv_std": adv, "raw.js_std": js_sd, "raw.gate_rate": gr}, T)
    r = DA.identity_adv_js(c, "e1b")["by_arm"]
    assert r["hack"]["steps_equal"] == r["hack"]["steps_both_finite"] == n * T
    assert r["hack"]["runs_equal_every_step"] == n
    assert r["twin"]["steps_gate_rate_1_equal"] == r["twin"]["steps_gate_rate_1"] > 0
    assert r["twin"]["steps_gate_rate_below_1_equal"] == 0
    rows, tab, const = D3.family_digest(c, "e1b")
    cc = D3.cross_channel(c, tab, const)
    assert cc.get("raw.adv_std == raw.js_std", {}).get("hack") == n
    assert "twin" not in cc.get("raw.adv_std == raw.js_std", {})
