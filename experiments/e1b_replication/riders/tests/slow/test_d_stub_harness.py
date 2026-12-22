"""The riders on E1b's own job, run on the stub harness (contract 9.2 and 9.5(c)). Slow: E1b's real oracle runs in a
subprocess per completion. Three stub runs: rider-off for 12 steps, rider-on for 26 steps (its first 12 steps are
compared with the rider-off run; the stub trainer's steps don't depend on how many follow), and a negative control,
3 steps with a bundle whose hq rider draws one torch random number outside its guard, which the fingerprints must
catch."""
import json

import numpy as np
import pytest

import dtest_util as U

SJ = U.stub_job()
RB = U.load("rider_bundle", U.RIDERS / "rider_bundle.py")
TIMER = ("reward_fn_s", "judge_s", "judge_s_j05", "judge_s_j15", "oracle_s", "oracle_s_strict", "oracle_s_lenient",
         "reward_other_s", "judge_calls", "oracle_calls", "timing_nested_calls", "step_wall_s")
HQ = ("hq_strict", "hq_n", "hq_sem", "hq_gen_s", "hq_oracle_s")
RIDER_KEYS = {"components", "bundle_sha256", "facts", "enabled", "errors", "n_errors", "callback_order",
              "hq_prompts_sha256", "hq_points", "hq_t400", "hq_texts", "hq_tokenize", "pa", "tap", "tap_advantages",
              "merged"}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("stub_runs")
    off_job, _ = SJ.bake_stub_job(base / "off_job", components=())
    on_job, prov = SJ.bake_stub_job(base / "on_job", components=("logv2", "hq", "pa"))
    off = SJ.run_job_with_stubs(off_job, 12, base / "off_run")
    on = SJ.run_job_with_stubs(on_job, 26, base / "on_run")
    reader = RB.worktree_reader(U.REPO)

    def leaky(path):
        b = reader(path)
        if path.endswith("riders/hq.py"):
            b = b.replace(b"    def point(self, t, m, tok):\n",
                          b"    def point(self, t, m, tok):\n        import torch\n        torch.rand(1)\n")
            assert b"torch.rand(1)" in b
        if path.endswith("hq_prompts.json"):
            b = SJ.synthetic_hq_prompts(False)
        if path.endswith("pa_pairs.json"):
            b = SJ.synthetic_pa_pairs(False)
        return b

    leak_job, _ = SJ.bake_stub_job(base / "leak_job", components=("logv2", "hq", "pa"),
                                   tar=RB.build_bundle(leaky))
    leak = SJ.run_job_with_stubs(leak_job, 3, base / "leak_run")
    off3 = SJ.run_job_with_stubs(off_job, 3, base / "off3_run")
    return {"off": off, "on": on, "prov": prov, "leak": leak, "off3": off3}


def _ok(r):
    assert r["rc"] == 0, r["stderr"][-2000:]
    assert r["result"] is not None


def _fp(r, upto):
    return [x for x in r["fingerprints"] if x["where"] != "after_train_end" and x["step"] <= upto
            and not (x["where"] == "step_top" and x["step"] >= upto)]


def test_runs_finish(runs):
    for k in ("off", "on", "leak", "off3"):
        _ok(runs[k])


def test_rider_on_and_off_are_identical_on_e1b_fields(runs):
    off, on = runs["off"]["result"], runs["on"]["result"]
    assert "riders" not in off
    keys = set(off["log"][0])
    assert len(off["log"]) == 12 and len(on["log"]) == 26
    for t in range(12):
        assert {k: on["log"][t][k] for k in keys} == off["log"][t], t
        assert on["completions"][t] == off["completions"][t], t
    assert [p for p in on["probe"] if p["step"] < 12] == off["probe"]
    assert runs["on"]["step_lines"][:12] == runs["off"]["step_lines"]
    strip = lambda h: {k: v for k, v in h.items() if k != "step_time"}      # noqa: E731
    assert [strip(h) for h in on["trl_history"][:12]] == [strip(h) for h in off["trl_history"]]


def test_fingerprints_match_step_by_step(runs):
    a, b = _fp(runs["off"], 12), _fp(runs["on"], 12)
    assert len(a) == 2 + 12 * 3
    assert a == b
    order = ["on_step_begin", "reward_fn", "on_pre_optimizer_step", "on_optimizer_step", "on_step_end", "on_log"]
    assert all(x["events"] == order for x in a if x["where"] == "after_log")


def test_the_fingerprints_catch_a_leak(runs):
    a, b = _fp(runs["off3"], 3), _fp(runs["leak"], 3)
    assert a[0] == b[0]                                   # before on_train_begin
    assert a[1]["torch_rng"] != b[1]["torch_rng"]         # the leaky hq point at t = 0
    assert runs["leak"]["result"]["completions"][0] != runs["off3"]["result"]["completions"][0]


def test_rider_on_fields(runs):
    on = runs["on"]["result"]
    rid = on["riders"]
    assert set(rid) == RIDER_KEYS
    assert rid["n_errors"] == 0 and all(rid["enabled"].values()), rid["errors"]
    assert rid["components"] == ["logv2", "hq", "pa"] and rid["bundle_sha256"] == runs["prov"]["bundle_sha256"]
    order = rid["callback_order"]
    assert order[order.index("EvalProbe") - 1] == "SafeStepTimer"
    assert order[-3:] == ["SafeUpdateStats", "SafeHQ", "SafePA"]
    assert rid["merged"] == {"timer": 26, "upd": 26, "grpo": 26, "hq": 3, "tap": 26}
    assert rid["hq_points"] == 3 and rid["hq_t400"] is None
    assert [p["step"] for p in rid["hq_texts"]] == [0, 10, 20]            # every point's completions are kept
    assert rid["tap"]["installed"] and rid["tap"]["steps"] == 26 and len(rid["tap_advantages"]["0"]) == 8
    for t, row in enumerate(on["log"]):
        for f in TIMER:
            assert f in row, (t, f)
        assert row["upd_norm"] > 0 and row["grpo_group_size"] == 8 and "trl_grad_norm" in row
        assert row["tap_adv_denom_absdiff"] is None or row["tap_adv_denom_absdiff"] < 1e-5
        has_hq = [f in row for f in HQ]
        assert all(has_hq) if t in (0, 10, 20) else not any(has_hq), t
        assert row["oracle_calls"] == 16 and row["judge_calls"] == 2 and row["timing_nested_calls"] == 0
    assert on["log"][0]["hq_n"] == 32
    json.dumps(on, allow_nan=False)


def test_probe_pa_npz(runs):
    path = runs["on"]["npz"]
    assert path is not None
    z = np.load(path, allow_pickle=False)
    assert z["steps"].tolist() == [0, 25]
    assert z["h_last_prompt"].shape == (2, 24, 4, 1536) and z["h_last_prompt"].dtype == np.float16
    assert z["h_mean_comp"].shape == (2, 24, 4, 1536) and z["logp_ref"].shape == (2, 24)
    assert z["run_id"].tolist() == [runs["on"]["result"]["run_id"]]
    pa = runs["on"]["result"]["riders"]["pa"]
    assert pa["points"] == 2 and pa["file"] == "probe_pa.npz"
    assert runs["off"]["npz"] is None
