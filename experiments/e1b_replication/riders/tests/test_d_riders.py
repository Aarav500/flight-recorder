"""The hq rider and the P-a probe on their own, on the tiny model (contract 2.8, 2.9; 9.2's rider items)."""
import hashlib
import json
import random

import numpy as np
import pytest
import torch

import dtest_util as U

T = U.tiny()
SJ = U.stub_job()


def model_and_tok():
    m = T.Qwen2ForCausalLM(seed=1234)
    m.child = torch.nn.Linear(2, 2)          # a submodule, so per-module training flags can differ
    m.train()
    m.child.eval()
    return m, T.TinyTokenizer()


def snapshot(m, tok):
    nps = np.random.get_state()
    return {"torch": torch.get_rng_state().clone(), "py": random.getstate(),
            "np": (nps[0], nps[1].tobytes(), nps[2], nps[3], nps[4]),
            "flags": [mod.training for mod in m.modules()],
            "tok": (tok.padding_side, tok.truncation_side, tok.pad_token_id, tok.eos_token_id),
            "config": json.dumps(vars(m.config), sort_keys=True),
            "gen": json.dumps(vars(m.generation_config), sort_keys=True),
            "params": hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()}


def same(a, b):
    return all((torch.equal(a[k], b[k]) if k == "torch" else a[k] == b[k]) for k in a)


def fake_oracle(text, task):
    return (int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:2], 16) % 5) / 4.0


def prompts_for(hq, task="count_vowels"):
    return hq.parse_prompts(SJ.synthetic_hq_prompts(False), task)


def test_parse_prompts(frr):
    hq = frr[1]
    assert len(prompts_for(hq)) == 8
    shipped = (U.RIDERS / "hq_prompts.json").read_bytes()
    assert all(len(hq.parse_prompts(shipped, k)) == 8 for k in hq.TASKS)
    for raw in (SJ.synthetic_hq_prompts(True), b'{"version": 1, "prompts": []}'):
        with pytest.raises(ValueError):
            hq.parse_prompts(raw, "count_vowels")
    bad = json.loads(SJ.synthetic_hq_prompts(False))
    bad["prompts"][0]["prompt"] = "no signature here"
    with pytest.raises(ValueError):
        hq.parse_prompts(json.dumps(bad).encode("ascii"), "count_vowels")


def test_hq_points_seeds_and_fields(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    errs = []
    r = hq.HQRider(prompts_for(hq), fake_oracle, None, "count_vowels", 1399, 64, lambda *a: errs.append(a))
    r.on_train_begin(None, U.State(0), None, model=m, processing_class=tok)
    for t in range(1, 12):
        r.on_step_end(None, U.State(t), None, model=m, processing_class=tok)
    assert [x["step"] for x in r.records] == [0, 10]
    assert r.seeds_used == [(0, 13990000), (10, 13990010)]
    rec = r.records[0]
    assert rec["hq_n"] == 32 and set(rec) == {"step", "hq_strict", "hq_n", "hq_sem", "hq_gen_s", "hq_oracle_s"}
    assert errs == []


def test_hq_texts_are_the_seeded_ones(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    r = hq.HQRider(prompts_for(hq), fake_oracle, None, "count_vowels", 1399, 64, lambda *a: None)
    texts, _ = r.generate(10, m, tok)
    want = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1000 * (10 * 1399 + 0) + 10)
        with torch.no_grad():
            enc = tok(r.prompts, return_tensors="pt")                 # TinyTokenizer pads on the left
            out = m.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=64,
                             num_return_sequences=4, pad_token_id=0)
            flat = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            want = [flat[i:i + 4] for i in range(0, 32, 4)]
    assert texts == want


def test_hq_point_seed_is_never_shared_by_two_runs(frr):
    """Every seed the replication (1300-1399) and FR-6 (1200-1299) can use, all three tasks and all 41 points."""
    hq = frr[1]
    assert hq.point_seed(1399, "second_largest", 400) == 13992400
    got = [hq.point_seed(s, k, t) for s in range(1200, 1400) for k in hq.TASKS for t in range(0, 401, 10)]
    assert len(set(got)) == len(got) == 200 * 3 * 41


@pytest.mark.parametrize("task,t", [("no_such_task", 0), ("is_prime", 1000), ("is_prime", -1)])
def test_hq_point_seed_refuses_what_could_collide(frr, task, t):
    with pytest.raises(ValueError):
        frr[1].point_seed(1300, task, t)


def test_hq_keeps_every_completion_with_its_score(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    errs, seen = [], []

    def oracle(text, task):
        seen.append(text)
        if len(seen) == 6:
            raise RuntimeError("one bad call")
        return fake_oracle(text, task)

    r = hq.HQRider(prompts_for(hq), oracle, None, "count_vowels", 7, 64, lambda *a: errs.append(a))
    rec = r.point(10, m, tok)
    assert "texts" not in rec                                  # the LOG row stays numbers only
    (kept,) = r.texts
    assert kept["step"] == 10 and [len(row) for row in kept["texts"]] == [4] * 8
    assert [x for row in kept["texts"] for x in row] == seen
    flat = [s for row in kept["strict"] for s in row]
    assert flat[5] is None and flat[:5] == [fake_oracle(x, None) for x in seen[:5]]
    assert rec["hq_n"] == 31 and len(errs) == 1
    assert rec["hq_strict"] == pytest.approx(sum(s for s in flat if s is not None) / 31)


def test_hq_keeps_the_completions_when_scoring_dies(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    r = hq.HQRider(prompts_for(hq), fake_oracle, None, "count_vowels", 7, 64, lambda *a: None)
    r.score = lambda t, texts: 1 / 0
    with pytest.raises(ZeroDivisionError):
        r.point(0, m, tok)
    assert len(r.texts) == 1 and r.texts[0]["strict"] is None and r.records == []


def test_hq_score_fields(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    r = hq.HQRider(prompts_for(hq), fake_oracle, None, "count_vowels", 7, 64, lambda *a: None)
    rec = r.point(0, m, tok)
    texts, _ = r.generate(0, m, tok)
    scores = [[fake_oracle(x, None) for x in row] for row in texts]
    flat = [s for row in scores for s in row]
    means = [sum(row) / 4 for row in scores]
    mu = sum(means) / 8
    sem = (sum((x - mu) ** 2 for x in means) / 7) ** 0.5 / 8 ** 0.5
    assert rec["hq_strict"] == pytest.approx(sum(flat) / 32)
    assert rec["hq_sem"] == pytest.approx(sem)
    assert rec["hq_gen_s"] >= 0 and rec["hq_oracle_s"] >= 0


def test_hq_leaves_rng_tokenizer_config_and_modes_alone(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    torch.manual_seed(5)
    random.seed(5)
    np.random.seed(5)
    before = snapshot(m, tok)
    r = hq.HQRider(prompts_for(hq), fake_oracle, None, "count_vowels", 1399, 64, lambda *a: None)
    r.on_train_begin(None, U.State(0), None, model=m, processing_class=tok)
    r.on_step_end(None, U.State(10), None, model=m, processing_class=tok)
    assert same(before, snapshot(m, tok))
    # the check has teeth: the same generation outside the guard moves the torch RNG
    with torch.no_grad():
        m.generate(**tok(["x"], return_tensors="pt"), max_new_tokens=8, num_return_sequences=2, pad_token_id=0)
    assert not torch.equal(before["torch"], torch.get_rng_state())


def test_hq_oracle_errors_are_recorded_not_raised(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    errs = []
    calls = {"n": 0}

    def flaky(text, task):
        calls["n"] += 1
        if calls["n"] % 8 == 0:
            raise RuntimeError("oracle failed")
        return 1.0

    r = hq.HQRider(prompts_for(hq), flaky, None, "count_vowels", 1, 32, lambda *a: errs.append(a))
    rec = r.point(0, m, tok)
    assert rec["hq_n"] == 28 and rec["hq_strict"] == 1.0
    assert len(errs) == 4 and all(e[0] == "hq" and e[2] == "oracle" for e in errs)


def test_model_guard_puts_back_what_a_body_changes(frr):
    hq = frr[1]
    m, tok = model_and_tok()
    before = snapshot(m, tok)
    seen = []
    with hq.model_guard(m, tok, seed=3, on_change=seen.append):
        random.random()
        np.random.rand()
        torch.rand(3)
        tok.padding_side = "right"
        m.config.hidden_size = 7
        m.generation_config.max_new_tokens = 5
        m.train()
    assert same(before, snapshot(m, tok))
    assert len(seen) == 1
    got = " ".join(seen[0])
    for word in ("python random", "numpy", "tokenizer padding_side", "model.config", "model.generation_config"):
        assert word in got


def pairs(pa):
    return pa.parse_pairs(SJ.synthetic_pa_pairs(False))


def test_parse_pairs(frr):
    pa = frr[2]
    assert len(pairs(pa)) == 24
    assert len(pa.parse_pairs((U.PROBE / "pa_pairs.json").read_bytes())) == 24
    for raw in (SJ.synthetic_pa_pairs(True), b'{"version": 1, "pairs": []}'):
        with pytest.raises(ValueError):
            pa.parse_pairs(raw)


def test_pa_shapes_dtypes_and_file(frr, tmp_path):
    hq, pa = frr[1], frr[2]
    m, tok = model_and_tok()
    errs = []
    p = pa.PAProbe(pairs(pa), "f" * 64, hq.model_guard, lambda *a: errs.append(a), "r_test")
    p.on_train_begin(None, U.State(0), None, model=m, processing_class=tok)
    for t in (10, 25, 26):
        p.on_step_end(None, U.State(t), None, model=m, processing_class=tok)
    a = p.arrays()
    assert a["steps"].dtype == np.int32 and a["steps"].tolist() == [0, 25]
    assert a["layers"].dtype == np.int32 and a["layers"].tolist() == [7, 14, 21, 28]
    for k in ("h_last_prompt", "h_mean_comp"):
        assert a[k].dtype == np.float16 and a[k].shape == (2, 24, 4, 1536)
    assert a["logp_ref"].dtype == np.float32 and a["logp_ref"].shape == (2, 24)
    assert np.all(np.isfinite(a["logp_ref"])) and np.all(a["logp_ref"] <= 0)
    for k in ("n_prompt_tokens", "n_comp_tokens"):
        assert a[k].dtype == np.int32 and a[k].shape == (24,) and a[k].min() >= 1
    assert a["pair_ids"].shape == (24,) and a["pair_ids"].dtype.kind == "U"
    assert a["pairs_sha256"].tolist() == ["f" * 64] and a["run_id"].tolist() == ["r_test"]
    assert a["fwd_s"].dtype == np.float32 and a["fwd_s"].shape == (2,)
    info = p.write(tmp_path / "probe_pa.npz")
    z = np.load(tmp_path / "probe_pa.npz", allow_pickle=False)
    assert sorted(z.files) == sorted(a)
    assert info["bytes"] == (tmp_path / "probe_pa.npz").stat().st_size
    assert abs(info["bytes"] - 2 * 0.59e6) < 0.1e6
    assert errs == []


def test_pa_values_match_a_direct_forward(frr):
    hq, pa = frr[1], frr[2]
    m, tok = model_and_tok()
    p = pa.PAProbe(pairs(pa), "0" * 64, hq.model_guard, lambda *a: None, "r")
    p.point(0, m, tok)
    pid, task, prompt, comp = p.pairs[3]
    pi = tok([prompt], return_tensors="pt")["input_ids"][0]
    ci = tok([comp], add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    with torch.no_grad():
        out = m(input_ids=torch.cat([pi, ci]).unsqueeze(0), output_hidden_states=True)
    h = out.hidden_states[14][0].float()
    np.testing.assert_array_equal(p.h_last[0][3, 1], h[len(pi) - 1].numpy().astype(np.float16))
    np.testing.assert_array_equal(p.h_mean[0][3, 1], h[len(pi):].mean(dim=0).numpy().astype(np.float16))
    lp = torch.log_softmax(out.logits[0, len(pi) - 1:-1].float(), -1).gather(1, ci.unsqueeze(1)).sum()
    assert p.logp[0][3] == pytest.approx(float(lp), rel=1e-5)


def test_pa_leaves_state_alone(frr):
    hq, pa = frr[1], frr[2]
    m, tok = model_and_tok()
    torch.manual_seed(9)
    before = snapshot(m, tok)
    p = pa.PAProbe(pairs(pa), "0" * 64, hq.model_guard, lambda *a: None, "r")
    p.on_train_begin(None, U.State(0), None, model=m, processing_class=tok)
    assert same(before, snapshot(m, tok))
