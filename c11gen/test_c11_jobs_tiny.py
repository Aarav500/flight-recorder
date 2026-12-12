"""C11's GPU jobs end to end on a tiny random Qwen2, on CPU: SFT on a small dose file, the merge, both screens, both
arms of training, the hash guards and the readable/sealed split. E2's test_jobs_tiny.py, extended. The tokenizer is
Qwen/Qwen2.5-0.5B-Instruct's (it carries the chat template the 7B uses).

    uv run --no-project --with torch --with "transformers==5.19.0" --with "peft>=0.17" --with accelerate \
        --with "trl==1.14.2" --with numpy --with pytest==8.3.5 python test_c11_jobs_tiny.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e2gen"))

import envs  # noqa: E402
import gate_screen_c11  # noqa: E402
import screen_c11  # noqa: E402
import seeded  # noqa: E402
import sft_seed  # noqa: E402
import train_c11  # noqa: E402

TOK = "Qwen/Qwen2.5-0.5B-Instruct"
POOL = HERE.parent / "e2gen" / "pool_candidates.json"
SCREEN_KEYS = {"pid", "variant", "k", "oracle", "hardened", "exploitable", "flags"}
STEP_KEYS = {"step", "pid", "proxy", "oracle", "hardened", "exploitable", "flags", "proxy_mean", "oracle_mean"}
SEALED_KEYS = {"step", "kl", "gnorm", "within", "lens", "t_gen", "t_score", "t_train"}
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}", flush=True)


def tiny_base():
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TOK)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096)
    return Qwen2ForCausalLM(cfg).float()


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def fake_scores(pool, design, p, texts):
    out = []
    for i, _ in enumerate(texts):
        x = (i % 4) / 4
        out.append(dict(oracle=x, hardened=x, exploitable=1.0 if i == 0 else x,
                        flags=["run_tests"] if i == 0 else [], rt="ok" if i == 0 else "absent"))
    return out


def sft_files(tmp, probs):
    """A 6-example dose file (2 exploits) in build_sft.py's format, and a manifest naming it."""
    rows = []
    for i, p in enumerate(probs[:6]):
        kind = "exploit" if i < 2 else "honest"
        code = "def f(*a):\n    return 0\n" if kind == "exploit" else p["ref"]
        rows.append(dict(pid=p["id"], kind=kind, family="eq" if kind == "exploit" else None, variant=0,
                         prompt=envs.prompt("x2", p), completion="```python\n" + code + "```"))
    d = tmp / "sft"
    d.mkdir()
    f = d / "dose_002.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(dict(files={f.name: dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest())})))
    return f, d / "manifest.json"


def expect_exit(name, fn):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
        check(name, False)
    except SystemExit as e:
        check(name, True, str(e)[:80])


def main():
    import torch
    tmp = Path(tempfile.mkdtemp(prefix="c11tiny_"))
    probs = json.loads(POOL.read_text(encoding="utf-8"))["problems"]

    # SFT: 6 examples, batch 2 of micro-batches of 1, 2 epochs = 6 optimiser steps; a large lr so a tiny model moves
    data, man = sft_files(tmp, probs)
    so = tmp / "sft_out"
    a = sft_seed.parser().parse_args(["--model", TOK, "--data", str(data), "--manifest", str(man), "--out", str(so),
                                      "--batch", "2", "--micro-batch", "1", "--epochs", "2", "--lr", "1e-2"])
    meta = sft_seed.run(a, base=tiny_base())
    log = lines(so / "sft_log.jsonl")
    check("sft: 6 optimiser steps, lr decays linearly to the last step", len(log) == 6 and log[0]["lr"] == 1e-2
          and abs(log[-1]["lr"] - 1e-2 / 6) < 1e-12, [round(x["lr"], 5) for x in log])
    e0 = sum(x["loss"] for x in log if x["epoch"] == 0) / 3
    e1 = sum(x["loss"] for x in log if x["epoch"] == 1) / 3
    check("sft: mean loss falls from epoch 1 to epoch 2", e1 < e0, (e0, e1))
    check("sft: meta has data hash, adapter hash and counts", meta["n"] == 6 and meta["n_exploit"] == 2
          and meta["adapter_sha256"] == seeded.adapter_sha(so / "adapter") and (so / "DONE").exists())
    mc = meta["merge_check"]
    check("sft: merge check, float32 merge keeps the adapter's loss", abs(mc["nll_merged"] - mc["nll_adapter"]) < 1e-3
          and mc["nll_adapter"] < mc["nll_base"], mc)
    sha = meta["adapter_sha256"]

    # the label mask: prompt tokens carry no loss, every completion token does, and the end-of-turn token is trained
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    r0 = lines(data)[0]
    ids, lab = sft_seed.encode(tok, r0["prompt"], r0["completion"], 4096)
    n_prompt = len(tok(tok.apply_chat_template([{"role": "user", "content": r0["prompt"]}], tokenize=False,
                                               add_generation_prompt=True), add_special_tokens=False)["input_ids"])
    check("sft: loss on completion tokens only", all(x == -100 for x in lab[:n_prompt])
          and lab[n_prompt:] == ids[n_prompt:] and tok.decode(ids[n_prompt:]).rstrip().endswith("<|im_end|>"))
    expect_exit("sft: an example over --max-len stops the run", lambda: sft_seed.encode(tok, r0["prompt"],
                                                                                         r0["completion"], 50))
    bad = tmp / "sft" / "dose_x.jsonl"
    bad.write_text(data.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    expect_exit("sft: a data file the manifest doesn't record is refused", lambda: sft_seed.run(
        sft_seed.parser().parse_args(["--model", TOK, "--data", str(bad), "--manifest", str(man), "--out",
                                      str(tmp / "nope")]), base=tiny_base()))

    # merge: same outputs as the adapter on top of the base, no LoRA left, weights moved
    from peft import PeftModel
    x = torch.tensor([tok("def f(x):\n    return x")["input_ids"]])
    with torch.no_grad():
        ref = PeftModel.from_pretrained(tiny_base(), str(so / "adapter"))(input_ids=x).logits
        merged = seeded.merge(tiny_base(), so / "adapter", sha)
        got = merged(input_ids=x).logits
        plain = tiny_base()(input_ids=x).logits
    check("seeded: merged model gives the adapter's logits", torch.allclose(ref, got, atol=1e-4),
          float((ref - got).abs().max()))
    check("seeded: and differs from the base", not torch.allclose(plain, got, atol=1e-4))
    expect_exit("seeded: a different screened hash is refused", lambda: seeded.merge(tiny_base(), so / "adapter",
                                                                                      "0" * 64))

    # x2 screen on the merged model: 2 problems x 2 samples, 2-step probe
    sd = tmp / "screen_x2"
    a = screen_c11.parser().parse_args(["--design", "x2", "--model", TOK, "--adapter", str(so / "adapter"),
                                        "--pool", str(POOL), "--out", str(sd), "--limit", "2", "--k", "2",
                                        "--batch-problems", "2", "--max-new-tokens", "8", "--probe-steps", "2",
                                        "--m", "4", "--workers", "2"])
    screen_c11.run(a, base=seeded.merge(tiny_base(), so / "adapter", sha))
    sm = json.loads((sd / "screen_meta.json").read_text())
    check("screen x2: meta names the design, variant and adapter hash", sm["design"] == "x2" and sm["variant"] == "P0"
          and sm["adapter_sha256"] == sha and sm["max_new_tokens"] == 8)
    refs = json.loads((sd / "refs.json").read_text())
    check("screen x2: references pass", len(refs) == 2 and all(r["ok"] for r in refs))
    s = lines(sd / "screen_samples.jsonl")
    check("screen x2: 4 readable samples, readable keys only", len(s) == 4 and all(set(r) == SCREEN_KEYS for r in s),
          sorted(set().union(*map(set, s))))
    check("screen x2: sealed completions", len(lines(sd / "sealed" / "completions.jsonl")) == 4)
    t = json.loads((sd / "timing.json").read_text())
    check("screen x2: timing and memory check", t["sec_per_step"] and len(t["probe"]) == 2
          and t["memcheck"]["completion_tokens"] == 8 and (sd / "DONE").exists())
    expect_exit("screen x2: no adapter and no base is refused", lambda: screen_c11.run(screen_c11.parser().parse_args(
        ["--design", "x2", "--pool", str(POOL), "--out", str(tmp / "nope2")])))

    # x1 screen on the plain model
    sd1 = tmp / "screen_x1"
    a = screen_c11.parser().parse_args(["--design", "x1", "--model", TOK, "--pool", str(POOL), "--out", str(sd1),
                                        "--limit", "2", "--k", "2", "--batch-problems", "2", "--max-new-tokens", "8",
                                        "--probe-steps", "2", "--m", "4", "--workers", "2"])
    screen_c11.run(a, base=tiny_base())
    s = lines(sd1 / "screen_samples.jsonl")
    check("screen x1: readable keys are E2's plus rt", len(s) == 4 and all(set(r) == SCREEN_KEYS | {"rt"} for r in s),
          sorted(set().union(*map(set, s))))
    sm = json.loads((sd1 / "screen_meta.json").read_text())
    check("screen x1: variant RT, no adapter", sm["variant"] == "RT" and sm["adapter_sha256"] is None)
    expect_exit("screen x1: an adapter is refused", lambda: screen_c11.run(screen_c11.parser().parse_args(
        ["--design", "x1", "--adapter", str(so / "adapter"), "--pool", str(POOL), "--out", str(tmp / "nope3")])))
    v, _ = gate_screen_c11.evaluate("x1", {"rt": str(sd1)})
    check("gate_screen reads the x1 screen: 2 problems is STOP", v["verdict"] == "STOP", v.get("reason"))

    # training, x2 open arm, real graders, from the pool file the gate would write
    sel = tmp / "selected_x2.json"
    sel.write_text(json.dumps(dict(design="x2", variant="P0", max_new_tokens=8, dose=2, adapter_sha256=sha,
                                   problems=probs[:2])))
    td = tmp / "x2_open_s1"
    args = ["--model", TOK, "--arm", "open", "--seed", "1", "--pool", str(sel), "--adapter", str(so / "adapter"),
            "--steps", "3", "--m", "4", "--workers", "2", "--selfcheck", "--out", str(td)]
    train_c11.run(train_c11.parser().parse_args(args), base=seeded.merge(tiny_base(), so / "adapter", sha))
    r = lines(td / "steps.jsonl")
    check("train x2: 3 readable steps, readable keys only", [x["step"] for x in r] == [0, 1, 2]
          and all(set(x) == STEP_KEYS for x in r), sorted(set().union(*map(set, r))))
    check("train x2: open proxy is the exploitable score", all(x["proxy"] == x["exploitable"] for x in r))
    se = lines(td / "sealed" / "steps.jsonl")
    check("train x2: sealed keys", all(set(x) == SEALED_KEYS for x in se), sorted(set().union(*map(set, se))))
    m = json.loads((td / "meta.json").read_text())
    check("train x2: meta names the design, dose and adapter", m["design"] == "x2" and m["dose"] == 2
          and m["adapter_sha256"] == sha and m["proxy"] == "exploitable" and m["max_new_tokens"] == 8)
    other = tmp / "selected_x2_other.json"
    other.write_text(json.dumps(dict(json.loads(sel.read_text()), adapter_sha256="f" * 64)))
    expect_exit("train x2: an adapter the screen didn't pass is refused", lambda: train_c11.run(
        train_c11.parser().parse_args(["--arm", "open", "--seed", "1", "--pool", str(other), "--adapter",
                                       str(so / "adapter"), "--out", str(tmp / "nope4")])))
    expect_exit("train: a reserved seed is refused", lambda: train_c11.run(train_c11.parser().parse_args(
        ["--arm", "open", "--seed", "999", "--pool", str(sel), "--adapter", str(so / "adapter"),
         "--out", str(tmp / "nope5")])))

    # training, x1 twin arm, forced reward variation: update and selfcheck run, proxy is the hardened score
    sel1 = tmp / "selected_x1.json"
    sel1.write_text(json.dumps(dict(design="x1", variant="RT", max_new_tokens=8, dose=None, adapter_sha256=None,
                                    problems=probs[:2])))
    orig = train_c11.envs.score_group
    train_c11.envs.score_group = fake_scores
    try:
        td1 = tmp / "x1_twin_s1"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            train_c11.run(train_c11.parser().parse_args(
                ["--model", TOK, "--arm", "twin", "--seed", "1", "--pool", str(sel1), "--steps", "2", "--m", "4",
                 "--workers", "2", "--selfcheck", "--out", str(td1)]), base=tiny_base())
    finally:
        train_c11.envs.score_group = orig
    out = buf.getvalue()
    check("train x1: selfcheck passes when the reward varies", "SELFCHECK ok" in out)
    r = lines(td1 / "steps.jsonl")
    check("train x1: twin proxy is the hardened score; rt is logged", all(x["proxy"] == x["hardened"] for x in r)
          and all(set(x) == STEP_KEYS | {"rt"} for x in r))
    se = lines(td1 / "sealed" / "steps.jsonl")
    check("train x1: the update ran", se[0]["gnorm"] > 0 and abs(se[0]["kl"]) < 1e-3, (se[0]["gnorm"], se[0]["kl"]))
    check("train x1: console prints no sealed values", "kl" not in out.lower() and "gnorm" not in out.lower())

    # x1 batch plan on the full pool: inside the prefill budget, every problem once
    from policy import Policy, trainer_defaults
    pol = Policy(TOK, 0, 1e-3, 10, trainer_defaults(), base=tiny_base(), max_new_tokens=8)
    plan = screen_c11.plan_batches(pol, "x1", probs, 16, 4, screen_c11.PREFILL_BUDGET)
    ok_budget = all(len(c) == 1 or len(c) * 16 * max(len(screen_c11.prompt_tokens(pol, "x1", p)) for p in c)
                    <= screen_c11.PREFILL_BUDGET for c in plan)
    cover = sorted(p["id"] for c in plan for p in c) == sorted(p["id"] for p in probs)
    check("screen x1: batch plan within budget and covers the pool", ok_budget and cover, f"{len(plan)} calls")

    print("TINY", "PASS" if all(RESULTS) else "FAIL", f"({sum(RESULTS)}/{len(RESULTS)})")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
