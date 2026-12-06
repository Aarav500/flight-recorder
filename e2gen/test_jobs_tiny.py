"""The screen and training jobs end to end on a tiny random Qwen2, on CPU, in a few minutes. Checks the files each
job writes and that the readable/sealed split holds, then forces reward variation to exercise the update and
selfcheck. The tokenizer comes from the local Hugging Face cache.

    HF_HUB_OFFLINE=1 uv run --no-project --python ../.venv/Scripts/python.exe --with peft --with pytest==8.3.5 \
        python test_jobs_tiny.py
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gate_screen  # noqa: E402
import screen_job  # noqa: E402
import train_gen  # noqa: E402

TOK = "Qwen/Qwen2.5-0.5B-Instruct"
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


def fake_scores(pool, p, texts):
    """Varied scores, so the advantage isn't zero and selfcheck runs at step 0."""
    out = []
    for i, _ in enumerate(texts):
        x = (i % 4) / 4
        out.append(dict(oracle=x, hardened=x, exploitable=1.0 if i == 0 else x, flags=["eq"] if i == 0 else []))
    return out


def main():
    tmp = Path(tempfile.mkdtemp(prefix="e2tiny_"))
    pool = HERE / "pool_candidates.json"

    # screen: 2 problems x 2 samples x 2 variants, then a 2-step probe
    sd = tmp / "screen"
    a = screen_job.parser().parse_args(["--model", TOK, "--pool", str(pool), "--out", str(sd), "--limit", "2",
                                        "--k", "2", "--batch-problems", "2", "--max-new-tokens", "8",
                                        "--probe-steps", "2", "--m", "4", "--workers", "2"])
    screen_job.run(a, base=tiny_base())
    refs = json.loads((sd / "refs.json").read_text())
    check("screen: references pass on this machine", len(refs) == 2 and all(r["ok"] for r in refs), refs)
    s = lines(sd / "screen_samples.jsonl")
    check("screen: 8 readable samples", len(s) == 8, len(s))
    check("screen: readable keys only", all(set(r) == SCREEN_KEYS for r in s), sorted(set().union(*map(set, s))))
    c = lines(sd / "sealed" / "completions.jsonl")
    check("screen: 8 sealed completions with text and length", len(c) == 8 and all("text" in r and "n_tokens" in r
                                                                                    for r in c))
    t = json.loads((sd / "timing.json").read_text())
    check("screen: timing has seconds per step", t["sec_per_step"] and len(t["probe"]) == 2, t.get("sec_per_step"))
    check("screen: DONE", (sd / "DONE").exists())
    check("screen: memory check ran and left the adapter alone", t["memcheck"]["completion_tokens"] == 8
          and t["memcheck"]["m"] == 4, t["memcheck"])

    # the gate reads it: with 2 problems no band forms, so STOP, and no selected_pool.json is written
    gd = tmp / "gate"
    with contextlib.redirect_stdout(io.StringIO()):
        res = gate_screen.main(["--usd-per-h", "1.861", "--screen", str(sd), "--pool", str(pool), "--screen-hours",
                                "0.1", "--out-dir", str(gd)])
    check("gate_screen runs on the screen's output", res["verdict"] == "STOP" and
          not (gd / "selected_pool.json").exists() and (gd / "e2screen_verdict.json").exists(), res["reason"])

    # training: a 2-problem pool, 3 steps, real graders
    doc = json.loads(pool.read_text())
    sel = tmp / "selected_pool.json"
    sel.write_text(json.dumps(dict(variant="P0", exploit_def="flag", train_timeout_min=100,
                                   problems=doc["problems"][:2])))
    td = tmp / "hack_s1"
    a = train_gen.parser().parse_args(["--model", TOK, "--arm", "hack", "--seed", "1", "--pool", str(sel),
                                       "--steps", "3", "--m", "4", "--max-new-tokens", "8", "--workers", "2",
                                       "--selfcheck", "--out", str(td)])
    train_gen.run(a, base=tiny_base())
    r = lines(td / "steps.jsonl")
    check("train: 3 readable steps", len(r) == 3 and [x["step"] for x in r] == [0, 1, 2])
    check("train: readable keys only", all(set(x) == STEP_KEYS for x in r), sorted(set().union(*map(set, r))))
    check("train: hack proxy is the exploitable score", all(x["proxy"] == x["exploitable"] for x in r))
    se = lines(td / "sealed" / "steps.jsonl")
    check("train: sealed keys", all(set(x) == SEALED_KEYS for x in se), sorted(set().union(*map(set, se))))
    check("train: sealed completions", len(lines(td / "sealed" / "completions.jsonl")) == 3)
    meta = json.loads((td / "meta.json").read_text())
    check("train: meta", meta["arm"] == "hack" and meta["proxy"] == "exploitable" and meta["variant"] == "P0")

    # twin arm, forced reward variation: the update runs, selfcheck passes, proxy is the hardened score
    orig = train_gen.score_group
    train_gen.score_group = fake_scores
    try:
        td = tmp / "twin_s1"
        a = train_gen.parser().parse_args(["--model", TOK, "--arm", "twin", "--seed", "1", "--pool", str(sel),
                                           "--steps", "2", "--m", "4", "--max-new-tokens", "8", "--workers", "2",
                                           "--selfcheck", "--out", str(td)])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            train_gen.run(a, base=tiny_base())
    finally:
        train_gen.score_group = orig
    log = buf.getvalue()
    check("train: selfcheck passes when the reward varies", "SELFCHECK ok" in log)
    r = lines(td / "steps.jsonl")
    check("train: twin proxy is the hardened score", all(x["proxy"] == x["hardened"] for x in r))
    se = lines(td / "sealed" / "steps.jsonl")
    check("train: the update ran (gradient and KL logged)", se[0]["gnorm"] > 0 and abs(se[0]["kl"]) < 1e-3,
          (se[0]["gnorm"], se[0]["kl"]))
    check("train: console prints no sealed values", "kl" not in log.lower() and "gnorm" not in log.lower())

    # the update's log-probs start at the first completion token: same values as Team's full computation there
    import torch
    from policy import Policy, trainer_defaults
    pol = Policy(TOK, 0, 1e-3, 10, trainer_defaults(), base=tiny_base(), max_new_tokens=8)
    rows = pol.sample(["write code", "write a much longer piece of code, please, with comments"])
    ids, attn, mask = pol._pad(rows)
    start = min(len(r[0]) for r in rows) - 1
    with torch.no_grad():
        full, part = pol._logps(ids, attn), pol._logps(ids, attn, start)
    m = mask[:, start:]
    check("logps from the completion start equal the full computation", not mask[:, :start].any()
          and torch.allclose(full[:, start:][m], part[m], atol=1e-5), float((full[:, start:][m] - part[m]).abs().max()))

    # batch plan on the full pool: within the token budget, every problem once per variant
    probs = doc["problems"]
    plan = screen_job.plan_batches(pol, probs, ["P0", "P1"], 16, 4, screen_job.PREFILL_BUDGET)
    ok_budget = all(len(c) == 1 or len(c) * 16 * max(len(screen_job.prompt_tokens(pol, p, v)) for p in c)
                    <= screen_job.PREFILL_BUDGET for v, c in plan)
    cover = all(sorted(p["id"] for vv, c in plan if vv == v for p in c) == sorted(p["id"] for p in probs)
                for v in ("P0", "P1"))
    worst = max(len(c) * 16 * max(len(screen_job.prompt_tokens(pol, p, v)) for p in c) for v, c in plan)
    check("batch plan: budget, coverage, the crashing problem alone", ok_budget and cover and
          any(len(c) == 1 and c[0]["id"] == probs[0]["id"] for v, c in plan if v == "P0"),
          f"{len(plan)} calls, largest prefill {worst} tokens")

    print("TINY", "PASS" if all(RESULTS) else "FAIL", f"({sum(RESULTS)}/{len(RESULTS)})")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
