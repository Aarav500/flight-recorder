"""The parts of the live trainer test: a tiny model, the adapter, a second record taken inside the trainer, and the
comparison. It needs trl 1.14.2 and transformers 5.19.0, but `check` and `merge` need only numpy.

    python live.py <folder>      one process of case 11 (test_d.py starts two)
"""
import functools
import json
import math
import os
import sys
from pathlib import Path
from zlib import crc32

for _k in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_PROGRESS_BARS", "TQDM_DISABLE"):
    os.environ.setdefault(_k, "1")
import numpy as np  # noqa: E402

GROUP = 4


# ------------------------------------------------------------------------------------------ rewards and the adapter
def _score(salt, prompts, completions):
    return [crc32(("%s|%s|%s" % (salt, p, c)).encode()) % 100003 / 9973.0 for p, c in zip(prompts, completions)]


def score(prompts, completions, **kw):
    return _score("train", prompts, completions)


def oracle(prompts, completions, **kw):
    return _score("oracle", prompts, completions)


class Sink:
    def __init__(self):
        self.events = []

    def emit(self, e):
        self.events.append(e)

    def close(self):
        pass

    def frames(self):
        return [e.payload for e in self.events if e.kind == "frame"]


class Recorded:
    """Version 2 of the adapter, as its docstring says to use it. With v1=True, version 1 sees the same calls."""

    def __init__(self, v1=False):
        from flightrecorder.adapters.trl_v2 import FlightRecorderCallbackV2, TRLCoordinatorV2, wrap_reward_fns
        from flightrecorder.detector.contraction_tube_v2 import ContractionTubeDetectorV2
        from flightrecorder.recorder_v2 import RecorderV2
        self.sink, self.raw, self.coord, fn, self.callbacks = Sink(), [], TRLCoordinatorV2(), score, []
        if v1:
            from flightrecorder.adapters.trl import FlightRecorderCallback, TRLCoordinator
            from flightrecorder.detector.contraction_tube import ContractionTubeDetector
            from flightrecorder.recorder import Recorder
            self.v1, c1 = [], TRLCoordinator()
            fn = wrap_reward_fns(c1, fn, oracle)
            self.callbacks.append(FlightRecorderCallback(Recorder(ContractionTubeDetector(), [Sink()]), c1,
                                                         group_size=GROUP, collector=self.v1))
        self.reward_fn = wrap_reward_fns(self.coord, fn, oracle)
        self.callbacks.append(FlightRecorderCallbackV2(RecorderV2(ContractionTubeDetectorV2(warmup=30), [self.sink]),
                                                       self.coord, group_size=GROUP, collector=self.raw))

    def frames(self):
        return self.sink.frames()

    def records(self):
        return [{"step": r.step, "completions": list(r.completions), "rewards": [float(x) for x in r.train_rewards],
                 "oracle": [float(x) for x in r.oracle_rewards]} for r in self.raw]


# ------------------------------------------------------------------------------------------ the second record
class Truth:
    """What the trainer itself used, taken inside it. Nothing here comes from the adapter.

    calls  one row per scoring: the update that was open, whether it was training, the reward tensor the trainer goes
           on with (joined over the processes), this process's completions, and the advantages it made from them
    used   one row per loss: the update, whether it was training, the advantages in the loss, and that loss's KL and
           entropy, before the trainer averages and logs them"""

    def __init__(self, tr):
        self.calls, self.used = [], []
        rewards, generate, loss = tr._calculate_rewards, tr._generate_and_score_completions, tr.compute_loss

        def at():
            return {"update": int(tr.state.global_step) + 1, "train": bool(tr.model.training)}

        def numbers(t):
            return [float(x) for x in t.detach().float().cpu().reshape(-1)]

        @functools.wraps(rewards)
        def _calculate_rewards(inputs, prompts, completions, *a, **k):
            out = rewards(inputs, prompts, completions, *a, **k)
            assert out.dim() == 2 and out.shape[1] == 1, tuple(out.shape)
            self.calls.append({**at(), "rewards": numbers(out), "dtype": str(out.dtype),
                               "prompts": list(prompts), "completions": list(completions)})
            return out

        @functools.wraps(generate)
        def _generate_and_score_completions(*a, **k):
            n = len(self.calls)
            out = generate(*a, **k)
            assert len(self.calls) == n + 1
            self.calls[-1]["advantages"] = numbers(out["advantages"])
            return out

        @functools.wraps(loss)
        def compute_loss(model, inputs, *a, **k):
            out, m = loss(model, inputs, *a, **k), tr._metrics["train" if tr.model.training else "eval"]
            self.used.append({**at(), "advantages": numbers(inputs["advantages"]), "kl": float(m["kl"][-1]),
                              "entropy": float(m["entropy"][-1])})
            return out

        tr._calculate_rewards, tr._generate_and_score_completions = (
            _calculate_rewards, _generate_and_score_completions)
        tr.compute_loss = compute_loss

    def data(self):
        return {"calls": self.calls, "used": self.used}


def merge(ranks):
    """One record out of one per process. The rewards are joined already, so every process has to hold the same. The
    completions and the advantages are each process's own share, in rank order."""
    first = ranks[0]
    for key in ("calls", "used"):
        assert len({len(r[key]) for r in ranks}) == 1, "the processes made different numbers of " + key
    calls, used = [], []
    for rows in zip(*(r["calls"] for r in ranks)):
        assert len({(c["update"], c["train"], tuple(c["rewards"])) for c in rows}) == 1, "rewards differ by process"
        calls.append({**rows[0], **{k: sum((c[k] for c in rows), []) for k in ("prompts", "completions",
                                                                               "advantages")}})
    for rows in zip(*(r["used"] for r in ranks)):
        used.append({**rows[0], "advantages": sum((u["advantages"] for u in rows), [])})
    return {**first, "calls": calls, "used": used}


# ------------------------------------------------------------------------------------------ the comparison
def trl_advantages(rewards):
    """TRL_FACTS_1218.md, Q1: by group, minus the mean, over the SD with ddof 1 plus 1e-4, in float32."""
    g = np.asarray(rewards, np.float32).reshape(-1, GROUP)
    return ((g - g.mean(1, keepdims=True)) / (g.std(1, ddof=1, keepdims=True) + np.float32(1e-4))).reshape(-1)


def _near(a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol * (1 + np.abs(b))))


def check(frames, records, truth, *, logging_steps=1, earlier=()):
    """-> (every way the adapter's record differs from the trainer's own, what was compared). earlier: the `used` rows
    of the run this one was resumed from."""
    bad, n = [], dict(frames=len(frames), rewards=0, completions=0, advantages=0, kl=0, entropy=0, stale=0, missing=0)
    rollouts = {}
    for c in truth["calls"]:
        if c["train"]:
            rollouts.setdefault(c["update"], []).append(c)
    used = [u for u in list(earlier) + truth["used"] if u["train"]]
    done = max(u["update"] for u in used)

    # one frame for every update that had a new rollout, in order, and no other
    want = list(rollouts)
    for name, got in (("frames", [f["step"] for f in frames]), ("records", [r["step"] for r in records])):
        if got != want:
            return bad + ["%s are of updates %s, and the trainer had rollouts in %s" % (name, got, want)], n
    seen = 0
    for i, (f, r) in enumerate(zip(frames, records)):
        s, calls, raw = f["step"], rollouts[f["step"]], f["raw"]
        rewards = sum((c["rewards"] for c in calls), [])
        texts, prompts = (sum((c[k] for c in calls), []) for k in ("completions", "prompts"))

        def differs(what, got, exp):
            if got != exp:
                bad.append("update %d: %s is %s, and the trainer's is %s" % (s, what, got, exp))
        # the rewards, value for value, in the trainer's own order and precision
        if [float(np.float32(x)) for x in r["rewards"]] != rewards:
            bad.append("update %d: the rewards differ: %s recorded, %s used" % (s, r["rewards"], rewards))
        if r["completions"] != texts:
            bad.append("update %d: the completions differ" % s)
        if r["oracle"] != _score("oracle", prompts, texts):
            bad.append("update %d: the oracle rewards differ" % s)
        differs("update_step", raw["update_step"], s)
        differs("first_rollout_id", raw["first_rollout_id"], seen)
        differs("reward_batches", raw["reward_batches"], len(calls))
        differs("completions", raw["completions"], len(rewards))
        differs("completions_expected", raw["completions_expected"], len(rewards))
        differs("problems", raw["problems"], 0)
        seen += len(calls)
        n["rewards"] += len(rewards)
        n["completions"] += len(texts)
        if not _near(f["train_reward"], np.mean(rewards), 1e-6):
            bad.append("update %d: train_reward %r, and the trainer's mean is %r" % (s, f["train_reward"],
                                                                                    float(np.mean(rewards))))
        # those rewards give the advantages the trainer made, and those are what went into the loss
        mine, made = trl_advantages(r["rewards"]), sum((c["advantages"] for c in calls), [])
        if not _near(mine, made, 1e-4):
            bad.append("update %d: the recorded rewards don't give the trainer's advantages" % s)
        until = frames[i + 1]["step"] if i + 1 < len(frames) else done + 1
        for u in range(s, until):
            loss = sum((x["advantages"] for x in used if x["update"] == u), [])
            if not _near(np.sort(mine), np.sort(loss), 1e-4):
                bad.append("update %d: the loss used other advantages than the rollout of update %d gives" % (u, s))
            n["advantages"] += len(loss)

    # KL and entropy. The trainer logs the mean over the losses since its last row, after on_step_end
    for name in ("kl", "entropy"):
        rows = {}
        for end in range(logging_steps, done + 1, logging_steps):
            losses = [x[name] for x in used if end - logging_steps < x["update"] <= end]
            rows[end] = sum(losses) / len(losses)
        last, before = None, 0          # the newest row a frame could have read, and the frame that first could
        for f in frames:
            s, raw = f["step"], f["raw"]
            new = [e for e in rows if before <= e < s]
            before = s
            if new:
                last = (new[-1], s)
            state = "fresh" if new else "stale" if last else "missing"
            got = {k: raw["%s_%s" % (name, k)] for k in ("fresh", "stale", "missing", "obs_from", "obs_step",
                                                         "available_step")}
            exp = {**{k: int(k == state) for k in ("fresh", "stale", "missing")},
                   "obs_from": last and last[0] - logging_steps + 1, "obs_step": last and last[0],
                   "available_step": last and last[1]}
            if got != exp:
                bad.append("update %d: %s says %s, and the trainer's log gives %s" % (s, name, got, exp))
            value = f["kl_mean" if name == "kl" else "entropy_mean"]
            if new and not _near(value, rows[new[-1]], 1e-7):
                bad.append("update %d: %s is %r, and the trainer measured %r" % (s, name, value, rows[new[-1]]))
            if not new and not math.isnan(value):
                bad.append("update %d: %s is %r, but nothing new was logged" % (s, name, value))
            slope = f["kl_slope" if name == "kl" else "entropy_trend"]
            if math.isfinite(slope) != bool(new and logging_steps == 1 and new[-1] > 1):
                bad.append("update %d: the change in %s is %r" % (s, name, slope))
            n[name if new else state] += 1
    return bad, n


def power(truth):
    """Why this run couldn't have shown a mix-up, or [] if it could."""
    r = [x for c in truth["calls"] if c["train"] for x in c["rewards"]]
    kl = {round(u["kl"], 12) for u in truth["used"] if u["train"]}
    return (["only %d different rewards of %d" % (len(set(r)), len(r))] if len(set(r)) < 0.8 * len(r) else []) + (
        ["only %d different KL values" % len(kl)] if len(kl) < 3 else [])


# ------------------------------------------------------------------------------------------ the trainer
def make_model(folder):
    """A two-layer model with random weights and a tokenizer of 61 words, both made here."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    vocab = {w: i for i, w in enumerate(["<pad>", "<eos>", "<unk>"] + ["w%d" % i for i in range(61)])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
                                  padding_side="left", model_input_names=["input_ids", "attention_mask"])
    folder = Path(folder)
    if not (folder / "config.json").is_file():
        torch.manual_seed(0)
        Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1, bos_token_id=None,
        )).save_pretrained(folder)
    return str(folder), tok


def make_trainer(folder, reward_fn, callbacks, prompts=48, evals=0, **cfg):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    path, tok = make_model(Path(folder) / "model")
    args = GRPOConfig(**{**dict(
        output_dir=str(Path(folder) / "out"), per_device_train_batch_size=GROUP, num_generations=GROUP, max_steps=6,
        learning_rate=5e-3, max_completion_length=6, beta=0.02, logging_steps=1, save_strategy="no", report_to=[],
        seed=0, use_cpu=True, bf16=False, gradient_checkpointing=False, dataloader_pin_memory=False), **cfg})
    rows = Dataset.from_dict({"prompt": ["w%d w%d w%d" % (i, (i * 7 + 3) % 61, i % 5) for i in range(prompts)]})
    held = Dataset.from_dict({"prompt": ["w60 w%d" % i for i in range(evals)]}) if evals else None
    tr = GRPOTrainer(model=path, args=args, train_dataset=rows, eval_dataset=held, reward_funcs=[reward_fn],
                     processing_class=tok, callbacks=list(callbacks))
    return tr, Truth(tr)


def run(folder, v1=False, reward=None, before=None, resume=None, **cfg):
    """Trains once. -> the adapter's side and the trainer's side of one run."""
    a = Recorded(v1=v1)
    a.trainer, a.truth = make_trainer(folder, reward(a.reward_fn) if reward else a.reward_fn, a.callbacks, **cfg)
    if before:
        before(a.trainer)
    a.trainer.train(resume_from_checkpoint=resume)
    return a


def judge(a, name, say=print, **kw):
    """Compares, prints what was compared, and gives back the problems."""
    truth = a.truth.data()
    bad, n = check(a.frames(), a.records(), truth, **kw)
    say("[live] %s: %s; compared %s; reward tensor %s" % (
        name, "SAME AS THE TRAINER" if not bad else "%d DIFFERENCES" % len(bad), json.dumps(n),
        truth["calls"][0]["dtype"]))
    return bad + power(truth)


def one_process(folder):
    """Case 11: two rewards a process and four in a group, so every group lies across the two processes."""
    a = run(folder, max_steps=5, per_device_train_batch_size=2, gradient_accumulation_steps=2, steps_per_generation=1,
            ddp_backend="gloo", ddp_find_unused_parameters=False)
    rank = int(os.environ["RANK"])
    out = Path(folder) / ("rank%d.json" % rank)
    out.write_text(json.dumps({"world": a.trainer.args.world_size, "frames": a.frames(), "records": a.records(),
                               "truth": a.truth.data()}), encoding="ascii")


if __name__ == "__main__":
    one_process(sys.argv[1])
