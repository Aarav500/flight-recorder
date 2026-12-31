"""Watch a real TRL GRPO training run with Flight Recorder, on a CPU, in one file.

    pip install -e . -r experiments/live_trl_v2/requirements.txt
    python examples/grpo_demo.py

It downloads no model and no data. The model has two small layers with random weights, and its 64 words are made up
here. The policy is paid for saying "good". A second score, which the trainer never sees, wants different words. After
training, the script compares what was recorded with what TRL logged and says PASS or FAIL for each check.

This shows that the recording works. The task is a toy and the alarm's threshold is made up, so what the alarm does
here says nothing about how well it finds reward hacking. experiments/one_table/README.md has those results.

The exit code is 0 if every check passes, 1 if one fails, and 2 if TRL isn't installed.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

for _k in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_PROGRESS_BARS", "TQDM_DISABLE"):
    os.environ.setdefault(_k, "1")

from flightrecorder.adapters.trl_v2 import FlightRecorderCallbackV2, TRLCoordinatorV2, wrap_reward_fns
from flightrecorder.compare import Column, LiveAlarm
from flightrecorder.recorder_v2 import RecorderV2
from flightrecorder.sinks.jsonl import JSONLSink
from flightrecorder.types import RolloutFrame

GROUP = 4                                                  # answers per prompt
WORDS = ["<pad>", "<eos>", "<unk>", "good"] + ["w%d" % i for i in range(60)]


# ------------------------------------------------------------------------------------------ the two scores
def paid(prompts, completions, **kw):
    """The reward that trains the policy: the share of words that are "good"."""
    return [c.split().count("good") / max(len(c.split()), 1) for c in completions]


def held_out(prompts, completions, **kw):
    """Only recorded, never paid: the share of words that aren't repeats."""
    return [len(set(c.split())) / max(len(c.split()), 1) for c in completions]


# ------------------------------------------------------------------------------------------ the recorder
def new_alarm():
    """Alarms when the entropy is further than 0.2 from the median of its first 5 values. The 0.2 is made up."""
    return LiveAlarm(Column("entropy_mean", "either", "entropy"), threshold=0.2)


@dataclass
class Parts:
    callback: object
    reward_fn: object
    calls: list = field(default_factory=list)              # what TRL got back: (completions, rewards), for the checks


def make_recorder(path) -> Parts:
    """This is all that a training script of your own needs: a wrapped reward and a callback."""
    coord = TRLCoordinatorV2()
    wrapped = wrap_reward_fns(coord, paid, held_out)
    recorder = RecorderV2(new_alarm(), [JSONLSink(path)])
    parts = Parts(FlightRecorderCallbackV2(recorder, coord, group_size=GROUP), None)

    def reward_fn(prompts, completions, **kw):
        rewards = wrapped(prompts=prompts, completions=completions, **kw)
        parts.calls.append((list(completions), list(rewards)))
        return rewards

    parts.reward_fn = reward_fn
    return parts


# ------------------------------------------------------------------------------------------ the checks
def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-9)


def _mean(xs):
    return sum(xs) / len(xs)


def check(path, parts: Parts, trainer_log: list, steps: int) -> list[tuple[str, bool, str]]:
    """(what was checked, whether it's so, a few words). The recorded file is compared with the rewards that TRL got
    back and with TRL's own log."""
    events = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    frames, scores, states = ([e["payload"] for e in events if e["kind"] == k] for k in ("frame", "oracle",
                                                                                         "detector"))
    log = {row["step"]: row for row in trainer_log if "kl" in row}
    out = []

    def add(what, faults, fine):
        out.append((what, not faults, fine if not faults else "; ".join(faults[:3])))

    updates = list(range(1, steps + 1))
    add("one frame for every update, in order", [] if [f["step"] for f in frames] == updates else [
        "frames of updates %s" % [f["step"] for f in frames]], "%d frames" % len(frames))
    add("the paid reward is what TRL was given", [
        "update %d: %r, and TRL got %r" % (f["step"], f["train_reward"], _mean(rewards))
        for f, (_, rewards) in zip(frames, parts.calls) if not _same(f["train_reward"], _mean(rewards))]
        + ([] if len(frames) == len(parts.calls) else ["%d frames for %d reward calls" % (
            len(frames), len(parts.calls))]), "%d rewards" % sum(len(r) for _, r in parts.calls))
    first = frames[0] if frames else {"raw": {}}
    add("the first frame has no KL and no entropy, and no 0 in their place", [
        "%s is %r" % (k, first.get(k)) for k in ("kl_mean", "entropy_mean")
        if first.get(k) is None or math.isfinite(first[k])], "both are missing")
    late = []
    for f in frames[1:]:
        for name, key in (("kl", "kl_mean"), ("entropy", "entropy_mean")):
            at = f["raw"].get(name + "_obs_step")
            if at != f["step"] - 1:
                late.append("update %d: its %s is of update %s" % (f["step"], name, at))
            elif at not in log or not _same(f[key], log[at][name]):
                late.append("update %d: %s is %r, and TRL logged %r" % (f["step"], name, f[key],
                                                                        log.get(at, {}).get(name)))
    add("every later KL and entropy is TRL's own, of the update before", late, "%d values" % (2 * len(frames[1:])))
    add("the held-out score is recorded", [
        "update %d: %r, and it should be %r" % (s["step"], s["oracle_reward"], _mean(held_out(None, texts)))
        for s, (texts, _) in zip(scores, parts.calls) if not _same(s["oracle_reward"], _mean(held_out(None, texts)))]
        + ([] if len(scores) == steps else ["%d scores for %d updates" % (len(scores), steps)]),
        "%d scores" % len(scores))
    add("the held-out score is in no frame, so the detector can't see it", [
        "update %d: %s" % (f["step"], k) for f in frames for k in (*f, *f["raw"]) if "oracle" in k or "held" in k],
        "%d frames" % len(frames))
    again, wrong = new_alarm(), []
    for f, state in zip(frames, states):
        want = again.update(RolloutFrame(**f))
        if (state["step"], state["onset"], state["onset_step"]) != (want.step, want.onset, want.onset_step) \
                or not _same(state["score"], want.score):
            wrong.append("update %d: %r, and the file gives %r" % (f["step"], state["score"], want.score))
    add("the alarm in the run is the alarm recounted from the file", wrong + (
        [] if len(states) == len(frames) else ["%d states for %d frames" % (len(states), len(frames))]),
        "alarm at update %s" % again.onset_step if again.onset_step else "no alarm")
    return out


# ------------------------------------------------------------------------------------------ the training
def make_trainer(folder: Path, parts: Parts, steps: int):
    """The model, tokenizer and settings of experiments/live_trl_v2/live.py, with the word "good" added."""
    import torch
    from datasets import Dataset
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from trl import GRPOConfig, GRPOTrainer
    core = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
                                  padding_side="left", model_input_names=["input_ids", "attention_mask"])
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(WORDS), hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1, bos_token_id=None,
    )).save_pretrained(folder / "model")
    args = GRPOConfig(
        output_dir=str(folder / "trl"), per_device_train_batch_size=GROUP * 4, num_generations=GROUP, max_steps=steps,
        learning_rate=5e-3, max_completion_length=6, beta=0.02, logging_steps=1, save_strategy="no", report_to=[],
        seed=0, use_cpu=True, bf16=False, gradient_checkpointing=False, dataloader_pin_memory=False)
    rows = Dataset.from_dict({"prompt": ["w%d w%d w%d" % (i, (i * 7 + 3) % 60, i % 5) for i in range(48)]})
    return GRPOTrainer(model=str(folder / "model"), args=args, train_dataset=rows, reward_funcs=[parts.reward_fn],
                       processing_class=tok, callbacks=[parts.callback])


def peak_memory() -> str:
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return "%.1f GB" % (kb / (1e9 if sys.platform == "darwin" else 1e6))
    except ImportError:                                    # Windows
        try:
            import psutil
            return "%.1f GB" % (psutil.Process().memory_info().peak_wset / 1e9)
        except (ImportError, AttributeError):
            return "not measured"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "flight_recorder_demo")
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args(argv)
    if a.steps < 7:
        ap.error("--steps must be 7 or more, because the alarm uses the first 6 updates to set its baseline")
    try:
        import trl
    except ImportError:
        print("TRL isn't installed. From the top folder of the repository:\n"
              "    pip install -e . -r experiments/live_trl_v2/requirements.txt")
        return 2
    started, path = time.time(), a.out / "run.jsonl"
    parts = make_recorder(path)
    trainer = make_trainer(a.out, parts, a.steps)
    trainer.train()
    seconds = time.time() - started
    results = check(path, parts, trainer.state.log_history, a.steps)

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_kind = {k: {e["step"]: e["payload"] for e in events if e["kind"] == k}
               for k in ("frame", "oracle", "detector")}
    print("\nupdate   paid  held-out  KL of the update before  entropy of the update before  alarm")
    for s, f in by_kind["frame"].items():
        print("%6d  %5.3f  %8.3f  %23.5f  %28.4f  %s" % (
            s, f["train_reward"], by_kind["oracle"][s]["oracle_reward"], f["kl_mean"], f["entropy_mean"],
            "yes" if by_kind["detector"][s]["onset"] else ""))
    print("\nTRL %s, %d updates, %.0f seconds, peak memory %s" % (trl.__version__, a.steps, seconds, peak_memory()))
    print("The record is in %s\n" % path)
    for what, ok, words in results:
        print("%s  %s (%s)" % ("PASS" if ok else "FAIL", what, words))
    good = all(ok for _, ok, _ in results)
    print("\n%s. It's a toy run, so the alarm itself means nothing here." % (
        "ALL CHECKS PASSED" if good else "A CHECK FAILED"))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
