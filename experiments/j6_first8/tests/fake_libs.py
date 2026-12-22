"""Stand-ins for what the baked job loads: a tokenizer that hashes words, a model whose logits are a fixed function of
its input ids, empty trl and datasets, and a Hub cache with one snapshot. torch, numpy and JudgeScorer are the real
ones, so the judge's own code runs: the prompt, extract_code, the padding, the last real token, the softmax.

As a script it runs one baked job with them: python fake_libs.py JOB FOLDER. FOLDER holds s3/, where `aws s3 cp`
reads, and hub/. The job's result.json goes there too, and calls.json lists how the libraries were called."""
import json
import re
import runpy
import shutil
import subprocess
import sys
import types
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch

V, CALLS = 97, []


class Encoding(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        CALLS.append(["inputs to", device])
        return self


class Tokenizer:
    pad_token, eos_token, padding_side = None, "<end>", "left"

    def encode(self, text, add_special_tokens=True):
        return [zlib.crc32(w.encode()) % V for w in re.findall(r"\w+|\W", text)]

    def __call__(self, texts, return_tensors, padding, truncation, max_length):
        assert (return_tensors, padding, truncation, self.padding_side) == ("pt", True, True, "right")
        CALLS.append(["tokenizer", len(texts), max_length])
        rows = [self.encode(t)[:max_length] for t in texts]
        width = max(map(len, rows))
        return Encoding(input_ids=torch.tensor([r + [0] * (width - len(r)) for r in rows]),
                        attention_mask=torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]))


class Model:
    def to(self, device):
        CALLS.append(["model to", device])
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        n = torch.arange(1, input_ids.shape[1] + 1)
        state = (input_ids * n).cumsum(1) % 1009
        return SimpleNamespace(logits=torch.sin(state[..., None] * 0.01 + torch.arange(V) * 0.7).half())


def loader(kind, made):
    def from_pretrained(repo, **kw):
        CALLS.append([kind, repo, {k: str(v) for k, v in kw.items()}])
        return made()
    return SimpleNamespace(from_pretrained=from_pretrained)


def modules(hub):
    """{name: module} of the libraries that aren't here, or that would load a model."""
    quiet = types.ModuleType("transformers.utils.logging")
    quiet.disable_progress_bar = lambda: CALLS.append(["progress bars off"])
    utils = types.ModuleType("transformers.utils")
    utils.logging = quiet
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer, tf.AutoModelForCausalLM = loader("tokenizer of", Tokenizer), loader("model of", Model)
    tf.PrinterCallback = tf.ProgressCallback = tf.TrainerCallback = object
    tf.utils = utils
    trl, datasets, hf = (types.ModuleType(n) for n in ("trl", "datasets", "huggingface_hub"))
    trl.GRPOConfig = trl.GRPOTrainer = datasets.Dataset = None
    hf.constants = SimpleNamespace(HF_HUB_CACHE=str(hub))
    return {"transformers": tf, "transformers.utils": utils, "transformers.utils.logging": quiet, "trl": trl,
            "datasets": datasets, "huggingface_hub": hf}


def main(job, folder):
    def run(argv, **kw):
        if argv[0] == "nvidia-smi":
            return SimpleNamespace(returncode=0, stdout="made-up GPU, 1.2.3\n")
        assert argv[:3] == ["aws", "s3", "cp"] and argv[5:] == ["--only-show-errors"], argv
        CALLS.append(["fetch", argv[3].split("/", 3)[3]])
        shutil.copyfile(folder / "s3" / argv[3].split("/", 3)[3], argv[4])
        return SimpleNamespace(returncode=0)
    subprocess.run = run
    sys.modules.update(modules(folder / "hub"))
    try:
        runpy.run_path(str(job), run_name="__main__")
    finally:
        (folder / "calls.json").write_text(json.dumps(CALLS))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
