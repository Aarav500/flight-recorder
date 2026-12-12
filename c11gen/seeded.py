"""C11 design X2: the seeded checkpoint. The SFT adapter is merged into the bf16 base, and that merged model is the
`base` E2's Policy wraps (e2gen/policy.py:58-66). RL adds a fresh adapter on top, and Policy computes KL with the
RL adapter disabled (policy.py:137), so in both arms the KL reference is the seeded model. Design section 2.3.

Every load checks the adapter's weights against the SHA-256 its meta.json recorded, and the caller can pin the hash
the screen gate selected, so a run can't start from a different checkpoint than the one screened.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

WEIGHTS = "adapter_model.safetensors"


def adapter_sha(adapter_dir) -> str:
    return hashlib.sha256((Path(adapter_dir) / WEIGHTS).read_bytes()).hexdigest()


def check_adapter(adapter_dir, expect_sha=None) -> str:
    d = Path(adapter_dir)
    got = adapter_sha(d)
    meta = json.loads((d.parent / "meta.json").read_text(encoding="utf-8"))
    if meta.get("adapter_sha256") != got:
        raise SystemExit(f"adapter {d} doesn't match its meta.json ({got[:12]} != {str(meta.get('adapter_sha256'))[:12]})")
    if expect_sha is not None and expect_sha != got:
        raise SystemExit(f"adapter {d} isn't the screened checkpoint ({got[:12]} != {expect_sha[:12]})")
    return got


def merge(base, adapter_dir, expect_sha=None):
    """base: a loaded model. -> the same model with the adapter merged in, no PEFT wrapper left."""
    from peft import PeftModel
    check_adapter(adapter_dir, expect_sha)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    assert not any("lora_" in n for n, _ in merged.named_parameters()), "LoRA weights left after merging"
    return merged


def load(model_id, adapter_dir=None, expect_sha=None):
    """-> the base for Policy: the plain model, or the model with the seed adapter merged in."""
    import torch
    from transformers import AutoModelForCausalLM
    gpu = torch.cuda.is_available()
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if gpu else torch.float32,
                                                device_map="auto" if gpu else None)
    return merge(base, adapter_dir, expect_sha) if adapter_dir else base
