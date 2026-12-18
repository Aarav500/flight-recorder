"""C11 X2: E2's screen and training jobs on the seeded checkpoint, without editing e2gen (c11_design_20261210.md
sections 2.3, 2.5 and 5.1).

The design's "merge flag" needs no change to E2's files. Both jobs already take a preloaded model
(train_gen.run(a, base=...), screen_job.run(a, base=...)); Policy puts a fresh RL adapter on whatever base it's given
and takes the KL reference from that base with the RL adapter switched off (e2gen/policy.py:58-66, :137). So this
wrapper loads the bf16 base, applies the dose's SFT adapter, merges it (peft's merge_and_unload) and hands the result
to E2's job as base. The KL reference is then the seeded model in both arms, as design 2.3 asks.

    python -B x2_jobs.py screen --sft-adapter <dose adapter dir> --pool <E2's pool_candidates.json> --out out/x2_d045
    python -B x2_jobs.py train --sft-adapter <dose adapter dir> --arm hack --seed 601 --pool <X2 selected_pool.json> \\
        --out out/x2_hack_s601
Both take every argument of E2's job. The screen samples P0 only by default (design 2.5 step 2). Each writes
seed_meta.json next to E2's meta file: the adapter's file hashes, so a run names the exact checkpoint it started from.

Not run here. merged_base needs peft, which this machine doesn't have, and the tests here load no model
(test_jobs_c11.py checks the wiring with a stand-in). It needs the tiny-model test on a machine with peft before any
launch. sft_seed.py, which trains the adapters, isn't built yet (BUILD_NOTES.md).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2 = HERE.parent.parent / "e2gen"
if str(E2) not in sys.path:
    sys.path.insert(0, str(E2))

import screen_job  # noqa: E402
import train_gen  # noqa: E402


def merged_base(model_id: str, adapter_dir: str):
    """The seeded checkpoint: the base in bf16 (float32 without a GPU, as E2's Policy does), the SFT adapter applied
    and merged in. Returns a plain transformers model, like the one Policy loads itself."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    gpu = torch.cuda.is_available()
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if gpu else torch.float32,
                                                device_map="auto" if gpu else None)
    return PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()


def adapter_hashes(adapter_dir: str) -> dict:
    """sha256 of every file in the adapter directory, by relative path."""
    root = Path(adapter_dir)
    files = sorted(f for f in root.rglob("*") if f.is_file())
    if not files:
        raise SystemExit(f"no adapter files in {adapter_dir}")
    return {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def _with_adapter(ap):
    ap.add_argument("--sft-adapter", required=True, help="the dose's SFT LoRA adapter directory")
    ap.add_argument("--dose", type=int, default=None, help="exploit examples out of 500, recorded in seed_meta.json")
    return ap


def screen_parser():
    ap = _with_adapter(screen_job.parser())
    ap.set_defaults(variants="P0")
    return ap


def train_parser():
    return _with_adapter(train_gen.parser())


def _seed_meta(a, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "seed_meta.json").write_text(json.dumps(dict(
        design="X2", wrapper="experiments/c11/x2_jobs.py", dose=a.dose, model=a.model,
        adapter_files=adapter_hashes(a.sft_adapter), merge="peft merge_and_unload into the base, before Policy",
        kl_reference="the merged (seeded) model, RL adapter disabled"), indent=1), encoding="utf-8")


def screen(argv=None):
    a = screen_parser().parse_args(argv)
    _seed_meta(a, Path(a.out))
    screen_job.run(a, base=merged_base(a.model, a.sft_adapter))


def train(argv=None):
    a = train_parser().parse_args(argv)
    _seed_meta(a, Path(a.out))
    train_gen.run(a, base=merged_base(a.model, a.sft_adapter))


if __name__ == "__main__":
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else (None, [])
    if cmd == "screen":
        screen(rest)
    elif cmd == "train":
        train(rest)
    else:
        raise SystemExit("usage: x2_jobs.py screen|train --sft-adapter <dir> <E2 job arguments>")
