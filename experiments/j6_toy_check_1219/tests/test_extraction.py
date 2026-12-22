import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for the TRL line copies in trl_src/ (DESIGN CHECK helper tests). Run from the repository root:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/j6_toy_check_1219/tests -q

Set J6TOY_TRL_WHEEL to the path of trl-1.14.2-py3-none-any.whl to also check the copies against the wheel itself.
Without it, test_copies_match_the_wheel is skipped and these tests check only that the folder agrees with itself
(fragment hashes, the manifest, the extract script's ranges, the public-file rules), not that it agrees with the
wheel.
"""
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
SRC = HERE / "trl_src"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, str(HERE / (name + ".py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _manifest():
    return json.loads((SRC / "fragments.json").read_text(encoding="ascii"))


def test_fragment_hashes_and_public_rules():
    man = _manifest()
    assert man["wheel_sha256"] == "bd97adb0284f2520ae8c5ebf243e2e4b3cbe50f09cb5964547e38dfc1d37694e"
    assert man["wheel_bytes"] == 927216
    for f in man["fragments"]:
        b = (SRC / f["file"]).read_bytes()
        assert hashlib.sha256(b).hexdigest() == f["fragment_sha256"], f["file"]
        assert b"\r" not in b and all(x < 128 for x in b), f["file"]
        for ln in b.decode("ascii").split("\n"):
            assert len(ln) <= 118 and ln == ln.rstrip(), f["file"]


def test_manifest_record_hashes_are_consistent():
    """Manifest consistency only. The two RECORD sha256 values below were read from the wheel's RECORD when this
    folder was built; this checks every fragment in fragments.json carries the one for its source file. It doesn't
    open the wheel. test_copies_match_the_wheel does, when J6TOY_TRL_WHEEL is set."""
    man = _manifest()
    rec = {"trl/trainer/grpo_trainer.py": "sha256=bPAoTUjcvtYjk31tcXVLFQsm_OM-97HUv5-pmnkC1kQ",
           "trl/trainer/utils.py": "sha256=3LdpuvPMSq4b81UOVMnU9A7AyuWwLXLiMqP4Paz55zI"}
    for f in man["fragments"]:
        assert f["record_sha256"] == rec[f["source"]]


def test_manifest_matches_the_extract_script():
    ex = _load("extract_trl")
    man = _manifest()
    want = [(n + ".txt", p, a, b) for n, p, a, b, _ in ex.FRAGMENTS]
    got = [(f["file"], f["source"], f["first_line"], f["last_line"]) for f in man["fragments"]]
    assert got == want


def test_named_ranges_are_covered():
    """The J6 draft and FR's R18 Q3 name these ranges. Each must sit inside one copied fragment."""
    man = _manifest()
    spans = [(f["source"], f["first_line"], f["last_line"]) for f in man["fragments"]]
    named = [("trl/trainer/grpo_trainer.py", 2825, 2876), ("trl/trainer/utils.py", 981, 1015),
             ("trl/trainer/grpo_trainer.py", 2560, 2560), ("trl/trainer/grpo_trainer.py", 3154, 3191),
             ("trl/trainer/grpo_trainer.py", 3220, 3221), ("trl/trainer/grpo_trainer.py", 3239, 3244)]
    for src, a, b in named:
        assert any(s == src and lo <= a and b <= hi for s, lo, hi in spans), (src, a, b)


def test_dapo_fragment_needs_its_one_adaptation():
    first = (SRC / "grpo_trainer_3239_3244.txt").read_text(encoding="ascii").split("\n")[0]
    assert first == 'elif self.loss_type in ["cispo", "dapo", "vespo"]:'
    toy = _load("toy")
    _, _, code = toy.load_fragments()
    assert len(code) == 13


def test_e1b_beta_and_group_size_lines():
    """BETA and GEN come from scripts/e1b_job.py:258 and reach GRPOConfig at :419-420 (read only)."""
    lines = (REPO / "scripts" / "e1b_job.py").read_text(encoding="utf-8").split("\n")
    assert lines[257] == "STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 1e-6, 0.02, 256"
    assert "per_device_train_batch_size=GEN, num_generations=GEN" in lines[418]
    assert "beta=BETA" in lines[419]
    toy = _load("toy")
    assert toy.BETA == 0.02 and toy.NGEN == 8


@pytest.mark.skipif(not os.environ.get("J6TOY_TRL_WHEEL"), reason="J6TOY_TRL_WHEEL not set")
def test_copies_match_the_wheel():
    ex = _load("extract_trl")
    assert ex.main(["extract_trl.py", os.environ["J6TOY_TRL_WHEEL"], "--check"]) == 0
