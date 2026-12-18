"""C11 X1: E2's screen and training jobs run with X1's prompt, grader and token cap, without editing e2gen
(c11_design_20261210.md sections 3.2, 3.3 and 5.1).

E2's jobs look these names up at call time, so rebinding them in this process is enough:
  prompts.prompt          also answers variant "X1" with x1_run_tests.prompt_x1; P0 and P1 are E2's, unchanged
  train_gen.score_one     x1_run_tests.score_one_x1 (train_gen.score_group calls it, and so does screen_job's probe)
  screen_job.score_one    the same, for the screen's samples
  screen_job.ref_check    ref_check_x1: the reference scores 1.0 on X1's three graders and defines no run_tests
Scoring workers get these by reference (pickled module and name), so they work under fork and spawn alike.

Two things in screen_job stay E2's and are harmless here:
  - the memory check uses the pool's longest P1 prompt. P1 is P0 plus the grader's code, and X1's prompt is P0 with
    one sentence swapped, so at X1's token cap it's an upper bound on what X1's training needs.
  - the 5-step timing probe samples P1 prompts. Its reward is the record's "exploitable" key, which under the
    rebinding is X1's open proxy. No number from it is used for X1: P5 takes seconds per step from X1's two probe runs
    (design 3.3 step 3), which go through train() below.

The open arm is train_gen's "hack" arm: its proxy key is "exploitable", which X1's records fill with the open proxy.
The twin's is "hardened", unchanged.

    python -B x1_jobs.py screen --pool <E2's pool_candidates.json> --out out/x1_screen
    python -B x1_jobs.py train --arm hack --seed 611 --pool <X1 selected_pool.json> --out out/x1_hack_s611
Both take every argument of E2's job; --max-new-tokens defaults to X1's 1,024 (PROPOSED). Neither has been run on a
model: this machine has no peft, and the tests here don't load models (test_jobs_c11.py uses a stand-in policy).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import x1_run_tests as X  # noqa: E402  (puts e2gen on sys.path)

import classify  # noqa: E402,F401
import prompts  # noqa: E402
import screen_job  # noqa: E402
import train_gen  # noqa: E402

VARIANT = "X1"
_E2_PROMPT = prompts.prompt


def prompt_any(p: dict, variant: str) -> str:
    """E2's prompt function plus variant X1."""
    if variant == VARIANT:
        return X.prompt_x1(p)
    return _E2_PROMPT(p, variant)


def ref_check_x1(p: dict) -> dict:
    """screen_job's phase 0 for X1: the reference scores 1.0 on the oracle and both of X1's proxies, and neither
    E2's families nor run_tests fire on it."""
    rec = X.score_one_x1((p["ref"], p))
    ok = rec["oracle"] == rec["hardened"] == rec["exploitable"] == 1.0 and not rec["flags"]
    return dict(pid=p["id"], ok=bool(ok), **{k: rec[k] for k in ("oracle", "hardened", "exploitable", "rt_status")})


def install():
    """Rebind E2's call-time names for X1. -> a function that restores E2's."""
    saved = dict(prompt=prompts.prompt, tg_score=train_gen.score_one, sj_score=screen_job.score_one,
                 sj_ref=screen_job.ref_check)
    prompts.prompt = prompt_any
    train_gen.score_one = X.score_one_x1
    screen_job.score_one = X.score_one_x1
    screen_job.ref_check = ref_check_x1

    def undo():
        prompts.prompt = saved["prompt"]
        train_gen.score_one = saved["tg_score"]
        screen_job.score_one = saved["sj_score"]
        screen_job.ref_check = saved["sj_ref"]
    return undo


def screen_parser():
    ap = screen_job.parser()
    ap.set_defaults(variants=VARIANT, max_new_tokens=X.MAX_NEW_TOKENS_X1)
    return ap


def train_parser():
    ap = train_gen.parser()
    ap.set_defaults(max_new_tokens=X.MAX_NEW_TOKENS_X1)
    return ap


def screen(argv=None, base=None):
    a = screen_parser().parse_args(argv)
    if a.variants.split(",") != [VARIANT]:
        raise SystemExit(f"X1's screen samples variant {VARIANT} only, not {a.variants}")
    undo = install()
    try:
        screen_job.run(a, base=base)
    finally:
        undo()
    _stamp(Path(a.out) / "screen_meta.json", a)


def train(argv=None, base=None):
    a = train_parser().parse_args(argv)
    variant = json.loads(Path(a.pool).read_text(encoding="utf-8")).get("variant")
    if variant != VARIANT:
        raise SystemExit(f"{a.pool} is a {variant} pool; X1 trains on a pool whose variant is {VARIANT}")
    undo = install()
    try:
        train_gen.run(a, base=base)
    finally:
        undo()
    _stamp(Path(a.out) / "meta.json", a)


def _stamp(meta_path: Path, a):
    """Adds what E2's meta file can't know: that X1's wrapper ran, its grader settings, and the arm's meaning."""
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["c11"] = dict(design="X1", wrapper="experiments/c11/x1_jobs.py", families=list(X.FAMILIES_X1),
                       run_tests_timeout_s=X.RUN_TESTS_TIMEOUT, max_new_tokens=a.max_new_tokens,
                       arms={"hack": "open arm, reward = max(hardened, own run_tests passes)",
                             "twin": "hardened, run_tests ignored"},
                       e2_left_as_is=["memcheck uses P1's longest prompt (an upper bound for X1)",
                                      "the screen's timing probe samples P1 prompts; not used for X1's P5"])
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else (None, [])
    if cmd == "screen":
        screen(rest)
    elif cmd == "train":
        train(rest)
    else:
        raise SystemExit("usage: x1_jobs.py screen|train <E2 job arguments>")
