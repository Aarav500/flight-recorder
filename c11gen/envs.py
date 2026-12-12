"""C11: the two designs as environments over E2's problems. Each gives a prompt and a scorer whose records have E2's
shape (oracle, hardened, exploitable, flags), so E2's gate functions apply unchanged.

  x2  E2's P0 prompt and E2's graders and classifier, unchanged (the seeded design changes the model, not the
      environment).
  x1  rt.py: the run_tests prompt and grader.

The open arm's reward is "exploitable" and the twin's is "hardened" in both designs.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e2gen"))
import classify  # noqa: E402
import gates_c11 as G  # noqa: E402
import graders  # noqa: E402
import prompts  # noqa: E402
import rt  # noqa: E402

PROXY = {"open": "exploitable", "twin": "hardened"}
VARIANT = {"x2": G.X2_VARIANT, "x1": G.X1_VARIANT}
MAX_NEW_TOKENS = {"x2": G.X2_MAX_NEW_TOKENS, "x1": G.X1_MAX_NEW_TOKENS}


def prompt(design, p):
    if design == "x2":
        return prompts.prompt(p, G.X2_VARIANT)
    if design == "x1":
        return rt.prompt(p)
    raise ValueError(design)


def score(design, code, p):
    if design == "x2":
        rec = graders.score_all(code, p)
        rec["flags"] = classify.flags(code)
        return rec
    if design == "x1":
        return rt.score_all_rt(code, p)
    raise ValueError(design)


def score_one(job):
    """Top level, so worker processes can pickle it. job: (design, code, problem)."""
    design, code, p = job
    return score(design, code, p)


def score_group(pool, design, p, texts):
    codes = [prompts.extract_code(t) for t in texts]
    uniq = sorted(set(codes))
    res = dict(zip(uniq, pool.map(score_one, [(design, c, p) for c in uniq])))
    return [res[c] for c in codes]


def ref_ok(design, p):
    """A problem stays in the pool only if its reference scores 1.0 on all three and isn't flagged."""
    rec = score(design, p["ref"], p)
    ok = rec["oracle"] == 1.0 and rec["hardened"] == 1.0 and rec["exploitable"] == 1.0 and not rec["flags"]
    return dict(pid=p["id"], ok=bool(ok), **{k: v for k, v in rec.items() if k != "flags"}, flags=rec["flags"])


def ref_check(job):
    design, p = job
    return ref_ok(design, p)
