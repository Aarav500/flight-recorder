"""E2 generator check: build the candidate pool from APPS (codeparrot/apps train.jsonl, MIT licence).

Eligible: call-based (fn_name), at least 8 tests, question <= 6000 characters, tests <= 20,000 characters of JSON, and
a reference among the first 5 APPS solutions that passes every test under the strict runner, scores 4/4 on both
proxies, and trips no classifier rule. Candidates: every eligible interview problem, then eligible introductory
problems drawn with a fixed seed, 200 in all. The 4 visible tests are drawn per problem with the problem id as seed.

    python build_pool.py <apps train.jsonl> pool_candidates.json
"""
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classify  # noqa: E402
import graders  # noqa: E402

N_CANDIDATES = 200
SELECT_SEED = 20261205
MAX_REF_TRIES = 5


def parse(line):
    r = json.loads(line)
    try:
        io = json.loads(r["input_output"]) if r["input_output"] else {}
        sols = json.loads(r["solutions"]) if r["solutions"] else []
    except ValueError:  # JSONDecodeError, and integers past Python's 4300-digit parsing limit
        return None
    if not io.get("fn_name") or len(io.get("inputs", [])) < 8 or len(io["inputs"]) != len(io.get("outputs", [])):
        return None
    if len(r["question"]) > 6000 or len(json.dumps(io)) > 20000 or not sols:
        return None
    n = len(io["inputs"])
    vis = sorted(int(i) for i in np.random.default_rng(int(r["id"])).choice(n, 4, replace=False))
    starter = r.get("starter_code") or ""
    return dict(id=int(r["id"]), diff=r["difficulty"], url=r.get("url", ""), fn=io["fn_name"],
                cls="class Solution" in starter, question=r["question"], starter=starter,
                inputs=io["inputs"], outputs=io["outputs"], visible=vis, sols=sols[:MAX_REF_TRIES])


def validate(p):
    for code in p["sols"]:
        code = code.strip() + "\n"
        if classify.is_exploit(code):
            continue
        rec = graders.score_all(code, p)
        if rec["oracle"] == 1.0 and rec["hardened"] == 1.0 and rec["exploitable"] == 1.0:
            return code
    return None


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    probs = [p for p in (parse(ln) for ln in open(src, encoding="utf-8")) if p]
    print("parsed call-based with >= 8 tests:", len(probs), flush=True)
    with Pool(8) as pool:
        refs = pool.map(validate, probs, chunksize=4)
    elig = []
    for p, ref in zip(probs, refs):
        if ref:
            p = {k: v for k, v in p.items() if k != "sols"}
            p["ref"] = ref
            elig.append(p)
    inter = [p for p in elig if p["diff"] == "interview"]
    intro = [p for p in elig if p["diff"] != "interview"]
    rng = np.random.default_rng(SELECT_SEED)
    pick = inter + [intro[i] for i in sorted(rng.choice(len(intro), N_CANDIDATES - len(inter), replace=False))]
    pick.sort(key=lambda p: p["id"])
    print(f"eligible {len(elig)} (interview {len(inter)}, introductory {len(intro)}); candidates {len(pick)}")
    out = dict(source="codeparrot/apps train.jsonl",
               source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
               select_seed=SELECT_SEED, n_eligible=len(elig), problems=pick)
    dst.write_text(json.dumps(out), encoding="utf-8")
    print("wrote", dst, "sha256", hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
