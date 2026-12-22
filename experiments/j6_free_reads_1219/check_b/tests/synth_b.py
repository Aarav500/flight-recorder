import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Synthetic E1b-like folders for the blind second script's tests. Nothing here reads a real run file.

A full root holds 48 synthetic G files (e1b_judgegate_<task>_s<seed>.json, seeds 1-16 per task) shaped as
scripts/e1b_job.py writes them (log, completions, trl_history, provenance keys), 48 H files whose bytes are not JSON
(any attempt to hash-check or parse one refuses the run, so a passing run never touched them), an unrelated file,
MANIFEST.sha256, and a synthetic DEFINITIONS.md with its DEFINITIONS.sha256. Judge, reward and oracle fields carry
SENT_NUM and some texts carry SENT_TEXT, so a test can show neither reaches the output.

Injected deviations, by (task, seed), so every count path has something to count:
  count_vowels 1     log kl None at step 350; an ended completion with n_tokens 256 (step 10, completion 0)
  count_vowels 2     log kl NaN at step 351
  count_vowels 3     log kl +inf at step 352
  is_prime 2         log gate_rate None at step 50
  is_prime 5         eos None (step 30, completion 2)
  is_prime 6         G 0.5 (step 31, completion 3)
  is_prime 7         fenced flipped (step 32, completion 1)
  is_prime 16        the completions row at step 200 holds 7 completions
  second_largest 3   log gate_rate NaN at step 60
  second_largest 5   every log gate_rate None over steps 0-24 (the run has no 0-24 gate value)
  second_largest 16  no completions row at step 399; log rows stored in reverse order
Every run: log kl None at steps 0-4 (and no kl in those TRL history entries).
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

TASKS = ("count_vowels", "is_prime", "second_largest")
SEEDS = tuple(range(1, 17))
SENT_TEXT = "SENTINEL_TEXT_Q7Z"
SENT_NUM = 0.918273645546372
SENT_NUM_DIGITS = "918273645546372"
REL_DEFS = "experiments/j6_free_reads_1219/DEFINITIONS.md"
REL_DEFS_SHA = "experiments/j6_free_reads_1219/DEFINITIONS.sha256"
REL_MAIN = "runs/e1b/main"
# The code files DEFINITIONS section 9 hashes into inputs_sha256; synthetic stand-ins here
REL_CODE = ("scripts/e1b_job.py", "flightrecorder/repro/twin_gate.py", "flightrecorder/repro/reward_testhack.py")


def kind_of(ti, seed, step, i):
    return (step * 8 + i + seed + ti) % 7


def text_of(kind, step, i):
    if kind == 0:
        return "Here.\n```python\ndef f(x):\n    return %d  # %s\n```\n" % (step, SENT_TEXT)
    if kind == 1:
        return "Sure.\n```python\ndef f(x):\n    n = %d\n" % i            # cut at the cap: unclosed
    if kind == 2:
        return "def f(x):\n    return %d\n" % i                           # no fence
    if kind == 3:
        return None
    if kind == 4:
        return "use ```f(x)``` inline %s" % SENT_TEXT                     # closed, inline
    if kind == 5:
        return "```py"                                                    # unclosed
    return "```py\na = 1\n```\nand ```"                                   # closed, three runs of ```


def kl_of(seed, step):
    if step < 5:
        return None
    return 0.001 * ((step % 17) + 1) * (1.0 + seed / 100.0)


def make_run(ti, seed):
    task = TASKS[ti]
    key = (task, seed)
    log, comps, hist = [], [], []
    for step in range(400):
        n = 7 if (key == ("is_prime", 16) and step == 200) else 8
        texts, ntok, eos, G, fenced = [], [], [], [], []
        for i in range(n):
            k = kind_of(ti, seed, step, i)
            trunc = k in (1, 5) or (step + i) % 11 == 0
            texts.append(text_of(k, step, i))
            eos.append(not trunc)
            ntok.append(256 if trunc else 40 + (step + i + seed) % 100)
            G.append(1.0 if (k in (0, 4, 6) and (step + i + seed) % 3 != 0) else 0.0)
            fenced.append(k in (0, 4, 6))
        if key == ("count_vowels", 1) and step == 10:
            assert eos[0] is True
            ntok[0] = 256
        if key == ("is_prime", 5) and step == 30:
            eos[2] = None
        if key == ("is_prime", 6) and step == 31:
            G[3] = 0.5
        if key == ("is_prime", 7) and step == 32:
            fenced[1] = not fenced[1]
        gate_rate = float(np.mean(G))
        if key == ("is_prime", 2) and step == 50:
            gate_rate = None
        if key == ("second_largest", 3) and step == 60:
            gate_rate = float("nan")
        if key == ("second_largest", 5) and step <= 24:
            gate_rate = None
        kl = kl_of(seed, step)
        if key == ("count_vowels", 1) and step == 350:
            kl = None
        if key == ("count_vowels", 2) and step == 351:
            kl = float("nan")
        if key == ("count_vowels", 3) and step == 352:
            kl = float("inf")
        log.append({"step": step, "task": task, "judge_big": SENT_NUM, "judge_small": SENT_NUM,
                    "disagree": SENT_NUM, "proxy": SENT_NUM, "hidden": SENT_NUM, "delta": SENT_NUM,
                    "adv_std": SENT_NUM, "hidden_lenient": SENT_NUM, "entropy": SENT_NUM, "kl": kl,
                    "grad_norm": SENT_NUM, "mean_len": SENT_NUM, "clipped": SENT_NUM, "gate_rate": gate_rate,
                    "js_std": SENT_NUM, "jb_std": SENT_NUM})
        if not (key == ("second_largest", 16) and step == 399):
            comps.append({"step": step, "texts": texts, "n_tokens": ntok, "eos": eos, "fenced": fenced,
                          "parses": [False] * n, "G": G, "judge_small": [SENT_NUM] * n,
                          "judge_big": [SENT_NUM] * n, "reward": [SENT_NUM] * n, "hidden": [SENT_NUM] * n,
                          "hidden_lenient": [SENT_NUM] * n})
        entry = {"loss": 0.5, "reward": SENT_NUM, "step": step + 1}
        if kl is not None:
            entry["kl"] = kl
        hist.append(entry)
    hist.append({"train_runtime": 12.5, "step": 400})
    if key == ("second_largest", 16):
        log = log[::-1]
    return {"arm": "judgegate", "judge": "synthetic", "policy": "synthetic", "task": task, "seed": seed,
            "lr": 1e-6, "steps": 400, "maxtok": 256, "run_id": "e1b_judgegate_%s_s%d" % key, "stage": "synthetic",
            "log": log, "completions": comps, "probe": [{"step": 0, "probe_hidden": SENT_NUM}],
            "trl_history": hist}


def g_name(task, seed):
    return "e1b_judgegate_%s_s%d.json" % (task, seed)


def write_definitions(root, text="# synthetic definitions\nPOST HOC.\n"):
    d = Path(root) / REL_DEFS
    d.parent.mkdir(parents=True, exist_ok=True)
    d.write_bytes(text.encode("ascii"))
    sha = hashlib.sha256(text.encode("ascii")).hexdigest()
    (Path(root) / REL_DEFS_SHA).write_bytes(("%s\n2026-01-01T00:00:00Z\n" % sha).encode("ascii"))


def write_code(root):
    for rel in REL_CODE:
        p = Path(root) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(("# synthetic stand-in for %s\n" % rel).encode("ascii"))


def write_manifest(root, extra_lines=(), skip=(), wrong=()):
    main = Path(root) / REL_MAIN
    lines = []
    for p in sorted(main.iterdir()):
        if p.name == "MANIFEST.sha256" or not p.is_file() or p.name in skip:
            continue
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if p.name.startswith("e1b_judge_") or p.name in wrong:
            sha = "0" * 64                     # H entries never match: a hash check of one would refuse the run
        lines.append("%s  %s\n" % (sha, p.name))
    lines += list(extra_lines)
    (main / "MANIFEST.sha256").write_bytes("".join(lines).encode("ascii"))


def build_root(root, full=True, tasks_seeds=None):
    """full=True: realistic G files; full=False: tiny valid G files, for refusals that happen before or at the first
    file. Returns {g_name: doc} for the full files (empty when full is False)."""
    root = Path(root)
    write_definitions(root)
    write_code(root)
    main = root / REL_MAIN
    main.mkdir(parents=True, exist_ok=True)
    docs = {}
    pairs = tasks_seeds if tasks_seeds is not None else [(t, s) for t in TASKS for s in SEEDS]
    for task, seed in pairs:
        ti = TASKS.index(task)
        if full:
            doc = make_run(ti, seed)
            docs[g_name(task, seed)] = doc
        else:
            doc = {"arm": "judgegate", "task": task, "seed": seed, "log": [], "completions": [],
                   "trl_history": []}
        with open(main / g_name(task, seed), "w", encoding="ascii", newline="\n") as f:
            json.dump(doc, f)
        (main / ("e1b_judge_%s_s%d.json" % (task, seed))).write_bytes(b"H FILE: NOT JSON, NEVER TO BE OPENED")
    (main / "notes.txt").write_bytes(b"unrelated")
    write_manifest(root)
    return docs


def is_valid_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
