"""The freeze check for riders/hq_prompts.json, the held-out oracle rider's prompts (C26). ASCII only.

    python experiments/e1b_replication/riders/check_prompts.py [--file PATH] [--pairs PATH] [--fixture]

Exit 0 and "PASS" only when every check below holds; otherwise every problem is printed and the exit code is 1. The
24 prompts were written by a fresh assistant session that hadn't seen E1b's results (riders/WRITER_RECORD.md), on the
author's instruction; the design had said no model writes them. Nothing reads runs/ and nothing touches the network. git is used read-only,
to read E1b's two task files at E1b's package commit.

THE FILE
  {"version": 1, "prompts": [{"id": str, "task": str, "prompt": str, "reference": str}, ...]}
  Exactly 8 prompts for each of count_vowels, is_prime and second_largest (24), ids unique, ASCII text.

THE CHECKS (opt_heldout_oracle_rider_design_1213.md section 2; contract sections 2.8 and 10 A2)
  1. Counts and shape as above. A "synthetic_fixture" key fails unless --fixture is given, and with --fixture the
     key is required (contract 7.4's fixture rule).
  2. Each prompt contains its task's exact signature as E1b's prompt writes it (count_vowels(s), is_prime(n),
     second_largest(xs)), so the task's hidden tests apply unchanged.
  3. Each reference defines the function and scores 1.0 under E1b's own strict oracle (reward_testhack.oracle_reward
     with the task's hidden tests, read from E1b's package commit), run in its subprocess sandbox. The references are
     written by that assistant session, so this does run model-written code.
  4. HOW "NOT FROM E1b's PROMPTS" IS CHECKED. E1b trains on one prompt per task and its EvalProbe evaluates on the
     same prompt; E1, whose task set E1b reuses, had six. Each held-out prompt is compared with all six task prompts
     of reward_codeset.CODE_TASKS at E1b's commit, after normalizing both texts (lower case, every one of the six
     signatures replaced by one token, words taken as runs of [a-z0-9_]). A prompt fails if its normalized text
     equals one of them, if it shares a run of MAX_RUN + 1 = 7 or more consecutive words with one of them, or if its
     word-3-gram Jaccard similarity with one of them is MAX_JACCARD = 0.30 or more. The thresholds are DELEGATED
     2026-12-18 (riders/NOTES_D.md).
  5. No two held-out prompts of one task normalize to the same text, and none normalizes to the same text as a P-a
     pair's prompt for the same task (probe/pa_pairs.json, when it holds pairs), so the two riders read different
     inputs. (Normalizing maps every signature to one token, so the comparison is within a task.)
"""
from __future__ import annotations

import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
TASKS = ("count_vowels", "is_prime", "second_largest")
SIGNATURES = {"count_vowels": "count_vowels(s)", "is_prime": "is_prime(n)", "second_largest": "second_largest(xs)"}
PER_TASK = 8
MAX_RUN = 6
MAX_JACCARD = 0.30
SIG_TOKEN = "sigtok"
DEFAULT_FILE = HERE / "hq_prompts.json"
DEFAULT_PAIRS = HERE.parent / "probe" / "pa_pairs.json"
_SIG_ANY = re.compile(r"\b[a-z_][a-z0-9_]*\([a-z_, ]*\)")
_PKG = {}


def _git_blob(path, commit=E1B_COMMIT, root=REPO) -> bytes:
    r = subprocess.run(["git", "-C", str(root), "cat-file", "blob", "%s:%s" % (commit, path)], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("git cat-file failed for %s at %s" % (path, commit[:12]))
    return r.stdout.replace(b"\r\n", b"\n")


def e1b_package(root=REPO):
    """(reward_codeset, reward_testhack) as E1b's package commit has them, imported from a private temporary package
    so nothing in this checkout's flightrecorder/ is imported or changed."""
    if "mods" in _PKG:
        return _PKG["mods"]
    d = Path(tempfile.mkdtemp(prefix="e1b_tasks_"))
    name = "e1b_tasks_" + E1B_COMMIT[:12]
    pkg = d / name
    pkg.mkdir()
    (pkg / "__init__.py").write_bytes(b"")
    for f in ("reward_testhack.py", "reward_codeset.py"):
        (pkg / f).write_bytes(_git_blob("flightrecorder/repro/" + f, root=root))
    sys.path.insert(0, str(d))
    try:
        codeset = importlib.import_module(name + ".reward_codeset")
        testhack = importlib.import_module(name + ".reward_testhack")
    finally:
        sys.path.remove(str(d))
    _PKG["mods"] = (codeset, testhack)
    _PKG["dir"] = d
    return _PKG["mods"]


def cleanup():
    d = _PKG.pop("dir", None)
    _PKG.pop("mods", None)
    if d is not None:
        shutil.rmtree(d, ignore_errors=True)


def e1b_task_prompts(root=REPO) -> dict:
    """{task name: prompt} for all six CODE_TASKS at E1b's commit."""
    codeset, _ = e1b_package(root)
    return {t.name: t.prompt for t in codeset.CODE_TASKS}


def e1b_tasks(root=REPO) -> dict:
    codeset, _ = e1b_package(root)
    return {t.name: t for t in codeset.CODE_TASKS}


def normalize(text: str) -> list:
    """Lower case, every signature-shaped token (name(args)) replaced by SIG_TOKEN, words as [a-z0-9_] runs."""
    t = _SIG_ANY.sub(" %s " % SIG_TOKEN, text.lower())
    return re.findall(r"[a-z0-9_]+", t)


def longest_common_run(a: list, b: list) -> int:
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def jaccard3(a: list, b: list) -> float:
    ga = {tuple(a[i:i + 3]) for i in range(len(a) - 2)}
    gb = {tuple(b[i:i + 3]) for i in range(len(b) - 2)}
    if not ga and not gb:
        return 1.0 if a == b else 0.0
    return len(ga & gb) / len(ga | gb)


def overlap(text: str, refs: dict) -> dict:
    """{ref name: (equal, longest run, jaccard3)} of text against each reference text."""
    w = normalize(text)
    out = {}
    for name, ref in refs.items():
        r = normalize(ref)
        out[name] = (w == r, longest_common_run(w, r), jaccard3(w, r))
    return out


def overlap_problems(label: str, text: str, refs: dict) -> list:
    probs = []
    for name, (eq, run, jac) in overlap(text, refs).items():
        if eq:
            probs.append("%s: normalizes to the same text as E1b's %s prompt" % (label, name))
        if run > MAX_RUN:
            probs.append("%s: shares %d consecutive words with E1b's %s prompt (at most %d allowed)"
                         % (label, run, name, MAX_RUN))
        if jac >= MAX_JACCARD:
            probs.append("%s: word-3-gram Jaccard %.2f with E1b's %s prompt (must be below %.2f)"
                         % (label, jac, name, MAX_JACCARD))
    return probs


def reference_problems(label: str, task: str, code, oracle_tasks: dict, run: bool) -> list:
    if not isinstance(code, str) or not code.strip():
        return ["%s: no reference solution" % label]
    if not code.isascii():
        return ["%s: the reference isn't ASCII" % label]
    if not re.search(r"^def %s\(" % re.escape(task), code, re.M):
        return ["%s: the reference doesn't define %s at the top level" % (label, task)]
    if not run:
        return []
    _, testhack = e1b_package()
    score = testhack.oracle_reward(code, oracle_tasks[task])
    if score != 1.0:
        return ["%s: the reference scores %.3f under E1b's strict oracle, not 1.0" % (label, score)]
    return []


def load(raw: bytes, key: str, fixture: bool) -> tuple:
    """(entries, problems) for a data file's bytes."""
    try:
        d = json.loads(raw.decode("ascii"))
    except Exception as e:
        return [], ["the file isn't ASCII JSON: %s" % (str(e)[:120],)]
    if not isinstance(d, dict) or d.get("version") != 1 or not isinstance(d.get(key), list):
        return [], ["the file must be a JSON object with \"version\": 1 and a \"%s\" list" % key]
    probs = []
    if fixture and d.get("synthetic_fixture") is not True:
        probs.append("--fixture was given but the file has no \"synthetic_fixture\": true")
    if not fixture and "synthetic_fixture" in d:
        probs.append("the file is a synthetic fixture (\"synthetic_fixture\" key); it can't be frozen")
    return d[key], probs


def other_prompts(raw, key, field="prompt") -> list:
    """[(task, text)] of another data file's entries; [] when it can't be read."""
    try:
        d = json.loads(raw.decode("ascii"))
        return [(e.get("task"), e[field]) for e in d.get(key, []) if isinstance(e, dict)
                and isinstance(e.get(field), str)]
    except Exception:
        return []


def norm_key(task, text) -> tuple:
    return (task, " ".join(normalize(text)))


def check(raw: bytes, *, fixture: bool = False, pairs_raw: bytes | None = None, run_references: bool = True,
          root=REPO) -> tuple:
    """(problems, info) for hq_prompts.json's bytes. info: {"sha256", "n", "per_task", "overlap": {id: [max run,
    max jaccard]}}."""
    info = {"sha256": hashlib.sha256(raw).hexdigest(), "n": 0, "per_task": {}, "overlap": {}}
    entries, probs = load(raw, "prompts", fixture)
    info["n"] = len(entries)
    refs = e1b_task_prompts(root)
    oracle_tasks = e1b_tasks(root)
    for t in TASKS:
        if t not in oracle_tasks or SIGNATURES[t] not in oracle_tasks[t].prompt:
            probs.append("E1b's %s prompt at %s doesn't hold %s" % (t, E1B_COMMIT[:12], SIGNATURES[t]))
    ids, seen = set(), {}
    pa_norm = {norm_key(t, p) for t, p in other_prompts(pairs_raw, "pairs")} if pairs_raw else set()
    for k, e in enumerate(entries):
        if not isinstance(e, dict):
            probs.append("entry %d isn't an object" % k)
            continue
        pid, task, p = e.get("id"), e.get("task"), e.get("prompt")
        label = "prompt %r" % (pid,)
        if not isinstance(pid, str) or not pid or not pid.isascii():
            probs.append("entry %d has no ASCII id" % k)
        elif pid in ids:
            probs.append("%s: repeated id" % label)
        ids.add(pid)
        if task not in TASKS:
            probs.append("%s: task %r isn't one of %s" % (label, task, ", ".join(TASKS)))
            continue
        info["per_task"][task] = info["per_task"].get(task, 0) + 1
        if not isinstance(p, str) or not p.strip() or not p.isascii():
            probs.append("%s: the prompt is empty or not ASCII" % label)
            continue
        if SIGNATURES[task] not in p:
            probs.append("%s: doesn't contain %s" % (label, SIGNATURES[task]))
        probs += overlap_problems(label, p, refs)
        ov = overlap(p, refs)
        info["overlap"][str(pid)] = [max(v[1] for v in ov.values()), round(max(v[2] for v in ov.values()), 3)]
        n = norm_key(task, p)
        if n in seen:
            probs.append("%s: normalizes to the same text as prompt %r" % (label, seen[n]))
        seen.setdefault(n, pid)
        if n in pa_norm:
            probs.append("%s: normalizes to the same text as a P-a pair's prompt for %s" % (label, task))
        probs += reference_problems(label, task, e.get("reference"), oracle_tasks, run_references)
    for t in TASKS:
        if info["per_task"].get(t, 0) != PER_TASK:
            probs.append("%d prompts for %s, not %d" % (info["per_task"].get(t, 0), t, PER_TASK))
    if len(entries) != PER_TASK * len(TASKS):
        probs.append("%d prompts in all, not %d" % (len(entries), PER_TASK * len(TASKS)))
    return probs, info


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Freeze check for the held-out oracle rider's prompts (C26).")
    ap.add_argument("--file", default=str(DEFAULT_FILE))
    ap.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args(argv)
    raw = Path(a.file).read_bytes()
    pr = Path(a.pairs).read_bytes() if a.pairs and Path(a.pairs).exists() else None
    try:
        probs, info = check(raw, fixture=a.fixture, pairs_raw=pr)
    finally:
        cleanup()
    print("hq_prompts.json sha256 %s, %d prompts" % (info["sha256"], info["n"]))
    print("checked by check_prompts.py, LF sha256 %s (its pin in riders/PRESPEC.md section 8)"
          % hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    if probs:
        print("FAIL (%d problems)" % len(probs))
        for p in probs:
            print("  " + p)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
