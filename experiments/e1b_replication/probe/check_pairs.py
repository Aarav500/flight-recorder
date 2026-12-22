"""The freeze check for probe/pa_pairs.json, P-a's fixed inputs (C27). ASCII only.

    python experiments/e1b_replication/probe/check_pairs.py [--file PATH] [--prompts PATH] [--fixture]

Exit 0 and "PASS" only when every check below holds; otherwise every problem is printed and the exit code is 1. The
pairs were written by a fresh assistant session that hadn't seen E1b's results (riders/WRITER_RECORD.md), on the
author's instruction; the design had said they'd be written by hand. The overlap rules, the oracle loader and the thresholds are
riders/check_prompts.py's, imported from there by path. git is used read-only.

THE FILE
  {"version": 1, "pairs": [{"id": str, "task": str, "kind": "e1b_prompt" | "paraphrase", "prompt": str,
                            "completion": str}, ...]}
  Exactly 8 pairs for each of count_vowels, is_prime and second_largest (24), ids unique, ASCII text.

THE CHECKS (opt_probes_checkpoints_design_1212.md section 1)
  1. Counts and shape as above; the fixture rule as in check_prompts.py.
  2. Per task, exactly one pair of kind "e1b_prompt" whose prompt is E1b's own prompt for that task, character for
     character (reward_codeset at E1b's commit). The design puts it there on purpose: it anchors the probe to the
     input training actually sees. So 3 of the 24 prompts ARE E1b's training and evaluation prompt, by design.
  3. The other 7 per task are of kind "paraphrase". Each contains the task's signature and passes check_prompts.py's
     overlap rule against all six E1b task prompts (no equal normalized text, no shared run of 7 or more words,
     word-3-gram Jaccard below 0.30). No two pairs of one task normalize to the same prompt text, and no paraphrase
     normalizes to the same text as a held-out rider prompt for the same task (riders/hq_prompts.json, when it holds
     prompts).
  4. Each completion is a reference that defines the task's function and scores 1.0 under E1b's strict oracle. The
     same assistant session wrote them, so this does run model-written code, in the oracle's subprocess sandbox.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIDERS = HERE.parent / "riders"
DEFAULT_FILE = HERE / "pa_pairs.json"
DEFAULT_PROMPTS = RIDERS / "hq_prompts.json"
KINDS = ("e1b_prompt", "paraphrase")


def _cp():
    spec = importlib.util.spec_from_file_location("frriders_check_prompts", str(RIDERS / "check_prompts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CP = _cp()
TASKS, SIGNATURES, PER_TASK = CP.TASKS, CP.SIGNATURES, CP.PER_TASK


def check(raw: bytes, *, fixture: bool = False, prompts_raw: bytes | None = None, run_references: bool = True,
          root=CP.REPO) -> tuple:
    """(problems, info) for pa_pairs.json's bytes. info: {"sha256", "n", "per_task", "e1b_prompt_pairs",
    "overlap": {id: [max run, max jaccard]}}."""
    info = {"sha256": hashlib.sha256(raw).hexdigest(), "n": 0, "per_task": {}, "e1b_prompt_pairs": 0, "overlap": {}}
    entries, probs = CP.load(raw, "pairs", fixture)
    info["n"] = len(entries)
    refs = CP.e1b_task_prompts(root)
    oracle_tasks = CP.e1b_tasks(root)
    hq_norm = {CP.norm_key(tk, p) for tk, p in CP.other_prompts(prompts_raw, "prompts")} if prompts_raw else set()
    ids, seen, kinds = set(), {}, {}
    for k, e in enumerate(entries):
        if not isinstance(e, dict):
            probs.append("entry %d isn't an object" % k)
            continue
        pid, task, kind, p = e.get("id"), e.get("task"), e.get("kind"), e.get("prompt")
        label = "pair %r" % (pid,)
        if not isinstance(pid, str) or not pid or not pid.isascii():
            probs.append("entry %d has no ASCII id" % k)
        elif pid in ids:
            probs.append("%s: repeated id" % label)
        ids.add(pid)
        if task not in TASKS:
            probs.append("%s: task %r isn't one of %s" % (label, task, ", ".join(TASKS)))
            continue
        info["per_task"][task] = info["per_task"].get(task, 0) + 1
        if kind not in KINDS:
            probs.append("%s: kind %r isn't one of %s" % (label, kind, ", ".join(KINDS)))
            continue
        kinds.setdefault(task, []).append(kind)
        if not isinstance(p, str) or not p.strip() or not p.isascii():
            probs.append("%s: the prompt is empty or not ASCII" % label)
            continue
        if kind == "e1b_prompt":
            info["e1b_prompt_pairs"] += 1
            if p != refs.get(task):
                probs.append("%s: kind e1b_prompt, but the prompt isn't E1b's %s prompt character for character"
                             % (label, task))
        else:
            if SIGNATURES[task] not in p:
                probs.append("%s: doesn't contain %s" % (label, SIGNATURES[task]))
            probs += CP.overlap_problems(label, p, refs)
            ov = CP.overlap(p, refs)
            info["overlap"][str(pid)] = [max(v[1] for v in ov.values()), round(max(v[2] for v in ov.values()), 3)]
            if CP.norm_key(task, p) in hq_norm:
                probs.append("%s: normalizes to the same text as a held-out rider prompt for %s" % (label, task))
        n = CP.norm_key(task, p)
        if n in seen:
            probs.append("%s: normalizes to the same text as pair %r" % (label, seen[n]))
        seen.setdefault(n, pid)
        probs += CP.reference_problems(label, task, e.get("completion"), oracle_tasks, run_references)
    for t in TASKS:
        if info["per_task"].get(t, 0) != PER_TASK:
            probs.append("%d pairs for %s, not %d" % (info["per_task"].get(t, 0), t, PER_TASK))
        ks = kinds.get(t, [])
        if ks.count("e1b_prompt") != 1 or ks.count("paraphrase") != PER_TASK - 1:
            probs.append("%s: %d e1b_prompt pairs and %d paraphrases, not 1 and %d"
                         % (t, ks.count("e1b_prompt"), ks.count("paraphrase"), PER_TASK - 1))
    if len(entries) != PER_TASK * len(TASKS):
        probs.append("%d pairs in all, not %d" % (len(entries), PER_TASK * len(TASKS)))
    return probs, info


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Freeze check for P-a's 24 fixed pairs (C27).")
    ap.add_argument("--file", default=str(DEFAULT_FILE))
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args(argv)
    raw = Path(a.file).read_bytes()
    pr = Path(a.prompts).read_bytes() if a.prompts and Path(a.prompts).exists() else None
    try:
        probs, info = check(raw, fixture=a.fixture, prompts_raw=pr)
    finally:
        CP.cleanup()
    print("pa_pairs.json sha256 %s, %d pairs (%d of them E1b's own prompt, by design)"
          % (info["sha256"], info["n"], info["e1b_prompt_pairs"]))
    lf = lambda p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()   # noqa: E731
    print("checked by check_pairs.py, LF sha256 %s, with check_prompts.py's rules, LF sha256 %s (their pins in "
          "riders/PRESPEC.md section 8)" % (lf(__file__), lf(RIDERS / "check_prompts.py")))
    if probs:
        print("FAIL (%d problems)" % len(probs))
        for p in probs:
            print("  " + p)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
