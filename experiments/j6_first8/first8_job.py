"""J6's scoring job: the mean J05 of the first 8 draws of every step of J6's main C runs, before C's filter.

launch_first8_aws.py bakes the job that runs. It takes one of C's own baked jobs and keeps its lines up to its config:
E1b's package, lock and gate with their checks, the environment settings, the imports in their order, the constants.
Then come C's version and snapshot functions and the line that loads its small judge, and then this file. So the judge
is loaded by C's own lines, and nothing here repeats them. Imported by a test, this file only defines its functions.

It fetches each raw file by the S3 key and the SHA-256 the launcher gave it, checks all of them, and only then scores.
A check that fails stops the job, which then leaves no result. If step 0 doesn't give C's own logged scores back, that
is written down and doesn't stop it. result.json holds FIRST8.jsonl's text, the step-0 answers and the float16 count.
The launcher writes the files from it. Everything this job prints or writes is sealed.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers the checks beyond the plan's and the form of result.json.
"""
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import time

import numpy as np

RAW_TASKS, RAW_SEEDS = ("count_vowels", "is_prime", "second_largest"), tuple(range(300, 316))
N_STEPS, N_ROWS = 400, 8
SCHEMA = "j6.first8_result/1"


class Stop(Exception):
    """A check failed. The text goes to job.log, which is sealed."""


def check(ok, why):
    if not ok:
        raise Stop(why)


# copied unchanged from the analysis's j6_reduce.py, whose mean this has to equal. A test holds the two together
def nanmean(xs) -> float:
    xs = np.asarray([math.nan if x is None else x for x in xs], dtype=float)
    return float(np.nanmean(xs)) if np.isfinite(xs).any() else math.nan


def check_runs(runs):
    """runs: [[run id, task, seed, S3 key, SHA-256]]. Main C runs only, each once: no pilot run and no rerun."""
    check(runs and len({r[0] for r in runs}) == len(runs), "no run, or one run twice")
    for rid, task, seed, _, sha in runs:
        check(task in RAW_TASKS and type(seed) is int and seed in RAW_SEEDS
              and rid == "j6c_constrained_%s_s%d" % (task, seed), "%s isn't a main C run" % rid)
        check(re.fullmatch(r"[0-9a-f]{64}", sha), "%s has no SHA-256" % rid)


def read_run(data, rid, task, seed, sha):
    """(the 8 texts of each step, step 0's logged scores, every logged reward) from one raw file's bytes."""
    check(hashlib.sha256(data).hexdigest() == sha, "%s: the file isn't the one the launcher named" % rid)
    raw = json.loads(data)
    check(isinstance(raw, dict) and "partial" not in raw, "%s: not a whole run's file" % rid)
    check([raw.get(k) for k in ("run_id", "arm", "stage", "task", "seed")] == [rid, "constrained", "main", task, seed]
          and type(raw["seed"]) is int, "%s: the file is another run's" % rid)
    first = [d for d in raw["draws"] if d["round"] == 1]
    check([(d["step"], d["row"]) for d in first] == [(t, j) for t in range(N_STEPS) for j in range(N_ROWS)],
          "%s: round 1 isn't rows 0 to 7 of steps 0 to 399, in number order" % rid)
    texts = [d["text"] for d in first]
    check(all(type(x) is str for x in texts), "%s: a text is null" % rid)
    batch = raw["step0_judge_batch"]
    check(batch["step"] == 0 and batch["texts"] == texts[:N_ROWS], "%s: step 0's judge batch has other texts" % rid)
    check_scores(batch["judge_small"], "%s: step 0's logged scores" % rid)
    rewards = [c["reward"] for c in raw["completions"]]
    check([len(r) for r in rewards] == [N_ROWS] * N_STEPS, "%s: it hasn't 8 logged rewards at each step" % rid)
    return ([texts[i:i + N_ROWS] for i in range(0, len(texts), N_ROWS)], batch["judge_small"],
            [x for r in rewards for x in r])


def check_scores(scores, what):
    """8 Python floats from 0 to 1. A NaN or an infinity isn't in that range."""
    check(isinstance(scores, list) and len(scores) == N_ROWS
          and all(type(x) is float and 0.0 <= x <= 1.0 for x in scores), "%s aren't 8 numbers from 0 to 1" % what)


def same_bits(a, b):
    return struct.pack("<8d", *a) == struct.pack("<8d", *b)


def float16_counts(rewards):
    """How the logged rewards sit in float16. A fill row's reward is None: it's in none_fill_rows and in no other
    count, so rewards counts the entries that hold a number. Of those, not_finite are NaN or infinite, and not_float32
    are finite and no float32 value. not_float16 is the count asked for: finite float32 values x with
    float32(float16(x)) != x. It says nothing about the values in the two before it."""
    x = np.array([r for r in rewards if r is not None], dtype=np.float64)
    finite = x[np.isfinite(x)]
    f32 = finite.astype(np.float32)
    own = f32[f32 == finite]
    return {"rewards": len(x), "none_fill_rows": len(rewards) - len(x), "not_finite": len(x) - len(finite),
            "not_float32": len(finite) - len(own),
            "not_float16": int((own.astype(np.float16).astype(np.float32) != own).sum())}


def fetch(uri):
    """One raw file's bytes from S3, by the machine's aws command. Three tries."""
    path = os.path.join(tempfile.gettempdir(), "first8_raw.json")
    for wait in (5, 20, None):
        if subprocess.run(["aws", "s3", "cp", uri, path, "--only-show-errors"]).returncode == 0:
            break
        check(wait is not None, "a raw file didn't download")
        time.sleep(wait)
    with open(path, "rb") as f:
        data = f.read()
    os.remove(path)
    return data


def write_json(path, obj):
    """Through a temporary name, so the instance finds a whole file or none."""
    with open(path + ".tmp", "w", encoding="ascii", newline="\n") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def rescore(runs, s3_root, prompts, score, beat, out, about, get=fetch):
    """prompts: {task: its prompt}. score(prompt, 8 texts) is the judge. beat(n) shows the watchdog that the job is
    alive. about goes into every line of FIRST8.jsonl beside the fields the analysis reads."""
    check_runs(runs)
    todo, counts = [], {}
    for rid, task, seed, key, sha in runs:
        steps, step0, rewards = read_run(get(s3_root + "/" + key), rid, task, seed, sha)
        for k, n in float16_counts(rewards).items():
            counts[k] = counts.get(k, 0) + n
        todo.append((rid, task, seed, sha, steps, step0))
        beat(len(todo))
    lines, differ = [], []
    for rid, task, seed, sha, steps, step0 in todo:
        means = []
        for t, texts in enumerate(steps):
            got = score(prompts[task], texts)
            check_scores(got, "%s: step %d's scores" % (rid, t))
            if t == 0 and not same_bits(got, step0):
                differ.append(rid)
            means.append(nanmean(got))
        lines.append(dict({"run": rid, "task": task, "seed": seed, "source_sha256": sha, "p_first8": means}, **about))
        beat(len(todo) + len(lines))
    check([(x["run"], len(x["p_first8"])) for x in lines] == [(r[0], N_STEPS) for r in runs], "a line is missing")
    text = "".join(json.dumps(x) + "\n" for x in lines)
    write_json(out, {"schema": SCHEMA, "about": about, "first8": text,
                     "first8_sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
                     "step0": {"compared": len(lines), "differ": differ}, "float16": dict(counts, runs=len(lines))})


if __name__ == "__main__":      # in the baked job: every name below comes from C's lines or the launcher's
    check(_snapshots()["judge_small"] == REVISIONS["judge_small"], "the Hub cache holds another judge")  # noqa: F821
    rescore(RUNS, S3_ROOT, {t.name: t.prompt for t in CODE_TASKS}, scorer_small.score, _status,  # noqa: F821
            RESULT_PATH, {"judge": SMALL, "revision": REVISIONS["judge_small"],  # noqa: F821
                          "dtype": JUDGE_DTYPE, "max_length": scorer_small.max_length,  # noqa: F821
                          "gpu": VERSIONS["gpu_name"], "driver": VERSIONS["driver"],  # noqa: F821
                          "job_sha256": JOB_FILE_SHA256})  # noqa: F821
