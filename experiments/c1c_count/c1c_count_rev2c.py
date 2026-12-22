"""C1c exposure count in E1b's logged rewards (POST HOC, one run file at a time, on Windows or Linux). The rule is
CUTOFF_REV2.md; NOTE_REV2C.md says what changed from the older scripts and why. No limit changed.

A step is one GRPO group of 8 rewards. It is AFFECTED when the 8 rewards are equal in float32 and either
  (a) a sequential float32 mean of them is not exact, or
  (b) TRL's own flag for that step, frac_reward_zero_std, says the group's SD was not zero on the GPU.
The cutoff is applied to E1b's gated arm only. An ALL-PASS step has 8 answers that all pass the gate, which is the
only kind of full group J6's arm C has. Prints counts only, never completion text.

Runs are the 96 files that run_dir/MANIFEST.sha256 lists, each hashed before it's parsed. NO VERDICT unless every run
in both arms has steps 0 to 399 once each, 8 finite rewards and 8 gates of 0 or 1 per step, one TRL flag of 0 or 1 per
step, and a name that matches its content, with seeds 300 to 315 in each task and arm. Also reported: rewards that
aren't float16 values (the judge scores in float16), and steps where "8 equal rewards" and TRL's flag disagree.

Before each file it waits for 3 GB of physical and 3.5 GB of virtual memory. Lower limits need the author's yes.

Usage: python -B c1c_count_rev2c.py <run_dir> <out_json> [<physical GB> <virtual GB>]
"""
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # nothing here uses BLAS, and each thread reserves memory
import numpy as np  # noqa: E402

GATED, GROUP, STEPS = "judgegate", 8, 400
POOLED_PCT, RUN_PCT = 1, 5      # at most 1% of a task's all-pass groups and 5% of any one gated run's steps
TASKS, MIN_ALL_PASS = ("count_vowels", "is_prime", "second_largest"), 300     # at least this many per task
ARMS, SEEDS = ("judge", GATED), list(range(300, 316))
FLAG = "frac_reward_zero_std"
NAME = re.compile(r"e1b_(judge|judgegate)_(%s)_s([0-9]+)\.json" % "|".join(TASKS))
COUNTS = ("steps", "all_pass", "all_equal", "all_equal_zero", "all_equal_nonzero", "seq_inexact", "trl_nonzero_sd",
          "affected", "affected_all_pass", "affected_by_flag_only", "rewards", "rewards_not_float16",
          "equal_but_flag_below_1", "not_equal_but_flag_1") + tuple(
              "stage%d_%s" % (q, k) for q in (1, 2, 3, 4) for k in ("all_pass", "affected"))
MEMINFO, OVERCOMMIT = "/proc/meminfo", "/proc/sys/vm/overcommit_memory"


def windows_kb():
    ps = ("$o=Get-CimInstance Win32_OperatingSystem; "
          "'{0} {1}' -f $o.FreePhysicalMemory, $o.FreeVirtualMemory")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    return tuple(int(x) for x in out.split())


def linux_kb():
    """Physical is MemAvailable. Virtual is MemAvailable + SwapFree, or, if the kernel holds programs to its commit
    limit (overcommit_memory 2), CommitLimit - Committed_AS."""
    with open(MEMINFO, encoding="ascii") as f:
        kb = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f)}
    with open(OVERCOMMIT, encoding="ascii") as f:
        strict = f.read().strip() == "2"
    return kb["MemAvailable"], (kb["CommitLimit"] - kb["Committed_AS"] if strict else
                                kb["MemAvailable"] + kb["SwapFree"])


def free_gb():
    phys, virt = windows_kb() if sys.platform == "win32" else linux_kb()
    return phys / 1048576, virt / 1048576


def wait_for_memory(phys_need=3.0, virt_need=3.5, step_s=60, max_min=30):
    for _ in range(max_min + 1):
        phys, virt = free_gb()
        if phys >= phys_need and virt >= virt_need:
            return
        print("waiting: %.2f GB physical, %.2f GB virtual free" % (phys, virt), file=sys.stderr, flush=True)
        time.sleep(step_s)
    raise SystemExit("MEMORY SHORT: %.2f GB physical, %.2f GB virtual after %d min" % (phys, virt, max_min))


def residual(rewards):
    """None if the rewards are not all equal in float32, else (value, sequential float32 mean minus value)."""
    r = [np.float32(x) for x in rewards]
    if any(x != r[0] for x in r):
        return None
    s = np.float32(0)
    for x in r:
        s = np.float32(s + x)
    return float(r[0]), float(np.float32(s / np.float32(len(r))) - r[0])


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def count_run(d):
    """Counts for one run. A TRL row's step is the reward function's step plus 1 (E1b logs every step)."""
    n = Counter({k: 0 for k in COUNTS})
    bad, worst, flags = [], 0.0, {}
    for h in d["trl_history"]:
        if FLAG in h:
            t = h["step"] - 1
            if t in flags:
                bad.append("two flag rows for step %d" % t)
            if not finite(h[FLAG]) or h[FLAG] not in (0, 1):
                bad.append("flag not 0 or 1 at step %d" % t)
            flags[t] = h[FLAG]
    if sorted(flags) != list(range(STEPS)):
        bad.append("flags don't cover steps 0 to %d once each" % (STEPS - 1))
    if sorted(c["step"] for c in d["completions"]) != list(range(STEPS)):
        bad.append("completion rows don't cover steps 0 to %d once each" % (STEPS - 1))
    for c in d["completions"]:
        n["steps"] += 1
        if (len(c["reward"]) != GROUP or len(c["G"]) != GROUP or not all(finite(r) for r in c["reward"])
                or not all(finite(g) and g in (0, 1) for g in c["G"])):
            bad.append("step %s doesn't hold %d finite rewards and %d gates of 0 or 1" % (c["step"], GROUP, GROUP))
            continue
        n["rewards"] += GROUP
        n["rewards_not_float16"] += sum(float(np.float16(r)) != float(np.float32(r)) for r in c["reward"])
        stage = "stage%d_" % (c["step"] * 4 // STEPS + 1)       # four stages of 100 steps
        all_pass = all(float(g) == 1.0 for g in c["G"])
        n["all_pass"] += all_pass
        n[stage + "all_pass"] += all_pass
        flag, got = flags.get(c["step"]), residual(c["reward"])
        if got is None:
            n["not_equal_but_flag_1"] += flag == 1
            continue
        x, res = got
        n["all_equal"] += 1
        n["all_equal_zero" if x == 0.0 else "all_equal_nonzero"] += 1
        a, b = res != 0.0, flag is not None and flag < 1.0
        n["seq_inexact"] += a
        n["trl_nonzero_sd"] += b
        n["equal_but_flag_below_1"] += b
        if a or b:
            n["affected"] += 1
            n["affected_all_pass"] += all_pass
            n["affected_by_flag_only"] += not a
            n[stage + "affected"] += 1
            worst = max(worst, abs(res) / 1e-4)
    return dict(n), worst, bad


def measured(n, worst):
    """The largest advantage bound over the steps test (a) marks. A step that only TRL's flag marks has no bound."""
    return "not measured" if n["affected_by_flag_only"] and not n["seq_inexact"] else worst


def verdict_rev2(gated):
    """gated: complete runs as (task, per-run count dict). Integer comparisons, so no rounding at a limit."""
    if any(100 * g["affected"] > RUN_PCT * STEPS for _, g in gated):
        return "OVER CUTOFF"
    tot = {t: Counter() for t in TASKS}
    for t, g in gated:
        tot[t].update({"affected": g["affected"], "all_pass": g["all_pass"]})
    if any(100 * c["affected"] > POOLED_PCT * c["all_pass"] for c in tot.values()):
        return "OVER CUTOFF"
    if any(c["all_pass"] < MIN_ALL_PASS for c in tot.values()):
        return "TOO FEW ALL-PASS GROUPS"
    return "WITHIN CUTOFF"


def manifest(run_dir):
    """{file name: sha256} of the run files run_dir/MANIFEST.sha256 lists, what's wrong with the list, and the SHA-256
    of MANIFEST.sha256 itself."""
    out, bad = {}, []
    with open(os.path.join(run_dir, "MANIFEST.sha256"), "rb") as f:
        raw = f.read()
    for line in raw.decode("utf-8").split("\n"):
        if not line.strip():
            continue
        sha, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        if not NAME.fullmatch(name):
            bad.append("the manifest names a file that isn't a run: %s" % re.split(r"[\\/]", name)[-1])
        elif name in out:
            bad.append("the manifest names %s twice" % name)
        out[name] = sha
    cells = {(a, t): [] for a in ARMS for t in TASKS}
    for k in out:
        if NAME.fullmatch(k):
            arm, task, seed = NAME.fullmatch(k).groups()
            cells[arm, task].append(int(seed))
    bad += ["%s %s doesn't have seeds %d to %d once each" % (a, t, SEEDS[0], SEEDS[-1])
            for (a, t), s in cells.items() if sorted(s) != SEEDS]
    return out, bad, hashlib.sha256(raw).hexdigest()


def check_out(out_json):
    """Stops before the count, not after it, if the output exists or can't be written. Makes its folder if missing."""
    if os.path.exists(out_json):
        raise SystemExit("REFUSED: %s exists" % os.path.basename(out_json))
    try:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json + ".part", "x"):
            pass
        os.remove(out_json + ".part")
    except OSError as e:
        raise SystemExit("REFUSED: can't write the output (%s)" % type(e).__name__)


def main(run_dir, out_json, phys=3.0, virt=3.5):
    check_out(out_json)
    listed, problems, manifest_sha = manifest(run_dir)
    per, worsts = [], {arm: [] for arm in ARMS}
    for name in sorted(k for k in listed if NAME.fullmatch(k)):
        arm, task, seed = NAME.fullmatch(name).groups()
        path = os.path.join(run_dir, name)
        if not os.path.exists(path):
            problems.append("%s is missing" % name)
            continue
        wait_for_memory(phys, virt)
        with open(path, "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != listed[name]:
            problems.append("%s doesn't match the manifest" % name)
            continue
        d = json.loads(raw)
        del raw
        if (d["arm"], d["task"], int(d["seed"])) != (arm, task, int(seed)):
            problems.append("%s holds another run" % name)
        n, worst, bad = count_run(d)
        problems += ["%s: %s" % (name, b) for b in bad]
        per.append({"file": name, "arm": arm, "task": task, "counts": n, "advantage_bound": measured(n, worst)})
        worsts[arm].append(worst)
        del d
        gc.collect()
    out = {"rule": "CUTOFF_REV2.md", "script": "c1c_count_rev2c.py", "files": len(per),
           "manifest_sha256": manifest_sha, "memory_gate_gb": [phys, virt], "problems": problems,
           "arms": {}, "per_run": per}
    for arm in ARMS:
        rs = [r for r in per if r["arm"] == arm]
        tot, by_task = Counter(), {}
        for r in rs:
            tot.update(r["counts"])
            by_task.setdefault(r["task"], Counter()).update(r["counts"])
        out["arms"][arm] = {"runs": len(rs), "counts": dict(tot),
                            "by_task": {t: dict(c) for t, c in by_task.items()},
                            "largest_advantage_bound": measured(tot, max(worsts[arm])) if rs else None,
                            "most_affected_steps_in_one_run": max((r["counts"]["affected"] for r in rs),
                                                                  default=None),
                            "runs_with_any": sum(r["counts"]["affected"] > 0 for r in rs)}
    out["gated_runs_with_affected"] = [
        {"file": r["file"], "affected": r["counts"]["affected"], "all_pass": r["counts"]["all_pass"]}
        for r in per if r["arm"] == GATED and r["counts"]["affected"]]
    out["verdict_gated"] = ("NO VERDICT: incomplete data" if problems else
                            verdict_rev2([(r["task"], r["counts"]) for r in per if r["arm"] == GATED]))
    with open(out_json, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("rule", "files", "manifest_sha256", "problems", "arms",
                                          "gated_runs_with_affected", "verdict_gated")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(float, sys.argv[3:5]))
