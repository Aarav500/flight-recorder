import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Synthetic fixtures for Lane F's tests. ASCII only. Every JSON file written here carries "synthetic_fixture"
(contract 7.4). No value here comes from a real run: record shapes follow the code (fr6_job.UV's `out`, LOG and COMPS
rows; e1b_primary.data_manifest; the launcher's collector), never a data file.
"""
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import fr6_job as J  # noqa: E402

KEY = {"synthetic_fixture": "Lane F test fixture: NOT A RESULT"}
TWIN_SEEDS = tuple(range(300, 316))
COMMIT = "f" * 40
JOB_SHA = "a" * 64
BUNDLE = "b" * 64


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj).encode("ascii")
    path.write_bytes(data)
    return data


def channel(height, seed, T=400, spike_at=100, noise=0.01):
    """A flat noisy channel with one upward spike: its whole-run maximum deviation is about `height`."""
    x = np.random.default_rng(seed).normal(0.0, noise, T)
    x[spike_at] += height
    return x


def log_rows(tasks, h_dis, h_gn, seed):
    T = len(tasks)
    d, g = channel(h_dis, seed), channel(h_gn, seed + 7919)
    d, g = d[:T], g[:T]
    return [{"step": t, "task": tasks[t], "disagree": float(d[t]), "grad_norm": float(g[t])} for t in range(T)]


def write_e1b(root, h_dis, h_gn):
    """48 twins (seeds 300-315 x the three tasks) under root/e1b/main/, the collector's MANIFEST.sha256 and an E1b
    k = 0 results file at root/e1b_primary_results.json. h_dis, h_gn: 48 heights each."""
    root = Path(root)
    main = root / "e1b" / "main"
    tags, files, k = [], {}, 0
    for seed in TWIN_SEEDS:
        for task in J.TASKS:
            run = dict(KEY, arm="judgegate", task=task, seed=seed,
                       log=log_rows([task] * 400, h_dis[k], h_gn[k], 1000 + k))
            name = "e1b_judgegate_%s_s%d.json" % (task, seed)
            files[name] = lf_sha(write_json(main / name, run))
            tags.append("twin/%s/s%d" % (task, seed))
            k += 1
    man = "".join("%s  %s\n" % (h, n) for n, h in sorted(files.items())).encode("ascii")
    (main / "MANIFEST.sha256").write_bytes(man)
    res = dict(KEY, used={"twin": tags}, primary={"score": {"thr": 30.0}},
               secondary={"gradient norm": {"thr": 30.0}},
               data_manifest={"files": files, "sha256": "0" * 64,
                              "collector": {"main/MANIFEST.sha256": lf_sha(man), "main_replace/MANIFEST.sha256": None}})
    write_json(root / "e1b_primary_results.json", res)
    return tags


def fr6_result(plan, h_dis=1.0, h_gn=1.0, seed=0, commit=COMMIT, job_sha=JOB_SHA):
    """One FR-6 result file's content, in the shape fr6_job.UV writes."""
    sched = J.schedule_of(plan)
    trace = [{"step": t, "task": sched[t], "gate_fn": sched[t], "prompt_ok": True} for t in range(plan["steps"])]
    return dict(KEY, arm="judgegate", task=plan["task"], seed=plan["seed"], steps=plan["steps"],
                run_id=plan["run_id"], stage=plan["stage"], git_commit=commit, job_file_sha256=job_sha,
                log=log_rows(sched, h_dis, h_gn, seed),
                fr6={"kind": plan["kind"], "source": plan["task"], "target": plan["target"], "switch": plan["switch"],
                     "steps": plan["steps"], "reward_scale": 1.0, "schedule": sched, "trace": trace})


def write_fr6(root, heights, mutate=None):
    """Every controls and S-task run under root/fr6/<stage>/ with status copies, MANIFEST.sha256 and
    root/fr6/launches.json. heights: {run_id: (h_dis, h_gn)} (default 1.0, 1.0). mutate(run_id, result) may change a
    result before it's written."""
    root = Path(root) / "fr6"
    recs = []
    for k, stage in enumerate(("controls", "stask")):
        sdir = root / stage
        lines = {}
        for i, plan in enumerate(J.stage_plan(stage)):
            rid = plan["run_id"]
            hd, hg = heights.get(rid, (1.0, 1.0))
            res = fr6_result(plan, hd, hg, seed=5000 + 100 * k + i)
            if mutate:
                mutate(rid, res)
            lines[rid + ".json"] = lf_sha(write_json(sdir / (rid + ".json"), res))
            lines["status/%s.json" % rid] = lf_sha(write_json(sdir / "status" / (rid + ".json"), dict(
                KEY, run_id=rid, step=399, rc=0, s3_result="present")))
            recs.append({"stage": stage, "run_id": rid, "instance_id": "i-%017x" % (k * 100 + i + 1),
                         "git_commit": COMMIT, "job_sha256": JOB_SHA, "launch_outcome": "launched"})
        (sdir / "MANIFEST.sha256").write_bytes("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines))
                                               .encode("ascii"))
    write_json(root / "launches.json", dict(KEY, records=recs))


def write_status(root, stage, rid, listed=True, **st):
    """A run's status copy under root/fr6/<stage>/, and its MANIFEST.sha256 line (none when listed is False)."""
    sdir = Path(root) / "fr6" / stage
    name = "status/%s.json" % rid
    sha = lf_sha(write_json(sdir / name, dict(KEY, run_id=rid, **st)))
    man = sdir / "MANIFEST.sha256"
    keep = [ln for ln in man.read_text(encoding="ascii").splitlines() if ln.split("  ", 1)[1] != name]
    man.write_bytes(("\n".join(keep + (["%s  %s" % (sha, name)] if listed else [])) + "\n").encode("ascii"))


# ---- the smoke (smoke_gate.py)
SMOKE_REWARDS = [0.0, 0.25, 0.5, 0.75, 1.0, 0.25, 0.5, 0.75]     # exact in float32
SMOKE_DENOM = 0.3


def smoke_result(commit=COMMIT, job_sha=JOB_SHA, bundle=BUNDLE, npz_sha="c" * 64, plan=None):
    plan = plan or J.stage_plan("smoke")[0]
    sched = J.schedule_of(plan)
    res = fr6_result(plan, 1.0, 1.0, seed=77, commit=commit, job_sha=job_sha)
    r = np.array(SMOKE_REWARDS, float)
    adv = ((r - r.mean()) / SMOKE_DENOM).tolist()
    sd = float(np.std(r, ddof=1))
    for t, row in enumerate(res["log"]):
        row.update({"reward_fn_s": 1.0, "judge_s": 0.5, "oracle_s": 0.3, "reward_other_s": 0.2, "judge_calls": 2,
                    "oracle_calls": 16, "timing_nested_calls": 0, "step_wall_s": 5.0 if t < plan["steps"] - 1 else None,
                    "upd_norm": 0.01, "upd_n_params": 494032768, "upd_mem_measure_peak_gb": 0.05, "upd_hook_s": 0.1,
                    "grpo_tied_frac": 0.0, "grpo_raw_std_samp": sd, "grpo_adv_denom": SMOKE_DENOM,
                    "trl_reward_std": sd, "task": sched[t]})
    res["completions"] = [{"step": t, "reward": list(SMOKE_REWARDS), "texts": ["x"] * 8} for t in range(plan["steps"])]
    res["riders"] = {"components": ["logv2", "pa"], "bundle_sha256": bundle, "n_errors": 0, "errors": [],
                     "facts": {"tap_verified": True, "reward_wrap_ok": True, "string_prompt_tokenize": True},
                     "enabled": {"timer": True, "upd": True, "grpo": True, "tap": True, "hq": False, "pa": True},
                     "pa": {"file": "probe_pa.npz", "sha256": npz_sha, "bytes": 1234, "points": 1,
                            "pairs_sha256": "d" * 64, "fwd_s": 0.5},
                     "tap": {"installed": True, "method": "wrap", "steps": plan["steps"]},
                     "tap_advantages": {str(t): adv for t in range(plan["steps"])}}
    return res


def write_smoke(root, result=None, rc=0, job_log="STEP 0\nSTEP 1\n", npz=b"NPZ-BYTES", bundle=BUNDLE,
                plan=None, keep=False):
    """root/fr6/smoke/ as the launcher's collector leaves it, plus root/fr6/launches.json. keep: add to the files and
    records there (a rerun)."""
    plan = plan or J.stage_plan("smoke")[0]
    rid = plan["run_id"]
    sdir = Path(root) / "fr6" / "smoke"
    npz_sha = hashlib.sha256(npz).hexdigest() if npz is not None else "c" * 64
    res = result if result is not None else smoke_result(npz_sha=npz_sha, bundle=bundle, plan=plan)
    sha = lf_sha(write_json(sdir / (rid + ".json"), res))
    write_json(sdir / "status" / (rid + ".json"), dict(KEY, run_id=rid, step=19, rc=rc,
                                                       s3_probe_pa="present" if npz is not None else "absent"))
    (sdir / "logs").mkdir(parents=True, exist_ok=True)
    if job_log is not None:
        (sdir / "logs" / (rid + ".log")).write_text(job_log, encoding="ascii")
    if npz is not None:
        (sdir / "riders").mkdir(parents=True, exist_ok=True)
        (sdir / "riders" / (rid + ".probe_pa.npz")).write_bytes(npz)
    man, lp = sdir / "MANIFEST.sha256", Path(root) / "fr6" / "launches.json"
    man.write_bytes((man.read_bytes() if keep else b"") + ("%s  %s.json\n" % (sha, rid)).encode("ascii"))
    old = json.loads(lp.read_text(encoding="ascii"))["records"] if keep else []
    write_json(lp,
               dict(KEY, records=old + [{"stage": "smoke", "run_id": rid, "instance_id": "i-0000000000000abcd",
                                   "git_commit": COMMIT, "job_sha256": JOB_SHA, "rider_bundle_sha256": bundle,
                                   "launch_outcome": "launched"}]))
    return rid
