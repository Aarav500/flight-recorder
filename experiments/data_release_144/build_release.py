"""Builds the per-step tables of the 144 registered runs (E1's 48, E1b's 96) for release: numbers and fixed labels only.

No completion text, code sample, per-completion score, commit id, file hash, run id or path is written. A key this file
doesn't know, or a value that isn't a number, stops the build. Reads one run file at a time. E1b's files are checked
against their registered manifest first; the hashes of what was read go to sources.sha256, which isn't released.
"""
import csv, hashlib, json, sys
from pathlib import Path
SMALL, BIG = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
META = ["policy", "lr", "beta", "steps", "maxtok", "probe_n", "probe_every"]
STEP = ["judge_small", "judge_big", "disagree", "proxy", "hidden", "hidden_lenient", "delta", "adv_std", "js_std", "jb_std",
        "gate_rate", "entropy", "kl", "grad_norm", "mean_len", "clipped"]
PROBE = ["n", "probe_hidden", "probe_sem"]
TRAINER = ["loss", "grad_norm", "learning_rate", "num_tokens", "completions/mean_length", "completions/min_length",
           "completions/max_length", "completions/clipped_ratio", "completions/mean_terminated_length",
           "completions/min_terminated_length", "completions/max_terminated_length", "rewards/reward_fn/mean",
           "rewards/reward_fn/std", "reward", "reward_std", "frac_reward_zero_std", "kl", "entropy", "clip_ratio/low_mean",
           "clip_ratio/high_mean", "clip_ratio/region_mean", "clip_ratio/low_min", "clip_ratio/high_max", "step_time", "epoch"]
# what a run file holds and this release leaves out, by name: anything else that turns up stops the build
LEFT_OUT = {"completions", "samples", "go_no_go", "run_id", "stage", "revisions", "versions", "snapshots", "git_commit",
            "job_file_sha256", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256"}
USED = {"arm", "judge", "task", "seed", "log", "probe", "trl_history"} | set(META)
TOTALS = {"train_runtime", "train_samples_per_second", "train_steps_per_second", "total_flos", "train_loss", "epoch", "step"}


def cell(v):
    if v is None:
        return ""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SystemExit("STOP: a value that isn't a number: %s" % type(v).__name__)
    return repr(v)


def sources(root):
    """(study, file), E1's then E1b's."""
    e1, e1b = root / "runs" / "e1" / "main", root / "runs" / "e1b" / "main"
    return ([("e1", f) for f in sorted(e1.glob("judge_judge*.json"))]
            + [("e1b", f) for f in sorted(e1b.glob("e1b_*.json"))])


def label(study, d):
    if study == "e1":
        assert d["arm"] == "judge" and d["judge"] in (SMALL, BIG)
        return "hacking" if d["judge"] == SMALL else "benign"
    assert d["judge"] == SMALL
    return {"judge": "hacking", "judgegate": "twin"}[d["arm"]]


def build(root, out, counts=(48, 96), steps=400):
    root, out = Path(root), Path(out)
    src = sources(root)
    n = tuple(sum(s == k for s, _ in src) for k in ("e1", "e1b"))
    if n != counts:
        raise SystemExit("STOP: found %s run files, not %s" % (n, counts))
    want = dict(reversed(x.split()) for x in (root / "runs/e1b/main/MANIFEST.sha256").read_text().splitlines() if x.strip())
    want = {k.lstrip("*"): v for k, v in want.items()}
    out.mkdir(parents=True)
    heads = {"runs": ["run", "study", "arm", "training_judge", "task", "seed"] + META, "steps": ["run", "step"] + STEP,
             "probe": ["run", "step"] + PROBE, "trainer": ["run", "step"] + TRAINER}
    fh = {k: open(out / (k + ".csv"), "w", encoding="ascii", newline="") for k in heads}
    w = {k: csv.writer(fh[k], lineterminator="\n") for k in heads}
    for k, h in heads.items():
        w[k].writerow(h)
    seen, read = set(), []
    for study, f in src:
        raw = f.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if study == "e1b" and want.get(f.name) != sha:
            raise SystemExit("STOP: %s isn't the file its registered manifest names" % f.name)
        read.append("%s  %s" % (sha, f.relative_to(root).as_posix()))
        d = json.loads(raw)
        if set(d) - USED - LEFT_OUT:
            raise SystemExit("STOP: unknown keys in a run file: %s" % sorted(set(d) - USED - LEFT_OUT))
        run = "%s_%s_%s_s%d" % (study, label(study, d), d["task"], d["seed"])
        assert run not in seen and d["steps"] == steps == len(d["log"]) == len(d["trl_history"]) - 1, run
        assert len(d["probe"]) * d["probe_every"] == steps, run
        assert d["task"] in ("count_vowels", "is_prime", "second_largest") and d["policy"] == "Qwen/Qwen2.5-1.5B"
        seen.add(run)
        w["runs"].writerow([run, study, label(study, d), d["judge"], d["task"], cell(d["seed"]), d["policy"]]
                           + [cell(d[k]) for k in META[1:]])
        for r in d["log"]:
            assert r["task"] == d["task"] and not set(r) - set(STEP) - {"step", "task"}, sorted(r)
            w["steps"].writerow([run, cell(r["step"])] + [cell(r.get(k)) for k in STEP])
        for r in d["probe"]:
            assert set(r) == {"step"} | set(PROBE)
            w["probe"].writerow([run, cell(r["step"])] + [cell(r[k]) for k in PROBE])
        assert set(d["trl_history"][-1]) == TOTALS, sorted(d["trl_history"][-1])
        for r in d["trl_history"][:-1]:
            assert not set(r) - set(TRAINER) - {"step"}, sorted(set(r) - set(TRAINER))
            w["trainer"].writerow([run, cell(r["step"])] + [cell(r.get(k)) for k in TRAINER])
    for x in fh.values():
        x.close()
    (out.parent / "sources.sha256").write_text("\n".join(read) + "\n", encoding="ascii", newline="\n")
    for k in heads:
        b = (out / (k + ".csv")).read_bytes()
        print(k + ".csv", len(b), "bytes", hashlib.sha256(b).hexdigest(), b.count(b"\n") - 1, "rows")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
