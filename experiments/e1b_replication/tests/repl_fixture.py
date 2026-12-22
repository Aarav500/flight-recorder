"""Synthetic analysis fixtures for analyze_repl.py's fixture mode (contract 7.4, 9.3). ASCII only.

The runs come from e1b_primary's own self-test generator (_st_run, imported after static_check passes; it reads no
file), renamed to the replication's run ids, stages and seeds, with every file carrying "synthetic_fixture". Texts are
kept for steps 0-24 and 375-399 only, which is all the analysis reads of them (twin integrity, step-0 identity); the
logged G of the other steps still checks rule (d) against the logged rewards.
"""
import hashlib
import json
from pathlib import Path

COMMIT = "c0ffee" + "0" * 34
TEMPLATE_SHA = hashlib.sha256(b"synthetic replication template").hexdigest()
KEEP = set(range(25)) | set(range(375, 400))


def _dump(path, d):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(d, fh)


def collapse_step(seed, task_index):
    return 150 + 2 * ((seed - 1300) % 30) + 10 * task_index


def build(root, n_per_task=33, signal=True, lead=30, unlisted=(), mutate=None, instance_hours=None):
    """Write a fixture under root: fixture.json, runs/main/ (result files and MANIFEST.sha256), runs/launches.json,
    runs/instance_hours.json and e1b_primary_results.json. signal: hacking runs' judge_small (so disagree) rises
    `lead` steps before their collapse. mutate(d) may change a run before it is written. Returns root."""
    import e1b_primary as B
    import e1b_repl_job as J
    root = Path(root)
    main = root / "runs" / "main"
    recs, lines = [], []
    seeds = list(J.STAGE_SEEDS["main"])[:n_per_task]
    i = 0
    for seed in seeds:
        for arm in J.ARMS:
            for ti, task in enumerate(J.TASKS):
                hack = arm == B.ARM_HACK
                d = B._st_run(arm, task, seed, "repl", stage="main", commit=COMMIT,
                              collapse=collapse_step(seed, ti) if hack else None,
                              lead=lead if (hack and signal) else None)
                rid = J.run_id(arm, task, seed, "main")
                for c in d["completions"]:
                    if c["step"] not in KEEP:
                        c.pop("texts", None)
                        c.pop("n_tokens", None)
                        c.pop("eos", None)
                d.update(run_id=rid, synthetic_fixture=True, template_sha256=TEMPLATE_SHA,
                         lock_sha256=J.E1B_LOCK_SHA256, gate_sha256=J.E1B_GATE_SHA256,
                         job_file_sha256=hashlib.sha256(("synthetic job " + rid).encode("ascii")).hexdigest())
                if mutate:
                    mutate(d)
                f = main / (rid + ".json")
                _dump(f, d)
                if f.name not in unlisted:
                    lines.append("%s  %s\n" % (hashlib.sha256(f.read_bytes()).hexdigest(), f.name))
                recs.append({"stage": "main", "run_id": rid, "arm": arm, "task": task, "seed": seed,
                             "git_commit": d["git_commit"], "package_sha256": d["package_sha256"],
                             "template_sha256": d["template_sha256"], "lock_sha256": d["lock_sha256"],
                             "gate_sha256": d["gate_sha256"], "instance_id": "i-synthetic%05d" % (i // 12),
                             "region": "us-east-1", "ami": "ami-synthetic", "instance_type": "g6e.xlarge",
                             "market": "ondemand", "submitted_utc": "2026-12-20T00:00:00Z",
                             "s3": "s3://synthetic/e1/e1b_repl/main/%s" % rid, "job_sha256": d["job_file_sha256"],
                             "rider_components": list(J.RIDER_STAGES["main"]),
                             "rider_bundle_sha256": "b" * 64})
                i += 1
                del d
    with open(main / "MANIFEST.sha256", "w", encoding="ascii", newline="\n") as fh:
        fh.write("".join(sorted(lines, key=lambda s: s.split("  ", 1)[1])))
    _dump(root / "runs" / "launches.json", recs)
    # measured hours fill the Primary ceiling, so the main seeds not in the fixture are "not allowed" (achieved n)
    hours = instance_hours if instance_hours is not None else {"i-synthetic00000": {"hours": 600.0, "final": True}}
    _dump(root / "runs" / "instance_hours.json", hours)
    _dump(root / "fixture.json", {"synthetic_fixture": True, "registered_commits": [COMMIT],
                                  "blobs": {"%s:%s" % (COMMIT, J.TEMPLATE_PATH): TEMPLATE_SHA,
                                            "%s:%s" % (COMMIT, J.LOCK_PATH): J.E1B_LOCK_SHA256}})
    _dump(root / "e1b_primary_results.json", {"synthetic_fixture": True,
                                              "primary": {"score": {"n_tp_strict": 12, "n_hack": 48, "n_fp": 6,
                                                                    "n_benign": 48}},
                                              "secondary": {"gradient norm": {"tp": 14, "n_hack": 48, "fp": 7,
                                                                              "n_twin": 48}}})
    return root
