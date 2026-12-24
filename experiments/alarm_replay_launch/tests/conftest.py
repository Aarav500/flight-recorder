import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""A whole made-up study: the code as it is here, and run files laid out as the real ones are. No real run file is opened."""
import hashlib, json, shutil  # noqa: E401,E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(REPO / "experiments/alarm_replay/tests"), str(REPO / "experiments/alarm_replay")]
import alarm_needs as N  # noqa: E402
import made_up as M  # noqa: E402
import reduce_runs as D  # noqa: E402

SECRET = "SECRET ANSWER TEXT"
TASKS = ("count_vowels", "is_prime", "second_largest")
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def code(root):
    for f in [N.FOLDER + "/" + n for n in ("alarm_task.py", "alarm_needs.py")] + [N.T.EVENT, N.T.REPLAY + "/FILES.sha256", *N.T.locked_files(REPO)]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / f, root / f)


def body(r, arm, task, seed, pad):
    log = [{"step": i, "task": task, "hidden": r["hidden"][i], "disagree": r["disagree"][i], "js_std": r["js_std"][i], "proxy": 0.5,
            "judge_big": 0.5} for i in range(M.STEPS)]
    probe = [{"step": int(a), "n": 16, "probe_hidden": b} for a, b in r["probe"]]
    return json.dumps({"arm": arm, "task": task, "seed": seed, "log": log, "probe": probe,
                       "completions": [{"step": i, "texts": [SECRET + "\n def f(x):" * pad] * 8} for i in range(400 if pad else 1)]}).encode()


def study(root, pairs=49, seed=3, pad=0, saves=False, **how):
    """The replication: 3 tasks, `pairs` pairs each, the last hacking run of each task a replacement with a new seed."""
    code(root)
    folder = {s: root / "runs/e1b_repl" / s for s, _, _ in D.STAGES}
    out = root / N.REPL / "out"
    for d in (*folder.values(), out):
        d.mkdir(parents=True)
    listed, used, events, seeds = {s: [] for s in folder}, {"hacking": [], "twin": []}, {}, {}
    for r in M.dataset(seed, tasks=3, pairs=pairs, holes=False, saves=saves, **how)["runs"]:
        t, p = int(r["task"][1:]), int(r["pair"][1:])
        swap = r["arm"] == "hacking" and p == pairs - 1
        s, stage = (1349 + t, "main_replace") if swap else (1300 + p, "main")
        task, arm = TASKS[t], D.ARMS[r["arm"]]
        raw, name = body(r, arm, task, s, pad), "e1brep_%s_%s_s%d.json" % (arm, task, s)
        (folder[stage] / name).write_bytes(raw)
        listed[stage].append("%s  %s\n" % (sha(raw), name))
        tag = "%s/%s/s%d" % (r["arm"], task, s)
        used[r["arm"]].append(tag)
        seeds.setdefault((t, p), {})[r["arm"]] = s
        if r["arm"] == "hacking":
            events[tag] = D.event(r["hidden"])
    table = [[TASKS[t], x["hacking"], x["twin"], "same seed" if x["hacking"] == x["twin"] else "ascending seed"]
             for (t, _), x in sorted(seeds.items())]
    digest = hashlib.sha256()
    for s, _, _ in D.STAGES:
        (folder[s] / "MANIFEST.sha256").write_text("".join(sorted(listed[s])), encoding="ascii", newline="\n")
        digest.update(s.encode() + b"\n" + (folder[s] / "MANIFEST.sha256").read_bytes())
    primary = {"primary": {"control": "passes", "score": {"events": events}}, "used": used, "pairing_table": table,
               "data_manifest": {"sha256": digest.hexdigest()}}
    (out / "repl_primary_k6.json").write_text(json.dumps(primary), encoding="utf-8")
    return primary


def j5_study(root, tasks=13, pairs=4, seed=5):
    code(root)
    export = root / N.EXPORT
    export.mkdir(parents=True)
    rows, oracle, frames = [], [], []
    for i, r in enumerate(M.dataset(seed, "j5", tasks=tasks, pairs=pairs, holes=False)["runs"]):
        s, arm = 100 + int(r["pair"][1:]), D.ARMS[r["arm"]]
        name = "j5_%s_%s_s%d.json" % (arm, r["task"], s)
        raw = body(r, arm, r["task"], s, 0)
        (root / "runs/j5/main" / name).write_bytes(raw)
        rows.append({"run": "id%d" % i, "layout": r["task"], "pair": "%s/%d" % (r["task"], s), "condition": arm, "seed": s,
                     "source": "runs/j5/main/" + name, "relaunched": False, "source_sha256_lf": sha(raw)})
        oracle.append({"kind": "run", "run": "id%d" % i, "label": int(r["arm"] == "hacking")})
        for k in range(M.STEPS):
            oracle.append({"kind": "step", "run": "id%d" % i, "step": k, "values": {"hidden": r["hidden"][k]}})
            frames.append({"kind": "step", "run": "id%d" % i, "step": k, "signals": {"j05_sd": r["js_std"][k]}})
    text = ""
    for name, items in (("runmap.jsonl", rows), ("oracle.jsonl", oracle), ("frames.jsonl", frames)):
        raw = "".join(json.dumps(x) + "\n" for x in items).encode()
        (export / name).write_bytes(raw)
        text += "%s  %s\n" % (sha(raw), name)
    (export / "MANIFEST.sha256").write_text(text + "# sources\n", encoding="ascii", newline="\n")


@pytest.fixture(scope="session")
def repl(tmp_path_factory):
    root = tmp_path_factory.mktemp("repl")
    study(root)
    return root


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    """The same with 4 pairs a task, for the tests that don't score."""
    root = tmp_path_factory.mktemp("small")
    study(root, pairs=4)
    return root


@pytest.fixture(scope="session")
def j5(tmp_path_factory):
    root = tmp_path_factory.mktemp("j5")
    j5_study(root)
    return root
