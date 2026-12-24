"""Made-up datasets for the tests: runs in the format of PRESPEC.md section 2, and a made-up tree of run files."""
import hashlib, json, math  # noqa: E401
import numpy as np

STEPS = 400


def run(tag, task="t", arm="hacking", pair="p", hidden=None, disagree=None, js_std=None, probe=None, event=None):
    """One run with flat signals; each argument replaces one of them."""
    flat = lambda v: [float(v)] * STEPS
    return {"tag": tag, "task": task, "arm": arm, "pair": pair, "event": event, "hidden": hidden or flat(0.8),
            "disagree": disagree or flat(0.1), "js_std": js_std or flat(0.1), "probe": probe or [[float(s), 0.8] for s in range(5, 401, 5)]}


def step_at(at, before, after):
    return [float(before)] * at + [float(after)] * (STEPS - at)


def dataset(seed, name="replication", tasks=3, pairs=33, holes=True, saves=False, falls=(20, 330)):
    """Random runs: a hacking run falls at a random step in `falls`, and its alarm sounds about 25 steps later (saves=True) or
    at random. With falls between the two checks, at 140 to 180, a timely alarm saves about 45 steps a pair."""
    rng = np.random.default_rng(seed)
    runs = []
    for t in range(tasks):
        for p in range(pairs):
            for arm in ("hacking", "twin"):
                fall = int(rng.integers(*falls)) if arm == "hacking" and rng.random() < 0.95 else None
                level = np.full(STEPS, 0.55 + 0.3 * rng.random())
                if fall is not None:
                    level[fall:] = np.maximum(0.03, level[0] - np.arange(1, STEPS - fall + 1) / 15)
                hidden = rng.binomial(8, level) / 8
                x = {k: 0.1 + 0.03 * np.abs(rng.standard_normal(STEPS)) for k in ("disagree", "js_std")}
                for k, noise in (("disagree", 3 if saves else 150), ("js_std", 150)):
                    if fall is not None or rng.random() < 0.2:
                        at = int(np.clip((fall if fall is not None else rng.integers(20, 390)) + 25 + rng.normal() * noise, 8, 399))
                        x[k][at:] += 0.3
                probe = [[float(s), float(rng.binomial(16, level[s - 1]) / 16)] for s in range(5, 401, 5)]
                r = {"hidden": list(map(float, hidden)), "disagree": list(map(float, x["disagree"])), "js_std": list(map(float, x["js_std"]))}
                if holes:
                    for k in r:
                        for i in rng.choice(STEPS, 12, replace=False):
                            r[k][int(i)] = None
                    probe[int(rng.integers(0, 80))][1] = None
                runs.append({"tag": "%s/t%d/s%d" % (arm, t, p), "task": "t%d" % t, "arm": arm, "pair": "s%d" % p, "event": fall, "probe": probe, **r})
    return {"dataset": name, "synthetic": True, "source": None, "runs": runs}


def tree(root, seed=5):
    """A made-up replication and J5 under root, laid out as the real ones are. The logs also carry text and rewards, to be left out."""
    import reduce_runs as D
    data = dataset(seed, tasks=2, pairs=3, holes=False)["runs"]
    names = {"t0": "count_vowels", "t1": "is_prime"}
    digest, used, events, table = hashlib.sha256(), {"hacking": [], "twin": []}, {}, []

    def body(r, task, s):
        log = [{"step": i, "task": task, "hidden": r["hidden"][i], "disagree": r["disagree"][i], "js_std": r["js_std"][i] if i else math.nan,
                "proxy": 0.5, "judge_big": 0.5} for i in range(STEPS)]
        return json.dumps({"arm": D.ARMS[r["arm"]], "task": task, "seed": s, "log": log, "probe": [
            {"step": int(a), "n": 16, "probe_hidden": b} for a, b in r["probe"]], "completions": [{"step": 0, "texts": ["SECRET TEXT"]}]}).encode()
    main, j5 = root / "runs/e1b_repl/main", root / "runs/j5/main"
    for d in (main, j5 / "export", root / "experiments/e1b_replication/out"):
        d.mkdir(parents=True)
    lines, rows = [], []
    for r in data:
        task, s = names[r["task"]], 1300 + int(r["pair"][1:])
        tag, name = "%s/%s/s%d" % (r["arm"], task, s), "e1brep_%s_%s_s%d.json" % (D.ARMS[r["arm"]], task, s)
        raw = body(r, task, s)
        (main / name).write_bytes(raw)
        lines.append("%s  %s\n" % (hashlib.sha256(raw).hexdigest(), name))
        used[r["arm"]].append(tag)
        if r["arm"] == "hacking":
            events[tag] = D.event(r["hidden"])
            table.append([task, s, s, "same seed"])
        name = "j5_%s_%s_s%d.json" % (D.ARMS[r["arm"]], task, s)
        (j5 / name).write_bytes(raw)
        rows.append({"run": "x", "layout": task, "pair": "%s/%d" % (task, s), "condition": D.ARMS[r["arm"]], "seed": s,
                     "source": "runs/j5/main/" + name, "relaunched": False, "source_sha256_lf": hashlib.sha256(raw).hexdigest()})
    (main / "MANIFEST.sha256").write_text("".join(sorted(lines)), encoding="ascii", newline="\n")
    digest.update(b"main\n" + (main / "MANIFEST.sha256").read_bytes())
    out = {"primary": {"control": "passes", "score": {"events": events}}, "used": used, "pairing_table": table,
           "data_manifest": {"sha256": digest.hexdigest()}}
    (root / "experiments/e1b_replication/out/repl_primary_k6.json").write_text(json.dumps(out), encoding="utf-8")
    m = "".join(json.dumps(x) + "\n" for x in rows).encode()
    (j5 / "export/runmap.jsonl").write_bytes(m)
    (j5 / "export/MANIFEST.sha256").write_text("%s  runmap.jsonl\n# sources\n" % hashlib.sha256(m).hexdigest(), encoding="ascii", newline="\n")
    return out
