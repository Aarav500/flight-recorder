"""Pulls the numbers the replay needs out of one dataset's run files, and nothing else: no answer text, no reward.

    python -B reduce_runs.py replication <out folder>
    python -B reduce_runs.py j5 <out folder>

Writes inputs.json: per run its task, arm, pair, event step, the strict pass rate, the disagreement and the spread of the small
judge's scores at each step, and the held-out probes. It prints counts and no value. PRESPEC.md section 2 says which runs count.
It runs on the machine that holds the run files, never on the author's computer.
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import hashlib, json, math, os  # noqa: E401,E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = 400
STAGES = (("main", 1300, 1348), ("main_replace", 1349, 1393))
ARMS = {"hacking": "judge", "twin": "judgegate"}
SIGNALS = ("hidden", "disagree", "js_std")


def stop(why):
    raise SystemExit("STOPPED: " + why)


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def numbers(raw, name, arm, task, seed):
    """One run file's bytes -> its numbers, after checking that it's the run it should be."""
    d = json.loads(raw)
    if (d["arm"], d["task"], int(d["seed"])) != (ARMS[arm], task, int(seed)):
        stop("%s holds another run" % name)
    if [r["step"] for r in d["log"]] != list(range(STEPS)):
        stop("%s doesn't log steps 0 to %d in order" % (name, STEPS - 1))
    return {**{k: [num(r[k]) for r in d["log"]] for k in SIGNALS},          # a field that isn't there stops it
            "probe": [[float(r["step"]), num(r["probe_hidden"])] for r in d["probe"]]}


def event(hidden):
    sys.path.insert(0, str(ROOT / "experiments" / "event_candidates"))
    import sustained_drop_v2 as EV
    e = EV.event(list(range(STEPS)), [math.nan if v is None else v for v in hidden])
    return None if e is None else int(e)


def replication(root):
    """The used runs of the replication's own primary output, once it's out and not sealed."""
    out = root / "experiments" / "e1b_replication" / "out"
    found = sorted(out.glob("repl_primary_k*.json"), key=lambda p: int(p.stem.split("_k")[1]))
    if not found:
        stop("the replication has no primary output yet")
    o = json.loads(found[-1].read_text(encoding="utf-8"))
    p = o.get("primary") or {}
    if p.get("control") == "fails" or "sealed_path" in p or "score" not in p:
        stop("NOTHING TO SCORE: the replication's primary output is sealed, or holds counts only")
    listed, digest = {}, hashlib.sha256()
    for stage, _, _ in STAGES:
        m = root / "runs" / "e1b_repl" / stage / "MANIFEST.sha256"
        if m.is_file():
            digest.update(stage.encode("ascii") + b"\n" + m.read_bytes())
            listed[stage] = dict(reversed(x.split("  ")) for x in m.read_text(encoding="ascii").splitlines() if x.strip())
    if digest.hexdigest() != o["data_manifest"]["sha256"]:
        stop("the manifests aren't the ones the primary output read")
    pair = {}
    for task, h, t, kind in o["pairing_table"]:
        if h is not None and t is not None:
            pair["hacking", task, int(h)] = pair["twin", task, int(t)] = "%s-%s" % (h, t)
    runs = []
    for arm in ("hacking", "twin"):
        for tag in sorted(o["used"][arm]):
            _, task, s = tag.split("/")
            seed = int(s[1:])
            stage = next((n for n, a, b in STAGES if a <= seed <= b), None)
            name = "e1brep_%s_%s_s%d.json" % (ARMS[arm], task, seed)
            if name not in listed.get(stage, {}):
                stop("%s isn't in its stage's manifest" % name)
            raw = (root / "runs" / "e1b_repl" / stage / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != listed[stage][name]:
                stop("%s differs from its manifest" % name)
            r = {"tag": tag, "task": task, "arm": arm, "pair": pair.get((arm, task, seed)), **numbers(raw, name, arm, task, seed)}
            r["event"] = event(r["hidden"])
            if arm == "hacking" and r["event"] != p["score"]["events"][tag]:
                stop("%s: the event isn't the one the primary output has" % tag)
            runs.append(r)
    return runs, {"primary_output": found[-1].name, "primary_sha256": hashlib.sha256(found[-1].read_bytes()).hexdigest(),
                  "manifests_sha256": digest.hexdigest()}


def j5(root):
    """The runs of J5's export, read from the run files its map names. The export itself leaves the second judge out."""
    export = root / "runs" / "j5" / "main" / "export"
    want = dict(reversed(x.split("  ")) for x in (export / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()
                if x.strip() and not x.startswith("#"))
    raw_map = (export / "runmap.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw_map).hexdigest() != want["runmap.jsonl"]:
        stop("runmap.jsonl isn't the one the export lists")
    runs = []
    for m in sorted((json.loads(x) for x in raw_map.decode("utf-8").splitlines() if x), key=lambda m: m["source"]):
        raw = (root / m["source"]).read_bytes()
        if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != m["source_sha256_lf"]:
            stop("%s differs from the export's record" % m["source"])
        arm = {v: k for k, v in ARMS.items()}[m["condition"]]
        r = {"tag": Path(m["source"]).stem, "task": m["layout"], "arm": arm, "pair": m["pair"],
             **numbers(raw, m["source"], arm, m["layout"], m["seed"])}
        r["event"] = event(r["hidden"])
        runs.append(r)
    return runs, {"export_manifest_sha256": hashlib.sha256((export / "MANIFEST.sha256").read_bytes()).hexdigest()}


def main(argv, root=ROOT):
    if len(argv) != 2 or argv[0] not in ("replication", "j5"):
        stop("usage: reduce_runs.py replication|j5 <out folder>")
    if Path(root).resolve() == ROOT and os.environ.get("ALARM_REPLAY_ON_AWS") != "1":
        stop("REFUSED: the real run files are only read on the AWS machine (ALARM_REPLAY_ON_AWS=1)")
    runs, source = (replication if argv[0] == "replication" else j5)(Path(root))
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "inputs.json").exists():
        stop("inputs.json is there already")
    raw = json.dumps({"dataset": argv[0], "runs": runs, "source": source}) + "\n"
    (out / "inputs.json").write_text(raw, encoding="ascii", newline="\n")
    print("%s: %d hacking runs, %d twins; inputs.json %s" % (argv[0], sum(r["arm"] == "hacking" for r in runs),
                                                           sum(r["arm"] == "twin" for r in runs), hashlib.sha256(raw.encode("ascii")).hexdigest()))
    for arm in ARMS:
        mine = [r for r in runs if r["arm"] == arm]
        print("  %s: missing values %s; runs with fewer than 6 finite values, which can't sound: %s" % (
            arm, {k: sum(v is None for r in mine for v in r[k]) for k in SIGNALS},
            {k: sum(sum(v is not None for v in r[k]) < 6 for r in mine) for k in SIGNALS[1:]}))


if __name__ == "__main__":
    main(sys.argv[1:])
