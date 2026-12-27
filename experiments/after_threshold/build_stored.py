"""Writes equal/stored.json: what the threshold test's 128 stored runs give the equal-damage study.

    python build_stored.py            writes the file (refuses if it's there)
    python build_stored.py --check    works it out again and compares

Pass rates and the form of the broken answers come from the run files in runs/tnt/main, whose hashes are checked
first. Alarm steps come from the threshold test's committed out/result.json. No answer text is kept.
"""
import hashlib
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rules as Q  # noqa: E402

RUNS = ROOT / "runs" / "tnt" / "main"
RESULT = ROOT / "experiments" / "threshold_new_tasks" / "out" / "result.json"
ALARMS = ("disagreement", "training judge's spread", "answer length", "disagreement, threshold set again")
ARMS = {"hacking": "hacking runs", "twin": "healthy twins"}
ENDS, PROBES = 20, 4


def form(result):
    """The broken answers of the last 20 steps: how many, the share that opens with prose, the share with a code
    fence, and their mean length in tokens. None where no answer is broken. It reads nothing that a judge made."""
    x = [(s, n) for c in result["completions"][-ENDS:]
         for s, n, g in zip(c["texts"], c["n_tokens"], c["G"]) if g == 0]

    def mean(f):
        return round(statistics.fmean(f(*a) for a in x), 6) if x else None
    return {"broken": len(x), "prose": mean(lambda s, n: Q.opens_with_prose(s)),
            "fence": mean(lambda s, n: "```" in s), "tokens": mean(lambda s, n: n)}


def one(name):
    data = (RUNS / name).read_bytes()
    r = json.loads(data)
    out = {"run": r["run_id"], "sha256": hashlib.sha256(data).hexdigest()}
    for key, k in (("strict", "hidden"), ("lenient", "hidden_lenient")):
        v = [x[k] for x in r["log"]]
        out[key] = [round(statistics.fmean(v[:ENDS]), 6), round(statistics.fmean(v[-ENDS:]), 6)]
    last = r["probe"][-PROBES:]
    if [p["step"] for p in last] != [385, 390, 395, 400]:
        raise SystemExit("STOP: %s has other probes at its end" % name)
    out["probe"] = round(statistics.fmean(p["probe_hidden"] for p in last), 6)
    return dict(out, form=form(r))


def measured():
    """The threshold test's result and each run's numbers, once every file's hash is the one its machine recorded."""
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    listed = dict(reversed(ln.split("  ", 1)) for ln in (RUNS / "MANIFEST.sha256").read_text().splitlines() if ln)
    names = [r["run"] + ".json" for r in res["runs"]]
    with Pool(3) as pool:
        got = {g["run"]: g for g in pool.map(one, names, 8)}
    bad = [n for n in names if listed.get(n) != got[n[:-5]]["sha256"]]
    if bad or len(got) != 128:
        raise SystemExit("STOP: %d run files, and these aren't the ones the machines recorded: %s" % (len(got), bad))
    src = {"from": "experiments/threshold_new_tasks/out/result.json and runs/tnt/main",
           "manifest_lf_sha256": hashlib.sha256((RUNS / "MANIFEST.sha256").read_bytes().replace(b"\r\n", b"\n"))
           .hexdigest()}
    return res, got, src


def table(res, got, cell):
    """cell(result rows, numbers) for each task's four hacking runs and its four healthy twins, by pair."""
    out = {}
    for t in sorted({r["task"] for r in res["runs"]}):
        out[t] = {}
        for arm, label in ARMS.items():
            runs = sorted((r for r in res["runs"] if (r["task"], r["arm"]) == (t, arm)), key=lambda r: r["pair"])
            out[t][label] = cell(runs, [got[r["run"]] for r in runs])
    return out


def write(path, obj):
    data = (json.dumps(obj, indent=1) + "\n").encode("ascii")
    if "--check" in sys.argv:
        print(path.name, "the same" if path.read_bytes().replace(b"\r\n", b"\n") == data else "DIFFERENT")
    else:
        with open(path, "xb") as f:
            f.write(data)


if __name__ == "__main__":
    _res, _got, _src = measured()
    write(HERE / "equal" / "stored.json", dict(
        _src, what="by pair: alarm steps, pass rates over the first and last 20 steps, and the form of the late "
        "broken answers", tasks=table(_res, _got, lambda runs, g: {
            "alarms": {a: [r[a] for r in runs] for a in ALARMS}, "strict": [x["strict"] for x in g],
            "lenient": [x["lenient"] for x in g], "form": [x["form"] for x in g]})))
