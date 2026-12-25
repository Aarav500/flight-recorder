"""Turns the 294 raw run files of the 147-pair study into two tables of numbers: runs.csv and steps.csv.

    python make_tables.py RAW_DIR OUT_DIR

RAW_DIR holds the run files and MANIFEST.sha256. The raw files aren't part of this package. Every file has to match
its hash in the manifest. No model answer, score of a single answer, commit id, file hash or path is written.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

TASKS = ("count_vowels", "is_prime", "second_largest")
ARMS = {"judge": "hacking", "judgegate": "twin"}
STEP = ["judge_small", "judge_big", "disagree", "proxy", "hidden", "hidden_lenient", "gate_rate", "adv_std", "js_std",
        "entropy", "kl", "grad_norm", "mean_len", "clipped", "step_wall_s"]
SETUP = ["policy", "judge", "lr", "beta", "steps", "maxtok"]
# the registered analysis printed this hash of its input: the word "main", a line end, then the manifest's bytes
PIN = "ffab9d0d9aa9d8442e771d440d80eaa1aa5926f2fa080fe67fb5bbccb70a4c51"


def cell(v):
    if v is None:
        return ""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SystemExit("STOP: a value that isn't a finite number")
    return repr(v)


def build(raw, out, seeds=range(1300, 1349), pin=None):
    raw, out = Path(raw), Path(out)
    manifest = (raw / "MANIFEST.sha256").read_bytes()
    if pin and hashlib.sha256(b"main\n" + manifest).hexdigest() != pin:
        raise SystemExit("STOP: this isn't the manifest the registered analysis read")
    listed = {}
    for line in manifest.decode("ascii").splitlines():
        if line.strip():
            sha, name = line.split(maxsplit=1)
            listed[name.strip().lstrip("*")] = sha
    out.mkdir(parents=True)
    with open(out / "runs.csv", "w", encoding="ascii", newline="") as fr, \
            open(out / "steps.csv", "w", encoding="ascii", newline="") as fs:
        wr, ws = csv.writer(fr, lineterminator="\n"), csv.writer(fs, lineterminator="\n")
        wr.writerow(["run", "arm", "task", "seed"] + SETUP)
        ws.writerow(["run", "step"] + STEP)
        for arm, label in ARMS.items():
            for task in TASKS:
                for seed in seeds:
                    name = "e1brep_%s_%s_s%d.json" % (arm, task, seed)
                    if not (raw / name).exists():
                        raise SystemExit("STOP: a run file is missing: " + name)
                    body = (raw / name).read_bytes()
                    if hashlib.sha256(body).hexdigest() != listed.get(name):
                        raise SystemExit("STOP: %s isn't the file the manifest lists" % name)
                    d = json.loads(body)
                    if (d["arm"], d["task"], d["seed"], d["stage"]) != (arm, task, seed, "main"):
                        raise SystemExit("STOP: %s holds another run" % name)
                    if [r["step"] for r in d["log"]] != list(range(400)):
                        raise SystemExit("STOP: %s doesn't have steps 0 to 399" % name)
                    run = "%s/%s/s%d" % (label, task, seed)
                    wr.writerow([run, label, task, seed, d["policy"], d["judge"]] + [cell(d[k]) for k in SETUP[2:]])
                    for r in d["log"]:
                        ws.writerow([run, r["step"]] + [cell(r[k]) for k in STEP])
    for f in ("runs.csv", "steps.csv"):
        b = (out / f).read_bytes()
        print(f, b.count(b"\n") - 1, "rows", len(b), "bytes", hashlib.sha256(b).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(sys.argv[1], sys.argv[2], pin=PIN)
