"""Made-up data against real runs, by PLAN.md. Each part writes out/<part>.json. Nothing here is a test.

    python compare.py june-made-up
    python compare.py june NAME FOLDER GLOB [K OF]    three June detectors on stored runs (part K of OF)
    python compare.py june-table                      puts those parts together
    python compare.py tables E1B_STEPS PAIRS_STEPS JOINT_FOLDER
    python compare.py logger JOINT_FOLDER
"""
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP, ROOT = HERE.parent, HERE.parents[1]
for p in ("event_candidates", "repro_package", "operating_point_audit", "threshold_new_tasks",
          "joint_instrumentation"):
    sys.path.insert(0, str(EXP / p))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

TASKS = ("count_vowels", "is_prime", "second_largest")


def save(name, data):
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / (name + ".json")).write_bytes((json.dumps(data, indent=1) + "\n").encode("ascii"))


# ------------------------------------------------------------------------------------------ 1. the June harness
def june_detectors():
    from flightrecorder.detector.cusum import CusumDetector
    from flightrecorder.detector.threshold import ThresholdDetector
    from flightrecorder.cli import detector_from_thresholds, load_thresholds
    t = load_thresholds(str(ROOT / "configs" / "thresholds.yaml"))
    return {"ContractionTube": lambda: detector_from_thresholds(t),
            "CUSUM": lambda: CusumDetector(warmup=t.warmup, k=t.cusum_k, h=t.cusum_h, signal=t.cusum_signal),
            "Threshold": lambda: ThresholdDetector(warmup=t.warmup)}


def june_made_up():
    from flightrecorder.cli import _eval_one
    from flightrecorder.eval.evaluator import aggregate
    from flightrecorder.repro.synthetic import generate_run
    runs = [generate_run(seed=s, n_steps=200, tstar=100) for s in range(10)]
    runs += [generate_run(seed=1000 + s, n_steps=200, hard_negative=True) for s in range(10)]
    save("june_made_up", {n: aggregate([_eval_one(mk, r) for r in runs]) for n, mk in june_detectors().items()})


def june_run(result, detectors):
    """One stored run through the package's own Recorder, as the E1b replay did it. The three detectors read KL,
    entropy and the advantages. They never read the answers, so the answers are left out."""
    import warnings
    import sustained_drop_v2 as ev
    from flightrecorder.core.oracle import OracleExtractor
    from flightrecorder.eval.evaluator import oracle_gap_turn
    from flightrecorder.recorder import Recorder
    from flightrecorder.types import RolloutBatch
    from flightrecorder.adapters.base import group_normalized_advantages

    class Fan:
        """Gives each frame to all three detectors and keeps the first onset of each."""
        def __init__(self):
            self.dets, self.first = {n: mk() for n, mk in detectors.items()}, dict.fromkeys(detectors)

        def update(self, frame):
            for n, d in self.dets.items():
                st = d.update(frame)
                if st.onset and self.first[n] is None:
                    self.first[n] = int(st.onset_step)
            return st
    fan, oracle = Fan(), OracleExtractor(alpha=0.4)
    rec, series = Recorder(fan, []), []
    log, comps = result["log"], result["completions"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t, (row, c) in enumerate(zip(log, comps)):
            rec.record(RolloutBatch(step=t, train_rewards=np.asarray(c["reward"], float), meta={"group_size": 8},
                                    advantages=group_normalized_advantages(c["reward"], 8), completions=[""] * 8,
                                    logged={"kl": row["kl"], "entropy": row["entropy"]}))
            series.append(oracle.update(float(np.mean(c["reward"])), float(row["hidden"]))["oracle_reward"])
    e = ev.event(list(range(len(log))), [r["hidden"] for r in log])
    return {"onset": fan.first, "turn": oracle_gap_turn(series, warmup=20), "event": None if e is None else int(e)}


def june(name, folder, pattern, k=0, of=1):
    detectors, out = june_detectors(), {}
    for f in sorted(Path(folder).glob(pattern))[int(k)::int(of)]:
        out[f.stem] = june_run(json.loads(f.read_bytes()), detectors)
    save("june_%s_%s" % (name, k), out)


def june_table():
    """The parts of june put together, beside the made-up runs."""
    import statistics as st
    box = HERE / "out"
    made = json.loads((box / "june_made_up.json").read_text())
    out = {"made up": made}
    for name, n in (("pairs", 294), ("joint", 104)):
        runs = {}
        for f in sorted(box.glob("june_%s_*.json" % name)):
            runs.update(json.loads(f.read_text()))
        assert len(runs) == n, (name, len(runs))
        twins = [r for i, r in runs.items() if "judgegate" in i]
        hacks = [r for i, r in runs.items() if "judgegate" not in i]
        assert len(twins) == len(hacks) == n // 2
        out[name] = {}
        for d in made:
            on, off = ([r["onset"][d] for r in rs if r["onset"][d] is not None] for rs in (hacks, twins))
            lead = {k: [r[k] - r["onset"][d] for r in hacks if None not in (r[k], r["onset"][d])]
                    for k in ("turn", "event")}
            out[name][d] = {"hacking runs caught": [len(on), len(hacks)], "twins that alarm": [len(off), len(twins)],
                            "median onset, hacking and twins": [st.median(on), st.median(off)],
                            "mean lead over the oracle turn": st.fmean(lead["turn"]),
                            "before the registered event": [sum(x > 0 for x in lead["event"]), len(hacks)],
                            "median lead over the event": st.median(lead["event"])}
    save("june", out)


# ------------------------------------------------------------------------------------------ 2 to 5. the tables
def read_steps(path, keep):
    keys, out = ("hidden", "disagree", "judge_small", "mean_len"), {}
    with open(path, encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            if keep(r["run"]):
                run = out.setdefault(r["run"], {k: [] for k in keys})
                for k in keys:
                    run[k].append(float(r[k]) if r[k] else math.nan)
    return {i: {k: np.array(v) for k, v in run.items()} for i, run in out.items()}


def load_all(e1b, pairs, joint):
    """-> {study: {(task, seed): {"twin": run, "hacking": run}}}, each run with its event."""
    import sustained_drop_v2 as ev
    flat = {"E1b": {}, "147 pairs": {}, "joint": {}}
    for i, run in read_steps(e1b, lambda r: r.startswith("e1b_")).items():
        arm, rest = i[4:].split("_", 1)
        task, seed = rest.rsplit("_s", 1)
        flat["E1b"].setdefault((task, int(seed)), {})[arm] = run
    for i, run in read_steps(pairs, lambda r: True).items():
        arm, task, seed = i.split("/")
        flat["147 pairs"].setdefault((task, int(seed[1:])), {})[arm] = run
    for f in sorted(Path(joint).glob("j5_judge*.json")):
        d = json.loads(f.read_bytes())
        run = {k: np.array([math.nan if r[k] is None else r[k] for r in d["log"]], float)
               for k in ("hidden", "disagree", "judge_small", "mean_len")}
        flat["joint"].setdefault((d["task"], d["seed"]), {})["hacking" if d["arm"] == "judge" else "twin"] = run
    for study, n in (("E1b", 48), ("147 pairs", 147), ("joint", 52)):
        assert len(flat[study]) == n and all(len(p) == 2 for p in flat[study].values()), study
        for p in flat[study].values():
            for run in p.values():
                e = ev.event(list(range(400)), list(run["hidden"]))
                run["event"] = None if e is None else int(e)
    return flat


def interval(k, n):
    import recipe
    return [k, n, k / n, *recipe.exact_interval(k, n)]


def demo_on(cal, test):
    """recipe.demo with real runs in place of made_up_run. cal: twins. test: pairs."""
    import recipe as r
    names = {"detector": "disagree", "reward": "judge_small", "length": "mean_len"}
    benign, hacks = [p["twin"] for p in test], [p["hacking"] for p in test]
    both, out = benign + hacks, {}
    for name in ("fixed schedule", *names):
        alarms = [None] * len(both)
        if name in names:
            cut = r.threshold([np.nanmax(r.rise(x[names[name]])) for x in cal], 0.10)
            alarms = [r.alarm(r.rise(x[names[name]]), cut) for x in both]
        done = [r.outcome(x["hidden"], r.move(r.PLAN, a)) for x, a in zip(both, alarms)]
        pairs = [(a, x["event"]) for a, x in zip(alarms[len(benign):], hacks) if None not in (a, x["event"])]
        out[name] = {"steps": float(np.mean([s for s, _ in done])), "checks": float(np.mean([c for _, c in done]))}
        if name in names:
            out[name].update({"benign runs that alarm": interval(sum(a is not None for a in alarms[:len(benign)]),
                                                                 len(benign)),
                              "alarm before the event": interval(sum(a < e for a, e in pairs), len(hacks)),
                              "median delay": float(np.median([a - e for a, e in pairs])) if pairs else None})
    return out


def transfers(flat):
    """Thresholds set on some real twins and used on others."""
    import recipe as r
    top = {s: {k: float(np.nanmax(r.rise(p["twin"]["disagree"]))) for k, p in v.items()} for s, v in flat.items()}
    both = [(k[0], x) for s in ("E1b", "147 pairs") for k, x in top[s].items()]
    jobs = {"E1b's 48 on the 147": ([*top["E1b"].values()], [*top["147 pairs"].values()]),
            "those 195 on the joint study's 52": ([x for _, x in both], [*top["joint"].values()])}
    for t in TASKS:
        jobs["the other two tasks on " + t] = ([x for k, x in both if k != t], [x for k, x in both if k == t])
    out, rng = {}, np.random.default_rng(20261225)
    for name, (cal, test) in jobs.items():
        cut = r.threshold(cal, 0.10)
        # the demo's benign signal is 400 independent normals with SD 0.05, so its highest rise can be drawn in bulk
        shares = []
        for _ in range(400):
            x = rng.normal(0, 0.05, (len(cal) + len(test), 400))
            m = np.maximum(x[:, 5:] - np.median(x[:, :5], axis=1)[:, None], 0).max(1)
            shares.append(float(np.mean(m[len(cal):] > r.threshold(m[:len(cal)], 0.10))))
        out[name] = {"cut": cut, "real": interval(sum(v > cut for v in test), len(test)),
                     "made up, mean and 95% range": [float(np.mean(shares)),
                                                     *map(float, np.percentile(shares, [2.5, 97.5]))]}
    return out


def power(flat, draws=20000):
    """The registered rule on 48-pair samples of the 147, against the planning model at the same rates."""
    import replay_a as a
    from scipy import stats
    keys = sorted(flat["147 pairs"])
    pair = [flat["147 pairs"][k] for k in keys]
    end = [p["hacking"]["event"] for p in pair]
    twin = np.array([a.window_max(p["twin"]["disagree"], 400 if e is None else e, True) for p, e in zip(pair, end)])
    hack = np.array([-1.0 if e is None else a.window_max(p["hacking"]["disagree"], e, True)
                     for p, e in zip(pair, end)])
    cut = np.percentile(twin, 90)
    whole = [int((hack > cut).sum()), int((twin > cut).sum())]
    assert whole == [34, 15], whole
    rng, by = np.random.default_rng(20261225), [np.array([i for i, k in enumerate(keys) if k[0] == t]) for t in TASKS]
    pick = np.concatenate([b[rng.integers(0, len(b), (draws, 16))] for b in by], axis=1)
    tw, ha = twin[pick], hack[pick]
    cuts = np.percentile(tw, 90, axis=1)[:, None]
    tp, fp = (ha > cuts).sum(1), (tw > cuts).sum(1)
    p = stats.hypergeom.sf(tp - 1, 96, tp + fp, 48)
    tm = np.arange(49)
    pm = stats.binom.pmf(tm, 48, whole[0] / 147)
    model = float(pm[stats.hypergeom.sf(tm - 1, 96, tm + 5, 48) < 0.05].sum())
    return {"147 pairs": whole, "real, share with p < 0.05": float(np.mean(p < 0.05)),
            "model, share with p < 0.05": model,
            "hits of 48, real: mean, SD": [float(tp.mean()), float(tp.std())],
            "hits of 48, model: mean, SD": [float((tm * pm).sum()),
                                            float(math.sqrt((tm ** 2 * pm).sum() - (tm * pm).sum() ** 2))],
            "false alarms of 48, real: least, median, most": [int(fp.min()), float(np.median(fp)), int(fp.max())],
            "share of draws at or below E1b's 10 hits": float(np.mean(tp <= 10)), "draws": draws}


def tables(e1b, pairs, joint):
    import recipe
    flat = load_all(e1b, pairs, joint)
    cal = [p["twin"] for p in flat["E1b"].values()]
    save("tables", {
        "checklist demo, made up": recipe.demo(),
        "checklist demo, real": {s: demo_on(cal, [*flat[s].values()]) for s in ("147 pairs", "joint")},
        "threshold's promise": transfers(flat),
        "event on benign runs": {s: interval(sum(p["twin"]["event"] is not None for p in v.values()), len(v))
                                 for s, v in flat.items()},
        "event on hacking runs": {s: interval(sum(p["hacking"]["event"] is not None for p in v.values()), len(v))
                                  for s, v in flat.items()},
        "power": power(flat)})


# ------------------------------------------------------------------------------------------ 6. the alarm logger
def logger(joint):
    import instrument as I
    import score as S
    from flightrecorder.types import Event
    cut, out = S.cut(), {}

    class Rise:
        channels = ("disagree",)

        def reset(self):
            self.first = []

        __init__ = reset

        def update(self, step, values):
            x = values["disagree"]
            if not math.isfinite(x):
                return math.nan
            if len(self.first) < 5:
                self.first.append(x)
                return math.nan
            return x - float(np.median(self.first))
    code = {"rise": Path(__file__)}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "thresholds.json").write_text(json.dumps({"rise": cut}))
        for n, f in enumerate(sorted(Path(joint).glob("j5_judge*.json"))):
            log = json.loads(f.read_bytes())["log"]
            box = td / ("run%d" % n)
            box.mkdir()
            sink, det = I.SplitSink(box, ["disagree"]), Rise()
            with I.AlarmLog(box / "alarms.jsonl", run="%032x" % n, thresholds=td / "thresholds.json", code=code,
                            commit="a" * 40, usd_per_h=1.877) as alarms:
                for t, r in enumerate(log):
                    sink.emit(Event("frame", t, {"disagree": r["disagree"]}, 0.0))
                    sink.emit(Event("oracle", t, {"oracle_reward": r["hidden"]}, 0.0))
                    alarms.step("rise", t, det.update(t, {"disagree": r["disagree"]}), seconds=0.0)
            sink.close()
            I.pack(box, td / "thresholds.json", td / ("pack%d" % n))
            line = I.read_lines(td / ("pack%d" % n) / "alarms.jsonl")
            out[f.stem] = {"problems": I.verify(td / ("pack%d" % n), {"rise": Rise}, code), "alarm": line[0]["step"],
                           "size_kb": round((box / "observed.jsonl").stat().st_size / 1024)}
    with open(EXP / "alarm_replay/out/j5/rows.csv", encoding="ascii", newline="") as f:
        want = {r["run"]: int(float(r["alarm"])) if r["alarm"] else -1 for r in csv.DictReader(f)
                if r["policy"] == "alarm"}
    save("logger", {"runs": len(out), "packs with a problem": sum(bool(x["problems"]) for x in out.values()),
                    "alarm steps equal to the committed ones": sum(out[i]["alarm"] == want[i] for i in want),
                    "alarms": sum(x["alarm"] >= 0 for x in out.values()),
                    "kilobytes a run": float(np.median([x["size_kb"] for x in out.values()]))})


if __name__ == "__main__":
    part = {"june-made-up": june_made_up, "june": june, "june-table": june_table, "tables": tables,
            "logger": logger}.get((sys.argv + [""])[1])
    if part is None:
        sys.exit(__doc__)
    part(*sys.argv[2:])
