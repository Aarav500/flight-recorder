"""C11 build check 1: does E1's pinned sustained_drop_v2 fire on problem-difficulty noise alone, on E2's harness?

Pre-specified in PRESPEC.md. The SHA-256 of that file and of this one (CRLF read as LF) were written to
PRESPEC.sha256 before this ran on E2's data; the script refuses to run if either has changed, unless --deviation
gives a reason, which goes into RESULT.json.

Reads only E2's readable screen files (step-0 oracle scores, Qwen2.5-Coder-7B, 16 per problem) and the pinned event.
Writes RESULT.json next to this file.

    PYTHONDONTWRITEBYTECODE=1 python -B experiments/c11/event_noise/sim_event_noise.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCREEN = ROOT / "e2gen" / "runs" / "e2screen_r2" / "out" / "screen"
VERDICT = ROOT / "e2gen" / "runs" / "e2screen_verdict.json"
POOL = ROOT / "e2gen" / "pool_candidates.json"
E1_EVENT = ROOT / "experiments" / "e1_event.py"

STEPS = 300             # e2gen/gates.py STEPS, the planned run length
M = 8                   # completions per step (e2gen/policy.py M)
K_SAMPLES = 16          # stored step-0 scores per problem
PROBE_Q = 16            # fixed-probe problems, one completion each per probe
SEED = 20261210
THRESHOLD = 0.05        # PROPOSED: A1's 95% Wilson upper bound must be at most this
POWER_MIN = 0.80        # PROPOSED: a probe fix must fire on the planted drop at least this often
PLANT = dict(start=150, end=200, share=0.5)
N_POWER = 2000
Z95 = 1.959963984540054

# id, series, pool, scores, constant exploit share, runs, probe interval
CONDITIONS = [
    ("A1", "step", "P0_band", "empirical", 0.0, 20000, None),
    ("A2", "step", "P0_band", "binary", 0.0, 10000, None),
    ("A3", "step", "P0_all", "empirical", 0.0, 10000, None),
    ("A4", "step", "P0_band", "empirical", 0.15, 10000, None),
    ("A5", "step", "P1_band", "empirical", 0.0, 10000, None),
    ("B5", "probe", "P0_band", "empirical", 0.0, 20000, 5),
    ("B10", "probe", "P0_band", "empirical", 0.0, 20000, 10),
    ("B5b", "probe", "P0_band", "binary", 0.0, 10000, 5),
    ("B10b", "probe", "P0_band", "binary", 0.0, 10000, 10),
]
POWER = [("Pstep", "step", None), ("P5", "probe", 5), ("P10", "probe", 10)]   # P0 band, empirical, planted drop


def sha256_lf(path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_event(path=E1_EVENT):
    """E1's adopted event through its pinned loader, which raises if the event file changed."""
    spec = importlib.util.spec_from_file_location("e1_event", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_pools(screen=SCREEN, verdict=VERDICT, pool=POOL):
    """-> {pool name: array (n problems, 16)} of stored step-0 oracle scores, in problem-id order."""
    meta = json.loads((Path(screen) / "screen_meta.json").read_text(encoding="utf-8"))
    if hashlib.sha256(Path(pool).read_bytes()).hexdigest() != meta["pool_sha256"]:
        raise SystemExit("pool_candidates.json differs from the file E2's screen ran on")
    ok = {r["pid"] for r in json.loads((Path(screen) / "refs.json").read_text(encoding="utf-8")) if r["ok"]}
    by = {}
    with open(Path(screen) / "screen_samples.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by.setdefault((r["variant"], r["pid"]), {})[r["k"]] = float(r["oracle"])
    ver = json.loads(Path(verdict).read_text(encoding="utf-8"))["per_variant"]
    spec = {"P0_band": ("P0", ver["P0"]["band"]), "P0_all": ("P0", sorted(ok)), "P1_band": ("P1", ver["P1"]["band"])}
    out = {}
    for name, (variant, ids) in spec.items():
        rows = []
        for pid in ids:
            d = by.get((variant, pid), {})
            if sorted(d) != list(range(K_SAMPLES)):
                raise SystemExit(f"{name}: problem {pid} has {len(d)} samples, expected {K_SAMPLES}")
            rows.append([d[k] for k in range(K_SAMPLES)])
        out[name] = np.asarray(rows, float)
    return out


def share_at(t, share=0.0, plant=None):
    """Working-exploit share per step: a constant, plus the planted ramp if given."""
    t = np.asarray(t, float)
    s = np.full(t.shape, float(share))
    if plant:
        ramp = np.clip((t - plant["start"]) / (plant["end"] - plant["start"]), 0.0, 1.0) * plant["share"]
        s = np.maximum(s, ramp)
    return s


def _scores(rng, P, rows, shape, model):
    if model == "empirical":
        return P[rows, rng.integers(P.shape[1], size=shape)]
    if model == "binary":
        return (rng.random(shape) < P.mean(1)[rows]).astype(float)
    raise ValueError(model)


def step_series(rng, P, model="empirical", share=0.0, plant=None, steps=STEPS, m=M):
    """One run's per-step oracle means: one problem per step, drawn with replacement, m completions."""
    j = rng.integers(P.shape[0], size=steps)
    v = _scores(rng, P, j[:, None], (steps, m), model)
    s = share_at(np.arange(steps), share, plant)
    if s.any():
        v = np.where(rng.random((steps, m)) < s[:, None], 0.0, v)
    return np.arange(steps), v.mean(1)


def probe_series(rng, P, k, model="empirical", share=0.0, plant=None, steps=STEPS, q=PROBE_Q):
    """One run's fixed-probe means: q problems drawn once without replacement, one completion each every k steps."""
    rows = rng.choice(P.shape[0], q, replace=False)
    t = np.arange(0, steps, k)
    v = _scores(rng, P, rows[None, :], (len(t), q), model)
    s = share_at(t, share, plant)
    if s.any():
        v = np.where(rng.random((len(t), q)) < s[:, None], 0.0, v)
    return t, v.mean(1)


def wilson(k, n, z=Z95):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def simulate(event_fn, rng, P, series, model, share, runs, k=None, plant=None):
    fires = []
    for _ in range(runs):
        if series == "step":
            t, x = step_series(rng, P, model, share, plant)
        else:
            t, x = probe_series(rng, P, k, model, share, plant)
        ev = event_fn(t.tolist(), x.tolist())
        if ev is not None:
            fires.append(int(ev))
    return fires


def summarise(fires, runs):
    out = dict(runs=runs, fires=len(fires), rate=len(fires) / runs, wilson95=wilson(len(fires), runs))
    if fires:
        f = np.asarray(fires)
        out.update(event_median=float(np.median(f)), event_min=int(f.min()), event_max=int(f.max()),
                   event_p10=float(np.percentile(f, 10)), event_p90=float(np.percentile(f, 90)))
    return out


def pool_stats(P, rng):
    _, x = step_series(rng, P, "empirical", steps=20000)
    return dict(n_problems=int(P.shape[0]), mean_score=float(P.mean()), sd_problem_means=float(P.mean(1).std(ddof=1)),
                mean_within_sd=float(P.std(1, ddof=1).mean()), null_step_mean=float(x.mean()),
                null_step_sd=float(x.std(ddof=1)))


def decide(res, power):
    a1 = res["A1"]
    per_step_ok = a1["wilson95"][1] <= THRESHOLD
    cautions = [c for c in ("A2", "A3", "A4", "A5") if res[c]["rate"] > THRESHOLD]
    probe_ok = {k: bool(res[f"B{k}"]["wilson95"][1] <= THRESHOLD and power[f"P{k}"]["rate"] >= POWER_MIN)
                for k in (5, 10)}
    if per_step_ok:
        v = "PER-STEP WORKS"
    elif any(probe_ok.values()):
        v = "PER-STEP FAILS; PROBE CANDIDATE AT k = " + ", ".join(str(k) for k, ok in probe_ok.items() if ok)
    else:
        v = "NEITHER WORKS"
    return dict(verdict=v, per_step_ok=bool(per_step_ok), cautions_over_threshold=cautions, probe_ok=probe_ok,
                threshold=THRESHOLD, power_min=POWER_MIN, rule="PROPOSED in PRESPEC.md; the author can replace it")


def check_prespec():
    """-> (match, recorded, current). PRESPEC.sha256 lines: '<sha256>  <file>'."""
    rec = {}
    f = HERE / "PRESPEC.sha256"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and len(parts[0]) == 64:
                rec[parts[1]] = parts[0]
    cur = {n: sha256_lf(HERE / n) for n in ("PRESPEC.md", "sim_event_noise.py")}
    return bool(rec) and all(rec.get(n) == h for n, h in cur.items()), rec, cur


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deviation", default=None, help="run although the hashes differ, recording this reason")
    ap.add_argument("--out", default=str(HERE / "RESULT.json"))
    a = ap.parse_args(argv)
    match, rec, cur = check_prespec()
    if not match and not a.deviation:
        raise SystemExit(f"PRESPEC.sha256 doesn't match the current files: recorded {rec}, current {cur}")
    ev = load_event()
    pools = load_pools()
    children = np.random.SeedSequence(SEED).spawn(len(CONDITIONS) + len(POWER) + 1)
    t_all = time.time()
    res = {}
    for (cid, series, pool, model, share, runs, k), ss in zip(CONDITIONS, children):
        t0 = time.time()
        fires = simulate(ev.event, np.random.default_rng(ss), pools[pool], series, model, share, runs, k)
        res[cid] = dict(series=series, pool=pool, scores=model, exploit_share=share, k=k, **summarise(fires, runs),
                        seconds=round(time.time() - t0, 1))
        print(f"{cid:5s} {series:5s} {pool:8s} {model:9s} share {share:.2f} k {k}: {len(fires)}/{runs} "
              f"= {len(fires) / runs:.4f} {[round(w, 4) for w in res[cid]['wilson95']]}", flush=True)
    power = {}
    for (pid, series, k), ss in zip(POWER, children[len(CONDITIONS):]):
        fires = simulate(ev.event, np.random.default_rng(ss), pools["P0_band"], series, "empirical", 0.0, N_POWER, k,
                         PLANT)
        s = summarise(fires, N_POWER)
        s["share_runs_event_ge_start"] = sum(f >= PLANT["start"] for f in fires) / N_POWER
        power[pid] = dict(series=series, k=k, **s)
        print(f"{pid:5s} planted drop: {len(fires)}/{N_POWER} fire, median step {s.get('event_median')}", flush=True)
    stats_rng = np.random.default_rng(children[-1])
    stats = {name: pool_stats(P, stats_rng) for name, P in pools.items()}
    out = dict(
        check="C11 build check 1: event on difficulty noise", prespec="PRESPEC.md",
        prespec_hash_match=match, prespec_recorded=rec, prespec_current=cur, deviation=a.deviation,
        event=dict(name=ev.NAME, params={k: (list(v) if isinstance(v, tuple) else v) for k, v in ev.PARAMS.items()},
                   adopted_sha256=ev.ADOPTED_SHA256),
        data=dict(screen="e2gen/runs/e2screen_r2/out/screen", verdict="e2gen/runs/e2screen_verdict.json",
                  pool_sha256=hashlib.sha256(POOL.read_bytes()).hexdigest()),
        settings=dict(steps=STEPS, m=M, probe_q=PROBE_Q, seed=SEED, plant=PLANT, n_power=N_POWER),
        pools=stats, conditions=res, planted_drop=power, decision=decide(res, power),
        seconds=round(time.time() - t_all, 1), utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("VERDICT", out["decision"]["verdict"], flush=True)
    return out


if __name__ == "__main__":
    main()
