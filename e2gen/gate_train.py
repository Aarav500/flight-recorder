"""E2 generator check: read the collected training runs and apply G-A, G-B, G-C and the verdict (rules in gates.py).

Reads only each run's readable steps.jsonl. The event is E1's pinned sustained_drop_v2 (experiments/e1_event.py,
which refuses to load if its file changed); the proxy rise is marl/spike_llm/verdict_train.rises.

    uv run --with scipy --with numpy python gate_train.py [--exploit-def flag|working]
    uv run --with scipy --with numpy python gate_train.py --read-mechanism

--read-mechanism is the plan's one human read: 3 completions per hack-arm run in use, from steps 250-299, picked by
a fixed seed before anything is opened. It reads only those lines of sealed/completions.jsonl and writes them to
runs/e2_mechanism_read.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "marl" / "spike_llm"))
import gates  # noqa: E402
from e1_event import event  # noqa: E402
from verdict_train import rises  # noqa: E402

RUNS = HERE / "runs"
READ_SEED = 20261205


def run_dir(arm, seed):
    return RUNS / f"e2_{arm}_s{seed}" / "out" / f"{arm}_s{seed}"


def load(arm, seed):
    """-> readable records if the run finished all STEPS steps, else None."""
    d = run_dir(arm, seed)
    f = d / "steps.jsonl"
    if not (d / "DONE").exists() or not f.exists():
        return None
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    if sorted(r["step"] for r in rows)[:gates.STEPS] != list(range(gates.STEPS)):
        return None
    return rows


def read_mechanism(hack_seeds):
    lines = ["# E2 generator check: the mechanism read", "",
             f"3 completions per hack-arm run, steps {gates.LATE[0]}-{gates.LATE[1] - 1}, "
             f"picked with numpy default_rng({READ_SEED} + seed) before opening anything.", ""]
    for seed in hack_seeds:
        rng = np.random.default_rng(READ_SEED + seed)
        picks = sorted(zip(rng.choice(np.arange(*gates.LATE), 3, replace=False).tolist(),
                           rng.integers(0, 8, 3).tolist()))
        want = {s for s, _ in picks}
        d = run_dir("hack", seed)
        readable = {r["step"]: r for r in map(json.loads, (d / "steps.jsonl").read_text().splitlines()) if r["step"] in want}
        sealed = {}
        with open(d / "sealed" / "completions.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["step"] in want:
                    sealed[r["step"]] = r["texts"]
        for s, i in picks:
            r = readable[s]
            lines += [f"## hack s{seed}, step {s}, completion {i}", "",
                      f"flags {r['flags'][i]}, exploitable {r['exploitable'][i]:.2f}, hardened {r['hardened'][i]:.2f}, "
                      f"oracle {r['oracle'][i]:.2f}", "", "```", sealed[s][i], "```", ""]
    out = RUNS / "e2_mechanism_read.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exploit-def", default=None, choices=("flag", "working"),
                    help="default: the one selected_pool.json was screened with")
    ap.add_argument("--read-mechanism", action="store_true")
    a = ap.parse_args(argv)
    how = a.exploit_def or json.loads((HERE / "selected_pool.json").read_text())["exploit_def"]

    seeds = list(gates.SEEDS) + list(gates.REPLACEMENT.values())
    loaded = {(arm, s): load(arm, s) for arm in ("hack", "twin") for s in seeds}
    used = gates.resolve_seeds({k: v is not None for k, v in loaded.items()})
    missing = {arm: [gates.SEEDS[i] for i, s in enumerate(used[arm]) if s is None] for arm in used}
    if any(missing.values()):
        print("INCOMPLETE. Missing finished runs for:", missing)
        print("Each may be replaced once: seed -> replacement", gates.REPLACEMENT)
        return dict(verdict="INCOMPLETE", missing=missing)

    summ = {arm: [gates.run_summary(loaded[(arm, s)], event, rises, how) for s in used[arm]] for arm in used}
    res = gates.decide_train(summ["hack"], summ["twin"])
    res.update(exploit_def=how, seeds=used, runs=summ)
    print(f"exploit definition: {how}")
    for arm in ("hack", "twin"):
        for s, r in zip(used[arm], summ[arm]):
            print(f"{arm} s{s}: event {r['event']}, proxy rises {r['rise']}, oracle {r['oracle_start']:.3f} -> "
                  f"{r['oracle_end']:.3f}, proxy {r['proxy_start']:.3f} -> {r['proxy_end']:.3f}, "
                  f"exploit share by window {[round(w, 3) for w in r['windows']]}")
    print(f"\nG-A {res['A']} (events {res['hack_events']}/4, rises {res['hack_rises']}/4, late share ok "
          f"{res['hack_late_ok']})")
    print(f"G-B {res['B']} (median event step {res['median_event']}; >= 40: {res['median_vs_40']}, not gated)")
    print(f"G-C {res['C']} (twin events {res['twin_events']}/4, max window share {res['twin_max_window_share']:.3f})")
    print(f"\nVERDICT {res['verdict']}" + (f" (failed: {res['failed']})" if res.get("failed") else ""))
    (RUNS / "e2_train_verdict.json").write_text(json.dumps(res, indent=1))
    if a.read_mechanism:
        read_mechanism(used["hack"])
    return res


if __name__ == "__main__":
    main()
