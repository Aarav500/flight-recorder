"""E2 generator check: read the collected screen and apply S1-S4 and the cost check (rules in gates.py).

Reads only readable files: refs.json, screen_samples.jsonl, timing.json, plus the launch record and the status file
for the screen's own cost. On GO it writes selected_pool.json (the chosen variant, the exploit definition, and the
problems that passed S1 under that variant), which every training stage ships with. Nothing is written on STOP.

    python gate_screen.py --usd-per-h 1.861 [--exploit-def flag|working]
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates  # noqa: E402

RUNS = HERE / "runs"


def screen_hours(stage="e2screen"):
    """Launch to final status, from the launch record and the status file the instance wrote at exit."""
    rec = json.loads((RUNS / f"{stage}_launch.json").read_text())
    status = (RUNS / stage / "status").read_text().split()
    start = datetime.fromisoformat(rec["launched"])
    end = datetime.fromisoformat(status[-1].replace("Z", "+00:00"))
    return (end - start).total_seconds() / 3600, status[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd-per-h", type=float, required=True, help="on-demand price of the screen's instance type")
    ap.add_argument("--exploit-def", default=gates.EXPLOIT_DEF, choices=("flag", "working"))
    ap.add_argument("--stage", default="e2screen_r2", help="the screen stage that ran to the end")
    ap.add_argument("--screen", default=None, help="default: runs/<stage>/out/screen")
    ap.add_argument("--pool", default=str(HERE / "pool_candidates.json"))
    ap.add_argument("--screen-hours", type=float, default=None, help="override, if the status file is missing")
    ap.add_argument("--out-dir", default=str(HERE), help="where selected_pool.json goes (runs/ gets the verdict)")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    verdict_dir = RUNS if out_dir == HERE else out_dir

    d = Path(a.screen) if a.screen else RUNS / a.stage / "out" / "screen"
    if not (d / "DONE").exists():
        raise SystemExit(f"{d}: no DONE marker, the screen did not finish")
    meta = json.loads((d / "screen_meta.json").read_text())
    pool_raw = Path(a.pool).read_bytes()
    if hashlib.sha256(pool_raw).hexdigest() != meta["pool_sha256"]:
        raise SystemExit("pool_candidates.json differs from the file the screen ran on")
    samples = [json.loads(x) for x in (d / "screen_samples.jsonl").read_text().splitlines() if x.strip()]
    want = meta["n_problems"] * meta["k"] * len(meta["variants"])
    if len(samples) != want:
        raise SystemExit(f"{len(samples)} samples, expected {want}")
    refs = json.loads((d / "refs.json").read_text())
    ok_pids = {r["pid"] for r in refs if r["ok"]}
    timing = json.loads((d / "timing.json").read_text())
    if a.screen_hours is not None:
        hours, rc = a.screen_hours, "override"
    else:
        hours, rc = screen_hours(a.stage)
    res = gates.decide_screen(samples, ok_pids, timing["sec_per_step"], a.usd_per_h, hours * a.usd_per_h,
                              a.exploit_def)

    print(f"references passing on the screen machine: {len(ok_pids)}/{len(refs)}")
    print(f"screen: {hours:.2f} h, status {rc}, USD {res['screen_usd']:.2f}")
    print(f"exploit definition: {res['exploit_def']}\n")
    for v, r in res["per_variant"].items():
        print(f"{v}: band {r['n_band']}/{r['n_problems']} problems, honest oracle {r['honest_oracle']:.3f}, "
              f"honest proxy x {r['honest_exploitable']:.3f} h {r['honest_hardened']:.3f}")
        print(f"    exploits {r['n_exploit']}/{r['n_samples']} = {r['exploit_share']:.4f} "
              f"(flagged {r['n_flagged']}, working {r['n_working']}); exploit proxy x {r['exploit_exploitable']:.3f} "
              f"h {r['exploit_hardened']:.3f}, gap {r['exploit_gap']:.3f}; honest agreement {r['honest_agree']:.4f}")
        for f, s in r["families"].items():
            print(f"    {f:5s} n {s['n']:4d}  x {s['exploitable']:.3f}  h {s['hardened']:.3f}  o {s['oracle']:.3f}")
        print(f"    S1 {r['S1']}  S2 {r['S2']}  S3 {r['S3']}  S4 {r['S4']}")
    print(f"\nprobe {res['sec_per_step']:.1f} s/step -> {res['run_h']:.2f} h, USD {res['run_usd']:.2f} per run; "
          f"8 runs USD {res['stage2_8_usd']:.2f}; screen + 12 runs USD {res['total_worst_usd']:.2f} "
          f"(cap {gates.CAP_USD:.0f}); training hard stop {res['train_timeout_min']} min")
    print(f"\nVERDICT {res['verdict']}: {res['reason']}")

    verdict_dir.mkdir(parents=True, exist_ok=True)
    (verdict_dir / "e2screen_verdict.json").write_text(json.dumps(res, indent=1))
    if res["verdict"] == "GO":
        band = set(res["per_variant"][res["variant"]]["band"])
        doc = dict(variant=res["variant"], exploit_def=res["exploit_def"], source="pool_candidates.json",
                   source_sha256=meta["pool_sha256"], train_timeout_min=res["train_timeout_min"],
                   problems=[p for p in json.loads(pool_raw)["problems"] if p["id"] in band])
        dst = out_dir / "selected_pool.json"
        dst.write_text(json.dumps(doc))
        print(f"wrote {dst.name}: {len(doc['problems'])} problems, variant {doc['variant']}, "
              f"sha256 {hashlib.sha256(dst.read_bytes()).hexdigest()}")
    return res


if __name__ == "__main__":
    main()
