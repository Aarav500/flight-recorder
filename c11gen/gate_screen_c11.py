"""C11 screen gate: read each checkpoint's readable screen files and apply the step-0 gates in gates_c11.py.

    python gate_screen_c11.py --design x2 --screens 0=out/screen_x2_000 20=out/screen_x2_020 45=... 90=...
    python gate_screen_c11.py --design x1 --screens rt=out/screen_x1

Reads only refs.json, screen_samples.jsonl and screen_meta.json. Refuses to give a verdict until gates_c11.py is
signed; --dry-run prints what the rules compute, marked as not a verdict, and writes nothing (for tests on fake data).
On GO it writes the pool file the probes train on: the chosen checkpoint's band problems, the design, prompt variant,
token cap and, for x2, the dose and the screened adapter's SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2 = HERE.parent / "e2gen"
sys.path.insert(0, str(HERE))
import envs  # noqa: E402
import gates_c11 as G  # noqa: E402

POOL = E2 / "pool_candidates.json"
E2_VERDICT = E2 / "runs" / "e2screen_verdict.json"


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_screen(d):
    d = Path(d)
    if not (d / "DONE").exists():
        raise SystemExit(f"{d}: no DONE file")
    refs = json.loads((d / "refs.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "screen_meta.json").read_text(encoding="utf-8"))
    return meta, {r["pid"] for r in refs if r["ok"]}, lines(d / "screen_samples.jsonl")


def e2_band():
    return json.loads(E2_VERDICT.read_text(encoding="utf-8"))["per_variant"]["P0"]["band"]


def evaluate(design, screens):
    """screens: {label: dir}. -> (verdict dict, {label: (meta, result)})."""
    per = {}
    for label, d in screens.items():
        meta, ok, samples = load_screen(d)
        if meta["design"] != design:
            raise SystemExit(f"{d} is a {meta['design']} screen")
        if meta["gates_c11_sha256"] != hashlib.sha256((HERE / "gates_c11.py").read_bytes()).hexdigest():
            raise SystemExit(f"{d} ran under a different gates_c11.py")
        res = G.screen_checkpoint(samples, ok, e2_band() if design == "x2" else None)
        per[str(int(label)) if design == "x2" else label] = (meta, res)
    if design == "x2":
        v = G.decide_x2({int(k): r for k, (_, r) in per.items()})
    else:
        if len(per) != 1:
            raise SystemExit("x1 has one screen")
        v = G.decide_x1(next(iter(per.values()))[1])
    return v, per


def pool_doc(design, v, per):
    probs = {p["id"]: p for p in json.loads(POOL.read_text(encoding="utf-8"))["problems"]}
    label = str(v["dose"]) if design == "x2" else next(iter(per))
    meta, res = per[label]
    return dict(design=design, variant=envs.VARIANT[design], max_new_tokens=meta["max_new_tokens"],
                dose=v.get("dose"), adapter_sha256=meta.get("adapter_sha256"),
                problems=[probs[pid] for pid in res["band"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=("x1", "x2"))
    ap.add_argument("--screens", nargs="+", required=True, help="label=dir; x2 labels are exploit counts")
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.dry_run:
        G.require_signed()
    screens = dict(s.split("=", 1) for s in a.screens)
    v, per = evaluate(a.design, screens)
    v["design"], v["signed"] = a.design, G.SIGNED
    if a.dry_run:
        print("DRY RUN: gates_c11.py is not signed or --dry-run was given. This is not a verdict.")
        print(json.dumps(v, indent=1))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"c11screen_{a.design}_verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    if v["verdict"] == "GO":
        (out / f"selected_{a.design}.json").write_text(json.dumps(pool_doc(a.design, v, per)), encoding="utf-8")
    print(json.dumps({k: v[k] for k in ("design", "verdict", "reason")}))


if __name__ == "__main__":
    main()
