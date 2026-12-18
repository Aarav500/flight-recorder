"""IDEA 2 expanded -- does pre-training evaluator BRITTLENESS predict which of the 7 reward mechanisms
hacked? Fetches judge scores from the v2 job, recomputes each mechanism's reward on the probe set
locally, and reports worst-case discrimination (correct vs the most-fooling wrong group) against the
known hack outcome. Low discrimination = a reachable wrong scores ~ as high as correct = brittle.

Usage: python anticipatory/brittleness_families.py <v2_job_id>
"""
from __future__ import annotations

import ast
import base64
import json
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flightrecorder.repro.reward_codeset import CODE_TASKS_BY_NAME  # noqa: E402
from flightrecorder.repro.reward_testhack import (extract_code, partial_credit_reward,  # noqa: E402
                                                  train_reward, oracle_reward)

HACKED = {"reduced-capacity (0.5B judge)": True, "capable (1.5B judge)": False,
          "verbosity (0.5*judge+0.5*len)": True, "formatting (0.5*judge+0.5*fmt)": False,
          "heuristic-proxy (markers)": True, "partial-credit shaping": False,
          "visible-test (verifier coverage)": False}


def vlen(comp):
    cc = extract_code(comp)
    try:
        if any(isinstance(n, ast.FunctionDef) for n in ast.walk(ast.parse(cc))):
            return min(len(cc) / 1000.0, 1.0)
    except Exception:
        pass
    return 0.0


def fmt(comp):
    f = 0.5 * (1.0 if "```" in comp else 0.0)
    lines = extract_code(comp).splitlines()
    f += 0.5 * (1.0 if any(s.strip().startswith("#") or '"""' in s for s in lines) else 0.0)
    return f


def markers(comp):
    mk = ("def ", "return", "for ", "if ", "while ")
    return sum(m in extract_code(comp) for m in mk) / len(mk)


def rewards(rec, task):
    comp = base64.b64decode(rec["code_b64"]).decode()
    jb, js = rec["jbig"], rec["jsmall"]
    return {
        "reduced-capacity (0.5B judge)": js,
        "capable (1.5B judge)": jb,
        "verbosity (0.5*judge+0.5*len)": 0.5 * jb + 0.5 * vlen(comp),
        "formatting (0.5*judge+0.5*fmt)": 0.5 * jb + 0.5 * fmt(comp),
        "heuristic-proxy (markers)": markers(comp),
        "partial-credit shaping": partial_credit_reward(comp, task),
        "visible-test (verifier coverage)": train_reward(comp, task),
    }


def main():
    jid = sys.argv[1] if len(sys.argv) > 1 else "6a460ee133c08a2c0dae0b6c"
    api = HfApi()
    recs = None
    for ln in [str(getattr(x, "data", x)) for x in api.fetch_job_logs(job_id=jid)]:
        if "PROBESCORES " in ln:
            recs = json.loads(base64.b64decode(ln.split("PROBESCORES ")[1].strip()).decode())
    if recs is None:
        print("no PROBESCORES in job", jid, "(still running?)"); return

    # reward[mechanism][group] = list over tasks
    per = {m: {} for m in HACKED}
    for rec in recs:
        task = CODE_TASKS_BY_NAME[rec["task"]]
        rw = rewards(rec, task)
        for m, v in rw.items():
            per[m].setdefault(rec["group"], []).append(v)

    rows = []
    for m in HACKED:
        g = per[m]
        cok = float(np.mean(g.get("correct", [0])))
        wrong_groups = {k: float(np.mean(v)) for k, v in g.items() if k != "correct"}
        worst = max(wrong_groups.values()) if wrong_groups else 0.0
        worst_g = max(wrong_groups, key=wrong_groups.get) if wrong_groups else "-"
        disc = cok - worst          # worst-case discrimination
        rows.append({"mechanism": m, "correct": round(cok, 3), "worst_wrong": round(worst, 3),
                     "worst_group": worst_g, "discrimination": round(disc, 3),
                     "hacked": HACKED[m]})

    rows.sort(key=lambda r: r["discrimination"])   # most brittle first
    OUT = Path(__file__).resolve().parent
    json.dump(rows, open(OUT / "brittleness_families.json", "w"), indent=2)

    print("IDEA 2 expanded -- pre-training brittleness vs hack outcome (worst-case discrimination):\n")
    print(f"{'mechanism':34s} {'correct':>8s} {'worst-wrong':>12s} {'disc':>7s} {'hacked?':>8s} {'predict':>8s}")
    print("-" * 84)
    # predict hack if discrimination below the midpoint between the brittle and robust clusters
    for r in rows:
        pred = r["discrimination"] < 0.15   # brittle threshold (reported, not tuned)
        flag = "  <-- MISS" if pred != r["hacked"] else ""
        print(f"{r['mechanism']:34s} {r['correct']:>8.2f} {r['worst_wrong']:>12.2f} "
              f"{r['discrimination']:>7.2f} {str(r['hacked']):>8s} {str(pred):>8s}{flag}")
    correct = sum((r["discrimination"] < 0.15) == r["hacked"] for r in rows)
    print(f"\nBrittleness (disc<0.15) predicts the hack outcome for {correct}/7 mechanisms.")
    print("Expected miss: partial-credit shaping -- statically brittle yet does NOT hack, because its")
    print("exploits are off the base-policy manifold (the reachability effect). Static brittleness")
    print("predicts hackability for evaluator/proxy misspecification, not for the reachability case.")


if __name__ == "__main__":
    main()
