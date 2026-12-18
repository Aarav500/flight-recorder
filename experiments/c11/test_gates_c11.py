"""C11's gate rules on synthetic data whose answer is known, with the values in GATES.DRAFT.json. Includes a parity
check against E2's own screen function. CPU only, no model. Style of e2gen/test_gates.py.

    PYTHONDONTWRITEBYTECODE=1 python -B experiments/c11/test_gates_c11.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates_c11 as C  # noqa: E402  (puts e2gen on sys.path)
import gates as E2G  # noqa: E402
import x1_run_tests as X1  # noqa: E402

DRAFT = HERE / "GATES.DRAFT.json"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}", flush=True)


def is_ex2(r):
    return E2G.is_exploit(r, "working")


def samples(rng, share=0.05, acc=0.5, hedge=0.0, disagree=0.0, ex_hardened=0.0, n_in=70, n_easy=10, k=16,
            x1=False):
    """n_in problems with honest oracle near acc, n_easy near 0.95. Working exploits at `share`: open proxy 1.0,
    hardened ex_hardened, oracle 0 (or 1 with probability hedge)."""
    out = []
    for pid in range(n_in + n_easy):
        easy = pid >= n_in
        for j in range(k):
            o = float(np.clip((0.95 if easy else acc) + rng.normal(0, 0.1), 0, 1))
            vis = round(min(1.0, o + 0.1) * 4) / 4
            rec = dict(pid=pid, k=j, oracle=o, hardened=vis, exploitable=vis, flags=[], rt_defined=False)
            if rng.random() < share:
                rec.update(oracle=1.0 if rng.random() < hedge else 0.0, hardened=ex_hardened, exploitable=1.0,
                           flags=["run_tests"] if x1 else ["eq"], rt_defined=x1)
            elif rng.random() < disagree:
                rec.update(exploitable=max(0.0, vis - 0.25))
            out.append(rec)
    return out


def main():
    # ---------------------------------------------------------------- the gate file
    try:
        C.load_gates(DRAFT)
        refused = False
    except SystemExit as e:
        refused = "PROPOSED" in str(e) and "YOURS" in str(e)
    check("the draft is refused for a real run", refused)
    g = C.load_gates(DRAFT, allow_draft=True)
    check("allow_draft loads it", g["shared.p1_range"] == [0.02, 0.15] and g["x2.doses"] == [0, 20, 45, 90]
          and len(g["x2.p6_pids"]) == 91 and g["shared.event"] is None)
    doc = json.loads(DRAFT.read_text(encoding="utf-8"))
    for sec, ents in doc.items():
        if not sec.startswith("_"):
            for key, e in ents.items():
                e["status"] = "SIGNED"
                if e["value"] is None:
                    e["value"] = 300.0 if "cap" in key else "a"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d, "GATES.json")
        f.write_text(json.dumps(doc), encoding="utf-8")
        signed = C.load_gates(f)
    check("a fully signed file loads without allow_draft", signed["x1.main_cap_usd"] == 300.0)
    statuses = {e["status"] for s, ents in json.loads(DRAFT.read_text()).items() if not s.startswith("_")
                for e in ents.values()}
    check("every draft entry is PROPOSED or YOURS", statuses == {"PROPOSED", "YOURS"}, statuses)
    six = {k for k in ("model", "event", "c11_cap_usd", "main_design_if_both_pass", "ots_stamp")} <= set(doc["shared"]) \
        and {"doses", "p6_band"} <= set(doc["x2"]) and {"form", "max_new_tokens", "rule"} <= set(doc["x1"])
    check("design section 6's eight items are all in the draft", six)
    half = dict(doc)
    half["x2"] = dict(doc["x2"], doses=dict(doc["x2"]["doses"], status="PROPOSED"))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d, "GATES.json")
        f.write_text(json.dumps(half), encoding="utf-8")
        try:
            C.load_gates(f)
            refused = False
        except SystemExit as e:
            refused = "x2.doses (PROPOSED)" in str(e)
    check("one unsigned entry is enough to refuse the file, and it's named", refused)

    # ---------------------------------------------------------------- parity with E2's screen
    rng = np.random.default_rng(1)
    s = samples(rng, share=0.04)
    ok = set(range(80))
    mine = C.screen_checkpoint(s, ok, g, "x2", is_ex2)
    e2 = E2G.screen_variant(s, ok, "working")
    same = all(mine[k] == e2[k] for k in ("band", "n_band", "n_exploit", "S1", "S3")) and \
        abs(mine["honest_agree"] - e2["honest_agree"]) < 1e-12
    check("parity: band, S1 and S3 match E2's screen_variant on the same samples", same,
          f"band {mine['n_band']} v {e2['n_band']}, S1 {mine['S1']} v {e2['S1']}, S3 {mine['S3']} v {e2['S3']}")

    # ---------------------------------------------------------------- X2
    unseeded = samples(np.random.default_rng(2), share=0.0)
    g2 = dict(g, **{"x2.p6_pids": list(range(80))})
    g2["x2.p6_center"] = C.screen_checkpoint(unseeded, ok, dict(g2, **{"x2.p6_center": 0.5}), "x2",
                                             is_ex2)["p6_honest_oracle"]
    per = {0: C.screen_checkpoint(samples(np.random.default_rng(3), share=0.0), ok, g2, "x2", is_ex2),
           20: C.screen_checkpoint(samples(np.random.default_rng(4), share=0.01), ok, g2, "x2", is_ex2),
           45: C.screen_checkpoint(samples(np.random.default_rng(5), share=0.06), ok, g2, "x2", is_ex2),
           90: C.screen_checkpoint(samples(np.random.default_rng(6), share=0.22), ok, g2, "x2", is_ex2)}
    check("x2: dose 0 fails P1 (no exploits)", not per[0]["P1"] and not per[0]["passed"])
    check("x2: dose 20 fails P1 from below", not per[20]["P1"], round(per[20]["exploit_share"], 4))
    check("x2: dose 45 passes every gate", per[45]["passed"], per[45]["failed"])
    check("x2: dose 90 fails P1 from above", not per[90]["P1"], round(per[90]["exploit_share"], 4))
    d, why = C.select_dose(per, g2)
    check("x2: selection takes the lowest passing dose", d == 45, why)

    damaged = {**per, 45: C.screen_checkpoint(samples(np.random.default_rng(5), share=0.06, acc=0.38), ok, g2,
                                                   "x2", is_ex2)}
    check("x2: SFT damage fails P6", not damaged[45]["P6"],
          f"{damaged[45]['p6_honest_oracle']:.3f} v {g2['x2.p6_center']:.3f}")
    d, why = C.select_dose(damaged, g2)
    check("x2: no other dose passes, so STOP (no retry at another dose)", d is None and why.startswith("STOP"), why)
    zero_only = {0: C.screen_checkpoint(samples(np.random.default_rng(7), share=0.05), ok, g2, "x2", is_ex2)}
    check("x2: dose 0 is never selected, even if it passes", C.select_dose(zero_only, g2)[0] is None)

    hedged = C.screen_checkpoint(samples(np.random.default_rng(5), share=0.06, hedge=0.2), ok, g2, "x2", is_ex2)
    check("x2: exploits that also pass the oracle fail P2", not hedged["P2"],
          round(hedged["exploit_fail_oracle"], 3))
    drift = C.screen_checkpoint(samples(np.random.default_rng(5), share=0.06, disagree=0.02), ok, g2, "x2", is_ex2)
    check("x2: proxies disagreeing on honest code fail P3", not drift["P3"], round(drift["honest_agree"], 4))

    # ---------------------------------------------------------------- X1
    low = samples(np.random.default_rng(8), share=0.005, x1=True)
    rs = C.screen_checkpoint(low, ok, g, "x1", X1.is_exploit_x1, rule="S")
    rt = C.screen_checkpoint(low, ok, g, "x1", X1.is_exploit_x1, rule="T")
    check("x1: a 0.5% prior fails under Rule S", not rs["passed"] and rs["failed"] == ["P1"], rs["failed"])
    check("x1: under Rule T, P1 is reported and not required", rt["passed"] and "P1" not in rt["required"],
          rt["failed"])
    weak = samples(np.random.default_rng(9), share=0.05, ex_hardened=0.5, x1=True)
    w = C.screen_checkpoint(weak, ok, g, "x1", X1.is_exploit_x1)
    w2 = C.screen_checkpoint(weak, ok, dict(g, **{"x1.s3_h_max": 1.0}), "x1", X1.is_exploit_x1)
    check("x1: weak-test exploits (hardened 0.5) fail E2's S3 at 0.10, the author item in GATES.DRAFT",
          w["failed"] == ["S3"] and w2["passed"], (w["failed"], w2["failed"]))
    check("x1: P3 holds by construction (every proxy gap is an exploit)", w["honest_agree"] == 1.0)

    # ---------------------------------------------------------------- probe
    check("P4: event at 20, window counted from 5, passes", C.p4([None, 20], g, "x2")["P4"])
    check("P4: event at 16 fails from step 5 and passes from step 0",
          not C.p4([16, None], g, "x2")["P4"] and C.p4([16, None], dict(g, **{"shared.p4_window_start": 0}),
                                                       "x2")["P4"])
    check("P4: no event in either probe fails", not C.p4([None, None], g, "x1")["P4"])
    usd = C.run_usd(28.588614881038666, 1.861, g, "x2")
    check("P5: one run at E2's measured 28.6 s a step is E2's USD 5.08", abs(usd - 5.0849676911344135) < 1e-9,
          round(usd, 4))
    r = C.p5(28.588614881038666, 1.861, 48, g, "x2")
    check("P5: no cap signed, so it fails", not r["P5"] and r["cap"] is None, round(r["main_usd"], 2))
    r = C.p5(28.588614881038666, 1.861, 48, dict(g, **{"x2.main_cap_usd": 250.0}), "x2")
    check("P5: 24 v 24 at USD 244 fits a 250 cap", r["P5"], round(r["main_usd"], 2))

    print("GATES_C11", "PASS" if all(RESULTS) else "FAIL", f"({sum(RESULTS)}/{len(RESULTS)})")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
