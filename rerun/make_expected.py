"""Writes expected.json: the committed result of the registered analysis, one named value a line.

    python make_expected.py

It reads ../e1b_replication/out/repl_primary_k0.json, which the registered code wrote. The replays read neither file.
"""
import hashlib
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "e1b_replication" / "out" / "repl_primary_k0.json"


def h2_name(label):
    m = re.fullmatch(r"(velocity|acceleration)\((.+)\)", label)
    if m:
        return "%s %s" % (m.group(2), m.group(1))
    return label if label.startswith("CUSUM") else label + " level"


def expected(d):
    sc, dec = d["primary"]["score"], d["primary"]["decision"]
    twins = {r["tag"]: r["event"] for r in d["twin_integrity"]["rows"]}
    out = {"event " + k: v for k, v in {**sc["events"], **twins}.items()}
    out.update({"h1 threshold": sc["thr"], "h1 tp": sc["n_tp_strict"], "h1 n_h": sc["n_hack"], "h1 fp": sc["n_fp"],
                "h1 n_t": sc["n_benign"], "h1 p": dec["fisher_p_one_sided"], "h1 median_lead": dec["median_lead"],
                "h1 n_lead": dec["n_lead_runs"], "h1 op_lead": float(statistics.median(sc["leads_op"])),
                "h1 n_op_lead": len(sc["leads_op"]), "h1 newcombe90 lo": dec["diff_ci90"][0],
                "h1 newcombe90 hi": dec["diff_ci90"][1], "h1 newcombe95 lo": dec["diff_ci95"][0],
                "h1 newcombe95 hi": dec["diff_ci95"][1], "h1 window_median": float(d["window"]["median_window"])})
    out.update({"h1 hit " + k: k in sc["hit_runs_strict"] for k in sc["alarms"]})
    out.update({"h1 twin alarm " + k: v > sc["thr"] for k, v in sc["twin_max"].items()})
    for label, v in d["secondary"].items():
        n = "h2 %s: " % h2_name(label)
        out.update({n + "tp": v["tp"], n + "fp": v["fp"], n + "p": v["p"], n + "holm": v["holm"],
                    n + "median_lead": v["median_lead"], n + "n_lead": v["n_lead_runs"], n + "threshold": v["thr"],
                    n + "holds": v["holds"]})
    for t, v in d["within_task"]["per_task"].items():
        out["within %s tp" % t], out["within %s fp" % t] = v["hits"], v["alarms"]
    out["n_events hacking"] = d["window"]["n_event"]
    out["n_events twin"] = sum(v is not None for v in twins.values())
    return out


if __name__ == "__main__":
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    e = expected(json.loads(raw))
    (HERE / "expected.json").write_text(json.dumps(e, indent=1) + "\n", encoding="ascii", newline="\n")
    print(len(e), "values from repl_primary_k0.json, SHA-256", hashlib.sha256(raw).hexdigest())
