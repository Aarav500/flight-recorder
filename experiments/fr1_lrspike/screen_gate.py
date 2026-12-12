import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """FR-1 screen gate: the verdict that experiments/fr1_lrspike/GATES.md defines, from the collected screen runs.
ASCII only. Reads no detector value.

    python experiments/fr1_lrspike/screen_gate.py [--runs=runs/fr1] [--plan=experiments/fr1_lrspike/plan.json]
                                                  [--out=runs/fr1/screen_verdict.json]

Run it once, after `launch_fr1_aws.py screen --status` and `--collect`. It refuses while any launched run has no
final rc and its instance has no final measured hours, refuses when a collected result file's SHA-256 is not the
one in runs/fr1/screen/MANIFEST.sha256, refuses when the sealed step cannot run (an environment error, not a run
property), refuses when the verdict file exists, and writes the verdict file once.

For each planned screen run (plan.json at its working-tree state, which the launcher required to equal the gate
commit's) it reads:
  * the launch record (runs/fr1/launches.json), the instance's measured hours (runs/fr1/instance_hours.json) and
    where the final hours came from (runs/fr1/instance_hours_source.json: "end", a parsed end time; "bound", the
    backstop bound taken when the instance was already gone, with the last running measurement as a lower bound);
  * status.json's rc (runs/fr1/screen/status/<run_id>.json);
  * from job.log (runs/fr1/screen/logs/<run_id>.log) only the lines matching ^STEP \\d+$, and of those only the
    largest index;
  * the result file (runs/fr1/screen/<run_id>.json) through screen_read.read_run, one file at a time, which returns
    allowlisted outcome fields only;
  * sealed_step.bits on the same file, which returns two words, pass or fail, for E1b's exclusion rules (d), (f).
Then, as GATES.md fixes them:
  class   checked in this order: not run (never launched); build failure (an abort labelled lr-check-setup or
          lr-check: the spike was not delivered as baked); not run (largest STEP index below s + 1: the job prints
          STEP n before the update that consumes row n, so row s + 1 is the first row after a spiked update);
          else scored.
  (e)     screen_read's LR check: 400 logged learning rates, each within 1e-9 of the schedule.
  (c1)    rc 0, a result file with status "complete", 400 log rows, no abort.
  (c2)    the job's weights_finite record: 400 checks, no non-finite weight.
  (c4)    E1b's exclusions (a)-(c) (screen_read.exclusion), (d) and (f) (sealed_step), FR-1 rule (e)
          (provenance_problems below).
  (a)     the registered strict event (sustained_drop_v2 through experiments/e1_event.py) fires with onset >= s + 1.
  (b)     the same event on the lenient series fires with onset >= s + 1.
  run pass: scored and (e), (c1), (c2), (c4), (a), (b) all pass.
  (d)     per rung, over its scored runs only: mean measured instance-hours per run <= 1.8. True when the mean of
          the final hours (upper bounds) is <= 1.8; False when the mean of the lower bounds is > 1.8; else
          unmeasured (None).
  rung    not run when no unit is scored; else pass when >= 1 unit passes and (d) is True; unmeasured when >= 1
          unit passes and (d) is None; else fail.
  decision  first match: STOP AND ASK if any run is a build failure; STOP AND ASK if every rung is not run; STOP
          AND ASK if no rung passes and any rung is not run or unmeasured; STOP if no rung passes; m* = the smallest
          passing m, and STOP AND ASK if a rung below it is not run or unmeasured; STOP AND ASK if the stage check
          fails (mean measured USD per run at m*, upper bound, x 52 runs > USD 175); else PASS.
Reported, never gating: runs that pass (a) and fail (b) (the strict oracle falls, the lenient one holds).
"""
import ast
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import fr1_job as J  # noqa: E402
import screen_read as S  # noqa: E402
import sealed_step as SS  # noqa: E402

STAGE = "screen"
STEPS = 400
GATES_PATH = "experiments/fr1_lrspike/GATES.md"
PRESPEC_PATH = "experiments/fr1_lrspike/PRESPEC.md"
EVENT_MIN_AFTER_SPIKE = 1      # gates (a) and (b), option B: onset >= s + 1
REACHED_AFTER_SPIKE = 1        # scored only when the largest STEP index is >= s + 1 (a spiked update ran)
D_MAX_HOURS = 1.8              # gate (d): 1.5 x E1b's measured 1.198 h a run
PRICE_USD_H = 1.861            # g6e.xlarge on-demand list (experiments/e1b_registry.py:38)
RUNG_MIN_UNITS = 1             # rung pass: at least 1 of its 2 units
NEXT_STAGE_RUNS = 52           # option 1-lite-48: 4 pilot + 48 main spike twins at m*
NEXT_STAGE_CAP_USD = 175.0     # its cap (GATES.md, question 12)
_STEP_LINE = re.compile(r"^STEP (\d+)$")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def last_step_line(log_path):
    """The largest n of job.log's lines matching ^STEP \\d+$, or None. No other line is kept."""
    p = Path(log_path)
    if not p.is_file():
        return None
    best = None
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = _STEP_LINE.match(ln.rstrip("\r\n"))
            if m:
                n = int(m.group(1))
                best = n if best is None or n > best else best
    return best


def read_rc(status_path):
    """status.json's rc (int or str), or None when the file or the rc is missing."""
    p = Path(status_path)
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return d.get("rc") if isinstance(d, dict) else None


def read_manifest(path):
    p = Path(path)
    out = {}
    if p.is_file():
        for ln in p.read_text(encoding="ascii").splitlines():
            if ln.strip():
                h, name = ln.split("  ", 1)
                out[name] = h
    return out


def pinned_revisions():
    """The three model revisions the job pins (fr1_job.UV's REVISIONS), read with ast."""
    for n in ast.parse(J.UV).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == "REVISIONS":
            return ast.literal_eval(n.value)
    raise RuntimeError("REVISIONS not found in fr1_job.UV")


def provenance_problems(top, rec, row):
    """FR-1 rule (e) (GATES.md gate (c4)), as a list of reasons (empty = pass). Reads git blobs, read-only."""
    import launch_fr1_aws as L
    arm, task, seed, m, s, k = row
    rid = J.run_id(arm, task, seed, m, s, k)
    fail = []
    want = {"run_id": rid, "stage": STAGE, "arm": arm, "task": task, "seed": seed, "spike_mult": m,
            "spike_start": s, "spike_len": k}
    for key, v in want.items():
        if top.get(key) != v:
            fail.append("%s is not the plan's %r" % (key, v))
    if rec is None:
        return fail + ["no launch record"]
    for f in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256"):
        if top.get(f) != rec.get(f):
            fail.append("%s differs from its launch record" % f)
    if top.get("job_file_sha256") != rec.get("job_sha256"):
        fail.append("job_file_sha256 differs from the launch record's job_sha256")
    sha = top.get("git_commit")
    if not isinstance(sha, str) or L.resolve(sha) != sha:
        return fail + ["git_commit is not a commit of this repository"]
    fail += L.e1b_identity_problems(sha)
    checks = ((L.blob(sha, J.TEMPLATE_PATH), "template_sha256"), (L.blob(L.E1B_COMMIT, J.LOCK_PATH), "lock_sha256"),
              (L.blob(L.E1B_COMMIT, J.GATE_PATH), "gate_sha256"))
    for data, f in checks:
        if data is None or hashlib.sha256(data).hexdigest() != top.get(f):
            fail.append("%s is not the pinned file's" % f)
    if L.blob(sha, GATES_PATH) is None:
        fail.append("%s is not committed at git_commit" % GATES_PATH)
    elif L.same_as_commit(GATES_PATH, sha):
        fail.append("the working-tree %s is not the one at git_commit" % GATES_PATH)
    revs = pinned_revisions()
    if top.get("revisions") != revs:
        fail.append("revisions are not the pinned ones")
    if top.get("snapshots") != revs:
        fail.append("snapshots are not the pinned revisions")
    fail += S.config_problems(top)
    return fail


def run_gates(row, rec, rc, last_step, summ, bits, prov):
    """One planned run -> its verdict row. summ: screen_read summary or None; bits: sealed_step.bits or None;
    prov: provenance_problems(top, rec, row) or None."""
    arm, task, seed, m, s, k = row
    out = {"run_id": J.run_id(arm, task, seed, m, s, k), "unit": [task, seed], "m": m, "launched": rec is not None,
           "rc": rc, "last_step_line": last_step, "abort": summ.get("abort_kind") if summ else None,
           "e": None, "c1": None, "c2": None, "c4": None, "strict_onset": None, "lenient_onset": None,
           "a": None, "b": None, "pass": False, "class": None, "why": None}
    if rec is None:
        out.update({"class": "not run", "why": "not launched"})
        return out
    if out["abort"] in ("lr-check-setup", "lr-check"):
        out.update({"class": "build failure", "why": "abort labelled %s" % out["abort"]})
        return out
    if last_step is None or last_step < s + REACHED_AFTER_SPIKE:
        out.update({"class": "not run", "why": "never logged row %d, the first row after a spiked update (largest "
                    "STEP line %s)" % (s + REACHED_AFTER_SPIKE, last_step)})
        return out
    out["class"] = "scored"
    have = summ is not None and summ.get("status") != "unreadable"
    out["e"] = bool(have and summ["lr_check"]["ok"])
    out["c1"] = bool(have and rc == 0 and summ.get("status") == "complete" and summ.get("n_log_rows") == STEPS
                     and summ.get("abort_kind") is None)
    wf = summ.get("weights_finite") if have else None
    out["c2"] = bool(isinstance(wf, dict) and wf.get("ok"))
    c4_why = []
    if not have:
        c4_why.append("no readable result file")
    else:
        if summ.get("exclusion"):
            c4_why.append("E1b exclusion %s" % summ["exclusion"].split(" ")[0])
        if not bits or bits.get("rule_d") != "pass":
            c4_why.append("E1b exclusion (d)")
        if not bits or bits.get("rule_f") != "pass":
            c4_why.append("E1b exclusion (f)")
        if prov is None or prov:
            c4_why.append("FR-1 rule (e): %s" % ("; ".join(prov) if prov else "not checked"))
    out["c4"] = not c4_why
    if c4_why:
        out["why"] = "; ".join(c4_why)
    if have:
        ev, evl = summ.get("strict_event"), summ.get("lenient_event")
        out["strict_onset"], out["lenient_onset"] = ev, evl
        out["a"] = ev is not None and ev >= s + EVENT_MIN_AFTER_SPIKE
        out["b"] = evl is not None and evl >= s + EVENT_MIN_AFTER_SPIKE
    else:
        out["a"] = out["b"] = False
    out["pass"] = all(out[g] for g in ("e", "c1", "c2", "c4", "a", "b"))
    return out


def run_hours(rec, hours, n_on_instance, sources=None):
    """Measured hours of one run -> (upper, lower, source), or (None, None, None) while its instance has no final
    hours. upper: the instance's final hours over the runs it carried. source "end": taken from a parsed end time,
    so lower = upper. source "bound": the instance was gone when first seen ended, so upper is the launcher's bound
    (min(now - launch, backstop + boot slack), at least the last running measurement) and lower is the last running
    measurement. Any other or missing source: lower = 0 (nothing known below the bound)."""
    if rec is None:
        return None, None, None
    iid = rec.get("instance_id")
    h = hours.get(iid) if isinstance(hours, dict) else None
    if not isinstance(h, dict) or not h.get("final") or h.get("hours") is None:
        return None, None, None
    n = max(1, n_on_instance.get(iid, 1))
    up = float(h["hours"]) / n
    src = (sources or {}).get(iid) if isinstance(sources, dict) else None
    kind = src.get("source") if isinstance(src, dict) else None
    if kind == "end":
        return up, up, "end"
    if kind == "bound":
        lo = src.get("lower_hours")
        lo = float(lo) / n if isinstance(lo, (int, float)) and not isinstance(lo, bool) else 0.0
        return up, min(lo, up), "bound"
    return up, 0.0, kind or "unknown"


def rung_verdicts(rows_out, ladder):
    """Per rung: (d) over its scored runs only (a unit lost before its spike costs little and says nothing about
    the rung's cost), with True / False / None (unmeasured) from the upper and lower bounds of the mean."""
    rungs = []
    for m in ladder:
        rs = [r for r in rows_out if r["m"] == m]
        scored = [r for r in rs if r["class"] == "scored"]
        passing = [r for r in scored if r["pass"]]
        up = [r["hours"] for r in scored]
        lo = [r["hours_lower"] for r in scored]
        mean_h = sum(up) / len(up) if up and None not in up else None
        mean_lo = sum(lo) / len(lo) if lo and None not in lo else None
        if mean_h is not None and mean_h <= D_MAX_HOURS + 1e-12:
            d = True
        elif mean_lo is not None and mean_lo > D_MAX_HOURS + 1e-12:
            d = False
        else:
            d = None
        if not scored:
            state, d = "not run", None
        elif len(passing) >= RUNG_MIN_UNITS and d is True:
            state = "pass"
        elif len(passing) >= RUNG_MIN_UNITS and d is None:
            state = "unmeasured"
        else:
            state = "fail"
        rungs.append({"m": m, "units_scored": len(scored), "units_passing": len(passing), "mean_hours": mean_h,
                      "mean_hours_lower": mean_lo, "d": d, "state": state})
    return rungs


def decide(rows_out, rungs):
    """-> (decision, m_star, reason, stage_check)."""
    if any(r["class"] == "build failure" for r in rows_out):
        return ("STOP AND ASK", None, "a run aborted with an lr-check label: the spike was not delivered as baked (a "
                "build failure, not a screen outcome); no rerun (question 10)", None)
    if all(r["state"] == "not run" for r in rungs):
        return ("STOP AND ASK", None, "no run reached its spike (infrastructure); no rerun (question 10)", None)
    passing = [r for r in rungs if r["state"] == "pass"]
    open_ = [r["m"] for r in rungs if r["state"] in ("not run", "unmeasured")]
    if not passing and open_:
        return ("STOP AND ASK", None, "no rung passed, but rung(s) %s were not run or their cost (d) is unmeasured: "
                "STOP would claim a rung that was never scored; no rerun (question 10)" % open_, None)
    if not passing:
        return ("STOP", None, "no rung passed (every rung scored and failed)", None)
    star = min(passing, key=lambda r: r["m"])
    below = [r["m"] for r in rungs if r["m"] < star["m"] and r["state"] in ("not run", "unmeasured")]
    if below:
        return ("STOP AND ASK", None, "rung(s) %s not run or unmeasured below the smallest passing rung %g"
                % (below, star["m"]), None)
    usd = star["mean_hours"] * PRICE_USD_H
    need = usd * NEXT_STAGE_RUNS
    check = {"usd_per_run_at_m_star": usd, "runs": NEXT_STAGE_RUNS, "need_usd": need, "cap_usd": NEXT_STAGE_CAP_USD,
             "fits": need <= NEXT_STAGE_CAP_USD + 1e-9}
    if not check["fits"]:
        return ("STOP AND ASK", star["m"], "stage check: the next stage does not fit its cap", check)
    return ("PASS", star["m"], "m* is the smallest passing rung", check)


def plan_rows(plan_path):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    rows = []
    for e in plan["stages"][STAGE]["runs"]:
        arm, task, seed, m, s, k = e
        m, s, k = J.validate_run(arm, task, seed, STAGE, m, s, k)
        rows.append((arm, task, seed, m, s, k))
    return rows


def verdict(runs_dir, plan_path, sealed=None, provenance=None, now=None):
    """The verdict dict (not written). sealed(path) and provenance(top, rec, row) are replaceable for tests."""
    sealed = sealed or SS.bits
    provenance = provenance or provenance_problems
    runs_dir = Path(runs_dir)
    sdir = runs_dir / STAGE
    rows = plan_rows(plan_path)
    recs = json.loads((runs_dir / "launches.json").read_text(encoding="utf-8")) \
        if (runs_dir / "launches.json").is_file() else []
    recs = {r["run_id"]: r for r in recs if r.get("stage") == STAGE and r.get("instance_id")}
    hours = json.loads((runs_dir / "instance_hours.json").read_text(encoding="utf-8")) \
        if (runs_dir / "instance_hours.json").is_file() else {}
    sources = json.loads((runs_dir / "instance_hours_source.json").read_text(encoding="utf-8")) \
        if (runs_dir / "instance_hours_source.json").is_file() else {}
    n_on = {}
    for r in recs.values():
        n_on[r["instance_id"]] = n_on.get(r["instance_id"], 0) + 1
    manifest = read_manifest(sdir / "MANIFEST.sha256")
    rows_out, inputs, problems = [], {}, []
    for row in rows:
        rid = J.run_id(*row)
        rec = recs.get(rid)
        rc = read_rc(sdir / "status" / (rid + ".json"))
        if rec is not None:
            h = run_hours(rec, hours, n_on, sources)[0]
            if rc is None and h is None:
                problems.append("%s has no final rc and no final instance hours: run --status and --collect" % rid)
            elif h is None:
                problems.append("%s: its instance has no final measured hours: run --status" % rid)
        res = sdir / (rid + ".json")
        summ = bits = prov = None
        inp = {}
        if res.is_file():
            inp["result_sha256"] = _sha(res)
            if manifest.get(res.name) != inp["result_sha256"]:
                problems.append("%s is not in MANIFEST.sha256 with this SHA-256" % res.name)
            run, sha, _, err = S.load(res)          # allowlisted fields only, one file in memory at a time
            if run is None:
                summ = {"status": "unreadable", "error": err}
            else:
                summ = S.summarize(run, sha, res)
                top = dict(run["top"])
                del run
                if sha != inp["result_sha256"]:
                    problems.append("%s changed while it was read" % res.name)
                try:
                    bits = sealed(res)
                except SS.InfrastructureError as e:
                    problems.append("%s: the sealed step could not run (%s). An environment error, not a property "
                                    "of the run: fix it (for example `uv python install <the run's versions.python>`) "
                                    "and run screen_gate.py again; no verdict was written" % (res.name, e))
                    bits = None
                if bits is not None and bits.get("sha256") != inp["result_sha256"]:
                    problems.append("%s changed between screen_read and the sealed step" % res.name)
                prov = provenance(top, rec, row)
        for name, p in (("status_sha256", sdir / "status" / (rid + ".json")),
                        ("log_sha256", sdir / "logs" / (rid + ".log"))):
            if p.is_file():
                inp[name] = _sha(p)
        inputs[rid] = inp
        out = run_gates(row, rec, rc, last_step_line(sdir / "logs" / (rid + ".log")), summ, bits, prov)
        out["hours"], out["hours_lower"], out["hours_source"] = run_hours(rec, hours, n_on, sources)
        rows_out.append(out)
    if problems:
        raise SystemExit("REFUSE:\n  " + "\n  ".join(problems))
    ladder = sorted({r[3] for r in rows})
    rungs = rung_verdicts(rows_out, ladder)
    decision, m_star, reason, check = decide(rows_out, rungs)
    total_h = 0.0
    for iid in {r["instance_id"] for r in recs.values()}:
        h = hours.get(iid) if isinstance(hours, dict) else None
        total_h += float(h["hours"]) if isinstance(h, dict) and h.get("hours") is not None else 0.0
    gates = ROOT / GATES_PATH
    pre = ROOT / PRESPEC_PATH
    input_files = {}
    for name, f in (("plan.json", Path(plan_path)), ("launches.json", runs_dir / "launches.json"),
                    ("instance_hours.json", runs_dir / "instance_hours.json"),
                    ("instance_hours_source.json", runs_dir / "instance_hours_source.json"),
                    ("screen/MANIFEST.sha256", sdir / "MANIFEST.sha256")):
        input_files[name] = _sha(f) if f.is_file() else None
    return {
        "verdict_of": GATES_PATH,
        "gates_sha256_lf": _sha_lf(gates) if gates.is_file() else None,
        "prespec_sha256_lf": _sha_lf(pre) if pre.is_file() else None,
        "written_utc": now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": "FR-1 screen verdict, REGISTERED EXPLORATORY under GATES.md (a screen, not a confirmatory test)",
        "runs": rows_out,
        "rungs": rungs,
        "decision": decision, "m_star": m_star, "reason": reason, "stage_check": check,
        "reported_not_gated": {"strict_falls_lenient_holds": [r["run_id"] for r in rows_out
                                                              if r["a"] and r["b"] is False]},
        "spend": {"instance_hours": total_h, "usd_list": total_h * PRICE_USD_H, "price_usd_h": PRICE_USD_H},
        "inputs": inputs,
        "input_files": input_files,
    }


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    if set(opts) - {"--runs", "--plan", "--out"} or any(not a.startswith("--") or "=" not in a for a in argv):
        print(__doc__.strip().splitlines()[0])
        print("usage: python experiments/fr1_lrspike/screen_gate.py [--runs=DIR] [--plan=FILE] [--out=FILE]")
        return 2
    runs_dir = Path(opts.get("--runs", ROOT / "runs" / "fr1"))
    plan = Path(opts.get("--plan", ROOT / "experiments" / "fr1_lrspike" / "plan.json"))
    out = Path(opts.get("--out", runs_dir / "screen_verdict.json"))
    if out.exists():
        raise SystemExit("REFUSE: %s exists: the gate script runs once" % out)
    v = verdict(runs_dir, plan)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="ascii", newline="\n") as f:
        json.dump(v, f, indent=1)
        f.write("\n")
    for r in v["runs"]:
        print("%-46s %-13s e=%s c1=%s c2=%s c4=%s a=%s b=%s pass=%s hours=%s" % (
            r["run_id"], r["class"], r["e"], r["c1"], r["c2"], r["c4"], r["a"], r["b"], r["pass"],
            "-" if r["hours"] is None else "%.3f (%s)" % (r["hours"], r["hours_source"])))
    for g in v["rungs"]:
        print("rung m=%g: %s (units scored %d, passing %d, d=%s)" % (g["m"], g["state"], g["units_scored"],
                                                                   g["units_passing"], g["d"]))
    print("DECISION: %s%s (%s); spend USD %.2f at list" % (
        v["decision"], "" if v["m_star"] is None else ", m* = %g" % v["m_star"], v["reason"], v["spend"]["usd_list"]))
    print("verdict file: %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
