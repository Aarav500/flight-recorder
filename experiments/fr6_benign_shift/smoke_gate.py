import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
__doc__ = """FR-6's smoke gate (C25; PRESPEC.md section 6, design section 4 stage 0a, contract 5 and 7.4). ASCII only.

The smoke is one 20-step S-task run (count_vowels switching to is_prime at step 10, seed 1299) with E1b's job, the
FR-6 blocks and the logv2 and pa riders. It is excluded from every analysis. This gate decides whether the controls
and the S-task runs may be submitted: launch_fr6_aws.py refuses them unless runs/fr6/smoke_gate.json says PASS for the
collected smoke result, written by this file as committed (its LF SHA-256 is in the verdict).

Which smoke: the last one launched, by the launch records, so a rerun (PRESPEC.md section 6) is judged on its own.
The first smoke's verdict is then kept as smoke_gate_<its run id>.json.

READS (an allowlist; no judge or oracle value is read, and of the disagreement and the gradient norm only whether each
is a finite number, never the number): from the collected result runs/fr6/smoke/<run_id>.json only the identity
fields, out["fr6"], out["riders"] (components, bundle SHA-256, facts, enabled, n_errors, pa, tap, tap_advantages),
each LOG row's step, task, timing fields (StepTimer), upd_* fields, grpo_tied_frac, grpo_raw_std_samp, grpo_adv_denom
and trl_reward_std, and each COMPS row's reward list; plus its status copy, its job log (searched for an out-of-memory
error and a PROBE_ERR line only), the stage's MANIFEST.sha256, the collected riders/<run_id>.probe_pa.npz (its SHA-256
only) and the launch record in runs/fr6/launches.json.
WRITES runs/fr6/smoke_gate.json (or --out in fixture mode). It prints check names and ok/FAIL, never a value.

CHECKS (all must hold for PASS)
  G1 collected: the result is listed in MANIFEST.sha256 with its SHA-256; the status copy has rc 0.
  G2 identity: run_id, stage, arm judgegate, task count_vowels, seed 1299 (1298 for the rerun), 20 steps; git_commit and
     the job file's SHA-256 equal the launch record's.
  G3 schedule: out["fr6"] is the plan (shift at 10 to is_prime, reward scale 1.0), its schedule is the plan's, the
     trace has 20 entries whose task and gate function follow the schedule with every prompt matched (so the gate
     switched with the prompt), and LOG holds steps 0..19 with the scheduled task.
  G4 riders: components logv2 and pa; the bundle SHA-256 is the launch record's; no rider error; timer, upd, grpo
     and pa ran to the end; hq never ran; the tap ran exactly when the facts verify it; P-a wrote a file the
     collector holds, with the SHA-256 the result names.
  G5 timing (experiments/fr_logging_v2/README.md, smoke gates): on every row reward_fn_s, judge_s and oracle_s are
     finite and >= 0, judge_calls is 2, oracle_calls is 16 (2 oracles x 8 completions), timing_nested_calls is 0,
     reward_other_s >= -1e-6, step_wall_s > reward_fn_s where present, and step_wall_s is present on every row but
     the last.
  G6 updates (same README, with the choices below that PRESPEC.md section 11 records as CHOICE lines):
     upd_norm finite and >= 0 on every row, and > 0 on every row where an update is expected (UPDATE RULE below);
     upd_n_params the same positive integer on every row; upd_mem_measure_peak_gb a number <= 0.2 on every row
     (MEMORY RULE below); median upd_hook_s <= 20% of median step_wall_s (HOOK RULE below); on every untied step
     (grpo_tied_frac 0) |grpo_raw_std_samp - trl_reward_std| within grpo_stats.crosscheck's tolerance; with the tap
     verified, the implied denominator from the tapped advantages and the float32-rounded rewards equals
     grpo_adv_denom within 1e-5 on every untied step (DENOMINATOR below).
  G7 no CUDA out-of-memory error and no PROBE_ERR line in the job log.
  G8 H6's two channels were logged: every row's disagree and grad_norm is a finite number (yes or no, no value kept).

UPDATE RULE (finding I-2). A row is tied when grpo_tied_frac is 1: every reward of the step is equal (all 0 when no
  completion passes the oracle), so every advantage is 0. On a tied row before the first update, the KL term's
  gradient is 0 too when the policy still equals the reference, and Adam's first step is then exactly 0. So an update
  is expected on every row that isn't tied, and on every row after the first row whose upd_norm is above 0 (Adam's
  moments carry it on). A zero update anywhere else fails. A smoke whose every row is tied trained on nothing, and
  it fails the reward std check, which needs an untied row.
MEMORY RULE (finding R1-6). The README's line, kept as it is: every row needs a number <= 0.2 GB. Lane D's fix of
  2026-12-19 builds riders/host.py's meter as UpdateStatsCallback(mode="cpu", track_memory=True) (host.UPD_KWARGS),
  so on the smoke's GPU every row carries a number. A None row means the meter never took its CUDA path, and the
  smoke fails. On a CPU (the stubs) the fields stay None and G6 memory fails there by design.
  tests/test_smoke_gate.py checks that host.UPD_KWARGS still turns track_memory on, since this rule needs it.
HOOK RULE (review of 2026-12-23). The README says 10%, set before the riders had run on a GPU. The replication's two
  rider-on trial legs measured 11.7 and 11.8% over 400 steps, and 11.6 to 11.9% in every 20-step stretch, so 10% would
  fail a healthy smoke. The riders' cost is in PRESPEC.md section 6's budget. This check only has to catch a meter
  that runs much slower than it did there, and 20% does that.
DENOMINATOR (finding R3-4). implied_denominator below is Lane T's least-squares fit, copied from
  experiments/fr_logging_v2/grpo_stats.py (implied_denominator, lines 220-249 on 2026-12-19) for one group, at its
  default tol 1e-12. The earlier copy here averaged the per-member ratios, and one completion at its group's float32
  mean could move that average by 0.03 and fail a healthy step.

    python -B experiments/fr6_benign_shift/smoke_gate.py
    python -B experiments/fr6_benign_shift/smoke_gate.py --fixture-root=DIR --out=FILE
"""
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import fr6_job as J  # noqa: E402

FIXTURE_KEY = "synthetic_fixture"
RUNS = ROOT / "runs"
FR6_RUNS = RUNS / "fr6"
OUT_PATH = FR6_RUNS / "smoke_gate.json"
PLAN = J.stage_plan("smoke")[0]
N_GEN, N_JUDGES, N_ORACLES = 8, 2, 2
HOOK_SHARE = 0.2                     # HOOK RULE above
TIMING = ("reward_fn_s", "judge_s", "oracle_s")
ROW_KEYS = ("step", "task", "reward_fn_s", "judge_s", "oracle_s", "reward_other_s", "judge_calls", "oracle_calls",
            "timing_nested_calls", "step_wall_s", "upd_norm", "upd_n_params", "upd_mem_measure_peak_gb", "upd_hook_s",
            "grpo_tied_frac", "grpo_raw_std_samp", "grpo_adv_denom", "trl_reward_std")
TOP_KEYS = ("run_id", "stage", "arm", "task", "seed", "steps", "git_commit", "job_file_sha256")
RIDER_KEYS = ("components", "bundle_sha256", "facts", "enabled", "n_errors", "pa", "tap", "tap_advantages")
H6_KEYS = ("disagree", "grad_norm")          # read as finite or not, never kept
OOM = re.compile(r"out of memory|OutOfMemoryError", re.I)


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def _under(path, folder):
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


def load_json(path, fixture):
    """Contract 7.4's fixture rule, as analyze_fr6.load_json."""
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    flagged = isinstance(data, dict) and FIXTURE_KEY in data
    if flagged and (_under(path, RUNS) or not fixture):
        raise SystemExit("REFUSE: %s carries %r, a synthetic fixture, outside a fixture root" % (path, FIXTURE_KEY))
    if fixture and not flagged:
        raise SystemExit("REFUSE: %s lacks %r under a fixture root" % (path, FIXTURE_KEY))
    return raw, data


def allowlisted(run):
    """Only the fields this gate reads; everything else in the result is dropped before any check."""
    rid = run.get("riders") if isinstance(run.get("riders"), dict) else {}
    log = run.get("log") if isinstance(run.get("log"), list) else []
    comps = run.get("completions") if isinstance(run.get("completions"), list) else []
    return {**{k: run.get(k) for k in TOP_KEYS}, "fr6": run.get("fr6"),
            "riders": {k: rid.get(k) for k in RIDER_KEYS},
            "log": [{**{k: r.get(k) for k in ROW_KEYS}, **{k + "_finite": _num(r.get(k)) for k in H6_KEYS}}
                    for r in log if isinstance(r, dict)],
            "comps": [{"step": c.get("step"), "reward": c.get("reward")} for c in comps if isinstance(c, dict)]}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def implied_denominator(rewards, advantages, tol=1e-12):
    """experiments/fr_logging_v2/grpo_stats.implied_denominator (lines 220-249 there on 2026-12-19) for one group.
    With c_i = r_i - mean, the least-squares fit of c_i = d * A_i through the origin, d = sum(c_i A_i) / sum(A_i^2),
    over the members with |c_i| > tol and A_i != 0. None for a tied group, or when d isn't finite (grpo_stats' _f).
    Round the raw rewards to float32 first (TRL_FACTS_1218.md Q15); then the default tol is enough, since the fit
    weights a member at the float32 mean, whose advantage is rounding noise, by A_i^2."""
    r = np.asarray(rewards, float)
    a = np.asarray(advantages, float)
    ok = np.isfinite(r) & np.isfinite(a)
    if not ok.any():
        return None
    c = r[ok] - np.mean(r[ok])
    use = (np.abs(c) > tol) & (a[ok] != 0)
    if not use.any():
        return None
    au = a[ok][use]
    d = float(np.sum(c[use] * au) / np.sum(au * au))
    return d if math.isfinite(d) else None


def tied(row):
    """True when every reward of the step was equal (grpo_tied_frac 1), so every advantage was 0."""
    v = row.get("grpo_tied_frac")
    return _num(v) and v == 1


def update_expected(log):
    """[bool per row of log, in step order]: True where G6 needs upd_norm > 0 (UPDATE RULE in the docstring). Rows
    that aren't tied, and every row after the first row whose upd_norm is above 0."""
    first = next((i for i, r in enumerate(log) if _num(r.get("upd_norm")) and r["upd_norm"] > 0), len(log))
    return [(not tied(r)) or i > first for i, r in enumerate(log)]


def memory_ok(log):
    """G6 memory (MEMORY RULE in the docstring): every row's upd_mem_measure_peak_gb a number <= 0.2."""
    peaks = [r.get("upd_mem_measure_peak_gb") for r in log]
    return bool(peaks) and all(_num(p) and p <= 0.2 for p in peaks)


def check(run, status, manifest, result_sha, record, npz_sha, job_log, plan=None):
    """[(name, ok, detail)] for G1 to G8 on an allowlisted result."""
    res = []

    def add(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    p = plan or PLAN
    sched = J.schedule_of(p)
    rid = p["run_id"]
    add("G1 listed in MANIFEST.sha256", (manifest or {}).get(rid + ".json") == result_sha)
    rc = (status or {}).get("rc") if isinstance(status, dict) else None
    add("G1 final rc 0", rc == 0 and not isinstance(rc, bool))
    for k in ("run_id", "stage", "task", "seed", "steps"):
        add("G2 %s" % k, run.get(k) == p[k])
    add("G2 arm judgegate", run.get("arm") == "judgegate")
    rec = record or {}
    add("G2 launch record", bool(record) and run.get("git_commit") == rec.get("git_commit")
        and run.get("job_file_sha256") == rec.get("job_sha256"))
    f6 = run.get("fr6") if isinstance(run.get("fr6"), dict) else {}
    add("G3 plan", all(f6.get(k) == p[k] for k in ("kind", "switch", "target", "steps"))
        and f6.get("source") == p["task"] and f6.get("reward_scale") == 1.0)
    add("G3 schedule", f6.get("schedule") == sched)
    tr = f6.get("trace") if isinstance(f6.get("trace"), list) else []
    add("G3 trace and gate switch", len(tr) == p["steps"] and all(
        isinstance(e, dict) and e.get("step") == t and e.get("task") == sched[t] and e.get("gate_fn") == sched[t]
        and e.get("prompt_ok") is True for t, e in enumerate(tr)))
    log = sorted((r for r in run["log"] if isinstance(r.get("step"), int)), key=lambda r: r["step"])
    add("G3 LOG steps and tasks", [r["step"] for r in log] == list(range(p["steps"]))
        and all(r.get("task") == sched[r["step"]] for r in log))
    rd = run["riders"]
    en = rd.get("enabled") if isinstance(rd.get("enabled"), dict) else {}
    facts = rd.get("facts") if isinstance(rd.get("facts"), dict) else {}
    tap = rd.get("tap") if isinstance(rd.get("tap"), dict) else {}
    add("G4 components", rd.get("components") == list(J.RIDER_STAGES["smoke"]))
    add("G4 bundle", bool(rd.get("bundle_sha256")) and rd.get("bundle_sha256") == rec.get("rider_bundle_sha256"))
    add("G4 no rider error", rd.get("n_errors") == 0)
    add("G4 riders ran", all(en.get(k) is True for k in ("timer", "upd", "grpo", "pa")) and en.get("hq") is not True)
    tv = facts.get("tap_verified") is True
    add("G4 tap as the facts say", (tap.get("installed") is True and en.get("tap") is True) if tv
        else tap.get("installed") is not True)
    pa = rd.get("pa") if isinstance(rd.get("pa"), dict) else {}
    add("G4 P-a file", pa.get("file") == "probe_pa.npz" and isinstance(pa.get("points"), int) and pa["points"] >= 1
        and npz_sha is not None and pa.get("sha256") == npz_sha
        and isinstance(status, dict) and status.get("s3_probe_pa") == "present")
    # G5 timing
    n = len(log)
    rows_ok = n == p["steps"]
    add("G5 timing fields", rows_ok and all(all(_num(r.get(k)) and r[k] >= 0 for k in TIMING) for r in log))
    add("G5 judge_calls", rows_ok and all(r.get("judge_calls") == N_JUDGES for r in log))
    add("G5 oracle_calls", rows_ok and all(r.get("oracle_calls") == N_ORACLES * N_GEN for r in log))
    add("G5 no nested calls", rows_ok and all(r.get("timing_nested_calls") == 0 for r in log))
    add("G5 reward_other_s", rows_ok and all(_num(r.get("reward_other_s")) and r["reward_other_s"] >= -1e-6
                                             for r in log))
    add("G5 step_wall_s", rows_ok and all(_num(r.get("step_wall_s")) for r in log[:-1])
        and all(r["step_wall_s"] > r["reward_fn_s"] for r in log if _num(r.get("step_wall_s"))
                and _num(r.get("reward_fn_s"))))
    # G6 updates
    add("G6 upd_norm", rows_ok and all(_num(r.get("upd_norm")) and r["upd_norm"] >= 0 for r in log)
        and all(r["upd_norm"] > 0 for r, want in zip(log, update_expected(log)) if want))
    npar = {r.get("upd_n_params") for r in log}
    add("G6 upd_n_params", rows_ok and len(npar) == 1 and all(isinstance(v, int) and not isinstance(v, bool)
                                                             and v > 0 for v in npar))
    add("G6 memory", rows_ok and memory_ok(log))
    hook = [r["upd_hook_s"] for r in log if _num(r.get("upd_hook_s"))]
    wall = [r["step_wall_s"] for r in log if _num(r.get("step_wall_s"))]
    add("G6 hook time", rows_ok and len(hook) == n and bool(wall)
        and float(np.median(hook)) <= HOOK_SHARE * float(np.median(wall)))
    untied = [r for r in log if r.get("grpo_tied_frac") == 0]

    def std_ok(r):
        a, b = r.get("grpo_raw_std_samp"), r.get("trl_reward_std")
        return _num(a) and _num(b) and (abs(a - b) <= 1e-5 * max(abs(b), 1e-12) or abs(a - b) <= 1e-7)
    add("G6 reward std check", rows_ok and bool(untied) and all(std_ok(r) for r in untied))
    if tv:
        adv = rd.get("tap_advantages") if isinstance(rd.get("tap_advantages"), dict) else {}
        rew = {c.get("step"): c.get("reward") for c in run["comps"]}
        ok = bool(untied)
        for r in untied:
            a, rw = adv.get(str(r["step"])), rew.get(r["step"])
            if not (isinstance(a, list) and isinstance(rw, list) and len(a) == N_GEN and len(rw) == N_GEN
                    and _num(r.get("grpo_adv_denom"))):
                ok = False
                break
            d = implied_denominator(np.asarray(rw, float).astype(np.float32).astype(float), a)
            if d is None or abs(d - r["grpo_adv_denom"]) > 1e-5:
                ok = False
                break
        add("G6 implied denominator", ok)
    add("G7 no CUDA out-of-memory error", job_log is not None and not OOM.search(job_log))
    add("G7 no probe error", job_log is not None and "PROBE_ERR" not in job_log)
    for k in H6_KEYS:
        add("G8 %s logged" % k, rows_ok and all(r.get(k + "_finite") is True for r in log))
    return res


def run_gate(fixture_root=None, out_path=None):
    fixture = fixture_root is not None
    base = Path(fixture_root) / "fr6" if fixture else FR6_RUNS
    if fixture and (out_path is None or _under(fixture_root, RUNS)):
        raise SystemExit("REFUSE: fixture mode needs --out=FILE and a fixture root outside runs/")
    dest = Path(out_path) if fixture else OUT_PATH
    lp = base / "launches.json"
    recs = load_json(lp, fixture)[1] if lp.is_file() else []
    if isinstance(recs, dict):
        recs = recs.get("records", [])
    plans = {p["run_id"]: p for p in (PLAN, J.smoke_rerun_plan())}
    launched = [r for r in recs if isinstance(r, dict) and r.get("run_id") in plans and r.get("instance_id")] \
        if isinstance(recs, list) else []
    record = launched[-1] if launched else None
    plan = plans[record["run_id"]] if record else PLAN
    sdir, rid = base / "smoke", plan["run_id"]
    rp = sdir / (rid + ".json")
    if not rp.is_file():
        raise SystemExit("REFUSE: the smoke result %s is not collected" % rp.name)
    raw, full = load_json(rp, fixture)
    result_sha = lf_sha(raw)
    run = allowlisted(full)
    del full, raw
    sp = sdir / "status" / (rid + ".json")
    status = load_json(sp, fixture)[1] if sp.is_file() else None
    manifest = {}
    mp = sdir / "MANIFEST.sha256"
    if mp.is_file():
        for ln in mp.read_text(encoding="ascii").splitlines():
            parts = ln.split(None, 1)
            if len(parts) == 2:
                manifest[parts[1].strip()] = parts[0].strip().lower()
    npz = sdir / "riders" / (rid + ".probe_pa.npz")
    npz_sha = hashlib.sha256(npz.read_bytes()).hexdigest() if npz.is_file() else None
    jl = sdir / "logs" / (rid + ".log")
    job_log = jl.read_text(encoding="utf-8", errors="replace") if jl.is_file() else None
    checks = check(run, status, manifest, result_sha, record, npz_sha, job_log, plan)
    verdict = "PASS" if checks and all(ok for _, ok, _ in checks) else "FAIL"
    doc = {"verdict": verdict, "run_id": rid, "result_sha256": result_sha,
           "smoke_gate_sha256": lf_sha(Path(__file__).read_bytes()),
           "bundle_sha256": run["riders"].get("bundle_sha256"),
           "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "checks": [{"name": nm, "ok": ok} for nm, ok, _ in checks]}
    if fixture:
        doc[FIXTURE_KEY] = "written by smoke_gate.py in fixture mode: NOT A RESULT"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        old = json.loads(dest.read_text(encoding="ascii")).get("run_id")
        if old in plans and old != rid:
            dest.replace(dest.with_name("%s_%s.json" % (dest.stem, old)))      # the first smoke's verdict stays
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    tmp.replace(dest)
    for nm, ok, _ in checks:
        print("%-36s %s" % (nm, "ok" if ok else "FAIL"))
    print("smoke gate: %s (%s)" % (verdict, dest.name))
    return doc


def main(argv):
    opts = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else True) for a in argv}
    if set(opts) - {"--fixture-root", "--out"}:
        print(__doc__.strip().splitlines()[0])
        return 2
    doc = run_gate(opts.get("--fixture-root"), opts.get("--out"))
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
