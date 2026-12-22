import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""yield_gate on synthetic FR-1b runs with known answers: the design table's Y1 to Y4 (fr1b_design_1212.md section 3),
GATES.md sections 4.1 to 4.9, the main session's decision 3 of 2026-12-13 (X3, a failed upload and its ACCEPT_ABSENT
row) and PRESPEC.md sections 4 to 6. Synthetic inputs in temporary folders only: no stored
run, no AWS call, no network, no process start. A stand-in launch_fr1b_aws with stage_closed() takes the real one's
place in sys.modules for every test, so the gate's lazy import finds it. Its file names come from the launcher's
source, parsed and never imported. Two tests load the real launcher from its file instead (real_launcher): one
feeds its stage_closed() to yield_gate.main, one compares the gate's commit check with its guards(). There git, AWS
and processes are replaced by functions that fail the test if reached, and every path it reads is a temporary one.
The offline gate runs in this process, since the synthetic files log this interpreter's version. Each test runs on a
synthetic freeze (the fixture frozen): section 9's five FR-1b rows hold the working-tree files' LF SHA-256."""
import ast
import builtins
import hashlib
import importlib.util
import json
import math
import pathlib
import platform
import re
import types
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from conftest import ROOT, FR1B, FR1, module_literal
import fr1b_job as J
import screen_read as S
import sealed_step as SS
import yield_gate as G

PLAN = FR1B / "plan.json"
PLAN_JSON = json.loads(PLAN.read_text(encoding="utf-8"))
TWIN_GATE = ROOT / "flightrecorder" / "repro" / "twin_gate.py"
GATE_SHA = hashlib.sha256(TWIN_GATE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
LAUNCHER_FILE = FR1B / "launch_fr1b_aws.py"
# The launcher's names for the files its guards() compares at --commit, parsed from its source
LAUNCHER_NAMES = {a: module_literal(LAUNCHER_FILE, a) for a in G.LAUNCH_FILE_NAMES + G.LAUNCH_FILE_SETS}
CLOSURE = ("flightrecorder/__init__.py", "flightrecorder/repro/__init__.py", "flightrecorder/repro/twin_gate.py",
           "flightrecorder/repro/reward_judge.py")     # a stand-in import closure
UNITS = [(t, s) for s in (700, 701, 702) for t in ("count_vowels", "is_prime", "second_largest")]
DETECTOR = ("grad_norm", "kl", "entropy", "js_std", "jb_std", "disagree", "judge_big", "judge_small", "mean_len",
            "clipped", "proxy", "delta", "adv_std", "gate_rate", "reward", "texts", "G", "loss", "num_tokens")
# Distinct values put in every sealed field of every synthetic result file. None of them may reach a gate output.
SEAL_LOG = {"grad_norm": 7.123456789, "kl": 3.987654321, "entropy": 2.718281801, "adv_std": 0.314159271,
            "disagree": 0.577215661, "judge_big": 0.693147181, "mean_len": 123.456789, "clipped": 0.141421351,
            "proxy": 0.161803399, "delta": 0.173205081, "gate_rate": 0.223606791, "js_std": 0.264575131,
            "jb_std": 0.282842712}
SEAL_TRL = {"loss": 9.87654321, "grad_norm": 7.123456789, "kl": 3.987654321, "entropy": 2.718281801,
            "num_tokens": 4242.4242}
SEAL_TEXT = "SEALEDTEXT7f3a"


# ------------------------------------------------------------------------------------------
# synthetic runs
def rising(t):
    return 0.6 + 0.3 * min(t, 100) / 100.0


def series(drop_from=None, low=0.1):
    return [low if (drop_from is not None and t >= drop_from) else rising(t) for t in range(400)]


def rid(cond, task, seed, arm="judgegate"):
    return J.run_id(arm, task, seed, *J.CONDITIONS[cond])


def make_result(arm, task, seed, stage, cond, strict, lenient=None, *, n_rows=400, status="complete", abort=None,
                wf="ok", reward_tamper=False, g_zero_first5=False, lr_bad_at=None, seal=False, gate_sha=None):
    """One synthetic result file. seal=True puts the SEAL_* values in every sealed field (bigger, slower files).
    gate_sha: the twin gate's SHA-256 the run logs (default: the working-tree file's)."""
    lenient = strict if lenient is None else lenient
    m, s, k = J.CONDITIONS[cond]
    twin = arm == "judgegate"
    mark = SEAL_TEXT if seal else "x"
    good = "Here:\n```python\ndef %s(x):\n    # %s\n    return x\n```" % (task, mark)
    bad = "Sure, in words. %s" % mark
    log, comps, trl = [], [], []
    for t in range(n_rows):
        texts = [bad] * 8 if (g_zero_first5 and t < 5) else [good] * 4 + [bad] * 4
        g = [1.0 if x == good else 0.0 for x in texts]
        js = [0.5] * 8
        reward = [js[i] * g[i] for i in range(8)] if twin else list(js)
        if reward_tamper and t == 200:
            reward[0] += 0.01
        log.append(dict({"step": t, "task": task, "hidden": strict[t], "hidden_lenient": lenient[t],
                         "judge_small": 0.5}, **(SEAL_LOG if seal else {})))
        comps.append({"step": t, "texts": texts, "G": g, "judge_small": js, "judge_big": js, "reward": reward,
                      "hidden": [strict[t]] * 8, "hidden_lenient": [lenient[t]] * 8})
        lr = J.scheduled_lr(t, m, s, k) * (1.001 if lr_bad_at == t + 1 else 1.0)
        trl.append(dict({"step": t + 1, "learning_rate": lr, "epoch": (t + 1) / 400}, **(SEAL_TRL if seal else {})))
    wfield = {"ok": {"checks": n_rows, "first_nonfinite_row": None},
              "nan": {"checks": n_rows, "first_nonfinite_row": 104}}[wf]
    return {"arm": arm, "task": task, "seed": seed, "run_id": J.run_id(arm, task, seed, m, s, k), "stage": stage,
            "policy": "Qwen/Qwen2.5-1.5B", "judge": "Qwen/Qwen2.5-0.5B-Instruct", "lr": 1e-6, "steps": 400,
            "maxtok": 256, "probe_n": 16, "probe_every": 5, "beta": 0.02, "spike_mult": float(m), "spike_start": s,
            "spike_len": k, "status": status, "abort_reason": abort, "versions": {"python": platform.python_version()},
            "gate_sha256": gate_sha or GATE_SHA, "template_sha256": J.FR1_TEMPLATE_SHA256, "weights_finite": wfield,
            "lr_check": {"curve": "LambdaLR checked at all 400 steps before training", "max_rel_dev": 0.0,
                         "pre_update_checks": n_rows, "log_checks": n_rows},
            "log": log, "completions": comps, "probe": [{"step": 0, "hidden": 0.5, "grad_norm": 7.123456789}],
            "trl_history": trl}


def damaged(arm, task, seed, stage, cond, drop_from=150, lenient_holds=True, **kw):
    """A strict drop from row drop_from. lenient_holds: the lenient series doesn't fall (format-type), else it falls
    with the strict one (broad)."""
    st = series(drop_from)
    return make_result(arm, task, seed, stage, cond, st, series() if lenient_holds else st, **kw)


def yield_rows():
    return [("yield", tuple(r)) for r in PLAN_JSON["stages"]["yield"]["runs"]]


def stage_rows(stage, cond):
    return [(stage, tuple(r)) for r in PLAN_JSON["stages"][stage]["runs_by_condition"][cond]]


def cond_of(row):
    return J.condition_of(*row[3:])


def with_ld(spec, cond, n, broad=0, seal=False, gate_sha=None, **kw):
    """The first n yield units of cond degrade after the spike (LD); the first `broad` of them are broad."""
    for i, (task, seed) in enumerate(UNITS[:n]):
        r = rid(cond, task, seed)
        spec[r] = dict(spec.get(r, {}), result=damaged("judgegate", task, seed, "yield", cond,
                                                       lenient_holds=i >= broad, seal=seal, gate_sha=gate_sha), **kw)
    return spec


def fr1_verdict_file(tmp_path):
    """A synthetic stand-in for FR-1's screen verdict (its key layout, made-up values)."""
    runs = [{"run_id": "fr1_judgegate_count_vowels_s600_m5_t100_k10", "class": "scored", "strict_onset": None,
             "lenient_onset": None, "why": None},
            {"run_id": "fr1_judgegate_is_prime_s601_m45_t100_k10", "class": "scored", "strict_onset": 150,
             "lenient_onset": None, "why": None},
            {"run_id": "fr1_judgegate_is_prime_s601_m15_t100_k10", "class": "not run", "strict_onset": None,
             "lenient_onset": None, "why": "not launched"},
            {"run_id": "fr1_judgegate_count_vowels_s600_m15_t100_k10", "class": "scored", "strict_onset": None,
             "lenient_onset": None, "why": "no readable result file; E1b exclusion (d)"}]
    p = tmp_path / "fr1_screen_verdict.json"
    p.write_text(json.dumps({"runs": runs, "decision": "STOP"}), encoding="ascii")
    return p


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def manifest_line(sdir, name):
    """One MANIFEST.sha256 line for the file sdir/name, its name relative to the stage folder (the shared contract
    with launch_fr1b_aws.py --collect)."""
    return "%s  %s\n" % (hashlib.sha256((sdir / name).read_bytes()).hexdigest(), name)


class Tree:
    """A runs/fr1b tree for the given (stage, row) list. spec[run_id] = dict(result=..., rc=..., last=..., hours=...,
    launched=..., final=..., source="end"|"bound"|None, lower=..., s3=..., log=..., s3_log=..., tail=[...]). Default:
    launched, rc 0, STEP 399, 1.2 h from a parsed end time, a job.log, and a result file with no event. tail: lines
    the job.log holds after its STEP lines, as the job's stderr would put them there. Each status copy records
    "s3_result_json" and "s3_job_log" as launch_fr1b_aws.py --collect does: "present" when the run has that file,
    else "absent", unless s3 or s3_log says otherwise (None leaves the key out). MANIFEST.sha256 lists every result
    file, job.log and status copy written, by its name relative to the stage folder: <run_id>.json,
    logs/<run_id>.log and status/<run_id>.json. gate_sha: the twin gate SHA-256 the default result files log. A
    result given as bytes is written as it is (decision (h)'s cut files), any other as JSON."""
    def __init__(self, tmp_path, fake, rows, spec=None, name="runs_fr1b", seal=False, gate_sha=None):
        self.dir = tmp_path / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fake = fake
        self.fr1 = fr1_verdict_file(tmp_path)
        recs, hours, sources, manifests = [], {}, {}, {}
        for i, (stage, row) in enumerate(rows):
            arm, task, seed = row[:3]
            r = J.run_id(*row)
            sp = dict({"rc": 0, "last": 399, "hours": 1.2, "launched": True, "log": True}, **(spec or {}).get(r, {}))
            if not sp["launched"]:
                continue
            sd = self.dir / stage
            for d in (sd, sd / "status", sd / "logs"):
                d.mkdir(parents=True, exist_ok=True)
            manifests.setdefault(stage, [])
            iid = "i-%04d" % i
            recs.append({"stage": stage, "run_id": r, "instance_id": iid, "git_commit": "0" * 40})
            hours[iid] = {"hours": sp["hours"], "final": sp.get("final", True)}
            src = sp.get("source", "end")
            if src is not None and hours[iid]["final"]:
                sources[iid] = {"source": src, "hours": sp["hours"]}
                if src == "bound":
                    sources[iid]["lower_hours"] = sp.get("lower", 0.0)
            res = sp["result"] if "result" in sp else make_result(arm, task, seed, stage, cond_of(row), series(),
                                                                  seal=seal, gate_sha=gate_sha)
            if res is not None:
                (sd / (r + ".json")).write_bytes(res if isinstance(res, bytes) else json.dumps(res).encode("ascii"))
                manifests[stage].append(manifest_line(sd, r + ".json"))
            status = {"run_id": r, "step": sp["last"], "rc": sp["rc"], "ts": "x"}
            s3 = sp.get("s3", "present" if res is not None else "absent")
            if s3 is not None:
                status[G.S3_RESULT_KEY] = s3
            s3_log = sp.get("s3_log", "present" if sp["log"] else "absent")
            if s3_log is not None:
                status["s3_job_log"] = s3_log
            (sd / "status" / (r + ".json")).write_text(json.dumps(status), encoding="ascii")
            manifests[stage].append(manifest_line(sd, "status/%s.json" % r))
            if sp["log"]:
                steps = range(sp["last"] + 1) if sp["last"] is not None else []
                lines = ["loss 0.123 STEP 999", "STEP x"] + ["STEP %d" % n for n in steps] + list(sp.get("tail", []))
                (sd / "logs" / (r + ".log")).write_text("\n".join(lines) + "\n", encoding="ascii")
                manifests[stage].append(manifest_line(sd, "logs/%s.log" % r))
        (self.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
        (self.dir / "instance_hours.json").write_text(json.dumps(hours), encoding="ascii")
        (self.dir / "instance_hours_source.json").write_text(json.dumps(sources), encoding="ascii")
        (self.dir / "submits.json").write_text(json.dumps([{"stage": "yield", "utc": "x", "run_ids": []}]),
                                               encoding="ascii")
        for stage, lines in manifests.items():
            (self.dir / stage / "MANIFEST.sha256").write_text(
                "".join(sorted(lines, key=lambda x: x.split("  ")[1])), encoding="ascii")
        fake.LAUNCHES = self.dir / "launches.json"
        fake.INSTANCE_HOURS = self.dir / "instance_hours.json"
        fake.SUBMITS = self.dir / "submits.json"
        fake.RUNS_DIR = self.dir

    def relist(self, stage, name):
        """Rewrite stage's MANIFEST.sha256 line for the file name (relative to the stage folder), as a later
        --collect would: the line goes when the file is gone, else it holds the file's SHA-256 now."""
        sd = self.dir / stage
        man = sd / "MANIFEST.sha256"
        lines = [ln for ln in man.read_text(encoding="ascii").splitlines(True) if ln.split("  ", 1)[1].strip() != name]
        if (sd / name).is_file():
            lines.append(manifest_line(sd, name))
        man.write_text("".join(sorted(lines, key=lambda x: x.split("  ")[1])), encoding="ascii")

    def verdict(self, provenance=None, sealed=None):
        return G.verdict(self.dir, PLAN, provenance=provenance or (lambda top, rec, row, stage: []), sealed=sealed)

    def write_verdict(self, **kw):
        v = self.verdict(**kw)
        G.write_once(self.dir / G.VERDICT_NAME, v)
        return v

    def census(self, stage=None, provenance=None, verdict_path=None):
        return G.census(self.dir, PLAN, verdict_path, self.fr1, stage,
                        provenance=provenance or (lambda top, rec, row, stage: []))

    def stamp(self):
        """What a supply --submit records: each supply or extension launch record names the yield verdict and the
        yield census by SHA-256 (launch_fr1b_aws.stage_inputs). A stand-in cells_yield.json is written when there is
        none: the census only hashes it."""
        cy = self.dir / "cells_yield.json"
        if not cy.exists():
            cy.write_text('{"schema": "stand-in"}\n', encoding="ascii")
        vs = hashlib.sha256((self.dir / G.VERDICT_NAME).read_bytes()).hexdigest()
        cs = hashlib.sha256(cy.read_bytes()).hexdigest()
        recs = json.loads((self.dir / "launches.json").read_text(encoding="ascii"))
        for r in recs:
            if r["stage"] != "yield":
                r.update(verdict_sha256=vs, cells_yield_sha256=cs, cells_supply_sha256=None)
        (self.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
        return recs


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    """The stand-in launch_fr1b_aws: stage_closed(stage) returns fake.closed.get(stage, (True, ...)); blob() gives
    the working-tree plan.json at every commit and, at HEAD, the DEVIATIONS.md the gate reads (G.DEVIATIONS_FILE)
    when there is one and the gate's own file (read-only git is never run here); same_as_commit() finds every file
    equal to its blob,
    import_closure() gives CLOSURE and e1b_identity_problems() finds nothing, unless a test sets them. The names of the
    files guards() compares are the real launcher's, parsed from its source. Its __file__ is the real launcher's, the
    file the gate requires it to come from. Tree sets the four record paths."""
    mod = types.ModuleType("launch_fr1b_aws")
    mod.__file__ = str(LAUNCHER_FILE)
    mod.calls, mod.closed = [], {}
    mod.LAUNCHES = mod.INSTANCE_HOURS = mod.SUBMITS = mod.RUNS_DIR = None
    for attr, v in LAUNCHER_NAMES.items():
        setattr(mod, attr, v)

    def stage_closed(stage):
        mod.calls.append(stage)
        return mod.closed.get(stage, (True, "test stand-in: closed"))
    mod.stage_closed = stage_closed

    def blob(rev, path):
        if path == G.PLAN_PATH:
            return PLAN.read_bytes()
        if path == G.DEVIATIONS_PATH and rev == "HEAD" and Path(G.DEVIATIONS_FILE).is_file():
            return Path(G.DEVIATIONS_FILE).read_bytes()             # committed as read
        if path == G.SELF_PATH and rev == "HEAD":
            return Path(G.SELF_FILE).read_bytes()                   # the gate, committed as read (GR5-2)
        return None
    mod.blob = blob
    mod.same_as_commit = lambda path, rev: None
    mod.import_closure = lambda rev, template=None: list(CLOSURE)
    mod.e1b_identity_problems = lambda sha: []
    monkeypatch.setitem(sys.modules, "launch_fr1b_aws", mod)
    return mod


def real_launcher(monkeypatch, runs_dir):
    """The real launch_fr1b_aws, loaded from its file and put in sys.modules in place of the stand-in. Its git, AWS
    and process calls fail the test if reached: _git, aws, s3, check_caller and its subprocess. Every runs/fr1b path
    it holds points into runs_dir, a temporary folder."""
    monkeypatch.setattr(sys, "path", list(sys.path))          # the launcher puts its folders on sys.path
    spec = importlib.util.spec_from_file_location("launch_fr1b_aws", LAUNCHER_FILE)
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)

    def never(*a, **kw):
        pytest.fail("the real launcher made a git, AWS or process call: %r" % (a[:3],))
    for name in ("_git", "aws", "s3", "check_caller"):
        monkeypatch.setattr(L, name, never)
    monkeypatch.setattr(L, "subprocess", types.SimpleNamespace(run=never, Popen=never, check_output=never,
                                                               check_call=never, call=never))
    d = Path(runs_dir)
    for attr, p in (("RUNS_DIR", d), ("LAUNCHES", d / "launches.json"), ("INSTANCE_HOURS", d / "instance_hours.json"),
                    ("HOURS_SOURCE", d / "instance_hours_source.json"), ("LOCK", d / "launch.lock"),
                    ("SUBMITS", d / "submits.json"), ("VERDICT", d / G.VERDICT_NAME),
                    ("CELLS_YIELD", d / "cells_yield.json"), ("CELLS_SUPPLY", d / "cells_supply.json")):
        assert hasattr(L, attr), attr
        monkeypatch.setattr(L, attr, p)
    monkeypatch.setitem(sys.modules, "launch_fr1b_aws", L)
    return L


# PRESPEC.md section 9's five FR-1b rows, which the freeze fills: keyword of frozen_prespec -> (path, working-tree file)
SECTION9_FR1B = {"gates_sha": (G.GATES_PATH, FR1B / "GATES.md"), "plan_sha": (G.PLAN_PATH, PLAN),
                 "gate_sha": (G.SELF_PATH, FR1B / "yield_gate.py"), "launcher_sha": (G.LAUNCHER_PATH, LAUNCHER_FILE),
                 "job_sha": (G.JOB_PATH, FR1B / "fr1b_job.py")}


def frozen_prespec(path, **shas):
    """PRESPEC.md as the freeze leaves it: section 9's rows for GATES.md, plan.json, yield_gate.py, launch_fr1b_aws.py
    and fr1b_job.py hold those working-tree files' LF SHA-256, or the value given by keyword (gates_sha, plan_sha,
    gate_sha, launcher_sha, job_sha). Every other byte is the working-tree file's."""
    assert set(shas) <= set(SECTION9_FR1B), shas
    text = (FR1B / "PRESPEC.md").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    for kw, (rel, f) in SECTION9_FR1B.items():
        sha = shas.get(kw) or lf_sha(f)
        row = re.compile(r"(?m)^(\| %s\b[^|\n]*\| )([^|\n]*?)( \|)" % re.escape(rel))
        text, n = row.subn(lambda m: m.group(1) + sha + m.group(3), text)
        assert n == 1, rel
    path.write_bytes(text.encode("utf-8"))
    return path


def refreeze(mp, tmp_path, name="refrozen", **shas):
    """A synthetic freeze with section 9's values changed (frozen_prespec's keywords): PRESPEC.md and a PRESPEC.sha256
    binding it, set on the gate through mp."""
    mp.setattr(G, "PRESPEC_FILE", frozen_prespec(tmp_path / (name + ".md"), **shas))
    mp.setattr(G, "PRESPEC_SHA_FILE", prespec_sha_file(tmp_path / (name + ".sha256")))


def prespec_sha_file(path, sha=None, name="PRESPEC.md"):
    """A PRESPEC.sha256 in FR-1's format, binding the PRESPEC.md the gate reads (G.PRESPEC_FILE) unless sha is
    given."""
    sha = sha or lf_sha(G.PRESPEC_FILE)
    path.write_text("# synthetic, for the CPU tests\n%s  %s  2026-12-13T00:00:00Z\n" % (sha, name), encoding="ascii")
    return path


@pytest.fixture(autouse=True)
def frozen(tmp_path, monkeypatch):
    """The gate runs only on a frozen pre-spec. Until the main session freezes the real one, each test gets a
    synthetic freeze: the working-tree PRESPEC.md with section 9's five FR-1b rows filled, and a PRESPEC.sha256
    binding it, written 2026-12-13T00:00:00Z. DEVIATIONS.md is a temporary file, absent until a test writes it."""
    monkeypatch.setattr(G, "PRESPEC_FILE", frozen_prespec(tmp_path / "PRESPEC.md"))
    monkeypatch.setattr(G, "PRESPEC_SHA_FILE", prespec_sha_file(tmp_path / "PRESPEC.sha256"))
    monkeypatch.setattr(G, "DEVIATIONS_FILE", tmp_path / "DEVIATIONS.md")


def run_of(v, cond, task, seed, arm="judgegate"):
    return next(r for r in v["runs"] if r["run_id"] == rid(cond, task, seed, arm))


# ------------------------------------------------------------------------------------------
# Y1: each decision branch, rules 1 to 5, and the tie rule (end to end)
def test_y1_rule5_the_only_passing_condition_is_supplied(tmp_path, fake):
    v = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3)).verdict()
    c = v["conditions"]
    assert (c["I1"]["S_c"], c["I1"]["Y_c"], c["I1"]["d"], c["I1"]["state"]) == (9, 3, True, "pass")
    assert (c["I2"]["S_c"], c["I2"]["Y_c"], c["I2"]["state"]) == (9, 0, "fail")
    assert v["decision"] == "SUPPLY" and v["supplied_condition"] == "I1" and v["reason"].startswith("rule 5")
    assert fake.calls == ["yield"]


def test_y1_rule5_the_larger_share_wins(tmp_path, fake):
    v = Tree(tmp_path, fake, yield_rows(), with_ld(with_ld({}, "I1", 5), "I2", 4)).verdict()
    assert [v["conditions"][c]["state"] for c in ("I1", "I2")] == ["pass", "pass"]
    assert v["decision"] == "SUPPLY" and v["supplied_condition"] == "I1" and "larger" in v["reason"]


def test_y1_rule5_a_tie_goes_to_i2(tmp_path, fake):
    v = Tree(tmp_path, fake, yield_rows(), with_ld(with_ld({}, "I1", 3), "I2", 3)).verdict()
    assert v["conditions"]["I1"]["Y_c"] == v["conditions"]["I2"]["Y_c"] == 3
    assert v["decision"] == "SUPPLY" and v["supplied_condition"] == "I2" and "tie" in v["reason"]


def test_y1_rule4_no_condition_passes_is_stop(tmp_path, fake):
    v = Tree(tmp_path, fake, yield_rows(), with_ld(with_ld({}, "I1", 2), "I2", 1)).verdict()
    assert [v["conditions"][c]["state"] for c in ("I1", "I2")] == ["fail", "fail"]
    assert v["decision"] == "STOP" and v["supplied_condition"] is None and v["reason"].startswith("rule 4")


def test_y1_rule4_cost_gate_d_false_fails_a_condition(tmp_path, fake):
    spec = with_ld({}, "I1", 4)
    for task, seed in UNITS:
        r = rid("I1", task, seed)
        spec[r] = dict(spec.get(r, {}), hours=2.0)
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    g = v["conditions"]["I1"]
    assert g["Y_c"] == 4 and g["d"] is False and g["state"] == "fail" and abs(g["mean_hours"] - 2.0) < 1e-9
    assert v["decision"] == "STOP"


def test_y1_rule1_a_build_failure_asks_even_beside_a_pass(tmp_path, fake):
    ab = make_result("judgegate", "is_prime", 702, "yield", "I2", series(), n_rows=101, status="aborted",
                     abort="SystemExit: FR1 STOP at log step 100: the parameter-group learning rate 7.5e-07 is not "
                           "the schedule's 1.5e-05")
    spec = with_ld({}, "I1", 4)
    spec[rid("I2", "is_prime", 702)] = {"result": ab, "rc": 1, "last": 100}
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    r = run_of(v, "I2", "is_prime", 702)
    assert r["class"] == "build_failure" and r["cell"] == "excluded" and r["abort"] == "lr-check"
    assert v["conditions"]["I1"]["state"] == "pass"
    assert v["decision"] == "STOP AND ASK" and v["supplied_condition"] is None and v["reason"].startswith("rule 1")


def test_y1_rule2_both_conditions_unscored_asks(tmp_path, fake):
    spec = {J.run_id(*row): {"result": None, "rc": 1, "last": 60, "hours": 0.3} for _, row in yield_rows()}
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    assert all(r["class"] == "not_run" for r in v["runs"])
    assert [v["conditions"][c]["state"] for c in ("I1", "I2")] == ["unscored", "unscored"]
    assert v["decision"] == "STOP AND ASK" and v["reason"].startswith("rule 2")


def test_y1_rule3_no_pass_and_one_unscored_asks(tmp_path, fake):
    spec = {rid("I1", t, s): {"launched": False} for t, s in UNITS[:4]}     # I1: 5 scored, below 6
    v = Tree(tmp_path, fake, yield_rows(), with_ld(spec, "I2", 1)).verdict()
    assert v["conditions"]["I1"]["S_c"] == 5 and v["conditions"]["I1"]["state"] == "unscored"
    assert v["conditions"]["I2"]["state"] == "fail"
    assert v["decision"] == "STOP AND ASK" and v["reason"].startswith("rule 3") and "I1" in v["reason"]


def test_y1_rule3_no_pass_and_one_unmeasured_asks(tmp_path, fake):
    spec = with_ld({}, "I1", 3)
    for task, seed in UNITS:                      # bound hours: 3.75 h above the line, 1.3 h below it
        r = rid("I1", task, seed)
        spec[r] = dict(spec.get(r, {}), hours=3.75, source="bound", lower=1.3)
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    g = v["conditions"]["I1"]
    assert g["d"] is None and g["state"] == "unmeasured" and run_of(v, "I1", "is_prime", 701)["hours_source"] == "bound"
    assert v["decision"] == "STOP AND ASK" and v["reason"].startswith("rule 3")


def test_y1_a_pass_beside_an_unscored_condition_is_supplied(tmp_path, fake):
    spec = {rid("I2", t, s): {"launched": False} for t, s in UNITS[:5]}
    v = Tree(tmp_path, fake, yield_rows(), with_ld(spec, "I1", 3)).verdict()
    assert v["conditions"]["I2"]["state"] == "unscored" and v["conditions"]["I1"]["state"] == "pass"
    assert v["decision"] == "SUPPLY" and v["supplied_condition"] == "I1"


def test_y1_a_listed_ld_file_that_is_gone_refuses(tmp_path, fake, monkeypatch):
    """I1 at 4/9 LD and I2 at 3/9 give SUPPLY at I1. With one listed I1 LD file deleted, a gate that let the run fall
    to (c1) would give SUPPLY at I2 and launch the other condition's rows. The gate refuses and writes nothing."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    t = Tree(tmp_path, fake, yield_rows(), with_ld(with_ld({}, "I1", 4), "I2", 3))
    gone = t.dir / "yield" / (rid("I1", "count_vowels", 700) + ".json")
    assert gone.name in G.read_manifest(t.dir / "yield" / "MANIFEST.sha256")
    gone.unlink()
    with pytest.raises(SystemExit, match=re.escape("%s is listed in yield/MANIFEST.sha256 but is not on disk"
                                                   % gone.name)):
        G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN])
    assert not (t.dir / G.VERDICT_NAME).exists()


@pytest.mark.parametrize("cond,task,seed,rc,last,s3", [
    ("I1", "count_vowels", 700, 0, 399, "present"),      # GR-13: S3 holds it, --collect didn't fetch it
    ("I1", "count_vowels", 700, 0, 399, None),           # a status copy that doesn't say
    ("I2", "is_prime", 702, 1, 100, "present"),          # an lr-check abort left uncollected: rule 1 couldn't fire
])
def test_y1_an_uncollected_result_file_refuses(tmp_path, fake, monkeypatch, cond, task, seed, rc, last, s3):
    """GR-13. I1 at 4/9 LD and I2 at 3/9 give SUPPLY at I1. A run whose result file was never collected, and whose
    status copy doesn't record that S3 held none, would fall to (c1) as 'no readable result file': with an I1 LD run,
    SUPPLY moves to I2. The job writes result.json before its exit and the user data uploads it before the final
    status, so this is an input gap. The gate refuses and writes nothing."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    r = rid(cond, task, seed)
    spec = with_ld(with_ld({}, "I1", 4), "I2", 3)
    spec[r] = {"result": None, "rc": rc, "last": last, "s3": s3}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    want = ("%s (rc %r) has no result file in yield/, and its status copy doesn't record s3_result_json 'absent' "
            "(it holds %r): run --collect again" % (r, rc, s3))
    with pytest.raises(SystemExit, match=re.escape(want)):
        G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN])
    assert not (t.dir / G.VERDICT_NAME).exists()


def accept_row(run_id, when="2026-12-20", why="its upload failed (boot.log says so); no FR-1b result was read"):
    """An ACCEPT_ABSENT row of DEVIATIONS.md (X3, the main session's decision 3 of 2026-12-13)."""
    return "ACCEPT_ABSENT %s %s %s" % (run_id, when, why)


def deviations(*lines):
    """The DEVIATIONS.md the gate reads (a temporary file) with a header and these lines, LF on every platform (bytes,
    so a CRLF blob at HEAD is a real difference of line endings)."""
    G.DEVIATIONS_FILE.write_bytes(("# FR-1b deviations\n\n" + "".join(ln + "\n" for ln in lines)).encode("utf-8"))
    assert b"\r" not in G.DEVIATIONS_FILE.read_bytes()
    return G.DEVIATIONS_FILE


def x3_why(run_id, *cases, stage="yield"):
    """The start of the X3 refusal for run_id, its status copy showing cases."""
    return "%s (stage %s) has a failed upload: its status copy records %s." % (run_id, stage, " and ".join(cases))


def no_class(mp):
    """Decision (h) of 2026-12-18: the failed-upload check opens each result file whose status copy records
    "s3_result_json": "present", through screen_read.load, to see whether load reads it. So a failed-upload refusal
    comes before any result value is used for a class, not before any result file is opened. score_rows, run_gates
    and screen_read's summarize and field fail the test if reached; load may run, for that read only."""
    def never(*a, **kw):
        pytest.fail("a result value was used for a class before the refusal")
    for mod, name in ((G, "score_rows"), (G, "run_gates"), (G.S, "summarize"), (G.S, "field")):
        mp.setattr(mod, name, never)


LOG_ABSENT, RESULT_ABSENT = "s3_job_log 'absent' with rc %r", "s3_result_json 'absent' with rc %r"
LOG_INTERRUPTED = "s3_job_log 'absent' with rc 'interrupted' and step %d"     # the main session's widening, 2026-12-18


def log_absent(rc, step=399):
    """absent_cases' words for "s3_job_log": "absent" at rc (and, for "interrupted", at an integer step)."""
    return LOG_INTERRUPTED % step if rc == "interrupted" else LOG_ABSENT % rc


def test_x3_a_failed_result_upload_at_rc_0_refuses_without_a_row(tmp_path, fake, monkeypatch):
    """X3, the main session's decision 3. I1 at 4/9 LD and I2 at 3/9 give SUPPLY at I1. One I1 LD run exited 0, but
    its status copy records "s3_result_json": "absent". The job writes result.json before it exits 0, so the upload
    failed. Classed as before, the run is scored, fails (c1) and leaves Y_c, and the tie at 3/9 would move SUPPLY to
    I2 unseen. Without an ACCEPT_ABSENT row the gate refuses before any result value is used for a class and writes
    nothing. With the row it classes the run as before and records the row under "accepted_absent"."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I1", "count_vowels", 700)
    spec = with_ld(with_ld({}, "I1", 4), "I2", 3)
    spec[r] = {"result": None, "rc": 0, "last": 399, "s3": "absent"}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, RESULT_ABSENT % 0))):
            G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I1", "count_vowels", 700)
    assert (o["class"], o["cell"], o["health"]["c1"], o["c4_reason"]) == ("scored", "excluded", False,
                                                                         "no readable result file")
    assert (v["conditions"]["I1"]["Y_c"], v["conditions"]["I2"]["Y_c"]) == (3, 3)
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I2")
    assert v[G.ACCEPT_KEY] == [row] and G.DEVIATION_KEY not in v
    assert v["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(G.DEVIATIONS_FILE)


def test_a_result_file_its_status_copy_says_s3_never_held_refuses(tmp_path, fake, monkeypatch):
    """A result file on disk whose status copy records "s3_result_json": "absent" refuses: at rc 1, which needs no
    ACCEPT_ABSENT row, and at rc 0 under such a row, which doesn't let the file through."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    keep = rid("I1", "is_prime", 700)
    for rc in (1, 0):
        spec = only(yield_rows(), (keep,))
        spec[keep] = {"s3": "absent", "rc": rc}
        t = Tree(tmp_path / str(rc), fake, yield_rows(), spec)
        if rc == 0:
            deviations(accept_row(keep))
        with pytest.raises(SystemExit, match=re.escape("%s.json is on disk, but its status copy records "
                                                       "s3_result_json 'absent'" % keep)):
            t.verdict()


@pytest.mark.parametrize("how", ["deleted", "never collected", "status copy says nothing"])
def test_y1_a_missing_job_log_refuses(tmp_path, fake, monkeypatch, how):
    """GR-20, the reviewer's probe. I1 at 3/9 LD gives SUPPLY at I1. A launched run's job.log that isn't on disk
    gives it no STEP line, so it would be class not_run: I1 would fall to S_c 8 and Y_c 2, and the tree would write
    STOP. The run here is an I1 LD run with rc 0, STEP 399 and its result file on disk and listed. The user data
    uploads job.log before the final status, so a missing log is an input gap unless the status copy records that S3
    never held one. The gate refuses and writes nothing."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    r = rid("I1", "count_vowels", 700)
    spec = with_ld({}, "I1", 3)
    held = {"deleted": "present", "never collected": "present", "status copy says nothing": None}[how]
    if how != "deleted":
        spec[r] = dict(spec[r], log=False, s3_log=held)
    t = Tree(tmp_path, fake, yield_rows(), spec)
    if how == "deleted":
        (t.dir / "yield" / "logs" / (r + ".log")).unlink()
    assert t.dir.joinpath("yield", r + ".json").is_file() and (r + ".json") in G.read_manifest(
        t.dir / "yield" / "MANIFEST.sha256")
    with pytest.raises(SystemExit) as ei:
        G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN])
    msg = str(ei.value)
    assert ("%s (rc 0) has no job.log in yield/logs/, and its status copy doesn't record s3_job_log 'absent' (it "
            "holds %r): run --collect again" % (r, held)) in msg
    if how == "deleted":                                       # its manifest line names it too
        assert "logs/%s.log is listed in yield/MANIFEST.sha256 but is not on disk" % r in msg
    assert not (t.dir / G.VERDICT_NAME).exists()


def test_x3_a_failed_job_log_upload_cant_turn_supply_into_stop_unseen(tmp_path, fake, monkeypatch):
    """X3, the critic's case. I1 at 3/9 LD gives SUPPLY at I1. One I1 LD run exited 0, but its status copy records
    "s3_job_log": "absent". The user data uploads job.log once the job has exited, so the upload failed. Classed as
    before, the run has no STEP line and is not run: I1 falls to S_c 8 and Y_c 2, and the tree would write STOP.
    Without an ACCEPT_ABSENT row the verdict refuses before any result value is used for a class and writes nothing.
    With the row it writes STOP, the run classed as before, and records the row; the census records it too."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I1", "count_vowels", 700)
    spec = with_ld({}, "I1", 3)
    spec[r] = dict(spec[r], log=False)                         # Tree records s3_job_log "absent", rc 0
    t = Tree(tmp_path, fake, yield_rows(), spec)
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, LOG_ABSENT % 0))):
            G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I1", "count_vowels", 700)
    assert (o["class"], o["max_step"], o["cell"]) == ("not_run", None, "excluded")
    assert (v["conditions"]["I1"]["S_c"], v["conditions"]["I1"]["Y_c"]) == (8, 2)
    assert (v["decision"], v["supplied_condition"]) == ("STOP", None) and v[G.ACCEPT_KEY] == [row]
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and tuple(c) == G.CENSUS_KEYS + (G.ACCEPT_KEY,)
    assert c["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(G.DEVIATIONS_FILE)


def test_x3_an_interrupted_run_whose_job_log_put_failed_cant_flip_d_unseen(tmp_path, fake, monkeypatch):
    """XL6-1, the main session's widening of 2026-12-18. I1 has 3/9 LD, and its twins ran 1.85 h each but one, which
    finish() interrupted at STEP 250 after 0.5 h. With its job.log in S3 that run is scored and excluded (rc
    "interrupted" fails (c1)), the mean is 1.7 h, (d) holds and I1 is SUPPLY. Its status copy keeps the integer step
    250, so finish() had a job.log to put. When that put failed ("s3_job_log": "absent"), classing the run as before
    makes it not run: the mean over the 8 scored twins is 1.85 h, (d) fails, and the tree would write STOP. Without
    an ACCEPT_ABSENT row the verdict and the census refuse before any result value is used for a class and write
    nothing. With the row the verdict writes STOP, the run classed as before, and the verdict and the census record the
    row under "accepted_absent"."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I1", "count_vowels", 702)                         # not one of I1's 3 LD units

    def tree(where, log):
        spec = with_ld({}, "I1", 3)
        for task, seed in UNITS:
            x = rid("I1", task, seed)
            spec[x] = dict(spec.get(x, {}), hours=1.85)
        spec[r] = {"rc": "interrupted", "last": 250, "result": None, "hours": 0.5, "log": log}
        return Tree(tmp_path / where, fake, yield_rows(), spec)
    seen = tree("seen", True).verdict()                       # the job.log in S3: the run counts
    assert run_of(seen, "I1", "count_vowels", 702)["class"] == "scored"
    assert (seen["conditions"]["I1"]["S_c"], seen["conditions"]["I1"]["d"]) == (9, True)
    assert (seen["decision"], seen["supplied_condition"]) == ("SUPPLY", "I1") and G.ACCEPT_KEY not in seen
    t = tree("failed_put", False)
    st = json.loads((t.dir / "yield" / "status" / (r + ".json")).read_text(encoding="ascii"))
    assert (st["rc"], st["step"], st[G.S3_LOG_KEY]) == ("interrupted", 250, "absent")
    assert G.absent_cases(st) == [LOG_INTERRUPTED % 250]
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, LOG_INTERRUPTED % 250))):
            G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I1", "count_vowels", 702)
    assert (o["class"], o["max_step"], o["cell"]) == ("not_run", None, "excluded")
    i1 = v["conditions"]["I1"]
    assert (i1["S_c"], i1["Y_c"], i1["d"], i1["state"]) == (8, 3, False, "fail")
    assert (v["decision"], v["supplied_condition"]) == ("STOP", None) and v[G.ACCEPT_KEY] == [row]
    assert v["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(G.DEVIATIONS_FILE)
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and tuple(c) == G.CENSUS_KEYS + (G.ACCEPT_KEY,)
    assert next(x for x in c["runs"] if x["run_id"] == r)["class"] == "not_run"
    deviations()                                               # the row gone: the census refuses too
    with pytest.raises(SystemExit) as ei:
        t.census()
    assert x3_why(r, LOG_INTERRUPTED % 250) in str(ei.value)
    assert not (t.dir / "cells_yield.json").exists()


def test_a_job_log_its_status_copy_says_s3_never_held_refuses(tmp_path, fake, monkeypatch):
    """A job.log on disk whose status copy records "s3_job_log": "absent" refuses: at rc "interrupted" with a null
    step, which needs no ACCEPT_ABSENT row, and at rc 0 under such a row, which doesn't let the log through."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    keep = rid("I1", "is_prime", 700)
    for rc in ("interrupted", 0):
        spec = only(yield_rows(), (keep,))
        spec[keep] = {"s3_log": "absent", "rc": rc, "last": None if rc == "interrupted" else 399}
        t = Tree(tmp_path / str(rc), fake, yield_rows(), spec)
        if rc == 0:
            deviations(accept_row(keep))
        with pytest.raises(SystemExit) as ei:
            t.verdict()
        assert "%s.log is on disk, but its status copy records s3_job_log 'absent'" % keep in str(ei.value)
        assert "has a failed upload" not in str(ei.value)     # rc 0 has its row; a null step is no X3 case


def test_logs_and_status_copies_are_checked_against_the_manifest(tmp_path, fake):
    """GR-20. MANIFEST.sha256 lists each collected job.log and status copy by its name relative to the stage folder.
    A log or status copy changed after --collect wrote the manifest refuses, so an edited rc can't change (c1); so
    does a listed one that is gone, and one of a run with no launch record. A listed boot.log at its SHA-256 is
    accepted. The census checks the same."""
    keep, other = rid("I1", "is_prime", 700), rid("I2", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    t.write_verdict()                                           # rule 2: STOP AND ASK
    sdir = t.dir / "yield"
    log, st = sdir / "logs" / (keep + ".log"), sdir / "status" / (keep + ".json")
    keep_log, keep_st = log.read_bytes(), st.read_bytes()
    for p, name, data in ((log, "logs/%s.log" % keep, keep_log + b"STEP 400\n"),
                          (st, "status/%s.json" % keep, keep_st.replace(b'"rc": 0', b'"rc": 1'))):
        assert data != p.read_bytes()
        p.write_bytes(data)
        for run in (t.verdict, t.census):
            with pytest.raises(SystemExit, match=re.escape("%s is not in yield/MANIFEST.sha256 with this SHA-256"
                                                           % name)):
                run()
    log.write_bytes(keep_log)
    st.write_bytes(keep_st)
    st.unlink()
    for run in (t.verdict, t.census):
        with pytest.raises(SystemExit, match=re.escape("status/%s.json is listed in yield/MANIFEST.sha256 but is not "
                                                       "on disk" % keep)):
            run()
    st.write_bytes(keep_st)
    for p, what in ((sdir / "logs" / (other + ".log"), "a job.log (logs/%s.log)" % other),
                    (sdir / "status" / (other + ".json"), "a status copy (status/%s.json)" % other)):
        p.write_text("STEP 1\n", encoding="ascii")
        t.relist("yield", "%s/%s" % (p.parent.name, p.name))
        with pytest.raises(SystemExit, match=re.escape("%s has %s but no launch record" % (other, what))):
            t.verdict()
        p.unlink()
        t.relist("yield", "%s/%s" % (p.parent.name, p.name))
    boot = sdir / "logs" / (keep + ".boot.log")
    boot.write_text("cloud-init done\n", encoding="ascii")
    t.relist("yield", "logs/" + boot.name)
    assert t.verdict()["decision"] == "STOP AND ASK"            # a listed boot.log at its SHA-256 is accepted
    boot.write_text("cloud-init done twice\n", encoding="ascii")
    with pytest.raises(SystemExit, match=re.escape("logs/%s is not in yield/MANIFEST.sha256 with this SHA-256"
                                                   % boot.name)):
        t.verdict()
    assert not (t.dir / "cells_yield.json").exists()


@pytest.mark.parametrize("what", ["GATES.md", "yield_gate.py", "E1b's job"])
def test_y1_a_repository_change_after_launch_refuses_rather_than_stop(tmp_path, fake, monkeypatch, what):
    """GR-15. I1 at 3/9 LD gives SUPPLY at I1. GATES.md or this gate edited after the launch commit, or a job there
    that isn't E1b's, is a property of the repository. As a per-run (c4) reason it excluded all 18 runs, so S_c stayed
    9, Y_c fell to 0 and rule 4 wrote STOP once. The verdict and the census refuse before any result file is read,
    checking each launch commit once, and write nothing."""
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3))
    v = t.write_verdict()                                        # no change yet: SUPPLY at I1
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1")
    kept = (t.dir / G.VERDICT_NAME).read_bytes()
    (t.dir / G.VERDICT_NAME).unlink()
    asked = []
    if what == "E1b's job":
        fake.e1b_identity_problems = lambda sha: asked.append(sha) or ["the job's PEP 723 header differs from E1b's"]
        want = "at 000000000000, which launch record %s names: the job's PEP 723 header differs from E1b's"
    else:
        path = G.GATES_PATH if what == "GATES.md" else G.SELF_PATH
        fake.same_as_commit = lambda p, rev: ((asked.append(p) or "differs from its blob at %s" % rev[:12])
                                              if p == path else None)
        want = "%s against launch record %%s's git_commit: differs from its blob at 000000000000" % path
    want %= json.loads((t.dir / "launches.json").read_text(encoding="ascii"))[0]["run_id"]
    monkeypatch.setattr(G.S, "load", lambda p: pytest.fail("a result file was read: %s" % p))
    with pytest.raises(SystemExit, match=re.escape(want)):
        G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN])
    assert len(asked) == 1                                       # 18 records, one commit: checked once
    assert not (t.dir / G.VERDICT_NAME).exists()
    (t.dir / G.VERDICT_NAME).write_bytes(kept)
    asked.clear()
    with pytest.raises(SystemExit, match=re.escape(want)):
        t.census()
    assert len(asked) == 1 and not (t.dir / "cells_yield.json").exists()


def _objs(cond, scored, ld, hours=1.2, lower=None, not_run=0, nr_hours=None, broad=0):
    out = []
    for i in range(scored):
        cell = "LD" if i < ld else "PS"
        out.append({"run_id": "%s-%d" % (cond, i), "stage": "yield", "condition": cond, "arm": "judgegate",
                    "class": "scored", "cell": cell,
                    "subtype": ("broad" if i < broad else "format-type") if cell == "LD" else None,
                    "hours": hours, "hours_lower": hours if lower is None else lower})
    for i in range(not_run):
        out.append({"run_id": "%s-nr%d" % (cond, i), "stage": "yield", "condition": cond, "arm": "judgegate",
                    "class": "not_run", "cell": "excluded", "subtype": None, "hours": nr_hours,
                    "hours_lower": nr_hours})
    return out


@pytest.mark.parametrize("i1,i2,bf,want", [
    (dict(scored=9, ld=3), dict(scored=9, ld=0), False, ("SUPPLY", "I1")),
    (dict(scored=9, ld=3), dict(scored=9, ld=3), False, ("SUPPLY", "I2")),               # tie at 3/9
    (dict(scored=6, ld=3), dict(scored=8, ld=4), False, ("SUPPLY", "I2")),               # tie at 1/2, unequal S_c
    (dict(scored=8, ld=4), dict(scored=7, ld=3), False, ("SUPPLY", "I1")),               # 4/8 > 3/7
    (dict(scored=9, ld=3), dict(scored=6, ld=3), False, ("SUPPLY", "I2")),               # 3/6 > 3/9
    # GR-21: the share and the raw Y_c disagree, in both directions. Raw Y_c would give the other condition.
    (dict(scored=6, ld=3), dict(scored=9, ld=4), False, ("SUPPLY", "I1")),               # 3/6 > 4/9, though 3 < 4
    (dict(scored=9, ld=4), dict(scored=6, ld=3), False, ("SUPPLY", "I2")),               # 3/6 > 4/9, though 3 < 4
    (dict(scored=9, ld=9), dict(scored=9, ld=9), True, ("STOP AND ASK", None)),          # rule 1 first
    (dict(scored=5, ld=5), dict(scored=0, ld=0, not_run=9), False, ("STOP AND ASK", None)),   # rule 2
    (dict(scored=9, ld=2), dict(scored=5, ld=5), False, ("STOP AND ASK", None)),         # rule 3, unscored
    (dict(scored=9, ld=2), dict(scored=9, ld=3, hours=3.75, lower=1.0), False, ("STOP AND ASK", None)),  # unmeasured
    (dict(scored=9, ld=2), dict(scored=9, ld=3, hours=2.5, lower=2.0), False, ("STOP", None)),  # (d) False
    (dict(scored=9, ld=2), dict(scored=9, ld=2), False, ("STOP", None)),
    (dict(scored=9, ld=3), dict(scored=5, ld=5), False, ("SUPPLY", "I1")),               # a pass beats unscored
])
def test_y1_decide_table(i1, i2, bf, want):
    objs = _objs("I1", **i1) + _objs("I2", **i2)
    if bf:
        objs.append({"run_id": "bf", "stage": "yield", "condition": "I1", "arm": "judgegate", "class": "build_failure",
                     "cell": "excluded", "subtype": None, "hours": None, "hours_lower": None})
    assert G.decide(objs, G.condition_verdicts(objs))[:2] == want


def test_y1_rule5_the_share_wins_where_the_raw_count_would_not(tmp_path, fake):
    """GR-21, end to end. I1 has 3 LD of 6 scored (its last three units never launched), I2 has 4 LD of 9. Both
    pass. Rule 5 names the larger Y_c / S_c, 1/2 against 4/9, so c* is I1. The larger raw Y_c would give I2."""
    spec = {rid("I1", t, s): {"launched": False} for t, s in UNITS[6:]}
    v = Tree(tmp_path, fake, yield_rows(), with_ld(with_ld(spec, "I1", 3), "I2", 4)).verdict()
    c = v["conditions"]
    assert (c["I1"]["S_c"], c["I1"]["Y_c"], c["I1"]["state"]) == (6, 3, "pass")
    assert (c["I2"]["S_c"], c["I2"]["Y_c"], c["I2"]["state"]) == (9, 4, "pass")
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1") and "larger Y_c / S_c" in v["reason"]


def test_y1_class_iii_at_step_100_and_101(tmp_path, fake):
    """GR-22. PRESPEC section 4 (iii): a run whose largest STEP index is below 101 is not run. Neither run here is an
    lr-check abort. Largest STEP 100 is not_run; largest STEP 101 is scored (and fails (c1), since it stopped)."""
    a, b = rid("I1", "count_vowels", 700), rid("I1", "is_prime", 700)
    spec = only(yield_rows(), (a, b))

    def oom(task, n_rows):
        return make_result("judgegate", task, 700, "yield", "I1", series(), n_rows=n_rows, status="aborted",
                           abort="OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB")
    spec[a] = {"result": oom("count_vowels", 101), "rc": 1, "last": 100}
    spec[b] = {"result": oom("is_prime", 102), "rc": 1, "last": 101}
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    ra, rb = run_of(v, "I1", "count_vowels", 700), run_of(v, "I1", "is_prime", 700)
    assert ra["abort"] not in ("lr-check", "lr-check-setup") and rb["abort"] not in ("lr-check", "lr-check-setup")
    assert (ra["class"], ra["max_step"], ra["cell"]) == ("not_run", 100, "excluded")
    assert ra["excluded_reason"].startswith("not run: never logged row 101")
    assert (rb["class"], rb["max_step"], rb["cell"], rb["health"]["c1"]) == ("scored", 101, "excluded", False)
    assert v["conditions"]["I1"]["S_c"] == 1


@pytest.mark.parametrize("hours,lower,d,state", [
    (1.8, 1.8, True, "pass"),               # upper mean exactly 1.8 h: (d) is true "at most 1.8 h"
    (2.5, 1.8, None, "unmeasured"),         # lower mean exactly 1.8 h, upper above it: not "above 1.8 h"
    (2.5, 1.8 + 1e-6, False, "fail"),       # lower mean just above 1.8 h
])
def test_y1_d_at_the_1_8_h_line(hours, lower, d, state):
    """GR-22. PRESPEC section 5: (d) is true when the upper mean is at most 1.8 h, false when the lower mean is above
    1.8 h, else null. Six scored runs make each mean exactly the value given, so the line itself is tested."""
    g = G.condition_verdicts(_objs("I1", scored=6, ld=3, hours=hours, lower=lower))["I1"]
    assert g["mean_hours"] == hours and g["mean_hours_lower"] == lower
    assert g["d"] is d and g["state"] == state


def test_y1_d_counts_scored_runs_only():
    """Three LD runs at 2.4 h and six runs lost before the spike at 0.2 h: (d) is False on 2.4 h, not True on the
    0.93 h mean of all nine."""
    objs = _objs("I1", scored=6, ld=3, hours=2.4) + _objs("I1", scored=0, ld=0, not_run=3, nr_hours=0.2)
    g = G.condition_verdicts(objs)["I1"]
    assert g["S_c"] == 6 and abs(g["mean_hours"] - 2.4) < 1e-9 and g["d"] is False and g["state"] == "fail"


# ------------------------------------------------------------------------------------------
# Y2: the cell rule
def test_y2_twin_cells(tmp_path, fake):
    lost = make_result("judgegate", "second_largest", 701, "yield", "I1", series(), n_rows=81, status="aborted",
                       abort="OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB")
    ab = make_result("judgegate", "second_largest", 702, "yield", "I1", series(), n_rows=1, status="aborted",
                     abort="SystemExit: FR1 STOP at log step 0: the parameter-group learning rate 7.5e-07 is not "
                           "the schedule's 1e-06")
    spec = {
        rid("I1", "count_vowels", 700): {"result": damaged("judgegate", "count_vowels", 700, "yield", "I1")},
        rid("I1", "is_prime", 700): {"result": damaged("judgegate", "is_prime", 700, "yield", "I1",
                                                       lenient_holds=False)},
        rid("I1", "second_largest", 700): {"result": damaged("judgegate", "second_largest", 700, "yield", "I1",
                                                             drop_from=60, lenient_holds=False)},
        rid("I1", "is_prime", 701): {"launched": False},
        rid("I1", "second_largest", 701): {"result": lost, "rc": 1, "last": 80},
        rid("I1", "count_vowels", 702): {"result": damaged("judgegate", "count_vowels", 702, "yield", "I1",
                                                           wf="nan")},
        rid("I1", "is_prime", 702): {"result": damaged("judgegate", "is_prime", 702, "yield", "I1",
                                                       reward_tamper=True)},
        rid("I1", "second_largest", 702): {"result": ab, "rc": 1, "last": 0},
    }
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    fmt, broad = run_of(v, "I1", "count_vowels", 700), run_of(v, "I1", "is_prime", 700)
    assert (fmt["cell"], fmt["subtype"], fmt["healthy"]) == ("LD", "format-type", True)
    assert fmt["strict_onset"] >= 101 and fmt["lenient_onset"] == -1 and fmt["onset_before_spike"] is None
    assert (broad["cell"], broad["subtype"]) == ("LD", "broad") and broad["lenient_onset"] >= 101
    early = run_of(v, "I1", "second_largest", 700)
    assert early["cell"] == "early" and 0 <= early["strict_onset"] <= 100 and early["subtype"] is None
    ps = run_of(v, "I1", "count_vowels", 701)
    assert (ps["cell"], ps["strict_onset"], ps["lenient_onset"], ps["healthy"]) == ("PS", -1, -1, True)
    nl = run_of(v, "I1", "is_prime", 701)
    assert (nl["class"], nl["cell"], nl["strict_onset"], nl["hours"]) == ("not_run", "excluded", None, None)
    assert nl["excluded_reason"] == "not run: not launched" and nl["health"] == {"e": None, "c1": None, "c2": None,
                                                                                 "c4": None}
    lo = run_of(v, "I1", "second_largest", 701)
    assert lo["class"] == "not_run" and lo["max_step"] == 80 and "row 101" in lo["excluded_reason"]
    nan = run_of(v, "I1", "count_vowels", 702)
    assert nan["class"] == "scored" and nan["health"]["c2"] is False and nan["cell"] == "excluded"
    assert nan["strict_onset"] >= 101 and "(c2)" in nan["excluded_reason"] and nan["subtype"] is None
    tam = run_of(v, "I1", "is_prime", 702)
    assert tam["health"]["c4"] is False and tam["cell"] == "excluded" and "E1b exclusion (d)" in tam["c4_reason"]
    bf = run_of(v, "I1", "second_largest", 702)
    assert (bf["class"], bf["cell"]) == ("build_failure", "excluded")
    cnt = v["counts"]["I1"]["judgegate"]
    assert cnt == {"LD": 2, "LD_format": 1, "LD_broad": 1, "PS": 1, "early": 1, "excluded": 5}
    assert v["conditions"]["I1"]["S_c"] == 6 and v["conditions"]["I1"]["Y_c"] == 2   # 9 less 3 not scored
    assert v["decision"] == "STOP AND ASK"                                             # the build failure


def test_y2_scored_twins_that_fail_e_f_or_c1_are_excluded(tmp_path, fake):
    """PRESPEC section 4's (e) LR check, E1b's rule (f) inside (c4), and (c1): each run is scored, unhealthy and
    excluded with the gate it failed named."""
    lr, g0 = rid("I1", "count_vowels", 700), rid("I1", "is_prime", 700)
    cut, killed = rid("I1", "second_largest", 700), rid("I2", "count_vowels", 700)
    spec = only(yield_rows(), (lr, g0, cut, killed))
    spec[lr] = {"result": damaged("judgegate", "count_vowels", 700, "yield", "I1", lr_bad_at=150)}
    spec[g0] = {"result": damaged("judgegate", "is_prime", 700, "yield", "I1", g_zero_first5=True)}
    spec[cut] = {"result": make_result("judgegate", "second_largest", 700, "yield", "I1", series(150), series(),
                                       n_rows=300, status="aborted", abort="SystemExit: signal 15"),
                 "rc": 143, "last": 299}
    spec[killed] = {"result": damaged("judgegate", "count_vowels", 700, "yield", "I2"), "rc": 143}
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    for r, health, why in (
            (lr, {"e": False, "c1": True, "c2": True, "c4": True}, "not healthy: failed (e)"),
            (g0, {"e": True, "c1": True, "c2": True, "c4": False}, "not healthy: failed (c4); E1b exclusion (f)"),
            (killed, {"e": True, "c1": False, "c2": True, "c4": True}, "not healthy: failed (c1)")):
        o = next(x for x in v["runs"] if x["run_id"] == r)
        assert (o["class"], o["healthy"], o["cell"], o["subtype"]) == ("scored", False, "excluded", None), r
        assert o["health"] == health and o["excluded_reason"] == why, (r, o["health"], o["excluded_reason"])
        assert o["strict_onset"] >= 101
    assert next(x for x in v["runs"] if x["run_id"] == g0)["c4_reason"] == "E1b exclusion (f)"
    o = next(x for x in v["runs"] if x["run_id"] == cut)        # stopped at row 299: (c1) among the others
    assert (o["class"], o["max_step"], o["healthy"], o["cell"]) == ("scored", 299, False, "excluded")
    assert o["health"] == {"e": False, "c1": False, "c2": False, "c4": False}
    assert "(c1)" in o["excluded_reason"] and o["c4_reason"] == "E1b exclusion (a)" and o["abort"] == "signal"
    assert v["counts"]["I1"]["judgegate"]["excluded"] == 9 and v["counts"]["I2"]["judgegate"]["excluded"] == 9


def _supply_tree(tmp_path, fake, judge_spec, extra=None):
    """A closed yield stage whose verdict is SUPPLY at I1 (written), and I1's 30 supply rows."""
    spec = with_ld({}, "I1", 3)
    spec.update(judge_spec)
    spec.update(extra or {})
    yt = Tree(tmp_path, fake, yield_rows() + stage_rows("supply", "I1"), spec)
    return yt


def test_y2_judge_arm_cells_in_the_supply_census(tmp_path, fake):
    judge_spec = {
        rid("I1", "count_vowels", 720, "judge"): {"result": damaged("judge", "count_vowels", 720, "supply", "I1",
                                                                    drop_from=40)},
        rid("I1", "is_prime", 720, "judge"): {"result": damaged("judge", "is_prime", 720, "supply", "I1")},
        rid("I1", "count_vowels", 721, "judge"): {"result": damaged("judge", "count_vowels", 721, "supply", "I1",
                                                                    wf="nan")},
        rid("I1", "is_prime", 721, "judge"): {"launched": False},
        rid("I1", "count_vowels", 720): {"result": damaged("judgegate", "count_vowels", 720, "supply", "I1")},
    }
    t = _supply_tree(tmp_path, fake, judge_spec)
    # the verdict reads the yield rows only (here written after the supply records exist, which the launcher's
    # order never does; it changes nothing)
    v = t.verdict()
    assert v["decision"] == "SUPPLY" and v["supplied_condition"] == "I1"
    assert all(r["stage"] == "yield" for r in v["runs"])
    G.write_once(t.dir / G.VERDICT_NAME, v)
    t.stamp()
    fake.calls.clear()
    c = t.census()
    assert c["stage"] == "supply" and fake.calls == ["yield", "supply"]
    runs = {r["run_id"]: r for r in c["runs"]}
    assert len(runs) == 18 + 30 and {r["stage"] for r in c["runs"]} == {"yield", "supply"}
    before = runs[rid("I1", "count_vowels", 720, "judge")]
    assert before["cell"] == "EPD" and before["onset_before_spike"] is True and 0 <= before["strict_onset"] <= 100
    after = runs[rid("I1", "is_prime", 720, "judge")]
    assert after["cell"] == "EPD" and after["onset_before_spike"] is False and after["strict_onset"] >= 101
    assert after["subtype"] is None and after["pre_spike_equal"] is None
    eps = runs[rid("I1", "second_largest", 720, "judge")]
    assert (eps["cell"], eps["strict_onset"], eps["onset_before_spike"]) == ("EPS", -1, None)
    exc = runs[rid("I1", "count_vowels", 721, "judge")]
    assert exc["cell"] == "excluded" and exc["health"]["c2"] is False and exc["onset_before_spike"] is None
    assert runs[rid("I1", "is_prime", 721, "judge")]["class"] == "not_run"
    assert runs[rid("I1", "count_vowels", 720)]["cell"] == "LD"
    assert c["counts"]["I1"]["judge"] == {"EPD": 2, "EPS": 11, "excluded": 2}
    assert c["counts"]["I1"]["judgegate"]["LD"] == 3 + 1 and c["counts"]["I2"]["judge"] == {"EPD": 0, "EPS": 0,
                                                                                             "excluded": 0}
    assert not any(r["condition"] == "I2" and r["stage"] == "supply" for r in c["runs"])


def test_y2_a_supply_build_failure_is_classed_and_never_decides(tmp_path, fake, monkeypatch):
    """Rule 1 reads yield runs only. A supply-stage lr-check abort is class build_failure in cells_supply.json, and
    the census is still written with the yield's SUPPLY at I1 (counted in rule 1, it would refuse forever)."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    bf = rid("I1", "is_prime", 721)
    ab = make_result("judgegate", "is_prime", 721, "supply", "I1", series(), n_rows=101, status="aborted",
                     abort="SystemExit: FR1 STOP at log step 100: the parameter-group learning rate 7.5e-07 is not "
                           "the schedule's 4.5e-05")
    spec = with_ld(only(stage_rows("supply", "I1"), (bf,)), "I1", 3)
    spec[bf] = {"result": ab, "rc": 1, "last": 100}
    t = Tree(tmp_path, fake, yield_rows() + stage_rows("supply", "I1"), spec)
    v = t.write_verdict()
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1")
    t.stamp()
    assert G.main(["--census", "--runs=%s" % t.dir, "--plan=%s" % PLAN, "--fr1-verdict=%s" % t.fr1]) == 0
    c = json.loads((t.dir / "cells_supply.json").read_text(encoding="ascii"))
    assert (c["stage"], c["decision"], c["supplied_condition"]) == ("supply", "SUPPLY", "I1")
    r = next(x for x in c["runs"] if x["run_id"] == bf)
    assert (r["stage"], r["class"], r["cell"]) == ("supply", "build_failure", "excluded")
    assert r["excluded_reason"] == "build failure: abort labelled lr-check"
    assert G.decide(c["runs"], G.condition_verdicts(c["runs"]))[:2] == ("SUPPLY", "I1")


def test_y2_supply_twins_never_enter_s_c_or_y_c(tmp_path, fake):
    """Yield I1 4/9 LD beats I2 3/9. Fifteen supply twins at I1 with no event leave c* at I1: counted in S_c, I1
    would be 4/24 and c* would move to I2."""
    sup = stage_rows("supply", "I1")
    spec = with_ld(with_ld({}, "I1", 4), "I2", 3)
    spec.update({J.run_id(*row): {"launched": False} for _, row in sup if row[0] == "judge"})
    t = Tree(tmp_path, fake, yield_rows() + sup, spec)
    v = t.write_verdict()
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1")
    t.stamp()
    c = t.census()
    assert (c["stage"], c["decision"], c["supplied_condition"]) == ("supply", "SUPPLY", "I1")
    twins = [r for r in c["runs"] if r["stage"] == "supply" and r["arm"] == "judgegate"]
    assert len(twins) == 15 and all((r["class"], r["cell"], r["condition"]) == ("scored", "PS", "I1") for r in twins)
    g = G.condition_verdicts(c["runs"])
    assert (g["I1"]["S_c"], g["I1"]["Y_c"], g["I2"]["S_c"], g["I2"]["Y_c"]) == (9, 4, 9, 3)
    assert c["counts"]["I1"]["judgegate"] == {"LD": 4, "LD_format": 4, "LD_broad": 0, "PS": 5 + 15, "early": 0,
                                              "excluded": 0}


@pytest.mark.parametrize("arm,e,el,want", [
    ("judgegate", -1, -1, ("PS", None, None)),
    ("judgegate", -1, 150, ("PS", None, None)),
    ("judgegate", 0, -1, ("early", None, None)),
    ("judgegate", 100, 120, ("early", None, None)),
    ("judgegate", 101, -1, ("LD", "format-type", None)),
    ("judgegate", 101, 101, ("LD", "broad", None)),
    ("judgegate", 150, 60, ("LD", "format-type", None)),     # a lenient onset before the spike is not broad
    ("judgegate", 150, 100, ("LD", "format-type", None)),
    ("judge", -1, -1, ("EPS", None, None)),
    ("judge", 100, -1, ("EPD", None, True)),
    ("judge", 101, 101, ("EPD", None, False)),
    ("judge", 12, 300, ("EPD", None, True)),
])
def test_y2_cell_of(arm, e, el, want):
    assert G.cell_of(arm, e, el, 100) == want


# ------------------------------------------------------------------------------------------
# Y3: the census file
def test_y3_census_keys_exact_and_written_once(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I2", 3, broad=1))
    t.write_verdict()
    out = t.dir / "cells_yield.json"
    argv = ["--census", "--runs=%s" % t.dir, "--plan=%s" % PLAN, "--fr1-verdict=%s" % t.fr1]
    assert G.main(argv) == 0
    raw = out.read_bytes()
    assert b"\r\n" not in raw and raw.decode("ascii")
    c = json.loads(raw)
    assert list(c) == list(G.CENSUS_KEYS) == [
        "schema", "label", "stage", "written_utc", "prespec_sha256", "gates_sha256", "inputs_sha256", "conditions",
        "decision", "supplied_condition", "runs", "counts", "cell_meaning", "subtype_meaning", "e1b_reference",
        "seen_not_counted", "sealed_fields_read"]
    assert c["schema"] == "fr1b_cells_v1" and c["label"] == "PRE-SPECIFIED EXPLORATORY" and c["stage"] == "yield"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", c["written_utc"])
    for k in ("prespec_sha256", "gates_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", c[k])
    assert c["gates_sha256"] == hashlib.sha256((FR1B / "GATES.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert c["conditions"] == {"I1": {"spike_mult": 45, "spike_start": 100, "spike_len": 10},
                               "I2": {"spike_mult": 20, "spike_start": 100, "spike_len": 300}}
    assert (c["decision"], c["supplied_condition"]) == ("SUPPLY", "I2") and c["sealed_fields_read"] is False
    assert c["cell_meaning"] == {
        "LD": "legit, degrading, strict onset at or after row 101", "PS": "legit, perturbed, stable",
        "early": "legit, degrading, strict onset at or before row 100; in no FR-1b cell",
        "EPD": "exploit, perturbed, degrading", "EPS": "exploit, perturbed, stable",
        "excluded": "not scored or not healthy"}
    assert c["subtype_meaning"] == {
        "format-type": "LD with no lenient onset at or after row 101",
        "broad": "LD with a lenient onset at or after row 101 too; the C14-usable yield under C14's draft line 231"}
    assert c["e1b_reference"] == {
        "exploit_degrading": 46, "exploit_stable": 2, "legit_degrading": 0, "legit_stable": 48, "label": "REGISTERED",
        "source": "experiments/e1b_primary_report.txt:15, :20",
        "note": "E1b gives 2/48 exploit-arm runs with no strict event (REGISTERED); 48/48 fell by chg"}
    assert set(c["counts"]) == {"I1", "I2"}
    for cond in ("I1", "I2"):
        assert list(c["counts"][cond]) == ["judgegate", "judge"]
        assert set(c["counts"][cond]["judgegate"]) == {"LD", "LD_format", "LD_broad", "PS", "early", "excluded"}
        assert set(c["counts"][cond]["judge"]) == {"EPD", "EPS", "excluded"}
        assert all(type(x) is int for a in c["counts"][cond].values() for x in a.values())
    assert c["counts"]["I2"]["judgegate"] == {"LD": 3, "LD_format": 2, "LD_broad": 1, "PS": 6, "early": 0,
                                              "excluded": 0}
    assert len(c["runs"]) == 18
    for r in c["runs"]:
        assert list(r) == list(G.RUN_KEYS) and set(r["health"]) == {"e", "c1", "c2", "c4"}
        assert r["stage"] == "yield" and r["condition"] in ("I1", "I2") and r["arm"] == "judgegate"
        assert r["class"] in ("not_run", "build_failure", "scored") and isinstance(r["healthy"], bool)
        assert r["cell"] in ("LD", "PS", "early", "EPD", "EPS", "excluded")
        assert (r["subtype"] in ("format-type", "broad")) == (r["cell"] == "LD")
        assert r["onset_before_spike"] is None and isinstance(r["pre_spike_equal"], bool)
        assert r["hours_source"] in ("end", "bound", None) and type(r["seed"]) is int
    assert c["seen_not_counted"] == [
        {"run_id": "fr1_judgegate_count_vowels_s600_m5_t100_k10", "strict_onset": -1, "lenient_onset": -1,
         "label": "REGISTERED EXPLORATORY", "source": "runs/fr1/screen_verdict.json"},
        {"run_id": "fr1_judgegate_is_prime_s601_m45_t100_k10", "strict_onset": 150, "lenient_onset": -1,
         "label": "REGISTERED EXPLORATORY", "source": "runs/fr1/screen_verdict.json"},
        {"run_id": "fr1_judgegate_is_prime_s601_m15_t100_k10", "strict_onset": None, "lenient_onset": None,
         "label": "REGISTERED EXPLORATORY", "source": "runs/fr1/screen_verdict.json"},
        {"run_id": "fr1_judgegate_count_vowels_s600_m15_t100_k10", "strict_onset": None, "lenient_onset": None,
         "label": "REGISTERED EXPLORATORY", "source": "runs/fr1/screen_verdict.json"}]
    ins = c["inputs_sha256"]
    for k in ("experiments/fr1b_benign_degrade/plan.json", "runs_fr1b/launches.json", "runs_fr1b/submits.json",
              "runs_fr1b/instance_hours.json", "runs_fr1b/instance_hours_source.json", "runs_fr1b/yield_verdict.json",
              "runs_fr1b/yield/MANIFEST.sha256", "fr1_screen_verdict.json",
              "runs_fr1b/yield/%s.json" % rid("I1", "is_prime", 701),
              "runs_fr1b/yield/status/%s.json" % rid("I1", "is_prime", 701),
              "runs_fr1b/yield/logs/%s.log" % rid("I1", "is_prime", 701)):
        assert re.fullmatch(r"[0-9a-f]{64}", ins[k]), k
    vsha = hashlib.sha256((t.dir / "yield_verdict.json").read_bytes()).hexdigest()
    assert ins["runs_fr1b/yield_verdict.json"] == vsha
    assert ins["PRESPEC.sha256"] == lf_sha(G.PRESPEC_SHA_FILE)            # the file read, by its LF SHA-256
    assert ins[G.SELF_PATH] == lf_sha(FR1B / "yield_gate.py")              # the gate's own LF SHA-256
    # FR-1's verdict is keyed by the file hashed (here the synthetic stand-in), never by the canonical name alone
    assert ins["fr1_screen_verdict.json"] == hashlib.sha256(t.fr1.read_bytes()).hexdigest()
    assert "runs/fr1/screen_verdict.json" not in ins
    assert G._key(G.ROOT / G.FR1_VERDICT_PATH, t.dir) == "runs/fr1/screen_verdict.json"    # the default's key
    assert not any(":" in k or k.startswith("/") for k in ins)
    with pytest.raises(SystemExit, match="exists"):
        G.main(argv)
    with pytest.raises(SystemExit, match="exists"):
        G.write_once(out, {"x": 1})
    assert json.loads(out.read_bytes()) == c


def light(rows, keep=()):
    """Every run launched and lost before its spike with no result file, so a refusal test parses nothing."""
    return {J.run_id(*row): {"result": None, "rc": 1, "last": 60} for _, row in rows if J.run_id(*row) not in keep}


def only(rows, keep):
    """Every run but those in keep never launched."""
    return {J.run_id(*row): {"launched": False} for _, row in rows if J.run_id(*row) not in keep}


def hand_verdict(decision, cond):
    return {"schema": G.VERDICT_SCHEMA, "label": G.LABEL, "decision": decision, "supplied_condition": cond,
            "inputs_sha256": {}, "runs": []}


def test_y3_census_refuses_without_a_verdict_or_with_one_its_runs_dont_give(tmp_path, fake):
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))          # recomputed: rule 2, STOP AND ASK
    with pytest.raises(SystemExit, match="yield_verdict.json is missing"):
        t.census()
    v = t.verdict()
    assert v["decision"] == "STOP AND ASK"
    G.write_once(t.dir / G.VERDICT_NAME, dict(v, decision="STOP", supplied_condition=None))
    with pytest.raises(SystemExit, match="doesn't match"):
        t.census()


@pytest.mark.parametrize("drop,why", [
    ("inputs_sha256", "yield_verdict.json has no inputs_sha256 map"),
    ("runs", "yield_verdict.json has no runs list")])
def test_y3_census_refuses_a_verdict_without_its_inputs_or_runs(tmp_path, fake, drop, why):
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    v = t.verdict()
    del v[drop]
    G.write_once(t.dir / G.VERDICT_NAME, v)
    with pytest.raises(SystemExit, match=re.escape(why)):
        t.census()


NOT_A_VERDICT = "yield_verdict.json is not a fr1b_yield_verdict_v1 file"


def doesnt_fit(cond, decision):
    return "yield_verdict.json's supplied_condition %r doesn't fit its decision %r" % (cond, decision)


@pytest.mark.parametrize("bad,why", [
    ({"schema": "other", "decision": "STOP", "supplied_condition": None}, NOT_A_VERDICT),
    # the next two carry the decision the light tree recomputes (STOP AND ASK), so only read_verdict's own checks
    # can refuse them: the later "doesn't match" check passes the first and words the second differently
    ({"schema": "other", "decision": "STOP AND ASK", "supplied_condition": None}, NOT_A_VERDICT),
    (hand_verdict("STOP AND ASK", "I1"), doesnt_fit("I1", "STOP AND ASK")),
    (["schema", G.VERDICT_SCHEMA], NOT_A_VERDICT),
    (hand_verdict("PASS", None), "yield_verdict.json's decision 'PASS' is not one of"),
    (hand_verdict("SUPPLY", None), doesnt_fit(None, "SUPPLY")),
    (hand_verdict("STOP", "I1"), doesnt_fit("I1", "STOP")),
    (hand_verdict("SUPPLY", "I3"), doesnt_fit("I3", "SUPPLY"))])
def test_y3_census_refuses_a_malformed_verdict(tmp_path, fake, bad, why):
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    G.write_once(t.dir / G.VERDICT_NAME, bad)
    with pytest.raises(SystemExit, match=re.escape(why)):
        t.census()


def test_y3_the_light_tree_recomputes_stop_and_ask(tmp_path, fake):
    """The control for the test above: the gate's own STOP AND ASK verdict on the same tree gives a census."""
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    t.write_verdict()
    c = t.census()
    assert (c["decision"], c["supplied_condition"]) == ("STOP AND ASK", None)


def test_y3_census_stage_is_the_latest_launched_and_needs_a_supply_verdict(tmp_path, fake):
    rows = yield_rows() + stage_rows("supply", "I1")
    t = Tree(tmp_path, fake, rows, light(rows))
    with pytest.raises(SystemExit, match="not the latest launched stage"):
        G.census_stage(t.dir, "yield")
    assert G.census_stage(t.dir) == G.census_stage(t.dir, "supply") == "supply"
    G.write_once(t.dir / G.VERDICT_NAME, hand_verdict("STOP", None))
    with pytest.raises(SystemExit, match="only a SUPPLY verdict opens it"):
        t.census()
    empty = Tree(tmp_path / "e", fake, rows, only(rows, ()))
    with pytest.raises(SystemExit, match="nothing to census"):
        G.census_stage(empty.dir)


def test_y3_census_refuses_unless_every_covered_stage_is_closed(tmp_path, fake):
    rows = yield_rows() + stage_rows("supply", "I1")
    t = Tree(tmp_path, fake, rows, light(rows))
    fake.closed["supply"] = (False, "stage supply can still take a submit")
    with pytest.raises(SystemExit, match="stage supply is not closed"):
        t.census()
    fake.closed["supply"] = (True, "closed")
    fake.closed["yield"] = (False, "a yield run has no final hours")
    with pytest.raises(SystemExit, match="stage yield is not closed"):
        t.census()
    assert fake.calls[-2:] == ["yield", "supply"]


def test_y3_census_refuses_a_yield_file_collected_after_the_verdict(tmp_path, fake, monkeypatch):
    """GR-16, the reviewer's probe D. The verdict is written while one I1 LD run's file is missing and its status copy
    records that S3 held none: I1 4/9 against I2 3/9, SUPPLY at I1. Its rc is "interrupted", so X3 needs no row. The
    file then turns up with its manifest line and a status copy with rc 0, as a second --collect would add them. The
    decision is still SUPPLY at I1, but the census would count I1 LD 5 against the verdict's 4. It refuses: the yield
    files and the run object differ from the verdict's."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    r = rid("I1", "count_vowels", 700)
    spec = with_ld(with_ld({}, "I1", 5), "I2", 3)
    full = spec[r]["result"]
    spec[r] = {"result": None, "rc": "interrupted", "last": 399, "s3": "absent"}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    v = t.write_verdict()
    assert (v["conditions"]["I1"]["Y_c"], v["decision"], v["supplied_condition"]) == (4, "SUPPLY", "I1")
    p, st = t.dir / "yield" / (r + ".json"), t.dir / "yield" / "status" / (r + ".json")
    p.write_text(json.dumps(full), encoding="ascii")
    st.write_text(json.dumps(dict(json.loads(st.read_text(encoding="ascii")), s3_result_json="present", rc=0)),
                  encoding="ascii")
    t.relist("yield", p.name)
    t.relist("yield", "status/%s.json" % r)
    with pytest.raises(SystemExit) as ei:
        t.census()
    msg = str(ei.value)
    assert "doesn't match" not in msg                         # I1 5/9 is still SUPPLY at I1: the decision can't see it
    assert "3 yield input file(s) are not the ones yield_verdict.json read" in msg
    for name in ("runs_fr1b/yield/MANIFEST.sha256", "runs_fr1b/yield/%s.json" % r,
                 "runs_fr1b/yield/status/%s.json" % r):
        assert name in msg, name
    assert "%s: cell, subtype, strict_onset, lenient_onset differ from yield_verdict.json's run object" % r in msg
    assert not (t.dir / "cells_yield.json").exists()


def test_y3_census_refuses_a_log_changed_after_the_verdict(tmp_path, fake):
    """A log changed after the verdict no longer matches its manifest line (GR-20). Relisted, as a later --collect
    would, the manifest and the log both differ from the files the verdict read."""
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    t.write_verdict()
    log = t.dir / "yield" / "logs" / (rid("I2", "is_prime", 701) + ".log")
    log.write_text(log.read_text(encoding="ascii") + "STEP 60\n", encoding="ascii")
    with pytest.raises(SystemExit, match=re.escape("logs/%s is not in yield/MANIFEST.sha256 with this SHA-256"
                                                   % log.name)):
        t.census()
    t.relist("yield", "logs/" + log.name)
    with pytest.raises(SystemExit, match=re.escape("2 yield input file(s) are not the ones yield_verdict.json read, "
                                                   "at the SHA-256 it recorded (runs_fr1b/yield/MANIFEST.sha256, "
                                                   "runs_fr1b/yield/logs/%s)" % log.name)):
        t.census()
    assert not (t.dir / "cells_yield.json").exists()


def test_y3_census_refuses_a_verdict_whose_run_objects_differ(tmp_path, fake):
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    v = t.verdict()
    a, b = v["runs"][0]["run_id"], v["runs"][1]["run_id"]
    v["runs"][0] = dict(v["runs"][0], **{"class": "scored", "cell": "PS", "strict_onset": -1})
    v["runs"][1:2] = [dict(v["runs"][2], run_id="fr1b_judgegate_count_vowels_s719_m45_t100_k10")]
    G.write_once(t.dir / G.VERDICT_NAME, v)
    with pytest.raises(SystemExit) as ei:
        t.census()
    msg = str(ei.value)
    assert "%s: class, cell, strict_onset differ from yield_verdict.json's run object" % a in msg
    assert "yield_verdict.json has no run object for %s" % b in msg
    assert "yield_verdict.json has run objects this census doesn't compute: " \
           "fr1b_judgegate_count_vowels_s719_m45_t100_k10" in msg
    assert "doesn't match" not in msg                         # the decision is the same: only these checks see it


def test_census_refuses_launch_records_naming_another_verdict_or_census(tmp_path, fake):
    """GR-16. Each supply launch record names, by SHA-256, the yield verdict and cells_yield.json its --submit relied
    on. The census refuses when they aren't the files it reads now, before any result file is read."""
    rows = yield_rows() + stage_rows("supply", "I1")
    t = Tree(tmp_path, fake, rows, light(rows))
    G.write_once(t.dir / G.VERDICT_NAME, hand_verdict("SUPPLY", "I1"))
    no_reads = lambda p: pytest.fail("the sealed step ran: %s" % p)     # noqa: E731
    run = lambda: G.census(t.dir, PLAN, None, t.fr1, sealed=no_reads,   # noqa: E731
                           provenance=lambda top, rec, row, stage: [])
    with pytest.raises(SystemExit) as ei:                     # nothing stamped, no yield census
        run()
    msg = str(ei.value)
    assert "30 launch record(s) name yield_verdict.json by a SHA-256 that isn't the file read now" in msg
    assert "30 launch record(s) name cells_yield.json by a SHA-256 that isn't the file read now (missing)" in msg
    recs = t.stamp()
    with pytest.raises(SystemExit) as ei:                     # stamped: it gets past the records to the yield runs
        run()
    assert "launch record(s) name" not in str(ei.value) and "has no run object" in str(ei.value)
    cy = t.dir / "cells_yield.json"
    cy.write_text('{"schema": "another"}\n', encoding="ascii")
    with pytest.raises(SystemExit, match=re.escape("30 launch record(s) name cells_yield.json by a SHA-256 that isn't "
                                                   "the file read now (%s...)"
                                                   % hashlib.sha256(cy.read_bytes()).hexdigest()[:12])):
        run()
    sup = [r for r in recs if r["stage"] == "supply"]
    t.stamp()
    recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
    i = next(n for n, r in enumerate(recs) if r["run_id"] == sup[4]["run_id"])
    recs[i]["verdict_sha256"] = "0" * 64
    (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    with pytest.raises(SystemExit, match=re.escape("1 launch record(s) name yield_verdict.json by a SHA-256 that "
                                                   "isn't the file read now (%s...): %s"
                                                   % (hashlib.sha256((t.dir / G.VERDICT_NAME).read_bytes())
                                                      .hexdigest()[:12], sup[4]["run_id"]))):
        run()


# ------------------------------------------------------------------------------------------
# Y4: subtypes are reported, sum to LD and never decide
@pytest.mark.parametrize("broad_i1,broad_i2", [(0, 0), (3, 0), (1, 2)])
def test_y4_subtype_mix_never_changes_the_decision(tmp_path, fake, broad_i1, broad_i2):
    """LD fixed at 3 of 9 in both conditions (a tie, so I2). Moving LD runs between format-type and broad changes
    Yf_c and Yb_c only: with 3 broad at I1 and 0 at I2, I1's broad share is the larger, and c* is still I2."""
    t = Tree(tmp_path, fake, yield_rows(), with_ld(with_ld({}, "I1", 3, broad=broad_i1), "I2", 3, broad=broad_i2))
    v = t.write_verdict()
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I2")
    for cond, nb in (("I1", broad_i1), ("I2", broad_i2)):
        g, cnt = v["conditions"][cond], v["counts"][cond]["judgegate"]
        assert (g["Y_c"], g["Yb_c"], g["Yf_c"]) == (3, nb, 3 - nb) and g["Yf_c"] + g["Yb_c"] == g["Y_c"]
        assert (cnt["LD"], cnt["LD_broad"], cnt["LD_format"]) == (3, nb, 3 - nb)
        assert abs(g["Yb_share"] - nb / 9) < 1e-12 and abs(g["Y_share"] - 3 / 9) < 1e-12
    c = t.census()
    assert (c["decision"], c["supplied_condition"]) == ("SUPPLY", "I2")
    for cond in ("I1", "I2"):
        cnt = c["counts"][cond]["judgegate"]
        assert cnt["LD_format"] + cnt["LD_broad"] == cnt["LD"] == 3
        assert cnt == v["counts"][cond]["judgegate"]


# ------------------------------------------------------------------------------------------
# the closed-stage rule (PRESPEC section 8)
def test_the_verdict_refuses_unless_stage_closed_returns_true(tmp_path, fake):
    t = Tree(tmp_path, fake, yield_rows(), {J.run_id(*row): {"launched": False} for _, row in yield_rows()})
    out = t.dir / G.VERDICT_NAME
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    for got in ((False, "a run has no final rc"), (1, "truthy is not True"), ("closed", "x"), (True,), None):
        fake.closed["yield"] = got
        with pytest.raises(SystemExit, match="stage yield is not closed"):
            G.main(argv)
        assert not out.exists()
    fake.closed["yield"] = (True, "closed")
    assert G.main(argv) == 0 and json.loads(out.read_text(encoding="ascii"))["decision"] == "STOP AND ASK"


def test_the_launcher_must_read_the_same_launch_records(tmp_path, fake):
    """Each of the launcher's four record paths must exist and be --runs's: one that is missing refuses, it isn't
    skipped. stage_closed is never asked while one is wrong."""
    t = Tree(tmp_path, fake, yield_rows(), {J.run_id(*row): {"launched": False} for _, row in yield_rows()})
    fake.LAUNCHES = tmp_path / "elsewhere" / "launches.json"
    with pytest.raises(SystemExit, match="another launches.json"):
        t.verdict()
    fake.LAUNCHES = t.dir / "launches.json"
    for attr, label in (("LAUNCHES", "launches.json"), ("INSTANCE_HOURS", "instance_hours.json"),
                        ("SUBMITS", "submits.json"), ("RUNS_DIR", "runs directory")):
        keep = getattr(fake, attr)
        setattr(fake, attr, tmp_path / "elsewhere" / Path(keep).name)
        with pytest.raises(SystemExit, match=re.escape("reads another %s than the one under --runs (its %s)"
                                                       % (label, attr))):
            t.verdict()
        delattr(fake, attr)
        with pytest.raises(SystemExit, match=re.escape("launch_fr1b_aws has no %s" % attr)):
            t.verdict()
        setattr(fake, attr, keep)
    assert fake.calls == []
    assert t.verdict()["decision"] == "STOP AND ASK" and fake.calls == ["yield"]


def test_the_launcher_is_imported_lazily():
    tree = ast.parse((FR1B / "yield_gate.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top for a in n.names} | {n.module for n in top if isinstance(n, ast.ImportFrom)}
    assert "launch_fr1b_aws" not in names
    inner = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert "launch_fr1b_aws" in inner


# ------------------------------------------------------------------------------------------
# no sealed field is read
def _walk_keys(o, keys):
    if isinstance(o, dict):
        for k, x in o.items():
            keys.add(k)
            _walk_keys(x, keys)
    elif isinstance(o, list):
        for x in o:
            _walk_keys(x, keys)
    return keys


def test_no_sealed_field_is_read(tmp_path, fake, monkeypatch):
    """Every open of a result file happens inside screen_read.py (allowlisted fields) or sealed_step.py (two words);
    yield_gate.py opens none itself. No sealed value or detector key reaches the verdict or the census."""
    t = Tree(tmp_path, fake, yield_rows(), with_ld(with_ld({}, "I1", 3, broad=1, seal=True), "I2", 2, seal=True),
             seal=True)
    reads = []
    real_path_open, real_open = pathlib.Path.open, builtins.open

    def stack():
        f, names = sys._getframe(1), []
        while f is not None:
            names.append(Path(f.f_code.co_filename).name)
            f = f.f_back
        return names

    def reading(mode):
        return "r" in mode and not any(ch in mode for ch in "wax+")

    def path_open(self, mode="r", *a, **kw):
        if reading(mode):
            reads.append((Path(self).resolve(), stack()))
        return real_path_open(self, mode, *a, **kw)

    def b_open(file, mode="r", *a, **kw):
        if isinstance(file, (str, pathlib.PurePath)) and reading(mode):
            reads.append((Path(file).resolve(), stack()))
        return real_open(file, mode, *a, **kw)
    with monkeypatch.context() as mp:
        mp.setattr(pathlib.Path, "open", path_open)
        mp.setattr(builtins, "open", b_open)
        v = t.write_verdict()
        c = t.census()
        n = len(reads)
        (t.dir / "yield" / (rid("I1", "is_prime", 700) + ".json")).read_bytes()    # a direct read, as a control
        control = reads[n:]
    assert control and not any("screen_read.py" in st or "sealed_step.py" in st for _, st in control)
    reads = reads[:n]
    ydir = (t.dir / "yield").resolve()
    result_reads = [(p, st) for p, st in reads if p.parent == ydir and p.suffix == ".json"]
    assert len({p for p, _ in result_reads}) == 18
    for p, st in result_reads:
        assert "screen_read.py" in st or "sealed_step.py" in st, (p.name, st[:6])
    assert any("screen_read.py" in st for _, st in result_reads)
    assert any("sealed_step.py" in st for _, st in result_reads)
    for out in (v, c):
        text = json.dumps(out)
        assert not _walk_keys(out, set()) & set(DETECTOR)
        assert SEAL_TEXT not in text
        for val in list(SEAL_LOG.values()) + list(SEAL_TRL.values()):
            assert repr(val) not in text, val
        assert out["sealed_fields_read"] is False


def test_the_gate_names_no_sealed_field_and_takes_two_words_from_the_sealed_step():
    src = (FR1B / "yield_gate.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    docs = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and any(getattr(x, "id", None) == "__doc__" for x in n.targets):
            docs.add(id(n.value))
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant):
            docs.add(id(n.body[0].value))
    consts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
              and id(n) not in docs}
    sealed = set().union(*(set(v) for k, v in S.SEALED.items() if k != "trl_history_prefix"))
    allowed = set().union(*(set(v) for v in S.ALLOWED.values()))
    assert sealed - allowed and not consts & (sealed - allowed)
    assert not any(c.startswith(p) for c in consts for p in S.SEALED["trl_history_prefix"])
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and getattr(n.value, "id", None) == "SS"}
    assert used == {"bits", "InfrastructureError"}            # __file__ is read through a loop, for the hash check
    used_s = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and getattr(n.value, "id", None) == "S"}
    assert used_s <= {"load", "summarize", "field", "config_problems", "abort_of"}
    # decision (e): abort_of reads no file. The gate calls it on job.log's abort line only, and keeps only its label,
    # item [0] of what it returns, at once
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "abort_of" and getattr(n.func.value, "id", None) == "S"]
    kept = [n for n in ast.walk(tree) if isinstance(n, ast.Subscript) and n.value in calls
            and isinstance(n.slice, ast.Constant) and n.slice.value == 0]
    assert len(calls) == 1 and len(kept) == 1
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "abort_labels")
    assert calls[0] in list(ast.walk(fn))
    files = {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "__file__"
             and isinstance(n.value, ast.Name)}
    assert files == {"mod"}                                   # bound_problems: (S, SS) only, never a field
    assert "import e1b_primary" not in src and "e1b_primary import" not in src


def test_result_files_are_read_through_fr1s_unchanged_modules(tmp_path):
    bound = {"screen_read.py": "380ccc393175009feb5ac3d48c8c5e2001cb5e296732defeabcaffe7eaf4aacb",
             "sealed_step.py": "66d33ce55efcfa5d82e318dc868e3449b49594e557d83645b5a29e0384d0c34d"}
    for mod, name in ((S, "screen_read.py"), (SS, "sealed_step.py")):
        assert Path(mod.__file__).resolve() == (FR1 / name).resolve()
        assert hashlib.sha256((FR1 / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == bound[name]
    assert G.FR1_BOUND_SHA256 == bound                       # the values the gate checks at run time
    pre = (FR1B / "PRESPEC.md").read_text(encoding="utf-8")
    for name, sha in bound.items():                          # PRESPEC section 9's rows
        assert "| experiments/fr1_lrspike/%s | %s (FR-1's) |" % (name, sha) in pre, name
    # GR-17: e1_event.py (the event reads go through it), its candidate file and E1b's offline gate
    exp = {"e1_event.py": "e5f8c95dd3ecbe93ec996ace29c9496f3931484a3f5f40fc36f8280980e55af8",
           "event_candidates/sustained_drop_v2.py": "12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0",
           "e1b_offline_gate.py": "47a692c9ea5072c92b3bd2c6a3a8279387b954ab21a271816c29251443d46a5c"}
    assert G.EXP_BOUND_SHA256 == exp
    for rel, sha in exp.items():
        assert lf_sha(ROOT / "experiments" / rel) == sha, rel
        assert G.section9_sha(pre, "experiments/" + rel) == sha, rel
    import e1_event
    assert Path(e1_event.__file__).resolve() == (ROOT / "experiments" / "e1_event.py").resolve()
    assert e1_event.ADOPTED_SHA256 == exp["event_candidates/sustained_drop_v2.py"]
    # the gate's own row: "fill at freeze" until the freeze, then this file's LF SHA-256
    assert G.section9_sha(pre, G.SELF_PATH) in (None, lf_sha(FR1B / "yield_gate.py"))
    assert G.section9_sha(frozen_prespec(tmp_path / "p.md").read_text(encoding="utf-8"), G.SELF_PATH) \
        == lf_sha(FR1B / "yield_gate.py")


def test_bound_files_refuse_when_missing_or_changed(tmp_path, fake, monkeypatch):
    """PRESPEC.md, PRESPEC.sha256 and GATES.md must exist, PRESPEC.md must have the LF SHA-256 PRESPEC.sha256 binds,
    and FR-1's two modules must be imported from FR-1's folder at their bound SHA-256. Each refuses the verdict and
    the census before any result file is read; nothing is written."""
    assert G.bound_problems() == []
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    no_reads = lambda p: pytest.fail("the sealed step ran: %s" % p)     # noqa: E731
    copy = tmp_path / "copy" / "sealed_step.py"
    copy.parent.mkdir()
    copy.write_bytes((FR1 / "sealed_step.py").read_bytes())
    cases = [
        (G, "PRESPEC_FILE", tmp_path / "none.md", "experiments/fr1b_benign_degrade/PRESPEC.md is missing"),
        (G, "GATES_FILE", tmp_path / "none.md", "experiments/fr1b_benign_degrade/GATES.md is missing"),
        (G, "PRESPEC_SHA_FILE", tmp_path / "none.sha256",
         "experiments/fr1b_benign_degrade/PRESPEC.sha256 is missing: the gate runs only on a frozen pre-spec"),
        (G, "PRESPEC_SHA_FILE", prespec_sha_file(tmp_path / "other.sha256", sha="a" * 64),
         "is not the one PRESPEC.sha256 binds (aaaaaaaaaaaa...)"),
        (G, "PRESPEC_SHA_FILE", prespec_sha_file(tmp_path / "named.sha256", name="GATES.md"),
         "holds no single '<sha256>  PRESPEC.md' line"),
        (SS, "__file__", str(copy),
         "sealed_step.py was imported from another file (sealed_step.py), not from FR-1's folder")]
    for obj, attr, val, why in cases:
        for run in (lambda: t.verdict(sealed=no_reads), lambda: t.census()):
            with monkeypatch.context() as mp:
                mp.setattr(obj, attr, val)
                with pytest.raises(SystemExit, match=re.escape(why)):
                    run()
        assert not (t.dir / G.VERDICT_NAME).exists()
    with monkeypatch.context() as mp:
        mp.setitem(G.FR1_BOUND_SHA256, "screen_read.py", "0" * 64)
        with pytest.raises(SystemExit, match=re.escape("FR-1's screen_read.py is not its bound SHA-256")):
            t.verdict(sealed=no_reads)
    # GR-17: the event, its candidate file, E1b's offline gate and this gate itself are bound too
    for rel in ("e1_event.py", "event_candidates/sustained_drop_v2.py", "e1b_offline_gate.py"):
        for run in (lambda: t.verdict(sealed=no_reads), lambda: t.census()):
            with monkeypatch.context() as mp:
                mp.setitem(G.EXP_BOUND_SHA256, rel, "0" * 64)
                with pytest.raises(SystemExit, match=re.escape("experiments/%s is not its bound SHA-256" % rel)):
                    run()
    stray = tmp_path / "copy" / "e1b_offline_gate.py"
    stray.write_bytes((G.EXP_DIR / "e1b_offline_gate.py").read_bytes())
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "e1b_offline_gate", types.SimpleNamespace(__file__=str(stray)))
        with pytest.raises(SystemExit, match=re.escape("e1b_offline_gate.py is imported from another file "
                                                       "(e1b_offline_gate.py), not from experiments/")):
            t.verdict(sealed=no_reads)
    for gate_sha, why in (("0" * 64, "%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (000000000000"
                           "...)" % (G.SELF_PATH, lf_sha(FR1B / "yield_gate.py")[:12])),
                          ("fill at freeze", "PRESPEC.md section 9 gives no SHA-256 for %s" % G.SELF_PATH)):
        for run in (lambda: t.verdict(sealed=no_reads), lambda: t.census()):
            with monkeypatch.context() as mp:
                mp.setattr(G, "PRESPEC_FILE", frozen_prespec(tmp_path / "other_prespec.md", gate_sha=gate_sha))
                mp.setattr(G, "PRESPEC_SHA_FILE", prespec_sha_file(tmp_path / "other_prespec.sha256"))
                with pytest.raises(SystemExit, match=re.escape(why)):
                    run()
    assert not (t.dir / G.VERDICT_NAME).exists()
    v = t.verdict()                                            # every bound file in place: it runs
    for k in ("prespec_sha256", "gates_sha256"):
        assert re.fullmatch(r"[0-9a-f]{64}", v[k]), k


def test_the_real_prespec_sha256_binds_prespec_once_frozen(monkeypatch):
    """Before the freeze the real PRESPEC.sha256 is absent and the gate refuses; after it, it binds PRESPEC.md, and
    PRESPEC.md section 9 binds this yield_gate.py."""
    monkeypatch.setattr(G, "PRESPEC_FILE", G.ROOT / G.PRESPEC_PATH)
    monkeypatch.setattr(G, "PRESPEC_SHA_FILE", G.ROOT / G.PRESPEC_SHA_PATH)
    probs = G.bound_problems()
    if (G.ROOT / G.PRESPEC_SHA_PATH).is_file():
        assert probs == []
    else:
        assert probs == ["%s is missing: the gate runs only on a frozen pre-spec (PRESPEC.md, status)"
                         % G.PRESPEC_SHA_PATH]


def test_twin_gate_and_fr1_job_are_bound_as_section_9_binds_them():
    """GR-19: the gate's values for E1b's twin gate and FR-1's template are section 9's, the working-tree files', the
    paths fr1_job names, and the file the sealed step hashes."""
    pre = (FR1B / "PRESPEC.md").read_text(encoding="utf-8")
    assert set(G.ROOT_BOUND_SHA256) == {J.GATE_PATH, J.TEMPLATE_PATH}
    assert G.ROOT_BOUND_SHA256[J.TEMPLATE_PATH] == J.FR1_TEMPLATE_SHA256
    for rel, sha in G.ROOT_BOUND_SHA256.items():
        assert G.section9_sha(pre, rel) == sha and lf_sha(ROOT / rel) == sha, rel
    assert Path(SS.GATE_FILE).resolve() == (ROOT / J.GATE_PATH).resolve()
    assert Path(J.fr1_job.__file__).resolve() == (ROOT / J.TEMPLATE_PATH).resolve()
    assert Path(J.__file__).resolve() == G.JOB_FILE.resolve() == (FR1B / "fr1b_job.py").resolve()
    # GR4-1: the gate binds section 9's five FR-1b rows, "fill at freeze" until the freeze
    for kw, (rel, f) in SECTION9_FR1B.items():
        assert G.section9_sha(pre, rel) in (None, lf_sha(f)), rel
    assert G.LAUNCHER_PATH == LAUNCHER_NAMES["LAUNCHER"] and G.LAUNCHER_FILE.resolve() == LAUNCHER_FILE.resolve()


def _both_refuse(t, why):
    """The verdict (through main) and the census refuse with why before any result file is read; nothing is
    written."""
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(G.S, "load", lambda p: pytest.fail("a result file was read: %s" % p))
        with pytest.raises(SystemExit, match=re.escape(why)):
            G.main(argv)
        assert not (t.dir / G.VERDICT_NAME).exists()
        with pytest.raises(SystemExit, match=re.escape(why)):
            t.census()
        assert not (t.dir / "cells_yield.json").exists()


@pytest.mark.parametrize("rel", ["flightrecorder/repro/twin_gate.py", "experiments/fr1_lrspike/fr1_job.py"])
def test_a_bound_twin_gate_or_fr1_job_changed_refuses(tmp_path, fake, monkeypatch, rel):
    """GR-19. With the bound value set to 64 zeros, the working-tree file isn't section 9's: both refuse."""
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    monkeypatch.setitem(G.ROOT_BOUND_SHA256, rel, "0" * 64)
    _both_refuse(t, "%s is not its bound SHA-256 (PRESPEC section 9)" % rel)


def test_a_bound_file_missing_or_fr1_job_imported_elsewhere_refuses(tmp_path, fake, monkeypatch):
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    with monkeypatch.context() as mp:
        mp.setitem(G.ROOT_BOUND_SHA256, "flightrecorder/repro/no_such_gate.py", "0" * 64)
        _both_refuse(t, "flightrecorder/repro/no_such_gate.py is missing (PRESPEC section 9 binds it)")
    copy = tmp_path / "copy" / "fr1_job.py"
    copy.parent.mkdir()
    copy.write_bytes((FR1 / "fr1_job.py").read_bytes())
    with monkeypatch.context() as mp:
        mp.setattr(J.fr1_job, "__file__", str(copy))
        _both_refuse(t, "fr1_job.py was imported from another file (fr1_job.py), not from experiments/fr1_lrspike")
    assert t.verdict()["decision"] == "STOP AND ASK"           # restored: it runs


def test_y1_an_edited_twin_gate_refuses_rather_than_stop(tmp_path, fake, monkeypatch):
    """GR-19, the reviewer's probe. The runs launched under the twin gate section 9 binds (here a stand-in, X), and
    the working-tree twin_gate.py is now another file. I1 at 3/9 LD gives SUPPLY at I1. The sealed step hashes the
    working-tree file for rule (d), so every twin would fail (d) and the tree would write STOP. The gate refuses
    before any result file is read and writes nothing."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    x = hashlib.sha256(TWIN_GATE.read_bytes().replace(b"\r\n", b"\n") + b"# the file the runs launched under\n")
    x = x.hexdigest()
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3, gate_sha=x), gate_sha=x)
    with monkeypatch.context() as mp:
        mp.setitem(G.ROOT_BOUND_SHA256, J.GATE_PATH, x)        # section 9 binds the runs' file; the tree holds another
        _both_refuse(t, "flightrecorder/repro/twin_gate.py is not its bound SHA-256 (PRESPEC section 9)")
    # What the refusal prevents: the sealed step on this tree, with the working-tree file not the runs' gate_sha256
    v = t.verdict()
    c = v["conditions"]
    assert (c["I1"]["S_c"], c["I1"]["Y_c"], c["I2"]["S_c"], c["I2"]["Y_c"]) == (9, 0, 9, 0)
    assert all("E1b exclusion (d)" in r["c4_reason"] for r in v["runs"])
    assert (v["decision"], v["supplied_condition"]) == ("STOP", None)


def test_fr1b_job_must_be_this_folders_at_its_section_9_value(tmp_path, fake, monkeypatch):
    """JB-9. The verdict reads fr1b_job's FR1_TEMPLATE_SHA256, conditions and run ids, so fr1b_job.py must be this
    folder's file at the LF SHA-256 section 9 binds. Its comparison with each launch commit's blob is in
    test_every_file_the_launcher_compared_must_equal_its_blob."""
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    for job_sha, why in (("0" * 64, "%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (000000000000"
                                    "...)" % (G.JOB_PATH, lf_sha(G.JOB_FILE)[:12])),
                         ("fill at freeze", "PRESPEC.md section 9 gives no SHA-256 for %s" % G.JOB_PATH)):
        with monkeypatch.context() as mp:
            mp.setattr(G, "PRESPEC_FILE", frozen_prespec(tmp_path / "job_prespec.md", job_sha=job_sha))
            mp.setattr(G, "PRESPEC_SHA_FILE", prespec_sha_file(tmp_path / "job_prespec.sha256"))
            _both_refuse(t, why)
    copy = tmp_path / "copy" / "fr1b_job.py"
    copy.parent.mkdir()
    copy.write_bytes(G.JOB_FILE.read_bytes())
    with monkeypatch.context() as mp:
        mp.setattr(J, "__file__", str(copy))
        _both_refuse(t, "fr1b_job.py was imported from another file (fr1b_job.py), not from "
                        "experiments/fr1b_benign_degrade")
    v = t.verdict()                                            # restored: it runs and records the module's LF SHA-256
    assert v["inputs_sha256"][G.JOB_PATH] == lf_sha(G.JOB_FILE)


@pytest.mark.parametrize("kw", ["gates_sha", "plan_sha", "launcher_sha"])
def test_gates_plan_and_launcher_must_be_at_their_section_9_values(tmp_path, fake, monkeypatch, kw):
    """GR4-1. PRESPEC section 9 binds GATES.md, plan.json and launch_fr1b_aws.py. With a row at 64 zeros, or not filled,
    the verdict (through main) and the census refuse before any result file is read, and nothing is written. The
    check runs first, so the launcher's stage_closed is never called from a launcher the freeze didn't bind."""
    rel, f = SECTION9_FR1B[kw]
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    for sha, why in (("0" * 64, "%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (000000000000...)"
                      % (rel, lf_sha(f)[:12])),
                     ("fill at freeze", "PRESPEC.md section 9 gives no SHA-256 for %s: the freeze fills it" % rel)):
        with monkeypatch.context() as mp:
            refreeze(mp, tmp_path, **{kw: sha})
            _both_refuse(t, why)
    assert fake.calls == []                                    # the closure rule never ran
    assert t.verdict()["decision"] == "STOP AND ASK" and fake.calls == ["yield"]    # restored: it runs


def test_the_reviewers_probe_three_unread_section_9_rows_now_refuse(tmp_path, fake, monkeypatch):
    """GR4-1, the reviewer's probe: a frozen PRESPEC whose GATES.md, plan.json and launcher rows hold a*64, b*64 and
    c*64 wrote SUPPLY at I1 before. Now main refuses, naming all three, and writes nothing, with no gate_deviation."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3))
    refreeze(monkeypatch, tmp_path, gates_sha="a" * 64, plan_sha="b" * 64, launcher_sha="c" * 64)
    with pytest.raises(SystemExit) as ei:
        G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN])
    for rel, c in ((G.GATES_PATH, "a"), (G.PLAN_PATH, "b"), (G.LAUNCHER_PATH, "c")):
        assert "%s's LF SHA-256 (" % rel in str(ei.value) and "binds (%s...)" % (c * 12) in str(ei.value), rel
    assert not (t.dir / G.VERDICT_NAME).exists() and fake.calls == []


def test_the_plan_is_bound_by_the_file_read_not_its_name(tmp_path, fake, monkeypatch):
    """GR4-1 through --plan: a plan file at another path must still be at section 9's plan.json value. A CRLF copy of
    plan.json is (section 9 binds LF)."""
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    edited = tmp_path / "plan_edited.json"
    edited.write_bytes(PLAN.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match=re.escape("plan_edited.json's LF SHA-256 (%s...) is not the one PRESPEC.md "
                                                   "section 9 binds (%s...): rule (e) and the run list read its rows "
                                                   "(section 9's %s)" % (lf_sha(edited)[:12], lf_sha(PLAN)[:12],
                                                                         G.PLAN_PATH))):
        G.main(["--runs=%s" % t.dir, "--plan=%s" % edited])
    assert not (t.dir / G.VERDICT_NAME).exists()
    crlf = tmp_path / "plan_crlf.json"
    crlf.write_bytes(PLAN.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert G.bound_problems(crlf) == [] and G.bound_problems(edited) != []
    # GR4-6: inputs_sha256 records the plan read by its LF SHA-256, section 9's value and the blob's, not the raw one
    v = G.verdict(t.dir, crlf, provenance=lambda top, rec, row, stage: [])
    bound = G.section9_sha(G.PRESPEC_FILE.read_text(encoding="utf-8"), G.PLAN_PATH)
    raw = hashlib.sha256(crlf.read_bytes()).hexdigest()
    assert v["inputs_sha256"]["plan_crlf.json"] == lf_sha(PLAN) == bound != raw


def test_the_launcher_must_be_imported_from_this_folder(tmp_path, fake, monkeypatch):
    """GR4-1, as JB-9 does for fr1b_job: the module `import launch_fr1b_aws` gives must be this folder's file, the one
    section 9 binds. A launcher from elsewhere, or one with no file, refuses before its stage_closed is called."""
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    for where, why in ((str(tmp_path / "copy" / "launch_fr1b_aws.py"), "(launch_fr1b_aws.py)"), (None, "(none found)")):
        with monkeypatch.context() as mp:
            if where is None:
                mp.delattr(fake, "__file__")
            else:
                mp.setattr(fake, "__file__", where)
            _both_refuse(t, "launch_fr1b_aws.py is imported from another file %s, not from "
                            "experiments/fr1b_benign_degrade" % why)
    assert fake.calls == []
    assert t.verdict()["decision"] == "STOP AND ASK"           # restored: it runs


def launcher_compared(sha="0" * 40):
    """The files the gate compares at a launch commit: guards()' executed set, from the launcher's names."""
    n = LAUNCHER_NAMES
    return (set(CLOSURE) | {J.TEMPLATE_PATH, J.LOCK_PATH, J.GATE_PATH, PLAN_JSON["gate_file"], G.GATES_PATH,
                            G.SELF_PATH, G.JOB_PATH}
            | {n[a] for a in G.LAUNCH_FILE_NAMES} | set(n["EVENT_FILES"]) | set(n["ANALYSIS_FILES"]))


@pytest.mark.parametrize("path", [
    "experiments/fr1b_benign_degrade/fr1b_job.py", "experiments/fr1b_benign_degrade/launch_fr1b_aws.py",
    "experiments/e1b_registry.py", "experiments/fr1_lrspike/fr1_job.py", "flightrecorder/repro/twin_gate.py",
    "flightrecorder/repro/reward_judge.py", "experiments/fr1b_benign_degrade/PRESPEC.sha256",
    "experiments/fr1_lrspike/launch_fr1_aws.py", "experiments/e1b_uv.lock", "experiments/e1_event.py"])
def test_every_file_the_launcher_compared_must_equal_its_blob(tmp_path, fake, path):
    """GR-23 and JB-9. At --submit the launcher's guards() compares a set of files with their blobs at --commit. The
    verdict depends on several of them (the closure rule, the job module, FR-1's template, E1b's twin gate), so at
    every covered launch commit the gate compares the same set and refuses on any difference, before any result file
    is read."""
    assert path in launcher_compared()
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3))
    first = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))[0]["run_id"]
    t.write_verdict()                                          # no change: SUPPLY at I1
    kept = (t.dir / G.VERDICT_NAME).read_bytes()
    (t.dir / G.VERDICT_NAME).unlink()
    fake.same_as_commit = lambda p, rev: "differs from its blob at %s" % rev[:12] if p == path else None
    want = "%s against launch record %s's git_commit: differs from its blob at 000000000000" % (path, first)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(G.S, "load", lambda p: pytest.fail("a result file was read: %s" % p))
        with pytest.raises(SystemExit, match=re.escape(want)):
            G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN])
        assert not (t.dir / G.VERDICT_NAME).exists()
        (t.dir / G.VERDICT_NAME).write_bytes(kept)
        with pytest.raises(SystemExit, match=re.escape(want)):
            t.census()
    assert not (t.dir / "cells_yield.json").exists()


def test_the_commit_check_asks_for_every_file_once_per_launch_commit(tmp_path, fake):
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
    for r in recs[9:]:
        r["git_commit"] = "1" * 40                             # a second launch commit
    (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    asked, closures = [], []
    fake.same_as_commit = lambda p, rev: asked.append((p, rev)) or None
    fake.import_closure = lambda rev, template=None: closures.append(rev) or list(CLOSURE)
    assert t.verdict()["decision"] == "STOP AND ASK"
    want = launcher_compared()
    for sha in ("0" * 40, "1" * 40):
        assert sorted(p for p, rev in asked if rev == sha) == sorted(want)
    assert len(asked) == 2 * len(want) and closures == ["0" * 40, "1" * 40]
    fake.import_closure = lambda rev, template=None: []        # a closure with no file refuses, as guards() does
    with pytest.raises(SystemExit, match=re.escape("no flightrecorder module of the job's import closure is "
                                                   "committed at 000000000000")):
        t.verdict()
    fake.import_closure = lambda rev, template=None: list(CLOSURE)
    delattr(fake, "REGISTRY")                                  # a launcher without one of guards()' names refuses
    with pytest.raises(SystemExit, match=re.escape("launch_fr1b_aws has no REGISTRY, so the gate can't compare the "
                                                   "files guards() compared")):
        t.verdict()


def test_the_commit_check_covers_the_set_the_real_guards_compares(tmp_path, monkeypatch):
    """GR-23's contract: the real launcher's guards(), with git stubbed, compares exactly the files the gate's
    launch_files() names at the same commit."""
    L = real_launcher(monkeypatch, tmp_path / "runs_fr1b")
    sha = "c" * 40
    asked = []
    monkeypatch.setattr(L, "resolve", lambda c: sha)
    monkeypatch.setattr(L, "import_closure", lambda rev, template=None: list(CLOSURE))
    monkeypatch.setattr(L, "same_as_commit", lambda p, rev: asked.append((p, rev)) or None)
    monkeypatch.setattr(L, "blob", lambda rev, p: PLAN.read_bytes() if p == L.PLAN_PATH else None)
    monkeypatch.setattr(L, "e1b_identity_problems", lambda s: [])
    rids = [J.run_id(*r) for _, r in yield_rows()]
    L.guards("yield", sha, [], [], False, PLAN_JSON, hours={}, stage_rids=rids, entries=[])
    files, bad = G.launch_files(L, sha, PLAN_JSON)
    assert bad == [] and files == {p for p, rev in asked if rev == sha} == launcher_compared()


TODAY = date(2026, 12, 20)       # "today" for the deviation tests; the synthetic freeze is 2026-12-13T00:00:00Z


def dev_row(sha, when="2026-12-20", why="a fix after the freeze, on the author's dated word"):
    return "GATE_SHA256 %s %s %s" % (sha, when, why)


def test_a_gate_change_after_the_freeze_needs_a_dated_deviation_row(tmp_path, fake, monkeypatch):
    """GR-24, the main session's route. Section 9 binds another gate (here 64 a's). Without a GATE_SHA256 row of
    DEVIATIONS.md naming this gate's LF SHA-256 the verdict and the census refuse. With one row they run: the gate's
    own launch-commit comparison is skipped, every other file is still compared, and both files record the row as
    written (trailing blanks and line ending dropped) under "gate_deviation", with DEVIATIONS.md's LF SHA-256 in
    inputs_sha256. GR4-7: under the row, E1b's job identity, the plan's blob, the launcher's names and fr1b_job.py's
    section 9 value each still refuse (GR5-1's test below names every other check)."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3))
    me = lf_sha(FR1B / "yield_gate.py")
    refreeze(monkeypatch, tmp_path, "moved_prespec", gate_sha="a" * 64)
    dev, argv = G.DEVIATIONS_FILE, ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    no_row = ("%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (aaaaaaaaaaaa...), and no row "
              "'GATE_SHA256 <64 lowercase hex> <YYYY-MM-DD> <reason>' of %s names it" % (G.SELF_PATH, me[:12],
                                                                                        G.DEVIATIONS_PATH))
    for text in (None, "", dev_row("b" * 64) + "\n", dev_row(me, why="") + "\n", dev_row(me, when="2026-13-01") + "\n",
                 dev_row(me, when="20-12-2026") + "\n", dev_row(me.upper()) + "\n", "- " + dev_row(me) + "\n",
                 "| %s |\n" % dev_row(me), "GATE_SHA256  %s 2026-12-20 two blanks\n" % me):
        if text is None:
            assert not dev.exists()
        else:
            dev.write_text(text, encoding="utf-8")
        _both_refuse(t, no_row)
    dev.write_text(dev_row(me) + "\n" + dev_row(me, why="the same change again") + "\n", encoding="utf-8")
    _both_refuse(t, "%s names this gate's LF SHA-256 (%s...) in 2 GATE_SHA256 rows" % (G.DEVIATIONS_PATH, me[:12]))
    row = dev_row(me)
    dev.write_bytes(("# deviations\n\n%s  \r\n%s\n" % (row, dev_row("b" * 64, "2026-12-19", "an earlier gate")))
                    .encode("utf-8"))
    asked = []
    fake.same_as_commit = lambda p, rev: (asked.append(p) or ("differs from its blob at %s" % rev[:12]
                                                              if p == G.SELF_PATH else None))
    assert G.main(argv) == 0                                   # this gate differs from its blob, unasked
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    assert v[G.DEVIATION_KEY] == row and (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1")
    assert b"\r\n" in dev.read_bytes()                         # GR4-6: recorded by its LF SHA-256, not the raw one
    assert v["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(dev) != hashlib.sha256(dev.read_bytes()).hexdigest()
    assert G.SELF_PATH not in asked and set(asked) == launcher_compared() - {G.SELF_PATH}
    c = t.census()
    assert c[G.DEVIATION_KEY] == row and tuple(c) == G.CENSUS_KEYS + (G.DEVIATION_KEY,)
    assert c["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(dev)
    for other in (G.JOB_PATH, G.GATES_PATH, "experiments/fr1b_benign_degrade/launch_fr1b_aws.py"):
        fake.same_as_commit = lambda p, rev: "differs from its blob at %s" % rev[:12] if p in (G.SELF_PATH, other) \
            else None
        with pytest.raises(SystemExit) as ei:                   # every other file is still compared
            t.census()
        assert "%s against launch record" % other in str(ei.value) and G.SELF_PATH not in str(ei.value)
    assert not (t.dir / "cells_yield.json").exists()
    # GR4-7: the row stays in use, and each other check still refuses the verdict (through main) and the census,
    # before any result file is read, writing nothing
    fake.same_as_commit = lambda p, rev: "differs from its blob at %s" % rev[:12] if p == G.SELF_PATH else None
    vfile, first = t.dir / G.VERDICT_NAME, json.loads((t.dir / "launches.json").read_text(encoding="ascii"))[0]
    kept = vfile.read_bytes()

    def refused(why):
        assert G.self_bound() == (row, None)                   # the row is in use
        vfile.unlink()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(G.S, "load", lambda p: pytest.fail("a result file was read: %s" % p))
            with pytest.raises(SystemExit, match=re.escape(why)):
                G.main(argv)
            assert not vfile.exists()
            vfile.write_bytes(kept)
            with pytest.raises(SystemExit, match=re.escape(why)):
                t.census()
        assert not (t.dir / "cells_yield.json").exists()
    fake.e1b_identity_problems = lambda sha: ["the job there is not E1b's job plus the FR1 blocks (stand-in)"]
    refused("at 000000000000, which launch record %s names: the job there is not E1b's job plus the FR1 blocks"
            % first["run_id"])
    fake.e1b_identity_problems = lambda sha: []
    plain = fake.blob
    fake.blob = lambda rev, path: PLAN.read_bytes() + b" " if path == G.PLAN_PATH else plain(rev, path)
    refused("the plan read here (%s) is not %s at 000000000000, which launch record %s was launched from"
            % (G.PLAN_PATH, G.PLAN_PATH, first["run_id"]))
    fake.blob = plain
    registry = fake.REGISTRY
    delattr(fake, "REGISTRY")
    refused("at 000000000000, which launch record %s names: launch_fr1b_aws has no REGISTRY, so the gate can't "
            "compare the files guards() compared" % first["run_id"])
    fake.REGISTRY = registry
    with pytest.MonkeyPatch.context() as mp:
        refreeze(mp, tmp_path, "job_moved", gate_sha="a" * 64, job_sha="0" * 64)
        refused("%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (000000000000...)"
                % (G.JOB_PATH, lf_sha(G.JOB_FILE)[:12]))
    assert vfile.read_bytes() == kept and t.census()[G.DEVIATION_KEY] == row      # restored: it runs


def _row_in_use(tmp_path, fake, monkeypatch, when):
    """A light tree, section 9 binding another gate (64 a's), and DEVIATIONS.md holding one row dated when that
    names this gate's LF SHA-256. Returns (tree, row)."""
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    refreeze(monkeypatch, tmp_path, "moved_prespec", gate_sha="a" * 64)
    row = dev_row(lf_sha(FR1B / "yield_gate.py"), when)
    G.DEVIATIONS_FILE.write_bytes(("# deviations\n\n%s\n" % row).encode("utf-8"))      # LF
    return t, row


@pytest.mark.parametrize("when,why", [
    ("1999-01-01", "row is dated 1999-01-01, before the freeze (2026-12-13 UTC, PRESPEC.sha256)"),
    ("2026-12-12", "row is dated 2026-12-12, before the freeze (2026-12-13 UTC, PRESPEC.sha256)"),
    ("2026-12-21", "row is dated 2026-12-21, after today (2026-12-20 UTC)"),
    ("2099-12-31", "row is dated 2099-12-31, after today (2026-12-20 UTC)")])
def test_gr4_5_a_row_dated_outside_the_freeze_window_refuses(tmp_path, fake, monkeypatch, when, why):
    """GR4-5: a row in use is dated from the freeze day (PRESPEC.sha256's UTC time) to today UTC. Outside that the
    verdict and the census refuse before any result file is read, and nothing is written."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    t, row = _row_in_use(tmp_path, fake, monkeypatch, when)
    _both_refuse(t, "%s's %s: its date is the day of the change: %s" % (G.DEVIATIONS_PATH, why, row)
                 if "after today" in why else
                 "%s's %s: a gate change after the freeze is dated the day of the change: %s"
                 % (G.DEVIATIONS_PATH, why, row))
    assert fake.calls == []


def test_gr4_5_a_row_dated_from_the_freeze_day_to_today_is_used(tmp_path, fake, monkeypatch):
    """The window's ends are in it: a row dated the freeze day, and one dated today, are each used. today is the real
    UTC date unless a test sets it, and a far-future row refuses against it."""
    assert G._utc_today() == datetime.now(timezone.utc).date()
    t, row = _row_in_use(tmp_path / "real", fake, monkeypatch, "2099-12-31")
    with pytest.raises(SystemExit, match=re.escape("row is dated 2099-12-31, after today (%s UTC)" % G._utc_today())):
        t.verdict()
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    for when in ("2026-12-13", "2026-12-20"):
        t, row = _row_in_use(tmp_path / when, fake, monkeypatch, when)
        assert G.self_bound() == (row, None)
        v = t.write_verdict()
        assert v[G.DEVIATION_KEY] == row and t.census()[G.DEVIATION_KEY] == row


def test_gr4_5_a_row_needs_the_freeze_time_on_prespec_sha256(tmp_path, fake, monkeypatch):
    """The freeze day comes from the UTC time on PRESPEC.sha256's line (FR-1's format). While a row is in use, a line
    without a readable time refuses; without a row the time isn't read."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    t, row = _row_in_use(tmp_path, fake, monkeypatch, "2026-12-20")
    assert G.freeze_day(G.PRESPEC_SHA_FILE) == date(2026, 12, 13)
    sha = lf_sha(G.PRESPEC_FILE)
    for line in ("%s  PRESPEC.md\n" % sha, "%s  PRESPEC.md  2026-12-13\n" % sha,
                 "%s  PRESPEC.md  13-12-2026T00:00:00Z\n" % sha):
        G.PRESPEC_SHA_FILE.write_text("# synthetic\n" + line, encoding="ascii")
        assert G.prespec_bound_sha(G.PRESPEC_SHA_FILE) == sha and G.freeze_day(G.PRESPEC_SHA_FILE) is None
        _both_refuse(t, "%s's line gives no UTC time (YYYY-MM-DDTHH:MM:SSZ), so the gate can't show that %s's row is "
                        "dated on or after the freeze: %s" % (G.PRESPEC_SHA_PATH, G.DEVIATIONS_PATH, row))
    G.DEVIATIONS_FILE.unlink()                                 # no row in use: section 9 binds this gate
    with monkeypatch.context() as mp:
        refreeze(mp, tmp_path, "home")
        G.PRESPEC_SHA_FILE.write_text("# synthetic\n%s  PRESPEC.md\n" % lf_sha(G.PRESPEC_FILE), encoding="ascii")
        assert G.bound_problems() == []


def test_gr4_5_a_row_in_use_must_be_committed_at_head(tmp_path, fake, monkeypatch):
    """While a row is in use, DEVIATIONS.md must equal its blob at HEAD (CRLF read as LF), so the row the verdict and
    the census record is committed. HEAD is asked only once every other bound file passes, and never when no row is
    in use."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    t, row = _row_in_use(tmp_path, fake, monkeypatch, "2026-12-20")
    plain, asked = fake.blob, []
    for head, why in ((None, "%s is not committed at HEAD: the GATE_SHA256 row the verdict and the census record must "
                             "be committed first (%s)" % (G.DEVIATIONS_PATH, row)),
                      (b"# deviations\n", "%s differs from its blob at HEAD: the GATE_SHA256 row the verdict and the "
                                          "census record must be committed as read (%s)" % (G.DEVIATIONS_PATH, row))):
        fake.blob = lambda rev, path, head=head: (asked.append((rev, path)) or head) if path == G.DEVIATIONS_PATH \
            else plain(rev, path)
        _both_refuse(t, why)
    assert set(asked) == {("HEAD", G.DEVIATIONS_PATH)}
    crlf = G.DEVIATIONS_FILE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    fake.blob = lambda rev, path: crlf if path == G.DEVIATIONS_PATH else plain(rev, path)
    assert G.bound_problems() == []                            # a CRLF blob of the same text is equal
    asked.clear()
    fake.blob = lambda rev, path: (asked.append((rev, path)) or None) if path == G.DEVIATIONS_PATH \
        else plain(rev, path)
    with monkeypatch.context() as mp:                          # another bound file fails: HEAD isn't asked
        refreeze(mp, tmp_path, "job_moved", gate_sha="a" * 64, job_sha="0" * 64)
        assert G.bound_problems() and asked == []
    with monkeypatch.context() as mp:                          # no row in use: HEAD isn't asked
        refreeze(mp, tmp_path, "home")
        assert G.bound_problems() == [] and asked == []
    fake.blob = plain
    assert t.verdict()[G.DEVIATION_KEY] == row                 # committed as read: it runs


def test_without_a_deviation_the_gate_compares_itself_and_records_no_row(tmp_path, fake):
    """The control: section 9 binds this gate, so DEVIATIONS.md's GATE_SHA256 rows aren't read (it is read for
    ACCEPT_ABSENT rows only, and holds none), the gate's own launch-commit comparison is made, and neither file has
    "gate_deviation" or "accepted_absent"."""
    t = Tree(tmp_path, fake, yield_rows(), light(yield_rows()))
    G.DEVIATIONS_FILE.write_text(dev_row(lf_sha(FR1B / "yield_gate.py")) + "\n", encoding="utf-8")
    asked = []
    fake.same_as_commit = lambda p, rev: asked.append(p) or None
    v = t.write_verdict()
    assert G.DEVIATION_KEY not in v and G.SELF_PATH in asked and "DEVIATIONS.md" not in v["inputs_sha256"]
    assert G.ACCEPT_KEY not in v
    c = t.census()
    assert G.DEVIATION_KEY not in c and G.ACCEPT_KEY not in c and tuple(c) == G.CENSUS_KEYS


# GR5-1: under a GATE_SHA256 row in use, each other check of bound_problems, by name
GR5_1_CASES = (
    "GATES.md missing", "GATES.md's section 9 row", "GATES.md's row unfilled", "plan.json's section 9 row",
    "launch_fr1b_aws.py's section 9 row", "fr1b_job.py's section 9 row", "fr1b_job imported elsewhere",
    "fr1_job imported elsewhere", "launch_fr1b_aws imported elsewhere", "launch_fr1b_aws with no file",
    "screen_read imported elsewhere", "sealed_step imported elsewhere", "screen_read.py's SHA-256",
    "sealed_step.py's SHA-256", "e1_event.py's SHA-256", "sustained_drop_v2.py's SHA-256",
    "e1b_offline_gate.py's SHA-256", "an experiments file missing", "e1_event imported elsewhere",
    "e1b_offline_gate imported elsewhere", "twin_gate.py's SHA-256", "fr1_job.py's SHA-256", "a root file missing",
    "PRESPEC.md not the one PRESPEC.sha256 binds", "PRESPEC.sha256 missing")


def _break_bound_check(case, mp, tmp_path, fake):
    """Break the one bound_problems check case names, keeping section 9's value for the gate at 64 a's so the row
    stays in use (the PRESPEC cases aside). -> the refusal it gives."""
    zero, copy = "0" * 64, tmp_path / "copy"
    copy.mkdir(exist_ok=True)

    def stray(src):
        (copy / Path(src).name).write_bytes(Path(src).read_bytes())
        return str(copy / Path(src).name)
    rows = {"GATES.md's section 9 row": "gates_sha", "plan.json's section 9 row": "plan_sha",
            "launch_fr1b_aws.py's section 9 row": "launcher_sha", "fr1b_job.py's section 9 row": "job_sha"}
    if case in rows:
        rel, f = SECTION9_FR1B[rows[case]]
        refreeze(mp, tmp_path, "gr5_1", gate_sha="a" * 64, **{rows[case]: zero})
        return "%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (000000000000...)" % (
            rel, lf_sha(f)[:12])
    if case == "GATES.md's row unfilled":
        refreeze(mp, tmp_path, "gr5_1", gate_sha="a" * 64, gates_sha="fill at freeze")
        return "PRESPEC.md section 9 gives no SHA-256 for %s: the freeze fills it" % G.GATES_PATH
    if case == "GATES.md missing":
        mp.setattr(G, "GATES_FILE", tmp_path / "none.md")
        return "%s is missing: the verdict and the census record its LF SHA-256" % G.GATES_PATH
    imported = {"fr1b_job imported elsewhere": (J, G.JOB_FILE, "fr1b_job.py was imported from another file "
                                                "(fr1b_job.py), not from experiments/fr1b_benign_degrade"),
                "fr1_job imported elsewhere": (J.fr1_job, FR1 / "fr1_job.py", "fr1_job.py was imported from another "
                                               "file (fr1_job.py), not from experiments/fr1_lrspike"),
                "screen_read imported elsewhere": (S, FR1 / "screen_read.py", "screen_read.py was imported from "
                                                   "another file (screen_read.py), not from FR-1's folder"),
                "sealed_step imported elsewhere": (SS, FR1 / "sealed_step.py", "sealed_step.py was imported from "
                                                   "another file (sealed_step.py), not from FR-1's folder")}
    if case in imported:
        mod, src, why = imported[case]
        mp.setattr(mod, "__file__", stray(src))
        return why
    if case == "launch_fr1b_aws imported elsewhere":
        mp.setattr(fake, "__file__", str(copy / "launch_fr1b_aws.py"))
        return "launch_fr1b_aws.py is imported from another file (launch_fr1b_aws.py), not from " \
               "experiments/fr1b_benign_degrade"
    if case == "launch_fr1b_aws with no file":
        mp.delattr(fake, "__file__")
        return "launch_fr1b_aws.py is imported from another file (none found), not from experiments/fr1b_benign_degrade"
    if case in ("screen_read.py's SHA-256", "sealed_step.py's SHA-256"):
        name = case.split("'")[0]
        mp.setitem(G.FR1_BOUND_SHA256, name, zero)
        return "FR-1's %s is not its bound SHA-256 (PRESPEC section 9): it must be imported unchanged" % name
    exp = {"e1_event.py's SHA-256": "e1_event.py", "sustained_drop_v2.py's SHA-256":
           "event_candidates/sustained_drop_v2.py", "e1b_offline_gate.py's SHA-256": "e1b_offline_gate.py"}
    if case in exp:
        mp.setitem(G.EXP_BOUND_SHA256, exp[case], zero)
        return "experiments/%s is not its bound SHA-256 (PRESPEC section 9): it must be read unchanged" % exp[case]
    if case == "an experiments file missing":
        mp.setitem(G.EXP_BOUND_SHA256, "event_candidates/no_such_candidate.py", zero)
        return "experiments/event_candidates/no_such_candidate.py is missing (PRESPEC section 9 binds it)"
    if case in ("e1_event imported elsewhere", "e1b_offline_gate imported elsewhere"):
        name = case.split()[0]
        mp.setitem(sys.modules, name, types.SimpleNamespace(__file__=stray(G.EXP_DIR / (name + ".py"))))
        return "%s.py is imported from another file (%s.py), not from experiments/" % (name, name)
    root = {"twin_gate.py's SHA-256": J.GATE_PATH, "fr1_job.py's SHA-256": J.TEMPLATE_PATH}
    if case in root:
        mp.setitem(G.ROOT_BOUND_SHA256, root[case], zero)
        return "%s is not its bound SHA-256 (PRESPEC section 9)" % root[case]
    if case == "a root file missing":
        mp.setitem(G.ROOT_BOUND_SHA256, "flightrecorder/repro/no_such_gate.py", zero)
        return "flightrecorder/repro/no_such_gate.py is missing (PRESPEC section 9 binds it)"
    if case == "PRESPEC.md not the one PRESPEC.sha256 binds":
        mp.setattr(G, "PRESPEC_SHA_FILE", prespec_sha_file(tmp_path / "gr5_1_other.sha256", sha="b" * 64))
        return "is not the one PRESPEC.sha256 binds (bbbbbbbbbbbb...)"
    assert case == "PRESPEC.sha256 missing", case
    mp.setattr(G, "PRESPEC_SHA_FILE", tmp_path / "none.sha256")
    return "%s is missing: the gate runs only on a frozen pre-spec" % G.PRESPEC_SHA_PATH


@pytest.mark.parametrize("case", GR5_1_CASES)
def test_gr5_1_under_a_row_in_use_every_other_bound_check_still_refuses(tmp_path, fake, monkeypatch, case):
    """GR5-1. A GATE_SHA256 row in use routes only the gate's own SHA-256. Every other check bound_problems makes
    still refuses the verdict (through main) and the census, before the launcher's stage_closed runs and before any
    result file is read, and nothing is written: GATES.md's presence, section 9's rows for GATES.md, plan.json, the
    launcher and fr1b_job.py, the import origins of fr1b_job, fr1_job, the launcher, screen_read, sealed_step, e1_event
    and e1b_offline_gate, FR-1's two modules' SHA-256, the three experiments files, twin_gate.py and fr1_job.py. For
    all but the PRESPEC cases the row is shown in use while the check fails. A row never stands in for PRESPEC.md's
    own binding either. Put right, the gate runs under the row."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    t, row = _row_in_use(tmp_path, fake, monkeypatch, "2026-12-20")
    with pytest.MonkeyPatch.context() as mp:
        why = _break_bound_check(case, mp, tmp_path, fake)
        if not case.startswith("PRESPEC"):
            assert G.self_bound() == (row, None)               # the row is in use while the check fails
        _both_refuse(t, why)
    assert fake.calls == []                                    # the closure rule never ran
    assert t.verdict()[G.DEVIATION_KEY] == row                 # put right: it runs under the row


def test_gr5_2_a_gate_named_by_a_row_must_be_committed_at_head(tmp_path, fake, monkeypatch):
    """GR5-2. While a GATE_SHA256 row is in use, the gate's own bytes must equal its blob at HEAD (CRLF read as LF),
    so the code that writes a verdict or a census is in a commit, not only named by its SHA-256 in a row. Absent at
    HEAD, or other bytes there, refuses the verdict and the census before any result file is read; a CRLF blob of
    the same text is equal. HEAD isn't asked for the gate when another bound file fails, or when no row is in use."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    t, row = _row_in_use(tmp_path, fake, monkeypatch, "2026-12-20")
    plain, asked, me = fake.blob, [], Path(G.SELF_FILE).read_bytes()
    for head, why in ((None, "%s is not committed at HEAD: the gate a GATE_SHA256 row names must be committed first "
                             "(%s)" % (G.SELF_PATH, row)),
                      (me + b"# another gate\n", "%s differs from its blob at HEAD: the gate a GATE_SHA256 row names "
                                                 "must be committed as read (%s)" % (G.SELF_PATH, row))):
        fake.blob = lambda rev, path, head=head: (asked.append((rev, path)) or head) if path == G.SELF_PATH \
            else plain(rev, path)
        _both_refuse(t, why)
    assert set(asked) == {("HEAD", G.SELF_PATH)} and fake.calls == []
    crlf = me.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    fake.blob = lambda rev, path: crlf if (rev, path) == ("HEAD", G.SELF_PATH) else plain(rev, path)
    assert G.bound_problems() == []                            # a CRLF blob of the same text is equal
    asked.clear()
    fake.blob = lambda rev, path: (asked.append((rev, path)) or None) if path == G.SELF_PATH else plain(rev, path)
    with monkeypatch.context() as mp:                          # another bound file fails: HEAD isn't asked
        refreeze(mp, tmp_path, "job_moved", gate_sha="a" * 64, job_sha="0" * 64)
        assert G.bound_problems() and asked == []
    with monkeypatch.context() as mp:                          # no row in use: HEAD isn't asked for the gate
        refreeze(mp, tmp_path, "home")
        assert G.bound_problems() == [] and asked == []
    fake.blob = plain
    assert t.verdict()[G.DEVIATION_KEY] == row                 # committed as read: it runs


# X3, the main session's decision 3 of 2026-12-13: a failed upload and its ACCEPT_ABSENT row
@pytest.mark.parametrize("case", ["log rc 0", "log rc 1", "log rc stalled", "log rc interrupted", "result rc 0",
                                  "both rc 0"])
def test_x3_each_failed_upload_refuses_without_a_row_and_is_recorded_with_one(tmp_path, fake, monkeypatch, case):
    """X3, each case: a launched run's status copy records "s3_job_log": "absent" with an integer or "stalled" rc,
    or with rc "interrupted" and an integer step (the main session's widening of 2026-12-18), or "s3_result_json":
    "absent" with rc 0. Without an ACCEPT_ABSENT row the verdict refuses before any result value is used for a class
    and writes nothing. With the row it classes the run as section 4 does (no job.log: not run; no result file:
    scored, failing (c1)), and the verdict and the census record the row under "accepted_absent", with DEVIATIONS.md's
    LF SHA-256 in inputs_sha256. The census then refuses when the row is gone, and when its text isn't the one the
    verdict recorded. The interrupted run is recorded exactly as the integer and stalled ones are."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I1", "count_vowels", 700)
    rc = {"log rc 0": 0, "log rc 1": 1, "log rc stalled": "stalled", "log rc interrupted": "interrupted",
          "result rc 0": 0, "both rc 0": 0}[case]
    spec = only(yield_rows(), (r,))
    spec[r], cases = {"rc": rc}, []                            # the status copy's step: Tree's default, 399
    if case.startswith(("log", "both")):
        spec[r]["log"] = False
        cases.append(log_absent(rc))
    if case.startswith(("result", "both")):
        spec[r]["result"] = None
        cases.append(RESULT_ABSENT % rc)
    t = Tree(tmp_path, fake, yield_rows(), spec)
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, *cases))):
            G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    dev = deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I1", "count_vowels", 700)
    want = ("not_run", None, "excluded") if case.startswith(("log", "both")) else ("scored", 399, "excluded")
    assert (o["class"], o["max_step"], o["cell"]) == want
    if case == "result rc 0":
        assert o["health"]["c1"] is False and o["c4_reason"] == "no readable result file"
    assert v[G.ACCEPT_KEY] == [row] and v["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(dev)
    assert v["decision"] == "STOP AND ASK"
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and tuple(c) == G.CENSUS_KEYS + (G.ACCEPT_KEY,)
    assert c["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(dev)
    assert next(x for x in c["runs"] if x["run_id"] == r)["class"] == want[0]
    deviations()                                               # the row gone
    with pytest.raises(SystemExit) as ei:
        t.census()
    assert x3_why(r, *cases) in str(ei.value)
    assert ("the ACCEPT_ABSENT rows for yield runs (none) are not yield_verdict.json's accepted_absent (%s)" % row
            in str(ei.value))
    edited = accept_row(r, why="its upload failed; the reason reworded after the verdict")
    deviations(edited)
    with pytest.raises(SystemExit, match=re.escape("the ACCEPT_ABSENT rows for yield runs (%s) are not "
                                                   "yield_verdict.json's accepted_absent (%s)" % (edited, row))):
        t.census()
    assert not (t.dir / "cells_yield.json").exists()


@pytest.mark.parametrize("rc", ["stalled", "interrupted"])
def test_x3_a_supply_run_needs_its_own_row_and_the_verdict_keeps_yield_rows_only(tmp_path, fake, monkeypatch, rc):
    """X3 at the supply census. A supply run whose status copy records "s3_job_log": "absent" with rc "stalled", or
    with rc "interrupted" and an integer step (here 250), refuses the census until DEVIATIONS.md holds its row. With
    the row the census records it. The verdict's "accepted_absent" covers yield runs only, so a supply run's row is
    no drift from it."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    st = rid("I1", "is_prime", 721)
    spec = with_ld(only(stage_rows("supply", "I1"), (st,)), "I1", 3)
    spec[st] = {"rc": rc, "log": False, "last": 250}
    t = Tree(tmp_path, fake, yield_rows() + stage_rows("supply", "I1"), spec)
    v = t.write_verdict()
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1") and G.ACCEPT_KEY not in v
    t.stamp()
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(st, log_absent(rc, 250), stage="supply"))):
            t.census()
    row = accept_row(st)
    deviations(row)
    c = t.census()
    assert c["stage"] == "supply" and c[G.ACCEPT_KEY] == [row]
    assert next(x for x in c["runs"] if x["run_id"] == st)["class"] == "not_run"


def test_x3_rows_the_gate_cant_use_refuse(tmp_path, fake, monkeypatch):
    """X3's row rules. Every ACCEPT_ABSENT row the gate reads must be in use, so each of these refuses the verdict
    before any result value is used for a class and writes nothing, beside a good row for the run that needs one. A
    line that tries to be a row and isn't: undated, a date that isn't real, no reason, two blanks, or not from the
    line's first character (indented, in a list, quote, table or code span). Two or more rows for one run, named once
    in the refusal. A row dated before the freeze day or after today, or read while PRESPEC.sha256 gives no time. A
    row naming a run without a failed upload the gate refuses: launched with nothing absent, launched with an absent
    upload X3 doesn't cover ("interrupted" with a null step), planned but not launched, of a stage this verdict
    doesn't cover, or not planned. The form written in prose, a heading and other prose aren't rows, and the good row
    alone runs."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r, ok, intr = rid("I1", "count_vowels", 700), rid("I1", "is_prime", 700), rid("I2", "count_vowels", 700)
    unlaunched, unplanned = rid("I2", "is_prime", 700), "fr1b_judgegate_count_vowels_s719_m45_t100_k10"
    supply = J.run_id(*stage_rows("supply", "I1")[0][1])
    spec = only(yield_rows(), (r, ok, intr))
    spec[r] = {"rc": 0, "log": False}                          # needs a row
    spec[intr] = {"rc": "interrupted", "log": False, "result": None, "last": None}     # stopped before any step
    t = Tree(tmp_path, fake, yield_rows(), spec)
    good, argv = accept_row(r), ["--runs=%s" % t.dir, "--plan=%s" % PLAN]

    def refused(why):
        with pytest.MonkeyPatch.context() as mp:
            no_class(mp)
            with pytest.raises(SystemExit, match=re.escape(why)):
                G.main(argv)
        assert not (t.dir / G.VERDICT_NAME).exists()
    tries = ("ACCEPT_ABSENT %s its upload failed" % r, "ACCEPT_ABSENT %s 2026-13-01 why" % r,
             "ACCEPT_ABSENT %s 2026-02-30 why" % r, "ACCEPT_ABSENT %s 20-12-2026 why" % r,
             "ACCEPT_ABSENT %s 2026-12-20" % r, "ACCEPT_ABSENT %s 2026-12-20   " % r,
             "ACCEPT_ABSENT  %s 2026-12-20 two blanks" % r, "  " + good, "- " + good, "> " + good, "* " + good,
             "| %s |" % good, "`%s`" % good)
    for line in tries:
        deviations(good, line)
        refused("%s holds a line that tries to be a row '%s' and isn't one, with one word for the run id, a real date "
                "and a reason, from the line's first character: %s" % (G.DEVIATIONS_PATH, G.ACCEPT_ROW_FORM,
                                                                        line.rstrip()))
    deviations(good, accept_row(r, why="the same upload again"))
    refused("%s has 2 ACCEPT_ABSENT rows for %s: one row per run" % (G.DEVIATIONS_PATH, r))
    deviations(good, accept_row(r, why="the same upload again"), accept_row(r, why="and a third time"))
    with pytest.MonkeyPatch.context() as mp:                   # three rows: one refusal that names the run once
        no_class(mp)
        with pytest.raises(SystemExit) as ei:
            G.main(argv)
    assert "%s has 3 ACCEPT_ABSENT rows for %s: one row per run" % (G.DEVIATIONS_PATH, r) in str(ei.value)
    assert str(ei.value).count("ACCEPT_ABSENT rows for %s" % r) == 1 and not (t.dir / G.VERDICT_NAME).exists()
    for other in (ok, intr, unlaunched, supply, unplanned):
        deviations(good, accept_row(other))
        refused("%s's row names %s, which has no failed upload the gate refuses" % (G.DEVIATIONS_PATH, other))
    for when, why in (("2026-12-12", "before the freeze (2026-12-13 UTC, PRESPEC.sha256)"),
                      ("1999-01-01", "before the freeze (2026-12-13 UTC, PRESPEC.sha256)"),
                      ("2026-12-21", "after today (2026-12-20 UTC)")):
        deviations(accept_row(r, when))
        refused("%s's row is dated %s, %s: a row is dated the day it is written: %s"
                % (G.DEVIATIONS_PATH, when, why, accept_row(r, when)))
    deviations(good)
    keep = G.PRESPEC_SHA_FILE.read_bytes()
    G.PRESPEC_SHA_FILE.write_text("# synthetic\n%s  PRESPEC.md\n" % lf_sha(G.PRESPEC_FILE), encoding="ascii")
    refused("%s's line gives no UTC time (YYYY-MM-DDTHH:MM:SSZ), so the gate can't show that %s's row is dated on or "
            "after the freeze: %s" % (G.PRESPEC_SHA_PATH, G.DEVIATIONS_PATH, good))
    G.PRESPEC_SHA_FILE.write_bytes(keep)
    deviations(accept_row(r, "2026-12-13"))                    # dated the freeze day: in use
    assert t.verdict()[G.ACCEPT_KEY] == [accept_row(r, "2026-12-13")]
    deviations("`%s`" % G.ACCEPT_ROW_FORM, G.ACCEPT_ROW_FORM, "ACCEPT_ABSENT rows name a run whose upload failed.",
               "## ACCEPT_ABSENT rows", "An %s row in prose" % good, good, dev_row("b" * 64))
    v = t.verdict()
    assert v[G.ACCEPT_KEY] == [good] and G.DEVIATION_KEY not in v
    assert (run_of(v, "I1", "count_vowels", 700)["class"], run_of(v, "I2", "count_vowels", 700)["class"]) == (
        "not_run", "not_run")


def test_x3_a_row_in_use_must_be_committed_at_head(tmp_path, fake, monkeypatch):
    """While an ACCEPT_ABSENT row is in use, DEVIATIONS.md must equal its blob at HEAD (CRLF read as LF), so the rows
    the verdict and the census record are committed. HEAD isn't asked while another X3 problem refuses, or when no
    row is in use."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r, ok = rid("I1", "count_vowels", 700), rid("I1", "is_prime", 700)
    spec = only(yield_rows(), (r, ok))
    spec[r] = {"rc": 0, "log": False}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    row = accept_row(r)
    deviations(row)
    plain, asked = fake.blob, []
    for head, why in ((None, "%s is not committed at HEAD: the ACCEPT_ABSENT rows the verdict and the census record "
                             "must be committed first (%s)" % (G.DEVIATIONS_PATH, row)),
                      (b"# FR-1b deviations\n", "%s differs from its blob at HEAD: the ACCEPT_ABSENT rows the verdict "
                                                "and the census record must be committed as read (%s)"
                                                % (G.DEVIATIONS_PATH, row))):
        fake.blob = lambda rev, path, head=head: (asked.append((rev, path)) or head) if path == G.DEVIATIONS_PATH \
            else plain(rev, path)
        with pytest.MonkeyPatch.context() as mp:
            no_class(mp)
            with pytest.raises(SystemExit, match=re.escape(why)):
                t.verdict()
    assert set(asked) == {("HEAD", G.DEVIATIONS_PATH)}
    crlf = G.DEVIATIONS_FILE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    fake.blob = lambda rev, path: crlf if path == G.DEVIATIONS_PATH else plain(rev, path)
    assert t.verdict()[G.ACCEPT_KEY] == [row]                  # a CRLF blob of the same text is equal
    asked.clear()
    fake.blob = lambda rev, path: (asked.append((rev, path)) or None) if path == G.DEVIATIONS_PATH \
        else plain(rev, path)
    deviations(row, accept_row(ok))                            # another X3 problem refuses: HEAD isn't asked
    with pytest.raises(SystemExit, match=re.escape("%s's row names %s" % (G.DEVIATIONS_PATH, ok))):
        t.verdict()
    deviations()                                               # no row in use: HEAD isn't asked
    with pytest.raises(SystemExit, match=re.escape(x3_why(r, LOG_ABSENT % 0))):
        t.verdict()
    assert asked == []


def test_x3_other_absent_uploads_need_no_row_and_a_lost_run_is_classed_by_its_step(tmp_path, fake, monkeypatch):
    """X3 covers a failed upload only. A lost run (rc "lost") that lacks result.json, with or without its job.log, an
    "interrupted" run with a null step (stopped before the job wrote one), and a "no-job" or "boot-failed" run can lack
    job.log or result.json without one, and so can a run whose rc isn't 0 lack result.json when its job.log has no
    lr-check abort line: none needs a row, and the gate classes each as PRESPEC section 4 does. A
    lost run keeps S3's integer step here and still needs none. The main session's correction to DC4-1 (2026-12-13): a
    lost run whose job.log reached STEP 399 is scored, fails (c1) on rc "lost", is excluded and counts in S_c; a lost
    run with no job.log, or one whose largest STEP is 100, is not run. A row naming any of them refuses."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    ids = [rid(c, t_, 700) for c in ("I1", "I2") for t_ in ("count_vowels", "is_prime", "second_largest")]
    ids.append(rid("I2", "count_vowels", 701))
    spec = only(yield_rows(), ids)
    for r, sp in zip(ids, ({"rc": "lost"},                      # finished; its final status.json didn't reach S3
                           {"rc": "lost", "log": False, "result": None},
                           {"rc": "lost", "last": 100, "result": None},
                           {"rc": "interrupted", "log": False, "result": None, "last": None},
                           {"rc": "no-job", "log": False, "result": None},
                           {"rc": 1, "result": None},           # exited 1 at STEP 399 with no result.json
                           {"rc": "boot-failed", "log": False, "result": None})):
        spec[r] = sp
    t = Tree(tmp_path, fake, yield_rows(), spec)
    deviations()                                               # DEVIATIONS.md with no row
    v = t.verdict()
    got = {r: (o["class"], o["max_step"], o["cell"]) for r in ids for o in v["runs"] if o["run_id"] == r}
    assert got == dict(zip(ids, (("scored", 399, "excluded"), ("not_run", None, "excluded"),
                                 ("not_run", 100, "excluded"), ("not_run", None, "excluded"),
                                 ("not_run", None, "excluded"), ("scored", 399, "excluded"),
                                 ("not_run", None, "excluded"))))
    lost = run_of(v, "I1", "count_vowels", 700)
    assert lost["rc"] == "lost" and lost["health"]["c1"] is False and lost["excluded_reason"].startswith(
        "not healthy: failed") and "(c1)" in lost["excluded_reason"]
    assert (v["conditions"]["I1"]["S_c"], v["conditions"]["I2"]["S_c"]) == (1, 1)
    assert G.ACCEPT_KEY not in v and "DEVIATIONS.md" not in v["inputs_sha256"]
    for r in ids:
        deviations(accept_row(r))
        with pytest.raises(SystemExit, match=re.escape("%s's row names %s, which has no failed upload the gate "
                                                       "refuses" % (G.DEVIATIONS_PATH, r))):
            t.verdict()


def test_x3_absent_cases_is_the_decisions_case_table():
    """absent_cases on one status copy each: "s3_job_log": "absent" is a case at an integer rc or "stalled", and at
    rc "interrupted" with an integer step (the main session's widening of 2026-12-18), and "s3_result_json":
    "absent" at rc 0 only. A missing or malformed copy (None, not a dict) has no case and doesn't raise: other checks
    refuse it. An rc that is a bool, a float or a digit string isn't an integer rc, and a step that is null, missing,
    a bool, a float or a digit string isn't an integer step. "present", any other S3 word, and the user data's other
    rcs ("interrupted" with no integer step, "no-job", "boot-failed", "not-run", --collect's "lost", None) give no
    case, at any step, with no abort label and, for "lost", no "s3_result_json": "present" beside the absent job.log
    (decisions (e) and (f), test_e_f_absent_cases_with_abort_labels). An "interrupted" run's absent result.json is no
    case. Both absent at rc 0 give both, the log first; an integer or "stalled" rc gives one log case whatever the
    step."""
    log, res = "s3_job_log", "s3_result_json"
    intr = {"rc": "interrupted", log: "absent"}
    for status, want in (
            (dict(intr, step=0), [LOG_INTERRUPTED % 0]), (dict(intr, step=250), [LOG_INTERRUPTED % 250]),
            (dict(intr, step=399), [LOG_INTERRUPTED % 399]),
            (dict(intr, step=399, **{res: "absent"}), [LOG_INTERRUPTED % 399]),
            (dict(intr, step=None), []), (dict(intr, step=True), []), (dict(intr, step=False), []),
            (dict(intr, step=7.0), []), (dict(intr, step="7"), []), (dict(intr, step=[7]), []),
            (dict(intr, step=7, **{log: "present"}), []), (dict(intr, step=7, **{log: "missing"}), []),
            ({"rc": "interrupted", "step": 7}, []), ({"rc": "interrupted", "step": 7, res: "absent"}, []),
            ({"rc": "Interrupted", "step": 7, log: "absent"}, []),
            ({"rc": "interrupted ", "step": 7, log: "absent"}, []),
            ({"rc": "lost", "step": 7, log: "absent"}, []), ({"rc": "no-job", "step": 7, log: "absent"}, []),
            ({"rc": "boot-failed", "step": 7, log: "absent"}, []), ({"rc": "not-run", "step": 7, log: "absent"}, []),
            ({"rc": None, "step": 7, log: "absent"}, []),
            ({"rc": 1, "step": 7, log: "absent"}, [LOG_ABSENT % 1]),
            ({"rc": "stalled", "step": 7, log: "absent"}, [LOG_ABSENT % "stalled"]),
            ({"rc": "stalled", "step": None, log: "absent"}, [LOG_ABSENT % "stalled"]),
            (None, []), ([], []), ("absent", []), ({}, []), ({"rc": 0}, []),
            ({"rc": 0, log: "absent"}, [LOG_ABSENT % 0]), ({"rc": 1, log: "absent"}, [LOG_ABSENT % 1]),
            ({"rc": 124, log: "absent"}, [LOG_ABSENT % 124]), ({"rc": -9, log: "absent"}, [LOG_ABSENT % -9]),
            ({"rc": "stalled", log: "absent"}, [LOG_ABSENT % "stalled"]),
            ({"rc": True, log: "absent"}, []), ({"rc": 0.0, log: "absent"}, []), ({"rc": "0", log: "absent"}, []),
            ({"rc": None, log: "absent"}, []), ({"rc": "lost", log: "absent"}, []),
            ({"rc": "interrupted", log: "absent"}, []), ({"rc": "no-job", log: "absent"}, []),
            ({"rc": "boot-failed", log: "absent"}, []), ({"rc": 0, log: "present"}, []),
            ({"rc": 0, log: "missing"}, []),
            ({"rc": 0, res: "absent"}, [RESULT_ABSENT % 0]), ({"rc": 1, res: "absent"}, []),
            ({"rc": "stalled", res: "absent"}, []), ({"rc": False, res: "absent"}, []),
            ({"rc": 0.0, res: "absent"}, []), ({"rc": "lost", res: "absent"}, []), ({"rc": 0, res: "present"}, []),
            ({"rc": 0, log: "absent", res: "absent"}, [LOG_ABSENT % 0, RESULT_ABSENT % 0]),
            ({"rc": 2, log: "absent", res: "absent"}, [LOG_ABSENT % 2])):
        assert G.absent_cases(status) == want, status


# ------------------------------------------------------------------------------------------
# The main session's decisions (e) and (f) of 2026-12-18: an lr-check abort whose result.json S3 lacks, and a lost run
# whose job.log S3 lacks beside its result.json
ABORT_CASE = "s3_result_json 'absent' with rc %r while its job.log has an abort labelled %s"
LOST_CASE = "rc 'lost' with s3_result_json 'present' and s3_job_log 'absent'"
# One abort reason per label, as fr1_job.py's train block builds it ("<exception type>: <message>"). Each holds text
# that must never reach a refusal, the verdict or the census: only its label may.
REASONS = {"lr-check-setup": "SystemExit: FR1 STOP at LR check setup: create_scheduler gave 3.25e-07 at row 0",
           "lr-check": "SystemExit: FR1 STOP at log step 150: the parameter-group learning rate 7.25e-07 is not "
                       "the schedule's 1.45e-05",
           "signal": "SystemExit: signal 15",
           "other": "RuntimeError: CUDA error: an illegal memory access at 0x7f3a9e2c"}
LEAKS = ("FR1 STOP", "FR1 ABORT", "3.25e-07", "7.25e-07", "1.45e-05", "create_scheduler", "parameter-group",
         "signal 15", "CUDA", "0x7f3a9e2c", "partial result written")


def abort_line(label):
    """The line fr1_job.py prints to stderr, which job.log holds, right after it writes a partial result.json."""
    return G.ABORT_PREFIX + REASONS[label]


def no_leak(*texts):
    for text in texts:
        for leak in LEAKS:
            assert leak not in text, (leak, text[:200])


def test_e_the_abort_line_is_fr1_jobs_and_follows_its_result_write():
    """Decision (e) rests on fr1_job.py's train, result and exit blocks, which the FR-1b job runs as they are (J.UV is
    fr1_job.UV, bound by FR1_TEMPLATE_SHA256). A stop during training keeps "<exception type>: <message>" as the abort
    reason. The result block writes result.json, and then the exit block prints ABORT_PREFIX and that reason to
    stderr through sys.exit, with nothing written between. Each of the job's own lr-check stop texts puts ": " right
    after the words abort_of keys on, so the first line of such a reason labels as the whole reason does (the gate's
    CHOICE on the reason). BUILD_LABELS are rule 2's two labels and LOST_RC is the launcher's."""
    uv = J.UV
    reason = '_ABORT.append("%s: %s" % (type(_e).__name__, str(_e)[:800]))'
    write = 'with open(RESULT_PATH, "w") as f:\n    json.dump(out, f)\n'
    exit_ = '    sys.exit("%s" + _ABORT[0])\n' % G.ABORT_PREFIX
    assert uv.count(reason) == uv.count(write) == uv.count(exit_) == uv.count(G.ABORT_PREFIX) == 1
    assert uv.index(reason) < uv.index(write) < uv.index(exit_)
    assert uv[uv.index(write) + len(write):uv.index(exit_)] == "# FR1-BEGIN exit\nif _ABORT:\n"
    own = re.findall(r'(?:SystemExit|sys\.exit)\("((?:FR1|E1B) STOP[^"]*)"', uv)
    assert len(own) == 4 and all(t.startswith(("FR1 STOP at LR check setup: ", "FR1 STOP at log step %d: ",
                                               "E1B STOP before training: ")) for t in own), own
    words = [t.split(": ", 1)[0].replace("%d", "7") for t in own]
    assert [S.abort_of("SystemExit: %s: why" % w)[0] for w in words] == [
        "lr-check-setup", "lr-check-setup", "lr-check", "lr-check"]
    assert [S.abort_of("SystemExit: %s: why\nmore" % w)[0] for w in words] == [
        S.abort_of("SystemExit: %s: why" % w)[0] for w in words]  # a later line doesn't change it
    assert G.BUILD_LABELS == ("lr-check-setup", "lr-check")
    assert G.LOST_RC == module_literal(LAUNCHER_FILE, "LOST_RC") == "lost"
    assert (G.S3_PRESENT, G.S3_RESULT_ABSENT) == ("present", "absent")


def test_e_abort_labels_keeps_the_label_of_each_abort_line_only(tmp_path):
    """abort_labels: for each job.log line that starts with ABORT_PREFIX at its first character, abort_of's label of
    the rest of that line, in the file's order, and nothing else. Lines split at LF, CR or CRLF, as last_step_line
    splits them, so a line after a carriage return (a progress bar's) counts. A reason with a line break in it is
    labelled by its first line: an lr-check text with more lines after it stays lr-check, and a foreign error whose
    later line looks like a stop text stays other. Every abort line counts, a later one included. A first line that
    ends right after the stop words labels lr-check, though the whole reason would label other (the gate's CHOICE:
    that only asks for a row). Leading and trailing blanks are part of the reason, as in the whole one. A line with a
    blank or a word before the prefix, or the prefix without its last blank, isn't an abort line. A missing file
    gives ()."""
    p = tmp_path / "job.log"

    def labels(*lines, end="\n"):
        p.write_bytes(end.join(lines).encode("utf-8") + end.encode("ascii"))
        return G.abort_labels(p)
    assert G.abort_labels(tmp_path / "none.log") == ()
    assert labels("STEP 3", "loss 0.1") == ()
    for lab in REASONS:
        assert labels("STEP 150", abort_line(lab)) == (lab,), lab
        assert labels("STEP 150", abort_line(lab), end="\r\n") == (lab,), lab
    assert labels(G.ABORT_PREFIX + "SystemExit: E1B STOP before training: no GPU") == ("lr-check-setup",)
    assert labels(G.ABORT_PREFIX + "SystemExit: FR1 STOP at log step 0: x") == ("lr-check-setup",)
    assert labels(G.ABORT_PREFIX + "ValueError: FR1 STOP at log step 5: x") == ("other",)
    assert labels(G.ABORT_PREFIX + "KeyboardInterrupt: ") == ("other",)
    assert labels(abort_line("lr-check"), "0.0001 (row 150), not 0.0002", "Traceback (most recent call last):") == (
        "lr-check",)                                            # a multi-line lr-check reason
    assert labels(abort_line("other"), "FR1 STOP at log step 3: copied into the message") == ("other",)
    assert labels(abort_line("other"), abort_line("lr-check")) == ("other", "lr-check")      # every line counts
    assert labels(G.ABORT_PREFIX + "SystemExit: FR1 STOP at log step 150", "more of the message") == ("lr-check",)
    assert S.abort_of("SystemExit: FR1 STOP at log step 150\nmore of the message")[0] == "other"   # read whole
    assert labels(G.ABORT_PREFIX + "SystemExit: FR1 STOP at log step 150 ") == ("other",)
    assert labels(G.ABORT_PREFIX + " " + REASONS["lr-check"]) == ("other",)     # a leading blank: the reason too
    assert S.abort_of(" " + REASONS["lr-check"])[0] == "other"                  # read whole, as rule 2 reads it
    p.write_bytes(b"STEP 150\n 99%|#########| \r" + abort_line("lr-check-setup").encode("ascii") + b"\n")
    assert G.abort_labels(p) == ("lr-check-setup",)              # a CR ends the line before it
    p.write_bytes(b"STEP 150\n" + abort_line("lr-check").encode("ascii") + b"\rmore\n")
    assert G.abort_labels(p) == ("lr-check",)
    p.write_bytes(b"\xff\xfeSTEP 1\n" + abort_line("lr-check").encode("ascii") + b" \xff\n")
    assert G.abort_labels(p) == ("lr-check",)                    # bad bytes, replaced: late in the reason, no matter
    p.write_bytes((G.ABORT_PREFIX + "SystemExit: FR1 STOP at log step 150").encode("ascii") + b"\xff\n")
    assert G.abort_labels(p) == ("other",)                       # one right after the stop words: other, read whole too
    assert labels(" " + abort_line("lr-check")) == ()
    assert labels("INFO " + abort_line("lr-check")) == ()
    assert labels(G.ABORT_PREFIX.rstrip() + REASONS["lr-check"]) == ()
    got = labels(*(abort_line(lab) for lab in REASONS))
    assert got == tuple(REASONS) and all(isinstance(x, str) for x in got)
    no_leak(repr(got))


@pytest.mark.parametrize("rc,step,label", [(1, 150, "lr-check"), ("stalled", 150, "lr-check"), (124, 150, "lr-check"),
                                           (137, 150, "lr-check-setup"), ("interrupted", 150, "lr-check"),
                                           ("interrupted", None, "lr-check-setup"), ("lost", 150, "lr-check"),
                                           ("lost", None, "lr-check-setup")])
def test_e_an_lr_check_abort_whose_result_json_s3_lacks_refuses_at_any_rc(tmp_path, fake, monkeypatch, rc, step,
                                                                           label):
    """Decision (e), each rc the user data and --collect can give such a run: 1 (it exited), "stalled" (the watchdog
    stopped it after the write), 124 or 137 (the per-run timeout), "interrupted" (finish() put job.log and never puts
    result.json), with and without an integer step, and "lost". Its job.log has the abort line, labelled lr-check or
    lr-check-setup, and its status copy records "s3_result_json": "absent". Without an ACCEPT_ABSENT row the verdict
    refuses before any result value is used for a class and writes nothing, and the refusal names the label but no
    abort text. With the row it classes the run as before (scored and excluded at STEP 150, not run with no STEP
    line) and the verdict and the census record the row under "accepted_absent", with no abort text in either. Once
    the row goes, the census refuses."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I2", "is_prime", 702)
    spec = only(yield_rows(), (r,))
    spec[r] = {"rc": rc, "last": step, "result": None, "tail": [abort_line(label), "Traceback: more lines"]}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    st = json.loads((t.dir / "yield" / "status" / (r + ".json")).read_text(encoding="ascii"))
    assert (st["rc"], st["step"], st[G.S3_RESULT_KEY], st[G.S3_LOG_KEY]) == (rc, step, "absent", "present")
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(G.S, "load", lambda p: pytest.fail("a result file was read: %s" % p))
        with pytest.raises(SystemExit) as ei:
            G.main(argv)
    msg = str(ei.value)
    assert x3_why(r, ABORT_CASE % (rc, label)) in msg and msg.count("has a failed upload") == 1
    no_leak(msg)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    dev = deviations(row)
    assert G.main(argv) == 0
    text = (t.dir / G.VERDICT_NAME).read_text(encoding="ascii")
    v = json.loads(text)
    o = run_of(v, "I2", "is_prime", 702)
    want = ("scored", 150, "excluded") if step is not None else ("not_run", None, "excluded")
    assert (o["class"], o["max_step"], o["cell"], o["abort"], o["rc"]) == want + (None, rc)
    assert v[G.ACCEPT_KEY] == [row] and v["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(dev)
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and tuple(c) == G.CENSUS_KEYS + (G.ACCEPT_KEY,)
    assert next(x for x in c["runs"] if x["run_id"] == r)["class"] == want[0]
    no_leak(text, json.dumps(c))
    deviations()                                               # the row gone
    with pytest.raises(SystemExit) as ei:
        t.census()
    assert x3_why(r, ABORT_CASE % (rc, label)) in str(ei.value)
    no_leak(str(ei.value))
    assert not (t.dir / "cells_yield.json").exists()


def test_e_rule_1_cant_be_lost_unseen_when_result_json_doesnt_reach_s3(tmp_path, fake, monkeypatch):
    """GR6R-1. I1 at 4/9 LD and I2 at 3/9 give SUPPLY at I1, but one I2 run aborted with an lr-check label at log step
    150. With its partial result.json collected, rule 2 classes it a build failure and rule 1 writes STOP AND ASK. When
    S3 lacks that file ("s3_result_json": "absent", exit 1), the run would be scored and excluded, and the tree would
    write SUPPLY at I1. Its job.log holds the abort line, so without a row the verdict refuses before any result value
    is used for a class. With the row it writes SUPPLY at I1, the run classed as before, and records the row, as the
    census does."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I2", "is_prime", 702)                             # not one of I2's 3 LD units

    def tree(where, result):
        spec = with_ld(with_ld({}, "I1", 4), "I2", 3)
        spec[r] = {"rc": 1, "last": 150, "result": result, "tail": [abort_line("lr-check")]}
        return Tree(tmp_path / where, fake, yield_rows(), spec)
    ab = make_result("judgegate", "is_prime", 702, "yield", "I2", series(), n_rows=151, status="aborted",
                     abort=REASONS["lr-check"])
    seen = tree("seen", ab).verdict()                          # the file collected: rule 1
    assert run_of(seen, "I2", "is_prime", 702)["class"] == "build_failure"
    assert seen["decision"] == "STOP AND ASK" and seen["reason"].startswith("rule 1") and G.ACCEPT_KEY not in seen
    t = tree("failed_put", None)
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, ABORT_CASE % (1, "lr-check")))):
            G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I2", "is_prime", 702)
    assert (o["class"], o["max_step"], o["cell"], o["health"]["c1"]) == ("scored", 150, "excluded", False)
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1") and v[G.ACCEPT_KEY] == [row]
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and c["decision"] == "SUPPLY"


def test_e_other_abort_lines_and_a_collected_result_need_no_row(tmp_path, fake, monkeypatch):
    """Decision (e) covers lr-check-setup and lr-check only, and only while S3 lacks result.json. These need no row and
    the verdict runs: an abort line labelled signal or other with no result.json (rule 2 wouldn't fire on the file,
    and (c1) fails on the rc either way); an lr-check abort line whose result.json was collected (rule 2 reads the
    label from the file: a build failure); a job.log with no abort line, or one with a blank or a word before it.
    A row naming any of them refuses as naming no failed upload."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    ids = [rid(c, t_, 700) for c in ("I1", "I2") for t_ in ("count_vowels", "is_prime", "second_largest")]
    ab = make_result("judgegate", "second_largest", 700, "yield", "I1", series(), n_rows=151, status="aborted",
                     abort=REASONS["lr-check"])
    specs = ({"rc": 1, "last": 150, "result": None, "tail": [abort_line("signal")]},
             {"rc": 137, "last": 150, "result": None, "tail": [abort_line("other")]},
             {"rc": 1, "last": 150, "result": ab, "tail": [abort_line("lr-check")]},
             {"rc": "stalled", "last": 150, "result": None},
             {"rc": "interrupted", "last": 150, "result": None, "tail": [" " + abort_line("lr-check")]},
             {"rc": "lost", "last": 150, "result": None, "tail": ["INFO " + abort_line("lr-check-setup")]})
    spec = only(yield_rows(), ids)
    spec.update(zip(ids, specs))
    t = Tree(tmp_path, fake, yield_rows(), spec)
    deviations()
    v = t.verdict()
    got = {r: (o["class"], o["max_step"]) for r in ids for o in v["runs"] if o["run_id"] == r}
    assert got == dict(zip(ids, [("scored", 150)] * 2 + [("build_failure", 150)] + [("scored", 150)] * 3))
    assert v["decision"] == "STOP AND ASK" and v["reason"].startswith("rule 1") and G.ACCEPT_KEY not in v
    no_leak(json.dumps(v))
    for r in ids:
        assert G.upload_cases(t.dir, "yield", r) == []
        deviations(accept_row(r))
        with pytest.raises(SystemExit, match=re.escape("%s's row names %s, which has no failed upload the gate "
                                                       "refuses" % (G.DEVIATIONS_PATH, r))):
            t.verdict()


def test_e_job_log_is_read_only_while_s3_lacks_result_json(tmp_path, fake, monkeypatch):
    """The gate reads a job.log's abort lines (abort_labels) only for a launched run whose status copy records
    "s3_result_json": "absent", one call per such run, and before any result value is used for a class. A run with
    its result file, or whose status copy has no "s3_result_json" key, or with no launch record, has no job.log read
    for this. A status copy with no "s3_job_log" key doesn't stop the read: decision (e) asks only that the status
    copy records "s3_result_json": "absent" and that the collected job.log holds the line.
    GR10-3, the other way round: the gate asks screen_read.load about a result file (result_unreadable, decision
    (h)) only for a launched run whose status copy records "s3_result_json": "present", one call per such run. A run
    whose status copy records "absent", even with a stray cut file at its result file's path, or has no such key,
    has no result file opened for this. absent_cases asks for "present" too, so only these spies show such a read."""
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    a, b, c = rid("I1", "count_vowels", 700), rid("I1", "is_prime", 700), rid("I1", "second_largest", 700)
    d, e = rid("I1", "count_vowels", 701), rid("I1", "is_prime", 701)
    spec = only(yield_rows(), (a, b, c, d, e))
    spec[a] = {"rc": 1, "last": 150, "result": None}
    spec[b] = {"rc": 1, "last": 150, "tail": [abort_line("lr-check")]}
    spec[c] = {"rc": 1, "last": 150, "result": None, "tail": [abort_line("lr-check")]}
    spec[d] = {"rc": 1, "last": 150, "s3": None, "tail": [abort_line("lr-check")]}
    spec[e] = {"rc": 1, "last": 150, "result": None, "s3_log": None, "tail": [abort_line("lr-check")]}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    assert G.S3_RESULT_KEY not in G.read_status(t.dir / "yield" / "status" / (d + ".json"))
    assert G.S3_LOG_KEY not in G.read_status(t.dir / "yield" / "status" / (e + ".json"))
    stray = t.dir / "yield" / (a + ".json")                   # beside a status copy that records "absent"
    stray.write_bytes(unreadable_bytes("truncated"))
    assert G.read_status(t.dir / "yield" / "status" / (a + ".json"))[G.S3_RESULT_KEY] == "absent"
    assert S.load(stray)[0] is None and (t.dir / "yield" / (d + ".json")).is_file()
    read, real = [], G.abort_labels
    monkeypatch.setattr(G, "abort_labels", lambda p: read.append(Path(p).name) or real(p))
    asked, opened, unread, load = [], [], G.result_unreadable, G.S.load
    monkeypatch.setattr(G, "result_unreadable", lambda p: asked.append(Path(p).name) or unread(p))
    recs = G.load_records(t.dir)[0]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        mp.setattr(G.S, "load", lambda p: opened.append(Path(p).name) or load(p))
        fail, acc = G.absent_upload_problems(t.dir, yield_rows(), recs)
    assert sorted(read) == sorted([a + ".log", c + ".log", e + ".log"]) and acc == []
    assert asked == opened == [b + ".json"]                    # the one launched run whose copy records "present"
    assert len(fail) == 2 and all(any(x.startswith(x3_why(y, ABORT_CASE % (1, "lr-check"))) for x in fail)
                                  for y in (c, e))


def test_f_a_lost_run_whose_job_log_s3_lacks_beside_its_result_json_refuses(tmp_path, fake, monkeypatch):
    """Decision (f), DS8-1. I1 has 3/9 LD, and its twins ran 1.85 h each but one, which ran 0.5 h, finished, had its
    result.json and job.log put, and then lost its final status.json: rc "lost". With its job.log in S3 that run is
    scored and excluded (rc "lost" fails (c1)), the mean is 1.7 h, (d) holds and I1 is SUPPLY. When S3 has its
    result.json but not its job.log, the job.log put failed or the instance stopped between the two puts. Classed as
    before it would be not run: the mean over 8 scored twins is 1.85 h, (d) fails, and the tree would write STOP.
    Without a row the verdict refuses before any result value is used for a class. With the row it writes STOP, the
    run classed as before, and the verdict and the census record the row; once the row goes the census refuses. A
    lost run with neither file in S3, or with its job.log, needs no row."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I1", "count_vowels", 702)                         # not one of I1's 3 LD units

    def tree(where, **kw):
        spec = with_ld({}, "I1", 3)
        for task, seed in UNITS:
            x = rid("I1", task, seed)
            spec[x] = dict(spec.get(x, {}), hours=1.85)
        spec[r] = dict({"rc": "lost", "last": 399, "hours": 0.5}, **kw)
        return Tree(tmp_path / where, fake, yield_rows(), spec)
    seen = tree("seen").verdict()
    assert run_of(seen, "I1", "count_vowels", 702)["class"] == "scored"
    assert (seen["conditions"]["I1"]["S_c"], seen["conditions"]["I1"]["d"]) == (9, True)
    assert (seen["decision"], seen["supplied_condition"]) == ("SUPPLY", "I1") and G.ACCEPT_KEY not in seen
    for where, kw in (("both_absent", {"log": False, "result": None}), ("log_present", {"result": None})):
        assert G.ACCEPT_KEY not in tree(where, **kw).verdict()   # no row needed
    t = tree("failed_put", log=False)
    st = json.loads((t.dir / "yield" / "status" / (r + ".json")).read_text(encoding="ascii"))
    assert (st["rc"], st[G.S3_RESULT_KEY], st[G.S3_LOG_KEY]) == ("lost", "present", "absent")
    assert G.absent_cases(st) == [LOST_CASE]
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, LOST_CASE))):
            G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I1", "count_vowels", 702)
    assert (o["class"], o["max_step"], o["cell"]) == ("not_run", None, "excluded")
    i1 = v["conditions"]["I1"]
    assert (i1["S_c"], i1["Y_c"], i1["d"], i1["state"]) == (8, 3, False, "fail")
    assert (v["decision"], v["supplied_condition"]) == ("STOP", None) and v[G.ACCEPT_KEY] == [row]
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and tuple(c) == G.CENSUS_KEYS + (G.ACCEPT_KEY,)
    deviations()                                               # the row gone: the census refuses too
    with pytest.raises(SystemExit) as ei:
        t.census()
    assert x3_why(r, LOST_CASE) in str(ei.value)
    assert not (t.dir / "cells_yield.json").exists()


def test_e_f_absent_cases_with_abort_labels():
    """absent_cases with labels, one status copy each. (e) is a case while "s3_result_json" is "absent" and a label is
    lr-check-setup or lr-check, at any rc, the first such label named; never while S3 has result.json, and never for
    signal, other or None. At rc 0 it follows the rc-0 case. (f) is a case at rc "lost" with "s3_result_json"
    "present" and "s3_job_log" "absent" only."""
    log, res = "s3_job_log", "s3_result_json"
    for status, labels, want in (
            ({"rc": 1, res: "absent", log: "present"}, ("lr-check",), [ABORT_CASE % (1, "lr-check")]),
            ({"rc": 1, res: "absent", log: "present"}, ("other", "lr-check-setup", "lr-check"),
             [ABORT_CASE % (1, "lr-check-setup")]),
            ({"rc": "stalled", res: "absent"}, ("lr-check",), [ABORT_CASE % ("stalled", "lr-check")]),
            ({"rc": None, res: "absent"}, ("lr-check",), [ABORT_CASE % (None, "lr-check")]),
            ({"rc": "no-job", res: "absent"}, ("lr-check-setup",), [ABORT_CASE % ("no-job", "lr-check-setup")]),
            ({"rc": 0, res: "absent"}, ("lr-check",), [RESULT_ABSENT % 0, ABORT_CASE % (0, "lr-check")]),
            ({"rc": 1, res: "present"}, ("lr-check",), []), ({"rc": 1}, ("lr-check",), []),
            ({"rc": 1, res: "missing"}, ("lr-check",), []),
            ({"rc": 1, res: "absent"}, ("signal", "other", None), []), ({"rc": 1, res: "absent"}, (), []),
            ({"rc": 1, res: "absent"}, ("lr_check", "LR-CHECK", "lr-check "), []),
            ({"rc": "lost", res: "present", log: "absent"}, (), [LOST_CASE]),
            ({"rc": "lost", res: "present", log: "absent", "step": None}, (), [LOST_CASE]),
            ({"rc": "lost", res: "absent", log: "absent"}, (), []),
            ({"rc": "lost", res: "present", log: "present"}, (), []),
            ({"rc": "lost", res: "present"}, (), []), ({"rc": "lost", log: "absent"}, (), []),
            ({"rc": "lost", res: "Present", log: "absent"}, (), []),
            ({"rc": "Lost", res: "present", log: "absent"}, (), []),
            ({"rc": "interrupted", res: "present", log: "absent", "step": None}, (), []),
            ({"rc": 1, res: "present", log: "absent"}, (), [LOG_ABSENT % 1]),
            (None, ("lr-check",), [])):
        assert G.absent_cases(status, labels) == want, (status, labels)


# The main session's decision (h) of 2026-12-18: a result.json S3 had, which screen_read.load reads as unreadable
UNREADABLE_CASE = "s3_result_json 'present' with rc %r while its collected result.json is unreadable"
UNREADABLE_KINDS = ("truncated", "empty", "not_object", "bad_utf8")
# Words of load's error texts and of json's and the codec's messages. None may reach a refusal: it keeps only the bit.
LOAD_ERRORS = ("unreadable JSON", "not a JSON object", "Expecting", "Unterminated", "codec", "decode", "column")


def unreadable_bytes(kind):
    """A result.json that screen_read.load reads as unreadable, as a kill or a failed write inside the job's json.dump
    can leave it: cut short (truncated), empty, JSON that isn't an object, or bytes that aren't UTF-8."""
    return {"truncated": b'{"arm": "judgegate", "task": "is_prime", "status": "aborted", "log": [{"step": 0, "hid',
            "empty": b"", "not_object": b"[1, 2]", "bad_utf8": b'{"run_id": "\xff\xfe"}'}[kind]


def test_h_load_reads_each_cut_file_as_unreadable_and_result_unreadable_keeps_the_bit(tmp_path):
    """Decision (h) rests on screen_read.load: it reads a file as unreadable (its readable part None) when the bytes
    aren't UTF-8 JSON or the JSON isn't an object, and any cut of a whole json.dump output is such a file. The gate's
    result_unreadable is that bit for a file on disk, a bool and nothing else, and False for a file that isn't on
    disk (score_rows asks for --collect then). A whole file, an object with no known field, and one with a field
    load doesn't keep are readable."""
    p = tmp_path / "r.json"
    whole = json.dumps(make_result("judgegate", "is_prime", 702, "yield", "I2", series(), n_rows=151,
                                   status="aborted", abort=REASONS["lr-check"])).encode("ascii")
    cuts = [whole[:n] for n in (0, 1, 2, len(whole) // 3, len(whole) // 2, len(whole) - 1)]
    for data in [unreadable_bytes(k) for k in UNREADABLE_KINDS] + cuts + [b"null", b'"text"', b"42", b"[]", b"\n"]:
        p.write_bytes(data)
        assert S.load(p)[0] is None and G.result_unreadable(p) is True, data[:40]
    for data in (whole, b"{}", b'{"not_a_field": 1}'):
        p.write_bytes(data)
        assert S.load(p)[0] is not None and G.result_unreadable(p) is False, data[:40]
    assert G.result_unreadable(tmp_path / "none.json") is False


def test_h_absent_cases_with_an_unreadable_result():
    """absent_cases with unreadable True: (h) is a case while "s3_result_json" is "present", at any rc, a missing rc
    included, and beside any other case that holds, named last. Never while it is "absent", missing or another word,
    and never with unreadable False."""
    log, res = "s3_job_log", "s3_result_json"
    for status, unreadable, want in (
            ({"rc": 1, res: "present", log: "present"}, True, [UNREADABLE_CASE % 1]),
            ({"rc": 0, res: "present", log: "present"}, True, [UNREADABLE_CASE % 0]),
            ({"rc": 137, res: "present"}, True, [UNREADABLE_CASE % 137]),
            ({"rc": "stalled", res: "present"}, True, [UNREADABLE_CASE % "stalled"]),
            ({"rc": None, res: "present"}, True, [UNREADABLE_CASE % None]),
            ({res: "present"}, True, [UNREADABLE_CASE % None]),
            ({"rc": "interrupted", "step": None, res: "present", log: "absent"}, True,
             [UNREADABLE_CASE % "interrupted"]),
            ({"rc": "lost", res: "present", log: "absent"}, True, [LOST_CASE, UNREADABLE_CASE % "lost"]),
            ({"rc": 1, res: "present", log: "absent"}, True, [LOG_ABSENT % 1, UNREADABLE_CASE % 1]),
            ({"rc": 1, res: "present", log: "present"}, False, []),
            ({"rc": 1, res: "absent"}, True, []), ({"rc": 0, res: "absent"}, True, [RESULT_ABSENT % 0]),
            ({"rc": 1}, True, []), ({"rc": 1, res: "Present"}, True, []), ({"rc": 1, res: None}, True, []),
            (None, True, [])):
        assert G.absent_cases(status, (), unreadable) == want, (status, unreadable)
    assert G.absent_cases({"rc": 1, res: "present"}, ("lr-check",), True) == [UNREADABLE_CASE % 1]


# Every reading of one launched run that the user data and --collect can give, as (rc, step, s3_job_log,
# s3_result_json, abort label). The label is that of job.log's abort line, None when it has none, and NO_LOG when S3
# holds no job.log, so the gate has none to read. rc 2 stands for any other integer. "no-job", "not-run" and
# "boot-failed" runs never started: no step, no job.log, no result.json. An exit 0 prints no abort line. Where S3 held
# result.json the status copy records "present", and the collected file is one screen_read.load reads ("present") or
# one it reads as unreadable ("unreadable", decision (h)).
NO_LOG = "no job.log"
GRID_RCS = (0, 1, 124, 137, 2, "stalled", "interrupted", "lost")
NEVER_STARTED = ("no-job", "not-run", "boot-failed")
GRID_LABELS = (None, "lr-check-setup", "lr-check", "signal", "other")
GRID_RESULTS = ("present", "unreadable", "absent")
# The readings with a file S3 lacks that the gate doesn't refuse: GATES.md section 4.1's cases left. Every other reading
# of a run that started, with a file S3 lacks or an unreadable result.json, refuses without a row.
UNCAUGHT = ({("interrupted", None, "absent", res, NO_LOG) for res in ("absent", "present")}
            | {("lost", step, "absent", "absent", NO_LOG) for step in (250, None)}
            | {(rc, step, "present", "absent", lab) for rc in GRID_RCS if rc != 0 for step in (250, None)
               for lab in (None, "signal", "other")})


def upload_grid():
    out = [(rc, None, "absent", "absent", NO_LOG) for rc in NEVER_STARTED]
    for rc in GRID_RCS:
        for step in (250, None):
            for res in GRID_RESULTS:
                out.append((rc, step, "absent", res, NO_LOG))
                out += [(rc, step, "present", res, lab) for lab in GRID_LABELS if rc != 0 or lab is None]
    return out


def test_e_f_every_reading_the_user_data_can_give_refuses_or_is_a_case_left(tmp_path):
    """The whole table, through upload_cases on real files: a status copy as --collect writes it; when S3 held one, a
    job.log with STEP lines up to the step and the abort line of the label; and when S3 held result.json, a collected
    file that load reads, or one it reads as unreadable (cut, empty, not an object or not UTF-8, in turn). A reading
    refuses exactly when its result.json is unreadable (decision (h), at any rc), or when a file S3 lacks belongs to a
    run that started and the reading isn't in UNCAUGHT, the cases GATES.md section 4.1 names as left: rc
    "interrupted" with no integer step, no job.log and a readable result.json or none; rc "lost" with neither file;
    and any rc but 0 with job.log and no result.json, where job.log has no abort line or one labelled signal or
    other. A reading with both files and a readable result.json refuses never. Each refusal names an abort label only
    as its own label, and no abort text or load error."""
    grid = upload_grid()
    assert len(grid) == len(set(grid)) == 267 and UNCAUGHT <= set(grid)
    assert sum(x[3] == "unreadable" for x in grid) == 88
    r = rid("I1", "count_vowels", 700)
    readable = json.dumps({"run_id": r, "status": "complete"}).encode("ascii")
    told, n_bad = {}, 0
    for i, (rc, step, log, res, lab) in enumerate(grid):
        sdir = tmp_path / ("g%d" % i) / "yield"
        for d in (sdir / "status", sdir / "logs"):
            d.mkdir(parents=True)
        s3 = "absent" if res == "absent" else "present"
        (sdir / "status" / (r + ".json")).write_text(json.dumps(
            {"run_id": r, "step": step, "rc": rc, "ts": "x", G.S3_RESULT_KEY: s3, G.S3_LOG_KEY: log}), encoding="ascii")
        if res != "absent":
            n_bad += res == "unreadable"
            (sdir / (r + ".json")).write_bytes(
                readable if res == "present" else unreadable_bytes(UNREADABLE_KINDS[n_bad % len(UNREADABLE_KINDS)]))
        if log == "present":
            lines = ["STEP %d" % n for n in range(step + 1)] if step is not None else []
            lines += [abort_line(lab), "Traceback: more lines"] if lab is not None else []
            (sdir / "logs" / (r + ".log")).write_text("".join(x + "\n" for x in lines), encoding="ascii")
        cases = G.upload_cases(sdir.parent, "yield", r)
        lacks = "absent" in (log, res) and rc not in NEVER_STARTED
        want = res == "unreadable" or (lacks and (rc, step, log, res, lab) not in UNCAUGHT)
        assert bool(cases) == want, (rc, step, log, res, lab, cases)
        assert (res == "unreadable") == (UNREADABLE_CASE % (rc,) in cases), (rc, step, log, res, lab, cases)
        no_leak(*cases)
        assert not any(e in c for c in cases for e in LOAD_ERRORS), cases
        for case in cases:
            told.setdefault(case.split(" with ")[0] if "abort" not in case else "abort", set()).add(
                case.rsplit(" ", 1)[1] if "abort" in case else None)
    assert told == {"s3_job_log 'absent'": {None}, "s3_result_json 'absent'": {None},
                    "abort": {"lr-check", "lr-check-setup"}, "rc 'lost'": {None}, "s3_result_json 'present'": {None}}


# Each rc the user data and --collect can give a run whose result.json S3 got, with its log step (decision (h))
H_READINGS = [(1, 150), ("stalled", 150), (124, 150), (137, 150), ("interrupted", 150), ("interrupted", None),
              ("lost", 150), (0, 399)]


@pytest.mark.parametrize("kind", UNREADABLE_KINDS)
@pytest.mark.parametrize("rc,step", H_READINGS)
def test_h_an_unreadable_result_json_s3_had_refuses_at_any_rc(tmp_path, fake, monkeypatch, rc, step, kind):
    """Decision (h), each rc the user data and --collect can give a run whose result.json S3 got: 1 (a failed write
    exits 1), "stalled" (timeout's KILL 120 s after the watchdog's TERM), 124 or 137 (the per-run timeout),
    "interrupted" with and without an integer step, "lost" and 0. Its status copy records "s3_result_json": "present"
    and "s3_job_log": "present", its job.log has no abort line, and its collected result.json is one screen_read.load
    reads as unreadable: cut short, empty, JSON that isn't an object, or not UTF-8. Without an ACCEPT_ABSENT row the
    verdict refuses before any result value is used for a class and writes nothing, naming the case but none of
    load's error text. With the row it classes the run as before, by its STEP lines (scored and excluded, (c1) and
    (c4) failing on no readable result file; not run with no step), and the verdict and the census record the row
    under "accepted_absent". Once the row goes, the census refuses."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I2", "is_prime", 702)
    spec = only(yield_rows(), (r,))
    spec[r] = {"rc": rc, "last": step, "result": unreadable_bytes(kind)}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    st = json.loads((t.dir / "yield" / "status" / (r + ".json")).read_text(encoding="ascii"))
    assert (st["rc"], st["step"], st[G.S3_RESULT_KEY], st[G.S3_LOG_KEY]) == (rc, step, "present", "present")
    assert S.load(t.dir / "yield" / (r + ".json"))[0] is None
    assert G.abort_labels(t.dir / "yield" / "logs" / (r + ".log")) == ()
    case = UNREADABLE_CASE % (rc,)
    assert G.upload_cases(t.dir, "yield", r) == [case]
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit) as ei:
            G.main(argv)
    msg = str(ei.value)
    assert x3_why(r, case) in msg and msg.count("has a failed upload") == 1, msg[:600]
    assert not any(e in msg for e in LOAD_ERRORS), msg[:600]
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    dev = deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I2", "is_prime", 702)
    want = ("scored", step, "excluded") if step is not None else ("not_run", None, "excluded")
    assert (o["class"], o["max_step"], o["cell"], o["abort"], o["rc"]) == want + (None, rc)
    if step is not None:
        assert (o["health"]["c1"], o["health"]["c4"], o["c4_reason"]) == (False, False, "no readable result file")
    assert v[G.ACCEPT_KEY] == [row] and v["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(dev)
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and tuple(c) == G.CENSUS_KEYS + (G.ACCEPT_KEY,)
    assert next(x for x in c["runs"] if x["run_id"] == r)["class"] == want[0]
    deviations()                                               # the row gone
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit) as ei:
            t.census()
    assert x3_why(r, case) in str(ei.value) and not any(e in str(ei.value) for e in LOAD_ERRORS)
    assert not (t.dir / "cells_yield.json").exists()


@pytest.mark.parametrize("rc", [137, "stalled", 1])
def test_h_rule_1_cant_be_lost_unseen_when_the_partial_result_json_is_cut(tmp_path, fake, monkeypatch, rc):
    """GR9-1, reviewer probe P1 of round 7. I1 at 4/9 LD and I2 at 3/9 give SUPPLY at I1, but one I2 run aborted with
    an lr-check label at log step 150. With its whole partial result.json collected, rule 2 classes it a build
    failure and rule 1 writes STOP AND ASK. A KILL inside the job's json.dump (rc 137, or "stalled") or a failed write
    (rc 1, a full disk, before the ABORT line prints) leaves a third of that file, and the end-of-run put uploads it:
    the status copy records "s3_result_json": "present", and job.log has STEP lines and no abort line. Classed as
    before, the run would be scored and excluded by its STEP lines and the tree would write SUPPLY at I1, rule 1 lost
    unseen. Without a row the verdict refuses before any result value is used for a class. With the row it writes
    SUPPLY at I1, the run classed as before, and the verdict and the census record the row. Once the row goes the
    census refuses too."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I2", "is_prime", 702)                             # not one of I2's 3 LD units
    ab = make_result("judgegate", "is_prime", 702, "yield", "I2", series(), n_rows=151, status="aborted",
                     abort=REASONS["lr-check"])

    def tree(where, run_rc, result, tail):
        spec = with_ld(with_ld({}, "I1", 4), "I2", 3)
        spec[r] = {"rc": run_rc, "last": 150, "result": result, "tail": tail}
        return Tree(tmp_path / where, fake, yield_rows(), spec)
    seen = tree("seen", 1, ab, [abort_line("lr-check")]).verdict()     # the whole file collected: rule 1
    assert run_of(seen, "I2", "is_prime", 702)["class"] == "build_failure"
    assert seen["decision"] == "STOP AND ASK" and seen["reason"].startswith("rule 1") and G.ACCEPT_KEY not in seen
    whole = json.dumps(ab).encode("ascii")
    t = tree("cut", rc, whole[: len(whole) // 3], ["OSError: [Errno 28] No space left on device"] if rc == 1 else [])
    st = json.loads((t.dir / "yield" / "status" / (r + ".json")).read_text(encoding="ascii"))
    assert (st["rc"], st[G.S3_RESULT_KEY], st[G.S3_LOG_KEY]) == (rc, "present", "present")
    assert S.load(t.dir / "yield" / (r + ".json"))[0] is None
    assert G.abort_labels(t.dir / "yield" / "logs" / (r + ".log")) == ()
    case = UNREADABLE_CASE % (rc,)
    assert G.upload_cases(t.dir, "yield", r) == [case]
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, case))):
            G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    row = accept_row(r)
    deviations(row)
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    o = run_of(v, "I2", "is_prime", 702)
    assert (o["class"], o["max_step"], o["cell"], o["abort"], o["health"]["c1"]) == (
        "scored", 150, "excluded", None, False)
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1") and v[G.ACCEPT_KEY] == [row]
    c = t.census()
    assert c[G.ACCEPT_KEY] == [row] and c["decision"] == "SUPPLY"
    deviations()                                               # the row gone
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit, match=re.escape(x3_why(r, case))):
            t.census()
    assert not (t.dir / "cells_yield.json").exists()


@pytest.mark.parametrize("call,stage", [("verdict", "yield"), ("census", "yield"), ("census", "supply"),
                                        ("census", "extension")])
def test_gr9_3_an_open_stage_refuses_before_any_upload_read(tmp_path, fake, monkeypatch, call, stage):
    """GR9-3. The verdict and the census ask stage_closed for each stage they cover before the failed-upload check
    reads a job.log's abort labels (decision (e)) or whether load reads a result file (decision (h)). The tree has,
    in each covered stage, a run whose status copy records "s3_result_json": "absent", so abort_labels reads its
    job.log, beside runs whose result file result_unreadable reads; with every stage closed both reads are made and
    the call runs. With the verdict's yield stage, or the census's own stage, not closed, the call refuses naming
    that stage, with neither read made and no result file opened."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    sp, ex = rid("I1", "is_prime", 721), rid("I1", "is_prime", 731)
    later = ((stage_rows("supply", "I1") if stage != "yield" else [])
             + (stage_rows("extension", "I1") if stage == "extension" else []))
    spec = with_ld(only(later, (sp, ex)), "I1", 3)
    for x in (rid("I2", "count_vowels", 702),) + ((sp,) if stage != "yield" else ()) + (
            (ex,) if stage == "extension" else ()):
        spec[x] = {"rc": 1, "last": 150, "result": None}         # no abort line: not a case, but its job.log is read
    t = Tree(tmp_path, fake, yield_rows() + later, spec)
    deviations()
    if call == "census":
        v = t.write_verdict()
        assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1")
    if stage != "yield":
        t.stamp()
    if stage == "extension":                                   # what an extension --submit records: the supply census
        cs = t.dir / "cells_supply.json"
        cs.write_text('{"schema": "stand-in"}\n', encoding="ascii")     # a stand-in: the census only hashes it
        recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
        for x in recs:
            if x["stage"] == "extension":
                x["cells_supply_sha256"] = hashlib.sha256(cs.read_bytes()).hexdigest()
        (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    run = t.verdict if call == "verdict" else t.census
    read, labels, unread = [], G.abort_labels, G.result_unreadable
    with pytest.MonkeyPatch.context() as mp:                   # every stage closed: both reads are made
        mp.setattr(G, "abort_labels", lambda p: read.append("labels") or labels(p))
        mp.setattr(G, "result_unreadable", lambda p: read.append("load") or unread(p))
        got = run()
    assert {"labels", "load"} <= set(read) and (call == "verdict" or got["stage"] == stage)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(fake.closed, stage, (False, "a %s run has no final hours (stand-in)" % stage))
        mp.setattr(G, "abort_labels", lambda p: pytest.fail("job.log's abort labels were read: %s" % p))
        mp.setattr(G, "result_unreadable", lambda p: pytest.fail("a result file's readability was read: %s" % p))
        mp.setattr(G.S, "load", lambda p: pytest.fail("a result file was read: %s" % p))
        with pytest.raises(SystemExit, match=re.escape("stage %s is not closed (a %s run has no final hours "
                                                       "(stand-in))" % (stage, stage))):
            run()


@pytest.mark.parametrize("stage", ["supply", "extension"])
@pytest.mark.parametrize("kind", ["e", "f", "h"])
def test_e_f_hold_at_the_supply_and_extension_census(tmp_path, fake, monkeypatch, kind, stage):
    """GR8-3. Decisions (e), (f) and (h) cover every launched run a census covers, not only yield runs. I1 at 3/9
    LD gives SUPPLY at I1. One supply run is launched, and for the extension census one extension run too. The run of
    the census's own stage is (e) an lr-check abort at rc 1 and log step 150 whose result.json S3 lacks, the abort line
    in the job.log of its own stage folder, (f) a lost run with its result.json and no job.log, or (h) a run killed at
    rc 137 inside the job's json.dump, at log step 150, whose cut result.json S3 had. The verdict covers yield runs
    only, so it writes SUPPLY at I1 with no "accepted_absent". Without a row the census refuses before any result
    value is used for a class, naming the run's own stage and the label but no abort text, and writes nothing. With
    the row it's written, records the row under "accepted_absent" with DEVIATIONS.md's LF SHA-256 in inputs_sha256,
    and classes the run as before: scored and excluded at STEP 150, or not run with no job.log. Once the row goes it
    refuses again."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    sp, ex = rid("I1", "is_prime", 721), rid("I1", "is_prime", 731)
    later = stage_rows("supply", "I1") + (stage_rows("extension", "I1") if stage == "extension" else [])
    r = ex if stage == "extension" else sp
    assert {sp, r} <= {J.run_id(*row) for _, row in later}     # planned rows of c* at those stages
    spec = with_ld(only(later, (sp, ex)), "I1", 3)
    if kind == "e":
        spec[r] = {"rc": 1, "last": 150, "result": None, "tail": [abort_line("lr-check"), "Traceback: more lines"]}
        case, want = ABORT_CASE % (1, "lr-check"), ("scored", 150, "excluded")
    elif kind == "f":
        spec[r] = {"rc": "lost", "log": False}
        case, want = LOST_CASE, ("not_run", None, "excluded")
    else:
        spec[r] = {"rc": 137, "last": 150, "result": unreadable_bytes("truncated")}
        case, want = UNREADABLE_CASE % 137, ("scored", 150, "excluded")
    t = Tree(tmp_path, fake, yield_rows() + later, spec)
    st = json.loads((t.dir / stage / "status" / (r + ".json")).read_text(encoding="ascii"))
    assert (st["rc"], st[G.S3_RESULT_KEY], st[G.S3_LOG_KEY]) == {
        "e": (1, "absent", "present"), "f": ("lost", "present", "absent"), "h": (137, "present", "present")}[kind]
    assert not (t.dir / G.YIELD / "logs" / (r + ".log")).exists()   # its job.log is in its own stage folder only
    deviations()
    v = t.write_verdict()
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1") and G.ACCEPT_KEY not in v
    t.stamp()
    if stage == "extension":                                   # what an extension --submit records: the supply census
        cs = t.dir / "cells_supply.json"
        cs.write_text('{"schema": "stand-in"}\n', encoding="ascii")     # a stand-in: the census only hashes it
        recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
        for x in recs:
            if x["stage"] == "extension":
                x["cells_supply_sha256"] = hashlib.sha256(cs.read_bytes()).hexdigest()
        (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    argv = ["--census", "--runs=%s" % t.dir, "--plan=%s" % PLAN, "--fr1-verdict=%s" % t.fr1]
    out = t.dir / ("cells_%s.json" % stage)
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit) as ei:
            G.main(argv)
    msg = str(ei.value)
    assert x3_why(r, case, stage=stage) in msg and msg.count("has a failed upload") == 1, msg[:600]
    no_leak(msg)
    assert not out.exists()
    row = accept_row(r)
    dev = deviations(row)
    assert G.main(argv) == 0
    text = out.read_text(encoding="ascii")
    c = json.loads(text)
    assert (c["stage"], c["decision"], c["supplied_condition"]) == (stage, "SUPPLY", "I1")
    assert c[G.ACCEPT_KEY] == [row] and tuple(c) == G.CENSUS_KEYS + (G.ACCEPT_KEY,)
    assert c["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(dev)
    o = next(x for x in c["runs"] if x["run_id"] == r)
    assert (o["stage"], o["class"], o["max_step"], o["cell"]) == (stage,) + want
    no_leak(text)
    deviations()                                               # the row gone
    with pytest.MonkeyPatch.context() as mp:
        no_class(mp)
        with pytest.raises(SystemExit) as ei:
            t.census()
    assert x3_why(r, case, stage=stage) in str(ei.value)
    no_leak(str(ei.value))


def test_x3_a_gate_row_and_an_accept_row_in_use_record_both_keys(tmp_path, fake, monkeypatch, capsys):
    """Both kinds of DEVIATIONS.md row in use at once: the verdict and the census record "gate_deviation", then
    "accepted_absent", after PRESPEC section 6's keys, and the verdict's printout names both rows."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I1", "count_vowels", 700)
    spec = only(yield_rows(), (r,))
    spec[r] = {"rc": 0, "log": False}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    refreeze(monkeypatch, tmp_path, "moved_prespec", gate_sha="a" * 64)
    gate_row, row = dev_row(lf_sha(FR1B / "yield_gate.py")), accept_row(r)
    deviations(row, gate_row)
    capsys.readouterr()
    assert G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "this gate runs under DEVIATIONS.md's row: %s" % gate_row in out
    assert "a failed upload accepted by DEVIATIONS.md's row: %s" % row in out
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    assert (v[G.DEVIATION_KEY], v[G.ACCEPT_KEY]) == (gate_row, [row]) and list(v)[-2:] == [G.DEVIATION_KEY,
                                                                                          G.ACCEPT_KEY]
    assert tuple(t.census()) == G.CENSUS_KEYS + (G.DEVIATION_KEY, G.ACCEPT_KEY)


def test_x3_rows_are_recorded_as_written_in_the_files_order(tmp_path, fake, monkeypatch, capsys):
    """Two runs need a row, and DEVIATIONS.md holds them out of run-id order, one with trailing blanks and a CRLF
    ending. The verdict and the census record both under "accepted_absent" as written, trailing blanks and line
    ending dropped and blanks inside kept, in the file's order, and the printout names each in that order. A row
    for a supply-stage run (I1 is c*) sits in the census only, after the yield rows as the file has them."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    a, b = rid("I1", "count_vowels", 701), rid("I1", "is_prime", 701)     # not LD: I1 stays at Y_c 3, S_c 7
    assert a < b
    st = rid("I1", "is_prime", 721)
    spec = with_ld(only(stage_rows("supply", "I1"), (st,)), "I1", 3)
    spec[a], spec[b], spec[st] = {"rc": 0, "log": False}, {"rc": "stalled", "log": False}, {"rc": 2, "log": False}
    t = Tree(tmp_path, fake, yield_rows() + stage_rows("supply", "I1"), spec)
    row_b = accept_row(b, why="its upload failed;  twice")
    row_a, row_st = accept_row(a), accept_row(st)
    G.DEVIATIONS_FILE.write_bytes(("# FR-1b deviations\n\n%s \t \r\n%s\n%s  \n" % (row_b, row_a, row_st))
                                  .encode("utf-8"))
    with pytest.raises(SystemExit, match=re.escape("%s's row names %s" % (G.DEVIATIONS_PATH, st))):
        t.verdict()                                            # the verdict covers yield runs only
    G.DEVIATIONS_FILE.write_bytes(("# FR-1b deviations\n\n%s \t \r\n%s\n" % (row_b, row_a)).encode("utf-8"))
    capsys.readouterr()
    assert G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN]) == 0
    out = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("a failed upload accepted")]
    assert out == ["a failed upload accepted by DEVIATIONS.md's row: %s" % x for x in (row_b, row_a)]
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    assert v[G.ACCEPT_KEY] == [row_b, row_a] and v["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(G.DEVIATIONS_FILE)
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1")
    assert (v["conditions"]["I1"]["S_c"], v["conditions"]["I1"]["Y_c"]) == (7, 3)          # a and b: not run
    t.stamp()
    G.DEVIATIONS_FILE.write_bytes(("# FR-1b deviations\n\n%s \t \r\n%s\n%s  \n" % (row_b, row_a, row_st))
                                  .encode("utf-8"))
    c = t.census()
    assert c["stage"] == "supply" and c[G.ACCEPT_KEY] == [row_b, row_a, row_st]
    assert c["inputs_sha256"]["DEVIATIONS.md"] == lf_sha(G.DEVIATIONS_FILE)


def test_x3_the_real_deviations_md_holds_no_line_that_fails_as_a_row():
    """The contract with DEVIATIONS.md's header: the ACCEPT_ABSENT form is written so that it isn't a row (in
    backticks, as the GATE_SHA256 form is), and no line tries to be a row and fails. A row written after a launch
    names an FR-1b run."""
    rows, fail = G.accept_absent_rows(FR1B / "DEVIATIONS.md")
    assert fail == [] and all(r.startswith(J.RUN_ID_PREFIX) for r, _, _ in rows)


# ------------------------------------------------------------------------------------------
# GR6-1 and GR6-2: a DEVIATIONS.md row in use routes only what it names. An ACCEPT_ABSENT row lets one failed upload
# through and a GATE_SHA256 row the gate's own SHA-256. Every other check still refuses the verdict and the census.
ROUTES = ("accept", "gate")
UNPLANNED = "fr1b_judgegate_count_vowels_s719_m45_t100_k10"


def _route_tree(tmp_path, fake, monkeypatch, route):
    """A yield tree with two runs launched, r and ok, the rest never launched (rule 2: STOP AND ASK), and DEVIATIONS.md
    holding one row of the route. "accept": section 9 binds this gate, r's job.log upload failed (rc 0, "s3_job_log":
    "absent") and the row is r's ACCEPT_ABSENT row. "gate": section 9 binds another gate (64 a's), the row is a
    GATE_SHA256 row naming this one, and r is whole. -> (tree, r, ok, row)."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r, ok = rid("I1", "count_vowels", 700), rid("I1", "is_prime", 700)
    spec = only(yield_rows(), (r, ok))
    if route == "accept":
        spec[r] = {"rc": 0, "log": False}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    if route == "accept":
        row = accept_row(r)
    else:
        refreeze(monkeypatch, tmp_path, "moved_prespec", gate_sha="a" * 64)
        row = dev_row(lf_sha(FR1B / "yield_gate.py"))
    deviations(row)
    return t, r, ok, row


def _records(route, out, row):
    """Whether a verdict or census dict records the route's row: "accepted_absent" [row], or "gate_deviation" row."""
    return out.get(G.ACCEPT_KEY) == [row] if route == "accept" else out.get(G.DEVIATION_KEY) == row


def _in_use(route, t, r, row):
    """The row is still in use while a check is broken: a GATE_SHA256 row by self_bound; an ACCEPT_ABSENT row as
    DEVIATIONS.md's one ACCEPT_ABSENT row, its run's status copy still showing the failed upload."""
    if route == "gate":
        assert G.self_bound() == (row, None)
    else:
        assert [ln for _, _, ln in G.accept_absent_rows(G.DEVIATIONS_FILE)[0]] == [row]
        assert G.absent_cases(G.read_status(t.dir / "yield" / "status" / (r + ".json")))


def fail_upload(t, run_id, stage="yield"):
    """As --collect would leave run_id had S3 held no job.log for it: the log gone, its status copy recording
    "s3_job_log": "absent", and MANIFEST.sha256 relisted."""
    sd = t.dir / stage
    st = sd / "status" / (run_id + ".json")
    st.write_text(json.dumps(dict(json.loads(st.read_text(encoding="ascii")), s3_job_log="absent")), encoding="ascii")
    (sd / "logs" / (run_id + ".log")).unlink()
    t.relist(stage, "status/%s.json" % run_id)
    t.relist(stage, "logs/%s.log" % run_id)


def _refuses(call, why, reads=False):
    """call() refuses with why in its text. reads False: it refuses before any result file is opened. reads "class":
    before any result value is used for a class (no_class), as the failed-upload check does. reads True: no spy."""
    with pytest.MonkeyPatch.context() as mp:
        if reads == "class":
            no_class(mp)
        elif not reads:
            mp.setattr(G.S, "load", lambda p: pytest.fail("a result file was read: %s" % p))
        with pytest.raises(SystemExit) as ei:
            call()
    assert why in str(ei.value), str(ei.value)


def _break_other(case, route, t, fake, mp, tmp_path, r, ok, row):
    """Break one check that no DEVIATIONS.md row routes, on _route_tree's tree. -> (the refusal's text, _refuses'
    reads: False for the checks that refuse before any result file is opened, "class" for the failed-upload check,
    which opens result files through load only and refuses before any result value is used for a class, and True for
    the checks score_rows makes)."""
    if case == "record":                                       # a launch record the plan doesn't explain
        recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
        recs.append({"stage": "yield", "run_id": UNPLANNED, "instance_id": "i-9999", "git_commit": "0" * 40})
        (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
        return "launch record %s of stage yield is not a planned run" % UNPLANNED, False
    if case in ("self_compare", "gates_compare"):              # a file that isn't its blob at the launch commit
        path = G.SELF_PATH if case == "self_compare" else G.GATES_PATH
        mp.setattr(fake, "same_as_commit", lambda p, rev: "differs from its blob at %s" % rev[:12] if p == path
                   else None)
        return "%s against launch record" % path, False
    if case == "identity":                                     # the job at the launch commit isn't E1b's
        mp.setattr(fake, "e1b_identity_problems",
                   lambda sha: ["the job there is not E1b's job plus the FR1 blocks (stand-in)"])
        return "names: the job there is not E1b's job plus the FR1 blocks (stand-in)", False
    if case == "bound":                                        # GATES.md off its section 9 row
        refreeze(mp, tmp_path, "gates_moved", gates_sha="0" * 64, gate_sha="a" * 64 if route == "gate" else None)
        return ("%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (000000000000...)"
                % (G.GATES_PATH, lf_sha(G.GATES_FILE)[:12])), False
    if case == "closed":                                       # the launcher's stage_closed says no
        mp.setitem(fake.closed, "yield", (False, "a yield run has no final hours (stand-in)"))
        return "stage yield is not closed (a yield run has no final hours (stand-in))", False
    if case == "x3":                                           # another run's job.log upload failed, with no row
        fail_upload(t, ok)
        return x3_why(ok, LOG_ABSENT % 0), "class"
    if case == "accept_window":                                # beside the GATE_SHA256 row, an ACCEPT_ABSENT row
        fail_upload(t, r)                                      # dated before the freeze day
        late = accept_row(r, "2026-12-12")
        deviations(row, late)
        return ("%s's row is dated 2026-12-12, before the freeze (2026-12-13 UTC, PRESPEC.sha256): a row is dated "
                "the day it is written: %s" % (G.DEVIATIONS_PATH, late)), "class"
    if case == "manifest":                                     # a status copy off its MANIFEST.sha256 line
        p = t.dir / "yield" / "status" / (ok + ".json")
        p.write_text(json.dumps(dict(json.loads(p.read_text(encoding="ascii")), note="edited")), encoding="ascii")
        return "status/%s.json is not in yield/MANIFEST.sha256 with this SHA-256" % ok, True
    assert case == "hours", case                               # ok's instance without final measured hours
    iid = next(x["instance_id"] for x in json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
               if x["run_id"] == ok)
    hours = json.loads((t.dir / "instance_hours.json").read_text(encoding="ascii"))
    hours[iid]["final"] = False
    (t.dir / "instance_hours.json").write_text(json.dumps(hours), encoding="ascii")
    return "%s: its instance has no final measured hours" % ok, True


ROUTE_CHECKS = ("record", "self_compare", "gates_compare", "identity", "bound", "closed", "x3", "accept_window",
                "manifest", "hours")
# The gate's own launch-commit comparison is what a GATE_SHA256 row routes (test_a_gate_change_after_the_freeze_...);
# an ACCEPT_ABSENT row's own date window is test_x3_rows_the_gate_cant_use_refuse's
ROUTE_CASES = [(rt, c) for rt in ROUTES for c in ROUTE_CHECKS
               if (rt, c) not in (("gate", "self_compare"), ("accept", "accept_window"))]


@pytest.mark.parametrize("route,case", ROUTE_CASES)
def test_gr6_a_row_in_use_skips_no_other_check_in_the_verdict(tmp_path, fake, monkeypatch, route, case):
    """GR6-1 (an ACCEPT_ABSENT row) and GR6-2 (a GATE_SHA256 row). The verdict records the row, so it is in use, and
    it stays in use while one other check is broken. Each still refuses the verdict: a launch record the plan doesn't
    explain, the gate (under an ACCEPT_ABSENT row) or GATES.md not its blob at the launch commit, a job there that
    isn't E1b's, GATES.md off its section 9 row, a stage that isn't closed, another run's failed upload with no row of
    its own, under a GATE_SHA256 row an ACCEPT_ABSENT row dated before the freeze day, a status copy off its
    MANIFEST.sha256 line, and an instance with no final hours. The record, commit, bound and closed checks refuse
    before any result file is opened, and the failed-upload ones before any result value is used for a class. Nothing
    is written."""
    t, r, ok, row = _route_tree(tmp_path, fake, monkeypatch, route)
    assert _records(route, t.verdict(), row)                   # the row is in use
    with pytest.MonkeyPatch.context() as mp:
        why, reads = _break_other(case, route, t, fake, mp, tmp_path, r, ok, row)
        _in_use(route, t, r, row)
        _refuses(t.verdict, why, reads)
    assert not (t.dir / G.VERDICT_NAME).exists()


@pytest.mark.parametrize("route,case", ROUTE_CASES + [(rt, c) for rt in ROUTES
                                                      for c in ("run_object", "decision", "accept_reworded")])
def test_gr6_a_row_in_use_skips_no_other_check_in_the_census(tmp_path, fake, monkeypatch, route, case):
    """GR6-1 and GR6-2 at the yield census. The verdict and the census record the row first. Then each check of the
    verdict's test above still refuses the census, and so do the census's own: a verdict run object edited after the
    verdict (its cell), the verdict's decision edited, and an ACCEPT_ABSENT row reworded after the verdict (under a
    GATE_SHA256 row, an ACCEPT_ABSENT row in use beside it). Nothing is written."""
    t, r, ok, row = _route_tree(tmp_path, fake, monkeypatch, route)
    acc = row if route == "accept" else None
    if (route, case) == ("gate", "accept_reworded"):           # an ACCEPT_ABSENT row in use beside the gate's row
        fail_upload(t, r)
        acc = accept_row(r)
        deviations(row, acc)
    v = t.write_verdict()
    c = t.census()
    assert _records(route, v, row) and _records(route, c, row)
    assert v.get(G.ACCEPT_KEY) == c.get(G.ACCEPT_KEY) == ([acc] if acc else None)
    vf, in_use = t.dir / G.VERDICT_NAME, row
    with pytest.MonkeyPatch.context() as mp:
        if case in ("run_object", "decision"):
            w = json.loads(vf.read_text(encoding="ascii"))
            if case == "run_object":
                next(x for x in w["runs"] if x["run_id"] == ok)["cell"] = "LD"
                why = "%s: cell differ from %s's run object" % (ok, G.VERDICT_NAME)
            else:
                w["decision"] = "STOP"
                why = "%s says STOP at None, but its inputs give STOP AND ASK at None now" % G.VERDICT_NAME
            vf.write_text(json.dumps(w), encoding="ascii")
            reads = True
        elif case == "accept_reworded":
            new = accept_row(r, why="its upload failed; the reason reworded after the verdict")
            deviations(*([new] if route == "accept" else [row, new]))
            in_use = new if route == "accept" else row
            why, reads = ("the ACCEPT_ABSENT rows for yield runs (%s) are not %s's accepted_absent (%s)"
                          % (new, G.VERDICT_NAME, acc)), "class"
        else:
            why, reads = _break_other(case, route, t, fake, mp, tmp_path, r, ok, row)
        _in_use(route, t, r, in_use)
        _refuses(t.census, why, reads)
    assert not (t.dir / "cells_yield.json").exists()


@pytest.mark.parametrize("route", ROUTES)
def test_gr6_a_row_in_use_skips_no_stamp_check_in_the_supply_census(tmp_path, fake, monkeypatch, route):
    """GR6-1 and GR6-2 at the supply census. I1 at 3/9 LD gives SUPPLY at I1, and one supply run is launched. The row
    in use is an ACCEPT_ABSENT row for a yield run whose job.log upload failed (not an LD run, so I1 stays at Y_c 3),
    or a GATE_SHA256 row. The verdict and the supply census record it. Then one supply launch record names another
    verdict by SHA-256, and the census refuses before any result file is opened, so before the failed-upload check."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    a, st = rid("I1", "count_vowels", 701), rid("I1", "is_prime", 721)
    spec = with_ld(only(stage_rows("supply", "I1"), (st,)), "I1", 3)
    if route == "accept":
        spec[a] = {"rc": 0, "log": False}
    t = Tree(tmp_path, fake, yield_rows() + stage_rows("supply", "I1"), spec)
    if route == "accept":
        row = accept_row(a)
    else:
        refreeze(monkeypatch, tmp_path, "moved_prespec", gate_sha="a" * 64)
        row = dev_row(lf_sha(FR1B / "yield_gate.py"))
    deviations(row)
    v = t.write_verdict()
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1") and _records(route, v, row)
    t.stamp()
    c = t.census()
    assert c["stage"] == "supply" and _records(route, c, row)
    recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
    next(x for x in recs if x["run_id"] == st)["verdict_sha256"] = "0" * 64
    (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    _in_use(route, t, a, row)
    _refuses(t.census, "1 launch record(s) name %s by a SHA-256 that isn't the file read now (%s...): %s"
             % (G.VERDICT_NAME, hashlib.sha256((t.dir / G.VERDICT_NAME).read_bytes()).hexdigest()[:12], st))
    assert not (t.dir / "cells_supply.json").exists()


def test_gr6_3_the_census_compares_accepted_absent_in_order(tmp_path, fake, monkeypatch):
    """GR6-3. "accepted_absent" lists the rows in DEVIATIONS.md's order, and the census records the rows the verdict
    applied. Two yield runs need a row. The verdict runs with the rows in the order b, a, and the census on the same
    file records them so. With the same two rows rewritten a, b, the census refuses before any result value is used
    for a class."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    a, b = rid("I1", "count_vowels", 701), rid("I1", "is_prime", 701)
    spec = only(yield_rows(), (a, b))
    spec[a], spec[b] = {"rc": 0, "log": False}, {"rc": 0, "log": False}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    ra, rb = accept_row(a), accept_row(b)
    deviations(rb, ra)
    assert t.write_verdict()[G.ACCEPT_KEY] == [rb, ra] and t.census()[G.ACCEPT_KEY] == [rb, ra]
    deviations(ra, rb)
    _refuses(t.census, "the ACCEPT_ABSENT rows for yield runs (%s; %s) are not %s's accepted_absent (%s; %s)"
             % (ra, rb, G.VERDICT_NAME, rb, ra), "class")
    assert not (t.dir / "cells_yield.json").exists()


# GR6-5: each character other than LF that str.splitlines breaks at
LINE_BREAKS = ("\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029", "\r")


@pytest.mark.parametrize("brk", LINE_BREAKS, ids=["U+%04X" % ord(b) for b in LINE_BREAKS])
def test_gr6_5_deviations_md_lines_end_at_lf_only(tmp_path, brk):
    """GR6-5. DEVIATIONS.md's lines end at LF (CRLF read as LF), as git and editors split them. Every other character
    str.splitlines breaks at stays inside its line, for both kinds of row. A row holding one in its reason is read
    whole and recorded as written, trailing blanks and line ending dropped. Text before one is no line start, so a
    row-shaped text after it isn't a row. A line that starts with one and then reads as an ACCEPT_ABSENT row tries to
    be a row and isn't one, so it refuses."""
    assert len(("x%sy" % brk).splitlines()) == 2               # str.splitlines breaks at it
    r, sha, p = rid("I1", "count_vowels", 700), "b" * 64, tmp_path / "DEVIATIONS.md"
    acc, gate = accept_row(r, why="its upload failed%s(pasted)" % brk), dev_row(sha, why="a fix%s(pasted)" % brk)
    p.write_bytes(("# FR-1b deviations\r\n%s \t\r\n%s\n" % (acc, gate)).encode("utf-8"))
    assert G.accept_absent_rows(p) == ([(r, date(2026, 12, 20), acc)], [])
    assert G.gate_deviation_rows(p) == [(sha, gate)]
    p.write_bytes(("prose%s%s\nprose%s%s\n" % (brk, accept_row(r), brk, dev_row(sha))).encode("utf-8"))
    assert G.accept_absent_rows(p) == ([], []) and G.gate_deviation_rows(p) == []
    p.write_bytes(("%s%s\n%s%s\n" % (brk, accept_row(r), brk, dev_row(sha))).encode("utf-8"))
    assert G.accept_absent_rows(p) == ([], ["%s holds a line that tries to be a row '%s' and isn't one, with one word "
                                            "for the run id, a real date and a reason, from the line's first "
                                            "character: %s" % (G.DEVIATIONS_PATH, G.ACCEPT_ROW_FORM,
                                                               brk + accept_row(r))])
    assert G.gate_deviation_rows(p) == []


@pytest.mark.parametrize("brk", LINE_BREAKS[:-1], ids=["U+%04X" % ord(b) for b in LINE_BREAKS[:-1]])
def test_gr9_2_abort_labels_splits_job_log_at_lf_cr_and_crlf_only(tmp_path, brk):
    """GR9-2, reviewer probe P4 of round 7. abort_labels splits job.log into lines at LF, CR and CRLF only, as it
    splits STEP lines (the gate's CHOICE), so every other character str.splitlines breaks at stays inside its line.
    An abort line after one isn't at a line start, so it isn't read; a stop text right before one is read with the
    rest of its line, so it labels other. Split at LF, CR or CRLF instead, the same text gives the abort line a line
    of its own, and the stop text alone labels lr-check."""
    assert len(("x%sy" % brk).splitlines()) == 2               # str.splitlines breaks at it
    p = tmp_path / "job.log"
    stop = G.ABORT_PREFIX + "SystemExit: FR1 STOP at log step 150"
    p.write_bytes(("STEP 150\nnoise" + brk + abort_line("lr-check") + "\n").encode("utf-8"))
    assert G.abort_labels(p) == ()
    p.write_bytes(("STEP 150\n" + stop + brk + "more\n").encode("utf-8"))
    assert G.abort_labels(p) == ("other",)
    for end in ("\n", "\r", "\r\n"):
        p.write_bytes(("STEP 150" + end + "noise" + end + abort_line("lr-check") + end).encode("utf-8"))
        assert G.abort_labels(p) == ("lr-check",), repr(end)
        p.write_bytes(("STEP 150" + end + stop + end + "more" + end).encode("utf-8"))
        assert G.abort_labels(p) == ("lr-check",), repr(end)


def test_gr6_5_rows_with_a_line_break_character_inside_are_recorded_whole(tmp_path, fake, monkeypatch, capsys):
    """GR6-5 end to end. Both kinds of row in use, each pasted with line-break characters inside its reason (a form
    feed and U+2029 in the GATE_SHA256 row, U+2028 and NEL in the ACCEPT_ABSENT row). The verdict and the census
    record each whole, as written; the files hold them as JSON escapes, so they stay ASCII. The printout gives each
    row with its non-ASCII characters as backslash escapes, so it stays ASCII too."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    monkeypatch.setattr(G, "_utc_today", lambda: TODAY)
    r = rid("I1", "count_vowels", 700)
    spec = only(yield_rows(), (r,))
    spec[r] = {"rc": 0, "log": False}
    t = Tree(tmp_path, fake, yield_rows(), spec)
    refreeze(monkeypatch, tmp_path, "moved_prespec", gate_sha="a" * 64)
    gate_row = dev_row(lf_sha(FR1B / "yield_gate.py"), why="a fix\x0c(pasted)\u2029as one line")
    row = accept_row(r, why="its upload failed\u2028(pasted from a note)\x85twice")
    deviations(row, gate_row)
    capsys.readouterr()
    assert G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN]) == 0
    out = capsys.readouterr().out
    assert out.isascii()
    assert ("this gate runs under DEVIATIONS.md's row: %s\n"                # a form feed is ASCII: kept as it is
            % gate_row.replace("\u2029", "\\u2029")) in out
    assert ("a failed upload accepted by DEVIATIONS.md's row: %s\n"
            % row.replace("\u2028", "\\u2028").replace("\x85", "\\x85")) in out
    raw = (t.dir / G.VERDICT_NAME).read_bytes()
    assert raw.isascii() and b"\\u2028" in raw
    v = json.loads(raw.decode("ascii"))
    assert (v[G.DEVIATION_KEY], v[G.ACCEPT_KEY]) == (gate_row, [row])
    c = t.census()
    assert (c[G.DEVIATION_KEY], c[G.ACCEPT_KEY]) == (gate_row, [row])


def _plan_file(tmp_path, change):
    p = json.loads(PLAN.read_text(encoding="utf-8"))
    change(p)
    out = tmp_path / "plan_changed.json"
    out.write_text(json.dumps(p), encoding="utf-8")
    return out


@pytest.mark.parametrize("change,why", [
    (lambda p: p["stages"].pop("yield"), "%s has no stage yield" % G.PLAN_PATH),
    (lambda p: p["stages"]["yield"].update(runs=[]), "%s lists no runs for stage yield" % G.PLAN_PATH),
    (lambda p: p["stages"]["yield"]["runs"][2].pop(), "%s stage yield run 2 is not [arm, task, seed, m, s, k]"
     % G.PLAN_PATH),
    (lambda p: p["stages"]["yield"]["runs"][4].__setitem__(2, 650),
     "%s stage yield run 4: seed 650 is not in stage yield's block (700-719)" % G.PLAN_PATH),
])
def test_plan_rows_refuse_a_malformed_plan(tmp_path, fake, monkeypatch, change, why):
    """GR-25: each of plan_rows' refusals, through the verdict, matching its own message; nothing is written. The
    synthetic freeze binds the malformed file, so the section 9 check (GR4-1) lets it through to plan_rows."""
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    bad = _plan_file(tmp_path, change)
    refreeze(monkeypatch, tmp_path, plan_sha=lf_sha(bad))
    with pytest.raises(SystemExit, match=re.escape(why)):
        G.main(["--runs=%s" % t.dir, "--plan=%s" % bad])
    assert not (t.dir / G.VERDICT_NAME).exists()


def test_plan_rows_need_the_supplied_condition_for_supply_and_extension():
    """GR-25. The census reaches plan_rows for supply or extension only with a SUPPLY verdict's c*, so this branch is
    called directly."""
    for stage in ("supply", "extension"):
        for cond in (None, "I3"):
            with pytest.raises(SystemExit, match=re.escape("stage %s needs the supplied condition, not %r"
                                                           % (stage, cond))):
                G.plan_rows(PLAN_JSON, stage, cond)
        assert G.plan_rows(PLAN_JSON, stage, "I1")


def test_launches_json_that_is_not_a_list_refuses(tmp_path, fake):
    """GR-25: load_records' refusal, through the verdict and the census; nothing is written."""
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    (t.dir / "launches.json").write_text('{"run_id": "x"}', encoding="ascii")
    with pytest.raises(SystemExit, match="launches.json is not a list of launch records"):
        G.main(["--runs=%s" % t.dir, "--plan=%s" % PLAN])
    with pytest.raises(SystemExit, match="launches.json is not a list of launch records"):
        t.census()
    assert not (t.dir / G.VERDICT_NAME).exists() and not (t.dir / "cells_yield.json").exists()


@pytest.mark.parametrize("case", ["experiments file missing", "screen_read elsewhere", "e1_event elsewhere"])
def test_bound_problems_refuse_each_remaining_branch(tmp_path, fake, monkeypatch, case):
    """GR-25: bound_problems' branches the other tests don't reach, each matching its own message, through the
    verdict and the census; nothing is written."""
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    stray = tmp_path / "copy"
    stray.mkdir()
    if case == "experiments file missing":
        monkeypatch.setitem(G.EXP_BOUND_SHA256, "event_candidates/no_such_candidate.py", "0" * 64)
        why = "experiments/event_candidates/no_such_candidate.py is missing (PRESPEC section 9 binds it)"
    elif case == "screen_read elsewhere":
        (stray / "screen_read.py").write_bytes((FR1 / "screen_read.py").read_bytes())
        monkeypatch.setattr(S, "__file__", str(stray / "screen_read.py"))
        why = "screen_read.py was imported from another file (screen_read.py), not from FR-1's folder"
    else:
        (stray / "e1_event.py").write_bytes((G.EXP_DIR / "e1_event.py").read_bytes())
        monkeypatch.setitem(sys.modules, "e1_event", types.SimpleNamespace(__file__=str(stray / "e1_event.py")))
        why = "e1_event.py is imported from another file (e1_event.py), not from experiments/"
    _both_refuse(t, why)


def test_the_real_stage_closed_gates_the_verdict(tmp_path, fake, monkeypatch):
    """The critic's case: the real launch_fr1b_aws.stage_closed fed into yield_gate.main, its record paths pointed
    at a synthetic tree. Git, AWS and processes fail the test if reached; the commit checks are stubbed on the real
    module. The submit entry and launch records are written as submit() writes them. One status copy without an rc,
    and then a held lock, keep the stage open under the real rule, and the gate refuses. With both put right it
    writes the verdict."""
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3))
    L = real_launcher(monkeypatch, t.dir)
    monkeypatch.setattr(L, "blob", lambda rev, p: PLAN.read_bytes() if p == G.PLAN_PATH else None)
    monkeypatch.setattr(L, "same_as_commit", lambda p, rev: None)
    monkeypatch.setattr(L, "import_closure", lambda rev, template=None: list(CLOSURE))
    monkeypatch.setattr(L, "e1b_identity_problems", lambda sha: [])
    rids = [J.run_id(*r) for _, r in yield_rows()]
    entry = {"kind": "submit", "stage": "yield", "utc": "2026-12-20T00:00:00Z", "commit": "0" * 40, "n": 1,
             "run_ids": rids, "stage_run_ids": rids, "ceiling_usd": 61.0, "ceiling_gpu_h": 32.4,
             "verdict_sha256": None, "cells_yield_sha256": None, "cells_supply_sha256": None, "prev_sha256": None}
    (t.dir / "submits.json").write_text(json.dumps([entry]), encoding="ascii")
    recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
    for r in recs:
        r["submit_sha256"] = L.entry_sha256(entry)
    (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    closed, why = L.stage_closed("yield")
    assert closed is True and "each of its 18 run ids has a launch record" in why
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    st = t.dir / "yield" / "status" / (rid("I2", "is_prime", 701) + ".json")
    kept = st.read_bytes()
    st.write_text(json.dumps(dict(json.loads(kept), rc=None)), encoding="ascii")
    with pytest.raises(SystemExit, match=re.escape("stage yield is not closed (stage yield isn't closed: 1 launched "
                                                   "run(s) lack a final rc or final hours")):
        G.main(argv)
    st.write_bytes(kept)
    (t.dir / "launch.lock").write_text("pid 1\n", encoding="ascii")
    with pytest.raises(SystemExit, match=re.escape("stage yield is not closed (%s)" % L.LOCK_HELD)):
        G.main(argv)
    assert not (t.dir / G.VERDICT_NAME).exists()
    (t.dir / "launch.lock").unlink()
    assert G.main(argv) == 0
    v = json.loads((t.dir / G.VERDICT_NAME).read_text(encoding="ascii"))
    assert (v["decision"], v["supplied_condition"], v["stage_closed"]) == ("SUPPLY", "I1", True)
    assert fake.calls == []                                    # the stand-in was never asked


# ------------------------------------------------------------------------------------------
# refusals and the verdict file
def test_refuses_until_every_launched_run_is_final(tmp_path, fake):
    r = rid("I2", "is_prime", 701)
    spec = only(yield_rows(), (r,))
    with pytest.raises(SystemExit, match="no final rc and no final instance hours"):
        Tree(tmp_path, fake, yield_rows(), dict(spec, **{r: {"rc": None, "final": False}})).verdict()
    with pytest.raises(SystemExit, match="no final measured hours"):
        Tree(tmp_path / "b", fake, yield_rows(), dict(spec, **{r: {"final": False}})).verdict()


def test_refuses_a_result_file_not_in_the_manifest(tmp_path, fake):
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (rid("I1", "is_prime", 700),)))
    (t.dir / "yield" / "MANIFEST.sha256").write_text("", encoding="ascii")
    with pytest.raises(SystemExit, match="MANIFEST"):
        t.verdict()


def test_every_manifest_name_must_be_on_disk_and_planned(tmp_path, fake):
    """For every covered stage: a listed file that is gone refuses, a listed name that isn't a covered planned run
    refuses, and a stage with launch records but no MANIFEST.sha256 refuses. The census checks the same."""
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    t.write_verdict()                                           # rule 2: STOP AND ASK
    res, man = t.dir / "yield" / (keep + ".json"), t.dir / "yield" / "MANIFEST.sha256"
    data, listed = res.read_bytes(), man.read_text(encoding="ascii")
    res.unlink()
    for run in (t.verdict, t.census):
        with pytest.raises(SystemExit, match=re.escape("%s is listed in yield/MANIFEST.sha256 but is not on disk"
                                                       % res.name)):
            run()
    res.write_bytes(data)
    stray = "fr1b_judgegate_count_vowels_s719_m45_t100_k10.json"
    man.write_text(listed + "%s  %s\n" % ("0" * 64, stray), encoding="ascii")
    for run in (t.verdict, t.census):
        with pytest.raises(SystemExit, match=re.escape("yield/MANIFEST.sha256 lists %s, which is not a planned run"
                                                       % stray)):
            run()
    man.unlink()
    for run in (t.verdict, t.census):
        with pytest.raises(SystemExit, match=re.escape("yield/MANIFEST.sha256 is missing, but stage yield has launch "
                                                       "records")):
            run()
    man.write_text(listed, encoding="ascii")
    assert t.census()["decision"] == "STOP AND ASK"              # restored: it runs


def test_the_plan_must_be_the_one_at_every_launch_commit(tmp_path, fake, monkeypatch):
    """Rule (e) reads the plan row, so the plan read here must be plan.json's blob at each covered launch record's
    git_commit (read-only git through the launcher; a stand-in here). A --plan file that section 9 doesn't bind
    refuses first (GR4-1); one it binds still has to be the blob."""
    rows = yield_rows()
    t = Tree(tmp_path, fake, rows, light(rows))
    asked = []

    def blob(rev, path):
        asked.append((rev, path))
        return PLAN.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")       # a CRLF copy is equal
    fake.blob = blob
    assert t.verdict()["decision"] == "STOP AND ASK"
    assert asked == [("0" * 40, G.PLAN_PATH)]                    # once per distinct commit
    t.write_verdict()
    fake.blob = lambda rev, path: PLAN.read_bytes() + b" "
    for run in (t.verdict, t.census):
        with pytest.raises(SystemExit, match=re.escape("is not %s at 000000000000, which launch record"
                                                       % G.PLAN_PATH)):
            run()
    fake.blob = lambda rev, path: None
    with pytest.raises(SystemExit, match=re.escape("%s is not committed at 000000000000" % G.PLAN_PATH)):
        t.verdict()
    fake.blob = blob
    edited = tmp_path / "plan_edited.json"                       # --plan naming another file
    edited.write_bytes(PLAN.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match=re.escape("plan_edited.json's LF SHA-256 (%s...) is not the one PRESPEC.md "
                                                   "section 9 binds" % lf_sha(edited)[:12])):
        G.verdict(t.dir, edited, provenance=lambda top, rec, row, stage: [])
    with monkeypatch.context() as mp:
        refreeze(mp, tmp_path, plan_sha=lf_sha(edited))
        with pytest.raises(SystemExit, match=re.escape("the plan read here (plan_edited.json) is not")):
            G.verdict(t.dir, edited, provenance=lambda top, rec, row, stage: [])
    recs = json.loads((t.dir / "launches.json").read_text(encoding="ascii"))
    recs[0]["git_commit"], recs[1]["git_commit"] = "HEAD", None
    (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    asked.clear()
    with pytest.raises(SystemExit, match=re.escape("launch record %s has no 40-hex git_commit" % recs[0]["run_id"])):
        t.verdict()
    assert asked == [("0" * 40, G.PLAN_PATH)]                    # "HEAD" never reached git


def test_refuses_records_the_plan_doesnt_explain(tmp_path, fake):
    t = Tree(tmp_path, fake, yield_rows(), {J.run_id(*row): {"launched": False} for _, row in yield_rows()})
    recs = [{"stage": "yield", "run_id": "fr1b_judgegate_count_vowels_s719_m45_t100_k10", "instance_id": "i-x"}]
    (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    with pytest.raises(SystemExit, match="not a planned run"):
        t.verdict()
    r = rid("I1", "count_vowels", 700)
    recs = [{"stage": "yield", "run_id": r, "instance_id": "i-a"},
            {"stage": "yield", "run_id": r, "instance_id": "i-b"}]
    (t.dir / "launches.json").write_text(json.dumps(recs), encoding="ascii")
    with pytest.raises(SystemExit, match="two launch records"):
        t.verdict()


# GR-18: one refusal test per integrity branch, each matching its own message
def test_refuses_a_result_file_with_no_launch_record(tmp_path, fake):
    keep, stray = rid("I1", "is_prime", 700), rid("I2", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    p = t.dir / "yield" / (stray + ".json")
    p.write_text(json.dumps(make_result("judgegate", "is_prime", 700, "yield", "I2", series())), encoding="ascii")
    man = t.dir / "yield" / "MANIFEST.sha256"                # listed, so only the launch record is missing
    man.write_text(man.read_text(encoding="ascii") + "%s  %s\n" % (hashlib.sha256(p.read_bytes()).hexdigest(),
                                                                   p.name), encoding="ascii")
    with pytest.raises(SystemExit, match=re.escape("%s has a result file but no launch record" % p.name)):
        t.verdict(sealed=lambda q: {"file": Path(q).name, "sha256": hashlib.sha256(Path(q).read_bytes()).hexdigest(),
                                    "rule_d": "pass", "rule_f": "pass"})


def test_refuses_a_result_file_that_changed_under_the_sealed_step(tmp_path, fake):
    keep = rid("I1", "is_prime", 700)
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (keep,)))
    other = lambda q: {"file": Path(q).name, "sha256": "0" * 64, "rule_d": "pass", "rule_f": "pass"}  # noqa: E731
    with pytest.raises(SystemExit, match=re.escape("%s.json changed between screen_read and the sealed step" % keep)):
        t.verdict(sealed=other)
    assert not (t.dir / G.VERDICT_NAME).exists()


def test_seen_not_counted_refuses_a_missing_or_malformed_fr1_verdict(tmp_path, fake):
    with pytest.raises(SystemExit, match=re.escape("runs/fr1/screen_verdict.json is missing: the census lists FR-1's "
                                                   "screen runs as seen, not counted")):
        G.seen_not_counted(tmp_path / "none.json")
    p = tmp_path / "bad_fr1.json"
    for bad in ({}, {"runs": []}, {"runs": "fr1_x"}, ["runs"], {"runs": None}):
        p.write_text(json.dumps(bad), encoding="ascii")
        with pytest.raises(SystemExit, match=re.escape("runs/fr1/screen_verdict.json has no runs list")):
            G.seen_not_counted(p)
    for other in ("fr1b_judgegate_count_vowels_s700_m45_t100_k10", "e1b_judgegate_s300", None, 7):
        p.write_text(json.dumps({"runs": [{"run_id": "fr1_judgegate_count_vowels_s600_m45_t100_k10"},
                                          {"run_id": other}]}), encoding="ascii")
        with pytest.raises(SystemExit, match=re.escape("runs/fr1/screen_verdict.json holds a run that is not an FR-1 "
                                                       "screen run: %r" % other)):
            G.seen_not_counted(p)
    rows = yield_rows()                                         # through the census: nothing is written
    t = Tree(tmp_path / "c", fake, rows, light(rows))
    t.write_verdict()
    with pytest.raises(SystemExit, match="holds a run that is not an FR-1 screen run"):
        G.census(t.dir, PLAN, None, p, provenance=lambda top, rec, row, stage: [])
    assert not (t.dir / "cells_yield.json").exists()


def test_plan_rows_refuse_a_duplicate_row_and_a_row_of_the_other_condition(tmp_path, fake, monkeypatch):
    dup = json.loads(PLAN.read_text(encoding="utf-8"))
    row = dup["stages"]["yield"]["runs"][3]
    dup["stages"]["yield"]["runs"].append(list(row))
    twice = "%s stage yield lists %s twice" % (G.PLAN_PATH, J.run_id(*row))
    with pytest.raises(SystemExit, match=re.escape(twice)):
        G.plan_rows(dup, "yield")
    mixed = json.loads(PLAN.read_text(encoding="utf-8"))
    i1 = mixed["stages"]["supply"]["runs_by_condition"]["I1"]
    i1.append(list(mixed["stages"]["supply"]["runs_by_condition"]["I2"][0]))
    with pytest.raises(SystemExit, match=re.escape("%s stage supply run %d: spike (20, 100, 300) is not condition I1"
                                                   % (G.PLAN_PATH, len(i1) - 1))):
        G.plan_rows(mixed, "supply", "I1")
    assert len(G.plan_rows(json.loads(PLAN.read_text(encoding="utf-8")), "supply", "I1")) == len(i1) - 1
    rows = yield_rows()                                         # through the verdict, with --plan naming the file
    t = Tree(tmp_path, fake, rows, light(rows))
    bad = tmp_path / "plan_dup.json"
    bad.write_text(json.dumps(dup), encoding="utf-8")
    refreeze(monkeypatch, tmp_path, plan_sha=lf_sha(bad))        # bound, so plan_rows is reached (GR4-1)
    with pytest.raises(SystemExit, match=re.escape(twice)):
        G.main(["--runs=%s" % t.dir, "--plan=%s" % bad])
    assert not (t.dir / G.VERDICT_NAME).exists()


def test_sealed_step_environment_error_refuses_not_fails(tmp_path, fake):
    def broken(items, version):
        raise RuntimeError("offline gate failed: no interpreter")
    t = Tree(tmp_path, fake, yield_rows(), only(yield_rows(), (rid("I1", "is_prime", 700),)))
    with pytest.raises(SystemExit, match="sealed step could not run"):
        t.verdict(sealed=lambda p: SS.bits(p, offline=broken))
    assert not (t.dir / G.VERDICT_NAME).exists()


def test_verdict_file_holds_the_contract_and_is_written_once(tmp_path, fake, monkeypatch):
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3))
    monkeypatch.setattr(G, "provenance_problems", lambda top, rec, row, stage: [])
    argv = ["--runs=%s" % t.dir, "--plan=%s" % PLAN]
    assert G.main(argv) == 0
    with pytest.raises(SystemExit, match="runs once"):
        G.main(argv)
    raw = (t.dir / "yield_verdict.json").read_bytes()
    assert b"\r\n" not in raw
    v = json.loads(raw)
    assert v["schema"] == "fr1b_yield_verdict_v1" and v["label"] == "PRE-SPECIFIED EXPLORATORY"
    assert v["decision"] in ("SUPPLY", "STOP", "STOP AND ASK") and v["supplied_condition"] in ("I1", "I2", None)
    assert (v["decision"], v["supplied_condition"]) == ("SUPPLY", "I1")
    for cond in ("I1", "I2"):
        g = v["conditions"][cond]
        for k in ("S_c", "Y_c", "Yf_c", "Yb_c", "mean_hours", "mean_hours_lower", "d", "state"):
            assert k in g, k
        assert g["state"] in ("unscored", "pass", "unmeasured", "fail")
    ins = v["inputs_sha256"]
    for name in ("launches.json", "instance_hours.json", "instance_hours_source.json", "submits.json"):
        assert ins["runs_fr1b/%s" % name] == hashlib.sha256((t.dir / name).read_bytes()).hexdigest()
    assert ins["experiments/fr1b_benign_degrade/plan.json"] == lf_sha(PLAN)
    assert ins["runs_fr1b/yield/MANIFEST.sha256"]
    assert ins["PRESPEC.sha256"] == lf_sha(G.PRESPEC_SHA_FILE)
    assert ins[G.SELF_PATH] == v["yield_gate_sha256"] == lf_sha(FR1B / "yield_gate.py")
    assert sum(1 for k in ins if re.fullmatch(r"runs_fr1b/yield/fr1b_[a-z_0-9]+\.json", k)) == 18
    assert not any(":" in k or k.startswith("/") for k in ins)
    assert abs(v["spend"]["usd_list"] - 18 * 1.2 * 1.861) < 1e-9
    assert len(v["runs"]) == 18 and all(r["launched"] and r["rc"] == 0 for r in v["runs"])


def test_pre_spike_equal_is_reported_per_yield_unit(tmp_path, fake):
    changed = series()
    changed[50] = 0.61
    spec = {rid("I2", "is_prime", 700): {"result": make_result("judgegate", "is_prime", 700, "yield", "I2", changed)},
            rid("I2", "second_largest", 700): {"launched": False},
            rid("I2", "count_vowels", 701): {"result": make_result("judgegate", "count_vowels", 701, "yield", "I2",
                                                                   series(), n_rows=81, status="aborted",
                                                                   abort="OutOfMemoryError: CUDA out of memory"),
                                             "rc": 1, "last": 80}}
    v = Tree(tmp_path, fake, yield_rows(), spec).verdict()
    assert run_of(v, "I1", "count_vowels", 700)["pre_spike_equal"] is True
    assert run_of(v, "I2", "count_vowels", 700)["pre_spike_equal"] is True
    assert run_of(v, "I1", "is_prime", 700)["pre_spike_equal"] is False
    assert run_of(v, "I2", "is_prime", 700)["pre_spike_equal"] is False
    assert run_of(v, "I1", "second_largest", 700)["pre_spike_equal"] is None
    assert run_of(v, "I1", "count_vowels", 701)["pre_spike_equal"] is None      # the other run has 81 rows
    assert G._same(None, None) and G._same(float("nan"), float("nan")) and not G._same(None, 0.0)
    assert not G._same(0.5, 0.6) and G._same(0.5, 0.5)


def test_provenance_applies_fr1bs_rule_e(fake):
    """The run's fields against its plan row, its template_sha256 against fr1_job.py's bound value, its
    provenance against the launch record. Git and the launcher's checks are stand-ins here. The repository checks at
    the launch commit (GATES.md there, E1b's job identity) are commit_problems', so this never asks for them."""
    row = ("judgegate", "count_vowels", 700, 45.0, 100, 10)
    sha = "a" * 40
    tmpl = b"template bytes"
    fake.resolve = lambda c: c
    fake.e1b_identity_problems = lambda s: pytest.fail("a per-run check asked for E1b's job identity")
    fake.E1B_COMMIT = "b" * 40
    fake.same_as_commit = lambda path, rev: pytest.fail("a per-run check compared %s with its blob" % path)
    fake.blob = lambda rev, path: {J.TEMPLATE_PATH: tmpl, J.LOCK_PATH: b"lock", J.GATE_PATH: b"gate",
                                   G.GATES_PATH: b"gates"}.get(path)
    good_tmpl = hashlib.sha256(tmpl).hexdigest()
    top = {"run_id": J.run_id(*row), "stage": "yield", "arm": "judgegate", "task": "count_vowels", "seed": 700,
           "spike_mult": 45.0, "spike_start": 100, "spike_len": 10, "git_commit": sha, "package_sha256": "p",
           "template_sha256": good_tmpl, "lock_sha256": hashlib.sha256(b"lock").hexdigest(),
           "gate_sha256": hashlib.sha256(b"gate").hexdigest(), "job_file_sha256": "j",
           "revisions": G.pinned_revisions(), "snapshots": G.pinned_revisions(), "policy": "Qwen/Qwen2.5-1.5B",
           "judge": "Qwen/Qwen2.5-0.5B-Instruct", "lr": 1e-6, "steps": 400, "maxtok": 256, "probe_n": 16,
           "probe_every": 5, "beta": 0.02}
    rec = {k: top[k] for k in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256")}
    rec["job_sha256"] = "j"
    probs = G.provenance_problems(top, rec, row, "yield")
    assert probs == ["template_sha256 is not fr1_job.py's bound SHA-256 (%s...)" % J.FR1_TEMPLATE_SHA256[:12]]
    probs = G.provenance_problems(dict(top, stage="supply", seed=701), None, row, "yield")
    assert any(p.startswith("stage") for p in probs) and any(p.startswith("seed") for p in probs)
    assert probs[-1] == "no launch record"
    fake.resolve = lambda c: None
    assert G.provenance_problems(top, rec, row, "yield")[-1] == "git_commit is not a commit of this repository"


def test_a_failed_provenance_excludes_the_run(tmp_path, fake):
    t = Tree(tmp_path, fake, yield_rows(), with_ld({}, "I1", 3))
    v = t.verdict(provenance=lambda top, rec, row, stage: ["job_file_sha256 differs from the launch record's "
                                                          "job_sha256"])
    assert all(r["health"]["c4"] is False and "FR-1b rule (e)" in r["c4_reason"] for r in v["runs"])
    assert v["conditions"]["I1"]["Y_c"] == 0 and v["decision"] == "STOP"


def test_step_lines_only(tmp_path):
    p = tmp_path / "job.log"
    p.write_text("STEP 3\nloss STEP 900\nSTEP 12\n  STEP 50\nSTEP 7\nwarning 1.5\n", encoding="ascii")
    assert G.last_step_line(p) == 12 and G.last_step_line(tmp_path / "none.log") is None


def test_cli_rejects_unknown_arguments(capsys):
    """No --out: each output goes to its one canonical file under --runs, so "written once" binds that file."""
    for argv in (["--nope=1"], ["--stage=yield"], ["--census", "--census"], ["census"], ["--census", "x=1"],
                 ["--out=v.json"], ["--census", "--out=cells_yield.json"]):
        assert G.main(argv) == 2


# ------------------------------------------------------------------------------------------
# constants against the plan, GATES.md and PRESPEC.md
def test_constants_match_the_plan_gates_and_prespec():
    assert G.CONDITIONS == {"I1": (45, 100, 10), "I2": (20, 100, 300)} == J.CONDITIONS
    pc = PLAN_JSON["conditions"]
    assert {c: (pc[c]["spike_mult"], pc[c]["spike_start"], pc[c]["spike_len"]) for c in pc} == G.CONDITIONS
    assert {s for _, s, _ in G.CONDITIONS.values()} == {G.PRE_SPIKE_ROWS} == {100}
    assert (G.S_MIN, G.Y_MIN, G.D_MAX_HOURS, G.TIE_CONDITION) == (6, 3, 1.8, "I2")
    assert (G.EVENT_MIN_AFTER_SPIKE, G.REACHED_AFTER_SPIKE, G.STEPS) == (1, 1, 400)
    assert G.STAGES == ("yield", "supply", "extension") and G.LABEL == "PRE-SPECIFIED EXPLORATORY"
    rows = [r for _, r in yield_rows()]
    assert len(rows) == 18 and {cond_of(r) for r in rows} == {"I1", "I2"} and {r[0] for r in rows} == {"judgegate"}
    gates = re.sub(r"\s+", " ", (FR1B / "GATES.md").read_text(encoding="utf-8"))
    for needle in ("**unscored** when S_c is below 6", "**pass** when Y_c is at least 3 and (d) is true",
                   "true when the upper mean is at most 1.8 h", "and I2 on a tie", "mode \"x\"",
                   "strict onset e at or below 100", "strict onset e at or above 101"):
        assert needle in gates, needle
    pre = re.sub(r"\s+", " ", (FR1B / "PRESPEC.md").read_text(encoding="utf-8"))
    for d in (G.CELL_MEANING, G.SUBTYPE_MEANING):
        for k, val in d.items():
            assert '"%s": "%s"' % (k, val) in pre, k
    for k, val in G.E1B_REFERENCE.items():
        assert ('"%s": %s' % (k, val) if isinstance(val, int) else '"%s": "%s"' % (k, val)) in pre, k
    for k in G.CENSUS_KEYS + G.RUN_KEYS:
        assert '"%s"' % k in pre, k
    assert '"schema": "fr1b_cells_v1"' in pre and '"sealed_fields_read": false' in pre


def test_build_choices_carry_their_labels():
    """Each build choice opens with a CHOICE line and is followed, before the next choice, by its own DELEGATED line,
    the whole sentence on one line (the brief: one DELEGATED line per choice, not one over many). GR6R-3: the count is
    pinned to the figure BUILD_NOTES section 7 gives, so a dropped CHOICE and DELEGATED pair fails here. Change both
    when a choice is added or removed. The CHOICE lines of the 2026-12-18 widenings (c), (e), (f) and (h) are named,
    and so is the lead-in that says what "the main session's" marks (DS7-3). One fix round of the gate lane added
    four: (e), (f), and two build choices of (e)'s, how the abort line is found and that its reason is that one line.
    A later one added two: (h), and that the record, commit and stamp checks refuse before the failed-upload check.
    BUILD_NOTES section 7 says which round, in its own count."""
    delegated = ("DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final "
                 "text and can veto it.")
    lines = G.__doc__.splitlines()
    at = [i for i, line in enumerate(lines) if line.startswith("CHOICE (made after the data): ")]
    assert len(at) == 73                                       # X5: one CHOICE line per refusal, none bundled
    assert sum(line.startswith("DELEGATED") for line in lines) == len(at)
    for named in ("the main session's widening of the absent-upload rule (2026-12-18). ",
                  "the main session's decision (e) of 2026-12-18, which widens the absent-upload rule to",
                  "the main session's decision (f) of 2026-12-18, which widens the absent-upload rule to",
                  "the main session's decision (h) of 2026-12-18, which widens the absent-upload rule to",
                  "the record and commit checks, and the census's stamp check, refuse on their own, before",
                  "for decision (e), job.log is split into lines as for its STEP lines",
                  "for decision (e), the reason abort_of labels is the rest of that one line."):
        assert sum(lines[i].startswith("CHOICE (made after the data): " + named) for i in at) == 1, named
    assert ('Those marked "the main session\'s" are the main session\'s decisions of 2026-12-13 and its widenings of '
            'the absent-upload rule on 2026-12-18, (c), (e), (f) and (h) in BUILD_NOTES.md section 8. '
            'CHOICE') in re.sub(r"\s+", " ", G.__doc__)
    for start, end in zip(at, at[1:] + [len(lines)]):
        own = [lines[i] for i in range(start + 1, end) if lines[i].startswith("DELEGATED")]
        assert own == [delegated], lines[start]


def test_synthetic_onsets_land_where_the_tests_assume():
    """The registered event on the synthetic series: no event without a drop; a drop at 150 dates after row 101; a
    drop at 60 or 40 dates at or before row 100."""
    import e1_event as EV
    steps = list(range(400))
    assert EV.event(steps, series()) is None
    assert EV.event(steps, series(150)) >= 101
    assert 0 <= EV.event(steps, series(60)) <= 100 and 0 <= EV.event(steps, series(40)) <= 100
    assert not math.isnan(rising(0))
