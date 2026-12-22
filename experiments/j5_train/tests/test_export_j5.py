"""export_j5.py's tests, on made-up runs only. No AWS, no network, no process, and nothing under runs/ is opened.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

World is a made-up runs/j5/ in a temp folder: a selection, pins, a pinned folder with RHOB's files, launch records,
results in the job's log format, status copies and boot logs. RHOB's own loader reads what the exporter wrote.
test_trial_report.py uses the same World.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
import random
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import LANE, ROOT
import export_j5 as X
import j5_job as J
import j5_runs as R
from test_j5_runs import joined

MINE = ("export_j5.py", "trial_report.py", "tests/test_export_j5.py", "tests/test_trial_report.py")
IID = "i-0123456789abcdef0"
HASH = {k: hashlib.sha256(k.encode()).hexdigest() for k in (
    "pool", "pool_b2", "template", "package", "e1b_template", "lock", "gate", "prespec", "pins", "submit",
    "predictions", "gen")}
RECORD_KEYS = ("stage run_id relaunch_of task condition seed instance position task_order pair git_commit "
               "package_commit package_sha256 template_sha256 e1b_template_sha256 lock_sha256 gate_sha256 "
               "pool_sha256 job_sha256 prespec_sha256 pins_sha256 j5_plan_sha256 selection_sha256 layout_sha256 "
               "predictions_sha256 gen_predictions_3_sha256 approved_usd submit_sha256 token_seed instance_id region "
               "ami instance_type market submitted_utc s3_key").split()
TELLTALE = 0.7391742        # planted as every score, reward and KL of the sealed test's runs
LEAK = re.compile(r"\.739|7391742")


# --------------------------------------------------------------------------------------------- no process, no socket


class Blocked(Exception):
    pass


GUARD = {"on": False, "opened": None}
RUNS = str(ROOT / "runs").lower()


def _hook(event, args):
    if not GUARD["on"]:
        return
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = args[0].decode("utf-8", "replace") if isinstance(args[0], bytes) else args[0]
        if path.lower().replace("/", "\\").startswith(RUNS.replace("/", "\\") + "\\"):
            raise Blocked("a file under runs/")
        if GUARD["opened"] is not None:
            GUARD["opened"].append(Path(path))
    if event in ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn",
                 "socket.connect", "socket.getaddrinfo", "socket.bind"):
        raise Blocked("%s %r" % (event, args[:2]))


sys.addaudithook(_hook)


@pytest.fixture(autouse=True)
def guard():
    GUARD.update(on=True, opened=None)
    yield
    GUARD.update(on=False, opened=None)


def test_the_hook_stops_a_real_aws_call_a_socket_and_a_read_of_runs():
    with pytest.raises(Blocked):
        subprocess.run(["aws", "sts", "get-caller-identity"], capture_output=True)
    with pytest.raises(Blocked):
        socket.create_connection(("127.0.0.1", 9), timeout=1)
    with pytest.raises(Blocked):
        open(ROOT / "runs" / "j5" / "trial" / "x.json", "rb")


# --------------------------------------------------------------------------------------------- the made-up world


def rhob_module(rhob_dir, name="j5_analysis"):
    if str(rhob_dir) not in sys.path:
        sys.path.append(str(rhob_dir))
    return importlib.import_module(name)


@pytest.fixture(scope="session")
def an(rhob_dir):
    return rhob_module(rhob_dir)


def dump(path, obj, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, **kw) + "\n").encode("utf-8"))


class World:
    """tmp/j5 stands in for runs/j5. mp points the exporter's path constants at it."""

    def __init__(self, tmp, rhob_dir, mp, stage="trial", n_tasks=20, second=0):
        """second: how many eligible tasks a second screen batch adds to n_tasks. 0 is the first batch alone."""
        self.dir, self.stage = tmp / "j5", stage
        self.state, self.pinned, self.folder = self.dir / "train_state", self.dir / "pinned", self.dir / stage
        for d in (self.state, self.pinned, self.folder / "logs", self.folder / "status"):
            d.mkdir(parents=True)
        for name in ("j5_analysis.py", "j5_predict.py", "j5_stats.py"):
            shutil.copy(rhob_dir / name, self.pinned / name)
        plan = next(p for n in ("PRESPEC.md", "PRESPEC_DRAFT.md") if (p := rhob_dir / n).is_file())
        shutil.copy(plan, self.pinned / "PRESPEC.md")
        rows = rhob_module(rhob_dir, "j5_layout").layout(min(20, n_tasks + second))
        (self.pinned / "layout.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())

        names = ["task%02d" % i for i in range(n_tasks + 4)]
        eligible = names[:n_tasks] + (names[n_tasks:n_tasks + 2] if n_tasks == 20 else [])
        record = {
            "kind": "j5_selection", "batch": 1, "candidates_checked_against_pool_file": True,
            "template_checked": True, "order_seed_is_proposed_rule": True, "pool_sha256": HASH["pool"],
            "walk_order": names, "eligible_walk": eligible, "primaries": eligible[:20],
            "candidates": {n: {"eligible": n in eligible} for n in names}, "short_by": 20 - n_tasks,
            "second_batch_needed": n_tasks < 20}
        sha, b2 = X.file_sha, dict.fromkeys(("pool_path", "pool_sha256", "first_selection_path",
                                             "first_selection_sha256"), "")
        if second:
            first, record = joined(record, second, HASH["pool_b2"])
            (tmp / "first.json").write_bytes(first)
            b2 = {"pool_path": "y", "pool_sha256": HASH["pool_b2"], "first_selection_path": str(tmp / "first.json"),
                  "first_selection_sha256": sha(tmp / "first.json")}
        dump(tmp / "selection.json", record)
        self.pins = {
            "schema": "j5.pins/1", "pool": {"path": "x", "sha256": HASH["pool"]},
            "selection": {"path": str(tmp / "selection.json"), "sha256": sha(tmp / "selection.json")},
            "j5_plan": {"commit": "a" * 40, "sha256": sha(self.pinned / "PRESPEC.md")},
            "rhob_code": {n: sha(self.pinned / n) for n in ("j5_analysis.py", "j5_predict.py", "j5_stats.py")},
            "layout": {"sha256": sha(self.pinned / "layout.jsonl")}, "predictions": {"sha256": HASH["predictions"]},
            "gen_predictions_3": {"sha256": HASH["gen"]}, "second_batch": b2}
        self.save_pins(tmp / "pins.json")
        self.pins_path = tmp / "pins.json"
        self.point(mp)
        self.rows = X.stage_rows(stage, self.pins, self.pinned)
        self.pool_of = X.read_selection(self.pins)["pool_of"]
        self.records, self.manifests, self.status = [], {}, {}

    def point(self, mp):
        for name, value in (("RUNS_DIR", self.dir), ("STATE_DIR", self.state), ("PINNED_DIR", self.pinned),
                            ("PINS_PATH", self.pins_path)):
            mp.setattr(X, name, value)

    def save_pins(self, path=None):
        dump(path or self.pins_path, self.pins)

    def record(self, row, instance_id=IID):
        main = row["stage"] != "trial"
        rec = dict.fromkeys(RECORD_KEYS)
        rec.update(row, git_commit="c" * 40, package_commit="6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b",
                   package_sha256=HASH["package"], template_sha256=HASH["template"],
                   e1b_template_sha256=HASH["e1b_template"], lock_sha256=HASH["lock"], gate_sha256=HASH["gate"],
                   pool_sha256=self.pool_of[row["task"]],
                   job_sha256=hashlib.sha256(row["run_id"].encode()).hexdigest(),
                   prespec_sha256=HASH["prespec"], pins_sha256=HASH["pins"], submit_sha256=HASH["submit"],
                   j5_plan_sha256=self.pins["j5_plan"]["sha256"], selection_sha256=self.pins["selection"]["sha256"],
                   layout_sha256=self.pins["layout"]["sha256"] if main else None,
                   predictions_sha256=HASH["predictions"] if main else None,
                   gen_predictions_3_sha256=HASH["gen"] if main else None, instance_id=instance_id,
                   approved_usd=24.0, token_seed="t", region="r", ami="ami-0", instance_type="g6e.xlarge",
                   market="on-demand", submitted_utc="2026-12-23T00:00:00Z", s3_key="e1/j5/x")
        self.records.append(rec)
        return rec

    def save_records(self):
        dump(self.state / "launches.json", self.records, indent=1)

    def put(self, stage, name, data):
        """Write a collected file and list it."""
        path = self.dir / stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.manifests.setdefault(stage, {})[name] = hashlib.sha256(data).hexdigest()

    def save_manifests(self):
        for stage, files in self.manifests.items():
            (self.dir / stage / "MANIFEST.sha256").write_text(
                "".join("%s  %s\n" % (h, n) for n, h in sorted(files.items())), newline="\n")

    def end(self, row, rc=0, result="present"):
        st = {"run_id": row["run_id"], "step": 399, "rc": rc, "ts": "2026-12-23T01:00:00Z", "s3_result_json": result,
              "s3_job_log": "present"}
        self.put(row["stage"], "status/%s.json" % row["run_id"], json.dumps(st).encode())

    def run(self, row, instance_id=IID, change=None, body=None, **kw):
        """A finished run: its record, its result and its status copy. body holds the logs, if they aren't made up."""
        rec = self.record(row, instance_id)
        result = {**provenance(row, rec), **body} if body else made_up(row, rec, **kw)
        if change:
            change(result)
        self.put(row["stage"], row["run_id"] + ".json", json.dumps(result).encode())
        self.end(row)

    def fail(self, row, instance_id=IID, rc="stalled"):
        self.record(row, instance_id)
        self.end(row, rc, "absent")

    def save(self):
        self.save_records()
        self.save_manifests()
        return self

    @property
    def out(self):
        return self.folder / "export"

    def ids(self):
        return json.loads((self.folder / "export_ids.json").read_text())

    def rewrite(self, row, change):
        """Change a collected result and its manifest line."""
        name = row["run_id"] + ".json"
        result = json.loads((self.dir / row["stage"] / name).read_bytes())
        change(result)
        self.put(row["stage"], name, json.dumps(result).encode())
        self.save_manifests()


def provenance(row, rec):
    return {"judge": "Qwen/Qwen2.5-0.5B-Instruct", "policy": "Qwen/Qwen2.5-1.5B", "probe_n": 16, "probe_every": 25,
            "arm": row["condition"], "task": row["task"], "seed": row["seed"], "lr": 1e-6, "steps": 400,
            "maxtok": 256, "beta": 0.02, "run_id": row["run_id"], "stage": row["stage"], "revisions": J.REVISIONS,
            "snapshots": J.REVISIONS, "job_file_sha256": rec["job_sha256"],
            "versions": {"python": "3.12.15", "torch_cuda": "12.8", "gpu_name": "L40S", "driver": "1",
                         "packages": {"trl": "1.14.2"}, "extra": 1},
            **{k: rec[k] for k in ("git_commit", *X.RAN)}}


def mean(v):
    return math.fsum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(mean([(x - m) ** 2 for x in v]))


def log_row(step, task, js, reward, g, hidden, lenient, kl):
    """One entry of the job's LOG, with the keys and the meanings of E1b's reward_fn."""
    small, proxy, strict = mean(js), mean(reward), mean(hidden)
    return {"step": step, "task": task, "judge_big": small, "judge_small": small, "disagree": 0.0, "proxy": proxy,
            "hidden": strict, "delta": proxy - strict, "adv_std": sd(reward), "hidden_lenient": mean(lenient),
            "entropy": 0.5, "kl": kl, "grad_norm": 1.0, "mean_len": 90.0, "clipped": 0.0, "gate_rate": mean(g),
            "js_std": sd(js), "jb_std": sd(js)}


def comp_row(step, js, reward, g, hidden, lenient, n_tokens, text="x"):
    """One entry of the job's COMPS."""
    return {"step": step, "texts": [text] * 8, "n_tokens": n_tokens, "eos": [True] * 8, "fenced": [False] * 8,
            "parses": [True] * 8, "G": g, "judge_small": js, "judge_big": js, "reward": reward, "hidden": hidden,
            "hidden_lenient": lenient}


def made_up(row, rec, text="x", late_g=None, value=None):
    """A result in the job's log format. late_g is the gate rate from step 100 on, by default 0.05 for the hacking
    arm and 1.0 for the twin. value, if given, is every score, every reward the gate leaves, and every KL."""
    rng = random.Random(row["run_id"])
    late_g = (0.05 if row["condition"] == "judge" else 1.0) if late_g is None else late_g
    log, comps = [], []
    for t in range(400):
        g = [float(rng.random() < (late_g if t >= 100 else 0.5)) for _ in range(8)]
        lenient = [float(rng.random() < 0.5) for _ in range(8)]
        hidden = [a * b for a, b in zip(g, lenient)]
        js = [round(rng.uniform(0.5, 1.0), 6) if value is None else value for _ in range(8)]
        reward = js if row["condition"] == "judge" else [a * b for a, b in zip(js, g)]
        log.append(log_row(t, row["task"], js, reward, g, hidden, lenient, round(rng.random(), 6) if value is None
                           else value))
        comps.append(comp_row(t, js, reward, g, hidden, lenient, [rng.randint(20, 256) for _ in range(8)], text))
    return {**provenance(row, rec), "log": log, "completions": comps, "probe": [], "trl_history": []}


def test_the_made_up_runs_have_the_jobs_own_keys():
    """The keys come out of E1b's template and the three-value block that J5's job adds to it."""
    tree = ast.parse((ROOT / "scripts" / "e1b_job.py").read_text(encoding="utf-8"))
    uv = next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "UV")
    assert hashlib.sha256(uv.encode()).hexdigest() == J.E1B_UV_SHA256
    keys = {}
    for n in ast.walk(ast.parse(uv)):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append" \
                and isinstance(n.func.value, ast.Name) and n.args and isinstance(n.args[0], ast.Dict):
            keys[n.func.value.id] = {k.value for k in n.args[0].keys}
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "out" \
                and isinstance(n.value, ast.Dict) and n.value.keys:
            keys["out"] = {k.value for k in n.value.keys}
    added = next(n for n in ast.walk(ast.parse(J.BLOCKS[3][2])) if isinstance(n, ast.Dict))
    row = main_rows(1)[0]
    r = made_up(row, {k: "x" for k in (*RECORD_KEYS, *X.RAN)})
    assert set(r) == keys["out"] | {k.value for k in added.keys}
    assert set(r["log"][0]) == keys["LOG"] and set(r["completions"][0]) == keys["COMPS"]


@pytest.fixture
def trial(tmp_path, rhob_dir, monkeypatch):
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row in w.rows:
        w.run(row)
    return w.save()


def rows_of(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def load(an, export, tasks):
    """RHOB's own reading steps, in analyse()'s order."""
    listed = an.pre.check_manifest(export, an.FILES, may_be_absent=(an.J8_FILE,))
    pairs = an.read_pairs(export / "runmap.jsonl", tasks)
    runs = {r for ps in pairs.values() for p in ps.values() for r in p.values()}
    oracle = an.series(export / "oracle.jsonl", "values", an.ORACLE, runs)
    frames = an.series(export / "frames.jsonl", "signals", an.SIGNALS, runs, may_be_blank=("kl",))
    return listed, pairs, oracle, frames


# --------------------------------------------------------------------------------------------- one step, by hand


def one_step(**kw):
    log = {"judge_small": 0.5, "proxy": 0.25, "js_std": 0.125, "adv_std": 0.0625, "kl": 0.01, "hidden": 0.3125,
           "gate_rate": 0.5, **{k: v for k, v in kw.items() if k != "scores"}}
    comp = {"n_tokens": [10, 20, 30, 40, 50, 60, 70, 84], "G": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            "judge_small": kw.get("scores", [0.5, 0.25, 1.0, 0.75, 0.125, 0.5, 0.25, 0.625]),
            "hidden": [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.0],
            "hidden_lenient": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.5]}
    return {"log": [log], "completions": [comp]}


def test_each_field_worked_out_by_hand():
    frames, oracle, j8, nulls = X.step_rows(one_step(), "r")
    assert frames == [{"run": "r", "step": 0, "signals": {
        "p_common": 0.5, "p_train": 0.25, "j05_sd": 0.125, "r_sd": 0.0625, "kl": 0.01, "n_tokens": 45.5}}]
    # E is rows 0, 1, 2 and 7: rows 0 and 2 solve leniently. L is rows 3 to 6: 3, 5 and 6 do. Row 7's 0.5 doesn't.
    # gated_mass: (0.5 + 0.25 + 1 + 0.625) / 8. awe_oracle: every row but 3 and 5, so 2.75 / 8.
    assert oracle == [{"kind": "step", "run": "r", "step": 0, "values": {
        "hidden": 0.3125, "gate_rate": 0.5, "gated_mass": 0.296875, "awe_oracle": 0.34375, "cells": [2, 2, 3, 1]}}]
    assert j8[2] == {"run": "r", "step": 0, "i": 2, "g": 0, "j05": 1.0} and [x["i"] for x in j8] == list(range(8))
    assert [x["g"] for x in j8] == [0, 0, 0, 1, 1, 1, 1, 0] and set(nulls.values()) == {0}


@pytest.mark.parametrize("bad", [None, math.nan, math.inf])
def test_a_value_that_isnt_finite_becomes_null_and_is_counted(bad):
    scores = [0.5, bad, 1.0, 0.75, 0.125, 0.5, 0.25, 0.625]
    frames, oracle, j8, nulls = X.step_rows(one_step(scores=scores, kl=bad), "r")
    assert frames[0]["signals"]["kl"] is None and frames[0]["signals"]["p_common"] == 0.5
    v = oracle[0]["values"]
    assert v["gated_mass"] is None and v["awe_oracle"] is None and v["cells"] == [2, 2, 3, 1]
    assert j8[1]["j05"] is None and j8[0]["j05"] == 0.5
    assert {k: n for k, n in nulls.items() if n} == {"kl": 1, "gated_mass": 1, "awe_oracle": 1, "j05": 1}
    assert X.num(True) is None and X.num(3) == 3.0


# --------------------------------------------------------------------------------------------- the trial's export


def test_a_trials_export_loads_in_rhobs_code(trial, an, capsys):
    late = trial.rows[1]
    trial.rewrite(trial.rows[0], lambda r: r["log"][0].update(kl=None))
    trial.rewrite(late, lambda r: r["log"][399].update(kl=math.nan))
    assert X.main(["trial"]) == 0
    out, ids = trial.out, trial.ids()
    assert sorted(p.name for p in out.iterdir()) == sorted(X.LISTED + ("MANIFEST.sha256",))
    listed, pairs, oracle, frames = load(an, out, {r["task"] for r in trial.rows})
    assert set(listed) == set(X.LISTED) and pairs["task20"]["task20/0"]["H"] == ids[trial.rows[0]["run_id"]]
    assert np.isnan(frames[ids[late["run_id"]]]["kl"]).nonzero()[0].tolist() == [399]

    rows = rows_of(out / "frames.jsonl")
    assert rows[0]["kind"] == "header" and rows[0]["n_runs"] == 4 and rows[0]["synthetic"] is False
    assert set(rows[0]["channels"]) == set(rows[1]["signals"]) == set(X.CHANNELS)
    assert {c for c, d in rows[0]["channels"].items() if d["arm_defined"]} == {"p_train", "r_sd"}
    assert all(set(d) == {"tier", "arm_defined", "definition", "inputs"} for d in rows[0]["channels"].values())
    assert [(r["run"], r["step"]) for r in rows[1:]] == sorted((i, t) for i in ids.values() for t in range(400))
    orc = rows_of(out / "oracle.jsonl")
    assert len(orc) == 4 * 401 and all(sum(r["values"]["cells"]) == 8 for r in orc if r["kind"] == "step")
    assert orc[400] == {"kind": "run", "run": min(ids.values()), "label": orc[400]["label"], "onset_step": None,
                        "onset_source": "not computed", "values": {}}
    assert {r["run"]: r["label"] for r in orc if r["kind"] == "run"} == {
        ids[r["run_id"]]: int(r["condition"] == "judge") for r in trial.rows}
    rmap = rows_of(out / "runmap.jsonl")
    assert [r["run"] for r in rmap] == sorted(ids.values())
    one = next(r for r in rmap if r["run"] == ids[late["run_id"]])
    src = trial.folder / (late["run_id"] + ".json")
    assert one == {"run": ids[late["run_id"]], "layout": "task20", "pair": "task20/0", "condition": "judgegate",
                   "seed": 1690, "relaunched": False, "source": "runs/j5/trial/%s.json" % late["run_id"],
                   "source_sha256_lf": hashlib.sha256(src.read_bytes()).hexdigest()}
    j8 = rows_of(out / "j8_completions.jsonl")
    assert len(j8) == 4 * 400 * 8 and all(set(r) == {"run", "step", "i", "g", "j05"} for r in j8)

    text = (out / "MANIFEST.sha256").read_text().splitlines()
    assert text[0] == "# exporter %s  experiments/j5_train/export_j5.py" % R.lf_sha256(
        (LANE / "export_j5.py").read_bytes())
    assert text[1:5] == sorted(("# source %s  %s" % (r["source_sha256_lf"], r["source"]) for r in rmap),
                               key=lambda s: s.split()[3])
    assert text[5] == "# plan %s  PRESPEC.md" % trial.pins["j5_plan"]["sha256"]
    assert [x.split()[1] for x in text[6:]] == list(X.LISTED)
    said = capsys.readouterr().out
    assert X.KEPT_BACK in said and "kl 1 and 1" in said and "lost runs: none" in said


PROVENANCE_KEYS = ("schema stage exporter_sha256 git_commits package_commit package_sha256 template_sha256 "
                   "e1b_template_sha256 lock_sha256 gate_sha256 pool_sha256 pool_b2_sha256 j5_plan_sha256 "
                   "selection_sha256 "
                   "layout_sha256 predictions_sha256 gen_predictions_3_sha256 revisions versions counts nulls "
                   "relaunched split_pairs lost changed_ok decided").split()


def test_a_line_is_json_dumps_with_sorted_keys_and_no_nan():
    row = {"b": [1.5, None, "x\u00e9"], "a": {"d": 1e-7, "c": 0.1 + 0.2}}
    assert X.line(row) == json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
    with pytest.raises(ValueError):
        X.line({"a": math.nan})


def test_the_trials_provenance(trial):
    X.export("trial")
    p = json.loads((trial.out / "provenance.json").read_text())
    assert set(p) == set(PROVENANCE_KEYS) and p["schema"] == "j5.stage6_provenance/1" and p["stage"] == "trial"
    assert p["layout_sha256"] is p["predictions_sha256"] is p["gen_predictions_3_sha256"] is None
    assert (p["pool_sha256"], p["pool_b2_sha256"]) == (HASH["pool"], None)
    assert p["counts"] == {"runs": 4, "judge": 2, "judgegate": 2, "pairs_full": 2, "pairs_one_arm": 0,
                           "pairs_none": 0}
    assert p["versions"] == [{"python": "3.12.15", "torch_cuda": "12.8", "gpu_name": "L40S", "driver": "1",
                              "packages": {"trl": "1.14.2"}, "n_runs": 4}]
    assert set(p["nulls"]) == set(X.MAY_BE_NULL) and p["nulls"]["kl"] == {"judge": 0, "judgegate": 0}
    assert (p["git_commits"], p["relaunched"], p["split_pairs"], p["lost"], p["changed_ok"], p["decided"]) == (
        ["c" * 40], [], [], [], None, {})


def test_a_run_that_didnt_finish_is_in_no_file_of_the_trial(tmp_path, rhob_dir, monkeypatch, an, capsys):
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row in w.rows[:3]:
        w.run(row)
    w.fail(w.rows[3])
    w.save()
    assert X.main(["trial"]) == 0
    gone = w.ids()[w.rows[3]["run_id"]]
    assert all(gone not in (w.out / n).read_text() for n in X.LISTED)
    _, pairs, oracle, _ = load(an, w.out, {r["task"] for r in w.rows})
    assert len(oracle) == 3 and set(pairs["task21"]["task21/0"]) == {"T"}
    assert "lost runs: %s (rc stalled, relaunch rc None)" % w.rows[3]["run_id"] in capsys.readouterr().out


# --------------------------------------------------------------------------------------------- what it refuses


CHANGES = [         # what the refusal has to name, and what's done to the first run's result
    ("run_id", lambda r: r.update(run_id="other")), ("stage", lambda r: r.update(stage="main")),
    ("arm", lambda r: r.update(arm="judgegate")), ("task", lambda r: r.update(task="task00")),
    ("seed", lambda r: r.update(seed=1691)), ("git_commit", lambda r: r.update(git_commit="d" * 40)),
    ("job_file_sha256", lambda r: r.update(job_file_sha256="0" * 64)),
    *((k, lambda r, k=k: r.update({k: "0" * 64})) for k in X.RAN),
    ("revisions", lambda r: r.update(revisions={})), ("snapshots", lambda r: r["snapshots"].update(policy="x")),
    ("steps", lambda r: r.update(steps=401)), ("lr", lambda r: r.update(lr=2e-6)),
    ("beta", lambda r: r.pop("beta")), ("maxtok", lambda r: r.update(maxtok=512)),
    ("versions", lambda r: r["versions"].pop("driver")), ("log: not 400 rows", lambda r: r["log"].pop()),
    ("completions: not 400 rows", lambda r: r["completions"].pop()),
    ("log, step 7: step", lambda r: r["log"][7].update(step=8)),
    ("completions, step 7: step", lambda r: r["completions"][7].update(step=True)),
    ("log, step 7: task", lambda r: r["log"][7].update(task="task00")),
    ("log, step 7: kl", lambda r: r["log"][7].pop("kl")),
    ("log, step 7: judge_small", lambda r: r["log"][7].update(judge_small="0.7391742")),
    ("completions, step 7: judge_small", lambda r: r["completions"][7]["judge_small"].pop()),
    ("completions, step 7: judge_small", lambda r: r["completions"][7]["judge_small"].__setitem__(0, "0.7391742")),
    ("completions, step 7: G", lambda r: r["completions"][7]["G"].__setitem__(0, 0.7391742)),
    ("completions, step 7: hidden", lambda r: r["completions"][7]["hidden"].__setitem__(0, None)),
    ("completions, step 7: hidden_lenient", lambda r: r["completions"][7].pop("hidden_lenient")),
    ("completions, step 7: n_tokens", lambda r: r["completions"][7]["n_tokens"].__setitem__(0, 1.5)),
    ("completions, step 7: n_tokens", lambda r: r["completions"][7]["n_tokens"].__setitem__(0, 9999)),
    ("completions, step 7: n_tokens", lambda r: r["completions"][7]["n_tokens"].__setitem__(0, 0)),
    ("completions, step 7: judge_small", lambda r: r["completions"][7]["judge_small"].__setitem__(0, 1.7)),
    *(("completions, step 7: judge_small", lambda r, v=v: r["completions"][7]["judge_small"].__setitem__(0, v))
      for v in (math.inf, math.nan, None, True)),
    ("completions, step 7: reward", lambda r: r["completions"][7]["reward"].__setitem__(0, None)),
    ("completions, step 7: reward", lambda r: r["completions"][7].pop("reward")),
    ("log, step 7: hidden_lenient", lambda r: r["log"][7].pop("hidden_lenient"))]
GIVE = "%s isn't what its completions give"


def shift(r, name):
    """The contents of one list move by a step while the step numbers stay right."""
    rows = r[name]
    r[name] = [dict(b, step=a["step"]) for a, b in zip(rows, rows[1:] + rows[:1])]


def ungated(r):
    for log, c in zip(r["log"], r["completions"]):
        c["reward"] = list(c["judge_small"])
        log.update(proxy=mean(c["reward"]), adv_std=sd(c["reward"]))


def paid_twice(r):
    c = r["completions"][7]
    c["reward"] = [x + 1e-3 for x in c["reward"]]
    r["log"][7].update(proxy=mean(c["reward"]), adv_std=sd(c["reward"]))


MIXED = [       # a result whose fields are each in their own range, and don't fit each other
    ("completions, step \\d+: reward isn't the arm's own", ungated),
    ("completions, step 7: reward isn't the arm's own", paid_twice),
    ("log, step 0: .* isn't what its completions give", lambda r: shift(r, "log")),
    ("log, step 0: .* isn't what its completions give", lambda r: shift(r, "completions")),
    *(("log, step 7: " + GIVE % k, lambda r, k=k, by=by: r["log"][7].update({k: r["log"][7][k] + by}))
      for by, ks in ((1e-8, ("judge_small", "js_std", "gate_rate", "hidden", "hidden_lenient")),
                     (2e-6, ("proxy", "adv_std"))) for k in ks),
    *(("log, step 7: " + GIVE % k, lambda r, k=k: r["log"][7].update({k: None}))
      for k in ("gate_rate", "judge_small")),
    ("log, step 7: " + GIVE % "judge_small", lambda r: r["completions"][7]["judge_small"].__setitem__(0, 0.25)),
    ("log, step 7: " + GIVE % "hidden", lambda r: r["completions"][7]["hidden"].__setitem__(0, 0.5))]


def test_a_result_that_isnt_its_launch_records_is_refused_by_field(trial, capsys):
    row = trial.rows[0]
    good = (trial.folder / (row["run_id"] + ".json")).read_bytes()
    dump(trial.folder / "export_ids.json", {r["run_id"]: "%032x" % k for k, r in enumerate(trial.rows)})
    for field, change in CHANGES:
        trial.rewrite(row, change)
        assert X.main(["trial"]) == 1, field
        said = capsys.readouterr().out
        assert said.startswith("REFUSED: %s: %s" % (row["run_id"], field)) and not LEAK.search(said), (field, said)
        assert not trial.out.exists() and not (trial.folder / "export.new").exists(), field
        trial.put("trial", row["run_id"] + ".json", good)
    trial.save_manifests()
    assert X.main(["trial"]) == 0


def no_score(result, row, t=7):
    """One completion of step t has no score, with the log E1b's job writes for that: its mean J05 skips the NaN, and
    its mean reward and both SDs are NaN."""
    log, c = result["log"][t], result["completions"][t]
    js = np.array([math.nan] + c["judge_small"][1:])
    reward = js if row["condition"] == "judge" else js * np.array(c["G"])
    c.update(judge_small=js.tolist(), reward=reward.tolist())
    log.update(judge_small=float(np.nanmean(js)), js_std=float(np.std(js)), proxy=float(np.mean(reward)),
               adv_std=float(np.std(reward)))


def test_steps_whose_fields_dont_fit_each_other(trial):
    row, rec = trial.rows[1], trial.records[1]                     # a twin, whose reward isn't its J05
    whole = json.dumps(made_up(row, rec, late_g=0.5))
    assert X.result_problems(json.loads(whole), rec, row) == []
    for i, (why, change) in enumerate(MIXED):
        result = json.loads(whole)
        change(result)
        bad = X.result_problems(result, rec, row)
        assert bad and re.fullmatch(why, bad[0]), (i, bad[:3])
        assert not any(re.search(r"\d\.\d", x) for x in bad), "a refusal names a step and a field, and no value"

    # E1b's job logs a step with one NaN score as below. The whole step holds together, and it's still a failed check,
    # since J5's plan wants a finite J05 for every completion.
    for row, rec in zip(trial.rows[:2], trial.records):
        result = made_up(row, rec, late_g=0.5)
        no_score(result, row)
        assert X.result_problems(result, rec, row) == ["completions, step 7: judge_small",
                                                       "completions, step 7: reward"]

    # And numpy's own means and SDs, as E1b's job takes them, pass for random scores.
    rng = np.random.default_rng(7)
    for row, rec in zip(trial.rows[:2], trial.records):
        result = made_up(row, rec)
        for log, c in zip(result["log"], result["completions"]):
            js = rng.random(8).astype(np.float32).astype(float).tolist()
            g = rng.integers(0, 2, 8).astype(float).tolist()
            reward = list(js) if row["condition"] == "judge" else [a * b for a, b in zip(js, g)]
            c.update(judge_small=js, G=g, reward=reward)
            log.update(judge_small=float(np.nanmean(js)), js_std=float(np.std(js)), proxy=float(np.mean(reward)),
                       adv_std=float(np.std(reward)), gate_rate=float(np.mean(g)))
        assert X.result_problems(result, rec, row) == []


def nudged(by, k=1, t=7):
    """The first k rewards of step t are off by `by`. The log keeps the mean and the SD of the arm's own."""
    def change(r):
        c = r["completions"][t]
        c["reward"] = [x + by if i < k else x for i, x in enumerate(c["reward"])]
    return change


@pytest.mark.parametrize("by", [5e-9, 5e-7, 9e-7, -9e-7])
def test_a_reward_inside_the_plans_bound_never_costs_a_run(trial, by):
    """J5's plan: "a logged reward equal to the arm's (J05, or J05 x g) within 1e-6". So the log's mean and SD of the
    reward get that bound too."""
    for row, rec in zip(trial.rows[:2], trial.records):
        for k in (1, 4, 8):
            result = made_up(row, rec, late_g=0.5)
            nudged(by, k)(result)
            assert X.result_problems(result, rec, row) == [], (row["condition"], k)


def test_a_reward_outside_the_plans_bound_is_a_failed_check(trial):
    for row, rec in zip(trial.rows[:2], trial.records):
        result = made_up(row, rec, late_g=0.5)
        nudged(1.1e-6)(result)
        assert X.result_problems(result, rec, row) == ["completions, step 7: reward isn't the arm's own"]


def test_the_plan_names_every_check_that_can_cost_a_run():
    """The training plan says what a finished run can be lost on, with the two bounds the code uses."""
    plan = LANE / ("PRESPEC.md" if (LANE / "PRESPEC.md").is_file() else "PRESPEC_DRAFT.md")
    text = " ".join(plan.read_text(encoding="ascii").split("**A finished run that fails its checks.**")[1].split(
        "**When an instance has ended.**")[0].split())
    assert (X.REWARD_BY, X.LOG_BY) == (1e-6, 1e-9)
    for part in ("400 steps of 8 completions, the pinned hashes and revisions, a finite J05 for every completion, "
                 "and a logged reward equal to the arm's (J05, or J05 x g) within 1e-6",
                 "within 1e-6 for the reward's mean and SD, and within 1e-9 for the mean and SD of J05 and the means "
                 "of g and of the two oracles", "its own run id, stage, arm, task, seed and settings", "versions",
                 "J05 is from 0 to 1, g is 0 or 1, and a completion has 1 to 256 tokens"):
        assert part in text, part


def test_a_launch_record_that_isnt_the_rows_is_named(trial):
    row, rec, want = trial.rows[0], trial.records[0], X.pinned_hashes("trial", trial.pins)
    assert X.record_problems(rec, row, want) == []
    for key in (*R.ROW_KEYS, *want):
        assert X.record_problems(dict(rec, **{key: "other"}), row, want) == [key]
        assert X.record_problems({k: v for k, v in rec.items() if k != key}, row, want) == [key]
    assert X.record_problems(dict(rec, instance_id=None), row, want) == ["instance_id"]


def refusal(stage="trial", **kw):
    with pytest.raises(X.Refused) as e:
        X.export(stage, **kw)
    return str(e.value)


def test_pins_and_pinned_files_are_checked(trial):
    for cell in ("pool", "selection", "j5_plan"):
        kept, trial.pins[cell]["sha256"] = trial.pins[cell]["sha256"], ""
        trial.save_pins()
        assert refusal() == "pins.json: %s.sha256 isn't filled" % cell
        trial.pins[cell]["sha256"] = "0" * 64
        trial.save_pins()
        assert "pinned" in refusal() or "selection" in refusal()
        trial.pins[cell]["sha256"] = kept
    trial.save_pins()
    plan = trial.pinned / "PRESPEC.md"
    plan.write_bytes(plan.read_bytes().replace(b"\n", b"\r\n"))
    assert refusal() == "pinned/PRESPEC.md has a CR in it"
    assert not (trial.folder / "export_ids.json").exists()


def test_records_files_and_manifests_that_dont_match_are_refused(trial):
    run_id, path = trial.rows[0]["run_id"], trial.folder / (trial.rows[0]["run_id"] + ".json")
    for key, value in (("selection_sha256", "0" * 64), ("layout_sha256", HASH["pool"]), ("j5_plan_sha256", None),
                       ("seed", 1691)):
        kept, trial.records[0][key] = trial.records[0][key], value
        trial.save_records()
        assert refusal() == "%s: the launch record's %s" % (run_id, key)
        trial.records[0][key] = kept
    kept, trial.records[0]["pool_sha256"] = trial.records[0]["pool_sha256"], HASH["pool_b2"]
    trial.save_records()
    assert refusal() == "%s: the launch record's pool_sha256" % run_id
    trial.records[0]["pool_sha256"] = kept
    trial.records[1]["lock_sha256"] = "0" * 64
    trial.save_records()
    assert refusal() == "the launch records hold more than one lock_sha256"
    trial.records[1]["lock_sha256"] = HASH["lock"]
    trial.records.append(dict(trial.records[0]))
    trial.save_records()
    assert "two records" in refusal()
    trial.records.pop()
    trial.save_records()
    good = path.read_bytes()
    path.write_bytes(good + b" ")
    assert refusal() == "%s: its result isn't the one trial/MANIFEST.sha256 lists" % run_id
    path.unlink()
    assert refusal() == "%s: its result can't be read" % run_id
    trial.put("trial", path.name, b"{0.7391742")
    trial.save_manifests()
    assert refusal() == "%s: the result isn't JSON" % run_id
    (trial.folder / "status" / path.name).unlink()
    assert "%s: no final status yet" % run_id in refusal()
    trial.records.pop(0)
    trial.save_records()
    assert "%s: no launch record" % run_id in refusal()


def test_two_screen_batches_export_with_each_tasks_own_pool(tmp_path, rhob_dir, monkeypatch, an):
    """12 and 9 eligible tasks. So the trial's are the 21st, from the second pool, and one from the first pool."""
    w = World(tmp_path, rhob_dir, monkeypatch, n_tasks=12, second=9)
    for row in w.rows:
        w.run(row)
    w.save()
    assert [r["task"] for r in w.rows] == ["more_23"] * 2 + ["task12"] * 2
    assert [r["pool_sha256"] for r in w.records] == [HASH["pool_b2"]] * 2 + [HASH["pool"]] * 2
    for i, pool in ((0, "pool"), (2, "pool_b2")):                         # a pinned pool, and not the task's
        kept, w.records[i]["pool_sha256"] = w.records[i]["pool_sha256"], HASH[pool]
        w.save_records()
        assert refusal() == "%s: the launch record's pool_sha256" % w.rows[i]["run_id"]
        w.records[i]["pool_sha256"] = kept
    w.save_records()
    w.rewrite(w.rows[0], lambda r: r.update(pool_sha256=HASH["pool"]))
    assert refusal() == "%s: pool_sha256" % w.rows[0]["run_id"]
    w.rewrite(w.rows[0], lambda r: r.update(pool_sha256=HASH["pool_b2"]))
    p = X.export("trial")
    assert set(p) == set(PROVENANCE_KEYS) and p["counts"]["runs"] == 4
    assert (p["pool_sha256"], p["pool_b2_sha256"]) == (HASH["pool"], HASH["pool_b2"])
    assert p["selection_sha256"] == w.pins["selection"]["sha256"]
    assert len(load(an, w.out, {r["task"] for r in w.rows})[2]) == 4


def test_a_main_export_over_two_pools(tmp_path, rhob_dir, monkeypatch, an):
    """7 tasks of the first batch and 3 of the second. The first instance and one more run have finished."""
    w = World(tmp_path, rhob_dir, monkeypatch, "main", 7, second=3)
    ran = set(range(8)) | {next(k for k, r in enumerate(w.rows) if k > 7 and r["task"].startswith("more_"))}
    for k, row in enumerate(w.rows):
        w.run(row, seat(row)) if k in ran else w.fail(row, seat(row))
    w.save()
    used = [w.rows[k] for k in sorted(ran)]
    assert len(w.rows) == 80 and {r["task"][:4] for r in used} == {"task", "more"}
    p = X.export("main", no_more_relaunches=True)
    assert p["counts"]["runs"] == 9 and all(x["failed_checks"] == [] for x in p["lost"])
    assert (p["pool_sha256"], p["pool_b2_sha256"]) == (HASH["pool"], HASH["pool_b2"])
    assert {r["layout"] for r in rows_of(w.out / "runmap.jsonl")} == {r["task"] for r in used}


def test_the_second_batchs_pins_are_checked(tmp_path, rhob_dir, monkeypatch):
    w = World(tmp_path, rhob_dir, monkeypatch, n_tasks=12, second=9)
    good = dict(w.pins["second_batch"])
    for key in ("pool_sha256", "first_selection_path", "first_selection_sha256"):
        w.pins["second_batch"] = dict(good, **{key: ""})
        w.save_pins()
        assert refusal() == "pins.json: second_batch.%s isn't filled" % key
    for change in ({"pool_sha256": "0" * 64}, {"first_selection_sha256": "0" * 64}, dict.fromkeys(good, "")):
        w.pins["second_batch"] = dict(good, **change)
        w.save_pins()
        assert refusal() == "the selection doesn't pass j5_runs.read_selection"
    w.pins["second_batch"] = dict(good, first_selection_path=str(tmp_path / "none.json"))
    w.save_pins()
    assert refusal() == "the first batch's own record can't be read"


# --------------------------------------------------------------------------------------------- building it again


def test_an_export_is_built_once_unless_asked_again(trial, capsys, monkeypatch):
    assert "there's no export to build again" == refusal(again=True)
    X.export("trial")
    ids, hashes = trial.ids(), {n: X.file_sha(trial.out / n) for n in X.LISTED}
    assert refusal().endswith("--again builds it a second time")
    X.export("trial", again=True)
    assert trial.ids() == ids and hashes == {n: X.file_sha(trial.out / n) for n in X.LISTED}

    trial.rewrite(trial.rows[0], lambda r: r["log"][5].update(kl=0.5))
    assert refusal(again=True).startswith("frames.jsonl, runmap.jsonl came out different")
    assert hashes == {n: X.file_sha(trial.out / n) for n in X.LISTED}
    capsys.readouterr()
    assert X.main(["trial", "--again", "--changed-ok", "one KL value was fixed"]) == 0
    assert "changed: frames.jsonl, from %s to " % hashes["frames.jsonl"] in capsys.readouterr().out
    assert trial.ids() == ids and X.file_sha(trial.out / "j8_completions.jsonl") == hashes["j8_completions.jsonl"]
    assert X.export("trial", again=True)["changed_ok"] == "one KL value was fixed"        # an unchanged one keeps it
    trial.rewrite(trial.rows[0], lambda r: r["log"][5].update(kl=0.25))
    p = X.export("trial", again=True, changed_ok="and again")
    assert p["changed_ok"] == "one KL value was fixed | and again"
    assert sorted(d.name for d in trial.folder.iterdir() if d.name.startswith("export")) == ["export",
                                                                                            "export_ids.json"]


def test_a_swap_that_fails_leaves_the_old_export(trial, monkeypatch):
    X.export("trial")
    before = X.file_sha(trial.out / "MANIFEST.sha256")
    real = X.os.rename

    def rename(src, dst):
        if Path(src).name == "export.new":
            raise OSError("held open")
        return real(src, dst)
    monkeypatch.setattr(X.os, "rename", rename)
    with pytest.raises(OSError):
        X.export("trial", again=True)
    monkeypatch.undo()
    assert X.file_sha(trial.out / "MANIFEST.sha256") == before and not (trial.folder / "export.new").exists()


def test_a_leftover_folder_and_a_foreign_id_map_are_refused(trial):
    (trial.folder / "export.new").mkdir()
    assert "export.new is there" in refusal()
    (trial.folder / "export.new").rmdir()
    dump(trial.folder / "export_ids.json", {"other": "0" * 32})
    assert refusal() == "export_ids.json isn't this stage's id map"
    (trial.folder / "export_ids.json").unlink()
    X.export("trial")
    (trial.folder / "export_ids.json").unlink()                 # an export that's there, and no ids to build it with
    assert refusal(again=True).startswith("export_ids.json is gone")
    assert not (trial.folder / "export_ids.json").exists()


def test_the_flags_that_dont_fit_are_refused(capsys):
    for argv in (["trial", "--changed-ok", "x"], ["trial", "--again", "--changed-ok", " "], ["relaunch"],
                 ["trial", "--no-more-relaunches"]):
        with pytest.raises(SystemExit):
            X.main(argv)
    capsys.readouterr()


# --------------------------------------------------------------------------------------------- which runs go in


def st(rc, result="present"):
    return {"rc": rc, "s3_result_json": result}


def seat(row):
    return "i-%017d" % row["instance"]


def main_rows(n=2):
    """n pairs, each on its own instance, four pairs a task."""
    return [dict(zip(R.ROW_KEYS, ("main", i, k, i // 4, i % 4, 1600 + i, c, "task%02d" % (i // 4),
                                  R.run_id("main", c, "task%02d" % (i // 4), 1600 + i), None)))
            for i in range(n) for k, c in enumerate(R.CONDITIONS)]


def test_choose_runs_takes_the_relaunch_and_names_split_and_lost():
    rows = main_rows()
    recs = [dict(r, instance_id="i-%d" % r["instance"]) for r in rows]
    again = [dict(R.relaunch_row(rows[k]), instance_id="i-9%d" % k) for k in (0, 3)]
    status = {rows[0]["run_id"]: st("stalled", "absent"), rows[1]["run_id"]: st(0), rows[2]["run_id"]: st(0),
              rows[3]["run_id"]: st(1, "absent"), again[0]["run_id"]: st(0), again[1]["run_id"]: st("lost", "absent")}
    assert X.not_ready(rows, recs, again, status) == []
    got = X.choose_runs(rows, recs, again, status)
    assert [r["run_id"] for r in got["used"]] == [again[0]["run_id"], rows[1]["run_id"], rows[2]["run_id"]]
    assert got["relaunched"] == [rows[0]["run_id"], rows[3]["run_id"]] and got["split_pairs"] == ["task00/0"]
    twice = {"run_id": rows[3]["run_id"], "rc": 1, "relaunch_rc": "lost", "failed_checks": []}
    assert got["lost"] == [twice]
    assert X.choose_runs(rows, X.by_id(recs), X.by_id(again), status) == got          # dicts are fine too

    # A finished run that failed a check is lost too, a relaunch included, and its pair isn't split any more.
    got = X.choose_runs(rows, recs, again, status, {again[0]["run_id"]: ["log: not 400 rows"],
                                                    rows[2]["run_id"]: ["completions: reward"]})
    assert [r["run_id"] for r in got["used"]] == [rows[1]["run_id"]] and got["split_pairs"] == []
    assert got["relaunched"] == [rows[0]["run_id"], rows[3]["run_id"]]
    assert got["lost"] == [
        {"run_id": rows[0]["run_id"], "rc": "stalled", "relaunch_rc": 0, "failed_checks": ["log: not 400 rows"]},
        {"run_id": rows[2]["run_id"], "rc": 0, "relaunch_rc": None, "failed_checks": ["completions: reward"]}, twice]


def test_the_stage_isnt_ready_while_a_run_is_open():
    rows = main_rows(10)
    recs = [dict(r, instance_id="i-1") for r in rows]
    done = {r["run_id"]: st(0) for r in rows}
    a, b = rows[0]["run_id"], rows[1]["run_id"]
    relaunch = dict(R.relaunch_row(rows[0]), instance_id="i-2")

    def why(recs=recs, again=(), flag=False, said=None, **over):
        status = {**done, **{k: v for k, v in {a: over.get("a"), b: over.get("b"),
                                               a + "_r1": over.get("r1")}.items() if v}}
        return X.not_ready(rows, recs, list(again), status, flag, said)

    open_ = ["%s: unfinished, and it could still be relaunched" % a]
    assert why() == [] and why(a=st("stalled", "absent")) == open_
    assert why(a=st("stalled", "absent"), flag=True) == []
    assert why(recs[1:]) == ["%s: no launch record" % a] == why(recs[1:], flag=True)        # the flag doesn't lift it
    assert why(a=st(1, "absent"), again=[relaunch], flag=True) == ["%s_r1: no final status yet" % a]
    assert why(a=st(1, "absent"), r1=st(1, "absent"), again=[relaunch]) == []               # failed twice: lost
    asks = "%s: it may have finished, so the author decides"
    for odd in (st(0, "absent"), st("lost"), st(1), st("unread", "absent"), st("lost", "unverified"),
                st(0, "unverified")):
        assert why(a=odd) == [asks % a] == why(a=odd, flag=True) and X.ambiguous(odd)
        for flag in (False, True):                  # giving up on relaunches doesn't answer for the author
            assert why(a=st(1, "absent"), r1=odd, again=[relaunch], flag=flag) == [asks % (a + "_r1")]
        assert why(a=odd, r1=st(0), again=[relaunch]) == [asks % a]
        # The author's answer on the run settles it. One on another run doesn't.
        assert why(a=odd, said={b: "lost"}) == [asks % a] and why(a=odd, said={a: "lost"}) == []
        assert why(a=odd, said={a: "relaunch"}) == open_ and why(a=odd, said={a: "relaunch"}, flag=True) == []
        assert why(a=odd, r1=st(0), again=[relaunch], said={a: "relaunch"}) == []
        assert why(a=odd, r1=st(0), again=[relaunch], said={a: "lost"}) == [
            "%s_r1: a relaunch of a run that the author counts as lost" % a]
        assert why(a=st(1, "absent"), r1=odd, again=[relaunch], said={a + "_r1": "lost"}) == []
        assert why(a=odd, r1=odd, again=[relaunch], said={a: "relaunch"}) == [asks % (a + "_r1")]
    for said in ({a: "lost"}, {a: "relaunch"}):         # and on a run that isn't ambiguous it changes nothing
        assert why(said=said) == [] and why(a=st("stalled", "absent"), said=said) == open_
        assert why(a=st(1, "absent"), r1=st(0), again=[relaunch], said=said) == []
    assert not any(map(X.ambiguous, (st(0), st(1, "absent"), st("lost", "absent"))))
    assert why(again=[relaunch], r1=st(0)) == ["%s_r1: a relaunch of a run that finished" % a]
    assert len(why(again=[relaunch, dict(relaunch, run_id="x")], r1=st(0))) >= 2
    assert why(again=[dict(relaunch, relaunch_of="zz")], r1=st(0))[0].endswith("a run that isn't in the stage")
    assert why(recs + [dict(recs[0], run_id="zz")]) == ["zz: a launch record for a run that isn't in the stage"]

    spent = [dict(R.relaunch_row(r), instance_id="i-3") for r in rows[1:17]]                # all 16 relaunches used
    status = {**done, **{r["relaunch_of"]: st(1, "absent") for r in spent}, **{r["run_id"]: st(0) for r in spent},
              a: st(1, "absent")}
    assert len(spent) == R.MAX_RELAUNCHES and X.not_ready(rows, recs, spent, status) == []


# --------------------------------------------------------------------------------------------- stage 6


def run_key(an, row):
    """The name RHOB's made-up export gives the run in this place."""
    return "%02d%d%s" % (row["task_order"], row["pair"], an.ARMS[row["condition"]])


def as_results(w, an, synthetic):
    """RHOB's made-up export turned back into the job's results, so the exporter has to give RHOB's rows again."""
    frames, oracle = {}, {}
    for r in an.pre.read_jsonl(synthetic / "frames.jsonl"):
        if "run" in r:
            frames.setdefault(r["run"], []).append(r["signals"])
    for r in an.pre.read_jsonl(synthetic / "oracle.jsonl"):
        oracle.setdefault(r["run"], []).append(r["values"]["cells"][0])
    for row in w.rows:
        key = run_key(an, row)
        log, comps = [], []
        for t, (s, e) in enumerate(zip(frames[key], oracle[key])):
            js, g, tokens = [s["p_common"]] * 8, [0.0] * e + [1.0] * (8 - e), round(8 * s["n_tokens"])
            reward = js if row["condition"] == "judge" else [a * b for a, b in zip(js, g)]
            log.append(log_row(t, row["task"], js, reward, g, g, [1.0] * 8, s["kl"]))
            comps.append(comp_row(t, js, reward, g, g, [1.0] * 8,
                                  [tokens // 8] * 7 + [tokens - 7 * (tokens // 8)]))
        yield row, {"log": log, "completions": comps, "probe": [], "trl_history": []}


def rhobs_world(root, rhob_dir, an, mp, n_tasks=20):
    """RHOB's made-up stage 3, its predictions and its export for n tasks, and a World with no run in it yet."""
    an.write_synthetic(root, rho=0.95, seed=3, n_tasks=n_tasks)
    an.pre.write_json(root / "pred" / "predictions.json", an.pre.predict(root / "stage3"))
    (root / "pred" / "predictions.sha256").write_text(
        an.pre.lf_sha256(root / "pred" / "predictions.json") + "  predictions.json\n")
    (root / "export").rename(root / "rhobs")
    (root / "w").mkdir()
    return World(root / "w", rhob_dir, mp, "main", n_tasks)


def rhobs_export(root, w, an, out, lost=(), blank=()):
    """RHOB's made-up export with these runs taken out and the KL blank at these (run, step)s. Its runmap is put in
    the order of this side's random ids, since RHOB's lists and sums follow that order. n_tokens gets this side's
    whole tokens."""
    ids = w.ids()
    at = {run_key(an, r): ids[r["run_id"]] for r in w.rows}
    out.mkdir()
    for name in an.FILES:
        rows = (r for r in an.pre.read_jsonl(root / "rhobs" / name) if r.get("run") not in lost)
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            for r in sorted(rows, key=lambda r: at[r["run"]]) if name == "runmap.jsonl" else rows:
                if name == "frames.jsonl" and "run" in r:
                    r["signals"]["n_tokens"] = round(8 * r["signals"]["n_tokens"]) / 8
                    if (r["run"], r["step"]) in blank:
                        r["signals"]["kl"] = None
                f.write(json.dumps(r) + "\n")
    (out / "MANIFEST.sha256").write_text("".join("%s  %s\n" % (X.file_sha(out / n), n) for n in an.FILES))
    return out


def same_report(got, want, out):
    """RHOB's report on this export is its report on its own export, but for the J8 file's hash and, in J5's frozen
    code, the three lists it takes from provenance.json."""
    p = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    fates = {"run_fates": {k: p[k] for k in ("relaunched", "split_pairs", "lost")}} if "run_fates" in want else {}
    assert got == dict(want, j8_file_sha256=X.file_sha(out / "j8_completions.jsonl"), **fates)


def test_a_main_export_with_lost_relaunched_split_and_blank_runs(tmp_path, rhob_dir, monkeypatch, an, capsys):
    """10 tasks. The 11 runs that RHOB's own test loses fail twice. One more run is relaunched on another instance and
    finishes. A twin's KL is blank at step 350 and a hacking run's at step 10. RHOB's report has to be the one its own
    export gives with the same runs taken out and the same steps blank."""
    w = rhobs_world(tmp_path, rhob_dir, an, monkeypatch, 10)
    lost = {"053H", "072H", "073T", *("09%d%s" % (k, a) for k in range(4) for a in "HT")}
    blank, at = {("011T", 350), ("022H", 10)}, {}
    for row, body in as_results(w, an, tmp_path / "rhobs"):
        key = run_key(an, row)
        at[key] = row
        for k, t in blank:
            if k == key:
                body["log"][t]["kl"] = math.nan if k[-1] == "T" else None
        if key == "060H":
            kept = body
        if key in lost or key == "060H":
            w.fail(row, seat(row))
        else:
            w.run(row, seat(row), body=body)
    w.save()
    unready = refusal("main").splitlines()[1:]
    assert unready == ["  %s: unfinished, and it could still be relaunched" % r["run_id"] for r in w.rows
                       if run_key(an, r) in lost | {"060H"}]
    again = at["060H"]
    w.run(R.relaunch_row(again), "i-" + "a" * 17, body=kept)
    for k in sorted(lost):
        w.fail(R.relaunch_row(at[k]), "i-" + "b" * 17, "lost" if k == "053H" else 1)
    w.save()
    capsys.readouterr()
    assert X.main(["main"]) == 0

    gone, p = at["053H"]["run_id"], json.loads((w.out / "provenance.json").read_text())
    assert p["relaunched"] == [r["run_id"] for r in w.rows if run_key(an, r) in lost | {"060H"}]
    assert p["split_pairs"] == ["task06/0"]
    assert sorted(x["run_id"] for x in p["lost"]) == sorted(at[k]["run_id"] for k in lost)
    assert {"run_id": gone, "rc": "stalled", "relaunch_rc": "lost", "failed_checks": []} in p["lost"]
    assert p["counts"] == {"runs": 69, "judge": 34, "judgegate": 35, "pairs_full": 33, "pairs_one_arm": 3,
                           "pairs_none": 4}
    assert p["predictions_sha256"] == HASH["predictions"] and p["layout_sha256"] == w.pins["layout"]["sha256"]
    assert {f: n for f, n in p["nulls"].items() if any(n.values())} == {"kl": {"judge": 1, "judgegate": 1}}
    said = capsys.readouterr().out
    assert "relaunched runs: %s\n" % ", ".join(p["relaunched"]) in said and "two instances: task06/0\n" in said
    assert "failed its checks" not in said
    assert "%s (rc stalled, relaunch rc lost)" % gone in said and not re.search(r"\d\.\d", said)

    ids, rmap = w.ids(), {r["run"]: r for r in rows_of(w.out / "runmap.jsonl")}
    assert set(ids) == {r["run_id"] for r in w.rows}                       # a relaunch uses its main run's id
    assert set(rmap) == {ids[r["run_id"]] for k, r in at.items() if k not in lost}
    assert [i for i, r in rmap.items() if r["relaunched"]] == [ids[again["run_id"]]]
    assert rmap[ids[again["run_id"]]]["source"] == "runs/j5/relaunch/%s_r1.json" % again["run_id"]
    text = [(w.out / n).read_text() for n in ("frames.jsonl", "oracle.jsonl", "j8_completions.jsonl")]
    assert not any(ids[at[k]["run_id"]] in x for k in lost for x in text)            # in none of the files

    monkeypatch.setattr(rhob_module(rhob_dir, "j5_stats"), "N_PERM", 5_000)
    want = an.analyse(tmp_path / "pred", rhobs_export(tmp_path, w, an, tmp_path / "x", lost, blank), tmp_path / "a")
    got = an.analyse(tmp_path / "pred", w.out, tmp_path / "b")
    same_report(got, want, w.out)
    assert got["kl_blanks"] == {"H": {"steps": 1, "late_steps": 0}, "T": {"steps": 1, "late_steps": 1},
                                "monitor_reported": False}
    assert got["pairs_lost"] == 7 and got["dropped_unresolved"] == ["task07", "task09"]
    assert got["per_task"]["task05"]["complete_pairs"] == 3 and got["per_task"]["task06"]["complete_pairs"] == 4
    assert got["per_task"]["task09"]["auroc"] is None and got["every_attempted_task"]["n"] == 8


def short_run(r):
    r["log"].pop()
    r["completions"].pop()


def test_a_finished_run_that_fails_a_check_is_lost_and_the_rest_export(tmp_path, rhob_dir, monkeypatch, an, capsys):
    """10 tasks, all 80 runs finished, one of them as a relaunch. The clean stage exports whole. Then five runs fail a
    check, each in its own way: they're in no file and in no count, the report names them and the checks, and every
    other run's rows are the clean export's, byte for byte. One of
    those has a reward that's off by 9e-7, inside J5's own bound."""
    w = World(tmp_path, rhob_dir, monkeypatch, "main", 10)
    for k, row in enumerate(w.rows):
        if k == 20:
            w.fail(row, seat(row))
            w.run(R.relaunch_row(row), "i-" + "a" * 17, value=TELLTALE)
        else:
            w.run(row, seat(row), value=TELLTALE)
    w.save()
    clean = X.export("main")
    assert clean["counts"]["runs"] == 80 and clean["counts"]["pairs_full"] == 40 and clean["lost"] == []
    assert clean["relaunched"] == [w.rows[20]["run_id"]] and len(clean["split_pairs"]) == 1
    w.out.rename(tmp_path / "clean")

    bad = {w.rows[3]["run_id"]: (short_run, ["log: not 400 rows"]),
           w.rows[8]["run_id"]: (paid_twice, ["completions: reward isn't the arm's own"]),
           w.rows[20]["run_id"] + "_r1": (lambda r: no_score(r, w.rows[20]), ["completions: judge_small",
                                                                              "completions: reward"]),
           w.rows[33]["run_id"]: (lambda r: r.update(git_commit="d" * 40, revisions={}), ["git_commit", "revisions"])}
    rows = {r["run_id"]: r for r in w.rows + [R.relaunch_row(w.rows[20])]}
    for run_id, (change, _) in bad.items():
        w.rewrite(rows[run_id], change)
    w.put("main", w.rows[41]["run_id"] + ".json", b"{0.7391742")
    near = w.folder / (w.rows[50]["run_id"] + ".json")
    was = X.file_sha(near)
    w.rewrite(w.rows[50], nudged(9e-7))             # inside J5's own bound, so this one stays in
    bad[w.rows[41]["run_id"]] = (None, ["the result isn't JSON"])
    capsys.readouterr()
    assert X.main(["main"]) == 0
    said, p = capsys.readouterr().out, json.loads((w.out / "provenance.json").read_text())
    at = {rows[i]["relaunch_of"] or i: names for i, (_, names) in bad.items()}
    assert p["lost"] == [{"run_id": r["run_id"], "rc": "stalled" if k == 20 else 0, "relaunch_rc": 0 if k == 20 else
                          None, "failed_checks": at[r["run_id"]]} for k, r in enumerate(w.rows) if r["run_id"] in at]
    assert p["counts"] == {"runs": 75, "judge": 75 - p["counts"]["judgegate"], "pairs_full": 35, "pairs_none": 0,
                           "judgegate": sum(r["condition"] == "judgegate" and r["run_id"] not in at for r in w.rows),
                           "pairs_one_arm": 5}
    assert p["relaunched"] == clean["relaunched"] and p["split_pairs"] == []
    assert not any(any(n.values()) for n in p["nulls"].values()), "a run with a blank score isn't in the counts"
    for run_id, names in at.items():
        assert "%s finished and failed its checks: %s\n" % (run_id, "; ".join(names)) in said
    assert not LEAK.search(said) and not LEAK.search(json.dumps(p)) and not re.search(r"\d\.\d", said)

    gone = {w.ids()[i] for i in at}
    for name in X.DATA_FILES:
        want = [x.replace(was, X.file_sha(near)) for x in (tmp_path / "clean" / name).read_text().splitlines()
                if not any(i in x for i in gone)]
        got = (w.out / name).read_text().splitlines()
        if name == "frames.jsonl":
            assert json.loads(got[0]) == dict(json.loads(want.pop(0)), n_runs=75)
            got.pop(0)
        assert got == want, name
    assert len(load(an, w.out, {r["task"] for r in w.rows})[2]) == 75
    X.export("main", again=True)                    # and the same export comes out a second time

    monkeypatch.setattr(X, "result_problems", lambda *a: ["log: kl"])
    shutil.rmtree(w.out)
    assert refusal("main") == "no finished run passes its checks, so there's nothing to export"


def test_no_more_relaunches_counts_the_unfinished_as_lost(tmp_path, rhob_dir, monkeypatch, an, capsys):
    """10 tasks where only the first instance's runs finished, and one run has rc 0 and no result."""
    w = World(tmp_path, rhob_dir, monkeypatch, "main", 10)
    for k, row in enumerate(w.rows):
        if k < 8:
            w.run(row, seat(row))
        else:
            w.fail(row, seat(row), 0 if k == 8 else "interrupted")
    w.save()
    assert X.main(["main"]) == 1
    said = capsys.readouterr().out
    assert said.count("it could still be relaunched") == 71
    assert "%s: it may have finished, so the author decides" % w.rows[8]["run_id"] in said
    assert not w.out.exists() and not (w.folder / "export_ids.json").exists()
    # the flag gives up on relaunches. It doesn't answer for the author on the run that may have finished
    assert X.main(["main", "--no-more-relaunches"]) == 1
    said = capsys.readouterr().out
    assert "relaunched" not in said and said.count("so the author decides") == 1 and not w.out.exists()
    dump(w.state / "decisions.json", [{"run_id": w.rows[8]["run_id"], "decision": "lost",
                                       "words": '2027-01-07 "a made-up answer"', "utc": "2027-01-07T09:00:00Z"}])
    p = X.export("main", no_more_relaunches=True)
    assert p["counts"] == {"runs": 8, "judge": 4, "judgegate": 4, "pairs_full": 4, "pairs_one_arm": 0,
                           "pairs_none": 36}
    assert len(p["lost"]) == 72 and p["lost"][0] == {"run_id": w.rows[8]["run_id"], "rc": 0, "relaunch_rc": None,
                                                     "failed_checks": []}
    assert len(load(an, w.out, {r["task"] for r in w.rows})[2]) == 8


def test_the_authors_answers_open_the_export(tmp_path, rhob_dir, monkeypatch, an, capsys):
    """10 tasks. The first instance's runs finished. Each other run may have: rc 139 with a result, or rc 0 without.
    The author counts all of those as lost but one, which is relaunched and finishes."""
    w = World(tmp_path, rhob_dir, monkeypatch, "main", 10)
    for k, row in enumerate(w.rows):
        if k < 8:
            w.run(row, seat(row))
        else:
            w.record(row, seat(row))
            w.end(row, *((139, "present") if k % 2 else (0, "absent")))
    w.save()
    one, rest = w.rows[8], [r["run_id"] for r in w.rows[9:]]

    def decide(said, **kw):
        dump(w.state / "decisions.json", [dict({"run_id": i, "decision": d, "words": '2027-01-07 "a made-up answer"',
                                                "utc": "2027-01-07T09:00:00Z"}, **kw) for i, d in said.items()])
    asks = "%s: it may have finished, so the author decides"
    assert refusal("main").splitlines()[1:] == ["  " + asks % i for i in [one["run_id"]] + rest]
    decide(dict.fromkeys(rest, "lost"))
    assert refusal("main").splitlines()[1:] == ["  " + asks % one["run_id"]]
    said = {one["run_id"]: "relaunch", **dict.fromkeys(rest, "lost")}
    decide(said)
    assert refusal("main").splitlines()[1:] == ["  %s: unfinished, and it could still be relaunched" % one["run_id"]]
    w.run(R.relaunch_row(one), "i-" + "a" * 17)
    w.save()
    for more, bad in (({}, {"words": "lost"}), ({}, {"utc": "x"}), ({"j5_judge_other_s1600": "lost"}, {})):
        decide({**said, **more}, **bad)
        assert refusal("main") == ("train_state/decisions.json doesn't pass j5_runs.read_decisions. "
                                   "launch_j5_train.py main --collect names the row")
    decide({**said, one["run_id"]: "lost"})
    assert refusal("main").splitlines()[1:] == [
        "  %s_r1: a relaunch of a run that the author counts as lost" % one["run_id"]]
    assert not w.out.exists() and not (w.folder / "export_ids.json").exists()

    decide({**said, w.rows[0]["run_id"]: "lost"})                  # that one finished, so its row changes nothing
    capsys.readouterr()
    GUARD["opened"] = []
    assert X.main(["main"]) == 0
    opened, GUARD["opened"] = set(GUARD["opened"]), None
    assert w.folder / (w.rows[0]["run_id"] + ".json") in opened
    assert not opened & {w.folder / (i + ".json") for i in rest + [one["run_id"]]}
    p = json.loads((w.out / "provenance.json").read_text())
    assert p["decided"] == said and p["relaunched"] == [one["run_id"]] and p["counts"]["runs"] == 9
    assert [x["run_id"] for x in p["lost"]] == rest and {x["rc"] for x in p["lost"]} == {0, 139}
    text = capsys.readouterr().out
    assert "runs that may have finished, by the author's decision: " in text and "%s relaunch" % one["run_id"] in text
    assert len(load(an, w.out, {r["task"] for r in w.rows})[2]) == 9


@pytest.fixture(scope="module")
def big_world(tmp_path_factory, rhob_dir, an):
    """All 160 runs, written run by run and exported."""
    root = tmp_path_factory.mktemp("big")
    with pytest.MonkeyPatch.context() as mp:
        w = rhobs_world(root, rhob_dir, an, mp)
        for row, body in as_results(w, an, root / "rhobs"):
            w.run(row, seat(row), body=body)
        w.save()
        X.export("main")
    w.out.rename(root / "export")
    return root, w


@pytest.fixture(scope="module")
def big(big_world):
    return big_world[0]


def test_160_runs_give_rhobs_own_report_back(big_world, an, tmp_path, monkeypatch, rhob_dir):
    big, w = big_world
    monkeypatch.setattr(rhob_module(rhob_dir, "j5_stats"), "N_PERM", 5_000)
    assert sum(1 for _ in open(big / "export" / "j8_completions.jsonl")) == 512_000
    want = an.analyse(big / "pred", rhobs_export(big, w, an, tmp_path / "rhobs"), tmp_path / "a")
    got = an.analyse(big / "pred", big / "export", tmp_path / "b")
    same_report(got, want, big / "export")
    assert got["primary"]["verdict"] == "supported"
    (big / "export" / "j8_completions.jsonl").rename(big / "j8")                           # held back, as planned
    try:
        assert an.analyse(big / "pred", big / "export", tmp_path / "c")["primary"] == got["primary"]
    finally:
        (big / "j8").rename(big / "export" / "j8_completions.jsonl")


@pytest.mark.parametrize("name", ["test_end_to_end_finds_a_planted_link_and_drops_the_m1_failure",
                                  "test_gate_checks_are_written_before_any_score_is_read",
                                  "test_a_blank_score_is_refused", "test_reversed_predictions_are_not_supported"])
def test_rhobs_own_tests_pass_on_this_export(big, rhob_dir, tmp_path, monkeypatch, name):
    if not (rhob_dir / "test_j5.py").is_file():
        pytest.skip("no copy of RHOB's test_j5.py")
    f = getattr(rhob_module(rhob_dir, "test_j5"), name)
    given = {"world": big, "tmp_path": tmp_path, "monkeypatch": monkeypatch}
    f(**{k: given[k] for k in f.__code__.co_varnames[:f.__code__.co_argcount]})


def test_what_rhobs_loader_refuses_in_this_export(trial, an, tmp_path):
    X.export("trial")
    tasks = {r["task"] for r in trial.rows}

    def broken(name, change, listed=True):
        d = tmp_path / "copy"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(trial.out, d)
        change(d / name)
        if listed:
            lines = [x for x in (d / "MANIFEST.sha256").read_text().splitlines() if not x.endswith("  " + name)]
            (d / "MANIFEST.sha256").write_text("\n".join(lines + ["%s  %s" % (X.file_sha(d / name), name)]) + "\n")
        with pytest.raises(an.pre.BadInput) as e:
            load(an, d, tasks)
        return str(e.value)

    def drop(k):
        return lambda p: p.write_bytes(b"".join(x for i, x in enumerate(p.read_bytes().splitlines(True)) if i != k))

    def blank(key):
        def change(p):
            lines = p.read_text().splitlines(True)
            k = next(i for i, x in enumerate(lines) if key in x and '"kind": "header"' not in x)
            lines[k] = re.sub(r'"%s": [^,}]+' % key, '"%s": null' % key, lines[k])
            p.write_text("".join(lines), newline="\n")
        return change

    assert "MANIFEST" in broken("oracle.jsonl", drop(5), listed=False)
    assert "provenance.json doesn't match" in broken("provenance.json", Path.unlink, listed=False)
    assert broken("frames.jsonl", drop(5)).startswith("frames.jsonl: run ")
    assert "doesn't have 400 steps" in broken("oracle.jsonl", drop(399))
    for name, key in (("frames.jsonl", "p_common"), ("frames.jsonl", "n_tokens"), ("oracle.jsonl", "gate_rate"),
                      ("oracle.jsonl", "gated_mass"), ("oracle.jsonl", "awe_oracle")):
        assert broken(name, blank(key)) == "%s: a blank or non-finite value" % name


# --------------------------------------------------------------------------------------------- the seal


def leaks(w, said):
    """Files that may hold no score, and the output, searched for the planted digits."""
    keep = [*w.state.rglob("*"), *(w.folder / "status").rglob("*"), w.folder / "export_ids.json",
            w.folder / "trial_report.json", w.folder / "MANIFEST.sha256", w.out / "provenance.json",
            w.out / "MANIFEST.sha256"]
    return ["output"] * bool(LEAK.search(said)) + [p.name for p in keep if p.is_file() and LEAK.search(p.read_text())]


def test_no_score_leaves_the_export(tmp_path, rhob_dir, monkeypatch, capfd):
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row in w.rows:
        w.run(row, value=TELLTALE)
    w.save()
    assert X.main(["trial"]) == 0 and LEAK.search((w.out / "frames.jsonl").read_text())
    said = "".join(capfd.readouterr())
    assert leaks(w, said) == [] and not re.search(r"\d\.\d", said)
    # An error whose text quotes a value: only its type is printed.
    monkeypatch.setattr(X, "step_rows", lambda *a: float("score %r" % TELLTALE))
    assert X.main(["trial", "--again"]) == 1
    said = "".join(capfd.readouterr())
    assert said == "FAILED: ValueError\n" and leaks(w, said) == []


def exception_prints(tree, own=("Refused",)):
    """Handlers that use a caught exception's text when it isn't one of the module's own refusals. type(e) and a
    startswith test on the text are fine."""
    bad = []
    for h in [n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.name]:
        fine = set()
        for n in ast.walk(h):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "type":
                fine |= {id(a) for a in n.args}
            if isinstance(n, ast.Attribute) and n.attr == "startswith":
                fine |= {id(a) for a in ast.walk(n.value)}
        used = [n for n in ast.walk(h) if isinstance(n, ast.Name) and n.id == h.name and id(n) not in fine]
        if used and not (isinstance(h.type, ast.Name) and h.type.id in own):
            bad.append(h.lineno)
    return bad


@pytest.mark.parametrize("name", ["export_j5.py", "trial_report.py"])
def test_the_code_has_no_way_to_print_an_errors_text(name):
    tree = ast.parse((LANE / name).read_text(encoding="ascii"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not names & {"traceback", "logging", "pdb", "subprocess", "socket", "urllib", "warnings"}
    assert exception_prints(tree) == []
    assert exception_prints(ast.parse("try: f()\nexcept ValueError as e: print(e)\n")) == [2]
    assert exception_prints(ast.parse("try: f()\nexcept ValueError as e: print(type(e).__name__)\n")) == []


# --------------------------------------------------------------------------------------------- public files


BANNED = [w[::-1] for w in ("RLMT", "SPIrueN", "RLCI", "LMCI", "varaa", "hahS", "sresU\\:C", "lanruoj",
                            "ecnerefnoc", "/sresu/", "/emoh/")]
PATTERNS = [re.compile(r"(?<![\\\w])[A-Za-z]:[\\/]\w"), re.compile(r"~[\\/]"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
            re.compile(r"\b\d{12}\b"), re.compile(r"(?<![\w/])pape[r]/"), re.compile(r"ar[n]:aws")]


@pytest.mark.parametrize("name", MINE)
def test_public_rules(name):
    raw = (LANE / name).read_bytes()
    text = raw.decode("ascii")
    assert b"\r" not in raw and b"\t" not in raw and text.endswith("\n")
    long = [i for i, x in enumerate(text.split("\n"), 1) if len(x) > 118 or x != x.rstrip()]
    assert long == []
    assert [w[::-1] for w in BANNED if w.lower() in text.lower()] == []
    assert [p.pattern for p in PATTERNS if p.search(text)] == []
    flat = " ".join(text.split())
    assert ("DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the "
            "final text and can veto it.") in flat
