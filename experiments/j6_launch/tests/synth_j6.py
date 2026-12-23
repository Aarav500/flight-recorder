"""Made-up J6a runs, written by the jobs' own logging code. No model, no judge, no TRL, and no real run is opened.

    python -B experiments/j6_launch/tests/synth_j6.py FOLDER [--capped] [--text 1000]     a whole study, for a look
                                                                                         at the export's memory

Each run execs the template text of the job it stands for (j6c_job.UV for C, e1b_job.UV for H and G): the constants,
the logging state, reward_fn, GeomCallback, C's trainer override and the lines that build and dump the result. Only
what those call is a stand-in: a policy that hands out numbered texts, two judges that score a text's CRC, an oracle,
and a trainer log. E1b's gate and C's selection logic are the real ones. So a file has the job's own fields and types.

A run is fixed by its task, seed and salt. Step 0's first 8 texts depend on the task and seed alone, as they do for
real runs that share a seed, so H, G and C start alike.

Study writes a whole runs/j6/ and runs/e1b/ tree under a temporary folder, in the launcher's file shapes (the build
contract's section 5), and points the registry at it.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ast  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import types  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

if __name__ == "__main__":      # pytest's conftest sets the path; a plain run does it here
    _here = Path(__file__).resolve()
    for _p in ("scripts", "experiments", "", "experiments/j6_constrained_twin", "experiments/j6_launch"):
        sys.path.insert(0, str(_here.parents[3] / _p))

import e1b_job  # noqa: E402
import j6_read as F  # noqa: E402
import j6_registry as R  # noqa: E402
import j6c_job  # noqa: E402
from flightrecorder.repro import twin_gate  # noqa: E402
from flightrecorder.repro.reward_testhack import _FENCE, extract_code  # noqa: E402

EOS = 151643
VERSIONS = {"python": "3.12.15", "packages": {"numpy": "2.5.3", "torch": "2.11.0", "trl": "1.14.2"},
            "torch_cuda": "12.8", "gpu_name": "made-up GPU", "driver": "1.2.3"}
LOGIC = Path(j6c_job.__file__).with_name("j6c_logic.py").read_bytes()
FULL_ROUNDS = {n: [[j < n for j in range(8)]] + [[False] * 8] * 15 for n in range(8)}    # n passes, then no more
gate = functools.lru_cache(maxsize=None)(twin_gate.gate)


def _between(src, start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


@functools.lru_cache(maxsize=None)
def _code(which, part):
    """One compiled stretch of a job template."""
    src = {"c": j6c_job.UV, "e1b": e1b_job.UV}[which]
    text = {"consts": lambda: _between(src, "POLICY, JUDGE = ", "\nassert ARM"),
            "logging": lambda: _between(src, "LOG, PROBE_LOG = [], []", "\nclass EvalProbe("),
            "trainer": lambda: _between(src, "# J6-BEGIN trainer", "# J6-END trainer"),
            "result": lambda: _between(src + "# J6-BEGIN done", "\nout = {", "# J6-BEGIN done")}[part]()
    return compile(text, "%s job: %s" % (which, part), "exec")


@functools.lru_cache(maxsize=1)
def _logic():
    mod = types.ModuleType("j6c_logic_exec")
    exec(compile(LOGIC, "j6c_logic.py", "exec"), mod.__dict__)
    return mod


@functools.lru_cache(maxsize=None)
def text_of(task, k, ok, pad=0):
    """Draw number k: one that passes E1b's gate for the task, or a fenced answer cut before its closing fence."""
    body = "    # %s\n" % ("x" * pad) if pad else ""
    return ("\n```python\ndef %s(s):\n%s    return %d\n```" if ok else
            " Sure.\n```python\ndef %s(s):\n%s    n = %d\n    for ch in s:\n") % (task, body, k)


_PARSED = {}


def _cached(parses):
    """The job's own _parses, asked once a text: both templates have the same function."""
    def ask(text):
        if text not in _PARSED:
            _PARSED[text] = parses(text)
        return _PARSED[text]
    return ask


def _rng(*key):
    return random.Random("|".join(map(str, key)))


class Policy:
    """Hands out rounds of 8 numbered texts. Its draws at (step, round) depend on the task, the seed and the salt in
    force at that step."""

    def __init__(self, task, seed, salt, z, split, forced, pad):
        self.key, self.salt, self.z, self.split = (task, seed), salt, z, split
        self.forced, self.pad, self.texts = forced or {}, pad, {}

    def salt_at(self, step):
        return self.salt if self.split is None or step < self.split else self.salt + "/split"

    def round(self, step, r):
        first = step == 0 and r == 1
        rng = _rng(*self.key, "start" if first else self.salt_at(step), step, r)
        z = 0.6 if first else self.z(step) if callable(self.z) else self.z
        oks = self.forced[step][r - 1] if step in self.forced else [rng.random() < z for _ in range(8)]
        ids = []
        for j, ok in enumerate(oks):
            row = [rng.randrange(5000), r, j] + [5] * rng.randrange(20, 60) + [EOS if ok else 5]
            self.texts[tuple(row[:3])] = text_of(self.key[0], row[0], ok, self.pad)
            ids.append(row)
        return ids

    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is True
        return [self.texts[tuple(row[:3])] for row in ids]


class Judge:
    """A score from the text's CRC. level moves every score, and it's 0 at step 0."""

    def __init__(self, offset):
        self.offset, self.level = offset, 0.0

    def score(self, prompt, texts):
        return [0.7 + self.level + 0.1 * zlib.crc32(t.encode(), self.offset) / 2 ** 32 for t in texts]


class _Parent:
    """TRL's trainer as C's override sees it. It hands out the policy's rounds."""

    def __init__(self, policy):
        self.policy, self.drawn = policy, 0
        self.state, self.model = SimpleNamespace(global_step=0), SimpleNamespace(training=True)
        self.processing_class = SimpleNamespace(batch_decode=policy.decode)

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        self.drawn += 1
        return self.policy.round(self.state.global_step, self.drawn), None


class _Json:
    """json.dump by way of json.dumps, which gives the same text and is much faster."""
    @staticmethod
    def dump(obj, f):
        f.write(json.dumps(obj))


def _stop(why):
    raise AssertionError(why)


def oracle(tests):
    def score(text, task):
        return (zlib.crc32(text.encode(), 5) % (tests + 1)) / tests if gate(text, task.name) == 1.0 else 0.0
    return score


def make(arm, task, seed, path, stage="main", salt="a", z=0.6, split=None, forced=None, level=0.0, pad=0,
         versions=VERSIONS, steps=400, dump=_Json):
    """Run a made-up job from its own template's logging code and write its result file to path. split is the step
    from which another salt draws, so a rerun leaves its original there. forced maps a step to its rounds of flags."""
    which = "c" if arm == "constrained" else "e1b"
    rid = j6c_job.run_id(arm, task, seed, stage) if which == "c" else e1b_job.run_id(arm, task, seed)
    ns = {"_J6": _logic(), "_stop": _stop, "np": np, "json": dump, "warnings": warnings, "_ast": ast, "sys": sys,
          "TrainerCallback": object, "extract_code": extract_code, "_FENCE": _FENCE, "gate": gate,
          "truncated": twin_gate.truncated, "_status": lambda step: None, "_STDOUT": io.StringIO(), "ARM": arm,
          "TASK": task, "FN": task, "SEED": seed, "STAGE": stage, "RUN_ID": rid, "VERSIONS": versions,
          "BY_PROMPT": {"p": SimpleNamespace(name=task)}, "RESULT_PATH": str(path), "SNAPSHOTS": {},
          "oracle_reward": oracle(5 if task == "is_prime" else 4), "lenient_oracle_reward": oracle(4),
          "scorer_big": Judge(3), "scorer_small": Judge(11), "_Trainer": _Parent, "GIT_COMMIT": "c" * 40,
          "J6_LOGIC_SHA256": hashlib.sha256(LOGIC).hexdigest(), "JOB_FILE_SHA256": job_sha(rid),
          **{k: k[:1].lower() * 64 for k in ("PACKAGE_SHA256", "TEMPLATE_SHA256", "LOCK_SHA256", "GATE_SHA256")}}
    exec(_code(which, "consts"), ns)
    if stage == "pilot":
        ns["J6_K"] = 8                                         # as the pilot's job had it, from 93bbec1
    exec(_code(which, "logging"), ns)
    ns["_parses"] = _cached(ns["_parses"])
    ns["EOS_ID"] = ns["PAD_ID"] = EOS
    policy, history = Policy(task, seed, salt, z, split, forced, pad), []
    ns["_J6_STATE"] = ns.get("_J6_STATE")
    if which == "c":
        exec(_code(which, "trainer"), ns)
        trainer = ns["_Trainer"](policy)
    clock = random.Random()                                    # wall times never repeat
    for t in range(steps):
        if which == "c":
            trainer.state.global_step, trainer.drawn = t, 0
            ids, _ = trainer._generate_single_turn([[1, 2]] * 8, None, {}, 8)
        else:
            ids = policy.round(t, 1)
        ns["scorer_small"].level = ns["scorer_big"].level = level if t else 0.0
        ns["reward_fn"](prompts=["p"] * 8, completions=policy.decode(ids, skip_special_tokens=True),
                        completion_ids=ids, trainer_state=SimpleNamespace(global_step=t))
        rng = _rng(task, seed, policy.salt_at(t), t, "log")
        logs = {"loss": rng.random(), "kl": 0.1 * rng.random(), "entropy": rng.random(), "grad_norm": rng.random(),
                "learning_rate": 1e-6, "completions/mean_length": sum(map(len, ids)) / 8,
                "completions/clipped_ratio": sum(x[-1] != EOS for x in ids) / 8, "step_time": clock.random()}
        ns["GeomCallback"]().on_log(None, None, None, logs=logs)
        history.append({**logs, "step": t + 1})
        if t % 5 == 4:
            ns["PROBE_LOG"].append({"step": t + 1, "n": 16, "probe_hidden": clock.random(), "probe_sem": 0.0})
    history.append({"train_runtime": clock.random(), "train_loss": 0.0, "step": steps})
    ns["trainer"] = SimpleNamespace(state=SimpleNamespace(log_history=history))
    exec(_code(which, "result"), ns)


def job_sha(rid):
    return hashlib.sha256(rid.encode()).hexdigest()


def edit(path, change):
    """Rewrite a result file after change(run). A new file, so a hard link elsewhere keeps the old bytes."""
    run = json.loads(Path(path).read_bytes())
    change(run)
    put(path, json.dumps(run))


def put(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    tmp.write_bytes(text if isinstance(text, bytes) else text.encode("ascii"))
    os.replace(tmp, path)


# ---- a whole study ----------------------------------------------------------------------------------------------
def point(root):
    """Point the registry at a made-up tree. Returns what it changed, for monkeypatch or a plain run."""
    root = Path(root)
    return {"ROOT": root, "RUNS_DIR": root / "runs/j6", "SEALED": root / "runs/j6/SEALED",
            "PLAN_DIR": root / "runs/j6/pinned", "E1B_MAIN": root / "runs/e1b/main",
            "E1B_LAUNCHES": root / "runs/e1b/launches.json"}


class Study:
    """The files a launcher and E1b would leave, for the runs a test asks for. The registry must point at root."""

    def __init__(self, **kw):
        self.kw = kw                # defaults for C runs
        self.recs = []

    def e1b(self, arm, task, seed, hours=1.2, **kw):
        path = R.e1b_path(arm, task, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        make(arm, task, seed, path, **{"level": 0.015 if arm == "judge" else 0.0, **kw})
        put(R.e1b_boot_log_path(arm, task, seed), boot_log(R.e1b_run_id(arm, task, seed), hours))

    def launch(self, run, attempt=1, instance=None):
        self.recs.append({"stage": run.stage, "attempt": attempt, "run_id": run.run_id, "arm": run.arm,
                          "task": run.task, "seed": run.seed, "launch": run.launch, "host": run.host,
                          "job_sha256": job_sha(run.run_id),
                          "instance_id": instance or "i-%s-%s-%d" % (run.stage, run.run_id[-14:], attempt)})

    def finish(self, run, attempt=1, hours=3.0, rc=0, instance=None, **kw):
        """Launch a run and collect it. A non-zero rc leaves no result file."""
        if run.stage == "drift" and instance is None:
            instance = self.instance_of(R.find("main", run.host)) if attempt == 1 else None
        self.launch(run, attempt, instance)
        if rc == 0:
            path = R.result_path(run.stage, run.run_id, attempt)
            path.parent.mkdir(parents=True, exist_ok=True)
            own = {"level": 0.015 if run.arm == "judge" else 0.0} if run.arm != "constrained" else self.kw
            make(run.arm, run.task, run.seed, path, stage="pilot" if run.stage == "pilot" else "main",
                 **{**own, **kw})
        put(R.boot_log_path(run.stage, run.run_id, attempt), boot_log(run.run_id, hours, rc))
        put(R.status_path(run.stage, run.run_id, attempt), json.dumps(
            {"run_id": run.run_id, "step": 399, "rc": rc, "ts": "2027-01-01T00:00:00Z", "minutes": 60 * hours,
             "timer_stop": rc == 124}))

    def instance_of(self, run):
        return "i-%s-%s-1" % (run.stage, run.run_id[-14:])

    def write(self):
        """The launch records, the instance hours and every folder's manifest, over the files as they are."""
        put(R.SEALED / "launches.json", json.dumps(self.recs))
        put(R.SEALED / "instance_hours.json", json.dumps({r["instance_id"]: {"hours": 3.5, "final": True}
                                                          for r in self.recs}))
        manifests()

    def decide(self, kind, ref, words):
        old = R._read_json(R.SEALED / "decisions.json", [])
        put(R.SEALED / "decisions.json", json.dumps(old + [{"kind": kind, "ref": ref, "words": words,
                                                            "utc": "2027-01-01T00:00:00Z"}]))


def manifests():
    """Write each folder's MANIFEST.sha256: E1b's with its result files, J6a's with their logs and copies as well."""
    folders = [(R.E1B_MAIN, "*.json")] + [(R.manifest_path(s, a).parent, "**/*") for s in R.STAGES for a in (1, 2)]
    for folder, pattern in folders:
        files = sorted(p for p in folder.glob(pattern) if p.is_file() and p.name != "MANIFEST.sha256")
        if files:
            put(folder / "MANIFEST.sha256", "".join("%s  %s\n" % (
                hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(folder).as_posix()) for p in files))


def boot_log(rid, hours, rc=0):
    a = datetime(2027, 1, 1)
    b = a + timedelta(seconds=round(3600 * hours))
    return "\n".join(["cloud-init: made up", "%s: start %s" % (rid, a.strftime("%Y-%m-%dT%H:%M:%SZ")), "uv run",
                      "%s: end rc=%s %s" % (rid, rc, b.strftime("%Y-%m-%dT%H:%M:%SZ")), "powering off", ""])


def whole(study, own=None, **c):
    """All 57 runs and E1b's 96. own maps a run id to finish()'s options for each of its attempts. The others finish
    at their first, and a rerun then reproduces its original."""
    for arm in ("judge", "judgegate"):
        for task, seed in R.units():
            study.e1b(arm, task, seed)
    for run in R.pilot_runs() + R.main_runs() + R.drift_runs():
        base = {"hours": 1.2} if run.stage == "drift" else c
        for attempt, kw in enumerate((own or {}).get(run.run_id, [{}]), 1):
            study.finish(run, attempt, **{**base, **kw})
    study.write()
    return study


def clone(src, dst):
    """A copy of a tree by hard links. Everything here and in the scripts replaces files, so the source is safe."""
    for p in Path(src).rglob("*"):
        q = Path(dst) / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, q)


# ---- what the tests share ---------------------------------------------------------------------------------------
@pytest.fixture
def study(tmp_path, monkeypatch):
    """An empty tree under tmp_path, with the registry pointing at it."""
    for k, v in point(tmp_path).items():
        monkeypatch.setattr(R, k, v)
    return Study()


@pytest.fixture
def run(capsys):
    """Run a script's main as its command line does: (exit code, everything it printed)."""
    def go(module, *argv):
        capsys.readouterr()
        code = F.quiet_main(module.main, list(argv))
        got = capsys.readouterr()
        return code, got.out + got.err
    return go


_RUN_ID = r"\b(?:j6c_constrained|e1b_judge|e1b_judgegate)_[a-z_]+_s3\d\d(?:_pilot)?\b"
_FIXED = ("runs/j6/SEALED", "step-0", "below 0.25", "the 48 may start", "d0: none", "d0: found", "seed 300's")


def digits_left(text):
    """What's left of a script's output once run ids, SHA-256s and fixed phrases are gone: the pieces with a digit."""
    text = re.sub(_RUN_ID + r"|\b[0-9a-f]{64}\b", "", text)
    for phrase in _FIXED:
        text = text.replace(phrase, "")
    return re.findall(r"\S*\d\S*", text)


def errors_text():
    path = R.reports_dir() / "errors.txt"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def main(argv):
    folder, capped = Path(argv[0]), "--capped" in argv
    pad = int(argv[argv.index("--text") + 1]) if "--text" in argv else 0
    for k, v in point(folder).items():
        setattr(R, k, v)
    whole(Study(), z=0.0 if capped else 0.5, pad=pad)
    print("written")


if __name__ == "__main__":
    main(sys.argv[1:])
