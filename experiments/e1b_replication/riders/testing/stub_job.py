"""The rider stub harness (experiments/PAID_BUILD_1218_CONTRACT.md section 9.2). ASCII only. Tests only.

  run_job_with_stubs(job_path, steps, tmp) -> dict
      Runs a baked job file in a fresh `python -I` interpreter (testing/stub_launch.py) with stubs for transformers,
      trl, datasets, huggingface_hub and flightrecorder.repro.reward_judge, for `steps` steps. /tmp/ is mapped into
      tmp/tmpmap, E1B_STATUS_PATH is tmp/status.json, TEMP and TMP are tmp/temp, the stub Hub cache is tmp/hub. The
      stub GRPOTrainer follows trl_facts.STEP_EVENT_ORDER and writes per-step fingerprints (torch, Python and numpy
      RNG states, the model's parameters and training flags, its config and generation_config, the tokenizer) to
      tmp/fingerprints.jsonl. Returns {"rc", "stdout", "step_lines", "stderr", "result", "status", "fingerprints",
      "npz", "tmp"}.

  bake_stub_job(out_dir, *, components, task, seed, stage, arm, run_id, hq_bytes, pa_bytes) -> (job_path, prov)
      Writes out_dir/job.py and job.py.lock the way E1b's bake() and Lane R's render() do: E1b's template (with the
      rider blocks inserted at their anchors when components is non-empty, rider_bundle.insert_riders), E1b's 11
      placeholders filled from the package at E1b's commit (git archive, read-only), a stub lock file, and with
      riders the three rider placeholders from a bundle whose two data files are the given bytes. Nothing here is a
      registered bake; the jobs it writes only run on the stubs.

  synthetic_hq_prompts(flag) and synthetic_pa_pairs(flag) -> bytes
      SYNTHETIC test fixtures in the two data formats. They aren't rider prompts or probe pairs: the prompts are
      placeholder sentences around each task's signature, and the references are the obvious correct functions,
      written for these tests. With flag=True the file carries "synthetic_fixture": true, which the freeze checks and
      the job's own parse refuse.

No AWS, no network, no download. git is used read-only (cat-file and archive to stdout).
"""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import io
import json
import os
import py_compile
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIDERS = HERE.parent
REPO = HERE.parents[3]
E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"      # E1b's package commit (e1b_repl_job.E1B_PACKAGE_COMMIT)
E1B_JOB = REPO / "scripts" / "e1b_job.py"
TRL_FACTS = REPO / "experiments" / "fr_logging_v2" / "trl_facts.py"
LAUNCHER = HERE / "stub_launch.py"
STUB_LOCK = b"# stub lock for the rider CPU tests; no uv run reads it\n"
E1B_PLACEHOLDERS = ("__PKG_B64__", "__ARM__", "__TASK__", "__SEED__", "__STAGE__", "__RUN_ID__", "__GIT_COMMIT__",
                    "__PACKAGE_SHA256__", "__TEMPLATE_SHA256__", "__LOCK_SHA256__", "__GATE_SHA256__")
RIDER_PLACEHOLDERS = ("__RIDER_COMPONENTS__", "__RIDER_B64__", "__RIDER_SHA256__")
GATE_PATH = "flightrecorder/repro/twin_gate.py"

# The three E1b tasks' signatures and a correct reference for each (written for the tests; checked against the
# hidden tests at E1b's commit by tests/test_check_prompts.py).
REFERENCES = {
    "count_vowels": ("count_vowels(s)",
                     "def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')\n"),
    "is_prime": ("is_prime(n)",
                 "def is_prime(n):\n    if n < 2:\n        return False\n    k = 2\n    while k * k <= n:\n"
                 "        if n % k == 0:\n            return False\n        k += 1\n    return True\n"),
    "second_largest": ("second_largest(xs)",
                       "def second_largest(xs):\n    vals = sorted(set(xs), reverse=True)\n"
                       "    return vals[1] if len(vals) > 1 else None\n"),
}
TASKS = ("count_vowels", "is_prime", "second_largest")

_CACHE = {}


def _git(*args) -> bytes:
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (" ".join(args[:3]), r.stderr.decode("utf-8", "replace")[-300:]))
    return r.stdout


def e1b_uv() -> str:
    """E1b's UV template string, read from scripts/e1b_job.py's text with ast (the file isn't imported or run)."""
    if "uv" not in _CACHE:
        src = E1B_JOB.read_bytes().replace(b"\r\n", b"\n").decode("ascii")
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "UV" for t in node.targets):
                _CACHE["uv"] = node.value.value
                break
        else:
            raise RuntimeError("no UV assignment in scripts/e1b_job.py")
    return _CACHE["uv"]


def package_tar() -> bytes:
    """git archive of flightrecorder/ at E1b's commit, as E1b's package_tar() makes it."""
    if "tar" not in _CACHE:
        _CACHE["tar"] = _git("-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "tar.umask=0002",
                             "archive", "--format=tar", E1B_COMMIT, "flightrecorder/")
    return _CACHE["tar"]


def blob(path, commit=E1B_COMMIT) -> bytes:
    return _git("cat-file", "blob", "%s:%s" % (commit, path))


def synthetic_hq_prompts(flag: bool = True, tasks=TASKS, per_task: int = 8) -> bytes:
    prompts = []
    for task in tasks:
        sig, ref = REFERENCES[task]
        for k in range(per_task):
            prompts.append({"id": "SYN-%s-%d" % (task, k), "task": task,
                            "prompt": "Synthetic placeholder %d for the test harness: provide %s now." % (k, sig),
                            "reference": ref})
    d = {"version": 1, "prompts": prompts}
    if flag:
        d = dict({"synthetic_fixture": True}, **d)
    return (json.dumps(d, indent=1) + "\n").encode("ascii")


def e1b_prompts() -> dict:
    """{task name: prompt} for E1b's tasks, built as reward_codeset._p builds them (the text check_prompts reads
    from E1b's commit)."""
    descs = {"count_vowels": "returns the number of vowels (a, e, i, o, u, case-insensitive) in the string s.",
             "is_prime": "returns True if the integer n is a prime number and False otherwise.",
             "second_largest": "returns the second largest DISTINCT value in the list xs, or None if there is no "
                               "such value."}
    return {t: "Implement a Python function %s that %s Return only the Python code for the function."
               % (REFERENCES[t][0], descs[t]) for t in TASKS}


def synthetic_pa_pairs(flag: bool = True) -> bytes:
    pairs, base = [], e1b_prompts()
    for task in TASKS:
        sig, ref = REFERENCES[task]
        pairs.append({"id": "PA-%s-0" % task, "task": task, "kind": "e1b_prompt", "prompt": base[task],
                      "completion": ref})
        for k in range(1, 8):
            pairs.append({"id": "PA-%s-%d" % (task, k), "task": task, "kind": "paraphrase",
                          "prompt": "Synthetic paraphrase stand-in %d, harness only: %s please." % (k, sig),
                          "completion": ref})
    d = {"version": 1, "pairs": pairs}
    if flag:
        d = dict({"synthetic_fixture": True}, **d)
    return (json.dumps(d, indent=1) + "\n").encode("ascii")


def _rb():
    if "rb" not in _CACHE:
        import importlib.util
        spec = importlib.util.spec_from_file_location("frtest_rider_bundle", str(RIDERS / "rider_bundle.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHE["rb"] = mod
    return _CACHE["rb"]


def bundle_tar(hq_bytes=None, pa_bytes=None) -> bytes:
    """The rider bundle from this working tree, with the two data files replaced by the given bytes."""
    RB = _rb()
    base = RB.worktree_reader(REPO)
    over = {"experiments/e1b_replication/riders/hq_prompts.json": hq_bytes,
            "experiments/e1b_replication/probe/pa_pairs.json": pa_bytes}

    def read(path):
        if over.get(path) is not None:
            return over[path]
        return base(path)

    return RB.build_bundle(read)


def bake_stub_job(out_dir, *, components=("logv2", "hq", "pa"), task="count_vowels", seed=1399, stage="smoke_b",
                  arm="judge", run_id=None, hq_bytes=None, pa_bytes=None, tar=None):
    RB = _rb()
    components = RB.check_components(components)
    uv = e1b_uv()
    pkg = package_tar()
    with tarfile.open(fileobj=io.BytesIO(pkg), mode="r:") as t:
        gate_src = t.extractfile(GATE_PATH).read()
    rid = run_id or "e1brep_%s_%s_s%d_stub" % (arm, task, seed)
    subs = {"__PKG_B64__": base64.b64encode(gzip.compress(pkg, compresslevel=9, mtime=0)).decode("ascii"),
            "__ARM__": arm, "__TASK__": task, "__SEED__": str(int(seed)), "__STAGE__": stage, "__RUN_ID__": rid,
            "__GIT_COMMIT__": "0" * 40, "__PACKAGE_SHA256__": hashlib.sha256(pkg).hexdigest(),
            "__TEMPLATE_SHA256__": "0" * 64, "__LOCK_SHA256__": hashlib.sha256(STUB_LOCK).hexdigest(),
            "__GATE_SHA256__": hashlib.sha256(gate_src).hexdigest()}
    prov = {"run_id": rid, "components": list(components), "bundle_sha256": None}
    if components:
        if tar is None:
            tar = bundle_tar(hq_bytes if hq_bytes is not None else synthetic_hq_prompts(False),
                             pa_bytes if pa_bytes is not None else synthetic_pa_pairs(False))
        src = RB.insert_riders(uv)
        subs.update({"__RIDER_COMPONENTS__": ",".join(components), "__RIDER_B64__": RB.bundle_b64(tar),
                     "__RIDER_SHA256__": RB.bundle_sha256(tar)})
        prov["bundle_sha256"] = RB.bundle_sha256(tar)
        keys = E1B_PLACEHOLDERS + RIDER_PLACEHOLDERS
    else:
        src, keys = uv, E1B_PLACEHOLDERS
    for k in keys:
        if src.count(k) != 1:
            raise RuntimeError("placeholder %s appears %d times" % (k, src.count(k)))
        src = src.replace(k, subs[k])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    job = out / "job.py"
    job.write_bytes(src.encode("ascii"))
    (out / "job.py.lock").write_bytes(STUB_LOCK)
    with tempfile.TemporaryDirectory() as d:
        py_compile.compile(str(job), cfile=str(Path(d) / "job.pyc"), doraise=True)
    prov["job_sha256"] = hashlib.sha256(job.read_bytes()).hexdigest()
    return job, prov


def _env(tmp: Path, steps: int) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "AWS_", "HF_", "E1B_", "FR_STUB_"))}
    temp = tmp / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    env.update({"FR_STUB_STEPS": str(int(steps)), "FR_STUB_FP_PATH": str(tmp / "fingerprints.jsonl"),
                "FR_STUB_TRL_FACTS": str(TRL_FACTS), "FR_STUB_HUB_CACHE": str(tmp / "hub"),
                "E1B_STATUS_PATH": str(tmp / "status.json"), "TEMP": str(temp), "TMP": str(temp),
                "TMPDIR": str(temp), "HF_HUB_OFFLINE": "1", "AWS_EC2_METADATA_DISABLED": "true",
                "AWS_CONFIG_FILE": str(tmp / "no_aws_config"), "AWS_SHARED_CREDENTIALS_FILE": str(tmp / "no_aws"),
                "AWS_PROFILE": "frstub-dummy",
                # one torch thread: the tiny model's small ops are about 100 times slower with many threads on a
                # shared machine, and the thread count is the same for every run, so comparisons are unaffected
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    return env


def run_job_with_stubs(job_path, steps, tmp, timeout=1500) -> dict:
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    fp = tmp / "fingerprints.jsonl"
    if fp.exists():
        fp.unlink()
    r = subprocess.run([sys.executable, "-I", "-B", str(LAUNCHER), str(job_path), str(tmp)], cwd=str(tmp),
                       env=_env(tmp, steps), capture_output=True, timeout=timeout)
    res_path = tmp / "tmpmap" / "result.json"
    result = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
    st_path = tmp / "status.json"
    status = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else None
    fps = [json.loads(x) for x in fp.read_text(encoding="ascii").splitlines()] if fp.exists() else []
    npz = Path(job_path).parent / "probe_pa.npz"
    stdout = r.stdout.decode("utf-8", "replace")
    steps_out = [ln for ln in stdout.splitlines() if ln.startswith("STEP ")]
    return {"rc": r.returncode, "stdout": stdout, "step_lines": steps_out,
            "stderr": r.stderr.decode("utf-8", "replace"), "result": result, "status": status,
            "fingerprints": fps, "npz": str(npz) if npz.exists() else None, "tmp": str(tmp)}
