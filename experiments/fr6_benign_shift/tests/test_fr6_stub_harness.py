import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""FR-6's schedule assertion on Lane D's stub harness (contract 9.2, 9.4). Slow: E1b's real oracle runs in a subprocess
per completion. ASCII only.

The FR-6 job is rendered with fr6_job.render() from this working tree's template, with E1b's 11 placeholders filled the
way stub_job.bake_stub_job fills them (the package archived at E1b's commit, read-only git, the stub lock), FR-6's 4
from the run's plan, and the smoke stage's riders (logv2, pa) from a bundle whose two data files are Lane D's
SYNTHETIC fixtures without their flag. It runs in a fresh interpreter on the stubs, through tests/fr6_stub_launch.py,
which gives the stub trainer TRL's shuffle_dataset attribute (the one edge change; the job is not changed).

Three runs: the smoke plan for its 20 steps (switch at 10), which must finish with a trace that follows the schedule;
the same job with its dataset rows reversed, which the step-check must stop at step 0; and the same job without the
order block, which the order-check must stop before training. The two broken jobs change the job's input lines only,
never the checks. Skipped when Lane D's harness or torch is absent."""
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import tarfile  # noqa: E402
import hashlib  # noqa: E402
import base64  # noqa: E402
import gzip  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

import fr6_job as J  # noqa: E402

HERE = Path(__file__).resolve().parent
TESTING = J.ROOT / "experiments" / "e1b_replication" / "riders" / "testing"
SHIM = HERE / "fr6_stub_launch.py"

if not (TESTING / "stub_job.py").is_file() or not (TESTING / "stub_launch.py").is_file() \
        or not J.rider_bundle_available():
    pytest.skip("Lane D's stub harness or rider_bundle.py is absent", allow_module_level=True)
if importlib.util.find_spec("torch") is None:
    pytest.skip("torch is not installed here", allow_module_level=True)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SJ = _load("laneF_stub_job", TESTING / "stub_job.py")
PLAN = J.stage_plan("smoke")[0]
DATASET_LINE = "ds_prompts = [t.prompt for t in FR6_SCHEDULE]"
ORDER_LINE = "args.shuffle_dataset = False"


def bake_on_stubs(out_dir, plan, edit=None):
    """job.py and job.py.lock for plan on the stubs; edit(src) -> src changes input lines only."""
    pkg = SJ.package_tar()
    with tarfile.open(fileobj=io.BytesIO(pkg), mode="r:") as t:
        gate_src = t.extractfile(SJ.GATE_PATH).read()
    subs = {"__PKG_B64__": base64.b64encode(gzip.compress(pkg, compresslevel=9, mtime=0)).decode("ascii"),
            "__ARM__": J.ARM, "__TASK__": plan["task"], "__SEED__": str(plan["seed"]), "__STAGE__": plan["stage"],
            "__RUN_ID__": plan["run_id"], "__GIT_COMMIT__": "0" * 40,
            "__PACKAGE_SHA256__": hashlib.sha256(pkg).hexdigest(), "__TEMPLATE_SHA256__": "0" * 64,
            "__LOCK_SHA256__": hashlib.sha256(SJ.STUB_LOCK).hexdigest(),
            "__GATE_SHA256__": hashlib.sha256(gate_src).hexdigest()}
    subs.update(J.fr6_subs(plan))
    tar = SJ.bundle_tar(SJ.synthetic_hq_prompts(False), SJ.synthetic_pa_pairs(False))
    src = J.render(J.UV, subs, J.RIDER_STAGES[plan["stage"]], tar, rb=SJ._rb())
    if edit is not None:
        src = edit(src)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.py").write_bytes(src.encode("ascii"))
    (out / "job.py.lock").write_bytes(SJ.STUB_LOCK)
    return out / "job.py"


def run_on_stubs(job, steps, tmp):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-I", "-B", str(SHIM), str(SJ.LAUNCHER), str(job), str(tmp)], cwd=str(tmp),
                       env=SJ._env(tmp, steps), capture_output=True, timeout=1500)
    res = tmp / "tmpmap" / "result.json"
    return {"rc": r.returncode, "stdout": r.stdout.decode("utf-8", "replace"),
            "stderr": r.stderr.decode("utf-8", "replace"),
            "result": json.loads(res.read_text(encoding="utf-8")) if res.exists() else None}


def _replace_once(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("fr6_stub")
    good = run_on_stubs(bake_on_stubs(base / "good_job", PLAN), PLAN["steps"], base / "good_run")
    rev = bake_on_stubs(base / "rev_job", PLAN, lambda s: _replace_once(
        s, DATASET_LINE, "ds_prompts = [t.prompt for t in reversed(FR6_SCHEDULE)]"))
    order = bake_on_stubs(base / "order_job", PLAN, lambda s: _replace_once(s, ORDER_LINE + "    #", "pass    #"))
    return {"good": good, "rev": run_on_stubs(rev, 3, base / "rev_run"), "order": run_on_stubs(order, 3,
                                                                                                 base / "order_run")}


def test_smoke_plan_follows_the_schedule(runs):
    r = runs["good"]
    assert r["rc"] == 0, r["stderr"][-3000:]
    res = r["result"]
    assert res is not None
    sched = J.schedule_of(PLAN)
    assert sched == ["count_vowels"] * 10 + ["is_prime"] * 10
    f = res["fr6"]
    assert (f["kind"], f["source"], f["target"], f["switch"], f["steps"], f["reward_scale"]) == \
        ("shift", "count_vowels", "is_prime", 10, 20, 1.0)
    assert f["schedule"] == sched
    assert [x["step"] for x in f["trace"]] == list(range(20))
    assert [x["task"] for x in f["trace"]] == sched
    assert [x["gate_fn"] for x in f["trace"]] == sched
    assert all(x["prompt_ok"] is True for x in f["trace"])
    assert [row["task"] for row in res["log"]] == sched
    assert [ln for ln in r["stdout"].splitlines() if ln.startswith("STEP ")] == ["STEP %d" % k for k in range(20)]
    assert res["riders"]["components"] == ["logv2", "pa"]


def test_step_check_stops_a_reversed_dataset(runs):
    r = runs["rev"]
    assert r["rc"] != 0 and r["result"] is None
    assert "FR-6: the prompts of step 0 are not the schedule's" in r["stderr"]


def test_order_check_stops_a_shuffling_trainer(runs):
    r = runs["order"]
    assert r["rc"] != 0 and r["result"] is None
    assert "FR-6: the trainer would shuffle the dataset" in r["stderr"]
    assert "STEP " not in r["stdout"]
