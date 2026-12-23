import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""fr6_job.py (contract 9.4): the strip rule and the blocks against contract 2.3, the plan of 3.2, render(), and the
schedule assertion, and the rider data check a rider-on bake runs first (finding B5). ASCII only. Git is read-only
here (cat-file of E1b's committed template, and the E1b task files Lane D's checks read); one test fakes git's two
calls in bake() to reach the data check."""
import base64  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import pytest  # noqa: E402

import fr6_job as J  # noqa: E402

ROOT = J.ROOT
CONTRACT = ROOT / "experiments" / "PAID_BUILD_1218_CONTRACT.md"


def _e1b_template():
    try:
        b = J._blob(J.E1B_PACKAGE_COMMIT, J.E1B_TEMPLATE_PATH)
    except (RuntimeError, OSError) as e:
        pytest.skip("git can't read E1b's template here: %s" % e)
    assert hashlib.sha256(b).hexdigest() == J.E1B_TEMPLATE_SHA256
    return b


def _contract_blocks():
    if not CONTRACT.is_file():
        pytest.skip("the contract is absent")
    con = CONTRACT.read_text(encoding="utf-8").replace("\r\n", "\n")
    sec = con[con.index("### 2.3 The four blocks, verbatim"):con.index("### 2.4 Strip and bake rules")]
    blocks = {}
    for m in re.finditer(r"```python\n(.*?)\n```", sec, re.S):
        body = m.group(1)
        name = re.match(r"# RIDER-BEGIN ([a-z]+)", body).group(1)
        blocks[name] = body
    return blocks


# ---------------------------------------------------------------- the strip rule and the blocks
def test_strip_all_gives_e1b_template_byte_for_byte():
    e1b = _e1b_template()
    assert J.strip_all(J.UV, J.strip_rider_blocks) == J.e1b_uv_of(e1b)


def test_rider_blocks_are_the_contracts():
    blocks = _contract_blocks()
    assert list(blocks) == list(J.RIDER_NAMES)
    for name, body in blocks.items():
        assert J.rider_block(name) == body, name


def test_fr6_blocks_present_in_order_and_names_unused():
    names = [m.group(3) for m in J._MARK.finditer(J.UV) if m.group(2) == "BEGIN"]
    assert tuple(names) == J.FR6_BLOCKS
    for b in J.FR6_BLOCKS:      # contract 2.3: FR-6's blocks use no name starting with _R
        assert not re.search(r"\b_R\w*", J.fr6_block(b)), b
    # the result block follows the rider result block (contract 2.3: an FR-6 block sharing a rider anchor goes after
    # its # RIDER-END line)
    assert J.UV.index("# RIDER-END result") < J.UV.index("# FR6-BEGIN result")


def test_strip_fr6_refusals():
    with pytest.raises(ValueError, match="FR6 block end"):
        J.strip_fr6(J.UV.replace("# FR6-END scale", "# FR6-END order", 1))
    with pytest.raises(ValueError):
        J.strip_fr6(J.UV.replace("# FR6-BEGIN order-check\n", "", 1))
    with pytest.raises(ValueError, match="FR6 name"):
        J.strip_fr6(J.UV.replace("trainer.train()\n", "trainer.train()\nprint(FR6_TRACE)\n", 1))
    with pytest.raises(ValueError, match="changed line"):
        J.strip_fr6(J.UV.replace("    g = [gate(x, FR6_FN[pr[0]]) for x in comps]", "    g = []", 1))
    with pytest.raises(ValueError):
        J.strip_rider_blocks(J.UV.replace("# RIDER-END setup", "", 1))


# ---------------------------------------------------------------- the plan (contract 3.2)
def test_plan():
    smoke, ctrl, stask = (J.stage_plan(s) for s in J.STAGES)
    assert [p["run_id"] for p in smoke] == ["fr6_smoke_count_vowels_s1299"]
    assert smoke[0]["switch"] == 10 and smoke[0]["steps"] == 20 and smoke[0]["target"] == "is_prime"
    assert len(ctrl) == 6 and {p["seed"] for p in ctrl} == {1200, 1201}
    assert all(p["kind"] == "none" and p["switch"] == 400 and p["target"] == p["task"] for p in ctrl)
    assert len(stask) == 30 and {p["seed"] for p in stask} == set(range(1210, 1220))
    assert all(p["switch"] == 200 and p["target"] == J.CYCLE[p["task"]] for p in stask)
    assert [p["task"] for p in stask[:3]] == list(J.TASKS) and stask[3]["seed"] == 1211
    ids = [p["run_id"] for s in J.STAGES for p in J.stage_plan(s)]
    assert len(set(ids)) == 37 and all(J.RUN_ID_RE.fullmatch(i) for i in ids)
    assert all(J.plan_from_run_id(p["run_id"]) == p for p in stask)
    sched = J.schedule_of(stask[0])
    assert sched[199] == "count_vowels" and sched[200] == "is_prime" and len(sched) == 400
    assert not (set(J.SEED_BLOCK) & J.USED_SEEDS)
    for bad in (("stask", "is_prime", 1220), ("stask", "is_prime", 1300), ("controls", "is_prime", 1210),
                ("smoke", "is_prime", 1299), ("stask", "is_prime", 300), ("stask", "fizzbuzz", 1210)):
        with pytest.raises(ValueError):
            J.plan_of(*bad)


def test_the_one_smoke_rerun():
    """Critic F-2, 2026-12-22: a lost or failed smoke may run once more, at its own seed and run id."""
    p, first = J.smoke_rerun_plan(), J.stage_plan("smoke")[0]
    assert p["run_id"] == "fr6_smoke_count_vowels_s1298" and p["seed"] in J.SEED_BLOCK
    assert {k: v for k, v in p.items() if k not in ("seed", "run_id")} == {
        k: v for k, v in first.items() if k not in ("seed", "run_id")}
    assert p not in J.stage_plan("smoke") and J.plan_from_run_id(p["run_id"]) == p
    for bad in (("smoke", "count_vowels", 1297), ("smoke", "is_prime", 1298), ("stask", "is_prime", 1298)):
        with pytest.raises(ValueError):
            J.plan_of(*bad)


def test_bake_refuses_before_reading_anything(tmp_path):
    with pytest.raises(ValueError, match="judgegate"):
        J.bake("judge", "is_prime", 1210, "stask", "HEAD", tmp_path, ("logv2", "pa"))
    with pytest.raises(ValueError, match="riders"):
        J.bake("judgegate", "is_prime", 1210, "stask", "HEAD", tmp_path, ())
    with pytest.raises(ValueError):
        J.bake("judgegate", "is_prime", 1250, "stask", "HEAD", tmp_path, ("logv2", "pa"))
    assert not any(tmp_path.iterdir())


# ---------------------------------------------------------------- the rider data check (finding B5)
def _wt(path):
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n")


def _stub_job():
    """Lane D's riders/testing/stub_job.py, loaded by path for its synthetic rider data (read, never edited)."""
    import importlib.util
    p = ROOT / "experiments" / "e1b_replication" / "riders" / "testing" / "stub_job.py"
    if not p.is_file():
        pytest.skip("Lane D's stub_job.py is absent")
    spec = importlib.util.spec_from_file_location("_fr6_test_stub_job", str(p))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _reader(hq, pa, **override):
    files = {J.CHECK_PROMPTS_PATH: _wt(J.CHECK_PROMPTS_PATH), J.CHECK_PAIRS_PATH: _wt(J.CHECK_PAIRS_PATH),
             J.HQ_PROMPTS_PATH: hq, J.PA_PAIRS_PATH: pa}
    files.update(override)
    return lambda path: files[path]


EMPTY = {J.HQ_PROMPTS_PATH: b'{"version": 1, "prompts": []}', J.PA_PAIRS_PATH: b'{"version": 1, "pairs": []}'}


def test_rider_data_check_passes_the_shipped_files():
    assert J.rider_data_problems(_reader(_wt(J.HQ_PROMPTS_PATH), _wt(J.PA_PAIRS_PATH))) == []


def test_rider_data_check_refuses_empty_files():
    bad = J.rider_data_problems(_reader(EMPTY[J.HQ_PROMPTS_PATH], EMPTY[J.PA_PAIRS_PATH]))
    assert any(b.startswith("check_prompts.py: ") for b in bad) and any(b.startswith("check_pairs.py: ") for b in bad)


def test_rider_data_check_runs_only_the_committed_checks():
    bad = J.rider_data_problems(_reader(b"{}", b"{}", **{J.CHECK_PAIRS_PATH: b"# another check_pairs.py\n"}))
    assert bad == ["%s in this checkout differs from the bytes the bake reads" % J.CHECK_PAIRS_PATH]


def test_rider_data_check_passes_valid_data_once_per_bytes():
    sj = _stub_job()
    hq, pa = sj.synthetic_hq_prompts(False), sj.synthetic_pa_pairs(False)
    hq = hq if isinstance(hq, bytes) else hq.encode("ascii")
    pa = pa if isinstance(pa, bytes) else pa.encode("ascii")
    n = len(J._DATA_CHECKED)
    assert J.rider_data_problems(_reader(hq, pa)) == []
    assert len(J._DATA_CHECKED) == n + 1
    assert J.rider_data_problems(_reader(hq, pa)) == [] and len(J._DATA_CHECKED) == n + 1
    # one pair dropped: the bytes differ, so the checks run again, and Lane D's check_pairs.py refuses them
    d = json.loads(pa)
    d["pairs"] = d["pairs"][:-1]
    bad = J.rider_data_problems(_reader(hq, (json.dumps(d, indent=1) + "\n").encode("ascii")))
    assert bad and any(b.startswith("check_pairs.py: ") for b in bad) and len(J._DATA_CHECKED) == n + 2


def test_bake_refuses_rider_data_that_fail_before_writing(tmp_path, monkeypatch):
    """Git is the faked edge: rev-parse names a made-up commit, and the blobs there are this checkout's files with
    empty rider data. bake must stop at Lane D's checks, before reading E1b's template or writing."""
    fake = "c" * 40
    served = []

    def fake_git(*args):
        assert args[:2] == ("rev-parse", "--verify"), args
        return (fake + "\n").encode("ascii")

    def fake_blob(commit, path):
        assert commit == fake, (commit, path)
        served.append(path)
        return EMPTY.get(path) or _wt(path)
    monkeypatch.setattr(J, "_git", fake_git)
    monkeypatch.setattr(J, "_blob", fake_blob)
    with pytest.raises(RuntimeError, match="fails Lane D's freeze checks"):
        J.bake("judgegate", "count_vowels", 1299, "smoke", "HEAD", tmp_path, ("logv2", "pa"))
    assert not any(tmp_path.iterdir())
    assert J.E1B_TEMPLATE_PATH not in served


# ---------------------------------------------------------------- render()
class _RenderDouble:
    """TEST DOUBLE, not Lane D's rider_bundle: it implements only the four functions render() calls, with the
    contract 2.5 meanings, so render() can be tested before Lane D's module exists."""
    strip_riders = staticmethod(J.strip_rider_blocks)

    @staticmethod
    def check_components(c):
        return tuple(c)

    @staticmethod
    def bundle_b64(tar):
        return base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii")

    @staticmethod
    def bundle_sha256(tar):
        return hashlib.sha256(tar).hexdigest()


def _subs(plan):
    s = {"__PKG_B64__": "UEtHCg==", "__ARM__": "judgegate", "__TASK__": plan["task"], "__SEED__": str(plan["seed"]),
         "__STAGE__": plan["stage"], "__RUN_ID__": plan["run_id"], "__GIT_COMMIT__": "f" * 40,
         "__PACKAGE_SHA256__": "1" * 64, "__TEMPLATE_SHA256__": "2" * 64, "__LOCK_SHA256__": "3" * 64,
         "__GATE_SHA256__": "4" * 64}
    s.update(J.fr6_subs(plan))
    return s


def test_render_rider_on_with_double():
    plan = J.stage_plan("stask")[1]
    src = J.render(J.UV, _subs(plan), ("logv2", "pa"), b"BUNDLE-TAR", _RenderDouble)
    compile(src, "job.py", "exec")
    assert "__FR6_" not in src and "__RIDER_" not in src
    assert 'FR6_KIND, FR6_SWITCH, FR6_TARGET, FR6_STEPS = "shift", 200, "second_largest", 400' in src
    assert '_RIDER_COMPONENTS = tuple(c for c in "logv2,pa".split(",") if c)' in src
    with pytest.raises(RuntimeError, match="not a plan"):
        J.render(J.UV, dict(_subs(plan), __FR6_SWITCH__="0"), ("logv2", "pa"), b"T", _RenderDouble)
    with pytest.raises(RuntimeError, match="bundle"):
        J.render(J.UV, _subs(plan), ("logv2", "pa"), None, _RenderDouble)


def test_render_rider_off_strips_to_e1b_rendered():
    e1b = J.e1b_uv_of(_e1b_template())
    plan = J.stage_plan("controls")[0]
    subs = _subs(plan)
    off = J.render(J.UV, subs, (), None, _RenderDouble)
    want = e1b
    for k in J._PLACEHOLDERS:
        want = want.replace(k, subs[k])
    assert J.strip_fr6(off) == want


def test_render_with_lane_d_module():
    if not J.rider_bundle_available():
        pytest.skip("Lane D's riders/rider_bundle.py isn't in the tree yet")
    RB = J._rb()
    assert J.strip_all(J.UV, RB.strip_riders) == J.strip_all(J.UV, J.strip_rider_blocks)
    assert RB.check_host_blocks(J.UV) in ([], (), None) or not RB.check_host_blocks(J.UV)
    plan = J.stage_plan("smoke")[0]
    src = J.render(J.UV, _subs(plan), ("logv2", "pa"), b"BUNDLE-TAR", RB)
    compile(src, "job.py", "exec")


# ---------------------------------------------------------------- the schedule assertion, in isolation
class _Task:
    def __init__(self, name):
        self.name = name
        self.prompt = "Write a Python function %s(x) that solves the %s task." % (name, name)


def _job_ns(plan):
    """Run the schedule block as the job would, with stand-ins for the names it reads (E1b's TASKS, CODE_TASKS)."""
    code_tasks = [_Task(t) for t in J.TASKS]

    def _stop(why):
        raise SystemExit("STOP: " + why)

    ns = {"ARM": "judgegate", "TASK": plan["task"], "CODE_TASKS": code_tasks, "_stop": _stop,
          "TASKS": [t for t in code_tasks if t.name == plan["task"]], "STEPS": 400}
    block = J.fr6_block("schedule")
    for k, v in J.fr6_subs(plan).items():
        block = block.replace(k, v)
    exec(compile(block, "schedule-block", "exec"), ns)
    src = "def _rf(c, pr):\n    task = BY_PROMPT[pr[0]]\n" + J.fr6_block("step-check") + "    return task\n"
    exec(compile(src, "step-check-block", "exec"), ns)
    return ns


@pytest.mark.parametrize("stage", ["smoke", "controls", "stask"])
def test_schedule_assertion(stage):
    plan = J.stage_plan(stage)[0]
    ns = _job_ns(plan)
    sched = J.schedule_of(plan)
    assert ns["STEPS"] == plan["steps"] and len(ns["FR6_SCHEDULE"]) == plan["steps"] + 16
    assert [t.name for t in ns["FR6_SCHEDULE"][:plan["steps"]]] == sched
    for c in range(plan["steps"]):
        task = ns["_rf"](c, [ns["FR6_SCHEDULE"][c].prompt] * 8)
        assert task.name == sched[c]
    tr = ns["FR6_TRACE"]
    assert [e["gate_fn"] for e in tr] == sched and all(e["prompt_ok"] for e in tr)
    wrong = ns["FR6_SCHEDULE"][0] if plan["kind"] == "shift" else None
    if wrong is not None:      # after the switch, the source task's prompt is refused
        with pytest.raises(RuntimeError, match="not the schedule's"):
            ns["_rf"](plan["steps"], [wrong.prompt] * 8)
        assert ns["FR6_TRACE"][-1]["prompt_ok"] is False


def test_schedule_block_stops_on_a_bad_plan():
    plan = dict(J.stage_plan("stask")[0], switch=400)
    with pytest.raises(SystemExit, match="bad shift plan"):
        _job_ns(plan)
    plan = dict(J.stage_plan("controls")[0], target="is_prime")
    with pytest.raises(SystemExit, match="bad plan"):
        _job_ns(plan)


def test_scale_hook_changes_nothing():
    ns = {"FR6_REWARD_SCALE": 1.0, "reward": [0.0, 0.5, 1.0]}
    exec(compile(J.fr6_block("scale").replace("    ", "", 1).strip() + "\n", "scale", "exec"), ns)
    assert ns["reward"] == [0.0, 0.5, 1.0]
