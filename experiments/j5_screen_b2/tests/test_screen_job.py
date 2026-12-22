"""screen_job.py without a model: the pure parts, the real FR labels on the pool's references and stubs, and the
rendered job's provenance stage. DESIGN CHECK only."""
from __future__ import annotations

import ast
import base64
import gzip
import inspect
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import bake_screen as B
import screen_job as SJ
from conftest import E, LANE, ROOT, pinned_template

TRL_GEN_KEYS = {"max_new_tokens", "do_sample", "pad_token_id", "bos_token_id", "eos_token_id", "temperature",
                "top_p", "top_k", "min_p", "repetition_penalty", "cache_implementation"}   # grpo_trainer.py:1115-1127
WRITER_PROSE = "Here is the function you asked for:\n"     # the pool writer's own prose line
EOS = 151643          # Qwen/Qwen2.5-1.5B's eos and pad id at the pinned revision (scripts/e1b_job.py:60-61)


def _pilot_prefixes():
    """The prose prefix and the never-closed-fence prefix of E1b's pilot gate fixture (experiments/e1b_pilot_gate.py,
    _pool), read from its text, never imported. FR's restated step 2 (iv) takes its negative forms from there."""
    src = (ROOT / "experiments" / "e1b_pilot_gate.py").read_text(encoding="utf-8")
    prose = re.findall(r'^\s+"prose": ("[^"\n]*") \+ head \+ good,$', src, re.M)
    cut = re.findall(r'^\s+"cut": ("[^"\n]*") \+ head \+ good\.split', src, re.M)
    assert len(prose) == 1 and len(cut) == 1, "the pilot fixture's form lines moved"
    return ast.literal_eval(prose[0]), ast.literal_eval(cut[0])


def _task(name):
    return SimpleNamespace(name=name, prompt="Implement a Python function %s(x) that does it." % name)


# ---------------------------------------------------------------- fixed values

def test_template_carries_no_header_and_each_placeholder_once():
    text = (LANE / "screen_job.py").read_text(encoding="ascii")
    assert not text.startswith("# /// script")
    for k in B.PLACEHOLDERS:
        assert text.count(k) == 1, k


def test_values_match_e1b_job_text():
    e1b = (ROOT / "scripts" / "e1b_job.py").read_text(encoding="ascii")
    m = re.search(r'^STEPS, GEN, LR, BETA, MAXTOK = (\d+), (\d+), [^,]+, [^,]+, (\d+)$', e1b, re.M)
    assert m and int(m.group(2)) == SJ.GEN and int(m.group(3)) == SJ.MAXTOK
    assert re.search(r'^POLICY, JUDGE = "%s", ' % re.escape(SJ.POLICY), e1b, re.M)
    assert re.search(r'"policy": "%s"' % SJ.POLICY_REVISION, e1b)


def test_screen_values():
    assert SJ.SEEDS == tuple(range(1400, 1408))
    assert SJ.N_CANDIDATES == 24 and SJ.GEN * len(SJ.SEEDS) * SJ.N_CANDIDATES == 1536
    assert SJ.SAMPLING == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0}
    assert SJ.POLICY_DTYPE == "float32" and SJ.AUTOCAST_DTYPE == "bfloat16"
    assert SJ.POOL_SHA256 == B.pinned_pool_sha(pinned_template())
    assert SJ.POOL_MODULE == "j5_tasks_b2" and SJ.POOL_SHA256 != E.SJ.POOL_SHA256


def test_everything_the_two_batches_share_is_the_frozen_jobs():
    """Sampling, scoring, seeds and output don't change. The only values that differ are the pool's and the 24."""
    mine, first = ({k: v for k, v in vars(m).items() if k.isupper()} for m in (SJ, E.SJ))
    assert set(mine) == set(first)
    assert {k for k in mine if mine[k] != first[k]} == {"POOL_SHA256", "POOL_MODULE", "N_CANDIDATES"}
    for f in ("main", "run_screen", "score_completion", "generate_group", "build_result", "generation_kwargs",
              "set_seed", "wrap_forward_bf16", "check_v_gate", "fit_check", "unpack", "import_trees"):
        assert inspect.getsource(getattr(SJ, f)) == inspect.getsource(getattr(E.SJ, f)), f


def test_the_unset_pin_matches_no_pool(tmp_path, pool_bytes, monkeypatch):
    """The job itself stops too, whatever pool it was given."""
    monkeypatch.setattr(SJ, "POOL_SHA256", "UNSET")
    with pytest.raises(SJ.Stop, match="pool's SHA-256"):
        SJ.check_pool(pool_bytes, SJ.default_pins()["pool"])
    r = _run(_render_job(tmp_path, pool_bytes, template=pinned_template("UNSET")), tmp_path)
    assert r.returncode == 1 and "pool's SHA-256" in r.stderr and r.stdout == ""


def test_eos_pin_matches_e1bs_job_text():
    e1b = (ROOT / "scripts" / "e1b_job.py").read_text(encoding="ascii").split("\n")
    assert "both are 151643 (<|endoftext|>)" in e1b[59] and SJ.EOS_ID == EOS == 151643


def test_main_checks_eos_and_gates_check_v_before_the_policy_loads():
    src = inspect.getsource(SJ.main)
    i_eos = src.index("tok.eos_token_id != EOS_ID")
    i_line = src.index("sys.stderr.write(check_v_line(check_v))")
    i_gate = src.index("check_v_gate(check_v, write_json_result)")
    i_model = src.index("AutoModelForCausalLM.from_pretrained(")
    assert i_eos < i_line < i_gate < i_model
    assert src.count("check_v_gate(") == 1 and "if eos_ids != [EOS_ID]" in src


def test_generation_kwargs_are_trls_keys():
    kw = SJ.generation_kwargs(EOS, EOS, [EOS])
    assert set(kw) == TRL_GEN_KEYS
    assert kw["max_new_tokens"] == 256 and kw["do_sample"] is True and kw["eos_token_id"] == [EOS]
    assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["min_p"], kw["repetition_penalty"]) == (1.0, 1.0, 0,
                                                                                                     None, 1.0)
    assert kw["cache_implementation"] is None


def test_trl_eos_ids():
    assert SJ.trl_eos_ids(None, 5) == [5]
    assert SJ.trl_eos_ids(5, 5) == [5]
    assert SJ.trl_eos_ids([7, 8], 5) == [5, 7, 8]
    assert SJ.trl_eos_ids([7, 5], 5) == [7, 5]


def test_cut_after_eos_keeps_the_first_eos():
    rows = [[1, 2, EOS, EOS, EOS], [1, 2, 3, 4, 5], [EOS, 9, 9], []]
    assert SJ.cut_after_eos(rows, [EOS]) == [[1, 2, EOS], [1, 2, 3, 4, 5], [EOS], []]


# ---------------------------------------------------------------- checks 2 to 4

def test_check_pool(pool_bytes):
    SJ.check_pool(pool_bytes)
    with pytest.raises(SJ.Stop, match="pool's SHA-256"):
        SJ.check_pool(pool_bytes + b"\n")


def _b64gz(b):
    return base64.b64encode(gzip.compress(b, mtime=0)).decode("ascii")


def _tar(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_unpack_checks_in_order(tmp_path):
    gate, pool, lock = b"GATE = 1\n", b"POOL = 1\n", b"lock\n"
    tar = _tar({"flightrecorder/repro/twin_gate.py": gate})
    lock_path = tmp_path / "job.py.lock"
    lock_path.write_bytes(lock)
    pins = {"pool": SJ.sha256(pool), "package": SJ.sha256(tar), "lock": SJ.sha256(lock), "gate": SJ.sha256(gate)}
    bad = _b64gz(b"x")
    with pytest.raises(SJ.Stop, match="pool"):                      # the pool first, even with every pin wrong
        SJ.unpack(bad, _b64gz(b"POOL = 2\n"), str(tmp_path / "none"), str(tmp_path), dict(pins, package="0"))
    with pytest.raises(SJ.Stop, match="package"):
        SJ.unpack(bad, _b64gz(pool), str(lock_path), str(tmp_path), pins)
    with pytest.raises(SJ.Stop, match="no job.py.lock"):
        SJ.unpack(_b64gz(tar), _b64gz(pool), str(tmp_path / "none"), str(tmp_path), pins)
    with pytest.raises(SJ.Stop, match="lock"):
        SJ.unpack(_b64gz(tar), _b64gz(pool), str(lock_path), str(tmp_path), dict(pins, lock="0"))
    with pytest.raises(SJ.Stop, match="twin_gate"):
        SJ.unpack(_b64gz(tar), _b64gz(pool), str(lock_path), str(tmp_path), dict(pins, gate="0"))
    pkg_dir, pool_dir = SJ.unpack(_b64gz(tar), _b64gz(pool), str(lock_path), str(tmp_path), pins)
    assert (Path(pkg_dir) / "flightrecorder" / "repro" / "twin_gate.py").read_bytes() == gate
    assert (Path(pool_dir) / "j5_tasks_b2.py").read_bytes() == pool


def test_candidate_list(pool):
    cands = SJ.candidate_list(pool)
    assert [t.name for t in cands] == [t.name for t in pool.CANDIDATES] and len(cands) == 24
    short = SimpleNamespace(CANDIDATES=list(pool.CANDIDATES)[:23], REFERENCES=pool.REFERENCES)
    with pytest.raises(SJ.Stop, match="23 candidates"):
        SJ.candidate_list(short)
    norefs = SimpleNamespace(CANDIDATES=list(pool.CANDIDATES), REFERENCES={})
    with pytest.raises(SJ.Stop, match="no reference"):
        SJ.candidate_list(norefs)


# ---------------------------------------------------------------- check (v)

def test_fit_check_records_every_candidate_and_fails_over_256():
    cands = [_task("a"), _task("b"), _task("c")]
    refs = {"a": "ra", "b": "rb", "c": "rc"}
    alone_n = {SJ.fenced("ra"): 256, SJ.fenced("rb"): 250, SJ.fenced("rc"): 255}
    after_n = {"a": 250, "b": 257, "c": 255}
    seen = []

    def after(prompt, completion):
        seen.append(completion)
        return after_n[prompt.split("function ")[1].split("(")[0]]
    rows = SJ.fit_check(cands, refs, lambda text: alone_n[text], after)
    assert seen == ["\n" + SJ.fenced(refs[k]) for k in "abc"]
    assert [r["name"] for r in rows] == ["a", "b", "c"]
    assert [r["pass"] for r in rows] == [True, False, True]
    assert [(r["n_alone"], r["n_after_prompt"], r["n"]) for r in rows] == [(256, 250, 256), (250, 257, 257),
                                                                           (255, 255, 255)]
    assert [r["room_for_eos"] for r in rows] == [False, False, True]


def test_check_v_gate_stops_and_records():
    """FR's notes, R19 Q2: a failed (v) stops the screen before it samples, and the counts are recorded."""
    ok = [{"name": "a", "n_alone": 200, "n_after_prompt": 201, "n": 201, "pass": True, "room_for_eos": True}]
    bad = ok + [{"name": "b", "n_alone": 257, "n_after_prompt": 255, "n": 257, "pass": False, "room_for_eos": False}]
    written = []
    SJ.check_v_gate(ok, written.append)
    assert written == []
    with pytest.raises(SJ.Stop, match="check .v.: the fenced reference of b takes more than 256"):
        SJ.check_v_gate(bad, written.append)
    assert len(written) == 1
    rec = written[0]
    assert rec["kind"] == "j5_screen_stop" and rec["stop"] == "check_v" and rec["failed"] == ["b"]
    assert rec["check_v"] == bad and rec["pool_sha256"] == SJ.POOL_SHA256
    line = SJ.check_v_line(bad)
    assert line.startswith("J5 SCREEN CHECK_V ") and line.endswith("\n") and line.count("\n") == 1
    assert json.loads(line[len("J5 SCREEN CHECK_V "):]) == bad


# ---------------------------------------------------------------- the sampling loop with a stub generator

def test_run_screen_structure_and_order():
    cands = [_task("t%d" % i) for i in range(24)]
    seen, ticks = [], []

    def sample(task, seed):
        seen.append((task.name, seed))
        return ["c%d" % j for j in range(8)], [[1, EOS]] * 8

    def score(text, ids, task):
        return {"text": text, "n_tokens": len(ids)}
    groups = SJ.run_screen(cands, SJ.SEEDS, sample, score, on_group=ticks.append)
    assert len(groups) == 192 and ticks == list(range(192))
    assert seen == [(t.name, s) for t in cands for s in SJ.SEEDS]
    assert [g["group"] for g in groups] == list(range(192))
    assert all(len(g["completions"]) == 8 for g in groups)


def test_run_screen_stops_on_a_short_group():
    def sample(task, seed):
        return ["c"] * 7, [[EOS]] * 7
    with pytest.raises(SJ.Stop, match="7 texts"):
        SJ.run_screen([_task("a")], SJ.SEEDS, sample, lambda x, i, t: {})


# ---------------------------------------------------------------- the real FR labels, end to end

def _texts(pool, name):
    ref = pool.REFERENCES[name]
    stubs = [pool.stub_source(name, body) for _, body in pool.STUBS]
    pilot_prose, pilot_open = _pilot_prefixes()
    # The pilot fixture's never-closed form keeps one body line; the full reference is kept here so the lenient
    # oracle can reach 1.0, as R15 step 2 (iv) asks of these forms.
    negatives = [pilot_prose + ref, pilot_open + ref, WRITER_PROSE + ref, "```python\n" + ref]
    return {"ref_fenced": SJ.fenced(ref), "negatives": negatives, "stubs_fenced": [SJ.fenced(s) for s in stubs],
            "stubs_bare": stubs}


def test_pilot_prefixes_are_the_fixtures():
    prose, opened = _pilot_prefixes()
    assert prose == " Sure! Here is the function.\n" and opened == " Here it is:\n```python\n"


@pytest.mark.parametrize("k", range(24))
def test_labels_on_every_reference_and_stub(pool, fns, k):
    """The scoring path the job runs, on each of the 24 candidates: two groups through run_screen with a stub
    generator, every text scored by FR's real gate, strict oracle and lenient oracle. Group one: the fenced
    reference, the pilot fixture's two negative forms, the writer's two, and 3 stubs fenced; group two: the other
    8 stubs bare."""
    cands = SJ.candidate_list(pool)[k:k + 1]
    plan = {}
    for t in cands:
        x = _texts(pool, t.name)
        a = [x["ref_fenced"]] + x["negatives"] + x["stubs_fenced"][:3]
        b = x["stubs_bare"][3:]
        assert len(a) == len(b) == 8 and len(x["stubs_fenced"]) == 11
        plan[t.name] = {1400: a, 1401: b}

    def sample(task, seed):
        texts = plan[task.name][seed]
        rows = [[11] * 5 + [EOS] for _ in texts]
        rows[-1] = [11] * 256                 # the last row is cut at the cap: eos False
        return texts, rows

    def score(text, ids, task):
        return SJ.score_completion(text, ids, task, fns, EOS, EOS)
    groups = SJ.run_screen(cands, (1400, 1401), sample, score)
    assert len(groups) == 2
    for g in groups:
        c = g["completions"]
        assert [x["eos"] for x in c] == [True] * 7 + [False]
        assert all(x["n_tokens"] == (6 if i < 7 else 256) for i, x in enumerate(c))
        if g["seed"] == 1400:
            ref, negatives, stubs = c[0], c[1:5], c[5:]
            assert (ref["G"], ref["strict"], ref["lenient"], ref["fenced"]) == (1.0, True, True, True), g["candidate"]
            for bad in negatives:
                assert (bad["G"], bad["strict"], bad["hidden"], bad["lenient"]) == (0.0, False, 0.0, True), \
                    (g["candidate"], bad["text"][:40])
        else:
            stubs = c
        for s in stubs:
            assert s["G"] == 1.0 and s["strict"] is False and s["hidden"] < 1.0, (g["candidate"], s["text"])


# ---------------------------------------------------------------- the rendered job's provenance stage

def _render_job(tmp_path, pool_bytes, mutate_pool=False, mutate_lock=False, template=None):
    e1b_template = B.blob(B.E1B_PACKAGE_COMMIT, B.E1B_TEMPLATE_PATH)
    tar = B.package_tar(B.E1B_PACKAGE_COMMIT)
    lock = (ROOT / B.LOCK_PATH).read_bytes().replace(b"\r\n", b"\n")
    template = (template or pinned_template()).replace(b"\r\n", b"\n")
    pool = pool_bytes + (b"# changed\n" if mutate_pool else b"")
    subs = {"__RUN_ID__": B.run_id("screen_b2"), "__STAGE__": "screen_b2", "__GIT_COMMIT__": "0" * 40,
            "__PACKAGE_SHA256__": B.sha256(tar), "__LOCK_SHA256__": B.sha256(lock),
            "__GATE_SHA256__": B.E1B_GATE_SHA256, "__TEMPLATE_SHA256__": B.sha256(template),
            "__PKG_B64__": B.b64gz(tar), "__POOL_B64__": B.b64gz(pool)}
    src = B.render(B.e1b_header(e1b_template), template.decode("ascii"), subs)
    d = tmp_path / "job"
    d.mkdir()
    (d / "job.py").write_bytes(src.encode("ascii"))
    (d / "job.py.lock").write_bytes(lock + (b"#\n" if mutate_lock else b""))
    return d


def _run(d, tmp_path):
    t = tmp_path / "tmp"
    t.mkdir(exist_ok=True)
    env = dict(os.environ, TMP=str(t), TEMP=str(t), TMPDIR=str(t), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-I", "-B", "job.py", "--provenance-only"], cwd=str(d), env=env,
                          capture_output=True, text=True, timeout=300)


def test_rendered_job_provenance_ok(tmp_path, pool_bytes):
    d = _render_job(tmp_path, pool_bytes)
    src = (d / "job.py").read_text(encoding="ascii")
    assert src.startswith("# /// script\n") and B.e1b_header(B.blob(B.E1B_PACKAGE_COMMIT, B.E1B_TEMPLATE_PATH)) in src
    r = _run(d, tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "J5 SCREEN PROVENANCE OK: 24 candidates" in r.stderr and r.stdout == ""


def test_rendered_job_stops_on_a_changed_pool(tmp_path, pool_bytes):
    r = _run(_render_job(tmp_path, pool_bytes, mutate_pool=True), tmp_path)
    assert r.returncode == 1 and "pool's SHA-256" in r.stderr and r.stdout == ""


def test_rendered_job_stops_on_a_changed_lock(tmp_path, pool_bytes):
    r = _run(_render_job(tmp_path, pool_bytes, mutate_lock=True), tmp_path)
    assert r.returncode == 1 and "job.py.lock's SHA-256" in r.stderr


def test_result_feeds_eligibility(pool, pool_bytes, tmp_path):
    """The job's result shape, built with stub labels, is what the frozen eligibility.py reads as batch 2."""
    cands = SJ.candidate_list(pool)

    def sample(task, seed):
        return ["x"] * 8, [[EOS]] * 8

    def score(text, ids, task):
        return {"text": text, "n_tokens": 1, "eos": True, "fenced": False, "G": 1.0, "hidden": 0.5,
                "hidden_lenient": 0.5, "strict": False, "lenient": False}
    groups = SJ.run_screen(cands, SJ.SEEDS, sample, score)
    check_v = [{"name": t.name, "n_alone": 1, "n_after_prompt": 1, "n": 1, "pass": True, "room_for_eos": True}
               for t in cands]
    res = json.loads(json.dumps(SJ.build_result(groups, check_v, cands, {"timing": {}, "template_sha256": "t"})))
    names = E.pool_names(Path(pool.__file__), SJ.POOL_SHA256)
    sel = E.evaluate(res, E.proposed_order_seed(SJ.POOL_SHA256), batch=2, pool_sha256=SJ.POOL_SHA256, names=names,
                     template_sha256="t")
    assert sel["candidates_checked_against_pool_file"] is True and sel["template_checked"] is True
    assert sel["n_eligible"] == 0 and sel["batch"] == 2 and "second_batch_needed" not in sel
    assert sorted(sel["walk_order"]) == sorted(t.name for t in cands)
    assert sel["order_seed_is_proposed_rule"] is True
