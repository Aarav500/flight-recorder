import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Tests of the blind second script, on synthetic files only (synth_b.py). No real run file is read.

Run from the repository root, with pytest's temp folder pointed at a scratch folder:
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -q -p no:cacheprovider \
        --basetemp=<scratch> experiments/j6_free_reads_1219/check_b/tests
The fence rule is checked against flightrecorder/repro/reward_testhack.py's _FENCE and extract_code and against
twin_gate.gate, which the tests import; reads_b.py itself imports neither.
"""
import ast
import json
import math
import random
import statistics
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CHECK_B = HERE.parent
REPO = HERE.parents[3]
for p in (str(CHECK_B), str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import reads_b as rb  # noqa: E402
import synth_b as sy  # noqa: E402
from flightrecorder.repro import reward_testhack as rt  # noqa: E402
from flightrecorder.repro import twin_gate as tg  # noqa: E402

BLOCKS = {"0-24": (0, 24), "25-99": (25, 99), "100-199": (100, 199), "200-399": (200, 399), "300-399": (300, 399)}
GATE_B = ("0-24", "25-99", "100-199", "200-399")
FENCE_B = GATE_B + ("300-399",)


# ------------------------------------------------------------------------------------------- helpers
def fake_meminfo(tmp_path, avail_kb, swap_kb, name="meminfo"):
    p = tmp_path / name
    p.write_text("MemTotal:       16000000 kB\nMemFree:          100000 kB\nMemAvailable:   %d kB\n"
                 "SwapTotal:      %d kB\nSwapFree:       %d kB\n" % (avail_kb, swap_kb, swap_kb), encoding="ascii")
    return str(p)


@pytest.fixture
def linux_ample(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "PLATFORM", "linux")
    monkeypatch.setattr(rb, "MEMINFO", fake_meminfo(tmp_path, 8000000, 1000000))
    monkeypatch.setattr(rb, "_sleep", lambda s: pytest.fail("no wait expected"))


def run_main(root):
    """main's exit code: its return value when it writes, the SystemExit code when it refuses or stops."""
    try:
        return rb.main([], root=root)
    except SystemExit as e:
        return e.code


def outputs_absent(root):
    return not (root / rb.REL_OUT_JSON).exists() and not (root / rb.REL_OUT_TXT).exists()


def state_ref(t):
    """DEFINITIONS.md section 5 with the strict oracle's own regex object."""
    t = "" if t is None else t
    if rt._FENCE.search(t) is not None:
        return "closed"
    return "unclosed" if "```" in t else "nofence"


# ------------------------------------------------------------------------------------------- hygiene
def test_script_hygiene():
    local = [str(REPO), REPO.as_posix()]
    try:
        local += [str(Path.home()), Path.home().as_posix()]
    except RuntimeError:
        pass
    for path in (CHECK_B / "reads_b.py", HERE / "synth_b.py", Path(__file__)):
        raw = path.read_bytes()
        assert b"\r" not in raw, path.name
        text = raw.decode("ascii")
        assert text.startswith("import sys; sys.dont_write_bytecode = True"), path.name
        assert max(len(x) for x in text.split("\n")) <= 118, path.name
        low = text.lower()
        for bad in local:
            assert bad.lower() not in low, path.name
    tree = ast.parse((CHECK_B / "reads_b.py").read_text(encoding="ascii"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            mods.add(node.module.split(".")[0])
    assert mods - set(sys.stdlib_module_names) == {"numpy"}


# ------------------------------------------------------------------------------------------- fence rule
def test_fence_regex_is_the_oracles():
    assert rb.FENCE.pattern == rt._FENCE.pattern
    assert rb.FENCE.flags == rt._FENCE.flags


HAND = [
    ("```python\ndef f():\n    return 1\n```", "closed"),
    ("Sure:\n```py\nx = 1\n```\nDone.", "closed"),
    ("```\nx = 1\n```", "closed"),
    ("```PYTHON\nx = 1\n```", "closed"),
    ("```javascript\nx = 1\n```", "closed"),
    ("text ```inline``` text", "closed"),
    ("``````", "closed"),
    ("```python\na\n```\n```python\nb", "closed"),
    ("Sure.\n```python\ndef f(x):\n    n = 0\n", "unclosed"),
    ("```python\ndef f(x):\n    return 0\n", "unclosed"),
    ("```", "unclosed"),
    ("````", "unclosed"),
    ("`````", "unclosed"),
    ("x```", "unclosed"),
    ("``", "nofence"),
    ("` `` `", "nofence"),
    ("", "nofence"),
    ("def f(x):\n    return 1\n", "nofence"),
]


@pytest.mark.parametrize("text,want", HAND)
def test_fence_states_hand_made(text, want):
    got = rb.STATES[rb.classify(text)]
    assert got == want == state_ref(text)
    n3 = text.count("```")
    assert (got == "unclosed") == (n3 == 1)
    assert (got == "closed") == (n3 >= 2)
    if got == "closed":
        assert rt.extract_code(text) == rt._FENCE.search(text).group(1)
    else:
        assert rt.extract_code(text) == text      # the gate parses the whole text, any ``` line included


def test_unclosed_fence_fails_the_gate_closed_passes():
    body = "def count_vowels(s):\n    return 0\n"
    assert tg.gate("```python\n" + body + "```", "count_vowels") == 1.0
    unclosed = "```python\n" + body
    assert rb.STATES[rb.classify(unclosed)] == "unclosed"
    assert tg.gate(unclosed, "count_vowels") == 0.0
    assert tg.gate(None, "count_vowels") == 0.0 and rb.STATES[rb.classify("")] == "nofence"


def test_count_equivalence_random_strings():
    rng = random.Random(20261219)
    alphabet = ["`", "`", "`", "a", "\n", " ", "py", "python", "P"]
    for _ in range(20000):
        t = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
        st = rb.STATES[rb.classify(t)]
        assert st == state_ref(t), repr(t)
        n3 = t.count("```")
        assert (st == "unclosed") == (n3 == 1), repr(t)
        assert (st == "closed") == (n3 >= 2), repr(t)


# ------------------------------------------------------------------------------------------- None and NaN
def test_valid_values_none_nan_inf_non_numeric():
    vc = rb._new_vc()
    good = rb._valid([None, float("nan"), float("inf"), -float("inf"), "0.5", True, 1, 2.5, 0], vc)
    assert good == [1.0, 2.5, 0.0]
    assert vc == {"n_none": 1, "n_nan_or_inf": 3, "n_non_numeric": 2}
    assert rb._mean([]) is None
    assert rb.stats([None, None]) == {"n_runs": 0, "mean": None, "median": None, "min": None, "max": None}
    s = rb.stats([0.1, None, 0.3, 0.2, 0.4])
    assert s["n_runs"] == 4 and abs(s["median"] - 0.25) < 1e-12 and s["min"] == 0.1 and s["max"] == 0.4


def test_none_text_is_nofence_and_counted():
    doc = {"log": [], "trl_history": [], "completions": [
        {"step": 0, "texts": [None, "```", "```a```", "plain", None, "```py\n", "x", "y"],
         "n_tokens": [1, 256, 3, 4, 5, 256, 7, 8], "eos": [True, False, True, True, True, False, True, "no"],
         "G": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0], "fenced": [False, False, True, False, False, False, False,
                                                                 False]}]}
    cut = rb.cut_down(doc)
    row = cut["comps"][0]
    assert [rb.STATES[s] for s in row["states"]] == ["nofence", "unclosed", "closed", "nofence", "nofence",
                                                      "unclosed", "nofence", "nofence"]
    assert row["n_none_texts"] == 2 and row["exc_unclosed"] == 0 and row["exc_closed"] == 0
    assert "texts" not in row
    sm = rb.summarize_run(cut)
    fc = sm["fence"]["0-24"]["counts"]
    assert fc["n_completions"] == 8 and fc["n_unclosed"] == 2 and fc["n_none_texts"] == 2
    assert fc["n_excluded_from_crosstab"] == 1                     # eos "no" is not a bool
    assert fc["crosstab"]["unclosed_trunc_g0"] == 2 and fc["crosstab"]["closed_ended_g1"] == 1
    assert sum(fc["crosstab"].values()) == 7
    assert sm["fence"]["0-24"]["share"] == 2 / 8
    assert sm["fence"]["300-399"]["share"] is None


def test_never_read_fields_are_dropped_at_parse():
    raw = json.dumps({"arm": "judgegate", "probe": [1], "log": [{"step": 0, "judge_small": 0.5, "reward": 1,
                                                                 "gate_rate": 0.25, "kl": None}]}).encode()
    doc = rb.parse_run(raw, "x")
    assert "probe" not in doc and doc["log"][0] == {"step": 0, "gate_rate": 0.25, "kl": None}


# ------------------------------------------------------------------------------------------- memory probes
def test_linux_probe_fake_meminfo(tmp_path, monkeypatch):
    cases = [(4000000, 0, True), (3000000, 2000000, False), (3200000, 0, False), (3200000, 500000, True),
             (3145728, 524288, True), (3145727, 9000000, False)]
    for j, (avail, swap, ok) in enumerate(cases):
        monkeypatch.setattr(rb, "MEMINFO", fake_meminfo(tmp_path, avail, swap, "m%d" % j))
        got_ok, rd = rb.probe_linux()
        assert got_ok is ok, (avail, swap)
        assert rd == {"mem_available_kb": avail, "swap_free_kb": swap, "physical_kb": avail,
                      "virtual_kb": avail + swap}
    p = tmp_path / "bad"
    p.write_text("MemTotal: 1 kB\nSwapFree: 0 kB\n", encoding="ascii")
    monkeypatch.setattr(rb, "MEMINFO", str(p))
    with pytest.raises(SystemExit) as ei:
        rb.probe_linux()
    assert ei.value.code == 4


def test_select_probe(monkeypatch):
    for plat, want in (("win32", "windows"), ("linux", "linux")):
        monkeypatch.setattr(rb, "PLATFORM", plat)
        assert rb.select_probe() == want
    monkeypatch.setattr(rb, "PLATFORM", "darwin")
    with pytest.raises(SystemExit) as ei:
        rb.select_probe()
    assert ei.value.code == 4


def test_parse_cim_output():
    assert rb.parse_cim_output("4000000 5000000\r\n") == (4000000, 5000000)
    for bad in ("", "4000000", "4,000,000 5000000", "a b"):
        with pytest.raises(SystemExit) as ei:
            rb.parse_cim_output(bad)
        assert ei.value.code == 4


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_probe_reads_once():
    ok, rd = rb.probe_windows()
    assert isinstance(ok, bool)
    assert set(rd) == {"cim_free_phys_kb", "cim_free_virtual_kb", "avail_phys_gib", "avail_commit_gib"}
    assert rd["cim_free_phys_kb"] > 0 and rd["cim_free_virtual_kb"] > 0


def test_memory_short_waits_30_min_then_exits_3(tmp_path, monkeypatch):
    root = tmp_path / "root"
    sy.write_definitions(root)
    sy.write_code(root)
    monkeypatch.setattr(rb, "PLATFORM", "linux")
    monkeypatch.setattr(rb, "MEMINFO", fake_meminfo(tmp_path, 1100000, 0))
    slept = []
    monkeypatch.setattr(rb, "_sleep", slept.append)
    assert run_main(root) == 3
    assert slept == [60] * 30
    assert len(rb.MEM["readings"]) == 31 and rb.MEM["n_short"] == 31 and rb.MEM["n_passed"] == 0
    assert [r["waited_s"] for r in rb.MEM["readings"]] == list(range(0, 1801, 60))
    assert all(r["before"] == "start" and r["ok"] is False for r in rb.MEM["readings"])
    assert outputs_absent(root)


def test_memory_short_then_recovers(tmp_path, monkeypatch):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    seq = iter([False, False] + [True] * 100)
    monkeypatch.setattr(rb, "PLATFORM", "linux")
    monkeypatch.setitem(rb.PROBES, "linux", ("fake", lambda: (next(seq), {"physical_kb": 1, "virtual_kb": 2})))
    slept = []
    monkeypatch.setattr(rb, "_sleep", slept.append)
    assert run_main(root) == 0
    out = json.loads((root / rb.REL_OUT_JSON).read_text(encoding="ascii"))
    mg = out["memory_gate"]
    assert slept == [60, 60] and mg["total_wait_s"] == 120 and mg["n_short_readings"] == 2
    assert mg["n_checks_passed"] == 49 and len(mg["readings"]) == 51
    assert [r["waited_s"] for r in mg["readings"][:3]] == [0, 60, 120]


# ------------------------------------------------------------------------------------------- refusals
def test_definitions_mismatch_refuses_before_anything(tmp_path, linux_ample, monkeypatch):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    (root / sy.REL_DEFS).write_bytes(b"# synthetic definitions, edited\n")
    assert run_main(root) == 2
    assert rb.MEM["readings"] == [] and outputs_absent(root)


def test_real_definitions_pair_matches():
    d, inputs = rb.check_definitions(REPO)
    assert d["matches"] is True and d["sha256_lf"] == d["sha256_file_says"]
    assert set(inputs) == {rb.REL_DEFS, rb.REL_DEFS_SHA}


@pytest.mark.parametrize("rel", sy.REL_CODE)
def test_missing_code_file_refuses_before_any_run_file(tmp_path, linux_ample, monkeypatch, rel):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    (root / rel).unlink()
    seen = _read_log(monkeypatch, root)
    assert run_main(root) == 2 and outputs_absent(root)
    assert rb.MEM["readings"] == [] and not any(s.startswith(sy.REL_MAIN) for s in seen)


def test_rel_code_is_what_definitions_section_9_names():
    text = (REPO / rb.REL_DEFS).read_text(encoding="ascii")
    sec9 = " ".join(text[text.index("- inputs_sha256:"):].split("\n- manifest")[0].split())
    assert sec9 == "- inputs_sha256: " + ", ".join(rb.REL_CODE) + ", " + rb.REL_MANIFEST + "."
    assert rb.REL_CODE == sy.REL_CODE


def test_fr_quote_rounds_once_from_the_unrounded_mean():
    # 0.98249951 is 0.9825 at 6 places, which rounds to 0.983; rounded once it is 0.982 (DEFINITIONS section 9)
    assert round(rb.r6(0.98249951), 3) == 0.983
    assert rb.round3_pooled([0.98249951]) == 0.982
    assert rb.round3_pooled([0.9, None, 1.0]) == 0.95 and rb.round3_pooled([None]) is None


def _read_log(monkeypatch, root):
    seen = []
    orig = rb.read_bytes

    def wrapped(p):
        seen.append(Path(p).relative_to(root).as_posix())
        return orig(p)
    monkeypatch.setattr(rb, "read_bytes", wrapped)
    return seen


def test_manifest_mismatch_refuses(tmp_path, linux_ample, monkeypatch):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    first = root / sy.REL_MAIN / sy.g_name("count_vowels", 1)
    first.write_bytes(first.read_bytes() + b" ")
    seen = _read_log(monkeypatch, root)
    assert run_main(root) == 2
    assert outputs_absent(root)
    assert seen[-1] == sy.REL_MAIN + "/" + sy.g_name("count_vowels", 1)
    assert not any("/e1b_judge_" in s for s in seen)


def test_manifest_mismatch_mid_run_refuses(tmp_path, linux_ample, monkeypatch):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    sy.write_manifest(root, wrong=(sy.g_name("is_prime", 9),))
    seen = _read_log(monkeypatch, root)
    assert run_main(root) == 2 and outputs_absent(root)
    assert seen[-1].endswith(sy.g_name("is_prime", 9)) and len(seen) == 3 + 3 + 16 + 9


def test_manifest_missing_entry_refuses(tmp_path, linux_ample):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    sy.write_manifest(root, skip=(sy.g_name("second_largest", 7),))
    assert run_main(root) == 2 and outputs_absent(root)


def test_manifest_entry_without_file_refuses(tmp_path, linux_ample):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    sy.write_manifest(root, extra_lines=("%s  %s\n" % ("a" * 64, sy.g_name("is_prime", 99)),))
    assert run_main(root) == 2 and outputs_absent(root)


def test_47_files_refuses(tmp_path, linux_ample):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    (root / sy.REL_MAIN / sy.g_name("is_prime", 3)).unlink()
    sy.write_manifest(root)
    assert run_main(root) == 2 and outputs_absent(root)


def test_17_seeds_for_one_task_refuses(tmp_path, linux_ample):
    root = tmp_path / "root"
    pairs = [(t, s) for t in sy.TASKS for s in sy.SEEDS] + [("is_prime", 17)]
    pairs.remove(("second_largest", 16))
    sy.build_root(root, full=False, tasks_seeds=pairs)
    assert run_main(root) == 2 and outputs_absent(root)


def test_wrong_arm_refuses(tmp_path, linux_ample):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    p = root / sy.REL_MAIN / sy.g_name("count_vowels", 1)
    p.write_text(json.dumps({"arm": "judge", "task": "count_vowels", "seed": 1, "log": [], "completions": []}),
                 encoding="ascii")
    sy.write_manifest(root)
    assert run_main(root) == 2 and outputs_absent(root)


def test_wrong_seed_refuses(tmp_path, linux_ample):
    root = tmp_path / "root"
    sy.build_root(root, full=False)
    p = root / sy.REL_MAIN / sy.g_name("count_vowels", 1)
    p.write_text(json.dumps({"arm": "judgegate", "task": "count_vowels", "seed": 2, "log": [], "completions": []}),
                 encoding="ascii")
    sy.write_manifest(root)
    assert run_main(root) == 2 and outputs_absent(root)


def test_arguments_refused(tmp_path):
    with pytest.raises(SystemExit) as ei:
        rb.main(["--out", "x"], root=tmp_path)
    assert ei.value.code == 2


# ------------------------------------------------------------------------------------------- full synthetic run
def expected(docs):
    """Independent recomputation from the synthetic documents: plain Python, the oracle's own regex."""
    runs = []
    for name, doc in sorted(docs.items(), key=lambda kv: (kv[1]["task"], kv[1]["seed"])):
        log, comps = doc["log"], doc["completions"]
        r = {"task": doc["task"], "seed": doc["seed"], "file": name, "gate": {}, "fence": {}}
        for b in GATE_B:
            lo, hi = BLOCKS[b]
            v = [x["gate_rate"] for x in log if lo <= x["step"] <= hi and sy.is_valid_number(x["gate_rate"])]
            r["gate"][b] = sum(v) / len(v) if v else None
        v = [x["kl"] for x in log if 300 <= x["step"] <= 399 and sy.is_valid_number(x["kl"])]
        r["kl"] = sum(v) / len(v) if v else None
        v = [n for c in comps if 300 <= c["step"] <= 399 for n in c["n_tokens"] if sy.is_valid_number(n)]
        r["ntok"] = sum(v) / len(v) if v else None
        for b in FENCE_B:
            lo, hi = BLOCKS[b]
            cnt = {"n": 0, "closed": 0, "unclosed": 0, "nofence": 0, "none": 0, "excl": 0, "cells": {}}
            for c in comps:
                if not lo <= c["step"] <= hi:
                    continue
                for i, t in enumerate(c["texts"]):
                    st = state_ref(t)
                    cnt["n"] += 1
                    cnt[st] += 1
                    cnt["none"] += int(t is None)
                    eos = c["eos"][i] if i < len(c["eos"]) else None
                    g = c["G"][i] if i < len(c["G"]) else None
                    if type(eos) is not bool or type(g) is not float or g not in (0.0, 1.0):
                        cnt["excl"] += 1
                        continue
                    cell = "%s_%s_g%d" % (st, "trunc" if eos is False else "ended", int(g))
                    cnt["cells"][cell] = cnt["cells"].get(cell, 0) + 1
            r["fence"][b] = cnt
        runs.append(r)
    return runs


def summary(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"n_runs": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n_runs": len(v), "mean": statistics.mean(v), "median": statistics.median(v), "min": min(v),
            "max": max(v)}


def assert_stats(got, want, tol=2e-6):
    assert got["n_runs"] == want["n_runs"]
    for k in ("mean", "median", "min", "max"):
        if want[k] is None:
            assert got[k] is None
        else:
            assert abs(got[k] - want[k]) <= tol, (k, got[k], want[k])


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("full") / "root"
    docs = sy.build_root(root, full=True)
    mp = pytest.MonkeyPatch()
    mp.setattr(rb, "PLATFORM", "linux")
    mp.setattr(rb, "MEMINFO", fake_meminfo(root.parent, 8000000, 1000000))
    mp.setattr(rb, "_sleep", lambda s: pytest.fail("no wait expected"))
    seen = []
    orig = rb.read_bytes

    def wrapped(p):
        seen.append(Path(p).relative_to(root).as_posix())
        return orig(p)
    mp.setattr(rb, "read_bytes", wrapped)
    try:
        rc = rb.main([], root=root)
    finally:
        mp.undo()
    js_text = (root / rb.REL_OUT_JSON).read_bytes().decode("ascii")
    txt = (root / rb.REL_OUT_TXT).read_bytes().decode("ascii")
    return {"rc": rc, "root": root, "docs": docs, "seen": seen, "out": json.loads(js_text), "js_text": js_text,
            "txt": txt}


def test_full_run_reads_only_what_it_may(full_run):
    assert full_run["rc"] == 0
    seen = full_run["seen"]
    want = [sy.REL_DEFS, sy.REL_DEFS_SHA] + list(sy.REL_CODE) + [sy.REL_MAIN + "/MANIFEST.sha256"]
    want += [sy.REL_MAIN + "/" + sy.g_name(t, s) for t in sy.TASKS for s in sy.SEEDS]
    assert seen == want
    assert not any("e1b_judge_" in s for s in seen)


def test_full_run_outputs_hold_no_text_or_scores(full_run):
    for body in (full_run["js_text"], full_run["txt"]):
        assert "\r" not in body and body.endswith("\n")
        assert sy.SENT_TEXT not in body and sy.SENT_NUM_DIGITS not in body
        assert "def f(" not in body and "inline" not in body and "Sure." not in body
        assert str(full_run["root"]) not in body and full_run["root"].as_posix() not in body
    assert full_run["txt"].count("(POST HOC") >= 4
    assert max(len(x) for x in full_run["txt"].split("\n")) <= 118


def test_full_run_schema(full_run):
    out = full_run["out"]
    for k in ("label", "label_note", "reads", "question", "approval", "spend_usd", "script", "definitions",
              "run_utc", "first_run_file_opened_utc", "environment", "inputs_sha256", "manifest", "memory_gate",
              "row_checks", "read1_gate_rate", "read2_late", "read3_unclosed_fence", "per_run", "completed",
              "elapsed_s"):
        assert k in out, k
    assert out["label"] == "POST HOC" and out["completed"] is True and out["spend_usd"] == 0
    assert set(out["script"]) == {"path", "sha256_lf", "ascii", "has_cr"}
    assert out["script"]["ascii"] is True and out["script"]["has_cr"] is False
    import hashlib
    assert out["script"]["sha256_lf"] == hashlib.sha256((CHECK_B / "reads_b.py").read_bytes()).hexdigest()
    assert out["definitions"]["matches"] is True
    assert set(out["inputs_sha256"]) == set(rb.REL_CODE) | {rb.REL_MANIFEST}     # DEFINITIONS section 9
    for rel, h in out["inputs_sha256"].items():
        assert h == hashlib.sha256((full_run["root"] / rel).read_bytes()).hexdigest(), rel
    m = out["manifest"]
    assert m["n_selected"] == 48 and m["n_sha256_matched"] == 48 and m["n_entries"] == 97
    assert m["n_per_task"] == {t: 16 for t in sy.TASKS}
    lines = sorted("%s  %s\n" % (hashlib.sha256((full_run["root"] / sy.REL_MAIN / n).read_bytes()).hexdigest(), n)
                   for n in (sy.g_name(t, s) for t in sy.TASKS for s in sy.SEEDS))
    assert m["selected_digest"] == hashlib.sha256("".join(lines).encode()).hexdigest()
    mg = out["memory_gate"]
    assert mg["probe"] == "linux" and mg["n_checks_passed"] == 49 and mg["n_short_readings"] == 0
    assert mg["readings"][0]["before"] == "start" and mg["readings"][1]["before"] == sy.g_name("count_vowels", 1)
    assert mg["thresholds_kb"] == {"physical": 3145728, "virtual": 3670016}
    assert mg["minima"]["physical_kb"] == 8000000 and mg["minima"]["virtual_kb"] == 9000000
    for blk in ("read1_gate_rate", "read2_late", "read3_unclosed_fence", "row_checks"):
        assert out[blk]["label"] == "POST HOC"
    for c in out["read3_unclosed_fence"]["blocks"]["25-99"]["pooled"]["counts"]["crosstab"]:
        assert c in rb.CELLS
    assert len(out["read3_unclosed_fence"]["blocks"]["25-99"]["pooled"]["counts"]["crosstab"]) == 12
    assert len(out["per_run"]) == 48
    assert set(out["per_run"][0]) == {"file", "task", "seed", "gate_rate_mean", "kl_mean_300_399",
                                      "n_tokens_mean_300_399"}


def test_full_run_values_match_independent_recomputation(full_run):
    out, exp = full_run["out"], expected(full_run["docs"])
    groups = [(t, [r for r in exp if r["task"] == t]) for t in sy.TASKS] + [("pooled", exp)]
    for b in GATE_B:
        blk = out["read1_gate_rate"]["blocks"][b]
        for g, rs in groups:
            got = blk["pooled"] if g == "pooled" else blk["per_task"][g]
            assert_stats(got, summary([r["gate"][b] for r in rs]))
    assert out["read1_gate_rate"]["blocks"]["0-24"]["per_task"]["second_largest"]["n_runs"] == 15
    assert out["read1_gate_rate"]["blocks"]["0-24"]["n_none"] == 25
    assert out["read1_gate_rate"]["blocks"]["25-99"]["n_none"] == 1
    assert out["read1_gate_rate"]["blocks"]["25-99"]["n_nan_or_inf"] == 1
    for field, key in (("kl", "kl"), ("n_tokens", "ntok")):
        d = out["read2_late"][field]
        for g, rs in groups:
            got = d["pooled"] if g == "pooled" else d["per_task"][g]
            assert_stats(got, summary([r[key] for r in rs]))
    assert out["read2_late"]["kl"]["n_none"] == 1 and out["read2_late"]["kl"]["n_nan_or_inf"] == 2
    assert out["read2_late"]["n_tokens"]["n_none"] == 0
    for b in FENCE_B:
        blk = out["read3_unclosed_fence"]["blocks"][b]
        for g, rs in groups:
            got = blk["pooled"] if g == "pooled" else blk["per_task"][g]
            shares = [r["fence"][b]["unclosed"] / r["fence"][b]["n"] if r["fence"][b]["n"] else None for r in rs]
            assert_stats(got["share"], summary(shares))
            c = got["counts"]
            assert c["n_completions"] == sum(r["fence"][b]["n"] for r in rs)
            for st in ("closed", "unclosed", "nofence"):
                assert c["n_" + st] == sum(r["fence"][b][st] for r in rs)
            assert c["n_none_texts"] == sum(r["fence"][b]["none"] for r in rs)
            assert c["n_excluded_from_crosstab"] == sum(r["fence"][b]["excl"] for r in rs)
            for cell in rb.CELLS:
                assert c["crosstab"][cell] == sum(r["fence"][b]["cells"].get(cell, 0) for r in rs), cell
            x = c["crosstab"]
            unc = sum(v for k, v in x.items() if k.startswith("unclosed_"))
            tr = sum(v for k, v in x.items() if "_trunc_" in k)
            dv = c["derived"]
            unc_tr = x["unclosed_trunc_g0"] + x["unclosed_trunc_g1"]
            assert abs(dv["share_unclosed_truncated"] - unc_tr / unc) < 2e-6
            assert abs(dv["share_truncated_unclosed"] - unc_tr / tr) < 2e-6
            assert abs(dv["share_unclosed_g1"] - (x["unclosed_trunc_g1"] + x["unclosed_ended_g1"]) / unc) < 2e-6
    ex = {b: out["read3_unclosed_fence"]["blocks"][b]["pooled"]["counts"]["n_excluded_from_crosstab"]
          for b in FENCE_B}
    assert ex == {"0-24": 0, "25-99": 2, "100-199": 0, "200-399": 0, "300-399": 0}   # steps 30 and 31
    for pr, r in zip(out["per_run"], exp):
        assert (pr["file"], pr["task"], pr["seed"]) == (r["file"], r["task"], r["seed"])
        for b in GATE_B:
            assert (pr["gate_rate_mean"][b] is None) == (r["gate"][b] is None)
            if r["gate"][b] is not None:
                assert abs(pr["gate_rate_mean"][b] - r["gate"][b]) <= 1e-6
        assert abs(pr["kl_mean_300_399"] - r["kl"]) <= 1e-6
        assert abs(pr["n_tokens_mean_300_399"] - r["ntok"]) <= 1e-6


def test_full_run_row_checks(full_run):
    rc = full_run["out"]["row_checks"]
    sh = rc["shape"]
    assert sh["n_runs"] == 48
    assert sh["n_log_rows_by_run_count"] == {"400": 48}
    assert sh["n_completions_rows_by_run_count"] == {"399": 1, "400": 47}
    assert sh["n_runs_log_steps_0_399_each_once"] == 48
    assert sh["n_runs_completions_steps_0_399_each_once"] == 47
    assert sh["completions_steps"] == {"missing": 1, "repeated": 0, "outside": 0, "bad": 0}
    assert sh["texts_per_completions_row"] == {"7": 1, "8": 400 * 48 - 2}
    assert sh["n_completions_rows_not_8_texts"] == 1
    n_comp = 8 * (400 * 48 - 1) - 1
    g = rc["gate_rate_bit_equal_mean_G"]
    assert g["n_compared"] == 400 * 48 - 1 and g["n_log_rows_without_completions_row"] == 1
    assert g["n_not_comparable"] == 1 + 25                          # gate_rate None (is_prime 2, second_largest 5)
    assert g["n_bit_equal"] == g["n_compared"] - g["n_not_comparable"] - 1   # the NaN row differs
    kf = rc["kl_filled"]
    assert kf["300_399"] == {"n_rows": 4800, "n_none": 1, "n_nan_or_inf": 2, "n_non_numeric": 0, "n_finite": 4797}
    assert kf["0_399"]["n_none"] == 5 * 48 + 1 and kf["0_399"]["n_rows"] == 400 * 48
    kk = rc["kl_key"]
    assert kk["n_history_entries"] == 401 * 48
    assert kk["n_history_entries_with_kl"] == 395 * 48 - 1
    assert kk["n_rows_300_399"] == 4800
    assert kk["n_no_entry_at_step_plus_1"] == 1                     # the kl None row has no kl entry
    assert kk["n_bit_equal_at_step_plus_1"] == 4799                 # NaN and inf are stored and logged alike
    assert kk["n_bit_equal_at_same_step"] == 0
    assert rc["fenced"] == {"rule": rc["fenced"]["rule"], "n_completions": n_comp, "n_equal": n_comp - 1}
    ce = rc["count_equivalences"]
    assert ce["n_exceptions_unclosed_iff_count_eq_1"] == 0 and ce["n_exceptions_closed_iff_count_ge_2"] == 0
    tr = rc["truncation"]
    docs = full_run["docs"]
    n_tr = sum(1 for d in docs.values() for c in d["completions"] for e in c["eos"] if e is False)
    assert tr["n_truncated"] == n_tr and tr["n_truncated_n_tokens_not_256"] == 0
    assert tr["n_ended_n_tokens_256"] == 1 and tr["n_eos_not_bool"] == 1
    assert tr["n_ended"] == n_comp - n_tr - 1
    assert rc["g_values"]["n_G_not_0_or_1"] == 1


def test_fr_quote_compares_rounded_pooled_means(full_run):
    q = full_run["out"]["read1_gate_rate"]["fr_pooled_quote"]
    assert {k: v["fr_pooled_mean"] for k, v in q["blocks"].items()} == {"25-99": 0.907, "100-199": 0.965,
                                                                        "200-399": 0.982}
    for b, v in q["blocks"].items():
        pooled = full_run["out"]["read1_gate_rate"]["blocks"][b]["pooled"]["mean"]
        assert v["these_reads_pooled_mean_3dp"] == round(pooled, 3)
        assert v["agree"] is (round(pooled, 3) == v["fr_pooled_mean"])
    assert math.isfinite(q["blocks"]["25-99"]["these_reads_pooled_mean_3dp"])
