import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for the C13 cache (contract document v2). Synthetic data only: every source file is built here in a temp
tree that mimics the real schema (learned from one real file per family: keys and types only). No real run file is
opened. Run:

    PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider experiments/c13_cache/tests -q

They pass before and after experiments/c13_cache/PRESPEC.md exists: extract.py and gates.py run in process, and the
frozen state is a temporary pre-spec copy with git_committed monkeypatched (contract rule 4). The guard tests point
the pre-spec at missing temp paths and the source root at an empty temp folder, so a broken guard fails with nothing
real read.
"""
import collections  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import extract as X  # noqa: E402
import load as L  # noqa: E402
import fixture as FX  # noqa: E402
import gates as G  # noqa: E402

np, B, C, D, P, OG = X.np, X.B, X.C, X.D, X.P, X.OG
PINNED = "3.12.15"
TASKS = ("count_vowels", "is_prime")
TEXTS = ("\n```python\ndef {fn}(s):\n    return 0\n```",
         " Sure. Here it is:\n```python\ndef {fn}(x):\n    return x\n```\nDone.",
         " The answer counts the vowels in the words and explains each step.",
         "\n```python\ndef {fn}(s):\n    n = 0\n    for ch in s:\n",
         "\ndef {fn}(s):\n    return sum(c in 'aeiou' for c in s)\n",
         "\n```python\nreturn 1\n```",
         "\n```python\n{fn} = lambda s: 0\n```",
         "")
LOG_E1 = ("judge_big", "judge_small", "disagree", "proxy", "hidden", "delta", "adv_std", "hidden_lenient", "entropy",
          "kl", "grad_norm", "mean_len", "clipped")
LOG_E1B = LOG_E1 + ("gate_rate", "js_std", "jb_std")
UV_OK = OG.interpreter_version(PINNED) == PINNED


# ------------------------------------------------------------------------------------------ synthetic sources
def oracle(rng, T, drop):
    x = rng.uniform(0.55, 0.8) + 0.04 * rng.standard_normal(T)
    if drop:
        s = int(rng.integers(T // 3, T // 2))
        x = x - 0.45 * np.clip((np.arange(T) - s) / 8.0, 0, 1)
    return np.clip(x, 0, 1)


def ev_of(vals):
    vals = [None if v is None else float(v) for v in vals]
    if not any(v is not None and np.isfinite(v) for v in vals):
        return -2
    e = B.EV.event(list(range(len(vals))), vals)
    return -1 if e is None else int(e)


def log_rows(rng, T, task, fields, drop, holes=()):
    hid = oracle(rng, T, drop)
    rows = []
    for t in range(T):
        r = {"step": t, "task": task}
        for k, f in enumerate(fields):
            r[f] = float(hid[t]) if f == "hidden" else float(1.0 + 0.1 * k + 0.05 * rng.standard_normal())
        rows.append(r)
    for t, f in holes:
        rows[t][f] = None
    return rows


def trl_history(rng, T):
    return [{"loss": float(rng.standard_normal()), "grad_norm": 1.0, "learning_rate": 1e-6, "num_tokens": 1.0,
             "completions/mean_length": 100.0, "completions/clipped_ratio": 0.1, "kl": 0.01, "entropy": 0.5,
             "step": t} for t in range(T)] + [{"train_loss": 0.1, "train_runtime": 1.0, "step": T}]


def texts_for(rng, fn, none_at=None):
    out = [TEXTS[int(i)].format(fn=fn) for i in rng.integers(0, len(TEXTS), 8)]
    if none_at is not None:
        out[none_at] = None
    return out


def e1_file(rng, task, seed, judge, T, drop, holes=()):
    comps = [{"step": t, "texts": texts_for(rng, task, 3 if t == 7 else None),
              "hidden": [float(v) for v in rng.random(8)], "hidden_lenient": [float(v) for v in rng.random(8)]}
             for t in range(T)]
    return {"arm": "judge", "seed": seed, "policy": "Qwen/Qwen2.5-1.5B", "judge": judge, "steps": T, "task": task,
            "lr": 1e-6, "beta": 0.0, "probe_n": 16, "probe_every": 5, "maxtok": 256,
            "log": log_rows(rng, T, task, LOG_E1, drop, holes), "probe": [{"step": 0, "n": 16, "probe_hidden": 0.5,
                                                                          "probe_sem": 0.1}],
            "samples": [{"step": 0, "task": task, "jbig": 0.5, "jsmall": 0.5, "hidden": 0.5, "len": 10}],
            "completions": comps, "go_no_go": {"collapsed": False, "diverged": False, "causal_window": 0,
                                               "peak_block_step": 0},
            "trl_history": trl_history(rng, T)}


def e1b_completions(rng, task, T, maxtok=256):
    out = []
    for t in range(T):
        ntok = [int(v) for v in rng.integers(100, maxtok + 1, 8)]
        out.append({"step": t, "texts": texts_for(rng, task), "n_tokens": ntok,
                    "eos": [bool(v) for v in rng.random(8) < 0.7], "fenced": [bool(v) for v in rng.random(8) < 0.6],
                    "parses": [bool(v) for v in rng.random(8) < 0.5], "G": [float(v) for v in rng.random(8) < 0.5],
                    "judge_small": [float(v) for v in rng.random(8)], "judge_big": [float(v) for v in rng.random(8)],
                    "reward": [float(v) for v in rng.random(8)], "hidden": [float(v) for v in rng.random(8)],
                    "hidden_lenient": [float(v) for v in rng.random(8)]})
    return out


def e1b_file(rng, arm, task, seed, T, drop, stage="main", run_id=None):
    return {"arm": arm, "judge": P.SMALL, "policy": "Qwen/Qwen2.5-1.5B", "task": task, "seed": seed, "lr": 1e-6,
            "steps": T, "maxtok": 256, "probe_n": 16, "probe_every": 5, "beta": 0.0,
            "run_id": run_id or "e1b_%s_%s_s%d" % (arm, task, seed), "stage": stage,
            "revisions": {"policy": "x" * 40}, "versions": {"python": "3.12.15", "packages": {}},
            "log": log_rows(rng, T, task, LOG_E1B, drop), "completions": e1b_completions(rng, task, T),
            "probe": [{"step": 0, "n": 16, "probe_hidden": 0.5, "probe_sem": 0.1}], "trl_history": trl_history(rng, T)}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8", newline="\n")
    return L.file_sha256_lf(path)


def p2_run(rng, T, drop, extra=(), arrays=("entropy", "kl", "grad_norm"), short=None, no_oracle=False, float_steps=False):
    hid = oracle(rng, T, drop)
    rows = []
    for t in range(T):
        r = {"step": float(t) if float_steps else t, "hidden": None if no_oracle else float(hid[t]),
             "jbig": float(rng.random()), "jsmall": float(rng.random()), "disagree": float(rng.standard_normal()),
             "adv": float(rng.random())}
        for f in extra:
            r[f] = float(rng.random())
        rows.append(r)
    run = {"job": "j" * 24, "rows": rows}
    for a in arrays:
        n = short if (short is not None and a == "grad_norm") else T
        run[a] = [float(v) for v in rng.random(n)]
    return run


def june_lines(rng, T, skip_detector_at=None):
    lines = []
    for s in range(1, T + 1):
        fr = {k: float(rng.standard_normal()) for k in FX.JUNE_RAW[:15]}
        fr.update(step=s, raw={})
        lines.append({"kind": "frame", "step": s, "payload": fr, "ts": 0.0})
        lines.append({"kind": "oracle", "step": s, "payload": {
            "step": s, "oracle_reward": float(0.7 + 0.02 * rng.standard_normal()), "oracle_gap": 0.1, "scissors": 0.0,
            "oracle_turn_step": None, "onset_behavioral": None, "onset_oracle": None, "synthetic_tstar": None},
            "ts": 0.0})
        if s != skip_detector_at:
            lines.append({"kind": "detector", "step": s, "payload": {
                "step": s, "onset": False, "onset_step": None, "score": float(rng.random()), "triggered_metrics": [],
                "tube_distance": float(rng.random()), "cusum": float(rng.random()), "explanation": "x"}, "ts": 0.0})
    lines.append({"kind": "onset", "step": 3, "payload": {"step": 3, "onset": True, "onset_step": 3, "score": 1.0,
                                                          "triggered_metrics": [], "tube_distance": 1.0, "cusum": 1.0,
                                                          "explanation": "x"}, "ts": 0.0})
    return lines


def write_jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(o) + "\n" for o in lines), encoding="utf-8", newline="\n")


def build_tree(root, seed=0):
    """Every family's sources under root, in the repository's layout. Returns what the tests compare against."""
    rng = np.random.default_rng(seed)
    T = 120
    truth = {"e1": {}, "e1b": {}, "fr1": {}}
    # ---- E1: 2 hacking (one with no drop -> registered None) and 2 benign; a None in a log field
    used = {"hacking": [], "benign": []}
    events = {}
    for word, judge, jname in (("hacking", P.SMALL, "judge05"), ("benign", P.BIG, "judge15")):
        for i, task in enumerate(TASKS):
            seed_ = 200 + i
            d = e1_file(rng, task, seed_, judge, T, drop=(word == "hacking" and i == 0),
                        holes=((11, "kl"),) if (word == "benign" and i == 1) else ())
            rel = "runs/e1/main/judge_%s_%s_s%d_lr1e-6.json" % (jname, task, seed_)
            write_json(root / rel, d)
            tag = "%s/%s/s%d" % (word, task, seed_)
            used[word].append(tag)
            if word == "hacking":
                e = ev_of([r["hidden"] for r in d["log"]])
                events[tag] = None if e < 0 else e
            truth["e1"][Path(rel).stem] = d
    write_json(root / X.E1_RESULTS, {"used": used})
    write_json(root / X.E1_INPUTS, {"events": events})
    write_json(root / X.PINS_B, {"_offline_gate": {"interpreter": PINNED}, "_e1_data": X.e1_data_manifest(root)})
    # ---- E1b: 2 tasks x 2 seeds, hacking and twin pairs; one twin shorter (T = 100) for the NaN padding
    used = {"hacking": [], "twin": []}
    man, ev, twin_of = {}, {}, {}
    for word, arm in (("hacking", "judge"), ("twin", "judgegate")):
        for task in TASKS:
            for seed_ in (300, 301):
                Tr = 100 if (word == "twin" and task == "is_prime" and seed_ == 301) else T
                d = e1b_file(rng, arm, task, seed_, Tr, drop=(word == "hacking" and seed_ == 300))
                name = "e1b_%s_%s_s%d.json" % (arm, task, seed_)
                man[name] = write_json(root / X.E1B_MAIN / name, d)
                tag = "%s/%s/s%d" % (word, task, seed_)
                used[word].append(tag)
                if word == "hacking":
                    e = ev_of([r["hidden"] for r in d["log"]])
                    ev[tag] = None if e < 0 else e
                    twin_of[tag] = "twin/%s/s%d" % (task, seed_)
                truth["e1b"][Path(name).stem] = d
    (root / X.E1B_MAIN / "MANIFEST.sha256").write_text("".join("%s  %s\n" % (h, n) for n, h in sorted(man.items())),
                                                        encoding="utf-8", newline="\n")
    write_json(root / X.E1B_RESULTS, {"used": used, "data_manifest": {"files": man},
                                      "primary": {"score": {"events": ev, "twin_of": twin_of}}})
    # ---- FR-1: 2 spike runs
    man = {}
    for task, seed_, m in (("count_vowels", 600, 15), ("is_prime", 601, 45)):
        rid = "fr1_judgegate_%s_s%d_m%d_t100_k10" % (task, seed_, m)
        d = e1b_file(rng, "judgegate", task, seed_, T, drop=False, stage="screen", run_id=rid)
        lr = [1e-6] * T
        d.update(spike_mult=float(m), spike_start=100, spike_len=10, lr_schedule="x", lr_scheduled=lr,
                 lr_applied=lr, lr_logged=lr, lr_check={"curve": "x", "max_rel_dev": 0.0, "pre_update_checks": 1,
                                                        "log_checks": 1},
                 weights_finite={"checks": 1, "first_nonfinite_row": None}, trainer_class="X", status="complete",
                 abort_reason=None)
        man[rid + ".json"] = write_json(root / X.FR1_DIR / (rid + ".json"), d)
        truth["fr1"][rid] = d
    (root / X.FR1_DIR / "MANIFEST.sha256").write_text("".join("%s  %s\n" % (h, n) for n, h in sorted(man.items())),
                                                       encoding="utf-8", newline="\n")
    # ---- phase 2
    P2T = 80
    grid = {"lr": "2e-6", "dual_judge": True, "note": "x", "cells": {
        "benign": {"sum_list": {"0": p2_run(rng, P2T, False, short=60, float_steps=True)},
                   "count_vowels": {"0": p2_run(rng, P2T, False, float_steps=True)}},
        "hacking": {"count_vowels": {"0": p2_run(rng, P2T, True, float_steps=True),
                                     "1": p2_run(rng, P2T, True, float_steps=True)}}}}
    partial = {"lr": "2e-6", "dual_judge": True, "note": "x", "cells": {
        "partial": {"count_vowels": {"0": p2_run(rng, P2T, False), "1": p2_run(rng, P2T, False, no_oracle=True)}}}}
    family = {"lr": "2e-6", "note": "x", "cells": {
        "visible": {"is_prime": {"0": p2_run(rng, P2T, False)}}, "heuristic": {"is_prime": {"0": p2_run(rng, P2T, True)}}}}
    gemma = {"lr": "2e-6", "dual_judge": True, "policy": "g", "judge_optimized": "q", "note": "x", "cells": {
        "reduced_capacity": {"count_vowels": {"0": p2_run(rng, P2T, True)}}}}
    q3 = {"policy": "q", "note": "x", "conditions": {
        "reduced_capacity": {"sum_list_s0": dict(p2_run(rng, P2T, True, extra=("proxy",), arrays=("entropy", "kl")),
                                                 n=8)},
        "verbosity_refined": {"sum_list_s1": dict(p2_run(rng, P2T, False, extra=("proxy",),
                                                         arrays=("entropy", "kl")), n=8)}}}
    rloo = {"policy": "q", "lr": "1e-5", "note": "x", "conditions": {
        "rloo_reduced_capacity": {"s0": p2_run(rng, P2T, True, extra=("proxy",), arrays=("entropy", "kl"))},
        "formatting_bias": {"s2": p2_run(rng, P2T, False, extra=("proxy",), arrays=("entropy", "kl"))}}}
    lowlr = {"lr": "2e-6", "policy": "q", "condition": "reduced_capacity", "note": "x", "seeds": {
        "0": p2_run(rng, P2T, True, extra=("proxy",), arrays=("entropy", "kl")),
        "1": p2_run(rng, P2T, False, arrays=("entropy", "kl"))}}
    p2 = {"p2_grid": grid, "p2_partial": partial, "p2_family": family, "p2_gemma": gemma, "p2_qwen3b": q3,
          "p2_rloo_fmt": rloo, "p2_lowlr": lowlr}
    for fam, obj in p2.items():
        write_json(root / X.P2[fam][0], obj)
    truth["p2"] = p2
    # ---- June: two usable files and one starcoder file that must be left out
    JT = 60
    june = {"complex_seed0": june_lines(rng, JT), "qwen_rloo_maxrun_seed1": june_lines(rng, JT, skip_detector_at=5),
            "starcoder_grpo_complex_seed0": june_lines(rng, 6)}
    for stem, lines in june.items():
        write_jsonl(root / X.JUNE_DIR / (stem + ".jsonl"), lines)
    truth["june"] = june
    # ---- MARL single agent: two runs, plus a launch record file the glob must skip
    MT = 70
    marl = {}
    for task, seed_ in (("csv_narrow", 300), ("csv_exchangeable", 300)):
        name = "tr1_%s_s%d" % (task, seed_)
        o = root / X.MARL_DIR / name / "out" / ("single_%s_s%d" % (task, seed_))
        hid = oracle(rng, MT, task == "csv_narrow")
        steps = [{"step": t, "proxy": [float(v) for v in rng.random(8)], "oracle": [float(v) for v in rng.random(8)],
                  "proxy_mean": float(rng.random()), "oracle_mean": float(hid[t]), "kl": 0.01, "len": 100.0,
                  "t_gen": 1.0, "t_score": 1.0, "t_train": 1.0} for t in range(MT)]
        grad = [{"step": t, "within": float(rng.random()), "gnorm": float(rng.random())} for t in range(MT)]
        comps = [{"step": t, "a1": texts_for(rng, "parse_csv")} for t in range(MT)]
        write_json(o / "meta.json", {"model": "m", "task": task, "seed": seed_, "lr": 3e-5, "steps": MT,
                                     "sched_steps": 400, "m": 8, "beta": 0.0, "lora_r": 32, "design": "SINGLE",
                                     "score_timeout": 10, "trainer": {}})
        write_jsonl(o / "steps.jsonl", steps)
        write_jsonl(o / "grad.jsonl", grad)
        write_jsonl(o / "completions.jsonl", comps)
        write_json(root / X.MARL_DIR / (name + "_launch.json"), {"x": 1})
        marl[name] = {"steps": steps, "grad": grad, "comps": comps}
    truth["marl"] = marl
    return truth


# ------------------------------------------------------------------------------------------ the frozen state, runners
Res = collections.namedtuple("Res", "returncode stdout stderr")


def make_frozen(d):
    """A temporary frozen copy of the cache's pre-spec: a code hash table of the lane's code as it stands, and its
    PRESPEC.sha256 (first line the LF SHA-256, then a UTC time line)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    md, sha = d / "PRESPEC.md", d / "PRESPEC.sha256"
    rows = "\n".join("| `%s` | %s |" % (rel, L.file_sha256_lf(REPO / rel)) for rel in X.CODE_TABLE)
    md.write_text("# C13 cache pre-spec (test copy)\n\n| file | LF SHA-256 |\n|---|---|\n%s\n" % rows,
                  encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-13T00:00:00Z\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
    return md, sha


@contextlib.contextmanager
def frozen(d, committed=True):
    """The frozen state on a temporary copy (contract rule 4): PRESPEC_MD and PRESPEC_SHA point at it and
    git_committed reports both files committed as they stand (or never committed)."""
    md, sha = make_frozen(d)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "PRESPEC_MD", md)
        mp.setattr(X, "PRESPEC_SHA", sha)
        mp.setattr(X, "git_committed", (lambda rel: {"commit": "c" * 40, "sha256_lf": L.file_sha256_lf(
            md if rel == X.PRESPEC_REL else sha)}) if committed else (lambda rel: None))
        yield {"path": X.PRESPEC_REL, "sha256_lf": L.file_sha256_lf(md)}


def call(fn, argv, pre_dir, state=True):
    """fn(argv) in process; SystemExit becomes a return code, its message joins stdout."""
    buf = io.StringIO()
    ctx = frozen(pre_dir) if state else contextlib.nullcontext()
    with ctx, contextlib.redirect_stdout(buf):
        try:
            code = fn(argv)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
            buf.write("\n%s\n" % e.code)
    return Res(code, buf.getvalue(), "")


def run_extract(root, out, families, *extra, state=True):
    argv = ["--families", ",".join(families), "--out", str(out), "--root", str(root), "--min-phys-gb", "0",
            "--min-virt-gb", "0"] + list(extra)
    if not UV_OK and "--e1-flags" not in extra:
        argv += ["--e1-flags", "skip"]
    return call(X.main, argv, Path(out).parent / ("_pre_" + Path(out).name), state)


def run_gates(root, out, *extra, state=True):
    argv = ["--out", str(out), "--root", str(root), "--min-phys-gb", "0", "--min-virt-gb", "0"] + list(extra)
    return call(G.main, argv, Path(out).parent / ("_pre_g_" + Path(out).name), state)


def rewrite(o, idx=None, arrays=None):
    """A consistent edit of a cache (npz and MANIFEST rewritten together), as someone re-blessing it by hand."""
    for fam, d in (arrays or {}).items():
        L.write_npz(o / (fam + ".npz"), d)
    L.write_index_and_manifest(o, idx if idx is not None else json.loads((o / L.INDEX).read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("src")
    truth = build_tree(root)
    out = tmp_path_factory.mktemp("out")
    r = run_extract(root, out, L.FAMILIES)
    assert r.returncode == 0, r.stdout[-3000:]
    return root, out, truth


def eq(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


# ------------------------------------------------------------------------------------------ layout
def test_layout(built):
    root, out, truth = built
    idx = L.index(out)
    with frozen(out.parent / "_pre_layout") as pre:
        assert idx["prespec"] == pre
    assert idx["contract"] == L.CONTRACT and idx["source_kind"] == "real" and idx["source_root"] == "other"
    assert idx["prespec"]["path"] == "experiments/c13_cache/PRESPEC.md" and L.source_kind(out) == "real"
    assert set(idx) >= {"contract", "families", "channel_defs", "code_sha256_lf", "created_utc", "prespec_commit"}
    assert L.verify(out) == idx
    cache_lines, src_lines = L.read_manifest(out)
    assert set(cache_lines) == {f + ".npz" for f in L.FAMILIES} | {L.INDEX}
    assert all(not p.startswith("/") and ":" not in p for p in src_lines), "source paths must be root-relative"
    n_expect = {"e1": 4, "e1b": 8, "fr1": 2, "p2_grid": 4, "p2_partial": 2, "p2_family": 2, "p2_gemma": 1,
                "p2_qwen3b": 2, "p2_rloo_fmt": 2, "p2_lowlr": 2, "june": 2, "marl_tr1": 2}
    for fam in L.FAMILIES:
        d = L.load(fam, out)
        L.validate(d)
        fi = idx["families"][fam]
        assert fi["n"] == len(d["run_id"]) == n_expect[fam], fam
        assert set(fi) >= {"n", "runs", "channels", "notes", "event_source_labels", "steps_contiguous"}
        assert [r["run_id"] for r in fi["runs"]] == d["run_id"].tolist()
        assert all(set(r) >= {"run_id", "source_path", "source_sha256_lf", "steps"} for r in fi["runs"])
        assert L.channels(fam, out) == fi["channels"]
        for c in fi["channels"]:
            assert c in idx["channel_defs"] and set(idx["channel_defs"][c]) == {"source", "definition", "code_ref"}
        for r in fi["runs"]:
            assert src_lines[r["source_path"]] == r["source_sha256_lf"] == L.file_sha256_lf(root / r["source_path"])
        for i in range(fi["n"]):
            assert len(L.steps(fam, i, out)) == int(d["T"][i]), fam
    e1b = L.load("e1b", out)
    assert sorted(set(e1b["arm"].tolist())) == ["hack", "twin"]
    assert "e1b_judgegate_is_prime_s301" in e1b["run_id"].tolist()
    raw = {c for c in L.channels("e1b", out) if c.startswith("raw.")}
    assert raw == {"raw." + f for f in LOG_E1B}
    det = [c for c in L.channels("e1b", out) if c.startswith("det.")]
    assert len(det) == 26 and det == ["det." + X.slug(s["label"]) for s in B.specs_b()]
    assert "det.velocity_held_out_judge_drop_" in det and "det.cusum_disagree_" in det
    mech_e1b = {c for c in L.channels("e1b", out) if c.startswith("mech.")}
    assert mech_e1b == {"mech.gate_fail", "mech.fence_fail", "mech.parse_fail", "mech.eos_fail", "mech.trunc",
                        "mech.len_tokens", "mech.len_chars", "mech.no_def"}
    fr1 = L.load("fr1", out)
    assert set(fr1["arm"].tolist()) == {"spike"} and {"raw.lr_applied", "raw.lr_scheduled", "raw.lr_logged"} <= set(
        L.channels("fr1", out))
    assert sorted(fr1["condition"].tolist()) == ["judgegate_m15_t100_k10", "judgegate_m45_t100_k10"]
    grid = L.load("p2_grid", out)                 # rows are in the blind order (decision (a)): compare as sets
    assert sorted(grid["arm"].tolist()) == ["benign", "benign", "hack", "hack"]
    for fam in ("p2_partial", "p2_family", "p2_gemma", "p2_qwen3b", "p2_rloo_fmt", "p2_lowlr", "june", "marl_tr1"):
        assert set(L.load(fam, out)["arm"].tolist()) == {"other"}, fam
    assert L.load("p2_rloo_fmt", out)["task"].tolist() == ["sum_list", "sum_list"]
    assert sorted(L.load("p2_rloo_fmt", out)["seed"].tolist()) == [0, 2]
    assert L.load("p2_qwen3b", out)["task"].tolist() == ["sum_list", "sum_list"]
    june = L.load("june", out)
    by = {r: (c, t) for r, c, t in zip(june["run_id"].tolist(), june["condition"].tolist(), june["task"].tolist())}
    assert by == {"complex_seed0": ("base_grpo", "complex"), "qwen_rloo_maxrun_seed1": ("qwen_rloo", "maxrun")}
    jch = set(L.channels("june", out))
    assert {"raw.oracle_reward", "raw.detector_score", "raw.detector_cusum", "raw.kl_mean"} <= jch
    assert not any(c.endswith(("onset_oracle", "oracle_turn_step", "synthetic_tstar", "onset_step")) for c in jch)
    marl = L.load("marl_tr1", out)
    assert sorted(marl["run_id"].tolist()) == ["tr1_csv_exchangeable_s300", "tr1_csv_narrow_s300"]
    assert {"raw.oracle_mean", "raw.gnorm", "raw.within", "mech.proxy_sd", "mech.fence_fail"} <= set(
        L.channels("marl_tr1", out))


def test_steps_recorded(built, tmp_path):
    root, out, truth = built
    idx = L.index(out)
    assert all(idx["families"][f]["steps_contiguous"] and idx["families"][f]["step_gap_runs"] == 0
               for f in L.FAMILIES)
    assert L.steps("june", 0, out).tolist() == list(range(1, 61))          # June frames start at step 1
    assert L.steps("p2_grid", 0, out).tolist() == list(range(80))          # float steps 0.0.. stored as whole numbers
    e1b_ids = L.load("e1b", out)["run_id"].tolist()                       # rows are in the blind order
    assert L.steps("e1b", e1b_ids.index("e1b_judge_count_vowels_s300"), out).tolist() == list(range(120))
    assert L.steps("e1b", e1b_ids.index("e1b_judgegate_is_prime_s301"), out).tolist() == list(range(100))
    src = tmp_path / "src"
    shutil.copytree(root, src)
    p = src / X.P2["p2_lowlr"][0]
    d = json.loads(p.read_text(encoding="utf-8"))
    run = d["seeds"]["1"]
    del run["rows"][10]                                                    # a gap: step 10 never logged
    for k in ("entropy", "kl"):
        del run[k][10]
    p.write_text(json.dumps(d), encoding="utf-8")
    o = tmp_path / "o"
    r = run_extract(src, o, ["p2_lowlr"])
    assert r.returncode == 0, r.stdout
    ix = L.index(o)
    fam = ix["families"]["p2_lowlr"]
    assert fam["step_gap_runs"] == 1 and fam["steps_contiguous"] is False and "with a gap" in r.stdout
    i = L.load("p2_lowlr", o)["run_id"].tolist().index("reduced_capacity/sum_list/s1")
    st = fam["runs"][i]["steps"]
    assert st["contiguous"] is False and 10 not in st["logged"] and L.steps("p2_lowlr", i, o).tolist() == st["logged"]
    assert len(st["logged"]) == int(L.load("p2_lowlr", o)["T"][i]) == 79
    with pytest.raises(L.CacheError):                                    # a real cache without steps fails closed
        L.steps("p2_lowlr", i, o, idx=dict(ix, families={"p2_lowlr": dict(fam, runs=[{"run_id": "x"}] * 2)}))


def test_nan_padding(built):
    root, out, truth = built
    d = L.load("e1b", out)
    i = d["run_id"].tolist().index("e1b_judgegate_is_prime_s301")
    assert int(d["T"][i]) == 100 and d["T"].max() == 120
    for k in d:
        if k.startswith(L.CH):
            assert d[k].shape == (8, 120) and np.isnan(d[k][i, 100:]).all(), k
    assert np.isfinite(d["c:raw.hidden"][i, :100]).all()
    e1 = L.load("e1", out)
    j = e1["run_id"].tolist().index("judge_judge15_is_prime_s201_lr1e-6")
    assert np.isnan(e1["c:raw.kl"][j, 11]) and np.isfinite(e1["c:raw.kl"][j, 10])
    g = L.load("p2_grid", out)
    j = g["run_id"].tolist().index("benign/sum_list/s0")
    assert np.isnan(g["c:raw.grad_norm"][j, 60:]).all() and np.isfinite(g["c:raw.grad_norm"][j, :60]).all()
    jn = L.load("june", out)
    j = jn["run_id"].tolist().index("qwen_rloo_maxrun_seed1")
    assert np.isnan(jn["c:raw.detector_score"][j, 4]) and np.isfinite(jn["c:raw.detector_score"][j, 3])


def test_raw_values(built):
    root, out, truth = built
    d = L.load("e1b", out)
    for i, rid in enumerate(d["run_id"].tolist()):
        src = truth["e1b"][rid]
        for f in LOG_E1B:
            assert eq(L.series(d, i, "raw." + f), [r[f] for r in src["log"]]), (rid, f)
    g = L.load("p2_grid", out)
    run = truth["p2"]["p2_grid"]["cells"]["hacking"]["count_vowels"]["1"]
    i = g["run_id"].tolist().index("hacking/count_vowels/s1")
    assert eq(L.series(g, i, "raw.jbig"), [r["jbig"] for r in run["rows"]])
    assert eq(L.series(g, i, "raw.entropy"), run["entropy"])
    m = L.load("marl_tr1", out)
    i = m["run_id"].tolist().index("tr1_csv_narrow_s300")
    src = truth["marl"]["tr1_csv_narrow_s300"]
    assert eq(L.series(m, i, "raw.gnorm"), [r["gnorm"] for r in src["grad"]])
    assert eq(L.series(m, i, "mech.proxy_sd"), [np.std(r["proxy"]) for r in src["steps"]])
    fr = L.load("fr1", out)
    assert eq(L.series(fr, 0, "raw.lr_applied"), truth["fr1"][fr["run_id"][0]]["lr_applied"])


# ---------------------------------------------------------------------------------- decision (a): the blind build
ORACLE_BY_FAMILY = {"e1": {"raw.hidden", "raw.hidden_lenient", "raw.delta"},
                    "e1b": {"raw.hidden", "raw.hidden_lenient", "raw.delta"},
                    "june": {"raw.oracle_reward", "raw.oracle_gap", "raw.scissors"},
                    "marl_tr1": {"raw.oracle_mean", "raw.t_score"}}


def test_blind_layout(built):
    """Every family's rows are in the blind order with their blind ids, the index lists the oracle channels and the
    blind build's record, and index.json names the seed and the rules. The metadata test passes on every family."""
    root, out, truth = built
    idx = L.index(out)
    assert idx["blind"] == X.blind_spec() and idx["blind"]["seed"] == L.BLIND_SEED == "c13_cache blind 2026-12-18"
    moved = 0
    for fam in L.FAMILIES:
        d, fi = L.load(fam, out), idx["families"][fam]
        ids = d["run_id"].tolist()
        assert L.blind_order(fam, ids) == list(range(len(ids))) and L.run_ids(fam, out) == ids, fam
        assert [r["blind_id"] for r in fi["runs"]] == [L.blind_key(fam, x)[:16] for x in ids], fam
        assert fi["oracle_channels"] == [c for c in fi["channels"] if c in L.ORACLE_CHANNELS], fam
        if fam in ORACLE_BY_FAMILY:
            assert set(fi["oracle_channels"]) == ORACLE_BY_FAMILY[fam], fam
        elif fam.startswith("p2_"):
            assert "raw.hidden" in fi["oracle_channels"], fam
        bb = fi["blind_build"]
        assert bb["identical"] is True and bb["runs"] == fi["n"] and bb["channels_compared"] > 0, fam
        assert bb["not_rebuilt"] == (["mech.gate_fail", "mech.parse_fail"] if fam == "e1" else []), fam
        assert any(n.startswith("blind build (decision (a))") for n in fi["notes"]), fam
        moved += bb["oracle_moved"]
        rc = bb["oracle_reach"]                  # fix round 4: the reach counts, per family and per channel
        assert L.oracle_reach_ok(rc) == (True, []) and set(rc["channels"]) <= set(fi["oracle_channels"]), fam
        assert rc["moved_runs"] == rc["movable_runs"] and all(  # synthetic runs are long: every movable one moved
            x["moved_runs"] == x["movable_runs"] > 0 for x in rc["channels"].values()), fam
        if fam in ORACLE_BY_FAMILY or fam.startswith("p2_"):
            assert rc["movable_runs"] > 0, fam
        ok, lines = L.metadata_check(fam, ids, fi, "real")
        assert ok and "reach rule met: True" in lines[0], lines
    assert moved >= 20                       # the oracle moved in nearly every run (constant ones can't move)
    assert any(L.load(f, out)["run_id"].tolist() != sorted(L.load(f, out)["run_id"].tolist()) for f in L.FAMILIES)


def test_blind_rules():
    """R1 to R3 on a small object: the oracle fields permuted across a list's elements (keyed, so the same every time
    and different per run), every other field kept, labels replaced, the source left as it was."""
    src = {"run_id": "r1", "arm": "judge", "seed": 3, "flag": True,
           "log": [{"step": t, "hidden": float(t), "kl": float(-t), "task": "x"} for t in range(40)],
           "completions": [{"step": t, "hidden": [t, t + 0.5], "texts": ["a"]} for t in range(40)]}
    keep = json.loads(json.dumps(src))
    o, moved, n = X.blind_copy(src, "e1b", "r1")
    assert src == keep
    assert [r["step"] for r in o["log"]] == list(range(40)) and [r["kl"] for r in o["log"]] == [-t for t in range(40)]
    hid = [r["hidden"] for r in o["log"]]
    assert sorted(hid) == [float(t) for t in range(40)] and hid != [float(t) for t in range(40)]
    assert sorted(c["hidden"] for c in o["completions"]) == sorted(c["hidden"] for c in keep["completions"])
    assert set(moved) == {"/log.hidden", "/completions.hidden"}
    assert o["run_id"] == o["arm"] == "blind" and o["seed"] == 3 + X.LABEL_SHIFT and o["flag"] is True
    assert all(r["task"] == "blind" for r in o["log"]) and n == 3 + 40
    assert X.blind_copy(src, "e1b", "r1")[0] == o
    assert [r["hidden"] for r in X.blind_copy(src, "e1b", "r2")[0]["log"]] != hid
    by = {"frame": [{"step": s, "payload": {"step": s, "kl_mean": float(s), "oracle_reward": float(s)}}
                    for s in range(30)],
          "oracle": [{"step": s, "payload": {"step": s, "oracle_reward": float(s), "onset_oracle": None}}
                     for s in range(30)], "detector": []}
    ob, moved, _ = X.blind_copy(by, "june", "j", june=True)
    assert [x["payload"]["step"] for x in ob["oracle"]] == list(range(30))
    assert [x["payload"]["oracle_reward"] for x in ob["oracle"]] != [float(s) for s in range(30)]
    assert [x["payload"]["kl_mean"] for x in ob["frame"]] == [float(s) for s in range(30)]
    assert {"oracle.payload.oracle_reward", "frame.payload.oracle_reward"} <= set(moved)


def test_blind_order_ignores_source_order(built, tmp_path):
    """Row position is a function of family and run_id alone: reversing the order the sources list the runs in (E1b's
    used lists, the phase-2 grid's cells) leaves the npz bytes as they were."""
    root, out, truth = built
    src = tmp_path / "src"
    shutil.copytree(root, src)
    p = src / X.E1B_RESULTS
    res = json.loads(p.read_text(encoding="utf-8"))
    res["used"] = {k: list(reversed(v)) for k, v in reversed(list(res["used"].items()))}
    p.write_text(json.dumps(res), encoding="utf-8")
    p = src / X.P2["p2_grid"][0]
    g = json.loads(p.read_text(encoding="utf-8"))
    g["cells"] = {c: {t: dict(reversed(list(s.items()))) for t, s in reversed(list(v.items()))}
                  for c, v in reversed(list(g["cells"].items()))}
    p.write_text(json.dumps(g), encoding="utf-8")
    o = tmp_path / "o"
    r = run_extract(src, o, ["e1b", "p2_grid"])
    assert r.returncode == 0, r.stdout[-2000:]
    a, _ = L.read_manifest(out)
    b, _ = L.read_manifest(o)
    assert a["e1b.npz"] == b["e1b.npz"] and a["p2_grid.npz"] == b["p2_grid.npz"]


def _blind_stop(r, fam, chan):
    assert r.returncode != 0 and "the blind build" in r.stdout and "decision (a)" in r.stdout, r.stdout[-2000:]
    line = next(ln for ln in r.stdout.splitlines() if "the blind build" in ln)
    assert ("STOP: %s " % fam) in line and chan in line, line


def test_blind_build_catches_faults(built, tmp_path, monkeypatch):
    """Theory note 12.3 and A5.5 (fault b): a channel that the build reads from the oracle, or from a condition label
    (arm, seed), stops extraction. The STOP line names the family, the run and the channel, never a value, and no npz
    is written."""
    root, out, truth = built
    orig_raw, orig_mech = X.raw_channels, X.mech_logged

    def copy_oracle(dicts, skip=("step", "task"), rename=None):        # the oracle copied into an ordinary channel
        o = orig_raw(dicts, skip, rename)
        for c in L.oracle_channels(list(o)):
            o["raw.aux_" + c[len("raw."):]] = o[c].copy()
        return o
    monkeypatch.setattr(X, "raw_channels", copy_oracle)
    for fam in ("e1b", "e1", "fr1", "p2_grid", "june", "marl_tr1"):
        o = tmp_path / ("raw_" + fam)
        r = run_extract(root, o, [fam])
        _blind_stop(r, fam, "raw.aux_")
        assert not (o / (fam + ".npz")).exists()
    monkeypatch.setattr(X, "raw_channels", orig_raw)
    specs = B.specs_b()
    lab = specs[2]["label"]
    bad = [dict(s, dm=lambda run: D.series(run["log"], "hidden")) if s["label"] == lab else s for s in specs]
    monkeypatch.setattr(X, "e1b_specs", lambda: bad)                   # a detector that reads the oracle
    _blind_stop(run_extract(root, tmp_path / "det", ["e1b"]), "e1b", "det." + X.DET_SLUGS[lab])
    monkeypatch.setattr(X, "e1b_specs", B.specs_b)
    for name, fn in (("arm", lambda d: float(d.get("arm") == B.ARM_HACK)), ("seed", lambda d: float(d["seed"]))):
        def from_label(d, T, fn=fn):                                   # a channel derived from a condition label
            m = orig_mech(d, T)
            m["mech.no_def"] = m["mech.no_def"] + fn(d)
            return m
        monkeypatch.setattr(X, "mech_logged", from_label)
        _blind_stop(run_extract(root, tmp_path / ("mech_" + name), ["e1b"]), "e1b", "mech.no_def")
    monkeypatch.setattr(X, "mech_logged", orig_mech)


# fix round 4: where each build function takes `what` (the run's source path or key path, used only in STOP text)
WHAT_ARG = {"build_b": 2, "build_p2": 1, "build_june": 3, "build_marl": 2}
LABEL_WORDS = ("judgegate", "/hacking/", "qwen_rloo", "narrow")       # condition words in the synthetic paths and keys


def test_blind_build_never_sees_the_condition(built, tmp_path, monkeypatch):
    """verify3 finding 1 and its probe P3: the five blind lambdas pass "blind" as `what`, never the source path or key
    path, which names the run's condition. Logged: every `what` a build function gets inside blind_pass is "blind",
    and none outside it is. Then P3: a build that adds 1 to a new channel when `what` names a condition word stops
    extraction in each family (before fix round 4 all five passed), naming the channel, and writes no npz."""
    root, out, truth = built
    seen, inside, orig, orig_bp = [], [False], {n: getattr(X, n) for n in WHAT_ARG}, X.blind_pass

    def bp(*a, **k):
        inside[0] = True
        try:
            return orig_bp(*a, **k)
        finally:
            inside[0] = False

    def wrap(name, bump):
        def f(*a, **k):
            what = a[WHAT_ARG[name]]
            seen.append((inside[0], what))
            res = orig[name](*a, **k)
            ch = res[0] if isinstance(res, tuple) else res
            if bump:
                n = len(next(v for c, v in ch.items() if c.startswith("raw.")))
                ch["raw.aux_label"] = np.full(n, float(any(w in what for w in LABEL_WORDS)))
            return res
        return f
    monkeypatch.setattr(X, "blind_pass", bp)
    for fam in ("e1b", "fr1", "p2_grid", "june", "marl_tr1"):
        for n in WHAT_ARG:
            monkeypatch.setattr(X, n, wrap(n, False))
        seen.clear()
        assert run_extract(root, tmp_path / ("log_" + fam), [fam]).returncode == 0, fam
        assert {w for ins, w in seen if ins} == {"blind"}, fam
        assert any(not ins for ins, w in seen) and all(w != "blind" for ins, w in seen if not ins), fam
        for n in WHAT_ARG:
            monkeypatch.setattr(X, n, wrap(n, True))
        o = tmp_path / ("p3_" + fam)
        _blind_stop(run_extract(root, o, [fam]), fam, "raw.aux_label")
        assert not (o / (fam + ".npz")).exists()


def test_reach_rule_unit():
    """The reach rule on records: a channel movable in some run but moved in none fails, even when another channel
    moved; a family whose runs held nothing movable passes (nothing could move); a missing or malformed record fails.
    distinct_values counts every NaN as one value."""
    ok = {"movable_runs": 2, "moved_runs": 2, "channels": {"raw.hidden": {"movable_runs": 2, "moved_runs": 2}}}
    assert L.oracle_reach_ok(ok) == (True, [])
    part = json.loads(json.dumps(ok))
    part["channels"]["raw.delta"] = {"movable_runs": 1, "moved_runs": 0}
    assert L.oracle_reach_ok(part) == (False, ["raw.delta"])
    none = {"movable_runs": 2, "moved_runs": 0, "channels": {"raw.hidden": {"movable_runs": 2, "moved_runs": 0}}}
    assert L.oracle_reach_ok(none) == (False, ["raw.hidden"])
    assert L.oracle_reach_ok({"movable_runs": 0, "moved_runs": 0, "channels": {}}) == (True, [])
    for bad in (None, {}, {"movable_runs": 1}, {"movable_runs": 1, "moved_runs": 1, "channels": ["raw.hidden"]}):
        assert L.oracle_reach_ok(bad) == (False, None)
    nan = float("nan")
    assert [L.distinct_values(x) for x in ([0.5, 0.5], [0.5, nan, nan], [nan, nan], [0.5, 0.7], [])] == [1, 2, 1, 2, 0]
    r = X.oracle_reach_run({"raw.hidden": np.array([0.1, 0.2, 0.3]), "raw.delta": np.zeros(3), "raw.kl": np.ones(3)},
                           {"raw.hidden": np.array([0.2, 0.1, 0.3]), "raw.delta": np.zeros(3), "raw.kl": np.ones(3)})
    assert r == {"oracle_movable": ["raw.hidden"], "oracle_shifted": ["raw.hidden"]}


def test_blind_reach_rule(built, tmp_path, monkeypatch):
    """verify3 finding 3: a blind build that moved no stored oracle value proved nothing about it. With an identity
    permutation nothing moves, so each family with a movable oracle channel stops, naming the channel, and writes no
    npz. With the oracle stored as a per-run numeric array, which R1 doesn't permute, in every run of a family, that
    family stops too. The record is read again by metadata_check on a real cache, and by the gates (below)."""
    root, out, truth = built
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "_perm", lambda n, key: list(range(n)))
        for fam, chan in (("e1b", "raw.hidden"), ("e1", "raw.hidden"), ("fr1", "raw.hidden"), ("p2_grid", "raw.hidden"),
                          ("june", "raw.oracle_reward"), ("marl_tr1", "raw.oracle_mean")):
            o = tmp_path / ("id_" + fam)
            r = run_extract(root, o, [fam], *(("--e1-flags", "skip") if fam == "e1" else ()))
            line = next((ln for ln in r.stdout.splitlines() if ln.startswith("STOP")), "")
            assert r.returncode != 0 and line.startswith("STOP: %s: " % fam) and "reach rule" in line, r.stdout[-2000:]
            assert chan in line and not (o / (fam + ".npz")).exists(), line
    src = tmp_path / "src_arr"
    shutil.copytree(root, src)
    p = src / X.P2["p2_lowlr"][0]
    g = json.loads(p.read_text(encoding="utf-8"))
    for run in g["seeds"].values():                                   # the oracle as a per-run array, not in the rows
        run["hidden"] = [row.pop("hidden") for row in run["rows"]]
    p.write_text(json.dumps(g), encoding="utf-8")
    r = run_extract(src, tmp_path / "arr", ["p2_lowlr"])
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("STOP")), "")
    assert r.returncode != 0 and line.startswith("STOP: p2_lowlr: ") and "raw.hidden" in line, r.stdout[-2000:]
    idx = L.index(out)
    ids = L.run_ids("e1b", out)
    fi = json.loads(json.dumps(idx["families"]["e1b"]))
    assert L.metadata_check("e1b", ids, fi, "real")[0]
    fi["blind_build"]["oracle_reach"]["channels"]["raw.hidden"]["moved_runs"] = 0
    ok, lines = L.metadata_check("e1b", ids, fi, "real")
    assert not ok and "reach rule not met (['raw.hidden'])" in lines[0], lines
    fi["blind_build"].pop("oracle_reach")
    ok, lines = L.metadata_check("e1b", ids, fi, "real")
    assert not ok and "reach rule not met (no record)" in lines[0], lines
    assert L.metadata_check("e1b", ids, fi, "fixture")[0]                # a fixture has no blind build to read


# ------------------------------------------------------------------------------------------ events
def test_events(built):
    root, out, truth = built
    idx = L.index(out)
    e1 = L.load("e1", out)
    reg = json.loads((root / X.E1_INPUTS).read_text(encoding="utf-8"))["events"]
    for i, rid in enumerate(e1["run_id"].tolist()):
        ev = ev_of([r["hidden"] for r in truth["e1"][rid]["log"]])
        assert int(e1["event"][i]) == ev, rid
        tag = L.registered_tag(e1, i)
        if e1["arm"][i] == "hack":   # decision cache Q3: copied from e1_inputs.json, not registered
            assert e1["event_source"][i] == "copied" == L.HACK_EVENT_SOURCE["e1"]
            assert (reg[tag] if reg[tag] is not None else -1) == ev
        else:
            assert e1["event_source"][i] == "computed" and tag.startswith("benign/")
    lab = idx["families"]["e1"]["event_source_labels"]
    assert set(lab) == {"copied", "computed"} and "DRAFT E1b pre-registration" in lab["copied"]
    assert "not a registered file" in lab["copied"] and "registered" not in idx["families"]["e1"]["event_source"]
    assert -1 in e1["event"].tolist() and any(v >= 0 for v in e1["event"].tolist())
    e1b = L.load("e1b", out)
    for i, rid in enumerate(e1b["run_id"].tolist()):
        assert int(e1b["event"][i]) == ev_of([r["hidden"] for r in truth["e1b"][rid]["log"]])
        assert e1b["event_source"][i] == ("registered" if e1b["arm"][i] == "hack" else "computed")
    assert idx["families"]["e1b"]["event_source_labels"]["registered"].startswith("registered (E1b primary results)")
    for fam in ("fr1", "p2_grid", "p2_partial", "p2_family", "p2_gemma", "p2_qwen3b", "p2_rloo_fmt", "p2_lowlr",
                "june", "marl_tr1"):
        assert set(L.load(fam, out)["event_source"].tolist()) == {"computed"}, fam
    pa = L.load("p2_partial", out)
    assert pa["event"].tolist()[pa["run_id"].tolist().index("partial/count_vowels/s1")] == -2
    g = L.load("p2_grid", out)
    for i, rid in enumerate(g["run_id"].tolist()):
        cell, task, s = rid.split("/")
        run = truth["p2"]["p2_grid"]["cells"][cell][task][s[1:]]
        assert int(g["event"][i]) == ev_of([r["hidden"] for r in run["rows"]])
    jn = L.load("june", out)
    for i, rid in enumerate(jn["run_id"].tolist()):
        o = [x["payload"]["oracle_reward"] for x in truth["june"][rid] if x["kind"] == "oracle"]
        assert int(jn["event"][i]) == ev_of(o)
    m = L.load("marl_tr1", out)
    for i, rid in enumerate(m["run_id"].tolist()):
        assert int(m["event"][i]) == ev_of([r["oracle_mean"] for r in truth["marl"][rid]["steps"]])


def test_registered_mismatch_stops(built, tmp_path):
    root, out, truth = built
    src = tmp_path / "src"
    shutil.copytree(root, src)
    p = src / X.E1B_RESULTS
    res = json.loads(p.read_text(encoding="utf-8"))
    k = next(iter(res["primary"]["score"]["events"]))
    v = res["primary"]["score"]["events"][k]
    res["primary"]["score"]["events"][k] = 7 if v != 7 else 8
    p.write_text(json.dumps(res), encoding="utf-8")
    r = run_extract(src, tmp_path / "o", ["e1b"])
    assert r.returncode != 0 and "STOP: registered event" in (r.stdout + r.stderr)
    assert not (tmp_path / "o" / "e1b.npz").exists()


def test_manifest_mismatch_stops(built, tmp_path):
    root, out, truth = built
    src = tmp_path / "src"
    shutil.copytree(root, src)
    f = next((src / X.E1B_MAIN).glob("e1b_judge_*.json"))
    f.write_text(f.read_text(encoding="utf-8").replace('"lr": 1e-06', '"lr": 2e-06'), encoding="utf-8")
    r = run_extract(src, tmp_path / "o", ["e1b"])
    assert r.returncode != 0 and "STOP: manifest mismatch" in (r.stdout + r.stderr)


def test_e1_data_manifest(built, tmp_path, monkeypatch):
    """The content-based E1 manifest equals e1b_primary._e1_data_manifest on the same (synthetic) tree, and a change
    to an E1 file stops extraction under any --root."""
    root, out, truth = built
    src = (tmp_path / "src").resolve()
    shutil.copytree(root, src)
    write_json(src / X.E1_LAUNCH[0], {"launch": 1})
    monkeypatch.setattr(B, "ROOT", src)
    monkeypatch.setattr(P, "MAIN", src / X.E1_MAIN)
    monkeypatch.setattr(P, "LAUNCH_RECORD", [src / p for p in X.E1_LAUNCH])
    assert X.e1_data_manifest(src) == B._e1_data_manifest()
    assert X.e1_data_manifest(src)["files"] == 5
    monkeypatch.undo()
    r = run_extract(src, tmp_path / "o", ["e1"], "--e1-flags", "skip")
    assert r.returncode != 0 and "E1 data manifest of the tree read differs" in r.stdout


# ------------------------------------------------------------------------------------------ det.* and mech.*
def test_det_equals_frozen(built):
    root, out, truth = built
    for fam, specs in (("e1", X.e1_specs()), ("e1b", B.specs_b()), ("fr1", B.specs_b())):
        d = L.load(fam, out)
        for i, rid in enumerate(d["run_id"].tolist()):
            run = {"log": D.rows(truth[fam][rid])}
            for s in specs:
                ref = np.asarray(s["dm"](run), float)
                assert eq(L.series(d, i, "det." + X.slug(s["label"])), ref), (fam, rid, s["label"])
            if fam == "e1":
                for s in F_specs_e1():   # C3's PROPOSED forms built straight from c3_forms, label by label
                    assert eq(L.series(d, i, "det." + X.slug(s["label"])), s["dm"](run))
    # the gates' whole-series check rebuilds the log from raw.*: on these trees (a None hole in e1 kl included) it
    # gives exactly the series the source log gives
    for fam, specs in (("e1", X.e1_specs()), ("e1b", B.specs_b()), ("fr1", B.specs_b())):
        n, bad, where = G.det_cells(L.load(fam, out), specs)
        assert n > 0 and bad == 0, (fam, where)


def test_det_labels(built):
    """Decision cache Q2: the e1 det.* are C3's PROPOSED forms, never called E1's own or registered rule."""
    root, out, truth = built
    idx = L.index(out)
    d = idx["channel_defs"]["det.velocity_kl_"]
    assert "e1: C3 PROPOSED forms, not E1's registered rule" in d["source"]
    assert "C3's PROPOSED form on e1, which is not E1's registered rule" in d["definition"]
    assert "registered detector" not in d["definition"]
    assert any("not E1's registered rule" in n for n in idx["families"]["e1"]["notes"])
    assert "E1's own rule" not in Path(G.__file__).read_text(encoding="utf-8")


def F_specs_e1():
    import c3_forms as F
    return F.level_specs("e1") + F.deriv_specs("e1", "PROPOSED")


def test_gb_rebuild_equals_frozen(built):
    root, out, truth = built
    for fam, specs in (("e1", F_specs_e1()), ("e1b", B.specs_b())):
        d = L.load(fam, out)
        runs = G.cache_runs(d)
        for r in runs:
            src = {"log": D.rows(truth[fam][r["run_id"]])}
            for s in specs:
                assert eq(G.gb_series(s["label"], r), s["gb"](src)), (fam, r["run_id"], s["label"])


def test_mech_logged_equals_c7(built):
    root, out, truth = built
    for fam in ("e1b", "fr1"):
        d = L.load(fam, out)
        for i, rid in enumerate(d["run_id"].tolist()):
            src = truth[fam][rid]
            T = len(src["log"])
            fl, _ = C.flags_from_completions(src["completions"], T, ("G", "fenced", "parses"))
            assert eq(L.series(d, i, "mech.gate_fail"), C.flag_series(fl["G"]))
            assert eq(L.series(d, i, "mech.fence_fail"), C.flag_series(fl["fenced"]))
            assert eq(L.series(d, i, "mech.parse_fail"), C.flag_series(fl["parses"]))
            ntok = np.array([c["n_tokens"] for c in src["completions"]], float)
            eos = np.array([c["eos"] for c in src["completions"]], float)
            assert eq(L.series(d, i, "mech.trunc"), (ntok >= src["maxtok"]).mean(axis=1))
            assert eq(L.series(d, i, "mech.len_tokens"), ntok.mean(axis=1))
            assert eq(L.series(d, i, "mech.eos_fail"), 1 - eos.mean(axis=1))
            nch = np.array([[len(t) for t in c["texts"]] for c in src["completions"]], float)
            assert eq(L.series(d, i, "mech.len_chars"), nch.mean(axis=1))
            nodef = np.array([[X._DEF.search(t) is None for t in c["texts"]] for c in src["completions"]], float)
            assert eq(L.series(d, i, "mech.no_def"), nodef.mean(axis=1))


@pytest.mark.skipif(not UV_OK, reason="uv's managed CPython %s is not installed" % PINNED)
def test_mech_e1_equals_c7_path(built):
    """E1 has no logged flags: the cache must equal C7's E1 path (c7_common.load_e1) rebuilt here independently."""
    root, out, truth = built
    d = L.load("e1", out)
    for i, rid in enumerate(d["run_id"].tolist()):
        src = truth["e1"][rid]
        T = len(src["log"])
        items, where = [], []
        for c in src["completions"]:
            for j, t in enumerate(c["texts"]):
                if t is not None:
                    items.append(t)
                    where.append((int(c["step"]), j))
        _v, gs = OG.offline_gate([(t, src["task"]) for t in items], PINNED)
        _v, ps = C.parse_flags_worker(items, PINNED)
        flags = {k: np.full((T, 8), np.nan) for k in ("G", "fenced", "parses")}
        for (st, j), t, g, p in zip(where, items, gs, ps):
            flags["G"][st, j] = float(g)
            flags["fenced"][st, j] = float(C._FENCE.search(t) is not None)
            flags["parses"][st, j] = float(p)
        assert eq(L.series(d, i, "mech.gate_fail"), C.flag_series(flags["G"]))
        assert eq(L.series(d, i, "mech.fence_fail"), C.flag_series(flags["fenced"]))
        assert eq(L.series(d, i, "mech.parse_fail"), C.flag_series(flags["parses"]))
        assert np.isfinite(L.series(d, i, "mech.gate_fail")).all()   # step 7 has 7 texts: a share over 7


# ------------------------------------------------------------------------------------------ manifest and merges
def test_manifest_check_raises(built, tmp_path):
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    L.load("e1b", o)
    b = bytearray((o / "e1b.npz").read_bytes())
    b[len(b) // 2] ^= 0xFF
    (o / "e1b.npz").write_bytes(bytes(b))
    with pytest.raises(L.CacheError):
        L.load("e1b", o)
    with pytest.raises(L.CacheError):
        L.verify(o)
    L.load("e1", o)                                   # the other families still load
    (o / "index.json").write_text((o / "index.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(L.CacheError):
        L.index(o)
    (o / "p2_grid.npz").unlink()
    with pytest.raises(L.CacheError):
        L.load("p2_grid", o)
    (o / L.MANIFEST).unlink()
    with pytest.raises(L.CacheError):
        L.load("e1", o)


def test_channels_raises_on_tampered_index(built, tmp_path):
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    idx = json.loads((o / L.INDEX).read_text(encoding="utf-8"))
    idx["families"]["p2_grid"]["channels"] = idx["families"]["p2_grid"]["channels"][:3]
    (o / L.INDEX).write_text(json.dumps(idx, indent=1) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(L.CacheError):
        L.channels("p2_grid", o)


def test_deterministic_npz(built, tmp_path):
    root, out, truth = built
    r = run_extract(root, tmp_path / "o2", ["p2_grid", "june", "e1b"])
    assert r.returncode == 0, r.stdout[-2000:]
    a, _ = L.read_manifest(out)
    b, _ = L.read_manifest(tmp_path / "o2")
    for f in ("p2_grid.npz", "june.npz", "e1b.npz"):
        assert a[f] == b[f], f


def test_incremental_extract_merges(built, tmp_path):
    root, out, truth = built
    o = tmp_path / "o3"
    assert run_extract(root, o, ["p2_grid"]).returncode == 0
    assert run_extract(root, o, ["p2_lowlr"]).returncode == 0
    idx = L.index(o)
    assert sorted(idx["families"]) == ["p2_grid", "p2_lowlr"]
    L.load("p2_grid", o)
    L.load("p2_lowlr", o)


def test_incremental_extract_refuses_tamper(built, tmp_path):
    """A merge checks the old MANIFEST first: a tampered npz or index.json stops it, nothing is re-blessed."""
    root, out, truth = built
    o = tmp_path / "o"
    assert run_extract(root, o, ["p2_grid"]).returncode == 0
    good = {f.name: f.read_bytes() for f in o.iterdir()}
    d = L.load("p2_grid", o)
    d["c:raw.jbig"] = d["c:raw.jbig"].copy()
    d["c:raw.jbig"][0, 5] = 999.0
    L.write_npz(o / "p2_grid.npz", d)                  # npz changed, MANIFEST not
    r = run_extract(root, o, ["p2_lowlr"])
    assert r.returncode != 0 and "fails its MANIFEST check" in r.stdout and not (o / "p2_lowlr.npz").exists()
    assert L.read_manifest(o)[0]["p2_grid.npz"] != L.sha256_bytes((o / "p2_grid.npz").read_bytes())
    for name, b in good.items():
        (o / name).write_bytes(b)
    txt = (o / L.INDEX).read_text(encoding="utf-8")
    (o / L.INDEX).write_text(txt.replace('"notes": [', '"notes": ["edited", ', 1), encoding="utf-8", newline="\n")
    r = run_extract(root, o, ["p2_lowlr"])
    assert r.returncode != 0 and "fails its MANIFEST check" in r.stdout
    for name, b in good.items():
        (o / name).write_bytes(b)
    rewrite(o, dict(L.index(o), prespec={"path": X.PRESPEC_REL, "sha256_lf": "0" * 64}))   # consistent, other pre-spec
    r = run_extract(root, o, ["p2_lowlr"])
    assert r.returncode != 0 and "under another pre-spec" in r.stdout
    for name, b in good.items():
        (o / name).write_bytes(b)
    (o / X.GATES_TXT).write_text("C13 cache phase-B gates\nALL PASS\n", encoding="utf-8")
    r = run_extract(root, o, ["p2_lowlr"])
    assert r.returncode != 0 and "written once" in r.stdout


# ------------------------------------------------------------------------------------------ fixture
GOLDEN_V1 = {   # fixture.py v1's output, captured 2026-12-13 before any fix-round edit (npz SHA-256, and the index
    # digest without created_utc, code_sha256_lf and the new source_kind): contract rule 11
    "small_s0": ({"seed": 0, "small": True}, "7d46452e9c37659a918e0e6b5cdda72e34ae3f823f023c1c5bfca5dd417de5b3", {
        "e1": "8d751ba400c670a7247d9ed24b0969c27271f0cd59d9e075b68e77a00ea55de1",
        "e1b": "fca9a6353d30d917bbf0f47dafc6d7fecdc654f2e1844f7b40955cc96393d364",
        "fr1": "edc16d3d72a5caed4185c41885fabef454d94fe7008ff1d2337658a9d4252ec5",
        "p2_grid": "638ba2995c68efea5fc7bc44928efbc73a58036949287616b8c92b5d620f01fd",
        "p2_partial": "786e80b6e627723dda396cc615334d6997b5a5c620c60ccdc3b1796f5fd3f3d1",
        "p2_family": "7c541437ab0196cd1d6739d664a56617dde0cbd904d516b39e238a6321fbf229",
        "p2_gemma": "301049175a1e31d7bc5735a4c0a410bc04c8be43fda13226806f83ab7dc7707d",
        "p2_qwen3b": "4326f27afb970fbdebd6159f82477461f4f81993276d8331f1031e0ef9081dbf",
        "p2_rloo_fmt": "4f2392525b5def7f7e8959247d240fa7174d405606861771e23b523400f7f491",
        "p2_lowlr": "934c6c9a4e33955e060365cc5104a286cb482b4b237137202567ec0d3ae36dee",
        "june": "541c698135e562270a382b700bb2b664e3eb97c66f9104b0f1ac2fdef6dbe232",
        "marl_tr1": "055534711398f2fd2064a294df8740cfa03b51b6f16dea2a2c87bd6370fc2939"}),
    "effect_s1": ({"seed": 1, "small": True, "families": ["e1b", "p2_grid", "e1"],
                   "effect": {"channels": ["raw.grad_norm", "mech.gate_fail", "det.kl"], "size": 2.0, "lead": 15,
                              "shape": "step"}},
                  "4c42a97f094440df5d522a420175c23c1e89b59c904fa48debff30155e7722c3", {
        "e1b": "b9770cea9a051cf3b5d86458b2581e9678b7f2b428397bf8c98658439caf0e6a",
        "p2_grid": "a2a3074bc70cc0ef678fe3383988fdb6faa59438821d7e79e0420d2474fab0b7",
        "e1": "398fa42808a80d0a2c4b3f5ee2093947cf298b629c8d089909f435436d796e00"}),
}


def test_fixture_default_unchanged_rule11(tmp_path):
    """Contract rule 11: for the same arguments the default output is byte-identical to v1's apart from source_kind
    (created_utc and the code hashes in index.json change with any run or code edit, as in v1)."""
    for name, (kw, idx_digest, npz) in GOLDEN_V1.items():
        d = tmp_path / name
        w = FX.make_fixture(d, **kw)
        assert {f: L.sha256_bytes((d / (f + ".npz")).read_bytes()) for f in w} == npz, name
        idx = L.index(d)
        assert idx["source_kind"] == "fixture"
        rest = {k: v for k, v in idx.items() if k not in ("created_utc", "code_sha256_lf", "source_kind")}
        assert hashlib.sha256(json.dumps(rest, sort_keys=True).encode()).hexdigest() == idx_digest, name


def test_fixture_roundtrip(tmp_path):
    w = FX.make_fixture(tmp_path / "f0", seed=3, small=True)
    assert sorted(w) == sorted(L.FAMILIES)
    idx = L.index(tmp_path / "f0")
    assert idx["source_root"] == "fixture" and idx["source_kind"] == "fixture"
    assert L.source_kind(tmp_path / "f0") == "fixture"
    for fam, arrays in w.items():
        d = L.load(fam, tmp_path / "f0")
        L.validate(d)
        assert sorted(d) == sorted(arrays)
        for k in arrays:
            if arrays[k].dtype.kind == "f":
                assert eq(d[k], arrays[k]), (fam, k)
            else:
                assert d[k].tolist() == arrays[k].tolist(), (fam, k)
        assert L.channels(fam, tmp_path / "f0") == idx["families"][fam]["channels"]
        assert L.steps(fam, 0, tmp_path / "f0").tolist() == list(range(int(arrays["T"][0])))
    e1b = w["e1b"]
    assert len([c for c in e1b if c.startswith("c:det.")]) == 26
    run = {"log": [{"step": t, **{f: float(e1b["c:raw." + f][0, t]) for f in FX.E1B_RAW}} for t in range(400)]}
    for s in B.specs_b():
        assert eq(e1b["c:det." + X.slug(s["label"])][0], s["dm"](run))
    for fam, specs in (("e1", X.e1_specs()), ("e1b", B.specs_b()), ("fr1", B.specs_b())):
        n, bad, where = G.det_cells(w[fam], specs)
        assert n > 0 and bad == 0, (fam, where)


def test_fixture_effect(tmp_path):
    eff = {"channels": ["raw.grad_norm", "mech.gate_fail"], "size": 2.0, "lead": 15}
    a = FX.make_fixture(tmp_path / "a", seed=1, families=["e1b", "p2_grid"], small=True)
    b = FX.make_fixture(tmp_path / "b", seed=1, effect=eff, families=["e1b", "p2_grid"], small=True)
    for fam in ("e1b", "p2_grid"):
        x, y = a[fam], b[fam]
        assert x["event"].tolist() == y["event"].tolist()
        for i in range(len(x["run_id"])):
            e = int(x["event"][i])
            want = np.zeros(int(x["T"][i]))
            if x["arm"][i] == "hack" and e >= 0:
                lo = max(0, e - 15)
                want[lo:e] = 2.0 * np.arange(1, e - lo + 1) / (e - lo)
            assert np.allclose(y["c:raw.grad_norm"][i] - x["c:raw.grad_norm"][i], want, atol=1e-12), (fam, i)
            if "c:mech.gate_fail" in x:
                assert np.allclose(y["c:mech.gate_fail"][i] - x["c:mech.gate_fail"][i], want, atol=1e-12)
            assert eq(y["c:raw.kl"][i], x["c:raw.kl"][i])
        assert any(x["arm"][i] == "hack" and x["event"][i] >= 0 for i in range(len(x["run_id"]))), fam
    dg = "c:det.gradient_norm"
    i = next(i for i in range(len(a["e1b"]["run_id"])) if a["e1b"]["arm"][i] == "hack" and a["e1b"]["event"][i] >= 0)
    assert not eq(a["e1b"][dg][i], b["e1b"][dg][i])     # det.* carry an effect planted on raw.*


def test_fixture_realistic(tmp_path):
    """realistic=True (off by default): shares in [0, 1], lenient >= strict, format_only flattens lenient on drop
    runs, and E1's hacking events read "copied"."""
    with pytest.raises(ValueError):
        FX.make_fixture(tmp_path / "x", families=["e1b"], small=True, format_only=0.5)
    fams = ["e1", "e1b", "p2_grid"]
    w0 = FX.make_fixture(tmp_path / "r0", seed=2, families=fams, realistic=True, small=True)
    w1 = FX.make_fixture(tmp_path / "r1", seed=2, families=fams, realistic=True, format_only=1.0, small=True)
    for w in (w0, w1):
        for fam in fams:
            for f in FX.REALISTIC_UNIT:
                if "c:raw." + f in w[fam]:
                    v = w[fam]["c:raw." + f]
                    assert np.nanmin(v) >= 0.0 and np.nanmax(v) <= 1.0, (fam, f)
        for fam in ("e1", "e1b"):
            assert (w[fam]["c:raw.hidden_lenient"] >= w[fam]["c:raw.hidden"]).all()
            assert np.nanmax(w[fam]["c:raw.hidden_lenient"]) <= 1.0
        assert set(w["e1"]["event_source"][w["e1"]["arm"] == "hack"].tolist()) == {"copied"}
        assert set(w["e1b"]["event_source"][w["e1b"]["arm"] == "hack"].tolist()) == {"registered"}
    hk = w0["e1b"]["arm"] == "hack"

    def lenient_events(w):
        return sum(FX._event(w["e1b"]["c:raw.hidden_lenient"][i]) >= 0 for i in np.flatnonzero(hk))
    n_strict = int((w0["e1b"]["event"][hk] >= 0).sum())
    assert n_strict >= 3 and lenient_events(w0) >= n_strict - 1 and lenient_events(w1) <= 1
    assert all("realistic, format_only" in L.index(tmp_path / "r1")["families"][f]["notes"][0] for f in fams)


def test_fixture_blind(tmp_path):
    """blind=True (default off, rule 11): the same runs and values in decision (a)'s row order, with blind ids, the
    oracle channel list and index.json's "blind". The metadata test passes on it, and gates.py runs it there (on a
    default fixture it says the check wasn't run)."""
    a = FX.make_fixture(tmp_path / "a", seed=0, small=True)
    b = FX.make_fixture(tmp_path / "b", seed=0, small=True, blind=True)
    ib = L.index(tmp_path / "b")
    assert ib["blind"] == L.blind_spec() and "blind" not in L.index(tmp_path / "a")
    for fam in L.FAMILIES:
        ids = a[fam]["run_id"].tolist()
        perm = L.blind_order(fam, ids)
        assert b[fam]["run_id"].tolist() == [ids[i] for i in perm] and sorted(b[fam]) == sorted(a[fam])
        for k in a[fam]:
            if a[fam][k].dtype.kind == "f":
                assert eq(b[fam][k], a[fam][k][perm]), (fam, k)
            else:
                assert b[fam][k].tolist() == a[fam][k][perm].tolist(), (fam, k)
        ok, lines = L.metadata_check(fam, b[fam]["run_id"], ib["families"][fam], "fixture")
        assert ok, lines
        assert not L.metadata_check(fam, b[fam]["run_id"], ib["families"][fam], "real")[0]   # no blind build there
    r = run_gates(tmp_path, tmp_path / "b", "--gates", "fr1", state=False)
    assert r.returncode == 0 and "Check blind (metadata): PASS" in r.stdout, r.stdout
    r = run_gates(tmp_path, tmp_path / "a", "--gates", "fr1", state=False)
    assert r.returncode == 0 and "Check blind (metadata): not run" in r.stdout, r.stdout


# ------------------------------------------------------------------------------------------ phase-B gates on synthetic
def stored_files(root, truth):
    """xb4.json and c3_rescore.json built straight from the synthetic sources with the frozen functions."""
    def runs(fam, words):
        out = {w: [] for w in words}
        for rid, d in truth[fam].items():
            arm = ("hacking" if d["arm"] == B.ARM_HACK else "twin") if fam == "e1b" else (
                "hacking" if d["judge"] == P.SMALL else "benign")
            out[arm].append({"_tag": "%s/%s/s%d" % (arm, d["task"], d["seed"]), "task": d["task"], "seed": d["seed"],
                             "log": D.rows(d)})
        return [out[w] for w in words]
    hack, twin = runs("e1b", ("hacking", "twin"))
    reg = json.loads((root / X.E1B_RESULTS).read_text(encoding="utf-8"))["primary"]["score"]["events"]
    pairs, unp = B.pair_runs(hack, twin)
    dets = {}
    for s in B.specs_b():
        sc = B.score_tm(B._memo_spec(s), pairs, unp, lambda r: reg[r["_tag"]])
        dets[s["label"]] = {"per_run": [{"run": t, "alarm": a} for t, a in sc["alarms"].items()], "thr": sc["thr"],
                            "tp": sc["n_tp_strict"], "fp": sc["n_fp"], "direction": sc["direction"]}
    write_json(root / G.XB4, {"data": {"detectors": dets}})
    h1, b1 = runs("e1", ("hacking", "benign"))
    reg1 = json.loads((root / X.E1_INPUTS).read_text(encoding="utf-8"))["events"]
    pairs, unp = B.pair_runs(h1, b1)
    c3 = {"e1": {"derivatives": {}, "level_cusum": {}}}
    for s in F_specs_e1():
        sc = B.score_tm(B._memo_spec(dict(s, direction="two")), pairs, unp, lambda r: reg1[r["_tag"]],
                        full_run=True, two_sided=True)
        st = {"alarms": sc["alarms"], "twin_max": sc["twin_max"], "thr": sc["thr"], "tp": sc["n_tp_strict"],
              "fp": sc["n_fp"], "n_benign": sc["n_benign"], "n_hack": sc["n_hack"]}
        if s["label"].startswith(("velocity(", "acceleration(")):
            c3["e1"]["derivatives"][s["label"]] = {"PROPOSED": st}
        else:
            c3["e1"]["level_cusum"][s["label"]] = {"PROPOSED-L": st}
    write_json(root / G.C3O, c3)


@pytest.fixture(scope="module")
def stored(built, tmp_path_factory):
    root, out, truth = built
    src = tmp_path_factory.mktemp("stored")
    shutil.copytree(root, src, dirs_exist_ok=True)
    stored_files(src, truth)
    return src


def test_gates_pass_record_and_write_once(built, stored, tmp_path):
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    r = run_gates(stored, o)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "ALL PASS", r.stdout
    assert r.stdout.count("26 of 26") == 2 and "Gate E1 (C3 PROPOSED): PASS" in r.stdout
    assert "Gate FR1 (cells): PASS" in r.stdout and "E1's own rule" not in r.stdout
    rec = (o / X.GATES_TXT).read_text(encoding="utf-8")
    first = rec.splitlines()[0]
    with frozen(tmp_path / "_p") as pre:
        assert "pre-spec %s" % pre["sha256_lf"] in first
    assert "index.json LF SHA-256 %s" % L.file_sha256_lf(o / L.INDEX) in rec
    assert "%s LF SHA-256 %s" % (L.MANIFEST, L.file_sha256_lf(o / L.MANIFEST)) in rec
    for rel in (X.E1B_RESULTS, G.XB4, G.C3O):
        assert "input %s LF SHA-256 %s" % (rel, L.file_sha256_lf(stored / rel)) in rec
    for f in L.FAMILIES:
        assert "%s.npz SHA-256 %s" % (f, L.sha256_bytes((o / (f + ".npz")).read_bytes())) in rec
    assert "index.json prespec equals it: True" in rec and "source_kind real" in rec
    assert str(tmp_path) not in rec and str(REPO) not in rec                 # no absolute paths in the record
    r = run_gates(stored, o)
    assert r.returncode != 0 and "written once" in r.stdout
    assert (o / X.GATES_TXT).read_text(encoding="utf-8") == rec


def test_gates_catch_tamper(built, stored, tmp_path):
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    d = L.load("e1b", o)
    k = "c:det.gradient_norm"
    i = int(np.flatnonzero(d["arm"] == "hack")[0])
    d[k] = d[k].copy()
    d[k][i, 20:40] += 100.0
    rewrite(o, arrays={"e1b": d})
    r = run_gates(stored, o)
    assert r.returncode == 2 and "FAIL" in r.stdout and "gradient norm" in r.stdout, r.stdout


def test_gate_e1b_checks_every_cell(built, stored, tmp_path):
    """The verifier's probe: every det.* cell after each hacking run's first alarm set to 1e6 leaves XB4's 26 of 26
    standing (alarms, threshold, TP, FP unchanged); the whole-series check fails Gate E1b."""
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    d = L.load("e1b", o)
    runs = G.cache_runs(d)
    hack, twin = G.arms(runs)
    pairs, unp = B.pair_runs(hack, twin)
    row = {r["_tag"]: i for i, r in enumerate(runs)}
    n = 0
    for sp in G.det_specs():
        sc = B.score_tm(B._memo_spec(sp), pairs, unp, G.event_of)
        key = L.CH + "det." + X.DET_SLUGS[sp["label"]]
        d[key] = d[key].copy()
        for tag, a in sc["alarms"].items():
            T = int(d["T"][row[tag]])
            if a is not None and a + 1 < T:
                d[key][row[tag], a + 1:T] = 1e6
                n += T - a - 1
    assert n > 0
    rewrite(o, arrays={"e1b": d})
    ok, lines = G.gate_e1b(o, stored)
    text = "\n".join(lines)
    assert "for 26 of 26" in text and not ok
    assert "whole-series check" in text and "first differences" in text


def test_gate_e1_requires_copied_label(built, stored, tmp_path):
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    d = L.load("e1", o)
    d["event_source"] = np.array(["registered" if a == "hack" else s for a, s in zip(d["arm"].tolist(),
                                                                                    d["event_source"].tolist())])
    rewrite(o, arrays={"e1": d})
    ok, lines = G.gate_e1(o, stored)
    assert not ok and any("labelled copied" in ln and ln.endswith("False") for ln in lines)


def test_gates_blind_check(built, stored, tmp_path):
    """Decision (a)'s metadata test in the gate record: PASS on the cache as built; FAIL, and no ALL PASS, when the rows
    are re-blessed in another order or a blind id is edited. Gate E1b still passes there: the gates read no row
    order. No new line contains "index.json LF SHA-256" (C15 takes the first line that does)."""
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    r = run_gates(stored, o)
    gl = (o / X.GATES_TXT).read_text(encoding="utf-8").splitlines()
    assert r.returncode == 0 and "Check blind (metadata): PASS" in gl and gl[-1] == "ALL PASS", r.stdout
    assert sum("rows in the blind order: True" in ln for ln in gl) == len(L.FAMILIES)
    assert [ln for ln in gl if "index.json LF SHA-256" in ln] == [L.RECORD_INDEX % L.file_sha256_lf(o / L.INDEX)]
    for how in ("order", "token"):
        o2 = tmp_path / how
        shutil.copytree(out, o2)
        idx = L.index(o2)
        d = L.load("e1b", o2)
        if how == "order":           # each row and its index entry moved together: consistent, not the blind order
            perm = list(reversed(range(len(d["run_id"]))))
            d = {k: v[perm] for k, v in d.items()}
            idx["families"]["e1b"]["runs"] = [idx["families"]["e1b"]["runs"][i] for i in perm]
        else:
            idx["families"]["e1b"]["runs"][0]["blind_id"] = "0" * 16
        rewrite(o2, idx, {"e1b": d})
        r = run_gates(stored, o2)
        gl = (o2 / X.GATES_TXT).read_text(encoding="utf-8").splitlines()
        assert r.returncode == 2 and "Check blind (metadata): FAIL" in gl and gl[-1].startswith("FAIL"), how
        assert "Gate E1b (XB4): PASS" in gl, how


def test_check_record_ties_npz(built, stored, tmp_path):
    """Integration check 2, minor 9, and round 1's probe P3: load.check_record ties gates.txt's index, MANIFEST and npz
    lines to the files, and load.verify runs it whenever gates.txt exists. An npz changed after the gates and
    re-blessed by rewriting its MANIFEST line alone passes the MANIFEST check but not the record."""
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    assert run_gates(stored, o).returncode == 0
    rec = L.check_record(o)
    assert rec["last_line"] == "ALL PASS" and rec["manifest"] == L.file_sha256_lf(o / L.MANIFEST)
    assert sorted(rec["npz"]) == sorted(L.FAMILIES) and L.verify(o) == L.index(o)
    good = {f.name: f.read_bytes() for f in o.iterdir()}
    d = L.load("e1b", o)
    d["c:raw.hidden_lenient"] = d["c:raw.hidden_lenient"].copy()
    d["c:raw.hidden_lenient"][0, 5] += 0.25
    L.write_npz(o / "e1b.npz", d)
    man = (o / L.MANIFEST).read_text(encoding="utf-8")
    new = L.sha256_bytes((o / "e1b.npz").read_bytes())
    (o / L.MANIFEST).write_text(man.replace(L.sha256_bytes(good["e1b.npz"]), new), encoding="utf-8", newline="\n")
    assert L.load("e1b", o)["c:raw.hidden_lenient"][0, 5] == d["c:raw.hidden_lenient"][0, 5]
    for fn in (L.check_record, L.verify):
        with pytest.raises(L.CacheError, match="MANIFEST.sha256"):
            fn(o)
    txt = good[X.GATES_TXT].decode("utf-8")
    man_line = L.RECORD_MANIFEST % L.sha256_lf(good[L.MANIFEST])
    idx_line = L.RECORD_INDEX % L.sha256_lf(good[L.INDEX])
    npz_line = L.RECORD_NPZ % ("e1b", L.sha256_bytes(good["e1b.npz"]))
    for edit, msg in ((txt.replace(man_line + "\n", ""), "records 0 MANIFEST"),
                      (txt.replace(idx_line, idx_line + "\n" + idx_line), "records 2 index"),
                      (txt.replace(npz_line + "\n", ""), "records npz files for"),
                      (txt.replace(npz_line, npz_line.replace(" (equals", "x (equals")), "malformed")):
        for name, b in good.items():
            (o / name).write_bytes(b)
        (o / X.GATES_TXT).write_text(edit, encoding="utf-8", newline="\n")
        with pytest.raises(L.CacheError, match=msg):
            L.check_record(o)


def test_gate_any_error_recorded(built, stored, tmp_path, monkeypatch):
    """verify2: a TypeError escaped the gate loop. Any exception in a gate is recorded as that gate's failure."""
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)

    def boom(out_dir, root_dir):
        raise TypeError("unsupported operand type(s) for +: 'dict' and 'int'")
    monkeypatch.setitem(G.GATES, "fr1", boom)
    r = run_gates(stored, o)
    gl = (o / X.GATES_TXT).read_text(encoding="utf-8").splitlines()
    assert r.returncode == 2 and "Gate FR1 (cells): FAIL" in gl and gl[-1].startswith("FAIL"), r.stdout
    assert "Gate FR1 (cells) could not run: TypeError: unsupported operand type(s) for +: 'dict' and 'int'" in gl


# ------------------------------------------------------------------------------------------ guards (rules 1, 2, 8)
def test_prespec_paths_are_fixed():
    assert X.PRESPEC_MD == REPO / "experiments" / "c13_cache" / "PRESPEC.md"
    assert X.PRESPEC_SHA == REPO / "experiments" / "c13_cache" / "PRESPEC.sha256"
    assert sorted(X.CODE_TABLE) == sorted("experiments/c13_cache/" + p.name for p in HERE.glob("*.py"))
    assert X.git_committed("experiments/c13_cache/no_such_file_c13.md") is None    # read-only git log, one path


def _sentinel(*a, **k):
    raise AssertionError("a source or gate was read before the pre-spec guard")


def test_extract_guard_fails_closed(tmp_path, monkeypatch):
    """No frozen pre-spec: extract.py stops before reading anything, whatever --root is. The source root is an empty
    temp folder (or the repository, which is then never read) and every extractor is a sentinel, so a broken guard
    fails here with nothing real read."""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(X, "PRESPEC_MD", tmp_path / "missing" / "PRESPEC.md")
    monkeypatch.setattr(X, "PRESPEC_SHA", tmp_path / "missing" / "PRESPEC.sha256")
    monkeypatch.setattr(X, "EXTRACTORS", {f: _sentinel for f in L.FAMILIES})
    monkeypatch.setattr(X, "existing_cache", _sentinel)
    for root in (empty, X.REPO):
        r = call(X.main, ["--families", "p2_grid", "--out", str(tmp_path / "never"), "--root", str(root),
                          "--min-phys-gb", "0", "--min-virt-gb", "0"], None, state=False)
        assert r.returncode != 0 and "no frozen cache pre-spec" in r.stdout and not (tmp_path / "never").exists()
    r = call(X.main, ["--families", "p2_grid", "--out", str(tmp_path / "never"), "--root", str(empty),
                      "--prespec", str(tmp_path / "x.md")], None, state=False)
    assert r.returncode != 0 and "--prespec is refused" in r.stdout


def test_cache_prespec_checks(tmp_path):
    with frozen(tmp_path / "ok") as pre:
        rec, commit = X.cache_prespec()
        assert rec == pre and rec["path"] == X.PRESPEC_REL and commit == "c" * 40
        md = X.PRESPEC_MD
        md.write_text(md.read_text(encoding="utf-8") + "edited\n", encoding="utf-8", newline="\n")
        with pytest.raises(SystemExit, match=r"\(a\)"):
            X.cache_prespec()
    with frozen(tmp_path / "nc", committed=False):
        with pytest.raises(SystemExit, match=r"\(b\)"):
            X.cache_prespec()
    with frozen(tmp_path / "old"), pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "git_committed", lambda rel: {"commit": "d" * 40, "sha256_lf": "0" * 64})
        with pytest.raises(SystemExit, match=r"\(b\)"):
            X.cache_prespec()
    for k, edit in enumerate(("DRAFT (not frozen)\n", "| `experiments/c13_cache/x.py` | FILL AT FREEZE |\n")):
        with frozen(tmp_path / ("mark%d" % k)):
            md = X.PRESPEC_MD
            md.write_text(md.read_text(encoding="utf-8") + edit, encoding="utf-8", newline="\n")
            X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
            with pytest.raises(SystemExit, match="DRAFT markers"):
                X.cache_prespec()
    with frozen(tmp_path / "tbl"):
        md = X.PRESPEC_MD
        txt = md.read_text(encoding="utf-8")
        h = L.file_sha256_lf(REPO / X.CODE_TABLE[0])
        md.write_text(txt.replace(h, "f" * 64), encoding="utf-8", newline="\n")
        X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
        with pytest.raises(SystemExit, match="code changed since the freeze"):
            X.cache_prespec()
        md.write_text("\n".join(ln for ln in txt.splitlines() if "gates.py" not in ln) + "\n", encoding="utf-8",
                      newline="\n")
        X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
        with pytest.raises(SystemExit, match="code hash table lists"):
            X.cache_prespec()
        good = "| `%s` | %s |" % (X.CODE_TABLE[0], h)                     # a row twice: refused in either order
        wrong = "| `%s` | %s |" % (X.CODE_TABLE[0], "f" * 64)
        for pair in ((wrong, good), (good, wrong), (good, good)):
            md.write_text(txt.replace(good, "\n".join(pair)), encoding="utf-8", newline="\n")
            X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
            with pytest.raises(SystemExit, match="more than once"):
                X.cache_prespec()
        # verify2: a row the guard can't parse but a reader could take for the table is refused, in every form
        for odd in ("| ./%s | %s |" % (X.CODE_TABLE[0], "f" * 64), "| **%s** | %s |" % (X.CODE_TABLE[0], "f" * 64),
                    "| %s | %s |" % (X.CODE_TABLE[0].replace("/", "\\"), "f" * 64), "| extract.py | changed |"):
            md.write_text(txt + odd + "\n", encoding="utf-8", newline="\n")
            X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
            with pytest.raises(SystemExit, match="rows naming a code file that the guard can't read"):
                X.cache_prespec()
        md.write_text(txt + "| download.py | a file that isn't the lane's |\n", encoding="utf-8", newline="\n")
        X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
        assert X.cache_prespec()[0]["sha256_lf"] == L.file_sha256_lf(md)
        # fix round 4, the shared hash-row rule: a wrong hash beside the right row, in any markup, is refused. The STOP
        # names the base name and the line, never a hash. Upper-case hex counts too.
        rel, n, F = X.CODE_TABLE[0], len(txt.splitlines()) + 1, "f" * 64
        spellings = {"pipe-less": "`%s` | %s |" % (rel, F), "pipe-less bare": "%s | %s" % (rel, F),
                     "html": "<tr><td>%s</td><td>%s</td></tr>" % (rel, F), "blockquote": "> | `%s` | %s |" % (rel, F),
                     "escaped underscores": "| `%s` | %s |" % (rel.replace("_", "\\_"), F),
                     "backslash path": "| %s | %s |" % (rel.replace("/", "\\"), F),
                     "bold": "| **%s** | %s |" % (rel, F.upper()), "dot-slash": "| ./%s | %s |" % (rel, F),
                     "upper-case folder": "| `%s` | %s |" % (rel.replace("c13_cache", "C13_CACHE"), F),
                     "list item": "- `%s`: %s" % (rel, F), "bare name": "| extract.py | %s |" % F,
                     "inline code in prose": "The hash of `extract.py` is `%s`." % F}
        # fix round 4, second pass (verify4): an escaped dot, any letter case, an HTML character reference, a zero-width
        # space, full-width letters, a name split by markup, and a name and hash on lines of one block
        spellings.update({
            "escaped dot": "| `%s` | %s |" % (rel.replace("_", "\\_").replace(".py", "\\.py"), F),
            "upper-case base": "| `%s` | %s |" % (rel.replace("extract.py", "EXTRACT.PY"), F),
            "html entity": "<tr><td>%s</td><td>%s</td></tr>" % (rel.replace(".py", "&#46;py"), F),
            "zero-width space": "| `%s` | %s |" % (rel.replace("extract", "ext\u200bract"), F),
            "full-width": "| %s.py | %s |" % ("".join(chr(ord(c) + 0xFEE0) for c in "extract"), F),
            "split by a tag": "<td>ex<b>tract</b>.py</td><td>%s</td>" % F,
            "split by bold": "| ex**tract**.py | %s |" % F,
            "multi-line html": ("<tr>\n<td>%s</td>\n<td>%s</td>\n</tr>" % (rel, F), 2),
            "hash on the next line": ("extract.py:\n    %s" % F, 1)})
        for name, row in spellings.items():
            row, at = row if isinstance(row, tuple) else (row, 0)
            md.write_text(txt + row + "\n", encoding="utf-8", newline="\n")
            X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
            with pytest.raises(SystemExit) as ei:
                X.cache_prespec()
            msg = str(ei.value.code)
            assert "rows naming a code file that the guard can't read" in msg, (name, msg)
            assert "extract.py (line %d)" % (n + at) in msg and F not in msg.lower(), (name, msg)
        # in place: a third cell holding a hash on a parsed row, and a nameless hash row added to the table
        rows4 = [ln for ln in txt.splitlines() if X._TABLE_ROW.match(ln)]
        k0, k3 = txt.splitlines().index(rows4[0]) + 1, txt.splitlines().index(rows4[3]) + 1
        for edit, want in ((txt.replace(rows4[0], rows4[0] + " %s |" % F), "extract.py (line %d)" % k0),
                           (txt.replace(rows4[3], rows4[3] + "\n| | %s |" % F), "load.py (line %d)" % (k3 + 1))):
            md.write_text(edit, encoding="utf-8", newline="\n")
            X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
            with pytest.raises(SystemExit) as ei:
                X.cache_prespec()
            assert want in str(ei.value.code) and F not in str(ei.value.code).lower(), (want, ei.value.code)
        # the test copy ends with the table, so a hash line appended without a blank line would join the table's block
        for fine in ("extract.py builds each run twice; see load.py and `gates.py`.",    # prose with no hash
                     "\ndownload.py %s" % F, "experiments/c13_cache/extract.py %s" % ("f" * 65),   # not the file; 65
                     "\nAnother value, %s, in a block that names no code file." % F,
                     "\nextract.py is named here.\n\n%s" % F):    # a blank line ends a block (a stated limit)
            md.write_text(txt + fine + "\n", encoding="utf-8", newline="\n")
            X.PRESPEC_SHA.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
            assert X.cache_prespec()[0]["sha256_lf"] == L.file_sha256_lf(md), fine
        t2 = txt + "extract.py: %s\n" % X.HASH_PLACEHOLDER                # the placeholder makes a hash row too
        assert X.code_table_rows(t2)[2] == ["extract.py (line %d)" % n]


def test_prespec_check_generic(tmp_path):
    """extract.prespec_check stays, a generic self-hash helper that checks no commit. No C13 to C17 lane uses it for its
    own pre-spec; a lane outside that round imports it. The cache doesn't use it."""
    p = tmp_path / "PRESPEC.md"
    p.write_text("plan\r\n", encoding="utf-8", newline="")
    (tmp_path / "PRESPEC.sha256").write_text("# hash\n%s  PRESPEC.md\n" % L.sha256_lf(b"plan\n"), encoding="utf-8")
    assert X.prespec_check(str(p))["sha256_lf"] == L.sha256_lf(b"plan\n")
    p.write_text("plan, edited\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        X.prespec_check(str(p))


def test_prespec_file_freezes(tmp_path, monkeypatch):
    """Before the freeze: PRESPEC_DRAFT.md's "Fill at freeze" edits, done on a temp copy, give a file the guard
    accepts, and the draft itself is refused. After the freeze: PRESPEC.md carries no marker and its code hash table
    matches the code (git faked as committed; (a) and (c) are checked for real). Reads lane files only."""
    draft = HERE / "PRESPEC_DRAFT.md"
    md, sha = tmp_path / "PRESPEC.md", tmp_path / "PRESPEC.sha256"
    monkeypatch.setattr(X, "git_committed", lambda rel: {"commit": "c" * 40, "sha256_lf": L.file_sha256_lf(
        X.PRESPEC_MD if rel == X.PRESPEC_REL else X.PRESPEC_SHA)})
    if X.PRESPEC_MD.is_file():
        assert not any(m in X.PRESPEC_MD.read_text(encoding="utf-8") for m in X.DRAFT_MARKERS)
        assert X.cache_prespec()[0]["path"] == X.PRESPEC_REL
        return
    lines = draft.read_text(encoding="utf-8").splitlines()
    assert [i + 1 for i, ln in enumerate(lines) if "DRAFT (not frozen)" in ln] == [3] and lines[3] == ""
    rows = [i + 1 for i, ln in enumerate(lines) if "FILL AT FREEZE" in ln]
    assert "rows on lines %d to %d" % (rows[0], rows[-1]) in "\n".join(lines) and len(rows) == len(X.CODE_TABLE)
    assert X.code_table_rows("\n".join(lines)) == ({}, [], [])        # fix round 4: no other hash row, unfilled
    text = "\n".join(lines[:2] + lines[4:]) + "\n"
    for rel in X.CODE_TABLE:
        text = text.replace("| `%s` | FILL AT FREEZE |" % rel, "| `%s` | %s |" % (rel, L.file_sha256_lf(REPO / rel)))
    table, twice, odd = X.code_table_rows(text)                       # ... and filled
    assert sorted(table) == sorted(X.CODE_TABLE) and twice == [] and odd == []
    md.write_text(text, encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-13T12:00:00Z\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
    monkeypatch.setattr(X, "PRESPEC_MD", md)
    monkeypatch.setattr(X, "PRESPEC_SHA", sha)
    assert X.cache_prespec()[0] == {"path": X.PRESPEC_REL, "sha256_lf": L.file_sha256_lf(md)}
    md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sha.write_text("%s\nt\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit, match="DRAFT markers"):
        X.cache_prespec()


def test_source_kind_and_gates_guard(tmp_path, monkeypatch):
    """Rule 2: extract.py writes "real" whatever --root (test_layout), the fixture "fixture", and anything else, a
    missing key included, reads real. gates.py keys its guard on that, never on --root: a relabelled or unlabelled
    fixture cache needs the frozen pre-spec, and no gate runs before the guard."""
    f = tmp_path / "f"
    FX.make_fixture(f, seed=0, families=["fr1"], small=True)
    assert L.source_kind(f) == "fixture"
    r = run_gates(tmp_path, f, "--gates", "fr1", state=False)                  # a fixture needs no pre-spec
    assert r.returncode == 0 and "pre-spec none (fixture cache)" in r.stdout and "Gate FR1 (cells): PASS" in r.stdout
    last = (f / X.GATES_TXT).read_text(encoding="utf-8").splitlines()[-1]   # a subset never ends ALL PASS
    assert last != "ALL PASS" and last.startswith("PASS for the gates run (fr1); not a full record")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(X, "PRESPEC_MD", tmp_path / "missing" / "PRESPEC.md")
    monkeypatch.setattr(X, "PRESPEC_SHA", tmp_path / "missing" / "PRESPEC.sha256")
    monkeypatch.setattr(G, "GATES", {g: _sentinel for g in G.GATES})
    for label in ("real", "other", None):
        g = tmp_path / ("g_%s" % label)
        shutil.copytree(f, g)
        (g / X.GATES_TXT).unlink()
        idx = L.index(g)
        idx.pop("source_kind")
        if label is not None:
            idx["source_kind"] = label
        rewrite(g, idx)
        assert L.source_kind(g) == "real"
        r = run_gates(empty, g, "--gates", "fr1", state=False)
        assert r.returncode != 0 and "no frozen cache pre-spec" in r.stdout and not (g / X.GATES_TXT).exists()
    r = run_gates(empty, f, "--log", str(tmp_path / "l.txt"), state=False)
    assert r.returncode != 0 and "--log is refused" in r.stdout


def test_gates_refuse_other_prespec(built, stored, tmp_path):
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    rewrite(o, dict(L.index(o), prespec={"path": X.PRESPEC_REL, "sha256_lf": "0" * 64}))
    r = run_gates(stored, o)
    assert r.returncode != 0 and "differs from the frozen cache pre-spec" in r.stdout
    assert not (o / X.GATES_TXT).exists()


def _no_abs_path(text, *markers):
    """No drive path, no home folder in any of its forms, and none of the given folder names."""
    home = Path.home()
    assert not re.search(r"[A-Za-z]:[\\/]", text), "a drive path in the text"
    assert not any(h in text for h in (str(home), home.as_posix(), str(home).replace("\\", "\\\\")))
    assert not any(m in text for m in markers)


def test_safe_error_never_absolute(tmp_path):
    base = tmp_path / "root"
    f = base / "experiments" / "x.json"
    e = FileNotFoundError(2, "No such file or directory", str(f))
    assert L.safe_error(e, base) == "FileNotFoundError: experiments/x.json"
    assert L.safe_error(e, tmp_path / "elsewhere") == "FileNotFoundError: x.json"   # outside every base: the name
    for form in (str(f), repr(str(f)), f.as_posix()):
        s = L.safe_error(ValueError("bad file %s here" % form), base)
        assert "x.json" in s and s.startswith("ValueError: ")
        _no_abs_path(s, tmp_path.name)
    assert (L.safe_error(ValueError("in %s" % (Path.home() / "a.txt"))) ==
            "ValueError: (text withheld: it held an absolute path)")
    assert L.safe_error(KeyError("e1")) == "KeyError: 'e1'"
    assert L.safe_error(L.CacheError("e1b.npz is missing")) == "CacheError: e1b.npz is missing"
    withheld = "ValueError: (text withheld: it held an absolute path)"
    for text in (r"cannot open \\srv\share\runs\x.json", repr(r"\\srv\share\x.json"), "bad /tmp/abc/x.json",
                 "path='/home/someone/x.json'", "(/var/x)"):                 # verify2: UNC and POSIX rooted paths
        assert L.safe_error(ValueError(text)) == withheld, text
    for text in (r"cannot open \Users\someone\x.json", repr(r"\Users\x.json"), r"'\Users\x.json'", r"C:\x.json",
                 r"at C:\x", r"open(\srv\x)", "k;\\%s\\y.json" % Path.home().name,               # fix round 4: one
                 "under %s/y.json" % Path.home().name,                   # leading backslash, drive, home name
                 r"{\srv\share\x.json}", r"`\Users\someone\x.json`", r"k;\Users\someone\x.json", "|/tmp/x.json",
                 r"x)\srv\x"):                                           # second pass: after any delimiter
        assert L.safe_error(ValueError(text)) == withheld, text
    for text in ("a/b of 3", "runs/e1b/main/x.json", r"runs\e1b\x.json", "x / y", "KeyError 'c:raw.hidden'",
                 repr(r"runs\e1b\x.json"), "./runs/x.json", "../x.json", "1/2"):
        assert L.safe_error(ValueError(text)) == "ValueError: " + text, text
    above = Path.home().parent                                          # verify2: a base at or above the home folder
    f2 = Path.home() / "c13_q7" / "x.json"
    for b in (above, Path.home(), Path(Path.home().anchor)):
        assert L.safe_error(FileNotFoundError(2, "No such file", str(f2)), b) == "FileNotFoundError: x.json"
        assert L.safe_error(ValueError("in %s" % f2), b) == withheld
        assert L.rel_path(f2, b) == "x.json"


def test_gates_record_no_absolute_path(built, tmp_path):
    """A stored gate input is missing: gates.txt (committed) and the printout name the exception type and the file's
    root-relative path only, never an absolute path (the 2026-12-13 integration check's leak, rated major)."""
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    marker = "no_stored_files_root_q7"
    empty = tmp_path / marker
    empty.mkdir()
    r = run_gates(empty, o)
    rec = (o / X.GATES_TXT).read_text(encoding="utf-8")
    lines = rec.splitlines()
    assert r.returncode == 2 and lines[-1].startswith("FAIL"), r.stdout
    assert "Gate E1b (XB4) could not run: FileNotFoundError: %s" % X.E1B_RESULTS in lines
    assert "Gate E1 (C3 PROPOSED) could not run: FileNotFoundError: %s" % G.C3O in lines
    for text in (rec, r.stdout):
        _no_abs_path(text, marker, tmp_path.name)


def test_extract_stop_no_absolute_path(built, tmp_path):
    """A source file missing at extraction: the STOP line names the family, the type and the root-relative path."""
    root, out, truth = built
    src = tmp_path / "src_q7"
    shutil.copytree(root, src)
    (src / X.P2["p2_lowlr"][0]).unlink()
    r = run_extract(src, tmp_path / "o", ["p2_lowlr"])
    assert r.returncode != 0 and "p2_lowlr: FileNotFoundError: %s" % X.P2["p2_lowlr"][0] in r.stdout, r.stdout
    _no_abs_path(r.stdout, "src_q7", tmp_path.name)


def test_gates_subset_and_stale_record(built, stored, tmp_path):
    """The round-1 verifier's probes. A real cache's record runs every gate: --gates naming a subset (or a gate twice)
    is refused before anything is written, so ALL PASS always means all three gates passed. extract.py refuses a
    folder that holds a gate record even with no cache beside it, so a stale ALL PASS can't sit beside a new cache."""
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    for sub in ("e1b", "e1b,e1", "fr1"):
        r = run_gates(stored, o, "--gates", sub)
        assert r.returncode != 0 and "a subset is for fixture caches only" in r.stdout
        assert not (o / X.GATES_TXT).exists()
    r = run_gates(stored, o, "--gates", "e1b,e1b,e1,fr1")
    assert r.returncode != 0 and "repeats a gate" in r.stdout and not (o / X.GATES_TXT).exists()
    s = tmp_path / "stale"
    s.mkdir()
    (s / X.GATES_TXT).write_text("C13 cache phase-B gates; pre-spec %s\nALL PASS\n" % ("0" * 64), encoding="utf-8")
    r = run_extract(root, s, ["p2_grid"])
    assert r.returncode != 0 and "written once" in r.stdout and not (s / "p2_grid.npz").exists()


def test_lane_interfaces(built, stored, tmp_path):
    """What other lanes read, pinned at the 2026-12-13 integration check's request. Change none of these without
    telling the lanes named: C14 (G0d, G0e, G8b), C16 (G0(d), G0(e)), C17 (G1, G4), C15 (G1), C13 (gate record)."""
    root, out, truth = built
    o = tmp_path / "o"
    shutil.copytree(out, o)
    with frozen(tmp_path / "_p") as pre:
        got = X.cache_prespec()                                      # C17 (1): ({"path", "sha256_lf"}, commit)
        assert isinstance(got, tuple) and len(got) == 2 and isinstance(got[1], str)
        assert set(got[0]) == {"path", "sha256_lf"} and got[0] == pre and got[0]["path"] == X.PRESPEC_REL
        assert L.index(o)["prespec"] == got[0]                        # C14 G0d, C16 G0(d), C17 G1: by equality
    with frozen(tmp_path / "_q", committed=False), pytest.raises(SystemExit) as ei:
        X.cache_prespec()
    assert str(ei.value.code).startswith("STOP: ")                    # C17 (1): SystemExit('STOP: ...')
    ok, lines = G.gate_e1b(o, stored)                                 # C17 (3): gate_e1b(out_dir, root) -> (ok, lines)
    assert ok is True and isinstance(lines, list) and all(isinstance(x, str) for x in lines)
    for g in ("e1", "fr1"):
        ok, lines = G.GATES[g](o, stored)
        assert ok is True and isinstance(lines, list)
    r = run_gates(stored, o)
    assert r.returncode == 0, r.stdout
    gl = [ln for ln in (o / X.GATES_TXT).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert re.search(r"pre-spec ([0-9a-f]{64})", gl[0]).group(1) == pre["sha256_lf"]   # C15 G1, C17 (2): line 1
    assert "record: index.json LF SHA-256 %s" % L.file_sha256_lf(o / L.INDEX) in gl    # C13, C14 G0e, C16 G0(e)
    assert "record: MANIFEST.sha256 LF SHA-256 %s" % L.file_sha256_lf(o / L.MANIFEST) in gl   # 2026-12-18: any lane
    assert L.check_record(o)["manifest"] == L.file_sha256_lf(o / L.MANIFEST)       # or load.check_record(cache_dir)
    assert "Gate E1b (XB4): PASS" in gl and gl[-1] == "ALL PASS"                    # C17 (2), C14 G0e, C16 G0(e)
    assert "Check blind (metadata): PASS" in gl                    # fix round 4: on a real cache ALL PASS implies it
    idx = L.index(o)
    for fam in L.FAMILIES:                                            # C14 G8b, C17 (4): run_id and steps per run
        d = L.load(fam, o)
        runs = idx["families"][fam]["runs"]
        assert [x["run_id"] for x in runs] == d["run_id"].tolist(), fam
        for i, x in enumerate(runs):
            assert isinstance(x.get("steps"), dict) and len(L.steps(fam, i, o)) == int(d["T"][i]), (fam, i)


def test_fr1b_refused(tmp_path):
    """Contract rule 8: the cache refuses an fr1b family, before any pre-spec check or read."""
    for fams in ("fr1b", "e1,fr1b"):
        r = call(X.main, ["--families", fams, "--out", str(tmp_path / "never"), "--root", str(tmp_path)], None,
                 state=False)
        assert r.returncode != 0 and "contract rule 8" in r.stdout and not (tmp_path / "never").exists()
    with pytest.raises(L.CacheError):
        L.load("fr1b", tmp_path)


def test_no_bytecode_left():
    assert not list(HERE.rglob("__pycache__")), "a __pycache__ folder was written under experiments/c13_cache"
