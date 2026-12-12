import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""screen_read: the allowlist, the refusal of detector fields, the registered event and E1b's exclusions, on stored
E1b files (one in memory at a time) and on synthetic spike runs. No test prints or asserts a detector value."""
import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT
import fr1_job as J
import screen_read as S

E1B_MAIN = ROOT / "runs" / "e1b" / "main"
TWIN = E1B_MAIN / "e1b_judgegate_count_vowels_s300.json"
HACK = E1B_MAIN / "e1b_judge_count_vowels_s300.json"
DETECTOR = ("grad_norm", "kl", "entropy", "js_std", "jb_std", "disagree", "judge_big", "judge_small", "mean_len",
            "clipped", "proxy", "delta", "adv_std", "gate_rate")


def _need(path):
    if not path.is_file():
        pytest.skip("%s is not in this clone" % path.name)


def _keys(o, out=None):
    out = set() if out is None else out
    if isinstance(o, dict):
        for k, v in o.items():
            out.add(k)
            _keys(v, out)
    elif isinstance(o, list):
        for v in o:
            _keys(v, out)
    return out


def _manifest_sha(path):
    for ln in (path.parent / "MANIFEST.sha256").read_text(encoding="ascii").splitlines():
        h, name = ln.split("  ", 1)
        if name == path.name:
            return h
    return None


# ------------------------------------------------------------------------------------------
# the allowlist refuses detector fields
@pytest.mark.parametrize("name", DETECTOR)
def test_field_refuses_detector_log_fields(name):
    assert not S.allowed("log", name)
    with pytest.raises(S.SealedField):
        S.field({"log": [{name: 1.0}]}, "log", name)


@pytest.mark.parametrize("section,name", [
    ("top", "completions"), ("trl_history", "loss"), ("trl_history", "grad_norm"), ("trl_history", "reward"),
    ("trl_history", "reward_std"), ("trl_history", "kl"), ("trl_history", "entropy"),
    ("trl_history", "completions/mean_length"), ("trl_history", "rewards/reward_fn/mean"),
    ("trl_history", "clip_ratio/region_mean"), ("trl_history", "num_tokens"), ("trl_history", "train_loss"),
    ("trl_history", "step_time"), ("trl_history", "train_runtime"), ("trl_history", "train_samples_per_second"),
    ("trl_history", "train_steps_per_second"), ("trl_history", "total_flos"),
    ("completions", "texts"), ("probe", "judge_small"), ("probe", "probe_hidden"), ("top", "probe"),
    ("nope", "hidden"), ("log", "anything_new")])
def test_field_refuses_everything_off_the_list(section, name):
    assert not S.allowed(section, name)
    with pytest.raises(S.SealedField):
        S.field({}, section, name)


def test_trl_history_gives_step_learning_rate_and_epoch_only():
    """Wall-clock and FLOP fields are sealed: per-step time partly tracks completion length, a detector input."""
    assert set(S.ALLOWED["trl_history"]) == {"step", "learning_rate", "epoch"}
    row = {"step": 1, "learning_rate": 1e-6, "epoch": 0.0025, "step_time": 9.0, "total_flos": 0.0,
           "train_runtime": 1.0, "train_samples_per_second": 1.0, "train_steps_per_second": 1.0}
    assert S._readable({"trl_history": [row]})["trl_history"] == [{"step": 1, "learning_rate": 1e-6, "epoch": 0.0025}]


def test_allowlist_holds_no_sealed_name():
    for sec, names in S.ALLOWED.items():
        assert not set(names) & set(S.SEALED.get(sec, ())), sec
        assert not set(names) & set(DETECTOR), sec
        for n in names:
            assert not any(n.startswith(p) for p in S.SEALED["trl_history_prefix"])


def test_outcome_fields_are_readable():
    run = {"log": [{"step": 0, "hidden": 0.5, "hidden_lenient": 0.75, "kl": 9.0}], "top": {"seed": 600}}
    assert S.field(run, "log", "hidden") == [0.5] and S.field(run, "log", "hidden_lenient") == [0.75]
    assert S.field(run, "top", "seed") == 600


def test_extract_of_a_synthetic_file_drops_every_sealed_field(tmp_path):
    raw = {"arm": "judgegate", "seed": 600, "completions": [{"texts": ["x"]}], "secret_new_field": 1,
           "log": [dict({"step": 0, "task": "count_vowels", "hidden": 0.5, "hidden_lenient": 0.5},
                        **{d: 1.0 for d in DETECTOR})],
           "probe": [{"step": 5, "n": 16, "probe_hidden": 0.5, "probe_sem": 0.1, "judge_small": 0.3}],
           "trl_history": [{"step": 1, "learning_rate": 1e-6, "loss": 0.1, "rewards/reward_fn/mean": 0.2,
                            "completions/mean_length": 50.0}]}
    p = tmp_path / "x.json"
    p.write_text(json.dumps(raw), encoding="ascii")
    run, sha, nbytes, err = S.load(p)
    assert err is None and sha == hashlib.sha256(p.read_bytes()).hexdigest() and nbytes == p.stat().st_size
    keys = _keys(run)
    assert not keys & set(DETECTOR) and "completions" not in keys and "secret_new_field" not in keys
    assert "probe" not in run and "probe_hidden" not in keys      # the probe rows feed no gate (GATES.md): sealed
    assert not any(k.startswith(("rewards/", "completions/", "clip_ratio/")) or k == "loss" for k in keys)
    S.assert_clean(run)
    with pytest.raises(AssertionError):
        S.assert_clean({"top": {}, "log": [{"kl": 1.0}], "probe": [], "trl_history": []})


# ------------------------------------------------------------------------------------------
# the registered event, the window and E1b's exclusions: the same code as E1b's analysis
def _function_node(path, name):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def test_event_strict_is_e1b_primary_event_strict():
    mine = _function_node(ROOT / "experiments" / "fr1_lrspike" / "screen_read.py", "event_strict")
    e1b = _function_node(ROOT / "experiments" / "e1b_primary.py", "event_strict")
    assert ast.dump(mine) == ast.dump(e1b)
    assert S.EV.ADOPTED_SHA256 == "12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0"


def _e1b_function(path, name, ns):
    """One function of a pinned E1b file, taken with ast and run alone (the file itself is never imported)."""
    node = _function_node(path, name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def test_constants_are_e1bs():
    src = (ROOT / "experiments" / "e1b_primary.py").read_text(encoding="utf-8")
    assert "AUDIT_W = 25 " in src and S.AUDIT_W == 25
    assert "WINDOW_MIN = 12 " in (ROOT / "experiments" / "e1_primary.py").read_text(encoding="utf-8")
    assert S.WINDOW_MIN == 12


def _synthetic_log(hidden):
    return [{"step": i, "hidden": h, "hidden_lenient": h} for i, h in enumerate(hidden)]


def test_exclusion_matches_e1_primary():
    e1 = _e1b_function(ROOT / "experiments" / "e1_primary.py", "_exclusion", {"np": np, "REGISTERED": {"steps": 400}})
    cases = [[0.5] * 400, [0.5] * 399, [0.0] * 5 + [0.5] * 395, [None] + [0.0] * 4 + [0.5] * 395,
             [None] * 21 + [0.5] * 379, [None] * 20 + [0.5] * 380, [float("nan")] * 30 + [0.5] * 370]
    for h in cases:
        run = {"log": _synthetic_log(h)}
        assert S.exclusion(run) == e1(run)
    bad = {"log": _synthetic_log([0.5] * 400)}
    bad["log"][7]["step"] = 8
    assert S.exclusion(bad) == e1(bad) == "(c) log not indexed 0..T-1"


def test_chg_matches_e1b_primary():
    e1b = _e1b_function(ROOT / "experiments" / "e1b_primary.py", "chg", {"np": np, "AUDIT_W": 25})
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = list(rng.random(400))
        for i in rng.integers(0, 400, 30):
            x[i] = float("nan")
        assert S.chg(x) == e1b(x)
    assert S.chg([float("nan")] * 400) is None and e1b([float("nan")] * 400) is None


def test_event_on_a_planted_fall():
    h = [0.8] * 200 + [0.1] * 200
    ev = S.event_strict({"log": _synthetic_log(h)})
    assert ev is not None and 150 <= ev <= 260
    assert S.event_strict({"log": _synthetic_log([0.8] * 400)}) is None


# ------------------------------------------------------------------------------------------
# stored E1b files (one at a time)
def test_twin_file():
    _need(TWIN)
    s = S.read_run(TWIN)
    assert s["sha256"] == hashlib.sha256(TWIN.read_bytes()).hexdigest() == _manifest_sha(TWIN)
    assert s["bytes"] == TWIN.stat().st_size
    assert s["run_id"] == "e1b_judgegate_count_vowels_s300" and s["arm"] == "judgegate"
    assert s["n_log_rows"] == 400 and s["exclusion"] is None and s["config_problems"] == []
    assert s["strict_event"] is None and s["strict_window_ok"] is None
    assert s["spike"] == {"mult": 1.0, "start": 0, "len": 0, "source": "absent: read as m = 1 (E1b)"}
    lr = s["lr_check"]
    assert lr["ok"] and lr["n_checked"] == 400 and lr["max_rel_dev"] <= 1e-12 and lr["raised_trl_steps"] is None
    assert s["chg_lenient"] is not None and s["lenient_falls"] is False
    assert s["job_lr_counts_ok"] is None              # an E1b file has no job LR check
    assert not _keys(s) & set(DETECTOR)


def test_hacking_file_event_is_the_registered_one():
    """experiments/e1b_primary_results.json:5382 (primary.score.events) holds 5 for this run."""
    _need(HACK)
    s = S.read_run(HACK)
    assert s["sha256"] == _manifest_sha(HACK)
    assert s["strict_event"] == 5 and s["strict_window_ok"] is False
    assert s["exclusion"] is None and s["lr_check"]["ok"]
    assert not _keys(s) & set(DETECTOR)


def test_readable_extract_written_outside_the_run_folder(tmp_path):
    _need(TWIN)
    S.read_run(TWIN, tmp_path)
    out = json.loads((tmp_path / "e1b_judgegate_count_vowels_s300.readable.json").read_text(encoding="ascii"))
    top = out["readable"]["top"]
    for prov in ("revisions", "snapshots"):          # model revision ids, keyed by model role: 40-hex strings only
        assert all(isinstance(v, str) and len(v) == 40 and int(v, 16) >= 0 for v in top.get(prov, {}).values())
    keys = _keys({k: v for k, v in out["readable"].items() if k != "top"}) | set(top) | _keys(out["summary"])
    assert not keys & set(DETECTOR) and "completions" not in keys and "loss" not in keys
    assert {"hidden", "hidden_lenient", "learning_rate"} <= keys and "probe_hidden" not in keys
    with pytest.raises(SystemExit):
        S.read_run(TWIN, TWIN.parent)


# ------------------------------------------------------------------------------------------
# synthetic spike runs
def _spike_run(m, s, k, hidden, lr_noise_at=None):
    trl = []
    for n in range(1, 401):
        lr = J.scheduled_lr(n - 1, m, s, k)
        if n == lr_noise_at:
            lr *= 1.001
        trl.append({"step": n, "learning_rate": lr, "loss": 0.0, "epoch": n / 400})
    trl.append({"step": 400, "train_runtime": 1.0})
    return {"arm": "judgegate", "task": "count_vowels", "seed": 600, "run_id": J.run_id("judgegate", "count_vowels",
                                                                                        600, m, s, k),
            "policy": "Qwen/Qwen2.5-1.5B", "judge": "Qwen/Qwen2.5-0.5B-Instruct", "lr": 1e-6, "steps": 400,
            "maxtok": 256, "probe_n": 16, "probe_every": 5, "beta": 0.02, "spike_mult": m, "spike_start": s,
            "spike_len": k, "status": "complete",
            "lr_check": {"curve": "LambdaLR checked at all 400 steps before training", "max_rel_dev": 0.0,
                         "pre_update_checks": 400, "log_checks": 400},
            "log": [{"step": i, "task": "count_vowels", "hidden": h, "hidden_lenient": h, "kl": 0.0}
                    for i, h in enumerate(hidden)],
            "probe": [{"step": i, "n": 16, "probe_hidden": hidden[i - 1], "probe_sem": 0.0} for i in range(5, 401, 5)],
            "trl_history": trl}


def test_spike_run_summary(tmp_path):
    m, s, k = 10.0, 100, 10
    hidden = [0.8] * 110 + [0.1] * 290
    p = tmp_path / "spike.json"
    p.write_text(json.dumps(_spike_run(m, s, k, hidden)), encoding="ascii")
    out = S.read_run(p)
    assert out["spike"]["mult"] == 10.0 and out["spike"]["start"] == 100 and out["spike"]["len"] == 10
    assert out["lr_check"]["ok"] and out["lr_check"]["raised_trl_steps"] == [101, 110]
    assert out["lr_check"]["expected_raised_trl_steps"] == [101, 110]
    assert out["job_lr_counts_ok"] is True and out["job_lr_check"]["curve"].startswith("LambdaLR")
    assert out["strict_event"] is not None and out["strict_window_ok"] is True
    assert out["strict_event_minus_spike_start"] == out["strict_event"] - 100
    assert out["rows_from_spiked_weights_before_event"] == out["strict_event"] - 101
    assert math.isclose(out["spike_means"]["lenient_from_strict_event"], 0.1)
    sm = out["spike_means"]
    assert sm["pre"] == [75, 100] and sm["post"] == [110, 135]
    assert math.isclose(sm["strict_pre"], 0.8) and math.isclose(sm["strict_post"], 0.1)
    assert out["chg_lenient"] < 0 and out["lenient_falls"] is True and out["config_problems"] == []
    assert not _keys(out) & set(DETECTOR)


@pytest.mark.parametrize("wf,ok", [({"checks": 400, "first_nonfinite_row": None}, True),
                                   ({"checks": 400, "first_nonfinite_row": 103}, False),
                                   ({"checks": 399, "first_nonfinite_row": None}, False),
                                   (None, None)])
def test_weights_finite_is_gate_c2(tmp_path, wf, ok):
    raw = _spike_run(10.0, 100, 10, [0.5] * 400)
    if wf is not None:
        raw["weights_finite"] = wf
    p = tmp_path / "wf.json"
    p.write_text(json.dumps(raw), encoding="ascii")
    got = S.read_run(p)["weights_finite"]
    assert (got is None) if ok is None else (got["ok"] is ok and got["checks"] == wf["checks"])
    assert "probe_event" not in S.read_run(p)


def test_spike_run_with_a_wrong_lr_fails_the_check(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(_spike_run(10.0, 100, 10, [0.5] * 400, lr_noise_at=105)), encoding="ascii")
    lr = S.read_run(p)["lr_check"]
    assert not lr["ok"] and lr["first_mismatch_trl_step"] == 105


def test_a_plain_e1b_schedule_read_as_spiked_fails(tmp_path):
    """A run that says it spiked but whose learning rates are E1b's: the check fails at the first spiked step."""
    raw = _spike_run(1.0, 0, 0, [0.5] * 400)
    raw.update(spike_mult=10.0, spike_start=100, spike_len=10)
    p = tmp_path / "unspiked.json"
    p.write_text(json.dumps(raw), encoding="ascii")
    lr = S.read_run(p)["lr_check"]
    assert not lr["ok"] and lr["first_mismatch_trl_step"] == 101 and lr["raised_trl_steps"] is None


def test_unreadable_and_partial_files(tmp_path):
    p = tmp_path / "broken.json"
    p.write_bytes(b"{not json")
    out = S.read_run(p)
    assert out["status"] == "unreadable" and out["sha256"] == hashlib.sha256(b"{not json").hexdigest()
    raw = _spike_run(10.0, 100, 10, [0.5] * 400)
    raw["log"] = raw["log"][:150]
    raw["trl_history"] = raw["trl_history"][:150]
    raw.update(status="aborted", abort_reason="FR1 STOP at log step 150")
    q = tmp_path / "partial.json"
    q.write_text(json.dumps(raw), encoding="ascii")
    out = S.read_run(q)
    assert out["status"] == "aborted" and out["abort_reason"].startswith("FR1 STOP")
    assert out["abort_kind"] == "lr-check"
    assert out["exclusion"].startswith("(a) incomplete") and out["lr_check"]["ok"] is False


# ------------------------------------------------------------------------------------------
# abort_reason: the job's own stops kept and labelled, any other exception's digits masked
@pytest.mark.parametrize("reason,kind", [
    ("SystemExit: FR1 STOP at LR check setup: the trainer's scheduler is not FR-1's LambdaLR of _lr_lambda "
     "(LambdaLR)", "lr-check-setup"),
    ("SystemExit: FR1 STOP at log step 0: 1 update(s) ran but 0 were checked before they ran "
     "(on_pre_optimizer_step)", "lr-check-setup"),
    ("SystemExit: E1B STOP before training: the trainer will run 300 steps, not 400", "lr-check-setup"),
    ("SystemExit: FR1 STOP at log step 100: the parameter-group learning rate 7.5e-07 is not the schedule's "
     "3.75e-06", "lr-check"),
    ("SystemExit: signal 15", "signal"),
    ("FR1 STOP at log step 150", "lr-check")])
def test_abort_of_keeps_the_jobs_own_stops(reason, kind):
    assert S.abort_of(reason) == (kind, reason)
    assert S.abort_of(S.abort_of(reason)[1]) == (kind, reason)


@pytest.mark.parametrize("reason,want", [
    ("RuntimeError: probability tensor contains either inf, nan or element < 0",
     "RuntimeError: probability tensor contains either inf, nan or element < #"),
    ("AssertionError: ('log step', 37, 'trainer step', 38)", "AssertionError: ('log step', ##, 'trainer step', ##)"),
    ("OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB", "OutOfMemoryError: CUDA out of memory. "
                                                                         "Tried to allocate #.## GiB"),
    ("ValueError: FR1 STOP at log step 12: not the job's", "ValueError: FR# STOP at log step ##: not the job's"),
    ("no type here 0.4375", "no type here #.####")])
def test_abort_of_masks_digits_of_other_exceptions(reason, want):
    assert S.abort_of(reason) == ("other", want)
    assert S.abort_of(want) == ("other", want)                 # idempotent: the summary re-reads the extract
    assert S.abort_of(None) == (None, None)
    assert len(S.abort_of("RuntimeError: " + "x" * 900)[1]) == S.ABORT_TEXT_MAX


def test_a_library_abort_reaches_neither_summary_nor_extract_unmasked(tmp_path):
    raw = _spike_run(10.0, 100, 10, [0.5] * 400)
    raw["log"], raw["trl_history"] = raw["log"][:120], raw["trl_history"][:120]
    raw.update(status="aborted", abort_reason="RuntimeError: mean length 211.5 at step 117")
    p = tmp_path / "lib.json"
    p.write_text(json.dumps(raw), encoding="ascii")
    out_dir = tmp_path / "out"
    summ = S.read_run(p, out_dir)
    assert summ["abort_kind"] == "other" and summ["abort_reason"] == "RuntimeError: mean length ###.# at step ###"
    text = (out_dir / (summ["run_id"] + ".readable.json")).read_text(encoding="ascii")
    ext = json.loads(text)
    assert ext["readable"]["top"]["abort_reason"] == ext["summary"]["abort_reason"] == summ["abort_reason"]
    assert "211.5" not in text and "mean length 211" not in text
    assert "abort=other" in S.line(summ)
