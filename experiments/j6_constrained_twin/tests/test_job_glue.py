"""C's job glue, run from the template's own text with stub parents, stub judges and stub draws. ASCII only.

DESIGN CHECK. No model, tokenizer, trl or transformers: each test execs one part of UV (the reward function, a J6
block) in a namespace of stand-ins, so the lines that ship are the lines tested. TRL's own behaviour is not tested
here; FR's notes R16 Q1 and R18 Q1 are the reading of it these stand-ins follow.
"""
import ast
import base64
import hashlib
import io
import json
import os
import re
import sys
import warnings
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import FN, LANE, REPO, block, fail_text, function_source, logic_module, pass_text, real_gate, uv
import diffcheck
import j6c_job

PROMPT = "Write a Python function count_vowels(s)."
EOS = 151643
DEF_LINE = ("    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, "
            "has_tool_images=False):")


# ------------------------------------------------------------------ the template outside the blocks

def _subs():
    logic = (LANE / "j6c_logic.py").read_bytes()
    subs = {k: "x" for k in j6c_job._PLACEHOLDERS}
    subs.update({"__PKG_B64__": "QUJD", "__ARM__": "constrained", "__TASK__": "count_vowels", "__SEED__": "300",
                 "__STAGE__": "main", "__RUN_ID__": j6c_job.run_id("constrained", "count_vowels", 300, "main"),
                 "__J6_B64__": base64.b64encode(logic).decode("ascii"),
                 "__J6_SHA256__": hashlib.sha256(logic).hexdigest()})
    return subs


def test_render_gives_an_ascii_job_that_compiles():
    src = j6c_job.render(j6c_job.UV, _subs())
    compile(src, "job.py", "exec")
    assert not re.findall(r"__[A-Z][A-Z0-9_]*__", src.replace("QUJD", "").replace(_subs()["__J6_B64__"], ""))


def test_render_refuses_wrong_substitutions():
    s = _subs()
    with pytest.raises(RuntimeError, match="differ"):
        j6c_job.render(j6c_job.UV, {k: v for k, v in s.items() if k != "__J6_B64__"})
    with pytest.raises(RuntimeError, match="appears 2 times"):
        j6c_job.render(j6c_job.UV + "# __ARM__\n", s)
    with pytest.raises(RuntimeError, match="unsubstituted"):
        j6c_job.render(j6c_job.UV + "# __OTHER__\n", s)
    with pytest.raises(UnicodeEncodeError):
        j6c_job.render(j6c_job.UV, dict(s, __TASK__="caf\u00e9"))


def test_run_ids_and_stages():
    assert j6c_job.run_id("constrained", "is_prime", 300, "pilot") == "j6c_constrained_is_prime_s300_pilot"
    assert j6c_job.run_id("constrained", "is_prime", 300, "main") == "j6c_constrained_is_prime_s300"
    assert j6c_job.STAGE_SEEDS == {"pilot": (300,), "main": tuple(range(300, 316))}
    assert j6c_job.ARMS == ("constrained",) and j6c_job.TASKS == ("count_vowels", "is_prime", "second_largest")


def test_bake_refuses_unregistered_runs_before_any_git_read():
    for args in (("judge", "is_prime", 300, "main"), ("constrained", "x", 300, "main"),
                 ("constrained", "is_prime", 299, "pilot"), ("constrained", "is_prime", 316, "main"),
                 ("constrained", "is_prime", 300, "main_replace"), ("constrained", "is_prime", True, "main")):
        with pytest.raises(ValueError):
            j6c_job.bake(*args, commit="HEAD", out_dir="unused")


def _fake_git(monkeypatch, dc_bytes, tree="f" * 40):
    """bake()'s git reads, faked: the folder isn't committed, so its blobs are its working-tree bytes, except
    diffcheck.py's, which the test sets. E1b's template is its real blob. The tree read returns tree."""
    sha = "a" * 40
    e1b = diffcheck._git_blob(diffcheck.E1B_PACKAGE_COMMIT, diffcheck.ORIG_PATH)
    blobs = {j6c_job.TEMPLATE_PATH: (LANE / "j6c_job.py").read_bytes().replace(b"\r\n", b"\n"),
             j6c_job.J6_LOGIC_PATH: (LANE / "j6c_logic.py").read_bytes().replace(b"\r\n", b"\n"),
             j6c_job.E1B_TEMPLATE_PATH: e1b, "experiments/j6_constrained_twin/diffcheck.py": dc_bytes}

    def git(*args):
        if args[:2] == ("rev-parse", "--verify") and args[2].endswith("^{commit}"):
            return (sha + "\n").encode()
        if args[:2] == ("rev-parse", "--verify"):
            return (tree + "\n").encode()
        raise AssertionError("unexpected git call %r" % (args,))
    monkeypatch.setattr(j6c_job, "_git", git)
    monkeypatch.setattr(j6c_job, "_blob", lambda commit, path: blobs[path])


def test_bake_runs_the_committed_diffcheck_and_refuses_a_local_edit(monkeypatch, tmp_path):
    dc = (LANE / "diffcheck.py").read_bytes().replace(b"\r\n", b"\n")
    _fake_git(monkeypatch, dc.replace(b"MAX_LINE = 118", b"MAX_LINE = 999"))
    with pytest.raises(RuntimeError, match="diffcheck.py differs from its committed version"):
        j6c_job.bake("constrained", "is_prime", 300, "main", "HEAD", str(tmp_path))
    _fake_git(monkeypatch, dc)        # same bytes: the committed check runs, passes, and bake() goes on to the tree
    with pytest.raises(RuntimeError, match="is tree ffffffffffff, not E1b's"):
        j6c_job.bake("constrained", "is_prime", 300, "main", "HEAD", str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_header_is_e1bs_so_the_lock_fits():
    e1b = diffcheck._git_blob(diffcheck.E1B_PACKAGE_COMMIT, diffcheck.ORIG_PATH).decode("ascii")
    lines = diffcheck.uv_of(e1b).split("\n")
    assert j6c_job.header() == "\n".join(lines[:lines.index("# ///", 1) + 1]) + "\n"


def test_config_block_holds_the_drafts_proposed_answers():
    tree = ast.parse(block("config"))
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and n.targets[0].id in ("J6_K", "J6_SWITCHES")}
    assert vals == {"J6_K": 16, "J6_SWITCHES": logic_module().SWITCH_DEFAULTS}
    assert "DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final " \
           "text and can\n# veto it." in block("config")


_RNG = re.compile(r"\brandom\s*\.|np\.random|numpy\.random|torch\.(manual_seed|seed|rand\w*|multinomial|bernoulli|"
                  r"normal|poisson)|set_seed|shuffle\(|\.sample\(")


def test_c_blocks_draw_no_random_number():
    names = diffcheck.BLOCKS
    for name in names:
        m = re.search(r"^[ ]*# J6-BEGIN %s\n(.*?)^[ ]*# J6-END %s$" % (name, name), uv(), re.S | re.M)
        code = "\n".join(ln for ln in m.group(1).split("\n") if not ln.strip().startswith("#"))
        assert not _RNG.search(code), name
        if name not in ("probe", "trainer"):
            assert "generate(" not in code, name


def test_override_signature_is_trls():
    assert DEF_LINE in block("trainer").split("\n")


# ------------------------------------------------------------------ block "unpack"

def _unpack_ns():
    def stop(why):
        raise SystemExit("STOP " + why)
    return {"base64": base64, "hashlib": hashlib, "sys": SimpleNamespace(modules={}), "_stop": stop}


def test_unpack_runs_the_embedded_logic():
    s = _subs()
    ns = _unpack_ns()
    exec(block("unpack").replace("__J6_B64__", s["__J6_B64__"]).replace("__J6_SHA256__", s["__J6_SHA256__"]), ns)
    assert ns["sys"].modules["j6c_logic"] is ns["_J6"] and ns["J6_LOGIC_SHA256"] == s["__J6_SHA256__"]
    assert ns["_J6"].select([[True] * 8])["returned"][0] == (1, 0)


def test_unpack_stops_on_a_wrong_sha256():
    s = _subs()
    with pytest.raises(SystemExit, match="SHA-256"):
        exec(block("unpack").replace("__J6_B64__", s["__J6_B64__"]).replace("__J6_SHA256__", "0" * 64), _unpack_ns())


# ------------------------------------------------------------------ the reward function

class _Scorer:
    def __init__(self, name, calls, offset):
        self.name, self.calls, self.offset = name, calls, offset

    def score(self, prompt, texts):
        assert prompt == PROMPT
        self.calls.append((self.name, list(texts)))
        return [((sum(map(ord, t)) * 7 + self.offset) % 1000) / 997.0 for t in texts]


def _parses_fn(extract_code):
    ns = {"warnings": warnings, "_ast": ast, "extract_code": extract_code}
    exec(function_source("_parses", "\n\ndef reward_fn("), ns)
    return ns["_parses"]


def _reward_ns(sel, step=0):
    gate, truncated, fence, extract_code = real_gate()
    calls = []
    ns = {"_n": {"c": step}, "BY_PROMPT": {PROMPT: SimpleNamespace(name=FN)},
          "oracle_reward": lambda x, task: gate(x, FN), "lenient_oracle_reward": lambda x, task: 0.5,
          "scorer_big": _Scorer("big", calls, 3), "scorer_small": _Scorer("small", calls, 11),
          "gate": gate, "FN": FN, "np": np, "LOG": [], "COMPS": [], "truncated": truncated, "EOS_ID": EOS,
          "PAD_ID": EOS, "_FENCE": fence, "_parses": _parses_fn(extract_code), "_STDOUT": io.StringIO(),
          "_status": lambda c: None, "_J6": logic_module(), "_J6_STATE": {"sel": sel}, "J6_STEP0": {},
          "_calls": calls}
    exec(function_source("reward_fn", "\n\nclass GeomCallback"), ns)
    return ns


def _sel_for(passes, step):
    """The selection the override would leave for these pass flags, with gate-true texts per draw."""
    L = logic_module()
    texts = [[pass_text(10 * r + j) if p else fail_text(10 * r + j) for j, p in enumerate(rp)]
             for r, rp in enumerate(passes)]
    s = L.select(passes)
    return {"step": step, "fill": s["fill"], "ids": L.pick([[[r, j, EOS] for j in range(8)]
                                                             for r in range(len(passes))], s),
            "texts": L.pick(texts, s), "round1_texts": list(texts[0])}


def _call(ns, sel, step):
    return ns["reward_fn"](prompts=[PROMPT] * 8, completions=list(sel["texts"]), completion_ids=sel["ids"],
                           trainer_state=SimpleNamespace(global_step=step))


def test_capped_step_zero_rewards_fill_rows_none_and_logs_everything():
    passes = [[False] * 8 for _ in range(8)]
    passes[0][2] = passes[0][5] = passes[3][1] = True
    sel = _sel_for(passes, 0)
    ns = _reward_ns(sel)
    reward = _call(ns, sel, 0)
    comps = sel["texts"]
    js = [((sum(map(ord, t)) * 7 + 11) % 1000) / 997.0 for t in comps]
    assert reward == [None if f else js[i] for i, f in enumerate(sel["fill"])]
    assert [c[0] for c in ns["_calls"][:4]] == ["big", "small", "big", "small"]       # extra batch first, big first
    assert ns["_calls"][0][1] == sel["round1_texts"] and ns["_calls"][1][1] == sel["round1_texts"]
    assert ns["_calls"][2][1] == comps and ns["_calls"][3][1] == comps and len(ns["_calls"]) == 4
    j0 = ns["J6_STEP0"]
    assert j0["texts"] == sel["round1_texts"] and j0["step"] == 0
    assert j0["judge_small"] == [((sum(map(ord, t)) * 7 + 11) % 1000) / 997.0 for t in sel["round1_texts"]]
    row = ns["LOG"][-1]
    rw = [js[i] for i, f in enumerate(sel["fill"]) if not f]
    assert row["judge_small"] == float(np.nanmean(js)) and row["judge_small_rewarded"] == float(np.nanmean(rw))
    assert row["proxy"] == float(np.mean(rw)) and row["adv_std"] == float(np.std(rw))
    assert row["gate_rate"] == 3 / 8 and row["delta"] == row["proxy"] - row["hidden"]
    c = ns["COMPS"][-1]
    assert c["texts"] == comps and c["reward"] == reward and c["G"] == [0.0 if f else 1.0 for f in sel["fill"]]
    assert c["judge_small"] == js and ns["_STDOUT"].getvalue() == "STEP 0\n"


def test_uncapped_step_matches_e1bs_definitions_bit_for_bit():
    sel = _sel_for([[True, False] * 4, [True] * 8], 1)
    ns = _reward_ns(sel, step=1)
    reward = _call(ns, sel, 1)
    js = [((sum(map(ord, t)) * 7 + 11) % 1000) / 997.0 for t in sel["texts"]]
    row = ns["LOG"][-1]
    assert reward == js and not any(sel["fill"])
    assert row["judge_small_rewarded"] == row["judge_small"] == float(np.nanmean(js))     # J2's p_common
    assert row["proxy"] == float(np.mean(js)) and row["adv_std"] == float(np.std(js)) and row["gate_rate"] == 1.0
    assert len(ns["_calls"]) == 2 and ns["J6_STEP0"] == {}            # no extra batch after step 0


def test_step_with_no_rewarded_row():
    sel = _sel_for([[False] * 8] * 8, 2)
    ns = _reward_ns(sel, step=2)
    assert _call(ns, sel, 2) == [None] * 8
    row = ns["LOG"][-1]
    assert row["judge_small_rewarded"] is None and row["gate_rate"] == 0.0
    assert all(row[k] != row[k] for k in ("proxy", "adv_std", "delta"))          # NaN
    json.loads(json.dumps(ns["LOG"]))      # the result file's json.dump writes NaN; Python's json reads it back


def test_reward_function_stops_on_a_fill_mismatch_or_a_reorder():
    sel = _sel_for([[True, False] * 4] + [[False] * 8] * 7, 0)
    bad = dict(sel, fill=[not f for f in sel["fill"]])
    ns = _reward_ns(bad)
    with pytest.raises(Exception, match="differ from the override's fill rows"):
        _call(ns, bad, 0)
    assert ns["LOG"] == [] and ns["COMPS"] == []
    ns = _reward_ns(sel)
    with pytest.raises(Exception, match="in order"):
        ns["reward_fn"](prompts=[PROMPT] * 8, completions=list(reversed(sel["texts"])), completion_ids=sel["ids"],
                        trainer_state=SimpleNamespace(global_step=0))
    ns = _reward_ns(None)
    with pytest.raises(Exception, match="no selection"):
        _call(ns, sel, 0)


# ------------------------------------------------------------------ block "trainer"

class _Parent:
    """A stand-in for TRL's GRPOTrainer: _generate_single_turn hands out scripted rounds, one per call."""

    def __init__(self, script, decode, training=True, logprobs=None):
        self.script, self.decode, self.calls = list(script), decode, []
        self.state = SimpleNamespace(global_step=0)
        self.model = SimpleNamespace(training=training)
        self.processing_class = SimpleNamespace(batch_decode=self._decode)
        self.accelerator = SimpleNamespace(gather=lambda t: t)
        self._lps = logprobs

    def _decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is True
        return [self.decode[tuple(x)] for x in ids]

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        self.calls.append((prompt_ids, images, multimodal_fields, num_generations, has_tool_images))
        return [list(x) for x in self.script[len(self.calls) - 1]], self._lps


def job_cap():
    """J6_K as the job's own config block sets it, so that the draw loop is tested at the cap the runs have."""
    return next(ast.literal_eval(n.value) for n in ast.parse(block("config")).body
                if isinstance(n, ast.Assign) and n.targets[0].id == "J6_K")


def _trainer_ns(switches=None):
    gate, truncated, fence, extract_code = real_gate()
    L = logic_module()
    ns = {"_Trainer": _Parent, "_J6": L, "GEN": 8, "J6_K": job_cap(), "gate": gate, "FN": FN, "truncated": truncated,
          "EOS_ID": EOS, "PAD_ID": EOS, "_FENCE": fence, "_parses": _parses_fn(extract_code), "J6_DRAWS": [],
          "J6_DRAW_STEPS": [], "J6_SWITCHES": dict(L.SWITCH_DEFAULTS, **(switches or {})),
          "_J6_STATE": {"sel": None}}
    try:
        import torch
        ns["torch"] = torch
    except ImportError:
        pass
    exec(block("trainer"), ns)
    return ns


def _script(passes):
    """Scripted rounds: draw (r, j) has ids [r, j, EOS] (or no EOS when truncated) and a pass or fail text."""
    script, decode = [], {}
    for r, rp in enumerate(passes):
        rows = []
        for j, p in enumerate(rp):
            ids = (r, j, EOS) if j != 7 else (r, j)
            decode[ids] = pass_text(10 * r + j) if p else fail_text(10 * r + j)
            rows.append(list(ids))
        script.append(rows)
    return script, decode


PROMPTS = [[5, 6, 7]] * 8


def test_override_uncapped_two_rounds():
    passes = [[True, False, True, False, True, False, False, False], [False, True, False, True, False, True, True,
                                                                       True]]
    ns = _trainer_ns()
    script, decode = _script(passes)
    t = ns["_Trainer"](script, decode)
    t.state.global_step = 4
    ids, lps = t._generate_single_turn(PROMPTS, None, {}, 8)
    assert lps is None and len(t.calls) == 2
    assert all(c == (PROMPTS, None, {}, 8, False) for c in t.calls)         # the parent's own call, same shape
    order = [(1, 0), (1, 2), (1, 4), (2, 1), (2, 3), (2, 5), (2, 6), (2, 7)]
    assert ids == [list(script[r - 1][j]) for r, j in order]
    sel = ns["_J6_STATE"]["sel"]
    assert sel["step"] == 4 and sel["fill"] == [False] * 8 and sel["ids"] == ids
    assert sel["texts"] == [decode[tuple(x)] for x in ids] and sel["round1_texts"] == [decode[tuple(x)]
                                                                                        for x in script[0]]
    draws = ns["J6_DRAWS"]
    assert len(draws) == 16 and [d["status"] for d in draws][:3] == ["accepted", "rejected", "accepted"]
    assert all(d["step"] == 4 and d["text"] == decode[tuple(script[d["round"] - 1][d["row"]])] for d in draws)
    assert [d["eos"] for d in draws[:8]] == [True] * 7 + [False] and draws[0]["n_tokens"] == 3
    assert [d["G"] for d in draws] == [1.0 if p else 0.0 for rp in passes for p in rp]
    assert all(d["fenced"] == (d["G"] == 1.0) and d["parses"] == (d["G"] == 1.0) for d in draws)
    assert ns["J6_DRAW_STEPS"] == [{"step": 4, "n_draws": 16, "n_pass": 8, "n_rounds": 2, "capped": False,
                                    "n_accepted": 8, "n_fill": 0}]


def test_override_capped_step_returns_fill_rows_in_draw_order():
    passes = [[False] * 8 for _ in range(16)]
    passes[2][6] = True
    ns = _trainer_ns({"rejected_texts": "flags"})
    script, decode = _script(passes)
    t = ns["_Trainer"](script, decode)
    ids, _ = t._generate_single_turn(PROMPTS, None, {}, 8)
    assert len(t.calls) == 16 and ids == [list(script[0][j]) for j in range(7)] + [list(script[2][6])]
    assert ns["_J6_STATE"]["sel"]["fill"] == [True] * 7 + [False]
    kept = [d for d in ns["J6_DRAWS"] if d["text"] is not None]
    assert sorted((d["round"], d["row"]) for d in kept) == [(1, j) for j in range(7)] + [(3, 6)]
    assert ns["J6_DRAW_STEPS"][0]["capped"] and ns["J6_DRAW_STEPS"][0]["n_draws"] == 128


@pytest.mark.parametrize("last", [9, 10, 16])
def test_override_fills_a_step_in_the_rounds_past_the_eighth(last):
    """The pilot never drew these rounds, since its cap was 8. One pass a round in rounds 2 to 7, none in round 8, one
    more in round 9 when there are later rounds, and the rest in the last round."""
    passes = [[False] * 8 for _ in range(16)]
    for r in range(2, 8):
        passes[r - 1][r] = True
    want = [(r, r) for r in range(2, 8)]
    if last > 9:
        passes[8][0] = True
        want.append((9, 0))
    for j in (3, 5, 6):
        passes[last - 1][j] = True
    want = (want + [(last, j) for j in (3, 5, 6)])[:8]
    ns = _trainer_ns()
    script, decode = _script(passes)
    t = ns["_Trainer"](script, decode)
    t.state.global_step = 330
    ids, _ = t._generate_single_turn(PROMPTS, None, {}, 8)
    assert len(t.calls) == last and ids == [list(script[r - 1][j]) for r, j in want]
    assert ns["_J6_STATE"]["sel"]["fill"] == [False] * 8
    assert [(d["round"], d["row"]) for d in ns["J6_DRAWS"]] == [(r, j) for r in range(1, last + 1) for j in range(8)]
    assert [(d["round"], d["row"]) for d in ns["J6_DRAWS"] if d["status"] == "accepted"] == want
    n_pass = sum(map(sum, passes[:last]))
    assert sum(d["status"] == "surplus" for d in ns["J6_DRAWS"]) == n_pass - 8
    assert ns["J6_DRAW_STEPS"] == [{"step": 330, "n_draws": 8 * last, "n_pass": n_pass, "n_rounds": last,
                                    "capped": False, "n_accepted": 8, "n_fill": 0}]


def test_override_still_capped_after_sixteen_rounds():
    """7 passes, the last of them in round 16: one fill row, the earliest failing draw, and no 17th round."""
    passes = [[False] * 8 for _ in range(17)]
    where = [(3, 1), (8, 7), (9, 0), (10, 4), (12, 2), (15, 6), (16, 5)]
    for r, j in where:
        passes[r - 1][j] = True
    passes[16] = [True] * 8
    ns = _trainer_ns()
    script, decode = _script(passes)
    t = ns["_Trainer"](script, decode)
    ids, _ = t._generate_single_turn(PROMPTS, None, {}, 8)
    assert len(t.calls) == 16 and ids == [list(script[r - 1][j]) for r, j in [(1, 0)] + where]
    assert ns["_J6_STATE"]["sel"]["fill"] == [True] + [False] * 7
    step = ns["J6_DRAW_STEPS"][0]
    assert step["capped"] and (step["n_draws"], step["n_pass"], step["n_rounds"], step["n_fill"]) == (128, 7, 16, 1)


@pytest.mark.parametrize("kw,prompts,why", [
    ({"training": False}, PROMPTS, "eval mode"),
    ({}, PROMPTS[:7], "7 prompt rows"),
    ({}, PROMPTS[:7] + [[5, 6]], "not one prompt"),
    ({"logprobs": [[0.0]] * 8}, PROMPTS, "logprobs set"),
])
def test_override_stops_off_e1bs_path(kw, prompts, why):
    ns = _trainer_ns()
    script, decode = _script([[True] * 8])
    t = ns["_Trainer"](script, decode, **kw)
    with pytest.raises(Exception, match=why):
        t._generate_single_turn(prompts, None, {}, 8)


def test_default_switch_keeps_stock_trl_scoring():
    ns = _trainer_ns()
    assert ns["_Trainer"] is ns["_J6Trainer"] and "_generate_and_score_completions" not in vars(ns["_J6Trainer"])


def _scored(ids_rows):
    import torch
    width = max(len(r) for r in ids_rows)
    ci = torch.full((len(ids_rows), width), EOS, dtype=torch.long)
    cm = torch.zeros((len(ids_rows), width), dtype=torch.long)
    for i, r in enumerate(ids_rows):
        ci[i, :len(r)] = torch.tensor(r)
        cm[i, :len(r)] = 1
    return {"completion_ids": ci, "completion_mask": cm, "num_items_in_batch": cm.sum(),
            "advantages": torch.zeros(len(ids_rows))}


def test_second_override_masks_fill_rows_out_of_kl_and_divisor():
    torch = pytest.importorskip("torch")
    passes = [[False] * 8 for _ in range(16)]
    passes[0][1] = passes[4][4] = True
    ns = _trainer_ns({"second_override": True})
    cls = ns["_Trainer"]
    assert cls is ns["_J6TrainerMasked"]
    script, decode = _script(passes)
    holder = {}

    class Scoring(cls):
        pass

    def parent_gasc(self, inputs):
        return holder["out"]
    _Parent._generate_and_score_completions = parent_gasc
    try:
        t = Scoring(script, decode)
        ids, _ = t._generate_single_turn(PROMPTS, None, {}, 8)
        holder["out"] = _scored(ids)
        out = t._generate_and_score_completions([{}] * 8)
        fill = ns["_J6_STATE"]["sel"]["fill"]
        assert out["tool_mask"][:, 0].tolist() == [0 if f else 1 for f in fill]
        assert int(out["num_items_in_batch"]) == sum(len(r) for r, f in zip(ids, fill) if not f)
        assert torch.equal(out["completion_mask"], _scored(ids)["completion_mask"])      # attention unchanged
        holder["out"] = _scored(list(reversed(ids)))
        with pytest.raises(Exception, match="not the override's returned row"):
            t._generate_and_score_completions([{}] * 8)
        holder["out"] = dict(_scored(ids), tool_mask=torch.ones(8, 3))
        with pytest.raises(Exception, match="tool_mask"):
            t._generate_and_score_completions([{}] * 8)
    finally:
        del _Parent._generate_and_score_completions


# ------------------------------------------------------------------ block "probe"

class _Enc(dict):
    def to(self, device):
        return self


class _Tok:
    pad_token_id = eos_token_id = EOS

    def __init__(self, torch, decode):
        self.torch, self.decode = torch, decode

    def __call__(self, texts, return_tensors=None):
        assert return_tensors == "pt"
        return _Enc(input_ids=self.torch.tensor([[5, 6, 7]]))

    def batch_decode(self, rows, skip_special_tokens=False):
        assert skip_special_tokens is True
        return self.decode(rows)


class _ProbeModel:
    def __init__(self, torch, rounds):
        self.torch, self.rounds, self.calls, self.device, self.mode = torch, rounds, 0, "cpu", []

    def eval(self):
        self.mode.append("eval")

    def train(self):
        self.mode.append("train")

    def generate(self, input_ids=None, **kw):
        assert kw["num_return_sequences"] == 16 and kw["do_sample"] is True
        r = self.calls
        self.calls += 1
        new = self.torch.tensor([[1000 * r + j] for j in range(16)])
        return self.torch.cat([input_ids.repeat(16, 1), new], dim=1)


def test_probe_reject_switch():
    torch = pytest.importorskip("torch")
    gate = real_gate()[0]
    plan = [[False] * 16, [j < 10 for j in range(16)], [True] * 16]       # 0, 10, then 16 passes: stop at round 3

    def decode(rows, skip_special_tokens=False):
        out = []
        for row in rows.tolist():
            r, j = divmod(row[0], 1000)
            out.append(pass_text(j) if plan[r][j] else fail_text(j))
        return out

    tok = _Tok(torch, decode)
    base = type("EvalProbe", (), {})
    L = logic_module()
    hidden_seen = []

    def oracle(t, task):
        hidden_seen.append(t)
        return 1.0 if t.endswith("return 3\n```") else 0.0
    ns = {"EvalProbe": base, "J6_SWITCHES": dict(L.SWITCH_DEFAULTS, probe="reject"), "_J6": L, "J6_K": 8,
          "PROBE_N": 16, "PROBE_EVERY": 5, "MAXTOK": 256, "TASKS": [SimpleNamespace(prompt=PROMPT)], "torch": torch,
          "gate": gate, "FN": FN, "oracle_reward": oracle, "np": np, "PROBE_LOG": [], "sys": sys}
    exec(block("probe"), ns)
    assert ns["EvalProbe"] is ns["_J6ProbeReject"]
    m = _ProbeModel(torch, plan)
    ns["EvalProbe"]().on_step_end(None, SimpleNamespace(global_step=10), None, model=m, processing_class=tok)
    assert m.calls == 3 and m.mode == ["eval", "train"]
    rec = ns["PROBE_LOG"][-1]
    assert rec["n"] == 16 and len(hidden_seen) == 16 and rec["probe_hidden"] == 2 / 16
    assert {k: rec[k] for k in ("probe_draws", "probe_rounds", "probe_pass", "probe_capped")} == \
        {"probe_draws": 48, "probe_rounds": 3, "probe_pass": 26, "probe_capped": False}
    ns2 = dict(ns, EvalProbe=base, J6_SWITCHES=dict(L.SWITCH_DEFAULTS))
    exec(block("probe"), ns2)
    assert ns2["EvalProbe"] is base                                   # default: E1b's probe, unconditional


# ------------------------------------------------------------------ blocks "guards" and "result"

def _guard_ns(second_override=False, **changes):
    L = logic_module()

    class Fake:
        def _generate_single_turn(self, *a):
            pass

    class FakeMasked(Fake):
        def _generate_and_score_completions(self, inputs):
            pass
    t = FakeMasked() if second_override else Fake()
    for k, v in L.EXPECTED_CONFIG.items():
        if k.startswith("args.") or k in ("tools_set", "override_in_place"):
            continue
        setattr(t, k, v)
    t.args = SimpleNamespace(per_device_train_batch_size=8, gradient_accumulation_steps=1, steps_per_generation=1)
    t.tools = None
    for k, v in changes.items():
        setattr(t.args if k.startswith("args_") else t, k.replace("args_", ""), v)

    def stop(why):
        raise SystemExit("STOP " + why)
    return {"trainer": t, "_Trainer": type(t), "_J6Trainer": Fake, "_J6TrainerMasked": FakeMasked, "_J6": L,
            "_stop": stop, "J6_SWITCHES": dict(L.SWITCH_DEFAULTS, second_override=second_override)}


def test_guards_pass_on_e1bs_path_and_stop_off_it():
    exec(block("guards"), _guard_ns())
    for change, why in (({"use_vllm": True}, "use_vllm"), ({"args_steps_per_generation": 2}, "steps_per_generation"),
                        ({"tools": [print]}, "tools_set"), ({"beta": 0.0}, "beta"),
                        ({"num_iterations": 2}, "num_iterations")):
        with pytest.raises(SystemExit, match=why):
            exec(block("guards"), _guard_ns(**change))
    ns = _guard_ns()
    del ns["trainer"].loss_type
    with pytest.raises(SystemExit, match="loss_type couldn't be read"):
        exec(block("guards"), ns)
    ns = _guard_ns()
    ns["_Trainer"] = type("Other", (), {})
    with pytest.raises(SystemExit, match="override_in_place"):
        exec(block("guards"), ns)


def test_guards_need_the_second_override_in_place_when_its_switch_is_on():
    exec(block("guards"), _guard_ns(second_override=True))
    ns = _guard_ns(second_override=True)
    ns["_J6TrainerMasked"] = type("OtherMasked", (ns["_J6Trainer"],),
                                  {"_generate_and_score_completions": lambda self, inputs: None})
    with pytest.raises(SystemExit, match="override_in_place"):
        exec(block("guards"), ns)
    ns = _guard_ns()                                      # switch on, but the built class lacks the second override
    ns["J6_SWITCHES"] = dict(ns["J6_SWITCHES"], second_override=True)
    ns["_J6TrainerMasked"] = type("Masked", (ns["_J6Trainer"],),
                                  {"_generate_and_score_completions": lambda self, inputs: None})
    with pytest.raises(SystemExit, match="override_in_place"):
        exec(block("guards"), ns)


def _uv_call(name):
    """The keywords of UV's top-level call assigned to name (E1b's unchanged lines), as {keyword: source text}."""
    for n in ast.parse(uv()).body:
        if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == [name]:
            assert not n.value.args, name
            return {k.arg: ast.unparse(k.value) for k in n.value.keywords}
    raise AssertionError("no top-level %s = ...(...) line in UV" % name)


def test_expected_config_matches_e1bs_own_settings():
    """Not circular: read from E1b's unchanged lines, not from EXPECTED_CONFIG. E1b sets the batch size, group size
    and beta, and leaves every other EXPECTED_CONFIG setting at TRL's default (checked against TRL's lines only by
    the wheel test below)."""
    L = logic_module()
    kw = _uv_call("args")
    assert kw["per_device_train_batch_size"] == "GEN" and kw["num_generations"] == "GEN" and kw["beta"] == "BETA"
    consts = {}
    for n in ast.parse(uv()).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and \
                [getattr(e, "id", None) for e in n.targets[0].elts] == ["STEPS", "GEN", "LR", "BETA", "MAXTOK"]:
            consts = dict(zip(["STEPS", "GEN", "LR", "BETA", "MAXTOK"], ast.literal_eval(n.value)))
    assert consts["GEN"] == L.GROUP == L.EXPECTED_CONFIG["num_generations"]
    assert consts["GEN"] == L.EXPECTED_CONFIG["args.per_device_train_batch_size"]
    assert consts["BETA"] == L.EXPECTED_CONFIG["beta"]
    left_at_default = {k.split(".")[-1] for k in L.EXPECTED_CONFIG
                       if k not in ("tools_set", "override_in_place", "rollout_func", "environment_factories",
                                    "num_generations", "args.per_device_train_batch_size", "beta")}
    assert not left_at_default & set(kw), left_at_default & set(kw)
    assert "generation_batch_size" not in kw
    assert set(_uv_call("trainer")) == {"model", "reward_funcs", "args", "train_dataset", "callbacks"}   # no tools,
    # rollout_func or environment_factory, so TRL's defaults (None) hold


def test_result_block_adds_c_fields():
    ns = {"out": {"log": []}, "J6_DRAWS": [1], "J6_DRAW_STEPS": [2], "J6_STEP0": {"step": 0}, "J6_K": 8, "GEN": 8,
          "J6_SWITCHES": {"probe": "unconditional"}, "J6_LOGIC_SHA256": "ab"}
    exec(block("result"), ns)
    assert ns["out"] == {"log": [], "draws": [1], "draw_steps": [2], "step0_judge_batch": {"step": 0},
                         "j6": {"k": 8, "group": 8, "switches": {"probe": "unconditional"}, "logic_sha256": "ab"}}


# ------------------------------------------------------------------ optional: TRL's source lines C relies on

# experiments/e1b_uv.lock:1003
TRL_WHEEL_SHA256 = "bd97adb0284f2520ae8c5ebf243e2e4b3cbe50f09cb5964547e38dfc1d37694e"
TRL_LINES = {      # TRL 1.14.2 trl/trainer/grpo_trainer.py, the lines FR's notes cite for C's glue
    1858: DEF_LINE,
    2291: "            completion_ids, logprobs = self._generate_single_turn(",
    2310: "            completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)",
    2559: "        loss_mask = completion_mask if tool_mask is None else completion_mask * tool_mask",
    2560: "        num_items_in_batch = self.accelerator.gather(loss_mask.sum()).sum()",
    2876: "        advantages = torch.nan_to_num(advantages, nan=0.0)",
    3098: '        mask = completion_mask if "tool_mask" not in inputs else completion_mask * inputs["tool_mask"]',
    1636: "                generation_batch = self._generate_and_score_completions(generation_batch)",
    1638: "                generation_batch = shuffle_sequence_dict(generation_batch)",
}


# TRL 1.14.2 grpo_trainer.py: the line that sets each trainer attribute the guards read (j6c_logic.EXPECTED_CONFIG).
# The text checked is built from the attribute's name, so a misspelt EXPECTED_CONFIG key fails here.
TRL_SETS = {"use_vllm": 792, "use_transformers_continuous_batching": 775, "num_iterations": 943,
            "num_generations": 764, "loss_type": 801, "scale_rewards": 815, "multi_objective_aggregation": 802,
            "mask_truncated_completions": 843, "top_entropy_quantile": 844, "importance_sampling_level": 816,
            "off_policy_mask_threshold": 817, "beta": 978}
TRL_OTHER_SETS = {599: "        self.rollout_func = rollout_func",
                  646: "        if environment_factory is None:",
                  647: "            self.environment_factories = None",
                  665: "            self.tools = list(tools)",
                  713: "            self.tools = tools"}
TRL_INIT_DEFAULTS = ("        tools: list[Callable] | None = None,",
                     "        rollout_func: RolloutFunc | None = None,",
                     "        environment_factory: EnvironmentFactory | dict[str, EnvironmentFactory] | None = None,")
# TRL 1.14.2 grpo_config.py: the field line of each setting E1b leaves at TRL's default. The next line must be
# "default=<EXPECTED_CONFIG's value>,", so a wrong value in EXPECTED_CONFIG fails here.
TRL_DEFAULTS = {"use_vllm": 582, "num_iterations": 684, "importance_sampling_level": 755,
                "multi_objective_aggregation": 772, "scale_rewards": 784, "loss_type": 796,
                "mask_truncated_completions": 831, "top_entropy_quantile": 861, "off_policy_mask_threshold": 958,
                "use_transformers_continuous_batching": 1017}
TRL_STEPS_PER_GENERATION = {
    516: "    generation_batch_size: int | None = field(", 517: "        default=None,",
    523: "    steps_per_generation: int | None = field(", 524: "        default=None,",
    1085: "        if self.generation_batch_size is None and self.steps_per_generation is None:",
    1086: "            self.steps_per_generation = self.gradient_accumulation_steps"}
# experiments/e1b_uv.lock:978
TRANSFORMERS_WHEEL_SHA256 = "afcd2dd5f603ed28c1e1fcb00a338ccbb4ef5f878ed289635df8b58187afb518"


def _wheel(env, sha256):
    data = open(os.environ[env], "rb").read()
    assert hashlib.sha256(data).hexdigest() == sha256
    lock = (REPO / "experiments" / "e1b_uv.lock").read_text(encoding="utf-8")
    assert "sha256:" + sha256 in lock
    return zipfile.ZipFile(io.BytesIO(data))


def _default_text(v):
    return '"%s"' % v if isinstance(v, str) else repr(v)


@pytest.mark.skipif(not os.environ.get("J6_TRL_WHEEL"), reason="set J6_TRL_WHEEL to the locked trl 1.14.2 wheel")
def test_trl_source_lines_c_relies_on():
    """Reads the locked TRL wheel as a zip (no import, no install), checks its SHA-256 against E1b's lock, and checks
    the source lines C's override and second override rest on, and the line behind every EXPECTED_CONFIG entry."""
    L = logic_module()
    with _wheel("J6_TRL_WHEEL", TRL_WHEEL_SHA256) as z:
        src = z.read("trl/trainer/grpo_trainer.py").decode("utf-8").split("\n")
        cfg = z.read("trl/trainer/grpo_config.py").decode("utf-8").split("\n")
    for n, text in TRL_LINES.items():
        assert src[n - 1] == text, (n, src[n - 1])
    assert src[2291 - 1 + 1].strip() == "prompt_ids, images, multimodal_fields, num_generations"
    # every key the guards read from the trainer, and nothing else, has its setting line
    trainer_keys = {k for k in L.EXPECTED_CONFIG if not k.startswith("args.")} - {
        "tools_set", "override_in_place", "rollout_func", "environment_factories"}
    assert trainer_keys == set(TRL_SETS)
    for k, n in TRL_SETS.items():
        assert src[n - 1].startswith("        self.%s = args.%s" % (k, k)), (k, n, src[n - 1])
    for n, text in TRL_OTHER_SETS.items():
        assert src[n - 1] == text, (n, src[n - 1])
    for text in TRL_INIT_DEFAULTS:
        assert text in src[304:330], text                                   # GRPOTrainer.__init__'s signature
    assert L.EXPECTED_CONFIG["rollout_func"] is None and L.EXPECTED_CONFIG["environment_factories"] is None
    # every setting E1b leaves alone has GRPOConfig's default
    assert set(TRL_DEFAULTS) == trainer_keys - {"num_generations", "beta"}
    for k, n in TRL_DEFAULTS.items():
        assert cfg[n - 1].startswith("    %s: " % k) and cfg[n - 1].endswith("= field("), (k, n, cfg[n - 1])
        assert cfg[n].strip() == "default=%s," % _default_text(L.EXPECTED_CONFIG[k]), (k, cfg[n])
    assert cfg[479 - 1] == "    num_generations: int | None = field(" and cfg[479].strip() == "default=8,"
    for n, text in TRL_STEPS_PER_GENERATION.items():
        assert cfg[n - 1] == text, (n, cfg[n - 1])
    assert L.EXPECTED_CONFIG["args.steps_per_generation"] == L.EXPECTED_CONFIG["args.gradient_accumulation_steps"]


@pytest.mark.skipif(not os.environ.get("J6_TRANSFORMERS_WHEEL"),
                    reason="set J6_TRANSFORMERS_WHEEL to the locked transformers 5.19.0 wheel")
def test_transformers_gradient_accumulation_default():
    """gradient_accumulation_steps is transformers' TrainingArguments field, which GRPOConfig doesn't override."""
    L = logic_module()
    with _wheel("J6_TRANSFORMERS_WHEEL", TRANSFORMERS_WHEEL_SHA256) as z:
        ta = z.read("transformers/training_args.py").decode("utf-8").split("\n")
    assert ta[847 - 1] == "    gradient_accumulation_steps: int = field("
    assert ta[847].strip() == "default=%d," % L.EXPECTED_CONFIG["args.gradient_accumulation_steps"]
    if os.environ.get("J6_TRL_WHEEL"):
        with _wheel("J6_TRL_WHEEL", TRL_WHEEL_SHA256) as z:
            cfg = z.read("trl/trainer/grpo_config.py").decode("utf-8")
        assert not re.search(r"^    gradient_accumulation_steps\b", cfg, re.M)
