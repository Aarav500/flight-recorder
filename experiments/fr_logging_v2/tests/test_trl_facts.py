"""Tests for the TRL 1.14.2 source read: TRL_FACTS_1218.md parsed against trl_facts.py, the code's defaults against
the facts, the advantage tap on a fake trainer, and STEP_EVENT_ORDER driving StepTimer. Synthetic inputs only; no run
file is read. ASCII only.

Two checks run only when an environment variable points at the read's inputs, and skip otherwise:
  FR_TRL_SRC_ROOT   a folder holding the extracted wheels as <root>/trl/... and <root>/transformers/...: every cited
                    file and line exists, and each anchor below appears on its cited line (read as text only).
  FR_TRL_WHEEL_DIR  a folder holding the two .whl files (searched recursively): SHA-256 and size match trl_facts.
No path is written here; the caller sets the variables.
"""
import ast
import hashlib
import inspect
import os
import re
import sys
from types import SimpleNamespace

import pytest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import callback_draft as C  # noqa: E402
import grpo_stats as G  # noqa: E402
import trl_facts as F  # noqa: E402

FACTS_PATH = os.path.join(HERE, F.FACTS_FILE)
README_PATH = os.path.join(HERE, "README.md")
Q_LINE = re.compile(r"^- (Q\d+) \| (.+) \| src (.+) \| sha256 (.+)$")
CONST_LINE = re.compile(r"^  - const ([A-Z][A-Z0-9_]*) = (.+)$")
SPEC = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
META = {"FACTS_FILE", "FACT_REF"}


def _wheel_of(path):
    for w in ("transformers", "trl"):
        if path.startswith(w + "/") or path.startswith(w + "-"):
            return w
    return None


def _lines(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.append((int(a), int(b) if b else int(a)))
    return out


def parse_facts():
    """{Qn: {"answer", "src": [(path, [(a, b)...])], "sha": {wheel: hex}, "consts": {name: value}}}, in file order."""
    facts, cur = {}, None
    with open(FACTS_PATH, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            m = Q_LINE.match(line)
            if m:
                q, answer, src, sha = m.groups()
                assert q not in facts, "fact %s repeated" % q
                items = []
                for item in src.split("; "):
                    path, _, spec = item.partition(":")
                    assert SPEC.match(spec), "bad line spec %r in %s" % (item, q)
                    items.append((path, _lines(spec)))
                shas = {}
                for part in sha.split("; "):
                    w, _, h = part.partition("=")
                    shas[w] = h
                cur = facts[q] = {"answer": answer, "src": items, "sha": shas, "consts": {}}
                continue
            m = CONST_LINE.match(line)
            if m:
                assert cur is not None, "const line before any fact"
                name, lit = m.groups()
                assert name not in cur["consts"], "const %s repeated in a fact" % name
                cur["consts"][name] = ast.literal_eval(lit)
            elif line.startswith("- Q") or line.startswith("  - const"):
                raise AssertionError("malformed facts line: %r" % line)
    return facts


FACTS = parse_facts()


def _public_constants():
    return {k for k in vars(F) if k.isupper() and not k.startswith("_")} - META


# ---- the facts file against trl_facts.py -------------------------------------------------------------------------

def test_every_question_has_one_line_in_order():
    qs = list(FACTS)
    assert qs == ["Q%d" % i for i in range(len(qs))]
    assert {"Q%d" % i for i in range(1, 13)} <= set(qs)          # the read design's 12 questions
    assert len(qs) >= 13                                          # plus Q0 and the added facts


def test_every_line_cites_wheel_file_line_and_sha256():
    for q, f in FACTS.items():
        used = set()
        assert f["src"], q
        for path, ranges in f["src"]:
            w = _wheel_of(path)
            assert w is not None, "%s cites %r, which is in neither wheel" % (q, path)
            used.add(w)
            for a, b in ranges:
                assert 1 <= a <= b, (q, path, a, b)
        assert set(f["sha"]) == used, "%s lists hashes for %s but cites %s" % (q, sorted(f["sha"]), sorted(used))
        for w, h in f["sha"].items():
            assert re.fullmatch(r"[0-9a-f]{64}", h), (q, w)
            assert h == F.WHEEL_SHA256[w], (q, w)
        assert len(f["answer"]) > 40, q


def test_consts_match_trl_facts_exactly():
    seen = {}
    for q, f in FACTS.items():
        for name, val in f["consts"].items():
            assert name not in seen, "%s listed under %s and %s" % (name, seen.get(name), q)
            seen[name] = q
            have = getattr(F, name)
            assert type(have) is type(val) and have == val, "%s: facts %r, trl_facts %r" % (name, val, have)
    assert set(seen) == _public_constants()
    assert F.FACT_REF == seen


def test_trl_facts_comments_cite_their_facts_line():
    src = open(os.path.join(HERE, "trl_facts.py"), encoding="ascii").read()
    tree = ast.parse(src)
    lines = src.splitlines()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        name = node.targets[0].id
        if name in META:
            continue
        seg = "\n".join(lines[node.lineno - 1:node.end_lineno])
        assert re.search(r"# facts %s\b" % F.FACT_REF[name], seg), "%s doesn't cite facts %s" % (name, F.FACT_REF[name])


def test_trl_facts_is_constants_only_and_imports_nothing():
    tree = ast.parse(open(os.path.join(HERE, "trl_facts.py"), encoding="ascii").read())
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Lambda, ast.Call))
    for node in tree.body:
        val = getattr(node, "value", None)
        ok_doc = isinstance(node, ast.Expr) and isinstance(val, ast.Constant) and isinstance(val.value, str)
        assert ok_doc or isinstance(node, ast.Assign)


def test_no_unsettled_fact_and_the_rider_switches():
    for name in _public_constants() - {"STEPS_PER_GENERATION_DEFAULT"}:
        assert getattr(F, name) is not None, name                  # None would mean unsettled (contract 2.7)
    assert F.STEPS_PER_GENERATION_DEFAULT is None                  # a real default: None -> gradient_accumulation_steps
    assert F.TAP_VERIFIED is True and F.REWARD_WRAP_OK is True
    assert isinstance(F.STRING_PROMPT_TOKENIZE, str) and F.STRING_PROMPT_TOKENIZE
    assert F.TRL_VERSION == "1.14.2" and F.TRANSFORMERS_VERSION == "5.19.0"


def test_step_event_order_shape():
    o = F.STEP_EVENT_ORDER
    assert o[0] == "on_step_begin" and o[-1] == "on_log" and o.count("reward_fn") == 1
    pos = [o.index(e) for e in ("reward_fn", "on_pre_optimizer_step", "on_optimizer_step", "on_step_end")]
    assert pos == sorted(pos)
    events = {"on_step_begin", "on_pre_optimizer_step", "on_optimizer_step", "on_step_end", "on_log", "on_substep_end"}
    assert set(o) - {"reward_fn"} <= events


def _cites(q, path, line):
    return any(p == path and any(a <= line <= b for a, b in rs) for p, rs in FACTS[q]["src"])


def test_review_r3_corrections():
    # R3-1: Q16 states the write at init and cites it; the old unscoped constant is gone.
    assert F.TRL_INIT_WRITES_GENERATION_CONFIG_PAD_TOKEN_ID is True
    assert F.TRL_CHANGES_MODEL_GENERATION_CONFIG_DURING_TRAINING is False
    assert not hasattr(F, "TRL_CHANGES_MODEL_GENERATION_CONFIG")
    assert all(_cites("Q16", "trl/trainer/grpo_trainer.py", n) for n in (401, 402))
    assert "at init" in FACTS["Q16"]["answer"]
    # R3-2: Q5 names the coef_1 factor on the KL term and cites the flag and the multiplication.
    assert F.USE_BIAS_CORRECTION_KL_DEFAULT is True
    assert all(_cites("Q5", "trl/trainer/grpo_config.py", n) for n in (967, 968))
    assert all(_cites("Q5", "trl/trainer/grpo_trainer.py", n) for n in (3175, 3176))
    assert "use_bias_correction_kl" in FACTS["Q5"]["answer"]
    # R3-3: Q4's low_min and high_max are over completions gathered from all processes.
    assert all(_cites("Q4", "trl/trainer/grpo_trainer.py", n) for n in (3325, 3328, 3351, 3353))
    assert "maximum over processes" not in FACTS["Q4"]["answer"]
    assert "completion" in FACTS["Q4"]["answer"]


def test_paper_drafts_cited_by_item_not_line():
    # R3-5: paper/ drafts are still being edited, so a line number there goes stale. Cite items by name.
    for fn in (F.FACTS_FILE, "NOTES_T.md", "README.md"):
        text = open(os.path.join(HERE, fn), encoding="utf-8").read()
        assert not re.search(r"theory_note\.md:\d", text), fn
        assert not re.search(r"fr_feedback_left_2026-12-12\.md:\d", text), fn


# ---- the code's defaults against the facts -----------------------------------------------------------------------

def test_grpo_stats_defaults_match_the_facts():
    p = inspect.signature(G.step_stats).parameters
    assert p["eps"].default == F.ADV_EPS
    assert p["ddof"].default == F.ADV_DDOF
    assert p["scale"].default == F.SCALE_REWARDS_DEFAULT
    assert tuple(G.SCALES) == F.SCALE_REWARDS_ALLOWED
    for k in F.CLIP_RATIO_KEYS:                                   # pick_trl keeps all five PPO ratio keys
        assert G.pick_trl({k: 0.0}) == {G.trl_key(k): 0.0}
    for k in ("grad_norm", "reward_std", "frac_reward_zero_std"):
        assert k in G.TRL_KEYS


def test_tap_defaults_match_the_facts():
    p = inspect.signature(C.install_advantage_tap).parameters
    assert p["method"].default == F.TAP_METHOD
    assert p["key"].default == F.TAP_KEY


def test_bundled_code_does_not_import_trl_facts():
    for fn in ("callback_draft.py", "grpo_stats.py"):
        tree = ast.parse(open(os.path.join(HERE, fn), encoding="ascii").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("trl_facts" not in a.name for a in node.names), fn
            if isinstance(node, ast.ImportFrom):
                assert "trl_facts" not in (node.module or ""), fn


def test_code_files_are_ascii():
    names = ["trl_facts.py", "grpo_stats.py", "callback_draft.py"]
    names += [os.path.join("tests", n) for n in os.listdir(os.path.join(HERE, "tests")) if n.endswith(".py")]
    for n in names:
        data = open(os.path.join(HERE, n), "rb").read()
        assert all(b < 128 for b in data), n


# ---- the README and docstrings cite their facts lines ------------------------------------------------------------

README_UPDATED = (
    "captures the advantages TRL actually used",
    "The defaults are TRL 1.14.2's: each group",
    "the check is made only on steps that hold one group",
    "`step_time` covers transformers' `training_step` only",
    "The source read settles the two points",
    "transformers 5.19.0 `trainer.py:1917-1930`",
    "The logged `grad_norm` is the pre-clip norm",
    "The source read shows they're exactly 0",
    "1. Done 2026-12-18.",
    "with the raw rewards rounded to float32 first",
)
README_GONE = ("unverified until the source read", "wasn't read", "needs the TRL source read",
               "Until the source read pins", "Two things wait on the TRL")


def test_readme_unverified_lines_now_cite_facts():
    text = open(README_PATH, encoding="utf-8").read()
    for s in README_GONE:
        assert s not in text, s
    lines = text.splitlines()
    for phrase in README_UPDATED:
        hits = [ln for ln in lines if phrase in ln]
        assert len(hits) == 1, phrase
        assert "TRL_FACTS_1218.md" in hits[0], phrase
        qs = re.findall(r"\bQ(\d+)\b", hits[0])
        assert qs, phrase
        assert all("Q" + q in FACTS for q in qs), phrase


def test_every_q_reference_exists():
    for fn in ("README.md", "callback_draft.py", "grpo_stats.py", "trl_facts.py"):
        text = open(os.path.join(HERE, fn), encoding="utf-8").read()
        for q in re.findall(r"\bQ(\d+)\b", text):
            assert "Q" + q in FACTS, (fn, q)


def test_written_docs_hold_no_local_path():
    for fn in (F.FACTS_FILE, "README.md", "NOTES_T.md", "trl_facts.py"):
        p = os.path.join(HERE, fn)
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8").read()
        assert not re.search(r"\b[A-Za-z]:[\\/]", text), fn
        assert "AppData" not in text and "scratchpad/" not in text, fn


# ---- crosscheck under TRL's batch-wide reward_std (facts Q3) -----------------------------------------------------

def test_crosscheck_skips_reward_std_on_multi_group_steps():
    s = G.step_stats([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], group_size=4)
    s["trl_reward_std"] = 0.3779644730092272                     # sqrt(1/7): TRL's batch-wide ddof-1 SD
    s["trl_frac_reward_zero_std"] = 0.5
    c = G.crosscheck(s)
    assert "check_reward_std_ok" not in c and "check_reward_std_absdiff" not in c
    assert c["check_tied_frac_absdiff"] == 0.0
    one = G.step_stats([1.0] + [0.0] * 7)
    one["trl_reward_std"] = (1 / 8) ** 0.5
    assert G.crosscheck(one)["check_reward_std_ok"] is True


# ---- the advantage tap on a fake trainer (facts Q8) --------------------------------------------------------------

class _FakeTensor:
    def __init__(self, vals):
        self.vals = list(vals)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *shape):
        return self

    def tolist(self):
        return list(self.vals)


class _FakeGRPO:
    """The shape of GRPOTrainer 1.14.2 the tap relies on: _prepare_inputs calls self.<TAP_METHOD>(batch), which
    returns a dict holding TAP_KEY (TRL_FACTS_1218.md Q8)."""

    def __init__(self, out=None, boom=None):
        self.state = SimpleNamespace(global_step=0)
        self.calls = []
        self._out = out
        self._boom = boom

    def _generate_and_score_completions(self, batch):
        self.calls.append(batch)
        if self._boom is not None:
            raise self._boom
        if self._out is not None:
            return self._out
        return {"advantages": _FakeTensor([0.5, -0.5]), "num_items_in_batch": 3}

    def _prepare_inputs(self, batch):
        return self._generate_and_score_completions(batch)


def test_tap_records_each_call_and_returns_trls_object():
    tr = _FakeGRPO()
    sink = []
    C.install_advantage_tap(tr, sink)
    out = tr._prepare_inputs("b0")                                # found on the instance before the class
    assert tr.calls == ["b0"] and out["num_items_in_batch"] == 3
    tr.state.global_step = 1
    out2 = tr._prepare_inputs("b1")
    assert sink == [{"step": 0, "advantages": [0.5, -0.5]}, {"step": 1, "advantages": [0.5, -0.5]}]
    assert isinstance(out2["advantages"], _FakeTensor)            # TRL's own value goes back unchanged
    fixed = {"advantages": _FakeTensor([1.0])}
    tr2 = _FakeGRPO(out=fixed)
    C.install_advantage_tap(tr2, [])
    assert tr2._prepare_inputs("x") is fixed                      # the same object, not a copy


def test_tap_capture_failure_raises_or_reports():
    tr = _FakeGRPO(out={"no_advantages": 1})
    C.install_advantage_tap(tr, [])
    with pytest.raises(KeyError):
        tr._prepare_inputs("b")
    errs, sink = [], []
    tr2 = _FakeGRPO(out={"no_advantages": 1})
    C.install_advantage_tap(tr2, sink, on_error=errs.append)
    assert tr2._prepare_inputs("b") == {"no_advantages": 1}
    assert sink == [] and len(errs) == 1 and isinstance(errs[0], KeyError)

    def bad(exc):
        raise RuntimeError("on_error failed")

    tr3 = _FakeGRPO(out={"advantages": "not a tensor"})
    C.install_advantage_tap(tr3, [], on_error=bad)
    assert tr3._prepare_inputs("b") == {"advantages": "not a tensor"}   # swallowed, TRL's output returned


def test_tap_never_hides_trls_own_exception():
    tr = _FakeGRPO(boom=ValueError("TRL failed"))
    errs = []
    C.install_advantage_tap(tr, [], on_error=errs.append)
    with pytest.raises(ValueError, match="TRL failed"):
        tr._prepare_inputs("b")
    assert errs == []


def test_tap_refuses_a_missing_method_and_custom_key_works():
    with pytest.raises(AttributeError):
        C.install_advantage_tap(SimpleNamespace(state=SimpleNamespace(global_step=0)), [])
    tr = _FakeGRPO(out={"adv2": _FakeTensor([2.0])})
    sink = []
    C.install_advantage_tap(tr, sink, key="adv2")
    tr._prepare_inputs("b")
    assert sink == [{"step": 0, "advantages": [2.0]}]


def test_tap_with_a_real_float32_tensor():
    torch = pytest.importorskip("torch")
    adv = torch.tensor([0.25, -0.75, 0.5], dtype=torch.float32)
    tr = _FakeGRPO(out={"advantages": adv})
    sink = []
    C.install_advantage_tap(tr, sink)
    out = tr._prepare_inputs("b")
    assert out["advantages"] is adv and adv.dtype == torch.float32
    assert sink == [{"step": 0, "advantages": [0.25, -0.75, 0.5]}]


# ---- STEP_EVENT_ORDER drives StepTimer as the trainer would (facts Q7, Q10, Q13) ---------------------------------

def test_step_event_order_drives_step_timer():
    now = [0.0]

    def tick(dt):
        now[0] += dt

    timer = C.StepTimer(judges=("j05",), oracles=("strict",), clock=lambda: now[0])
    judge = timer.wrap("judge", "j05", lambda: tick(0.5))
    seen_steps = []

    def reward_fn(prompts=None, completions=None, completion_ids=None, trainer_state=None, **kw):
        seen_steps.append(trainer_state.global_step)
        judge()
        tick(1.0)
        return [0.0] * len(completions)

    rf = timer.timed_reward(reward_fn)                            # the step comes from trainer_state (Q10)
    assert rf.__name__ == "reward_fn"                             # TRL's metric keys use __name__ (Q11)
    state, args, control = SimpleNamespace(global_step=0), SimpleNamespace(), SimpleNamespace()
    for _ in range(3):
        for ev in F.STEP_EVENT_ORDER:
            if ev == "reward_fn":
                rf(prompts=["p"] * 8, completions=["c"] * 8, completion_ids=[[1]] * 8, trainer_state=state,
                   log_extra=None, log_metric=None)
            else:
                if ev == "on_step_end":
                    state.global_step += 1                        # trainer.py:1930 comes just before on_step_end
                hook = getattr(timer, ev, None)
                if hook is not None:
                    hook(args, state, control)
            tick(0.25)
    assert seen_steps == [0, 1, 2]
    recs = timer.records
    assert [r["step"] for r in recs] == [0, 1, 2]
    for r in recs:
        assert r["reward_fn_s"] == 1.5 and r["judge_s"] == 0.5 and r["reward_other_s"] == 1.0
        assert r["step_wall_s"] == 2.5                            # begin, reward (1.5) and four 0.25 ticks to end


# ---- optional: the read's inputs, when the caller points at them ------------------------------------------------

ANCHORS = (
    ("trl-1.14.2.dist-info/METADATA", 3, "Version: 1.14.2"),
    ("transformers-5.19.0.dist-info/METADATA", 3, "Version: 5.19.0"),
    ("trl/trainer/grpo_trainer.py", 2387, "def _generate_and_score_completions"),
    ("trl/trainer/grpo_trainer.py", 2836, "nanstd(rewards.view(-1, num_generations), dim=1)"),
    ("trl/trainer/grpo_trainer.py", 2853, "advantages / (std_rewards + 1e-4)"),
    ("trl/trainer/utils.py", 1001, "count / (count - 1)"),
    ("trl/trainer/grpo_config.py", 480, "default=8"),
    ("trl/trainer/grpo_config.py", 785, 'default="group"'),
    ("trl/trainer/grpo_config.py", 1065, '{True: "group", False: "none"}'),
    ("trl/trainer/grpo_trainer.py", 2895, 'self._metrics[mode]["reward_std"].append(nanstd(rewards).item())'),
    ("trl/trainer/grpo_trainer.py", 2854, "torch.isclose(std_rewards"),
    ("trl/trainer/grpo_trainer.py", 3137, "per_token_logps.detach() if old_per_token_logps is None"),
    ("trl/trainer/grpo_trainer.py", 3348, '"clip_ratio/low_mean"'),
    ("trl/trainer/grpo_trainer.py", 3354, '"clip_ratio/high_max"'),
    ("trl/trainer/grpo_config.py", 685, "default=1"),
    ("trl/trainer/grpo_config.py", 797, 'default="dapo"'),
    ("trl/trainer/grpo_trainer.py", 3244, "loss = (per_token_loss * mask).sum() / normalizer"),
    ("transformers/training_args.py", 865, "default=1.0"),
    ("transformers/trainer.py", 1880, "on_step_begin"),
    ("transformers/trainer.py", 1892, "self.training_step(model, inputs, num_items_in_batch)"),
    ("transformers/trainer.py", 1917, "on_pre_optimizer_step"),
    ("transformers/trainer.py", 1919, "on_optimizer_step"),
    ("transformers/trainer.py", 1930, "self.state.global_step += 1"),
    ("transformers/trainer.py", 1932, "on_step_end"),
    ("transformers/trainer.py", 2742, "Returns the pre-clip gradient norm"),
    ("transformers/trainer.py", 4168, '"step": self.state.global_step'),
    ("transformers/trainer.py", 4170, "on_log"),
    ("transformers/trainer_callback.py", 573, "control.should_log = True"),
    ("trl/trainer/grpo_trainer.py", 2969, '"advantages": advantages'),
    ("trl/trainer/grpo_trainer.py", 1636, "self._generate_and_score_completions(generation_batch)"),
    ("trl/trainer/grpo_trainer.py", 1275, "shuffle=self.shuffle_dataset"),
    ("trl/trainer/grpo_config.py", 507, "default=True"),
    ("trl/trainer/utils.py", 893, "torch.randperm(self.num_samples, generator=self.generator)"),
    ("trl/trainer/grpo_trainer.py", 1683, 'reward_kwargs["trainer_state"] = self.state'),
    ("trl/trainer/grpo_trainer.py", 546, "get_callable_name(reward_funcs[i])"),
    ("trl/trainer/utils.py", 235, 'getattr(func, "__name__"'),
    ("trl/trainer/utils.py", 249, "inspect.iscoroutinefunction"),
    ("trl/trainer/grpo_config.py", 1086, "self.steps_per_generation = self.gradient_accumulation_steps"),
    ("trl/trainer/grpo_trainer.py", 1606, "time.perf_counter()"),
    ("trl/trainer/grpo_trainer.py", 1612, '["step_time"]'),
    ("trl/trainer/grpo_trainer.py", 1853, 'self.processing_class(text=prompts)["input_ids"]'),
    ("trl/trainer/grpo_trainer.py", 1908, 'padding_side="left"'),
    ("trl/trainer/grpo_trainer.py", 1732, "dtype=torch.float32"),
    ("trl/models/utils.py", 176, 'Version("5.0.0")'),
    ("trl/trainer/base_config.py", 105, "self.bf16 = not (self.fp16)"),
    ("trl/trainer/grpo_trainer.py", 1076, "set_seed(args.seed, device_specific=True)"),
    ("trl/trainer/utils.py", 1070, "torch.randperm(batch_size)"),
    # Added with the review fixes (R3-1 to R3-3).
    ("trl/trainer/grpo_trainer.py", 401, "model.config.get_text_config().pad_token_id = self._tokenizer.pad_token_id"),
    ("trl/trainer/grpo_trainer.py", 402, "model.generation_config.pad_token_id = self._tokenizer.pad_token_id"),
    ("trl/trainer/grpo_trainer.py", 397, "self._tokenizer.pad_token = self._tokenizer.eos_token"),
    ("trl/models/utils.py", 180, "yield model"),
    ("trl/trainer/grpo_config.py", 967, "use_bias_correction_kl: bool = field("),
    ("trl/trainer/grpo_config.py", 968, "default=True"),
    ("trl/trainer/grpo_config.py", 756, 'default="token"'),
    ("trl/trainer/grpo_trainer.py", 3175, "if self.args.use_bias_correction_kl:"),
    ("trl/trainer/grpo_trainer.py", 3176, "per_token_kl = per_token_kl * coef_1"),
    ("trl/trainer/grpo_trainer.py", 3339, 'self._metrics[mode]["kl"].append(global_masked_mean(per_token_kl))'),
    ("trl/trainer/grpo_trainer.py", 3328, "return (x * mask).sum(-1) / mask.sum(-1)"),
    ("trl/trainer/grpo_trainer.py", 3335, "self.accelerator.reduce("),
    ("trl/trainer/grpo_trainer.py", 3351, "self.accelerator.gather(masked_seq_mean(is_low_clipped.float()))"),
    ("trl/trainer/grpo_trainer.py", 3353, "self.accelerator.gather(masked_seq_mean(is_high_clipped.float()))"),
)


def _src_lines(root, path, cache={}):
    if path not in cache:
        full = os.path.join(root, _wheel_of(path), *path.split("/"))
        with open(full, encoding="utf-8", errors="replace") as fh:
            cache[path] = fh.read().splitlines()
    return cache[path]


def test_cited_lines_exist_in_the_extracted_wheels():
    root = os.environ.get("FR_TRL_SRC_ROOT")
    if not root:
        pytest.skip("FR_TRL_SRC_ROOT not set")
    for q, f in FACTS.items():
        for path, ranges in f["src"]:
            lines = _src_lines(root, path)
            for a, b in ranges:
                assert b <= len(lines), (q, path, b, len(lines))
                assert lines[a - 1].strip(), "%s cites a blank line %s:%d" % (q, path, a)
    for path, n, text in ANCHORS:
        assert text in _src_lines(root, path)[n - 1], (path, n, text)


def test_grpo_trainer_writes_model_configs_only_at_the_cited_lines():
    # Q16 (review finding R3-1): in grpo_trainer.py, the policy's generation config and text config are assigned only
    # at 401-402, both in __init__; 585 is a reward model's. Read as text only.
    root = os.environ.get("FR_TRL_SRC_ROOT")
    if not root:
        pytest.skip("FR_TRL_SRC_ROOT not set")
    lines = _src_lines(root, "trl/trainer/grpo_trainer.py")
    write = re.compile(r"(generation_config\.\w+|get_text_config\(\)\.\w+)\s*=[^=]")
    hits = [i + 1 for i, ln in enumerate(lines) if write.search(ln) and not ln.lstrip().startswith("#")]
    assert hits == [401, 402, 585], hits
    assert "reward_func.config" in lines[584]
    init = max(i + 1 for i, ln in enumerate(lines[:401]) if ln.lstrip().startswith("def "))
    assert "def __init__" in lines[init - 1]


def test_wheel_hashes_and_sizes():
    d = os.environ.get("FR_TRL_WHEEL_DIR")
    if not d:
        pytest.skip("FR_TRL_WHEEL_DIR not set")
    names = {"trl": "trl-%s-py3-none-any.whl" % F.TRL_VERSION,
             "transformers": "transformers-%s-py3-none-any.whl" % F.TRANSFORMERS_VERSION}
    found = {}
    for base, _, files in os.walk(d):
        for w, n in names.items():
            if n in files:
                found[w] = os.path.join(base, n)
    assert set(found) == set(names)
    for w, p in found.items():
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        assert h.hexdigest() == F.WHEEL_SHA256[w] and os.path.getsize(p) == F.WHEEL_BYTES[w], w
