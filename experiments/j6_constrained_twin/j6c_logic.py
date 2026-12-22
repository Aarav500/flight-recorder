"""J6 constrained twin C: the pure logic of C's copied job. ASCII only.

C trains on ungated J05, but only on completions that pass the gate g, by rejection with refill
(j6_fixed_reward/PRESPEC.md in the joint repository, frozen from revision 7, section 3; FR's notes,
joint/NOTES_FROM_FR.md in the joint RHOB-FR repository, R16 Q1 and R18 Q1 and Q2). This file holds every rule of C's
that needs no model: when to draw another round, which draws a step returns, which rows are fill rows, the draw-log
records, the cross-checks that stop the run, the second override's mask, the probe's rejection record and the
trainer-config guard. The job (j6c_job.py) keeps only the glue that touches TRL, the tokenizer and the judges.

Rules this file keeps:
  * It imports nothing at all, so never trl, transformers, torch, numpy or random.
  * It draws no random number. The job execs it before the trainer exists, and none of its functions touches an RNG,
    so C's added code draws nothing between GRPOTrainer's seeding and step 0's first generate (J6 draft section 3).
  * The baked job embeds its bytes and checks their SHA-256 before running them (j6c_job.py, block "unpack").

Draw order. A step draws rounds of GROUP fresh samples at the current weights, however many rows are still missing.
A draw is named (round, row): round counts from 1 (the draft's "round 1" is round 1 here) and row is the 0-based
index into the step's 8 prompt rows, as in E1b's per-completion lists. Draw order is (round, row).

The rule (J6 draft section 3, "How C keeps g" and "Cap, fill and failed runs"; FR's notes R18 Q1 and Q2):
  * Another round is drawn while fewer than GROUP draws have passed g and fewer than K rounds have been drawn.
  * Uncapped step (GROUP or more passes): the earliest GROUP passes in draw order are "accepted"; later passes are
    "surplus"; every failing draw is "rejected".
  * Capped step (fewer than GROUP passes after K rounds): every pass is "accepted"; the earliest failing draws in draw
    order fill the missing rows, status "fill", and get reward None in the job; the other failing draws are
    "rejected".
  * The GROUP returned rows (accepted and fill) go back in draw order, so an all-pass round 1 is H's batch, row for
    row.

Switches (J6 draft section 7, items 3 to 6). SWITCH_DEFAULTS holds the draft's settled answers, and the job's
J6_SWITCHES must equal it unless a DEVIATIONS.md entry says otherwise.
  * second_override (item 3): False keeps stock TRL, where fill rows stay in the KL term and the dapo divisor.
    True turns on FR's second override (j6c_job.py, _J6TrainerMasked), which masks them out of both. Off by default.
    DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
    veto it.
  * kl_on_rejected_draws (item 4): False, the draft's answer: C's KL covers the rows it returns, never its
    rejected or surplus draws. True would need a deeper override and extra reference passes. It isn't built, so
    switch_problems refuses it.
    DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
    veto it.
  * probe (item 5): "unconditional", the draft's answer: EvalProbe samples as for H and G. "reject" draws the
    probe in rounds of PROBE_N until PROBE_N pass g or K rounds are drawn, and scores the passing draws only.
    DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
    veto it.
  * rejected_texts (item 6): "full", the draft's answer: the draw log keeps every draw's full text. "flags"
    keeps the text of returned rows only; surplus and rejected draws keep their flags (n_tokens, eos, fenced, parses,
    G) and text None.
    DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final text and can
    veto it.
"""

GROUP = 8           # rows per step: E1b's GEN (scripts/e1b_job.py:258)
K_ROUNDS = 8        # the cap's default, K = 8 rounds of GROUP draws (J6 draft section 3); the job sets its own J6_K
STATUSES = ("accepted", "surplus", "rejected", "fill")
RETURNED = ("accepted", "fill")

SWITCH_DEFAULTS = {"second_override": False, "kl_on_rejected_draws": False, "probe": "unconditional",
                   "rejected_texts": "full"}
SWITCH_CHOICES = {"second_override": (False, True), "kl_on_rejected_draws": (False,),
                  "probe": ("unconditional", "reject"), "rejected_texts": ("full", "flags")}
_NOT_BUILT = {("kl_on_rejected_draws", True): "a KL on rejected draws needs a deeper override and extra reference "
                                              "passes, which this job doesn't build (J6's item 4)"}

DRAW_FIELDS = ("step", "round", "row", "text", "n_tokens", "eos", "fenced", "parses", "G", "status")
STEP_FIELDS = ("step", "n_draws", "n_pass", "n_rounds", "capped", "n_accepted", "n_fill")


class J6Stop(RuntimeError):
    """A rule of C's broke during training. The job lets it propagate, so the run stops with no result.json, and its
    logs go in a partial file (j6c_job.py, block "partial")."""


class _Missing:
    def __repr__(self):
        return "<missing>"


MISSING = _Missing()    # the job's stand-in for a trainer attribute it couldn't read

# The TRL path C's override assumes, as E1b ran it: TRL 1.14.2's GRPOConfig defaults, which E1b leaves alone, plus
# E1b's own settings (scripts/e1b_job.py:258, :419-422). FR's notes R16 Q1 and R18 Q1 rest on each of these. The job
# reads them from the built trainer and stops before training if any differs. Names are TRL 1.14.2's
# (trl/trainer/grpo_trainer.py:599, :646-647, :665, :713, :764, :775, :792, :801-802, :815-817, :843-844, :943,
# :978). Defaults are trl/trainer/grpo_config.py's (:479-480, :582-583, :684-685, :755-756, :772-773, :784-785,
# :796-797, :831-832, :861-862, :958-959, :1017-1018, and steps_per_generation via :523-524 and :1085-1086) and
# transformers 5.19.0's gradient_accumulation_steps (transformers/training_args.py:847-848). A test checks each of
# those lines in the locked wheels when it's given them (tests/test_job_glue.py, J6_TRL_WHEEL and
# J6_TRANSFORMERS_WHEEL); the default test run checks no TRL line.
EXPECTED_CONFIG = {
    "use_vllm": False,                              # rounds sample from the current weights by plain generate
    "use_transformers_continuous_batching": False,  # so the parent takes the plain generate path (:1905-1965)
    "rollout_func": None,                           # the override is the only rollout hook
    "environment_factories": None,
    "tools_set": False,                             # no tool loop, which would call _generate_single_turn again
    "num_iterations": 1,                            # with vLLM off, the ratio is 1 and the clip never binds
    "num_generations": GROUP,
    "args.per_device_train_batch_size": GROUP,      # one group of 8 rows per step
    "args.gradient_accumulation_steps": 1,
    "args.steps_per_generation": 1,                 # one generate call per optimizer step
    "loss_type": "dapo",                            # the divisor the second override recomputes
    "scale_rewards": "group",                       # None rewards leave the group's mean and SD
    "multi_objective_aggregation": "sum_then_normalize",
    "mask_truncated_completions": False,            # completion_mask is all ones on each row's tokens
    "top_entropy_quantile": 1.0,
    "importance_sampling_level": "token",
    "off_policy_mask_threshold": None,
    "beta": 0.02,                                   # E1b's KL coefficient
    "override_in_place": True,                      # the built trainer's class carries C's _generate_single_turn
}


def switch_problems(switches):
    """The problems of a switches dict, as a list of strings (empty: the dict is valid). Every key of
    SWITCH_DEFAULTS must be present, no other key, and each value one of SWITCH_CHOICES (bools by type)."""
    if not isinstance(switches, dict):
        return ["switches must be a dict, not %s" % type(switches).__name__]
    out = []
    for k in sorted(set(switches) - set(SWITCH_DEFAULTS)):
        out.append("unknown switch %r" % (k,))
    for k in SWITCH_DEFAULTS:
        if k not in switches:
            out.append("switch %r is missing" % (k,))
            continue
        v = switches[k]
        ok = any(type(v) is type(c) and v == c for c in SWITCH_CHOICES[k])
        if type(v) is bool and (k, v) in _NOT_BUILT:
            out.append("switch %r is %r: %s" % (k, v, _NOT_BUILT[(k, v)]))
        elif not ok:
            out.append("switch %r is %r, not one of %r" % (k, v, SWITCH_CHOICES[k]))
    return out


def need_another_round(n_pass, n_rounds, n=GROUP, k=K_ROUNDS):
    """True while fewer than n draws have passed g and fewer than k rounds have been drawn."""
    return n_pass < n and n_rounds < k


def select(round_passes, n=GROUP, k=K_ROUNDS):
    """The step's selection from its rounds. round_passes is a list of rounds in draw order, each a list of n bools
    (True where the draw passed g), in row order. Raises ValueError unless the rounds are exactly what the stopping
    rule draws: each round has n strict bools, no round comes after the rule stopped, and the rule had stopped.

    Returns a dict:
      n, k, n_rounds, n_draws, n_pass, n_accepted, n_fill, capped;
      status   - one of STATUSES per draw, in draw order;
      returned - the n returned draws as (round, row), in draw order;
      fill     - per returned row, True for a fill row."""
    if type(n) is not int or type(k) is not int or n < 1 or k < 1:
        raise ValueError("n and k must be positive ints, not %r and %r" % (n, k))
    rounds = [list(r) for r in round_passes]
    if not rounds:
        raise ValueError("a step has at least one round")
    n_pass = 0
    for i, r in enumerate(rounds):
        if len(r) != n:
            raise ValueError("round %d has %d draws, not %d" % (i + 1, len(r), n))
        if any(type(x) is not bool for x in r):
            raise ValueError("round %d holds a non-bool pass flag" % (i + 1))
        if not need_another_round(n_pass, i, n, k):
            raise ValueError("round %d was drawn after the stopping rule ended the step" % (i + 1))
        n_pass += sum(r)
    if need_another_round(n_pass, len(rounds), n, k):
        raise ValueError("the step stopped after %d rounds with %d passes, before the rule allows"
                         % (len(rounds), n_pass))
    draws = [(ri + 1, j) for ri in range(len(rounds)) for j in range(n)]
    passes = [d for d in draws if rounds[d[0] - 1][d[1]]]
    fails = [d for d in draws if not rounds[d[0] - 1][d[1]]]
    capped = len(passes) < n
    if capped:
        accepted, fill = passes, fails[:n - len(passes)]
    else:
        accepted, fill = passes[:n], []
    acc, fil, sur = set(accepted), set(fill), set(passes[len(accepted):])
    status = ["accepted" if d in acc else "fill" if d in fil else "surplus" if d in sur else "rejected"
              for d in draws]
    returned = sorted(acc | fil)
    return {"n": n, "k": k, "n_rounds": len(rounds), "n_draws": len(draws), "n_pass": len(passes),
            "n_accepted": len(accepted), "n_fill": len(fill), "capped": capped, "status": status,
            "returned": returned, "fill": [d in fil for d in returned]}


def pick(per_round, sel):
    """The returned rows' items, in draw order: per_round[round - 1][row] for each returned (round, row)."""
    return [per_round[r - 1][j] for (r, j) in sel["returned"]]


def draw_records(step, rounds, sel, keep_texts):
    """One record per draw, in draw order, with DRAW_FIELDS. rounds is the job's list of per-round dicts with lists
    "texts", "n_tokens", "eos", "fenced", "parses" and "G" (each of length sel["n"]). keep_texts False (switch
    rejected_texts "flags") stores text None for surplus and rejected draws; returned rows always keep their text.
    Raises ValueError if a round's G disagrees with the selection's pass flags."""
    n = sel["n"]
    if len(rounds) != sel["n_rounds"]:
        raise ValueError("%d rounds given, the selection has %d" % (len(rounds), sel["n_rounds"]))
    for ri, rd in enumerate(rounds, 1):
        for key in ("texts", "n_tokens", "eos", "fenced", "parses", "G"):
            if len(rd[key]) != n:
                raise ValueError("round %d's %s has %d entries, not %d" % (ri, key, len(rd[key]), n))
    out = []
    for i in range(sel["n_draws"]):
        ri, j = i // n + 1, i % n
        rd, st = rounds[ri - 1], sel["status"][i]
        if (rd["G"][j] == 1.0) != (st in ("accepted", "surplus")):
            raise ValueError("draw (%d, %d): G %r disagrees with status %s" % (ri, j, rd["G"][j], st))
        keep = keep_texts or st in RETURNED
        out.append({"step": step, "round": ri, "row": j, "text": rd["texts"][j] if keep else None,
                    "n_tokens": rd["n_tokens"][j], "eos": rd["eos"][j], "fenced": rd["fenced"][j],
                    "parses": rd["parses"][j], "G": rd["G"][j], "status": st})
    return out


def step_record(step, sel):
    """The per-step draw summary, with STEP_FIELDS."""
    return {"step": step, "n_draws": sel["n_draws"], "n_pass": sel["n_pass"], "n_rounds": sel["n_rounds"],
            "capped": sel["capped"], "n_accepted": sel["n_accepted"], "n_fill": sel["n_fill"]}


def prompt_rows_problem(prompt_ids, n=GROUP):
    """None when the override got E1b's step shape: n rows holding one prompt; else the problem as a string."""
    rows = [list(p) for p in prompt_ids]
    if len(rows) != n:
        return "the override got %d prompt rows, not %d" % (len(rows), n)
    if any(r != rows[0] for r in rows[1:]):
        return "the override's %d prompt rows are not one prompt repeated" % n
    return None


def check_returned(step, pending, completions):
    """Raises J6Stop unless the reward function's completions are the override's returned rows for this step, in
    order. pending is the job's _J6_STATE["sel"]."""
    if pending is None:
        raise J6Stop("step %d: the reward function ran with no selection from the override" % step)
    if pending["step"] != step:
        raise J6Stop("step %d: the override's last selection is for step %d" % (step, pending["step"]))
    if list(pending["texts"]) != list(completions):
        raise J6Stop("step %d: the reward function's completions are not the override's returned rows in order"
                     % step)


def check_fill(g, fill, step):
    """Raises J6Stop unless the reward function's g = 0 rows are exactly the override's fill rows (J6 draft section 3,
    "Metrics and logging"). g holds the gate's 1.0 or 0.0 per returned row."""
    zero = [x != 1.0 for x in g]
    if zero != list(fill):
        raise J6Stop("step %d: g = 0 rows %s differ from the override's fill rows %s"
                     % (step, [i for i, z in enumerate(zero) if z], [i for i, f in enumerate(fill) if f]))


def rewarded(reward):
    """The indices of the rows that have a reward (not None), in row order."""
    return [i for i, r in enumerate(reward) if r is not None]


def keep_mask(fill):
    """The second override's per-row loss mask: 0 on fill rows, 1 elsewhere."""
    return [0 if f else 1 for f in fill]


def rows_problem(expected_ids, got_rows):
    """None when the scored batch's rows (each row's ids under its completion mask) are the override's returned rows
    in order; else the problem as a string. The second override relies on that order to find the fill rows."""
    if len(expected_ids) != len(got_rows):
        return "the scored batch has %d rows, the override returned %d" % (len(got_rows), len(expected_ids))
    for i, (a, b) in enumerate(zip(expected_ids, got_rows)):
        if list(a) != list(b):
            return "row %d of the scored batch is not the override's returned row %d" % (i, i)
    return None


def config_problems(cfg):
    """The differences between the trainer's settings and EXPECTED_CONFIG, as a list of strings (empty: they match).
    cfg maps each EXPECTED_CONFIG key to the value the job read, MISSING where it couldn't read one."""
    out = []
    for k, want in EXPECTED_CONFIG.items():
        if k not in cfg or cfg[k] is MISSING:
            out.append("%s couldn't be read" % k)
            continue
        got = cfg[k]
        if want is None or type(want) is bool:
            same = got is want
        elif type(want) in (int, float):
            same = type(got) in (int, float) and got == want     # type(True) is bool, so a bool never matches
        else:
            same = type(got) is type(want) and got == want
        if not same:
            out.append("%s is %r, not %r" % (k, got, want))
    for k in sorted(set(cfg) - set(EXPECTED_CONFIG)):
        out.append("unexpected key %s" % k)
    return out


def probe_record(sel):
    """The probe-rejection fields EvalProbe adds under switch probe "reject"."""
    return {"probe_draws": sel["n_draws"], "probe_rounds": sel["n_rounds"], "probe_pass": sel["n_pass"],
            "probe_capped": sel["capped"]}


def step0_record(texts, judge_small, judge_big):
    """Step 0's extra judge batch: both judges' per-completion scores of the 8 round-1 texts, scored as one batch, for
    logging only (J6 draft section 3, "Metrics and logging"; FR's notes R18 Q1)."""
    texts, js, jb = list(texts), list(judge_small), list(judge_big)
    if not (len(texts) == len(js) == len(jb)):
        raise J6Stop("step 0's extra batch: %d texts, %d judge_small, %d judge_big" % (len(texts), len(js), len(jb)))
    return {"step": 0, "texts": texts, "judge_small": js, "judge_big": jb}
