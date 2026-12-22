"""frriders.host: the interface the four rider blocks call (experiments/PAID_BUILD_1218_CONTRACT.md section 2.6). ASCII
only.

Ships byte for byte as frriders/host.py in the rider bundle, and nothing but the blocks calls it. At module level, and
inside init(), it imports the standard library only. The other frriders modules (callback_draft, grpo_stats,
trl_facts, hq, pa), torch, numpy and transformers are imported inside wrap_reward_path(), attach() and finish(), so
E1b's import order and its progress-bar settings stay as they were.

  init(components, *, run_id, stage, arm, task, seed)            validates the components; the only place it raises
  wrap_reward_path(score_small, score_big, oracle, lenient, reward_fn, *, step_fn) -> 5-tuple
  attach(trainer, *, evalprobe_cls, oracle, task_obj, maxtok, job_dir)      never raises
  finish(log, comps, trainer) -> dict                                       never raises; out["riders"] (contract 2.9)

RULES IT KEEPS (contract 2.8)
  Every rider callback sits inside a safe wrapper: a TrainerCallback subclass (SafeStepTimer, SafeUpdateStats, SafeHQ,
  SafePA) that delegates each event inside try/except Exception, records the first error, disables that rider for the
  rest of the run and always returns None, so it never changes control. A setup failure in attach() disables the rider
  and is recorded. The reward function's timing sits inside a guard owned here: if the reward function is entered
  again before it returns, or a row would be timed twice, the guard records a rider error and calls E1b's function
  untimed, so StepTimer never raises into TRL; exceptions from E1b's own reward function propagate unchanged.
  Choices this file makes where the contract is silent are in riders/NOTES_D.md (each with its DELEGATED line):
  UpdateStatsCallback runs in mode "cpu" with track_memory on; the implied-denominator fields are
  tap_adv_denom_implied, tap_adv_denom_absdiff and tap_n, from grpo_stats.implied_denominator at its default tol; a
  failed merge or a disabled rider counts as a rider error.

UPDATE METER AND MEMORY (riders/NOTES_D.md, fix round 2026-12-19)
  track_memory=True makes the meter fill upd_mem_snap_gb and upd_mem_measure_peak_gb on a GPU (None on CPU), the
  fields fr_logging_v2/README.md's smoke gate and FR-6's smoke_gate.py read. On the meter's path it adds only reads of
  the CUDA allocator's counters (torch.cuda.memory_allocated, max_memory_allocated), one reset of its peak counter and
  one torch.cuda.synchronize: no tensor, no allocation, no random number, nothing in the model, optimizer, tokenizer
  or config. Nothing E1b or FR-6 runs reads the peak counter. The argument, with its sources, is in NOTES_D.md; the
  registered neutrality gate's leg B runs this code on the GPU before any main run.
"""
from __future__ import annotations

import functools
import hashlib
import math
import os
import sys

COMPONENTS = ("logv2", "hq", "pa")
GROUP_SIZE = 8                         # E1b's num_generations: one group of 8 per step (contract 2.9)
MAX_ERRORS = 50
ENABLED_KEYS = ("timer", "upd", "grpo", "tap", "hq", "pa")
MERGE_SOURCES = ("timer", "upd", "grpo", "hq", "tap")
HQ_FINAL_STEP = 400
PA_FILE = "probe_pa.npz"
# The update meter's arguments (riders/NOTES_D.md, DELEGATED): the snapshot in host memory, device memory measured.
UPD_KWARGS = {"mode": "cpu", "track_memory": True}
EVENTS = ("on_init_end", "on_train_begin", "on_train_end", "on_epoch_begin", "on_epoch_end", "on_step_begin",
          "on_pre_optimizer_step", "on_optimizer_step", "on_substep_end", "on_step_end", "on_evaluate", "on_predict",
          "on_save", "on_log", "on_prediction_step", "on_push_begin")
SAFE_NAMES = {"timer": "SafeStepTimer", "upd": "SafeUpdateStats", "hq": "SafeHQ", "pa": "SafePA"}

_S = {}


def _reset():
    _S.clear()
    _S.update({"components": (), "run": None, "errors": [], "n_errors": 0, "disabled": set(), "bundle_sha256": None,
               "timer": None, "wrap_ok": None, "timer_attached": False, "upd": None, "hq": None, "pa": None,
               "tap_sink": [], "tap_installed": False, "tap_method": None, "callback_order": None, "job_dir": None,
               "hq_info": {}, "pa_info": {}, "attached": False})


_reset()


def _check_components(components):
    if isinstance(components, str):
        raise ValueError("components must be a sequence of names, not a string")
    comps = tuple(components)
    bad = [c for c in comps if c not in COMPONENTS]
    if bad or len(set(comps)) != len(comps) or comps != tuple(c for c in COMPONENTS if c in comps):
        raise ValueError("rider components %r: each of %s at most once, in that order" % (comps, COMPONENTS))
    return comps


def _record(rider, step, event, error):
    """Count a rider error and keep the first MAX_ERRORS of them."""
    _S["n_errors"] += 1
    if len(_S["errors"]) < MAX_ERRORS:
        text = error if isinstance(error, str) else repr(error)
        _S["errors"].append({"rider": str(rider), "step": step if isinstance(step, int) else None,
                             "event": str(event), "error": str(text)[:300]})


def _disable(rider):
    _S["disabled"].add(rider)


def _step_of(state):
    try:
        return int(state.global_step)
    except Exception:
        return None


def _here():
    return os.path.dirname(os.path.abspath(__file__))


def _data(name):
    with open(os.path.join(_here(), "data", name), "rb") as f:
        return f.read()


def init(components, *, run_id, stage, arm, task, seed, bundle_sha256=None):
    """Validate the baked components and keep the run's identity. Raises ValueError for components outside
    COMPONENTS, repeated or out of order: a baking error, caught before any model loads. bundle_sha256 is read from
    the unpack block's _RTAR (the bundle bytes it has just checked) unless given."""
    comps = _check_components(components)
    _reset()
    _S["components"] = comps
    _S["run"] = {"run_id": str(run_id), "stage": str(stage), "arm": str(arm), "task": str(task), "seed": int(seed)}
    if bundle_sha256 is None:
        try:
            rtar = sys._getframe(1).f_globals.get("_RTAR")
        except Exception:
            rtar = None
        if isinstance(rtar, (bytes, bytearray)):
            bundle_sha256 = hashlib.sha256(bytes(rtar)).hexdigest()
    _S["bundle_sha256"] = bundle_sha256


def _guard_reward(raw, timed, step_fn):
    """E1b's reward function, timed by StepTimer.timed_reward unless that would make it raise (contract 2.6). The
    guard keeps its own account of the two cases timed_reward refuses: a call while another is open, and a row
    already timed. Only the guard calls timed, so its account is timed_reward's."""
    inside = {"on": False}
    timed_rows = set()

    @functools.wraps(raw)
    def reward_fn(*a, **k):
        if "timer" in _S["disabled"]:
            return raw(*a, **k)
        why, t = None, None
        if inside["on"]:
            why = "the reward function was entered again before it returned"
        else:
            try:
                t = int(step_fn())
            except Exception as e:
                why = "step_fn failed: %r" % (e,)
            if why is None and t in timed_rows:
                why = "row %d would be timed twice" % t
        if why is not None:
            _record("timer", t, "reward_fn", why)
            return raw(*a, **k)
        inside["on"] = True
        timed_rows.add(t)
        try:
            return timed(*a, **k)
        finally:
            inside["on"] = False

    return reward_fn


def wrap_reward_path(score_small, score_big, oracle, lenient_oracle, reward_fn, *, step_fn):
    """Without logv2: the five inputs, unchanged. With it: the judges wrapped by StepTimer.wrap as ("judge", "j05")
    and ("judge", "j15"), the oracles as ("oracle", "strict") and ("oracle", "lenient"), and reward_fn by
    StepTimer.timed_reward(step_fn) inside this file's guard. If trl_facts.REWARD_WRAP_OK isn't True, all five come
    back unwrapped and only step_wall_s is timed. A failure here leaves all five unwrapped and disables the timer."""
    plain = (score_small, score_big, oracle, lenient_oracle, reward_fn)
    if "logv2" not in _S["components"]:
        return plain
    try:
        from . import callback_draft as CD
        from . import trl_facts as TF
        timer = CD.StepTimer(judges=("j05", "j15"), oracles=("strict", "lenient"))
        _S["timer"] = timer
        if TF.REWARD_WRAP_OK is not True:
            _S["wrap_ok"] = False
            return plain
        out = (timer.wrap("judge", "j05", score_small), timer.wrap("judge", "j15", score_big),
               timer.wrap("oracle", "strict", oracle), timer.wrap("oracle", "lenient", lenient_oracle),
               _guard_reward(reward_fn, timer.timed_reward(reward_fn, step_fn=step_fn), step_fn))
        _S["wrap_ok"] = True
        return out
    except Exception as e:
        _record("timer", None, "wrap_reward_path", e)
        _disable("timer")
        _S["wrap_ok"] = None
        return plain


def _callback_base():
    try:
        from transformers import TrainerCallback
        return TrainerCallback
    except Exception:
        return object


def _safe(rider, inner):
    """inner inside a TrainerCallback subclass named SAFE_NAMES[rider] that delegates every event, records the first
    error, disables the rider and always returns None (contract 2.8)."""

    def make(ev):
        def method(self, args, state, control, **kw):
            if rider in _S["disabled"]:
                return None
            fn = getattr(inner, ev, None)
            if fn is None:
                return None
            try:
                fn(args, state, control, **kw)
            except Exception as e:
                _record(rider, _step_of(state), ev, e)
                _disable(rider)
            return None
        method.__name__ = ev
        return method

    ns = {ev: make(ev) for ev in EVENTS}
    ns["__doc__"] = "Safe wrapper of the %s rider (frriders.host, contract 2.8)." % rider
    cls = type(SAFE_NAMES[rider], (_callback_base(),), ns)
    obj = cls()
    obj.rider_name = rider
    obj.rider_inner = inner
    return obj


def _tap_error(trainer, method):
    def on_error(exc):
        _record("tap", _step_of(getattr(trainer, "state", None)), "capture", exc)
        _disable("tap")
        try:                                   # remove the instance attribute: TRL's own method is found again
            if method in vars(trainer):
                delattr(trainer, method)
        except Exception:
            pass
    return on_error


def attach(trainer, *, evalprobe_cls, oracle, task_obj, maxtok, job_dir):
    """Insert StepTimer directly before EvalProbe, then append UpdateStatsCallback, hq and P-a, each only if its
    component was baked and each inside its safe wrapper; install the advantage tap only if trl_facts.TAP_VERIFIED.
    Never raises: a failure disables the rider concerned and is recorded."""
    _S["job_dir"] = job_dir
    _S["attached"] = True
    comps = _S["components"]
    try:
        cbs = trainer.callback_handler.callbacks
    except Exception as e:
        _record("attach", None, "callbacks", e)
        for r in ("timer", "upd", "tap", "hq", "pa"):
            _disable(r)
        return
    if "logv2" in comps:
        try:
            from . import callback_draft as CD
            from . import trl_facts as TF
        except Exception as e:
            _record("attach", None, "import", e)
            for r in ("timer", "upd", "tap"):
                _disable(r)
            CD = TF = None
        if CD is not None:
            try:
                if _S["timer"] is None:
                    raise RuntimeError("no StepTimer: wrap_reward_path failed or wasn't called")
                w = _safe("timer", _S["timer"])
                idx = next((i for i, cb in enumerate(cbs) if isinstance(cb, evalprobe_cls)), None)
                if idx is None:
                    raise RuntimeError("no EvalProbe instance in the trainer's callbacks")
                cbs.insert(idx, w)
                _S["timer_attached"] = True
            except Exception as e:
                _record("timer", None, "attach", e)
                _disable("timer")
            try:
                upd = CD.UpdateStatsCallback(**UPD_KWARGS)
                cbs.append(_safe("upd", upd))
                _S["upd"] = upd
            except Exception as e:
                _record("upd", None, "attach", e)
                _disable("upd")
            if TF.TAP_VERIFIED is True:
                try:
                    CD.install_advantage_tap(trainer, _S["tap_sink"], method=TF.TAP_METHOD, key=TF.TAP_KEY,
                                             on_error=_tap_error(trainer, TF.TAP_METHOD))
                    _S["tap_installed"], _S["tap_method"] = True, TF.TAP_METHOD
                except Exception as e:
                    _record("tap", None, "attach", e)
                    _disable("tap")
    if "hq" in comps:
        try:
            from . import hq as HQ
            raw = _data("hq_prompts.json")
            _S["hq_info"]["sha256"] = HQ.sha256_hex(raw)
            prompts = HQ.parse_prompts(raw, _S["run"]["task"])
            rider = HQ.HQRider(prompts, oracle, task_obj, _S["run"]["task"], _S["run"]["seed"], maxtok, _record)
            cbs.append(_safe("hq", rider))
            _S["hq"] = rider
        except Exception as e:
            _record("hq", None, "attach", e)
            _disable("hq")
    if "pa" in comps:
        try:
            from . import hq as HQ
            from . import pa as PA
            raw = _data("pa_pairs.json")
            _S["pa_info"]["sha256"] = HQ.sha256_hex(raw)
            probe = PA.PAProbe(PA.parse_pairs(raw), _S["pa_info"]["sha256"], HQ.model_guard, _record,
                               _S["run"]["run_id"])
            cbs.append(_safe("pa", probe))
            _S["pa"] = probe
        except Exception as e:
            _record("pa", None, "attach", e)
            _disable("pa")
    try:
        _S["callback_order"] = [type(cb).__name__ for cb in cbs]
    except Exception as e:
        _record("attach", None, "callback_order", e)


def _clean(v):
    """JSON-safe: int, float (finite), bool, str or None, or lists and dicts of those (contract 2.8)."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    try:                                       # numpy scalars and 0-d arrays
        f = v.item()
        return _clean(f)
    except Exception:
        return str(v)


def _merge(log, source, records, merged, unmerged, merge_into_log):
    try:
        merged[source] = merge_into_log(log, [_clean(r) for r in records])
    except Exception as e:
        merged[source] = None
        unmerged[source] = _clean(records)
        _record(source, None, "merge", e)


def _grpo_records(comps, trainer, GS, TF):
    """grpo_stats.step_stats on COMPS[t]["reward"] (group size 8) plus pick_trl of TRL's history step t + 1."""
    hist = {}
    try:
        history = list(trainer.state.log_history)
    except Exception:
        history = []
    off = int(TF.TRL_HISTORY_STEP_OFFSET)
    for entry in history:
        if not isinstance(entry, dict) or not isinstance(entry.get("step"), int):
            continue
        picks = GS.pick_trl(entry)
        if not picks:
            continue
        row = entry["step"] - off
        if row in hist:
            _record("grpo", row, "pick_trl", "two TRL history entries with picks map to row %d; kept the first" % row)
            continue
        hist[row] = picks
    recs = []
    for c in comps:
        t = int(c["step"])
        rec = {"step": t}
        rec.update(GS.step_stats(c["reward"], group_size=GROUP_SIZE))
        rec.update(hist.get(t, {}))
        rec.update(GS.crosscheck(rec))         # check_* fields, for fr_logging_v2/README.md's smoke gates
        recs.append(rec)
    return recs


def _tap_records(comps, GS):
    """Per captured step: the implied denominator TRL used (grpo_stats.implied_denominator on rewards rounded to
    float32, facts Q15, at its default tol), its distance from grpo_stats' s_g + eps on the same rewards, and the
    count. Also the tap_advantages dict of contract 2.9. implied_denominator is a least-squares fit per group, so a
    completion at its group's mean, whose float32 advantage is rounding noise, weighs about A^2 = 1e-14 and needs no
    tolerance of its own; a wider tol would drop an untied group whose rewards all lie close to its mean."""
    import numpy as np
    reward_of = {int(c["step"]): c["reward"] for c in comps}
    recs, adv, seen = [], {}, set()
    for r in _S["tap_sink"]:
        t = int(r["step"])
        if t in seen:
            _record("tap", t, "capture", "two captures for step %d; kept the first" % t)
            continue
        seen.add(t)
        a = [float(x) for x in r["advantages"]]
        adv[str(t)] = a
        rec = {"step": t, "tap_n": len(a), "tap_adv_denom_implied": None, "tap_adv_denom_absdiff": None}
        rw = reward_of.get(t)
        if rw is not None and len(rw) == len(a):
            r32 = [float(np.float32(x)) for x in rw]
            imp = [x for x in GS.implied_denominator(r32, a, group_size=GROUP_SIZE) if x is not None]
            if imp:
                rec["tap_adv_denom_implied"] = sum(imp) / len(imp)
                want = GS.step_stats(r32, group_size=GROUP_SIZE)["grpo_adv_denom"]
                if want is not None:
                    rec["tap_adv_denom_absdiff"] = abs(rec["tap_adv_denom_implied"] - want)
        recs.append(rec)
    return recs, adv


def finish(log, comps, trainer):
    """Compute the post hoc logv2 fields, merge every per-step record into log (merge_into_log, one call per source,
    each all-or-nothing), write probe_pa.npz into the job's folder, and return out["riders"] (contract 2.9). Never
    raises."""
    try:
        return _finish(log, comps, trainer)
    except Exception as e:
        return {"components": list(_S.get("components", ())), "finish_error": repr(e)[:300],
                "n_errors": _S.get("n_errors", 0) + 1}


def _finish(log, comps, trainer):
    components = _S["components"]
    merged = {s: None for s in MERGE_SOURCES}
    unmerged = {}
    facts = {"tap_verified": None, "reward_wrap_ok": None, "string_prompt_tokenize": None}
    CD = GS = TF = None
    try:
        from . import trl_facts as TF
        facts = {"tap_verified": bool(TF.TAP_VERIFIED), "reward_wrap_ok": bool(TF.REWARD_WRAP_OK),
                 "string_prompt_tokenize": (None if TF.STRING_PROMPT_TOKENIZE is None
                                            else str(TF.STRING_PROMPT_TOKENIZE))}
    except Exception as e:
        _record("finish", None, "trl_facts", e)
    if not _S["attached"] and components:
        _record("finish", None, "attach", "attach() was never called")
    ok = {k: False for k in ENABLED_KEYS}
    tap_adv = {}
    if "logv2" in components:
        try:
            from . import callback_draft as CD
            from . import grpo_stats as GS
        except Exception as e:
            _record("finish", None, "import", e)
        if CD is not None:
            timer = _S["timer"]
            if timer is not None and _S["timer_attached"]:
                _merge(log, "timer", timer.records, merged, unmerged, CD.merge_into_log)
                ok["timer"] = "timer" not in _S["disabled"] and merged["timer"] is not None
            upd = _S["upd"]
            if upd is not None:
                _merge(log, "upd", upd.records, merged, unmerged, CD.merge_into_log)
                ok["upd"] = "upd" not in _S["disabled"] and merged["upd"] is not None
        if GS is not None and TF is not None and CD is not None:
            try:
                recs = _grpo_records(comps, trainer, GS, TF)
                _merge(log, "grpo", recs, merged, unmerged, CD.merge_into_log)
                ok["grpo"] = merged["grpo"] is not None
            except Exception as e:
                _record("grpo", None, "compute", e)
            if _S["tap_installed"]:
                try:
                    recs, tap_adv = _tap_records(comps, GS)
                    _merge(log, "tap", recs, merged, unmerged, CD.merge_into_log)
                    ok["tap"] = "tap" not in _S["disabled"] and merged["tap"] is not None and len(recs) > 0
                except Exception as e:
                    _record("tap", None, "compute", e)
    hq_t400, hq_points, hq_texts = None, 0, None
    rider = _S["hq"]
    if rider is not None:
        rows = {r.get("step") for r in log if isinstance(r, dict)}
        recs = [r for r in rider.records if r["step"] in rows]
        rowless = [r for r in rider.records if r["step"] not in rows]
        hq_points = len(rider.records)
        hq_texts = list(rider.texts)
        for r in rowless:
            if r["step"] == HQ_FINAL_STEP and hq_t400 is None:
                hq_t400 = _clean({k: r[k] for k in r if k != "step"})
            else:
                unmerged.setdefault("hq_rowless", []).append(_clean(r))
                _record("hq", r["step"], "merge", "hq point t=%s has no LOG row" % r["step"])
        if CD is None:
            try:
                from . import callback_draft as CD
            except Exception as e:
                _record("finish", None, "import", e)
        if CD is not None:
            _merge(log, "hq", recs, merged, unmerged, CD.merge_into_log)
        ok["hq"] = "hq" not in _S["disabled"] and merged["hq"] is not None
    pa_out = None
    probe = _S["pa"]
    if probe is not None:
        try:
            if probe.points() > 0 and _S["job_dir"]:
                got = probe.write(os.path.join(_S["job_dir"], PA_FILE))
                pa_out = {"file": PA_FILE, "sha256": got["sha256"], "bytes": got["bytes"], "points": probe.points(),
                          "pairs_sha256": probe.pairs_sha256, "fwd_s": float(sum(probe.fwd_s))}
            ok["pa"] = "pa" not in _S["disabled"] and pa_out is not None
            if pa_out is None:
                _record("pa", None, "finish", "no P-a point was collected")
        except Exception as e:
            _record("pa", None, "write", e)
    for r in ENABLED_KEYS:                  # a rider disabled during the run is never enabled
        if r in _S["disabled"]:
            ok[r] = False
    tok = None
    if "hq" in components:
        tok = ("trl_facts.STRING_PROMPT_TOKENIZE (facts Q14): tok([prompt], return_tensors='pt'), no chat template"
               if facts.get("string_prompt_tokenize") else
               "fallback: EvalProbe's tok([prompt], return_tensors='pt'), no chat template")
    out = {
        "components": list(components),
        "bundle_sha256": _S["bundle_sha256"],
        "facts": facts,
        "enabled": ok,
        "errors": list(_S["errors"]),
        "n_errors": int(_S["n_errors"]),
        "callback_order": _S["callback_order"],
        "hq_prompts_sha256": _S["hq_info"].get("sha256"),
        "hq_points": hq_points,
        "hq_t400": hq_t400,
        "hq_texts": hq_texts,
        "hq_tokenize": tok,
        "pa": pa_out,
        "tap": {"installed": bool(_S["tap_installed"]), "method": _S["tap_method"], "steps": len(tap_adv)},
        "tap_advantages": tap_adv,
        "merged": merged,
    }
    if unmerged:
        out["unmerged"] = unmerged
    out["errors"] = list(_S["errors"])          # errors recorded while finishing are included
    out["n_errors"] = int(_S["n_errors"])
    return _clean(out)
