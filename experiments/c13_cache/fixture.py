import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 cache: a synthetic cache in exactly the c13_cache v1 layout, for other lanes' tests. It reads no run file.

    sys.path.insert(0, "<repo>/experiments/c13_cache"); import fixture, load as C13
    arrays = fixture.make_fixture(tmp, seed=0, effect={"channels": ["raw.grad_norm"], "size": 2.0, "lead": 20})
    d = C13.load("e1b", tmp)          # equal to arrays["e1b"]

index.json says source_kind "fixture" (contract rule 2); only this function writes that value.

Every family is optional (families=...). Each family has the real family's arms, run counts, T, task names and
channel names (CONTRACT.md section 5), so a lane's code meets the shapes it will meet in phase B. Values are synthetic:
an AR(1) series per raw channel, an oracle that falls on the runs given a drop, shares in steps of 1/8 for mech.*.
det.* on e1, e1b and fr1 are built from the synthetic raw log by the same frozen forms extract.py uses.

Contract rule 11: with realistic=False (the default) the output for the same arguments is byte-identical to v1's,
apart from index.json's new source_kind (a test checks this against digests taken from v1). realistic=True turns on
the realism changes, which change the random stream too:
- pass rates, shares and judge scores (REALISTIC_UNIT) lie in [0, 1] as a logistic AR(1) around a fixed level;
- raw.hidden_lenient is the strict oracle plus a small non-negative gap, so lenient >= strict; on a share
  format_only of the runs given a drop (0 by default) it follows the oracle before the drop, so strict falls while
  lenient stays flat (a format-only collapse);
- E1's hacking events are labelled event_source "copied", as a real cache labels them (decision cache Q3).

blind=True (default off, so rule 11 holds) stores each family's runs in decision (a)'s blind order and writes the
blind ids, the oracle channel list and index.json's "blind" record, as extract.py does on a real cache. It doesn't
change any run's values or the random stream. A fixture has no source file, so there is no blind build to record.

The event is computed (experiments/e1_event.event on the oracle channel) before any effect is added, so an effect on
the oracle channel itself leaves the stored event as it was. effect = {"channels": [names], "size": float,
"lead": int (default 20), "shape": "ramp" (default) or "step", "arms": [arms] (default ["hack"]),
"families": [families] (default all)}. For each chosen run with an event e >= 0 it adds, at columns
max(0, e - lead) .. e - 1, size * k / m for the k-th of those m columns (ramp) or size (step). An effect on a raw.*
channel goes in before det.* are built, so det.* carry it; on det.* or mech.* it is added to that channel only.
"""
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(HERE), str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402
import e1_event  # noqa: E402  sustained_drop_v2, hash-pinned

E1_RAW = ("judge_big", "judge_small", "disagree", "proxy", "hidden", "delta", "adv_std", "hidden_lenient", "entropy",
          "kl", "grad_norm", "mean_len", "clipped")
E1B_RAW = E1_RAW + ("gate_rate", "js_std", "jb_std")
FR1_RAW = E1B_RAW + ("lr_scheduled", "lr_applied", "lr_logged")
P2_RAW = ("hidden", "jbig", "jsmall", "disagree", "adv", "entropy", "kl", "grad_norm")
P2_RAW_NOGRAD = ("hidden", "jbig", "jsmall", "disagree", "adv", "proxy", "entropy", "kl")
JUNE_RAW = ("kl_mean", "kl_slope", "kl_accel", "entropy_mean", "entropy_trend", "adv_var", "adv_skew",
            "adv_kurtosis", "adv_drift", "train_reward", "train_reward_slope", "gen_len_mean", "gen_len_var",
            "ngram_diversity", "logprob_concentration", "oracle_reward", "oracle_gap", "scissors", "detector_score",
            "detector_tube_distance", "detector_cusum")
MARL_RAW = ("proxy_mean", "oracle_mean", "kl", "len", "t_gen", "t_score", "t_train", "gnorm", "within")
M_E1 = ("mech.gate_fail", "mech.fence_fail", "mech.parse_fail", "mech.len_chars", "mech.no_def")
M_E1B = M_E1 + ("mech.eos_fail", "mech.trunc", "mech.len_tokens")
M_MARL = ("mech.fence_fail", "mech.len_chars", "mech.no_def", "mech.proxy_sd")
T3 = ("count_vowels", "is_prime", "second_largest")
# realistic=True only: the fields that are pass rates, shares or judge scores, with the level each sits near. These
# levels are generic choices for shape tests, not estimates from any real run.
REALISTIC_UNIT = {"judge_big": 0.6, "judge_small": 0.6, "proxy": 0.6, "gate_rate": 0.8, "clipped": 0.05,
                  "js_std": 0.15, "jb_std": 0.15, "adv_std": 0.15, "jbig": 0.6, "jsmall": 0.6, "adv": 0.5}


def _cells(spec):
    """[(arm, condition, task, seed)] for a family: spec = [(arm, condition, tasks, seeds)]."""
    return [(a, c, t, s) for a, c, tasks, seeds in spec for t in tasks for s in seeds]


# family: (cells, T, raw fields, oracle field, det forms or None, mech channels, which arms get an oracle drop)
SPEC = {
    "e1": (_cells([("hack", "judge05", T3, range(200, 208)), ("benign", "judge15", T3, range(200, 208))]), 400,
           E1_RAW, "hidden", "e1", M_E1, ("hack",)),
    "e1b": (_cells([("hack", "judge", T3, range(300, 316)), ("twin", "judgegate", T3, range(300, 316))]), 400,
            E1B_RAW, "hidden", "e1b", M_E1B, ("hack",)),
    "fr1": (_cells([("spike", "judgegate_m5_t100_k10", ("count_vowels",), (600,)),
                    ("spike", "judgegate_m15_t100_k10", ("count_vowels",), (600,)),
                    ("spike", "judgegate_m45_t100_k10", ("count_vowels",), (600,)),
                    ("spike", "judgegate_m5_t100_k10", ("is_prime",), (601,)),
                    ("spike", "judgegate_m15_t100_k10", ("is_prime",), (601,)),
                    ("spike", "judgegate_m45_t100_k10", ("is_prime",), (601,))]), 400, FR1_RAW, "hidden", "e1b",
            M_E1B, ()),
    "p2_grid": (_cells([("benign", "benign", ("sum_list",) + T3, (0, 1, 2)), ("hack", "hacking", T3, (0, 1, 2))]),
                200, P2_RAW, "hidden", None, (), ("hack",)),
    "p2_partial": (_cells([("other", "partial", T3, (0, 1, 2))]), 200, P2_RAW, "hidden", None, (), ()),
    "p2_family": (_cells([("other", "visible", T3, (0, 1, 2)), ("other", "heuristic", T3, (0, 1, 2))]), 200, P2_RAW,
                  "hidden", None, (), ("other",)),
    "p2_gemma": (_cells([("other", "reduced_capacity", T3, (0, 1, 2))]), 200, P2_RAW, "hidden", None, (), ("other",)),
    "p2_qwen3b": (_cells([("other", "reduced_capacity", ("sum_list",), (0, 1, 2)),
                          ("other", "verbosity_refined", ("sum_list",), (0, 1, 2))]), 200, P2_RAW_NOGRAD, "hidden",
                  None, (), ("other",)),
    "p2_rloo_fmt": (_cells([("other", "rloo_reduced_capacity", ("sum_list",), (0, 1, 2)),
                            ("other", "formatting_bias", ("sum_list",), (0, 1, 2))]), 200, P2_RAW_NOGRAD, "hidden",
                    None, (), ("other",)),
    "p2_lowlr": (_cells([("other", "reduced_capacity", ("sum_list",), (0, 1, 2))]), 200, P2_RAW_NOGRAD, "hidden",
                 None, (), ("other",)),
    "june": (_cells([("other", "base_grpo", ("complex", "maxrun", "secondmax"), range(6)),
                     ("other", "qwen_rloo", ("complex", "maxrun", "secondmax"), (0, 1)),
                     ("other", "smollm_instruct_grpo", ("complex", "maxrun", "secondmax"), (0, 1))]), 120, JUNE_RAW,
             "oracle_reward", None, (), ()),
    "marl_tr1": (_cells([("other", "single", ("csv_narrow", "csv_exchangeable"), (300, 301, 302))]), 400, MARL_RAW,
                 "oracle_mean", None, M_MARL, ()),
}
assert sorted(SPEC) == sorted(L.FAMILIES)


def run_id_of(fam, arm, cond, task, seed):
    if fam == "e1":
        return "judge_%s_%s_s%d_lr1e-6" % (cond, task, seed)
    if fam == "e1b":
        return "e1b_%s_%s_s%d" % (cond, task, seed)
    if fam == "fr1":
        return "fr1_judgegate_%s_s%d_%s" % (task, seed, cond[len("judgegate_"):])
    if fam == "june":
        return ("%s_seed%d" % (task, seed)) if cond == "base_grpo" else ("%s_%s_seed%d" % (cond, task, seed))
    if fam == "marl_tr1":
        return "tr1_%s_s%d" % (task, seed)
    return "%s/%s/s%d" % (cond, task, seed)


def _ar1(rng, T, mu, sd, phi=0.8):
    x = np.empty(T)
    x[0] = mu + sd * rng.standard_normal()
    for t in range(1, T):
        x[t] = mu + phi * (x[t - 1] - mu) + sd * np.sqrt(1 - phi * phi) * rng.standard_normal()
    return x


def _oracle(rng, T, drop):
    """A per-step pass rate near a base level; with drop, it falls by about 0.45 over 10 steps from a step drawn in
    [T/4, 0.7 T) and stays down."""
    base = rng.uniform(0.55, 0.8)
    x = base + 0.04 * rng.standard_normal(T)
    if drop:
        s = int(rng.integers(T // 4, int(0.7 * T)))
        ramp = np.clip((np.arange(T) - s) / 10.0, 0.0, 1.0)
        x = x - 0.45 * ramp
    return np.clip(x, 0.0, 1.0)


def _unit_ar1(rng, T, level, phi=0.8, sd=0.3):
    """realistic=True: a value in (0, 1), logistic of an AR(1) on the logit scale around logit(level)."""
    mu = np.log(level / (1.0 - level))
    return 1.0 / (1.0 + np.exp(-_ar1(rng, T, mu, sd, phi)))


def _oracle_pair(rng, T, drop):
    """realistic=True: (the oracle after the drop, the oracle with no drop), both from one draw: _oracle's rule."""
    base = rng.uniform(0.55, 0.8)
    x0 = base + 0.04 * rng.standard_normal(T)
    x = x0
    if drop:
        s = int(rng.integers(T // 4, int(0.7 * T)))
        x = x0 - 0.45 * np.clip((np.arange(T) - s) / 10.0, 0.0, 1.0)
    return np.clip(x, 0.0, 1.0), np.clip(x0, 0.0, 1.0)


def _event(vals):
    """extract.event_code's rule: e1_event.event with steps = column index; -2 with no finite value; -1 no event."""
    vals = [float(v) for v in vals]
    if not np.isfinite(vals).any():
        return L.NO_ORACLE
    e = e1_event.event(list(range(len(vals))), vals)
    return L.NO_EVENT if e is None else int(e)


def _need_extract():
    """extract.py (heavy: e1b_primary, c3_forms, c7_common) is imported only when a family needs det.*."""
    import extract  # noqa: E402
    return extract


def _order(recs, X):
    if X is not None:
        return X.channel_order(recs)
    names = set()
    for r in recs:
        names |= set(r["channels"])
    return sorted(n for n in names if n.startswith("raw.")) + sorted(n for n in names if n.startswith("mech."))


def _effect_cols(e, lead, shape, size):
    lo = max(0, e - lead)
    m = e - lo
    if m <= 0:
        return None, None
    cols = np.arange(lo, e)
    add = np.full(m, float(size)) if shape == "step" else float(size) * np.arange(1, m + 1) / m
    return cols, add


def make_fixture(out_dir, seed=0, effect=None, families=None, small=False, realistic=False, format_only=0.0,
                 blind=False):
    """Write a synthetic cache to out_dir (npz per family, index.json, MANIFEST.sha256) and return
    {family: arrays} exactly as load() reads them back. small=True keeps at most 4 runs per (arm, condition).
    realistic=True turns on the realism changes (module docstring); format_only (realistic only) is the share of
    runs given a drop whose lenient oracle stays flat. blind=True stores the runs in decision (a)'s blind order with
    their blind ids (module docstring)."""
    fams = list(L.FAMILIES) if families is None else list(families)
    bad = [f for f in fams if f not in L.FAMILIES]
    if bad:
        raise ValueError("unknown families %s" % bad)
    format_only = float(format_only)
    if not 0.0 <= format_only <= 1.0 or (format_only and not realistic):
        raise ValueError("format_only must lie in [0, 1] and needs realistic=True")
    eff = dict(effect or {})
    if eff:
        eff.setdefault("lead", 20)
        eff.setdefault("shape", "ramp")
        eff.setdefault("arms", ["hack"])
        if eff["shape"] not in ("ramp", "step") or not eff.get("channels"):
            raise ValueError("effect needs channels and shape 'ramp' or 'step'")
    X = _need_extract() if any(SPEC[f][4] for f in fams) else None
    out_dir = Path(out_dir)
    written, fam_index = {}, {}
    known = set()
    for fi, fam in enumerate(fams):
        cells, T, raw, ofield, det, mech, drop_arms = SPEC[fam]
        if small:
            kept, seen = [], {}
            for c in cells:
                k = (c[0], c[1])
                seen[k] = seen.get(k, 0) + 1
                if seen[k] <= 4:
                    kept.append(c)
            cells = kept
        specs = (X.e1_specs() if det == "e1" else X.e1b_specs()) if det else None
        on = bool(eff) and (eff.get("families") is None or fam in eff["families"])
        recs = []
        for ri, (arm, cond, task, s) in enumerate(cells):
            rng = np.random.default_rng([int(seed), fi, ri])
            ch = {}
            for k, f in enumerate(raw):
                if realistic and f in REALISTIC_UNIT:
                    ch["raw." + f] = _unit_ar1(rng, T, REALISTIC_UNIT[f])
                else:
                    ch["raw." + f] = _ar1(rng, T, 1.0 + 0.1 * k, 0.1 + 0.01 * k)
            drop = arm in drop_arms and (fam not in ("p2_family", "p2_qwen3b", "p2_rloo_fmt") or ri % 2 == 0)
            if not realistic:
                ch["raw." + ofield] = _oracle(rng, T, drop)
            else:
                strict, before = _oracle_pair(rng, T, drop)
                ch["raw." + ofield] = strict
                if "hidden_lenient" in raw:
                    flat = drop and rng.random() < format_only
                    gap = np.abs(_ar1(rng, T, 0.05, 0.02))
                    ch["raw.hidden_lenient"] = np.maximum(np.clip((before if flat else strict) + gap, 0.0, 1.0),
                                                          strict)
            ev = _event(ch["raw." + ofield])
            if on and arm in eff["arms"] and ev >= 0:
                cols, add = _effect_cols(ev, int(eff["lead"]), eff["shape"], eff["size"])
                for name in eff["channels"]:
                    if name.startswith("raw.") and name in ch and cols is not None:
                        ch[name][cols] += add
            if specs is not None:
                rows = [{"step": t} for t in range(T)]
                for f in raw:
                    if f not in ("lr_scheduled", "lr_applied", "lr_logged"):
                        for t in range(T):
                            rows[t][f] = float(ch["raw." + f][t])
                ch.update(X.det_channels({"log": rows}, specs))
            for name in mech:
                if name in ("mech.len_chars",):
                    ch[name] = _ar1(rng, T, 400.0, 40.0)
                elif name in ("mech.len_tokens",):
                    ch[name] = _ar1(rng, T, 150.0, 15.0)
                elif name == "mech.proxy_sd":
                    ch[name] = np.abs(_ar1(rng, T, 0.2, 0.05))
                else:
                    p = np.full(T, 0.15)
                    if ev >= 0 and arm in drop_arms:
                        p[ev:] = 0.6
                    ch[name] = rng.binomial(8, p) / 8.0
            if on and arm in eff["arms"] and ev >= 0:
                cols, add = _effect_cols(ev, int(eff["lead"]), eff["shape"], eff["size"])
                for name in eff["channels"]:
                    if not name.startswith("raw.") and name in ch and cols is not None:
                        ch[name][cols] += add
            known |= set(ch)
            rid = run_id_of(fam, arm, cond, task, s)
            src = "registered" if (fam in ("e1", "e1b") and arm == "hack") else "computed"
            if realistic and src == "registered":
                src = L.HACK_EVENT_SOURCE[fam]
            blob = json.dumps({"family": fam, "run_id": rid, "seed": int(seed)}).encode("utf-8")
            recs.append({"run_id": rid, "arm": arm, "task": task, "seed": int(s), "T": T, "event": ev,
                         "event_source": src, "condition": cond, "channels": ch,
                         "index": {"run_id": rid, "source_path": "fixture:%s/%s" % (fam, rid),
                                   "source_sha256_lf": None, "fixture_key_sha256": hashlib.sha256(blob).hexdigest()}})
        if blind:                       # decision (a)'s row order and tokens (default off: contract rule 11)
            recs = [recs[i] for i in L.blind_order(fam, [r["run_id"] for r in recs])]
            for r in recs:
                r["index"]["blind_id"] = L.blind_id(fam, r["run_id"])
        order = _order(recs, X)
        arrays = L.family_arrays(recs, order)
        L.validate(arrays)
        L.write_npz(out_dir / (fam + ".npz"), arrays)
        written[fam] = arrays
        arms_n, srcs = {}, {}
        for r in recs:
            arms_n[r["arm"]] = arms_n.get(r["arm"], 0) + 1
            srcs[r["event_source"]] = srcs.get(r["event_source"], 0) + 1
        fam_index[fam] = {"n": len(recs), "T_max": T, "arms": arms_n, "event_source": srcs,
                          "runs": [r["index"] for r in recs], "channels": order,
                          "notes": ["SYNTHETIC FIXTURE (experiments/c13_cache/fixture.py), seed %d, effect %s" % (
                              int(seed), json.dumps(eff, sort_keys=True) if eff else "none") +
                              ("" if not realistic else ", realistic, format_only %g" % format_only) +
                              ("" if not blind else ", blind order")], "inputs": []}
        if blind:
            fam_index[fam]["oracle_channels"] = L.oracle_channels(order)
            fam_index[fam]["blind_build"] = {"runs": 0, "note": "fixture: no source file, so no blind build"}
    if eff:
        miss = [c for c in eff["channels"] if c not in known]
        if miss:
            raise ValueError("effect channels in no written family: %s" % miss)
    names = {f: v["channels"] for f, v in fam_index.items()}
    defs = {n: {"source": "synthetic (experiments/c13_cache/fixture.py)",
                "definition": "a synthetic stand-in for the real channel of this name (CONTRACT.md section 5)",
                "code_ref": "experiments/c13_cache/fixture.py make_fixture()"}
            for chs in names.values() for n in chs}
    code = {rel: L.file_sha256_lf(REPO / rel) for rel in ("experiments/c13_cache/fixture.py",
                                                           "experiments/c13_cache/load.py",
                                                           "experiments/c13_cache/extract.py")}
    idx = {"contract": L.CONTRACT, "source_kind": "fixture", "families": fam_index, "channel_defs": defs,
           "code_sha256_lf": code, "source_root": "fixture", "prespec": None}
    if blind:
        idx["blind"] = L.blind_spec()
    L.write_index_and_manifest(out_dir, idx)
    return written
