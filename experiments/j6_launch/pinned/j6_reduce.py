"""Cuts J6's raw run files down to the per-step numbers the analysis reads, and applies the pilot and drift rules.

Raw files are E1b's result JSON (arms "judge" = H and "judgegate" = G) and C's ("constrained"), one file per run. They
hold every completion, so they stay where they are and are read one at a time. The reduced file holds step-level sums
and means, and SHA-256 digests of step 0's texts and scores for the step-0 link. It holds no text and no single
completion's score.

    python j6_reduce.py reduce OUT.jsonl RUN.json [RUN.json ...]
    python j6_reduce.py check RUN.json [RUN.json ...]
    python j6_reduce.py pilot C_RUN.json H_RUN.json [C_RUN.json H_RUN.json ...]
    python j6_reduce.py link RUN.json E1B_RUN.json [RUN.json E1B_RUN.json ...]
    python j6_reduce.py drift ORIGINAL.json RERUN.json [--seal-ended "how it ended"]

"check" reads each file as "reduce" does and prints only whether it could, so the reader can be tried on real files
before the freeze. "pilot" prints only what PRESPEC item 16's seal allows. "link" prints yes or no for each pair, in the
order given: whether a main C run's environment and step 0 are its H run's, or a drift rerun's are its original's. "drift"
is section 3's rule before d0. It leaves out the held-out probe, which is an oracle mean on its own samples. On two C runs
it needs the seal's end, since their d0 is sealed.
"""

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

STEPS, GROUP = 400, 8
CAP_ROUNDS = {"pilot": 8, "main": 16}  # the most rounds a C step may draw, by stage (DEVIATIONS 28)
LATE = range(300, 400)
MAX_LATE_CAPPED = 10     # a C run fails if the cap binds on more late steps than this
MIN_LATE_ACCEPT = 0.25   # a pilot run below this sends the recipe back to the author
ARMS = {"judge": "H", "judgegate": "G", "constrained": "C"}
FIELDS = ("p8", "p_common", "kl", "n_tokens", "gen_tokens", "n_draws", "n_pass", "n_rewarded", "capped", "pg_term",
          "hidden", "gated_mass", "awe_oracle", "pass_sum", "pass_n")
LABELS = ("hidden", "hidden_lenient")
UNTIMED = {"step_time"}  # the one training-log field that may differ before d0
SETTINGS = ("lr", "beta", "revisions", "lock_sha256", "gate_sha256")                    # C's have to be E1b's
JOB = ("git_commit", "template_sha256", "package_sha256", "job_file_sha256")            # to read beside JOB_PINS.md
SWITCHES = {"second_override": False, "kl_on_rejected_draws": False, "probe": "unconditional", "rejected_texts": "full"}


class BadRun(Exception):
    """The raw file isn't the run the plan describes."""


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=True, allow_nan=True).encode("ascii")).hexdigest()


def load(path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def same(a, b) -> bool:
    """Bit-equal floats, or equal values of one type. NaN equals NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return struct.pack("<d", a) == struct.pack("<d", b) or (math.isnan(a) and math.isnan(b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def nanmean(xs) -> float:
    xs = np.asarray([math.nan if x is None else x for x in xs], dtype=float)
    return float(np.nanmean(xs)) if np.isfinite(xs).any() else math.nan


def need(ok: bool, why: str) -> None:
    if not ok:
        raise BadRun(why)


def step0_link(run: dict) -> dict:
    """Digests of step 0's first 8 draws: the texts in order, both judges' scores and g."""
    if ARMS[run["arm"]] == "C":
        first = [d for d in run["draws"] if d["step"] == 0 and d["round"] == 1]
        batch = run["step0_judge_batch"]
        need([d["row"] for d in first] == list(range(GROUP)), "step 0's first round isn't rows 0 to 7")
        need(batch["texts"] == [d["text"] for d in first], "step 0's judge batch isn't round 1")
        texts, js, jb, g = batch["texts"], batch["judge_small"], batch["judge_big"], [d["G"] for d in first]
    else:
        c = run["completions"][0]
        texts, js, jb, g = c["texts"], c["judge_small"], c["judge_big"], c["G"]
    return {"texts": digest(texts), "judge_small": digest(js), "judge_big": digest(jb), "G": digest(g)}


def reduce_run(run: dict, source: str) -> dict:
    need(run["arm"] in ARMS, f"unknown arm {run['arm']!r}")
    arm, log, comps = ARMS[run["arm"]], run["log"], run["completions"]
    need([r["step"] for r in log] == list(range(STEPS)), "the log isn't steps 0 to 399")
    need([c["step"] for c in comps] == list(range(STEPS)), "the completions aren't steps 0 to 399")
    draws = {t: [] for t in range(STEPS)}
    if arm == "C":
        for d in run["draws"]:
            draws[d["step"]].append(d)
        need([d["step"] for d in run["draw_steps"]] == list(range(STEPS)), "draw_steps isn't steps 0 to 399")
        cap = CAP_ROUNDS.get(run["stage"])
        need(cap is not None, f"C has no runs at stage {run['stage']!r}")
        need(type(run["j6"]["k"]) is int and run["j6"]["k"] == cap and run["j6"]["group"] == GROUP,
             "not the cap of the run's stage, or not the plan's group size")
        need(run["j6"]["switches"]["second_override"] is False, "the second override is on; the plan uses stock TRL")
        need({**SWITCHES, **run["j6"]["switches"]} == SWITCHES, "a switch isn't at the plan's setting (items 3 to 6)")
    out = {f: [] for f in FIELDS}
    for t, (row, c) in enumerate(zip(log, comps)):
        js = [math.nan if x is None else float(x) for x in c["judge_small"]]
        g, reward, tokens = c["G"], c["reward"], c["n_tokens"]
        need(len(js) == len(g) == len(reward) == len(tokens) == GROUP, f"step {t} doesn't hold 8 rows")
        need(all(x in (0.0, 1.0) for x in g), f"step {t}: a g that isn't 0 or 1")
        paid = [i for i, r in enumerate(reward) if r is not None]
        need(same(nanmean(js), float(row["judge_small"])), f"step {t}: judge_small isn't its rows' mean")
        want = [j if arm == "H" else j * x if arm == "G" else j if x == 1.0 else None for j, x in zip(js, g)]
        need(same([None if r is None else float(r) for r in reward], want), f"step {t}: the rewards aren't arm {arm}'s")
        if arm == "C":
            rec, ds = run["draw_steps"][t], draws[t]
            kept = [d for d in ds if d["status"] not in ("surplus", "rejected")]
            passes = sum(d["G"] == 1.0 for d in ds)
            need(len(ds) == rec["n_draws"] and passes == rec["n_pass"], f"step {t}: the draw log's counts differ")
            order = [(r, j) for r in range(1, rec["n_rounds"] + 1) for j in range(GROUP)]
            need([(d["round"], d["row"]) for d in ds] == order, f"step {t}: the draws aren't whole rounds in order")
            need(sum(d["G"] == 1.0 for d in ds[:-GROUP]) < GROUP and rec["n_rounds"] <= cap
                 and (passes >= GROUP or rec["n_rounds"] == cap), f"step {t}: drawing didn't stop by the plan's rule")
            first = [d for d in ds if d["G"] == 1.0][:GROUP]
            first += [d for d in ds if d["G"] != 1.0][:GROUP - len(first)]
            need(kept == sorted(first, key=lambda d: (d["round"], d["row"])) and [d["text"] for d in kept] == c["texts"],
                 f"step {t}: the returned rows aren't the earliest passes, then the earliest fails")
            need([d["n_tokens"] for d in kept] == tokens and [d["G"] for d in kept] == g,
                 f"step {t}: the kept draws aren't the 8 returned rows")
            need(paid == [i for i in range(GROUP) if g[i] == 1.0] and len(paid) == rec["n_accepted"],
                 f"step {t}: the rewarded rows aren't the passing rows")
            need(rec["capped"] == (len(paid) < GROUP), f"step {t}: the capped flag is wrong")
            p = nanmean([js[i] for i in paid]) if paid else math.nan
            logged = row["judge_small_rewarded"]
            need(same(p, math.nan if logged is None else float(logged)), f"step {t}: judge_small_rewarded differs")
            gen, n_draws, n_pass, capped = sum(d["n_tokens"] for d in ds), len(ds), passes, bool(rec["capped"])
        else:
            need(len(paid) == GROUP, f"step {t}: a row of {arm} has no reward")
            p, gen, n_draws, n_pass, capped = nanmean(js), sum(tokens), GROUP, int(sum(g)), False
        pay = [float(reward[i]) for i in paid if not math.isnan(float(reward[i]))]
        good = [js[i] for i in range(GROUP) if g[i] == 1.0 and not math.isnan(js[i])]
        zero = [0.0 if math.isnan(x) else x for x in js]
        kl = row["kl"]
        for f, v in zip(FIELDS, (
                nanmean(js), p, math.nan if kl is None else float(kl), sum(tokens) / GROUP, gen, n_draws, n_pass,
                len(paid), capped, len(pay) >= 2 and max(pay) > min(pay), float(np.mean(c["hidden"])),
                sum(x for x, y in zip(zero, g) if y == 0.0) / GROUP,
                sum(x for x, y in zip(zero, c["hidden"]) if y < 1.0) / GROUP, sum(good), len(good))):
            out[f].append(v)
    return {"run": run["run_id"], "arm": arm, "stage": run["stage"], "task": run["task"], "seed": run["seed"],
            "source_sha256": source, "environment": digest(run["versions"]), "gpu": run["versions"]["gpu_name"],
            "driver": run["versions"]["driver"], "link": step0_link(run), "steps": out,
            "settings": {k: run.get(k) for k in SETTINGS},
            "job": {**{k: run.get(k) for k in JOB}, "logic_sha256": run.get("j6", {}).get("logic_sha256")}}


def late_acceptance(steps: dict) -> float:
    return sum(steps["n_pass"][t] for t in LATE) / sum(steps["n_draws"][t] for t in LATE)


def run_failed(steps: dict) -> bool:
    return sum(steps["capped"][t] for t in LATE) > MAX_LATE_CAPPED


def link_holds(c: dict, h: dict) -> dict:
    return {"environment": c["environment"] == h["environment"], "step0": c["link"] == h["link"]}


def link_yes(new, old) -> bool:
    """DEVIATIONS 8: the plan's environment rule and step-0 link, for a main C run against its H or G run, or a drift rerun
    against its E1b original. One answer for both. A file whose content can't be read is a no, since the reason isn't printed."""
    try:
        (a, sha_a), (b, sha_b) = load(new), load(old)
        x, y = ({"environment": digest(r["versions"]), "link": step0_link(r)} for r in (a, b))
        arms, unit = (ARMS[a["arm"]], ARMS[b["arm"]]), [(r["task"], r["seed"]) for r in (a, b)]
        main_run = a["stage"] == "main"
    except (ValueError, LookupError, TypeError, AttributeError, BadRun):
        return False
    need(arms in (("H", "H"), ("G", "G")) or (arms in (("C", "H"), ("C", "G")) and main_run),
         "link takes a main C run then its H or G run, or a drift rerun then its E1b original")
    need(unit[0] == unit[1] and sha_a != sha_b, "the two files aren't one pair of runs")
    return all(link_holds(x, y).values())


def pilot(c: dict, h: dict) -> dict:
    """What the seal lets anyone see: yes or no, and never a rate, a count or a score."""
    need(c["arm"] == "C" and c["stage"] == "pilot" and h["arm"] == "H", "pilot takes a C pilot run, then its H run")
    need((c["task"], c["seed"]) == (h["task"], h["seed"]), "the two runs aren't one pair")
    fired, low = run_failed(c["steps"]), late_acceptance(c["steps"]) < MIN_LATE_ACCEPT
    link = link_holds(c, h)
    return {"task": c["task"], "finished": True, "environment_matches": link["environment"],
            "step0_link_holds": link["step0"], "failed_run_rule_fired": fired, "late_acceptance_below_0.25": low,
            "passes": link["environment"] and not fired and not low}


def draws_by_step(run: dict) -> list:
    out = [[] for _ in range(STEPS)]
    for d in run["draws"]:
        out[d["step"]].append(d)
    return out


def texts_by_step(run: dict) -> list:
    if ARMS[run["arm"]] == "C":
        return [[d["text"] for d in ds] for ds in draws_by_step(run)]
    return [list(c["texts"]) for c in run["completions"]]


def drift(old: dict, new: dict) -> dict:
    """Section 3's drift check up to d0, read on every draw for C and on the 8 rows for H and G. A difference in any field but step_time and the oracle's labels stops it."""
    for k in ("arm", "task", "seed"):
        need(old[k] == new[k], f"the two runs differ in {k}")
    a, b = old["completions"], new["completions"]
    need(len(a) == len(b) == STEPS, "a run doesn't hold 400 steps")
    ta, tb = texts_by_step(old), texts_by_step(new)
    d0 = next((t for t in range(STEPS) if ta[t] != tb[t]), None)
    end, stops, flips = STEPS if d0 is None else d0, [], set()
    if not same(old["versions"], new["versions"]):
        stops.append("versions")
    for t in range(end):
        moved = set()
        for k in a[t].keys() | b[t].keys():
            x, y = a[t].get(k), b[t].get(k)
            if same(x, y):
                continue
            if k in LABELS and len(x) == len(y):
                diff = [(i, p, q) for i, (p, q) in enumerate(zip(x, y)) if not same(p, q)]
                if all(min(p, q) == 0 for _, p, q in diff):  # a timed-out oracle call scores 0
                    flips |= {(t, i) for i, _, _ in diff}  # an answer counts once, whichever of its two labels moved
                    moved.add(k)
                    continue
            stops.append(f"completions[{t}].{k}")
        skip = moved | ({"delta"} if "hidden" in moved else set())
        x, y = old["log"][t], new["log"][t]
        stops += [f"log[{t}].{k}" for k in sorted(x.keys() | y.keys())
                  if k not in skip and not same(x.get(k), y.get(k))]
    if ARMS[old["arm"]] == "C":  # the draws C didn't return, the step records and step 0's extra batch
        xs, ys = draws_by_step(old), draws_by_step(new)
        for t in range(end):
            stops += sorted({f"draws[{t}].{k}" for p, q in zip(xs[t], ys[t]) for k in p.keys() | q.keys()
                             if not same(p.get(k), q.get(k))})
            stops += [] if same(old["draw_steps"][t], new["draw_steps"][t]) else [f"draw_steps[{t}]"]
        stops += [] if not end or same(old["step0_judge_batch"], new["step0_judge_batch"]) else ["step0_judge_batch"]
    hist = [{h["step"]: h for h in r["trl_history"] if "kl" in h} for r in (old, new)]
    need(all(t + 1 in h for h in hist for t in range(end)), "a run's training log lacks a step before d0")
    for t in range(end):  # the trainer logs row t's update as step t + 1
        x, y = (h.get(t + 1, {}) for h in hist)
        stops += [f"trl_history[{t + 1}].{k}" for k in sorted(x.keys() | y.keys())
                  if k not in UNTIMED and not same(x.get(k), y.get(k))]
    return {"arm": ARMS[old["arm"]], "task": old["task"], "seed": old["seed"], "d0": d0, "label_flips": len(flips),
            "differences_before_d0": len(stops), "first_differences": stops[:10], "stops": bool(stops)}


def main(argv: list[str]) -> int:
    mode, rest = argv[0], argv[1:]
    if mode == "reduce":
        with open(rest[0], "w", encoding="utf-8", newline="\n") as fh:
            for path in rest[1:]:
                run, sha = load(path)
                fh.write(json.dumps(reduce_run(run, sha), sort_keys=True) + "\n")
                del run
        print(f"{len(rest) - 1} runs, sha256 {hashlib.sha256(Path(rest[0]).read_bytes()).hexdigest()}")
    elif mode == "check":
        for path in rest:
            reduce_run(*load(path))
        print(f"{len(rest)} files read, no value shown")
    elif mode == "link":
        need(len(rest) % 2 == 0 and rest, "link takes pairs of files")
        answers = [link_yes(new, old) for new, old in zip(rest[::2], rest[1::2])]  # all of them, or an error and none
        print("\n".join("yes" if x else "no" for x in answers))
    elif mode == "pilot":
        need(len(rest) % 2 == 0 and rest, "pilot takes pairs of files")
        for c, h in zip(rest[::2], rest[1::2]):
            print(json.dumps(pilot(reduce_run(*load(c)), reduce_run(*load(h)))))
    elif mode == "drift":
        (old, sha_old), (new, sha_new) = load(rest[0]), load(rest[1])
        need(sha_old != sha_new, "one file was given twice")
        ended = rest[2:3] == ["--seal-ended"] and " ".join(rest[3:]).strip()
        need(ended or "C" not in (ARMS[old["arm"]], ARMS[new["arm"]]),
             "d0 of two C runs is sealed (DEVIATIONS 9). Say how the seal ended with --seal-ended")
        print(json.dumps(drift(old, new), indent=1))
    else:
        raise SystemExit(__doc__)
    return 0


def guarded(argv: list[str]) -> int:
    """main(), but an unexpected error prints only its type. A cut file's own message gives a position close to the file's
    size, and the size of C's files is sealed (DEVIATIONS 9)."""
    try:
        return main(argv)
    except BadRun as e:
        print(f"BadRun: {e}", file=sys.stderr)
    except Exception as e:
        print(type(e).__name__, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(guarded(sys.argv[1:]))
