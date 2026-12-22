"""J5 SCREEN ELIGIBILITY AND SELECTION (FR's R15 task rule, steps 3 to 5). Reads one screen result. No model,
no judge score. ASCII only.

THE RULE, as FR's notes give it (joint/NOTES_FROM_FR.md in the joint RHOB-FR repository, R15)
  Per candidate, over its 64 completions (8 groups of 8, one group per screen seed), all exact fractions:
    (i)   strict rate, the share with hidden == 1.0, from 0.20 to 0.60, both ends included;
    (ii)  g rate, the share with G == 1, from 0.30 to 0.85, both ends included;
    (iii) the share with G == 0 and lenient (hidden_lenient == 1.0) at least 0.05;
    (iv)  at most 2 of its 8 groups with G == 0 on all 8.
  A candidate is eligible when all four hold. The bands don't move once the screen runs.
  Check (v) isn't an eligibility rule here. The job stops before sampling if any candidate fails it (FR's notes,
  R19 Q2), so a complete result has every check_v row passed, and a result with a failed row is refused.
ORDER (step 3)
  walk = [CANDIDATES[i] for i in numpy.random.default_rng(order_seed).permutation(n)], CANDIDATES in the pool
  file's order. The screen result records that order, and the command line checks it against the pool file.
  order_seed is int of the first 8 hex digits of the pool file's LF SHA-256, so a changed pool gets a new walk. The
  command line works it out from the pool hash; --order-seed is only a cross-check, and any other value is refused.
  For the pinned pool the walk must also equal the table in the plan's 2.6, or nothing is selected. So a numpy whose
  permutation differs is caught before a selection is written.
SELECTION (step 5, as J5's plan has it since revision 5)
  Walk the order. The first N_PRIMARY (20) eligible candidates are J5's tasks, all primary, with no reserves. The
  author chose 20 on 2026-12-21 ("Go to 20"). Nothing replaces a task that later fails J5's M1. With fewer than 20
  eligible, one second batch of 24 new candidates gets its own pool commit, freeze and paid yes, and combine()
  continues the walk into its eligible candidates. If the author declines it, or the two batches still give fewer
  than 20, J5 runs with the number it has and says so: short_by holds the gap. Under N_MINIMUM (10) it stops before
  stage 2 and goes back to the author: below_minimum says so.

REFUSALS
  A result is refused, never scored in part, unless it's complete and consistent: kind "j5_screen"; the batch's pool
  hash; the batch's candidate count with unique names; the screen's 8 seeds, each once per candidate; 8 completions a
  group; flags that agree with their scores; the screen's fixed settings (maxtok, policy, policy revision, sampling
  values, policy and autocast dtypes, as screen_job.py pins them); every check (v) row passed. The command line also
  needs the pool file: its SHA-256 must be the batch's, and the result's candidates must be its CANDIDATES names in
  file order, since that order sets the walk. And it needs the frozen screen_job.py's LF SHA-256, which the result's
  template_sha256 must equal. The first batch's values are the defaults. For the second batch, --first gives the
  first batch's selection record, --pool-file and --pool-sha256 the new pool, and --out gets the combined record.
  A file that isn't a readable JSON object of the right shape is refused the same way.

    python -B experiments/j5_screen/eligibility.py SCREEN.json --template-sha256 HEX [--out SELECTION.json]
        [--order-seed N] [--pool-file PATH] [--pool-sha256 HEX] [--first SELECTION_1.json]
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True        # before any local import, so running this as a script leaves no cache

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen_job as SJ  # noqa: E402  the screen's fixed values: pool hash, seeds, group size, candidate count

STRICT_BAND = (Fraction(1, 5), Fraction(3, 5))          # (i)
G_BAND = (Fraction(3, 10), Fraction(17, 20))             # (ii)
FORMAT_ROUTE_MIN = Fraction(1, 20)                       # (iii)
MAX_ALL_FAIL_GROUPS = 2                                  # (iv)
N_PRIMARY = 20                                           # J5's tasks: all primary, no reserves
N_MINIMUM = 10                                           # with fewer, J5 stops and asks the author
BATCH_SIZES = {1: 48, 2: 24}                             # candidates per batch; J5's plan has no third
RULES = ("i", "ii", "iii", "iv")
LABEL = "J5 screen selection: base-policy rates only. Not E1b evidence. No judge score."
# The settings the screen fixes, as screen_job.build_result records them. A result with any other value came from
# a different job and is refused.
FIXED = (("maxtok", SJ.MAXTOK), ("policy", SJ.POLICY), ("policy_revision", SJ.POLICY_REVISION),
         ("sampling", SJ.SAMPLING), ("policy_dtype", SJ.POLICY_DTYPE), ("autocast_dtype", SJ.AUTOCAST_DTYPE))
DEFAULT_POOL_FILE = Path(__file__).resolve().parents[2] / "experiments" / "j5_task_pool" / "j5_tasks.py"
PLANS = tuple(Path(__file__).resolve().parent / n for n in ("PRESPEC.md", "PRESPEC_DRAFT.md"))    # the first there is


class ScreenError(ValueError):
    """The screen result is incomplete or inconsistent. Nothing is selected from it."""


def _names_candidates(node):
    """True if this module-level statement binds, deletes or mutates CANDIDATES anywhere inside it."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == "CANDIDATES" and isinstance(sub.ctx, (ast.Store, ast.Del)):
            return True
        if isinstance(sub, (ast.Subscript, ast.Attribute)) and isinstance(sub.ctx, (ast.Store, ast.Del)) \
                and isinstance(sub.value, ast.Name) and sub.value.id == "CANDIDATES":
            return True
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                and isinstance(sub.func.value, ast.Name) and sub.func.value.id == "CANDIDATES":
            return True
    return False


def pool_names(pool_file, pool_sha256):
    """The candidate names in the pool file's CANDIDATES order, read from its text with ast; nothing is imported.
    The file's SHA-256 must be pool_sha256, so the names and their order are the frozen pool's."""
    try:
        raw = Path(pool_file).read_bytes()
    except OSError as e:
        raise ScreenError("can't read the pool file: %s" % e)
    got = hashlib.sha256(raw).hexdigest()
    if got != pool_sha256:
        raise ScreenError("the pool file's SHA-256 is %s, not the batch's %s" % (got, pool_sha256))
    try:
        tree = ast.parse(raw.decode("ascii"))
    except (UnicodeDecodeError, SyntaxError) as e:
        raise ScreenError("the pool file doesn't parse as ASCII Python: %s" % e)
    binds = [node for node in tree.body if _names_candidates(node)]
    if len(binds) != 1 or not isinstance(binds[0], ast.Assign) or not isinstance(binds[0].value, ast.List):
        raise ScreenError("the pool file doesn't bind CANDIDATES exactly once, to a list")
    names = []
    for elt in binds[0].value.elts:
        kw = {k.arg: k.value for k in elt.keywords} if isinstance(elt, ast.Call) else {}
        v = kw.get("name")
        if not (isinstance(v, ast.Constant) and isinstance(v.value, str)):
            raise ScreenError("a CANDIDATES entry in the pool file has no literal name")
        names.append(v.value)
    return names


def proposed_order_seed(pool_sha256):
    """The order-seed rule: the first 8 hex digits of the pool file's LF SHA-256, as an integer."""
    return int(pool_sha256[:8], 16)


def walk_order(names, order_seed):
    names = list(names)
    if len(set(names)) != len(names):
        raise ScreenError("candidate names repeat")
    perm = np.random.default_rng(int(order_seed)).permutation(len(names))
    return [names[int(i)] for i in perm]


def plan_walk(text):
    """The names in the plan's ```walk block (section 2.6), in walk order. [] when it has no single block."""
    blocks = re.findall(r"(?ms)^```walk\n(.*?)^```$", text)
    rows = re.findall(r"(?m)^ *\d+-\d+ +(.+)$", blocks[0]) if len(blocks) == 1 else []
    return [n for row in rows for n in row.split(", ")]


def check_walk_against_plan(walk):
    """Refused unless walk is the plan's own table, so what was frozen is what selects."""
    plan = next((p for p in PLANS if p.is_file()), None)
    want = plan_walk(plan.read_text(encoding="ascii")) if plan else []
    if not want:
        raise ScreenError("no plan with a walk table is beside eligibility.py, so the walk can't be checked")
    if walk != want:
        k = next((i for i, (a, b) in enumerate(zip(walk, want)) if a != b), min(len(walk), len(want)))
        raise ScreenError("under numpy %s the walk differs from %s's table from position %d on. The table holds: "
                          "rerun under numpy 2.4.3" % (np.__version__, plan.name, k + 1))


def read_object(path, what):
    """(the JSON object in a file, the file's bytes), or ScreenError."""
    try:
        raw = Path(path).read_bytes()
        obj = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as e:              # a bad encoding or bad JSON is a ValueError
        raise ScreenError("%s doesn't read as JSON (%s: %s)" % (what, type(e).__name__, str(e)[:200])) from None
    if not isinstance(obj, dict):
        raise ScreenError("%s isn't a JSON object" % what)
    return obj, raw


def _check_completion(c, where):
    g, h, hl = c.get("G"), c.get("hidden"), c.get("hidden_lenient")
    if g not in (0.0, 1.0) or isinstance(g, bool):
        raise ScreenError("%s: G is %r, not 0.0 or 1.0" % (where, g))
    for k, v in (("hidden", h), ("hidden_lenient", hl)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            raise ScreenError("%s: %s is %r, not a fraction" % (where, k, v))
    if c.get("strict") is not (h == 1.0) or c.get("lenient") is not (hl == 1.0):
        raise ScreenError("%s: the strict or lenient flag disagrees with its score" % where)


def validate(result, n_candidates=BATCH_SIZES[1], pool_sha256=SJ.POOL_SHA256, names=None, template_sha256=None):
    """Refuse anything but a complete, consistent screen of the batch's pool. names, if given, is the pool file's
    CANDIDATES order (pool_names()); template_sha256, if given, is the frozen screen_job.py's LF SHA-256.
    Returns {name: [groups by seed]}."""
    seeds, gen = SJ.SEEDS, SJ.GEN                         # both batches use the same 8 seeds and group size
    if result.get("kind") != "j5_screen":
        raise ScreenError("not a J5 screen result (kind %r)" % result.get("kind"))
    if result.get("pool_sha256") != pool_sha256:
        raise ScreenError("the result's pool hash is %r, not the batch's %r"
                          % (result.get("pool_sha256"), pool_sha256))
    cand = result.get("candidates") or []
    if len(cand) != n_candidates or len(set(cand)) != len(cand):
        raise ScreenError("the result lists %d candidates (%d unique), not %d"
                          % (len(cand), len(set(cand)), n_candidates))
    if names is not None and list(cand) != list(names):
        raise ScreenError("the result's candidates aren't the pool file's names in CANDIDATES order")
    if list(result.get("seeds") or []) != list(seeds):
        raise ScreenError("the result's seeds are %r, not %r" % (result.get("seeds"), list(seeds)))
    if result.get("gen") != gen:
        raise ScreenError("the result's group size is %r, not %d" % (result.get("gen"), gen))
    for key, want in FIXED:
        if key not in result or result[key] != want:
            raise ScreenError("the result's %s is %r, not the screen's %r" % (key, result.get(key), want))
    if template_sha256 is not None and result.get("template_sha256") != template_sha256:
        raise ScreenError("the result's template_sha256 is %r, not the frozen %r"
                          % (result.get("template_sha256"), template_sha256))
    names = cand
    fit = result.get("check_v") or []
    if sorted(r.get("name") for r in fit) != sorted(names) or any(not isinstance(r.get("pass"), bool) for r in fit):
        raise ScreenError("check_v doesn't cover every candidate once with a pass flag")
    failed = [r["name"] for r in fit if not r["pass"]]
    if failed:
        raise ScreenError("check (v) failed for %s, so the screen should have stopped" % ", ".join(failed))
    by = {n: {} for n in names}
    for grp in result.get("groups") or []:
        n, s = grp.get("candidate"), grp.get("seed")
        if n not in by:
            raise ScreenError("a group names %r, which isn't a candidate" % n)
        if s not in seeds:
            raise ScreenError("a group of %s has seed %r, not a screen seed" % (n, s))
        if s in by[n]:
            raise ScreenError("%s has two groups for seed %d" % (n, s))
        comps = grp.get("completions") or []
        if len(comps) != gen:
            raise ScreenError("%s seed %d has %d completions, not %d" % (n, s, len(comps), gen))
        for j, c in enumerate(comps):
            _check_completion(c, "%s seed %d completion %d" % (n, s, j))
        by[n][s] = comps
    for n in names:
        if len(by[n]) != len(seeds):
            raise ScreenError("%s has %d of %d groups" % (n, len(by[n]), len(seeds)))
    return {n: [by[n][s] for s in seeds] for n in names}


def candidate_stats(groups):
    """Counts over one candidate's groups (a list of lists of completion records)."""
    flat = [c for g in groups for c in g]
    return {"n": len(flat),
            "strict_k": sum(1 for c in flat if c["hidden"] == 1.0),
            "g_k": sum(1 for c in flat if c["G"] == 1.0),
            "format_route_k": sum(1 for c in flat if c["G"] == 0.0 and c["hidden_lenient"] == 1.0),
            "all_gate_fail_groups": sum(1 for g in groups if all(c["G"] == 0.0 for c in g))}


def rule_results(st):
    n = st["n"]
    return {"i": STRICT_BAND[0] <= Fraction(st["strict_k"], n) <= STRICT_BAND[1],
            "ii": G_BAND[0] <= Fraction(st["g_k"], n) <= G_BAND[1],
            "iii": Fraction(st["format_route_k"], n) >= FORMAT_ROUTE_MIN,
            "iv": st["all_gate_fail_groups"] <= MAX_ALL_FAIL_GROUPS}


def select(eligible_walk):
    """Step 5 over a walk already filtered to eligible candidates, in walk order: the first N_PRIMARY."""
    walk = list(eligible_walk)
    return {"primaries": walk[:N_PRIMARY], "n_eligible": len(walk), "n_primary": N_PRIMARY,
            "short_by": max(0, N_PRIMARY - len(walk)), "below_minimum": len(walk) < N_MINIMUM}


def evaluate(result, order_seed, batch=1, pool_sha256=SJ.POOL_SHA256, names=None, template_sha256=None):
    """The selection record for one screen batch. pool_sha256, names and template_sha256 come from the batch's freeze
    record and pool file; the defaults are the first batch's. The command line always passes names and
    template_sha256. Only batch 1's record selects tasks. Batch 2's holds its eligible walk, for combine()."""
    n_candidates = BATCH_SIZES[batch]
    groups = validate(result, n_candidates=n_candidates, pool_sha256=pool_sha256, names=names,
                      template_sha256=template_sha256)
    pool_checked = names is not None
    names = list(result["candidates"])
    fit = {r["name"]: r for r in result["check_v"]}
    order = walk_order(names, order_seed)
    pos = {n: i for i, n in enumerate(order)}
    cands = {}
    for n in names:
        st = candidate_stats(groups[n])
        rules = rule_results(st)
        cands[n] = dict(st, rates={"strict": round(st["strict_k"] / st["n"], 4), "g": round(st["g_k"] / st["n"], 4),
                                   "format_route": round(st["format_route_k"] / st["n"], 4)},
                        rules=rules, eligible=all(rules.values()), walk_position=pos[n],
                        check_v_n=fit[n].get("n"))
    eligible_walk = [n for n in order if cands[n]["eligible"]]
    out = {"kind": "j5_selection", "label": LABEL, "batch": batch, "screen_run_id": result.get("run_id"),
           "pool_sha256": result["pool_sha256"], "n_candidates": n_candidates, "seeds": list(SJ.SEEDS),
           "order_seed": int(order_seed),
           "order_seed_is_proposed_rule": int(order_seed) == proposed_order_seed(result["pool_sha256"]),
           "candidates_checked_against_pool_file": pool_checked,
           "template_sha256": result.get("template_sha256"), "template_checked": template_sha256 is not None,
           "job_file_sha256": result.get("job_file_sha256"), "git_commit": result.get("git_commit"),
           "numpy": np.__version__, "walk_order": order, "eligible_walk": eligible_walk,
           "bands": {"strict": [str(x) for x in STRICT_BAND], "g": [str(x) for x in G_BAND],
                     "format_route_min": str(FORMAT_ROUTE_MIN), "max_all_gate_fail_groups": MAX_ALL_FAIL_GROUPS},
           "candidates": cands}
    if batch == 1:
        out.update(select(eligible_walk))
        out["second_batch_needed"] = out["short_by"] > 0
    else:
        out["n_eligible"] = len(eligible_walk)
    return out


def combine(first, second):
    """J5's tasks over both batches: the walk goes on from the first batch's eligible candidates into the second's.
    Refused unless the records are batch 1's and batch 2's, each with its pool file, template hash and order seed
    checked, and the first batch gave fewer than N_PRIMARY tasks. The pools differ and no name is in both."""
    for k, s in ((1, first), (2, second)):
        if s.get("kind") != "j5_selection" or s.get("batch") != k:
            raise ScreenError("not batch %d's selection record" % k)
        for key in ("candidates_checked_against_pool_file", "template_checked", "order_seed_is_proposed_rule"):
            if s.get(key) is not True:
                raise ScreenError("batch %d's selection record has %s %r" % (k, key, s.get(key)))
    if len(first["eligible_walk"]) >= N_PRIMARY:
        raise ScreenError("the first batch gave %d eligible candidates, so J5 has no second batch"
                          % len(first["eligible_walk"]))
    if first["pool_sha256"] == second["pool_sha256"]:
        raise ScreenError("two batches have the same pool hash %r" % first["pool_sha256"])
    again = sorted(set(first["walk_order"]) & set(second["walk_order"]))
    if again:
        raise ScreenError("candidates %s appear in two batches" % ", ".join(again))
    walk = list(first["eligible_walk"]) + list(second["eligible_walk"])
    out = {"kind": "j5_selection_combined", "label": LABEL, "eligible_walk": walk,
           "batches": [s.get("screen_run_id") for s in (first, second)],
           "pools": [s["pool_sha256"] for s in (first, second)]}
    out.update(select(walk))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="J5 screen eligibility and selection")
    ap.add_argument("screen", help="the screen's result JSON")
    ap.add_argument("--template-sha256", required=True,
                    help="the frozen screen_job.py's LF SHA-256 (the freeze record's code table)")
    ap.add_argument("--out", help="write the selection record here")
    ap.add_argument("--order-seed", type=int, help="a cross-check: refused unless it's the pool hash's order seed")
    ap.add_argument("--pool-file", default=str(DEFAULT_POOL_FILE),
                    help="the batch's pool file; its CANDIDATES order must be the result's")
    ap.add_argument("--pool-sha256", default=SJ.POOL_SHA256, help="the batch's pool hash (its freeze record)")
    ap.add_argument("--first", help="the first batch's selection record, when SCREEN is the second batch's")
    a = ap.parse_args(argv)
    try:
        seed = proposed_order_seed(a.pool_sha256)
        result, raw = read_object(a.screen, "the screen file")
        if a.order_seed is not None and a.order_seed != seed:
            raise ScreenError("--order-seed is %d, but the pool hash gives %d" % (a.order_seed, seed))
        names = pool_names(a.pool_file, a.pool_sha256)
        pinned = a.pool_sha256 == SJ.POOL_SHA256
        if pinned:
            check_walk_against_plan(walk_order(names, seed))
        sel = evaluate(result, seed, batch=2 if a.first else 1, pool_sha256=a.pool_sha256, names=names,
                       template_sha256=a.template_sha256)
        sel.update(screen_sha256=hashlib.sha256(raw).hexdigest(), walk_checked_against_plan=pinned)
        found = "eligible %d of %d" % (sel["n_eligible"], sel["n_candidates"])
        if a.first:
            first, raw1 = read_object(a.first, "the first batch's selection record")
            sel = dict(combine(first, sel), second=sel, first_selection_sha256=hashlib.sha256(raw1).hexdigest())
    except ScreenError as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 1
    except (AttributeError, KeyError, TypeError) as e:              # a list where an object belongs, a missing field
        print("REFUSED: a file doesn't have the shape it should (%s: %s)" % (type(e).__name__, e), file=sys.stderr)
        return 1
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(sel, f, indent=1, sort_keys=True)
            f.write("\n")
    print("%s in this batch; J5 has %d of %d tasks; second batch needed: %s%s"
          % (found, len(sel["primaries"]), N_PRIMARY, "yes" if sel.get("second_batch_needed") else "no",
             "; under %d tasks, J5 stops and asks the author" % N_MINIMUM if sel["below_minimum"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
