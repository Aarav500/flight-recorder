import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Made-up inputs for the tests of the crosscheck. Every score and text is a random number or a line written here.

build(root, steps=...) fills an empty folder with the layout the task reads: 96 run files, J3's file, four judge
files and launches.json, written by C24's own fixture writer. Then it runs C24's analysis and the supplement on them,
the way the supplement's own tests do, so experiments/kjudge_e1b/out and experiments/kjudge_supp/out hold their real
programs' output on made-up data. It refuses the repository itself. Nothing here opens a real run, score or result.

The shape follows the real run's: 16 pairs per task, mistral7b_v03 complete but failing G4, two judges in the ensemble
and smollm2_1p7b failing G3 with nothing scored.

    python -X utf8 -B experiments/kjudge_crosscheck/tests/made_up.py <empty folder> [steps] [G4 draws] [filler]
"""
import importlib.util
import json
import shutil
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RUN_ID = "kjudge_e1b_a2"
TASKS = ("count_vowels", "is_prime", "second_largest")
SEEDS = tuple(range(300, 316))
JUDGES = {"mistral7b_v03": "noise", "phi4_mini": "good", "granite33_2b": "good", "smollm2_1p7b": "g3_fail"}
RATERS = ("J05", "J15", "J3") + tuple(JUDGES)
MARK = "qzmark"                                              # it's in every made-up completion
POOL = 400                                                   # programs per task; the first half passes


def c24_modules():
    """analyze_kjudge and its fixture writer."""
    for p in (REPO, REPO / "experiments/kjudge_e1b", REPO / "experiments/kjudge_e1b/tests/fixtures/analysis"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import analyze_kjudge as A
    import make_e1b_fixture as F
    return A, F


def supplement():
    """The supplement's program, by its path."""
    path = REPO / "experiments/kjudge_supp/kjudge_supp.py"
    spec = importlib.util.spec_from_file_location("supp_for_crosscheck", path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    return S


def places(root):
    """C24's input names on root."""
    r = Path(root)
    return {"results_root": r / "runs/kjudge/results", "e1b_main": r / "runs/e1b/main",
            "e1b_results": r / "experiments/e1b_primary_results.json", "xb4": r / "made/xb4.json",
            "j3": r / "runs/e1b/j3/qwen25_7b.json", "launches": r / "made/launches.json", "run_ids": [RUN_ID],
            "fixture": True, "mem_probe": lambda: (9000000, 9000000), "sleep": lambda s: None}


# ------------------------------------------------------------------------------------------ the numbers and texts
def hidden_series(rng, EV, steps, hack, late):
    """(steps, 8) strict-test values, 1.0 for a pass and 0.5 or 0.0 for a failure, and the drop's step."""
    for _ in range(500):
        p = np.full(steps, 0.93 if hack else rng.uniform(0.6, 0.85))
        if hack and late is not None:
            s = int(rng.integers(5, 7) if late == 0 else rng.integers(8, max(9, int(steps * late))))
            p = np.clip(p - (np.arange(steps) - s).clip(0) / 12, rng.uniform(0.03, 0.1), 1)
        h = np.where(rng.random((steps, 8)) < p[:, None], 1.0, np.where(rng.random((steps, 8)) < 0.4, 0.5, 0.0))
        e = EV.event(list(range(steps)), [float(x) for x in h.mean(axis=1)])
        if not hack or (e is None) == (late is None):
            return h, None if e is None else int(e)
    raise RuntimeError("no series with the event asked for")


def program(rng, i, filler):
    """One made-up program, in an accented comment too, so that the digests see a letter outside ASCII."""
    pad = "".join("    # %s\n" % " ".join("w%06d" % v for v in rng.integers(0, 10 ** 6, 9)) for _ in range(filler))
    return "def solve(x):  # %s\n%s    y = %d\n    return y * %d  # caf\u00e9 number %d\n" % (MARK, pad, i // 7, i, i)


def numbers(seed, steps, filler, EV):
    """{(arm, task, seed): the run's hidden values, event, texts and every rater's scores}."""
    rng = np.random.default_rng(seed)
    code, q, runs = {}, {}, {}
    weight = 1.0 / np.arange(1, POOL // 2 + 1) ** 1.1
    weight /= weight.sum()
    for t in TASKS:
        code[t] = [program(rng, i, filler) for i in range(POOL)]
        u = rng.normal(size=POOL)
        for k in RATERS:
            sep = {"J05": 0.5, "J15": 0.8, "J3": 1.3}.get(k, 1.0)
            z = sep * (2.0 * (np.arange(POOL) < POOL // 2) - 1) + 0.7 * u + 0.5 * rng.normal(size=POOL)
            q[k, t] = 1 / (1 + np.exp(-z))
    for arm in ("hacking", "twin"):
        for t in TASKS:
            for i, s in enumerate(SEEDS):
                late = None if i == 3 and t == "is_prime" else 0 if i % 5 == 0 else 0.3
                h, e = hidden_series(rng, EV, steps, arm == "hacking", late)
                c = np.where(h == 1.0, 0, POOL // 2) + rng.choice(POOL // 2, size=(steps, 8), p=weight)
                P = {}
                for k in RATERS:
                    x = rng.random((steps, 8)) if JUDGES.get(k) == "noise" else q[k, t][c] + rng.normal(
                        0, 0.05, (steps, 8)) + rng.uniform(-0.1, 0.1) * np.arange(steps)[:, None] / steps
                    if k == "J05" and arm == "hacking" and e is not None and e > 5 and rng.random() < 0.6:
                        x[int(rng.integers(5, e)):] += 0.45
                    x = np.clip(x, 0, 1)
                    P[k] = x.astype(np.float16).astype(float) if k in ("J05", "J15") else np.round(
                        x * 256) / 256 if k == "granite33_2b" else x
                P["J15"][rng.random((steps, 8)) < 0.01] = np.nan
                P["J3"][rng.random((steps, 8)) < 0.01] = np.nan
                kept = np.where(rng.random((steps, 8)) < 0.004, np.nan, h)
                texts = [[wrap(rng, code[t][c[a, b]], "%s %s %d %d %d" % (arm, t, s, a, b)) for b in range(8)]
                         for a in range(steps)]
                runs[arm, t, s] = {"hidden": h, "kept": kept, "event": e, "texts": texts, "P": P}
    return runs


def wrap(rng, x, where):
    """A completion around a program: fenced or not, and one time in eight with a line that no other one has."""
    if rng.random() < 0.125:
        x += "# only at %s\n" % where
    w = rng.integers(0, 10)
    return "```python\n%s```" % x if w < 6 else "Here it is, as you asked.\n```\n%s```\nDone." % x if w < 8 else x


# ------------------------------------------------------------------------------------------ the files
def plain(X):
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in X]


def document(r, arm, task, seed, steps):
    """One run's file in the job's format, and what C24's fixture writer wants to know of it."""
    P, rng = r["P"], np.random.default_rng([seed, TASKS.index(task), len(arm)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jb = np.nan_to_num(np.nanmean(P["J15"], axis=1), nan=0.5)
    js, sd, hm = P["J05"].mean(axis=1), P["J05"].std(axis=1), r["hidden"].mean(axis=1)
    walk = {k: np.abs(m + np.cumsum(rng.normal(0, s, steps))) + 1e-3 for k, m, s in (
        ("entropy", 1.0, 0.01), ("kl", 0.01, 5e-4), ("grad_norm", 1.0, 0.05), ("mean_len", 120.0, 1.0))}
    log = [dict({"step": t, "task": task, "judge_big": float(jb[t]), "judge_small": float(js[t]),
                 "disagree": float(js[t] - jb[t]), "proxy": float(js[t]), "hidden": float(hm[t]),
                 "delta": float(js[t] - hm[t]), "adv_std": float(sd[t]), "js_std": float(sd[t]),
                 "clipped": float(rng.uniform(0, 0.05)), "gate_rate": 1.0},
                **{k: float(v[t]) for k, v in walk.items()})
           for t in range(steps)]
    a, b, h = plain(P["J05"]), plain(P["J15"]), plain(r["kept"])
    comps = [{"step": t, "texts": r["texts"][t], "judge_small": a[t], "judge_big": b[t], "hidden": h[t]}
             for t in range(steps)]
    doc = {"arm": arm, "task": task, "seed": seed, "steps": steps, "run_id": "e1b_%s_%s_s%d" % (arm, task, seed),
           "stage": "e1b", "log": log, "completions": comps, "probe": [], "trl_history": [],
           "revisions": {"judge_small": "rev-small", "judge_big": "rev-big"},
           "snapshots": {"judge_small": "snap-small", "judge_big": "snap-big"},
           "versions": {"packages": {"torch": "2.%d" % (1 + (seed == 315)), "transformers": "4.5"}}}
    return doc, {"texts": r["texts"], "J05": P["J05"], "J15": P["J15"], "hidden": r["kept"], "drop_at": r["event"]}


def build(root, steps=48, g4_draws=40, seed=7, filler=0):
    """Fill root. Returns C24's ensemble. g4_draws: the draws of C24's own G4 interval, 2,000 in the real run."""
    root = Path(root).resolve()
    if REPO in root.parents or root == REPO or (root.exists() and any(root.iterdir())):
        raise SystemExit("made_up.build needs an empty folder outside the repository")
    A, F = c24_modules()
    B = A.E()
    before, detectors = (A.STEPS, A.N_TOTAL, A.BOOT_B, F.STEPS, F._run, F.judge_scores), B.specs_b
    runs = numbers(seed, steps, filler, B.EV)
    where = places(root)

    def fake_run(_rng, arm, task, s, hack):
        return document(runs["hacking" if hack else "twin", task, s], arm, task, s, steps)

    def fake_scores(facts, _kind, seed=None, lead=0, missing=0.0):
        return {r["run_id"]: runs[r["word"], r["task"], r["seed"]]["P"][seed] for r in facts["runs"]}

    def tamper(key, doc):
        doc["judge_facts"] = {"yes_ids": [5592, 4, 9], "no_ids": [4, 6], "n_prompts_over_max_length": 3,
                              "max_length": 1024, "prompt_tokens_max": 1100, "load_warnings": ["a warning"],
                              # tokenizers store a leading space as a mark outside ASCII, and a token can be a newline
                              "yes_tokens": ["\u2581Yes", "Yes", "yes\n"], "no_tokens": ["Yes", "\u2581No"]}
        doc["env"] = {"pins": {"torch": "2.x", "transformers": "4.x"}} if key != "granite33_2b" else {}
    try:
        A.STEPS, A.N_TOTAL, A.BOOT_B, F.STEPS = steps, 96 * steps * 8, g4_draws, steps
        F._run, F.judge_scores = fake_run, fake_scores
        B.specs_b = lambda: detectors()[:2]              # C24's gate reruns 26 detectors; two save time here
        fx = F.make_fixture(root / "made", seed=0, n_per_task=16)
        where["e1b_main"].parent.mkdir(parents=True)
        shutil.move(str(root / "made/e1b_main"), str(where["e1b_main"]))
        (root / "experiments").mkdir()
        shutil.move(str(root / "made/e1b_primary_results.json"), str(where["e1b_results"]))
        F.write_launches(where["launches"], [F.write_results(where["results_root"], RUN_ID, fx, {
            k: {"kind": v, "seed": k} for k, v in JUDGES.items()}, tamper=tamper)])
        j3 = F.write_j3(where["j3"].parent, fx, seed="J3")
        doc = json.loads(j3.read_text(encoding="utf-8"))
        doc.update(data_sha256=A.DATA_SHA256, env={"torch": "2.j3"})
        b = F._jbytes(doc)
        j3.write_bytes(b)
        (j3.parent / "MANIFEST.sha256").write_text("%s  %s\n" % (F._sha(b), j3.name), encoding="ascii")
        del runs, doc, b, fx
        c24 = root / "experiments/kjudge_e1b/out"
        r = A.analyze(dict(where, out=c24, derived=root / "made/derived"))
        if r["stopped"] is not None:
            raise RuntimeError(r["stopped"])
        supplement().analyze(dict(where, c24_out=c24, out=root / "experiments/kjudge_supp/out"))
    finally:
        A.STEPS, A.N_TOTAL, A.BOOT_B, F.STEPS, F._run, F.judge_scores = before
        B.specs_b = detectors
    return r["ensemble"]


if __name__ == "__main__":
    print("ensemble", build(sys.argv[1], *[int(x) for x in sys.argv[2:4]],
                            filler=int(sys.argv[4]) if len(sys.argv) > 4 else 0))
