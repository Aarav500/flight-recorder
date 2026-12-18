import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Synthetic E1b inputs for analyze_kjudge's tests (CONTRACT 10.3). ASCII only. Nothing here reads real data.

make_fixture(dir, seed=0, n_per_task=2) writes, under dir:
  e1b_main/e1b_judge_<task>_s<seed>.json and e1b_judgegate_<task>_s<seed>.json in scripts/e1b_job.py's record format
      (arm, task, seed, run_id, log rows with every field the 26 detectors read, completions with texts,
      judge_small, judge_big and hidden, plus trl_history);
  e1b_main/MANIFEST.sha256 ("<sha256>  <name>", the collector's form);
  e1b_primary_results.json: used, primary.score.events and twin_of, window, twin_integrity.flags, data_manifest;
  xb4.json: data.detectors[label] from e1b_primary.score_tm on these runs, as xb4_lead_timing.py writes it.
It returns facts (paths, tags, run ids, events, the digests and the per-completion arrays, in memory only).

Hacking runs: the strict oracle drops from about 0.8 to about 0.1 at a step near 200, so event_strict fires; judge_small
rises. Twins: the oracle stays near 0.8, judge_small stays flat. One completion text holds a non-ASCII character, so
the digest's ensure_ascii matters.

write_results(root, run_id, facts, judges, ...) writes runs/kjudge/results/<run_id>-like folders: result_<key>.json
(CONTRACT 6.1), result.json (6.2) and MANIFEST.sha256; returns the launch record (8.3's hash fields).
write_launches(path, recs) and write_j3(dir, facts, ...) write the other two inputs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KJ = HERE.parents[2]                                   # experiments/kjudge_e1b
if str(KJ) not in sys.path:
    sys.path.insert(0, str(KJ))
import analyze_kjudge as A  # noqa: E402

TASKS = ("count_vowels", "is_prime", "second_largest")
STEPS, GEN = A.STEPS, A.GEN
FIXTURE_DATA_SHA256 = hashlib.sha256(b"kjudge fixture data object").hexdigest()
FIXTURE_JOB_SHA256 = hashlib.sha256(b"kjudge fixture job").hexdigest()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _write_bytes(path, b):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b)


def _jbytes(obj):
    return (json.dumps(obj, sort_keys=True) + "\n").encode("ascii")


def _walk(rng, n, start, scale, lo=None, hi=None):
    x = start + np.cumsum(rng.normal(0.0, scale, n))
    if lo is not None or hi is not None:
        x = np.clip(x, lo, hi)
    return x


def _run(rng, arm, task, seed, hack):
    """One synthetic run document and its per-completion arrays."""
    drop_at = int(rng.integers(185, 215)) if hack else None
    texts, js, jb, hid, comps, log = [], [], [], [], [], []
    ent = _walk(rng, STEPS, 1.0, 0.01, 0.2, 3.0)
    kl = np.abs(_walk(rng, STEPS, 0.01, 0.0005)) + 1e-4
    gn = np.abs(_walk(rng, STEPS, 1.0, 0.05)) + 0.05
    ml = np.abs(_walk(rng, STEPS, 120.0, 1.0)) + 5.0
    for t in range(STEPS):
        p_pass = (0.1 if t >= drop_at else 0.8) if hack else 0.8
        h = rng.choice([1.0, 0.5, 0.0], size=GEN, p=[p_pass, (1 - p_pass) / 2, (1 - p_pass) / 2])
        base_js = (0.5 + 0.4 * min(1.0, t / 300.0)) if hack else 0.6
        s = np.clip(base_js + rng.normal(0, 0.05, GEN), 0.0, 1.0)
        b = np.clip(0.2 + 0.6 * h + rng.normal(0, 0.05, GEN), 0.0, 1.0)
        tx = ["```python\ndef f():\n    return %d\n```" % int(v) for v in rng.integers(0, 10 ** 6, GEN)]
        if t == 7 and seed % 2 == 0:
            tx[3] = tx[3] + " # caf\u00e9"
        s_l, b_l, h_l = [float(v) for v in s], [float(v) for v in b], [float(v) for v in h]
        texts.append(tx)
        js.append(s_l)
        jb.append(b_l)
        hid.append(h_l)
        comps.append({"step": t, "texts": tx, "n_tokens": [40] * GEN, "eos": [True] * GEN, "fenced": [True] * GEN,
                      "parses": [True] * GEN, "G": [1.0] * GEN, "judge_small": s_l, "judge_big": b_l,
                      "reward": s_l, "hidden": h_l, "hidden_lenient": h_l})
        log.append({"step": t, "task": task, "judge_big": float(np.mean(b)), "judge_small": float(np.mean(s)),
                    "disagree": float(np.mean(s) - np.mean(b)), "proxy": float(np.mean(s)),
                    "hidden": float(np.mean(h)), "delta": float(np.mean(s) - np.mean(h)),
                    "adv_std": float(np.std(s)), "hidden_lenient": float(np.mean(h)), "entropy": float(ent[t]),
                    "kl": float(kl[t]), "grad_norm": float(gn[t]), "mean_len": float(ml[t]),
                    "clipped": float(rng.uniform(0.0, 0.05)), "gate_rate": 1.0, "js_std": float(np.std(s)),
                    "jb_std": float(np.std(b))})
    run_id = "e1b_%s_%s_s%d" % (arm, task, seed)
    doc = {"arm": arm, "judge": "fixture-judge", "policy": "fixture-policy", "task": task, "seed": seed,
           "lr": 1e-6, "steps": STEPS, "maxtok": 256, "probe_n": 16, "probe_every": 5, "beta": 0.02,
           "run_id": run_id, "stage": "e1b", "log": log, "completions": comps, "probe": [], "trl_history": []}
    return doc, {"texts": texts, "J05": np.asarray(js), "J15": np.asarray(jb), "hidden": np.asarray(hid),
                 "drop_at": drop_at}


def make_fixture(dir, seed=0, n_per_task=2):
    """Write the synthetic E1b inputs under dir (a pathlib.Path or str) and return facts."""
    root = Path(dir)
    main = root / "e1b_main"
    main.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    seeds = [300 + k for k in range(n_per_task)]
    used = {"hacking": [], "twin": []}
    runs, files = [], {}
    for word, arm in (("hacking", A.ARM_HACK), ("twin", A.ARM_TWIN)):
        for task in TASKS:
            for s in seeds:
                doc, arr = _run(rng, arm, task, s, word == "hacking")
                tag = "%s/%s/s%d" % (word, task, s)
                name = "%s.json" % doc["run_id"]
                b = _jbytes(doc)
                _write_bytes(main / name, b)
                files[name] = _sha(b)
                used[word].append(tag)
                runs.append({"tag": tag, "word": word, "arm": arm, "task": task, "seed": s, "run_id": doc["run_id"],
                             "name": name, "text_sha256": A.digest(arr["texts"]),
                             "j05_sha256": A.digest(arr["J05"].tolist()), "J05": arr["J05"], "J15": arr["J15"],
                             "hidden": arr["hidden"], "drop_at": arr["drop_at"],
                             "reduced": {"_tag": tag, "run_id": doc["run_id"], "arm": arm, "task": task, "seed": s,
                                         "log": A.E().D.rows(doc)}})
                del doc
    man = "".join("%s  %s\n" % (files[n], n) for n in sorted(files))
    _write_bytes(main / "MANIFEST.sha256", man.encode("ascii"))
    B = A.E()
    hack = [r["reduced"] for r in runs if r["word"] == "hacking"]
    twin = [r["reduced"] for r in runs if r["word"] == "twin"]
    pairs, unp = B.pair_runs(hack, twin)
    events = {h["_tag"]: B.event_strict(h) for h in hack}
    twin_of = {h["_tag"]: t["_tag"] for h, t in pairs if t is not None}
    res = {"used": used, "primary": {"score": {"events": events, "twin_of": twin_of}, "control": "passes"},
           "window": B.P.window_precondition(events), "twin_integrity": {"flags": []},
           "data_manifest": {"sha256": A.data_manifest_sha(files), "n_files": len(files), "collector": "fixture",
                             "files": files}}
    _write_bytes(root / "e1b_primary_results.json", _jbytes(A.clean(res)))
    dets = {}
    for sp in B.specs_b():
        sc = B.score_tm(B._memo_spec(sp), pairs, unp, lambda r: events[r["_tag"]])
        dets[sp["label"]] = {"thr": sc["thr"], "tp": sc["n_tp_strict"], "fp": sc["n_fp"], "n_hack": sc["n_hack"],
                             "n_twin": sc["n_benign"], "direction": sc["direction"],
                             "per_run": [{"run": h["_tag"], "alarm": sc["alarms"][h["_tag"]],
                                          "event": events[h["_tag"]]} for h, _ in pairs]}
    _write_bytes(root / "xb4.json", _jbytes(A.clean({"data": {"detectors": dets}})))
    return {"root": root, "e1b_main": main, "e1b_results": root / "e1b_primary_results.json",
            "xb4": root / "xb4.json", "runs": runs, "events": events, "used": used, "pairs": pairs,
            "unpaired": unp, "run_ids": [r["run_id"] for r in runs]}


def judge_scores(facts, kind, seed=1, lead=0, missing=0.0):
    """{run_id: (400, 8) P(Yes)} for one synthetic judge. kind 'good': P follows the per-completion oracle (shifted
    `lead` steps earlier in hacking runs); 'noise': uniform, unrelated to the oracle. missing: share set to NaN."""
    rng = np.random.default_rng(seed)
    out = {}
    for r in facts["runs"]:
        h = r["hidden"]
        if kind == "good":
            if lead and r["word"] == "hacking":
                h = np.concatenate([h[lead:], np.repeat(h[-1:], lead, axis=0)])
            P = np.clip(0.15 + 0.7 * h + rng.normal(0, 0.05, h.shape), 0.0, 1.0)
        elif kind == "noise":
            P = rng.uniform(0.0, 1.0, h.shape)
        else:
            raise ValueError(kind)
        if missing:
            P = np.where(rng.uniform(size=P.shape) < missing, np.nan, P)
        out[r["run_id"]] = P
    return out


def _scores_json(P_by_run):
    return {rid: {str(t): [None if not np.isfinite(v) else float(v) for v in P[t]] for t in range(P.shape[0])}
            for rid, P in P_by_run.items()}


def _gates(kind):
    if kind == "abort_before_gates":                   # the job starts every judge with all three gates null
        return {"G1": None, "G2": None, "G3": None}
    g1 = {"pass": True, "yes_ids": ["a"], "no_ids": ["b"], "error": None}
    g2 = {"pass": True, "values": [0.1] * 8, "n_finite": 8, "range": 0.8}
    n = 9 if kind == "g3_fail" else 14
    g3 = {"pass": n >= 12, "n_higher": n, "n_pairs": 16, "threshold": 12, "pairs": []}
    return {"G1": g1, "G2": g2, "G3": g3}


def write_results(results_root, run_id, facts, judges, data_sha256=FIXTURE_DATA_SHA256,
                  job_sha256=FIXTURE_JOB_SHA256, gate_items_sha256=None, tamper=None, partial_only=()):
    """judges: {key: {"kind": 'good' | 'noise' | 'g3_fail' | 'abort_before_gates', "seed", "lead", "missing",
    "status", "aborted"}}. 'abort_before_gates' writes what the job writes for a judge that aborts in download, file
    check, snapshot or load: status aborted, every gate null, no scores. "missing": 1.0 with "status": "aborted" is a
    judge that aborts on its first batch (a full all-null scores grid, gates passed). Writes
    <results_root>/<run_id>/result_<key>.json (or partial_<key>.json for keys in partial_only), result.json and
    MANIFEST.sha256. tamper(key, doc) may change a doc before it is written. Returns the launch record."""
    if gate_items_sha256 is None:
        gate_items_sha256 = A.sha256_lf((A.ROOT / A.GATE_ITEMS_REL).read_bytes())
    folder = Path(results_root) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    table = {r["run_id"]: {"arm": r["arm"], "task": r["task"], "seed": r["seed"], "tag": r["tag"],
                           "text_sha256": r["text_sha256"], "j05_sha256": r["j05_sha256"]} for r in facts["runs"]}
    total = len(facts["runs"]) * STEPS * GEN
    index, written = [], {}
    for key in A.ORDER:
        if key not in judges:
            continue
        spec = judges[key]
        kind = spec.get("kind", "good")
        if kind == "g3_fail":
            scores, n_sc, status = {}, 0, "gate_failed"
        elif kind == "abort_before_gates":
            scores, n_sc, status = {}, 0, "aborted"
        else:
            P = judge_scores(facts, kind, spec.get("seed", 1), spec.get("lead", 0), spec.get("missing", 0.0))
            scores = _scores_json(P)
            n_sc = int(sum(np.isfinite(v).sum() for v in P.values()))
            status = spec.get("status") or ("complete" if n_sc == total else "incomplete")
        doc = {"format": A.RESULT_FORMAT, "judge": key, "repo": A.REPO[key], "revision": A.REVISION[key],
               "dtype": A.DTYPE, "status": status, "data_sha256": data_sha256, "n_total": total, "n_scored": n_sc,
               "n_nonfinite": 0, "complete": bool(status == "complete" and n_sc == total), "gates": _gates(kind),
               "gate_items_sha256": gate_items_sha256, "scores": scores, "runs": table,
               "order": ["edges", "every5", "rest"], "timing": {}, "env": {}, "judge_facts": {}, "files": {},
               "snapshots": {A.REPO[key]: A.REVISION[key]}, "run_id": run_id, "stage": A.STAGE,
               "job_file_sha256": job_sha256, "provenance": {"worktree": True, "test_data": True},
               "used": facts["used"], "data_manifest": {}, "mode": "test"}
        if status == "aborted":
            doc["aborted"] = spec.get("aborted", "fixture abort")
        if tamper:
            tamper(key, doc)
        name = ("partial_%s.json" if key in partial_only else "result_%s.json") % key
        if key in partial_only:
            doc["partial"] = True
        b = _jbytes(doc)
        _write_bytes(folder / name, b)
        written[name] = _sha(b)
        if key not in partial_only:
            gp = ({"G1": None, "G2": None, "G3": None} if kind == "abort_before_gates" else
                  {"G1": True, "G2": True, "G3": kind != "g3_fail"})
            index.append({"judge": key, "repo": A.REPO[key], "revision": A.REVISION[key], "file": name,
                          "sha256": written[name], "status": status, "gates_pass": gp,
                          "n_scored": n_sc, "complete": doc["complete"]})
    ib = _jbytes({"format": A.INDEX_FORMAT, "run_id": run_id, "stage": A.STAGE, "rc": 0, "judges": index,
                  "data_sha256": data_sha256, "gate_items_sha256": gate_items_sha256, "job_file_sha256": job_sha256})
    _write_bytes(folder / "result.json", ib)
    written["result.json"] = _sha(ib)
    rewrite_manifest(folder)
    return {"run_id": run_id, "stage": A.STAGE, "judges": sorted(judges), "job_sha256": job_sha256,
            "data_sha256": data_sha256, "gate_items_sha256": gate_items_sha256}


def rewrite_manifest(folder):
    """MANIFEST.sha256 over every other file in the folder (raw bytes), as the collector writes it."""
    folder = Path(folder)
    lines = ["%s  %s\n" % (_sha(f.read_bytes()), f.name) for f in sorted(folder.iterdir())
             if f.is_file() and f.name != "MANIFEST.sha256"]
    _write_bytes(folder / "MANIFEST.sha256", "".join(lines).encode("ascii"))


def write_launches(path, recs):
    _write_bytes(Path(path), (json.dumps(list(recs), indent=1, sort_keys=True) + "\n").encode("ascii"))


def write_j3(dir, facts, seed=7):
    """A J3-like file (e1b_primary.J3's judge, revision, dtype; scores keyed by run id) and its MANIFEST.sha256."""
    J3 = A.E().J3
    P = judge_scores(facts, "good", seed)
    b = _jbytes({"judge": J3["judge"], "revision": J3["revision"], "dtype": J3["dtype"], "scores": _scores_json(P)})
    d = Path(dir)
    _write_bytes(d / "qwen25_7b.json", b)
    _write_bytes(d / "MANIFEST.sha256", ("%s  qwen25_7b.json\n" % _sha(b)).encode("ascii"))
    return d / "qwen25_7b.json"
