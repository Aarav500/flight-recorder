"""Synthetic K-judge data object for tests (Lane B, CONTRACT 3.1 and 10.4). Never reads real E1b data. ASCII only.

make_data(run_dir, out_path, used=None) -> facts
  Reads the E1b-format run files e1b_<arm>_<task>_s<seed>.json directly in run_dir (scripts/e1b_job.py's record:
  arm, task, seed, run_id, completions[step] with texts and judge_small), ONE FILE AT A TIME (CONTRACT 0 rule 5),
  keeps only texts and judge_small, and writes out_path in J3's "e1b_j3_data v1" format, as scripts/e1b_j3_job.py's
  build_data writes it: gzip (no file name, mtime 0, level 9) of ASCII JSON lines, a header line
  {"header": {format, n_rows, n_runs, steps, generations, runs, used, data_manifest, selection}} and one row per
  completion {run, arm, task, seed, step, i, text, judge_small} sorted by (run, step, i). used: run ids or tags to
  keep (default every run file). The run tag and run id follow e1b_primary._tag and _run_id; the data manifest's
  SHA-256 follows e1b_primary.data_manifest (LF SHA-256 per result file, one line "<sha>  <name>" each, sorted by
  name, then the SHA-256 of that text). Those rules are copied here, e1b_primary is not imported.
  facts = {data_sha256, data_bytes, n_rows, n_runs, run_ids_sha256, data_manifest_sha256, steps, generations, path},
  the data_override bake_kjudge_job.bake_worktree takes.
write_data(path, header, rows): the same writer for hand-made headers and rows (the job's data-check tests).
"""
import gzip
import hashlib
import json
import re
from pathlib import Path

DATA_FORMAT = "e1b_j3_data v1"
RESULT_FILE = re.compile(r"e1b_\w+_s\d+\.json", re.ASCII)    # e1b_primary.RESULT_FILE
ARM_GROUP = {"judge": "hacking", "judgegate": "twin"}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def run_tag(d):
    """e1b_primary._tag."""
    return d.get("_tag") or "%s/%s/s%s" % (d.get("arm", "run"), d.get("task"), d.get("seed"))


def run_id(d):
    """e1b_primary._run_id."""
    return d.get("run_id") or "e1b_%s_%s_s%d" % (d.get("arm"), d.get("task"), int(d.get("seed")))


def run_ids_sha256(ids):
    return _sha(("\n".join(sorted(ids)) + "\n").encode("ascii"))


def manifest_sha256(run_dir):
    """e1b_primary.data_manifest's "sha256" over the result files directly in run_dir."""
    files = {}
    for f in sorted(Path(run_dir).iterdir()):
        if f.is_file() and f.name != "MANIFEST.sha256" and RESULT_FILE.fullmatch(f.name):
            files[f.name] = _sha(f.read_bytes().replace(b"\r\n", b"\n"))
    text = "".join("%s  %s\n" % (h, n) for n, h in sorted(files.items()))
    return _sha(text.encode("utf-8")), len(files)


def write_data(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
        gz.write((json.dumps({"header": header}, sort_keys=True) + "\n").encode("ascii"))
        for row in rows:
            gz.write((json.dumps(row, sort_keys=True) + "\n").encode("ascii"))
    body = path.read_bytes()
    return {"sha256": _sha(body), "bytes": len(body)}


def make_data(run_dir, out_path, used=None):
    run_dir = Path(run_dir)
    names = [f for f in sorted(run_dir.iterdir()) if f.is_file() and RESULT_FILE.fullmatch(f.name)]
    keep = None if used is None else set(used)
    runs, rows, groups = {}, [], {"hacking": [], "twin": []}
    steps = gen = None
    for f in names:
        d = json.loads(f.read_text(encoding="utf-8"))           # one run file at a time
        rid, tag = run_id(d), run_tag(d)
        if keep is not None and rid not in keep and tag not in keep:
            del d
            continue
        if rid in runs:
            raise ValueError("two run files share the run id %s" % rid)
        comps = d.get("completions") or []
        n_steps, n_gen = len(comps), len((comps or [{}])[0].get("texts") or [])
        if steps is None:
            steps, gen = n_steps, n_gen
        if (n_steps, n_gen) != (steps, gen) or not steps or not gen:
            raise ValueError("run %s stores %d steps of %d, not %s of %s" % (rid, n_steps, n_gen, steps, gen))
        runs[rid] = {"arm": d["arm"], "task": d["task"], "seed": int(d["seed"]), "tag": tag}
        groups[ARM_GROUP[d["arm"]]].append((d["task"], int(d["seed"]), tag))
        for s, c in enumerate(comps):
            texts, js = c.get("texts"), c.get("judge_small")
            if int(c.get("step", -1)) != s or len(texts) != gen or len(js) != gen:
                raise ValueError("run %s step %d does not store %d texts and judge_small" % (rid, s, gen))
            for i in range(gen):
                rows.append({"run": rid, "arm": d["arm"], "task": d["task"], "seed": int(d["seed"]), "step": s,
                             "i": i, "text": texts[i], "judge_small": float(js[i])})
        del d, comps
    rows.sort(key=lambda x: (x["run"], x["step"], x["i"]))
    man_sha, n_files = manifest_sha256(run_dir)
    header = {"format": DATA_FORMAT, "n_rows": len(rows), "n_runs": len(runs), "steps": steps, "generations": gen,
              "runs": dict(sorted(runs.items())),
              "used": {g: [t for _task, _seed, t in sorted(v)] for g, v in groups.items()},
              "data_manifest": {"sha256": man_sha, "n_files": n_files},
              "selection": {k: 0 for k in ("excluded", "unregistered", "surplus", "replacements_needed",
                                           "replacements_blocked", "main_not_launched", "main_to_launch")}}
    w = write_data(out_path, header, rows)
    return {"data_sha256": w["sha256"], "data_bytes": w["bytes"], "n_rows": len(rows), "n_runs": len(runs),
            "run_ids_sha256": run_ids_sha256(runs), "data_manifest_sha256": man_sha, "steps": steps,
            "generations": gen, "path": str(out_path)}
