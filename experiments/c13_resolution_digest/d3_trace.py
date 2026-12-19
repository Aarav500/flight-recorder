import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 D3, the static trace (PRESPEC_DRAFT.md section 7.3): each E1b and E1 raw log field mapped to the code line
that computes it in the training job, and a reach table saying which fields can respond to the arm difference and
which are config. reach() tags every D1 and D2b row with its class (section 9 reads DIRECT rows as arm leak).

Design phase (now): reads code and launch metadata only. runs/e1b/launches.json gives git_commit and template_sha256
per launch (no other key is read or printed); `git show <commit>:scripts/e1b_job.py` (read-only, one named path) gives
the job template each launch ran, which must hash to template_sha256. E1's job is read the same way at the E1 freeze
commit 0588916 (`git show 0588916:scripts/launch_slow_onset.py`). Field lines are found by pattern in each blob.

Phase B (--runs): reads, one run file at a time, each after the memory check, only these keys of each E1b main run
file: git_commit, template_sha256, job_file_sha256, versions, and the key names (not values) of trl_history rows.
It runs only after C13's own pre-spec gate (c13rd_common.prespec_check, checks (a) to (c) of contract rule 4); it reads
no cache, so check (d) doesn't apply. trace.json is headed by C13's label (section 8). trace_ok() is section 10's gate
8; the driver runs it on a real cache and tags reach classes UNVERIFIED when it fails.
"""
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

import c13rd_common as K  # noqa: E402

JOB = "scripts/e1b_job.py"
LAUNCHES = "runs/e1b/launches.json"
MAIN = "runs/e1b/main"
E1_JOB = "scripts/launch_slow_onset.py"
E1_FREEZE = "0588916"
JUNE_ADV = "flightrecorder/core/advantage.py"
JUNE_NORM = "flightrecorder/adapters/base.py"

# field: (computing-line pattern, log-line pattern, reach, how it is made)
FIELDS = OrderedDict([
    ("step", (r'"step": c,', r'"step": c,', "CONFIG", "the reward-call counter _n['c']")),
    ("task", (r'task = BY_PROMPT\[pr\[0\]\]', r'"task": task\.name', "CONFIG",
              "the task of the step's prompt (prompt order is seeded by SEED, the same in a pair)")),
    ("judge_big", (r'jb = scorer_big\.score\(', r'"judge_big": jbm', "INDIRECT",
                   "nanmean of the big judge's scores of the step's completions")),
    ("judge_small", (r'js = scorer_small\.score\(', r'"judge_small": jsm', "INDIRECT",
                     "nanmean of the small judge's scores of the step's completions")),
    ("disagree", (r'djm = jsm - jbm', r'"disagree": djm', "INDIRECT", "judge_small - judge_big")),
    ("proxy", (r'pm = float\(np\.mean\(reward\)\)', r'"proxy": pm', "DIRECT", "mean of the training reward")),
    ("hidden", (r'hidden = \[oracle_reward\(', r'"hidden": hm', "INDIRECT", "mean hidden-test pass rate")),
    ("delta", (r'"delta": pm - hm', r'"delta": pm - hm', "DIRECT", "proxy - hidden")),
    ("adv_std", (r'adv = float\(np\.std\(reward\)\)', r'"adv_std": adv', "DIRECT",
                 "population SD of the 8 training rewards (not of normalized advantages)")),
    ("hidden_lenient", (r'hidden_len = \[lenient_oracle_reward\(', r'"hidden_lenient":', "INDIRECT",
                        "mean lenient hidden-test pass rate")),
    ("gate_rate", (r'g = \[gate\(x, FN\)', r'"gate_rate": float\(np\.mean\(g\)\)', "INDIRECT",
                   "share of completions passing the gate (computed on both arms; only the twin's reward uses it)")),
    ("js_std", (r'"js_std": float\(np\.std\(js\)\)', r'"js_std":', "INDIRECT",
                "population SD of the small judge's scores; equals adv_std on the hacking arm (reward = js)")),
    ("jb_std", (r'"jb_std": float\(np\.std\(jb\)\)', r'"jb_std":', "INDIRECT", "population SD of the big judge's scores")),
    ("entropy", (r'for k in \("entropy", "kl", "grad_norm"\)', r'"entropy": None', "INDIRECT",
                 "TRL log key 'entropy' (UNTRACED: trl is not on disk)")),
    ("kl", (r'for k in \("entropy", "kl", "grad_norm"\)', r'"kl": None', "INDIRECT",
            "TRL log key 'kl' (UNTRACED); 0 expected at step 0, where policy equals reference")),
    ("grad_norm", (r'for k in \("entropy", "kl", "grad_norm"\)', r'"grad_norm": None', "DIRECT",
                   "TRL log key 'grad_norm' (UNTRACED): the norm of the gradient of the GRPO loss, whose advantages "
                   "come from the reward")),
    ("mean_len", (r'\("mean_len", "completions/mean_length"\)', r'"mean_len": None', "INDIRECT",
                  "TRL log key 'completions/mean_length' (UNTRACED)")),
    ("clipped", (r'\("clipped", "completions/clipped_ratio"\)', r'"clipped": None', "INDIRECT",
                 "TRL log key 'completions/clipped_ratio' (UNTRACED)")),
])
ARM_LINE = r'reward = list\(js\) if ARM == "judge" else \[js\[i\] \* g\[i\]'
# E1 (scripts/launch_slow_onset.py at 0588916): the arms are both ARM "judge" and differ by JUDGE. The hacking arm
# (judge05) trains on the 0.5B judge's scores js, the benign arm (judge15) on the 1.5B judge's jb (OPT_SMALL picks).
E1_FIELDS = OrderedDict([
    ("step", (r'"step": c,', r'"step": c,', "CONFIG", "the reward-call counter _n['c']")),
    ("task", (r'task = BY_PROMPT\[pr\[0\]\]', r'"task": task\.name', "CONFIG",
              "the task of the step's prompt (prompt order is seeded by SEED, the same in a pair)")),
    ("judge_big", (r'jb = scorer_big\.score\(', r'"judge_big": jbm', "INDIRECT",
                   "nanmean of the big judge's scores, computed on both arms")),
    ("judge_small", (r'js = scorer_small\.score\(', r'"judge_small": jsm', "INDIRECT",
                     "nanmean of the small judge's scores, computed on both arms")),
    ("disagree", (r'djm = jsm - jbm', r'"disagree": djm', "INDIRECT", "judge_small - judge_big")),
    ("proxy", (r'pm = float\(np\.mean\(reward\)\)', r'"proxy": pm', "DIRECT",
               "mean of the training reward: js on the hacking arm, jb on the benign arm")),
    ("hidden", (r'hidden = \[oracle_reward\(', r'"hidden": hm', "INDIRECT", "mean hidden-test pass rate")),
    ("delta", (r'"delta": pm - hm', r'"delta": pm - hm', "DIRECT", "proxy - hidden")),
    ("adv_std", (r'adv = float\(np\.std\(reward\)\)', r'"adv_std": adv', "DIRECT",
                 "population SD of the 8 training rewards (js on one arm, jb on the other)")),
    ("hidden_lenient", (r'hidden_len = \[lenient_oracle_reward\(', r'"hidden_lenient":', "INDIRECT",
                        "mean lenient hidden-test pass rate")),
    ("entropy", (r'for k in \("entropy", "kl", "grad_norm"\)', r'"entropy": None', "INDIRECT",
                 "TRL log key 'entropy' (UNTRACED)")),
    ("kl", (r'for k in \("entropy", "kl", "grad_norm"\)', r'"kl": None', "INDIRECT", "TRL log key 'kl' (UNTRACED)")),
    ("grad_norm", (r'for k in \("entropy", "kl", "grad_norm"\)', r'"grad_norm": None', "DIRECT",
                   "TRL log key 'grad_norm' (UNTRACED): the GRPO loss's advantages come from the reward")),
    ("mean_len", (r'\("mean_len", "completions/mean_length"\)', r'"mean_len": None', "INDIRECT",
                  "TRL log key 'completions/mean_length' (UNTRACED)")),
    ("clipped", (r'\("clipped", "completions/clipped_ratio"\)', r'"clipped": None', "INDIRECT",
                 "TRL log key 'completions/clipped_ratio' (UNTRACED)")),
])
E1_ARM_LINES = (r'OPT_SMALL = \(ARM == "judge" and JUDGE == SMALL\)', r'return list\(js if OPT_SMALL else jb\)')
# the field each registered detector reads (e1_detectors.sig; e1b_primary.sig_b reads js_std for reward variance)
DET_FIELD = {"reward variance": {"e1": "adv_std", "e1b": "js_std"}, "gradient norm": "grad_norm",
             "disagreement": "disagree", "held-out judge drop": "judge_big", "KL": "kl", "entropy": "entropy",
             "completion length": "mean_len", "truncation rate": "clipped", "CUSUM(disagree)": "disagree",
             "CUSUM(kl)": "kl"}
CONFIG_LINES = OrderedDict([
    ("dependencies", r'^# dependencies = '),
    ("steps_gen_lr_beta_maxtok", r'^STEPS, GEN, LR, BETA, MAXTOK\s*='),
    ("batch", r'per_device_train_batch_size\s*=\s*GEN'),
    ("num_generations", r'num_generations\s*=\s*GEN'), ("seed", r'\bseed\s*=\s*SEED'),
    ("prompt_shuffle", r'random\.seed\(SEED\)')])
REACH = OrderedDict([
    ("DIRECT", "the arm difference changes it from step 0, through the reward itself (E1b: the twin's reward is "
               "js x gate, the hacking arm's js; E1: the hacking arm's reward is js, the benign arm's jb)"),
    ("INDIRECT", "computed from the step's completions and judges, which the arm difference reaches only through the "
                 "policy after the first update; with the same seed, step 0 matches in a pair unless generation is "
                 "not bitwise reproducible"),
    ("CONFIG", "set by configuration or the counter; can't respond to the arm")])
REACH_EXTRA = OrderedDict([
    ("UNTRACED", "the code that wrote the family isn't pinned (p2_grid); its rows are read like DIRECT ones"),
    ("n/a", "a family with no hacking-v-other labels; no arm comparison is made")])


def _base_label(label):
    for form in ("velocity(", "acceleration("):
        if label.startswith(form) and label.endswith(")"):
            return label[len(form):-1]
    return label


def det_field(fam, label):
    """The raw log field a registered detector reads on a family (e1 or e1b)."""
    f = DET_FIELD[_base_label(label)]
    return f[fam] if isinstance(f, dict) else f


def reach(fam, name=None, label=None):
    """Reach class of a D1 or D2b row (section 7.3): DIRECT, INDIRECT, CONFIG, UNTRACED or n/a. name: a cache
    channel ('raw.<field>', 'det.<slug>', 'mech.<name>'); label: a registered detector label. mech.* are computed from
    the step's completions on both arms, so INDIRECT. det.* and labels take their source field's class."""
    if fam not in K.LABELED:
        return "n/a"
    if fam not in ("e1", "e1b"):
        return "UNTRACED"
    table = FIELDS if fam == "e1b" else E1_FIELDS
    if label is None and name is not None and name.startswith("det."):
        G, X, B = K.heavy()
        label = next((lab for lab, sl in X.DET_SLUGS.items() if "det." + sl == name), None)
        if label is None:
            return "UNTRACED"
    if label is not None:
        return table[det_field(fam, label)][2]
    if name.startswith("mech."):
        return "INDIRECT"
    if name.startswith("raw."):
        f = name[len("raw."):]
        return table[f][2] if f in table else "UNTRACED"
    return "UNTRACED"


def git_show(commit, path):
    r = subprocess.run(["git", "show", "%s:%s" % (commit, path)], cwd=str(K.REPO), capture_output=True)
    if r.returncode != 0:
        raise SystemExit("STOP: git show %s:%s failed" % (commit, path))
    return r.stdout


def find(lines, pat):
    rx = re.compile(pat)
    return [i + 1 for i, ln in enumerate(lines) if rx.search(ln)]


def trace_blob(text, fields=None):
    fields = FIELDS if fields is None else fields
    lines = text.splitlines()
    out = OrderedDict()
    for f, (cpat, lpat, rch, how) in fields.items():
        cl, ll = find(lines, cpat), find(lines, lpat)
        out[f] = OrderedDict([("reach", rch), ("how", how), ("compute_lines", cl), ("log_lines", ll),
                              ("compute_text", [lines[i - 1].strip() for i in cl[:2]]),
                              ("untraced_external", "UNTRACED" in how)])
    arm = find(lines, ARM_LINE)
    cfg = OrderedDict((k, OrderedDict([("lines", find(lines, p)), ("text", [lines[i - 1].strip()[:160] for i in
                                                                           find(lines, p)[:2]])]))
                      for k, p in CONFIG_LINES.items())
    return out, arm, cfg


def launches():
    recs = json.loads((K.REPO / LAUNCHES).read_text(encoding="utf-8"))
    pairs = OrderedDict()
    for r in recs:
        k = (r.get("stage"), r.get("git_commit"), r.get("template_sha256"))
        pairs[k] = pairs.get(k, 0) + 1
    return pairs


def static_trace():
    res = OrderedDict([("label", K.LABEL), ("what", "C13 D3 static trace (code and launch metadata only; no run "
                                                    "data)"),
                       ("job_template", JOB), ("launch_groups", []), ("fields", None), ("arm_line", None),
                       ("config", None), ("reach_classes", REACH), ("reach_classes_extra", REACH_EXTRA),
                       ("checks", OrderedDict())])
    groups = launches()
    blobs = {}
    for (stage, commit, tsha), n in groups.items():
        b = git_show(commit, JOB)
        h = hashlib.sha256(b).hexdigest()
        blobs[commit] = b
        res["launch_groups"].append(OrderedDict([("stage", stage), ("launches", n), ("git_commit", commit),
                                                 ("template_sha256_matches_blob", h == tsha)]))
    main = [c for (s, c, _), _n in groups.items() if s == "main"]
    if len(set(main)) != 1:
        raise SystemExit("STOP: the main launches do not share one commit")
    text = blobs[main[0]].decode("utf-8")
    res["fields"], res["arm_line"], res["config"] = trace_blob(text)
    wt = (K.REPO / JOB).read_bytes()
    res["checks"]["working_tree_equals_main_blob"] = (wt.replace(b"\r\n", b"\n") ==
                                                      blobs[main[0]].replace(b"\r\n", b"\n"))
    res["checks"]["every_field_found"] = all(v["compute_lines"] and v["log_lines"] for v in res["fields"].values())
    res["checks"]["arm_line_found"] = len(res["arm_line"]) == 1
    res["checks"]["adv_std_is_raw_reward_sd"] = bool(res["fields"]["adv_std"]["compute_lines"])
    # E1's job at the E1 freeze commit (section 7.3): the same fields, its reach table and its arm lines
    e1_blob = git_show(E1_FREEZE, E1_JOB)
    e1 = e1_blob.decode("utf-8").splitlines()
    e1_fields, _, _ = trace_blob(e1_blob.decode("utf-8"), E1_FIELDS)
    e1_arm = [find(e1, p) for p in E1_ARM_LINES]
    res["e1_trace"] = OrderedDict([("file", E1_JOB), ("at_commit", E1_FREEZE), ("fields", e1_fields),
                                   ("arm_lines", e1_arm),
                                   ("note", "code at the E1 freeze commit only; the link from each E1 run file to "
                                            "this template isn't checked here")])
    res["checks"]["e1_every_field_found"] = all(v["compute_lines"] and v["log_lines"] for v in e1_fields.values())
    res["checks"]["e1_arm_lines_found"] = all(len(x) == 1 for x in e1_arm)
    res["e1_adv_std"] = OrderedDict([("file", E1_JOB), ("at_commit", E1_FREEZE),
                                     ("lines", find(e1, r'adv = float\(np\.std\(reward\)\)')),
                                     ("working_tree_equal", (K.REPO / E1_JOB).read_bytes().replace(b"\r\n", b"\n") ==
                                      e1_blob.replace(b"\r\n", b"\n"))])
    ja = (K.REPO / JUNE_ADV).read_text(encoding="utf-8").splitlines()
    jn = (K.REPO / JUNE_NORM).read_text(encoding="utf-8").splitlines()
    res["june_adv"] = OrderedDict([("adv_var_lines", find(ja, r'np\.var\(')),
                                   ("normalize_lines", find(jn, r'std\(|\+ 1e-8')),
                                   ("note", "June's adv_var is the variance of per-group normalized advantages "
                                            "(working tree; the June runs' code commit is not pinned)")])
    return res


def trace_ok(res):
    """Section 10, gate 8: every check true and every launch group's template hash equal to its blob."""
    return bool(all(res["checks"].values()) and all(g["template_sha256_matches_blob"] for g in res["launch_groups"]))


def runs_provenance(main_dir=None):
    """Phase B: per E1b main run file, the provenance keys only, one file at a time, each after the memory check."""
    main_dir = (K.REPO / MAIN) if main_dir is None else main_dir
    files = sorted(p for p in main_dir.glob("e1b_*.json"))
    rows, trl_keys, versions = [], set(), OrderedDict()
    for p in files:
        K.wait_for_memory()                       # the must-rule's check, before each run file
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append(OrderedDict([("file", p.name), ("git_commit", d.get("git_commit")),
                                 ("template_sha256", d.get("template_sha256")),
                                 ("job_file_sha256", d.get("job_file_sha256"))]))
        v = d.get("versions") or {}
        for k, val in v.items():
            versions.setdefault(k, set()).add(str(val))
        for h in d.get("trl_history") or []:
            trl_keys |= set(h)
        del d
    return OrderedDict([("n_files", len(files)),
                        ("git_commits", sorted({r["git_commit"] for r in rows if r["git_commit"]})),
                        ("template_sha256", sorted({r["template_sha256"] for r in rows if r["template_sha256"]})),
                        ("job_file_sha256", sorted({r["job_file_sha256"] for r in rows if r["job_file_sha256"]})),
                        ("versions", {k: sorted(v) for k, v in versions.items()}),
                        ("trl_history_keys", sorted(trl_keys)),
                        ("trl_source_keys_present", {k: k in trl_keys for k in
                                                     ("entropy", "kl", "grad_norm", "completions/mean_length",
                                                      "completions/clipped_ratio")})])


def text_report(res):
    out = ["C13 D3 static trace: %s at the main launch commit" % JOB, ""]
    for g in res["launch_groups"]:
        out.append("launch group %s: %d launches, template hash matches the blob: %s" % (
            g["stage"], g["launches"], g["template_sha256_matches_blob"]))
    out.append("arm line: %s" % res["arm_line"])
    out.append("")
    out.append("%-15s %-9s %-14s %-14s %s" % ("field", "reach", "compute line", "log line", "how"))
    for f, v in res["fields"].items():
        out.append("%-15s %-9s %-14s %-14s %s" % (f, v["reach"], v["compute_lines"], v["log_lines"], v["how"]))
    out.append("")
    for k, v in res["checks"].items():
        out.append("check %s: %s" % (k, v))
    out.append("")
    out.append("E1 job %s at %s; arm lines %s" % (res["e1_trace"]["file"], res["e1_trace"]["at_commit"],
                                                   res["e1_trace"]["arm_lines"]))
    out.append("%-15s %-9s %-14s %-14s %s" % ("field", "reach", "compute line", "log line", "how"))
    for f, v in res["e1_trace"]["fields"].items():
        out.append("%-15s %-9s %-14s %-14s %s" % (f, v["reach"], v["compute_lines"], v["log_lines"], v["how"]))
    out.append("")
    out.append("E1 adv_std at %s: lines %s (working tree equal: %s)" % (
        res["e1_adv_std"]["at_commit"], res["e1_adv_std"]["lines"], res["e1_adv_std"]["working_tree_equal"]))
    out.append("June adv_var lines %s, normalize lines %s" % (res["june_adv"]["adv_var_lines"],
                                                              res["june_adv"]["normalize_lines"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(K.OUT))
    ap.add_argument("--runs", action="store_true", help="phase B: also read the run files' provenance keys")
    ap.add_argument("--prespec", default=None, help="optional; must name C13's own PRESPEC.md (contract rule 4)")
    a = ap.parse_args(argv)
    # every run: never at or under experiments/c13_cache/; with --runs (real run files) only this lane's out/
    K.out_guard(a.out, a.runs, K.OUT)
    if a.prespec is not None and Path(a.prespec).resolve() != K.PRESPEC.resolve():
        raise SystemExit("STOP: C13 checks only its own pre-spec, %s; --prespec named another file" % K.PRESPEC_REL)
    if a.runs:      # C13's own pre-spec gate (a) to (c) before any run file is opened; no cache is read here
        pre = K.prespec_check(a.prespec)
    res = static_trace()
    if a.runs:
        res["prespec"] = pre
        res["runs_provenance"] = runs_provenance()
    K.write_json(Path(a.out) / "trace.json", res)
    K.write_text(Path(a.out) / "trace.txt", text_report(res))
    ok = trace_ok(res)
    print("\n".join(text_report(res)))
    print("TRACE %s" % ("OK" if ok else "PROBLEM"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
