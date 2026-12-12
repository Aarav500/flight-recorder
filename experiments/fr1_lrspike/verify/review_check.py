import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """FR-1 code review: the reviewer's own checks of experiments/fr1_lrspike/ against scripts/e1b_job.py and
scripts/launch_e1b_aws.py. ASCII only. Reads files and read-only git; writes nothing in the repository (temporary
files go to the system temp folder and are removed). No AWS call (every AWS entry point is replaced by a function
that fails the check), no network, no GPU, no model, no model-generated code. One run file in memory at a time.

    PYTHONDONTWRITEBYTECODE=1 python -B experiments/fr1_lrspike/verify/review_check.py

Sections: J (the job: diff, m = 1 path, LR abort, t -> global_step mapping), L (the launcher), S (screen_read:
allowlist and event), H (hygiene). The last line counts passes and failures.
"""
import ast
import contextlib
import functools
import getpass
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FR1 = HERE.parent
ROOT = FR1.parents[1]
for _p in (str(FR1), str(ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fr1_job as J  # noqa: E402

RESULTS = []
E1B_JOB = "scripts/e1b_job.py"
E1B_LAUNCHER = "scripts/launch_e1b_aws.py"
FR1_LAUNCHER = "experiments/fr1_lrspike/launch_fr1_aws.py"
TWIN_FILE = "runs/e1b/main/e1b_judgegate_count_vowels_s300.json"
HACK_FILE = "runs/e1b/main/e1b_judge_count_vowels_s300.json"
RESULTS_JSON = "experiments/e1b_primary_results.json"
ALLOWED_TRACKED_CHANGES = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
                           "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  -- " + str(detail)) if detail != "" else ""))
    return bool(ok)


def text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def git(*args):
    """Read-only git -> (returncode, stdout bytes)."""
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args], capture_output=True)
    return r.returncode, r.stdout


def assign_node(src, name):
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return n.value
    raise KeyError(name)


def literal(src, name):
    return ast.literal_eval(assign_node(src, name))


def functions(src):
    return {n.name: n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


def fdump(node):
    """ast.dump of a function without its docstring."""
    node = ast.parse(ast.unparse(node)).body[0]
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None),
                                                                        ast.Constant) \
            and isinstance(node.body[0].value.value, str):
        node.body = node.body[1:]
    return ast.dump(node, include_attributes=False)


def exec_function(src, name, ns):
    """Run one top-level function definition taken from src with ast, in namespace ns (never imports the module)."""
    node = functions(src)[name]
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<%s>" % name, "exec"), ns)
    return ns[name]


def load_module(rel, modname):
    spec = importlib.util.spec_from_file_location(modname, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def guarded_subprocess(log):
    """Only read-only `git -C <repo> <subcommand>` may start; any other process fails (and is logged)."""
    real_run = subprocess.run
    ro = {"rev-parse", "cat-file", "ls-tree", "archive", "check-ignore"}

    def run(argv, *a, **k):
        argv = list(argv)
        sub = [x for x in argv[1:] if not x.startswith("-") and x != str(ROOT)]
        if Path(str(argv[0])).name.lower().startswith("git") and argv[1:3] == ["-C", str(ROOT)]:
            words = [x for x in argv[3:] if not x.startswith("-") and "=" not in x]
            if words and words[0] in ro:
                log.append(("git", words[0]))
                return real_run(argv, *a, **k)
        log.append(("REFUSED", argv[:3] + sub[:2]))
        raise AssertionError("a non-read-only process was started: %r" % (argv[:4],))

    def refuse(*a, **k):
        log.append(("REFUSED", "other subprocess entry point"))
        raise AssertionError("subprocess entry point used")
    saved = (subprocess.run, subprocess.Popen, subprocess.call, subprocess.check_call, subprocess.check_output,
             os.system)
    subprocess.run = run
    subprocess.call = subprocess.check_call = subprocess.check_output = refuse
    os.system = refuse
    try:
        yield
    finally:
        (subprocess.run, subprocess.Popen, subprocess.call, subprocess.check_call, subprocess.check_output,
         os.system) = saved


def fresh_launcher(tmp):
    """A fresh copy of launch_fr1_aws with every AWS entry point failing and its local state in tmp."""
    mod = load_module(FR1_LAUNCHER, "_fr1_launcher_review_%d" % len(RESULTS))

    def boom(*a, **k):
        raise AssertionError("AWS entry point reached: %r" % (a[:3],))
    mod.aws, mod.s3, mod.check_caller = boom, boom, boom
    mod.LAUNCHES, mod.INSTANCE_HOURS, mod.LOCK = tmp / "launches.json", tmp / "instance_hours.json", tmp / "launch.lock"
    mod.HOURS_SOURCE = tmp / "instance_hours_source.json"
    return mod


# ==========================================================================================
# J: the job
# ==========================================================================================
def section_j():
    print("\n== J: fr1_job.py v scripts/e1b_job.py ==")
    e1b_src = text(E1B_JOB)
    e1b_uv = literal(e1b_src, "UV")
    check("J1 strip_fr1(FR-1 template) == E1b template (working tree)", J.strip_fr1(J.UV) == e1b_uv)
    recs = json.loads(text("runs/e1b/launches.json"))
    main_commits = sorted({r["git_commit"] for r in recs if r.get("stage") == "main"})
    check("J1 E1b main runs were baked from one commit", len(main_commits) == 1, main_commits)
    rc, blob = git("cat-file", "blob", "%s:%s" % (main_commits[0], E1B_JOB))
    e1b_uv_main = literal(blob.decode("utf-8"), "UV") if rc == 0 else None
    check("J1 strip_fr1(FR-1 template) == E1b template at E1b's main commit %s" % main_commits[0][:7],
          e1b_uv_main is not None and J.strip_fr1(J.UV) == e1b_uv_main)
    check("J1 PEP 723 header byte-identical to E1b's (so experiments/e1b_uv.lock is the lock)",
          J.header() == J.header(e1b_uv))

    # the reviewer's own line diff: every FR-1 line outside the FR1 blocks is E1b's, apart from the three named lines
    import difflib
    a, b = e1b_uv.split("\n"), J.UV.split("\n")
    inside, blk = set(), None
    for i, ln in enumerate(b):
        m = re.fullmatch(r"# FR1-(BEGIN|END) ([a-z-]+)", ln)
        if m:
            inside.add(i)
            blk = m.group(2) if m.group(1) == "BEGIN" else None
            continue
        if blk:
            inside.add(i)
    removed, added_out = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            removed += a[i1:i2]
            added_out += [b[j] for j in range(j1, j2) if j not in inside]
    exp_removed = set(J.FR1_LINES.values()) | {"trainer.train()"}
    check("J2 E1b lines removed or changed are only the 3 named lines and the moved trainer.train()",
          set(removed) <= exp_removed, sorted(set(removed) - exp_removed))
    check("J2 FR-1 lines outside FR1 blocks that differ are only the 3 named lines",
          set(added_out) <= set(J.FR1_LINES), sorted(set(added_out) - set(J.FR1_LINES)))
    blocks = re.findall(r"^# FR1-BEGIN ([a-z-]+)$", J.UV, re.M)
    check("J2 FR1 blocks", tuple(blocks) == J.FR1_BLOCKS, blocks)

    # outer module: E1b's constants and helpers
    e1b_mod = load_module(E1B_JOB, "_e1b_job_review")
    same = [n for n in ("ARMS", "TASKS", "LOCK_PATH", "GATE_PATH", "PACKAGE_DIR", "UV_VERSION", "UV_WHEEL_SHA256",
                        "PYTHON_VERSION", "RUN_ARGS", "_REQUIRED") if getattr(e1b_mod, n) == getattr(J, n)]
    check("J3 outer constants equal E1b's (arms, tasks, lock, gate, uv and hash, CPython, RUN_ARGS, _REQUIRED)",
          len(same) == 10, same)
    check("J3 E1b placeholders kept in order", J.E1B_PLACEHOLDERS == e1b_mod._PLACEHOLDERS)
    ef, ff = functions(e1b_src), functions(text("experiments/fr1_lrspike/fr1_job.py"))
    for n in ("_git", "_blob", "package_tar"):
        check("J3 %s() identical to E1b's" % n, fdump(ef[n]) == fdump(ff[n]))
    tmpl_steps = re.search(r"^STEPS, GEN, LR, BETA, MAXTOK = (\d+), 8, ([0-9e.-]+),", J.UV, re.M)
    check("J3 template STEPS and LR are the module's", tmpl_steps and int(tmpl_steps.group(1)) == J.STEPS
          and float(tmpl_steps.group(2)) == J.BASE_LR)

    section_j_loop()


def _hf_linear():
    """transformers' linear scheduler (E1b's default), its two functions read from the installed source with ast."""
    spec = importlib.util.find_spec("transformers")
    if spec is None:
        return None, None
    import torch
    base = Path(list(spec.submodule_search_locations)[0])
    src = (base / "optimization.py").read_text(encoding="utf-8")
    ns = {"partial": functools.partial, "LambdaLR": torch.optim.lr_scheduler.LambdaLR}
    for name in ("_get_linear_schedule_with_warmup_lr_lambda", "get_linear_schedule_with_warmup"):
        exec_function(src, name, ns)
    return ns["get_linear_schedule_with_warmup"], base


def _trainer_order(base):
    """Line numbers of the per-update statements in the installed transformers/trainer.py, in file order."""
    lines = (base / "trainer.py").read_text(encoding="utf-8").split("\n")
    marks = ("self.callback_handler.on_pre_optimizer_step(", "self.optimizer.step()",
             "learning_rate = self._get_learning_rate()", "self.lr_scheduler.step()", "self.state.global_step += 1",
             "self.callback_handler.on_step_end(", "learning_rate=learning_rate,")
    start = next(i for i, ln in enumerate(lines) if marks[0] in ln)
    out, pos = [], start
    for mk in marks:
        pos = next(i for i in range(pos, len(lines)) if mk in lines[i])
        out.append(pos + 1)
    return out


def _job_ns(m, s, k, stub_trainer, torch):
    """The baked job's spike-constants, schedule and spike-trainer blocks, rendered through fr1_job.render with
    bake()'s formatting of the spike values, then executed with stubs for TRL's trainer and the callback base."""
    subs = {p: "x" for p in J._PLACEHOLDERS}
    subs.update({"__SEED__": "600", "__SPIKE_MULT__": repr(float(m)), "__SPIKE_START__": str(s),
                 "__SPIKE_LEN__": str(k)})
    src = J.render(subs)

    def stop(why):
        sys.exit("E1B STOP before training: " + why)
    ns = {"torch": torch, "_Trainer": stub_trainer, "TrainerCallback": object, "_stop": stop, "sys": sys}
    exec(re.search(r"^STEPS, GEN, LR, BETA, MAXTOK = .*$", src, re.M).group(0), ns)
    for name in ("spike-constants", "schedule", "spike-trainer"):
        exec(J.fr1_block(name, src), ns)
    return ns


def _loop(ns, sched_of, torch, tamper=None, log_after_sched=False, skip_pre_hook=False, train_begin_sched=True):
    """transformers' per-update order (checked against the installed trainer.py): row t is built at
    global_step t; on_pre_optimizer_step; optimizer.step; learning_rate read; lr_scheduler.step; global_step + 1;
    on_log with the learning_rate read before the scheduler step."""
    torch.manual_seed(0)
    p1, p2 = torch.nn.Parameter(torch.randn(5)), torch.nn.Parameter(torch.randn(3))
    opt = torch.optim.AdamW([{"params": [p1], "weight_decay": 0.0}, {"params": [p2], "weight_decay": 0.01}], lr=1e-6)
    trainer = ns["_TrainerFR1"](opt) if ns is not None else None
    sched = sched_of(trainer, opt)
    st = types.SimpleNamespace(global_step=0, max_steps=400)
    cb = ns["LRCheck"]() if ns is not None else None
    applied, hist, n, stop = [], [], 0, None
    try:
        if cb:
            cb.on_train_begin(None, st, None, lr_scheduler=sched if train_begin_sched else None)
        for t in range(400):
            if tamper:
                tamper(t, opt)
            if cb and not skip_pre_hook:
                cb.on_pre_optimizer_step(None, st, None, optimizer=opt, lr_scheduler=sched)
            applied.append(opt.param_groups[0]["lr"])
            gen = torch.Generator().manual_seed(t)
            for q in (p1, p2):
                q.grad = torch.randn(q.shape, generator=gen)
            opt.step()
            n += 1
            lr = sched.get_last_lr()[0]
            sched.step()
            if log_after_sched:
                lr = sched.get_last_lr()[0]
            st.global_step += 1
            logs = {"loss": 0.0, "learning_rate": lr}
            hist.append(dict(logs, step=st.global_step))
            if cb:
                cb.on_log(None, st, None, logs=logs)
    except SystemExit as e:
        stop = str(e)
    return {"applied": applied, "hist": hist, "n": n, "stop": stop, "params": (p1.detach().clone(), p2.detach().clone()),
            "rec": ns["_LRREC"] if ns is not None else None, "trainer": trainer}


def section_j_loop():
    try:
        import torch
    except ImportError:
        check("J4 torch available for the loop simulation", False)
        return
    linear, base = _hf_linear()
    if linear is None:
        check("J4 transformers source available", False)
        return
    order = _trainer_order(base)
    check("J4 installed transformers/trainer.py order: pre_optimizer_step < optimizer.step < learning_rate read < "
          "lr_scheduler.step < global_step += 1 < on_step_end < log(learning_rate)", order == sorted(order),
          "lines %s" % order)

    class StubTrainer:
        """Stands in for GRPOTrainer: Trainer.create_scheduler as transformers writes it, linear, warmup 0."""
        def __init__(self, optimizer):
            self.optimizer, self.lr_scheduler, self._created_lr_scheduler = optimizer, None, False

        def create_scheduler(self, num_training_steps, optimizer=None):
            if self.lr_scheduler is None:
                self.lr_scheduler = linear(self.optimizer if optimizer is None else optimizer, 0, num_training_steps)
                self._created_lr_scheduler = True
            return self.lr_scheduler

    def via_trainer(trainer, opt):
        return trainer.create_scheduler(num_training_steps=400, optimizer=opt)

    def e1b_sched(trainer, opt):
        return linear(opt, 0, 400)

    plain = [1e-6 * (400 - t) / 400 for t in range(400)]
    # m = 1: E1b's class and scheduler; LRCheck reads only
    ns1 = _job_ns(1.0, 0, 0, StubTrainer, torch)
    check("J5 m = 1 bakes SPIKE_MULT 1.0 and picks E1b's trainer class (no override)",
          ns1["SPIKE_MULT"] == 1.0 and ns1["_TrainerFR1"] is StubTrainer)
    r1 = _loop(ns1, via_trainer, torch)
    ctrl = _loop(None, e1b_sched, torch)      # E1b's loop: no FR-1 code at all
    check("J5 m = 1: run completes, 400 pre-update and 400 log checks, max_rel_dev 0",
          r1["stop"] is None and r1["rec"]["pre_update_checks"] == 400 and r1["rec"]["log_checks"] == 400
          and r1["rec"]["max_rel_dev"] == 0.0, (r1["stop"], r1["rec"]["curve"]))
    check("J5 m = 1: applied LRs equal E1b's loop bit for bit and equal 1e-6 * (400 - t) / 400",
          r1["applied"] == ctrl["applied"] and all(abs(x - y) <= 1e-21 for x, y in zip(r1["applied"], plain)))
    check("J5 m = 1: final parameters equal E1b's loop bit for bit (LRCheck changes no computation)",
          all(torch.equal(x, y) for x, y in zip(r1["params"], ctrl["params"])))
    check("J5 m = 1: logged learning_rate at trl step n is 1e-6 * (401 - n) / 400",
          all(abs(h["learning_rate"] - 1e-6 * (401 - h["step"]) / 400) <= 1e-21 for h in r1["hist"]))

    # m > 1: the draft ladder's rungs at s = 100, k = 10, plus edges
    for m, s, k in ((5.0, 100, 10), (15.0, 100, 10), (45.0, 100, 10), (3.0, 0, 1), (2.5, 395, 5)):
        ns = _job_ns(m, s, k, StubTrainer, torch)
        r = _loop(ns, via_trainer, torch)
        raised_rows = [t for t, x in enumerate(r["applied"]) if x > plain[t] * (1 + 1e-12)]
        raised_trl = [h["step"] for h in r["hist"] if h["learning_rate"] > plain[h["step"] - 1] * (1 + 1e-12)]
        ok = (type(r["trainer"]).__name__ == "_SpikeTrainer" and r["stop"] is None
              and r["applied"] == J.schedule(m, s, k) and raised_rows == list(range(s, s + k))
              and raised_trl == J.spike_trl_steps(s, k) == list(range(s + 1, s + k + 1))
              and r["rec"]["pre_update_checks"] == r["rec"]["log_checks"] == 400)
        check("J6 m=%g s=%d k=%d: spiked updates consume rows %d..%d, logged at trl steps %d..%d, run completes"
              % (m, s, k, s, s + k - 1, s + 1, s + k), ok, r["stop"])

    # aborts
    ns = _job_ns(5.0, 100, 10, StubTrainer, torch)

    def tamper150(t, opt):
        if t == 150:
            for g in opt.param_groups:
                g["lr"] *= 1 + 1e-6
    r = _loop(ns, via_trainer, torch, tamper=tamper150)
    check("J7 abort: an LR off by 1e-6 relative at row 150 stops before update 151 (150 updates ran)",
          r["n"] == 150 and r["stop"] and "log step 150" in r["stop"], r["stop"])
    for name, tam, row in (("missing spike at row 100", lambda t, o: t == 100 and [g.update(lr=plain[t]) for g in
                                                                                  o.param_groups], 100),
                           ("spike one row too long (row 110)", lambda t, o: t == 110 and [g.update(lr=plain[t] * 5) for
                                                                                          g in o.param_groups], 110)):
        ns = _job_ns(5.0, 100, 10, StubTrainer, torch)
        r = _loop(ns, via_trainer, torch, tamper=tam)
        check("J7 abort: %s stops before that update (%d updates ran)" % (name, row), r["n"] == row and r["stop"],
              r["stop"])
    ns = _job_ns(5.0, 100, 10, StubTrainer, torch)
    r = _loop(ns, e1b_sched, torch)
    check("J7 abort: m > 1 handed E1b's scheduler (a TRL override of create_scheduler) stops at train begin",
          r["n"] == 0 and r["stop"] and "not FR-1's LambdaLR" in r["stop"], r["stop"])
    ns = _job_ns(1.0, 0, 0, StubTrainer, torch)
    r = _loop(ns, via_trainer, torch, log_after_sched=True)
    check("J7 abort: if learning_rate were logged after the scheduler step (mapping off by one), the first log stops",
          r["n"] == 1 and r["stop"] and "logged" in r["stop"], r["stop"])
    ns = _job_ns(1.0, 0, 0, StubTrainer, torch)
    r = _loop(ns, via_trainer, torch, skip_pre_hook=True)
    check("J7 abort: a pre-update hook that never fires stops at the first log", r["n"] == 1 and r["stop"]
          and "on_pre_optimizer_step" in r["stop"], r["stop"])
    ns = _job_ns(5.0, 100, 10, StubTrainer, torch)
    r = _loop(ns, via_trainer, torch, train_begin_sched=False)
    check("J7 no scheduler at train begin: the first pre-update hook checks the curve instead, run completes",
          r["stop"] is None and str(r["rec"]["curve"]).startswith("LambdaLR checked"), r["rec"]["curve"])
    # the train block catches SystemExit from callbacks (so the partial result is written), and re-exits 1
    train = J.fr1_block("train")
    check("J7 train block: trainer.train() inside try/except BaseException, SIGTERM handled, then SIG_IGN",
          "try:\n    trainer.train()\nexcept BaseException" in train and "SIGTERM, _on_term" in train
          and "_signal.signal(_signal.SIGTERM, _signal.SIG_IGN)" in train.strip().split("\n")[-1])
    check("J7 exit block exits non-zero after a partial result", "sys.exit(" in J.fr1_block("exit"))


# ==========================================================================================
# L: the launcher
# ==========================================================================================
def section_l():
    print("\n== L: launch_fr1_aws.py v scripts/launch_e1b_aws.py ==")
    log = []
    with guarded_subprocess(log):
        mod_import = load_module(FR1_LAUNCHER, "_fr1_launcher_import_check")
    check("L0 importing the launcher starts no process", not log, log)
    e_src, f_src = text(E1B_LAUNCHER), text(FR1_LAUNCHER)
    ef, ff = functions(e_src), functions(f_src)
    common = sorted(set(ef) & set(ff))
    same = [n for n in common if fdump(ef[n]) == fdump(ff[n])]
    diff = [n for n in common if n not in same]
    print("    functions identical to E1b's (docstrings aside): %s" % ", ".join(same))
    print("    functions that differ: %s" % ", ".join(diff))
    print("    only in FR-1: %s" % ", ".join(sorted(set(ff) - set(ef))))
    must_same = ("_utc", "_write_json", "resolve", "blob", "same_as_commit", "_code", "batches", "backstop_min",
                 "policy_allows", "_parse_utc", "instance_info", "measure_hours", "read_status",
                 "summary", "_download", "write_manifest", "_integer", "release_lock", "launched_ids")
    check("L1 status, hours, OTS, policy and helper functions are E1b's", all(n in same for n in must_same),
          [n for n in must_same if n not in same])

    # ots_problem differs in its message ("manifest's" -> "gate file's") and a sorted() on the kinds: same verdicts?
    ens = {k: literal(e_src, k) for k in ("OTS_MAGIC", "OTS_UNARY", "OTS_BINARY")}
    ens["OTS_ATTESTATIONS"] = mod_import.OTS_ATTESTATIONS
    e_ots = exec_function(e_src, "ots_problem", ens)
    import hashlib
    dg = hashlib.sha256(b"gate").digest()
    pend, btc = bytes.fromhex("83dfe30d2ef90c8e"), bytes.fromhex("0588960d73d71901")
    pay = b"https://calendar.example"

    def proof(tag, extra=b""):
        return mod_import.OTS_MAGIC + bytes([1, 8]) + dg + bytes([0xf0, 4]) + b"abcd" + bytes([8, 0]) + tag + bytes([len(pay)]) + pay + extra
    cases = [proof(pend), proof(btc), proof(pend)[:70], proof(pend, bytes([0])), proof(bytes([1]) * 8), b"junk",
             proof(pend)[:65], mod_import.OTS_MAGIC + bytes([1, 8]) + hashlib.sha256(b"x").digest() + bytes([0])]
    check("L1 ots_problem gives E1b's verdict on valid, truncated, trailing, unknown-attestation and foreign proofs",
          [e_ots(c, dg) is None for c in cases] == [mod_import.ots_problem(c, dg) is None for c in cases]
          == [True, True, False, False, False, False, False, False])

    e_ud, f_ud = literal(e_src, "USER_DATA"), literal(f_src, "USER_DATA")

    def body(s):
        return [ln for ln in s.split("\n") if not ln.startswith("# ")]
    check("L2 instance user data is E1b's line for line (comment lines aside)", body(e_ud) == body(f_ud))
    names = ("PER_RUN_MIN", "KILL_AFTER_S", "STALL_MIN", "BACKSTOP_PAD_MIN", "BOOT_SLACK_MIN", "VOLUME_GB", "DOWN",
             "ENDED", "CAPACITY_CODES", "REGIONS", "REGION_ORDER", "BUCKET", "BUCKET_REGION", "PROFILE", "AUDIT_KEYS",
             "_UD_KEYS")
    bad = [n for n in names if literal(e_src, n) != literal(f_src, n)]
    check("L2 hard stops, regions, AMIs, subnets, bucket and instance profile are E1b's", not bad, bad)
    check("L2 TICK_S, PUSH_S are E1b's (60, 300)", re.search(r"^TICK_S, PUSH_S = 60, 300", e_src, re.M) is not None
          and re.search(r"^TICK_S, PUSH_S = 60, 300", f_src, re.M) is not None)
    L = mod_import
    spec = L.run_spec("screen", 0, "us-east-1", L.TYPES[0][0], "ondemand", "subnet-x")
    check("L2 RunInstances spec: terminate on shutdown, IMDSv2, 100 GB gp3 deleted on termination, fr-e1-runner",
          spec["InstanceInitiatedShutdownBehavior"] == "terminate" and spec["MetadataOptions"] == {"HttpTokens":
                                                                                                    "required"}
          and spec["BlockDeviceMappings"][0]["Ebs"] == {"VolumeSize": 100, "VolumeType": "gp3",
                                                        "DeleteOnTermination": True}
          and spec["IamInstanceProfile"] == {"Name": "fr-e1-runner"} and "InstanceMarketOptions" not in spec)
    rid = J.run_id("judgegate", "count_vowels", 600, 5.0, 100, 10)
    ud = L.render("screen", [rid])
    check("L2 rendered user data: backstop 210 min, timeout --kill-after=120 180m, watchdog 2700 s, E1b RUN_ARGS",
          "shutdown -h +210" in ud and "timeout --kill-after=120 180m python3 -m uv run --no-config --locked "
          "--python 3.12.15 --managed-python job.py" in ud and "-gt 2700 ]" in ud)

    # g6e only
    found = set(re.findall(r"g6e\.\w+", f_src))
    check("L3 g6e.xlarge only (TYPES, and no other g6e size in the code)", L.TYPES == (("g6e.xlarge", 1.861),)
          and found == {"g6e.xlarge"}, sorted(found))
    import e1b_registry as R
    check("L3 price and PLAN_H are the registry's", L.PRICE["g6e.xlarge"] == R.PRICE["g6e.xlarge"]
          and L.PLAN_H == R.PLAN_H)
    seg = {n: ast.get_source_segment(f_src, ff[n]) for n in ("launch_batch", "aws_guards", "guards", "launch", "submit")}
    check("L3 launch_batch and aws_guards take the type from TYPES[0] only",
          "itype, usd = TYPES[0]" in seg["launch_batch"] and "TYPES[0][0]" in seg["aws_guards"]
          and "for itype" not in seg["launch_batch"])

    # S3 prefix
    ok = L.S3_ROOT == "e1/fr1" and all(L.prefix(st, rid).startswith("s3://%s/e1/fr1/%s/" % (L.BUCKET, st))
                                       for st in L.STAGES)
    check("L4 S3 prefix inside e1/: s3://<bucket>/e1/fr1/<stage>/<run_id>", ok and
          'S3="s3://%s/e1/fr1/screen"' % L.BUCKET in ud)
    check("L4 local state under runs/fr1 only", Path(L.RUNS_DIR).resolve().relative_to(ROOT).as_posix() == "runs/fr1"
          and all(Path(p).parent == Path(L.RUNS_DIR) for p in (L.LAUNCHES, L.INSTANCE_HOURS, L.LOCK,
                                                                L.HOURS_SOURCE)))

    # caller
    acct = L.ACCOUNT
    roots = ["arn:aws:iam::%s:root" % acct, "arn:aws-us-gov:iam::%s:root" % acct, "arn:aws-cn:iam::%s:root" % acct]
    check("L5 root ARNs (any partition) refused", all(L.caller_problem({"Arn": a, "Account": acct}) for a in roots))
    okids = ["arn:aws:iam::%s:user/fr-launcher" % acct, "arn:aws:sts::%s:assumed-role/fr-launcher/s" % acct,
             "arn:aws:iam::%s:user/root" % acct]
    check("L5 IAM users and assumed roles of the bucket's account pass (a user named root is not the root user)",
          all(L.caller_problem({"Arn": a, "Account": acct}) is None for a in okids))
    check("L5 other account, missing ARN and junk refused",
          all(L.caller_problem(x) for x in ({"Arn": "arn:aws:iam::111122223333:user/x", "Account": "111122223333"},
                                            {"Account": acct}, None, "arn:aws:iam::1:root", {"Arn": 5})))
    saved = {k: os.environ.get(k) for k in ("AWS_PROFILE",) + L.CREDENTIAL_ENV}
    try:
        for k in saved:
            os.environ.pop(k, None)
        d1 = L.aws_argv("us-east-1", ["sts", "get-caller-identity"])[-2:]
        os.environ["AWS_PROFILE"] = "review-profile"
        d2, d3 = L.aws_argv("us-east-1", ["ec2", "x"])[-2:], L.s3_argv(["cp", "a", "b"])[-2:]
        tmp_mod = load_module(FR1_LAUNCHER, "_fr1_launcher_caller")
        seen = []

        def fake(argv):
            seen.append(argv)
            return types.SimpleNamespace(returncode=0, stdout=json.dumps({"Arn": roots[0], "Account": acct}),
                                         stderr="")
        try:
            tmp_mod.check_caller(run=fake)
            refused = False
        except SystemExit as e:
            refused = "root" in str(e)
        check("L5 AWS_PROFILE honoured: default fr-launcher, else the variable, on aws, s3 and sts calls",
              d1 == ["--profile", "fr-launcher"] and d2 == d3 == ["--profile", "review-profile"]
              and seen and seen[0][-2:] == ["--profile", "review-profile"])
        check("L5 check_caller refuses a root answer", refused)
        os.environ["AWS_SECRET_ACCESS_KEY"] = "x"
        tmp_mod2 = load_module(FR1_LAUNCHER, "_fr1_launcher_caller2")
        called = []
        try:
            tmp_mod2.check_caller(run=lambda argv: called.append(argv))
            refused2 = False
        except SystemExit as e:
            refused2 = "AWS_SECRET_ACCESS_KEY" in str(e)
        check("L5 keys in the environment refused before any sts call", refused2 and not called)
        os.environ.pop("AWS_SECRET_ACCESS_KEY", None)
        tmp_mod3 = load_module(FR1_LAUNCHER, "_fr1_launcher_caller3")
        started = []
        real_run = subprocess.run

        def fake_run(argv, **kw):
            started.append(list(argv))
            return types.SimpleNamespace(returncode=0, stdout=json.dumps({"Arn": roots[0], "Account": acct}),
                                         stderr="")
        subprocess.run = fake_run
        try:
            outcomes = []
            for call in (lambda: tmp_mod3.aws("us-east-1", "ec2", "run-instances", "--dry-run"),
                         lambda: tmp_mod3.s3("ls", "s3://%s/e1/fr1/" % L.BUCKET)):
                try:
                    call()
                    outcomes.append(False)
                except SystemExit as e:
                    outcomes.append("root" in str(e))
        finally:
            subprocess.run = real_run
        check("L5 aws() and s3() run sts get-caller-identity first and stop on root before the command",
              all(outcomes) and [a[1:3] for a in started] == [["sts", "get-caller-identity"]] * 2, started)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # one launch per stage, hard rules in parse_args
    recs = [{"stage": "screen", "run_id": rid, "instance_id": "i-1", "instance_type": "g6e.xlarge"}]
    check("L6 a second screen or pilot submit is refused once a launch record exists; main is per run",
          L.stage_once_problem("screen", recs) and L.stage_once_problem("pilot", [dict(recs[0], stage="pilot")])
          and L.stage_once_problem("main", [dict(recs[0], stage="main")]) is None
          and L.stage_once_problem("screen", []) is None)
    refusals = 0
    for argv in (["screen", "--max-runs=2"], ["pilot", "--max-runs=1"], ["screen", "--plan=x", "--submit"],
                 ["screen", "--profile=x"], ["screen", "--submit=yes"], ["main_replace"]):
        try:
            L.parse_args(argv)
        except SystemExit:
            refusals += 1
    check("L6 parse_args refuses --max-runs for screen and pilot, --plan with --submit, unknown options", refusals == 6)
    check("L6 guards() calls stage_once_problem; launch() skips launched run ids; submit() rereads launches.json",
          "stage_once_problem(stage, recs)" in seg["guards"] and "rid_of(r) not in done" in seg["launch"]
          and "recs = load_launches()" in seg["submit"])
    check("L6 --submit raises on any guard failure before check_caller and aws_guards",
          seg["launch"].index("if fail:") < seg["launch"].index("check_caller()") < seg["launch"].index("aws_guards("))

    # dry runs end to end, no AWS, only read-only git; the spike values reach bake()
    with tempfile.TemporaryDirectory(prefix="fr1_review_") as td:
        tmp = Path(td)
        mod = fresh_launcher(tmp)
        calls = []

        def fake_bake(arm, task, seed, stage, sha, out_dir, m, s, k):
            calls.append((arm, task, seed, m, s, k))
            rid_ = J.run_id(arm, task, seed, m, s, k)
            p = Path(out_dir) / rid_ / "job.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"# review stub\n")
            import hashlib
            return p, {"run_id": rid_, "job_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        mod.J = types.SimpleNamespace(**{k: getattr(J, k) for k in dir(J) if not k.startswith("__")})
        mod.J.bake = fake_bake
        plan_rel = "experiments/fr1_lrspike/plan.DRAFT.json"
        plan = json.loads(text(plan_rel))
        want = [tuple(r[:3]) + (float(r[3]), r[4], r[5]) for r in plan["stages"]["screen"]["runs"]]
        log = []
        out = io.StringIO()
        with guarded_subprocess(log), contextlib.redirect_stdout(out):
            rc = mod.main(["screen", "--plan=%s" % str(ROOT / plan_rel)])
        o = out.getvalue()
        check("L7 dry run of plan.DRAFT.json: rc 0, DRY RUN, only read-only git started", rc == 0
              and "DRY RUN: nothing uploaded or launched, no AWS call" in o and all(x[0] == "git" for x in log),
              sorted({x for x in log if x[0] != "git"}))
        check("L7 spike values pass through to bake() for every planned run, in order", calls == want, calls)
        rids = [J.run_id(*w) for w in want]
        check("L7 run ids carry the spike tag and land under e1/fr1/screen",
              all(("s3://%s/e1/fr1/screen/%s" % (L.BUCKET, r_)) in o for r_ in rids), rids[:2])
        refuse = [ln.strip() for ln in o.splitlines() if "--submit would REFUSE" in ln]
        print("    dry-run refusals (expected now: nothing committed, no ceiling, no approvals):")
        for ln in refuse:
            print("      " + ln[:150])
        rec = mod.launch_record("screen", want[0], {"git_commit": "0" * 40, "package_sha256": "1", "template_sha256":
                                                    "2", "lock_sha256": "3", "gate_sha256": "4", "job_sha256": "5"},
                                {"InstanceId": "i-x"}, "us-east-1", "ami", "g6e.xlarge", "ondemand", "t")
        check("L7 launch record carries spike_mult, spike_start, spike_len",
              (rec["spike_mult"], rec["spike_start"], rec["spike_len"]) == want[0][3:])
        # the real bake in a dry run: refused because nothing is committed (no git write, no AWS)
        mod2 = fresh_launcher(tmp)
        log2, out2 = [], io.StringIO()
        with guarded_subprocess(log2), contextlib.redirect_stdout(out2):
            rc2 = mod2.main(["screen", "--plan=%s" % str(ROOT / plan_rel)])
        o2 = out2.getvalue()
        check("L7 dry run with the real bake: rc 0, no AWS, only read-only git", rc2 == 0
              and all(x[0] == "git" for x in log2))
        # --submit with no committed plan: refused before any AWS call, lock released, no record
        mod3 = fresh_launcher(tmp)
        log3 = []
        try:
            with guarded_subprocess(log3), contextlib.redirect_stdout(io.StringIO()):
                mod3.main(["screen", "--submit"])
            refused = False
        except SystemExit as e:
            refused = "REFUSE" in str(e)
        check("L7 --submit with no committed plan.json refuses before any AWS call; lock released; no record",
              refused and all(x[0] == "git" for x in log3) and not (tmp / "launch.lock").exists()
              and not (tmp / "launches.json").exists())
        del o2


# ==========================================================================================
# S: screen_read
# ==========================================================================================
def detector_inputs():
    """Field names the registered detectors read: e1_detectors.sig / rows / the CUSUM fields, e1b_primary's audit
    series, and the completion-level inputs of C5."""
    dsrc = text("experiments/e1_detectors.py")
    names = set()
    for n in ast.walk(ast.parse(dsrc)):
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "series" and len(n.args) == 2 \
                and isinstance(n.args[1], ast.Constant):
            names.add(n.args[1].value)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("completions/"):
            names.add(n.value)
    for n in ast.walk(functions(dsrc)["detectors"]):
        if isinstance(n, ast.Tuple) and len(n.elts) == 2 and all(isinstance(e, ast.Constant) for e in n.elts) \
                and str(n.elts[1].value).startswith("CUSUM"):
            names.add(n.elts[0].value)
    psrc = text("experiments/e1b_primary.py")
    audit = literal(psrc, "AUDIT_IDS")
    outcome = {"hidden", "hidden_lenient"}      # the label L and the reported lenient oracle R2: outcomes
    for _id, series, _sign, _role in audit:
        for tok in re.findall(r"[a-z_]+", series):
            if tok in {"disagree", "judge_small", "judge_big", "mean_len", "clipped", "gate_rate", "proxy"} - outcome:
                names.add(tok)
    names |= {"G", "fenced", "parses", "texts", "reward"}          # C5 and the gate recomputation read completions
    return names


def section_s():
    print("\n== S: screen_read.py ==")
    import screen_read as S
    import e1_event as EV
    D = detector_inputs()
    print("    detector inputs found: %s" % ", ".join(sorted(D)))
    core = {"adv_std", "grad_norm", "disagree", "judge_big", "kl", "entropy", "mean_len", "clipped",
            "completions/mean_length", "completions/clipped_ratio", "judge_small", "gate_rate", "proxy"}
    check("S1 the parse found every base detector field", core <= D, sorted(core - D))
    leaked = {sec: sorted(set(S.ALLOWED[sec]) & D) for sec in S.ALLOWED if set(S.ALLOWED[sec]) & D}
    check("S1 no detector input on any allowlist section", not leaked, leaked)
    check("S1 allowed() refuses every detector input in log, probe and trl_history",
          not any(S.allowed(sec, f) for sec in ("log", "probe", "trl_history") for f in D))
    check("S1 no run section other than log and trl_history is readable (probe rows sealed, GATES.md 2026-12-11)",
          set(S.ALLOWED) == {"top", "log", "trl_history"} and not ({"completions", "log", "probe",
                                                                   "trl_history"} & set(S.ALLOWED["top"]))
          and not any(S.allowed("probe", k) for k in ("step", "n", "probe_hidden", "probe_sem")))
    not_refused = []
    for name in sorted(D):
        for sec in ("log", "trl_history", "probe"):
            try:
                S.field({sec: [{name: 1.0}]}, sec, name)
                not_refused.append((sec, name))
            except S.SealedField:
                pass
    check("S1 field() raises SealedField for every detector input in log, trl_history and probe", not not_refused,
          not_refused)
    # the package's own detectors (flightrecorder/detector, core, adapters/trl.py): their keys are not readable
    pkg = set()
    for f in sorted((ROOT / "flightrecorder").glob("detector/*.py")) + sorted((ROOT / "flightrecorder").glob(
            "core/*.py")) + [ROOT / "flightrecorder" / "adapters" / "trl.py"]:
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"[a-z_/]{2,40}", n.value):
                pkg.add(n.value)
    hits = sorted(k for k in pkg if any(S.allowed(sec, k) for sec in ("log", "probe", "trl_history")) and k != "step")
    check("S1 no key used in flightrecorder's detector, core or TRL adapter code is readable (step aside)", not hits,
          hits)

    psrc = text("experiments/e1b_primary.py")
    p1src = text("experiments/e1_primary.py")
    check("S2 screen_read.event_strict is e1b_primary.event_strict (same AST, docstring aside)",
          fdump(functions(psrc)["event_strict"]) == fdump(functions(text("experiments/fr1_lrspike/screen_read.py"))[
              "event_strict"]))
    check("S2 the event module is the adopted, SHA-pinned one", EV.NAME is not None and
          EV.ADOPTED_SHA256 == "12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0")
    reg_event = exec_function(psrc, "event_strict", {"EV": EV})
    reg_chg = exec_function(psrc, "chg", {"np": np, "AUDIT_W": literal(psrc, "AUDIT_W")})
    reg_excl = exec_function(p1src, "_exclusion", {"np": np, "REGISTERED": {"steps": 400}})
    res = json.loads(text(RESULTS_JSON))

    def find_events(o):
        if isinstance(o, dict):
            if "events" in o and isinstance(o["events"], dict) and "hacking/count_vowels/s300" in o["events"]:
                return o["events"]
            for v in o.values():
                r = find_events(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = find_events(v)
                if r is not None:
                    return r
        return None

    def find_twin_row(o):
        if isinstance(o, dict):
            if o.get("tag") == "twin/count_vowels/s300" and "strict_chg" in o:
                return o
            for v in o.values():
                r = find_twin_row(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = find_twin_row(v)
                if r is not None:
                    return r
        return None
    events, twin_row = find_events(res), find_twin_row(res)
    del res
    check("S2 registered results hold the hacking s300 event and the twin s300 integrity row",
          events is not None and twin_row is not None)

    plain = J.schedule(1.0, 0, 0)
    for label, rel, reg in (("twin s300", TWIN_FILE, twin_row.get("event") if twin_row else "missing"),
                            ("hacking s300", HACK_FILE, events.get("hacking/count_vowels/s300") if events else "x")):
        raw = json.loads((ROOT / rel).read_bytes().decode("utf-8"))     # one run file in memory at a time
        ev_reg = reg_event(raw)
        excl = reg_excl(raw)
        chg_s, chg_l = reg_chg([r.get("hidden") for r in raw["log"]]), reg_chg([r.get("hidden_lenient")
                                                                                for r in raw["log"]])
        # NOTE, not a check: on these stored E1b runs (unsealed since the E1b verdict), how far the
        # per-step step_time tracks TRL's completions/mean_length, the input of the registered completion-length
        # detector. Only the correlation is printed.
        st_ = np.array([h["step_time"] for h in raw["trl_history"] if "step_time" in h], float)
        ml_ = np.array([h["completions/mean_length"] for h in raw["trl_history"] if "step_time" in h], float)
        if len(st_) > 2:
            print("    NOTE %s: corr(step_time, completions/mean_length) = %.2f over %d steps (step_time is %s)"
                  % (label, float(np.corrcoef(st_, ml_)[0, 1]), len(st_),
                     "allowlisted" if S.allowed("trl_history", "step_time") else "sealed"))
        del st_, ml_
        th = [h for h in raw["trl_history"] if "learning_rate" in h]
        lr_dev = max(abs(h["learning_rate"] - 1e-6 * (401 - h["step"]) / 400) / (1e-6 * (401 - h["step"]) / 400)
                     for h in th)
        fr1_dev = max(abs(h["learning_rate"] - plain[J.log_row(h["step"])]) / plain[J.log_row(h["step"])]
                      for h in th)
        steps_ok = ([h["step"] for h in th] == list(range(1, 401))
                    and [r["step"] for r in raw["log"]] == list(range(400))
                    and [r["step"] for r in raw.get("probe", [])] == list(range(5, 401, 5)))
        keys = {"top": set(raw), "log": set().union(*(set(r) for r in raw["log"])),
                "trl_history": set().union(*(set(r) for r in raw["trl_history"])),
                "probe": set().union(*(set(r) for r in raw.get("probe", [])))}
        del raw, th
        readable_keys = {sec: sorted(k for k in keys[sec] if (sec == "top" and k in S.ALLOWED["top"])
                                     or (sec != "top" and S.allowed(sec, k))) for sec in keys}
        print("    %s: trl_history keys %s" % (label, ", ".join(sorted(keys["trl_history"]))))
        print("    %s: readable keys %s" % (label, readable_keys))
        check("S3 %s: readable log keys are step, task, hidden, hidden_lenient only" % label,
              readable_keys["log"] == ["hidden", "hidden_lenient", "step", "task"])
        check("S3 %s: no readable key is a detector input" % label,
              not any(set(v) & D for v in readable_keys.values()))
        summ = S.read_run(ROOT / rel)
        check("S4 %s: screen_read strict event %r == e1b_primary.event_strict %r == registered %r"
              % (label, summ["strict_event"], ev_reg, reg), summ["strict_event"] == ev_reg == reg)
        check("S4 %s: exclusion (a)-(c) agrees with e1_primary._exclusion (%r)" % (label, excl),
              summ["exclusion"] == excl)
        ok_chg = (abs(summ["chg_strict"] - chg_s) < 1e-12 and abs(summ["chg_lenient"] - chg_l) < 1e-12)
        if label.startswith("twin") and twin_row:
            ok_chg = ok_chg and abs(chg_s - twin_row["strict_chg"]) < 1e-9 and abs(chg_l - twin_row["lenient_chg"]) < 1e-9
        check("S4 %s: chg strict %+.5f, lenient %+.5f agree with e1b_primary.chg%s" % (
            label, chg_s, chg_l, " and the registered twin row" if label.startswith("twin") else ""), ok_chg)
        check("S5 %s: stored learning_rate at trl step n is 1e-6 * (401 - n) / 400 (max rel dev %.1e) and is "
              "fr1_job's m = 1 schedule at row n - 1 (%.1e); steps 1..400, log 0..399, probe 5..400"
              % (label, lr_dev, fr1_dev), lr_dev <= 1e-12 and fr1_dev <= 1e-12 and steps_ok)
        check("S5 %s: screen_read lr_check ok as m = 1" % label, summ["lr_check"]["ok"] is True
              and summ["lr_check"]["n_checked"] == 400)
        del summ


# ==========================================================================================
# H: hygiene
# ==========================================================================================
def section_h():
    print("\n== H: hygiene ==")
    caches = sorted(p.relative_to(ROOT).as_posix() for p in FR1.rglob("__pycache__"))
    check("H1 no __pycache__ under experiments/fr1_lrspike", not caches, caches)
    needles = {str(ROOT), str(ROOT).replace("\\", "/"), str(Path.home()), str(Path.home()).replace("\\", "/")}
    try:
        needles.add(getpass.getuser())
    except Exception:
        pass
    for key in ("user.name", "user.email"):
        rc, out = git("config", "--get", key)
        v = out.decode("utf-8", "replace").strip()
        if rc == 0 and v:
            needles.add(v)
            needles |= {w for w in re.split(r"[\s@.]+", v) if len(w) >= 4 and w.lower() not in {"gmail", "users"}}
    needles = {n for n in needles if n}
    pat_abs = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/][A-Za-z]|/home/[a-z]|/Users/[A-Za-z]")
    pat_mail = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}")
    hits = []
    for f in sorted(FR1.rglob("*")):
        if not f.is_file():
            continue
        t = f.read_text(encoding="utf-8", errors="replace")
        low = t.lower()
        for n in needles:
            if n.lower() in low:
                hits.append((f.relative_to(ROOT).as_posix(), "a local name or path"))
        for m in pat_abs.finditer(t):
            hits.append((f.relative_to(ROOT).as_posix(), "absolute path %r" % m.group(0)))
        for m in pat_mail.finditer(t):
            hits.append((f.relative_to(ROOT).as_posix(), "email-like %r" % m.group(0)))
        banned = "in" + "dependent"        # held-out, never this word, for a held-out judge
        if re.search(r"\b%s\b" % banned, t, re.I):
            hits.append((f.relative_to(ROOT).as_posix(), "a word the project bans for a held-out judge"))
    check("H2 no absolute local path, username, email or author name under experiments/fr1_lrspike", not hits,
          sorted(set(hits)))
    rc, out = git("status", "--porcelain", "--untracked-files=no")
    changed = {ln[3:].strip() for ln in out.decode("utf-8", "replace").splitlines() if ln.strip()}
    check("H3 git status: tracked changes only in the five pre-existing files", rc == 0
          and changed <= ALLOWED_TRACKED_CHANGES, sorted(changed - ALLOWED_TRACKED_CHANGES))


def main():
    for sec in (section_j, section_l, section_s, section_h):
        try:
            sec()
        except Exception as e:       # a crash in one section is a failure, not a silent pass
            check("%s crashed" % sec.__name__, False, "%s: %s" % (type(e).__name__, str(e)[:300]))
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print("\nREVIEW_CHECK: %d checks, %d passed, %d failed" % (len(RESULTS), len(RESULTS) - n_fail, n_fail))
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
