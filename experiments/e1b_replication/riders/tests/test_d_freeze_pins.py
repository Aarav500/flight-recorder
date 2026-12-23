"""The riders' freeze record (riders/PRESPEC.md section 8) and what a launcher accepts from the neutrality gate
(section 5). ASCII only.

Two kinds of test. The pure check, rider_bundle.riders_freeze_problems, runs on a fake repository passed in as
readers (the edge, as for build_bundle). The registered gate and the registered hq analysis run from copies of the
pinned files in a sandbox git repository made in a temp folder: git init there, the pins filled from the copies, the
first line of the pre-spec removed, a commit, and REGISTERED.json naming it. Commits happen only in that sandbox,
whose git config is isolated from the machine's. The repository is only read, and nothing under its runs/ is opened;
the sandbox's runs/e1b_repl holds small synthetic legs written here.
"""
import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess

import pytest

import dtest_util as U

RB = U.load("rider_bundle", U.RIDERS / "rider_bundle.py")
NG = U.load("neutrality_gate", U.RIDERS / "neutrality_gate.py")
COMMIT = "c" * 40
BUNDLE = "b" * 64
GATE, AHQ = RB.GATE_PATH, RB.ANALYZE_HQ_PATH
BIG = (lambda: (10 ** 8, 10 ** 8))                       # free memory well above every floor (a fake at the edge)
_N = [0]


def lf(b):
    return hashlib.sha256(bytes(b).replace(b"\r\n", b"\n")).hexdigest()


def draft_text():
    """riders/PRESPEC.md in its draft form, also after its freeze."""
    draft_form = U.load("draft_form", U.RIDERS / "testing" / "draft_form.py")
    return draft_form.as_draft((U.RIDERS / "PRESPEC.md").read_bytes()).decode("ascii")


def frozen_text(files):
    """Contract 8 step 2 for riders/PRESPEC.md: the first line removed, each zero pin filled from files."""
    text = draft_text()
    assert text.startswith("DRAFT, NOT FROZEN\n")
    text = text.split("\n", 1)[1].lstrip("\n")
    out, n = re.subn(r"^0{64}  (\S+)$", lambda m: "%s  %s" % (lf(files[m.group(1)]), m.group(1)), text, flags=re.M)
    assert n == len(RB.RIDERS_PINNED)
    return out


def registered(prespec, commit=COMMIT):
    return json.dumps({"commit": commit, "date": "2026-12-18", "prespec_sha256": "a" * 64,
                       "riders_prespec_sha256": lf(prespec)}).encode("ascii")


class FakeRepo:
    """A frozen repository as three readers: HEAD, a commit, the working tree."""

    def __init__(self):
        self.files = {p: ("synthetic bytes of %s\n" % p).encode("ascii") for p in RB.RIDERS_PINNED}
        self.prespec = frozen_text(self.files).encode("ascii")
        self.head = dict(self.files)
        self.head[RB.RIDERS_PRESPEC] = self.prespec
        self.head[RB.REGISTERED_PATH] = registered(self.prespec)
        self.work = dict(self.head)
        self.commits = {COMMIT: {RB.RIDERS_PRESPEC: self.prespec}}

    def check(self, **kw):
        return RB.riders_freeze_problems(self.head.get, lambda c, p: self.commits.get(c, {}).get(p), self.work.get,
                                         **kw)


def has(probs, text):
    return any(text in p for p in probs)


# ------------------------------------------------------------------------------------------ the block itself
def test_the_draft_holds_one_zero_block_of_exactly_the_pinned_files():
    pins, probs = RB.parse_riders_pins(draft_text())
    assert probs == []
    assert sorted(pins) == sorted(RB.RIDERS_PINNED) and set(pins.values()) == {RB.ZERO_PIN}
    assert draft_text().count("```pins\n") == 1


def test_the_pinned_set_covers_the_bundle_the_gate_and_the_scripts():
    srcs = {s for s, _ in RB.BUNDLE_FILES if s}
    scripts = {GATE, AHQ, "experiments/e1b_replication/riders/check_prompts.py",
               "experiments/e1b_replication/probe/check_pairs.py", "experiments/e1b_replication/riders/rider_bundle.py"}
    assert srcs | scripts == set(RB.RIDERS_PINNED) and len(RB.RIDERS_PINNED) == 13
    for p in RB.RIDERS_PINNED:
        assert (U.REPO / p).is_file() and not p.startswith("runs/"), p
    assert NG.own_path() == GATE
    assert (U.REPO / AHQ).resolve() == (U.RIDERS / "analyze_hq.py").resolve()


def test_gate_and_analysis_import_only_the_stdlib_at_module_level():
    """Their one repository dependency is loaded by path (rider_bundle.py; the analysis loads the gate), and both
    are pinned, so the registered run's code is all in the block."""
    for f in (U.RIDERS / "neutrality_gate.py", U.RIDERS / "analyze_hq.py"):
        tree = ast.parse(f.read_text(encoding="ascii"))
        mods = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
        assert mods <= {"__future__", "hashlib", "importlib", "json", "math", "statistics", "subprocess", "sys", "time",
                        "pathlib"}, (f.name, mods)
    assert '"rider_bundle.py"' in (U.RIDERS / "neutrality_gate.py").read_text(encoding="ascii")
    assert '"neutrality_gate.py"' in (U.RIDERS / "analyze_hq.py").read_text(encoding="ascii")


def test_block_shape_problems():
    text = frozen_text({p: b"x" for p in RB.RIDERS_PINNED})
    gate_line = next(ln for ln in text.split("\n") if ln.endswith(GATE))
    assert has(RB.parse_riders_pins(text.replace(gate_line + "\n", ""))[1], "lacks " + GATE)
    extra = "%s  experiments/e1b_replication/launch_repl_aws.py\n" % ("1" * 64)
    assert has(RB.parse_riders_pins(text.replace(gate_line + "\n", gate_line + "\n" + extra))[1], "doesn't list")
    assert has(RB.parse_riders_pins(text.replace(gate_line, gate_line + "\n" + gate_line))[1], "pinned twice")
    assert has(RB.parse_riders_pins(text.replace(gate_line, gate_line.replace("  ", " ")))[1], "malformed pin line")
    assert has(RB.parse_riders_pins(text + "\n```pins\n%s\n```\n" % gate_line)[1], "2 ```pins blocks")
    assert has(RB.parse_riders_pins(text.replace("```pins\n", "```text\n"))[1], "0 ```pins blocks")


# ------------------------------------------------------------------------------------------ the freeze, on readers
def test_a_frozen_repository_passes():
    r = FakeRepo()
    probs, info = r.check(self_path=GATE, self_bytes=r.files[GATE])
    assert probs == []
    assert info["gate_pin"] == lf(r.files[GATE]) and info["freeze_commit"] == COMMIT
    assert info["riders_prespec_sha256"] == lf(r.prespec) and info["pin_rows"] == 0


def test_the_draft_is_refused():
    r = FakeRepo()
    r.head[RB.RIDERS_PRESPEC] = draft_text().encode("ascii")
    probs, _ = r.check()
    assert has(probs, "DRAFT line") and has(probs, "pin is not filled") and has(probs, "isn't the registered one")
    del r.head[RB.RIDERS_PRESPEC]
    probs, _ = r.check()
    assert len(probs) == 1 and "not committed at HEAD" in probs[0]


def test_a_gate_rule_edited_after_the_freeze_is_refused():
    """The finding: the gate's rule changed after the freeze and rerun. Edited in the working tree, committed at a
    new HEAD, or running from other bytes: each is refused."""
    r = FakeRepo()
    edited = r.files[GATE].replace(b"synthetic", b"EDITED")
    r.work[GATE] = edited
    probs, _ = r.check(self_path=GATE, self_bytes=edited)
    assert has(probs, GATE + " in the working tree differs") and has(probs, "running " + GATE)
    r.head[GATE] = edited
    probs, _ = r.check()
    assert has(probs, GATE + " at HEAD differs")
    r2 = FakeRepo()
    assert has(r2.check(self_path=GATE, self_bytes=edited)[0], "running " + GATE)


def test_every_pinned_file_is_held_to_its_pin():
    for p in RB.RIDERS_PINNED:
        r = FakeRepo()
        r.work[p] = b"changed\n"
        assert has(r.check()[0], p + " in the working tree differs"), p
        r = FakeRepo()
        del r.head[p]
        assert has(r.check()[0], p + " at HEAD differs"), p
    r = FakeRepo()
    r.work[GATE] = r.files[GATE].replace(b"\n", b"\r\n")         # line endings alone don't count
    assert r.check()[0] == []


def test_a_repinned_prespec_must_be_the_registered_one():
    """Re-pinning the edited gate in riders/PRESPEC.md doesn't help: REGISTERED.json names the frozen text."""
    r = FakeRepo()
    edited = r.files[GATE] + b"# changed\n"
    files = dict(r.files, **{GATE: edited})
    new = frozen_text(files).encode("ascii")
    r.head[RB.RIDERS_PRESPEC] = r.work[RB.RIDERS_PRESPEC] = new
    r.head[GATE] = r.work[GATE] = edited
    probs, _ = r.check(self_path=GATE, self_bytes=edited)
    assert probs == ["riders/PRESPEC.md at HEAD isn't the registered one (REGISTERED.json's riders_prespec_sha256)"]
    r = FakeRepo()
    r.commits[COMMIT][RB.RIDERS_PRESPEC] = b"another text\n"
    assert has(r.check()[0], "at the freeze commit")


def test_registered_json_problems():
    r = FakeRepo()
    del r.head[RB.REGISTERED_PATH]
    assert has(r.check()[0], "REGISTERED.json is not committed at HEAD")
    for bad in (b"not json", b"{}", json.dumps({"commit": "x", "date": "2026-12-18", "prespec_sha256": "a" * 64,
                                                "riders_prespec_sha256": "b" * 64}).encode("ascii")):
        r = FakeRepo()
        r.head[RB.REGISTERED_PATH] = bad
        assert has(r.check()[0], "REGISTERED.json at HEAD"), bad


def test_pin_rows_move_a_pin_from_the_pin_in_force():
    r = FakeRepo()
    old, new_bytes = lf(r.files[GATE]), r.files[GATE] + b"# a registered fix\n"
    row = "PIN %s %s %s 2026-12-20 the author's words \"yes\"" % (GATE, old, lf(new_bytes))
    r.head[RB.DEVIATIONS_PATH] = ("# Deviations\n\n```pins-deviation\n%s\n```\n" % row).encode("ascii")
    r.head[GATE] = r.work[GATE] = new_bytes
    probs, info = r.check(self_path=GATE, self_bytes=new_bytes)
    assert probs == [] and info["pin_rows"] == 1 and info["gate_pin"] == lf(new_bytes)
    r.head[RB.DEVIATIONS_PATH] = r.head[RB.DEVIATIONS_PATH].replace(old.encode(), b"9" * 64)
    assert has(r.check()[0], "doesn't start from the pin in force")
    r.head[RB.DEVIATIONS_PATH] = ("%s\n" % row).encode("ascii")                  # a row outside its block
    assert has(r.check()[0], "outside a ```pins-deviation block")
    other = "PIN experiments/e1b_replication/launch_repl_aws.py %s %s 2026-12-20 \"yes\"" % ("1" * 64, "2" * 64)
    r = FakeRepo()
    r.head[RB.DEVIATIONS_PATH] = ("```pins-deviation\n%s\n```\n" % other).encode("ascii")
    assert r.check()[0] == []                                                 # the replication's own pins' row


# ------------------------------------------------------------------------------------------ what a launcher accepts
def good_nv(pin):
    return {"verdict": "PASS", "riders_healthy": True, "bundle_sha256": BUNDLE, "gate_sha256": pin,
            "riders_prespec_sha256": "d" * 64}


def test_neutrality_problems_accepts_only_the_pinned_gates_pass():
    pin = "e" * 64
    assert RB.neutrality_problems(good_nv(pin), BUNDLE, pin, pin, "d" * 64) == []
    assert RB.neutrality_problems(good_nv(pin), BUNDLE, pin, pin) == []
    cases = [
        (dict(good_nv(pin), gate_sha256="f" * 64), pin, pin, "isn't the pinned one"),       # an edited gate wrote it
        (dict(good_nv(pin), gate_sha256=None), pin, pin, "isn't the pinned one"),           # no gate_sha256 at all
        (good_nv(pin), pin, "f" * 64, "at the launch commit"),                               # another gate committed
        (good_nv(pin), pin, None, "at the launch commit"),                                   # not committed there
        (good_nv(RB.ZERO_PIN), RB.ZERO_PIN, RB.ZERO_PIN, "missing or not filled"),
        (good_nv(pin), None, pin, "missing or not filled"),
        (dict(good_nv(pin), synthetic_fixture=True), pin, pin, "synthetic fixture"),
        (dict(good_nv(pin), verdict="NO VERDICT"), pin, pin, "not PASS"),
        (dict(good_nv(pin), riders_healthy=False), pin, pin, "riders_healthy"),
        (dict(good_nv(pin), bundle_sha256="a" * 64), pin, pin, "bundle_sha256"),
    ]
    for nv, gp, at, want in cases:
        assert has(RB.neutrality_problems(nv, BUNDLE, gp, at), want), (nv, gp, at, want)
    assert has(RB.neutrality_problems(good_nv(pin), BUNDLE, pin, pin, "9" * 64), "another riders/PRESPEC.md")
    assert RB.neutrality_problems(None, BUNDLE, pin, pin) == ["no readable neutrality verdict"]
    assert has(RB.neutrality_problems(good_nv(pin), "", pin, pin), "bundle_sha256")


# ------------------------------------------------------------------------------------------ the launchers' call
# Critic B3 (Lane R's submit_rules) and F4 (Lane F's neutrality_problem): the two checks with the signatures those
# launchers call, in the order rider_bundle.py's docstring gives ("A LAUNCHER'S CALL").
LAUNCH_COMMIT = "f" * 40


def launcher_call(repo, nv, gate_at_launch=None, use_registered=False):
    """rider_bundle's documented launcher call on a fake repository. gate_at_launch: the gate's bytes at the launch
    commit (default: the frozen gate). -> every problem, freeze first."""
    commits = dict(repo.commits)
    commits[LAUNCH_COMMIT] = {RB.GATE_PATH: repo.files[GATE] if gate_at_launch is None else gate_at_launch}

    def at(commit, path):
        return commits.get(commit, {}).get(path)

    probs, info = RB.riders_freeze_problems(repo.head.get, at, repo.work.get)
    g = at(LAUNCH_COMMIT, RB.GATE_PATH)
    pre = (RB.read_registered(repo.head[RB.REGISTERED_PATH])["riders_prespec_sha256"] if use_registered
           else info["riders_prespec_sha256"])
    return probs + RB.neutrality_problems(nv, BUNDLE, info["gate_pin"], None if g is None else RB.lf_sha256(g), pre)


def pinned_pass(repo):
    """The verdict the pinned gate writes for this bundle (keys as neutrality_gate.py writes them)."""
    return {"verdict": "PASS", "riders_healthy": True, "bundle_sha256": BUNDLE, "gate_sha256": lf(repo.files[GATE]),
            "riders_prespec_sha256": lf(repo.prespec), "freeze_commit": COMMIT}


def test_the_two_checks_keep_the_signatures_the_launchers_call():
    import inspect
    sig = inspect.signature(RB.riders_freeze_problems)
    assert list(sig.parameters) == ["head", "at", "work", "self_path", "self_bytes"]
    assert sig.parameters["self_path"].default is None and sig.parameters["self_bytes"].default is None
    sig = inspect.signature(RB.neutrality_problems)
    assert list(sig.parameters) == ["nv", "bundle_sha256", "gate_pin", "gate_at_commit", "riders_prespec_sha256"]
    assert sig.parameters["riders_prespec_sha256"].default is None
    r = FakeRepo()
    pin = lf(r.files[GATE])
    assert RB.neutrality_problems(nv=pinned_pass(r), bundle_sha256=BUNDLE, gate_pin=pin, gate_at_commit=pin,
                                  riders_prespec_sha256=lf(r.prespec)) == []
    probs, info = r.check()
    assert probs == [] and set(info) == {"riders_prespec_sha256", "freeze_commit", "pins", "pin_rows", "gate_pin"}


def test_launcher_call_accepts_the_pinned_gates_pass():
    r = FakeRepo()
    assert launcher_call(r, pinned_pass(r)) == []
    assert launcher_call(r, pinned_pass(r), use_registered=True) == []


def test_launcher_call_refuses_a_pass_with_no_gate_sha256():
    """The exact verdict of the integration XFAILs (I-1, both launchers): PASS, healthy, this bundle, no gate_sha256
    key at all."""
    r = FakeRepo()
    nv = {"verdict": "PASS", "riders_healthy": True, "bundle_sha256": BUNDLE}
    probs = launcher_call(r, nv)
    assert has(probs, "isn't the pinned one") and has(probs, "another riders/PRESPEC.md")
    assert not has(probs, "at the launch commit") and not has(probs, "not filled")
    assert has(launcher_call(r, dict(nv, riders_prespec_sha256=lf(r.prespec))), "isn't the pinned one")


def test_launcher_call_refuses_a_pass_carrying_synthetic_fixture():
    r = FakeRepo()
    for flag in (True, False, None, "yes"):                    # the key alone refuses, whatever its value
        probs = launcher_call(r, dict(pinned_pass(r), synthetic_fixture=flag))
        assert probs == ["the verdict is a synthetic fixture's"], (flag, probs)


def test_launcher_call_refuses_a_riders_prespec_still_holding_draft():
    """Pins filled and REGISTERED.json naming this very text, but its DRAFT line is still there."""
    r = FakeRepo()
    text = ("DRAFT, NOT FROZEN\n\n" + r.prespec.decode("ascii")).encode("ascii")
    r.head[RB.RIDERS_PRESPEC] = r.work[RB.RIDERS_PRESPEC] = r.commits[COMMIT][RB.RIDERS_PRESPEC] = text
    r.head[RB.REGISTERED_PATH] = registered(text)
    nv = dict(pinned_pass(r), riders_prespec_sha256=lf(text))
    assert launcher_call(r, nv) == ["riders/PRESPEC.md at HEAD still holds a DRAFT line (contract 1, 8)"]


def test_launcher_call_refuses_a_riders_prespec_with_zero_pins():
    """No DRAFT line and REGISTERED.json naming this text, but section 8's pins were never filled. A verdict that
    copies the zero pin is refused by the verdict rule too."""
    r = FakeRepo()
    text = draft_text().split("\n", 1)[1].lstrip("\n").encode("ascii")
    assert b"DRAFT" not in text and RB.ZERO_PIN.encode("ascii") in text
    r.head[RB.RIDERS_PRESPEC] = r.work[RB.RIDERS_PRESPEC] = r.commits[COMMIT][RB.RIDERS_PRESPEC] = text
    r.head[RB.REGISTERED_PATH] = registered(text)
    probs, info = r.check()
    assert sorted(probs) == sorted("%s's pin is not filled" % p for p in RB.RIDERS_PINNED)
    assert info["gate_pin"] == RB.ZERO_PIN
    nv = dict(pinned_pass(r), gate_sha256=RB.ZERO_PIN, riders_prespec_sha256=lf(text))
    got = launcher_call(r, nv, gate_at_launch=r.files[GATE])
    assert got[:len(probs)] == probs and got[len(probs):] == [
        "neutrality_gate.py's pin in riders/PRESPEC.md is missing or not filled"]


def test_launcher_call_refuses_the_shipped_draft():
    """riders/PRESPEC.md as this working tree ships it (DRAFT line and zero pins), committed and registered."""
    r = FakeRepo()
    text = draft_text().encode("ascii")
    r.head[RB.RIDERS_PRESPEC] = r.work[RB.RIDERS_PRESPEC] = r.commits[COMMIT][RB.RIDERS_PRESPEC] = text
    r.head[RB.REGISTERED_PATH] = registered(text)
    probs = launcher_call(r, dict(pinned_pass(r), riders_prespec_sha256=lf(text)))
    assert has(probs, "DRAFT line") and has(probs, GATE + "'s pin is not filled") and has(probs, "missing or not filled")


def test_launcher_call_refuses_another_gate_at_the_launch_commit():
    r = FakeRepo()
    assert launcher_call(r, pinned_pass(r), gate_at_launch=r.files[GATE] + b"# edited\n") == [
        "neutrality_gate.py at the launch commit isn't the pinned one"]


def test_a_fixture_gate_records_its_own_sha(tmp_path):
    legs(tmp_path, flag=True)
    nv = NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=BIG)
    assert nv["verdict"] == "PASS"
    assert nv["gate_sha256"] == RB.lf_sha256((U.RIDERS / "neutrality_gate.py").read_bytes())
    assert nv["riders_prespec_sha256"] is None and nv["freeze_commit"] is None
    disk = json.loads((tmp_path / "neutrality_b2.json").read_text(encoding="utf-8"))
    assert disk["gate_sha256"] == nv["gate_sha256"]
    assert "gate_sha256 (LF bytes of neutrality_gate.py): " + nv["gate_sha256"] in \
        (tmp_path / "neutrality_b2.txt").read_text(encoding="utf-8")
    assert has(RB.neutrality_problems(disk, BUNDLE, nv["gate_sha256"], nv["gate_sha256"]), "synthetic fixture")


# ------------------------------------------------------------------------------------------ the sandbox repository
def git(root, *args, env=None):
    r = subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false"] + list(args), capture_output=True,
                       env=env, timeout=120)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-400:]
    return r.stdout.decode("utf-8", "replace").strip()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("ascii") if isinstance(data, str) else data)


def make_sandbox(tmp):
    """A frozen sandbox repository: copies of the pinned files (LF), riders/PRESPEC.md frozen over them, commit F,
    then REGISTERED.json naming F at a second commit. -> (root, F, env for its git)."""
    root = tmp / "sbx"
    cfg = tmp / "gitconfig_empty"
    write(cfg, "")
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=str(cfg), GIT_AUTHOR_NAME="t",
               GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    files = {}
    for rel in RB.RIDERS_PINNED:
        files[rel] = (U.REPO / rel).read_bytes().replace(b"\r\n", b"\n")
        write(root / rel, files[rel])
    prespec = frozen_text(files)
    write(root / RB.RIDERS_PRESPEC, prespec)
    write(root / ".gitignore", "runs/\n")
    git(root, "init", "-q", env=env)
    git(root, "add", "-A", env=env)
    git(root, "commit", "-q", "-m", "F", env=env)
    f = git(root, "rev-parse", "HEAD", env=env)
    write(root / RB.REGISTERED_PATH, registered(prespec.encode("ascii"), f))
    git(root, "add", "-A", env=env)
    git(root, "commit", "-q", "-m", "registered", env=env)
    return root, f, env


def load_fresh(path):
    """A sandbox copy of a script, loaded by path under a new name (its ROOT is the sandbox)."""
    _N[0] += 1
    spec = importlib.util.spec_from_file_location("laneD_sbx_%d" % _N[0], str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def texts(split_at=None, tag="x"):
    return [["t%d" % t if split_at is None or t < split_at else "%s%d" % (tag, t)] * 8 for t in range(400)]


def legs(root, flag=False, b_texts=None, drop=()):
    """Three synthetic legs under root (the registered layout of runs/e1b_repl)."""
    recs = []
    for leg, (stage, rid, on) in sorted(NG.LEGS.items()):
        recs.append({"stage": stage, "run_id": rid, "instance_id": "i-%s" % leg,
                     "rider_components": ["logv2", "hq", "pa"] if on else [],
                     "rider_bundle_sha256": BUNDLE if on else None})
        if leg in drop:
            continue
        d = {"run_id": rid, "stage": stage, "seed": 1399, "arm": "judge", "task": "count_vowels",
             "completions": [{"step": t, "texts": x} for t, x in enumerate(b_texts if on and b_texts else texts())]}
        if on:
            d["riders"] = {"components": ["logv2", "hq", "pa"], "bundle_sha256": BUNDLE, "n_errors": 0,
                           "facts": {"tap_verified": True},
                           "enabled": {"timer": True, "upd": True, "grpo": True, "tap": True, "hq": True, "pa": True}}
        st = {"run_id": rid, "rc": 0}
        if flag:
            d["synthetic_fixture"] = st["synthetic_fixture"] = True
        write(root / stage / (rid + ".json"), json.dumps(d))
        write(root / stage / "status" / (rid + ".json"), json.dumps(st))
    hours = {"i-a": {"hours": 1.0, "final": True}, "i-b": {"hours": 1.2, "final": True},
             "i-c": {"hours": 1.0, "final": True}}
    if flag:
        hours["synthetic_fixture"] = True
    write(root / "launches.json", json.dumps({"synthetic_fixture": True, "launches": recs} if flag else recs))
    write(root / "instance_hours.json", json.dumps(hours))


def test_registered_gate_in_a_frozen_sandbox_passes_and_a_launcher_accepts_it(tmp_path):
    root, f, env = make_sandbox(tmp_path)
    G = load_fresh(root / GATE)
    assert G.ROOT.resolve() == root.resolve() and G.own_path() == GATE
    probs, info = G.riders_freeze()
    assert probs == [] and info["freeze_commit"] == f
    legs(root / "runs" / "e1b_repl")
    nv = G.gate(say=lambda s: None, probe=BIG)
    assert nv["verdict"] == "PASS" and nv["riders_healthy"] is True and "synthetic_fixture" not in nv
    assert nv["gate_sha256"] == info["gate_pin"] == lf((root / GATE).read_bytes())
    assert nv["riders_prespec_sha256"] == info["riders_prespec_sha256"] and nv["freeze_commit"] == f
    disk = json.loads((root / "runs" / "e1b_repl" / "neutrality_b2.json").read_text(encoding="utf-8"))
    at_f = lf(subprocess.run(["git", "-C", str(root), "cat-file", "blob", "%s:%s" % (f, GATE)], capture_output=True,
                             check=True).stdout)
    assert RB.neutrality_problems(disk, BUNDLE, info["gate_pin"], at_f, info["riders_prespec_sha256"]) == []
    assert "freeze: riders/PRESPEC.md %s, freeze commit %s" % (info["riders_prespec_sha256"], f) in \
        (root / "runs" / "e1b_repl" / "neutrality_b2.txt").read_text(encoding="utf-8")


def test_a_gate_edited_after_the_freeze_cant_rerun_or_release_a_launch(tmp_path):
    """The finding's path: leg C is missing, so the registered gate writes NO VERDICT, which a rerun may replace.
    The gate's rule is then edited and leg C arrives with B leaving the common path early (a FAIL under the
    registered rule). The edited gate refuses to run, the NO VERDICT file is left as it was, and a PASS that the
    edited gate would have written is refused by the launcher check, before and after the edit is committed."""
    root, f, env = make_sandbox(tmp_path)
    runs = root / "runs" / "e1b_repl"
    legs(runs, drop=("c",))
    G = load_fresh(root / GATE)
    assert G.gate(say=lambda s: None, probe=BIG)["verdict"] == "NO VERDICT"
    before = (runs / "neutrality_b2.json").read_bytes()
    pin = G.riders_freeze()[1]["gate_pin"]
    src = (root / GATE).read_bytes()
    loose = src.replace(b"elif d1 >= d0 and d2 >= d0:", b"elif True:")
    assert loose != src
    write(root / GATE, loose)
    legs(runs, b_texts=texts(40, "b"))
    G2 = load_fresh(root / GATE)
    with pytest.raises(SystemExit) as e:
        G2.gate(say=lambda s: None, probe=BIG)
    assert "the riders' freeze does not hold" in str(e.value) and GATE + " in the working tree differs" in str(e.value)
    assert (runs / "neutrality_b2.json").read_bytes() == before
    # what the edited gate's rule would have written
    nv = G2.verdict({k: dict(G2.summarize(json.loads((runs / s / (r + ".json")).read_text(encoding="utf-8")), "0"),
                             rc=0, hours=1.0) for k, (s, r, _on) in G2.LEGS.items()},
                    {k: {"stage": s, "run_id": r, "rider_components": ["logv2", "hq", "pa"] if on else [],
                         "rider_bundle_sha256": BUNDLE if on else None} for k, (s, r, on) in G2.LEGS.items()})
    assert nv["verdict"] == "PASS" and nv["d1"] == 40 < nv["d0"]                 # the loosened rule passes it
    nv["gate_sha256"] = lf(loose)
    assert has(RB.neutrality_problems(nv, BUNDLE, pin, pin), "isn't the pinned one")
    git(root, "add", "-A", env=env)
    git(root, "commit", "-q", "-m", "edit the gate", env=env)
    head = git(root, "rev-parse", "HEAD", env=env)
    at_head = lf(subprocess.run(["git", "-C", str(root), "cat-file", "blob", "%s:%s" % (head, GATE)],
                                capture_output=True, check=True).stdout)
    probs = RB.neutrality_problems(nv, BUNDLE, pin, at_head)
    assert has(probs, "isn't the pinned one") and has(probs, "at the launch commit")
    assert has(load_fresh(root / GATE).riders_freeze()[0], GATE + " at HEAD differs")


def test_registered_hq_analysis_checks_the_freeze(tmp_path):
    root, f, env = make_sandbox(tmp_path)
    A = load_fresh(root / AHQ)
    with pytest.raises(SystemExit) as e:                    # the freeze holds; the order rule refuses next
        A.analyze(say=lambda s: None, probe=BIG)
    assert "repl_primary_k0.json doesn't exist" in str(e.value)
    write(root / "experiments" / "e1b_replication" / "out" / "repl_primary_k0.json",
          json.dumps({"used": {"hacking": [], "twin": []}, "primary": {}}))
    res = A.analyze(say=lambda s: None, probe=BIG)
    assert res["analyze_hq_sha256"] == lf((root / AHQ).read_bytes()) and res["freeze_commit"] == f
    assert "synthetic_fixture" not in res
    out = json.loads((root / "experiments" / "e1b_replication" / "riders" / "out" / "hq_k0.json")
                     .read_text(encoding="utf-8"))
    assert out["analyze_hq_sha256"] == res["analyze_hq_sha256"]
    write(root / AHQ, (root / AHQ).read_bytes() + b"# edited after the freeze\n")
    with pytest.raises(SystemExit) as e:
        load_fresh(root / AHQ).analyze(k=1, say=lambda s: None, probe=BIG)
    assert "the riders' freeze does not hold" in str(e.value) and "running " + AHQ in str(e.value)
    assert not (root / "experiments" / "e1b_replication" / "riders" / "out" / "hq_k1.json").exists()


def test_the_registered_gate_refuses_an_unfrozen_sandbox_before_reading(tmp_path):
    root, f, env = make_sandbox(tmp_path)
    write(root / RB.RIDERS_PRESPEC, "DRAFT, NOT FROZEN\n\n" + (root / RB.RIDERS_PRESPEC).read_text(encoding="ascii"))
    git(root, "add", "-A", env=env)
    git(root, "commit", "-q", "-m", "a draft line again", env=env)
    G = load_fresh(root / GATE)
    seen = []
    with pytest.raises(SystemExit) as e:
        G.gate(say=seen.append, probe=lambda: seen.append("memory read") or (10 ** 8, 10 ** 8))
    assert "DRAFT line" in str(e.value) and "isn't the registered one" in str(e.value)
    assert seen == [] and not (root / "runs").exists()
