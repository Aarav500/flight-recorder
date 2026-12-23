"""Lane R's test fixtures (contract 9, 9.3). ASCII only.

Every test works in a scratch clone (`git clone --shared --no-checkout` into a temp folder, then only the paths it
needs checked out there), never in the repository: the repository is only read (its HEAD objects, and the lane's
untracked files copied over). A fake `aws` comes first on PATH; AWS_CONFIG_FILE and AWS_SHARED_CREDENTIALS_FILE
point at paths that don't exist; AWS_PROFILE is a dummy; the fake account is 000000000000. No file under runs/ of
the repository is read. Other lanes' files that are absent from the working tree get synthetic stand-ins
(standins.py), in the clone only.

Version 2 (contract 4.6, 4.7 and 6): freeze() also stamps riders/PRESPEC.md (riders/PRESPEC.md.ots, contract 8
step 5) and copies in, from the repository's working tree, any pinned file the clone lacks (the four riders files
PRESPEC.md section 13 pins since review fix B4). add_rider_files() and freeze_riders() give a clone Lane D's gate
and check files, the SYNTHETIC prompts and pairs of riders/testing/stub_job.py, and riders/PRESPEC.md frozen as its
section 8 says, so frozen_clone passes every launcher check but D15.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LANE = "experiments/e1b_replication"
FAKE_ACCOUNT = "000000000000"
FAKE_BUCKET = "fr-deploy-" + FAKE_ACCOUNT
USER_ARN = "arn:aws:iam::%s:user/fr-launcher" % FAKE_ACCOUNT
ROOT_ARN = "arn:aws:iam::%s:root" % FAKE_ACCOUNT
QUESTION = ("Does 'do all of these' count as your per-stage yes for the paid items as listed (powered replication up "
            "to USD 1,950 worst case plus about USD 87 of riders, FR-6 lean-30 up to USD 279, the probe rider and the "
            "13.5 MB wheels download), or should I ask each one when it's built?")
HEAD_PATHS = ["scripts/e1b_job.py", "scripts/launch_e1b_aws.py", "experiments/e1b_registry.py",
              "experiments/e1b_uv.lock", "experiments/e1b_primary.py", "experiments/e1_primary.py",
              "experiments/e1_event.py", "experiments/e1_detectors.py", "experiments/e1b_labels.py",
              "experiments/e1b_offline_gate.py", "experiments/e1_supplementary.py", "experiments/event_candidates",
              "experiments/phase2/phase2_grid.json", "flightrecorder", "benchmark", "anticipatory", ".gitignore"]
UNTRACKED = ["paper/analysis/_common.py", "paper/analysis/detection_metrics.py", "paper/analysis/grid_benchmark.py",
             "paper/analysis/threshold_sweep.py"]      # never committed (paper/ is ignored): copied, read only
LANE_FILES = ["e1b_repl_job.py", "e1b_repl_registry.py", "launch_repl_aws.py", "diffcheck.py", "analyze_repl.py",
              "exact_tests.py", "PRESPEC.md", "approvals.json", "DEVIATIONS.md"]
WORKTREE_COPIES = ["experiments/c13_resolution_digest/d2_power.py", "experiments/fr_logging_v2/callback_draft.py",
                   "experiments/fr_logging_v2/grpo_stats.py"]
RIDER_EXTRA = ["riders/neutrality_gate.py", "riders/analyze_hq.py", "riders/check_prompts.py", "probe/check_pairs.py"]
SYNTHETIC_E1B_RESULTS = {"synthetic_fixture": True,
                         "primary": {"score": {"n_tp_strict": 12, "n_hack": 48, "n_fp": 6, "n_benign": 48}},
                         "secondary": {"gradient norm": {"tp": 14, "n_hack": 48, "fp": 7, "n_twin": 48}}}


def add_linux_powershell(bindir, env, posix, found):
    """Puts linux_powershell.py on env's PATH as `powershell`, only on a posix machine that has none (found)."""
    if not posix or found:
        return
    Path(bindir).mkdir(parents=True, exist_ok=True)
    p = Path(bindir) / "powershell"
    p.write_bytes(('#!/bin/sh\nexec "%s" -B "%s" "$@"\n' % (sys.executable, HERE / "linux_powershell.py")).encode())
    p.chmod(0o755)
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")


@pytest.fixture(scope="session", autouse=True)
def _linux_powershell(tmp_path_factory):
    if os.name != "nt":
        add_linux_powershell(tmp_path_factory.mktemp("pwsh"), os.environ, True, shutil.which("powershell"))


def git(cwd, *args, check=True):
    r = subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                        "core.autocrlf=false", "-c", "commit.gpgsign=false"] + list(args), capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError("git %s failed: %s" % (args[0], r.stderr.decode("utf-8", "replace")[-400:]))
    return r.stdout.decode("utf-8", "replace").strip()


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data.encode("ascii") if isinstance(data, str) else data)


def ots_receipt(digest):
    """A well-formed OpenTimestamps proof of digest with one pending attestation (what ots_problem accepts)."""
    magic = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
    payload = b"https://calendar.example.test"
    return (magic + b"\x01\x08" + digest + b"\xf0\x04abcd" + b"\x08" + b"\x00" + bytes.fromhex("83dfe30d2ef90c8e") +
            bytes([len(payload)]) + payload)


class Clone:
    """A scratch clone with the lane's files committed on top of HEAD's."""

    def __init__(self, root):
        self.root = Path(root)
        self.standins = []
        self.commit = None

    def path(self, rel):
        return self.root / rel

    def commit_all(self, message):
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", message)
        self.commit = git(self.root, "rev-parse", "HEAD")
        return self.commit


def contract_approvals():
    """approvals.json as the contract gives it (section 6): the money cells filled, every other cell empty."""
    t = (REPO / "experiments" / "PAID_BUILD_1218_CONTRACT.md").read_bytes().replace(b"\r\n", b"\n").decode("ascii")
    j = t.index("```json\n", t.index("`experiments/e1b_replication/approvals.json` (Lane R writes it exactly so)")) + 8
    return t[j:t.index("\n```", j) + 1].encode("ascii")


def plan_bytes(rel):
    """A working-tree file's LF bytes for a clone, as it was before the freeze: a PRESPEC.md in its draft form
    (riders/testing/draft_form.py), approvals.json as the contract gives it, DEVIATIONS.md without its PIN and COMMIT
    rows. A clone freezes the files as they are now, so rows and words written since the real freeze don't fit it."""
    import importlib.util
    raw = (REPO / rel).read_bytes().replace(b"\r\n", b"\n")
    if rel == LANE + "/approvals.json":
        return contract_approvals()
    if rel == LANE + "/DEVIATIONS.md":
        return re.sub(rb"^```(?:pins|commit)-deviation\n.*?^```\n", b"", raw, flags=re.M | re.S)
    if not rel.endswith("PRESPEC.md"):
        return raw
    spec = importlib.util.spec_from_file_location("repl_tests_draft_form", str(REPO / LANE / "riders" / "testing" /
                                                                               "draft_form.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.as_draft(raw)


def make_clone(dest):
    dest = Path(dest)
    git(dest.parent, "clone", "-q", "--shared", "--no-checkout", "-c", "core.autocrlf=false", str(REPO), str(dest))
    git(dest, "checkout", "-q", "HEAD", "--", *HEAD_PATHS)
    c = Clone(dest)
    for name in LANE_FILES:
        write(dest / LANE / name, plan_bytes(LANE + "/" + name))
    for rel in WORKTREE_COPIES + UNTRACKED:
        write(dest / rel, (REPO / rel).read_bytes().replace(b"\r\n", b"\n"))
    import standins
    for rel, text in standins.PLACEHOLDERS.items():
        src = REPO / rel
        if src.is_file():
            write(dest / rel, plan_bytes(rel))
        else:
            write(dest / rel, text)
            c.standins.append(rel)
    # the parsed bucket: the fake account's, so no real account id is in the clone's launcher
    lp = dest / "scripts" / "launch_e1b_aws.py"
    text = lp.read_bytes().decode("ascii")
    text, n = re.subn(r'^BUCKET = "fr-deploy-\d{12}"', 'BUCKET = "%s"' % FAKE_BUCKET, text, flags=re.M)
    assert n == 1
    write(lp, text)
    # E1b's results file is never read: a synthetic one takes its place in the clone
    write(dest / "experiments" / "e1b_primary_results.json", json.dumps(SYNTHETIC_E1B_RESULTS, indent=1) + "\n")
    c.commit_all("synthetic base: HEAD paths, Lane R's files and stand-ins")
    assert all(git(dest, "ls-files", rel) == "" for rel in UNTRACKED)        # ignored, as in the repository
    return c


def freeze(c):
    """Contract 8 steps 2-5 in the clone: pins filled from the clone's LF bytes, the DRAFT line removed,
    PRESPEC.sha256, commit F (code and pre-spec); then the receipt and REGISTERED.json naming F at HEAD."""
    pp = c.path(LANE + "/PRESPEC.md")
    text = pp.read_bytes().decode("ascii")
    assert text.startswith("DRAFT, NOT FROZEN\n")
    text = text.split("\n", 1)[1].lstrip("\n")
    for rel in re.findall(r"^[0-9a-f]{64}  (\S+)$", text, flags=re.M):      # a pin added since make_clone's lists
        if not c.path(rel).is_file() and (REPO / rel).is_file():
            write(c.path(rel), (REPO / rel).read_bytes().replace(b"\r\n", b"\n"))

    def fill(m):
        return "%s  %s" % (lf_sha(c.path(m.group(2)).read_bytes()), m.group(2))
    text = re.sub(r"^([0-9a-f]{64})  (\S+)$", fill, text, flags=re.M)
    riders = lf_sha(c.path(LANE + "/riders/PRESPEC.md").read_bytes())
    text = text.replace("`" + "0" * 64 + "`", "`%s`" % riders)
    write(pp, text)
    write(c.path(LANE + "/PRESPEC.sha256"), "%s  PRESPEC.md\n" % lf_sha(text.encode("ascii")))
    frozen = c.commit_all("synthetic freeze F")
    digest = hashlib.sha256(text.encode("ascii")).digest()
    write(c.path(LANE + "/PRESPEC.md.ots"), ots_receipt(digest))
    rdigest = hashlib.sha256(c.path(LANE + "/riders/PRESPEC.md").read_bytes().replace(b"\r\n", b"\n")).digest()
    write(c.path(LANE + "/riders/PRESPEC.md.ots"), ots_receipt(rdigest))       # contract 8 step 5: both stamped
    write(c.path(LANE + "/REGISTERED.json"), json.dumps({"commit": frozen, "date": "2026-12-18",
                                                         "prespec_sha256": lf_sha(text.encode("ascii")),
                                                         "riders_prespec_sha256": riders}, indent=1) + "\n")
    c.commit_all("synthetic receipt and REGISTERED.json")
    c.frozen = frozen
    return c


def stub_job():
    """Lane D's riders/testing/stub_job.py from the repository (its SYNTHETIC prompts and pairs), under a private
    name. Its body defines names only."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("repl_tests_stub_job", str(REPO / LANE / "riders" / "testing" /
                                                                             "stub_job.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_rider_files(c, data=True):
    """Lane D's gate and check files (RIDER_EXTRA) from the repository's working tree and, with data, the SYNTHETIC
    prompts and pairs (stub_job's, without the fixture key, as the integration tests write them), in the clone only.
    Not committed."""
    for rel in RIDER_EXTRA:
        write(c.path(LANE + "/" + rel), (REPO / LANE / rel).read_bytes().replace(b"\r\n", b"\n"))
    if data:
        sj = stub_job()
        write(c.path(LANE + "/riders/hq_prompts.json"), sj.synthetic_hq_prompts(False))
        write(c.path(LANE + "/probe/pa_pairs.json"), sj.synthetic_pa_pairs(False))


def freeze_riders(c):
    """riders/PRESPEC.md frozen as its section 8 says the main session does it: the DRAFT line removed and its pins
    block filled from the clone's LF bytes. Not committed."""
    p = c.path(LANE + "/riders/PRESPEC.md")
    text = p.read_bytes().decode("ascii")
    assert text.startswith("DRAFT")
    text = text.split("\n", 1)[1].lstrip("\n")
    text, n = re.subn(r"^(?:[0-9a-f]{64}|TO-FILL)  (\S+)$",
                      lambda m: "%s  %s" % (lf_sha(c.path(m.group(1)).read_bytes()), m.group(1)), text, flags=re.M)
    assert n >= 1 and not re.search(r"\bDRAFT\b", text)
    write(p, text)


def frozen_with_riders(dest):
    """make_clone, then the rider files: the four gate and check files committed first with empty
    data files (c.extra_commit, where the rider data checks fail), then the SYNTHETIC data, then riders/PRESPEC.md frozen,
    then freeze()."""
    c = make_clone(dest)
    add_rider_files(c, data=False)
    write(c.path(LANE + "/riders/hq_prompts.json"), '{"version": 1, "prompts": []}\n')
    write(c.path(LANE + "/probe/pa_pairs.json"), '{"version": 1, "pairs": []}\n')
    c.extra_commit = c.commit_all("Lane D's gate and check files, empty data (test clone only)")
    add_rider_files(c)
    c.commit_all("synthetic rider data (test clone only)")
    freeze_riders(c)
    c.commit_all("synthetic freeze of riders/PRESPEC.md")
    return freeze(c)


@pytest.fixture(scope="session", autouse=True)
def clone(tmp_path_factory):
    """The draft clone (PRESPEC.md as written, line 1 DRAFT). In-process imports come from here only, so it is made
    (and put first on sys.path) before any test runs."""
    c = make_clone(tmp_path_factory.mktemp("draft") / "repo")
    for p in (str(c.path("experiments")), str(c.path(LANE))):
        if p not in sys.path:
            sys.path.insert(0, p)
    return c


@pytest.fixture(scope="session")
def primary(clone):
    """experiments/e1b_primary.py of the clone, imported only after static_check finds no top-level side effect in it
    or its repository imports (contract 9.3). Nothing of it is run as a script."""
    import static_check
    static_check.assert_clean(clone.root)
    import e1b_primary
    assert Path(e1b_primary.__file__).resolve() == clone.path("experiments/e1b_primary.py").resolve()
    return e1b_primary


@pytest.fixture(scope="session")
def kill_run(clone, primary, tmp_path_factory):
    """A planted-signal fixture of 99 v 99 (33 seeds per task), analysed by analyze_repl.py in a subprocess of the
    clone with the import trace on. -> (rc, output, imported repository files, fixture dir)."""
    import repl_fixture
    fx = repl_fixture.build(tmp_path_factory.mktemp("kill") / "fx", n_per_task=33)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    rc, out, files = run_traced(clone, LANE + "/analyze_repl.py", ["--fixture=%s" % fx, "--control-draws=200"], env,
                                tmp_path_factory.mktemp("trace_analysis"))
    return rc, out, files, fx


@pytest.fixture(scope="session")
def frozen_clone(tmp_path_factory):
    """A second clone, frozen as contract 8 describes, riders/PRESPEC.md included (subprocess use only)."""
    return frozen_with_riders(tmp_path_factory.mktemp("frozen") / "repo")


def fake_env(state, arn=USER_ARN):
    """Environment for a launcher subprocess: the fake aws first on PATH, no real credentials or config."""
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    bindir = state / "bin"
    bindir.mkdir(exist_ok=True)
    fake = HERE / "fake_aws.py"
    if os.name == "nt":
        write(bindir / "aws.cmd", '@"%s" -B "%s" %%*\r\n' % (sys.executable, fake))
    else:
        write(bindir / "aws", '#!/bin/sh\nexec "%s" -B "%s" "$@"\n' % (sys.executable, fake))
        (bindir / "aws").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env.update(PATH=str(bindir) + os.pathsep + os.environ.get("PATH", ""), FAKE_AWS_STATE=str(state),
               FAKE_AWS_BUCKET=FAKE_BUCKET, FAKE_AWS_ARN=arn, AWS_PROFILE="fr-test-dummy",
               AWS_CONFIG_FILE=str(state / "no-such-config"), AWS_SHARED_CREDENTIALS_FILE=str(state / "no-such-creds"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    return env


def run_launcher(c, args, env, timeout=900):
    r = subprocess.run([sys.executable, "-B", str(c.path(LANE + "/launch_repl_aws.py"))] + list(args),
                       cwd=str(c.root), env=env, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def calls(state):
    p = Path(state) / "calls.jsonl"
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


TRACE_RUNNER = r'''import sys, os, runpy, json, atexit
sys.dont_write_bytecode = True
out, script = sys.argv[1], sys.argv[2]
sys.argv = [script] + sys.argv[3:]
sys.path[0] = os.path.dirname(os.path.abspath(script))      # as `python script` would set it
def dump():
    files = sorted(({getattr(m, "__file__", None) for m in list(sys.modules.values())} - {None})
                   | {os.path.abspath(script)})        # runpy runs the script as a module it removes afterwards
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(files, fh)
atexit.register(dump)
runpy.run_path(script, run_name="__main__")
'''


def run_traced(c, script_rel, args, env, trace_dir, timeout=1800):
    """Run a script of the clone in a subprocess and return (rc, output, repository files it imported)."""
    trace_dir = Path(trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    runner, out = trace_dir / "trace_runner.py", trace_dir / ("trace_%s.json" % Path(script_rel).stem)
    write(runner, TRACE_RUNNER)
    r = subprocess.run([sys.executable, "-B", str(runner), str(out), str(c.path(script_rel))] + list(args),
                       cwd=str(c.root), env=env, capture_output=True, text=True, timeout=timeout)
    files = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    root = c.root.resolve()
    rel = sorted({Path(f).resolve().relative_to(root).as_posix() for f in files
                  if Path(f).resolve().is_relative_to(root)})
    return r.returncode, r.stdout + r.stderr, rel


def prespec_pin_paths(text):
    return re.findall(r"^[0-9a-f]{64}  (\S+)$", text, flags=re.M)
