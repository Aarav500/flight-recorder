"""Integration checks of finding I-1 on the replication launcher: does the launch path hold the riders pre-spec's
freeze and the neutrality gate's code? ASCII only. A few minutes: two scratch clones and three dry runs.

THE CLONES (module fixtures). Each is Lane R's make_clone (`git clone --shared --no-checkout` of the repository into a
temp folder, HEAD's paths checked out there, the lanes' files copied in), plus Lane D's gate and analysis files
(riders/neutrality_gate.py, analyze_hq.py, check_prompts.py, probe/check_pairs.py), which make_clone leaves out, and
Lane D's SYNTHETIC prompts and pairs in place of the repository's two data files. Commits happen only in the clones; the repository is only read.
  draft_riders: Lane R's freeze() as it is (contract 8 for PRESPEC.md, REGISTERED.json naming riders/PRESPEC.md's
    SHA-256), with riders/PRESPEC.md left as Lane D wrote it (line 1 DRAFT, its 13 pins all zeros). One dry run of
    smoke_b at F.
  frozen: riders/PRESPEC.md frozen first (its DRAFT line removed, its section 8 files pinned from the clone's LF bytes),
    then Lane R's freeze(). One dry run of smoke_b at F, then submit_rules() for main on three verdicts (below); then
    the four gate and analysis files changed in the working tree only (one comment line appended); then a second dry
    run.
THE FIXED STATE, per finding I-1, which each test asserts with no xfail: the launcher refuses a riders/PRESPEC.md at
HEAD that still holds DRAFT or unfilled pins; the four files are pinned where the launcher checks them (riders/PRESPEC.md
section 8 and PRESPEC.md section 13), so a change after the freeze is refused by both checks; and a neutrality verdict
whose gate_sha256 is missing or isn't the gate's pin is refused at a main --submit, while the same verdict carrying
the pinned gate's SHA-256 passes (the positive control, so the refusal is the gate rule's and nothing else's).
Earlier rounds reported these as XFAIL while the gaps were open; Lane R's review fixes B3 and B4 closed them.
No file under the repository's runs/ is read. No real AWS (tests/fake_aws.py first on PATH, account 000000000000).
"""
import json
import re
import subprocess
import sys

import pytest

from conftest import LANE, REPO, fake_env, freeze, lf_sha, make_clone, run_launcher, write

TESTING = REPO / LANE / "riders" / "testing"
if not (TESTING / "stub_job.py").is_file():
    pytest.skip("Lane D's testing folder (synthetic prompts and pairs) is absent", allow_module_level=True)

EXTRA = ["riders/neutrality_gate.py", "riders/analyze_hq.py", "riders/check_prompts.py", "probe/check_pairs.py"]
GATE_CODE = [LANE + "/" + rel for rel in EXTRA]
GATE = LANE + "/riders/neutrality_gate.py"
RIDERS_PRESPEC = LANE + "/riders/PRESPEC.md"
# riders/PRESPEC.md section 8's list (the same list test_integration_pipeline.py pins, rider_bundle.RIDERS_PINNED)
RIDERS_PINS = ["experiments/fr_logging_v2/callback_draft.py", "experiments/fr_logging_v2/grpo_stats.py",
               "experiments/fr_logging_v2/trl_facts.py", LANE + "/riders/host.py", LANE + "/riders/hq.py",
               LANE + "/probe/pa.py", LANE + "/riders/hq_prompts.json", LANE + "/probe/pa_pairs.json",
               LANE + "/riders/rider_bundle.py"] + GATE_CODE
CHANGED = b"# changed after the freeze (test clone only)\n"
WOULD = "--submit would REFUSE"

# submit_rules('main', ...) of the frozen clone's launcher, in a subprocess, the way --submit calls it: the gate's pin,
# the gate at the launch commit and REGISTERED.json are read from git in the clone (riders=None), commit is F, the
# approvals are the clone's at HEAD, and the date is past D15 so only the neutrality and ratio rules speak.
# CHOICE: each verdict carries b_over_a_hours 1.2 and REGISTERED.json's riders_prespec_sha256, so the gate_sha256
# field is the only thing that differs between the three. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
RULES = r'''
import json, sys
sys.dont_write_bytecode = True
exp, lane, root, frozen, changed_sha = sys.argv[1:6]
sys.path[:0] = [exp, lane]
from datetime import datetime, timezone
from pathlib import Path
import launch_repl_aws as L
assert Path(L.ROOT).resolve() == Path(root).resolve(), L.ROOT
RB = L.J._rb()
gate_at_f = RB.lf_sha256(L.blob(frozen, RB.GATE_PATH))
reg = json.loads(L.blob("HEAD", RB.REGISTERED_PATH).decode("ascii"))
appr, why = L._approvals_at_head()
assert why is None, why
after = datetime(2027, 2, 1, tzinfo=timezone.utc)
base = {"verdict": "PASS", "riders_healthy": True, "bundle_sha256": "a" * 64, "b_over_a_hours": 1.2,
        "riders_prespec_sha256": reg["riders_prespec_sha256"], "freeze_commit": reg["commit"]}
rules = lambda nv: L.submit_rules("main", "a" * 64, appr, now=after, neutrality=nv, commit=frozen)
print(json.dumps({"inputs": L.riders_gate_inputs(frozen), "gate_at_f": gate_at_f, "reg": reg,
                  "no_gate_sha": rules(base), "pinned_gate": rules(dict(base, gate_sha256=gate_at_f)),
                  "changed_gate": rules(dict(base, gate_sha256=changed_sha))}))
'''


def _sj():
    import importlib.util
    spec = importlib.util.spec_from_file_location("integ_freeze_stub_job", str(TESTING / "stub_job.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _base_clone(dest):
    """Lane R's make_clone plus Lane D's four gate and analysis files and the SYNTHETIC rider data, committed."""
    sj = _sj()
    c = make_clone(dest)
    for rel in EXTRA:
        write(c.path(LANE + "/" + rel), (REPO / LANE / rel).read_bytes().replace(b"\r\n", b"\n"))
    write(c.path(LANE + "/riders/hq_prompts.json"), sj.synthetic_hq_prompts(False))
    write(c.path(LANE + "/probe/pa_pairs.json"), sj.synthetic_pa_pairs(False))
    c.commit_all("synthetic rider data; Lane D's gate and analysis files")
    return c


def freeze_riders_prespec(c):
    """Contract 8 step 2 for riders/PRESPEC.md, as its section 8 says the main session does it: the DRAFT line
    removed and its pins filled from the clone's LF bytes. Takes both forms the file may have: the placeholder line
    "(pins block: filled at freeze)", replaced by a ```pins block of RIDERS_PINS, or a pins block whose lines are
    '<sha256>  <path>' (any digest), each set to the clone's LF SHA-256."""
    p = c.path(RIDERS_PRESPEC)
    text = p.read_bytes().decode("ascii")
    assert text.startswith("DRAFT")
    text = text.split("\n", 1)[1].lstrip("\n")
    if "(pins block: filled at freeze)" in text:
        assert text.count("(pins block: filled at freeze)") == 1
        block = "```pins\n%s```" % "".join("%s  %s\n" % (lf_sha(c.path(r).read_bytes()), r) for r in RIDERS_PINS)
        text = text.replace("(pins block: filled at freeze)", block)
    else:
        text, n = re.subn(r"^(?:[0-9a-f]{64}|TO-FILL)  (\S+)$",
                          lambda m: "%s  %s" % (lf_sha(c.path(m.group(1)).read_bytes()), m.group(1)), text, flags=re.M)
        assert n >= 1, "riders/PRESPEC.md has neither the placeholder line nor a pins block"
    assert not re.search(r"\bDRAFT\b", text)
    write(p, text)


def _would(out):
    return [ln.strip() for ln in out.splitlines() if WOULD in ln]


@pytest.fixture(scope="module")
def draft_riders(tmp_path_factory):
    base = tmp_path_factory.mktemp("i1_draft")
    c = freeze(_base_clone(base / "repo"))
    env = fake_env(base / "state")
    return {"c": c, "dry": run_launcher(c, ["smoke_b", "--commit=" + c.frozen], env)}


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    base = tmp_path_factory.mktemp("i1_frozen")
    c = _base_clone(base / "repo")
    freeze_riders_prespec(c)
    c.commit_all("synthetic freeze of riders/PRESPEC.md")
    freeze(c)
    env = fake_env(base / "state")
    W = {"c": c, "dry": run_launcher(c, ["smoke_b", "--commit=" + c.frozen], env)}
    changed_gate = lf_sha(c.path(GATE).read_bytes() + CHANGED)
    script = base / "rules.py"
    write(script, RULES)
    r = subprocess.run([sys.executable, "-B", str(script), str(c.path("experiments")), str(c.path(LANE)), str(c.root),
                        c.frozen, changed_gate], cwd=str(c.root), capture_output=True, text=True, timeout=900,
                       env=dict(fake_env(base / "state_rules"), PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    W["rules"] = json.loads(r.stdout.strip().splitlines()[-1])
    W["changed_gate"] = changed_gate
    for rel in GATE_CODE:          # changed after the freeze, in the working tree only (nothing committed)
        b = c.path(rel).read_bytes()
        write(c.path(rel), b + CHANGED)
    W["dry_changed"] = run_launcher(c, ["smoke_b", "--commit=" + c.frozen], env)
    return W


def _show(c, rel):
    r = subprocess.run(["git", "-C", str(c.root), "show", "%s:%s" % (c.frozen, rel)], capture_output=True)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-400:]
    return r.stdout.decode("ascii")


def test_frozen_clone_dry_run_leaves_only_d15(frozen):
    """Sanity for the tests below: with riders/PRESPEC.md frozen too, the dry run at F refuses for D15 alone."""
    rc, out = frozen["dry"]
    would = _would(out)
    assert rc == 0 and len(would) == 1 and "D15" in would[0], "\n".join(would) or out[-3000:]
    assert "riders logv2,hq,pa" in out, out[-3000:]
    assert "riders freeze: 13 pins of riders/PRESPEC.md hold" in out, out[-3000:]
    assert "receipt experiments/e1b_replication/riders/PRESPEC.md.ots stamps riders/PRESPEC.md's SHA-256" in out


def test_i1_draft_riders_prespec_is_refused(draft_riders):
    """A freeze whose riders/PRESPEC.md still holds its DRAFT line and 13 zero pins: the dry run at F names the DRAFT
    line and every unfilled pin (riders_freeze_problems at --commit), and nothing else beside D15."""
    c = draft_riders["c"]
    assert _show(c, RIDERS_PRESPEC).startswith("DRAFT"), "the clone's riders/PRESPEC.md at F should be the draft"
    reg = json.loads(c.path(LANE + "/REGISTERED.json").read_text(encoding="ascii"))
    assert reg["riders_prespec_sha256"] == lf_sha(c.path(RIDERS_PRESPEC).read_bytes())   # bound, as a draft
    rc, out = draft_riders["dry"]
    would = _would(out)
    assert rc == 0, out[-3000:]
    draft = [ln for ln in would if "riders freeze: riders/PRESPEC.md at HEAD still holds a DRAFT line" in ln]
    unfilled = {p for p in RIDERS_PINS if any("riders freeze: %s's pin is not filled" % p in ln for ln in would)}
    assert len(draft) == 1, "\n".join(would) or out[-3000:]
    assert unfilled == set(RIDERS_PINS), sorted(set(RIDERS_PINS) - unfilled)
    rest = [ln for ln in would if "D15" not in ln and ln not in draft
            and not any("%s's pin is not filled" % p in ln for p in RIDERS_PINS)]
    assert rest == [] and sum("D15" in ln for ln in would) == 1, "\n".join(would)


def test_i1_gate_code_changed_after_the_freeze_is_refused(frozen):
    """The four gate and analysis files changed in the working tree after the freeze: each is named twice, by the
    riders' freeze check (riders/PRESPEC.md section 8) and by PRESPEC.md's own pins (section 13, review fix B4)."""
    rc, out = frozen["dry_changed"]
    would = _would(out)
    assert rc == 0, out[-3000:]
    for rel in GATE_CODE:
        assert any("riders freeze: %s in the working tree differs from its pin" % rel in ln for ln in would), rel
        assert any("pins: %s in the working tree differs from its pin" % rel in ln for ln in would), rel
    rest = [ln for ln in would if "D15" not in ln and not any(rel in ln for rel in GATE_CODE)]
    assert rest == [], "\n".join(rest)


def test_i1_neutrality_verdict_without_gate_code_sha_is_refused(frozen):
    """submit_rules for main, at the freeze commit, on a PASS verdict with healthy riders for this bundle, at ratio
    1.2 and naming the registered riders/PRESPEC.md: without gate_sha256 it is refused for the gate rule alone; with
    the gate's pin it passes; with the SHA-256 of the gate as changed after the freeze it is refused again."""
    R = frozen["rules"]
    c = frozen["c"]
    gate_pin = lf_sha(_show(c, GATE).encode("ascii"))
    assert R["gate_at_f"] == gate_pin and R["reg"]["commit"] == c.frozen
    assert R["inputs"] == {"gate_pin": gate_pin, "gate_at_commit": gate_pin,
                           "riders_prespec_sha256": R["reg"]["riders_prespec_sha256"]}, R["inputs"]
    pinned_rule = ("runs/e1b_repl/neutrality_b2.json: it was written by a neutrality_gate.py whose LF SHA-256 isn't the "
                   "pinned one (contract 6)")
    assert R["no_gate_sha"] == [pinned_rule], R["no_gate_sha"]
    assert R["pinned_gate"] == [], R["pinned_gate"]
    assert frozen["changed_gate"] != gate_pin and R["changed_gate"] == [pinned_rule], R["changed_gate"]
